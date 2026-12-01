"""Shared GaN decision subgraph over explicit, evidence-driven actions."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, TYPE_CHECKING

from deepagents import (GeneralPurposeSubagentProfile, HarnessProfile,
                        create_deep_agent, register_harness_profile)
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware, FilesystemPermission
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from .langgraph_context import (HostEventContext, SessionSummary,
                               SUMMARY_OUTPUT_TOKENS, token_counter)
from .langgraph_model import BudgetedDeepSeek, Ledger, ModelBudgetComplete, ModelUsagePending, write
from .model_provider import provider_settings

if TYPE_CHECKING:
    from .service import GanService


SUMMARY_PROMPT = """为同一器件建模任务继续工作整理已完成交互，不调用工具。
保留当前合同版本、完整卡与父卡、已实际执行的任务、局部与完整分数的区别、结果和证据引用。
正式、辅助与联合误差分别保存；记录 candidate_policy、best 与 formal_best，不能用局部收益替代完整联合表现。
保留模型为什么选择动作、哪些观察支持或推翻解释、尚缺什么证据，以及下一项尚未执行的计划。
方法已执行与否以 execution_contract.applied 和数值回执为准，不能把请求意图写成已完成实验。
局部 xtol、零移动或旧母卡无收益只保留其适用条件；没有充分证据的“空间穷尽/模型下限”保留为未验证假设。
区分通用指导与当前任务事实。评分、协议与参数许可由当前合同决定。
已关闭事件有完整原始文件引用；当前活动事件由宿主保护，后续变化以真实工具回执为准。
合并已有摘要，不重复静态指导，不发明参数、调用、结果或授权，不要求复述长篇推理。
{messages}
"""
OUTER_REVIEW_PROMPT = """你是当前任务的外层结束审查者。内层只能提出结束，宿主已经核对其结束资格。
根据当前合同、正式完整候选评分、最佳卡和未解决事项，判断是否接受正常结束。
候选取舍遵循 candidate_policy；联合策略同时考虑完整正式与辅助数据，正式最优单独保留。
若显式 acceptance_targets 已由最终后端完整候选满足，应接受达标收尾，不要求继续消费预算。
最新原生核对失败但存在已完整验证的原生候选时，核对失败与可交付成绩分别说明；不能要求重放同卡有效响应。
若 proposal.arguments.finish_reason 为 budget，这是宿主到达预算收尾窗口后的交付审查，
不是模型提出的正常结束。只检查完整正式候选、实际拟合和评分证据，不能以仍可降低误差为由要求继续优化。
只使用给定事实；不把低于历史误差阈值、QA、参数物理解释或辅助误差变成新的验收条件。
数据完整性、评分口径和实际执行证据需要清楚。若仍缺少必要证据，拒绝并说明下一项有效工作。
外层接受后仍由宿主执行当前合同 final_backend 指定的完整评价，不能把待执行的评价称为已完成。
final_backend 为 ngspice 时，完整 ngspice 证据可以完成该合同，但不代表原生验证；native 才要求原生复核。
只输出 JSON 对象：{"accept": true 或 false, "reason": "简洁且依据明确的理由"}。
"""


def _stop_requested(root: Path) -> bool:
    return (root / "STOP").is_file() or (root / "user-stop.json").is_file()


def prepare_context(root: Path, service: GanService) -> Path:
    """Load static material once; current observations remain graph messages."""
    context_root = root / "context"
    (context_root / "analysis").mkdir(parents=True, exist_ok=True)
    project = context_root / "project.md"
    if not project.exists():
        project.write_text(service.project_context(), encoding="utf-8")
    source = Path(__file__).with_name("instructions") / "common_guides"
    if service.config.get("mode") == "case2":
        destination = context_root / "guides"
        destination.mkdir(exist_ok=True)
        for name in ("protocol_execution", "data_contrasts", "coupling", "candidates", "evaluation", "mechanisms", "precision"):
            shutil.copyfile(source / f"{name}.md", destination / f"{name}.md")
        strategies = source.parent / "case2_guides/calibration_strategies.md"
        shutil.copyfile(strategies, destination / "calibration_strategies.md")
        if service.discovery_enabled:
            shutil.copyfile(source.parent / "case2_guides/structure_discovery.md",
                            destination / "structure_discovery.md")
        (destination / "cases.md").write_text("# Case2 校准策略\n\n读取 /guides/calibration_strategies.md。\n", encoding="utf-8")
    else:
        shutil.copytree(source, context_root / "guides", dirs_exist_ok=True)
        shutil.copyfile(source.parent / "case1_guides/cases.md", context_root / "guides/cases.md")
    from .method_knowledge import method_guide_paths
    for name, path in method_guide_paths().items():
        shutil.copyfile(path, context_root / "guides" / f"{name}.md")
    return context_root


def _remember(context: HostEventContext, control: dict[str, Any], receipt: dict[str, Any]) -> None:
    control["decided"] = True
    active = context.active_message
    if active is None:
        return
    if active.id != receipt["event_id"]:
        raise ValueError("The committed action does not belong to the active task event")
    context.close_review(active.id, {
        "action": receipt["action"], "reason": receipt.get("reason", ""),
        "candidate": receipt.get("candidate_id"), "evidence": receipt.get("evidence", []),
        "receipt": receipt, "execution_performed": False,
    })


class DecisionBoundary(AgentMiddleware):
    """An accepted action returns control to the parent executor."""

    def __init__(self, control: dict[str, Any], service: GanService,
                 ledger: Ledger, context: HostEventContext, audit):
        self.control = control
        self.service = service
        self.ledger = ledger
        self.context = context
        self.audit = audit
        current = service.state()
        # A short task may reserve more than 10%; its normal finish gate still applies.
        closing = current["deadline"] - service.config.get("final_reserve_seconds", 0.)
        self.search_deadline = (closing
            if service.config.get("task", {}).get("completion_policy") == "target_or_deadline" else
            max(closing, current["started"] + .9 * (current["deadline"] - current["started"])))

    def close_if_due(self) -> bool:
        current = self.service.state()
        if current["terminal"]:
            return True
        if _stop_requested(self.service.root):
            self.service.stop("Explicit user stop", status="user_stopped")
            return True
        if time.time() >= current["deadline"]:
            self.service.stop("The original task deadline has been reached", status="stopped_budget")
            return True
        if self.service.needs_finalization(self.ledger.state()):
            receipt = self.service.queue_finalization(self.ledger.state())
            _remember(self.context, self.control, receipt)
            self.audit("budget_finalization", {"receipt": receipt})
            return True
        if time.time() >= self.search_deadline and current.get("pending") is None:
            self.service.stop("Search time ended without an eligible complete candidate",
                              status="stopped_error")
            return True
        return False

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        if self.control["decided"] or self.close_if_due():
            return {"jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime):
        # A cancelled request has no assistant/tool messages to execute or fabricate.
        if self.control["decided"] or self.service.state()["terminal"]:
            return {"jump_to": "end"}

    async def awrap_model_call(self, request, handler):
        # Tool availability follows the same live contract as execution. Keeping
        # a known-ineligible finish action advertised caused repeated rejected
        # calls on an unchanged event instead of new numerical evidence.
        budget = self.service.budget(self.ledger.state())
        if not budget["finish_eligible"]:
            tools = [tool for tool in request.tools if (
                tool.get("name") if isinstance(tool, dict) else tool.name
            ) != "gan_finish"]
            request = request.override(tools=tools)
        return await handler(request)


class AgentSessionSummary(SessionSummary):
    """Keep compaction and provider retries inside this task's search window."""

    def __init__(self, *, boundary: DecisionBoundary, **kwargs):
        super().__init__(**kwargs)
        self.boundary = boundary

    async def awrap_model_call(self, request, handler):
        remaining = self.boundary.search_deadline - time.time()
        if remaining <= 0:
            self.boundary.close_if_due()
            return ModelResponse(result=[])
        for model in (request.model, self.model):
            model.attempt_timeout_seconds = min(
                self.boundary.service.config.get("model_attempt_timeout_seconds", 240), remaining)
        window = asyncio.timeout(remaining)
        try:
            async with window:
                return await super().awrap_model_call(request, handler)
        except TimeoutError:
            if not window.expired():
                raise
            # Cancellation retains the original reservation; reconcile its existing receipt.
            self.boundary.ledger.reconcile_requests()
            self.boundary.audit("model_search_timeout", {"deadline": self.boundary.search_deadline})
            self.boundary.close_if_due()
            return ModelResponse(result=[])


def build_agent(*, model, summary_model, ledger: Ledger, service: GanService,
                context_root: Path, context: HostEventContext,
                control: dict[str, Any], boundary: DecisionBoundary, audit):
    backend = FilesystemBackend(root_dir=context_root, virtual_mode=True)
    summary = AgentSessionSummary(
        boundary=boundary,
        model=summary_model, backend=backend, context=context, audit=audit,
        token_counter=token_counter(ledger), summary_prompt=SUMMARY_PROMPT,
        trigger=("tokens", service.config.get("summary_trigger_tokens", 300_000)),
        keep=("tokens", service.config.get("summary_keep_tokens", 96_000)),
    )
    lock = control.setdefault("mutation_lock", asyncio.Lock())

    async def mutate(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with lock:
            saved = service.decision(service.state()["event_id"])
            if saved is not None:
                _remember(context, control, saved)
                return {"instruction": "This event already has a committed action; the parent will continue that action. No new action was performed.",
                        "decision_committed": False, "committed_decision": saved}
            if boundary.close_if_due():
                return {"instruction": "The search window has ended; the parent handles finalization. This requested action was not performed.",
                        "decision_committed": False,
                        "committed_decision": service.decision(service.state()["event_id"])}
            value = await asyncio.to_thread(service.call_tool, name, arguments, ledger.state())
            if value.get("decision_committed"):
                _remember(context, control, value)
            return value

    tools = []
    for schema in service.tool_schemas():
        def bind(name: str, mutating: bool):
            async def call(**arguments):
                started = time.time()
                try:
                    if _stop_requested(service.root):
                        service.stop("Explicit user stop", status="user_stopped")
                        value = {"error": "Explicit user stop; no tool action was performed.",
                                 "decision_committed": False}
                    else:
                        value = (await mutate(name, arguments) if mutating else
                                 await asyncio.to_thread(service.call_tool, name, arguments, ledger.state()))
                except (ValueError, FileNotFoundError) as error:
                    value = {"error": str(error), "decision_committed": False}
                audit("tool", {"method": name, "args": arguments, "result": value,
                               "started": started, "elapsed_seconds": time.time() - started})
                return json.dumps(value, ensure_ascii=False), value
            return call
        tools.append(StructuredTool(
            name=schema["name"], description=schema["description"], args_schema=schema["parameters"],
            coroutine=bind(schema["name"], schema.get("mutating", False)),
            response_format="content_and_artifact", handle_validation_error=lambda error: str(error),
        ))

    permissions = [
        FilesystemPermission(operations=["write"], paths=["/analysis/**"], mode="allow"),
        FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
    ]
    system = (Path(__file__).with_name("instructions") / "agent.md").read_text(encoding="utf-8")
    return create_deep_agent(
        model=model, tools=tools, system_prompt=system, backend=backend, checkpointer=True,
        # Retain the historical graph name for saved-session compatibility.
        subagents=[], memory=["/project.md"], permissions=permissions, name="case1_agent",
        middleware=[FilesystemMiddleware(
            backend=backend, tools=["ls", "read_file", "glob", "grep", "write_file", "edit_file"],
            tool_token_limit_before_evict=12000, permissions=permissions), summary, boundary],
    )


async def run(root: Path, *, service: GanService | None = None) -> dict[str, Any]:
    """Continue the same task/checkpoint; only explicit actions invoke numerics."""
    if service is None:
        from .service import GanService
        service = GanService(root)
    root, config = service.root, service.config
    if not service.state()["terminal"] and _stop_requested(root):
        service.stop("Explicit user stop", status="user_stopped")
    if service.state()["terminal"]:
        return service.inspect()
    provider = provider_settings(config)
    api_key = os.environ.get(provider["key_env"])
    if not api_key:
        raise RuntimeError(f"{provider['key_env']} is not configured; no model request was made")

    service.activate()
    current = service.state()
    deadline = current["deadline"]
    ledger = Ledger(
        root, config.get("token_limit", 50_000_000), deadline=deadline,
        review_reserve_tokens=config.get("review_reserve_tokens", 2_000_000),
        reopen_settled_reservation=True, allow_accounted_unknown=True,
    )
    context_root = prepare_context(root, service)
    context = HostEventContext(context_root / "review_events")
    control = {"decided": False, "mutation_lock": asyncio.Lock()}
    models = []

    def audit(event: str, value: dict[str, Any]) -> None:
        with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": event, "time": time.time(),
                "task_id": config["task_id"], "event_id": service.state()["event_id"],
                **value}, ensure_ascii=False) + "\n")

    boundary = DecisionBoundary(control, service, ledger, context, audit)

    def host(phase: str | None = None, **extra) -> None:
        state = service.state()
        write(root / "host.json", {
            "state": phase or state["status"], "event_id": state["event_id"],
            "pending": state.get("pending"), "started": state["started"], "deadline": deadline,
            "pid": os.getpid(), "thread_id": config["task_id"], "framework": "langgraph/deepagents",
            "model_requests": ledger.usage["requests"], "model_budget": ledger.state(),
            "updated": time.time(), **extra,
        })

    def close_saved_event() -> None:
        active = context.active_message
        if active is None:
            return
        saved = service.decision(active.id)
        if saved is not None:
            _remember(context, control, saved)
        elif active.id != service.state()["event_id"]:
            context.close_review(active.id, {
                "action": "execution_observation", "next_event_id": service.state()["event_id"],
                "status": service.state()["status"], "decision_committed": False,
            })

    async def review(state: MessagesState):
        close_saved_event()
        control["decided"] = False
        if boundary.close_if_due():
            return {}
        saved = service.decision(service.state()["event_id"])
        if saved is not None:
            _remember(context, control, saved)
            return {}
        message = context.active_message
        if message is None:
            packet = service.packet(ledger.state())
            message = HumanMessage(content="当前程序事实：\n" + json.dumps(packet, ensure_ascii=False),
                                   id=packet["event_id"])
            context.open_review(message)
            write(root / "decision-packet.json", packet)
        host("reviewing")
        return {"messages": [message]}

    async def review_result(state: MessagesState):
        close_saved_event()
        write(root / "messages.json", [message.model_dump(mode="json") for message in state.get("messages", [])])
        host()
        return {}

    async def remind(state: MessagesState):
        audit("decision_required", {"event_id": service.state()["event_id"]})
        return {"messages": [HumanMessage(content=(
            "当前事件尚未收到提交动作的成功回执。请依据证据继续使用工具或提交下一项任务；"
            "正常结束请用 gan_finish 接受外层资格和完整结果审查，不能用自然语言直接结束任务。"))]}

    async def execute(state: MessagesState):
        async with control["mutation_lock"]:
            current = service.state()
            if current["terminal"] or current.get("pending") is None:
                return {}
            if _stop_requested(root):
                service.stop("Explicit user stop", status="user_stopped")
                return {}
            before = current["event_id"]
            host("executing")
            audit("execute_begin", {"event_id": before, "pending": current["pending"]})
            while True:
                result = await asyncio.to_thread(service.execute_pending, ledger.state())
                current = service.state()
                if (current["terminal"] or current.get("pending") is None
                        or current["status"] != "awaiting_recovery"):
                    break
                if _stop_requested(root):
                    service.stop("Explicit user stop", status="user_stopped")
                    break
                remaining = deadline - time.time()
                if remaining <= 0:
                    service.stop("The original task deadline has been reached", status="stopped_budget")
                    break
                host("awaiting_recovery")
                await asyncio.sleep(min(1., remaining))
            current = service.state()
            audit("execute_result", {"previous_event_id": before, "result": result})
            host()
            if current["event_id"] == before and not current["terminal"]:
                raise RuntimeError("The executed action did not produce a new task observation")
            return {}

    async def outer_review(state: MessagesState):
        if _stop_requested(root):
            service.stop("Explicit user stop", status="user_stopped")
            return {}
        current = service.state()
        pending = current["pending"]
        if pending.get("outer_review") is not None:
            return {}
        host("outer_review")
        facts = {"proposal": pending, "current": service.packet(ledger.state())}
        remaining = deadline - time.time()
        if remaining <= 0:
            service.stop("No task time remains for outer finish review", status="stopped_budget")
            return {}
        outer_model.attempt_timeout_seconds = min(
            config.get("model_attempt_timeout_seconds", 240), remaining)
        window = asyncio.timeout(remaining)
        try:
            async with window:
                response = await outer_model.ainvoke([
                    SystemMessage(content=OUTER_REVIEW_PROMPT),
                    HumanMessage(content=json.dumps(facts, ensure_ascii=False)),
                ])
        except TimeoutError:
            if not window.expired():
                raise
            ledger.reconcile_requests()
            service.stop("Outer finish review reached the original task deadline", status="stopped_budget")
            audit("outer_review_timeout", {"event_id": current["event_id"]})
            return {}
        except (ModelBudgetComplete, ModelUsagePending) as error:
            detail = str(error).replace(api_key, "[redacted]")
            if _stop_requested(root):
                service.stop("Explicit user stop", status="user_stopped")
            else:
                service.stop("Outer finish review could not complete: " + detail, status="stopped_error")
            audit("outer_review_blocked", {"event_id": current["event_id"], "error": detail})
            return {}
        if _stop_requested(root):
            service.stop("Explicit user stop", status="user_stopped")
            return {}
        content = response.content
        if not isinstance(content, str):
            raise ValueError("Outer finish review did not return text JSON")
        if content.strip().startswith("```"):
            content = "\n".join(content.strip().splitlines()[1:-1])
        result = json.loads(content)
        if (not isinstance(result, dict) or not isinstance(result.get("accept"), bool)
                or not isinstance(result.get("reason"), str) or not result["reason"].strip()):
            raise ValueError("Outer finish review requires accept:boolean and a nonempty reason")
        service.review_finish(result)
        audit("outer_review", {"event_id": current["event_id"], "review": result})
        return {}

    def execution_route():
        pending = service.state().get("pending") or {}
        if (pending.get("tool") == "gan_finish" or pending.get("action") == "finish") and not pending.get("outer_review"):
            return "outer_review"
        return "execute"

    def start_route(state: MessagesState):
        current = service.state()
        if current["terminal"]:
            return END
        return execution_route() if current.get("pending") is not None else "review"

    def review_route(state: MessagesState):
        if service.state()["terminal"]:
            return END
        return "review_result" if control["decided"] else "agent"

    def result_route(state: MessagesState):
        boundary.close_if_due()
        current = service.state()
        if current["terminal"]:
            return END
        if current.get("pending") is not None:
            return execution_route()
        return "remind"

    def after_execute_route(state: MessagesState):
        current = service.state()
        return END if current["terminal"] else "review"

    try:
        options = {
            "ledger": ledger, "model": config.get("model", "deepseek-flash"), "api_key": api_key,
            "base_url": provider["base_url"], "max_retries": 0,
            "streaming": False, "profile": {"max_input_tokens": config.get("model_context_tokens", provider["context_tokens"])},
            "transport_recovery": True,
            "length_recovery_max_tokens": min(config.get("model_max_output_tokens", provider["max_output_tokens"]),
                                              provider["max_output_tokens"]),
            "attempt_timeout_seconds": config.get("model_attempt_timeout_seconds", 240),
        }
        model = BudgetedDeepSeek(**options, max_tokens=min(config.get("request_output_tokens", 65_536),
                                                    provider["max_output_tokens"]), **provider["thinking"])
        summary_model = BudgetedDeepSeek(**options, purpose="compaction", max_tokens=SUMMARY_OUTPUT_TOKENS,
                                    **provider["summary"])
        outer_model = BudgetedDeepSeek(**options, purpose="outer_review", max_tokens=16_384,
                                  **provider["thinking"])
        models = [model, summary_model, outer_model]
        register_harness_profile("deepseek:" + options["model"], HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))
        agent = build_agent(model=model, summary_model=summary_model, ledger=ledger, service=service,
                            context_root=context_root, context=context, control=control,
                            boundary=boundary, audit=audit)
        close_saved_event()
        builder = StateGraph(MessagesState)
        builder.add_node("review", review)
        builder.add_node("agent", agent)
        builder.add_node("review_result", review_result)
        builder.add_node("remind", remind)
        builder.add_node("execute", execute)
        builder.add_node("outer_review", outer_review)
        builder.add_conditional_edges(START, start_route, ["review", "execute", "outer_review", END])
        builder.add_conditional_edges("review", review_route, ["agent", "review_result", END])
        builder.add_edge("agent", "review_result")
        builder.add_conditional_edges("review_result", result_route, ["review", "remind", "execute", "outer_review", END])
        builder.add_edge("outer_review", "execute")
        builder.add_edge("remind", "agent")
        builder.add_conditional_edges("execute", after_execute_route, ["review", END])
        async with AsyncSqliteSaver.from_conn_string(str(root / "agent-checkpoints.sqlite")) as saver:
            graph = builder.compile(checkpointer=saver)
            (root / "agent-graph.mmd").write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
            graph_config = {"configurable": {"thread_id": config["task_id"]}, "recursion_limit": 1_000_000}
            snapshot = await graph.aget_state(graph_config)
            # None resumes pending child tools; a fresh input would abandon them.
            graph_input = None if snapshot.next else {"messages": []}
            await graph.ainvoke(graph_input, graph_config)
        host()
        return service.inspect()
    except ModelUsagePending as error:
        detail = str(error).replace(api_key, "[redacted]")
        host("awaiting_recovery", error=detail)
        return {**service.inspect(), "runtime_status": "awaiting_recovery", "error": detail}
    except ModelBudgetComplete as error:
        detail = str(error).replace(api_key, "[redacted]")
        if _stop_requested(root):
            service.stop("Explicit user stop", status="user_stopped")
        # Ledger.reserve closes admission five seconds before the same task deadline.
        elif time.time() + 5 >= deadline or ledger.usage["totalTokens"] >= ledger.total_limit:
            service.stop(detail, status="stopped_budget")
        else:
            # A reservation or protected review share is not actual 90% usage.
            host("blocked_model_budget", error=detail)
            return {**service.inspect(), "runtime_status": "blocked_model_budget", "error": detail}
        host(error=detail)
        return service.inspect()
    except Exception as error:
        host("failed", error=str(error).replace(api_key, "[redacted]"))
        raise
    finally:
        for instance in models:
            try:
                if instance.root_async_client is not None:
                    await instance.root_async_client.close()
                if instance.root_client is not None:
                    instance.root_client.close()
            except Exception as error:
                logging.getLogger(__name__).warning("Model client cleanup failed (%s)", type(error).__name__)


# Keep imports from previously published task entry points compatible.
Case1SessionSummary = AgentSessionSummary
