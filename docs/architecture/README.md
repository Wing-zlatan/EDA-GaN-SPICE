# 共享 Agent 架构

Case1 与 Case2 共用一条建模闭环：读取任务与当前证据，提出结构化动作，执行真实数值作业，评价完整候选，再决定下一步。各自的任务配置提供数据、评分视图、固定条件和模型权限，共享运行时负责调度和执行。

## 当前源码定位

| 设计对象 | 当前实现 |
| --- | --- |
| 单任务公共入口 | [`scripts/gan_agent.py`](../../scripts/gan_agent.py) |
| 两题批次准备、起点池择优与运行 | [`scripts/experiments/case12_experiment.py`](../../scripts/experiments/case12_experiment.py) |
| 状态节点、条件路由、内层 Agent 与单次动作边界 | [`gan_agent/runtime.py`](../../gan_agent/runtime.py) |
| 工具合同、候选、模型权限和预算 | [`gan_agent/service.py`](../../gan_agent/service.py) 的 `GanService` |
| 数值工作进程与完整评价 | [`gan_agent/jobs.py`](../../gan_agent/jobs.py) |
| 共享求解与误差计算 | [`fitting.py`](../../scripts/experiments/fitting.py)、[`solvers.py`](../../scripts/experiments/solvers.py)、[`metrics.py`](../../scripts/experiments/metrics.py) |
| 共享搜索和原生后端 | [`ngspice_backend.py`](../../scripts/experiments/ngspice_backend.py)、[`native_backend.py`](../../scripts/experiments/native_backend.py) |
| 参数与电路模型合同 | [`task_model.py`](../../scripts/experiments/task_model.py) |
| 任务评分 profile、几何、模式和协议 | [`task_profile.py`](../../scripts/experiments/task_profile.py) |
| RF 结构证据与试验值 | [`case2_structure_diagnostics.py`](../../scripts/experiments/case2_structure_diagnostics.py) |
| 串联电感的真实仿真与电路导出 | [`case2_series.py`](../../scripts/experiments/case2_series.py) |

`review`、`review_result`、`remind`、`execute` 是程序节点；`agent` 运行内层 DeepAgent；`outer_review` 使用独立提示审查结束请求。内层可多次检索、查询和诊断，一个成功提交的数值动作交回外层执行。恢复时由已有 pending、终态及会话记录决定入口。

`working` 承接当前探索，`best` 按任务声明的完整目标比较搜索候选，`formal_best` 单独保留正式最优。原生交付比较具有对应原生证据的候选，任务结束由完整评分、预算和最终后端核对共同决定。

公共指令位于 [`gan_agent/instructions/agent.md`](../../gan_agent/instructions/agent.md)，共享指南位于 `gan_agent/instructions/common_guides/`。两个 Case 的补充说明按各自数据和模型许可加载，在同一 Agent 主循环中使用。

## Case2 扩展如何接入共享流程

Case2 从纯 ASM101 开始，根据 RF 证据检验预定义的三端串联电感模型。结构动作先固定同一核心做实际电路对照，扩展模型随后进入共享的数值拟合、评分和候选管理流程。串联电感适配器继承公共 ngspice 和原生后端，在网表中增加元件，并将模型身份纳入响应复用条件。

三端电感方法来自此前 Agent 探索，随后由团队整理为 GaN 建模的方法先验。`all_three` 将栅、漏、源三个串联电感作为一组进入结构试验；Agent 根据当前证据决定是否测试、如何联合校准以及是否保留扩展。方法来源与复现配置见 [可复现性说明](../reproducibility.md)。

## 保留的比赛图

本目录的以下文件保留比赛提交时的图源和渲染版本，图内仍使用历史代码名称：

- `architecture.mmd`、`architecture.pdf`、`architecture.svg`：一次建模动作的组件、数据与反馈流。
- `states.mmd`、`states.pdf`、`states.svg`：六个状态节点及条件流转。
- `mermaid.json`：原图渲染样式。

图中的名称与当前共享入口对应如下：

| 历史图中名称 | 当前对应 |
| --- | --- |
| `case1_agent.py` | `scripts/gan_agent.py` |
| `case1_runtime.py` | `gan_agent/runtime.py` |
| `case1_service.py`、`Case1Service` | `gan_agent/service.py`、`GanService` |
| `case1_jobs` | `gan_agent/jobs.py` |

比赛图与 [作品设计报告](../competition/submission-report.pdf) 展示系统的组件关系、数据流和状态转换。起点选择、模型权限与运行配置见 [复现说明](../reproducibility.md)。原提交版本见 [历史版本记录](../competition/source-revision.json)，当前开源版本由 Git 提交记录。
