# 方法请求与实际执行合同

目标是让公开判断、结构化请求、执行事实及下一步结论彼此对应。合同不规定固定流程。`reason` 解释选择，结构化参数决定执行，回执决定哪些方法确实被检验。

## 提交前的最小合同

每项拟合需要四件事实：完整母卡；本次要区分的残差解释；实际参数、视图、方法和预算；预期变化与推翻解释的条件。现有工具形状如下，变量全部来自当前任务：

```python
gan_fit(
    parent_card=selected_current_candidate_id,
    backend=selected_backend,
    overrides=explicit_changes_to_that_parent,
    plan={
        "parameters": evidence_supported_names,
        "bounds": physical_bounds_containing_the_actual_start,
        "selection": {"view_ids": current_raw_view_ids, "auxiliary": None},
        "solver": "least_squares",
        "difference_mode": "fixed",
        "linear_parameters": selected_linear_names,
        "log_parameters": selected_positive_log_names,
        "seconds": requested_seconds_within_available_budget,
    },
    reason=current_residual_and_why_this_changes_the_test,
    evidence=current_response_or_source_evidence_paths,
    expected=expected_response_and_what_would_refute_it,
)
```

这是变量模板。没有证据的 overrides、坐标或局部选择可以省略。联合策略省略 selection 即选择全部正式与辅助原始视图；显式选择子集时记录目的和完整评价范围。包含 Id–Vg 时，当前评分档案规定的 log 派生图同时计分；派生 `::log10` ID 不能作为仿真输入。

## 字段位置与拒绝语义

| 内容 | 正确位置 | 不应作出的推断 |
| --- | --- | --- |
| 后端 | 顶层 `backend` | 理由提到原生不等于执行原生 |
| 求解器、差分、坐标 | `plan.solver`、`plan.difference_mode`、`plan.diff_steps`、`plan.linear_parameters`、`plan.log_parameters` | 文字说“换方法”不改变执行器 |
| 结电容坐标 | `plan.junction_parameterization`，仅 CFD 或 CDSO | 放在顶层的请求被拒绝，不能记为该方法失败 |
| 当前父卡的局部改动 | 顶层 `overrides` | bounds 不负责把起点移到区间内 |
| 选图 | `plan.selection`；joint 策略省略 auxiliary 时包含两类，false 仅正式、true 仅辅助、null 两类 | 局部选图不能替代完整联合评价；正式评分始终单列 |
| 数值资源 | `plan.seconds`、可选 `max_nfev` | 申请上限不是实际运行时间或总仿真数 |

未知字段、错层字段、非法枚举、非有限数值和不合合同的参数组合会返回错误。修正后的新请求才是可执行动作；原被拒请求没有模型反证意义。不要把内部回执字段重新提交为公开工具参数。

## 返回后的执行证据

读取 `execution_contract.requested` 与 `execution_contract.applied`，确认实际后端、solver_policy、difference_mode、junction_parameterization、参数组及 resolved_selection，并检查 `verified`。applied.solver_policy 是执行策略，applied.solver 与 solver_sequence 才表示实际启动的算法；auto 不是一种算法。父卡与显式覆盖、申请及实际预算另以该动作保存的请求、首评和阶段记录核对。再读取阶段实际结果：

- `solver_diagnostics.requested_solver` 与 `applied_solvers`：auto 可能只运行 least_squares，只有列表中的求解器才算实际尝试。
- `optimizer_runs`、`numerical_status`、`stagnation_evidence`：区分容差停止、预算停止、剩余梯度、无可用差分和真实接受。applied_solvers 记录已启动算法，optimizer_runs 记录已完成者；已启动但没有有效候选的预算中断，不能记为方法已被有效反证。
- 实际差分步、参数移动、有效／失败评价、`jacobian-probes.jsonl`：区分探针产生的偶然最佳与优化轨迹取得的改善。
- 同卡保存响应、正式/辅助/联合完整分数与 `formal_best`、`joint_best`：局部或 asinh 搜索优者可能不同，完整任务目标决定晋升。

结果归纳为可核对的一句话，例如“当前母卡的两种数值方法已执行，联合组实际移动，CV 改善但 RF 退化，保留原正式 best 并检查共同电荷方向”。不把未执行、执行失败、局部无改善和物理解释被反证合并成一个结论。

## 证据适用范围

反证绑定完整母卡、激励、协议、开放组、坐标、范围及真实扰动。相关背景改变后，旧结论只描述旧背景。一次 xtol、若干短小组、零幅度下的形状探针、错误字段或没有返回候选的任务，都不证明机制穷尽或严格局部极小。

`gan_finish` 的可用性来自宿主 `finish_eligible`。未达到资格时继续选择仍有信息的动作；资格满足后按实际达标或预算原因收尾。预算与正式成绩以宿主记录为准，不能用累计时间估计虚构耗尽或提前结束。
