# 已实现的方法与证据入口

按当前残差和数值回执选择方法；可跳过、组合或回访。所有候选保持当前模型方程、测量协议、正式图级 RMS 与 log 定义。没有历史数值、阶段编号或统一小参数组上限。

## 默认推进、低收益退出和并行

默认 `solver="least_squares"`、`difference_mode="fixed"`。仅在实际差分异常或求解停滞的证据支持时显式选择下文强化方法，不要求每次动作都叠加它们。

`plan.progress` 默认 `window_seconds=300`、`relative_gain=0.001`、`absolute_gain=1e-8`。搜索 best loss 的累计改善超过 `max(absolute_gain, abs(anchor_loss)*relative_gain)` 才更新进展窗口；窗口内没有这种改善则保存最佳卡和响应并返回全图评价。IRLS 用相同幅度标准判断每轮进展，连续三轮无实质改善退出。这是求解资源分配，不改变正式评分或验收阈值。

大联合组显式估算一次完整 Jacobian 加真实候选处理的耗时，低收益窗口应至少容纳数轮求解；通常先用 600～1200 秒，耗时更长时相应增加，不把 60 秒套到所有组。阶段 `seconds` 也必须容纳这些轮次。若 `low_yield_window_best_preserved` 时只有一两次 Jacobian，这是窗口过短的证据：允许从本次保存的最佳完整卡延长窗口继续同组求解，无需为重新提交而强行更换机制。精修中收益幅度很小时，可依据轨迹显式降低 `relative_gain`（例如 1e-4）和 `absolute_gain`（例如 1e-9）；这也会降低 IRLS 的每轮实质改善门槛。是否值得续接仍以实际有效探针、迭代和剩余预算判断。

低收益判断仅在完整 Jacobian 之后的联合候选评价完成时，或一整轮 IRLS 候选处理完成时执行；差分列和求导尚未完成时不触发。总阶段硬截止仍在每次实际评价前检查。`progress-boundaries.jsonl` 保存实际判断边界，回执区分已开始与已完成的 Jacobian。

`plan.parallel_differences=true` 默认批量并行各参数的第一差分探针；后续按需的反向、缩步与尺度检查仍按依赖执行。ngspice 每候选只用一个工况 worker，总并发不超过该次 workers；评分、最佳卡和轨迹在主线程按参数顺序处理。`false` 用于等价串行对照。原生后端或未提供批量接口的坐标适配器保持串行，实际容量见 `solver_diagnostics.parallel_differences.capacity`。

## 数值停止仍有方向：bounded_irls 与 auto

执行入口：`gan_fit(plan={..., "solver": "bounded_irls"})`；可选 `"least_squares"` 或 `"auto"`。auto 先运行 least_squares，在 xtol/ftol 等停止且仍有剩余梯度时，用同阶段剩余时间转入 bounded_irls；没有触发或没有时间时不冒称回退已经执行。

bounded_irls 在当前点冻结逐图 RMS 权重，使用列尺度、多个阻尼与步长的真实响应来选择可行候选。这为病态、尺度混杂的当前目标提供另一种实际搜索方法。它保留参数 bounds、线性／log 坐标、同一正式残差和已请求的 asinh 辅助，不是另一种评分制度，也不保证逃离所有局部极值。

回查 `solver_diagnostics.applied_solvers`、`optimizer_runs`、`numerical_status` 和 `stagnation_evidence`，并检查有效候选、正式代价与真实位移。`max_nfev` 在 least_squares 是 SciPy 函数评价上限，在 bounded_irls 是主迭代上限；Jacobian 和阻尼／步长候选另计。`seconds` 约束同阶段全部求解，换算法不重置预算。

## 物理扰动失配：response_scaled 差分

执行入口：`plan.difference_mode="response_scaled"`；`"fixed"` 保留指定归一化步长。response_scaled 按当前线性／log 坐标的物理相对尺度构造候选步长，比较真实 h 与 h/2 的列一致性，保留实际选择和失败条件。它不是随机放大扰动，也不把极小响应自动称为噪声底。

`diff_step` 和逐参数 `diff_steps` 仍可请求。最终采用的物理变化以阶段 `actual_diff_steps` 和 `jacobian-probes.jsonl` 为准。范围变化会改变解码，零幅度会屏蔽形状，相关背景变化会使旧差分失效。无有效差分列时应记录失败并选择可行背景或组合，不填零导数，也不声称机制不存在。

## CV 形状不对：当前曲线特征候选

执行入口：`gan_query(kind="charge_hypotheses", card=chosen_candidate_id)`。独立离线资源是 `charge_hypotheses.analyze_charge_hypotheses(manifest, parameters, predictions)`；输入只能是当前任务清单、当前完整父卡及其保存响应。查询不运行仿真，返回 `views` 中的观测特征、有限 `hypotheses`、局部 `overrides` 与反证条件。

当 Cgs 随 Vds 的过渡位置／宽度不对，工具从当前参考减预测的变化分位数和零交叉构造不同形状；尚无预测时使用参考形状。ASM 的名义温度 fringe 分支为 `hypmax(CFGD0-CFGD*Vds, 1e-25, CFGDSM)`，对应 knee=(CFGD0−1e-25)/CFGD、width=sqrt(CFGDSM)/CFGD。CFGD 为零时先用当前 CV 变化量给可观测幅度，不能只调被屏蔽的 CFGD0/CFGDSM。温度项、内禀电荷和外接电路可能改变实际映射，必须真实验证。

当协议明确采用源极激励、Vgs 为负且 Cds 有观测域内最低点，独立 overlap 分支给出 `VDSATCV²=2*Vmin²−3*Vgs*Vmin`。工具采用当前最低点及相邻实测偏置形成候选，不使用固定电压网格。其他电荷分支可移动或掩盖该最低点；单参数失败不能结束耦合分析。

选择能区分当前问题的一项局部 overrides，用明确同母卡的 `gan_evaluate` 或有证据的 `gan_fit` 检验。若局部响应支持形状解释，可以从该工作候选与相关电荷幅度、形状及 RF 参数联合拟合。数据产生的多个形状可以保留为独立工作分支，逐一使用完整正式目标比较；不混合不同卡的局部最优响应，不因某分支局部胜出自动覆盖正式 best。

## 小组反复补偿：扩大同目标耦合组

执行入口仍是 `gan_fit` 的 `parameters`、`bounds` 和正式 selection。相关域交替好坏、旧探针只改变幅值或多列响应相似时，联合当前数据能约束的机制；没有任意参数数量上限。先前分块提供选参证据，不构成冻结其余背景的义务。较大组需要足够的 Jacobian 和候选预算，别让大量极短任务的时间上限制造“没有方向”的假象。

已有结与常量电容补偿证据时，可加 `plan.junction_parameterization="CFD"` 或 `"CDSO"`，同时开放 CJ0 与该真实常量；物理 bounds 不变，映射条件与反证见 `/guides/candidates.md`。方法换成实际执行回执之后，再比较同一正式目标；新名称本身没有科学意义。

## 持续停滞：一次大规模联合搜索

任务允许在持续停滞后选择一轮大规模联合搜索。这是一项可选决策，没有固定触发顺序，也不要求重复完成其他工具。停滞依据同后端、同完整任务目标的实际进展判断；观察窗口应覆盖多次完整 Jacobian 和真实候选处理。未另行规定时，可参考连续 1800 秒相对改善不足 0.1%（ratio 0.001），并根据实际求解耗时说明判断依据。该参考值用于资源分配，不是验收目标，不附加某张起点卡或特定误差水平的准入条件。

从本任务保存的 `events.jsonl`、完整候选评分、阶段 `phase.json`、`joint-best.json` 与 `formal-best.json` 和 `trajectory.jsonl` 读取时间与实际进展。令 E_old 为观察窗口起点已经取得的同后端按任务策略选定的完整 best，E_now 为当前按任务策略选定的完整 best，在 E_old>0 时计算 `(E_old-E_now)/E_old`；缺少有效锚点或尚未容纳完整求解时，不宣称持续停滞。拟合内部已经改善但尚未登记的完整候选也要计入；局部选图或 asinh 附加损失、不同后端、不同评分集合不能混入。模型等待和阶段间隔属于墙钟，但短时日志不变不等于停滞证据；不要专门空等凑满窗口。

条件成立且本路尚未执行过这轮搜索时，使用当前完整 best 为母卡，查当前 `gan_query(kind="parameters", card="best")` 和模型定义，开放全部允许调整的连续模型参数，联合所有正式与可信辅助视图 `selection={"auxiliary": null}`；题目没有辅助图时自然只包含正式图。保留题目固定项、几何、离散模式及模型硬域；被固定关闭的分支和当前数据没有输出定义的参数明确列出排除原因，不能再按惯用小组或任意参数数量上限删减其余可调参数。当前启用分支中幅度为零的参数不自动排除；检查幅度与形状耦合，需要有限激活时用有依据且合法的显式 overrides。已有外接电路的可调元件一并纳入，纯核心不因此强制增加结构。

各参数工程窗口容纳真实母卡，范围、线性/log 坐标和有效差分依据当前模型与本路证据确定，不复制历史答案。通常申请 1800～3600 秒，并按大组实际耗时选用 900～1800 秒低收益窗口及较小收益门槛（例如 relative_gain=1e-4、absolute_gain=1e-9）。使 max_nfev 足以容纳多轮求解；总墙钟、模型预算和最终原生验收预留仍由当前合同约束，不增加总预算。预算不足完整长阶段时，明确缩短原因或不执行，不能挤掉最终验收。

通过普通 `gan_fit` 提交，在 reason 中明确写入 `stagnation_full_search`，记录观察窗口与锚点、两端完整正式、辅助和联合误差、相对收益、全部开放项和排除原因。查询本任务历史确认该标记没有已执行动作；请求被拒绝且未执行不算一次。执行后保留原 best 与探索工作卡，按同一完整任务目标比较；数值失败保留具体证据，不通过删图、改评分或重复大搜索解决。

## 搜索优者、联合优者与正式优者分开保存

局部 CV/RF、asinh 辅助或抽稀可以帮助探索。数值层独立保留 `formal_best` 和 `joint_best`，不会让搜索附加损失覆盖已经观察到的完整目标优者。联合晋升需要同一卡的全部已知正式与辅助视图；搜索后端与原生后端分别维护有效成绩。没有完整响应时补齐评价，已有有效同卡响应则复用。

失败保留其范围：数值层停止、映射无效、无真实差分、局部改善被全量反对，各自指向不同下一步。母卡关键耦合改变后，重新审视旧结论，不能从未成功执行的尝试宣判模型极限。
