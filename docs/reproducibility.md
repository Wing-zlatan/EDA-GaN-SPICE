# 运行方式与方法说明

本项目获得 2026 中国研究生创“芯”大赛 EDA 精英挑战赛一等奖——菁英杯。本文介绍初赛开发过程、赛后默认卡复现，以及两题共用的校准方法。安装与运行命令见 [主 README](../README.md)。

## 1. 初赛开发与赛后复现

### 初赛期间的热启动

初赛期间，我们不断迭代 Agent 代码、诊断工具和数值优化流程。为了缩短每一轮代码验证的前期探索，从已有实验轨迹中挑选完整参数卡作为热启动起点。当时选用起点的误差大致在 **10%～20%**，Agent 分析残差、选择参数和方法，通过仿真持续优化。

热启动让开发过程更高效：每次更新代码后，可以较快进入需要检验的建模问题，观察新的诊断、求解或决策方式是否有效。

仓库保留了这些起点。每题的 `initial-card.json` 与 `pool/start1.json` 参数相同，可通过统一单任务入口直接使用。[case12-flash.example.json](../config/case12-flash.example.json) 提供六卡池运行方式：对默认卡和五张历史起点卡进行全量 ngspice 评价，选择当前联合误差最低的卡，再将该卡和已计算响应交给 Agent。实现见 [case12_experiment.py](../scripts/experiments/case12_experiment.py) 的 `select_initial_card` 与 `prepare`。

### 赛后的默认卡复现

比赛结束后，我们整理代码，并使用完全默认的初始卡重新运行 Case1 和 Case2。两题沿用同一套 Agent 闭环、数值优化器和误差计算，从默认参数出发开展自主校准。

[case12-coldstart.example.json](../config/case12-coldstart.example.json) 为两题直接指定 [Case1 默认卡](../inputs/case1/pool/default.json) 和 [Case2 默认卡](../inputs/case2/pool/default.json)。该示例使用单卡输入，未配置响应复用时，首次响应由本次运行计算。批次输入也支持 `reuse_evaluation`，仅复用参数卡、实际模型、工况和数值设置一致的有效响应；这不改变默认卡起点。

默认卡采用随仓库提供的 ASM-HEMT 参数默认值，并应用题目规定的几何、固定参数及模式。每图实际使用的尺寸、温度、激励和模型开关由 manifest 加载。参数声明见 [ASM Verilog-A](../nano31/models/asmhemt_101_0/asmhemt.va)，参数目录见 [model_parameters.json](../shared/gan_config/data/model_parameters.json)。

热启动与默认卡运行共用相同的方法指南、结构工具和候选管理流程，用户可根据复现或开发需求选择起点。

2026-12-02 的两题默认卡运行仅以平均误差低于 0.5% 为本次目标，达标后提前结束，详见 [简洁运行记录](reports/2026-12-02-coldstart-run.md)。这是赛后开源版本的复现记录，不是初赛实际运行轨迹。Case2 在 58 分 39 秒内达到 0.4759%，随后因满足目标而结束；可从保存的结果继续优化、进一步降低误差。本次成绩表示达标停止时的结果，不表示优化已达到精度下限，也不是用满 4 小时预算的结果。

## 2. 两题共用的校准流程

Case1 与 Case2 共用统一入口、Agent 状态图、工具动作、候选管理、数值优化器、仿真后端和图级误差计算。两题的数据及评估曲线通过各自的 manifest 接入，共享实现的位置见 [架构说明](architecture/README.md)。

| 项目 | Case1 | Case2 |
| --- | --- | --- |
| manifest 原始视图 | 71：41 正式、30 辅助 | 18：全部正式 |
| 数据类别 | Id–Vg、Id–Vd、Ig–Vg、CV、S 参数、Pulse | Id–Vg、Id–Vd、CV、S 参数 |
| 辅助数据 | 关闭陷阱和自热的辅助视图参与联合拟合 | 当前输入均为正式视图 |
| 尺寸、温度、固定项与模式 | 按本题 manifest 加载 | 按本题 manifest 加载 |
| 评分 profile | `case1_linear_idvg_log_floor_1e-12_v1` | `source_headers_idvg_log_floor_1e-12_v1` |
| 模型配置 | ASM101 参数校准 | ASM101 参数校准及串联电感检验 |

两份示例 profile 均增加 Id–Vg 对数评分视图，最终对应 Case1 的 51 个正式、40 个辅助评分视图，以及 Case2 的 21 个正式评分视图。完整数据见 [Case1 manifest](../inputs/case1/manifest.json) 和 [Case2 manifest](../inputs/case2/manifest.json)。

Case2 的电感适配器继承公共 ngspice 和原生求值器，扩展后的模型继续使用相同的拟合、评分和候选管理流程。旧 `case1_*` 路径保留为兼容入口，实际共享代码使用中性命名。

## 3. 误差计算与候选管理

对于评分视图 g，将图内全部响应曲线的样本合并，计算：

$$
E_g = \frac{\sqrt{\frac{1}{N_g}\sum_{i=1}^{N_g}(\hat y_{g,i}-y_{g,i})^2}}{\max_i|y_{g,i}|},
\qquad E = \frac{1}{G}\sum_{g=1}^{G}E_g.
$$

每图以参考响应的最大绝对值归一化，跨图逐图等权。原始测量值、响应符号和采样点保持一致。启用对数 Id–Vg profile 时，对参考和预测均使用 `log10(max(Id/A, 1e-12))`，再按相同图级规则评分。Pulse 电压列作为激励，响应列参与计分。实现见 [metrics.py](../scripts/experiments/metrics.py)。

正式、辅助和联合误差分别保存。`candidate_policy=joint` 按全部正式与辅助视图的等权均值维护 `best`；`formal_best` 单独记录正式最优。Case2 当前没有辅助图，联合误差与正式误差相同。

局部拟合可针对选定视图，并按需要使用 asinh 等辅助搜索项。每次动作结束后，对完整候选计算任务评分，作为候选比较和晋升依据。结果同时记录评分 profile、视图覆盖、仿真协议和后端。

## 4. 电感检验的形成与实现

此前一次 Case2 运行中，Agent 根据 RF 响应提出了外部串联电感检验。团队将这一思路整理为 GaN 建模的方法经验，纳入指南和结构工具，用于分析寄生电感与 ASM 核心参数之间的耦合。

### 结构选择

Agent 从纯 ASM 核心开始，可以先拟合核心、继续诊断，或按当前响应发起结构试验。`gan_structure` 提供三个动作：`retain_core` 保留纯核心，`test_series_inductance` 测试串联电感扩展，`test_pure` 测试撤回扩展。

Case2 批次配置采用 `enabled=true, port_policy=all_three`，检验 Lg、Ld、Ls 三端串联电感；Case1 配置采用纯 ASM 参数校准。相关实现见 [批次入口](../scripts/experiments/case12_experiment.py) 与 [工具服务](../gan_agent/service.py)。

在 `all_three` 下，三个电感一起进入候选，取正值并跨全部视图共享。后续可以只调核心、只调电感或联合拟合，也可以撤回整个扩展。底层模型格式同时支持电感子集。

### 电感估计与配对仿真

[case2_structure_diagnostics.py](../scripts/experiments/case2_structure_diagnostics.py) 将完整复数 S 参数转换到 Z，比较逆频率项与增加正比于频率项后的拟合，结合高频留出及跨偏置响应分析电感趋势。

有明确趋势的支路使用当前数据估计值；其余支路按已支持的电感尺度与测量频率比构造弱正起点，随后通过完整任务拟合进一步检验。试验尺度和最终电感值由当前数据及数值求解确定。

结构动作固定同一张 ASM 核心，生成扩展网表并进行完整任务配对评价。Agent 根据响应和评分决定保留、调整或撤回扩展。最终导出包含实际元件值与端子连接的完整电路。实现见 [case2_series.py](../scripts/experiments/case2_series.py) 和 [jobs.py](../gan_agent/jobs.py)。

## 5. 运行预算与记录

两份示例均采用 DeepSeek Flash，每题 4 workers、4 小时主任务预算，其中预留 900 秒用于最终评价。主任务时钟在任务激活时开始；热启动配置先在准备阶段完成卡池评价。复用响应的运行耗时不包含被复用响应的历史计算时间。准备和运行分别记录：

默认卡示例以 0.5%（`mean_rms_target=0.005`）为当前验收目标，历史卡池示例保留 0.05%。Case1 同一完整候选的正式及联合平均误差均须低于目标；Case2 无辅助视图，两者相同。推荐机制组、工程窗口和逐参数差分见 Agent 方法指南及参数目录；这些建议不改变默认卡数值、评分公式、固定条件和模型硬域。完整评估通过且达到目标可提前结束，否则在原预算内继续。

| 阶段 | 保存内容 |
| --- | --- |
| 起点准备 | 输入配置、卡池评价、选中卡及实际仿真请求数 |
| Agent 运行 | 模型调用、token 用量、数值用量、墙钟时间、动作轨迹 |
| 最终交付 | 完整参数卡、电路、全量响应、评分、后端及结束原因 |

[case12-coldstart.example.json](../config/case12-coldstart.example.json) 使用默认卡直接进入任务；[case12-flash.example.json](../config/case12-flash.example.json) 增加卡池准备阶段。比较两种起点时，可保持数据、评分、模型配置、worker 数和最终后端一致，分别查看准备时间、主任务时间及误差轨迹。

## 6. 仿真后端与结果文件

批次配置和单任务入口默认 `final_backend=ngspice`，搜索和最终全量评价均使用 ngspice。比赛使用的 MeQLab/PMMS 许可证已经过期，当前开源复现采用 ngspice。持有有效许可证时，可显式选择 `native`；单任务使用 `--final-backend native`。结果中的 `verified_backend` 记录实际验证后端，`native_verified` 标记原生验证状态。

`target_pass_count` 统计按任务配置达到目标的数量，`native_target_pass_count` 统计其中经过原生验证的数量。

| 产物 | 内容 |
| --- | --- |
| `experiment.json`、`preparation.json` | 批次配置、准备行为及起点策略 |
| `initial-pools/<case>/selection.json` | 热启动卡池评价与选中卡 |
| 各题 `input/`、`agent.json`、`runtime-config.json` | 输入快照、任务配置与运行环境 |
| 各题 `state.json`、`events.jsonl` | 候选、工作卡、留优结果、预算与动作轨迹 |
| 各题 `jobs/` | 每次数值动作的卡、响应、评分和日志 |
| `model-usage.json`、请求记录、会话断点 | 模型调用、用量与恢复状态 |
| 批次 `final-summary.json` | 完成状态、最终结果与汇总 |

## 7. 比赛资料

[比赛资料目录](competition/README.md) 保留原作品设计报告、提交说明和版本记录。旧入口与当前共享实现的对应关系见 [架构说明](architecture/README.md)。
