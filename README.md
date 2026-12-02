# EDA-GaN-SPICE

**2026 中国研究生创“芯”大赛 EDA 精英挑战赛一等奖——菁英杯获奖项目。**

EDA-GaN-SPICE 是面向 GaN HEMT 紧凑模型校准的 Agent 系统，以 MIT 协议开源。系统结合 ASM-HEMT 101、SPICE 仿真和数值优化，根据数据残差与模型方程自主选择校准动作，完成参数拟合、候选比较和完整模型导出。

Case1 与 Case2 共用 Agent 闭环、优化器和误差计算，通过任务配置接入不同的数据、几何、模式、辅助约束与电路结构。仓库提供 eda260358 获奖方案的运行代码、两题输入、方法指南和比赛技术报告。

**复现默认使用 ngspice。比赛使用的 MeQLab/PMMS 许可证已经过期，当前开源复现使用 ngspice 完成搜索和最终全量评价。** 原生接口保留，持有有效许可证的用户可显式启用。

## 开发过程与运行起点

系统支持默认卡冷启动和历史卡热启动。初赛开发采用误差约为 **10%～20%** 的历史完整参数卡加快代码迭代；赛后使用模型默认参数重新运行两题，检验从默认起点开展自主校准的过程。两种起点使用同一套 Agent、数值优化器和评分方法：

| 配置 | 输入策略 | 用途 |
| --- | --- | --- |
| [case12-coldstart.example.json](config/case12-coldstart.example.json) | 每题直接使用 `pool/default.json`，从默认卡开始仿真和校准 | 赛后默认卡复现 |
| [case12-flash.example.json](config/case12-flash.example.json) | 全量评价默认卡与五张历史起点卡，选择联合误差最低者作为起点 | 复用比赛期间的热启动流程 |

Case2 的三端串联电感检验由 Agent 在此前运行中提出，已纳入方法指南与结构工具。Agent 根据 RF 响应选择检验时机，通过同核心电路对照决定结构取舍，并联合校准电感与核心参数。运行配置、评分方式与实现细节见 [运行方式与方法说明](docs/reproducibility.md)。

2026-12-02 的赛后默认卡复现仅以平均误差低于 **0.5%** 为本次目标，达到后即提前结束；这份记录不是初赛实际运行轨迹。两题均通过 ngspice 完整评价：Case1 正式／联合平均误差为 **0.0932%／0.0699%**，Case2 为 **0.4759%**。Case2 仅运行约 **59 分钟**便达标，可以从该结果继续优化、进一步降低误差；本次停止值不代表可达到的最低误差。配置、耗时与关键进展见 [简洁运行记录](docs/reports/2026-12-02-coldstart-run.md)。

## 安装与运行环境

原提交验证环境为 Linux x86_64、Python 3.12.13。在仓库根目录安装 Python 依赖：

```bash
python -m pip install -r requirements-case12.lock
python scripts/gan_agent.py --version
python scripts/gan_agent.py --help
```

仿真需要支持 OSDI 的 ngspice 和 ASM-HEMT 101 对应的 OSDI 文件。仓库提供 ASM Verilog-A 与 include 源文件。ngspice 的获取、安装与编译配置见[官方源码仓库指引](https://ngspice.sourceforge.io/gitaccess.html)和[官方安装说明](https://ngspice.sourceforge.io/download.html)，模型编译与加载见 [OSDI/OpenVAF 官方说明](https://ngspice.sourceforge.io/osdi.html)。

按本机安装位置编辑 [runtime.example.json](config/runtime.example.json)：

| 字段 | 含义 |
| --- | --- |
| `ngspice_executable` | ngspice 可执行文件 |
| `osdi_model` | ASM-HEMT 101 对应的 OSDI 文件 |

默认 ngspice 模式只需配置以上两个实际路径。其余原生资源字段保留示例值即可；启用原生接口时再按下方说明填写。

也可将配置另存为 `config/runtime.local.json`，并把所用批次配置的 `runtime_config` 指向它。配置中的相对路径均按该配置文件所在目录解析。

模型统一使用 DeepSeek，通过环境变量 `DEEPSEEK_API_KEY` 提供 API 凭据。运行配置保存接口和本机资源位置。

## 运行两题

首次验证可使用默认卡冷启动配置：

```bash
python scripts/experiments/case12_experiment.py launch --config config/case12-coldstart.example.json
```

复用比赛 warm-start 流程时使用：

```bash
python scripts/experiments/case12_experiment.py launch --config config/case12-flash.example.json
```

两份示例均默认使用 ngspice，每题一路 DeepSeek Flash、每路 4 workers、4 小时主任务预算，包含 900 秒最终核对预留。默认卡配置的 `mean_rms_target=0.005` 对应平均误差目标 0.5%；历史卡池配置保留 0.0005（0.05%）。目标是停止与验收条件，实际是否达到以完整同卡评价为准。

`launch` 返回批次 PID，各题结果写入独立子目录，批次完成后生成 `final-summary.json`。`root` 必须指向新的输出目录；示例中的 `../../runs/...` 相对于 `config/` 解析，位于仓库父目录下的 `runs/`。再次运行时应更换 `root`，保留原有证据。

批次入口也支持先 `prepare --config ...`、再 `run --root <批次目录>`。单卡冷启动的 `prepare` 只准备输入；包含 `card_pool` 的热启动 `prepare` 会先运行全量仿真进行起点择优。

本项目仅在 DeepSeek 上进行了测试，默认使用 `deepseek-flash`。可通过各路 `model` 选择账户可用的 DeepSeek 模型，`base_url` 用于配置 DeepSeek 接口地址。

`final_backend` 默认值为 `ngspice`。完成全量评价后，结果中的 `verified_backend` 为 `ngspice`，`native_verified` 为 `false`，记录实际使用的验证后端。

## 统一单任务入口

[scripts/gan_agent.py](scripts/gan_agent.py) 是公共入口，两个 Case 都使用它。例如，单独准备一项 Case1 冷启动任务：

```bash
python scripts/gan_agent.py prepare \
  --root ../runs/case1-coldstart \
  --manifest inputs/case1/manifest.json \
  --initial-card inputs/case1/pool/default.json \
  --runtime-config config/runtime.example.json \
  --wall-seconds 14400 --numerical-seconds 14400 \
  --final-reserve-seconds 900 --workers 4
python scripts/gan_agent.py run --root ../runs/case1-coldstart
```

单任务默认使用 ngspice。Case2 使用自己的 manifest 和初始卡，几何、模式与模型许可随任务加载。

`inspect --root ...` 查看保存状态，`stop --root ...` 由宿主在运行边界响应停止请求。旧入口 `scripts/case1_agent.py` 保留兼容，调用相同的共享实现，见 [README-case12.md](README-case12.md)。

## 校准与候选管理

每张图内，将全部响应样本共同计算 RMSE，再除以该图参考响应的最大绝对值；多张图逐图等权。评分 profile 决定是否增加 Id–Vg 对数视图。两题共用评分实现，按各自数据和配置生成完整目标。

示例使用 `candidate_policy=joint`：正式与可信辅助视图共同约束同一张完整模型卡，分别报告正式、辅助和联合误差。`working` 承接探索，`best` 按完整联合误差留优，`formal_best` 单独保留正式最优。没有辅助视图时，联合误差与正式误差相同。

局部拟合可以显式选择视图子集，候选晋升依据完整任务评价。求解器支持有界最小二乘、IRLS、按响应尺度选择差分和结电容条件化；使用哪些参数、范围与方法由当前动作请求决定。数值层在既定 workers 内执行差分和候选评价，最终交付保持同一卡、同一完整电路及其对应响应。ngspice 搜索结果和 MeQLab/PMMS 原生验证分别记录。

任务参数目录规定 `0 ≤ UB ≤ 1×10⁻¹⁵`，上下端点均包含。Agent 可以在此定义域内调整拟合窗口，但不能扩大硬边界；初始卡、参数覆盖和拟合窗口的越界请求均由宿主拒绝。目录中的 `search_lower/search_upper` 是域内搜索建议，不替代硬边界。

## 离线回归验证

安装上述依赖后，在仓库根目录运行：

```bash
python -B -m unittest discover -s tests -v
```

回归测试覆盖新旧入口、两题共享评分、默认卡准备、指南装载、后端验收、批次汇总、导出清单和工作进程归属，可在离线环境中执行。

## 可选的 MeQLab/PMMS 原生验证

持有有效 MeQLab/PMMS 许可证时，可将批次配置的 `final_backend` 设为 `native`；单任务使用 `--final-backend native`。

在 runtime 配置中填写 `meqlab_home`、`native_support`、`pmms_python`、`display`、`xauthority` 和 `license_guard`，并设置许可证环境变量 `PRIMARIUS_LICENSE_FILE`。准备支持资源还需要 JDK，`native_support` 应指向尚未存在的目录：

```bash
python scripts/prepare_case12_runtime.py --runtime-config config/runtime.example.json --pmms /absolute/path/pmms.exe
```

该命令使用本机厂商资源与仓库 Java 源码准备原生支持。并行运行原生批次时，为每路配置互不重叠的 GUI/engine 端口。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [docs/reproducibility.md](docs/reproducibility.md) | 开发过程、运行起点、共享方法、评分与实验记录 |
| [docs/architecture/README.md](docs/architecture/README.md) | 共享闭环、状态机与当前源码对应 |
| [docs/competition/README.md](docs/competition/README.md) | 比赛提交报告与版本资料 |
| `gan_agent/` | Agent 状态图、工具服务、工作进程与方法指南 |
| `scripts/experiments/` | 批次运行、求解、诊断、评分与仿真适配 |
| `inputs/case1/`、`inputs/case2/` | 题目 manifest、默认卡与历史起点卡 |
| `shared/gan_config/` | 共享模型目录、固定项和协议定义 |
| `nano31/models/asmhemt_101_0/` | 随提交提供的模型源码、include 与许可证 |

## 开源协议

本项目代码采用 [MIT License](LICENSE) 开源，欢迎使用、研究和改进。第三方模型和组件保留各自的许可证：ASM-HEMT 使用 [ECL-2.0](nano31/models/asmhemt_101_0/LICENSE.txt)，Nano31 使用 [MIT](nano31/LICENSE)。

比赛版本记录见 [docs/competition/source-revision.json](docs/competition/source-revision.json)，当前版本由本仓库 Git 提交记录。
