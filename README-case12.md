# Case1 / Case2 运行指引

本文件衔接比赛提交包与当前开源版本的运行方式。安装、环境配置和统一 CLI 见 [README.md](README.md)，起点选择与复现实验说明见 [docs/reproducibility.md](docs/reproducibility.md)。

## 入口对应

| 原提交名称 | 当前公共入口或说明 |
| --- | --- |
| `scripts/case1_agent.py` | `scripts/gan_agent.py`；旧脚本作为兼容入口保留，支持相同的单任务命令 |
| `config/case12-flash.example.json` | 保留比赛 warm-start 配置：每题从默认卡与五张历史卡组成的池中全量评价择优 |
| 默认卡冷启动 | 使用 `config/case12-coldstart.example.json`，每题直接读取 `pool/default.json` |
| 原压缩包的 `code/` | 当前 Git 仓库根目录；本文与主 README 中的命令均从仓库根目录运行 |

## 运行比赛配置

```bash
python -m pip install -r requirements-case12.lock
python scripts/case1_agent.py --version
python scripts/experiments/case12_experiment.py launch --config config/case12-flash.example.json
```

两份批次配置默认使用 ngspice。比赛使用的 MeQLab/PMMS 许可证已经过期，复现按 [主 README 的环境配置](README.md#安装与运行环境) 设置 ngspice、OSDI 和模型 API 环境变量即可。每个批次使用新的输出 `root`。

初赛期间，团队持续迭代 Agent 和数值工具，并从历史实验轨迹中选择起点以加快迭代。当时所选热起点的初始误差约为 10%–20%，后续由 Agent 继续完成参数校准。`case12-flash.example.json` 保留这套起点池全量评价与择优流程。

赛后提供了默认卡复现配置 `case12-coldstart.example.json`，沿用同一套 Agent 校准方法，从模型默认参数加题目固定项开始自主校准。已完成的两题运行见 [2026-12-02 简洁运行记录](docs/reports/2026-12-02-coldstart-run.md)。

## 输入准备与共享校准流程

单任务入口的 `prepare` 准备完整输入，并可对显式提供的兼容响应重新评分。批次入口读取 `card_pool` 时，`prepare` 先调用仿真器逐张全量评价起点，再准备正式任务；使用单张默认卡时直接准备该卡。

两题共用 Agent 闭环、数值求解器和误差公式，分别按任务配置加载数据范围、评分视图、几何与模式、辅助约束以及模型权限。Case2 的三端串联电感方法来自此前 Agent 探索，团队将其整理为可复用的候选结构，由当前 RF 证据和真实电路对照决定后续校准动作。
