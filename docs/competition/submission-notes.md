# eda260358 V1.6 代码包

本包包含 Case1 / Case2 的运行代码、两题初始模型卡、题目清单与《作品设计报告》。设计报告介绍系统架构、建模方法和创新设计。

## 快速开始

使用 Linux x86_64、Python 3.12，进入解压目录下的 `code/`：

```bash
python -m pip install -r requirements-case12.lock
python scripts/case1_agent.py --version
```

编辑 `config/runtime.example.json`，填写本机 ngspice、OSDI、MeQLab、PMMS Python 和原生支持资源的位置。通过环境变量设置 `DEEPSEEK_API_KEY` 与 `PRIMARIUS_LICENSE_FILE`。

两题的初始卡与题目数据已由默认配置连接，无需另行填写输入路径。运行：

```bash
python scripts/experiments/case12_experiment.py launch --config config/case12-flash.example.json
```

默认两题各一路 Flash、每路 4 workers、4 小时预算，结果写入解压目录下的 `runs/case12-flash/`。再次运行时，在配置中更换为新的输出目录。

详细配置及原生支持资源准备见 `code/README-case12.md`。比赛结果在独立结果包中。

## 架构图与状态定义

设计报告分别说明建模闭环和实际状态机，并列出工具合同、关键状态与源码位置。可编辑 Mermaid 源码和矢量图位于 `code/docs/architecture/`。
