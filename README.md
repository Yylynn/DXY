# DXY V4 最终报告与历史回放

本包对应原版 V4，采用 eng5 InvVol_3Y、A3+D3 ens50 的 20 日峰谷预警、H5d、R2a_Soft 与 Vol_L1。预测日截至 2026-10-16。

## 回放与研究流程

历史回放直接读取保存的五组因子得分和模型预测，再计算信号合成、分仓、减仓、波动率调整、交易成本和净值。这部分代码放在 src 与 v4 中。

research 文件夹包含基于包内数据的完整重建流程，从因子构造与可用日期对齐，到 A3/D3 小波重构、峰谷标签、Core6 特征、月度模型训练和策略评估。数据入口包含 data/processed 中已经整理好的历史宽表、周频持仓和观测表，以及 data 下的原始 Excel 表。更新到新的交易日时，需要先按现有字段补充这些输入数据。

## 目录结构

```text
DXY_V4/
├── DXY_V4_Final.md          方法报告
├── DXY_V4_Print.html        浏览器打印预览
├── print.css               字号、页边距、列宽和分页样式
├── preview-report.ps1      将 Markdown 转成打印预览
├── requirements.txt        Python 依赖
├── research/               因子、特征、标签、模型训练与评估
├── data/                   完整保留的历史数据与模型输出
├── src/
│   ├── run_eng5_mute_pre2023.py  读取历史五组因子得分
│   ├── backtest.py              信号合成、分仓、风险控制与收益计算
│   └── metrics.py               净值、回撤和分期指标
└── v4/
    ├── strategy.py         组合回放入口
    ├── plot_strategy_nav.py 净值与回撤绘图入口
    └── outputs/            报告图片与回放生成的图片
```

## 数据如何进入回测

| 输入 | 内容与用途 |
|---|---|
| data/eng5_history.parquet | 已构造的 E1–E5 历史得分，其中 E2 保存信用分支得分，回放时再合成信用与相对利率分支。 |
| data/rates_2y/ 中的美、德、日两年期收益率 CSV | 计算美外利差的 20 日变化，以及 E2 两个分支的切换权重。 |
| data/daily_inputs.csv | 提供 DXY 收盘价与当日 A3 趋势方向。 |
| data/daily_3_independent_2012_2026.csv | 保存 linear20、tcn120、ens50 的历史概率、Q75 门槛与报警，以及标签和成熟日期。策略使用 ens50_alert。 |
| data/ 下的原始表格与 processed 数据 | 保留研究使用的历史数据来源，方便追溯因子和模型输入。 |

主调用顺序如下。

1. [v4/plot_strategy_nav.py](v4/plot_strategy_nav.py) 解析起止日期，调用 [v4/strategy.py](v4/strategy.py) 的 daily_returns。
2. strategy 调用 [src/backtest.py](src/backtest.py) 的 load_backtest_inputs。它读取五组得分、利率、价格、A3 方向与存档报警，重算 E2 分支混合和 InvVol_3Y 合成信号，并估计波动率乘数。
3. simulate_r2a_variant 按信号方向逐日开立分仓，执行报警时的新仓折扣、老仓减半及到期退出，输出基础净仓位。
4. eval_net_ret 将净仓位乘以波动率乘数，按下一交易日收盘生效的时序计收益，并扣除单边 2 bp 的净调仓成本。
5. [src/metrics.py](src/metrics.py) 的 slice_nav_and_stats 计算指定区间的净值、回撤、年化收益、夏普和换手，绘图入口据此生成图片。

daily_returns 返回 R2a、R2a_Soft 和 DXY 三组逐日结果，每组包含收益序列与仓位序列。DXY 的仓位项为空。报告主策略是 horizon=5 对应的 R2a_Soft；horizon=20 会启用 60 日回撤刹车，用于额外对照。

## 阅读与排版

报告正文为 DXY_V4_Final.md。用浏览器打开 DXY_V4_Print.html。

## 回放策略

在本目录打开终端，用 Python 安装依赖并运行。依赖版本来自已验证的项目环境。

    python -m pip install -r requirements.txt
    python v4/plot_strategy_nav.py --start 2012-01-01 --end 2026-10-16 --horizon 5 --no-show

脚本输出 R2a、R2a_Soft 和 DXY 的统计信息，并在 v4/outputs 生成净值图。报告主策略为 R2a_Soft。全期复核结果为累计收益 115.0334%、夏普 1.0312。

历史模型输出保存在 data/daily_3_independent_2012_2026.csv，因子组得分保存在 data/eng5_history.parquet。重建入口和完整研究步骤见 [research/README.md](research/README.md)。

## 重建因子并重新训练

在本目录安装研究依赖。以下全流程命令会重新训练选定月份的 linear20 和 tcn120，并合成 ens50。默认配置为原 V4 的 A3+D3 输入、20 日标签、月度重训和 Q75。

    python -m pip install -r research/requirements.txt
    python research/rebuild.py --stage all

也可以先运行一个月，检查本机环境和结果。

    python research/rebuild.py --stage all --start 2012-01-01 --end 2012-01-31 --output research/outputs/first_month

重建文件写入指定输出目录。报告和默认回放使用 data 中的原版 V4 存档。研究代码补充了 2023 年和 2025 年 COT 延期发布日期，重新运行时，受影响日期的 E3、Core6 和模型结果可能与原版存档不同。
