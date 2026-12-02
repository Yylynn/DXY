# V4 研究流程

从 `DXY_V4` 目录运行。所有数据路径均相对于该目录解析，输出默认写入 research/outputs。

E3 与 Core6 共用 `factors/legacy_data.py` 中的 COT 生效日。常规周沿用观测日后移 7 个自然日的规则。2023 年初和 2025 年末补发的各期持仓，还须等到公布后的首个 DXY 交易日才能使用。2025 年采用 12 月 9 日更新的补发日程。[CFTC 历史公告](https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm)

## 分类与职责

| 文件 | 职责 |
|---|---|
| factors/source_inputs.py | 按截止日期读取 parquet 与 EURIBOR 原始 Excel，按发布延迟、交易日历构造 Core6 原始因子。 |
| factors/legacy_data.py | 原版宏观数据对齐、COT 延期发布修正、Core6 含当日 RMS。保留原标签流程使用的数据构造口径。 |
| factors/eng5.py | 重建八个定向 soft3 因子与 E1–E5，另生成 20 日方向评估标签。E2 此时保存信用分支，进入执行层后合成相对利率分支。 |
| features/wavelet.py | 最近 64 日对数收益的 db2 三级分解，滚动末端 A3/D3、120 日路径及 linear20 的 5 日/20 日路径摘要。 |
| features/legacy_frame.py | 保存旧版构造函数，用于维持原模型的预热起点。 |
| features/macro.py | 生成完整截至截止日的 Core6 support、support_change 和 A3 趋势方向。 |
| labels/pivots.py | independent_outcomes 峰谷识别、20 日标签与标签成熟日期。训练使用这里的标签。 |
| models/tcn.py | 原版因果卷积块、TCN120 与训练函数。保留原网络和超参数。 |
| models/monthly.py | 月初扩展训练集，仅使用已成熟标签，分别训练 linear20、tcn120，等权合成 ens50，并计算各自的月度 Q75。 |
| rebuild.py | 串联以上步骤，调用 src/backtest.py 回放策略、src/metrics.py 计算评估指标。 |

## 运行方式

安装回放和研究依赖。

    python -m pip install -r research/requirements.txt

仅重建因子。

    python research/rebuild.py --stage factors

仅生成 A3/D3、Core6 特征和峰谷标签。

    python research/rebuild.py --stage features

完整运行因子、特征、标签、三模型预测和策略评估。

    python research/rebuild.py --stage all

只重训一个指定区间时，仍使用该区间之前的完整历史进行预热和训练。例如重训 2023–2026 年，可运行以下命令。

    python research/rebuild.py --stage train --start 2023-01-01 --end 2026-10-16 --output research/outputs/2023_2026

--cutoff 控制能够读取的观测数据上限，默认 2026-12-31。--start 和 --end 控制预测及评估区间。--stage train 也会重新构造所需因子和特征。每月固定训练 12 轮，不调整超参数。不同区间建议使用各自的 --output 目录。

## 输出

- eng5_rebuilt.parquet 保存八项因子、五组得分和方向评估标签。
- features_labels.csv 保存状态、Core6 特征、峰谷标签和成熟日期。
- wavelet_inputs.npz 保存对齐后的 120×2 A3/D3 序列和对应日期。
- daily_retrained.csv 保存三个模型的概率、Q75、报警及峰谷标签。
- linear20_portfolio.csv、tcn120_portfolio.csv、ens50_portfolio.csv 保存选定区间的净收益和仓位。
- summary.csv 保存选定区间及逐年的报警命中率、召回率、AUC 和策略指标。

执行层使用重建的 eng5 得分和重新训练的报警。选定预测区间开始之前，沿用各模型对应的历史报警以接续跨年未到期分仓。截止日期和预测区间均须在包内价格及执行日历的覆盖范围内。

## 来源与一致性

本目录从原 V4 实际使用的函数整理而来。原始来源主要为 screen_new_fx_factors_pre2023.py、run_core8_direction_models.py、eng5_dynamic_core.py、run_dxy_20d_crisis4_regime_dev.py、train_dxy_core_a3_four_states.py、run_dxy_price_tcn.py、run_dxy_wavelet_tcn.py、compare_dxy_peak_risk_lookbacks_pre2016.py 与 run_blind_2023_2026_independent.py。迁移中调整了本地导入和数据路径，并增加统一入口。

原版迁移时已核验全历史 E1–E5 及 2012 年 1 月三个模型的概率、Q75 和报警。包内 data 继续保存当时的结果。当前研究代码采用补充后的 COT 日期，首次受影响的信号日为 2023-02-07。重建结果可与原版存档逐日比较。
