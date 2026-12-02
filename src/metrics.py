"""Return, drawdown and performance statistics for the V4 report."""
import numpy as np
import pandas as pd


def slice_nav_and_stats(daily_ret: pd.Series, pos_s: pd.Series | None, start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> tuple[pd.Series, pd.Series, dict]:
    sub = daily_ret.loc[start_dt:end_dt].dropna()
    if len(sub) < 2:
        raise ValueError(f"区间 {start_dt.date()} ~ {end_dt.date()} 内有效交易日不足。")

    nav = (1.0 + sub).cumprod()
    dd = nav / nav.cummax() - 1.0

    n = len(sub)
    tot_ret = float(nav.iloc[-1] - 1.0)
    ann_ret = float((1.0 + tot_ret) ** (252.0 / n) - 1.0)
    ann_vol = float(sub.std() * np.sqrt(252.0))
    sharpe = float(sub.mean() / sub.std() * np.sqrt(252.0)) if sub.std() > 0 else 0.0
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if mdd < 0 else np.nan
    ann_to = float(pos_s.loc[sub.index].diff().abs().fillna(0.0).mean() * 252.0) if pos_s is not None else 0.0
    return nav, dd, dict(
        n=n, tot_ret=tot_ret, ann_ret=ann_ret, ann_vol=ann_vol,
        sharpe=sharpe, mdd=mdd, calmar=calmar, ann_to=ann_to,
    )
