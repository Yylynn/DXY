"""Rebuild V4 factors, price features, labels, monthly forecasts and portfolio."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from research.factors import legacy_data
from research.factors.eng5 import build_eng5
from research.features.macro import causal_frame
from research.features.wavelet import price_inputs
from research.labels.pivots import build_risk_labels, independent_outcomes
from research.models.monthly import fit_monthly
from src.backtest import load_backtest_inputs, simulate_r2a_variant, eval_net_ret
from src.metrics import slice_nav_and_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("factors", "features", "train", "all"), default="all")
    parser.add_argument("--cutoff", default="2026-12-31")
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--end", default="2026-10-16")
    parser.add_argument("--output", type=Path, default=ROOT / "research/outputs")
    args = parser.parse_args()
    if pd.Timestamp(args.start) > pd.Timestamp(args.end) or pd.Timestamp(args.end) > pd.Timestamp(args.cutoff):
        parser.error("Require start <= end <= cutoff.")
    torch.set_num_threads(1)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rebuilt = None
    if args.stage in ("factors", "all", "train"):
        rebuilt, close = build_eng5(args.cutoff)
        rebuilt.to_parquet(out / "eng5_rebuilt.parquet")
        print(f"Rebuilt factors through {close.index.max():%Y-%m-%d}", flush=True)
    if args.stage == "factors":
        return

    data, close = legacy_data.build_all_data(args.cutoff, correct_cot_publications=True)
    frame, curve = causal_frame(data, close)
    sequence = price_inputs(close, curve, frame)
    sides = {side: independent_outcomes(curve, side) for side in (-1, 1)}
    labels, maturity = build_risk_labels(curve.index, frame.index, frame.state, sides, horizon=20)
    frame.assign(risk_y=labels, risk_end=maturity).to_csv(out / "features_labels.csv")
    np.savez_compressed(out / "wavelet_inputs.npz", sequence=sequence, dates=frame.index.to_numpy())
    if args.stage == "features":
        return

    # Reuse the same execution code, redirecting only the rebuilt engine source.
    from unittest.mock import patch
    with patch("src.backtest.load_eng5_frame", lambda cutoff: rebuilt.loc[:cutoff]):
        bases, market, state, _, vol = load_backtest_inputs()
    market = market.loc[:args.cutoff]
    dates = market.loc[args.start:args.end].index
    if dates.empty:
        parser.error("No execution dates in the selected range.")
    np.testing.assert_array_equal(frame.state.loc[dates], state.loc[dates])
    macro = frame[["support", "support_change"]].to_numpy()
    forecast = fit_monthly(sequence, macro, frame, labels, maturity, dates)
    forecast.to_csv(out / "daily_retrained.csv")

    archived = pd.read_csv(ROOT / "data/daily_3_independent_2012_2026.csv", index_col=0, parse_dates=True)
    rows = []
    for name in ("linear20", "tcn120", "ens50"):
        # Archived alerts before the requested start preserve incoming tranches.
        alarm = archived[name + "_alert"].reindex(market.index).copy()
        alarm.loc[dates] = forecast[name + "_alert"].astype(bool)
        weights = simulate_r2a_variant(bases["InvVol_3Y"].loc[market.index], state.loc[market.index], alarm, "R2a_Soft", 5)
        net, position = eval_net_ret(weights, market, vol.loc[market.index], cost_bps=2, brake_win=0)
        pd.DataFrame(dict(net_return=net.loc[dates], position=position.loc[dates])).to_csv(out / f"{name}_portfolio.csv")
        for tag, subset in [("all", forecast), *forecast.groupby(forecast.index.year)]:
            valid = subset.dropna(subset=["risk_y"])
            alerts = valid[name + "_alert"].astype(bool)
            hits = int(valid.loc[alerts, "risk_y"].sum())
            _, _, stats = slice_nav_and_stats(net, position, subset.index[0], subset.index[-1])
            rows.append(dict(model=name, period=tag, scored=len(valid), alerts=int(alerts.sum()), hits=hits,
                             events=int(valid.risk_y.sum()), base=valid.risk_y.mean(),
                             precision=hits / alerts.sum() if alerts.any() else np.nan,
                             recall=hits / valid.risk_y.sum() if valid.risk_y.sum() else np.nan,
                             auc=roc_auc_score(valid.risk_y, valid[name]) if valid.risk_y.nunique() == 2 else np.nan,
                             **stats))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
