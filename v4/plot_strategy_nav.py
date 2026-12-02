"""Plot the two V4 rules on the same NAV and drawdown axes."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v4.strategy import daily_returns
from src.metrics import slice_nav_and_stats

START_DATE = "2023-01-01"  # 在 VS Code 点 Run 时使用，可改成任意起始日期

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end")
    parser.add_argument("--horizon", type=int, choices=[5, 20], default=5)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    curves = daily_returns(args.horizon)
    end = pd.Timestamp(args.end) if args.end else curves["DXY"][0].index.max()
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(12, 7),
                                      gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    for (name, (net, pos)), color in zip(curves.items(), ["#0f766e", "#c46716", "#64748b"]):
        nav, dd, stats = slice_nav_and_stats(net, pos, pd.Timestamp(args.start), end)
        top.plot(nav, color=color, label=f"{name}  {stats['tot_ret']:+.2%}")
        bottom.plot(dd*100, color=color)
        print(name, f"NAV {nav.iloc[-1]:.5f}, Sharpe {stats['sharpe']:.3f}")
    layer = "H5d" if args.horizon == 5 else "H20d + 60d brake"
    top.set_title(f"V4 InvVol_3Y | {layer} | {nav.index.min():%Y-%m-%d} to {nav.index.max():%Y-%m-%d}")
    top.set_ylabel("NAV")
    top.legend()
    bottom.set_ylabel("Drawdown (%)")
    for ax in (top, bottom):
        ax.grid(alpha=.2)
    out = HERE / "outputs" / f"nav_H{args.horizon}_{nav.index.min():%Y%m%d}_{nav.index.max():%Y%m%d}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print(out)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
