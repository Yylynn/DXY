"""Frozen V4 historical inputs, signal aggregation and execution."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from .run_eng5_mute_pre2023 import load_eng5_frame

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-12-31"


def find_file(candidates: list[str], glob_name: str) -> Path:
    for c in candidates:
        p = ROOT / c
        if p.exists():
            return p
    found = sorted((ROOT / "data").rglob(glob_name))
    if found:
        return found[0]
    raise FileNotFoundError(f"未找到文件 {glob_name}，请确认在项目根目录运行。")


def _load_shifted_yield(csv_path: Path, dxy_index: pd.DatetimeIndex) -> pd.Series:
    """原始 2Y 利率表 -> 独立 shift(1) 防时差穿越 -> ffill 对齐 DXY 日历。"""
    s = (
        pd.read_csv(csv_path, parse_dates=["date"])
        .sort_values("date")
        .drop_duplicates("date")
        .set_index("date")["yield_2y_pct"]
        .astype(float)
    )
    return s.shift(1).reindex(dxy_index, method="ffill")


def causal_rms_soft3(s: pd.Series, sign: float = 1.0, win: int = 1260, min_p: int = 252) -> pd.Series:
    """严格因果 Econ0_RMS5Y (shift(1)) + 3 * tanh(z / 3) 软压缩。"""
    x = s.astype(float)
    rms = np.sqrt((x ** 2).shift(1).rolling(win, min_periods=min_p).mean())
    z = (x / rms.replace(0.0, np.nan)) * float(sign)
    return 3.0 * np.tanh(z / 3.0)


def compute_vol_scale(close_s: pd.Series, sigma_tgt: float = 0.08, span: int = 20, l_max: float = 1.0) -> pd.Series:
    r1d = close_s.pct_change()
    ann_vol = r1d.ewm(span=span, min_periods=span).std() * np.sqrt(252.0)
    return (sigma_tgt / ann_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=l_max).fillna(1.0)


def eval_net_ret(tw: pd.Series, close_s: pd.Series, vs: pd.Series, cost_bps: float = 2.0, brake_win: int = 0, brake_scale: float = 0.5):
    r1d = close_s.pct_change().fillna(0.0)
    base_ew = tw * vs
    if brake_win > 0:
        sh_pos = base_ew.shift(1).fillna(0.0)
        sh_r = sh_pos.shift(1).fillna(0.0) * r1d - (cost_bps / 10000.0) * sh_pos.diff().abs().fillna(0.0)
        roll_cum = (1.0 + sh_r).rolling(brake_win).apply(np.prod, raw=True) - 1.0
        mult = pd.Series(np.where(roll_cum < 0.0, brake_scale, 1.0), index=close_s.index)
    else:
        mult = pd.Series(1.0, index=close_s.index)
    pos = (base_ew * mult).shift(1).fillna(0.0)
    net = pos.shift(1).fillna(0.0) * r1d - (cost_bps / 10000.0) * pos.diff().abs().fillna(0.0)
    return net, pos


def roll_rms_norm(s: pd.Series, win: int = 756) -> pd.Series:
    rms = np.sqrt((s.shift(1) ** 2).rolling(win, min_periods=126).mean()).replace(0.0, np.nan)
    return (s / rms).clip(-3.0, 3.0)


def simulate_r2a_variant(
    eng5: pd.Series,
    state: pd.Series,
    alarm: pd.Series,
    mode: str = "R2a",
    horizon: int = 5,
) -> pd.Series:
    n = len(eng5)
    e_arr = eng5.to_numpy(dtype=float)
    s_arr = state.to_numpy(dtype=float)
    a_raw = alarm.to_numpy(dtype=bool)

    if mode == "R0":
        a_arr = np.zeros(n, dtype=bool)
    elif mode == "R2a_2D":
        # 严格因果：连续 2 个交易日亮红灯（且同向状态）才触发
        a_arr = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if a_raw[i] and a_raw[i - 1] and (s_arr[i] == s_arr[i - 1]):
                a_arr[i] = True
    else:
        a_arr = a_raw

    tranches = []  # [dir, size, age, halved]
    tw = np.zeros(n, dtype=float)

    for i in range(n):
        nxt = []
        for td, ts, ta, th in tranches:
            ta += 1
            if ta >= horizon:
                continue
            if a_arr[i] and (not th):
                if mode == "R2_Both":
                    # 双向红灯无差别老仓减半
                    ts *= 0.5
                    th = True
                elif mode in ("R2a", "R2a_Soft", "R2a_2D") and (td == s_arr[i]):
                    ts *= 0.5
                    th = True
            nxt.append([td, ts, ta, th])
        tranches = nxt

        if np.isfinite(e_arr[i]) and e_arr[i] != 0.0:
            nd = 1.0 if e_arr[i] > 0 else -1.0
            ns = 1.0 / horizon
            if a_arr[i]:
                if mode in ("R2a", "R2a_2D") and (nd == s_arr[i]):
                    ns = 0.0
                elif mode == "R2a_Soft" and (nd == s_arr[i]):
                    ns *= 0.5
                elif mode == "R2_Both":
                    # 双向红灯无差别新仓减半
                    ns *= 0.5
            if ns > 0.0:
                tranches.append([nd, ns, 0, False])

        tw[i] = sum(t[0] * t[1] for t in tranches)
    return pd.Series(tw, index=eng5.index)


def load_backtest_inputs():
    data = load_eng5_frame(CUTOFF)
    di = pd.read_csv(
        find_file(["outputs/eng5_timing/daily_inputs.csv", "daily_inputs.csv"], "daily_inputs.csv"),
        index_col=0, parse_dates=[0],
    ).sort_index()
    rd = pd.read_csv(
        find_file(
            [
                "outputs/blind_2023_2026_independent/daily_3_independent_2012_2026.csv",
                "daily_3_independent_2012_2026.csv",
            ],
            "daily_3_independent_2012_2026.csv",
        ),
        index_col=0, parse_dates=[0],
    ).sort_index()

    us = _load_shifted_yield(find_file(["us_2y.csv", "data/us_2y.csv"], "us_2y.csv"), data.index)
    de = _load_shifted_yield(find_file(["de_2y.csv", "data/de_2y.csv"], "de_2y.csv"), data.index)
    jp = _load_shifted_yield(find_file(["jp_2y.csv", "data/jp_2y.csv"], "jp_2y.csv"), data.index)

    e2_old = data["E2_CreditFin"]

    sp_g2 = 0.8 * (us - de) + 0.2 * (us - jp)
    rate_d20 = causal_rms_soft3(sp_g2 - sp_g2.shift(20), sign=1.0)
    g_rate = pd.Series(expit(2.0 * (us - 2.0)), index=data.index)
    e2_new = (1.0 - g_rate) * e2_old + g_rate * rate_d20

    idx = di.index.intersection(rd.index).intersection(data.index)
    engines = data[["E1_EqMacro", "E2_CreditFin", "E3_COT", "E4_BankCI", "E5_EurShort"]].copy()
    engines["E2_CreditFin"] = e2_new
    bases = {
        "Mean_Sign": engines.mean(axis=1, skipna=False).loc[idx],
        "InvVol_3Y": engines.apply(roll_rms_norm, win=756).mean(axis=1, skipna=False).loc[idx],
    }
    assert np.isfinite(pd.DataFrame(bases)).all().all()
    close_s = di.loc[idx, "close"]
    state_s = di.loc[idx, "a3_dir"]
    alarm_s = rd.loc[idx, "ens50_alert"].astype(bool)
    vs1 = compute_vol_scale(close_s)
    return bases, close_s, state_s, alarm_s, vs1
