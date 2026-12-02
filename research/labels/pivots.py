"""Independent A3 peak/trough outcomes and label maturity dates."""
import numpy as np
import pandas as pd

def independent_outcomes(curve: pd.Series, side: int):
    n = len(curve)
    v = side * curve.to_numpy(dtype=float)
    u = curve.diff(5).abs().shift(1).rolling(252).median().to_numpy(dtype=float)
    valid = np.flatnonzero(np.isfinite(u) & (u > 0))
    known = np.full(n, -1, dtype=int)
    flags = np.zeros(n, dtype=bool)
    if len(valid) == 0:
        return known, flags

    start = int(valid[0])
    known[:start] = np.arange(start)
    anchor, peak, trigger = start, None, None

    for i in range(start, n):
        if peak is None:
            if v[i] <= v[anchor]:
                anchor = i
            elif v[i] - v[anchor] >= 3.0 * u[i]:
                peak = i
            if peak != i:
                known[i] = i
            continue

        if v[i] > v[peak]:
            known[peak] = i
            peak, trigger = i, None
        else:
            known[i] = i

        if trigger is None:
            if v[peak] - v[i] >= 2.0 * u[peak]:
                trigger = i
        elif v[i] >= v[peak] - u[peak]:
            trigger = None
        elif i - trigger == 5:
            flags[peak] = True
            known[peak] = i
            anchor = peak + int(np.argmin(v[peak : i + 1]))
            peak = trigger = None

    return known, flags


def build_risk_labels(
    curve_index: pd.DatetimeIndex,
    frame_index: pd.DatetimeIndex,
    state: pd.Series,
    side_states: dict,
    horizon: int = 20,
):
    n_curve = len(curve_index)
    n_frame = len(frame_index)
    pos_in_curve = curve_index.get_indexer(frame_index)
    st = state.to_numpy()

    risk_y = np.full(n_frame, np.nan)
    risk_end = pd.Series(pd.NaT, index=frame_index)

    for i in range(n_frame):
        p = int(pos_in_curve[i])
        s = st[i]
        if p < 0 or s not in (1, -1) or p + horizon > n_curve:
            continue
        known, flags = side_states[int(s)]
        wf = flags[p : p + horizon]
        wk = known[p : p + horizon]
        if wf.any():
            valid_conf = wk[wf]
            valid_conf = valid_conf[valid_conf >= 0]
            if len(valid_conf) == 0:
                continue
            end_pos = max(p + horizon - 1, int(valid_conf.min()))
            if end_pos < n_curve:
                risk_y[i] = 1.0
                risk_end.iloc[i] = curve_index[end_pos]
        else:
            if (wk < 0).any():
                continue
            end_pos = max(p + horizon - 1, int(wk.max()))
            if end_pos < n_curve:
                risk_y[i] = 0.0
                risk_end.iloc[i] = curve_index[end_pos]

    return pd.Series(risk_y, index=frame_index), risk_end
