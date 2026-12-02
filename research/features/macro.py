"""As-of Core6 support features, preserving the original warm-up boundary."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from ..factors import legacy_data
from . import legacy_frame
direction=SimpleNamespace(base=legacy_frame)

def causal_frame(data, close):
    raw, curve = direction.base.construct((data, close))
    # construct() drops the last 20 dates for an unrelated forward target.
    # Compute the three causal columns through cutoff, checking all overlapping rows.
    sign = np.sign(curve.diff())
    state = sign.where(sign.ne(0) & sign.eq(sign.shift())).ffill()
    exp = direction.base.exp
    cols = [c for c in exp.FACTOR_SIGN if c not in exp.CRISIS4_COLS]
    z = exp.build_econ0_rms5y(data, cols, np.array([exp.FACTOR_SIGN[c] for c in cols]))
    core = pd.Series(z.mean(axis=1), index=data.index)
    frame = pd.DataFrame(dict(state=state, support=state*core, support_change=state*core.diff(5))).dropna()
    start = max(raw.index[0], curve.diff(5).abs().shift().rolling(252).median().first_valid_index())
    frame = frame.loc[start:]
    overlap = raw.index.intersection(frame.index)
    np.testing.assert_allclose(raw.loc[overlap,frame.columns], frame.loc[overlap])
    return frame, curve
