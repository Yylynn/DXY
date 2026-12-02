"""Original warm-up frame used by the historical peak-risk pipeline."""
import numpy as np
import pandas as pd
from ..factors import legacy_data as exp
from .wavelet import multiscale
CUTOFF="2026-12-31"
FEATURES=["state","support","support_change"]

def label_window(h, state, unit):
    """h covers t-5..t+20 in cumulative log-A3 units; orient along the known state."""
    oriented = state*(h-h[5])
    future = oriented[5:]
    pivot = int(np.argmax(future))
    incoming = future[pivot]-oriented[:6].min()
    endpoint = future[-3:].mean()
    giveback = future[pivot]-endpoint
    if pivot <= 17 and incoming >= unit and giveback >= max(unit, incoming/2):
        return 1., pivot
    # An already substantial pullback at the end without a confirmed turn remains ambiguous.
    if endpoint >= unit and giveback < max(unit,incoming/2) and future[-1] >= unit:
        return 0., pivot
    return np.nan, pivot


def construct(inputs=None):
    data, close = exp.build_all_data(CUTOFF) if inputs is None else inputs
    windows = np.lib.stride_tricks.sliding_window_view(np.diff(np.log(close.to_numpy())),64)
    a = pd.Series([multiscale(w.copy())[-1,0] for w in windows],index=close.index[64:])
    curve = a.cumsum()
    sign = np.sign(a)
    state = sign.where(sign.ne(0) & sign.eq(sign.shift())).ffill()
    unit = curve.diff(5).abs().shift(1).rolling(252).median()
    d = pd.DataFrame({"a3":a,"curve":curve,"state":state,"unit":unit})
    d["end"] = d.index.to_series().shift(-20)
    y = pd.Series(np.nan,index=d.index)
    pivots = pd.Series(pd.NaT,index=d.index,dtype="datetime64[ns]")
    for i in range(5,len(d)-20):
        if not (unit.iat[i]>0 and np.isfinite(state.iat[i])):
            continue
        turn,k = label_window(curve.iloc[i-5:i+21].to_numpy(),state.iat[i],unit.iat[i])
        y.iat[i] = turn
        if turn==1:
            pivots.iat[i] = d.index[i+k]
    d["turn"],d["pivot_date"] = y,pivots
    cols = [c for c in exp.FACTOR_SIGN if c not in exp.CRISIS4_COLS]
    z = exp.build_econ0_rms5y(data,cols,np.array([exp.FACTOR_SIGN[c] for c in cols]))
    score=pd.Series(z.mean(axis=1),index=data.index)
    d["support"],d["support_change"]=state*score,state*score.diff(5)
    d["actual"]=np.where(d.turn.isna(),"unconfirmed",decode(d.state,d.turn))
    return d.dropna(subset=FEATURES+["end"]),curve


def decode(state,turn):
    return np.where(state>0,np.where(turn==1,"up_to_down","up_continue"),
                    np.where(turn==1,"down_to_up","down_continue"))
