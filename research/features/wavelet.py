"""Causal db2 wavelet reconstruction and 120-session price inputs."""
import numpy as np
import pandas as pd
import pywt
WINDOW=64

def multiscale(window):
    """One window only; each reconstructed column retains its original time grid."""
    assert window.shape == (WINDOW,)
    coeffs = pywt.wavedec(window, "db2", mode="symmetric", level=3)
    bands = []
    for selected in range(len(coeffs)):
        partial = [c if i == selected else np.zeros_like(c) for i, c in enumerate(coeffs)]
        bands.append(pywt.waverec(partial, "db2", mode="symmetric"))
    return np.column_stack(bands)


def price_inputs(close, curve, frame, *, orient=True):
    """Each daily band is the last reconstructed return known at that close."""
    returns = np.diff(np.log(close.to_numpy()))
    bands = np.array([multiscale(w.copy())[-1, :2]
                      for w in np.lib.stride_tricks.sliding_window_view(returns, WINDOW)])
    dates = close.index[WINDOW:]
    assert dates.equals(curve.index)
    np.testing.assert_allclose(bands[1:, 0], curve.diff().to_numpy()[1:], atol=1e-12)
    pos = dates.get_indexer(frame.index)
    if (pos < 119).any():
        raise ValueError("Insufficient 120-day price history for aligned feature dates")
    seq = bands[pos[:, None] + np.arange(-119, 1)]
    return seq * frame.state.to_numpy()[:, None, None] if orient else seq


def summaries(seq, macro, scales):
    features = [macro]
    for days in scales:
        path = seq[:, -days:].cumsum(axis=1)
        end = path[:, -1]
        features.extend((end, np.maximum(0, path.max(axis=1))-end,
                         end-np.minimum(0, path.min(axis=1))))
    return np.column_stack(features)
