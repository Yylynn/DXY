"""Expanding monthly linear20, TCN120 and equal-probability ensemble."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features.wavelet import summaries
from .tcn import _fit_tcn_with_train


def fit_monthly(seq, macro, frame, labels, maturity, dates):
    features = summaries(seq, macro, (5, 20))
    assert seq.shape[1:] == (120, 2) and features.shape[1] == 14
    assert np.isfinite(seq).all() and np.isfinite(features).all()
    result = pd.DataFrame(index=dates)
    result["state"] = frame.state.reindex(dates)
    result["risk_y"] = labels.reindex(dates)
    result["risk_end"] = maturity.reindex(dates)
    values = labels.to_numpy()
    months = list(result.groupby(result.index.to_period("M")))
    for number, (month, days) in enumerate(months, 1):
        train = np.flatnonzero(maturity.lt(month.start_time) & labels.notna())
        test = frame.index.get_indexer(days.index)
        assert len(train) >= 200 and (test >= 0).all()
        assert maturity.iloc[train].max() < month.start_time
        linear = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        linear.fit(features[train], values[train])
        linear_train = linear.predict_proba(features[train])[:, 1]
        linear_test = linear.predict_proba(features[test])[:, 1]
        tcn_train, tcn_test = _fit_tcn_with_train(seq, macro, values, train, test, epochs=12)
        probabilities = {
            "linear20": (linear_train, linear_test),
            "tcn120": (tcn_train, tcn_test),
            "ens50": ((linear_train + tcn_train) / 2, (linear_test + tcn_test) / 2),
        }
        result.loc[days.index, "base"] = values[train].mean()
        for name, (p_train, p_test) in probabilities.items():
            threshold = np.quantile(p_train, .75)
            result.loc[days.index, name] = p_test
            result.loc[days.index, name + "_cut"] = threshold
            result.loc[days.index, name + "_alert"] = p_test >= threshold
        print(f"{number}/{len(months)} {month} train={len(train)}", flush=True)
    return result
