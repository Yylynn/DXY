"""Reconstruct the eight oriented factors and five engine scores."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import source_inputs as source


def build_eng5(cutoff):
    components = []
    rms = source.zero_rms

    def scaled_factor(values):
        score = 3 * np.tanh(rms(values) / 3)
        components.append(score)
        return score

    data = source.legacy.DATA_DIR
    with patch.object(source, "CUTOFF", cutoff), patch.object(source, "zero_rms", scaled_factor):
        core, close = source.load_core(data)
        rates = source.bounded_excel(next(data.glob("*央行利率*.xlsx")))
        column = next(c for c in rates if "EURIBOR" in c and c.endswith(":1个月"))
        euribor = rates[column].dropna()
        weekly = source.bounded_parquet(
            data / "processed/observations.parquet", "observation_date",
            ["observation_date", "value"], [("series_id", "==", "bank_005")],
        ).set_index("observation_date").value.dropna().sort_index().pct_change(4, fill_method=None)

    factors = pd.concat(components, axis=1)
    factors.columns = [c for c in source.legacy.FACTOR_SIGN if c not in source.legacy.CRISIS4_COLS]
    factors = factors.mul(pd.Series(source.legacy.FACTOR_SIGN).reindex(factors.columns))
    np.testing.assert_allclose(core, factors.mean(axis=1, skipna=False), equal_nan=True)
    weekly.index += pd.Timedelta(days=10)
    factors["bank_005_pct4w"] = 3 * np.tanh(rms(weekly.reindex(close.index, method="ffill")) / 3)
    euribor = euribor.reindex(euribor.index.union(close.index)).ffill().reindex(close.index)
    factors["euribor_1m_d20"] = 3 * np.tanh(rms(euribor.shift(1).diff(20)) / 3)

    for name, columns in (
        ("E1_EqMacro", ["eq_us_eu_ewm20", "cesi_rel_dxy_lvl"]),
        ("E2_CreditFin", ["oas_7_10_d20", "nfci_d4w"]),
        ("E3_COT", ["cot_eur_lev_rank52", "cot_jpy_lev_rank52"]),
    ):
        values = .5 * (factors[columns[0]] + factors[columns[1]])
        scale = np.sqrt(values.pow(2).shift(1).rolling(1260, min_periods=252).mean())
        factors[name] = 3 * np.tanh((values / scale.replace(0, np.nan)) / 3)
    factors["E4_BankCI"] = factors.bank_005_pct4w
    factors["E5_EurShort"] = factors.euribor_1m_d20
    factors["dxy_return_20d"] = close.shift(-21) / close.shift(-1) - 1
    factors["direction_end"] = close.index.to_series().shift(-21)
    factors["actual_up"] = factors.dxy_return_20d.gt(0).astype(float).where(factors.dxy_return_20d.notna())
    return factors, close
