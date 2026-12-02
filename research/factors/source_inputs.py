"""Bounded source reads and raw factors used to reconstruct Eng5."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel
from . import legacy_data as legacy
CUTOFF = "2026-12-31"
RMS_WINDOW, RMS_MIN = 1260,252
READ_AUDIT = []

def bounded_excel(path):
    """Known wide rate tables: first row headers, first column observation dates."""
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.worksheets[0]
        it = sheet.iter_rows()
        headers = [cell.value for cell in next(it)]
        if len(set(headers)) != len(headers) or headers[0] not in ("date", "指标名称"):
            raise ValueError(f"Unexpected rate workbook layout: {path}")
        rows = []
        for cells in it:
            value = cells[0].value
            if value is None:
                continue
            try:
                day = pd.Timestamp(from_excel(value, book.epoch) if isinstance(value, (int, float)) else value)
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f"Unrecognized date in {path}: {value!r}")
            if pd.isna(day) or day > pd.Timestamp(CUTOFF):
                continue
            values = []
            for cell in cells[1:]:
                v = cell.value
                if v is not None and not isinstance(v, (int, float)):
                    raise ValueError(f"Non-numeric rate in {path} {cell.coordinate}: {v!r}")
                values.append(v * 100 if v is not None and "%" in cell.number_format else v)
            rows.append([day, *values])
        d = pd.DataFrame(rows, columns=headers).set_index(headers[0]).sort_index()
        d.index = pd.DatetimeIndex(d.index)
        d = d.astype(float)
        if d.index.has_duplicates:
            raise ValueError(f"Duplicate dates in {path}")
        assert (d.index <= pd.Timestamp(CUTOFF)).all()
        READ_AUDIT.append(dict(path=str(path), date_column=headers[0], rows=len(d),
                               max_returned_date=str(d.index.max()), filters=f"Excel date <= {CUTOFF} before numerical analysis"))
        return d
    finally:
        book.close()


def bounded_parquet(path, date_column, columns=None, extra_filters=()):
    """Never return post-cutoff values, including when the file contains them."""
    filters = [(date_column, "<=", pd.Timestamp(CUTOFF)), *extra_filters]
    d = pd.read_parquet(path, columns=columns, filters=filters)
    dates = pd.to_datetime(d[date_column] if date_column in d else d.index)
    assert dates.notna().all() and (dates <= pd.Timestamp(CUTOFF)).all()
    READ_AUDIT.append(dict(path=str(path), date_column=date_column, rows=len(d),
                           max_returned_date=str(dates.max()), filters=str(filters)))
    return d


def ts(path, date_column="date", columns=None):
    d = bounded_parquet(path, date_column, columns)
    if date_column in d:
        d = d.set_index(date_column)
    d.index = pd.to_datetime(d.index)
    assert not d.index.has_duplicates
    return d.sort_index()


def zero_rms(s):
    scale = s.pow(2).rolling(RMS_WINDOW, min_periods=RMS_MIN).mean().shift(1).pow(.5)
    return s.div(scale.clip(lower=1e-8)).replace([np.inf, -np.inf], np.nan)


def load_core(data_dir):
    """Same Core6 formulas as legacy, bounded reads; no unused Crisis4/raw Excel."""
    p = data_dir / "processed"
    cols = ["dxy_close", "global_012", "global_009", "global_010", "credit_012",
            "surprise_002", "surprise_003", "surprise_004", "target_observation_date"]
    d = ts(p / "aligned_daily_preview.parquet", "target_observation_date", cols)
    fred = ts(p / "fred_regime_extras.parquet", columns=["NFCI", "date"])
    dates = d.index

    def lag1(s):
        return s.dropna().sort_index().shift(1).reindex(dates, method="ffill")

    def lr(col):
        x = d[col].where(d[col] > 0).ffill()
        return np.log(x / x.shift(1))

    eq = (lr("global_012") - .5 * (lr("global_009") + lr("global_010"))).shift(1)
    nfci = fred.NFCI.dropna().diff(4)
    nfci.index += pd.Timedelta(days=7)
    factors = pd.DataFrame({
        "eq_us_eu_ewm20": legacy.soft_ewm(eq, 20),
        "oas_7_10_d20": lag1(d.credit_012).diff(20),
        "nfci_d4w": nfci.reindex(dates, method="ffill"),
        "cesi_rel_dxy_lvl": lag1(d.surprise_002) - .8 * lag1(d.surprise_003) - .2 * lag1(d.surprise_004),
    }, index=dates)
    cot = bounded_parquet(p / "cot/positions_weekly.parquet", "report_date",
                           ["cftc_code", "report_date", "trader_group", "net_share"])
    codes = cot.cftc_code.astype(str).str.strip().str.zfill(6)
    for code, tag in (("099741", "eur"), ("097741", "jpy")):
        sub = cot.loc[codes.eq(code) & cot.trader_group.eq("leveraged_funds")]
        s = sub.drop_duplicates("report_date", keep="last").set_index("report_date").net_share.sort_index()
        rank = (s.rolling(53, min_periods=53).rank(method="average") - 1) / 52
        factors[f"cot_{tag}_lev_rank52"] = legacy.align_cot_rank(rank, dates, True)
    z = pd.DataFrame({c: zero_rms(factors[c] - legacy.ECON_ZERO[c]) * legacy.FACTOR_SIGN[c]
                      for c in factors})
    assert z.shape[1] == 6
    return z.mean(axis=1, skipna=False).rename("core_ew"), d.dxy_close
