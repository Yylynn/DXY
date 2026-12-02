"""Original data alignment and Core6 construction, with package-local paths."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "processed"

ECON_ZERO = {
    "eq_us_eu_ewm20": 0.0,
    "oas_7_10_d20": 0.0,
    "nfci_d4w": 0.0,
    "cesi_rel_dxy_lvl": 0.0,
    "cot_eur_lev_rank52": 0.5,
    "cot_jpy_lev_rank52": 0.5,
    "oas_slope_d20": 0.0,
    "cp_tbill_d60": 0.0,
    "bank_ci_pct4w": 0.0,
    "em_vs_us_eq60": 0.0,
}
FACTOR_SIGN = {
    "eq_us_eu_ewm20": +1.0,
    "oas_7_10_d20": +1.0,
    "nfci_d4w": +1.0,
    "cesi_rel_dxy_lvl": +1.0,
    "cot_eur_lev_rank52": -1.0,
    "cot_jpy_lev_rank52": -1.0,
    "oas_slope_d20": +1.0,
    "cp_tbill_d60": +1.0,
    "bank_ci_pct4w": +1.0,
    "em_vs_us_eq60": -1.0,
}
CRISIS4_COLS = ["oas_slope_d20", "cp_tbill_d60", "bank_ci_pct4w", "em_vs_us_eq60"]

def load_parquet_ts(path):
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def read_raw_table(path, cutoff_date):
    if path.suffix.lower() == ".csv":
        raw = None
        for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
            try:
                raw = pd.read_csv(path, encoding=enc, low_memory=False)
                break
            except Exception:
                continue
        if raw is None:
            raise RuntimeError(f"无法读取 CSV: {path}")
    else:
        raw = pd.read_excel(path)

    date_col = raw.columns[0]
    dt = pd.to_datetime(raw[date_col], errors="coerce")
    df = raw.loc[dt.notna()].copy()
    df.index = dt.loc[dt.notna()]
    df = df.drop(columns=[date_col]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.loc[:cutoff_date]


def find_col(df, keywords):
    for c in df.columns:
        if all(k in str(c) for k in keywords):
            return c
    return None


def soft_ewm(ret, span=20, vol_window=60):
    vol = ret.shift(1).rolling(vol_window, min_periods=vol_window).std(ddof=1).clip(lower=1e-8)
    z = 3.0 * np.tanh((ret / vol) / 3.0)
    return z.ewm(span=span, adjust=False, min_periods=span).mean() * np.sqrt(span)


def align_cot_rank(rank, dates, correct_publications):
    effective = rank.index + pd.Timedelta(days=7)
    if correct_publications:
        # CFTC 6745-13: first catch-up release on Oct 25, then batches in
        # weeks of Oct 28 and Nov 4. Use the following weekday when only a
        # batch week is known. Also defer the Nov 2012 corrected snapshot
        # (CFTC Historical Special Announcements, Dec 5 2012).
        overrides = {
            "2012-11-27": "2012-12-06", "2013-10-01": "2013-10-28",
            "2013-10-08": "2013-11-04", "2013-10-15": "2013-11-04",
            "2013-10-22": "2013-11-11", "2013-10-29": "2013-11-11",
            # CFTC 7864-19. Use the weekday after the scheduled catch-up
            # releases (allow for the Presidents Day reporting delay).
            "2018-12-24": "2019-02-04", "2018-12-31": "2019-02-06",
            "2019-01-08": "2019-02-11", "2019-01-15": "2019-02-13",
            "2019-01-22": "2019-02-19", "2019-01-29": "2019-02-21",
            "2019-02-05": "2019-02-25", "2019-02-12": "2019-02-27",
            "2019-02-19": "2019-03-04", "2019-02-26": "2019-03-06",
        }
        # CFTC Historical Special Announcements, 2023 ION backlog and
        # 2025 shutdown (revised Dec 9 schedule). Values are publication
        # dates. Use the first DXY session strictly after publication and
        # retain the usual seven-calendar-day floor.
        published = {
            "2023-01-31": "2023-02-24", "2023-02-07": "2023-03-03",
            "2023-02-14": "2023-03-08", "2023-02-21": "2023-03-10",
            "2023-02-28": "2023-03-14", "2023-03-07": "2023-03-16",
            "2023-03-14": "2023-03-21",
            "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21",
            "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
            "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09",
            "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
            "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17",
            "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
            "2025-12-23": "2025-12-29",
        }
        for report, release in published.items():
            overrides[report] = max(pd.Timestamp(report) + pd.Timedelta(days=7),
                                    pd.Timestamp(release) + pd.Timedelta(days=1))
        effective = pd.DatetimeIndex([pd.Timestamp(overrides.get(day.strftime("%Y-%m-%d"), default))
                                      for day, default in zip(rank.index, effective)])
    available = pd.Series(rank.to_numpy(), index=effective)
    assert available.index.is_monotonic_increasing
    return available[~available.index.duplicated(keep="last")].reindex(dates, method="ffill")


def build_all_data(cutoff_date, *, correct_cot_publications=True):
    df = load_parquet_ts(OUT_DIR / "aligned_daily_preview.parquet").loc[:cutoff_date].copy()
    fred_r = load_parquet_ts(OUT_DIR / "fred_regime_extras.parquet").loc[:cutoff_date].copy()
    fred_c = load_parquet_ts(OUT_DIR / "fred_crisis_extras.parquet").loc[:cutoff_date].copy()

    dates = df.index
    close = df["dxy_close"].astype(float)

    def clean_lag1(s):
        return s.dropna().sort_index().shift(1).reindex(dates, method="ffill")

    def lag7_weekly(s):
        sc = s.dropna().sort_index().copy()
        sc.index = sc.index + pd.Timedelta(days=7)
        return sc.reindex(dates, method="ffill")

    def log_ret_col(col):
        p = df[col].where(df[col] > 0).ffill()
        return np.log(p / p.shift(1))

    # --- 1. Core6 常态因子 ---
    spx_ret = log_ret_col("global_012").shift(1)
    eq_us_eu = spx_ret - 0.5 * (log_ret_col("global_009") + log_ret_col("global_010")).shift(1)
    oas_7_10 = clean_lag1(df["credit_012"])
    nfci_s = fred_r["NFCI"].dropna().sort_index()
    us, eu, jp = clean_lag1(df["surprise_002"]), clean_lag1(df["surprise_003"]), clean_lag1(df["surprise_004"])

    cot = pd.read_parquet(
        OUT_DIR / "cot/positions_weekly.parquet",
        columns=["cftc_code", "report_date", "trader_group", "net_share"],
        filters=[("report_date", "<=", pd.Timestamp(cutoff_date))],
    )
    cot["cftc_code"] = cot["cftc_code"].astype(str).str.strip().str.zfill(6)
    cot_feats = {}
    for code, tag in (("099741", "eur"), ("097741", "jpy")):
        sub = cot[(cot["cftc_code"] == code) & (cot["trader_group"] == "leveraged_funds")]
        s = sub.drop_duplicates("report_date", keep="last").set_index("report_date")["net_share"].sort_index()
        rank52 = (s.rolling(53, min_periods=53).rank(method="average") - 1) / 52
        cot_feats[f"cot_{tag}_lev_rank52"] = align_cot_rank(rank52, dates, correct_cot_publications)

    # --- 2. Crisis4 纯危机支柱（与 97-12 筛选口径 100% 一致） ---
    credit_raw = read_raw_table(DATA_DIR / "美国企业债利率数据(1).xlsx", cutoff_date)
    bank_raw = read_raw_table(DATA_DIR / "美国商业银行信贷报表(1).xlsx", cutoff_date)
    glob_raw = read_raw_table(DATA_DIR / "Global_index.csv", cutoff_date)

    # (a) 短端企业债信用倒挂 20日变
    oas_slope = (credit_raw["OAS_1_3"].dropna() - credit_raw["OAS_15_plus"].dropna()).dropna().sort_index()
    oas_slope_d20 = clean_lag1(oas_slope.diff(20))

    # (b) 银行间美元现金荒：90d商票 - 3M美债 60日变
    cp_tbill = (fred_c["DCPF3M"].dropna() - fred_c["DTB3"].dropna()).dropna().sort_index()
    cp_tbill_d60 = clean_lag1(cp_tbill.diff(60))

    # (c) 企业狂提银行授信：商业银行 C&I 贷款 4周增速（原生周频 +7d）
    c_ci = find_col(bank_raw, ["Commercial and Industrial"])
    bank_ci_pct4w = lag7_weekly(bank_raw[c_ci].dropna().sort_index().pct_change(4))

    # (d) 跨国资本撤离：新兴市场股市等权 - 标普500 60日收益差（lag 1d）
    c_spx = find_col(glob_raw, ["标普500"])
    em_cols = [find_col(glob_raw, [k]) for k in ("韩国综合", "台湾加权", "恒生指数", "巴西IBOVESPA")]
    em_cols = [c for c in em_cols if c]
    spx_p = glob_raw[c_spx].where(glob_raw[c_spx] > 0)
    spx_r1 = np.log(spx_p / spx_p.shift(1))
    em_r1 = pd.concat([
        np.log(glob_raw[c].where(glob_raw[c] > 0) / glob_raw[c].where(glob_raw[c] > 0).shift(1))
        for c in em_cols
    ], axis=1).mean(axis=1)
    rel_em_us = (em_r1 - spx_r1).dropna()
    em_vs_us_eq60 = clean_lag1(rel_em_us.rolling(60).sum())

    data = pd.DataFrame({
        "eq_us_eu_ewm20": soft_ewm(eq_us_eu, 20),
        "oas_7_10_d20": oas_7_10.diff(20),
        "nfci_d4w": lag7_weekly(nfci_s.diff(4)),
        "cesi_rel_dxy_lvl": us - (0.8 * eu + 0.2 * jp),
        "cot_eur_lev_rank52": cot_feats["cot_eur_lev_rank52"],
        "cot_jpy_lev_rank52": cot_feats["cot_jpy_lev_rank52"],
        "oas_slope_d20": oas_slope_d20,
        "cp_tbill_d60": cp_tbill_d60,
        "bank_ci_pct4w": bank_ci_pct4w,
        "em_vs_us_eq60": em_vs_us_eq60,
        "VIXCLS": clean_lag1(fred_r["VIXCLS"]),
    }, index=dates)
    return data, close


def build_econ0_rms5y(data, cols, signs):
    df_sub = data[cols]
    centers = pd.Series({c: ECON_ZERO[c] for c in cols})
    diff = df_sub.sub(centers, axis=1)
    rms = np.sqrt((diff ** 2).rolling(1260, min_periods=252).mean()).clip(lower=1e-8)
    return (diff / rms).to_numpy(dtype=float) * signs
