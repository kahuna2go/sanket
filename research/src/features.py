"""Hourly features per coin (BRIEF §4). Every value at row t uses only data up to the close of bar t
(bar t opens at t, closes at t+1h; OI and funding in the Parquet are already "as of bar close").

Rolling statistics (mean, std, quantile) are taken over the PREVIOUS window (shift 1), so the
current bar never normalises itself.
"""

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
H_MS = 3_600_000
W30  = 30 * 24          # rolling 30 days, in hours
OI_START = pd.Timestamp("2021-12-01", tz="UTC")      # OI history for all coins but BTC (audit §1)
HOLDOUT_START = pd.Timestamp("2026-06-08", tz="UTC")  # last 6 months: untouched until Phase 3


def _z(x: pd.Series, w: int = W30) -> pd.Series:
    prev = x.shift(1).rolling(w, min_periods=int(w * 0.8))
    return (x - prev.mean()) / prev.std()


def load(coin: str) -> pd.DataFrame:
    df = pd.read_parquet(PROC / f"binance_{coin}.parquet")
    # complete hourly grid: dump gaps become NaN rows, so no change is ever computed across a gap
    grid = np.arange(df.index.min(), df.index.max() + H_MS, H_MS)
    return df.reindex(grid)


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["close"] = df["close"]
    ret = np.log(df["close"]).diff()
    oi_chg = df["oi"].pct_change(fill_method=None)
    # audit rule 3: |ΔOI| > 50% with |Δprice| < 2% in one hour is a data glitch
    glitch = (oi_chg.abs() > 0.5) & (ret.abs() < 0.02)
    oi = df["oi"].mask(glitch)
    oi_chg = oi.pct_change(fill_method=None)
    f["ret"] = ret
    f["ret_z"] = _z(ret)
    f["oi_chg_z"] = _z(oi_chg)
    f["oi_chg_4h"] = oi.pct_change(4, fill_method=None)
    f["oi_chg_4h_q95"] = f["oi_chg_4h"].shift(1).rolling(W30, min_periods=int(W30 * 0.8)).quantile(0.95)
    f["oi_chg_4h_q05"] = f["oi_chg_4h"].shift(1).rolling(W30, min_periods=int(W30 * 0.8)).quantile(0.05)
    fund_h = df["funding"] / df["funding_interval_h"]      # rate per hour (intervals vary 1/4/8h)
    f["funding_h"] = fund_h
    f["funding_z"] = _z(fund_h)
    rv7 = ret.rolling(7 * 24, min_periods=150).std()
    rv90 = ret.rolling(90 * 24, min_periods=1800).std()
    ratio = rv7 / rv90
    f["vol_regime"] = np.select([ratio > 1.3, ratio < 0.77], ["high", "low"], "normal")
    f.loc[ratio.isna(), "vol_regime"] = None
    ma200 = df["close"].rolling(200 * 24, min_periods=180 * 24).mean()
    rel = df["close"] / ma200 - 1
    # trend regime: above/below the 200-day MA; ±5% band around it counts as sideways
    f["trend_regime"] = np.select([rel > 0.05, rel < -0.05], ["bull", "bear"], "sideways")
    f.loc[rel.isna(), "trend_regime"] = None
    f["ts"] = pd.to_datetime(f.index, unit="ms", utc=True)
    return f


def universe_mask(coin: str, idx: pd.Index, universe: dict[str, list[str]]) -> np.ndarray:
    months = pd.to_datetime(idx, unit="ms", utc=True).strftime("%Y-%m")
    members = {m for m, cs in universe.items() if coin in cs}
    return np.isin(months, list(members))


def load_universe() -> dict[str, list[str]]:
    return json.loads((ROOT / "data" / "raw" / "binance" / "universe.json").read_text())
