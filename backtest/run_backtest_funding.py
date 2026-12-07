"""Funding-extreme contrarian on BTC / ETH / SOL (Hyperliquid hourly funding), net of costs.

At each hour T (funding for T just paid, so known):
  f24[T] = mean of the 24 hourly rates at T-23h .. T
  short if f24[T] > PCT-th percentile of f24 over the previous 90 days (crowded longs pay us)
  long  if f24[T] < (100-PCT)-th percentile
Entry at the close of the 1h bar ending at T. Stop = entry ∓ 1 × ATR14 of daily bars closed
by T. Exit after HOLD hours at the close, or at the stop (gap through it → that bar's open).
One position per asset at a time.

Costs per trade, in R: fee FEE_RT, slippage SLIP on stop exits, and funding received/paid for
every hour held (T+1h .. exit hour).

Prices: Binance 1h/1d (HL candle history is too short); funding: Hyperliquid.

Usage:
  python -m backtest.run_backtest_funding              # in-sample only
  python -m backtest.run_backtest_funding --delay 1    # lookahead probe: enter 1h later
  python -m backtest.run_backtest_funding --holdout "p99 hold24h"
"""

import argparse
import bisect
import pathlib
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from backtest.fetch_history import load_cache
from backtest.run_edge_check import _table

ASSETS        = ("BTC", "ETH", "SOL")
FEE_RT        = 0.000864
SLIP          = 0.0002
LOOKBACK_H    = 90 * 24
H_MS          = 3_600_000
DAY_MS        = 86_400_000
HOLDOUT_START = int(datetime(2026, 6, 7, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass
class FundingConfig:
    pct:  float
    hold: int     # hours
    label: str


CONFIGS = [
    FundingConfig(95, 24, "p95 hold24h"),
    FundingConfig(95, 72, "p95 hold72h"),
    FundingConfig(99, 24, "p99 hold24h"),
    FundingConfig(99, 72, "p99 hold72h"),
]


def _daily_atr(daily: list[dict], n: int = 14) -> tuple[list[int], list[float]]:
    """(close time, ATR over the n bars ending there) for every daily bar."""
    closes_t, atrs, trs = [], [], []
    for i, b in enumerate(daily):
        pc = daily[i - 1]["close"] if i else b["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - pc), abs(b["low"] - pc)))
        if i >= n:
            closes_t.append(b["t"] + DAY_MS)
            atrs.append(sum(trs[-n:]) / n)
    return closes_t, atrs


def prepare(asset: str):
    fund = {r["t"] // H_MS * H_MS: r["rate"] for r in load_cache(f"{asset}_funding_hl", "1h")}
    hours = sorted(fund)
    rates = np.array([fund[h] for h in hours])
    f24 = np.convolve(rates, np.ones(24) / 24, mode="full")[:len(rates)]
    f24[:23] = np.nan
    bars = {b["t"]: b for b in load_cache(f"{asset}_4y", "1h")}
    atr_t, atr_v = _daily_atr(load_cache(asset, "1d"))
    return hours, rates, f24, bars, atr_t, atr_v


def thresholds(f24: np.ndarray, pct: float) -> tuple[np.ndarray, np.ndarray]:
    hi = np.full(len(f24), np.nan)
    lo = np.full(len(f24), np.nan)
    for k in range(LOOKBACK_H + 23, len(f24)):
        w = f24[k - LOOKBACK_H:k]          # previous 90 days, excluding hour k
        hi[k] = np.percentile(w, pct)
        lo[k] = np.percentile(w, 100 - pct)
    return hi, lo


def simulate(data, cfg: FundingConfig, thr, delay: int = 0) -> list[tuple[int, float]]:
    hours, rates, f24, bars, atr_t, atr_v = data
    hi, lo = thr
    idx = {h: k for k, h in enumerate(hours)}
    log = []
    k = LOOKBACK_H + 23
    while k < len(hours):
        T = hours[k]
        d = -1 if f24[k] > hi[k] else (1 if f24[k] < lo[k] else 0)
        if not d:
            k += 1
            continue
        Te = T + delay * H_MS                      # entry time (close of the bar ending at Te)
        eb = bars.get(Te - H_MS)
        a = bisect.bisect_right(atr_t, Te) - 1     # daily bars closed by Te
        if eb is None or a < 0:
            k += 1
            continue
        entry = eb["close"]
        stop = entry - d * atr_v[a]
        risk = abs(entry - stop)
        exit_px, exit_t, stopped = None, None, False
        for h in range(cfg.hold):
            b = bars.get(Te + h * H_MS)
            if b is None:
                break
            if (d == 1 and b["open"] <= stop) or (d == -1 and b["open"] >= stop):
                exit_px, stopped = b["open"], True
            elif (d == 1 and b["low"] <= stop) or (d == -1 and b["high"] >= stop):
                exit_px, stopped = stop, True
            else:
                exit_px = b["close"]
            exit_t = b["t"] + H_MS
            if stopped:
                break
        if exit_px is None:
            k += 1
            continue
        paid = sum(rates[idx[h]] for h in range(Te + H_MS, exit_t + 1, H_MS) if h in idx)
        r = d * (exit_px - entry) / risk
        r -= FEE_RT * entry / risk
        if stopped:
            r -= SLIP * entry / risk
        r -= d * paid * entry / risk               # longs pay positive funding, shorts receive
        log.append((Te, r))
        k = idx.get(exit_t, k + 1)                 # next signal check after the exit
        k = max(k, idx.get(Te, k) + 1)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=0, help="lookahead probe: enter N hours after the signal")
    ap.add_argument("--holdout", default=None, help="config label to run once on the holdout period")
    args = ap.parse_args()

    cfgs = [c for c in CONFIGS if args.holdout is None or c.label == args.holdout]
    if not cfgs:
        sys.exit(f"unknown config {args.holdout!r}")
    rows = []
    data = {a: prepare(a) for a in ASSETS}
    thr_cache = {}
    for cfg in cfgs:
        pooled = []
        for a, d in data.items():
            if (a, cfg.pct) not in thr_cache:
                thr_cache[(a, cfg.pct)] = thresholds(d[2], cfg.pct)
            log = simulate(d, cfg, thr_cache[(a, cfg.pct)], delay=args.delay)
            log = [x for x in log if (x[0] >= HOLDOUT_START) == bool(args.holdout)]
            rows.append((f"{cfg.label} — {a}", log))
            pooled += log
        rows.append((f"**{cfg.label} — pooled**", sorted(pooled)))

    f = lambda ms_: datetime.fromtimestamp(ms_ / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    first = data[ASSETS[0]][0][LOOKBACK_H + 23]
    span = f"{f(HOLDOUT_START)} → today (HOLDOUT)" if args.holdout else f"{f(first)} → {f(HOLDOUT_START)} (in-sample)"
    print(_table(f"Funding extremes — delay={args.delay}h",
                 f"Data: {span}. Net of fee {FEE_RT:.4%} RT, {SLIP:.2%}/side stop slippage, funding.", rows))


if __name__ == "__main__":
    main()
