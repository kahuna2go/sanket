"""Daily Donchian trend following on BTC / ETH / SOL, net of fees, slippage and funding.

Signal at the daily close i:
  long  if close[i] > max(high[i-N .. i-1])     short if close[i] < min(low[i-N .. i-1])
Entry at close[i] (known at that moment). Initial stop = entry ∓ 2 × ATR20 (ATR over bars ≤ i).
From bar i+1: stop first (gap through the stop → exit at the open), then channel exit at the
close if close[j] < min(low[j-M .. j-1]) (long) / > max(high[j-M .. j-1]) (short).

Markets: crypto (Binance daily) and HIP-3 perps via ETF daily proxies (SPY, USO, SLV, GLD).

Costs per trade, in R (risk = |entry - initial stop|):
  fee:       per-market taker fee × entry / risk            (both sides, measured from live fills)
  slippage:  SLIP × entry / risk on stop exits
  funding:   −dir × Σ funding rates paid while in the position × entry / risk
             (crypto: HL hourly from 2023-05-12, Binance 8-hourly before; HIP-3: HL since listing,
              its mean rate before)

Configs are fixed in advance; the holdout (HOLDOUT_START → today) is not shown unless asked.

Usage:
  python -m backtest.run_backtest_trend               # in-sample only
  python -m backtest.run_backtest_trend --delay 1     # lookahead probe: enter one bar later
  python -m backtest.run_backtest_trend --holdout "20/10 long+short"
"""

import argparse
import bisect
import pathlib
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from backtest.fetch_history import load_cache
from backtest.run_edge_check import _table

# cache name → (HL market, taker fee entry + exit). ETFs are daily price proxies for HIP-3 perps.
MARKETS = {
    "BTC": ("BTC", 0.000864), "ETH": ("ETH", 0.000864), "SOL": ("SOL", 0.000864),
    "SPY": ("xyz:SP500", 0.000173), "USO": ("xyz:CL", 0.000173),
    "SLV": ("xyz:SILVER", 0.000173), "GLD": ("xyz:GOLD", 0.001728),
    # Added 2026-12-07 as an out-of-sample test of the already chosen config. xyz fees: growthMode
    # markets 0.0173% RT (as measured on SP500/CL/SILVER); MSTR has no growthMode → GOLD's rate.
    "QQQ": ("xyz:XYZ100", 0.000173), "NVDA": ("xyz:NVDA", 0.000173), "TSLA": ("xyz:TSLA", 0.000173),
    "AAPL": ("xyz:AAPL", 0.000173), "GOOGL": ("xyz:GOOGL", 0.000173), "MU": ("xyz:MU", 0.000173),
    "AMD": ("xyz:AMD", 0.000173), "INTC": ("xyz:INTC", 0.000173), "MSTR": ("xyz:MSTR", 0.001728),
    "BNO": ("xyz:BRENTOIL", 0.000173), "UNG": ("xyz:NATGAS", 0.000173), "EWY": ("xyz:EWY", 0.000173),
    "XRP": ("XRP", 0.000864), "NEAR": ("NEAR", 0.000864), "ZEC": ("ZEC", 0.000864),
}
CRYPTO = ("BTC", "ETH", "SOL")
CORE = ("BTC", "ETH", "SOL", "SPY", "USO", "SLV", "GLD")
NEW = tuple(m for m in MARKETS if m not in CORE)

# USO's price already contains the futures roll yield that xyz:CL's (negative) funding pays out,
# so charging CL funding on top double-counts it. Measured May–Dec 2026, a perp long (price +
# funding) trailed USO by 0.60%/month: charge that as a constant hourly rate instead.
# BNO (Brent) and UNG (natgas) the same, measured over the same period: 1.02%/month and 0.46%/month.
FUNDING_OVERRIDE = {"USO": 0.0060 / 730, "BNO": 0.0102 / 730, "UNG": 0.0046 / 730}
SLIP          = 0.0002     # extra cost per side on stop exits
ATR_N         = 20
STOP_ATR      = 2.0
HOLDOUT_START = int(datetime(2026, 6, 7, tzinfo=timezone.utc).timestamp() * 1000)
DAY_MS        = 86_400_000


@dataclass
class TrendConfig:
    entry_n: int
    exit_n:  int
    shorts:  bool
    label:   str


CONFIGS = [
    TrendConfig(20, 10, True,  "20/10 long+short"),
    TrendConfig(20, 10, False, "20/10 long-only"),
    TrendConfig(55, 20, True,  "55/20 long+short"),
    TrendConfig(55, 20, False, "55/20 long-only"),
]


def funding_series(market: str) -> tuple[list[int], list[float], float]:
    """Funding payment times, cumulative rates, and the hourly rate assumed before the first one.

    Crypto: HL hourly, Binance 8h before HL starts (covers all price history, so no assumption).
    HIP-3: HL hourly since listing; before that, the market's mean hourly rate since listing.
    """
    hl = load_cache(f"{market}_funding_hl", "1h") or []
    bn = load_cache(f"{market}_funding_binance", "8h") or []
    hl_start = hl[0]["t"] if hl else float("inf")
    rows = [r for r in bn if r["t"] < hl_start] + hl
    ts, cum, c = [], [], 0.0
    for r in rows:
        c += r["rate"]
        ts.append(r["t"]); cum.append(c)
    pre_rate = 0.0 if bn else sum(r["rate"] for r in hl) / len(hl)
    return ts, cum, pre_rate


def funding_between(fs: tuple[list[int], list[float], float], t0: int, t1: int) -> float:
    """Sum of funding rates paid in (t0, t1]; hours before the first record use the assumed rate."""
    ts, cum, pre_rate = fs
    a = bisect.bisect_right(ts, t0) - 1
    b = bisect.bisect_right(ts, t1) - 1
    paid = (cum[b] if b >= 0 else 0.0) - (cum[a] if a >= 0 else 0.0)
    pre_hours = max(0, min(t1, ts[0]) - t0) / 3_600_000
    return paid + pre_rate * pre_hours


def _atr(bars: list[dict], n: int) -> list[float | None]:
    out: list[float | None] = []
    trs = []
    for i, b in enumerate(bars):
        pc = bars[i - 1]["close"] if i else b["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - pc), abs(b["low"] - pc)))
        out.append(sum(trs[-n:]) / n if i >= n else None)
    return out


def simulate(bars: list[dict], fs, cfg: TrendConfig, fee_rt: float, delay: int = 0) -> list[tuple[int, float]]:
    """Return [(entry_ts, net R)]. delay>0 enters that many bars after the signal (probe)."""
    atr = _atr(bars, ATR_N)
    log = []
    pos = 0
    pending = None          # (direction, bars left) for the delay probe
    i = max(cfg.entry_n, ATR_N) + 1
    while i < len(bars):
        b = bars[i]
        if pos == 0:
            sig = 0
            if b["close"] > max(x["high"] for x in bars[i - cfg.entry_n:i]):
                sig = 1
            elif cfg.shorts and b["close"] < min(x["low"] for x in bars[i - cfg.entry_n:i]):
                sig = -1
            if pending is None and sig:
                pending = [sig, delay]
            if pending is not None:
                if pending[1] > 0:
                    pending[1] -= 1
                    i += 1
                    continue
                pos, pending = pending[0], None
                entry, entry_t = b["close"], b["t"] + DAY_MS   # entry at this bar's close
                stop = entry - pos * STOP_ATR * atr[i]
                risk = abs(entry - stop)
            i += 1
            continue

        # in position: stop first, then channel exit at the close
        exit_px = None
        stopped = False
        if pos == 1 and b["open"] <= stop:
            exit_px, stopped = b["open"], True
        elif pos == 1 and b["low"] <= stop:
            exit_px, stopped = stop, True
        elif pos == -1 and b["open"] >= stop:
            exit_px, stopped = b["open"], True
        elif pos == -1 and b["high"] >= stop:
            exit_px, stopped = stop, True
        elif pos == 1 and b["close"] < min(x["low"] for x in bars[i - cfg.exit_n:i]):
            exit_px = b["close"]
        elif pos == -1 and b["close"] > max(x["high"] for x in bars[i - cfg.exit_n:i]):
            exit_px = b["close"]

        if exit_px is not None:
            exit_t = b["t"] + DAY_MS if not stopped else b["t"] + DAY_MS // 2
            r = pos * (exit_px - entry) / risk
            r -= fee_rt * entry / risk
            if stopped:
                r -= SLIP * entry / risk
            r -= pos * funding_between(fs, entry_t, exit_t) * entry / risk
            log.append((entry_t, r))
            pos = 0
        i += 1
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=0, help="lookahead probe: enter N bars after the signal")
    ap.add_argument("--holdout", default=None, help="config label to run once on the holdout period")
    ap.add_argument("--assets", nargs="+", default=list(CRYPTO),
                    help=f"subset of {list(MARKETS)}, or one of: all, core, new")
    ap.add_argument("--config", default=None, help="run only this config label (full in-sample period)")
    args = ap.parse_args()

    groups = {"all": list(MARKETS), "core": list(CORE), "new": list(NEW)}
    assets = groups[args.assets[0]] if len(args.assets) == 1 and args.assets[0] in groups else args.assets
    # An override has no funding records (first record at 2**62), so its rate applies to every hour.
    data = {a: (load_cache(a, "1d"),
                ([2**62], [0.0], FUNDING_OVERRIDE[a]) if a in FUNDING_OVERRIDE else funding_series(MARKETS[a][0]))
            for a in assets}
    first = min(bars[0]["t"] for bars, _ in data.values())
    f = lambda ms_: datetime.fromtimestamp(ms_ / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    cfgs = [c for c in CONFIGS if c.label in (args.holdout or args.config or c.label,)]
    if not cfgs:
        sys.exit(f"unknown config {args.holdout!r}")
    rows = []
    for cfg in cfgs:
        pooled = []
        for a, (bars, fs) in data.items():
            log = simulate(bars, fs, cfg, MARKETS[a][1], delay=args.delay)
            if args.holdout:
                log = [x for x in log if x[0] >= HOLDOUT_START]
            else:
                log = [x for x in log if x[0] < HOLDOUT_START]
            rows.append((f"{cfg.label} — {a}", log))
            pooled += log
        rows.append((f"**{cfg.label} — pooled**", sorted(pooled)))

    span = f"{f(HOLDOUT_START)} → today (HOLDOUT)" if args.holdout else f"{f(first)} → {f(HOLDOUT_START)} (in-sample)"
    title = f"Trend (daily Donchian) — delay={args.delay}"
    print(_table(title, f"Data: {span}. Net of per-market taker fee, {SLIP:.2%}/side stop slippage, funding.", rows))


if __name__ == "__main__":
    main()
