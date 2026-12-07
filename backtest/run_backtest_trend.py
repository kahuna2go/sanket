"""Daily Donchian trend following on BTC / ETH / SOL, net of fees, slippage and funding.

Signal at the daily close i:
  long  if close[i] > max(high[i-N .. i-1])     short if close[i] < min(low[i-N .. i-1])
Entry at close[i] (known at that moment). Initial stop = entry ∓ 2 × ATR20 (ATR over bars ≤ i).
From bar i+1: stop first (gap through the stop → exit at the open), then channel exit at the
close if close[j] < min(low[j-M .. j-1]) (long) / > max(high[j-M .. j-1]) (short).

Costs per trade, in R (risk = |entry - initial stop|):
  fee:       FEE_RT × entry / risk                          (HL taker, both sides)
  slippage:  SLIP × entry / risk on stop exits
  funding:   −dir × Σ funding rates paid while in the position × entry / risk
             (HL hourly from 2023-05-12, Binance 8-hourly before that)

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

ASSETS        = ("BTC", "ETH", "SOL")
FEE_RT        = 0.000864   # HL crypto taker, entry + exit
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


def funding_series(asset: str) -> tuple[list[int], list[float]]:
    """Funding payment times and cumulative rates: HL hourly, Binance 8h before HL starts."""
    hl = load_cache(f"{asset}_funding_hl", "1h") or []
    bn = load_cache(f"{asset}_funding_binance", "8h") or []
    hl_start = hl[0]["t"] if hl else float("inf")
    rows = [r for r in bn if r["t"] < hl_start] + hl
    ts, cum, c = [], [], 0.0
    for r in rows:
        c += r["rate"]
        ts.append(r["t"]); cum.append(c)
    return ts, cum


def funding_between(fs: tuple[list[int], list[float]], t0: int, t1: int) -> float:
    """Sum of funding rates paid in (t0, t1]."""
    ts, cum = fs
    a = bisect.bisect_right(ts, t0) - 1
    b = bisect.bisect_right(ts, t1) - 1
    return (cum[b] if b >= 0 else 0.0) - (cum[a] if a >= 0 else 0.0)


def _atr(bars: list[dict], n: int) -> list[float | None]:
    out: list[float | None] = []
    trs = []
    for i, b in enumerate(bars):
        pc = bars[i - 1]["close"] if i else b["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - pc), abs(b["low"] - pc)))
        out.append(sum(trs[-n:]) / n if i >= n else None)
    return out


def simulate(bars: list[dict], fs, cfg: TrendConfig, delay: int = 0) -> list[tuple[int, float]]:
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
            r -= FEE_RT * entry / risk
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
    args = ap.parse_args()

    data = {a: (load_cache(a, "1d"), funding_series(a)) for a in ASSETS}
    first = min(bars[0]["t"] for bars, _ in data.values())
    f = lambda ms_: datetime.fromtimestamp(ms_ / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    cfgs = [c for c in CONFIGS if args.holdout is None or c.label == args.holdout]
    if not cfgs:
        sys.exit(f"unknown config {args.holdout!r}")
    rows = []
    for cfg in cfgs:
        pooled = []
        for a, (bars, fs) in data.items():
            log = simulate(bars, fs, cfg, delay=args.delay)
            if args.holdout:
                log = [x for x in log if x[0] >= HOLDOUT_START]
            else:
                log = [x for x in log if x[0] < HOLDOUT_START]
            rows.append((f"{cfg.label} — {a}", log))
            pooled += log
        rows.append((f"**{cfg.label} — pooled**", sorted(pooled)))

    span = f"{f(HOLDOUT_START)} → today (HOLDOUT)" if args.holdout else f"{f(first)} → {f(HOLDOUT_START)} (in-sample)"
    title = f"Trend (daily Donchian) — delay={args.delay}"
    print(_table(title, f"Data: {span}. Net of fee {FEE_RT:.4%} RT, {SLIP:.2%}/side stop slippage, funding.", rows))


if __name__ == "__main__":
    main()
