"""Parity check: live src/strategies/trend.py vs backtest/run_backtest_trend.py (55/20 long-only).

1. Logic: replay trend.step() over the backtest's own cached daily bars, with the backtest's costs.
   Every trade (entry time, net R) must equal simulate()'s output exactly.
2. Data: replay trend.step() over the bars the live strategy builds from Hyperliquid candles
   and compare entries/exits by date with the backtest (proxy data) over the same period.
   HL 1h history is ~208 days, so xyz markets cover only the last ~4 months after warm-up.

Usage (repo root):
  python -m backtest.check_trend_parity
"""

import asyncio
import pathlib
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from backtest.fetch_history import load_cache
from backtest.run_backtest_trend import (CONFIGS, DAY_MS, FUNDING_OVERRIDE, MARKETS, funding_between,
                                         funding_series, simulate)
from src.strategies import trend
from src.trading.hyperliquid_api import HyperliquidAPI

CFG = next(c for c in CONFIGS if c.label == "55/20 long-only")


def replay(bars: list[trend.Bar]) -> list[dict]:
    """All trades trend.step() produces over bars, starting flat."""
    pos, out = None, []
    for i in range(len(bars)):
        prev = pos
        pos, ev = trend.step(bars, i, pos)
        if ev and ev["type"] == "exit":
            out.append({"entry_t": prev.entry_t, "exit_t": bars[i].t, "pos": prev, **ev})
    if pos is not None:
        out.append({"entry_t": pos.entry_t, "exit_t": None, "pos": pos, "type": "open"})
    return out


def logic_parity() -> bool:
    ok = True
    print("1. Logic parity (trend.step on backtest bars vs simulate)")
    for name, (_, fee) in MARKETS.items():
        cache = load_cache(name, "1d")
        fs = ([2**62], [0.0], FUNDING_OVERRIDE[name]) if name in FUNDING_OVERRIDE else funding_series(MARKETS[name][0])
        expect = simulate(cache, fs, CFG, fee)
        bars = [trend.Bar(c["t"] + DAY_MS, c["open"], c["high"], c["low"], c["close"]) for c in cache]
        got = []
        for tr in replay(bars):
            if tr["type"] != "exit":
                continue
            p = tr["pos"]
            exit_t = tr["exit_t"] if not tr["stopped"] else tr["exit_t"] - DAY_MS // 2
            got.append((p.entry_t, trend.net_r(p, tr["px"], tr["stopped"], fee, funding_between(fs, p.entry_t, exit_t))))
        same = len(got) == len(expect) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-9 for a, b in zip(got, expect))
        ok &= same
        print(f"   {name:<5} {len(expect):>3} backtest trades, {len(got):>3} replayed  {'OK' if same else 'MISMATCH'}")
    return ok


def _d(ms: int, market: str) -> str:
    """Trading date of a bar close: crypto = the UTC day the bar covers, xyz = the ET session date."""
    if market in trend.CRYPTO:
        return datetime.fromtimestamp((ms - DAY_MS) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    return datetime.fromtimestamp(ms / 1000, tz=trend.ET).strftime("%Y-%m-%d")


async def data_parity():
    print("\n2. Data parity (HL bars as built live vs backtest proxy bars), trades by date")
    hl = HyperliquidAPI()
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    tot = {"match": 0, "live_only": 0, "bt_only": 0}
    for name, (market, _) in MARKETS.items():
        if market in trend.CRYPTO:
            bars = trend.crypto_bars(await hl.get_candles(market, "1d", 1500), now)
        else:
            bars = trend.us_bars(await hl.get_candles(market, "1h", 5000), now)
        if len(bars) <= trend.ENTRY_N + 1:
            print(f"   {market:<13} only {len(bars)} bars — skipped")
            continue
        start = _d(bars[trend.ENTRY_N + 1].t, market)      # first date the live replay can enter
        live = replay(bars)
        cache = load_cache(name, "1d")
        bt = replay([trend.Bar(c["t"] + DAY_MS, c["open"], c["high"], c["low"], c["close"]) for c in cache])
        end = min(_d(bars[-1].t, market), _bt(cache[-1]["t"] + DAY_MS))   # both sources cover it
        L = {(_d(t["entry_t"], market), _d(t["exit_t"], market) if t["exit_t"] else "open")
             for t in live if _d(t["entry_t"], market) >= start}
        B = {(_bt(t["entry_t"]), _bt(t["exit_t"]) if t["exit_t"] and _bt(t["exit_t"]) <= end else "open")
             for t in bt if start <= _bt(t["entry_t"]) <= end}
        le, be = {e for e, _ in L}, {e for e, _ in B}
        m = le & be
        tot["match"] += len(m); tot["live_only"] += len(le - be); tot["bt_only"] += len(be - le)
        exits_same = sum(1 for e in m if dict(L)[e] == dict(B)[e])
        print(f"   {market:<13} {start} → {end}: entries live {len(le)}, backtest {len(be)}, same date {len(m)} "
              f"(exit same {exits_same})"
              + (f" | live only {sorted(le - be)}" if le - be else "") + (f" | backtest only {sorted(be - le)}" if be - le else ""))
    print(f"   total: {tot}")


def _bt(ms: int) -> str:
    """Date of a backtest bar from its close time (cache bars are stamped with their UTC open date)."""
    return datetime.fromtimestamp((ms - DAY_MS) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


if __name__ == "__main__":
    ok = logic_parity()
    asyncio.run(data_parity())
    sys.exit(0 if ok else 1)
