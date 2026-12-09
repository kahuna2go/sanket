"""ORB with the 4H bias exactly as live src/strategies/orb.py computes it, vs the SPY-session bias.

Live _eval_bias (first cycle at/after 15:00 Vienna) fetches the last 50 HL perp 4h candles,
including the still-forming one, and runs EMA21 / slope on them. This reproduces that from cached
perp candles: the 4h bars with open ≥ eval − 50×4h, the forming bar's close taken from the last
completed 1h candle. Needs perp 1h data, so it starts 2026-05-18 (HL keeps ~5000 1h bars).
Everything else (OR, retest entry, SL, tp2_swing exit, fees) is run_backtest_orb._simulate_day.

Usage (repo root):
  python -m backtest.run_backtest_orb_perpbias
"""

import pathlib
import sys
from datetime import date, datetime, time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from backtest import run_backtest_orb as orb
from backtest.fetch_history import load_cache
from backtest.run_edge_check import _table

H_MS, H4_MS = 3_600_000, 4 * 3_600_000
CFG = orb.ORBConfig(sl_buffer=0.10, slope_threshold=0.0002, tp_mode="tp2_swing", entry_mode="retest",
                    sl_mode="or_extreme", tp1_exit_pct=0.0, label="LIVE")
START = date(2026, 5, 18)


def live_bias(day: date, p4: list[dict], p1: list[dict]) -> str | None:
    ev = int(datetime.combine(day, time(15), tzinfo=orb._VIENNA).timestamp() * 1000)
    bars = [dict(b) for b in p4 if ev - 50 * H4_MS <= b["t"] <= ev]
    last_1h = [c for c in p1 if c["t"] + H_MS <= ev and c["t"] >= bars[-1]["t"]] if bars else []
    if not bars or bars[-1]["t"] + H4_MS <= ev or not last_1h:
        return None                                   # data gap: no forming bar to rebuild
    bars[-1]["close"] = last_1h[-1]["close"]           # forming bar as live sees it at 15:00
    closes = [b["close"] for b in bars]
    if len(closes) < 21:
        return None
    ema = orb._ema(closes, 21)
    slope = (ema[-1] - ema[-2]) / ema[-2]
    if closes[-1] > ema[-1] and slope > CFG.slope_threshold:
        return "bull"
    if closes[-1] < ema[-1] and slope < -CFG.slope_threshold:
        return "bear"
    return "neutral"


def main():
    c5, c4 = load_cache("xyz:SP500", "5m"), load_cache("xyz:SP500", "4h")      # SPY proxy
    p4, p1 = load_cache("perp_xyz:SP500", "4h"), load_cache("perp_xyz:SP500", "1h")
    days: dict[date, list] = {}
    for c in c5:
        d = orb._vdate(c["t"])
        if d >= START and orb._weekday(c["t"]) not in orb._SKIP_WEEKDAYS:
            days.setdefault(d, []).append(c)
    rows = {"perp bias (as live)": [], "SPY-session bias (old backtest)": []}
    agree = differ = opposite = missing = 0
    for d in sorted(days):
        b_perp = live_bias(d, p4, p1)
        b_spy = orb._compute_4h_bias(c4, d, CFG.ema_period, CFG.slope_threshold)
        if b_perp is None:
            missing += 1
            continue
        agree += b_perp == b_spy
        differ += b_perp != b_spy
        opposite += {b_perp, b_spy} == {"bull", "bear"}
        for label, bias in (("perp bias (as live)", b_perp), ("SPY-session bias (old backtest)", b_spy)):
            t = orb._simulate_day(d, days[d], bias, CFG.sl_buffer, CFG.min_range_pts, False, CFG.tp_mode,
                                  CFG.entry_mode, CFG.sl_mode, CFG.swing_lookback, CFG.be_at_tp1,
                                  CFG.tp1_exit_pct, CFG.max_range_pts, CFG.or_minutes)
            if t:
                t.r_multiple -= orb.FEE_RT * t.entry_px / abs(t.entry_px - t.sl_px)
                ts = int(datetime.combine(d, time(12), tzinfo=orb._VIENNA).timestamp() * 1000)
                rows[label].append((ts, t.r_multiple))
    n = agree + differ
    print(f"{n} days {START} → {max(days)} ({missing} skipped: no perp data). Bias same {agree}, "
          f"different {differ} ({differ / n:.0%}), opposite signs {opposite}.\n")
    print(_table("ORB tp2_swing/retest/or_extreme SL=10% slope≥0.02%, net 0.0173% RT",
           f"{START} → {max(days)}", list(rows.items())))


if __name__ == "__main__":
    main()
