"""Cross-strategy edge check: ZZ, MS and ORB on current cached data, net of fees,
split by half-year so a single lucky period can't carry the result.

Also reruns ZZ/MS the old way (bias usable from the 1h bar's open, no fees) to show
how much of the earlier GO results came from that lookahead and from fees.

Usage (refresh caches first with each script's --fetch):
  python -m backtest.run_edge_check
"""

import pathlib
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from backtest import run_backtest_ms as ms
from backtest import run_backtest_zz as zz
from backtest import run_backtest_fib as fib
from backtest import run_backtest_orb as orb
from backtest.fetch_history import load_cache

OUT = pathlib.Path(__file__).parent.parent / "docs" / "results" / "backtest_results_edge_check.md"
_1H = 3_600_000


def _half(ts_ms: int) -> str:
    d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return f"{d.year}-H{1 if d.month <= 6 else 2}"


def _row(label: str, log: list[tuple[int, float]], halves: list[str]) -> str:
    rs = [r for _, r in log]
    if not rs:
        return f"| {label} | 0 | — | — | — | — | " + " | ".join("—" for _ in halves) + " |"
    peak = cum = dd = 0.0
    for r in rs:
        cum += r
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    wr = sum(1 for r in rs if r > 0) / len(rs)
    by_h = {}
    for ts, r in log:
        n, t = by_h.get(_half(ts), (0, 0.0))
        by_h[_half(ts)] = (n + 1, t + r)
    cells = [f"{by_h[h][0]}T {by_h[h][1]:+.1f}" if h in by_h else "—" for h in halves]
    return (f"| {label} | {len(rs)} | {wr:.0%} | {sum(rs):+.1f} | {sum(rs)/len(rs):+.3f} | -{dd:.1f} | "
            + " | ".join(cells) + " |")


def _table(title: str, period: str, rows: list[tuple[str, list]]) -> str:
    halves = sorted({_half(ts) for _, log in rows for ts, _ in log})
    head = ("| Config | N | Win% | TotalR | AvgR | MaxDD | " + " | ".join(halves) + " |\n"
            "|---|---|---|---|---|---|" + "---|" * len(halves) + "\n")
    body = "\n".join(_row(lbl, log, halves) for lbl, log in rows)
    return f"### {title}\n\n{period}\n\n{head}{body}\n"


def _period(candles: list) -> str:
    f = lambda ms_: datetime.fromtimestamp(ms_ / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    return f"Data: {f(candles[0]['t'])} → {f(candles[-1]['t'])}"


def _va_runs(mod, sim, bias_fn, asset: str, configs, compare_old: bool) -> str:
    c5, c1 = load_cache(asset, "5m"), load_cache(asset, "1h")
    rows = []
    for cfg in configs:
        bias = bias_fn(asset, c1, cfg)
        shifted = [{**b, "t": b["t"] + _1H} for b in bias]
        if compare_old:
            mod.FEE_RT = 0.0
            rows.append((f"{cfg.label} — old (lookahead, no fees)", sim(c5, bias, cfg).get("trade_log", [])))
            mod.FEE_RT = 0.000864
        rows.append((f"{cfg.label} — **fixed, net**", sim(c5, shifted, cfg).get("trade_log", [])))
    return _table(f"{mod.__name__.split('.')[-1].replace('run_backtest_', '').upper()} — {asset}",
                  _period(c5), rows)


def main():
    parts = [f"# Edge check — ZZ / MS / Fib / ORB, net of fees\n\nRun: "
             f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. R per trade, ZZ/MS fee = "
             f"0.0864% round trip × entry / stop distance. Half-year cells: trades and total R.\n"]

    # MS: bias doesn't depend on config → compute once per asset
    ms_bias_cache = {}
    def ms_bias(asset, c1, cfg):
        key = asset
        if key not in ms_bias_cache:
            ms_bias_cache[key] = ms._compute_bias(c1)
        return ms_bias_cache[key]

    zz_bias_cache = {}
    def zz_bias(asset, c1, cfg):
        key = (asset, cfg.deviation_pct)
        if key not in zz_bias_cache:
            zz_bias_cache[key] = zz._compute_bias_zz(c1, cfg.deviation_pct)
        return zz_bias_cache[key]

    ms_cfgs = [c for c in ms.MS_PRESETS["default"] if c.label in ("+ RVOL ≥ 1.2", "+ RVOL ≥ 1.2 + Session", "No filters")]
    for asset in ("SOL", "ETH", "BTC"):
        parts.append(_va_runs(ms, ms._run_simulation_ms, ms_bias, asset, ms_cfgs, compare_old=True))

    zz_cfgs = {
        "SOL": [zz.ZZConfig(deviation_pct=3.0, rvol_min=1.2, session_filter=True, label="dev=3% + RVOL≥1.2 + Session"),
                zz.ZZConfig(deviation_pct=3.0, label="dev=3% no filters")],
        "ETH": [zz.ZZConfig(deviation_pct=2.0, session_filter=True, tp1_frac=0.0, label="dev=2% + Session TP2only"),
                zz.ZZConfig(deviation_pct=2.0, rvol_min=1.2, session_filter=True, tp1_frac=0.0, label="dev=2% + RVOL≥1.2 + Session TP2only")],
        "BTC": [zz.ZZConfig(deviation_pct=3.0, label="dev=3% no filters"),
                zz.ZZConfig(deviation_pct=3.0, rvol_min=1.2, session_filter=True, label="dev=3% + RVOL≥1.2 + Session")],
    }
    for asset, cfgs in zz_cfgs.items():
        parts.append(_va_runs(zz, zz._run_simulation_zz, zz_bias, asset, cfgs, compare_old=True))

    fib_bias_cache = {}
    def fib_bias(asset, c1, cfg):
        key = (asset, cfg.deviation_pct)
        if key not in fib_bias_cache:
            fib_bias_cache[key] = fib._compute_bias_fib(c1, cfg.deviation_pct)
        return fib_bias_cache[key]

    F = fib.FibConfig
    fib_cfgs = {
        "SOL": [F(deviation_pct=3.0, rvol_min=1.2, session_filter=True, tp1_frac=0.5, label="dev=3% + RVOL≥1.2 + Session 50/50 [LIVE SOL]"),
                F(deviation_pct=3.0, tp1_frac=0.5, label="dev=3% no filters 50/50"),
                F(deviation_pct=3.0, rvol_1h_min=1.2, tp1_frac=0.5, label="dev=3% + RVOL1h≥1.2 50/50")],
        "ETH": [F(deviation_pct=2.0, session_filter=True, tp1_frac=0.0, label="dev=2% + Session TP2only [selected ETH]"),
                F(deviation_pct=2.0, rvol_min=1.2, session_filter=True, tp1_frac=0.0, label="dev=2% + RVOL≥1.2 + Session TP2only"),
                F(deviation_pct=2.0, tp1_frac=0.5, label="dev=2% no filters 50/50")],
        "BTC": [F(deviation_pct=3.0, tp1_frac=0.5, label="dev=3% no filters 50/50"),
                F(deviation_pct=2.0, session_filter=True, tp1_frac=0.0, label="dev=2% + Session TP2only")],
    }
    for asset, cfgs in fib_cfgs.items():
        parts.append(_va_runs(fib, fib._run_simulation_fib, fib_bias, asset, cfgs, compare_old=True))

    # ORB on SP500: or_extreme only (retest_low is dead after the 2026-09-30 lookahead fix)
    # Fee: live xyz:SP500 fills (344, Jun–Nov 2026) are all taker at 0.0086%/side = 0.0173% round
    # trip, a fifth of HL's crypto taker rate. The crypto rate is shown for comparison.
    c5, c4 = load_cache("xyz:SP500", "5m"), load_cache("xyz:SP500", "4h")
    orb_cfgs = [
        orb.ORBConfig(sl_buffer=0.10, slope_threshold=0.0002, tp_mode="tp2_swing", entry_mode="retest",
                      sl_mode="or_extreme", tp1_exit_pct=0.0, label="tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE]"),
        orb.ORBConfig(sl_buffer=0.10, slope_threshold=0.0002, tp_mode="fixed_rr", entry_mode="retest",
                      sl_mode="or_extreme", label="fixed_rr/retest/or_extreme SL=10% slope≥0.02%"),
        orb.ORBConfig(sl_buffer=0.10, slope_threshold=0.0002, tp_mode="trail", entry_mode="retest",
                      sl_mode="or_extreme", label="trail/retest/or_extreme SL=10% slope≥0.02%"),
    ]
    rows = []
    for cfg in orb_cfgs:
        for fee, tag in ((0.0, "gross"), (0.000173, "net 0.0173% RT (measured xyz)"), (0.000864, "net 0.0864% RT (HL crypto)")):
            orb.FEE_RT = fee
            trades = orb._run_config(cfg, c5, c4)
            log = [(int(datetime(t.day.year, t.day.month, t.day.day, tzinfo=timezone.utc).timestamp() * 1000),
                    t.r_multiple) for t in trades]
            rows.append((f"{cfg.label} — {tag}", log))
    parts.append(_table("ORB — xyz:SP500", _period(c5), rows))

    OUT.write_text("\n".join(parts))
    print("\n".join(parts))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
