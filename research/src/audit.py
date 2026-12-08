"""Phase 0 data audit (BRIEF_liquidation_research.md §3.4) → research/reports/00_data_audit.md

Usage (repo root, after fetch_binance.py and fetch_hl.py):
  python3.12 research/src/audit.py
"""

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
H_MS = 3_600_000
CRASH_DAYS = {   # well-known long-liquidation days
    "2021-05-19": "China mining ban / May crash",
    "2022-06-13": "Celsius / 3AC",
    "2022-11-09": "FTX collapse",
    "2024-08-05": "Yen carry unwind",
    "2025-10-10": "Tariff crash (largest liquidation day on record)",
}


def _d(ms) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")


def membership(universe: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """Coin → (first ms, end ms) of the months it was in the universe."""
    out = {}
    for m, coins in universe.items():
        a = int(pd.Timestamp(m + "-01", tz="UTC").timestamp() * 1000)
        b = int((pd.Timestamp(m + "-01", tz="UTC") + pd.offsets.MonthBegin(1)).timestamp() * 1000)
        for c in coins:
            lo, hi = out.get(c, (a, b))
            out[c] = (min(lo, a), max(hi, b))
    return out


def main():
    universe = json.loads((ROOT / "data" / "raw" / "binance" / "universe.json").read_text())
    span = membership(universe)
    months = sorted(universe)
    L = ["# Phase 0 — Data audit", "",
         f"Universe: {len(months)} months ({months[0]} → {months[-1]}), BTC/ETH/SOL + top 15 by previous-month "
         f"Binance quote volume among coins listed on both Binance UM and Hyperliquid (delisted coins included). "
         f"{len(span)} coins were in the universe at some point.", ""]

    # ── 1. Coverage ──────────────────────────────────────────────────────────
    L += ["## 1. Coverage (Binance, during each coin's universe months)", "",
          "| Coin | Months in universe | First bar | Last bar | Missing 1h bars | OI from | OI missing h (after start) | Funding missing h |",
          "|---|---|---|---|---|---|---|---|"]
    data, outliers = {}, []
    for c in sorted(span):
        p = PROC / f"binance_{c}.parquet"
        if not p.exists():
            L.append(f"| {c} | | — no file — | | | | |")
            continue
        df = pd.read_parquet(p)
        data[c] = df
        a, b = span[c]
        exp = np.arange(a, min(b, int(df.index.max()) + H_MS), H_MS)
        sub = df.reindex(exp)
        n_m = sum(c in universe[m] for m in months)
        oi0 = df["oi"].first_valid_index()
        oi_miss = int(sub.loc[sub.index >= oi0, "oi"].isna().sum()) if oi0 is not None else len(sub)
        L.append(f"| {c} | {n_m} | {_d(df.index.min())[:10]} | {_d(df.index.max())[:10]} | "
                 f"{int(sub['close'].isna().sum())} | {_d(oi0)[:10] if oi0 is not None else '—'} | {oi_miss} | "
                 f"{int(sub['funding'].isna().sum())} |")
        # ── 2. OI outliers (inside membership) ──
        s = df[(df.index >= a) & (df.index < b)]
        oi_chg = s["oi"].pct_change(fill_method=None)
        ret = s["close"].pct_change()
        for t in oi_chg[oi_chg.abs() > 0.5].index:
            outliers.append((c, t, oi_chg[t], ret[t], s["oi"].shift(1)[t], s["oi"][t],
                             s["oi"].shift(-1).get(t, np.nan)))
    L.append("")

    L += ["## 2. OI jumps > 50% in 1h", "",
          f"{len(outliers)} jumps. A jump that reverts in the next hour with a small price move is a data error; "
          "a jump that persists is a real OI change (e.g. new listing, contract change).", ""]
    if outliers:
        L += ["| Coin | Hour (UTC) | OI chg | Price chg | OI before | OI | OI next h | Verdict |", "|---|---|---|---|---|---|---|---|"]
        for c, t, oc, r, o0, o1, o2 in outliers[:60]:
            revert = np.isfinite(o2) and abs(o2 / o0 - 1) < 0.2
            v = "data error (reverts)" if revert and abs(r) < 0.05 else "real / persists"
            L.append(f"| {c} | {_d(t)} | {oc:+.0%} | {r:+.1%} | {o0:,.0f} | {o1:,.0f} | {o2:,.0f} | {v} |")
        L.append("")

    # ── 3. Binance vs Hyperliquid price ──────────────────────────────────────
    L += ["## 3. Price Binance vs Hyperliquid (1h closes, overlapping hours)", "",
          "HL candleSnapshot only serves the last ~5000 1h bars, so the overlap is the most recent ~7 months. "
          "This is a data check only (no strategy is run on it).", "",
          "| Coin | Overlap h | Corr 1h log-returns | Median |dev| | Max |dev| |", "|---|---|---|---|---|"]
    for c in sorted(data):
        p = PROC / f"hl_{c}.parquet"
        if not p.exists():
            L.append(f"| {c} | — not on HL anymore (no candles) | | | |")
            continue
        hl = pd.read_parquet(p)
        j = data[c][["close"]].join(hl[["close"]], rsuffix="_hl", how="inner").dropna()
        if len(j) < 50:
            L.append(f"| {c} | {len(j)} | | | |")
            continue
        r = np.log(j).diff().dropna()
        dev = (j["close_hl"] / j["close"] - 1).abs()
        L.append(f"| {c} | {len(j)} | {r['close'].corr(r['close_hl']):.4f} | {dev.median():.3%} | {dev.max():.2%} |")
    L.append("")

    # ── 4. Crash days ────────────────────────────────────────────────────────
    L += ["## 4. Known crash days: is the OI flush visible?", "",
          "Per coin in the universe that month: worst 1h return and worst 1h OI change on the day, and the "
          "OI change over the day (00→24 UTC). Hyperliquid liquidation data is not available without the S3 archive.", ""]
    for day, name in CRASH_DAYS.items():
        t0 = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
        coins = [c for c in universe.get(day[:7], []) if c in data]
        rows = []
        for c in coins:
            s = data[c]
            d = s[(s.index >= t0) & (s.index < t0 + 24 * H_MS)]
            prev = s[s.index < t0].tail(1)
            if d.empty or prev.empty or d["oi"].isna().all():
                continue
            r = d["close"].pct_change().fillna(d["close"].iloc[0] / prev["close"].iloc[0] - 1)
            oc = d["oi"].pct_change(fill_method=None).fillna(d["oi"].iloc[0] / prev["oi"].iloc[0] - 1)
            rows.append((c, r.min(), _d(r.idxmin())[11:], oc.min(), d["oi"].iloc[-1] / prev["oi"].iloc[0] - 1,
                         d["close"].iloc[-1] / prev["close"].iloc[0] - 1))
        L += [f"### {day} — {name}", ""]
        if not rows:
            L += ["No OI data.", ""]
            continue
        L += ["| Coin | Worst 1h ret | at | Worst 1h OI chg | Day OI chg | Day price chg |", "|---|---|---|---|---|---|"]
        L += [f"| {c} | {a:+.1%} | {h} | {b:+.1%} | {e:+.1%} | {f:+.1%} |" for c, a, h, b, e, f in rows]
        med = np.median([x[4] for x in rows])
        L += ["", f"Median day OI change: {med:+.1%} over {len(rows)} coins.", ""]

    out = ROOT / "reports" / "00_data_audit.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
