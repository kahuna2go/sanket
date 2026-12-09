"""Phase 1 event study (BRIEF §6.2), following reports/01_phase1_protocol.md exactly.

Usage (repo root):
  python3.12 research/src/event_study.py
Writes research/reports/02_event_study.md and charts/<hyp>_k2.svg.
"""

import pathlib

import numpy as np
import pandas as pd

from events import COOLDOWN_H, dedup, raw_mask
from features import HOLDOUT_START, OI_START, ROOT, features, load, load_universe, universe_mask

H_MS = 3_600_000
HORIZONS = (1, 4, 8, 24, 72)
KS = (2.0, 2.5, 3.0)
HYPS = ("H1", "H2", "H3", "H3b", "H4a", "H4b")
CASCADE = {"H1", "H2", "H4a", "H4b"}
WINDOW = {"H1": (4, 8, 24), "H2": (4, 8, 24), "H4a": (4, 8, 24), "H4b": (4, 8, 24), "H3": (24, 72), "H3b": (24, 72)}
FEE_SIDE = 0.00045
N_BOOT = 5000
RNG = np.random.default_rng(7)
PATH = 72


def cost_rt(coin: str, hyp: str) -> float:
    slip = 0.0005 if coin in ("BTC", "ETH") else 0.0015
    return 2 * FEE_SIDE + 2 * slip * (2 if hyp in CASCADE else 1)


def build():
    universe = load_universe()
    coins = sorted({c for cs in universe.values() for c in cs})
    recs = []
    for coin in coins:
        try:
            df = load(coin)
        except FileNotFoundError:
            continue
        f = features(df)
        lc = np.log(f["close"])
        cumf = f["funding_h"].fillna(0).cumsum()
        fwd = {h: lc.shift(-h) - lc for h in range(1, PATH + 1)}
        fund = {h: cumf.shift(-h) - cumf for h in HORIZONS}
        ts = f["ts"]
        elig = (universe_mask(coin, f.index, universe) & (ts >= OI_START).values
                & ((ts + pd.Timedelta(hours=PATH)) < HOLDOUT_START).values & f["vol_regime"].notna().values
                # every forward horizon must exist (an event just before a dump gap has none)
                & np.logical_and.reduce([fwd[h].notna().values for h in range(1, PATH + 1)]))
        if not elig.any():
            continue
        year = ts.dt.year
        # baseline: mean forward return of all eligible hours, same coin × vol regime × year
        base = {}
        for h in HORIZONS:
            b = pd.DataFrame({"r": fwd[h], "v": f["vol_regime"], "y": year})[elig]
            base[h] = b.groupby(["v", "y"])["r"].transform("mean").reindex(f.index)
        basepath = {}
        bp = pd.DataFrame({h: fwd[h] for h in range(1, PATH + 1)})[elig]
        bp["v"], bp["y"] = f["vol_regime"][elig], year[elig]
        bpm = bp.groupby(["v", "y"]).mean()
        for hyp in HYPS:
            for k in KS:
                m = raw_mask(f, hyp, k).values & elig
                for t in dedup(f.index.values[m]):
                    row = f.loc[t]
                    key = (row["vol_regime"], row["ts"].year)
                    rec = {"hyp": hyp, "k": k, "coin": coin, "t": t, "week": row["ts"].strftime("%G-%V"),
                           "trend": row["trend_regime"], "vol": row["vol_regime"],
                           "group": "BTC/ETH" if coin in ("BTC", "ETH") else "rest", "cost": cost_rt(coin, hyp)}
                    for h in HORIZONS:
                        rec[f"fwd{h}"] = fwd[h][t]
                        rec[f"exc{h}"] = fwd[h][t] - base[h][t]
                        rec[f"fund{h}"] = fund[h][t]
                    rec["path"] = np.array([fwd[h][t] for h in range(1, PATH + 1)]) - bpm.loc[key].values
                    recs.append(rec)
        print(f"{coin}: {sum(r['coin'] == coin for r in recs)} events", flush=True)
    return pd.DataFrame(recs)


def boot_ci(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    """95% CI of the mean, resampling whole clusters (weeks). values may be 2-D (n × m)."""
    ids, inv = np.unique(clusters, return_inverse=True)
    v = values if values.ndim == 2 else values[:, None]
    sums = np.zeros((len(ids), v.shape[1]))
    np.add.at(sums, inv, v)
    cnt = np.bincount(inv, minlength=len(ids)).astype(float)
    w = RNG.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=N_BOOT)
    means = (w @ sums) / (w @ cnt)[:, None]
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return (lo[0], hi[0]) if values.ndim == 1 else (lo, hi)


def cell(ev: pd.DataFrame, h: int) -> dict:
    exc = ev[f"exc{h}"].values
    d = 1.0 if exc.mean() >= 0 else -1.0
    net = d * ev[f"fwd{h}"].values - ev["cost"].values - d * ev[f"fund{h}"].values
    lo, hi = boot_ci(d * exc, ev["week"].values)
    nlo, nhi = boot_ci(net, ev["week"].values)
    return {"dir": "long" if d > 0 else "short", "gross": d * ev[f"fwd{h}"].mean(), "exc": d * exc.mean(),
            "exc_lo": lo, "exc_hi": hi, "net": net.mean(), "net_lo": nlo, "net_hi": nhi,
            "hit": (net > 0).mean(), "cost": ev["cost"].mean()}


def svg_path(ev: pd.DataFrame, title: str, out: pathlib.Path):
    P = np.vstack(ev["path"].values)
    mean = P.mean(axis=0)
    lo, hi = boot_ci(P, ev["week"].values)
    cost = ev["cost"].mean()
    W, H, L, T = 640, 300, 60, 30
    ys = np.concatenate([lo, hi, [cost, -cost, 0]]) * 100
    y0, y1 = ys.min() * 1.1, ys.max() * 1.1
    X = lambda i: L + (i / (PATH - 1)) * (W - L - 20)
    Y = lambda v: T + (y1 - v * 100) / (y1 - y0) * (H - T - 40)
    band = " ".join(f"{X(i):.1f},{Y(hi[i]):.1f}" for i in range(PATH)) + " " + \
           " ".join(f"{X(i):.1f},{Y(lo[i]):.1f}" for i in reversed(range(PATH)))
    line = " ".join(f"{X(i):.1f},{Y(mean[i]):.1f}" for i in range(PATH))
    ticks = "".join(f'<text x="{X(h - 1):.1f}" y="{H - 18}" font-size="11" text-anchor="middle">{h}h</text>'
                    for h in HORIZONS)
    yt = "".join(f'<text x="{L - 6}" y="{Y(v / 100) + 4:.1f}" font-size="11" text-anchor="end">{v:+.1f}%</text>'
                 f'<line x1="{L}" x2="{W - 20}" y1="{Y(v / 100):.1f}" y2="{Y(v / 100):.1f}" stroke="#eee"/>'
                 for v in np.linspace(y0, y1, 6).round(1))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">
<rect width="100%" height="100%" fill="white"/>{yt}
<text x="{L}" y="18" font-size="13">{title}</text>
<polygon points="{band}" fill="#4a7bd0" fill-opacity="0.2"/>
<polyline points="{line}" fill="none" stroke="#2a5bb0" stroke-width="2"/>
<line x1="{L}" x2="{W - 20}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#333"/>
<line x1="{L}" x2="{W - 20}" y1="{Y(cost):.1f}" y2="{Y(cost):.1f}" stroke="#c33" stroke-dasharray="4 3"/>
<line x1="{L}" x2="{W - 20}" y1="{Y(-cost):.1f}" y2="{Y(-cost):.1f}" stroke="#c33" stroke-dasharray="4 3"/>
<text x="{W - 22}" y="{Y(cost) - 4:.1f}" font-size="10" fill="#c33" text-anchor="end">± avg round-trip cost</text>
{ticks}</svg>"""
    out.write_text(svg)


def pct(x):
    return f"{x * 100:+.2f}%"


def main():
    ev = build()
    rep = ROOT / "reports"
    (rep / "charts").mkdir(exist_ok=True)
    ev.drop(columns="path").to_csv(rep / "02_events.csv", index=False)
    L = ["# Phase 1 — Event study", "",
         "Protocol: `01_phase1_protocol.md` (pre-registered). In-sample 2021-12 → 2026-06-07, Binance UM 1h, "
         f"point-in-time universe, {COOLDOWN_H}h cooldown. Returns in %, direction-adjusted (dir = sign of mean excess). "
         "Excess = vs baseline (same coin, vol regime, year). CI = 95% week-cluster bootstrap, 5,000 draws. "
         "Net = after fees, slippage and funding.", ""]
    verdicts = {}
    for hyp in HYPS:
        L += [f"## {hyp}", ""]
        L += ["| k | h | N | weeks | dir | gross | excess | excess CI | net | net CI | net>0 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        passed = []
        for k in KS:
            e = ev[(ev.hyp == hyp) & (ev.k == k)]
            if len(e) < 5:
                L.append(f"| {k} | | {len(e)} | | | | | | | | |")
                continue
            for h in HORIZONS:
                c = cell(e, h)
                ok = (k == 2.0 and len(e) >= 50 and h in WINDOW[hyp] and c["net"] > 0
                      and (c["exc_lo"] > 0))
                if ok:
                    passed.append(h)
                L.append(f"| {k} | {h} | {len(e)} | {e.week.nunique()} | {c['dir']} | {pct(c['gross'])} | "
                         f"{pct(c['exc'])} | {pct(c['exc_lo'])} … {pct(c['exc_hi'])} | {pct(c['net'])} | "
                         f"{pct(c['net_lo'])} … {pct(c['net_hi'])} | {c['hit']:.0%} |{' **PASS**' if ok else ''}")
        e2 = ev[(ev.hyp == hyp) & (ev.k == 2.0)]
        L.append("")
        if len(e2) >= 10:
            L += [f"Breakdown at k = 2, by group / trend regime / vol regime / year (excess and net at each window horizon):", "",
                  "| Split | N | " + " | ".join(f"exc {h}h | net {h}h" for h in WINDOW[hyp]) + " |",
                  "|---|---|" + "---|---|" * len(WINDOW[hyp])]
            e2 = e2.assign(year=pd.to_datetime(e2.t, unit="ms", utc=True).dt.year)
            for col in ("group", "trend", "vol", "year"):
                for val, g in e2.groupby(col):
                    if len(g) < 5:
                        continue
                    cs = []
                    for h in WINDOW[hyp]:
                        d = 1.0 if e2[f"exc{h}"].mean() >= 0 else -1.0     # pooled direction
                        net = d * g[f"fwd{h}"] - g["cost"] - d * g[f"fund{h}"]
                        cs.append(f"{pct(d * g[f'exc{h}'].mean())} | {pct(net.mean())}")
                    L.append(f"| {col}={val} | {len(g)} | " + " | ".join(cs) + " |")
            svg_path(e2, f"{hyp}, k=2: mean cumulative excess return after event (N={len(e2)})",
                     rep / "charts" / f"{hyp}_k2.svg")
            L += ["", f"![{hyp} path](charts/{hyp}_k2.svg)", ""]
        verdicts[hyp] = (len(e2), passed)
        L += [f"**Phase 1 verdict {hyp}:** " + (f"PASS at h = {passed} → Phase 2" if passed else "REJECT (no horizon in the "
              f"expected window with net > 0 and excess CI > 0 at k = 2, N = {len(e2)})"), ""]
    L.insert(4, "## Verdicts\n\n" + "\n".join(f"- **{h}**: N = {n}, " + (f"PASS at {p}h" if p else "REJECT")
                                               for h, (n, p) in verdicts.items()) + "\n")
    (rep / "02_event_study.md").write_text("\n".join(L) + "\n")
    print("\n".join(f"{h}: N={n} {'PASS ' + str(p) if p else 'REJECT'}" for h, (n, p) in verdicts.items()))


if __name__ == "__main__":
    main()
