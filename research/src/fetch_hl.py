"""Hyperliquid 1h candles and funding for every coin ever in the research universe.

Candles: Info-API candleSnapshot returns only the last ~5000 1h bars (~7 months).
Funding: Info-API fundingHistory, hourly, paginated, since HL launch (2023-05).
OI / liquidations: only in the S3 archive (requester pays) — not fetched, columns left empty.

Output: research/data/processed/hl_<COIN>.parquet (same columns as the Binance files).

Usage (repo root, after fetch_binance.py):
  python3.12 research/src/fetch_hl.py
"""

import json
import pathlib
import time
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
URL  = "https://api.hyperliquid.xyz/info"
H_MS = 3_600_000


def _post(body: dict):
    for i in range(6):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"rate limited: {body}")


def hl_name(coin: str) -> str:
    return "k" + coin[4:] if coin.startswith("1000") else coin


def main():
    universe = json.loads((ROOT / "data" / "raw" / "binance" / "universe.json").read_text())
    coins = sorted({c for v in universe.values() for c in v})
    now = int(time.time() * 1000)
    for c in coins:
        name = hl_name(c)
        bars = _post({"type": "candleSnapshot", "req": {"coin": name, "interval": "1h",
                                                        "startTime": now - 5000 * H_MS, "endTime": now}})
        fund, t = {}, int(pd.Timestamp("2023-05-01", tz="UTC").timestamp() * 1000)
        while t < now:
            rows = _post({"type": "fundingHistory", "coin": name, "startTime": t, "endTime": now})
            if not rows:
                break
            for r in rows:
                fund[r["time"] // H_MS * H_MS] = float(r["fundingRate"])
            nt = max(r["time"] for r in rows) + 1
            if nt <= t:
                break
            t = nt
            time.sleep(0.3)
        if not bars and not fund:
            print(f"{c}: no HL data ({name})")
            continue
        k = pd.DataFrame([{"t": b["t"], "open": float(b["o"]), "high": float(b["h"]), "low": float(b["l"]),
                           "close": float(b["c"]), "volume": float(b["v"])} for b in bars])
        f = pd.Series(fund, name="funding").sort_index()
        f.index.name = "t"
        if len(k):
            k = k.set_index("t").sort_index()
            # funding paid at the bar's close (hour t+1h) is the rate for that bar
            k["funding"] = f.reindex(k.index + H_MS).values
        k.to_parquet(PROC / f"hl_{c}.parquet") if len(k) else None
        f.to_frame().to_parquet(PROC / f"hl_{c}_funding.parquet")
        print(f"{c} ({name}): {len(k)} 1h bars, {len(f)} funding hours", flush=True)


if __name__ == "__main__":
    main()
