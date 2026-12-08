"""Binance USDⓈ-M data for the liquidation research (BRIEF_liquidation_research.md, §3).

Steps (each cached under research/data/raw/binance/, re-runs skip existing files):
  1. pool      — coins ever listed on Hyperliquid ∩ every Binance UM perp that ever existed
                 (from the data.binance.vision bucket listing, so delisted coins are included)
  2. universe  — per month: BTC, ETH, SOL + the 15 others with the highest Binance quote volume
                 in the PREVIOUS month (liquidity at the time, not today → no survivorship bias)
  3. download  — for every coin ever in the universe: 1h klines, funding, 5m OI metrics
  4. process   — one 1h Parquet per coin: open high low close volume oi funding (+ empty liq cols)

Usage (repo root):
  python3.12 research/src/fetch_binance.py
"""

import io
import json
import pathlib
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import pandas as pd

ROOT    = pathlib.Path(__file__).resolve().parents[1]
RAW     = ROOT / "data" / "raw" / "binance"
PROC    = ROOT / "data" / "processed"
BUCKET  = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES   = "https://data.binance.vision"
START   = date(2020, 9, 1)          # first month with OI metrics
CORE    = ("BTC", "ETH", "SOL")
TOP_N   = 15
EXCLUDE = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI"}   # stablecoins
H_MS    = 3_600_000


def _get(url: str, tries: int = 4) -> bytes | None:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def _list(prefix: str) -> tuple[list[str], list[str]]:
    """(sub-prefixes, keys) under prefix, following pagination."""
    subs, keys, marker = [], [], ""
    while True:
        xml = _get(f"{BUCKET}?prefix={prefix}&delimiter=/&marker={marker}").decode()
        subs += re.findall(r"<Prefix>([^<]+/)</Prefix>", xml)[1:] if marker == "" else re.findall(r"<Prefix>([^<]+/)</Prefix>", xml)
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        nxt = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        if "<IsTruncated>true</IsTruncated>" not in xml or not nxt:
            break
        marker = nxt.group(1)
    return [s for s in subs if s != prefix], keys


def _months(a: date, b: date) -> list[str]:
    out, y, m = [], a.year, a.month
    while (y, m) <= (b.year, b.month):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _hl_coins() -> set[str]:
    req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps({"type": "meta"}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        meta = json.loads(r.read())
    # HL "kPEPE" = 1000 PEPE; Binance lists it as 1000PEPEUSDT
    return {("1000" + u["name"][1:]) if u["name"].startswith("k") and u["name"][1:].isupper() else u["name"]
            for u in meta["universe"]}


def _zip_csv(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    has_header = not first[:1].isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)


def _fetch(path: str) -> pathlib.Path | None:
    dst = RAW / path
    if dst.exists():
        return dst
    blob = _get(f"{FILES}/{path}")
    if blob is None:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    return dst


def _fetch_all(paths: list[str]) -> list[pathlib.Path | None]:
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(_fetch, paths))


def step_pool() -> list[str]:
    subs, _ = _list("data/futures/um/monthly/klines/")
    binance = {s.rstrip("/").split("/")[-1] for s in subs}
    hl = _hl_coins()
    pool = sorted(c for c in hl if f"{c}USDT" in binance and c not in EXCLUDE)
    (RAW / "pool.json").parent.mkdir(parents=True, exist_ok=True)
    (RAW / "pool.json").write_text(json.dumps(pool))
    print(f"pool: {len(hl)} HL coins, {len(binance)} Binance UM symbols ever, {len(pool)} on both")
    return pool


def step_universe(pool: list[str], last: date) -> dict[str, list[str]]:
    months = _months(date(START.year, START.month - 1, 1), last)
    paths = [f"data/futures/um/monthly/klines/{c}USDT/1d/{c}USDT-1d-{m}.zip" for c in pool for m in months]
    files = _fetch_all(paths)
    vol: dict[str, dict[str, float]] = {}
    for p, f in zip(paths, files):
        if f is None:
            continue
        c, m = p.split("/")[5][:-4], p[-11:-4]
        vol.setdefault(m, {})[c] = float(_zip_csv(f.read_bytes()).iloc[:, 7].sum())   # quote volume
    universe = {}
    for prev, m in zip(months, months[1:]):
        ranked = sorted((c for c in vol.get(prev, {}) if c not in CORE), key=lambda c: -vol[prev][c])
        universe[m] = list(CORE) + ranked[:TOP_N]
    (RAW / "universe.json").write_text(json.dumps(universe, indent=1))
    coins = sorted({c for v in universe.values() for c in v})
    print(f"universe: {len(universe)} months, {len(coins)} coins ever included")
    return universe


def step_download(universe: dict[str, list[str]], last_day: date) -> None:
    months = sorted(universe)
    members: dict[str, list[str]] = {}
    for m in months:
        for c in universe[m]:
            members.setdefault(c, []).append(m)
    paths = []
    for c, ms in members.items():
        # one month of warm-up before the first membership month (rolling 30-day z-scores)
        span = _months(date.fromisoformat(min(ms) + "-01").replace(day=1), date.fromisoformat(max(ms) + "-01"))
        first = date.fromisoformat(span[0] + "-01")
        warm = f"{first.year - (first.month == 1)}-{(first.month - 2) % 12 + 1:02d}"
        span = [warm] + span
        for m in span:
            paths.append(f"data/futures/um/monthly/klines/{c}USDT/1h/{c}USDT-1h-{m}.zip")
            paths.append(f"data/futures/um/monthly/fundingRate/{c}USDT/{c}USDT-fundingRate-{m}.zip")
        d0 = date.fromisoformat(span[0] + "-01")
        d1 = min(last_day, (pd.Timestamp(span[-1] + "-01") + pd.offsets.MonthEnd(0)).date())
        for d in pd.date_range(d0, d1, freq="D"):
            paths.append(f"data/futures/um/daily/metrics/{c}USDT/{c}USDT-metrics-{d:%Y-%m-%d}.zip")
    t = time.time()
    got = _fetch_all(paths)
    print(f"download: {len(paths)} files, {sum(g is None for g in got)} missing, {time.time() - t:.0f}s")


def step_process(universe: dict[str, list[str]]) -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    coins = sorted({c for v in universe.values() for c in v})
    for c in coins:
        # older kline files have no header row, newer ones do → align by position per file
        kl = [_zip_csv(p.read_bytes()).iloc[:, :8].set_axis(
                  ["t", "open", "high", "low", "close", "volume", "close_time", "quote_volume"], axis=1)
              for p in sorted((RAW / f"data/futures/um/monthly/klines/{c}USDT/1h").glob("*.zip"))]
        if not kl:
            continue
        k = pd.concat(kl)
        k = k.astype({"t": "int64"}).drop_duplicates("t").set_index("t").sort_index()
        k = k[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float)

        mt = [_zip_csv(p.read_bytes()) for p in sorted((RAW / f"data/futures/um/daily/metrics/{c}USDT").glob("*.zip"))]
        if mt:
            m = pd.concat(mt)
            m["ts"] = pd.to_datetime(m["create_time"], utc=True).dt.as_unit("ms").astype("int64")
            m = m.drop_duplicates("ts").set_index("ts").sort_index()
            # OI known at bar close: last snapshot with time <= bar open + 1h
            close_t = k.index.values + H_MS
            pos = m.index.searchsorted(close_t, side="right") - 1
            # Binance occasionally writes OI = 0 snapshots that recover the next hour → data error, drop
            oi = m["sum_open_interest"].astype(float).replace(0, float("nan")).values
            oiv = m["sum_open_interest_value"].astype(float).replace(0, float("nan")).values
            k["oi"] = [oi[i] if i >= 0 and close_t[j] - m.index[i] <= H_MS else float("nan") for j, i in enumerate(pos)]
            k["oi_usd"] = [oiv[i] if i >= 0 and close_t[j] - m.index[i] <= H_MS else float("nan") for j, i in enumerate(pos)]
        else:
            k["oi"] = k["oi_usd"] = float("nan")

        fr = [_zip_csv(p.read_bytes()) for p in sorted((RAW / f"data/futures/um/monthly/fundingRate/{c}USDT").glob("*.zip"))]
        if fr:
            f = pd.concat(fr)
            f = f.rename(columns={f.columns[0]: "ts"})
            f["ts"] = f["ts"].astype("int64")
            f = f.drop_duplicates("ts").set_index("ts").sort_index()
            rate = f["last_funding_rate"].astype(float)
            # latest funding rate settled at or before bar close, and its settlement interval
            close_t = k.index.values + H_MS
            pos = rate.index.searchsorted(close_t, side="right") - 1
            k["funding"] = [rate.iloc[i] if i >= 0 else float("nan") for i in pos]
            iv = f["funding_interval_hours"].astype(float)
            k["funding_interval_h"] = [iv.iloc[i] if i >= 0 else float("nan") for i in pos]
        else:
            k["funding"] = k["funding_interval_h"] = float("nan")

        k["liq_long_usd"] = k["liq_short_usd"] = float("nan")   # no liquidation data on Binance
        k.index.name = "t"
        k.to_parquet(PROC / f"binance_{c}.parquet")
    print(f"process: {len(coins)} coins → {PROC}")


def main():
    today = datetime.now(timezone.utc).date()
    last_month = (pd.Timestamp(today).replace(day=1) - pd.Timedelta(days=1)).date()   # last full month
    pool = json.loads((RAW / "pool.json").read_text()) if (RAW / "pool.json").exists() else step_pool()
    uni_path = RAW / "universe.json"
    universe = json.loads(uni_path.read_text()) if uni_path.exists() else step_universe(pool, last_month)
    step_download(universe, today)
    step_process(universe)


if __name__ == "__main__":
    main()
