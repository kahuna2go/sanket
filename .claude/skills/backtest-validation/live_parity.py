"""Live results per day from Hyperliquid fills, for comparing against a backtest.

Usage (repo root):
  python3.12 .claude/skills/backtest-validation/live_parity.py --coin xyz:SP500 --since 2026-09-30 --risk 50
  python3.12 .claude/skills/backtest-validation/live_parity.py --fees --since 2026-06-01

Reads HYPERLIQUID_VAULT_ADDRESS from .env. Days are UTC dates of the fills.
"""

import argparse
import os
from collections import defaultdict
from datetime import datetime, timezone

from dotenv import load_dotenv
from hyperliquid.info import Info
from hyperliquid.utils import constants


def _fills(address: str, since: datetime) -> list[dict]:
    info = Info(constants.MAINNET_API_URL, skip_ws=True)
    t = int(since.timestamp() * 1000)
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    out = []
    while t < end:
        batch = info.user_fills_by_time(address, t, end)
        if not batch:
            break
        out += batch
        if len(batch) < 2000:
            break
        t = max(f["time"] for f in batch) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", help="e.g. xyz:SP500, SOL")
    ap.add_argument("--since", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--risk", type=float, default=50.0, help="$ risked per trade, to express PnL in R")
    ap.add_argument("--fees", action="store_true", help="print effective fee rates per coin and maker/taker")
    args = ap.parse_args()

    load_dotenv(".env")
    since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    fills = [f for f in _fills(os.environ["HYPERLIQUID_VAULT_ADDRESS"], since) if f["feeToken"] == "USDC"]

    if args.fees:
        agg = defaultdict(lambda: [0.0, 0.0, 0])
        for f in fills:
            a = agg[(f["coin"], "taker" if f["crossed"] else "maker")]
            a[0] += float(f["fee"]); a[1] += float(f["px"]) * float(f["sz"]); a[2] += 1
        for (coin, kind), (fee, notional, n) in sorted(agg.items()):
            print(f"{coin:<12} {kind:<5} fills={n:<4} fee/side={100 * fee / notional:.4f}%")

    if args.coin:
        days = defaultdict(lambda: {"pnl": 0.0, "fee": 0.0, "dirs": set()})
        for f in sorted((f for f in fills if f["coin"] == args.coin), key=lambda f: f["time"]):
            d = days[datetime.fromtimestamp(f["time"] / 1000, tz=timezone.utc).date()]
            d["pnl"] += float(f["closedPnl"]); d["fee"] += float(f["fee"]); d["dirs"].add(f["dir"])
        total = 0.0
        for day, d in sorted(days.items()):
            net = d["pnl"] - d["fee"]
            total += net
            side = "long" if any("Long" in x for x in d["dirs"]) else "short"
            print(f"{day}  {side:<5}  net={net:+9.2f}  R={net / args.risk:+.2f}  fee={d['fee']:.2f}")
        print(f"{len(days)} days  net={total:+.2f}  R={total / args.risk:+.2f}")


if __name__ == "__main__":
    main()
