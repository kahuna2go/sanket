"""Daily Donchian trend following, 55/20 long-only, on 22 Hyperliquid markets. PAPER ONLY.

Rules (identical to backtest/run_backtest_trend.py, config "55/20 long-only"):
  entry  at a daily close above the highest high of the previous 55 bars
  stop   entry − 2 × ATR20 (fixed). A bar opening below the stop exits at its open, otherwise
         a low through the stop exits at the stop.
  exit   at a daily close below the lowest low of the previous 20 bars (checked after the stop)
  After an exit, the next possible entry is the following bar.

Daily bars, built from Hyperliquid perp candles:
  crypto: HL 1d candles (00:00 UTC close)
  xyz:    one bar per NYSE trading day from the HL 1h candles 09:00–16:00 ET (regular session
          only, like the stock/ETF proxies the backtest used; see backtest/check_trend_parity.py)

Paper mode: no orders are sent. Positions, stops and exits are simulated on the completed daily
bars exactly as in the backtest; closed trades go to data/trades.jsonl with "paper": true and
R net of fees, stop slippage and actual HL funding. State persists in data/trend_state.json,
so a restart resumes open paper positions. A first start begins flat.
"""

import asyncio
import json
import logging
import os
import pathlib
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from src.trading.hyperliquid_api import HyperliquidAPI
from src.utils import trade_log

ET = ZoneInfo("America/New_York")
H_MS = 3_600_000
DAY_MS = 86_400_000
ENTRY_N, EXIT_N, ATR_N, STOP_ATR = 55, 20, 20, 2.0
SLIP = 0.0002                       # per side, on stop exits (as in the backtest)
RISK_USDC = 10.0                    # paper size only; R results don't depend on it
SETTLE_MS = 5 * 60_000              # wait this long after a bar's close before using it
STATE_FILE = pathlib.Path(__file__).parent.parent.parent / "data" / "trend_state.json"

# market → taker fee round trip (measured; growthMode xyz markets are 10x cheaper than GOLD/MSTR)
CRYPTO = {"BTC": 0.000864, "ETH": 0.000864, "SOL": 0.000864, "XRP": 0.000864, "NEAR": 0.000864, "ZEC": 0.000864}
US = {"xyz:SP500": 0.000173, "xyz:CL": 0.000173, "xyz:SILVER": 0.000173, "xyz:GOLD": 0.001728,
      "xyz:XYZ100": 0.000173, "xyz:NVDA": 0.000173, "xyz:TSLA": 0.000173, "xyz:AAPL": 0.000173,
      "xyz:GOOGL": 0.000173, "xyz:MU": 0.000173, "xyz:AMD": 0.000173, "xyz:INTC": 0.000173,
      "xyz:MSTR": 0.001728, "xyz:BRENTOIL": 0.000173, "xyz:NATGAS": 0.000173, "xyz:EWY": 0.000173}
MARKETS = {**CRYPTO, **US}

# NYSE full-day closures. Early-close days (13:00 ET) are treated as normal 16:00 closes.
NYSE_HOLIDAYS = {date.fromisoformat(d) for d in (
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
)}
HOLIDAYS_UNTIL = date(2027, 12, 31)


@dataclass
class Bar:
    t: int          # close time, ms
    open: float
    high: float
    low: float
    close: float


@dataclass
class Position:
    entry: float
    entry_t: int    # close time of the entry bar
    stop: float
    risk: float     # entry − stop


# ── bar construction ─────────────────────────────────────────────────────────

def crypto_bars(candles_1d: list[dict], now_ms: int) -> list[Bar]:
    return [Bar(c["t"] + DAY_MS, c["open"], c["high"], c["low"], c["close"])
            for c in sorted(candles_1d, key=lambda c: c["t"]) if c["t"] + DAY_MS + SETTLE_MS <= now_ms]


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def us_close_ms(d: date) -> int:
    return int(datetime.combine(d, time(16), tzinfo=ET).timestamp() * 1000)


def us_bars(candles_1h: list[dict], now_ms: int) -> list[Bar]:
    """One bar per NYSE trading day from the seven 1h candles 09:00–16:00 ET (regular session).

    Overnight and weekend perp trading is left out, like the stock/ETF bars the backtest used:
    with 24h ranges, breakouts came a day late (parity check 2026-12-09).
    """
    by_day: dict[date, list[dict]] = {}
    for c in sorted(candles_1h, key=lambda c: c["t"]):
        dt = datetime.fromtimestamp(c["t"] / 1000, tz=ET)
        if is_trading_day(dt.date()) and 9 <= dt.hour < 16:
            by_day.setdefault(dt.date(), []).append(c)
    bars = []
    for d, g in sorted(by_day.items()):
        close = us_close_ms(d)
        if close + SETTLE_MS > now_ms or len(g) != 7:     # unfinished or incomplete session
            continue
        bars.append(Bar(close, g[0]["open"], max(c["high"] for c in g), min(c["low"] for c in g), g[-1]["close"]))
    return bars


# ── strategy rules (pure, shared with the parity check) ─────────────────────

def atr(bars: list[Bar], i: int) -> float | None:
    """Mean true range over bars i−19..i (as backtest _atr: needs i ≥ ATR_N)."""
    if i < ATR_N:
        return None
    trs = []
    for k in range(i - ATR_N + 1, i + 1):
        pc = bars[k - 1].close
        b = bars[k]
        trs.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
    return sum(trs) / ATR_N


def step(bars: list[Bar], i: int, pos: Position | None) -> tuple[Position | None, dict | None]:
    """Apply the rules to completed bar i. Returns (new position, event or None)."""
    b = bars[i]
    if pos is None:
        if i < max(ENTRY_N, ATR_N) + 1:
            return None, None
        if b.close > max(x.high for x in bars[i - ENTRY_N:i]):
            stop = b.close - STOP_ATR * atr(bars, i)
            return Position(b.close, b.t, stop, b.close - stop), {"type": "entry", "px": b.close, "stop": stop}
        return None, None
    if b.open <= pos.stop:
        return None, {"type": "exit", "px": b.open, "reason": "stop_gap", "stopped": True}
    if b.low <= pos.stop:
        return None, {"type": "exit", "px": pos.stop, "reason": "stop", "stopped": True}
    if b.close < min(x.low for x in bars[i - EXIT_N:i]):
        return None, {"type": "exit", "px": b.close, "reason": "channel", "stopped": False}
    return pos, None


def net_r(pos: Position, exit_px: float, stopped: bool, fee_rt: float, funding: float) -> float:
    """R after fees, stop slippage and funding paid (long pays positive funding), as in the backtest."""
    r = (exit_px - pos.entry) / pos.risk
    r -= fee_rt * pos.entry / pos.risk
    if stopped:
        r -= SLIP * pos.entry / pos.risk
    return r - funding * pos.entry / pos.risk


# ── live loop ────────────────────────────────────────────────────────────────

class Trend:
    LOOP_INTERVAL = 300  # seconds

    def __init__(self, hl: HyperliquidAPI):
        self.hl = hl
        self.positions: dict[str, Position] = {}
        self.last_bar: dict[str, int] = {}
        self._load()

    def _load(self):
        if STATE_FILE.exists():
            s = json.loads(STATE_FILE.read_text())
            self.positions = {m: Position(**p) for m, p in s.get("positions", {}).items()}
            self.last_bar = s.get("last_bar", {})

    def _save(self):
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"positions": {m: asdict(p) for m, p in self.positions.items()},
                                   "last_bar": self.last_bar}, indent=1))
        tmp.replace(STATE_FILE)

    async def run(self):
        logging.info("[TREND] Starting PAPER mode: 55/20 long-only, %d markets, %d open paper positions",
                     len(MARKETS), len(self.positions))
        heartbeat = os.getenv("HEARTBEAT_FILE")
        while True:
            if heartbeat:
                pathlib.Path(heartbeat).touch()
            if datetime.now(ET).date() > HOLIDAYS_UNTIL:
                logging.error("[TREND] NYSE holiday list ends %s — extend NYSE_HOLIDAYS", HOLIDAYS_UNTIL)
            for market in MARKETS:
                try:
                    await self._update(market)
                except Exception as e:
                    logging.error("[TREND] %s update failed: %s", market, e, exc_info=True)
            await asyncio.sleep(self.LOOP_INTERVAL)

    def _due(self, market: str, now_ms: int) -> int:
        """Close time of the latest bar that should be complete by now."""
        if market in CRYPTO:
            return (now_ms - SETTLE_MS) // DAY_MS * DAY_MS
        d = datetime.fromtimestamp(now_ms / 1000, tz=ET).date()
        while not (is_trading_day(d) and us_close_ms(d) + SETTLE_MS <= now_ms):
            d -= timedelta(days=1)
        return us_close_ms(d)

    async def _bars(self, market: str, now_ms: int) -> list[Bar]:
        if market in CRYPTO:
            return crypto_bars(await self.hl.get_candles(market, "1d", 120), now_ms)
        # 55 + 21 trading days ≈ 110 calendar days of 1h candles, plus margin
        return us_bars(await self.hl.get_candles(market, "1h", 24 * 130), now_ms)

    async def _update(self, market: str):
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        due = self._due(market, now_ms)
        last = self.last_bar.get(market)
        if last is not None and last >= due:
            return
        bars = await self._bars(market, now_ms)
        if not bars or bars[-1].t < due:
            logging.warning("[TREND] %s: bar closing %s not available yet", market, _fmt(due))
            return
        if last is None:
            # first start: begin flat, act from the next completed bar on
            self.last_bar[market] = bars[-1].t
            self._save()
            logging.info("[TREND] %s: initialised at bar %s (flat)", market, _fmt(bars[-1].t))
            return
        pos = self.positions.get(market)
        for i, b in enumerate(bars):
            if b.t <= last:
                continue
            stale = b.t < due           # a bar missed while the bot was down
            if pos is None and stale:
                continue                # never enter on an old signal
            pos, ev = step(bars, i, pos)
            if ev and ev["type"] == "entry":
                logging.info("[TREND] %s PAPER ENTRY long @ %s  stop=%s  risk/unit=%s  size=%.6g  (bar %s)",
                             market, ev["px"], self.hl.round_price(ev["stop"]), round(pos.risk, 6),
                             RISK_USDC / pos.risk, _fmt(b.t))
            elif ev:
                await self._record_exit(market, self.positions[market], ev, b)
            if pos is None:
                self.positions.pop(market, None)
            else:
                self.positions[market] = pos
        self.last_bar[market] = bars[-1].t
        self._save()
        if pos is not None:
            logging.info("[TREND] %s holding paper long: entry %s, stop %s, last close %s (%+.2fR)",
                         market, pos.entry, self.hl.round_price(pos.stop), bars[-1].close,
                         (bars[-1].close - pos.entry) / pos.risk)

    async def _record_exit(self, market: str, pos: Position, ev: dict, bar: Bar):
        exit_t = bar.t if not ev["stopped"] else bar.t - DAY_MS // 2
        funding = await self._funding(market, pos.entry_t, exit_t)
        gross = (ev["px"] - pos.entry) / pos.risk
        r = net_r(pos, ev["px"], ev["stopped"], MARKETS[market], funding)
        logging.info("[TREND] %s PAPER EXIT (%s) @ %s  gross %+.2fR  net %+.2fR  (entry %s on %s)",
                     market, ev["reason"], ev["px"], gross, r, pos.entry, _fmt(pos.entry_t))
        trade_log.append({
            "strategy": "trend", "paper": True, "asset": market, "dir": "long",
            "entry": pos.entry, "entry_bar": _fmt(pos.entry_t), "sl": pos.stop,
            "exit": ev["px"], "exit_bar": _fmt(bar.t), "reason": ev["reason"],
            "outcome": "win" if r > 0 else "loss", "pnl_r_gross": round(gross, 3), "pnl_r": round(r, 3),
            "funding": funding,
        })

    async def _funding(self, market: str, t0: int, t1: int) -> float:
        """Sum of HL hourly funding rates paid in (t0, t1]."""
        total, t = 0.0, t0 + 1
        while t <= t1:
            rows = await self.hl._retry(lambda s=t: self.hl.info.post(
                "/info", {"type": "fundingHistory", "coin": market, "startTime": s, "endTime": t1}))
            if not rows:
                break
            total += sum(float(r["fundingRate"]) for r in rows)
            t = max(r["time"] for r in rows) + 1
        return total


def _fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
