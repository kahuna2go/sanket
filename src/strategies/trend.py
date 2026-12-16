"""Daily Donchian trend following, 55/20 long-only, on 22 Hyperliquid markets: 18 live, 4 paper.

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

Paper markets (PAPER_ONLY, and all markets when DRY_RUN is set): no orders are sent. Positions,
stops and exits are simulated on the completed daily bars exactly as in the backtest; closed trades
go to data/trades.jsonl with "paper": true and R net of fees, stop slippage and actual HL funding.

Live markets: the same signals, traded with RISK_USDC per trade.
  entry  market buy at the decision time, isolated margin, leverage chosen so liquidation sits at
         about twice the stop distance; then a reduce-only stop trigger rests on the exchange.
  exit   the resting stop (it triggers on the 24/7 perp price, also outside the xyz session), or a
         market close at the decision time on a channel exit or a bar-detected stop.
  Every loop the exchange positions are reconciled: a position gone from the exchange is recorded
  from its actual fills ("paper": false, pnl_r from fills, fees and estimated funding).
  BTC is paper only because the account holds a manual BTC position, and HL nets positions per coin.

State persists in data/trend_state.json, so a restart resumes open positions. A first start begins flat.
"""

import asyncio
import json
import logging
import os
import pathlib
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from src.trading.hyperliquid_api import HyperliquidAPI
from src.utils import trade_log

ET = ZoneInfo("America/New_York")
H_MS = 3_600_000
DAY_MS = 86_400_000
ENTRY_N, EXIT_N, ATR_N, STOP_ATR = 55, 20, 20, 2.0
SLIP = 0.0002                       # per side, on stop exits (as in the backtest)
RISK_USDC = 10.0                    # $ risk per live trade (entry − stop); paper R doesn't depend on it
SETTLE_MS = 5 * 60_000              # wait this long after a bar's close before using it
STATE_FILE = pathlib.Path(__file__).parent.parent.parent / "data" / "trend_state.json"

# market → taker fee round trip (measured; growthMode xyz markets are 10x cheaper than GOLD/MSTR)
CRYPTO = {"BTC": 0.000864, "ETH": 0.000864, "SOL": 0.000864, "XRP": 0.000864, "NEAR": 0.000864, "ZEC": 0.000864}
US = {"xyz:SP500": 0.000173, "xyz:CL": 0.000173, "xyz:SILVER": 0.000173, "xyz:GOLD": 0.001728,
      "xyz:XYZ100": 0.000173, "xyz:NVDA": 0.000173, "xyz:TSLA": 0.000173, "xyz:AAPL": 0.000173,
      "xyz:GOOGL": 0.000173, "xyz:MU": 0.000173, "xyz:AMD": 0.000173, "xyz:INTC": 0.000173,
      "xyz:MSTR": 0.001728, "xyz:BRENTOIL": 0.000173, "xyz:NATGAS": 0.000173, "xyz:EWY": 0.000173}
MARKETS = {**CRYPTO, **US}
# BTC: the account holds a manual BTC position (HL nets per coin). CL, BRENTOIL, NATGAS: their ETF
# proxies don't track the perps, so the backtest says little about them (docs/trend_live_plan.md).
PAPER_ONLY = {"BTC", "xyz:CL", "xyz:BRENTOIL", "xyz:NATGAS"}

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
    # live positions only (size 0 = paper)
    size: float = 0.0
    fill_px: float = 0.0
    opened_ms: int = 0
    sl_oid: int | None = None
    exit_reason: str = ""           # set once the position is being closed
    paper_r: float | None = None    # the backtest-rule R of the same trade, for parity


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

    def __init__(self, hl: HyperliquidAPI, dry_run: bool = False):
        self.hl = hl
        self.dry_run = dry_run
        self.positions: dict[str, Position] = {}
        self.closing: dict[str, Position] = {}   # live positions to close / record
        self.last_bar: dict[str, int] = {}
        self.stopped_at: dict[str, int] = {}     # exchange-stop time: no entry on the bar it fell in
        self._max_lev: dict[str, int] = {}
        self._load()

    def _live(self, market: str) -> bool:
        return not self.dry_run and market not in PAPER_ONLY

    def _load(self):
        if STATE_FILE.exists():
            s = json.loads(STATE_FILE.read_text())
            self.positions = {m: Position(**p) for m, p in s.get("positions", {}).items()}
            self.closing = {m: Position(**p) for m, p in s.get("closing", {}).items()}
            self.last_bar = s.get("last_bar", {})
            self.stopped_at = s.get("stopped_at", {})

    def _save(self):
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"positions": {m: asdict(p) for m, p in self.positions.items()},
                                   "closing": {m: asdict(p) for m, p in self.closing.items()},
                                   "last_bar": self.last_bar, "stopped_at": self.stopped_at}, indent=1))
        tmp.replace(STATE_FILE)

    async def run(self):
        live = [m for m in MARKETS if self._live(m)]
        logging.info("[TREND] Starting: 55/20 long-only, %d markets, %d live at $%.0f risk (dry_run=%s), "
                     "%d open positions", len(MARKETS), len(live), RISK_USDC, self.dry_run, len(self.positions))
        # round_size reads these caches; register the dex so orders on xyz:* resolve
        main_meta = await self.hl.get_meta_and_ctxs()
        xyz_meta = await self.hl.get_meta_and_ctxs(dex="xyz")
        self.hl.register_perp_dexs(["xyz"])
        for u in main_meta[0]["universe"] + xyz_meta[0]["universe"]:
            self._max_lev[u["name"]] = int(u["maxLeverage"])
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
            try:
                await self._reconcile()
            except Exception as e:
                logging.error("[TREND] reconcile failed: %s", e, exc_info=True)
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
            if pos is None and (stale or market in self.closing):
                continue                # never enter on an old signal, nor while still closing
            if pos is None and b.t > self.stopped_at.get(market, b.t):
                del self.stopped_at[market]
                continue                # the exchange stop fell in this bar: next entry from the next bar
            prev = pos
            pos, ev = step(bars, i, pos)
            if ev and ev["type"] == "entry":
                logging.info("[TREND] %s %s ENTRY long @ %s  stop=%s  risk/unit=%s  size=%.6g  (bar %s)",
                             market, "LIVE" if self._live(market) else "PAPER", ev["px"],
                             self.hl.round_price(ev["stop"]), round(pos.risk, 6), RISK_USDC / pos.risk, _fmt(b.t))
                if self._live(market):
                    pos = await self._open(market, pos)
            elif ev:
                if prev.size > 0:
                    await self._start_close(market, prev, ev, b)
                else:
                    await self._record_exit(market, prev, ev, b)
            if pos is None:
                self.positions.pop(market, None)
            else:
                self.positions[market] = pos
        self.last_bar[market] = bars[-1].t
        self._save()
        if pos is not None:
            logging.info("[TREND] %s holding %s long: entry %s, stop %s, last close %s (%+.2fR)",
                         market, "LIVE" if pos.size > 0 else "paper", pos.entry,
                         self.hl.round_price(pos.stop), bars[-1].close, (bars[-1].close - pos.entry) / pos.risk)

    # ── live orders ──────────────────────────────────────────────────────────

    async def _open(self, market: str, pos: Position) -> Position | None:
        """Market buy RISK_USDC / risk units with a resting stop. None if no protected position results."""
        size = self.hl.round_size(market, RISK_USDC / pos.risk)
        if size <= 0:
            logging.warning("[TREND] %s: size rounds to 0 — entry skipped", market)
            return None
        lev = max(1, min(self._max_lev.get(market, 1), int(pos.entry / (2 * pos.risk))))
        res = await self.hl.set_leverage(market, lev, is_cross=False)
        if not isinstance(res, dict) or res.get("status") != "ok":
            logging.error("[TREND] %s: setting %dx isolated failed (%s) — entry skipped", market, lev, res)
            return None
        opened_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        order = await self.hl.place_buy_order(market, size)
        filled = self.hl.extract_filled_size(order)
        if filled <= 0:
            logging.error("[TREND] %s: entry did not fill (%s) — entry skipped", market, order)
            return None
        fill_px = _avg_px(order) or pos.entry
        for attempt in (1, 2):
            sl_oids = self.hl.extract_oids(await self.hl.place_stop_loss(market, True, filled, pos.stop))
            if sl_oids:
                break
            logging.error("[TREND] %s: stop placement failed (attempt %d/2)", market, attempt)
        else:
            logging.critical("[TREND] %s: no stop could be placed — closing the unprotected position", market)
            await self.hl.place_close_order(market)
            return None
        logging.info("[TREND] %s LIVE filled %s @ %s (%dx isolated), stop %s resting (oid %s)",
                     market, filled, fill_px, lev, self.hl.round_price(pos.stop), sl_oids[0])
        return replace(pos, size=filled, fill_px=fill_px, opened_ms=opened_ms, sl_oid=sl_oids[0])

    async def _start_close(self, market: str, pos: Position, ev: dict, bar: Bar):
        """Hand a live position to _reconcile for closing; keep the backtest-rule R for parity."""
        funding = await self._funding(market, pos.entry_t, bar.t if not ev["stopped"] else bar.t - DAY_MS // 2)
        paper_r = net_r(pos, ev["px"], ev["stopped"], MARKETS[market], funding)
        logging.info("[TREND] %s LIVE EXIT signal (%s) at bar %s, backtest-rule R %+.2f",
                     market, ev["reason"], _fmt(bar.t), paper_r)
        self.closing[market] = replace(pos, exit_reason=ev["reason"], paper_r=round(paper_r, 3))

    async def _reconcile(self):
        """Match live positions with the exchange: close what must close, record what has closed."""
        live = {m: p for m, p in self.positions.items() if p.size > 0}
        if not live and not self.closing:
            return
        state = await self.hl.get_user_state()
        held = {p["coin"]: float(p.get("szi", 0) or 0) for p in state["positions"]}
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        for m, p in live.items():
            if held.get(m, 0.0) <= 0:      # the resting stop fired
                logging.info("[TREND] %s: position gone from the exchange — stop filled", m)
                del self.positions[m]
                self.closing[m] = replace(p, exit_reason="stop_exchange")
                self.stopped_at[m] = now_ms
        for m, p in list(self.closing.items()):
            if held.get(m, 0.0) > 0:
                filled = self.hl.extract_filled_size(await self.hl.place_close_order(m))
                logging.info("[TREND] %s: market close sent, filled %s of %s", m, filled, held[m])
                if filled <= 0:
                    logging.error("[TREND] %s: close did not fill — retrying next loop (stop still rests)", m)
                continue                    # record once the exchange shows the position flat
            if p.sl_oid:
                try:
                    await self.hl.cancel_order(m, p.sl_oid)
                except Exception as e:
                    logging.warning("[TREND] %s: stop cancel failed: %s", m, e)
            if await self._record_live(m, p):
                del self.closing[m]
        self._save()

    async def _record_live(self, market: str, p: Position) -> bool:
        """Log a closed live trade from its fills. False if the closing fills aren't visible yet."""
        fills = [f for f in await self.hl.get_recent_fills(limit=2000)
                 if self.hl._coin_matches(f.get("coin", ""), market) and (f.get("time") or 0) >= p.opened_ms]
        sells = [f for f in fills if f.get("side") == "A"]
        if not sells:
            logging.warning("[TREND] %s: flat but no closing fills found yet — retrying next loop", market)
            return False
        sold = sum(float(f["sz"]) for f in sells)
        exit_px = sum(float(f["px"]) * float(f["sz"]) for f in sells) / sold
        cash = sum(float(f["px"]) * float(f["sz"]) * (1 if f.get("side") == "A" else -1) for f in fills)
        fees = sum(float(f.get("fee", 0) or 0) for f in fills)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        funding_usd = await self._funding(market, p.opened_ms, now_ms) * p.fill_px * p.size
        pnl = cash - fees - funding_usd
        logging.info("[TREND] %s LIVE CLOSED (%s) @ %.6g  $%+.2f  %+.2fR (backtest-rule %sR)",
                     market, p.exit_reason, exit_px, pnl, pnl / RISK_USDC, p.paper_r)
        trade_log.append({
            "strategy": "trend", "paper": False, "asset": market, "dir": "long",
            "entry": p.fill_px, "entry_bar": _fmt(p.entry_t), "sl": p.stop, "size": p.size,
            "exit": round(exit_px, 6), "reason": p.exit_reason,
            "outcome": "win" if pnl > 0 else "loss", "pnl_usd": round(pnl, 2),
            "pnl_r": round(pnl / RISK_USDC, 3), "pnl_r_paper": p.paper_r,
            "fees_usd": round(fees, 4), "funding_usd": round(funding_usd, 4),
        })
        return True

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


def _avg_px(order_result) -> float | None:
    """Average fill price of a market order response, if it filled."""
    try:
        for st in order_result["response"]["data"]["statuses"]:
            if "filled" in st:
                return float(st["filled"]["avgPx"])
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
