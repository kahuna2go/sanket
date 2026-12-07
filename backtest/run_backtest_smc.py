"""SOL SMC Scalping Backtest.

Strategy (Smart Money Concepts):
  1. 1H bias  (optional filter): bullish (HH/HL, swing_count ≥ 2) or bearish (LH/LL)
  2. 5M sweep: bar wicks beyond a recently confirmed swing low/high AND closes back inside
  3. 5M CHoCH: within 12 bars of the sweep, price closes beyond the pre-sweep swing high/low
  4. 5M FVG:   identify the most recent Fair Value Gap in the displacement candles
  5. Entry:    price retraces into the FVG (long: bar.low ≤ fvg_hi → enter at fvg_hi)
  6. SL:       below the sweep wick (bull) / above the sweep wick (bear)
  7. TP:       entry ± 3 × risk  (fixed 1:3 R:R)

Swing detection: lookback = 5 bars on each side (confirmed with 5-bar delay, no lookahead).
Sweep lookback: only sweep swings confirmed within the last 20 bars.
CHoCH timeout:  12 / 24 / 48 bars (tested across configs).

Config variations:
  Baseline / + Session (London 08-10 + NY 13:30-15:30 UTC) / + 1H Bias / + Both

Usage:
  python -m backtest.run_backtest_smc --assets SOL
  python -m backtest.run_backtest_smc --assets SOL --fetch --years 2
"""

import argparse
import asyncio
import pathlib
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
load_dotenv()

from backtest.fetch_history import load_cache, fetch_all, save_cache
from src.indicators.local_indicators import swing_structure, atr, adx

MIN_TRADES    = 20
TP_R          = 3.0
SL_R          = 1.0
FEE_RT        = 0.000864  # Hyperliquid taker fee, entry + exit (0.0432%/side, as charged on live fills)
BIAS_WINDOW    = 50   # 1H bars used for rolling bias computation

_UTC = timezone.utc

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _in_session_utc(ts_ms: int, windows: list[tuple[float, float]]) -> bool:
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=_UTC)
    hf = dt.hour + dt.minute / 60
    return any(s <= hf < e for s, e in windows)


def _resample(candles_5m: list[dict], n: int) -> list[dict]:
    """Resample 5m candles into n-bar groups (e.g. n=3 → 15m, n=12 → 1h)."""
    result = []
    group: list[dict] = []
    for c in candles_5m:
        group.append(c)
        if len(group) == n:
            result.append({
                "t":      group[0]["t"],
                "open":   group[0]["open"],
                "high":   max(g["high"]   for g in group),
                "low":    min(g["low"]    for g in group),
                "close":  group[-1]["close"],
                "volume": sum(g["volume"] for g in group),
            })
            group = []
    return result


def _resample_1h(candles_5m: list[dict]) -> list[dict]:
    return _resample(candles_5m, 12)


def _compute_1h_bias(candles_1h: list[dict]) -> list[str | None]:
    """Compute 1H bias for each bar using a rolling window ending before bar j.

    bias[j] = bias known at the START of 1H bar j (no lookahead).
    Returns "bull", "bear", or None (mixed / insufficient data).
    """
    result: list[str | None] = []
    for j in range(len(candles_1h)):
        if j < BIAS_WINDOW:
            result.append(None)
            continue
        s = swing_structure(candles_1h[j - BIAS_WINDOW:j], lookback=3)
        if s is None:
            result.append(None)
        elif s["trend"] == "HH_HL" and s["swing_count"] >= 2:
            result.append("bull")
        elif s["trend"] == "LH_LL" and s["swing_count"] >= 2:
            result.append("bear")
        else:
            result.append(None)
    return result


def _align_bias_to_5m(bias_1h: list[str | None], n_5m: int) -> list[str | None]:
    """Map 1H bias index j to all 5M bars k in [j*12, (j+1)*12)."""
    out: list[str | None] = []
    for k in range(n_5m):
        j = k // 12
        out.append(bias_1h[j] if j < len(bias_1h) else None)
    return out


# ---------------------------------------------------------------------------
# Swing detection (precomputed, no lookahead via SWING_LOOKBACK delay)
# ---------------------------------------------------------------------------

def _find_swings(candles: list[dict], lookback: int) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return (swing_lows, swing_highs) as (index, price) pairs.

    A swing at index j is confirmed in the simulation at bar j + lookback.
    """
    n = len(candles)
    highs = [c["high"] for c in candles]
    lows  = [c["low"]  for c in candles]
    sl: list[tuple[int, float]] = []
    sh: list[tuple[int, float]] = []
    for j in range(lookback, n - lookback):
        neighbors_l = lows[j - lookback:j] + lows[j + 1:j + lookback + 1]
        neighbors_h = highs[j - lookback:j] + highs[j + 1:j + lookback + 1]
        if lows[j]  < min(neighbors_l):
            sl.append((j, lows[j]))
        if highs[j] > max(neighbors_h):
            sh.append((j, highs[j]))
    return sl, sh


# ---------------------------------------------------------------------------
# ATR volatility filter (skip sweeps in low-ATR / range-bound regimes)
# ---------------------------------------------------------------------------

def _atr_ratio(candles: list[dict], atr_period: int, baseline_bars: int) -> list[float | None]:
    """ratio[i] = atr(i) / trailing average atr over the prior baseline_bars.

    None where atr or the trailing baseline isn't yet defined (no lookahead —
    baseline uses only bars before i).
    """
    atr_series = atr(candles, atr_period)
    n = len(atr_series)
    ratio: list[float | None] = [None] * n

    window: list[float] = []
    window_sum = 0.0
    for i in range(n):
        cur = atr_series[i]
        if window and cur is not None:
            baseline = window_sum / len(window)
            if baseline > 0:
                ratio[i] = cur / baseline
        val = atr_series[i]
        if val is not None:
            window.append(val)
            window_sum += val
            if len(window) > baseline_bars:
                window_sum -= window.pop(0)
    return ratio


# ---------------------------------------------------------------------------
# Equal highs/lows detection
# ---------------------------------------------------------------------------

_EQL_TOLERANCE_PCT = 0.15  # industry standard: 0.15% price tolerance


def _is_eql(price: float, swings: list[tuple[int, float]], exclude_idx: int) -> bool:
    """Return True if any other confirmed swing matches price within tolerance."""
    tol = price * _EQL_TOLERANCE_PCT / 100
    return any(abs(p - price) <= tol for idx, p in swings if idx != exclude_idx)


def _filter_eql(
    candidates: list[tuple[int, float]],
    all_visible: list[tuple[int, float]],
) -> list[tuple[int, float]]:
    """Return only those candidates that have a matching swing in all_visible."""
    return [(idx, p) for idx, p in candidates if _is_eql(p, all_visible, idx)]


# ---------------------------------------------------------------------------
# FVG detection
# ---------------------------------------------------------------------------

def _find_bullish_fvg(bars: list[dict]) -> tuple[float, float] | None:
    """Scan backward for the most recent bullish FVG.

    Bullish FVG: bars[i].high < bars[i+2].low  (gap between them).
    Returns (fvg_hi, fvg_lo) = (bars[i+2].low, bars[i].high), or None.
    """
    for i in range(len(bars) - 3, -1, -1):
        if bars[i]["high"] < bars[i + 2]["low"]:
            return bars[i + 2]["low"], bars[i]["high"]
    return None


def _find_bearish_fvg(bars: list[dict]) -> tuple[float, float] | None:
    """Scan backward for the most recent bearish FVG.

    Bearish FVG: bars[i].low > bars[i+2].high  (gap between them).
    Returns (fvg_hi, fvg_lo) = (bars[i].low, bars[i+2].high), or None.
    """
    for i in range(len(bars) - 3, -1, -1):
        if bars[i]["low"] > bars[i + 2]["high"]:
            return bars[i]["low"], bars[i + 2]["high"]
    return None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_WIN_NARROW  = [(8.0, 10.0), (13.5, 15.5)]          # 3.5h — London open + NY open
_WIN_MEDIUM  = [(7.0, 11.5), (13.0, 16.5)]          # 8h   — extended London + overlap + NY
_WIN_BROAD   = [(7.0, 17.0)]                         # 10h  — full EU/US day
_WIN_XBROAD  = [(6.0, 20.0)]                         # 14h  — near-24h excluding deep Asia


@dataclass
class SmcConfig:
    bias_filter:     bool                           = False
    session_windows: list[tuple[float,float]] | None = None  # None = no filter
    choch_timeout:   int                            = 48
    swing_lookback:  int                            = 5
    sweep_lookback:  int                            = 20
    fvg_entry:       str                            = "mid50"  # "top" or "mid50"
    sweep_mode:       str                            = "any"   # "any" | "eql_prefer" | "eql_only"
    fvg_wait_timeout: int | None                    = None    # None = unlimited; N = bars after CHoCH
    fvg_tp_invalidate: bool                         = False   # drop FVG_WAIT once price reaches the would-be TP before entry
    fvg_tf:           str                           = "5m"    # "5m" or "15m"
    atr_filter_mult:  float | None                  = None    # None = off; else min atr(14)/trailing-avg ratio to allow a sweep
    atr_baseline_bars: int                          = 288     # trailing window (5m bars) for the ATR baseline, ~24h
    adx_filter_min:   float | None                  = None    # None = off; else min ADX(14) (5m) to allow a sweep — filters range-bound chop
    retest_filter_bars: int | None                  = None    # None = off; else lookback (5m bars) to block same-range retest sweeps
    retest_tolerance_pct: float                     = 0.15    # % tolerance for "same level" comparison
    label:            str                           = "Baseline"


def _make_configs(eth_sweep: bool = False) -> list["SmcConfig"]:
    if eth_sweep:
        # Full parameter sweep for ETH (mirrors SOL exploration)
        configs = []
        # Session × Bias (CHoCH=48b, SL=5, mid50, sweep=any)
        for sess_label, sess_win in [
            ("No session", None),
            ("Narrow 08-10+13:30-15:30", _WIN_NARROW),
            ("Medium 07-11:30+13-16:30", _WIN_MEDIUM),
            ("Broad 07-17", _WIN_BROAD),
            ("XBroad 06-20", _WIN_XBROAD),
        ]:
            for bias, bias_label in [(False, "no bias"), (True, "+ bias")]:
                configs.append(SmcConfig(
                    session_windows=sess_win,
                    bias_filter=bias,
                    choch_timeout=48,
                    label=f"{sess_label} / {bias_label}",
                ))
        # CHoCH timeout sweep (Narrow session, no bias, mid50)
        for choch in [12, 24]:
            configs.append(SmcConfig(session_windows=_WIN_NARROW, choch_timeout=choch, label=f"Narrow / no bias / CHoCH {choch}b"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, bias_filter=True, choch_timeout=12, label="Narrow / + bias / CHoCH 12b"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, bias_filter=True, choch_timeout=24, label="Narrow / + bias / CHoCH 24b"))
        # Entry style (Narrow, no bias vs + bias)
        configs.append(SmcConfig(session_windows=_WIN_NARROW, fvg_entry="top", label="Narrow / no bias / entry@top"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, bias_filter=True, fvg_entry="top", label="Narrow / + bias  / entry@top"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, bias_filter=True, fvg_entry="mid50", label="Narrow / + bias  / entry@mid50"))
        # Sweep mode (Narrow, no bias, mid50)
        configs.append(SmcConfig(session_windows=_WIN_NARROW, sweep_mode="eql_prefer", label="Narrow / no bias / eql_prefer"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, sweep_mode="eql_only",   label="Narrow / no bias / eql_only"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, bias_filter=True, sweep_mode="eql_only", label="Narrow / + bias  / eql_only"))
        # Swing lookback (Narrow, no bias, mid50, CHoCH 48b)
        configs.append(SmcConfig(session_windows=_WIN_NARROW, swing_lookback=3, label="Narrow / no bias / SL3"))
        configs.append(SmcConfig(session_windows=_WIN_NARROW, swing_lookback=7, label="Narrow / no bias / SL7"))
        # 15m FVG — session × bias grid (same as 5m block above, fvg_tf="15m")
        for sess_label, sess_win in [
            ("No session", None),
            ("Narrow 08-10+13:30-15:30", _WIN_NARROW),
            ("Medium 07-11:30+13-16:30", _WIN_MEDIUM),
            ("Broad 07-17", _WIN_BROAD),
            ("XBroad 06-20", _WIN_XBROAD),
        ]:
            for bias, bias_label in [(False, "no bias"), (True, "+ bias")]:
                configs.append(SmcConfig(
                    session_windows=sess_win,
                    bias_filter=bias,
                    choch_timeout=48,
                    fvg_tf="15m",
                    label=f"15mFVG / {sess_label} / {bias_label}",
                ))
        return configs
    return [
        SmcConfig(session_windows=_WIN_NARROW,              label="Candidate A (5m FVG)"),
        SmcConfig(session_windows=_WIN_NARROW, fvg_tf="15m", label="Candidate A (15m FVG)"),
        SmcConfig(session_windows=_WIN_BROAD,               label="Candidate B"),
    ]


def _make_atr_configs(asset: str) -> list["SmcConfig"]:
    """ATR low-volatility filter sweep, built on top of each asset's live config."""
    if asset == "ETH":
        base = dict(session_windows=_WIN_NARROW, fvg_tf="15m")
    else:
        base = dict(session_windows=_WIN_NARROW)
    configs = [SmcConfig(**base, label="Live config (no ATR filter)")]
    for mult in [0.6, 0.7, 0.8, 0.9, 1.0, 1.2]:
        configs.append(SmcConfig(**base, atr_filter_mult=mult, label=f"+ ATR filter >= {mult}x 24h avg"))
    return configs


def _make_adx_configs(asset: str) -> list["SmcConfig"]:
    """ADX trend-strength filter sweep — skips sweeps while the market is range-bound (low ADX)."""
    if asset == "ETH":
        base = dict(session_windows=_WIN_NARROW, fvg_tf="15m")
    else:
        base = dict(session_windows=_WIN_NARROW)
    configs = [SmcConfig(**base, label="Live config (no ADX filter)")]
    for min_adx in [15, 18, 20, 22, 25, 30]:
        configs.append(SmcConfig(**base, adx_filter_min=min_adx, label=f"+ ADX filter >= {min_adx}"))
    return configs


def _make_retest_configs(asset: str) -> list["SmcConfig"]:
    """Same-range retest filter sweep — blocks a new sweep when its own swept level

    is within tolerance of the opposite-direction sweep's CHoCH target from the
    recent lookback window (i.e. the same range is being chopped from both sides).
    """
    if asset == "ETH":
        base = dict(session_windows=_WIN_NARROW, fvg_tf="15m")
    else:
        base = dict(session_windows=_WIN_NARROW)
    configs = [SmcConfig(**base, label="Live config (no retest filter)")]
    for bars, hours in [(96, "8h"), (144, "12h"), (288, "24h"), (576, "48h")]:
        configs.append(SmcConfig(**base, retest_filter_bars=bars, label=f"+ Retest filter, lookback={hours}"))
    for tol in [0.3, 0.5, 1.0]:
        configs.append(SmcConfig(**base, retest_filter_bars=288, retest_tolerance_pct=tol,
                                  label=f"+ Retest filter, 24h lookback, tol={tol}%"))
    return configs


def _make_fvgwait_configs(asset: str) -> list["SmcConfig"]:
    """Stale-FVG_WAIT fixes on top of each asset's live config.

    A: give up FVG_WAIT after N bars.  B: give up once price reaches the setup's
    TP level before filling the FVG (the move happened without us).
    """
    base = dict(session_windows=_WIN_NARROW, retest_filter_bars=288, retest_tolerance_pct=0.3)
    if asset == "ETH":
        base["fvg_tf"] = "15m"
    configs = [SmcConfig(**base, label="Live config (no FVG_WAIT exit)")]
    for bars, hours in [(48, "4h"), (96, "8h"), (144, "12h"), (288, "24h"), (576, "48h")]:
        configs.append(SmcConfig(**base, fvg_wait_timeout=bars, label=f"A: FVG_WAIT timeout {hours}"))
    configs.append(SmcConfig(**base, fvg_tp_invalidate=True, label="B: invalidate at TP level"))
    configs.append(SmcConfig(**base, fvg_tp_invalidate=True, fvg_wait_timeout=288, label="B + A 24h"))
    return configs


ALL_SMC_CONFIGS = _make_configs()  # overridden by --eth-sweep at runtime


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def _run_simulation(
    candles_5m: list[dict],
    bias_5m: list[str | None],
    cfg: SmcConfig,
    candles_15m: list[dict] | None = None,
    debug: bool = False,
    atr_ratio: list[float | None] | None = None,
    adx_series: list[float | None] | None = None,
) -> dict:
    n = len(candles_5m)
    if n < 100:
        return {}

    lb = cfg.swing_lookback
    swing_lows, swing_highs = _find_swings(candles_5m, lb)

    trades: list[float] = []
    durations: list[float] = []   # trade duration in hours

    # State machine
    state = "IDLE"
    sweep_type      = ""
    sweep_price     = 0.0   # bull: sweep low; bear: sweep high
    sweep_bar_idx   = 0
    choch_deadline  = 0
    choch_target    = 0.0   # CHoCH fires when price closes beyond this level
    fvg_hi = fvg_lo = 0.0   # bull: entry at fvg_hi; bear: entry at fvg_lo
    fvg_wait_start  = 0     # bar index when FVG_WAIT began
    trade_open_bar  = 0     # bar index when IN_TRADE began
    trade_type      = ""
    trade_entry     = trade_sl = trade_tp = 0.0

    # Pointers into pre-sorted swing lists (advanced as bars confirm)
    sl_ptr = sh_ptr = 0
    visible_swing_lows:  list[tuple[int, float]] = []
    visible_swing_highs: list[tuple[int, float]] = []
    # Window-start pointers for O(1) recent-swing lookup (advanced monotonically)
    recent_sl_start = recent_sh_start = 0

    # Last confirmed sweep (any type) — used by the same-range retest filter
    last_sweep: tuple[str, float, float, int] | None = None  # (type, sweep_price, choch_target, bar_idx)

    d_sweeps = d_timeout = d_no_fvg = d_inval = d_fvg_timeout = d_opened = d_atr_skip = d_retest_skip = 0

    for i in range(n):
        bar = candles_5m[i]

        # Advance visible swings: swing at j confirmed at bar j + lb
        while sl_ptr < len(swing_lows)  and swing_lows[sl_ptr][0]  + lb <= i:
            visible_swing_lows.append(swing_lows[sl_ptr])
            sl_ptr += 1
        while sh_ptr < len(swing_highs) and swing_highs[sh_ptr][0] + lb <= i:
            visible_swing_highs.append(swing_highs[sh_ptr])
            sh_ptr += 1

        # ── IN_TRADE ──────────────────────────────────────────────────────────
        if state == "IN_TRADE":
            closed_r = None
            if trade_type == "long":
                if bar["low"] <= trade_sl:
                    closed_r = -SL_R
                elif bar["high"] >= trade_tp:
                    closed_r = TP_R
            else:
                if bar["high"] >= trade_sl:
                    closed_r = -SL_R
                elif bar["low"] <= trade_tp:
                    closed_r = TP_R
            if closed_r is not None:
                trades.append(closed_r - FEE_RT * trade_entry / abs(trade_entry - trade_sl))
                durations.append((i - trade_open_bar) * 5 / 60)  # bars → hours
                state = "IDLE"
            continue

        # ── FVG_WAIT ──────────────────────────────────────────────────────────
        if state == "FVG_WAIT":
            if cfg.fvg_wait_timeout and i > fvg_wait_start + cfg.fvg_wait_timeout:
                d_fvg_timeout += 1; state = "IDLE"; continue
            mid = (fvg_hi + fvg_lo) / 2
            bull_trigger = mid  if cfg.fvg_entry == "mid50" else fvg_hi
            bear_trigger = mid  if cfg.fvg_entry == "mid50" else fvg_lo
            if cfg.fvg_tp_invalidate:
                if sweep_type == "bull":
                    tp_level = bull_trigger + TP_R * (bull_trigger - sweep_price)
                    reached = bar["high"] >= tp_level
                else:
                    tp_level = bear_trigger - TP_R * (sweep_price - bear_trigger)
                    reached = bar["low"] <= tp_level
                if reached:
                    d_inval += 1; state = "IDLE"; continue

            if sweep_type == "bull":
                if bar["close"] < fvg_lo:
                    # Price closed below FVG bottom — setup invalidated
                    d_inval += 1; state = "IDLE"
                elif bar["low"] <= bull_trigger:
                    # Price enters FVG → long entry
                    entry = bull_trigger
                    risk  = entry - sweep_price
                    if risk > 0:
                        trade_entry    = entry
                        trade_sl       = sweep_price
                        trade_tp       = entry + TP_R * risk
                        trade_type     = "long"
                        trade_open_bar = i
                        state          = "IN_TRADE"
                        d_opened      += 1
                    else:
                        state = "IDLE"
            else:  # bear
                if bar["close"] > fvg_hi:
                    d_inval += 1; state = "IDLE"
                elif bar["high"] >= bear_trigger:
                    # Price enters FVG → short entry
                    entry = bear_trigger
                    risk  = sweep_price - entry
                    if risk > 0:
                        trade_entry    = entry
                        trade_sl       = sweep_price
                        trade_tp       = entry - TP_R * risk
                        trade_type     = "short"
                        trade_open_bar = i
                        state          = "IN_TRADE"
                        d_opened      += 1
                    else:
                        state = "IDLE"
            continue

        # ── SWEPT ─────────────────────────────────────────────────────────────
        if state == "SWEPT":
            if i > choch_deadline:
                d_timeout += 1; state = "IDLE"
            elif sweep_type == "bull" and bar["close"] > choch_target:
                if cfg.fvg_tf == "15m" and candles_15m:
                    # Group from the sweep bar, complete 15m groups only — as live smc.py does.
                    disp = _resample(candles_5m[sweep_bar_idx:i + 1], 3)
                else:
                    disp = candles_5m[sweep_bar_idx:i + 1]
                fvg = _find_bullish_fvg(disp)
                if fvg:
                    fvg_hi, fvg_lo = fvg
                    fvg_wait_start = i
                    state = "FVG_WAIT"
                else:
                    d_no_fvg += 1; state = "IDLE"
            elif sweep_type == "bear" and bar["close"] < choch_target:
                if cfg.fvg_tf == "15m" and candles_15m:
                    # Group from the sweep bar, complete 15m groups only — as live smc.py does.
                    disp = _resample(candles_5m[sweep_bar_idx:i + 1], 3)
                else:
                    disp = candles_5m[sweep_bar_idx:i + 1]
                fvg = _find_bearish_fvg(disp)
                if fvg:
                    fvg_hi, fvg_lo = fvg
                    fvg_wait_start = i
                    state = "FVG_WAIT"
                else:
                    d_no_fvg += 1; state = "IDLE"
            continue

        # ── IDLE: detect sweeps ───────────────────────────────────────────────
        # Advance recent-window start pointers (O(1) amortized)
        while recent_sl_start < len(visible_swing_lows)  and visible_swing_lows[recent_sl_start][0]  < i - cfg.sweep_lookback:
            recent_sl_start += 1
        while recent_sh_start < len(visible_swing_highs) and visible_swing_highs[recent_sh_start][0] < i - cfg.sweep_lookback:
            recent_sh_start += 1
        recent_lows  = visible_swing_lows[recent_sl_start:]
        recent_highs = visible_swing_highs[recent_sh_start:]

        # Apply EQL/EQH filtering to candidate sweep levels
        if cfg.sweep_mode == "eql_only":
            candidate_lows  = _filter_eql(recent_lows,  visible_swing_lows)
            candidate_highs = _filter_eql(recent_highs, visible_swing_highs)
        elif cfg.sweep_mode == "eql_prefer":
            eql_lows  = _filter_eql(recent_lows,  visible_swing_lows)
            eql_highs = _filter_eql(recent_highs, visible_swing_highs)
            candidate_lows  = eql_lows  if eql_lows  else recent_lows
            candidate_highs = eql_highs if eql_highs else recent_highs
        else:  # "any"
            candidate_lows  = recent_lows
            candidate_highs = recent_highs

        bias = bias_5m[i]

        atr_ok = True
        if cfg.atr_filter_mult is not None:
            r = atr_ratio[i] if atr_ratio else None
            atr_ok = r is not None and r >= cfg.atr_filter_mult
        adx_ok = True
        if cfg.adx_filter_min is not None:
            a = adx_series[i] if adx_series else None
            adx_ok = a is not None and a >= cfg.adx_filter_min
        vol_ok = atr_ok and adx_ok

        # Bullish sweep — all visible_swing_highs are confirmed at j+lb<=i, so j<i always
        if candidate_lows and (not cfg.bias_filter or bias == "bull"):
            _, sl_price = candidate_lows[-1]
            if bar["low"] < sl_price and bar["close"] > sl_price:
                if cfg.session_windows is None or _in_session_utc(bar["t"], cfg.session_windows):
                    if visible_swing_highs:
                        target = visible_swing_highs[-1][1]
                        is_retest = False
                        if cfg.retest_filter_bars is not None and last_sweep is not None:
                            lt_type, lt_sweep, lt_target, lt_bar = last_sweep
                            tol = cfg.retest_tolerance_pct / 100
                            if lt_type != "bull" and i - lt_bar <= cfg.retest_filter_bars:
                                is_retest = (abs(target - lt_sweep) <= lt_sweep * tol
                                             or abs(bar["low"] - lt_target) <= lt_target * tol)
                        if not vol_ok:
                            d_atr_skip += 1
                        elif is_retest:
                            d_retest_skip += 1
                        else:
                            state          = "SWEPT"
                            sweep_type     = "bull"
                            sweep_price    = bar["low"]
                            sweep_bar_idx  = i
                            choch_deadline = i + cfg.choch_timeout
                            choch_target   = target
                            last_sweep     = (sweep_type, sweep_price, choch_target, i)
                            d_sweeps      += 1
                            continue

        # Bearish sweep
        if candidate_highs and (not cfg.bias_filter or bias == "bear"):
            _, sh_price = candidate_highs[-1]
            if bar["high"] > sh_price and bar["close"] < sh_price:
                if cfg.session_windows is None or _in_session_utc(bar["t"], cfg.session_windows):
                    if visible_swing_lows:
                        target = visible_swing_lows[-1][1]
                        is_retest = False
                        if cfg.retest_filter_bars is not None and last_sweep is not None:
                            lt_type, lt_sweep, lt_target, lt_bar = last_sweep
                            tol = cfg.retest_tolerance_pct / 100
                            if lt_type != "bear" and i - lt_bar <= cfg.retest_filter_bars:
                                is_retest = (abs(target - lt_sweep) <= lt_sweep * tol
                                             or abs(bar["high"] - lt_target) <= lt_target * tol)
                        if not vol_ok:
                            d_atr_skip += 1
                        elif is_retest:
                            d_retest_skip += 1
                        else:
                            state          = "SWEPT"
                            sweep_type     = "bear"
                            sweep_price    = bar["high"]
                            sweep_bar_idx  = i
                            choch_deadline = i + cfg.choch_timeout
                            choch_target   = target
                            last_sweep     = (sweep_type, sweep_price, choch_target, i)
                            d_sweeps      += 1

    # Close any still-open trade at end of dataset
    if state == "IN_TRADE":
        last_close = candles_5m[-1]["close"]
        if trade_type == "long":
            risk = trade_entry - trade_sl
            r = (last_close - trade_entry) / risk if risk > 0 else 0.0
        else:
            risk = trade_sl - trade_entry
            r = (trade_entry - last_close) / risk if risk > 0 else 0.0
        trades.append(r - FEE_RT * trade_entry / risk if risk > 0 else r)
        durations.append((n - 1 - trade_open_bar) * 5 / 60)

    if debug:
        print(f"    [debug] sweeps={d_sweeps}  choch_timeout={d_timeout}"
              f"  no_fvg={d_no_fvg}  fvg_inval={d_inval}  fvg_timeout={d_fvg_timeout}"
              f"  atr_skip={d_atr_skip}  retest_skip={d_retest_skip}  opened={d_opened}  closed={len(trades)}")

    if not trades:
        return {"trades": 0}

    wins      = sum(1 for r in trades if r > 0)
    total_r   = sum(trades)
    win_rs    = [r for r in trades if r > 0]
    avg_win_r = sum(win_rs) / len(win_rs) if win_rs else 0.0

    peak = cum = max_dd = 0.0
    for r in trades:
        cum   += r
        peak   = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    sorted_d  = sorted(durations)
    n_d       = len(sorted_d)
    dur_mean  = sum(sorted_d) / n_d
    dur_med   = sorted_d[n_d // 2]
    dur_min   = sorted_d[0]
    dur_max   = sorted_d[-1]
    win_dur   = [d for d, r in zip(durations, trades) if r > 0]
    loss_dur  = [d for d, r in zip(durations, trades) if r <= 0]
    win_mean  = sum(win_dur)  / len(win_dur)  if win_dur  else 0.0
    loss_mean = sum(loss_dur) / len(loss_dur) if loss_dur else 0.0

    return {
        "trades":    len(trades),
        "wins":      wins,
        "win_rate":  wins / len(trades),
        "avg_win_r": avg_win_r,
        "total_r":   total_r,
        "avg_r":     total_r / len(trades),
        "max_dd_r":  -max_dd,
        "dur_mean":  dur_mean,
        "dur_med":   dur_med,
        "dur_min":   dur_min,
        "dur_max":   dur_max,
        "win_dur":   win_mean,
        "loss_dur":  loss_mean,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _verdict(stats: dict) -> str:
    n = stats.get("trades", 0)
    if n < MIN_TRADES:
        return f"INCONCLUSIVE (<{MIN_TRADES})"
    wr    = stats.get("win_rate", 0)
    avg_w = stats.get("avg_win_r", TP_R)
    be_wr = 1.0 / (1.0 + avg_w) if avg_w > 0 else 1.0
    return "GO ✓" if wr >= be_wr + 0.05 else "NO-GO ✗"


def _dt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=_UTC).strftime("%Y-%m-%d")


_STRATEGY_LABEL = "SMC Scalping: Sweep + CHoCH + FVG Fill  [sweep/CHoCH=5m, FVG=5m or 15m, TP=3×risk]"
_RESULTS_FILE = (
    pathlib.Path(__file__).parent.parent / "docs" / "results" / "backtest_results_smc.md"
)


def _print_table(asset: str, candles: list, all_stats: list):
    period = f"{_dt(candles[0]['t'])} → {_dt(candles[-1]['t'])}" if candles else "?"
    print(f"\n{'='*94}")
    print(f"Asset: {asset}   Period: {period}")
    print(f"Strategy: {_STRATEGY_LABEL}")
    print(f"{'='*94}")
    print(f"{'Config':<38} {'Trades':>7} {'Win%':>6} {'AvgWinR':>8} {'TotalR':>8} {'AvgR':>7} {'MaxDD':>7}  Verdict")
    print(f"{'-'*38} {'-'*7} {'-'*6} {'-'*8} {'-'*8} {'-'*7} {'-'*7}  {'-'*14}")
    for cfg, s in all_stats:
        if not s or s.get("trades", 0) == 0:
            print(f"{cfg.label:<38} {'—':>7}")
            continue
        print(
            f"{cfg.label:<38} "
            f"{s['trades']:>7} "
            f"{s['win_rate']*100:>5.1f}% "
            f"{s['avg_win_r']:>8.2f} "
            f"{s['total_r']:>+8.1f} "
            f"{s['avg_r']:>+7.3f} "
            f"{s['max_dd_r']:>7.1f}  "
            f"{_verdict(s)}"
        )
        if "dur_mean" in s:
            print(f"\n  Trade duration (hours):")
            print(f"    All trades — mean: {s['dur_mean']:.1f}h  median: {s['dur_med']:.1f}h  "
                  f"min: {s['dur_min']:.1f}h  max: {s['dur_max']:.1f}h")
            print(f"    Winners    — mean: {s['win_dur']:.1f}h")
            print(f"    Losers     — mean: {s['loss_dur']:.1f}h")


def _append_results_md(asset: str, candles: list, all_stats: list):
    period   = f"{_dt(candles[0]['t'])} → {_dt(candles[-1]['t'])}" if candles else "?"
    run_date = datetime.now(tz=_UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "\n---\n\n",
        f"**Asset:** {asset}  |  **Period:** {period}  |  **Run:** {run_date}  |  **Sweep/CHoCH TF:** 5m\n\n",
        f"**Strategy:** {_STRATEGY_LABEL}\n\n",
        "| Config | Trades | Win% | AvgWinR | TotalR | AvgR | MaxDD | Verdict |\n",
        "|--------|--------|------|---------|--------|------|-------|---------|\n",
    ]
    for cfg, s in all_stats:
        if not s or s.get("trades", 0) == 0:
            lines.append(f"| {cfg.label} | — | | | | | | |\n")
            continue
        lines.append(
            f"| {cfg.label} "
            f"| {s['trades']} "
            f"| {s['win_rate']*100:.1f}% "
            f"| {s['avg_win_r']:.2f} "
            f"| {s['total_r']:+.1f} "
            f"| {s['avg_r']:+.3f} "
            f"| {s['max_dd_r']:.1f}R "
            f"| {_verdict(s)} |\n"
        )
    header_needed = not _RESULTS_FILE.exists() or _RESULTS_FILE.stat().st_size == 0
    with open(_RESULTS_FILE, "a") as f:
        if header_needed:
            f.write("# Backtest Results Log — SMC Scalping\n\n")
        f.writelines(lines)


# ---------------------------------------------------------------------------
# Warm-up: reconstruct live state from recent historical bars
# ---------------------------------------------------------------------------

_WARMUP_BARS = 200   # ~17h of 5M data — covers any in-flight setup


def smc_warm_up(candles_5m: list[dict], cfg: SmcConfig) -> dict:
    """Replay recent candles through the SMC state machine.

    Returns the current state so a live strategy can pick up mid-setup
    after a restart or connection drop. Pass the last ~200 5M bars.
    """
    n = len(candles_5m)
    lb = cfg.swing_lookback
    swing_lows, swing_highs = _find_swings(candles_5m, lb)

    bias_1h = _compute_1h_bias(_resample_1h(candles_5m))
    bias_5m  = _align_bias_to_5m(bias_1h, n)

    state = "IDLE"
    sweep_type = ""; sweep_price = 0.0; sweep_bar_idx = 0
    choch_deadline = 0; choch_target = 0.0
    fvg_hi = fvg_lo = fvg_wait_start = 0
    trade_type = ""; trade_entry = trade_sl = trade_tp = 0.0
    trade_open_bar = 0

    sl_ptr = sh_ptr = 0
    visible_swing_lows:  list[tuple[int, float]] = []
    visible_swing_highs: list[tuple[int, float]] = []

    for i in range(n):
        bar = candles_5m[i]

        while sl_ptr < len(swing_lows)  and swing_lows[sl_ptr][0]  + lb <= i:
            visible_swing_lows.append(swing_lows[sl_ptr]);  sl_ptr += 1
        while sh_ptr < len(swing_highs) and swing_highs[sh_ptr][0] + lb <= i:
            visible_swing_highs.append(swing_highs[sh_ptr]); sh_ptr += 1

        if state == "IN_TRADE":
            if trade_type == "long":
                if bar["low"] <= trade_sl or bar["high"] >= trade_tp:
                    state = "IDLE"
            else:
                if bar["high"] >= trade_sl or bar["low"] <= trade_tp:
                    state = "IDLE"
            continue

        if state == "FVG_WAIT":
            if cfg.fvg_wait_timeout and i > fvg_wait_start + cfg.fvg_wait_timeout:
                state = "IDLE"; continue
            mid = (fvg_hi + fvg_lo) / 2
            bull_trigger = mid if cfg.fvg_entry == "mid50" else fvg_hi
            bear_trigger = mid if cfg.fvg_entry == "mid50" else fvg_lo
            if sweep_type == "bull":
                if bar["close"] < fvg_lo:
                    state = "IDLE"
                elif bar["low"] <= bull_trigger:
                    entry = bull_trigger; risk = entry - sweep_price
                    if risk > 0:
                        trade_entry = entry; trade_sl = sweep_price
                        trade_tp = entry + TP_R * risk
                        trade_type = "long"; trade_open_bar = i; state = "IN_TRADE"
                    else:
                        state = "IDLE"
            else:
                if bar["close"] > fvg_hi:
                    state = "IDLE"
                elif bar["high"] >= bear_trigger:
                    entry = bear_trigger; risk = sweep_price - entry
                    if risk > 0:
                        trade_entry = entry; trade_sl = sweep_price
                        trade_tp = entry - TP_R * risk
                        trade_type = "short"; trade_open_bar = i; state = "IN_TRADE"
                    else:
                        state = "IDLE"
            continue

        if state == "SWEPT":
            if i > choch_deadline:
                state = "IDLE"
            elif sweep_type == "bull" and bar["close"] > choch_target:
                disp = candles_5m[sweep_bar_idx:i + 1]
                fvg = _find_bullish_fvg(disp)
                if fvg:
                    fvg_hi, fvg_lo = fvg; fvg_wait_start = i; state = "FVG_WAIT"
                else:
                    state = "IDLE"
            elif sweep_type == "bear" and bar["close"] < choch_target:
                disp = candles_5m[sweep_bar_idx:i + 1]
                fvg = _find_bearish_fvg(disp)
                if fvg:
                    fvg_hi, fvg_lo = fvg; fvg_wait_start = i; state = "FVG_WAIT"
                else:
                    state = "IDLE"
            continue

        # IDLE
        recent_lows  = [s for s in visible_swing_lows  if s[0] >= i - cfg.sweep_lookback]
        recent_highs = [s for s in visible_swing_highs if s[0] >= i - cfg.sweep_lookback]
        if cfg.sweep_mode == "eql_only":
            recent_lows  = _filter_eql(recent_lows,  visible_swing_lows)
            recent_highs = _filter_eql(recent_highs, visible_swing_highs)
        elif cfg.sweep_mode == "eql_prefer":
            el = _filter_eql(recent_lows, visible_swing_lows)
            eh = _filter_eql(recent_highs, visible_swing_highs)
            recent_lows  = el if el else recent_lows
            recent_highs = eh if eh else recent_highs

        bias = bias_5m[i]
        if recent_lows and (not cfg.bias_filter or bias == "bull"):
            _, sl_price = recent_lows[-1]
            if bar["low"] < sl_price and bar["close"] > sl_price:
                if cfg.session_windows is None or _in_session_utc(bar["t"], cfg.session_windows):
                    highs_before = [s for s in visible_swing_highs if s[0] < i]
                    if highs_before:
                        state = "SWEPT"; sweep_type = "bull"
                        sweep_price = bar["low"]; sweep_bar_idx = i
                        choch_deadline = i + cfg.choch_timeout
                        choch_target = highs_before[-1][1]
                        continue
        if recent_highs and (not cfg.bias_filter or bias == "bear"):
            _, sh_price = recent_highs[-1]
            if bar["high"] > sh_price and bar["close"] < sh_price:
                if cfg.session_windows is None or _in_session_utc(bar["t"], cfg.session_windows):
                    lows_before = [s for s in visible_swing_lows if s[0] < i]
                    if lows_before:
                        state = "SWEPT"; sweep_type = "bear"
                        sweep_price = bar["high"]; sweep_bar_idx = i
                        choch_deadline = i + cfg.choch_timeout
                        choch_target = lows_before[-1][1]

    def _fmt(ts_ms: int) -> str:
        return datetime.fromtimestamp(ts_ms / 1000, tz=_UTC).strftime("%Y-%m-%d %H:%M UTC")

    last_ts = _fmt(candles_5m[-1]["t"])
    print(f"\nSMC warm-up (last {n} bars, as of {last_ts}):")

    if state == "IN_TRADE":
        direction = "LONG" if trade_type == "long" else "SHORT"
        opened_at = _fmt(candles_5m[trade_open_bar]["t"])
        print(f"  State: IN_TRADE [{direction}]")
        print(f"  Opened: {opened_at}  entry={trade_entry:.4f}  SL={trade_sl:.4f}  TP={trade_tp:.4f}")

    elif state == "FVG_WAIT":
        mid = (fvg_hi + fvg_lo) / 2
        trigger = mid if cfg.fvg_entry == "mid50" else (fvg_hi if sweep_type == "bull" else fvg_lo)
        sweep_ts = _fmt(candles_5m[sweep_bar_idx]["t"])
        choch_ts  = _fmt(candles_5m[fvg_wait_start]["t"])
        risk = abs(trigger - sweep_price)
        tp   = trigger + TP_R * risk if sweep_type == "bull" else trigger - TP_R * risk
        print(f"  State: FVG_WAIT [{sweep_type.upper()}]")
        print(f"  Sweep:  {sweep_ts}  price={sweep_price:.4f}")
        print(f"  CHoCH:  {choch_ts}  ✓ broke {choch_target:.4f}")
        print(f"  FVG:    {fvg_lo:.4f} – {fvg_hi:.4f}")
        print(f"  → Waiting for price to reach {trigger:.4f}")
        print(f"    Entry={trigger:.4f}  SL={sweep_price:.4f}  TP={tp:.4f}")

    elif state == "SWEPT":
        sweep_ts = _fmt(candles_5m[sweep_bar_idx]["t"])
        bars_left = choch_deadline - (n - 1)
        print(f"  State: SWEPT [{sweep_type.upper()}]")
        print(f"  Sweep:  {sweep_ts}  price={sweep_price:.4f}")
        print(f"  Waiting for CHoCH above {choch_target:.4f}  ({max(bars_left,0)} bars left)")

    else:
        print(f"  State: IDLE  (no active setup)")

    return {
        "state": state, "sweep_type": sweep_type, "sweep_price": sweep_price,
        "choch_target": choch_target, "fvg_hi": fvg_hi, "fvg_lo": fvg_lo,
        "trade_type": trade_type, "trade_entry": trade_entry,
        "trade_sl": trade_sl, "trade_tp": trade_tp,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

async def run_smc_asset(asset: str, years: int, fetch: bool, eth_sweep: bool = False, atr_sweep: bool = False, adx_sweep: bool = False, retest_sweep: bool = False, fvgwait_sweep: bool = False):
    from src.trading.hyperliquid_api import HyperliquidAPI

    cached = load_cache(asset, "5m")
    if cached is None or fetch:
        hl = HyperliquidAPI()
        await hl.get_meta_and_ctxs()
        print(f"Fetching {asset} 5m…", end=" ", flush=True)
        candles_5m, source = await fetch_all(hl, asset, "5m", years)
        save_cache(asset, "5m", candles_5m)
        print(f"{len(candles_5m)} bars [{source}]")
    else:
        candles_5m = cached

    if not candles_5m:
        print(f"{asset}: no 5m data available")
        return

    candles_15m = _resample(candles_5m, 3)
    candles_1h  = _resample(candles_5m, 12)
    print(f"  Resampled {len(candles_5m)} × 5m → {len(candles_15m)} × 15m, {len(candles_1h)} × 1h bars", flush=True)

    bias_1h = _compute_1h_bias(candles_1h)
    bias_5m = _align_bias_to_5m(bias_1h, len(candles_5m))

    if atr_sweep:
        configs = _make_atr_configs(asset)
    elif adx_sweep:
        configs = _make_adx_configs(asset)
    elif retest_sweep:
        configs = _make_retest_configs(asset)
    elif fvgwait_sweep:
        configs = _make_fvgwait_configs(asset)
    elif eth_sweep:
        configs = _make_configs(eth_sweep=True)
    else:
        configs = ALL_SMC_CONFIGS

    atr_ratio_cache: dict[int, list[float | None]] = {}
    adx_series_cache: list[float | None] | None = None
    all_stats = []
    for i, cfg in enumerate(configs):
        atr_ratio = None
        if cfg.atr_filter_mult is not None:
            if cfg.atr_baseline_bars not in atr_ratio_cache:
                atr_ratio_cache[cfg.atr_baseline_bars] = _atr_ratio(candles_5m, 14, cfg.atr_baseline_bars)
            atr_ratio = atr_ratio_cache[cfg.atr_baseline_bars]
        adx_series = None
        if cfg.adx_filter_min is not None:
            if adx_series_cache is None:
                adx_series_cache = adx(candles_5m, 14)
            adx_series = adx_series_cache
        all_stats.append((cfg, _run_simulation(
            candles_5m, bias_5m, cfg, candles_15m=candles_15m, debug=(i == 0),
            atr_ratio=atr_ratio, adx_series=adx_series,
        )))
    _print_table(asset, candles_5m, all_stats)
    _append_results_md(asset, candles_5m, all_stats)


async def run_warmup_asset(asset: str, fetch: bool):
    from src.trading.hyperliquid_api import HyperliquidAPI

    cached = load_cache(asset, "5m")
    if cached is None or fetch:
        hl = HyperliquidAPI()
        await hl.get_meta_and_ctxs()
        print(f"Fetching {asset} 5m…", end=" ", flush=True)
        candles_5m, source = await fetch_all(hl, asset, "5m", years=1)
        save_cache(asset, "5m", candles_5m)
        print(f"{len(candles_5m)} bars [{source}]")
    else:
        candles_5m = cached

    if not candles_5m:
        print(f"{asset}: no data"); return

    recent = candles_5m[-_WARMUP_BARS:]
    cfg = ALL_SMC_CONFIGS[0]   # Candidate A
    smc_warm_up(recent, cfg)


async def main_async(assets: list[str], years: int, fetch: bool, warmup: bool, eth_sweep: bool = False, atr_sweep: bool = False, adx_sweep: bool = False, retest_sweep: bool = False, fvgwait_sweep: bool = False):
    for asset in assets:
        if warmup:
            await run_warmup_asset(asset, fetch)
        else:
            await run_smc_asset(asset, years, fetch, eth_sweep=eth_sweep, atr_sweep=atr_sweep, adx_sweep=adx_sweep, retest_sweep=retest_sweep, fvgwait_sweep=fvgwait_sweep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", nargs="+", default=["SOL"])
    parser.add_argument("--years",  type=int,  default=2)
    parser.add_argument("--fetch",  action="store_true")
    parser.add_argument("--warmup", action="store_true",
                        help="Reconstruct current SMC state from recent bars")
    parser.add_argument("--eth-sweep", action="store_true",
                        help="Run full parameter sweep for ETH (session×bias×CHoCH×entry×sweep)")
    parser.add_argument("--atr-sweep", action="store_true",
                        help="Test ATR low-volatility filter thresholds on top of the live config")
    parser.add_argument("--adx-sweep", action="store_true",
                        help="Test ADX trend-strength filter thresholds on top of the live config")
    parser.add_argument("--retest-sweep", action="store_true",
                        help="Test same-range retest filter (lookback/tolerance) on top of the live config")
    parser.add_argument("--fvgwait-sweep", action="store_true",
                        help="Test stale-FVG_WAIT exits (timeout / TP-level invalidation) on top of the live config")
    args = parser.parse_args()
    asyncio.run(main_async(args.assets, args.years, args.fetch, args.warmup, eth_sweep=args.eth_sweep, atr_sweep=args.atr_sweep, adx_sweep=args.adx_sweep, retest_sweep=args.retest_sweep, fvgwait_sweep=args.fvgwait_sweep))


if __name__ == "__main__":
    main()
