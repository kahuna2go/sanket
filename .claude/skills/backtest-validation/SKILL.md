---
name: backtest-validation
description: Validate a Sanket backtest before trusting its result. Use whenever a backtest in backtest/ is written or changed, before calling any config GO or claiming a strategy has an edge, before putting a strategy live or changing a live config, and when live results diverge from the backtest. Checks lookahead, stuck states, fees, data parity with live, statistics/overfitting, and live-vs-backtest parity.
---

# Backtest validation

Every big result in this repo that later collapsed came from the backtest, not the market: ORB retest_low SL lookahead, ORB 4h-bias lookahead, ZZ/MS/Fib 1h-bias lookahead, SMC stuck in FVG_WAIT, missing fees, a bias cache keyed by `id()`. Do every step below and report each one as PASS / FAIL / N/A with evidence (file:line, numbers). A single FAIL in steps 1–4 means the result is not usable — fix it, rerun, then continue.

## 1. Lookahead (read the simulation code)

- **Higher-timeframe bars**: a 1h/4h bar with open time `t` is known only at `t + interval`. Look for every lookup like `bias_list[k]["t"] <= ts` or `c["t"] < cutoff` — it must compare `t + interval_ms`. Our caches store bar *open* time.
- **Indicators on the entry bar**: anything computed from bar `i` (close, high, low, volume, RVOL) may only drive an entry at bar `i`'s close or later, never intrabar on bar `i`.
- **Stops/targets from unfinished bars**: SL/TP levels must use only data knowable at the entry moment (ORB retest_low used the completed retest bar's low while entering intrabar).
- **Same-bar ambiguity**: if SL and TP are both inside one bar, take the SL. After an intrabar entry, check the rest of the entry bar against the SL.
- **Probe**: rerun with every higher-TF input delayed one extra bar. A real edge shrinks a little; a lookahead edge collapses. Report both numbers.

## 2. Stuck states and coverage

- List every waiting state (pending setup, FVG_WAIT, awaiting retest). Each needs an exit: timeout, invalidation level, or day reset. No exit → FAIL.
- Print trades per half-year. Any half-year with 0 trades on liquid data, or a sudden drop, is a stuck state until proven otherwise.

## 3. Costs

R after fees: `r_net = r - FEE_RT * entry / abs(entry - initial_sl)`, deducted on every trade. Measured fee rates (from live fills, 2026):

| Market | Taker / side | Maker / side |
|---|---|---|
| HL crypto (SOL, ETH, BTC, HYPE) | 0.0432% | 0.0144% |
| xyz:SP500, xyz:CL, xyz:SILVER | 0.0086% | 0.0029% |
| xyz:GOLD | 0.0864% | 0.0288% |

Re-measure with `live_parity.py --fees` if unsure. Also report a slippage case: extra 0.02% per side on stop exits. A config that is only positive at 0 slippage is not GO.

## 4. Data parity with live

- The backtest must read the **same instrument and bar construction** the live strategy uses for every decision. Proxy data (SPY for xyz:SP500, Binance for HL perps) is acceptable for price paths only if checked; filters built from session-only bars (SPY 4h = 3 bars/day) vs 24/7 perp bars (6 bars/day) give different EMAs. Compare the live code path (`src/strategies/*.py`) line by line with the backtest.
- Timezones: tvdatafeed returns naive Vienna time; ORB sessions must use `America/New_York`.
- Caches: check the date range of every cache file used (`data/candles/*.json`); refetch if it ends before today. Never key a cache by `id()`.

## 5. Statistics and overfitting

- Report N, win%, avg R net, total R net, max DD, and the **half-year split** (`backtest/run_edge_check.py` has `_table(title, period, [(label, [(entry_ts, r_net), ...])])`).
- Count how many configs were tried for this strategy in total (all presets, all sessions). Report the number. The best of many configs is biased upward.
- **Holdout**: the last 6 months stay untouched while choosing a config. Choose on the earlier data, then run the chosen config once on the holdout and report it separately. Never pick by holdout result.
- GO bar: N ≥ 100, avg R ≥ +0.10 net of fees and slippage, holdout positive, at least 3 of 4 full half-years positive, and no single half-year contributing more than half of total R.

## 6. Live parity (strategy is or was live)

Run from the repo root:

```bash
python3.12 .claude/skills/backtest-validation/live_parity.py --coin xyz:SP500 --since 2026-09-30 --risk 50
```

It prints per-day live net PnL and R from Hyperliquid fills plus the effective fee rates. Line it up day by day with the backtest's trades for the same dates: direction must match on shared days, R should be close, and every day only one side traded needs a reason from `logs/<name>.log` on the server (`ssh root@178.105.135.229`, `~/sanket/logs/`). Typical reasons: rejected orders (API wallet), bias differences (data parity), hangs.

## Report

Append to the strategy's file in `docs/results/` (or `backtest_results_edge_check.md`): the six step verdicts, the net table with half-years, configs-tried count, holdout result, and the final verdict **EDGE / NO EDGE / INCONCLUSIVE**. Commit the fixes and the report.
