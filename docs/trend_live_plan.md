# Daily trend following — plan for going live

Status as of 2026-12-07. No bot is running: ORB and SMC were switched off (`_AUTO_START = ()` in `src/launcher.py`).

## Where we stand

- Every intraday strategy (ORB, SMC, ZZ, MS, Fib, VWAP, Momentum) has no edge once fees and the lookahead bugs are fixed. Funding extremes: no edge either. Details: `docs/results/backtest_results_edge_check.md` and `backtest_results_trend_funding.md`.
- **Daily Donchian trend, 55/20 long-only** is the only candidate that holds up:
  - 7 core markets (BTC, ETH, SOL, SP500, CL, SILVER, GOLD), chosen by a fixed rule: 166T, +1.47R/trade net.
  - Out of sample on 15 new markets (fixed config, never tested before): 382T, +0.99R/trade, 14/15 markets positive.
  - Time holdout (2026-06-07 → 12-07, all 22 markets): 25T, −2.7R. Not yet confirmed in recent data.
- Reproduce: `python -m backtest.run_backtest_trend --assets core|new|all [--config "55/20 long-only"] [--holdout "55/20 long-only"] [--delay 1]`

## Strategy rules (as backtested)

- Daily bars. Entry long when close > highest high of the previous 55 bars. Long-only.
- Initial stop = entry − 2 × ATR20 (fixed, not trailed).
- Exit at the close when close < lowest low of the previous 20 bars, or at the stop intraday (gap through the stop → fill at the open).
- One position per market. Risk per trade = fixed $ amount (to be decided, e.g. $10–20 at first).

## Requirements found by the perp-vs-proxy check

- **xyz markets must use bars on the US trading calendar**: fold weekend and holiday perp moves into the next trading day, and decide at about 16:00 ET using the perp price. Plain 24/7 perp candles turn 55 trading days into 55 calendar days and gave 76–92% signal agreement instead of 92–100%.
- Crypto markets: UTC daily bars, decision at 00:00 UTC.
- Fees: taker 0.0086%/side on xyz `growthMode: enabled` markets, 0.0864%/side on GOLD and MSTR (no growthMode), 0.0432%/side on crypto.
- Funding is a real cost for longs on most xyz markets (+2 to +13% p.a., NATGAS +50%). It is already in the backtest.
- Brent, CL and natgas perps drift from their ETFs (roll yield). The backtest carries the measured residual (`FUNDING_OVERRIDE`). Re-measure it after a few months live.

## Markets (22)

Core: BTC, ETH, SOL, xyz:SP500, xyz:CL, xyz:SILVER, xyz:GOLD.
New: xyz:XYZ100, NVDA, TSLA, AAPL, GOOGL, MU, AMD, INTC, MSTR, BRENTOIL, NATGAS, EWY; XRP, NEAR, ZEC.
Open question: keep INTC (the only negative market) — yes, unless there is a reason other than its result (dropping it would be selection by outcome).

## Status 2026-12-09: step 1 built (paper only)

- `src/strategies/trend.py`: a paper trader. It sends no orders and runs as STRATEGY=trend under the launcher (port 3005, heartbeat watched). It is not in `_AUTO_START`.
  - State lives in `data/trend_state.json`. Closed paper trades go to `data/trades.jsonl` (`"strategy": "trend", "paper": true`, R net of fees, slippage and real HL funding).
  - A first start begins flat. After downtime, missed bars are processed for exits only, never for entries.
- `python -m backtest.check_trend_parity` checks it against the backtest:
  - **Logic:** `trend.step` reproduces `simulate()` exactly on all 22 markets: same trades, same net R.
  - **Data**, comparing HL bars with the proxy bars:
    - Crypto: BTC 14/14, XRP 12/13, NEAR 10/10, ZEC 13/13, ETH 9/10, SOL 11/13 entries on the same date (2023 → 2026).
    - xyz stocks: all matching except NVDA and AAPL, which have one backtest-only entry each (last ~4 months; HL 1h history is short).
- **xyz bars use the regular session only (09:00–16:00 ET).** With 24h perp ranges, breakouts came a day late against the stock/ETF bars. With session bars, GOLD, TSLA and the other stocks match.
- **Commodity proxies differ from the perps:**
  - NATGAS: 4 live entries, 0 backtest entries. UNG was −10% below its 55-day high while the perp broke out, so UNG is a poor proxy and the NATGAS backtest (18T, +0.44R) says little about the perp.
  - CL and BRENTOIL: entries on different days.
  - Decide before going live whether to keep these three.

## Status 2026-12-16: live order path built ($10 risk, 18 markets)

- Decision: small live at **$10 risk per trade**. Live on 18 markets. Paper only: **BTC** (the account holds a manual BTC position, and HL nets positions per coin) and **CL, BRENTOIL, NATGAS** (proxy mismatch, see above). `DRY_RUN=true` makes every market paper.
- Entry: market buy of `10 / (entry − stop)` units at the decision time, **isolated** margin, leverage `int(entry / (2 × risk))` capped at the market max, so liquidation sits at about twice the stop distance and each position ties up about $20 margin. Then a reduce-only stop trigger at the backtest stop. If no stop can be placed after 2 tries, the position is closed at once.
- Exit: the resting stop, or a market close on a channel exit or a bar-detected stop. The exchange stop triggers on the 24/7 perp price, so xyz positions can stop out overnight where the session-bar backtest would show a gap-open exit on the next bar.
- Every 5-minute loop the bot reconciles with the exchange. A position gone from the exchange is recorded from its fills (`"paper": false`, `pnl_usd`, `pnl_r` incl. fees and estimated funding, and `pnl_r_paper` = the backtest-rule R of the same trade when the exit came from the bars). No entry on the bar in which an exchange stop fell.
- Verified with a fake exchange (entry sizing and leverage, failed stop → close, exchange stop → record and no same-bar re-entry, channel exit → close → cancel stop → record, BTC sends nothing, state round trip); logic parity with the backtest is unchanged.
- Do not trade the 18 live coins by hand on this account: positions net per coin, and the bot closes the whole coin position on exit.

## Next steps

1. ~~**Live strategy `src/strategies/trend.py`**~~ (done as paper trader, see status above; the live order path is still to do), following the existing launcher/heartbeat pattern (`orb.py`).
   - Build the daily bars itself: crypto UTC; xyz on the US trading calendar with weekend folding.
   - One decision per day per market group. Entries and exits are market orders at the decision time. The stop rests on the exchange as a trigger order.
   - All prices through `HyperliquidAPI.round_price()` and sizes through `round_size()` (call `get_meta_and_ctxs()` first, for the xyz dex too).
   - Check `extract_filled_size()` on closes for HIP-3 (the `market_close` bug, see AGENTS.md).
   - Verify: a dry-run mode that logs the signals. Compare its positions for the last 3 months against `run_backtest_trend` on the same data (same entries and exits).
2. **Paper or small live phase** (decision pending: paper only vs. live at $10–20 risk per trade).
   - Verify monthly with `.claude/skills/backtest-validation/live_parity.py` and the skill's step 6, day by day against the backtest.
3. **Review after ~60 trades (~1 year)**: live avg R vs. backtest (+0.5 to +1.0R expected after removing best-trade luck). Stop early if live clearly diverges from the backtest for a reason found in the logs, not just because of a losing streak.

## Before restarting any bot

- The API wallet `0xf46c…` is approved until 2027-06-05. The launcher's ntfy alarm warns 7 days before it expires.
- An unmanaged BTC position (0.135 BTC, stop at 40,469) is on the account. It belongs to no running strategy.
