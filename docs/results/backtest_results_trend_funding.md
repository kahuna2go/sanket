# Daily trend following and funding extremes — validated (2026-12-07)

Assets BTC/ETH/SOL. Configs fixed before any run: 4 trend (Donchian 20/10 and 55/20, long+short and long-only) and 4 funding (p95/p99 × hold 24h/72h), so 8 tried in total. Holdout = 2026-06-07 → 2026-12-07, kept unseen until a config was chosen by a fixed rule (highest pooled in-sample avg R with N ≥ 100).

Commands: `python -m backtest.run_backtest_trend [--delay 1 | --holdout LABEL]`, `python -m backtest.run_backtest_funding [...]`.

## Validation (backtest-validation skill)

| Step | Trend | Funding |
|---|---|---|
| 1 Lookahead | PASS. Entry is at the signal bar's close, channels use bars before i, and ATR uses bars ≤ i. Probe with entry 1 day later: pooled 20/10 L+S +1.06 → +0.97R, 20/10 long-only +2.00 → +2.02R. Only a small shrink. | PASS. f24 uses rates ≤ T, percentiles use the 90 days before T, and ATR uses daily bars closed by T. Probe with entry 1h later: same picture, e.g. p95/24h −0.036 → −0.039R. |
| 2 Stuck states | PASS. No wait states, and every half-year has trades. | PASS. Exit is a fixed hold or the stop, and every half-year has trades. |
| 3 Costs | PASS. Fee 0.0864% RT, 0.02%/side slippage on stops, and funding while held (HL hourly from 2023-05, Binance 8h before). | PASS. Same fee and slippage, plus HL funding paid or received each hour. |
| 4 Data parity | CAVEAT. Prices are Binance spot daily, live would be HL perp. The daily close basis is small, but the 00:00 UTC close must match the live decision time. No live code exists yet. | CAVEAT. Prices are Binance 1h, funding is HL. No live code exists yet. |
| 5 Statistics | See below. FAIL on concentration: 2020-H2 is 53–55% of in-sample R. | All configs negative. |
| 6 Live parity | N/A (never live). | N/A |

## In-sample


Data: 2019-12-10 → 2026-06-07 (in-sample). Net of fee 0.0864% RT, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2020-H1 | 2020-H2 | 2021-H1 | 2021-H2 | 2022-H1 | 2022-H2 | 2023-H1 | 2023-H2 | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20/10 long+short — BTC | 64 | 41% | +84.3 | +1.316 | -6.7 | 4T +4.1 | 3T +67.7 | 2T -0.8 | 6T +1.5 | 5T +3.5 | 6T -5.4 | 7T +6.4 | 4T -0.5 | 5T +4.6 | 5T +3.1 | 4T +0.1 | 8T -4.5 | 5T +4.5 |
| 20/10 long+short — ETH | 61 | 39% | +53.4 | +0.876 | -9.8 | 4T +5.8 | 2T +38.0 | 2T +5.3 | 6T +1.2 | 3T +3.3 | 8T -6.6 | 5T +1.6 | 6T -1.0 | 5T +1.2 | 4T +1.6 | 6T -1.0 | 6T +1.0 | 4T +3.1 |
| 20/10 long+short — SOL | 58 | 40% | +55.6 | +0.959 | -8.0 | — | 2T +0.1 | 4T +27.4 | 4T +15.0 | 4T +4.2 | 5T -2.7 | 7T -1.7 | 4T +20.7 | 6T -2.0 | 5T -1.3 | 6T -2.1 | 6T -1.2 | 5T -0.8 |
| **20/10 long+short — pooled** | 183 | 40% | +193.3 | +1.056 | -16.2 | 8T +10.0 | 7T +105.7 | 8T +31.9 | 16T +17.7 | 12T +11.0 | 19T -14.7 | 19T +6.2 | 14T +19.2 | 16T +3.8 | 14T +3.3 | 16T -3.0 | 20T -4.7 | 14T +6.8 |
| 20/10 long-only — BTC | 36 | 42% | +83.0 | +2.307 | -6.2 | 3T +2.0 | 2T +68.2 | 1T -1.2 | 3T +2.3 | 2T -1.0 | 4T -4.1 | 4T +9.4 | 2T +1.7 | 2T +5.7 | 4T +4.0 | 1T +1.2 | 4T -3.1 | 4T -2.0 |
| 20/10 long-only — ETH | 34 | 47% | +53.5 | +1.573 | -4.5 | 3T +5.7 | 2T +38.0 | 1T +5.1 | 2T +2.3 | 1T -0.5 | 4T -1.7 | 3T +3.5 | 3T +1.7 | 3T +1.2 | 3T -0.2 | 2T -0.1 | 4T +0.8 | 3T -2.4 |
| 20/10 long-only — SOL | 30 | 40% | +63.2 | +2.107 | -4.4 | — | — | 2T +33.5 | 2T +16.3 | 1T -0.3 | 3T -3.0 | 4T -0.4 | 3T +21.4 | 4T -1.5 | 3T +0.4 | 2T -0.3 | 3T -1.1 | 3T -1.9 |
| **20/10 long-only — pooled** | 100 | 43% | +199.7 | +1.997 | -12.8 | 6T +7.8 | 4T +106.2 | 4T +37.5 | 7T +20.9 | 4T -1.8 | 11T -8.9 | 11T +12.5 | 8T +24.8 | 9T +5.5 | 10T +4.1 | 5T +0.9 | 11T -3.5 | 10T -6.4 |
| 55/20 long+short — BTC | 35 | 37% | +40.8 | +1.165 | -5.7 | 4T -2.9 | 2T +38.8 | 1T +0.1 | 4T -0.9 | 2T +2.8 | 2T -2.0 | 5T +0.7 | 3T -0.3 | 1T +1.4 | 2T +3.6 | 2T -0.3 | 3T -0.4 | 4T +0.1 |
| 55/20 long+short — ETH | 29 | 41% | +59.2 | +2.040 | -3.8 | 3T -2.9 | 2T +45.7 | — | 2T -0.0 | 3T +2.6 | 3T -2.6 | 3T +0.5 | 3T +9.8 | 1T -1.2 | 2T +1.8 | 2T +1.2 | 2T +4.3 | 3T +0.1 |
| 55/20 long+short — SOL | 30 | 33% | +70.5 | +2.350 | -7.4 | — | 2T -2.0 | 1T +42.3 | 1T +17.6 | 3T +2.7 | 2T -1.1 | 3T +0.4 | 3T +17.7 | 2T -1.1 | 2T -0.0 | 5T -4.4 | 3T -0.7 | 3T -1.0 |
| **55/20 long+short — pooled** | 94 | 37% | +170.4 | +1.813 | -11.9 | 7T -5.8 | 6T +82.5 | 2T +42.5 | 7T +16.6 | 8T +8.0 | 7T -5.7 | 11T +1.6 | 9T +27.2 | 4T -0.9 | 6T +5.4 | 9T -3.4 | 8T +3.3 | 10T -0.7 |
| 55/20 long-only — BTC | 21 | 29% | +39.5 | +1.879 | -5.3 | 3T -3.6 | 2T +38.8 | — | 3T -1.7 | 1T -1.1 | — | 4T +1.7 | 1T +1.8 | 1T +1.4 | 1T +4.6 | 1T +0.7 | 2T -1.9 | 2T -1.4 |
| 55/20 long-only — ETH | 17 | 47% | +57.3 | +3.372 | -2.7 | 2T -1.9 | 2T +45.7 | — | 2T -0.0 | 1T -1.1 | 1T -1.0 | 2T +1.4 | 2T +10.4 | 1T -1.2 | 1T +1.5 | 1T +0.3 | 1T +4.3 | 1T -1.0 |
| 55/20 long-only — SOL | 15 | 40% | +73.5 | +4.898 | -5.7 | — | — | 1T +42.3 | 1T +17.6 | 1T -1.0 | — | 1T +1.7 | 2T +18.6 | 2T -1.1 | 2T -0.0 | 2T -1.7 | 2T -1.9 | 1T -1.0 |
| **55/20 long-only — pooled** | 53 | 38% | +170.3 | +3.212 | -6.4 | 5T -5.5 | 4T +84.6 | 1T +42.3 | 6T +15.8 | 3T -3.1 | 1T -1.0 | 7T +4.8 | 5T +30.8 | 4T -0.9 | 4T +6.1 | 4T -0.7 | 5T +0.6 | 4T -3.5 |



Data: 2023-09-03 → 2026-06-07 (in-sample). Net of fee 0.0864% RT, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2023-H2 | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p95 hold24h — BTC | 217 | 50% | +1.5 | +0.007 | -9.7 | 42T -3.3 | 39T -1.8 | 43T -2.1 | 40T +2.3 | 25T +3.0 | 28T +3.3 |
| p95 hold24h — ETH | 214 | 46% | -17.6 | -0.082 | -24.1 | 37T -2.9 | 28T +2.0 | 37T -4.8 | 54T -12.5 | 27T +0.4 | 31T +0.2 |
| p95 hold24h — SOL | 227 | 48% | -7.9 | -0.035 | -16.9 | 47T -8.5 | 27T +2.1 | 50T -1.0 | 43T -5.6 | 28T +1.1 | 32T +4.0 |
| **p95 hold24h — pooled** | 658 | 48% | -24.0 | -0.036 | -45.1 | 126T -14.7 | 94T +2.4 | 130T -7.9 | 137T -15.9 | 80T +4.5 | 91T +7.6 |
| p95 hold72h — BTC | 138 | 49% | +8.1 | +0.059 | -10.7 | 23T -5.3 | 25T -1.6 | 32T +1.1 | 22T +2.4 | 18T +5.0 | 18T +6.5 |
| p95 hold72h — ETH | 141 | 40% | -15.2 | -0.108 | -24.8 | 24T -1.4 | 17T +0.7 | 27T -3.4 | 34T -11.6 | 20T -1.7 | 19T +2.3 |
| p95 hold72h — SOL | 143 | 44% | -15.2 | -0.106 | -20.4 | 28T -7.6 | 19T -1.2 | 29T -1.1 | 25T -3.7 | 20T -0.0 | 22T -1.6 |
| **p95 hold72h — pooled** | 422 | 44% | -22.3 | -0.053 | -45.5 | 75T -14.4 | 61T -2.1 | 88T -3.3 | 81T -12.9 | 58T +3.2 | 59T +7.3 |
| p99 hold24h — BTC | 68 | 53% | -0.4 | -0.006 | -9.3 | 15T -5.8 | 11T -1.9 | 11T +0.4 | 15T +4.0 | 7T +3.6 | 9T -0.8 |
| p99 hold24h — ETH | 77 | 43% | -13.4 | -0.175 | -14.5 | 11T -1.8 | 12T -0.9 | 14T -2.3 | 25T -5.4 | 8T -2.5 | 7T -0.6 |
| p99 hold24h — SOL | 82 | 43% | -11.3 | -0.138 | -12.3 | 18T -2.9 | 9T -0.6 | 20T -1.0 | 20T -6.5 | 6T -0.8 | 9T +0.4 |
| **p99 hold24h — pooled** | 227 | 46% | -25.2 | -0.111 | -27.3 | 44T -10.4 | 32T -3.3 | 45T -2.9 | 60T -7.9 | 21T +0.3 | 25T -1.0 |
| p99 hold72h — BTC | 52 | 46% | -3.2 | -0.062 | -7.1 | 12T -5.4 | 8T -0.7 | 8T +1.8 | 10T +0.3 | 6T +1.8 | 8T -1.0 |
| p99 hold72h — ETH | 57 | 35% | -18.1 | -0.318 | -20.8 | 7T -1.5 | 7T +0.1 | 9T -2.8 | 22T -12.7 | 7T -0.2 | 5T -1.0 |
| p99 hold72h — SOL | 61 | 38% | -13.5 | -0.221 | -16.3 | 12T -4.2 | 7T +0.5 | 15T -2.5 | 15T -8.5 | 5T +0.4 | 7T +0.8 |
| **p99 hold72h — pooled** | 170 | 39% | -34.8 | -0.205 | -39.9 | 31T -11.1 | 22T -0.1 | 32T -3.5 | 47T -20.9 | 18T +2.1 | 20T -1.2 |


## Holdout (chosen config only: 20/10 long-only)


Data: 2026-06-07 → today (HOLDOUT). Net of fee 0.0864% RT, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2026-H2 |
|---|---|---|---|---|---|---|
| 20/10 long-only — BTC | 2 | 50% | +1.2 | +0.623 | -1.1 | 2T +1.2 |
| 20/10 long-only — ETH | 3 | 33% | -0.4 | -0.144 | -1.1 | 3T -0.4 |
| 20/10 long-only — SOL | 3 | 67% | +2.3 | +0.751 | -0.3 | 3T +2.3 |
| **20/10 long-only — pooled** | 8 | 50% | +3.1 | +0.383 | -2.2 | 8T +3.1 |


## Verdict

- **Funding extremes: NO EDGE.** All 4 configs are negative net in-sample (−0.04 to −0.21R/trade, 170–658 trades). Fading extreme funding on BTC/ETH/SOL does not pay, even counting the funding collected.
- **Daily trend following: INCONCLUSIVE, leaning positive.** It is clearly positive in-sample (20/10 long-only: 100T, +2.0R/trade; 20/10 long+short: 183T, +1.06R/trade), and the result survives the delay probe. But 2020-H2 alone is over half of the R, which fails the concentration rule. Since 2022, 20/10 long-only is 81T, +0.34R/trade, and the last 2 half-years before the holdout are negative (−3.5R, −6.4R). The holdout is positive (8T, +3.1R) but far too small to confirm anything. Trend following pays through rare large trends, so the R comes in bursts with long flat or losing stretches. That is expected for this strategy type, not an artifact, but it is unproven at the size of edge that recent years show.
