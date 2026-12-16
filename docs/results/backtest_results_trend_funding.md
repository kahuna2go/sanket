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

---

# Multi-market daily trend (2026-12-07)

The same 4 Donchian configs and the same selection rule, run on 7 HL markets: BTC, ETH and SOL (Binance daily) plus the HIP-3 perps xyz:SP500, xyz:CL, xyz:SILVER and xyz:GOLD, using the ETFs SPY, USO, SLV and GLD as daily price proxies from 2015. Fees are taker rates measured from live fills (0.0173% RT for SP500/CL/SILVER, 0.1728% for GOLD, 0.0864% for crypto). HIP-3 funding is HL hourly since listing (Dec 2025 – Mar 2026) and the market's mean rate before that: SP500 −0.3% p.a., CL −15.5%, SILVER +9.7%, GOLD +8.3%. Configs tried for daily trend overall: 8 (4 on crypto, the same 4 on all markets).

Command: `python -m backtest.run_backtest_trend --assets all [--delay 1 | --holdout "55/20 long-only"]`

## Validation

| Step | Verdict |
|---|---|
| 1 Lookahead | PASS. Delay probe +1 day: chosen config +1.57 → +1.49R/trade (pooled 166 → 161T). |
| 2 Stuck states | PASS. No wait states, and 17 of 23 half-years have trades and are positive. |
| 3 Costs | PASS. Per-market measured taker fee, 0.02%/side stop slippage, and funding while held. |
| 4 Data parity | CAVEAT. ETFs and Binance spot stand in for HL perps. ETF closes are at 16:00 ET, crypto closes at 00:00 UTC. HIP-3 funding before listing is assumed. USO holds front-month futures and includes roll yield, and how closely xyz:CL tracks that is unverified. |
| 5 Statistics | PASS on the GO bar: N=166, +1.57R/trade, the largest half-year (2020-H2) is 34% of R, and the last 4 full half-years are all positive. The 5 best trades are 67% of R; without them it is +0.53R/trade. |
| 6 Live parity | N/A (never live). |

## In-sample (all markets)


Data: 2015-01-02 → 2026-06-07 (in-sample). Net of per-market taker fee, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2015-H1 | 2015-H2 | 2016-H1 | 2016-H2 | 2017-H1 | 2017-H2 | 2018-H1 | 2018-H2 | 2019-H1 | 2019-H2 | 2020-H1 | 2020-H2 | 2021-H1 | 2021-H2 | 2022-H1 | 2022-H2 | 2023-H1 | 2023-H2 | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20/10 long+short — BTC | 64 | 41% | +84.3 | +1.316 | -6.7 | — | — | — | — | — | — | — | — | — | — | 4T +4.1 | 3T +67.7 | 2T -0.8 | 6T +1.5 | 5T +3.5 | 6T -5.4 | 7T +6.4 | 4T -0.5 | 5T +4.6 | 5T +3.1 | 4T +0.1 | 8T -4.5 | 5T +4.5 |
| 20/10 long+short — ETH | 61 | 39% | +53.4 | +0.876 | -9.8 | — | — | — | — | — | — | — | — | — | — | 4T +5.8 | 2T +38.0 | 2T +5.3 | 6T +1.2 | 3T +3.3 | 8T -6.6 | 5T +1.6 | 6T -1.0 | 5T +1.2 | 4T +1.6 | 6T -1.0 | 6T +1.0 | 4T +3.1 |
| 20/10 long+short — SOL | 58 | 40% | +55.6 | +0.959 | -8.0 | — | — | — | — | — | — | — | — | — | — | — | 2T +0.1 | 4T +27.4 | 4T +15.0 | 4T +4.2 | 5T -2.7 | 7T -1.7 | 4T +20.7 | 6T -2.0 | 5T -1.3 | 6T -2.1 | 6T -1.2 | 5T -0.8 |
| 20/10 long+short — SPY | 99 | 33% | -2.6 | -0.026 | -10.4 | 6T -5.1 | 4T -0.9 | 4T +0.2 | 4T +0.5 | 4T -0.8 | 3T +6.0 | 5T -4.4 | 4T -2.3 | 6T -1.0 | 4T +0.8 | 3T +5.6 | 4T -1.0 | 4T -1.6 | 5T -1.2 | 4T -0.5 | 4T +2.6 | 6T -1.1 | 4T +0.6 | 4T +4.8 | 5T -3.1 | 5T +0.0 | 5T -2.5 | 2T +1.8 |
| 20/10 long+short — USO | 99 | 31% | +15.3 | +0.155 | -14.5 | 4T -2.5 | 5T +4.6 | 4T -2.0 | 5T -0.3 | 6T -4.5 | 4T +4.3 | 5T -2.8 | 4T +2.3 | 2T +4.5 | 7T -6.9 | 4T +10.6 | 3T +3.9 | 3T +0.0 | 6T +3.1 | 2T -0.8 | 7T -5.8 | 6T -5.7 | 3T +3.1 | 5T -0.1 | 4T -0.6 | 4T -1.0 | 4T -3.5 | 2T +15.4 |
| 20/10 long+short — SLV | 108 | 29% | -5.3 | -0.049 | -22.6 | 5T -1.2 | 5T -1.6 | 5T +2.5 | 6T -4.0 | 6T +0.2 | 5T -2.0 | 5T +1.3 | 2T -0.0 | 5T -3.6 | 4T +1.9 | 5T +10.2 | 4T -3.2 | 5T -3.9 | 7T -3.5 | 4T +1.2 | 5T -2.4 | 4T +0.5 | 6T -5.2 | 4T +0.2 | 5T -3.4 | 4T -1.5 | 2T +15.1 | 5T -2.6 |
| 20/10 long+short — GLD | 103 | 30% | -4.1 | -0.040 | -19.5 | 5T -3.6 | 5T +0.8 | 6T -1.2 | 4T -0.8 | 6T -3.3 | 5T +0.1 | 2T +5.3 | 4T -1.3 | 3T +7.3 | 4T -1.9 | 2T +2.7 | 3T -2.9 | 6T -1.8 | 6T -5.9 | 4T -2.0 | 4T +2.7 | 3T +1.7 | 6T -5.1 | 5T +1.0 | 6T -3.6 | 6T -1.2 | 4T +10.3 | 4T -1.2 |
| **20/10 long+short — pooled** | 592 | 34% | +196.7 | +0.332 | -27.4 | 20T -12.4 | 19T +2.9 | 19T -0.6 | 19T -4.7 | 22T -8.4 | 17T +8.4 | 17T -0.6 | 14T -1.4 | 16T +7.1 | 19T -6.0 | 22T +39.0 | 21T +102.6 | 26T +24.7 | 40T +10.2 | 26T +8.8 | 39T -17.6 | 38T +1.6 | 33T +12.6 | 34T +9.7 | 34T -7.3 | 35T -6.7 | 35T +14.7 | 27T +20.1 |
| 20/10 long-only — BTC | 36 | 42% | +83.0 | +2.307 | -6.2 | — | — | — | — | — | — | — | — | — | — | 3T +2.0 | 2T +68.2 | 1T -1.2 | 3T +2.3 | 2T -1.0 | 4T -4.1 | 4T +9.4 | 2T +1.7 | 2T +5.7 | 4T +4.0 | 1T +1.2 | 4T -3.1 | 4T -2.0 |
| 20/10 long-only — ETH | 34 | 47% | +53.5 | +1.573 | -4.5 | — | — | — | — | — | — | — | — | — | — | 3T +5.7 | 2T +38.0 | 1T +5.1 | 2T +2.3 | 1T -0.5 | 4T -1.7 | 3T +3.5 | 3T +1.7 | 3T +1.2 | 3T -0.2 | 2T -0.1 | 4T +0.8 | 3T -2.4 |
| 20/10 long-only — SOL | 30 | 40% | +63.2 | +2.107 | -4.4 | — | — | — | — | — | — | — | — | — | — | — | — | 2T +33.5 | 2T +16.3 | 1T -0.3 | 3T -3.0 | 4T -0.4 | 3T +21.4 | 4T -1.5 | 3T +0.4 | 2T -0.3 | 3T -1.1 | 3T -1.9 |
| 20/10 long-only — SPY | 57 | 44% | +19.5 | +0.341 | -3.0 | 3T -2.0 | 1T +0.3 | 2T +1.2 | 3T +1.5 | 4T -0.8 | 2T +7.0 | 2T -1.5 | 1T -0.2 | 4T +1.0 | 2T +3.2 | 2T +0.2 | 2T +0.8 | 4T -1.6 | 3T +0.8 | 1T -0.5 | 2T +1.0 | 5T +0.0 | 1T +2.4 | 3T +5.4 | 3T -0.9 | 2T +0.9 | 4T -1.5 | 1T +2.7 |
| 20/10 long-only — USO | 50 | 44% | +28.9 | +0.578 | -5.3 | 2T -0.4 | 2T -1.9 | 2T +0.5 | 3T +0.2 | 2T -1.8 | 4T +4.3 | 3T -0.5 | 2T -1.3 | 1T +3.0 | 5T -4.6 | 1T +1.5 | 1T +6.0 | 2T +1.1 | 2T +7.4 | 1T +0.2 | 3T -2.9 | 3T -2.4 | 1T +4.5 | 3T +1.5 | 2T +0.5 | 2T -0.3 | 1T -1.0 | 2T +15.4 |
| 20/10 long-only — SLV | 57 | 26% | +2.4 | +0.043 | -12.8 | 2T -2.3 | 2T -1.6 | 4T +3.2 | 2T -2.1 | 3T -1.5 | 3T -1.8 | 2T -2.1 | 1T +0.9 | 3T -3.4 | 3T +1.6 | 3T +10.4 | 2T -1.3 | 3T -3.4 | 3T -2.3 | 2T -1.5 | 3T -0.4 | 1T +1.3 | 3T -3.1 | 3T +1.2 | 2T -1.8 | 3T -0.3 | 2T +15.1 | 2T -2.5 |
| 20/10 long-only — GLD | 55 | 33% | +8.1 | +0.147 | -10.5 | 2T -2.7 | 3T -2.8 | 4T +2.0 | 1T -1.2 | 3T -1.8 | 3T +1.0 | 1T -1.2 | 2T +0.7 | 2T +7.9 | 1T +0.3 | 2T +2.7 | 1T -1.8 | 2T -0.1 | 4T -4.1 | 3T -2.7 | 2T +1.3 | 1T +0.9 | 4T -4.0 | 2T +4.1 | 4T -1.6 | 4T +1.0 | 3T +11.5 | 1T -1.3 |
| **20/10 long-only — pooled** | 319 | 39% | +258.6 | +0.811 | -18.6 | 9T -7.3 | 8T -6.0 | 12T +6.9 | 9T -1.6 | 12T -6.0 | 12T +10.6 | 8T -5.3 | 6T +0.1 | 10T +8.5 | 11T +0.5 | 14T +22.5 | 10T +110.0 | 15T +33.5 | 19T +22.7 | 11T -6.3 | 21T -9.9 | 21T +12.4 | 17T +24.7 | 20T +17.7 | 21T +0.3 | 16T +2.0 | 21T +20.7 | 16T +7.9 |
| 55/20 long+short — BTC | 35 | 37% | +40.8 | +1.165 | -5.7 | — | — | — | — | — | — | — | — | — | — | 4T -2.9 | 2T +38.8 | 1T +0.1 | 4T -0.9 | 2T +2.8 | 2T -2.0 | 5T +0.7 | 3T -0.3 | 1T +1.4 | 2T +3.6 | 2T -0.3 | 3T -0.4 | 4T +0.1 |
| 55/20 long+short — ETH | 29 | 41% | +59.2 | +2.040 | -3.8 | — | — | — | — | — | — | — | — | — | — | 3T -2.9 | 2T +45.7 | — | 2T -0.0 | 3T +2.6 | 3T -2.6 | 3T +0.5 | 3T +9.8 | 1T -1.2 | 2T +1.8 | 2T +1.2 | 2T +4.3 | 3T +0.1 |
| 55/20 long+short — SOL | 30 | 33% | +70.5 | +2.350 | -7.4 | — | — | — | — | — | — | — | — | — | — | — | 2T -2.0 | 1T +42.3 | 1T +17.6 | 3T +2.7 | 2T -1.1 | 3T +0.4 | 3T +17.7 | 2T -1.1 | 2T -0.0 | 5T -4.4 | 3T -0.7 | 3T -1.0 |
| 55/20 long+short — SPY | 55 | 33% | -3.3 | -0.060 | -10.7 | 2T -2.0 | 2T -0.9 | 3T -2.0 | 3T +2.5 | 1T +0.5 | 1T +4.3 | 2T -2.0 | 4T -2.9 | 4T -3.2 | 1T +1.5 | 3T +1.3 | 1T +1.0 | 3T +0.9 | 2T -1.0 | 2T -0.1 | 3T -3.0 | 4T -1.4 | 2T +4.2 | 2T -0.2 | 2T -0.3 | 4T +1.4 | 2T -2.0 | 2T +0.3 |
| 55/20 long+short — USO | 49 | 31% | +30.9 | +0.632 | -11.5 | 1T -0.6 | 2T +3.6 | 1T +0.3 | 3T -2.6 | 3T -3.3 | 2T +3.6 | 2T -0.7 | 2T +1.4 | 2T +1.1 | 2T -1.7 | 1T +14.6 | 5T +1.6 | 2T -0.6 | 3T -0.3 | 1T +9.8 | 3T -3.2 | 2T -3.2 | 2T +1.5 | 2T -0.1 | 1T -1.2 | 5T -4.7 | 1T -0.7 | 1T +16.3 |
| 55/20 long+short — SLV | 50 | 22% | +14.1 | +0.283 | -16.9 | 1T -1.1 | 4T -3.7 | 2T +3.2 | 2T -0.9 | 2T -1.6 | 3T -3.0 | 1T -1.1 | 2T +2.9 | 2T -1.1 | 2T +1.1 | 3T +8.2 | 1T -1.1 | 3T -3.1 | 4T -3.0 | 2T +1.6 | 3T -1.6 | 3T -3.4 | 2T -2.1 | 1T +2.2 | 4T -4.6 | 2T +27.3 | — | 1T -1.0 |
| 55/20 long+short — GLD | 46 | 30% | +20.3 | +0.441 | -15.8 | — | 3T +0.8 | 2T +2.3 | 2T +1.3 | 3T -3.7 | 3T -3.4 | 2T +3.3 | 1T +0.8 | 2T +5.6 | 1T -0.7 | 3T -1.8 | 1T -1.0 | 2T -0.5 | 2T -2.3 | 2T -0.5 | 4T -1.2 | 2T -1.9 | 5T -5.8 | 1T +3.5 | 2T -0.6 | 1T +6.9 | 1T +18.4 | 1T +0.9 |
| **55/20 long+short — pooled** | 294 | 32% | +232.5 | +0.791 | -31.7 | 4T -3.7 | 11T -0.2 | 8T +3.9 | 10T +0.4 | 9T -8.1 | 9T +1.5 | 7T -0.5 | 9T +2.1 | 10T +2.4 | 6T +0.3 | 17T +16.6 | 14T +83.0 | 12T +39.1 | 18T +10.0 | 15T +18.8 | 20T -14.8 | 22T -8.3 | 20T +24.9 | 10T +4.5 | 15T -1.4 | 21T +27.4 | 12T +19.0 | 15T +15.7 |
| 55/20 long-only — BTC | 21 | 29% | +39.5 | +1.879 | -5.3 | — | — | — | — | — | — | — | — | — | — | 3T -3.6 | 2T +38.8 | — | 3T -1.7 | 1T -1.1 | — | 4T +1.7 | 1T +1.8 | 1T +1.4 | 1T +4.6 | 1T +0.7 | 2T -1.9 | 2T -1.4 |
| 55/20 long-only — ETH | 17 | 47% | +57.3 | +3.372 | -2.7 | — | — | — | — | — | — | — | — | — | — | 2T -1.9 | 2T +45.7 | — | 2T -0.0 | 1T -1.1 | 1T -1.0 | 2T +1.4 | 2T +10.4 | 1T -1.2 | 1T +1.5 | 1T +0.3 | 1T +4.3 | 1T -1.0 |
| 55/20 long-only — SOL | 15 | 40% | +73.5 | +4.898 | -5.7 | — | — | — | — | — | — | — | — | — | — | — | — | 1T +42.3 | 1T +17.6 | 1T -1.0 | — | 1T +1.7 | 2T +18.6 | 2T -1.1 | 2T -0.0 | 2T -1.7 | 2T -1.9 | 1T -1.0 |
| 55/20 long-only — SPY | 36 | 44% | +10.6 | +0.296 | -6.1 | 1T -1.0 | 1T -1.0 | 1T -0.7 | 2T +3.6 | 1T +0.5 | 1T +4.3 | 1T -1.0 | 1T -0.2 | 3T -2.2 | 1T +1.5 | 1T +2.5 | 1T +1.0 | 3T +0.9 | 2T -1.0 | — | 2T -2.0 | 4T -1.4 | 1T +5.2 | 2T -0.2 | 1T +0.7 | 3T +1.8 | 2T -2.0 | 1T +1.5 |
| 55/20 long-only — USO | 25 | 44% | +32.6 | +1.306 | -3.4 | 1T -0.6 | — | 1T +0.3 | 1T -0.9 | — | 2T +3.6 | 2T -0.7 | 1T -1.0 | 1T +2.3 | 2T -1.7 | — | 3T +3.7 | 2T -0.6 | 1T +1.8 | 1T +9.8 | — | 1T -1.1 | 1T +2.5 | 1T +1.0 | — | 3T -2.1 | — | 1T +16.3 |
| 55/20 long-only — SLV | 26 | 27% | +24.7 | +0.951 | -11.0 | 1T -1.1 | 1T -0.7 | 2T +3.2 | — | 1T -0.7 | 1T -1.3 | 1T -1.1 | 1T -0.4 | 1T -1.2 | 1T +1.8 | 2T +8.1 | 1T -1.1 | 2T -2.1 | 1T -1.1 | 1T -1.4 | 2T -0.7 | 1T -1.0 | 1T -1.2 | 1T +2.2 | 2T -2.8 | 2T +27.3 | — | — |
| 55/20 long-only — GLD | 26 | 35% | +21.9 | +0.841 | -8.0 | — | 1T -1.2 | 2T +2.3 | — | 3T -3.7 | 1T -1.4 | 1T -2.1 | 1T +0.8 | 1T +6.4 | — | 3T -1.8 | — | 1T -0.2 | 1T -1.2 | 1T -0.4 | 1T +1.1 | 1T -1.2 | 3T -3.8 | 1T +3.5 | 2T -0.6 | 1T +6.9 | 1T +18.4 | — |
| **55/20 long-only — pooled** | 166 | 38% | +260.1 | +1.567 | -9.8 | 3T -2.7 | 3T -2.9 | 6T +5.1 | 3T +2.7 | 5T -3.9 | 5T +5.2 | 5T -4.9 | 4T -0.8 | 6T +5.4 | 4T +1.6 | 11T +3.4 | 9T +88.2 | 9T +40.2 | 11T +14.3 | 6T +4.9 | 6T -2.6 | 14T +0.1 | 11T +33.5 | 9T +5.5 | 9T +3.4 | 13T +33.2 | 8T +16.9 | 6T +14.3 |


## Holdout (chosen by rule before viewing: 55/20 long-only)


Data: 2026-06-07 → today (HOLDOUT). Net of per-market taker fee, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2026-H2 |
|---|---|---|---|---|---|---|
| 55/20 long-only — BTC | 2 | 50% | +0.9 | +0.474 | -1.1 | 2T +0.9 |
| 55/20 long-only — ETH | 1 | 0% | -0.3 | -0.334 | -0.3 | 1T -0.3 |
| 55/20 long-only — SOL | 1 | 100% | +1.9 | +1.851 | -0.0 | 1T +1.9 |
| 55/20 long-only — SPY | 1 | 0% | -0.9 | -0.907 | -0.9 | 1T -0.9 |
| 55/20 long-only — USO | 1 | 100% | +0.4 | +0.426 | -0.0 | 1T +0.4 |
| 55/20 long-only — SLV | 0 | — | — | — | — | — |
| 55/20 long-only — GLD | 1 | 0% | -1.3 | -1.263 | -1.3 | 1T -1.3 |
| **55/20 long-only — pooled** | 7 | 43% | +0.7 | +0.103 | -1.9 | 7T +0.7 |


Positions still open at the end of the data are not counted.

## Verdict

**EDGE (provisional).** 55/20 long-only across 7 markets passes every GO criterion of the validation skill in-sample. It is positive on each market on its own, including all four non-crypto markets, and the holdout is positive (7T, +0.7R). The holdout is far too small to confirm anything on its own. The edge comes from rare large trends: expect long flat or losing stretches, such as 2015–2019 at about +0.1R/trade before the crypto markets were added. Before any live use: check that the HIP-3 perp prices match the ETF proxies, and put the decision time (ETF close vs perp 24/7) in the live code.

---

# Perp vs ETF proxy check (2026-12-07)

HL candles since listing compared with the ETF proxies. Returns are taken at the ETF close (16:00 ET), using the perp's 1h bar ending then, on 143 common days from May to Dec 2026.

| Perp vs ETF | Daily return corr | Mean abs diff | Perp long total (price + funding) vs ETF |
|---|---|---|---|
| xyz:SP500 vs SPY | 0.998 | 0.04% | −0.11%/month |
| xyz:SILVER vs SLV | 1.000 | 0.04% | −0.71%/month (= the funding longs pay, which the backtest charges) |
| xyz:GOLD vs GLD | 1.000 | 0.04% | −0.63%/month (same) |
| xyz:CL vs USO | 0.998 | 0.13% | −0.60%/month, but the perp **price** trails USO by 1.8%/month and the funding pays longs +1.2%/month |

**Bug found and fixed:** USO's price already includes the roll yield that xyz:CL's negative funding pays out. The backtest credited CL funding to longs on top of that, counting it twice (about +1.8%/month too good on CL longs). USO now carries the measured residual, 0.60%/month charged to longs, instead of CL funding (`FUNDING_OVERRIDE` in run_backtest_trend.py). USO 55/20 long-only drops from +1.31 to +0.63R/trade, and the pooled result from +1.57 to +1.47R/trade (delay probe: +1.38R). The rule still selects the same config.

**Signal parity** (55/20 long-only, compared from the first day all variants are flat):

| Market | Perp 24/7 daily bars | Perp bars on ETF trading days (weekend folded into Monday) |
|---|---|---|
| SP500 | 92% agree, entry a day early | 92% agree, same entries, plus one extra perp trade (10-06 → 10-15) |
| CL | 76% | 80%: same entry 09-08, but the perp exits earlier (10-06 vs 11-09) because of the price drift above |
| SILVER | 88%, 2 extra trades | 100% |
| GOLD | 91%, entry 10 days early | 99%, entry a day later |

→ A live version must build daily bars on the ETF trading calendar, folding weekend perp moves into Monday, and decide at about the ETF close. Plain 24/7 perp candles change the channel length (55 calendar days instead of 55 trading days) and produce extra trades.

## Holdout after the fix


Data: 2026-06-07 → today (HOLDOUT). Net of per-market taker fee, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2026-H2 |
|---|---|---|---|---|---|---|
| 55/20 long-only — BTC | 2 | 50% | +0.9 | +0.474 | -1.1 | 2T +0.9 |
| 55/20 long-only — ETH | 1 | 0% | -0.3 | -0.334 | -0.3 | 1T -0.3 |
| 55/20 long-only — SOL | 1 | 100% | +1.9 | +1.851 | -0.0 | 1T +1.9 |
| 55/20 long-only — SPY | 1 | 0% | -0.9 | -0.907 | -0.9 | 1T -0.9 |
| 55/20 long-only — USO | 1 | 0% | -0.7 | -0.694 | -0.7 | 1T -0.7 |
| 55/20 long-only — SLV | 0 | — | — | — | — | — |
| 55/20 long-only — GLD | 1 | 0% | -1.3 | -1.263 | -1.3 | 1T -1.3 |
| **55/20 long-only — pooled** | 7 | 29% | -0.4 | -0.057 | -3.1 | 7T -0.4 |


## Updated verdict

**INCONCLUSIVE, leaning positive** (was: provisional EDGE). In-sample still passes the GO bar: 166T, +1.47R/trade, largest half-year 2020-H2 at 36% of R, last 4 full half-years positive (+3.4, +32.5, +16.9, +11.6R). The holdout with correct CL costs is −0.4R on 7 trades. That is statistically meaningless, but it fails the "holdout positive" rule, so the edge is not confirmed. Only a longer live or paper period can settle it.

---

# Out-of-sample test on 15 new markets (2026-12-07)

The config was fixed before this run: 55/20 long-only, chosen on the 7 core markets and not changed. The test markets were also fixed before any result: xyz XYZ100 (QQQ), NVDA, TSLA, AAPL, GOOGL, MU, AMD, INTC, MSTR, BRENTOIL (BNO), NATGAS (UNG) and EWY, plus XRP, NEAR and ZEC (Binance). Success criterion, also set in advance: pooled N ≥ 100, ≥ +0.10R/trade net, positive in the majority of markets.

- **Fees:** HL metadata shows `growthMode: enabled` on every new xyz market except MSTR. That flag matches the measured cheap rate (SP500/CL/SILVER 0.0173% RT; GOLD has no growthMode and pays 0.1728%). Sensitivity with every xyz market at GOLD's rate: +0.986 → +0.958R/trade.
- **Proxy check** (143 common closes at 16:00 ET): stocks, QQQ and EWY track their perps at corr ≥ 0.997 with no price drift. Perp longs pay +2 to +13% p.a. funding, which the backtest charges. BNO and UNG drift because of roll yield, so they get the measured residual as a cost on longs (1.02 and 0.46%/month), as USO does.

Command: `python -m backtest.run_backtest_trend --assets new --config "55/20 long-only"` (and `--holdout "55/20 long-only"`)


Data: 2015-01-02 → 2026-06-07 (in-sample). Net of per-market taker fee, 0.02%/side stop slippage, funding.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2015-H1 | 2015-H2 | 2016-H1 | 2016-H2 | 2017-H1 | 2017-H2 | 2018-H1 | 2018-H2 | 2019-H1 | 2019-H2 | 2020-H1 | 2020-H2 | 2021-H1 | 2021-H2 | 2022-H1 | 2022-H2 | 2023-H1 | 2023-H2 | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 55/20 long-only — QQQ | 32 | 41% | +9.6 | +0.299 | -5.0 | 1T -1.1 | 2T -2.5 | 1T -0.7 | 3T +4.2 | — | 3T +0.9 | 2T -2.2 | 2T -2.2 | 1T +0.7 | 2T +2.0 | 1T +3.5 | 1T +0.1 | 2T +0.1 | 1T -0.3 | — | 1T -0.6 | 2T +2.6 | 1T +3.1 | 1T +0.5 | 2T -2.1 | 1T +2.5 | — | 2T +1.1 |
| 55/20 long-only — NVDA | 31 | 45% | +56.3 | +1.817 | -7.3 | — | 2T +3.8 | 1T +6.0 | 1T +19.7 | 1T +2.7 | 3T -2.7 | 3T -3.3 | 1T -1.3 | 1T +0.2 | 1T +2.1 | 1T +7.1 | — | 3T +1.2 | 1T +1.1 | 1T -1.0 | 2T -2.1 | 1T +13.6 | 1T -1.0 | 2T +10.4 | 1T -0.5 | 1T +2.7 | 1T -1.5 | 2T -0.9 |
| 55/20 long-only — TSLA | 25 | 40% | +39.9 | +1.596 | -6.4 | 1T +1.3 | — | 1T -1.1 | 1T +2.2 | 1T +1.6 | 1T -1.0 | 1T -1.1 | 2T -2.1 | — | 2T +16.5 | 1T +15.9 | 1T +4.8 | — | 2T +3.4 | 1T -1.0 | 1T -0.8 | 2T +1.3 | — | — | 3T +2.0 | 1T -1.0 | 2T +0.1 | 1T -1.1 |
| 55/20 long-only — AAPL | 28 | 46% | +29.4 | +1.048 | -2.3 | — | 1T -1.0 | 1T -1.1 | 2T -0.2 | 1T +10.0 | 2T -0.2 | 2T -0.8 | 2T +1.0 | 1T +1.3 | 2T +6.4 | 1T +7.4 | 1T -0.4 | — | 2T +2.1 | 1T -1.0 | 1T +0.2 | 2T +2.3 | 1T -1.1 | 1T +2.8 | 2T -1.9 | — | 1T +4.5 | 1T -0.9 |
| 55/20 long-only — GOOGL | 31 | 39% | +9.7 | +0.312 | -7.9 | — | 2T +1.7 | — | 1T +0.4 | 3T -1.0 | 3T -2.8 | 1T -1.1 | 1T -0.5 | 2T -1.4 | 2T +1.0 | 1T -0.9 | 2T +2.7 | 1T +2.8 | — | — | 1T -1.1 | 2T +0.2 | 2T -1.5 | 2T +0.6 | 1T +1.7 | 1T -1.1 | 2T +8.2 | 1T +1.7 |
| 55/20 long-only — MU | 23 | 43% | +47.4 | +2.062 | -5.0 | — | — | 2T -2.1 | 2T +11.6 | — | 1T +4.8 | 1T -0.0 | — | 1T -1.0 | 3T -1.7 | 1T -1.0 | 2T +5.9 | — | 1T +1.6 | — | 1T -1.1 | 1T -0.7 | 1T +1.6 | 3T -0.7 | — | 1T +1.1 | 1T +22.7 | 1T +6.5 |
| 55/20 long-only — AMD | 27 | 44% | +41.1 | +1.523 | -3.1 | — | 2T -2.1 | 2T +4.5 | 1T +2.5 | 1T -1.1 | 1T -1.0 | 2T +15.2 | — | 2T +1.0 | 1T +4.7 | — | 2T +2.1 | 1T -1.1 | 2T +2.3 | — | — | 3T -1.2 | 1T +6.3 | — | 2T -2.1 | 2T +2.2 | 1T +1.1 | 1T +7.8 |
| 55/20 long-only — INTC | 32 | 25% | -7.5 | -0.236 | -19.5 | 1T -1.2 | 1T +1.0 | 1T -1.5 | 1T +0.9 | 2T -2.2 | 3T +3.7 | 3T -3.2 | 1T -1.4 | 1T -0.2 | 3T -0.9 | 1T -1.1 | 1T -2.4 | 1T +0.1 | 1T -2.9 | — | — | 2T -2.3 | 2T -0.3 | — | 1T -1.1 | 1T -1.0 | 3T +2.9 | 2T +5.6 |
| 55/20 long-only — MSTR | 25 | 16% | +57.0 | +2.280 | -9.6 | 1T -1.1 | 1T -1.4 | 1T -0.7 | 1T -0.5 | — | 1T -1.1 | — | 2T -1.1 | 2T -1.5 | 2T -2.3 | — | 1T +63.8 | — | 2T -2.0 | — | 1T -1.0 | 2T -2.1 | 2T +1.7 | 2T +1.8 | 2T +5.4 | 1T -0.2 | — | 1T -0.8 |
| 55/20 long-only — BNO | 23 | 43% | +20.0 | +0.868 | -4.1 | 1T -0.8 | — | 3T -2.1 | 1T -1.2 | — | 1T +5.4 | 1T +0.4 | 1T -1.4 | 1T +1.4 | 2T -1.4 | 1T -0.3 | 1T +5.1 | 1T -0.8 | 1T +0.4 | 1T +6.2 | — | — | 1T +1.1 | 1T +0.1 | — | 3T -3.6 | — | 2T +11.2 |
| 55/20 long-only — UNG | 18 | 28% | +7.9 | +0.438 | -4.1 | — | — | 1T +0.8 | 2T -2.1 | — | — | 2T -2.0 | 1T +6.9 | — | 1T -1.2 | — | 1T -0.5 | 2T +7.2 | — | 2T +2.1 | 1T -1.0 | — | 1T -1.0 | 1T -1.1 | 2T +0.9 | — | 1T -1.1 | — |
| 55/20 long-only — EWY | 26 | 31% | +16.4 | +0.633 | -9.2 | 1T +0.1 | 1T -0.5 | 1T -1.3 | 1T -0.2 | 3T +1.6 | 2T -1.6 | 1T -1.9 | 1T -1.1 | 1T -1.2 | 2T -1.4 | 2T +11.4 | — | — | — | — | 1T -1.5 | 2T -1.5 | 2T -2.3 | 1T -1.0 | 1T -1.1 | 1T +15.4 | — | 2T +4.6 |
| 55/20 long-only — XRP | 18 | 28% | +3.0 | +0.168 | -12.5 | — | — | — | — | — | — | — | — | — | — | 1T -1.0 | 2T -0.1 | 1T +0.3 | 2T -2.3 | — | 1T -1.0 | 3T -3.1 | 2T -0.9 | 2T -2.2 | 3T +12.7 | — | 1T +0.6 | — |
| 55/20 long-only — NEAR | 14 | 36% | +25.7 | +1.834 | -5.4 | — | — | — | — | — | — | — | — | — | — | — | — | 1T +7.4 | 1T +10.3 | 2T -1.0 | 1T -1.0 | 1T -0.6 | 1T +14.6 | 2T -1.7 | 2T -1.6 | 1T -1.0 | 1T -1.0 | 1T +1.3 |
| 55/20 long-only — ZEC | 29 | 7% | +20.9 | +0.721 | -26.7 | — | — | — | — | — | — | — | — | — | — | 3T -3.4 | 2T -2.9 | 6T -6.8 | 3T -3.2 | 1T -0.6 | 1T -1.0 | 1T -1.0 | 3T -3.1 | 1T -1.0 | 4T -3.3 | 1T -0.3 | 1T +47.8 | 2T -0.2 |
| **55/20 long-only — pooled** | 382 | 34% | +376.7 | +0.986 | -19.4 | 6T -2.6 | 12T -1.0 | 15T +0.8 | 17T +37.4 | 12T +11.7 | 21T +4.3 | 19T -0.1 | 14T -3.1 | 13T -0.9 | 23T +23.7 | 14T +37.6 | 17T +78.1 | 19T +10.4 | 19T +10.6 | 9T +3.8 | 13T -12.2 | 24T +7.7 | 21T +17.3 | 19T +8.5 | 26T +9.0 | 15T +15.5 | 15T +84.3 | 19T +35.9 |


Holdout period, same markets:

| Config | N | Win% | TotalR | AvgR | MaxDD | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|
| **55/20 long-only — pooled** | 18 | 22% | -2.3 | -0.126 | -10.1 | 1T -1.0 | 17T -1.2 |

| Universe | Period | N | AvgR net | 5 best trades' share | AvgR without 10 best |
|---|---|---|---|---|---|
| 15 new markets | 2015 → 2026-06-07 | 382 | +0.99 | 46% | +0.34 |
| all 22 markets | 2015 → 2026-06-07 | 548 | +1.13 | 38% | +0.51 |
| all 22 markets | holdout 2026-06-07 → 12-07 | 25 | −0.11 (−2.7R) | | |

## Verdict

**Cross-market out-of-sample: PASS.** On markets it was never fitted to, the fixed config makes 382 trades at +0.99R/trade net, with 14 of 15 markets positive (INTC −0.24R is the exception). No half-year is more than 22% of R, and it stays positive without the 10 best trades. This is the strongest evidence so far that the daily-trend edge is real rather than fitted.

**Time holdout (last 6 months): negative**, −2.7R on 25 trades over all 22 markets. That is too few trades to mean much, and the strategy has had several flat or losing half-years before (e.g. 2022-H2, 2023-H1). But it means the edge has not shown up in the most recent data. Overall verdict: **EDGE across markets, not yet confirmed in time.** Across 22 markets, recent years give about 60 trades per year.

---

# Short side out-of-sample on the 15 new markets (2026-12-16)

The 15 new markets had only been run with the chosen config (55/20 long-only). The predefined "55/20 long+short" was run on them as a check of the short leg: the 4 configs were fixed up front, so this adds no new config. In-sample period only (2015 → 2026-06-07).

Command: `python -m backtest.run_backtest_trend --assets new --config "55/20 long+short"` (and `"55/20 long-only"` for comparison)

| Config | N | Win% | TotalR | AvgR | MaxDD |
|---|---|---|---|---|---|
| 55/20 long+short — pooled | 687 | 31% | +311.6 | +0.454 | -32.7 |
| 55/20 long-only — pooled | 382 | 34% | +376.7 | +0.986 | -19.4 |
| short leg ≈ difference | ~305 | | ≈ −65 | ≈ −0.21 | |

The difference is an approximation: in long+short a short can occupy a market that long-only would leave flat, so the legs are not fully independent.

Per market, adding shorts lowers TotalR on 12 of 15 (QQQ −11.7, AAPL −11.9, GOOGL −10.8, AMD −9.5, TSLA −9.4, UNG −8.1, BNO −7.5, ZEC −6.1, MU −5.1, NVDA −5.0, MSTR −1.6, XRP −0.6) and raises it on 3 (EWY +16.0, NEAR +4.7, INTC +1.5). By half-year, the short leg is positive in 2015-H1/H2 (+19R) and 2022-H1/H2 (≈ 51T, +9R, the broad bear market), and negative in 17 of the other 19 half-years.

**Verdict: the short side has NO EDGE, confirmed out-of-sample.** It loses on the first 7 markets (≈ −28R) and on the 15 new ones (≈ −65R), and roughly doubles to triples MaxDD. Even in the 2022 bear market it made only ≈ +0.18R/trade. Keep long-only.
