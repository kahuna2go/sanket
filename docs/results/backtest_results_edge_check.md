# Edge check — ZZ / MS / Fib / ORB, net of fees

Run: 2026-12-07 15:18 UTC. R per trade, ZZ/MS fee = 0.0864% round trip × entry / stop distance. Half-year cells: trades and total R.

### MS — SOL

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| No filters — old (lookahead, no fees) | 360 | 30% | +52.8 | +0.147 | -33.3 | 11T -2.6 | 79T +29.9 | 100T +11.1 | 95T +30.5 | 75T -16.0 |
| No filters — **fixed, net** | 350 | 30% | -6.9 | -0.020 | -44.5 | 11T +5.2 | 83T -2.9 | 100T +6.0 | 90T +13.1 | 66T -28.3 |
| + RVOL ≥ 1.2 — old (lookahead, no fees) | 269 | 35% | +70.2 | +0.261 | -16.5 | 6T +2.5 | 63T +24.5 | 79T +13.0 | 67T +28.0 | 54T +2.2 |
| + RVOL ≥ 1.2 — **fixed, net** | 258 | 34% | +15.3 | +0.059 | -26.5 | 8T +8.7 | 63T -3.8 | 78T +16.2 | 61T +11.7 | 48T -17.5 |
| + RVOL ≥ 1.2 + Session — old (lookahead, no fees) | 120 | 34% | +42.8 | +0.357 | -9.5 | 1T +2.9 | 24T +25.3 | 40T +5.8 | 30T +5.2 | 25T +3.6 |
| + RVOL ≥ 1.2 + Session — **fixed, net** | 110 | 33% | +12.0 | +0.109 | -15.7 | 1T +2.9 | 29T +13.4 | 31T +0.3 | 25T +1.2 | 24T -5.9 |

### MS — ETH

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| No filters — old (lookahead, no fees) | 330 | 26% | -27.1 | -0.082 | -47.4 | 11T +1.0 | 78T -14.7 | 96T -18.5 | 72T +18.4 | 73T -13.4 |
| No filters — **fixed, net** | 310 | 26% | -63.0 | -0.203 | -66.7 | 12T -3.9 | 79T -10.6 | 85T -29.2 | 66T +7.1 | 68T -26.5 |
| + RVOL ≥ 1.2 — old (lookahead, no fees) | 268 | 25% | -33.7 | -0.126 | -54.7 | 10T +0.5 | 72T -22.9 | 77T -21.4 | 61T +9.3 | 48T +0.8 |
| + RVOL ≥ 1.2 — **fixed, net** | 255 | 27% | -56.4 | -0.221 | -60.5 | 12T -4.6 | 63T -20.0 | 72T -21.7 | 57T +10.7 | 51T -20.8 |
| + RVOL ≥ 1.2 + Session — old (lookahead, no fees) | 110 | 23% | -22.2 | -0.202 | -37.2 | 2T -2.0 | 30T -10.8 | 36T -17.2 | 20T +7.5 | 22T +0.2 |
| + RVOL ≥ 1.2 + Session — **fixed, net** | 110 | 24% | -31.8 | -0.289 | -40.6 | 4T -4.5 | 29T -8.6 | 30T -17.3 | 23T +6.3 | 24T -7.7 |

### MS — BTC

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| No filters — old (lookahead, no fees) | 362 | 28% | +24.4 | +0.067 | -22.6 | 11T -7.8 | 73T +7.1 | 95T +22.3 | 103T +20.9 | 80T -18.2 |
| No filters — **fixed, net** | 325 | 29% | -80.7 | -0.248 | -84.6 | 8T -3.5 | 71T -15.7 | 87T -9.8 | 91T -14.1 | 68T -37.6 |
| + RVOL ≥ 1.2 — old (lookahead, no fees) | 270 | 30% | +44.5 | +0.165 | -19.1 | 8T -4.2 | 52T +9.5 | 68T +25.9 | 82T +29.3 | 60T -16.0 |
| + RVOL ≥ 1.2 — **fixed, net** | 253 | 28% | -52.1 | -0.206 | -62.9 | 7T -4.5 | 57T -5.1 | 64T -4.9 | 71T -10.0 | 54T -27.7 |
| + RVOL ≥ 1.2 + Session — old (lookahead, no fees) | 119 | 34% | +43.4 | +0.365 | -15.2 | 2T +1.8 | 19T +26.1 | 29T +16.6 | 39T -6.4 | 30T +5.2 |
| + RVOL ≥ 1.2 + Session — **fixed, net** | 107 | 29% | -8.6 | -0.080 | -45.1 | 1T +2.8 | 26T +19.9 | 23T -12.4 | 33T -16.3 | 24T -2.4 |

### ZZ — SOL

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=3% + RVOL≥1.2 + Session — old (lookahead, no fees) | 119 | 38% | +44.5 | +0.374 | -9.6 | 3T +1.3 | 32T +22.7 | 45T +18.7 | 21T +11.4 | 18T -9.6 |
| dev=3% + RVOL≥1.2 + Session — **fixed, net** | 101 | 33% | +8.0 | +0.079 | -9.6 | 3T -1.6 | 25T +5.0 | 33T +7.0 | 22T +2.8 | 18T -5.3 |
| dev=3% no filters — old (lookahead, no fees) | 290 | 32% | +93.7 | +0.323 | -27.4 | 7T -1.1 | 85T +62.6 | 103T +26.0 | 50T +14.9 | 45T -8.7 |
| dev=3% no filters — **fixed, net** | 285 | 32% | +43.0 | +0.151 | -25.9 | 8T -1.9 | 77T +29.3 | 104T -7.0 | 51T +25.0 | 45T -2.4 |

### ZZ — ETH

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=2% + Session TP2only — old (lookahead, no fees) | 202 | 15% | +51.4 | +0.255 | -24.8 | 4T -4.0 | 56T +3.8 | 62T +37.3 | 58T +11.9 | 22T +2.3 |
| dev=2% + Session TP2only — **fixed, net** | 188 | 17% | +1.4 | +0.007 | -40.6 | 4T -4.8 | 49T +1.5 | 62T +22.8 | 50T +0.7 | 23T -18.8 |
| dev=2% + RVOL≥1.2 + Session TP2only — old (lookahead, no fees) | 151 | 15% | +0.5 | +0.003 | -20.4 | 4T -4.0 | 41T -1.0 | 52T +9.9 | 39T -3.4 | 15T -1.2 |
| dev=2% + RVOL≥1.2 + Session TP2only — **fixed, net** | 136 | 18% | -4.1 | -0.030 | -33.6 | 4T -4.8 | 31T +3.0 | 49T +2.7 | 36T +8.8 | 16T -13.9 |

### ZZ — BTC

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=3% no filters — old (lookahead, no fees) | 125 | 29% | +30.6 | +0.245 | -17.5 | 5T -0.8 | 36T +9.0 | 35T +7.7 | 46T +13.6 | 3T +1.2 |
| dev=3% no filters — **fixed, net** | 115 | 29% | +10.4 | +0.090 | -18.7 | 4T -0.3 | 35T -2.6 | 30T +5.7 | 43T +2.0 | 3T +5.6 |
| dev=3% + RVOL≥1.2 + Session — old (lookahead, no fees) | 59 | 31% | +47.1 | +0.798 | -10.9 | 4T +1.6 | 20T +16.7 | 13T +21.4 | 21T +0.3 | 1T +7.0 |
| dev=3% + RVOL≥1.2 + Session — **fixed, net** | 50 | 28% | +16.8 | +0.335 | -9.5 | 4T -4.9 | 17T +11.0 | 11T -2.2 | 17T +5.2 | 1T +7.7 |

### FIB — SOL

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=3% + RVOL≥1.2 + Session 50/50 [LIVE SOL] — old (lookahead, no fees) | 92 | 35% | +56.4 | +0.613 | -7.0 | 1T -1.0 | 32T +43.2 | 23T -3.9 | 21T +17.3 | 15T +0.8 |
| dev=3% + RVOL≥1.2 + Session 50/50 [LIVE SOL] — **fixed, net** | 102 | 29% | +15.6 | +0.153 | -13.4 | 1T -1.0 | 28T +21.1 | 26T -6.8 | 26T +7.2 | 21T -4.9 |
| dev=3% no filters 50/50 — old (lookahead, no fees) | 243 | 29% | +87.0 | +0.358 | -16.5 | 2T -2.0 | 88T +53.7 | 54T -4.5 | 51T +39.4 | 48T +0.4 |
| dev=3% no filters 50/50 — **fixed, net** | 247 | 22% | -0.3 | -0.001 | -32.3 | 2T -2.1 | 82T -3.9 | 57T -16.6 | 53T +35.2 | 53T -13.0 |
| dev=3% + RVOL1h≥1.2 50/50 — old (lookahead, no fees) | 148 | 33% | +66.0 | +0.446 | -19.0 | 1T -1.0 | 44T +37.9 | 43T +6.2 | 31T +25.9 | 29T -3.0 |
| dev=3% + RVOL1h≥1.2 50/50 — **fixed, net** | 132 | 23% | -5.4 | -0.041 | -25.2 | 1T -1.0 | 31T -4.8 | 42T -8.0 | 30T +24.5 | 28T -16.1 |

### FIB — ETH

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=2% + Session TP2only [selected ETH] — old (lookahead, no fees) | 183 | 27% | +116.0 | +0.634 | -20.9 | 5T -1.8 | 54T +6.9 | 55T +73.4 | 40T +9.9 | 29T +27.6 |
| dev=2% + Session TP2only [selected ETH] — **fixed, net** | 193 | 21% | +38.3 | +0.199 | -33.8 | 7T -4.4 | 61T -13.3 | 56T +31.4 | 46T +11.7 | 23T +13.0 |
| dev=2% + RVOL≥1.2 + Session TP2only — old (lookahead, no fees) | 133 | 28% | +54.2 | +0.408 | -12.8 | 3T -3.0 | 39T +5.0 | 44T +20.9 | 28T +27.7 | 19T +3.6 |
| dev=2% + RVOL≥1.2 + Session TP2only — **fixed, net** | 151 | 24% | +18.9 | +0.125 | -24.9 | 5T -5.5 | 48T -8.4 | 44T +5.9 | 32T +23.2 | 22T +3.7 |
| dev=2% no filters 50/50 — old (lookahead, no fees) | 381 | 29% | +132.0 | +0.347 | -23.5 | 9T +4.2 | 109T +42.3 | 109T +36.4 | 92T +34.9 | 62T +14.3 |
| dev=2% no filters 50/50 — **fixed, net** | 388 | 22% | +6.0 | +0.015 | -69.7 | 10T -2.0 | 112T -11.0 | 115T -14.7 | 97T +39.8 | 54T -6.1 |

### FIB — BTC

Data: 2024-12-07 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev=3% no filters 50/50 — old (lookahead, no fees) | 59 | 29% | +5.1 | +0.086 | -11.2 | 2T -2.0 | 21T -1.6 | 8T +9.4 | 24T -3.6 | 4T +2.9 |
| dev=3% no filters 50/50 — **fixed, net** | 64 | 25% | +9.9 | +0.155 | -15.7 | 2T -2.1 | 23T +5.4 | 8T +4.9 | 27T -1.6 | 4T +3.3 |
| dev=2% + Session TP2only — old (lookahead, no fees) | 104 | 22% | +17.4 | +0.167 | -23.0 | 4T -4.0 | 31T -14.0 | 23T +34.7 | 31T -3.7 | 15T +4.3 |
| dev=2% + Session TP2only — **fixed, net** | 114 | 20% | +12.4 | +0.109 | -20.2 | 6T -0.6 | 33T +0.3 | 25T +19.8 | 34T -11.1 | 16T +4.0 |

### ORB — xyz:SP500

Data: 2024-12-09 → 2026-12-07

| Config | N | Win% | TotalR | AvgR | MaxDD | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — gross | 203 | 57% | +20.3 | +0.100 | -11.7 | 5T +0.8 | 50T +12.5 | 54T -6.6 | 56T +6.6 | 38T +7.0 |
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — net 0.0173% RT (measured xyz) | 203 | 57% | +5.3 | +0.026 | -16.9 | 5T +0.5 | 50T +9.3 | 54T -11.6 | 56T +2.9 | 38T +4.3 |
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — net 0.0864% RT (HL crypto) | 203 | 45% | -54.4 | -0.268 | -61.1 | 5T -0.8 | 50T -3.7 | 54T -31.5 | 56T -12.1 | 38T -6.3 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — gross | 203 | 48% | +18.7 | +0.092 | -12.0 | 5T +3.4 | 50T +12.0 | 54T -5.3 | 56T +7.6 | 38T +1.0 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — net 0.0173% RT (measured xyz) | 203 | 47% | +3.8 | +0.019 | -18.2 | 5T +3.1 | 50T +8.7 | 54T -10.2 | 56T +3.8 | 38T -1.6 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — net 0.0864% RT (HL crypto) | 203 | 41% | -55.9 | -0.276 | -65.7 | 5T +1.8 | 50T -4.2 | 54T -30.1 | 56T -11.1 | 38T -12.3 |
| trail/retest/or_extreme SL=10% slope≥0.02% — gross | 203 | 67% | +5.7 | +0.028 | -9.1 | 5T +2.5 | 50T +5.3 | 54T -4.9 | 56T +5.3 | 38T -2.5 |
| trail/retest/or_extreme SL=10% slope≥0.02% — net 0.0173% RT (measured xyz) | 203 | 67% | -9.3 | -0.046 | -15.9 | 5T +2.2 | 50T +2.0 | 54T -9.9 | 56T +1.6 | 38T -5.2 |
| trail/retest/or_extreme SL=10% slope≥0.02% — net 0.0864% RT (HL crypto) | 203 | 46% | -69.0 | -0.340 | -70.9 | 5T +0.9 | 50T -10.9 | 54T -29.8 | 56T -13.4 | 38T -15.8 |

---

## ORB live parity, 2026-09-30 → 2026-11-23 (checked 2026-12-09)

Live = HL fills (`live_parity.py --coin xyz:SP500 --since 2026-09-30 --risk 50`, net of fees). Backtest = `_run_config` with the live config (tp2_swing/retest/or_extreme, SL 10%, slope ≥ 0.02%), lookahead-fixed.

| Day | Live | Backtest | Reason (logs/orb.log) |
|---|---|---|---|
| 10-01 | — | short +0.86 | live bias neutral |
| 10-02 | long −1.06 | — | live bias bull, backtest not |
| 10-06 | long +1.80 | long +2.45 | match |
| 10-08 | — | long +0.31 | live bias neutral |
| 10-14 | — | long −1.09 | live bias **bear** (backtest bull) |
| 10-15 | short −1.11 | short −1.06 | match |
| 10-16 | — | short +3.32 | live bias neutral |
| 10-19 | — | short −1.10 | live bias neutral |
| 10-21 | long −1.07 | — | live bias bull, backtest not |
| 10-23 | short −1.14 | — | live bias bear, backtest not |
| 10-27 | — | short −1.11 | live bias **bull** (backtest bear) |
| 10-28 | long +0.16 | — | live bias bull, backtest not |
| 10-30 | short +2.37 | short +0.93 | match |
| 11-04 | long −0.13 | — | live bias bull, backtest not |
| 11-10 | long −1.05 | — | live bias bull, backtest not |
| 11-11 | long +1.24 | — | live bias bull, backtest not |
| 11-12 | long +0.85 | long +0.55 | match |
| 11-16 | short +1.04 | short +0.83 | match |
| 11-17 | short +2.51 | short +2.61 | match |
| 11-18 | short −0.45 | short −0.54 | match |
| 11-20 | — | short +4.00 | both bear; live saw the breakout but no retest |
| 11-23 | long −0.30 | — | live bias bull, backtest not |

- **Same days (7):** direction 7/7, R close. Live +7.0R, backtest +5.8R. Execution and exits are reproduced.
- **Live only (8 days): −3.4R. Backtest only (7 days): +5.2R.** All but one (11-20) differ because of the **4H bias**:
  - Live computes EMA21 on HL perp 4h candles: 24/7, 6 bars a day, and the last one still forming at 09:00 ET.
  - The backtest uses the SPY 4h cache: 3 session bars a day, closed bars only.
  - They are different filters. On 2 days they even give opposite signs.
- **Consequence:** the live ORB strategy was never backtested. The backtest's ≈ +0.03R/trade describes ORB with a SPY-session bias, not what ran live. In this window, the live trades on days only the perp bias picked lost −3.4R. Live's +3.7R came entirely from days where both biases agreed.

### ORB with the live (perp) bias — `python -m backtest.run_backtest_orb_perpbias`

The live bias is rebuilt exactly: the last 50 HL perp 4h candles at 15:00 Vienna, the forming one closed at the last 1h close. It matches the logged live bias on **48 of 49 days** since 2026-09-30. Perp 1h history limits the test to 2026-05-18 → 2026-12-07.

| Config | N | Win% | TotalR | AvgR | MaxDD | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|
| perp bias (as live) | 44 | 45% | −1.8 | −0.041 | −9.2 | 9T −2.7 | 35T +0.9 |
| SPY-session bias (old backtest) | 51 | 47% | +0.3 | +0.005 | −9.9 | 13T −4.0 | 38T +4.3 |

- The two biases differ on 55% of days, with opposite signs on 17.
- Live window 09-30 → 11-23 with the perp bias: 14 backtest trades, +7.4R, against live 15 trades, +3.7R.
  - 12 days match in direction with close R.
  - The difference is mainly 11-20 (+4.0R backtest, no retest live) and two live-only losers.
- **Verdict: NO EDGE.** The backtest now reproduces live. Over 7 months the live variant is −0.04R/trade net. October–November was a good stretch within that, not evidence of an edge.
