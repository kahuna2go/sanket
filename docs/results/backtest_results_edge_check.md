# Edge check — ZZ / MS / Fib / ORB, net of fees

Run: 2026-12-07 14:56 UTC. R per trade, ZZ/MS fee = 0.0864% round trip × entry / stop distance. Half-year cells: trades and total R.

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

| Config | N | Win% | TotalR | AvgR | MaxDD |  |
|---|---|---|---|---|---|
| dev=3% no filters — old (lookahead, no fees) | 0 | — | — | — | — |  |
| dev=3% no filters — **fixed, net** | 0 | — | — | — | — |  |
| dev=3% + RVOL≥1.2 + Session — old (lookahead, no fees) | 0 | — | — | — | — |  |
| dev=3% + RVOL≥1.2 + Session — **fixed, net** | 0 | — | — | — | — |  |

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
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — gross | 238 | 66% | +70.7 | +0.297 | -5.7 | 6T +2.2 | 54T +21.9 | 62T +6.8 | 64T +22.4 | 52T +17.4 |
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — net 0.02% RT (est. live xyz) | 238 | 66% | +51.2 | +0.215 | -9.7 | 6T +1.7 | 54T +18.0 | 62T +0.4 | 64T +17.7 | 52T +13.3 |
| tp2_swing/retest/or_extreme SL=10% slope≥0.02% [LIVE] — net 0.0864% RT (HL crypto) | 238 | 55% | -13.5 | -0.057 | -29.7 | 6T +0.2 | 54T +5.0 | 62T -20.8 | 64T +2.2 | 52T -0.1 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — gross | 238 | 58% | +67.1 | +0.282 | -7.8 | 6T +5.8 | 54T +18.9 | 62T +5.8 | 64T +24.6 | 52T +12.0 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — net 0.02% RT (est. live xyz) | 238 | 56% | +47.6 | +0.200 | -9.4 | 6T +5.3 | 54T +14.9 | 62T -0.5 | 64T +19.9 | 52T +8.0 |
| fixed_rr/retest/or_extreme SL=10% slope≥0.02% — net 0.0864% RT (HL crypto) | 238 | 50% | -17.1 | -0.072 | -34.4 | 6T +3.8 | 54T +1.9 | 62T -21.8 | 64T +4.4 | 52T -5.5 |
| trail/retest/or_extreme SL=10% slope≥0.02% — gross | 238 | 76% | +42.6 | +0.179 | -5.6 | 6T +3.4 | 54T +11.4 | 62T +2.5 | 64T +17.8 | 52T +7.4 |
| trail/retest/or_extreme SL=10% slope≥0.02% — net 0.02% RT (est. live xyz) | 238 | 76% | +23.1 | +0.097 | -9.5 | 6T +2.9 | 54T +7.5 | 62T -3.9 | 64T +13.2 | 52T +3.3 |
| trail/retest/or_extreme SL=10% slope≥0.02% — net 0.0864% RT (HL crypto) | 238 | 58% | -41.6 | -0.175 | -47.4 | 6T +1.4 | 54T -5.5 | 62T -25.1 | 64T -2.3 | 52T -10.2 |
