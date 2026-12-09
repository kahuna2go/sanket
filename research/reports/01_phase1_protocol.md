# Phase 1 — Pre-registered protocol (committed before any event-study result was computed)

Data: Binance UM 1h, point-in-time universe (audit), in-sample = 2021-12-01 → event time + 72h < 2026-06-08.
Holdout (2026-06-08 →) not touched. Audit rules: dump gaps stay NaN (no feature across a gap), and the OI glitch rule
(|ΔOI| > 50% with |Δprice| < 2% in 1h → OI NaN).

## Events
Defined as in `research/src/events.py`, known at the close of the event bar. 24h cooldown per coin and hypothesis.
- H1: ret_z ≤ −k AND oi_chg_z ≤ −k
- H2: ret_z ≥ +k AND oi_chg_z ≤ −k
- H3: ret_z ≥ +k AND oi_chg_4h ≥ its rolling 30d 95% quantile AND funding_z ≥ +k
- H3b: ret_z ≤ −k AND oi_chg_4h ≥ q95 AND funding_z ≤ −k
- H4a = H1 AND funding_z(previous bar) ≥ +2
- H4b = H2 AND funding_z(previous bar) ≤ −2

All z-scores use the previous 30 days (the bar itself excluded). Funding is per hour (rate / settlement interval).

## Measurement
- Forward log return from the event bar's close to the close h ∈ {1, 4, 8, 24, 72} hours later.
- Baseline: mean forward return of all in-universe, in-sample hours of the same coin, same vol regime (7d/90d realised
  vol ratio: > 1.3 high, < 0.77 low, else normal) and same calendar year. Excess = forward − baseline.
- Direction is not assumed: per hypothesis, k and horizon, the trade direction is the sign of the pooled mean excess.
- Net per event = direction × forward − round-trip costs − direction × funding paid over the hold. Costs:
  - Taker fee 0.045% per side.
  - Slippage per side 0.05% BTC/ETH, 0.15% others, doubled for cascade events (H1, H2, H4a, H4b).
  - Round trip therefore 0.29% / 0.69% for cascades, 0.19% / 0.39% for H3/H3b.
- Confidence intervals: cluster (block) bootstrap over calendar weeks (events in one week resampled together, because
  cascades hit many coins at once), 5,000 draws, 95% percentile interval.

## Decision rule (Phase 1 → Phase 2)
Primary k = 2 (k = 2.5 and 3 are reported, not used to pass).
A hypothesis goes to Phase 2 only if all of these hold:
1. N ≥ 50 events after de-duplication.
2. In at least one horizon inside its expected window, the mean net per event is > 0, **and** the 95% CI of the
   direction-adjusted excess excludes 0. Expected windows: H1, H2, H4a, H4b: 4, 8, 24h; H3, H3b: 24, 72h.

Trials counted: 6 hypotheses × 3 k × 5 horizons = 90 cells (direction chosen in-sample per cell). With this many
cells, about 4–5 "significant" cells are expected by chance, so a single isolated passing cell is treated with suspicion
and flagged in the report.
