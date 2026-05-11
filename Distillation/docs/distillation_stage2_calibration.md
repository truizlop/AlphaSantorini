# Distillation Baseline - Stage 2 Calibration

Date: 2026-05-11

## Run setup
- `mcts-simulations=200`
- `max-moves=200`
- `10` seeds per matchup
- `1` game per seed
- Output directory: `runs/distill_eval/strong1/`

## Aggregated results (decisive games)

| Matchup | Files | Wins (A/trained) | Losses | Draws | Decisive | Win rate | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| `best` vs `best` | 10 | 0 | 10 | 0 | 10 | 0.000 | [0.000, 0.278] |
| `best` vs `final` | 10 | 10 | 0 | 0 | 10 | 1.000 | [0.722, 1.000] |
| `best` vs uniform baseline | 10 | 10 | 0 | 0 | 10 | 1.000 | [0.722, 1.000] |

## Interpretation
- The `best` vs `best` result (0/10 for A-side) indicates strong side/first-player effects in this specific 1-game-per-seed protocol, not model inequality.
- `best` clearly dominates `final` and uniform in this calibration sample.
- This is still a lightweight baseline (10 decisive games per matchup). For student non-inferiority gates, we should use larger head-to-head samples and explicit side balancing per batch.

## Recommended next evaluation pass
For each student-vs-teacher head-to-head:
- `20` seeds x `2` games per seed with swapped sides (or equivalent balanced schedule)
- same `mcts-simulations=200`
- same `max-moves=200`
- evaluate decisive win rate + Wilson 95% CI against the non-inferiority margin.
