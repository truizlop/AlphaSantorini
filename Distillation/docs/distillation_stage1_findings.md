# Distillation Baseline - Stage 1 Findings

Date: 2026-05-09

## Scope
Initial calibration for the teacher baseline using available checkpoints in this repo.

## Implementation change
To prevent arena runs from hanging on very long games, `arena` and `arena-baseline` now support:
- `--max-moves` (default `200`), after which a game is declared draw.

File changed:
- `Sources/AlphaSantorini/AlphaSantorini.swift`

## Calibration runs executed
All runs used:
- `--mcts-simulations 200`
- `--games 1`
- `--max-moves 200`

Results:
1. `best` vs `best` (seed 101)
- `A wins=0, B wins=1, draws=0, decisive=1, A winrate=0.000`

2. `best` vs `final` (seed 501)
- `A wins=1, B wins=0, draws=0, decisive=1, A winrate=1.000`

3. `best` vs uniform baseline (seed 401)
- `trained wins=1, baseline wins=0, draws=0, decisive=1, trained winrate=1.000`

4. `best` vs uniform baseline, policy-only (seed 502)
- `trained wins=1, baseline wins=0, draws=0, decisive=1, trained winrate=1.000`

## Missing planned anchor checkpoints
These files are not present in `checkpoints/` and failed to load:
- `checkpoint_230.safetensors`
- `checkpoint_350.safetensors`

## Interpretation
This stage only validates the evaluation pipeline and confirms that arena runs terminate reliably with a move cap.
The sample size is too small for statistical conclusions.

## Next step
Run multi-seed calibration against available anchors (`final` and uniform baseline) with the same fixed MCTS and move-cap settings, then compute confidence intervals for decisive win rates.
