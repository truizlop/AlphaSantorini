# Distillation Stage 4 - S1 Direct Teacher Distillation

Date: 2026-06-04

## Implementation
Added a direct teacher distillation path:
- New command: `alpha-santorini distill`
- New trainer: `DirectDistillationTrainer`
- Student objective: legal-action teacher policy cross-entropy/KL plus teacher value MSE
- State generation: fresh teacher-guided self-play states

This differs from stage 3, which trained on teacher-guided MCTS visit targets and terminal outcomes.

## Run
- Student: S1, `filters=192`, `residualBlocks=6`
- Teacher: `checkpoints/best.safetensors`, `filters=256`, `residualBlocks=8`
- Run directory: `Distillation/runs/student_s1_direct_distill/`
- Stopped after checkpoint 10 for inspection

## Checkpoint
- `Distillation/runs/student_s1_direct_distill/checkpoints/checkpoint_10.safetensors`
- Size: about 15 MB

## Training signal
Direct distillation produced a much stronger target-matching signal than stage 3.

Selected metrics:
- Iteration 1 mean policy KL: 0.7769
- Iteration 5 mean policy KL: 0.2351
- Iteration 10 mean policy KL: 0.1860
- Iteration 1 mean value MSE: 0.2221
- Iteration 10 mean value MSE: 0.0260

## Arena evaluation
Compact side-balanced arena for checkpoint 10:
- Seeds: 6101, 6102, 6103
- Games per seed: 2
- MCTS simulations: 200
- Max moves: 200
- Result: student wins 0, teacher wins 6, draws 0
- Decisive win rate: 0.000

## Interpretation
The direct distillation objective is working at the policy/value prediction level. The student is much closer to teacher outputs after 10 iterations than the stage-3 teacher-guided run was.

However, checkpoint 10 is still not competitive in MCTS head-to-head play. This is not surprising: the run has only seen roughly 10 iterations of generated states and the arena is a harsh evaluator.

## Recommendation
Continue the direct distillation run rather than returning to teacher-guided AlphaZero training.

Next useful checkpoint target:
- Run to checkpoint 30.
- Evaluate checkpoints 10, 20, and 30 against the teacher with the same compact arena.
- If checkpoint 30 is still 0 wins, increase state generation diversity before trying smaller students.
