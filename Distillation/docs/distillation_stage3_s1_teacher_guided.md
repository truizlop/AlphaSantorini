# Distillation Stage 3 - S1 Teacher-Guided Run

Date: 2026-06-03

## Run
- Student: S1, `filters=192`, `residualBlocks=6`
- Teacher: `checkpoints/best.safetensors`, `filters=256`, `residualBlocks=8`
- Training mode: teacher-guided self-play using the existing AlphaZero training loss
- Run directory: `Distillation/runs/student_s1_teacher_guided/`
- Stopped after checkpoint 20 for inspection

## Checkpoints
- `Distillation/runs/student_s1_teacher_guided/checkpoints/checkpoint_10.safetensors`
- `Distillation/runs/student_s1_teacher_guided/checkpoints/checkpoint_20.safetensors`

Both checkpoints are about 15 MB.

## Training signal
The run produced healthy training losses through iteration 20.

Selected metrics:
- Iteration 1 mean policy loss: 2.6082
- Iteration 20 mean policy loss: 1.9852
- Iteration 1 mean value loss: 0.8585
- Iteration 20 mean value loss: 0.4217
- Iteration 20 value loss / baseline: 0.428

Sample-quality value alignment improved on teacher-generated samples, but the fixed value evaluation set remained poor:
- Iteration 10 value eval: corr=-0.084, mse=0.4545, ratio=12.593
- Iteration 20 value eval: corr=-0.071, mse=0.4251, ratio=11.777

## Teacher evaluation
Built-in teacher evaluation:
- Iteration 10: studentWins=0, teacherWins=2, draws=0
- Iteration 20: studentWins=0, teacherWins=2, draws=0

Separate side-balanced arena for checkpoint 20:
- Seeds: 5101, 5102, 5103
- Games per seed: 2
- MCTS simulations: 200
- Max moves: 200
- Result: student wins 0, teacher wins 6, draws 0
- Decisive win rate: 0.000

## Interpretation
S1 is learning the teacher-generated policy/value targets, but checkpoint 20 is still far below the teacher in direct play.

The main issue is not that training is broken. The training losses and sample quality are moving in the right direction. The issue is that this is not yet true distillation: the student is trained on MCTS visit policies and terminal outcomes from teacher-guided self-play, not directly on teacher logits and teacher value predictions.

## Recommendation
Do not continue this exact run to 100 iterations blindly.

Next step should be implementing true teacher distillation:
- Generate or stream teacher-guided states.
- Train student with `KL(teacher_policy || student_policy)` and `MSE(student_value, teacher_value)`.
- Keep optional MCTS policy/outcome targets as secondary losses later.

This should give S1 a much stronger chance of matching teacher behavior before spending time on S2-S4.
