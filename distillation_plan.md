# AlphaSantorini Distillation Plan

## Goal
Distill `checkpoints/best.safetensors` into progressively smaller student networks while preserving playing strength under the same MCTS compute.

Primary deployment objectives:
- Smaller ONNX file size
- Lower inference memory footprint

## Fixed Evaluation Protocol
- Teacher checkpoint: `checkpoints/best.safetensors`
- Same MCTS for all comparisons: `--mcts-simulations 200` (or your chosen production value, but fixed across all runs)
- Side balancing: already handled by `arena` (alternates first player)
- Deterministic reproducibility: run every arena batch with explicit `--seed`

## Student Candidates (progressively smaller)
- `S1`: 6 residual blocks, 192 filters
- `S2`: 5 residual blocks, 160 filters
- `S3`: 4 residual blocks, 128 filters
- `S4`: 3 residual blocks, 96 filters

## Distillation Data
Use fresh teacher-guided data only.

Per sampled state, save:
- Encoded state `[5,5,9]`
- Legal-action mask `[153]`
- Teacher policy logits (preferred) or probabilities
- Teacher value `[-1, 1]`
- Optional metadata: game ply / phase

Split once and freeze for all students:
- Train: 90%
- Validation: 10%

Suggested initial scale:
- 1M states total (expand to 2M if top students are close)

## Training Objective
Joint policy+value distillation (recommended):

`L = alpha * KL(teacher_policy || student_policy) + beta * MSE(student_value, teacher_value) + gamma * CE(student_policy, improved_policy_target) + delta * MSE(student_value, game_outcome)`

Practical defaults:
- Start: `alpha=1.0, beta=1.0, gamma=0.25, delta=0.25`
- Anneal over epochs to increase task-target influence:
  - End around `alpha=0.7, beta=0.7, gamma=0.5, delta=0.5`

If you do not include improved policy / game outcomes in dataset v1, set `gamma=delta=0` and run pure teacher distillation first.

## Teacher Baseline (must run before students)
Purpose: quantify teacher variance and define non-inferiority margin.

### A) Teacher self-consistency
Run teacher vs teacher in independent batches:

```bash
mkdir -p runs/distill_eval
for s in 101 102 103 104 105 106 107 108 109 110; do
  xcrun swift run AlphaSantorini arena \
    --checkpoint-a checkpoints/best.safetensors \
    --checkpoint-b checkpoints/best.safetensors \
    --mcts-simulations 200 \
    --games 100 \
    --seed "$s" | tee "runs/distill_eval/teacher_vs_teacher_seed_${s}.txt"
done
```

Expected: centered near 0.50 decisive win rate; spread gives sampling noise estimate.

### B) Teacher anchor strength
Run teacher vs fixed anchors:
- `checkpoints/checkpoint_230.safetensors`
- `checkpoints/checkpoint_350.safetensors`
- uniform baseline (`arena-baseline`)

```bash
for opp in checkpoints/checkpoint_230.safetensors checkpoints/checkpoint_350.safetensors; do
  name=$(basename "$opp" .safetensors)
  for s in 201 202 203 204 205; do
    xcrun swift run AlphaSantorini arena \
      --checkpoint-a checkpoints/best.safetensors \
      --checkpoint-b "$opp" \
      --mcts-simulations 200 \
      --games 100 \
      --seed "$s" | tee "runs/distill_eval/teacher_vs_${name}_seed_${s}.txt"
  done
done

for s in 301 302 303 304 305; do
  xcrun swift run AlphaSantorini arena-baseline \
    --checkpoint checkpoints/best.safetensors \
    --mcts-simulations 200 \
    --games 100 \
    --seed "$s" | tee "runs/distill_eval/teacher_vs_uniform_seed_${s}.txt"
done
```

## Student Evaluation and Acceptance Rule
For each student:
1. Export ONNX and record size.
2. Measure memory footprint in inference harness.
3. Run head-to-head vs teacher with multiple seeds.
4. Run anchor checks (same opponents as teacher baseline).

### Head-to-head schedule
Phase 1 (screening): 5 seeds x 100 games = 500 games

```bash
for s in 401 402 403 404 405; do
  xcrun swift run AlphaSantorini arena \
    --checkpoint-a <student_ckpt> \
    --checkpoint-b checkpoints/best.safetensors \
    --mcts-simulations 200 \
    --games 100 \
    --seed "$s" | tee "runs/distill_eval/<student_name>_vs_teacher_seed_${s}.txt"
done
```

Phase 2 (confirmation for promising students): +10 seeds x 100 games = +1000 games

### Statistical non-inferiority gate (sound option)
Compute decisive win rate of student vs teacher: `p_hat = wins_student / (wins_student + wins_teacher)`.

Set non-inferiority margin `delta = 0.03` (3 percentage points).

Accept student if lower bound of 95% CI for `p_hat` is greater than `0.5 - delta`.

Equivalent interpretation:
- Student is accepted if it is very unlikely to be more than 3 points worse than teacher at same MCTS budget.

If draw rate is high, keep using decisive-only rate for consistency with your existing trainer promotion logic.

## ONNX Size and Memory Measurement
Export each candidate:

```bash
python3 tools/export_onnx.py \
  --checkpoint <student_ckpt> \
  --output web/public/models/<student_name>.onnx
```

Record:
- ONNX bytes (`ls -lh web/public/models/<student_name>.onnx`)
- Relative size vs teacher ONNX
- Peak RSS / memory during inference benchmark (same batch/position set for all models)

## Experiment Flow
1. Run teacher baseline protocol once.
2. Train all 4 students on identical distillation dataset/protocol.
3. Run Phase 1 arena screening for all students.
4. Drop clearly inferior students.
5. Run Phase 2 confirmation for top 1-2 students.
6. Pick smallest student that passes non-inferiority and anchor checks.
7. Export and verify ONNX (`tools/verify_onnx.js`).

## Result Table Template
Copy this into your tracking doc/spreadsheet.

| Model | Blocks | Filters | Params (M) | ONNX Size (MB) | Memory (MB) | vs Teacher p_hat (decisive) | 95% CI | NI Pass (delta=0.03) | vs C230 p_hat | vs C350 p_hat | vs Uniform p_hat | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| Teacher | 8 | 256 |  |  |  | 0.500 (self) |  | baseline |  |  |  | ref |
| S1 | 6 | 192 |  |  |  |  |  |  |  |  |  |  |
| S2 | 5 | 160 |  |  |  |  |  |  |  |  |  |  |
| S3 | 4 | 128 |  |  |  |  |  |  |  |  |  |  |
| S4 | 3 | 96 |  |  |  |  |  |  |  |  |  |  |

## Implementation Notes for This Repo
- Current CLI does not expose architecture flags (`filters`, `residualBlocks`) in `train`/`arena` commands.
- To execute this plan exactly, add architecture configurability so trainer/arena can instantiate the requested student sizes.
- Keep teacher architecture fixed to match `best.safetensors`.

## Stop Conditions
- Stop shrinking once smallest passing student is found.
- If none pass NI gate, either:
  - increase distillation dataset size,
  - increase student width one step,
  - or relax margin from 0.03 to 0.04 only if product constraints require it.
