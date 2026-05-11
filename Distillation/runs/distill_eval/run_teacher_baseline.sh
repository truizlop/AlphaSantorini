#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/distill_eval
MASTER="runs/distill_eval/teacher_baseline_master.log"
: > "$MASTER"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] start" >> "$MASTER"
for s in 101 102 103 104 105 106 107 108 109 110; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_teacher seed=$s" | tee -a "$MASTER"
  xcrun swift run AlphaSantorini arena \
    --checkpoint-a checkpoints/best.safetensors \
    --checkpoint-a-filters 256 \
    --checkpoint-a-residual-blocks 8 \
    --checkpoint-b checkpoints/best.safetensors \
    --checkpoint-b-filters 256 \
    --checkpoint-b-residual-blocks 8 \
    --mcts-simulations 200 \
    --games 100 \
    --seed "$s" > "runs/distill_eval/teacher_vs_teacher_seed_${s}.txt" 2>&1
  tail -n 1 "runs/distill_eval/teacher_vs_teacher_seed_${s}.txt" | tee -a "$MASTER"
done

for opp in checkpoints/checkpoint_230.safetensors checkpoints/checkpoint_350.safetensors; do
  name=$(basename "$opp" .safetensors)
  for s in 201 202 203 204 205; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_${name} seed=$s" | tee -a "$MASTER"
    xcrun swift run AlphaSantorini arena \
      --checkpoint-a checkpoints/best.safetensors \
      --checkpoint-a-filters 256 \
      --checkpoint-a-residual-blocks 8 \
      --checkpoint-b "$opp" \
      --checkpoint-b-filters 256 \
      --checkpoint-b-residual-blocks 8 \
      --mcts-simulations 200 \
      --games 100 \
      --seed "$s" > "runs/distill_eval/teacher_vs_${name}_seed_${s}.txt" 2>&1
    tail -n 1 "runs/distill_eval/teacher_vs_${name}_seed_${s}.txt" | tee -a "$MASTER"
  done
done

for s in 301 302 303 304 305; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_uniform seed=$s" | tee -a "$MASTER"
  xcrun swift run AlphaSantorini arena-baseline \
    --checkpoint checkpoints/best.safetensors \
    --filters 256 \
    --residual-blocks 8 \
    --mcts-simulations 200 \
    --games 100 \
    --seed "$s" > "runs/distill_eval/teacher_vs_uniform_seed_${s}.txt" 2>&1
  tail -n 1 "runs/distill_eval/teacher_vs_uniform_seed_${s}.txt" | tee -a "$MASTER"
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] baseline complete" | tee -a "$MASTER"
