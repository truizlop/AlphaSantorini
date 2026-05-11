#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
BIN=".build/arm64-apple-macosx/debug/AlphaSantorini"
mkdir -p runs/distill_eval/strong
MASTER="runs/distill_eval/strong/master.log"
: > "$MASTER"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] strong baseline start" | tee -a "$MASTER"

for s in 3101 3102 3103 3104 3105 3106 3107 3108 3109 3110; do
  out="runs/distill_eval/strong/teacher_vs_teacher_seed_${s}.txt"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_teacher seed=$s" | tee -a "$MASTER"
  "$BIN" arena \
    --checkpoint-a checkpoints/best.safetensors --checkpoint-a-filters 256 --checkpoint-a-residual-blocks 8 \
    --checkpoint-b checkpoints/best.safetensors --checkpoint-b-filters 256 --checkpoint-b-residual-blocks 8 \
    --mcts-simulations 200 --games 5 --max-moves 200 --seed "$s" > "$out" 2>&1
  tail -n 1 "$out" | tee -a "$MASTER"
done

for s in 3201 3202 3203 3204 3205 3206 3207 3208 3209 3210; do
  out="runs/distill_eval/strong/teacher_vs_final_seed_${s}.txt"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_final seed=$s" | tee -a "$MASTER"
  "$BIN" arena \
    --checkpoint-a checkpoints/best.safetensors --checkpoint-a-filters 256 --checkpoint-a-residual-blocks 8 \
    --checkpoint-b checkpoints/final.safetensors --checkpoint-b-filters 256 --checkpoint-b-residual-blocks 8 \
    --mcts-simulations 200 --games 5 --max-moves 200 --seed "$s" > "$out" 2>&1
  tail -n 1 "$out" | tee -a "$MASTER"
done

for s in 3301 3302 3303 3304 3305 3306 3307 3308 3309 3310; do
  out="runs/distill_eval/strong/teacher_vs_uniform_seed_${s}.txt"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] teacher_vs_uniform seed=$s" | tee -a "$MASTER"
  "$BIN" arena-baseline \
    --checkpoint checkpoints/best.safetensors --filters 256 --residual-blocks 8 \
    --mcts-simulations 200 --games 5 --max-moves 200 --seed "$s" > "$out" 2>&1
  tail -n 1 "$out" | tee -a "$MASTER"
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] strong baseline complete" | tee -a "$MASTER"
