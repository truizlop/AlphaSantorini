#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

BIN=".build/arm64-apple-macosx/debug/AlphaSantorini"
RUN_DIR="Distillation/runs/student_s1_direct_distill"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"

mkdir -p "$CHECKPOINT_DIR"

"$BIN" distill \
  --student-filters 192 \
  --student-residual-blocks 6 \
  --teacher-checkpoint checkpoints/best.safetensors \
  --teacher-filters 256 \
  --teacher-residual-blocks 8 \
  --resume-checkpoint "$CHECKPOINT_DIR/checkpoint_10.safetensors" \
  --start-iteration 10 \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --iterations 20 \
  --games-per-iteration 10 \
  --mcts-simulations 200 \
  --max-moves 200 \
  --training-steps-per-iteration 100 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --replay-buffer-size 100000 \
  --policy-weight 1.0 \
  --value-weight 1.0 \
  --self-play-concurrency 10 \
  --self-play-batch-size 16 \
  --batch-timeout-microseconds 100 \
  --checkpoint-interval 10
