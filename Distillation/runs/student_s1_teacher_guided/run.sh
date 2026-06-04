#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

BIN=".build/arm64-apple-macosx/debug/AlphaSantorini"
RUN_DIR="Distillation/runs/student_s1_teacher_guided"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"

mkdir -p "$CHECKPOINT_DIR"

"$BIN" train \
  --filters 192 \
  --residual-blocks 6 \
  --teacher-checkpoint checkpoints/best.safetensors \
  --teacher-filters 256 \
  --teacher-residual-blocks 8 \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --iterations 100 \
  --games-per-iteration 10 \
  --mcts-simulations 200 \
  --training-steps-per-iteration 50 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --replay-buffer-size 100000 \
  --self-play-concurrency 10 \
  --self-play-batch-size 16 \
  --batch-timeout-microseconds 100 \
  --evaluation-interval 10 \
  --evaluation-games 2 \
  --checkpoint-interval 10 \
  --sample-quality-interval 5 \
  --sample-quality-sample-count 256
