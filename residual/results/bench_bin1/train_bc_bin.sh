#!/usr/bin/env bash
# The plan's fallback when the 30k checkpoint is below 15 % on dev: 10k more steps from it on the 1,892 bin-family episodes (bin, named_bin) only. Same recipe and a fresh
# schedule (LeRobot scales warm-up and cosine decay to the 10k steps). usage (residual/): results/bench_bin1/train_bc_bin.sh <nvidia-smi GPU> <output_dir> [extra]
set -euo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
EP=$(python3 -c "
import json
L = [json.loads(x) for x in open('$MAIN/large_files/so101_bench/dataset/meta/episode_layouts.jsonl')]
print([i for i, r in enumerate(L) if r['task_family'] in ('bin', 'named_bin')])" | tr -d ' ')
export BC_FROM=${BC_FROM:-$PWD/runs/bench_bin1/bc/checkpoints/030000/pretrained_model}
exec results/bench_bin1/train_bc.sh "$1" "$2" --steps=10000 --save_freq=2500 --job_name=bench_bin1_bc_bin --dataset.episodes="$EP" "${@:3}"
