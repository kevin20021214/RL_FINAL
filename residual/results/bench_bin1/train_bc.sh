#!/usr/bin/env bash
# BC SmolVLA on all 3,629 SO-101 Bench simulation episodes. usage (residual/): results/bench_bin1/train_bc.sh <nvidia-smi GPU> <output_dir> [extra args]
# T1's recipe (large_files/checkpoints/smolvla_weak_n10_study2/train_config.json): smolvla_base, action expert only, lr 1e-4, warm-up 1k, cosine decay
# 30k, seed 42, wrist -> camera1, scene camera -> camera2. Changed for 2.0 M frames instead of 10 episodes: batch 64 (32), 30k steps (10k).
# No network upload: push_to_hub, wandb and save_checkpoint_to_hub are off.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1 out=$2; shift 2
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
D=$MAIN/large_files/so101_bench
export T1RL_VLA_VENV=$MAIN/.venv/vla_train OMP_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
VLM=$(ls -d "$MAIN"/large_files/hf_cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b*)
last=$out/checkpoints/last/pretrained_model/train_config.json
if [ -f "$last" ]; then  # killed after a checkpoint: continue (model, optimiser, schedule, data order) from it
  exec scripts/env_vla.sh python results/bench_bin1/train_bc.py --config_path="$last" --resume=true --output_dir="$out" "$@"
fi
exec scripts/env_vla.sh python results/bench_bin1/train_bc.py \
  --policy.path="${BC_FROM:-$D/smolvla_base}" --policy.push_to_hub=false --policy.device=cuda --policy.vlm_model_name="$VLM" \
  --dataset.repo_id=local/so101_bench_sim --dataset.root="$D/dataset" --dataset.video_backend=pyav --dataset.return_uint8=true \
  --rename_map='{"observation.images.wrist": "observation.images.camera1", "observation.images.overhead": "observation.images.camera2"}' \
  --batch_size=64 --steps=30000 --save_freq=5000 --log_freq=100 --env_eval_freq=0 --seed=42 --num_workers=10 --prefetch_factor=2 \
  --wandb.enable=false --output_dir="$out" --job_name=bench_bin1_bc "$@"
