#!/usr/bin/env bash
# Critic gate on SO-101 Bench, from the demonstrations to the table of success rates.
#   SmolVLA (trained on the benchmark's demonstrations, then frozen) -> RL on one object that no demonstration shows (purple toothbrush) ->
#   test with the gate on that object and on 16 objects that SmolVLA knows and RL never saw.
# Usage: residual/scripts/reproduce_bench_gate.sh      A step whose output folder exists is skipped; delete the folder of a step that failed.
#   TRAIN_GATES="mean lcb"   also trains and tests 5 models with each gate in training (about one day more)
#   SEEDS="1 2"              only these seeds
# Times on one RTX 5090 (32 GB): about one day (SmolVLA 4 h, preparation 4 h, each of the 5 RL seeds 3 to 4 h with its tests).
#
# Before the first run (paths from the root of the repository):
#   conda environments: env_isaaclab (Isaac Sim 5.1, Isaac Lab 2.3), lerobot_so101 (LeRobot 0.6.0 with SmolVLA)
#   L=large_files/so101_bench
#   git clone https://github.com/5hadytru/so101_bench $L/repo && git -C $L/repo checkout 470e09e2b66658049e1248378f20ce39bd134ad6
#   git -C $L/repo apply "$PWD/residual/results/bench_bin1/port62.patch" && python $L/repo/scripts/download_assets.py
#   hf download 5hadytru/so101_bench_sim --repo-type dataset --local-dir $L/dataset
#   hf download lerobot/smolvla_base --local-dir $L/smolvla_base
#   HF_HOME=large_files/hf_cache hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 7b375e1b73b11138ff12fe22c8f2822d8fe03467 --exclude "onnx/*"
#   V=large_files/hf_cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct; mkdir -p $V/refs; printf 7b375e1b73b11138ff12fe22c8f2822d8fe03467 > $V/refs/main
set -euo pipefail
cd "$(dirname "$0")/.."
unset CUDA_VISIBLE_DEVICES
export T1RL_HF_HOME="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/large_files/hf_cache"
R=results B=runs/bench_bin1 U=runs/bench_bin1/toothbrush SEEDS="${SEEDS:-1 2 3 4 5}"
sim() { scripts/env_sim.sh python "$@"; }
vla() { scripts/env_vla.sh python "$@"; }
toothbrush() { BIN1_OBJECT="purple toothbrush" "$@"; }  # every env holds the toothbrush; without it, env i holds object i of the 16
step() { [ -e "$1" ] || { echo "== $1"; "${@:2}"; }; }

# 1. SmolVLA: training on the 3,629 demonstrations, choice of the checkpoint, its own success rates, the camera feature of stage 1
step $B/bc/checkpoints/030000 $R/bench_bin1/train_bc.sh 0 $B/bc
step $B/base/dev_030000 sim $R/bench_bin1/run_bin1.py base --ckpt $B/bc/checkpoints/030000/pretrained_model --set dev --out $B/base/dev_030000
step $R/bench_bin1/base.json vla $R/bench_bin1/select_base.py $B/base/dev_030000
CK=$(python3 -c 'import json; print(json.load(open("results/bench_bin1/base.json"))["checkpoint"])')
step $B/base/test sim $R/bench_bin1/run_bin1.py base --ckpt "$CK" --set test --out $B/base/test
step $U/base_test toothbrush sim $R/bench_bin1/run_bin1.py base --ckpt "$CK" --set test --out $U/base_test
step $B/base/probe sim $R/bench_bin1/run_bin1.py base --ckpt "$CK" --set probe --record --out $B/base/probe
step $R/bench_bin1/attn_query_bin1.npy vla $R/bench_bin1/fit_features.py $B/base/probe

# 2. RL on the toothbrush. Stage 1 gives the first replay buffer; the pose head and the taught actor are made once and shared by all seeds
step $U/joint2_s1 toothbrush sim $R/bench_joint2/run_joint2.py --seed 1 --run_dir $U/joint2_s1 --total 200000
step $U/teacher toothbrush sim $R/bench_joint3/probe_teacher.py --out $U/teacher
step $U/pictures toothbrush sim $R/bench_joint3/collect_pose.py --out $U/pictures
step $U/pose_head.pt sim $R/bench_joint3/pose_head.py --data $U/pictures/rows --rollouts $U/teacher/rows --out $U/pose_head.pt
step $U/taught.pt sim $R/bench_joint3/teach.py --out $U/taught.pt
models() {  # FOLDER, gate in training, gates in the test: stage 2 and its tests, 128 placements per group
  for s in $SEEDS; do
    step $1/joint3_s$s toothbrush sim $R/bench_joint3/run_joint3.py --gate $2 --seed $s --run_dir $1/joint3_s$s --total 300000 \
      --head $U/pose_head.pt --taught $U/taught.pt --prior $U/joint2_s1
    step $1/gate/new_s$s toothbrush sim $R/bench_gate/run_gate.py --run_dir $1/joint3_s$s --out $1/gate/new_s$s --gates $3
    step $1/gate/known_s$s sim $R/bench_gate/run_gate.py --run_dir $1/joint3_s$s --out $1/gate/known_s$s --gates $3
  done
}
models $U none always,lcb,mean

# 3. Optional: the gate in training as well. Each model is tested without a gate and with its own gate
G=
for g in ${TRAIN_GATES:-}; do
  if [ "$g" = qadv ]; then g=mean; fi
  models $U/train_$g $g always,$g
  G="$G $U/train_$g"
done

# 4. The table
sim $R/bench_gate/analyze_gate.py $U $G
