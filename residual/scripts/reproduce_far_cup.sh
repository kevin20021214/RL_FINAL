#!/usr/bin/env bash
# RL on far cups only (cup_x 0.91-1.05 m), all walls 10 cm: training, tests on 120 near and 120 far cups, and the comparison.
#   Models, 1,000,000 steps and seeds 1-5 each: Aq = residual always on, ALq = DCP-LCB gate in training, AFq = QADV-floor gate in training.
# Usage: residual/scripts/reproduce_far_cup.sh      A step whose output exists is skipped; delete the folder of a step that failed.
#   Only some models: MODELS=Aq SEEDS="1 2" residual/scripts/reproduce_far_cup.sh
# Time on one RTX 5090: about 2 h for each of the 15 models.
# Before the first run: residual/README.md, "What you must add for the cup task" and "RL on far cups only".
set -euo pipefail
cd "$(dirname "$0")/.."
unset CUDA_VISIBLE_DEVICES
: "${SO101_URDF:?set SO101_URDF to the absolute path of so101_new_calib.urdf}"
D=results/study6/rlood_cup_h10 O=runs/study6/rlood_cup_h10
cpu() { CUDA_VISIBLE_DEVICES= scripts/env_vla.sh python "$D/$1" "${@:2}"; }
sim() {  # $1 = name of the output; every Isaac Sim process gets its own copy of the Kit cache
  local K=cache/kit_far_cup_$1
  mkdir -p cache/kit/{cache,data} "$K"
  cp -a cache/kit/{cache,data} "$K"/
  scripts/env_sim.sh python "$D/$2" "${@:3}" --kit "$K"
}
step() { [ -e "$1" ] || { echo "== $1"; "${@:2}"; }; }

for r in 1 2; do step $O/eval/base_r$r sim base_r$r eval_s6rq.py --group base --seed 1 --rep $r; done  # SmolVLA alone
for m in ${MODELS:-Aq ALq AFq}; do
  for s in ${SEEDS:-1 2 3 4 5}; do
    n=${m}1000h_s$s
    step $O/train/$n sim $n run_s6rq_train.py --name $n --run_dir $O/train/$n
    step $O/train/$n/check_s6rq_train.json cpu check_s6rq_train.py $O/train/$n
    cpu pin_one_s6rq.py --group $m --seed $s  # records the sha256 of the checkpoint that the tests load
    for r in 1 2; do step $O/eval/${n}_r$r sim ${n}_r$r eval_s6rq.py --group $m --seed $s --rep $r; done
  done
done
cpu analyze_s6rq.py  # writes the comparison only if all 15 models are tested
