#!/usr/bin/env bash
# Study 6 RL-unseen cup positions, SHARED-GPU evaluation driver (DESIGN_rlood_cup_20261217.md section 4; adapted from
# results/study6/joint_whengate/run_s6wg_eval_shared.sh). Runs after the items are frozen and committed
# (run_s6rc_items_shared.sh) and, for the new groups, after both arms' training and the committed CKPT_PINS_s6rc.json.
# --group base|Ao|ALo|A|AL|all [--on-only]: GPU shards, one Isaac process each (eval_s6rc.py), on the 240 new items:
#   base: base_r1, base_r2 (the frozen VLA, zero noise, zero residual); a model group: models 1..5 x repeats 1..2
#   -> runs/study6/rlood_cup/eval/<model>_r<r>; all = base, Ao, ALo, A, AL in this order. --on-only: the control groups A / AL
#   with mode always_on only (reviewer decision D1 of the design). Then CPU analyze_s6rc.py (writes only when every shard of
#   the full plan is complete; otherwise it names the missing shards); final line "S6RC eval complete: ...".
# --group base|A|AL|Ao|ALo|all --smoke: seed 1 r1 on the first 16 items of calib_dev_h160.json -> runs/study6/rlood_cup/
#   eval_smoke/ (all = base, A, AL: the new models may not exist yet), then analyze_s6rc.py --smoke; final line
#   "S6RC eval smoke complete: ...".
# --dry-run DIR: print the shard plan against output root DIR (would run / skipped / partial stop); no checks, no GPU.
# Resumable: a complete shard (status complete, every termination_mismatch 0, the expected number of modes) is skipped; any
# other existing shard dir is a hard stop. No auto-retry. Launcher run_gpu_s6_shared.py (ledger names
# s6rc_eval_[smoke_]<group>_s<k>_r<r>, s6rc_eval_[smoke_]base_r<r>; Kit copies cache/kit_<ledger name>), wait for free GPU
# memory, refuse while another study-3..6 driver runs. Refuses unless the design, the item file + index, the pins files the
# groups need, every code file of this folder and the frozen evaluators / analysers it wraps are tracked by git and == HEAD.
# Usage (repo root, from a scratchpad launcher, never with this path on a live command line):
#   mkdir -p runs/study6/rlood_cup/eval_smoke
#   setsid nohup bash <this file> --group all --smoke >> runs/study6/rlood_cup/eval_smoke/run_s6rc_eval_smoke.log 2>&1 < /dev/null &
#   mkdir -p runs/study6/rlood_cup/eval
#   setsid nohup bash <this file> --group all >> runs/study6/rlood_cup/eval/run_s6rc_eval.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1  # repo root = residual/
export PATH="${CONDA_BIN:+$CONDA_BIN:}$PATH"  # CONDA_BIN: optional folder that holds conda
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset CUDA_VISIBLE_DEVICES
PY=${PY:?"set PY to the python of the lerobot_so101 conda env (README_teammate.md)"}
GPU_LAUNCHER=results/study6/common/run_gpu_s6_shared.py
NEED_FREE_MIB=14000  # one job peaks at about 11.4 GiB (smi.log of the smokes and of train_a900)
DRIVERS='results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\.sh'
D=results/study6/rlood_cup
DESIGN=$D/DESIGN_rlood_cup_20261217.md
USAGE="usage: run_s6rc_eval_shared.sh --group base|Ao|ALo|A|AL|all [--on-only] [--smoke] [--dry-run DIR]"

say() { echo "$(date '+%F %T') $*"; }
stop() { say "$*; stop"; exit 1; }
others() {
  local p pp q=""
  for p in $(pgrep -f "$DRIVERS" || true); do
    [ "$p" = "$$" ] || [ "$p" = "$BASHPID" ] || [ "$p" = "$PPID" ] && continue
    pp=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    [ -z "$pp" ] && continue
    [ "$pp" = "$$" ] || [ "$pp" = "$BASHPID" ] && continue
    q="$q $p"
  done
  [ -z "$q" ] || stop "$1: another study-3/4/5/6 driver is running (pids$q)"
}
shard_done() {  # $1 dir, $2 expected number of modes / evaluations: status complete, every termination_mismatch 0
  [ -f "$1/status.json" ] && "$PY" -c 'import json, sys
d = json.load(open(sys.argv[1])); e = d.get("modes", []) + d.get("evaluations", [])
sys.exit(0 if d.get("stopped") == "complete" and d.get("termination_mismatch") == 0 and len(e) == int(sys.argv[2]) and all(x["termination_mismatch"] == 0 for x in e) else 1)' "$1/status.json" "$2" 2>/dev/null
}
nmodes() {  # $1 group
  case "$1" in
    base) echo 1 ;;
    Ao) echo 3 ;;
    ALo) echo 4 ;;
    A) [ $ON_ONLY -eq 1 ] && echo 1 || echo 3 ;;
    AL) [ $ON_ONLY -eq 1 ] && echo 1 || echo 4 ;;
  esac
}
gpu_run() {  # $1 ledger name, $2 Kit copy, $3 log file, then eval_s6rc.py args
  local L=$1 K=$2 LOG=$3 waited=0 rc
  shift 3
  others "$L"
  [ -e "$K" ] && stop "$L: Kit copy $K already exists"
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)" -lt "$NEED_FREE_MIB" ]; do
    if [ $((waited % 30)) -eq 0 ]; then say "$L: waiting for $NEED_FREE_MIB MiB of free GPU memory (${waited} min)"; fi
    sleep 60; waited=$((waited + 1))
  done
  mkdir -p "$K" && cp -a cache/kit/cache cache/kit/data "$K"/
  rc=$?
  [ $rc -eq 0 ] || stop "$L: Kit copy $K failed (rc=$rc)"
  others "$L"
  say "$L: start ($K)"
  env -u CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$GPU_LAUNCHER" "$L" -- scripts/env_sim.sh python \
    "$D/eval_s6rc.py" "$@" --kit "$K" > "$LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] || stop "$L: launcher exit rc=$rc (see $LOG)"
}
shard() {  # $1 group, $2 seed, $3 repeat
  local G=$1 K=$2 R=$3 L O ARGS NM
  if [ "$G" = base ]; then NM=base L="s6rc_eval_${TAG}base_r$R"; else NM="${PREFIX[$G]}_s$K" L="s6rc_eval_${TAG}${G}_s${K}_r$R"; fi
  O="$OD/${NM}_r$R"
  ARGS="--group $G --seed $K --rep $R"
  [ $ON_ONLY -eq 1 ] && [ "$G" = A -o "$G" = AL ] && ARGS="$ARGS --on-only"
  [ $SMOKE -eq 1 ] && ARGS="$ARGS --smoke"
  if [ -e "$O" ]; then
    shard_done "$O" "$(nmodes "$G")" || stop "$L: shard dir $O exists without complete status + mismatch 0 + $(nmodes "$G") modes (partial shard hard stop)"
    say "$L: already complete; skipped"
    skipped=$((skipped + 1))
    return
  fi
  if [ $DRY -eq 1 ]; then
    say "$L: would run ($ARGS)"
    n=$((n + 1))
    return
  fi
  # shellcheck disable=SC2086
  gpu_run "$L" "cache/kit_$L" "$OD/logs/$L.out" $ARGS
  shard_done "$O" "$(nmodes "$G")" || stop "$L: status.json not complete, mismatch != 0 or modes != $(nmodes "$G") ($O/status.json)"
  n=$((n + 1))
  say "$L: done"
  sleep 15
}

declare -A PREFIX=([Ao]=Ao1000h [ALo]=ALo1000h [A]=A1000h [AL]=AL1000h)
GROUP="" ON_ONLY=0 SMOKE=0 DRY=0 DRY_OD="" TAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --group) [ $# -ge 2 ] && [[ "$2" =~ ^(base|Ao|ALo|A|AL|all)$ ]] && [ -z "$GROUP" ] || stop "$USAGE"; GROUP=$2; shift 2 ;;
    --on-only) [ $ON_ONLY -eq 0 ] || stop "$USAGE"; ON_ONLY=1; shift ;;
    --smoke) [ $SMOKE -eq 0 ] || stop "$USAGE"; SMOKE=1; shift ;;
    --dry-run) [ $# -ge 2 ] && [ $DRY -eq 0 ] || stop "$USAGE"; DRY=1 DRY_OD=$2; shift 2 ;;
    *) stop "$USAGE" ;;
  esac
done
[ -n "$GROUP" ] || stop "$USAGE"
if [ "$GROUP" = all ]; then
  [ $SMOKE -eq 1 ] && GROUPS_RUN=(base A AL) || GROUPS_RUN=(base Ao ALo A AL)
else
  GROUPS_RUN=("$GROUP")
fi
[ $ON_ONLY -eq 1 ] && [[ ! " ${GROUPS_RUN[*]} " =~ \ (A|AL)\  ]] && stop "--on-only needs group A, AL or all; $USAGE"
if [ $SMOKE -eq 1 ]; then
  TAG=smoke_ OD=runs/study6/rlood_cup/eval_smoke
else
  OD=runs/study6/rlood_cup/eval
fi
[ $DRY -eq 1 ] && OD=$DRY_OD
n=0 skipped=0

if [ $DRY -eq 0 ]; then
  TRACKED=("$DESIGN" "$D/eval_s6rc.py" "$D/make_items_s6rc.py" "$D/analyze_s6rc.py" "$D/test_s6rc.py" "$D/run_s6rc_eval_shared.sh"
           "$D/run_s6rc_train.py" "$GPU_LAUNCHER" "results/study6/common/GPU_SHARING_20261211.md"
           results/study6/joint_resoff/eval_s6ro.py results/study6/joint_whengate/eval_s6wg.py
           results/study6/joint_whengate/run_s6wg_train.py results/study6/joint_whengate/analyze_s6wg.py
           results/study6/joint_whengate/CKPT_PINS_s6wg_L.json results/study6/joint_traingate/analyze_s6tg.py
           results/study6/joint_traingate/eval_s6tg.py results/study6/joint_gate/eval_s6j.py results/study6/joint_gate/analyze_s6j.py
           results/study6/gate_redesign/analyze_s6g.py results/study6/highwall_eval/analyze_s6h.py
           results/study6/highwall_eval/eval_s6h_test.py results/study6/highwall_eval/CKPT_PINS.json
           results/study6/fixed_wall/eval_s6f.py results/study6/fixed_wall/analyze_s6f.py results/study6/fixed_wall/make_test_s6f.py
           results/study6/blind_test/eval_s6t.py results/study6/conds/conds_s6.py)
  [ $SMOKE -eq 0 ] && TRACKED+=("$D/conds/rlood_cup_n240.json" "$D/conds/rlood_cup_sha256.json")
  [[ " ${GROUPS_RUN[*]} " =~ \ (Ao|ALo)\  ]] && TRACKED+=("$D/CKPT_PINS_s6rc.json")
  command -v conda >/dev/null 2>&1 || stop "conda not found in PATH"
  for f in "${TRACKED[@]}"; do
    [ -s "$f" ] || stop "missing $f"
    git ls-files --error-unmatch "$f" > /dev/null 2>&1 || stop "$f is not committed"
  done
  git diff --quiet HEAD -- "${TRACKED[@]}" || stop "a design, item, pin or code file differs from HEAD (commit first)"
  say "design $DESIGN sha256 $(sha256sum "$DESIGN" | cut -d' ' -f1) (committed, HEAD $(git rev-parse --short HEAD)), groups ${GROUPS_RUN[*]}, on-only $ON_ONLY, output $OD"
  mkdir -p "$OD/logs"
  ( while :; do { date '+%F %T'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; } >> "$OD/smi.log" 2>&1; sleep 10; done ) &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
fi

for G in "${GROUPS_RUN[@]}"; do
  if [ "$G" = base ]; then
    for R in 1 2; do [ $SMOKE -eq 1 ] && [ $R -eq 2 ] && continue; shard base 1 "$R"; done
  elif [ $SMOKE -eq 1 ]; then
    shard "$G" 1 1
  else
    for K in 1 2 3 4 5; do for R in 1 2; do shard "$G" "$K" "$R"; done; done
  fi
done

if [ $DRY -eq 1 ]; then
  say "S6RC eval$([ $SMOKE -eq 1 ] && echo ' smoke') dry run: groups ${GROUPS_RUN[*]}, $n would run, $skipped skipped"
  exit 0
fi
if [ $SMOKE -eq 1 ]; then
  A=$(CUDA_VISIBLE_DEVICES= "$PY" "$D/analyze_s6rc.py" --smoke 2>&1) || stop "analyze_s6rc.py --smoke failed: ${A##*$'\n'}"
  say "$A"
  say "S6RC eval smoke complete: groups ${GROUPS_RUN[*]}, seed 1 r1 on 16 calibration items; $n shards run, $skipped skipped; see $OD"
  exit 0
fi
CUDA_VISIBLE_DEVICES= "$PY" "$D/analyze_s6rc.py" > "$OD/logs/analyze_s6rc.out" 2>&1
rc=$?
[ $rc -eq 0 ] || [ $rc -eq 2 ] || stop "analyze_s6rc.py exit rc=$rc (see $OD/logs/analyze_s6rc.out)"
say "$(tail -n 1 "$OD/logs/analyze_s6rc.out")"
say "S6RC eval complete: groups ${GROUPS_RUN[*]} ($n run, $skipped skipped); analysis $([ $rc -eq 0 ] && echo written || echo 'waits for the other shards')"
