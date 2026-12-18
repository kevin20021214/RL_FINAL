#!/usr/bin/env bash
# Study 6 far-cup training on 10 cm walls, amendment 3 (AMENDMENT_3_smoke_seed_20261218.md): run_s6rq_eval_one.sh (amendment
# 1) for the teammate's computer (amendment 2: seeds 3-5). Only change: --smoke-seed k (default 1): the smoke shard of a model
# group runs on model k (repeat 1, the same 16 calibration items), and a real evaluation of the group needs
# eval_smoke/<model>_s<k>_r1. base is unchanged (base_r1 smoke; --smoke-seed refused). Shards run through eval_s6rq_tm.py
# (eval_s6rq_one.py with the smoke seed lifted in memory). With the default every step is the one of run_s6rq_eval_one.sh.
# --group base: base_r1, base_r2. --group Aq|ALq|AFq --seeds k[,k...]: <model>_r1, <model>_r2 of each listed seed (all modes
#   of the group) -> runs/study6/rlood_cup_h10/eval/. Needs the group's smoke shard complete first, and for a model group
#   every listed model in the committed CKPT_PINS_s6rq.json. Then, only when all 32 shards are complete, the frozen
#   analyze_s6rq.py (else the line says how many shards are still missing). Final line "S6RQ eval-one complete: ...".
# --group X --smoke [--smoke-seed k]: the group's smoke shard (base_r1, or seed k r1) on the first 16 items of
#   calib_dev_h160.json -> runs/study6/rlood_cup_h10/eval_smoke/, then the smoke structure check (eval_s6rq_tm.py
#   --analyze-smoke); final line "S6RQ eval-one smoke complete: ...".
# --dry-run DIR: plan against DIR/eval or DIR/eval_smoke (smoke precondition read from DIR/eval_smoke); pins checked against
#   $S6RQ_DRY_PINS (default the real pins file); no git checks, no GPU.
# Usage (teammate, repo root, from a launcher script, never with this path on a live command line):
#   setsid nohup bash <this file> --group Aq --smoke --smoke-seed 3 >> runs/study6/rlood_cup_h10/eval_smoke/run_s6rq_eval_tm_smoke.log 2>&1 < /dev/null &
#   setsid nohup bash <this file> --group Aq --seeds 3 --smoke-seed 3 >> runs/study6/rlood_cup_h10/eval/run_s6rq_eval_tm.log 2>&1 < /dev/null &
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
D=results/study6/rlood_cup_h10
RC=results/study6/rlood_cup
DESIGN=$D/DESIGN_rlood_cup_h10_20261218.md
AMEND=$D/AMENDMENT_3_smoke_seed_20261218.md
USAGE="usage: run_s6rq_eval_tm.sh --group base|Aq|ALq|AFq [--seeds <k>[,<k>...] | --smoke] [--smoke-seed <k>] [--dry-run DIR]"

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
    Aq) echo 3 ;;
    ALq|AFq) echo 4 ;;
  esac
}
gpu_run() {  # $1 ledger name, $2 Kit copy, $3 log file, then eval_s6rq.py args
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
    "$D/eval_s6rq_tm.py" --smoke-seed "$SMOKE_SEED" "$@" --kit "$K" > "$LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] || stop "$L: launcher exit rc=$rc (see $LOG)"
}
sname() {  # $1 group, $2 seed -> shard folder name without _r<r>
  if [ "$1" = base ]; then echo base; else echo "${PREFIX[$1]}_s$2"; fi
}
shard() {  # $1 group, $2 seed, $3 repeat
  local G=$1 K=$2 R=$3 L O ARGS
  if [ "$G" = base ]; then L="s6rq_eval_${TAG}base_r$R"; else L="s6rq_eval_${TAG}${G}_s${K}_r$R"; fi
  O="$OD/$(sname "$G" "$K")_r$R"
  ARGS="--group $G --seed $K --rep $R"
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

declare -A PREFIX=([Aq]=Aq1000h [ALq]=ALq1000h [AFq]=AFq1000h)
GROUP="" SEEDS_ARG="" SMOKE=0 DRY=0 DRY_OD="" TAG="" SMOKE_SEED=1 SS_SET=0
while [ $# -gt 0 ]; do
  case "$1" in
    --group) [ $# -ge 2 ] && [[ "$2" =~ ^(base|Aq|ALq|AFq)$ ]] && [ -z "$GROUP" ] || stop "$USAGE"; GROUP=$2; shift 2 ;;
    --seeds) [ $# -ge 2 ] && [[ "$2" =~ ^[1-5](,[1-5])*$ ]] && [ -z "$SEEDS_ARG" ] || stop "$USAGE"; SEEDS_ARG=$2; shift 2 ;;
    --smoke) [ $SMOKE -eq 0 ] || stop "$USAGE"; SMOKE=1; shift ;;
    --smoke-seed) [ $# -ge 2 ] && [[ "$2" =~ ^[1-5]$ ]] && [ $SS_SET -eq 0 ] || stop "$USAGE"; SMOKE_SEED=$2 SS_SET=1; shift 2 ;;
    --dry-run) [ $# -ge 2 ] && [ $DRY -eq 0 ] || stop "$USAGE"; DRY=1 DRY_OD=$2; shift 2 ;;
    *) stop "$USAGE" ;;
  esac
done
[ -n "$GROUP" ] || stop "$USAGE"
[ "$GROUP" = base ] && [ $SS_SET -eq 1 ] && stop "$USAGE (--smoke-seed only for a model group)"
if [ "$GROUP" = base ] || [ $SMOKE -eq 1 ]; then
  [ -z "$SEEDS_ARG" ] || stop "$USAGE (--seeds only for a model group, not with --smoke)"
  SEEDS=("$SMOKE_SEED")
  [ "$GROUP" = base ] && SEEDS=(1)
else
  [ -n "$SEEDS_ARG" ] || stop "$USAGE (a model group needs --seeds)"
  IFS=, read -ra SEEDS <<< "$SEEDS_ARG"
  prev=0
  for k in "${SEEDS[@]}"; do
    [ "$k" -gt "$prev" ] || stop "$USAGE (seeds increasing)"
    prev=$k
  done
fi
RR=runs/study6/rlood_cup_h10
PINS=$D/CKPT_PINS_s6rq.json
if [ $DRY -eq 1 ]; then
  RR=$DRY_OD
  PINS=${S6RQ_DRY_PINS:-$PINS}
fi
SOD=$RR/eval_smoke
if [ $SMOKE -eq 1 ]; then
  TAG=smoke_ OD=$SOD
else
  OD=$RR/eval
fi
n=0 skipped=0

if [ $DRY -eq 0 ]; then
  TRACKED=("$DESIGN" "$AMEND" "$D/AMENDMENT_1_order_20261218.md" "$D/AMENDMENT_2_split_20261218.md" "$D/eval_s6rq_tm.py"
           "$D/run_s6rq_eval_tm.sh" "$D/test_s6rq_amend3.py" "$D/eval_s6rq.py" "$D/eval_s6rq_one.py" "$D/pin_one_s6rq.py" "$D/pin_ckpts_s6rq.py"
           "$D/make_items_s6rq.py" "$D/analyze_s6rq.py" "$D/test_s6rq.py" "$D/test_s6rq_amend1.py" "$D/run_s6rq_eval_shared.sh"
           "$D/run_s6rq_eval_one.sh" "$D/run_s6rq_train.py" "$RC/eval_s6rc.py" "$RC/make_items_s6rc.py" "$RC/analyze_s6rc.py"
           "$RC/run_s6rc_train.py" "$RC/DESIGN_rlood_cup_20261217.md" "$GPU_LAUNCHER" "results/study6/common/GPU_SHARING_20261211.md"
           results/study6/joint_resoff/eval_s6ro.py results/study6/joint_whengate/eval_s6wg.py
           results/study6/joint_whengate/run_s6wg_train.py results/study6/joint_whengate/analyze_s6wg.py
           results/study6/joint_whengate/CKPT_PINS_s6wg_L.json results/study6/joint_traingate/analyze_s6tg.py
           results/study6/joint_traingate/eval_s6tg.py results/study6/joint_gate/eval_s6j.py results/study6/joint_gate/analyze_s6j.py
           results/study6/gate_redesign/analyze_s6g.py results/study6/highwall_eval/analyze_s6h.py
           results/study6/highwall_eval/eval_s6h_test.py results/study6/highwall_eval/CKPT_PINS.json
           results/study6/highwall_eval/pin_ckpts_s6h.py
           results/study6/fixed_wall/eval_s6f.py results/study6/fixed_wall/analyze_s6f.py results/study6/fixed_wall/make_test_s6f.py
           results/study6/blind_test/eval_s6t.py results/study6/conds/conds_s6.py)
  [ $SMOKE -eq 0 ] && TRACKED+=("$D/conds/rlood_h10_n240.json" "$D/conds/rlood_h10_sha256.json" "$D/conds/rlood_h10_freeze_summary.json")
  [ "$GROUP" != base ] && TRACKED+=("$PINS")
  command -v conda >/dev/null 2>&1 || stop "conda not found in PATH"
  for f in "${TRACKED[@]}"; do
    [ -s "$f" ] || stop "missing $f"
    git ls-files --error-unmatch "$f" > /dev/null 2>&1 || stop "$f is not committed"
  done
  git diff --quiet HEAD -- "${TRACKED[@]}" || stop "a design, item, pin or code file differs from HEAD (commit first)"
fi
if [ "$GROUP" != base ]; then
  NAMES=()
  for k in "${SEEDS[@]}"; do NAMES+=("$(sname "$GROUP" "$k")"); done
  [ -s "$PINS" ] || stop "no pins file $PINS (pin_one_s6rq.py, then commit)"
  P=$(CUDA_VISIBLE_DEVICES= "$PY" "$D/eval_s6rq_one.py" --check-pins "$PINS" "${NAMES[@]}" 2>&1) \
    || stop "pins: ${NAMES[*]} not all pinned or $PINS refused: ${P##*$'\n'}"
  say "$P"
fi
if [ $SMOKE -eq 0 ]; then
  SM="$SOD/$(sname "$GROUP" "$SMOKE_SEED")_r1"
  shard_done "$SM" "$(nmodes "$GROUP")" || stop "the $GROUP smoke shard $SM is not complete (run --group $GROUP --smoke$([ "$GROUP" != base ] && echo " --smoke-seed $SMOKE_SEED") first)"
fi
if [ $DRY -eq 0 ]; then
  say "design $DESIGN sha256 $(sha256sum "$DESIGN" | cut -d' ' -f1), amendment $AMEND sha256 $(sha256sum "$AMEND" | cut -d' ' -f1) (committed, HEAD $(git rev-parse --short HEAD)), group $GROUP, seeds ${SEEDS[*]}, output $OD"
  mkdir -p "$OD/logs"
  ( while :; do { date '+%F %T'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; } >> "$OD/smi.log" 2>&1; sleep 10; done ) &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
fi

for K in "${SEEDS[@]}"; do
  for R in 1 2; do
    [ $SMOKE -eq 1 ] && [ $R -eq 2 ] && continue
    shard "$GROUP" "$K" "$R"
  done
done

if [ $DRY -eq 1 ]; then
  say "S6RQ eval-one$([ $SMOKE -eq 1 ] && echo ' smoke') dry run: group $GROUP, seeds ${SEEDS[*]}, $n would run, $skipped skipped"
  exit 0
fi
if [ $SMOKE -eq 1 ]; then
  A=$(CUDA_VISIBLE_DEVICES= "$PY" "$D/eval_s6rq_tm.py" --smoke-seed "$SMOKE_SEED" --analyze-smoke 2>&1) || stop "analyze_s6rq --smoke failed: ${A##*$'\n'}"
  say "$A"
  say "S6RQ eval-one smoke complete: group $GROUP, seed ${SEEDS[0]} r1 on 16 calibration items; $n shards run, $skipped skipped; see $OD"
  exit 0
fi
MISS=$(CUDA_VISIBLE_DEVICES= "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import analyze_s6rq as A; A.EQ.install(); print(len(A.missing()))' "$D" 2>&1) \
  || stop "counting missing shards failed: ${MISS##*$'\n'}"
if [ "$MISS" = 0 ]; then
  CUDA_VISIBLE_DEVICES= "$PY" "$D/analyze_s6rq.py" > "$OD/logs/analyze_s6rq.out" 2>&1 || stop "analyze_s6rq.py failed (see $OD/logs/analyze_s6rq.out)"
  say "$(tail -n 1 "$OD/logs/analyze_s6rq.out")"
  AN="analysis written"
else
  AN="analysis waits ($MISS of 32 shards missing)"
fi
say "S6RQ eval-one complete: group $GROUP, seeds ${SEEDS[*]} ($n run, $skipped skipped); $AN"
