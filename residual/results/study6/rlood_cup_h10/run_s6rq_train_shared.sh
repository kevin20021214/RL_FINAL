#!/usr/bin/env bash
# Study 6 far-cup training on 10 cm walls, SHARED-GPU training driver (DESIGN_rlood_cup_h10_20261218.md section 2;
# = results/study6/rlood_cup/run_s6rc_train_shared.sh with names, arms and paths changed: same launcher run_gpu_s6_shared.py, free-memory wait, mutual
# exclusion and committed-file refusal; one arm per call).
# --arm q|Lq|Fq [--seeds 1,2,3,4,5]: A<arm>1000h_s<k> (Aq1000h = A1000h recipe, ALq1000h = AL1000h, AFq1000h = AF1000h; wall
#   0.10 m and cup_x 0.91-1.05 in training; 1,000,000 steps each) for the listed k (1-5, increasing; default all 5), in seed order, each followed by
#   check_s6rq_train.py; output runs/study6/rlood_cup_h10/train/.
# --arm X --smoke: A<arm>1000h_s0 (10,240 steps; ALq / AFq hand over at 5,120) + check, output runs/study6/rlood_cup_h10/train_smoke/.
# --dry-run DIR: print the run plan against output root DIR (would run / skipped / partial stop); no git checks, no driver
#   check, no GPU.
# After every run: check_s6rq_train.py; any failure -> "; stop", exit 1, NO retry. Resumable: a run dir with complete status +
# passing check_s6rq_train.json is skipped; any other existing run dir stops. Refuses unless the design and the files below
# are tracked by git and identical to HEAD, or while another study-3..6 driver runs. Ledger results/study6/gpu_ledger_s6.jsonl
# names s6rq_<run> / s6rq_smoke_<run>; fresh Kit copy per run; 10 s smi.log.
# Usage (repo root, from a scratchpad launcher, never with this path on a live command line):
#   mkdir -p runs/study6/rlood_cup_h10/train_smoke
#   setsid nohup bash <this file> --arm q --smoke >> runs/study6/rlood_cup_h10/train_smoke/run_s6rq_train_smoke.log 2>&1 < /dev/null &
#   mkdir -p runs/study6/rlood_cup_h10/train
#   setsid nohup bash <this file> --arm q >> runs/study6/rlood_cup_h10/train/run_s6rq_train.log 2>&1 < /dev/null &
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
TRACKED=("$DESIGN" "$D/run_s6rq_train.py" "$D/check_s6rq_train.py" "$D/test_s6rq_part1.py" "$D/run_s6rq_train_shared.sh"
         "$RC/run_s6rc_train.py" "$RC/DESIGN_rlood_cup_20261217.md"
         "$GPU_LAUNCHER" "results/study6/common/GPU_SHARING_20261211.md" results/study6/highwall_train/run_s6h_train.py
         results/study6/highwall_train/check_s6h_train.py results/study6/joint_whengate/run_s6wg_train.py
         results/study6/joint_whengate/check_s6wg_train.py results/study6/train_a900/run_s6a_train.py
         results/study6/train_a900/check_s6a_train.py)
USAGE="usage: run_s6rq_train_shared.sh --arm q|Lq|Fq [--seeds <k>[,<k>...] | --smoke] [--dry-run DIR]"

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
complete() {
  [ -f "$1" ] && "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("stopped") == "complete" else 1)' "$1" 2>/dev/null
}
passed() {
  [ -f "$1" ] && "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1" 2>/dev/null
}
run() {  # $1 NAME, then extra runner args
  local NAME=$1 L=s6rq_${TAG}$1 K=cache/kit_s6rq_${TAG}$1 O=$OD/$1 waited=0
  shift 1
  if [ -e "$O" ]; then
    complete "$O/status.json" && passed "$O/check_s6rq_train.json" \
      || stop "$L: run dir $O exists without complete status + passing check_s6rq_train.json"
    say "$L: already passed; skipped"
    skipped=$((skipped + 1))
    return
  fi
  if [ $DRY -eq 1 ]; then
    say "$L: would run (--name $NAME --run_dir $O${*:+ $*})"
    n=$((n + 1))
    return
  fi
  others "$L"
  [ -e "$K" ] && stop "$L: Kit copy $K already exists"
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)" -lt "$NEED_FREE_MIB" ]; do
    if [ $((waited % 30)) -eq 0 ]; then say "$L: waiting for $NEED_FREE_MIB MiB of free GPU memory (${waited} min)"; fi
    sleep 60; waited=$((waited + 1))
  done
  mkdir -p "$K" && cp -a cache/kit/cache cache/kit/data "$K"/ || stop "$L: Kit copy $K failed"
  others "$L"
  say "$L: start ($O, $K)"
  env -u CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$GPU_LAUNCHER" "$L" -- scripts/env_sim.sh python \
    "$D/run_s6rq_train.py" --name "$NAME" --run_dir "$O" --kit "$K" "$@" > "$OD/logs/$L.out" 2>&1 \
    || stop "$L: launcher exit $? (see $O/status.json, $OD/logs/$L.out)"
  [ -d "$O" ] || stop "$L: no run dir $O"
  complete "$O/status.json" || stop "$L: status.json not complete ($O/status.json)"
  CUDA_VISIBLE_DEVICES= "$PY" "$D/check_s6rq_train.py" "$O" > "$OD/logs/${L}_check.out" 2>&1 \
    || stop "$L: health check failed ($O/check_s6rq_train.json, $OD/logs/${L}_check.out), no retry"
  passed "$O/check_s6rq_train.json" || stop "$L: check_s6rq_train.json pass != true"
  n=$((n + 1))
  say "$L: done; $(tail -n 1 "$OD/logs/${L}_check.out")"
  sleep 30
}

ARM="" SEEDS_ARG=1,2,3,4,5 SEEDS_SET=0 SMOKE=0 DRY=0 DRY_OD=""
while [ $# -gt 0 ]; do
  case "$1" in
    --arm) [ $# -ge 2 ] && [[ "$2" =~ ^[LF]?q$ ]] && [ -z "$ARM" ] || stop "$USAGE"; ARM=$2; shift 2 ;;
    --seeds) [ $# -ge 2 ] && [[ "$2" =~ ^[1-5](,[1-5])*$ ]] && [ $SEEDS_SET -eq 0 ] || stop "$USAGE"; SEEDS_ARG=$2 SEEDS_SET=1; shift 2 ;;
    --smoke) [ $SMOKE -eq 0 ] || stop "$USAGE"; SMOKE=1; shift ;;
    --dry-run) [ $# -ge 2 ] && [ $DRY -eq 0 ] || stop "$USAGE"; DRY=1 DRY_OD=$2; shift 2 ;;
    *) stop "$USAGE" ;;
  esac
done
[ -n "$ARM" ] || stop "$USAGE"
[ $SMOKE -eq 1 ] && [ $SEEDS_SET -eq 1 ] && stop "$USAGE"
IFS=, read -ra SEEDS <<< "$SEEDS_ARG"
prev=0
for k in "${SEEDS[@]}"; do
  [ "$k" -gt "$prev" ] || stop "$USAGE"
  prev=$k
done
if [ $SMOKE -eq 1 ]; then
  TAG=smoke_ OD=runs/study6/rlood_cup_h10/train_smoke
else
  TAG= OD=runs/study6/rlood_cup_h10/train
fi
[ $DRY -eq 1 ] && OD=$DRY_OD
n=0 skipped=0

if [ $DRY -eq 0 ]; then
  command -v conda >/dev/null 2>&1 || stop "conda not found in PATH"
  for f in "${TRACKED[@]}"; do
    [ -s "$f" ] || stop "missing $f"
    git ls-files --error-unmatch "$f" > /dev/null 2>&1 || stop "$f is not committed"
  done
  git diff --quiet HEAD -- "${TRACKED[@]}" || stop "a design or code file differs from HEAD (commit first)"
  say "design $DESIGN sha256 $(sha256sum "$DESIGN" | cut -d' ' -f1) (committed, HEAD $(git rev-parse --short HEAD)); arm $ARM; output $OD"
  mkdir -p "$OD/logs"
  ( while :; do { date '+%F %T'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; } >> "$OD/smi.log" 2>&1; sleep 10; done ) &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
fi

if [ $SMOKE -eq 1 ]; then
  run "A${ARM}1000h_s0" --smoke --total 10240
  say "S6RQ train smoke$([ $DRY -eq 1 ] && echo ' dry run') complete: arm $ARM, $n run, $skipped skipped; see $OD"
  exit 0
fi

for k in "${SEEDS[@]}"; do run "A${ARM}1000h_s$k"; done
say "S6RQ train$([ $DRY -eq 1 ] && echo ' dry run') complete: arm $ARM, seeds $SEEDS_ARG, $n run, $skipped skipped"
