#!/usr/bin/env bash
# Study 6 high-wall evaluation driver (DESIGN_highwall_eval_20261211.md sections 4-6). Runs after the training and after the
# reviewer committed results/study6/highwall_eval/CKPT_PINS.json (pin_ckpts_s6h.py).
# Real run (no arguments): 40 GPU shards, one Isaac process each (eval_s6h_test.py), in order
#   J  A1000h_s1..5 @ 600k, 900k, 1,000k (deterministic)                      -> runs/study6/highwall_eval/test/A1000h_s<k>
#   D  Dh_s1..5 @300k, always_on + lcb05                                       -> .../Dh_s<k>
#   CD Ch_s1..5 + Dlcb05h_s1..5 @300k, always_on + lcb05                       -> .../CDh_s<k>
#   JG A1000h_s<k> @1,000k evaluation gate: det k 1..5 x r 1..2, stoch k 1..5 x r 1..3 -> .../JG/<block>/A900_s<k>_r<r>
#      (after each det r=1 shard: its always_on count vs the J shard's 1,000k count of the same model, |diff| > 24 -> stop)
#   then CPU analyze_s6h.py -> runs/study6/highwall_eval/analysis_s6h.json + report_s6h_fragment.md; final line "S6H test complete: ..."
# Smoke (--smoke): seed 1, one shard per path (J, D, CD, JG det r1, JG stoch r1) on the first 16 items of calib_dev_h160.json
#   -> runs/study6/highwall_eval_smoke/; final line "S6H test smoke complete: ...".
# --dry-run DIR [--smoke]: print the shard plan against output root DIR (would run / skipped / partial stop); no checks, no GPU.
# Resumable: a complete shard (status complete, every termination_mismatch 0, the expected number of evaluations / modes) is
# skipped; a partial dir is a hard stop. No auto-retry. GPU discipline as run_s6j_gate.sh: run_gpu_s6.py (exclusive,
# RustDesk-only exemption), wait for a free GPU, refuse while another study-3..6 driver runs. Refuses unless the DESIGN,
# CKPT_PINS.json, every code file of this folder and the frozen evaluators it wraps are tracked by git and == HEAD.
# Usage (repo root):
#   mkdir -p runs/study6/highwall_eval_smoke
#   setsid nohup bash results/study6/highwall_eval/run_s6h_test.sh --smoke >> runs/study6/highwall_eval_smoke/run_s6h_test_smoke.log 2>&1 < /dev/null &
#   mkdir -p runs/study6/highwall_eval/test
#   setsid nohup bash results/study6/highwall_eval/run_s6h_test.sh >> runs/study6/highwall_eval/test/run_s6h_test.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1  # repo root = residual/
export PATH="${CONDA_BIN:+$CONDA_BIN:}$PATH"  # CONDA_BIN: optional folder that holds conda
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset CUDA_VISIBLE_DEVICES
PY=${PY:?"set PY to the python of the lerobot_so101 conda env (README_teammate.md)"}
GPU_LAUNCHER=results/study6/common/run_gpu_s6.py
EXEMPT_RE=', /usr/share/rustdesk/rustdesk$'
DRIVERS='results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\.sh'
D=results/study6/highwall_eval
DESIGN=$D/DESIGN_highwall_eval_20261211.md
TRACKED=("$DESIGN" "$D/CKPT_PINS.json" "$D/pin_ckpts_s6h.py" "$D/eval_s6h_test.py" "$D/analyze_s6h.py" "$D/test_s6h_eval.py"
         "$D/run_s6h_test.sh" results/study6/joint_gate/eval_s6j.py results/study6/joint_gate/analyze_s6j.py
         results/study6/fixed_wall/eval_s6f.py results/study6/fixed_wall/eval_s6f_test.py results/study6/fixed_wall/analyze_s6f.py
         results/study6/fixed_wall/make_test_s6f.py results/study6/blind_test/eval_s6t.py
         results/study6/fixed_wall/results_h180/analysis_s6f.json)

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
shard_done() {  # $1 dir, $2 expected evaluations + modes: status complete, top-level and every entry termination_mismatch 0
  [ -f "$1/status.json" ] && "$PY" -c 'import json, sys
d = json.load(open(sys.argv[1])); e = d.get("evaluations", []) + d.get("modes", [])
sys.exit(0 if d.get("stopped") == "complete" and d.get("termination_mismatch") == 0 and len(e) == int(sys.argv[2]) and all(x["termination_mismatch"] == 0 for x in e) else 1)' "$1/status.json" "$2" 2>/dev/null
}
r1check() {  # $1 name, $2 seed: JG det r=1 always_on vs the J shard's 1,000k count (DESIGN section 5)
  local msg rc
  [ $SMOKE -eq 0 ] || return 0
  msg=$(CUDA_VISIBLE_DEVICES= "$PY" "$D/analyze_s6h.py" --check-jg-r1 "$2" 2>&1)
  rc=$?
  [ $rc -eq 0 ] || stop "$1: ${msg##*$'\n'} (rc=$rc)"
  say "$1: $msg"
}
gpu_run() {  # $1 ledger name, $2 Kit copy, $3 log file, then eval_s6h_test.py args
  local L=$1 K=$2 LOG=$3 waited=0 rc
  shift 3
  others "$L"
  [ -e "$K" ] && stop "$L: Kit copy $K already exists"
  while [ -n "$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E "$EXEMPT_RE" || true)" ]; do
    if [ $((waited % 30)) -eq 0 ]; then say "$L: waiting for a free GPU (${waited} min)"; fi
    sleep 60; waited=$((waited + 1))
  done
  mkdir -p "$K" && cp -a cache/kit/cache cache/kit/data "$K"/
  rc=$?
  [ $rc -eq 0 ] || stop "$L: Kit copy $K failed (rc=$rc)"
  others "$L"
  say "$L: start ($K)"
  env -u CUDA_VISIBLE_DEVICES "$PY" "$GPU_LAUNCHER" "$L" -- scripts/env_sim.sh python "$D/eval_s6h_test.py" "$@" --kit "$K" > "$LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] || stop "$L: launcher exit rc=$rc (see $LOG)"
}
shard() {  # $1 group, $2 seed, [$3 block, $4 repeat]
  local G=$1 K=$2 B=${3:-} R=${4:-} L O N ARGS
  case $G in
    J) O=A1000h_s$K N=3 ;;
    D) O=Dh_s$K N=2 ;;
    CD) O=CDh_s$K N=4 ;;
    JG) O=JG/$B/A900_s${K}_r$R N=2 ;;
  esac
  L="s6h_${TAG}${G}${B:+_$B}_s$K${R:+_r$R}" O="$OD/$O"
  ARGS="--group $G --seed $K${B:+ --block $B --rep $R}${SMOKE_ARG:+ $SMOKE_ARG}"
  if [ -e "$O" ]; then
    shard_done "$O" "$N" || stop "$L: shard dir $O exists without complete status + mismatch 0 (partial shard hard stop)"
    say "$L: already complete; skipped"
    skipped=$((skipped + 1))
    [ $DRY -eq 0 ] && [ "$G$B$R" = JGdet1 ] && r1check "$L" "$K"
    return
  fi
  if [ $DRY -eq 1 ]; then
    say "$L: would run ($ARGS)"
    n=$((n + 1))
    return
  fi
  # shellcheck disable=SC2086
  gpu_run "$L" "cache/kit_$L" "$OD/logs/$L.out" $ARGS
  shard_done "$O" "$N" || stop "$L: status.json not complete or mismatch != 0 ($O/status.json)"
  n=$((n + 1))
  say "$L: done"
  [ "$G$B$R" = JGdet1 ] && r1check "$L" "$K"
  sleep 15
}

SMOKE=0 DRY=0 SMOKE_ARG="" TAG="" OD=runs/study6/highwall_eval/test
case "$#:${1:-}:${3:-}" in
  0::) ;;
  1:--smoke:) SMOKE=1 ;;
  2:--dry-run:) DRY=1 OD=$2 ;;
  3:--dry-run:--smoke) DRY=1 SMOKE=1 OD=$2 ;;
  *) stop "usage: run_s6h_test.sh [--smoke | --dry-run DIR [--smoke]]" ;;
esac
if [ $SMOKE -eq 1 ]; then
  SMOKE_ARG=--smoke TAG=smoke_
  [ $DRY -eq 1 ] || OD=runs/study6/highwall_eval_smoke
fi
n=0 skipped=0

if [ $DRY -eq 0 ]; then
  command -v conda >/dev/null 2>&1 || stop "conda not found in PATH"
  for f in "${TRACKED[@]}"; do
    [ -s "$f" ] || stop "missing $f"
    git ls-files --error-unmatch "$f" > /dev/null 2>&1 || stop "$f is not committed"
  done
  git diff --quiet HEAD -- "${TRACKED[@]}" || stop "a design, pin or code file differs from HEAD (commit first)"
  say "design $DESIGN sha256 $(sha256sum "$DESIGN" | cut -d' ' -f1), pins $D/CKPT_PINS.json sha256 $(sha256sum "$D/CKPT_PINS.json" | cut -d' ' -f1) (committed, HEAD $(git rev-parse --short HEAD)), output $OD"
  mkdir -p "$OD/logs"
  ( while :; do { date '+%F %T'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; } >> "$OD/smi.log" 2>&1; sleep 10; done ) &
  SMI_PID=$!
  trap 'kill $SMI_PID 2>/dev/null || true' EXIT
fi

if [ $SMOKE -eq 1 ]; then
  shard J 1
  shard D 1
  shard CD 1
  shard JG 1 det 1
  shard JG 1 stoch 1
  [ $DRY -eq 1 ] && { say "S6H test smoke dry run: $n would run, $skipped skipped"; exit 0; }
  say "S6H test smoke complete: seed 1, J D CD JG-det-r1 JG-stoch-r1 on 16 calibration items; $n shards run, $skipped skipped; see $OD"
  exit 0
fi

for G in J D CD; do for K in 1 2 3 4 5; do shard "$G" "$K"; done; done
for K in 1 2 3 4 5; do for R in 1 2; do shard JG "$K" det "$R"; done; done
for K in 1 2 3 4 5; do for R in 1 2 3; do shard JG "$K" stoch "$R"; done; done

if [ $DRY -eq 1 ]; then
  say "S6H test dry run: $n would run, $skipped skipped"
  exit 0
fi
CUDA_VISIBLE_DEVICES= "$PY" "$D/analyze_s6h.py" > "$OD/logs/analyze_s6h.out" 2>&1
rc=$?
[ $rc -eq 0 ] || stop "analyze_s6h.py exit rc=$rc (see $OD/logs/analyze_s6h.out)"
say "$(tail -n 1 "$OD/logs/analyze_s6h.out")"
say "S6H test complete: 40 shards ($n run, $skipped skipped); see runs/study6/highwall_eval/analysis_s6h.json and report_s6h_fragment.md"
