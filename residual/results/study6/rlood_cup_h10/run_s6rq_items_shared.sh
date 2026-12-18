#!/usr/bin/env bash
# Study 6 far-cup training on 10 cm walls, SHARED-GPU driver of the new 10 cm evaluation items (DESIGN_rlood_cup_h10_20261218.md
# section 3; = results/study6/rlood_cup/run_s6rc_items_shared.sh with the names, seed and hash changed;
# steps as results/study6/fixed_wall/run_s6f_test.sh steps 1-3, launcher and waits as run_s6wg_eval_shared.sh):
#   1. CPU make_items_s6rq.py cands (600 candidates, seed 47004, wall 0.10 m, reach, overlap; skipped if its summary exists); the
#      candidates file sha256 must equal the design's CANDS_SHA below
#   2. GPU settle (make_items_s6rq.py settle, one Isaac process) + CPU frozen check_settle_s4a.py (skipped if passed)
#   3. CPU make_items_s6rq.py freeze -> results/study6/rlood_cup_h10/conds/rlood_h10_n240.json (0o444) + rlood_h10_sha256.json
#      (or, if the file exists, make_items_s6rq.load_items verifies it)
#   final line "S6RQ items complete: ..."
# --dry-run DIR: print what would run against output root DIR (no git checks, no driver check, no GPU, nothing written).
# Any failure: a line ending in "; stop", exit 1, no retry. Refuses unless the design and code files are tracked by git and
# identical to HEAD, or while another study-3..6 driver runs. Ledger name s6rq_settle, Kit copy cache/kit_s6rq_settle.
# Usage (repo root, from a scratchpad launcher, never with this path on a live command line):
#   mkdir -p runs/study6/rlood_cup_h10/items
#   setsid nohup bash <this file> >> runs/study6/rlood_cup_h10/items/run_s6rq_items.log 2>&1 < /dev/null &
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
CANDS_SHA=63e07088e9a864ca1758e90a02179fdceba1cee724a570aacee8594a361e9ce2
TRACKED=("$DESIGN" "$D/make_items_s6rq.py" "$D/test_s6rq_part1.py" "$RC/make_items_s6rc.py" "$RC/conds/rlood_cup_n240.json" "$RC/conds/rlood_cup_sha256.json"
         results/study6/fixed_wall/conds/fixwall_test_h180_n240.json results/study6/fixed_wall/conds/fixwall_test_sha256.json "$D/run_s6rq_items_shared.sh" "$GPU_LAUNCHER"
         "results/study6/common/GPU_SHARING_20261211.md" results/study6/conds/conds_s6.py results/study6/fixed_wall/make_test_s6f.py
         results/study6/fixed_wall/make_calib_s6f.py)
USAGE="usage: run_s6rq_items_shared.sh [--dry-run DIR]"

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
passed_json() {
  [ -f "$1" ] && "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "$1" 2>/dev/null
}

DRY=0 OD=runs/study6/rlood_cup_h10/items
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) [ $# -ge 2 ] && [ $DRY -eq 0 ] || stop "$USAGE"; DRY=1 OD=$2; shift 2 ;;
    *) stop "$USAGE" ;;
  esac
done
CD=$D/conds/candidates SD=$OD/settle S=rlood_h10
CANDS=$CD/f5b_${S}_candidates.json O=$SD/f5b_$S.json CHK=$SD/f5b_${S}_check.json L=s6rq_settle K=cache/kit_s6rq_settle

if [ $DRY -eq 1 ]; then
  [ -e "$CD/${S}_cands_summary.json" ] && say "cands: summary exists; skipped" || say "cands: would run"
  if [ -e "$O" ] || [ -e "$CHK" ]; then
    [ -f "$O" ] && passed_json "$CHK" || stop "$L: settle output exists without a passing $CHK (partial hard stop)"
    say "$L: already passed; skipped"
  else
    say "$L: would run (settle --kit $K, output $O)"
  fi
  [ -e "$D/conds/${S}_n240.json" ] && say "freeze: item file exists; would verify" || say "freeze: would run"
  say "S6RQ items dry run complete; output $OD"
  exit 0
fi

command -v conda >/dev/null 2>&1 || stop "conda not found in PATH"
for f in "${TRACKED[@]}"; do
  [ -s "$f" ] || stop "missing $f"
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || stop "$f is not committed"
done
git diff --quiet HEAD -- "${TRACKED[@]}" || stop "a design or code file differs from HEAD (commit first)"
say "design $DESIGN sha256 $(sha256sum "$DESIGN" | cut -d' ' -f1) (committed, HEAD $(git rev-parse --short HEAD)); output $OD"
mkdir -p "$OD/logs" "$SD"

# 1. CPU candidates + reach + overlap
if [ -e "$CD/${S}_cands_summary.json" ]; then
  say "cands: summary exists; skipped (hashes re-checked at freeze)"
else
  CUDA_VISIBLE_DEVICES= "$PY" "$D/make_items_s6rq.py" cands > "$OD/logs/make_items_cands.out" 2>&1 \
    || stop "make_items_s6rq.py cands failed (see $OD/logs/make_items_cands.out)"
  say "cands: $(head -n 1 "$OD/logs/make_items_cands.out")"
fi
[ "$(sha256sum "$CANDS" | cut -d' ' -f1)" = "$CANDS_SHA" ] || stop "$CANDS sha256 != the design's $CANDS_SHA"

# 2. GPU settle + CPU structural check
if [ -e "$O" ] || [ -e "$CHK" ]; then
  [ -f "$O" ] && passed_json "$CHK" || stop "$L: settle output exists without a passing $CHK (partial hard stop)"
  say "$L: already passed; skipped"
else
  others "$L"
  [ -e "$K" ] && stop "$L: Kit copy $K already exists"
  waited=0
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)" -lt "$NEED_FREE_MIB" ]; do
    if [ $((waited % 30)) -eq 0 ]; then say "$L: waiting for $NEED_FREE_MIB MiB of free GPU memory (${waited} min)"; fi
    sleep 60; waited=$((waited + 1))
  done
  mkdir -p "$K" && cp -a cache/kit/cache cache/kit/data "$K"/ || stop "$L: Kit copy $K failed"
  others "$L"
  say "$L: start ($K)"
  env -u CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$GPU_LAUNCHER" "$L" -- scripts/env_sim.sh python \
    "$D/make_items_s6rq.py" settle --kit "$K" > "$OD/logs/$L.out" 2>&1 || stop "$L: launcher exit $? (see $OD/logs/$L.out)"
  [ -f "$O" ] || stop "$L: no output $O"
  CUDA_VISIBLE_DEVICES= "$PY" results/study4/gate1a/check_settle_s4a.py "$O" "$CANDS" > "$CHK" \
    || stop "$L: structural check failed ($CHK), no retry"
  chmod 444 "$O" "$CHK"
fi
ninf=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["infeasible"])' "$CHK") || stop "$L: cannot read $CHK"
say "$L: settle pass, $ninf of 600 candidates infeasible"

# 3. CPU freeze (or verify the frozen file)
if [ -e "$D/conds/${S}_n240.json" ]; then
  CUDA_VISIBLE_DEVICES= "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import make_items_s6rq as M; c, p, h = M.load_items(); print(p, h)' \
    "$D" > "$OD/logs/verify_items.out" 2>&1 || stop "existing item file fails verification (see $OD/logs/verify_items.out)"
  say "freeze: item file exists and verifies: $(tail -n 1 "$OD/logs/verify_items.out")"
else
  CUDA_VISIBLE_DEVICES= "$PY" "$D/make_items_s6rq.py" freeze > "$OD/logs/make_items_freeze.out" 2>&1 \
    || stop "make_items_s6rq.py freeze failed (see $OD/logs/make_items_freeze.out)"
  say "freeze: $(tail -n 1 "$OD/logs/make_items_freeze.out")"
fi
say "S6RQ items complete: $D/conds/${S}_n240.json sha256 $(sha256sum "$D/conds/${S}_n240.json" | cut -d' ' -f1); commit it, its index and summary, and record the sha256 in the design"
