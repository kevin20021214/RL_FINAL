#!/usr/bin/env bash
# Train / evaluate. Example: scripts/train.sh --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0
cd "$(dirname "$0")/.." && exec scripts/env_sim.sh python -u -m t1rl.loop.train "$@"
