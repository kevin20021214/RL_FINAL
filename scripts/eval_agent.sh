#!/usr/bin/env bash
# Evaluate a saved agent. Example:
#   scripts/eval_agent.sh --config configs/eval_twide.yaml --load runs/r0_s0/agent_final.pt --repeats 2 --out runs/r0_s0/twide
cd "$(dirname "$0")/.." && exec scripts/env_sim.sh python -u -m t1rl.tools.eval_agent "$@"
