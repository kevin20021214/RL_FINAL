#!/usr/bin/env bash
# Run a command in the Isaac Lab env (sim side). Usage: scripts/env_sim.sh python ...
# Set T1RL_SIM_ENV / T1RL_VLA_ENV if your conda envs have other names.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$ROOT/large_files/hf_cache}"   # SmolVLM2 tokenizer/weights cache
eval "$(conda shell.bash hook)"
conda activate "${T1RL_CONDA_ENV:-${T1RL_SIM_ENV:-env_isaaclab}}"
export PATH="$CONDA_PREFIX/bin:$PATH"
exec "$@"
