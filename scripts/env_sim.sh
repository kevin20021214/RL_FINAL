#!/usr/bin/env bash
# Run a command in the Isaac Lab env (sim side). Usage: scripts/env_sim.sh python ...
# Uses the uv venv .venv/sim (VLA side: .venv/vla) when it exists; otherwise the conda env.
# Set T1RL_SIM_VENV / T1RL_VLA_VENV for other venv paths, or T1RL_SIM_ENV / T1RL_VLA_ENV for other conda env names.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$ROOT/large_files/hf_cache}"   # SmolVLM2 tokenizer/weights cache
VENV="${T1RL_VENV:-${T1RL_SIM_VENV:-$ROOT/.venv/sim}}"
if [ -x "$VENV/bin/python" ]; then
  export VIRTUAL_ENV="$VENV"
  export PATH="$VENV/bin:$PATH"
  unset PYTHONHOME
else
  eval "$(conda shell.bash hook)"
  conda activate "${T1RL_CONDA_ENV:-${T1RL_SIM_ENV:-env_isaaclab}}"
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi
exec "$@"
