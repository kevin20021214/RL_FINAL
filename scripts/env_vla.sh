#!/usr/bin/env bash
# Run a command in the LeRobot env (VLA server side). The sim side starts it automatically.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T1RL_VENV="${T1RL_VLA_VENV:-$ROOT/.venv/vla}" T1RL_CONDA_ENV="${T1RL_VLA_ENV:-lerobot_so101}" exec "$ROOT/scripts/env_sim.sh" "$@"
