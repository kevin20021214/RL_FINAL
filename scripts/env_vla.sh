#!/usr/bin/env bash
# Run a command in the LeRobot env (VLA server side). The sim side starts it automatically.
T1RL_CONDA_ENV="${T1RL_VLA_ENV:-lerobot_so101}" exec "$(dirname "$0")/env_sim.sh" "$@"
