#!/usr/bin/env bash
# 用法：scripts/env_vla.sh python ...   （VLA server 端：主工作樹的 .venv/vla，沒有就用 conda 的 lerobot_so101）
MAIN="$(dirname "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)")"
T1RL_VENV="${T1RL_VLA_VENV:-$MAIN/.venv/vla}" T1RL_CONDA_ENV=lerobot_so101 exec "$(dirname "$0")/env_sim.sh" "$@"
