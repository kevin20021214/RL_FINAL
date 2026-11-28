#!/usr/bin/env bash
# 用法：scripts/env_vla.sh python ...   （在 lerobot_so101 裡執行，快取導向 ROOT/cache）
T1RL_CONDA_ENV=lerobot_so101 exec "$(dirname "$0")/env_sim.sh" "$@"
