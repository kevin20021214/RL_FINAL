#!/usr/bin/env bash
# 用法：scripts/env_sim.sh python ...   （在 env_isaaclab 裡執行，快取導向主工作樹的 cache）
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# worktree（ROOT/worktrees/*）的快取也指向主工作樹的 cache/
MAIN="$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export HF_HOME="${T1RL_HF_HOME:-$MAIN/cache/hf}"
export HF_LEROBOT_HOME="$MAIN/cache/lerobot"
export TORCH_HOME="$MAIN/cache/torch"
# 只用本機快取，不連 Hugging Face Hub（研究二 11/14 審查決定；smoke_eval_r3 曾連網改了 SmolVLM2 的 refs/main）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# import 唯讀套件時 .pyc 不寫回套件旁的 __pycache__，改寫到 ROOT
export PYTHONPYCACHEPREFIX="$MAIN/cache/pycache"
eval "$(conda shell.bash hook)"
conda activate "${T1RL_CONDA_ENV:-env_isaaclab}"
# 外層 shell 可能已把 env_isaaclab/bin 放在 PATH 最前面，activate 後要把本環境放回最前面
export PATH="$CONDA_PREFIX/bin:$PATH"
exec "$@"
