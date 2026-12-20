#!/usr/bin/env bash
# 用法：scripts/env_sim.sh python ...   （sim 端；快取導向主工作樹的 cache）
# 有 uv venv（主工作樹的 .venv/sim6，或 T1RL_VENV / T1RL_SIM_VENV 指定的路徑）就用它，否則用 conda env。
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# worktree（ROOT/worktrees/*）的快取也指向主工作樹的 cache/
MAIN="$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
# SmolVLM2 的 tokenizer / config：主工作樹 large_files/hf_cache（README 的 large_files 版面）
export HF_HOME="${T1RL_HF_HOME:-$MAIN/large_files/hf_cache}"
export HF_LEROBOT_HOME="$MAIN/cache/lerobot"
export TORCH_HOME="$MAIN/cache/torch"
# Isaac Lab 把 Python log 寫到 tempfile.gettempdir()；共用機器的 /tmp/isaaclab 可能屬於別人（同 When-gate 分支）
export TMPDIR="${T1RL_TMPDIR:-$MAIN/cache/tmp}"
mkdir -p "$TMPDIR"
# 只用本機快取，不連 Hugging Face Hub（研究二 11/14 審查決定；smoke_eval_r3 曾連網改了 SmolVLM2 的 refs/main）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# import 唯讀套件時 .pyc 不寫回套件旁的 __pycache__，改寫到 ROOT
export PYTHONPYCACHEPREFIX="$MAIN/cache/pycache"
# 非互動啟動時 Isaac Sim 會停在 EULA 提示（同 When-gate 分支）
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
VENV="${T1RL_VENV:-${T1RL_SIM_VENV:-$MAIN/.venv/sim6}}"
if [ -x "$VENV/bin/python" ]; then
  export VIRTUAL_ENV="$VENV"
  export PATH="$VENV/bin:$PATH"
  unset PYTHONHOME
else
  eval "$(conda shell.bash hook)"
  conda activate "${T1RL_CONDA_ENV:-env_isaaclab}"
  # 外層 shell 可能已把 env_isaaclab/bin 放在 PATH 最前面，activate 後要把本環境放回最前面
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi
exec "$@"
