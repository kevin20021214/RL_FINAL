# T1: SO-101 cup-over-wall with a frozen SmolVLA and a pluggable RL agent

A SO-101 arm picks up a cup, moves it over a wall, and puts it in a tray. The task runs in Isaac Lab with 16 parallel envs.
SmolVLA is frozen. An RL agent learns on top of SmolVLA.
The default agent is DSRL: SAC chooses the noise that the SmolVLA flow-matching head starts from.
Study 1 and study 2 of this project use this agent.

## Where to change the RL algorithm

| To do this | Edit this |
|---|---|
| Add a new algorithm | Copy `src/t1rl/rl/agents/template.py`. Add it to `src/t1rl/rl/agents/__init__.py`. Run with `--agent <name>`. |
| Change the SAC networks or losses | `src/t1rl/rl/sac.py` |
| Change the SAC hyper-parameters | `configs/sac.yaml` (the `dsrl:` block) |
| Change the reward or the shaping | `configs/arms/*.yaml`, `src/t1rl/rl/reward.py`, the Φ tables in `phi/` |
| Change the replay buffer | `src/t1rl/rl/buffer.py` |
| Change the run length, the evaluation schedule, or the start checkpoint | `configs/study2.yaml` or `configs/study1.yaml` |

Do not change `src/t1rl/envs/` (the simulator), `src/t1rl/vla/` (the SmolVLA server), or `src/t1rl/loop/` (the loop that connects them).
The agent gets only tensors. It does not use Isaac Lab or LeRobot.

## How the parts communicate

```
 sim process (Isaac Lab env)                         VLA process (LeRobot env, frozen SmolVLA)
 ┌──────────────────────────────────────┐   shm    ┌──────────────────────────────┐
 │ loop/chunk_env.py  images, joints  ──┼─PREFIX──▶│ vla/server.py                │
 │                                       │◀─feat───┤  features [N, 960]           │
 │ rl/agents/<yours>  act(obs) → w      │          │                              │
 │                    [N, 32] noise   ──┼─DENOISE─▶│  noise → action chunk        │
 │ loop/chunk_env.py  run 16 of 50    ◀─┼─actions─┤  [N, 50, 6] joint targets    │
 │ rl/agents/<yours>  observe(outcome)  │          └──────────────────────────────┘
 └──────────────────────────────────────┘
```

The agent makes one decision every 16 sim steps. The sim runs at 60 Hz, and an episode has 592 steps.
`src/t1rl/rl/agents/base.py` defines the interface: `DecisionObs`, `ChunkOutcome`, and `Agent`.
[docs/INTERFACE.md](docs/INTERFACE.md) gives the tensor shapes and the order of the calls.

## Layout

```
configs/            env.yaml (task), sac.yaml, arms/ (R0, R2, R2_study1, R3), study1.yaml, study2.yaml
src/t1rl/rl/        agents/ (interface + agents), sac.py, buffer.py, reward.py, phi.py   ← the RL code
src/t1rl/loop/      train.py (training + evaluation), chunk_env.py (the env, one decision at a time)
src/t1rl/envs/      Isaac Lab task T1-SO101-RL-v0 and the stage machine (copied unchanged from the study)
src/t1rl/vla/       SmolVLA server, shared-memory protocol, client (copied unchanged)
eval_conditions/    E_wide.json (100 conditions for evaluation during training), T_wide.json (held-out test)
phi/                Φ tables: phi_r2_study2_weak.json (study 2), phi_r2_study1.json (study 1)
assets/             table and cup USD
fixtures/probe/     attn_query_v1.npy: frozen attention-pooling weights that turn the SmolVLA output into the 960 features
scripts/            env_sim.sh, env_vla.sh, train.sh
tests/              CPU tests of the agent interface
```

Put the separately shared large files in `large_files/` inside this repo. Git ignores this folder.
The configs resolve checkpoint paths from the repo root, and the launch script uses its Hugging Face cache by default:

```text
RL_FINAL/
├── large_files/                       # shared separately; not uploaded to Git
│   ├── checkpoints/
│   │   ├── smolvla_sft_study1/         # complete checkpoint directory
│   │   └── smolvla_weak_n10_study2/    # complete checkpoint directory
│   └── hf_cache/                      # complete HF_HOME cache, including hub/ if present
├── fixtures/probe/attn_query_v1.npy    # small required file; included in Git
├── configs/
└── scripts/
```

Keep each checkpoint's config, processor files, and weights together. Preserve cache symlinks and their targets when copying.
If you also share the demo dataset, put it under `large_files/`; the current RL training loop does not read it.
Use the directory names above exactly, including case. A checkout can live anywhere as long as this internal layout is preserved.

## Setup

Isaac Lab and LeRobot need different torch versions. Thus, the project uses two conda envs:

| Conda env | Used by | Versions that we used |
|---|---|---|
| `env_isaaclab` | sim and RL | Python 3.11, Isaac Sim 5.1.0, Isaac Lab 0.53.0 (v2.2.1), torch 2.7.0+cu128 |
| `lerobot_so101` | SmolVLA server | Python 3.12, LeRobot 0.6.0, torch 2.11.0+cu130, transformers 5.5.4 |

1. Install the two conda envs with the versions in the table.
2. If your conda envs have other names, set `T1RL_SIM_ENV` and `T1RL_VLA_ENV`.
3. Put the separately shared files under this repo's `large_files/`, following the layout above.
4. If the shared package includes `SHA256SUMS`, check it from `large_files/`:

   ```sh
   sha256sum -c SHA256SUMS
   ```

Note: `scripts/env_sim.sh` defaults `HF_HOME` to this repo's `large_files/hf_cache`.
If your shell already sets `HF_HOME`, that value takes precedence. Use `unset HF_HOME` before launching to use the repo cache.
To keep the shipped SmolVLM2 tokenizer, also set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Note: Isaac Lab loads the robot USD from the Isaac Nucleus server.
One RTX 5090 (32 GB) runs the 16 envs and the SmolVLA server.

## Run

1. Train the default agent in the study-2 setting (weak SmolVLA start, sparse reward, seed 0):

   ```sh
   scripts/train.sh --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0
   ```

2. To evaluate only the start checkpoint, run:

   ```sh
   scripts/train.sh --config configs/study2.yaml --agent zero_noise --eval-only --out runs/start_eval
   ```

3. To run the CPU tests, run:

   ```sh
   PYTHONPATH=src python -m pytest -q tests
   ```

The training writes these files to `--out`:

- `eval.jsonl`: the success rate on E_wide, every 50k env steps
- `eval_*.json`: the result for each condition
- `train.jsonl`: the losses
- `episodes.jsonl`, `agent_*.pt`, `vla_server.log`

One run of 1.5 M env steps took about 2 h in study 2.

## Reference numbers

Strict success out of 100 conditions:

| Start checkpoint | Before RL (E_wide, 3 evaluations) | After 1.5 M env steps, DSRL R0 seed 0 (T_wide, 2 evaluations) |
|---|---|---|
| `smolvla_weak_n10_study2` | 26, 29, 25 | 52, 49 |

## Changes on 2026-12-02 (not yet run on a GPU)

- Fix: after each evaluation the loop resets every env without a done flag. `sac_noise` now cuts the replay link
  from the last row before the evaluation to the first state after it (the study code did this in `_reset_all`).
  This is the only change to what the default agent learns.
- Same numbers, less overhead: `DSRLBuffer.add_batch` writes the 16 rows at once, `sample` reuses the valid rows
  within one update, and the polyak update is one foreach call.
- `train.jsonl` also has `update_ms`, `wait_ms`, `decision_ms` and `prefix_ms_warmup`. If `wait_ms` is about 0,
  the SAC update is longer than the SmolVLA prefix it runs beside and slows every decision.
- New agents: `sac_noise6` (opt-in: learns noise dims 0–5, alpha floor 1e-4) and `random_noise` (checks what
  random noise alone can reach).
- New tools: `python -m t1rl.analysis.run_report <run>`, `scripts/eval_agent.sh` (evaluate a saved `agent_*.pt`,
  for example on T_wide with `configs/eval_twide.yaml`) and `scripts/bench_agent.py` (GPU timing of the agent).
- `configs/study2_fast.yaml` evaluates every 100k env steps instead of 50k. With 50k, evaluation is more than
  half of the simulated steps.
- CPU tests: `tests/test_fixes.py`.

## Status and differences from the study code

- This repo copies `envs/`, `vla/`, `rl/reward.py`, and `rl/phi.py` from the study code without changes.
  `rl/sac.py` and `rl/buffer.py` are the study's files plus the 2026-12-02 changes above.
- `loop/` and `rl/agents/sac_noise.py` put the DSRL loop of the study behind the agent interface.
  The algorithm and the order of the calls are the same.
- The runs are not bit-identical to the study runs. The buffer gets its rows at the end of the chunk.
  The evaluation uses only the termination signals of the env.
- This repo does not include the run guards of the study, the GPU accounting, the crash recovery, or residual RL.

Caution: Before you use this layout for results, run one short job (`--total 50000`). We did not run this layout on a GPU yet.
The CPU tests check the agent interface. We loaded the two shipped checkpoints offline to check the SmolVLA side.
