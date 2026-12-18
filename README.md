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

The preregistered plan for adding and evaluating output Residual RL is in
[docs/RESIDUAL_RL_EXPERIMENT.md](docs/RESIDUAL_RL_EXPERIMENT.md). It separates residual representation
(latent/noise, joint, or Cartesian EE correction) from episode and training-time activation schedules, and records the
approximately 4 cm EE-offset pilot observation together with the metadata still needed to reproduce it.

## Critic-gated Residual RL（Study 3）

目前的 critic-gate 實作位於獨立的 [`residual/`](residual/) 子專案，不在 root `src/t1rl/rl/agents/` API 中。
完整實驗結果、限制與 training curves 見 [`RESULTS.md`](RESULTS.md)。以下是新增或重跑 gate 時應遵守的介面與規範。

### Residual 與 gate 的定義

這組實驗固定 residual representation，只改 **when-to-add**：frozen SmolVLA 先產生 `50×6` absolute joint targets；
SAC actor 每個 decision 提出 5-D arm-joint residual，前 16 個 targets 的 joints 0–4 最多各修正 `±0.20 rad`，
gripper 不變。Gate 每 16 simulator steps 重新判斷一次。

Critic ensemble 比較「執行 proposal」與「不執行 residual」：

```text
delta_i = Q_i(s, proposed_residual) - Q_i(s, zero_residual)
mu      = mean_i(delta_i)
sigma   = std_i(delta_i)
QADV    = mu
LCB     = mu - beta * sigma
```

Gate off 時 replay 保存的是實際執行的 zero residual；被拒絕的 proposal 只進 telemetry，不能假裝成已執行 action。
Critic input 包含 simulator-only object/contact/stage privileged state，因此目前所有 critic gates 都是
mechanism/oracle diagnostics，不能直接部署到 real robot。

### 已實作的 gates

| `T1RL_GATE_MODE` | Critic 初始狀態與來源 | Training gate | Evaluation gate |
|---|---|---|---|
| `qadv` | Fresh online critic | 第一次 critic update 前 progressive；之後 `mu > threshold` | critic 尚未 ready 時 off；之後 deterministic QADV |
| `unc_high` | Fresh online critic | critic ready 後 `sigma > 0.05` | deterministic UNC-high |
| `qadv_pretrained` | 從指定 checkpoint warm-start online/target critic，之後繼續更新 | step 0 起 QADV | deterministic QADV |
| `qadv_frozen_score` | 指定 critic 的獨立 frozen copy 只負責 gate；SAC learning critic fresh | step 0 起 frozen QADV | deterministic frozen QADV |
| `qadv_floor` | **Fresh critic，沒有載入外部 pretrained critic** | 前 100k progressive；之後 target-critic `mu>0`，被拒絕 proposal 另有 20% training-only coverage | 100k 前 always-on；之後 deterministic target-QADV，沒有 coverage sampling |
| `dcp_lcb` | Fresh critic | 與 `qadv_floor` 相同，但 confident rule 是 `mu−0.5 sigma>0` | deterministic target-LCB，沒有 coverage sampling |

`qadv_floor` 從 600k checkpoint 接續到 1M 時，會恢復**同一 run 自己**的 actor、critic、target、replay、
optimizers 與 RNG；這叫 resume，不是 pretrained-critic initialization。只有 `qadv_pretrained` 與
`qadv_frozen_score` 會讀取另一個 run 的 critic checkpoint。

Coverage-preserving gate 的正式設定是：

```text
if env_steps < 100_000:
    on ~ Bernoulli(env_steps / 100_000)
else:
    confident = gate_score > 0
    coverage  = (not confident) and Bernoulli(0.20)  # training only
    on        = confident or coverage
```

20% 是 rejected-region floor，不是總 on-rate。Evaluation 永遠不抽 coverage Bernoulli。

### 實作位置

| 功能 | 位置 |
|---|---|
| `delta-Q` score、LCB、coverage helper、frozen copy | [`residual/src/t1rl/rl/critic_gate.py`](residual/src/t1rl/rl/critic_gate.py) |
| Proposal、execution gate、replay action、telemetry、evaluation trace | [`residual/results/study3/ronly/dsrl_critic_gate.py`](residual/results/study3/ronly/dsrl_critic_gate.py) |
| Gate registry、critic initialization、config/resume validation | [`residual/results/study3/ronly/run_ronly.py`](residual/results/study3/ronly/run_ronly.py) |
| 單一 run launcher | [`scripts/residual_when_gate_run.sh`](scripts/residual_when_gate_run.sh) |
| 1M×5 idempotent queue | [`scripts/schedule_gate_scale_1m_5seeds.sh`](scripts/schedule_gate_scale_1m_5seeds.sh) |
| Progressive 1M×5 + paired evaluation pipeline | [`scripts/schedule_primary_comparison_pipeline.sh`](scripts/schedule_primary_comparison_pipeline.sh) |
| 完成驗證、統計與 curves | [`scripts/summarize_scaled_gate_1m.py`](scripts/summarize_scaled_gate_1m.py) |
| 三組 direct/evaluation-gate comparison | [`scripts/summarize_primary_gate_comparison.py`](scripts/summarize_primary_gate_comparison.py) |
| CPU gate tests | [`tests/test_critic_gate.py`](tests/test_critic_gate.py) |

### 執行方式

先跑 smoke；`T1RL_GATE_STEPS` 只適用 smoke：

```sh
T1RL_GPU=0 \
T1RL_SEED=1 \
T1RL_GATE_MODE=qadv_floor \
T1RL_GATE_SMOKE=1 \
T1RL_GATE_STEPS=2048 \
T1RL_LEGACY_ISAAC_WORKAROUNDS=1 \
T1RL_USE_BUNDLED_WARP=1 \
scripts/residual_when_gate_run.sh
```

正式 QADV-floor 或 DCP-LCB experiment 使用 1M steps × seeds 1–5。Queue 可重入：已完成的 run 會跳過，
600k checkpoint 會安全接續，缺少的 seed 會從頭建立：

```sh
T1RL_GPU=0 T1RL_SCALE_ARM=qadv_floor scripts/schedule_gate_scale_1m_5seeds.sh
T1RL_GPU=0 T1RL_SCALE_ARM=dcp_lcb   scripts/schedule_gate_scale_1m_5seeds.sh
```

手動接續既有 run 時，`T1RL_GATE_RUN` 是相對於 `residual/` 的路徑；新的 Kit cache 不能和舊 attempt 共用：

```sh
T1RL_GPU=0 \
T1RL_SEED=1 \
T1RL_GATE_MODE=qadv_floor \
T1RL_GATE_RUN=runs/study3/when_gate_floor/<run-directory> \
T1RL_GATE_KIT=cache/<new-resume-kit> \
T1RL_GATE_RESUME=1 \
T1RL_GATE_EXTEND_TOTAL=1000000 \
T1RL_LEGACY_ISAAC_WORKAROUNDS=1 \
T1RL_USE_BUNDLED_WARP=1 \
scripts/residual_when_gate_run.sh
```

Pretrained/frozen gates 另外強制要求來源模型與 pinned SHA-256：

```sh
T1RL_GATE_MODE=qadv_pretrained \
T1RL_CRITIC_INIT_MODEL=/absolute/path/to/model.pt \
T1RL_CRITIC_INIT_SHA256=<sha256> \
... \
scripts/residual_when_gate_run.sh
```

可用的 ablation overrides 是 `T1RL_GATE_THRESHOLD`、`T1RL_GATE_HANDOFF_STEPS`、
`T1RL_GATE_COVERAGE_FLOOR` 與 `T1RL_GATE_BETA`。一旦 override 任一欄位，就必須使用新的 group/run directory，
不可 resume 到設定不同的 run。`run_ronly.py` 會比對 gate metadata、base checkpoint hash 與 critic-init hash並
fail closed。

### 正式實驗與使用規範

1. 新的 training-gate 正式比較一律使用 **1,000,000 requested steps × seeds 1–5**；16-env/chunk alignment 下
   status 通常是 1,000,192。少於 1M 或少於 5 seeds 只可作 smoke/debug/feasibility screening。
2. 每 50k evaluation 一次，共應有 0–1M 的 21 points；primary metric 是 fixed 1M checkpoint，不能用
   post-hoc best checkpoint 代替。
3. 完成 run 必須同時滿足 `status.stopped=complete`、`env_steps>=1M`、1M evaluation 存在、
   `nonfinite=0`、termination mismatch 0，以及 verified model/replay checkpoint pair。Extension 後以
   `status.json` counters 為準；歷史 `config.yaml.total=600000` 仍可保留作原始 run provenance。
4. Training gate 與 deployment gate 要分開報告：training gate 改變 replay distribution 與最後的 actor；
   evaluation-only gate 只篩選固定 actor 的 proposal，兩者不是同一 intervention。
5. Threshold/beta 不可在 final evaluation set 上 sweep 後宣稱最佳。應使用獨立 calibration split，並同時報告
   success、AUC、final evaluation on-rate、100k–1M training on-rate、跨 seed SD 與 paired differences。
6. 新 gate 至少記錄 `gate_score`、`q_adv`、`q_unc`、`confident_on`、`coverage_sample`、executed action，並為
   training/evaluation branch、非法參數與 resume mismatch 補 CPU tests。
7. 目前 1M×5 結果：QADV-floor 是 development performance candidate；DCP-LCB 用較低 intervention 換取
   小幅 observed mean success tradeoff。它們仍需 held-out confirmation，詳見 [`RESULTS.md`](RESULTS.md)。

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

4. To run the P0 fixed Cartesian-offset diagnostic, explicitly declare the
   direction and coordinate frame used by the pilot experiment:

   ```sh
   scripts/p0.sh --direction 1 0 0 --frame env --out runs/p0_env_x
   ```

   By default this evaluates both checkpoints for three repeats on identical
   `E_wide` conditions at 0, 1, 2, 3, 4, and 5 cm, plus a -4 cm control. Use
   `--max-conditions 2 --repeats 1 --magnitudes-cm 0 4 --reverse-cm 0` for a
   short infrastructure smoke test. Results are incrementally written to
   `episodes.jsonl` and `report.json`; interrupted runs can use `--resume`.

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

## Status and differences from the study code

- This repo copies `envs/`, `vla/`, `rl/sac.py`, `rl/buffer.py`, `rl/reward.py`, and `rl/phi.py` from the study code without changes.
- `loop/` and `rl/agents/sac_noise.py` put the DSRL loop of the study behind the agent interface.
  The algorithm and the order of the calls are the same.
- The runs are not bit-identical to the study runs. The buffer gets its rows at the end of the chunk.
  The evaluation uses only the termination signals of the env.
- The root pluggable-agent package does not include residual RL. The frozen Study 3 implementation, including its
  original run guards, recovery code, RONLY/CHUNKLIN/CHUNK80 variants and screening tools, lives in `residual/` as a
  separate subproject with its own `src/t1rl`.

Caution: Before you use this layout for results, run one short job (`--total 50000`). We did not run this layout on a GPU yet.
The CPU tests check the agent interface. We loaded the two shipped checkpoints offline to check the SmolVLA side.

## Study 6 s6rq: 10 cm wall, RL on far cups only (branch `study6-rlood-h10`)

This branch adds the code and the evaluation items of the s6rq experiment under `residual/`.
The teammate trains and evaluates seeds 3-5 of the three arms on his computer.
Read [residual/results/study6/rlood_cup_h10/README_teammate.md](residual/results/study6/rlood_cup_h10/README_teammate.md) first (in Chinese).

