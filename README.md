# T1: SO-101 cup-over-wall with a frozen SmolVLA and a pluggable RL agent

A SO-101 arm picks up a cup, moves it over a wall, and puts it in a tray. The task runs in Isaac Lab with 16 parallel envs.
SmolVLA is frozen. An RL agent learns on top of SmolVLA.
The default agent is DSRL: SAC chooses the noise that the SmolVLA flow-matching head starts from.

## Critic gate on SO-101 Bench (main experiment)

SmolVLA learns from the demonstrations of [SO-101 Bench](https://github.com/5hadytru/so101_bench) and is then frozen.
RL learns on one object that no demonstration shows: a purple toothbrush.
The test uses this object and 16 objects that SmolVLA knows and RL never saw.
At every decision, the critic gate selects the RL correction or SmolVLA alone.

To run all steps, from the demonstrations to the table of success rates, run this script:

```sh
residual/scripts/reproduce_bench_gate.sh
```

The first lines of the script list the conda envs and the downloads. The run takes about one day on one RTX 5090 (32 GB).
[residual/README.md](residual/README.md) describes the code.

The other sections of this file describe the cup task.

## Reproduce the experiments

There are two intentional source boundaries:

- `src/t1rl/` is the main Study 1/2 package.
- `residual/src/t1rl/` is the frozen Study 3–6 research snapshot. Do not merge or deduplicate it against the main
  package: keeping the exact snapshot is part of experiment provenance.

The stable public interface is Python-first. Historical shell drivers that are already tracked remain inside frozen study
snapshots for provenance, but new machine-specific queue scripts are not part of the reproducibility API. The
machine-readable workflows, frozen hashes, and external assets are in
[`reproducibility/manifest.json`](reproducibility/manifest.json).

Create the two environments exactly as described in [Setup](#setup), activate `env_isaaclab`,
then run the source-only preflight:

```sh
python scripts/check_reproducibility.py --skip-assets
PYTHONPATH=src python -m pytest -q tests
```

Before launching a real run, place the separately shared files as shown below and verify every file/hash:

```sh
python scripts/check_reproducibility.py --require-assets
```

| External input | Expected location | Verification |
|---|---|---|
| Main weak SmolVLA checkpoint | `large_files/checkpoints/smolvla_weak_n10_study2/` | File hashes from `selected_weak_sft.json`, plus two pinned portable metadata variants |
| Hugging Face cache | `large_files/hf_cache/` | Presence check; the Python launchers force offline mode |
| Study 4–6 locked SFT checkpoint | `residual/checkpoints/sft_locked/` | Every file is checked against `residual/configs/frozen_sha256.json` |
| Full SO-101 calibration URDF | `residual/so101_new_calib.urdf` or `$SO101_URDF` | SHA256 `3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c` |

The two published SmolVLA checkpoints are **external artifacts** and are not stored in Git. Obtain the project archive
from the artifact owner, unpack it at the exact paths above, and run `check_reproducibility.py --require-assets`. The
weak 10-demo checkpoint is checked file-by-file against
[`selected_weak_sft.json`](residual/results/study2/artifacts/selected_weak_sft.json); the 100-demo locked checkpoint is
checked against [`frozen_sha256.json`](residual/configs/frozen_sha256.json). No public download URL is recorded in this
repository, so a fresh clone without the separately distributed archive is intentionally incomplete.

For the weak checkpoint, model and processor files have one accepted hash. `config.json` and `train_config.json` accept
either the historical artifact or the recorded portable-path rewrite; both accepted metadata hashes are explicit in the
manifest and do not relax the `model.safetensors` check.

This repository cannot regenerate those exact checkpoints by itself. Their `train_config.json` files record the
LeRobot 0.6.0 hyperparameters, and
[`convert_skillgen_to_lerobot.py`](residual/src/t1rl/data/convert_skillgen_to_lerobot.py) converts a complete SkillGen
run, but the selected 10-demo and 100-demo LeRobot datasets and the SmolVLA base weights are external. The local
`large_files/datasets/generated_skillgen_pink_cup/dataset.hdf5` also has no accompanying camera videos and is not either
published training set. Fine-tuning a replacement model is possible with `lerobot-train --config_path=<train_config>`,
after installing `lerobot[training]` and supplying a complete dataset/base model, but its weights and baseline score must
be treated as a new experiment rather than a reproduction of the frozen checkpoint.

The launchers are dry-run by default: inspect their printed commands first, then add `--execute`. A 1M job first trains
to the original 600k boundary and then resumes the same verified run to 1M.

| Goal | Command from repository root |
|---|---|
| Study 2 baseline | `PYTHONPATH=src python -m t1rl.loop.train --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0` |
| Critic-gate smoke | `python -m experiments.run_when_gate --gate qadv_floor --seeds 1 --gpu 0 --smoke-steps 2048 --execute` |
| Progressive, QADV-floor, or DCP-LCB; 1M × 5 | `python -m experiments.run_when_gate --gate <progressive\|qadv_floor\|dcp_lcb> --seeds 1 2 3 4 5 --gpu 0 --target 1000000 --execute` |
| Hard-union; one policy, 1M × 5 | Add `--training-distribution hard-f5b-union` to the previous command; run once per gate |
| Native or cross-gate evaluation | `python -m experiments.evaluate_when_gate --help` |
| Study 6 10 cm/far-only protocol | `residual/scripts/reproduce_far_cup.sh`; first read [RL on far cups only, 10 cm wall](residual/README.md#rl-on-far-cups-only-10-cm-wall) |

`--gpu` is the physical GPU number; inside the process it is remapped to `cuda:0`. Generated runs, Kit caches,
checkpoints, figures, and `.rd/` audit receipts are not source code. Final evaluation sets are never used for threshold
tuning or checkpoint selection.

## Reproduce the experiments

There are two intentional source boundaries:

- `src/t1rl/` is the main Study 1/2 package.
- `residual/src/t1rl/` is the frozen Study 3–6 research snapshot. Do not merge or deduplicate it against the main
  package: keeping the exact snapshot is part of experiment provenance.

The stable public interface is Python-first. Historical shell drivers that are already tracked remain inside frozen study
snapshots for provenance, but new machine-specific queue scripts are not part of the reproducibility API. The
machine-readable workflows, frozen hashes, and external assets are in
[`reproducibility/manifest.json`](reproducibility/manifest.json).

Create the two environments exactly as described in [Setup](#setup), activate `env_isaaclab`,
then run the source-only preflight:

```sh
python scripts/check_reproducibility.py --skip-assets
PYTHONPATH=src python -m pytest -q tests
```

Before launching a real run, place the separately shared files as shown below and verify every file/hash:

```sh
python scripts/check_reproducibility.py --require-assets
```

| External input | Expected location | Verification |
|---|---|---|
| Main weak SmolVLA checkpoint | `large_files/checkpoints/smolvla_weak_n10_study2/` | File hashes from `selected_weak_sft.json`, plus two pinned portable metadata variants |
| Hugging Face cache | `large_files/hf_cache/` | Presence check; the Python launchers force offline mode |
| Study 4–6 locked SFT checkpoint | `residual/checkpoints/sft_locked/` | Every file is checked against `residual/configs/frozen_sha256.json` |
| Full SO-101 calibration URDF | `residual/so101_new_calib.urdf` or `$SO101_URDF` | SHA256 `3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c` |

The two published SmolVLA checkpoints are **external artifacts** and are not stored in Git. Obtain the project archive
from the artifact owner, unpack it at the exact paths above, and run `check_reproducibility.py --require-assets`. The
weak 10-demo checkpoint is checked file-by-file against
[`selected_weak_sft.json`](residual/results/study2/artifacts/selected_weak_sft.json); the 100-demo locked checkpoint is
checked against [`frozen_sha256.json`](residual/configs/frozen_sha256.json). No public download URL is recorded in this
repository, so a fresh clone without the separately distributed archive is intentionally incomplete.

For the weak checkpoint, model and processor files have one accepted hash. `config.json` and `train_config.json` accept
either the historical artifact or the recorded portable-path rewrite; both accepted metadata hashes are explicit in the
manifest and do not relax the `model.safetensors` check.

This repository cannot regenerate those exact checkpoints by itself. Their `train_config.json` files record the
LeRobot 0.6.0 hyperparameters, and
[`convert_skillgen_to_lerobot.py`](residual/src/t1rl/data/convert_skillgen_to_lerobot.py) converts a complete SkillGen
run, but the selected 10-demo and 100-demo LeRobot datasets and the SmolVLA base weights are external. The local
`large_files/datasets/generated_skillgen_pink_cup/dataset.hdf5` also has no accompanying camera videos and is not either
published training set. Fine-tuning a replacement model is possible with `lerobot-train --config_path=<train_config>`,
after installing `lerobot[training]` and supplying a complete dataset/base model, but its weights and baseline score must
be treated as a new experiment rather than a reproduction of the frozen checkpoint.

The launchers are dry-run by default: inspect their printed commands first, then add `--execute`. A 1M job first trains
to the original 600k boundary and then resumes the same verified run to 1M.

| Goal | Command from repository root |
|---|---|
| Study 2 baseline | `PYTHONPATH=src python -m t1rl.loop.train --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0` |
| Critic-gate smoke | `python -m experiments.run_when_gate --gate qadv_floor --seeds 1 --gpu 0 --smoke-steps 2048 --execute` |
| Progressive, QADV-floor, or DCP-LCB; 1M × 5 | `python -m experiments.run_when_gate --gate <progressive\|qadv_floor\|dcp_lcb> --seeds 1 2 3 4 5 --gpu 0 --target 1000000 --execute` |
| Hard-union; one policy, 1M × 5 | Add `--training-distribution hard-f5b-union` to the previous command; run once per gate |
| Native or cross-gate evaluation | `python -m experiments.evaluate_when_gate --help` |
| Study 6 10 cm/far-only protocol | Follow `residual/results/study6/rlood_cup_h10/README_teammate.md` |

`--gpu` is the physical GPU number; inside the process it is remapped to `cuda:0`. Generated runs, Kit caches,
checkpoints, figures, and `.rd/` audit receipts are not source code. Final evaluation sets are never used for threshold
tuning or checkpoint selection.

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

## Critic-gated Residual RL（Study 3）

目前的 critic-gate 實作位於獨立的 [`residual/`](residual/) 子專案，不在 root `src/t1rl/rl/agents/` API 中。
以下是新增或重跑 gate 時應遵守的介面與規範。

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
| 可重現的 training plan / launcher | [`experiments/run_when_gate.py`](experiments/run_when_gate.py) |
| Native / cross-gate evaluation launcher | [`experiments/evaluate_when_gate.py`](experiments/evaluate_when_gate.py) |
| 完成驗證、統計與 curves | [`scripts/summarize_scaled_gate_1m.py`](scripts/summarize_scaled_gate_1m.py) |
| 三組 direct/evaluation-gate comparison | [`scripts/summarize_primary_gate_comparison.py`](scripts/summarize_primary_gate_comparison.py) |
| CPU gate tests | [`tests/test_critic_gate.py`](tests/test_critic_gate.py) |

### 執行方式

先在 `env_isaaclab` 執行 smoke。沒有 `--execute` 時只印出計畫，不會佔用 GPU：

```sh
python -m experiments.run_when_gate \
  --gate qadv_floor --seeds 1 --gpu 0 --smoke-steps 2048 --execute
```

正式 QADV-floor 或 DCP-LCB experiment 使用 1M steps × seeds 1–5；launcher 會依序跑 seed，並在每個 seed 的
600k stage 完成後 resume 到 1M：

```sh
python -m experiments.run_when_gate --gate qadv_floor --seeds 1 2 3 4 5 --gpu 0 --target 1000000 --execute
python -m experiments.run_when_gate --gate dcp_lcb   --seeds 1 2 3 4 5 --gpu 0 --target 1000000 --execute
```

手動接續既有 run 時直接使用 frozen runner；`--run_dir` 與 `--kit` 都相對於 `residual/`，且新的 attempt
必須使用新的 Kit cache：

```sh
cd residual
python results/study3/ronly/run_ronly.py \
  --name RONLY-QADV-FLOOR020-R0_s1 \
  --run_dir runs/study3/when_gate_floor/<run-directory> \
  --kit cache/<new-resume-kit> \
  --checkpoint ../large_files/checkpoints/smolvla_weak_n10_study2 \
  --skip-artifact-validation --gate critic-value-target-floor \
  --training-distribution original --resume --init-portable-kit --extend-total 1000000
```

Pretrained/frozen gates 另外強制要求來源模型與 pinned SHA-256：

```sh
python -m experiments.run_when_gate --gate qadv_pretrained \
  --critic-init-model /absolute/path/to/model.pt --critic-init-sha256 <sha256> ...
```

可用的 ablation overrides 是 `--gate-threshold`、`--gate-handoff-steps`、`--gate-coverage-floor` 與
`--gate-beta`。一旦 override 任一欄位，就必須使用新的 group/run directory，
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
The file gives the tensor shapes and the order of the calls.

## Layout

```
configs/            env.yaml (task), sac.yaml, arms/ (R0, R2, R2_study1, R3), study1.yaml, study2.yaml
src/t1rl/rl/        agents/ (interface + agents), sac.py, buffer.py, reward.py, phi.py   ← the RL code
src/t1rl/loop/      train.py (training + evaluation), chunk_env.py (the env, one decision at a time)
src/t1rl/envs/      Isaac Lab task T1-SO101-RL-v0 and the stage machine
src/t1rl/vla/       SmolVLA server, shared-memory protocol, client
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

The Python experiment launchers use this repo's `large_files/hf_cache` and force Hugging Face/Transformers offline mode.
For a direct module invocation, set `HF_HOME`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1` explicitly.

Note: Isaac Lab loads the robot USD from the Isaac Nucleus server.
One RTX 5090 (32 GB) runs the 16 envs and the SmolVLA server.

## Run

1. Train the default agent in the study-2 setting (weak SmolVLA start, sparse reward, seed 0):

   ```sh
   PYTHONPATH=src python -m t1rl.loop.train \
     --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0
   ```

2. To evaluate only the start checkpoint, run:

   ```sh
   PYTHONPATH=src python -m t1rl.loop.train \
     --config configs/study2.yaml --agent zero_noise --eval-only --out runs/start_eval
   ```

3. To run the CPU tests, run:

   ```sh
   PYTHONPATH=src python -m pytest -q tests
   ```

4. To run the P0 fixed Cartesian-offset diagnostic, explicitly declare the
   direction and coordinate frame used by the pilot experiment:

   ```sh
   PYTHONPATH=src python -m t1rl.loop.p0 --direction 1 0 0 --frame env --out runs/p0_env_x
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

## Notes

- The root package does not include residual RL. The residual RL code is in `residual/`, a separate subproject with its own `src/t1rl`.
- Caution: The root package was not tested on a GPU. Before you use it for results, run one short job (`--total 50000`).
