# Residual RL experiments

Start with the [environment and asset setup](../README.md#setup). Run commands on this page from `residual/`.
Both shell drivers skip existing outputs. Check any interrupted stage before restarting and move incomplete outputs aside.

## Critic gate on SO-101 Bench

Run `scripts/reproduce_bench_gate.sh` for the full pipeline. Set `SEEDS="1 2"` for a subset of stage 2.

| Step | Code | Output in `runs/bench_bin1/` |
|---|---|---|
| Train SmolVLA on the demonstrations and select the checkpoint | `results/bench_bin1/` | `bc/`, `base/` |
| RL stage 1 on the toothbrush: DSRL noise and joint residual in one SAC policy | `results/bench_joint2/` | `toothbrush/joint2_s1/` |
| Train the position network, record the teacher and teach the actor | `results/bench_joint3/` | `toothbrush/teacher/`, `pose_head.pt`, `taught.pt` |
| RL stage 2 on the toothbrush, 5 seeds | `results/bench_joint3/` | `toothbrush/joint3_s<seed>/` |
| Test without and with the gate, on the toothbrush and on the 16 known objects | `results/bench_gate/` | `toothbrush/gate/` |

The gate uses the 10 critics of the RL policy. For each critic i, `d_i = Q_i(s, RL action) - Q_i(s, no RL action)`.

| Mode | The RL action is used if |
|---|---|
| `always` | always |
| `lcb` | mean(d) - 0.5 · std(d) > 0 |
| `mean` | mean(d) > 0 |

If the gate is closed, the robot executes SmolVLA alone.

### Gate in training

The gate can also decide during RL stage 2. To train and test these models too, set `TRAIN_GATES`:

```bash
TRAIN_GATES="mean lcb" scripts/reproduce_bench_gate.sh
```

| Value | The RL action is used in training if | Tests of each model |
|---|---|---|
| `mean` | mean(d) > 0 | `always`, `mean` |
| `lcb` | mean(d) - 0.5 · std(d) > 0 | `always`, `lcb` |

The gate starts after 50,000 env steps and uses the target critics. In 20 % of the decisions that the gate rejects, the RL action is used all the same.
The models and their tests are in `toothbrush/train_<value>/`. The table at the end compares them with the models that were trained without the gate.

## Cup task

The [RONLY trainer](results/study3/ronly/run_ronly.py) fixes SmolVLA noise at zero. Every 16 simulator steps the actor proposes five joint offsets bounded by ±0.20 rad. The first 16 targets in the 50-step chunk receive the same offsets. The gripper stays unchanged. Replay stores the executed residual, including zero when the gate closes.

For each critic, compute `d_i = Q_i(s, proposal) − Q_i(s, 0)`. Let μ and σ be the ensemble mean and standard deviation of these differences. Cup critics use privileged simulator state, which limits direct deployment on a robot.

| Training argument | Rule |
|---|---|
| `progressive` | Apply with probability min(1, steps / 100000) during training and always at evaluation |
| `mean` | After 100k steps, accept when μ > 0 |
| `lcb` | After 100k steps, accept when μ − 0.5σ > 0 |
| `lcb_b100` | Same rule with penalty coefficient 1.0 |

The last three use progressive warm-up and fresh target critics. During training, each rejected proposal gets a 20% chance of execution. Evaluation uses the deterministic rule after handoff.
See [gate scores](src/t1rl/rl/critic_gate.py), [trainer](results/study3/ronly/dsrl_critic_gate.py) and [training commands](../README.md#training).

## Hard-union training environment

`configs/env_hard_f5b.yaml` is an opt-in training reset distribution. It keeps the original training support and extends it enough to contain all 120 F5-BRIDGE conditions:

| Reset variable | Original training | Hard-union training |
|---|---:|---:|
| `wall_y` | `[-0.21,-0.17]` | `[-0.215,-0.165]` |
| `wall_height` | `[0.05,0.13]` | `[0.04,0.14]` |
| `cup_x` | `[0.79,0.95]` | `[0.79,1.05]` |
| `cup_clearance` | `[0.05,0.13]` | `[0.05,0.14]` |
| six joint offsets | `[-0.1,0.1]` each | unchanged |

Resets sample each variable independently and uniformly. Hard-union covers all 120 F5-BRIDGE placements without replaying the fixed list. Select it with `--training-distribution hard-f5b-union`.

For the online-critic ablation without a floor, use `mean_no_floor`. The launcher accepts the original names `qadv` (no floor), `qadv_floor` (Mean) and `dcp_lcb` (LCB). Checkpoint group IDs and evaluation keys retain their original names for compatibility.

## Evaluation sets

The [evaluation launcher](../README.md#evaluation) defaults to the original development set even for Hard-union runs. Pass one of these paths to `--conditions` to choose the evaluation distribution.

| Set | Path relative to `residual/` |
|---|---|
| Original development | `results/study3/m5/dev_conds.json` |
| F5-BRIDGE development, used during Hard-union training | `results/study4/conds/f5b_dev_n120.json` |
| Fixed 18 cm wall | `results/study6/conds/fixwall_test_h180_n240.json` |
| Near and far cups | `results/study6/rlood_cup/conds/rlood_cup_n240.json` |

## RL on far cups only, 10 cm wall

RL trains only on far cups (`cup_x` 0.91–1.05 m). The evaluation uses 120 near and 120 far placements. All walls are 10 cm high.

| Model | Training |
|---|---|
| `Aq1000h_s<k>` | Joint model, residual always on after 100,000 steps |
| `ALq1000h_s<k>` | Joint model with the LCB gate (beta 0.5) in training |
| `AFq1000h_s<k>` | Joint model with the Mean gate in training |

For new training, keep the reference checkpoint pins separate from the new models. In a fresh clone, move the reference file once before training. Keep the new pins in place when continuing a partial run.

```bash
export SO101_URDF="$PWD/so101_new_calib.urdf"
export T1RL_HF_HOME="$PWD/../large_files/hf_cache"
python ../scripts/check_reproducibility.py --workflow study6-rlood-h10 --require-assets
mv -n results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json ../large_files/reference_s6rq_pins.json
scripts/reproduce_far_cup.sh
```

The driver evaluates SmolVLA alone and each of the 15 models twice. The full comparison goes to `runs/study6/rlood_cup_h10/analysis_s6rq.json`. To run a subset use `MODELS=Aq SEEDS="1 2" scripts/reproduce_far_cup.sh`. The final analysis requires all models.
