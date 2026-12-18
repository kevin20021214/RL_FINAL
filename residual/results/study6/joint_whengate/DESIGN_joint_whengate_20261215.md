# Study 6: joint model with the teammate's three training gates (pre-registration, 2026-12-15)

This file registers the training, the evaluation and the reading rules before any GPU run. The drivers start only when this
file and the code of this folder are committed and equal to HEAD.

## 0. In one sentence

We train the joint model `A1000h` again three times over (5 models per rule), each time with one of the teammate's three
training rules that decide, at every training decision, whether the residual is added. Then we test the 15 new models on the
same 240 items with an 18 cm wall.

## 1. Request

Transcript `<transcript folder>/1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl`.

Line 6749 (2026-12-15T06:26:26Z), the user:

```text
---8<---
https://github.com/kevin20021214/RL_FINAL/tree/When-gate 幫我把這個branch pull 下來 但不要覆蓋到我自己的 然後按照他的三種 training critic gate的方式 幫我加到resdiual  +dsrl的部份弄看看
---8<---
```

Line 6834 (2026-12-15T06:28:21Z), the user's answers in a question dialog (the questions were written by the executor, the
choices are the user's):

```text
---8<---
"When-gate 分支裡的訓練開關不只三種（程式裡登記了 7 種設定）。你說的「三種」是哪三種？"="程式裡的三種規則", "他的開關是加在「只學關節微調、VLA 雜訊固定為 0」的模型上。你說的「residual + dsrl 的部份」，要加在我們哪一種模型上？"="「一起學」模型 (Recommended)", "三種開關都要重新訓練。每個「一起學」模型練 100 萬步約 80 分鐘。訓練規模要多大？（評估另計，每種開關約 1.5 小時）"="每種 5 個模型 (Recommended)", "訓練時的牆高要用哪一種？測試一樣用 18 公分牆的 240 題。"="牆高 4–20 公分 (Recommended)"
---8<---
```

### 1.1 Reading of the request (the reviewer's, not the user's words)

- "The three rules in the code" = the three modes of the teammate's `residual/src/t1rl/rl/critic_gate.py` (`value`,
  `uncertainty_high`, `lcb`). Each mode is used by one arm of his `run_ronly.py` `GATES` table: `critic-value`,
  `critic-uncertainty-high`, `critic-lcb-target-floor`. We port these three arms with their settings.
- "The joint model" = our `A1000h`: the actor outputs the VLA noise w (32 numbers) and the residual a_r (5 numbers), and
  both are learned together. The teammate's gates sit on a residual-only model with the VLA noise fixed at 0.
- 5 models per rule (seeds 1-5), walls 0.04-0.20 m in training, 1,000,000 steps, as `A1000h`.
- The teammate's branch is read from a read-only checkout (`<data>/RL_FINAL_When-gate`). Nothing is imported from
  it; the rules are re-written here.

## 2. Training

### 2.1 The three rules

At each training decision the actor samples a = [w, a_r]. For the 10 critics of the scorer:
delta_i = Q_i(s, [w, a_r]) - Q_i(s, [w, 0]); mu = mean over i; sigma = std over i with ddof 0 (the teammate's
`critic_gate.score` uses `unbiased=False`; our older gates use ddof 1, which is not used here).

| Run name | Teammate's arm | Scorer | Before the hand-over | After the hand-over (training) |
| :-- | :-- | :-- | :-- | :-- |
| `AQ1000h_s<k>` | `critic-value` | online critic | until the first critic update: the frozen progressive rule | on = mu > 0 |
| `AU1000h_s<k>` | `critic-uncertainty-high` | online critic | same as Q | on = sigma > 0.025 |
| `AL1000h_s<k>` | `critic-lcb-target-floor` | SAC target critic | env_steps < 100,000: the frozen progressive rule | confident = mu - 0.5 sigma > 0; coverage = not confident and u < 0.20; on = confident or coverage |

- Frozen progressive rule (as `A1000h`): on = gate_rng.random(16) < min(1, env_steps / 100,000), with
  gate_rng = `np.random.default_rng([seed, 5])` (the frozen `DSRLX.gate_rng`).
- Random draws, as in the teammate's `DSRLCriticGate._act`: gate_rng gives the bootstrap draw (16 values, all arms) and, for
  L after the hand-over, u (16 values per decision, drawn for every env, also for confident ones). In the Q / U gate branch
  nothing is drawn. No other generator is used by the gate. There is no forced 10% share and no second generator (that
  belongs to our older gate `AG1000h`, not to the teammate's rules).
- Off decision: the executed chunk is the VLA chunk; the replay row stores a_r = 0 and keeps w (as the frozen progressive
  rule and `AG1000h`). The teammate zeroes his whole action because his action is the residual only.
- Critic input: as `AG1000h` and the frozen SAC batch: features rounded through bfloat16 (as stored in the replay buffer),
  low_c = [low, privileged state, one-hot stage], action in the actor's units. The teammate passes the features without
  the bfloat16 rounding; we keep our training batch convention.
- mu and sigma are computed and logged at every training decision, also before the hand-over (there they decide nothing).

### 2.2 First critic update and the hand-over

The teammate's `critic_trained` is `n_critic > 0`. Our frozen trainer has the same counter (`DSRL.c["n_critic"]`, increased by
`_update`). `_update` runs inside `_act` (the `during` call, before the actor samples), so the counter read by the gate
already includes this chunk's updates, in the same order as the teammate's code. Updates start when the buffer holds 2,000
rows (`warmup_decisions`); each training chunk adds 16 rows, so the first update happens in the decision at env_steps 32,000
(125 chunks). This is read off `runs/study6/highwall_train/A1000h_s1/logs/train.jsonl`: the first row has `step` 64 at
`env_steps` 32,000; and the A900_s1 checkpoint at 900,096 steps has n_critic 217,024 = 64 x (900,096 - 32,000) / 256.
So Q and U use the progressive rule for env_steps 0-31,744 (eps up to 0.317) and their own rule from 32,000 on. L uses the
progressive rule until 99,840 and its own rule from 100,096 on (the first decision at or after 100,000).

### 2.3 UNC threshold (the reviewer's choice)

The teammate's 0.05 was set from his own critic's statistics: "approximately the replay mean, between the median 0.033 and
p75 0.068 of delta-Q std" at a 550k checkpoint of his baseline. Our joint critic disagrees less. The reviewer applied the
same method to our data: sigma (ddof 0) at the training decisions of `AG1000h_s1..5` with 500,000 <= env_steps <= 600,000,
pooled (31,200 decisions): mean 0.0258, median 0.0157, p75 0.0322; share above 0.05 = 13.5%, above 0.025 = 33.2% (per model
the share above 0.05 is 2.5%, 51.3%, 6.5%, 3.3%, 3.9%). The ported threshold is therefore 0.025 (about the mean, between the
median and p75, as his). 0.05 copied literally would leave the residual off on most decisions (off on 93-97% of the
decisions of 4 of the 5 models). `calib_unc_s6wg.py` reproduces these numbers (`calib_unc_s6wg_output.txt`).

Expected open shares, read off the `AG1000h` logs before this run (only a guide: the new rules change the data the critics
see, and L uses the target critic): Q about 80%; U about 5-8% at 100,000-200,000 steps and 15-34% later (one model up to
78%); L about 41-63% before coverage, about 50-70% with coverage. The U arm may leave the residual off on most training
decisions, mostly early. This is a property of the rule and is reported as a result, not fixed.

### 2.4 What differs from the teammate's setting

- Model: the joint model (learned VLA noise w + residual), not residual-only with zero noise. The gate scores only the
  residual part; w is always executed.
- Training walls 0.04-0.20 m (`A1000h`), 1,000,000 steps; his runs used his own distributions and lengths.
- UNC threshold 0.025 instead of 0.05 (section 2.3).
- Critic input with bfloat16-rounded features (section 2.1).
- The training runs' own dev evaluations (every 50,000 steps, 120 dev items `results/study4/conds/f5b_dev_n120.json`) stay
  as in `A1000h` and `AG1000h`: deterministic actor, residual always on, no critic call (asserted per evaluation). The
  teammate's "native" evaluation applies the gate there. We keep ours so the dev curves stay comparable with `A1000h` and
  `AG1000h`; the gate at evaluation is tested on the 18 cm items (section 3).
- Our evaluation protocol (section 3), not his.

### 2.5 Everything else

Same as `A1000h_s<k>`: seed and env seed k, hyperparameters, walls 0.04-0.20 m, 1,000,000 steps, evaluation and checkpoint
every 50,000 steps on the 120 dev items. The CPU test compares the configs key by key: only names, paths, the config key
`when_gate` and the hashes of the 2 new files differ. How: the wrapper `run_s6wg_train.py` replaces the training class in
memory (`run_s6h_train.patch_a1000()`, then the frozen runner's class factory is wrapped); no frozen file changes on disk.
Every training decision is logged in `logs/train_gate.jsonl` (one row per chunk, lists over the 16 envs: env_steps, phase,
n_critic, stage, on, confident, coverage, a_mean, a_std with ddof 0; non-finite values -> null). Output
`runs/study6/joint_whengate/train/<NAME>/`.

### 2.6 Smoke

One run per arm, `AQ1000h_s0`, `AU1000h_s0`, `AL1000h_s0`, 10,240 steps, output `runs/study6/joint_whengate/train_smoke/`.
The frozen smoke uses a warm-up of 64 rows, so Q and U pass the first critic update at 1,024 steps. For L the hand-over is
moved to 5,120 steps (formal 100,000) so the gate phase is entered; the config records it (`when_gate.handoff_step`,
`when_gate.smoke_override`).

### 2.7 Health check and stop rules

- After each run `check_s6wg_train.py`: the `A1000h` health checks (frozen check, high-wall config, a wall above 0.14 m,
  1,000k checkpoint) plus, from `train_gate.jsonl`: one row per chunk, finite values, n_critic never falling; phases in
  order (Q / U: bootstrap exactly where n_critic == 0 and the first gate row at 32,000; L: bootstrap exactly below
  the hand-over); no coverage in bootstrap rows; confident == the rule recomputed on every row; Q / U: on == confident in the
  gate phase, no coverage; L: on == confident or coverage, coverage only where not confident, coverage share of the rejected
  gate decisions within 4 binomial standard errors of 0.20; the final buffer's rows with a_r == 0 == the off decisions.
- The open share is reported, not checked: a rule that keeps the residual mostly off is a result.
- Any failed item: the driver writes a line ending in `; stop` and stops. No retry, no rescue run, no model dropped.
- One arm per driver call, seeds in order, one GPU job at a time, shared-GPU launcher
  (`results/study6/common/run_gpu_s6_shared.py`, `results/study6/common/GPU_SHARING_20261211.md`).

## 3. Evaluation

- Checkpoints: the 1,000k checkpoint of each model. After an arm's 5 runs pass, `pin_ckpts_s6wg.py --arm X` writes their
  sha256 into `CKPT_PINS_s6wg_<X>.json`; the reviewer commits it; only then the arm is evaluated. No checkpoint is chosen by
  any result.
- Items: `results/study6/fixed_wall/conds/fixwall_test_h180_n240.json` (sha256
  `bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a`), 240 items, 18 cm wall.
- Evaluator: `eval_s6wg.py` = `results/study6/joint_gate/eval_s6j.py` `run` (deterministic actor, env seed r1 = k,
  r2 = 100 + k) on the pinned checkpoint, three modes in this order in one process:
  - `always_on`: residual on every decision (frozen path);
  - `lcb05`: the frozen evaluation gate, unchanged (mean - 0.5 std (ddof 1) of the online critic > 0), so the numbers line up
    with `A1000h` and `AG1000h`;
  - `native`: the arm's own training rule without coverage: Q mu > 0 (online critic), U sigma > 0.025 (online critic),
    L mu - 0.5 sigma > 0 (target critic); ddof 0. `eval_s6j` loads only the online critic. For L the evaluator loads the
    checkpoint's `target` state dict into the SAC target network at the first native decision, after re-hashing the
    checkpoint against the pin. dec_log rows of `native` hold mode, scorer, stage, on, a_mean, a_std (ddof 0) for a recount.
  `eval_s6j.run` has one per-mode check that only `lcb05` may close the residual; the evaluator compiles `eval_s6j.run` in
  memory with that one line extended to `native` (the CPU test checks that no other line changes).
- Jobs: 5 models x 2 repeats = 10 shards per arm (about 13 minutes each). Smoke: model 1 repeat 1 on the first 16 items of
  `results/study6/fixed_wall/conds/calib_dev_h160.json`. Output `runs/study6/joint_whengate/eval/A<X>1000h_s<k>_r<r>/`
  (smoke `.../eval_smoke/`). The driver runs `analyze_s6wg.py --arm X` at the end.

## 4. Reading rules (written before any run)

Unit = one model (480 = 240 items x 2 repeats). Strict success. All numbers descriptive, uncorrected. Each arm is read on its
own.

- Primary (per arm): the arm with the residual always on minus `A1000h` always on (no training gate; 247, 390, 253, 346, 366
  of 480; 1602/2400). Two groups of 5 independent trainings, Welch 95% interval. Interval excludes 0 -> 「有差別（正）」 or
  「有差別（負）」, else 「看不出差別」. Same statistic as Question 1 of the `joint_traingate` design.
- Secondary A (per arm): `native` minus always on, paired by model, 95% t interval with 4 degrees of freedom. Interval
  excludes 0 and at least 4 of 5 models share the sign of the mean -> 「有效果（正）」 or 「有效果（負）」, else 「看不出效果」.
- Secondary B (per arm): `lcb05` minus always on, same paired rule.
- Numbers only (no verdict): against `AG1000h` (345, 253, 345, 294, 346 of 480; 1583/2400; with `lcb05` 1380/2400); the three
  arms next to each other; `native` minus `lcb05`; residual-on share in training per 100,000-step bin and at evaluation
  (pooled and by stage); dev curves next to `A1000h` and `AG1000h`; models below 5%; failure types.
- No model is dropped, no rescue run.

## 5. GPU time

Training 15 x about 85 minutes, about 21 hours (3 driver calls of about 7 hours). Evaluation 3 x 10 shards x about 13 minutes,
about 6.5 hours. Smokes about 3 x 15 minutes for training and 3 x 5 minutes for evaluation.

## 6. Limits (the report must say them)

- The 240 items at 18 cm are not blind. This experiment uses them 3 times (one per arm), the 13th to 15th use.
- The reference numbers (`A1000h`, `AG1000h`) come from other processes on 2026-12-12; rerunning a model changes its count by
  about 0-10 items.
- 5 trainings per arm. Trainings with the same seed are identical up to the first decision where the rules differ (Q / U:
  32,000 steps; L: 100,000), then they differ; they are not paired.
- The teammate's rules were made for a residual-only model with zero VLA noise and his own critic; here they act on the
  joint model. The UNC threshold is the reviewer's calibration on `AG1000h`, not the teammate's 0.05.
- The online critic scores the gate of Q and U while it is being trained; the target critic (L) lags it.
- The critics read privileged simulator state (true wall position and height); the gates are simulator diagnostics.
- The base SmolVLA saw only 8-10 cm walls and is not retrained.

## 7. Files

- `DESIGN_joint_whengate_20261215.md` (this file)
- `run_s6wg_train.py`: training wrapper (rules `confident`, `decide`; class `WhenGateM6`; config key `when_gate`)
- `check_s6wg_train.py`: health check after each run -> `<run>/check_s6wg_train.json`
- `run_s6wg_train_shared.sh`: training driver, `--arm Q|U|L [--seeds 1,2,3,4,5] [--smoke] [--dry-run DIR]`
- `pin_ckpts_s6wg.py`: `--arm X` -> `CKPT_PINS_s6wg_<X>.json`
- `eval_s6wg.py`: one evaluation shard, `--arm X --seed k --rep r [--smoke] --kit K`
- `run_s6wg_eval_shared.sh`: evaluation driver, `--arm X [--smoke] [--dry-run DIR]`
- `analyze_s6wg.py`: `[--arm X] [--smoke]` -> `runs/study6/joint_whengate/analysis_s6wg_<X>.json`,
  `report_s6wg_<X>_fragment.md`; without `--arm`: all complete arms and a between-arms table (`analysis_s6wg_all.json`,
  `report_s6wg_all_fragment.md`)
- `calib_unc_s6wg.py`, `calib_unc_s6wg_output.txt`: the UNC calibration of section 2.3
- `test_s6wg.py`, `test_s6wg_output.txt`: CPU tests (the driver part only with `S6WG_RUN_DRIVER=1`)

## Amendment 1 (2026-12-15 15:10)

Sections 0-7 above stay as they were written. Where this amendment differs from them, this amendment applies.

### A1.1 Why

The teammate told the user that he mainly has two gates. His README (branch When-gate, HEAD `70aa981`) says:

```text
---8<---
目前 1M×5 結果：QADV-floor 是 development performance candidate；DCP-LCB 用較低 intervention 換取小幅 observed mean success tradeoff
---8<---
```

In his registry `QADV-floor` is `critic-value-target-floor` and `DCP-LCB` is `critic-lcb-target-floor`. Of the three arms we
first chose (Q, U, L), only L is one of these two.

User messages (transcript `1e7b2fe6`):

- Line 7386: 「它跟我說主要只有兩個  可以幫我看一下他最近設計效果比較好的兩個是什麼嗎」
- Line 7443 (sent while the executor was reading the branch): 「他是說它用train critic gate」
- Line 7456, the answer to the executor's question on how to go on: 「改跑他的兩種 (Recommended)」

### A1.2 What changes

- Arms that are run: F (the teammate's QADV-floor) first, then L (his DCP-LCB), 5 models each (seeds 1-5).
- Arms Q (`critic-value`, online critic, mu > 0) and U (`critic-uncertainty-high`, online critic, sigma > 0.025) are not
  run. Their code stays in the files, unused.
- Arm F, run names `AF1000h_s<k>` (k = 1-5; smoke `AF1000h_s0`), is the teammate's entry
  `"critic-value-target-floor": {"mode": "value", "threshold": 0.0, "score_source": "target", "handoff_steps": 100000,
  "coverage_floor": 0.20}`. It is arm L with beta = 0:
  - scorer: the SAC target critic; mu and sigma (ddof 0) over its 10 critics, both logged at every training decision;
  - while env_steps < 100,000 (smoke 5,120, the same hand-over as L): the frozen progressive rule ("bootstrap" phase);
  - after that: confident = mu > 0; coverage = not confident and u < 0.20 (u from gate_rng, 16 draws per decision, as L);
    on = confident or coverage;
  - evaluation mode `native`: the target critic loaded from the checkpoint's `target` state dict (as L), rule mu > 0, no
    coverage.
- F and L differ only on decisions with 0 < mu <= 0.5 sigma: F counts them as confident, L does not.
- Files for F follow the per-arm pattern: kit caches `cache/kit_s6wg_AF1000h_s<k>` and `cache/kit_s6wg_eval_F_s<k>_r<r>`,
  output `runs/study6/joint_whengate/train/AF1000h_s<k>/` and `runs/study6/joint_whengate/eval/AF1000h_s<k>_r<r>/`, pins
  `CKPT_PINS_s6wg_F.json`, analysis `analysis_s6wg_F.json` and `report_s6wg_F_fragment.md`.
- Everything else is unchanged: training walls 0.04-0.20 m, 1,000,000 steps, seeds 1-5, the health check of section 2.7
  (for F with the L items: bootstrap exactly below the hand-over, coverage only on rejected decisions, coverage share within
  4 binomial standard errors of 0.20), the three evaluation modes (`always_on`, `lcb05`, `native`) on the same 240 items,
  and the reading rules of section 4, applied to each arm on its own.

### A1.3 What happened to the first chain

- Training smokes passed: Q at 14:52, L at 14:54, U at 14:57.
- The training of arm Q started at 14:57:43 and was stopped by hand at 15:08:14, during run `AQ1000h_s1`. That run is
  incomplete. None of its checkpoints is used, and it is not evaluated.
- No evaluation was run, so that chain did not use the 240-item test set.
- Its outputs are kept and were moved aside before the second chain: `runs/study6/joint_whengate/train_chain14_stopped/`,
  `runs/study6/joint_whengate/train_smoke_chain14/`, the chain log `runs/study6/joint_whengate/log_chain14_stopped.txt`, and
  the smoke Kit copy of arm L renamed to `cache/kit_s6wg_chain14_smoke_AL1000h_s0`. The second chain runs the training
  smoke of F and of L again, because the training code changed.

### A1.4 Test-set use counts

The 240 items at 18 cm (not blind) are used once per arm: arm F is the 13th use and arm L the 14th use. (Section 6 says
"the 13th to 15th use"; that was for three arms.)

### A1.5 Numbers only: F - L

Next to the per-arm reading: F minus L for each evaluation mode (`always_on`, `lcb05`, `native`), two groups of 5
independent trainings, Welch 95% interval, model success rate of 480 as the unit. Numbers only, no verdict.
`analyze_s6wg.py` without `--arm` writes it (`analysis_s6wg_all.json` key `between`, and the last line of
`report_s6wg_all_fragment.md`), together with one line that names the arms without complete data (here Q and U).

## Amendment 2 (2026-12-15 15:30)

Sections 0-7 and Amendment 1 stay as they were written. Where this amendment differs from them, this amendment applies.

### A2.1 Why

The user (transcript `1e7b2fe6`, line 7650, sent while the executor was committing Amendment 1):

```text
---8<---
QADV-floor 跟 DCP-LCB beta先 0.5 (時間夠連1.0 也一起跑
---8<---
```

`QADV-floor` is arm F and `DCP-LCB` with beta 0.5 is arm L. The teammate's registry also has DCP-LCB with beta 1.0:
`critic-lcb100-target-floor`. This amendment adds it as arm M.

### A2.2 What changes

- Arms are run in the order F, then L, then M, 5 models each (seeds 1-5).
- M runs only if time allows. It is last, so the user can cancel it without touching F or L. The final report is due
  2026-12-24.
- Arm M, run names `AM1000h_s<k>` (k = 1-5; smoke `AM1000h_s0`), is the teammate's entry
  `"critic-lcb100-target-floor": {"mode": "lcb", "threshold": 0.0, "beta": 1.0, "score_source": "target",
  "handoff_steps": 100000, "coverage_floor": 0.20}`. It is arm L with beta 1.0 in place of 0.5:
  - scorer: the SAC target critic; mu and sigma (ddof 0) over its 10 critics, both logged at every training decision;
  - while env_steps < 100,000 (smoke 5,120, the same hand-over as L and F): the frozen progressive rule ("bootstrap" phase);
  - after that: confident = mu - 1.0 sigma > 0; coverage = not confident and u < 0.20 (u from gate_rng, 16 draws per
    decision, as L); on = confident or coverage;
  - evaluation mode `native`: the target critic loaded from the checkpoint's `target` state dict (as L), rule
    mu - sigma > 0, no coverage.
- M and L differ only on decisions with 0.5 sigma < mu <= sigma: L counts them as confident, M does not. So M keeps the
  residual on less often than L.
- Files for M follow the per-arm pattern with the letter M: kit caches `cache/kit_s6wg_AM1000h_s<k>` and
  `cache/kit_s6wg_eval_M_s<k>_r<r>`, output `runs/study6/joint_whengate/train/AM1000h_s<k>/` and
  `runs/study6/joint_whengate/eval/AM1000h_s<k>_r<r>/`, pins `CKPT_PINS_s6wg_M.json`, analysis `analysis_s6wg_M.json` and
  `report_s6wg_M_fragment.md`.
- In the code, the L rule now reads its beta (0.5) from the arm table, like M (1.0). For L the number and the rule are the
  same as before: mu - 0.5 sigma > 0.
- Everything else is unchanged: training walls 0.04-0.20 m, 1,000,000 steps, seeds 1-5, the health check of section 2.7
  (for M with the L items), the three evaluation modes on the same 240 items, and the reading rules of section 4, applied
  to each arm on its own.

### A2.3 Test-set use counts

Arm M, if it runs, is the 15th use of the 240 items at 18 cm (F 13th, L 14th, as in A1.4).

### A2.4 Numbers only: M - L

M minus L for each evaluation mode, computed as F - L in A1.5 (two groups of 5 independent trainings, Welch 95%, numbers
only, no verdict), written only when both M and L are complete. F - L stays as in A1.5. `analysis_s6wg_all.json` key
`between` holds `F_minus_L` and `M_minus_L`; the arms without complete data are named in one line.
