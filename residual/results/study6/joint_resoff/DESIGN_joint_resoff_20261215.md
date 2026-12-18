# Study 6: the joint model with the residual switched off (2026-12-15)

Evaluation only. No training.

## 1. Request

Reviewer's question to the user, 2026-12-15:

> 要不要在目前這個實驗跑完之後，加跑「一起學模型把微調整個關掉」的評估？

User's answer, transcript `1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl` line 5865:

> 好 跑完之後也加跑

The user approved one thing: evaluate the joint model with the residual switched off, after the experiment that runs now. Everything else in this document is the reviewer's reading of that request (models, item sets, the dev part, the base reference, the reading rules). The user can change any of it.

Purpose (the reviewer's hypothesis): in the joint model the noise part `w` is co-adapted with the residual `a_r`. Then the noise part alone (residual forced to 0) is not a usable policy. This would explain why the evaluation gate, which switches the residual off on part of the decisions, lowers the joint model's success (18 cm items, 1,000k: always on 1602 of 2400, gate 1139 of 2400). This run tests it.

## 2. What is evaluated

Models: the joint model `A1000h_s1..5` (class `DSRLM6`, variant `RES_a020`; one actor gives 37 numbers = 32 DSRL noise `w` + 5 residual `a_r`; 10 critics; 1,000,000 steps, walls 4-20 cm) at the pinned `p1000k` checkpoint of `results/study6/highwall_eval/CKPT_PINS.json` (`step_01000192.pt`; sha256 re-checked before loading).

Evaluator: the deterministic evaluator `results/study6/joint_gate/eval_s6j.py` (`eval_s6j.run`, block `det`), as used for the 2026-12-12 "always on" and "gate" shards of the same checkpoints (`runs/study6/highwall_eval/test/JG/det/`). The checkpoint goes into `eval_s6j`'s checkpoint table through `eval_s6h_test.redirect_jg` (the same function the 2026-12-12 run used).

New mode "residual off" (`res_off`): the actor runs exactly as in "residual always on", but its 5 residual numbers are replaced by 0 on every decision. Only the learned noise `w` steers the frozen SmolVLA.

How it is made, without editing frozen code (`eval_s6ro.py`):

- `eval_s6j.gate_cls` is replaced in memory by a subclass of the frozen `JointGateM6`. For modes `always_on` and `lcb05` it calls the frozen `_act` unchanged. For `res_off` it wraps the actor (`ZeroRes`: output columns 32-36 set to 0, `w` and log pi unchanged) and calls the frozen `_act` in its `always_on` branch; afterwards it restores the actor and the mode and writes `"mode": "res_off"` into the decision log row.
- `eval_s6j.MODES` is replaced in memory by the modes of the part (section 3).

Why the executed action equals a closed-gate decision (checked in the code and in `test_s6ro.py` part d):

- In the frozen `_act` the VLA gets `w = a[:, :32]` (`eval_s6j.py` line 127-128). `ZeroRes` does not change `w`, so the VLA chunk `raw` is the same as in the other modes.
- The executed chunk is `X.apply_res(raw, r, alpha, on, CH)` (`eval_s6j.py` line 148). `apply_res` (`results/study3/m5/dsrl_x.py` lines 63-69) changes only rows with `on & (r != 0).any(1)`; all other rows are a bit-identical copy of `raw`.
- Closed gate (`lcb05`, not passed): `on = False` -> the row is `raw`. Residual off: `on = True`, `r = 0` -> the row is `raw`. Both execute the VLA chunk for the actor's `w`.
- Test part d (real `A1000h_s1` checkpoint on CPU, fake VLA): `res_off` sends the same `w` as `always_on`, executes the VLA chunk bit for bit on all 16 rows, and equals the frozen `lcb05` chunk on every closed-gate row; `always_on` and `lcb05` through the new class equal the frozen class bit for bit.

Records that differ from a closed-gate decision (not the action): in `actions_*.npz` the column `a` holds the residual as 0 (the gate path stores the actor's residual); in `dec_log.json`, `"on"` is the `apply_res` flag and is `True` (it changes nothing because `r = 0`), so `on_k == dec_n` in `mode_meta.json`, as the frozen run loop requires for every mode other than `lcb05`.

## 3. Parts

Environment seeds as `eval_s6j.env_seed`: repeat 1 = `k`, repeat 2 = `100 + k`.

- Part T, 18 cm test items: `results/study6/fixed_wall/conds/fixwall_test_h180_n240.json` (sha256 `bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a`, pinned in `eval_s6j.load_conds`), 240 items, wall 18 cm. This is its twelfth use. Models 1-5, repeats 1 and 2, mode `res_off` only = 10 shards. Same items, item order and seeds as the 2026-12-12 always-on and gate shards, so the three modes pair by model and by item. Output `runs/study6/joint_resoff/eval/T/A900_s<k>_r<r>/`.
- Part D, dev items (added by the reviewer, not in the user's words: on the 18 cm items the base model is already at 2%, so "below the base model" cannot show there): `results/study4/conds/f5b_dev_n120.json` (sha256 `23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718`), 120 items, walls 4-14 cm; the items every training run evaluates on every 50,000 steps. Loaded with the frozen `eval_s6t.load_conditions("dev")`, which pins this sha256; no wrapping was needed. Models 1-5, repeat 1 (env seed `k`), modes `always_on` then `res_off` in one shard = 5 shards. Output `runs/study6/joint_resoff/eval/D/A900_s<k>_r1/`.
- Smoke: seed 1, repeat 1, first 16 items of `results/study6/fixed_wall/conds/calib_dev_h160.json`, modes `always_on` then `res_off`. Output `runs/study6/joint_resoff/eval_smoke/S/A900_s1_r1/`.

The frozen evaluator writes the folder and status name `A900_s<k>`; `status.json` `"checkpoint"` names the `A1000h` file and the analysis checks it equals the pin. Ledger names `s6ro_eval_T_s<k>_r<r>`, `s6ro_eval_D_s<k>_r1`, `s6ro_eval_smoke_s1_r1`; Kit copies `cache/kit_<ledger name>`.

### Base reference on the dev items (no base shard is run)

Existing evaluations of the frozen base on the same 120 dev items (`f5b_dev_n120.json`, sha256 `23fcb2fc…`), from the step-0 evaluation of training runs (strict successes of 120):

| Runs | Policy at step 0 | Counts |
| :--- | :--- | :--- |
| `runs/study6/highwall_train/A1000h_s1..5` | zero-initialised `DSRLM6` actor: `a = 0` exactly (checked in `eval/actions_00000000.npz`: all 37 numbers 0, executed == VLA chunk) = frozen SmolVLA with noise `w = 0`, residual 0; env seed `k`; frozen `DSRLX.evaluate` | 22, 27, 26, 25, 22 (122/600) |
| `runs/study6/highwall_train/S1h_s1..5` | stage-1 noise-only policy (32 outputs), `zero_init_actor: true` in `config.yaml`, so `w = 0`; no actions file to check | 22, 27, 20, 25, 23 |
| `runs/study6/twostage_wall18/train/S1w18_s1..5` | as `S1h` (config only) | 24, 28, 27, 25, 24 |
| `runs/study6/joint_traingate/train/AG1000h_s1..5` | as `A1000h` (actions file: `a = 0`) | 21, 27, 26, 24, 26 |
| `runs/study6/joint_wall18/train/A1000w18_s1..5`, `joint_wall18_reseed/train/A1000w18_s6` | as `A1000h` (actions file: `a = 0`) | 30, 27, 21, 27, 25; 26 |
| `runs/study6/train_a900/A900_s1..5` | as `A1000h` (actions file: `a = 0`) | 27, 23, 24, 26, 27 |
| `runs/study4/dev_ablation_A/A_s1..3/sft0` | `sft0` tag: zero head (actions file: `a = 0`) | 26, 27, 28 |
| `runs/study5/s1_inner/eval_s1/dev/sft0`, `eval_s2/dev/sft0` | `sft0` tag; no actions file to check | 25, 26 |
| `runs/study6/highwall_train/Wh_s1..5`, `twostage_wall18/train/Ww18_s1..5` (and study 4/5 `W`, `B` arms) | not the base: the `Wh` step-0 actions have `|a|` up to 1.5 (not a zero head); step-0 counts 2 to 35 | not used |

No existing number uses random Gaussian noise for the base; every base number above is "frozen SmolVLA with `w = 0`, residual 0". That is also the base on the 18 cm items (`results/study6/fixed_wall/results_h180/analysis_s6f.json` row `base`, tag `sft0`: 24 of 1200).

Proposed reference: the step-0 evaluation of the same run `A1000h_s<k>`, per model (22, 27, 26, 25, 22). Why: same items, same env seed `k` as part D, the same frozen evaluate loop and the same model class, and the policy is exactly the frozen SmolVLA with zero noise. Not equal to a rerun: it ran in the training process (a different process; PhysX is not bit-identical between processes), before the first training step. The other rows show the size of that noise (20-30 of 120 for the same policy). The reviewer decides if a base shard under this evaluator is wanted instead.

## 4. Reading rules (written before the run)

Unit = one model. Descriptive, uncorrected. Rule for a verdict: 95% t interval with 4 degrees of freedom excludes 0 and at least 4 of 5 models have the sign of the mean (`analyze_s6j.verdict`).

- T-primary: residual off minus always on (18 cm items, repeats 1 + 2 pooled, of 480), paired by model. Verdict -> 「有效果（正）」 or 「有效果（負）」; otherwise 「看不出效果」.
- D-primary (the test of the hypothesis): per model, residual-off rate on the dev items minus the base reference rate of the same model (section 3); one-sample t interval on the 5 differences. Verdict -> 「低於原始模型」 or 「高於原始模型」; otherwise 「看不出差別」.
  - 「低於原始模型」: consistent with the hypothesis (the noise part alone is worse than the zero noise it replaced).
  - 「高於原始模型」: goes against the hypothesis (the noise part alone is useful).
  - 「看不出差別」: does not decide.
- Numbers only (no verdict):
  - 18 cm items: residual off against the evaluation gate (217, 296, 182, 182, 262 of 480) and against the base (24 of 1200).
  - Dev items: residual off minus always on (paired, with its interval shown); the always-on counts next to the training runs' own dev counts at 1,000k (67, 102, 66, 90, 98).
  - Per-model counts in every cell.
  - Per-item agreement between residual off and always on (both succeed / only residual off / only always on / neither), on both item sets.
  - Nothing new from the gate shards' decision logs (the gate is not re-analysed).

The analysis (`analyze_s6ro.py`) re-reads the 2026-12-12 always-on and gate shards through `analyze_s6tg.read_group` (status, sha256, item order, checkpoint == pin) and checks the base counts from the training logs and from `analysis_s6f.json`.

## 5. Limits

- One checkpoint (1,000k). The joint model only: not the 18 cm-only models, not the 1,500k continuation.
- "Residual off" on every decision is not what the gate does: the gate mixes on and off inside one episode.
- The dev items were used to watch training (every 50,000 steps).
- The 18 cm items are used for the twelfth time; they are not blind.
- On the 18 cm items, residual off runs as the only mode of its process; always on and the gate ran on 2026-12-12 in other processes. Not bit-identical; the same checkpoint run again differs by 0-10 items of 240.
- The dev base reference is from the training's step-0 evaluation, not from a rerun (section 3).
- The critics read privileged simulator state. This does not matter for residual off itself, but it is part of what the gate does.
- The hypothesis and this test were made after seeing the gate results.

## 6. Files (this folder)

- `eval_s6ro.py`: GPU entry point, one shard per process.
- `run_s6ro_eval_shared.sh`: driver (`--smoke`, `--all`, `--dry-run DIR --smoke|--all`); resumable; refuses unless every file in its TRACKED list is committed and equals HEAD; runs the analysis when all 15 shards are complete.
- `analyze_s6ro.py`: writes `runs/study6/joint_resoff/analysis_s6ro.json` and `report_s6ro_fragment.md`; `--smoke` checks the smoke shard.
- `test_s6ro.py`, `test_s6ro_output.txt`: CPU tests.

## 7. GPU time

From the 2026-12-12 joint evaluation shards of the same checkpoints (`runs/study6/highwall_eval/test/JG/det/*/status.json` and `run_s6h_test.log`): one mode on 240 items takes 233-245 s; one shard with two modes takes 493-512 s in the process and about 8.5 min from start to done in the driver. The training's dev evaluations of `A1000h` take 126-137 s for 120 items.

- Part T: 10 shards x 1 mode x 240 items: about 4.5 min each, about 45 min.
- Part D: 5 shards x 2 modes x 120 items: about 5 min each, about 25 min.
- Pauses between shards (15 s) and Kit copies: a few minutes.
- Total about 75 min for the real run, one job at a time. Smoke: about 3 min.
