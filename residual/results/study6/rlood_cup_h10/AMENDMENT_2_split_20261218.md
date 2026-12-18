# Amendment 2 to DESIGN_rlood_cup_h10_20261218.md: two computers (2026-12-18)

## Request

The user, 2026-12-18, transcript `1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl` line 11655, verbatim:

> 「幫我新開一個branch 把這次15個丟上去然後寫下readme 讓我隊友可以用他的電腦幫我跑 剩下實驗 跟他說一下我們這邊再跑什麼」

Option answers, line 11684: split 「我們跑seed1-2」; evaluation 「隊友自己評估」.

## What changes

- This computer trains and evaluates seeds 1 and 2 of each arm: `Aq1000h_s1`, `Aq1000h_s2`, `ALq1000h_s1`, `ALq1000h_s2`,
  `AFq1000h_s1`, `AFq1000h_s2` (6 models), and the base VLA shards `base_r1`, `base_r2`. Order here: Aq s1, Aq s2 (trained by
  chain18, which stops after Aq s2), then evaluation of both, then ALq s1, ALq s2, AFq s1, AFq s2, each evaluated right after
  its training (Amendment 1).
- The teammate's computer trains and evaluates seeds 3, 4 and 5 of each arm (9 models) with a copy of the committed code and
  items on a branch of the team repository. Same recipes, seeds, steps, checkpoint rule, items, modes, repeats and
  environment seeds. The teammate also runs `base_r1` and `base_r2` on his computer, as a cross-check of the two computers.
- The teammate sends back, per model, the training folder without the extra checkpoints (config, status, health check, logs,
  the pinned 1,000k checkpoint) and the evaluation folders. They are copied into `runs/study6/rlood_cup_h10/` here. The frozen
  `analyze_s6rq.py` then runs here once on all 32 shards (base = the shards of this computer).

## What does not change

Sections 2-5 of the design and Amendment 1: models, training, health check and stop rule, items, evaluation, reading rules
and analysis. No model is dropped, rerun or reseeded on either computer.

## Effect on the reading

- Every arm has 2 models from this computer and 3 from the teammate's. The computer is balanced across arms, so it does not
  favour one arm in rules 3a and 3b. It adds spread inside each arm.
- Reported as numbers only: the computer of each model, the base VLA rate on each computer (near, far), and the per-arm means
  of each computer.
- Simulation results can differ between computers (different GPU, driver or Isaac Sim build). A rerun on one computer
  already changes single episodes (Study 3 parallel probe, 2026-12-01), so a per-episode match is not expected.

## If the teammate cannot run

The missing models are trained and evaluated on this computer later, in the design's order, with no other change.
