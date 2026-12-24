# Study 6 `rlood_cup_h10` 實驗結果

更新日期：2026-12-21（Asia/Taipei）
狀態：`Aq/ALq/AFq × seeds 1–5` 的native formal evaluation數值已整理完成。Seeds 3–5來自本機原始shards；seeds 1–2依使用者指示直接沿用 `RESULTS_seed12.md` 中經固定reader檢查過的數值，不重新訓練或evaluation。因本機沒有seeds 1–2原始shards，下列5-seed統計是由兩份結果文件合併的descriptive summary，不冒充 `analyze_s6rq.py` 對32份原始shards的正式輸出。

## 1. 問題設定

本實驗研究只在較困難的遠杯分布上做 RL，是否會破壞 VLA 原本在近杯上的能力，以及 critic-based when-gate 是否能保留這個能力。

- 牆高：training 固定 `0.10 m`。
- RL training 杯子位置：`cup_x ∈ [0.91, 1.05] m`，只有 outer／far cells 3–9。
- 最終 evaluation set：固定 10 cm 牆，共 240 conditions：near 120（RL 未看過）與 far 120。
- Training-time development evaluation：`f5b_dev_n120.json`，120 conditions、涵蓋所有 cells；這不是最終 240-condition test。
- 每個正式模型：1,000,000 environment steps，16 個 parallel environments。

三組模型如下：

| Group | 方法 | Training-time residual 規則 |
|---|---|---|
| `Aq` | Progressive baseline | Progressive schedule；100k steps 後 residual always-on |
| `ALq` | DCP-LCB | `μ − 0.5σ > 0`；被拒絕樣本另有 20% coverage floor |
| `AFq` | QADV-floor | `μ > 0`；被拒絕樣本另有 20% coverage floor |

正式規劃是每組 5 seeds。本機負責 seeds 3–5，順序為 Aq → ALq → AFq；每個模型完成後先 pin checkpoint 並 evaluation，再訓練下一個模型。

## 2. 執行環境與 provenance

| 項目 | 設定 |
|---|---|
| Final training HEAD | `211433b385070cfe57d33586eedebce3e081e45c` |
| GPU | `Aq` seed 3：GPU 5；其餘本機 runs/evaluation：GPU 0 |
| Isaac Sim | 5.1 environment |
| Isaac Lab | 官方 `v2.2.1` source overlay，tag commit `0f00ca2b4b2d54d5f90006a92abb1b00a72b2f20` |
| LeRobot | 0.6.0 |
| SFT model SHA256 | `f913c0b09aad2727756bc2d0174a02ed57e232c6d575986c9ab94774a1e658cd` |
| URDF SHA256 | `3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c` |

所有正式 driver 的 protected design/code files 均與 HEAD 相同。Run config 記錄到工作樹另有 54 行不相關的既有變更；這些檔案沒有被加入 Study 6 protected inputs 或 training code hashes。

### 2.1 啟動前修正

兩個 infrastructure/runtime 問題在正式成功 run 前被修正並提交：

1. `0586545`：NFS 上以 read-only file descriptor 申請 exclusive `flock` 會得到 `EBADF`，改用 `O_RDWR`。
2. `211433b`：Isaac Lab 2.2.1 的 `TerminationManager.get_term()` 會保留上一個 episode 的非零 termination reason。Step-0 evaluation 後第一個 training step 因此被誤判成 16 個 timeout。修正後改用 `env.step()` 當前的 `terminated/truncated`，搭配 reset 前保存的 strict/fall predicate。

Termination regression tests：`2 passed`。修正後 Aq smoke 的 `termination_mismatch = 0`，也通過完整 runtime health check。失敗嘗試完整保留在：

- `runs/study6/rlood_cup_h10/_failed_prelaunch_gpu1_20261218_144924/`
- `runs/study6/rlood_cup_h10/_failed_counter_gpu5_20261218_165325/`

## 3. Smoke 結果

三組皆完成 10,240 steps，且 `check_s6rq_train.json: pass = true`。

| Run | 結果 | Ready time | Training wall time | Overall throughput | Nonfinite | Termination mismatch |
|---|---:|---:|---:|---:|---:|---:|
| `Aq1000h_s0` | Pass | 124.0 s | 118.2 s | 86.6 steps/s | 0 | 0 |
| `ALq1000h_s0` | Pass | 117.3 s | 122.9 s | 83.3 steps/s | 0 | 0 |
| `AFq1000h_s0` | Pass | 120.5 s | 117.5 s | 87.1 steps/s | 0 | 0 |

三組 smoke 均驗證：

- wall height 全部為 10 cm；
- cup resets 全部位於 far/outer distribution；
- checkpoint、RNG guard、SFT/URDF hashes 正確；
- gated arms 的 rule、phase transition、coverage 與 buffer-off rows 檢查通過。

Smoke 為了在 10,240 steps 內測到 gate，將正式的 100k handoff 暫時改為 5,120 steps。Handoff 後的 gate 統計：

| Gate | Decisions | Residual on | Critic-confident | Coverage-floor intervention |
|---|---:|---:|---:|---:|
| DCP-LCB (`ALq`) | 320 | 91 (28.4%) | 40 (12.5%) | 51 (15.9%) |
| QADV-floor (`AFq`) | 320 | 205 (64.1%) | 178 (55.6%) | 27 (8.4%) |

這只證明 gate 確實會產生不同 intervention pattern；smoke 的樣本數不足以比較任務成功率。

## 4. Training 與 formal evaluation results

### 4.1 Training completion

下表的 Final 是每個 1M checkpoint 在 training-time `f5b_dev_n120` 上的 deterministic strict success；各 seed 都有 `nonfinite = 0`、`termination_mismatch = 0`，並通過 `check_s6rq_train.py`。

| Group | Seed 3 | Seed 4 | Seed 5 | 3-seed mean ± sample SD |
|---|---:|---:|---:|---:|
| Progressive `Aq` | 69.2% | 35.8% | 60.0% | 55.0% ± 17.3% |
| DCP-LCB `ALq` | 71.7% | 21.7% | 55.8% | 49.7% ± 25.5% |
| QADV-floor `AFq` | 63.3% | 65.8% | 35.8% | 55.0% ± 16.6% |

這個development metric只涵蓋本機seeds 3–5，seed variance很大，不能從三個平均值判定gate優劣。9個本機final checkpoints都已寫入 `CKPT_PINS_s6rq.json`；seeds 1–2的training-time development數值未包含在 `RESULTS_seed12.md`，因此不臆測補值。

### 4.2 Formal 10 cm near/far evaluation（5 seeds）

每個 model 在固定 `rlood_h10_n240.json` 上跑 2 個 independent process repeats；每個 repeat 包含 near 120 與 far 120 conditions。表中使用各 training policy 的 native deployment：`Aq=always_on`、`ALq=μ−0.5σ>0`、`AFq=μ>0`。成功率先合併同一 model 的兩個 repeats；`Residual-on` 是有效 episode decisions 的合併比例。

| Training policy | Seed | Near | Far | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| Base VLA / Residual OFF（本機2 repeats） | — | 53.8% | 1.7% | 27.7% | 0.0% |
| Base VLA / Residual OFF（seed12機器2 repeats） | — | 50.8% | 4.6% | 27.7% | 0.0% |
| Progressive `Aq` / Always | 1 | 60.4% | 74.2% | 67.3% | 100.0% |
| Progressive `Aq` / Always | 2 | 42.9% | 57.5% | 50.2% | 100.0% |
| Progressive `Aq` / Always | 3 | 42.5% | 79.6% | 61.0% | 100.0% |
| Progressive `Aq` / Always | 4 | 21.2% | 42.5% | 31.9% | 100.0% |
| Progressive `Aq` / Always | 5 | 49.6% | 65.0% | 57.3% | 100.0% |
| DCP-LCB `ALq` / Native | 1 | 73.3% | 77.5% | 75.4% | 43.4% |
| DCP-LCB `ALq` / Native | 2 | 65.8% | 58.8% | 62.3% | 48.3% |
| DCP-LCB `ALq` / Native | 3 | 66.2% | 77.9% | 72.1% | 48.4% |
| DCP-LCB `ALq` / Native | 4 | 47.1% | 22.9% | 35.0% | 41.4% |
| DCP-LCB `ALq` / Native | 5 | 54.6% | 80.0% | 67.3% | 47.2% |
| QADV-floor `AFq` / Native | 1 | 50.0% | 67.5% | 58.8% | 85.4% |
| QADV-floor `AFq` / Native | 2 | 28.3% | 65.8% | 47.1% | 83.3% |
| QADV-floor `AFq` / Native | 3 | 60.4% | 50.4% | 55.4% | 80.7% |
| QADV-floor `AFq` / Native | 4 | 55.4% | 78.8% | 67.1% | 81.4% |
| QADV-floor `AFq` / Native | 5 | 41.2% | 34.2% | 37.7% | 80.9% |

5-seed descriptive aggregate（mean ± sample SD）：

| Native policy | Models | Near mean ± SD | Far mean ± SD | All mean ± SD | Residual-on mean ± SD |
|---|---:|---:|---:|---:|---:|
| Progressive `Aq` | 5 | 43.3% ± 14.3% | 63.8% ± 14.6% | 53.5% ± 13.6% | 100.0% ± 0.0% |
| DCP-LCB `ALq` | 5 | 61.4% ± 10.4% | 63.4% ± 24.2% | 62.4% ± 16.1% | 45.7% ± 3.2% |
| QADV-floor `AFq` | 5 | 47.1% ± 12.7% | 59.3% ± 17.3% | 53.2% ± 11.3% | 82.3% ± 2.0% |


| Evaluation Policy | Inner | Outer | All | Residual-on |
|---|---:|---:|---:|---:|
| Base VLA | 50.8% | 4.6% | 27.7% | 0.0% |
| Baseline | 43.3% ± 14.3% | 63.8% ± 14.6% | 53.5% ± 13.6% | 100.0% ± 0.0% |
| QADV-floor | 47.1% ± 12.7% | 59.3% ± 17.3% | 53.2% ± 11.3% | 82.3% ± 2.0% |
| DCP-LCB | **61.4% ± 10.4%** | 63.4% ± 24.2% | **62.4% ± 16.1%** | 45.7% ± 3.2% |

直觀上，DCP-LCB相對Progressive把residual使用率從100%降到45.7%，同時overall descriptive mean高8.9 pp、near高18.1 pp；QADV-floor把使用率降到82.3%，overall mean與Progressive幾乎相同（-0.3 pp）。DCP-LCB的far SD達24.2%，仍有明顯seed variance。這些是native deployment的描述性比較；預先寫好的rule 3a/3b比較的是各arm的`always_on`而不是native gate，因此此表不能取代正式rule verdict。

兩台機器各自做的Base VLA 2-repeat結果在overall完全一致（27.7%），但near/far分解略有差異。為避免事後把4 repeats改成新protocol，表中分列呈現，不任意pool成正式base estimator。

### 4.3 資料合併與 provenance

本機seeds 3–5的18個model/repeat shards與本機Base 2 shards均complete、`termination_mismatch=0`。Seeds 1–2的12個model/repeat結果來自 `RESULTS_seed12.md`；該文件記錄它們已由 `analyze_s6rq.read_shard` 檢查，但原始shards目前不在本機。因此本文件可以完整整理5-seed native rates，卻不能聲稱已在本機重現32-shard analyzer output。Seeds 1–2的Always、lcb05、Residual-OFF明細保留在 `RESULTS_seed12.md`，未混入上面的native主表。

## 5. Progressive baseline seed 3 詳細紀錄：`Aq1000h_s3`

### 5.1 Run health

| 指標 | 結果 |
|---|---:|
| 開始時間 | 2026-12-19 01:04:47 |
| 結束時間 | 2026-12-19 04:00:27 |
| 總 elapsed time | 約 2 h 56 min |
| Environment steps | 1,000,192 |
| Overall throughput | 96.1 steps/s |
| Critic updates | 242,048 |
| Actor updates | 60,512 |
| Logged episode records | 2,655：2,336 completed + 319 eval-interrupted |
| Checkpoints | 21，約每 50k steps；最後 `step_01000192.pt` |
| Nonfinite | 0 |
| Termination mismatch | 0 |
| Health check | Pass，包含 `ckpt_1000k = true` |

Training distribution health check：

- 2,655/2,655 resets 都在指定範圍，`out_of_range = 0`。
- `cup_x` uniformity KS statistic `0.01317 < 0.03163`，通過。
- near/inner resets：0；bridge resets：0；outer resets：2,655。
- wall height min/max 均為 `0.10000001 m`。

### 5.2 Training-time development evaluation

以下是 training 過程每約 100k steps 在 `f5b_dev_n120` 上的 deterministic evaluation。每次 `n = 120`；它不是最終固定 10 cm 的 near/far 240-condition evaluation。

| Steps | Strict success | Legacy-or-strict | Drop rate |
|---:|---:|---:|---:|
| 0 | 21.7% | 21.7% | 0.8% |
| 100k | 23.3% | 24.2% | 0.0% |
| 200k | 26.7% | 29.2% | 0.0% |
| 300k | 34.2% | 35.0% | 0.0% |
| 400k | 34.2% | 35.8% | 0.0% |
| 500k | 52.5% | 52.5% | 0.0% |
| 600k | 60.0% | 60.0% | 0.0% |
| 700k | 68.3% | 68.3% | 0.0% |
| 800k | 65.8% | 66.7% | 0.0% |
| 900k | 60.0% | 66.7% | 0.8% |
| 1,000k | **69.2%** | **70.8%** | 0.8% |

1M checkpoint 的補充指標：

- Strict success：83/120 = 69.2%；Wilson 95% CI `[60.4%, 76.7%]`。
- Mean episode length：329.0 steps。
- Stage reach rates：`[100.0%, 93.3%, 81.7%, 80.8%, 77.5%]`。
- Mean shaped return：1.118。
- 21 次 evaluation 全部 `termination_mismatch = 0`。

相對 step 0，1M strict success 增加 **47.5 percentage points**。完整 50k-resolution curve 位於 `runs/study6/rlood_cup_h10/train/Aq1000h_s3/logs/eval.jsonl`。

### 5.3 Online training episodes 與穩定性

排除 evaluation interruption 後，共 2,336 個完成的 online episodes：

| Outcome | Count | Share |
|---|---:|---:|
| Strict | 1,272 | 54.5% |
| Timeout | 1,051 | 45.0% |
| Fall | 13 | 0.6% |

第一個 100k window 的 online strict rate 為 7/160 = 4.4%；最後一個完整 100k window 為 207/286 = 72.4%。這是 on-policy training distribution 的描述，不應替代固定條件 evaluation。

最後一個 stability window（950k–1,000k）：

- `q_mean = 0.726`
- `critic_loss = 0.00201`
- `entropy = -18.44`
- `alpha = 6.62e-5`
- actor `|w|` saturation fraction = 9.55%
- `w_abs_mean = 0.764`
- 最後 training throughput 約 208–217 env steps/s；update share 約 26.6%

目前沒有 nonfinite 或明顯的 critic divergence 證據。Evaluation curve 在 700k 後有 60–69% 波動，因此不能只用單一 checkpoint 前的局部上升宣稱單調改善。

## 6. 目前可以與不可以下的結論

### 可以下的結論

1. 修正後的 Study 6 runtime、10 cm/far-only sampling、Progressive baseline 與兩種 gate 路徑均能正常執行並通過 health checks。
2. 本機負責的9個1M runs全部健康完成；其3-seed development means都落在約50–55%，但seed variance很大。
3. 合併兩份結果文件後，native evaluation已有5 seeds：DCP-LCB平均使用45.7% residual decisions，QADV-floor使用82.3%，Progressive使用100%，確實產生不同intervention sparsity。
4. 5-seed descriptive results中，DCP-LCB的near/overall mean為61.4%/62.4%，高於Progressive的43.3%/53.5%；QADV-floor的overall 53.2%則與Progressive 53.5%接近。

### 現在不能下的結論

1. 不能把上面的native 5-seed descriptive差異稱為預先註冊的正式顯著性結論：本機缺seeds 1–2原始shards，且rule 3a/3b比較的是`always_on`而非native mode。
2. 不能忽略DCP-LCB seed 4等低表現模型；DCP-LCB far結果的sample SD仍有24.2 pp。
3. 不能把兩台Base各2 repeats事後pool成新的4-repeat protocol；目前只可說兩邊overall都為27.7%，near/far分解略有差異。
4. 不能從目前表格挑新的deployment gate再回到同一240 conditions宣稱unbiased improvement。

## 7. 待完成項目

- [x] 完成本機負責的 Aq/ALq/AFq seeds 3–5 training並pin 9個1M checkpoints。
- [x] 完成 Aq/ALq/AFq seeds 3–5 的2-repeat formal evaluation。
- [x] 依 `RESULTS_seed12.md` 合併隊友側 Aq/ALq/AFq seeds 1–2 的native evaluation數值。
- [x] Base VLA 兩個 comparison shards。
- [ ] 若未來取得seeds 1–2原始shards，再執行 `analyze_s6rq.py` 產生32-shard正式rule verdict；本次依使用者指示不補eval。

## 8. 主要 artifacts

- 正式 run：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/`
- 正式 status：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/status.json`
- 正式 health check：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/check_s6rq_train.json`
- Training evaluation curve：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/logs/eval.jsonl`
- Training episodes：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/logs/episodes.jsonl`
- Stability metrics：`runs/study6/rlood_cup_h10/train/Aq1000h_s3/logs/stability.jsonl`
- Checkpoint pins：`results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json`
- Formal evaluations：`runs/study6/rlood_cup_h10/eval/`
- Seeds 1–2整理來源：`results/study6/rlood_cup_h10/RESULTS_seed12.md`
- GPU 0 pipeline log：`runs/study6/rlood_cup_h10/pipeline/gpu0_remaining_retry1.log`
- Smoke runs：`runs/study6/rlood_cup_h10/train_smoke/`
- Bootstrap log：`runs/study6/rlood_cup_h10/train/s6rq_gpu5_bootstrap_retry2.log`
