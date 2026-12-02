# DSRL + Residual RL：When-to-Add 結果與下一步（2026-12-02）

## 1. 結論摘要

目前完成兩組實驗：3 種 training timing rules × 3 seeds 的 600k 訓練，以及對全部 9 個 final
policies 做 5 種 deployment gates 的 evaluation-only cross-gate sweep。最重要的初步結論是：

1. **training gate 與 deployment gate 應拆開。** Progressive-trained baseline 的 final success / AUC
   最高且 seed variance 最小。即使 cross-evaluation 時把 residual 全開，QADV-trained 與
   UNC-trained policies 仍分別只有 63.1% 與 57.5%，低於 progressive-trained policy 的 71.4%。
   因此原本差距不只是測試時 gate 選錯；training coverage、replay distribution 和 actor/critic
   feedback loop 已改變學到的 policy。
2. **QADV 適合繼續當 deployment gate 候選。** `mean(delta-Q) > 0` 在 9 個 trained policies 中有
   7 個相對 always-on 改善，平均 success 由 64.0% 增至 68.2%，實際 residual-on 由 100% 降至
   79.1%。它也是 3 個 QADV-trained seeds 各自表現最好的受測 gate。
3. **`QADV > 0.005` 是較積極但較不穩定的 Pareto 候選。** pooled success 最高（69.1%），且只開
   63.7%，但 policy-cell SD 為 14.5 pp；在 QADV-trained group 反而不如 threshold 0。因此不能用
   development sweep 直接宣稱它勝出。
4. **「critic uncertainty 高就使用 residual」目前不被支持。** `std(delta-Q) > 0.05` pooled 僅比
   always-on 高 1.9 pp，9 個 policies 中 5 個變差。Disagreement 表示不知道 action effect，而不是
   residual 預期有益；較合理的下一步是用 uncertainty 當 confidence penalty，例如
   `mean(delta-Q) - beta * std(delta-Q) > 0`。
5. **所有結果仍是 development/mechanism evidence。** 只有 3 training seeds，threshold 也在同一組
   120 development conditions 上探索；下一步必須先凍結候選，再用未看過的 held-out conditions
   驗證。

## 2. 詳細實驗設定

### 2.1 目前實際訓練的 policy 是什麼？

目前三組都訓練同一種 **RONLY residual-only SAC policy**；唯一改變的是 residual 何時被執行。
它不是完整 DSRL latent/noise policy：SmolVLA 的 32-D flow initial noise 在 training 與 evaluation 都固定為
exact zero，SmolVLA 權重也完全 frozen。RL 只學一個額外的 5-D joint correction。

每個 decision boundary 的資料流是：

1. 讀取 wrist/table 兩台相機和 proprioception，呼叫 frozen SmolVLA。
2. SmolVLA 產生 50 × 6 absolute joint targets；環境只執行前 16 steps。
3. SAC residual actor 提出一個 5-D action `a = 1.5*tanh(u)`，轉成 normalized correction
   `r=a/1.5`。
4. Gate 決定是否執行。若開啟，前 16 個 targets 的 joints 0–4 都加上同一個
   `0.20*r` rad；joint 5 gripper bit-identical。每 joint correction 範圍為 `(-0.20,+0.20) rad`。
5. 16 simulator steps 後重新觀察、重新提出 residual、重新判斷 gate。

因此它學的是「下一小段動作要把五個 arm joints 各偏多少」，不是直接學整條 trajectory，也不修改 gripper。
60 Hz control 下 16 steps 約為 0.267 秒。

**白話版：**SmolVLA 是主駕駛，先規劃接下來 50 步；Residual RL 像方向盤上的小修正鈕，每約四分之一秒
提出一次五關節微調，並把同一組微調套在接下來真正執行的 16 步。這份研究問的是「什麼時候允許按下
修正鈕」。

### 2.2 Actor、critic 與 observation

| Component | 實際設定 |
|---|---|
| Frozen base | `smolvla_weak_n10_study2`; model SHA256 `6a5b66b59c57256a47028bb44f02f73a4ae3d73d9e9a53d001d1fa02c28c463e` |
| VLA feature | 兩相機 32 個 visual tokens 經 frozen attention pooling，960-D |
| Actor low-dimensional input | 19-D = joint position 6 + joint velocity 6 + remaining time 1 + previous target 6 |
| Actor output | Tanh-Gaussian 5-D residual；training sample，evaluation 用 deterministic mean |
| Actor network | visual 960→256 projection；2 × 512 ReLU MLP；output head zero-initialized |
| Actor initialization | deterministic residual=0；`log_std=-1`；action scale=1.5 |
| Critic input | actor input + simulator `critic_priv` 38-D + stage one-hot 5-D + residual action 5-D |
| Critic | 10-member ensemble；各自 2 × 512 LayerNorm/ReLU MLP；target 隨機取 2 critics 的 minimum |

Actor 不讀 privileged state；但 QADV/UNC gate 使用 critic，因此這兩種 gate 本身仍是 simulator-only diagnostic，
不能直接部署到 real robot。

### 2.3 SAC、reward 與訓練 budget

| Item | Value |
|---|---:|
| Reward | R0：只有 strict success terminal reward=1；其他為 0 |
| Parallel environments | 16 |
| Requested / actual final env steps | 600,000 / 600,064（vector/chunk 對齊） |
| Episode limit | 592 simulator steps = 37 chunks，約 9.87 s |
| Replay warmup | 2,000 decision transitions；warmup 期間不更新 |
| Replay capacity / batch | 100,000 decisions / 256 |
| Critic updates | 每個新 transition 4 updates |
| Actor update | 每 4 critic updates 一次 |
| Learning rates | actor `1e-4`；critic `3e-4`；temperature `3e-4` |
| Discount / Polyak | per-step `gamma=0.999`；`tau=0.005` |
| Entropy | target `-2.5`；initial temperature `alpha=0.001` |
| Seeds | actor/training seed = env seed = 1, 2, 3 |
| Evaluation cadence | 0, 50k, ..., 600k，共 13 points |
| Evaluation set | 固定 120 development conditions，deterministic actor |
| Checkpoint cadence | 每 50k，primary result 固定 final 600k checkpoint |

Training reset distribution 使用 `f=4` wide range：`wall_y [-0.21,-0.17]`、wall height
`[0.05,0.13]`、`cup_x [0.79,0.95]`、cup-wall clearance `[0.05,0.13]`。三個 arms 除 gate 外，
base checkpoint、network、reward、training distribution、budget、seeds 與 evaluation conditions 都相同。
`env_steps` 是 16 個 parallel env 的 aggregate interactions：每個 simulator tick 加 16，一個完整 16-step
chunk 加 256。Replay warmup 的 2,000 decisions 也是跨 env 累積的 transition rows。

### 2.4 Progressive gate 的 `epsilon` 到底是什麼？

Baseline training 使用：

`epsilon = min(1, global_env_steps / 100000)`

在每個 16-step decision boundary，16 個 parallel env 各自獨立抽一次
`on ~ Bernoulli(epsilon)`：

| Global env steps | epsilon | 直觀意義 |
|---:|---:|---|
| 0 | 0.00 | 幾乎只執行原始 VLA；初始 residual 本身也是 0 |
| 25k | 0.25 | 約四分之一 decisions 套用 residual |
| 50k | 0.50 | 約一半 decisions 套用 residual |
| 75k | 0.75 | 約四分之三 decisions 套用 residual |
| ≥100k | 1.00 | 每個 decision 都套用 residual |

`epsilon` **不是** residual 大小、learning rate、SAC entropy，也不是 epsilon-greedy 隨機 action。Actor 無論 gate
開或關都會提出 residual；epsilon 只決定 proposal 是否真的加到 VLA targets。Gate off 時執行原始 VLA chunk，
replay 中的 executed residual 寫成 0，而不是保存未執行的 proposal。Baseline evaluation 不抽 Bernoulli，永遠
gate-on；step 0 因 actor deterministic output=0，仍等價 VLA-only。

**白話版：**epsilon 像「讓新手副駕駛碰方向盤的機率」。剛開始先讓主駕駛自己開；隨資料增加，逐漸讓
Residual RL 更常介入；100k 後每次都允許介入。它控制的是介入頻率，不是每次轉方向盤的力道。

### 2.5 三個 training arms 的唯一主要差異

令十個 critics 對 proposal 與不介入的差為
`delta_i = Q_i(s,residual)-Q_i(s,zero)`：

| Arm | Critic 尚未更新前 | Critic 開始更新後 | Native evaluation |
|---|---|---|---|
| `RONLY-R0` baseline | progressive epsilon | 繼續 progressive；100k 後 always-on | always-on |
| `RONLY-QADV-R0` | progressive bootstrap | `mean_i(delta_i)>0` 才 on | critic 未訓練時 off；之後同一 QADV rule |
| `RONLY-UNC050-R0` | progressive bootstrap | `std_i(delta_i)>0.05` 才 on | critic 未訓練時 off；之後同一 UNC-high rule |

Replay warmup 為 2,000 transitions；正式 logs 顯示 critic 第一次更新發生在 `env_steps=32,000`。所以 QADV/UNC
大約前 32k 使用 progressive bootstrap，之後完全由 critic rule 接管。它們的 log 仍保存計算出的 epsilon，
但 bootstrap 結束後 epsilon 不再控制 execution。第一個 12.5k/25.3k log windows 全為 bootstrap，38.1k
window 約一半 bootstrap，50.9k 起完全為 critic gate。

**白話版：**Baseline 是逐漸放權，最後永遠讓 residual 修正；QADV 是 critic 委員會認為「修正比不修正好」
才放權；UNC050 則是委員會意見分歧夠大就放權。後者的問題是「大家不確定」並不等於「修正會比較好」。

### 2.6 完整性與 cross-gate protocol

9/9 training runs 均達 `env_steps=600,064`，各有 13 次 120-condition evaluation，且
`nonfinite=0`、`termination_mismatch=0`。Cross-gate sweep 固定使用各 run 的 final 600,064-step
actor/critic checkpoint，不載入 optimizer 或 replay，也不更新權重。9 policies × 5 gates × 120
conditions 共 5,400 episodes；45/45 cells 皆完成，每 cell `n=120`、`termination_mismatch=0`。

Cross-evaluation 的五個 gates：

| Gate label | Execution rule |
|---|---|
| `always` | residual 永遠開啟 |
| `qadv_m010` | `mean(delta-Q) > -0.01` |
| `qadv_000` | `mean(delta-Q) > 0` |
| `qadv_p005` | `mean(delta-Q) > 0.005` |
| `unc050` | `std(delta-Q) > 0.05` |

## 3. Training 結果

以下以 training seed 為 replicate，為 mean ± sample SD（n=3）。Final 固定使用 600k checkpoint；
AUC 是 0–600k 共 13 個 strict-success evaluations 的 normalized trapezoidal AUC。

| Training arm | Final strict success | Success AUC | Best dev success | Native final residual-on | 100k–600k train residual-on |
|---|---:|---:|---:|---:|---:|
| Progressive baseline | **72.5 ± 5.5%** | **58.3 ± 2.7%** | **78.3 ± 3.3%** | 100.0 ± 0.0% | 99.9 ± 0.0% |
| QADV | 68.6 ± 16.1% | 49.7 ± 13.7% | 70.8 ± 17.5% | 75.1 ± 2.7% | 68.4 ± 0.6% |
| UNC050 | 62.5 ± 14.7% | 44.2 ± 7.2% | 66.9 ± 8.1% | 33.3 ± 2.0% | 24.7 ± 2.8% |

逐 seed：

| Arm | Seed | Final success | AUC | Native final on | Best dev checkpoint |
|---|---:|---:|---:|---:|---:|
| Progressive | 1 | 73.3% | 58.5% | 100.0% | 81.7% @550k |
| Progressive | 2 | 66.7% | 55.5% | 100.0% | 75.0% @500k |
| Progressive | 3 | 77.5% | 60.9% | 100.0% | 78.3% @300k |
| QADV | 1 | 50.0% | 34.7% | 72.1% | 50.8% @450k |
| QADV | 2 | 78.3% | 52.8% | 77.3% | 78.3% @600k |
| QADV | 3 | 77.5% | 61.6% | 76.0% | 83.3% @550k |
| UNC050 | 1 | 46.7% | 40.0% | 31.0% | 60.0% @550k |
| UNC050 | 2 | 75.8% | 52.5% | 34.4% | 75.8% @600k |
| UNC050 | 3 | 65.0% | 40.1% | 34.4% | 65.0% @600k |

相同 seed 對 progressive baseline 的 final difference：QADV 為 `(-23.3, +11.7, 0.0) pp`，
平均 −3.9 pp；UNC050 為 `(-26.7, +9.2, -12.5) pp`，平均 −10.0 pp。三個 critic-gated
seeds 的差異很大，不能宣稱兩者與 baseline 有顯著差異。

原始 final evaluation 的 stage reach 顯示差距已在 grasp/lift 出現，不只是在最後 placement：

| Training arm | Grasp | Lift | Over wall | In tray | Drop | Mean episode length |
|---|---:|---:|---:|---:|---:|---:|
| Progressive | 93.1% | 86.9% | 86.1% | 84.2% | 0.56% | 340.8 |
| QADV | 86.9% | 81.1% | 80.0% | 78.1% | 0.00% | 359.7 |
| UNC050 | 86.1% | 77.8% | 77.5% | 72.8% | 0.28% | 380.1 |

### 3.1 Training curves

曲線使用固定的 50k evaluation grid，每個點是相同 120 development conditions 的 strict success。細線為
個別 seed，粗線為 3-seed mean，陰影為 ±1 sample SD。1M extension queue 全部完成後會原子式重新產生
`eval_point = 0, 50k, ..., 1M` 的同名 figures 與 backing CSV；完成前現有圖仍停在 600k，避免混入
不同完成度的 seeds。

![Three-arm training-curve comparison](docs/figures/when_gate_training_curves/comparison.png)

- [Baseline curve](docs/figures/when_gate_training_curves/baseline.png)
- [QADV curve](docs/figures/when_gate_training_curves/qadv.png)
- [Uncertainty-high curve](docs/figures/when_gate_training_curves/uncertainty.png)
- [Backing CSV](docs/figures/when_gate_training_curves/training_curves.csv)

## 4. Evaluation-only cross-gate sweep

### 4.1 Group mean：success / 實際 residual-on

每個 cell 為三個 seeds 的 mean ± sample SD；斜線後是實際 gate-on decision rate。

| Trained policy | Always | QADV > -0.01 | QADV > 0 | QADV > 0.005 | UNC > 0.05 |
|---|---:|---:|---:|---:|---:|
| Progressive-trained | 71.4 ± 6.3% / 100.0% | 71.9 ± 11.3% / 91.0% | 72.5 ± 4.6% / 77.6% | **76.7 ± 12.3% / 64.9%** | 71.7 ± 10.1% / 50.0% |
| QADV-trained | 63.1 ± 14.3% / 100.0% | 67.8 ± 18.0% / 91.4% | **69.2 ± 17.0% / 74.6%** | 65.8 ± 17.2% / 57.2% | 64.2 ± 15.9% / 43.5% |
| UNC050-trained | 57.5 ± 13.2% / 100.0% | 61.7 ± 12.4% / 92.8% | 63.1 ± 8.6% / 85.2% | **64.7 ± 16.3% / 69.1%** | 61.7 ± 8.8% / 33.3% |

### 4.2 全部 45 cells 的 strict success

| Trained policy | Always | QADV > -0.01 | QADV > 0 | QADV > 0.005 | UNC > 0.05 |
|---|---:|---:|---:|---:|---:|
| RONLY-R0_s1 | 74.2% | 71.7% | 71.7% | 79.2% | 70.0% |
| RONLY-R0_s2 | 64.2% | 60.8% | 68.3% | 63.3% | 62.5% |
| RONLY-R0_s3 | 75.8% | 83.3% | 77.5% | 87.5% | 82.5% |
| RONLY-QADV-R0_s1 | 46.7% | 47.5% | 50.0% | 46.7% | 45.8% |
| RONLY-QADV-R0_s2 | 73.3% | 74.2% | 75.0% | 70.8% | 72.5% |
| RONLY-QADV-R0_s3 | 69.2% | 81.7% | 82.5% | 80.0% | 74.2% |
| RONLY-UNC050-R0_s1 | 42.5% | 52.5% | 60.8% | 49.2% | 53.3% |
| RONLY-UNC050-R0_s2 | 67.5% | 75.8% | 72.5% | 81.7% | 70.8% |
| RONLY-UNC050-R0_s3 | 62.5% | 56.7% | 55.8% | 63.3% | 60.8% |

### 4.3 Seed-paired difference versus Always

| Trained policy group | QADV > -0.01 | QADV > 0 | QADV > 0.005 | UNC > 0.05 |
|---|---:|---:|---:|---:|
| Progressive-trained | +0.6 pp `(-2.5, -3.3, +7.5)` | +1.1 pp `(-2.5, +4.2, +1.7)` | **+5.3 pp** `(+5.0, -0.8, +11.7)` | +0.3 pp `(-4.2, -1.7, +6.7)` |
| QADV-trained | +4.7 pp `(+0.8, +0.8, +12.5)` | **+6.1 pp** `(+3.3, +1.7, +13.3)` | +2.8 pp `(+0.0, -2.5, +10.8)` | +1.1 pp `(-0.8, -0.8, +5.0)` |
| UNC050-trained | +4.2 pp `(+10.0, +8.3, -5.8)` | +5.6 pp `(+18.3, +5.0, -6.7)` | **+7.2 pp** `(+6.7, +14.2, +0.8)` | +4.2 pp `(+10.8, +3.3, -1.7)` |

跨 training regimes pooled（僅作 exploratory summary，不把不同 training rules 當作相同 arm）：

| Deployment gate | Mean success ± SD over 9 policies | Mean on | Better / tie / worse than Always |
|---|---:|---:|---:|
| Always | 64.0 ± 11.9% | 100.0% | reference |
| QADV > -0.01 | 67.1 ± 13.1% | 91.7% | 6 / 0 / 3 |
| QADV > 0 | 68.2 ± 10.6% | 79.1% | **7 / 0 / 2** |
| QADV > 0.005 | **69.1 ± 14.5%** | 63.7% | 6 / 1 / 2 |
| UNC > 0.05 | 65.8 ± 11.3% | 42.3% | 4 / 0 / 5 |

`QADV > 0` 相對 always 的 pooled net gain 是 +46/1080 successes（+4.26 pp），但 condition-level
同時有 204 個 fail→success 與 158 個 success→fail。`QADV > 0.005` 則是 215 gains、160 losses，
net +55（+5.09 pp）。這種高 turnover 表示 gate 對 trajectory 有強烈交互作用；平均淨提升不代表它
只移除了「無害的」interventions。現有 sweep 沒有同 gate 的獨立 repeat，因此也不能把 turnover 完全
歸因於 gate，而應先用 repeat-control 量測 GPU physics／rollout variability。

Cross-evaluation 的 timeout rate 也支持 QADV 有時能讓 trajectory 更快完成。`QADV > 0` 相對 always：

| Trained group | Always timeout | QADV > 0 timeout | QADV > 0.005 timeout |
|---|---:|---:|---:|
| Progressive-trained | 28.1% | 26.7% | **23.1%** |
| QADV-trained | 36.4% | **30.3%** | 33.9% |
| UNC050-trained | 41.9% | 36.4% | **34.4%** |

## 5. 初步診斷推論

### 5.1 Critic gate 在 training 中造成 selective-data feedback loop

目前 critic 第一次更新後就直接控制 residual 是否執行；gate-off 時 replay 寫入的是 zero action，而不是 actor
proposal。於是 critic 判斷某區域不要介入後，之後更少看到該區域 residual proposal 的真實 outcome，actor 也較少
獲得那部分 action coverage。QADV training 的 final on 約 68%，UNC training 只有約 25%，這能解釋為何 forced-always
也救不回全部差距，且 seed 1 特別不穩。這是由結果與實作共同支持的機制假說，尚不是已證明的因果結論。

### 5.2 最有希望的是「廣泛 training、保守 deployment」

Progressive-trained policies 在 cross-eval 用 `QADV > 0` 時為 72.5%，和 always-on 的 71.4% 相當，
但少 22.4% interventions；用 `QADV > 0.005` 時為 76.7%，少 35.1% interventions。相對地，直接用
QADV gate 來控制 training 的平均 policy quality 較低。現階段最合理的架構是讓 residual actor 在 training
保持充分 coverage，再在 deployment 用 critic gate 篩選，而不是讓同一個尚在學習的 critic 過早關閉資料來源。

### 5.3 QADV score 有 ranking signal，但 absolute threshold 未校準

Threshold 由 −0.01 提高到 0、0.005 時 residual-on 如預期下降，且 pooled success 沒有同步下降，表示
`mean(delta-Q)` 含有有用的 action-ranking signal。不過相同 threshold 0 在三個 training groups 的 on rate 分別為
77.6%、74.6%、85.2%，顯示 critic scale/calibration 不一致。固定 absolute threshold 和 target-rate/quantile gate
需要分開比較。

### 5.4 Uncertainty 應用來 abstain，而不是觸發 intervention

`std(delta-Q)` 只描述 ensemble 對 action effect 的 disagreement，沒有 residual effect 的方向。高 uncertainty
可能同時包含「非常有益」與「非常有害但 critic 不確定」的 proposals，因此 `UNC-high` 的因果語意不足。
下一個 critic gate 應測 conservative lower-confidence bound，而不是再單獨調高/調低 UNC-high threshold。

### 5.5 Current critic gate 不是 deployable gate

Critic 輸入包含 simulator privileged state（物體姿態、接觸、stage 等）。因此 QADV/UNC 結果只能回答機制與
oracle timing 問題，不能直接搬到 real robot。Deployable learned gate 必須只讀 actor 可觀測資訊，並和
rate-matched random gate 比較。

## 6. 限制與不能下的結論

- 三個 seeds 只足以做 feasibility/mechanism study；尤其 QADV/UNC 的 seed SD 很大。
- 120 conditions 是 development set；UNC 0.05 曾用 development replay calibration，本次 QADV thresholds 也在
  同一 set 上 sweep。`QADV > 0.005` 的最高平均不能當 held-out conclusion。
- Cross-gate cells 是不同 rollout，雖然 condition、deterministic actor、zero-noise VLA 均固定，仍缺少 same-gate
  repeat 來估計 GPU simulator 的 process variability。
- 每個 policy 使用自己的 co-trained critic；不同 critic 的 delta-Q scale 不必一致。這不是把同一 critic 套到所有
  actors 的 controlled comparison。
- Best-dev checkpoint 是同一 development set 上的 post-hoc selection，不能取代固定 final checkpoint 結論。
- Cross-eval 只改 deployment execution gate，無法單獨辨識 actor quality、critic calibration 與 replay coverage 各自
  貢獻多少。

## 7. Proposed new training gate：DCP-LCB

### 7.1 定義

若下一輪一定要測一個新的 **training gate**，primary proposal 是
**Delayed Coverage-Preserving Lower-Confidence-Bound gate（DCP-LCB）**。

對 actor proposal `r`，使用慢速更新的 target critic ensemble：

`delta_i = Q_target_i(s,r) - Q_target_i(s,0)`

`mu = mean_i(delta_i), sigma = std_i(delta_i), LCB = mu - beta*sigma`

Training execution rule：

```text
if env_steps < 100k:
    on ~ Bernoulli(min(1, env_steps / 100k))
else:
    confident_benefit = (LCB > 0)
    coverage_sample ~ Bernoulli(rho)       # only matters when LCB rejects
    on = confident_benefit OR coverage_sample
```

Primary preregistered values建議固定為：

| Hyperparameter | Primary value | 理由 |
|---|---:|---|
| Critic handoff | 100k env steps | 保留目前最穩定 baseline 的完整 progressive phase；不要在首次 update 的 32k 就接管 |
| `beta` | 0.5 | 對 uncertainty 做溫和而非極端的 pessimistic penalty；第一輪避免大 grid |
| `rho` | 0.20 | 對 LCB 拒絕的 decisions 仍保留 20% intervention coverage，避免零資料區 |
| Score critic | Polyak target ensemble | 比每一步快速變動的 online critic 穩定，降低 gate/critic 同步震盪 |
| Evaluation floor | 0 | `rho` 只用於 training exploration；evaluation deterministic 使用 `LCB>0` |

`rho` 只作用在被 LCB 拒絕的 proposal，因此總 on-rate 是
`p_accept + (1-p_accept)*rho`，不是固定 20%。如果 `p_accept≈0.68`，`rho=0.20` 會得到約 74% on-rate，
接近目前 QADV deployment 的 75–79%，但仍持續取得 rejected region 的 outcome。

Replay 仍必須保存實際 executed action（off 時為 zero），另外獨立記錄 proposal、`mu`、`sigma`、LCB、
`confident_benefit`、`coverage_sample` 與最終 `gate_on`。`rho` 不應在 training 後期衰減到 0，否則
self-confirming coverage 問題會重新出現。

### 7.2 為什麼比現有 training gates 合理？

1. **保留已知有效的前期 coverage。** Progressive baseline 的 final/AUC 最穩；現有 QADV/UNC 卻在 critic
   第一次更新的 32k 就接管。延到 100k 可讓 critic 先看過由 0→100% intervention 產生的廣泛資料。
2. **不把 uncertainty 誤當成好處。** UNC-high 結果不佳，表示「critic 意見分歧」不能作為介入理由。
   DCP-LCB 反而從 predicted benefit 扣掉 uncertainty；只有保守估計仍為正才接受。
3. **打破 selective-data feedback loop。** 原始 QADV 拒絕後，該區域只累積 zero-action outcome，critic
   越來越沒有機會驗證 residual。`rho` exploration floor 提供 counterfactual coverage。
4. **Target critic 減少 gate flicker。** 現有 gate 讀 online critic；actor、critic 與 gate 同時快速變化。
   Polyak target ensemble 對 execution decision 較平滑。
5. **Training exploration 與 deployment policy 分離。** Training floor 是為了收資料；evaluation 不需要隨機
   floor，避免為了 exploration 在 deployment 強制做低信心修正。

**白話版：**先讓副駕駛照目前成功的方式練到 100k；之後請十位評審比較「修正」和「不修正」。不是只看
平均票數，而是把評審的不確定扣掉。即使評審暫時說不要修，仍有 20% 機會讓副駕駛實際試一次，否則他
永遠拿不到被拒絕情況的成敗資料，評審也永遠無法改觀。

### 7.3 最小驗證矩陣

目前最強、風險最低的 reference 仍是 `T-PROG training + deployment QADV`；DCP-LCB 是待驗證的新 training
arm，不應直接取代 baseline。建議先跑：

| Arm | Handoff後 rule | 用途 |
|---|---|---|
| `T-PROG` | always-on | 已完成 reference |
| `T-QADV-FLOOR` | `mu>0 OR Bernoulli(0.20)`，target critic | 隔離 delayed handoff + coverage floor 的效果 |
| `T-DCP-LCB` | `mu-0.5*sigma>0 OR Bernoulli(0.20)`，target critic | 檢驗 uncertainty penalty 的增益 |

三組都固定前 100k progressive、600k total、相同 seeds 與 conditions；deployment 同時評估 `always`、
`QADV>0` 與對應 `LCB>0`。先做 seeds 1–3 feasibility；只有沒有 infrastructure mismatch 且趨勢合理，再補
seeds 4–5。Primary comparison 是 final strict success，secondary 才是 gate-on rate；不能只因介入變少就判勝。

必要的 failure criteria：若 `T-DCP-LCB` 的 100k–600k on-rate 長期低於 40%、任何 seed 比 `T-PROG`
低超過 15 pp，或 LCB 幾乎全正/全負，先判定 calibration/coverage failure，不要直接增加更多 beta thresholds。

## 8. 下一步實驗方向（依優先度）

截至 2026-12-02 的 artifact audit：

| Direction | 狀態 | 已完成 | 尚缺 |
|---|---|---|---|
| P1 held-out confirmation | **部分完成** | 9 policies × development gates 的 runner、resume、summary 與 45-cell sweep | 新 held-out conditions、frozen confirmatory run、identical-gate repeats |
| P2 fixed-stage oracle | **未開始** | 已有 stage reach 記錄可供設計 | 真正執行 ALL/PRE/MANIP/PLACE/POST gates |
| P3 confidence gates | **前置證據完成** | QADV absolute thresholds 與 UNC-high development sweep | DCP-LCB/LCB、quantile、rate-matched random、必要時 hysteresis |
| P4 training coverage | **部分完成** | `T-PROG` 對應的 baseline 3 seeds；另有無 exploration floor 的 QADV/UNC runs | `T-ALL`、`T-QADV-FLOOR`/`T-DCP-LCB`、至少 5-seed controlled matrix |
| P5 deployable learned gate | **未開始** | 只有 simulator privileged critic diagnostics | actor-observable gate、intervention cost、oracle/random controls |

這裡的「部分完成」不代表 primary question 已回答。例如目前 cross-gate sweep 使用 development conditions，
所以只能視為 P1 的 calibration/feasibility 階段，不是 held-out confirmation。

### P1：先做 held-out evaluation-only confirmatory test

**狀態：部分完成。** 現有 9 policies 的 development cross-gate sweep 已完成，且 runner 能載入 final actor/critic、
依 gate resume 並自動彙整。但尚未建立未看過的 held-out condition set，也沒有 same-gate repeat，因此 P1 的
confirmatory 結論仍未完成。

**白話版：**目前像是在同一份練習題上挑出 `QADV>0` 和 `QADV>0.005`。下一步要先把規則鎖死，再換一份
沒看過的考卷；否則只是把 threshold 調到很會做練習題。

這是成本最低且最先該做的實驗。凍結 gates，不再看 held-out 結果調 threshold：

| 固定項目 | 設定 |
|---|---|
| Policies | 現有 9 個 final checkpoints |
| Primary gates | `always`、`QADV > 0` |
| Secondary gate | `QADV > 0.005` |
| Conditions | 新的 held-out 120 conditions；不可和目前 development set 重疊 |
| Repeat control | 每個 policy 至少先做 2 次 `always` identical-gate repeat，量 simulator variability |
| Primary contrast | seed-paired `QADV > 0` − `always` strict success |
| Secondary | gate-on、condition gain/loss、stage reach、timeout、drop |

Primary candidate 應先選 threshold 0，因為它改善 7/9 policies、對三個 QADV-trained seeds 都是最佳受測 gate，
且 variance 小於 +0.005。+0.005 保留為 intervention-saving secondary candidate。

### P2：evaluation-only fixed-stage oracle gates

**狀態：未開始。** 現有 evaluation 記錄包含 stage reach，但沒有任何 run 真正依 stage 開關 residual；從既有
trajectory 做 stage 統計不能取代 intervention experiment。

**白話版：**把任務切成「靠近與抓取、抬起與搬運、越牆後放置」幾段，每次只在某一段允許副駕駛碰
方向盤。哪一段開啟後改善最多，就表示 residual 最需要用在那裡。這是 simulator 能偷看真實 stage 的
oracle 診斷，先找位置，不是假裝已經能上真機。

在 progressive-trained policies 上比較 `ALL`、`PRE(stage 0)`、`MANIP(stage 1–2)`、
`PLACE(stage 3–4)`、`POST(stage 1–4)`。這直接回答 residual 在 approach/grasp、lift/transport、placement
哪一段有用，並能解釋目前 grasp/lift 差距。Stage 來自 simulator privileged state，所以此實驗是 causal
diagnostic/oracle，不是 deployable policy。先做 evaluation-only；只有某個 stage subset 穩定改善，才為它重訓。

### P3：更合理的 critic confidence gates

**狀態：前置 evidence 已完成，提議的 gates 尚未實作/執行。** 已完成 QADV thresholds
`{-0.01,0,+0.005}` 與 `UNC-high>0.05` 的 development sweep；結果正是改測 LCB 與 rate controls 的依據。
目前沒有 LCB、quantile、random-rate 或 hysteresis artifacts。

**白話版：**現在 QADV 只問「平均來看，修正是不是比較好」；UNC-high 只問「評審是否意見分歧」。下一版
要問的是「平均看起來比較好，而且扣掉不確定性後仍然有把握嗎？」。Rate-matched random 則是公平對照：
如果隨機少按幾次修正鈕也一樣好，那 critic 其實沒有學會挑時機。

在 development set 上預先固定少量候選，之後只把勝出的規則帶到 held-out：

1. `LCB-beta`: `mean(delta-Q) - beta * std(delta-Q) > 0`，先測 `beta in {0.5, 1.0}`。
2. `QADV-quantile`: 以 calibration split 選 threshold，使 target on-rate 為 75%、60%、40%，分離 score
   ranking 與 critic scale 問題。
3. `RANDOM-rate`: 用和每個 gate 相同的 on-rate 隨機開啟，確認提升不是單純少做 residual。
4. 若 trace 顯示 decision 間頻繁切換，再測 hysteresis / minimum dwell；不要一開始擴大 grid。

### P4：training coverage ablation

**狀態：部分完成。** `T-PROG` 就是現有 progressive baseline，已完成 seeds 1–3。現有 QADV training 是
critic 首次更新後完全接管、沒有 epsilon floor，因此不是 `T-QADV-FLOOR` 或 `T-DCP-LCB`。`T-ALL` 未跑，5-seed controlled
matrix 也未完成。

**白話版：**這組是在比較三種帶新手的方法：一開始就每次讓他修正、逐漸增加放權、或讓 critic 管理但
保留 10–20% 強制練習機會。目的是確認 QADV 表現不穩是否因為 critic 太早說「不要碰」，導致某些動作
永遠沒資料、越來越不敢嘗試。

用至少 5 seeds 做最小 training matrix，deployment 時一律同時評 `always` 與 frozen `QADV > 0`：

| Arm | Training rule | 要回答的問題 |
|---|---|---|
| `T-ALL` | step 0 起永遠執行 residual | progressive warmup 是否必要 |
| `T-PROG` | 現有 0–100k progressive，之後全開 | 目前最穩定 reference |
| `T-QADV-FLOOR` | 100k 後 `QADV OR Bernoulli(0.20)`；target critic | exploration floor 能否打破 selective-data loop |
| `T-DCP-LCB` | 100k 後 `mu-0.5*sigma>0 OR Bernoulli(0.20)`；target critic | uncertainty penalty 是否比 raw QADV 穩定 |

第一輪固定 floor=0.20，不同時 sweep 0.1/0.2；critic-controlled gate 不應在第一次 update 就接管。
Replay 必須繼續記錄 proposal、executed action、gate reason，才能檢查 coverage。

### P5：deployable learned gate

**狀態：未開始。** 現有 QADV/UNC gate 讀取 simulator-only privileged state；沒有 actor-observable binary
gate head，也沒有 intervention-cost training 或 rate-matched controls。

**白話版：**目前 gate 像教練站在場外，能看到杯子真實位置、接觸力和任務 stage，真機不一定拿得到。
最後需要訓練一個只看相機與機器人自身狀態的「是否介入」開關，讓它模仿有特權的教練，但不能只靠
降低介入次數投機取巧。

等 P2/P3 找到穩定 oracle 後，再訓練只讀 actor observations 的 binary gate head。加入 intervention cost 形成
success–intervention Pareto curve，並固定比較：`ALL`、最佳 stage oracle、rate-matched random、learned gate。
只有 learned gate 優於 rate-matched random 且接近 oracle，才能主張模型學到「何時介入」。

## 9. 建議的當前決策

- 不再擴充 `UNC-high` threshold sweep；改測 QADV-LCB。
- 不用 QADV 立即完全控制 training；先把它當 deployment filter。
- 下一個實際 run 應是 **P1 held-out `always` vs `QADV > 0` vs `QADV > 0.005`**，同時補
  identical-gate repeat control。
- 接著做 **P2 fixed-stage evaluation-only sweep**；兩者都不需重新訓練，能先最大化現有 9 個 checkpoints
  的資訊量。
- 新 training budget 優先給 `T-PROG / T-QADV-FLOOR / T-DCP-LCB`；`T-ALL` 可作 schedule control，
  不再把 budget 用於更多 post-hoc UNC-high thresholds。

## 10. Artifacts 與 provenance

- Training 詳細報告：[`docs/WHEN_TO_ADD_RESIDUAL_RESULTS_20261201.md`](docs/WHEN_TO_ADD_RESIDUAL_RESULTS_20261201.md)
- Cross-gate 可讀 summary：[`residual/runs/study3/cross_gate_eval/SUMMARY.md`](residual/runs/study3/cross_gate_eval/SUMMARY.md)
- Machine-readable summary：[`summary.json`](residual/runs/study3/cross_gate_eval/summary.json)
- 45-cell metrics：[`per_policy_gate.csv`](residual/runs/study3/cross_gate_eval/per_policy_gate.csv)
- 5,400 condition records：[`per_condition.csv`](residual/runs/study3/cross_gate_eval/per_condition.csv)
- GPU 1 queue log：[`run_state/cross_gate_eval_gpu1_20261201_1506.log`](run_state/cross_gate_eval_gpu1_20261201_1506.log)
- 實驗設計：[`docs/WHEN_TO_ADD_RESIDUAL.md`](docs/WHEN_TO_ADD_RESIDUAL.md)
- Baseline exemplar config：[`RONLY-R0_s1/config.yaml`](residual/runs/study3/ronly/RONLY-R0_s1_20261129_112840/config.yaml)
- QADV exemplar config：[`RONLY-QADV-R0_s1/config.yaml`](residual/runs/study3/when_gate/RONLY-QADV-R0_s1_20261129_202439/config.yaml)
- UNC050 exemplar config：[`RONLY-UNC050-R0_s1/config.yaml`](residual/runs/study3/when_gate/RONLY-UNC050-R0_s1_20261129_223444/config.yaml)
- Frozen SAC hyperparameters：[`residual/configs/sac.yaml`](residual/configs/sac.yaml)
- RONLY implementation：[`dsrl_ronly.py`](residual/results/study3/ronly/dsrl_ronly.py)
- Progressive epsilon implementation：[`dsrl_x.py`](residual/results/study3/m5/dsrl_x.py)
- Critic-gate implementation：[`dsrl_critic_gate.py`](residual/results/study3/ronly/dsrl_critic_gate.py)
