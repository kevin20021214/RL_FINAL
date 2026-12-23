# DSRL + Residual RL：When-to-Add 主要結果

更新日期：2026-12-16

這份文件只保留目前可用於研究結論的結果。正式比較統一使用 **1M steps × 5 paired seeds**；舊 600k、
舊 runtime Progressive seeds 1–3、mixed-device first-pass evaluation 與過程性診斷不再列入 primary inference。
原始 runs、JSON、CSV 與圖仍保留在 repository 中。

## 1. 結論摘要

### 1.1 Primary training comparison

| Training gate | Seeds | 1M final success | 0–1M AUC | Native final residual-on |
|---|---:|---:|---:|---:|
| Progressive baseline | 5 | 78.5% ± 4.8% | 63.7% ± 3.5% | 100.0% |
| Target-QADV + 20% coverage floor | 5 | **84.8% ± 4.1%** | **68.9% ± 5.0%** | 79.7% ± 2.6% |
| DCP-LCB (`mu−0.5 sigma`) + 20% floor | 5 | 81.8% ± 6.5% | 67.2% ± 3.3% | **44.7% ± 5.4%** |

目前最合理的決策是：

- **追求 development performance：選 QADV-floor。** 它有最高 final success、AUC，以及最低 final SD。
- **追求較少 residual intervention：選 DCP-LCB。** 它只使用約45% residual，但平均 final 比 QADV-floor
  低3.0 pp；這是成本–效能 tradeoff，不是免費改善。
- **Progressive 是 reference baseline。** Current-runtime replacement 後，其 native final 與獨立 Always
  evaluation 一致，不再使用舊 runtime 約58%的異常結果。
- **證據層級仍是 development-set robustness。** 尚未用真正 unseen held-out conditions 驗證，不能宣稱
  QADV-floor 或 DCP-LCB 已證明具有較佳泛化。

### 1.2 相對 Progressive 的 paired effects

| Training gate | Final difference | Paired t 95% interval | AUC difference |
|---|---:|---:|---:|
| QADV-floor − Progressive | +6.3 pp | −2.3 ～ +15.0 pp | +5.2 pp |
| DCP-LCB − Progressive | +3.3 pp | −3.5 ～ +10.2 pp | +3.5 pp |

五個 seeds 的平均方向支持 QADV-floor，其 confidence interval 仍跨0；因此應稱為 **primary candidate**，
而不是 statistically established winner。

![Primary training comparison](docs/figures/primary_gate_comparison/training_comparison_1m_5seeds.png)

### 1.3 Completed stress-test readout

固定18 cm牆高、240個placements、5 paired seeds的native-gate結果如下。這批conditions沒有用來選current
checkpoints或gate，但18 cm高度曾由另一組joint-model development results選為stress height，因此是
**固定stress test**，不是最終盲測。

| Training distribution | Progressive | QADV-floor | LCB0.5 | LCB1.0 |
|---|---:|---:|---:|---:|
| Original：success / on | 31.1% / 100.0% | 30.0% / 76.4% | 30.8% / 43.3% | 24.4% / 26.9% |
| Hard-F5B：success / on | 24.1% / 100.0% | 27.2% / 76.1% | **35.7% / 40.7%** | 17.0% / 12.0% |

最保守但不過度解讀的結論是：

- Original-trained Progressive、QADV與LCB0.5都約30–31%；沒有 evidence 顯示critic gate提升18 cm success，
  但LCB0.5以約43% intervention維持相近平均。
- Hard-trained LCB0.5是最高observed mean；相對同 seed QADV為 **+8.5 pp**（paired t 95% interval
  `+5.3 ～ +11.7 pp`），相對Progressive為+11.6 pp，但後者interval仍跨0（`−2.0 ～ +25.2 pp`）。
- LCB1.0在original與hard cohorts都降低success；極低intervention不是免費的改善，\(\beta=1\) 在目前設定
  過度保守。
- Outer success即使最佳也只有20.0%，而最遠distance cells仍接近failure floor；timing gate沒有消除
  reachability／horizon bottleneck。

## 2. 實驗可比性

### 2.1 三組使用相同的 initial training distribution

正式比較包含 Progressive replacement、QADV-floor、DCP-LCB，共15個 runs。以下設定在15/15 runs一致：

| Controlled item | Shared setting |
|---|---|
| Training reset law | `configs/env.yaml init_distribution f=4` |
| Reset ranges | wall y `[-0.21,-0.17]`；height `[0.05,0.13]`；cup x `[0.79,0.95]`；clearance `[0.05,0.13]`；joint offset `[-0.1,0.1]` |
| Seeds | training seed = env seed = 1, 2, 3, 4, 5 |
| Budget | 16 parallel envs；actual final 1,000,192 steps；21 native evaluations |
| Frozen base | `smolvla_weak_n10_study2`，model SHA `6a5b66b...28c463e` |
| Residual | 5-D joint residual；actor scale 1.5；execution scale 0.20；gripper unchanged |
| Reward | R0；`configs/arms/R0.yaml` SHA `cb946f84...66ed` |
| Environment | `configs/env.yaml` SHA `922a66ad...8436` |
| SAC | Identical hyperparameters；`configs/sac.yaml` SHA `c7a82382...d82e` |
| Core code | `dsrl.py`、`sac.py`、`buffer.py`、`dsrl_x.py`、`dsrl_ronly.py` hashes各自15/15一致 |
| Runtime | `env_isaaclab`、Python 3.11.18 |
| Development set | 同一120 conditions，SHA `145ad6c...505df` |

刻意改變的 treatment 是 residual timing gate。Git head並非字面相同：12 runs 是 `a3ff25c...`，三個
Progressive replacement 是 `5f2e113...`；但上表所有 environment、learner與action-path hashes一致。
Gate wrapper / critic-gate code 是 treatment implementation，本來就不應要求相同。

這裡的「相同 distribution」是指相同的 **initial-state sampling law**，不是相同 training data。Gate 會改變
actions、episode length、termination與reset timing，所以各組的 realized placements、state visitation與replay
distribution必然不同；這正是 when-gate 的因果路徑。

Physical GPU也不是完全一致：12 runs 在 GPU 0，三個 Progressive replacement 在 GPU 7。這不改變 reset law，
但可能造成 simulator process variation。已完成的LCB full cross-gate與18 cm stress evaluation統一使用GPU 0；
後續fresh confirmation仍應統一裝置並加入process repeats。

### 2.2 共同 policy 與 gates

Frozen SmolVLA產生 `50×6` absolute joint targets；Residual actor每16 simulator steps提出一次5-D arm-joint
correction。Gate on 時，前16個 targets 的 joints 0–4 加上 `0.20×r`，每個 joint範圍約 `±0.20 rad`；
gate off 時 replay保存實際執行的 zero residual。

執行到第 \(t\) 個16-step decision時，command composition為

\[
q^{\mathrm{cmd}}_{t:t+15,j}
=q^{\mathrm{VLA}}_{t:t+15,j}+g_t\,\alpha r_{t,j},
\qquad j=0,\ldots,4,
\]

其中 \(g_t=1\) 執行 residual，\(g_t=0\) 則完全沿用 VLA target；
\(\alpha=0.20\ \mathrm{rad}\)。對 \(N=10\) 個 target critics，先估計 proposed residual相對於不介入的增量價值：

\[
\Delta Q_{i,t}=Q_i^-(s_t,r_t)-Q_i^-(s_t,\mathbf 0),\qquad
\mu_t=\frac{1}{N}\sum_{i=1}^{N}\Delta Q_{i,t},
\]

\[
\sigma_t=
\sqrt{\frac{1}{N}\sum_{i=1}^{N}(\Delta Q_{i,t}-\mu_t)^2},\qquad
c_t(\beta,\tau)=\mathbb I[\mu_t-\beta\sigma_t>\tau].
\]

\(c_t\) 是 critic 的 deterministic confident decision。Primary experiments固定 threshold \(\tau=0\)：

| Confident gate | β | 數學式 | 直觀意義 |
|---|---:|---|---|
| QADV | 0 | \(c_t=\mathbb I[\mu_t>0]\) | 平均預測 residual比zero residual好才介入 |
| DCP-LCB0.5 | 0.5 | \(c_t=\mathbb I[\mu_t-0.5\sigma_t>0]\) | 扣除半個ensemble uncertainty後仍有正收益才介入 |
| DCP-LCB1.0 | 1.0 | \(c_t=\mathbb I[\mu_t-\sigma_t>0]\) | 更保守；不確定性懲罰加倍 |

Training gate另外包含 handoff與coverage。令 \(n\) 為目前累積 environment steps、\(H=100{,}000\)、
\(\epsilon(n)=\min(1,n/H)\)、coverage floor \(\rho=0.20\)，且
\(b_t\sim\mathrm{Bernoulli}(\epsilon(n))\)、\(z_t\sim\mathrm{Bernoulli}(\rho)\)。
QADV-floor與DCP-LCB實際使用：

\[
g_t^{\mathrm{train}}=
\begin{cases}
b_t, & n<H,\\
c_t+(1-c_t)z_t, & n\ge H.
\end{cases}
\]

也就是前100k逐步增加 residual coverage；之後 critic接受時一定執行，critic拒絕時仍有20%機率執行。
Progressive baseline全程使用 \(g_t^{\mathrm{train}}=b_t\)，而 \(n\ge H\) 時 \(\epsilon=1\)，所以之後
always-on。Deterministic evaluation不抽 \(z_t\)：Progressive永遠 \(g_t^{\mathrm{eval}}=1\)；critic-floor方法在
handoff前為1，handoff後為 \(g_t^{\mathrm{eval}}=c_t\)。

| Symbol | 定義 |
|---|---|
| \(t\) | Residual decision index；每個 decision控制接下來16個 simulator steps |
| \(n\), \(H\) | 累積 environment steps，以及 critic handoff step（100k） |
| \(s_t\) | Critic state/context；包含VLA feature、robot low state、simulator privileged state與task stage |
| \(r_t\in\mathbb R^5\) | Residual actor提出的5-D joint correction；\(\mathbf0\) 表示不介入 |
| \(Q_i^-\) | 第 \(i\) 個 Polyak target critic；估計執行候選 residual後的 discounted return |
| \(N\) | Ensemble critic數量，目前為10 |
| \(\Delta Q_{i,t}\) | 第 \(i\) 個 critic估計「執行 \(r_t\)」相對「執行zero residual」的增量價值 |
| \(\mu_t\) | Ensemble平均 residual advantage；正值代表平均認為介入較好 |
| \(\sigma_t\) | Ensemble population standard deviation；作為 disagreement／uncertainty proxy，不是校準後機率 |
| \(\beta\) | LCB uncertainty penalty；越大，gate越保守；QADV等同 \(\beta=0\) |
| \(\tau\) | Gate score threshold；primary experiments為0，單位是 critic value scale，不是成功率 |
| \(c_t\) | Critic confident gate，為0或1 |
| \(\epsilon(n)\) | Progressive Bernoulli開啟機率；不是critic uncertainty，也不是SAC action noise |
| \(\rho\), \(z_t\) | Rejected-action coverage probability（0.20）及其training-only Bernoulli sample |
| \(g_t\) | 最終 execution gate；決定 proposed residual是否真的送到environment與replay |
| \(\alpha\) | Residual-to-joint scale，目前為0.20 rad |

歷史 UNC-high no-floor使用 \(g_t=\mathbb I[\sigma_t>0.05]\)，而歷史 QADV no-floor使用
\(g_t=\mathbb I[\mu_t>0]\)；兩者都沒有 \(z_t\) coverage。UNC-high檢查的是critic分歧是否大，並沒有檢查
residual benefit的方向；而且早期 \(\mu_t,\sigma_t\) 由online critics計算，不是目前的target critics。
實作 gate使用的是standard deviation \(\sigma_t\)，若稱「critic variance」則對應的是 \(\sigma_t^2\)，兩者不應混用。
Critic又讀取 simulator privileged state，因此目前 QADV/LCB gates是mechanism
diagnostics，不是可直接部署到 real robot 的 gate。

### 2.3 Evaluation set 的性質

120 development conditions固定分成 A、B′、C、D 各30個，主要依 cup x 距離分層。它刻意讓較遠、較難的
groups占較高權重，適合 paired comparison與stress testing，但不等同 training distribution的自然加權。

這組 conditions已用於每50k training evaluation、threshold探索與實驗選擇，所以 subgroup結果只能支持
development robustness，不能取代 held-out generalization。

## 3. 主要結果

### 3.1 逐 seed training 結果

| Policy / metric | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---:|---:|---:|---:|---:|
| Progressive final | 82.5% | 80.8% | 82.5% | 72.5% | 74.2% |
| Progressive AUC | 64.2% | 63.8% | 61.0% | 60.2% | 69.1% |
| QADV-floor final | 78.3% | 86.7% | 87.5% | 83.3% | 88.3% |
| QADV-floor AUC | 60.7% | 67.3% | 71.9% | 72.5% | 71.8% |
| DCP-LCB final | 85.0% | 80.8% | 85.8% | 70.8% | 86.7% |
| DCP-LCB AUC | 72.2% | 64.4% | 64.2% | 68.5% | 66.9% |

QADV-floor的 paired final differences versus Progressive是
`[-4.2,+5.8,+5.0,+10.8,+14.2] pp`；DCP-LCB是
`[+2.5,0.0,+3.3,-1.7,+12.5] pp`。兩者都有 seed heterogeneity，held-out分析必須保留 seed pairing。

### 3.2 Evaluation-only cross-gate

每一列固定同一組 final actor/critic，只切換 deployment gate。Progressive是 current-runtime五 seed在 GPU 6
同批重跑；QADV-floor與DCP-LCB使用已驗證的 GPU 4 canonical cells。因此最可靠的是 **同一列內** 的 paired
gate contrast，不應把跨裝置 absolute difference當作 treatment effect。

這是較早的三方法audit。包含LCB1.0、兩個training distributions且統一在GPU 0完成的full matrix列於
§3.6；涉及LCB coefficient或跨cohort比較時，以§3.6為目前canonical結果。

| Trained policy | Device | Always | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |
|---|---:|---:|---:|---:|
| Progressive current | GPU 6 | 80.3% ± 5.7% / on 100.0% | 80.8% ± 6.5% / on 82.4% | 76.2% ± 4.9% / on 54.5% |
| QADV-floor | GPU 4 | 83.2% ± 8.1% / on 100.0% | 83.8% ± 7.1% / on 78.7% | 81.7% ± 4.9% / on 50.6% |
| DCP-LCB | GPU 4 | 83.2% ± 5.6% / on 100.0% | 82.7% ± 8.3% / on 75.2% | **85.5% ± 1.1% / on 45.1%** |

Seed-paired success difference versus Always：

| Trained policy | Target-QADV | Target-LCB |
|---|---:|---:|
| Progressive current | +0.5 pp | −4.2 pp |
| QADV-floor | +0.7 pp | −1.5 pp |
| DCP-LCB | −0.5 pp | +2.3 pp |

重點：training gate會改變 replay與學到的 actor；deployment gate只篩選既有 proposal。Progressive actor上，
post-hoc LCB反而降低4.2 pp；DCP-LCB training後再使用matching LCB則以45.1% intervention達到85.5%。

![Evaluation-gate comparison](docs/figures/primary_gate_comparison_progressive_current_gpu6/evaluation_gate_comparison_1m_5seeds.png)

### 3.2.1 歷史消融：沒有 coverage floor 的 critic gate（600k × 3 seeds）

在目前的 1M × 5 protocol 之前，我們曾直接讓 online critic gate 接管 residual execution：critic 第一次更新
（約32k steps）後，QADV在 `mean(Delta Q) > 0` 時介入；UNC050則在 `std(Delta Q) > 0.05`、也就是 critic
意見分歧較大時介入。兩者都**沒有 rejected-action coverage floor**。相同實驗中的 Progressive baseline在
100k後全開 residual。三組都使用相同 RONLY 5-D joint residual、`alpha=0.20 rad`、R0 reward、16 envs、
weak SmolVLA checkpoint與120個 development conditions。

| Historical training gate | Seeds | 600k final success | 0–600k AUC | Best dev success | Final eval residual-on | 100k–600k train residual-on |
|---|---:|---:|---:|---:|---:|---:|
| Progressive baseline | 3 | **72.5% ± 5.5%** | **58.3% ± 2.7%** | 78.3% ± 3.3% | 100.0% ± 0.0% | 99.9% ± 0.0% |
| QADV, no floor | 3 | 68.6% ± 16.1% | 49.7% ± 13.7% | 70.8% ± 17.5% | 75.1% ± 2.7% | 68.4% ± 0.6% |
| UNC-high, no floor | 3 | 62.5% ± 14.7% | 44.2% ± 7.2% | 66.9% ± 8.1% | 33.3% ± 2.0% | 24.7% ± 2.8% |

Final success相對同 seed Progressive的 paired differences：

| Historical critic gate | Seed 1 | Seed 2 | Seed 3 | Mean difference |
|---|---:|---:|---:|---:|
| QADV, no floor | −23.3 pp | +11.7 pp | 0.0 pp | −3.9 pp |
| UNC-high, no floor | −26.7 pp | +9.2 pp | −12.5 pp | −10.0 pp |

這組結果顯示兩個 failure modes。第一，QADV no-floor的平均並未優於 baseline，而且 final SD從5.5%增至
16.1%；尤其 seed 1只有50.0%，符合 critic早期拒絕 action後失去反事實資料、錯誤持續自我強化的風險。
第二，UNC-high確實把 intervention降至33.3%，但 final success平均低10.0 pp；**critic不確定不等於 residual
有益**，所以 uncertainty較適合作為 LCB penalty，而不是介入 trigger。

這是目前「100k handoff + target critic + 20% training-only floor」設計的歷史動機，但**不是乾淨的 floor-only
ablation**：除了floor之外，critic接管時間、online/target critic與training budget也同時改變。因此不能用此表
單獨宣稱20% floor造成後來的改善。逐 seed、stage reach與原始 run索引見
[`docs/WHEN_TO_ADD_RESIDUAL_RESULTS_20261201.md`](docs/WHEN_TO_ADD_RESIDUAL_RESULTS_20261201.md)。

### 3.3 Difficulty-group robustness

固定 development set 上的 native 1M success（5 seeds mean ± SD）：

| Training policy | A | B′ | C | D |
|---|---:|---:|---:|---:|
| Progressive | 80.0% ± 8.5% | 82.7% ± 8.6% | 80.7% ± 5.5% | 70.7% ± 12.3% |
| QADV-floor | **86.0% ± 4.3%** | **90.7% ± 4.3%** | **84.7% ± 7.3%** | **78.0% ± 7.7%** |
| DCP-LCB | 80.7% ± 3.7% | 87.3% ± 19.2% | 82.7% ± 6.0% | 76.7% ± 10.0% |

相對 Progressive 的 group-wise mean differences：

- QADV-floor：`[+6.0,+8.0,+4.0,+7.3] pp`
- DCP-LCB：`[+0.7,+4.7,+2.0,+6.0] pp`

QADV-floor的改善不是由單一 difficulty group驅動。DCP-LCB四組方向也為正，但幅度較小，且 B′ 的 seed
variance很大。這是 subgroup robustness evidence，不是 unseen-condition generalization。

#### Wall-height diagnostic

A/B′/C/D主要依 cup x 分層，沒有控制牆高。為檢查 wall-height interaction，將完整 training range
`0.05–0.13 m` 事後切成四個等寬2 cm bins。Condition數分別為33、33、24、30，因此這是 post-hoc
development diagnostic，不是平衡或 preregistered test。

| Training policy | 5–7 cm | 7–9 cm | 9–11 cm | 11–13 cm |
|---|---:|---:|---:|---:|
| Progressive | 78.2% ± 9.4% | 81.8% ± 4.3% | 77.5% ± 8.6% | 76.0% ± 9.5% |
| QADV-floor | 84.8% ± 4.3% | 83.6% ± 9.7% | **89.2% ± 2.3%** | **82.7% ± 5.5%** |
| DCP-LCB | **85.5% ± 5.0%** | **87.3% ± 2.5%** | 80.0% ± 8.0% | 73.3% ± 14.3% |

相對 Progressive 的 wall-height-bin mean differences：

- QADV-floor：`[+6.7,+1.8,+11.7,+6.7] pp`，四段皆為正。
- DCP-LCB：`[+7.3,+5.5,+2.5,−2.7] pp`；最高牆11–13 cm轉為負，且 seed variance最大。

因此目前 evidence 對 QADV-floor 較有利：改善同時跨 cup-distance groups 與 wall-height bins。DCP-LCB可能在
高牆 regime因 confidence penalty 過度拒絕 residual；held-out set應把牆高納入明確 strata，並檢查該 bin 的
intervention rate，而不是只看 pooled success。

<!-- STUDY4_F5B_START -->
### 3.4 Harder frozen development set：Study4 F5-BRIDGE

這是新提供的 **harder development set**，不是未見過的 held-out test。固定120 conditions、10個 cup-distance cells（每格12），condition SHA `23fcb2f...a9718`；三組均使用同一批1M final checkpoints、seeds 1–5，並在 GPU 6 跑 Always／QADV／LCB 三種 deployment gates。

`Inner`／`Outer`是cup初始x距離分區，與牆高無關：Inner為 `0.83–0.89 m`（3 cells、36 conditions），Outer為 `0.91–1.05 m`（7 cells、84 conditions）；`0.89–0.91 m`沒有condition。兩區都是同一development set，不是train/test切分。

Native gate 的 strict success（5 seeds mean ± SD）：

| Training policy / native deployment | Inner (0.83–0.89 m) | Outer (0.91–1.05 m) | All 120 | Residual-on |
|---|---:|---:|---:|---:|
| Progressive baseline / Always | 85.0% ± 8.0% | 30.7% ± 3.1% | 47.0% ± 3.8% | 100.0% ± 0.0% |
| QADV-floor / Target-QADV > 0 | 88.9% ± 2.0% | 32.1% ± 8.9% | 49.2% ± 5.9% | 78.2% ± 4.1% |
| DCP-LCB / Target-LCB beta=0.5 > 0 | 87.2% ± 7.2% | 31.4% ± 6.3% | 48.2% ± 5.5% | 45.1% ± 7.5% |

完整 cross-gate（success / residual-on）：

| Trained policy | Always | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |
|---|---:|---:|---:|
| Progressive baseline | 47.0% ± 3.8% / on 100.0% ± 0.0% | 47.2% ± 4.2% / on 82.2% ± 4.0% | 47.2% ± 3.4% / on 54.3% ± 5.5% |
| QADV-floor | 45.5% ± 6.7% / on 100.0% ± 0.0% | 49.2% ± 5.9% / on 78.2% ± 4.1% | 44.5% ± 5.9% / on 51.4% ± 6.7% |
| DCP-LCB | 50.0% ± 3.1% / on 100.0% ± 0.0% | 50.3% ± 6.3% / on 77.3% ± 3.0% | 48.2% ± 5.5% / on 45.1% ± 7.5% |

最遠兩格是刻意的 failure-floor probe；若三組都接近0，不能用該區域的平手推論方法等價。
這批 set 已被稱為 development set，因此可用來做較難條件的 robustness 比較，但不把措辭升級為 held-out generalization。

![Study4 F5-BRIDGE native distance cells](docs/figures/study4_f5b_primary_cross_gate/native_success_by_distance_cell.png)
<!-- STUDY4_F5B_END -->

<!-- STUDY4_HARD_TRAINING_START -->
### 3.5 Hard-union training：1M × 5 paired seeds

三組都在 `configs/env_hard_f5b.yaml` 的連續 hard-union reset distribution上從頭訓練；它包含原本training support與F5-BRIDGE support。Checkpoint evaluation使用同一F5-BRIDGE 120 conditions，因此這是 **in-distribution development performance**，不是held-out generalization。

`Inner`／`Outer`只描述cup的初始x距離，不是牆高：Inner是 `0.83–0.89 m` 的3個distance cells（36 conditions），Outer是 `0.91–1.05 m` 的7個cells（84 conditions）；`0.89–0.91 m`沒有condition。Outer代表cup起點離robot更遠，但兩者都來自同一組F5-BRIDGE development set，不是train/test切分，也不保證只有距離這一項難度不同。

| Training gate | 1M final | Native residual-on | Inner | Outer |
|---|---:|---:|---:|---:|
| Base VLA | 11.7% (frozen) | 0.0% | 38.9% | 0.0% |
| Baseline | 32.3% ± 9.7% | 100.0% ± 0.0% | 62.8% ± 11.7% | 19.3% ± 10.6% |
| QADV-floor | 36.3% ± 8.7% | 77.5% ± 4.2% | **82.2% ± 5.4%** | 16.7% ± 10.6% |
| DCP-LCB | **40.7% ± 5.8%** | 39.5% ± 2.0% | 81.7% ± 8.0% | **23.1% ± 6.4%** |

同一批final native evaluations依wall height事後分箱如下。五個2 cm bins的condition數依序為 `[25, 25, 27, 17, 26]`；表中為5 seeds strict success mean ± sample SD。

| Training gate | 4–6 cm | 6–8 cm | 8–10 cm | 10–12 cm | 12–14 cm |
|---|---:|---:|---:|---:|---:|
| Progressive | 36.8% ± 10.7% | 33.6% ± 12.2% | 28.9% ± 10.3% | 38.8% ± 13.5% | 26.2% ± 12.0% |
| QADV-floor | 39.2% ± 5.2% | 42.4% ± 10.8% | 32.6% ± 8.0% | 38.8% ± 15.9% | 30.0% ± 10.0% |
| DCP-LCB | 44.8% ± 9.1% | 42.4% ± 6.7% | 28.9% ± 8.4% | 50.6% ± 12.2% | 40.8% ± 6.4% |

相對hard Progressive的seed-paired效果：

| Gate | Final difference | Paired t 95% interval | AUC difference |
|---|---:|---:|---:|
| QADV-floor | +4.0 pp | -8.3 ～ +16.3 pp | +1.5 pp |
| DCP-LCB | +8.3 pp | -2.5 ～ +19.2 pp | +7.1 pp |

在這個更寬的training distribution，DCP-LCB同時得到最高final與AUC，並把residual-on降到約40%；方向上優於hard Progressive，但5-seed final CI仍跨0，應稱為目前最強candidate而非顯著勝者。
QADV-floor主要改善inner zone，outer反而沒有超過Progressive；DCP-LCB在inner與outer都較穩。三組在最遠兩格 `1.01–1.05 m` 仍全部為0，顯示主要限制可能是task feasibility／horizon，不能靠gate training消除。
Wall-height表是post-hoc diagnostic：各bin樣本數不相等，也沒有在每個height bin內控制cup distance、clearance與其他初始條件。因此可用來找出可能的failure regime，但不能把bin差異單獨歸因於牆高，也不應從這張表宣稱跨牆高generalization。
與『原distribution訓練、再到F5-BRIDGE評估』的47–49%相比，hard-union從頭訓練的32–41%較低；因此擴大support在固定1M budget下沒有自動提升absolute performance，可能有coverage dilution或optimization budget不足。這是跨training-distribution比較，不應歸因給gate本身。

![Study4 hard training curves](docs/figures/study4_hard_training/training_comparison_1m_5seeds.png)

![Study4 hard final cells](docs/figures/study4_hard_training/final_native_by_distance_cell.png)

<!-- HARD_RLOOD_NATIVE_START -->
#### Frozen `rlood_cup_n240` native-only evaluation

使用固定 `results/study6/rlood_cup/conds/rlood_cup_n240.json` 的240 conditions：Inner 120、Outer 120，wall height 4–14 cm、cup x 0.83–1.05 m。三組均使用同一批Hard-F5B-union 1M checkpoints與seeds 1–5；每個actor只使用其native deployment gate，不做cross-gate或threshold selection。Base VLA是一次deterministic residual-OFF reference，沒有RL seed或AUC。

| Evaluation policy | Inner 120 | Outer 120 | All 240 | Residual-on |
|---|---:|---:|---:|---:|
| Base VLA | 50.8% | 4.6% | 27.7% | 0.0% |
| Baseline | 60.3% ± 13.4% | 22.7% ± 10.2% | 41.5% ± 11.0% | 100.0% ± 0.0% |
| QADV-floor| 74.5% ± 9.1% | 20.2% ± 9.8% | 47.3% ± 9.1% | 77.8% ± 3.5% |
| DCP-LCB| **80.7% ± 1.6%** | **23.7% ± 6.7%** | **52.2% ± 3.4%** | 41.1% ± 1.0% |

Per-seed native success：

| Training policy | Seed | Inner | Outer | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| Progressive | 1 | 65.0% | 18.3% | 41.7% | 100.0% |
| Progressive | 2 | 77.5% | 30.0% | 53.8% | 100.0% |
| Progressive | 3 | 62.5% | 27.5% | 45.0% | 100.0% |
| Progressive | 4 | 40.8% | 6.7% | 23.8% | 100.0% |
| Progressive | 5 | 55.8% | 30.8% | 43.3% | 100.0% |
| QADV-floor | 1 | 77.5% | 26.7% | 52.1% | 78.0% |
| QADV-floor | 2 | 70.0% | 20.8% | 45.4% | 71.8% |
| QADV-floor | 3 | 68.3% | 15.0% | 41.7% | 80.5% |
| QADV-floor | 4 | 67.5% | 6.7% | 37.1% | 78.3% |
| QADV-floor | 5 | 89.2% | 31.7% | 60.4% | 80.5% |
| DCP-LCB | 1 | 80.0% | 25.0% | 52.5% | 40.9% |
| DCP-LCB | 2 | 79.2% | 25.0% | 52.1% | 39.6% |
| DCP-LCB | 3 | 80.8% | 12.5% | 46.7% | 41.2% |
| DCP-LCB | 4 | 83.3% | 25.0% | 54.2% | 41.4% |
| DCP-LCB | 5 | 80.0% | 30.8% | 55.4% | 42.3% |

這個set只用於native-policy robustness描述；沒有在outcomes上挑gate。Base只有一次deterministic rollout，不能把它的單次值當作5-seed variance estimate。

![Hard-union native success by zone](docs/figures/study4_hard_union_rlood_cup_native/native_success_by_zone.png)

![Hard-union native success by cell](docs/figures/study4_hard_union_rlood_cup_native/native_success_by_cell.png)
<!-- HARD_RLOOD_NATIVE_END -->
<!-- STUDY4_HARD_TRAINING_END -->

<!-- DCP_LCB100_ABLATION_START -->
### 3.6 DCP-LCB uncertainty coefficient ablation：0.5 vs 1.0

兩個training distributions分開報告。Residual policies的training數值是1M final、5 paired seeds；Base policy沒有RL training curve，因此不報Final/AUC，而是在完全相同的120個evaluation conditions上另跑一次deterministic residual-OFF reference。

#### Original training distribution

Base-policy evaluation reference：

| Evaluation policy | Strict success | Residual-on | N |
|---|---:|---:|---:|
| Base VLA（residual OFF） | 11.7% | 0.0% | 120 |

Residual-RL training summary：

| Training policy | Final | AUC | Native on |
|---|---:|---:|---:|
| Progressive | 78.5% ± 4.8% | 63.7% ± 3.5% | 100.0% ± 0.0% |
| QADV-floor | 84.8% ± 4.1% | 68.9% ± 5.0% | 79.7% ± 2.6% |
| LCB0.5 | 81.8% ± 6.5% | 67.2% ± 3.3% | 44.7% ± 5.4% |
| LCB1.0 | 79.2% ± 6.1% | 61.9% ± 3.4% | 24.2% ± 1.4% |

Cross-gate success / intervention：

| Trained policy | Always | QADV | LCB0.5 | LCB1.0 |
|---|---:|---:|---:|---:|
| Progressive | 80.3% / on 100.0% | 81.3% / on 83.3% | 79.5% / on 55.9% | 64.0% / on 30.1% |
| QADV-floor | 82.5% / on 100.0% | 83.8% / on 80.2% | 82.0% / on 50.5% | 71.5% / on 27.3% |
| LCB0.5 | 83.5% / on 100.0% | 83.5% / on 75.9% | 84.3% / on 45.1% | 75.2% / on 22.6% |
| LCB1.0 | 79.0% / on 100.0% | 83.8% / on 75.0% | 83.8% / on 44.6% | 80.7% / on 25.0% |

#### Hard-F5B union training distribution

Base-policy evaluation reference：

| Evaluation policy | Strict success | Residual-on | N |
|---|---:|---:|---:|
| Base VLA（residual OFF） | 11.7% | 0.0% | 120 |

Residual-RL training summary：

| Training policy | Final | Native on |
|---|---:|---:|
| Baseline | 32.3% ± 9.7% | 100.0% ± 0.0% |
| QADV-floor | 36.3% ± 8.7% | 77.5% ± 4.2% |
| LCB0.5 | **40.7% ± 5.8%** | 39.5% ± 2.0% |
| LCB1.0 | 30.7% ± 4.2% | 12.8% ± 4.5% |

Cross-gate success / intervention：

| Trained policy | Always | QADV | LCB0.5 | LCB1.0 |
|---|---:|---:|---:|---:|
| Progressive | 33.8% / on 100.0% | 34.7% / on 79.5% | 37.5% / on 45.1% | 29.5% / on 19.2% |
| QADV-floor | 34.8% / on 100.0% | 35.2% / on 76.7% | 35.8% / on 42.3% | 30.2% / on 16.3% |
| LCB0.5 | 37.8% / on 100.0% | 44.8% / on 76.3% | 40.7% / on 41.7% | 36.3% / on 17.9% |
| LCB1.0 | 24.5% / on 100.0% | 30.8% / on 73.4% | 33.3% / on 34.1% | 30.5% / on 13.3% |

LCB1.0比LCB0.5更保守；是否值得由success–intervention Pareto決定，不只看單一success。

![LCB beta training comparison](docs/figures/lcb100_ablation/training_curves.png)

![LCB beta cross-gate comparison](docs/figures/lcb100_ablation/cross_gate.png)
<!-- DCP_LCB100_ABLATION_END -->

<!-- STUDY6_H180_CURRENT_START -->
### 3.7 Fixed-wall 18 cm test：current 1M checkpoints

固定使用 `results/study6/conds/fixwall_test_h180_n240.json`（SHA `bd5467f6...ca057a`）的240個新placements：每個distance cell 24題，Inner 72題、Outer 168題，所有wall height均為18 cm。每組是5個預先選定的1M checkpoints；deployment gate也在看test結果前固定為該training policy的native gate，沒有在test set上做threshold或cross-gate選擇。

18 cm超出original training的13 cm上限，也超出hard-F5B training的14 cm上限。對hard-trainedpolicies主要是wall-height shift；對original-trained policies，部分Outer cup distances也同時超出原本0.95 m的training上限。

#### Original training distribution

| Training policy / native gate | All 240 | Inner 72 | Outer 168 | Residual-on | Pooled successes |
|---|---:|---:|---:|---:|---:|
| Progressive / `always` | 31.1% ± 13.7% | 57.5% ± 27.2% | 19.8% ± 8.6% | 100.0% ± 0.0% | 373/1200 |
| QADV-floor / `target_qadv_000` | 30.0% ± 4.5% | 59.7% ± 6.6% | 17.3% ± 4.7% | 76.4% ± 3.8% | 360/1200 |
| LCB0.5 / `target_lcb_b050` | 30.8% ± 7.8% | 60.3% ± 15.9% | 18.1% ± 5.0% | 43.3% ± 7.3% | 369/1200 |
| LCB1.0 / `target_lcb_b100` | 24.4% ± 5.3% | 51.4% ± 11.8% | 12.9% ± 2.9% | 26.9% ± 5.6% | 293/1200 |

#### Hard-F5B union training distribution

| Training policy / native gate | All 240 | Inner 72 | Outer 168 | Residual-on | Pooled successes |
|---|---:|---:|---:|---:|---:|
| Progressive / `always` | 24.1% ± 9.5% | 48.1% ± 18.4% | 13.8% ± 8.0% | 100.0% ± 0.0% | 289/1200 |
| QADV-floor / `target_qadv_000` | 27.2% ± 7.2% | 57.8% ± 10.1% | 14.0% ± 7.1% | 76.1% ± 4.5% | 326/1200 |
| LCB0.5 / `target_lcb_b050` | 35.7% ± 4.9% | 72.2% ± 2.2% | 20.0% ± 6.9% | 40.7% ± 2.9% | 428/1200 |
| LCB1.0 / `target_lcb_b100` | 17.0% ± 3.6% | 39.7% ± 12.4% | 7.3% ± 5.3% | 12.0% ± 2.8% | 204/1200 |

Seed-paired native success differences versus同cohort Progressive：

| Training distribution / gate | Mean difference | Paired t 95% interval |
|---|---:|---:|
| Original / QADV-floor | −1.1 pp | −18.6 ～ +16.4 pp |
| Original / LCB0.5 | −0.3 pp | −18.5 ～ +17.8 pp |
| Original / LCB1.0 | −6.7 pp | −24.7 ～ +11.3 pp |
| Hard-F5B / QADV-floor | +3.1 pp | −12.4 ～ +18.6 pp |
| Hard-F5B / LCB0.5 | +11.6 pp | −2.0 ～ +25.2 pp |
| Hard-F5B / LCB1.0 | −7.1 pp | −16.5 ～ +2.4 pp |

Hard LCB0.5相對hard QADV-floor的paired difference為 **+8.5 pp**（`+5.3 ～ +11.7 pp`），相對hard
LCB1.0為+18.7 pp（`+11.0 ～ +26.3 pp`）。這支持「moderate uncertainty penalty」作為目前stress-test
candidate；但LCB0.5相對Progressive的5-seed interval仍跨0，不能宣稱已建立對所有baselines的統計優勢。

Original-trained三個非LCB1方法在18 cm pooled success幾乎相同，但LCB0.5只執行43.3% residual，顯示其主要
價值是intervention efficiency，不是stress-test success提升。Hard-trained LCB0.5則同時提高observed mean與
降低intervention；這也說明gate排序會隨training support改變。

這是固定test protocol的描述性比較。18 cm是先前用另一組joint-model development results選出的stress height；
本研究的current checkpoints沒有用這240題選checkpoint或gate，但這也不是最終盲測。後續不應根據本表再調gate
並回到同一test set宣稱改善。

![Study6 current checkpoints by distance cell](docs/figures/study6_h180_current/native_success_by_distance_cell.png)
<!-- STUDY6_H180_CURRENT_END -->

### 3.8 Rollout demo videos

以下presentation clips均使用Hard-F5B-union training、1M-step seed-1 checkpoint，以及各policy的native deployment gate。每支影片左右分別是wrist/table camera；畫面上方標註情境、training setting、gate、condition、結果與當下residual ON/OFF。核心集合涵蓋每個情境的success/failure，另補一支Progressive在Outer的failure，方便和QADV-floor直接比較。

| Scenario | Outcome | Training setting / deployment gate | Video |
|---|---|---|---|
| Inner | Success | Progressive / Always | [cond 001](docs/videos/when_gate_demos/inner_progressive_hard_s1_cond001_success.mp4) |
| Inner | Failure (timeout) | Progressive / Always | [cond 051](docs/videos/when_gate_demos/inner_progressive_hard_s1_cond051_failure.mp4) |
| Outer | Success | QADV-floor / Target-QADV > 0 | [cond 003](docs/videos/when_gate_demos/outer_qadv_floor_hard_s1_cond003_success.mp4) |
| Outer | Failure (timeout) | QADV-floor / Target-QADV > 0 | [cond 009](docs/videos/when_gate_demos/outer_qadv_floor_hard_s1_cond009_failure.mp4) |
| Outer | Failure (timeout) | Progressive / Always | [cond 009](docs/videos/when_gate_demos/outer_progressive_hard_s1_cond009_failure.mp4) |
| Fixed-wall 18 cm OOD | Success | DCP-LCB β=0.5 / Target-LCB > 0 | [cond 000](docs/videos/when_gate_demos/h180_dcp_lcb050_hard_s1_cond000_success.mp4) |
| Fixed-wall 18 cm OOD | Failure (timeout) | DCP-LCB β=0.5 / Target-LCB > 0 | [cond 009](docs/videos/when_gate_demos/h180_dcp_lcb050_hard_s1_cond009_failure.mp4) |

影片是對既有evaluation condition的可視化replay，不是新增的aggregate evidence。逐step rendering可能讓non-success subtype在fall與timeout之間改變，因此recording只assert success/failure class；checkpoint、condition set、reference evaluation與video SHA256見[video manifest](docs/videos/when_gate_demos/manifest.json)。

## 4. 研究解讀

### 4.1 為什麼 QADV-floor 比早期 critic gate 穩定？

早期 scratch critic gate在約32k第一次 critic update後便完全接管 execution。Critic拒絕某類 action後，replay更少
觀察該 action真正執行的結果，形成 selective-data feedback loop。QADV-floor用三個設計降低這個問題：

1. 前100k progressive handoff，先建立由低到高的 residual coverage。
2. 使用 Polyak target critic，降低 gate flicker。
3. 對 critic拒絕的 proposals保留20% training-only execution coverage。

目前結果支持這個 **組合 treatment**，但不能單獨把改善歸因於 coverage floor；handoff、target critic與floor仍需
ablation分離。

### 4.2 Uncertainty 應是 penalty，不是 intervention trigger

「uncertainty高就介入」缺乏 benefit direction：critic不知道 residual效果，不代表 residual有益。DCP-LCB較合理：
只有 `predicted benefit − uncertainty penalty > 0` 才介入。但penalty也不能無限制增加：\(\beta=0.5\)在兩個
training distributions維持較好的success–intervention tradeoff，\(\beta=1.0\)則在development training metrics與
18 cm stress test都付出明顯success cost。結論不是「越保守越好」，而是uncertainty penalty需要獨立calibration。

### 4.3 目前可宣稱與不可宣稱

可以宣稱：

- 三組 primary experiments使用相同 initial training distribution與paired seeds。
- QADV-floor在既有 development set上有最高平均 final/AUC，且四個 difficulty groups的平均差都為正。
- DCP-LCB大幅降低 intervention，並保持具競爭力的 development success。
- QADV-floor是 performance candidate；DCP-LCB是 intervention-efficiency candidate。
- 在hard-union training cohort中，DCP-LCB同時有最高平均final/AUC與最低 intervention；gate排序會隨
  training distribution改變，不能把Study3的排序直接外推到更寬support。
- 在固定18 cm stress test，original-trained LCB0.5以43.3% intervention維持與Always／QADV相近的約31%
  success；hard-trained LCB0.5以40.7% intervention得到最高observed mean 35.7%。
- \(\beta=1.0\)在兩個training distributions都比\(\beta=0.5\)更少介入但更低success；目前資料不支持
  「越保守越好」。

不可宣稱：

- QADV-floor或DCP-LCB已證明對 unseen conditions泛化較好。
- DCP-LCB與QADV-floor success等價。
- QADV-floor的改善單獨來自20% coverage floor。
- Privileged critic gate可直接部署到真實機器人。
- Hard-trained LCB0.5已被證明對所有OOD條件或所有baselines顯著較好。
- 可以依§3.6或§3.7選出最佳deployment gate，再回到相同conditions當作未偏誤的test結果。

## 5. 下一個決定性實驗

### 5.1 Counterfactual timing characterization

目前結果證明timing會改變success–intervention tradeoff，但尚未直接回答「哪些step真的值得介入」。下一個最能
解釋方法的實驗是在相同simulator state分支執行proposed residual與zero residual：

\[
\Delta G_t^{\mathrm{oracle}}=G_t(r_t)-G_t(\mathbf0).
\]

以\(\Delta G_t^{\mathrm{oracle}}>0\)作為policy-dependent oracle label，報告QADV／LCB gate的precision、recall、
false-positive／false-negative intervention與regret，並依task stage、distance、wall clearance、contact state與
residual magnitude分層。這會區分「較少介入是因為更準確」與「只是更保守」。

### 5.2 Fresh confirmation after freezing the current finding

18 cm這240題之後不得再用於threshold、\(\beta\)、checkpoint或deployment gate selection。新的confirmation
應在產生outcomes前凍結：

- Hard Progressive、QADV-floor、LCB0.5與LCB1.0的current 1M checkpoints。
- 各方法預先指定的native gate；primary contrast為hard LCB0.5 versus hard QADV與Progressive。
- New condition generator／JSON hash、sample size、distance與wall-height strata。
- Success、intervention與paired analysis definitions。

使用全新placements與至少兩個independent process repeats；只有fresh set可以用來確認hard LCB0.5的
18 cm finding。若要比較不同deployment gates，應另設calibration split，不能在confirmation outcomes上選gate。

### 5.3 Clean floor-only ablation

早期no-floor結果同時改變handoff、online／target critic與budget，不能識別coverage floor本身的效果。應固定
100k handoff、target critic、\(\beta\)與1M × 5，只比較\(\rho=0\)和\(\rho=0.20\)；若資源允許再加入
\(\rho=0.10\)。這是驗證DCP中coverage-preserving設計的必要消融。

## 6. Artifacts 與 provenance

| Artifact | Path |
|---|---|
| Primary training summary / CSV / curves | [`docs/figures/primary_gate_comparison/`](docs/figures/primary_gate_comparison/) |
| Progressive current GPU 6 evaluation | [`docs/figures/primary_gate_comparison_progressive_current_gpu6/`](docs/figures/primary_gate_comparison_progressive_current_gpu6/) |
| QADV-floor / DCP-LCB GPU 4 canonical evaluation | [`docs/figures/primary_gate_comparison_gpu4_repeat1/`](docs/figures/primary_gate_comparison_gpu4_repeat1/) |
| Progressive replacement runs | [`residual/runs/study3/ronly/`](residual/runs/study3/ronly/) |
| QADV-floor runs | [`residual/runs/study3/when_gate_floor/`](residual/runs/study3/when_gate_floor/) |
| DCP-LCB runs | [`residual/runs/study3/when_gate_dcp_lcb/`](residual/runs/study3/when_gate_dcp_lcb/) |
| Progressive cross-gate runs | [`residual/runs/study3/primary_gate_eval_1m_progressive_current_gpu6_repeat1/`](residual/runs/study3/primary_gate_eval_1m_progressive_current_gpu6_repeat1/) |
| Gate implementation | [`residual/results/study3/ronly/dsrl_critic_gate.py`](residual/results/study3/ronly/dsrl_critic_gate.py) |
| Gate helpers | [`residual/src/t1rl/rl/critic_gate.py`](residual/src/t1rl/rl/critic_gate.py) |
| Training runner / config validation | [`residual/results/study3/ronly/run_ronly.py`](residual/results/study3/ronly/run_ronly.py) |
| Primary summarizer | [`scripts/summarize_primary_gate_comparison.py`](scripts/summarize_primary_gate_comparison.py) |
| Study4 F5-BRIDGE cross-gate summary | [`docs/figures/study4_f5b_primary_cross_gate/`](docs/figures/study4_f5b_primary_cross_gate/) |
| Study4 hard-union training summary / curves | [`docs/figures/study4_hard_training/`](docs/figures/study4_hard_training/) |
| Study4 hard-union 15 training runs | [`residual/runs/study4/hard_f5b_training/`](residual/runs/study4/hard_f5b_training/) |
| Study4 hard-training summarizer | [`scripts/summarize_study4_hard_training.py`](scripts/summarize_study4_hard_training.py) |
| LCB0.5／1.0 training and full cross-gate summary | [`docs/figures/lcb100_ablation/`](docs/figures/lcb100_ablation/) |
| LCB1.0 original training runs | [`residual/runs/study4/dcp_lcb100/original/`](residual/runs/study4/dcp_lcb100/original/) |
| LCB1.0 hard-F5B training runs | [`residual/runs/study4/dcp_lcb100/hard_f5b/`](residual/runs/study4/dcp_lcb100/hard_f5b/) |
| Original 4×5×4 cross-gate runs | [`residual/runs/study4/lcb100_cross_gate/original/`](residual/runs/study4/lcb100_cross_gate/original/) |
| Hard-F5B 4×5×4 cross-gate runs | [`residual/runs/study4/lcb100_cross_gate/hard_f5b/`](residual/runs/study4/lcb100_cross_gate/hard_f5b/) |
| Fixed 18 cm conditions | [`residual/results/study6/conds/fixwall_test_h180_n240.json`](residual/results/study6/conds/fixwall_test_h180_n240.json) |
| Fixed 18 cm native evaluation summary | [`docs/figures/study6_h180_current/`](docs/figures/study6_h180_current/) |
| Fixed 18 cm evaluation runs | [`residual/runs/study6/h180_test_native_1m/`](residual/runs/study6/h180_test_native_1m/) |

完整性：三組 training 15/15 runs達1,000,192 steps，final evaluation存在，`nonfinite=0`、termination mismatch 0；
Progressive current cross-gate 15/15 cells complete。QADV-floor與DCP-LCB evaluation cells來自已驗證的 GPU 4
canonical audit。Study4 hard-union三組另有15/15 runs達1,000,192 steps、各21個F5-BRIDGE evaluations，
`nonfinite=0`、termination mismatch 0。LCB1.0 original與hard cohorts共10/10 training runs完成；
LCB beta full cross-gate共40/40 policy rows × 4 gates完成；fixed 18 cm native evaluation共40/40 checkpoints ×
240 conditions完成，所有formal summaries均已產生。Historical screening artifacts仍保留在
`docs/figures/` 與 `residual/runs/study3/`，但不再混入本文件主結論。
