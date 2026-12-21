# SO-101 Bench bin1：critic 的 observation 設置

critic 是 10 個網路的 ensemble。每個網路的輸入都是下面五塊接起來，經過 2 層 512 的 MLP（LayerNorm + ReLU），輸出一個 Q 值。

程式位置：
- critic 網路：`src/t1rl/rl/sac.py` 的 `Critic`
- gate 打分時組 critic 輸入：`results/study3/ronly/dsrl_critic_gate.py:76`
- critic 輸入的 low-dim 部分：`src/t1rl/rl/dsrl.py:194`、`:223`
- 特權狀態：`results/bench_bin1/bin1_env.py:117` 的 `critic_priv`
- 階段機：`results/bench_bin1/bin1_stages.py`
- VLA 特徵：`results/bench_bin1/bin1_features.py`

## 輸入組成

| Block | Dim | Content | Actor sees it? |
|---|---|---|---|
| VLA feature | 960 → linear 256 | SmolVLA prefix tokens (wrist + overhead cameras), pooled over the 32 grid tokens by one softmax attention query fitted on this task | yes |
| Robot low-dim | 19 | joint pos 6 + joint vel 6 + time left in the episode (s) 1 + last executed joint target 6 | yes |
| Privileged sim state (`critic_priv`) | 38 | simulator ground truth, see below | **no** |
| Stage one-hot | 5 | approach / grasp / lift / above bin / in bin, from the stage machine | **no** |
| Action | 5 | the **executed** residual on joints 0–4 (0 when the gate is off) | – (the actor outputs it) |

critic 的全部輸入：256（投影後的特徵）+ 19 + 38 + 5 + 5 = 323 維。
actor 的輸入只有：256（投影後的特徵）+ 19 = 275 維。

## `critic_priv` 的 38 維

座標都扣掉各 env 的原點。順序和 `critic_priv()` 裡的 `torch.cat` 相同。

| Part | Dim |
|---|---|
| Object position | 3 |
| Object orientation (quaternion, wxyz) | 4 |
| Object linear velocity | 3 |
| Object angular velocity | 3 |
| Bin position | 3 |
| Object position in the bin frame | 3 |
| Gripper body position | 3 |
| Jaw body position | 3 |
| Object − gripper | 3 |
| Contact force on the object from the gripper link | 3 |
| Contact force on the object from the jaw link | 3 |
| Gripper / jaw contact-force norms | 2 |
| Gripper joint position | 1 |
| Max contact-force norm over all robot links | 1 |
| **Total** | **38** |

reset 後的第一步，接觸力設為 0，因為感測器還留著上一回合的接觸。

## 和同學的設定比較

| Item | T1 (teammates, When-gate) | SO-101 bin1 (this work) |
|---|---|---|
| Critic input layout | feature + low + priv 38 + stage one-hot + action | same |
| Priv content | cup, wall, tray | object, bin (mapped one to one: cup → object, wall → bin, tray → object in bin frame) |
| Stages | T1 stage machine | 5 stages of the bin task |
| Attention-pool query | fitted on T1 (cup position) | refitted on bin1 rollouts (object position, object − gripper) |
| Ensemble / gate | 10 critics; δ = Q(s,r) − Q(s,0) | same, files unchanged |

## 解讀

- critic 是 **asymmetric** 的：它讀模擬器的真值，知道物件、bin、夾爪的精確位置，也知道接觸和階段。actor 只看得到 VLA 特徵和關節狀態。
- 所以這是模擬中的機制診斷，不能直接搬到真機。
- 特徵預測物件位置的 R² 約 0.70（只用平均池化是 0.57）。actor 對物件位置只有大概的印象，就算 critic 判斷得對，actor 也很難學出公分等級的修正（這點是推論，還沒驗證）。
