# SO-101 Bench 單物件放進 bin：BC SmolVLA baseline 與 critic-gated residual RL（期中報告）

> 資料截至 2026-12-21 23:57。種子 1 的 ±0.05 rad 三組都已跑完 1M 步，最終 test（256 題）和 go/no-go 也都完成。go/no-go 沒通過，所以沒有跑種子 2–5。
> 「為什麼練不起來」的完整診斷，包括和 T1 逐項比對、E1–E4 不訓練的實驗，在 `why_no_learning.md`。本報告 4.1 節裡和它衝突的舊說法已經更正。
> 圖由 `plot_baseline.py` 產生，放在 `figs_baseline/`。重新執行就會更新到當下的數字。

## 重點

- **Baseline：** 在 SO-101 Bench 的 3,629 集模擬示範上 BC 了一個 SmolVLA。單物件放進 bin 的 **test 成功率 24.2%**（95% CI 19.4–29.8%，n = 256）。失敗主要卡在夾取：只有 41% 的回合夾到物件。
- **RL，修正上限 ±0.20 rad（同學的預設）：** 三組 gate 在 50k 步內全部掉到接近 0%，之後沒有回升。
- **原因：** 不訓練、只在 base 上加隨機修正就能看出來。±0.20 rad 的隨機修正本身就讓成功率變成 0%，±0.05 rad 則只從 23.4% 降到 18.8%。上限太大，RL 探索時幾乎拿不到成功獎勵。但這不是完整的解釋：T1 在 ±0.20 的隨機修正下也只剩 2.5%，之後仍然練得起來。
- **RL，修正上限 ±0.05 rad：** 三組都跑完 1M 步。最終 test（256 題）：progressive 3.5%、QADV-floor 4.7%、DCP-LCB 12.9%，base 是 24.2%。**沒有一組超過 base**，go/no-go 不通過。
- **原因（`why_no_learning.md`）：** 不是 SO-101 手臂或設定的問題，T1 用的是同一隻手臂、同一組 SAC 設定。最明顯的差別是對持續偏移的容錯：整回合固定的 ±0.05 rad 隨機偏移，讓 bin1 從 22.7% 掉到 1.0%，T1 只從 12.7% 到 10.4%，而且會試出新的成功。所以 bin1 的 RL 很難從探索中學到有用的修正。這是目前最合理的解釋，還沒用重新訓練驗證。

## 1. 任務與設定

| Item | Setting |
|---|---|
| Benchmark | SO-101 Bench (arXiv 2610.36420), simulated SO-101 arm, Isaac Lab |
| Task | Put one object into the bin (`bin` family, single object) |
| Objects | 16 seen rigid objects; env *i* always holds object *i* |
| Scene | Official background_1, lights and cameras; no appearance randomisation |
| Reset | Official bin positions and spawn regions, sampled per env |
| Success | Official: object in the bin, released, held for 5 s ("strict") |
| Episode limit | 30 s (official, with the confirmation extension) |
| Control | 30 Hz; official 15° per-step target clamp; policy chunk of 16 steps |
| Simulator | Isaac Sim 6.2 / Isaac Lab 3.0 port (the benchmark ships 5.1; 5.1 crashes on meow2) |
| Parallel envs | 16 |

評估題目都用官方 layout 產生器，各組種子不同、題目互不重疊：

| Set | Placements | Use |
|---|---|---|
| curve | 64 (16 objects × 4) | every 50k steps during RL training; bound probe |
| dev | 128 (16 × 8) | choosing the base checkpoint |
| probe | 128 (16 × 8) | base rollouts for fitting the feature pool |
| test | 256 (16 × 16) | final numbers only |

**模擬器檢查**（BC 之前做完）：

| Check | Result |
|---|---|
| Object settling | drift < 1 mm; robot base not displaced |
| Open-loop replay of 16 bin demos | 16 / 16 strict successes |
| Camera images vs. demo frames | match (camera, crop, RGB order) |

## 2. BC baseline（SmolVLA）

### 2.1 訓練

| Item | Setting |
|---|---|
| Init | `lerobot/smolvla_base` (same revision as T1) |
| Trained part | action expert only (T1 recipe) |
| Data | all 3,629 episodes, 5 task families |
| Steps / batch | 30k steps, batch 64 (about 1 epoch) |
| Optimiser | lr 1e-4, 1k warm-up, cosine decay to 30k, seed 42 |
| Cameras | wrist → camera1, overhead → camera2 |
| Wall time | 5 h 12 min on one GPU |
| Final training loss | 0.111 |

![BC training loss](figs_baseline/fig1_bc_loss.png)

*圖 1：BC 訓練 loss（淺色是每 100 步的紀錄，深色是 10 點移動平均）。*

### 2.2 選 base

規則在跑之前就定好：30k checkpoint 的 dev 成功率落在 15–40% 就直接用。實際是 25.0%，所以用 30k，比較早的 checkpoint 沒有評估。另外，5k checkpoint 的閉迴路成功率是 0/64；離線診斷顯示接線正確，只是訓練不足。

### 2.3 結果

| Set | Episodes | Strict success | 95% CI (Wilson) | Grasped | Lifted | Above bin |
|---|---|---|---|---|---|---|
| dev | 128 | 25.0% | 18.3–33.2% | 46.9% | 32.8% | 25.8% |
| probe | 128 | 25.0% | – | – | – | – |
| **test** | **256** | **24.2%** | **19.4–29.8%** | **40.6%** | **27.7%** | **24.6%** |

test 上沒有掉落，也沒有推動 bin，終止判定不一致為 0。

![Base on the test set](figs_baseline/fig2_base_test.png)

*圖 2：base 在 test 上的表現。左：各階段的到達率。右：各物件的成功率（每個物件 16 題）。*

- **主要瓶頸是夾取：** 每個回合都會靠近物件，但只有 41% 夾到。夾到之後，多數回合都能完成（24.2 / 40.6 ≈ 60%）。
- **物件之間差異很大：** flower pot 9/16、black tape 8/16，cardboard box 0/16、black pen 和 yellow toy car 都是 1/16。每個物件只有 16 題，個別物件的排名誤差很大。
- **RL 用的特徵：** 用 base 的 rollout 重新擬合 attention-pool，按 episode 切 held-out 預測物件 xy 位置，R² 0.70（mean pool 是 0.57）。

## 3. 在 base 上跑 critic-gated residual RL

設計沿用 `When-gate` 分支（RueiJiaHuang），gate、SAC、buffer、訓練迴圈的檔案都沒有改：

| Item | Setting |
|---|---|
| Base | the frozen SmolVLA above, zero noise |
| Residual | SAC proposes a 5-D joint correction once per 16-step chunk, added to joints 0–4; gripper untouched |
| Reward | R0 sparse: 1 on strict success, else 0 |
| Critics | 10; gate score δ = Q(s, r) − Q(s, 0), mean μ and spread σ over critics |
| Handoff | first 100k steps: residual on with probability step / 100k |
| Arms | **Progressive**: always on after 100k (control). **QADV-floor**: on if target μ > 0. **DCP-LCB**: on if μ − 0.5σ > 0. Both gates: 20% coverage floor on rejected chunks in training only |
| Length | 1M environment steps, evaluation on the curve set every 50k |

### 3.1 第一輪：修正上限 ±0.20 rad（同學的設定）

| Arm | Steps reached | Step 0 | After 100k (min–max) | Last eval | Training successes after 100k |
|---|---|---|---|---|---|
| Progressive | 150k (stopped) | 23.4% | 0% | 0% | 0 / 135 episodes |
| QADV-floor | 1M | 28.1% | 0–3.1% | 1.6% | 5 / 1,351 |
| DCP-LCB | 750k (PhysX crash, stopped) | 23.4% | 0–7.8% | 1.6% | 10 / 925 |

三組在 50k 步內都掉到接近 0%。訓練中的成功幾乎消失，沒有獎勵，critic 就學不出哪些修正有幫助。gate 種類不影響這個結果。

### 3.2 修正幅度測試（不訓練）

用凍結的 base，在每個 16 步段落給 joints 0–4 各加一個在 [−b, b] 裡均勻抽樣的隨機修正。加修正的函式和位置都和訓練時相同。curve set，每個幅度 64 題。

| Bound b (rad) | Strict success | 95% CI | Grasped | Lifted | Objects with ≥ 1 success (of 16) |
|---|---|---|---|---|---|
| 0 (base) | 23.4% | 14.7–35.1% | 40.6% | 26.6% | 13 |
| 0.05 | 18.8% | 11.1–30.0% | 31.3% | 21.9% | 10 |
| 0.10 | 4.7% | 1.6–12.9% | 15.6% | 6.3% | 3 |
| 0.20 | 0% | 0–5.7% | 6.3% | 1.6% | 0 |

![Residual-bound probe](figs_baseline/fig3_bound_probe.png)

*圖 3：base 加上隨機修正後的成功率和夾取率。藍色帶是成功率的 95% CI。*

這個任務需要精細的夾取。±0.10 rad（約 6°）的隨機修正就會破壞大部分夾取，±0.20 rad 則完全破壞。所以第二輪改用 ±0.05 rad。同學的程式本來就有 0.05 這個選項，其他設定都不變。**這一點和同學的 ±0.20 不一致，原因就是上表。**

### 3.3 第二輪：修正上限 ±0.05 rad（三組都已完成）

| Arm | Steps reached | Step 0 | After 100k (min–max) | Mean after 100k | Last eval (1M) | Gate on after 100k (mean, range) |
|---|---|---|---|---|---|---|
| QADV-floor | 1M | 21.9% | 0–12.5% | 4.4% | 4.7% | 84% (66–93%) |
| DCP-LCB | 1M | 29.7% | 10.9–29.7% | 20.1% | 14.1% | 56% (41–92%) |
| Progressive | 1M | 20.3% | 0–12.5% | 5.0% | 1.6% | always on (≥ 96%) |

All three runs: nonfinite = 0, termination mismatch = 0.

Final test (256 placements, the 1M checkpoint; "always on" forces the residual on every chunk):

| Arm | Own gate | Always on | Base |
|---|---|---|---|
| Progressive | 3.5% | 3.5% | 24.2% |
| QADV-floor | 4.7% | 0.8% | 24.2% |
| DCP-LCB | 12.9% | 1.6% | 24.2% |

Go / no-go: failed on "progressive ≥ base + 10 pp" (3.5% vs 24.2%). The other checks passed (gate on-rate 84% and 56%, neither all-on nor all-off, nonfinite 0, mismatch 0). Seeds 2–5 were not run.

Training successes / episodes per 100k steps:

| Arm | 0–100k | 100–200k | 200–300k | 300–400k | 400–500k | 500–600k | 600–700k | 700–800k | 800–900k | 900k–1M |
|---|---|---|---|---|---|---|---|---|---|---|
| Progressive | 26 / 126 | 16 / 138 | 9 / 133 | 7 / 134 | 7 / 130 | 5 / 131 | 11 / 133 | 6 / 132 | 4 / 129 | 4 / 147 |
| QADV-floor | 19 / 125 | 10 / 132 | 9 / 135 | 4 / 131 | 6 / 129 | 3 / 130 | 3 / 129 | 5 / 131 | 2 / 128 | 5 / 148 |
| DCP-LCB | 26 / 126 | 20 / 141 | 22 / 141 | 28 / 140 | 25 / 140 | 16 / 139 | 19 / 138 | 16 / 136 | 15 / 138 | 19 / 154 |

![RL evaluation curves](figs_baseline/fig4_rl_curves.png)

*圖 4：訓練中每 50k 步的評估成功率（curve set，64 題）。虛線是各 run 在 step 0 的平均（25%）。× 表示中途停止（PhysX 當掉或手動暫停）。*

![Gate on-rate](figs_baseline/fig5_gate_on.png)

*圖 5：訓練中 residual 開啟的比例。前 100k 步是逐步交接（機率 = step/100k），之後由各自的 gate 決定。*

- **QADV-floor：** 比 ±0.20 好，但越練越差。100k 之後約 84% 的段落開啟修正，訓練中的成功次數從每 100k 約 19 次降到 2–6 次。
- **DCP-LCB：** 比較保守，100k 後約 56% 的段落開啟修正。
  - 前 300k 步成功率維持在 base 水準（150k–250k 是 29.7%，和它自己 step 0 一樣），訓練中的成功次數也沒有下降（每 100k 約 20–28 次）。
  - 400k 之後慢慢退步：評估降到 11–20%，訓練中的成功次數降到每 100k 約 15–19 次。1M 時是 14.1%。
  - 它退得比 QADV-floor 慢很多，但最後一樣低於 base，整個過程都沒有超過 base。
- **評估誤差：** 同樣 64 題，各 run 在 step 0（還沒有任何修正）的成功率就有 21.9–29.7% 的差異，來自模擬器的非決定性。所以曲線上 ±5 個百分點以內的差異不能當成效果。

## 4. 解讀

1. **Baseline 本身：** BC SmolVLA 在這個任務上是中等難度，test 24.2%，還有提升空間。主要失敗模式是夾取，適合當 RL 的起點。
2. **修正上限要配合任務精度：** 同學在 T1 用的 ±0.20 rad，在這裡大到讓 RL 拿不到任何獎勵。換任務時應該先做 3.2 節這種不訓練的測試，再決定上限。
3. **gate 越保守，退步越慢，但沒有擋住退步：** 在 ±0.05 rad 下，DCP-LCB 前 300k 步守住 base，QADV-floor 50k 內就掉下去。但 DCP-LCB 後段也慢慢退到 14.1%。保守的 gate 只是延後傷害，沒有證明「能提升」。
4. **不是獎勵比 T1 稀疏：** 前 100k 步 bin1 的訓練成功次數（26 次）和 T1 RONLY s1 的 27 次差不多。差別在之後的方向：T1 越練越多，bin1 越練越少。詳見 `why_no_learning.md`。

### 4.1 為什麼加了 critic gate 還是練不起來

一句話：**gate 要靠 critic 判斷「這次修正有沒有幫助」，但 critic 一直判斷錯，而且是偏向「有幫助」的那種錯。** 所以 gate 擋不掉有害的修正，只能讓傷害來得慢一點。

下面的數字來自兩個 ±0.05 run 的訓練 log（`m5_train`、`train`、`phi_window`），每 100k 步取平均。

![Gate diagnosis](figs_baseline/fig6_gate_diagnosis.png)

*圖 6：±0.05 rad、種子 1 的兩組 critic gate。左：critic 認為修正有幫助（δ 的平均 > 0）的訓練段落比例。中：δ 的平均（實線）和 10 個 critic 之間的標準差 σ（虛線）。右：最近 50k 步的訓練回合中夾到物件的比例，虛線是 base 在 test 的 41%。*

**(1) critic 說修正有幫助，實際上成功率在下降。**

| Metric (QADV-floor ±0.05) | 0–100k | 400–500k | 900k–1M |
|---|---|---|---|
| Share of chunks with δ > 0 (critic says the residual helps) | 73% | 79% | 86% |
| Mean δ = Q(s,r) − Q(s,0) | 0.0125 | 0.0030 | 0.0002 |
| Ensemble spread σ | 0.0175 | 0.0083 | 0.0035 |
| Eval success (curve) | 21.9% → 0% | 3.1% | 4.7% |

- critic 從頭到尾都認為約 80% 的段落加修正比不加好，而且越到後面越有把握，但實際成功率一路掉。
- 這是 actor-critic 常見的**高估偏差**：actor 的目標就是找 Q 最高的修正，所以它會專挑 critic 估錯、估太高的地方。δ 量的正好是「actor 挑出來的點」和「0」之間的 Q 差，因此天生偏正。
- QADV-floor 的規則是 μ > 0 就開，會被這個偏差直接騙過，所以 100k 之後一直有 84–88% 的段落開著。
- DCP-LCB 多扣了 0.5σ，比較不容易被騙，開啟率約 56%，所以退步慢很多。但 10 個 critic 用同一份資料訓練、被同一個 actor 利用，它們的錯誤是同方向的。σ 量不到這種一起錯的部分，所以最後還是會放進有害的修正。

**(2) 真實訊號比雜訊小。**

| Metric (DCP-LCB ±0.05) | 0–100k | 400–500k | 900k–1M |
|---|---|---|---|
| Mean δ | 0.0139 | 0.0051 | 0.0040 |
| Ensemble spread σ | 0.0200 | 0.0157 | 0.0143 |
| Training successes / episodes | 26 / 126 | 25 / 140 | 19 / 154 |

- 修正的估計效果（δ）一直比 critic 之間的不確定度（σ）小。從資料面看：
  - 1M 步裡只有約 1,400 個回合，其中成功的大約 200 個。
  - 這些成功分散在 16 個物件上，每個物件只有十幾個。
  - 獎勵是稀疏的：一回合 750 步左右，只有最後放進 bin 才拿到 1。不過 T1 也一樣稀疏，前 100k 步的成功次數也差不多（更正：之前說「比 T1 稀疏很多」不成立）。真正的差別是 bin1 的成功次數越練越少，見 `why_no_learning.md`。
- 在這種資料量下，要從「最後有沒有成功」反推「中間某一段關節多轉 0.03 rad 好不好」，訊號太弱。critic 學到的主要是「這個狀態容不容易成功」（Q 的平均跟著成功率一起下降），學不到「修正本身的效果」。

**(3) actor 的修正比隨機還大，方向還一致。**

- 實際執行的修正大小（5 個關節的 L2 norm）平均約 0.08 rad。上限是 0.05×√5 ≈ 0.112，在 ±0.05 內均勻亂數的期望值約 0.065。所以 actor 幾乎頂著上限在推。
- SAC 的溫度 α 降到約 0，entropy 停在 target（−2.5），策略已經接近固定不變：它會穩定地往某個方向推。
- 3.2 節的不訓練測試裡，±0.05 的**隨機**修正讓成功率從 23.4% 降到 18.8%。之後的 E3 實驗更直接：同樣 ±0.05，但整個回合固定同一個偏移，成功率只剩 1.0%（6 次重複，base 22.7%）。**在 bin1 上，固定偏移的傷害遠大於每個 chunk 重抽的修正。** progressive 的 actor 有 31% 的修正是同一個常數方向（`why_no_learning.md` 2.2 節）。

**(4) 傷害發生在夾取，而夾取正是 base 的瓶頸。**

| Window (training, last 50k steps) | Episodes | Grasped | P(success \| grasped) |
|---|---|---|---|
| QADV-floor, 50k | 55 | 19 | 0.58 |
| QADV-floor, 650k | 49 | 4 | 0.50 |
| QADV-floor, 850k | 48 | 1 | 0.00 |
| DCP-LCB, 50k | 58 | 20 | 0.75 |
| DCP-LCB, 1M | 52 | 14 | 0.50 |

- 每回合都還會靠近物件，但**夾到的回合大幅減少**（圖 6 右）。一旦夾到，後面多半還能完成。
- 也就是說，修正主要在破壞「對準、夾取」這一步。E2 實驗證實了這點：只在夾取前加 ±0.10 的隨機修正，成功率掉到 3.1%；只在夾取後加，還有 17.2%。這不是手臂精度的問題（更正：T1 也是同一隻 SO-101），比較可能是固定的偏移讓 SmolVLA 每次修回來又被推開，夾爪一直對不準（這個機制沒有直接驗證）。
- base 本來的失敗就在這一步（test 只有 41% 夾到），所以 RL 最需要幫忙的地方，也是最容易被修正弄壞的地方。

**(5) 設計本身也會強迫加入修正。**

- 前 100k 步是逐步交接，修正是強制開啟的。這時 actor 還沒學好，所以兩組在 50k 時都掉到 0–4.7%。
- 100k 之後還有 20% 的 coverage floor：被 gate 拒絕的段落裡，仍有一部分要加修正（DCP-LCB 約 11% 的段落是這樣來的）。目的是讓 critic 看得到資料，但在這個任務裡，這些段落本身就有害。

**和同學在 T1 的差別（2026-12-21 更正，見 `why_no_learning.md`）：** 手臂、trainer 和 SAC 設定都相同，前 100k 步的成功次數也差不多。最明顯的差別是對持續偏移的容錯：
- 整回合固定的 ±0.05 rad 隨機偏移，bin1 從 22.7% 掉到 1.0%，T1 從 12.7% 到 10.4%（E3、E4）。
- 在 base 解不出來的題目上，這種偏移讓 T1 從 1.5% 升到 5.5%，讓 bin1 從 4.4% 降到 0.4%。T1 的探索找得到新的成功，bin1 找不到。
- critic 分不出夾取前修正的好壞（AUC 0.53–0.54）。所以 gate 只能做到「少開一點、慢一點壞」，DCP-LCB 就是這樣：前 300k 守住，之後慢慢退。

**證據強度：** (1)、(3)、(4) 有 log 數字支持，(3)、(4) 也有 E2、E3 的控制實驗支持。(5) 裡 coverage 的影響是推論，還沒單獨驗證。

**可以試的方向（都還沒做，都會偏離同學的設定）：**

| Option | Change | Expected effect |
|---|---|---|
| More conservative gate | β from 0.5 to 1–2, or drop the coverage floor | less harm; unlikely to lift success |
| Protect the grasp | residual off near the grasp, or a smaller bound (e.g. ±0.02) | avoids the most fragile phase |
| Pull the actor toward 0 | penalty on residual size | stops the actor from pushing at the bound |
| Denser reward | stage rewards (approach, grasp, lift); the trainer already supports shaped / phi rewards | more signal for the critic; differs from the teammates' R0 |

### 4.2 Progressive 的角色與預期

**progressive 是對照組，也就是不加 gate 的版本。** 除了 gate 之外，三組的設定完全一樣：同一個 SAC、同樣的修正上限、同樣的 R0 稀疏獎勵。

| Phase | Progressive | QADV-floor / DCP-LCB |
|---|---|---|
| 0–100k steps | residual on with probability step/100k (same for all three) | same |
| After 100k, training | always on | on only when the critic gate allows (+20% coverage floor) |
| Evaluation | always on | gate decides |

它回答的是：**不用 gate，residual RL 本身能不能把成功率推高？** 在實驗設計裡有兩個用途：

1. **go/no-go 的第一條規則**：progressive 在 1M 步要比 base 高至少 10 個百分點。gate 的用途是「從一個學得起來的 RL 裡，擋掉有害的修正」。如果 RL 本身完全學不起來，比較 gate 就沒有意義，也不值得再花 4 個種子的時間。
2. **衡量 gate 的效果**：gate 組和 progressive 的差距，就是 gate 帶來的好處或壞處。

**預期：練得起來的機會很低。**

- ±0.20 的 progressive 已經失敗：50k 步就掉到 0%，100k 之後 135 個訓練回合裡 0 次成功，在 150k 停掉。
- ±0.05 的 QADV-floor 幾乎等於 progressive：100k 之後修正開著的比例是 84–88%，結果從 21.9% 降到 4.7%。progressive 是 100% 都開，4.1 節的問題它全都有，而且少了 gate 這層保護。
- 它唯一可能比較好的地方：buffer 裡全是 actor 自己的修正，沒有 gate 關閉時存的 0，所以 critic 對修正的估計可能比較準。但這解決不了「1M 步裡只有約 200 次成功」這個根本問題。

預期 progressive ±0.05 最後落在 0–5%，比 DCP-LCB 的 14.1% 還低。**實際結果：** curve 上 1M 是 1.6%，最終 test 是 3.5%，和預期一致。go/no-go 在第一條就不通過，依照計畫不跑種子 2–5。

同一個 checkpoint，用自己的 gate 和強制全開的成功率分別是：QADV 4.7% 對 0.8%，DCP-LCB 12.9% 對 1.6%。所以 gate 確實減少了傷害，但沒有一組超過 base。

**為什麼還是要跑：** 它是證明「gate 有用」的那一半。如果 progressive 掉到接近 0%，而 DCP-LCB 維持在 14%，就能說「gate 沒辦法讓 RL 提升，但能明顯減少傷害」。少了 progressive，只能拿 gate 組和 base 比，這個結論就站不住。成本是一次 1M run，大約 12 小時、配額約 14 GPU-h。

## 5. 限制

- **只有種子 1：** 目前每組只有一個種子，訓練中的評估也只有 64 題，誤差大。
- **critic 讀的是模擬器真值：** 物件和 bin 的位置等。這是機制上的診斷，不能直接搬到真機。
- **模擬器版本：** 用 Isaac Sim 6.2，不是官方的 5.1。開迴路重播 16/16 成功，但物理細節可能有差異。
- **不是官方排行榜分數：** 只做單物件放進 bin，用 16 種見過的物件，沒有官方的 15 格分數。
- **修正上限和同學不同：** 第二輪用 ±0.05 rad，同學是 ±0.20 rad。

## 6. 還沒完成的部分

| Step | Status | Estimate |
|---|---|---|
| DCP-LCB ±0.05, seed 1 | done (2026-12-20 06:05, 714 min) | – |
| Progressive ±0.05, seed 1 | done (2026-12-20 21:13, 663 min) | – |
| Final test (256) for the three ±0.05 arms | done (2026-12-21 10:31) | – |
| Go / no-go (progressive ≥ base + 10 pp, gate on-rate ≥ 40%, ...) | failed on the first rule (3.5% vs 24.2%) | – |
| Seeds 2–5 | not run (no go) | – |
| Why-no-learning diagnosis (E1–E4) | done, `why_no_learning.md` | – |

## 7. 檔案與重現

| Path (under `residual/`) | Content |
|---|---|
| `results/bench_bin1/baseline_report.md` | this report |
| `results/bench_bin1/plot_baseline.py` | figures and numbers of this report |
| `results/bench_bin1/probe_bound.py` | residual-bound probe (section 3.2) |
| `results/bench_bin1/README.md` | how every step is run |
| `runs/bench_bin1/bc/checkpoints/030000/` | the frozen base (`base.json` has its sha256) |
| `runs/bench_bin1/base/{dev_030000,test,probe}/` | base evaluations |
| `runs/bench_bin1/train/`, `runs/bench_bin1/train_a005/` | RL runs with ±0.20 and ±0.05 rad |
| `runs/bench_bin1/probe_bound/` | probe results |

```bash
cd residual
CUDA_VISIBLE_DEVICES= scripts/env_sim.sh python results/bench_bin1/plot_baseline.py   # redraws figs_baseline/ and prints the numbers
```

## 8. 重點整理

- **Baseline：**
  - BC SmolVLA 在 test 的成功率是 **24.2%**（95% CI 19.4–29.8%，n = 256）。
  - 失敗主要卡在夾取：每回合都會靠近物件，但只有 41% 夾到。夾到之後約六成能完成。
  - 各物件的成功率從 0/16 到 9/16，差異很大。
- **RL，修正上限 ±0.20 rad（同學的設定）：**
  - 三組 gate 都在 50k 步內掉到接近 0%，之後沒有回升。
  - 訓練中幾乎沒有成功，critic 學不到東西。
- **修正幅度測試（不訓練）：**
  - 只在 base 上加隨機修正，±0.20 rad 就讓成功率變 0%，±0.10 rad 剩 4.7%，±0.05 rad 是 18.8%（base 23.4%）。
  - 這解釋了第一輪為什麼失敗，也是第二輪改用 ±0.05 rad 的依據。這和同學的設定不同。
- **RL，修正上限 ±0.05 rad：**
  - QADV-floor 跑完 1M 步，從 21.9% 降到 4.7%，越練越差。
  - DCP-LCB 比較保守（100k 後約 56% 的段落開啟修正）。前 300k 步守在 base 水準（21.9–29.7%），之後慢慢退步，1M 時是 14.1%。
  - **沒有一組超過 base。**
- **為什麼 gate 還是練不起來（4.1 節）：**
  - critic 一直認為約 80% 的段落加修正會更好，但實際成功率在下降。actor 會專挑 critic 估太高的修正，所以 δ 天生偏正，gate 被騙。
  - critic 分不出夾取前修正的好壞（AUC 0.53–0.54）。
  - actor 的修正偏向固定方向。E3：±0.05 的固定偏移讓成功率從 22.7% 掉到 1.0%，隨機修正則幾乎無害。
  - 傷害集中在夾取前（E2）。
  - 更正：不是 SO-101 精度的問題，也不是獎勵比 T1 稀疏。T1 承受得了持續的偏移，還會試出新的成功，bin1 不行（E3、E4）。
- **Progressive（4.2 節）：**
  - 它是不加 gate 的對照組（100k 後修正一直開），用來判斷「RL 本身能不能提升」和「gate 帶來多少差別」。
  - 結果：最終 test 3.5%，和預期一致。和它比，gate 確實減少了傷害，但沒有提升。
- **結論：**
  - 換到需要精細夾取的任務時，修正上限要先用不訓練的測試決定。
  - 保守的 gate 能延後對 base 的傷害，但擋不住。在稀疏獎勵下，沒看到它能提升成功率。
- **go/no-go：** 不通過（progressive 3.5% 對 base 24.2%），沒有跑種子 2–5。下一步要改什麼，見 `why_no_learning.md` 第 5 節，需要先和同學討論。
