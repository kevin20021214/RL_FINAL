# 為什麼 SO-101 bin 上的 critic-gated residual RL 練不起來（2026-12-21）

## 結論

**不是 SO-101 手臂的問題，也不是設定接錯。最明顯的差別是：bin1 的 base 完全承受不了持續的關節偏移，T1 可以。**

- T1 和 bin1 用的是同一隻 SO-101、同一份 trainer、同一組 SAC 超參數。
- **同樣是整回合固定、方向隨機的 ±0.05 rad 偏移（E3、E4）：** bin1 從 22.7% 掉到 1.0%，T1 從 12.7% 到 10.4%，差異在誤差範圍內。
- **這種偏移在 T1 會試出新的成功，在 bin1 不會。** 在 base 解不出來的題目上，T1 的成功率從 1.5% 升到 5.5%，bin1 從 4.4% 降到 0.4%。所以 bin1 的 RL 在探索時很難看到「修正有用」的例子。
- bin1 progressive 學到的修正有 31% 是同一個常數方向，16 種物件的平均方向 cos 為 0.82，正好是 bin1 最怕的類型。
- critic 分不出夾取前修正的好壞（AUC 0.53–0.54），所以 gate 只能靠少開修正來減少傷害，沒辦法挑對修正。

前三點是直接量到的。「因為這樣所以 RL 練不起來」是目前最合理的解釋，但沒有用重新訓練的實驗證明。bin1 和 T1 的物件、base、控制頻率都不同，也還分不出是哪一項造成容錯的差別。

**要更正之前的三個說法：**

1. 之前說「SO-101 便宜、精度不夠」是原因之一，這不成立，因為 T1 也是 SO-101。
2. 之前說「bin1 的獎勵比 T1 稀疏很多」也不成立。前 100k 步 bin1 的成功次數和 T1 差不多，差別在之後的走向：T1 往上，bin1 往下。
3. 這份文件的前一版說「T1 練得起來，是因為弱 base 有共通偏差，固定方向的修正剛好補得到」。E4 顯示這只能解釋一小部分：把 T1 s1 學到的平均修正固定加上去，只從 12.7% 升到 18.6%，而 s1 練完是 42.5%。

## 1. 設定比對（程式逐項核對）

`diag_offline.py` 比對了 study6 RONLY s1 和 bin1 progressive 的 config。SAC 和網路的 22 個超參數完全相同，包括 lr、γ、entropy target、10 個 critic、batch、UTD 和 actor 更新頻率。修正的接線也驗證過：評估紀錄裡「實際執行的目標 − SmolVLA 原本的目標」，每一筆都等於 alpha × r 或 0。

| Item | T1 (study6 RONLY, teammates' When-gate) | SO-101 bin1 |
|---|---|---|
| Robot, trainer, SAC / network hyper-params (22 keys) | identical | identical |
| Base policy | SmolVLA, 10-demo SFT (weak) | SmolVLA, BC on 3,629 demos |
| Base success (eval set) | 13.3–14.2% (120 dev placements) | 22.7–24.2% (64 curve / 256 test) |
| Control rate, chunk | 60 Hz, 16 steps = 0.27 s | 30 Hz, 16 steps = 0.53 s |
| Decisions per episode | 32–36 | 49–53 |
| Objects | 1 cup | 16 objects |
| Residual bound | ±0.20 rad | ±0.20, then ±0.05 rad |
| Training budget | 600k | 1M |

## 2. 各假設的判定

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1 bin1 tolerates random residuals much less than T1 | E1: success / base at b = 0.05, 0.10, 0.20 is 0.94, 0.50, 0.19 for T1 and 0.80, 0.20, 0.00 for bin1 | Partly for per-chunk noise (both degrade, bin1 faster); **supported for sustained offsets** (E3/E4: bin1 22.7 → 1.0%, T1 12.7 → 10.4%) |
| H2 no helpful small correction exists in bin1 | E3: 384 episodes with a constant ±0.05 offset: 4 successes (base 87 / 384); a constant offset beat base on 1 of 64 placements | Supported for random constant offsets only; state-dependent or optimised corrections were not tested |
| H3 the damage happens at a specific stage | E2: ±0.10 only before the grasp gives 3.1%, only after the grasp gives 17.2% (base 23.4%) | Supported: pre-grasp |
| H4 bin1's learning signal is much sparser than T1's | First 100k: T1 27 and 8 successes, bin1 ±0.05 progressive 26; critic pre-grasp δ → grasp AUC 0.53 (QADV), 0.54 (LCB) | "Sparser" refuted; the critic cannot rank pre-grasp corrections |
| H5 the actor learns a state-independent offset | Constant share of the residual 0.31 (bin1 progressive ±0.05) vs 0.14 / 0.08 (T1); per-object direction cos 0.82; E3 shows a constant offset is exactly what kills bin1 | Partly: about a third of the progressive residual is constant, and E3 shows bin1 cannot take such offsets; QADV (0.11) and LCB (0.08) are not more constant than T1 |

### 2.1 學習訊號（H4）

![learning signal](figs_diag/d1_learning_signal.png)

| Run (training, per 100k) | 0–100k successes / episodes | Grasp rate 0–100k | Last 100k successes | Grasp rate last 100k |
|---|---|---|---|---|
| T1 RONLY s1 (±0.20) | 27 / 165 | 0.32 | 48 / 180 | 0.48 |
| T1 RONLY s2 (±0.20) | 8 / 161 | 0.17 | 16 / 164 | 0.38 |
| bin1 progressive ±0.05 | 26 / 110 | 0.40 | 4 / 99 | 0.09 |
| bin1 QADV ±0.05 | 19 / 109 | 0.37 | 5 / 100 | 0.09 |
| bin1 LCB ±0.05 | 26 / 110 | 0.37 | 19 / 106 | 0.26 |

bin1 一開始的訊號和 T1 差不多，甚至更多，所以問題不是「一開始拿不到獎勵」。問題在於 actor 改變之後，成功次數一路往下掉，越練能學的訊號越少。

critic 排序能力，用最終 test（256 題）裡每個 decision 的 δ 計算：

| Critic ranking (final test, own gate) | QADV ±0.05 | LCB ±0.05 |
|---|---|---|
| AUC: decision δ → episode success | 0.65 | 0.59 |
| AUC: pre-grasp δ → grasp | 0.53 | 0.54 |
| Share of decisions with δ > 0 | 0.87 | 0.77 |
| Successful episodes / 256 | 12 | 33 |

bin1 有 93–98% 的 decision 發生在夾取前，而 critic 在這一段的判斷接近亂猜。T1 沒有同樣口徑的 AUC 可以比較。

### 2.2 actor 學到什麼（H5）

| Actor at the final checkpoint | T1 s1 | T1 s2 | bin1 progressive ±0.05 | bin1 QADV ±0.05 | bin1 LCB ±0.05 |
|---|---|---|---|---|---|
| RMS residual norm (rad) | 0.30 | 0.28 | 0.077 | 0.070 | 0.046 |
| Norm of the mean residual (rad) | 0.115 | 0.080 | 0.042 | 0.024 | 0.013 |
| Constant share | 0.14 | 0.08 | 0.31 | 0.11 | 0.08 |
| Per-object mean direction cos | – | – | 0.82 | 0.59 | 0.60 |
| Strict success at the end (0k → 600k) | 14.2 → 42.5% (dev) | 12.5 → 14.2% (dev, peak 21.7%) | 3.5% (test) | 4.7% (test) | 12.9% (test) |

T1 s1 的修正裡只有 14% 是固定成分，其餘會隨狀態改變。E4 直接測了這個固定成分：單獨使用時只有小幅幫助（+5.9 個百分點），所以 s1 的進步大部分要靠隨狀態改變的修正。bin1 progressive 的固定成分是 0.042 rad，比 E3 的隨機偏移（平均約 0.064 rad）小一些，方向也不同，所以 E3 不能直接換算成它的傷害。

## 3. 只評估、不訓練的實驗（E1–E4）

設定都是：沒有 critic，也不訓練，用 `dsrl_x.apply_res` 在每個 16 步的 chunk 對關節 0–4 加修正，seed 7。
- bin1 用 curve 的 64 題。
- T1 用 study6 的 120 題 dev，base 是 study6 RONLY 用的同一個 10 集 SFT（sha 有核對）。
- T1 的冒煙測試在前 16 題上的成功／失敗數和 study6 在 0k 的評估一致（8/16），表示重現沒有問題。

![probes](figs_diag/d2_probes.png)

| E1: random residual every chunk, all stages | b = 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| T1, strict success (120) | 13.3% | 12.5% | 6.7% | 2.5% |
| bin1, strict success (64) | 23.4% | 18.8% | 4.7% | 0.0% |
| T1, success / base | 1.00 | 0.94 | 0.50 | 0.19 |
| bin1, success / base | 1.00 | 0.80 | 0.20 | 0.00 |

| E2: bin1, random residual only in one stage | ±0.05 | ±0.10 |
|---|---|---|
| Pre-grasp only | 25.0% | 3.1% |
| Post-grasp only | 21.9% | 17.2% |
| Base (b = 0) | 23.4% | 23.4% |

| E3: bin1, 6 repeats × 64 placements | Successes / 384 | Mean | Range over repeats |
|---|---|---|---|
| Base (b = 0) | 87 | 22.7% | 20.3–26.6% |
| Random ±0.05, redrawn every chunk (E1) | – | 18.8% | single run |
| Constant ±0.05, drawn once per episode | 4 | 1.0% | 0–3.1% |

| E3 per placement (64) | Count |
|---|---|
| Placements the base never solves in 6 repeats | 38 |
| Placements the base always solves | 7 |
| Placements with at least one success, base / constant | 26 / 4 |
| Placements where a constant offset did better than base | 1 |

| E4: T1, one fixed offset for the whole episode, 120 placements | Repeats | Mean | Range over repeats | Difference from base (95% CI) |
|---|---|---|---|---|
| Base (b = 0) | 4 | 12.7% | 10.0–15.0% | – |
| Random direction, ±0.05, drawn once per episode | 4 | 10.4% | 7.5–11.7% | −2.3 pp (−6.9 to +2.3) |
| T1 s1 actor's learned mean residual (norm 0.114 rad) | 3 | 18.6% | 17.5–19.2% | +5.9 pp (+1.1 to +10.8) |

| Random constant ±0.05 offset, by placement type | T1 base | T1 offset | bin1 base | bin1 offset |
|---|---|---|---|---|
| All placements | 12.7% | 10.4% | 22.7% | 1.0% |
| Unsolved in 3 base repeats (base = the held-out repeats) | 1.5% | 5.5% | 4.4% | 0.4% |
| Solved by base in at least half of its repeats | 81% | 35% | 81% | 3% |

信賴區間是對題目做 bootstrap。E4 有記錄每個 chunk 實際加上的偏移，確認整回合固定，而且 120 題各抽一個不同的方向。最後一列的 base 數字因為是照 base 成績挑題目，會偏高。

重點如下。

1. **兩個任務都怕大的隨機修正**，bin1 掉得比較快。
2. **在 bin1 上，傷害幾乎都發生在夾取前。** 夾取後加 ±0.10 只掉 6 個百分點，夾取前加 ±0.10 會掉到 3%。
3. **對 bin1 來說，同樣大小的修正，固定的比每個 chunk 重抽的傷害大很多。** 同樣是 ±0.05，可能的機制（沒有直接驗證）是：
   - 每個 chunk 重抽一次，SmolVLA 下一個 chunk 會看到偏掉的狀態再修回來，所以影響很小。
   - 整個回合固定往同一邊偏，SmolVLA 每次修回來又被推回去，夾爪一直對不準，成功率只剩 1%。
4. **T1 承受得了固定偏移，bin1 不行（E4）。** T1 原本會成功的題目也有一半以上被弄壞，但同時有新的題目被救回來，兩者大致抵銷。bin1 只有被弄壞的部分：38 題 base 六次都失敗，加上固定偏移後只有 1 題成功過一次。
5. **T1 的弱 base 確實有一點共通偏差，但不是主因。** s1 學到的平均方向對所有題目都固定加上去，成功率多 5.9 個百分點；s1 練完比 base 多約 28 個百分點。

## 4. 為什麼 T1 練得起來、bin1 練不起來

1. 訓練初期 actor 還沒學好，它的修正等於是有方向性的亂推。
2. 在 T1，這種偏移會弄壞一些題目，也會試出一些新的成功（E4）。critic 因此看得到「修正有用」的例子，actor 有機會學出隨狀態改變的修正。
3. 在 bin1，這種偏移幾乎只會弄壞夾取（E2、E3），救不回新的題目。訓練中的成功次數越來越少（2.1 節），critic 學不到哪種修正有用。
4. LCB 會把修正關掉一半以上，所以傷害比較慢。但 critic 分不出夾取前修正的好壞，gate 只能少做，不能做對。

這是把 E1–E4 和訓練 log 串起來的解釋，不是已證明的因果。要注意：
- E4 用的是 ±0.05，T1 訓練用的是 ±0.20。T1 在 50k 時也掉到 0%，之後才回升，這段回升的原因沒有單獨測過。
- T1 自己的結果也不穩定：s1 到 42.5%，s2 只有 14.2%。

## 5. 如果要繼續（只是建議，都還沒做）

| Option | What it changes | Cost | Expected effect |
|---|---|---|---|
| DSRL noise-space steering instead of a joint residual | actor outputs the VLA's initial noise, so actions stay on the VLA's manifold | one 1M run ≈ 11 GPU-h | avoids the joint offsets that E3 shows bin1 cannot take |
| Residual only after the grasp | mask pre-grasp | same as one run | safe (E2), but the base mostly fails before the grasp, so little to gain |
| Grasp / stage reward (R1) | reward | one run | gives the critic a pre-grasp signal; departs from the teammates' R0 |
| Penalise the mean residual or condition the actor on object pose | actor loss / input | one run | targets H5 directly; changes the shared trainer |

每一項都會改到同學的共同設定或 trainer，需要先討論再決定。

## 6. 檔案

| File | Content |
|---|---|
| `results/bench_bin1/diag_offline.py`, `diag_offline.json`, `figs_diag/d1_learning_signal.png` | config diff, learning signal, actor behaviour, critic AUC |
| `results/bench_bin1/probe_common.py`, `probe_bound.py`, `probe_bound_t1.py` | E1–E4 probes (stage mask, constant and fixed-vector modes, T1 port) |
| `results/bench_bin1/plot_probes.py`, `probes.json`, `figs_diag/d2_probes.png` | E1–E4 summary and figure |
| `runs/bench_bin1/{probe_t1,probe_bound,probe_pre_grasp,probe_post_grasp,probe_const,probe_t1_const,probe_t1_vec}/` | raw probe outputs (status.json, per-episode eval) |
| `runs/bench_bin1/diag_queue.sh`, `e4_vec.sh`, `logs/diag_queue.log` | the job queue and its log |
