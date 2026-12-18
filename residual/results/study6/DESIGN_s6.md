# 研究六（Study 6，方案 B）預註冊實驗與統計規格書（`DESIGN_s6`）

主軸規則定稿的規則 2 成立；使用者 11/23 決定維持 RL 主軸。

- **狀態**：**Phase 1 預註冊定稿（納入強制第二審查者 `claude-opus-5-5 --effort high` 三大修訂，紀錄存於 `scratch/fable_discussions/28_s6_prereg_design_review_opus55_high.md`）**；待 Module 6B 跑完後，將把凍結之 `results/study6/probe_det/markov_targets_s6.json` SHA-256 補釘入本檔並於開箱 `f5b_test3_n240.json` 前鎖定 commit。
- **使用者授權依據**：`reviews/S6_request_20261208.md`（`2026-12-08`，方案 B：模組 6A + 6B + 6C + 6D，約 15–17 GPU 小時，全新單次盲測集 `f5b_test3_n240.json`）。
- **資料隔離與單次開箱鐵律**：
  - 永不使用研究四 `results/study4/conds/f5b_test_n240.json` 與研究五 `results/study5/conds/f5b_test2_n240.json` 進行任何訓練或評估。
  - Step 0 凍結之 `results/study6/conds/f5b_test3_n240.json`（`seed = 47001`，240 題：內圈 `72` / 外圈 `168`，權限 `0o444`）在 `blind_test/` 全套腳本、存檔清單與 `markov_targets_s6.json` 鎖定 commit 並取得開箱閘門前**嚴格零開啟、零讀取**。
  - 嚴格獨佔 GPU（僅 `/usr/share/rustdesk/rustdesk` 豁免），帳本為 `results/study6/gpu_ledger_s6.jsonl`。

---

## 1. 研究六目標與四模組架構（方案 B）

研究六針對研究五結案報告與外部獨立審查留存之四項核心不確定性（`H1–H4` 與模擬器物理非決定性）設計四模組一次補足：

| 模組 | 內容與範圍 | 評估條件集 | 預期 GPU 耗時 |
| :---: | :--- | :--- | :---: |
| **Step 0** | 建置並凍結全新單次盲測集 `f5b_test3_n240.json`（`seed = 47001`，6 集零重疊 + 靜置檢查，`0o444`） | 候選 480 → 凍結 240 | `~0.02 h` |
| **6B** | 模擬器物理重評雜訊量化（`D_s1..5 × k=2` 5×2 ANOVA ICC、`C_s1..5 × k=1`、`A_s1/B600_s1 × k=3`）＋ `enable_enhanced_determinism=True` 煙霧（`A_s1, D_s4 × k=2`）＋ 估計並凍結 `markov_targets_s6.json` | 既有 `f5b_probe_n240.json`（**永不觸碰 `test3`**） | `~2.5–3.0 h` |
| **6A** | 從零訓練 5 種子單階段聯合模型 **`A900_s1..s5`**（`DSRLM6`, `RES_a020`, `total = 900,000`，同組態 0 差異，保留 `500k–600k` 與 `800k–900k` 兩視窗存檔） | 訓練期僅評 `f5b_dev_n120.json` | `~7.0–8.0 h` |
| **6C + 6D** | 單次開箱 `f5b_test3_n240.json`（待 Phase 2 建置 `blind_test/` 並審查鎖定後執行）：<br>• 6A/H1 盲測：`sft0`、`A900`（`mid 500k–600k` + `end 800k–900k`）、`A`（`500k–600k`）、`B600`（`mid 200k–300k` + `end 500k–600k`）、`B`（`200k–300k`）；<br>• 6C/H2 盲測：`D_s1..5@300k` 與 `C_s1..5@300k` 各 4 閘門模式（`always_on`, `lcb05`, `markov_matched`, `fixed_scale_matched`）；<br>• 6D/H3 免訓練 2×2 因子：`Dlcb05_s1..5@300k` 補評 `always_on` + `lcb05` 與 `C` 組成完整 2×2。 | 單次留出 `f5b_test3_n240.json`（`enable_enhanced_determinism=False`） | `~5.5–6.0 h` |

---

## 2. 確認性統計家族：固定序列門控（Fixed-Sequence Gatekeeping，FWER = 0.05）

全研究六以**種子層級比例（`n = 5`）**為唯一確認性推論單位；**絕不採用配對置換回退**（因 `n = 5` 雙尾精確符號／置換檢定最小可能 `p = 2/32 = 0.0625 > 0.05` 永不可拒絕）。家族型一錯誤率嚴格控制於 **FWER = 0.05**，拆分為兩條各配 **`α = 0.025`** 之獨立門控鏈（Bonferroni 分配 `0.025 + 0.025 = 0.05`，於任意相依結構下嚴格控 FWER）：

### 2.1 Chain 1（`α = 0.025`）：H2 部署期閘門機制因果拆解
- **樣本與叢集結構**：全 240 題（`f5b_test3_n240.json`），於 `stoch` 模式、相同的 `cp2_core.grid_generators` 動作雜訊流下，針對共享同一 `S1_si@300k` 底座之兩組模型 **`D_si@300k`** 與 **`C_si@300k`**（`i = 1..5`）各自計算同存檔差值後取底座平均，以維持精確 `n = 5` 獨立叢集並收斂評估雜訊：
  $$d_s(\text{cand}, \text{ref}) = \frac{1}{2}\Big[\big(r(D_s:\text{cand}) - r(D_s:\text{ref})\big) + \big(r(C_s:\text{cand}) - r(C_s:\text{ref})\big)\Big], \quad s = 1,\dots,5$$
- **主檢定**：雙尾種子層級配對 `t(df = 4)`（`scipy.stats.ttest_rel`，附 `t(4)` 95% CI）。
- **固定序列門控順序（未過前一關即停止確認性檢定，後續連結改標為非確認性估計）**：
  1. **Link 1a（`S6-H2-1`）**：`lcb05 − always_on`（驗證部署期 `lcb_0.5` 閘門相較常開是否具淨效益），門檻 `p <= 0.025`；
  2. **Link 1b（`S6-H2-2`，僅當 Link 1a 在 `α = 0.025` 拒絕時檢定）**：`lcb05 − markov_matched`（檢驗 LCB 資訊增益是否超越「放行率與時間自相關雙重匹配之無資訊馬可夫閘門」），門檻 `p <= 0.025`；
  3. **Link 1c（`S6-H2-3`，僅當 Link 1b 在 `α = 0.025` 拒絕時檢定）**：`lcb05 − fixed_scale_matched`（檢驗動態切換是否超越「等效縮放係數 `α_s = p_on_s × 0.20` 之常開縮放殘差」），門檻 `p <= 0.025`。

### 2.2 Chain 2（`α = 0.025`）：H1 單階段 600k → 900k 訓練擴展效益
- **對比（`S6-H1-1`）**：`A900_end (p800k / p850k / p900k 三點合併，720 回合／種子)` vs `A900_mid (p500k / p550k / p600k 三點合併，720 回合／種子)`，全 240 題。
- **主檢定**：雙尾同軌同期配對 `t(df = 4)`（`n = 5` 種子，`0` 跨期批次混淆），門檻 `p <= 0.025`。

---

## 3. 預註冊非確認性估計（`E1..E5`，附 95% CI，不消耗確認性 α）

| 編號 | 估計內容 | 統計形式與方法學註記 |
| :---: | :--- | :--- |
| **`E1`** | `A900_end (總環境步 900k)` vs `B600_end (300k+600k = 總環境步 900k)` | 雙尾獨立 **Welch `t`**（全／內／外 95% CI）；明記屬研究六 vs 研究五**跨期比較**。 |
| **`E2`** | `D: lcb05 − always_on` 內圈 72 題複現估計 ＋ 外圈 168 題 ＋ `markov_matched / fixed_scale_matched vs always_on` | 配對 `t(4)` 與 95% CI（同時檢驗研究五 `C6` 內圈 `+9.44 pp` 探索線索是否在新盲測集重現，以及兩種無資訊阻尼對照本身相對於 `always_on` 之效應）。 |
| **`E3`** | `C` 與 `Dlcb05` 完整 **2×2 訓練濾波 × 部署濾波** 因子拆解（`{C, Dlcb05}` × `{always_on, lcb05}`） | 四格原始 `k/N`（全／內／外）、兩主效應與配對交互作用 `[(C:lcb05 − C:on) − (Dlcb05:lcb05 − Dlcb05:on)]`（`t(4)` 95% CI）。 |
| **`E4`** | 同配置重訓與跨期批次診斷：<br>(a) `B600_mid (p200k–p300k)` vs `B (p200k–p300k)`；<br>(b) `A900_mid (p500k–p600k)` vs `A (p500k–p600k)` | (a) 同 `S1` 底座配對 `t(4)` ＋ 獨立 Welch `t`；<br>(b) **嚴格限定獨立 Welch `t`（不可配對**，因 `A900` 與 `A` 為跨期獨立從零訓練）；已靜態核實 `dsrl.py` / `sac.py` / `dsrl_x.py` / `dsrl_m6.py` 均無任何 `total` 相依排程。 |
| **`E5`** | **無自由參數 H4 崩跌定義**：於 `test3` 確認視窗全 240 題合併成功率 **`< sft0_all`**（同一 `test3` 之殘差關閉 `sft0` 基準） | 已於封存研究五 `test2` 驗證：全部 30/30 常規 RL 種子中僅 `A_s5 = 21.39% < sft0 22.83%` 觸發。本項純作描述性尾部風險計數，**絕不據此剔除任何確認性主分析種子**。 |

---

## 4. 二態平穩馬可夫匹配閘門與固定縮放對照數學規格

為同時匹配真實 `lcb_0.5` 閘門之放行占空比與時間連貫性（避免獨立 Bernoulli 造成高頻抖動而人為低估無資訊對照），於 Module 6B（`f5b_probe_n240.json`，永不觸碰 `test3`）為全 10 顆存檔（`D_s1..5@300k`, `C_s1..5@300k`）各自估計並凍結於 **`results/study6/probe_det/markov_targets_s6.json`**：

1. **經驗估計（僅限進行中決策步 `16 * m < episode_length`）**：
   - 總放行率：$p_{\text{on}} = \frac{\text{on\_k}}{\text{dec\_n}}$（`D_s1..5` 合併兩次獨立重複 `r1, r2`；`C_s1..5` 取 `c_once`）。
   - 相鄰轉移機率：僅在同一回合內同時滿足 $16m < L$ 且 $16(m+1) < L$ 之相鄰決策對 $(u_m, u_{m+1})$ 上統計 $P_{11,\text{raw}} = \hat{P}(u_{m+1}=1 \mid u_m=1)$ 與 $P_{01,\text{raw}} = \hat{P}(u_{m+1}=1 \mid u_m=0)$（絕不跨回合邊界計數）。
   - 合法化一階相關係數：若 $|P_{11,\text{raw}} - P_{01,\text{raw}}| < 0.05$ 或出現邊界退化（$p_{\text{on}} \in \{0, 1\}$ 或分母為 0），則令 $\rho = 0.0$；否則
     $$\rho = \operatorname{clip}\big(P_{11,\text{raw}} - P_{01,\text{raw}},\; 0.0,\; 0.95\big)$$
2. **精確平穩二態馬可夫鏈鎖定參數**：
   $$p_{\text{init}} = p_{\text{on}}, \qquad P_{11}^* = p_{\text{on}} + \rho(1 - p_{\text{on}}), \qquad P_{01}^* = p_{\text{on}}(1 - \rho)$$
   - **精確不變式**（程式強制斷言誤差 `< 1e-12`）：對任意決策步 $m \ge 0$，邊際放行率恆等於 $p_{\text{on}}$（$p_{\text{on}} P_{11}^* + (1 - p_{\text{on}}) P_{01}^* = p_{\text{on}}$），且一階自相關恆等於 $\rho$（$P_{11}^* - P_{01}^* = \rho$）；當 $\rho = 0$ 時退化為精確獨立 $\text{Bernoulli}(p_{\text{on}})$。
3. **獨立確定性亂數流**：
   - 每回合以 `np.random.default_rng([int(seed), int(cond_id), 6040])` 預先產生完整決策序列（`max_decisions = 40`），**完全獨立於策略動作雜訊流 `self.gens`**。
4. **固定縮放對照（`fixed_scale_matched`）**：
   - 每顆存檔鎖定殘差縮放係數 $\alpha_s = p_{\text{on},s} \times 0.20$（`on = True` 常開），與原始 `ALPHA_RES = 0.20` 僅差放行率等效縮放因子。
5. **`test3` 實際放行率漂移診斷門檻**：
   - 預註冊檢核 $|p_{\text{on}}^{\text{realized}}(\text{test3}) - p_{\text{on}}^{\text{target}}(\text{probe})| \le 0.08$；若任一存檔超標則於報告中明文標記分佈漂移警示，**絕不回頭重估目標或修改主檢定**。

---

## 5. Module 6B（`probe_det`，跑於 `f5b_probe_n240.json`，`N_ENV = 16`）

全程安裝零白名單 `s6_guard.install()`，永不開啟任何 `test/test2/test3`，嚴格維持與研究五相同之 `N_ENV = 16` 與 16-slot 批次版型：

1. **6B-1（`enable_enhanced_determinism = False`，21 shards）**：
   - **`d_rep`（10 shards）**：`D_s1..5@300k` × `k = 2` 獨立新 Isaac 行程重複，每重複跑 `stoch:always_on` ＋ `stoch:lcb05` → 於單一資料集執行精確 5×2 單因子隨機效應 ANOVA 分解（`MS_between`, `MS_within`, `σ²_seed`, `σ²_eval`, `ICC = σ²_seed / (σ²_seed + σ²_eval)`）、量化 `D` 內圈 72 題重評 SD、並產出 `D_s1..5` 之馬可夫目標。
   - **`c_once`（5 shards）**：`C_s1..5@300k` × `k = 1` 跑 `stoch:lcb05` → 補齊 `C_s1..5` 之馬可夫目標。
   - **`part1_rep`（6 shards）**：`A_s1@600k` 與 `B600_s1@600k` 各 × `k = 3` 獨立新行程決定性評估 → 估計 Part I 逐回合成敗翻轉率與重評相關係數 `ρ`（跨存檔雜訊統一以 `1 - ρ` 尺度彙整，不直接混平均百分點）。
2. **6B-2（`enable_enhanced_determinism = True` 煙霧與 CRN 配對測試，4 shards）**：
   - `A_s1@600k` × `k = 2`（`det`）＋ `D_s4@300k` × `k = 2`（`stoch:always_on` ＋ `stoch:lcb05`）。
   - 比較 `True vs False` 之回合成敗翻轉率、耗時倍率、均值漂移（明確定位為煙霧級，僅具偵測 `≥ 5 pp` 均值漂移之解析度）及 `D_s4` 配對差 `lcb05 − always_on` 在 `True` 下是否因共同亂數（CRN）降低變異。
   - **事前鎖定條款**：**無論 6B-2 結果為何，正式 `f5b_test3_n240.json` 盲測一律維持 `enable_enhanced_determinism = False`**，以確保與研究四／研究五物理條件完全一致、避免跨版本物理混淆。

---

## 6. 事前檢定力（Study 6 Test 7）與重尾 `1/5` 崩跌混合校準（`R = 5,000`）

於執行任何研究六 GPU 工作前，已針對本設計（`n = 5`, `α = 0.025` 雙尾）完成精確解析與 `R = 5,000` 蒙地卡羅事前校準：

| 檢定項目 | 假設參數 / 情境 | 關鍵事前數值 | 判讀定位 |
| :--- | :--- | :--- | :--- |
| **Chain 1 事前檢定力**（`S6-H2-1..3`） | `D+C` 底座平均，假設同底座跨組相關 `ρ = 0.3`，`n = 5`, `α = 0.025`（雙尾配對 `t(4)`） | 有效 `SD = 4.41 pp`；`pwr(10 pp) = 87.3%`、`pwr(5 pp) = 32.5%` | 對 `≥ 10 pp` 中大效應具高檢定力；對 `5 pp` 小效應仍屬估計主導 |
| **Chain 2 事前檢定力**（`S6-H1-1`） | `A900_end − A900_mid`，假設配對 `SD = 5.0 pp`，`n = 5`, `α = 0.025`（雙尾配對 `t(4)`） | `MDE80 = 10.25 pp`；`pwr(10 pp) = 78.0%` | 零跨期混淆下可穩定偵測約 `10 pp` 之 600k→900k 擴展增益 |
| **重尾 `1/5` 崩跌混合虛無校準**（`R = 5,000`） | 20% 崩跌機率（`-30 pp`）混合常態分佈，虛無假說 `Δ = 0`，名目 `α = 0.025` | 獨立 Welch 5v5 實測型一錯誤 **`0.0080`**；配對 `t(4)` 實測型一錯誤 **`0.0108`** | 兩種主檢定在重尾崩跌混合分佈下均**嚴格保守（`< 0.025`）**，絕不膨脹偽陽性 |

---

## 7. 事前解讀紀律與階段二銜接

1. **不顯著絕不解讀為零差異或等效**；全報告以效應量（原始比例差與對應 t 型 95% CI）為主、固定序列門控檢定結果為輔，並附逐種子原始 `k/N` 計數。
2. **階段一與階段二隔離**：本階段僅建置並執行 Step 0（凍結 `test3` 為 `0o444`，零開啟）、Module 6B（`probe`）與 Module 6A（`A900_s1..s5` 訓練於 `dev`）；`results/study6/blind_test/` 將於 GPU 執行 6B/6A 期間平行建置，待 `A900_s1..s5` 全數通過 `check_s6a_train.py`、`markov_targets_s6.json` 寫入釘選、全套 `blind_test/` 測試通過並完成開箱前第二審查與使用者確認閘門後，方可單次開箱 `f5b_test3_n240.json`。
