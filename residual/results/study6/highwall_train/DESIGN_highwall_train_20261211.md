# 研究六：讓模型在訓練時看過高牆（事前登記，2026-12-11）

這份文件在 GPU 執行前登記「看過高牆」重訓的做法。驅動腳本 `run_s6h_train.sh` 只有在這份文件和本資料夾的程式都已提交、且和 HEAD 相同時才會啟動。

來源：審查者規格 `to_review/review_20261211_S6_highwall_train_spec.md`（含第 8 節修訂一，sha256 `639176ba8b18041f039538f420364e14335cab41738bd2c314a5de582c98deb8`）。這份文件只涵蓋訓練（規格第 4.1–4.3 節與 4.6 節的訓練部分）。評估（規格第 4.4、4.5 節：18 cm 測試、存檔登記 `CKPT_PINS.json`、分析表格）之後另寫一份附錄登記，附錄提交前不准評估。

## 0. 一句話

昨晚的 18 cm 等高牆測試裡，所有模型訓練時看過的牆最高只有 14 cm。這次把訓練時的牆高隨機範圍從 4–14 cm 擴到 4–20 cm，其餘完全不變，從頭重訓「共同訓練」（這次 100 萬步）和「三種閘門」兩階段模型（含共用的第一階段與暖身存檔），每種 5 個種子。

## 1. 使用者原話（自審查者規格第 1 節逐字複製）

對話紀錄檔 `<transcript folder>/b9efe87b-94aa-42cf-812c-2baacebfd537.jsonl`：

第 1785 行（2026-12-11T02:42:55Z，UTC+8 10:42）：

```text
---8<---
你有重新訓練它看過18公分的牆嗎
---8<---
```

第 1792 行（2026-12-11T02:43:20Z，UTC+8 10:43）：

```text
---8<---
讓它看過等高的牆
---8<---
```

第 1829 行（2026-12-11T02:44:45Z，UTC+8 10:44），使用者在選項對話框的三個回答（問題與選項文字由審查者撰寫，選擇是使用者的）：

```text
---8<---
"重新訓練時，牆高要怎麼給？…"="4–20 cm 隨機 (Recommended)"
"要重訓哪些方法？原始模型（SmolVLA）一律不動，只重訓強化學習的部分；每個方法 5 個種子。"="共同訓練＋三種閘門"
"重訓之後用哪個牆高測試？…"="維持 18 cm、同一批 240 題 (Recommended)"
---8<---
```

「共同訓練＋三種閘門」這個選項的說明文字是：「共同訓練，加上無閘門、寬鬆閘門、保守閘門三種兩階段模型（含它們共用的第一階段）。訓練約 14 小時，加評估約 3 小時。」

### 1.1 審查者的讀法（不是使用者原話）

- 「三種閘門」的兩階段模型需要共用的第一階段（只有 DSRL，30 萬步）和暖身存檔（5 萬步），這兩個也要用新的牆高範圍重訓，否則第二階段是接在沒看過高牆的第一階段上。
- 共同訓練跑一次 90 萬步，同時留下 60 萬步和 90 萬步兩個存檔，兩個都測。
- 純殘差、兩階段 60 萬步那兩個方法使用者沒有選，**不重訓**。


## 2. 修訂一（自審查者規格第 8 節逐字複製；本節優先於第 1 節）

第 2049 行（2026-12-11T02:51:26Z，UTC+8 10:51）：

```text
---8<---
把共同訓練拉到100萬步
---8<---
```

審查者的讀法（不是使用者原話）：

- 這次高牆重訓的共同訓練從 900,000 步改成 **1,000,000 步**，名稱由 `A900h_s1..5` 改成 `A1000h_s1..5`。其餘超參數不變。
- 同一次訓練要保留 **60 萬步、90 萬步、100 萬步** 三個存檔，三個都評估。90 萬步那個用來和「沒看過高牆」的舊 90 萬步模型同步數比較；100 萬步是使用者要的主要結果。
- 執行者要查證並回報：總步數有沒有進到任何排程（學習率、探索比例、評估或存檔的時間點等）。如果有，「100 萬步訓練途中的 90 萬步存檔」就不等於「只訓練 90 萬步的模型」，報告必須寫明。
- 設定檔逐鍵比對（4.2）：和舊的 `A900` 相比，允許的差異多一項「總步數與由它導出的存檔／評估時間點」。
- 舊的（沒看過高牆的）共同訓練模型維持 90 萬步，不延長；兩階段的各個模型步數不變。
- 預估 GPU：共同訓練每個種子約 81 分鐘，5 個種子約 6.8 小時；總計約 15.1 小時。

### 2.1 使用者確認（審查者於審查時加入）

第 2124 行（2026-12-11T02:53:34Z，UTC+8 10:53），使用者逐字確認上面讀法中的兩點：

```text
---8<---
只有這次重訓的共同訓練拉到 100 萬步。舊的（沒看過高牆的）共同訓練模型維持 90 萬步，兩階段各模型的步數不變。
---8<---
```

### 2.2 審查者決定（審查執行者交件時記錄）

- 規格 4.3 寫「25 個工作」是審查者算錯；表上是 6 種 × 5 個種子 = 30 個，以 30 個為準。
- 兩階段的 30 萬步、5 萬步工作全部由研究五的凍結訓練程式執行，設定檔裡的研究代號與授權欄位仍顯示研究五的字樣；共同訓練的設定檔群組欄位仍顯示舊的 90 萬步名稱。這些只是說明欄位，凍結的健康檢查要求它們不變，接受。新舊模型以名稱、`highwall_train: true` 與總步數分辨。
- 每個工作的健康檢查多兩項（實際重置出來的最大牆高超過 0.14；設定檔記錄的牆高範圍是 0.04–0.20），比規格多，接受。
- 順序：使用者要求先跑「評估閘門加在共同訓練 90 萬步模型上」（`results/study6/joint_gate/`，第 1955 行「先做這個 多骰幾個SEED」），所以正式訓練排在那項評估之後；冒煙測試可以先跑。

### 2.3 冒煙測試第一次停止與修正（2026-12-11 11:05）

- 經過：冒煙測試的共同訓練、第一階段兩個工作通過；暖身工作在建立模型時停下（`FileNotFoundError`），沒有進到訓練。
- 原因：兩階段模型要讀機器人模型檔（URDF）來算夾爪位置。凍結的 `ik3.py` 寫的是舊路徑，檔案已搬到 hdd1。共同訓練走的研究六訓練程式會改綁到經 sha256 驗證的檔案（`results/study6/common/urdf_s6.py`），研究五的訓練程式沒有，包裝腳本漏了這一步。
- 修正：`run_s6h_train.py` 的兩階段路徑加一行，呼叫同一個 `urdf_s6.bind_verified_urdf()`；`test_s6h.py` 加一項檢查（綁定後檔案存在、夾爪運動學建得起來）。不涉及任何訓練設定。
- 失敗的資料夾改名保留為 `runs/study6/highwall_train_smoke/Wh_s0_failed_20261211`，不納入任何分析；已通過的兩個冒煙工作不重跑，重跑從暖身工作接續。
- 這份文件與程式在修正後重新提交，所以冒煙測試前兩個工作記錄的程式雜湊和後面的不同。正式訓練全部用修正後的版本。

## 3. 訓練分布（只改一個值）

| 項目 | 舊（研究四、五、六） | 這次 |
| :--- | :--- | :--- |
| 牆露出高度 | 均勻 0.04–0.14 m | 均勻 **0.04–0.20 m** |
| 牆的位置 wall_y | 均勻 -0.215 到 -0.165 m | 不變 |
| 杯子 x | 均勻 0.83–1.05 m | 不變 |
| 杯牆間距 | 均勻 0.05–0.14 m | 不變 |
| 關節偏移、托盤 | 環境原本的設定 | 不變 |

- 牆的模型高 0.20 m，沉在桌面下，露出高度就是 wall_height，所以 0.20 m 是不改來源檔能做到的最大值。0.20 m 時牆底剛好在桌面上。
- 牆高範圍只有一個來源：`results/study4/gate1b_v3/f5b_env.py` 的字典 `F5B`。包裝腳本 `run_s6h_train.py` 在凍結訓練程式的 main 執行前，就地把 `F5B["wall_height"]` 改成 `(0.04, 0.20)`（只改這個行程裡的記憶體，不改磁碟上的檔）。凍結程式拿到的是同一個字典物件，所以：
  - 環境：`make_env_f5b` 呼叫時才讀 `F5B`，把範圍交給凍結的 `reset_divided_workspace`（它沒有上限檢查）。
  - 設定檔：`config.yaml` 的 `training_conditions.f5b.wall_height` 會記成 `[0.04, 0.2]`，另加 `highwall_train: true`。
  - 健康檢查：凍結的 `check_s4b3.resets` 用同一個字典檢查每個重置的牆高。
- 我們查過其餘程式：獎勵、終止條件、觀測、重置函式都沒有寫死 0.14 的牆高。凍結健康檢查裡的 KS 檢定和「橋區」數量只看杯子 x，不受影響。
- 訓練途中的開發集評估照舊用 `results/study4/conds/f5b_dev_n120.json`（牆 4–14 cm）。它只當健康檢查和「隨機牆」對照用，不用來挑存檔。

## 4. 訓練清單（30 次訓練：6 種 × 5 個種子）

規格第 4.3 節寫「25 個工作」，但表上是 6 種 × 5 個種子 = 30 次訓練，GPU 預估也是照 30 次算的。這裡照表執行 30 次。

| 順序 | 名稱 | 內容 | 步數 | 來源 | 對應的舊工作（同種子、同超參數） |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `A1000h_s1..5` | 共同訓練（DSRL＋殘差一起學） | 1,000,000 | 無 | `A900_s1..5`（`results/study6/train_a900/run_s6a_train.py`），只把總步數 900,000 改成 1,000,000 |
| 2 | `S1h_s1..5` | 第一階段，只有 DSRL | 300,000 | 無 | `S1_s1..5` |
| 3 | `Wh_s1..5` | 暖身存檔 | 50,000 | `S1h_s{k}` | `W_s1..5` |
| 4 | `Ch_s1..5` | 兩階段，無閘門 | 300,000 | `S1h_s{k}`＋`Wh_s{k}` | `C_s1..5` |
| 5 | `Dh_s1..5` | 兩階段，寬鬆訓練閘門 | 300,000 | 同上 | `D_s1..5` |
| 6 | `Dlcb05h_s1..5` | 兩階段，保守訓練閘門 | 300,000 | 同上 | `Dlcb05_s1..5` |

- 種子、環境種子（C、D、Dlcb05 是 1000＋k）、所有超參數和舊工作相同。CPU 測試逐鍵比對過 `--config_only` 設定檔。
- 兩階段的工作全部用研究五的凍結執行程式 `results/study5/phase2_train/run_s5p2.py`。種子 1–3 的 S1、W、C、D 當初是用研究四的 `results/study4/gate2/run_s4g2.py` 跑的；兩支程式對這些工作的設定只差在說明用的欄位（study、milestone、authorisation、reference_run、code_sha256 的檔案清單），訓練相關的鍵全部相同（CPU 測試第 1 項）。
- 來源存檔：研究四、五的第二階段在種子 1–3 讀 `runs/study4/gate2/`、種子 4–5 讀 `runs/study5/phase2_train/`。這次**全部**改讀新的 `runs/study6/highwall_train/S1h_s{k}` 和 `Wh_s{k}`。凍結程式本來就在載入時記錄來源存檔的 sha256，結束時重新雜湊；W 和第二階段也會檢查它們用的是同一個第一階段存檔。
- 執行輸出：`runs/study6/highwall_train/<名稱>/`；冒煙測試：`runs/study6/highwall_train_smoke/`。

## 5. 固定存檔（不看開發集挑）

- 凍結程式每 50,000 步存一次模型存檔，全部保留（只刪舊的重播緩衝區）。
- `A1000h`：三個存檔都要評估：**60 萬步**（step_00600064 一類，取 ≥ 600,000 的第一個）、**90 萬步**、**100 萬步**。100 萬步是主要結果；90 萬步用來和「沒看過高牆」的舊 90 萬步模型同步數比較。
- 兩階段 `Ch`、`Dh`、`Dlcb05h`：30 萬步（最後一步）。

## 6. 總步數有沒有進到排程

查過（CPU 測試第 3 項）：總步數只用在「到了就停」這一個判斷（`src/t1rl/rl/dsrl.py` 的 `if es >= total ...`）。

- 學習率：固定（`configs/sac.yaml`），沒有排程。
- 探索比例：`eps = min(1, env_steps / 100,000)`（`results/study3/m5/dsrl_x.py`），只看已走步數，和總步數無關。
- 殘差修正排程 `correction_schedule_steps: 100000`：固定值。
- 評估與存檔：固定每 50,000 步一次，從 0 開始。
- 所以「100 萬步訓練途中的 90 萬步存檔」和「只訓練 90 萬步的模型」走的是同一套規則；唯一差別是隨機數：兩者用同一個種子，但這次的牆高抽樣範圍不同，所以本來就不會逐位元相同。
- GPU 啟動器的硬上限是 4.5 小時（`results/study3/m1_screen/run_gpu.py` 的 `KILL_AT`），每個種子約 81 分鐘，遠低於上限。

## 7. 健康檢查與停止規則

- 每次訓練結束跑 `check_s6h_train.py`：凍結的健康檢查（`A1000h` 用 `check_s6a_train.check`，其餘用 `check_s5p2.check`）在新牆高範圍下執行，再加：
  - `highwall_config`：設定檔有 `highwall_train: true`，記錄的牆高是 `[0.04, 0.2]`。
  - `wall_height_above_0p14`：這次訓練實際重置出來的牆高最大值超過 0.14 m（證明新範圍真的用上了；舊範圍的值也落在新範圍內，所以只檢查範圍抓不到「沒改到」）。
  - `ckpt_1000k`（只有 `A1000h` 正式訓練）：有 100 萬步的存檔。60 萬步、90 萬步由凍結檢查的兩個存檔窗（50–60 萬、80–90 萬）涵蓋。
- 任何一項不過：驅動腳本記一行含 `; stop` 並停下，不自動重試。已完成且健康檢查通過的工作重跑時跳過；其他已存在的輸出資料夾一律停下。
- 冒煙測試（`--smoke`）：`A1000h_s0` 10,240 步，加上 `S1h_s0 → Wh_s0 → Dh_s0` 一條短鏈，再用 `check_s6h_train.py --walls` 把四次的重置合在一起檢查：全部落在 0.04–0.20 m，最大值超過 0.14 m。
- 一次一個 GPU 工作（`results/study6/common/run_gpu_s6.py`，獨占，只豁免 RustDesk）；有其他研究 3–6 的驅動腳本在跑就拒絕啟動。

## 8. 預估 GPU 時間

共同訓練 5 × 約 81 分鐘 ≈ 6.8 小時；第一階段 5 × 27 分鐘 ≈ 2.3 小時；暖身 5 × 6.5 分鐘 ≈ 0.5 小時；三種閘門 15 × 22 分鐘 ≈ 5.5 小時。合計約 15.1 小時（不含冒煙測試，冒煙約 20–30 分鐘）。

## 9. 限制（報告必須寫明）

- 18 cm 這個牆高當初是照「沒看過高牆」的共同訓練模型挑的；這批 240 題昨晚已經用過一次，這次是第二次使用。
- 原始模型仍然只看過 8–10 cm 的牆，沒有重訓。
- 評估閘門用了模擬器的真實牆位置與高度，真機拿不到。
- 沒有可行性探針：沒有任何腳本解法在 18 cm 下完成過任務。
- 純殘差、兩階段 60 萬步沒有「看過高牆」的版本。
- 每組只有 5 個種子，區間是描述性的。
- 舊的共同訓練是 90 萬步，這次是 100 萬步；90 萬步存檔的比較是同步數，100 萬步的比較同時改了牆高範圍和步數。
- 兩次訓練（舊、新）是獨立的，牆高範圍不同，同一個種子不構成配對。
- 新的設定檔裡，`A1000h` 的 `group` 欄位仍是凍結程式的方法代號 `A900`（由凍結健康檢查要求），兩階段工作的 `study` 欄位仍是 `study5`（同理）；分辨新舊靠名稱、`highwall_train: true` 和 `total`。

## 10. 凍結來源檔（包裝腳本依賴的檔案，執行前後 sha256 必須不變）

CPU 測試第 4 項檢查：這張表 = 現在磁碟上的檔案 = 測試開始前的值，而且 `git status` 乾淨。

| 檔案 | sha256 |
| :--- | :--- |
| `results/study3/m5/run_m5.py` | `6e601c81ff37f04c3da95e4a38a08a545306a54add98773488e71a3dc7f2937b` |
| `results/study3/m5/dsrl_x.py` | `aa3f02ec7cece4a785545fb6452996d46ca8fbf8382b5563ff4e086a1e5634fb` |
| `results/study3/m5/dev_conds.json` | `145ad6c5820c22cd1e0ea82886f8de16ebeabf242b7b3f81a69732e3aee505df` |
| `results/study3/m1_screen/screen_m1.py` | `4b7a94d0cc92f5b555a4f34f8742d9c830902f9f71caf039658575284512e310` |
| `results/study3/m1_screen/ik3.py` | `fda3c66722e2d98b2b09a45ee1f433ca4f82e7c3f156f80e7bfeaf0aae21a601` |
| `src/t1rl/rl/dsrl.py` | `5e854ccee47facae82c96e836f7b9fff956c41a325f4019a0df069b815761619` |
| `src/t1rl/rl/sac.py` | `81581786853d0870fde7d745b9cc4c86a04649efe0591531b39cc83e2a2d6bbb` |
| `src/t1rl/rl/buffer.py` | `a93cfd6022a046b2d8ba69eb91f523c95c565ba3c3f58f9cfe40b51c03884f28` |
| `configs/sac.yaml` | `c7a82382023edd23037d55e21b80e5fe1fa9967435995a57ccd6d92a6409d82e` |
| `configs/arms/R0.yaml` | `cb946f84d81740d46044604663c798e2358e1dd43dab169c95cbdadb682c66ed` |
| `configs/env.yaml` | `922a66ad541e9c6a4e84e77c797167960fbd2431201e56965e7909141e738436` |
| `results/study3/m6/run_m6.py` | `626c0073051044cf67189c56bd04e1e2177b4a77ae42b1a23c1f378b4648fd54` |
| `results/study3/m6/dsrl_m6.py` | `d7ceec942025792ec75a3de14a360f6546736506abf28e717ea6cf2499ee1e9f` |
| `configs/arms/R2.yaml` | `e53df5ad49df5ebc4e6f6465686fad5935a0c87efe423db8b9db0276cff04063` |
| `results/study3/ronly/run_ronly.py` | `197b5f272f47f3df9e97b5f78bbcf4c162f20138629c60c65702302985fa6584` |
| `results/study3/ronly/dsrl_ronly.py` | `41c4ec7416980a24187bd0d9adf444ded00a876f05762001bccc6398a07c439f` |
| `results/study4/gate2/run_s4g2.py` | `e61c3470dd9474467d26b75a72800d5e424e4d9db03814fdcd6585e2767bb92e` |
| `results/study4/gate2/dsrl_g2.py` | `d6589a92f32fa36ff63285ea98d5a62062f80d43665409548eed6baf42c5e3c3` |
| `results/study4/gate1b_v3/run_s4b3.py` | `1bf8a5c9cfc02d13a8d671495a89b5ee8dda5ae075f512835f66556aa9c3981b` |
| `results/study4/gate1b_v3/f5b_env.py` | `b5840ce08cba1bd97820e919f086535ae48fe6f2713a7e0aa746894e49dc3b85` |
| `results/study3/common/s3_guards.py` | `9896d84034d9e7cdc7c715c2ccc909afdc553e622f28fbb180a7ed44325b9a5d` |
| `results/study4/gate1b/run_s4b.py` | `887ad5289bbbeaa85fdba486fe16fd29efc9abbc23eb31d947343b180ff24fd1` |
| `src/t1rl/envs/mdp/events.py` | `1842a3df64a228169284cf26108dc76683c5ee40178caec5df2fb6b5959080fd` |
| `src/t1rl/envs/t1_env_cfg.py` | `c95b6e5fef3ffbb2a97268b6ffd5881ffbd824c15bec1f54272bd9d295f18cc4` |
| `src/t1rl/rl/recovery.py` | `b16b4a21208dc97033d3a6a3f347c5d7ec9c600dc4155fdcdcb5cebae78016fa` |
| `results/study6/common/s6_guard.py` | `2861186d348380db90c9297a22a141d712d5a761c9cecb54a6522b4cddcd5ca5` |
| `results/study6/common/urdf_s6.py` | `7a576a2596a77064d7f06c6dac7b0bf3f21a8fe9f31c9c2ea7bd1cdfafb800a1` |
| `results/study6/common/run_gpu_s6.py` | `06475f146362d67fb53e5e85796184ae313e59840a050b058f55efdd553f5523` |
| `results/study6/train_a900/run_s6a_train.py` | `aaf649c6493a4841a428d27538c302faa9de07fecb68c315051bc6c97f825439` |
| `results/study5/common/s5_guard.py` | `3064fc92a8602ce038dd86efd8776f82d77c94afa9b24efe0109908dbe6ee99b` |
| `results/study5/common/run_gpu_s5.py` | `492d036dbd924777240937aeed49538ca161fc224b7aba1d63a14c61fef15b88` |
| `results/study5/phase2_train/dsrl_s5p2.py` | `e563579e9f90cde0a815e2aa53b8c2cf564d6e4c910c742101e5ba43274067dc` |
| `results/study5/phase2_train/run_s5p2.py` | `cd99da84ab17120dc343d526fd1fa9723d1997327a3c260edb5e4868d60b8e4e` |
| `results/study6/train_a900/check_s6a_train.py` | `b32a60bbdf1cc1a78193d2d282289c20d65a15bdbdb5f30021b9f20062529b97` |
| `results/study5/phase2_train/check_s5p2.py` | `99dfdd4b5b40c24bd35c0c07bdcf2ade0fda9ba2bac25dc1003a0d28658485a0` |
| `results/study4/gate2/check_s4g2.py` | `c120a55139a6b903cbc4de7b5804b70a28b9da7045b8990ca24d0096a912b465` |
| `results/study4/gate1b_v3/check_s4b3.py` | `396df809191aefde60ac24f7a9d07fcb5a09ab9b551d4fd7d0134099568ccf35` |
| `results/study3/m6/check_run_m6.py` | `25cb99e4b8be91c2250fd49125f77bbb0d644a479db3caac2103f6f65e552e16` |
| `results/study3/m6/run_gpu_rd.py` | `01096ae68083d416bd279b1851282de06339ea1579fb11025e284d2235f3f763` |
| `results/study3/m1_screen/run_gpu.py` | `d831e05477303b3f82344f69cfeac825474a43368cb452063a9bd45b05fd09a4` |
| `results/study4/conds/f5b_dev_n120.json` | `23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718` |
| `results/study4/conds/f5b_frozen_sha256.json` | `83514ad6587aa5c258fb8c34b28766a5079b010f9bd6b8493edded123d810c37` |
