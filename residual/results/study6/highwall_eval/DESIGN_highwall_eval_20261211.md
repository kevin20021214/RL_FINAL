# 研究六：看過高牆的模型用 18 cm 等高牆重測（評估附錄，事前登記，2026-12-11）

這份文件是 `results/study6/highwall_train/DESIGN_highwall_train_20261211.md`（訓練的事前登記）的評估附錄，涵蓋審查者規格 `to_review/review_20261211_S6_highwall_train_spec.md` 第 4.4、4.5、5 節與第 8 節修訂一的評估部分。驅動腳本 `run_s6h_test.sh` 只有在這份文件、`CKPT_PINS.json` 和本資料夾的程式都已提交、且和 HEAD 相同時才會啟動。

## 0. 一句話

訓練時牆高 4–20 cm 的新模型（共同訓練 100 萬步；三種閘門的兩階段模型）訓練完之後，用 12/10 晚上同一批 18 cm、240 題，以和 12/10 逐項相同的評估方式重測；另外把「評估閘門加在共同訓練模型上」那項評估，也照原樣用在新的共同訓練 100 萬步模型上。

## 1. 使用者原話

重訓本身的使用者原話（第 1785、1792、1829、2049、2124 行）收錄在訓練的事前登記 `results/study6/highwall_train/DESIGN_highwall_train_20261211.md` 第 1、2 節，這裡不重抄。

「評估閘門加在新的共同訓練模型上」的依據是下面兩句（自 `results/study6/joint_gate/DESIGN_joint_gate_20261211.md` 第 1 節逐字複製，執行者已對照對話紀錄檔核對過行號與文字）。

對話紀錄檔 `<transcript folder>/b9efe87b-94aa-42cf-812c-2baacebfd537.jsonl`：

第 1906 行（2026-12-11T02:46:07Z，UTC+8 10:46，審查者工作途中送入）：

```text
---8<---
訓練閘門 和 評估閘門加在共同訓練 90 萬步 有效果嗎
---8<---
```

第 1955 行（2026-12-11T02:48:37Z，UTC+8 10:48）：

```text
---8<---
先做這個 多骰幾個SEED
---8<---
```

審查者的讀法（不是使用者原話）：使用者問的是評估閘門加在共同訓練模型上有沒有效果；高牆重訓之後，同一個問題也問在新的共同訓練模型上（100 萬步存檔），用同一套區塊、輪數和亂數規則。

## 2. 評估什麼、怎麼評估

題目：`results/study6/fixed_wall/conds/fixwall_test_h180_n240.json`，sha256 `bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a`（載入時驗證，和 12/10 同一批）。冒煙測試只用 `results/study6/fixed_wall/conds/calib_dev_h160.json` 的前 16 題。

每一組都走 12/10 用過的凍結函式，不改任何一行；只把存檔換成 `CKPT_PINS.json` 登記的新存檔，輸出換到新資料夾。

| 組 | 模型與存檔 | 凍結函式（和 12/10 相同） | 環境種子 | 模式 | 工作數 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| J | 共同訓練 `A1000h_s<k>` 的 60 萬、90 萬、100 萬步，同一個工作裡依序評估 | `eval_s6t.run_part6a`（確定性演員，A900 / A 用的同一條路） | `k` | 殘差常開 | 5 |
| D | 兩階段訓練寬鬆閘門 `Dh_s<k>` 30 萬步，第一階段 `S1h_s<k>` 30 萬步 | `eval_s6t._run_stoch_models_shared_base`，part 6c | `1000+k` | 常開、評估時保守閘門 | 5 |
| CD | 兩階段無閘門 `Ch_s<k>`，接著訓練保守閘門 `Dlcb05h_s<k>`，都是 30 萬步，第一階段 `S1h_s<k>` | 同上，part 6d | `1000+k` | 各自常開、評估時保守閘門 | 5 |
| JG | 共同訓練 `A1000h_s<k>` 100 萬步，評估閘門 | `results/study6/joint_gate/eval_s6j.run` | 確定性 r=1：`k`；r=2：`100+k`；隨機 `1000×r+k` | 常開、加閘門 | 25 |

- JG 的區塊、輪數、亂數規則和 `results/study6/joint_gate/DESIGN_joint_gate_20261211.md` 第 5 節與第 10 節完全相同：確定性演員 r=1、2；隨機演員 r=1..3，取樣雜訊種子 `[k, r, 6111, 題目編號]`，兩種模式之間相同、各輪之間不同。
- 兩階段組的隨機演員雜訊（每題一串，種子 `k`）、閘門規則（10 個評論家，平均減半個標準差大於 0 才加殘差）和 12/10 相同。
- 機器人模型檔（URDF）：三個凍結函式本身都會先呼叫 `urdf_s6.bind_verified_urdf()`，不需另外處理。

### 2.1 怎麼把舊程式指到新存檔（只改這個程序裡的記憶體）

- J、D、CD：`eval_s6h_test.job()` 用 `CKPT_PINS.json` 組出和 12/10 `eval_s6f_test.job()` 同形狀的工作（同樣的鍵、方法代號、環境種子、模式資料夾名稱），只有存檔路徑、sha256 和第一階段不同，再交給凍結函式。CPU 測試逐項比對。
- JG：`eval_s6j` 從 `eval_s6f.CKPT[("A900", k)]` 讀存檔。`eval_s6h_test.redirect_jg()` 在記憶體裡把這一格換成 `A1000h_s<k>` 100 萬步的登記值，輸出資料夾直接傳給 `eval_s6j.run`。`eval_s6j` 會把 `"model": "A900_s<k>"` 寫進 status.json，資料夾也叫 `A900_s<k>_r<r>`（`analyze_s6j.block_result` 照這個名字讀）；status.json 的 `checkpoint` 欄位寫的是新存檔，分析程式逐一核對它等於登記值。
- 凍結模組的 `CODE_TO_HASH` 在記憶體裡加上本資料夾的檔案（含 `CKPT_PINS.json`），所以每個 status.json 都記錄這些檔案的 sha256。
- 每個存檔在載入前都由凍結函式重新算 sha256 並和登記值比對；第一階段另由凍結的 `FrozenStage1` 核對（300,032 步、sha256 等於登記值）。

## 3. 存檔登記（`pin_ckpts_s6h.py` → `CKPT_PINS.json`）

訓練全部完成後執行，審查者提交 `CKPT_PINS.json` 之後才准評估。

- 30 次訓練每一次：status.json 是 `complete`、不是冒煙；`check_s6h_train.json` 通過、名稱相符、不是冒煙。暖身存檔只檢查健康，不評估。
- 固定取步數，不看開發集：取第一個落在 [名目步數, 名目步數 + 5 萬) 的存檔。
  - `A1000h_s<k>`：60 萬、90 萬、100 萬步。
  - `S1h_s<k>`：30 萬步，必須是 300,032 步（凍結的 `FrozenStage1` 寫死這個步數）而且是最後一個存檔。
  - `Ch`、`Dh`、`Dlcb05h_s<k>`：30 萬步，必須是最後一個存檔。
- 每個兩階段模型的 status.json 記錄的第一階段，必須就是同種子的 `S1h_s<k>`（同一個資料夾、300,032 步、sha256 等於登記值）。
- 已存在的 `CKPT_PINS.json` 內容相同就不動，不同就拒絕（要重新登記得手動刪掉）。

## 4. 驅動腳本（`run_s6h_test.sh`）

- 順序：J（5 個工作）→ D（5）→ CD（5）→ JG 確定性（模型 1..5 × r 1..2）→ JG 隨機（模型 1..5 × r 1..3）→ 分析。
- 一次一個 GPU 工作，用 `results/study6/common/run_gpu_s6.py`（獨占，只豁免 RustDesk）；有其他研究 3–6 的驅動腳本在跑就拒絕；每個工作用一份新的 Kit 複本；HF 離線變數；`CUDA_VISIBLE_DEVICES` 不設；完整的直譯器路徑。
- 啟動前檢查：這份文件、`CKPT_PINS.json`、本資料夾的程式、以及被包住的凍結評估程式都已提交且和 HEAD 相同。
- 已完成的工作（status complete、所有終止判定不一致數 0、評估或模式數量正確）重跑時跳過；其他已存在的輸出資料夾一律停下。不自動重試。
- `--smoke`：只用種子 1，每條評估路徑各一個工作（J、D、CD、JG 確定性 r1、JG 隨機 r1），16 題開發題，輸出 `runs/study6/highwall_eval_smoke/`。冒煙測試用的是正式訓練的種子 1 存檔，所以也要在訓練完成、登記提交之後才能跑。
- 最後一行：`S6H test complete: …`／`S6H test smoke complete: …`；停止時含 `; stop`。

## 5. 停止規則

- 任何工作的狀態不是 `complete`、終止判定不一致數不是 0、評估或模式數量不對、或 sha256 驗證失敗：停，記錄含 `; stop`，不自動重試。
- JG 確定性 r=1 的「常開」成功題數，和 J 組同一模型 100 萬步的成功題數（同一個存檔、同一組環境種子、同一種確定性演員）相差超過 24 題（240 題的 10%）：停，先查原因（`analyze_s6h.py --check-jg-r1 K`）。和 joint-gate 第 7 節同一個想法。
- 分析程式在任何一個工作記錄的存檔不等於登記值時拒絕輸出。

## 6. 報告表格（`analyze_s6h.py` → `runs/study6/highwall_eval/analysis_s6h.json`、`report_s6h_fragment.md`）

所有數字都是描述性、未校正；報告用白話，不用代號。

1. 每個模型「沒看過高牆」（12/10，`results/study6/fixed_wall/results_h180/analysis_s6f.json`）對「看過高牆」（這次）：全部、近區、遠區、逐種子並列。差＝兩組各 5 個種子平均的差，Welch 95% 區間（兩次訓練獨立，不配對）。
   - 共同訓練：新 90 萬步 對 舊 90 萬步（同步數）；新 100 萬步 對 舊 90 萬步（使用者要的主要結果，同時改了牆高範圍和步數）；新 60 萬步 對 舊 60 萬步（舊的是另一次只訓練到 60 萬步的模型）。
   - 兩階段：六個格子各自和 12/10 同一格比。
2. 新兩階段模型的六格閘門表（三種訓練閘門 × 常開／評估閘門），加上和 12/10 相同的五項同種子配對差（t 分布、自由度 4），旁邊並列 12/10 的數字。
3. 評估閘門加在新的共同訓練 100 萬步模型上：和 `results/study6/joint_gate/analyze_s6j.py` 同一套表（直接呼叫它的函式）：每個區塊兩種模式的成功率、同模型配對差與 95% 區間、事前寫定的說法（區間不含 0 且 5 個模型至少 4 個同號才說「有效果」）、放行比例（全部與依階段）、題目層級翻轉、失敗類型；旁邊並列舊 90 萬步模型的結果（`runs/study6/joint_gate/analysis_s6j.json`，分析時若不存在就在報告寫明「缺」）。另列確定性 r=1 常開 對 J 組 100 萬步的逐模型題數。
4. 10 格成功率、失敗類型、評估閘門放行比例。
5. 開發集（`results/study4/conds/f5b_dev_n120.json`，牆 4–14 cm 隨機，120 題）：訓練程式自己在訓練途中做的開發集評估，新舊模型取同一個步數並列，Welch 區間。回答「擴大牆高範圍有沒有傷到原本範圍內的表現」。
   - 舊的位置（依 `results/study5/phase2_test/ckpt_inventory_s5t.json` 與 `runs/study6/train_a900/`）：共同訓練 `runs/study6/train_a900/A900_s1..5`；第一階段、無閘門、寬鬆閘門種子 1–3 在 `runs/study4/gate2/`，種子 4–5 在 `runs/study5/phase2_train/`；保守閘門種子 1–5 都在 `runs/study5/phase2_train/`。執行者已確認這 25 個資料夾的 30 萬步（共同訓練 60 萬、90 萬步）開發集評估檔都在。找不到的會在報告列出，不猜。
   - 新的共同訓練 100 萬步沒有舊的同步數對照，只列新的。

## 7. 限制（報告必須寫明）

- 18 cm 這個牆高當初是照「沒看過高牆」的共同訓練模型挑的；這批 240 題 12/10 晚上已經用過一次，joint-gate 評估又用了一次，這次是再次使用。
- 原始模型仍然只看過 8–10 cm 的牆，沒有重訓。
- 評估閘門用了模擬器的真實牆位置與高度，真機拿不到。
- 沒有可行性探針：沒有任何腳本解法在 18 cm 下完成過任務。
- 純殘差、兩階段 60 萬步沒有「看過高牆」的版本。
- 每組只有 5 個種子，區間是描述性的。
- 舊的共同訓練是 90 萬步，這次是 100 萬步；90 萬步存檔的比較是同步數，100 萬步的比較同時改了牆高範圍和步數。
- 舊的 60 萬步成績是另一次只訓練到 60 萬步的模型；新的 60 萬步是 100 萬步訓練途中的存檔。
- 兩次訓練（舊、新）是獨立的，牆高範圍不同，同一個種子不構成配對。

## 8. 和規格不同或有疑義之處（交審查者決定）

1. J 組一個工作依序評估 60 萬、90 萬、100 萬步三個存檔（規格寫 J 5 個工作）。12/10 的共同訓練 90 萬步是一個工作只評一個存檔，60 萬步則是在同一個工作裡排在原始模型之後；凍結函式每次評估都經過同一個亂數守衛（評估前後亂數狀態必須相同），研究六盲測時一個工作評 6 個存檔也是同一種做法；但同一個模擬器程序裡先後評估，是否和單獨一個程序逐位元相同，沒有驗證過。若審查者要求和 12/10 完全一樣，改成每個存檔一個工作（15 個工作）即可，不必改程式之外的東西。
2. JG 的資料夾與 status.json 的 `model` 欄位寫的是 `A900_s<k>`（`eval_s6j` 寫死；`analyze_s6j.block_result` 照這個名字讀）。分辨新舊靠輸出根目錄 `runs/study6/highwall_eval/test/JG/` 與 `checkpoint` 欄位，分析時逐一核對。
3. 兩階段組 status.json 的方法代號仍是 `D`、`C`、`Dlcb05`，模式資料夾名稱和 12/10 相同（凍結函式的寫法）；分辨新舊靠存檔路徑。
4. JG 只評 100 萬步存檔（照任務說明）；60 萬、90 萬步不加評估閘門。
5. 冒煙測試照任務說明用種子 1（正式訓練的存檔），所以冒煙必須等訓練完成、登記提交之後；沒有提前用訓練冒煙的種子 0 存檔做評估冒煙。
6. 這次的 GPU 時間比使用者選項說明的「評估約 3 小時」多，因為加了 JG（見第 9 節）。

### 8.1 審查者決定（2026-12-11 審查交件時記錄）

- 第 8 節所列各項全部接受。
- 共同訓練的三個存檔在同一個模擬器程序裡依序評估（12/10 的舊 90 萬步模型是一個程序一個存檔）：接受。同樣設定重跑本來就不會逐回合相同——12/11 閘門評估第一個工作用和 12/10 完全相同的模型、題目、環境種子、確定性動作，得到 156/240，12/10 是 146/240。報告比較新舊模型時要寫明這個重跑波動的大小。
- 評估總時間約 8 小時（其中對 100 萬步新模型的閘門測試約 4.2 小時）。使用者選擇重訓範圍時看到的說明是「加評估約 3 小時」，那時還沒有閘門測試這一項；閘門測試是使用者之後要求的（第 1906、1955 行）。向使用者回報時要說明時間變長的原因。
- 是否對 100 萬步新模型跑完整 25 個工作的閘門測試，等舊 90 萬步模型的閘門結果出來後由審查者再確認一次；要縮減必須在評估開始前修訂本文件並重新提交。

## 9. 預估 GPU 時間

依 12/10 晚上的實際速度（每 240 題一個存檔一種模式約 4 分鐘，加上每個工作的啟動）：

| 組 | 每個工作 | 合計 |
| :--- | :--- | :--- |
| J（3 個存檔） | 約 14 分鐘 | 約 1.2 小時 |
| D（2 種模式） | 約 9 分鐘 | 約 0.75 小時 |
| CD（4 種模式） | 約 16.5 分鐘 | 約 1.4 小時 |
| JG（2 種模式，25 個工作） | 約 10 分鐘 | 約 4.2 小時 |
| 合計（含 Kit 複製與工作間隔） | | 約 8 小時 |

冒煙測試（5 個工作 × 16 題）約 20–30 分鐘。

## 10. 檔案與 sha256

全部新檔，放 `results/study6/highwall_eval/`；輸出 `runs/study6/highwall_eval/`（冒煙 `runs/study6/highwall_eval_smoke/`）。不改任何既有檔案。

| 檔案 | 內容 |
| :--- | :--- |
| `pin_ckpts_s6h.py` | 訓練後檢查並登記存檔 → `CKPT_PINS.json` |
| `eval_s6h_test.py` | 評估入口：`--group J|D|CD|JG --seed k [--block det|stoch --rep r] [--smoke]` |
| `run_s6h_test.sh` | 驅動；無參數＝正式 40 個工作；`--smoke`；`--dry-run DIR [--smoke]` |
| `analyze_s6h.py` | 第 6 節的表；`--check-jg-r1 K` 是驅動的停止檢查 |
| `test_s6h_eval.py`、`test_s6h_eval_output.txt` | CPU 測試 |

本資料夾的程式與依賴的凍結檔（CPU 測試第 5 項核對這張表等於磁碟上的檔案）：

<!-- SHA_TABLE -->
| 檔案 | sha256 |
| :--- | :--- |
| `results/study6/highwall_eval/pin_ckpts_s6h.py` | `62f33840256238293deea0cab9b1467a31dfafdc50c48415de72c781ee941147` |
| `results/study6/highwall_eval/eval_s6h_test.py` | `a0435d1307bbeb6a4a687b6072e452e12e53334d09dce5cebc64c7b2bd08f397` |
| `results/study6/highwall_eval/analyze_s6h.py` | `c877cf6a3c8de6077579f35eb1c165f3438cf510ee79b462853d5f4133d49c5d` |
| `results/study6/highwall_eval/run_s6h_test.sh` | `7e2d32f189f2827bb75afc331b6feea476242097e0f31da58ddabafecf253ac4` |
| `results/study6/highwall_eval/test_s6h_eval.py` | `209860869a36e5089a57c4f4187b742140809b7ec4dc12431e52cdafe2884a0d` |
| `results/study6/joint_gate/eval_s6j.py` | `946154c54f3a8247bc665a05df4aae9627c16407148489535e5bf59213baec76` |
| `results/study6/joint_gate/analyze_s6j.py` | `4762616e5ed36baf918dc95247402ee1b73955caa6879aaa72c614402d31286c` |
| `results/study6/fixed_wall/eval_s6f.py` | `cf784001886ad5da39ae1c37a61567d3f0c196877fb28837afadb4c346d21601` |
| `results/study6/fixed_wall/eval_s6f_test.py` | `65747bdabe01ab1262aceeb1024224127b8daca7a5ffad79bbd7a33c409f82e0` |
| `results/study6/fixed_wall/analyze_s6f.py` | `860230ab45a45b522fda8740685f736761888fc5c9579456af0fd72fcaebd7be` |
| `results/study6/fixed_wall/make_test_s6f.py` | `71e2885703dea26230ee23dde8b5872db3702b909490623a7b537261a4980415` |
| `results/study6/fixed_wall/make_calib_s6f.py` | `30f4c60f4685d920e1b2a0fe3a579d163713e4458e68652971f3cdbed3bc33c3` |
| `results/study6/fixed_wall/results_h180/analysis_s6f.json` | `2a28167f1e7bd63d4f9ea8caf28da8549efa71468cd91f909d7585f17668ac5f` |
| `results/study6/fixed_wall/conds/fixwall_test_h180_n240.json` | `bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a` |
| `results/study6/fixed_wall/conds/calib_dev_h160.json` | `3706c772f5c7afc94c8957e1c5aad593a8c919aaec459149c7e579db0b9a1b9b` |
| `results/study6/blind_test/eval_s6t.py` | `7aff92f80fd9dd7f0bbe1a1e6bc269c4dfe4c5ef842853911e11f75d539e6835` |
| `results/study6/probe_det/analyze_s6b.py` | `ebe0a08352b7bf52e965570c18ccb13e5d8333aa8b0c6894b17d8df64caf6660` |
| `results/study6/common/s6_guard.py` | `2861186d348380db90c9297a22a141d712d5a761c9cecb54a6522b4cddcd5ca5` |
| `results/study6/common/urdf_s6.py` | `7a576a2596a77064d7f06c6dac7b0bf3f21a8fe9f31c9c2ea7bd1cdfafb800a1` |
| `results/study6/common/run_gpu_s6.py` | `06475f146362d67fb53e5e85796184ae313e59840a050b058f55efdd553f5523` |
| `results/study4/gate2/run_s4g2.py` | `e61c3470dd9474467d26b75a72800d5e424e4d9db03814fdcd6585e2767bb92e` |
| `results/study4/gate2/dsrl_g2.py` | `d6589a92f32fa36ff63285ea98d5a62062f80d43665409548eed6baf42c5e3c3` |
| `results/study3/m6/dsrl_m6.py` | `d7ceec942025792ec75a3de14a360f6546736506abf28e717ea6cf2499ee1e9f` |
| `results/study3/m5/dsrl_x.py` | `aa3f02ec7cece4a785545fb6452996d46ca8fbf8382b5563ff4e086a1e5634fb` |
| `results/study5/critic_probe/cp_core.py` | `6461b8735e7eaf2a5e34c91fadd6a72d8acf80677233d0033df156dc7a7f5134` |
| `results/study5/critic_probe_v2/cp2_core.py` | `e53c944df3d898cce01d3b43668bb5110a3aaf6167ab98e8bdebeeebbf598597` |
| `results/study5/phase2_test/ckpt_inventory_s5t.json` | `1ff57b884f2f9941af505c0c5e589d5f390a9f1a2a6740237437a945ed19da8c` |
| `results/study4/conds/f5b_dev_n120.json` | `23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718` |
| `src/t1rl/rl/dsrl.py` | `5e854ccee47facae82c96e836f7b9fff956c41a325f4019a0df069b815761619` |
| `src/t1rl/rl/sac.py` | `81581786853d0870fde7d745b9cc4c86a04649efe0591531b39cc83e2a2d6bbb` |
