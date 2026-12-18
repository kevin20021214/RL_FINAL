# Study 6：RL 只練遠杯，近杯會不會被弄壞？（事前登記，2026-12-17）

這份檔案在任何 GPU 執行之前，把訓練、評估題目、評估方式和判讀規則先寫死。驅動程式只有在這份檔案和這個資料夾的程式都
commit 且和 HEAD 一樣時才會開始。

## 0. 一句話

我們讓「一起學」模型（VLA 雜訊 w 和殘差一起學）在訓練時只看到遠的杯子，再拿它去考近的杯子。原始 VLA 本來就會做近杯；
我們想知道：RL 學到的殘差，會不會把 VLA 在 RL 沒看過的地方本來會做的事弄壞？加一個 critic 閘門能不能保護它？

## 1. 要求

使用者 2026-12-17 的原話（逐字稿 1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl 第 9801 行）：

```text
---8<---
感覺要補做一個實驗是rl train只能在evaluation沒看過得
---8<---
```

審查者提出設計後，使用者在選項對話框的回答（同一份逐字稿第 9813 行）：

```text
---8<---
"RL 訓練只看遠杯、評估考近杯（原本模型會做、RL 沒看過）：這個設計要用哪些組？"="兩組各 5 個 (Recommended)", "用哪個條件來切「RL 沒看過」？"="杯子距離 (Recommended)", "評估題目要怎麼來？"="新產生一份 (Recommended)"
---8<---
```

審查者另外加上：拿已經用全範圍杯子訓練好的 `A1000h` 和 `AL1000h` 在同一批新題目上評估，當對照（只評估，不重新訓練）。

## 2. 訓練

### 2.1 近杯和遠杯

和 Study 4 / Study 6 的條件檔完全一樣的切法（`results/study4/conds/f5b_dev_n120.json` 的 `cells`、
`results/study4/gate1b_v3/f5b_env.py` 的 `CELLS`）：杯子的 x 座標 cup_x 分成 10 格，每格 2 公分。

| 名稱 | 格子 | cup_x | 程式裡的 zone |
| :-- | :-- | :-- | :-- |
| 近杯 | 0、1、2 | 0.83–0.89 m（格 2 含右端） | `inner` |
| 過渡帶（不出題） | — | 0.89–0.91 m | `bridge` |
| 遠杯 | 3–9 | 0.91–1.05 m（格 9 含右端） | `outer` |

原本的訓練（`A1000h`、`AL1000h`）杯子在 0.83–1.05 m 均勻抽，近杯、過渡帶、遠杯都會出現。

### 2.2 兩組

| 名稱 | 照哪一個做 | 唯一的改變 |
| :-- | :-- | :-- |
| `Ao1000h_s1..5` | `A1000h`（`results/study6/highwall_train/run_s6h_train.py`）：牆高 4–20 公分、1,000,000 步、10 萬步後殘差一直開 | 訓練時 cup_x 只在 0.91–1.05 m 均勻抽 |
| `ALo1000h_s1..5` | `AL1000h`（`results/study6/joint_whengate/run_s6wg_train.py` arm L）：隊友的 DCP-LCB beta 0.5 訓練閘門（SAC target critic、mu − 0.5 sigma > 0，沒過的有 20% 機會照樣開，10 萬步前用原本的漸進規則） | 同上 |

- 種子 1–5，環境種子同模型種子，其他超參數全部和對應的舊模型一樣。
- 怎麼做：`run_s6rc_train.py` 在記憶體裡把 `f5b_env.F5B["cup_x"]` 從 (0.83, 1.05) 改成 (0.91, 1.05)。凍結的訓練程式拿的是同一個
  dict，`make_env_f5b` 每次建 reset 都讀它，`config.yaml` 會記下來。沒有任何舊檔案被改。`ALo` 用 `run_s6wg_train.patch(smoke, "L")`，
  只把它的名稱規則和輸出資料夾換成新的；訓練閘門本身完全沒動。
- `config.yaml` 多一個 `cup_far_train` 鍵，`code_sha256` 多兩個檔（`run_s6rc_train.py`、這份設計）。CPU 測試逐鍵比對 config：
  和 `A1000h` / `AL1000h` 只差名稱、路徑、這兩個檔的 hash、`training_conditions.f5b.cup_x` 和 `cup_far_train`。
- 訓練中每 5 萬步的 dev 評估照舊用 `f5b_dev_n120`（10 格都有，36 題近杯、84 題遠杯），只拿來看曲線，不用來挑檢查點。
- 評估用的檢查點固定是 1,000k 那一個（第一個 >= 1,000,000 步的檔）。
- 輸出 `runs/study6/rlood_cup/train/<名稱>/`。

### 2.3 Smoke

`Ao1000h_s0`、`ALo1000h_s0` 各 10,240 步（凍結的 smoke 規則；`ALo` 在 5,120 步交棒），輸出 `runs/study6/rlood_cup/train_smoke/`。

### 2.4 健康檢查和停止規則

每個訓練跑完都跑 `check_s6rc_train.py`：

- `A1000h` 的全部檢查（凍結的 `check_s6a_train`、高牆 config、有出現高於 14 公分的牆、1,000k 檢查點）；`ALo` 另外加
  `AL1000h` 的訓練閘門檢查（`check_s6wg_train.gate_items` 和 `buffer_off_rows`，arm L）。
- 杯子位置：凍結的 `check_s4b3.resets` 在 cup_x 範圍 0.91–1.05 下跑：任何一次 reset 的杯子在範圍外就是硬失敗；
  reset 夠多時（>= 200）做 KS 檢定看是不是 U(0.91, 1.05)；過渡帶的期望比例從 1/11 改成 0（不准有任何一次落在過渡帶）。
  另外加兩項：`cup_far_config`（config 記的範圍是 [0.91, 1.05]）和 `cup_far_resets`（有 reset、近杯 0 次、過渡帶 0 次）。
- 任何一項失敗：驅動程式寫一行以 `; stop` 結尾然後停。不重試、不補跑、不丟模型。

## 3. 新的評估題目

### 3.1 內容

- 240 題 = 近杯 120 題（格 0、1、2 各 40 題）+ 遠杯 120 題（格 3 有 18 題，格 4–9 各 17 題）。
- 牆高在 4–14 公分均勻抽（VLA 示範資料是 8–10 公分的牆；原始模型在這個高度做得到近杯）。其他欄位（牆的位置、杯子離牆的距離、
  6 個關節的起始偏移）和 `f5b_dev_n120` 一樣的範圍。也就是說，範圍完全是凍結的 `freeze_s4b3.RANGES`，沒有改任何範圍。
- 種子 47003。已用過的條件種子：Study 4 的 15 個（41001–41004、43001、43002、43999、44001–44003、44999、45001–45003、45999）、
  Study 5 的 46001–46004、Study 6 的 47001（盲測集）、47002（18 公分固定牆）。CPU 測試另外掃過 repo 裡每一個有 `conditions`
  和 `seed` 的 JSON（盲測檔不開），47003 沒有出現過。

### 3.2 怎麼產生（和 Study 4 / Study 6 的條件檔同一套）

`make_items_s6rc.py`，凍結的模組一個都沒改：

1. `cands`（CPU）：凍結的 `make_conds_s4b3.generate`（透過 `conds_s6.doc`），每格 60 個候選，共 600 個（第 k 個候選在格 k mod 10）；
   凍結的 `reach_s4b3.run`（夾取點 IK，5 mm）；重疊檢查。
2. `settle`（GPU，約 1 分鐘）：凍結的 `settle_s4a.main`，600 個候選各放 30 步，杯子移動超過 5 mm 或提早結束就不能用；
   再跑凍結的 `check_settle_s4a.py` 做結構檢查。
3. `freeze`（CPU）：凍結的 `freeze_s4b3.load_set`，每格照編號順序取前 40 個「settle 可行且手搆得到」的候選（任何一格不夠 40 個
   就拒絕，什麼都不寫）；然後每格只留前面 TARGET 個（40、40、40、18、17、…、17）。結果和「凍結的 freeze 每格取 TARGET 個」完全
   一樣。再做一次重疊檢查，寫出 `conds/rlood_cup_n240.json`（唯讀 0o444）、`conds/rlood_cup_sha256.json`、
   `conds/rlood_cup_freeze_summary.json`。

重疊檢查（凍結的 `conds_s6.overlap_target`）比對：公開的 f5b 條件檔 `f5b_calib_n100`、`f5b_dev_n120`、`f5b_dev2_inner_n120`、
`f5b_probe_n240`（sha256 照 `conds_s6.OLD_SHA` 核對），和固定牆校正檔 `calib_dev_h140/160/180/200`（sha256 照它們的 index 核對），
以及新題目自己內部。停止規則：完全相同的題目、相同的 6 維關節偏移、相同的（牆位置、牆高）組合、或 10 個數字都在 1 mm / 1 mrad
以內的題目，只要有一對就停。4 個幾何數字都在 1 mm 以內（near_geometry）只記錄、不停。三個盲測檔不讀（s6_guard 擋住）；
18 公分固定牆的 240 題不讀，因為它的牆都是 18 公分，新題目最高 14 公分，不可能有任何一對在 1 mm 以內。

### 3.3 sha256

- 候選檔 `conds/candidates/f5b_rlood_cup_candidates.json`：`c06f34e9316138e01c9fee7fc2c3d1fae60a0213714123302c238e9bf1718f81`
  （在暫存資料夾跑兩次都一樣；`run_s6rc_items_shared.sh` 檢查它必須等於這個值）。
- 暫存資料夾跑出來的夾取點檢查：600 個候選全部手搆得到（workspace_ok 600/600）；同姿勢放杯（same_pose_ok，只記錄、不排除）
  格 0 是 36/60、格 1 是 52/60，其他格 60/60。重疊檢查：0 個完全相同、0 個 near_full、0 個 near_geometry。
- 最後的題目檔 `rlood_cup_n240.json` 的 sha256 要等 GPU settle 跑完、freeze 之後才知道（哪些候選被排除由 settle 決定）。
  `run_s6rc_items_shared.sh` 最後一行會印出來；審查者把它寫進本檔附錄 A，並把題目檔、index、freeze summary 一起 commit，
  然後才能跑評估（評估驅動程式要求這些檔 commit 且等於 HEAD）。

## 4. 評估

### 4.1 模式

每個模型用 1,000k 的檢查點、確定性動作（取平均）、每題跑 2 次（r1 環境種子 = k，r2 = 100 + k，和 `eval_s6j` 一樣）。
一個 Isaac 程序 = 一個模型的一次重複，裡面依序跑下面的模式：

| 模式 | 意思 | 用的程式 |
| :-- | :-- | :-- |
| `always_on` | 殘差每一步都加 | 凍結的 `JointGateM6`（`eval_s6j.py`） |
| `res_off` | 演員輸出的 5 個殘差數字換成 0；VLA 雜訊 w 不變 | `eval_s6ro.py` 的 `ZeroRes` |
| `lcb05` | 我們的評估閘門：10 個 online critic 的 A = Q(有殘差) − Q(殘差 0)，mean − 0.5 std（ddof 1）> 0 才加殘差 | 凍結的 `JointGateM6` |
| `native` | 只有閘門訓練的模型（`ALo`、`AL1000h`）：它自己的訓練規則，SAC target critic（從同一個檢查點載入），mu − 0.5 sigma（ddof 0）> 0，不加 20% 的隨機開 | `eval_s6wg.py` 的 `NativeM6`（arm L） |

組合方式：`eval_s6rc.py` 把 `eval_s6ro.gate_cls`（res_off）疊在 `eval_s6wg.gate_cls_for("L")`（native）或凍結的 `JointGateM6`
上面，`eval_s6j.run` 用 `eval_s6wg.sj_run()`（只把「只有 lcb05 可以關殘差」那一行放寬給 native）。always_on 和 lcb05 走的是凍結
的路徑，CPU 測試用真的檢查點確認逐位元相同。每個決策的紀錄（dec_log：lcb05 / native 有 a_mean、a_std、on）照舊寫，
`results/study6/gate_where/` 的 CPU 分析可以重跑。

### 4.2 模型

| 群組 | 模型 | 檢查點 | 模式 |
| :-- | :-- | :-- | :-- |
| `Ao` | `Ao1000h_s1..5`（新） | `CKPT_PINS_s6rc.json`（訓練完由 `pin_ckpts_s6rc.py` 寫，審查者 commit） | always_on、res_off、lcb05 |
| `ALo` | `ALo1000h_s1..5`（新） | 同上 | always_on、res_off、lcb05、native |
| `A` | `A1000h_s1..5`（對照，全範圍杯子） | `results/study6/highwall_eval/CKPT_PINS.json` 的 p1000k（18 公分評估用的那一個） | always_on、res_off、lcb05（決定 D1 見下） |
| `AL` | `AL1000h_s1..5`（對照，全範圍杯子） | `results/study6/joint_whengate/CKPT_PINS_s6wg_L.json` | always_on、res_off、lcb05、native（決定 D1） |
| `base` | 原始 VLA：雜訊 0、殘差 0 | 不載入檢查點 | 見 4.3 |

### 4.3 原始 VLA 的基準

用以前「第 0 步 / 原始模型」評估同一條路：`eval_s6t.run_part6a`，只放 `sft0` 這一個標籤（演員輸出層全是 0，所以 w = 0、殘差 = 0；
`run_part6a` 會檢查 `actions_00000000.npz` 的動作全是 0、執行的動作等於 VLA 的動作）。這和 18 公分固定牆評估裡 A 組的 `sft0` 是
同一段程式。2 次重複：`base_r1`（環境種子 1）、`base_r2`（環境種子 101）。

### 4.4 順序、Smoke、輸出

- 順序：題目（`run_s6rc_items_shared.sh`）→ 評估 smoke → 訓練 smoke → 訓練（每組一次驅動）→ 釘檢查點 → 評估
  （`run_s6rc_eval_shared.sh --group all`：base、Ao、ALo、A、AL）。base、A、AL 不需要新模型，題目凍結後就可以先跑
  （`--group base`、`--group A`、`--group AL`）。一次只跑一個 GPU 工作。
- 評估 smoke：`--group all --smoke` = base、A、AL 各 1 個（模型 1、r1），用 `calib_dev_h160.json` 的前 16 題（不碰新題目），
  三條路（base、沒閘門的組合、有閘門的組合）都會跑到；之後 `analyze_s6rc.py --smoke` 檢查結構。新模型訓練完也可以
  `--group Ao --smoke` / `--group ALo --smoke`。
- 輸出 `runs/study6/rlood_cup/eval/<模型>_r<r>/`、`base_r<r>/`；smoke 在 `runs/study6/rlood_cup/eval_smoke/`。
- 驅動程式最後跑 `analyze_s6rc.py`：全部 42 個 shard 都完成才寫 `runs/study6/rlood_cup/analysis_s6rc.json` 和
  `report_s6rc_fragment.md`（繁體中文），否則列出還缺的 shard。

## 5. 判讀規則（任何執行之前寫好）

單位 = 一個模型。一個模型在某一區的成功率 = 那一區的嚴格成功次數 / (那一區的題數 × 2 次重複)；近杯、遠杯各是 240 個 episode。
全部是描述性的數字，沒有做多重比較校正。

判讀用語：

- 兩組各 5 個獨立訓練：Welch 95% 區間；區間不含 0 → 「有差別（正）」/「有差別（負）」，否則「看不出差別」。
- 同一個模型的兩種模式：配對，95% t 區間（自由度 4）；區間不含 0 而且 5 個模型裡至少 4 個和平均同號 → 「有效果（正）」/
  「有效果（負）」，否則「看不出效果」。

規則（只有近杯下結論）：

1. 殘差會不會把 VLA 在 RL 沒看過的近杯弄壞？
   - 1a：近杯，`Ao` 殘差常開 − 原始 VLA。每個模型的成功率減掉原始 VLA 兩次重複合併的成功率（固定值），對這 5 個差做單樣本
     t 檢定（自由度 4；程式上就是對常數做配對），95% 區間不含 0 而且至少 4 個同號 → 「有差別（正/負）」，否則「看不出差別」。
     原始 VLA 自己的抽樣誤差沒有算進去（見限制）。
   - 1b：近杯，`Ao` 殘差常開 − `Ao` 殘差關掉（同模型配對）→ 「有效果 / 看不出效果」。
2. 閘門能不能保護？近杯：
   - 2a：`ALo` 自己的閘門（native）− `ALo` 殘差常開（配對）；
   - 2b：`Ao` 評估閘門 lcb05 − `Ao` 殘差常開（配對）；
   - 2c：`ALo` 評估閘門 lcb05 − `ALo` 殘差常開（配對）。
3. 沒練近杯的代價？近杯，殘差常開：
   - 3a：`Ao` − `A1000h`（Welch）；
   - 3b：`ALo` − `AL1000h`（Welch）。
4. 遠杯（在 RL 訓練範圍內）：1–3 的同樣比較，只列數字，不下結論。

其他全部只列數字：全部 240 題；每一格；每一組每個其他模式 − 殘差常開；每一組 − 原始 VLA；新模型 − 對照（兩邊都有的模式，
Welch）；評估時殘差真的有開的比例（lcb05、native，分近杯 / 遠杯）；訓練中的 dev 曲線（分近杯 36 題 / 遠杯 84 題）；訓練時
杯子位置的統計；失敗型態；成功率低於 5% 的模型。不丟模型、不補跑。

## 6. GPU 時間（估計）

用已經跑過的紀錄估：`AL1000h_s1` 訓練 4,794 秒（約 80 分鐘）；240 題一個模式約 248 秒（約 4.1 分鐘，`joint_whengate/eval`
的 status.json）；每個 shard 另外約 1 分鐘（Kit 複製、Isaac 啟動、等 15 秒）。

| 項目 | 估計 |
| :-- | :-- |
| 題目 settle | 約 1 分鐘（12/10 的 480 個候選 37 秒） |
| 訓練 smoke 2 個 | 約 30 分鐘 |
| 評估 smoke（base、A、AL 各 16 題） | 約 10 分鐘 |
| 訓練 10 個 × 約 82 分鐘 | 約 13.7 小時（每組一次驅動，各約 6.9 小時） |
| 評估 base 2 個 shard | 約 10 分鐘 |
| 評估 Ao 10 個 shard × 3 模式 | 約 2.2 小時 |
| 評估 ALo 10 個 shard × 4 模式 | 約 2.9 小時 |
| 評估 A 10 個 shard × 3 模式 | 約 2.2 小時 |
| 評估 AL 10 個 shard × 4 模式 | 約 2.9 小時 |
| **評估合計（完整）** | **約 10.4 小時** |

### 審查者要決定 D1：評估超過 8 小時

完整的評估約 10.4 小時，超過 8 小時。審查者 2026-12-17 決定採用 D1-a（對照組是審查者自己加的，只評估；第 3 條規則只用到殘差常開）：

- **D1-a（採用）**：對照組 `A`、`AL` 只跑殘差常開（`run_s6rc_eval_shared.sh --on-only`），2 次重複不變。第 3 條規則只用到對照組的
  殘差常開，所以判讀規則完全不受影響；少掉的是對照組的 res_off / lcb05 / native（原本就只列數字）。評估合計約 7.0 小時
  （base 10 分 + Ao 2.2 小時 + ALo 2.9 小時 + A、AL 各約 50 分鐘）。
- D1-b：照完整跑，約 10.4 小時。
- （另一種是對照組只跑 1 次重複、全部模式，約 7.9 小時；這會讓第 3 條的對照組只有 120 個 episode，程式目前沒有做這個選項。）

## 7. 限制（報告必須寫）

- 新題目沒有給任何模型訓練或挑選用過，但它不是盲測集；這個實驗用它一次。
- 原始 VLA 的基準只有 2 次重複（近杯 240 個 episode），1a 把它當固定值，沒有把它的抽樣誤差算進去；報告會另外列出它的數字。
- 每組 5 個訓練。同一個種子在 `Ao` 和 `A1000h`（或 `ALo` 和 `AL1000h`）之間不是配對：杯子位置的抽法不同，第一步之後就不一樣了，
  所以第 3 條用 Welch。
- `A1000h`、`AL1000h` 是 12/12、12/15–16 訓練好的舊模型，在別的程序裡訓練；這次只在新題目上重新評估。
- 遠杯有 7 格、近杯 3 格，所以近杯每格 40 題、遠杯每格約 17 題；遠杯格 3 多 1 題（18 題），是為了湊滿 120 題，選最靠近過渡帶的那一格。
- 「近杯」是 RL 訓練時沒看過的杯子位置，但近杯和遠杯其他條件（牆、關節偏移）的分布一樣；RL 看過同樣的牆。
- `ALo` 的訓練閘門和 `native` 讀的是 SAC target critic；評估閘門 lcb05 讀 online critic。critic 看得到模擬器的特權資訊（真實的牆
  位置和高度），閘門只是模擬器裡的診斷。
- 基底 SmolVLA 只看過 8–10 公分的牆，沒有重新訓練。

## 8. 檔案

- `DESIGN_rlood_cup_20261217.md`（本檔）
- `make_items_s6rc.py`：題目 `cands | freeze | settle --kit K`，`load_items()` 給評估用
- `run_s6rc_items_shared.sh`：題目驅動（cands → settle → freeze），`[--dry-run DIR]`
- `run_s6rc_train.py`：訓練包裝（`Ao1000h_s<k>`、`ALo1000h_s<k>`，杯子範圍 0.91–1.05）
- `check_s6rc_train.py`：每個訓練後的健康檢查 → `<run>/check_s6rc_train.json`
- `run_s6rc_train_shared.sh`：訓練驅動，`--arm o|Lo [--seeds 1,2,3,4,5] [--smoke] [--dry-run DIR]`
- `pin_ckpts_s6rc.py`：→ `CKPT_PINS_s6rc.json`
- `eval_s6rc.py`：一個評估 shard，`--group base|Ao|ALo|A|AL --seed k --rep r [--on-only] [--smoke] --kit K`
- `run_s6rc_eval_shared.sh`：評估驅動，`--group base|Ao|ALo|A|AL|all [--on-only] [--smoke] [--dry-run DIR]`
- `analyze_s6rc.py`：`[--smoke]` → `runs/study6/rlood_cup/analysis_s6rc.json`、`report_s6rc_fragment.md`
- `test_s6rc.py`、`test_s6rc_output.txt`：CPU 測試

## 附錄 A：題目檔 sha256（freeze 之後由審查者填）

- `conds/rlood_cup_n240.json`：`1d0443ca54f6f1f9c3a4d89fc5e356e03d763c8e7b319845a1ac3817bb71d851`（2026-12-17 10:56 由 `run_s6rc_items_shared.sh` 產生；settle 0/600 不可行；每格 40、40、40、18、17×6）
