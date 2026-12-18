# s6rq：10 cm 牆、RL 只練遠杯（給隊友的執行說明）

這份說明給隊友用。請用你的電腦跑 s6rq 實驗的一部分，然後把結果傳回來。

所有指令都在 `residual/` 資料夾裡執行（下面寫成 `<repo>/residual`）。

## 1. 這個實驗在問什麼

- 牆高固定 10 cm。訓練跟評估都用 10 cm。示範資料的牆是 8-10 cm。
- RL 訓練只放遠的杯子（cup_x 0.91-1.05 m）。
- 評估用 240 題：近杯 120 題（RL 沒看過），遠杯 120 題。
- 問題 1：只練遠杯的 RL，會不會弄壞 VLA 原本的近杯能力？
- 問題 2：critic gate 能不能保住近杯能力？

模型有三組，每組 5 個模型（seed 1-5）：

| 組 | 模型名稱 | 訓練方法 |
| :-- | :-- | :-- |
| `Aq` | `Aq1000h_s<k>` | 聯合模型（DSRL noise + residual），progressive 規則，100,000 步後 residual 一直開 |
| `ALq` | `ALq1000h_s<k>` | 同上，訓練時加你的 DCP-LCB gate（beta 0.5） |
| `AFq` | `AFq1000h_s<k>` | 同上，訓練時加你的 QADV-floor gate |

你的兩個 gate 已經移植到我們的聯合模型裡。評估時每個模型跑幾種模式：`always_on`、`res_off`、`lcb05`（我們的評估 gate），ALq 跟 AFq 另外跑 `native`（自己的 gate）。

每個模型訓練 1,000,000 步。讀結果的規則在跑之前就寫好了。細節請看：

- `DESIGN_rlood_cup_h10_20261218.md`（設計、讀結果的規則，第 5 節）
- `AMENDMENT_1_order_20261218.md`（順序：訓練一個模型，評估它，再訓練下一個）
- `AMENDMENT_2_split_20261218.md`（兩台電腦怎麼分工）
- `AMENDMENT_3_smoke_seed_20261218.md`（你的電腦上，評估 smoke 用 seed 3 的模型）

## 2. 分工

| 電腦 | 訓練 | 評估 |
| :-- | :-- | :-- |
| 我們這台 | Aq、ALq、AFq 的 seed 1-2（6 個模型） | 這 6 個模型，加 base VLA（`base_r1`、`base_r2`） |
| 你的電腦 | Aq、ALq、AFq 的 seed 3-5（9 個模型） | 這 9 個模型，加 base VLA 2 個 shard（只用來比對兩台電腦） |

我們這台現在在跑 Aq s1、Aq s2，之後跑 ALq s1、s2，再跑 AFq s1、s2。每個模型訓練完就先評估。

最後的分析在我們這台跑一次，用全部 32 個 shard。base 用我們這台的結果。你的 base 只用來比對兩台電腦。

## 3. 環境需求

| 需要的東西 | 怎麼給程式 |
| :-- | :-- |
| conda env `env_isaaclab`（Isaac Sim 5.1.0、Isaac Lab v2.2.1） | `scripts/env_sim.sh` 會 `conda activate env_isaaclab` |
| conda env `lerobot_so101`（LeRobot 0.6.0） | 設定 `PY` 為這個 env 的 python |
| `conda` 指令 | 放在 `PATH` 裡，或設定 `CONDA_BIN` 為 conda 所在的資料夾 |
| SmolVLA 的 SFT checkpoint（9 個檔案，約 865 MB） | 放在 `residual/checkpoints/sft_locked/`。我們另外傳給你 |
| SmolVLM2 的 Hugging Face cache | 設定 `T1RL_HF_HOME`。不設定時用 `RL_FINAL/cache/hf` |
| SO-101 的 URDF `so101_new_calib.urdf` | 設定 `SO101_URDF` 為檔案的絕對路徑 |
| Isaac Nucleus（機器人 USD） | Isaac Lab 自己讀 `ISAAC_NUCLEUS_DIR` |
| GPU | 一次只跑一個工作。一個工作最多用約 11.4 GiB。driver 等到有 14,000 MiB 空的才開始 |

Note：桌子跟杯子的 USD 在 RL_FINAL 根目錄的 `assets/`。`residual/assets` 跟 `residual/fixtures` 是指向根目錄的 symlink，不用另外放檔案。

程式會檢查下面兩個檔案的 sha256。數值不對時程式會停：

- `checkpoints/sft_locked/` 的 9 個檔案：數值在 `configs/frozen_sha256.json`。
- URDF：`3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c`。

## 4. 準備（只做一次）

1. Clone RL_FINAL，切到這個 branch。

   ```bash
   git clone <RL_FINAL 的網址> RL_FINAL
   cd RL_FINAL
   git checkout study6-rlood-h10
   ```

   Note：請用一般的 clone。程式要求 `residual/` 就在 repo 根目錄下面。

2. 進入 `residual/`。

   ```bash
   cd residual
   ```

3. 把我們傳給你的壓縮檔解壓縮到 `residual/`。

   壓縮檔是 `s6rq_sft_locked_and_urdf.tar.gz`（約 690 MB），裡面有兩樣東西：

   | 壓縮檔裡的路徑 | 是什麼 | 解壓縮後的位置 |
   | :-- | :-- | :-- |
   | `checkpoints/sft_locked/`（9 個檔案 + `SHA256SUMS`） | SmolVLA 的 SFT checkpoint | `residual/checkpoints/sft_locked/` |
   | `so101_new_calib.urdf` | SO-101 的 URDF | `residual/so101_new_calib.urdf` |

   先檢查壓縮檔沒有傳壞。

   ```bash
   sha256sum s6rq_sft_locked_and_urdf.tar.gz
   ```

   結果：`9d5731a3b5da099f9f80a4e1e468bba21d542bb071a1f11de341c74cbe3c5c07`。

   在 `residual/` 裡解壓縮。

   ```bash
   tar -xzf <壓縮檔的路徑>/s6rq_sft_locked_and_urdf.tar.gz
   ls checkpoints/sft_locked so101_new_calib.urdf
   ```

   結果：`checkpoints/sft_locked/` 有 `model.safetensors` 等檔案，`so101_new_calib.urdf` 在 `residual/` 底下。

   Note：第 7 步的 `SO101_URDF` 請設成這個檔案的絕對路徑：`export SO101_URDF=$(pwd)/so101_new_calib.urdf`（在 `residual/` 裡執行）。

4. 檢查 SFT checkpoint 的 sha256。

   ```bash
   python3 -c 'import json,hashlib; d=json.load(open("configs/frozen_sha256.json")); print(all(hashlib.sha256(open(k,"rb").read()).hexdigest()==v for k,v in d.items() if k.startswith("checkpoints/sft_locked/")))'
   ```

   結果：印出 `True`。

5. 把兩個評估題目檔設成唯讀。程式只接受 0o444 的題目檔，git 不會保留這個權限。

   ```bash
   chmod 444 results/study6/rlood_cup_h10/conds/rlood_h10_n240.json results/study6/fixed_wall/conds/calib_dev_h160.json
   ```

6. 做空的 Isaac Kit cache 資料夾。每個工作開始前，driver 會複製一份。

   ```bash
   mkdir -p cache/kit/cache cache/kit/data
   ```

7. 設定環境變數。每開一個新的 shell 都要設定。

   ```bash
   export PY=<conda 路徑>/envs/lerobot_so101/bin/python
   export SO101_URDF=<URDF 的絕對路徑>
   export T1RL_HF_HOME=<SmolVLM2 的 HF cache 資料夾>
   export OMNI_KIT_ACCEPT_EULA=YES
   export CONDA_BIN=<conda 指令所在的資料夾>   # conda 已經在 PATH 裡時不用設定
   ```

8. 確認 training 的設定可以產生（CPU，不用 GPU）。

   ```bash
   CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY results/study6/rlood_cup_h10/run_s6rq_train.py \
       --name Aq1000h_s3 --run_dir runs/study6/rlood_cup_h10/train/Aq1000h_s3 --kit cache/kit_x \
       --config_only /tmp/Aq1000h_s3.yaml
   ```

   結果：exit code 0，`/tmp/Aq1000h_s3.yaml` 裡有 `wall10_train: true`。

Caution：不要修改這個 branch 裡的任何程式、設計檔或題目檔。driver 會比對 git HEAD。檔案跟 HEAD 不同時，driver 會拒絕執行。

## 5. 執行步驟

規則：

- 一次只跑一個 GPU 工作。
- 用 `setsid nohup` 啟動 driver，關掉 terminal 也會繼續跑。
- driver 最後一行以 `; stop` 結尾，表示出問題了。不要重跑。請看第 8 節。
- 時間是我們 GPU（RTX 5090）上的估計：一次訓練約 75-80 分鐘。一個評估 shard：Aq 約 13 分鐘，ALq、AFq 約 17.5 分鐘，base 約 4.5 分鐘。

先做輸出資料夾：

```bash
mkdir -p runs/study6/rlood_cup_h10/train_smoke runs/study6/rlood_cup_h10/train \
         runs/study6/rlood_cup_h10/eval_smoke runs/study6/rlood_cup_h10/eval
```

### 5.1 Base VLA 的評估（約 15 分鐘）

1. 跑 base 的 smoke。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_eval_one.sh --group base --smoke \
       >> runs/study6/rlood_cup_h10/eval_smoke/run_s6rq_eval_one_smoke.log 2>&1 < /dev/null &
   ```

   結果：log 最後一行是 `S6RQ eval-one smoke complete: ...`。

2. 跑 base 的 2 個 shard。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_eval_one.sh --group base \
       >> runs/study6/rlood_cup_h10/eval/run_s6rq_eval_one.log 2>&1 < /dev/null &
   ```

   結果：log 最後一行是 `S6RQ eval-one complete: group base, ...; analysis waits (30 of 32 shards missing)`。

### 5.2 訓練的 smoke（3 個，約 45 分鐘）

對 `q`、`Lq`、`Fq` 各做一次。一次只跑一個。

1. 跑 Aq 的訓練 smoke。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_train_shared.sh --arm q --smoke \
       >> runs/study6/rlood_cup_h10/train_smoke/run_s6rq_train_smoke.log 2>&1 < /dev/null &
   ```

   結果：log 最後一行是 `S6RQ train smoke complete: arm q, 1 run, 0 skipped; ...`。

2. 第 1 步完成後，用 `--arm Lq --smoke` 再跑一次。

3. 第 2 步完成後，用 `--arm Fq --smoke` 再跑一次。

### 5.3 每個模型的循環（9 次）

順序：Aq s3、Aq s4、Aq s5，然後 ALq s3、s4、s5，然後 AFq s3、s4、s5。

arm、group 跟模型名稱的對應：

| `--arm` | `--group` | 模型名稱 |
| :-- | :-- | :-- |
| `q` | `Aq` | `Aq1000h_s<k>` |
| `Lq` | `ALq` | `ALq1000h_s<k>` |
| `Fq` | `AFq` | `AFq1000h_s<k>` |

下面用 Aq s3 當例子。其他模型請換掉 arm、group 跟 seed。

1. 訓練一個模型。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_train_shared.sh --arm q --seeds 3 \
       >> runs/study6/rlood_cup_h10/train/run_s6rq_train_q.log 2>&1 < /dev/null &
   ```

   結果：log 最後一行是 `S6RQ train complete: arm q, seeds 3, 1 run, 0 skipped`。driver 在訓練後自動跑健康檢查（`check_s6rq_train.py`）。檢查沒過時，最後一行以 `; stop` 結尾。

2. Pin 這個模型的 1,000k checkpoint（CPU）。

   ```bash
   CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY results/study6/rlood_cup_h10/pin_one_s6rq.py --group Aq --seed 3
   ```

   結果：印出 `pin_one_s6rq: Aq1000h_s3 pinned ...`。

3. 在你本機的 branch 上 commit pin 檔。評估的 driver 只接受已經 commit 的 pin 檔。不用 push。

   ```bash
   git add results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json
   git commit -m "s6rq: pin Aq1000h_s3"
   ```

4. 如果這是這一組的第一個模型（Aq s3、ALq s3、AFq s3），先跑這一組的評估 smoke。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group Aq --smoke --smoke-seed 3 \
       >> runs/study6/rlood_cup_h10/eval_smoke/run_s6rq_eval_one_smoke.log 2>&1 < /dev/null &
   ```

   結果：log 最後一行是 `S6RQ eval-one smoke complete: ...`。

   Note：模型的評估請用 `run_s6rq_eval_tm.sh`，不要用 `run_s6rq_eval_one.sh`。你的電腦沒有 seed 1 的模型，所以 smoke 改用你這一組的第一個模型（seed 3）。說明在 `AMENDMENT_3_smoke_seed_20261218.md`。base 的評估（5.1 節）照舊用 `run_s6rq_eval_one.sh`。

5. 評估這個模型：2 個 repeat，這一組的全部模式。每次都要加 `--smoke-seed 3`。

   ```bash
   setsid nohup bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group Aq --seeds 3 --smoke-seed 3 \
       >> runs/study6/rlood_cup_h10/eval/run_s6rq_eval_one.log 2>&1 < /dev/null &
   ```

   Note：沒有加 `--smoke-seed 3` 時，driver 會找 seed 1 的 smoke，然後拒絕執行。

   結果：log 最後一行是 `S6RQ eval-one complete: group Aq, seeds 3 (...); analysis waits (N of 32 shards missing)`。在你的電腦上分析一定會等。這是正常的。

6. 訓練下一個模型（回到第 1 步）。

全部時間（估計）：9 次訓練約 12 小時。評估 18 個 shard 約 4.8 小時。smoke 跟 base 約 1.3 小時。合計約 18 小時。

## 6. 不能做的事

- 不要改任何設定、題目、seed、步數或程式。
- 不要重訓、重跑或丟掉失敗的模型。請回報。
- 不要用評估題目調任何東西，也不要用它挑 checkpoint。
- 不要開任何 blind test set。這個 branch 裡沒有，也不要從別處拿。
- 不要執行 `run_s6rq_items_shared.sh`。題目已經做好了。
- 不要同時跑兩個 GPU 工作。

Note：`test_s6rq*.py` 是我們電腦上的 CPU 測試。它們需要我們電腦上的其他檔案，在你的電腦上會失敗。不用跑。

## 7. 要傳回來的東西

全部完成後（或我們要求時），在 `<repo>/residual` 執行下面的指令。

1. 列出已經 pin 的 checkpoint。

   ```bash
   $PY -c 'import json; [print(c[0]["ckpt_rel"]) for c in json.load(open("results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json"))["ckpts"].values()]' > pinned_ckpts.txt
   ```

2. 打包 run 資料夾（不含 checkpoint）、pin 檔跟 GPU ledger。

   ```bash
   tar -czf s6rq_teammate_runs.tar.gz --exclude='ckpt' \
       runs/study6/rlood_cup_h10 results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json results/study6/gpu_ledger_s6.jsonl
   ```

   這個檔案包含：每個訓練的 `config.yaml`、`status.json`、`check_s6rq_train.json`、`logs/`；全部的 `eval/<model>_r<r>/` 跟 `eval/base_r<r>/` 資料夾；smoke 資料夾；driver 的 log 跟 `smi.log`。

3. 打包 pin 的 checkpoint（每個模型一個檔案）。

   ```bash
   tar -czf s6rq_teammate_ckpts.tar.gz -T pinned_ckpts.txt
   ```

4. 記下電腦的資訊。

   ```bash
   { nvidia-smi; git -C .. rev-parse HEAD; git -C .. log --oneline -12; \
     conda run -n env_isaaclab pip show isaacsim isaaclab 2>/dev/null | grep -E '^(Name|Version)'; } > s6rq_teammate_machine.txt
   ```

5. 把 `s6rq_teammate_runs.tar.gz`、`s6rq_teammate_ckpts.tar.gz` 跟 `s6rq_teammate_machine.txt` 傳給我們。

Note：每個工作會在 `cache/` 留一份 Kit cache 的複製。磁碟不夠時，可以刪掉已經完成的工作的 `cache/kit_s6rq_*`。

## 8. 出問題時

1. 停止。不要重跑，不要改程式。
2. 把下面的東西傳給我們：
   - driver 的 log 最後 50 行（`runs/study6/rlood_cup_h10/*/run_s6rq_*.log`）。
   - 那個工作的 `.out` 檔（`runs/study6/rlood_cup_h10/*/logs/<工作名稱>.out`）。
   - 那個工作的 run 資料夾裡的 `status.json`、`check_s6rq_train.json`（有的話）、`logs/vla_server.log`。
   - 第 7 節第 4 步的電腦資訊。

Note：如果 Isaac Sim 在建立環境時卡住，請回報。你在 `When-gate` branch 加的 Isaac 修正（例如 `T1RL_INIT_NO_RENDERER_WAIT_IDLE`）不在這個 branch 裡。
