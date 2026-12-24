# Study 6 s6rq（10 cm 牆，RL 只訓練遠杯）：我們這台的 seed 1–2

2026-12-20 整理。資料：`runs/study6/rlood_cup_h10/eval/` 的 14 份結果（6 個模型 × 2 次重複 + 原始 VLA 2 次）。

設定：240 題（近杯 120、遠杯 120，牆高固定 10 cm，`rlood_h10_n240.json`，seed 47004），每題 2 次（環境 seed 1、101），
檢查點 p1000k（`CKPT_PINS_s6rq.json`），actor 取確定性輸出，嚴格成功，每回合 592 步。
Near = 近杯（RL 訓練沒看過），Far = 遠杯（RL 訓練範圍內），All = 全部 240 題。每格 = 成功數 / 題數 × 2 次重複。
Residual-on = 評估時殘差打開的決策比例（回合還在跑的決策）。

## 1. 和隊友表格相同的格式（每個模型自己的設定）

| Training policy / evaluation mode | Seed | Near | Far | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| Base VLA / Residual OFF | — | 50.8% | 4.6% | 27.7% | 0.0% |
| Progressive `Aq` / Always | 1 | 60.4% | 74.2% | 67.3% | 100.0% |
| Progressive `Aq` / Always | 2 | 42.9% | 57.5% | 50.2% | 100.0% |
| DCP-LCB `ALq` / Native | 1 | 73.3% | 77.5% | 75.4% | 43.4% |
| DCP-LCB `ALq` / Native | 2 | 65.8% | 58.8% | 62.3% | 48.3% |
| QADV-floor `AFq` / Native | 1 | 50.0% | 67.5% | 58.8% | 85.4% |
| QADV-floor `AFq` / Native | 2 | 28.3% | 65.8% | 47.1% | 83.3% |

## 2. 每個模型的四種評估模式

- Always：殘差一直開。
- Native：模型自己的訓練閘門（Aq 沒有閘門，所以沒有這一列）。
- lcb05：評估時才加的閘門（LCB 0.5）。
- Residual OFF：同一個模型把殘差關掉。

### Progressive `Aq`

| Training policy / evaluation mode | Seed | Near | Far | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| Progressive `Aq` / Always | 1 | 60.4% | 74.2% | 67.3% | 100.0% |
| Progressive `Aq` / lcb05 | 1 | 82.1% | 60.4% | 71.2% | 48.6% |
| Progressive `Aq` / Residual OFF | 1 | 65.0% | 1.7% | 33.3% | 0.0% |
| Progressive `Aq` / Always | 2 | 42.9% | 57.5% | 50.2% | 100.0% |
| Progressive `Aq` / lcb05 | 2 | 57.1% | 37.1% | 47.1% | 39.1% |
| Progressive `Aq` / Residual OFF | 2 | 51.7% | 3.8% | 27.7% | 0.0% |

### DCP-LCB `ALq`

| Training policy / evaluation mode | Seed | Near | Far | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| DCP-LCB `ALq` / Always | 1 | 56.7% | 74.2% | 65.4% | 100.0% |
| DCP-LCB `ALq` / Native | 1 | 73.3% | 77.5% | 75.4% | 43.4% |
| DCP-LCB `ALq` / lcb05 | 1 | 75.8% | 74.2% | 75.0% | 40.6% |
| DCP-LCB `ALq` / Residual OFF | 1 | 56.7% | 3.8% | 30.2% | 0.0% |
| DCP-LCB `ALq` / Always | 2 | 36.7% | 47.1% | 41.9% | 100.0% |
| DCP-LCB `ALq` / Native | 2 | 65.8% | 58.8% | 62.3% | 48.3% |
| DCP-LCB `ALq` / lcb05 | 2 | 62.1% | 59.6% | 60.8% | 48.5% |
| DCP-LCB `ALq` / Residual OFF | 2 | 45.8% | 2.1% | 24.0% | 0.0% |

### QADV-floor `AFq`

| Training policy / evaluation mode | Seed | Near | Far | All | Residual-on |
|---|---:|---:|---:|---:|---:|
| QADV-floor `AFq` / Always | 1 | 46.7% | 69.6% | 58.1% | 100.0% |
| QADV-floor `AFq` / Native | 1 | 50.0% | 67.5% | 58.8% | 85.4% |
| QADV-floor `AFq` / lcb05 | 1 | 58.3% | 50.0% | 54.2% | 42.0% |
| QADV-floor `AFq` / Residual OFF | 1 | 26.2% | 0.4% | 13.3% | 0.0% |
| QADV-floor `AFq` / Always | 2 | 22.1% | 56.2% | 39.2% | 100.0% |
| QADV-floor `AFq` / Native | 2 | 28.3% | 65.8% | 47.1% | 83.3% |
| QADV-floor `AFq` / lcb05 | 2 | 52.5% | 49.2% | 50.8% | 47.6% |
| QADV-floor `AFq` / Residual OFF | 2 | 16.2% | 0.8% | 8.5% | 0.0% |

## 3. 注意

- 這是暫定的整理，只有 seed 1–2。設計寫好的判讀（1a–3b）要等隊友的 seed 3–5 原始結果，由固定的 `analyze_s6rq.py` 對 32 份結果跑一次。
- 每個方法只有 2 個模型，模型之間差很多（例如 Aq always：seed 1 近杯 60.4%，seed 2 近杯 42.9%），不能只看這兩個下結論。
- 原始 VLA 只有 2 次重複（近杯 240 回合）。隊友那台的原始 VLA：近杯 53.8%、遠杯 1.7%、全部 27.7%。
- 本表用固定的程式讀取與檢查每份結果（`analyze_s6rq.read_shard` / `analyze_s6rc.check_base_shard`），只是暫時讓檢查點清單接受只有 seed 1–2。