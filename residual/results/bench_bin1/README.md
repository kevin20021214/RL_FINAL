# bench_bin1：SO-101 Bench 單物件放進 bin，BC SmolVLA + critic-gated residual RL

先在 SO-101 Bench 的 3,629 集模擬示範上 BC 一個 SmolVLA 並凍結，再用 `When-gate` 的 critic gate 訓練殘差。gate、SAC、buffer、訓練迴圈的檔案都沒有改，
差異只在這個資料夾（環境、單位、特徵、評估迴圈）。

## 執行順序（都在 `residual/` 下）

```bash
G=<nvidia-smi GPU>; SIM="scripts/gpu_isolate.sh $G scripts/env_sim.sh python results/bench_bin1"
$SIM/sim_check.py settle runs/bench_bin1/check     # 量物件靜止姿勢；看過數字後把 settled.json 複製到這個資料夾
$SIM/sim_check.py replay runs/bench_bin1/check     # 重播 16 集示範：多數要成功；cmp_*.jpg 左邊示範、右邊模擬
$SIM/sim_check.py speed  runs/bench_bin1/check     # 速度與記憶體
setsid nohup python3 results/bench_bin1/run_queue.py --gpus $G --phases bc,base,smoke,seed1 > runs/bench_bin1/queue.out 2>&1 &
scripts/env_sim.sh python results/bench_bin1/report.py                                                 # tables.md、figs/
```

`seed1` 之後由 `go_nogo.py` 判定，沒過就停；通過才有 `go.json`，`--phases rest`（種子 2–5）才跑得起來。加 `--dry` 只列出工作和狀態。

## 檔案

| File | Purpose |
|---|---|
| `bin1_common.py`, `bin1_units.py`, `bin1_conds.py` | paths, 16 objects, timing; unit conversion; placement sets |
| `bin1_env.py`, `bin1_stages.py` | 16-env environment on the benchmark's scene and termination functions; critic state and stages |
| `bin1_patch.py`, `bin1_vla_server.py`, `bin1_features.py` | connect the unmodified When-gate trainer to this task |
| `train_bc.sh`, `train_bc.py`, `select_base.py`, `fit_features.py` | BC, choice of the frozen base, attention-pool fit |
| `run_bin1.py` | base evaluation, RL training, final evaluation |
| `run_queue.py`, `go_nogo.py`, `summary.py`, `report.py` | queue, check after seed 1, tables and figures |
| `sim_check.py`, `export_demos.py` | simulator checks, demonstrations for the replay |
| `test_*_cpu.py` | CPU tests (no GPU, no simulator) |
| `port62.patch` | benchmark commit 470e09e2 ported to Isaac Sim 6.2 / Isaac Lab 3.0 |

## 和官方評估不同的地方

- Isaac Sim 6.2，不是 5.1；一個場景同時跑 16 個 env。
- 跳過開頭 1.5 秒的靜止，直接從靜止後的狀態開始；policy 可用的步數相同（855 步）。
- 只有 16 種見過的物件、單物件 bin，不是官方的 15 格分數。
- critic 讀模擬器真值，gate 是機制診斷，不能直接用在真機。
