# 研究四關卡 2 授權（2026-12-03）

使用者在 session 4acc6f3a 對話紀錄第 17420 行貼上的訊息（2026-12-03 22:07:00；整則都是貼上的文字，沒有另外的話），下面一字不改照抄。
照抄部分（第一個 `---8<---` 與第二個 `---8<---` 之間，不含前後換行）的 UTF-8 sha256：`349ecb9931fb62d0c838752f70ebabd5eb40de0e0b15e2943bafe94a5be9e705`。

---8<---
我已確認關卡 1 階段 1B-v3 達標並接受 Antigravity 回覆（決定 1–3 接受）。

現在正式授權進入【研究四關卡 2：兩階段＋評論家暖身＋濾波器＋底座直上對照（僅程式碼實作、單元測試與短冒煙送審，禁止啟動任何正式 3-seed GPU 訓練）】。

請嚴格遵守以下經雙審查者定案的範圍與規格（不可改動凍結的 src/、configs/、results/study3/、results/study4/gate1b*，且全程禁止開啟 f5b_test_n240.json）：

1. 五組主實驗設計（正式階段將跑 3 seeds: s1/s2/s3，開發集固定使用 f5b_dev_n120.json；關卡 2 先完成全部程式與冒煙）：
   - Arm A：聯合訓練 0.6M（既有 RES_a020，37 維，漸進 eps 100k，warmup_decisions=2000）。
   - Stage 1：純 DSRL 0.3M（32 維，warmup_decisions=2000）；凍結點預先寫死為 300k 終點，不挑選。
   - Arm B：從凍結 Stage 1（300k 決定性 w*(s)）接 5 維動作殘差 0.3M（scale=1.5, r=a_r/1.5, alpha_res=0.20, target_entropy=-2.5, log_std_init=-1.0, warmup_decisions=2000，局部步數 100k 漸進 eps）。
   - Shared Warmup（供 Arm C / D 共用）：從同一個凍結 Stage 1 接 5 維殘差，在 [0, 50k)（精確 50,176 步評估格點，計入 0.3M 總預算）做 Critic-only 暖身：
     * 探索採「以回合為單位 50% 全程 r=0、50% 從凍結初始 actor 取樣」。
     * 緩衝區 valid() >= batch(256) 後開始只做 critic_step（actor 與 log_alpha 嚴格零更新；TD target 用標準凍結 actor 取樣、不改公式）。
     * 於 50,176 步存檔前，在新子類中 flush 最後一個 chunk 的 new_rows 做完 critic-only 更新並歸零（不改凍結 dsrl.py），寫出完整模型＋緩衝區共用存檔點，並驗證 step 0 與 50,176 的決定性評估與凍結 Stage 1 一致。
   - Arm C（無濾波對照）：從共用 50k 存檔點（含完整 buffer 與 sac.gen）唯讀分叉至獨立 run_dir，續跑至 300k（+250k），解凍 actor/alpha，不再套用隨機 eps（全程執行殘差，on=True），無濾波器。
   - Arm D（評論家濾波）：從同一個共用 50k 存檔點唯讀分叉至獨立 run_dir，續跑至 300k（+250k），解凍 actor/alpha，不再套用隨機 eps；每步以線上 self.critic（no_grad）計算 10 個 critic 的成對優勢 A_i = Q_i(s, a_r) - Q_i(s, 0) 與均值 A_mean：
     * 獨立 filter_rng（不得消耗 sac.gen）以預先登記的 p_force=0.10 強制放行；否則 A_mean > 0 才放行；拒絕時執行 r=0 且 buffer 存 a_r=0。
     * TD target 的 a' 絕不套 filter；評估期一律開殘差、零 critic 呼叫。
     * 分內圈／橋帶／外圈記錄通過／拒絕／強制放行率、A_mean 分位數、成對 SNR |mean(A_i)|/std(A_i)、未成對 |mean(A_i)|/std(Q_i(s,a_r))、集成同意率 frac(A_i>0)、影子決定性均值 μ(s) 通過率，並於評估期分區記 ‖μ(s)‖（不呼 critic）。
   - Arm E（底座直上殘差對照）：固定 w=0（直接使用 checkpoints/sft_locked），接與 Arm B 完全相同的 5 維殘差設定（warmup_decisions=2000，局部 100k 漸進 eps），跑 0.6M（同時對應 300k 等殘差預算對比 B 與 600k 等總預算對比 A/B/C/D）。

2. 必備自動化驗證與短冒煙（全寫在 results/study4/gate2/ 下）：
   - 單元測試涵蓋：凍結 Stage 1 同輸入逐位元一致、Stage 2 局部步數 eps(0→100k)、Critic 輸入完整性、暖身期 actor/alpha 逐位元組不變且 critic 有變、flush new_rows 與載入時歸零斷言、固定 buffer / stub env 驗證同存檔分叉兩次前 N 步更新一致、filter_rng 不影響 sac.gen、評估期零 critic 呼叫、TD target 不套 filter。
   - 短 GPU 冒煙（使用縮小的 W 如 4,096 步、總步數 10,240 步，10 格冒煙集）須實際走完「Stage 1 → 暖身存檔 → 唯讀載入分叉 C 與 D」全鏈路，記錄暖身期「純 actor 取樣回合的內圈成功率」，並產出全組 config_diff 與 prerun_numeric_check。
   - 預先登記分析腳本（含主要終點：dev 末 3 點外圈合計＋內圈不劣於 step 0 底座護欄、Arm E 主次對照定義、Arm D 退化情形判讀規則、以及按 seed 區塊執行順序 Stage1→Warmup→C→D→B→A→E）。

完成後請立即停止（不要啟動任何正式 3-seed 訓練），將完整程式碼、測試紀錄、短冒煙與設計文件打包送交 `/tmp/claude_agy_handoff/inbox/` 供審查。
---8<---
