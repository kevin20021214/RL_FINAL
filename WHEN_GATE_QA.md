# When-to-Add Residual RL：實驗質疑與答辯整理

2026-12-15

這份文件整理目前 When-to-Add Residual RL 實驗可能面對的提問、建議回答、實驗證據與 claim
boundary。正式結果與完整 protocol 見 [`RESULTS.md`](RESULTS.md)。

## 核心定位

我們研究的不是「固定在第幾秒或哪個 task stage 介入」，而是：

$$
g^*(s_t,r_t)
=
\mathbb I\left[
Q^\pi(s_t,r_t)-Q^\pi(s_t,\mathbf 0)>\lambda
\right].
$$

也就是：在目前 state $s_t$ 下，Residual actor 提出的 $r_t$，相較於完全不介入，是否能帶來大於介入
成本 $\lambda$ 的增量價值。

這個最佳 gate 本來就會依賴 base policy、Residual policy、RL backbone、reward 與任務。目前要驗證的是：

> 根據 residual 的預測價值選擇性介入，是否比 always-on residual 更合理？

---

## Q1. 現在真正的 bottleneck 在哪裡？

### Residual RL 的普遍 bottleneck

Residual RL 的優勢是不用從頭學完整 policy，而是在既有 base policy 周圍學局部修正：

$$
a_t=a_t^{\mathrm{base}}+\alpha r_t.
$$

但這也帶來一個根本限制：

> Residual policy 只能修正 base policy 帶它到的 states，而且只能使用 residual action space 所允許的修正。

因此 Residual RL 普遍有以下幾個 bottlenecks：

1. **Base-policy recoverability**

   如果 base policy 完全沒有進入可恢復區域，或已經造成不可逆失敗，小幅 residual 很難救回來。Residual RL
   通常適合修正「接近正確但不夠精準」的 policy，而不是替代完全不會做任務的 policy。

2. **Residual representation and capacity**

   必須決定 residual 要修正 joint angle、joint velocity、end-effector target、latent action，還是整個 action
   chunk；也必須選擇 scale、temporal horizon 與作用的 joints。表示方式太小無法修正，太大則容易破壞 base
   policy，甚至退化成重新學一個完整 policy。

3. **Credit assignment and learning signal**

   Task success通常是 delayed／sparse signal，但 residual需要知道某一個局部 correction 是否真的改善後續結果。
   Base policy本來就能完成部分軌跡時，Residual actor收到的有效 improvement signal可能更少。

4. **Base–residual interference**

   Base policy在某些 states已經是正確的，residual卻不一定為零。Always-on residual可能覆蓋原本正確的
   behavior、造成震盪，或讓 policy在不需要修正的區域也重新學習。

5. **Exploration, safety, and data cost**

   Residual仍然需要真正執行 action才能知道結果。在真機上，錯誤 correction可能造成碰撞、掉落、能耗與機構
   磨損；因此不能只依賴大量無限制 exploration。

6. **Distribution dependence**

   Residual actor只在 base policy與過去 residual共同到達的 states上學習。Initial conditions、base checkpoint、
   reward與RL backbone改變後，學到的 correction及其有效範圍也可能改變。

可以把這些問題整理成三個核心設計問題：

| 問題 | 內容 |
|---|---|
| **What to add?** | Residual修正哪個 action space、幅度多大、作用多久？ |
| **When to add?** | 哪些 states／proposals值得介入，哪些時候應保留base behavior？ |
| **How to learn it?** | 如何取得足夠而安全的exploration、credit與counterfactual evidence？ |

### 本研究選擇隔離的 bottleneck

目前實驗先固定：

- 5-D joint residual representation。
- Residual scale $\alpha=0.20$ rad。
- 16-step correction horizon。
- SAC backbone、reward與base SmolVLA。

在這些條件下，只研究 **When to add residual**。這不是因為 timing 是 Residual RL 唯一的瓶頸，而是因為
always-on 是常見但很強的預設：

> 它假設每個 state 都需要修正，而且 Residual actor 每次提出的 correction 都值得執行。

即使存在一個完美 oracle，仍然需要決定 proposed residual 的增量價值是否大於介入成本：

$$
g^*(s_t,r_t)
=
\mathbb I\left[
J(s_t,r_t)-J(s_t,\mathbf 0)>\lambda
\right].
$$

所以「when」本身是 Residual RL 的一般問題。

### 為什麼值得研究 timing？

- 它決定 residual是否會破壞 base policy原本正確的區段。
- 它控制真機 intervention、安全、能耗與磨損成本。
- Training gate會改變 state visitation與replay distribution，因此影響最後學到的Residual actor，不只是
  deployment-time filtering。
- 它能測試 Residual RL 的提升究竟來自「更好的 correction」，還是單純在所有 states加入更大的控制自由度。

### Critic gate 是次級實作挑戰

當我們用 learned critic估計 $J(s_t,r_t)-J(s_t,\mathbf0)$ 時，會額外遇到 critic calibration與
selective-data feedback loop：被拒絕的 residual不會被執行，critic也較難取得修正判斷所需的資料。Delayed
handoff、target critic與coverage floor可以用來處理這個 estimator／training問題。

### Task-level claim boundary

對較遠或高牆的 hard conditions，主要限制可能仍是 base-policy coverage、residual capacity、episode horizon或
task feasibility。Hard training中最遠兩個 distance cells仍全部失敗，顯示 gate無法解決所有
capability／reachability問題。

因此較準確的說法是：

> Residual RL 的根本瓶頸是如何在保留 base competency 的同時，學到有效、有限且安全的 correction；本研究
> 隔離其中的 intervention timing，並用 critic gate 作為一個可測試的實作。

---

## Q2. 為什麼要在意 intervention timing？

### Always-on 隱含的假設

Always-on Residual RL 等同假設：

> Residual actor 在每一個 decision 都比 base policy 更值得信任。

但 pretrained BC／VLA policy 已能處理部分 states。在這些地方繼續加 residual 可能：

- 將正確軌跡推離。
- 在 contact／release 階段引入不必要的震盪。
- 增加真機安全、能耗與機構磨損成本。
- 讓 Residual actor 必須學習大量其實不需要修改的 actions。
- 改變 state visitation 和 replay distribution。

### 目前的實驗證據

Original environment、1M steps × 5 paired seeds：

| Method | Final success | Native residual-on |
|---|---:|---:|
| Progressive always-on baseline | 78.5% ± 4.8% | 100.0% |
| QADV-floor | **84.8% ± 4.1%** | 79.7% ± 2.6% |
| DCP-LCB0.5 | 81.8% ± 6.5% | **44.7% ± 5.4%** |

這表示至少在目前設定下：

- 不需要每次都執行 residual。
- QADV-floor 用較少 intervention 得到最高 observed mean success。
- DCP-LCB0.5 將 intervention 降到約 45%，同時維持具競爭力的成功率。

因此 timing 控制的是 success–intervention trade-off，而不是單純增加一個 inference filter。

---

## Q3. Timing 方法高度依賴 RL backbone；換一個 backbone，適合的 timing 可能就不同？

### 建議回答

這項質疑成立，但它界定的是目前實驗的外部效度，不會推翻 controlled comparison。

目前實驗固定：

- SAC Residual actor。
- Critic architecture。
- Reward。
- Residual representation。
- Initial-condition distribution。
- Training budget 與 paired seeds。

主要改變的是 when gate。因此目前回答的是：

> 在固定的 SAC Residual RL backbone 下，intervention timing 是否會改變學習結果？

這是 controlled mechanism study，目標是先建立 internal validity，而不是主張 universal gate。

### 可能跨 backbone 共用的原則

1. 比較 residual 和 zero residual 的增量價值。
2. 不只看 state value，而要判斷目前 proposal 是否有益。
3. 對不確定的 benefit estimate 採保守決策。
4. Training 時保留 rejected-action coverage。
5. 分開 training gate 與 deployment gate。

具體 estimator 則可能隨 backbone 改變：

| RL backbone | 可能的 timing estimator |
|---|---|
| SAC／TD3 | Critic ensemble 的 $\Delta Q$／LCB |
| PPO | Advantage 或額外 value head |
| Model-based RL | Counterfactual model rollout |
| Offline RL | Conservative Q／behavior-support score |
| Learned gate policy | Binary gate head 或 option policy |

### 適當定位

> 我們提出的是 residual-benefit gating framework；目前的 DCP-LCB（Delayed, Coverage-Preserving
> Lower Confidence Bound）是它在 ensemble SAC 上的一個實作。

若要主張 backbone robustness，仍需要至少另一個 RL backbone 的 controlled replication。

---

## Q4. Gate 或許應該和 RL policy 包在一起，而不是獨立方法？

### 建議回答

是的，尤其是 **training gate**。Training gate、Residual actor 與 critic 是 coupled system：

```text
gate -> executed actions -> replay distribution
     -> critic -> actor proposals -> gate
```

Training gate 決定哪些 residual 真的被執行，因此會改變：

- State visitation。
- Replay action distribution。
- Critic supervision。
- 最後學到的 Residual actor。

### Cross-gate evidence

在相同 actor／critic row 內只切換 deployment gate：

- Progressive actor：Always 約 80.3%，post-hoc LCB 約 76.2%。
- DCP-LCB actor：Always 約 83.2%，matching LCB 約 85.5%，residual-on 約 45.1%。

這表示 deployment 時換 gate，不等同於用該 gate 重新訓練。Matching training/deployment gate 可能比
post-hoc plug-in 更合理。

### 方法定位

> DCP-LCB 不是單獨的 inference filter，而是一個 training package：progressive handoff、target-critic
> LCB、coverage floor 與 Residual SAC 共同構成訓練方法。

目前結果支持的是這個組合 treatment。早期 no-floor 結果還同時改變了 handoff 時間及 online／target
critic，不能單獨證明 coverage floor 的因果效果。

---

## Q5. 什麼時候應該介入？有哪些典型 cases？

目前 gate 使用 ensemble residual advantage：

$$
\Delta Q_{i,t}=Q_i^-(s_t,r_t)-Q_i^-(s_t,\mathbf 0),
$$

$$
\mu_t=\operatorname{mean}_i(\Delta Q_{i,t}),\qquad
\sigma_t=\operatorname{std}_i(\Delta Q_{i,t}).
$$

可用 predicted benefit 和 uncertainty 分成四種情況：

| Predicted benefit | Uncertainty | 建議行為 | 直觀案例 |
|---|---|---|---|
| $\mu_t>0$ | 低 | 執行 residual | Base trajectory 明顯偏離，residual 可修正 |
| $\mu_t<0$ | 低 | 不介入 | Base 已正確，residual 可能破壞原本軌跡 |
| $\mu_t>0$ | 高 | 由 LCB margin 決定 | 看起來可能有幫助，但 critics 沒有共識 |
| $\mu_t\le0$ | 高 | Evaluation 不介入；training 用 floor 探索 | 沒有正向證據，但仍需資料修正 critic |

DCP-LCB 使用：

$$
g_t=\mathbb I[\mu_t-\beta\sigma_t>0].
$$

其中 $\beta$ 越大，gate 越保守。

### 為什麼不能直接使用 high uncertainty？

早期 UNC-high no-floor 使用：

$$
g_t=\mathbb I[\sigma_t>0.05].
$$

它只問 critics 是否意見分歧，沒有要求 residual 的預測收益為正。實驗中，它將 final intervention 降至
33.3%，但 final success 相對 paired baseline 平均下降 10.0 pp。

因此：

> Critic 不確定不代表 residual 有益；uncertainty 應作為 benefit 的 penalty，而不是單獨的 intervention trigger。

### 可能具有 timing 特性的情境

以下是待驗證 hypotheses，不是目前已建立的結論：

- Base action 與目標方向不一致時。
- 接近 grasp、wall crossing、placement 等需要精細修正的階段。
- End-effector／cup 距離安全邊界較小時。
- Base policy 進入 demonstration coverage 較弱的 state 時。
- Residual magnitude 較大或接近 joint／collision constraints 時。
- Release 階段可能應較保守，以避免破壞已完成的 placement。

目前 critic 確實讀取 task stage 與 privileged physical state，但這不代表已證明 gate 主要依賴哪一項特徵。
還需要 intervention-characterization analysis。

---

## Q6. 「正確的介入時間」有 ground truth 嗎？

### 現有限制

真實軌跡在同一個 state 只能執行 residual 或 zero residual，因此沒有直接觀察到的 ground-truth timing label。

### Simulator counterfactual oracle

可以在 simulator 中近似建立 ground truth：

1. 儲存完全相同的 simulator state。
2. 分支 A 執行 proposed residual $r_t$。
3. 分支 B 執行 zero residual。
4. 之後使用相同 policy、相同 random seeds 繼續 rollout。
5. 比較兩個分支的 return、success 與 safety metrics。

定義：

$$
\Delta G_t^{\mathrm{oracle}}
=G_t(r_t)-G_t(\mathbf 0),
$$

$$
y_t^*
=\mathbb I[\Delta G_t^{\mathrm{oracle}}>\lambda].
$$

其中：

- $G_t(r_t)$：這一步執行 residual 後的後續 return。
- $G_t(\mathbf0)$：這一步不介入時的後續 return。
- $\lambda$：intervention cost。
- $y_t^*=1$：oracle 認為這次 intervention 值得。

### 可評估的 gate metrics

- Precision：gate 執行的 residual 中，有多少真的有益。
- Recall：有益 residual 中，有多少被 gate 執行。
- False positive：不該介入卻介入。
- False negative：該介入卻被阻擋。
- Gate regret：

$$
\max(0,\Delta G_t^{\mathrm{oracle}})
-g_t\Delta G_t^{\mathrm{oracle}}.
$$

- 按 task stage、wall height、distance、contact state、base-policy error 與 residual magnitude 分層。

### 重要限制

Oracle timing 仍然是 policy-dependent。Residual actor、base policy 或 downstream policy 改變後，同一 state
的最佳 timing 也可能改變。它不是任務中永遠固定的絕對標籤。

---

## 最有決定力的後續實驗

### 1. Counterfactual timing characterization

從 Progressive、QADV-floor、DCP-LCB checkpoints 收集相同 states，分別執行 proposed residual 與 zero
residual，建立 oracle labels。報告 gate precision、recall、regret 和 calibration。

這會直接回答：

- Gate 擋掉的是 harmful 還是 useful residual？
- 不同 methods 的低 intervention 是因為更精準，還是單純更保守？

### 2. Stage／physical-condition analysis

將 oracle benefit、gate score與 intervention rate依下列條件分層：

- Approach／grasp／lift／over-wall／place／release。
- Wall clearance。
- Cup／end-effector distance。
- Contact state。
- Residual magnitude。
- Base-action error。

這會回答「值得介入的 timing 有哪些共同特性」。

### 3. Clean component ablation

在完全相同的 target-critic、100k handoff、1M × 5 setup 下，只改變：

- Coverage floor：$\rho\in\{0,0.1,0.2\}$。
- LCB coefficient：$\beta\in\{0,0.5,1.0\}$。
- Handoff：$H\in\{0,50k,100k\}$。

目前 $\beta$ ablation 已進行；舊 no-floor 結果不是乾淨的 floor-only ablation。

### 4. Backbone replication

在相同 environment、residual representation、seeds 與 evaluation protocol 下，使用另一個 RL backbone
重做 Progressive／QADV／LCB comparison。

這會區分：

- Backbone-specific performance。
- 跨 backbone 仍成立的 residual-benefit gating principle。

---

## 口頭答辯短版

> 我們不是主張存在一個跨任務、跨RL方法都通用的固定介入時刻。Residual是否值得執行，本來就取決於目前的
> base policy、residual proposal與後續policy。我們研究的是：能不能用residual相對zero residual的增量價值，
> 避免在不需要或有害的state介入。固定SAC backbone是為了先隔離timing的因果效果。結果顯示100%
> intervention不是必要的；QADV用約80% intervention得到最高observed mean success，LCB用約45%
> intervention仍保持具競爭力的表現。Cross-gate結果也顯示training gate會改變學到的policy，所以它比較像
> RL training package，而不是可以任意後處理的filter。下一步應使用simulator branching建立counterfactual
> oracle labels，才能回答gate究竟在哪些task stages和physical conditions下介入正確。

## 一句話版本

> 我們關心的不是固定時間點，而是 residual 在當下是否具有正的 counterfactual benefit；目前實驗先在固定
> SAC backbone下證明 selective intervention值得研究，再用 oracle branching和跨backbone實驗檢驗它何時有效、
> 為什麼有效，以及能否泛化。
