# Path F — 原文引用（quotes）

所有引用为逐字引文。本地 txt 行号指 `/dat/projects/rl/grpo/literature/*.txt`（由 PDF 抽取，断行已合并）；外部论文标注 URL 与章节。

---

## 1. Dr. GRPO — arXiv:2503.20783（`literature/2503.20783.txt:562–570`）

> "**Question-level difficulty bias**: This is caused by dividing the centered outcome reward by std({R(q, o1), . . . , R(q, oG)}). Questions with lower standard deviations (e.g., those that are too easy or too hard, with the outcome rewards being almost all 1 or 0) are given higher weights during policy updates. While advantage normalization is a common trick in RL (Andrychowicz et al., 2021), it is typically computed across an entire batch. In contrast, question-level normalization results in varying weights in the objective for different questions, leading to a difficulty bias in optimization."

判定贡献：**定性**（"varying weights in the objective for different questions"）。没有 κ_q、没有 E[1/s]、没有固定点、没有抵消、没有量级分析。

---

## 2. Why GRPO Needs Normalization — arXiv:2601.23135

### 2.1 global std 只是三/四个对照算法之一（`literature/2601.23135.txt:529–534`）

> "We compare four update rules that share the same rollouts, the same per-prompt mean baseline and the same optimizer: (1) per-prompt std (standard GRPO), which divides by the within-prompt reward std; (2) **global std, which divides by the mini-batch-wide std, so that all prompts in a batch share one scaling factor**; (3) REINFORCE, with mean subtraction only; and, at 7B scale, (4) IS-GRPO …"

注意：这里的 global std 用**当前 mini-batch** 的 std（含当前群组），因此不是本文 §4 要求的"与当前群组独立"的 s_glob；差别正是本文定理成立与否的关键。

### 2.2 定理对象（`literature/2601.23135.txt:361–480`）

> "Theorem 3.1 (Convergence rate of REINFORCE per question) … Theorem 3.2 (Convergence rate of GRPO **per question**) … Theorem 3.4 (Convergence of **REINFORCE** without orthogonality) … Theorem 3.5 (Convergence of **IS-GRPO** without orthogonality) …"

没有 global-std 的定理。global std 只出现在 Table 1/3、Fig. 2/3 与 §4.2。

### 2.3 作者的实证结论与本文相反（摘要，arXiv abs 页）

> "At 1.5B scale, **per-prompt normalization outperforms both unnormalized and globally normalized baselines**, with gains that emerge in a middle phase of training where per-prompt variances become heterogeneous."

### 2.4 作者自己声明有限 G 的自归一化不在其理论范围内（`literature/2601.23135.txt:487–492`）

> "Practical GRPO differs on every one of these points: gradients are estimated from G = 8 rollouts per prompt, the optimizer is AdamW, and **each prompt's standard deviation is itself estimated from the same eight samples**. We therefore do not expect the constants in Theorems 3.1, 3.2, 3.4 and 3.5 to transfer literally."

判定贡献：这是 claim 2 的最近算法先例（算法层面），但**无定理**；并且它给出的正是"per-prompt 更好"的相反实证。它明确承认 finite-G 自归一化没有理论——这恰好是本文 claim 1 的 gap。

---

## 3. Your Group-Relative Advantage Is Biased — arXiv:2601.08521（`literature/2601.08521.txt:153–166`）

> "Theorem 1. Given a prompt xt ∼ D, let yt,i ∼ πθt(· | xt) denote a sampled response with reward rt,i. Suppose G ≥ 2, and condition on the event S = {1 ≤ R ≤ G − 1}. Then, for any i ∈ [G], we have: E[Ât,i | S] < At,i, if pt < 0.5; E[Ât,i | S] > At,i, if pt > 0.5; E[Ât,i | S] = At,i, if and only if pt = 0.5."

其中 `At,i = rt,i − pt`（式 4，**advantage 值**，不是梯度）。

判定贡献：偏差针对 **advantage 数值**，不是 **gradient 重加权**；且条件在非退化事件 S 上。与本文的 κ_q/pooled drift 是不同量。

---

## 4. TIC-GRPO — arXiv:2508.02833（`literature/tic.txt:193–201`）

> "The original GRPO formulation (Shao et al., 2024) applies a group-relative normalization, Ac(sT) = (r(sT) − µc)/(σc + δ), which has been noted to potentially introduce additional bias (Liu et al., 2025c; Chu et al., 2025; Dai et al., 2025). The latest version of GRPO (Liu et al., 2025a) removes this step, and we therefore adopt the **non-normalized variant**."

判定贡献：TIC 主动回避了 std 归一化，因此不可能覆盖 claim 1/2。其界为（Theorem 4.3 附近）

> `1/(N) Σ E‖∇J‖² ≤ O(T log|V|/√N) + O(T log|V|/|G|)`

即偏差地板按**梯度平方**计为 O(1/G²)——这正是本文"no 1/G² floor"的对照对象。

---

## 5. GMC-GRPO — arXiv:2610.01896（`literature/2610.01896.txt:33–39`）

> "Under local policy overlap, the delay-dependent term decreases as G^(−2/5) after tuning the step size, where G is the group size. For fixed behavior and current policies, **the bias introduced by group rescaling** also vanishes as G → ∞, whereas the bias from trajectory-wise clipping can persist."

判定贡献：这里的 "group rescaling" 是重要性比率的 group mass cap（式 9），**不是** std 归一化；不覆盖任何一条。

---

## 6. U-statistic — arXiv:2603.01162（`literature/ustat.txt:461–465, 517`）

> "we focus on analyzing Algorithm 1 for building intuition, it simplifies the standard production-level implementation in three aspects: (i) **it omits the reward normalization used in GRPO**; (ii) it does not incorporate the importance sampling … (iii) it excludes the KL …"

> "Section A of the Supplementary Material extends the aforementioned analyses to accommodate (i) reward standardization; …"

同一文献给出 claim 2 所需的既有事实（`ustat.txt:471` 脚注）：

> "This is equivalent to using the full group mean as the baseline, up to a rescaling of the learning rate by a factor of G/(G−1)."

判定贡献：主文不含 std 归一化；(G−1)/G 缩放是已知常识，因此 claim 2 的"drift = 常数 × ∇J"在文献里只差"把常数换成 1/s_glob"。

---

## 7. REINFORCE++ — arXiv:2501.03262（**claim 2 的最大撞车**）

### 7.1 算法（摘要）

> "these methods typically rely on *prompt-level (local)* advantage normalization, which suffers from inaccurate advantage estimation, a tendency to overfit, and, as we show, is a **theoretically biased estimator**. To solve these challenges, we introduce REINFORCE++, a critic-free framework centered on **Global Advantage Normalization**. By normalizing advantages across the entire global batch rather than small, prompt-specific groups, our method provides a more stable and theoretically sound, *effectively unbiased* estimate (whose bias vanishes as batch size increases)."

### 7.2 偏差定理（附录 A.1，Theorem 1）

> "Theorem 1. For any finite N ≥ 2, the advantage estimator Ai is biased: E[Ai | ϵi] ≠ ϵi."

证明的关键一步（与本文定理 2.2 的 κ_q 同构）：

> "𝔼[Ai | ϵi] = (1 − 1/N) ϵi · g(ϵi) = (1 − 1/N) ϵi · 𝔼[1/D | ϵi]."

### 7.3 为何用全局归一化（附录 A.2）

> "We observe that as N → ∞, the denominator of the estimator converges to the constant σ, and the bias in the numerator vanishes. … As N_global → ∞, the sample statistics μb and σb converge to true constants, making the estimator **effectively unbiased**."

判定贡献：**算法已经存在**（2025-01，ADS 记 345+ 引用，alphaXiv 记 562 引用），偏差分析已存在，"全局尺度使其渐近无偏"的论证已存在。**没有**有限步收敛定理，**没有** (1−1/G)(1/s)∇J 的精确 drift 恒等式，**没有**分离例子。且其全局 std 取自当前 batch（非独立），严格说不是本文定理的对象。

---

## 8. Group-Standard-Deviation Identity — arXiv:2607.00152（**claim 1 的 mechanism 已公开**）

### 8.1 单 prompt 精确有限 G 恒等式（Theorem 1）

> "The per-prompt GRPO update is, exactly, g = (1/G)Σ_i Â_i s_i = σ (s̄₊ − s̄₋), σ = √(k(G−k))/G, independently of any baseline, and g = 0 when k ∈ {0, G}."

### 8.2 多 prompt 聚合隐式目标（§6）

> "By (6), as G → ∞ the per-prompt GRPO gradient tends to √(p(1−p)), the gradient of 2 arcsin√p; Dr. GRPO tends to p(1−p), the gradient of p. … **GRPO ascends E_x[2 arcsin √p_x], while Dr. GRPO ascends the raw success rate E_x[p_x].**"

以及

> "The single operation 'divide by σ' does not merely rescale a step; **it changes the implicit objective**."

判定贡献：**这是 claim 1 的关键先验**。"per-prompt std ⇒ 聚合目标是 E_q[2asin√p_q] 而不是 E_q[p_q]"已经白纸黑字写出（并归因于 Thrampoulidis et al.）。本文的"精确抵消"是该聚合目标在镜像对上的一个特例，见 path-F.md §2.3。

---

## 9. Thrampoulidis et al. — arXiv:2510.23049（TMLR 03/2026）

> "As a corollary, when K=1, we show GRPO is (up to clipping) effectively RLOO applied to the surrogate reward F(ρθ) = 2 arcsin(√ρθ), a variance-stabilizing transformation of the 0/1 reward."

> "Note that the surrogate reward is maximized when the Pass@K reward equals 1, and is actually strictly monotone, so **both the original and surrogate objectives share the same optimal solution, though the arcsin surrogate reward could lead to a different optimization path.**"

判定贡献：population 版"隐式目标 = Σ_q 2asin√p_q"的**原始出处**。注意末句：作者认为 surrogate 与原目标**最优解相同**（因为逐坐标单调），因此他们认为这不是"错误目标"，只是"不同路径"。本文的镜像反例说明：在**共享参数 + 多 prompt 聚合**下，"逐坐标单调"不足以保证漂移非零——这恰好是本文可以主张的增量，而不是"提出了新的目标函数"。

---

## 10. Advantage Scale Calibration Imbalance — arXiv:2609.19164（**重加权事实已命名**）

摘要：

> "We propose an advantage-scale three-way calibration interface: the same within-group scale denominator simultaneously determines the reward-branch strength, **prompt-level batch weight**, and the effective KL calibration …"

图 1 说明：

> "For sub-resolution jitter qn, GRPO restores x = O(σq) to O(1), but **1/σq has no uniform bound and reweights prompts in a fixed batch**."

式 (4)：

> "g_q^GRPO = (1/s_q) g⁰_{R,q} − β g_{KL,q} = (1/s_q)(g⁰_{R,q} − β s_q g_{KL,q})."

§Theory Summary：

> "…the prompt's weight inside the batch. **Standard-deviation normalization is therefore not ordinary preprocessing.**"

判定贡献：与本文 (1/s_glob 或 κ_q) 同构的**逐 prompt 重加权公式已发表**，并把"prompt-level batch weight"作为三项失效模式之一；还实测 top-25% prompt 占 >60% reward-branch 质量。**但没有**"两项精确相消、drift ≡ 0"的反例，也没有固定点集陈述。

---

## 11. Spurious Advantage Hidden in GRPO — arXiv:2609.04063

> "We propose SIGNBALANCE, whose magnitude is composition-free: it keeps the verifier sign, **uses a global scale**, and restores zero-mean balance via a stop-gradient per-class rescaling."

判定贡献：又一处"global scale advantage"作为已发表设计（2026-09）。说明 global scale 在算法层面不具新颖性。

---

## 12. ICLR 2026 投稿 — OpenReview `hm8b9CQQQY`

标题/作者/摘要已核实（OpenReview forum 页快照，经 websearch 命中）；**PDF 正文未核实**（`openreview.net/pdf`、`api2.openreview.net`、`r.jina.ai` 代理均被 challenge 拦截）。

> "On Computation and Generalization of Group Relative Policy Optimization"
> Yizhou Wang, Yun Fu — ICLR 2026 Conference, Submission Number 12896, 18 Sept 2025 (modified: 11 Feb 2026)

> "We close this gap by providing the **first unified theory of GRPO** that simultaneously addresses generalization and optimization in the original, practitioner-used formulation and over multiple outer iterations. On the generalization side, we derive sequential (multi-iteration) PAC-Bayes–Bernstein bounds under Markov mixing … a TRPO-style return bridge … On the optimization side, we establish **non-PL stationarity guarantees for SGDM and AdamW (both Õ(1/√K))** and provide complementary PL-based rates, with variance controlled by t_mix/(G√K). Together with interactive information-theoretic lower bounds …"

判定贡献：与本文两个新结果**无内容重叠**（不涉及 prompt 级归一化重加权，也不涉及 global std）。唯一冲突是"first unified theory"这一**定位**措辞。

---

## 13. DGPO / MathForge — arXiv:2601.20614（ICLR 2026）**一般化的最强先验**

std 归一化的总更新幅度（Theorem 1）：

> "Theorem 1 (Update Magnitude for a Single Question using GRAE). Given a single question q and its corresponding responses {o_i}, each query-response pair receives a binary accuracy reward r_i ∈ {0,1}, and p represents the accuracy rate … the total update magnitude without clipping for the single question q when using GRAE satisfies: Σ_i |Â_{GR,i}| = Σ_i |(r_i − mean)/(std)| = 2G√(p(1−p)), where p = (1/G)Σ_i r_i."

> "This total update magnitude varies with respect to the accuracy rate p, reaching its maximum when p = 0.5 …"

MAD 版本（Theorem 2）：

> "Theorem 2 (Update Magnitude for a Single Question using DGAE). Given a single question q and its corresponding responses {o_i}, each query-response pair receives a reward r_i. Then, the total update magnitude without clipping for the single question q when using DGAE satisfies: Σ_i |Â_{DG,i}| = Σ_i |(r_i − mean)/((1/G)Σ_i|r_i − mean|)| = **G**."

> "Crucially, Theorem 2 removes the binary reward constraint (r_i ∈ {0,1}) in Theorem 1, rendering it suitable for a wide array of policy optimization scenarios."

判定贡献：**"归一化使 per-question 更新幅度与 reward 幅度脱钩"已有闭式定理**，而且第二个定理就是换成一个非 std 的 admissible dispersion（MAD）。镜像对两 prompt 的 $p$ 相同 ⇒ 幅度相同、方向相反 ⇒ 抵消。这是一般化定理最容易被归约的地方。

---

## 14. STAR-GRPO — arXiv:2609.36900

尺度不变性被明写：

> "For the same quality vector r = (0, …, 0, M), **ordinary GRPO has one advantage √(G−1) and G−1 advantages −1/√(G−1), independently of M > 0**."

"common-scale cancellation" 被点名成要修的病：

> "The factor w̄_b carries the group's absolute reliability to the policy update, **closing the common-scale cancellation** present when only w_i/ν_b is used."

共享尺度（= global scale 的又一例）：

> "STAR therefore assigns one robust location μ_b to each prompt and **one scale v to the minibatch**."

其定理为逐点幅度控制，**不是**收敛率：

> "Theorem 5.1 (Magnitude control and centering). … (1/G)Σ_i (A^{STAR}_{b,i})² ≤ w̄_b², |A^{STAR}_{b,i}| ≤ w_{b,i}."

判定贡献：尺度不变性 + "抵消" 已被点名；且它已经在用共享尺度做修复。没有有限步收敛定理。

---

## 15. GA-GRPO — arXiv:2610.06861（GRPO 文献里唯一的 matching lower bound）

> "We close this gap with *Guidance-Augmented GRPO* (GA-GRPO), a unified theoretical framework that casts external guidance as a stochastic guidance operator … analyses the resulting policy-gradient estimator as a biased on-policy estimator whose bias is bounded by the total-variation guidance divergence δ_G … we prove that GA-GRPO converges at rate O(1/√T) to an O(δ√T)-neighbourhood of the GRPO stationary point, derive the closed-form MSE-optimal guidance weight … and prove a **matching minimax lower bound**."

判定贡献：下界存在，但**对象是外部 guidance 的 TV 偏差 δ_G**，不是 per-prompt 归一化的平滑参数；没有 Ση 步长预算，也没有 δ vs δ² 的标度。**不覆盖** claim 3。（正文未逐页核对，见 path-F2.md §6。）

---

## 16. Gradient gap / step-size thresholds — arXiv:2510.08539

> "we derive a sharp step-size threshold based on the magnitude of the Gradient Gap: below it, learning converges, whereas above it, performance collapses … showing that, **with a fixed learning rate, the success rate can stagnate strictly below 100%**."

判定贡献：也是一种"停滞"结果，但机制是**步长过大导致崩塌**，不是归一化缺陷；没有 $\Omega(1/\delta)$ 标度，也没有"任何步长序列的预算下界"。

---

## 17. Impossibility of unbiased + length-invariant — arXiv:2607.23364

> "we establish an impossibility theorem: under the standard outcome reward + GRPO setting, no length-based weighting scheme can simultaneously achieve … (P1) Gradient unbiasedness … (P2) Length invariance … We characterize the complete tradeoff spectrum via the parametric family f_α(L) = L^{α−1}, where α = 0 recovers GRPO, α = 1 recovers Dr. GRPO."

判定贡献：与本文**同一种修辞**（单参数族 + 临界值 + 不可能性），但轴是**长度**。可作为"写作范式"的先例；不覆盖本文任何一条。
