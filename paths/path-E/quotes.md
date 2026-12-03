# path-E / quotes.md — 定理与原文摘录

> 约定：
> - `[V]` = 原文 PDF 已下载到 `path-E/papers/`，引文从 PDF 抽取文本中逐字核过（仅修正 PDF 换行/断字）。
> - `[S]` = 二手核验（摘要页/权威综述/多源交叉），原文 PDF 未能抽取（Type3 字体或访问受限）。
> - 每条给出文件、页/节、公式或定理编号。
> 抽取命令见 `path-E/queries.md` 末尾。

---

## 1. GRPO 原始定义（2402.03300, Shao et al., DeepSeekMath）

文件：`literature/2402.03300.txt`（v3, 2024-04-27）。

**[V] 目标函数 Eq. (3)**（§4.1.1, p.13）：

$$
J_{GRPO}(\theta)=\mathbb E_{q\sim P(Q),\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}(O|q)}\Big[\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\Big(\tfrac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}\hat A_{i,t},\ \mathrm{clip}\big(\tfrac{\pi_\theta(\cdot)}{\pi_{\theta_{old}}(\cdot)},1-\epsilon,1+\epsilon\big)\hat A_{i,t}\Big)-\beta\,\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]\Big\}\Big]
$$

注意结构：**群平均在外层 $\frac1G\sum_i$，每个 response 内部再除以自身长度 $|o_i|$**。即 per-response length normalization 位于 group mean 之内，这是 length bias 的确切来源。

**[V] 原文**（§4.1.1, p.13）：

> "where $\epsilon$ and $\beta$ are hyper-parameters, and $\hat A_{i,t}$ is the advantage calculated based on relative rewards of the outputs inside each group only"

**[V] Outcome supervision 的 advantage 定义**（§4.1.2, p.14）：

> "Subsequently, these rewards are normalized by subtracting the group average and dividing by the group standard deviation. Outcome supervision provides the normalized reward at the end of each output $o_i$ and sets the advantages $\hat A_{i,t}$ of all tokens in the output as the normalized reward, i.e., $\hat A_{i,t}=\tilde r_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)}$"

所以：$\hat A_{i,t}$ 与 $t$ **无关**（token-uniform），std 是**组内**标准差，分母为 $\mathrm{std}(\mathbf r)$（DeepSeekMath 参考实现用有偏/无偏版未明说；论文写法是 $\mathrm{std}$，未加 $\delta$ 平滑）。

**[V] KL 估计器 Eq. (4)**（§4.1.1, p.14）：

$$
\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]=\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})}-\log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})}-1,\qquad\text{"guaranteed to be positive."}
$$

（Schulman 的 $k_3$ 估计器；注意期望为 $\mathrm{KL}$ 但**单样本非负、有偏**。）

**[V] 梯度形式 Eq. (20)**（Appendix A.1.6, p.29–30，$\pi_{\theta_{old}}=\pi_\theta$ 简化）：

$$
\nabla_\theta J_{GRPO}(\theta)=\mathbb E\Big[\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\big(\hat A_{i,t}+\beta(\tfrac{\pi_{ref}}{\pi_\theta}-1)\big)\nabla_\theta\log\pi_\theta(o_{i,t}|q,o_{i,<t})\Big]
$$

**[V] "Gradient Coefficient" Eq. (21)**（p.30）：$GC_{GRPO}=\hat A_{i,t}+\beta\big(\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})}-1\big)$.

> 注：Eq. (19)–(21) 里**没有** $\mathrm{clip}$，因为假定 $\pi_{\theta_{old}}=\pi_\theta$。原论文没有给出 clip 生效时目标函数的任何形式化性质。

---

## 2. GRPO 理论文献

### 2.1 TIC-GRPO（2508.02833v7, Pang, Luo, Jin）

文件：`literature/tic.txt`。

**[V] Assumption 4.1（唯一的假设，Lipschitz score）**（§4, p.6）：

> "There exists $L>0$ such that for all $(s_t,s_{t-1})\in\mathcal S_T\times\mathcal S_T$ and all $\theta,\theta'$, $\|\nabla\log P_\theta(s_t|s_{t-1})-\nabla\log P_{\theta'}(s_t|s_{t-1})\|\le L\|\theta-\theta'\|$."
>
> "…unlike Xiong et al. (2021); Liu et al. (2025b); Suk & Duan (2025), we do not impose boundedness of the score function itself."

**[V] Theorem 4.1 (Convergence of GRPO)**（p.6–7），步长 $\eta=\frac{1}{\sqrt N}\log|V|$：

$$
\mathbb E\Big[\frac1N\sum_{n=1}^{N-1}\sum_{k=0}^{K-1}\|\nabla J(\theta_{n,k})\|^2\Big]\le O\!\Big(\frac{T^{7/2}\log|V|}{\sqrt N}\cdot\frac1N\sum_{n=1}^{N-1}M_n^2\sigma^2_{\theta_{n,0}}\Big)+O\!\Big(\frac{T^2\log|V|}{|G|}\Big)
$$

其中（Eq. 12–13）

$$
M_n:=\max_{s_T\in S_T^{(n)}}\frac{1}{P_{\theta_{n,0}}(s_T|s_0)},\qquad
\sigma^2_{\theta_{n,0}}:=\mathbb E_{c}\,\mathbb E_{s_T}\big[(|s_T|-\mathbb E|s_T|)^2\big]
$$

是 **response 长度的方差**。

**[V] 作者对该界的自我解读**（p.6）：

> "The rate depends on two non-optimizable quantities, $M_n$ and $\sigma_{\theta_{n,0}}$. The $M_n$ term stems from the fact that the conventional clipping only truncates one side of the importance ratio (when the advantage is negative), leaving the other side uncontrolled; hence the variance can only be bounded via $M_n$. The $\sigma_{\theta_{n,0}}$ term is caused by variable response lengths under the same prompt, while GRPO applies per-response length normalization, inducing an additional fixed error. The last term $O(T^2\log|V|/|G|)$ is an intrinsic bias from using the within-group mean advantage (a surrogate value) … it becomes negligible for large $|G|$."

**[V] 首创性声明**（p.6）："This is the first rigorous convergence guarantee for GRPO."

**[V] 关键结构性论断**（Abstract）："the GRPO update rule estimates the policy gradient at the old policy rather than the current one; however, since the old policy is refreshed every few steps, the resulting discrepancy remains small and the induced bias is negligible in practice."

**[V] Theorem 4.2 (GRPO2)**（p.7）：仅改用 up-only clipping + 统一 $1/T$ 归一化，即得
$O\big(\frac{T^{5/2}\log|V|}{\sqrt N}\big)+O\big(\frac{T^2\log|V|}{|G|}\big)$ — 去掉了 $M_n,\sigma_{\theta}$ 依赖。

**[V] Theorem 4.3 (TIC-GRPO)**（p.7）：$O\big(\frac{T\log|V|}{\sqrt N}\big)+O\big(\frac{T\log|V|}{|G|}\big)$。

> 重要：三个定理的右端**都不随 $N\to\infty$ 消失**（除非 $|G|\to\infty$）。因此它们是"收敛到 $O(1/|G|)$ 邻域"，不是 a.s. 收敛到稳定点集。

### 2.2 U-statistic（2603.01162v3, Zhou, Ye, Xu, Zhu, Yang, Gong, Shi）

文件：`literature/ustat.txt`。

**[V] Meta-algorithm 的 LOO baseline Eq. (4)**（§3.2, p.10）：

$$
C_i^{(b,g)}=\bar Z^{(b,-g)}:=\frac{\sum_{k\ne g}Z^{(b,k)}}{G-1}
$$

**[V] 明确说明主定理不含 std / IS / KL / length**（§3.2, p.10）：

> "while we focus on analyzing Algorithm 1 for building intuition, it simplifies the standard production-level implementation in three aspects: (i) it omits the reward normalization used in GRPO; (ii) it does not incorporate the importance sampling strategy …; (iii) it excludes the Kullback–Leibler (KL) divergence penalty"

**[V] Theorem 2 (MSE conditional on the prompt)**（§4.1, p.12），仅需 Assumption 1（reward 有界）：

$$
\mathrm{MSE}(\hat g_{GRPO}(x;\theta))=\frac{\mathrm{trace}[\Sigma_{oracle}(x;\theta)]}{G}+O\!\Big(\frac{\mathbb E\|\nabla_\theta\log\pi_\theta(Y|x)\|^2}{G^2}\Big)
$$

**[V] Corollary 4 (Oracle property)**（p.13）：$\mathrm{MSE}_A(\hat g_{GRPO})=\mathrm{MSE}(\hat g_{oracle})$（去掉 $G$ 的高阶项后与 oracle 同）。

**[V] Corollary 5 (Optimality)**（p.13）：在 Assumption 1–2 下，GRPO 估计量在"baseline 只依赖 prompt $x$"的估计量类中 MSE 最小，且严格优于 vanilla。

**[V] Assumption 4 = Polyak–Łojasiewicz**（§4.2, p.15）；**[V] Lemma 6 / Theorem 7** 给出 suboptimality 界与 group size 标度律。

**[V] Lemma 11（含 std 时的渐近 U-statistic 表示）**（Appendix A, p.34）：

> "Suppose … $\mathrm{std}_X(Z):=\sqrt{\mathrm{Var}_{Z\sim\pi_{\theta_{old}}(\cdot|X)}(Z|X)}$ is bounded away from zero. Then $\hat g(x;\theta)$ converges in probability to a second-order U-statistic …"
>
> 核：$h=\frac12\big[\sum_t\mu_t^{(i)}W_t^{(i)}-\sum_t\mu_t^{(j)}W_t^{(j)}\big]\frac{Z^{(i)}-Z^{(j)}}{\mathrm{std}_x(Z)}+\frac{\kappa}{2}\big[\sum_t(\mu_t^{(i)}-1)W_t^{(i)}+\sum_t(\mu_t^{(j)}-1)W_t^{(j)}\big]$

**[V] 最关键的 bias 结论**（p.35，binary reward）：

> "when $Z$ is binary, $\mathrm{std}_x(Z)=V^{\pi_\theta}(X)[1-V^{\pi_\theta}(X)]$. Under the stated conditions, we can show that the ground-truth gradient … is precisely the derivative of $\tilde J(\theta)=\mathbb E\big[2\arcsin\sqrt{V^{\pi_\theta}(X)}\big]-\kappa\,\mathrm{KL}(\pi_\theta\|\pi_{ref})$."

> "according to (19), the policy parameter does not directly maximize the value function but rather an arcsin transformation of it."

**[V] 明确留下的 gap**（Appendix A, p.36）：

> "although we aim to match practical settings as closely as possible, two gaps remain: (i) the original GRPO uses length normalization, which further divides each advantage function $A^{(b,g)}$ by the length of $Y^{(g)}$, although this is not used in later variants such as Dr. GRPO and GPG; (ii) simple stochastic gradient descent algorithm is no longer used in practice … We leave these gaps for future research."

> **这两条正是我们的两个主结果。**

**[V] 引用的前驱**（p.36）："This relationship was identified by Davis and Recht [2025], who did not consider the use of minibatches or KL penalties. Nor did they establish parameter consistency."

### 2.3 GMC-GRPO（2610.01896v1, He, Jin, Luo, Zou, Liang）

文件：`literature/2610.01896.txt`。

**[V] Assumption 1–3**（p.4–5）：token-level Lipschitz score；token-level coverage $\pi_\theta(y_t|x,y_{<t})\ge1/C$；asynchronous sampling regularity（delay $\tau_n$）。

**[V] Definition 1 + Eq. (5)（weighted estimator class）**：

$$
g_n^w:=\frac1B\sum_b\frac1{TG}\sum_{i=1}^G w_n^{(b,i)}\rho_n^{(b,i)}\nabla\log\pi_{\theta_n}(y^{(b,i)}|x^{(b)})\hat A^{(b,i)},\quad 0\le w\le1,\ \frac1G\sum_i w\rho\le1+\epsilon
$$

**[V] Remark 1 — 明确指出 vanilla GRPO 不在这个类里**（p.5）：

> "However, the vanilla GRPO (Shao et al., 2024) is not in this class, because for negative advantages, it retains the gradient of tokens with arbitrarily large ratios, so that its second moment scales as $O(C^2)$ in the worst case (Pang et al., 2025)."

**[V] Proposition 1（统一二阶矩界）**：$\mathbb E[\|g_n^w\|^2|\mathcal F_{n-}]\le \frac{T}{G}(1+\epsilon)LR^2\log|A|$。

**[V] Theorem 1（异步 GMC-GRPO）**（p.6）：

$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2=O\Big(\frac1{\eta N}+(1+\epsilon)\eta+\frac{(1+\epsilon)^3}{\log^2(1+2\epsilon)}\eta^4\bar\tau^4\Big)
$$

**[V] 长度处理**（p.3）："the gradient of eq. (1) on the returned mini-batch, normalized by the response length $T$" — 即用**固定的最大长度 $T$** 做统一归一化，不是 per-response $|o_i|$。**没有 std normalization。**

**[V] 结论**（Abstract）："For fixed behavior and current policies, the bias introduced by group rescaling also vanishes as $G\to\infty$, whereas the bias from trajectory-wise clipping can persist."

### 2.4 Policy Gradient Foundations（2606.29238v1, Mishra, Chakraborty, Kapusuzoglu）

文件：`literature/2606.29238.txt`。

**[V] Eq. (15) — 注意这里没有 $1/|o_i|$**：

$$
\hat g_{GRPO}=\frac1R\sum_{i=1}^R\underbrace{(r_i-\hat v_R)}_{\hat A_i}\sum_{t=0}^{T_i-1}\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})
$$

**[V] Theorem 3.1 (Uniform Token-Level Credit)**（§3, p.3）：

> "Under output-only reward with $\gamma=1$, the advantage assigned to every token position $t$ within rollout $i$ is the same scalar: $\hat A_i(t)=r_i-\hat v_R(s_0)=\hat A_i\ \ \forall t\in\{0,\dots,T_i-1\}$."

**[V] 解释**（Remark 3.2）："GRPO provides inter-rollout credit (which rollouts are good) but no intra-rollout credit (which tokens within a rollout are good)."

**[V] Theorem 4.1 (Zero-Sum and Correlation Structure)**（p.4 + proof p.11）：$\sum_i\hat A_i=0$，导致梯度矩阵有效秩 $\approx2$（与 $R\in\{2,4,8\}$ 无关，Nemotron-4B/GSM8K 上的 SVD 实测）。

### 2.5 Impossibility（2607.23364v1, Ding, Zhang, Liu, Liao, Zeng, Yang）

文件：`literature/2607.23364.txt`。

**[V] 估计量族 Eq. (7)–(9)**：
$\hat g_f=\frac1G\sum_i f(L_i)\tilde A_i S_i$，$L_i=|o_i|$，$S_i=\sum_t\nabla\log\pi_\theta(o_{i,t}|q,o_{i,<t})$，$\tilde A_i=R_i-\frac1G\sum_jR_j$。

**[V] Definition 4 (P1) / Definition 5 (P2)**（§3, p.4）：
P1：$\mathbb E_\pi[\hat g_f]=c\,\nabla_\theta J(\pi)$，$c>0$ 与长度分布无关。
P2：$f(L)\Gamma_{\pi,\rho}(L;a)$ 与 $L$ 无关，其中 $\Gamma_{\pi,\rho}(L;a):=\mathbb E_\pi[\rho(S)\,\big|\,L(\tau)=L,\tilde A(\tau)=a]$。

**[V] Theorem 6 (Structural conflict at the policy-class level)**（p.4）：

> "Under the outcome-level reward and group mean baseline setting, consider a weight function depending only on length $f:\mathbb N\to\mathbb R_+$. Suppose Assumptions 2 and 3 hold. If there exist a policy $\pi^\star\in\Pi$, an effective training signal value $a^\star$, and two distinct lengths $L_1,L_2\in\mathcal L$ such that $\Gamma_{\pi^\star,\rho}(L_1;a^\star)\ne\Gamma_{\pi^\star,\rho}(L_2;a^\star)$, then no such $f$ can simultaneously satisfy P1 (trajectory-level correctness) and P2 (length neutrality) over the policy class $\Pi$."

**[V] 论证要点**（proof, Step 1, Eq. 23–25）：若 P1 成立，则在固定长度 $L_0$ 的策略类上
$\mathbb E[\hat g_f]=f(L_0)\frac{G-1}{G}\nabla J(\pi^{(L_0)})$，故 $f(L_0)\frac{G-1}{G}=c$ 对所有 $L_0$ 成立 $\Rightarrow f\equiv$ 常数。

**[V] 作用域声明**（p.5）："Theorem 6 does not claim that a specific functional form (e.g., $1/L$) is necessarily optimal; it merely states: when the typical score-sum magnitude under fixed effective training signal varies non-trivially with length, no unified weight function depending only on length can simultaneously satisfy P1 and P2."
> "the theorem only excludes weight functions that depend solely on length; more general estimator designs, such as weighting schemes that depend on token position, context, score geometry, or finer-grained credit assignment, are not within the scope of this exclusion."

> **注意**：Theorem 6 中**没有 std normalization**（$\tilde A_i$ 未除 $\sigma$）。

### 2.6 Group-Relative REINFORCE is secretly off-policy（2509.24203v2, Yao et al., ICLR 2026）

文件：`papers/2509.24203.txt`。无编号定理（构造性推导）。

**[V] Step 1 的 KL-正则 surrogate Eq. (3)–(4)**（§2.2, p.4）：

$$
\max_\theta J(\theta;\pi_{\theta_t}):=\mathbb E_x\mathbb E_{y\sim\pi_\theta(\cdot|x)}[r(x,y)]-\tau D_{KL}(\pi_\theta(\cdot|x)\|\pi_{\theta_t}(\cdot|x)),\qquad \pi(y|x)=\frac{\pi_{\theta_t}(y|x)e^{r(x,y)/\tau}}{Z(x,\pi_{\theta_t})}
$$

→ 由此把 group-relative REINFORCE 解释为对该 surrogate 的一步梯度，从而"原生 off-policy"。

**[V] 关于 token-level ratio 的偏置**（§2.1, p.3）："Although this becomes a biased approximation of $\nabla_\theta J(\theta;x)$, classical RL theory still offers policy improvement guarantees if $\pi_\theta$ is sufficiently close to $\pi_b$ (Kakade & Langford, 2002; …)."

**[V] ICLR 2026 官方评审中的质疑**（`literature/or2.json`, Reviewer 5sDW, rating 4）：
> "this deduction needs the surrogate objective in (11) holds. However, this objective normally does not hold in reality since the policy only takes gradient descent for each sample and won't achieve at the optimal point. Hence, the clear conditions of when the derivation will make one gradient descent improve should be rigorously proved as in TRPO."

### 2.7 Why GRPO Needs Normalization（2601.23135v2, Ge, Yin, Liang, Zhang）

文件：`literature/2601.23135.txt`。

**[V] Eq. (4) — 关键：std 被 stop-gradient 处理，且用 population std**

$$
A_i(o)=\frac{r(q_i,o)-\mathrm{sg}(\pi^*_\theta(i))}{\mathrm{sg}\big(\sqrt{V[\pi_\theta(i)]}\big)},\qquad V[\pi_\theta(i)]=\pi^*_\theta(i)\big(1-\pi^*_\theta(i)\big)
$$

**[V] Eq. (5) — 核心恒等式**（§3, p.4）：

$$
\nabla J^i_{GRPO}(\theta)=\mathbb E_{o\sim\pi_\theta}[A_i(o)\nabla\ln\pi_\theta(o|q_i)]=\frac{\mathbb E_{o\sim\pi_\theta}[r(q_i,o)\nabla\ln\pi_\theta(o|q_i)]}{\sqrt{V[\pi_\theta(i)]}}=\frac{\nabla J_i(\theta)}{\sqrt{V[\pi_\theta(i)]}}
$$

**[V] 解读**（p.4）："Our key observation is that the variance normalization in GRPO implicitly implements an adaptive step size."

**[V] Assumption 1（唯一正确答案）/ Assumption 3（正交表示 $X_iX_j^\top=0$）**（p.4–5）。Assumption 3 是本文最 ad hoc 的假设（"Empirically … gradients associated with different prompts are nearly orthogonal"）。

**[V] Theorem 3.2 (Convergence rate of GRPO per question)**（p.6）：$\min_{t<T}\mathbb E\|\nabla J_i(\theta_t)\|^2\le \frac{2n(1-\pi^*_{\theta_0}(l))X_{\max}^2}{T}\cdot\frac52\bar C(i,T)$。

**[V] Remark 3.3**：GRPO 严格优于 REINFORCE 当且仅当 $\bar C(T)=\frac52\frac1T\sum_t\mu_{1,t}<1$，即"平均组内 Bernoulli 标准差足够小"。

> **关键**：Eq. (5) 成立**只因为 std 被 sg 掉且取的是 population std**。有限 $G$ 的经验 std 不满足此恒等式；本文完全没有 $O(1/G)$ 项。

### 2.8 Hidden Objective Biases（2601.05002v1, Fontana, Simoni, Rossolini, Saracino, Mori）

文件：`literature/hidden_bias.txt`。

**[V] Proposition 1（共享前缀 token 的加权偏置）**（p.4）：

> "Consider a policy $\pi_\theta$ optimized with Eq. 1 via centered advantages (Eq. 2). For any subset of answers $\tilde G\subseteq G$ sharing a common prefix $y_{i,1:|k|}$, the gradient with respect to this prefix is modulated by the aggregate term $W_{agg}=\sum_{i\in\tilde G}\omega_iA_i$, where $\omega_i=\alpha_i*s_i(\theta)$."

**[V] 长度 bias 的机制**（p.4）："when $\omega_i$ is inversely proportional to the output length, $\omega_i\propto\frac{1}{|o_i|}$, answers with shorter lengths and positive advantages contribute disproportionately to the gradient of the initial tokens."

**[V] Proposition 4（surrogate 不是 performance proxy）**（p.5）："Under group-standardized advantages $\sum_{i=1}^G A_i=0$, the value of $J_{GRPO\text{-}L}(\theta)$ is an inconsistent proxy for policy performance."

**[V] Proposition 7（momentum overshoot）**：AdamW 动量可使实际更新越出 clip 边界 —— 直接说明"clip ⇒ 目标可积/单调"在实践层面不成立。

### 2.9 Davis & Recht（2510.13651v1）

文件：`papers/2510.13651.txt`。Note 形式，**无编号定理**。

**[V] Abstract**：

> "We show that several popular algorithms for reinforcement learning in large language models with binary rewards can be viewed as stochastic gradient ascent on a monotone transform of the probability of a correct answer given a prompt. In particular, the transformation associated with rejection sampling algorithms is the logarithm and that associated with the GRPO algorithm is the arcsine of the square root."

### 2.10 Vojnovic & Yun（2502.18548v3）

文件：`papers/2502.18548.txt`。Note 形式。

**[V] 作用域声明**（§2.2, p.5）："Our study focuses on characterising the stationary policies of the GRPO algorithm; therefore, we ignore the clipping function in the GRPO objective function."

**[V] Eq. (11) — GRPO 稳定策略的 KKT 刻画**（p.8），对每个 $q,o$ 且 $\pi_\theta(o|q)>0$：

$$
\Big(1-\frac{P_G(o|\pi_\theta(\cdot|q),q)-\mathbb E_{o'\sim\pi_\theta(\cdot|q)}[P_G(o'|\pi_\theta(\cdot|q),q)]}{\beta}\Big)\pi_\theta(o|q)=\pi_{ref}(o|q)
$$

等价于 $\pi_\theta(o|q)=g\big(\frac{P_G(o)-\mathbb E[P_G]}{\beta}\big)\pi_{ref}(o|q)$，$g(x)=1/(1-x)$。

> **这是 std normalization 影响不动点的最精确证据**：$P_G$ 被 $1/\sigma$ 缩放等价于把 $\beta$ 改成 $\beta\sigma$，从而**改变** KL 正则下的稳定策略（不是"正标量预条件"）。$\beta=0$ 时才退化为 argmax 不变。

### 2.11 其他 GRPO 相关

**[V] Mroueh 2503.06639v4**（`papers/2503.06639.txt`）：Theorem 1（每步最优策略闭式解）、Theorem 2（success probability 递推的不动点）、Theorem 3（"GRPO amplifies the probability of success"）、Theorem 6（局部 Banach 不动点收敛）。**纯确定性/population 分析，无采样噪声、无 clip。**

**[V] SeeUPO 2602.06554v1**（`papers/2602.06554.txt`）：Theorem 2 (Global Optimality under Reverse Update Order) 的假设是 "Suppose the advantage function is accurately estimated"，更新是 HAML 的 $\arg\max_{\pi^t\in U_{\hat\pi^t_k}(\hat\pi^t_k)}$（精确近端更新），场景是 multi-turn contextual bandit。**不是 SA，不是 GRPO 的 clip 目标。**

**[V] 2509.21154 Theorem 1**（`papers/2509.21154.txt`）："For any query $x$, policy $\pi_\theta$, and group $G\sim\pi_\theta(\cdot|x)$ with outcome-level rewards: $L_{GRPO}(G)=L_{PRM}(G)$." 注意其 $L_{GRPO}$ 用的是 $\frac{1}{\sum_{i}\mathrm{len}(y^{(i)})}$（DAPO 式 token-level），不是原版 $1/|o_i|$。

---

## 3. PPO / TRPO / clipping

### 3.1 PPO（1707.06347v2, Schulman et al.）

文件：`papers/1707.06347.txt`。

**[V] Eq. (7)**（§3, p.3）：

$$
L^{CLIP}(\theta)=\hat{\mathbb E}_t\big[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\big]
$$

**[V] 原文解读**（p.3）：

> "the second term, $\mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t$, modifies the surrogate objective by clipping the probability ratio, which removes the incentive for moving $r_t$ outside of the interval $[1-\epsilon,1+\epsilon]$. Finally, we take the minimum of the clipped and unclipped objective, so the final objective is a lower bound (i.e., a pessimistic bound) on the unclipped objective."

> **注意用词**：PPO 只说它是 unclipped objective 的 lower bound，**没有**声称 $L^{CLIP}$ 是 $\eta$ 的下界，也没有单调改进定理。

### 3.2 TRPO（1502.05477v5, Schulman et al.）

**[V] Theorem 1**（§3, p.4），$\alpha=D_{TV}^{\max}(\pi_{old},\pi_{new})$：

$$
\eta(\pi_{new})\ge L_{\pi_{old}}(\pi_{new})-\frac{4\epsilon\gamma}{(1-\gamma)^2}\alpha^2,\qquad \epsilon=\max_{s,a}|A^\pi(s,a)|
$$

**[V] Eq. (9)**：$\eta(\tilde\pi)\ge L_\pi(\tilde\pi)-C\,D_{KL}^{\max}(\pi,\tilde\pi)$，$C=\frac{4\epsilon\gamma}{(1-\gamma)^2}$。

**[V] 单调性**（p.5）："It follows from Equation (9) that Algorithm 1 is guaranteed to generate a monotonically improving sequence of policies $\eta(\pi_0)\le\eta(\pi_1)\le\dots$"

> TRPO 的单调性来自 **KL 惩罚/约束**（minorization–maximization），**不是**来自 ratio clipping。这是把 PPO 的 clip 当作"近似 trust region"时必须警惕的地方。

### 3.3 Engstrom et al. 2020（2005.12729v1）

**[V] 核心论断**（§1, p.2）：

> "We find that much of the observed improvement in reward brought by PPO may come from seemingly small modifications to the core algorithm which we call code-level optimizations. These optimizations are either found only in implementations of PPO, or are described as auxiliary details and are not present in the corresponding TRPO baselines."

**[V] 术语**（p.2）："code-level optimizations are separate from 'implementation choices' like the choice of …"

### 3.4 Non-Asymptotic Global Convergence of PPO-Clip（2512.16565v2, Dai, Liu, Zhang, Wen）

文件：`papers/2512.16565.txt`。

**[V] 设定**（Abstract）："a **deterministic** actor-only PPO algorithm within the general RL setting with $f$-divergence regularization under the **softmax policy parameterization**."

**[V] Assumption 3.1 / 3.2**（p.5）：$\pi_{ref}$ 每个 entry 有统一下界；explorative start（初始状态分布 $u$ 严格正）。

**[V] Lemma 3.13 (Non-uniform Łojasiewicz)**（p.20）：

$$
\|\nabla_\theta\tilde V^{\pi_\theta}_\lambda(u)\|_2^2\ \ge\ 2\lambda c_m\,c_{\min}\min_{a,s}\pi_\theta(a|s)\,\big\|d^{\pi^*_\rho}/d^{\pi_\theta_u}\big\|_\infty^{-1}\big(\tilde V^{\pi^*}_\lambda(\rho)-\tilde V^{\pi_\theta}_\lambda(\rho)\big)^2
$$

> **关键**：Łojasiewicz 常数 $\propto \lambda$（正则化强度）。$\lambda\to0$ 时界退化 —— 与"无正则化时 softmax PG 可以指数慢"（Li et al. 2021）一致。

**[V] Abstract 结果**："we establish non-asymptotic global linear convergence in value gap for the forward KL regularizer. For the reverse KL regularizer, we derive global linear convergence from any finite softmax initialization in both value gap and squared policy distance."

### 3.5 PPO-Clip Attains Global Optimality（2312.12065v2, Huang, Hsieh, Ho, Wu）

**[V] Assumption 2**（§4, p.3）："Each state-action pair $(s,a)$ appears infinitely often in $\{D^{(\tau)}\}$ … with probability one."

**[V] Theorem 1 (Global Convergence of PPO-Clip)**（p.4）：

> "Under PPO-Clip, we have $V^{(t)}(s)\to V^{\pi^*}(s)$ as $t\to\infty$, $\forall s\in\mathcal S$, **with probability one**."

**[V] Abstract**："the clipping range affects only the pre-constant of the convergence rate."

### 3.6 Closed-Loop PPO（2610.10273v1, Su, Liu, Zhang, Wu）

**[V] Assumption 1–6**（§2.4, p.5）：$J$ 有界且 $L_J$-smooth；条件方差有界；$|A|\le A_{\max}$；critic 可学；value 参数化 Lipschitz；**KL trust-region control**。

**[V] Theorem 3.1**（p.7）：$\frac1T\sum_{t<T}\mathbb E\|\nabla J(\theta_t)\|^2\le\frac{A_0+4F+4aU+4ad\sigma_a^2}{1-\rho}$，其中 $F$ 明确分解为
$\underbrace{16R_{\max}^2G_\pi^2A_{\max}^2\epsilon_B}_{\text{finite-batch reuse}}+\underbrace{8G_\pi^2A_{\max}^2\kappa(1+\sqrt H)}_{\text{trajectory/policy drift}}+\underbrace{8G_\pi^2A_{\max}^2\kappa(1+1/\delta)^2}_{\text{clipping}}$（Eq. 3.1）。

**[V] Abstract**：给出 $O(T^{-2/5})$ stationarity + critic tracking（two-time-scale）。

### 3.7 You May Not Need Ratio Clipping（2202.00079v1, Sun, Kurin, Liu et al.）

文件：`papers/2202.00079.txt`。

**[V] 标题即结论 + 结论段**（§7）："We showed that ratio clipping is not needed: one can directly optimize the original surrogate objective for multiple epochs without any clipping. The key is to early stop such optimization epochs at the right time."

**[V] Theorem 5.1（ratio-deviation 版性能差界）**（§5）：

$$
J(\tilde\pi)-J(\pi)\ \ge\ \frac{1}{1-\gamma}\mathbb E_{(s,a)\sim d^\pi}\Big[\frac{\tilde\pi(a|s)}{\pi(a|s)}A^\pi(s,a)\Big]-C\cdot\mathbb E_{(s,a)\sim d^\pi}\Big[\frac{\tilde\pi(a|s)}{\pi(a|s)}-1\Big],\qquad C=\frac{\xi\gamma}{1-\gamma},\ \xi=\max_{s,a}|A^\pi(s,a)|
$$

**[V] 关于 ratio 无界的关键观察**（§4 附近）：

> "the ratios could become unbounded via ratio clipping (Wang et al., 2020; Engstrom et al., 2020; Tomar et al., 2020)"
>
> "our empirical results show that the ratios can easily depart from the range $[0.5,2.0]$, which can make the bound on the maximum TV divergence too loose to be nontrivial"


**[V]** 标题即结论；摘要层面主张移除 ratio clipping 在多数基准上与 PPO 相当。用作文献层面的"clip 不是收敛性来源"的旁证。

---

## 4. 策略梯度全局收敛

### 4.1 Sutton et al. 2000

文件：`papers/sutton2000.txt`。

**[V] Theorem 1 (Policy Gradient)**（§2, p.2）：

> "For any MDP, in either the average-reward or start-state formulations, $\frac{\partial\rho}{\partial\theta}=\sum_s d^\pi(s)\sum_a\frac{\partial\pi(s,a)}{\partial\theta}Q^\pi(s,a)$."

**[V] Theorem 2 (Policy Gradient with Function Approximation)**（§3）。

### 4.2 Kakade & Langford 2002

文件：`papers/kakade2002.pdf`（**Type3 字体，文本不可抽取**）。`[S]`

内容（已多源交叉核验）：performance difference lemma
$\eta(\tilde\pi)-\eta(\pi)=\frac{1}{1-\gamma}\mathbb E_{s\sim d^{\tilde\pi}}\big[\sum_a\tilde\pi(a|s)A^\pi(s,a)\big]$，
以及 conservative policy iteration 的单调改进下界（$\alpha$-mixture 情形下的 $-\frac{2\epsilon\gamma}{(1-\gamma)^2}\alpha^2$ 项）。
TRPO 论文 Theorem 1 的证明明确写 "This proof … uses techniques from the proof of Theorem 4.1 in (Kakade & Langford, 2002)"。

> **定理编号标 unverified**：原文 PDF 无法机器抽取，未逐字核对编号与常数。

### 4.3 Mei et al. 2020（2005.06392v3）

文件：`papers/2005.06392.txt`。

**[V] Theorem 2 (Arbitrary initialization)**（§4）：$\sum_{t=1}^T(\pi^*-\pi_{\theta_t})^\top r\le\min\{\sqrt{5T/c_T},\ (5\log T)/c_T^2+1\}$，其中 $c_T=\min_{t\le T}\pi_{\theta_t}(a^*)$。

**[V] Theorem 3 (Uniform initialization)**（§4）：

> "Using Update 1 with $\eta=2/5$ and $\theta_1$ such that $\pi_{\theta_1}(a)=1/K,\ \forall a$, for all $t\ge1$, $(\pi^*-\pi_{\theta_t})^\top r\le 5K^2/t$"

**[V] 关于界不可改进的说明**（p.4 附近）："Theorem 2 … apart from constant factors, is unimprovable."

### 4.4 Agarwal et al. 2021（1908.00261v5）

**[V] Theorem 4.1（projected gradient ascent on the simplex）**：$\eta=\frac{(1-\gamma)^2}{2\gamma|A|}$ 时 $T> \frac{64\gamma|S||A|\|d^\pi_\rho/\mu\|_\infty}{(1-\gamma)^6\epsilon^2}$ 即得 $\min_{t<T}V^*(\rho)-V^{(t)}(\rho)\le\epsilon$。

**[V] Theorem 5.1 (Global convergence for softmax parameterization)**（§5.2）：

> "Assume we follow the gradient ascent update rule as specified in Equation (11) and that the distribution $\mu$ is strictly positive i.e. $\mu(s)>0$ for all states $s$. Suppose $\eta\le\frac{(1-\gamma)^3}{8}$, then we have that for all states $s$, $V^{(t)}(s)\to V^\star(s)$ as $t\to\infty$."

**[V] Theorem 5.3 (Global convergence for NPG)**（§5.3）。

**[V] §4.3 的下界**："A Lower Bound: Vanishing Gradients and Saddle Points" —— 说明分布 mismatch 系数不可 remove。

### 4.5 Bhandari & Russo 2024（1906.01786v3；Math. of OR）

**[V] Theorem 1**（§5.2, p.13–14）：

> "Suppose Conditions 0, 1, and 2.A hold. Then, $\ell$ is continuously differentiable and $\theta\in\Theta$ is a stationary point of $\ell(\cdot)$ **if and only if** $\ell(\pi_\theta)=\ell(\pi^*)$."

其中 Condition 0 = 可微性；Condition 1 = **closure under policy improvement**；Condition 2.A = 单步加权 PI 目标无次优稳定点。

**[V] Theorem 2**（梯度支配）："If Conditions 0, 1, and 2.B hold, then $\ell(\cdot)$ is $\big(\frac{1}{1-\gamma}c,\frac{1}{1-\gamma}\mu\big)$-gradient dominated."

> **这对我们至关重要**："tabular softmax 下稳定点即全局最优"是 **Theorem 1 的特例**，不是新结果。我们的新意只能在"把它接到带 bias 的 SA 上"，以及"给出 bias 不破坏该结论的定量条件"。

### 4.6 Li, Wei, Chi, Gu 2021（2102.11270v3）— softmax PG 的指数下界

**[V] Theorem 1**（§2, p.3）：

> "Assume that the softmax PG method adopts a uniform initial state distribution, a uniform policy initialization, and has access to exact gradient computation. Suppose that $0<\eta<(1-\gamma)^2/5$, then there exist universal constants $c_1,c_2,c_3>0$ such that: for any $0.96<\gamma<1$ and $|S|\ge c_3(1-\gamma)^{-6}$, one can find a $\gamma$-discounted MDP with state space $S$ that takes the softmax PG method at least $\frac{c_1}{\eta}|S|^{\frac{c_2}{1-\gamma}}$ iterations to reach $\frac1{|S|}\sum_s[V^?(s)-V^{(t)}(s)]\le0.07$."

> **意义**：全局收敛可以成立（Agarwal Thm 5.1）但**没有多项式速率**。任何声称"GRPO 全局收敛且有多项式速率"的定理都必须依赖额外结构（如 KL 正则化、PL 条件或探索性初始化）。

---

## 5. 随机逼近 / 非凸优化

### 5.1 Robbins & Monro 1951

DOI 10.1214/aoms/1177729586，*Ann. Math. Statist.* 22(3):400–407。`[S]`（Project Euclid 页面需 JS 渲染，未取到正文）

**Theorem 1**（原文）：设 $M$ 为回归函数，$x_{n+1}=x_n+a_n(y_n-M(x_n))$，若
(i) $\sum a_n=\infty$，(ii) $\sum a_n^2<\infty$，(iii) $|M(x)|\le C$ 有界，(iv) $M$ 单调不减，(v) 存在唯一根 $\theta$（$M(\theta)=0$），则 $x_n\to\theta$ **in probability**。

> **收敛模式**：原论文给的是 **in probability**；a.s. 强化由 Blum (1954) 给出。写论文时不要把它当作 a.s. 定理引用。
> 定理编号与条件列表标 `partial`（未逐字核对原文）。

### 5.2 Robbins & Siegmund 1971

DOI 10.1016/B978-0-12-604550-5.50015-8，in *Optimizing Methods in Statistics* (ed. J. S. Rustagi), Academic Press, pp. 233–257。

**几乎超鞅引理**（standard form）：若 $X_n,Y_n,Z_n\ge0$，$\beta_n\ge0$，$\sum_n\beta_n<\infty$，且
$\mathbb E[X_{n+1}|\mathcal F_n]\le(1+\beta_n)X_n+Y_n-Z_n$，
则在 $\{\sum_nY_n<\infty\}$ 上 $X_n$ 收敛 a.s. 且 $\sum_nZ_n<\infty$ a.s.。

> 这是我们证 a.s. 收敛（$\sum\eta_n^2<\infty$ 项）时最直接的工具。`[S]`：DOI/页码已核，引理陈述未逐字抽取。

### 5.3 Borkar 2008 / 2023

**[V] Theorem 2.1**（Ch. 2 "Basic Convergence Analysis"）：

> "Almost surely, the sequence $\{x_n\}$ generated by (2.1) converges to a (possibly sample path-dependent) connected internally chain transitive invariant set of (2.5)."

（(2.1) 为 $x_{n+1}=x_n+a(n)[h(x_n)+M_{n+1}]$，(2.5) 为对应的 ODE $\dot x=h(x)$。）

> 这是"$\nabla J(\theta_n)\to0$ 且 $\theta_n$ 收敛到稳定点集的某个连通紧不变集"的标准引用。**Theorem 2.2 与 Ch. 3–4（stability / lock-in）编号标 partial。**

### 5.4 Kushner & Yin 2003

*Stochastic Approximation and Recursive Algorithms and Applications*, 2nd ed., Springer, Applications of Mathematics 35。`[S]`
ODE 方法的经典参考；我们只把它作为 Borkar Thm 2.1 的旁证，**不引用具体定理编号**。

### 5.5 Bottou, Curtis, Nocedal 2018

DOI 10.1137/16M1080173，*SIAM Review* 60(2):223–311。文件：`papers/1606.04838.txt`。

**[V] Theorem 4.8 (Nonconvex, fixed stepsize)**：$0<\bar\alpha\le\mu/(LM_G)$ 时
$\mathbb E\big[\frac1K\sum_{k=1}^K\|\nabla F(w_k)\|_2^2\big]\le\frac{\bar\alpha LM}{\mu}+\frac{2(F(w_1)-F_{inf})}{K\mu\bar\alpha}\xrightarrow[K\to\infty]{}\frac{\bar\alpha LM}{\mu}$。

**[V] Theorem 4.9 (Nonconvex, diminishing)**：步长满足 (4.19) 则 $\liminf_{k\to\infty}\mathbb E\|\nabla F(w_k)\|_2^2=0$。

**[V] Theorem 4.10**：$\lim_K\mathbb E\sum_{k=1}^K\alpha_k\|\nabla F(w_k)\|^2<\infty$。

> Theorem 4.8 的 $\frac{\bar\alpha LM}{\mu}$ **常数步长残差** 正是我们"$B>0$ ⇒ 极限点 $\|\nabla J\|\le B/\kappa_{\min}$"的连续对应物。

### 5.6 Ghadimi & Lan 2013

DOI 10.1137/120880811，*SIAM J. Optim.* 23(4):2341–2368。文件：`papers/1309.5549.txt`。

**[V] Theorem 2.1**（randomized stochastic gradient，$L$-smooth，unbiased + bounded variance）：

$$
\frac1L\mathbb E[\|\nabla f(x_R)\|^2]\le\frac{D_f^2+\sigma^2\sum_{k=1}^N\gamma_k^2}{\sum_{k=1}^N(2\gamma_k-L\gamma_k^2)},\qquad D_f^2:=\frac{2(f(x_1)-f^*)}{L}
$$

**[V] Corollary 2.2**：取 $\gamma_k\asymp 1/\sqrt N$ 得 $O(1/\sqrt N)$，即 $\epsilon$-stationary 的 $\epsilon^{-4}$ 复杂度。

---

## 6. Baseline / 方差缩减

### 6.1 Greensmith, Bartlett, Baxter 2004

JMLR 5(Nov):1471–1530。文件：`papers/greensmith2004.txt`。

**[V] 结论（p.1487 附近）**：state-dependent baseline 不引入 bias，最优 baseline 为
$b^*_S(i)=\frac{\mathbb E[(\nabla p_{ij}/p_{ij})^2J_\beta(j)|i]}{\mathbb E[(\nabla p_{ij}/p_{ij})^2|i]}$。

**[V] Theorem 10（次优 baseline 的超额方差）**（p.1487）：

$$
\sigma_S^2(b_S)-\sigma_S^2(b_S^*)=\mathbb E_\pi\Big[\Big(\frac{\nabla p_{ij}}{p_{ij}}\Big)^2\big(b_S(i)-b_S^*(i)\big)^2\Big]
$$

> 即："任意只依赖状态的 baseline 都无偏；偏离最优 baseline 只付二次方差代价。" 这是我们"减群组均值 = 合法 baseline"的直接依据。

### 6.2 RLOO / Ahmadian et al. 2024（2402.14740v2）

文件：`papers/2402.14740.txt`。

**[V] §2.3 的 RLOO 估计量**：

$$
\frac1k\sum_{i=1}^k\Big[R(y^{(i)},x)-\frac{1}{k-1}\sum_{j\ne i}R(y^{(j)},x)\Big]\nabla\log\pi(y^{(i)}|x),\qquad y^{(1)},\dots,y^{(k)}\overset{iid}{\sim}\pi_\theta(\cdot|x)
$$

**[V] 与 critic 的对比**（§1）："return coupled with unbiased baselines, whereas actor-critic algorithms … bootstrap off intermediary state-value functions to reduce variance at the cost of introducing bias"。

> **与 GRPO 的关系**：
> $\frac1G\sum_i (f_i-\bar f)S_i=\frac{G-1}{G}\cdot\frac1G\sum_i(f_i-\bar f^{(-i)})S_i$（代数恒等式）。
> 因此 GRPO 的群均值 baseline $\equiv$ RLOO 的 LOO baseline，**只差标量 $\frac{G-1}{G}$**。这解释了为什么 U-statistic 论文用 LOO 形式（Eq. 4）而不失一般性。RLOO 的原始出处 Kool et al. (2019, ICLR workshop) **未独立核验**，本文件不单独列出。

---

## 7. 长度 / credit 偏差

### 7.1 Dr. GRPO（2503.20783v2, Liu et al., COLM 2025）

文件：`literature/2503.20783.txt`。

**[V] 两个 bias 的原文命名**（§3.1, p.5，图 4 附近）：

> "**Response-level length bias**: This arises from dividing by $|o_i|$. For positive advantages ($\hat A_{i,t}>0$, indicating a correct response), this bias results in greater gradient updates for shorter responses, leading the policy to favor brevity in correct answers. Conversely, for negative advantages ($\hat A_{i,t}<0$, indicating an incorrect response), longer responses are penalized less due to their larger $|o_i|$, causing the policy to prefer lengthier responses among incorrect ones."
>
> "**Question-level difficulty bias**: This is caused by dividing the centered outcome reward by $\mathrm{std}(\{R(q,o_1),\dots,R(q,o_G)\})$. Questions with lower standard deviations … are given higher weights during policy updates."

**[V] 实践层证据**（§3.1, Table 2）："Many open-sourced PPO implementations contain length bias."（trl / verl 用 per-batch 长度归一化，OpenRLHF 用 per-response。）

### 7.2 DAPO（2503.14476v2, Yu et al.）

**[V] §2.2**："It is also worth noting that GRPO computes the objective at the sample-level. To be exact, GRPO first calculates the mean loss within each generated sequence, before averaging the loss of different samples."

**[V] Eq. (12) — token-level loss**：

$$
J_{DAPO}(\theta)=\mathbb E_{(q,a)\sim\mathcal D,\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}(\cdot|q)}\Big[\frac{1}{\sum_{i=1}^G|o_i|}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\min\big(r_{i,t}(\theta)\hat A_{i,t},\ \mathrm{clip}(r_{i,t}(\theta),1-\epsilon_{low},1+\epsilon_{high})\hat A_{i,t}\big)\Big]
$$

> **注意**：分母 $\sum_i|o_i|$ 是**随机变量**（batch 内总 token 数），故 $J_{DAPO}$ 是自归一化估计量，**不是**任何固定目标的样本均值 —— 它是一个新的、非线性的目标。

**[V] Clip-Higher**（§3.1）：解耦 $\epsilon_{low},\epsilon_{high}$，"Raise the Ceiling"。

### 7.3 token-level credit

- **2606.29238 Theorem 3.1**：outcome reward + $\gamma=1$ ⇒ 所有 token 同一 advantage（见 §2.4）。
- **2605.21467 (DelTA)**：discriminator view —— "the policy-gradient update direction implicitly acts as a linear discriminator over token-gradient vectors"。
- **2509.21154 Theorem 1**：GRPO(ORM) $\equiv$ PRM-aware objective with a Monte-Carlo PRM（token-level normalization 版本）。

---

## 8. 未找到的东西（阴性结果）

见 `path-E.md` §Gap analysis。检索式与命中数见 `queries.md`。核心阴性结论：

- 检索 `abs:"GRPO" AND abs:"global convergence"`、`abs:"GRPO" AND abs:"almost sure"`、`abs:"GRPO" AND abs:"stochastic approximation"`：**全部 0 命中**。
- 检索 `all:"GRPO" AND all:"convergence"`（40 条）中，唯一做收敛率的是 TIC-GRPO、GMC-GRPO、U-statistic、2601.23135；**没有一篇**给出 a.s. 收敛、极限集刻画、或 global convergence。
- 唯一声称 group-relative 全局最优的是 SeeUPO（2602.06554），但设定是精确近端更新的 multi-turn bandit，不涉及 clip / 有限样本 / std。
