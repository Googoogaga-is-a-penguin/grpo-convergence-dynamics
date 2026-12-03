# 5. 什么时候稳定点就是全局最优？——bandit、contextual bandit 与 full MDP 的边界

第 3 章保证收敛到稳定点（或 $O(1/G)$-稳定邻域）。一个自然的问题是：这些稳定点是不是全局最优？本章给出一个**有边界的**答案：

- 在 bandit / contextual bandit（状态分布不依赖策略）中，每个稳定点都是全局最优；于是第 3 章的收敛升级为全局收敛。
- 在 **tied/parameter-shared stationary softmax**（LLM 的情形）中，**这个结论是假的**。我们给出一个 $H=2$ 的显式反例：存在次优的稳定点。因此该设定只能声称 stationarity，不能声称 global optimality；标准 tabular MDP 的 Mei et al. (2020, Theorem 4) 不受影响。
- 如果额外假设梯度支配（gradient dominance）或使用 time-dependent policy，则可以恢复全局收敛；我们把这些作为可检验的充分条件，而不是隐藏的假设。

这个边界很重要：一些在 tabular softmax 上声称“稳定点即全局最优”的论证，实际上只覆盖了 bandit/contextual bandit，或者隐含假设了 time-dependent policy。Full MDP 的时间共享（stationary policy 在不同时间步复用同一组参数）会产生跨时间步的抵消，破坏简单论证；读者在对照其他工作时应检查这一点。

## 5.1 Performance difference lemma（终端 payoff 版本）

**引理 5.1**（performance difference） 对任意两个策略 $\pi,\pi'$（可以是 time-dependent），

$$
J(\pi')-J(\pi)=\sum_{t=0}^{H-1}\sum_{s\in\mathcal S}d_{\pi'}^t(s)\sum_{a\in\mathcal A}\pi'(a\mid s,t)\big(Q_\pi^t(s,a)-V_\pi^t(s)\big),
$$

其中 $d_{\pi'}^t(s)=\mathbb P_{\pi'}(s_t=s)$，$Q_\pi^t(s,a)=\mathbb E_{\pi}[f(\tau)\mid s_t=s,a_t=a]$，$V_\pi^t(s)=\sum_a\pi(a\mid s,t)Q_\pi^t(s,a)$。

**证明**：把终端 payoff 看成只在终止时刻支付的奖励；对 $t=0,\ldots,H-1$ 做 telescoping：

$$
J(\pi')-J(\pi)=\mathbb E_{\pi'}\left[\sum_{t=0}^{H-1}\big(Q_\pi^t(s_t,a_t)-V_\pi^t(s_t)\big)\right].
$$

按 $(s_t,a_t)$ 的访问分布展开即得。$\square$

## 5.2 Bandit / contextual bandit：landscape、边界与 population 全局性

先考虑最简单但重要的一类：**contextual bandit**。存在一个固定的 context 分布 $d(s)$（不依赖 $\theta$），目标为

$$
J(\theta)=\mathbb E_{s\sim d}\left[\sum_{a\in\mathcal A}\pi_\theta(a\mid s)Q(s,a)\right],
$$

其中 $Q(s,a)$ 是固定的（不依赖 $\theta$）。Bandit 是 $d$ 只有一个 state 的特例；LLM 的单步 RL（只对最后一个 token 给 reward，且把 prefix 当作固定 context）也近似这一类。

**定理 5.2**（contextual bandit: stationary ⇒ global） 设 $\pi_\theta$ 是 tabular softmax，$d(s)>0$ 对所有 $s$，$Q$ 有界。若 $\nabla J(\theta)=0$，则 $\pi_\theta$ 在每个 $s$ 上都选择最优动作（即 $Q(s,a)$ 在 $\pi_\theta(\cdot\mid s)$ 的支撑上取最大值），从而 $J(\theta)=J^*$。

**证明**：对 $\theta_{s,a}$ 求导，

$$
\frac{\partial J}{\partial\theta_{s,a}}=d(s)\pi_\theta(a\mid s)\big(Q(s,a)-\bar Q(s)\big),\qquad
\bar Q(s)=\sum_b\pi_\theta(b\mid s)Q(s,b).
$$

$\nabla J=0$ 且 $d(s)\pi_\theta(a\mid s)>0$ 推出 $Q(s,a)=\bar Q(s)$ 对所有 $a$ 成立。于是所有动作的 $Q$ 值相等，策略的支撑上每个动作都是最优的（事实上所有动作都最优），故 $J(\theta)=\sum_s d(s)\max_aQ(s,a)=J^*$。$\square$

**注 5.3（边界最优与紧参数集）** 定理 5.2 是一个 **landscape** 陈述；它不保证有限稳定点存在。例子：2-action bandit，$r=(1,0)$，$J(p)=p$，$\nabla J=p(1-p)>0$ 对所有有限 logit 成立；最优在 $p=1$ 的边界，梯度上升使 $\theta\to\infty$。此时第 3 章的紧 $\Theta$/有界迭代假设**不成立**（无投影的 softmax 更新会离开任何紧集）。因此不能用第 3 章的 SA 定理直接推出 bandit 全局收敛；需要 policy-space 分析，或引用标准的 softmax PG 全局收敛结果。这是本节必须单独处理边界情形的原因。

**命题 5.3A**（population bandit, exact gradient; reduction） 对**未标准化**群组均值 GRPO 的**精确 population drift** $(1-1/G)\nabla J$（即每步用精确期望而非有限样本），更新等价于步长缩放 $(1-1/G)$ 的 softmax PG。由 Mei et al. (2020, ICML) 的 tabular softmax PG 全局收敛定理，$J(\theta_t)\to J^*$；$\theta_t$ 可能发散，但 policy 收敛到最优面。**这是 population/exact-gradient 结果，不是随机有限样本的 a.s. 结果。** 对 leave-one-out 标准化，$\kappa(\theta)$ 是正标量，本文只把它作为无偏对照，不声称其严格随机收敛。对**固定单 prompt**的标准 full-group std，漂移含 $O(1/G)$ 偏差 $b$，只能得到 $O(1/G)$ 邻域；$G\to\infty$ 时全局。**多 prompt batch** 的 per-prompt std 则不是标量乘梯度：drift 为 $\mathbb E_q[\kappa_q\nabla J_q]$，有 $O(1)$ 难度偏差，且可能精确抵消梯度（`08-multi-prompt.md` 定理 8.3）；不能把它当作 $O(1/G)$ 邻域。**global-std batch** 的 drift 为 $(1-1/G)(1/s_{\rm glob})\nabla J$，是标量乘梯度；population reduction 与有限步界（`08` 定理 8.15）适用。

**随机版本（条件性）**：对随机 GRPO，若在**紧 $\Theta$/内点**情形（例如 KL 正则化 bandit，最优内点），定理 3.2/5.7 给出 $J\to J^*$ 或 $O(1/G)$ gap。对 **unregularized bandit 的边界情形**，$\theta_n$ 可能发散，紧 $\Theta$ 的 SA 定理不适用；随机版本的 policy-space SA 需要额外论证（标准 softmax PG 的随机跟踪），本文不声称。这是对验收意见中“bandit 全局推论缺少成立条件”的直接修正：不再把 population 结果当作随机 a.s. 结果，也不再把它建立在紧 $\Theta$ 的 SA 定理上。

**证明（population reduction）**：未标准化 population 更新为 $\theta_{t+1}=\theta_t+\eta_t(1-1/G)\nabla J(\theta_t)$，正是步长为 $\eta_t(1-1/G)$ 的精确 softmax PG；Mei et al. (2020) 的定理允许 $\theta_t$ 发散（他们证明 policy/value 收敛，而非参数收敛），故 $J\to J^*$。对**固定单 prompt**的标准 full-group std，$b$ 项由定理 3.2 的有限时间界处理：梯度平方平均为 $O(1/\sqrt N+1/G^2)$，在梯度支配常数有界的区域内给出 $O(N^{-1/4}+1/G)$ 的 gap。多 prompt batch 的 per-prompt std 不能这样处理（见 `08-multi-prompt.md`）；global-std 修复后的 batch 版本由定理 8.15 给出 $O(1/\sqrt N)$。$\square$

**推论 5.3B**（KL-regularized bandit, stochastic） 对未标准化 variant，$\beta>0$、$\kappa=1-1/G$；$J_{\beta/\kappa}=J-(\beta/\kappa)\mathrm{KL}$ 在单纯形上凹（$J$ 线性、KL 凸），故内点稳定点全局。若梯度支配常数在轨迹上有界，定理 3.2/5.7 给出随机迭代 $J_{\beta/\kappa}\to J^*$ a.s.（固定单 prompt 的标准 std 给出 $O(1/G)$ gap；多 prompt batch 的 per-prompt std 有 $O(1)$ 难度偏差，需用 global-std 修复，见 `08-multi-prompt.md`）。这是随机 bandit 的一个正结果；它不覆盖 unregularized 边界（后者只有 population 结果）。**证明**：凹性 + 内点最优 + 定理 5.7；KL 正则化使最优内点，紧 $\Theta$ 的 SA 定理适用。$\square$

## 5.3 Tied/parameter-shared stationary softmax 的反例

现在考虑 **tied/parameter-shared stationary softmax**：同一组参数 $\theta$ 在所有时间步复用（LLM 的设定），终端 payoff 可以依赖整条轨迹。下面的 $H=2$ 反例说明：即使 $\nabla J(\theta)=0$，策略也可能次优。

**重要限定**：这不是“标准 tabular softmax MDP（每个 state 独立参数、加性 reward）”的反例。Mei et al. (2020) 的 Theorem 4 覆盖的是一般 tabular MDP（加性 reward、sufficient exploration），其全局收敛结论不受本例影响。本例依赖的是**跨时间步的参数绑定**（tied parameter）和**非加性终端 payoff**；把历史/时间步增广成 state 后，标准 tabular 参数化会给每个增广 state 独立参数，而 LLM 式策略强迫它们共享。这正是 LLM 设定与标准 tabular MDP 的关键差别。

**例 5.4（H=2, one state, two actions, tied parameter）** 只有一个物理状态 $s$，两个动作 $a,b$，horizon $H=2$。策略 $\pi_\theta(a)=p$，$\pi_\theta(b)=1-p$（softmax 参数化，$p\in(0,1)$），**同一个 $p$ 在两步复用**。终端 payoff 为

$$
f(a,a)=3,\quad f(a,b)=1,\quad f(b,a)=1,\quad f(b,b)=3.
$$

也就是说，两次动作相同得 3，不同得 1。

目标：

$$
J(p)=3p^2+2p(1-p)+3(1-p)^2=3-4p+4p^2=3-4p(1-p).
$$

在 $p=1/2$ 处，$J=2$；在 $p=0$ 或 $p=1$ 处，$J=3$。对 $p$ 求导：

$$
\frac{dJ}{dp}=-4+8p=4(2p-1),
$$

在 $p=1/2$ 处为零；对 logit $\theta$ 的梯度是 $\frac{dJ}{dp}p(1-p)=4(2p-1)p(1-p)$，也在 $p=1/2$ 处为零。因此 $p=1/2$ 是一个稳定点，但 $J=2<3=J^*$。

**这个稳定点是局部极小值**（$d^2J/dp^2=8>0$），所以梯度上升从 $p\ne1/2$ 出发会离开它；它不是算法全局收敛的反例，但它**足以否定“每个稳定点都是全局最优”**这一陈述（在 tied/parameter-shared stationary softmax 下）。任何声称该设定下“稳定点即全局”的证明都必须解释为什么这个点被排除；仅靠 $\nabla J=0$ 是不够的。

> 技术说明：softmax 不能精确达到 $p=0$ 或 $p=1$（除非 logit 为 $\pm\infty$），所以 $J^*=3$ 是参数类上的**上确界**，不是有限参数可达的最大值。这不影响结论：$p=1/2$ 的 $J=2$ 严格小于上确界 3，因此它是次优稳定点；而梯度上升会把它推向边界，使 $J\uparrow3$。

**为什么 bandit 的证明在这里失效？** 在 bandit 中，梯度条件逐状态给出 $Q(s,a)=\bar Q(s)$；在 full MDP 中，梯度是

$$
\frac{\partial J}{\partial\theta_{s,a}}=\pi_\theta(a\mid s)\sum_{t=0}^{H-1}d_\theta^t(s)\big(Q_\theta^t(s,a)-V_\theta^t(s)\big).
$$

不同时间步的 advantage 可以相互抵消：$t=0$ 时动作 $a$ 可能更好，$t=1$ 时可能更差，加权和为零，但每个时间步的策略都不是最优的。例 5.4 中，$p=1/2$ 时两个时间步的 advantage 正好抵消。这就是 stationary policy 的“时间共享”问题。

**推论 5.5**（tied/parameter-shared stationary softmax 只能声称 stationarity） 对 tied/parameter-shared stationary softmax（LLM 式），第 3 章的极限集只保证在 $\{\nabla J=0\}$ 中；由于例 5.4，不能进一步推出全局最优。要得到全局收敛，需要额外的 landscape 条件（§5.4）或 time-dependent policy（§5.5）。**限定**：这不是标准 tabular MDP 的结论；Mei et al. (2020, Theorem 4) 的一般 tabular MDP 全局收敛不受影响。

## 5.4 恢复全局收敛的充分条件：梯度支配

**定义 5.6（gradient dominance）** 称 $J$ 在集合 $\Theta_0\subseteq\Theta$ 上满足梯度支配，若存在 $\mu>0$ 使得

$$
\|\nabla J(\theta)\|\ge\mu\big(J^*-J(\theta)\big),\qquad\forall\theta\in\Theta_0.
$$

这是 PL 条件在非凸目标上的变体；它不要求 $J$ 凹，只要求没有“平坦的次优区域”。

**定理 5.7**（gradient dominance ⇒ global convergence） 在定理 3.2–3.3 的设定下，并假设引理 3.4 的 ODE 正则性，若迭代轨迹包含在 $\Theta_0$ 中且 $J$ 在 $\Theta_0$ 上满足梯度支配，则：

- $B=0$ 时，$J(\theta_n)\to J^*$ a.s.；
- $B>0$ 时，$\liminf_n(J^*-J(\theta_n))\le B/(\mu\kappa_{\min})$，并且有限时间平均 gap 为 $O(N^{-1/4}+B)$。

**证明**：由梯度支配，$J^*-J\le\|\nabla J\|/\mu$。

对 $B=0$：定理 3.3 的证明给出 $\sum_n\eta_n\|\nabla J(\theta_n)\|^2<\infty$，并且用增量分解（可和的梯度项 + 收敛的鞅 + 可和的 $O(\eta_n^2)$）得到 $J(\theta_n)$ 几乎必然收敛（见 `03-sa.md` 的 B=0 部分）。引理 3.4 给出极限集 $\mathcal L\subseteq\{\nabla J=0\}$；由梯度支配，$\mathcal L\subseteq\{J=J^*\}$。因为 $J(\theta_n)$ 收敛且它的每个极限点都满足 $J=J^*$，所以 $J(\theta_n)\to J^*$ a.s.。这里用的是“极限集 + $J$ 收敛”，不是把 liminf 当成 lim。

对 $B>0$：由梯度支配和定理 3.3 的 liminf 界，$\liminf(J^*-J)\le B/(\mu\kappa_{\min})$；有限时间平均 gap 由定理 3.2 的 $\mathbb E\|\nabla J\|^2$ 界加 Cauchy–Schwarz 得到。$\square$

**什么时候梯度支配成立？**

- Contextual bandit：$J^*-J=\sum_s d(s)(\max_aQ(s,a)-\sum_a\pi(a|s)Q(s,a))$。若 $d_{\min}>0$ 且 $\pi_{\min}>0$，可以证明 $\|\nabla J\|\ge\mu(J^*-J)$，其中 $\mu$ 依赖 $d_{\min},\pi_{\min}$ 和 $Q$ 的间隙；这是定理 5.2 的定量版本。
- 一般 full MDP：梯度支配**不一定成立**；例 5.4 在 $p=1/2$ 处 $\|\nabla J\|=0$ 但 $J^*-J=1$，直接违反。因此不能把定理 5.7 当作 full MDP 的免费结论；它是一个可检验的额外条件。
- 一些带 reset 分布、time-dependent policy 或 strongly convex regularizer 的设定可以保证梯度支配；这些是文献中常见的充分条件，但不是 GRPO 的一般情形。

## 5.5 Time-dependent policy：另一种恢复方式

如果策略类允许每个时间步有独立参数 $\pi_{\theta_t}(a\mid s)$（time-dependent tabular softmax），那么梯度条件逐 $(s,t)$ 分解：

$$
\frac{\partial J}{\partial\theta_{s,t,a}}=d_\theta^t(s)\pi_{\theta_t}(a\mid s)\big(Q_\theta^t(s,a)-V_\theta^t(s)\big).
$$

由 $d_\theta^t(s)>0$、$\pi>0$，$\nabla J=0$ 推出每个 $(s,t,a)$ 的 advantage 为零。然后用后向归纳：在 $t=H-1$，$Q^{H-1}(s,a)$ 不依赖后续策略，advantage 为零意味着最后一步策略最优；假设 $t+1,\ldots,H-1$ 最优，则 $Q^t(s,a)$ 的后续值已是 $V^*$，advantage 为零意味着第 $t$ 步策略最优；归纳到 $t=0$，策略全局最优。

**结论**：time-dependent policy 恢复了“稳定点即全局”，但 LLM 的策略是 stationary 的（同一组权重在所有 token 位置复用），所以这个结果不能直接搬到 GRPO。我们把 time-dependent 版本作为对照，说明 full MDP 的困难来自时间共享，而不是证明技巧。

## 5.6 这对 GRPO 的“一般收敛性”意味着什么

一个诚实的总结：

1. **一般情形**（full MDP、tied/parameter-shared stationary policy、任意 reward）：能证明的是收敛到稳定点或 $O(1/G)$-稳定邻域；全局最优不能保证。例 5.4 说明 **tied/parameter-shared stationary softmax** 有次优稳定点；它不覆盖标准 tabular MDP（独立参数、加性 reward）的全局定理。
2. **Bandit / contextual bandit**：有限稳定点全局；但 unregularized 最优可能在边界（无有限稳定点），所以算法全局性不能用紧 $\Theta$ 的 SA 定理直接推出。未标准化 **population/exact-gradient** variant 的全局收敛用 Mei et al. (2020) 的 softmax PG reduction（允许 $\theta$ 发散）；随机有限样本下，**固定单 prompt**的标准 full-group std 只有 $O(1/G)$ 邻域；**多 prompt batch** 的 per-prompt std 有 $O(1)$ 难度偏差甚至精确抵消（`08-multi-prompt.md`），不能声称 $O(1/G)$ 邻域。global-std 修复后的 batch 版本有 $O(1/\sqrt N)$ 的有限步界（定理 8.15）；unregularized 边界随机版本不声称。
2b. **Multi-prompt per-prompt std**：batch drift 是 $\mathbb E_q[\kappa_q\nabla J_q]$，不是标量乘梯度；`08-multi-prompt.md` 定理 8.3 给出精确抵消（drift 恒零而 $\nabla J\neq0$）。因此标准 GRPO 的 multi-prompt 全局收敛不能由这里的 landscape/梯度支配结论推出；global-std 修复后的 drift 是标量乘梯度，有限步界 $O(1/\sqrt N)$（定理 8.15）。

3. **Full MDP + 梯度支配**：全局收敛；这是一个可检验的额外假设，不是本文偷偷加入的。
4. **Full MDP + time-dependent policy**：全局收敛；但这不是 LLM 的设定。

这个分层结论比“GRPO 总是全局收敛”更弱，但它是真的；第 6 章的反例会进一步说明，任何更强的声明都需要额外的探索/landscape 假设。

## 5.7 与文献的对照

- Mei et al. (2020) 的 Theorem 4 覆盖**一般 tabular MDP**（infinite-horizon discounted、加性 reward、sufficient exploration），不是只覆盖 bandit/固定状态分布；他们的梯度支配常数依赖 $\pi_{\min}$，在边界退化。本文的 H=2 例子是 **tied/parameter-shared stationary softmax + 非加性终端 payoff**，不属于该定理的标准 tabular 参数化；它说明的是 LLM 式参数共享下的稳定点问题，**不否定 Mei et al. 的定理**。
- Agarwal et al. (2021) 的 NPG 全局收敛使用 tabular softmax 和 exact gradient，且通常假设 reset 分布/time-dependent 或使用 NPG 的预条件；不能直接推出 vanilla PG 在 full MDP 上的全局性。
- Li et al. (2021, arXiv:2102.11270) 给出 softmax PG 在 $\gamma$-discounted tabular MDP 上的指数时间下界，说明即使全局收敛，速率也可能极慢；Bhandari & Russo (2019, arXiv:1906.01786) 则给出“无次优稳定点”的结构条件与 gradient dominance，可作为本文 §5.4 的文献对照。两者共同说明：全局性不是免费的，取决于 MDP/参数化的结构。
- 一些 GRPO 理论预印本在 tabular softmax 上声称全局收敛；读者应检查它们是否把**标准 tabular MDP（每个 state 独立参数、加性 reward）**的全局定理直接搬到了 **tied/parameter-shared stationary softmax（LLM 式）**。本文的例 5.4 是后者的反例，不是标准 tabular MDP 的反例。
