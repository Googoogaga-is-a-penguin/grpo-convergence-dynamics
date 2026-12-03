# 7. 主定理：一般情形下 GRPO 的收敛性

本章把第 2–6 章的结果组装成一个主定理，并加入第 8 章的新结果。结论分成四层：

- **单 prompt 层**（固定 $q$，任意有限 horizon MDP、任意可微策略、$G\ge3$）：drift 为 $\kappa_q\nabla J_q+b_q$，收敛到稳定点或 $O(1/G)$-稳定邻域；
- **多 prompt batch 层**：drift 是 $\mathbb E_q[\kappa_q\nabla J_q]+\mathbb E[b_q]$，**不是**标量乘 $\nabla J$；标准 per-prompt std 可精确抵消梯度（定理 8.3），因此不能声称收敛到 $J$；
- **global-std 修复层**：用与当前群组独立的全局尺度 $s_{\rm glob}$，drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$，有限步界 $O(1/\sqrt N)$，无 $1/G^2$ 偏差地板；
- **边界层**（tied/parameter-shared stationary softmax，LLM 式）：给出次优稳定点反例，说明一般层不能加强为全局最优；标准 tabular MDP 的 Mei et al. (2020, Theorem 4) 不受影响。

## 7.1 假设回顾

使用 §1.5 的 (A1)–(A7)，再加：

**(A8) 样本/漂移正则性**，分成两部分：

- **(A8a) 样本漂移 Lipschitz（可推出）**：在信任域 $B(\theta_{\rm old},r_\epsilon)$ 内，对每个**固定群组**和所有 $\theta,\theta'$，

$$
\|g(\theta;\theta_{\rm old})-g(\theta';\theta_{\rm old})\|\le L_g\|\theta-\theta'\|,
\qquad
L_g=\frac{R_{\max}}{\delta}w_{\max}H(1+\epsilon)(B_s^2+L_s).
$$

这是 `04-inner-clipping.md` 引理 4.2 的结论：信任域内 clipping 不激活，$g$ 是“固定系数 × 光滑 ratio × 光滑 score”的有限和；由 (A2)、$s\ge\delta$ 直接得到，不需要额外假设。它只覆盖**固定 $\theta_{\rm old}$、固定群组**的样本漂移。

- **(A8b) 总体漂移 Lipschitz（额外标准正则性假设）**：总体漂移 $G(\theta;\theta)=\mathbb E_{\tau\sim\pi_\theta}[g(\theta;\theta)]$ 在 $\Theta$ 上 Lipschitz；对 leave-one-out 变体，$\kappa(\theta)$ 也 Lipschitz。注意 $G(\theta;\theta)$ 对 $\theta$ 的依赖同时来自 $g$ 和采样分布 $\pi_\theta$，**不能**由 (A8a) 直接推出；这是一个独立的、标准的策略光滑性假设，用于 ODE 极限集（引理 3.4）。本文不声称 (A8b) 可由引理 4.2 推出。

**目标**：$J(\theta)=\mathbb E[R(\tau)w(\tau)]$，$\beta=0$；KL 版本见 §7.6。

**算法**：每轮采 $G$ 条轨迹，计算 $\hat A_i=(R_i-\bar R)/s$，$K$ 步内层更新，步长 $\eta_n$。$K=1$ 时 clipping 严格不激活。

## 7.2 定理 A（固定单 prompt，$K=1$）

**定理 7.1**（GRPO, one-step, 固定单个 prompt $q$） 在 (A1)–(A7)、$G\ge3$、$\delta>0$、$K=1$、$\sum\eta_n=\infty$、$\sum\eta_n^2<\infty$、$\eta_n\to0$ 下（极限集部分另需 ODE 向量场 Lipschitz，见 §3.5），固定 $q$，令

$$
B_q=\frac{C_q}{G},\qquad C_q=\frac{R_{\max}w_{\max}HB_s(R_{\max}^2+\delta^2)}{\delta^3},
$$

$\kappa_{q,\min}=(1-1/G)/(R_{\max}+\delta)$，$\kappa_{q,\max}=(1-1/G)/\delta$。则：

**(i) 漂移分解**：存在 $\kappa_q(\theta)\in[\kappa_{q,\min},\kappa_{q,\max}]$ 和 $\|b_q(\theta)\|\le B_q$，使得

$$
\mathbb E[g_{q,n}\mid q,\mathcal F_n]=\kappa_q(\theta_n)\nabla J_q(\theta_n)+b_q(\theta_n).
$$

**(ii) 有限时间平均界**：对常数步长 $\eta\le1/(3L\kappa_{q,\max})$，

$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J_q(\theta_n)\|^2
\le\frac{4(J_{q,\max}-J_q(\theta_0))}{N\eta\kappa_{q,\min}}
+\frac{4B_q^2}{\kappa_{q,\min}^2}
+\frac{6L\eta(B_q^2+\sigma^2)}{\kappa_{q,\min}},
$$

其中 $\sigma^2\le4G_{\max}^2$，$G_{\max}=(R_{\max}/\delta)w_{\max}HB_s$。取 $\eta=\min\{\eta_0,1/\sqrt N\}$ 得 $O(1/\sqrt N+1/G^2)$。

**(iii) 几乎必然 liminf**：

$$
\liminf_{n\to\infty}\|\nabla J_q(\theta_n)\|\le\frac{B_q}{\kappa_{q,\min}}\quad\text{a.s.}
$$

**(iv) 极限集**：若 $B_q=0$（未标准化群组均值，或 leave-one-out 标准化），则

$$
\sum_n\eta_n\|\nabla J_q(\theta_n)\|^2<\infty\quad\text{a.s.},
$$

且极限集 $\mathcal L_q$ 紧、连通、包含在 $\{\nabla J_q=0\}$ 中；若稳定点集离散，则 $\theta_n$ 几乎必然收敛到其中一个稳定点。

**证明**：由定理 2.3（未标准化）或定理 2.5（标准化）得到 (i)；由定理 3.2 得到 (ii)；由定理 3.3 得到 (iii)；由定理 3.3 + 引理 3.4 得到 (iv)。$K=1$ 时 $\rho_i=1$，clipping 系数 $c_i=1$，估计量就是未截断的群组估计量（见 §1.4）。$\square$

**多 prompt batch 版本（S1 修正）**：对 $g=(1/B)\sum_b g_{q_b}$，

$$
\mathbb E[g\mid\theta]
=\mathbb E_q[\kappa_q(\theta)\nabla J_q(\theta)]
+\mathbb E_q[b_q(\theta)]
=\nabla J(\theta)+\mathcal B(\theta)+\mathbb E_q[b_q],
\qquad
\mathcal B=\mathbb E_q[(\kappa_q-1)\nabla J_q].
$$

$\mathcal B$ 是 $O(1)$ 的难度重加权偏差，不能提成标量。**定理 8.3/8.5** 给出一个精确反例：两个 context 的 per-prompt std（更一般地，任何尺度等变、反射不变的权重）标准化使 $\mathbb E[g]=0$ 而 $\nabla J\neq0$；因此标准 GRPO 的 batch 版本**不能**声称收敛到 $J$ 的稳定点。**定理 8.14–8.15** 给出修复：global-std GRPO 的 drift 为 $(1-1/G)(1/s_{\rm glob})\nabla J$，有限步界 $O(1/\sqrt N)$，无 $1/G^2$ 偏差地板。完整证明见 `08-multi-prompt.md`。

**注 7.2**：$B=0$ 的两种情形：

- 未标准化群组均值：漂移 $=(1-1/G)\nabla J$，$\kappa\equiv1-1/G$，$b=0$；
- leave-one-out 标准化：漂移 $=\kappa(\theta)\nabla J$，$\kappa=(1-1/G)\mathbb E[1/s_{-i}]>0$，$b=0$。

两者都不需要 $G\to\infty$ 就能得到精确稳定点收敛。标准 GRPO（full-group std）只能得到 $O(1/G)$ 邻域；这是算法差异，不是证明松弛。

## 7.3 定理 B（内层多步，$K>1$）

**定理 7.3**（GRPO, K-step） 在定理 7.1 的条件下，使用 **(A8a) 样本漂移 Lipschitz**（由引理 4.2 推出）和信任域条件

$$
K\eta_nG_{\max}\le r_\epsilon=\frac{\epsilon}{4B_s}
$$

对所有足够大的 $n$ 成立。则内层映射可写成

$$
\theta_{n+1}=\theta_n+K\eta_n\big(\kappa(\theta_n)\nabla J(\theta_n)+b(\theta_n)\big)+R_n,
$$

其中余项是**逐样本路径**有界的：

$$
\|R_n\|\le C_gK^2\eta_n^2,\qquad C_g=\frac{L_gG_{\max}}2.
$$

因此外层是有效步长 $\tilde\eta_n=K\eta_n$、有效偏差

$$
\tilde B_n\le\frac{C}{G}+C_gK\eta_n
$$

的带偏差 SA。于是：

- $\liminf_n\|\nabla J(\theta_n)\|\le C/(G\kappa_{\min})$；
- 有限时间平均界为 $O(1/(NK\eta)+(C/G+C_gK\eta)^2/\kappa_{\min}^2+K\eta)$；
- 若 $G\to\infty$ 或使用 $B=0$ 的 variant，则 $\tilde B_n\to0$，liminf 界变为 0；但**极限集**结论需要额外的 vanishing-bias ODE 定理（$\tilde B_n\to0$ 而非常数 $B=0$），本文不声称。K=1 且精确 $B=0$ 的极限集由引理 3.4 覆盖。

**证明**：引理 4.1（信任域）+ 引理 4.3（pathwise 内层展开）+ 定理 3.2 + **推论 3.7**（时变偏差 $B_n\to B$）。引理 4.3 的展开只用了样本漂移在信任域内的 Lipschitz 性 (A8a)，不需要对同一群组复用时噪声的条件零均值做额外假设；外层噪声由样本漂移与条件期望之差定义，条件均值为零，二阶矩由 $\|g\|\le G_{\max}$ 控制。K>1 的有效偏差是 $B+C_gK\eta_n\to B$，不是常数 $B$，所以 liminf 必须用推论 3.7；有限时间界用定理 3.2。liminf/有限时间界只需要偏差 $b(\theta)$ 有界（定理 2.5），不需要 A8b；A8b 用于 K=1 的 ODE 极限集分析，K>1 的极限集不声称。$\square$

**注 7.4**：由于 $\eta_n\to0$ 且 on-policy 梯度有界，$K\eta_nG_{\max}\to0$，所以信任域条件对足够大的 $n$ **自动成立**；它只排除早期/大步长的瞬态，不是额外的渐近假设。如果早期瞬态违反它，clipping 会激活，算法优化的是冻结 surrogate 而非 $J$；此时 §6.2 的伪稳定点可能出现。实际训练中应把学习率/内层步数控制在信任域内，或者接受“收敛到 clipped surrogate 的稳定点”这一更弱的目标。

## 7.4 定理 C（bandit / contextual bandit：landscape 与 population 全局性）

**定理 7.5**（bandit/contextual bandit） 在 contextual bandit 设定（固定 context 分布 $d(s)>0$，$Q(s,a)$ 不依赖 $\theta$）下，tabular softmax 的每个**有限**稳定点都是全局最优（定理 5.2）。但 unregularized 最优可能在边界，可能没有有限稳定点（例如 2-action $r=(1,0)$，$J(p)=p$，$\nabla J=p(1-p)>0$）；此时紧 $\Theta$ 的 SA 定理不适用。因此：

- **未标准化 GRPO 的 population/exact-gradient 版本**（$B=0$）：drift $=(1-1/G)\nabla J$，是步长缩放的 softmax PG；由 Mei et al. (2020) 的 tabular softmax PG 全局收敛定理，$J(\theta_t)\to J^*$，允许 $\theta_t$ 发散（命题 5.3A）。**这是 population 结果，不是随机有限样本的 a.s. 结果。**
- **标准 full-group std**（$B=C/G$，随机有限样本）：有 $O(1/G)$ 偏差；有限时间平均 gap 为 $O(N^{-1/4}+1/G)$（在梯度支配常数有界的区域内），精确全局性只在 $G\to\infty$ 时恢复。该结果适用于紧 $\Theta$/内点情形；unregularized bandit 边界情形的随机版本本文不声称。
- leave-one-out 的 $\kappa(\theta)$ 是正标量；本文只把它作为无偏对照，不声称其严格随机收敛。

**证明**：landscape 用定理 5.2；population 全局性用命题 5.3A 的 softmax PG reduction（Mei et al. 2020）；随机标准 variant 用定理 3.2 与定理 5.7。$\square$

**注 7.6**：bandit/contextual bandit 覆盖了 LLM RL 的一个重要子情形：如果 reward 只依赖最后一个 token，且把 prefix 当作固定 context，则 token-level 问题在每个 prefix 上是一个 contextual bandit。但 GRPO 的 group 是整条轨迹，prefix 分布随策略变化，所以严格的 LLM 设定仍是 full MDP；bandit 结果是一个有用的极限/近似。

## 7.5 定理 D（tied/parameter-shared stationary softmax：不能声称全局）

**定理 7.7**（negative result） 存在一个 **tied/parameter-shared stationary softmax** MDP（一个物理状态、两个动作、$H=2$、同一个 $p$ 在两步复用、非加性终端 payoff），使得 $\nabla J(\theta)=0$ 但 $J(\theta)<J^*$。因此，在 **tied/parameter-shared stationary softmax（LLM 式）** 下，定理 7.1 的 stationarity 不能加强为 global optimality。**限定**：这不是标准 tabular MDP（每个 state 独立参数、加性 reward）的反例；Mei et al. (2020, Theorem 4) 的一般 tabular MDP 全局收敛结论不受影响。

**证明**：例 5.4 / 例 6.2。$J(p)=3-4p(1-p)$，$p=1/2$ 是稳定点，$J=2<3=J^*$。$\square$

**推论 7.8**（full MDP 的全局收敛充分条件） 若在迭代轨迹上 $J$ 满足梯度支配

$$
\|\nabla J(\theta)\|\ge\mu(J^*-J(\theta)),
$$

则对**固定 q 或 global-std batch**，定理 7.1 升级为：$B=0$ 时 $J(\theta_n)\to J^*$ a.s.；$B=C/G$ 时 $\liminf(J^*-J)\le C/(\mu\kappa_{\min}G)$。标准 per-prompt std 的 multi-prompt batch 不适用（见定理 8.3）。若使用 time-dependent policy（每个时间步独立参数），则每个稳定点都是全局最优（§5.5），无需梯度支配。

## 7.6 KL 正则的版本

> 本节对**固定 q 或 global-std** 陈述；标准 per-prompt std 的 multi-prompt batch 先有定理 8.3 的 difficulty bias/精确抵消，KL 的有效系数问题在其之上叠加。

GRPO 的完整 drift 是

$$
\kappa(\theta)\nabla J(\theta)-\beta\nabla\mathrm{KL}(\theta)+b(\theta),
$$

它一般**不是** $\kappa\nabla(J-\beta\mathrm{KL})$。因此 KL 版本要分三种情况：

1. **未标准化群组均值**：$\kappa=1-1/G$ 常数，drift 是 $\kappa[J-(\beta/\kappa)\mathrm{KL}]$ 的梯度；定理 7.1–7.3 应用于势函数 $\kappa J-\beta\mathrm{KL}$。固定点的 KL 系数被有效缩放为 $\beta/(1-1/G)$。
2. **leave-one-out 标准化**：$\kappa(\theta)$ 随 $\theta$ 变，drift 一般不是固定势函数的梯度；只能声称 drift 的 stationarity，固定点满足 $\kappa\nabla J=\beta\nabla\mathrm{KL}$。
3. **标准 full-group 标准化**：还有 $b(\theta)$，固定点满足 $\kappa\nabla J+b=\beta\nabla\mathrm{KL}$；KL 的有效系数被 $\kappa(\theta)$ 重新缩放。这与 Vojnovic & Yun (arXiv:2502.18548) 的 KKT 刻画一致：std normalization 等价于把 $\beta$ 换成 $\beta\sigma$（population/stop-grad 极限）。

若 KL 用样本估计（GRPO 的 k3 估计），设其条件偏差为 $b_{\rm KL}$，且

$$
\|b_{\rm KL}\|\le B_{\rm KL},
$$

则把 $b_{\rm KL}$ 并入 $\tilde B_n$。**注意**：k3 是 KL 值的无偏估计，但它的**梯度**不一定无偏；本文不声称 $b_{\rm KL}=0$。若需要严格的 KL 梯度收敛，应使用可微的精确 KL 或单独分析 k3 的梯度偏差。KL 项的光滑性由 $\pi_{\rm ref}$ 的 full support 和 $\Theta$ 紧得到；若 $\pi_{\rm ref}$ 有零概率动作，KL 可能无界，需要额外的 support 假设。

**推论 7.9**（KL, constant κ） 对未标准化群组均值 variant，$\kappa=1-1/G$ 是常数，drift 为 $\kappa\nabla J-\beta\nabla\mathrm{KL}$。令 $J_{\beta/\kappa}=J-(\beta/\kappa)\mathrm{KL}$，则 drift $=\kappa\nabla J_{\beta/\kappa}$。因此定理 7.1–7.3 直接应用于 $J_{\beta/\kappa}$：有限时间界、liminf、$B=0$ 的极限集都成立。$J_{\beta/\kappa}$ 的全局性取决于它的 landscape；KL 正则化通常使最优内点，但本文不在此展开其全局性证明。对 leave-one-out/full-group 标准化 variant，$\kappa(\theta)$ 随 $\theta$ 变，drift 一般不是固定势函数的梯度；只能声称 drift 的 stationarity，不能把它等同于 $J-\beta\mathrm{KL}$ 的稳定点。

**结论**：本文的主定理（β=0）是干净的；β>0 时，未标准化 variant 可以解释为对 $J-(\beta/\kappa)\mathrm{KL}$ 的收敛，而标准化 variant 会改变 KL 的有效系数，不能简单地说“收敛到 $J-\beta\mathrm{KL}$ 的稳定点”。这是 std normalization 的一个真实目标扭曲。对**未标准化 variant 的 KL 正则化 bandit**，$J-(\beta/\kappa)\mathrm{KL}$ 在单纯形上凹、最优内点，故定理 3.2/5.7 进一步给出随机迭代的全局收敛（见 `05-global.md` 推论 5.3B）。

## 7.7 证明地图

| 结论 | 依赖 |
|---|---|
| 未标准化恒等式 | 定理 2.3（引理 2.2 baseline） |
| 单 prompt 标准化 $O(1/G)$ 偏差 | 引理 2.4 + 定理 2.5 |
| 多 prompt batch drift | `02-estimator.md` §2.4b + 定理 8.3（缺陷律） |
| 精确抵消（不可能性） | 定理 8.5 + 推论 8.8 |
| 非保守性（单 prompt 3 action） | 引理 9.1 + 定理 9.2 |
| per-prompt 有限步预算下界 | 定理 8.9（population）+ 定理 8.12（stochastic） |
| **标准 sample std（加法平滑）精确律 + 双边界** | **定理 8.5b + 定理 8.5c** |
| **二次平滑 sample std 严格双边界** | **定理 8.5e** |
| **$K\ge3$ 反学习障碍** | **定理 8.5f** |
| **条件化 $K=3$ 正向前进** | **定理 8.5g** |
| **$K=3$ 显式有限 $\delta$ 双边界** | **定理 8.5h** |
| **局部有限步预算** | **推论 8.5h'** |
| **affine cancellation（任意 $K$）** | **定理 8.5k** |
| **定量 fragility（到负仿射轨道的距离）** | **定理 8.5l** |
| **一般多 prompt 收敛到缺陷邻域** | **推论 8.5m** |
| **尺度偏差齐次性下界** | **定理 8.5n** |
| **多 prompt 预算 $M$-scaling（构造族内）** | **定理 8.5o** |
| **hybrid normalization（任意 $\lambda<1$ 消除抵消）** | **定理 8.5p** |
| **leave-one-out 无偏归一化** | **定理 8.5q** |
| **实际轨迹收紧常数** | **定理 8.5r** |
| **有限步预算的精确渐近常数（加法）** | **定理 8.5x** |
| **二次平滑的精确常数** | **定理 8.5ae** |
| **MSE 最优的 prompt 采样** | **定理 8.5af** |
| **免 pilot 的两阶段自适应采样** | **定理 8.5ag** |
| **最小范数方向平衡修复** | **定理 8.5ah** |
| **统一主定理（任意 $|A|$、任意阶 $p$）** | **定理 8.5ai** |
| **零 drift 几何–预算字典** | **定理 8.5aj** |
| **唯一无偏 ≠ MSE 最优** | **定理 8.5ak** |
| **广义匹配律（$J$-进度 $\Theta(\Delta^2)$、$H=\Theta(1/\Delta^2)$，任意 $|A|$）** | **定理 8.5al** |
| **minimax 最优加权（正则化 Chebyshev 中心）** | **定理 8.5am** |
| **prompt 级分离与交换率** | **定理 8.5an** |
| **clipping 惰性区/饱和 + MDP 归约** | **定理 8.5ao** |
| **无偏设计唯一性分类** | **定理 8.5ap** |
| **共振：minimax 最优平滑（$\delta^\star=\sqrt{\sigma_0\sigma_1}$）** | **定理 8.5aq** |
| **算法级分离（共振调优 vs 固定小时 $\delta$）** | **定理 8.5ar** |
| **per-prompt 改善可行性判据（$\iff0\notin\operatorname{conv}$）** | **定理 8.5as** |
| **宽类不可能性（正则单纯形池，任意 $\delta$/核）** | **定理 8.5at** |
| **批量共振：字面版的反例（无池无关 $\gamma$）** | **定理 10.1/10.2** |
| **冲突平衡池上的位置定理（任意 $K,\mu,\sigma$）** | **定理 10.5** |
| **两尺度 $\gamma=1/2$（sharp）** | **定理 10.6** |
| **平滑阶数律（预算指数 = 等变破坏阶数，任意 $|A|$）** | **定理 8.5y** |
| **二值 reward 的方向平衡抵消（任意 $|A|$）** | **定理 8.5z** |
| **任意 $|A|$ 的有限步预算** | **定理 8.5aa** |
| **常数权重的 minimax 最优性** | **定理 8.5ab** |
| **prompt-dependent policy：慢化消失** | **定理 8.5ac** |
| **$\sigma$-加权采样精确修复** | **定理 8.5ad** |
| **不平衡混合逃逸慢化（加法）** | **定理 8.5t + 引理 8.5t₀** |
| **不平衡混合逃逸慢化（二次）** | **定理 8.5t'** |
| **$|A|=2$ 精确权重不平衡律（任意 $K$）** | **定理 8.5u** |
| **$|A|\ge3$ margin 下界** | **注 8.5u'** |
| **随机轨迹高概率预算** | **定理 8.5v + 推论 8.5v'** |
| **任意 per-prompt 归一化的零 drift 分布 + 真/伪稳定点判据** | **定理 8.5w** |
| **population 缺陷精确下界** | **引理 8.5s** |
| **$K=3$ 尖锐安全相图** | **定理 8.5i + 注 8.5i'** |
| **近似镜像的 fragility** | **注 8.5j** |
| **离散步长条件（H 上界）** | **注 8.5c'' + 注 8.10c** |
| global-std 有限步 | 定理 8.14 + 定理 8.15 |
| 有限步分离 | 推论 8.8 + 推论 8.16 |
| 有限时间界 | 引理 3.1 + 定理 3.2 |
| a.s. liminf | 定理 3.3（K=1）；推论 3.7（K>1 时变偏差） |
| 极限集 | 引理 3.4（标准 SA ODE 定理） |
| 内层多步 | 引理 4.1 + 引理 4.3 |
| bandit 全局 | 定理 5.2（landscape）+ 命题 5.3A（未标准化/global-std 到 Mei et al. 2020 的归约）+ 定理 5.7 |
| tied/parameter-shared 反例 | 例 5.4 |
| 探索/clipping/长度反例 | §6.1–6.5 |

## 7.8 与已有工作的差异（贡献声明）

**核心新结果**（`08-multi-prompt.md`、`09-nonconservative.md`）：

1. **非保守性（定理 9.2，窄义新计算）**：单 prompt、3 action、非二值 $r=(1,0,1/2)$ 时 population per-prompt std 的 drift 场在 $\pi=(1/2,1/4,1/4)$ 处 curl $=C/(256(11/64)^{3/2})>0$，故不是任何目标的**欧氏**梯度流（仍可能是度量梯度流/有 Lyapunov 函数）；二值 RLVR 下测试的 curl 为零，本结果不适用。
2. **缺陷律（定理 8.3）**：镜像对 $r_1=c(1-r_0)$ + 与群组无关的 per-prompt 权重，drift 精确为 $(1-1/G)(D/B)\nabla J$，$D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1$，$B=\mu_0\sigma_0-\mu_1\sigma_1$。在 $\nabla J\ne0$ 时，零 drift 当且仅当 $\mu_qw_q\sigma_q$ 为常数；per-prompt std 在平衡混合下精确卡死；population/oracle/独立 pilot std 都中招；临界指数为 $\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$。std-specific 的 population arcsine 目标已由 2510.23049/2607.00152 给出；本文的新意是**一般权重的精确缺陷律**。
3. **精确有限 $G$ 公式（定理 8.5/推论 8.8）**：$g=(\mu_0-\mu_1)s_X$ 路径wise，$\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$；平衡混合路径wise 零更新，不平衡混合的符号与幅度精确。这把抵消从 population/大 $G$ 极限升级为有限 $G$ 恒等式。
4. **有限步预算下界（定理 8.9/8.12/8.5c/8.5e）**：$H=\Omega(1/|D|)$；加法平滑 $\Omega(1/\delta)$，二次平滑 $\Omega(1/\delta^2)$。**标准 sample std + 加法平滑**有精确有限 $G$ 律与双边界 $0.889/\delta\le H\le3.204/((1-1/G)\delta)$（$c=10,\Delta=0.45$）；**二次平滑**有 $C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$、$H=\Theta(1/\delta^2)$（$G=8$ 窗 $[0.5345,6.34]/\delta^2$）。这把“$\delta\to0$ 卡死”从极限陈述升级为有限步陈述（上界为连续时间版本；离散需步长条件，见注 8.5c''/8.10c）。**$K\ge3$ 的无条件一致正向定理不成立**（定理 8.5f 的量化反学习：$C<0$ 时期望 $J$-progress 在小 $\delta$ 下为负），但**条件化版本成立**（定理 8.5g：$C>0$ 时正向前进，瞬时速率为 $\Theta(\delta)$；局部预算需速率有正下界）；**定理 8.5h 进一步给出所有 $\delta>0$ 的显式双边界**（$L(\delta)$ 因子，常数 $AC$ 而非 $AC/2$），并把反例的“存在 $\delta_0$”升级为显式区间（$c=10$ 时 $\delta\le0.0326$）；**定理 8.5i 给出尖锐安全相图**：均匀策略对所有 reward 安全（$C=(K-1)/K^2$），每个非均匀 interior 策略都有反学习 mirror pair；注 8.5j 说明近似镜像对的相对 drift 为 $O(\epsilon)$；**定理 8.5k 把镜像假设减弱为负仿射条件**（任意 $K$；$r_1=\alpha r_0+\beta$，$\alpha<0$；平衡混合精确抵消，零 drift 集是开锥；$K=2$ 的 opposite ordering 是特例）。$K=2$ 是无条件正向的特例。
5. **global-std 有限步定理（定理 8.14/8.15）**：与当前群组独立的全局尺度 $s_{\rm glob}$ 使 drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$；有限步界 $O(1/\sqrt N)$，**没有 $1/G^2$ 偏差地板**。pilot 估计误差只放大 $\kappa$ 的常数（$1+\delta_s$，或用更保守的 $1/(1-\delta_s)$），不改变 $O(1/\sqrt N)$ 率，也没有加性 $\delta_s^2$ 项。
6. **有限步分离（推论 8.16）**：标准 per-prompt std 的 drift 为 $0$（$\delta=0$）或 $\Theta(\delta)$/ $\Theta(\delta^2)$（$\delta>0$），移动常数量需要 $\Omega(1/\delta)$ 或 $\Omega(1/\delta^2)$ 的总步长预算；global-std 不依赖 $\delta$。

其余与文献的差异：

1. **TIC-GRPO**（2508.02833）给出首个 GRPO 有限时间界，含 $O(T^2\log|V|/|G|)$ 的 group-mean 偏差；本文的 exact cancellation 说明其 batch 结论不能直接用于 $J$。单 prompt 的 drift 分解 $\kappa_q\nabla J_q+b_q$、K=1 liminf/极限集、clipping 不激活是支撑结果。
2. **U-statistic**（2603.01162）在 PL 条件下给出线性收敛；本文不假设 PL，给出 nonconvex 速率，并用 tied/parameter-shared 反例说明其全局性边界（标准 tabular MDP 的 Mei et al. 2020 不受影响）。
3. **GMC-GRPO**（2610.01896）处理异步 delay；本文不处理 delay，但给出同步 multi-prompt 的精确抵消与 global-std 修复。
4. **Policy Gradient Foundations**（2606.29238）指出 GRPO 梯度是带 group-mean baseline 的 PG；本文把它变成精确恒等式 + 多 prompt 失败模式。
5. **Impossibility**（2607.23364）说明 length-invariant 与 unbiased 不可兼得；本文用 $J=\mathbb E[Rw]$ 统一建模，并明确 length normalization 改变的是目标而非 score identity。

**没有声称的**：一般非线性策略的全局最优；tied/parameter-shared stationary softmax（LLM 式）的全局最优（标准 tabular MDP 的 Mei et al. 2020 定理不受影响）；固定 $G$ 标准 GRPO 的精确稳定点收敛；无探索条件下的全局收敛；**unregularized bandit 边界情形的随机全局收敛**（只有 population/exact-gradient 归约）；**$K>1$ 且 clipping 激活的 regime** 收敛到 $J$ 的稳定点（TIC/GMC 给带 bias 的有限时间界，本文的信任域结果与之互补）；process-level advantage、Adam、异步训练。这些都有反例、下界或明确的开放状态。
