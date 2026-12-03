# 6. 反例、下界与假设必要性

本章收集那些“不能去掉”的东西。正面定理说“在假设 A 下收敛”，反面例子说“去掉 A 后确实会失败”。这既是对定理的边界说明，也是为了避免用过强/特设假设把问题 trivialize。

> **新的主反例**见 `08-multi-prompt.md` 定理 8.3：两 context bandit 中，标准 per-prompt std GRPO 的 drift 对任意 $G$ 恒为零，而 $\nabla J\neq0$。本章的探索/clipping/tied 反例是辅助边界。

## 6.1 探索失败：full support 不能去掉

**模型**：2-armed bandit，$r(a_1)=1$，$r(a_2)=0$。策略 $\pi(a_1)=p$，每轮采 $G$ 条 i.i.d. 动作。

**命题 6.1**（发现时间） 设 $T_{\rm first}$ 为首次采到 $a_1$ 的轮数。则

$$
\mathbb E[T_{\rm first}]=\frac1{1-(1-p)^G}.
$$

当 $p\ll1/G$ 时，$\mathbb E[T_{\rm first}]\sim1/(Gp)$；并且对任意 $\delta\in(0,1)$，

$$
\mathbb P\left(T_{\rm first}>\frac{\log\delta}{G\log(1-p)}\right)>\delta.
$$

**证明**：每轮没采到 $a_1$ 的概率是 $(1-p)^G$，故 $T_{\rm first}$ 是成功概率 $q=1-(1-p)^G$ 的几何分布，期望 $1/q$。高概率界由 $(1-q)^n\ge\delta$ 解出 $n$。$\square$

**含义**：

- 若 $p=0$（例如直接参数化在边界，或 softmax 的 logit 为 $-\infty$），$a_1$ 永远不被采样，策略永远不更新；$p=0$ 是一个次优的 absorbing state。
- 若 $p>0$ 但极小，发现 $a_1$ 需要 $\Omega(1/(Gp))$ 轮；这个时间可以随初始 logit 指数增长。因此**任何全局收敛速率都必须依赖初始策略的 exploration/最小动作概率**；没有统一的多项式速率。
- 这不是 GRPO 特有的问题；任何基于采样的 policy gradient 都有。它说明 (A2) 的 full support 和 (A7) 的正探索概率是本质假设，而不是技术便利。

## 6.2 Clipping 伪稳定点：on-policy 刷新不能去掉

**模型**：one-state bandit，两个动作，old policy 固定为 $p_{\rm old}=1/2$，$\epsilon=0.2$。为简化，取固定的 advantage $\hat A_1=+1$，$\hat A_2=-1$（真实 GRPO 的群组 advantage 符号相同；这里只看方向）。Clipped surrogate 为

$$
L(p)=p_{\rm old}\min\left(\frac p{p_{\rm old}},1+\epsilon\right)
+(1-p_{\rm old})\min\left(\frac{1-p}{1-p_{\rm old}},1-\epsilon\right)(-1).
$$

对 $p\ge p_{\rm old}(1+\epsilon)=0.6$，第一项被截断为 $p_{\rm old}(1+\epsilon)=0.6$；第二项在 $p\ge0.6$ 时 $(1-p)/(1-p_{\rm old})\le0.8=1-\epsilon$，被截断为 $-(1-p_{\rm old})(1-\epsilon)=-0.4$。因此

$$
L(p)=0.6-0.4=0.2,\qquad p\in[0.6,1].
$$

在 $p=0.5$ 处 $L=0$，在 $p=0.6$ 处 $L=0.2$；之后完全平坦。**任何 $p\in[0.6,1]$ 都是冻结 surrogate 的稳定点**，但真实目标 $J(p)=p$ 仍在增加，最优是 $p=1$。如果 old policy 永不刷新（offline 多 epoch），inner loop 会停在 $p=0.6$，$J=0.6<1$。

**on-policy 刷新**：下一轮 $p_{\rm old}=0.6$，信任域变为 $[0.48,0.72]$，第一步（$\rho=1$）不被 clip，算法继续向 $p=1$ 移动。因此：

- **每轮刷新 old policy + 小步长**：clipping 最终不激活，不改变极限（本文定理 4.4）；
- **长期不刷新 + 大步长**：clipping 可以制造真实的次优稳定点，收敛到 $J$ 的稳定点不能保证。

这就是为什么本文的主定理要求 $K=1$ 或信任域条件 $K\eta_nG_{\max}\le r_\epsilon$，而不是无条件声称“clipping 无害”。

## 6.3 Tied/parameter-shared stationary softmax 的次优稳定点

**例 6.2（重述例 5.4）** 一个物理状态、两个动作、$H=2$，策略 **tied/parameter-shared stationary**（同一个 $p$ 在两个时间步复用），payoff 为“两次动作相同得 3，不同得 1”。则

$$
J(p)=3-4p(1-p),
$$

$p=1/2$ 是稳定点（$\nabla J=0$），但 $J=2<3=J^*$。$p=1/2$ 是局部极小值，所以梯度上升从 $p\ne1/2$ 出发会离开；但它足以否定“稳定点即全局最优”。

**含义**：

- 在 **tied/parameter-shared stationary softmax**（LLM 式）下，第 3 章的极限集只能保证在 $\{\nabla J=0\}$ 中；不能进一步推出全局最优。这不是标准 tabular MDP（独立参数/加性 reward）的反例；Mei et al. (2020, Theorem 4) 的一般 tabular MDP 全局收敛结论不受影响。
- 要恢复全局最优，需要额外的 gradient dominance（§5.4）或 time-dependent policy（§5.5）。
- 这个反例也说明，Path C 的“full MDP 稳定点全局”证明（如果只对 tied/parameter-shared 策略使用时间平均 Q）是不完整的；时间步的 advantage 可以相互抵消。

**补充数值观察**：在 2-state、2-action、$H=2$ 的随机 MDP 中，我们还观察到次优的**鞍点**（梯度范数约 $4\times10^{-4}$，但 tangent Hessian 有一个正特征值 $\approx1.2\times10^{-3}$）。它在小步长梯度上升下会被逃离，因此不是算法失败的证据；但它说明 tied/parameter-shared stationary softmax 的稳定点集可以包含次优点，进一步支持“不能仅靠 stationarity 推出全局”（标准 tabular MDP 的 Mei et al. 2020 定理不受影响）。这是数值观察，不作为定理。

## 6.4 一般非线性参数化：不要指望全局最优

对一般神经网络策略，$J(\theta)$ 是非凸的；即使 tabular softmax 在 bandit 下很好，状态聚合/特征映射/神经网络也可能有多个局部极大值。严格的显式反例需要小心，因为“参数化无法表示全局最优”本身不是收敛失败，而是表示能力限制。我们给出一个原则性论证，而不声称一个具体的深度网络反例：

- 若策略类 $\{\pi_\theta\}$ 不能表示最优策略 $\pi^*$，则“收敛到参数化类内的稳定点”当然不等于“收敛到全局最优”；这是表示误差，不是优化失败。
- 若策略类能表示 $\pi^*$ 但参数化非凸，则可能存在次优局部极大值；这是 nonconvex optimization 的已知现象。构造显式例子需要至少两个状态/动作和非线性特征，本文不把它作为主要反例；H=2 的 tabular 例子已经足够说明 full MDP 的困难。
- 对 GRPO 的一般收敛性，正确的结论是 stationarity，而不是 global optimality；这与非凸优化的标准结果一致。

## 6.5 长度归一化改变最优策略

**例 6.3（两条轨迹）** 考虑一个只有两条可能轨迹的 bandit（或把轨迹当作动作）：

| 轨迹 | 长度 $T$ | reward $R$ | $R/T$ |
|---|---:|---:|---:|
| $\tau_1$ | 50 | 1.0 | 0.020 |
| $\tau_2$ | 10 | 0.5 | 0.050 |

若策略以概率 $p$ 选 $\tau_1$：

- 无长度归一化：$J_0(p)=p\cdot1+(1-p)\cdot0.5=0.5+0.5p$，最优 $p=1$（选 $\tau_1$）。
- GRPO 的 per-response 归一化：$J_{\rm GRPO}(p)=p\cdot0.02+(1-p)\cdot0.05=0.05-0.03p$，最优 $p=0$（选 $\tau_2$）。

**最优策略反转**。这不是 $O(1/G)$ 的统计误差，而是 $O(1)$ 的目标差异；它来自 $w=1/T$ 改变了终端 payoff。我们的定理对此的处理是：明确把目标定义为 $J=\mathbb E[Rw]$，并证明 GRPO 收敛到该目标的稳定点；如果研究者真正关心的是无加权的 $J_0=\mathbb E[R]$，则必须使用 $w\equiv1$（或 Dr. GRPO 的 $w=1$），否则收敛性定理的结论与目标是错位的。

这与 Ding et al. (arXiv:2607.23364) 的 impossibility 结果一致：在 outcome reward 下，不能同时做到梯度无偏（P1）和长度不变（P2）；GRPO 选择了近似 P2 但有偏，Dr. GRPO 选择了 P1 但有长度偏差。

## 6.6 假设必要性总结

| 假设 | 作用 | 去掉后会怎样 | 类型 |
|---|---|---|---|
| $R$ 有界 | 偏差/方差常数有限 | reward model 无界时梯度二阶矩可能无界；可用截断 + 尾估计，但需要额外矩条件 | 技术性，可放松 |
| score 有界 + Lipschitz | 光滑性、信任域、$G_{\max}$ | 无界 score 时 $K>1$ 的 ratio 可能爆炸；需要局部化/weight clipping | 技术性，可局部化 |
| $\Theta$ 紧 / 迭代有界 | 极限集紧、常数一致 | 参数可沿冗余方向漂移（softmax 的 logit 平移不变性）；用投影/weight decay 可修复 | 技术性 |
| $\sum\eta_n=\infty,\sum\eta_n^2<\infty$ | SA 收敛 | 常数步长只到邻域；$\sum\eta_n^2=\infty$ 时噪声不收敛；可用 Polyak 平均/递减步长 | 标准，可替换 |
| $G\ge3$, $\delta>0$ | std 偏差 $O(1/G)$ | $G=2$ 时 leave-one-out std 退化，偏差 $O(1)$；$\delta=0$ 时 s=0 的群组需单独定义 | 算法性；$G=2$ 用未标准化 variant |
| full support / 正探索 | 全局最优、梯度覆盖所有动作 | $p=0$ 的动作永远不被采样（§6.1）；全局收敛速率依赖 $p_{\min}$ | **本质** |
| on-policy 刷新 / 信任域 | clipping 不制造伪稳定点 | offline 多 epoch + 大步长可停在 $p=p_{\rm old}(1+\epsilon)$（§6.2） | **本质**（对标准 GRPO） |
| tied/parameter-shared stationary softmax（LLM 式） | — | 存在次优稳定点（§6.3），不能声称全局最优；不是标准 tabular MDP 的反例 | **本质**（对 LLM 式全局结论） |
| gradient dominance | 全局收敛 | 例 5.4 直接违反；需要额外 landscape 假设 | 充分条件，非必要 |
| time-dependent policy | 全局收敛 | 逐时间步分解后可用后向归纳；LLM 不符合 | 替代设定 |

**结论**：本文的主定理没有用“全局最优”或“PL”这类强假设来回避一般性；它诚实地给出一般情形下的 stationarity，并在 bandit/contextual bandit/gradient dominance 等可检验的特殊情形下升级为全局收敛。反例表明，任何更强的声明都需要额外的探索或 landscape 假设。
