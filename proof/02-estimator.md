# 2. 估计量分析：群组 baseline、标准化偏差与长度权重

本章只做一件事：把 GRPO 的单步估计量 $g$ 的条件期望，精确地拆成“真实策略梯度”加“可控制偏差”。这是整个收敛证明的核心；后面的随机逼近定理只是把这个漂移结论接到迭代上。

## 2.1 终端 payoff 的 policy gradient

**引理 2.1**（policy gradient） 在 §1.2 的有限 horizon MDP 中，若 $f$ 有界且 $\pi_\theta$ 可微、full support，则

$$
\nabla J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\big[f(\tau)S(\tau)\big].
$$

**证明**：轨迹空间有限，$J(\theta)=\sum_\tau P_\theta(\tau)f(\tau)$。对 $\theta$ 求导，$\nabla P_\theta(\tau)=P_\theta(\tau)S(\tau)$（对 $\log P_\theta=\sum_t\log\pi_\theta(a_t\mid s_t)$ 求导），有限求和与求导可交换。$\square$

## 2.2 baseline 引理

**引理 2.2**（合法 baseline） 设 $b(\tau_{-i})$ 是除第 $i$ 条轨迹外其余样本的函数，与 $\tau_i$ 条件独立（给定 $\theta$ 和 old policy）。则对任意固定函数 $w(\tau_i)$，

$$
\mathbb E\big[(R_i-b(\tau_{-i}))w(\tau_i)S_i\,\big|\,\tau_{-i}\big]=\nabla J(\theta).
$$

**证明**：条件在 $\tau_{-i}$ 上，$b$ 是常数。于是

$$
\mathbb E[(R_i-b)w_iS_i\mid\tau_{-i}]=\mathbb E[R_iw_iS_i]-b\,\mathbb E[w_iS_i]=\nabla J(\theta)-b\,\nabla\mathbb E[w_i].
$$

最后一步用引理 2.1 于 $f=Rw$，以及 $\mathbb E[w_iS_i]=\nabla\mathbb E[w_i]=0$（$w_i$ 是 $\tau_i$ 的函数，不显含 $\theta$）。$\square$

> 注意：这里 $w$ 必须是**不显含 $\theta$** 的轨迹函数。GRPO 的 $1/|o_i|$ 满足这一点；如果有人在 reward 里加入了依赖 $\theta$ 的项（例如把 KL 写进 reward），需要把那一项单独处理。

## 2.3 未标准化群组均值：精确缩放

**定理 2.3**（group-mean identity） 令 $\bar R=\frac1G\sum_jR_j$，$\bar R_{-i}=\frac1{G-1}\sum_{j\ne i}R_j$。则

$$
\mathbb E\left[\frac1G\sum_{i=1}^G(R_i-\bar R)w_iS_i\right]=\left(1-\frac1G\right)\nabla J(\theta).
$$

**证明**：对每个 $i$，

$$
R_i-\bar R=R_i-\left(\frac1GR_i+\frac{G-1}{G}\bar R_{-i}\right)=\left(1-\frac1G\right)(R_i-\bar R_{-i}).
$$

由引理 2.2，$\mathbb E[(R_i-\bar R_{-i})w_iS_i]=\nabla J$。对 $i$ 求和并除以 $G$：

$$
\frac1G\sum_i\left(1-\frac1G\right)\nabla J=\left(1-\frac1G\right)\nabla J.
$$

$\square$

**解释**：群组均值 baseline 不是“近似”的策略梯度；它是**恰好**带合法 baseline 的 REINFORCE，只是整体乘了 $(1-1/G)$。这个因子是正的，等价于把步长缩小；它不影响稳定点，也不影响 tabular softmax 的全局收敛性。G=2 时因子是 $1/2$；G 越大越接近 1。

## 2.4 组内标准化：正标量预条件 + $O(1/G)$ 偏差

这是本文最关键的定量引理。定义 leave-one-out 统计量

$$
\bar R_{-i}=\frac1{G-1}\sum_{j\ne i}R_j,\qquad
s_{-i}=\sqrt{\frac1{G-1}\sum_{j\ne i}(R_j-\bar R_{-i})^2+\delta^2}.
$$

**引理 2.4**（standardization decomposition） 对 $G\ge3$、$\delta>0$，令 $\Delta_i=s-s_{-i}$。则

$$
\hat A_i=\frac{R_i-\bar R}{s}=\left(1-\frac1G\right)\frac{R_i-\bar R_{-i}}{s_{-i}}-\left(1-\frac1G\right)\frac{(R_i-\bar R_{-i})\Delta_i}{s\,s_{-i}}.
$$

并且

$$
\left|\Delta_i\right|\le\frac{R_{\max}^2+\delta^2}{G\delta}.
$$

**证明**：第一式由 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$ 和 $1/s=1/s_{-i}-\Delta_i/(ss_{-i})$ 得到。

对第二式，用平方和分解恒等式。把全组平方和按“组内 + 组间”分解：

$$
\sum_{j=1}^G(R_j-\bar R)^2=\sum_{j\ne i}(R_j-\bar R_{-i})^2+\frac{G-1}{G}(R_i-\bar R_{-i})^2.
$$

两边除以 $G$，并利用 $\sum_{j\ne i}(R_j-\bar R_{-i})^2=(G-1)(s_{-i}^2-\delta^2)$，得到

$$
s^2=\frac{G-1}{G}s_{-i}^2+\frac{G-1}{G^2}(R_i-\bar R_{-i})^2+\frac{\delta^2}{G}.
$$

因此

$$
s^2-s_{-i}^2=-\frac1Gs_{-i}^2+\frac{G-1}{G^2}(R_i-\bar R_{-i})^2+\frac{\delta^2}{G}.
$$

由 $R_j\in[0,R_{\max}]$ 和 Popoviciu 不等式，$s_{-i}^2\le R_{\max}^2/4+\delta^2\le R_{\max}^2+\delta^2$；又 $|R_i-\bar R_{-i}|\le R_{\max}$。故

$$
|s^2-s_{-i}^2|\le\frac{2(R_{\max}^2+\delta^2)}{G}.
$$

又 $s,s_{-i}\ge\delta$，所以

$$
|\Delta_i|=\frac{|s^2-s_{-i}^2|}{s+s_{-i}}\le\frac{R_{\max}^2+\delta^2}{G\delta}.
$$

$\square$

**定理 2.5**（standardized drift, fixed q） 在定理 2.3 的设定下（固定单个 prompt $q$），

$$
\mathbb E\left[\frac1G\sum_{i=1}^G\hat A_i\,w_iS_i\right]=\kappa(\theta)\nabla J(\theta)+b(\theta),
$$

其中

$$
\kappa(\theta)=\left(1-\frac1G\right)\mathbb E\left[\frac1{s_{-i}}\right]>0,
$$

并且

$$
\|b(\theta)\|\le\frac{C}{G},\qquad
C=\frac{R_{\max}\,w_{\max}\,H\,B_s\,(R_{\max}^2+\delta^2)}{\delta^3}.
$$

更精确地，$\kappa(\theta)\in[\kappa_{\min},\kappa_{\max}]$，其中

$$
\kappa_{\min}=\frac{1-1/G}{R_{\max}+\delta},\qquad
\kappa_{\max}=\frac{1-1/G}{\delta}.
$$

**证明**：由引理 2.4，

$$
\mathbb E\left[\frac1G\sum_i\hat A_iw_iS_i\right]
=\left(1-\frac1G\right)\frac1G\sum_i\mathbb E\left[\frac{(R_i-\bar R_{-i})w_iS_i}{s_{-i}}\right]
-\left(1-\frac1G\right)\frac1G\sum_i\mathbb E\left[\frac{(R_i-\bar R_{-i})w_iS_i\Delta_i}{s\,s_{-i}}\right].
$$

对第一项，条件在 $\tau_{-i}$ 上，$1/s_{-i}$ 和 $\bar R_{-i}$ 是常数；由引理 2.2，

$$
\mathbb E\left[\frac{(R_i-\bar R_{-i})w_iS_i}{s_{-i}}\right]
=\mathbb E\left[\frac1{s_{-i}}\mathbb E[(R_i-\bar R_{-i})w_iS_i\mid\tau_{-i}]\right]
=\mathbb E\left[\frac1{s_{-i}}\right]\nabla J.
$$

代回第一项得 $\kappa(\theta)\nabla J$。

对第二项，逐项取范数：

$$
\left\|\mathbb E\left[\frac{(R_i-\bar R_{-i})w_iS_i\Delta_i}{s\,s_{-i}}\right]\right\|
\le\mathbb E\left[\frac{|R_i-\bar R_{-i}|\,w_i\|S_i\|\,|\Delta_i|}{s\,s_{-i}}\right].
$$

由 $R_i,\bar R_{-i}\in[0,R_{\max}]$ 得 $|R_i-\bar R_{-i}|\le R_{\max}$；由 (A2) 得 $\|S_i\|\le HB_s$；由引理 2.4 得 $|\Delta_i|\le(R_{\max}^2+\delta^2)/(G\delta)$；由 $s,s_{-i}\ge\delta$ 得 $1/(ss_{-i})\le1/\delta^2$。因此每项不超过

$$
\frac{R_{\max}\cdot w_{\max}\cdot HB_s\cdot (R_{\max}^2+\delta^2)/(G\delta)}{\delta^2}
=\frac{R_{\max}w_{\max}HB_s(R_{\max}^2+\delta^2)}{G\delta^3}.
$$

对 $i$ 求平均并乘 $(1-1/G)\le1$，得到 $\|b(\theta)\|\le C/G$。

$\kappa$ 的上下界：$s_{-i}\le\sqrt{R_{\max}^2+\delta^2}\le R_{\max}+\delta$，故 $\kappa\ge(1-1/G)/(R_{\max}+\delta)$；$s_{-i}\ge\delta$，故 $\kappa\le(1-1/G)/\delta$。$\square$

**解读**：

1. $\kappa(\theta)$ 是**正标量**，不是矩阵。它把梯度整体缩放；在 $G$ 固定时，它相当于一个与 $\theta$ 有关的自适应步长。若 $s_{-i}$ 小（组内 reward 很接近），步长变大；若 $s_{-i}$ 大（组内差异大），步长变小。这正是“std normalization = curvature-adaptive preconditioner”的严格版本（对照 arXiv:2601.23135 的局部曲率解释）。
2. $b(\theta)$ 是**加性偏差**，量级 $O(1/G)$。它来自“用包含第 $i$ 个样本的 $s$ 去标准化第 $i$ 个样本”这一自引用。若改用 leave-one-out 的 $s_{-i}$，偏差严格为零，只剩正标量 $\kappa$。
3. 常数 $C$ 依赖 $R_{\max},w_{\max},H,B_s,\delta^{-3}$。$\delta$ 很小会让 $C$ 变大；这是数值平滑的代价，不是证明技巧。实际实现中 $\delta$ 通常取 $10^{-4}$ 量级，$C$ 可能很大；这说明“$O(1/G)$”是一个**渐近阶**，常数可能不可忽略。

## 2.4b 多 prompt 的 batch 版本（S1 修正）

定理 2.5 是**条件在固定 q 上**的结论。实际 GRPO 每轮用一批 prompt，估计量是

$$
g=\frac1B\sum_{b=1}^B g_{q_b}.
$$

对 q 取期望得到

$$
\mathbb E[g\mid\theta]
=\mathbb E_q[\kappa_q(\theta)\nabla J_q(\theta)]
+\mathbb E_q[b_q(\theta)]
=\nabla J(\theta)+\mathcal B(\theta)+\mathbb E_q[b_q],
$$

其中 $\mathcal B(\theta)=\mathbb E_q[(\kappa_q-1)\nabla J_q]$ 是难度重加权偏差。$\kappa_q$ 依赖 q 的 reward 方差，**不能**提出来变成 $\kappa(\theta)\nabla J(\theta)$。因此旧版把 batch drift 写成 $\kappa\nabla J+b$ 是 scope 错误；$O(1/G)$ 结论只在单个 q 上成立。

多 prompt 的精确反例（per-prompt std 可以精确抵消梯度）和 global-std 的有限步修复见 `08-multi-prompt.md`。核心结论：

- 标准 per-prompt std GRPO 在 `08` 的两 context 例子中 drift 恒为零，而 $\nabla J\neq0$；固定点集是整个区间；
- global-std GRPO（与当前群组独立的全局尺度）的 drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$，有限步界 $O(1/\sqrt N)$，没有 $1/G^2$ 偏差地板。

## 2.5 $G=2$、$\delta=0$ 与 leave-one-out 变体

**$G=2$**：leave-one-out 只有一个样本，$s_{-i}=\delta$，$\Delta_i=s-\delta=O(1)$，引理 2.4 的 $O(1/G)$ 界退化为 $O(1)$。这不是证明失败，而是算法本身在 $G=2$ 时确实不同：当 $R_1\ne R_2$ 时，$\hat A_1=\pm1$，标准化估计量变成 sign-based 估计，其期望一般不是 $\nabla J$ 的 $1+O(1/2)$ 倍。因此：

- $G\ge3$：定理 2.5 给出 $O(1/G)$ 偏差；
- $G=2$：使用未标准化群组均值（定理 2.3，偏差为零），或使用 leave-one-out 标准化（若定义 $s_{-i}$ 为固定先验 $\delta$，则只剩正标量，但 $\kappa$ 可能很大）。

实践中 GRPO 常用 $G=8,16,64$，$G\ge3$ 不是限制性假设；把 $G=2$ 单独列出是为了避免“所有 $G$ 统一 $O(1/G)$”的错误陈述。

**$\delta=0$**：若某个群组的所有 $R_j$ 相等，则 $s=0$，$\hat A_i=0/0$。实现的通常约定是 $\hat A_i=0$（或加一个极小数）。数学上可以把 $s$ 替换为 $\max(s,\delta)$，这与 $\delta>0$ 的平滑等价；也可以在事件 $\{s<\delta\}$ 上单独定义估计量为 0，并把该事件的概率纳入偏差界。后者会多出一个 $O(\mathbb P(s<\delta))$ 项；在 policy 接近确定性、reward 几乎常数时这一项不可忽略（见 §6.2 的探索反例）。因此主定理采用 $\delta>0$ 的显式平滑，并把 $\delta=0$ 作为“需要额外非退化条件”的情形讨论。

**leave-one-out 变体**：把 $\hat A_i$ 中的 $s$ 换成 $s_{-i}$，即

$$
\hat A_i^{\rm LOO}=\frac{R_i-\bar R}{s_{-i}}.
$$

则定理 2.5 的证明中 $\Delta_i=0$，直接得到

$$
\mathbb E\left[\frac1G\sum_i\hat A_i^{\rm LOO}w_iS_i\right]=\kappa(\theta)\nabla J(\theta),
$$

**没有加性偏差**。这不是标准 GRPO，但它是一个有用的“无偏对照算法”：它说明标准 GRPO 的 $O(1/G)$ 偏差完全来自 full-group std 的自引用，而不是 group-relative baseline 本身。第 5 章会用它来分离“baseline 的全局收敛性”与“std 的偏差”。

## 2.6 长度归一化到底优化了什么

GRPO 原始目标对每条 response 除以 $|o_i|$。在我们的记号里 $w_i=1/|o_i|$，于是

$$
J(\theta)=\mathbb E[R(\tau)w(\tau)]=\mathbb E\left[\frac{R(\tau)}{|\tau|}\right].
$$

这不是无长度加权的 $J_0(\theta)=\mathbb E[R(\tau)]$。两者一般不同；当 reward 与长度相关时，最优策略也不同。§6.5 给一个显式例子。这个观察与 arXiv:2607.23364 的 impossibility 结果一致：在 outcome reward 下，“无偏”与“长度不变”不能同时满足；GRPO 选择了近似长度不变但有偏，Dr. GRPO 选择了无偏但有长度偏差。

**重要**：定理 2.3 和 2.5 对 $J=\mathbb E[Rw]$ 成立，即使 advantage 是用 $R$ 而不是 $Rw$ 标准化的。原因是 baseline 的合法性只要求 $b(\tau_{-i})$ 与 $\tau_i$ 独立，而 $w_iS_i$ 的零均值来自 $w_i$ 是 $\tau_i$ 的固定函数。因此“用 $R$ 算 advantage、用 $1/T$ 加权 token”仍然精确地优化 $J=\mathbb E[R/T]$（未标准化时）；标准化的 $O(1/G)$ 偏差也只依赖 $R$ 的界和 $w$ 的界。这一点在文献中容易被误述为“length normalization 破坏了 policy gradient”；准确的说法是：它改变了目标，但没有破坏 score identity。

## 2.7 $J$ 的光滑性（A4 的推导）

**引理 2.7**（$J$ 的 $L$-光滑性） 在 (A2)、$|f|\le F_{\max}=R_{\max}w_{\max}$、$\Theta$ 紧下，$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)]$ 在 $\Theta$ 上 $L$-光滑，且

$$
L\le F_{\max}\big((HB_s)^2+HL_s\big).
$$

若加入 $\beta\mathrm{KL}$ 且 KL 梯度 $L_{\mathrm{KL}}$-Lipschitz，则 $L$ 再加上 $\beta L_{\mathrm{KL}}$。

**证明**：轨迹空间有限，$J(\theta)=\sum_\tau P_\theta(\tau)f(\tau)$，其中 $P_\theta(\tau)=\prod_t\pi_\theta(a_t\mid s_t)$。于是

$$
\nabla J(\theta)=\sum_\tau P_\theta(\tau)f(\tau)S(\tau),
$$

其中 $S(\tau)=\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$。再求导：

$$
\nabla^2J(\theta)=\sum_\tau P_\theta(\tau)f(\tau)\big(S(\tau)S(\tau)^\top+\nabla S(\tau)\big).
$$

由 (A2)，$\|S(\tau)\|\le HB_s$，且 $\nabla S(\tau)=\sum_t\nabla^2\log\pi_\theta(a_t\mid s_t)$ 的范数 $\le HL_s$（Lipschitz score 的 a.e. Jacobian 界，Rademacher 定理）。因此

$$
\|\nabla^2J(\theta)\|\le F_{\max}\big((HB_s)^2+HL_s\big).
$$

由中值定理，$\|\nabla J(\theta)-\nabla J(\theta')\|\le L\|\theta-\theta'\|$。KL 项由其自身的光滑常数加上。$\square$

> 这个引理就是 (A4) 中“见 §2.7”的出处。它只用到有限轨迹空间、(A2)、$f$ 有界和 $\Theta$ 紧；不需要额外的结构假设。

## 2.8 与已有工作的关系

- **TIC-GRPO**（arXiv:2508.02833）的梯度分解把 GRPO 写成“unbiased policy gradient + within-group mean bias + clipping bias”。我们的定理 2.3 是该分解中 group-mean 部分的精确版本；定理 2.5 进一步把 std normalization 的偏差分离出来，并给出显式 $O(1/G)$ 常数。TIC-GRPO 的 $O(T^2\log|V|/|G|)$ 偏差项与我们的 $C/G$ 是同一量级的不同表述；我们的贡献是把“std 自引用”单独识别出来，并给出 leave-one-out 的无偏对照。
- **U-statistic**（arXiv:2603.01162）把 GRPO 梯度写成 leave-one-out 核的 U-statistic，得到 MSE 的 $1/G$ 主项和 $1/G^2$ 余项。我们的定理 2.3 与其核分解一致；定理 2.5 的 $b(\theta)$ 对应其“二阶退化项”在单步期望中的残余。区别在于：U-statistic 关注**梯度估计的统计误差**，我们关注**算法迭代的动力学与极限集**。
- **GMC-GRPO**（arXiv:2610.01896）在异步 setting 下把 group rescaling bias 与 clipping bias 分开，并指出 group bias 随 $G\to\infty$ 消失。我们的 $O(1/G)$ 界与该结论一致；我们额外证明了在同步 on-policy、$K=1$ 时 clipping 完全不激活，因此同步 setting 的偏差主要就是 std 的 $O(1/G)$。
- **Impossibility**（arXiv:2607.23364）：我们的 $J=\mathbb E[R/T]$ 建模与该文的“长度不变 vs 无偏”权衡是同一现象的不同语言；§6.5 会用显式例子说明。
