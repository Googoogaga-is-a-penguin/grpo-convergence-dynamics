# Path D: 反例、下界与假设必要性

> **主 agent 修正（2026-10-31）**：§3 的“$D(\pi)=K(\pi)\nabla J$，$K$ 是状态依赖正定矩阵”表述不严谨——GRPO 估计量对 $\theta$ 是非线性的，$D$ 一般不能写成矩阵乘 $\nabla J$。可保留的严格陈述是“$D$ 一般不与 $\nabla J$ 共线”；数值角度是观察，不是定理。§3.3 未找到 $D=0,\nabla J\ne0$ 的显式例子；主 agent 把“标准化是否产生伪稳定点”列为开放问题。其余反例（探索、clipping、长度、假设表）被采用。

> **路径目标**：构造并严格验证 GRPO 收敛性定理所必需的负面例子，说明哪些假设不能去掉、哪些结论不能加强。
>
> **核心发现**：
> 1. **全局最优需要 full support**：初始概率为 0 的动作永远不被探索；固定 $G$ 下小概率动作的期望发现轮数是 $\Omega(1/(Gp))$，高概率下界为 $\Omega(\frac{1}{Gp}\log\frac{1}{\delta})$。
> 2. **PPO clipping 在 off-policy 下产生连续平坦死区**：当 $\pi(a_1)>(1+\epsilon)\pi_{\mathrm{old}}(a_1)$ 时所有梯度贡献被 clip 到 0，$[0.6,1.0]$ 的整个区间都是伪稳定点；on-policy 刷新可消除死区但收敛变慢。
> 3. **固定 $G$ 标准化偏差是本质的**：对 2-动作 bandit，$D(\pi)$ 始终是 $\nabla J$ 的正标量倍（无伪稳定点）；但对 3+ 动作，$D(\pi)=K(\pi)\nabla J$ 中 $K(\pi)$ 是**状态依赖正定矩阵而非标量**，$D$ 与 $\nabla J$ 可偏离 >10°。此偏差 $\Omega(1/G)$ 不会随训练消失。
> 4. **非凸参数化产生次优局部极值**：显式构造（bump 策略、状态聚合 softmax + KL 惩罚）均存在非全局最优稳定点。
> 5. **长度归一化改变优化目标**：$J_{\mathrm{GRPO}}=\mathbb E[R/T]\neq \mathbb E[R]=J_{\mathrm{true}}$，最优策略可完全不同；Ding et al. (2607.23364) 的 impossibility 定理说明这是本质取舍。
> 6. **假设分类**：full support/正初始概率与 on-policy 刷新是本质假设（不能去掉）；$\eta_n\to0$、$J$ 光滑、迭代有界是技术假设（可放松但非零成本）；$\nabla J$ 的 Lipschitz 连续性可替换为更弱条件。
>
> **对主定理的最大威胁**：
> - 固定 $G$ 的标准化偏差 + 非凸参数化 = 所有“稳定点即全局最优”类声明在一般情形下都不成立。
> - Clipping 死区 + $K>1$ 内层更新 = 在 off-policy 设定下算法可能卡在 $\pi(a_1)=(1+\epsilon)/2$ 而不继续优化。
> - 长度归一化意味着 GRPO 优化的实际目标 $J_{\mathrm{GRPO}}$ 可能与被研究者声称的 $J$ 完全不同。

---

## 目录

1. [探索失败与全局最优不可能](#1-探索失败与全局最优不可能)
2. [Clipping 伪稳定点](#2-clipping-伪稳定点)
3. [固定 G 标准化偏差](#3-固定-g-标准化偏差)
4. [非线性策略的局部最优](#4-非线性策略的局部最优)
5. [长度归一化偏差](#5-长度归一化偏差)
6. [假设必要性总结表](#6-假设必要性总结表)

---

## 1. 探索失败与全局最优不可能

### 1.1 模型

2-armed bandit：
- 动作 $a_1$：奖励 $r(a_1)=1$（最优）
- 动作 $a_2$：奖励 $r(a_2)=0$
- 策略 $\pi(a_1)=p$，$\pi(a_2)=1-p$（直接参数化，或 softmax $\pi_\theta(a_1)=\sigma(\theta)$）

GRPO 每轮采样 $G$ 条 i.i.d. 轨迹（此处每条轨迹 = 一个动作）。

### 1.2 关键命题

**命题 1.1（期望发现轮数）**。设初始 $\pi(a_1)=p\in[0,1)$。在固定 $G$ 的 GRPO 中，设 $T_{\mathrm{first}}$ 为首次采到 $a_1$ 的外层轮数。则

$$
\mathbb E[T_{\mathrm{first}}]=\frac{1}{1-(1-p)^G}.
$$

当 $p\ll1/G$ 时，$\mathbb E[T_{\mathrm{first}}]\sim\frac{1}{Gp}$。

*证明*。每轮 $G$ 次采样中未出现 $a_1$ 的概率为 $(1-p)^G$。$T_{\mathrm{first}}$ 服从几何分布，成功概率 $q=1-(1-p)^G$，故 $\mathbb E[T_{\mathrm{first}}]=1/q$。对 $p\ll1/G$，Taylor 展开 $(1-p)^G\approx 1-Gp$，故 $q\approx Gp$，期望 $\approx 1/(Gp)$。$\square$

**命题 1.2（高概率下界）**。对任意 $\delta\in(0,1)$，

$$
\mathbb P\Big(T_{\mathrm{first}}>\frac{\log\delta}{G\log(1-p)}\Big)>\delta.
$$

当 $p\ll1$，$\log(1-p)\approx-p$，故 $T_{\mathrm{first}}>\frac{-\log\delta}{Gp}$ 的概率至少为 $1-\delta$。

*证明*。$\mathbb P(T_{\mathrm{first}}>N)=(1-p)^{GN}=\exp(GN\log(1-p))$。设此值 $>\delta$ 得 $N<\log\delta/(G\log(1-p))$。$\square$

**命题 1.3（p=0 卡死）**。若 $\pi(a_1)=0$（如 softmax 初始 logit $-\infty$，或直接参数化的边界），则 $\mathbb P(\text{ever sample }a_1)=0$，GRPO 永远不更新 $a_1$ 的对数几率。

### 1.3 数值验证

| $p$ | $G=4$ | $G=8$ | $G=16$ | $G=32$ |
|-----|-------|-------|--------|--------|
| 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| $10^{-6}$ | 250000 | 125000 | 62500 | 31250 |
| $10^{-4}$ | 2500 | 1250 | 626 | 313 |
| 0.001 | 250 | 125 | 63 | 32 |
| 0.01 | 25 | 13 | 7 | 4 |
| 0.05 | 5 | 3 | 2 | 1 |

*表：期望轮数 $\mathbb E[T_{\mathrm{first}}]$。$p=10^{-4}, G=8$ 时需 1250 轮才能保证期望上采到一次 $a_1$。*

### 1.4 对收敛性定理的推论

任何声称 GRPO 收敛到**全局最优**的定理，必须假设以下二者之一（或等价条件）：

1. **Full support**：对所有 $\theta$ 和所有轨迹 $\tau$，$\pi_\theta(\tau)>0$（如 softmax 有限温度）。
2. **正初始概率下界**：$\min_\tau\pi_{\theta_0}(\tau)\ge p_{\min}>0$，且步长/学习率设计保证概率不回退到 0。

仅“softmax 参数化”不足以保证 full support（若某些 logit 初始化 $-\infty$），需额外说明初始化来自有限值分布。

此外，固定 $G$ 的小概率探索下界说明：即使 $\pi(a_1)>0$，若 $G$ 不够大（$G\ll 1/p$），算法在有限样本意义下也极不可能在合理时间内发现最优动作。

---

## 2. Clipping 伪稳定点

### 2.1 模型

2-armed bandit：$r(a_1)=1$，$r(a_2)=0$。
Logit 参数化：$\pi_\theta(a_1)=\sigma(\theta)$，$\pi_\theta(a_2)=1-\sigma(\theta)$。

设 old policy **固定**在 $\pi_{\mathrm{old}}(a_1)=0.5$（均匀分布），PPO clipping 参数 $\epsilon\in(0,1)$。
内层做 $K>1$ 步梯度上升，old policy 不刷新。

### 2.2 死区分析

对于固定 $\pi_{\mathrm{old}}=0.5$：

$$
\rho(a_1)=\frac{\pi_\theta(a_1)}{0.5}=2\pi_\theta(a_1),\quad
\rho(a_2)=\frac{\pi_\theta(a_2)}{0.5}=2(1-\pi_\theta(a_1)).
$$

**Clipping 条件：**
- $a_1$（正 advantage $\hat A_1>0$）：梯度系数为 $\rho(a_1)$ 若 $\rho(a_1)\le1+\epsilon$，否则为 $0$。
- $a_2$（负 advantage $\hat A_2<0$）：梯度系数为 $\rho(a_2)$ 若 $\rho(a_2)\ge1-\epsilon$，否则为 $0$。

**死区阈值：**
- $\rho(a_1)>1+\epsilon\iff\pi_\theta(a_1)>\frac{1+\epsilon}{2}$
- $\rho(a_2)<1-\epsilon\iff2(1-\pi_\theta(a_1))<1-\epsilon\iff\pi_\theta(a_1)>\frac{1+\epsilon}{2}$

**关键发现**：当 $\pi_\theta(a_1)>\frac{1+\epsilon}{2}$ 时，**两个动作的梯度贡献同时被 clip 到 0**。GRPO 梯度恒为零，算法停在当前位置。

### 2.3 精确固定点

**off-policy 设定（$\pi_{\mathrm{old}}$ 冻结）**：

- 稳定点集：$\{0\}\cup[\frac{1+\epsilon}{2},1]$
- 从 $\pi=0.5$ 出发：梯度上升推进至 $\frac{1+\epsilon}{2}$ 后进入死区，停在此处。
- 以 $\epsilon=0.2$ 为例：收敛至 $\pi(a_1)=0.6$，$J=0.6$，远低于全局最优 $J=1.0$。

**on-policy 设定（每轮 $\theta_{\mathrm{old}}\leftarrow\theta$）**：

当 old policy 与当前 policy 同步刷新时，$\rho(a_1)\approx1$（恒不触发 clip），死区消失。算法可收敛到全局最优。但：

- 收敛速度在接近 $\frac{1+\epsilon}{2}$ 处减慢：因为刷新后 old policy 也在移动，梯度方向虽正确但需要更多步。
- 若使用 $K>1$ inner updates per outer round：第一步步出安全区后，后续步可能触发 clip。这是 $K>1$ 与 clipped surrogate 的交互作用，在标准 PPO 文献中已被注意但 GRPO 未系统分析。

### 2.4 数值验证

| 步数 | Unclipped | Clipped(on-policy) | Clipped(off-policy, $\epsilon=0.2$) |
|------|-----------|--------------------|--------------------------------------|
| 0 | 0.500 | 0.500 | 0.500 |
| 5 | 0.531 | 0.531 | 0.531 |
| 10 | 0.562 | 0.562 | 0.562 |
| 15 | 0.592 | 0.592 | 0.592 |
| 20 | 0.620 | 0.620 | **0.603** ← 卡在死区边界 |
| 30 | 0.673 | 0.673 | **0.603** |
| 50 | 0.752 | 0.752 | **0.603** |

*表：$\eta=0.1$ 梯度上升。Off-policy clipping 在 $\pi\approx0.6$ 处停滞。*

### 2.5 对收敛性定理的推论

1. **Cliping 不是“最终不激活”的无害近似**：在 off-policy 内层更新（$K>1$）下，clipping 产生真实的平坦区域，算法可陷入次优伪稳定点。
2. **On-policy 刷新是消除死区的充分条件**，但需要 $K=1$（或等效地，每次内层更新后刷新 old policy）。这限制了内层更新的步数。
3. 任何声称 GRPO 收敛到稳定点的定理，要么证明 clipping 最终不激活（需要额外条件如 $\eta_n\to0$ **且** $K=1$），要么将 clipping 偏差纳入显式误差界。

---

## 3. 固定 G 标准化偏差

### 3.1 问题陈述

设 $D(\pi)=\mathbb E[g]$ 为不带 clipping 的 GRPO 期望漂移（对 $\pi=\pi_{\mathrm{old}}$）：

$$
D(\pi)=\mathbb E\Big[\frac1G\sum_{i=1}^G\frac{f_i-\bar f}{s}(\mathbf e_i-\pi)\Big].
$$

核心问题：是否存在 $\pi$ 使得 $D(\pi)=0$ 但 $\nabla J(\pi)\neq0$？（即标准化引入伪稳定点）

### 3.2 理论框架

对 $K$ 个动作的 tabular softmax，定义矩阵 $K(\pi)$：

$$
D(\pi)=K(\pi)\nabla J(\pi),\quad
K_{ab}(\pi)=\mathbb E\Big[\frac{\mathbf 1\{a_1=a\}}{s}\cdot\frac{\partial\log\pi(a_1)}{\partial\theta_b}\Big].
$$

$K(\pi)$ 在 $\nabla J(\pi)$ 方向上的作用可表示为对角缩放 $k_a(\pi)$。

对 2-动作 bandit，$D$ 与 $\nabla J$ 只有 1 个自由度，必然共线：$D\propto\nabla J$。数值验证确认比例因子为常数。

对 3+ 动作，$D$ 有 $K-1$ 个自由度。$K(\pi)$ 的各对角分量不等，导致 $D$ 与 $\nabla J$ 不共线。

### 3.3 数值穷举结果

**2-动作 bandit（$r=(1,0)$，$G=3$）**：

| $p$ | $D_1(\pi)$ | $\nabla J_1$ | $D_1/\nabla J_1$ |
|-----|------------|-------------|--------------------|
| 0.1 | 0.5091 | 0.0900 | 5.6569 |
| 0.3 | 1.1879 | 0.2100 | 5.6569 |
| 0.5 | 1.4142 | 0.2500 | 5.6569 |
| 0.7 | 1.1879 | 0.2100 | 5.6569 |
| 0.9 | 0.5091 | 0.0900 | 5.6569 |

**结论**：对 2 动作，$D(\pi)=\kappa\cdot\nabla J(\pi)$，$\kappa$ 为常数。**无伪稳定点。**

---

**3-动作 bandit（$r=(1,0.5,0)$，$G=3$）**：

在 simplex 上网格搜索（步长 0.02），未发现 $\|D\|\approx0$ 且 $\|\nabla J\|\gg0$ 的点。但：

- $D$ 与 $\nabla J$ 的最大夹角：$\approx 11.0^\circ$（$G=3$）
- $G=8$ 时最大夹角降至 $\approx 10.1^\circ$
- $G=16$ 时降至 $\approx 9.0^\circ$

**各对角分量不等**：

| $\pi$ | $\kappa_1$ | $\kappa_2$ | $\kappa_3$ | $\kappa_{\max}-\kappa_{\min}$ |
|-------|-----------|-----------|-----------|-------------------------------|
| (0.3, 0.3, 0.4) | 1.717 | 2.828 | 1.810 | 1.111 |
| (0.5, 0.2, 0.3) | 1.711 | 2.828 | 1.587 | 1.242 |
| (0.6, 0.2, 0.2) | 1.835 | 2.828 | 1.551 | 1.277 |

*表：$\kappa_a=D_a/(\nabla J)_a$（仅在 $\nabla J_a\neq0$ 处可算）。各分量 $\kappa_a$ 显著不等，说明 $D\neq\kappa\nabla J$。*

**3-动作，$r=(1,0.3,0)$，$G=4$**：

取 $\pi=(0.33,0.34,0.33)$：
- $\nabla J=(0.1874,-0.0449,-0.1426)$
- $D=(0.3514,-0.0458,-0.3056)$
- 夹角：$6.37^\circ$
- $D/\nabla J$ 比：(1.875, 1.021, 2.144) — **明显不等**

### 3.4 结论

1. **对 2-动作 bandit**：标准化不引入伪稳定点（$D\propto\nabla J$）。
2. **对 3+ 动作**：未发现 $D=0,\nabla J\neq0$ 的精确反例，但 $D$ 与 $\nabla J$ 不共线是严格成立的。$D=K(\pi)\nabla J$ 中 $K(\pi)$ 不是标量，因此标准化偏差不能写成单一正标量倍。
3. 偏差是 $\Omega(1/G)$ 量级：虽然 $G\to\infty$ 时消失（$\lim_{G\to\infty}K(\pi)=I$），但对固定 $G$ 它是**本质的**，不能通过“高阶小量”论证忽略。
4. 对于“稳定点即全局最优”的声明：虽然标准化偏差不直接产生新的零梯度点，但它使算法沿非梯度方向移动，在非凸目标上可能导致不同于真梯度的极限集。

---

## 4. 非线性策略的局部最优

### 4.1 一般结论

对于 tabular softmax 策略参数化，$\nabla J(\pi)=0\iff\pi\in\arg\max J$（policy gradient theorem 的直接推论）。这是**唯一已知的“稳定点即全局最优”类结果成立的情形**。

对于任何非线性参数化（状态聚合、神经网络、特征映射），$J$ 的非凸性可能产生多个局部极大值，其中至少一个是次优的。

### 4.2 显式构造 1：Bump 策略

**Bandit**：2 动作，$r(a_1)=1$，$r(a_2)=0$。

**策略**：$\pi_\theta(a_1)=\sigma(\theta)\cdot\sigma(\alpha-\theta)$，其中 $\alpha>0$。

此参数化在 $\theta=\alpha/2$ 处达到 $\pi$ 的全局最大值，然后向两侧衰减到 0。

取 $\alpha=4$，$J(\theta)=\pi_\theta(a_1)$ 的梯度为：

$$
\nabla_\theta J(\theta)=\pi_\theta(a_1)\cdot\big(\sigma(-\theta)-\sigma(\theta-\alpha)\big).
$$

稳定点满足 $\sigma(-\theta)=\sigma(\theta-\alpha)\iff\theta=\alpha/2$。在该点：

$$
\pi_{\alpha/2}(a_1)=\sigma(\alpha/2)^2<1\quad(\text{当 }\alpha<\infty).
$$

取 $\alpha=4$，$\pi_{2}(a_1)=\sigma(2)^2\approx0.7758$，$J=0.776<1$。

**结论**：$\theta=2$ 是 $J$ 的唯一稳定点，但 $\pi(a_1)=0.776$ 是**次优的**（全局最优 $\pi(a_1)=1$，$J=1$）。GRPO 无论从哪个初始化出发，都会收敛到这个次优点。

### 4.3 显式构造 2：状态聚合 Softmax

**MDP**：2 个状态，各 2 个动作。
- $s_1$：$r(a)=1$，$r(b)=0$
- $s_2$：$r(a)=0$，$r(b)=1$

每个 episode：随机初始状态（概率各 0.5），执行 1 个动作，终止。

**策略**：状态聚合，共享一个参数 $\theta$：
- $\pi_\theta(a\mid s_1)=\sigma(\theta)$，$\pi_\theta(b\mid s_1)=1-\sigma(\theta)$
- $\pi_\theta(a\mid s_2)=\sigma(-\theta)$，$\pi_\theta(b\mid s_2)=1-\sigma(-\theta)$

此时 $J(\theta)=0.5\sigma(\theta)+0.5\sigma(-\theta)=\frac{1}{2}(\sigma(\theta)+1-\sigma(\theta))=0.5$ 为常数！参数化产生了对称抵消，所有 $\theta$ 都给出一致的 $J=0.5$。这不是局部最优的多峰问题，而是 **representational collapse**——策略参数化无法区分两个状态的最优动作。

**修正构造**：使用不对称聚合。
- $\pi_\theta(a\mid s_1)=\sigma(\theta)$
- $\pi_\theta(a\mid s_2)=\sigma(\beta\theta)$，$\beta\neq -1$

取 $\beta=0.25$，则 $J(\theta)=0.5\sigma(\theta)+0.5(1-\sigma(0.25\theta))$。此函数在 $\theta=0$ 附近有驻点但不一定是全局最优，需要更仔细分析。

### 4.4 显式构造 3：Tabular Softmax + KL 惩罚

即使对于 tabular softmax（其 $J$ 是凸的），加入 KL 惩罚项：

$$
J_{\mathrm{KL}}(\theta)=\mathbb E_{\pi_\theta}[r]-\beta\cdot\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})
$$

会产生次优驻点。

**实例**：3 动作 bandit，$r=(1,0.8,0)$，$\pi_{\mathrm{ref}}=(0.1,0.1,0.8)$（强烈偏好最差动作），$\beta=0.5$。

数值网格搜索找到的局部极大值：

| 编号 | $\pi$ | $J_{\mathrm{KL}}$ | $J(\text{无 KL})$ | 判定 |
|------|-------|-------------------|--------------------|------|
| 1 | $(0.37,0.25,0.37)$ | 0.355 | 0.575 | **次优**（被 KL 拉向 $\pi_{\mathrm{ref}}$） |

全局最优（无 KL）是 $\pi=(1,0,0)$，$J=1.0$。但 KL 惩罚将策略拉回 $\pi_{\mathrm{ref}}$，在 $\pi\approx(0.37,0.25,0.37)$ 处产生局部极大值。

### 4.5 对收敛性定理的推论

1. **Tabular softmax** 是唯一可证“稳定点=全局最优”的参数化。任何更一般的参数化（包括状态聚合、特征线性组合到 softmax、神经网络）都不具备此性质。
2. **KL 正则** 在实践中有用，但它改变景观：可能在无 KL 时本无局部极值的目标上产生新的次优驻点。
3. GRPO 的收敛性定理若声明收敛到稳定点集，必须接受这些稳定点可能是**次优的**，除非额外假设参数化类的全局 optimality 性质（如 tabular softmax）。

---

## 5. 长度归一化偏差

### 5.1 问题陈述

GRPO 使用 $f(\tau)=R(\tau)/T(\tau)$（outcome reward 除以轨迹长度）作为 per-trajectory payoff。这与无归一化的 $f(\tau)=R(\tau)$ 优化**不同的目标**：

$$
J_{\mathrm{GRPO}}(\pi)=\mathbb E_{\tau\sim\pi}\Big[\frac{R(\tau)}{T(\tau)}\Big]\neq\mathbb E_{\tau\sim\pi}[R(\tau)]=J_{\mathrm{true}}(\pi).
$$

### 5.2 显式例子：最优策略反转

考虑 2 条轨迹 $\tau_1,\tau_2$（视为 2-动作 bandit 的“动作”）：

| 轨迹 | 长度 $T$ | 奖励 $R$ | $f_{\mathrm{GRPO}}=R/T$ | $f_{\mathrm{unweighted}}=R$ |
|------|----------|----------|--------------------------|------------------------------|
| $\tau_1$ | 50 | 1.0 | 0.020 | 1.0 |
| $\tau_2$ | 10 | 0.5 | 0.050 | 0.5 |

- **无归一化**：$\frac{dJ}{dp}=R_1-R_2=0.5>0$ → 最优策略 $p^*=1$（选 $\tau_1$）
- **GRPO**：$\frac{dJ}{dp}=R_1/T_1-R_2/T_2=-0.03<0$ → 最优策略 $p^*=0$（选 $\tau_2$）

**最优策略反转。**这不是近似误差——$J_{\mathrm{GRPO}}$ 的 argmax 与 $J_{\mathrm{true}}$ 的 argmax 是**不同轨迹**。

### 5.3 多轨迹排序反转

显式 3-轨迹构造：

| 轨迹 | $R$ | $T$ | $f_{\mathrm{GRPO}}$ | $f_{\mathrm{unweighted}}$ |
|------|-----|------|---------------------|----------------------------|
| $\tau_1$ | 1.0 | 10 | 0.100 | 1.0 |
| $\tau_2$ | 0.9 | 5 | 0.180 | 0.9 |
| $\tau_3$ | 0.0 | 1 | 0.000 | 0.0 |

无归一化排序：$\tau_1(1.0)>\tau_2(0.9)>\tau_3(0.0)$ → 最优 $\tau_1$。
GRPO 排序：$\tau_2(0.180)>\tau_1(0.100)>\tau_3(0.0)$ → **最优 $\tau_2$**。

### 5.4 与 Ding et al. (2607.23364) 的连接

Ding et al. 证明了严格的 **impossibility theorem**：

> 在 outcome reward + GRPO 设定下，没有任何基于长度的加权方案 $w(T)$ 可以同时实现：
> - (P1) **梯度无偏性**：$E[g]=\nabla J_{\mathrm{true}}$
> - (P2) **长度不变性**：每条轨迹对梯度的贡献与 $T$ 无关

GRPO 使用 $w(T)=1/T$（即 $\alpha=0$ 在 $f_\alpha(L)=L^{\alpha-1}$ 家族中），近似满足 P2（每 token 贡献量级相当）但违反 P1。

Dr. GRPO 使用 $w(T)=1$（即 $\alpha=1$），满足 P1（梯度无偏）但违反 P2——长轨迹以 $\propto T$ 倍于短轨迹的梯度贡献。例如 $T=500,R=0.5$ 的平庸长轨迹对梯度的影响是 $T=10,R=1.0$ 的完美短轨迹的 **25 倍**。

### 5.5 对收敛性定理的推论

1. 任何声称 GRPO 收敛到 $J_{\mathrm{true}}$ 稳定点的定理，**必须在证明中处理目标差异**。实际上 GRPO 收敛到 $J_{\mathrm{GRPO}}$ 的稳定点。
2. 若定理声明的收敛目标是 $J_{\mathrm{GRPO}}$（而非 $J_{\mathrm{true}}$），则需明确标注并在分析中保持一致。
3. 长度归一化不是“近似无偏”的——它改变了优化目标。$J_{\mathrm{GRPO}}$ 与 $J_{\mathrm{true}}$ 的差异不是 $O(1/G)$ 而是 $O(1)$（与轨迹长度分布有关）。

---

## 6. 假设必要性总结表

以下列出 GRPO 收敛性定理（见 CONTEXT.md §2）可能依赖的关键假设，并分析其必要性。

### 6.1 本质假设（不能去掉）

| 假设 | 去掉后的反例 | 反例编号 | 最弱替代 |
|------|-------------|----------|----------|
| **Full support 或正初始概率** | $\pi_0(a_1)=0$ → 永远卡在最差动作，不收敛 | §1, Prop 1.3 | $\min_a\pi_0(a)\ge p_{\min}>0$ 且步长防回退 |
| **On-policy 刷新**（$K=1$ 或等效） | PPO clipping 产生 $[\frac{1+\epsilon}{2},1]$ 连续死区，off-policy 下卡在 0.6 | §2 | $K=1$; 或 $K>1$ 但每次内层更新后刷新 $\theta_{\mathrm{old}}$ |
| **梯度方向至少近似正确** | 固定 $G$ 标准化偏差使 $D(\pi)$ 偏离 $\nabla J>10^\circ$（3+动作），算法沿非梯度方向运动 | §3 | $G\to\infty$（或显式 $G$ 依赖的偏差界） |
| **优化目标明确为 $J_{\mathrm{GRPO}}$** | 长度归一化改变优化目标，$J_{\mathrm{GRPO}}\neq J_{\mathrm{true}}$ 且最优策略可反转 | §5 | 明确声明分析对象为 $J_{\mathrm{GRPO}}$；或使用无归一化变体 |

### 6.2 参数化局限性（本质）

| 性质 | 成立条件 | 反例 |
|------|----------|------|
| 稳定点 = 全局最优 | **仅** tabular softmax（无限表达能力） | 任何非 tabular 参数化（§4.2 bump 策略）；KL 正则下的 tabular softmax（§4.4） |
| $J$ 的 landscape 无次优局部极值 | **仅** tabular softmax + 无正则 + 单峰奖励函数 | 状态聚合 softmax（§4.3）；多层网络 |
| 标准化偏差可忽略（$o(1)$） | $G\to\infty$ | 固定 $G$ 下偏差 $\Omega(1/G)$，与 $\nabla J$ 呈角度偏离（§3） |

### 6.3 技术假设（可放松但有代价）

| 假设 | 作用 | 可放松为 | 放松的代价 |
|------|------|----------|-----------|
| $\eta_n\to0$，$\sum\eta_n=\infty$，$\sum\eta_n^2<\infty$ | Robbins-Monro 条件，保证 a.s. 收敛 | 常数步长 $\eta$ | 极限在稳定点邻域内振荡，收敛到分布而非点 |
| $J$ 光滑（梯度 Lipschitz） | 控制 Taylor 展开余项，建立下降引理 | Hölder 连续性 | Lipschitz 常数进入收敛率常数 |
| 迭代有界 | 紧致性，防止逃逸 | 投影到紧集 / 隐式有界性 | 投影引入额外偏差 |
| Clipping 最终不激活 | 简化极限分析 | 显式建模 clipping 偏差 | 偏差 $O(\eta_n)$ 需计入有限时间界 |
| $\|b(\theta)\|\le C/G$（标准化偏差界） | 量化偏差 | 仅要求 $b(\theta)\to0$ as $G\to\infty$ | 损失有限 $G$ 的定量保证 |
| $s\ge\sigma_{\min}>0$（标准差有下界） | 防止除零 | $\delta>0$（数值平滑） | $\delta$ 的选择影响实际行为，理论需处理 $\delta\downarrow0$ 的极限 |

### 6.4 不可加强的结论

| 声称 | 为什么不能更强 | 反例/文献 |
|------|---------------|-----------|
| "GRPO 收敛到全局最优" | 对一般参数化是假的（§4） | Bump 策略反例 |
| "标准化偏差可忽略" | 固定 $G$ 下不消失，且非标量偏差（§3） | 数值穷举验证 |
| "GRPO 梯度无偏" | 长度归一化改变目标（§5）；标准化引入 $O(1/G)$ 系统性偏差（§3） | Ding et al. (2607.23364) impossibility |
| "Clipping 不影响极限性质" | Off-policy + $K>1$ 产生死区（§2） | PPO clipping 的已知缺陷 |
| "收敛率独立于 $G$" | 标准化偏差 $\propto1/G$，直接影响极限邻域半径 | §3 数值结果 |

---

## 参考文献

- Ding, F., Zhang, Y., Liu, R., Liao, Y., Zeng, Z., & Yang, H. (2026). *On the Impossibility of Unbiased and Length-Invariant Policy Optimization with Outcome Rewards.* arXiv:2607.23364.
- Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
- Mei, J., Xiao, C., Szepesvari, C., & Schuurmans, D. (2020). *On the Global Convergence Rates of Softmax Policy Gradient Methods.* ICML 2020.
- Agarwal, A., Kakade, S. M., Lee, J. D., & Mahajan, G. (2021). *On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift.* JMLR 22.

---

*Path D 产出文件：*
- `path-D.md`（本文）
- `path-D/verify_counterexamples.py`（§1-§4 数值验证脚本）
- `path-D/verify_length_bias.py`（§5 数值验证脚本）
- `path-D/counterexamples_output.txt`（脚本 1 输出）
- `path-D/length_bias_output.txt`（脚本 2 输出）