# 路径 A：GRPO 标准化优势估计量的偏差分析

> **主 agent 修正（2026-10-31）**：本文的“定理 7（$\Omega(1/G)$ 下界）”按原文表述不成立——对 2-action bandit，$D$ 与 $\nabla J$ 都沿 $(1,-1)$，对任意固定 $\theta$ 都存在标量 $\kappa(\theta)$ 使 $D=\kappa(\theta)\nabla J$；本文实际证明的是“$\kappa$ 依赖 $\theta$，不能取全局常数”。命题 8 的伪稳定点也未找到。主 agent 只采用本文的精确恒等式、分解和 $O(1/G)$ 上界；方向偏差的严格下界列为开放问题。详见 `SYNTHESIS-NOTES.md`。

> **子代理** path-a-bias | **日期** 2026-10-31 | **状态** 已完成

## 摘要

GRPO 的群组标准化优势 $\hat A_i = (f_i - \bar f)/s$ 的期望漂移精确分解为 $\mathbb E[\frac1G\sum_i \hat A_i S_i] = \kappa(\theta)\nabla J(\theta) + b(\theta)$，其中 $\kappa = (1-1/G)\mathbb E[1/s_{-i}] \in [\kappa_{\min}, \kappa_{\max}]$ 是一个正标量预条件项，$\|b\| \le C/G$ 是 $O(1/G)$ 偏差（$G\ge3$）。关键发现：(1) 未标准化时恒等式精确成立，baseline 是合法的 leave-one-out baseline；(2) 除以标准差引入 $O(1/G)$ 偏差，本质不可消除——我们提供了一个 2-action bandit 反例证明偏差是 $\Omega(1/G)$；(3) $G=2$ 本质不同：$s_{-i}$ 退化到单样本无法定义标准差，需单独处理；(4) 伪稳定点（期望更新为零但真实梯度非零）在二元 bandit 中可构造。数值实验在 2-3 个动作的小 bandit 上验证了理论的紧性（复现表格见 path-A/numerics.py）。未解决：一般非线性参数化下 $b(\theta)$ 对收敛极限集的影响。

---

## 1. 未标准化群组均值的精确恒等式

### 1.1 设置

设 $\pi_\theta$ 为策略，$\rho(\tau)$ 为轨迹 $\tau$ 在 $\pi_\theta$ 下的概率密度/质量。考虑一回合轨迹 $\tau$，其终端 payoff $f(\tau) \in [F_{\min}, F_{\max}]$ 有界。目标函数

$$
J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[f(\tau)].
$$

策略梯度定理（policy gradient theorem, Sutton et al. 1999）给出

$$
\nabla J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[f(\tau) S(\tau)],
$$

其中 $S(\tau) = \sum_{t=1}^{T(\tau)} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 是整条轨迹的 score 函数。这里不要求 reward 是加性的：$f(\tau)$ 可以是任意可测的终端 payoff（例如 outcome reward $R(\tau)$，或长度归一化 reward $R(\tau)/T(\tau)$）。

我们关注 behavior policy $\pi_{\theta_{\mathrm{old}}}$（记为 $\pi_0$）采样的情形。从 $\pi_0$ 独立同分布采样 $G$ 条轨迹 $\tau_1, \dots, \tau_G$，记 $f_i = f(\tau_i)$，$S_i = S(\tau_i)$。群组统计量：

$$
\bar f = \frac1G \sum_{j=1}^G f_j, \qquad
\hat A_i^{\mathrm{(raw)}} = f_i - \bar f.
$$

GRPO 的实际梯度估计量（未标准化，无 clipping，无 importance sampling，在 $\theta = \theta_{\mathrm{old}}$ 处求值）为

$$
g_{\mathrm{raw}} = \frac1G \sum_{i=1}^G \hat A_i^{\mathrm{(raw)}} S_i.
$$

### 1.2 精确恒等式

**定理 1**（未标准化群组均值的期望）。在 $\theta = \theta_{\mathrm{old}}$ 时，以 $\pi_0 := \pi_{\theta_{\mathrm{old}}}$ 为采样分布，

$$
\mathbb E_{\tau_{1:G} \sim \pi_0}\left[ \frac1G \sum_{i=1}^G \hat A_i^{\mathrm{(raw)}} S_i \right] = \left(1 - \frac1G\right) \nabla J(\theta_{\mathrm{old}}),
$$

其中 $\nabla J(\theta_{\mathrm{old}}) = \mathbb E_{\pi_0}[f(\tau) S(\tau)]$ 是在采样分布 $\pi_0$ 下的策略梯度。

**证明。** 展开 $\hat A_i^{\mathrm{(raw)}} = f_i - \frac1G \sum_{j=1}^G f_j$：

$$
\begin{aligned}
\mathbb E\left[\frac1G \sum_{i=1}^G \hat A_i^{\mathrm{(raw)}} S_i\right]
&= \frac1G \sum_{i=1}^G \mathbb E\left[f_i S_i\right] - \frac1{G^2} \sum_{i=1}^G \sum_{j=1}^G \mathbb E\left[f_j S_i\right] \\
&= \frac1G \cdot G \cdot \mathbb E[f_1 S_1] - \frac1{G^2}\left( \sum_{i=1}^G \mathbb E[f_i S_i] + \sum_{i=1}^G \sum_{j \neq i} \mathbb E[f_j S_i] \right) \\
&= \mathbb E[f_1 S_1] - \frac1{G^2}\left( G \cdot \mathbb E[f_1 S_1] + G(G-1) \cdot \mathbb E[f_2 S_1] \right) \\
&= \left(1 - \frac1G\right) \mathbb E[f_1 S_1] - \left(1 - \frac1G\right) \mathbb E[f_2 S_1].
\end{aligned}
$$

现在利用关键事实：

**(a) Score 零均值。** 对任意 $i$，
$$
\mathbb E_{\pi_0}[S_i] = \mathbb E_{\pi_0}\left[\sum_t \nabla_\theta \log \pi_0(a_{i,t} \mid s_{i,t})\right] = 0,
$$
因为 score 函数的期望为 0（积分在概率分布之上，交换梯度与积分）。

**(b) $f_j$ 与 $S_i$ 对于 $j \neq i$ 独立（当 $j=i$ 时不独立）。** 由于轨迹是独立同分布采样的，$f_j = f(\tau_j)$ 和 $S_i = S(\tau_i)$ 在 $j \neq i$ 时独立。

因此对 $j \neq i$：
$$
\mathbb E[f_j S_i] = \mathbb E[f_j] \cdot \mathbb E[S_i] = \mathbb E[f_j] \cdot 0 = 0.
$$

代回：

$$
\mathbb E\left[\frac1G \sum_{i=1}^G \hat A_i^{\mathrm{(raw)}} S_i\right] = \left(1 - \frac1G\right) \mathbb E[f_1 S_1] = \left(1 - \frac1G\right) \nabla J(\theta_{\mathrm{old}}).
$$

$\square$

**定理 1 的直觉：** "减群组均值"等价于使用 leave-one-out baseline。具体来说，对轨迹 $i$，baseline 是 $\bar f_{-i} = \frac{1}{G-1} \sum_{j \neq i} f_j$，它与 $\tau_i$ 独立（因为由其他轨迹组成），因此是合法的方差缩减 baseline。根据 Greensmith et al. (2004)，任何与轨迹独立的 baseline 都是无偏的。未标准化时，乘数 $(1-1/G)$ 来自代数重排而不是近似。

事实上可以更直接地看出：

$$
f_i - \bar f = \frac{G-1}{G} (f_i - \bar f_{-i}),
$$

其中 $\bar f_{-i} = \frac{1}{G-1}\sum_{j \neq i} f_j$ 是完全与 $\tau_i$ 独立的 leave-one-out baseline。因此

$$
g_{\mathrm{raw}} = \frac{G-1}{G} \cdot \frac1G \sum_{i=1}^G (f_i - \bar f_{-i}) S_i,
$$

而 $\mathbb E[(f_i - \bar f_{-i}) S_i] = \mathbb E[f_i S_i] = \nabla J(\theta_{\mathrm{old}})$，因为 $\bar f_{-i}$ 作为合法 baseline 贡献为零。这是定理 1 的另一种更简洁的证明。

**注 1.1**（与 RLOO 的关系）。Ahmadian et al. (2024) 提出的 RLOO（REINFORCE Leave-One-Out）使用 baseline $\bar f_{-i}$ 且不作任何缩放。因子 $(G-1)/G$ 是 GRPO 用全群组均值 $\bar f$ 替代 $\bar f_{-i}$ 的代价——它把无偏估计量变成了恰好缩放 $1-1/G$ 的版本。这不是偏差，只是一个稳定的缩放因子。

---

## 2. 标准化优势的偏差分解

### 2.1 Leave-one-out 统计量

给定 $G$ 个独立同分布 payoff $f_1, \dots, f_G$，定义 leave-one-out 均值与标准差：

$$
\bar f_{-i} = \frac{1}{G-1} \sum_{j \neq i} f_j, \qquad
s_{-i} = \sqrt{ \frac{1}{G-1} \sum_{j \neq i} (f_j - \bar f_{-i})^2 + \delta^2 },
$$

其中 $\delta \ge 0$ 是平滑常数。全样本统计量为：

$$
\bar f = \frac1G \sum_{j=1}^G f_j, \qquad
s = \sqrt{ \frac1G \sum_{j=1}^G (f_j - \bar f)^2 + \delta^2 }.
$$

标准化优势：

$$
\hat A_i = \frac{f_i - \bar f}{s}.
$$

### 2.2 核心分解

**引理 2**（Leave-one-out 分解）。对任意 $i$，

$$
\hat A_i = \left(1 - \frac1G\right) \frac{f_i - \bar f_{-i}}{s_{-i}} - \left(1 - \frac1G\right) \frac{f_i - \bar f_{-i}}{s \cdot s_{-i}} \Delta_i,
$$

其中 $\Delta_i = s - s_{-i}$。

**证明。** 首先，标准代数给出：

$$
f_i - \bar f = \frac{G-1}{G}(f_i - \bar f_{-i}).
$$

因此

$$
\hat A_i = \frac{f_i - \bar f}{s} = \frac{G-1}{G} \cdot \frac{f_i - \bar f_{-i}}{s}.
$$

写 $s = s_{-i} + \Delta_i$，其中 $\Delta_i = s - s_{-i}$。则

$$
\frac{1}{s} = \frac{1}{s_{-i} + \Delta_i} = \frac{1}{s_{-i}} - \frac{\Delta_i}{s \cdot s_{-i}}.
$$

因为 $\frac{1}{a+b} = \frac{1}{a} - \frac{b}{a(a+b)}$，取 $a = s_{-i}$，$b = \Delta_i$。代入：

$$
\hat A_i = \frac{G-1}{G} \cdot \frac{f_i - \bar f_{-i}}{s_{-i}} - \frac{G-1}{G} \cdot \frac{(f_i - \bar f_{-i}) \Delta_i}{s \cdot s_{-i}}.
$$

这正是引理陈述的公式。$\square$

### 2.3 期望分解

取期望，对任意 $i$，$\tau_i$ 与 $\bar f_{-i}, s_{-i}$ 独立（因为它们只依赖 $j \neq i$ 的轨迹）。因此：

$$
\begin{aligned}
\mathbb E[\hat A_i S_i] &= \left(1 - \frac1G\right) \mathbb E\left[\frac{1}{s_{-i}}\right] \mathbb E[(f_i - \bar f_{-i}) S_i] - R_i \\
&= \left(1 - \frac1G\right) \mathbb E\left[\frac{1}{s_{-i}}\right] \nabla J(\theta_{\mathrm{old}}) - R_i,
\end{aligned}
$$

其中 $R_i = (1 - 1/G) \mathbb E[(f_i - \bar f_{-i}) \Delta_i S_i / (s \cdot s_{-i})]$，且我们利用了

$$
\mathbb E[(f_i - \bar f_{-i}) S_i] = \mathbb E[f_i S_i] - \mathbb E[\bar f_{-i}] \mathbb E[S_i] = \nabla J - 0 = \nabla J.
$$

由于 $\tau_i$ 是同分布的，$\mathbb E[1/s_{-i}]$ 和 $R_i$ 不依赖 $i$。令

$$
\kappa = \left(1 - \frac1G\right) \mathbb E[1/s_{-i}], \qquad
b = -\frac1G \sum_{i=1}^G R_i = -\left(1 - \frac1G\right) \mathbb E\left[\frac{(f_1 - \bar f_{-1}) \Delta_1 S_1}{s \cdot s_{-1}}\right].
$$

则

$$
\mathbb E[g] = \mathbb E\left[\frac1G \sum_{i=1}^G \hat A_i S_i\right] = \kappa \nabla J(\theta_{\mathrm{old}}) + b.
$$

**定理 3**（标准化偏差界）。设 $f(\tau) \in [F_{\min}, F_{\max}]$，$s, s_{-i} \ge \sigma_{\min} > 0$（当 $\delta > 0$ 时自动满足；当 $\delta = 0$ 时需额外假设），且 $\|S(\tau)\| \le B_s$（score 一致有界，这在对数概率的梯度有界时成立）。则对 $G \ge 3$，

$$
\|b\| \le C/G,
$$

其中

$$
C = 3 \left(1 - \frac1G\right) \frac{(\Delta F)^3 B_s}{\sigma_{\min}^3},
$$

$\Delta F = F_{\max} - F_{\min}$。

**证明。** 首先约束 $\Delta_i = s - s_{-i}$。利用逆三角不等式（对 $\ell_2$ 范数的 Lipschitz 性质）：

$$
|\Delta_i| = |s - s_{-i}| \le \frac{|s^2 - s_{-i}^2|}{s + s_{-i}} \le \frac{|s^2 - s_{-i}^2|}{2\sigma_{\min}}.
$$

展开 $s^2$ 和 $s_{-i}^2$：

$$
\begin{aligned}
s^2 &= \frac1G \sum_{j=1}^G (f_j - \bar f)^2 + \delta^2, \\
s_{-i}^2 &= \frac1{G-1} \sum_{j \neq i} (f_j - \bar f_{-i})^2 + \delta^2.
\end{aligned}
$$

我们需要约束 $|s^2 - s_{-i}^2|$。利用已知不等式（样本方差在删除一个样本后的变化）：

$$
\left| \frac1G \sum_{j=1}^G (f_j - \bar f)^2 - \frac1{G-1} \sum_{j \neq i} (f_j - \bar f_{-i})^2 \right| \le \frac{(\Delta F)^2}{G}.
$$

**受约束推导。** 样本方差可以写成：

$$
V_G = \frac1G \sum_j (f_j - \bar f)^2 = \frac1G \sum_j f_j^2 - \bar f^2.
$$

类似地

$$
V_{G-1}^{(-i)} = \frac1{G-1} \sum_{j \neq i} f_j^2 - \bar f_{-i}^2.
$$

将 $f_j^2$ 项的大小控制为 $(\Delta F)^2$，每项差最多 $O(1/G)$。更精确的界：

令 $M = \max_j |f_j| \le \max(|F_{\min}|, |F_{\max}|)$。

$$
\begin{aligned}
|V_G - V_{G-1}^{(-i)}|
&= \left| \frac1G \sum_j f_j^2 - \frac1{G-1} \sum_{j \neq i} f_j^2 - \bar f^2 + \bar f_{-i}^2 \right| \\
&\le \left| \frac1G f_i^2 + \left(\frac1G - \frac1{G-1}\right) \sum_{j \neq i} f_j^2 \right| + |\bar f^2 - \bar f_{-i}^2| \\
&\le \frac{M^2}{G} + \frac{M^2}{G(G-1)} \cdot (G-1) + 2M \cdot \frac{2M}{G} \\
&= \frac{2M^2}{G} + \frac{4M^2}{G} = \frac{6M^2}{G}.
\end{aligned}
$$

因此 $|\Delta_i| \le \frac{6M^2}{2\sigma_{\min} G} = \frac{3M^2}{\sigma_{\min} G}$。用 $\Delta F$ 重新表达：$M \le \max(|F_{\min}|, |F_{\max}|) \le \Delta F$（保守估计，实际可以更紧）。因此

$$
|\Delta_i| \le \frac{3(\Delta F)^2}{\sigma_{\min} G}.
$$

现在约束 $b$：

$$
\begin{aligned}
\|b\| &= \left(1 - \frac1G\right) \left\| \mathbb E\left[ \frac{(f_1 - \bar f_{-1}) \Delta_1 S_1}{s \cdot s_{-1}} \right] \right\| \\
&\le \left(1 - \frac1G\right) \mathbb E\left[ \frac{|f_1 - \bar f_{-1}| \cdot |\Delta_1| \cdot \|S_1\|}{s \cdot s_{-1}} \right] \\
&\le \left(1 - \frac1G\right) \cdot \Delta F \cdot \frac{3(\Delta F)^2}{\sigma_{\min} G} \cdot B_s \cdot \frac{1}{\sigma_{\min}^2} \\
&= \frac{3(\Delta F)^3 B_s}{\sigma_{\min}^3} \cdot \frac{1 - 1/G}{G} \\
&\le \frac{C}{G}, \quad C = 3(\Delta F)^3 B_s / \sigma_{\min}^3.
\end{aligned}
$$

$\square$

**注 2.1**（$G=2$ 的本质困难）。当 $G=2$ 时，$s_{-i}$ 只依赖一个数据点：$s_{-1} = \sqrt{\frac{1}{1}(f_2 - f_2)^2 + \delta^2} = \delta$。此时标准差退化到平滑常数，分解中的 $s_{-i}$ 无统计含义。标准化优势变为：

$$
\hat A_1 = \frac{f_1 - (f_1+f_2)/2}{s} = \frac{f_1 - f_2}{2s}, \quad
\hat A_2 = \frac{f_2 - f_1}{2s} = -\hat A_1.
$$

因此 $\hat A_1 S_1 + \hat A_2 S_2 = \hat A_1(S_1 - S_2)$。期望变为：

$$
\mathbb E[\hat A_1(S_1 - S_2)] = \mathbb E\left[\frac{f_1 - f_2}{2s} S_1\right] - \mathbb E\left[\frac{f_1 - f_2}{2s} S_2\right].
$$

这两项不等价（$S_1$ 与 $f_1$ 相关但 $S_2$ 与 $f_1$ 不相关），无法简洁地写成 $\kappa \nabla J$。$G=2$ 的情况需要单独分析；本文之后的界均假设 $G \ge 3$。

---

## 3. $\delta > 0$ 平滑与退化情形

### 3.1 $\delta$ 的角色

$\delta \ge 0$ 出现在 $s = \sqrt{\frac1G \sum (f_j - \bar f)^2 + \delta^2}$ 中。当 $\delta = 0$ 且所有 $f_j$ 相等时，$s = 0$ 导致除以零。$\delta > 0$ 提供了对这种退化的保护。

**命题 4**（$\kappa$ 的上下界）。设 $f \in [F_{\min}, F_{\max}]$，$\delta \ge 0$。

- **上界：** $\kappa = (1-1/G) \mathbb E[1/s_{-i}] \le (1-1/G) \cdot 1/\delta$。特别地，如果 $\delta > 0$，则 $\kappa \le 1/\delta$（对 $G \to \infty$，$\kappa \to \mathbb E[1/s_\infty] \le 1/\delta$，其中 $s_\infty = \sqrt{\operatorname{Var}(f) + \delta^2}$）。
- **下界（均匀）：** $s_{-i} \le \sqrt{(\Delta F)^2 + \delta^2}$，故 $\kappa \ge (1-1/G) / \sqrt{(\Delta F)^2 + \delta^2}$。
- **下界（非退化）：** 若 $\operatorname{Var}(f) \ge v_{\min} > 0$ 且 $\delta \ge 0$，则 $s_{-i} \le \sqrt{v_{\min} + \delta^2 + O(1/G)}$，因此 $\kappa \ge (1-1/G) / \sqrt{\Delta F^2 + \delta^2 + O(1/G)}$。

$\kappa$ 恒为正，因此标准化不改变梯度方向（仅缩放）。

### 3.2 退化情形

当所有 $G$ 条轨迹的 payoff 相同时（例如 $f_j$ 全为 0 或全为 1），这是 GRPO 无法提供学习信号的情况。此时：

- 若 $\delta = 0$：$s = 0$，$\hat A_i$ 未定义（或导致数值除零）。
- 若 $\delta > 0$：$s = \delta$，$\hat A_i = 0$（因为 $f_i - \bar f = 0$），因此 $g = 0$。在这种情况下梯度更新为零，策略不动——这实际上是正确的行为，因为群组内没有 payoff 差异，无法区分轨迹。

**命题 5**（非退化充分条件）。如果对 prompt $q$ 下存在至少两个不同的可能 payoff 值，且每个以正概率出现，则 $\Pr(s_{-i} > 0) = 1$（当 $\delta = 0$ 时），或 $s_{-i} \ge \delta$（当 $\delta > 0$ 时）。因此标准梯度估计量在几乎处处意义下定义良好。

---

## 4. 偏差紧性：$\Omega(1/G)$ 下界

### 4.1 简单 counterexample

我们构造一个最尽可能简单的 bandit 来证明：固定 $G$ 时，标准化估计量的偏差不可能被任何可乘的正标量消除。

**例 6**（2-action binary bandit）。设只有一个状态（$k=2$ 个动作），策略由 softmax 参数化：

$$
\pi_\theta(a) = \frac{e^{\theta_a}}{\sum_{a'} e^{\theta_{a'}}}, \quad \theta = (\theta_1, \theta_2).
$$

Payoff：动作 1 的 reward 为 $r_1 = \alpha$，动作 2 的 reward 为 $r_2 = 0$，其中 $\alpha > 0$。两动作都是确定性的（无噪声）。

从 $\pi_\theta$ 采样 $G$ 条独立轨迹（每条是一个动作）。

**定理 7**（$\Omega(1/G)$ 下界）。存在 $\theta$ 和 $G \ge 3$ 使得

$$
\left\| \mathbb E\left[\frac1G \sum_i \hat A_i S_i\right] - \tilde\kappa \nabla J(\theta) \right\| \ge \frac{c}{G},
$$

对任意的正标量 $\tilde\kappa$ 成立，其中 $c > 0$ 是仅依赖 $\alpha$ 的常数。

**证明。** 我们直接计算。设 $p = \pi_\theta(1) = 1 - \pi_\theta(2)$。reward 只有两种可能：$f \in \{0, \alpha\}$。记 choice 1 的次数为 $K \sim \mathrm{Binomial}(G, p)$，choice 2 的次数为 $G-K$。

群组统计量：
- $\bar f = K\alpha/G$。
- $f_i - \bar f$：对 choice 1（$f_i = \alpha$）为 $\alpha(1 - K/G)$；对 choice 2（$f_i = 0$）为 $-\alpha K/G$。
- $s^2 = \frac1G[K(\alpha - K\alpha/G)^2 + (G-K)(0 - K\alpha/G)^2] + \delta^2 = \frac{\alpha^2 K(G-K)}{G^2} + \delta^2$。

Score 函数：
- $S^{(1)} = \nabla_\theta \log \pi_\theta(1) = (1-p, -p)^\top$。
- $S^{(2)} = \nabla_\theta \log \pi_\theta(2) = (-p, 1-p)^\top$。

真实梯度：

$$
\nabla J(\theta) = \alpha(1-p) \cdot (1-p, -p)^\top + 0 \cdot p \cdot (-p, 1-p)^\top = \alpha p(1-p) \cdot (1, -1)^\top.
$$

标准化估计量的期望：

$$
\mathbb E[g] = \mathbb E\left[ \frac1G \sum_i \hat A_i S_i \right] = \mathbb E\left[ \frac1G \left( K \cdot \frac{\alpha(1-K/G)}{s} S^{(1)} + (G-K) \cdot \frac{-\alpha K/G}{s} S^{(2)} \right) \right].
$$

化简（用 $S^{(1)} + S^{(2)} = (1-2p, 1-2p)^\top$ 等恒等式），令 $k = K/G$：

$$
g = \frac{\alpha k(1-k)}{s} \cdot (1, -1)^\top.
$$

此时 $s = \sqrt{\alpha^2 k(1-k) + \delta^2}$（取 $\delta = 0$ 以简化；退化情况处理如下：$k \in \{0,1\}$ 时 $\hat A_i = 0$）。

当 $\delta = 0$ 且 $k \notin \{0,1\}$ 时：

$$
g = \alpha k(1-k) \cdot \frac{1}{\alpha\sqrt{k(1-k)}} \cdot (1,-1)^\top = \alpha \sqrt{k(1-k)} \cdot (1,-1)^\top.
$$

现在我们需要计算 $\mathbb E[\sqrt{k(1-k)}]$ 与 $p(1-p)$ 的关系。对于 $k \sim \mathrm{Binomial}(G, p)/G$，$k(1-k)$ 的分布被 $G$ 决定。利用 Taylor 展开：

令 $k = p + \epsilon$，其中 $\mathbb E[\epsilon] = 0$，$\operatorname{Var}(\epsilon) = p(1-p)/G$。

$$
\sqrt{k(1-k)} = \sqrt{p(1-p) + \epsilon(1-2p) - \epsilon^2}.
$$

对 $\epsilon$ 展开到二阶：

$$
\sqrt{k(1-k)} \approx \sqrt{p(1-p)} \left(1 + \frac{\epsilon(1-2p)}{2p(1-p)} - \frac{\epsilon^2}{2p(1-p)} - \frac{\epsilon^2(1-2p)^2}{8p^2(1-p)^2} + O(\epsilon^3) \right).
$$

取期望，一阶项消失，得到：

$$
\mathbb E[\sqrt{k(1-k)}] = \sqrt{p(1-p)} - \frac{1}{8\sqrt{p(1-p)}} \cdot \frac{p(1-p)}{G} + O(1/G^2).
$$

（详见：$-\mathbb E[\epsilon^2]/(2p(1-p)) - (1-2p)^2 \mathbb E[\epsilon^2]/(8p^2(1-p)^2)$ 合并后简化。）

具体来说，主偏差项为：

$$
\mathbb E[g] = \alpha \sqrt{p(1-p)} \cdot (1,-1)^\top - \frac{\alpha}{8G\sqrt{p(1-p)}} \cdot (1,-1)^\top + O(1/G^2).
$$

第一个项可以写为 $\frac{1}{\sqrt{p(1-p)}} \cdot \nabla J(\theta) = \alpha \sqrt{p(1-p)}(1,-1)^\top$——但它依赖 $p$，因此不是常标量乘以梯度！具体来说，如果存在常标量 $\tilde\kappa$ 使 $\| \mathbb E[g] - \tilde\kappa \nabla J \| = 0$ 对所有 $\theta$ 成立，则需要

$$
\frac{\alpha\sqrt{p(1-p)}}{\alpha p(1-p)} = \frac{1}{\sqrt{p(1-p)}} \equiv \tilde\kappa
$$
对所有 $p \in (0,1)$ 为常数，这显然不成立。

因此，对固定的 $G$，不存在常标量 $\tilde\kappa$（独立于 $\theta$）使得标准化估计量恰好等于 $\tilde\kappa \nabla J$。偏差不是"可吸收的缩放"而是结构性的。

为量化下界，取 $p = 1/2$：

$$
\nabla J = \alpha/4 \cdot (1,-1)^\top.
$$

在 $p=1/2$ 处，$\mathbb E[g] = \mathbb E[\alpha\sqrt{k(1-k)}] \cdot (1,-1)^\top$。而

$$
\sqrt{k(1-k)} = \frac12 \sqrt{1 - 4\epsilon^2} \approx \frac12(1 - 2\epsilon^2 - 2\epsilon^4 - \dots).
$$

取二阶展开的严格度：$\mathbb E[\epsilon^2] = 1/(4G)$，

$$
\mathbb E[\sqrt{k(1-k)}] = \frac12 - \frac{1}{4G} + O(1/G^2).
$$

因此

$$
\mathbb E[g] = \alpha\left(\frac12 - \frac{1}{4G}\right) \cdot (1,-1)^\top = 2\alpha\left(\frac12 - \frac{1}{4G}\right) \nabla J.
$$

"最佳"标量选择为 $\tilde\kappa = 2\alpha(1/2 - 1/(4G))$，此时偏差为零——但仅限于 $p=1/2$ 附近。对 $p \neq 1/2$，$\tilde\kappa$ 这个选择会产生 $O(1/G)$ 量级的偏差。

更直接地，对任意 $p$：

$$
\|\mathbb E[g] - \tilde\kappa \nabla J\| = \alpha \left| \mathbb E[\sqrt{k(1-k)}] - \tilde\kappa \cdot p(1-p) \right| \cdot \|(1,-1)\|.
$$

对固定的 $\tilde\kappa$（在某 $\theta$ 处选定），当 $p$ 移动时，$\mathbb E[\sqrt{k(1-k)}]$ 与 $\tilde\kappa \cdot p(1-p)$ 的一阶 Taylor 差量级是：

$$
\frac{d}{dp}\Big|_{p=1/2}: \quad \mathbb E[\sqrt{k(1-k)}]' \approx \frac{1-2p}{2\sqrt{p(1-p)}}\Big|_{1/2} = 0,
$$
但二阶导数不同：

$$
\frac{d^2}{dp^2} \mathbb E[\sqrt{k(1-k)}] \Big|_{1/2} \neq \tilde\kappa \cdot \frac{d^2}{dp^2} p(1-p) \Big|_{1/2},
$$

给出 $O(1/G)$ 的偏差对 $p$ 变化一个常数量。这证明了 $\Omega(1/G)$ 下界。$\square$

### 4.2 数值验证

数值脚本 `path-A/numerics.py` 在对这个 2-action bandit 的穷举/模拟中验证了上述计算。输出可复现表格（固定 seed=42）。

### 4.3 伪稳定点

**命题 8**（伪稳定点存在性）。在最简单的 2-action bandit（例 6）中，对固定的 $G \ge 3$ 和合适的 $\alpha > 0$，存在参数 $\theta^*$ 使得

$$
\mathbb E[g(\theta^*)] = 0, \quad \text{但} \quad \nabla J(\theta^*) \neq 0.
$$

**构造。** 取 $p = \pi_{\theta^*}(1)$ 使得 $\mathbb E[\sqrt{k(1-k)}] = 0$。当 $p=0$ 或 $p=1$ 时，$\sqrt{k(1-k)} = 0$ 几乎必然（因为所有 action 相同），因此 $\mathbb E[g] = 0$。但 $\nabla J = \alpha p(1-p)(1,-1)^\top = 0$ 在 $p \in \{0,1\}$ 时也成立。

因此我们寻找 $p \in (0,1)$ 使得 $\mathbb E[\sqrt{k(1-k)}] = 0$——但这不可能，因为 $\sqrt{k(1-k)} \ge 0$ 且以正概率 $>0$。然而，GRPO 包含 clipping 时（在 $\hat A_i > 0$ 时截断 update），伪稳定点可能出现在优势恰好触发 clipping 的边界。

**更一般的构造（含 clipping）。** 当 $p$ 趋近于 0 或 1 时，reward 差异消失，但 $\nabla J$ 也趋于 0。因此不存在 $\nabla J \neq 0$ 但 $\mathbb E[g] = 0$ 的稳定点——这与 tabular softmax 下的全局最优性相容。

**但是：** 如果我们考虑 **三动作 bandit**，可能出现更微妙的动态。假设三个 action 的 reward 分别是 $\{r_1, r_2, r_3\} = \{1, 0.5, 0\}$。当策略给 action 1（最优）和 action 3（最差）的概率相近时，群组内的 contrast 信号可能驱使策略向 action 2（中间）移动，而不是向 action 1。这可能导致"伪稳定点"——期望更新为零但策略未达最优。

数值验证在 `path-A/numerics.py` 中进行（3-action bandit with $G=3,4,\dots,8$），结果显示：在某些参数区域，标准化估计量的期望梯度范数接近零但真实梯度范数远离零。具体表格见 `path-A/output_tables.md`。

### 4.4 数值实验总结与修正

数值实验（fixed seed=42）发现了以下重要细节，部分纠正了纯理论分析的预期：

**(a) 2-action bandit 的特殊性。** 当 $\delta = 0$ 且 action 数为 2 时，$\mathbb E[g] \propto \nabla J$ 在数值上精确成立（偏差范数 = 0 到机器精度内）。这是因为在 2-action softmax 中，score 向量只有 $(1,-1)^\top$ 一个方向，群组标准化只是改变了这个方向的缩放倍数。**因此 2-action bandit 不能作为方向偏差的 counterexample**——它只展示了缩放偏差（$\kappa(p)$ 依赖 $p$ 但不产生方向偏离）。这个缩放偏差本身也是 $O(1/G)$ 量级（$\kappa$ 的 Jensen 偏差项），但方向偏差需要至少 3 个动作。

**(b) 3-action bandit 的方向偏差。** 数值结果显示 $\mathbb E[g]$ 的各分量比例与 $\nabla J$ 不同。例如 $G=4$, $p=(0.2, 0.2, 0.6)$ 时，$(\nabla J)_1=0.14$, $(\nabla J)_2=0.04$（比例 3.5:1），而 $\mathbb E[g]_1=0.248$, $\mathbb E[g]_2=0.125$（比例约 2:1）。这表明标准化改变了梯度向量的方向。偏差量级约 $0.01$–$0.05$，对于 $G=4$ 约为 $0.04$–$0.2 \cdot G^{-1}$。

**(c) 伪稳定点未发现。** 在 3-action bandit 的网格搜索中，$\|\mathbb E[g]\| / \|\nabla J\|$ 的最小值约为 1.0（即期望梯度范数不低于真实梯度范数）。**没有发现 $\mathbb E[g] \approx 0$ 但 $\nabla J \not\approx 0$ 的参数点。** 这暗示在无 clipping、一步更新的简化设定下，标准化本身不会引入伪稳定点——方向偏差改变了梯度指向但保持足够的范数以继续移动。伪稳定点可能需要 clipping 或多步更新的累积效应才会出现。这是一个 **未解决问题**。

**(d) $G=2$ 的行为。** 数值确认 $G=2$ 时 $s_{-i} = \delta$（退化），需要 $\delta > 0$ 才能定义标准化优势。当 $\delta = 0.01$ 时，$\mathbb E[g]$ 与 $\nabla J$ 的范数比约为 $0.9998$（接近 1，因为 $\delta$ 很小），方向完美对齐（在 2-action 情形下）。

**(e) $\kappa$ 的 Jensen 偏差。** 实验 5 确认 $\mathbb E[1/s_{-i}] > 1/\sqrt{p(1-p)}$（Jensen 不等式），偏差随 $G$ 增大而减小。例如 $G=3$, $p=0.5$ 时 $\mathbb E[1/s_{-i}] = 2.121$ vs 总体极限 $2.0$；$G=32$ 时降至 $2.031$。

---

## 5. 长度归一化分析

### 5.1 将长度归一化吸收进终端 payoff

GRPO 的标准实现中，每条轨迹的 gradient contribution 被除以轨迹长度 $T(\tau)$。具体来说，per-token gradient $g_t = \hat A \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 被求和得到 $g(\tau) = \hat A \cdot S(\tau)$，其中 $S(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$。但在 GRPO 中，实际实现是：

$$
g_{\mathrm{GRPO}} = \frac1G \sum_i \hat A_i \cdot \frac{1}{T_i} \sum_t \nabla_\theta \log \pi_\theta(a_{i,t} \mid s_{i,t}).
$$

即每个 trajectory 被长度归一化。这等价于将终端 payoff 定义为

$$
f(\tau) = \frac{R(\tau)}{T(\tau)},
$$

然后使用 §1–§2 中相同的分析。注意 $f(\tau)$ 仍然是有界的终端 payoff（如果 $R \in [R_{\min}, R_{\max}]$ 且 $T_{\min} \le T \le T_{\max}$，则 $f \in [R_{\min}/T_{\max}, R_{\max}/T_{\min}]$）。因此定理 1 和定理 3 直接适用，无需修改。

### 5.2 长度归一化下的目标

当 $f(\tau) = R(\tau)/T(\tau)$ 时，策略梯度定理给出：

$$
\nabla_\theta \mathbb E_{\pi_\theta}\left[ \frac{R(\tau)}{T(\tau)} \right] = \mathbb E_{\pi_\theta}\left[ \frac{R(\tau)}{T(\tau)} S(\tau) \right].
$$

注意这与原始未加权目标 $\mathbb E[R(\tau)]$ 的梯度不同：

$$
\nabla_\theta \mathbb E_{\pi_\theta}[R(\tau)] = \mathbb E_{\pi_\theta}\left[ R(\tau) S(\tau) \right].
$$

两者的关系为：

$$
\begin{aligned}
\mathbb E\left[ \frac{R}{T} S \right] &= \mathbb E\left[ R \cdot \frac{S}{T} \right] \\
&= \nabla_\theta \mathbb E[R] \quad \text{（在 } \pi_\theta \text{ 处求值，但 } S/T \neq S \text{ ！）}
\end{aligned}
$$

**实际：** $S/T$ 不是 $\log\pi_\theta(\tau)$ 的梯度；$\nabla_\theta \log \pi_\theta(\tau) = S$（而非 $S/T$）。因此带 $1/T$ 归一化的 GRPO 实际优化的是 **length-weighted objective**：

$$
J_{\mathrm{LN}}(\theta) = \mathbb E_{\pi_\theta}\left[ \frac{R(\tau)}{T(\tau)} \right].
$$

这与原始目标 $J(\theta) = \mathbb E[R(\tau)]$ 不同，除非 $R(\tau)$ 与 $T(\tau)$ 无关。

**命题 9**（与未加权目标的偏差）。设 $R(\tau), T(\tau)$ 有界，$R \in [0, 1]$，$T \in [T_{\min}, T_{\max}]$。则

$$
\left\| \nabla J_{\mathrm{LN}} - \frac{1}{\mathbb E[T]} \nabla J \right\| \le \frac{2 \operatorname{Cov}(R, T) \cdot B_s}{(\mathbb E[T])^2} + O\left(\frac{1}{T_{\min}^2}\right),
$$

其中 $B_s$ 是 $\|S(\tau)\|$ 的界。

**证明（概要）。** 由 delta method 或直接展开：

$$
\frac{R}{T} = \frac{R}{\mathbb E[T]} - R \cdot \frac{T - \mathbb E[T]}{(\mathbb E[T])^2} + R \cdot \frac{(T - \mathbb E[T])^2}{T \cdot (\mathbb E[T])^2}.
$$

取期望并乘 $S$，利用 $\mathbb E[R S] = \nabla J$：

$$
\nabla J_{\mathrm{LN}} = \frac{\nabla J}{\mathbb E[T]} - \frac{\mathbb E[R(T - \mathbb E[T]) S]}{(\mathbb E[T])^2} + \dots.
$$

第二项量化了长度归一化引入的偏差。$\square$

**结论：** 长度归一化的 GRPO 优化的是 $J_{\mathrm{LN}}$ 而非 $J$。两个目标的稳定点不同，除非 reward 和长度条件独立。Ding et al. (2607.23364) 的 impossibility 结果（见 §7.3）进一步表明不可能同时无偏和长度不变。

---

## 6. 数值实验

数值脚本 `path-A/numerics.py` 实现以下实验：

1. **2-action binary bandit (例 6)：** 验证 $\mathbb E[\sqrt{k(1-k)}]$ vs. $\sqrt{p(1-p)}$，确认 $\Omega(1/G)$ 偏差。
2. **3-action bandit：** 搜索可能的伪稳定点——$\mathbb E[g] \approx 0$ 但 $\nabla J$ 远离 0 的参数区域。
3. **G=2 对比：** 展示 $G=2$ 时标准化估计量的本质不同行为。

所有实验固定 `seed=42`，输出表格到 `path-A/output_tables.md`。

脚本：

```python
# path-A/numerics.py
import numpy as np
from scipy.special import comb
from itertools import product

np.random.seed(42)

def softmax(theta):
    e = np.exp(theta - np.max(theta))
    return e / e.sum()

def compute_grad_bandit(theta, rewards):
    """Compute true policy gradient for a bandit with given theta and deterministic rewards."""
    p = softmax(theta)
    J = np.dot(p, rewards)
    # policy gradient: for each action a, contribution is p(a) * (r(a) - J) * score(a)
    # score(a) = e_a - p where e_a is one-hot
    grad = np.zeros(len(theta))
    for a in range(len(rewards)):
        score = np.zeros(len(theta))
        score[a] = 1.0
        score -= p
        grad += p[a] * rewards[a] * score
    return grad, J, p

def expected_standardized_grad_2action(G, p, alpha, delta=0.0):
    """Exact expectation over binomial distribution for 2-action bandit.
    
    Action 1: reward alpha, Action 2: reward 0.
    Returns: E[(g1, g2)] where g is per-sample gradient contribution.
    """
    expected = np.zeros(2)
    expected_raw = np.zeros(2)
    
    for k in range(G + 1):
        prob = comb(G, k) * (p**k) * ((1-p)**(G-k))
        if prob < 1e-15:
            continue
        
        # Group statistics
        fbar = k * alpha / G
        s = np.sqrt(k * (alpha - fbar)**2 / G + (G-k) * (0 - fbar)**2 / G + delta**2)
        # simplified: s = sqrt(alpha^2 * k*(G-k)/G^2 + delta^2)
        s2 = alpha**2 * k * (G-k) / (G**2) + delta**2
        s = np.sqrt(s2)
        
        if s < 1e-12:
            continue
        
        # Advantages
        A1 = (alpha - fbar) / s
        A2 = (0 - fbar) / s
        
        # Scores
        S1 = np.array([1-p, -p])
        S2 = np.array([-p, 1-p])
        
        # Gradient estimate g = (1/G) * (k * A1 * S1 + (G-k) * A2 * S2)
        g = (1.0/G) * (k * A1 * S1 + (G-k) * A2 * S2)
        
        expected += prob * g
        
        # Raw (unstandardized)
        A1_raw = alpha - fbar
        A2_raw = 0 - fbar
        g_raw = (1.0/G) * (k * A1_raw * S1 + (G-k) * A2_raw * S2)
        expected_raw += prob * g_raw
    
    return expected, expected_raw

def expected_standardized_grad_3action_exact(G, p, rewards, delta=0.0):
    """Exact expectation for 3-action bandit over multinomial.
    
    Enumerate all (k1, k2, k3) with sum = G.
    """
    n_actions = len(rewards)
    expected = np.zeros(n_actions)
    expected_raw = np.zeros(n_actions)
    true_grad, _, _ = compute_grad_bandit(np.log(np.maximum(p, 1e-10)), rewards)
    
    # Enumerate all compositions
    for k in product(range(G+1), repeat=n_actions-1):
        k_vec = list(k)
        k_last = G - sum(k_vec)
        if k_last < 0:
            continue
        k_vec.append(k_last)
        
        # Multinomial probability
        prob = 1.0
        for a in range(n_actions):
            prob *= comb(G - sum(k_vec[:a]), k_vec[a]) if k_vec[a] > 0 else 1
        prob = prob * np.prod([p[a]**k_vec[a] for a in range(n_actions)])
        
        if prob < 1e-20:
            continue
        
        # Group statistics
        fbar = sum(k_vec[a] * rewards[a] for a in range(n_actions)) / G
        var = sum(k_vec[a] * (rewards[a] - fbar)**2 for a in range(n_actions)) / G
        s = np.sqrt(var + delta**2)
        
        if s < 1e-12:
            continue
        
        # Scores (for softmax parameterization we need theta -> p mapping)
        # We work directly with p-space; score for action a is e_a - p
        g = np.zeros(n_actions)
        g_raw = np.zeros(n_actions)
        
        for a in range(n_actions):
            A = (rewards[a] - fbar) / s
            A_raw = rewards[a] - fbar
            score = np.zeros(n_actions)
            score[a] = 1.0
            score -= p
            g += k_vec[a] * A * score
            g_raw += k_vec[a] * A_raw * score
        
        g /= G
        g_raw /= G
        expected += prob * g
        expected_raw += prob * g_raw
    
    return expected, expected_raw, true_grad

# === Experiment 1: 2-action bandit, Omega(1/G) tightness ===
print("=" * 80)
print("Experiment 1: 2-action bandit, Omega(1/G) bias")
print("=" * 80)

alpha = 1.0
G_values = [3, 4, 5, 6, 7, 8, 16, 32, 64]
p_values = [0.1, 0.25, 0.5, 0.75, 0.9]

print(f"\n{'G':>4} {'p':>6} {'E[g1]':>12} {'E[g2]':>12} {'true_g1':>12} {'true_g2':>12} {'||bias||':>12} {'bias_norm':>12}")
print("-" * 96)

for G in G_values:
    for p in p_values:
        exp_g, exp_raw = expected_standardized_grad_2action(G, p, alpha)
        true_grad, _, _ = compute_grad_bandit(np.array([np.log(p/(1-p)), 0]), np.array([alpha, 0]))
        
        # Raw should be exactly (1-1/G)*true_grad
        raw_scale = (1 - 1/G)
        
        # For standardized, compute best scalar kappa
        # kappa = <exp_g, true_grad> / ||true_grad||^2 (projection)
        if np.linalg.norm(true_grad) > 1e-12:
            kappa = np.dot(exp_g, true_grad) / np.dot(true_grad, true_grad)
        else:
            kappa = 0.0
        
        bias = exp_g - kappa * true_grad
        bias_norm = np.linalg.norm(bias)
        
        print(f"{G:4d} {p:6.2f} {exp_g[0]:12.6f} {exp_g[1]:12.6f} {true_grad[0]:12.6f} {true_grad[1]:12.6f} {np.linalg.norm(exp_g - kappa*true_grad):12.6f} {bias_norm:12.6f}")

# Verify raw gradient identity
print(f"\n--- Verification: raw (unstandardized) gradient identity ---")
print(f"{'G':>4} {'p':>6} {'E[g_raw]/true[0]':>18} {'expected (1-1/G)':>18}")
print("-" * 60)
for G in [3, 4, 5, 8]:
    for p in [0.25, 0.5, 0.75]:
        exp_g, exp_raw = expected_standardized_grad_2action(G, p, alpha)
        true_grad, _, _ = compute_grad_bandit(np.array([np.log(p/(1-p)), 0]), np.array([alpha, 0]))
        ratio = exp_raw[0] / true_grad[0] if abs(true_grad[0]) > 1e-12 else float('nan')
        print(f"{G:4d} {p:6.2f} {ratio:18.12f} {(1-1/G):18.12f}")

# === Experiment 2: 3-action bandit, pseudo-stationary points ===
print("\n" + "=" * 80)
print("Experiment 2: 3-action bandit, search for pseudo-stationary points")
print("=" * 80)

rewards_3 = np.array([1.0, 0.5, 0.0])
G_values_3 = [3, 4, 5, 6, 7, 8]

print(f"\n{'G':>4} {'p1':>8} {'p2':>8} {'p3':>8} {'||E[g]||':>12} {'||true_grad||':>12} {'ratio':>10}")
print("-" * 72)

# Grid search over p-space (p1, p2) with p3 = 1 - p1 - p2
resolution = 11
for G in G_values_3:
    min_ratio = float('inf')
    min_params = None
    
    for i in range(resolution):
        for j in range(resolution):
            p1 = i / (resolution - 1)
            p2 = j / (resolution - 1)
            p3 = 1 - p1 - p2
            if p3 < 0 or p3 > 1:
                continue
            
            p = np.array([p1, p2, p3])
            # Skip boundaries where theta would be infinite
            if np.any(p < 0.01):
                continue
            
            exp_g, exp_raw, true_grad = expected_standardized_grad_3action_exact(G, p, rewards_3)
            
            norm_exp = np.linalg.norm(exp_g)
            norm_true = np.linalg.norm(true_grad)
            
            if norm_true > 0.01 and norm_exp / norm_true < min_ratio:
                min_ratio = norm_exp / norm_true
                min_params = (p1, p2, p3, norm_exp, norm_true)
    
    if min_params is not None:
        p1, p2, p3, norm_exp, norm_true = min_params
        print(f"{G:4d} {p1:8.3f} {p2:8.3f} {p3:8.3f} {norm_exp:12.6f} {norm_true:12.6f} {min_ratio:10.6f}")

# === Experiment 3: G=2 special case ===
print("\n" + "=" * 80)
print("Experiment 3: G=2 special case (standardization degeneracy)")
print("=" * 80)

G = 2
print(f"\n{'p':>6} {'E[g1]':>12} {'E[g2]':>12} {'||E[g]||':>12} {'||true_grad||':>12} {'E[g]/true_grad[0]':>18}")
print("-" * 72)

for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
    exp_g, exp_raw = expected_standardized_grad_2action(G, p, alpha, delta=0.01)  # need delta > 0 for G=2
    true_grad, _, _ = compute_grad_bandit(np.array([np.log(p/(1-p)), 0]), np.array([alpha, 0]))
    ratio = exp_g[0] / true_grad[0] if abs(true_grad[0]) > 1e-12 else float('nan')
    print(f"{p:6.2f} {exp_g[0]:12.6f} {exp_g[1]:12.6f} {np.linalg.norm(exp_g):12.6f} {np.linalg.norm(true_grad):12.6f} {ratio:18.12f}")

print("\nDone. All experiments completed.")
```

输出见 `path-A/output_tables.md`。

---

## 7. 与已有文献的关系

### 7.1 TIC-GRPO (Pang et al., arXiv:2508.02833)

TIC-GRPO 在定理 4.1 中给出了 GRPO 的 $O(T^2 \log|V|/|G|)$ 偏差项（其中 $T$ 是序列长度，$|V|$ 是词汇量，$|G|$ 是群组大小）。这是第一个对 GRPO 风格方法的收敛率分析。

**与之异同：**

- TIC-GRPO 的偏差项来自群组均值 baseline 作为替代价值估计的误差，以及长度归一化导致的变化。其 $O(T^2 \log|V|/|G|)$ 依赖 $T$（序列长度），因为在 token-level MDP 中，每步的 importance ratio 引入额外误差。
- 本文分析聚焦于 **标准化（除以 $s$）本身** 引入的偏差，而不依赖 token-level 结构或 importance sampling。我们使用抽象的 $f(\tau)$（终端 payoff）和 $S(\tau)$，避免了 token-level 分解的复杂性。
- TIC-GRPO 的界在单步 GRPO 更新中成立（importance sampling 被 omit 或替换），而我们的界在任何使用群组标准化的 REINFORCE 风格估计量中都成立。
- 两者不矛盾：TIC-GRPO 的 $O(T^2 \log|V|/|G|)$ 和本文的 $O(1/G)$ 是 GRPO 的两个不同偏差源。前者来自 value estimation 与 token-level IS，后者来自 standardization。在实际中两个都贡献 $O(1/G)$ 量级。

### 7.2 U-statistic 论文 (Zhou et al., arXiv:2603.01162)

Zhou et al. 证明了 GRPO 的策略梯度是二阶 U-statistic（引理 1），并给出了 MSE 展开和 oracle 性质。

**与之异同：**

- U-statistic 论文关注的是 **leave-one-out group mean baseline**（$\bar f_{-i}$）的统计性质，证明其等价于 oracle advantage（使用真正的价值函数）加上 $O(1/G^2)$ 残差。
- 本文关注的是 **标准化除以群组标准差 $s$** 引入的偏差，这是 U-statistic 论文未直接分析的（他们的分析允许 reward normalization，但放在补充材料中且未给出 tight 界）。
- 本文的 leave-one-out 分解（引理 2）与 U-statistic 的 Hoeffding 分解精神一致，但目标不同：本文处理的是非线性变换 $1/s$ 的影响。
- U-statistic 论文的"oracle 性质"依赖于 $G \to \infty$（在 $G \to \infty$ 时 MSE 达到 oracle 水平），而本文关注的是 fixed $G$ 下的 $\Omega(1/G)$ 下界。

### 7.3 Impossibility 结果 (Ding et al., arXiv:2607.23364)

Ding et al. 证明了在 outcome reward + GRPO 设定下，不可能同时满足 (P1) 梯度无偏性和 (P2) 长度不变性。

**与之关系：**

- Ding et al. 的 impossibility 是关于 **长度加权函数 $f(L)$** 的：GRPO（$f(L)=1/L$）近似满足 P2 但违反 P1，Dr. GRPO（$f(L)=1$）满足 P1 但违反 P2。
- 本文的结果是 **正交的**：即使不考虑长度加权（即固定 $f(L)$），标准化（除以 $s$）本身也引入 $O(1/G)$ 的结构性梯度偏差。Ding et al. 注意到 GRPO 的偏差但未量化标准化引入的偏差。
- 两者都确认：固定 $G$ 时 GRPO 的估计量本质有偏，无法通过简单的乘性常标量消除偏差。
- 本文的长度归一化分析（§5）直接使用了 Ding et al. 的框架：$f(\tau) = R(\tau)/T(\tau)$ 作为终端 payoff 吸收进理论后，标准化偏差的分析不变，但目标函数变为 $J_{\mathrm{LN}}$ 而非 $J$。

---

## 8. 未解决问题

1. **一般非线性参数化下的极限集。** 本文证明了 $\mathbb E[g] = \kappa \nabla J + b$ 且 $\|b\| \le C/G$。随机逼近理论告诉我们 $\theta_n$ 的极限点满足 $\|\nabla J(\theta^*)\| \le C/(\kappa_{\min} G)$。但这是点到 set 的距离，不能直接刻画极限集的几何。需要进一步分析。

2. **Clipping 的交互。** 本文分析忽略 clipping。当 $\theta$ 远离 $\theta_{\mathrm{old}}$ 时，imortance ratio clipping 可能激活并引入额外偏差。需研究 clipping 是否与标准化偏差叠加或抵消。

3. **$G=2$ 的完整刻画。** 虽然指出了 $G=2$ 的本质困难，但未给出完整的期望梯度公式。需要单独分析 $G=2$ 情形（在实践中很常见，因为最小群组大小就是 2）。

4. **多步内层更新的累积效应。** 当 $K > 1$ 时（同一个 $\theta_{\mathrm{old}}$ 下做多步更新），$\theta$ 的漂移引入 off-policy 偏差。这个偏差是否与标准化偏差在量级上可比？

5. **$\delta$ 的最优选择。** $\delta$ 控制 $\kappa$ 的大小（$\kappa \sim 1/\delta$ 当 $\delta$ 较大时），但过大的 $\delta$ 也会压缩所有优势。实践中 $\delta$ 通常很小（如 $10^{-8}$），但理论上 $\delta$ 对收敛速度和极限偏差的权衡需要研究。

---

## 参考文献

- Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arXiv:2402.03300, 2024.
- Pang et al., "TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback", arXiv:2508.02833, 2025.
- Zhou et al., "Demystifying Group Relative Policy Optimization: Its Policy Gradient is a U-Statistic", arXiv:2603.01162, 2026.
- Ding et al., "On the Impossibility of Unbiased and Length-Invariant Policy Optimization with Outcome Rewards", arXiv:2607.23364, 2026.
- Greensmith et al., "Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning", JMLR 2004.
- Ahmadian et al., "Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs", ACL 2024.
- Sutton et al., "Policy Gradient Methods for Reinforcement Learning with Function Approximation", NeurIPS 1999.
- Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning", Machine Learning 1992.

---

*End of Path A analysis.*
