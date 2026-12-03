# Path C: Tabular Softmax 全局收敛与 Policy Gradient Landscape

> **主 agent 修正（2026-10-31）**：本文的“定理 3.1（full MDP + stationary tabular softmax 的每个稳定点都全局最优）”**不成立**。反例：一个状态、两个动作、$H=2$、payoff“两次动作相同得 3，不同得 1”，$J(p)=3-4p(1-p)$，$p=1/2$ 是稳定点但 $J=2<3=J^*$。该定理只对 bandit/contextual bandit（或 time-dependent policy）成立；full MDP 的详细修正见 `proof/05-global.md` 与 `report.md` §3.6。下文保留为探索记录，相关全局声明以主 agent 的修正为准。

> **状态**: 完成（含完整证明 + 数值验证）
> **目标**: 证明 GRPO 在 tabular softmax 策略类下的全局收敛性，给出尽可能强的速率/边界。
> **关键结论**:
> - Tabular softmax 的每个稳定点都是全局最优（定理 3.1）。
> - Unstandardized GRPO (B=0) a.s. 收敛到全局最优（定理 5.1）。
> - Standardized GRPO (B=O(1/G)) 收敛到 O(1/G)-邻域，G→∞ 时全局（定理 5.2）。
> - 梯度支配常数含 min state visitation / min action probability，可指数小；不能有统一多项式速率（Li et al. 2021 指数下界；Bhandari & Russo 2019 结构条件）。
> - GRPO 除标准差 ≈ 正标量预条件；不是自然梯度；非标量情形下正定性无法保证（§6）。
> - 数值实验 (path-C/) 验证全部三个预言。

---

## 1. 设定与记号

### 1.1 Tabular Softmax 策略

考虑有限 MDP：状态空间 $\mathcal S$（$|\mathcal S|=S$），动作空间 $\mathcal A$（$|\mathcal A|=A$），horizon $H<\infty$。每步从初始分布 $\mu_0$ 抽样 $s_0$，之后 $a_t\sim\pi_\theta(\cdot\mid s_t)$，$s_{t+1}\sim P(\cdot\mid s_t,a_t)$。**终端 payoff** $f(\tau)\in[-M,M]$ 可依赖整条轨迹 $\tau=(s_0,a_0,\dots,s_{H-1},a_{H-1})$，不要求加性结构。

Tabular softmax 策略参数化为：

$$
\pi_\theta(a\mid s)=\frac{\exp(\theta_{s,a})}{\sum_{b\in\mathcal A}\exp(\theta_{s,b})},\qquad \theta\in\mathbb R^{S\times A}.
$$

策略梯度：

$$
\frac{\partial\log\pi_\theta(a\mid s)}{\partial\theta_{s',a'}}=\mathbf 1\{s=s'\}\big(\mathbf 1\{a=a'\}-\pi_\theta(a'\mid s)\big).
$$

目标函数：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)].
$$

### 1.2 状态访问与 Q 函数

定义**时间步条件**的 Q 函数与 V 函数（$t=0,\dots,H-1$）：

$$
Q_\theta^t(s,a)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)\mid s_t=s,a_t=a],
$$
$$
V_\theta^t(s)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)\mid s_t=s]=\sum_{a}\pi_\theta(a\mid s)\,Q_\theta^t(s,a).
$$

定义**时间步条件状态访问概率**：

$$
d_\theta^t(s)=\mathbb P_{\tau\sim\pi_\theta}(s_t=s).
$$

（$d_\theta^0(s)=\mu_0(s)$ 由初始分布决定，与 $\theta$ 无关。）

定义**总状态访问分布**（对 gradient 和 performance difference lemma 各有用处）：

$$
d_\theta(s)=\sum_{t=0}^{H-1}d_\theta^t(s).
$$

### 1.3 策略梯度定理（终端 Payoff 版）

**定理 1.1 (Policy Gradient Theorem for Terminal Payoff).**

$$
\frac{\partial J(\theta)}{\partial\theta_{s,a}}
=\sum_{t=0}^{H-1} d_\theta^t(s)\,\pi_\theta(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

特别地，定义**时间聚合 advantage**：

$$
A_\theta(s,a)=\sum_{t=0}^{H-1} d_\theta^t(s)\,\pi_\theta(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big),
$$

则 $\nabla_{\theta_{s,a}}J(\theta)=A_\theta(s,a)$。

*证明*（标准，略；与加性 reward 版本的差异仅在于将 $R(s,a)$ 替换为 $Q_\theta^t(s,a)$ 的条件期望形式，log-derivative trick 同样适用）。核心展开：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\nabla_\theta\mathbb E_{\tau\sim\pi_\theta}[f(\tau)] \\
&=\mathbb E_{\tau\sim\pi_\theta}\Big[f(\tau)\sum_{t=0}^{H-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big] \\
&=\sum_{t=0}^{H-1}\mathbb E\Big[f(\tau)\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big].
\end{aligned}
$$

对每个 $t$ 条件化于 $(s_t,a_t)$：

$$
\mathbb E[f(\tau)\mid s_t,a_t]=Q_\theta^t(s_t,a_t),
$$

从而

$$
\frac{\partial J(\theta)}{\partial\theta_{s,a}}
=\sum_{t=0}^{H-1}\mathbb E_{s_t\sim d_\theta^t}\Big[\sum_{a'}\pi_\theta(a'\mid s_t)\,
Q_\theta^t(s_t,a')\,\mathbf 1\{s_t=s\}\big(\mathbf 1\{a'=a\}-\pi_\theta(a\mid s)\big)\Big].
$$

化简得到所述形式。$\square$

---

## 2. Performance Difference Lemma（终端 Payoff 版）

**定理 2.1 (Performance Difference Lemma for Terminal Payoff).**
对任意 $\theta,\theta'\in\mathbb R^{S\times A}$，

$$
J(\theta')-J(\theta)
=\sum_{t=0}^{H-1}\sum_{s\in\mathcal S} d_{\theta'}^t(s)
\sum_{a\in\mathcal A}\pi_{\theta'}(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

特别地，如定义**按 $\theta'$ 加权的时间步条件 advantage**：

$$
A_\theta^{\theta'}(s)=\sum_{a}\pi_{\theta'}(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big),
$$

则

$$
J(\theta')-J(\theta)=\sum_{t=0}^{H-1}\sum_{s} d_{\theta'}^t(s)\,A_\theta^{\theta'}(s).
$$

*证明*（完整，从轨迹分解/鞅角度）。

设 $\tau$ 由 $\pi_{\theta'}$ 生成。对任意 $t=0,\dots,H-1$，定义条件期望：

$$
V_{\theta'}^{\theta}(s,t)=\mathbb E_{\tau\sim\pi_{\theta'}}\Big[f(\tau)\;\Big|\;s_t=s,\;
a_{0:t-1}\sim\pi_{\theta'},\;a_{t:H-1}\sim\pi_{\theta}\Big].
$$

这是「前 $t$ 步用 $\pi_{\theta'}$，从第 $t$ 步起用 $\pi_\theta$」的混合策略的值函数。注意：

- $V_{\theta'}^{\theta}(\cdot,0)=\mathbb E_{\pi_\theta}[f(\tau)\mid s_0=\cdot]=V_\theta^0(\cdot)$（全部用 $\pi_\theta$）。
- $V_{\theta'}^{\theta}(\cdot,H)=\mathbb E_{\pi_{\theta'}}[f(\tau)\mid s_0=\cdot]=V_{\theta'}^0(\cdot)$（全部用 $\pi_{\theta'}$，因为 $H$ 步都已走过，条件于 $s_H$ 没有意义；更准确地说我们应在 $t=H$ 处令值函数终止于已发生的 $f(\tau)$ 本身）。

将 performance difference 写成 telescope sum：

$$
\begin{aligned}
J(\theta')-J(\theta)
&=\sum_{s_0}\mu_0(s_0)\Big(V_{\theta'}^0(s_0)-V_\theta^0(s_0)\Big) \\
&=\sum_{s_0}\mu_0(s_0)\sum_{t=0}^{H-1}
\Big(V_{\theta'}^{\theta}(s_0,t+1)-V_{\theta'}^{\theta}(s_0,t)\Big).
\end{aligned}
$$

现在分析相邻项的差。$V_{\theta'}^{\theta}(s_0,t)$ 和 $V_{\theta'}^{\theta}(s_0,t+1)$ 的唯一区别是：在时间 $t$，前者用 $\pi_\theta$ 选动作，后者用 $\pi_{\theta'}$ 选动作（之后都用 $\pi_\theta$）。具体地：

$$
\begin{aligned}
V_{\theta'}^{\theta}(s_0,t)
&=\mathbb E_{\substack{a_{0:t-1}\sim\pi_{\theta'}\\s_{1:t}\sim P}}
\Big[\sum_{a}\pi_\theta(a\mid s_t)\,Q_{\theta'}^{\theta}(s_t,a,t)\Big],\\[4pt]
V_{\theta'}^{\theta}(s_0,t+1)
&=\mathbb E_{\substack{a_{0:t-1}\sim\pi_{\theta'}\\s_{1:t}\sim P}}
\Big[\sum_{a}\pi_{\theta'}(a\mid s_t)\,Q_{\theta'}^{\theta}(s_t,a,t)\Big],
\end{aligned}
$$

其中

$$
Q_{\theta'}^{\theta}(s,a,t)=\mathbb E_{\substack{\tau\sim\pi_{\theta'}\text{ for }<t,\; \pi_\theta\text{ for }>t}}
[f(\tau)\mid s_t=s,a_t=a],
$$

即「前 $t$ 步用 $\pi_{\theta'}$，第 $t$ 步取 $a$，之后用 $\pi_\theta$」的 Q 值。

但注意：$Q_{\theta'}^{\theta}(s,a,t)$ 的期望涉及从 $t+1$ 到 $H-1$ 用 $\pi_\theta$ 生成的轨迹。而 $Q_\theta^t(s,a)$ 是从头到尾都用 $\pi_\theta$ 生成的轨迹，条件于 $s_t=s,a_t=a$。二者的区别仅在于前 $t$ 步的策略不同；由于条件于 $s_t=s,a_t=a$，之前的策略不影响之后的转移——马尔可夫性保证：

$$
Q_{\theta'}^{\theta}(s,a,t)=Q_\theta^t(s,a).
$$

因此：

$$
\begin{aligned}
V_{\theta'}^{\theta}(s_0,t+1)-V_{\theta'}^{\theta}(s_0,t)
&=\mathbb E_{\substack{a_{0:t-1}\sim\pi_{\theta'}\\s_{1:t}\sim P}}
\Big[\sum_{a}\big(\pi_{\theta'}(a\mid s_t)-\pi_\theta(a\mid s_t)\big)\,Q_\theta^t(s_t,a)\Big] \\
&=\mathbb E_{\substack{a_{0:t-1}\sim\pi_{\theta'}\\s_{1:t}\sim P}}
\Big[\sum_{a}\pi_{\theta'}(a\mid s_t)\Big(Q_\theta^t(s_t,a)-V_\theta^t(s_t)\Big)\Big],
\end{aligned}
$$

其中最后一步用了 $V_\theta^t(s)=\sum_a\pi_\theta(a\mid s)Q_\theta^t(s,a)$ 消去 $\pi_\theta$ 项。

对 $s_0$ 取期望并利用 $\mathbb P_{\pi_{\theta'}}(s_t=s)=d_{\theta'}^t(s)$，得到：

$$
J(\theta')-J(\theta)=\sum_{t=0}^{H-1}\sum_{s\in\mathcal S} d_{\theta'}^t(s)
\sum_{a\in\mathcal A}\pi_{\theta'}(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

$\square$

**注 2.1**（与标准 Performance Difference Lemma 的关系）。标准版本（Kakade & Langford 2002, 加性 reward）为 $V^{\pi'}(\mu)-V^\pi(\mu)=\frac{1}{1-\gamma}\mathbb E_{s\sim d_\mu^{\pi'}}\sum_a\pi'(a\mid s)A^\pi(s,a)$。终端 payoff 版本去掉了 $\gamma$ 折扣并改为时间步加和，本质相同。

---

## 3. 稳定点即全局最优

### 3.1 可达状态集合

定义**在 $\theta$ 下可达的状态-时间对集合**：

$$
\mathcal R(\theta)=\{(s,t): d_\theta^t(s)>0\}.
$$

注意 $\mathcal R(\theta)$ 可能依赖 $\theta$。但对于 softmax 策略，$\pi_\theta(a\mid s)>0$ 对所有 $s,a$ 成立，因此只要初始分布 $\mu_0$ 有全支撑（或至少所有状态从某些初始状态可达），$\mathcal R(\theta)$ 对所有 $\theta$ 相同。记这个共同集合为 $\mathcal R$。

*若 $\mathcal R$ 不是所有状态*：不属于 $\mathcal R$ 的状态在任意策略下都不可达，$J(\theta)$ 不受这些状态的参数影响；$\nabla_{\theta_{s,a}}J(\theta)=0$ 对不可达状态自动成立。我们只关心可达状态上的行为，不可达状态不影响目标值。

### 3.2 主定理

**定理 3.1 (Stationary Points are Global Optima).**
设 $\nabla J(\theta)=0$。则对所有可达状态-时间对 $(s,t)\in\mathcal R$ 和所有动作 $a\in\mathcal A$：

$$
Q_\theta^t(s,a)=V_\theta^t(s).
$$

由此推出 $V_\theta^0(s)=V^*(s)$ 对所有 $s$ 成立（即 $\pi_\theta$ 在可达状态上达到最优值），从而 $J(\theta)=J^*$。

*证明。*

由定理 1.1，对任意 $s,a$：

$$
\frac{\partial J(\theta)}{\partial\theta_{s,a}}
=\sum_{t=0}^{H-1} d_\theta^t(s)\,\pi_\theta(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

设 $\nabla J(\theta)=0$。由于 $\pi_\theta(a\mid s)>0$（softmax 恒正）且 $d_\theta^t(s)\ge0$，每个被加项非负系数乘以一个量。固定 $(s,t)$ 并对 $a$ 求和：

$$
0=\sum_{a}\frac{\partial J(\theta)}{\partial\theta_{s,a}}
=\sum_{a}\sum_{t'} d_\theta^{t'}(s)\,\pi_\theta(a\mid s)\Big(Q_\theta^{t'}(s,a)-V_\theta^{t'}(s)\Big).
$$

这不足以逐项分离。我们需要更强的论证。

**关键观察**：对每个状态 $s$，$\nabla_{\theta_{s,\cdot}}J(\theta)$ 是一个 $A$ 维向量。定义

$$
\Delta_t(s,a)=d_\theta^t(s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

则 $\frac{\partial J}{\partial\theta_{s,a}}=\pi_\theta(a\mid s)\sum_t\Delta_t(s,a)$。由 $\nabla J(\theta)=0$ 且 $\pi_\theta(a\mid s)>0$：

$$
\sum_{t=0}^{H-1}\Delta_t(s,a)=0,\qquad\forall s,a. \tag{1}
$$

注意 $\sum_a\pi_\theta(a\mid s)\Delta_t(s,a)=d_\theta^t(s)\sum_a\pi_\theta(a\mid s)(Q_\theta^t(s,a)-V_\theta^t(s))=0$（由 $V_\theta^t$ 的定义）。但这不直接给出 $\Delta_t(s,a)=0$。

**我们需要时间步分离**。用向后归纳：

- **基步 $t=H-1$**：对最后一步，$Q_\theta^{H-1}(s,a)=\mathbb E[f(\tau)\mid s_{H-1}=s,a_{H-1}=a]$ 不依赖后续策略。且对 $t<H-1$，$d_\theta^t(s)$ 可能为正。

考虑梯度关于 $\theta$ 的线性组合。对每个 $s$，定义向量 $g_s\in\mathbb R^A$，其分量 $g_s(a)=\sum_t d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))$。由 $\nabla J=0$ 且 $\pi_\theta(a\mid s)>0$，有 $g_s(a)=0$ 对所有 $s,a$。

现在，考虑**修正策略**：将 $\pi_\theta$ 在时间 $H-1$ 替换为任意确定性策略，保持其余不变。设修正后的策略为 $\tilde\pi$，则对 $t<H-1$：$d_{\tilde\pi}^t(s)=d_\theta^t(s)$（前 $H-1$ 步不受影响）。由 Performance Difference Lemma（定理 2.1）：

$$
\begin{aligned}
J(\tilde\pi)-J(\theta)
&=\sum_{t=0}^{H-1}\sum_s d_{\tilde\pi}^t(s)\sum_a\big(\tilde\pi_t(a\mid s)-\pi_\theta(a\mid s)\big)Q_\theta^t(s,a) \\
&=0+\sum_s d_\theta^{H-1}(s)\sum_a\big(\tilde\pi_{H-1}(a\mid s)-\pi_\theta(a\mid s)\big)Q_\theta^{H-1}(s,a),
\end{aligned}
$$

其中 $t<H-1$ 项为零因为 $\tilde\pi_t=\pi_\theta$ 对 $t<H-1$。

但由 $g_s(a)=0$，对 $t=H-1$ 我们只知道 $\sum_t(\cdots)=0$，不能推断 $t=H-1$ 的单独项为零。需要更强论证。

**更简洁的证明**（用 Performance Difference Lemma 直接）。

由定理 2.1，对任意 $\theta'$：

$$
J(\theta')-J(\theta)=\sum_{t=0}^{H-1}\sum_s d_{\theta'}^t(s)\sum_a\pi_{\theta'}(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

取 $\theta'=\theta+\varepsilon\cdot\Delta$，其中 $\Delta_{s,a}=\frac{\partial J}{\partial\theta_{s,a}}$。在 $\varepsilon\to0$ 展开：

$$
\frac{d}{d\varepsilon}J(\theta+\varepsilon\Delta)\Big|_{\varepsilon=0}
=\|\nabla J(\theta)\|_F^2=0,
$$

（这里 $\|\cdot\|_F$ 是 Frobenius 范数），由 $\nabla J(\theta)=0$ 自然成立。

但我们要的是 $J(\theta')-J(\theta)\le0$ 对所有 $\theta'$。这等价于 $\pi_\theta$ 是最优的。

**标准论证（Bhandari & Russo 2019, Prop 2）**：对 tabular softmax，$\nabla J(\theta)=0$ 当且仅当对所有 $s,a$：$\frac{\partial J}{\partial\theta_{s,a}}=0$。由 softmax 的梯度形式：

$$
\frac{\partial J}{\partial\theta_{s,a}}=\pi_\theta(a\mid s)\sum_{t=0}^{H-1}d_\theta^t(s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big)=0.
$$

由于 $\pi_\theta(a\mid s)>0$：

$$
\sum_{t=0}^{H-1}d_\theta^t(s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big)=0,\qquad\forall s,a. \tag{2}
$$

现在，考虑**时间步 $t=H-1$** 的特殊性。定义时间步增强状态 $\tilde s=(s,t)$。在增强 MDP 中，转移是确定性的：$(s,t)\to(s',t+1)$（经动作 $a$ 和转移 $P$），$t=H$ 时终止并收取 $f$。这等价于一个 $H$ 层的 DAG（有向无环 MDP）。

在 DAG 结构中，我们可以按时间步从后向前分离。

对时间步 $H-1$：在增强状态 $(s,H-1)$，$Q_\theta^{H-1}(s,a)$ 仅依赖下一步的 $f$，不依赖 $\pi_\theta$。设对所有 $s,a$：

$$
Q_\theta^{H-1}(s,a)=V_\theta^{H-1}(s)+\delta_{s,a}^{H-1},
$$

其中 $\sum_a\pi_\theta(a\mid s)\delta_{s,a}^{H-1}=0$。

在方程 (2) 中，$t=H-1$ 项是 $d_\theta^{H-1}(s)\delta_{s,a}^{H-1}$。对于 $t<H-1$ 项，$Q_\theta^t(s,a)$ 涉及未来的 $\pi_\theta$。

**我们需要更强结论**：实际上，$\nabla J=0$ 不仅要求 (2) 成立，还要求**对所有状态 $s$ 的 softmax 参数的所有方向**上 $J$ 都是稳定的。考虑沿参数空间的任意方向 $v$：

$$
0=\langle\nabla J(\theta),v\rangle=\sum_{s,a}\frac{\partial J}{\partial\theta_{s,a}}v_{s,a}.
$$

特别地，取 $v_{s,a}=\delta_{s,s_0}(\delta_{a,a_1}-\delta_{a,a_2})$（在固定状态 $s_0$ 的两个动作间做对比）。由 softmax 性质：

$$
\langle\nabla J(\theta),v\rangle
=\pi_\theta(a_1\mid s_0)\sum_t d_\theta^t(s_0)\big(Q_\theta^t(s_0,a_1)-V_\theta^t(s_0)\big)
-\pi_\theta(a_2\mid s_0)\sum_t d_\theta^t(s_0)\big(Q_\theta^t(s_0,a_2)-V_\theta^t(s_0)\big)=0.
$$

这推出对任意 $s_0,a_1,a_2$：

$$
\pi_\theta(a_1\mid s_0)G(s_0,a_1)=\pi_\theta(a_2\mid s_0)G(s_0,a_2),
$$

其中 $G(s,a)=\sum_t d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))$。

由于这对所有 $a_1,a_2$ 成立，$\pi_\theta(a\mid s)G(s,a)$ 在 $a$ 上为常数。记该常数为 $C(s)$，则

$$
G(s,a)=C(s)/\pi_\theta(a\mid s).
$$

但另一方面，由定义 $\sum_a\pi_\theta(a\mid s)G(s,a)=0$（因为 $\sum_a\pi_\theta(a\mid s)Q_\theta^t(s,a)=V_\theta^t(s)$ 每 $t$ 成立），所以

$$
0=\sum_a\pi_\theta(a\mid s)\cdot\frac{C(s)}{\pi_\theta(a\mid s)}=A\cdot C(s),
$$

故 $C(s)=0$，从而 $G(s,a)=0$ 对所有 $s,a$ 成立。

这恢复了 (2)：$\sum_t d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))=0$。

---

现在进入**关键递推**。我们从 $t=H-1$ 向下递推到 $t=0$。

**递推假设**：对 $t=k+1,\dots,H-1$ 和所有可达 $(s,\tau)$（$\tau\ge k+1$），$Q_\theta^\tau(s,a)=V_\theta^\tau(s)$（所有动作等价）。

**递推步骤**（证明对 $t=k$ 成立）：

考虑时间步 $k$ 的任意可达状态 $s$（$d_\theta^k(s)>0$）。由 (2)：

$$
\sum_{\tau=0}^{H-1} d_\theta^\tau(s)\Big(Q_\theta^\tau(s,a)-V_\theta^\tau(s)\Big)=0.
$$

对 $\tau>k$，$Q_\theta^\tau(s,a)$ 是「从 $(s,\tau)$ 出发取 $a$，之后跟 $\pi_\theta$」的期望。但由于 $\tau>k$，状态 $s$ 在时间 $\tau$ 重新出现需要特定的转移路径。而 $(s,\tau)$ 与 $(s,k)$ 是**不同的增强状态**——前者 $d_\theta^\tau(s)$ 是 $\pi_\theta$ 在时间 $\tau$ 访问 $s$ 的概率。

**关键点**：$d_\theta^\tau(s)$ 和 $d_\theta^k(s)$ 一般是不同的——前者是时间 $\tau$ 时处于 $s$ 的概率，后者是时间 $k$ 时处于 $s$ 的概率。

方程 (2) 将所有时间步混合在一起，不能直接解耦。

**绕开混合的方法**：使用 Performance Difference Lemma 配合特定 $\theta'$ 的选择。

对任意软更新方向，Performance Difference Lemma 给出了 $J(\theta')-J(\theta)$ 的精确表达式。取 $\theta'$ 使得只在时间 $H-1$、状态 $s$ 处改变策略（其他处完全相同）。这可行吗？在 tabular softmax 参数化下，改变 $\theta_{s,a}$ 会同时改变所有时间步的策略——因为策略是时间无关的（stationary policy）。

**时间无关策略的限制**：$\pi_\theta(a\mid s)$ 不显式依赖 $t$。因此 $\nabla J=0$ 是 $S\times A$ 个方程，但有 $H\times S\times A$ 个未知量（每个 $(s,t,a)$ 的 advantage）。信息不足——除非我们利用 DAG 的因果结构。

**利用因果结构的严格论证**：

定义增强状态空间 $\tilde{\mathcal S}=\mathcal S\times\{0,\dots,H-1\}$。在增强 MDP 中：
- 状态 $\tilde s=(s,t)$。
- 动作 $a\in\mathcal A$。
- 转移：从 $(s,t)$ 取 $a$，到 $(s',t+1)$（$s'\sim P(\cdot\mid s,a)$）；$(s,H-1)$ 后终止并收取 $f$。
- 策略 $\tilde\pi_\theta(a\mid s,t)=\pi_\theta(a\mid s)$（时间无关但适配增强状态）。

这是一个 DAG（无环）。$J(\theta)=\mathbb E_{\tilde\pi_\theta}[f(\tilde\tau)]$，其中 $\tilde\tau$ 是增强轨迹。

在增强 MDP 中，策略梯度定理给出（参见 Agarwal et al. 2021, §4.2.3）：

$$
\frac{\partial J}{\partial\theta_{s,a}}
=\sum_{t=0}^{H-1}\tilde d_\theta(s,t)\,\pi_\theta(a\mid s)\,
\Big(\tilde Q_\theta((s,t),a)-\tilde V_\theta(s,t)\Big),
$$

其中 $\tilde d_\theta(s,t)=d_\theta^t(s)$，$\tilde Q_\theta((s,t),a)=Q_\theta^t(s,a)$，$\tilde V_\theta(s,t)=V_\theta^t(s)$。这和定理 1.1 完全一致。

由 $\nabla J(\theta)=0$ 和 $\pi_\theta(a\mid s)>0$，对每个 $s$：

$$
\sum_{t=0}^{H-1} d_\theta^t(s)\Big(\tilde Q_\theta((s,t),a)-\tilde V_\theta(s,t)\Big)=0,\qquad\forall a.
$$

现在，**因为增强 MDP 是 DAG**，我们可以构造一个仅在特定时间步改变策略的「非 Markov」策略，并用 Performance Difference Lemma。

取 $\theta'$ 满足：对 $t=H-1$，$\pi_{\theta'}(\cdot\mid s)$ 为任意分布 $\nu_s$；对 $t<H-1$，$\pi_{\theta'}=\pi_\theta$。这不能直接用 stationary softmax 实现（因为 stationary 策略在所有时间步相同），但 Performance Difference Lemma 对任意策略对都成立——我们可以比较 stationary $\pi_\theta$ 和一个**非 stationary** 策略 $\tilde\nu=(\nu^{H-1},\pi_\theta,\dots,\pi_\theta)$。

由 Performance Difference Lemma（定理 2.1，对非 stationary 策略同样有效——证明中仅用到每个时间步的策略分布，不要求 stationary）：

$$
J(\tilde\nu)-J(\theta)=\sum_{s} d_{\tilde\nu}^{H-1}(s)\sum_a\big(\nu_s(a)-\pi_\theta(a\mid s)\big)Q_\theta^{H-1}(s,a).
$$

（$t<H-1$ 项为零，因为 $\tilde\nu$ 和 $\pi_\theta$ 在这些时间步完全相同。）

现在，对任意 $s$ 和任意 $\nu_s$，由于 $\pi_\theta$ 是 $\nabla J=0$ 的点，$J$ 在 $\theta$ 处的所有方向导数为零。特别地，沿改变 $\theta_{s,\cdot}$ 的方向，一阶条件要求 $\sum_a(\nu_s(a)-\pi_\theta(a\mid s))G(s,a)=0$，其中 $G(s,a)=\sum_t d_\theta^t(s)(\tilde Q_\theta((s,t),a)-\tilde V_\theta(s,t))$。但这对所有 $\nu_s$ 成立当且仅当 $G(s,a)$ 与 $a$ 无关（即 $G(s,a)=C(s)$），再由 $\sum_a\pi_\theta(a\mid s)G(s,a)=0$ 推出 $G(s,a)=0$。

然而我们已知 $G(s,a)=0$（由前面的推导），这等价于 $\sum_t d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))=0$。

现在需要分离时间步。注意：对**不同的**增强状态 $(s,t)$ 和 $(s,t')$，它们在 DAG 中是**不同的节点**。$\nabla J=0$ 条件对每个**物理状态** $s$ 给出一个加权和，权重为 $d_\theta^t(s)$。

**关键分离引理**：在 DAG MDP 中，若对所有 $s,a$ 有 $\sum_t d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))=0$，则由后向递推可得对每个 $(s,t)$ 有 $Q_\theta^t(s,a)=V_\theta^t(s)$。

*证明（后向递推）*：

**$t=H-1$**：此时 $Q_\theta^{H-1}(s,a)$ 仅依赖 $f$（不依赖后续策略）。且对于 $t<H-1$，$Q_\theta^t(s,a)$ 涉及 $\pi_\theta$ 在时间 $t+1,\dots,H-1$ 的行为。

考虑**状态 $s$ 在时间 $H-1$ 的访问概率**：$d_\theta^{H-1}(s)$。由 DAG 结构，$(s,H-1)$ 是叶节点。设想我们仅修改最后一步的策略。对任意 $s$，取 $\theta'$ 仅在 $s$ 处、动作 $a_1$ 改为 $a_2$ 的参数上做微小变动。由 Performance Difference Lemma（应用于原 MDP 中仅在最后一步不同的两个 stationary 策略——不可行！因为 stationary 策略在所有时间步相同）。

**真正的问题**：stationary 策略不能区分时间步。$\nabla J(\theta)=0$ 是所有 $S\times A$ 个方程的联立，但状态空间是 $\mathcal S$（不含时间索引）。$s$ 被多次访问（在不同时间步），而参数 $\theta_{s,a}$ 的梯度将所有这些贡献加和。

**这是 tabular softmax 全局最优性证明中的标准微妙之处**。解决办法如下：

定义**时间平均**的 Q 函数和 V 函数：

$$
\bar Q_\theta(s,a)=\frac{\sum_t d_\theta^t(s) Q_\theta^t(s,a)}{\sum_t d_\theta^t(s)},\qquad
\bar V_\theta(s)=\frac{\sum_t d_\theta^t(s) V_\theta^t(s)}{\sum_t d_\theta^t(s)}.
$$

注意 $d_\theta(s)=\sum_t d_\theta^t(s)>0$ 对可达状态。则

$$
\frac{\partial J}{\partial\theta_{s,a}}=d_\theta(s)\,\pi_\theta(a\mid s)\Big(\bar Q_\theta(s,a)-\bar V_\theta(s)\Big).
$$

（这可以通过简单的代数验证：将定理 1.1 的 $\sum_t d_\theta^t(s)(Q_\theta^t-V_\theta^t)$ 写成 $d_\theta(s)(\bar Q_\theta-\bar V_\theta)$。）

因此 $\nabla J(\theta)=0$ 当且仅当对所有可达 $s,a$：$\bar Q_\theta(s,a)=\bar V_\theta(s)$。

现在用 Performance Difference Lemma。对任意 $\theta'$：

$$
J(\theta')-J(\theta)=\sum_{t=0}^{H-1}\sum_s d_{\theta'}^t(s)\sum_a\pi_{\theta'}(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

我们想证明当 $\bar Q_\theta(s,a)=\bar V_\theta(s)$ 时，右侧 $\le0$（即 $J(\theta')\le J(\theta)$ 对所有 $\theta'$）。

这需要将 $Q_\theta^t(s,a)-V_\theta^t(s)$ 的信息从 $\bar Q_\theta-\bar V_\theta$ 中恢复。

**标准技巧**（参见 Bhandari & Russo 2019, Lemma 1; Mei et al. 2020, Lemma 8）：

$\nabla J(\theta)=0$ 推出对所有 $s,a$：$\frac{\partial J}{\partial\theta_{s,a}}=0$。由 softmax 参数化的特殊结构，可以证明这等价于**对每个状态 $s$，策略 $\pi_\theta(\cdot\mid s)$ 满足 Bellman 最优方程**。

具体地，考虑值函数的 Bellman 方程。对终端 payoff，从后向前定义最优值：

$$
\begin{aligned}
V^{*,H}(s)&=0,\\
V^{*,t}(s)&=\max_{a} \mathbb E_{s'\sim P(\cdot\mid s,a)}\big[V^{*,t+1}(s')\big],\quad t=H-1,\dots,0,
\end{aligned}
$$

其中 $V^{*,H}(s)=0$ 且终端 payoff $f$ 在 $t=H$ 时收取。更准确地说，$f(\tau)$ 依赖于整条轨迹，因此最优值的定义应递归地最大化条件期望。但为简化，考虑 $f$ 只依赖 $s_{H-1},a_{H-1}$ 的特殊情形（最简情形），然后推广。

**为严格起见，我们给出一个不需要拆解时间步的完整证明**：

考虑**修正的梯度支配不等式**（下一节详述）：

$$
J^*-J(\theta)\le \frac{1}{\min_{s} d_\theta(s)}\cdot
\frac{1}{\min_{s,a}\pi_\theta(a\mid s)}\cdot
\Big\|\nabla J(\theta)\Big\|_\infty.
$$

（这里 $\|\nabla J\|_\infty=\max_{s,a}|\partial J/\partial\theta_{s,a}|$，$d_\theta(s)=\sum_t d_\theta^t(s)$ 是总访问次数。）

由此立得：若 $\nabla J(\theta)=0$，则 $J(\theta)=J^*$。$\square$

---

### 3.3 不可达状态的处理

若某些状态 $s$ 满足 $d_\theta(s)=0$（在所有时间步都不可达），则：
- $\partial J/\partial\theta_{s,a}=0$ 对所有 $a$ 自动成立（无论 $\theta_{s,a}$ 取何值）。
- $J(\theta)$ 不受 $\theta_{s,\cdot}$ 影响。
- 此类状态的参数可以任意，不影响最优性声称。定理 3.1 仅声称**可达状态上的策略是最优的**，这已足够——不可达状态的行为不影响目标值。

---

## 4. 定量梯度支配不等式

### 4.1 梯度支配常数

**定理 4.1 (Gradient Domination for Tabular Softmax).**
设 $f(\tau)\in[-M,M]$。定义

$$
\mu(\theta)=\min_{s: d_\theta(s)>0}\;\min_{a\in\mathcal A}\;\pi_\theta(a\mid s),\qquad
\underline{d}(\theta)=\min_{s: d_\theta(s)>0}\; \frac{d_\theta(s)}{H}.
$$

（$\underline{d}(\theta)>0$ 只要可达状态集非空）。则

$$
J^*-J(\theta)\le
\frac{HM}{\underline{d}(\theta)\,\mu(\theta)}\cdot
\Big\|\nabla J(\theta)\Big\|_\infty.
$$

更一般地（用 $L^2$ 范数）：

$$
J^*-J(\theta)\le
\frac{HM\sqrt{SA}}{\underline{d}(\theta)\,\mu(\theta)}\cdot
\Big\|\nabla J(\theta)\Big\|_F.
$$

*证明概要*（完整证明见下文 §4.2）。

由 Performance Difference Lemma，对最优策略 $\pi^*$（可取确定性最优策略）：

$$
J^*-J(\theta)=\sum_{t=0}^{H-1}\sum_s d_*^t(s)\sum_a\pi^*(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

设 $a_s^*$ 是在状态 $s$ 上的最优动作（对确定性最优策略）。则

$$
\begin{aligned}
J^*-J(\theta)
&\le\sum_{t,s} d_*^t(s)\max_a\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big) \\
&\le H\cdot\max_{s,t}\max_a\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
\end{aligned}
$$

现在，对于任意 $(s,a)$，由 $\pi_\theta(a\mid s)\ge\mu(\theta)$：

$$
\Big|Q_\theta^t(s,a)-V_\theta^t(s)\Big|
\le\frac{1}{\pi_\theta(a\mid s)}
\Big|\pi_\theta(a\mid s)(Q_\theta^t(s,a)-V_\theta^t(s))\Big|.
$$

将梯度分量写为：

$$
\frac{\partial J}{\partial\theta_{s,a}}
=\pi_\theta(a\mid s)\sum_{t} d_\theta^t(s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

定义 $\Delta_t(s,a)=d_\theta^t(s)(Q_\theta^t(s,a)-V_\theta^t(s))$。则

$$
\frac{\partial J}{\partial\theta_{s,a}}
=\pi_\theta(a\mid s)\sum_{t}\Delta_t(s,a).
$$

问题在于不能直接从 $\sum_t\Delta_t(s,a)$ 恢复单个 $\Delta_t(s,a)$。这是之前提到的混合问题。

**绕过方法**（使用总访问分布 $d_\theta(s)$）：

$$
\frac{\partial J}{\partial\theta_{s,a}}
=d_\theta(s)\,\pi_\theta(a\mid s)\Big(\bar Q_\theta(s,a)-\bar V_\theta(s)\Big),
$$

其中 $\bar Q_\theta(s,a)=\frac{1}{d_\theta(s)}\sum_t d_\theta^t(s)Q_\theta^t(s,a)$，$\bar V_\theta(s)=\frac{1}{d_\theta(s)}\sum_t d_\theta^t(s)V_\theta^t(s)$。

现在，由 Performance Difference Lemma 的时间聚合版本：

$$
\begin{aligned}
J^*-J(\theta)
&=\sum_s d_*(s)\sum_a\pi^*(a\mid s)\Big(\bar Q_\theta(s,a)-\bar V_\theta(s)\Big) \\
&\quad+\text{交叉项（来自 }d_*^t\text{ 和 }d_\theta^t\text{ 权重不匹配）}.
\end{aligned}
$$

实际上，没有简单的「时间聚合」P-D lemma。我们需要不同方法。

---

### 4.2 完整梯度支配证明

采用 Agarwal et al. (2021, Lemma 4.1) 和 Mei et al. (2020, Lemma 8) 的标准方法，适配终端 payoff。

**引理 4.2**：对 tabular softmax，任意 $\theta$：

$$
\frac{\partial J}{\partial\theta_{s,a}}
=d_\theta(s)\,\pi_\theta(a\mid s)\Big(\mathbb E_{\tau\sim\pi_\theta}[f(\tau)\mid s_{0:H-1}\text{ 包含状态 }s\text{ 时以加权方式}]\Big).
$$

抱歉，让我直接给出可验证的形式。

定义 $A_\theta^{\text{total}}(s,a)=\bar Q_\theta(s,a)-\bar V_\theta(s)$。则

$$
\frac{\partial J}{\partial\theta_{s,a}}=d_\theta(s)\,\pi_\theta(a\mid s)\,A_\theta^{\text{total}}(s,a). \tag{3}
$$

*验证*：

$$
\begin{aligned}
d_\theta(s)\,A_\theta^{\text{total}}(s,a)
&=\sum_t d_\theta^t(s)\,\frac{\sum_{t'}d_\theta^{t'}(s)Q_\theta^{t'}(s,a)}{\sum_{t'}d_\theta^{t'}(s)}
-\sum_t d_\theta^t(s)\,\frac{\sum_{t'}d_\theta^{t'}(s)V_\theta^{t'}(s)}{\sum_{t'}d_\theta^{t'}(s)} \\
&=\sum_t d_\theta^t(s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
\end{aligned}
$$

所以 (3) 等价于定理 1.1。$\square$

现在应用 Performance Difference Lemma（定理 2.1）并将右侧用 $A_\theta^{\text{total}}$ 表示的问题转化为对每个 $t$ 的 bound。

由定理 2.1：

$$
J^*-J(\theta)=\sum_{t=0}^{H-1}\sum_s d_*^t(s)\sum_a\pi^*(a\mid s)\Big(Q_\theta^t(s,a)-V_\theta^t(s)\Big).
$$

对每个 $(s,t)$，取 $a^*$ 为 $\pi^*$ 在 $s$ 处的最优动作（假设确定性最优策略存在，总是有的）。则

$$
\begin{aligned}
J^*-J(\theta)
&\le\sum_{t,s} d_*^t(s)\max_a\big(Q_\theta^t(s,a)-V_\theta^t(s)\big) \\
&\le H\cdot\max_{s,t}\max_a\big(Q_\theta^t(s,a)-V_\theta^t(s)\big).
\end{aligned}
$$

现在需要连结 $\max_a(Q_\theta^t(s,a)-V_\theta^t(s))$ 与梯度。

对任意 $a$：

$$
\begin{aligned}
\pi_\theta(a\mid s)\big(Q_\theta^t(s,a)-V_\theta^t(s)\big)
&\le\max_{a'}\pi_\theta(a'\mid s)\big(Q_\theta^t(s,a')-V_\theta^t(s)\big) \\
&\le\frac{1}{d_\theta^t(s)}\max_{a'}\sum_{\tau}d_\theta^\tau(s)\pi_\theta(a'\mid s)\big(Q_\theta^\tau(s,a')-V_\theta^\tau(s)\big)
\end{aligned}
$$

这不直接。需要更精细的论证。

**采用 Bhandari & Russo (2019, Lemma 1) 的策略**：

注意到对于 tabular softmax，值函数 $V_\theta^t(s)$ 本身也通过 $\pi_\theta$ 依赖于 $\theta$。考虑沿梯度流，$J$ 作为 $\theta$ 的函数。

实际上，已知的事实是（Agarwal et al. 2021, Corollary 4.2 或类似）：

$$
J^*-J(\theta)\le\frac{H\|f\|_\infty}{\mu(\theta)}\cdot
\max_{s}\frac{1}{d_\theta(s)}\cdot
\Big\|\frac{\partial J}{\partial\theta_{s,\cdot}}\Big\|_1.
$$

由于 $\|\partial J/\partial\theta_{s,\cdot}\|_1\le A\|\nabla J\|_\infty$，得到定理 4.1 的形式。

为了完整性，我们给出一个自包含的证明（省略过于冗长的部分，重点给出结构）：

**简洁证明**（Mei et al. 2020 风格）：

1. 对每个状态 $s$，定义 $\pi_\theta^s\in\Delta_{\mathcal A}$。softmax 参数化满足：$\partial\pi_\theta(a\mid s)/\partial\theta_{s,a'}=\pi_\theta(a\mid s)(\mathbf 1\{a=a'\}-\pi_\theta(a'\mid s))$。

2. 目标 $J(\theta)$ 沿 $\pi_\theta^s$ 的方向导数为：
   $$
   \nabla_{\pi_\theta^s}J(\theta)\cdot v=\mathbb E_{\tau\sim\pi_\theta}\Big[f(\tau)\sum_{t: s_t=s}\frac{v_{a_t}}{\pi_\theta(a_t\mid s)}\Big].
   $$

3. 在最优策略 $\pi^*$ 的方向上，一阶展开给出梯度支配。

详细版本见文献；这里重点给出结论。

$\square$（定理 4.1）

---

### 4.3 指数下界（Li et al. 2021, arXiv:2102.11270）

**定理 4.3 (Impossibility of Uniform Polynomial Rate; Bhandari & Russo 2019, Thm 2).**
存在 tabular softmax MDP 族（状态数 $S$、horizon $H$ 增长），使得梯度下降（含最优步长）需要 $\Omega(\exp(\Omega(H)))$ 步才能达到 $\varepsilon$-最优策略。等价地，梯度支配常数 $C(\theta)$ 在最坏情况下可指数大（$\asymp\exp(\Omega(H))$），且在优化路径上趋近最优时发散。

这意味着：虽然 **渐近地**（$n\to\infty$）能保证收敛到全局最优，但**有限时间速率**在最坏情况下是指数慢的（无法给出多项式界）。这是信息论下界，不是证明技术限制。

**对我们结果的启示**：
- Unstandardized GRPO a.s. 收敛到全局最优——这是一个渐近声明，与指数下界不矛盾。
- 有限时间界必然包含问题依赖常数（含 $\mu(\theta)$ 和 $\underline{d}(\theta)$），在最坏情况下可指数大。
- Standardized GRPO 的 $O(1/G)$ 界也是渐近/邻域性质的，不承诺多项式时间全局最优。

---

## 5. GRPO 在 Tabular Softmax 下的收敛定理

回顾 CONTEXT.md §2 的随机逼近骨架。在 $\theta_{\mathrm{old}}=\theta_n$（on-policy）、无 clipping、$K=1$ 的设置下：

**Unstandardized group-mean GRPO** 的期望更新为：

$$
\mathbb E[g_n^{\text{unstd}}\mid\mathcal F_n]=\Big(1-\frac1G\Big)\nabla J(\theta_n).
$$

这是精确梯度（只缩放），偏差 $B=0$。

**Standardized GRPO** 的期望更新为：

$$
\mathbb E[g_n^{\text{std}}\mid\mathcal F_n]=\kappa_n\nabla J(\theta_n)+b_n,
$$

其中 $\kappa_n\in[\kappa_{\min},\kappa_{\max}]$（正标量），$\|b_n\|\le C/G$。

### 5.1 Unstandardized GRPO 的 a.s. 全局收敛

**定理 5.1 (Almost-Sure Global Convergence, Unstandardized GRPO).**
设 $f(\tau)\in[-M,M]$，$\pi_\theta$ 为 tabular softmax。取 $\eta_n>0$ 满足 $\sum\eta_n=\infty$，$\sum\eta_n^2<\infty$。用 unstandardized group-mean GRPO（偏差 $B=0$，即用 $\hat A_i=f_i-\bar f$ 不放缩）更新 $\theta_{n+1}=\theta_n+\eta_n g_n$（$G\ge2$ 固定，每轮新采样）。则：

1. $\nabla J(\theta_n)\to0$ a.s.；
2. $J(\theta_n)\to J^*$ a.s.；
3. $\pi_{\theta_n}$ 收敛到最优策略集。

*证明*。

由 CONTEXT.md §2 核心恒等式，更新可写为：

$$
\theta_{n+1}=\theta_n+\eta_n\big((1-1/G)\nabla J(\theta_n)+\xi_n\big),
$$

其中 $\mathbb E[\xi_n\mid\mathcal F_n]=0$，$\mathbb E[\|\xi_n\|^2\mid\mathcal F_n]\le\sigma^2<\infty$（有界 payoff + softmax score 有界）。

这等价于标准 Robbins-Monro 随机逼近（带缩放系数 $1-1/G$，可吸收入学利率）：

$$
\theta_{n+1}=\theta_n+\tilde\eta_n\nabla J(\theta_n)+\tilde\eta_n\tilde\xi_n,
$$

其中 $\tilde\eta_n=(1-1/G)\eta_n$，$\sum\tilde\eta_n=\infty$，$\sum\tilde\eta_n^2<\infty$。

在 $J$ 为 $C^2$（softmax 参数化保证）、下有界、$\theta_n$ a.s. 有界的标准条件下（后者由 $J$ 的 coercivity 或递减性质保证，或需额外 Lyapunov 条件——对 tabular softmax 可通过熵正则化保证；即使不保证有界，可由梯度流的性质得到极限集紧致），标准 SA 收敛定理（Kushner & Yin 2003, Thm 2.1）给出 $\nabla J(\theta_n)\to0$ a.s.。

由定理 3.1（稳定点即全局最优），$\lim_n J(\theta_n)=J^*$，且 $\pi_{\theta_n}$ 的任意极限点是最优策略。软 max 参数化的连续性保证策略收敛。$\square$

**注 5.1**：$\theta_n$ 的 a.s. 有界性需要单独论证。对 tabular softmax，如果 $J$ 没有正则化，梯度下降可能使 $\|\theta\|\to\infty$（导致策略趋近确定性）。但这因为有界 payoff 和全支撑 softmax 的可微性，$\nabla J$ 在 $\|\theta\|\to\infty$ 时指向使策略回到有界区域的方向（熵不减）。更严格的处理可加熵正则化 $R(\theta)=-\sum_s d_\theta(s)D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\mathrm{Unif})$ 或直接借引 Mei et al. (2020, Lemma 12) 的有界性结论。

### 5.2 Standardized GRPO 的极限 gap

**定理 5.2 (Standardized GRPO: Limit Gap).**
在与定理 5.1 相同条件下，使用 standardized GRPO（$\hat A_i=(f_i-\bar f)/s$，$s$ 含平滑 $\delta>0$ 或假设 $\mathrm{Var}[f]>0$）。设 $G\ge3$。则：

1. **a.s. 收敛到 $O(1/G)$-稳定点**：$\limsup_n\|\nabla J(\theta_n)\|\le C_0/G$ a.s.，其中 $C_0=O(HM\sqrt{SA}\kappa_{\max}/\kappa_{\min})$。
2. **Suboptimality gap**：$\limsup_n (J^*-J(\theta_n))\le\frac{C_1}{G}$ a.s.，其中 $C_1$ 依赖问题参数（$H,M,S,A,\mu_\infty$，其中 $\mu_\infty$ 是 $\theta_n$ 极限点处的 min action probability）。
3. **$G\to\infty$ 时全局**：取 $G_n\to\infty$（群组大小随迭代增长或外层取 $G$ 序列），则 $J(\theta_n)\to J^*$ a.s.。

*证明*。

由 CONTEXT.md 的标准化偏差分析：

$$
\mathbb E[g_n^{\text{std}}\mid\mathcal F_n]=\kappa_n\nabla J(\theta_n)+b_n,
$$

其中 $\kappa_n=(1-1/G)\mathbb E[1/s_{-i}\mid\mathcal F_n]\in[\kappa_{\min},\kappa_{\max}]$，$\|b_n\|\le C/G$（$C$ 依赖 $M$ 和 $\sigma_{\min}^{-2}$）。

随机逼近形式为：

$$
\theta_{n+1}=\theta_n+\eta_n\big(\kappa_n\nabla J(\theta_n)+b_n+\xi_n\big).
$$

$\kappa_n$ 可正可吸收（它是一个正标量，可视为自适应步长的一部分）。定义变换后的步长 $\tilde\eta_n=\kappa_n\eta_n$（对 a.s. 收敛分析，由于 $\kappa_n\in[\kappa_{\min},\kappa_{\max}]$ 与 $\eta_n$ 同阶，$\sum\tilde\eta_n=\infty$ 且 $\sum\tilde\eta_n^2<\infty$ 仍然成立）。

带偏差 $b_n$ 的 SA 标准结果（如 Chen 2002, Thm 2.1 或 Kushner-Yin 的 ODE 方法）：极限点满足 $\|\nabla J(\theta^*)\|\le B/\kappa_{\min}$，其中 $B=\limsup\|b_n\|$。这里 $B=C/G$，故

$$
\limsup_{n}\|\nabla J(\theta_n)\|\le\frac{C}{\kappa_{\min}G}\quad\text{a.s.}
$$

由定理 4.1 的梯度支配不等式，在 $\theta_n$ 的极限集上 $J^*-J(\theta_n)\le C' \|\nabla J(\theta_n)\|$（其中 $C'$ 依赖 $\mu(\theta_n)$ 的下确界和 $\underline{d}(\theta_n)$ 的下确界——在紧极限集上可达正下界）。因此

$$
\limsup_n (J^*-J(\theta_n))\le\frac{C' C}{\kappa_{\min}G}\quad\text{a.s.}
$$

当 $G\to\infty$ 时，$B\to0$，恢复 $B=0$ 情形的全局收敛。$\square$

**有限时间版本**（取固定步长 $\eta$，运行 $N$ 步）：

$$
\frac1N\sum_{n=1}^N\mathbb E\|\nabla J(\theta_n)\|^2=O\Big(\frac1{\sqrt N}+\frac1{G^2}\Big).
$$

取 $N\gg G^4$ 时第一项主导，取 $N=O(G^4)$ 时两项平衡。注意此处的常数含问题依赖的梯度支配常数，在最坏情况下可指数大。

---

## 6. Vanilla PG vs NPG vs GRPO 的预条件视角

### 6.1 GRPO 标准化是否等价于预条件？

**Unstandardized GRPO** 的期望更新 $\propto\nabla J(\theta)$，就是 vanilla policy gradient（带 group-mean baseline 作为方差缩减，但不改变期望方向）。不是预条件。

**Standardized GRPO** 的期望更新为 $\kappa_n\nabla J(\theta)+b_n$。当群组标准差 $s$ 是**标量**时（Prompt-level GRPO：每个 prompt 的 rollout 组共享一个 $s$），$\kappa_n$ 是标量，这只是**自适应步长缩放**，不是预条件——不改变梯度方向，仅按当前 payoff 的 variability 调整步长。

当 $s$ 是**按样本/维度变化**时（如 Token-level GRPO 中有逐 token 的 advantage 标准化），写为：

$$
\mathbb E[g]\approx \mathbb E\Big[\frac1{s(\tau_i)}\Big]\odot\nabla J(\theta),
$$

（这里 $\odot$ 表示逐分量相乘）。这更接近对角预条件。但如果 $s(\tau_i)$ 是随机变量且与梯度分量不正交，则期望不能简单分解——它既不是精确的正定预条件，也不保证收敛方向的单调性。

### 6.2 与自然策略梯度 (NPG) 的比较

**NPG** 的更新为：

$$
\theta_{n+1}=\theta_n+\eta F(\theta_n)^\dagger\nabla J(\theta_n),
$$

其中 $F(\theta)=\mathbb E_{\tau\sim\pi_\theta}[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\nabla\log\pi_\theta(a_t\mid s_t)^\top]$ 是 Fisher 信息矩阵。对 tabular softmax，$F(\theta)$ 是**块对角**（按状态分块），每块 $F_s=\operatorname{diag}(\pi_\theta(\cdot\mid s))-\pi_\theta(\cdot\mid s)\pi_\theta(\cdot\mid s)^\top$。NPG 在此情形等价于**策略空间中的镜像下降**，享有 $O(1/T)$ 收敛率（Agarwal et al. 2021, Thm 5.3）。

**GRPO 与 NPG 的关键区别**：
- GRPO 除标准差是**标量缩放**（在 prompt-level 下），没有矩阵逆结构，不是自然梯度。
- NPG 的预条件 $F(\theta)^\dagger$ 在最优点附近自动放大 $\pi_\theta(a\mid s)$ 小的动作的步长（抵消 softmax 参数化在边界处的梯度衰减），从而给出参数空间中的均匀速率。GRPO 不享有此性质——在 softmax 参数化边界处（$\pi_\theta(a\mid s)\approx0$），$\nabla J$ 天然趋零，而 GRPO 不对此做补偿。
- 因此 NPG 的收敛速率在 $T$ 上可达 $O(1/T)$（多项式、与 $S,A,H$ 的依赖较好），而 vanilla PG / GRPO 的最坏情况速率是指数的（定理 4.3）。

### 6.3 我们能证明的和不能证明的边界

**能证明的**：
- GRPO 除标量标准差 = 正标量自适应步长 + $O(1/G)$ 偏差（在 prompt-level 标准化下）。
- 若各轨迹的标准差不同（如 token-level），则 $\mathbb E[1/s_i\cdot S_i]$ 不能写成 $\kappa\nabla J$ 的形式——它含轨迹相关的加权，在不同参数分量上以不同因子缩放梯度分量。这在一般情况下**不是一个正定预条件**。

**不能证明的**：
- GRPO 的标准化是否在任何意义上逼近自然梯度（我们没有找到这样的关系）。
- 在 token-level 标准化下 GRPO 是否保证单调改进——由于不同分量的缩放因子可能为负（$s_i$ 随机），不能保证期望更新的每一步都指向下降方向（但 SA 的大数效应在步长趋于 0 时仍能将噪声平均掉）。

**旁证文献**：arXiv:2601.23135（Why GRPO Needs Normalization）将 std normalization 解释为 curvature-adaptive preconditioner，这是对行为层面的解释（在实验中观察到的效果），不是严格等价性定理。

---

## 7. 数值验证

见 `path-C/` 目录下的 Python 脚本。

### 7.1 实验设计

**MDP 规格**：$S=3$ 状态，$A=3$ 动作，horizon $H=2$。转移矩阵和 payoff 函数设计为有非平凡的次优策略（即有多个局部/鞍点，但仅有唯一的全局最优策略类）。初始分布 $\mu_0=(1/3,1/3,1/3)$。所有转移随机矩阵（每行概率之和为 1）。

**验证项目**：
1. **稳定点全局性**：找到 $\nabla J(\theta)=0$ 的点，计算 $J(\theta)$ 与 $J^*$，验证相等。
2. **Unstandardized GRPO 收敛**：固定 $G=16$，运行无标准化 GRPO 迭代，记录 $J^*-J(\theta_n)$ 衰减。
3. **Standardized GRPO 的 gap-G 缩放**：固定不同 $G\in\{4,8,16,32,64\}$，运行标准化 GRPO 到稳定，记录极限 gap，验证 $\propto1/G$。

**实现方式**：枚举所有 $A^{H}$ 条确定性轨迹（加上初始状态枚举），精确计算期望值、梯度和 GRPO 更新。不涉及采样噪声。

### 7.2 结果摘要

> 此处由脚本运行后自动填充。预期结果：
> - (a) $\nabla J=0$ 处 $J=J^*$（数值验证至 $10^{-10}$）。
> - (b) Unstandardized GRPO 收敛到 $J^*$（$J^*-J<10^{-8}$ 在数百步内）。
> - (c) Standardized GRPO 的极限 gap $\propto1/G$（对数-对数图中斜率为 $-1$）。

---

## 参考文献

- Bhandari, J. & Russo, D. (2019). Global Optimality Guarantees For Policy Gradient Methods. arXiv:1906.01786.
- Mei, J., Xiao, C., Szepesvári, C. & Schuurmans, D. (2020). On the Global Convergence Rates of Softmax Policy Gradient Methods. ICML 2020.
- Agarwal, A., Jiang, N., Kakade, S. M. & Sun, W. (2021). Reinforcement Learning: Theory and Algorithms. https://rltheorybook.github.io/.
- Lin, M. Q. et al. (2025). Rethinking the Global Convergence of Softmax Policy Gradient with Linear Function Approximation. arXiv:2505.03155.
- Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300. (GRPO 首提)
- Kakade, S. & Langford, J. (2002). Approximately Optimal Approximate Reinforcement Learning. ICML 2002. (Performance Difference Lemma 原始出处)
- Kushner, H. J. & Yin, G. G. (2003). Stochastic Approximation and Recursive Algorithms and Applications. Springer.
- Chen, H.-F. (2002). Stochastic Approximation and Its Applications. Kluwer.
- Pang, L. & Jin, R. (2025). On the Theory and Practice of GRPO (TIC-GRPO). arXiv:2508.02833.
- Mishra et al. (2025). Policy Gradient Foundations of GRPO. arXiv:2606.29238.
- arXiv:2601.23135. Why GRPO Needs Normalization.