# 1. 模型、目标与假设

## 1.1 为什么需要重新建模

GRPO 的实现包含四个互相纠缠的机制：

1. **群组采样**：同一个 prompt 采 $G$ 条轨迹，用组内统计量构造 baseline；
2. **组内标准化**：$\hat A_i=(R_i-\bar R)/s$，其中 $s$ 是组内样本标准差；
3. **PPO clipping**：对 importance ratio $\rho_i(\theta)=\pi_\theta(\tau_i)/\pi_{\theta_{\rm old}}(\tau_i)$ 做双侧截断；
4. **长度归一化与 KL**：目标中对每条轨迹除以 $|o_i|$，并减去对 reference policy 的 KL。

已有理论工作通常只抓住其中一两个机制：TIC-GRPO 抓 clipping 与 old-policy mismatch，U-statistic 抓组内 baseline 的统计效率，GMC-GRPO 抓异步 stale rollout。本文的目标是给出一个**统一的、可检验的**收敛框架，把上述四个机制都放进同一个随机逼近（stochastic approximation, SA）模型，并明确哪些偏差会消失、哪些不会。

## 1.2 有限 horizon MDP

固定一个 prompt 分布 $\mu$。为了记号简洁，先把 prompt 吸收进初始状态。**注意**：以下定理先对**固定单个 prompt $q$** 陈述；多 prompt 的 batch 版本不能简单地对 $q$ 取期望后沿用标量 $\kappa$。对 $q$ 取期望后，drift 一般是 $\mathbb E_q[\kappa_q\nabla J_q]$，不是标量乘 $\nabla J$；只有当 $\kappa_q$ 同质或梯度共线时才退化为标量。这个 scope 修正在 `08-multi-prompt.md` 中给出精确反例和 global-std 修复。考虑有限状态空间 $\mathcal S$、有限动作空间 $\mathcal A$、horizon $H<\infty$ 的 episodic MDP：

- 初始状态 $s_0\sim\mu$；
- 在状态 $s_t$ 执行动作 $a_t\sim\pi_\theta(\cdot\mid s_t)$；
- 转移 $s_{t+1}\sim P(\cdot\mid s_t,a_t)$；
- 轨迹 $\tau=(s_0,a_0,\ldots,s_{H-1},a_{H-1})$，终端 payoff $f(\tau)$。

对 LLM，状态是 prompt 加已生成 token，动作是下一个 token，转移是确定性的拼接；取 $H$ 为最大生成长度，轨迹空间有限（虽然巨大）。因此下面的有限 MDP 模型是对 LLM 设置的忠实抽象，而不是为了证明而做的过度简化。可变长度可以用终止 token 和 $H$ 内的 padding 处理。

**策略类**：$\pi_\theta(a\mid s)$ 对每个 $\theta\in\Theta\subseteq\mathbb R^d$ 满足 $\pi_\theta(a\mid s)>0$（full support），且 $\theta\mapsto\log\pi_\theta(a\mid s)$ 可微。Softmax 参数化、log-linear 策略、带 softmax 输出的神经网络都满足 full support；实际实现中的数值下溢不属于数学模型的范畴。

**目标**：给定有界 reward $R(\tau)\in[0,R_{\max}]$ 和 token 权重 $w(\tau)\in[w_{\min},w_{\max}]$，定义

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\big[R(\tau)w(\tau)\big].
$$

这里 $w$ 统一了三种常见设置：

- $w\equiv1$：标准 outcome reward；
- $w(\tau)=1/|\tau|$：GRPO 原始论文的 per-response length normalization；
- $w(\tau)=1/H$：DAPO/TIC-GRPO 的 uniform length normalization。

把 $f(\tau)=R(\tau)w(\tau)$ 看作终端 payoff，则 $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)]$。注意 $f$ 可以依赖整条轨迹，不要求对 token 加性；这覆盖 outcome reward、length-weighted reward，以及把 process reward 汇总成终端 payoff 的情形。

**KL 正则**：令 $\mathrm{KL}(\theta)=\mathbb E_{s\sim d_\theta}\big[\mathrm{KL}(\pi_\theta(\cdot\mid s)\|\pi_{\rm ref}(\cdot\mid s))\big]$（或等价的 per-token 平均 KL），$\beta\ge0$。正则目标为

$$
J_\beta(\theta)=J(\theta)-\beta\,\mathrm{KL}(\theta).
$$

主定理先对 $\beta=0$ 陈述；$\beta>0$ 时把 $-\beta\nabla\mathrm{KL}(\theta)$ 当作一个额外的光滑漂移项，所有估计不变（见 §3.6）。

## 1.3 score 与 policy gradient

对轨迹 $\tau$ 定义 score

$$
S(\tau)=\sum_{t=0}^{H-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

在有限轨迹空间上，$\nabla_\theta\mathbb E_{\tau\sim\pi_\theta}[f(\tau)]=\mathbb E[f(\tau)S(\tau)]$ 由

$$
\nabla_\theta P_\theta(\tau)=P_\theta(\tau)S(\tau)
$$

和有限求和直接得到。因此

$$
\nabla J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\big[f(\tau)S(\tau)\big]=\mathbb E\big[R(\tau)w(\tau)S(\tau)\big].
$$

这就是本文反复使用的 policy gradient 恒等式。它不需要 $f$ 对 token 加性，也不需要对 $\gamma$-折扣做特殊处理；$H$ 有限即可。

## 1.4 GRPO 估计量

外层第 $n$ 轮，令 old/behavior policy 为 $\pi_{\theta_{\rm old}}$，采 $G$ 条 i.i.d. 轨迹 $\tau_1,\ldots,\tau_G\sim\pi_{\theta_{\rm old}}$，记 $R_i=R(\tau_i)$，$w_i=w(\tau_i)$，$S_i=S(\tau_i)$（$S_i$ 在 $\theta$ 处取值）。组内统计量：

$$
\bar R=\frac1G\sum_{j=1}^G R_j,\qquad s=\sqrt{\frac1G\sum_{j=1}^G(R_j-\bar R)^2+\delta^2},
$$

其中 $\delta>0$ 是数值平滑（GRPO 实现中通常给 std 加一个小常数；$\delta=0$ 的情形见 §2.5）。组内标准化 advantage：

$$
\hat A_i=\frac{R_i-\bar R}{s}.
$$

对参数 $\theta$（内层第 $k$ 步），**token-level** ratio 与 clipping 导数系数为

$$
\rho_{i,t}(\theta)=\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}{\pi_{\theta_{\rm old}}(a_{i,t}\mid s_{i,t})},\qquad
c_{i,t}(\theta)=
\begin{cases}
\rho_{i,t}(\theta), & \hat A_i>0,\ \rho_{i,t}(\theta)\le1+\epsilon,\\
\rho_{i,t}(\theta), & \hat A_i<0,\ \rho_{i,t}(\theta)\ge1-\epsilon,\\
0, & \text{otherwise}.
\end{cases}
$$

这里的方向必须核对：对 $\hat A_i>0$，目标项 $\rho_{i,t}\hat A_i$ 随 $\rho_{i,t}$ 增加；min 在 $\rho_{i,t}\le1+\epsilon$ 时取 $\rho_{i,t}\hat A_i$，超过 $1+\epsilon$ 后平坦为 $(1+\epsilon)\hat A_i$。对 $\hat A_i<0$，$\rho_{i,t}\hat A_i$ **随 $\rho_{i,t}$ 增加而下降**；min 在 $\rho_{i,t}<1-\epsilon$ 时取 $(1-\epsilon)\hat A_i$（平坦），在 $\rho_{i,t}\ge1-\epsilon$ 时取 $\rho_{i,t}\hat A_i$。梯度上升因此把坏动作的 $\rho_{i,t}$ 往下推，但在 $\rho_{i,t}<1-\epsilon$ 后失去梯度。所以上式是两个“改善方向上的信任域”：好动作最多推到 $1+\epsilon$，坏动作最多压到 $1-\epsilon$。原始 GRPO 是 token-level clipping，不是 sequence-level；这一点在 $K=1$ 时无差别（所有 $\rho_{i,t}=1$），在 $K>1$ 时影响信任域半径，见 §4。

单步 GRPO 梯度估计为

$$
g=\frac1G\sum_{i=1}^G\hat A_i\,w_i\sum_{t=1}^{T_i}c_{i,t}(\theta)\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t})-\beta\nabla\mathrm{KL}(\theta).
$$

更新规则：

$$
\theta_{n,k+1}=\theta_{n,k}+\eta_n g_{n,k},\qquad k=0,\ldots,K-1,
$$

每个外层刷新 $\theta_{\rm old}\leftarrow\theta_{n,K}$。主定理先处理 $K=1$；$K>1$ 的扰动分析见 §3.4。

**关键观察（$K=1$ 时 clipping 不激活）**：当 $\theta=\theta_{\rm old}$ 时所有 token ratio $\rho_{i,t}=1$，而 $1\in(1-\epsilon,1+\epsilon)$，故 $c_{i,t}(1)=1$。所以每个外层的第一步永远落在信任域内部，clipping 对第一步的梯度没有任何影响；此时 $g$ 退化为 $(1/G)\sum_i\hat A_iw_iS_i$，其中 $S_i=\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t})$。clipping 只在同一批数据被重复使用、$\theta$ 偏离 $\theta_{\rm old}$ 时才会激活。这一点对理解“GRPO 的收敛性是否被 clipping 破坏”至关重要。

## 1.5 假设

下面是主定理使用的假设。每条都注明来源/可 relaxation 的方向；§6 会逐条讨论必要性。

**(A1) 有界reward与权重**：$R(\tau)\in[0,R_{\max}]$，$w(\tau)\in[w_{\min},w_{\max}]$，$0<w_{\min}\le w_{\max}<\infty$。

> 这是 RLVR 的标准设置（正确性/格式 reward 通常在 $[0,1]$ 或 $[0,2]$）。Reward model 可能无界，但实际实现会 clip；无界 sub-Gaussian 情形可用截断 + 尾估计处理，见 §6.4。

**(A2) 策略正则性**：存在 $B_s,L_s<\infty$，使得对所有 $\theta,\theta'\in\Theta$、所有 $(s,a)$，

$$
\|\nabla_\theta\log\pi_\theta(a\mid s)\|\le B_s,\qquad
\|\nabla_\theta\log\pi_\theta(a\mid s)-\nabla_\theta\log\pi_{\theta'}(a\mid s)\|\le L_s\|\theta-\theta'\|.
$$

> 这是 PPO/GRPO 理论中的标准 Lipschitz score 假设（TIC-GRPO Assumption 4.1 只要求 Lipschitz，不要求有界；我们额外要求有界是为了给出显式方差常数）。在紧参数集 $\Theta$ 上，若 score 连续，则有界性是自动的；真正的假设是 Lipschitz。对 softmax/log-linear 策略，在参数有界时成立；对一般神经网络，可通过 weight clipping/spectral norm 控制。

**(A3) 参数紧性**：存在紧凸集 $\Theta\subset\mathbb R^d$，所有迭代 $\theta_{n,k}\in\Theta$。

> 可由投影 $\theta\leftarrow\Pi_\Theta(\theta)$ 或 weight decay 保证。对 softmax，参数存在“所有 logits 同加常数”的规范不变性，因此不假设紧性时参数可能沿冗余方向漂移；这是技术性问题，不是算法本质。§6.3 讨论如何去掉。

**(A4) 目标光滑性**：$J_\beta$ 在 $\Theta$ 上 $L$-光滑，即 $\|\nabla J_\beta(\theta)-\nabla J_\beta(\theta')\|\le L\|\theta-\theta'\|$，且 $J_\beta$ 有下界 $J_{\min}>-\infty$。

> 由 (A2)、$f$ 有界、$\Theta$ 紧可得（见 §2.7 的引理 2.7）。KL 项的平滑性单独假设或由 $\pi_{\rm ref}$ 的 full support 得到。

**(A5) 步长**：$\eta_n>0$，$\sum_n\eta_n=\infty$，$\sum_n\eta_n^2<\infty$，且 $\eta_n\to0$。

> Robbins-Monro 标准条件。有限时间界会给出常数步长的版本，不依赖 $\sum\eta_n^2<\infty$。

**(A6) 群组规模与平滑**：$G\ge3$，$\delta>0$。

> $G\ge3$ 用于 leave-one-out 标准差的 $O(1/G)$ 偏差界；$G=2$ 时 leave-one-out 标准差退化，见 §2.5。$\delta>0$ 是 GRPO 实现中的数值平滑，保证 $s,s_{-i}\ge\delta$。

**(A7) 噪声**：给定 $\mathcal F_n$（包含 $\theta_n$ 和 old policy），群组样本条件独立；估计量 $g_n$ 的条件期望为 $\kappa_n\nabla J_\beta(\theta_n)+b_n$，条件方差有界。

> 由 (A1)-(A3) 和 $s\ge\delta$ 自动成立；$K=1$ 时 ratio 恒为 1，估计量有界。$K>1$ 时需要瞬态信任域条件（在 $\eta_n\to0$ 下渐近自动成立），见 §3.4。

## 1.6 本文的“一般性”指什么

“一般情况”在本报告中指：

- 任意有限 horizon MDP（不限于 bandit，不限于 RLVR 的二元 reward）；
- 任意满足 (A2) 的可微策略参数化（不限于 tabular softmax；神经网络在参数有界、score 有界时也可）；
- 任意 $G\ge3$、任意 $\epsilon\in(0,1)$、任意 $\beta\ge0$、任意 $K\ge1$（$K>1$ 需信任域条件）；
- reward 可以是 outcome-level、length-weighted、process-level 汇总；
- 结论覆盖：**固定单 prompt**的稳定点收敛（无偏 variant）与 $O(1/G)$-稳定邻域（标准 variant）；**多 prompt batch** 的精确抵消不可能性（`08` 定理 8.3）；**global-std** 的有限步 $O(1/\sqrt N)$ 界（`08` 定理 8.15）；未标准化 variant 在 bandit/contextual bandit 下的 population 全局性（到 Mei et al. 2020 的归约）；以及 full MDP 在额外 gradient-dominance 条件下的全局最优（充分条件，不是免费结论）。

我们不声称一般非线性策略或 **tied/parameter-shared stationary softmax（LLM 式）** 下的全局最优——这与非凸优化的已知现象一致；§5.3 给出了该设定下的显式次优稳定点反例（它**不是**标准 tabular MDP 的反例），§6 会进一步给出边界。
