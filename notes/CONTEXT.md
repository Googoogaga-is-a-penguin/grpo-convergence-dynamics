# GRPO 收敛性研究：共享上下文（v1）

> 本文件是主 agent 与各 subagent 的共享背景。所有工作都在 `/home/ithea/projects/rl/` 下进行。
> 目标不是复述 GRPO 的实验效果，而是给出**一般情况下**的收敛性建模、假设、严格证明与边界反例。

## 0. 研究问题

GRPO（Group Relative Policy Optimization, Shao et al. 2024, arXiv:2402.03300）在 LLM 后训练中被广泛使用。我们要回答：

1. 在什么一般的 MDP / 策略参数化 / 群组采样 / clipping / KL 设定下，GRPO 的迭代可以写成什么随机逼近（stochastic approximation）形式？
2. 它能收敛到什么？是目标函数的稳定点、邻域、还是全局最优？
3. 群组归一化（减均值、除标准差）、PPO clipping、长度归一化、old-policy 重用分别带来什么偏差？这些偏差能否被证明为高阶小量，还是本质的？
4. 在哪些额外结构下（例如 tabular softmax）可以证明全局收敛？哪些负面结论说明一般情形不可能有更强的结论？

## 1. 记号与算法

- 轨迹 $\tau$，策略 $\pi_\theta$，目标 $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)]$，其中 $f$ 是有界终端 payoff（可吸收 outcome reward、长度归一化 reward、process reward 等）。
- KL 正则项单独记为 $R(\theta)$；主定理先处理 $J$，再说明 $-\beta R$ 如何并入。
- 每轮外层：behavior/old policy $\pi_{\theta_{\mathrm{old}}}$，采 $G$ 条 i.i.d. 轨迹 $\tau_i$，奖励 $f_i=f(\tau_i)$。
- 群组统计量：
  - $\bar f=\frac1G\sum_{j=1}^G f_j$；
  - $s=\sqrt{\frac1G\sum_{j=1}^G(f_j-\bar f)^2+\delta^2}$（$\delta\ge0$ 为数值平滑；$\delta=0$ 时假设 $s>0$）；
  - $\hat A_i=(f_i-\bar f)/s$。
- 对参数 $\theta$（内层第 $k$ 步），token/序列 ratio
  $\rho_i(\theta)=\pi_\theta(\tau_i)/\pi_{\theta_{\mathrm{old}}}(\tau_i)$。
- PPO clipping 的**导数系数**（这是很多分析写错的地方，务必按此）：
  - 若 $\hat A_i>0$：$\rho_i\le 1+\epsilon$ 时系数为 $\rho_i$，否则为 $0$；
  - 若 $\hat A_i<0$：$\rho_i\ge 1-\epsilon$ 时系数为 $\rho_i$，否则为 $0$；
  - $\hat A_i=0$ 时系数无关。
  即 $c_i(\theta)=\rho_i\mathbf 1\{\hat A_i>0,\rho_i\le1+\epsilon\}+\rho_i\mathbf 1\{\hat A_i<0,\rho_i\ge1-\epsilon\}$。
- score $S_i(\theta)=\sum_{t=1}^{T_i}\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t})$。
- 单步 GRPO 估计量
  $$g=\frac1G\sum_{i=1}^G \hat A_i\,c_i(\theta)\,S_i(\theta)-\beta\nabla R(\theta).$$
- 更新 $\theta_{n,k+1}=\theta_{n,k}+\eta_n g_{n,k}$；外层刷新 $\theta_{\mathrm{old}}\leftarrow\theta_{n,K}$。主定理先取 $K=1$，再讨论 $K>1$。

## 2. 目标定理骨架（待严格化）

**核心恒等式（unstandardized group mean）.** 在 $\theta=\theta_{\mathrm{old}}$、clipping 未激活时，
$$\mathbb E\Big[\frac1G\sum_i (f_i-\bar f)S_i\Big]=\Big(1-\frac1G\Big)\nabla J(\theta).$$
因此“减群组均值”不是启发式，而是带合法 baseline 的、恰好缩放的策略梯度。

**标准化偏差.** 对 $\hat A_i=(f_i-\bar f)/s$，把 $s$ 写成 $s=s_{-i}+\Delta_i$（$s_{-i}$ 是去掉第 $i$ 个样本后的群组标准差），可得
$$\mathbb E\Big[\frac1G\sum_i \hat A_i S_i\Big]=\kappa(\theta)\nabla J(\theta)+b(\theta),$$
其中 $\kappa(\theta)=(1-1/G)\mathbb E[1/s_{-i}]\in[\kappa_{\min},\kappa_{\max}]$ 是正标量（自适应步长），
$\|b(\theta)\|\le C/G$（$G\ge3$，$s,s_{-i}\ge\sigma_{\min}>0$）。
也就是说：**除标准差 = 正标量预条件 + $O(1/G)$ 偏差**；不是精确梯度。

**随机逼近.** 外层迭代可写成
$$\theta_{n+1}=\theta_n+\eta_n\big(\kappa_n\nabla J(\theta_n)+b_n+\xi_n\big),$$
$\kappa_n\in[\kappa_{\min},\kappa_{\max}]$，$\|b_n\|\le B$，$\mathbb E[\xi_n\mid\mathcal F_n]=0$，二阶矩有界，$\sum\eta_n=\infty$，$\sum\eta_n^2<\infty$。
在 $J$ 光滑、下有界、迭代有界的标准条件下：
- $B=0$：$\nabla J(\theta_n)\to0$ a.s.，$\theta_n$ 收敛到稳定点集的某个连通分支；
- $B>0$：极限点满足 $\|\nabla J(\theta^*)\|\le B/\kappa_{\min}$；
- 有限时间：$\frac1N\sum_{n=1}^N\mathbb E\|\nabla J(\theta_n)\|^2=O(1/\sqrt N+B^2)$（取 $\eta_n\asymp1/\sqrt N$）。
- clipping 与 old-policy mismatch 的偏差是 $O(\eta_n)$（在 $\eta_n\to0$ 时最终消失）；标准化偏差是 $O(1/G)$（固定 $G$ 不消失）。

**全局收敛（tabular softmax）.** 对 tabular softmax 策略，任意稳定点都是全局最优（用 performance difference lemma 直接证明：$\nabla J=0$ 推出每个状态下所有动作的 advantage 为 0）。因此 unstandardized 变体（$B=0$）a.s. 收敛到全局最优；标准化变体收敛到 $O(1/G)$-稳定点，$G\to\infty$ 时全局。

## 3. 已有文献与定位（不要重复造轮子，也不要忽略）

已确认存在：
- **TIC-GRPO** (Pang et al., arXiv:2508.02833)：首个 GRPO-style 收敛率；Lipschitz score；stationary-point 有限时间界；含 $O(T^2\log|V|/|G|)$ 的 group-mean 偏差项。没有 a.s. 收敛、没有极限集、没有全局最优。
- **U-statistic** (Zhou et al., arXiv:2603.01162)：GRPO 梯度是 U-statistic；MSE 展开；oracle 性质；在 **PL 条件**下给出 suboptimality 收敛率。PL 是较强的全局 landscape 假设。
- **GMC-GRPO** (He et al., arXiv:2610.01896)：异步/陈旧 rollout 的收敛界；group rescaling bias 随 $G\to\infty$ 消失；trajectory clipping bias 可能持续。
- **Policy Gradient Foundations of GRPO** (Mishra et al., arXiv:2606.29238)：GRPO 梯度 = 带 group-mean baseline 的 policy gradient；output-only reward 的 token-level credit 退化。
- **Impossibility of unbiased + length-invariant** (Ding et al., arXiv:2607.23364)：GRPO 近似 length-invariant 但有偏；Dr. GRPO 无偏但 length bias；二者不可兼得。
- **Group-Relative REINFORCE is secretly off-policy** (arXiv:2509.24203)：把 group-relative REINFORCE 解释为 off-policy；可作为建模对照。
- **Why GRPO Needs Normalization** (arXiv:2601.23135)：把 std normalization 解释为 curvature-adaptive preconditioner；可作为“正标量/预条件”视角的旁证。
- **Hidden Objective Biases** (arXiv:2601.05002)：统一 surrogate、token-level 权重偏差、AdamW/momentum 越界等；主要是偏差分析，不是收敛证明。

必须检索但尚未核实的方向：
- PPO clipping 的收敛/偏差分析（PPO 不是单调下降；clip 使目标不可积）。
- 策略梯度全局收敛（tabular softmax / NPG / gradient dominance；Mei et al. 2020; Agarwal et al. 2021; Bhandari & Russo 2024）。
- 非凸 SGD / biased stochastic approximation 的标准定理（Robbins-Monro, Kushner-Yin, Bottou et al., Ghadimi-Lan）。
- Baseline 无偏性（Greensmith et al. 2004; RLOO/Ahmadian et al. 2024）。
- LLM RL 的 length bias / token-level credit（Dr. GRPO, DAPO）。

## 4. 工作约定

- 所有数学必须可核查；每个定理写清楚假设、量词、常数依赖。不要把“实验上成立”当证明。
- 允许并鼓励写反例；反例和正面定理同等重要。
- 文件：
  - 各路径写 `grpo/paths/path-X.md`（主笔记）与 `grpo/paths/path-X/`（脚本、草稿、文献摘录）。
  - 不要修改其他路径的文件；主 agent 负责汇总到 `grpo/proof/` 与 `grpo/report.md`。
- 引用格式：作者、标题、arXiv id、年份；关键定理给页码/定理号。
- 若发现某条思路走不通，明确写“失败点/反例/需要的额外假设”，不要硬凑。
- 若使用数值实验，脚本要可复现，固定 seed，输出表格/数值到 Markdown。
- 语言：中文为主，数学符号用 LaTeX；专有名词可保留英文。

## 5. 当前主 agent 的判断（供参考，不要盲从）

- 一般非线性策略参数化下，**全局最优不可能**；正确目标是稳定点/邻域。
- 真正需要证明的三件事：
  1. group-relative baseline 的精确恒等式与 std 的 $O(1/G)$ 偏差；
  2. 带偏差随机逼近的 a.s. 收敛 + 极限集 + 有限时间率；
  3. tabular softmax 下稳定点即全局最优，从而得到全局收敛。
- clipping 在 on-policy 刷新 + 步长趋于 0 时最终不激活；它不是极限性质的主要障碍，但会影响瞬态和有限时间界。若有人声称 clipping 不改变任何东西，需要给出“最终不激活”的严格条件。
- 长度归一化应被建模为终端 payoff $f(\tau)=R(\tau)/T(\tau)$，而不是简单的 reward；这样 policy gradient 仍然成立，但目标变成 length-weighted return。
- 固定 $G$ 的标准化偏差是本质的；应给出下界/反例，说明不能把它当作分析松弛。
