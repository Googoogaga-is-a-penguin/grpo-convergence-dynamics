# 历史数值验证材料（report.md 旧 §6）

> 本文件是 `report.md` 旧 §6 的存档。本 GOAL 的交付是纯解析理论（`report.md` §1–§5、§7–§10 与 `proof/`），**不进行数值验证或实证实验**；下面内容仅为历史记录，编号保持旧版原样，不属于交付依据。


### 6.1 精确枚举

`experiments/verify_cancellation.py` 与 `experiments/verify_defect_law.py` 精确枚举 $2^G$ 个动作序列（不依赖采样）：

- $\delta=0$：标准 per-prompt std drift 对所有 $G=2,\ldots,8$、$p=0.3,0.5,0.7$ 均为 $10^{-17}$ 量级（机器零）；raw drift 为 $-0.47$ 到 $-0.98$，$\nabla J$ 为 $-0.945$ 到 $-1.125$。
- **精确有限 $G$ 公式**：$E[g]=(\mu_0-\mu_1)E[s_X]$ 对 $G=2,3,5$、$p=0.3,0.5,0.7$、$\mu_0=0.4,0.5,0.6$ 的误差 $\le1.4\times10^{-16}$。
- **独立 pilot**：用 $M=2,4,6$ 的独立 pilot 估计 std，平衡混合下 drift 仍为零（$\le2.8\times10^{-16}$）。
- **加法平滑**（`std+eps`）：drift 对数斜率 $0.991$–$1.000$（$\delta=10^{-2}$ 到 $10^{-4}$），即 $\Theta(\delta)$。
- **二次平滑**：drift 对数斜率 $1.984$–$2.000$，即 $\Theta(\delta^2)$。
- **不平衡混合**：$G=6$、$p=0.5$ 时，$\mu_0=0.4$ 给出 drift $-0.0894$，$\mu_0=0.6$ 给出 $+0.0894$，与 $(\mu_0-\mu_1)E[s_X]$ 一致。
- **$\kappa_q$ 去偏**：用独立 pilot（$M=2,4$）估计 $\kappa_q$ 并除以它，条件在非退化 pilot 上 drift 精确为 $\nabla J$（误差 $\le1.1\times10^{-16}$），验证了 review 建议的去偏在原理上可行；代价是逐 prompt pilot。
- **一般动作集**：3-action 镜像对 + softmax 策略（$c=7$，$G=5$）上，平衡与不平衡混合的缺陷律误差均 $\le8.4\times10^{-17}$，per-prompt std drift 为 $\le5.6\times10^{-18}$，确认结论不依赖两 action/二值 reward。
- **临界指数**：$\mu_0=0.6$、$\mu_1=0.4$、$c=10$ 时 $\alpha^\star=0.823909$；在该点 $D=1.1\times10^{-16}$（机器零），验证了不平衡混合的临界指数公式。**符号方向**：$\mu_0=0.99$、$\mu_1=0.01$、$c=10$ 时 $\alpha^\star=-0.9956$；$\alpha=-1.2<\alpha^\star$ 给出 $\kappa<0$，而 $\alpha=0.5,1.0>\alpha^\star$ 给出 $\kappa>0$，确认“不能只比较 $\alpha$ 与 $\alpha^\star$”的修正。

### 6.2 随机模拟

网格 $G=8$、$\delta=10^{-3}$（二次平滑）、步长 $0.05$、2000 步、初始 $p=0.95$：

| 算法 | $p_{\rm final}$ | $J(p_{\rm final})$ | gap |
|---|---:|---:|---:|
| 标准 per-prompt std | 0.9382 | 0.7783 | 4.2217 |
| global-std / unstandardized | 0.0029 | 4.9868 | 0.0132 |

有限步 gap（5 seeds，$\eta_n=0.5/\sqrt n$，$G=8$，$\delta=10^{-3}$）：

| $N$ | 标准 per-prompt std gap | global-std gap |
|---:|---:|---:|
| 100 | 4.2613 | 0.5607 |
| 400 | 4.2570 | 0.0894 |
| 1600 | 4.2503 | 0.0359 |

标准方法的 gap 在 2000 步内几乎不变（与 $\delta=10^{-3}$ 时 $\Theta(\delta^2)$ 的小 drift 一致；单条路径仍有零均值波动，但无系统性进展）；global-std 的 gap 以接近 $N^{-1/2}$ 的速率下降（与定理 5.2 的 $O(1/\sqrt N)$ 一致，常数受边界/梯度支配影响）。

### 6.3 Euler $p$-动力学验证有限步预算下界

用精确 drift 模拟 Euler $p$-动力学 $p_{n+1}=p_n+\eta_n p_n(1-p_n)\mathbb E[g]$（即一阶 logit 步），从 $p=0.5$ 降到 $p=0.4$ 所需的总步长预算 $H$（加法平滑）。这里的 $w_0=1/(\sigma_0(p)+\delta)$、$w_1=1/(\sigma_1(p)+\delta)$ **随 $p$ 重算**（是 $\theta$-依赖的确定性权重），不是冻结在 $p_0$；“population/确定性”指它们不依赖当前群组的随机样本，不是不随 $\theta$ 变化。

| $\delta$ | $H$ | 预测比例 | 双边界 $[0.879/\delta,3.442/\delta]$（$G=8$） |
|---:|---:|---:|---:|
| $10^{-2}$ | 105.3 | — | $[87.9,344.2]$ ✓ |
| $10^{-3}$ | 1032 | $9.8\times$ | $[879,3442]$ ✓ |
| $10^{-4}$ | $1.03\times10^4$ | $10.0\times$ | $[8790,3.442\times10^4]$ ✓ |

$H$ 与 $1/\delta$ 近似成正比（每个十倍 $\delta$ 约 $10\times$ 预算，log-log 斜率 $\approx-1.0$），与推论 4.2 的 $\Omega(1/\delta)$ 一致；实际常数略大于下界常数，符合预期。对 $\Delta=0.45$（$p:0.5\to0.4$），$\delta=10^{-2}$ 时轨迹 $[0.4,0.5]$ 上的 $\max|D|=0.0089835$（在 $p=0.4$ 取到；$p=0.5$ 的 $0.008806$ 是最小值），定理 4.1 给出 $H\ge16\cdot0.45/(9\cdot0.875\cdot0.0089835)=101.8$（$G=8$）；实际 105.3，约为下界的 $1.03\times$。推论 4.2 的 uniform 版本（$|D|\le1.04\delta$）给出更弱的 $H\ge0.879/\delta=87.9$（$G=8$），也成立。随机版本（定理 4.4）的直接检验（`verify_defect_law.py` §11，**精确 logit 更新** $\theta\mathrel{+}=\eta g$，与 H 表的 Euler $p$-动力学不同）：$c=10$、$G=8$、$p=0.5$、$\delta=0.1$、$\eta=10^{-3}$、$N=500$、100 seeds，**独立权重（population）情形**，实测 $\mathbb E[\mathrm{gap}]=2.2319\pm0.0001$，定理 4.4 的 $27/32$ 下界约 $2.2190$（用 $|D(p_0)|$ 近似 $\sum|D(p_n)|\eta_n$），**成立**（下界略保守）。样本 std 的 $C_D\approx0.54$，不在这个 $27/32$ 显式常数覆盖内；`verify_defect_law.py` §12 直接模拟样本 std 的二次平滑（**精确 logit 更新**，$G=8$、$c=10$、$\delta=0.1$、$\eta=10^{-3}$、$N=1000$、100 seeds），实测 $\mathbb E[\mathrm{gap}]=2.2443\pm0.0002$，$C_D=0.54$ 对应的 $0.88875$ 下界约为 $2.2415$（同样用 $|D(p_0)|$ 近似），**成立**。若取 $\eta=10^{-3}$，对应步数约为 $1.05\times10^5$、$1.03\times10^6$、$1.03\times10^7$。这是一条可证伪的标度预测：加法平滑的 steps-to-halve-gap 应对 $\delta$ 呈斜率 $-1$ 的 log-log 直线；二次平滑应为斜率 $-2$。**大步长检查**：sample std 的 $G=3,\delta=0.4,\eta=16$ 时 $\eta_0=1.11$（条件失效），实测 $H=16>12.015$（连续上界），但离散上界 $18.02$ 仍成立、下界 $0.889/\delta=2.222$ 成立（`verify_defect_law.py` §13）；population 的 $G=3,\delta=0.4,\eta=20$ 时 $\eta_0=1.442$，$H=20>11.295$（连续）且 $>16.93$（修正离散），下界 $2.884$ 成立（§6）。这验证了上界只在 $\eta\le\eta_0$ 时声称。**条件化 $K=3$ 正例**：$\pi$ 均匀、$r_0=(0,1,2)$ 给出 $C=2/9>0$，精确 $J$-progress 在 $\delta=10^{-2},10^{-3},10^{-4}$ 为正（§16），$c=10$ 时在 $\pi$ 均匀处的瞬时常数为 $2/\delta$（局部预算；全局轨迹预算不声称）。

### 6.4 MLP 学习实验：shared vs context-dependent policy（`verify_mlp_scope.py`）

两 context、镜像 reward $r_0=(0,1,2)$、$r_1=20-10r_0$；$G=8$、$\eta=0.02$、1200 步、**10 seeds**；策略为 $2\to16\to3$ 的 tanh MLP；per-prompt 权重用 population std，global-std 用常数尺度。结果（`experiments/mlp_scope_results.md`；表值为 mean $\pm$ std，最后一列为最后 100 步的均值）：

| policy | weights | $J(400)$ | $J(800)$ | $J(1200)$ | last-100 mean |
|---|---|---:|---:|---:|---:|
| shared | per-prompt std | $5.376\pm0.337$ | $5.418\pm0.489$ | $5.447\pm0.803$ | $5.405\pm0.742$ |
| shared | global-std | $9.987\pm0.002$ | $9.993\pm0.002$ | $9.996\pm0.002$ | $9.995\pm0.002$ |
| context-dependent | per-prompt std | $10.976\pm0.011$ | $10.994\pm0.003$ | $10.997\pm0.002$ | $10.997\pm0.002$ |
| context-dependent | global-std | $10.925\pm0.148$ | $10.939\pm0.149$ | $10.943\pm0.150$ | $10.942\pm0.150$ |

- **shared policy + per-prompt std**：$J$ 在初始值 $5.5$ 附近波动（last-100 mean $5.405\pm0.742$），没有系统性学习；这正是镜像抵消。
- **shared policy + global-std**：$J$ 升到 $9.995\pm0.002$，正常学习。
- **context-dependent policy + per-prompt std**：$J$ 升到 $10.997\pm0.002$——共享策略假设失效，镜像抵消被打破；global-std 同样升到 $10.942\pm0.150$。

**scope 结论**：shared policy 是镜像抵消的**充分条件**；context-dependence **可以**打破抵消（不是“必要条件”）。实验证明 shared-policy 假设不是普遍成立的，但并未证明所有 context-dependent 策略都会抵消失败——只要两个 context 的 $\nabla J_q/\sigma_q$ 恰好相反，即使策略不同也可能抵消。该实验是真实的小型 MLP 学习实验（非闭式公式求值），补充了定理的适用边界。

### 6.5 Qwen3-0.6B feature-head mirror experiment（`verify_qwen_mirror.py`）

用缓存中的 **Qwen3-0.6B-Base** 做真实模型实验：共享 prompt，取 answer 位置的 hidden state，只训练输出头中 `" A"`/`" B"` 两行（其余冻结），REINFORCE 更新。镜像 reward $r_0=(1,0)$、$r_1=(0,2)$，平衡混合，$G=8$、$\eta=0.001$、400 步、**100 seeds**、$\delta=0$。结果（`experiments/qwen_mirror_results.md`；$z=\logit_A-\logit_B$，初始 $z_0=1.1821$；95% CI 为 $\pm1.96\,\mathrm{SE}$）：

| coupling | mode | seeds | mean $z$(final) | std $z$(final) | 95% CI | mean $z$ last-100 | mean $p_A$(final) |
|---|---|---:|---:|---:|---|---:|---:|
| coupled | per-prompt std | 100 | 1.1821 | 0.0000 | [1.18, 1.18] | 1.1821 | 0.7653 |
| coupled | global-std | 100 | $-9.1500$ | 1.0921 | [$-9.36$, $-8.94$] | $-9.0256$ | 0.0002 |
| independent | per-prompt std | 100 | 2.8057 | 11.0353 | [0.64, 4.97] | 2.9788 | 0.6301 |
| independent | global-std | 100 | $-10.0206$ | 3.2995 | [$-10.67$, $-9.37$] | $-9.8187$ | 0.0201 |

- **coupled + per-prompt std**：同一个动作组同时用于两个 context（定理 8.8 的耦合构造），$z$ 精确保持 $1.1821$；这是路径wise 抵消的恒等式，不是独立算法的经验验证。
- **independent + per-prompt std**：每个 context 独立采样；$z$ 的均值 $2.81$，95% CI $[0.64,4.97]$ **包含**初始值 $1.182$，与“期望 drift 为零”一致；但 std 达 $11.04$，CI 很宽，这是一个**低功效**的 sanity check，不能排除小的非零 drift。$p_A$ 因 sigmoid 饱和而均值 $0.63$，不应把 $p_A$ 的饱和误读为漂移。
- **global-std**：两种 coupling 下 $z$ 都降到约 $-9$ 至 $-10$，$p_A\to0$，学到平均 reward 更高的 B。

这把镜像抵消从 bandit/MLP 推广到**真实 Qwen3-0.6B 的 hidden representation**，并明确区分了耦合恒等式（coupled）与独立算法的零均值 drift（independent）。实验是 head-only（只训练两个输出行）、两 token 动作集、固定 hidden state，规模仍小；它验证的是定理的耦合/独立两种陈述，不是完整 LLM policy optimization。

### 6.6 Qwen3-0.6B 两 token 镜像实验（`verify_qwen_multitoken.py`）

在 §6.5 的基础上扩展到 **两 token 序列**：共享 prompt，模型从 `" A"`/`" B"` 中生成两个 token；reward 只依赖第二个 token，仍为镜像对 $r_0=(1,0)$、$r_1=(0,2)$；只训练两行输出头，transformer 冻结。$G=8$、$\eta=0.001$、400 步、100 seeds、$\delta=0$。

**修正后的量**：$p_{2A}=p_0[0]p_1[0][0]+p_0[1]p_1[1][0]$（$p_0$-加权的真实边缘，不是 $0.5$ 平均）；$z=p_0[0]z_0+p_0[1]z_1$，其中 $z_a=h_1[a]\cdot(w_A-w_B)$；每条序列的梯度为 $h_0s_0+h_1[t_1]s_1$（不是把三个 hidden state 平均后乘合并 score）。结果（`experiments/qwen_multitoken_results.md`）：

| coupling | mode | seeds | mean $p_{2A}$(final) | std | mean $z$(final) | std $z$ | 95% CI ($z$) |
|---|---|---:|---:|---:|---:|---:|---|
| coupled | per-prompt std | 100 | 0.3113 | 0.0000 | $-0.8120$ | 0.0000 | [$-0.81$, $-0.81$] |
| coupled | global-std | 100 | 0.0002 | 0.0002 | $-8.7687$ | 0.8653 | [$-8.94$, $-8.60$] |
| independent | per-prompt std | 100 | 0.4424 | 0.4947 | $-1.1310$ | 10.5249 | [$-3.19$, 0.93] |
| independent | global-std | 100 | 0.0001 | 0.0002 | $-9.7668$ | 1.3040 | [$-10.02$, $-9.51$] |

- **coupled + per-prompt**：$p_{2A}=0.3113$、$z=-0.8120$ 在 100 seeds 全部精确不变——两 token 序列上的路径wise 抵消。
- **global-std**：两种 coupling 下 $p_{2A}\to0.0002$、$z\to-9$ 至 $-10$，学到更优的第二个 token B。
- **independent + per-prompt**：$z$ 均值 $-1.131$，95% CI $[-3.19,0.93]$ **包含**初始值 $-0.812$，与“期望 drift 为零”一致；std $10.52$，CI 较宽，属低功效 sanity check。$p_{2A}$ 均值 $0.442$、std $0.495$ 是 sigmoid 饱和效应，不应作为漂移统计量。

这把 §6.5 的单 token 实验扩展到两 token 序列，并修正了边缘概率与逐位置梯度；仍是 head-only、两 token 词表、固定 hidden state，不是完整 RLVR。

### 6.7 Qwen3-0.6B full-backprop RLVR 镜像实验（`verify_qwen_fullrlvr.py`）

§6.5/§6.6 只训练输出头；本节做 **full-backprop**：对 Qwen3-0.6B 的**全部 transformer 参数**做策略梯度反传（SGD，lr $10^{-5}$），共享 prompt，动作 `" A"`/`" B"`，镜像 reward $r_0=(1,0)$、$r_1=(0,2)$，$G=8$、20 步、2 seeds、$\delta=0$。$p_A(t)$ 在**第 $t$ 步更新前**记录，故 $p_A(19)$ 是 19 次更新后的值。结果（`experiments/qwen_fullrlvr_results.md`）：

| coupling | mode | seed | $p_A(0)$ | $p_A(5)$ | $p_A(10)$ | $p_A(19)$ |
|---|---|---:|---:|---:|---:|---:|
| coupled | per-prompt std | 0/1 | 0.7668 | 0.7668 | 0.7668 | 0.7668 |
| coupled | global-std | 0 | 0.7668 | 0.6903 | 0.6125 | 0.4344 |
| coupled | global-std | 1 | 0.7668 | 0.6838 | 0.5814 | 0.4076 |
| independent | per-prompt std | 0 | 0.7668 | 0.7666 | 0.7758 | 0.8174 |
| independent | per-prompt std | 1 | 0.7668 | 0.8336 | 0.7959 | 0.7451 |
| independent | global-std | 0 | 0.7668 | 0.7030 | 0.6029 | 0.4250 |
| independent | global-std | 1 | 0.7668 | 0.7408 | 0.6601 | 0.5486 |

- **coupled + per-prompt**：全 transformer 反传下 $p_A$ 精确保持 $0.7668$（2 seeds、20 步全部不变）——路径wise 抵消使梯度精确为零。
- **global-std**：coupled/independent 下 $p_A$ 都降到 $0.41$–$0.55$，学到更优动作 B。
- **independent + per-prompt**：$p_A$ 在 $0.75$–$0.82$ 之间波动，围绕初始 $0.7668$，与零均值 drift 一致；20 步/2 seeds 仍是小样本，但这是**完整 transformer 反传**下的直接证据。

这是本文最接近真实 RLVR 的实验：更新全部 0.6B 参数，而不是只训练输出头；规模仍小（20 步、2 seeds、两动作），但已包含完整的 transformer 反传与策略梯度。

