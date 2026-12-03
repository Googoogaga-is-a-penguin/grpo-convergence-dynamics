# 99. 归档：已移出主线的结果

> **性质**：本文件**不是删除**，而是把 `reviews/review-r1.md` §6 判定为"弱结果/自我循环/常数打磨"的条目从 `report.md` 正文移出，按原样保留在这里，并在每条前注明**移出理由**与**原始陈述所在位置**（`proof/08` 的对应定理编号没有改动）。所有证明仍然有效；移出的原因是它们不支撑主线，而不是它们错了。
>
> **主线是什么**：`report.md` §1（符号律 + 二分，`proof/11`）与 §2（统计可分辨性下界，`proof/12`）。移出判据：一条结果若能由符号律一行推出、或只是常数的收紧、或"最优性"在优化语义下方向相反，就移出。
>
> **编号对照**：旧稿（`/tmp/opencode/report-r0-backup.md`，2026-11-01 版）的 §3.3 与 §4.1x–4.1as 与本文件的小节一一对应；下文保留旧编号以便追溯。

---

## A. 非保守性（旧定理 3.9，`proof/09`）

> **第二轮定位**：本节的 curl $\ne0$ 计算是 `proof/16` 注 4.6 的**平直（Euclidean、$|A|=3$）特例**。注 4.6 给出坐标无关的形式 $\mathrm d\beta=\sum_q\mu_q\,\mathrm d(\sigma_q^{-1})\wedge\mathrm dJ_q\ne0$（积分因子不存在），因此"非保守性"不再是一条孤立计算，而是"对角预条件与拉回度量不可交换"的必然。**结论不变**：符号律只依赖 $Q$ 的符号，不依赖 $F$ 是否可积。

**移出理由**（`review-r1` §6 第 1 条）：一行一般事实（正标量重标度破坏梯度性）加一个 3-action 有理数计算；作者自己承认"没有动力学后果"（$G=\kappa\nabla J$，$\kappa>0$，$J$ 仍是 Lyapunov 函数），GradAlign (2602.21492) 已有同类反例。它曾是 `README.md`「一句话结论」的第一条——那是全库最严重的优先级错误。现在 README 的第一条是符号律。

**保留价值**：作为"$\mathbb E[g]$ 不是任何目标的欧氏梯度"的精确有理数证书它仍然正确；若日后要论证"归一化后的 drift 场不可积"，这是现成的例子。证明见 `proof/09-nonconservative.md` 定理 9.2。


### 3.3 非保守性：per-prompt std 不是任何目标的**欧氏**梯度流

第 3.1–3.2 节说明 per-prompt std 可以精确抵消；本节给出一个**不同但无动力学后果**的具体计算：即使只有一个 prompt、算法在移动，per-prompt std 的 drift 场也**不是某个 $\Phi$ 的欧氏梯度场**，因此不能写成另一个目标的欧氏梯度流；但 $G=\kappa\nabla J$（$\kappa>0$），算法仍是 $J$ 的时间重参数化梯度流。

**定理 3.9**（非保守性；`proof/09-nonconservative.md` 定理 9.2） 单 prompt、3 action、softmax 策略 $\pi=(\pi_1,\pi_2,\pi_3)$、reward $r=(1,0,1/2)$，population per-prompt std drift
$$
G(\theta)=\left(1-\frac1G\right)\frac{\nabla J(\theta)}{\sigma(\theta)}.
$$
在 $\pi=(1/2,1/4,1/4)$（即 $\theta^\star=(\log2,0,0)$）处，标量 curl 为
$$
\mathrm{curl}\,G(\theta^\star)
=\frac{C}{256\,(11/64)^{3/2}}>0,
\qquad C=1-\frac1G.
$$
因此 $G$ 在 $\theta^\star$ 的某个邻域内不是任何 $\Phi$ 的**欧氏**梯度；per-prompt std GRPO 不是任何目标的**欧氏**梯度流。

**证明（要点）**：令 $d_a=r_a-J$，$\pi_a=\pi_\theta(a)$，$\varepsilon_{12}=\pi_3,\varepsilon_{13}=-\pi_2,\varepsilon_{23}=\pi_1,\varepsilon_{ba}=-\varepsilon_{ab}$。直接计算给出
$$
\mathrm{curl}\,G=-\frac{C}{2\sigma^3}\sum_{a,b}\pi_ad_a^2\,\pi_bd_b\,\varepsilon_{ab}.
$$
在 $\pi=(1/2,1/4,1/4)$、$r=(1,0,1/2)$ 处，$J=5/8$，$d=(3/8,-5/8,-1/8)$，$\sigma^2=11/64$，求和为 $-1/128\ne0$，故 curl $>0$。若 $G=\nabla\Phi$ 且 $\Phi$ 二阶连续可微，则 curl $\equiv0$，矛盾。完整推导见 `proof/09`。$\square$

**为什么这是新的**：2607.00152 的精确有限 $G$ 恒等式给出单步梯度的**值**；本节讨论的是这个向量场在参数空间中的**可积性**。两者是不同层面的陈述：一个场可以有正确的单步梯度值，但不是任何目标的梯度。在一般自适应优化中，状态依赖预条件子通常不是梯度（Adam 等），这不是新的一般现象；**2601.10201** 已指出二值 reward 下标准化 GRPO 的 drift 是 $2\arcsin\sqrt p$ 的 score，**Nota & Thomas (1906.07073)** 已确立“某个 PG 变体不是任何函数的梯度”这一体裁；**GradAlign (2602.21492) Appendix C.3 已给出 3 action、非二值 $R=(0,1,3)$、uniform $\pi$ 的同类反例（expected normalized gradient 不是 $\nabla J$ 的标量倍），Theorem 4.2 还证明二值 reward 下是正标量倍**。本文的新意只是给出 GRPO per-prompt std 的**精确 curl 公式与有理数反例**（一个具体的三 action 计算），**不声称发现新现象，也没有动力学后果**。这个结果也不依赖镜像对/多 prompt/尺度等变权重，是单 prompt 的窄义计算。

**没有动力学后果（关键限定）**：per-prompt std 的 $G=\kappa(\theta)\nabla J$ 且 $\kappa>0$，所以 ODE 轨迹与 $\nabla J$ 的欧氏梯度流只差**时间重参数化**；$V=J^*-J$ 是严格 Lyapunov 函数（$\dot V=-\kappa\|\nabla J\|^2<0$），$J$ 单调递增，极限集/收敛定理仍可套用。$\kappa(\theta)$ 只改变速度，不改变轨迹/极限集。因此非保守性**不构成** per-prompt 与 global-std 的动力学分离；两者的区别只是 $\kappa$ 的常数 vs $\theta$-依赖（影响有限步速度/偏差），不是优化目标或收敛性的区别。curl 只否定“$G$ 是另一个 $\Phi$ 的欧氏梯度”，不否定“$J$ 被优化”。

**正向对照（定理 9.3）**：单 prompt、$\sigma>0$ 时，per-prompt std 的 population ODE 是未标准化梯度流的时间重参数化，时钟速率 $(1-1/G)/\sigma(\theta(t))$；轨迹/极限集相同，只改变速度。**镜像对的 $\kappa=0$ 是唯一退化**（时钟停摆）；除此之外，单 prompt 的 per-prompt std 不是不同的目标。多 prompt 的失败发生在聚合层（drift 一般不是标量乘 $\nabla J$），不在单 prompt 层。这把第 3.3 节的负结果与单 prompt 的正结果统一成一个二分。

**重要限定（度量梯度流）**：非零欧氏 curl 只否定“$G$ 是某个 $\Phi$ 的**欧氏**梯度”；$G$ 仍可能是某个非欧氏度量（如 Fisher 信息度量）下的梯度流，也可能存在 Lyapunov 函数。因此本文只否定**欧氏梯度/普通梯度流**解释，不声称“标准梯度流理论不适用”。

**二值 reward 的限制**：本节定理的例子 $r=(1,0,1/2)$ 是**非二值**的；二值 RLVR 下本节的非保守性机制是否出现不在本文定理范围（即便出现，由 5.1 的 Lyapunov 论证它也没有动力学后果）。因此本文只声称：一般（非二值）reward 下 per-prompt std 的欧氏梯度解释不成立。多 prompt 的非保守性不在本文定理范围。

**边界**：population 版本严格证明；有限 $G$ 样本 std 的解析 curl 不在本文定理范围。2 action 时参数空间一维，任何场都保守，非保守性不可见。

---

## B. $|A|=2$ 的精确权重不平衡律与真/伪稳定点（旧 4.1r / 4.1r'）

**移出理由**（`review-r1` §6 第 7 条）：$|A|=2$ 的精确律现在由**推论 11.6**（`proof/11`）一行给出（$M_{12}=\pm m$ 代入定理 11.3(ii)），独立价值只剩"$W_+=W_-$ 的具体几何"；8.5w(i) 与零 drift 判据（推论 11.7）同义，8.5w(ii) 是单 prompt 结论在 $|A|=2$ 的重推。

**定理 4.1r**（$|A|=2$ 的精确权重不平衡律；任意 $K$；`proof/08` 定理 8.5u） 两个动作、共享策略 $\pi$、任意混合权重 $\mu_q>0$（平衡与否不限）、未平滑的 population/oracle std $w_q=1/\sigma_q$（$\sigma_q=\mathrm{sd}_\pi(r_q)$）时，
$$
\mathbb E[g]=\left(1-\frac1G\right)\sqrt{\pi_0\pi_1}\,(W_+-W_-)\,(1,-1),\qquad
W_\pm=\sum_{q:\,\pm(r_q(a_0)-r_q(a_1))>0}\mu_q .
$$
因此零 drift 的精确条件是符号权重平衡 $W_+=W_-$（权重单纯形里的一个超平面，与 $K$、reward 大小、策略无关）；在该超平面上 $\mathbb E[g]\equiv0$（期望不前进）；若 $\alpha=|W_+-W_-|>0$，则 logit 预算为 $H=\frac{1}{2(1-1/G)\alpha}\int d\theta/\sqrt{\pi_0(\theta)\pi_1(\theta)}$（方差 std）；对 $\pi$-范数归一化 $w_q=1/\|u_q\|_\pi$ 则精确为 $H=\Delta\theta/(2(1-1/G)\alpha)$，无不等式损失。零 drift 集在两种归一化下相同。独立 pilot std 不满足该精确律（$\mathbb E[1/\hat\sigma_q]=c_q/\sigma_q$，$c_q$ 随 $q$ 变，零条件变为 $\sum_+\mu_qc_q=\sum_-\mu_qc_q$），但平衡镜像对的定性抵消（8.5k）仍成立。**平衡混合不是正确的不变量**：对 $K\ge3$ 它既不充分也不必要（$\mu=(1/2,1/4,1/4)$ 配符号 $(+,-,-)$ 是不平衡混合但零 drift；$\mu=(1/3,1/3,1/3)$ 配 $(+,+,-)$ 是平衡混合但非零 drift）。对 $|A|\ge3$，drift 的 margin 下界 $\|\mathbb E[g]\|\ge(1-1/G)\operatorname{dist}(0,\operatorname{conv}\{F_q\})$ 见 `proof/08` 注 8.5u'。

**推论 4.1r'**（零 drift 分布与真/伪稳定点；`proof/08` 定理 8.5w） 对 $|A|=2$、无并列 reward、含两种 ordering 的 pool，任意 per-prompt 正权重 $w_q>0$（population/oracle/pilot std、sample std 及其任意平滑、global std、hybrid）都有：存在 $\mu_q>0$、$\sum\mu_q=1$ 使 $\mathbb E[g]=0$ **精确成立**。$K=2$ 时显式 $\mu=(\psi_1,\psi_0)/(\psi_0+\psi_1)$（$\psi_q$ 为单 prompt 的 drift 幅度），该点
$$
\nabla J=\sqrt{\pi_0\pi_1}\,\frac{\sigma_0\sigma_1(w_1-w_0)}{\sigma_0w_0+\sigma_1w_1}(1,-1).
$$
因此：**global std**（$w_q\equiv w$）的 drift 恒为 $(1-1/G)w\nabla J$，零 drift 恰是 $\nabla J=0$（**真**稳定点）；**per-prompt std**（$w_q=1/\sigma_q$，$\sigma_0\ne\sigma_1$）的零 drift 是**伪**稳定点（$\nabla J\ne0$）。平滑只让零 drift 的 $\mu$ 随 $\delta$ 移动，不消除零 drift；hybrid/重加权只消除平衡镜像对这个特例，不消除伪稳定点。所以 per-prompt 归一化的危险不是“存在零 drift”，而是零 drift 落在 $\nabla J\ne0$ 处；只有与 prompt 无关的有效权重才把两者绑定。

---

## C. 常数打磨与离散步长换算（旧 4.1p / 4.1c' / 4.1d'）

**移出理由**（`review-r1` §6 第 8 条）：常数从 $3.204$ 收到 $1.956$ 属 constant chasing。主线只保留**阶** $\Theta(1/\delta)$、**精确渐近常数** $C_G,C'_G$（`report.md` 定理 3.4）与"上界是 ODE 版本、需步长条件"这一句。

**定理 4.1p**（实际轨迹上的收紧常数；`proof/08` 定理 8.5r） 在定理 4.1d/推论 4.1c 的设定中，drift 为负，轨迹从 $p=0.5$ 单调降到 $0.4$，故 $p\in[0.4,0.5]$，$p(1-p)\ge0.24$（原证明用的是保守的 $3/16=0.1875$）。于是：

- **sample std 加法平滑**：$H\le\frac{1.956}{(1-1/G)\delta}$，比定理 4.1d 的 $3.204/((1-1/G)\delta)$ 紧 $1.638\times$；
- **population 加法平滑**：$H\le\frac{1.917}{(1-1/G)\delta}$，比推论 4.1c 的 $3.012/((1-1/G)\delta)$ 紧 $1.571\times$。

下界 $0.889/\delta$（sample std）与 $0.769/((1-1/G)\delta)$（population）不变。在固定 $G$ 下比较窗口：$G=8$ 时 sample std 从 $[0.889,3.662]$ 收窄到 $[0.889,2.236]$，population 从 $[0.879,3.442]$ 收窄到 $[0.879,2.191]$（sample std 的下界不含 $(1-1/G)$，上界含之，不能把 $3.204$ 直接换成 $1.956$ 当窗口）。上面的上界是 ODE/连续时间版本；对离散 Euler，沿用 8.5c''/8.10c 的步长条件并把过冲 $0.225$ 加上，得到 sample std 的离散上界 $2.933/((1-1/G)\delta)$（原 $4.806$）与 population 的 $2.875/((1-1/G)\delta)$（原 $4.517$）。

**注 4.1c'（population 离散步长条件）** 推论 4.1c 的**下界**对任意步长成立（迭代在 $[1/4,3/4]$ 内）；**上界** $3.012/((1-1/G)\delta)$ 是连续时间/ODE 版本。离散 Euler 加法平滑下，$|\Delta p_n|\le0.13(1-1/G)\eta_n\delta$，故若 $\eta_n\le0.3846/((1-1/G)\delta)$，则 $H\le4.517/((1-1/G)\delta)$。无此步长条件时大步长可越过目标，上界失效（例：$G=3,\delta=0.4$ 时 $\eta_0=1.442$；$\eta=20$ 时 $H=20>11.295$（连续）且 $>16.93$（修正离散），但 $H\ge0.769/((1-1/G)\delta)=2.884$ 仍成立）。二次平滑同理，步长条件按 $\delta^2$ 缩放。

**注 4.1d'（sample std 的离散步长条件）** 定理 4.1d 的**下界** $H\ge0.889/\delta$ 对任意步长成立（迭代在 $[1/4,3/4]$ 内）；**上界** $3.204/((1-1/G)\delta)$ 是连续时间/ODE 版本。离散 Euler 下若 $\eta_n\le0.444/\delta$，则 $H\le4.806/((1-1/G)\delta)$。条件失效时连续/离散上界不再由定理保证，但下界 $0.889/\delta$ 仍成立；该条件是充分的，不是必要的。

---

## D. 齐次性、$M$-scaling、hybrid、LOO（旧 4.1l / 4.1m / 4.1n / 4.1o）

**移出理由**（`review-r1` §6 第 2、4 条与 §1）：4.1l 是齐次性的一句话（同义反复）；4.1m 是"把 drift 除以 $M$、预算乘 $M$"的恒等式重述；4.1n 的分解恒等式由构造直接成立（"任意 $\lambda<1$ 消除精确抵消"是 $D=\lambda(\mu_0-\mu_1)$ 的一句代数）；4.1o 是标准留一法。

**定理 4.1l**（尺度偏差的齐次性下界；`proof/08` 定理 8.5n） 单 prompt、两 action、尺度等变 per-prompt 权重 $w$。期望 drift 为 $(1-1/G)w(\sigma)\nabla J$，相对 drift 比 $\kappa(\sigma)=(1-1/G)w(\sigma)$ 满足
$$
\kappa(\alpha\sigma)=\frac{\kappa(\sigma)}{\alpha}.
$$
因此对任意 $w\not\equiv0$，
$$
\sup_{\sigma>0}|\kappa(\sigma)-1|=\infty:
$$
不存在在全 reward scale 上一致无偏的尺度等变 per-prompt 归一化；最坏情形相对偏差无界。population std 的 drift 是 $(1-1/G)\nabla J/\sigma$，不是 $\nabla J$。

**定理 4.1m**（多 prompt 预算的 $M$-scaling；构造族内；`proof/08` 定理 8.5o） 在 8.5c 的两 action 镜像对、$c=10$、加法平滑下，取 $M$ 个 prompt、均匀混合 $1/M$：前两个为镜像对，其余 $M-2$ 个 reward 为常数。则
$$
|\Delta\mathrm{gap}|\le\frac{2}{M}\cdot0.50625\,\eta\delta,
\qquad
H\ge\frac{M\Delta}{1.0125\,\delta}.
$$
对 $\Delta=0.45$，$H\ge0.444M/\delta$；8.5c 的上界给出 $H\le1.831M/\delta$（$G=8$）。因此 worst-case budget 为 $\Theta(M/\delta)$，随 prompt 数线性增长，这是两 action、该构造族内的 $M$-scaling；上下界同阶（差约 $4.1\times$），不是问题类 minimax。

**定理 4.1n**（hybrid normalization：任意 $\lambda<1$ 消除镜像抵消；`proof/08` 定理 8.5p） 取
$$
w_q=\frac{\lambda}{\hat\sigma_q}+\frac{1-\lambda}{s_{\rm glob}},\qquad \lambda\in[0,1].
$$
则
$$
\mathbb E[g]=(1-1/G)\left[\lambda\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right]+(1-\lambda)\frac{\nabla J}{s_{\rm glob}}\right].
$$
平衡镜像对使第一项为零，故
$$
\mathbb E[g]=(1-\lambda)(1-1/G)\frac{\nabla J}{s_{\rm glob}}:
$$
**任意 $\lambda<1$ 都消除精确抵消**，gap 下降速率正比于 $(1-\lambda)$。有限样本 drift $=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$，其中
$$
\kappa_\lambda=\frac{(1-\lambda)(1-1/G)}{s_{\rm glob}},\qquad
\mathcal{B}_\lambda=\lambda(1-1/G)\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right].
$$
对非镜像对，偏差地板 $\|\mathcal{B}_\lambda\|=\lambda(1-1/G)\|\mathbb E_q[\nabla J_q/\hat\sigma_q]\|$ 随 $\lambda$ 增大；对镜像对 $\mathcal{B}_\lambda=0$，但 $\kappa_\lambda$ 随 $\lambda$ 减小，$\lambda\to1$ 时 $\kappa_\lambda\to0$、界仍退化（抵消）。$\lambda\to0$ 时偏差地板消失但方差为 global-std 的方差。这给出一个可调的 bias-variance tradeoff。分解恒等式 $\mathbb E[g]=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$ 由构造直接成立。

**定理 4.1o**（leave-one-out 无偏归一化；`proof/08` 定理 8.5q） 固定 prompt、$G\ge2$、奖励有界、$w$ 是尺度等变权重。令
$$
g^{\rm LOO}=\frac1G\sum_{i=1}^G (R_i-\bar R_{-i})\,w(s_{-i})\,S_i,
$$
其中 $\bar R_{-i},s_{-i}$ 是去掉第 $i$ 个样本后的均值与 std。则
$$
\mathbb E[g^{\rm LOO}\mid q]=\kappa\,\nabla J_q,\qquad \kappa=\mathbb E[w(s_{-1})].
$$
若 $\kappa$ 已知（或用独立 pilot 估计 $\hat\kappa$），则 $g^{\rm LOO}/\kappa$ 是 $\nabla J_q$ 的无偏估计（pilot 误差另计）；方差为 $O(1/G)$。**scope**：LOO 去掉的是自归一化偏差（$\kappa\ne1$），不是跨 prompt 的镜像抵消——LOO 权重仍是逐 prompt 尺度等变，镜像对的 pooled drift 仍为零；LOO 与 global-std/hybrid 互补。

---

## E. minimax 与估计器设计（旧 4.1x / 4.1ai / 4.1ab / 4.1ac / 4.1ad / 4.1ag / 4.1al）

**移出理由**：

- **4.1x（"minimax 最优性"）**：`review-r1` §6 第 3 条。所谓"minimax 最优"**不是 minimax**（原文明写"指这一正性分类而非有限极大值"），且只在 $K=|A|$ 的 one-hot 族里成立；"常数权重 $\Rightarrow$ 正 drift"对任何族都平凡成立。**"minimax 最优"这一提法已从全文删除。**
- **4.1ai（Chebyshev 中心）**：`review-r1` §6 第 5 条。风险 $\|m-g\|^2+(1-\|m\|^2)/N$ 的 minimax 解是正则化 Chebyshev 中心（Duchi–Namkoong 已给出）；更关键的是它在**优化**语义下方向相反：对称池上 minimax 设计取 $m=0$，即"最优设计恰好是永不前进的设计"。
- **4.1ab/ac/ad/ag/al**：经典最优分配（Neyman）、标准 sample splitting、半空间投影（A-GEM/PCGrad 闭式）、偏差-方差教科书、凸分析标准事实（最小面是否为单纯形）。旧稿 §9 表格自己已逐条列出先例。

**定理 4.1x**（可达三元组上变化的权重都可被致零；常数权重是 minimax 最优；`proof/08` 定理 8.5ab） 在 one-hot 二值族（$K=|A|\ge3$、$r_q=e_q$、population std、$\pi$ interior 且非均匀）上，令 $w$ 为完整逐 prompt 权重，$T_\pi=\{\sigma_q(\pi)\}_{q=1}^K$，并定义保证对齐率
$$
g(w)=\inf_{\pi,\mu:\,\nabla J\ne0}\frac{\langle\nabla J,\mathbb E[g]\rangle}{\|\nabla J\|^2}.
$$
**逐 $\pi$ 二分**：若 $w$ 在 $T_\pi$ 上不全相等，取 $\mu_q\propto1/w(\sigma_q)$ 得 $\mathbb E[g]=0$ 而 $\nabla J\ne0$；若 $w$ 在 $T_\pi$ 上为常数 $c_\pi$，则对所有 $\mu$ 有 $\mathbb E[g]=(1-1/G)c_\pi\nabla J$。因此
$$
g(w)>0\iff w\text{ 在每个可达三元组 }T_\pi\text{ 上为常数}\ \text{且}\ \inf_\pi c_\pi>0 ;
$$
本文的核在可达集上有正下界，第二个条件自动成立。
**充分条件**：$w$ 在可达集 $R=\bigcup_\pi T_\pi$ 上为常数 $\kappa$ ⇒ $g=(1-1/G)\kappa>0$，故 global std 是 minimax 最优；per-prompt std（$1/\sigma$ 在某个 $T_\pi$ 上取不同值）不满足。由于 $g$ 对 $w$ 正齐次，“minimax 最优”指这一正性分类而非有限极大值。这与 REINFORCE++（2501.03262）关于“prompt-level normalization 有偏、global 近似无偏”的论断一致；本文给出的是 worst-case 构造与三元组上的精确分类。

**定理 4.1ai**（prompt 分布上的 minimax 最优加权；`proof/08` 定理 8.5am） 设方向 $v_q$（$\|v_q\|_\pi=1$）、$C=\operatorname{conv}\{v_q\}$，任务权重使目标 $g$ 遍历 $C$；设计为采样分布 $w$、估计量为 $N$ 个样本的均值，则风险 $\mathbb E\|\hat g-g\|_\pi^2=\|m-g\|_\pi^2+(1-\|m\|_\pi^2)/N$，$m=\sum_qw_qv_q$。minimax 设计为

$$
m^\star=\arg\min_{m\in C}\left\{\left(1-\frac1N\right)\|m\|_\pi^2+\max_q\left(1-2\langle m,v_q\rangle_\pi\right)\right\},
$$

（一般池为 SOCP）。两 prompt 时唯一 minimax 均值为 $(v_0+v_1)/2$（等权），风险 $\frac{(1-s)(N+1)}{2N}$，$s=\langle v_0,v_1\rangle_\pi$。**antipodal 池（$C=-C$）上 $m^\star=0$、最坏风险为 $1+1/N$**（各 $g$ 上为 $\|g\|^2+1/N$）：故镜像对的零 drift 加权 $\mu_0=\mu_1=1/2$ 恰是 minimax 最优加权；$s=0$ 时专门化设计的风险在两端点为 $(0,2)$，minimax 设计在两端点各为 $\frac12+\frac1{2N}$，最坏情形好 $\frac{4N}{N+1}$ 倍。

**定理 4.1ab**（MSE 最优的 prompt 采样；`proof/08` 定理 8.5af） 对任意 prompt 池、population std（$v_q$ 为单位方向；one-hot 族是实例），令 $v_q=u_q/\sigma_q$、$S=\sum_q\mu_q\sigma_q$、$g_*=\nabla J/S\in\mathrm{conv}\{v_q\}$，用 $N$ 个样本的平均估计 $g_*$。对采样分布 $\nu$，$m=\sum_q\nu_qv_q$，
$$
\mathrm{MSE}(\nu)=\|m-g_*\|^2+\frac{1-\|m\|^2}{N},
$$
最优 $m^*=\Pi_{\mathrm{conv}\{v_q\}}\bigl(g_*/(1-1/N)\bigr)$（$N>1$）；最优 $\nu^*$ 为 $m^*$ 的任一凸表示，最优 MSE 为上式。任务采样（$m=\sum\mu_qv_q$，有偏）与 $\sigma$-倾斜采样（$m=g_*$，零偏）是两个端点；最优采样在 $N$ 小时偏向方差最小（范数最大、与 $g_*$ 最对齐）的顶点，$N$ 大时逼近零偏差，且 $m^*\to g_*$（$N\to\infty$），$\min_\nu\mathrm{MSE}\to0$。这给出一个可操作的 prompt 采样规则（需 pilot 估计 $g_*$，其误差进入偏差）。

**定理 4.1ac**（免 pilot 的两阶段自适应采样；`proof/08` 定理 8.5ag） 在定理 4.1ab 的设定中，把 $N$ 个样本分为 $N_1+N_2=N$：第一阶段估计 $\hat g_*$，第二阶段按 8.5af 的最优分布 $\hat\nu=\nu^*(\hat g_*)$ 采样并平均得 $\hat g$。则
$$
\mathbb E\|\hat g-g_*\|^2\le2\,\mathrm{MSE}^*(N_2)+\frac{2}{N_1(1-1/N_2)^2}+\frac{1}{N_2},
$$
取 $N_1=N_2=N/2$ 得 $2\mathrm{MSE}^*(N/2)+4/(N(1-2/N)^2)+2/N=O(1/N)$（$N\ge20$ 时附加项 $\le7/N$），不需要预先知道 $g_*$。这把 8.5af 的 oracle 采样规则变成**免 pilot 的端到端算法保证**：pilot 误差以 $\|\hat g_*-g_*\|^2$ 进入，被投影的 $1$-Lipschitz 性放大为常数倍，不改变 $O(1/N)$ 率。

**定理 4.1ad**（最小范数方向平衡修复；`proof/08` 定理 8.5ah） 设目标方向 $g_*\ne0$、当前归一化更新均值 $m$。则使对齐 $\langle m+u,g_*\rangle_\pi\ge0$ 的**最小范数加性修正**为
$$
u^*=-\frac{\min(0,\langle m,g_*\rangle_\pi)}{\|g_*\|_\pi^2}g_*,
$$
对任意 $\varepsilon>0$，$u^*_\varepsilon=u^*+\varepsilon g_*/\|g_*\|_\pi$ 给出对齐 $\varepsilon\|g_*\|_\pi$ 与范数 $\max(0,-\langle m,g_*\rangle_\pi)/\|g_*\|_\pi+\varepsilon$。修复后的 drift 对齐 $\ge(1-1/G)S\varepsilon\|g_*\|_\pi$，预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$。$u^*$ 在**所有**加性修正中范数最小（不限 $\operatorname{span}\{v_q\}$）；对 population std 且任务分布采样（或 batch 覆盖全池），$g_*$ 可由同一批观测直接算出，不需要额外 pilot、不改变采样分布；$\nu\ne\mu$ 时需重要性权重。代价是有意偏差。三条修复互补：分布级（4.1z）、统计最优（4.1ab）、几何最小（4.1ad）。

**定理 4.1ag**（唯一无偏 ≠ MSE 最优；`proof/08` 定理 8.5ak） 在定理 4.1ab 的设定中（$g_*\ne0$、$N>1$，且存在 $m\in C$ 使 $\langle m,g_*\rangle>\|g_*\|^2$，即 $g_*$ 不是支撑点），$\sigma$-倾斜采样无偏、MSE 为 $(1-\|g_*\|^2)/N$，而 8.5af 的最优 MSE **严格更小**。即 $\sigma$-倾斜是方向独立族上唯一的无偏选择，但对每个有限 $N$ 都不是 MSE 最优；这与 IS-GRPO 的“正对齐”目标形成定量区分。

**定理 4.1al**（无偏设计的唯一性分类；`proof/08` 定理 8.5ap） 无偏设计集 $\mathcal{W}(g_*)=\{w\in\Delta_K:\sum_qw_qv_q=g_*\}$ 为凸多面体，它是单点**当且仅当 $g_*$ 的最小面是单纯形**（顶点仿射无关）。$K=2$ 时恒唯一；$K\ge3$ 时一般池上存在无穷多无偏设计。故“IS-GRPO 的 $\sigma$-倾斜采样是唯一无偏修复”只在 $K=2$ 或最小面为单纯形时成立；一般池上无偏性不能选择设计，必须再引入二阶准则（定理 4.1ab 的 MSE 最优或定理 4.1ai 的 minimax）。

---

## F. 统一主定理与几何字典（旧 4.1ae / 4.1af）

> **第二轮变更**：$\delta_{\rm hull}$ 那一条（8.5aj / 旧 4.1af）**已提回主线**，见 `report.md` §1.8 命题 1.6 与 `proof/14` §14.7(S3)。保留本节原文以便对照；4.1ae（统一主定理）仍是"并列重组"，留在 archive。

**移出理由**：8.5ai 是 8.5y + 8.5aa + 8.5x/8.5ae 的并列重组（`review-r1` §3 的"包含关系"清单）。它的三部分在 `report.md` 定理 3.5 里以"阶数律 + 任意 $|A|$ 的预算 + $|A|=2$ 的精确常数"保留，不再单列为"统一主定理"。$\delta_{\rm hull}$ 字典是凸包几何（MGDA/Pareto 平稳性、Burke gradient sampling）的实例，其内容被推论 11.7 与定理 11.4 覆盖。

**定理 4.1ae**（统一主定理：任意 $|A|$、任意平滑阶 $p$、匹配常数；`proof/08` 定理 8.5ai） 在平衡镜像对 $r_1=A-c\,r_0$ 下：

- (i) **任意 $|A|\ge2$**（两 prompt 镜像对；额外零梯度 prompt 不改变它）（population std 核阶 $p$）：$\|\mathbb E[g]\|_\pi=\frac12(1-1/G)|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|=\Theta(\delta^p)$；
- (ii) **任意 $|A|\ge2$**：若轨迹上 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$，则 $H\le4\Delta\sigma_{\min}^{p-1}/((1-1/G)(c-1)c_p(\eta)\delta^p)$，$c_p(\eta)=(1-\eta)|\varphi^{(p)}(0)|(1-c^{-p})/p!$；
- (iii) **$|A|=2$、sample std、$c=10$ 的匹配常数**（$p=1,2$）：$C_G/\delta^p\le H\le C_G/\delta^p+O(1)$（加法）、$C'_G/\delta^p\le H\le C'_G/\delta^p+O(1)$（二次），$C_G,C'_G$ 见定理 4.1t/4.1aa。

三部分共享同一骨架：镜像给出 $\sigma_1=c\sigma_0,\nabla J_1=-c\nabla J_0$，Taylor 给出阶 $p$，逐点双边界给出匹配常数。这把此前 12 个并列结果组织为一个覆盖任意 $|A|$、任意阶的主定理。

**定理 4.1af**（零 drift 几何–预算字典；任意 $K,|A|$；`proof/08` 定理 8.5aj） 对任意 prompt 池、population std，令 $v_q=u_q/\sigma_q$、$\delta_{\rm hull}=\operatorname{dist}(0,\operatorname{conv}\{v_q\})$。则 $\mathbb E[g]=(1-1/G)\sum_q\mu_qv_q$，零 drift $\iff\sum_q\mu_qv_q=0$；若 $0\notin\operatorname{conv}\{v_q\}$，则对所有 $\mu$ 有 $\|\mathbb E[g]\|_\pi\ge(1-1/G)\delta_{\rm hull}$，且 $|dJ/dH|\ge(1-1/G)\delta_{\rm hull}\|\nabla J\|_\pi|\cos\phi|$，改变 $J$ 的量级 $\Delta$ 所需预算 $H\le\Delta/((1-1/G)\delta_{\rm hull}\|\nabla J\|_\pi|\cos\phi|)$（$\cos\phi\ge0$ 前进、$<0$ 反学习）。$|A|=2$ 的 $W_+=W_-$、one-hot 二值族的正张成、一般池的 $O(1)$ 预算都是它的实例。

---

## G. 不平衡混合、prompt 采样与 block-separable（旧 4.1q / 4.1y / 4.1z / 4.1aj）

**移出理由**：4.1q 是 $\mu_0\ne\mu_1\Rightarrow D\ne0$ 的直接后果（符号律的"非零即前进"一侧）；4.1y 去掉参数共享后是平凡事实（旧稿自己写明"两者不是同一个优化问题"）；4.1z 是重要性采样的直接计算（IS-GRPO 已占）；4.1aj 是符号律的直接推论加一个常数观察。

**定理 4.1q**（不平衡混合逃逸 $1/\delta$ 慢化；`proof/08` 定理 8.5t/8.5t'） 在定理 4.1d 的镜像对、加法平滑、耦合样本 std 下，若 $\mu_1>\mu_0$（难 prompt 过采样），令 $A=\mu_1-\mu_0>0$、$s_{\min}=\sqrt{G-1}/G$、$P_{\min}(G)=1-4^{-G}-(3/4)^G$，并定义
$$
\delta_0(A)=\frac{A\,s_{\min}}{2\max(\mu_0,\mu_1/c)}.
$$
则对任意 $0<\delta\le\delta_0(A)$：

- **加法平滑**：$|\mathbb E[g]|\ge\frac{A}{2}P_{\min}(G)s_{\min}$，$H\le\frac{64\Delta}{27AP_{\min}(G)s_{\min}}=O(1)$；
- **二次平滑**（`proof/08` 定理 8.5t'）：$|\mathbb E[g]|\ge\frac{3A}{4}P_{\min}(G)s_{\min}$，$H\le\frac{128\Delta}{81AP_{\min}(G)s_{\min}}=O(1)$。

两者都**与 $\delta$ 无关**。因此在 $\mu_1>\mu_0$ 侧，$\Omega(1/\delta)$（或 $\Omega(1/\delta^2)$）下界不能推广到不平衡混合；$\mu_0>\mu_1$ 侧 drift 反号，不在本定理范围。

**定理 4.1y（prompt-dependent policy：跨 prompt 抵消消失（block-separable 目标）；`proof/08` 定理 8.5ac）** 若每个 prompt 有自己的策略参数 $\theta_q$、目标 $\bar J=\sum_q\mu_qJ_q(\theta_q)$、每块用归一化更新 $\dot\theta_q=w_q\nabla J_q(\theta_q)$，则
$$
\frac{d\bar J}{dH}=\sum_q\mu_qw_q\|\nabla J_q\|^2>0
$$
对任意 $K,|A|$、reward、核与 $\delta$ 成立；若 $\|\nabla J_q\|\ge\sigma_{\min}$，则预算 $H\le\Delta/(\sigma_{\min}^2\sum_q\mu_qw_q)=O(1)$ 与 $\delta$ 无关。**scope**：比较的是 block-separable 目标 $\bar J$（每块只依赖 $\theta_q$）与共享参数下的 pooled 目标，两者不是同一个优化问题。因此本定理说明“跨 prompt 抵消是共享参数现象”，而不是“同一个 $J$ 在独立策略下更快”；它把 $\Theta(\delta^{-p})$ 归因于参数共享，而非归一化本身。

**定理 4.1z**（$\sigma$-加权采样的精确修复；未平滑 population std；`proof/08` 定理 8.5ad） 对任意 prompt 池与 reward（不需要镜像对）、未平滑 population std $w_q=1/\sigma_q$，若 prompt 以 $\nu_q\propto\mu_q\sigma_q$ 采样并使用 $u_q/\sigma_q$，则
$$
\mathbb E_{q\sim\nu}\left[g_q\right]=\left(1-\frac1G\right)\frac{\nabla J}{\sum_q\mu_q\sigma_q},
$$
即归一化估计量精确等于 $\nabla J$ 的正标量倍。**唯一性的 scope**：若同一个 $\nu$ 对一族**方向独立**的配置（如 $K\le|A|-1$、$F_q$ 线性无关）都给出 $\mathbb E_\nu[g]\propto\nabla J$，则 $\nu_q\propto\mu_q\sigma_q$ 唯一；对**固定 pool** 唯一性不成立（$K=2$、$F_0=-F_1$ 时任意同号的 $\nu_0-\nu_1$ 都可），$K>|A|-1$ 时也不适用。这把 $\delta=0$ 的精确零 drift 定位为采样分布错配，并给出与 global std 不同的**分布级**修复（IS-GRPO 机制）；对平滑核，同一倾斜采样给出 $(1/S)\sum_q\mu_q\varphi(\delta/\sigma_q)u_q$，一般不正比于 $\nabla J$，故不消除 8.5y 的 $\Theta(\delta^p)$ 慢化。

**定理 4.1aj**（共享表示下的 prompt 级分离与交换率；`proof/08` 定理 8.5an） 共享参数策略下，若 prompt $q$ 的冲突度 $\rho_q=\max_{r\ne q}(-\langle v_q,v_r\rangle_\pi)$ 满足 $\mu_q<\rho_q/(1+\rho_q)$，则 $\langle\nabla J_q,m\rangle_\pi<0$：prompt $q$ **必然被损害**（镜像对阈值 $1/2$ 且不可改进）。镜像对上 $\langle\nabla J_0,m\rangle=\sigma_0(\mu_0-\mu_1)$、$\langle\nabla J_1,m\rangle=-c\sigma_0(\mu_0-\mu_1)$，故恰好帮助权重较大者、损害较小者；总进步 $\sigma_0(\mu_0-c\mu_1)(\mu_0-\mu_1)$ 在 $\mu_0>c\mu_1$ 或 $\mu_0<\mu_1$ 时为正、在 $1<\mu_0/\mu_1<c$ 时为负（此时同时损害 prompt 1 并使总目标下降）。当 $\mu_0>c\mu_1$ 时交换率 $=\mu_0/c-\mu_1\le1/c$：每单位总进步至少以 $c$ 倍损害为代价（$\mu_0<\mu_1$ 时对称地损害 prompt 0）。镜像对上不存在“总进步 $>0$ 且无人受害”的配置。

---

## H. 共振与批量共振（旧 4.1am / 4.1an / 4.1aq / 4.1ar / 4.1as）

**移出理由**：4.1am 的共振点 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 是 $D(\delta)$ 的单峰性计算，正确但属于"平滑超参"，不是主导线；**唯一必须保留的内容**是它证明的 $\inf_{\delta>0}H(\delta)=O(1)$——这条与旧稿"$H=\Omega(1/\delta)$"的并列是 `review-r1` §6 指出的内部矛盾，已在 `report.md` §2.5 与 `proof/12` §12.4 重新表述。4.1an 是它的推论。4.1aq 是一条有效的 negative result（10.5 的 Laplacian 分解），保留为 `report.md` §4.3 一行 remark。4.1ar/4.1as 是 `review-r1` §6 第 9 条点名的"越补越窄"：先被 4.1aq 否证一般版，再在两尺度上救回 $\gamma=1/2$。

**定理 4.1am**（共振：minimax 最优平滑；$\Theta(\delta^{-p})$ 只是小时 $\delta$ 现象；`proof/08` 定理 8.5aq） 平衡镜像对（$\mu_0=\mu_1=1/2$、$\sigma_1=c\sigma_0$）上，令 $D(\delta)=|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|$。对任意连续、严格递减、$\varphi(0)>0$、$\varphi(\infty)=0$ 的核，$D(0^+)=D(\infty)=0$、$D(\delta)>0$（$\delta>0$），故 $\delta\mapsto\|\mathbb E[g](\delta)\|_\pi=\frac12(1-1/G)D(\delta)$ 有正的最大值。对标准核族 $\varphi_q(x)=1/(1+x^q)$（$q=1$ 精确对应加法平滑；$q=2$ 对应核 $w=\sigma/(\sigma^2+\delta^2)$，与 8.5y 的 $(1+x^2)^{-1/2}$ 核不同，后者共振点为 $\delta^\star=\sigma_0c^{1/3}\sqrt{c^{2/3}+1}$），最优平滑是两个 prompt 尺度的**几何平均**

$$
\delta^\star=\sqrt{\sigma_0\sigma_1}=\sigma_0\sqrt c,\qquad
D^\star=\frac{c^q-1}{\left(1+c^{q/2}\right)^2},
$$

共振处的 $J$-进度为 $\frac14(1-1/G)(c-1)\sigma_0D^\star$，预算

$$
H(\delta^\star)\le\frac{4\Delta\,(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\,\sigma_{\min}}
$$

且对**所有** $\delta$ 与所有上述核有 $H(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_{\min}D^\star}$（因 $D\le D^\star$），故 $\inf_{\delta>0}H(\delta)=\frac{4\Delta}{(1-1/G)(c-1)\sigma_{\min}D^\star}$：**上下界在 $\delta$ 上匹配**，而 8.5ai 的 $H=\Theta(\delta^{-p})$ 是固定小时 $\delta$ 的渐近律、不是平滑旋钮的 minimax 下界；$D^\star\to1$（$c\to\infty$），异质性越强共振恢复的 drift 比例越接近 $1$。算法含义：**在方向平衡（未平滑 drift 近零）的异质 prompt 池上**应把 std 平滑设为 $\sqrt{\hat\sigma_0\hat\sigma_1}$，而非越小越好；未平衡池上 $\delta\to0$ 已给出未平滑 drift（量级已非零，没有 $\delta^{-p}$ 慢化需要修复）。

**定理 4.1an**（算法级分离：共振调优 vs 固定小时 $\delta$；`proof/08` 定理 8.5ar） 在定理 4.1am 的平衡镜像对设定下：

(i) 对任意固定 $\delta\le\delta_0$，由 8.5y 的 Taylor 上侧存在 $C_{\rm up}>0$ 使 $D(\delta)\le C_{\rm up}\delta^p$，故 $H_{\rm fix}(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_0C_{\rm up}\delta^p}$（$\sigma_0$ 固定口径；轨迹上变动时用 $\sigma_{\max}$）；默认 $\varepsilon_0=10^{-4}$ 给出 $H_{\rm fix}(\varepsilon_0)\ge\Theta(\varepsilon_0^{-p})$。**$C_{\rm up}$ 是 Taylor 上界系数（一般核/一般 $|A|$），不可与 8.5x/8.5ae 的专门设定（$|A|=2,c=10$、sample std）双侧极限常数 $C_G,C'_G$ 混用。**

(ii) 取共振调优 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$，则 $H_{\rm res}\le\frac{4\Delta(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\sigma_{\min}}$，与 $\varepsilon_0$ 无关。

(iii) 分离比 $\frac{H_{\rm fix}(\varepsilon_0)}{H_{\rm res}}\ge\frac{(c^q-1)\sigma_{\min}}{(1+c^{q/2})^2\sigma_0C_{\rm up}\varepsilon_0^p}=\Theta(\varepsilon_0^{-p})$：**同一实例族上，固定小时 $\delta$ 的算法比共振调优慢 $\Theta(\varepsilon_0^{-p})$ 倍**——这不是把常数改小，而是改变 $\delta$ 的标度律。

(iv) $\hat\sigma_q$ 由当前 batch 的组内奖励直接得到（无需 pilot、不改变采样分布）；一维网格最大化经验 drift 代理 $\|\sum_q\mu_q\varphi(\delta/\hat\sigma_q)\hat v_q\|_\pi$ 即可实现，网格含 $\sqrt{\hat\sigma_0\hat\sigma_1}$ 时与 (ii) 同阶（同批估计误差内；相对误差 $\varrho$ 只要小于与 $c$ 无关的常数即保持 $O(1)$ 预算）。$\hat\delta$ 与同批奖励相关，引入 $O(1/G)$ 量级偏差；镜像对上 drift 方向不变、只改幅度。（k）**per-prompt 改善的可行性判据**（定理 4.1ao）：存在混合使所有 prompt 的进步严格为正 $\iff$ $0\notin\operatorname{conv}\{v_q\}$；min-norm 混合 $\mu^\star$ 给出显式下界 $P_q\ge\sigma_q\delta_{\rm hull}^2$，max-min 最优值由 LP 给出。（l）**宽类不可能性**（定理 4.1ap）：正则单纯形池（$120^\circ$ 三方向等）上，任意混合都损害某个 prompt，均匀混合使 drift 对**任意** $\delta$ 与核精确为零；故“无受害 + 有限预算”的精确判据是 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$/核/$|A|$ 无关。**算法**：每 batch 由各 prompt 的组内奖励 std 取几何平均作为平滑尺度，再按 8.5am 的权重约束（$\mu_q\ge\rho_q/(1+\rho_q)$ 以保护少数方）选择 prompt 混合。（m）**批量共振**：字面版为假（定理 4.1aq；$\gamma$ 的反例即使在冲突平衡池内、权重均匀也成立）；冲突平衡池（零 drift + 两两冲突）上最优 $\delta\in[\sigma_{\min},\sigma_{\max}]$（定理 4.1ar），两尺度时 $D(\delta_{\rm geo})\ge\frac12D^\star$ 且 sharp（定理 4.1as），$K=2$ 回到 8.5aq 的精确最优。

**定理 4.1aq**（批量共振的字面版为假；`proof/10` 定理 10.1/10.2） 一般池上，最大化

$$
D(\delta)=\Bigl\|\sum_{i=1}^K\mu_i\,\varphi_q\!\left(\frac{\delta}{\sigma_i}\right)v_i\Bigr\|_\pi
$$

的最优 $\delta$ 不必落在 $[\sigma_{\min},\sigma_{\max}]$，且不存在与池无关的 $\gamma>0$ 使 $D(\delta_{\rm geo})\ge\gamma D^\star$。

- **(L) 的反例**：$K=2$、$v_2=-v_1$、$\mu_1=1-\varepsilon$、$\mu_2=\varepsilon$、$\sigma_1=1$、$\sigma_2=c>1$、$q=1$。当 $\varepsilon<\min\{1/2,1/(1+c)\}$ 时 $D$ 严格递减，$\sup_{\delta>0}D=D(0^+)=1-2\varepsilon$ 位于 $\delta=0\notin[1,c]$。
- **(G) 的反例（即使在冲突平衡池 $\mathcal C$ 内、权重均匀）**：$K=4$、$q=1$、正方形方向 $v_1=(1,0)$、$v_2=(-1,0)$、$v_3=(0,1)$、$v_4=(0,-1)$、$\mu_i=1/4$、$\sigma=(1,1+\eta,M,M(1+\eta))$。则池属于 $\mathcal C$，且

$$
\delta_{\rm geo}=\sqrt M\sqrt{1+\eta},\qquad
D(1)\ge\frac{\eta}{24},\qquad
D(\delta_{\rm geo})\le\frac{\sqrt2}{4}\cdot\frac{\eta}{\sqrt M\sqrt{1+\eta}},
$$

故 $D(\delta_{\rm geo})/D^\star\le\frac{6\sqrt2}{\sqrt M\sqrt{1+\eta}}\to0$（$M\to\infty$）：任何与池无关的 $\gamma$ 都不成立。失效机制是**多尺度**（低尺度对与高尺度对在 $\delta_{\rm geo}$ 处的差分都只有 $O(\eta/\sqrt M)$），而不是池不平衡。

**定理 4.1ar**（冲突平衡池上的位置定理；`proof/10` 定理 10.5） 若池满足方向平衡 $\sum_i\mu_iv_i=0$ 与两两冲突 $\langle v_i,v_j\rangle_\pi\le0$，则对任意 $K$、任意 $\mu_i$、任意 $\sigma_i$、任意核阶 $q>0$，$D$ 的最大值在 $[\sigma_{\min},\sigma_{\max}]$ 内取得；若 $D\not\equiv0$，则每个全局最大化点都在其中。证明：Laplacian 分解

$$
D(\delta)^2=\sum_{i<j}w_{ij}\bigl(z_i(\delta)-z_j(\delta)\bigr)^2,
\qquad
w_{ij}=-\mu_i\mu_j\langle v_i,v_j\rangle_\pi\ge0,
$$

且每个两尺度差分 $\Delta_{ij}=|\varphi_q(\delta/\sigma_i)-\varphi_q(\delta/\sigma_j)|$ 在 $\sqrt{\sigma_i\sigma_j}$ 处单峰，故 $D^2$ 在 $(0,\sigma_{\min}]$ 不减、在 $[\sigma_{\max},\infty)$ 不增。

**定理 4.1as**（两尺度 $\gamma=1/2$，sharp；`proof/10` 定理 10.6） 在冲突平衡池上若 $\sigma_i$ 只取两值 $\sigma_a<\sigma_b$、$c=\sigma_b/\sigma_a>1$、大尺度组总权重 $p\in(0,1)$，则

$$
D(\delta_{\rm geo})\ge\frac12D^\star,
$$

且常数不可改进：取 $K\to\infty$、$p=1/K$、$\log c=\sqrt K$，比值 $\to1/2$。$K=2$、$p=1/2$ 时比值为 $1$，回到 8.5aq 的精确最优；$q=1,c=10$ 时 $\Delta_{\max}=\frac{\sqrt{10}-1}{\sqrt{10}+1}\approx0.52$，$D^\star=C\Delta_{\max}$（$K=2$ 等权时 $C=1/2$）。**边界**：定理 4.1aq 的多尺度反例表明 $1/2$ 保证在 $\mathcal C$ 内也不能推广到多尺度，故“几何平均规则”精确地是两尺度现象；batch 算法的正确用法是由定理 4.1ar 把搜索限制在 $[\sigma_{\min},\sigma_{\max}]$，几何平均作为两尺度池的初始化。与 Adam 的 $\varepsilon$ 不同：这里的 $\delta$ 是跨 prompt 的相对权重尺度（改变配比），而 Adam 的 $\varepsilon$ 是单坐标学习率地板（不改变方向）。

---

## I. 宽类判据与不可能性（旧 4.1ao / 4.1ap）

**移出理由**（`review-r1` §6 第 6 条）：$0\notin\operatorname{conv}\{v_q\}$ 的判据就是 MGDA/Pareto 平稳性与 Gordan 二择一（旧稿注 8.5as' 自己列了 6 条先例）；"任意混合损害某人"是它的直接推论；正则单纯形池的宽类不可能性是 $M\mathbf 1=0$ 的标准恒等式（旧稿注 8.5at' 自己定位为"推论级"）。

**定理 4.1ao**（per-prompt 改善的可行性判据；min-norm 加权机制；`proof/08` 定理 8.5as） 设方向 $v_q$（$\|v_q\|_\pi=1$）、$C=\operatorname{conv}\{v_q\}$、$\delta_{\rm hull}=\operatorname{dist}_\pi(0,C)$、Gram 矩阵 $M_{qr}=\langle v_q,v_r\rangle_\pi$，per-prompt 进步 $P_q(\mu)=\langle\nabla J_q,\sum_r\mu_rv_r\rangle_\pi=\sigma_q(M\mu)_q$。则：

(i) 若 $0\notin C$，取 $m^\star=\Pi_C(0)$ 的凸表示 $\mu^\star$，则对每个 $q$ 有 $P_q(\mu^\star)\ge\sigma_q\delta_{\rm hull}^2>0$：混合 $\mu^\star$ **严格改善所有 prompt**，总 drift 为 $(1-1/G)\delta_{\rm hull}$；

(ii) 若 $0\in C$，任意 $\mu\in\Delta$ 都至少损害一个 prompt（某个 $P_q(\mu)\le0$）；若 $0\in\operatorname{ri}(C)$，则不存在严格改善所有 prompt 的混合；

(iii) max-min 值 $t^\star=\max_{\mu}\min_qP_q(\mu)/\sigma_q$ 等于 LP $\max t$、$M\mu\ge t\mathbf 1$、$\mathbf 1^T\mu=1$、$\mu\ge0$ 的最优值，且 $t^\star>0\iff0\notin C$。

这是“无受害加权”的**精确 iff**（判据与 MGDA/Pareto 平稳性的 $0\in\operatorname{conv}$ 等价同源，见 `proof/08` 注 8.5as'），并给出 GRPO 侧的 min-norm 加权机制与定量下界（$\mu^\star$ 由投影到凸包的 QP 给出，无需 pilot）；它与 8.5ah（更新级最小范数修复）、8.5am（任务分布 minimax）互补。

**定理 4.1ap**（宽类不可能性下界：正则单纯形池；`proof/08` 定理 8.5at） 若 pool 是正则单纯形顶点 $v_1,\dots,v_K$（两两内积 $-1/(K-1)$、中心在 $0$；$K=3$ 即平面 $120^\circ$ 三方向）、所有 $\sigma_q$ 相同、核 $\varphi\ge0$，则对任意混合 $\mu\in\Delta$ 有 $\min_qP_q(\mu)\le0$；均匀混合使 $\mathbb E[g]=0$ 对**任意** $\delta>0$ 与任意核精确成立，预算无穷。反之若 $0\notin C$，定理 4.1ao 给出所有 prompt 严格改善且总 drift $\ge(1-1/G)\delta_{\rm hull}$、预算 $O(1)$。故“无受害 + 有限预算”的判据恰为 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$、核、$|A|$ 无关；见证是正则单纯形池（不是 one-hot/mirror 构造）。

---

## J. MDP 归约（旧 4.1ak）：主张撤回

**撤回理由**（`review-r1` §2.1、§P2）：4.1ak 的"MDP 归约"要求逐状态 $r_1=-cr_0+\beta$，即两个 prompt 是**同一 MDP 的逐状态取反**。这不是"多 prompt"，而是"同一个任务的相反数"，比 bandit 更特设。`report.md` §6 现在把它降级为"bandit 结论在 MDP 上的形式搬运"，**不再声称这是多状态结果**。原陈述与证明（`proof/08` 定理 8.5ao 的后半）保留在 `proof/08`，此处不重复。

> 旧稿正文的相关句子："有限时域 MDP 中若两 prompt 共享初始分布、horizon、折扣与动力学，且逐状态奖励满足 $r_1=-cr_0+\beta$，则 $\\nabla J_1=-c\\nabla J_0$、$\\sigma_1=c\\sigma_0$，全部结论逐字成立。"
>
> 现在的位置：`report.md` §6「局限」的第 1 条。**不**作为主结果的一部分。
