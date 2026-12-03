# 16. 三条短件：序列级归约、成本轴的重述、非可积性

> 本文件回答 `reviews/sage-a1.md` 的 Q3（MDP）、Q4（成本轴）、Q6（统一猜想）。三者的裁决都是"不要展开"；本文件把它们压成一条命题 + 一条命题 + 一条注，并明确各自的 scope。**本文件不引入新定理**，只把已有恒等式搬到正确的语言里。

---

## 16.1 命题（Trajectory-Level Reduction：token 级 GRPO 就是宏动作 bandit）

**命题 16.1** 设策略 $\pi_\theta$ 是自回归模型，序列 $x=(a_1,\dots,a_H)\in\mathcal V^H$、$\pi_\theta(x)=\prod_{t=1}^H\pi_\theta(a_t\mid a_{<t})$。设奖励只依赖整条序列：$R(x)$（outcome reward / 黑箱 verifier）。GRPO 抽 $G$ 条序列 $x_1,\dots,x_G\stackrel{\mathrm{iid}}{\sim}\pi_\theta$，令 $\bar R=\frac1G\sum_iR(x_i)$、$s^2=\frac1G\sum_i(R(x_i)-\bar R)^2$、$w=1/(s+\delta)$，更新

$$
g=\frac1G\sum_{i=1}^G(R(x_i)-\bar R)\,w\,\underbrace{\sum_{t=1}^H\nabla_\theta\log\pi_\theta(a_{i,t}\mid a_{i,<t})}_{=:S^{\rm tr}(x_i)=\nabla_\theta\log\pi_\theta(x_i)} .
$$

则：

1. $g$ 恰是"宏动作空间 $\mathcal A:=\mathcal V^H$、宏动作 $x$、奖励 $R(x)$、特征 $S^{\rm tr}(x)$"上的 bandit GRPO 估计量；
2. $\mathbb E[S^{\rm tr}(x)\mid\theta]=0$（score 恒等式）且 $\mathbb E[R(x)S^{\rm tr}(x)\mid\theta]=\nabla_\theta\mathbb E_{\pi_\theta}[R]=\nabla_\theta J$；
3. 因此 `proof/11` 的引理 11.1、引理 11.2 与定理 11.3 的**代数结论逐字成立**，只需把

$$
\{e_a-\pi\}_{a\in A}\ \longrightarrow\ \{S^{\rm tr}(x)\}_{x\in\mathcal V^H},\qquad \langle v_q,v_r\rangle_{\pi^2}\ \longrightarrow\ M_{qr}:=\frac{(\nabla_\theta J_q)\cdot(\nabla_\theta J_r)}{\sigma_q\sigma_r},
$$

即 $M$ 是**梯度向量的余弦矩阵**（Euclidean 参数度量下），$\sigma_q=\mathrm{sd}_{\pi}(R_q)$、$m_q=\|\nabla J_q\|^2/\sigma_q^2$。$M$ 仍是半正定 Gram 矩阵、对角为 $m_q>0$。

**证明**：(1) 是定义的改写（注意 $S^{\rm tr}=\sum_t\nabla\log\pi(a_t\mid a_{<t})$ 只依赖整条序列）。(2) $\mathbb E[S^{\rm tr}]=\sum_t\mathbb E[\nabla\log\pi(a_t\mid a_{<t})]=0$（逐项 score 恒等式，条件期望意义）；第二式是 score-function 恒等式（REINFORCE）对**任意**函数 $R(x)$ 的形式。(3) 引理 11.1 的证明只用了 $\mathbb E[S]=0$ 与 $\mathbb E[RS]=\nabla J$；引理 11.2 只用了 $\sigma_q$ 的定义与 $(Dx)\cdot(Dy)=\langle x,y\rangle_{\pi^2}$ 这一恒等式（在一般情形下它就是 $M$ 的定义）；定理 11.3 的配方只用 $M\succeq0$、$|M_{qr}|\le\sqrt{m_qm_r}$（Cauchy–Schwarz）。这些在一般策略类上全部成立 ✓。$\square$

**注 16.1'（这条钉死了什么）** 它一劳永逸地回答"bandit 模型是不是太窄"：**对 outcome-reward（序列级奖励）的 GRPO，bandit 模型是精确的，不是近似**。因此本项目不需要 MDP 扩展——MDP 只在 (i) 有**逐 token/逐状态**奖励、(ii) 有折扣/时序结构、或 (iii) 有**多轮**交互（后一个 token 的分布依赖前一个 token 的*采样*而非仅是条件分布）时才超出本框架。(i)(ii) 已被 `proof/04`（clipping）与 archive §J（逐状态搬运）覆盖；本文不声称 (iii)。

**注 16.1''（两处**确实**变了的地方，别混过去）** (a) **$m_q\le1$ 失效**：tabular softmax 下 $\|\Pi r_q\|^2=\sigma_q^2m_q$ 且 $m_q\le1$（引理 11.2 的证明末），这是 $\Pi$ 与 $D$ 的特殊结构给的。一般情形只有 $m_q\le\operatorname{tr}F(\theta)$（$F$ 是 Fisher），可以把定理 11.3(ii) 的阈值 $T$ 与定理 14.5 的界按这个因子重写，但**常数会变**。(b) **维数型结论失效**：`proof/12` 的 $\operatorname{tr}\Sigma\ge(A-1)c_-$ 与 $\operatorname{tr}\Sigma^{-1}\le(A-1)/c_-$ 需要有限 $|A|$；$|\mathcal V|^H=\infty$ 时这两步不成立（这正是 `proof/12` §12.7 的 scope）。**符号型结论（定理 11.3、13.5、14.x）不受影响**，因为它们只用到 Gram 的半正定性与 Cauchy–Schwarz。

---

## 16.2 命题（成本轴的重述：方差膨胀 ⇒ 有效步长坍缩）

**命题 16.2** 设随机逼近 $\theta_{n+1}=\theta_n+\eta_n\hat g_n$，$\mathbb E[\hat g_n\mid\theta_n]=m$、$\operatorname{Cov}(\hat g_n\mid\theta_n)=\Sigma/G$（每步 $G$ 个样本），局部二次模型 $J(\theta_0+\delta)=J(\theta_0)+m^\top\delta+\frac L2\|\delta\|^2$。则

1. **[步长天花板]** 单步期望变化 $\mathbb E[J_{n+1}-J_n]=\eta\|m\|^2-\frac{\eta^2L}{2}\bigl(\|m\|^2+\operatorname{tr}\Sigma/G\bigr)$，故"单步期望不增"的临界步长是

$$
\eta_{\max}=\frac{2\|m\|^2}{L(\|m\|^2+\operatorname{tr}\Sigma/G)} .
$$

在退化区 $\|m\|=\Theta(\delta^p)$、$\operatorname{tr}\Sigma/G=\Theta(1)$（`proof/12` 引理 12.1）下，$\eta_{\max}=\Theta(\delta^{2p}G/L)$。
2. **[与样本数的关系]** 由 `proof/12` 命题 12.3，累计 drift 超过累计噪声 $\varkappa$ 倍 $\iff T\eta G\ge\varkappa^2\hat e^\top\Sigma\hat e/\|m\|^2=\Theta(\delta^{-2p})$。
3. **[两种约定下的代价]** 因而：若 $\eta$ 保持 $\delta$-无关（不随 $\delta$ 重调），步数 $T=\Omega\bigl(\delta^{-2p}/(\eta G)\bigr)$；若把 $\eta$ 取到上限 $\eta_{\max}$，则总样本数 $TG=\Omega\bigl(\delta^{-4p}/L\bigr)$（用 (1) 的 $\eta_{\max}$ 代入 (2)）。

**证明**：(1) 是二阶 Taylor 的期望（$\mathbb E\|\hat g_n\|^2=\|m\|^2+\operatorname{tr}\Sigma/G$），对 $\eta$ 求二次式的最小/零点即得。(2) 是命题 12.3。(3) 把 (1) 代入 (2) 直接解出 ✓。$\square$

**注 16.2'（这不是算法类下界 —— 必须写在正文里）** 命题 16.2 只是**同一个恒等式的三种重排**，约束的是"随机逼近递推在退化区的容忍度"，不是"任何算法"。具体地：(a) 它假设 drift 的估计必须来自 $G$ 个独立样本（若 $\nabla J$ 可解析算，则 $m$ 已知，$\Sigma/G$ 项消失，$\eta_{\max}=\Theta(1/L)$）；(b) 它不排除"已知方向 + 大步长"或"用 pilot 估计尺度后再固定 $\eta$"这类策略；(c) 指数 $\delta^{2p}$ / $\delta^{-4p}$ 都依赖 $\|m\|=\Theta(\delta^p)$ 这一**population 权重**事实（`proof/12` §12.0），而样本 std 权重下 drift 有 $O(1/G)$ 地板（`proof/15` 定理 15.6），此时指数律在 $\delta^{2p}\lesssim1/G$ 处饱和。因此它与 `proof/12` §12.6 的"不是 minimax、不是优化下界"完全一致的措辞使用：**它是关于"drift 幅度"的定量伴随，不是关于"算法优劣"的定理**。

---

## 16.3 注（非可积性：对角预条件与拉回度量不可交换）

**注 16.3（Riemannian Preconditioning & Non-Integrability Viewpoint）** population per-prompt std 的 drift 是

$$
F(\theta)=\Bigl(1-\frac1G\Bigr)\sum_{q=1}^K\mu_q\,\frac1{\sigma_q(\theta)}\,\nabla_\theta J_q(\theta),\qquad \nabla_\theta J_q=\Pi r_q .
$$

问：是否存在 $\Phi$ 使 $F=\nabla_\theta\Phi$（即流是保守的）？考察 1-形式 $\beta:=\sum_q\mu_q\sigma_q^{-1}\,\mathrm dJ_q$（$\mathrm dJ_q$ 是 $\nabla J_q$ 的对偶）。外微分

$$
\mathrm d\beta=\sum_q\mu_q\,\mathrm d\bigl(\sigma_q^{-1}\bigr)\wedge\mathrm dJ_q=\sum_q\mu_q\Bigl(-\frac{\mathrm d\sigma_q}{\sigma_q^2}\Bigr)\wedge\mathrm dJ_q\ \ne\ 0\ \ \text{(一般情形)} .
$$

非零的最小实例：$K=2$、$\nabla J_1,\nabla J_2$ 不平行且 $\nabla\sigma_1\not\parallel\nabla J_1$（$|A|\ge3$ 时总能取到；$|A|=2$ 时 $\sigma_q=|d_q|\sqrt{\pi_1\pi_2}$ 与 $\pi$ 的依赖是同一个标量，$\mathrm d\sigma_q\propto\mathrm dJ_q$ 的方向，故 $K=2,|A|=2$ 时 $\mathrm d\beta=0$）。由 Poincaré 引理，$\beta$ 局部恰当 $\iff\mathrm d\beta=0$；故**积分因子不存在**，$F$ 不是任何函数的梯度场（更不是 $J$ 的梯度场）。

这解释了 archive §A 的非保守性（curl $\ne0$）结果：那不是"$|A|=3$ 的一个计算巧合"，而是"对角预条件 $\sigma_q^{-1}$ 与 $J_q$ 的微分**不可交换**"的必然——预条件矩阵 $D_\sigma^{-1}$ 不是常数，故 $\mathrm d(D_\sigma^{-1}\mathrm dJ)\ne D_\sigma^{-1}\mathrm d^2J=0$。**定位**：archived §A 是本注的**平直（Euclidean、$|A|=3$）特例**；本注给出它的坐标无关形式，并把"非保守性"从一条孤立计算降级为"这个框架的边界情形"：符号律（定理 11.3）只依赖 $Q$ 的**符号**，不依赖 $F$ 是否可积；而任何"$J$ 是 Lyapunov 函数"的论证都必须显式处理 $\mathrm d\beta\ne0$（这正是 `proof/13` 注 13.7 指出的：$F$ 的静止点与 $J$ 的临界点不同）。

---

## 16.4 定理 16.4–16.6（深度 $H$ 前缀树：度量分块、单节点嵌入、双层坍缩）

> 这一节回应"只是在算 3 臂赌博机"。设定是 **Prefix-Tabular**：深度 $H$、词表 $V$ 的前缀树，每个前缀节点 $u=y_{<h}$ 有**独立**的 tabular softmax 参数 $\theta_u\in\mathbb R^V$，
> $$\pi_\theta(y_{1:H}\mid q)=\prod_{h=1}^{H}\pi^{(h)}(y_h\mid q,y_{<h}),\qquad \pi(u):=\prod_{h<|u|}\pi^{(h)}(u_h\mid u_{<h}),$$
> 序列级 per-prompt std 归一化（与 §13 相同的 $\hat A=(R-\bar R)/\hat\sigma$）。

### 16.4.1 定理 16.4（Fisher 度量精确分块对角；幂次是 $\pi(u)$，不是 $\pi(u)^2$）

**定理 16.4** 在 Prefix-Tabular 设定下（**节点参数互不共享**），树上的 Fisher 度量**精确分块对角**：

$$
G_{\rm tree}=\bigoplus_{u}\pi(u)\,G_u ,
$$

其中 $G_u=\mathbb E_{\pi(\cdot\mid u)}[\nabla\log\pi(\cdot\mid u)\nabla\log\pi(\cdot\mid u)^\top]$ 是该节点的局部 softmax Fisher 度量。

**证明** $\nabla_{\theta_u}\log\pi(y)=\mathbf 1[\text{路径经过 }u]\nabla_{\theta_u}\log\pi(y_{|u|}\mid u)$。对 $u\ne u'$：
- 若 $u,u'$ 不可比，两个指示不能同时为 1，故交叉项为 0 ✓；
- 若 $u$ 是 $u'$ 的真前缀，则 $\mathbf 1[\text{过 }u']\le\mathbf 1[\text{过 }u]$，且

$$
G_{u,u'}=\mathbb E\bigl[\mathbf 1[\text{过 }u']\nabla\log\pi(y_{|u|}|u)\,\nabla\log\pi(y_{|u'|}|u')^\top\bigr]
=\pi(u')\,\nabla\log\pi(u_{|u|}\mid u)\ \mathbb E_{y_{|u'|+1}\sim\pi(\cdot\mid u')}\bigl[\nabla\log\pi(y_{|u'|+1}\mid u')\bigr]^\top=0,
$$

最后一步用**深层 score 在给定前缀 $u'$ 下的零均值** $\mathbb E_{\pi(\cdot|u')}[\nabla\log\pi]=0$ ✓。

**第二十七轮改正（`review-r10.md` §4）** 上一版把这个零均值写成 $\mathbb E_{y_{|u|}\sim\pi(\cdot|u)}[\nabla\log\pi]=0$（**浅层**），**写反了**：给定"经过 $u'$"后，浅层 score $\nabla\log\pi(y_{|u|}|u)$ 是**常数**（$y_{|u|}$ 被钉成 $u$ 的对应 token），零均值的是**深层**（$|u'|+1$ 层）的 score——它在前缀 $u'$ 之后仍随机。结论不变（交叉块仍为 $0$），但推导中的因子必须写对。
对角块：$G_{uu}=\pi(u)\mathbb E_{\pi(\cdot|u)}[\nabla\log\pi\nabla\log\pi^\top]=\pi(u)G_u$ ✓。$\square$

**注 16.4a（与草案的差别）** sage 草案写的是 $\pi(u)^2$；**正确的是 $\pi(u)$（一次幂）**。$\pi(u)^2$ 出现在**速率**里（因为时钟被 $\pi(u)$ 缩放一次、再平方），不是度量里。这一点容易混，已用 $H=2,V=2$ 的六参数 sympy 精确验证（`r16_seq.py` §A：三个非对角块全为 $0$，对角块 $=\pi(u)G_u$）。

**注 16.4b（为什么要求"参数不共享"）** 若跨层共享参数（State-Tied），$\nabla_{\theta}\log\pi$ 变成各层 score 的**和**，$G$ 不再是分块对角（出现跨层交叉项）。这正是 16.4 的假设边界；§16.4.4 明确把它列为非声称。

### 16.4.2 定理 16.5（单节点嵌入：精确不变流形 + 前缀平方减速）

**定理 16.5** 在定理 16.4 的设定下再加

**(i)** 奖励只依赖深度 $h_0$ 的 token：$R=\rho(y_{h_0})$；
**(ii)** 对称初值：每一层各前缀的条件分布相同（于是更浅的节点被冻结，$\pi(u_0)$ 为常数）。

则节点 $u_0$（$|u_0|=h_0-1$）的条件策略流**精确等于**乘以 $\pi(u_0)$ 的 tabular GRPO 流：

$$
\frac{\mathrm d}{\mathrm dt}\pi(\cdot\mid u_0)=\pi(u_0)\cdot\dot\pi^{\rm tab}(\cdot\mid u_0).
$$

于是把任意 tabular 反学习池（$120^\circ$ 池、one-hot 池）嵌到前缀 $u_0$：

$$
1-\pi(a_{\rm worst}\mid u_0,t)\ \sim\ \frac{4}{\pi(u_0)^2\,\Lambda^2\,t^2}.
$$

**证明** 节点的参数速度是 $\dot\theta_{u_0,v}=\mathbb E[\hat A\mathbf 1[\text{过 }u_0](\mathbf 1_v-\pi(v|u_0))]=\pi(u_0)\mathbb E_{\pi(\cdot|u_0)}[\hat A(\mathbf 1_v-\pi(v|u_0))]$。(ii) 使序列级基线 $\bar R$ 等于节点自身的条件均值（否则基线要换成 $\bar R^{\rm seq}$，见注 16.5a），故括号内就是 tabular 的 drift；softmax 的 Jacobian 与 $\pi(u_0)$ 可交换，得第一式。第二式由 tabular 的 $\dot\varepsilon=-\Lambda\varepsilon^{3/2}$ 与 $\dfrac{\mathrm d}{\mathrm dt}=\pi(u_0)\dfrac{\mathrm d}{\mathrm d\tau}$ 得 $\varepsilon\sim\dfrac{4}{\pi(u_0)^2\Lambda^2t^2}$ ✓。$\square$

**注 16.5a（不对称时的正确形式）** 若条件分布因前缀而异，序列级基线 $\bar R^{\rm seq}=\sum_u\pi(u)\bar R^{(u)}$ 一般 $\ne\bar R^{(u_0)}$，节点流变成"基线被平移的 tabular 流"，**不再精确同构**。此时正确的陈述是：**轨迹相同、时钟变成 $\tau(t)=\int_0^t\pi(u_0(s))\mathrm ds$**（因为 $\dot\theta_{u_0}=\pi(u_0)\times$tabular 恒成立，$\pi(u_0)$ 只是时间依赖的标量）。所以"前缀减速"的正确形式是**时钟重标定**，平方因子的常数形式只在 (ii) 下成立。

**机器核验**（`r16_seq.py` §B/§C，exit $0$）：$H=2,V=2$ 的树上，$\dfrac{\mathrm dq_{\rm tree}}{\mathrm dq_{\rm tab}}=0.500000000=\pi(u_0)$（精确到 $10^{-9}$）；积分 $t=200$ 后两条轨迹**逐位相同**（差 $0.0$）；两个 $\pi(u_0)$ 下的 $\varepsilon$ 比值 $4.05\to4.01\to4.0$（$\to1/\pi(u_0)^2$）✓。

### 16.4.3 命题 16.6（双层同时坍缩：同指数、前置因子解耦）

**命题 16.6** 设 $H=2$、两层同时坍缩，$\varepsilon_1=1-\pi(y_1^*\mid\emptyset)$、$\varepsilon_2=1-\pi(y_2^*\mid u^*)$。则

$$
\dot\varepsilon_1=-\Lambda_1\varepsilon_1^{3/2},\qquad \dot\varepsilon_2=-(1-\varepsilon_1)\,\Lambda_2\,\varepsilon_2^{3/2},
$$

故两层都以 $t^{-2}$ 收敛，**前置因子分别解耦为 $4/\Lambda_1^2$ 与 $4/\Lambda_2^2$**，耦合项只进 $o(t^{-2})$：

$$
\varepsilon_2^{-1/2}(t)=\varepsilon_2(0)^{-1/2}+\frac{\Lambda_2}{2}\int_0^t(1-\varepsilon_1(s))\,\mathrm ds =\frac{\Lambda_2}{2}\,t\,(1+o(1)).
$$

**证明** 第二式的因子 $(1-\varepsilon_1)=\pi(u^*)$ 是定理 16.5 的时钟因子；代入 $\varepsilon_1(s)\le4/(\Lambda_1^2s^2)$ 得 $\int_0^t\varepsilon_1=O(1)$，故 $\int(1-\varepsilon_1)=t-O(1)$ ✓。$\square$

**注 16.6a（与 16.5 的差别）** 16.5 的前缀 $u_0$ 是**冻结**的（$\pi(u_0)$ 常数），故有常数因子 $1/\pi(u_0)^2$；16.6 里前缀自己在坍缩，$\pi(u^*)\to1$，故**没有**平方因子——两者不矛盾，是同一公式的两个极限。

### 16.4.4 明确非声称（State-Tied）

1. **不声称** State-Tied（跨层共享同一套 logit 参数）下不变流形仍精确：此时 $G$ 有跨层交叉项（注 16.4b），定理 16.4/16.5 的证明失效。$H=2$ 的干涉项形式是 $G_{\rm cross}$ 非零，具体系数依赖参数化，本文不给。
2. **不声称**奖励依赖中间层 token 时节点被冻结；那会破坏 (ii) 与 16.6 的"$(1-\varepsilon_1)$ 因子"形式。
3. **不声称** $V$ 很大或序列长度 $H$ 很大时的计算可行性；本节只是**精确动力学恒等式**。

---

## 16.4 本文件**不**声称的内容

1. **不声称序列级归约是新的**：这就是"outcome reward 下策略梯度按整条序列做 score-function 估计"的标准事实（REINFORCE / 变分视角），任何教材都有。本文的价值只是把它写成本框架的**scope 证书**。
2. **不声称成本轴是算法类下界**（注 16.2'）。
3. **不声称 $\mathrm d\beta\ne0$ 有动力学后果**：它只说明"没有势函数"，不说明轨迹一定坏（§16.3 的最后一句）。
