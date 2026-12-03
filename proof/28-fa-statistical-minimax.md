# 28. $|A|$-无关函数逼近方差界、统计分辨率与 $d$-维 Assouad Minimax 下界

> 本文件将 [`proof/12-statistical-resolution.md`](12-statistical-resolution.md) 的方向统计分辨率下界与 [`proof/23-minimax-lower-bound.md`](23-minimax-lower-bound.md) 的 Le Cam 1-bit tabular 下界彻底推广至**一般函数逼近与无穷/大动作空间**，直接修复 [`proof/16-reductions.md`](16-reductions.md) 注 16.1″(b) 指出的“tabular 界 $\sqrt{2G}$ 依赖 $G$ 且 $\operatorname{tr}\Sigma\ge (A-1)c_-$ 在 $|A|=\infty$ 时失效”的缺口，并建立 **$d$-维上下文线性 Softmax 的精确 Assouad 多维 Minimax 下界**。
>
> **纯理论与可复核说明**：所有命题均给出完整解析证明；文中每一个数值均由 [`experiments/r35_fa_statistical_minimax.py`](../experiments/r35_fa_statistical_minimax.py) 的 stdout 逐字生成（存档于 [`experiments/r35_fa_statistical_minimax.out`](../experiments/r35_fa_statistical_minimax.out)，exit 0）。

---

## 28.1 定理 28.1（$|A|$-无关且 $G$-无关的函数逼近方差界与统计分辨率）

**定理 28.1（$|A|$-无关与 $G$-无关的方差界及方向分辨率）.** 设 $\pi_\theta(\cdot\mid q)$ 为任意平滑条件策略（$\theta\in\mathbb R^d$），动作/序列空间 $\mathcal A_q$ 任意（允许 $|\mathcal A_q|=|\mathcal V|^H$ 极大甚至无穷/连续空间），score 向量 $S_q(a;\theta):=\nabla_\theta\log\pi_\theta(a\mid q)\in\mathbb R^d$、Fisher 信息矩阵 $F_q(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[S_q(a;\theta)S_q(a;\theta)^\top]$ 满足 $\operatorname{tr} F_q(\theta)<\infty$。

1. **(a) 普适 $|A|$-无关且 $G$-无关方差界**：对样本 std 估计量 $g_q^{(S)}=\frac{w_q}{G}\sum_{i=1}^G(R_{q,i}-\bar R_q)S_q(a_{q,i};\theta)$（$w_q\in\{1/(s_q+\delta),\ 1/\sqrt{s_q^2+\delta^2}\}$，任意 $G\ge 2$、$\delta\ge 0$、任意有界或无界非退化奖励 $r_q$，退化组 $s_q=0\Rightarrow g_q^{(S)}=0$），**逐路径精确成立**：
   $$
   \bigl\|g_q^{(S)}\bigr\|_2 \le \left(\frac{1}{G}\sum_{i=1}^G\bigl\|S_q(a_{q,i};\theta)\bigr\|_2^2\right)^{1/2},
   $$
   取期望立即得到与动作空间基数 $|\mathcal A_q|$ 及组大小 $G$ **完全无关**的全局二阶矩上界：
   $$
   \mathbb E\Bigl[\bigl\|g_q^{(S)}\bigr\|_2^2\mid\theta\Bigr] \le \operatorname{tr} F_q(\theta)
   $$
   （特别地，当 $\|S_q(a;\theta)\|_2\le B_S$ 时恒有 $\|g_q^{(S)}\|_2\le B_S$；与 `proof/12` 引理 12.1(a) 的 $\sqrt{2G}$ 相比，此处在 $\mathbb R^d$ 几何中消去了 $G^{1/2}$ 因子及一切对 $|\mathcal A_q|$ 的依赖）。
2. **(b) 函数逼近镜像族方向分辨率（$N=\Theta(\delta^{-2p})$）**：考虑 $\theta\in\mathbb R^d$ 上的上下文镜像族（$K=2,\ \mu=(\frac12,\frac12),\ r_1=A-cr_0,\ c>1$）与 $p$ 阶平滑 population/kernel 权重 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$（$\varphi(0)=1,\ \varphi^{(k)}(0)=0\ (1\le k<p),\ \varphi^{(p)}(0)\ne 0$），记有效作用子空间 $\mathcal V_S:=\operatorname{span}\{\nabla J_0(\theta)\}$ 及其上的活跃协方差 $\Sigma_\delta:=\operatorname{Cov}(g_\delta)$。若 $\|S_q\|_2\le B_S$ 且在方向 $e_\perp\perp m_\delta$（满足非退化投影 $e_\perp\in\operatorname{im}(F_0)$）上有 $\lambda_{\min}(\Sigma_\delta|_{\operatorname{im}(F_0)})\ge c_->0$（不依赖 $\delta$ 与 $|\mathcal A_q|$）：
   - 方向信号 $\|m_\delta\|_2=\Theta(\delta^p)$ 而噪声 $\mathrm{Var}(\langle g_\delta, e_\perp\rangle)\ge c_- >0$，从而任何样本均值类估计量分辨 $m_\delta$ 方向至常角 $\alpha$ 需 $N=\Theta(\delta^{-2p})$，并且由矩阵/向量 Bernstein 界，当 $N=O(B_S^2\log(1/\beta)/(\alpha^2\delta^{2p}))$ 时样本均值 $\bar g_N$ 以概率 $\ge 1-\beta$ 满足 $\sin\angle(\bar g_N,m_\delta)\le\alpha$（常数完全独立于 $|\mathcal A_q|$ 与 $G$）；
   - 当改用真实样本 std $1/(s_q+\delta)$ 时，由定理 24.3(b) 的普适 $O(1/G)$ 偏置项接管，$\delta^p\lesssim 1/G$ 时分辨率饱和于 $N=\Theta(G^2)$；
   - 步长天花板（`proof/16` 命题 16.2 的 $|A|$-无关版）：临界不增步长满足 $\eta_{\max}=\frac{2\|m_\delta\|_2^2}{L(\|m_\delta\|_2^2+\operatorname{tr}\Sigma_\delta/G)}=\Theta(\delta^{2p}G/L)$，与 $|\mathcal A_q|$ 无关。

### 证明

**(a)** 在 $s_q=0$ 时左端为 $0$，不等式平凡成立。当 $s_q>0$ 时，注意 $w_q \le 1/s_q$ 对加法与二次平滑核均成立。由 Cauchy–Schwarz 不等式，
$$
\bigl\|g_q^{(S)}\bigr\|_2
= w_q\left\|\frac{1}{G}\sum_{i=1}^G(R_{q,i}-\bar R_q)S_q(a_{q,i})\right\|_2
\le \frac{w_q}{G}\left(\sum_{i=1}^G(R_{q,i}-\bar R_q)^2\right)^{1/2}\left(\sum_{i=1}^G\bigl\|S_q(a_{q,i})\bigr\|_2^2\right)^{1/2}.
$$
将 $\frac{1}{G}\bigl(\sum_i(R_{q,i}-\bar R_q)^2\bigr)^{1/2} = \frac{s_q}{\sqrt{G}}$ 与 $\bigl(\sum_i\|S_q\|^2\bigr)^{1/2}=\sqrt G\bigl(\frac1G\sum_i\|S_q\|^2\bigr)^{1/2}$ 代入，因子 $\sqrt{G}$ 精确约去且 $w_q s_q \le 1$，立即得
$$
\bigl\|g_q^{(S)}\bigr\|_2 \le w_q s_q \left(\frac{1}{G}\sum_{i=1}^G\bigl\|S_q(a_{q,i})\bigr\|_2^2\right)^{1/2} \le \left(\frac{1}{G}\sum_{i=1}^G\bigl\|S_q(a_{q,i})\bigr\|_2^2\right)^{1/2}.
$$
两边平方后由采样同分布性取期望得 $\mathbb E[\|g_q^{(S)}\|_2^2\mid\theta]\le \mathbb E_{\pi_\theta}[\|S_q(a)\|_2^2] = \operatorname{tr} F_q(\theta)$。

**(b)** 由 $r_1=A-cr_0$ 知 $\nabla J_1=-c\nabla J_0$ 且 $\sigma_1=c\sigma_0$，故 $m_\delta = \frac12(1-\frac1G)[\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))]\frac{\nabla J_0}{\sigma_0} = \Theta(\delta^p)$。下界方向角度分解复用 `proof/12` 定理 12.2(c) 的投影论证（仅将全局 $\mathbb R^A$ 替换为活动子空间 $\operatorname{im}(F_0)$，只需其中至少一维正交单位方向 $e_\perp\perp m_\delta$ 上 $\mathbb E\langle\bar g_N-m_\delta, e_\perp\rangle^2\ge c_-/N$，完全不出现 $|A|-1$）；上界由 (a) 的 $|A|$-无关逐路径界 $\|g_q^{(S)}\|_2\le B_S$（或核权重 $\|g_q\|_2\le \kappa_\sigma B_S$）与无维数向量 Hoeffding 集中不等式 $\mathbb P(\|\bar g_N-m_\delta\|_2\ge t)\le 2e^{-Nt^2/(2B_S^2)}$ 即得。饱和与 $\eta_{\max}$ 直接结合定理 24.3(b) 与 `proof/16` 命题 16.2 的欧氏 Taylor 展开得到。$\square$

> **机器核验（`r35_fa_statistical_minimax.py` §S1）**：
> - $A=4, G\in\{2,4,6\}$ 30 次精确多项式枚举：逐路径比值最大值 $=0.996274\le 1.0$，期望比值最大值 $=0.798560\le 1.0$。
> - 大动作空间跨度检验（$|A|\in\{4,20,100\},\ G\in\{4,16,32\}$，归一化 $\|\phi\|_2\le 1$）：$|A|=100, G=32$ 时 $\operatorname{tr}(F)=0.3724$、经验 $\mathbb E\|g\|_2^2=0.0191$、最大逐路径比值 $=0.2049\le 1$，完全不随 $|A|$ 或 $G$ 膨胀。
> - $d=4,|A|=50$ 镜像族分辨率检验：$p=1$ 时 $\|m_\delta\|/\delta \to 0.27594$；$p=2$ 时 $\|m_\delta\|/\delta^2\to 0.4442$。

---

## 28.2 定理 28.2（$d$-维上下文线性 Softmax 的精确 Assouad Minimax 下界与值次优性分离）

将 [`proof/23-minimax-lower-bound.md`](23-minimax-lower-bound.md) 的单维 1-bit Le Cam 下界升级为 **$d$-维参数空间的 Assouad 超立方体下界**：这不仅给出样本复杂度随参数维数 $d$ 的精确线性缩放 $\Omega(d\gamma^{-2})$ 与 $\Omega(d\delta^{-2p})$，而且把判别风险直接翻译为**策略真实值函数 $J_s^\star - J_s(\hat\theta)$ 的极大极小期望次优性分离**。

### 模型与一阶随机梯度预言机

固定维数 $d\ge 1$，构造由 $2^d$ 个多任务奖励池组成的家族 $\mathcal P_d:=\{\mathcal M_s : s\in\{-1,+1\}^d\}$。每个实例包含 $K=2d$ 个上下文 prompt $q=(j,\tau)$（$j\in\{1,\dots,d\},\ \tau\in\{+,-\}$），均匀动作特征 $\phi_{(j,\tau)}(1)=e_j,\ \phi_{(j,\tau)}(0)=-e_j\in\mathbb R^d$（固定测试点 $\theta_0=0$ 处 $\pi_{\theta_0}(\cdot\mid q)=(\frac12,\frac12)$、$S_{(j,\tau)}(1)=+e_j,\ S_{(j,\tau)}(0)=-e_j$；同样可嵌入任意大基数 $|\mathcal A_q|\ge 2$ 的双特征块）。给定尺度 $c>2$ 与不平衡参数 $\gamma\in[0,\frac14)$，对每个 $s=(s_1,\dots,s_d)\in\{-1,+1\}^d$ 定义：
- 若 $s_j=+1$：$\mu_{j,+}=\frac{1}{d}(\frac12-\gamma),\ r_{j,+}=(1,0)$；$\mu_{j,-}=\frac{1}{d}(\frac12+\gamma),\ r_{j,-}=(0,c)$；此时第 $j$ 块最优期望奖励动作是 $a=1$（即最优方向符号 $\operatorname{sgn}(\theta_j^\star)=+1=s_j$），块内期望回报差 $\frac1d[c(\frac12+\gamma)-(\frac12-\gamma)]\ge \frac{c-1}{2d}$；
- 若 $s_j=-1$：互换尺度与混合权重，$\mu_{j,+}=\frac{1}{d}(\frac12+\gamma),\ r_{j,+}=(c,0)$；$\mu_{j,-}=\frac{1}{d}(\frac12-\gamma),\ r_{j,-}=(0,1)$；此时最优方向符号为 $-1=s_j$。

设总目标为 $J_s(\theta):=\sum_{j=1}^d\sum_{\tau\in\{+,-\}}\mu_{j,\tau}\mathbb E_{\pi_\theta(\cdot\mid j,\tau)}[r_{j,\tau}(a)]$，极大值为 $J_s^\star=\frac{c}{d}(\frac12+\gamma)\cdot d = c(\frac12+\gamma)$。在每一轮 $n=1,\dots,N$，黑箱预言机在 $\theta_0=0$ 处按 $\mu$ 独立抽取 prompt $(J_n, \tau_n)$ 及 $G\ge 2$ 个独立动作，**仅返回单个归一化梯度向量 $g_n\in\mathbb R^d$**（per-prompt GRPO 预言机返回 $g_n^{\rm GRPO}$，已知尺度 global-std 预言机返回 $g_n^{\rm glob}$）。算法基于 $(g_1,\dots,g_N)$ 输出参数估计 $\hat\theta\in\mathbb R^d$（对应符号判决 $\hat s_j:=\operatorname{sgn}(\hat\theta_j)\in\{-1,+1\}$，零时取 $+1$），Hamming 损失 $\rho_H(\hat s, s):=\sum_{j=1}^d\mathbf 1[\hat s_j\ne s_j]$。

**定理 28.2（$d$-维 Assouad Minimax 下界与值次优性分离）.**

1. **(a) 无平滑样本 std（$\delta=0$）离散预言机：$\Omega(d\gamma^{-2})$ vs $O(d\log d)$**：
   - **(i) 精确单步相邻 KL**：对任意在恰第 $j$ 坐标相异的相邻实例 $s\sim_j s'$（$\rho_H(s,s')=1$），$P_s^{\rm GRPO}$ 与 $P_{s'}^{\rm GRPO}$ 支集完全一致且其余 $d-1$ 坐标原子概率逐点相等，单步精确 KL 散度等于
     $$
     \mathrm{KL}\bigl(P_s^{\rm GRPO}\,\|\,P_{s'}^{\rm GRPO}\bigr) = \frac{1}{d}\bigl(1-2^{-(G-1)}\bigr)\,2\gamma\log\frac{1+2\gamma}{1-2\gamma} \le \frac{8\bigl(1-2^{-(G-1)}\bigr)\gamma^2}{d(1-4\gamma^2)}.
     $$
   - **(ii) Assouad 多维下界与值次优性**：对**任意**可随机化、自适应（非独立批或序贯）估计算法，只要交互轮数满足
     $$
     N \le \frac{d(1-4\gamma^2)}{16\bigl(1-2^{-(G-1)}\bigr)\gamma^2} = \Omega\bigl(d\,\gamma^{-2}\bigr),
     $$
     即同时成立 Hamming 风险下界与**值函数次优性下界**
     $$
     \inf_{\hat s}\max_{s\in\{\pm 1\}^d}\mathbb E_s\bigl[\rho_H(\hat s, s)\bigr] \ge \frac{d}{4},\qquad
     \inf_{\hat\theta}\max_{s\in\{\pm 1\}^d}\mathbb E_s\bigl[J_s^\star - J_s(\hat\theta)\bigr] \ge \frac{c-1}{16}
     $$
     （特别地，$\gamma=0$ 时 $\mathrm{KL}\equiv 0$，对一切 $N<\infty$ 均有 $\inf_{\hat\theta}\max_s\mathbb E_s[J_s^\star - J_s(\hat\theta)]\ge \frac{c-1}{8}$ 不可辨识）。
   - **(iii) Global-Std 匹配上界**：在完全相同的族 $\mathcal P_d$ 与 $\theta_0=0$ 上，known-scale global-std 预言机只需每坐标至少抽到一次大尺度非全同群组，故仅需 $N=\bigl\lceil\frac{d\log(d/\beta)}{(\frac12+\gamma)(1-2^{-(G-1)})}\bigr\rceil = O(d\log(d/\beta))$ 次查询即可将 Hamming 错判压至 $\le\beta$ 并精确恢复全体 $d$ 个最优坐标符号（**$\Omega(d\gamma^{-2})$ vs $O(d\log d)$ 分离**，$\gamma=0$ 时 **$\infty$ vs $O(d\log d)$**）。
2. **(b) 平滑核连续噪声预言机（$\delta>0$）：$\Omega(d\delta^{-2p})$ vs $O(d)$**：
   将每一坐标块替换为定理 23.2 的平滑镜像族（$r_{j,-}$ 与 $r_{j,+}$ 为 $s_j$ 指向的镜像对，无平衡偏移 $\gamma=0$，每坐标 $p$ 阶平滑单步幅度 $\alpha_\delta=\Theta(\delta^p)$）。考察两种标准预言机缩放：
   - **单 prompt 采样（Single-prompt-per-step）**：均值 $m_\delta^{\rm 1p}(s) = \frac{\alpha_\delta}{d}s$，相邻差 $\|m_\delta^{\rm 1p}(s)-m_\delta^{\rm 1p}(s')\|_2=\frac{2\alpha_\delta}{d}$，由均匀选块得协方差下界 $\Sigma^{\rm 1p}\succeq \frac{c_-}{d}I_d$，故相邻单步高斯 KL 满足 $\mathrm{KL}^{\rm 1p}\le \frac{2(\alpha_\delta/d)^2}{c_-/d} = \frac{2\alpha_\delta^2}{d c_-}$，Assouad 引理给出 prompt 查询下界
     $$
     N_{\rm prompt} \le \frac{d\,c_-}{4\,\alpha_\delta^2} = \Omega\bigl(d\,\delta^{-2p}\bigr) \implies \inf_{\hat s}\max_s\mathbb E_s[\rho_H(\hat s,s)]\ge\frac{d}{4};
     $$
   - **全 $d$ 坐标批（Full-$d$-batch）**：每批包含所有 $d$ 维块均值 $m_\delta^{\rm batch}(s)=\alpha_\delta s$，相邻差 $2\alpha_\delta$、$\Sigma^{\rm batch}\succeq c_- I_d$，故批数下界 $N_{\rm batch} \le \frac{c_-}{4\alpha_\delta^2}=\Omega(\delta^{-2p})$，换算为 prompt 评价次数同样精确给出 $N_{\rm prompt}=d\cdot N_{\rm batch}=\Omega(d\delta^{-2p})$。
   而在同一噪声预言机下，global-std 的期望均值幅度为 $\Theta(1)$，仅需 $N_{\rm prompt}=O(d\log d)$ 即可使全局误差任意小。

### 证明

**(a)(i)** 在 $\theta_0=0$ 下，对任意 $s$ 与被选中坐标 $j$（概率 $\frac1d$），计群组中动作 $1$ 的个数 $M\sim\mathrm{Bin}(G,\frac12)$。若 $M\in\{0,G\}$（概率 $2^{-(G-1)}$），不论 $q=(j,+)$ 还是 $(j,-)$ 均有 $g^{\rm GRPO}=0$。若 $1\le M\le G-1$，由于 $\delta=0$ 样本 std $s_q$ 精确消去尺度 $c$：
- $(j,+)$ 满足 $r_{j,+}=(1,0)$（或 $(c,0)$），无论尺度为 $1$ 还是 $c$ 均给出 $g_{(j,+)}=-2\sqrt{\frac{M}{G}(1-\frac{M}{G})}\,e_j$；
- $(j,-)$ 满足 $r_{j,-}=(0,c)$（或 $(0,1)$），给出 $g_{(j,-)}=+2\sqrt{\frac{M}{G}(1-\frac{M}{G})}\,e_j$。
因为当 $k\ne j$ 时坐标基向量 $e_k$ 与 $e_j$ 正交分离，仅当坐标为 $j$ 且 $M\notin\{0,G\}$ 时两个分布 $P_s^{\rm GRPO}$ 与 $P_{s'}^{\rm GRPO}$ 的原子概率不同，且恰是 $\frac1d(\frac12-\gamma)p_M$ 与 $\frac1d(\frac12+\gamma)p_M$ 互换（以及对符号互换）。合并非零原子概率 $\sum_{M=1}^{G-1}p_M=1-2^{-(G-1)}$ 即得精确 KL 闭式及上界。

**(a)(ii)** 对任意估计算法 $\hat s\in\{-1,+1\}^d$，利用 Assouad 超立方体引理（见 Yu 1997 / Wainwright *High-Dimensional Statistics* Ch. 15）：
$$
\max_{s\in\{\pm 1\}^d}\mathbb E_s[\rho_H(\hat s, s)]
\ge \frac{d}{2}\Bigl(1 - \max_{s\sim s'}\mathrm{TV}\bigl((P_s^{\rm GRPO})^{\otimes N},\, (P_{s'}^{\rm GRPO})^{\otimes N}\bigr)\Bigr).
$$
代入 Pinsker 不等式 $\mathrm{TV}\le \sqrt{\frac{N}{2}\mathrm{KL}(P_s^{\rm GRPO}\|P_{s'}^{\rm GRPO})}$ 并令 $\frac{N}{2}\mathrm{KL}\le \frac14$ 即得 $\mathbb E_s[\rho_H(\hat s, s)]\ge d/4$（若算法自适应更新采样前查询 $\theta_0$，因观测分布仅依赖预言机当前 $\theta_0$ 且每轮独立，同样适用；实际上即使任意序贯从 $P_s$ 中抽取 $N$ 次也仅给出乘积法则 $\mathrm{KL}\le N\max\mathrm{KL}$）。

再将 Hamming 错判转化为真实值次优性：固定坐标 $j$ 与 $\hat\theta\in\mathbb R^d$，记 $p_j:=\sigma_{\rm log}(2\hat\theta_j)=\pi_{\hat\theta}(1\mid j,\pm)$。注意两个 prompt $(j,+)$ 与 $(j,-)$ 共用同一个参数 $\theta_j$，因而第 $j$ 块的净期待奖励为：
$$
J_{s,j}(\hat\theta) = \frac{1}{d}\left[c\Bigl(\frac12+\gamma\Bigr)p_j + \Bigl(\frac12-\gamma\Bigr)(1-p_j)\right]\quad(\text{当 } s_j=+1).
$$
当 $s_j=+1$ 时 $J_{s,j}^\star = \frac{1}{d}c(\frac12+\gamma)$（随 $p_j\to 1$ 渐近达到），故
$$
J_{s,j}^\star - J_{s,j}(\hat\theta) = \frac{1}{d}\left[c\Bigl(\frac12+\gamma\Bigr) - \Bigl(\frac12-\gamma\Bigr)\right](1-p_j).
$$
当 $\hat s_j\ne s_j$ 时必有 $1-p_j\ge \frac12$（若 $s_j=-1$ 则对称地 $p_j\ge\frac12$），故对每个错判坐标至少损失 $\frac{1}{2d}[c(\frac12+\gamma)-(\frac12-\gamma)]\ge\frac{c-1}{4d}$。对 $j=1,\dots,d$ 求和得 $J_s^\star - J_s(\hat\theta)\ge\frac{c-1}{4d}\rho_H(\hat s(\hat\theta), s)$，取极大期望立即得 $\ge \frac{c-1}{4d}\cdot\frac{d}{4}=\frac{c-1}{16}$！

**(a)(iii)** 在 global-std 下，单次选中坐标 $j$ 的大尺度非全同群组（概率 $\frac1d(\frac12+\gamma)(1-2^{-(G-1)})$）的向量幅度直接揭露尺度 $c>2$，由对坐标 $j=1,\dots,d$ 的 union bound，未命中任一坐标的概率不超过 $d\bigl(1-\frac{\frac12+\gamma}{d}(1-2^{-(G-1)})\bigr)^N \le \beta$。

**(b)** 将相邻高斯的精确 KL 公式 $\mathrm{KL}(\mathcal N(m_1,\Sigma)\|\mathcal N(m_2,\Sigma)) = \frac12(m_1-m_2)^\top\Sigma^{-1}(m_1-m_2)$ 分别代入单 prompt 缩放（均值差 $\frac{2\alpha_\delta}{d}e_j$、$\Sigma\succeq \frac{c_-}{d}I_d$）与全 $d$-批缩放（均值差 $2\alpha_\delta e_j$、$\Sigma\succeq c_- I_d$），再代入 Assouad + Pinsker 即得两式精确统一为 $N_{\rm prompt}=\Omega(d\delta^{-2p})$。$\square$

> **机器核验（`r35_fa_statistical_minimax.py` §S2–§S3）**：
> - **§S2a（精确离散 KL 枚举）**：$d\in\{2,4,8\},\ G\in\{2,4,8,16\},\ \gamma\in\{0.1,0.05,0.01\}$ 下全部误差 $<10^{-14}$（例如 $d=4,G=8,\gamma=0.01$ 时 $\mathrm{KL}=1.98463965\times 10^{-4},\ N_{\rm lb}=2518$）。
> - **§S2b（2000 次 Bayes 最优似然比检验，$d=4, G=8, c=10$）**：
>   - $\gamma=0.10,\ N_{\rm GRPO}=24$：GRPO Hamming 错判 $=1.254 \ge 1.017$（值次优性 $=0.877\ge 0.572$），Global-Std 在 $N=36$ 步 Hamming 仅 $=0.0055$；
>   - $\gamma=0.05,\ N_{\rm GRPO}=99$：GRPO Hamming 错判 $=1.250 \ge 1.007$（值次优性 $=0.789\ge 0.567$），Global-Std 在 $N=39$ 步 Hamming 仅 $=0.0050$。
> - **§S3（平滑核 Assouad 标度律，$d\in\{2,4,8\}$）**：$p=1$ 下 $N_{\min}\delta^2/d \to 0.0775$，$p=2$ 下 $N_{\min}\delta^4/d\to 0.06377$（与 $d$ 精确成正比）。

---

## 28.3 本文件**不**声称的内容

1. **不声称超越黑箱一阶随机梯度预言机的实例无关下界**：与 `proof/12` 及 `proof/23` 一致，若算法直接知晓未归一化原始标量奖励表或完整奖励池 $(\mu, r)$，则无需一阶梯度估计即可零样本解出策略；定理 28.2 严格建立在“仅观测归一化随机梯度 $g_n$”的黑箱预言机模型上。
2. **不声称超越线性/上下文可解族的深层表示学习下界**：定理 28.2 的 $\Omega(d\gamma^{-2})$ 与 $\Omega(d\delta^{-2p})$ 下界直接量化的是信息论与样本复杂度随参数维数 $d$ 的扩展，特征本身预先固定而不涉及特征表征学习的额外困难。
