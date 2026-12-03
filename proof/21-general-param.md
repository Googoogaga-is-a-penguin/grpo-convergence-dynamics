# 21. 一般参数化下的符号律、纯二值 $\{0,1\}$ RLVR 反学习与异策略线性 Softmax

> 本文件把 `proof/11`–`proof/16` 从“共享同一 tabular 分布 $\pi$ 与多值 reward”的理想化设定，直接推进到**一般参数化条件策略 $\pi_\theta(\cdot\mid q)$**（各 prompt 不再共享同一策略分布），并证明**纯二值 $\{0,1\}$ verifier** 在共享参数下同样可以产生开集反学习与少数 prompt 塌缩相变。
>
> **验证脚本**：[`experiments/r28_general_param.py`](../experiments/r28_general_param.py)（输出存 [`experiments/r28_general_param.out`](../experiments/r28_general_param.out)，exit 0）。所有数值与符号恒等式均由该脚本生成并验证。

---

## 21.1 定理 21.1（一般参数化与预条件符号律）

### 设定

设 $K$ 个 prompt $q\in\{1,\dots,K\}$，混合权重 $\mu\in\Delta_K^\circ$。每个 prompt $q$ 拥有**各自的**动作/轨迹空间 $\mathcal A_q$、有界奖励 $r_q:\mathcal A_q\to\mathbb R$ 以及平滑条件策略 $\pi_\theta(\cdot\mid q)$（由共享参数 $\theta\in\mathbb R^d$ 驱动；**不再要求**不同 $q$ 的分布相同）。记：
$$
J_q(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[r_q(a)],\qquad
\sigma_q(\theta):=\operatorname{sd}_{\pi_\theta(\cdot\mid q)}(r_q)>0,\qquad
J(\theta):=\sum_{q=1}^K \mu_q J_q(\theta).
$$
对每个 prompt 独立采样 $G\ge 2$ 条轨迹 $a_{q,1},\dots,a_{q,G}\stackrel{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid q)$，取群组中心化与 population 标准差归一化（$w_q=1/\sigma_q(\theta)$）：
$$
g_q := \frac{1}{G\,\sigma_q(\theta)}\sum_{i=1}^G (R_{q,i}-\bar R_q)\,\nabla_\theta\log\pi_\theta(a_{q,i}\mid q),\qquad
g := \sum_{q=1}^K \mu_q g_q,\qquad \kappa_G := 1-\frac{1}{G}.
$$
设 $P(\theta)\in\mathbb R^{d\times d}$ 为任意对称半正定（PSD）预条件矩阵（如欧氏 SGD $P=I_d$、自然策略梯度 $P=F(\theta)^\dagger$ 或对角 Adam 矩阵），记内积 $\langle x,y\rangle_P := x^\top P(\theta) y$ 与范数 $\|x\|_P := \sqrt{x^\top P(\theta) x}$。

### 陈述

定义单位化（$\sigma_q$-归一化）的 prompt 梯度与 $P$-Gram 矩阵：
$$
u_q(\theta):=\frac{\nabla_\theta J_q(\theta)}{\sigma_q(\theta)},\qquad
M^P_{qr}(\theta):=\langle u_q(\theta),u_r(\theta)\rangle_P,\qquad
m_q(\theta):=M^P_{qq}(\theta)=\|u_q(\theta)\|_P^2>0.
$$
则沿预条件期望流 $\dot\theta = P(\theta)\mathbb E[g\mid\theta]$：

1. **精确漂移与二次型符号律**：
   $$
   \mathbb E[g_q\mid\theta] = \kappa_G\,\frac{\nabla_\theta J_q(\theta)}{\sigma_q(\theta)} = \kappa_G\,u_q(\theta),\qquad
   \dot J = \langle \nabla_\theta J(\theta), P(\theta)\mathbb E[g\mid\theta]\rangle = \kappa_G\,\mu^\top D_{\sigma(\theta)} M^P(\theta)\,\mu.
   $$
2. **(i) 等尺度安全**：若 $\sigma_q(\theta)\equiv\sigma$，则 $\dot J = \frac{\sigma}{\kappa_G}\|\mathbb E[g\mid\theta]\|_P^2 \ge 0$。
3. **(ii) $K=2$ 精确阈值**：记 $A_q:=\mu_q\sigma_q\sqrt{m_q}$，则 $\dot J<0$ 当且仅当 $(\mu_1\sqrt{m_1}-\mu_2\sqrt{m_2})(\mu_1\sigma_1\sqrt{m_1}-\mu_2\sigma_2\sqrt{m_2})<0$ 且
   $$
   M^P_{12}(\theta) < -T^P,\qquad T^P := \frac{\mu_1^2\sigma_1 m_1 + \mu_2^2\sigma_2 m_2}{\mu_1\mu_2(\sigma_1+\sigma_2)} \in \bigl(0,\sqrt{m_1 m_2}\bigr).
   $$
4. **(iii) 尺度无关的 PSD 安全锥**：定义 $P$-度量下的 **prompt 梯度余弦矩阵**
   $$
   \hat M^P_{qr}(\theta) := \frac{\langle \nabla_\theta J_q(\theta), \nabla_\theta J_r(\theta)\rangle_P}{\|\nabla_\theta J_q(\theta)\|_P\,\|\nabla_\theta J_r(\theta)\|_P}
   = \frac{M^P_{qr}(\theta)}{\sqrt{m_q(\theta)m_r(\theta)}}
   $$
   （注意 $\hat M^P$ 完全独立于 $\sigma_q$ 与 $m_q$，只由梯度的几何夹角决定）。令 $\kappa(\theta):=\sigma_{\max}(\theta)/\sigma_{\min}(\theta)$、$\xi_q:=\frac12\log\sigma_q$、$\bar\xi:=\frac12(\xi_{\max}+\xi_{\min})$、$t_q:=\tanh(\xi_q-\bar\xi)$、$D_t:=\operatorname{diag}(t_q)$（$\|D_t\|_\infty=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$）。则对称化矩阵 $S^P:=\frac12(D_\sigma M^P + M^P D_\sigma)$ 满足精确合同等价：
   $$
   S^P(\theta)\succeq 0 \;\Longleftrightarrow\; \frac12\bigl(D_\sigma \hat M^P + \hat M^P D_\sigma\bigr)\succeq 0 \;\Longleftrightarrow\; \hat M^P(\theta) - D_t \hat M^P(\theta) D_t \succeq 0.
   $$
   从而一切 $\mu\in\Delta_K^\circ$ 上都安全（$\dot J\ge 0$）的谱/Gershgorin 充分条件（如 $\|\hat M^P - I_K\|_2 \le \frac{2\sqrt\kappa}{\kappa+1}$）**仅依赖 prompt 梯度余弦矩阵 $\hat M^P$ 与尺度比 $\kappa$**，逐字迁移到任意神经网络或 LLM 参数化。

### 证明

1. **漂移恒等式**：令 $\bar R_{-i}:=\frac{1}{G-1}\sum_{j\ne i}R_{q,j}$，则 $R_{q,i}-\bar R_q = (1-\frac1G)(R_{q,i}-\bar R_{-i})$。由于样本 i.i.d. 且 $\mathbb E[\nabla_\theta\log\pi_\theta(a_{q,i}\mid q)\mid\theta]=0$，条件于 $\{a_{q,j}\}_{j\ne i}$ 后 $\bar R_{-i}\mathbb E[\nabla_\theta\log\pi_\theta(a_{q,i}\mid q)]=0$，而 $\mathbb E[R_{q,i}\nabla_\theta\log\pi_\theta(a_{q,i}\mid q)] = \nabla_\theta J_q(\theta)$（score-function 恒等式）。对 $i=1,\dots,G$ 平均并乘 $1/\sigma_q$ 即得 $\mathbb E[g_q\mid\theta] = \kappa_G u_q$。
2. **二次型与 (i)–(ii)**：$\nabla_\theta J = \sum_q \mu_q \sigma_q u_q$ 与 $P\mathbb E[g\mid\theta] = \kappa_G \sum_r \mu_r P u_r$ 做内积直接给出 $\kappa_G \mu^\top D_\sigma M^P \mu$。(i) 即刻得自 $M^P\succeq 0$；(ii) 对 $K=2$ 利用 $|M^P_{12}|\le\sqrt{m_1 m_2}$ 配方：$\mu_1^2\sigma_1 m_1 + \mu_2^2\sigma_2 m_2 - \mu_1\mu_2(\sigma_1+\sigma_2)\sqrt{m_1 m_2} = (\mu_1\sqrt{m_1}-\mu_2\sqrt{m_2})(\mu_1\sigma_1\sqrt{m_1}-\mu_2\sigma_2\sqrt{m_2})/\text{（正因子）}$ 的符号条件，以及线性函数在 $M^P_{12}=-T^P$ 处变号。
3. **(iii) 合同等价**：令 $D_m:=\operatorname{diag}(\sqrt{m_q})\succ 0$，则 $M^P = D_m \hat M^P D_m$。因对角矩阵 $D_m$ 与 $D_\sigma$ 可交换，
   $$
   S^P = D_m \cdot \frac{1}{2}\bigl(D_\sigma \hat M^P + \hat M^P D_\sigma\bigr) \cdot D_m.
   $$
   故 $S^P\succeq 0 \iff \frac12(D_\sigma \hat M^P + \hat M^P D_\sigma)\succeq 0$。再利用恒等式 $\frac{\sigma_q+\sigma_r}{2} = e^{2\bar\xi}\cosh(\xi_q-\bar\xi)\cosh(\xi_r-\bar\xi)(1-t_q t_r)$，即得 $\frac12(D_\sigma \hat M^P + \hat M^P D_\sigma) = C(\hat M^P - D_t \hat M^P D_t)C$，其中 $C=\operatorname{diag}(e^{\bar\xi}\cosh(\xi_q-\bar\xi))\succ 0$。$\square$

> **机器核验（`r28_general_param.py` §S1）**：`sympy` 符号恒等式残差 $=0$；200 组 $d=5, K=4$、异动作数 $|A_q|\in\{2,3,4\}$、非单位 PSD 矩阵 $P$ 随机检验最大误差 $1.776\times 10^{-15}$；1000 组随机实例验证 $S^P\succeq 0 \iff \hat M^P - D_t\hat M^P D_t\succeq 0$ **1000/1000 吻合**。

---

## 21.2 定理 21.2（纯二值 $\{0,1\}$ Verifier RLVR 的反学习与少数 Prompt 塌缩相变）

在共享同一 tabular 分布 $\pi$ 时，纯二值 $\{0,1\}$ 奖励在 $K=2$ 下所有有意义的池具有相同的 $\sigma_q=\sqrt{p(1-p)}$，无法产生尺度异质；但在**共享参数化** $\pi_\theta(\cdot\mid q)$ 下，不同 prompt 的固有难度偏置 $b_q$ 天然导致不同的成功率 $p_q(\theta)$，从而内生出异质的奖励标准差 $\sigma_q(\theta)=\sqrt{p_q(\theta)(1-p_q(\theta))}$！

### 设定（共享特征 Logistic 二值 RLVR）

设 $K$ 个二值奖励 prompt（$\mathcal A_q=\{0,1\}$，$r_q(a)=a\in\{0,1\}$），策略为
$$
\pi_\theta(1\mid q) = p_q(\theta) := \sigma_{\rm log}\bigl(\langle\theta,\phi_q\rangle + b_q\bigr),\qquad \sigma_{\rm log}(z)=\frac{1}{1+e^{-z}},
$$
其中 $\phi_q\in\mathbb R^d$ 为 prompt 特征向量，$b_q\in\mathbb R$ 为难度偏置。此时 $J_q(\theta)=p_q(\theta)$，$\sigma_q(\theta)=\sqrt{p_q(\theta)(1-p_q(\theta))}$，$\nabla_\theta J_q = \sigma_q^2 \phi_q$。

### 陈述

1. **(a) 精确代理目标与符号律**：$u_q(\theta)=\sigma_q(\theta)\phi_q$，且 population-std GRPO 的期望流精确是一个保守梯度场：
   $$
   \mathbb E[g(\theta)] = \kappa_G\,\nabla_\theta \tilde J(\theta),\qquad \tilde J(\theta):=\sum_{q=1}^K \mu_q \cdot 2\arcsin\sqrt{p_q(\theta)},
   $$
   而其与真实准确率目标 $J(\theta)=\sum_q\mu_q p_q(\theta)$ 的进展内积为
   $$
   Q(\theta) = \langle \nabla_\theta J(\theta), \mathbb E[g(\theta)]\rangle = \kappa_G\,\tilde\mu(\theta)^\top D_{\sigma(\theta)} G_\phi \tilde\mu(\theta),\qquad \tilde\mu_q:=\mu_q\sigma_q,\quad (G_\phi)_{qr}:=\langle\phi_q,\phi_r\rangle.
   $$
2. **(b) $K=2, d=1$ 精确相变与指数级少数 Prompt 塌缩**：取 $\phi_1=+1, \phi_2=-1, b_1=0, b_2=b>0$（两个能力存在固有权衡的任务/模板，prompt 2 在 $\theta=0$ 处更容易），故 $p_1(\theta)=\sigma_{\rm log}(\theta)$、$p_2(\theta)=\sigma_{\rm log}(b-\theta)$，标准差比值
   $$
   \gamma(\theta):=\frac{\sigma_1(\theta)}{\sigma_2(\theta)}=\frac{\cosh\bigl((b-\theta)/2\bigr)}{\cosh(\theta/2)}
   $$
   满足 $\frac{\mathrm d}{\mathrm d\theta}\log\gamma(\theta)=-\frac{\sinh(b/2)}{2\cosh((b-\theta)/2)\cosh(\theta/2)}<0$（严格递减），极限为 $\gamma(-\infty)=e^{b/2}$ 与 $\gamma(+\infty)=e^{-b/2}$。于是：
   - 真实策略梯度 $J'(\theta)=\sigma_2^2(\mu_1\gamma(\theta)^2-\mu_2)$ 存在唯一有限内点全局极大 $\theta^\star_J\in\mathbb R$（两 prompt 均保持正准确率）**当且仅当** $e^{-b} < \frac{\mu_2}{\mu_1} < e^b$；
   - Population-std GRPO $\tilde J'(\theta)=\sigma_2(\mu_1\gamma(\theta)-\mu_2)$ 存在有限极大值点 $\theta^\star_{\rm GRPO}\in\mathbb R$ **当且仅当** $e^{-b/2} < \frac{\mu_2}{\mu_1} < e^{b/2}$；
   - **【指数塌缩带】** 当混合比例落在非空开带 $e^{-b} < \frac{\mu_2}{\mu_1} \le e^{-b/2}$ 内时：
     1. 真实目标存在严格更优的内点全局最优 $J(\theta^\star_J) > \mu_1$，且 $p_1(\theta^\star_J), p_2(\theta^\star_J)>0$；
     2. 然而对**一切** $\theta\in\mathbb R$ 均有 $\tilde J'(\theta) > 0$，因此 population-std GRPO ODE $\dot\theta=\kappa_G \tilde J'(\theta)$ 驱动 $\theta(t)\to +\infty$，把少数 prompt 2 的准确率彻底压垮（$p_2(\theta(t))\to 0$），最终只收敛到次优边界值 $\lim_{t\to\infty}J(\theta(t))=\mu_1 < J(\theta^\star_J)$；
     3. 特别地，从 $\theta(0)\ge\theta^\star_J$（包括真实最优解 $\theta^\star_J$ 附近）出发的**整条**轨迹上恒有 $Q(\theta(t))<0$，真实平均准确率 $J(\theta(t))$ 沿整条流**严格单调下降**！
   - **【内点错位带】** 当 $e^{-b/2}<\frac{\mu_2}{\mu_1}<1$ 时，$\theta^\star_J < \theta^\star_{\rm GRPO}<\infty$，在开区间 $(\theta^\star_J,\theta^\star_{\rm GRPO})$ 上 $Q(\theta)<0$，GRPO 从中任意初值出发均使 $J$ 严格下降到次优均衡 $J(\theta^\star_{\rm GRPO})<J(\theta^\star_J)$。
3. **(c) 有限 $G$ 样本 std 对比（诚实定量说明）**：对二值 $\{0,1\}$ 奖励与样本 std $s_q$（退化组取 $0$），精确期望流为
   $$
   \mathbb E\bigl[g_q^{(S)}\bigr] = \mathbb E_{M\sim\mathrm{Bin}(G,p_q)}\!\left[\sqrt{\frac{M}{G}\Bigl(1-\frac{M}{G}\Bigr)}\right]\phi_q.
   $$
   与 population std 不同的是，当 $p_q\to 0$ 时 $\mathbb E[\sqrt{\hat p_q(1-\hat p_q)}]\sim\sqrt{G-1}\,p_q$（对 $p_q$ 呈线性而非 $\sqrt{p_q}$），因此有限 $G$ 下 $p\to 0$ 时的比值极限回到 $e^{-b}$，使样本 std 的不动点 $\theta^\star_{\rm GRPO,S}(G)$ 在有限 $G$ 时仍保持有限（不会漂到 $+\infty$）；**然而**只要 $G$ 处于典型 RLVR 尺度（如 $G=8,16,32,64$），$\theta^\star_{\rm GRPO,S}(G)$ 依然大幅越过 $\theta^\star_J$，在区间 $(\theta^\star_J, \theta^\star_{\rm GRPO,S}(G))$ 上造成 $Q<0$ 的反学习与显著的少数 prompt 性能恶化（且 $G\to\infty$ 时逼近全塌缩）。
4. **(d) $K\ge 3, d\ge 2$ 纯二值 $\{0,1\}$ 开集反学习**：即使在全局原点 $\theta=0$ 处，纯二值 logistic 模型在等角特征下也存在开集反学习。取 $d=2, K=3$，$\phi_1=(1,0),\ \phi_2=(-\frac12,\frac{\sqrt3}{2}),\ \phi_3=(-\frac12,-\frac{\sqrt3}{2})$，$b=(6,6,0)$，$\mu=(0.61,0.366,0.024)$，$G=8$，则
   $$
   Q(0) = -4.6566\times 10^{-5} < 0,\qquad \cos\bigl(\nabla J(0), \mathbb E[g(0)]\bigr) = -0.684285\quad(\angle = 133.18^\circ),
   $$
   且在一个非空开邻域内 $Q<0$ 严格成立，GRPO 单步即导致总体准确率 $J$ 严格下降。

### 证明要点

(a) 由 $\frac{\mathrm d}{\mathrm dz}(2\arcsin\sqrt{\sigma_{\rm log}(z)}) = \frac{\sigma_{\rm log}'(z)}{\sqrt{\sigma_{\rm log}(z)(1-\sigma_{\rm log}(z))}} = \sigma_q(\theta)$ 与链式法则直接得 $\nabla_\theta\tilde J = \sum_q \mu_q \sigma_q \phi_q = \sum_q \mu_q u_q$，代入定理 21.1 即得 $Q$ 的二次型。
(b) 利用 $\sigma_{\rm log}'(z) = \frac{1}{4\cosh^2(z/2)}$ 知 $\sigma_1=\frac{1}{2\cosh(\theta/2)}$、$\sigma_2=\frac{1}{2\cosh((b-\theta)/2)}$，故 $\gamma(\theta)=\frac{\cosh((b-\theta)/2)}{\cosh(\theta/2)}$，求对数导数用 $\sinh(u+v)=\sinh u\cosh v+\cosh u\sinh v$ 得严格负性。由此 $\gamma(\theta)^2=\mu_2/\mu_1$ 有唯一根 $\iff e^{-b}<\mu_2/\mu_1<e^b$，而 $\gamma(\theta)>\mu_2/\mu_1$ 处处成立 $\iff \mu_2/\mu_1\le e^{-b/2}$。在指数塌缩带内，对 $\theta\ge\theta^\star_J$ 有 $J'(\theta)<0$ 且 $\tilde J'(\theta)>0$，故 $Q=\kappa_G J'\tilde J'<0$ 沿整条流保持，且 $p_2(\theta(t))=\sigma_{\rm log}(b-\theta(t))\to 0$。
(c)–(d) 直接计算与二项和展开。$\square$

> **机器核验（`r28_general_param.py` §S2–§S3）**：
> - `sympy` 对 $\frac{\mathrm d}{\mathrm d\theta}\log\gamma(\theta)$ 的解析式验证残差 $=0$。
> - **Case A**（$b=4,\ \mu=(0.9,0.1)$，$\mu_2/\mu_1=1/9\in(0.018316,0.135335]$）：$\theta^\star_J=3.573337$，$J^\star=0.935941$（$p_2^\star=0.605077$）；从 $\theta(0)=\theta^\star_J$ 积分 GRPO ODE 至 $t=4000$，得 $\theta=11.4378$、$p_2=0.000588$、$J$ 严格单调降至 $0.900049$。有限 $G$ sample-std 精确不动点：$G=8$ 时 $\theta^\star_S=3.87133$（$p_2=0.5321$）；$G=16$ 时 $\theta^\star_S=4.19957$（$p_2=0.4503,\ \Delta J=0.00422$）；$G=64$ 时 $\theta^\star_S=4.94747$（$p_2=0.2794,\ \Delta J=0.01435$）。
> - **Case B**（$b=6,\ \mu=(0.96,0.04)$）：$\theta^\star_J=4.858402,\ J^\star=0.982924$（$p_2^\star=0.757973$），GRPO ODE 降至 $0.960135$（$p_2=0.003578$）。
> - **$K=3, d=2$ 纯二值实例**：$Q(0)=-4.6566\times 10^{-5}$，$\angle = 133.18^\circ$；在 500 组 $|\delta\theta|_\infty\le 0.02, |\delta b|_\infty\le 0.02, |\delta\mu|_\infty\le 0.002$ 随机扰动下 $\max Q = -4.4333\times 10^{-5} < 0$；Euler 前向 20 步后 $J$ 从 $0.985587$ 降至 $0.985540$。

---

## 21.3 定理 21.3（异策略多动作线性 Softmax 的非保守性与反学习）

当动作数 $|\mathcal A_q|\ge 3$ 且奖励为多级/rubric 向量时，即使 prompt 各自拥有**互不相同**的条件分布 $\pi_\theta(\cdot\mid q)$，一般参数化不仅保留开集反学习，而且不再具有纯二值情形的代理势函数 $\tilde J$。

### 设定与陈述

设 $K=3,\ |\mathcal A_q|=3$，参数空间 $\theta\in\mathbb R^4$，条件策略为线性 softmax：
$$
\pi_\theta(a\mid q) = \frac{\exp(\langle\theta,\psi(q,a)\rangle + b_{q,a})}{\sum_{a'}\exp(\langle\theta,\psi(q,a')\rangle + b_{q,a'})},
$$
其中 $\psi(q,a)=e_a + 0.2(q-1)(a-1)e_4\in\mathbb R^4$（$q,a\in\{0,1,2\}$，$e_4$ 为第 4 个 prompt 耦合基向量），且各 prompt 偏置 $b_{q,\cdot}$ 互异：$b_0=(0,0.25,-0.25)$、$b_1=(-0.20,0,0.20)$、$b_2=(0.15,-0.30,0.15)$。取 $120^\circ$ 尺度奖励 $r_q$（标准差尺度 $(3,3,30)$）、$\mu=(0.5,0.3,0.2)$、$G=3$。则：

1. **互异策略分布**：在 $\theta=0$ 处三条 prompt 策略两两 $\ell_2$ 距离分别达 $0.1821,\ 0.2233,\ 0.1420>0$；
2. **非保守性**：与定理 21.2(a) 的纯二值情况不同，期望向量场 $F(\theta):=\mathbb E[g\mid\theta]$ 在一般多动作下满足 $\mathrm d\beta=\sum_q\mu_q\mathrm d(\sigma_q^{-1})\wedge\mathrm dJ_q\ne 0$，在此实例中 $\|DF(0)-DF(0)^\top\|_F = 0.090651 > 0$，即 $F$ **不是**任何标量代理目标的梯度场；
3. **开集反学习与轨迹塌缩**：$Q(0)=-0.147632<0$（$\cos=-0.358062,\ \angle=110.98^\circ$）；沿 GRPO ODE 积分至 $t=100$，总回报从 $J(0)=-0.250636$ **大幅下降至 $J_{\rm GRPO}=-5.291680$**（三条策略全部塌缩至各自最差动作 $a=0$：$\pi_q(0)>0.982$），而真实策略梯度从同一初值上升至 $J_{\rm PG}=+6.242535$。

### 证明要点

(1) 直接计算 $\pi_0(\cdot\mid q)=\operatorname{softmax}(b_{q,\cdot})$ 的欧氏距离。
(2) 由定理 21.1，$F(\theta)=\kappa_G\sum_q\mu_q \sigma_q(\theta)^{-1}\nabla_\theta J_q(\theta)$；其外微分 $\mathrm d\beta = \sum_q\mu_q\,\mathrm d(\sigma_q^{-1})\wedge\mathrm dJ_q$ 对应 Jacobian 的反对称部分 $DF - DF^\top$，在 $\nabla\sigma_q\not\parallel\nabla J_q$ 时非零（`r28` §S4 有限差分直接验证 $\|DF(0)-DF(0)^\top\|_F = 0.090651$）。
(3) RK4 数值积分验证轨迹单调向次优解塌缩，完成全例证。$\square$
