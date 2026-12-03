# 24. 函数逼近下的三分定理、有效秩余维与样本 Std 迁移

> 本文件将 [`proof/11-sign-law.md`](11-sign-law.md) 的**动力学三分（定理 11.4）与零漂移余维（注 1.5″）**，以及 [`proof/15-sample-bias.md`](15-sample-bias.md) 的**全部样本 std 迁移定理（逐路径恒等式、有限 $G$ 三项偏置展开、$G=3$ 反转证书、群等变符号迁移）**，从共享 tabular softmax 完整推广到**任意平滑条件参数化策略 $\pi_\theta(\cdot\mid q)$（$\theta\in\mathbb R^d$）与一般 PSD 预条件流**。
>
> **纯理论与可复核说明**：所有定理均给出完整解析证明；文中每一个数值、有理证书与区间证书均由验证脚本 [`experiments/r31_fa_trichotomy_sample.py`](../experiments/r31_fa_trichotomy_sample.py) 的 stdout 逐字生成（存档于 [`experiments/r31_fa_trichotomy_sample.out`](../experiments/r31_fa_trichotomy_sample.out)，exit 0）。

---

## 24.0 记号与一般设定

沿用 [`proof/21-general-param.md`](21-general-param.md) §21.1 的记号。设 $K$ 个 prompt $q\in\{1,\dots,K\}$，混合权重 $\mu\in\Delta_K^\circ$；每个 prompt 具有各自的动作/序列空间 $\mathcal A_q$、有界奖励 $r_q:\mathcal A_q\to\mathbb R$、以及平滑条件策略 $\pi_\theta(\cdot\mid q)$（$\theta\in\mathbb R^d$）。记
$$
J_q(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[r_q(a)],\qquad
x_q(a;\theta):=r_q(a)-J_q(\theta),\qquad
\sigma_q(\theta):=\operatorname{sd}_{\pi_\theta(\cdot\mid q)}(r_q)>0,
$$
$$
S_q(a;\theta):=\nabla_\theta\log\pi_\theta(a\mid q),\qquad
F_q(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}\bigl[S_q(a;\theta)S_q(a;\theta)^\top\bigr],\qquad
u_q(\theta):=\frac{\nabla_\theta J_q(\theta)}{\sigma_q(\theta)}.
$$
对混合目标 $J(\theta):=\sum_{q=1}^K\mu_q J_q(\theta)$ 与对称半正定（PSD）预条件矩阵 $P(\theta)\in\mathbb S_+^d$，记 $\langle x,y\rangle_P:=x^\top P(\theta) y$、$\|x\|_P:=\sqrt{x^\top P(\theta)x}$、$\kappa_G:=1-\frac1G$（$G\ge 2$）、$M_{qr}^P(\theta):=\langle u_q(\theta),u_r(\theta)\rangle_P$。Population std 下的期望 drift 与进展二次型为（定理 21.1）：
$$
F(\theta):=\mathbb E\bigl[g^{(P)}\mid\theta\bigr]=\kappa_G\sum_{q=1}^K\mu_q u_q(\theta),\qquad
Q^P(\theta):=\langle\nabla_\theta J(\theta),F(\theta)\rangle_P=\kappa_G\,\mu^\top D_{\sigma(\theta)}M^P(\theta)\,\mu.
$$
相应地，样本 std 估计量（$\delta\ge 0$）取群组独立采样 $a_{q,1},\dots,a_{q,G}\stackrel{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid q)$，记 $R_{q,i}:=r_q(a_{q,i})$、$\bar R_q:=\frac1G\sum_{i=1}^G R_{q,i}$、$s_q^2:=\frac1G\sum_{i=1}^G(R_{q,i}-\bar R_q)^2$，权重 $w_q=1/(s_q+\delta)$ 或 $1/\sqrt{s_q^2+\delta^2}$（退化组 $s_q=0$ 时 $\hat g_q^{(S)}:=0$）：
$$
g_q^{(S)}:=\frac{w_q}{G}\sum_{i=1}^G (R_{q,i}-\bar R_q)\,S_q(a_{q,i};\theta),\qquad
g^{(S)}:=\sum_{q=1}^K\mu_q g_q^{(S)}.
$$

---

## 24.1 定理 24.1（函数逼近三分定理、梯度支配升级与有效秩余维律）

**定理 24.1.** 在上述平滑函数逼近设定下，记 $J^\star:=\sup_{\theta\in\mathbb R^d}J(\theta)<\infty$，考虑预条件期望流 $\dot\theta = P(\theta)F(\theta)$ 及离散步 $\theta_{n+1}=\theta_n+\eta P(\theta_n)F(\theta_n)$。

1. **(a) 正支（梯度相关收敛与梯度支配升级）.** 设 $Q^P(\theta)\ge c\,\|\nabla_\theta J(\theta)\|_P^2$（$c>0$）在整条轨迹（或 $\mathbb R^d$）上成立：
   - **(i) 连续时间**：$J(\theta(t))$ 单调不减，且
     $$
     \int_0^\infty\|\nabla_\theta J(\theta(t))\|_P^2\,\mathrm dt \le \frac{J^\star - J(\theta(0))}{c} < \infty.
     $$
     若 $\theta\mapsto \|\nabla_\theta J(\theta)\|_P^2$ 沿轨迹一致连续（例如轨迹有界、或 $\nabla^2 J, \nabla P, PF$ 一致有界），则由 Barbalat 引理得 $\lim_{t\to\infty}\|\nabla_\theta J(\theta(t))\|_P = 0$。
   - **(ii) 离散两项界**：设 $J$ 在欧氏范数下 $L$-光滑，且沿着前 $N$ 步有 $\|P(\theta_n)F(\theta_n)\|_2\le \bar B$。则对任意 $\eta>0$，
     $$
     \min_{0\le n<N}\|\nabla_\theta J(\theta_n)\|_P^2 \le \frac{J^\star - J(\theta_0)}{c\,N\eta} + \frac{\eta L \bar B^2}{2c}.
     $$
     若进一步存在 $C>0$ 使 $\|P(\theta)F(\theta)\|_2\le C\|\nabla_\theta J(\theta)\|_P$（等尺度 $\sigma_q\equiv\sigma$ 且 $P$ 谱有界时自动成立）且 $\eta<\frac{2c}{LC^2}$，则噪音地板并入主项：$\min_{0\le n<N}\|\nabla_\theta J(\theta_n)\|_P^2 \le \frac{J^\star - J(\theta_0)}{(c-\frac12\eta LC^2)N\eta}$。
   - **(iii) 函数逼近梯度支配升级**：若存在逼近误差上界 $\varepsilon_{\rm approx}\ge 0$、常数 $\mu_{\rm gd}>0$ 与指数 $\alpha\in[\frac12, 1]$ 使沿轨迹满足一般 PL / 梯度支配条件
     $$
     \|\nabla_\theta J(\theta)\|_P \ge \mu_{\rm gd}\bigl(J^\star - J(\theta) - \varepsilon_{\rm approx}\bigr)_+^\alpha,
     $$
     记 $\Delta(t):=\bigl(J^\star - J(\theta(t)) - \varepsilon_{\rm approx}\bigr)_+$。则连续流满足：
     $$
     \Delta(t) \le \begin{cases}
     \Delta(0)\,\exp\bigl(-c\,\mu_{\rm gd}^2\,t\bigr), & \alpha = \frac12,\\[6pt]
     \Bigl(\Delta(0)^{1-2\alpha} + (2\alpha-1)\,c\,\mu_{\rm gd}^2\,t\Bigr)^{-\frac{1}{2\alpha-1}}, & \alpha\in\bigl(\frac12, 1\bigr],
     \end{cases}
     $$
     特别地 $\alpha=1$（标准 softmax 边界特征指数）给出 $\Delta(t)=O(t^{-1})$（而真实样本效率受下一章边界 $\sqrt\varepsilon$ 奇异性控制时提升为 $t^{-2}$）；在离散两项界下则有
     $$
     \min_{0\le n<N}\bigl(J^\star - J(\theta_n)\bigr) \le \varepsilon_{\rm approx} + \mu_{\rm gd}^{-1/\alpha}\left(\frac{J^\star - J(\theta_0)}{c\,N\eta} + \frac{\eta L \bar B^2}{2c}\right)^{\frac{1}{2\alpha}}.
     $$

2. **(b) 负支（开集反学习）.** 若在 $\theta_0$ 处 $Q^P(\theta_0)<0$，则由连续性存在开邻域 $U\ni\theta_0$ 使 $\dot J(\theta)=Q^P(\theta)<0$ 于 $U$；离散随机更新满足 $\mathbb E[J(\theta_{n+1})-J(\theta_n)\mid\theta_n]=\eta Q^P(\theta_n)+O(\eta^2)<0$。

3. **(c) 零支与有效秩余维律（Effective-Rank Codimension）.**
   - **(i) 零进步非停滞**：$Q^P(\theta)=0$ 仅意味着该瞬时 $\dot J=0$，而精确停滞等价于 $P(\theta)F(\theta)=0$（对严格正定 $P\succ 0$ 等价于 $0\in\operatorname{conv}\{u_q(\theta)\}\subset\mathbb R^d$）；一般函数逼近下完全可能出现 $Q^P(\theta)=0$ 但 $F(\theta)\ne 0$ 且 $\nabla J(\theta)\ne 0$。
   - **(ii) 有效秩余维**：记特征梯度矩阵 $U(\theta):=[u_1(\theta),\dots,u_K(\theta)]\in\mathbb R^{d\times K}$，其有效秩为 $r_{\rm eff}(\theta):=\operatorname{rank}(U(\theta))\le\min(K,d)$，子空间 $\mathcal V(\theta):=\operatorname{span}\{u_1(\theta),\dots,u_K(\theta)\}\subseteq\mathbb R^d$。对 $P\succ 0$，精确零 drift 条件 $0\in\operatorname{conv}\{u_q\}$ 对应满足 $\sum_{q=1}^K\mu_q u_q=0$ 的 $\mu\in\Delta_K$：
     - **过参数化情形（$K \le r_{\rm eff}$，典型于大模型参数维数 $d\gg K$ 且 prompt 梯度线性无关）**：$U(\theta)$ 列满秩（$\ker U=\{0\}$），若放宽线性无关为存在 $0\in\operatorname{conv}\{u_q\}$ 则需 $r_{\rm eff}\le K-1$；因此把 $U\in\mathbb R^{d\times K}$ 作为扰动参数时，集合 $\{U\in\mathbb R^{d\times K}: \exists\mu\in\Delta_K^\circ,\ U\mu=0\}$ 的**实余维**为
       $$
       \operatorname{codim}_{\mathbb R^{d\times K}} = \max\{0,\ d - (K - 1)\} = d - K + 1 \ge 1\qquad(K \le d),
       $$
       即精确零 drift 在参数与特征扰动下是**薄集（余维 $\ge 1$）**——但注意 $Q^P<0$ 依然在非空开集上成立（只要 $\hat M^P$ 含负非对角元且 $\kappa$ 超过定理 21.1(iii) 阈值）！
     - **瓶颈/子空间情形（$K \ge r_{\rm eff}+1$，如固定秩 $r_{\rm eff}<K$ 的 LoRA/线性特征子空间 $\mathcal V$，推广 tabular 临界条件 $K\ge |A|$）**：当特征被限制在固定 $r_{\rm eff}$ 维子空间 $\mathcal V$ 内且 $K\ge r_{\rm eff}+1$ 时，条件 $0\in\operatorname{int}_{\mathcal V}\operatorname{conv}\{u_q\}$ 在 $\mathcal V^K$ 中是**开条件**（对子空间内小扰动与 $\mu$ 扰动均稳健）；特别地，当 $K\ge d+1$ 时该条件在整个 $\mathbb R^{d\times K}$ 中为**开集**。

### 证明

**(a)** 由定理 21.1，$\frac{\mathrm d}{\mathrm dt}J(\theta(t))=Q^P(\theta(t))\ge c\|\nabla J(\theta(t))\|_P^2$，从 $0$ 到 $T$ 积分并令 $T\to\infty$ 得积分界；结合一致连续性由 Barbalat 引理得 $\|\nabla J(\theta(t))\|_P\to 0$。离散情况由 $L$-光滑下降引理：$J(\theta_{n+1})-J(\theta_n)\ge\eta\langle\nabla J(\theta_n),P_nF_n\rangle-\frac{L\eta^2}{2}\|P_nF_n\|_2^2\ge c\eta\|\nabla J(\theta_n)\|_P^2-\frac12 L\eta^2\bar B^2$，对 $n=0,\dots,N-1$ 求和除以 $cN\eta$ 即得两项界；当 $\|P_nF_n\|_2\le C\|\nabla J(\theta_n)\|_P$ 时将第二项直接并入第一项系数 $(c-\frac12\eta LC^2)$。对 (iii)：当 $\Delta(t)>0$ 时，$\dot\Delta=-\dot J\le -c\|\nabla J\|_P^2\le -c\mu_{\rm gd}^2\Delta^{2\alpha}$；当 $\alpha=\frac12$ 时 Grönwall 得指数衰减；当 $\alpha\in(\frac12,1]$ 时 $\frac{\mathrm d}{\mathrm dt}(\Delta^{1-2\alpha})=(2\alpha-1)\Delta^{-2\alpha}(-\dot\Delta)\ge (2\alpha-1)c\mu_{\rm gd}^2$，积分即得多项式率；离散情形将梯度支配不等式直接代入 (ii) 的最小平方梯度界即得。

**(b)** 由 $P, \nabla J, F$ 的连续性直接得开邻域，随机展开由泰勒定理与有界二阶矩得。

**(c)** 对固定非零 $\mu\in\Delta_K^\circ$，线性映射 $U\mapsto U\mu\in\mathbb R^d$ 满射到 $\mathbb R^d$（约束维数 $d$），而 $\mu$ 自身在 $\Delta_K^\circ$ 中有 $K-1$ 个自由度。因此存在 $\mu\in\Delta_K^\circ$ 使 $U\mu=0$ 对一般 $U\in\mathbb R^{d\times K}$ 施加 $d-(K-1)$ 条独立约束：当 $K\le d$ 时，$\operatorname{rank}(U)=K$ 的满秩开稠集上 $\ker U=\{0\}$，仅当 $U$ 降秩至 $\le K-1$ 且零向量落入凸包时才可能 $U\mu=0$，其代数余维为 $d-K+1\ge 1$；当特征局限于固定 $r_{\rm eff}$ 维子空间 $\mathcal V$ 且 $K\ge r_{\rm eff}+1$ 时，由 Steinitz / Carathéodory 定理的开性，一旦 $0\in\operatorname{int}_{\mathcal V}\operatorname{conv}\{u_q\}$，任取充分小扰动 $\tilde u_q\in\mathcal V$ 仍覆盖 $0$ 点的某邻域，故仍存在正重心坐标 $\tilde\mu\in\Delta_K^\circ$ 使 $\sum_q\tilde\mu_q\tilde u_q=0$。$\square$

> **机器核验（`r31_fa_trichotomy_sample.py` §S1）**：
> - **$Q^P=0$ 非停滞见证**：在 $d=4,K=3$ 异策略线性 softmax 上构造 $\mu=[0.415172,\,0.257586,\,0.327243]$，满足 $Q^P=-9.714\times 10^{-17}\approx 0$ 而 $\|F\|_2=0.107399>0$、$\|\nabla J\|_2=7.376174>0$。
> - **有效秩开性**：秩 2 瓶颈（$r_{\rm eff}=2<K=3\le d=4$）下 $200/200$ 次子空间扰动均保持 $0\in\operatorname{int}\operatorname{conv}\{u_q\}$。
> - **PL ($\alpha=\frac12$) 与两项界**：$\mu_{\rm gd}=0.3037$，$\min\|\nabla J\|^2=2.458\times 10^{-3}\le 2.122\times 10^{-1}$，$\min(J^\star-J)=2.792\times 10^{-3}\le 2.300$。

---

## 24.2 定理 24.2（函数逼近逐路径恒等式与 Fisher-相容非负性）

在 tabular 均匀策略下，[`proof/15`](15-sample-bias.md) 推论 15.2 证明了单 prompt 样本 std 估计量逐路径非负，但在非均匀 $\pi$ 下可取负值（命题 15.3）。下面的定理揭示了这一现象在一般函数逼近下的本质来源：**欧氏内积在非均匀或特征相关下偏离 Fisher 信息度量，而自然策略梯度（NPG）预条件 $P=F(\theta)^\dagger$ 精确恢复了一切 Score-相容奖励的逐路径非负性**。

**定理 24.2（FA 逐路径进展恒等式与 Fisher-相容性）. ** 固定单个 prompt（省去下标 $q$）与参数 $\theta\in\mathbb R^d$，记 Fisher 矩阵 $F(\theta):=\mathbb E_{\pi_\theta}[S(a)S(a)^\top]$、经验均值 $\bar X:=\frac1G\sum_{i=1}^G x(a_i)$，以及对任意定义于 $\mathcal A$ 上的函数 $f,h$ 的样本协方差与样本方差：
$$
\widehat{\operatorname{Cov}}_G(f,h):=\frac1G\sum_{i=1}^G\bigl(f(a_i)-\bar f_G\bigr)\bigl(h(a_i)-\bar h_G\bigr),\qquad
\widehat{\operatorname{Var}}_G(f):=\widehat{\operatorname{Cov}}_G(f,f).
$$
则对任意 $G\ge 2$、任意 $\delta\ge 0$、任意 $w\in\{1/(s+\delta),\ 1/\sqrt{s^2+\delta^2}\}$、任意 $P(\theta)\in\mathbb S_+^d$ 以及每一条采样路径 $(a_1,\dots,a_G)$：

1. **(a) 普适逐路径恒等式**：
   $$
   \langle g^{(S)}, \nabla_\theta J(\theta)\rangle_P = w\cdot\widehat{\operatorname{Cov}}_G\Bigl(x(\cdot),\ \bigl\langle S(\cdot;\theta),\,\nabla_\theta J(\theta)\bigr\rangle_P\Bigr).
   $$
2. **(b) $L^2_0(\pi_\theta)$ 正交分解与 NPG 逐路径非负性**：在 $L^2_0(\pi_\theta)$ 中将中心化奖励 $x$ 正交投影到 score 张成子空间 $\mathcal S_\theta:=\operatorname{span}\{S_1(\cdot;\theta),\dots,S_d(\cdot;\theta)\}$ 上：
   $$
   x(a) = x_\parallel(a) + x_\perp(a),\qquad x_\parallel(a):=\bigl\langle F(\theta)^\dagger\nabla_\theta J(\theta),\ S(a;\theta)\bigr\rangle,\qquad \mathbb E_{a\sim\pi_\theta}\bigl[x_\perp(a)S(a;\theta)\bigr]=0.
   $$
   取自然策略梯度（NPG）预条件 $P(\theta)=F(\theta)^\dagger$，则对每一条采样路径恒有
   $$
   \langle g^{(S)}, \nabla_\theta J(\theta)\rangle_{F(\theta)^\dagger} = w\,\widehat{\operatorname{Var}}_G(x_\parallel) + w\,\widehat{\operatorname{Cov}}_G(x_\parallel, x_\perp).
   $$
   特别地，若奖励是 **Score-相容 / 可实现的**（即 $x_\perp\equiv 0$，例如**任意**非均匀 tabular 策略，以及任意可实现线性 softmax 奖励 $r(a)=\langle\psi_{\rm true},\phi(a)\rangle+c$），则对**一切** $\theta\in\mathbb R^d$、**一切** $G\ge 2,\delta\ge 0$ 与**每一条**采样路径均有
   $$
   \langle g^{(S)}, \nabla_\theta J(\theta)\rangle_{F(\theta)^\dagger} = w\,s^2 \ge 0.
   $$
   （解释了 `proof/15` 推论 15.2：在 tabular softmax 下仅当 $\pi$ 均匀时才有 $F(\theta)\propto I-\frac{1}{|A|}\mathbf 1\mathbf 1^\top$，使欧氏度量与 $F^\dagger$ 在零和子空间上只差常数因子 $|A|$；非均匀或一般特征耦合下二者不再对齐。）
3. **(c) 精确有理数分离证书（`fractions.Fraction`）**：在非乘积整数特征线性 softmax（$A=4, d=2$，$\Phi=[(0,0),(2,0),(1,1),(2,1)]$，$\theta=(\log 2,\log 3)$，$\pi=(\frac1{23},\frac4{23},\frac6{23},\frac{12}{23})$，$G=2,\delta=0$）上：
   - **(i) 可实现奖励下欧氏为负而 NPG 严格为正**：取 $r=\Phi\psi_{\rm true}$、$\psi_{\rm true}=(1,-3)$、路径 $(0,3)$（$s=\frac12$），则精确成立
     $$
     \langle g^{(S)}, \nabla J\rangle_2 = -\frac{16}{529} < 0,\qquad \langle g^{(S)}, \nabla J\rangle_{F^\dagger} = \frac{1}{2} = s > 0;
     $$
   - **(ii) 不可实现奖励下连 NPG 亦可逐路径为负**：取 $r=(-4,5,4,-5)$（$x_\perp\ne 0$）、路径 $(0,1)$（$s=\frac92$），则精确成立
     $$
     \langle g^{(S)}, \nabla J\rangle_{F^\dagger} = -3 < 0.
     $$

### 证明

**(a)** 由 $R_i-\bar R = x_i-\bar X$ 与 $\sum_{i=1}^G(x_i-\bar X)=0$，
$$
\langle g^{(S)},\nabla J\rangle_P = \frac{w}{G}\sum_{i=1}^G(x_i-\bar X)\langle S(a_i),\nabla J\rangle_P = \frac{w}{G}\sum_{i=1}^G(x_i-\bar X)\bigl(\langle S(a_i),\nabla J\rangle_P - \overline{\langle S,\nabla J\rangle_P}\bigr) = w\,\widehat{\operatorname{Cov}}_G\bigl(x,\langle S,\nabla J\rangle_P\bigr).
$$
**(b)** 记 $\hat\psi:=F(\theta)^\dagger\nabla J(\theta)$。由 $\nabla J=\mathbb E_{\pi_\theta}[x(a)S(a)]\in\operatorname{im}(F(\theta))$，有 $F(\theta)\hat\psi=\nabla J$，故 $\mathbb E_{\pi_\theta}[x_\perp S] = \mathbb E[xS] - \mathbb E[SS^\top]\hat\psi = \nabla J - F(\theta)\hat\psi = 0$，正交性成立。令 $P=F(\theta)^\dagger$，则 $\langle S(a), \nabla J\rangle_{F^\dagger} = S(a)^\top F^\dagger \nabla J = S(a)^\top \hat\psi = x_\parallel(a)$。代入 (a) 并利用 $x=x_\parallel+x_\perp$ 的双线性性即得 $\langle g^{(S)},\nabla J\rangle_{F^\dagger} = w(\widehat{\operatorname{Var}}_G(x_\parallel)+\widehat{\operatorname{Cov}}_G(x_\parallel,x_\perp))$。当 $x_\perp\equiv 0$ 时 $\widehat{\operatorname{Var}}_G(x_\parallel)=\widehat{\operatorname{Var}}_G(x)=s^2\ge 0$。

**(c)** 在 $\theta=(\log 2,\log 3)$ 下，未归一化权重为 $2^{\phi_{a,1}}3^{\phi_{a,2}}=(1,4,6,12)$，总和 $23$，故 $\pi, S, F, F^{-1}, \nabla J$ 全为精确有理数；两条路径上的 $s^2$ 分别为 $1/4$ 与 $81/4$（皆为有理平方），直接代入有理算术即得证书。$\square$

> **机器核验（`r31_fa_trichotomy_sample.py` §S2）**：`sympy` 对 (a) 恒等式检验残差严格为 $0$；`fractions.Fraction` 穷举 $G\in\{2,3,4\}$ 全路径验证 (b) 分解残差严格为 $0$，并输出 (c)(i)-(ii) 有理证书。

---

## 24.3 定理 24.3（普适 FA 有限 $G$ 的 $O(1/G)$ 偏度旋转展开与二值 vs 多级二分法）

本节证明 `proof/15` 定理 15.6 在任意平滑参数化策略下成立且带有**显式几何旋转项**，给出纯二值 RLVR 的精确有限 $G$ 多 prompt 二次型符号律，并用 50 位区间证书在异策略线性 softmax 上证实有限 $G$ 符号反转。

**定理 24.3（普适 FA $O(1/G)$ 展开与二值 vs 多级二分法）.** 设 $\pi_\theta(\cdot\mid q)$ 光滑，$\sigma_q(\theta)>0$，$|r_q(a)|\le R_{\max}$，score 满足有界性 $\|S_q(a;\theta)\|_2\le B_S$（或仅假设四阶矩 $\mathbb E[\|S_q\|_2^4]<\infty$ 配合下方的 Hoeffding + Cauchy–Schwarz 尾部截断）。记 $N_q:=\frac1G\sum_{i=1}^G(X_{q,i}-\bar X_q)S_q(a_{q,i})$、$\delta_{q,G}:=\hat s_q^2-\sigma_q^2$、三阶矩向量与高阶梯度
$$
J_q^{(3)}(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}\bigl[x_q(a)^3\,S_q(a;\theta)\bigr],\qquad
w_{3,q}(\theta):=J_q^{(3)}(\theta)-\sigma_q^2\nabla_\theta J_q(\theta).
$$
则对 $\delta=0$ 样本 std 权重（退化组取 $0$）：

1. **(a) 精确有限 $G$ 协方差恒等式（对任意 $G\ge 2$ 成立）**：
   $$
   \operatorname{Cov}\bigl(N_q,\delta_{q,G}\mid\theta\bigr) = \frac{G-1}{G^3}\Bigl[G\,w_{3,q}(\theta) - J_q^{(3)}(\theta) + 3\sigma_q^2\nabla_\theta J_q(\theta)\Bigr].
   $$
2. **(b) 普适 FA 三项 $O(1/G)$ 偏置展开（含斜度旋转）**：当 $G\to\infty$ 时（严格计入 $O(G^{-2})$ 余项），
   $$
   \mathbb E\bigl[g_q^{(S)}\mid\theta\bigr] = \frac{\nabla_\theta J_q(\theta)}{\sigma_q(\theta)} - \frac{J_q^{(3)}(\theta)}{2G\,\sigma_q(\theta)^3} + \frac{3\,\operatorname{Var}_{\pi_\theta}(x_q^2)\,\nabla_\theta J_q(\theta)}{8G\,\sigma_q(\theta)^5} + O(G^{-2}),
   $$
   定义 $Q_\infty^P(\theta):=\kappa_G^{-1}Q_{\rm pop}^P(\theta)=\langle\nabla_\theta J(\theta),\sum_q\mu_q\nabla_\theta J_q/\sigma_q\rangle_P$，则
   $$
   Q_{\rm samp}^P(\theta) = Q_\infty^P(\theta) + \frac{1}{G}\sum_{q=1}^K\mu_q\left[-\frac{\langle\nabla_\theta J, J_q^{(3)}\rangle_P}{2\sigma_q^3} + \frac{3\,\operatorname{Var}_{\pi_\theta}(x_q^2)\,\langle\nabla_\theta J, \nabla_\theta J_q\rangle_P}{8\sigma_q^5}\right] + O(G^{-2}).
   $$
3. **(c) 纯二值 $\{0,1\}$ vs 多级 Rubric 的机制二分**：
   - **纯二值 $\{0,1\}$ 奖励（零旋转与有效尺度压缩）**：当 $r_q\in\{0,1\}$ 且成功率 $p_q(\theta):=\pi_\theta(1\mid q)\in(0,1)$ 时，由单 prompt 有限 $G$ 群组标准差恒等式（Bay & Yearick, `arXiv:2607.00152`, Theorem 1），单 prompt 期望严格沿 $\nabla_\theta J_q$ 方向无任何旋转：
     $$
     \mathbb E\bigl[g_q^{(S)}\mid\theta\bigr] = \gamma_G(p_q)\,\frac{\nabla_\theta J_q(\theta)}{\sigma_q(\theta)},\qquad
     \gamma_G(p):=\frac{\mathbb E_{M\sim\mathrm{Bin}(G,p)}\bigl[\sqrt{\frac{M}{G}(1-\frac{M}{G})}\bigr]}{\sqrt{p(1-p)}} \in (0,1).
     $$
     （这也直接与 (b) 相容：二值中心化变量满足 $x_q^3 = (1-2p_q)\sigma_q^2 x_q + \text{const}$，故 $J_q^{(3)}=(1-2p_q)\sigma_q^2\nabla J_q\parallel \nabla J_q$，三项展开中 $O(1/G)$ 项退化为纯标量缩放 $-\frac{1}{8Gp_q(1-p_q)}\frac{\nabla J_q}{\sigma_q}$！）由此得到一般函数逼近下的**多 prompt 纯二值精确有限 $G$ 符号律**：
     $$
     Q_{\rm samp}^P(\theta) = \mu^\top D_{\sigma(\theta)} M^P(\theta) D_{\gamma_G(p(\theta))}\,\mu,
     $$
     等价于把人口 std 有效替换为 $\sigma_q^{\rm eff}(G):=\sigma_q/\gamma_G(p_q)$；特别地，当 $p_q\to 0$ 或 $1$ 时 $\mathbb E[\sqrt{\hat p(1-\hat p)}]\sim \sqrt{G-1}\,p_q$，从而 $\sigma_q^{\rm eff}(G)\to (G-1)^{-1/2}$ 趋于有限常数（不再趋零），把极难/极易 prompt 的有效尺度锁死在 $O(G^{-1/2})$。
   - **多级 Rubric 奖励与异策略线性 Softmax 反转证书**：一旦 $r_q$ 至少三值且 $J_q^{(3)}(\theta)\not\parallel \nabla_\theta J_q(\theta)$，则 $O(1/G)$ 偏置产生**真几何旋转**。具体地，取 $d=3, K=2, |\mathcal A_q|=3$、共享参数 $\theta=(\log 4, 0, \log\frac65)$、两个**满秩且互异**特征矩阵 $\Phi_1=I_3$ 与 $\Phi_2=\begin{pmatrix}1&0&0\\0&1&1\\0&0&1\end{pmatrix}$（诱导互异策略 $\pi_1=(\frac{20}{31},\frac{5}{31},\frac{6}{31})\ne\pi_2=(\frac58,\frac{3}{16},\frac{3}{16})$，$\|\pi_1-\pi_2\|_2=0.033616$）、奖励 $r_1=(-2,0,-3)$、$r_2=(-3,-5,4)$、混合权重 $\mu=(\frac{13}{25},\frac{12}{25})$、$P=I_3$、$G=3,\delta=0$。由 50 位外向取整区间算术（`mpmath.iv`）严格认证：
     $$
     Q_{\rm pop}^P(G=3)\in[+0.0208793798665,\,+0.0208793798666]>0,\qquad
     Q_{\rm samp}^P(G=3)\in[-0.0171479209506,\,-0.0171479209505]<0,
     $$
     反转在 $G\in\{3,4,5,6\}$ 发生，$G\ge 8$ 起恢复为正并趋于 $Q_\infty^P\approx +0.0313191$。

### 证明

**(a)** 固定 $q$ 省去下标。设 $X_i=x(a_i),\ S_i=S(a_i)$，令 $A_1=\frac1G\sum_i X_i S_i$、$B_1=\bar X\bar S$、$A_2=\frac1G\sum_j(X_j^2-\sigma^2)$、$B_2=\bar X^2$，则 $N=A_1-B_1$ 且 $\delta_G=A_2-B_2$。由于采样 i.i.d. 且 $\mathbb E[X_i]=0,\ \mathbb E[S_i]=0,\ \mathbb E[X_i^2-\sigma^2]=0,\ \mathbb E[X_i^k S_i]=\mathbb E[x^k S]$（取 $k=1$ 得 $\nabla J$、$k=3$ 得 $J^{(3)}$），按指标重合类展开四个混合期望得：
$$
\mathbb E[A_1A_2]=\frac{w_3}{G},\quad
\mathbb E[A_1B_2]=\frac{J^{(3)}+(G-1)\sigma^2\nabla J}{G^2},\quad
\mathbb E[B_1A_2]=\frac{w_3}{G^2},\quad
\mathbb E[B_1B_2]=\frac{J^{(3)}+3(G-1)\sigma^2\nabla J}{G^3},
$$
其中交叉项 $\mathbb E[X_i S_i X_j X_k]$ 仅当 $i=j=k$ 或 $i\ne j=k$ 或 ($j\ne k$ 不出现因为均值零) 时非零，$\mathbb E[B_1B_2]$ 的 $3(G-1)$ 来自三选一指标配对 $(i=j\ne k=l)$ 等三种分解。代入 $\mathbb E[N]=(1-\frac1G)\nabla J$ 与 $\mathbb E[\delta_G]=-\sigma^2/G$，减去 $\mathbb E[N]\mathbb E[\delta_G]=-\frac{G-1}{G^2}\sigma^2\nabla J$ 后 $\sigma^2\nabla J$ 项精确相消为
$$
\operatorname{Cov}(N,\delta_G)=\frac{G-1}{G^3}\bigl[G\,w_3 - J^{(3)} + 3\sigma^2\nabla J\bigr].
$$

**(b)** 注意到“有界四阶矩 + 尾部截断”保证了展开的严格 $O(G^{-2})$ 余项控制（无须假设 $\hat s$ 一致远离零）：设事件 $\mathcal E_G:=\{\hat s^2\ge \sigma^2/2\}$。由于 $r$ 有界（$|X_i|\le 2R_{\max}$），由 Hoeffding 不等式 $\mathbb P(\mathcal E_G^c)\le 2\exp(-c_0 G)$ 对某 $c_0(\sigma, R_{\max})>0$ 成立。在好事件 $\mathcal E_G$ 上 $\hat s^{-1}$ 可作精确带积分/Lagrange 余项的二阶 Taylor 展开：
$$
\frac{1}{\hat s} = \frac{1}{\sigma} - \frac{\delta_G}{2\sigma^3} + \frac{3\delta_G^2}{8\sigma^5} + R_3,\qquad |R_3|\le C_3\frac{|\delta_G|^3}{\sigma^7}.
$$
又由定理 28.1(a) 的逐路径 Cauchy–Schwarz 界（见 `proof/28`，对任意 $\mathcal A_q$ 与任意 $G\ge 2$ 成立）：$\|g^{(S)}\|_2\le \bigl(\frac1G\sum_{i=1}^G \|S(a_i)\|_2^2\bigr)^{1/2}$，故在指数小坏事件 $\mathcal E_G^c$ 上 $\mathbb E[\|g^{(S)}\|_2\mathbf 1_{\mathcal E_G^c}]\le \sqrt{\operatorname{tr} F(\theta)}\sqrt{\mathbb P(\mathcal E_G^c)}=O(e^{-c_0 G/2})\ll G^{-2}$；同时 $N\mathbf 1_{\mathcal E_G^c}$ 的贡献同样指数小。将 Taylor 展式乘 $N$ 后取期望，利用 $\mathbb E[|\delta_G|^3\|N\|_2]=O(G^{-2})$（由四阶矩）、$\mathbb E[N]\mathbb E[\delta_G]=-(1-\frac1G)\frac{\sigma^2}{G}\nabla J$、$\mathbb E[N\delta_G]=\frac{w_3}{G}+O(G^{-2})$ 及 $\mathbb E[N\delta_G^2]=\nabla J\cdot\frac{\operatorname{Var}(x^2)}{G}+O(G^{-2})$，合并 $-\frac{w_3+\sigma^2\nabla J}{2G\sigma^3}=-\frac{J^{(3)}}{2G\sigma^3}$ 即得三项展开与 $Q_{\rm samp}^P$ 展开。

**(c)** 纯二值部分把 Bay & Yearick (`arXiv:2607.00152`, Thm 1) 的单 prompt 身份 $\mathbb E[g_q^{(S)}]=\mathbb E[\sqrt{\hat p_q(1-\hat p_q)}]\nabla\operatorname{logit}(p_q) = \gamma_G(p_q)\nabla J_q/\sigma_q$（利用 $\nabla\operatorname{logit}(p_q)=\frac{\nabla p_q}{p_q(1-p_q)}=\frac{\nabla J_q}{\sigma_q^2}$）直接与 $\nabla J = \sum_q\mu_q\sigma_q(\nabla J_q/\sigma_q)$ 做 $P$-内积，立得二次型 $\mu^\top D_\sigma M^P D_{\gamma_G}\mu$。对多级 $G=3$ 证书，在区间算术下穷举两 prompt 各自全部 $\binom{3+3-1}{2}=10$ 个计数向量，无截断误差即证 $Q_{\rm pop}^P>0>Q_{\rm samp}^P$。$\square$

> **机器核验（`r31_fa_trichotomy_sample.py` §S3）**：
> - **精确 `Fraction` 协方差检验**：$G=3,4$ 非均匀非线性可实现线性 softmax 上误差严格为 $0$。
> - **三项 $O(1/G)$ 展开**：第四阶矩项范数 $=0.0109$；三项式误差 $G^2\|\text{err}_3\| = 0.0234, 0.0689, 0.0971, 0.1026, 0.1014$（$G=8,12,16,24,32$），而缺第四阶矩项的两项式满足 $G\|\text{err}_2\|\to 0.0077>0$。
> - **纯二值有限 $G$ 符号律**：$Q_{\rm enum}=0.01401775 = Q_{\rm quad}$。
> - **异策略 $G=3$ 区间证书**：$Q_{\rm samp}$ 随 $G$ 扫值为 $-0.017148\ (G{=}3),\ -0.013067\ (G{=}4),\ -0.007921\ (G{=}5),\ -0.002852\ (G{=}6),\ +0.005740\ (G{=}8),\ +0.016503\ (G{=}12),\ +0.021888\ (G{=}16),\ +0.027973\ (G{=}32)$。

---

## 24.4 定理 24.4（函数逼近群等变符号迁移定理）

推广 [`proof/15`](15-sample-bias.md) 引理 15.4 与定理 15.5 到多策略条件参数化：

**定理 24.4（FA 群等变符号迁移）.** 固定参数点 $\theta_0\in\mathbb R^d$。设存在有限群 $\Gamma$ 及正交表示 $\rho:\Gamma\to O(d)$（记 $T_\gamma:=\rho(\gamma)$）、以及对每个 prompt $q\in\{1,\dots,K\}$ 的群作用在 $\mathcal A_q$ 上满足：
1. **(a) Prompt 等变性**：对 $q=1,\dots,K$ 存在 $\gamma_q\in\Gamma$ 与双射 $\pi_q:\mathcal A_1\to\mathcal A_q$，使 $\pi_{\theta_0}(\pi_q(a)\mid q)=\pi_{\theta_0}(a\mid 1)$、$S_q(\pi_q(a);\theta_0)=T_{\gamma_q}S_1(a;\theta_0)$，且存在正尺度 $\lambda_q>0$ 使 $r_q(\pi_q(a))-\bar r_q = \lambda_q(r_1(a)-\bar r_1)$；
2. **(b) 基 prompt 对合奇性**：存在保持 $\pi_{\theta_0}(\cdot\mid 1)$ 的对合 $\tau:\mathcal A_1\to\mathcal A_1$（$\tau^2=\mathrm{id}$）与正交对合 $T_\tau\in O(d)$，满足 $S_1(\tau(a);\theta_0)=T_\tau S_1(a;\theta_0)$ 与 $r_1(\tau(a))-\bar r_1 = -(r_1(a)-\bar r_1)$，且 $T_\tau$ 的 $(-1)$-特征子空间是一维的（即 $\dim\ker(T_\tau+I_d)=1$，由非零 $\nabla J_1(\theta_0)$ 张成）；
3. **(c) 度量对称与单 prompt 相容性**：$P(\theta_0)$ 与全体 $\{T_{\gamma_q}\}$ 可交换（$P T_{\gamma_q}=T_{\gamma_q}P$），且 $r_1$ 在 $\theta_0$ 处关于 $S_1(\cdot;\theta_0)$ **Score-相容**（$x_{1,\perp}\equiv 0$，见定理 24.2(b)）。

则对**一切** $G\ge 2$、**$\delta=0$**（若各 prompt 尺度相同 $\lambda_q\equiv 1$ 则对一切 $\delta\ge 0$ 亦成立）与**一切** $\mu\in\Delta_K^\circ$，均存在**严格正且与 $q$ 无关**的标量常数 $c_G>0$ 使
$$
\mathbb E\bigl[g_q^{(S)}\mid\theta_0\bigr] = c_G\,\frac{\nabla_\theta J_q(\theta_0)}{\sigma_q(\theta_0)}\qquad(\forall q=1,\dots,K),
$$
从而精确成立
$$
Q_{\rm samp}^P(\theta_0) = \frac{c_G}{\kappa_G}\,Q_{\rm pop}^P(\theta_0),\qquad
\operatorname{sgn}\bigl(Q_{\rm samp}^P(\theta_0)\bigr)=\operatorname{sgn}\bigl(Q_{\rm pop}^P(\theta_0)\bigr),
$$
且 $P$-余弦 $\cos_P\bigl(\nabla_\theta J(\theta_0),\,\mathbb E[g^{(S)}\mid\theta_0]\bigr)$ **完全独立于 $G$**。

### 证明

**第 1 步（尺度不变性与对合奇性）**：由 $g_q^{(S)}$ 的定义及 $\delta=0$ 时的正齐次性（若 $\delta>0$ 须按 $\lambda_q$ 同步缩放或固定 $\delta=0$；对 $\delta=0$ 绝对尺度无关；注：$\delta>0$ 时要求 $\lambda_q$ 相等，故本定理对 $\delta=0$ 在任意尺度 $\lambda_q$ 下严格成立），取 $q=1$ 的对称群组变换 $(a_1,\dots,a_G)\mapsto(\tau(a_1),\dots,\tau(a_G))$。该变换保持 $\pi_{\theta_0}(\cdot\mid 1)^{\otimes G}$ 不变，同时把 $R_{1,i}-\bar R_1$ 变为相反数（故 $s_1$ 不变）而把 $S_1(a_i)$ 变为 $T_\tau S_1(a_i)$，于是
$$
\mathbb E\bigl[g_1^{(S)}\mid\theta_0\bigr] = -\,T_\tau\,\mathbb E\bigl[g_1^{(S)}\mid\theta_0\bigr] \implies \mathbb E\bigl[g_1^{(S)}\mid\theta_0\bigr]\in\ker(T_\tau + I_d).
$$
同理对 $\nabla J_1(\theta_0)=\mathbb E[x_1 S_1]= -T_\tau\nabla J_1(\theta_0)\in\ker(T_\tau+I_d)$。因 $(-1)$-特征空间是一维的且 $\nabla J_1(\theta_0)\ne 0$，必存在 $c_G\in\mathbb R$ 使 $\mathbb E[g_1^{(S)}\mid\theta_0] = c_G u_1(\theta_0)$。

**第 2 步（跨 prompt 等变搬运）**：由假设 (a)，把 $q$ 的采样群组经 $\pi_q^{-1}$ 拉回到 $\mathcal A_1$，在 $\delta=0$ 尺度不变性下 $g_q^{(S)}$ 与 $T_{\gamma_q} g_1^{(S)}$ 同分布，故 $\mathbb E[g_q^{(S)}\mid\theta_0] = T_{\gamma_q}\mathbb E[g_1^{(S)}\mid\theta_0] = c_G T_{\gamma_q} u_1(\theta_0)$。同时 $\nabla J_q(\theta_0)=\lambda_q T_{\gamma_q}\nabla J_1(\theta_0)$ 且 $\sigma_q=\lambda_q\sigma_1$，故 $u_q(\theta_0)=T_{\gamma_q}u_1(\theta_0)$，于是 $\mathbb E[g_q^{(S)}\mid\theta_0] = c_G u_q(\theta_0)$ 对一切 $q$ 成立（同一常数 $c_G$）。

**第 3 步（由定理 24.2(b) 证明严格正性 $c_G>0$）**：在 $\theta_0$ 处用 NPG 内积 $\langle\cdot,\cdot\rangle_{F_1(\theta_0)^\dagger}$ 与 $\nabla J_1(\theta_0)$ 配对。因为 $r_1$ Score-相容（$x_{1,\perp}\equiv 0$）且不恒为常数（$\sigma_1>0$），由定理 24.2(b) 对每条非退化路径都有 $\langle g_1^{(S)}, \nabla J_1\rangle_{F_1^\dagger} = w_1 s_1^2 > 0$；对群组取期望得
$$
\frac{c_G}{\sigma_1}\,\|\nabla J_1(\theta_0)\|_{F_1(\theta_0)^\dagger}^2 = \mathbb E\bigl[w_1 s_1^2\mid\theta_0\bigr] > 0.
$$
由于 $\|\nabla J_1\|_{F_1^\dagger}^2 = \sigma_1^2 > 0$，立即强制 $c_G > 0$！最后代入 $Q_{\rm samp}^P=\sum_{q,r}\mu_q\mu_r\sigma_q\langle u_q, c_G u_r\rangle_P = c_G Q_\infty^P = \frac{c_G}{\kappa_G}Q_{\rm pop}^P$ 即得全部结论。$\square$

> **注（$\delta>0$ 时的适用条件）**：若 $\delta>0$，步骤 1 的对合奇性与步骤 3 的 $c_G>0$ 仍成立，但步骤 2 的“同常数 $c_G$ 跨 prompt 搬运”要求各 prompt 奖励绝对尺度 $\lambda_q$ 相等（否则不同尺度进入 $w_q=1/(s_q+\delta)$ 使 $c_G$ 随 $q$ 变化）。因此定理 24.4 的多尺度精确等比性严格属于 $\delta=0$。
>
> **机器核验（`r31_fa_trichotomy_sample.py` §S4）**：在 $d=3, K=3, |\mathcal A_q|=4$ 的**非均匀**线性 softmax（$\pi=(2/9,2/9,4/9,1/9)$）、$\Gamma=\mathbb Z_3\times\mathbb Z_2$ 循环置换 + 对换对合、$\sigma=(3,3,30)$、$\mu=(0.5,0.3,0.2)$ 与非单位交换预条件 $P=1.5 I_3+0.4\mathbf 1\mathbf 1^\top$ 上穷举验证 $G=2,3,4,6,8$：所有 prompt 共享同一正系数 $c_G\in\{0.5185,\,0.7021,\,0.7901,\,0.8717,\,0.9084\}$，且 $\cos_P\equiv -0.68108152$ 对全部 $G$ 严格不变。

---

## 24.5 本文件**不**声称的内容

1. **不声称不可实现奖励下样本 std 必在 NPG 下逐路径安全**：定理 24.2(c)(ii) 已以精确有理反例（$-3<0$）排除。
2. **不声称一般多级奖励的样本 std 与 population std 恒同号**：定理 24.3(c) 已在异策略线性 softmax 上以 50 位区间证书给出 $G=3$ 反转反例；同号定理 24.4 需要明确的群等变与 Score-相容假设。
3. **不声称单 prompt 纯二值有限 $G$ 恒等式（定理 24.3(c) 第一式）为本工作首创**：该单 prompt 恒等式归功于 Bay & Yearick (`arXiv:2607.00152`, Theorem 1)；本文件的贡献是将其嵌入一般参数化 $Q_{\rm samp}^P$ 二次型并给出多 prompt 尺度压缩后果及与普适 $O(1/G)$ 展开的接口。
4. **不声称过参数化 $K\le r_{\rm eff}$ 时反学习不存在**：定理 24.1(c) 只说明**精确停滞**（$F=0$）在高维满秩特征下是薄集；而 $Q^P<0$ 的反学习开集在任意高维 $d$ 下依然广泛存在（见定理 21.1 与 21.3）。
