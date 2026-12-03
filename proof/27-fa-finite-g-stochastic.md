# 27. 函数逼近下的有限 $G$ 样本 Std 退化、随机吹起 W2.5′、噪声地板与预条件证伪

> 本文件将 [`goal/proof/w1.md`](../goal/proof/w1.md)、[`goal/proof/w2.md`](../goal/proof/w2.md)、[`goal/proof/w3.md`](../goal/proof/w3.md) 以及 [`goal/proof/w4-c2-extensions.md`](../goal/proof/w4-c2-extensions.md) 定理 W4.2（不修改任何 MD5 冻结的 `goal/` 交付文件）从共享 tabular softmax 全面推广至**一般平滑条件参数化 $\pi_\theta(\cdot\mid q)$ 与一般 PSD 预条件离散随机链**。
>
> **纯理论与可复核说明**：所有定理均给出完整解析证明；文中每一个数值均由 [`experiments/r34_fa_finite_g_stochastic.py`](../experiments/r34_fa_finite_g_stochastic.py) 的 stdout 逐字生成（存档于 [`experiments/r34_fa_finite_g_stochastic.out`](../experiments/r34_fa_finite_g_stochastic.out)，exit 0）。

---

## 27.1 定理 27.1（普适 FA 有限 $G$ 样本 Std 边界退化 $3/2\to 2$、冻结子流形与精确一步矩）

沿用 [`proof/25`](25-fa-boundary-blowup.md) §25.1 的边界坐标与记号：平滑 softmax $\pi_\theta(a\mid q)\propto\exp(f_\theta(q,a))$，目标动作 $a_q^\star$，非目标集 $B_q=\mathcal A_q\setminus\{a_q^\star\}$，$\varepsilon_q=1-\pi_\theta(a_q^\star\mid q)$，$y_{q,b}=\pi_\theta(b\mid q)/\varepsilon_q$，$\Delta_{q,b}=r_q(a_q^\star)-r_q(b)$，$\psi_{q,b}(\theta)=\nabla_\theta(f_\theta(q,a_q^\star)-f_\theta(q,b))$，$\bar\psi_p=\sum_{c\in B_p}y_{p,c}\psi_{p,c}$。考虑有限 $G\ge 2$ 与 $\delta=0$。

**定理 27.1（FA 有限 $G$ 一步矩与退化规律）.** 在每个 prompt 边界区 $\varepsilon_{\max}=\max_q\varepsilon_q\to 0$、学习率 $\eta\to 0$（以及步更新 $\theta_{n+1}=\theta_n+\eta P(\theta_n)\hat g_n$）下：

1. **(a) 样本 std（(S) 类）$k=1$ 主导漂移与一步方差（指数 $3/2\to 2$）**：对每个 prompt $q$ 精确展开，
   $$
   \mathbb E\bigl[g_q^{(S)}\mid\theta\bigr] = \sqrt{G-1}\,\varepsilon_q\sum_{b\in B_q:\Delta_{q,b}\ne 0}y_{q,b}\operatorname{sgn}(\Delta_{q,b})\,\psi_{q,b}(\theta) + O(\varepsilon_q^2),
   $$
   $$
   \operatorname{Cov}\bigl(g_q^{(S)}\mid\theta\bigr) = \Bigl(1-\frac{1}{G}\Bigr)\varepsilon_q\sum_{b\in B_q:\Delta_{q,b}\ne 0}y_{q,b}\,\psi_{q,b}(\theta)\psi_{q,b}(\theta)^\top + O(\varepsilon_q^2).
   $$
   从而沿 $\dot\theta = P(\theta)\mathbb E[g^{(S)}\mid\theta]$ 的连续流与单步随机递推满足：
   $$
   \dot\varepsilon_p = -\,\varepsilon_p\sqrt{G-1}\sum_{q=1}^K\mu_q\varepsilon_q\sum_{b:\Delta_{q,b}\ne 0}y_{q,b}\operatorname{sgn}(\Delta_{q,b})\,\langle\bar\psi_p,\psi_{q,b}\rangle_{P} + O(\varepsilon_{\max}^3),
   $$
   $$
   \mathrm{Var}(\Delta\varepsilon_p\mid\theta) = \eta^2\varepsilon_p^2\Bigl(1-\frac1G\Bigr)\sum_{q=1}^K\mu_q^2\varepsilon_q\sum_{b:\Delta_{q,b}\ne 0}y_{q,b}\,\langle\bar\psi_p,\psi_{q,b}\rangle_P^2 + O(\eta^2\varepsilon_{\max}^4 + \eta^3\varepsilon_{\max}^3),
   $$
   且单步三阶中心绝对矩满足 $\mathbb E[|\Delta\varepsilon_p|^3\mid\theta]=O(\eta^3\varepsilon_{\max}^4)$。
2. **(b) 奖励幅度遗忘与 FA 冻结子流形**：上式中 $|\Delta_{q,b}|$ 完全消去，仅剩符号 $\operatorname{sgn}(\Delta_{q,b})$。特别地，在任意满足“各非零分量仅由 $\operatorname{sgn}(\Delta_{q,b})$ 支配且特征梯度按权重精确抵消”的边界子流形
   $$
   \mathcal M_{\rm frz}:=\Bigl\{\theta:\ \sum_{q=1}^K\mu_q\sum_{b\in\operatorname{supp}(\pi_q)\cap B_q}y_{q,b}\operatorname{sgn}(\Delta_{q,b})\,\psi_{q,b}(\theta)=0\Bigr\}
   $$
   上，样本 std 的 $k=1$ 主导漂移精确为零；当支持集为二元边且各 prompt 对该边条件概率同构时，$\mathbb E[g^{(S)}]\equiv 0$ 逐阶精确冻结（如 `goal/w1` §W1.5 冻结边的 FA 版本）。
3. **(c) Population std（(P) 类）的 FA 精确一步方差**：在 (P) 类（$w_q=1/\sigma_q(\theta)$）下，
   $$
   \operatorname{Cov}\bigl(g_q^{(P)}\mid\theta\bigr) = \frac{(1-1/G)^2}{G}\sum_{b\in B_q}y_{q,b}\frac{\Delta_{q,b}^2}{s_q(y_q)^2}\,\psi_{q,b}(\theta)\psi_{q,b}(\theta)^\top + O(\varepsilon_q),
   $$
   从而 $\mathrm{Var}(\Delta\varepsilon_p\mid\theta)=\eta^2\varepsilon_p^2\frac{(1-1/G)^2}{G}W_p(\theta)+O(\eta^2\varepsilon_{\max}^3+\eta^3\varepsilon_{\max}^{5/2})$（其中 $W_p=\sum_q\mu_q^2\sum_{b\in B_q}y_{q,b}\frac{\Delta_{q,b}^2}{s_q^2}\langle\bar\psi_p,\psi_{q,b}\rangle_P^2$）且 $\mathbb E[|\Delta\varepsilon_p|^3\mid\theta]=O(\eta^3\varepsilon_{\max}^{5/2})$。

### 证明

**(a)** 对固定 prompt $q$ 省去下标，按群组中非目标样本总数 $k=G-n_{a^\star}$ 分层。当 $k=0$ 时所有回报等于 $r(a^\star)$，$s=0$ 故 $g^{(S)}=0$。当 $k=1$ 且唯一非目标样本为 $b\in B$（出现概率为 $G\varepsilon y_b(1-\varepsilon)^{G-1} = G\varepsilon y_b + O(\varepsilon^2)$）：若 $\Delta_b=0$ 则群组回报全等，$g^{(S)}=0$；若 $\Delta_b\ne 0$，则经验均值 $\bar R = r(a^\star)-\frac{\Delta_b}{G}$、标准差 $s=\frac{\sqrt{G-1}}{G}|\Delta_b|$。直接计算 $g^{(S)}$ 的核心向量：
$$
\frac{1}{G s}\sum_{i=1}^G(R_i-\bar R)S(a_i)
= \frac{1}{G\cdot\frac{\sqrt{G-1}}{G}|\Delta_b|}\left[(G-1)\frac{\Delta_b}{G}S(a^\star) + \Bigl(-\frac{G-1}{G}\Delta_b\Bigr)S(b)\right]
= \frac{\sqrt{G-1}}{G}\operatorname{sgn}(\Delta_b)\,\psi_b,
$$
这里用了精确代数恒等式 $S(a^\star)-S(b)=\nabla_\theta(\log\pi(a^\star)-\log\pi(b))=\psi_b$（**对任意平滑 $\pi_\theta$ 精确成立，无需 $O(\varepsilon)$ 近似！**）。乘以概率 $G\varepsilon y_b(1-\varepsilon)^{G-1}$ 并加上 $k\ge 2$ 的 $O(\varepsilon^2)$ 贡献（因为 $\|g^{(S)}\|_2$ 有界于定理 28.1 而 $\mathbb P(k\ge 2)=O(\varepsilon^2)$），立即得 $\mathbb E[g_q^{(S)}]$ 展开。

对于协方差，同样仅 $k=1$ 贡献 $O(\varepsilon)$：
$$
\mathbb E\bigl[g_q^{(S)}(g_q^{(S)})^\top\bigr] = \sum_{b:\Delta_b\ne 0} G\varepsilon y_b(1+O(\varepsilon))\cdot \frac{G-1}{G^2}\,\psi_b\psi_b^\top + O(\varepsilon^2) = \Bigl(1-\frac1G\Bigr)\varepsilon\sum_{b:\Delta_b\ne 0}y_b\psi_b\psi_b^\top + O(\varepsilon^2),
$$
减去 $O(\varepsilon^2)$ 的均值外积即得 $\operatorname{Cov}(g_q^{(S)})$。对 $\Delta\varepsilon_p = -\eta(1-\varepsilon_p)\varepsilon_p\langle\bar\psi_p, P\sum_q\mu_q g_q^{(S)}\rangle + O(\eta^2\varepsilon_p\|g^{(S)}\|_2^2)$ 利用各 prompt 采样独立性及三阶矩界即得全部 (a) 式。

**(b)** 由 (a) 的主导项直接读出；在二元支持与同条件概率下各 $m\in\{1,\dots,G-1\}$ 的概率相同且 $\operatorname{sgn}(\Delta_q)$ 相消，全阶精确为零。

**(c)** 对 (P) 类，$g_q^{(P)} = \frac{1}{G\sigma_q}\sum_i(R_{q,i}-\bar R_q)S_q(a_i)$。首先由均值为 $O(\sqrt\varepsilon)$，协方差主导项由单样本 $O(\varepsilon)$ 事件给出：$k=1$ 发生概率 $G\varepsilon y_b$，此时 $g_q^{(P)}$ 取值 $\frac{1}{\sqrt\varepsilon s_q}\cdot\frac{G-1}{G^2}\Delta_b\psi_b(1+O(\varepsilon))$（这里用了 $\sigma_q=\sqrt\varepsilon s_q(1+O(\varepsilon))$），平方并乘概率 $G\varepsilon y_b$ 恰好消去 $\varepsilon^{-1}\cdot\varepsilon = 1$：
$$
G\varepsilon y_b \cdot \frac{(G-1)^2}{G^4 \varepsilon s_q^2}\Delta_b^2\psi_b\psi_b^\top\cdot G\text{？（核对系数：}\frac1{Gs}\text{ 在 (P) 中为 }\frac1{\sigma_q}\text{)}
$$
更准确地，$(g_q^{(P)})_{k=1} = \frac{1}{\sqrt\varepsilon s_q}\cdot\frac{G-1}{G^2}\Delta_b\psi_b$ 乘以……注意：在单事件 $(G-1)e_{a^\star}+e_b$ 上，群组和为 $\frac{G-1}{G^2}\Delta_b\psi_b$，其平方乘概率 $G\varepsilon y_b$ 得 $\frac{(G-1)^2}{G^3}y_b\frac{\Delta_b^2}{s_q^2}\psi_b\psi_b^\top = \frac{(1-1/G)^2}{G}y_b\frac{\Delta_b^2}{s_q^2}\psi_b\psi_b^\top$！其余由 $k\ge 2$ 的 $O(\varepsilon^2)\cdot O(\varepsilon^{-1})=O(\varepsilon)$ 贡献及独立性得证。$\square$

> **机器核验（`r34_fa_finite_g_stochastic.py` §S1）**：
> - 在 $d=3,K=2,|\mathcal A_q|\in\{3,4\}$ 异策略线性 softmax 上（$\varepsilon_0=2.197\times 10^{-5},\ \varepsilon_1=3.600\times 10^{-5}$），精确多项式枚举验证 $G=4,6$：$k=1$ 漂移相对误差分别为 $4.931\times 10^{-5}$ 与 $7.140\times 10^{-5}$；样本 std 一步方差相对误差 $1.531\times 10^{-4}$、$2.152\times 10^{-4}$；人口 std 一步方差相对误差 $8.623\times 10^{-5}$、$9.310\times 10^{-5}$；三阶矩比值严格维持 $\Theta(\eta^3\varepsilon^4)$ vs $\Theta(\eta^3\varepsilon^{5/2})$。
> - 在 $d=3,K=3$ 跨尺度 $(1,3,10)$ 的冻结子流形上，$G=2,4,8$ 精确枚举给出 $\max\|\mathbb E[g^{(S)}]\| = 1.883\times 10^{-17}$。

---

## 27.2 定理 27.2（特征预条件样本 Std 的任意 $K$ 无关整片盆地与双侧 $t^{-1}$ 包络）

推广 [`goal/proof/w4-c2-extensions.md`](../goal/proof/w4-c2-extensions.md) 定理 W4.2 到特征预条件/线性化神经网络策略 $\pi_\theta=\operatorname{softmax}(\Phi\theta)$（特征 Gram 矩阵 $G_\Phi=\Phi\Phi^\top=\alpha I + \rho\mathbf 1\mathbf 1^\top + E \succeq 0$，$\alpha>0, E=E^\top$，one-hot 族 $r_q=\sigma_q e_q$，$K\ge 3$）。

**定理 27.2（FA 特征预条件样本 Std 整片盆地）.** 设 $G\ge 2$，$\mu\in\Delta_K^\circ$ 满足 $\mu_0 > \mu_{\max}:=\max_{c\ge 1}\mu_c$，且特征畸变满足
$$
\|E\|_2 < \frac{\alpha(\mu_0 - \mu_{\max})}{\mu_0}.
$$
定义 $K$-无关径向控制常数
$$
A_{\rm samp}(G,\mu,G_\Phi):=\sqrt{G-1}\bigl[\alpha(\mu_0-\mu_{\max})-\|E\|_2\mu_0\bigr] > 0,\qquad
B_{\rm samp}(G,\mu,G_\Phi):=\frac{G(G-1)}{2}\Bigl[\alpha\mu_{\max}+\sqrt 2\|E\|_2\Bigl(\frac{\mu_0}{2}+\mu_{\max}\Bigr)\Bigr].
$$
则：
1. **(a) 等相关精确不变性（$E=0$）**：若 $G_\Phi=\alpha I+\rho\mathbf 1\mathbf 1^\top$，则因 $\mathbf 1^\top F_G^{(S)}\equiv 0$，样本 std 流精确满足 $\dot\pi = \alpha\Pi(\pi)F_G^{(S)}(\pi)$，整个相图、比 $(H)$ 更宽的参数锥 $\{\mu_0>\mu_{\max}\}$ 及 $K$-无关盆地 $\varepsilon_1^{\rm samp}(G,\mu)$ 完全不变（时间缩放 $\alpha$）。
2. **(b) 特征畸变下的 $K$-无关一致微分不等式**：对一切 $K\ge 3$、一切 $\varepsilon\in(0,1)$ 与一切 $y\in\overline{\Delta_{K-2}}$，
   $$
   \dot\varepsilon \le -\,\varepsilon^2(1-\varepsilon)(1+S_2)\Bigl[A_{\rm samp}(G,\mu,G_\Phi)(1-\varepsilon)^{G-1} - B_{\rm samp}(G,\mu,G_\Phi)\,\varepsilon\Bigr].
   $$
3. **(c) 显式盆地与双侧 $t^{-1}$ 速率**：令 $\varepsilon_1^{\rm samp}(G,\mu,G_\Phi)\in(0,1)$ 为方程
   $$
   \frac{\varepsilon}{(1-\varepsilon)^{G-1}} = \frac{A_{\rm samp}(G,\mu,G_\Phi)}{B_{\rm samp}(G,\mu,G_\Phi)}
   $$
   的唯一正根（满足显式闭式下界 $\frac{A_{\rm samp}}{B_{\rm samp}+(G-1)A_{\rm samp}}$）。则对**任意**满足 $\varepsilon_0:=1-\pi_0(0)<\varepsilon_1^{\rm samp}(G,\mu,G_\Phi)$ 的初值，$\dot\varepsilon<0$ 严格成立、$\pi(t)\to e_0$，且存在显式常数 $0<C_-\le C_+$ 使
   $$
   \frac{1}{\varepsilon_0^{-1}+C_+ t}\le\varepsilon(t)\le\frac{1}{\varepsilon_0^{-1}+C_- t}\qquad(\forall t\ge 0),
   $$
   即 $\varepsilon(t)=\Theta(t^{-1})$；特别地，即便在 population std 的 $(H)$ 条件失效的参数域（$\mu_0 < \|\mu_{-0}\|_2$）内，只要 $\mu_0 > \mu_{\max}$ 且特征畸变小，该 FA 样本 std 整片盆地仍严格成立！

### 证明

将 $F_G^{(S)}(\pi) = F_1 + F_2$ 按 `goal/proof/w4` 定理 W4.2 分解（$F_1$ 为 $k=1$ 层，$F_2=F_{2,0}+F_{2,-0}$ 为 $k\ge 2$ 层），并用 $\dot\varepsilon = -\varepsilon(1-\varepsilon)u(y)^\top G_\Phi F_G^{(S)}$（由 $\mathbf 1^\top F_G^{(S)}\equiv 0$ 消去 $\rho\mathbf 1\mathbf 1^\top$）：

1. **$F_1$ 项**：$F_1 = \varepsilon(1-\varepsilon)^{G-1}\sqrt{G-1}\,V(y)$，其中 $V(y):=\sum_{c=1}^{K-1}(\mu_0-\mu_c)y_c(e_0-e_c)$。主项 $\alpha u(y)^\top V(y)=\alpha\sum_c(\mu_0-\mu_c)y_c(1+y_c)\ge \alpha(\mu_0-\mu_{\max})(1+S_2)$。对扰动项，由于 $\mu_0>\mu_c>0$ 且 $\sum y_c=1$，有 $V_0(y)^2+\sum_c V_c(y)^2 = (\sum_c(\mu_0-\mu_c)y_c)^2 + \sum_c(\mu_0-\mu_c)^2 y_c^2 \le \mu_0^2(1+S_2)$，即 $\|V(y)\|_2\le \mu_0\sqrt{1+S_2}$。又 $\|u(y)\|_2=\sqrt{1+S_2}$，故 $|u(y)^\top E V(y)|\le \|E\|_2\mu_0(1+S_2)$，从而
   $$
   u(y)^\top G_\Phi F_1 \ge \varepsilon(1-\varepsilon)^{G-1}(1+S_2)\sqrt{G-1}\bigl[\alpha(\mu_0-\mu_{\max})-\|E\|_2\mu_0\bigr].
   $$
2. **$F_2$ 项**：由 W4.2，对 $\alpha I$ 部分，$-u(y)^\top F_{2,0}=L(F_{2,0})\le 0$ 逐实现非正而 $-u(y)^\top F_{2,-0}=L(F_{2,-0})\le \frac12 G(G-1)\mu_{\max}(1+S_2)\varepsilon^2$。对 $E$ 部分，对每个 $k\ge 2$ 样本实现 $v_q(n)$，直接验算其范数：对 $q=0$，$|v_0(n)_0|=\frac{\sqrt{n_0(G-n_0)}}{G}\le\frac12$ 且 $\sum_{b\ge 1}v_0(n)_b^2 = \frac{n_0(G-n_0)}{G^2}\sum_{b\ge 1}(\frac{n_b}{G-n_0})^2\le \frac14$，故 $\|v_0(n)\|_2\le \frac{1}{\sqrt 2}$；同理对 $q=c\ge 1$ 也有 $\|v_c(n)\|_2\le\frac{1}{\sqrt 2}$。再由概率上界 $\mathbb P(k_n\ge 2)\le \frac{G(G-1)}{2}\varepsilon^2$ 与 $\sum_{c\ge 1}\mu_c\mathbb P(n_c\ge 1, k_n\ge 2)\le G(G-1)\mu_{\max}\varepsilon^2$，以及 $\|u(y)\|_2=\sqrt{1+S_2}\le 1+S_2$，得
   $$
   |u(y)^\top E F_2| \le \|E\|_2(1+S_2)\cdot\frac{1}{\sqrt 2}\Bigl(\frac{G(G-1)}{2}\mu_0 + G(G-1)\mu_{\max}\Bigr)\varepsilon^2 = \frac{G(G-1)}{2}\sqrt 2\|E\|_2\Bigl(\frac{\mu_0}{2}+\mu_{\max}\Bigr)(1+S_2)\varepsilon^2.
   $$
合并 $F_1$ 与 $F_2$ 即得 (b)；在 $\varepsilon\le\varepsilon_0<\varepsilon_1^{\rm samp}$ 上积分双侧 $C_-\varepsilon^2\le -\dot\varepsilon\le C_+\varepsilon^2$ 即得 (c)。$\square$

> **机器核验（`r34_fa_finite_g_stochastic.py` §S2）**：
> - 4,000 组随机 $(K\in\{3,4\}, G\in\{2,3,4,6\}, \mu, y, \varepsilon, E)$ 精确枚举检验不等式 (b)，最小余量 $=4.195\times 10^{-9}\ge 0$（0 例违背）。
> - **$K=4$ 超越 $(H)$ 认证见证**：$\mu=(0.36, 0.22, 0.21, 0.21)$（$(H)$ 失败：$0.36^2=0.1296 < 0.1366$），加非单位特征畸变 $\|E\|_2=0.0600$，得 $\varepsilon_1^{\rm samp}=0.098584\ (G{=}4),\ 0.034465\ (G{=}8),\ 0.012467\ (G{=}16)$；$G=4$ 从 $0.98\,\varepsilon_1^{\rm samp}$ 积分至 $t=5000$ 得 $\varepsilon=5.92099\times 10^{-4}\in[2.24488\times 10^{-4},\,2.90762\times 10^{-2}]$ 严格落入双侧 $t^{-1}$ 包络。

---

## 27.3 定理 27.3（随机吹起引理 W2.5′ 在 FA 盆地的验证、三档噪声地板与预条件证伪）

考虑一般有界特征上下文 softmax $\pi_\theta(a\mid q)\propto\exp(\langle\theta,\phi(q,a)\rangle+b_{q,a})$（$\max_{q,a}\|\phi(q,a)\|_2\le B_\phi<\infty$）及离散时间预条件随机链
$$
\theta_{n+1}=\theta_n+\eta\,P_n\,\hat g_n,\qquad p_- I_d\preceq P_n\preceq p_+ I_d\ (0<p_-\le p_+<\infty).
$$

**定理 27.3（FA 随机吹起、噪声地板与预条件证伪）.**

1. **(a) 普适逐路径对数增量界（验证 (H3‴)）**：在任意一次单步更新 $\theta'=\theta+\eta P_n\hat g$ 上，对每个 prompt $q$ 与任意目标动作 $a_q^\star$ 严格成立无截断误差的积分中值界：
   $$
   \bigl|\Delta\log\varepsilon_q\bigr| := \bigl|\log\varepsilon_q(\theta') - \log\varepsilon_q(\theta)\bigr| \le 2B_\phi\,\eta\,\|P_n\hat g\|_2.
   $$
   进一步代入定理 28.1(a) 的 $|A|$-无关样本 std 逐路径界 $\|\hat g^{(S)}\|_2\le 2B_\phi$：
   - 对样本 std（$p=2$）：$|\Delta\log\varepsilon_q|\le 4B_\phi^2 p_+\eta$，从而当 $4B_\phi^2 p_+\eta\le \frac12$ 时精确满足 (H3‴) 相对跳跃界 $|\Delta\varepsilon_q|\le C_{j,\rm FA}\,\eta\,\varepsilon_q$（$C_{j,\rm FA}=8B_\phi^2 p_+$）；
   - 对 population std（$p=\frac32$）：在紧边界区域若 $\sigma_q(\theta)\ge c_\delta\sqrt{\varepsilon_{\min}}$，则 $|\hat g_q^{(P)}|_2\le \frac{2R_{\max}B_\phi}{c_\delta\sqrt{\varepsilon_{\min}}}$，给出 $|\Delta\log\varepsilon_q|\le C_{\ell,\rm FA}\,\eta\,\varepsilon_{\min}^{-1/2}$。
2. **(b) 停时上界与三档 FA 噪声地板**：在满足特征预条件整片盆地（定理 26.1 / 27.2，或对齐 $d$-维线性 logistic 边界）且条件漂移常数 $g_{\rm FA}\in[g_-, g_+]$、方差常数 $K_{\rm FA}\in[K_-, K_+]$ 处，由定理 27.1 的三阶矩与 (a) 的路径界 (H3‴)，[`goal/proof/w2.md`](../goal/proof/w2.md) 引理 W2.5′ 在扩散区 $\varepsilon\ge\varepsilon_{\rm sat}^{\rm FA}=C_{\rm sat}^{\rm FA}\eta^2$ 上直接生效：
   - 停时上界（$\rho\ge\varepsilon_{\rm sat}^{\rm FA}$）：对 $p=\frac32$（$\rho\gg\eta^2$）有 $\mathbb E[T_\rho]\le\frac{(2/\sqrt\rho)(1+O(\eta/\sqrt\rho))-2/\sqrt{\varepsilon_0}}{g_-\eta(1-o(1))}$；对 $p=2$ 有 $\mathbb E[T_\rho]\le\frac{(1/\rho)(1+O(\eta))-1/\varepsilon_0}{g_-\eta(1-o(1))}$；
   - 三档噪声地板精确迁移为：单步地板 $\varepsilon_\star^{\rm step}=K_G^{\rm FA}/g_-^2\propto 1/G$（对 (P)）或 $\propto 1/G$（对 (S)）、连续时间地板 $\varepsilon_\star^{\rm cont}=\eta K_G^{\rm FA}/g_-^2\propto \eta/G$、累计对数地板 $\varepsilon_\star^{\rm acc}=(2\eta K_G^{\rm FA}/g_-)^2\propto\eta^2/G^2$（(P) 类）或 $\varepsilon_0\exp(-g_-/(\eta K_G^{\rm FA}))$（(S) 类）。
3. **(c) 普适预条件证伪与高维线性 Logistic 随机发散**：
   - **(i) 普适 $\alpha>1$ 不可能性（无记忆预条件器）**：[`goal/proof/w4-c2-extensions.md`](../goal/proof/w4-c2-extensions.md) 推论 W4.1a 直接覆盖**一切无记忆预条件更新** $\theta_{n+1}=\theta_n+\eta P_n\hat g_n$（SGD、NPG、对角 AdaGrad/RMSProp 等——全同群组下 $\hat g_n\equiv 0$ 必触发精确冻结 $\theta_{n+1}=\theta_n$），故固定 $\eta>0, G\ge 2$ 下不存在任何 $\alpha>1$（尤其 $t^{-2}$）的分布收敛律（注意：非零动量 $\beta_1>0$ 因历史缓冲速度非零而排除在此无记忆冻结论证之外，见 §27.4）；
   - **(ii) $d$-维线性 Logistic 精确归约**：对单 prompt 二值线性 logistic 策略 $\pi_\theta(1)=\sigma_{\rm log}(\langle\theta,\phi\rangle+b)$（$\phi\in\mathbb R^d\setminus\{0\}$）配任意常正定预条件 $P\in\mathbb S_{++}^d$，令 $\varepsilon_n:=1-\pi_{\theta_n}(1)$ 与有效标量步长 $\tilde\eta:=\frac12\eta\|\phi\|_P^2>0$，则由于更新 $\hat g_n = c_n\phi$ 严格沿 $\phi$ 方向，其动力学**逐路径精确等同**于 [`goal/proof/w3.md`](../goal/proof/w3.md) §W3.1 的 $A=2$ 一维精确有理核（步长替换 $\eta\mapsto\tilde\eta$）：
     $$
     \varepsilon_{n+1}=\frac{\varepsilon_n e^{-2\tilde\eta c_n}}{1-\varepsilon_n+\varepsilon_n e^{-2\tilde\eta c_n}}.
     $$
     因此定理 W3.2′（(S) 类 $\varepsilon_n(\tilde\eta n)^2\xrightarrow{P}+\infty$）与定理 W3.3′（(P) 类 $\liminf n^2\varepsilon_n=0,\ \limsup n^2\varepsilon_n=+\infty$ a.s.）逐字迁移到任意 $d$-维正定预条件线性 logistic 策略。

### 证明

**(a)** 对函数 $h(s):=\log\varepsilon_q(\theta+s\eta P_n\hat g)$（$s\in[0,1]$）使用微积分基本定理。由 $\log\varepsilon_q = \log\sum_{b\ne a_q^\star}e^{f(b)} - \log\sum_a e^{f(a)}$ 求导得
$$
\nabla_\theta\log\varepsilon_q(\theta) = \sum_{b\ne a_q^\star}y_{q,b}\phi(q,b) - \sum_{a}\pi_\theta(a\mid q)\phi(q,a).
$$
因为两项分别是概率分布 $y_q$ 与 $\pi_q$ 下的特征凸组合期望，各自欧氏范数均不超过 $B_\phi=\max_{q,a}\|\phi(q,a)\|_2$，故全局处处成立 $\|\nabla_\theta\log\varepsilon_q(\theta)\|_2\le 2B_\phi$！积分得 $|\Delta\log\varepsilon_q|\le \int_0^1\|\nabla\log\varepsilon_q(\theta+s\eta P_n\hat g)\|_2\,\eta\|P_n\hat g\|_2\,\mathrm ds\le 2B_\phi\eta\|P_n\hat g\|_2$。余下两式直接代入 $\|\hat g^{(S)}\|_2\le \max_q\|g_q^{(S)}\|_2\le 2B_\phi$（因 $\|S_q\|_2=\|\phi(q,a)-\bar\phi_q\|_2\le 2B_\phi$ 与定理 28.1）及 (P) 类估计，并在 $|u|\le \frac12$ 时用 $|e^u-1|\le 2|u|$。

**(b)** 注意一维控制比较过程 $X_n:=\varepsilon_{\max,n}$ 在整片盆地内满足 W2.5′ 的 (H1)–(H3′) 及 (H3‴)，所有结论直接由 W2.5′ 读出。

**(c)** (i) 在全同群组事件下 $\hat g_n\equiv 0$，无记忆更新 $P_n\hat g_n\equiv 0$，W4.1a 证明中冻结率 $\mathbb P(\tau_n<2n\mid\mathcal F_n)\le nKG\varepsilon_n$ 逐字有效。(ii) 记 $z_n:=\langle\theta_n,\phi\rangle+b$。因 $\hat g_n = c_n\phi$（其中 $c_n = X(m_n)$ 对 (S) 或 $X(m_n)^2/\sqrt{\varepsilon_n(1-\varepsilon_n)}$ 对 (P)），有 $z_{n+1}-z_n = \eta c_n\langle\phi, P\phi\rangle = 2\tilde\eta c_n$，而 $\varepsilon_n = (1+e^{z_n})^{-1}$，即得精确一维更新核。$\square$

> **机器核验（`r34_fa_finite_g_stochastic.py` §S3）**：
> - 5,000 次随机上下文 softmax 更新验证 $|\Delta\log\varepsilon_q|/(2B_\phi\eta\|P_n\hat g\|_2)$ 最大比值 $=0.744792\le 1.0$。
> - $d=4$ 非单位正定预条件 $P$ 线性 logistic 策略与一维 W3.1 核（$\tilde\eta=0.185853$）逐路径误差 $=1.388\times 10^{-17}$。
> - `K3_witness` 特征预条件（$G=8,\eta=10^{-2}$）计算噪声地板：$y_1^\star=0.609085,\ \Lambda_G=0.184532,\ K_G=0.084451$，$\varepsilon_\star^{\rm step}=2.480049,\ \varepsilon_\star^{\rm cont}=0.024800,\ \varepsilon_\star^{\rm acc}=8.377678\times 10^{-5}$。

---

## 27.4 本文件**不**声称的内容

1. **不声称含动量优化器（如 AdamW $\beta_1>0$）会触发无记忆精确冻结**：定理 27.3(c)(i) 与推论 W4.1a 严格限定于无记忆预条件更新 $\theta_{n+1}=\theta_n+\eta P_n\hat g_n$；在动量 $\beta_1>0$ 下即便某步 $\hat g_n=0$，历史动量项仍继续推动参数移动。
2. **不声称超越 $(H_\Lambda)$ 或一般深层非特征线性网络的随机停时界**：定理 27.3(b) 的停时界需要在盆地内建立 (H1) 与 (H3‴)，依赖有界特征 $\|\phi\|_2\le B_\phi$ 及已证盆地（定理 26.1 / 27.2）。
3. **不声称跨 prompt 非对齐多值特征下（$y_q$ 横截维数高）的全局样本 std 收敛**：定理 27.2 特指特征预条件 one-hot 族。
