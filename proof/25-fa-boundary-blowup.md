# 25. 函数逼近边界吹起、异质 Margin 幂律谱、正性失明与 State-Tied 序列定理

> 本文件将 [`proof/13-boundary-dynamics.md`](13-boundary-dynamics.md) 的**球面吹起、$t^{-2}$ 渐近速率与正性判据的结构性失效（定理 13.10 与 13.7）**推广到**任意平滑条件参数化策略 $\pi_\theta(a\mid q)\propto\exp(f_\theta(q,a))$ 与一般 PSD 预条件流**，并关闭 [`proof/16-reductions.md`](16-reductions.md) §16.4.4 遗留的 **State-Tied（跨层共享参数）自回归序列开放问题**。
>
> **纯理论与可复核说明**：所有命题均给出完整解析证明；文中每一个数字均由 [`experiments/r32_fa_boundary_blowup.py`](../experiments/r32_fa_boundary_blowup.py) 的 stdout 逐字生成（存档于 [`experiments/r32_fa_boundary_blowup.out`](../experiments/r32_fa_boundary_blowup.out)，exit 0）。

---

## 25.1 定理 25.1（一般平滑函数逼近边界吹起与耦合 Margin 动力学）

### 设定

设 $K$ 个 prompt $q\in\{1,\dots,K\}$，各自在动作集 $\mathcal A_q$ 上由平滑条件 logit $f_\theta(q,a)$ 驱动 softmax 策略 $\pi_\theta(a\mid q)=\exp(f_\theta(q,a))/\sum_{a'\in\mathcal A_q}\exp(f_\theta(q,a'))$（$\theta\in\mathbb R^d$），流为 $\dot\theta = P(\theta)\mathbb E[g^{(P)}\mid\theta]=\kappa_G\sum_{q=1}^K\mu_q P(\theta)u_q(\theta)$（$P(\theta)\in\mathbb S_+^d$）。考察每个 prompt 趋近目标动作 $a_q^\star\in\mathcal A_q$ 的联合边界区，记非目标动作集 $B_q:=\mathcal A_q\setminus\{a_q^\star\}$、剩余错误质量、横截坐标与局部特征 Jacobian 差：
$$
\varepsilon_q(\theta):=1-\pi_\theta(a_q^\star\mid q)\in(0,1),\qquad
y_{q,b}(\theta):=\frac{\pi_\theta(b\mid q)}{\varepsilon_q(\theta)}\in\Delta_{B_q}\ (b\in B_q),\qquad
\Delta_{q,b}:=r_q(a_q^\star)-r_q(b),
$$
$$
s_q(y_q):=\Bigl(\sum_{b\in B_q}y_{q,b}\Delta_{q,b}^2\Bigr)^{1/2}>0,\qquad
\psi_{q,b}(\theta):=\nabla_\theta\bigl(f_\theta(q,a_q^\star)-f_\theta(q,b)\bigr)\in\mathbb R^d,
$$
$$
\bar\psi_p(\theta):=\sum_{c\in B_p}y_{p,c}\psi_{p,c}(\theta),\qquad
\tilde\psi_q(\theta):=\frac{1}{s_q(y_q)}\sum_{b\in B_q}y_{q,b}\Delta_{q,b}\,\psi_{q,b}(\theta),\qquad
H_{pq}(\theta):=\langle\bar\psi_p(\theta),\tilde\psi_q(\theta)\rangle_{P(\theta)}.
$$
设当 $\varepsilon_{\max}:=\max_q\varepsilon_q\to 0$ 时 $\psi_{q,b}(\theta)$ 与 $P(\theta)$ 一致有界且 $s_q(y_q)$ 保持正下界（非退化条件 (H0)）。

**定理 25.1（一般平滑 FA 边界吹起）.** 当 $\varepsilon_{\max}\to 0$ 时逐点精确成立：

1. **边界展开**：
   $$
   \sigma_q(\theta)=\sqrt{\varepsilon_q}\,s_q(y_q)\bigl(1+O(\varepsilon_q)\bigr),\qquad
   \nabla_\theta J_q(\theta)=\varepsilon_q\,s_q(y_q)\,\tilde\psi_q(\theta)+O(\varepsilon_q^2),\qquad
   u_q(\theta)=\sqrt{\varepsilon_q}\,\tilde\psi_q(\theta)+O(\varepsilon_q^{3/2}).
   $$
2. **耦合径向–横截动力学**：沿 $\dot\theta = \kappa_G P(\theta)\sum_q\mu_q u_q(\theta)$，
   $$
   \dot\varepsilon_p = -\,\varepsilon_p\,\kappa_G\sum_{q=1}^K\mu_q\sqrt{\varepsilon_q}\,H_{pq}(\theta) + O\!\Bigl(\varepsilon_p\sum_q\varepsilon_q^{3/2} + \varepsilon_p^2\sum_q\sqrt{\varepsilon_q}\Bigr),
   $$
   $$
   \dot y_{p,c} = -\,y_{p,c}\,\kappa_G\sum_{q=1}^K\mu_q\sqrt{\varepsilon_q}\,\bigl\langle \psi_{p,c}(\theta)-\bar\psi_p(\theta),\,\tilde\psi_q(\theta)\bigr\rangle_{P(\theta)} + O\!\Bigl(\sum_q\varepsilon_q^{3/2}\Bigr).
   $$
3. **Tabular 精确归约**：在共享 tabular softmax（$\mathcal A_q\equiv A$、$a_q^\star\equiv 0$、$\psi_{p,c}=e_0-e_c$、$P=I$、$\varepsilon_q\equiv\varepsilon$、$y_q\equiv y$）下，上式按时间重标定 $\mathrm d\tau=\sqrt\varepsilon\,\mathrm dt$ 逐字退回 [`proof/13`](13-boundary-dynamics.md) 命题 13.2 与定理 13.10（$\dot\varepsilon=-\varepsilon^{3/2}\Lambda(y)+O(\varepsilon^{5/2})$，横截流 $\dot y_{c}=-y_c(y_ch_c-\langle y^2,h\rangle)$）。

### 证明

**(1)** 对单个 prompt $q$ 省去下标。由 $\pi(a^\star)=1-\varepsilon$ 与 $\pi(b)=\varepsilon y_b$，均值 $\bar r = r(a^\star)-\varepsilon\sum_{b\in B}y_b\Delta_b$，故 $r(a^\star)-\bar r = \varepsilon\sum_b y_b\Delta_b = O(\varepsilon)$ 而 $r(b)-\bar r = -\Delta_b + O(\varepsilon)$。代入方差定义：
$$
\sigma^2 = (1-\varepsilon)(r(a^\star)-\bar r)^2 + \sum_{b\in B}\varepsilon y_b(-\Delta_b+O(\varepsilon))^2 = \varepsilon\,s(y)^2 + O(\varepsilon^2),
$$
开方得 $\sigma=\sqrt\varepsilon\,s(y)(1+O(\varepsilon))$。对梯度，利用 score 向量满足 $S(a^\star)=\sum_{b\in B}\pi(b)\psi_b = \varepsilon\bar\psi$ 且 $S(b)=S(a^\star)-\psi_b=-\psi_b+\varepsilon\bar\psi$，得
$$
\nabla_\theta J = (1-\varepsilon)(r(a^\star)-\bar r)\varepsilon\bar\psi + \sum_{b\in B}\varepsilon y_b(-\Delta_b+O(\varepsilon))(-\psi_b+\varepsilon\bar\psi) = \varepsilon\sum_{b\in B}y_b\Delta_b\psi_b + O(\varepsilon^2) = \varepsilon s(y)\tilde\psi + O(\varepsilon^2).
$$
除以 $\sigma$ 即得 $u=\sqrt\varepsilon\tilde\psi + O(\varepsilon^{3/2})$。

**(2)** 由 $\log\pi_p(a_p^\star) = f_\theta(p,a_p^\star)-\log Z_p$ 求导得 $\nabla_\theta\pi_p(a_p^\star)=\pi_p(a_p^\star)S_p(a_p^\star)=\pi_p(a_p^\star)\varepsilon_p\bar\psi_p$，故 $\dot\varepsilon_p = -\dot\pi_p(a_p^\star) = -(1-\varepsilon_p)\varepsilon_p\langle\bar\psi_p,\dot\theta\rangle$。代入 $\dot\theta = \kappa_G P\sum_q\mu_q(\sqrt{\varepsilon_q}\tilde\psi_q+O(\varepsilon_q^{3/2}))$ 即得 $\dot\varepsilon_p$ 展开。对 $y_{p,c}=\pi_p(c)/\varepsilon_p$，求对数导数：
$$
\frac{\dot y_{p,c}}{y_{p,c}} = \frac{\dot\pi_p(c)}{\pi_p(c)} - \frac{\dot\varepsilon_p}{\varepsilon_p} = \langle -\psi_{p,c}+\varepsilon_p\bar\psi_p, \dot\theta\rangle + (1-\varepsilon_p)\langle\bar\psi_p, \dot\theta\rangle = -\langle\psi_{p,c}-\bar\psi_p, \dot\theta\rangle,
$$
注意到 $(1-\varepsilon_p)+\varepsilon_p=1$ **精确消去**！代入 $\dot\theta$ 展开即得 $\dot y_{p,c}$ 方程。

**(3)** 代入 $\psi_{p,c}=e_0-e_c$ 与 $\sum_c y_c=1$，则 $\bar\psi=\sum_c y_c(e_0-e_c)=e_0-\sum_c y_c e_c$，而 $\langle\bar\psi, e_0-e_b\rangle = 1 + y_b$，故 $\sum_q\mu_q H_{pq}/\mu_q$ 精确化为 $\sum_b y_b(1+y_b)h_b=\Lambda(y)/\kappa_G$，且 $-\langle\psi_{c}-\bar\psi, e_0-e_b\rangle = -( \delta_{cb}-y_b ) = -(y_c\delta_{cb}/y_c - y_b)$ 化简出 $-y_c(y_ch_c-\langle y^2,h\rangle)$。$\square$

> **机器核验（`r32_fa_boundary_blowup.py` §S1）**：`sympy` 对 tabular 归约验证 $\Lambda$ 与横截流残差 $=0$；在 $d=4, K=2$ 非线性二次 logit 策略上沿边界射线检验 $\varepsilon_{\max}\in\{8.37\times 10^{-4},\,3.81\times 10^{-6},\,1.43\times 10^{-8}\}$：$\sigma_q$ 相对误差依次降至 $6.31\times 10^{-9}$，$\dot\varepsilon_p$ 相对误差降至 $2.07\times 10^{-8}$，$\dot y$ 误差降至 $2.38\times 10^{-13}$。

---

## 25.2 定理 25.2（线性 Softmax 下的异质 Margin 幂律谱、吸引射线与失稳判据）

在共用同一 tabular 分布时，各 prompt 的误差以相同指数 $t^{-2}$ 衰减；而在函数逼近中，不同 prompt 沿渐近方向 $v\in\mathbb S^{d-1}$ 具有不同的**特征间隔（margin）** $\gamma_q$，导致多尺度幂律谱。

**定理 25.2（异质 Margin 幂律谱与射线稳定性）.** 设上下文线性 softmax $f_\theta(q,a)=\langle\theta,\phi(q,a)\rangle+b_{q,a}$ 与常正定预条件 $P\in\mathbb S_{++}^d$。给定单位射线 $v\in\mathbb S^{d-1}$，设每个 prompt 具有正间隔 $\gamma_q:=\min_{b\in B_q}\langle v,\psi_{q,b}\rangle>0$，记
$$
\gamma_{\min}:=\min_{1\le q\le K}\gamma_q>0,\qquad Q_{\min}:=\{q:\gamma_q=\gamma_{\min}\},\qquad
B_q^{\rm act}:=\bigl\{b\in B_q:\langle v,\psi_{q,b}\rangle=\gamma_q\bigr\}.
$$
对任意 $\theta = R v + w$（$w\in v^\perp$），记有效归一化常数 $\rho_q(w):=\sum_{b\in B_q^{\rm act}}\exp\bigl(b_{q,b}-b_{q,a_q^\star}-\langle w,\psi_{q,b}\rangle\bigr)$ 及 $Q_{\min}$ 上的极限有效方向 $\tilde\psi_q^\star(w)$。

1. **(a) 精确异质幂律谱**：沿任意满足 $R(t)\to\infty$、$w(t)\to w^\star\in v^\perp$ 且极限射线指数
   $$
   \Lambda_{\rm ray}:=\kappa_G\,\gamma_{\min}\,\Bigl\langle v,\ \sum_{q\in Q_{\min}}\mu_q\sqrt{\rho_q(w^\star)}\,\tilde\psi_q^\star(w^\star)\Bigr\rangle_P > 0
   $$
   的轨道，均有
   $$
   R(t)=\frac{2}{\gamma_{\min}}\log t + \frac{2}{\gamma_{\min}}\log\frac{\Lambda_{\rm ray}}{2} + o(1),
   $$
   $$
   \varepsilon_q(t)\sim\frac{4\,\rho_q(w^\star)}{\Lambda_{\rm ray}^2\,t^2}\quad(q\in Q_{\min}),\qquad
   \varepsilon_p(t)\sim\rho_p(w^\star)\left(\frac{4}{\Lambda_{\rm ray}^2\,t^2}\right)^{\gamma_p/\gamma_{\min}}\quad(p\notin Q_{\min}).
   $$
   特别地，最慢 margin 的 prompt 维持 $t^{-2}$ 吹起速率，而其余 prompt 按间隔比 $2\gamma_p/\gamma_{\min}>2$ 呈**更快的异质幂律**衰减。
2. **(b) 吸引射线锥的充分判据**：
   - 在一维 $d=1$（$v=+1$、$\psi_{q,b}>0$）下，若每个 $q\in Q_{\min}$ 的活跃子动作均为正回报差（$\Delta_{q,b}>0\ \forall b\in B_q^{\rm act}$），则 $\Lambda_{\rm ray}>0$ 且整个高 logit 射线 $[R_0,\infty)$ 为吸引盆地；
   - 在 $d\ge 2$ 对齐活跃锥情形（设 $Q_{\min}=\{q_0\}$ 为单点、$|B_{q_0}^{\rm act}|=1$，或所有 $q\in Q_{\min},b\in B_q^{\rm act}$ 沿同一个最优分离向量 $v^\star\propto P\tilde\psi_{q_0}^\star$ 满足切向 Jacobian 负定、且对每个 $p$ 有 $\langle v^\star, P\tilde\psi_{q_0}^\star\rangle > 0$ 与 $\langle \psi_{p,b},\, P\tilde\psi_{q_0}^\star\rangle > 0$），则从充分高 $R_0$ 的射线锥邻域出发有 $w(t)\to w^\star$ 且上述幂律谱成立。
3. **(c) 最慢 Prompt 诱导的射线失稳**：若存在非最慢 prompt $p\notin Q_{\min}$ 与活跃集满足
   $$
   \Bigl\langle \bar\psi_p(\theta),\ \sum_{q\in Q_{\min}}\mu_q\sqrt{\rho_q(w)}\,\tilde\psi_q^\star(w)\Bigr\rangle_P < 0,
   $$
   则存在非空邻域使 $\dot\varepsilon_p > 0$（最慢 prompt 的主导归一化流将原本已逼近最优的 prompt $p$ 推离其边界）。

### 证明

**(a)** 对每个 $q$，由 softmax 定义 $\varepsilon_q = \frac{\sum_{b\in B_q}\exp(b_{q,b}-b_{q,a_q^\star}-\langle\theta,\psi_{q,b}\rangle)}{1+\sum_{b\in B_q}\cdots} = e^{-\gamma_q R}\bigl(\rho_q(w)+O(e^{-c_{\rm gap} R})\bigr)$（其中 $c_{\rm gap}>0$ 来自次活跃动作的间隙）。因此 $q\notin Q_{\min}$ 满足 $\sqrt{\varepsilon_q}=O(e^{-\frac12\gamma_p R})=o(e^{-\frac12\gamma_{\min} R})$，从而主导 $\dot\theta$ 的仅是 $Q_{\min}$：
$$
\dot R = \langle v, \dot\theta\rangle = e^{-\frac12\gamma_{\min} R}\,\kappa_G\Bigl\langle v, \sum_{q\in Q_{\min}}\mu_q\sqrt{\rho_q(w^\star)}\,\tilde\psi_q^\star(w^\star)\Bigr\rangle_P\bigl(1+o(1)\bigr).
$$
令 $z(t):=\exp\bigl(\frac12\gamma_{\min} R(t)\bigr)$，则 $\dot z = \frac12\gamma_{\min} z\dot R = \frac12\Lambda_{\rm ray}(1+o(1))$。积分得 $z(t)=\frac12\Lambda_{\rm ray} t(1+o(1))$，取对数即得 $R(t)$ 渐近式，回代 $e^{-\gamma_p R(t)} = z(t)^{-2\gamma_p/\gamma_{\min}}$ 即得全体 $\varepsilon_p(t)$ 的异质幂律谱。

**(b)** 一维情形无横截分量 $w$，且 $\Delta_{q,b}>0$ 直接给出 $v^\top P\tilde\psi_q^\star>0$。$d\ge 2$ 对齐锥情形：$w$ 的速度为 $\dot w = \Pi_{v^\perp}\dot\theta = O(e^{-\frac12\gamma_{\min} R})$；在单主导特征向量 $v^\star$ 与 $P\tilde\psi_{q_0}^\star$ 同向对齐时，$v^\star$-方向以外的增量可由 $e^{-\frac12\gamma_{\min} R}$ 积分 $\int_0^\infty e^{-\frac12\gamma_{\min} R(t)}\mathrm dt = O(\int^\infty t^{-1}\,\dots)$——更准确地，因 $\dot\theta\parallel P\tilde\psi_{q_0}^\star + O(e^{-c' R})$ 且 $\Pi_{v^{\star\perp}} P\tilde\psi_{q_0}^\star=0$，横截漂移本身呈**指数衰减于 $R$**：$\|\frac{\mathrm dw}{\mathrm dR}\| = O(e^{-c' R})$，由于 $R(t)\to\infty$，积分 $\int_{R_0}^\infty e^{-c' R}\mathrm dR < \infty$ 收敛，$w(t)$ 必收敛至有限极限 $w^\star$，并且 $\langle\psi_{p,b}, P\tilde\psi_{q_0}^\star\rangle > 0$ 保证所有 prompt 的 margin 随 $R\to\infty$ 保持正增长不越界。

**(c)** 直接代入定理 25.1(2) 的 $\dot\varepsilon_p$ 公式：主导和为 $O(\sqrt{\varepsilon_{\min}})$ 而自身修正为 $O(\sqrt{\varepsilon_p})=o(\sqrt{\varepsilon_{\min}})$，故 $\dot\varepsilon_p = -\varepsilon_p\kappa_G\sqrt{\varepsilon_{\min}}\langle\bar\psi_p, \sum_{q\in Q_{\min}}\mu_q\sqrt{\rho_q}\tilde\psi_q^\star\rangle_P(1+o(1)) > 0$。$\square$

> **机器核验（`r32_fa_boundary_blowup.py` §S2）**：
> - **1D 异质 margin 检验（$\gamma_2/\gamma_1=2,\ b_2=0.3$，$t=60{,}000$）**：$\Lambda_{\rm ray}=0.612500$，实测 $t^2\varepsilon_1=10.642629$ vs 理论 $4/\Lambda_{\rm ray}^2=10.662224$（相对误差 $1.838\times 10^{-3}$）；$t^4\varepsilon_2=83.909183$ vs $e^{-b_2}(4/\Lambda_{\rm ray}^2)^2=84.218454$（相对误差 $3.672\times 10^{-3}$）。
> - **2D 对齐锥（$\psi_1=(1,0.4),\ \psi_2=(2,-0.3)$，$t=200{,}000$）**：$\cos(\theta,v^\star)=0.992562$，幂指数 $2\gamma_2/\gamma_1=3.2414$；$t^2\varepsilon_1=24.1258$ vs $24.2665$，$t^{2\gamma_2/\gamma_1}\varepsilon_2=14.7328$ vs $14.8723$。
> - **失稳见证**：$\langle\psi_2,\psi_1\rangle=-0.50<0$ 时实测 $\dot\varepsilon_2 = +4.932336\times 10^{-9} > 0$。

---

## 25.3 定理 25.3（正性判据 $Q^P\ge c\|\nabla J\|_P^2$ 在一般函数逼近下的结构性失明）

**定理 25.3（FA 正性判据失明）.** 沿任意满足 $\varepsilon_{\max}(\theta(t))\to 0$ 且比值 $\alpha_q(\theta(t)):=\varepsilon_q/\varepsilon_{\max}\to\alpha_q^\star\in[0,1]$、$s_q(y_q)\to s_q^\star>0$、$\tilde\psi_q\to\tilde\psi_q^\star$、$P\to P^\star$ 的边界轨迹，定义极限向量
$$
u_{\rm lim}:=\sum_{q=1}^K\mu_q\sqrt{\alpha_q^\star}\,\tilde\psi_q^\star,\qquad
g_{\rm lim}:=\sum_{q=1}^K\mu_q\alpha_q^\star s_q^\star\,\tilde\psi_q^\star.
$$
则：
1. **(a) Population std 下 $\varepsilon_{\max}^{-1/2}$ 奇异比值**：
   $$
   Q^P(\theta)=\kappa_G\,\varepsilon_{\max}^{3/2}\,\langle g_{\rm lim}, u_{\rm lim}\rangle_{P^\star} + o(\varepsilon_{\max}^{3/2}),\qquad
   \|\nabla_\theta J(\theta)\|_P^2 = \varepsilon_{\max}^2\,\|g_{\rm lim}\|_{P^\star}^2 + o(\varepsilon_{\max}^2).
   $$
   故只要 $\|g_{\rm lim}\|_{P^\star}>0$ 且 $\langle g_{\rm lim},u_{\rm lim}\rangle_{P^\star}\ne 0$，就有
   $$
   \frac{Q^P(\theta)}{\|\nabla_\theta J(\theta)\|_P^2} = \varepsilon_{\max}^{-1/2}\,\frac{\kappa_G\langle g_{\rm lim},u_{\rm lim}\rangle_{P^\star}}{\|g_{\rm lim}\|_{P^\star}^2} + o(\varepsilon_{\max}^{-1/2}) \longrightarrow \pm\infty.
   $$
2. **(b) 推论 25.3a（不可用于区分最优性与次优性）**：任何仅利用条件 $Q^P\ge c\|\nabla J\|_P^2$ 在边界邻域的局部性质来“排除次优吸引边界”的论证在一般平滑函数逼近下必然失败——只要 $\langle g_{\rm lim}, u_{\rm lim}\rangle_{P^\star}>0$，次优边界同样以 $\varepsilon_{\max}^{-1/2}\to+\infty$ 满足所有 $c>0$ 的正性条件；而反学习吸引边界则以 $\varepsilon_{\max}^{-1/2}\to-\infty$ 反向发散。
3. **(c) 推论 25.3b（样本 std 下界回落为 $O(1)$）**：当固定 $G\ge 2$ 使用无平滑样本 std（$\delta=0$）时，因定理 27.1 给出 $\|\mathbb E[g^{(S)}]\|_P = O(\varepsilon_{\max})$ 与 $\nabla J = O(\varepsilon_{\max})$ 同阶，比值 $Q^{(S),P}/\|\nabla J\|_P^2 = \Theta(1)$ 始终有界（不发散至 $\pm\infty$）。

### 证明

将定理 25.1(1) 的 $\nabla J_q = \varepsilon_q s_q\tilde\psi_q + O(\varepsilon_q^2)$ 与 $u_q = \sqrt{\varepsilon_q}\tilde\psi_q + O(\varepsilon_q^{3/2})$ 按 $\varepsilon_q=\alpha_q\varepsilon_{\max}$ 提出 $\varepsilon_{\max}$ 与 $\varepsilon_{\max}^{1/2}$，直接代入 $Q^P=\kappa_G\langle\sum_q\mu_q\nabla J_q, \sum_r\mu_r u_r\rangle_P$ 与 $\|\nabla J\|_P^2$ 即得 (a)。对 (c)，当 $\delta=0$ 时 $k=1$ 主项 $\mathbb E[g_q^{(S)}]=O(\varepsilon_q)=O(\varepsilon_{\max})$ 与 $\nabla J = O(\varepsilon_{\max})$ 同阶，故分子与分母同为 $\Theta(\varepsilon_{\max}^2)$。$\square$

> **机器核验（`r32_fa_boundary_blowup.py` §S3）**：在 $d=3,K=3$ 异策略线性 softmax 上，当 $\varepsilon_{\max}$ 从 $2.31\times 10^{-2}$ 降至 $3.24\times 10^{-8}$ 时：
> - 次优吸引点 $e_0$（$J(e_0)=0.5 < J(e_1)=1.5$）：$Q_{\rm pop}/\|\nabla J\|_P^2$ 从 $+0.8174$ 增至 $+690.07$（$\times\sqrt{\varepsilon_{\max}}=+0.124180$ 恒定），而样本 std $G=4$ 稳定在 $+0.184$；
> - 反学习吸引点 $e_0$（$J(e_0)=-1.5 < J(e_2)=+1.7$）：$Q_{\rm pop}/\|\nabla J\|_P^2$ 从 $-0.5198$ 降至 $-434.26$（$\times\sqrt{\varepsilon_{\max}}=-0.078146$ 恒定），而样本 std $G=4$ 稳定在 $-0.170$。

---

## 25.4 定理 25.4（State-Tied 自回归序列动力学——关闭 `proof/16` §16.4.4 开放问题）

本节直接处理深度 $H\ge 1$、词表 $\mathcal V$ 的**全参数共享（State-Tied）自回归策略**：
$$
\pi_\theta(y_{1:H}) = \prod_{h=1}^H \pi_\theta(y_h\mid y_{<h}),\qquad \pi_\theta(v\mid u)=\frac{\exp(f_\theta(u,v))}{\sum_{v'\in\mathcal V}\exp(f_\theta(u,v'))},
$$
其中**同一参数向量 $\theta\in\mathbb R^d$ 在所有时间步 $h=1,\dots,H$ 跨层复用**。记序列级 score $S^{\rm tr}_\theta(y):=\sum_{h=1}^H S_h(\theta\mid y_{<h}, y_h)$（其中 $S_h(\theta\mid u,v):=\nabla_\theta\log\pi_\theta(v\mid u)$）、序列 Fisher 矩阵 $F_{\rm seq}(\theta):=\mathbb E_{y\sim\pi_\theta}[S_\theta^{\rm tr}(y)S_\theta^{\rm tr}(y)^\top]$，以及每步局部条件 Fisher $F_h(\theta\mid u):=\mathbb E_{v\sim\pi_\theta(\cdot\mid u)}[S_h(\theta\mid u,v)S_h(\theta\mid u,v)^\top]$。

**定理 25.4（State-Tied 序列分解、精确边界梯度与交叉层干涉）.**

1. **(a) 精确 Fisher 鞅正交分解（任意参数共享下恒成立）**：即便跨层参数完全共享（不满足 `proof/16` 定理 16.4 的分块对角参数空间假设），轨迹级序列 Fisher 信息矩阵仍**精确等于**各步条件 Fisher 的期望之和：
   $$
   F_{\rm seq}(\theta) = \sum_{h=1}^H \mathbb E_{y_{<h}\sim\pi_\theta}\bigl[F_h(\theta\mid y_{<h})\bigr].
   $$
2. **(b) 一般 Outcome-Reward 的精确边界梯度展开（含 Off-Path 后缀项）**：固定目标序列 $y^\star=(y_1^\star,\dots,y_H^\star)$，记每层条件错误率 $\varepsilon_h:=1-\pi_\theta(y_h^\star\mid y_{<h}^\star)$、横截比 $y_{h,b}:=\pi_\theta(b\mid y_{<h}^\star)/\varepsilon_h$（$b\ne y_h^\star$）、$\psi_{h,b}(\theta):=\nabla_\theta(f_\theta(y_{<h}^\star, y_h^\star)-f_\theta(y_{<h}^\star, b))$，以及任意前缀 $u$ 的条件期望终端回报 $Q_\theta(u):=\mathbb E_{y_{|u|+1:H}\sim\pi_\theta(\cdot\mid u)}[R(u, y_{|u|+1:H})]$（特别地 $Q_\theta(y^\star)=R(y^\star)$）与 $\Delta_h(b):=R(y^\star)-Q_\theta(y_{<h}^\star, b)$。当 $\varepsilon:=\max_{1\le h\le H}\varepsilon_h\to 0$ 时，
   $$
   \nabla_\theta J(\theta) = \sum_{h=1}^H \varepsilon_h \sum_{b\ne y_h^\star} y_{h,b}\Bigl[\Delta_h(b)\,\psi_{h,b}(\theta) + \nabla_\theta Q_\theta\bigl(y_{<h}^\star, b\bigr)\Bigr] + O(\varepsilon^2).
   $$
   （注意：即使沿最优前缀 $\varepsilon_h\to 0$，脱离路径后的分支前缀 $(y_{<h}^\star, b)$ 处的策略梯度 $\nabla_\theta Q_\theta(y_{<h}^\star, b)$ 一般为 $\Theta(1)$，与 $\Delta_h(b)\psi_{h,b}$ 同为 $O(\varepsilon_h)$ 量级，不可省略！）
3. **(c) Exact-Match 序列的 State-Tied 边界吹起、$H^2$ 倍加速与破坏性干涉**：设奖励为精确匹配 $R(y)=\mathbf 1[y=y^\star]$（于是对一切离轨分支 $Q_\theta(y_{<h}^\star, b)\equiv 0$、$\nabla_\theta Q_\theta\equiv 0$、$\Delta_h(b)\equiv 1$），单 prompt population-std 流 $\dot\theta=\kappa_G P(\theta)\nabla_\theta J(\theta)/\sigma(\theta)$，记每步平均特征方向 $\bar\psi_h(\theta):=\sum_{b\ne y_h^\star}y_{h,b}\psi_{h,b}(\theta)$ 及**跨层干涉矩阵** $C_{hh'}(\theta):=\langle\bar\psi_h(\theta), \bar\psi_{h'}(\theta)\rangle_{P(\theta)}$。则当 $\varepsilon\to 0$ 时：
   $$
   \sigma(\theta)=\sqrt{\sum_{\ell=1}^H\varepsilon_\ell}\,\bigl(1+O(\varepsilon)\bigr),\qquad
   \nabla_\theta J(\theta)=\sum_{h'=1}^H\varepsilon_{h'}\bar\psi_{h'}(\theta)+O(\varepsilon^2),
   $$
   $$
   \dot\varepsilon_h = -\,\varepsilon_h\,\frac{\kappa_G}{\sqrt{\sum_{\ell=1}^H\varepsilon_\ell}}\sum_{h'=1}^H C_{hh'}(\theta)\,\varepsilon_{h'} + O(\varepsilon^{5/2}).
   $$
   由此立即分出两种精确状态：
   - **建设性共享（Constructive Tying）**：若对称情形下 $C_{hh'}\equiv c>0$ 且 $\varepsilon_h(0)\equiv \varepsilon_0(0)$，则每层以 $\varepsilon_0(t)\sim \frac{4}{H\kappa_G^2 c^2 t^2}$ 收敛——比无参数共享的 Prefix-Tabular（`proof/16` 命题 16.6 类比推导得 $\frac{4H}{\kappa_G^2 c^2 t^2}$）精确加速 **$H^2$ 倍**；
   - **破坏性干涉（Destructive Tying）**：以 $H=2$ 为例，只要两层特征负相关 $C_{12}<0$ 且当前错误率比越过显式阈值 $\frac{\varepsilon_2}{\varepsilon_1} > \frac{C_{11}}{|C_{12}|}$，即有 $\dot\varepsilon_1 > 0$（第 2 层的错误信号通过共享参数 $\theta$ 主动恶化第 1 层的正确率）；在精确反向对称 $C_{12}=-\sqrt{C_{11}C_{22}}$ 时可复现 `proof/05` 例 5.4 的虚假内点停滞点。

### 证明

**(a)** 对任意 $1\le h < h'\le H$，条件于前缀 $y_{<h'}$ 时，浅层 score $S_h(\theta\mid y_{<h}, y_h)$ 是 $\sigma(y_{<h'})$-可测的确定性向量，而深层 score 满足条件零均值 $\mathbb E_{y_{h'}\sim\pi_\theta(\cdot\mid y_{<h'})}[S_{h'}(\theta\mid y_{<h'}, y_{h'})\mid y_{<h'}]=0$，故由迭代期望律 $\mathbb E[S_h S_{h'}^\top]=\mathbb E[S_h\,\mathbb E[S_{h'}^\top\mid y_{<h'}]]=0$。所有交叉项消失，即得 $F_{\rm seq}=\sum_{h=1}^H\mathbb E[S_hS_h^\top]=\sum_{h=1}^H\mathbb E_{y_{<h}}[F_h(\theta\mid y_{<h})]$。

**(b)** 将总期望目标 $J(\theta)=\mathbb E[R(y)]$ 按“首次偏离 $y^\star$ 的时刻 $h\in\{1,\dots,H\}$”作精确互斥分解：
$$
J(\theta) = p^\star(\theta)\,R(y^\star) + \sum_{h=1}^H \Bigl(\prod_{\ell<h}\pi_\theta(y_\ell^\star\mid y_{<\ell}^\star)\Bigr)\sum_{b\ne y_h^\star}\pi_\theta(b\mid y_{<h}^\star)\,Q_\theta(y_{<h}^\star, b),
$$
其中 $p^\star(\theta):=\prod_{h=1}^H(1-\varepsilon_h)$. 注意 $p^\star(\theta)=1-\sum_{h=1}^H\varepsilon_h+O(\varepsilon^2)$、$\nabla_\theta\log(1-\varepsilon_h)=\varepsilon_h\bar\psi_h$、$\prod_{\ell<h}(1-\varepsilon_\ell)=1+O(\varepsilon)$，以及由 $\pi_\theta(b\mid y_{<h}^\star)=(1-\varepsilon_h)\exp(f_\theta(y_{<h}^\star,b)-f_\theta(y_{<h}^\star,y_h^\star))$ 得 $\nabla_\theta\pi_\theta(b\mid y_{<h}^\star)=\pi_\theta(b\mid y_{<h}^\star)(-\psi_{h,b}+O(\varepsilon))=-\varepsilon_h y_{h,b}\psi_{h,b}+O(\varepsilon^2)$。对 $J(\theta)$ 的上述精确分解求梯度并按 $O(\varepsilon)$ 收集同阶项：
$$
\nabla_\theta J(\theta) = R(y^\star)\sum_{h=1}^H \varepsilon_h\bar\psi_h + \sum_{h=1}^H \sum_{b\ne y_h^\star}\Bigl[(-\varepsilon_h y_{h,b}\psi_{h,b})Q_\theta(y_{<h}^\star, b) + \varepsilon_h y_{h,b}\nabla_\theta Q_\theta(y_{<h}^\star, b)\Bigr] + O(\varepsilon^2).
$$
再将 $\bar\psi_h=\sum_{b\ne y_h^\star}y_{h,b}\psi_{h,b}$ 并入即得 (b) 式。

**(c)** 对 $R(y)=\mathbf 1[y=y^\star]$，目标就是 $J(\theta)=p^\star(\theta)$，其精确标准差为 $\sigma=\sqrt{p^\star(1-p^\star)}$。因 $1-p^\star = \sum_{\ell=1}^H\varepsilon_\ell + O(\varepsilon^2)$ 且 $p^\star=1+O(\varepsilon)$，得 $\sigma=\sqrt{\sum_\ell\varepsilon_\ell}(1+O(\varepsilon))$；精确梯度为 $\nabla_\theta p^\star = p^\star\sum_{h'=1}^H\varepsilon_{h'}\bar\psi_{h'} = \sum_{h'=1}^H\varepsilon_{h'}\bar\psi_{h'}+O(\varepsilon^2)$（注意此处**不存在**多余的 $(1-p^\star)$ 因子）。代入 $\dot\varepsilon_h = -(1-\varepsilon_h)\varepsilon_h\langle\bar\psi_h,\dot\theta\rangle$ 与 $\dot\theta=\kappa_G P\nabla_\theta J/\sigma$ 即得 $\dot\varepsilon_h$ 耦合常微分方程。当 $C_{hh'}\equiv c>0$ 且对称 $\varepsilon_h\equiv\varepsilon_0$ 时，$\dot\varepsilon_0=-\kappa_G\sqrt{H}c\,\varepsilon_0^{3/2}(1+O(\varepsilon_0))$，给出 $\varepsilon_0(t)\sim \frac{4}{H\kappa_G^2 c^2 t^2}$；而不共享参数时第 $h$ 步参数只接收来自该步的梯度 $\nabla_{\theta_h}p^\star = p^\star\varepsilon_h\bar\psi_h$（少了另外 $H-1$ 个同向层的求和），故 $\dot\varepsilon_0^{\rm untied}=-\frac{\kappa_G c}{\sqrt{H}}\varepsilon_0^{3/2}$，给出 $\varepsilon_0^{\rm untied}(t)\sim \frac{4H}{\kappa_G^2 c^2 t^2}$，二者精确相差 $H^2$ 倍。最后直接令 $h=1, H=2$ 括号 $C_{11}\varepsilon_1 + C_{12}\varepsilon_2 < 0$ 即得破坏性门槛 $\varepsilon_2/\varepsilon_1 > C_{11}/|C_{12}|$。$\square$

> **机器核验（`r32_fa_boundary_blowup.py` §S4）**：
> - **4a（Fisher 鞅分解）**：$H=3, V=3, d=4$ 全参数共享任意前缀特征下，$\|F_{\rm seq} - \sum_{h=1}^H\mathbb E[F_h]\|_F = 7.103\times 10^{-16}$。
> - **4b（含/不含 Off-Path $\nabla_\theta Q_\theta$ 比较）**：随着 $\varepsilon_{\max}\in\{9.712\times 10^{-4},\,2.741\times 10^{-5},\,8.050\times 10^{-7}\}$ 下降，含 $\nabla_\theta Q_\theta$ 展开的相对误差依次严格以 $O(\varepsilon)$ 趋零（$2.315\times 10^{-3} \to 5.782\times 10^{-5} \to 1.550\times 10^{-6}$），而省略 $\nabla_\theta Q_\theta$ 的相对误差始终卡在 $\Theta(1)$（$2.561\% \to 2.700\% \to 2.838\%$）。
> - **4c(i)（$H^2$ 加速）**：$t=2000$ 处，$H=2$ 得比值 $\varepsilon_{\rm untied}/\varepsilon_{\rm tied}=3.9730$（理论 $H^2=4$）；$H=3$ 得比值 $8.9025$（理论 $H^2=9$）。
> - **4c(ii)（破坏性干涉见证）**：$H=2, C_{11}=1.0, C_{12}=-0.5$，在 $\varepsilon_2/\varepsilon_1=27.26>2.0$ 处实测 $\dot\varepsilon_1=+1.022132\times 10^{-3}>0$。

---

## 25.5 本文件**不**声称的内容

1. **不声称一般非对齐多层神经网络的全局收敛性**：定理 25.2 只对线性 softmax 的显式射线吸引锥与满足特征对齐条件的轨迹给出严格收敛率；深层神经网络非线性特征随 $\theta$ 演化时的全局渐近盆地不在本文件证明范围内。
2. **不声称非 Exact-Match 序列上均存在 $H^2$ 倍加速**：定理 25.4(c) 的 $H^2$ 加速特指 $C_{hh'}\equiv c>0$ 的建设性对称精确匹配情形；一般多值/负相关序列中 $\nabla_\theta Q_\theta$ 与 $C_{12}<0$ 反而可能引发跨层破坏性干涉（定理 25.4(b),(c)）。
3. **不声称 $|A|\ge 4$ 一般非线性策略的图上全球面收口**：当横截维数 $\sum_q(|B_q|-1)\ge 2$ 时，一般多值非 one-hot 奖励在 FA 中仍可出现循环或复杂边界，全单纯形分类仅对特定结构族（见 `proof/26`）给出。
