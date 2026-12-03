# 15. 从 population std 迁移到样本 std：逐路径恒等式、符号迁移定理与有限 $G$ 的反转

> 本文件回答 `reviews/review-r2.md` 的 P1-3 与 `reviews/sage-a1.md` 的 Q1。
>
> **结论**：
> 1. **逐路径恒等式**（定理 15.1）：$\langle g_q,\Pi r_q\rangle=\frac{w_q}{G}\bigl[\sum_i\pi_{a_i}x_i^2-\frac1G(\sum_ix_i)(\sum_i\pi_{a_i}x_i)\bigr]$。**$\pi$ 均匀时**它等于 $w_qs_q^2/|A|\ge0$——单 prompt **逐路径**永不反向。**但 $\pi$ 非均匀时可以 $<0$**（命题 15.3 的 4 动作反例，值 $-597/722$），所以 `review-r2.md` 那句"对任意 $G$、任意 $\delta\ge0$ 逐路径成立"**只在均匀 $\pi$ 下成立**。
> 2. **符号迁移定理**（定理 15.4）：在"置换 $\times$ 缩放"结构下 $\mathbb E[g_q]=\kappa_Gv_q$ 且 $\kappa_G>0$，因此 $\operatorname{sgn}Q$ 与 $\cos_\pi$ 对**所有** $G$ 都一样。这使 `proof/11` §11.5 的符号从"$G=2,\dots,10$ 的数值"升级为定理，并解释了 $\cos_\pi\equiv-0.6810815$ 的 $G$-无关性（第一轮脚本 $G=6$ 行是 bug）。
> 3. **有限 $G$ 偏置的三阶矩展开**（定理 15.5）：$\mathbb E[g_q]=\frac{\Pi r_q}{\sigma_q}-\frac{\Pi((r_q-\bar r_q)^3)}{2G\sigma_q^3}+\frac{3\,\Pi r_q\,\operatorname{Var}_\pi((r_q-\bar r_q)^2)}{8G\sigma_q^5}+O(G^{-2})$。**注意有第四项**：sage/主控给的二项式漏了四阶矩项（§15.5 的数值表给出证据）。
> 4. **$G=3$ 显式有理反例**（定理 15.6）：$\pi=(\frac23,\frac16,\frac16)$、$r_1=(-2,0,-3)$、$r_2=(-3,-5,4)$、$\mu=(\frac{13}{20},\frac7{20})$，$G=3$、$\delta=0$：$Q_{\rm pop}=+0.0277614>0$ 而 $Q_{\rm samp}=-0.0084785<0$，两者都由有理数区间算术**严格证明**（非浮点）。反转只在 $G\le4$ 出现，$G\ge5$ 恢复为正。

---

## 15.0 设定（单 prompt、样本 std）

固定 $\theta$、一个 prompt（省略下标 $q$），奖励向量 $r\in\mathbb R^A$、$\pi=\pi_\theta$ 内点、$\bar r=\pi^\top r$、$x(a):=r(a)-\bar r$、$\sigma=\|x\|_\pi$、$u:=\Pi r=Dx$。抽 $G$ 个动作 $a_1,\dots,a_G\stackrel{\mathrm{iid}}{\sim}\pi$，$R_i=r(a_i)$、$\bar R=\frac1G\sum_iR_i$、$X_i:=R_i-\bar r$、$\bar X=\frac1G\sum_iX_i=\bar R-\bar r$，

$$
s^2:=\frac1G\sum_i(R_i-\bar R)^2=\frac1G\sum_i(X_i-\bar X)^2,\qquad w:=\frac{1}{s+\delta}\ (\delta\ge0),
$$

$$
g:=w\cdot\frac1G\sum_{i=1}^G(R_i-\bar R)\,S_i,\qquad S_i=e_{a_i}-\pi .
$$

退化群组（$s=0$，"所有采样动作的奖励相同"）按 GRPO 的实现取 advantage $=0$（即 $g=0$）；下文的所有"逐路径"陈述都对该约定成立（$s=0$ 时右端也是 $0$）。

**注 15.0'（口径）** 本节 $g$ 的定义包含 $\frac1G\sum_i$，故 $\mathbb E[g]=(1-\frac1G)w\Pi r$（引理 11.1，$\delta=0$ 时 $w=1/s$ 依赖群组，该引理不适用；本节重新算）。

---

## 15.1 定理（逐路径恒等式）

**定理 15.1** 对任意 $\pi$（内点或非内点）、任意 $G\ge1$、任意 $\delta\ge0$、任意一条采样路径，

$$
\bigl\langle g,\ \Pi r\bigr\rangle=\frac{w}{G}\Bigl[\sum_i\pi_{a_i}x_i^2-\frac1G\Bigl(\sum_ix_i\Bigr)\Bigl(\sum_i\pi_{a_i}x_i\Bigr)\Bigr],
\qquad x_i:=x(a_i)=R_i-\bar r .
$$

**推论 15.2**（均匀 $\pi$：逐路径非负） 若 $\pi_a\equiv\frac1{|A|}$，则

$$
\bigl\langle g,\ \Pi r\bigr\rangle=\frac{w\,s^2}{|A|}=\frac{s^2}{|A|(s+\delta)}\ \ge\ 0,
$$

等号 $\iff s=0$。因此对单个 prompt，样本 std 估计量**逐路径**不与自己的梯度反向；反向必然来自 pooling。

**证明（定理 15.1）**：$(\Pi r)_a=\pi_ax(a)$，故

$$
\langle g,\Pi r\rangle=\sum_ag(a)\pi_ax(a)=\frac{w}{G}\sum_i(R_i-\bar R)\sum_a(\delta_{a_i,a}-\pi_a)\pi_ax(a)
=\frac{w}{G}\sum_i(R_i-\bar R)\bigl[\pi_{a_i}x_i-\kappa\bigr],
$$

其中 $\kappa:=\sum_a\pi_a^2x(a)$ 与路径无关。又 $R_i-\bar R=x_i-\bar X$ 且 $\sum_i(x_i-\bar X)=0$，故 $\kappa$ 项消失：

$$
\langle g,\Pi r\rangle=\frac{w}{G}\sum_i(x_i-\bar X)\pi_{a_i}x_i=\frac{w}{G}\Bigl[\sum_i\pi_{a_i}x_i^2-\bar X\sum_i\pi_{a_i}x_i\Bigr],\qquad \bar X=\frac1G\sum_ix_i .\ \square
$$

**证明（推论 15.2）**：$\pi_{a_i}=1/|A|$，故右端 $=\frac{w}{G|A|}\bigl[\sum_ix_i^2-\frac1G(\sum_ix_i)^2\bigr]=\frac{w}{G|A|}\sum_i(x_i-\bar X)^2=\frac{ws^2}{|A|}$ ✓（用 $\frac1G\sum(x_i-\bar X)^2=s^2$）。$\square$

**注 15.2'（与 `review-r2.md` 的差异 —— 必须写明）** `review-r2.md` §8 写的是"对任意 $G$、任意 $\delta\ge0$，$\langle g_q,\Pi r_q\rangle=\frac{s_q^2}{s_q+\delta}\ge0$ 逐路径成立"。**这条作为一般陈述不成立**：(a) 少了一个因子 $1/|A|$：均匀 $\pi$ 时 $\Pi r=\tilde r/|A|$，故正确的值是 $\frac{s^2}{|A|(s+\delta)}$（这个因子是几何的，来自 $\Pi$ 的 $1/|A|$，不能由量纲定出）；(b) 更重要的是它对**非均匀 $\pi$** 为假，见命题 15.3。

**命题 15.3**（非均匀 $\pi$：逐路径反向的显式反例） 取 $|A|=4$、$\pi=(\frac8{19},\frac9{19},\frac1{19},\frac1{19})$、$r=(-4,5,4,-5)$、$G=2$、一条路径 $(a_1,a_2)=(3,0)$（奖励 $-5,-4$）、$\delta=0$。则 $s=\frac12$、$w=2$、$\bar r=\frac{12}{19}$、$g=\frac12(e_0-e_3)$（即 $g=(0.5,0,0,-0.5)$），且

$$
\langle g,\Pi r\rangle=\tfrac12\Bigl(-\tfrac{704}{361}\Bigr)-\tfrac12\Bigl(-\tfrac{107}{361}\Bigr)=-\frac{597}{722}=-0.82687\ldots\ <\ 0,
$$

而 $\nabla J=\Pi r\ne0$。

**证明**：$\Pi r_a=\pi_a(r_a-\bar r)$：$(\frac8{19})(-4-\frac{12}{19})=-\frac{704}{361}$、$(\frac9{19})(5-\frac{12}{19})=\frac{747}{361}$、$(\frac1{19})(4-\frac{12}{19})=\frac{64}{361}$、$(\frac1{19})(-5-\frac{12}{19})=-\frac{107}{361}$。$g$：两个样本的 advantage 是 $\pm\frac12$，$S_3=e_3-\pi$、$S_0=e_0-\pi$，故 $g=2\cdot\frac12\bigl[-\frac12S_3+\frac12S_0\bigr]=\frac12(e_0-e_3)$（$\pi$ 项相消）✓。于是 $\langle g,\Pi r\rangle=\frac12(-\frac{704}{361})-\frac12(-\frac{107}{361})=-\frac{597}{722}$ ✓。$\square$

**注 15.3'（为什么非均匀 $\pi$ 会破坏非负性）** 均匀 $\pi$ 时 $\Pi r$ 与 $g$ 的"per-action 权重"恰好配套（$\Pi r=\tilde r/|A|$，而 $g$ 的协方差结构是 $\pi$-加权的）；非均匀时 $(\Pi r)_a=\pi_ax(a)$ 在 $\pi$ 大的动作上被放大，而 $g$ 往这些动作上搬质量时用的"advantage"是 $s$-归一化的，两者可以反号。**但从期望看仍然是安全的**：$\langle\mathbb E[g_q],\Pi r_q\rangle=(1-\frac1G)w_q\|\Pi r_q\|^2\ge0$ 对任意 $\pi$ 恒成立（Cauchy–Schwarz）。因此"单 prompt 安全"的正确陈述是**期望版**（对任意 $\pi$），**逐路径版**只在均匀 $\pi$ 下成立。

---

## 15.4 定理（符号迁移：$\mathbb E[g_q]\parallel v_q$ 且系数为正）

**引理 15.4**（对称性） 设 $\pi$ 均匀、$\Gamma\le S_A$ 是保持 $\pi$ 的置换群（均匀时 $\Gamma=S_A$）。若

(a) 存在 $P\in\Gamma$ 使 $v_q=P^{q-1}v_1$（$q=1,\dots,K$）；
(b) 存在对换 $\tau\in\Gamma$（$\tau$ 只交换两个坐标）使 $v_1\circ\tau=-v_1$ 且 $v_1$ 在 $\tau$ 的不动坐标上为零；

则对每个 $G\ge2$ 与 $\delta=0$，存在 $\kappa_G\in\mathbb R$ 使 $\mathbb E[g_q]=\kappa_Gv_q$（$\forall q$），且 $\kappa_G>0$。

**证明**：(i) **尺度不变**：$r\mapsto cr$（$c>0$）时 $R_i-\bar R\mapsto c(R_i-\bar R)$、$s\mapsto cs$，故 $g\mapsto g$。于是 $\mathbb E[g]$ 只依赖形状 $v=r/\sigma$（以及 $\pi,G,\delta$）。

(ii) **等变性**：对置换矩阵 $P$ 与数据 $a=(a_1,\dots,a_G)$，令 $(Pa)_i=P^{-1}a_i$。由 $(Pv)(a)=v(P^{-1}a)$、$Pe_{P^{-1}a_i}=e_{a_i}$ 得 $g^{\rm shape\,Pv}(a)=P\,g^{\rm shape\,v}(Pa)$。$\pi$ 均匀时采样律 $P$-不变，故 $\mathbb E[g^{\rm shape\,Pv}]=P\,\mathbb E[g^{\rm shape\,v}]$。

(iii) 取 $q=1$：由 (b)，形状 $-v_1=v_1\circ\tau$，且 $g$ 关于形状是**奇**的（$r\mapsto-r$ 时 $R_i-\bar R\mapsto-(R_i-\bar R)$、$s\mapsto s$，故 $g\mapsto-g$）。于是
$\mathbb E[g^{\rm shape\,v_1}]=-\mathbb E[g^{\rm shape\,(-v_1)}]=-\tau\,\mathbb E[g^{\rm shape\,v_1}]$（末步用 (ii)），即 $\mathbb E[g_1]$ 在 $\tau$ 下为奇。而 $\tau$ 只交换两个坐标、$v_1$ 支撑在这两个坐标上，故"$\tau$-奇"向量的空间恰是 $\operatorname{span}\{v_1\}$（不动坐标分量为零）。于是 $\mathbb E[g_1]=\kappa_Gv_1$。

(iv) 由 (a)(ii)：$\mathbb E[g_q]=P^{q-1}\mathbb E[g_1]=\kappa_GP^{q-1}v_1=\kappa_Gv_q$ ✓。

(v) **正性**：$\pi$ 均匀，由推论 15.2，$\langle\mathbb E[g_1],\Pi r_1\rangle=\mathbb E\langle g_1,\Pi r_1\rangle\ge0$，且等号 $\iff$ 概率 1 下 $s=0$（即奖励恒定，排除）；又 $\Pi r_1=\sigma_1Dv_1\parallel v_1$，故 $\kappa_G\langle v_1,Dv_1\rangle>0$。而 $\langle v_1,Dv_1\rangle=\sum_a\pi_av_1(a)^2=\|v_1\|_\pi^2=1>0$，故 $\kappa_G>0$ ✓。$\square$

**定理 15.5**（符号的 $G$-不变性） 在引理 15.4 的假设下，对任意 $G\ge2$、任意 $\mu\in\Delta_K$，

$$
\mathbb E[g]=\kappa_G\sum_q\mu_qv_q,\qquad
\frac{\mathrm dJ}{\mathrm dH}\Big|_{\rm samp}=\kappa_G\,\nabla J\cdot\sum_q\mu_qv_q=\frac{\kappa_G}{1-1/G}\,Q_{\rm pop},
$$

故 $\operatorname{sgn}\bigl(\frac{\mathrm dJ}{\mathrm dH}|_{\rm samp}\bigr)=\operatorname{sgn}Q_{\rm pop}$，且 $\cos_\pi(\nabla J,\mathbb E[g])$ **与 $G$ 无关**。

**证明**：第一式由引理 15.4；又 $Q_{\rm pop}=(1-\frac1G)\nabla J\cdot\sum_q\mu_qDv_q=(1-\frac1G)\nabla J\cdot(\frac1{\sigma_q}\ldots)$——注意 $\mathbb E[g]_{\rm pop}=(1-\frac1G)\sum_q\mu_qDv_q$（引理 11.1 与 $\sigma_q$ 相消），故 $Q_{\rm pop}=(1-\frac1G)\nabla J\cdot\sum_q\mu_qDv_q=(1-\frac1G)\nabla J\cdot\sum_q\mu_qv_q$（因为 $\pi$ 均匀时 $D=\frac1{|A|}I$）✓。于是 $\nabla J\cdot\mathbb E[g]=\kappa_G\nabla J\cdot\sum\mu_qv_q=\frac{\kappa_G}{1-1/G}Q_{\rm pop}$ ✓。$\square$

**注 15.5'（应用到 `proof/11` §11.5 的 $120^\circ$ 实例）** 该实例满足引理 15.4：$|A|=3$、$\pi$ 均匀、$v_q=\sqrt{3/2}\cdot$（$(1,-1,0),(0,1,-1),(-1,0,1)$ 的循环置换）、$\tau=(1\,2)$ 给出 $v_1\circ\tau=-v_1$ 且 $v_1(3)=0$。于是

$$
\operatorname{sgn}Q(G)=-\quad\text{对所有 }G\ge2,\qquad \cos_\pi\equiv-0.6810815188\ldots\ (\forall G).
$$

精确枚举（`experiments/r2_checks.py` §B，有理奖励、精确算术）：

| $G$ | 2 | 3 | 4 | 6 | 8 | 10 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| $\frac{\mathrm dJ}{\mathrm dH}$（本文尺度） | $-0.042962963$ | $-0.058045426$ | $-0.064732579$ | $-0.070371234$ | $-0.072783318$ | $-0.074125372$ | $-0.076020627$ | $-0.077509155$ |
| 同乘 $3.6742346$（$=\sigma=(3,3,30)$ 尺度） | $-0.157856$ | $-0.213273$ | $-0.237843$ | $-0.258560$ | $-0.267423$ | $-0.272354$ | $-0.279318$ | $-0.284787$ |
| $\cos_\pi$ | $-0.6810815$ | 同 | 同 | 同 | 同 | 同 | 同 | 同 |

**这些数字由 `experiments/r3_checks.py` §C 的有理数区间算术直接生成**（第二轮的同一张表在 $G=3,4,6,10$ 上手抄错了 $10^{-5}$ 量级，见 `proof/11` §11.5.3 的修正记录；本轮另用 $3^G$ 有序元组枚举独立复核）。

**修正记录**：第一轮脚本 `sign_law_check.py` 的 $G=6$ 行给 $-0.258628$、$\cos=-0.6820$，违反定理 15.5。原因是它的"退化群组"判据 `abs(m2)==0` 在浮点下失效（$6r/6$ 的舍入使 $m_2\approx10^{-80}\ne0$，$1/s$ 放大成 $O(1)$），于是一整个权重 $|A|^{-G}$ 的原子被错误计入。改用精确有理算术后上表与 `review-r2.md` 的 $G=2,4,6,10$ 一致；$G=8$ 处该审稿给 $-0.267195$，本文给 $-0.267423$（差别 $2\times10^{-4}$，我们用 $3^8=6561$ 个有序元组的暴力枚举复核了本文的值）。

---

## 15.5 定理（有限 $G$ 偏置的三阶矩展开）

**定理 15.6** 单 prompt、$\delta=0$、样本 std 权重、$\sigma=\|x\|_\pi>0$、$u=\Pi r=Dx$。记 $\Pi(f)=D(f-\bar f_\pi\mathbf 1)$（$\bar f_\pi=\sum_a\pi_af(a)$）与 $\operatorname{Var}_\pi(x^2)=\sum_a\pi_ax(a)^4-\bigl(\sum_a\pi_ax(a)^2\bigr)^2$。则当 $G\to\infty$

$$
\boxed{\ \mathbb E[g]=\frac{\Pi r}{\sigma}-\frac{\Pi(x^3)}{2G\sigma^3}+\frac{3\,\Pi r\ \operatorname{Var}_\pi(x^2)}{8G\sigma^5}+O(G^{-2})\ }
$$

（$x=r-\bar r\mathbf 1$）。

**证明**：记 $N:=\frac1G\sum_i(X_i-\bar X)S_i$（故 $g=N/\hat s$、$\hat s^2=\frac1G\sum_i(X_i-\bar X)^2$）、$\delta_G:=\hat s^2-\sigma^2$。四步。

*(1) 一阶矩*。$\mathbb E[N]=(1-\frac1G)u$：由 $\mathbb E[X_iS_i]=\Pi x=\Pi r=u$ 与 $\mathbb E[\bar X\bar S]=\frac1Gu$（$\bar S=\frac1G\sum_iS_i$，$\mathbb E[X_iS_j]=0$ 当 $i\ne j$）。

*(2) $\hat s$ 的 Taylor*。$\mathbb E[\delta_G]=-\sigma^2/G$（因 $\mathbb E\hat s^2=\frac{G-1}{G}\sigma^2$），且

$$
\frac1{\hat s}=\frac1\sigma\Bigl(1-\frac{\delta_G}{2\sigma^2}+\frac{3\delta_G^2}{8\sigma^4}\Bigr)+O(\delta_G^3/\sigma^7),\qquad
\mathbb E\Bigl[\frac1{\hat s}\Bigr]=\frac1\sigma\Bigl(1+\frac1{2G}\Bigr)+O(G^{-2}).
$$

*(3) 关键的协方差（第三轮重写：第二轮的恒等式是错的）*。记 $w_3:=\mathbb E[x(a)S(a)(x(a)^2-\sigma^2)]=\Pi(x^3)-\sigma^2u$（因为 $\mathbb E[f(a)S(a)]=\Pi(f)$）。展开 $N=A_1-B_1$、$\delta_G=A_2-B_2$，其中 $A_1=\frac1G\sum_iX_iS_i$、$B_1=\bar X\bar S$、$A_2=\frac1G\sum_j(X_j^2-\sigma^2)$、$B_2=\bar X^2$，则

$$
\mathbb E[N\delta_G]=\mathbb E[A_1A_2]-\mathbb E[A_1B_2]-\mathbb E[B_1A_2]+\mathbb E[B_1B_2],
$$

四项都由"$\mathbb E[X]=0$、$\mathbb E[S]=0$、$\mathbb E[X^kS]=\Pi(x^k)$"逐项枚举得到（只留 $i=j=k$ 与 $i=j\ne k$ 两类原子）：

$$
\mathbb E[A_1A_2]=\frac{w_3}{G},\qquad
\mathbb E[A_1B_2]=\frac{\Pi(x^3)+(G-1)\sigma^2u}{G^2},\qquad
\mathbb E[B_1A_2]=\frac{w_3}{G^2},\qquad
\mathbb E[B_1B_2]=\frac{\Pi(x^3)+3(G-1)\sigma^2u}{G^3}.
$$

再减去 $\mathbb E[N]\mathbb E[\delta_G]=(1-\frac1G)u\cdot(-\sigma^2/G)$，$\sigma^2u$ 项**恰好相消**，得

$$
\operatorname{Cov}(N,\delta_G)=\frac{G-1}{G^3}\Bigl[G\,w_3-\Pi(x^3)+3\sigma^2u\Bigr]=\frac{G-1}{G^2}w_3+O(G^{-2}).
$$

**这是精确恒等式**（不是渐近）：`experiments/r3_checks.py` §E 对四个实例（$A=2,3$、$G=3,4$、均匀与非均匀 $\pi$）**穷举全部 $A^G$ 个有序元组**，逐分量验证到有理数相等。第二轮写的是 $\operatorname{Cov}(N,\delta_G)=\frac{(G-1)^2}{G^3}w_3$，它在 $G=4$、$\pi$ 均匀、$r=(1,0,-1)$ 时给 $0.015625$ 而真值是 $0.036458$（$a=0$ 分量），是**错的**；两者同阶（都 $\sim w_3/G$），所以装配后的三项式不受影响（领头项仍是 $-\frac{1}{2\sigma^3}\cdot\frac{G-1}{G^2}w_3=-\frac{w_3}{2G\sigma^3}+O(G^{-2})$），错的只是中间那一步的展示。

*(4) 装配*。

$$
\mathbb E[g]=\mathbb E[N]\,\mathbb E\Bigl[\frac1{\hat s}\Bigr]-\frac{1}{2\sigma^3}\operatorname{Cov}(N,\delta_G)+\frac{3}{8\sigma^5}\mathbb E[N\delta_G^2]+O(G^{-2}).
$$

其中 $\mathbb E[N\delta_G^2]=\mathbb E[N]\mathbb E[\delta_G^2]+\operatorname{Cov}(N,\delta_G^2)$、$\mathbb E[\delta_G^2]=\operatorname{Var}_\pi(x^2)/G+O(G^{-2})$、$\operatorname{Cov}(N,\delta_G^2)=O(G^{-2})$。代入：

$$
\mathbb E[g]=\frac{u}{\sigma}\Bigl(1-\frac1{2G}\Bigr)-\frac{w_3}{2G\sigma^3}+\frac{3u\operatorname{Var}_\pi(x^2)}{8G\sigma^5}+O(G^{-2})
=\frac{u}{\sigma}-\frac{\sigma^2u+w_3}{2G\sigma^3}+\frac{3u\operatorname{Var}_\pi(x^2)}{8G\sigma^5}+O(G^{-2}),
$$

再用 $\sigma^2u+w_3=\Pi(x^3)$ 即得 ✓。$\square$

**注 15.6'（sage/主控的二项式漏了第四项 —— 必须写明）** `reviews/sage-a1.md` Q1 与主控第 2 轮任务书给的是
$\mathbb E[g_q]=c_G\frac{u_q}{\sigma_q}-\frac{1}{2G\sigma_q^3}\Pi\bigl((r_q-\bar r_q)^3\bigr)+O(G^{-2})$。
**这个式子有 $O(1/G)$ 的误差**：正确的 $O(1/G)$ 项还包含 $\frac{3\Pi r_q\operatorname{Var}_\pi(x_q^2)}{8G\sigma_q^5}$。数值证据（$|A|=3$、$\pi$ 均匀、$r=(1,0,-1)$，见 `experiments/r2_checks.py` §E）：

| $G$ | 精确 | 只保留两项 | 加上四阶矩项 | $(\text{精确}-\text{三项})\cdot G$ |
|---|---|---|---|---|
| 3 | $0.30023496$ | $0.30618622$ | $0.33170174$ | $-0.09440$ |
| 9 | $0.38036626$ | $0.37422760$ | $0.38273277$ | $-0.02130$ |
| 33 | $0.40113682$ | $0.39896992$ | $0.40128951$ | $-0.00504$ |
| 129 | $0.40645849$ | $0.40587475$ | $0.40646814$ | $-0.00124$ |

最后一列以 $G^{-1}$ 收敛到 $0$（二项式的那一列则收敛到常数 $+0.0759$），即三项式是正确的 $O(1/G)$ 展开。（另一个独立检验：$|A|=2$ 时 $\operatorname{Var}_\pi(x^2)=0$ 且 $\Pi(x^3)=\sigma^2\Pi r$，公式退化为 $\frac{u}{\sigma}(1-\frac1{2G})$；与 $\pm1$ 奖励的精确枚举在 $G=128$ 上一致到 $1.2\times10^{-5}=O(G^{-2})$ ✓。）

**推论 15.7**（$|A|=3$、$\pi$ 均匀时的"纯缩放"） $|A|=3$、$\pi$ 均匀、$x$ 为 $\pi$-均值零时，恒有 $\Pi(x^3)=\kappa x$（$\kappa=\frac{\sum_ax_a^4}{3\sum_ax_a^2}$）且 $\sum_ax_a^4=\frac12(\sum_ax_a^2)^2$，于是 $\frac{\kappa}{\sigma^2}=\frac12$、$\frac{\operatorname{Var}_\pi(x^2)}{\sigma^4}=\frac12$ 对**所有**形状相同。代入定理 15.6 得 $\mathbb E[g]=c_G\frac{u}{\sigma}+O(G^{-2})\cdot$（$\pi$ 均匀）——**一阶偏置是各向同性的正缩放**，不产生转动。这解释了为什么在 $|A|=3$、$\pi$ 均匀时 $G=3$ 的反转（如果发生）必须来自 $O(G^{-2})$ 项；也说明"一阶偏置是转动"只可能出现在 $\pi$ 非均匀或 $|A|\ge4$。

---

## 15.6 定理（$G=3$ 的显式有理反例：population 正、样本负）

**定理 15.8** 取 $|A|=3$、$K=2$、$\pi=(\frac23,\frac16,\frac16)$、$r_1=(-2,0,-3)$、$r_2=(-3,-5,4)$、$\mu=(\frac{13}{20},\frac7{20})$、$G=3$、$\delta=0$。则

$$
Q_{\rm pop}=+0.02776137\ldots>0,\qquad Q_{\rm samp}=-0.00847845\ldots<0 .
$$

两个不等式都有**有理数区间算术证书**（把每个原子的 $1/\sqrt{m_2}$ 用整数开方给出有理上下界，再把有限和夹住），不是浮点判断。具体地 $Q_{\rm samp}\in[-0.008478457414679675,\,-0.008478457414679674]$。

**数据与计算**：$\bar r_q$、$\sigma_q$、$\nabla J$、$\mathbb E[g_q]$ 见 `experiments/r2_checks.py` §E：

$$
\sigma=(0.8975275,\,2.8528738),\quad \nabla J=(-0.2666667,\,0.0333333,\,0.2333333),
$$

$$
\mathbb E[g_1]=(-0.0240664,\,0.1025584,\,-0.0784919)\ \text{(pooled)},\quad Q_{\rm samp}=\nabla J\cdot\mathbb E[g]=-0.0084785 .
$$

$Q_{\rm pop}$ 由引理 11.2（$K=2$ 闭式，定理 11.3(ii)）给出且 $>0$；样本值由 $G=3$、$|A|=3$ 的 $10$ 个计数向量（等价于 $27$ 个有序三元组）上的精确有限和给出。

**注 15.8'（反转只在小 $G$；这张表是本文对"符号可迁移"的定量边界）** 同一实例上（精确枚举）：

| $G$ | 3 | 4 | 5 | 6 | 8 | 10 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| $Q_{\rm samp}$ | $-0.008478$ | $-0.001614$ | $+0.003983$ | $+0.008018$ | $+0.012744$ | $+0.015011$ | $+0.017160$ | $+0.017983$ | $+0.018229$ |

故反转在 $G=3,4$ 出现、$G\ge5$ 消失；$Q_{\rm samp}(G)\to Q_{\rm pop}$ 由定理 15.6 ✓。**"样本 std 与 population std 同号"不是普遍定理，但对 $G$ 有阈值**。

**注 15.8''（机制：不是"s 暴涨"，而是 pooling 的近抵消）** sage 的机制描述是"次优动作的相对比较主导 + 极端奖励使 $s$ 暴涨压权重"。在本例上**这条不成立**：奖励是 $[-5,4]$ 的小整数（无极端值），且 $\cos(\mathbb E[g_q],v_q)=0.9912,\,0.9968$（$q=1,2$）——每个 prompt 的 drift 方向几乎没偏。反转的真正机制是 **pooling 的近抵消**：$\nabla J$ 本身就是两个 prompt 梯度的近抵消（$\|\nabla J\|$ 远小于 $\sum_q\mu_q\|\Pi r_q\|$），故 $Q=\nabla J\cdot\mathbb E[g]$ 是两个大数的小差；每个 prompt 方向上 $O(1/G)$ 的偏置足以让这个小差变号。这与定理 15.6 的结构一致（偏置 $\propto\nabla J\cdot\Pi(x^3)$ 与主项同阶但方向不同），也与推论 15.7 的"均匀 $\pi$ 下一阶偏置是纯缩放"一致（本例 $\pi$ 非均匀，故一阶偏置可以转动）。

---

## 15.7 本文件**不**声称的内容

1. **不声称"样本 std 与 population std 同号"是普遍定理**：定理 15.8 给出反例；定理 15.5 给出的是**在对称结构下**同号。
2. **不声称 $G=3$ 的反例是"典型"**：它是一个精确的代数证书，说明"符号律 + 样本 std"不能无条件迁移；典型性/测度需要另外的论证。
3. **定理 15.6 的余项是 $O(G^{-2})$ 但未优化常数**；且只对 $\delta=0$。$\delta>0$ 的对应展开需要把 $1/(s+\delta)$ 在 $(\sigma,\delta)$ 处展开，结构相同但常数不同，本文未写。
4. **$\pi$ 非均匀时一阶偏置的"转动"没有定量刻画**：推论 15.7 只说均匀 $\pi$ 是纯缩放；非均匀时的转动角度本文没有公式。
