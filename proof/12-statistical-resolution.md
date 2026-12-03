# 12. 真实成本：drift 的统计可分辨性下界

> 本文件是 `report.md` §2 的定理 2.1–2.3 的完整证明。它**替换**旧稿的 "$H=\sum\eta=\Omega(1/\delta)$" 主张（后者不是算法类下界，见 §12.6）。
>
> **一句话**：per-prompt 归一化把 drift 的**幅度**压到 $\Theta(\delta^p)$ 而**单样本噪声**保持 $\Theta(1)$，因此要在常数精度上分辨 drift 的**方向**，每个估计点需要 $N=\Theta(\delta^{-2p})$ 个独立样本；同一条实例族上 constant-scale 归一化只需要 $N=\Theta(1)$。这是本项目唯一一条**真正的分离**（normalized vs constant scale），而且它的货币是**样本数**，不是步长总和——因此不会被 $\eta\mapsto\eta/\delta$ 的重标度反驳。
>
> **诚实边界**（第二轮**改动很大**，先写在前面）：
> 1. **这不是逐实例下界，而且逐实例下界不可能存在**：本节的设定里 pool、$\delta$、$G$ 都已知，$m=\mathbb E[g]$ 是有限和、**可精确计算**，故 $\hat m\equiv m$ 是无偏零方差的估计量。因此第一轮写的"任何无偏估计量都有 $\mathbb E\|\hat m-m\|^2\ge\operatorname{tr}\Sigma/N$"作为**陈述是错的**（Cramér–Rao 只对位置族成立，而 $\delta$-族不是位置族）。第二轮把它改成三条互不冒充的陈述：**样本均值类的方差恒等式**（(a)）、**Gaussian 位置替代模型的 van Trees 界**（(b)，明确标注"不是算法族"）、**角度分辨率**（(c)(d)）。
> 2. **指数已修正**：$\Delta$ 族的正确分辨率是 $N=\Theta(\Delta^{-2})$；第一轮的 $\Delta^{-4}$ 把 $\|m\|$ 与 $J$-progress 混为一谈（见 (e)）。
> 3. **只对 population 权重成立**：$\Theta(\delta^p)$ 的 drift 律来自 kernel/population 权重 $w=\varphi(\delta/\sigma)/\sigma$；实际算法的 $1/s_q$ 有 $O(1/G)$ 地板（`proof/15` 定理 15.6），因此指数律在 $\delta^{2p}\lesssim1/G$ 处**饱和**。第一轮把两个不同估计量的噪声界与 drift 律放在同一张表里，已修正（§12.1(c)、§12.8）。

---

## 12.0 设定

沿用 `proof/11` 的记号。考虑**镜像族**（`proof/08` 定理 8.5y 的设定）：$K=2$、$\mu_0=\mu_1=\frac12$、$r_1=A-c\,r_0$（$c>1$）、per-prompt 核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$，$\varphi(0)=1$、$\varphi^{(k)}(0)=0\ (1\le k<p)$、$\varphi^{(p)}(0)\ne0$。由 8.5y，

$$
\bigl\|\mathbb E[g]\bigr\|_\pi=\frac12\Bigl(1-\frac1G\Bigr)\Bigl|\varphi\Bigl(\frac{\delta}{\sigma_0}\Bigr)-\varphi\Bigl(\frac{\delta}{c\sigma_0}\Bigr)\Bigr|=\Theta(\delta^p).
$$

（常数因子取决于尺度约定：8.5y 用 $\sigma_q=\|\Pi r_q\|_\pi$；换成 std 约定时多一个 $\sqrt{m_0}$ 因子，见 `proof/11` 注 11.2'。速率不变。）

记 $m_\delta:=\mathbb E[g]\in\mathbb R^{A}$（在 $\theta$ 处、固定 $\delta$）、$\Sigma_\delta:=\operatorname{Cov}(g)$。

**两种归一化的对照**（同一实例族、同一 $\theta$）：

| 权重 | drift 幅度 | 单样本噪声 | 分辨方向的样本数 |
|---|---|---|---|
| per-prompt std（$\sigma^{-1}\varphi(\delta/\sigma)$，**population/kernel 权重**） | $\Theta(\delta^p)$ | $\Theta(1)$ | $\Theta(\delta^{-2p})$ |
| constant scale（$w_q\equiv1/s_{\rm glob}$ 或未归一化） | $\Theta(1)$ | $\Theta(1)$ | $\Theta(1)$ |

**两列的来源必须一致（第一轮混用了）**：drift 列的 $\Theta(\delta^p)$ 属于 population/kernel 权重 $\sigma^{-1}\varphi(\delta/\sigma)$；噪声列的 $\|g\|\le\sqrt{2G}$ 属于**样本 std** 权重 $1/(s+\delta)$（引理 12.1(a)）。二者不是同一个估计量。若用样本 std 权重，drift 有 $O(1/G)$ 的非消失项（`proof/15` 定理 15.6），指数律在 $\delta^p\lesssim1/G$ 处饱和（定理 12.2(g)）；若用 population 权重，噪声界应改用引理 12.1(c)（$\|g\|\le\sqrt G\kappa_\sigma\sqrt2$）。**下表与定理 12.2 一律指"同一行内的 drift 与噪声来自同一个估计量"。**

---

## 12.1 引理（噪声的非退化与有界）

**引理 12.1** 设 $|A|=A$、$G\ge2$、奖励 $r_q$ 的取值不全相同。

(a) **[样本 std 的上界，$\delta$-一致]** 取 $w_q=1/(s_q+\delta)$（$s_q$ 为组内 $1/G$ 总体 std，退化群组 advantage 取 $0$）或 $w_q=1/\sqrt{s_q^2+\delta^2}$，$\delta\ge0$。则

$$
\|g\|_2\le\sqrt{2G},\qquad \mathbb E\|g\|_2^2\le 2G .
$$

(b) **[非退化]** 存在 $\delta_0>0$ 与 $c_->0$（依赖 $A,G$ 与奖励的取值，**不依赖** $\delta$）使

$$
\lambda_{\min}\bigl(\operatorname{Cov}(g_\delta)\bigr)\ \ge\ c_-\qquad(0\le\delta\le\delta_0).
$$

(c) **[population 权重]** 若 $w_q=1/\sigma_q$ 且 $\max_a|r_q(a)-\bar r_q|\le\kappa_\sigma\sigma_q$ 对某 $\kappa_\sigma<\infty$ 成立，则 $\|g\|_2\le\sqrt G\,\kappa_\sigma\sqrt2$，同样的 $\delta$-一致界成立。

**证明**：(a) 记 $R_i=r_q(a_i)$、$s=s_q$。由 $\sum_i(R_i-\bar R)^2=Gs^2$ 得 $\max_i|R_i-\bar R|\le\sqrt G\,s$，故 $|(R_i-\bar R)/(s+\delta)|\le\sqrt G\,s/(s+\delta)\le\sqrt G$；又 $\|S_i\|_2=\|e_{a_i}-\pi\|_2\le\sqrt2$，于是

$$
\|g\|_2\le\frac1G\sum_i\sqrt G\cdot\sqrt2=\sqrt{2G}.
$$

（二次平滑同理：$\max_i|R_i-\bar R|/\sqrt{s^2+\delta^2}\le\sqrt G$。）平方取期望得第二式。

(b) $g_\delta$ 是群组的连续函数（在 $s>0$ 上），且当 $s=0$ 时按约定为 $0$；由控制收敛，$\delta\to0$ 时 $\mathbb E\|g_\delta-g_0\|^2\to0$，故 $\operatorname{Cov}(g_\delta)\to\operatorname{Cov}(g_0)$。而 $g_0$ 在"奖励取值不全相同"时不是常向量（存在两个群组给出不同的 $\sum_i(R_i-\bar R)S_i/s$），故 $\operatorname{Cov}(g_0)\ne0$；取 $c_-=\frac12\lambda_{\min}(\operatorname{Cov}(g_0))>0$ 即可。

(c) $|R_i-\bar R|/\sigma_q\le\kappa_\sigma$ 与 (a) 同理。$\square$

**注 12.1'** (a) 的关键是 $|R_i-\bar R|/s\le\sqrt G$：**归一化后的 advantage 本身有界**，与奖励尺度、$\delta$ 无关。这解释了为什么"$w=1/(s+\delta)\le1/\delta$ 会放大方差"的担心是错的：放大的分子同时被 $s$ 压住。

---

## 12.2 定理（方向分辨率下界与匹配上界）

**定理 12.2**（statistical resolution） 设定同 §12.0，$m=m_\delta\ne0$、$\Sigma=\Sigma_\delta$，设 $c_-I\preceq\Sigma\preceq c_+I$（$c_\pm$ 不依赖 $\delta$，引理 12.1）。

**(a)（样本均值类：方差恒等式；**不是**下界）** 若 $\hat m_N=\frac1N\sum_{n=1}^Ng_n$（$g_n$ iid，均值 $m$、协方差 $\Sigma$），则

$$
\mathbb E\|\hat m_N-m\|^2=\frac{\operatorname{tr}\Sigma}{N}\in\Bigl[\frac{(A-1)c_-}{N},\ \frac{(A-1)c_+}{N}\Bigr],
$$

且对任意单位 $e\perp m$：$\mathbb E\langle\hat m_N-m,e\rangle^2=\frac{e^\top\Sigma e}{N}\ge\frac{c_-}{N}$。**这是一条恒等式（样本均值的方差），不是任何估计量类的下界**；见上面的诚实边界第 1 条与 §12.6 第 1 条。

**(b)（Gaussian **位置**模型的 van Trees 界；全估计器类）** 若样本服从位置族 $g_n=m+\eta_n$、$\eta_n\sim\mathcal N(0,\Sigma)$（**即 $\delta$ 只平移分布、不改变其形状**），则在先验 $m\sim\mathcal N(0,\tau^2I)$ 下任意（可有偏）估计器满足

$$
\mathbb E\|\hat m_N-m\|^2\ \ge\ \frac{(A-1)}{1/\tau^2+N/c_-}\ \xrightarrow[\tau\to\infty]{}\ \frac{(A-1)c_-}{N}.
$$

**scope（必须与 (a) 分清）**：这是**替代模型**（surrogate）的界。GRPO 的 $\delta$-族**不是**位置族——$\delta$ 同时改变均值、方差与形状（$w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$），而且池已知时 $m$ 可直接算。因此 (b) 不对算法族的任何实例成立；它的作用是说明"若有人把问题换成位置模型，那么 $\Sigma/N$ 就是有效下界"。

**(c)（角度形式；用**尾概率**而不是 Markov 截断）** 设 $\|m\|=\Theta(\delta^p)$（§12.0）且 $\|\hat m_N-m\|=o(\|m\|)$ 依概率（等价地 $\mathbb E\|\hat m_N-m\|^2=o(\|m\|^2)$）。则对任意 $e\perp m$、$\|e\|=1$，

$$
\mathbb E\bigl[\sin^2\angle(\hat m_N,m)\bigr]\ \ge\ (1-o(1))\,\frac{c_-}{4\,N\,\|m\|^2}\ =\ \Theta\!\Bigl(\frac{1}{\delta^{2p}N}\Bigr)\qquad(N\|m\|^2\to\infty),
$$

因此把角度压到常数 $\alpha$ 需要 $N=\Omega\bigl(c_-/(4\alpha^2\delta^{2p})\bigr)$。**第三轮修正**：常数是 $1/4$（第二轮写 $1$），且需要 $\kappa$ 取固定值（$=1$，第二轮取 $\kappa_N\to\infty$ 不闭合）；推导见下面的证明。

**(d)（匹配上界）** 若 $\|g_n\|\le B$（引理 12.1(a) 给 $B=\sqrt{2G}$），样本均值 $\bar g_N$ 满足：以概率 $\ge1-\beta$，

$$
\sin\angle(\bar g_N,m)\ \le\ \frac{2B\sqrt{\log(2/\beta)}}{\sqrt{2N}\,\|m\|},
$$

故 $N=O\bigl(B^2\log(1/\beta)/(\alpha^2\delta^{2p})\bigr)$ 个样本可把角度压到 $\alpha$（以概率 $1-\beta$）。因此 $N=\Theta(\delta^{-2p})$（忽略常数与 $\log$）。

**(e)（$\Delta$ 族：分辨率 $N=\Theta(\Delta^{-2})$；**修正第一轮的 $\Delta^{-4}$**）** 对 `proof/08` 定理 8.5al 的正交扰动族，$\|m\|=\Theta(\Delta)$ 而 $J$-progress $=\Theta(\Delta^2)$（数值复核：$\|\mathbb E[g]\|_\pi/\Delta\to1/12$、progress$/\Delta^2\to1/8$，`experiments/r2_checks.py` §F）。**分辨率看的是 $\|m\|$**，故 (c)(d) 给出 $N=\Theta(\Delta^{-2})$。若要写成**总样本** $HN$，必须同时指定 $H$：由定理 3.3 的 budget $H=\Theta(\Delta^{-2})$ 得 $HN=\Theta(\Delta^{-4})$——这是另一个量，不能与 (f) 的 $N$ 直接相比。**第一轮把二者混成"$N=\Theta(\Delta^{-4})$"是错的**（审稿人 P0-3 指出，成立）。

**(f)（分离）** 同一实例族、同一 $\theta$ 上，constant-scale 权重（$w_q\equiv1/s_{\rm glob}$，与群组独立）的 drift 为 $(1-1/G)\nabla J/s_{\rm glob}=\Theta(1)$，而噪声仍是 $\Theta(1)$；故分辨方向到常数角度只需 $N=\Theta(1)$。因此

$$
\frac{N_{\text{per-prompt std}}}{N_{\text{constant scale}}}=\Theta(\delta^{-2p}).
$$

**(g)（饱和：样本 std 权重的真实指数）** 上面的 $\Theta(\delta^{-2p})$ 是对 **kernel/population 权重** $w_\delta(\sigma)=\varphi(\delta/\sigma)/\sigma$ 陈述的。实际 GRPO 用 $1/(s_q+\delta)$（样本 std），由 `proof/15` 定理 15.6，其 drift 有 $O(1/G)$ 的**非消失项**：

$$
\mathbb E[g_q]=\frac{\Pi r_q}{\sigma_q}-\frac{\Pi(x_q^3)}{2G\sigma_q^3}+\frac{3\Pi r_q\operatorname{Var}_\pi(x_q^2)}{8G\sigma_q^5}+O(G^{-2})\qquad(\delta=0),
$$

即 drift 有一个**不随 $\delta$ 消失**的 $O(1/G)$ 项（$\delta>0$ 时把 $1/s$ 换成 $1/(s+\delta)$，结构相同、常数不同）。因此对 $1/s_q$ 权重，当 $\delta^p\lesssim1/G$ 时 drift 幅度**被 $O(1/G)$ 地板接管**，分辨率律饱和在 $N=\Theta(G^2)$ 而不是 $\delta^{-2p}$。这不是本文的弱点而是结论的一部分：**让 drift 精确消失的是 population std（$1/\sigma_q$）而不是平滑；样本 std 的有限 $G$ 偏差一直存在。**

**证明**：

(a) 样本均值：$\operatorname{Cov}(\hat m_N)=\Sigma/N$，取迹 ✓。维数 $A-1$ 来自 mean-zero 子空间（softmax 的 $\theta\mapsto\theta+c\mathbf 1$ 不可辨识）；$\operatorname{tr}\Sigma\ge(A-1)\lambda_{\min}$ ✓。**注意这里没有任何"下界"**：等号对样本均值成立。

(b) van Trees（Gill–Levit）：在位置族与先验 $\mathcal N(0,\tau^2I)$ 下逐坐标 $\mathbb E(\hat m_i-m_i)^2\ge1/(\int I_{ii}\,\mathrm d\pi+\tau^{-2})$，故

$$
\mathbb E\|\hat m_N-m\|^2\ \ge\ \frac{d^2}{\int\operatorname{tr}I_{\rm lik}\,\mathrm d\pi+d/\tau^2},\qquad \int\operatorname{tr}I_{\rm lik}=N\operatorname{tr}\Sigma^{-1}\le\frac{Nd}{c_-},
$$

取 $d=A-1$ 得 $\ge(A-1)/(1/\tau^2+N/c_-)$ ✓。**关键前提是"位置族"**：$\mathcal N(m,\Sigma)$ 与 $m$ 的平移关系。GRPO 的 $\delta$-族不满足（$\delta$ 进入 $\Sigma$ 与形状）。

(c) **尾概率版本（第三轮修正：固定 $\kappa=1$，补上平方根，常数变 $1/4$）**。令 $\xi:=\langle\hat m-m,e\rangle$、$\Pi_{m^\perp}$ 为正交投影。因 $\langle m,e\rangle=0$，有 $\|\Pi_{m^\perp}\hat m\|\ge|\xi|$，于是

$$
\sin^2\angle(\hat m,m)=\frac{\|\Pi_{m^\perp}\hat m\|^2}{\|\hat m\|^2}\ \ge\ \frac{\xi^2}{\|\hat m\|^2}.
$$

取**固定** $\kappa=1$（第二轮取 $\kappa_N\to\infty$，那会使 $(1+\kappa_N)^2$ 发散、论证不闭合），在事件 $E_N:=\{\|\hat m\|\le2\|m\|\}$ 上被积函数 $\ge\xi^2/(4\|m\|^2)$；在补集上丢掉落 $\xi^2$ 项但**不能**丢掉 $\|\Pi\hat m\|^2$ 的期望，故写作

$$
\mathbb E\sin^2\angle\ \ge\ \frac{\mathbb E\|\Pi_{m^\perp}\hat m\|^2-\mathbb E\bigl[\|\Pi_{m^\perp}\hat m\|^2\mathbf 1_{E_N^c}\bigr]}{4\|m\|^2}.
$$

补集项：由 Cauchy–Schwarz 与 Markov（**两个平方根，第二轮漏了一个**）

$$
\mathbb E\bigl[\|\Pi\hat m\|^2\mathbf 1_{E_N^c}\bigr]\ \le\ \sqrt{\mathbb E\|\Pi\hat m\|^4}\;\sqrt{P(E_N^c)} \ \le\ \sqrt{\mathbb E\|\hat m-m\|^4}\;\sqrt{\frac{\mathbb E\|\hat m-m\|^2}{\|m\|^2}} .
$$

**第四轮修正（`review-r4.md` §2.7，方向错的不等式）**：第三轮在这两个根号之间写的是 $\sqrt{\mathbb E\|\Pi\hat m\|^4}\le\sqrt{\mathbb E\|\xi\|^4}$，**方向反了**——由 $|\xi|\le\|\Pi\hat m\|$ 得的是 $\mathbb E\xi^4\le\mathbb E\|\Pi\hat m\|^4$。正确的写法是用恒等式

$$
\|\Pi\hat m\|=\|\Pi(\hat m-m)\|\le\|\hat m-m\|
$$

（投影把常数向量 $m$ 杀掉，所以 $\Pi\hat m=\Pi(\hat m-m)$），于是 $\mathbb E\|\Pi\hat m\|^4\le\mathbb E\|\hat m-m\|^4=O(N^{-2})$，与上面的估计同阶，**结论不变**。**顺带一个常数注记**：$\mathbb E\|\Pi\hat m\|^2=\operatorname{tr}(\Pi\Sigma\Pi)/N\ge(A-1)c_-/N$，所以正文的下界 $\mathbb E\xi^2\ge c_-/N$ 与由此得到的 $1/4$ 比必要的松 $A-1$ 倍——写 $\ge$ 没问题，但不要把它当成紧的。

在引理 12.1(a) 的有界性下 $\mathbb E\|\hat m-m\|^4=O(N^{-2})$（iid 有界和的四阶矩），故

$$
\mathbb E\bigl[\|\Pi\hat m\|^2\mathbf 1_{E_N^c}\bigr]\ \le\ O(N^{-1})\cdot\sqrt{O(1/(N\|m\|^2))}\ =\ O\bigl(N^{-3/2}\|m\|^{-1}\bigr)=o(1/N)\quad\text{当}\ N\|m\|^2\to\infty,
$$

而主项 $\mathbb E\|\Pi_{m^\perp}\hat m\|^2\ge\mathbb E\xi^2\ge c_-/N$。于是

$$
\mathbb E\sin^2\angle\ \ge\ (1-o(1))\,\frac{c_-}{4N\|m\|^2}\qquad\text{只要}\ N\|m\|^2\to\infty .
$$

（第二轮的写法有三处问题：常数写成 $1$（应为 $1/4$）、取 $\kappa_N\to\infty$（使 $(1+\kappa_N)^2$ 发散、论证不闭合）、补集项漏一个平方根（量纲不对）。修正后的常数 $1/4$ 与条件 $N\|m\|^2\to\infty$ 由 `experiments/r3_checks.py` §F 的 Monte-Carlo 检验支持（比值 $>1$，即界成立但不紧）。）

(d) $\langle g_n-m,e\rangle$ 是 iid 零均值变量且 $|\langle g_n-m,e\rangle|\le B+\|m\|\le2B$；Hoeffding 给 $|\langle\bar g_N-m,e\rangle|\le2B\sqrt{\log(2/\beta)/(2N)}$ 以概率 $\ge1-\beta$。取 $e$ 为 $\bar g_N$ 的正交分量的方向，$\sin\angle\le\|\bar g_N-m\|/\|m\|$。

(e) $\|m\|=\Theta(\Delta)$（8.5al 的 drift 范数，用 $\varphi$ 的一阶展开；数值见 §F），progress $=\nabla J\cdot m=\Theta(\Delta^2)$。把 $\delta^p$ 换成 $\Delta$ 代入 (c)(d) 得 $N=\Theta(\Delta^{-2})$。总样本 $HN$ 的说法见正文。

(f) 由 `report.md` 定理 4.1（旧编号 5.1），constant-scale 的 drift 精确为 $(1-1/G)\nabla J/s_{\rm glob}$；在平衡镜像对上 $\nabla J=\frac12(\sigma_0-\sigma_1)v_0$（$v_1=-v_0$），$\|\nabla J\|=\frac12|\sigma_1-\sigma_0|=\Theta(1)$，与 $\delta$ 无关。噪声由引理 12.1(a)（或 (c)，取 $s_{\rm glob}$ 固定）为 $\Theta(1)$。

(g) 由 `proof/15` 定理 15.6 直接读出（$\delta=0$ 的展开；$\delta>0$ 时 $\varphi$ 的平滑项与 $O(1/G)$ 项共存，$\delta^p\lesssim1/G$ 时后者接管）。$\square$

**注 12.2'（为什么 (f) 是"分离"而不只是"差异"）** 两个估计量在同一 $(\theta,\text{pool})$ 上估计**同一个方向** $\nabla J/\|\nabla J\|$（per-prompt std 的 drift 与 $\nabla J$ 平行，见推论 11.6 与 8.3）。因此样本复杂度的差别 $\Theta(\delta^{-2p})$ 不是"估计不同的东西"，而是在**同一目标、同一实例**上的差别。这是本项目唯一一条这种形式的分离。

---

## 12.3 命题（无 $\eta$ 的样本成本：SNR 视界）

上面的定理是"单点分辨率"。它有一个**不依赖步长**的推论，这是把"drift 小"翻译成"真实成本"的正确方式。

**命题 12.3** 设算法为 $\theta_{n+1}=\theta_n+\eta\,\hat g_n$，$\hat g_n$ 是 $N$ 个独立样本的均值，$\mathbb E\hat g_n=m$、$\operatorname{Cov}(\hat g_n)=\Sigma/N$。记 $\hat e=m/\|m\|$。则

$$
\mathbb E\bigl[\langle\theta_H-\theta_0,\hat e\rangle\bigr]=H\eta\|m\|, \qquad \operatorname{Var}\bigl(\langle\theta_H-\theta_0,\hat e\rangle\bigr)=\frac{H\eta^2}{N}\,\hat e^\top\Sigma\hat e .
$$

因此"累计 drift 超过累计噪声 $\varkappa$ 倍"（$\varkappa>0$ 固定）等价于

$$
H\,N\ \ge\ \varkappa^2\,\frac{\hat e^\top\Sigma\hat e}{\|m\|^2}\ =\ \Theta\!\Bigl(\frac{1}{\delta^{2p}}\Bigr),
$$

**与 $\eta$ 无关**。特别地，总的样本数 $N_{\rm tot}=HN=\Omega(\delta^{-2p})$，而 $\eta$ 可以任意选。

**证明**：$\langle\theta_H-\theta_0,\hat e\rangle=\eta\sum_{n<H}\langle\hat g_n,\hat e\rangle$ 是 $H$ 个独立同分布变量的和，均值与方差直接相加。$\square$

**注 12.3'（与旧稿 $H=\Omega(1/\delta)$ 的关系：这一步是"降级"，不是"加强"）** 旧稿的 $H=\Omega(1/\delta)$ 是**步长总和**的下界。它被 $\eta\mapsto\eta/\delta$ 一步抵消（作者自己在旧 §4 的定位段落承认），也被作者自己的 4.1am（$\inf_\delta H=O(1)$）在同一篇文章里否证。命题 12.3 的不同之处：$\eta$ 在 $H\eta\|m\|$ 与 $\sqrt{H}\eta\sqrt{\Sigma/N}$ 中**同阶出现**，比值只依赖 $HN$。所以

$$
\underbrace{H=\Omega(\delta^{-p})}_{\text{可被 }\eta\mapsto\eta/\delta\text{ 抵消}}\qquad\Longrightarrow\qquad \underbrace{HN=\Omega(\delta^{-2p})}_{\text{与 }\eta\text{ 无关}} .
$$

后者才是"真实成本"。注意指数从 $\delta^{-p}$ 变成 $\delta^{-2p}$：这不是加强同一个命题，而是**换了一个命题**（分辨率 vs 步长预算）。

---

## 12.4 与旧稿 $H$ 陈述的统一（必须改的表述）

旧稿同时写着 (i) $H=\Omega(1/\delta)$（定理 4.1）、(ii) $\inf_{\delta>0}H(\delta)=O(1)$（定理 4.1am）。这两条**不矛盾但也不构成算法类结论**，因为 $H=\sum\eta$ 不是算法代价。统一后的表述是三句话：

1. **固定 $\delta$ 的步长预算**：$H(\delta)=\Theta(\delta^{-p})$（双边，旧编号推论 4.1c；$p=1,2$ 对应加法/二次平滑，常数 $C_G,C'_G$ 精确——这些精确常数保留）。
2. **固定 $\delta$、固定步长上限 $\eta\le\eta_{\max}$ 的步数**：$N_{\rm step}=\Omega(1/(\eta_{\max}\delta^p))$（旧编号推论 4.1b）。这是**有条件的**步数下界：条件是步长不随 $\delta$ 增长。
3. **无条件的真实成本**：分辨 drift 方向需 $N_{\text{sample}}=\Theta(\delta^{-2p})$ 个样本；累计 drift 超过噪声需 $H\!\cdot\!N=\Omega(\delta^{-2p})$ 个样本（定理 12.2、命题 12.3）。**这是本文唯一的"真实成本下界"**，且与 $\eta$ 无关。

同时必须说明 $\inf_\delta H=O(1)$ 的含义：它是在**允许调 $\delta$**（把平滑当成超参搜索）时的最小预算，与第 1、2 条（固定 $\delta$）不是同一句话。旧稿把二者并列成"两条定理"，读者会正确地读成"前者不是算法类结论"。本文按上面三条重写，不再并列。

---

## 12.5 为什么 Monte Carlo 问题是实的（RLVR 的黑箱 verifier）

上述下界预设"drift 必须被估计"。这个预设需要辩护，否则会被"pool 已知就可以解析算出 $\nabla J$"反驳。

- 在 tabular bandit 里 $r_q$ 是显式向量，$\nabla J=\sum_q\mu_q\Pi r_q$ **确实**可以解析计算，此时任何 Monte Carlo 下界都被"直接算"击败。
- 在 RLVR 里 $r_q(a)$ 由**黑箱 verifier** 给出（执行代码、比对答案、跑单测），动作空间是全部可能回复（$|A|$ 天文数字），$\pi_\theta$ 是 LLM。$\nabla J$ **不可解析计算**：它需要 $\mathbb E_{a\sim\pi_\theta}[r(a)S(a)]$，而 $r$ 只能逐点查询。
- 因此"用 $N$ 个样本估计 drift"不是本文的建模选择，而是 RLVR 的**唯一可用信息**。分辨率界 (c)(d) 与命题 12.3 在这个意义上是对**唯一可行估计方式**的限制（而不是"任何算法"的限制，(a)(b) 的地位见 §12.6）。

**但**：本文的定理仍然只在 bandit/contextual bandit 上陈述（$A$ 有限、softmax tabular）。把它搬到 LLM 需要 (i) 用 $|A|=\infty$ 替换有限和（此时"$K=|A|$"的构造、以及 $\operatorname{tr}\Sigma\ge(A-1)c_-$ 的维数因子都失效或变成 $\infty$），(ii) 处理策略类非 tabular 的 Fisher 几何。本文**不声称** LLM 版本的**统计**结论（维数因子失效），只声称：在有限动作的模型里，归一化使方向分辨的样本成本从 $\Theta(1)$ 变成 $\Theta(\delta^{-2p})$。**但符号型结论（第 1 节）可以搬过去**：由 `proof/16` 命题 16.1（Trajectory-Level Reduction），序列级 outcome reward 下的 token 级 GRPO 精确等于宏动作空间 $\mathcal V^H$ 上的 bandit GRPO，故符号律的代数部分逐字成立（只把 Gram 换成梯度余弦矩阵）。

---

## 12.6 本文件**不**声称的内容

1. **不是逐实例下界，而且逐实例下界不可能存在。** pool、$\delta$、$G$ 已知时 $m=\mathbb E[g]$ 是有限和、可直接算，$\hat m\equiv m$ 零方差。"样本均值需要 $\Sigma/N$ 方差"是**恒等式**（定理 12.2(a)）。要得到真正的下界必须在 **pool 类**上做 minimax（Le Cam / two-point），本文没做；第一轮把 (a) 包装成"任何无偏估计量"是错的（审稿人 P0-2 指出，成立）。
2. **不是优化下界。** 一个不需要分辨方向的算法（已知 $\nabla J$ 方向、直接取大步长）不受 (c) 约束。命题 12.3 只约束"drift 主导噪声"这一性质，不约束最终 suboptimality。$\eta$ 也可以自由选择（命题 12.3 的结论只依赖 $HN$）。
3. **van Trees 只对 Gaussian **位置**族成立**（定理 12.2(b)），而算法的 $\delta$-族不是位置族。对算法真实的离散分布，同一速率可由 two-point 方法 + 局部 KL 展开得到，本文未逐条写出（标准技术，不是新困难）。
4. **只对 population / kernel 权重成立。** $\Theta(\delta^p)$ 的 drift 律属于 $w=\varphi(\delta/\sigma)/\sigma$；样本 std 权重 $1/(s+\delta)$ 有 $O(1/G)$ 的非消失偏置（定理 12.2(g)、`proof/15` 定理 15.6），指数律在 $\delta^p\lesssim1/G$ 处饱和。第一轮把两个不同估计量的 drift 律与噪声界并列，已修正。
5. **常数不精确**：$c_-$ 只证存在性，$c_+\le2G$ 显式但松；上界含 $\log(1/\beta)$。因此"$\Theta$"是在固定 $G,A$、$\delta\to0$、$N\to\infty$ 的联合极限下、忽略常数与 $\log$ 的意义上。
6. **$\Delta$ 族：$N=\Theta(\Delta^{-2})$，不是 $\Delta^{-4}$**（定理 12.2(e)）；后者只在"总样本 $HN$ 且 $H=\Theta(\Delta^{-2})$"的口径下成立，是不同的量。

