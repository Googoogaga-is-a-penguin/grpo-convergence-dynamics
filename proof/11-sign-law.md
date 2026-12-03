# 11. 符号律与二分：per-prompt 方差归一化何时前进、何时反学习

> 本文件是 `report.md` §1 的主定理（定理 1.1–1.3）的完整证明。它是本项目的主结果；`proof/08` 的镜像对缺陷律（定理 8.3）在本文件中被降为 $|A|=2$ 的推论（推论 11.6）。
>
> **地位**：定理 11.3 是一个**不定二次型判据**。`proof/08` 的 8.3(7)（$\kappa<0$）与 8.5u（$W_+-W_-$）是它的**精确特例**（$|A|=2$，见推论 11.6）；8.5f/8.5i 是同一现象在镜像族 + 平滑 + 样本 std 下的 $\delta>0$ 版本（其 $\delta\to0$ 的 population 极限由本定理的判据决定）；8.5aj 的 $\cos\phi<0$ 与 $Q<0$ 是同一个对象。定理 11.4 把它接成"正性 $\Rightarrow$ 单调 $+$ 驻定 / 零 $\Rightarrow$ 停滞 / 负性 $\Rightarrow$ 开邻域内 $J$ 下降"的**三分**。
>
> **本文不声称新的技术工具**。用到的三件东西都是标准的：(a) score-function 恒等式 + baseline（REINFORCE，引理 11.1）；(b) 一个二次型的配方（引理 11.2、定理 11.3）；(c) 梯度相关向量场的 Lyapunov 论证（定理 11.4）。新内容是**把 (b) 写成判据**：负 progress 不是余维薄集上的巧合，而是一个开锥上的现象，并且它的发生条件可以被精确刻画。
>
> **第二轮修订（针对 `reviews/review-r2.md` 与 `reviews/sage-a1.md`）**：定理 11.4(a4) 的离散步换成正确的**两项界**（§11.4）；(c) 的"二分"改成**三分**（$Q>0$ / $Q\equiv0$ / $Q<0$，§11.4）；新增**定理 11.3(iv)：等角池的一般符号判据**（§11.3，把 (ii) 与 (iii) 统一成一条公式）；注 11.3' 的"零 drift 是薄集"**是错的**，已改为注 11.3'''（$K\ge|A|$ 时零 drift 集是**开集**）；§11.5.3 的有限 $G$ 表改用精确算术重算（第一轮脚本 $G=6$ 行有 bug）。边界动力学（吹起、$|A|=2$ 的完整定理、正支的顶点排除）见 **`proof/13-boundary-dynamics.md`**；安全证书见 **`proof/14-safety-cone.md`**；样本 std 的迁移与有限 $G$ 偏置见 **`proof/15-sample-bias.md`**；序列级归约/成本轴/非可积性见 **`proof/16-reductions.md`**。

---

## 11.0 记号与设定

固定有限动作集 $A$（记 $|A|=A$）、$K$ 个 prompt、混合权重 $\mu\in\Delta_K$（$\mu_q>0$）。单状态 contextual bandit：共享 tabular softmax 策略

$$
\pi_\theta(a)=\frac{e^{\theta_a}}{\sum_{b}e^{\theta_b}},\qquad \theta\in\mathbb R^{A},
$$

prompt $q$ 的奖励向量 $r_q\in\mathbb R^{A}$，目标

$$
J(\theta)=\sum_{q}\mu_qJ_q(\theta),\qquad J_q(\theta)=\sum_a\pi_\theta(a)\,r_q(a)=\pi_\theta^\top r_q .
$$

记 $D=\operatorname{diag}(\pi)$、$\mathbf 1=(1,\dots,1)^\top$、$\Pi=D-\pi\pi^\top$（softmax 的 Fisher 信息矩阵）。对奖励向量 $r$ 记

$$
\bar r=\pi^\top r,\qquad \tilde r=r-\bar r\mathbf 1,\qquad \sigma(r)=\|\tilde r\|_\pi:=\Bigl(\sum_a\pi_a\tilde r(a)^2\Bigr)^{1/2},
$$

即 $\sigma(r)=\operatorname{sd}_\pi(r)$。对 $k=1,2$ 记

$$
\langle x,y\rangle_{\pi^k}:=\sum_a\pi_a^k\,x(a)\,y(a).
$$

两个内积都只用于**均值零**向量（本文出现的向量 $\tilde r_q,v_q,\nabla J,\mathbb E[g]$ 全部均值零），因此都是正定的。

**估计量**：每个 prompt 采 $G$ 个动作，$\hat A_{q,i}=(R_{q,i}-\bar R_q)w_q$，$g_q=\frac1G\sum_i\hat A_{q,i}S_{q,i}$，$S=\nabla_\theta\log\pi_\theta(a)=e_a-\pi$，$g=\sum_q\mu_qg_q$。

**权重类**：$w_q>0$ 与当前群组无关（$\theta$ 的确定性函数，或只依赖独立 pilot/历史 $\mathcal F_{n-1}$）。**population per-prompt std** 指 $w_q=1/\sigma(r_q)$。（样本 std $w_q=1/s_q$ 依赖当前群组，**不在**本文件的定理范围内，见 §11.7。）

**"时间"**：$H$ 表示累计步长，$\mathrm dJ/\mathrm dH:=\nabla_\theta J\cdot\mathbb E[g]$ 是**欧氏**配对（$\theta$ 坐标下的普通点积）。这是无歧义的：它等于 $\dot J$ 沿 ODE $\dot\theta=\mathbb E[g]$。任何内积记号只用于**描述**该数或它的正倍数。

**注 11.0′（三个归一化约定；全项目统一，第四轮新增）** 全项目有且只有三个地方会丢一个 $\kappa_G:=1-\frac1G$，约定如下（`experiments/r4_checks.py` 文件头逐字重复这三条）：

1. **drift**：$F=\mathbb E[g\mid\theta]=\kappa_G\sum_q\mu_q\frac1{\sigma_q}\Pi r_q$。**$\kappa_G$ 恒在**；"population"仍然带 $\kappa_G$，只有 $G=\infty$ 时它才等于 $1$。
2. **吹起系数**：`proof/13` 命题 13.2 的 $h_b:=\kappa_G\sum_q\mu_q\Delta_{q,b}/s_q(y)$，故 $\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$ 与 $Q$ 都**含一个** $\kappa_G$（对 $\kappa_G$ 线性）。第三轮 `experiments/r3_checks.py` 的 §A5 把 $h$ 写成不含 $\kappa_G$、而 §H2 含，导致同一个 $\Lambda$ 差 $1/\kappa_G=3/2$ 倍（0.522145 对 0.348097）。
3. **$Q$**：$Q:=\langle\nabla_\theta J,F\rangle$（$\theta$ 坐标下的欧氏配对），因此**自动含** $\kappa_G$。凡引用"population 值"必须写 $Q/\kappa_G$；第三轮 §1.3(d)/§1.7 的 $[-0.206,+0.081]$ 是 $Q/\kappa_G$，而 §1.4 的 $-0.29(1-\frac1G)$ 是含 $\kappa_G$ 的——同一符号两种归一化，本轮统一为**含 $\kappa_G$**（$G=3$ 时 $120^\circ$ 池的值域 $[-0.314094,+0.123737]$）。

**推论（速率的读法）**：$\varepsilon=1-\pi_a$ 满足 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda(y)(1+O(\sqrt\varepsilon))$，故 $1-\pi_a(t)\sim4/(\Lambda(y^\star)^2t^2)$——常数是 $4/\Lambda^2$，**不是** $4/(\kappa_G\Lambda)^2$。

---

## 11.1 引理（单 prompt 漂移恒等式）

**引理 11.1** 固定 $\theta$。若 $w_q$ 与当前群组无关且 $\mathbb E[w_q^2]<\infty$，则

$$
\mathbb E[g_q\mid\theta]=\Bigl(1-\frac1G\Bigr)w_q\,\nabla_\theta J_q(\theta),\qquad \nabla_\theta J_q=\Pi r_q=D\tilde r_q=\sigma_q\,Dv_q,
$$

其中 $\sigma_q:=\sigma(r_q)$、$v_q:=\tilde r_q/\sigma_q$（故 $\|v_q\|_\pi=1$）。特别地 $\|\nabla_\theta J_q\|_2=\|D\tilde r_q\|_2=\sigma_q\sqrt{m_q}$，其中 $m_q=\langle v_q,v_q\rangle_{\pi^2}$；**注意** $\|\nabla_\theta J_q\|_\pi\ne\sigma_q$（只在 $\pi$ 均匀时 $=\sigma_q/|A|$）——$\sigma_q$ 是奖励的标准差，不是梯度的 Fisher 范数（见注 11.2'）。

**证明**：$R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$，其中 $\bar R_{-i}$ 是去掉第 $i$ 个样本的均值。固定其余 $G-1$ 个样本（因而固定 $\bar R_{-i}$ 与 $w_q$），对第 $i$ 个样本取条件期望：

$$
\mathbb E\bigl[(R_i-\bar R_{-i})S_i\mid \text{其余}\bigr]=\mathbb E[R_iS_i\mid\theta]-\bar R_{-i}\,\mathbb E[S_i\mid\theta]=\nabla_\theta J_q-0,
$$

因为 $\mathbb E[S_i\mid\theta]=\sum_a\pi_a(e_a-\pi)=0$（baseline 恒等式），而 $\mathbb E[R_iS_i\mid\theta]=\sum_a\pi_ar_q(a)(e_a-\pi)=D r_q-\pi(\pi^\top r_q)=\Pi r_q$。对 $i$ 求和并除以 $G$ 得 $(1-1/G)w_q\Pi r_q$。最后 $\Pi r_q=D(r_q-\bar r_q\mathbf 1)=D\tilde r_q$、$\|\tilde r_q\|_\pi=\sigma_q$、且 $\|D\tilde r_q\|^2_\pi=(D\tilde r_q)^\top\Pi(D\tilde r_q)=\tilde r_q^\top D\Pi D\tilde r_q=\tilde r_q^\top\Pi\tilde r_q=\sigma_q^2$（用 $D\Pi D=D\Pi=\Pi D$，因为 $\Pi\pi=0$）。$\square$

**注 11.1'** 引理 11.1 对**任意**动作数 $A$、任意 interior $\pi$、任意 $G\ge2$ 成立，且不需要平滑。它是"归一化把梯度按 prompt 缩放"的全部内容的精确形式。

---

## 11.2 引理（进度恒等式；二次型的来源）

**引理 11.2** 记 $m_q:=\langle v_q,v_q\rangle_{\pi^2}\in(0,1]$、$M_{qr}:=\langle v_q,v_r\rangle_{\pi^2}$（对称、半正定）。设 $w_q=1/\sigma_q$（population per-prompt std）。则

$$
\frac{\mathrm dJ}{\mathrm dH}=\nabla_\theta J\cdot\mathbb E[g] =\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,\sigma_q\,M_{qr} =\Bigl(1-\frac1G\Bigr)\mu^\top D_\sigma M\,\mu ,
$$

其中 $D_\sigma=\operatorname{diag}(\sigma_1,\dots,\sigma_K)$。**等价形式**

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\bigl\langle \bar r,\ \bar v\bigr\rangle_{\pi^2}, \qquad \bar r:=\sum_q\mu_q\tilde r_q=\sum_q\mu_q\sigma_qv_q,\quad \bar v:=\sum_q\mu_qv_q .
$$

对一般与群组无关的权重 $w_q$（不限于 $1/\sigma_q$），把 $\sigma_q$ 换成 $w_q\sigma_q$ 即得

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,w_r\,\sigma_q\,\sigma_r\,M_{qr} =\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,w_r\,\tilde r_q^\top D^2\tilde r_r .
$$

**证明**：由引理 11.1，$\nabla_\theta J=\sum_q\mu_q\sigma_qDv_q$ 与 $\mathbb E[g]=(1-1/G)\sum_q\mu_qDv_q$。二者都是均值零向量，欧氏点积给出

$$
\nabla_\theta J\cdot\mathbb E[g]=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\sigma_q\,(Dv_q)\cdot(Dv_r) =\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\sigma_q\langle v_q,v_r\rangle_{\pi^2},
$$

因为 $(Dx)\cdot(Dy)=\sum_a\pi_a^2x_ay_a=\langle x,y\rangle_{\pi^2}$。等价形式由 $M_{qr}=\langle v_q,v_r\rangle_{\pi^2}$ 与 $\bar r=\sum\mu_q\sigma_qv_q$ 直接得到。一般 $w_q$ 的情形同理（$\mathbb E[g]=(1-1/G)\sum\mu_qw_qD\tilde r_q$）。半正定性与 $m_q\le 1$：$M$ 是向量 $Dv_q$ 的 Gram 矩阵；$m_q=\sum_a\pi_a^2v_q(a)^2\le\sum_a\pi_av_q(a)^2=1$，等号仅在 $v_q$ 的支撑落在 $\{\pi_a=1\}$ 上时成立，故对 interior $\pi$ 有 $m_q<1$ 严格。$\square$

**注 11.2'（三种归一化/内积约定；与 review-r1 §7 的对齐）** 同一个符号结论有三种写法，**数值不同**，务必区分：

1. **本文件的写法（= 实际算法）**：算法按 $w_q=1/\sigma_q$ 归一化（$\sigma_q=\operatorname{sd}_\pi(r_q)$，GRPO 的样本 std 的 population 版），配对用 $\langle\cdot,\cdot\rangle_{\pi^2}$，Gram 的对角元是 $m_q<1$。式 $(\ast)$ 是**恒等式**。
2. **梯度范数归一化**：若算法按 $w_q=1/\sigma'_q$ 归一化（$\sigma'_q:=\|\nabla_\theta J_q\|_\pi=\|D\tilde r_q\|_\pi$），配对用 $\langle\cdot,\cdot\rangle_\pi$，则 Gram 的对角元 $=1$，得到

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,\sigma'_q\,\langle v_q,v_r\rangle_\pi .
$$

   这**不是**同一个估计量：$\sigma'_q/\sigma_q$ 依赖 $r_q$ 的方向，一般随 $q$ 变。只有 $\pi$ 均匀时二者只差常数（$\Pi^k=\Pi/A^{k-1}$、$\sigma'_q=\sigma_q/A$、$\langle\cdot,\cdot\rangle_{\pi^2}=A^{-1}\langle\cdot,\cdot\rangle_\pi$，故 $\sigma_q\langle\cdot,\cdot\rangle_{\pi^2}=\sigma'_q\langle\cdot,\cdot\rangle_\pi$，逐项相消）。`proof/08` 定理 8.5y 的阶数律用的是这一族权重（$w=\varphi(\delta/\sigma'_q)/\sigma'_q$）；换成 std 归一化后**阶数律不变**，只多一个因子 $\sqrt{m_0}$（因为 $\|Dv_0\|_\pi=\sqrt{m_0}$）。
3. **混合写法（review-r1 §7）**：用 $\sigma'_q$ 作尺度但把 $\langle\nabla J,\mathbb E[g]\rangle_\pi$ 称为"内积"。$\pi$ 均匀时 $\langle\nabla J,\mathbb E[g]\rangle_\pi=\mathrm dJ/\mathrm dH\,/\,|A|$，**不是** $\mathrm dJ/\mathrm dH$。两个数同号（$|A|>0$），所以符号结论一致，绝对值差因子 $|A|$。

   本文件一律用写法 1 陈述定理，并在 §11.5 的实例中同时报告 $\mathrm dJ/\mathrm dH$ 与 $\langle\nabla J,\mathbb E[g]\rangle_\pi$ 两个数（二者相差 $|A|=3$）。

---

## 11.3 定理（符号律）

**定理 11.3**（sign law） 设定同 §11.0，population per-prompt std 权重。记 $m_q=\langle v_q,v_q\rangle_{\pi^2}$、$M_{qr}=\langle v_q,v_r\rangle_{\pi^2}$。

**(i) 等尺度（无损情形）** 若 $\sigma_q\equiv\sigma>0$（所有 prompt 的奖励尺度相同），则对任意 $\mu\in\Delta_K$、任意 $\pi$、任意 $\theta$，

$$
\frac{\mathrm dJ}{\mathrm dH}=\frac{\sigma}{1-1/G}\,\bigl\|\mathbb E[g]\bigr\|^2\ \ge 0,
$$

且等号当且仅当 $\mathbb E[g]=0$（当且仅当 $\nabla J=0$）。此时 $\mathbb E[g]=(1-1/G)\nabla J/\sigma$，即 per-prompt 归一化与 global 归一化**恒等**（只差正标量 $(1-1/G)/\sigma$）。

**(ii) $K=2$ 的显式阈值** 设 $K=2$、$\mu_1,\mu_2>0$、$\sigma_1\ne\sigma_2$ 时

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\Bigl[\mu_1^2\sigma_1m_1+\mu_2^2\sigma_2m_2+\mu_1\mu_2(\sigma_1+\sigma_2)M_{12}\Bigr], \qquad |M_{12}|\le\sqrt{m_1m_2}.
$$

令 $A_q:=\mu_q\sigma_q\sqrt{m_q}$，则

$$
\frac{\mathrm dJ}{\mathrm dH}\ \ge\ \Bigl(1-\frac1G\Bigr)\frac{(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)}{\sigma_1\sigma_2},
$$

等号当且仅当 $M_{12}=-\sqrt{m_1m_2}$（在 $\pi^2$ 度量下精确对径）。因此

- **充分非负**：$(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)\ge0$（"$\mu$ 与 $\mu\sigma$ 同序"）$\Rightarrow$ $\mathrm dJ/\mathrm dH\ge0$，**与方向无关**；
- **负性判据**：若 $(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)<0$（"反序"），则

$$
\frac{\mathrm dJ}{\mathrm dH}<0\iff M_{12}<-T,\qquad T:=\frac{\mu_1^2\sigma_1m_1+\mu_2^2\sigma_2m_2}{\mu_1\mu_2(\sigma_1+\sigma_2)}\in\bigl(0,\sqrt{m_1m_2}\bigr).
$$

  即负 progress 需要**同时**满足：(a) 尺度与混合权重反序，(b) 两个方向在 $\pi^2$ 度量下接近对径（"近镜像"）。等尺度时 $T\ge\sqrt{m_1m_2}$，判据空——与 (i) 一致。

**(iii) $K\ge3$：负集有非空内部** 存在有理数数据 $(\mu,\{v_q\},\sigma)$ 使 $\mathrm dJ/\mathrm dH<0$ 且 $\nabla J\ne0$，并且满足该不等式的 $(\mu,\{v_q\},\sigma)$ 集合含该点的一个开邻域。显式证书见 §11.5：$|A|=3$、$\pi$ 均匀、$\langle v_q,v_r\rangle_\pi=-\frac12$（$q\ne r$）、$\sigma'=(1,1,10)$、$\mu=(\frac12,\frac3{10},\frac15)$ 给出

$$
\frac{\mathrm dJ}{\mathrm dH}=-\frac{29}{100}\Bigl(1-\frac1G\Bigr)\qquad(\text{精确}),\qquad \nabla J\ne0 .
$$

**(iv) 等角池的一般判据（$K\ge2$、$\pi$ 均匀）** 设 $\pi$ 均匀、$K\le|A|$、方向两两等角：$\langle v_q,v_r\rangle_\pi=-\frac1{K-1}$（$q\ne r$）。则

$$
\boxed{\ \frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\frac{K}{(K-1)|A|}\sum_{q=1}^K\mu_q\sigma_q\Bigl(\mu_q-\frac1K\Bigr)\ }
$$

故 $\operatorname{sgn}\frac{\mathrm dJ}{\mathrm dH}=\operatorname{sgn}\sum_q\mu_q\sigma_q(\mu_q-\frac1K)$；负集是 $\mu$-单纯形中由一条**二次不等式**给出的显式开区域。等价地，把 $\delta_q:=\mu_q-\frac1K$（$\sum_q\delta_q=0$）代入：

$$
\sum_q\mu_q\sigma_q\Bigl(\mu_q-\frac1K\Bigr)=\frac1K\sum_q\sigma_q\delta_q+\sum_q\sigma_q\delta_q^2 .
$$

**证明**：

*引理 11.2* 给出 $\mathrm dJ/\mathrm dH=(1-1/G)\sum_{q,r}\mu_q\mu_r\sigma_qM_{qr}$。

(i) 若 $\sigma_q\equiv\sigma$，则 $\sum_{q,r}\mu_q\mu_r\sigma_qM_{qr}=\sigma\sum_{q,r}\mu_q\mu_r\langle v_q,v_r\rangle_{\pi^2}=\sigma\langle\bar v,\bar v\rangle_{\pi^2}=\sigma\|\bar v\|^2_{\pi^2}$。又 $\mathbb E[g]=(1-1/G)\sum_q\mu_qDv_q=(1-1/G)D\bar v$，故 $\|\mathbb E[g]\|^2=\|(1-1/G)D\bar v\|^2=(1-1/G)^2\langle\bar v,\bar v\rangle_{\pi^2}$（欧氏范数；$(Dx)\cdot(Dx)=\langle x,x\rangle_{\pi^2}$），代入即得。等号：$\bar v=0\iff\mathbb E[g]=0$；又 $\mathbb E[g]=(1-1/G)\nabla J/\sigma$，故等价于 $\nabla J=0$。

(ii) 直接展开 $K=2$ 的二次型并用 $\langle v_q,v_q\rangle_{\pi^2}=m_q$。Cauchy–Schwarz 给 $|M_{12}|\le\sqrt{m_1m_2}$，故 $\mu_1\mu_2(\sigma_1+\sigma_2)M_{12}\ge-\mu_1\mu_2(\sigma_1+\sigma_2)\sqrt{m_1m_2}$，代入并用 $A_q=\mu_q\sigma_q\sqrt{m_q}$ 整理：$\frac{A_1^2}{\sigma_1}+\frac{A_2^2}{\sigma_2}-A_1A_2(\frac1{\sigma_1}+\frac1{\sigma_2})=\frac{(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)}{\sigma_1\sigma_2}$。等号条件由 Cauchy–Schwarz 的等号条件给出。阈值：$T<\sqrt{m_1m_2}\iff\sigma_1\sigma_2(\frac{A_1^2}{\sigma_1}+\frac{A_2^2}{\sigma_2})<A_1A_2(\sigma_1+\sigma_2)\iff(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)<0$（两边同乘 $\sigma_1\sigma_2/A_1A_2$ 后整理），即恰为反序条件——故反序 $\Rightarrow T<\sqrt{m_1m_2}$，判据非空。等尺度时 $A_q=\mu_q\sigma\sqrt{m_q}$，$(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)=(A_1-A_2)^2\sigma\ge0$，故 $T\ge\sqrt{m_1m_2}$。

(iii) 见 §11.5 的精确证书；开性由 $\mathrm dJ/\mathrm dH$ 对 $(\mu,v,\sigma)$ 的连续性（多项式）与 $-\frac{29}{100}<0$ 的严格性给出；$\nabla J\ne0$ 也是开条件。

(iv) $\pi$ 均匀时 $\langle\cdot,\cdot\rangle_{\pi^2}=\frac1{|A|}\langle\cdot,\cdot\rangle_\pi$，故 $m_q=\frac1{|A|}\cdot1=\frac1{|A|}$、$M_{qr}=-\frac1{(K-1)|A|}$（$q\ne r$）。由引理 11.2，

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\Bigl[\frac1{|A|}\sum_q\mu_q^2\sigma_q-\frac1{(K-1)|A|}\sum_{q\ne r}\mu_q\mu_r\sigma_q\Bigr].
$$

用 $\sum_{q\ne r}\mu_q\mu_r\sigma_q=\sum_q\mu_q\sigma_q(1-\mu_q)$ 与 $1+\frac1{K-1}=\frac K{K-1}$、$\frac1{K-1}=\frac K{K-1}\cdot\frac1K$：

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\frac{1}{|A|}\Bigl[\frac K{K-1}\sum_q\mu_q^2\sigma_q-\frac1{K-1}\sum_q\mu_q\sigma_q\Bigr] =\Bigl(1-\frac1G\Bigr)\frac{K}{(K-1)|A|}\sum_q\mu_q\sigma_q\Bigl(\mu_q-\frac1K\Bigr).
$$

最后把 $\mu_q=\frac1K+\delta_q$ 代入：$\sum_q\mu_q\sigma_q(\mu_q-\frac1K)=\sum_q(\frac1K+\delta_q)\sigma_q\delta_q=\frac1K\sum_q\sigma_q\delta_q+\sum_q\sigma_q\delta_q^2$ ✓。$\square$

**注 11.3a（(iv) 的两个退化检验 —— 与 (ii) 和 §11.5 的相容性）**

1. **$K=2$**：等角条件变成 $\langle v_1,v_2\rangle_\pi=-1$（精确对径）。式 $(iv)$ 给 $\frac{\mathrm dJ}{\mathrm dH}=(1-\frac1G)\frac{2}{|A|}\sum_q\mu_q\sigma_q(\mu_q-\frac12)=(1-\frac1G)\frac1{|A|}(\mu_1-\mu_2)(\mu_1\sigma_1-\mu_2\sigma_2)$，与推论 11.6 的缺陷律逐字一致（$|A|=2$ 时 $m=\frac12=\frac1{|A|}$）。数值复核（`experiments/r2_checks.py` §A）：$\sigma=(3,10)$、$\mu=(\frac25,\frac35)$、$G=3$ 时两边都给 $0.32$。
2. **$K=3$、$120^\circ$**：在 $\sigma=(3,3,30)$、$\mu=(\frac12,\frac3{10},\frac15)$ 上 $\sum_q\mu_q\sigma_q(\mu_q-\frac13)=\frac14-\frac3{100}-\frac45=-\frac{29}{50}$，代入 $(iv)$ 的因子 $\frac{K}{(K-1)|A|}=\frac{3}{6}=\frac12$ 得 $-\frac{29}{100}(1-\frac1G)$ ✓，与 §11.5.2 的精确证书一致。随机检验：300 组随机等角池（$K=|A|=2..6$，$\pi$ 均匀，随机 $\sigma,\mu,G$）上 $(iv)$ 的相对偏差 $<10^{-50}$。

**注 11.3b（等角族在均匀 $\mu$ 处是"精确停滞"—— 三分律的第三支就住在这里）** 在 $(iv)$ 中取 $\mu_q\equiv\frac1K$：每一项的因子 $(\mu_q-\frac1K)$ 为零，故 $Q\equiv0$。这不是偶然：等角族满足 $\sum_qv_q=0$，故 $\mu$ 均匀时 $\bar v=0$，由推论 11.7 得 $\mathbb E[g]=0$ **精确**。§11.5 的实例正是"零 drift 点 $+$ $\mu$ 偏离 $1/3$"，这与 `review-r2.md` §4 的观察一致。（这一支正是 `proof/08` 的主结果；旧版把它漏在二分之外，见 §11.4(c) 的三分修正。）

**注 11.3'（第一轮的"薄集"说法是错的 —— 已删除并替换为注 11.3'''）** 第一轮写"精确零 drift 是余维 $\ge K-2$ 的薄集，而 (iii) 是开集，故 (iii) 更强"。**这个说法在 $K\ge|A|$ 时是错的**，审稿人指出得对。正确的几何见下。

**注 11.3'''（零 drift 集的正确余维：$K\ge|A|$ 时它是开集）** 由推论 11.7，population per-prompt std 下

$$
\mathbb E[g]=0\iff 0\in\operatorname{conv}\{v_q\}.
$$

把 $(v_1,\dots,v_K)$ 看作 $(\mathcal S^{A-2})^K$ 中的点（$\mathcal S^{A-2}$ 是 $\{x:\sum_a\pi_ax_a=0,\ \|x\|_\pi=1\}$，维数 $A-2$），把 $\mu\in\Delta_K^\circ$ 看作 $K-1$ 维开单纯形。条件 $0=\sum_q\mu_qv_q$ 是"$0$ 落在 $\mu\mapsto\sum_q\mu_qv_q$ 的像里"；对一般位置，像是 $(K-1)$ 维的，而所在空间维数是 $A-1$，故该条件的余维是

$$
(A-1)-(K-1)=A-K .
$$

因此：

- **$K<A$**：余维 $\ge1$，是**薄集**（$K=2$ 时退化为 $v_2=-v_1$，余维 $A-2$——这正是镜像对/负仿射族的位置）；
- **$K\ge A$**：余维 $\le0$，即 $0\in\operatorname{int}\operatorname{conv}\{v_q\}$ 是**开条件**：一旦某个 $K$ 元组满足，它的一个邻域全满足。$K=|A|$ 的 one-hot 族（`proof/08` 8.5z，$\mu_q\propto\sigma_q$）就是内部点的显式例子。

**结论（并且对本文有利）**：精确零 drift **不是**薄集，而是在 $K\ge|A|$ 上**开**的——旧缺陷律比第一轮说的更重要。真正薄的只有两处：(a) $K<A$ 时的零 drift 集（余维 $A-K$）；(b) 负仿射族 $r_1=\alpha r_0+\beta$（$\alpha<0$）在**奖励参数**中是余维 $K-2$ 的子流形（`proof/08` 8.5k），它的开性只在"$\alpha,\beta$ 自由而 $r_0$ 固定"的参数化下成立。这也说明"$K=|A|$ 不可实现"是 one-hot 构造**唯一**的真限制（`report.md` §1.5 第 2 条），而不是零 drift 判据的限制。

**注 11.3''''（三分律的第三支非空）** 注 11.3b 给出一个具体机制（等角族 + 均匀 $\mu$），推论 11.7 + 注 11.3''' 给出一般的刻画。因此 §11.4(c) 的三支都非空。

**注 11.3''（$K\ge3$ 的机制）** 定理 11.3(ii) 说明 $K=2$ 的负性需要"近对径 + 反序"两个条件同时成立。$K\ge3$ 时**第二个条件可以放松**：只要大尺度 prompt 的方向与大权重 prompt 的方向负相关，第三个 prompt 就可以把"配平"补上，使负性在 $\mu$ 的开集上发生而**不需要**任何一对方向对径。§11.5 的实例即如此：三对方向的内积都是 $-1/2$（离对径很远），但 $Q=-29/100<0$。

---

## 11.4 定理（动力学二分）

记 $F(\theta):=\mathbb E[g\mid\theta]$（population drift，权重 $w_q=1/\sigma_q$），考虑 ODE

$$
\dot\theta=F(\theta),\qquad \pi(t)=\pi_{\theta(t)} .
$$

$F$ 在 $\{\theta:\sigma_q(\theta)>0\ \forall q\}$ 上解析（$r_q$ 非常数时该集合为全空间）。记 $J^*=\max_a\bar r(a)$（bandit 的全局最优值，$\bar r=\sum_q\mu_qr_q$）。

**定理 11.4**（二分）

**(a) 正性 $\Rightarrow$ 单调 $+$ 驻定**（不是"$J\to J^*$"；边界结论见 `proof/13`）。若存在 $c>0$ 使

$$
Q_\theta(\mu):=\frac{\mathrm dJ}{\mathrm dH}\Big|_\theta\ \ge\ c\,\|\nabla_\theta J\|^2\qquad\text{对所有 }\theta\text{ 成立},
$$

则

1. $t\mapsto J(\pi(t))$ 单调不减，且 $\displaystyle\int_0^\infty\|\nabla J(\theta(t))\|^2\mathrm dt\le\frac{J^*-J(\theta(0))}{c}$；
2. $\|\nabla J(\theta(t))\|\to0$；$\{\pi(t)\}$ 在单纯形内相对紧，$\omega$-极限集非空紧（在 $\pi$ 空间），其中每点满足 $\nabla J=0$；
3. **bandit 无伪稳定点**：interior 点 $\nabla J=0$ $\iff$ $\bar r$ 为常数 $\iff$ $J=J^*$。因此在任一满足 $\min_a\pi_{\theta(t)}(a)\ge\varepsilon_0>0$ 的轨迹段上，$J(\pi(t))\to J^*$，且

$$
J^*-J(\theta(t))\ \le\ \frac{1}{\varepsilon_0}\,\|\nabla J(\theta(t))\|\ \longrightarrow 0 .
$$

4. **离散化（Euler，常数步长）**：设 $F$ 在轨迹的紧邻域上 Lipschitz，$L_F$ 是 $\|\nabla^2J\|$ 与 $\mathrm{Lip}(F)$ 的一个公共上界，$\bar B:=\sup_\theta\|F(\theta)\|$。若 $\eta\le c/(2L_F)$，则对任意 $N$

$$
\boxed{\ \min_{0\le n<N}\|\nabla J(\theta_n)\|^2\ \le\ \frac{J^*-J(\theta_0)}{c\,H_N}+\frac{\eta\,L_F\,\bar B^2}{2c}\ }\qquad H_N:=N\eta .
$$

    **必须保留两项。** 第二项是 $O(\eta)$ 的**地板**：固定 $\eta$ 时迭代停在 $\|\nabla J_n\|=O(\sqrt\eta)$ 的邻域，而不会持续下降到 $0$（这与 $Q\ge c\|\nabla J\|^2$ 不矛盾：该假设只约束**连续时间**的 $\dot J$，不约束噪声地板）。若额外有 $\|F\|\le C\|\nabla J\|$，则第二项可并入第一项：取 $c':=c-\frac{\eta L_FC^2}{2}>0$（$\eta$ 充分小）得

$$
\min_{0\le n<N}\|\nabla J_n\|^2\ \le\ \frac{J^*-J_0}{c'\,H_N}.
$$

   **等尺度时该假设自动成立**：$\sigma_q\equiv\sigma$ 时 $F=(1-\frac1G)\nabla J/\sigma$（定理 11.3(i)），$C=(1-\frac1G)/\sigma$。若再有 $\|\nabla J\|^2\ge\mu_0(J^*-J)$ 在轨迹上成立（例如 $\pi_{\min}\ge\varepsilon_0$ 给出 $\mu_0=\varepsilon_0^2$），则 $\min_{n<N}(J^*-J_n)=O(1/(c'\mu_0H_N))$。

   **修正记录**：第一轮在此处写"$\|F_n\|\le1$ $+$ $\eta\le c/(2L_F)$ $\Rightarrow$ $J_{n+1}\ge J_n+\frac{c\eta}{2}\|\nabla J_n\|^2$"，这是**错的**：要把 $-\frac{\eta^2L_F}{2}$ 压到 $\frac{c\eta}{2}\|\nabla J_n\|^2$ 以下需要 $\|\nabla J_n\|^2\ge\frac{\eta L_F}{c}$，配合 $\eta\le c/(2L_F)$ 就是 $\|\nabla J_n\|^2\ge\frac12$——恰在定理关心的区域失效。审稿人此条成立；上式是修正后的正确结论。

**(b) 负性 $\Rightarrow$ 开邻域内反学习。** 若 $Q_{\theta_0}(\mu)<0$，则存在 $\theta_0$ 的开邻域 $U$ 使 $\nabla J(\theta)\cdot F(\theta)<0$ 对一切 $\theta\in U$ 成立；从而只要 $\theta(t)\in U$，$J(\pi(t))$ 严格单调下降。对随机算法，若第 $n$ 步用 $N$ 个独立样本的无偏（或渐近无偏）drift 估计 $\hat F_n$、步长 $\eta$，则

$$
\mathbb E\bigl[J(\theta_{n+1})-J(\theta_n)\mid\theta_n\bigr]=\eta\,Q_{\theta_n}(\mu)+O(\eta^2),
$$

故 $Q_{\theta_n}<0$ 且 $\eta$ 充分小时，期望 $J$ 单步下降。

**(c) 三分律（就符号而言；$Q\equiv0$ 这一支非空）** 对每个 $(\theta,\mu)$ 恰有三种互斥情形：

1. $Q>0$：$J$ 沿流局部严格增；
2. $Q=0$：$\dot J=0$，**停滞**；
3. $Q<0$：$J$ 沿流局部严格减。

**第一轮的"二分完备"漏掉了第 2 支**，而它恰好是 `proof/08` 的主结果（精确零 drift）：由推论 11.7，$\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}$，此时 $Q\equiv0$ 而 $\nabla J$ 可以非零（§11.5 的实例在 $\mu$ 均匀时正是如此，见注 11.3b）。三支都非空：$Q>0$ 由等尺度（注 11.4''）与定理 11.3(iv) 的 $\sum_q\mu_q\sigma_q(\mu_q-\frac1K)>0$ 给出；$Q\equiv0$ 由推论 11.7 + 注 11.3'''（$K\ge|A|$ 时是**开**条件）；$Q<0$ 由定理 11.5 的开集给出。

**证明**：

(a1) $\frac{\mathrm d}{\mathrm dt}J(\pi(t))=\nabla J\cdot\dot\theta=Q_\theta\ge c\|\nabla J\|^2\ge0$，故 $J$ 单调不减；由 $J\le J^*$ 得 $\int_0^\infty\|\nabla J\|^2\mathrm dt\le(J^*-J_0)/c$。

(a2) $\|F\|\le(1-1/G)\sum_q\mu_q\|Dv_q\|\le 1$（因为 $\|Dv_q\|^2=\langle v_q,v_q\rangle_{\pi^2}=m_q\le1$），故 $\|\dot\theta\|\le1$；**但这只给 $\|\theta(t)-\theta(0)\|\le t$，$\theta$ 本身无界**（softmax 的平移方向对应 $\theta\mapsto\theta+c\mathbf1$），不能直接得到 $\theta$ 空间的紧性。改用 $\pi$ 空间：$\dot\pi=\Pi\dot\theta=\Pi F$ 有界，故 $\{\pi(t)\}$ 在单纯形内相对紧，$\omega$-极限集非空紧。$\|\nabla J(\theta(t))\|$ 关于 $t$ 一致 Lipschitz（$\dot\theta$ 有界、$\nabla J$ 在单纯形上 Lipschitz），配合平方可积得 $\|\nabla J(\theta(t))\|\to0$。任一 $\pi^*\in\omega$-极限集满足 $\nabla J(\pi^*)=0$（$\nabla J$ 只依赖 $\pi$）。

(a3) $\nabla J=0$ $\iff$ $\Pi\bar r=0$ $\iff$ $D(\bar r-J\mathbf 1)=0$ $\iff$ $\bar r$ 在 $\operatorname{supp}\pi$ 上为常数。interior 时即 $\bar r$ 常数，此时 $J=\pi^\top\bar r=\bar r(a)=J^*$。梯度支配（欧氏范数）：$\|\nabla J\|^2=\sum_a\pi_a^2(\bar r(a)-J)^2\ge\pi_{\min}^2\max_a(\bar r(a)-J)^2=\pi_{\min}^2(J^*-J)^2$，故 $J^*-J\le\|\nabla J\|/\pi_{\min}$。

(a4) 二阶 Taylor：$J_{n+1}=J_n+\eta\nabla J_n\cdot F_n+\frac{\eta^2}{2}F_n^\top\nabla^2J(\xi)F_n\ge J_n+\eta\,Q_{\theta_n}-\frac{\eta^2L_F}{2}\|F_n\|^2\ge J_n+c\eta\|\nabla J_n\|^2-\frac{\eta^2L_F}{2}\bar B^2$。对 $n<N$ 求和：$J_N-J_0\ge c\eta\sum_{n<N}\|\nabla J_n\|^2-\frac{N\eta^2L_F}{2}\bar B^2$。用 $J_N\le J^*$ 得

$$
\sum_{n<N}\|\nabla J_n\|^2\ \le\ \frac{J^*-J_0}{c\eta}+\frac{N\eta L_F\bar B^2}{2c} \quad\Longrightarrow\quad \min_{n<N}\|\nabla J_n\|^2\ \le\ \frac1N\sum_{n<N}\|\nabla J_n\|^2\ \le\ \frac{J^*-J_0}{cH_N}+\frac{\eta L_F\bar B^2}{2c}.
$$

（第二式用"最小值 $\le$ 平均"。若 $\|F\|\le C\|\nabla J\|$，把 $-\frac{\eta^2L_F}{2}\|F_n\|^2\ge-\frac{\eta^2L_FC^2}{2}\|\nabla J_n\|^2$ 移到左边，$c$ 换成 $c-\frac{\eta L_FC^2}{2}$，地板项消失。）

(b) $Q_\theta$ 对 $\theta$ 连续（$\pi_\theta$、$\sigma_q(\theta)$ 均连续，$\sigma_q>0$），故 $\{\theta:Q_\theta<0\}$ 是包含 $\theta_0$ 的开集。单步期望展开是 $J$ 的二阶 Taylor + $\mathbb E[\hat F_n]=F+o(1)$。

(c) 实数三分律 $Q\in(0,\infty)$、$Q=0$、$Q\in(-\infty,0)$ ✓；三支的非空性见 §11.4(c) 正文。$\square$

**注 11.4'（这条定理"接"了什么、"没接"什么）** (a) 的假设 $\langle\nabla J,F\rangle\ge c\|\nabla J\|^2$ 正是 Bertsekas 的 **gradient-related** 条件，也是 tabular softmax PG 全局收敛分析里唯一用到的几何条件（Mei–Xiao–Szepesvári 2020；Agarwal–Kakade–Lee–Mahajan 2021 第 5 章）。本定理的贡献**不是**新的收敛定理，而是：(i) 指出该条件的常数 $c$ 恰好就是符号律的二次型下界，(ii) 指出 bandit 情形下 interior 无伪稳定点，故"gradient-related + 单调"在 interior 直接给出全局最优（无需 PL 条件），(iii) 给出**两项**的离散界（第一项 $O(1/(cH_N))$、第二项 $O(\eta L_F\bar B^2/c)$ 的噪声地板；注意这是**平均平方梯度**速率，不是 suboptimality 速率；后者需要 $\pi_{\min}$ 下界，见 (a3)(a4)）。**"全局收敛"这个词在本文一律指"单调 $+$ $\|\nabla J\|\to0$ $+$ $\omega$-极限驻定"，不指 $J\to J^*$**；后者在第二轮由 `proof/13` 定理 13.6 部分补上（正支下不收敛到严格次优**顶点**），完整形式仍未证。

**注 11.4''（(a) 何时成立：等尺度是充分条件）** 由定理 11.3(i)，等尺度时 $Q_\theta=\sigma\|\mathbb E[g]\|^2/(1-1/G)=\frac{1-1/G}{\sigma}\|\nabla J\|^2$，故 (a) 以 $c=(1-1/G)/\sigma$ 成立——这正是 global-std 的情形（`report.md` 定理 4.1，旧编号 5.1）。尺度异质时 (a) 可能失效：§11.5 的实例在 $\theta=0$ 处 $Q<0$。因此 (a)(b) 两支都非空，(iv) 不是空洞的二分。

**注 11.4'''（边界情形：第二轮进展与剩余缺口）** (a3) 需要 $\pi_{\min}$ 有正下界，这在非退化 pool 上必然失效（interior 临界点只有退化 pool）。第二轮把缺口分成两块处理（`proof/13`）：

1. **正支**：若 $Q\ge c\|\nabla J\|^2$，则轨迹**不可能**收敛到严格次优顶点（定理 13.6；证明用 $\|\nabla J\|\ge\mathrm{gap}\cdot\varepsilon$ 与 $\|F\|=O(\sqrt\varepsilon)$ 对比 $\dot J$ 的两侧界）。这覆盖了原缺口的主要情形。
2. **负支**：$|A|=2$ 有完整定理（定理 13.5：符号直接决定极限是最优还是最差顶点）；$|A|=3$ 有吹起约化（命题 13.2）与显式实例的证明（命题 13.9：§11.5 的实例确实收敛到**最差**顶点 $e_0$，$1-\pi_0(t)\sim139.4/t^2$）。

**仍未证**：(i) 负支下从任意内点到最差顶点的全局收敛；(ii) 正支下 $\omega$-极限落在 $|{\rm supp}|\ge2$ 的非顶点边界点（那里需要 $F(\pi^*)=0$ 且 $\nabla J(\pi^*)=0$，见 `proof/13` 注 13.6'）；(iii) $|A|\ge4$ 的横截流全局收敛。

---

## 11.5 定理 11.5（显式证书：$|A|=3$、$K=3$ 的负 progress 开集）

**定理 11.5** 存在 $|A|=3$、$K=3$、$\pi=(\frac13,\frac13,\frac13)$、$\mu=(\frac12,\frac3{10},\frac15)$ 与奖励 $r_q$，使 population per-prompt std 的 drift 满足

$$
\frac{\mathrm dJ}{\mathrm dH}=-\frac{29}{100}\Bigl(1-\frac1G\Bigr)<0,\qquad \nabla J\ne0,
$$

并且 $\{(\mu,\{r_q\}):\mathrm dJ/\mathrm dH<0\}$ 含该点的一个开邻域；有限 $G$ 与 $\delta>0$ 平滑下符号不变（数值，§11.5.3）。

### 11.5.1 数据

取 $|A|=3$、$\pi=(\frac13,\frac13,\frac13)$（即 $\theta=0$）、$K=3$、$\mu=(\frac12,\frac3{10},\frac15)$。取三个 $\pi$-单位方向

$$
v_1=\sqrt{\tfrac32}\,(1,-1,0),\qquad v_2=\sqrt{\tfrac32}\,(0,1,-1),\qquad v_3=\sqrt{\tfrac32}\,(-1,0,1),
$$

则 $\|v_q\|_\pi=1$ 且 $\langle v_q,v_r\rangle_\pi=-\frac12$（$q\ne r$）——三者两两夹角 $120^\circ$，**离对径很远**。奖励取

$$
r_1=\tfrac32\sqrt6\,(1,-1,0)=3v_1,\qquad r_2=\tfrac32\sqrt6\,(0,1,-1)=3v_2,\qquad r_3=15\sqrt6\,(-1,0,1)=30\,v_3,
$$

即 $r_1=(3.674\ldots,-3.674\ldots,0)$、$r_2=(0,3.674\ldots,-3.674\ldots)$、$r_3=(-36.74\ldots,0,36.74\ldots)$。于是

$$
\sigma(r_1)=\sigma(r_2)=3,\qquad \sigma(r_3)=30,\qquad \sigma'=(\|\nabla J_q\|_\pi)=(1,1,10)=\sigma/3 .
$$

（$\pi$ 均匀时 $\sigma'=\sigma/|A|$，见注 11.2'。）

### 11.5.2 精确计算

$\langle v_q,v_r\rangle_{\pi^2}=\frac13\langle v_q,v_r\rangle_\pi$，故 $m_q=\frac13$、$M_{qr}=-\frac16$（$q\ne r$）。由引理 11.2（写法 2，$\sigma'$ 与 $\langle\cdot,\cdot\rangle_\pi$）：

$$
\frac{\mathrm dJ}{\mathrm dH} =\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\sigma'_q\langle v_q,v_r\rangle_\pi =\Bigl(1-\frac1G\Bigr)\Bigl[\underbrace{\textstyle\sum_q\mu_q^2\sigma'_q}_{0.25+0.09+0.4=0.74}-\underbrace{\textstyle\frac12\sum_{q\ne r}\mu_q\mu_r\sigma'_q}_{1.03}\Bigr] =-\frac{29}{100}\Bigl(1-\frac1G\Bigr).
$$

数值（population，$1-1/G=1$；`experiments/sign_law_check.py`）：

$$
\nabla J=(-1.8371,-0.2449,2.0821),\qquad \mathbb E[g]=(0.1225,-0.0816,-0.0408),\qquad \|\nabla J\|_\pi=1.6093,\ \|\mathbb E[g]\|_\pi=0.0882,
$$

$$
\frac{\mathrm dJ}{\mathrm dH}=\nabla J\cdot\mathbb E[g]=-0.29,\qquad \langle\nabla J,\mathbb E[g]\rangle_\pi=-\frac{29}{300},\qquad \cos_\pi=-0.6811,\qquad \angle=132.93^\circ,
$$

与 review-r1 §7 的 $-0.29$、$\cos=-0.68$、$133^\circ$ 一致（差异见 §11.5.4）。$J^*=\max_a\bar r(a)=6.2462$、$J_{\min}=-5.5114$，且 $\arg\min_a\bar r(a)=0$。

**开性**：$Q$ 是 $(\mu,v,\sigma)$ 的多项式函数，$Q=-\frac{29}{100}(1-1/G)<0$，故存在开邻域。数值上 $|\delta\mu|_\infty\le\frac1{20}$ 内 $Q\in[-0.3125,-0.1025]$ 全部为负（`sign_law_check.out` §F）。

### 11.5.3 有限 $G$ 与平滑：符号稳健（数值，不是定理）

**样本 std（$\delta=0$）的精确枚举**（按计数向量精确求和，非 Monte Carlo；退化群组 advantage 取 $0$）。**第二轮改用精确有理算术重算**（奖励取与 §11.5.1 成正比的有理向量 $r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=10(-1,0,1)$，其 $\sigma=\sqrt{2/3}\cdot(1,1,10)$；估计量对每个 prompt 的尺度不变，故 $g_q$ 与 §11.5.1 的 $\sigma=(3,3,30)$ 完全相同，只需把 $Q$ 乘 $3/\sqrt{2/3}=3.6742$ 换算）：

| $G$ | 2 | 3 | 4 | 6 | 8 | 10 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| $\mathrm dJ/\mathrm dH$（$\sigma=(3,3,30)$ 尺度） | $-0.157856$ | $-0.213273$ | $-0.237843$ | $-0.258560$ | $-0.267423$ | $-0.272354$ | $-0.279318$ | $-0.284787$ |
| $\langle\nabla J,\mathbb E[g]\rangle_\pi$（除以 $|A|=3$） | $-0.052619$ | $-0.071091$ | $-0.079281$ | $-0.086187$ | $-0.089141$ | $-0.090785$ | $-0.093106$ | $-0.094929$ |
| $\cos_\pi$ | $-0.6810815$ | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |

**这张表的数字由 `experiments/r3_checks.py` §C 的 stdout 直接生成（有理数区间算术，宽度 $<10^{-40}$），不是手抄。** 区间端点（本文尺度）为

$$
\begin{aligned} G=2&:\ [-0.042962962963,\ -0.042962962963], &G=3&:\ [-0.0580454261175,\ -0.0580454261175],\\ G=4&:\ [-0.0647325786309,\ -0.0647325786309], &G=6&:\ [-0.0703712344306,\ -0.0703712344306],\\ G=8&:\ [-0.072783318388,\ -0.072783318388], &G=10&:\ [-0.0741253720823,\ -0.0741253720823]. \end{aligned}
$$

（每个区间在展示的位数上退化为一点，因为 $1/\sqrt{m_2}$ 的展开宽度是 $10^{-40}$ 而 $Q$ 的量级是 $10^{-1}$。）另有一个**独立实现**：对 $G\le6$ 直接枚举 $3^G$ 个有序元组做浮点求和，给出同一组数（§C 末）。

符号全程为负；$\delta=10^{-2}$ 与 $10^{-3}$ 的加法/二次平滑下仍为负（`experiments/r2_checks.py` §D）。**$\cos_\pi$ 与 $G$ 无关是定理而非数值**：由 `proof/15` 定理 15.5，这些奖励在 $\pi$ 均匀下满足"置换 $\times$ 缩放"结构，故 $\mathbb E[g_q]=\kappa_Gv_q$（$\kappa_G>0$），于是 $\mathbb E[g]\parallel\sum_q\mu_qv_q$ 且 $\nabla J$ 与 $G$ 无关，$\cos_\pi$ 恒定。

**修正记录（第三轮；这是一次可复现性事故，必须写明）** 第二轮此表的三处（`report.md` §1.4、本文件 §11.5.3、`proof/15` §15.5'）写的是

$$
-0.157856,\ -0.213263,\ -0.237845,\ -0.258546,\ -0.267423,\ -0.272360,
$$

其中 $G=3,4,6,10$ **与项目自带脚本 `experiments/r2_checks.py` 的输出以及精确枚举都不符**（差 $10^{-5}$ 量级）；第二轮还写了"与 `review-r2.md` 的 $G=2,4,6,10$ 逐位一致"，这句是**假的**（$4,6,10$ 都不一致，而 `review-r2.md` 给的数反而是对的）。原因不是算法而是**手抄**：脚本从此没有参与排版。**第三轮的规矩**：所有表格数字必须由脚本 stdout 直接生成并粘贴，脚本要能从零复跑（`experiments/r3_checks.py` 只用 `fractions` 与 `math.isqrt`，无外部依赖）。第一轮那个 $G=6=-0.258628$ 的 bug（`abs(m2)==0` 的浮点判据失效，导致一个 $|A|^{-G}$ 原子被错误计入）已由精确算术彻底消除。

**population ODE 数值（第三轮重跑 $	heta$-流）**：从 $\theta=0$（$\pi$ 均匀）出发，$t=100.437$ 时 $\pi=(0.992514385,0.004612066,0.002873549)$、$J=-1.48480896$；$t=10^6$ 时 $1-\pi_0=1.3567\times10^{-10}$ 对 $139.40/t^2=1.3905\times10^{-10}$（比值 $0.9757\to1$），即 $\pi\to e_0$ 而 $e_0$ 是**最差**动作（`experiments/r3_checks.py` §H4）。**但「$J$ 单调下降」不能作为一般陈述**：$Q$ 在 $\{1,2\}$ 边附近的带内为正（population 值 $\max Q=+0.0806$，§H3），所以单调性只是这条具体轨迹的性质，不是结构的性质。

### 11.5.4 与 review-r1 §7 的差异（必须写明）

1. **§7 打印的坐标不自洽。** §7 取 $b_1=(1,-1,0)/\sqrt{2/3}$、$b_2=(1,1,-2)/\sqrt2$ 并声称"两两夹角 $120^\circ$"。实测 $\|b_1\|_\pi=\|b_2\|_\pi=1$，但 $\langle b_1,b_2\rangle_\pi=0$（不是 $-\frac12$）。这三个数不是 $120^\circ$ 三元组。§7 的**数值结论仍然正确**：它们对应抽象 Gram $M_{qr}=-\frac12$ 的实例（本文件 §11.5.1 的 $v_q$），我独立复算得到同一组数（$-0.29$、$-0.681$、$132.93^\circ$）。
2. **"population $-0.29$ vs $G=10$ 的 $-0.091$，差 3 倍且收敛极慢"是口径混用。** $-0.29$ 是 $\mathrm dJ/\mathrm dH$（欧氏配对），$-0.0908$ 是 $\langle\nabla J,\mathbb E[g]\rangle_\pi$；$\pi$ 均匀时二者相差因子 $|A|=3$（注 11.2'）。**同一口径下**两者只差 $6\%$：$\mathrm dJ/\mathrm dH$ 在 $G=10$ 为 $-0.2724$ vs population $-0.29$；$\pi$-内积在 $G=10$ 为 $-0.0908$ vs population $-0.0967$。并且收敛是 $O(1/G)$（差分 $0.044,0.017,0.010,0.0075,0.0059$，随 $G$ 大致按 $1/G$ 缩小），不是"极慢"。因此 review-r1 §2.3 关于"population 常数不能迁移"的批评在**量级**上过强；真正的缺口只是常数级的 $O(1/G)$ 偏差（§11.7）。
3. **review §7 的结论（开集反学习、$K\ge3$ 需要尺度异质、不依赖镜像/平滑/$K=|A|$）全部成立**，且被定理 11.3(iii) 与定理 11.4(b) 吸收。

---

## 11.6 推论

**推论 11.6**（$|A|=2$：缺陷律是符号律的退化特例） 设 $|A|=2$，则 $v_q\in\{\pm e\}$，故 $M_{12}=\varepsilon m$（$\varepsilon=\pm1$，$m=m_1=m_2$），定理 11.3(ii) 的等号成立，且

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)m\,\bigl(\mu_1\sigma_1+\varepsilon\mu_2\sigma_2\bigr)\bigl(\mu_1+\varepsilon\mu_2\bigr).
$$

- **镜像/反序（$\varepsilon=-1$）**：$\dfrac{\mathrm dJ}{\mathrm dH}=(1-\frac1G)m(\mu_1\sigma_1-\mu_2\sigma_2)(\mu_1-\mu_2)$，故负性 $\iff(\mu_1-\mu_2)(\mu_1\sigma_1-\mu_2\sigma_2)<0$。配一般权重 $w_q$ 时 $\mathbb E[g]=(1-1/G)\sum_q\mu_qw_q\Pi r_q=(1-1/G)(\mu_1w_1\sigma_1-\mu_2w_2\sigma_2)v$（$\Pi r_q=\pm\sigma_qv$），$\nabla J=(\mu_1\sigma_1-\mu_2\sigma_2)v$，直接相除即得 `proof/08` 定理 8.3 的

$$
\mathbb E[g]=\Bigl(1-\frac1G\Bigr)\frac{D}{B}\nabla J,\qquad D=\mu_1w_1\sigma_1-\mu_2w_2\sigma_2,\ B=\mu_1\sigma_1-\mu_2\sigma_2,
$$

  以及 8.3(7)：$w_q=1/\sigma_q$ 时 $\kappa>0\iff(\mu_1-\mu_2)(\mu_1-\mu_2c)>0$（$c=\sigma_2/\sigma_1>1$），即 $1<\mu_1/\mu_2<c$ 时 $\kappa<0$、$J$ 下降。
- **同序（$\varepsilon=+1$）**：$\mathrm dJ/\mathrm dH=(1-\frac1G)m(\mu_1\sigma_1+\mu_2\sigma_2)(\mu_1+\mu_2)>0$ 恒成立。

故"$K=2$ 无条件正向"**只在**"两 prompt 方向相同"或"平衡镜像 + 平滑"这类额外结构下成立；一般 $|A|=2$ 池的符号就是上面的乘积。这是旧稿 §11 与 8.5f' 的表述错误（review-r1 §6 第 1 条），本推论是修正后的正确陈述。

**推论 11.7**（零 drift 的几何：方向平衡） population per-prompt std 下

$$
\mathbb E[g]=\Bigl(1-\frac1G\Bigr)D\sum_q\mu_qv_q ,
$$

故 $\mathbb E[g]=0\iff\sum_q\mu_qv_q=0\iff0\in\operatorname{conv}\{v_q\}$（取 $\mu$ 为该凸组合的系数）。这是**任意** $K,|A|$ 的精确判据；它与符号律的关系是：$\mathbb E[g]=0\Rightarrow\mathrm dJ/\mathrm dH=0$，但反向不成立（$\bar v\ne0$ 时 $\langle\bar v,\bar v\rangle_{\pi^2}>0$ 而 $\langle\bar r,\bar v\rangle_{\pi^2}$ 可为零）。`proof/08` 的 8.5z 是它在 "one-hot 二值族、$K=|A|$" 上的实现，8.5u 是 $|A|=2$ 的实现；**两者都不需要 $K=|A|$ 才能陈述零 drift 判据本身**，8.5z 的 $K=|A|$ 只是构造实例所需（见 §11.7 的 scope 修正）。

**推论 11.8**（等尺度 $\iff$ per-prompt $\equiv$ global） 由定理 11.3(i)，$\sigma_q\equiv\sigma$ 时 per-prompt std 的 drift 是 global std（$s_{\rm glob}=\sigma$）的 drift 的常数倍，二者轨迹完全相同。因此**病态的必要条件是尺度异质**：$\sigma_q$ 不全相等。这把"per-prompt 归一化为何危险"归结为一个可检验的池性质，而不是一个无法预判的构造巧合。

**推论 11.9**（与平滑阶数律的接口） `proof/08` 定理 8.5y 的阶数律给出镜像族上 $\|\mathbb E[g]\|_\pi=\Theta(\delta^p)$；本文件的符号律给出**符号**（$\operatorname{sgn}(\varphi^{(p)}(0))$ 与二次型符号的乘积）。两者正交：阶数律说"多快"，符号律说"朝哪"。旧稿只写了前者，故只能得到"慢"而得不到"倒退"。

---

## 11.7 本文件**不**声称的内容（诚实边界）

1. **样本 std 不满足本文件定理的权重条件**，但第二轮已给出迁移结果（见 `proof/15-sample-bias.md`）：(a) 逐路径恒等式 $\langle g_q,\Pi r_q\rangle=\frac{w_q}{G}[\cdots]$，$\pi$ 均匀时 $=w_qs_q^2/|A|\ge0$，**非均匀 $\pi$ 时可以为负**（反例 $-\frac{597}{722}$）；(b) 在"置换 $\times$ 缩放"结构下 $\mathbb E[g_q]=\kappa_Gv_q$、$\kappa_G>0$，故符号对**所有** $G$ 成立（定理 15.5，把本文件 §11.5.3 的数值升级为定理）；(c) 一般情形下 $\mathbb E[g_q]=\frac{\Pi r_q}{\sigma_q}-\frac{\Pi(x_q^3)}{2G\sigma_q^3}+\frac{3\Pi r_q\operatorname{Var}_\pi(x_q^2)}{8G\sigma_q^5}+O(G^{-2})$（定理 15.6），**存在** $G=3$ 的显式有理反例使 $\operatorname{sgn}Q_{\rm samp}\ne\operatorname{sgn}Q_{\rm pop}$（定理 15.8）。所以"符号律可无损迁移到样本 std"**是错的**，正确的是"在对称结构下可迁移，一般情形有 $O(1/G)$ 偏置、小 $G$ 可反号"。
2. **无 minimax / 下界主张。** 定理 11.3 是逐点代数判据；(iii) 的"开集"是关于 $(\mu,v,\sigma)$ 的开集，不是关于算法类的下界。$Q\equiv0$ 支的非空性与开性见注 11.3'''，它**不是**薄集。
3. **$|A|\ge4$、非均匀 $\pi$ 的实例未给。** §11.5 用 $|A|=3$、$\pi$ 均匀（这两个限制在定理 11.3(iv) 与 `proof/14` 的判据里被部分解除：等角判据对任意 $K\le|A|$ 成立，安全锥判据对任意 $K$ 成立）。$|A|$ 更大的实例可由"嵌入 + 补零梯度 prompt"得到，本文未逐条写出。
4. **$\omega$-极限集的边界分析**：第二轮已做一部分（`proof/13`）：$|A|=2$ 有**完整**定理（符号直接决定极限是最优还是最差顶点，定理 13.5）；正支下"不收敛到严格次优顶点"已证（定理 13.6）；$|A|=3$ 的吹起约化与显式实例已给（命题 13.2、13.9）。**仍未证**：从任意内点到最差顶点的全局收敛、正支下非顶点边界极限的排除。
5. **population 与样本 std 的方向一致性不是一般事实**（见第 1 条与 `proof/15` 定理 15.8）。
6. **本文件的"三分"中，$Q\equiv0$ 的动力学是"停滞"而不是"收敛到 $J^*$"**：$\mathbb E[g]=0$ 时轨迹不动（population ODE 的精确平衡点），$J$ 停在 $J_0<J^*$。这正是旧主结果的危险性所在。
7. **$|A|=3$ 时一阶有限 $G$ 偏置是各向同性缩放**（`proof/15` 推论 15.7），故 $|A|=3$、$\pi$ 均匀下的 $G=3$ 反号只能来自 $O(G^{-2})$ 项；不要把它误读为"一阶偏置会转动"。
