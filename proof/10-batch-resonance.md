# 10. 批量共振：原命题的否证与冲突平衡池上的修正定理

本文回应审稿意见指出的关键缺口：“把单对 prompt 的 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 推广为 batch/多 prompt 定理”。为免混淆：**核阶记作 $q$**（$\varphi_q(x)=1/(1+x^q)$），**prompt 下标记作 $i,j$**。结论：

1. **字面版在一般池上为假**（定理 10.1、10.2，严格解析反例）：最优 $\delta$ 未必落在 $[\sigma_{\min},\sigma_{\max}]$，且不存在与池无关的 $\gamma>0$。
2. **在冲突平衡池（零 drift 且方向两两冲突）上**：**位置定理为真**（定理 10.5，任意 $K$、任意权重、任意 $\sigma_i$）；**两尺度时 $\gamma=1/2$ 且 sharp**（定理 10.6）；但**多尺度时 $\gamma$ 保证仍失败**（定理 10.2 的反例本身就在该池类内，且权重均匀）。
3. 因此“几何平均规则”是**两尺度现象**；batch 算法的正确用法是：由位置定理把搜索限制在 $[\sigma_{\min},\sigma_{\max}]$ 内，几何平均可作为两尺度池的初始化（保证 $1/2$），不能作为任意池的通用保证。

全部为解析推导，无数值实验。

## 10.1 设定与原命题

取

$$
\varphi_q(x)=\frac{1}{1+x^q}\qquad(q>0),
$$

（$q=1$ 加法平滑；$q=2$ 对应 $w=\sigma/(\sigma^2+\delta^2)$）。池为 $\{(\mu_i,\sigma_i,v_i)\}_{i=1}^K$，$\mu_i>0$、$\sum_i\mu_i=1$、$\sigma_i>0$、$\|v_i\|_\pi=1$。定义

$$
D(\delta):=\Bigl\|\sum_{i=1}^K\mu_i\,\varphi_q\!\left(\frac{\delta}{\sigma_i}\right)v_i\Bigr\|_\pi,
\qquad
D^\star:=\sup_{\delta>0}D(\delta),
\qquad
\delta_{\rm geo}:=\prod_{i=1}^K\sigma_i^{\mu_i}.
$$

（$\delta_{\rm geo}$ 是加权几何平均：$\log\delta_{\rm geo}=\sum_i\mu_i\log\sigma_i$。）原命题的两条断言：

- **(L)** 最优 $\delta$（全局最大化点或上确界的极限点）落在 $[\sigma_{\min},\sigma_{\max}]$；
- **(G)** 存在与池无关的 $\gamma>0$，使 $D(\delta_{\rm geo})\ge\gamma D^\star$ 对任意池成立。

## 10.2 否证：一般池上 (L)、(G) 均为假

**定理 10.1**（(L) 为假） 取 $K=2$、$v_1=e$、$v_2=-e$、$\mu_1=1-\varepsilon$、$\mu_2=\varepsilon$、$\sigma_1=1$、$\sigma_2=c>1$、核阶 $q=1$，其中 $0<\varepsilon<\min\{1/2,\,1/(1+c)\}$。则

$$
D(\delta)=\frac{1-\varepsilon}{1+\delta}-\frac{\varepsilon}{1+\delta/c}>0,
\qquad
D'(\delta)<0\quad(\forall\delta>0),
$$

故 $\sup_{\delta>0}D=D(0^+)=1-2\varepsilon$，在 $(0,\infty)$ 内不取到，且上确界位于 $\delta=0\notin[1,c]$。所以 (L) 为假。

**证明** $D(0^+)=1-2\varepsilon>0$。记

$$
D'(\delta)=\frac{N(\delta)}{(1+\delta)^2\left(1+\delta/c\right)^2},
\quad
N(\delta)=\delta^2\frac{\varepsilon c-(1-\varepsilon)}{c^2}
+2\delta\frac{2\varepsilon-1}{c}
+\left(\frac{\varepsilon}{c}-(1-\varepsilon)\right).
$$

由 $\varepsilon<1/(1+c)$ 得 $\delta^2$ 系数 $<0$；由 $\varepsilon<1/2$ 得 $\delta$ 系数 $<0$；常数项 $<0$ 由 $\varepsilon/c<1-\varepsilon$ 得（弱于前一条件）。故 $N<0$、$D'<0$。于是 $D$ 严格递减且 $D(\infty)=0$；若 $D$ 某处变负，则此后严格递减不可能再趋于 $0$，故 $D>0$ 恒成立。$\square$

**定理 10.2**（(G) 为假；反例即使在冲突平衡池 $\mathcal C$ 内、权重均匀时也成立） 取 $K=4$、$q=1$、方向为正方形四顶点

$$
v_1=(1,0),\quad v_2=(-1,0),\quad v_3=(0,1),\quad v_4=(0,-1),
$$

$\mu_i=1/4$，$\sigma_1=1$、$\sigma_2=1+\eta$、$\sigma_3=M$、$\sigma_4=M(1+\eta)$，其中 $0<\eta<1$、$M>1$。则该池满足 $\sum_i\mu_iv_i=0$ 且 $\langle v_i,v_j\rangle_\pi\in\{0,-1\}\le0$，即属于 $\mathcal C$。令

$$
\Delta_1(\delta)=\varphi_1(\delta)-\varphi_1\!\left(\frac{\delta}{1+\eta}\right),
\qquad
\Delta_2(\delta)=\varphi_1\!\left(\frac{\delta}{M}\right)-\varphi_1\!\left(\frac{\delta}{M(1+\eta)}\right),
$$

则

$$
D(\delta)=\frac14\sqrt{\Delta_1(\delta)^2+\Delta_2(\delta)^2},
\qquad
\delta_{\rm geo}=\sqrt M\,(1+\eta)^{1/2}.
$$

并且

$$
D(1)\ge\frac{\eta}{24},
\qquad
D(\delta_{\rm geo})\le\frac{\sqrt2}{4}\cdot\frac{\eta}{\sqrt M\sqrt{1+\eta}},
$$

故

$$
\frac{D(\delta_{\rm geo})}{D^\star}\le\frac{D(\delta_{\rm geo})}{D(1)}
\le\frac{6\sqrt2}{\sqrt M\sqrt{1+\eta}}\ \longrightarrow\ 0\qquad(M\to\infty).
$$

因此对任意 $\gamma>0$，取 $M$ 充分大即得 $D(\delta_{\rm geo})<\gamma D^\star$：不存在与池无关的 $\gamma>0$。

**证明** 先算基本差分。对 $0<a<b$，

$$
\varphi_1(x)-\varphi_1\!\left(\frac{x}{1+\eta}\right)
=\frac{x\eta}{(1+\eta)(1+x)\left(1+x/(1+\eta)\right)} .
$$

于是

$$
\Delta_1(\delta)=\frac{\delta\eta}{(1+\eta)(1+\delta)\left(1+\delta/(1+\eta)\right)},
$$

$$
\Delta_2(\delta)=\frac{(\delta/M)\eta}{(1+\eta)\left(1+\delta/M\right)\left(1+\delta/(M(1+\eta))\right)} .
$$

在 $\delta=1$：$\Delta_1(1)=\dfrac{\eta}{(1+\eta)\cdot2\cdot(1+1/(1+\eta))}=\dfrac{\eta}{4+2\eta}\ge\dfrac{\eta}{6}$（$\eta\le1$），故 $D(1)\ge\frac14\Delta_1(1)\ge\frac{\eta}{24}$。

在 $\delta=\delta_{\rm geo}=\sqrt M\sqrt{1+\eta}$：由 $1+\delta\ge\delta$、$1+\delta/(1+\eta)\ge\delta/(1+\eta)$，

$$
\Delta_1(\delta_{\rm geo})\le\frac{\delta\eta}{(1+\eta)\cdot\delta\cdot\delta/(1+\eta)}=\frac{\eta}{\delta}=\frac{\eta}{\sqrt M\sqrt{1+\eta}};
$$

由 $1+\delta/M\ge1$、$1+\delta/(M(1+\eta))\ge1$，

$$
\Delta_2(\delta_{\rm geo})\le\frac{(\delta/M)\eta}{1+\eta}
=\frac{\eta\sqrt M\sqrt{1+\eta}}{M(1+\eta)}=\frac{\eta}{\sqrt M\sqrt{1+\eta}} .
$$

故 $D(\delta_{\rm geo})\le\frac14\sqrt2\cdot\frac{\eta}{\sqrt M\sqrt{1+\eta}}$，比值上界为 $\frac{6\sqrt2}{\sqrt M\sqrt{1+\eta}}\to0$。$\square$

**注 10.2'（失效机制；与定理 10.1 的分工）** 定理 10.1 的池不平衡（$\sum_i\mu_iv_i\ne0$），失败机制是“$\delta\to0$ 本身是竞争者”。定理 10.2 的池**在 $\mathcal C$ 内且权重均匀**，失败机制是**多尺度**：低尺度对（$1$ 与 $1+\eta$）与高尺度对（$M$ 与 $M(1+\eta)$）在 $\delta_{\rm geo}$ 处的差分都只有 $O(\eta/\sqrt M)$，而 $\delta=1$ 处的低尺度差分是 $\Theta(\eta)$。这说明几何平均的常数保证**不可能**覆盖多尺度池，即使它满足零 drift 与两两冲突。

## 10.3 修正定义域：冲突平衡池

**定义 10.3（冲突平衡池，class $\mathcal C$）** 池满足

$$
\text{(i) }\sum_i\mu_iv_i=0,
\qquad
\text{(ii) }\langle v_i,v_j\rangle_\pi\le0\quad(\forall i\ne j).
$$

称 (i) 为**方向平衡**（零 drift 条件），(ii) 为**两两冲突**（无正相关方向）。

**引理 10.4**（Laplacian 分解；任意权重） 若池属于 $\mathcal C$，则对任意系数 $z_i$，

$$
\Bigl\|\sum_i\mu_iz_iv_i\Bigr\|_\pi^2
=\sum_{i<j}w_{ij}\,(z_i-z_j)^2,
\qquad
w_{ij}:=-\mu_i\mu_j\langle v_i,v_j\rangle_\pi\ge0 .
$$

特别地

$$
D(\delta)=\Bigl(\sum_{i<j}w_{ij}\bigl(z_i(\delta)-z_j(\delta)\bigr)^2\Bigr)^{1/2},
\qquad
z_i(\delta)=\varphi_q\!\left(\frac{\delta}{\sigma_i}\right).
$$

**证明** 令 $c_{ij}:=\mu_i\mu_j\langle v_i,v_j\rangle$。由 (i)，对任意 $i$，$\sum_j c_{ij}=\mu_i\langle v_i,\sum_j\mu_jv_j\rangle=0$。于是

$$
\sum_{i,j}c_{ij}(z_i-z_j)^2
=2\sum_{i,j}c_{ij}z_i^2-2\sum_{i,j}c_{ij}z_iz_j
=-2\Bigl\|\sum_i\mu_iz_iv_i\Bigr\|^2,
$$

第一个等号用 $(z_i-z_j)^2=z_i^2+z_j^2-2z_iz_j$，第二个等号用 $\sum_j c_{ij}=0$ 消去 $z_i^2$ 项。移项并用 $w_{ij}=-c_{ij}\ge0$（由 (ii)）即得。$\square$

**注 10.4'（class 的覆盖；反例的位置）** 正则单纯形 + 均匀权重是 $\mathcal C$ 的特例（$\langle v_i,v_j\rangle=-1/(K-1)<0$，$\sum_iv_i=0$，需 $K\le d+1$）；定理 10.2 的正方形池也是 $\mathcal C$ 的特例（内积为 $0$ 或 $-1$）。定理 10.1 的池违反 (i)，故不在 $\mathcal C$ 内。(ii) 对 LLM prompt 梯度是自然的：互相冲突的 prompt 梯度内积为负；若某些内积为正，可先正交化/分组，不在本文 scope。

## 10.4 修正定理一：最优 $\delta$ 落在 $[\sigma_{\min},\sigma_{\max}]$

**定理 10.5**（$\mathcal C$ 上的位置定理） 设池 $\in\mathcal C$，$K\ge2$、$\mu_i>0$、$\sigma_i>0$ 任意，核阶 $q>0$。则 $D$ 的最大值在 $[\sigma_{\min},\sigma_{\max}]$ 内取得；若 $D$ 不恒为零，则**每个**全局最大化点 $\delta^\star$ 满足

$$
\sigma_{\min}\le\delta^\star\le\sigma_{\max}.
$$

**证明** 由引理 10.4，$D(\delta)^2=\sum_{i<j}w_{ij}\Delta_{ij}(\delta)^2$，其中

$$
\Delta_{ij}(\delta):=\left|\varphi_q\!\left(\frac{\delta}{\sigma_i}\right)-\varphi_q\!\left(\frac{\delta}{\sigma_j}\right)\right|.
$$

不妨 $\sigma_i<\sigma_j$。令 $x=\delta/\sigma_i$、$c=\sigma_j/\sigma_i>1$，则 $\Delta=\varphi_q(x/c)-\varphi_q(x)>0$，且（10.5 节第一步的计算）

$$
\Delta(x)=\frac{x^q(1-c^{-q})}{(1+x^q)(1+x^q/c^q)},
$$

其对 $x$ 的极值条件为 $1-(x^q)^2/c^q=0$，即 $x=\sqrt c$，故 $\Delta$ 在 $(0,\sqrt{\sigma_i\sigma_j})$ 上严格增、在 $(\sqrt{\sigma_i\sigma_j},\infty)$ 上严格减。由于

$$
\sigma_{\min}\le\sqrt{\sigma_i\sigma_j}\le\sigma_{\max},
$$

每个 $\Delta_{ij}^2$ 都在 $(0,\sigma_{\min}]$ 上不减、在 $[\sigma_{\max},\infty)$ 上不增。非负权重求和保持单调性，故 $D^2$ 在 $(0,\sigma_{\min}]$ 不减、在 $[\sigma_{\max},\infty)$ 不增。于是最大值必在 $[\sigma_{\min},\sigma_{\max}]$ 内取得。若 $D$ 不恒为零，则至少有一个 $\sigma_i\ne\sigma_j$ 的对满足 $w_{ij}\Delta_{ij}\not\equiv0$（否则所有项为零，$D\equiv0$），该对在两个外区间上严格单调，故 $D^2$ 在外区间严格单调；于是任何全局最大化点都不能在外区间取到，必在 $[\sigma_{\min},\sigma_{\max}]$ 内。$D\to0$（$\delta\to0$ 由平衡 (i)；$\delta\to\infty$ 由 $\varphi_q\to0$），最大值存在。$\square$

**注 10.5'（与 8.5aq 的一致性）** $K=2$、$\mu_1=\mu_2=1/2$、$v_2=-v_1$ 时 $\mathcal C$ 的条件成立，定理 10.5 给出 $\sqrt{\sigma_1\sigma_2}\in[\sigma_{\min},\sigma_{\max}]$，与 8.5aq 的精确解一致。

## 10.5 修正定理二：两尺度时 $\gamma=1/2$（sharp）

**定理 10.6**（两尺度 $\mathcal C$ 的几何平均保证） 设池 $\in\mathcal C$，且 $\sigma_i$ 只取两个值 $\sigma_a<\sigma_b$，$c=\sigma_b/\sigma_a>1$，大尺度组的总权重 $p:=\sum_{i:\sigma_i=\sigma_b}\mu_i\in(0,1)$。则

$$
D(\delta_{\rm geo})\ge\frac12\,D^\star,
$$

且常数 $1/2$ 不可改进（$p\to0$、$c\to\infty$ 时比值 $\to1/2$）。

**证明** 由引理 10.4，只有跨组对贡献：$z_i$ 在组内相同，故

$$
D(\delta)=\Bigl(\sum_{\text{cross}}w_{ij}\Bigr)^{1/2}\left|\varphi_q\!\left(\frac{\delta}{\sigma_a}\right)-\varphi_q\!\left(\frac{\delta}{\sigma_b}\right)\right|
=:C\,\Delta(\delta),\qquad C=\Bigl(\sum_{\text{cross}}w_{ij}\Bigr)^{1/2}\ge0 .
$$

若 $C=0$（所有跨组权重为零），则 $D\equiv0$、$D^\star=0$，不等式 $0\ge0$ 平凡成立；以下设 $C>0$。

**第一步：$\Delta$ 的最大值。** 令 $x=\delta/\sigma_a$、$w=c^q>1$，则

$$
\Delta(x)=\frac{1}{1+x^q/w}-\frac{1}{1+x^q}
=\frac{x^q(1-1/w)}{(1+x^q)(1+x^q/w)} .
$$

令 $u=c^{q/2}=\sqrt w$；对 $x^q$ 求导得极值 $x^q=\sqrt w$，即 $x=\sqrt c$，且

$$
\max_{\delta>0}\Delta=\Delta(\sqrt{\sigma_a\sigma_b})
=\frac{c^q-1}{(1+c^{q/2})^2}
=\frac{c^{q/2}-1}{c^{q/2}+1}.
$$

**第二步：几何平均处的比值。** $\delta_{\rm geo}=\sigma_a^{1-p}\sigma_b^{p}=\sigma_a c^{p}$，故 $\delta_{\rm geo}/\sigma_a=c^p$、$\delta_{\rm geo}/\sigma_b=c^{p-1}$，于是

$$
\frac{D(\delta_{\rm geo})}{D^\star}
=\frac{\left|\varphi_q(c^p)-\varphi_q(c^{p-1})\right|}
{\dfrac{c^q-1}{(1+c^{q/2})^2}}=:R(p,c).
$$

**第三步：$R\ge1/2$。** 记 $u=c^{q/2}\ge1$、$a=c^{qp}$。由 $\varphi_q(1/x)=1-\varphi_q(x)$ 得 $R(1-p,c)=R(p,c)$，故可设 $p\le1/2$，即 $a\in[1,u]$。直接计算：

$$
\left|\varphi_q(c^p)-\varphi_q(c^{p-1})\right|
=\frac{a\,(1-1/u^2)}{(1+a)(1+a/u^2)},
\qquad
\frac{c^q-1}{(1+c^{q/2})^2}=\frac{u-1}{u+1},
$$

故

$$
R(p,c)=\frac{a(1+u)^2}{(1+a)(a+u^2)} .
$$

对 $a$ 求导：

$$
\frac{\partial}{\partial a}\frac{a}{(1+a)(a+u^2)}
=\frac{u^2-a^2}{(1+a)^2(a+u^2)^2}\ge0\qquad(a\le u),
$$

故 $R$ 在 $[1,u]$ 上关于 $a$ 不减，最小值在 $a=1$：

$$
R_{\min}(u)=\frac{(1+u)^2}{2(1+u^2)}\ge\frac12
\qquad\bigl((1+u)^2-(1+u^2)=2u\ge0\bigr).
$$

于是 $R\ge1/2$ 对一切 $p\in(0,1)$、$c>1$ 成立，即 $D(\delta_{\rm geo})\ge\frac12D^\star$。

**第四步：sharp。** 取 $K\to\infty$、$p=1/K$、$\log c=\sqrt K$（即 $c=e^{\sqrt K}$）。则 $u=c^{q/2}=e^{q\sqrt K/2}\to\infty$，且 $a=c^{qp}=e^{q\sqrt K/K}=e^{q/\sqrt K}\to1$；于是 $R\to\frac12$。该族可在 $\mathcal C$ 内实现：取 $d=K-1$ 维正则单纯形的 $K$ 个顶点（$K\le d+1$ 满足）、均匀权重 $1/K$，其中一个顶点取 $\sigma_b$、其余取 $\sigma_a$；平衡与两两负内积成立。$\square$

**注 10.6'（与 8.5aq/8.5ar 的关系；与 Adam $\varepsilon$ 的区别；多尺度边界）** $K=2$、$p=1/2$ 时 $R=1$，即 8.5aq 的精确最优。注意 $D^\star=C\Delta_{\max}$：$q=1,c=10$ 时 $\Delta_{\max}=\frac{\sqrt{10}-1}{\sqrt{10}+1}\approx0.52$（与 8.5aq 的“$\varphi$ 差分”一致）；$K=2$、等权、$v_2=-v_1$ 时 $C=1/2$，故 $D^\star\approx0.26$。定理 10.2 表明**多尺度**时 $1/2$ 保证失效（反例在 $\mathcal C$ 内、权重均匀），故“两尺度”不是技术性假设，而是该常数保证的精确边界。与 Adam 的 $\varepsilon$ 的区别：Adam 的 $\varepsilon$ 是**单坐标学习率地板**，不改变更新方向；本文的 $\delta$ 是**跨 prompt 的相对权重尺度**（$\varphi_q(\delta/\sigma_i)$ 改变 prompt 之间的配比），因此共振是“权重几何”的内点最优，而不是优化器的数值稳定项。

## 10.6 结论与 scope

- **字面版为假**：定理 10.1 给 (L) 反例（不平衡池，上确界在 $\delta=0$）；定理 10.2 给 (G) 反例（$\mathcal C$ 内、权重均匀的多尺度池，比值 $\to0$，无池无关 $\gamma$）。
- **位置定理为真**：冲突平衡池 $\mathcal C$ 上，任意 $K$、任意 $\mu_i$、任意 $\sigma_i$ 的最优 $\delta$ 落在 $[\sigma_{\min},\sigma_{\max}]$（定理 10.5）。
- **$\gamma$ 保证的精确边界**：两尺度时 $D(\delta_{\rm geo})\ge\frac12D^\star$ 且 sharp（定理 10.6）；多尺度时即使池在 $\mathcal C$ 内也失败（定理 10.2）。因此几何平均规则是两尺度现象，batch 算法的正确用法是：由定理 10.5 把 $\delta$ 的搜索限制在 $[\sigma_{\min},\sigma_{\max}]$，几何平均作为两尺度池的初始化（$1/2$ 保证），而非任意池的通用保证。
