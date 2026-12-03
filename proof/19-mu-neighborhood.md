# 19 $\mu$-开邻域：定理 17.8-I 在单纯形上的一个**显式球**

> **编号约定**：本文件是 `proof/17-onehot.md` §17.8.7 的**外置续篇**（相当于 §17.8.8）。定理沿用 17.8 系列的字母编号（**定理 17.8-J**），引理用本节编号（**引理 19.1–19.8**），以免与 `proof/17` 已占用的 17.8-I0/I1/I2 撞车。
> **唯一的机器产物**：`experiments/r26_mu_ball.py`（exit 0，输出存于 `experiments/r26_mu_ball.out`）。它**不 import** `r25`，只 import `r24_tube` 的区间类；下面每个数字都能在该脚本中按节号找到。

## 19.0 本节做了什么、没做什么

定理 17.8-I 的陈述里 $\mu=(\frac12,\frac3{10},\frac15)$ 是**一个点**，而它的证书（$M_\Theta$、$g_0$、$\inf|\Phi|$、$s_{\max}$ 的不动点）也全部是对那一个点算的。于是"one-hot 族"这个说法在 $\mu$ 方向上是空的。本节把那个点换成一个**显式开球**：

**定理 17.8-J（$\mu$-开球；本节主定理）** 设 $|A|=3$、$r_q=\sigma_qe_q$、$a=0$（图表的顶点 $e_a$）、$\mu_0=(\frac12,\frac3{10},\frac15)$。记

$$
r_\mu:=\frac3{50}=0.06,\qquad \varepsilon_1:=s_{\max}^2=0.605^2=0.366025 .
$$

则对**任意** $\mu\in\Delta_2$ 满足 $\|\mu-\mu_0\|_\infty\le r_\mu$、**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 满足 $1-\pi_a(0)<\varepsilon_1$，都有

$$
\pi(t)\longrightarrow e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star_\mu)^2\,t^2}\quad(t\to\infty),
$$

其中 $y^\star_\mu$ 是 $\Phi(\cdot;\mu)$ 在 $(0,1)$ 上的唯一零点，$\Lambda(y):=g(0,y;\mu)=\kappa_G[\mu_0(1+S_2)-\sum_b\mu_b\sqrt{y_b}(1+y_b)]$ 是**径向**指数（与 §17.2 的 $\Lambda$ 同一记号；$3\kappa_G\tilde\lambda$ 只在平衡点处与它相等，见注 19.3a），并且在整个球上**一致地**

$$
\Lambda(y^\star_\mu)\in[\,0.018562,\ 0.391863\,],\qquad \frac{4}{\Lambda(y^\star_\mu)^2}\in[\,26.05,\ 11609.91\,].
$$

常数一览（每条的解释见 §19.7）：

| 量 | 球上的证书值（$\|\mu-\mu_0\|_\infty\le0.06$） | $\mu_0$ 处（17.8-I） |
|---|---|---|
| $\varepsilon_1=s_{\max}^2$ | $0.366025$（**不变**） | $0.366025$ |
| $g\ge g_0$ | $0.025740$ | $0.087$ |
| $M_\Theta\le$ | $0.161324$ | $0.117505$ |
| $\inf\vert\Phi\vert\ge$ | $0.017921$ | $0.064302$ |
| $\Lambda(y^\star_\mu)\ge$ | $0.018562$（六个顶点上的**锐值**最小 $0.028446$） | $0.140822$ |
| $4/\Lambda^2\le$ | $11609.91$（六个顶点上的锐值最大 $4943.18$） | $201.7064$ |
| $y^\star_\mu\in$ | $[0.409000,\,0.809000]$（六个顶点上的锐值张成 $[0.478126,0.737395]$） | $0.609085$ |

**没有做**的三件事：**(i)** 不是"整族 $\mu$"：球半径 $0.06$，占 $\Delta_2$ 的 $\ell_\infty$ 直径的 $6.0\%$、面积的 $2.16\%$；球**外**要分清：$r>0.0736$ 时**证明引擎**失效（$(H_\Lambda)$ 失败），$r>0.075$ 时**结论本身**才不可能（$(H)$ 失败、$e_a$ 不再吸引）；见 §19.7.3。(ii) 不加 $|A|\ge4$（图表维度 $(|A|-2)$，一维护身符消失，同 `review-r18.md` §6）。(iii) 不改进 $\varepsilon_1$：本节把 $\varepsilon_1$ **钉死**在 17.8-I 的值上，这样"同一个 $\varepsilon_1$、整个球"是最强的形状；代价见 §19.7.2。

**方法一句话**：17.8-I 的四条输入里，$M_\Theta$、$\inf|\Phi|$、$g$ 都是 $\mu$ 的**仿射**函数，$\Lambda(y^\star_\mu)$ 是仿射函数与隐函数的复合；而 $\ell_\infty$ 球与单纯形的交是**六边形**，仿射函数在凸多边形上的极值必在顶点取到——所以 $\mu$ 方向可以**精确**处理（**不是**区间松弛），只有 $(s,y)$ 需要打盒。这也是为什么球能大到 $6\%$：没有什么被 $\mu$ 方向的区间算术吃掉。

---

## 19.1 $\mu$-仿射结构（引理 19.1、19.2）

**引理 19.1（仿射性）** 固定 $(\varepsilon,y)\in[0,1)\times[0,1]$、$s=\sqrt\varepsilon$、$|A|=3$、$r_q=\sigma_qe_q$。则

1. $\sigma_q^2=\pi_q(1-\pi_q)$ **不含 $\mu$**；等价地：$\sigma$ 只由 $\pi$ 决定（命题 17.1 的 $\sigma$-无关性在这里的准确含义是"$\sigma$ 不是 $\mu$ 的函数"）；
2. $\Phi_c$、$M=\sum_c\pi_c^2\Phi_c$、$\dot\pi_c=\pi_c(\pi_c\Phi_c-M)$、$\Theta=s(y\Phi_1-(1-y)\Phi_2)$、$D:=(\Theta-\Theta_0)/\varepsilon$、$g:=-\dot\varepsilon_t/\varepsilon^{3/2}$ 都是 $\mu$ 的**仿射**函数；具体地
$$
g=\sum_{i=0}^2\mu_iG_i(s,y),\qquad D=\kappa_G\sum_{i=0}^2\mu_iC_i(s,y),
$$
其中 $G_i,C_i$ 与 $\mu$ 无关，且（记 $u=1-s^2$、$u_y=1-s^2y$、$u_c=1-s^2(1-y)$）
$$
\begin{aligned}
G_0&=\frac{u^2}{\sqrt u}+u\sqrt u\,\bigl(y^2+(1-y)^2\bigr),\\
G_1&=-\frac{u^2\sqrt y}{\sqrt{u_y}}-u\,y^{3/2}\sqrt{u_y}+u\,s^2(1-y)^2\frac{\sqrt y}{\sqrt{u_y}},\\
G_2&=-\frac{u^2\sqrt{1-y}}{\sqrt{u_c}}+u\,s^2y^2\frac{\sqrt{1-y}}{\sqrt{u_c}}-u\,(1-y)^{3/2}\sqrt{u_c},\\[2pt]
C_0&=\frac{2y-1}{1+\sqrt{1-s^2}},\qquad
C_1=\sqrt y\,A(y)-(2y-1)\sqrt{\frac{y}{u_y}},\\
C_2&=-\sqrt{1-y}\,A(1-y)-(2y-1)\sqrt{\frac{1-y}{u_c}},
\end{aligned}
$$
$A(z)=\dfrac{z}{\sqrt{1-s^2z}\,(1+\sqrt{1-s^2z})}$。

**证明** $\sigma_q^2=\sum_c\pi_c(r_q(c)-\bar r_q)^2$，其中 $r_q=\sigma_qe_q$ 取 $\sigma_q=1$：$\bar r_q=\pi_q$，故 $\sigma_q^2=\pi_q(1-\pi_q)^2+(1-\pi_q)\pi_q^2=\pi_q(1-\pi_q)$，只含 $\pi$。于是 $\Phi_c=\kappa_G\sum_q\mu_q(\delta_{cq}-\pi_q)/\sigma_q$ 按 $\mu$ 线性，$M$、$\dot\pi_c$ 亦然；$\dot\varepsilon_t=\dot\pi_1+\dot\pi_2$ 线性；除以 $\varepsilon^{3/2}$ 不动 $\mu$。$\Theta$ 与 $D$ 是 $\Phi_c$ 的线性组合。$G_i$ 的写法就是把 17.8-I 的八项式 $g=\frac Ms-s[y^2\Phi_1+(1-y)^2\Phi_2]$（代入两行 $s\Phi_1,s\Phi_2$ 后的无相消形式）**按 $\mu_i$ 归并**：八项中每一项恰好带一个 $\mu_i$，所以归并是精确的，没有丢项。$C_i$ 同理来自 $D$ 的无相消式。$\square$

**注 19.1a（为什么这条决定了一切）** 有了引理 19.1，$(s,y)$ 盒上对 $\sum_i\mu_iG_i$ 的包围可以拆成"先围 $G_i$（与 $\mu$ 无关）、再对 $\mu$ 取极值"。后者是**仿射函数的极值**，由引理 19.2 在六边形上**精确**求。若不做这一步而归并成"把 $\mu$ 也塞进区间变量"，则每个 $\mu_i$ 的宽度 $2r$ 会以 $O(1)$ 系数进入每一处下界；实测（本文件写作过程中跑过）这会把 $r_\mu$ 从 $0.06$ 压到 $0.04$ 以下。这不是数学，只是区间算术的相消损失，值得避开。

**引理 19.2（六顶点归约）** 设 $0<r<\frac15$。则
$$
B_r:=\Bigl\{\mu\in\Delta_2:\ \|\mu-\mu_0\|_\infty\le r\Bigr\}
=\operatorname{conv}\{v_1,\dots,v_6\},
$$
$$
\begin{aligned}
v_1&=(\tfrac12-r,\tfrac3{10}+r,\tfrac15),& v_2&=(\tfrac12-r,\tfrac3{10},\tfrac15+r),&
v_3&=(\tfrac12,\tfrac3{10}+r,\tfrac15-r),\\
v_4&=(\tfrac12+r,\tfrac3{10}-r,\tfrac15),& v_5&=(\tfrac12+r,\tfrac3{10},\tfrac15-r),&
v_6&=(\tfrac12,\tfrac3{10}-r,\tfrac15+r),
\end{aligned}
$$
且对任意仿射 $\ell:\mathbb R^3\to\mathbb R$：$\min_{B_r}\ell=\min_{1\le j\le6}\ell(v_j)$、$\max_{B_r}\ell=\max_j\ell(v_j)$。

**证明** $B_r$ 在平面 $\sum\mu_i=1$ 上由六个半空间 $\mu_i\ge\mu_{0i}-r$、$\mu_i\le\mu_{0i}+r$ 交出。逐个检查：每个 $v_j$ 恰好使**两个**约束取等（$v_1$：$\mu_0\ge$、$\mu_1\le$；$v_2$：$\mu_0\ge$、$\mu_2\le$；$v_3$：$\mu_1\le$、$\mu_2\ge$；$v_4$：$\mu_0\le$、$\mu_1\ge$；$v_5$：$\mu_0\le$、$\mu_2\ge$；$v_6$：$\mu_1\ge$、$\mu_2\le$），每个约束恰被**两个** $v_j$ 取等，且这六个点按 $v_1v_2v_6v_4v_5v_3$ 的循环次序构成凸六边形。于是六边形就是这六个半空间之交，顶点即 $v_j$，`r26_mu_ball.py` §1 用有理数逐条核验（含凸性：六次叉积同号）。仿射函数在紧凸多边形上的极值在顶点取到。$\square$

---

## 19.2 17.8-I 的恒等式是 $\mu$-通用的（引理 19.3）

**引理 19.3（17.8-I 的机器恒等式对一切 $\mu\in\Delta_2^\circ$ 成立）** 对任意 $\mu\in\Delta_2^\circ$（不必是 $\mu_0$）：

1. 两行精确式
$$
s\Phi_1=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}+\mu_1\sqrt{\tfrac{1-s^2y}{y}}-\mu_2s^2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}\Bigr],\qquad
s\Phi_2=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}-\mu_1s^2\sqrt{\tfrac{y}{1-s^2y}}+\mu_2\sqrt{\tfrac{1-s^2(1-y)}{1-y}}\Bigr];
$$
2. $\Theta$ 的闭合式（引理 17.8-I2 的第一式）与 $D$ 的无相消式（第二式）；
3. 八项式 $g=\kappa_G\sum_i\mu_iG_i$（引理 19.1）等于 $-\dot\varepsilon_t/\varepsilon^{3/2}$；
4. 角点值
$$
\Theta(s,0)=\kappa_G\sqrt{1-s^2}\,(\mu_0-\mu_2),\qquad
\Theta(s,1)=\kappa_G\sqrt{1-s^2}\,(\mu_1-\mu_0);
$$
5. **$g$ 在 $s=0$ 的精确恒等式**
$$
g(0,y)=\Lambda(y)-\kappa_G\,(2y-1)\,\Phi(y;\mu),\qquad\text{故}\qquad g(0,y^\star_\mu)=\Lambda(y^\star_\mu).
$$

**证明** 17.8-I 里这四条的推导**没有一步用到 $\mu$ 的具体数值**：用到的只有 (a) $\sigma_q=s\sqrt{\cdot}$ 的形式；(b) 两条有理化恒等式 $\frac1{\sqrt{1-s^2z}}-1=\frac{s^2z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$、$\sqrt{1-s^2}-1=\frac{-s^2}{1+\sqrt{1-s^2}}$；(c) 把 $\mu_1$、$\mu_2$ 的项各自合并。每一步对 $\mu$ 都是线性的，所以结论对 $\mu$ 仿射；再由下面的"四点判别"即得全体。第 5 条是新写的：由 3 的显式式取 $s\to0$
$$
g(0,y)=\frac23\Bigl[\mu_0\bigl(1+y^2+(1-y)^2\bigr)-\mu_1\bigl(\sqrt y+y^{3/2}\bigr)-\mu_2\bigl(\sqrt{1-y}+(1-y)^{3/2}\bigr)\Bigr],
$$
而 $3\kappa_G\tilde\lambda=2\tilde\lambda$，逐项相减得
$$
g(0,y)-3\kappa_G\tilde\lambda=\kappa_G\Bigl[\mu_0\bigl(1-2(y^2+(1-y)^2)\bigr)+(2y-1)\bigl(\mu_1\sqrt y-\mu_2\sqrt{1-y}\bigr)\Bigr],
$$
再用 $\mu_0(2y-1)=\Phi+\mu_1\sqrt y-\mu_2\sqrt{1-y}$ 与恒等式 $1-2(y^2+(1-y)^2)+(2y-1)^2\equiv0$ 即得 $g(0,y)-2\tilde\lambda=-\kappa_G(2y-1)\Phi$。$\square$

**核验（`r26_mu_ball.py` §0）** $\Theta,g,D$ 对 $\mu$ 的混合二阶导 $\partial^2/\partial\mu_i\partial\mu_j$ 全部**恒为 $0$**（sympy 精确）；在单纯形上取四个有理 $\mu$（含一个 (H) 失败的 $\mu=(\frac25,\frac7{20},\frac14)$），$45$ 位下四条残差的最大值分别是 $1.3\times10^{-46}$、$3.7\times10^{-46}$、$6.8\times10^{-43}$、$4.4\times10^{-47}$。因为两边都是 $\mu$ 的仿射函数、且在平面 $\sum\mu_i=1$ 上三个不共线点处相等，故在整个单纯形上相等。第 4、5 条是**精确**（sympy 残差恰为 $0$，用 $\sqrt{1-s^2}\mapsto q$、$s^2\mapsto1-q^2$ 消除 sympy 对 $\sqrt{-1/(s^2-1)}$ 的不化简）。§0(v) 另把**手写区间代码**（$G_i$、$C_i$、$L_i$、$F_i$）与 sympy 闭合式在六个 $(s,y)$ 点上逐位对齐（最大偏差 $1.1\times10^{-16}$，只是 26 位 $\sqrt{\cdot}$ 的舍入），防止转写错误。

**注 19.3a（记号更正，不是两个函数）** 17.8-J 原先写 $\Lambda_\mu:=3\kappa_G\tilde\lambda$，与 §17.2 的 $\Lambda$（径向）**撞名**。统一写法：**$\Lambda$ 只指径向** $\Lambda(y)=g(0,y)=\kappa_G\langle y(1+y),h\rangle$；要点名 $2\tilde\lambda$ 就写 $3\kappa_G\tilde\lambda$。两者只在平衡点重合（$\Phi(y^\star)=0$）：
$$\Lambda(y)=3\kappa_G\tilde\lambda(y)-\kappa_G(2y-1)\Phi(y),\qquad \Lambda(y^\star_\mu)=3\kappa_G\tilde\lambda(y^\star_\mu).$$
定理 17.8-J 的陈述与速率常数不变（只在 $y^\star_\mu$ 用），变的只是辅助量：§19.5 的 C5$'$（$0.018345$ 是 $\min_y3\kappa_G\tilde\lambda$，**不是** $g$ 的地板；后者 $\min_y\Lambda=0.14073$）与 §19.7.3 的第 2/3 行。

---

## 19.3 $y^\star_\mu$：存在、唯一、括号（引理 19.4）

**引理 19.4** 设 $0<r\le r_\mu$、$\mu\in B_r$。则

1. $\Phi(\cdot;\mu)$ 在 $(0,1)$ 上**恰有一个**零点 $y^\star_\mu$，且 $\partial_y\Phi(y^\star_\mu;\mu)>0$；
2. $\mu\mapsto y^\star_\mu$ 是 $C^1$ 的，且
$$
\frac{\partial y^\star_\mu}{\partial\mu_i}=-\frac{\partial_{\mu_i}\Phi(y^\star_\mu;\mu)}{\partial_y\Phi(y^\star_\mu;\mu)},\qquad
\bigl|\partial_{\mu_i}\Phi\bigr|\le\max\bigl(|2y-1|,\sqrt y,\sqrt{1-y}\bigr);
$$
3. $y^\star_\mu\in[0.409000,\,0.809000]$（区间牛顿的外包围），六个顶点上的锐值张成 $[0.478126,\,0.737395]$；特别地
$$
\bigl[Y_{\rm lo}-\tfrac1{10},\,Y_{\rm hi}+\tfrac1{10}\bigr]=[0.309,\,0.909]\subset(0.3,0.91),
$$
故 §19.4 中段估计里的每个 $\sqrt y$、$\sqrt{1-y}$ 都有与 $\mu$ 无关的正下界。

**证明**

*(1) 分析式（不依赖机器）* 记 $\Phi(y)=\mu_0(2y-1)-\mu_1\sqrt y+\mu_2\sqrt{1-y}$。则
$$
\Phi'(y)=2\mu_0-\frac{\mu_1}{2\sqrt y}-\frac{\mu_2}{2\sqrt{1-y}},\qquad
\Phi''(y)=\frac{\mu_1}{4y^{3/2}}-\frac{\mu_2}{4(1-y)^{3/2}} .
$$
$\Phi''$ 在 $(0,1)$ 上只有一个零点 $y_{\rm infl}$，由 $\bigl(\frac{y}{1-y}\bigr)^{3/2}=\frac{\mu_1}{\mu_2}$ 唯一确定；故 $\Phi'$ 在 $(0,y_{\rm infl})$ 上升、在 $(y_{\rm infl},1)$ 下降。又 $\Phi'(0^+)=-\infty$、$\Phi'(1^-)=-\infty$，所以 $\Phi'$ 恰有两个零点 $y_1<y_{\rm infl}<y_2$，$\Phi$ 在 $(0,y_1)$ 降、$(y_1,y_2)$ 升、$(y_2,1)$ 降。$\Phi$ 在 $(0,1)$ 上恰有一个零点的**充分必要**条件是中间极大 $>0$，而
$$
\Phi'(y_{\rm infl})=2\mu_0-\frac{\mu_2}{2}\,(1+t)^{3/2}\Big|_{t=(\mu_1/\mu_2)^{2/3}}
=2\mu_0-\frac12\bigl(\mu_1^{2/3}+\mu_2^{2/3}\bigr)^{3/2},
$$
故条件是 $4\mu_0>\bigl(\mu_1^{2/3}+\mu_2^{2/3}\bigr)^{3/2}$。在球上 $\mu_0\ge\frac12-r\ge0.44$、$\mu_{1,2}\le0.36,0.26$，右端 $\le(0.36^{2/3}+0.26^{2/3})^{3/2}=0.873$，左端 $\ge1.76$——余量 $2\times$。于是 $\Phi$ 降–升–降、$\Phi(0)=-\mu_1<0$、$\Phi(1)=\mu_2>0$、中间极大 $>\Phi(1)>0$，恰一零点，且在该零点处 $\Phi'>0$ ✓。

*(1) 机器式（$\mu$-一致）* 记 $Y$ 为区间牛顿的外包围（`r26_mu_ball.py` §5/C1：$Y=[0.409,0.809]$，参数牛顿每步向外取整到 $10^{-30}$）。两条独立检查：
$$
\min_{\mu\in B_r}\partial_y\Phi(Y;\mu)>0,\qquad
\max_{\mu\in B_r}\Phi(Y_{\rm lo};\mu)<0<\min_{\mu\in B_r}\Phi(Y_{\rm hi};\mu).
$$
第二条给**存在**（对每个 $\mu$ 由介值定理）；第一条给 $Y$ 上的**严格单调**。这就够了——**不需要**零点落在 $Y$ 里：由引理 19.7 的 $|\Phi|\ge0.017921$ 于带外（即 $|y-y^\star_\mu|\ge\frac1{10}$ 处；$r=r_\mu$ 处的值，更小的 $r$ 只会更大），每个 $\mu$ 的零点都在 $[y^\star_\mu-\frac1{10},y^\star_\mu+\frac1{10}]\subset[Y_{\rm lo}-\frac1{10},Y_{\rm hi}+\frac1{10}]$ 内；而引理 19.7 的中段估计同时给出 $\partial_y\Phi>0$ 在该中段上（否则那里的下界为 $0$、证书不通过），故中段上单调 ⟹ **至多一个**零点 ⟹ 唯一 ✓。两条路线殊途同归，而且第二条是**证书**（覆盖整个球），第一条是**解析**（不依赖计算）。

*(2)* 隐函数定理（$\partial_y\Phi\ne0$）给 $C^1$ 与导数式；$|\partial_{\mu_0}\Phi|=|2y-1|\le1$、$|\partial_{\mu_1}\Phi|=\sqrt y\le1$、$|\partial_{\mu_2}\Phi|=\sqrt{1-y}\le1$ ✓。

*(3)* 是 C1 的输出；锐值来自 §19.5 的六顶点表（每个顶点上区间牛顿收敛到 $10^{-27}$ 宽）。$\square$

**注 19.4a（$\partial_y\Phi$ 的显式下界）** 在球上 $Y\subset[0.409,0.809]$，故
$$
\partial_y\Phi\ge2\mu_0-\frac{\mu_1}{2\sqrt{0.409}}-\frac{\mu_2}{2\sqrt{0.191}}\ge0.88-\frac{0.36}{1.279}-\frac{0.26}{0.874}=0.88-0.2815-0.2975=0.301>0,
$$
与证书里的 $0.3549$（$r=0.06$ 处 `dphi` 的下界在更宽的中段上取）量级一致。

---

## 19.4 三条 $(\mu,s,y)$ 联合证书（引理 19.5–19.7）

以下三条的证明形式相同：**把 $\mu$ 交给引理 19.2 精确处理，只把 $(s,y)$ 打成盒**，每个盒上对 $\mu$ 取 $\min_{v\in V(r)}$／$\max_{v}$。

**引理 19.5（$g$ 的一致下界；C2）** 设 $0<r\le r_\mu$。则
$$
\inf_{0<\varepsilon\le\varepsilon_1}\ \inf_{y\in[0,1]}\ \inf_{\mu\in B_r}\ g(\varepsilon,y;\mu)\ \ge\ 0.025740\ =:g_0(r_\mu)>0 .
$$

**证明** 用引理 19.1 的 $g=\sum_i\mu_iG_i$。对 $(s,y)$ 盒 $[s_0,s_1]\times[y_j,y_{j+1}]$，先算三个区间 $[G_i^-,G_i^+]$（26 位 $\sqrt\cdot$，一切分母 $\ge\sqrt{1-s_{\max}^2}=0.796$，**无相消**：八项式每一项都没有 $1/s$、没有 $1/\sqrt y$），再取
$$
\min_{\mu\in B_r}\sum_i\mu_iG_i\ \ge\ \min_{v\in V(r)}\sum_i v_iG_i^- ,
$$
用了 $v_i\ge0$（引理 19.2 的顶点全为正）与引理 19.2。取 $102400=256\times400$ 个盒（$s\in[0,0.605]$、$y\in[0,1]$）的最小值，乘 $\kappa_G=\frac23$ 得 $0.02574025$（`r26_mu_ball.py` §5/C2；$r=0$ 时同法给 $0.087923$，与 `r25` 逐位一致）。$\square$

**引理 19.6（$M_\Theta$ 的上界；C3）** 设 $0<r\le r_\mu$。则
$$
M_\Theta(r):=\sup_{0<\varepsilon\le\varepsilon_1}\ \sup_{y\in[0,1]}\ \sup_{\mu\in B_r}\Bigl|\frac{\Theta(\varepsilon,y;\mu)-\Theta(0,y;\mu)}{\varepsilon}\Bigr|\ \le\ 0.161324 .
$$

**证明** 用 $D=\kappa_G\sum_i\mu_iC_i$（引理 19.1）。$C_i$ 在 $y=0,1$ 处**有界**（$A(0)=A(1)=0$、$\sqrt{y/u_y}\to0$），故逐盒包围有效。逐盒取 $|{\cdot}|$ 的上界：$|D|\le\kappa_G\max\bigl(\max_v\sum v_iC_i^+,\,-\min_v\sum v_iC_i^-\bigr)$，$16\times200$ 个盒的最大值 $0.16132353$（§5/C3；$r=0$ 时 $0.117505$，与 `r25` 一致）。$\square$

**引理 19.7（$\inf|\Phi|$ 的一致下界；C4）** 设 $0<r\le r_\mu$、$Y=Y(r)$ 如引理 19.4，$\delta=\frac1{10}$、$I:=[Y_{\rm lo}-\delta,\,Y_{\rm hi}+\delta]$。则

1. **（中段单调）** $\partial_y\Phi(y;\mu)>0$ 对一切 $y\in I$、$\mu\in B_r$ 成立；
2. **（带外下界）**
$$
\inf_{\mu\in B_r}\ \inf\bigl\{|\Phi(y;\mu)|:\ |y-y^\star_\mu|\ge\delta\bigr\}\ \ge\ 0.017921 .
$$

第 1 条是第 2 条证明的副产品，但它单独有用（引理 19.4 的唯一性），所以并列写出来。

**证明（两段式；这是本节唯一需要动脑子的证书）** 直接把"带补集"取并集（即扫 $[0,Y_{\rm hi}-\delta]\cup[Y_{\rm lo}+\delta,1]$）在 $r$ 大时是**废的**：零点随 $\mu$ 在 $Y$ 内移动，并集会一直逼近**某个** $\mu$ 的零点。正确做法是分段：

*(a) 外段* $y\in[0,Y_{\rm lo}-\delta]\cup[Y_{\rm hi}+\delta,1]$。此时对**每个** $\mu$ 都有 $y\le Y_{\rm lo}-\delta\le y^\star_\mu-\delta$（或对称地 $y\ge y^\star_\mu+\delta$），故整段都在每个 $\mu$ 的带补集里，引理 19.2 的顶点归约**精确**。逐盒扫描（$2\times3000$ 个盒，每个再乘六个顶点）得 $\ge0.076865$（$r=0.06$ 时；最差盒在右段的左端 $y\in[0.909,0.9093]$，那里 $\Phi(\cdot;v_1)$ 只因 $y$ 离开 $y^\star_{v_1}=0.7326$ 不够远而偏小）。

*(b) 中段* $y\in I$ 且 $|y-y^\star_\mu|\ge\delta$。先做第 1 条：对 $\mu\in B_r$、$y\in I$ 逐盒取 $\partial_y\Phi=\mu_0\cdot2-\mu_1\frac{1}{2\sqrt y}-\mu_2\frac{1}{2\sqrt{1-y}}$ 的顶点归约下界，$\min_{y\in I}\min_{\mu}\partial_y\Phi\ge0.17921>0$（$I=[0.309,0.909]$，最差处在 $y$ 靠近 $0.909$）。于是 $\Phi(\cdot;\mu)$ 在 $I$ 上严格增、且 $\Phi(y^\star_\mu;\mu)=0$（引理 19.4 给了零点；存在性只需要 C1 的变号），故对 $|y-y^\star_\mu|\ge\delta$
$$
|\Phi(y;\mu)|=\Bigl|\int_{y^\star_\mu}^{y}\partial_y\Phi(\xi;\mu)\,{\rm d}\xi\Bigr|\ \ge\ \delta\cdot\min_{\xi\in I}\partial_y\Phi(\xi;\mu).
$$
右端对 $\mu$ 再取 $\min_{v\in V(r)}$ 即得 $\delta\times0.17921=0.017921$ ✓。

外段与中段合起来覆盖每个 $\mu$ 的整个带补集，(a)(b) 各自与 $\mu$ 一致，取小即得。$\square$

**注 19.7a（这个数为什么"松"，以及为什么松得无害）** 中段估计 $(b)$ 把 $\partial_y\Phi$ 在整个中段上取下确界，而中段宽 $0.40$；$\partial_y\Phi$ 在 $y$ 靠近 $1$ 时因 $\frac{\mu_2}{2\sqrt{1-y}}$ 而变小（$y=0.809$ 处 $0.36$，$y=0.909$ 处 $0.18$）。真值其实**几乎不随 $\mu$ 变**：带边值 $\Phi(y^\star_\mu+\delta;\mu)$ 的**一阶变分为零**，因为
$$
\frac{\rm d}{{\rm d}\mu_i}\Phi(y^\star_\mu+\delta;\mu)=\partial_{\mu_i}\Phi\big|_{y^\star+\delta}-\partial_y\Phi\big|_{y^\star+\delta}\cdot\frac{\partial_{\mu_i}\Phi|_{y^\star}}{\partial_y\Phi|_{y^\star}}=O(\delta),
$$
即 $\inf|\Phi|$ 在 $\mu$ 方向是**二阶**不敏感的（这与 $\Lambda(y^\star_\mu)$ 的一阶敏感形成对照）。所以真值在球上仍约 $0.05$，证书值 $0.0179$ 的差距纯粹是 $(b)$ 的保守。**这条差异不影响任何结论**：$\inf|\Phi|$ **不进入** 17.8-I 的证明（那里它只通过不动点 $s=\sqrt{\kappa_G\inf|\Phi|/M_\Theta}$ 影响 $s_{\max}$ 的**选取**；本节把 $s_{\max}$ 钉死为 $0.605$，见 §19.7.2），本节保留它只为两条：给 $y^\star_\mu$ 的唯一性提供独立的机器路线（引理 19.4），以及与 17.8-I 的数字对照。

---

## 19.5 漂移率的一致正性（引理 19.8）

**引理 19.8（C5）** 设 $0<r\le r_\mu$、$Y=Y(r)$。则
$$
\Lambda_{\min}(r):=\min_{\mu\in B_r}\ \min_{y\in Y}2\tilde\lambda(y;\mu)\ \ge\ 0.018562\ >0,
\qquad
\Lambda(y^\star_\mu)\ge\Lambda_{\min}(r)\ \ (\forall\,\mu\in B_r),
$$
且 $\Lambda(y^\star_\mu)\le0.391863$。六个顶点上的**锐值**（每个 $y^\star_{v_j}$ 单独用区间牛顿收到 $10^{-27}$ 宽）：

| $j$ | $v_j$ | $y^\star_{v_j}$ | $\Lambda_{v_j}(y^\star_{v_j})$ | $4/\Lambda^2$ |
|---|---|---|---|---|
| 1 | $(0.440,0.360,0.200)$ | $0.732646$ | $0.028446$ | $4943.2$ |
| 2 | $(0.440,0.300,0.260)$ | $0.558418$ | $0.043044$ | $2158.7$ |
| 3 | $(0.500,0.360,0.140)$ | $0.737395$ | $0.119119$ | $281.9$ |
| 4 | $(0.560,0.240,0.200)$ | $0.534954$ | $0.248074$ | $65.0$ |
| 5 | $(0.560,0.300,0.140)$ | $0.639019$ | $0.236070$ | $71.8$ |
| 6 | $(0.500,0.240,0.260)$ | $0.478126$ | $0.146222$ | $187.1$ |

**证明** 在 $y=y^\star_\mu$ 处 $\Lambda(y^\star_\mu)=3\kappa_G\tilde\lambda(y^\star_\mu)$（注 19.3a），而 $\tilde\lambda=\sum_i\mu_iL_i$ 仿射，$L_0=y^2+(1-y)^2=\frac12+2(y-\frac12)^2$、$L_1=-y^{3/2}$、$L_2=-(1-y)^{3/2}$（第一种写法是为了在 $y\approx\frac12$ 的平坦极小处消掉区间相依；用 $y^2+(1-y)^2$ 直接打盒会把下界虚低 $2w$）。逐盒 $y\in Y$（$400$ 个盒）取 $\min_v\sum v_iL_i^-$，最小者 $\times2$ 即 $0.018562$（§5/C5；同一量在整个图表 $[0,1]$ 上是 $0.018345$（§5 的 C5′，它是 $g$ 在 $s\to0$ 端的地板；两者的来自盒/域的保守，不是注 19.3a 的恒等式）。因为 $y^\star_\mu\in Y$（引理 19.4），$\min_{y\in Y}\ge$ 在 $y^\star_\mu$ 处的值，故第一条给出对 $\Lambda(y^\star_\mu)$ 的下界。锐值表用每个顶点单独的外包围（宽 $10^{-27}$）。$\square$

**注 19.8a（为什么上界 $0.391863$ 偏松，而这不影响定理）** 上界是把 $\tilde\lambda$ 在**同一个** $Y$ 上对 $y$ 取最大得到的，而 $Y$ 宽 $0.40$（是六个 $y^\star_{v_j}$ 的**公共**外包围），于是它允许"$\mu$ 在 $v_4$ 附近而 $y$ 在 $Y$ 的另一端"这种不发生的组合。锐值表说明真实的 $\Lambda(y^\star_\mu)$ 落在 $[0.0284,0.2481]$。定理 17.8-J 只**需要**下界；上界只用来给 $4/\Lambda^2$ 的区间，那里松一点不影响任何断言（真要收紧要一条"$\mu\mapsto\Lambda(y^\star_\mu)$ 的 Lipschitz 常数 + 六顶点"的分支定界，见 §19.7.4）。

---

## 19.6 定理 17.8-J 的证明

沿用 17.8-I 的五步，逐条点明"$\mu$-一致"来自哪里：$\Theta$ 的界与 $g$ 的下界来自引理 19.5（C2）、余项来自引理 19.6（C3）、$y\to y^\star_\mu$ 来自引理 19.7（C4）与 19.4、速率来自引理 19.8（C5）。记 $s=\sqrt\varepsilon$、$D=(\Theta-\Theta_0)/\varepsilon$、$\Theta_0=-\kappa_G\Phi$，由引理 19.3 有 $\Theta=-\kappa_G\Phi+\varepsilon D$ 与
$$
\frac{{\rm d}\mathcal L}{{\rm d}\tau}=\frac{\dot{\mathcal L}}{\sqrt\varepsilon}=\frac12\,y(1-y)\Phi\,\Theta=-\frac{\kappa_G}{2}y(1-y)\Phi^2+\frac{\varepsilon}{2}y(1-y)\Phi D .
$$

**(0) 假设与常数** 固定 $\mu\in B_r$，$r\le r_\mu$。$|D|\le M_\Theta\le0.161324$（引理 19.6），$\|\Phi\|_\infty\le\mu_0+\mu_1+\mu_2=1$（因 $|2y-1|\le1$、$\sqrt y,\sqrt{1-y}\le1$），$g\ge g_0\ge0.025740$（引理 19.5）。

**(1) $\varepsilon$ 的衰减** 由 $\dot\varepsilon_t=-\varepsilon^{3/2}g$（引理 19.1 与定义）与 ${\rm d}\tau=\sqrt\varepsilon\,{\rm d}t$（即 $\dot y_\tau=y(1-y)\Theta$ 的那个时间尺度）：
$$
\frac{{\rm d}\varepsilon}{{\rm d}\tau}=-\varepsilon\,g(\varepsilon,y;\mu)\le-g_0\varepsilon
\ \Longrightarrow\ 
\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau},\qquad \int_0^\infty\varepsilon\,{\rm d}\tau\le\frac{\varepsilon_0}{g_0}<\infty ,
$$
常数与 $\mu$ 无关。

**(1′) 覆盖全时间** $g$ 在紧盒 $[0,s_{\max}]\times[0,1]\times B_r$ 上连续（八项式的分母 $\ge0.796$），故 $g\le g_{\max}<\infty$；由 $\dot\varepsilon_t\ge-\varepsilon^{3/2}g_{\max}$ 得 $\varepsilon(t)\ge\varepsilon_0\big/\bigl(1+\frac{g_{\max}}2\sqrt{\varepsilon_0}\,t\bigr)^2$，于是 $\int_0^\infty\sqrt\varepsilon\,{\rm d}t=\infty$，即 $\tau=\int{\rm d}t/\sqrt\varepsilon\to\infty$（与 $\mu$ 无关）。

**(2) $\int y(1-y)\Phi^2{\rm d}\tau<\infty$** 由 (0) 与 $y(1-y)\le\frac14$：
$$
\frac{{\rm d}\mathcal L}{{\rm d}\tau}\le-\frac{\kappa_G}{2}y(1-y)\Phi^2+\frac{M_\Theta}{2}\varepsilon
\Longrightarrow
\frac{\kappa_G}{2}\int_0^\infty y(1-y)\Phi^2{\rm d}\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M_\Theta}{2}\cdot\frac{\varepsilon_0}{g_0}<\infty .
$$

**(3) $y\to y^\star_\mu$** $|\dot y_\tau|=y(1-y)|\Theta|$，而 $\Theta$ 在紧盒上连续（$s\Phi_1,s\Phi_2$ 两行的分母 $\ge\sqrt{1-s_{\max}^2}\cdot\min\sqrt y$ 型的奇点被 $y(1-y)$ 因子吃掉；见 17.8-I 的 $\Theta(s,0)$、$\Theta(s,1)$ 有限），故 $\sup|\Theta|<\infty$，$y$ 关于 $\tau$ 一致 Lipschitz。于是被积函数 $y(1-y)\Phi^2$ 一致连续，由 (2) 它 $\to0$。$y=0,1$ 的**排斥对 $\mu$ 一致**：由引理 19.3 第 4 条与 C6（$\min(\mu_0-\mu_2)=0.18>0$、$\max(\mu_1-\mu_0)=-0.08<0$），
$$
\Theta(s,0)=\kappa_G\sqrt{1-s^2}(\mu_0-\mu_2)\ge0.796\kappa_G(0.18)>0,\qquad
\Theta(s,1)=\kappa_G\sqrt{1-s^2}(\mu_1-\mu_0)\le-0.796\kappa_G(0.08)<0
$$
对一切 $s\le s_{\max}$、$\mu\in B_r$ 成立；故 $y$ 小时 $\dot y\ge cy$、$1-y$ 小时 $\dot y\le-c(1-y)$（$c>0$ 与 $\mu$ 无关），轨道到不了边界。于是 $\Phi(y(\tau);\mu)\to0$；由引理 19.4 的**唯一零点** $y^\star_\mu$ 得 $y\to y^\star_\mu$ ✓。

**(4) 速率** 由 (1) 的 ${\rm d}\varepsilon/{\rm d}\tau=-\varepsilon g$ 与 $\dfrac{\rm d}{{\rm d}t}\varepsilon^{-1/2}=\dfrac12g(\varepsilon,y;\mu)$、以及 $g(0,y^\star_\mu;\mu)=\Lambda(y^\star_\mu)$（引理 19.3 第 5 条）：
$$
\frac{{\rm d}}{{\rm d}t}\varepsilon^{-1/2}=\frac12g(\varepsilon(t),y(t);\mu)\longrightarrow\frac12g(0,y^\star_\mu;\mu)=\frac12\Lambda(y^\star_\mu)>0,
$$
故 $\varepsilon(t)\sim4/(\Lambda(y^\star_\mu)^2t^2)$。$\Lambda(y^\star_\mu)$ 的区间由引理 19.8。$\square$

**注 19.6a（定理 17.8-J 与 17.8-I 的关系）** $r=0$ 时定理 17.8-J 就是定理 17.8-I（$\Lambda$ 的区间退化为 $[0.1408218998442414,0.1408218998442416]$，见 `r25` §6；本节的 $r=0$ 交叉核对在 `r26_mu_ball.py` §2）。两者的**证明结构完全相同**；本节的增量只在"常数与 $\mu$ 无关"这一件事上，而那件事由引理 19.1（仿射）+ 引理 19.2（六顶点）+ 四张 $(\mu,s,y)$ 联合证书（19.5–19.8）提供。

**注 19.6b（$a$ 的身份在球上不变）** 球上 $\mu_0\ge0.44>0.36\ge\mu_1$、$\mu_0\ge0.44>0.26\ge\mu_2$，所以 $a=0$ 始终是"$\mu$ 最大的那个动作"，不需要按 $\mu$ 重排顶点；(H) 在球上成立（§19.7.3 的精确阈值 $r<\frac3{40}=0.075$），与定理 17.8-J 的结论自洽（17.8-A 说 (H) ⟺ 存在 $\Lambda>0$ 的平衡点）。

---

## 19.7 这个球有多大、能不能更大

### 19.7.1 尺寸

$r_\mu=0.06$：$\Delta_2$ 的 $\ell_\infty$ 直径是 $1$（顶点间距离），故球占 **$6.0\%$**；球与单纯形之交是面积 $3r^2=0.0108$ 的六边形，而 $\Delta_2$ 面积 $\frac12$，故占 **$2.16\%$**。等价地：$\mu$ 的每个分量独立可动 $\pm0.06$（例如 $\mu=(0.44,0.36,0.20)$、$(0.50,0.24,0.26)$、$(0.56,0.24,0.20)$ 都在球内），结论（收敛 + 速率）在**每一个**这样的 $\mu$ 上成立。作为对照，`review-r18.md` §6 与 `review-r19.md` §8 都指出论文的证书"只对一个 $\mu$"，指的正是 $r=0$ 的那一个点。

### 19.7.2 为什么 $\varepsilon_1$ 没有跟着缩

17.8-I 的 $\varepsilon_1$ 是**定义**为证书盒的上界 $s_{\max}^2$，而证明只用两件关于盒的东西：$g$ 在盒上一致正、$M_\Theta$ 在盒上有限。本节在 $s_{\max}=0.605$ 不动的前提下把 $g$ 的下界从 $0.087$ 降到 $0.0257$、把 $M_\Theta$ 从 $0.1175$ 抬到 $0.1613$，两者都还有大量余量（见 19.7.3），所以**可以**把 $\varepsilon_1$ 钉死在 $0.366025$，得到一个更强的形状："同一个 $\varepsilon_1$，一整个球的 $\mu$"。

代价在速率上：$\Lambda_{\min}$ 从 $0.1408$ 掉到 $0.0186$（锐值 $0.0284$），$4/\Lambda^2$ 的上界从 $201.7$ 升到 $11610$（锐值 $4943$）。这是**内在**的，不是证书的错：$\Lambda$ 的一阶变分是 $O(1)$（见注 19.7a 的对照），球半径 $0.06$ 必然带来 $O(0.1)$ 的 $\Lambda$ 变化。若要"球大 + 速率紧"两全，只能缩 $\varepsilon_1$——但 $\varepsilon_1$ 不进入速率，所以缩它无益。**结论：速率的退化是球半径的代价，不是 $\varepsilon_1$ 的代价。**

### 19.7.3 球不能再大（三条阈值，两条是精确的）

| 约束 | 阈值 $r$ | 性质 |
|---|---|---|
| **(H)**：$\mu_0^2>\mu_1^2+\mu_2^2$ 于 $B_r$ | $\dfrac3{40}=0.075$ | **精确**：$\min_{B_r}(\mu_0^2-\mu_1^2-\mu_2^2)=0.12-1.6r$（在 $v_1$ 取到；每条边上该二次型对自由坐标是凹或线性的，故极小在顶点） |
| **径向 $\Lambda>0$ 于闭图（$(\mathrm H_\Lambda)$）** | $\mathbf{0.073573}$ | **精确**（$\mu_0>M_\Lambda$） |
| $\min_y3\kappa_G\tilde\lambda>0$（C5 的 $2\tilde\lambda$ 版） | $0.069058$ | 证书（宽 $Y$ 的保守）；**不是** $g$ 的地板 |
| $\inf g>0$（C2，盒证书，含 $s>0$） | $0.0703$ | 证书（$48\times100$ 盒；$r=0.06$ 时 $\inf g=0.025740<\min\Lambda=0.026960$，**不是**同一阈值） |
| **$(\mathrm H4)$ 球** | $\mathbf{0.060964}$ | **精确**（$m=2$ 的 Hölder；$v_1$ 处余量 $+2.0\times10^{-3}$，$r=0.061$ 就翻号） |
| $\inf|\Phi|>0$（C4） | $0.0715$ | 证书 |
| 角点符号 $\mu_0>\mu_2$、$\mu_0>\mu_1$ | $0.150$、$0.100$ | 精确 |

所以**先耗尽的是漂移率**（$\Lambda$ 型条件），$M_\Theta$ 与 $\inf|\Phi|$ 根本不接近临界（前者在整个扫描区间内只从 $0.118$ 涨到 $0.179$，它没有"临界值"——只要有限就行；后者见注 19.7a）。一个自然的猜测（也是本文件开工时的猜测）是 $\inf|\Phi|$ 会先耗尽，因为它随 $y^\star_\mu$ 移动；**实际不是**：$\inf|\Phi|$ 连证明都不进（注 19.7a），而真正的天花板是 (H)——即结论本身成立的范围。

$r=\frac3{40}$ 之外**没有**同形状的定理：$\Lambda(y^\star_\mu)\le0$ 时 $e_a$ 不再吸引（17.8-A 的判据），$1-\pi_a\sim4/(\Lambda^2t^2)$ 失去意义。所以定理 17.8-J 的球实质上是"$\mu_0$ 的 (H)-邻域"，$r_\mu=0.06$ 距天花板 $0.075$ 有 $20\%$。

### 19.7.4 那 $20\%$ 差在哪（可以再挤的量）

从 $0.060964$（$(H4)$ 球）到 $0.075$（$(H)$ 球）的 $19\%$ 差全部来自**同一个**保守步骤：$\Lambda$ 必须在**$y=y^\star_\mu$ 处**取值，而 $\mu$ 方向的精确处理（顶点归约）要求**同一个** $y$ 对所有 $\mu$ 成立，于是只能用公共包围 $Y$（宽 $0.40$，是真跨度 $0.26$ 的 $1.5$ 倍）。两种改法都在 $(s,y)$ 方向动手、不需要新数学：

1. **分支定界**：把六边形分成六个三角形（相邻两顶点 + 中心），每个三角形上再做顶点归约与区间牛顿；每个三角形的 $\mu$-直径只有 $r$，$Y$ 的宽度大致减半，阈值应能推到 $0.072$ 上下。
2. **$L_i$ 的单调拆分**：$\tilde\lambda$ 在 $Y$ 上的极小在 $\partial_y\tilde\lambda=0$ 处或端点取到，而 $\partial_y\tilde\lambda(y;\mu)$ 也是 $\mu$ 仿射的；把 $Y$ 按 $\partial_y\tilde\lambda$ 的符号分两段即可用"端点 + 临界点"的显式公式替代盒扫描。

两条都是纯工程；本节不做，因为 $r_\mu=0.06$ 已经展示了这条路线能到多远，而定理的**形状**（(H)-邻域、$\varepsilon_1$ 不变、速率随 $\mu$ 变化）不随那 $20\%$ 改变。

---

## 19.8 本节**不**声称的内容

1. **不是整族 $\mu$**：$r_\mu=0.06$ 是 $\ell_\infty$ 球，不是 $\Delta_2^\circ$。摘要/正文里"one-hot 族"的正确说法是"$\mu_0$ 的一个显式开球"，或"一个开集"——不是"任意 $\mu$"。
2. **不改 $|A|$**：仍 $|A|=3$。$|A|\ge4$ 时图表是 $(|A|-2)$ 维，17.8-I 的三件武器里"一维横截"和"标量 $\dot\varepsilon=-\varepsilon g$ 的盒内一致正"都不再够（`review-r18.md` §6 的 (T3$_{K\ge4}$)）。本节的技术（$\mu$-仿射 + 六顶点）对任意 $|A|$ 都成立，但它只解决 $\mu$ 方向，不解决 $|A|$ 方向。
3. **不改进 $\varepsilon_1$**：$\varepsilon_1=0.366025$ 是 17.8-I 的值，本节原样保留。
4. **$\inf|\Phi|$ 只是对照**：$0.017921$ 不进证明（17.8-I 也不需要它）；真值约 $0.05$（注 19.7a），差距是 $(b)$ 段 MVT 的保守。
5. **速率的区间是保守的**：$4/\Lambda^2\le11609.91$ 的松紧由注 19.8a 解释；锐值（六顶点）给 $\le4943.18$。
6. **$\Lambda$ 的 Lipschitz 常数没有单独证书**：$\mu\mapsto\Lambda(y^\star_\mu)$ 的导数公式（引理 19.4 第 2 条）是显式的，但本节只用逐点包夹，没有把它做成一个一致常数。

---

## 19.9 复现

```bash
python3 experiments/r26_mu_ball.py     # exit 0；stdout 存于 experiments/r26_mu_ball.out
```

| 脚本节 | 内容 | 用时 |
|---|---|---|
| §0 | 仿射性（混合二阶导 $\equiv0$）+ 四条恒等式在 4 个有理 $\mu$ 上的 45 位残差 + 两个角点值 + $g(0,y)$ 恒等式 | $<1$ s |
| §0(v) | 手写区间代码 vs sympy 闭合式（六个点，$1.1\times10^{-16}$） | — |
| §1 | 六边形证书（半空间表示 + 凸性，精确有理数） | — |
| §2 | $r=0$ 交叉核对（复现 `r25` 的 $y^\star$、$\Lambda$） | $4$ s |
| §3 | 扫描表（$r=0$ 到 $0.08$，五个量） | $50$ s |
| §4 | 每条约束单独的阈值（二分） | $100$ s |
| §4b | 固有天花板：$(H)$ $0.075$、$(\mathrm H_\Lambda)$ $0.073573$、$(H4)$ $0.060964$ | $10$ s |
| §5 | $r_\mu=0.06$ 的最终证书（细网格：$g$ 用 $256\times400$、$M_\Theta$ 用 $16\times200$、$\Phi$ 用 $2\times3000$、$\Lambda$ 用 $400$，每个盒再乘六个顶点） | $120$ s |
| §6 | 六顶点锐值表（每个 $y^\star_{v_j}$ 收到 $10^{-27}$） | $10$ s |
| §7 | 尺寸与天花板 | — |

**区间算术**：`r24_tube.py` 的 `Iv`/`sqrt_iv`（有理数端点、$\sqrt\cdot$ 26 位定向向外）。`r26` **不 import** `r25`，只 import `r24_tube`；$r=0$ 时两脚本在 $y^\star$、$\Lambda$ 上逐位一致，在 $g$、$M_\Theta$ 上本节用更粗的网格（所以数值更松，方向安全）。

**独立核对（第二条实现，不用区间算术）** 用 `mpmath`（30 位）在球内取 $8$ 个随机 $\mu$（含 $v_1$ 附近的最坏方向），各自数值求 $y^\star_\mu$ 并在 $120\times400$ 的 $(s,y)$ 网格上扫 $g$ 与 $|D|$、在 $2\times10^4$ 的 $y$ 网格上扫带外 $|\Phi|$：

| 量 | 证书值 | 随机 $\mu$ 上的数值最坏值 | 安全侧？ |
|---|---|---|---|
| $\inf g$ | $0.025740$ | $0.055635$ | ✓ |
| $\sup\vert D\vert$ | $0.161324$ | $0.146708$ | ✓ |
| $\min\Lambda(y^\star_\mu)$ | $0.018562$ | $0.067312$（六顶点锐值 $0.028446$） | ✓ |
| $\inf\vert\Phi\vert$（带外） | $0.017921$ | $0.052119$ | ✓ |

四个方向全部安全；差距是**证书**的保守（$\mu$ 的顶点组合 + $(s,y)$ 的盒），不是数值错误。同一核对也确认了六顶点锐值表与 (H) 的阈值 $0.075$（$r=0.0749$ 时 $\mu_0^2-\mu_1^2-\mu_2^2=+1.6\times10^{-4}$，$r=0.0751$ 时 $-1.6\times10^{-4}$）。
