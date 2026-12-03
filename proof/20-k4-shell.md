# 20. $(T3)_{K\ge4}$：壳层的正确形状、径向指数 $\Lambda$、与显式的 $\varepsilon_1(\mu)$

> 本文件只回答一件事：**17.8-I 的引擎能否推到 $|A|=K\ge4$。** 结论是：能，但引擎不是 reviewer-r18 判词里设想的那一个。
>
> **三句话结论。**
> **(1)** 17.8-I 的第 (1) 步（标量 $\dot\varepsilon=-\varepsilon g$ 盒内一致正）在**任意 $K\ge3$** 上都成立，而且**不需要任何 $(K-2)$ 维几何**：$g(0,y)=\Lambda(y)$ 是**径向**指数（定理 17.2 的 $\Lambda$），它对 $y$ 有一个**闭式下界**，与 $\tilde\lambda$ 无关。于是"壳内一致双曲"这个要求可以被**一个标量不等式** $\inf g>0$ 替代（定理 20-A）。
> **(2)** 但 $\Lambda$ 在**闭图**上不必为正：$(H)$ 反例是**认证的**（命题 20-C：$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$、$y=(\frac79,\frac2{15},\frac4{45})$ 处 $\Lambda\in[-2.89,-2.86]\times10^{-3}$）。这正是 $(T3)_{K\ge4}$ 唯一真正缺的东西：**不是壳内的双曲性，而是径向的符号**。正确的假设形状因此是 $(\mathrm H_\Lambda)$：$\mu_a>M_\Lambda(\mu)$（一个可计算的 $(K-2)$ 维极大值），它被 $(H4)$ 蕴涵（注 20.3），在 $(H)$ 池上约占 $99\%$（§20.8）。
> **(3)** 速率常数 $4/\Lambda(y^\star)^2$ 需要 $y\to y^\star$。这一条**也证了**：$E$（图上平衡点集）**有限**（引理 20.8，对任意 $\mu$ 成立，无需假设），面平衡点被**横截指数排斥**排除（引理 20.9），配合 $\int\mathrm{Var}<\infty$ 的"跨越计数"（引理 20.10）得 $\omega$-极限是单点 $=y^\star$（定理 20-B）。所以 $(\mathrm H_\Lambda)\Rightarrow(T3)_{K\ge4}$（$(H)$ 自动，引理 B），常数**全部显式**。

---

## 20.0 结论与定位

| 条目 | 内容 | 状态 |
|---|---|---|
| **定理 20-A** | $(\mathrm H_\Lambda)$ $\Rightarrow$ 整片图表 $\{\varepsilon<\varepsilon_1\}$ 是 $e_a$ 的盆地，$\varepsilon_1$ 显式，$\varepsilon$ 严格单调降。任意 $K\ge3$ | **已证**（不需要 $(H)$、不需要 $(H4)$、不需要 $\mathcal L$/LaSalle/横截性） |
| **定理 20-B** | $(\mathrm H_\Lambda)$ 下 $\Rightarrow$ $y\to y^\star$ 且 $1-\pi_a\sim4/(\Lambda(y^\star)^2t^2)$（$(H)$ 自动，引理 B） | **已证**（引理 20.8/20.9/20.10 + 引理 B） |
| **注 20.3** | $(H4)$ $\Rightarrow(\mathrm H_\Lambda)$ $\Rightarrow(T3)_{K\ge4}$（含速率），$\varepsilon_1$ 显式 | **已证**（Hölder，与引理 17.8-E 同一对指数） |
| **命题 20-C** | $(H)$ **不**够：$\Lambda$ 可在图上为负（认证点），故 $\varepsilon$ **非单调**，17.8-I 的第 (1)(2) 步**结构性失效** | **已证 + [C]** |
| **命题 20-D** | $(H)$ 下盆地与速率的**结论**仍成立（数值），缺的引理是 (E)：$\{\Lambda\le0\}$ 上无"捕获集" | **未证**，本文件给出精确化归 |
| 路线 (a) | "$\mathcal L$ 的 Hessian 在闭图上一致负定" | **假**（注 20.5）：切向 Hessian 在 $y^\star$ 处**正定**，且"正定 $\iff$ (T1)"是恒等价的 |
| 路线 (b) | LaSalle 单独 | **不足**：LaSalle 只给 $\omega\subset E$，而 $K\ge4$ 时 $|E|=7,15,\dots$（引理 20.8） |
| 路线 (c) | $\mathcal L$ 的凸/凹性 | **只有局部**：$\ell_b''=\frac{\mu_a}{2}-\frac{\mu_b}{4\sqrt{y_b}}$ 在 $y_b<(\mu_b/(2\mu_a))^2$ 变号 |

所有数值来自 `experiments/r27_k4.py`（§20.8 有汇总表）。**本文件不改 `report.md`、`proof/17` 与任何已有脚本。**

---

## 20.1 图表、壳层、以及"壳内一致双曲"的准确命题

### 20.1.1 坐标与两条精确恒等式

沿用 §17.1–17.2 与 §17.8.7 的记号：one-hot 族 $r_q=\sigma_qe_q$，顶点 $e_a$（$a=0$），$B=\{1,\dots,m\}$，$m:=K-1=|A|-1$，图表坐标

$$
\pi_a=1-\varepsilon,\qquad \pi_b=\varepsilon y_b\ (b\in B),\qquad \varepsilon=1-\pi_a\in(0,1),\quad y\in\overline{\Delta_{K-2}}:=\{y\ge0,\textstyle\sum_b y_b=1\}.
$$

原流是 $\dot\pi_c=\pi_c(\pi_c\Phi_c-\langle\pi^2,\Phi\rangle)$、$\Phi_c=\kappa_G\bigl[\mu_c/\sqrt{\pi_c(1-\pi_c)}-S\bigr]$、$S=\sum_q\mu_q\sqrt{\pi_q/(1-\pi_q)}$（命题 17.1）。取**图表时间** $\tau$：$\mathrm d\tau=\mathrm dt/\sqrt\varepsilon$。记

$$
\hat\Phi_b:=\sqrt\varepsilon\,\Phi_b,\qquad \hat\Phi_a:=\Phi_a/\sqrt\varepsilon ,\qquad
U_b:=\sqrt{\frac{y_b}{1-\varepsilon y_b}},\qquad T:=\sum_{c}\mu_cU_c,\qquad S_2:=\sum_c y_c^2,
$$

（**注意**：$\hat\Phi_b$ 自身在 $y_b\to0$ 时以 $y_b^{-1/2}$ 发散，真正有界的是 $y_b\hat\Phi_b=\kappa_G\bigl[\mu_b\sqrt{y_b/(1-\varepsilon y_b)}-\mu_ay_b\sqrt{1-\varepsilon}-\varepsilon y_bT\bigr]$ 与 $\hat\Phi_a$；所以 (20.1) 的右端在闭盒上 $C^0$（Hölder-$\frac12$），这正是 $G_b$ 有界、$|\dot y_\tau|\le C_G$ 的来源。$y_b\hat\Phi_b$ 是 17.8-I 里 $s\Phi_1,s\Phi_2$ 两行的 $K$-维版本。）

**引理 20.0（两条恒等式；本文件全部计算的起点）** 在图表上逐点有

$$
\boxed{\ \frac{\mathrm d y_b}{\mathrm d\tau}=y_b\,G_b\ ,\qquad
\frac{\mathrm d\varepsilon}{\mathrm d\tau}=-\varepsilon\,g\ }\tag{20.1}
$$

其中

$$
G_b=y_b\hat\Phi_b-\pi_a^2\hat\Phi_a-\varepsilon\sum_c y_c^2\hat\Phi_c+g,
\qquad
\hat\Phi_b=\kappa_G\Bigl[\frac{\mu_b}{\sqrt{y_b(1-\varepsilon y_b)}}-\mu_a\sqrt{1-\varepsilon}-\varepsilon T\Bigr],\tag{20.2}
$$

$$
\hat\Phi_a=\kappa_G\Bigl[\frac{\mu_a}{\sqrt{1-\varepsilon}}-T\Bigr],
\qquad
\boxed{\ g=\kappa_G\Bigl[\pi_a^2A_0-(1-\varepsilon)\Bigl(\sum_b\mu_by_bU_b-\bigl(\mu_a\sqrt{1-\varepsilon}+\varepsilon T\bigr)S_2\Bigr)\Bigr]\ }\tag{20.3}
$$

且**恒有** $\sum_b y_bG_b\equiv0$（图表流保 $\sum y_b=1$）、$g$ 与 (20.3) 由 $\dot\varepsilon=-\varepsilon^{3/2}g$ **定义**。极限

$$
G_b(0,y)=\kappa_G\bigl(\tilde\lambda(y)-w_b(y)\bigr),\qquad g(0,y)=\Lambda(y),\tag{20.4}
$$

$w_b=\mu_ay_b-\mu_b\sqrt{y_b}$、$\tilde\lambda=\sum_b y_bw_b$、$\Lambda(y)=\kappa_G\bigl[\mu_a(1+S_2)-\sum_c\mu_c\sqrt{y_c}(1+y_c)\bigr]$（定理 17.2 的**径向**指数）。

**证明**（(20.3) 的代数；这是 §17.8.7 引理 17.8-I2 的 $K$-维版本，$K=3$ 时逐字退回该引理）

$(\mathrm i)$ 对 $c=a$：$\frac{\mu_a}{\sqrt{\pi_a(1-\pi_a)}}-\mu_a\sqrt{\frac{\pi_a}{1-\pi_a}}=\mu_a\sqrt{\frac{1-\pi_a}{\pi_a}}=\mu_a\sqrt{\varepsilon/(1-\varepsilon)}$，故 $\hat\Phi_a=\Phi_a/\sqrt\varepsilon=\kappa_G[\mu_a/\sqrt{1-\varepsilon}-T]$ ✓。

$(\mathrm{ii})$ 对 $c=b$：$\sqrt{\pi_b(1-\pi_b)}=\sqrt\varepsilon\sqrt{y_b(1-\varepsilon y_b)}$，$S=\varepsilon^{-1/2}\bigl[\mu_a\sqrt{1-\varepsilon}+\varepsilon T\bigr]$，故 $\hat\Phi_b$ 如 (20.2) ✓。

$(\mathrm{iii})$ 图表变换：$\dot y_b=\dot\pi_b/\varepsilon-\pi_b\dot\varepsilon/\varepsilon^2=y_b(\pi_b\Phi_b-P)+y_b\sqrt\varepsilon g$，$P:=\langle\pi^2,\Phi\rangle$；除以 $\sqrt\varepsilon$ 并用 $\pi_b\Phi_b/\sqrt\varepsilon=y_b\hat\Phi_b$、$P/\sqrt\varepsilon=\pi_a^2\hat\Phi_a+\varepsilon\sum_c y_c^2\hat\Phi_c$（注意 $\sum_c\pi_c^2\Phi_c=\varepsilon^{3/2}\sum_c y_c^2\hat\Phi_c$，故 $P/\sqrt\varepsilon=\pi_a^2\hat\Phi_a+\varepsilon\sum_c y_c^2\hat\Phi_c$）即得 (20.1)–(20.2) ✓。

$(\mathrm{iv})$ $\dot\varepsilon=\sum_b\dot\pi_b=A-\varepsilon P$，$A=\sum_b\pi_b^2\Phi_b=\varepsilon^{3/2}\sum_b y_b^2\hat\Phi_b$，代入 (20.2) 并除以 $-\varepsilon^{3/2}$ 即得 (20.3)；$\varepsilon=0$ 处 $U_b=\sqrt{y_b}$ 给出 $g(0,y)=\kappa_G[\mu_a-T_0-\sum_b\mu_by_b^{3/2}+\mu_aS_2]=\Lambda(y)$ ✓（$T_0=\sum_c\mu_c\sqrt{y_c}$）。

$(\mathrm v)$ $\sum_b y_bG_b=0$ 无需代数：它等价于 $\sum_b\pi_b=\varepsilon$ 的两边求导。$\square$

**核验（`r27_k4.py` §S0）** (20.3) 与"按定义算 $\dot\pi$ 再取 $-\dot\varepsilon/\varepsilon^{3/2}$"在 $50$ 位精度下逐点一致（$K=3$，$5\times5$ 网格，最大相对偏差 $4.0\times10^{-51}$）；$g(0,y)=\Lambda(y)$ 对 $K=3,4$ 用 sympy **精确**化简为 $0$；$K=3$ 的 (20.3) 与 `r25_t3_cert.py` 的 8 项形式一致（后者已由 review-r18 逐位复现）。

### 20.1.2 壳层的准确形状（$K\ge4$）

17.8-I 的"壳"是 $\{|\Phi|\lesssim M_\Theta\varepsilon/\kappa_G\}$，其中 $\Phi=w_1-w_2$ 且 $\mathrm{Var}_y(w)=y(1-y)\Phi^2$。$K\ge4$ 的正确推广是把 $\Phi^2$ 换成**方差**：

$$
\mathcal W(y):=\mathrm{Var}_y(w)=\sum_{b}y_b\bigl(w_b-\tilde\lambda(y)\bigr)^2\ \ge0,\qquad
\mathcal W(y)=0\iff y\in E:=\{\text{图上平衡点}\}.\tag{20.5}
$$

**引理 20.1（壳就是不变量可能藏身的地方；准确形状）** 沿图表流

$$
\frac{\mathrm d\mathcal L}{\mathrm d\tau}=-\frac{\kappa_G}{2}\,\mathcal W(y)+R,\qquad |R|\le C_\varepsilon\,\varepsilon ,\tag{20.6}
$$

$C_\varepsilon<\infty$ 可计算（$\varepsilon\le\frac12$；与引理 20.6 同一套有理化，粗界 $C_\varepsilon\le\frac12C_G$：$|w_b|\le\mu_a+\mu_b\le1$、$\sum_b y_b=1$、$|G_b-G_b^{(0)}|\le C_G\varepsilon$，$C_G$ 由 $y_b\hat\Phi_b$ 的 $O(\varepsilon)$ 展开给出）。**$C_\varepsilon$ 的数值不进入本文件任何常数**，只用于 $\int\mathcal W<\infty$ 的有限性。故 $\{\frac{\mathrm d\mathcal L}{\mathrm d\tau}>0\}\subseteq\mathcal S_\varepsilon$：**壳**（下式）是 $\dot{\mathcal L}$ 变正的**必要条件**，也是 17.8-I 里那个 $O(\varepsilon)$ 薄层的 $K$-维推广

$$
\mathcal S_\varepsilon:=\Bigl\{y\in\overline{\Delta_{K-2}}:\ \mathcal W(y)\le\frac{2C_\varepsilon}{\kappa_G}\,\varepsilon\Bigr\}.\tag{20.7}
$$

**$\mathcal S_\varepsilon$ 的几何（必须在正文写准）** $\mathcal S_\varepsilon$ 不是"$(K-2)$ 维闭合曲面"，而是**有限个平衡点的各向异性邻域之并**：

* 在**内点**平衡点 $q$ 附近 $\mathcal W\asymp\mathrm{dist}(y,q)^2$（$\mathcal W$ 是非负光滑函数、零点集恰为 $E$），故 $\mathcal S_\varepsilon$ 是半径 $O(\sqrt\varepsilon)$ 的邻域；若 $\mathcal W$ 在 $q$ 的某方向高阶退化，则该方向更胖；
* 在**面**平衡点 $q$（$S=\operatorname{supp}q\ne B$）附近，$w_b\to0$，$\mathcal W\ge y_b\tilde\lambda^2$，故**法向**厚 $O(\varepsilon)$、切向 $O(\sqrt\varepsilon)$；这就是 17.8-I 里"$O(\varepsilon)$ 薄层"的真正来源。
* 另有一层 $y_b\lesssim\varepsilon$ 的**面层**（$\hat\Phi_b$ 的系数在那里退化），对应 17.8-I 的"$y$ 小时"估计。$\square$

**关键观察（本文件与 review-r18 判词的分歧点）** reviewer 的担心是"小振幅不变集住在壳里"。**在图表坐标里这不可能**，理由与 $\mathcal L$ 完全无关：$\varepsilon$ 是壳的**半径坐标**，而 (20.1) 的第二式说明 $\varepsilon$ 的单调性只由**标量** $g$ 决定。**准确的一句话**：若 $g>0$ 于盒，则 $\varepsilon$ 沿每条轨道严格递减，于是盒内**任何紧不变集** $\Omega$ 都必须满足 $\varepsilon\equiv$ 常数于 $\Omega$——不可能，故**盒内没有不变集**（轨道以一致速率穿壳，$\tau$-时间有限）。所以需要的不是"壳内一致双曲"，而是：

> **命题 (P1)［标量径向正性］** $\exists\varepsilon_1>0,\,g_0>0$：$g(\varepsilon,y)\ge g_0$ 于 $\{0<\varepsilon\le\varepsilon_1\}\times\overline{\Delta_{K-2}}$。

**(P1) 是充分的（定理 20-A），而且它与 $(K-2)$ 维的 Hessian / 横截性条件无关**：后者既不蕴涵 (P1)（命题 20-C 的池子所有 $(K-2)$ 维结构都正常，唯独 $\Lambda$ 变号），也不必要（(P1) 只用标量）。

**命题 (P2)［$\omega$-极限单点］** 图表流的 $\omega$-极限集是单点。——这是**速率**常数所需要的唯一额外东西；本文件把它归到 (i) $E$ 有限（引理 20.8，已证），(ii) 面平衡点的横截指数排斥（引理 20.9，已证），(iii) 跨越计数（引理 20.10，已证）。

**为什么 (P2) 不能由 17.8-C/17.8-G 直接给出**：17.8-G 是 $\varepsilon=0$ **层**上的全局定理，它给 $\omega\subset E$；$K=3$ 时 $E$ 在内部只有 $y^\star$、在边界只有两个角点（一维，两行就能排除），而 $K\ge4$ 时 $|E|=7,15,511,\dots$（引理 20.8、`r23_eq_pos.py`），必须逐个排除——这就是 (ii)(iii) 的内容。

---

## 20.2 关键引理：$g(0,y)=\Lambda(y)$，**不是** $\tilde\lambda$

> 这一节是全文唯一的新数学观察。§17.8.6 的 (T2b) 要求"$\tilde\lambda\ge\lambda_0>0$ 于整张闭图"，并因为"$(H)$ 下为假（注 17.8-G2）"而退到 $(H4)$。**但 $(T2b)$ 控制的是错误的量。** (20.6) 与 (20.1) 说明：决定 $\varepsilon$ 是否衰减的是 $g$，而 $g(0,y)=\Lambda(y)$。$\tilde\lambda$ 是**平衡点/横截**方向的量（$\Lambda(q)=\kappa_G(|S|+1)\tilde\lambda(q)$，见下），$\Lambda$ 才是**径向**的量。两者在闭图上的符号可以不同。

**引理 20.2（$\Lambda$ 的包络）** 记

$$
R(y):=\frac{\sum_c\mu_c\sqrt{y_c}(1+y_c)}{1+\sum_c y_c^2},\qquad
M_\Lambda(\mu):=\max_{y\in\overline{\Delta_{K-2}}}R(y).\tag{20.8}
$$

则 $\Lambda(y)=\kappa_G\bigl(1+S_2\bigr)\bigl(\mu_a-R(y)\bigr)$。**若 $\mu_a\ge M_\Lambda$（即 $(H_\Lambda)$）**，则于整张闭图

$$
\boxed{\ \Lambda(y)\ \ge\ \kappa_G\Bigl(1+\frac1m\Bigr)\bigl(\mu_a-M_\Lambda\bigr)\ =:\ \Lambda_0^{(M)}\ }\tag{20.9}
$$

（用 $S_2\ge\frac1m$）。于是

$$
(\mathrm H_\Lambda):\quad \mu_a>M_\Lambda(\mu)\qquad\Longleftrightarrow\qquad \Lambda>0\ \text{于闭图}\ \overline{\Delta_{K-2}} .\tag{20.10}
$$

**证明** $\Lambda/\kappa_G=\mu_a(1+S_2)-\sum_c\mu_c\sqrt{y_c}(1+y_c)=(1+S_2)(\mu_a-R)$ ✓；$R\le M_\Lambda$；$1+S_2\ge1+\frac1m$（幂平均）✓。反方向：$R$ 在紧集上取到最大值，故 $\Lambda>0$ 于闭图 $\Rightarrow M_\Lambda\le\mu_a$，严格性由 $\Lambda>0$ 的严格性给出。$\square$

**注 20.2a（为什么这不是 (T2b) 的重命名）** 三条互不相同的量：

* $\tilde\lambda(y)=\sum_b y_bw_b$：**未加权**平均，决定平衡点与 $\Lambda(q)$；$(T2b)$ 要求它在闭图上一致正——$(H)$ 下**假**（注 17.8-G2 的反例就是本文件命题 20-C 的池子）。
* $\Lambda(y)=\kappa_G\langle y(1+y),h\rangle$：**径向**指数，$=g(0,y)$；它的正性由 (20.9) 给，且**只需 $M_\Lambda<\mu_a$**。
* $g(\varepsilon,y)$：$\varepsilon$ 的真实衰减率，(20.3)。

$K=3$ 的见证池 $\mu=(\frac12,\frac3{10},\frac15)$ 上三者都正，所以 17.8-I 没有暴露这个区别；$K\ge4$ 上 $\tilde\lambda$ 与 $\Lambda$ 的符号可以不同。**这也是为什么 $(H4)$ 看起来"必要"：它其实是在为 $\tilde\lambda$ 付钱，而定理只需要 $\Lambda$。**（数值对照：$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$ 上 $\min\tilde\lambda=-0.0131$（注 17.8-G2 的值；我的 $2\times10^5$ 点扫描给 $-0.011865$）、$\min\Lambda=-0.0029$（命题 20-C）——$\Lambda$ 的赤字比 $\tilde\lambda$ 小约 $4$ 倍，所以 $(\mathrm H_\Lambda)$ 的可用范围比 $(H4)$ 宽得多。）

**注 20.3（$(H4)\Rightarrow(\mathrm H_\Lambda)$；$(H4)$ 仍是一个充分条件）** 对 $\Lambda$ 的分子用与引理 17.8-E **同一对** Hölder 指数 $(4,\frac43)$：

$$
\sum_c\mu_c\sqrt{y_c}(1+y_c)\le\|\mu_{-a}\|_4\Bigl(\sum_c y_c^{2/3}(1+y_c)^{4/3}\Bigr)^{3/4},
$$

于是 $R(y)\le\|\mu_{-a}\|_4\,\Psi(y)$、$\Psi(y):=\dfrac{\bigl(\sum_c y_c^{2/3}(1+y_c)^{4/3}\bigr)^{3/4}}{1+S_2}$。**引理 A（$(H4)\Rightarrow(\mathrm H_\Lambda)$，Minkowski 两行）** 记 $\Psi=\|y^{1/2}(1+y)\|_{4/3}/(1+S_2)$。由 Minkowski 于 $L^{4/3}$ 与 Jensen（$t^{2/3}$ 凹，$\sum y_c=1$）：
$$\|y^{1/2}+y^{3/2}\|_{4/3}\le\Bigl(\sum_c y_c^{2/3}\Bigr)^{3/4}+S_2^{3/4}\le m^{1/4}+S_2^{3/4},$$
$$\Psi\le\frac{m^{1/4}+S_2^{3/4}}{1+S_2}\le m^{1/4}\iff S_2^{3/4}\le m^{1/4}S_2\iff S_2\ge\frac1m,$$
最后一步是幂平均 $S_2\ge(\sum y_c)^2/m=1/m$。故 $\sup\Psi=m^{1/4}$ **是定理**（`r27` §S1c 的 $m=2..6$ 扫描只作核对）。故

$$
(H4):\ \mu_a>m^{1/4}\|\mu_{-a}\|_4\quad\Longrightarrow\quad M_\Lambda\le m^{1/4}\|\mu_{-a}\|_4<\mu_a\quad\Longrightarrow\quad(\mathrm H_\Lambda).\tag{20.11}
$$

**注 20.4（无计算的显式充分条件）** 由 Cauchy–Schwarz 与 $S_3\le S_2^{3/2}$（Lyapunov 插值）：

$$
R(y)\le\|\mu_{-a}\|_2\,\frac{\sqrt{1+2S_2+S_3}}{1+S_2}\le\|\mu_{-a}\|_2\,g(S_2),\qquad g(S):=\frac{\sqrt{1+2S+S^{3/2}}}{1+S},
$$

而 $g(S)\le\sqrt{1.05}$：等价于 $h(S):=0.05+0.1S+1.05S^2-S^{3/2}\ge0$ 于 $[0,1]$，$h'=0$ 给 $2.1t^2-1.5t+0.1=0$（$t=\sqrt S$），$t\in\{0.0744,0.6399\}$，极小点 $S=0.4095$ 处 $h=+0.0050>0$，端点 $h(0)=0.05$、$h(1)=0.2$ ✓。故

$$
\mu_a>1.02470\,\|\mu_{-a}\|_2\quad\Longrightarrow\quad(\mathrm H_\Lambda),\qquad
\Lambda_0\ge\kappa_G\frac{K}{K-1}\bigl(\mu_a-1.02470\|\mu_{-a}\|_2\bigr).\tag{20.12}
$$

(20.12) 只比 $(H)$ 贵 $2.47\%$，且**不需要任何计算**；$(H4)$ 与 (20.10) 是更宽的判据（前者贵 $m^{1/4}\frac{\|\mu\|_4}{\|\mu\|_2}$ 倍）。

**注 20.5（路线 (a) 的裁决）** 题面建议"$\mathcal L$ 在闭图上除 $y^\star$ 外无退化临界点、且 Hessian 一致负定"。**这是假的，而且差一个符号**：$\mathcal L=\sum_b\ell_b(y_b)$、$\ell_b''(y)=\frac{\mu_a}{2}-\frac{\mu_b}{4\sqrt y}$，在 $y^\star$ 处**切向 Hessian 正定**（统一归一化下 $H_{\tan}\in[0.1088,\,0.1821]$，`r27` §S3），这与 $\mathcal L$ 在 $y^\star$ 取**极小**、从而成为 Lyapunov 函数一致。而且这个等价是**恒等式级**的：

$$
D\varphi(y^\star)\big|_{\tan}=\;-\kappa_G\,\mathrm{diag}(y^\star)^{1/2}\,H_{\tan}\,\mathrm{diag}(y^\star)^{1/2}
\quad\Longrightarrow\quad
\Bigl[\mathrm{Re}\,\sigma\bigl(D\varphi(y^\star)|_{\tan}\bigr)<0\Bigr]\iff\bigl[H_{\tan}>0\bigr],
$$

（用 $D\varphi=-\kappa_G\mathrm{diag}(y)(H-\mathbf 1\nabla\tilde\lambda^{\!\top})$、$\mathbf 1^{\top}v=0$ 杀秩一项）。所以"(a) 的负定性"其实就是 **(T1)**，二者不是两条路线。$\ell_b''$ 在 $y_b<(\mu_b/(2\mu_a))^2$ 变号，所以 $\mathcal L$ 在整张闭图上既非凸也非凹（路线 (c) 只有局部意义）。

---

## 20.3 $M_\Theta$ 与 $\varepsilon_1(\mu)$ 的显式公式

> **常数口径（投稿前定稿）**：$M_\Lambda$ 目前是数值极大值；若要求"常数全证书"，把 $\Lambda_0$ 换成 (20.12) 的**显式下界** $\Lambda_0\ge\kappa_G\frac{K}{K-1}(\mu_a-1.02470\|\mu_{-a}\|_2)$ 即可，**完全不依赖计算**（只贵 $2.47\%$）。$M_\Lambda$ 的区间分支定界是可选加固，不阻塞定理。

**引理 20.6（$g$ 对 $\varepsilon$ 的 Lipschitz 界）** 设 $\varepsilon\le\frac12$。则于闭图

$$
\bigl|g(\varepsilon,y)-g(0,y)\bigr|\ \le\ M_\Theta\,\varepsilon,\qquad
\boxed{\ M_\Theta:=\kappa_G\bigl[3.5\,\mu_a+10.5\,\|\mu_{-a}\|_1\bigr]\ }\tag{20.13}
$$

（$\|\mu_{-a}\|_1=\sum_{b\ne a}\mu_b=1-\mu_a$）。**证明** 把 (20.3) 与 $g(0,y)$ 之差拆成三项（记 $g^\ast=g/\kappa_G$、$T_0=\sum_c\mu_c\sqrt{y_c}$、$B_0=\sum_b\mu_by_b^{3/2}-\mu_aS_2$）：

$$
g^\ast-g^\ast(0)=\underbrace{\bigl[(1-\varepsilon)^{3/2}-1\bigr]\mu_a}_{T_1}
-\underbrace{\bigl[(1-\varepsilon)^2T-T_0\bigr]}_{T_2}
-\underbrace{\bigl[(1-\varepsilon)B-B_0\bigr]}_{T_3},
$$

逐项用三条初等事实：$|(1-\varepsilon)^{3/2}-1|\le\frac32\varepsilon$；两条有理化恒等式 $\frac{1}{\sqrt{1-u}}-1=\frac{u}{\sqrt{1-u}(1+\sqrt{1-u})}$、$\sqrt{1-\varepsilon}-1=-\frac{\varepsilon}{1+\sqrt{1-\varepsilon}}$；以及 $\varepsilon\le\frac12$ 下 $\sqrt{1-\varepsilon y_b}\ge\frac1{\sqrt2}$。得

$$
|T_1|\le\tfrac32\mu_a\varepsilon,\quad
|T_2|\le\varepsilon(2+2\sqrt2)\|\mu_{-a}\|_1,\quad
|T_3|\le\varepsilon\bigl[(\|\mu_{-a}\|_1+\mu_a)+(2+\sqrt2)\|\mu_{-a}\|_1+\mu_a\bigr],
$$

三项相加：$\mu_a$ 的系数 $=1.5+1+1=3.5$，$\|\mu_{-a}\|_1$ 的系数 $=(2+2\sqrt2)+(1+2+\sqrt2)=5+3\sqrt2=9.243$。**为留余量把常数取成 $10.5$**（(20.13) 与脚本用的是同一个数）：$M_\Theta\le\kappa_G[3.5\mu_a+10.5\|\mu_{-a}\|_1]$ ✓。$\square$

**注 20.6a（松紧）** (20.13) 是**保守**的：$K=3$ 见证池的数值上确界是 $0.581$（`r27` §S2），比 $4.667$ 小 $8$ 倍。$M_\Theta$ 的改进与 `r25` §3 对 $M_\Theta^{(\Theta)}$ 的做法**逐字相同**（同一个无相消形式、同一套有理区间盒），只是盒子多 $(K-2)$ 维。**（注：这里的 $M_\Theta$ 与 17.8-I1 的 $M_\Theta$ 不是同一个量：后者界的是 $\Theta=s\Psi$ 的展开，前者界的是 $g$ 的展开。$K=3$ 时前者约为后者的 $5$ 倍。）**

**定义 20.7（$\varepsilon_1(\mu)$）**

$$
\boxed{\ \Lambda_0^{(a)}:=\kappa_G\frac{K}{K-1}\bigl(\mu_a-\sqrt{1.05}\,\|\mu_{-a}\|_2\bigr),\qquad
M_\Theta:=\kappa_G\bigl[3.5\mu_a+10.5\|\mu_{-a}\|_1\bigr],\qquad
\varepsilon_1:=\min\Bigl\{\frac12,\ \frac{\Lambda_0^{(a)}}{2M_\Theta}\Bigr\},\qquad
g_0:=\frac{\Lambda_0^{(a)}}{2}.\ }\tag{20.14}

（$\sqrt{1.05}=1.02470\ldots$：这是**解析**常数，来源是注 20.4 的多项式正性——$g(S)\le\sqrt{1.05}\iff h(S):=0.05+0.1S+1.05S^2-S^{3/2}\ge0$ 于 $S\in[0,1]$，而 $h$ 的临界点是 $2.1t^2-1.5t+0.1=0$（$t=\sqrt S$）的两个根，逐点验号即可，无任何数值扫描。**定理的常数不使用 $M_\Lambda$**；$M_\Lambda$（数值极大值，$K=3$ 上 $0.361747$ 等）只是对照，说明 $\sqrt{1.05}\|\mu_{-a}\|_2$ 离真极大值有多近。）
$$

**计算配方**：$M_\Lambda$ 是 $(K-2)$ 维光滑紧集上的一个极大值（$R$ 无奇点：$\sqrt{}$ 与多项式，闭单纯形上连续），可用**区间分支定界**认证（$K=4$ 时 $3$ 维、$K=5$ 时 $4$ 维）；若不想做，就用 (20.11) 或 (20.12) 的显式上界。二者都只依赖 $\mu$，与 $\sigma$、与初值无关。

---

## 20.4 定理 20-A：$(T3)_{K\ge4}$ 的**盆地**部分（任意 $K\ge3$，只需 $(\mathrm H_\Lambda)$）

**定理 20-A** 设 $|A|=K\ge3$、one-hot 族、$\mu\in\Delta^\circ_{K-1}$，且 $(\mathrm H_\Lambda)$ 成立（例如 $(H4)$，或 $\mu_a>1.02470\|\mu_{-a}\|_2$）。取 (20.14) 的 $\Lambda_0,M_\Theta,\varepsilon_1,g_0>0$。则对**任意** $\pi(0)\in\operatorname{int}\Delta_{K-1}$ 满足 $\varepsilon_0:=1-\pi_a(0)<\varepsilon_1$：

**(i)** $\tau\mapsto\varepsilon(\tau)$ 严格递减，且 $\dfrac{\mathrm d\varepsilon}{\mathrm d\tau}\le-g_0\varepsilon$，$\dfrac{\mathrm d\varepsilon}{\mathrm dt}\le-g_0\varepsilon^{3/2}$；

**(ii)** $\pi(t)\to e_a$，且

$$
\varepsilon(t)\ \le\ \Bigl(\varepsilon_0^{-1/2}+\frac{g_0}{2}\,t\Bigr)^{-2}\qquad(t\ge0);\tag{20.15}
$$

**(iii)** $\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau}$，$\displaystyle\int_0^\infty\varepsilon\,\mathrm d\tau\le\frac{\varepsilon_0}{g_0}<\infty$，且 $\tau(t)=\int_0^t\mathrm ds/\sqrt{\varepsilon(s)}\to\infty$；

**(iv)** 双侧幂律：$\dfrac{g_0}{2}\le\liminf\limits_{t\to\infty}\dfrac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}\le\limsup\limits_{t\to\infty}\dfrac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}\le\dfrac{G_{\max}}{2}$，其中 $G_{\max}\le2\kappa_G\mu_a+M_\Theta\varepsilon_1$ 显式；故 $\varepsilon(t)=\Theta(t^{-2})$ **无条件**。

**证明** (i) 由 (20.9)、(20.13)：$\varepsilon\le\varepsilon_1\le\Lambda_0/(2M_\Theta)$ 时 $g(\varepsilon,y)\ge\Lambda_0-M_\Theta\varepsilon\ge\Lambda_0/2=g_0$。又 $\dot\varepsilon=-\varepsilon^{3/2}g\le0$，故盒 $\{\varepsilon\le\varepsilon_1\}$ **正不变**（$y$ 自动留在 $\overline{\Delta_{K-2}}$），于是 (i) 在整条轨道上成立 ✓。

(ii) $\dfrac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}=\dfrac{g}{2}\ge\dfrac{g_0}{2}$ 积分即 (20.15)；$\varepsilon\to0\iff\pi\to e_a$ ✓。

(iii) (20.1) 第二式与 $g\ge g_0$ ✓；$\int_0^t\mathrm ds/\sqrt{\varepsilon(s)}\ge\int_0^t\bigl(\varepsilon_0^{-1/2}+\frac{g_0}{2}s\bigr)\mathrm ds\to\infty$ ✓。

(iv) 上界：$\Lambda\le2\kappa_G\mu_a$（丢掉负项）与 (20.13) ✓。$\square$

**注 20.A1（定理 20-A 与 17.8-I 的关系，必须写准）**

1. **不覆盖 17.8-I 的数值**：$\varepsilon_1=0.0140$（$K=3$ 见证池）$\ll0.366$，因为 (20.13) 的 $M_\Theta$ 松了 $6$ 倍、而 17.8-I 用了 $(H4)$ 之外的 $\inf|\Phi|$ 技巧把 $\varepsilon_1$ 提到盒边界。**定理 20-A 的价值不是常数，而是 $K$**：它第一次把"整片图表是盆地"从 $K=3$ 推到**任意 $K\ge3$**。
2. **它比 17.8-I 短**：不需要 $\mathcal L$、不需要 LaSalle、不需要 $\int y(1-y)\Phi^2<\infty$、不需要一维横截。17.8-I 的第 (2)(3) 步在 $K=3$ 里其实**只服务速率**（见定理 20-B），盆地只要 (i)。
3. **它解释了 reviewer 的"壳"担心**：壳里 $\varepsilon$ 一致衰减，(20.15) 是显式的穿壳时间；**壳里没有不变集**。

---

## 20.5 定理 20-B：$\omega$-极限、$y\to y^\star$、与速率常数

> 这一节把 (P2) 证掉。三个引理都是新的（$\S17.8.6$ 的 (T3) 只有一句"未证"）。

**引理 20.8（$E$ 有限；对任意 $\mu\in\Delta^\circ$，无需任何假设）** 图表流在 $\overline{\Delta_{K-2}}$ 上的平衡点集 $E$ 是**有限集**。

**证明** 按支撑分层。固定 $S\subseteq B$、$|S|=k$，令 $u_b=\sqrt{y_b}>0$（$b\in S$）、$\sum_{b\in S}u_b^2=1$。平衡条件（命题 17.3）是"存在 $\lambda$ 使 $\mu_au_b^2-\mu_bu_b=\lambda$ 对一切 $b\in S$"，即 $u_b=u_{\sigma_b}(\lambda)=\dfrac{\mu_b+\sigma_b\sqrt{\mu_b^2+4\mu_a\lambda}}{2\mu_a}$、$\sigma\in\{\pm1\}^S$。给定符号型 $\sigma$，$u_b$ 被 $\lambda$ **唯一**确定，相容条件是一个**纯量**方程

$$
G_\sigma(\lambda):=\sum_{b\in S}u_{\sigma_b}(\lambda)^2-1=0 .\tag{20.16}
$$

$G_\sigma$ 在容许区间（$u_{\sigma_b}>0$）上实解析。**它不恒为 $0$**：把 $\mu$ 值分组，非多项式部分只有 $\sum_{b}\sigma_b\mu_b\sqrt{\mu_b^2+4\mu_a\lambda}$；若某组系数 $\sum_{b:\mu_b=M}\sigma_b\ne0$，则该项是 $\sqrt{M^2+4\mu_a\lambda}$ 的非平凡组合，而这些函数对**互不相同**的 $M$ 线性无关（$\lambda\to-M^2/(4\mu_a)$ 处只有对应项有分支点）；若所有组系数为 $0$，则 $G_\sigma$ 是 $\lambda$ 的**仿射**函数、斜率 $\frac{k}{\mu_a}\ne0$，至多一根。于是 $G_\sigma\not\equiv0$，其零点集离散，在紧的容许区间内**有限**（聚点会迫使 $G_\sigma\equiv0$；区间端点对应 $u_b=0$ 或 $\sqrt{}$ 的分支点，前者属更小的层；在后一情形用 Puiseux 展开 $G_\sigma=A+B\sqrt{\lambda-\lambda_0}+\cdots$，零点在 $\sqrt{\lambda-\lambda_0}$ 上孤立）。$S$ 与 $\sigma$ 只有有限多个，故 $|E|<\infty$ ✓。$\square$

**核验** `r27` §S4 用 (20.16) 逐层枚举：$|E|=3$（$K=3$）、$7$（$K=4$）、$15$（$K=5$），与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）。**这些计数是池特定的，不是定理**：$\mu$ 均匀时 $|E|=\mathbf{10}$、有 $4$ 个内点平衡点、全部 $\Lambda\le0$；引理 20.8 只断言**有限性**，"每层一个"不能当结论。**这些计数是池特定的，不是定理**：$\Lambda_{\min}$ 列的池上恰为 $3/7/15$；取 $\mu$ 均匀（$(H)$ 失败）时 $|E|=\mathbf{10}$、有 $4$ 个内点平衡点、全部 $\Lambda\le0$。引理 20.8 只断言**有限性**；"每层一个"（$|E|=2^{K-1}-1$）不能当结论写一致。

**引理 20.9（面平衡点不能是极限：横截指数排斥）** 设 $q\in E$、$S_q=\operatorname{supp}q\ne B$、$b\in B\setminus S_q$。则 $G_b(q,0)=\kappa_G\tilde\lambda(q)>0$（$(H)$ 下由引理 17.8-G0；或由 $(\mathrm H_\Lambda)$ + $\Lambda(q)=\kappa_G(|S_q|+1)\tilde\lambda(q)>0$，见引理 20.11）。故存在 $\rho>0$、$\varepsilon_2>0$ 使 $G_b\ge\frac{\kappa_G\tilde\lambda(q)}{2}>0$ 于 $B(q,\rho)\times[0,\varepsilon_2]$。**若某条轨道满足 $y(\tau)\to q$，则 $\frac{\mathrm d}{\mathrm d\tau}\log y_b\ge\frac{\kappa_G\tilde\lambda(q)}{2}$ 于最终段，故 $\log y_b\to+\infty$，与 $y_b\le1$ 矛盾。** 所以面平衡点不是 $\omega$-极限点 ✓。$\square$

（这里用到 $w_b(q)=\mu_aq_b-\mu_b\sqrt{q_b}=0$（$q_b=0$），故 $G_b(q,0)=\kappa_G\tilde\lambda(q)$。$G_b$ 在 $q$ 处连续：$y_b\hat\Phi_b\propto\sqrt{y_b}\to0$。）

**引理 20.10（跨越计数 $\Rightarrow$ $\omega$ 是单点）** 设 (P1) 成立（于是 $\int_0^\infty\varepsilon\,\mathrm d\tau<\infty$，且 $y$ 在闭单纯形内预紧），则

**(a)** $\displaystyle\int_0^\infty\mathcal W(y(\tau))\,\mathrm d\tau<\infty$；

**(b)** 若 $E$ 有限，则 $\omega(y_0)$ 是单点。

**证明** (a) 由 (20.6)：$\dfrac{\kappa_G}{2}\int_0^T\mathcal W\le\mathcal L(0)-\mathcal L(y(T))+C_\varepsilon\int_0^T\varepsilon\le\mathcal L(0)-\mathcal L_{\min}+\dfrac{C_\varepsilon\varepsilon_0}{g_0}<\infty$ ✓（$\mathcal L$ 在闭单纯形上有下界）。

(b) $|\dot y_\tau|\le C_G:=\sup_{\text{盒}}|G|<\infty$（(20.2) 各项有界）。$E$ 有限 $\Rightarrow\delta:=\min\{|q-q'|:q\ne q'\}>0$。取 $\rho=\delta/4$；在紧集 $K_\rho:=\{y:\operatorname{dist}(y,E)\ge\rho\}$ 上 $\mathcal W\ge w_\rho>0$（$\mathcal W^{-1}(0)=E$）。每次从 $B(q,\rho)$ 穿到 $B(q',\rho)$（$q\ne q'$）必须在 $K_\rho$ 内走 $\ge\delta/2$ 的路程、耗时 $\ge\delta/(2C_G)$，故每次贡献 $\ge w_\rho\delta/(2C_G)$ 给 $\int\mathcal W$。由 (a)，穿越**只有有限次**；又 $\operatorname{dist}(y(\tau),E)\to0$（(a)+$\mathcal W$ 一致连续），故最终停在某个 $B(q,\rho)$ 内，于是 $\omega\subseteq E\cap\overline{B(q,\rho)}=\{q\}$ ✓。$\square$

**引理 20.11（平衡点上的 $\Lambda$）** 对任意 $q\in E$：$\Lambda(q)=\kappa_G(|S_q|+1)\tilde\lambda(q)$，其中 $S_q=\operatorname{supp}q$。特别地 $\Lambda(y^\star)=K\kappa_G\tilde\lambda(y^\star)$。

**证明** 平衡给 $w_c=\tilde\lambda$（$c\in S_q$），而 $w_c=y_ch_c/\kappa_G$，故 $h_c=\kappa_G\tilde\lambda/q_c$。于是 $\Lambda(q)=\langle q,h\rangle+\langle q^2,h\rangle=\sum_{c\in S_q}(q_c+q_c^2)\frac{\kappa_G\tilde\lambda}{q_c}=\kappa_G\tilde\lambda\sum_{c\in S_q}(1+q_c)=\kappa_G\tilde\lambda(|S_q|+1)$ ✓（$\sum_{c\in S_q}q_c=1$）。$|S_{y^\star}|=K-1$ ✓。$\square$

**定理 20-B** 设 $|A|=K\ge3$、one-hot 族、$(\mathrm H_\Lambda)$ 成立（**$(H)$ 自动**，引理 B；$(H4)\Rightarrow(\mathrm H_\Lambda)$ 见引理 A），$\varepsilon_0<\varepsilon_1$。则

$$
y(\tau)\longrightarrow y^\star,\qquad
g(\varepsilon(\tau),y(\tau))\longrightarrow\Lambda(y^\star)=K\kappa_G\tilde\lambda(y^\star),\qquad
1-\pi_a(t)=\varepsilon(t)\sim\frac{4}{\Lambda(y^\star)^2\,t^2}\quad(t\to\infty).\tag{20.17}
$$

**证明** 由定理 20-A，$\int\varepsilon\,\mathrm d\tau<\infty$，故引理 20.10 的 (a) 成立且 $\omega\subset E$；(b) 给 $\omega=\{q\}$。若 $q$ 在面上，引理 20.9 矛盾，故 $q$ 是内点平衡点；$(H)$ 下内点平衡点唯一 $=y^\star$（定理 17.8-A）✓。于是 $y\to y^\star$、$\varepsilon\to0$，而 $g-\Lambda\to0$ 一致（(20.13)）⟹ $g\to\Lambda(y^\star)$。最后 $\frac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}=\frac{g}{2}\to\frac{\Lambda(y^\star)}{2}$，由"$f'\to c\Rightarrow f(t)/t\to c$"得 $\varepsilon^{-1/2}(t)\sim\frac{\Lambda(y^\star)}{2}t$，即 (20.17) ✓。$\square$

**注 20.B2（(T1) 双曲性也不需要）** §17.8.6 把 (T1)（$D_yF_{\rm trans}(y^\star)$ 的全部特征值实部 $<0$）列为 $(T3)$ 的传递条件之一。**定理 20-B 完全不用它**：速率只从 $g\to\Lambda(y^\star)$ 来，而 $g\to\Lambda(y^\star)$ 只需要 $y\to y^\star$；$y\to y^\star$ 由引理 20.8–20.10 的"有限平衡点 + 横截排斥 + 跨越计数"给出，**不使用 $y^\star$ 处的任何线性化**。数值上 (T1) 当然成立（§20.8.2），但它不是必要条件。（这与直觉一致：$\omega$-极限是单点这件事与收敛速率无关。）

**注 20.B1（$(H)$ 在定理 20-B 里只做一件事）** 唯一用到 $(H)$ 的地方是"内点平衡点唯一"（定理 17.8-A）。如果不用 $(H)$ 而只假设"内点平衡点唯一"，结论照样成立，只是速率常数换成 $\Lambda(q)$（$q$ = 该唯一内点平衡点）。**这一步现在有证明了。引理 B（$(\mathrm H_\Lambda)\Rightarrow(H)$，一行）** 取 $y_c=\mu_c^2/\|\mu_{-a}\|_2^2$（$c\ne a$）。则 $\sqrt{y_c}=\mu_c/\|\mu_{-a}\|_2$、$S_2=\sum_c\mu_c^4/\|\mu_{-a}\|_2^4$，代入 $R$：
$$R(y)=\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^3}\Big/\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^4}=\|\mu_{-a}\|_2,$$
故 $M_\Lambda\ge\|\mu_{-a}\|_2$，$\mu_a>M_\Lambda\Rightarrow(H)$。六池残差 $\le5.6\times10^{-17}$（`r27` §S1c）。**因此 $(T3)_{K\ge4}$ 是单假设定理。**

---

## 20.6 命题 20-C：$(H)$ **不**够——$\Lambda$ 可以变号（认证），故 $\varepsilon$ 非单调

**命题 20-C** 取 $K=4$、$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$。则

**(i)** $(H)$ 成立：$\mu_a^2=0.1764>0.17375=\sum_{b\ne a}\mu_b^2$（余量 $0.76\%$）；$(H4)$ 不成立。

**(ii)［C］** 在 $y^{(0)}=(\frac79,\frac2{15},\frac4{45})$（$=0.77778,0.13333,0.08889$，$\sum=1$）的 $10^{-5}$ 邻域内

$$
\Lambda(y)\in\bigl[-2.88970\times10^{-3},\ -2.86049\times10^{-3}\bigr]\ \ni\ \Lambda(y^{(0)})=-2.876\times10^{-3}<0,
$$

（有理区间算术，系数取 $\mu$ 的精确有理值，$\sqrt\cdot$ 用 26 位有理区间；`r27` §S7）。数值上 $M_\Lambda\approx0.422645>\mu_a=0.42$，$\min\Lambda\approx-0.002818$。

**(iii)** 于是 $g(0,y^{(0)})<0$，故对 $\varepsilon$ 小，$\dfrac{\mathrm d\varepsilon}{\mathrm d\tau}=-\varepsilon g>0$ 于该点的邻域：**$\varepsilon$ 不是单调的**，17.8-I 的第 (1) 步（$g\ge g_0>0$ 盒内一致）、从而第 (2) 步（$\int y(1-y)\Phi^2<\infty$）的**前提**不成立。数值：从该方向出发、$\varepsilon_0=10^{-4}$（或 $10^{-6}$）的轨道上

$$
\max_\tau\frac{\varepsilon(\tau)}{\varepsilon_0}=1.0632\ (1.0635),\qquad
\varepsilon_{\rm end}/\varepsilon_0=1.053,
$$

即 $\varepsilon$ **先涨 $6.324\%$**（从 $y^{(0)}$ 出发；从 $(0.6,0.25,0.15)$ 出发是 $5.89\%$），随后才回落（`r27` §S7）。

**结论（命题 20-C 的意义）** $(T3)_{K\ge4}$ 的**形状**必须是"$\varepsilon_1(\mu)$ 可计算 + $(\mathrm H_\Lambda)$"，**不能**是"$(H)$ + 一致常数"，也**不是** $(H4)$：真正的判据是**径向**包络 $M_\Lambda$，而 $(H4)$ 是它的一个（够用但更贵的）Hölder 充分条件。这与 review-r18 §6 的判断在**结论的形状**上一致（"$\varepsilon_1(\mu)$ 可计算 + 壳内一致双曲"），但在**机制**上不同：壳内的东西不是双曲性，是 $\Lambda$ 的符号。

---

## 20.7 命题 20-D：$(H)$ 下还缺哪一条（精确化归）

**命题 20-D（化归；未证——只给理由，不构成证明）** 设 $(H)$ 成立而 $(\mathrm H_\Lambda)$ 不成立。记 $Z:=\{\Lambda\le0\}$。则

**(i)** $Z$ 紧且 $Z\cap E=\varnothing$（引理 20.11：$\Lambda(q)=\kappa_G(|S_q|+1)\tilde\lambda(q)>0$ 于 $E$），故 $w_Z:=\min_Z\mathcal W>0$。

**(ii)** $(\mathrm H)$ 下"整片图表是盆地 + 速率 (20.17)"与下面这条**等价**：

> **(E)** 不存在 $\varepsilon_\ast\in(0,\varepsilon_1]$ 与图表流在 $\varepsilon\equiv\varepsilon_\ast$（冻结）下的紧不变集 $\Omega$，使 $\Omega\subset\{g(\varepsilon_\ast,\cdot)=0\}$ 且 $\Omega\cap E=\varnothing$。

**理由（(ii) 的化归）** $g>0$ 于 $\{0<\varepsilon\le\varepsilon_1\}\setminus(Z\cup\{|g|\ \text{小}\})$。若 $\varepsilon$ 不 $\to0$，则（沿 (20.6) 的 $\mathcal L$-预算）轨道最终必在 $\{g\approx0\}$ 里，而 $\{g=0\}$ 在 $E$ 之外（引理 20.9 的连续性）——于是冻结流在该层上有一个不变集，即 (E) 的否定。反向同理。

**(E) 的现状**：$K\ge4$ 时**不能**用 P–B（原流 $\ge3$ 维）；能用的只有两条：$\varepsilon=\varepsilon_\ast$ 冻结流上的周期轨被 $\oint\mathcal L'=0$ 排除**只要** $\varepsilon_\ast<\frac{\kappa_Gw_\Omega}{2C_\varepsilon}$（因为 $\frac{\kappa_G}{2}\oint\mathcal W=\oint R\le C_\varepsilon\varepsilon_\ast|\Omega|$ 与 $\oint\mathcal W\ge w_\Omega|\Omega|$ 冲突）；以及定理 17.8-D1（原流无内点平衡点）排除 $\Omega$ 是点。**剩下的情形（$\varepsilon_\ast$ 不小 + $\Omega$ 不是点）没有任何工具**——这就是 $(T3)_{K\ge4}$ 在 $(H)$ 下的准确缺口。

**[数值]** 对命题 20-C 的池子，结论仍然成立：从 $\varepsilon_0=10^{-4}$、$y_0\propto(0.6,0.25,0.15)$ 出发，$\varepsilon$ 先涨 $5.89\%$、随后 $\to0$，且

$$
g_{\rm end}=0.00283443\ \ (\Lambda(y^\star)=0.00285503),\qquad t^2\varepsilon\to4.90725918\times10^5=\frac{4}{\Lambda(y^\star)^2}\ (490725.9201),
$$

比值 $1.0000$（`r27` §S7b）。所以"$(H)$ 下结论为真"有数值支持，**没有证明**。

---

## 20.8 数值（`experiments/r27_k4.py`，exit 0）

### 20.8.1 常数（$\kappa_G=\frac23$；$M_\Lambda$ 与 $\Lambda_{\min}$ 是**数值**；$\Lambda_0$ 用 (20.12)、$M_\Theta$ 用 (20.13)、$\varepsilon_1$ 用 (20.14)，三者都不含计算）

| 池 | $(H)$ | $(H4)$ | $M_\Lambda$（数值） | $\Lambda_{\min}$（数值） | $\Lambda_0$（(20.12)） | $M_\Theta$ | $\varepsilon_1$ | $g_0$ |
|---|---|---|---|---|---|---|---|---|
| $K=3$：$(\frac12,\frac3{10},\frac15)$ | ✓ | ✓ | 0.361733 | +0.139465 | 0.130539 | 4.66667 | 0.01399 | 0.06527 |
| $K=4$：$(\frac12,\frac15,\frac3{20},\frac3{20})$ | ✓ | ✓ | 0.291897 | +0.184754 | 0.178890 | 4.66667 | 0.01917 | 0.08945 |
| $K=4$：$(\frac25,\frac15,\frac15,\frac15)$ | ✓ | ✓ | 0.346410 | +0.047746 | 0.040030 | 5.13333 | 0.00390 | 0.02001 |
| $K=4$：$(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac3{40})$ | ✓ | ✗ | 0.422645 | **−0.002902** | — | — | — | — |
| $K=5$：$(\frac25,\frac4{25},\frac3{20},\frac3{20},\frac7{50})$ | ✓ | ✓ | $\ge0.300333$（引理 B） | +0.083115 | 0.076874 | 5.13333 | 0.00749 | 0.03844 |
| $K=5$：$(\frac{19}{50},\frac{31}{200}\times4)$ | ✓ | ✓ | $\ge0.310000$（引理 B） | +0.058333 | 0.051952 | 5.22667 | 0.00497 | 0.02598 |

（$M_\Lambda$ 两格写成引理 B 的下界：数值最大化在 $10^{-4}$ 量级上可能略低于 $\|\mu_{-a}\|_2$，而引理 B 保证真值 $\ge\|\mu_{-a}\|_2$。$\Lambda_0$ 一列用**完全显式**的 (20.12)：$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-1.02470\|\mu_{-a}\|_2)$，不含任何计算；若改用上表的数值 $M_\Lambda$，$\Lambda_0$ 略大（$K=3$ 上 $0.1383$ 对 $0.1305$、$K=4$ wide 上 $0.1853$ 对 $0.1789$），$\varepsilon_1$ 相应放大约 $6\%$。两套都只依赖 $\mu$。）

### 20.8.2 (T1)、Hessian、与 $E$（$K=4,5$）

| 池 | $\mathrm{Re}\,\sigma(D\varphi(y^\star)\vert_{\tan})$ | $H_{\tan}(\mathcal L)$ 于 $y^\star$ | $\vert E\vert$ | $\min_{q\in E}\kappa_G\tilde\lambda(q)$ |
|---|---|---|---|---|
| $K=3$ | $-0.102837$ | $[0.161965,0.161965]$ | 3 | 0.046941 |
| $K=4$ wide | $-0.082700,-0.074175$ | $[0.175997,0.182145]$ | 7 | 0.046542 |
| $K=4$ sym | $-0.050399\times2$ | $[0.113397,0.113397]$ | 7 | 0.011909 |
| $K=4$ tight | $-0.022100,-0.006875$ | $[0.108786,0.110454]$ | 7 | **0.000714** |
| $K=5$ wide | $-0.043492,-0.041606,-0.039725$ | $[0.125062,0.126011]$ | 15 | 0.016620 |
| $K=5$ sym | $-0.037500\times3$ | $[0.112500,0.112500]$ | 15 | 0.011667 |

**三条读数**：(a) (T1) 全部成立（切向 Re$<0$），且与 $H_{\tan}>0$ **逐池一致**（注 20.5 的等价）；(b) 路线 (a) 的"一致**负**定"是错的（符号相反）；(c) $\min\kappa_G\tilde\lambda$ 可以很小（$7.1\times10^{-4}$，$K=4$ tight 池）——这正是注 17.8-E0"不存在 $\mu$-一致正界"的定量形态，而定理 20-B 只需要**逐池**正（引理 20.9），不需要一致。

**补一句（路线 (a) 的致命处，不需要计算）** $\mathcal L$ 的 Hessian 是**对角**的：$\partial^2_{bb}\mathcal L=\frac{\mu_a}{2}-\frac{\mu_b}{4\sqrt{y_b}}$，在 $y_b\to0$ 时 $\to-\infty$。所以 $\mathcal L$ 的 Hessian 在闭图上**甚至不是有界的**（沿 $e_b$ 方向无下界），"一致负定/一致正定"这类陈述在 $K\ge4$ 上（任何 $K$ 上）都无从谈起。路线 (a) 只有**逐点**意义，而逐点版本就是 (T1)（注 20.5）。

### 20.8.3 盆地与速率（$t^2\varepsilon$ 对 $4/\Lambda(y^\star)^2$）

| 池 | $\Lambda(y^\star)$ | $4/\Lambda^2$ | $t^2\varepsilon$（末点） | 比值 |
|---|---|---|---|---|
| $K=3$ | 0.14082190 | 201.706360 | 201.706342 | **1.0000** |
| $K=4$ wide | 0.18616912 | 115.410339 | 115.410331 | **1.0000** |
| $K=4$ sym | 0.04763541 | 1762.788221 | 1751.200629 | 0.9934 |
| $K=4$ tight（$(H)$，无 $(\mathrm H_\Lambda)$） | 0.00285503 | 490725.9201 | 490725.918 | **1.0000** |
| $K=5$ wide | 0.08310000 | 579.239142 | 579.184974 | 0.9999 |
| $K=5$ sym | 0.05833333 | 1175.510204 | 1173.367311 | 0.9982 |

盆地测试（每个池 $4$ 条轨道、$\varepsilon_0<\varepsilon_1$、$y_0$ 用 $\ge0.02$ 的 Dirichlet 以避开 $O(\varepsilon)$ 面层）：$\varepsilon_{\rm end}/\varepsilon_0\le9.0\times10^{-13}$、$|y-y^\star|\le1.1\times10^{-10}$、$|g-\Lambda(y^\star)|\le2.2\times10^{-15}$（`r27` §S5）。**注**：$K=4$ sym 的 $4/\Lambda^2=1762.8$ 与末点差 $0.66\%$，是 $y\to y^\star$ 的对数慢收敛（$g-\Lambda(y^\star)\sim t^{-2\mathrm{gap}/\Lambda}$）的残余，不是定理的偏差；`r27` §S6 同时打印 $g_{\rm end}-\Lambda(y^\star)=3.4\times10^{-11}$。

### 20.8.4 $(\mathrm H_\Lambda)$ 的覆盖率（Monte Carlo，**非证书**）

随机 Dirichlet 池中满足 $(H)$ 者，同时满足 $(\mathrm H_\Lambda)$ 的比例：$K=4$：$99.3\%$（$302/304$）、$K=5$：$99.5\%$（$216/217$）、$K=6$：$100\%$（$163/163$）。另外 $m=2$（$K=3$）上 $(\mathrm H_\Lambda)\Rightarrow(H)$ 的 $1224/1224$ 全命中。**所以 $(T3)_{K\ge4}$ 在 $(H)$ 下"几乎总是"由定理 20-A/B 覆盖**；剩下的 $<1\%$ 是命题 20-D 的缺口。

---

## 20.9 这条离定理还差什么（诚实清单）

1. **$(H)\Rightarrow(\mathrm H_\Lambda)$ 不成立（已证否，命题 20-C）。** 所以 $(T3)_{K\ge4}$ 若要在 $(H)$ 下成立，必须走命题 20-D 的 (E)。缺的不是"壳内双曲"，是**径向符号的失败区 $Z=\{\Lambda\le0\}$ 上轨道的停留时间**。$Z$ 是紧的、与 $E$ 有正距离、$\mathcal W\ge w_Z>0$ 于 $Z$——所以 $Z$ 上的 $\mathcal L$-耗散是**一致**的；缺的是"$\varepsilon$ 在 $Z$ 上的放大有界"这一步的**闭环**（本文件 §20.7(ii) 把它化成 (E)：冻结流在 $\{g=0\}$ 层上无不变集）。**这个缺口在 $K=3$ 也非空**（旧稿"$Z=\varnothing$"是错的）：$\mu=(0.426,0.374,0.200)$ 满足 $(H)$（余量 $+1.6\times10^{-3}$），但 $\min_y\Lambda=-8.566\times10^{-4}<0$（$y=0.70332$），$\sup M_\Lambda/\|\mu_{-a}\|_2=1.0104>1$（$m=2$）。故 $(H)\Rightarrow(\mathrm H_\Lambda)$ 在 $K=3$ 就假；$(H_\Lambda)$ 至多比 $(H)$ 强 $1.0\%/1.41\%/1.53\%/1.63\%$（$m=2,3,4,6$）。旧的 $1224/1224$ 测的是反方向（引理 B）。
2. **$M_\Lambda$ 的证书**：定理 20-A/20-B 的 $\varepsilon_1$ 用 (20.14) 的 $\Lambda_0^{(a)}$（$\sqrt{1.05}$，解析），**不用 $M_\Lambda$**；$M_\Lambda$（数值）只作对照。若要把它也写成证书，需对 $R$ 做区间分支定界（$K=4$：$3$ 维，$R$ 无奇点）。
3. **$M_\Theta$ 的紧化**：$3.5\mu_a+10.5\|\mu_{-a}\|_1$ 松 $8$ 倍（$K=3$ 上 $4.667$ vs 数值 $0.581$）。紧化后 $\varepsilon_1$ 大致线性变大（$K=3$ 可达 $\approx0.11$，仍小于 17.8-I 的 $0.366$，因为后者额外用了 $\inf|\Phi|$）。这是一个**纯技术**的改进，与数学无关。
4. **$\Lambda$ 的更高阶展开**：若要把 $\varepsilon_1$ 推到 $O(1)$（覆盖 $\varepsilon\approx1$），需要 $\varepsilon$ 大时的论据（P–B/Conley，$K=3$ 是 17.8-I 注 I3 的缺口，$K\ge4$ 未做）。这与 $(T3)$ 无关（$(T3)$ 只问小 $\varepsilon$）。
5. **一句话**：**$(T3)_{K\ge4}$ 在 $(\mathrm H_\Lambda)$ 下（含 $(H4)$）现在是定理 20-A + 20-B，常数全显式；在 $(H)$ 下它被归到 (E)，而 (E) 的全部内容是"$Z$ 上不出现捕获集"——不是壳层几何。**

---

## 20.10 与已有文献/本文件其他节的关系（防止重复命名）

* 17.8-I（$K=3$）：本文件的定理 20-A 在 $K=3$ 上**给出同样的盆地结论但更短的证明**，$\varepsilon_1$ 更小（$0.0140$ vs $0.366$）。17.8-I 的 $\inf|\Phi|$ 技巧 + 一维横截在 $K=3$ 上仍是最优的常数来源，且它的第 (2)(3) 步现在有了明确定位：**只服务速率**。
* 17.8-H / 推论 17.8-C3：本文件的定理 20-B **补上了 $K\ge4$ 的速率**，而且不需要它列的 $(T1)$（注 20.B2）。若只想要 (T1) 本身，注 20.5 给了一个逐池可算的等价形式：(T1) $\iff H_{\tan}(y^\star)>0$。
* 17.8.6 的 (T2b)：**结论应当改写**——需要一致正性的量是 $\Lambda$ 而不是 $\tilde\lambda$；(T2b) 作为"$\tilde\lambda$ 于闭图一致正"在 $(H)$ 下为假且**与 $(T3)$ 无关**（注 20.2a）。
* 注 17.8-E0（"不存在 $\mu$-一致正界"）：本文件把它精确化：不存在一致界的是 $\min_E\kappa_G\tilde\lambda$（可小到 $7.1\times10^{-4}$）与 $\Lambda_0$（可任意小）；但**逐池**正性足够（引理 20.9、定理 20-A），所以这与 $(T3)$ 不冲突。
