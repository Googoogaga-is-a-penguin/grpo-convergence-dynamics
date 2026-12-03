# 13. 边界的球面吹起、$|A|=2$ 的完整动力学与正支的结构性失效

> 本文件回答 `reviews/review-r2.md` 的 P1-1（正支的全局收敛 / $\omega$-极限集边界分析）、`reviews/sage-a1.md` 的 Q2 与第四轮的 P0-4/P0-5/P1-1/P1-2/P1-4。
>
> **约定（第四轮统一，与 `proof/11` §11.0 的同一条一致）**：$h_b$、$\Lambda$、$Q$ **一律含** $\kappa_G:=1-\frac1G$（见 §13.2 的定义）。$\Lambda$ 对 $\kappa_G$ 是**线性**的，$Q$ 也是。第三轮在 `experiments/r3_checks.py` §A5 里把 $h$ 的 $\kappa_G$ 漏掉而 §H2 没有漏，导致同一个 $\Lambda$ 差了 $1/\kappa_G=3/2$ 倍；本轮所有数字都经 `experiments/r4_checks.py` 的单一 `hvec`/`Lambda` 出口（脚本文件头写明该约定）。
>
> **结论摘要**：(i) 顶点附近的正确阶数是 $\sigma_q=\Theta(\sqrt\varepsilon)$，正确的时间尺度是 $\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$；(ii) **横截流不是 replicator 流**：$\frac{\mathrm dy}{\mathrm d\tau}=-\operatorname{diag}(y)(\operatorname{diag}(y)h(y)-\langle y^2,h(y)\rangle\mathbf 1)$、$\frac{\mathrm d\log\varepsilon}{\mathrm d\tau}=-(\langle y,h\rangle+\langle y^2,h\rangle)$，径向指数是 $\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$；(iii) $|A|=2$ 有**完整**的全局定理（符号律的符号直接决定 $\omega$-极限，无需吹起）；(iv) **第三轮撤回旧定理 13.6**「正支下轨迹不收敛到严格次优顶点」——它的证明有两处独立错误，陈述（沿轨迹读法）为假；**(v) 第四轮新增定理 13.7**：$Q/\|\nabla J\|^2=\varepsilon^{-1/2}\Psi_a(y)/G(y)+O(1)$，而 $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$——**所以「$Q\ge c\|\nabla J\|^2$」在每个吸引顶点邻域内对每个 $c$ 都自动成立，该不等式在结构上无法区分顶点**（推论 13.7″）；$\omega$-极限的正确判据是**约化流的稳定平衡点 $+\ \Lambda>0$**（定理 13.4，只证了 $\Longleftarrow$，见注 13.4'''）；(vi) 字面的全局版未被推翻，本轮改写为**猜想 13.7‴**（可操作形式：三张顶点图上 $\Psi_a\ge0$ 处处成立 $\Rightarrow$ 唯一吸引顶点是最优的）；(vii) **定理 13.9′** 把 §13.6.1 的 $120^\circ$ 池从"局部定理 $+$ 数值"升级为**无条件全局定理**：任意 $\pi(0)\in\operatorname{int}\Delta_3$ 都有 $\pi(t)\to e_0$ 且 $1-\pi_0(t)\sim139.400/t^2$（**第五轮：引理 13.12 的依赖已整个删除**，改用边胚引理 13.12′，见 §13.9.1）；(viii) `review-r2.md` 建议的 Łojasiewicz 路线**不成立**（§13.7）；(ix) **§13.10** 把吹起写成**任意 $|A|,K$** 的一般定理，$|A|=3$ 只是其推论；**(x) 第二十六轮（§13.19）关掉了 O-5**：定理 13.26 (M6-1) 的 (i)「$\eta_\star=\frac1{200}$ 球内无内部平衡点」现在是定理（平衡方程的代数消元 $+$ 有理区间证书 $\Xi\ge7.1568\times10^7$），故 13.26 无条件；同节把「$\Lambda_{e_1}<0$」修正为**仅 $\varepsilon=0$ 层**成立（精确 $\Lambda_{\rm ex}$ 在 $\varepsilon>0$ 变号，注 13.34a）。

---

## 13.0 设定

沿用 `proof/11` 的记号：$|A|=A$、$K$ 个 prompt、$\mu\in\Delta_K$、$\pi_\theta=\mathrm{softmax}(\theta)$、
$J=\sum_q\mu_q\pi^\top r_q$、population per-prompt std 权重 $w_q=1/\sigma_q$，
$F(\theta):=\mathbb E[g\mid\theta]=(1-\frac1G)\sum_q\mu_q\frac1{\sigma_q}\Pi r_q$，ODE $\dot\theta=F$、$\dot\pi=\Pi F$。

> **口径（第八轮明写，`review-r8.md` §2.1）** 记 $\Phi_a:=(1-\frac1G)\sum_q\mu_q(r_q(a)-\bar r_q)/\sigma_q$（**不含** $\pi_a$ 因子），则 $F_a=\pi_a\Phi_a$，于是
>
> $$
> \dot\pi_a=\pi_a(F_a-\pi\cdot F)=\pi_a\bigl(\pi_a\Phi_a-\langle\pi^2,\Phi\rangle\bigr),\qquad \langle\pi^2,\Phi\rangle=\sum_c\pi_c^2\Phi_c .
> $$
>
> 注意 $\pi\cdot F=\langle\pi^2,\Phi\rangle\ne0$：**本流不是** $\dot\pi_a=\pi_a(\Phi_a-\bar\Phi)$ 那种 replicator 形式。本文件与全部脚本用的都是上面这一条；按其它口径复算会得到相反的符号结论。

记 $J^*=\max_a\bar r(a)$、$\bar r=\sum_q\mu_qr_q$。

固定一个顶点 $e_0$（记动作 $0$）。写

$$
\varepsilon:=1-\pi_0\in(0,1),\qquad y_b:=\frac{\pi_b}{\varepsilon}\ (b\ne0),\qquad y\in\Delta_{|A|-1},
$$

$$
\Delta_{q,b}:=r_q(0)-r_q(b)\ (b\ne0),\qquad s_q(y):=\Bigl(\sum_{b\ne0}y_b\Delta_{q,b}^2\Bigr)^{1/2}.
$$

**假设 (H0)**：对每个 $q$，$r_q$ 不是常数；且 $s_q(y)>0$（等价于 $y$ 的支撑上 $\Delta_{q,\cdot}$ 不全为零）。

**注 13.0′（归一化约定，全文件有效）** 记 $\kappa_G:=1-\frac1G$。$F$ 含一个 $\kappa_G$，因此 §13.2 的 $h_b$ 含一个 $\kappa_G$，$\Lambda$ 与 $Q$ 也各含一个（对 $\kappa_G$ 线性）。本文所有 $\Lambda$ 值与 $4/\Lambda^2$ 速率常数都按此约定；若某处引用了**不含** $\kappa_G$ 的 $h$，必须显式写 $\Lambda/\kappa_G$。第三轮的 $\Lambda=0.522145$ 就是 $\Lambda_{\text{正确}}/\kappa_G$（$\kappa_G=2/3$），正确值 $0.348097$（§13.5.1、`experiments/r4_checks.py` §A）。

---

**引理 13.A**（边界的横截代数：$\varepsilon=0$ 时 $\varphi$ 的符号模式） 对 §13.6.1 的 $120^\circ$ 池，记 $y=y_1$、$1-y=y_2$、$\Delta_{q,b}=r_q(a)-r_q(b)$ 为顶点 $a$ 图的差、$s_q(y)=\bigl(y\Delta_{q,1}^2+(1-y)\Delta_{q,2}^2\bigr)^{1/2}$，则约化流（命题 13.8）的右端可写成

$$
\varphi(y)=-y(1-y)\,G(y),\qquad G(y)=\sum_{q=1}^3\frac{L_q(y)}{s_q(y)},\quad L_q(y)=\mu_q\bigl(y\Delta_{q,1}-(1-y)\Delta_{q,2}\bigr).
$$

**这是一个纯一维代数命题**（不涉及任何二维流、不涉及 $\varepsilon>0$）。对三个顶点图分别有：

| 顶点 | $G=0$ 在 $(0,1)$ 的解数 | 真零点（原式变号） | $\varphi$ 在 $y\to0$ 的首项 | $\varphi$ 在 $y\to1$ 的首项 | 符号模式 |
|---|---|---|---|---|---|
| $e_0$ | $3$（$P$ 的四次因子） | **$1$**，$y^\star=0.70857779\ldots$ | $+\frac25\,y$ | $-\frac9{40}(1-y)^2$ | $+$ 于 $(0,y^\star)$，$-$ 于 $(y^\star,1)$ |
| $e_1$ | $3$ | **$1$**，$y^\star=0.37924195\ldots$ | $-\frac4{15}\,y$ | $+\frac{21}{40}(1-y)^2$ | $-$ 于 $(0,y^\star)$，$+$ 于 $(y^\star,1)$ |
| $e_2$ | $0$ | $0$ | $+\frac4{15}\,y$ | $+\frac25\,(1-y)$ | $+$ 恒成立 |

**证明（精确有理数，无区间算术、无网格）**

(1) *消去根号*。$G(y)=0\iff\sum_qL_q\prod_{r\ne q}s_r=0$。令 $X_q:=L_q^2\prod_{r\ne q}A_r\in\mathbb Q[y]$（$A_r=s_r^2$ 是一次多项式）。把 $\sum_qL_q\sqrt{A_rA_t}=0$ 平方两次得

$$
P(y):=(X_1+X_2-X_3)^2-4X_1X_2\ \in\mathbb Q[y],\qquad \deg P=6,
$$

故 $G$ 的每个零点都是 $P$ 的零点（**必要**条件；平方会引入增根）。

(2) *精确分解*。sympy 给出

$$
P_{e_0}=81\,y\,(y-1)\bigl(7569y^4-21753y^3+21240y^2-8176y+960\bigr),\qquad P_{e_1}=27\,y\,(y-1)\bigl(31212y^4-78264y^3+65775y^2-22563y+2720\bigr),\qquad P_{e_2}=27\,y\,(y-1)\bigl(4563y^4-5121y^3+4665y^2-4587y-1760\bigr).
$$

边界因子 $y(y-1)$ 对应 $y=0,1$ 两个端点（那里 $s_q$ 退化）。

(3) *精确根计数*。对三个四次因子用**有理数 Sturm 序列**（`sympy.Poly.count_roots`，纯精确运算）在 $(0,1)$ 上计数：$e_0$ 得 $3$，$e_1$ 得 $3$，$e_2$ 得 $0$。

(4) *剔除增根*。对每个被隔离的根，用 $40$ 位精度在原式 $G$ 上核验符号：真零点处 $G$ 变号，增根处 $G$ 不变号。结果：$e_0$ 的 $3$ 个候选里只有 $y=0.708577796691$ 变号（另两个 $0.206288$、$0.676549$ 是平方引入的幽灵根），$e_1$ 同理只有 $0.379241952603$ 变号，$e_2$ 无根。

(5) *端点符号*。由 $\varphi$ 在两端的一侧 Taylor 首项（sympy 精确有理数）：上表列出。配合 (4) 的零点数与 (3) 的根计数，符号模式由连续性给出。$\square$

**机器验证**：`experiments/r5_q1.py`（`python3 experiments/r5_q1.py`，退出码 $0$）。该脚本从零构建 $P$、做精确 Sturm 计数、核验变号、算端点 Taylor 系数，三个图全部 PASS。

**注 13.Aa（为什么必须用 Sturm 而不是区间算术）** $y\to1$ 时 $\varphi$ 是 $O(1)$ 项相消到 $O((1-y)^2)$（因为边 $\{0,1\}$ 上 $\sum_q\mu_q\operatorname{sgn}\Delta_{q,1}=0$），所以 $\varphi$ 在 $[0,1]$ 上掉到 $10^{-5}$ 量级，朴素区间算术的包围宽度是 $O(\Delta y)$，在 $y\gtrsim0.5$ 处掩盖符号（第四轮 $6424$ 盒全败、第五轮 $862$ 盒在 $e_0$ 图的 $(1/2,1)$ 段仍失败）。**结式消根号 + 精确 Sturm 完全绕开了这个障碍**：它把"$\varphi$ 有几个零点"变成"一个整数多项式的实根计数"，而后者是有理数上的精确算法。

---

## 13.1 引理（方差的一阶展开：$\sigma_q=\Theta(\sqrt\varepsilon)$）

**引理 13.1** 对任意 $q$ 与任意 $y\in\Delta_{|A|-1}$，令 $\pi=(1-\varepsilon,\varepsilon y)$。则

$$
\bar r_q=r_q(0)-\varepsilon\langle y,\Delta_q\rangle,\qquad \sigma_q^2=\varepsilon\,s_q(y)^2-2\varepsilon^2\langle y,\Delta_q\rangle^2+O(\varepsilon^3),
$$

其中余项对 $y$ 一致（常数只依赖 $\max_a|r_q(a)|$ 与 $A$）。因此在 (H0) 下

$$
\sigma_q=\sqrt\varepsilon\,s_q(y)\,\bigl(1+O(\varepsilon)\bigr),\qquad\text{即}\qquad \sigma_q=\Theta(\sqrt\varepsilon).
$$

**证明**：$\bar r_q=(1-\varepsilon)r_q(0)+\varepsilon\sum_by_br_q(b)=r_q(0)-\varepsilon\langle y,\Delta_q\rangle$ ✓。又
$r_q(0)-\bar r_q=\varepsilon\langle y,\Delta_q\rangle$，且对 $b\ne0$：$r_q(b)-\bar r_q=r_q(b)-r_q(0)+\varepsilon\langle y,\Delta_q\rangle=-\Delta_{q,b}+\varepsilon\langle y,\Delta_q\rangle$。于是

$$
\sigma_q^2=(1-\varepsilon)\varepsilon^2\langle y,\Delta_q\rangle^2+\sum_{b\ne0}\varepsilon y_b\bigl(\Delta_{q,b}-\varepsilon\langle y,\Delta_q\rangle\bigr)^2 =\varepsilon s_q(y)^2-2\varepsilon^2\langle y,\Delta_q\rangle^2+O(\varepsilon^3).\ \square
$$

**注 13.1'（修正记录）** `proof/11` 旧稿与第一轮笔记把顶点附近的方差阶数算成 $\Theta(\varepsilon^2)$、$\sigma_q=\Theta(\varepsilon)$。这是错的：$\pi_b=\varepsilon y_b$ 乘上 $(\Delta_{q,b})^2=\Theta(1)$ 是**一阶**贡献。sage 指出这一点，正确；下面的吹起只有在这个阶数下才有意义。（这也是旧稿在边界上"卡住"的根源。）

---

## 13.2 命题（球面吹起：正确的横截流与径向指数）

**命题 13.2** 在 (H0) 下，令

$$
h_b(y):=\Bigl(1-\frac1G\Bigr)\sum_{q=1}^K\mu_q\,\frac{\Delta_{q,b}}{s_q(y)}\qquad(b\ne0),\qquad \bar h(y):=\langle y,h(y)\rangle=\sum_by_bh_b(y).
$$

则当 $\varepsilon\to0$（$y$ 在紧子集上）时有以下展开，且余项对 $\theta$ 一致：

1. $F_0=\sqrt\varepsilon\,\bar h(y)+O(\varepsilon^{3/2})$，$F_b=-\sqrt\varepsilon\,y_bh_b(y)+O(\varepsilon^{3/2})$，特别地 $\|F\|=O(\sqrt\varepsilon)$；
2. $\pi^\top F=\sqrt\varepsilon\,\bar h(y)+O(\varepsilon^{3/2})$；
3. $\dot\pi_b=\pi_b(F_b-\pi^\top F)=-\varepsilon^{3/2}y_b\bigl(y_bh_b(y)+\bar h(y)\bigr)+O(\varepsilon^{5/2})$，因而

$$
\dot\varepsilon=-\varepsilon^{3/2}\Lambda(y)+O(\varepsilon^{5/2}),\qquad \Lambda(y):=\bar h(y)+\langle y^2,h(y)\rangle=\sum_b(1+y_b)y_bh_b(y).
$$

4. 令 $\tau$ 由 $\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$ 定义（等价地 $\mathrm d/\mathrm d\tau=\varepsilon^{-1/2}\mathrm d/\mathrm dt$），则

$$
\frac{\mathrm dy_b}{\mathrm d\tau}=-y_b\bigl(y_bh_b(y)-\langle y^2,h(y)\rangle\bigr)+O(\varepsilon),\qquad \frac{\mathrm d\log\varepsilon}{\mathrm d\tau}=-\Lambda(y)+O(\sqrt\varepsilon).
$$

**证明**：由引理 13.1，$1/\sigma_q=\varepsilon^{-1/2}s_q(y)^{-1}(1+O(\varepsilon))$。而 $(\Pi r_q)_0=\pi_0\tilde r_q(0)=(1-\varepsilon)\varepsilon\langle y,\Delta_q\rangle$、$(\Pi r_q)_b=\pi_b\tilde r_q(b)=\varepsilon y_b(-\Delta_{q,b}+\varepsilon\langle y,\Delta_q\rangle)$。代入 $F=(1-\frac1G)\sum_q\mu_q\frac1{\sigma_q}\Pi r_q$：

$$
F_0=\Bigl(1-\frac1G\Bigr)\sum_q\mu_q\frac{\varepsilon\langle y,\Delta_q\rangle}{\sqrt\varepsilon s_q}(1+O(\varepsilon))=\sqrt\varepsilon\,\bar h+O(\varepsilon^{3/2}),
$$

$$
F_b=-\Bigl(1-\frac1G\Bigr)\sum_q\mu_q\frac{\varepsilon y_b\Delta_{q,b}}{\sqrt\varepsilon s_q}(1+O(\varepsilon))=-\sqrt\varepsilon\,y_bh_b+O(\varepsilon^{3/2}).
$$

(1) 得证；(2)：$\pi^\top F=(1-\varepsilon)F_0+\sum_b\varepsilon y_bF_b=\sqrt\varepsilon\bar h+O(\varepsilon^{3/2})$ ✓（两项的 $O(\varepsilon^{3/2})$ 不抵消即可，方向无关）。(3)：$\dot\pi_b=\pi_b(F_b-\pi^\top F)=\varepsilon y_b\bigl(-\sqrt\varepsilon y_bh_b-\sqrt\varepsilon\bar h+O(\varepsilon^{3/2})\bigr)$ ✓；求和 $\dot\varepsilon=\sum_b\dot\pi_b$（因为 $\varepsilon=\sum_{b\ne0}\pi_b$，这是**关键**：$\varepsilon$ 是剩余质量之和，不是 $-\pi_0$ 的导数）。(4)：$\dot y_b=(\dot\pi_b-y_b\dot\varepsilon)/\varepsilon$，代入 (3) 得 $\dot y_b=-\sqrt\varepsilon y_b(y_bh_b-\langle y^2,h\rangle)+O(\varepsilon^{3/2})$，再用 $\mathrm d/\mathrm d\tau=\varepsilon^{-1/2}\mathrm d/\mathrm dt$（即 $\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$）✓。$\square$

**注 13.2'（$y$-流保持单纯形）** $\sum_by_b(y_bh_b-\langle y^2,h\rangle)=\langle y^2,h\rangle-\langle y^2,h\rangle=0$，故 $\frac{\mathrm d}{\mathrm d\tau}\sum_by_b=0$：$\Delta_{|A|-1}$ 不变。

**注 13.2''（与 sage Q2 的差异 —— 必须写明）** `reviews/sage-a1.md` 给出的横截流是 replicator 流 $\frac{\mathrm dy_b}{\mathrm d\tau}=y_b(h_b-\langle y,h\rangle)$、径向指数 $\langle y,h\rangle$。**这两个都不对**。差异来自两处：(i) 分子里多一个 $y_b$（因为 $\pi_b$ 本身是 $\varepsilon y_b$，而 $\dot\pi_b$ 的领头项是 $\varepsilon^{3/2}y_b^2h_b$，不是 $\varepsilon^{3/2}y_bh_b$）；(ii) 径向速率必须加上 $\langle y^2,h\rangle$（来自 $\dot\varepsilon=\sum_b\dot\pi_b$ 中 $y_b$ 的额外因子）。数值判定（第三轮改用 `experiments/r3_checks.py` §D，该节同时**检验** $\tau$ 的定义：$|A|=K=3$、$y=(0.4,0.6)$、$\varepsilon\in\{10^{-4},\dots,10^{-7}\}$，按 $\mathrm d/\mathrm d\tau=\varepsilon^{-1/2}\mathrm d/\mathrm dt$ 对全 ODE 做有限差分）：

| 量 | 全 ODE 数值 | 本文命题 13.2 | sage 的 replicator |
|---|---|---|---|
| $\mathrm dy_1/\mathrm d\tau$ | $+0.09540916$ | $+0.09540916$ | $-0.18693675$ |
| $\mathrm d\log\varepsilon/\mathrm d\tau$ | $-0.21723868$ | $-0.21723871$ | $-0.11832327$ |

（$h=(-0.34901860,0.42988451)$、$\langle y,h\rangle=0.11832327$、$\langle y^2,h\rangle=0.09891545$、$\Lambda=0.21723871$；$\varepsilon=10^{-4}\to10^{-7}$ 时 $\mathrm dy_1/\mathrm d\tau$ 的误差除以 $\varepsilon$ 恒为 $+0.0187$，即余项确为 $O(\varepsilon)$。）**若按第二轮的写法 $\mathrm d\tau=\varepsilon^{-1/2}\mathrm dt$，同一有限差分给出大 $\varepsilon^{-1/2}$ 倍（即 $10^{3}$ 倍）的值**——所以 $\tau$ 的定义错误是可数值判定的，不只是记号问题。）

（replicator 的符号是**反的**：本例 $h_1<0$，replicator 预测 $y_1$ 减小，实际 $y_1$ 增大，连定性都错。）因此下文一律用命题 13.2。

**注 13.2''b（实现者必读 $+$ 3 行自检；`review-r6.md` §3 建议）** 本注是**实现者最容易踩的坑**：把流写成 replicator 型 $\dot\pi_a=\pi_a(f_a-\langle f\rangle_\pi)$ 会**丢掉 $\pi^\top F\ne0$ 那一项**，而丢掉之后积分看起来仍然自洽（`review-r6.md` 用它得到过一个"轨迹落到开边内点"的假反例，落点与积分吻合到 $8$ 位）。**自检（3 行）**：在 $\varepsilon=10^{-8}$、$y=(0.7,0.3)$ 处，命题 13.2 给 $\mathrm dy_1/\mathrm d\tau=+2.98\times10^{-4}$；用全 ODE 做有限差分若与之差两个数量级以上，说明流写错了（`experiments/r4_checks.py` §D 的同一处检验，偏差 $10^{-6}$）。

---

## 13.3 定理（顶点吸引判据与 $t^{-2}$ 收敛率）

先把"吹起 ⟹ 真结论"这一步补严。设 $\Delta:=\Delta_{|A|-1}$。

**引理 13.3**（稳健收敛） 设 $\varphi:\Delta\to\mathbb R$ 连续，且存在 $y^\star\in\Delta$ 使 $\varphi>0$ 于 $\{y_1<y_1^\star\}$、$\varphi<0$ 于 $\{y_1>y_1^\star\}$（$|A|=3$ 时 $\Delta\cong[0,1]$）。设 $\Lambda\ge\lambda_0>0$ 于 $\Delta$ 的某个包含 $\{y:|y_1-y_1^\star|\le\delta_0\}$ 的紧邻域，并且全动力学满足
$\dot y_1=\sqrt\varepsilon\bigl(\varphi(y_1)+O(\sqrt\varepsilon)\bigr)$、$\dot\varepsilon=-\varepsilon^{3/2}\Lambda(y)+O(\varepsilon^{5/2})$，余项一致。则存在 $\varepsilon_0>0$，使任何满足 $\varepsilon(t_0)\le\varepsilon_0$ 的轨迹都有 $\varepsilon(t)\downarrow0$、$y_1(t)\to y_1^\star$，且

$$
1-\pi_0(t)=\varepsilon(t)\ \sim\ \frac{4}{\Lambda(y^\star)^2\,t^2}\qquad(t\to\infty).
$$

**证明**：(a) **不变性**：由 $\Lambda\ge\lambda_0$，取 $\varepsilon_0$ 使 $O(\varepsilon^{5/2})\le\frac12\varepsilon^{3/2}\lambda_0$，则 $\dot\varepsilon\le-\frac12\lambda_0\varepsilon^{3/2}<0$，故 $\varepsilon$ 单调下降，$\{\varepsilon\le\varepsilon_0\}$ 正向不变。于是 $\mathrm dt=\varepsilon^{-1/2}\mathrm d\tau\ge\mathrm d\tau$，$t\to\infty\iff\tau\to\infty$，且 $\tau\mapsto t$ 严格增。

(b) **$y$ 的单调包围**：给定 $\nu>0$，在任何紧子集 $\{|y_1-y_1^\star|\ge\nu\}$ 上 $|\varphi|\ge c(\nu)>0$，取 $\varepsilon_0$ 使余项 $\le c(\nu)/2$。于是在该子集上 $\dot y_1$ 与 $\varphi$ 同号：轨迹从下方进入 $\{y_1\ge y_1^\star-\nu\}$ 后不可能再向下穿出，也不会越过 $y_1^\star+\nu$（因为 $y_1>y_1^\star$ 时 $\varphi<0$）。故最终 $|y_1-y_1^\star|\le\nu$。$\nu$ 任意 $\Rightarrow y_1\to y_1^\star$。

(c) **速率的渐近**：$y_1\to y_1^\star$ 且 $\Lambda$ 连续、$\Lambda(y^\star)>0$，故对任意 $\eta>0$，最终有 $(1-\eta)\Lambda(y^\star)\le\Lambda(y(t))\le(1+\eta)\Lambda(y^\star)$。由 $\mathrm d\log\varepsilon/\mathrm d\tau=-\Lambda+O(\sqrt\varepsilon)$ 积分得 $\log\varepsilon(\tau)=-\Lambda(y^\star)\tau+o(\tau)$，同时 $t=\int_0^\tau\varepsilon^{-1/2}\mathrm ds$。记 $u:=\varepsilon^{-1/2}$，则 $\frac{\mathrm du}{\mathrm d\tau}=\frac12\Lambda(y)u+o(u)$，故 $u(\tau)\sim C e^{\Lambda(y^\star)\tau/2}$；又 $\frac{\mathrm dt}{\mathrm d\tau}=u$，得 $t\sim\frac{2C}{\Lambda(y^\star)}e^{\Lambda(y^\star)\tau/2}$，即 $u\sim\frac{\Lambda(y^\star)}{2}t$，$\varepsilon=u^{-2}\sim\frac{4}{\Lambda(y^\star)^2t^2}$ ✓。$\square$

**定理 13.4**（顶点吸引判据；第四轮把 $\iff$ 改为 $\Longleftarrow$） 在 (H0) 下，若命题 13.2 的横截流在 $\Delta$ 上有渐近稳定平衡点 $y^\star$ 且 $\Lambda(y^\star)>0$，并且 $\Lambda$ 在 $y^\star$ 的某个邻域内有正下界，则顶点 $e_0$ 沿该邻域的"入射集"是局部渐近吸引子；收敛率 $1-\pi_0(t)=\Theta(t^{-2})$，常数为 $4/\Lambda(y^\star)^2$。

**注 13.4'''（为什么只有 $\Longleftarrow$；`review-r4.md` §2.4 指出）** 上面的证明用的是"稳定平衡 $+$ $\Lambda>0$ $\Rightarrow$ 吸引"。反向（吸引 $\Rightarrow$ 稳定平衡 $+\ \Lambda>0$）**没有证明**，第三轮把定理写成 $\iff$ 是 overclaim。反向缺的是一致性：$\varepsilon\downarrow0$ 只说明 $y$ 的 $\tau$-时间趋于无穷，要断言 $y\to$ 某**内部**稳定平衡点还需排除 $y$ 收敛到图的边界点或振荡。
- $|A|=3$ 时反向**成立**（弱形式）：约化流是一维自治的（命题 13.8），任何 $\varepsilon\downarrow0$ 的轨迹其 $y$ 必单调收敛到某个平衡点 $y^\star$；若 $\Lambda(y^\star)<0$ 则 $\varepsilon$ 在 $\tau$ 中不减，与 $\varepsilon\downarrow0$ 矛盾，故 $\Lambda(y^\star)\ge0$，且轨迹只能从稳定侧进入，即 $y^\star$ 是（单侧）稳定的。
- $|A|\ge4$ 时反向未知（约化流可以有更复杂的 $\omega$-极限集，§13.8a）。

**注 13.4'（为什么指数恰好是 $2$）** 归一化把顶点附近的 drift 压到 $O(\sqrt\varepsilon)$（命题 13.2(1)），因此 $\dot\varepsilon=-\Theta(\varepsilon^{3/2})$，解出 $\varepsilon=\Theta(t^{-2})$。这是**归一化特有的**多项式收敛；未归一化（global std）的 drift 在顶点附近是 $O(1)$，收敛是指数的。因此"归一化在边界附近把指数收敛降级为 $t^{-2}$"本身是一条可检验的定量结论。

**注 13.4''（退化面 $\Lambda=0$）** $\Lambda(y^\star)=0$ 时上面的结论失效，需要三阶分析。$\Lambda$ 可以在边界退化：在 §13.6 的实例里 $\Lambda(e_1)=0$（见那里的计算）。这不影响该实例（其横截流把 $y$ 推离 $e_1$），但说明"$\Lambda>0$ 于闭单纯形"一般**不成立**，定理 13.4 的假设必须按轨迹实际所在区域陈述。

---

## 13.4 定理（$|A|=2$：符号律完全决定 $\omega$-极限）

$|A|=2$ 时不需要吹起：drift 的方向与 $Q$ 的符号都是**精确**可算的，且与 $\pi$ 无关。

**定理 13.5** 设 $|A|=2$、$\pi\in(0,1)$（记 $\pi_1=\pi$、$\pi_2=1-\pi$）、$r_q=(r_q(1),r_q(2))$、$d_q:=r_q(1)-r_q(2)\ne0$、population per-prompt std 权重。则

1. 存在**同一个**单位方向 $w=(\sqrt{\pi_2/\pi_1},-\sqrt{\pi_1/\pi_2})$（$\|w\|_\pi=1$）与符号 $s_q=\operatorname{sgn}(d_q)$，使 $v_q=s_qw$；
2. $F=(1-\frac1G)\bigl(\sum_q\mu_qs_q\bigr)Dw$，而 $Dw=\sqrt{\pi_1\pi_2}\,(1,-1)$、$\Pi(1,-1)=2\pi_1\pi_2(1,-1)$，故 $\dot\pi=\Pi F$ 的方向**只由 $\sum_q\mu_qs_q$ 的符号决定**，与奖励尺度无关；
3. $Q=\frac{\mathrm dJ}{\mathrm dH}=(1-\frac1G)\,m\,\bigl(\sum_q\mu_qs_q\bigr)\bigl(\sum_q\mu_q\sigma_qs_q\bigr)$，$m=2\pi_1\pi_2$；两个因子对 $\pi$ 的依赖**只是正因子**（$m>0$，以及 $\sigma_q=|d_q|\sqrt{\pi_1\pi_2}$ 中共同的 $\sqrt{\pi_1\pi_2}$），故 $\operatorname{sgn}Q$ 在整条轨迹上**恒定**；
4. 于是：轨迹收敛到端点（$\pi$ 单调；若 $\pi_1\to c\in(0,1)$ 则 $\dot\pi_1\to c(1-c)k\ne0$，矛盾），且
   - $Q>0$ $\iff$ 极限顶点是 $\bar r$ 的**最优**动作；
   - $Q<0$ $\iff$ 极限顶点是 $\bar r$ 的**最差**动作；
   - $Q\equiv0$ $\iff$ $\sum_q\mu_qs_q=0$（此时 $F\equiv0$，**精确停滞**、$\mathbb E[g]\equiv0$）**或** $\sum_q\mu_q|d_q|s_q=0$（此时 $\nabla J\equiv0$，是 $J$ 的临界点）。两者都由 $\pi$-无关的常数判定。

**证明**：(1) $\tilde r_q=(r_q(1)-\bar r_q,\,r_q(2)-\bar r_q)=d_q(\pi_2,-\pi_1)$，故 $\sigma_q=|d_q|\sqrt{\pi_1\pi_2}$、$v_q=\tilde r_q/\sigma_q=s_q(\pi_2,-\pi_1)/\sqrt{\pi_1\pi_2}=s_qw$ ✓（且 $\|w\|_\pi^2=\pi_1\pi_2/\pi_1+\pi_2\pi_1/\pi_2=1$）。

(2) $F=(1-\frac1G)\sum_q\mu_q\frac1{\sigma_q}\Pi r_q=(1-\frac1G)\sum_q\mu_q\frac{\sigma_q}{\sigma_q}Dv_q=(1-\frac1G)D\sum_q\mu_qv_q=(1-\frac1G)(\sum_q\mu_qs_q)Dw$ ✓；而 $(Dw)_1=\pi_1\sqrt{\pi_2/\pi_1}=\sqrt{\pi_1\pi_2}$、$(Dw)_2=-\pi_2\sqrt{\pi_1/\pi_2}=-\sqrt{\pi_1\pi_2}$，故 $Dw=\sqrt{\pi_1\pi_2}(1,-1)$。因此 $\dot\pi=\Pi F$ 的方向恒定（$\Pi(1,-1)=(2\pi_1\pi_2,-2\pi_1\pi_2)\cdot\frac12$ 的常数倍），轨迹在 $\pi$ 上单调，收敛到端点。

(3) $\nabla J=\sum_q\mu_q\Pi r_q=\sum_q\mu_q\sigma_qDv_q=(\sum_q\mu_q\sigma_qs_q)Dw$；与 (2) 点积，并用 $(Dw)\cdot(Dw)=m$（$m=\langle w,w\rangle_{\pi^2}=\pi_1^2\pi_2/\pi_1+\pi_2^2\pi_1/\pi_2=2\pi_1\pi_2$）得 $Q=(1-\frac1G)m(\sum\mu_qs_q)(\sum\mu_q\sigma_qs_q)$ ✓。两个因子中 $\pi$ 的依赖只有正因子（$m=2\pi_1\pi_2>0$ 与 $\sigma_q$ 中共同的 $\sqrt{\pi_1\pi_2}>0$），故符号恒定。

(4) 由 (2)，$\dot\pi$ 的符号是 $\operatorname{sgn}(\sum\mu_qs_q)$，故极限顶点由它决定。而 $\bar r(1)-\bar r(2)=\sum_q\mu_qd_q=\sum_q\mu_q|d_q|s_q$。于是：

- 若所有 $s_q$ 相同，则 $\operatorname{sgn}(\sum\mu_qs_q)=\operatorname{sgn}(\sum\mu_qd_q)$，即极限顶点就是最优顶点，且 $Q>0$；
- 若 $s_q$ 混合，则 $\operatorname{sgn}(\sum\mu_qs_q)$ 与 $\operatorname{sgn}(\sum\mu_q|d_q|s_q)$ 可以相反；而 (3) 说 $Q<0\iff$ 两者相反（因为 $\sum\mu_q\sigma_qs_q$ 的符号是 $\operatorname{sgn}(\sum\mu_q|d_q|s_q)$）。故 $Q<0\iff$ 极限是最差顶点 ✓。

$Q\equiv0$ 要求两个因子之一为零（$m>0$）：$\sum\mu_qs_q=0$ 给 $F\equiv0$（精确停滞；这正是 `proof/08` 的镜像对缺陷律在 $w=1/\sigma$ 下的 $\kappa=0$ 情形），而 $\sum\mu_q|d_q|s_q=0$ 给 $\nabla J\equiv0$。$\square$

**注 13.5'（这是本项目唯一"符号律完全决定全局动力学"的定理）** 定理 13.5 把 `proof/11` 的定理 11.3(ii) 从"某点符号"升级为"$\omega$-极限的完整刻画"，并且说明**$|A|=2$ 不需要任何边界分析**：$Q<0$ 时算法必然收敛到最差动作，$Q>0$ 时必然收敛到最优动作。这也给出了定理 11.5 反例在 $|A|=2$ 上的完全版本（$Q=-29/100$ 那类实例在 $|A|=3$ 上见 §13.6）。

**注 13.5''（$K=1$ 的一致性检验）** $K=1$：$Q=(1-\frac1G)m s_1^2>0$，故单 prompt 一定收敛到最优动作 ✓——与定理 11.3(i) 的"等尺度无病"以及 `proof/15` 的"单 prompt 永不反向"一致。

---

## 13.5 正支与顶点：撤回、一条新定理、一条猜想（第四轮重写）

> **这一节的叙事在第四轮被彻底改写**。第三轮写的是「我们撤回了一条定理，并举一个反例说明它是错的」。正确的版本是三层，而且比"撤回"强：
> 1. **定理 13.7**（新，第四轮唯一的新数学）：$Q/\|\nabla J\|^2=\varepsilon^{-1/2}\Psi_a(y)/G(y)+O(1)$，且 $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$。**所以「$Q\ge c\|\nabla J\|^2$」在每个吸引顶点邻域内对每个 $c$ 都自动成立**——这个不等式刻画的是 $J$ 的单调性，不是极限点的位置。
> 2. **推论 13.7″**：因此"正支 $\Rightarrow$ 最优"这条路线**机制上**死了；任何只依赖该不等式的排除论证都不可能成立，**不需要反例**。
> 3. **猜想 13.7‴′**：字面的**全局**版（存在一致 $c>0$、且收敛到严格次优顶点）仍未被推翻也未证明；本轮把它写成猜想，并给出可操作形式（三张顶点图上 $\Psi_a\ge0$）。
>
> 第三轮把第 3 条写成了"陈述本身是假的"，**这是一个可能为真的命题被判成假**（`review-r4.md` §2.3、§3）。第三轮的唯一论据是"负集只在 $\pi_2=0$ 这条边上（零测）"——那句话是**错的，而且被它自己脚本的上一行输出反证**（§13.5.2b）。

**命题 13.6**（顶点附近的梯度展开） 设 (H0)，$\pi(t)\to e_a$，记 $\varepsilon=1-\pi_a$、$y=\pi_{-a}/\varepsilon\in\Delta_{|A|-2}$、$\bar\delta_b:=\bar r(a)-\bar r(b)$（$b\ne a$）。则

$$
\|\nabla J\|^2=\varepsilon^2\underbrace{\Bigl[\langle y,\bar\delta\rangle^2+\sum_{b\ne a}y_b^2\bar\delta_b^2\Bigr]}_{=:G(y)\ \ge\ 0}+O(\varepsilon^3),
$$

余项对 $y\in\Delta$ 一致。并且

$$
G(y)=0\iff \bar\delta_b=0\ \ \forall b\in\operatorname{supp}(y)\iff \bar r\equiv\bar r(a)\ \text{在}\ \operatorname{supp}(y)\ \text{上}.
$$

**证明**：$(\nabla J)_a=\pi_a(\bar r(a)-J)$、$(\nabla J)_b=\pi_b(\bar r(b)-J)$，而 $J=\bar r(a)-\varepsilon\langle y,\bar\delta\rangle$，故 $\bar r(a)-J=\varepsilon\langle y,\bar\delta\rangle$、$\bar r(b)-J=-\bar\delta_b+\varepsilon\langle y,\bar\delta\rangle$。于是

$$
\|\nabla J\|^2=\pi_a^2\varepsilon^2\langle y,\bar\delta\rangle^2+\sum_b\pi_b^2\bigl(\bar\delta_b-\varepsilon\langle y,\bar\delta\rangle\bigr)^2 =\varepsilon^2\Bigl[\langle y,\bar\delta\rangle^2+\sum_by_b^2\bar\delta_b^2\Bigr]+O(\varepsilon^3)\ \checkmark
$$

（用 $\pi_a=1-\varepsilon$、$\pi_b=\varepsilon y_b$）。最后一句：$G(y)=0$ 需两个非负项同时为零，第二项为零 $\iff y_b\bar\delta_b=0\ \forall b$。$\square$

---

### 13.5.1 定理 13.7（顶点邻近的梯度–比值渐近；**第四轮新增**）

**定理 13.7** 设 (H0)，$\pi(t)\to e_a$、$y(t)\to y^\star$，且 $y^\star$ 是命题 13.2 的约化流的平衡点（即 $y^\star_bh_b(y^\star)=\langle (y^\star)^2,h(y^\star)\rangle$ 于 $\operatorname{supp}y^\star$ 上）。记 $Q=\langle\nabla J,F\rangle$、

$$
\Psi_a(y):=\langle y,\bar\delta\rangle\,\bar h(y)+\sum_{b\ne a}y_b^2\,\bar\delta_b\,h_b(y), \qquad \bar h=\langle y,h\rangle .
$$

则

$$
Q=\varepsilon^{3/2}\,\Psi_a(y)+O(\varepsilon^{5/2}),\qquad \|\nabla J\|^2=\varepsilon^2\,G(y)+O(\varepsilon^3),
$$

且在平衡点上有**恒等式**

$$
\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\,\Lambda(y^\star).
$$

因此若 $G(y^\star)>0$，

$$
\frac{Q}{\|\nabla J\|^2}=\varepsilon^{-1/2}\frac{\Psi_a(y(t))}{G(y(t))}+O(1) \;\longrightarrow\; \begin{cases}+\infty,&\langle y^\star,\bar\delta\rangle\Lambda(y^\star)>0,\\[2pt] -\infty,&\langle y^\star,\bar\delta\rangle\Lambda(y^\star)<0.\end{cases}
$$

**证明**：由命题 13.2(1)，$F_a=\sqrt\varepsilon\,\bar h+O(\varepsilon^{3/2})$、$F_b=-\sqrt\varepsilon\,y_bh_b+O(\varepsilon^{3/2})$；由命题 13.6 的证明，$(\nabla J)_a=(1-\varepsilon)\varepsilon\langle y,\bar\delta\rangle$、$(\nabla J)_b=\varepsilon y_b(-\bar\delta_b+O(\varepsilon))$。于是

$$
Q=(1-\varepsilon)\varepsilon\langle y,\bar\delta\rangle\cdot\sqrt\varepsilon\,\bar h +\sum_b\varepsilon y_b(-\bar\delta_b+O(\varepsilon))\cdot(-\sqrt\varepsilon\,y_bh_b)+O(\varepsilon^{5/2}) =\varepsilon^{3/2}\Psi_a(y)+O(\varepsilon^{5/2}).\ \checkmark
$$

恒等式：在平衡点上 $y_bh_b=\langle y^2,h\rangle=:\chi$（对 $y_b>0$），于是

$$
\sum_b y_b^2\bar\delta_bh_b=\sum_b y_b\bar\delta_b\,(y_bh_b)=\chi\langle y,\bar\delta\rangle,\qquad \bar h=\langle y,h\rangle,
$$

故 $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle(\langle y,h\rangle+\langle y^2,h\rangle)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$ ✓。最后一行由 $\|\nabla J\|^{-2}=\varepsilon^{-2}G^{-1}(1+O(\varepsilon))$、$G(y^\star)>0$ 与 $y(t)\to y^\star$ 得。$\square$

**注 13.7a（数值验证，`r4_checks.py` §C）** 在 §13.5.2 的实例（收敛到严格次优的 $e_1$）上，$\varepsilon$ 从 $10^{-2}$ 降到 $10^{-9}$ 时 $Q/\|\nabla J\|^2$ 从 $3.27$ 升到 $9.56\times10^{3}$，而 $\varepsilon^{-1/2}\Psi_a/G$ 逐行与它一致（差在第 4 位有效数字），比值正好按 $\varepsilon^{-1/2}$ 发散。$\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)=0.551183913\times0.348096622=0.191865258$ 与直接算的 $\Psi_a(y^\star)$ 相对误差 $0$（`r4_checks.py` §C 的恒等式表在三个平衡点上给出 $0$、$0$、$1.7\times10^{-16}$）。**反例搜索（纪律要求）**：`r4_checks.py` §C2 在 $1000$ 组随机实例（$|A|\in\{3,4,5\}$、$K\in\{2,3,4\}$、$\varepsilon=10^{-6}$、随机顶点与随机 $y$）上检验两条展开，$\max|Q/\varepsilon^{3/2}-\Psi_a|=5.3\times10^{-6}=O(\varepsilon)$、$\max|\|\nabla J\|^2/\varepsilon^2-G|=3.4\times10^{-5}=O(\varepsilon)$，$1000/1000$ 通过——**没有反例**，且偏差随 $\varepsilon$ 一阶小，符合定理。

**推论 13.7″**（"正性判据"的结构性失明；**第六轮修正陈述**：两个因子都要正） 设 $\pi(t)\to e_a$、$Q\ge0$ 沿轨迹、$\Lambda(y^\star)>0$、$G(y^\star)>0$。则 $\langle y^\star,\bar\delta\rangle\ge0$。并且

- 若 $\langle y^\star,\bar\delta\rangle>0$：$Q/\|\nabla J\|^2\to+\infty$，特别地对每个 $c>0$ 有 $Q\ge c\|\nabla J\|^2$ 于轨迹的某个尾部邻域；
- 若 $\langle y^\star,\bar\delta\rangle=0$：$\Psi_a(y^\star)=0$，定理 13.7 只给出 $Q=\varepsilon^{3/2}o(1)$ 而 $\|\nabla J\|^2=\varepsilon^2G(y^\star)$。设 $y-y^\star$ 在 $\tau$-时间以速率 $\mu>0$ 线性衰减，则由 $\tau=\frac2\Lambda\log t$、$\varepsilon=4/(\Lambda^2t^2)$ 得

$$
\frac{Q}{\|\nabla J\|^2}\ \sim\ C\,t^{\,1-2\mu/\Lambda} ,
$$

**阈值在 $\mu=\Lambda/2$**：$\mu>\Lambda/2$ 时 $\to0$，$=$ 时有限非零，$\mu<\Lambda/2$ 时 $\to+\infty$。（第六轮修正：原文"由 $2\mu/\Lambda$ 决定"易被读成"比值 $=2\mu/\Lambda$"，正确是上面的 $t$ 幂次。）另外 $\Lambda=0$ 支（如 $y^\star=e_1$）给比值 $\to0$；$G(y^\star)=0$ 支被假设排除。**所以三支覆盖完整，但"仅当"是错的**：$\langle y^\star,\bar\delta\rangle=0$ 且 $\mu<\Lambda/2$ 时"对每个 $c>0$ 成立"依然为真。

**证明**：$J=\bar r(a)-\varepsilon\langle y,\bar\delta\rangle$ 且 $J(t)\to\bar r(a)$，$J$ 不减故 $J(t)\le\bar r(a)$，即 $\langle y(t),\bar\delta\rangle\ge0$，取极限得 $\langle y^\star,\bar\delta\rangle\ge0$ ✓。其余用定理 13.7 与 $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$。$\square$

**注 13.7b（$\Lambda>0$ 单独不够；本文自己的实例就是反例）** 定理 13.7 的恒等式里**两个因子都要正**。$\Lambda(y^\star)>0$ 只说明"顶点吸引"，$\langle y^\star,\bar\delta\rangle$ 的符号是独立的。§13.6.1 的 $120^\circ$ 池就是反例：在**吸引顶点** $e_0$ 上 $y^\star=0.7085777967$、$\Lambda(y^\star)=+0.1693942176>0$，但

$$
\langle y^\star,\bar\delta\rangle=-1.853702,\qquad \Psi_a(y^\star)=-0.31400643,
$$

于是 $Q/\|\nabla J\|^2\to-\infty$（首项闭式给 $-0.31400643/(\varepsilon^{1/2}G(y^\star))=-609$（$\varepsilon=10^{-8}$，$G=5.15438267$）；实测 $-678.67$，差 $-69.5$ 是合法的 $O(1)$；$10^{-2}/10^{-4}/10^{-6}$ 依次 $-0.68/-6.79/-67.87$）。**因此"在每一个吸引顶点附近 $Q\ge c\|\nabla J\|^2$ 对每个 $c>0$ 都自动成立"这句话是假的**（它曾是第四轮摘要的措辞，`review-r4.md` §2.2 的草案本身有此错）。正确措辞必须带"沿 $J$ 不减的轨迹"与 $\langle y^\star,\bar\delta\rangle>0$ 两个条件。`experiments/r5_checks.py` §A 复算这组数。

**注 13.7c（$\langle y^\star,\bar\delta\rangle=0$ 不是空集）** 该方程在参数空间是**余维 1**、可达的：$4000$ 组随机池里能找到稳定平衡点 $y^\star$ 带 $\Lambda=0.091911$ 而 $\langle y^\star,\bar\delta\rangle=-1.6\times10^{-5}$。所以在那一张参数面上，定理 13.7 的主项消失，比值的行为需要下一阶分析——这也是猜想 13.7‴′ 里"近失全部退化"的另一个来源。

**推论 13.7‴**（这条路线的**局部**机制已死） 由推论 13.7″，任何**只用该不等式在顶点邻域内的局部信息**来排除严格次优顶点的论证必然失败：在 $\langle y^\star,\bar\delta\rangle>0$ 的吸引顶点近旁该不等式对每个 $c$ 都成立，而在 $\langle y^\star,\bar\delta\rangle<0$ 的吸引顶点近旁它**反向**成立（$Q<0$），所以它不能区分顶点的最优性。**这不需要任何反例。** 注意与猜想 13.7‴′ 的关系：后者问的是**全局**一致常数 $c$ 是否存在，与"局部信息必败"并不冲突——**局部盲**与**全局可否**是两个命题（第四轮把它们写成互斥的两句话，是错的）。正确的判据是定理 13.4 的"约化流稳定平衡 $+\ \Lambda>0$"，它显式用到顶点图的几何。

---

### 13.5.2 13.6′（第三轮的"定理"）降级为**显式数值实例**

**实例 13.6′（numerical，不是定理）** 存在 pool 与初始点，使

$$
Q_\theta\ \ge\ 0.208\,\|\nabla J_\theta\|^2\quad\text{沿整条轨迹成立},\qquad\text{而}\ \pi(t)\to e_1,\ \ \bar r(1)<\max_a\bar r(a).
$$

**数据**（`experiments/r4_checks.py` §B、§C）：$|A|=3$、$K=3$、$G=3$、$\mu=(0.2285926,\,0.28244853,\,0.48895887)$、$r_1=(-1,1,1)$、$r_2=(3,-4,2)$、$r_3=(-1,2,-4)$，故 $\bar r=(0.12979412,\,0.07671622,\,-1.16234582)$，$\arg\max=e_0$，$e_1$ 严格次优（gap $=0.05307790$）。从 $\pi(0)=(0.4,0.3,0.3)$ 积分 $\dot\pi=\Pi F$（RK4，步长随 $\min\pi$ 自适应）：

1. $\pi(t)\to e_1$；
2. $J$ 从 $-0.27377$ **单调增**到 $0.07671622=\bar r(1)$；
3. 沿轨迹在 $\|\nabla J\|^2>10^{-9}$ 的段上 $Q/\|\nabla J\|^2$ 的**下确界** $=0.20825$（在 $t=0$ 取到），**上确界** $=+\infty$（由定理 13.7 在顶点处发散，不是有限数 $48.12$；第三轮把"某采样时刻的极大"当成了上确界）；
4. 机制：$e_1$ 图的约化流有**稳定**内部平衡点 $y^\star=0.532355750024$、$\varphi'(y^\star)=-0.07786307$、$\Lambda(y^\star)=0.348096622389>0$，故定理 13.4 给出吸引与速率 $4/\Lambda^2t^2=33.011129/t^2$。

**这一条是数值实例，不是定理**（`review-r4.md` §2.4）：它是一次浮点轨迹积分加一个区间的**观测**，没有区间算术证书，也没有"$\{Q\ge0.208\|\nabla J\|^2\}$ 关于流正向不变"的论证。**要把它变成定理**：取轨迹的一个管状邻域 $K$，用区间算术验证 $K$ 正向不变且 $\inf_KQ/\|\nabla J\|^2>0$（本质只需 $t\in[0,T]$ 的有限段），$t\ge T$ 段由定理 13.7 的渐近式接管（$\Psi_a(y^\star)=0.191865>0$ 已由上面第 4 条给出，故该段自动成立）。**难度低（1–2 天）**，本轮没做，如实标注。

**§13.5.2b 修正：$Q/\|\nabla J\|^2$ 的负集是 $\operatorname{int}\Delta_3$ 的*开*子集，不是零测集。** 第三轮原文写"负集只在 $\pi_2=0$ 这条边上（零测）"——**这句话是错的，而且被同一段自己脚本的上一行输出反证**（那行已经打印了内部网格最小值 $-8.35$）：

| 内部网格（$\pi\in\operatorname{int}\Delta_3$） | $\min Q/\|\nabla J\|^2$ | 位置 |
|---|---|---|
| $n=150$ | $-8.348410$ | $(0.33333,\,0.66,\,0.00667)$ |
| $n=400$ | $-14.867758$ | $(0.115,\,0.8825,\,0.0025)$ |
| $n=800$ | $-21.427708$ | $(0.055,\,0.94375,\,0.00125)$ |

（`r4_checks.py` §B，$G=3$，$Q$ 含 $\kappa_G$。）在 $(0.245,0.75,0.005)$ 处比值 $=-10.040577$；它的六个 $10^{-3}$ 邻居全部为负（$-8.82$ 到 $-11.17$），故负集**含内点**；网格加密时最小值持续下降。边上的值是 $-77.48$（$\pi=(0.995,0.005,0)$）与 $-18.22$（$\pi=(0.9,0.1,0)$）。

**结论**：这个 pool 的负集是一个大的内部开集，实例 13.6′ **只能是 trajectory-wise 的陈述**。第三轮"全局版没被推翻的唯一论据"因此不成立——但这**不是**"全局版已假"的证据；恰恰相反，全局版至今既未证明也未反证。

---

### 13.5.3 猜想 13.7‴′（字面的全局版；本轮从"已假"改回"开放"）

**猜想 13.7‴′（global positivity $\Rightarrow$ optimality）** 设存在常数 $c>0$ 使

$$
Q_\theta\ \ge\ c\,\|\nabla J_\theta\|^2\qquad\text{对一切}\ \theta\in\mathbb R^{|A|},
$$

则 $\pi(t)$ 收敛到 $\bar r$ 的最优顶点。

**可操作形式（由定理 13.7）** 因为 $Q/\|\nabla J\|^2\sim\varepsilon^{-1/2}\Psi_a/G$，猜想等价于

$$
\Psi_a(y)\ \ge\ 0\ \text{于每个顶点图}\ \Delta_{|A|-2}\ \text{上} \ \Longrightarrow\ \text{唯一吸引的顶点是最优的}.
$$

**证据与状态**（`r4_checks.py` §F）：
- $3000$ 组随机 pool（$|A|=K=3$、$G=3$）：$648$ 个"非退化且稳定的严格次优顶点图"，其中 $172$ 个在 $40\times40$ 粗网格上比值全正；最好者的网格最小值 $+0.839$（$y^\star=0.0112$），**细分后全部失败**，而且这些池的轨迹实际都收敛到最优顶点。**没有找到全局反例。**
- 结构上说得通：$\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$，故猜想的假设在**每个**吸引顶点（$\Lambda>0$、且 $J$ 从下方逼近使 $\langle y^\star,\bar\delta\rangle>0$）附近自动成立一部分；真正被约束的是**非吸引**顶点与 $\Psi_a$ 在图的边界上变号的可能。
- 反向搜索的分布：$400$ 组 pool 中"有吸引的严格次优顶点"的图，$\langle y^\star,\bar\delta\rangle>0$ 的 $21$ 个、$<0$ 的 $75$ 个——后者**已经违反猜想的假设**，不构成反例。
- **状态：猜想（既未证明，也未用 $3000$ 组随机池推翻）。** 第四轮明确**不**写"全局版已假"。

**第六轮追加（靶向搜索失败，降级为 Open Question + 失败证据）** 按 `reviews/sage-a3.md` Q3 的"靶向构造"路线做了一个定向搜索，目标是**反例**（若成立则"$\Psi_a\ge0$ 不足以保最优"）：固定 $\bar\delta=(+1,-1)$、$y_{\rm crit}=\frac12$、目标 $y^\star=\frac34$，要求 (i) $3h_1(\tfrac34)=h_2(\tfrac34)>0$ 且横截稳定、(ii) $h_2(0)<0$、(iii) $\min_{y\in[0,1]}\Psi_0(y)\ge0$。结果：$2\times10^4$ 个随机 $(\mu,\Delta)$ 中 $4136$ 个满足"$|\varphi(3/4)|<0.05$ 且 $\Lambda(3/4)>0.05$"，但其中**满足 (iii) 且 $y^\star$ 真稳定（$\varphi'<0$、$\Lambda>0$）的池：$0$ 个**。所以 $K=3$ 上这三个条件看起来是**余维 $\ge1$** 的（我的判据：要么需要 $K\ge4$ 个 prompt，要么猜想为真）。**状态从"猜想"改为 Open Question**，并把可操作判据的措辞收紧为：**$\Psi_a\ge0$ 只是必要条件，既未证充分、也未证必要**。（脚本 `experiments/r6_p11_search.py` 记录该搜索；$20000$ 池、$4136$ 候选的筛选方式写在脚本注释里。）

---

### 13.5.4 注 13.6a（第三轮已证：第二轮的不等式是假的）

第二轮写的是 $\|\nabla J\|^2\ge\varepsilon^2\mathrm{gap}^2$（$\mathrm{gap}=J^*-\bar r(a)$）。取 $\bar r=(0,10,-10)$、$y=(\tfrac12,\tfrac12)$、$\pi=(1-\varepsilon,\tfrac\varepsilon2,\tfrac\varepsilon2)$：$\bar\delta=(-10,10)$，故 $\langle y,\bar\delta\rangle=0$、$\sum_by_b^2\bar\delta_b^2=50$，即 $G=50=\tfrac12\mathrm{gap}^2$，于是 $\|\nabla J\|^2=\tfrac12\mathrm{gap}^2\varepsilon^2+O(\varepsilon^3)<\mathrm{gap}^2\varepsilon^2$。平台情形 $\bar r=(0,0,10)$、$y=e_1$、$\pi=(1-\varepsilon,\varepsilon,0)$：$G\equiv0$，$\|\nabla J\|=0$ 而 $\mathrm{gap}=10$。**旧证明的第二步也有独立错误**：由 $c\|\nabla J\|^2\le\dot J\le\|\nabla J\|\|F\|\le C\varepsilon^{3/2}$ 得到的是 $c\|\nabla J\|\le C\varepsilon^{1/2}$，与 $\|\nabla J\|\ge c'\varepsilon$ 合并只给 $\sqrt\varepsilon\le C/(cc')$，即 **$\varepsilon$ 有上界**，不构成矛盾（第二轮写成了 $\varepsilon\ge(c\,\mathrm{gap}^2/C)^2$，方向错）。

**注 13.6b（正确的是什么；$\iff$ 已改为 $\Longleftarrow$）** 正支的可证内容是定理 1.2(a)：$J$ 单调不减、$\int_0^\infty\|\nabla J\|^2\,\mathrm dt\le(J^*-J_0)/c$、Barbalat 给 $\|\nabla J\|\to0$ 与 $\omega$-极限 $\subset\{\nabla J=0\}$（**不需要** Łojasiewicz，见 §13.7 末）。**顶点是否被吸引**由定理 13.4 判定：稳定平衡 $y^\star$ 且 $\Lambda(y^\star)>0$ $\Rightarrow$ $e_a$ 吸引；若 $\Lambda(y^\star)<0$ 则 $\varepsilon$ 在 $\tau$ 中不减，$e_a$ 不吸引。**反向只在 $|A|=3$ 成立**（注 13.4'''）。

**注 13.6c（平台引理的状况）** 若 $\operatorname{supp}(y^\star)$ 落在平集 $\{\bar r=\bar r(a)\}$ 上，则 $G(y^\star)=0$，定理 13.7 的展开退化；此时 $\varepsilon$ 的方程是三阶的。$|A|\le3$ 时可以用 $J\le\bar r(a)$（由 $Q\ge0$ 与 $\pi(t)\to e_a$ 得出）逐一排除：$|A|=2$ 时平集非空 $\Rightarrow\bar r$ 常数 $\Rightarrow$ gap $=0$；$|A|=3$ 时若只有一个 $b$ 满足 $\bar\delta_b=0$，则 $J=\bar r(a)+\pi_c(\bar r(c)-\bar r(a))>\bar r(a)$（$c$ 是唯一的外动作，且严格次优迫使其 $\bar r(c)>\bar r(a)$），与 $J\le\bar r(a)$ 矛盾；若有两个，则 $\bar r$ 常数。**$|A|\ge4$ 时 $y^\star$ 可以有二元素支撑的真子集，这一支未解决**，如实记在 §13.8。这也是猜想 13.7‴′ 里"近失全部退化（$y^\star\to0/1$）"的来源。

## 13.6 $|A|=3$：一维横截流的完全分类与显式实例

**命题 13.8**（$|A|=3$ 的横截流） $|A|=3$ 时 $\Delta_2\cong[0,1]$、$y=(y_1,1-y_1)$，命题 13.2 的横截流为一维自治 ODE

$$
\frac{\mathrm dy_1}{\mathrm d\tau}=-y_1(1-y_1)\bigl(y_1h_1(y_1)-(1-y_1)h_2(y_1)\bigr)+O(\varepsilon)
$$

（$y_2=1-y_1$）。因此（取 $\varepsilon\to0$ 的极限系统）：

1. 不存在周期轨（一维自治流 + 单调性），每条轨道单调收敛到某个平衡点；
2. 设 $y^\star$ 是极限点，则 $\Lambda(y^\star)>0$ $\Rightarrow$ $e_0$ 沿该轨道吸引（定理 13.4；**反向只在 $|A|=3$ 时成立**，见注 13.4'）；
3. 平衡点方程 $y_1h_1(y_1)=(1-y_1)h_2(y_1)$ 是一个单变量代数方程；加上两个端点 $y_1=0,1$，共至多有限个候选。

**注 13.8'（与 sage 版分类的差别）** 由于 $h_b$ 只通过 $s_q(y)=\sqrt{y_1\Delta_{q,1}^2+(1-y_1)\Delta_{q,2}^2}$ 依赖 $y$，两种候选流的平衡点方程不同：sage 的 replicator 平衡要求 $h_1=h_2$，本文的平衡要求 $y_1h_1=(1-y_1)h_2$。在 §13.6.1 的实例上二者给出不同的极限点，而数值支持本文的版本（注 13.2''）。

### 13.6.1 实例：定理 11.5 的 $120^\circ$ 反例收敛到**最差**顶点（局部定理 13.9 $+$ 全局定理 13.9′）

数据（`proof/11` §11.5，改用成正比的有理数奖励，见 `proof/15` §15.4）：$|A|=3$、$\pi$ 均匀、$\mu=(\frac12,\frac3{10},\frac15)$、
$r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=10(-1,0,1)$。$\bar r=\sum_q\mu_qr_q=(-\frac{3}{2},-\frac{1}{5},\frac{17}{10})$，故 $J^*=\frac{17}{10}$ 在动作 $2$、$J_{\min}=-\frac32$ 在动作 $0$。**目标是算法收敛到最差动作 $0$。**

**命题 13.9** 设 $\pi(0)$ 在 $e_0$ 的某个邻域内（$\varepsilon(0)$ 充分小、$y_1(0)$ 有正下界且 $\le1-\delta$）。则沿命题 13.2 的约化流：横截流有**唯一**内部平衡点 $y_1^\star=0.70857780\ldots$，且

$$
y_1<y_1^\star\Rightarrow \varphi>0,\qquad y_1>y_1^\star\Rightarrow\varphi<0,\qquad \Lambda(y)>0\ \text{于}\ [0,1-\delta],
$$

其中 $\Lambda(y^\star)=0.16939422\ldots$。因此 $y\to y^\star$、$\varepsilon\downarrow0$、$\pi(t)\to e_0$，且

$$
1-\pi_0(t)\ \sim\ \frac{4}{\Lambda(y^\star)^2\,t^2}=\frac{139.4\ldots}{t^2}.
$$

**证明与验证（第三轮重做，逐项可复跑）**：(a) $\varphi$ 在 $[10^{-6},1-10^{-6}]$ 上只有**一个**变号点 $y_1^\star=0.7085777967$，且 $\varphi'(y_1^\star)=-0.033409\ne0$；符号模式为 $\varphi>0$ 于 $(0,y^\star)$、$\varphi<0$ 于 $(y^\star,1)$（`experiments/r4_checks.py` §E4，$2\times10^4$ 点网格 + 二分；第三轮的数字逐位一致）。(b) $\Lambda(y^\star)=0.1693942176>0$；$\Lambda$ 在 $(0,1)$ 上的最小值 $7.5\times10^{-10}$ 只在 $y_1\to1$ 取到（$\Lambda(e_1)=0$，见注 13.9'），而 $y_1>y^\star$ 时 $\varphi<0$，故轨迹的正向部分单调靠近 $y^\star<0.71$、不进入 $\Lambda$ 退化的角点。(c) 于是引理 13.3 与定理 13.4 给出结论。$\square$

**注 13.9a（$\Lambda$ 退化角点不构成缺口）** $\Lambda\to0$ 只在 $y_1\to1$；而 $\varphi(y_1)<0$ 在 $(y^\star,1)$ 上恒成立，故 $y_1(0)<1$ 的轨迹 $y_1$ 单调下降、永不进入 $[1-\delta,1]$。第二轮脚本报的「$5$ 个未判定盒子」全部落在 $y_1\to0$ 与 $y_1\to1$（$\varphi$ 在那里线性/二次消失）；第三轮改用「符号模式 $+$ 单调性」陈述，端点的退化恰好是 $\varphi<0$ 于 $(y^\star,1)$ 的来源，不需要逐盒判定端点。

**注 13.9'（$\Lambda(e_1)=0$ 的机制）** 在 $y=e_1$（即 $\pi\approx\varepsilon$ 于动作 $1$、其余质量在动作 $0$）：$s_q=|Δ_{q,2}|$，$h_1(e_1)=(1-\frac1G)\sum_q\mu_qΔ_{q,1}/|Δ_{q,1}|$，而本例中 $Δ_{1,1}=2,Δ_{2,1}=-1,Δ_{3,1}=-10$，故 $h_1(e_1)=\frac23(\frac12-\frac3{10}-\frac15)=0$，于是 $\Lambda(e_1)=2h_1(e_1)=0$。这是"三个 prompt 对动作 $1$ 的偏好恰好抵消"的退化点：径向速率的一阶项为零，需要三阶分析。它不影响本实例（$y$ 被推离 $e_1$），但说明 $\Lambda$ 的**正性不是普遍成立的**。

**注 13.9''（命题 13.9 是局部定理；全局版是定理 13.9′）** 命题 13.9 的前提是 $\pi(0)$ 已在 $e_0$ 的奇异邻域内（$\varepsilon(0)$ 充分小、$y_1(0)\le1-\delta$）。**第二轮的摘要与 §1.6(iv) 把这个前提丢了**，写成「显式实例确实收敛到最差顶点」；第三轮已改回条件形式。**第四轮进一步**：§13.9 的定理 13.9′ 把这个邻域前提完全去掉（任意内点），代价是依赖角点引理 13.14（未证，见 §13.9.3）。因此本实例现在的状态是：**局部无条件（命题 13.9）$+$ 全局除一条不等式外严格（定理 13.9′）**。

---

## 13.7 注（为什么 `review-r2.md` 的 Łojasiewicz 路线不成立）

`review-r2.md` P1-1 建议：$J$ 解析 + 轨迹相对紧 + Łojasiewicz $\Rightarrow$ $J(\pi(t))\to J^*$、$J^*-J=O(t^{-1/(2(1-\rho))})$。**作为一般论证这是不成立的**，理由有三条，且都与本问题的结构有关：

1. **流的静止点 $\ne$ $J$ 的临界点。** 由 $\Pi F=0$ 且 $F=\Pi(\cdot)\perp\mathbf 1$ 得 $F=0$，即 $\sum_q\mu_qv_q=0$；而 $\nabla J=0$ 是 $\sum_q\mu_q\sigma_qv_q=0$。二者是不同的方程：前者不带尺度、后者带。取 §13.6.1 的实例在 $\theta=0$：$\nabla J=(-1.837,-0.245,2.082)\ne0$ 而 $F=(0.1225,-0.0816,-0.0408)\ne0$，两集合互不包含（数值上可验证存在 $F=0$ 而 $\nabla J\ne0$ 的点，例如 $\mu$ 取 $\propto1$ 时的零 drift 点）。因此"$\omega$-极限是 $\nabla J$ 的临界点"这一步在本流上**没有依据**；把它当已知事实会得到错误的结论（在反学习实例里 $\omega$-极限恰恰是 $J$ 的**最差**顶点）。
2. **$\|\dot\pi\|$ 与 $\|\nabla J\|$ 在边界不可比。** 梯度型 Łojasiewicz 论证需要 $\|\dot\pi\|\le C\|\nabla J\|$（"gradient-like"）。这里 $\|\nabla J\|=O(\varepsilon)$（命题 13.6）而 $\|\dot\pi\|=\|\Pi F\|=\Theta(\sqrt\varepsilon)$（命题 13.2(1)），比值 $\to\infty$。这正是归一化在顶点附近把梯度**放大**（相对 $J$）的表现，也是"$t^{-2}$ 而不是指数收敛"的同一件事。
3. **速率指数不可迁移。** 即使强行套用，Łojasiewicz 指数 $\rho$ 是 $J$ 在临界点附近的性质，而实际速率的来源是 $\dot\varepsilon=-\Lambda\varepsilon^{3/2}$（命题 13.2(3)），给出 $t^{-2}$；两者不是同一个机制。

**可以救的部分**：若把假设加强为"$\omega$-极限是 $J$ 的临界点且 $\Pi F$ 与 $\nabla J$ 在极限点附近同向"（即 $F=c\nabla J+o(\|\nabla J\|)$，$c>0$），则 Łojasiewicz 论证恢复。这个加强在等尺度（定理 11.3(i)）下**自动成立**（$F=(1-\frac1G)\nabla J/\sigma$），故正支的"等尺度"子情形确实可以用 Łojasiewicz 得到 $J^*-J=O(t^{-1/(2(1-\rho))})$；一般尺度异质的正支则不成立。

---

## 13.8 本文件**不**声称的内容（第四轮重写）

1. **一般 $|A|\ge4$ 的横截流全局收敛未证。** 命题 13.2 的约化对任意 $|A|$ 成立（§13.10 已把它写成一般定理），但"约化流收敛到 $y^\star$"在 $|A|\ge4$ 时需要约化流自己的 Lyapunov 函数；**本文的全局边界结论只到 $|A|\le3$**（一维，单调性免费）。**没有**一般 $|A|$ 的全局 Lyapunov 函数：约化流 $\dot y_b=-y_b(y_bh_b-\langle y^2,h\rangle)$ 比 replicator 多一个 $y_b$ 因子，相对熵一般不再是 Lyapunov（§13.8a）。
2. **反学习分支的全局收敛：定理 13.9′（第五轮重写后不再依赖引理 13.12）**。$120^\circ$ 池上「从任意内点到最差顶点 $e_0$」现在是**无条件定理**——它的五步见 §13.9：① 精确代数证书、② 指标定理 $+$ P–B 三分、③ 两条双曲边精确 $+$ 退化边用引理 13.12′（边胚，一页 Taylor）、④ 两个图表的符号由一维盒证书覆盖（$e_0$ 图的符号模式只有核心区）、⑤ 引理 13.13 排同宿环。**没有任何一条依赖未证的二维不等式。**
3. **正支不能排除次优顶点**：**推论 13.7″/13.7‴ 是定理**（不是反例）——但**须两个因子都正**：沿 $J$ 不减的轨迹逼近吸引顶点且 $\langle y^\star,\bar\delta\rangle>0$ 时该不等式自动成立；$\Lambda>0$ 单独不够（本文 $120^\circ$ 池的 $e_0$ 上 $\langle y^\star,\bar\delta\rangle=-1.8537$、比值 $\to-\infty$，注 13.7b）。第三轮的反例降级为数值实例 13.6′（§13.5.2）。$|A|\ge4$ 的非顶点边界极限仍未排除；$|A|\le3$ 的平台情形见注 13.6c。
4. **$\Lambda$ 可在边界退化**（注 13.4''、13.9'），因此定理 13.4 是"局部/条件"的，不是"闭单纯形上一致"的。定理 13.4 的**反向**未证（注 13.4'''）。
5. **不声称吹起是新工具**：球面吹起是奇摄动/动力系统的标准技术（Arnold；Dumortier–Llibre）。本文件的贡献是**算出正确的约化**（并纠正文献中的版本）、把它接到符号律上、以及**定理 13.7 的结构性结论**。
6. **不声称流量本身是 replicator 流**。由 $F=D\Phi$ 得 $\dot\pi_a=\pi_a\bigl(\pi_a\Phi_a-\langle\Phi\rangle_{\pi^2}\bigr)$（"double replicator"），**不是** $\pi_a(\Phi_a-\langle\Phi\rangle_\pi)$；因为 $\pi^\top F=\langle\Phi\rangle_{\pi^2}\neq0$。第三轮初稿曾误用它，`experiments/r3_checks.py` §H1 打印的偏差 $5\times10^{-2}$ 就是这一误用的数值证据（修正后偏差为 $10^{-17}$）。
7. **不声称 §13.8b 的顶点排除是"严格"的**：第三轮写"严格"，实际是网格符号检查（§13.8b 已改）。

### 13.8a 注（$|A|\ge4$：什么时候约化流有 Lyapunov 函数）

约化流可写成 $\dot y_b=y_bf_b(y)$、$f_b:=\langle y^2,h\rangle-y_bh_b$（仍是 replicator 形状，但"适应度" $f_b$ 依赖 $y$）。于是：

- 若存在 $\Psi$ 使 $f=\nabla\Psi$（欧氏梯度），则 $\frac{\mathrm d}{\mathrm d\tau}\Psi=\sum_by_bf_b\partial_b\Psi=\sum_by_b(\partial_b\Psi)^2\ge0$：$\Psi$ 沿流单调，**对任意 $|A|$**。这是 replicator 方程的标准事实，本文只记录，不声称新。
- 一般情形 $f$ **不可积**：可积性要求 $\partial_cf_b=\partial_bf_c$，而 $h_b=(1-\frac1G)\sum_q\mu_q\Delta_{q,b}/s_q$、$\partial_ch_b=-(1-\frac1G)\sum_q\mu_q\Delta_{q,b}\Delta_{q,c}^2/(2s_q^3)$，交叉项 $\Delta_{q,b}\Delta_{q,c}^2$ 与 $\Delta_{q,c}\Delta_{q,b}^2$ 不对称。因此 $|A|\ge4$ 没有免费的 Lyapunov 函数；本文件不做。

### 13.8b 注（$|A|\le3$ 的顶点表：**网格符号检查**，不是证书）

对 §13.6.1 的 $120^\circ$ 实例，三个顶点图的约化流由 `experiments/r4_checks.py` §E4 全部算出（$\kappa_G$ 含在 $h$ 里）：

| 顶点 | 内部平衡点 | $\varphi$ 的符号 | $\Lambda$ | 结论 |
|---|---|---|---|---|
| $e_0$ | $y^\star=0.7085777967$，$\varphi'=-0.03340870<0$（稳定） | $+$ 于 $(0,y^\star)$，$-$ 于 $(y^\star,1)$ | $\Lambda(y^\star)=0.1693942176>0$；值域 $[7.5\times10^{-10},\,0.800]$ | **吸引**，速率 $4/\Lambda^2t^2=139.400$ |
| $e_1$ | $y^\star=0.3792419526$，$\varphi'=+0.08491280>0$（不稳定） | $-$ 于 $(0,y^\star)$，$+$ 于 $(y^\star,1)$ | 值域 $[-0.533,\,-7.5\times10^{-10}]$，**恒负** | **不吸引**（$\varepsilon$ 在 $\tau$ 中不减） |
| $e_2$ | 无（$\varphi>0$ 恒成立） | 恒 $+$ | 端点 $+0.533$（$y\to0$）、$-0.800$（$y\to1$） | **不吸引**（$y\to0$ 不稳定；$y\to1$ 时 $\Lambda<0$） |

**第三轮的标题「$|A|\le3$ 的顶点排除是严格的」必须收回**（`review-r4.md` §2.4）：$\varphi$ 恰有一个零点与 $\Lambda$ 在 $(0,1)$ 不变号都是 $2\times10^4$ 点网格上的符号检查，不是区间证书；而且它验证的是**一个实例的三个顶点**，不是"$|A|\le3$ 的一般 $e_a$"。正确的说法是：这是**数值**（网格 $2\times10^4$，$\varphi'$ 用中心差分，$\Lambda$ 用闭式），配合定理 13.4 的**条件**结论。

---

## 13.9 定理 13.9′（$120^\circ$ 池的全局收敛；**第五轮重写：引理 13.12 的依赖已删除**）

**定理 13.9′**（第十一轮：速率已扩到全单纯形，见 §13.9.4 的 13.9″） 对 §13.6.1 的 $120^\circ$ 池（$|A|=K=3$、$G=3$、$\mu=(\frac12,\frac3{10},\frac15)$、$r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=10(-1,0,1)$），对**任意** $\pi(0)\in\operatorname{int}\Delta_3$，$\omega(\pi(0))=\{e_0\}$，即 $\pi(t)\to e_0$，且（**定理 13.9″**，§13.9.4）$y(t)\to y^\star$、$1-\pi_0(t)\sim139.400/t^2$。

其中 $y^\star=0.7085777967\ldots$、$\Lambda(y^\star)=0.1693942176\ldots$ 是 $e_0$ 图的稳定平衡点与径向指数。

**证明的骨架（五步）**

**第 1 步（内部无平衡点；精确代数，无条件）** $F=0$ 于 $\operatorname{int}\Delta_3$ 等价于 $\Phi_0=\Phi_1=\Phi_2$。由
$\Phi_a-\Phi_b=(1-\frac1G)\sum_q\mu_q(r_q(a)-r_q(b))/\sigma_q$ 与 $u_q:=\mu_q/\sigma_q>0$，这是线性方程组

$$
2u_1-u_2-10u_3=0,\qquad -u_1+2u_2-10u_3=0,
$$

其解空间是 $\{u_1=u_2=10u_3\}$（秩 $2$，精确）。于是 $\sigma_1:\sigma_2:\sigma_3=\mu_1:\mu_2:\mu_3/10=5:3:20$，即

$$
25\sigma_2^2-9\sigma_1^2=0,\qquad \sigma_3^2-16\sigma_1^2=0 .
$$

在 $\pi=(s,t,1-s-t)$ 上 $\sigma_q^2$ 是二次型，故这是两条**圆锥曲线**：

$$
E_1=-16s^2-118st+16s-91t^2+91t,\qquad E_2=-384s^2-432st+384s-84t^2+84t .
$$

**精确**消元给出 $\operatorname{res}_s(E_1,E_2)(t)=161280000\,t^2(t-1)$，其根只有 $t=0,1$；回代得公共零点只有 $(s,t)=(0,0),(1,0),(0,1)$，即三个**顶点**（`r5_checks.py` §D 与 `r4_checks.py` §E1，全程有理数）。**这一步的充分性是干净的**：两条曲线在 $s$ 方向的**首项系数是常数**（$-16$、$-384$，永不消失），故 $\operatorname{res}(t)\ne0\iff$ 无公共根。

**第 2 步（无闭轨；指标定理 + P–B 三分）** 若存在周期轨 $\gamma\subset\operatorname{int}\Delta_3$，则 $\gamma$ 围成的圆盘 $D\subset\operatorname{int}\Delta_3$（$\Delta_3$ 凸），$\dot\pi$ 在 $\gamma$ 上无零点，故其关于 $\gamma$ 的指标为 $+1$，等于 $D$ 内零点指标之和；第 1 步说没有零点，矛盾。$\square$

**P–B 的正确用法（第四轮漏了这一步，`review-r5.md` §2.5②）** 平面流中 $\omega(x)$ 紧、连通、不变，故（Poincaré–Bendixson）$\omega(x)$ 或是**平衡点**、或是**周期轨**、或是**由平衡点与连接轨构成的 cycle graph**（同宿/异宿环的推广）。指标定理只排第二类，**不排第三类**——所以第 5 步必须补引理 13.13。

**第 3 步（$\omega$-极限不在任何开边上）**
- 边 $\{0,2\}$（$\pi_1=0$）与 $\{1,2\}$（$\pi_0=0$）：由定理 13.5，边上的限制流由 $\sum_q\mu_q\operatorname{sgn}(r_q(a)-r_q(b))$ 决定，本池取值 $+\frac35$ 与 $-\frac25$，**非零**。$\dot\pi$ 在这些边的内点连续且非零，故任何收敛到该点的轨迹都会让 $\dot\pi\to0$，矛盾。
- 边 $\{0,1\}$（$\pi_2=0$）：限制流**恒为零**（该和恰为 $0.5-0.3-0.2=0$），整个开边是平衡点连续统。这里**不需要引理 13.12**（`review-r5.md` §2.5③ 指出）：只需 $s\to0$ 的**边胚**（引理 13.12′，见 §13.9.1）。在紧子区间 $I\ni p^\star$ 与 $s\le s_0$ 上有

$$
\dot p=\dot\pi_0=\tfrac34\sqrt{p(1-p)}\,s\,\bigl(1+sR_0(p)\bigr)+O(s^3),\qquad \dot s=\dot\pi_2=s^2R_2(p)+O(s^3),
$$

故 $\dot p\ge c_Is$、$|\dot s|\le C_Is^2$，于是 $|\mathrm ds/\mathrm dp|\le(C_I/c_I)s$，得 $s\ge s_0e^{-C_I/c_I}>0$——**轨迹不可能逼近边的内点**。$\square$

**第 4 步（$e_1,e_2$ 不是 $\omega$-极限点）**
- **$e_2$**：$e_2$ 图上 $\varphi>0$ 恒成立，故 $y$ 在 $\tau$ 中单调增至 $1$；而 $\Lambda(y)\to-0.800<0$（$y\to1$），故最终 $\Lambda\le-0.4$，于是 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda\ge0.4\varepsilon^{3/2}>0$：$\varepsilon$ 增大，与 $\varepsilon\downarrow0$ 矛盾。
- **$e_1$**：$e_1$ 图上 $\varphi'$（向量场的导数）在唯一零点处为正（排斥），$\Lambda<0$ 于整个 $(0,1)$，故任何 $\varepsilon\downarrow0$ 的轨迹必须让 $y\to1$（$y\to0$ 时 $\Lambda\to-0.533$，同样矛盾）；$y\to1$ 即 $\pi_2/\pi_0\to0$，于是轨迹最终进入 $\{\pi_2\le\pi_0/100\}$。但由引理 13.12′，在该带内 $\dot\pi_0>0$（只要 $s$ 足够小），故 $\pi_0$ 单调增、不可能 $\to0$，矛盾。$\square$

**第 5 步（结论）** $\Delta_3$ 紧且正向不变，故 $\omega(\pi(0))\ne\varnothing$。由第 1–4 步，$\omega$-极限集不含内部点、不含开边点、不含 $e_1,e_2$，故（P–B 三分）它要么 $=\{e_0\}$、要么是含 $e_0$ 的 cycle graph。**后者不可能**：由引理 13.13（§13.9.2），$e_0$ 的盆地含 $e_0$ 的一个相对邻域且正向不变，而同宿环的 $\alpha$、$\omega$-极限都在 $e_0$ 上、其连接轨必然穿过该邻域并再离开——与盆地的不变性矛盾。故 $\omega(\pi(0))=\{e_0\}$，即 $\pi(t)\to e_0$。速率由定理 13.4（$y^\star$ 稳定、$\Lambda(y^\star)>0$）给出。$\square$

**注 13.9a（这条定理现在的欠账清单；第六轮终版）** ① 是**精确代数证书**（结式，充分）；② 是指标定理 $+$ P–B（在 $\tau$ 吹起坐标里做，见 §13.9.3）；③ 的两条双曲边是精确的，退化边用**引理 13.12′**（一页 Taylor，$\sup|\partial_s^2|$ 在紧集上有界，无计算机）；④ 的**三个图表全部证书化**：$e_1$ 图 $\Lambda<0$ 与 $e_2$ 图 $\varphi>0$ 各由 $862$ 盒一维区间算术 $+$ 端点 Taylor 壳通过，$e_0$ 图符号模式由**引理 13.A** 的结式 $+$ 精确 Sturm 判定（$P=81y(y-1)Q_4$，$Q_4$ 在 $(0,1)$ 恰 $3$ 实根、其中只 $1$ 个使原式变号）；**真根/增根过滤现在是证书**（第八轮，`review-r7.md` §5）：隔离区间取 sympy 的**有理**端点上界，$G$ 的符号由 `isqrt` 给出的**有理平方根界**逐项定向舍入判定（$\lfloor\sqrt{mn}
floor/n\le\sqrt{m/n}\le(\lfloor\sqrt{mn}
floor+1)/n$，`sqrt_rat_bounds`），不再用 60 位数值 $+$ 人为容差 $10^{-50}$；⑤ 由引理 13.13′ 补上（第七轮二分形式）：**(A)** $\varphi\le-c_0$ 于紧集、**(B)** 角点且 $\varepsilon\not\to0$ 由边胚 13.12′ 排除、**(C)** 角点且 $\varepsilon\to0$ 即收敛到 $e_0$。三支穷尽，**13.13′ 不再依赖 13.14**。**因此 $\omega$-极限无欠账；速率在 (H-corner) 下无欠账**（第十一轮给出 13.9″；第八轮指出它依赖角点，见 §13.9.4 与 §13.9.5）。（第四轮写的"唯一缺口是引理 13.12"不准确，`review-r5.md` §2.5④；第六轮又补上了 13.13′ 的角点依赖，`review-r6.md` §3。）

---

### 13.9.1 引理 13.12′（边胚；**取代第四轮的引理 13.12**）

**引理 13.12′**（边 $\{0,1\}$ 的胚） 记 $\pi=(p,1-p-s,s)$，$p=\pi_0$、$s=\pi_2$。对每个紧区间 $I\subset(0,1)$ 存在 $s_0>0$ 与 $C_I>0$，使对一切 $p\in I$、$s\in(0,s_0)$，

$$
\Bigl|\dot\pi_0-\tfrac34\sqrt{p(1-p)}\,s\Bigr|\le C_Is^2,\qquad |\dot\pi_2|\le C_Is^2 .
$$

更精确地（`experiments/r5_checks.py` §B，sympy 精确推导）：

$$
\frac{\dot\pi_0}{s}=\tfrac34\sqrt{p(1-p)}\bigl(1+s\,R_0(p)\bigr)+O(s^2),\qquad \frac{\dot\pi_2}{s^2}=R_2(p)+O(s),
$$

$$
R_0(p)=\frac{189-64p}{80\,p\,(p-1)},\qquad R_2(p)=\frac{3(3-10p)}{40\sqrt{p(1-p)}} .
$$

**证明** 由 §13.6 的精确方差恒等式 $\sigma_q^2=p(1-p)d_q^2+s\,e_q(e_q-2pd_q)-s^2e_q^2=\sigma_q^2\big|_0+s\,\partial_s\sigma_q^2\big|_0+O(s^2)$，其中 $\sigma_q^2|_0=p(1-p)d_q^2$、$\partial_s\sigma_q^2|_0=e_q(e_q-2pd_q)$。于是 $\sigma_q^{-1}$ 及其各阶 $s$-导数在 $I\times[0,s_0]$ 上一致有界，$\Phi_a$ 与 $\dot\pi$ 作为 $(p,s)$ 的 $C^2$ 函数在紧集上 Taylor 展开即得。系数 $R_0,R_2$ 由 $\dot\pi_0/s$ 与 $\dot\pi_2/s^2$ 在 $s=0$ 的值与一阶导数算出。$\square$

**核对** $R_2$ 复现 `experiments/r4_checks.py` §E3 的全部数值：$c(0.05)=+0.8603$、$c(0.1)=+0.5$、$c(0.3)=0$、$c(0.5)=-0.3$、$c(0.7)=-0.6547$、$c(0.9)=-1.5$（`r5_checks.py` §B 逐点打印）。$R_0$ 与 $R_2$ 在 $p\to0,1$ 处按 $1/p$ 与 $1/(1-p)$ 发散（$R_0\sim-189/(80p)$、$R_0\sim-1.5625/(1-p)$；$R_2\sim 9/(40\sqrt p)$、$R_2\sim-\frac{21}{40\sqrt{1-p}}$），**故"紧子区间 $I$"是必要的**——而 $\omega$-极限是开边内点正好给出这个条件。

**为什么这就够了** 第 3 步只用 $s\to0$ 的胚：$\dot p\ge c_Is$ 与 $|\dot s|\le C_Is^2$ 给出 $|\mathrm ds/\mathrm dp|\le(C_I/c_I)s$，从而 $s$ 有正下界。**第四轮那条二维全局不等式（引理 13.12）在证明里根本不需要**；`r5_cert.py` 里失败的 $6424$ 个二维区间盒也一并作废（该文件保留作为"朴素区间算术在 $\Phi_0,\Phi_1$ 相消上失效"的记录）。

**注 13.9b（若有人仍想证那条二维不等式）** 它在 $10^5$ 个格点上成立（最坏归一化值 $+0.1735$），$s\to0$ 侧的胚有上面的闭式；但**本文不把它当作已证**，也不再需要它。

---

### 13.9.2 引理 13.13′（$e_0$ 的局部横截捕获；**第五轮重排：消除循环依赖**）

> **依赖顺序（第五轮重排）**：引理 13.A 是 §13 开头的**纯一维代数命题**（$\varepsilon=0$ 时 $\varphi$ 的符号模式，由结式 $+$ 精确 Sturm 证明），不依赖任何二维流。下面 13.13′ 只引用 13.A 的 $e_0$ 图那一行，13.9′ 的第 ⑤ 步再引用 13.13′。**依赖链是 13.A $\to$ 13.13′ $\to$ 13.9′，没有环。**

**引理 13.13′**（$e_0$ 的局部横截捕获；**第七轮改写为二分形式，不依赖 13.14**）

> **依赖顺序**：引理 13.A（纯一维代数，Sturm 证书）$\to$ 引理 13.13′ $\to$ 13.9′。**13.13′ 只再引用引理 13.12′（边胚）**；它**不**引用引理 13.14（角点二次排斥）——后者只用于**速率**的 scope 讨论。

**引理 13.13′** 设引理 13.A 成立（$e_0$ 图：$y^\star$ 是唯一零点、$\varphi'(y^\star)<0$、$\varphi<0$ 于 $[y^\star,1)$、$\Lambda(y^\star)>0$）。固定 $\delta_0\in(0,1-y^\star)$。则存在 $\delta_\varepsilon>0$，使任何在 $y=1-\delta_0$ 处进入 $\{0<\varepsilon<\delta_\varepsilon\}$ 的轨迹都满足 $y\to y^\star$、$\varepsilon\to0$。**特别地，$e_0$ 的盆地含相对邻域。**

**证明（三支穷尽）** 设 $\pi(t)$ 是一条离开 $e_0$ 邻域又回来的轨道（同宿候选）。它在 $e_0$ 图的坐标里，$y$ 只能走三条路：

**(A) $y$ 留在紧集 $[y^\star+\delta_0/2,\,1-\delta_0]$ 上离开。** 由引理 13.A，$\varphi\le-c_0<0$ 于此紧集（端点取**固定** $\delta_0>0$，不进角点区）。于是 $\dot y=\sqrt\varepsilon(\varphi+O(\sqrt\varepsilon))$（$\tau$-时间）在 $\varepsilon$ 小时 $\le-\frac12c_0<0$，$y$ 在 $T_0=O(\ln(1/\delta_0))$ 的 $\tau$-时间内降到 $y^\star+\delta_0/2$；期间 $\log\varepsilon$ 只变有界量（$|\Lambda|\le\Lambda_{\max}$ 于该紧集，只需**上界**）。进入 $[y^\star-\nu,y^\star+\nu]$ 后被双曲吸引子捕获——**不可能再回到 $y>1-\delta_0$** ✓。

**(B) $y$ 沿角点 $y_2\to0$ 离开，且 $\varepsilon\not\to0$。** 取子列 $\varepsilon\ge\varepsilon_0>0$。则 $\pi_2=\varepsilon y_2\to0$、$\pi_0=1-\varepsilon\le1-\varepsilon_0$、$\pi_1=\varepsilon(1-y_2)\ge\varepsilon_0/2>0$：$\omega$-极限含边 $\{0,1\}$ 的**内点**。由引理 13.12′（边胚，$s$ 有正下界），**不可能** ✓。

**(C) $y$ 沿角点 $y_2\to0$ 离开，且 $\varepsilon\to0$。** 则 $\pi_0=1-\varepsilon\to1$，即 $\pi(t)\to e_0$ 本身——不是"离开"，与假设矛盾 ✓。

三支穷尽，故不存在同宿环，$e_0$ 的盆地含相对邻域 ✓。$\square$

**注 13.13c（为什么 (B)(C) 就够了，不需要壳内增长）** (B) 与 (C) 合起来覆盖了"$\varepsilon$ 是否有正下界"的全部可能，**不涉及** $y_2$ 与 $\sqrt\varepsilon$ 的相对大小。所以**壳 $y_2\lesssim\sqrt\varepsilon$ 的定量行为与 13.13′ 无关**——第七轮之前把 13.14 塞进证明是多余的。（13.14 现在只用来支撑"速率"的 scope：它说明角点不会被轨道"卡住"，从而使 $y\to y^\star$ 更可信，但不构成 13.13′ 的假设。）

**推论（无同宿环）** 若 $\omega(\pi(0))$ 是含 $e_0$ 的 cycle graph，则其连接轨以 $e_0$ 为 $\alpha$-极限，必在某个 $y\le1-\delta_0$ 处离开 $e_0$ 邻域并再回来。(A)(B)(C) 三支都排除"再回来"，故同宿环不存在，第 ⑤ 步只剩 $\omega=\{e_0\}$。

**注 13.13a（第五轮删掉的两处）** ① 原 13.13 用了"$y_1>1-\delta$ 时 $\varphi<0$ 使 $y_1$ 下降"，这又回头用了 $\varphi$ 的全域符号——**这就是循环依赖**，本轮把它换成引理 13.A 这个已证的独立命题。② 原证明的入口截面取在 $1-y=O(\varepsilon)$ 附近；本轮改成**固定 $y=1-\delta_0$、$\varepsilon\to0$** 的截面，并在 (B)(C) 里单独处理角点。

---

### 13.9.3 注（P–B 的去奇异化：在 $\tau$ 吹起坐标里做；`review-r6.md` §4 欠账 A）

**问题**：$\dot\pi=\Pi F$ 在顶点附近**不 Lipschitz**——$\sigma_q=\Theta(\sqrt\varepsilon)$ 使 $F=O(\varepsilon^{-1/2})$，而 $\dot\pi=O(\sqrt\varepsilon)$，即 $\dot\pi$ 在顶点处只有 **Hölder-$1/2$** 连续。Poincaré–Bendixson 与 $\omega$-极限的连通性论证需要轨道的**唯一性**（或至少需要 $\omega$-极限集是不变集）。

**解法（两步）**

(1) **内部区域**：在 $\Delta_3$ 去掉三个顶点的开集上，$F$ 光滑（$\sigma_q>0$），P–B 直接可用。

(2) **顶点邻域**：改用命题 13.2 的吹起坐标 $(\varepsilon,y)$ 与吹起时间 $\tau$（$\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$）。命题 13.2(4) 说

$$
\frac{\mathrm dy_b}{\mathrm d\tau}=-y_b\bigl(y_bh_b(y)-\langle y^2,h\rangle\bigr)+O(\varepsilon),\qquad \frac{\mathrm d\log\varepsilon}{\mathrm d\tau}=-\Lambda(y)+O(\sqrt\varepsilon),
$$

其右端在 $(y,\varepsilon)$ 上是**光滑**的（$h_b$ 只通过 $s_q(y)=\sqrt{\cdot}$ 依赖 $y$，而 $s_q>0$ 于 $\operatorname{supp}y$ 的邻域，由 (H0)）。于是：

- 在 $\varepsilon>0$ 的每个紧子带上，吹起流是 $C^1$ 的，P–B 适用；
- 吹起坐标与 $\pi$ 坐标的变换在 $\varepsilon>0$ 上是微分同胚，故 $\omega$-极限集的"连通 + 不变"在两个坐标里等价；
- 顶点本身对应 $\varepsilon=0$，它是吹起流的**不变面**（$\varepsilon=0$ 上 $\mathrm d\varepsilon/\mathrm d\tau=0$），而 $\omega$-极限包含顶点 $=$ 吹起流的轨道趋于该面。

**因此**：本文所有 P–B 论证（第 ② 步的三分、第 ⑤ 步的 cycle graph）都理解为**在 $(y,\varepsilon)$ 坐标里对 $\varepsilon>0$ 的紧子带做**，顶点作为 $\varepsilon\to0$ 的极限点单独处理。这样不需要 $\dot\pi$ 在顶点的 Lipschitz 性。

**注 13.9.3a** 这一步不改变任何结论，只是把"P–B 适用"的论证补上；它也是 §13.13 第 3 步的引用对象。

---


### 13.9.4 定理 13.9″（全单纯形速率，**在 (H-corner) 下**；第八轮修正）

> **第八轮审查（`review-r8.md` §2.3）指出第十一轮的"无条件"是错的**：引理 13.19 的 step (2) 说"在 $[y^\star+\eta,1]$ 上 $\varphi\le-c_\eta<0$"，但 $\varphi(1)=0$（引理 13.A 的表就写着 $\varphi\to-\frac9{40}(1-y)^2$），所以 $c_\eta$ 不存在，$y\not\to1$ **没有被证明**——而 $y\to1$ 正是角点 $y_2=0$。本节因此改成**条件定理**：把缺的那一块写成显式假设 (H-corner)，其余全部保留。

**引理 13.19**（一维渐近自治流：要么到 $y^\star$、要么到 $1$） 设 $y:[0,\infty)\to(0,1)$ 满足

$$
\dot y=a(t)\bigl[\varphi(y)+r(t)\bigr],\qquad a(t)>0,\qquad \int_0^\infty a(t)\,\mathrm dt=+\infty,\qquad r(t)\to0,
$$

且 $\varphi\in C^0([0,1])$ 满足

**(H1)** $\varphi>0$ 于 $(0,y^\star)$、$\varphi<0$ 于 $(y^\star,1)$，$y^\star$ 是 $(0,1)$ 内**唯一**零点；
**(H2)** 存在 $\delta>0,c>0$ 使 $\varphi(y)\ge cy$ 于 $[0,\delta]$。

则 **$y(t)\to y^\star$ 或 $y(t)\to1$**。

**证明** $\omega(y(\cdot))\subset[0,1]$ 紧、连通、不变。
(i) 取 $\bar y\in(0,1)$，$\bar y\ne y^\star$。则 $\varphi(\bar y)\ne0$；由连续性存在 $c_0>0$ 与邻域 $U\ni\bar y$ 使 $|\varphi|\ge c_0$ 于 $U$。若 $y(t_n)\to\bar y$，则对充分大的 $n$，$y$ 在 $U$ 内满足 $|\dot y|\ge a(t)c_0/2$，$U$ 是"穿越型"的——$y$ 每次进入 $U$ 都以一致速度穿过，故 $y(t_n)\to\bar y$ 不可能（标准的 ω-极限论证）。所以 $\omega\subset\{0,y^\star,1\}$。
(ii) (H2) 排除 $0$：若 $y\le\delta$，则对充分大的 $t$ 有 $\dot y\ge a(t)(cy-\frac c2y)=\frac c2a(t)y$，故 $(\log y)'\ge\frac c2a(t)$，$\log y\to+\infty$，$y$ 离开 $[0,\delta]$ ✓。
(iii) $\omega$ 连通，$\{0,y^\star,1\}$ 中 $0$ 已排除，故 $\omega$ 是 $\{y^\star\}$ 或 $\{1\}$ ✓。$\square$

**注 13.19a（旧 step (2) 死在哪里）** 旧版把 (iii) 写成"$\varphi\le-c_\eta<0$ 于闭区间 $[y^\star+\eta,1]$"，这在 $y=1$ 处**假**：$\varphi(1)=0$（因为 $\varphi=-y(1-y)G(y)$）。于是"$y$ 单调下降、有限时间跌破 $y^\star+\eta$"只对 $[y^\star+\eta,1-\eta']$ 成立，$y\to1$ 这一支被漏掉。**这一支就是角点 $y_2=0$**，也就是 13.14 的对象。

**引理 13.24**（角点排斥的全局证书；M1） 对 §13.6.1 的 $120^\circ$ 池，在角点坐标 $(\varepsilon,y_2)\in D_\star:=[0,\tfrac1{16}]\times[0,\tfrac1{128}]$ 上，

$$
\rho(\varepsilon,y_2):=y_2^{-2}\frac{\mathrm dy_2}{\mathrm d\tau}\ \ge\ \frac15 .
$$

**证明（分解 + 有理区间证书）** 命题 13.21 除以 $y_2^2$ 后，$1/y_2$ 项在 $y_2=0$ 处是 $0/0$；用 $\Sigma_{01}=0$ 把它写成**无相消**的形式（记 $y_1=1-y_2$、$\bar\Delta_q=y_1\Delta_{q,1}+y_2\Delta_{q,2}$、$Q_q=s_q^2-\varepsilon\bar\Delta_q^2$、$D_q=\sqrt{Q_q}$、$D_q^0=|\Delta_{q,1}|\sqrt{1-\varepsilon}$）：

$$
\rho=\kappa_Gy_1\Bigl\{y_1(1-\varepsilon y_1)\sum_q\mu_q\Delta_{q,1}\frac{\Delta Q_q/y_2}{D_qD_q^0(D_q^0+D_q)} +\sum_q\frac{\mu_q\bigl[-\Delta_{q,2}(1-\varepsilon y_2)+\varepsilon y_1(\Delta_{q,1}-\Delta_{q,2})\bigr]}{D_q}\Bigr\},
$$

$$
\frac{\Delta Q_q}{y_2}:=\frac{(D_q^0)^2-Q_q}{y_2}=c_{q,0}+c_{q,1}y_2,\qquad c_{q,0}=\Delta_{q,1}^2-\Delta_{q,2}^2+2\varepsilon\Delta_{q,1}(\Delta_{q,2}-\Delta_{q,1}),\quad c_{q,1}=\varepsilon(\Delta_{q,2}-\Delta_{q,1})^2 .
$$

（$\Delta Q_q$ 被 $y_2$ 整除是恒等式：两项在 $y_2=0$ 相等，且都是 $y_2$ 的二次多项式。）分母全部为正（$D_q\ge s_{\min}\sqrt{1-\varepsilon}>0$）。

在 $D_\star$ 上取 $10\times10$ 个等分矩形盒，每盒用**有理端点、外向取整**的区间算术求 $\rho$ 的下界（$\sqrt\cdot$ 用 `isqrt`：$\lfloor\sqrt{mn}\rfloor/n\le\sqrt{m/n}\le(\lfloor\sqrt{mn}\rfloor+1)/n$，`fractions.Fraction` 全程精确）：

$$
\min_{\text{100 个盒}}\ \underline{\rho}=0.2065365\ldots>\frac15 .
$$

**两个配套事实（缺一不可；`review-r9.md` §2.4–2.5）**

**(a) $\Lambda\ge0$ 于 $D_\star$（第二十七轮改写并**真正闭合**；`review-r10.md` §3）。**

**旧版两处错**：(i) 系数错约 $90$ 倍——$\Lambda$ 是 $\varepsilon=0$ 层的量（$h_b$ 只经 $s_q(y)$ 依赖 $y$），所以"$\Lambda|_{\varepsilon=1/16}$"这个写法本身无意义；真实展开是
$$\Lambda(y_2)=\tfrac34\,y_2-\tfrac{75}{64}\,y_2^2+O(y_2^3),\qquad \Lambda\Big(y_2=\tfrac1{128}\Big)=0.0057894\ldots$$
(ii) 更严重：**展开式不能闭合 trap 的符号**。trap 要的是 $\varepsilon=\frac1{16}$ 面上**精确**的 $\dot\varepsilon\le0$，而 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda+O(\varepsilon^{5/2})$：在 $y_2=\frac1{128}$ 处主项 $\approx9.1\times10^{-5}$，余项界 $\approx2.4\times10^{-4}$ **更大**。

**正确的做法**：不做展开，直接把有理区间算术作用在**精确**量
$$\Lambda_{\rm exact}(\varepsilon,y_2):=-\frac{\dot\varepsilon}{\varepsilon^{3/2}}=(1-\varepsilon)\kappa_G\sum_q\frac{\mu_qP_q}{D_q},\qquad P_q=T_q-\varepsilon a_q\bigl(1+y^2+(1-y)^2\bigr)$$
（$y=1-y_2$、$T_q=y(1+y)\Delta_{q,1}+y_2(1+y_2)\Delta_{q,2}$、$a_q=y\Delta_{q,1}+y_2\Delta_{q,2}$、$D_q^2=(1-\varepsilon)a_q^2+yy_2d_q^2$；sympy 与定义差 $0$）。它在角点按构造为零（$\sum_q\mu_qR_q=2\Sigma_{01}=0$，$R_q:=2\sqrt{1-\varepsilon}\operatorname{sgn}\Delta_{q,1}$），故用**逐项减残差**的代数重组（与 §13.19.4 同一台工具）：
$$\frac{\Lambda_{\rm exact}}{y_2}=\kappa_G(1-\varepsilon)\sum_q\mu_q\,\frac{\operatorname{poly}_q(y_2;\varepsilon)}{D_q\,(P_q+R_qD_q)},\qquad \operatorname{poly}_q:=\frac{P_q^2-R_q^2Q_q}{y_2}\ \text{（精确整除）},$$
此时**无相消**。证书给出（$4\times32=128$ 个盒，$\varepsilon\in[0,\frac1{16}]$、$y_2\in[0,\frac1{128}]$）
$$\frac{\Lambda_{\rm exact}}{y_2}\ \ge\ 0.655956\ldots\ >\ 0 ,$$
即 $\Lambda_{\rm exact}\ge c\,y_2\ge0$、$c=0.6559\ldots$，于是**精确地**
$$\dot\varepsilon=-\varepsilon^{3/2}\Lambda_{\rm exact}\le-c\,\varepsilon^{3/2}y_2\le0\qquad\text{于 } D_\star\ (\text{等号只在 } y_2=0) .$$
**trap 闭合**：轨迹一旦进入 $\{\varepsilon\le\frac1{16},\,y_2\le\frac1{128}\}$，$\varepsilon$ 的上界永续，而 $y_2$ 在盒内严格增；"回落"要求 $y_2=\frac1{128}$ 处 $\dot y_2\le0$，与 引理 13.24 的 $\rho\ge\frac15$ 矛盾 ✓。（脚本 `experiments/r20_lambda.py` §C，exit $0$。）

**复核三个数**（同一脚本 §B）：$\frac{\mathrm d\Lambda}{\mathrm dy_2}\big|_{y_2=0}=\frac34$、$\Lambda(\frac1{128})=0.0057894$、$\frac{\mathrm d}{\mathrm dy_2}\Lambda_{\rm exact}\big|_{\varepsilon=1/16,y_2=0}=0.72618438$——与 `review-r10.md` §3 给的三个数逐位一致 ✓。

**(b) 下界的真实基准是 $0.2143380$，不是 $0.225$。** $9/40$ 是 $(\varepsilon,y_2)\to(0,0)$ 的**角点极限**；盒上的真下界在 $(0,\frac1{128})$ 取到 $\inf_{D_\star}\rho=0.2143380$。所以证书的下界损失是 $0.2065365/0.2143380=0.9636$（**3.6%**），对阈值 $\frac15$ 的余量是 **3.27%**——健康，但文中不能拿 $0.225$ 当基准（差 $5\%$）。

`experiments/r13_corner_cert.py`（exit $0$，$0.17$ s，$100\le200$ 盒）打印全部盒的界；§A 另用 40 位 mpmath 复核"分解式 = $y_2^{-2}\mathrm dy_2/\mathrm d\tau$"（相对偏差 $2\times10^{-38}$）。$\square$

**注 13.24a（为什么 $\varepsilon_\star=1/16$ 而不是 $1/4$）** $1/4$ 时区间宽度把下界压到 $0.1845$（离心值 $0.2143$ 的 $14\%$ 损失），不足以证 $1/5$；$1/16$ 时余量足够。**这不损失一般性**：13.9′ 已无条件给出 $\varepsilon(t)\to0$，故任意正的 $\varepsilon_\star$ 都能衔接渐近阶段。

**定理 13.9″**（无条件形式；M1 后） 引理 13.24 成立，故 (H-corner) 是**定理**。于是对任意 $\pi(0)\in\operatorname{int}\Delta_3$：$\pi(t)\to e_0$、$y(t)\to y^\star$、$1-\pi_0(t)\sim139.400/t^2$。

**证明** 由 13.9′，$\pi\to e_0$，$\varepsilon\to0$。约化方程 $\dot y=\sqrt\varepsilon[\varphi(y)+r]$、$r=O(\varepsilon)$、(H1)(H2)（引理 13.A）、$\int\sqrt\varepsilon=\infty$。引理 13.19 给 $y\to y^\star$ 或 $y\to1$。若 $y\to1$ 则 $y_2\to0$，取 $t$ 充分大使 $\varepsilon\le\frac1{16}$、$y_2\le\frac1{128}$；引理 13.24 给 $\frac{\mathrm dy_2}{\mathrm d\tau}\ge\frac15y_2^2>0$，故 $y_2$ 此后严格增，与 $y_2\to0$ 矛盾 ✓。所以 $y\to y^\star$，速率由 $\frac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}=\frac12\Lambda(y(t))\to\frac12\Lambda(y^\star)$ 给出 ✓。$\square$

**旧的条件形式（历史记录）** 第八轮曾把 (H-corner) 写成假设；引理 13.24 把它变成定理，故 13.9″ 现在是**无条件**的。

**定理 13.9″**（条件形式） 设 (H-corner) 成立。则对**任意** $\pi(0)\in\operatorname{int}\Delta_3$，

$$
\pi(t)\to e_0,\qquad y(t)\to y^\star=0.7085777967\ldots,\qquad 1-\pi_0(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}=\frac{139.400\ldots}{t^2}.
$$

**证明** 由 13.9′（无条件），$\pi\to e_0$，即 $\varepsilon\to0$。沿 §13.9.4 开头的老路：约化方程 $\dot y=\sqrt\varepsilon[\varphi(y)+r]$、$r=O(\varepsilon)$、(H1)(H2) 成立（引理 13.A），$\int\sqrt\varepsilon=\infty$（由 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda$ 与 $\Lambda\le\Lambda_{\max}$）。引理 13.19 给 $y\to y^\star$ 或 $y\to1$。**若 $y\to1$**，则 $y_2\to0$，而 (H-corner) 给 $\dot y_2\ge cy_2^2>0$（对 $y_2$ 充分小），故 $y_2$ 最终严格增、不可能 $\to0$——矛盾。所以 $y\to y^\star$。速率由 $\frac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}=\frac12\Lambda(y(t))\to\frac12\Lambda(y^\star)$ 给出 ✓。$\square$

**注 13.9″a（第十一轮的三句"无关"，撤回）** 第十一轮写了"13.14 与壳不再是任何定理的障碍"、"角点壳/Riccati 不再挡任何定理"。**都不成立**：13.14 从 13.13′ 里移出是真的，但它被搬进了 13.9″；(H-corner) 正是 13.14 只证了一半的那条。正确的说法是：**13.9″ 的唯一缺口就是角点，而"入射集"这个多余条件确实被去掉了**（速率现在只在一条角点假设下，而不是在对初值的入射性假设下）。

**注 13.9″b（推广到一般池）** 同一证明给出：若 $\pi\to e_a$、$e_a$ 图的 $\varphi_a$ 满足 (H1)(H2)、且该图的角点满足 (H-corner)，则 $1-\pi_a(t)\sim4/(\Lambda_a(y_a^\star)^2t^2)$。**(H1)(H2) 对给定池精确可判**（结式 $+$ 精确 Sturm），(H-corner) 是逐池的角点估计。


### 13.9.5 角点：(H-corner) 的结构恒等式与二次项闭式（第八轮新增）

> 这一节处理 13.9″ 的唯一缺口。结论分三层：
> **(i)** $\dot y_2$ 在 $\tau$-时间有**精确闭式**（不是展开），把角点问题化成一个显式代数表达式；
> **(ii)** 该表达式的**二次项系数有闭式** $\dfrac{9}{40\sqrt{1-\varepsilon}}$——它 $\ge\frac{9}{40}$ 对一切 $\varepsilon\in[0,1)$，即 **$\varepsilon$ 修正使排斥更强**；
> **(iii)** 因此 (H-corner) 归结为对**一个显式连续函数**在紧盒上的一个上界。这一层是有限计算，不再有结构性问题。

**设定** 顶点 $e_0$ 的图：$\varepsilon=1-\pi_0$、$y_b=\pi_b/\varepsilon$、$y_1+y_2=1$、$s_q(y)^2=\sum_b y_b\Delta_{q,b}^2$、$\bar\Delta_q=\sum_b y_b\Delta_{q,b}$、$D_q:=\sqrt{s_q^2-\varepsilon\bar\Delta_q^2}$。注意

$$
\sigma_q^2=\varepsilon\bigl(s_q^2-\varepsilon\bar\Delta_q^2\bigr)=\varepsilon D_q^2
$$

是**精确**恒等式（不是展开）：把 $\bar r_q=(1-\varepsilon)r_q(a)+\varepsilon\sum_b y_br_q(b)$ 代入 $\sigma_q^2=\sum_c\pi_c(r_q(c)-\bar r_q)^2$ 即得。

**命题 13.21**（角点的精确恒等式） 在 $\tau$-时间（$\mathrm d\tau=\sqrt\varepsilon\,\mathrm dt$）下，对**任意** $\varepsilon\in(0,1)$、$y_2\in(0,1)$，

$$
\frac{\mathrm dy_2}{\mathrm d\tau}=\kappa_G\,y_1y_2\sum_{q}\frac{\mu_q\bigl[b_q+\varepsilon\,e_q\bigr]}{D_q}, \qquad b_q:=y_1\Delta_{q,1}-y_2\Delta_{q,2},\qquad e_q:=(y_2-y_1)\bar\Delta_q .
$$

**证明** 由 $\dot\pi_b=\pi_b(\pi_b\Phi_b-\langle\pi^2,\Phi\rangle)$ 与 $\pi_b=\varepsilon y_b$ 得 $g_b:=\dot\pi_b/\varepsilon=y_b(\varepsilon y_b\Phi_b-\langle\pi^2,\Phi\rangle)$，而（用 $\dot\varepsilon=-\dot\pi_0$ 与 $y_1+y_2=1$）

$$
\dot y_2=\frac{\dot\pi_2}{\varepsilon}-\frac{y_2\dot\varepsilon}{\varepsilon}=g_2-y_2(g_1+g_2)=\varepsilon y_1y_2\,\bigl[y_2\Phi_2-y_1\Phi_1\bigr].
$$

再用 $\sigma_q=\sqrt\varepsilon D_q$ 与 $r_q(b)-\bar r_q=-\Delta_{q,b}+\varepsilon\bar\Delta_q$：

$$
y_2\Phi_2-y_1\Phi_1=\frac{\kappa_G}{\sqrt\varepsilon}\sum_q\frac{\mu_q}{D_q}\bigl[\underbrace{y_1\Delta_{q,1}-y_2\Delta_{q,2}}_{b_q}+\varepsilon\underbrace{(y_2-y_1)\bar\Delta_q}_{e_q}\bigr].
$$

把 $\dot y_2=\varepsilon y_1y_2[\ldots]$ 除以 $\sqrt\varepsilon$（换成 $\tau$-时间）即得。$\square$

**机器核验**：`experiments/r12_corner.py` §A 在**符号** $(y_2,\varepsilon)$ 上验证该恒等式，偏差 **$0$**（精确有理，非数值）。

**定理 13.22**（角点二次项的闭式） 对每个固定的 $\varepsilon\in[0,1)$，

$$
\lim_{y_2\to0}\frac{1}{y_2^2}\frac{\mathrm dy_2}{\mathrm d\tau}=\frac{9}{40\sqrt{1-\varepsilon}} .
$$

**证明** 把命题 13.21 除以 $y_2^2$ 并整理成两个"和"：

$$
\frac{1}{y_2^2}\frac{\mathrm dy_2}{\mathrm d\tau} =\kappa_G\,y_1\Bigl[y_1\,\frac{\Sigma_1(y_2)}{y_2}-\Sigma_2(y_2)\Bigr], \qquad \Sigma_1:=\sum_q\frac{\mu_q(\Delta_{q,1}-\varepsilon\bar\Delta_q)}{D_q},\quad \Sigma_2:=\sum_q\frac{\mu_q(\Delta_{q,2}-\varepsilon\bar\Delta_q)}{D_q}.
$$

（代入 $b_q/y_2=\frac{y_1\Delta_{q,1}}{y_2}-\Delta_{q,2}$、$e_q/y_2=(1-\frac{y_1}{y_2})\bar\Delta_q$ 即得。）由 $\Sigma_{01}=0$ 有 $\Sigma_1(0)=\sqrt{1-\varepsilon}\,\Sigma_{01}=0$，故 $\Sigma_1/y_2$ 有有限极限。直接求导（$\bar\Delta_q'=\Delta_{q,2}-\Delta_{q,1}$，$(D_q^2)'\big|_0=\Delta_{q,2}^2-\Delta_{q,1}^2-2\varepsilon\Delta_{q,1}(\Delta_{q,2}-\Delta_{q,1})$）得两个**闭式**

$$
\lim_{y_2\to0}\frac{\Sigma_1(y_2)}{y_2}=\frac{39}{80\sqrt{1-\varepsilon}}, \qquad \lim_{y_2\to0}\Sigma_2(y_2)=\frac{3}{20\sqrt{1-\varepsilon}} .
$$

代入：$\kappa_G\bigl[\frac{39}{80}-\frac{3}{20}\bigr]\big/\sqrt{1-\varepsilon}=\frac23\cdot\frac{27}{80}\big/\sqrt{1-\varepsilon}=\frac{9}{40\sqrt{1-\varepsilon}}$ ✓。$\square$

**机器核验**：`r12_corner.py` §B 用 sympy 求这两个极限与最终值，差 **$0$**。

**注 13.22a（三条含义）**

1. 二次项系数是 $\frac{9}{40}(1-\varepsilon)^{-1/2}$，对 $\varepsilon$ **单调递增**，最小值在 $\varepsilon=0$：$\frac{9}{40}=0.225$——与引理 13.14 的 $\Xi=0.225$ 一致（那里是 $\varepsilon=0$ 层）。
2. 它**不是** $\varepsilon$-无关，而是"$\varepsilon$ 依赖被精确解出"：相对修正 $\frac12\varepsilon$，$\varepsilon=10^{-2}$ 时 $0.5\%$。**这与 `review-r8.md` §2.3 表格中"10 位不变"不一致**：按本节的闭式，$\varepsilon=10^{-2}$ 处应为 $0.212512$ 而非 $0.211428$。本文件用**两条独立路径**复核（精确流的有限差分、命题 13.21 的闭式），两者一致到 $10$ 位。
3. **修正方向对我们有利**：$\varepsilon>0$ 使排斥**更强**，所以角点估计不会因 $\varepsilon$ 变坏。

**推论 13.22b**（(H-corner) 的充分条件） 若存在 $w_0>0$、$\varepsilon_0\in(0,1)$ 与常数 $C$ 使

$$
\Bigl|\frac{1}{y_2^2}\frac{\mathrm dy_2}{\mathrm d\tau}-\frac{9}{40\sqrt{1-\varepsilon}}\Bigr|\le C\,y_2 \qquad\bigl(0<y_2\le w_0,\ 0\le\varepsilon\le\varepsilon_0\bigr),
$$

则 (H-corner) 成立，取 $c=\frac{9}{40}-Cw_0$（当 $w_0\le\frac{9}{80C}$ 时 $c\ge\frac{9}{80}$）。

**当前状态（如实）** $C$ 的**显式值**尚未给出。它只需对

$$
\rho(\varepsilon,y_2):=\frac{1}{y_2}\Bigl[\frac{1}{y_2^2}\frac{\mathrm dy_2}{\mathrm d\tau}-\frac{9}{40\sqrt{1-\varepsilon}}\Bigr]
$$

在紧盒 $[0,\varepsilon_0]\times[0,w_0]$ 上做一个**有理端点、外向取整的 2-D 区间包含**（$\rho$ 在 $y_2=0$ 处连续，$\rho(0,0)=-\frac{891}{640}$）。**这一步没有做完**：障碍是实现（三个 $D_q$ 的平方根与 $\sqrt{1-\varepsilon}$ 联立的区间包含），不是数学结构——命题 13.21 已经把 $\rho$ 写成显式代数式，定理 13.22 给出了它的 $y_2=0$ 值与一阶结构。

**因此 (H-corner) 的状态（第二十七轮更新）**：**已是定理**。推论 13.22b 的常数 $C$ 那条路线**不再需要**——上面 (a) 用 $\Lambda_{\rm exact}$ 的精确闭式 $+$ 有理区间证书直接给出 $\dot\varepsilon\le0$，绕开了"$C$ 待估"。（旧稿此处写"常数待估、13.9″ 仍是条件定理"，与 §13.9.4 的 13.9″ 无条件版本矛盾，已删。）

## 13.10 定理 13.10（顶点吹起：**任意 $|A|,K$** 的一般形式）

第四轮把命题 13.2/13.3 从"$|A|=3$ 的一维情形式叙述"提升为一般定理（`review-r4.md` 的 P1-4①、`reviews/sage-a2.md` 的 Q6）。**推导从未用过 $|A|=3$**，所以这只是把已有的证明按正确的普遍性陈述一遍。

**定理 13.10** 设 $|A|=A\ge2$、$K\ge1$、$G\ge2$，$\mu\in\Delta_K^\circ$，$(H0)$。固定顶点 $e_a$，记 $\varepsilon=1-\pi_a$、$y=\pi_{-a}/\varepsilon\in\Delta_{A-2}$、$\Delta_{q,b}=r_q(a)-r_q(b)$、$s_q(y)=(\sum_{b\ne a}y_b\Delta_{q,b}^2)^{1/2}$、$\kappa_G=1-\frac1G$，并令

$$
h_b(y)=\kappa_G\sum_{q=1}^K\mu_q\frac{\Delta_{q,b}}{s_q(y)},\qquad \Lambda(y)=\langle y,h(y)\rangle+\langle y^2,h(y)\rangle .
$$

则当 $\varepsilon\to0$（$y$ 在紧子集上）时，余项对 $\theta$ 一致：

1. $F_a=\sqrt\varepsilon\,\bar h(y)+O(\varepsilon^{3/2})$、$F_b=-\sqrt\varepsilon\,y_bh_b(y)+O(\varepsilon^{3/2})$，故 $\|F\|=O(\sqrt\varepsilon)$；
2. $\sigma_q=\sqrt\varepsilon\,s_q(y)(1+O(\varepsilon))$；
3. $\dot\varepsilon=-\varepsilon^{3/2}\Lambda(y)+O(\varepsilon^{5/2})$；
4. 取 $\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$，则

$$
\frac{\mathrm dy_b}{\mathrm d\tau}=-y_b\bigl(y_bh_b(y)-\langle y^2,h(y)\rangle\bigr)+O(\varepsilon),\qquad \frac{\mathrm d\log\varepsilon}{\mathrm d\tau}=-\Lambda(y)+O(\sqrt\varepsilon);
$$

5. 若约化流在 $\Delta_{A-2}$ 上有渐近稳定平衡点 $y^\star$ 且 $\Lambda(y^\star)>0$、$\Lambda$ 在其邻域有正下界，则 $e_a$ 沿该入射集局部渐近吸引，且 $1-\pi_a(t)\sim4/(\Lambda(y^\star)^2t^2)$。

**证明**：命题 13.1 与 13.2 的证明逐字照抄，只需把 $\{b\ne0\}$ 换成 $\{b\ne a\}$、把 $\Delta_{|A|-1}$ 换成 $\Delta_{A-2}$；引理 13.3 的证明只用"$\dot y_1=\sqrt\varepsilon(\varphi+O(\sqrt\varepsilon))$"这一形式与 $\Lambda\ge\lambda_0$，与维数无关。$\square$

**注 13.10a（$|A|=3$ 是推论）** 命题 13.8 的一维完全分类（无周期轨、单调收敛）只在 $A=3$ 时成立，因为那时 $\Delta_{A-2}=\Delta_1\cong[0,1]$。$A\ge4$ 时需要约化流自己的 Lyapunov 函数（§13.8a 说一般没有）。**所以：定理 13.10 是一般的，13.9 式的全局定理仍只到 $A\le3$。**

**注 13.10b（机器核验，`r4_checks.py` §G1）** 在 $|A|=3,K=3$、$|A|=4,K=5$、$|A|=5,K=2$ 三组随机池上以 $\varepsilon=10^{-5}$ 做有限差分，$\mathrm dy_1/\mathrm d\tau$ 的实测值与公式的相对误差分别为 $2.5\times10^{-7}$、$2.5\times10^{-7}$、$1.7\times10^{-6}$——与 $O(\varepsilon)$ 的余项一致，且**没有维数依赖**。

**注 13.10c（一条免费的对称性）** 流对**逐 prompt 正缩放** $r_q\mapsto c_qr_q$（$c_q>0$）**不变**：$\Delta_{q,\cdot}$ 与 $s_q$ 同倍缩放，故 $h$ 不变。这解释了为什么 `r4_checks.py` §G2 里"整体缩放"的敏感度恰为 $0$；它也是符号律只依赖"尺度异质性 + $\sigma$ 与 $\mu$ 的相关性"的原因。

---

## 13.11 推论 13.11（$120^\circ$ 实例的参数开球；**第五轮修正：删掉错误常数**）

**推论 13.11**（存在性形式） 记 $\mu_0=(\frac12,\frac3{10},\frac15)$、$r^{(0)}$ 为 §13.6.1 的三条奖励。则存在 $\rho_\mu,\rho_r>0$，使对一切 $\|\mu-\mu_0\|_\infty\le\rho_\mu$、$\max_{q,a}|r_q(a)-r_q^{(0)}(a)|\le\rho_r$，$e_0$ 图的约化流仍有一个双曲稳定平衡点 $y^\star(\mu,r)$，且 $\Lambda(y^\star(\mu,r))>0$，因此 $e_0$（在该池上仍是最差动作，因 $\bar r(2)-\bar r(0)=3.2$ 有余量）局部渐近吸引。**关于速率（第六轮补）**：IFT 只给 $\Lambda(y^\star)>0$；定理 13.4 的速率 $4/\Lambda^2t^2$ 还需要"存在含 $y^\star$ 的正向不变紧集使 $\Lambda\ge\lambda_0$"，这由**必要时把开球缩小并取入射集的一个正向不变紧管**得到（与 §13.10 item 5 的假设同一条）。不取该管时只声称局部吸引，不声称速率常数。

**证明**：$\varphi(y;\mu,r)$ 对 $(y,\mu,r)$ 光滑且 $\varphi(y^\star_0;\mu_0,r^{(0)})=0$、$\partial_y\varphi(y^\star_0)\ne0$；由隐函数定理 $y^\star$ 光滑延拓，双曲性与 $\Lambda>0$ 在基点严格成立故在某个开邻域内保持。$\square$

**注 13.11a（第四轮那组常数是错的，必须撤回）** 第四轮写了 $\rho_\mu=6.07\times10^{-2}$、$\rho_r=0.541$、$\Lambda\ge\Lambda_0/2$，**三条都不成立**（`review-r5.md` §2.4）：
- 沿 $\mu$ 方向 $(-1,+1,+1)t$（再归一化）跟踪 $y^\star$，在 $t\approx0.0088$ 处发生**鞍结分岔**：$t=0.008$ 时 $\varphi$ 有两个零点 $(0.6987,0.9766)$，$t=0.009$ 时 $\varphi<0$ 于整个 $(0,1)$，根直接从区间消失。所以 $\rho_\mu\le8.8\times10^{-3}$，第四轮的数**大 7 倍**。
- 沿 $400$ 个随机 $\ell_\infty$ 方向扰动 $r$，首次失败在 $t\in[0.195,0.6]$（中位数 $0.445$），故 $\rho_r\le0.195$，第四轮的数**大 2.8 倍**。
- "$\Lambda\ge\Lambda_0/2$"在球边界上不成立（沿 $(-1,-1,+1)$ 方向 $t=0.2$ 时 $\Lambda$ 已降到 $0.0025$）。

**注 13.11b（$g$ 与 $\varphi$ 必须分开命名）** 第四轮引用的 $0.1377$、$0.0154$、$-0.0334$ **不是** $\partial\varphi/\partial(\mu,r)$ 与 $\partial_y\varphi$，而是**向量场** $g(y):=-y(1-y)\varphi(y)$ 的导数（`review-r5.md` §2.4(b) 实测 $\partial g/\partial\mu=0.13766$、$\partial g/\partial r=0.015432$ 与它们逐位一致）。真 $\partial_y\varphi(y^\star)=+0.161789$，而 $g'(y^\star)=-0.033409$，两者相差因子 $y^\star(1-y^\star)=0.20648$（$0.161789\times0.20648=0.033409$ ✓）。**本文件此后一律：$\varphi$ 是命题 13.8 的约化流右端（$\dot y=\varphi$），$g:=-y(1-y)\varphi$ 只是它的一个便利改写**；凡引用导数必须写明是哪一个。§13.6.1、§13.8b、§13.9 表格里的"$\varphi'$"若指 $g'$，已改标 $g'$。

**若要常数**：需 Newton–Kantorovich 或区间 Newton（给出 $\sup|\partial^2_yg|$、$\sup|\partial^2_{y,\mu}g|$、$\sup|\partial^2_{y,r}g|$ 与 $\sup|\partial\Lambda/\partial y|$ 在盒上的界），本文**不做**，只保留存在性，并如实标注第四轮的数是测出来且错的。

---

## 13.12 注（one-hot 族：$\Phi$ 与 $\sigma$ 解耦）

若 $r_q=\sigma_qe_q$（每个 prompt 只奖励一个动作），则在 $\pi$ 处 $\sigma_q(\pi)=\sigma_q\sqrt{\pi_q(1-\pi_q)}$，于是 $\tilde r_q(a)/\sigma_q(\pi)$ 中的 $\sigma_q$ **完全约掉**：$\Phi_a=\kappa_G\sum_q\mu_q(\delta_{aq}-\pi_q)/\sqrt{\pi_q(1-\pi_q)}$ 与 $\sigma$ 无关。`r4_checks.py` §G3 核验：把 $\sigma$ 换成任意三个数，$F$ 的差 $\le2\times10^{-17}$；且 $\sigma_q/(\sqrt{\pi_q(1-\pi_q)})=\sigma_q$ 逐位成立。

**用途**：这个族里 $\Phi$ 只依赖 $\mu$ 与 $\pi$，$\sigma$ 只是尺度标签，因此 $\Lambda$ 与 $y^\star$ 可解析算出。**第六轮已展开**：见 `proof/17-onehot.md`——$h_b=\kappa_G(\mu_a-\mu_b/\sqrt{y_b})$ 有闭式，图上平衡点满足"每坐标同一个二次方程"，对称情形有完整判据 $\Lambda(y^\star)>0\iff\mu_a>1/(1+\sqrt{|A|-1})$。

---

## 13.13 定理 13.15′（$|A|=3$ 的**三支**分类）与 13.15″（可判定的横截条件）；`review-r7.md` §2

> 第七轮的定理 13.15（"顶点或同宿环"）**是假的**，反例见 §13.13.0。本节把它换成三件东西：
> ① 一条**真**的三支分类（13.15′，P–B $+$ 指标定理的直接推论，无条件）；
> ② 一条**可判定**的横截条件（13.15″），假设是**闭式的有限和**，既不需要 Sturm、也不需要结式；
> ③ 一条**反向**命题（13.18）：横截条件失败时第三支**确实**发生（不是"可能"）。
> 三支中 ①③ 有见证，② （cycle graph）无见证，如实列为 open。

### 13.13.0 反例（`review-r7.md` §2，本文件已逐位复核）

$$
|A|=3,\quad K=2,\quad G=3,\quad \mu=\Bigl(\tfrac12,\tfrac12\Bigr),\quad r_1=(1,0,-6),\quad r_2=(0,1,-6).
$$

两条 prompt 在"交换动作 $0$ 与 $1$"下互换，故超平面 $\{\pi_0=\pi_1\}$ 正向不变。三条边的符号不变量为

$$
\Sigma_{01}=\tfrac12(+1)+\tfrac12(-1)=0,\qquad \Sigma_{02}=\tfrac12(+1)+\tfrac12(+1)=+1,\qquad \Sigma_{12}=+1 .
$$

于是旧的 (b) 成立（**恰一条**零边）；旧的 (a) 也有评审的数值支持（$1200^2$ 网格上 $\|\dot\pi\|$ 的下确界 $1.03\times10^{-5}$、取在距退化边 $8\times10^{-4}$ 处；$6000$ 次 Newton 从随机内点出发全部收敛到边或顶点）。但从 $(0.45,0.45,0.10)$ 出发

$$
\omega(\pi(0))=\Bigl\{\Bigl(\tfrac12,\tfrac12,0\Bigr)\Bigr\},
$$

即退化边 $\{0,1\}$ 的**相对内点**：既非顶点、也非 cycle graph。数值上 $\pi_2\sim1/(13t)$；本文件的独立复算在对称线 $\pi_0=\pi_1$ 上给出 $\dot\pi_2/\pi_2^2=-12.9999888$（$s=10^{-8}$）、$-13.0000000$（$s=10^{-10}$），与解析值 $-13$ 一致（`experiments/r10_edges.py` §D 打印）。

**死因（两处，独立）**

1. **第 2 步的 $c_I>0$ 是 $120^\circ$ 池的巧合。** 旧证明写"$\dot p\ge c_Is$"，用的 $c_I=\frac34\sqrt{p(1-p)}$ 只在 $120^\circ$ 池成立。$K=2$、$\mu=(\frac12,\frac12)$、$r_1=(1,0,a)$、$r_2=(0,1,b)$ 的族（$\Sigma_{01}\equiv0$）中取 $a=-4,b=-1$：

$$
c(p)=\lim_{s\to0}\frac{\dot\pi_0}{s}=-3.000,\ -2.750,\ -2.750,\ -1.800\qquad(p=0.5,\,0.3,\,0.7,\,0.1),
$$

**全负**（本文件复算到 $6$ 位；评审给的是同四个数）。
2. **第 4 步"异宿环被排除"无依据。** 从 $e_0$ 到 $e_1$ 的连接轨一般是**内部**轨，与非退化边上有没有平衡点无关；旧论证把"连接轨必须贴着边走"当成了前提。

**修法** 第 1 步（$\Sigma_{ab}\ne0$ 的边不可达：场上非零且连续，邻域内 $\|\dot\pi\|\ge\|v\|/2$）评审判为**成立**，保留。第 2 步换成 §13.13.1 的**精确胚系数**：它说明"退化边横截排斥"是一个**闭式的池常数**，而不是 $120^\circ$ 池的巧合。第 4 步整个删掉——三支分类里 cycle graph **就是**一支，不需要排除。

### 13.13.1 命题 13.17（退化边的胚系数：闭式）

**设定** $|A|=3$，边 $\{a,b\}$，第三个动作 $c$。在 $(a,b,c)$ 的次序下写 $\pi=(p,\,1-p-s,\,s)$（$s=\pi_c$），并令

$$
d_q:=r_q(a)-r_q(b)\ne0,\qquad e_q:=r_q(c)-r_q(b),\qquad S:=\sqrt{p(1-p)},
$$

$$
\Sigma_{ab}:=\sum_q\mu_q\operatorname{sgn}d_q,\qquad S_0:=\sum_q\frac{\mu_q\,e_q}{|d_q|},\qquad A:=\sum_q\frac{\mu_q\,e_q^2\,d_q}{|d_q|^3}.
$$

**命题 13.17** 设 $\Sigma_{ab}=0$（边 $\{a,b\}$ 退化）。则对每个紧区间 $I\subset(0,1)$ 存在 $s_0>0$ 使对 $p\in I$、$s\in(0,s_0)$

$$
\dot\pi_a=\kappa_G\,S\,(S_0-A)\;s+O(s^2),\qquad \dot\pi_c=\frac{\kappa_G}{S}\Bigl[(2-p)S_0-\frac{A}{2}(1-2p)\Bigr]s^2+O(s^3),
$$

其中余项对 $(p,s)\in I\times[0,s_0]$ 一致。等价地

$$
c_0(p):=\lim_{s\to0}\frac{\dot\pi_a}{s}=\kappa_G\,S\,C_{ab},\qquad C_{ab}:=S_0-A=\sum_q\frac{\mu_qe_q}{|d_q|}\Bigl(1-\frac{e_qd_q}{d_q^2}\Bigr),
$$

$$
c_2(p):=\lim_{s\to0}\frac{\dot\pi_c}{s^2}=\frac{\kappa_G}{S}\Bigl[(2-p)S_0-\frac{A}{2}(1-2p)\Bigr], \qquad\text{且当 }C_{ab}=0\text{ 时 }c_2=\frac{3\kappa_GS_0}{2S}.
$$

**三条推论**（本节其余部分全靠它们）：

- **(i) $c_0$ 的符号是池的常数。** $c_0(p)=\kappa_G\sqrt{p(1-p)}\,C_{ab}$：在 $(0,1)$ 上**要么恒正、要么恒负、要么恒零**——不存在"变号"的中间情形。
- **(ii) $c_0\equiv0\iff C_{ab}=0$**，即 $\iff$ 一个有理数（有限和）为零。
- **(iii) $C_{ab}=0$ 时二阶系数也退化成一个常数倍数**：$c_2=3\kappa_GS_0/(2\sqrt{p(1-p)})$，符号 $=\operatorname{sgn}S_0$。

**证明** 由逐 prompt 的常数平移是流的对称（注 13.10c），可设 $r_q(b)=0$，即 $r_q=(d_q,0,e_q)$，于是 $\bar r_q=pd_q+se_q$。精确方差恒等式（`experiments/r4_checks.py` §E3，本文件 §A 再核）

$$
\sigma_q^2=p(1-p)d_q^2+s\,e_q(e_q-2pd_q)-s^2e_q^2
$$

给出 $a_q:=p(1-p)d_q^2$、$b_q:=e_q(e_q-2pd_q)$ 与

$$
\frac1{\sigma_q}=\frac{1}{S|d_q|}\Bigl(1-\frac{s\,b_q}{2S^2d_q^2}\Bigr)+O(s^2).
$$

记 $\Phi_a:=\kappa_G\sum_q\mu_q(r_q(a)-\bar r_q)/\sigma_q$（$F_a=\pi_a\Phi_a$，$\dot\pi_a=\pi_a(F_a-\pi\cdot F)$，与 §13.0 的 $\Pi$ 约定一致）。$r_q(a)-\bar r_q=(1-p)d_q-se_q$，故

$$
\Phi_a^{(0)}=\frac{\kappa_G}{S}\sum_q\mu_q(1-p)\operatorname{sgn}d_q=\kappa_G\frac{1-p}{S}\Sigma_{ab}=0,
$$

$$
\Phi_a^{(1)}=-\frac{\kappa_G}{S}\Bigl[S_0+\frac{1}{2p}\sum_q\frac{\mu_qe_q(e_q-2pd_q)d_q}{|d_q|^3}\Bigr] =-\frac{\kappa_G}{S}\cdot\frac{A}{2p},
$$

最后一步用了 $\sum_q\mu_qe_qd_q^2/|d_q|^3=\sum_q\mu_qe_q/|d_q|=S_0$。同理（$r_q(b)-\bar r_q=-pd_q-se_q$）

$$
\Phi_b^{(0)}=-\kappa_G\frac{p}{S}\Sigma_{ab}=0,\qquad \Phi_b^{(1)}=\frac{\kappa_G}{S}\cdot\frac{A-2S_0}{2(1-p)},\qquad \Phi_c^{(0)}=\frac{\kappa_G}{S}S_0 .
$$

于是 $\pi\cdot F=p^2\Phi_a+(1-p-s)^2\Phi_b+s^2\Phi_c$ 在 $s$ 的一阶为

$$
\pi\cdot F=\frac{\kappa_Gs}{2S}\bigl[A(1-2p)-2S_0(1-p)\bigr]+O(s^2),
$$

代入 $\dot\pi_a=p\,[p\Phi_a-\pi\cdot F]$ 与 $\dot\pi_c=s\,[s\Phi_c-\pi\cdot F]$ 即得两式（$\dot\pi_a$ 里 $p\cdot p\Phi_a^{(1)}=-pA/(2S)\kappa_G$ 与 $\pi\cdot F$ 的 $-pA(1-2p)/(2S)\kappa_G$ 合并成 $-A(1-p)$）。$C_{ab}=0$ 时把 $A=S_0$ 代入 $c_2$ 得 $S_0\bigl[(2-p)-\frac12(1-2p)\bigr]/S=\frac32S_0/S$ ✓。$\square$

**机器核验**（`experiments/r10_edges.py`，exit $0$）

- §A：用 sympy 对**一般 $K$**（$K=2,3$，符号 $\mu_q$、$d_q=\epsilon_qD_q$、$e_q$）重做整个展开，验证上式与

$$
c_0=\kappa_GS(S_0-A)-\tfrac43p^{3/2}\sqrt{1-p}\,\Sigma_{ab}
$$

（**一般边**，$\Sigma_{ab}\ne0$ 时多出的一项）——偏差 **$0$**（精确）。
- §B：三个具名池（$120^\circ$、评审反例、$a=-4,b=-1$）$+$ $40$ 个随机退化边池，$c_0,c_2$ 与全 ODE 的最大相对偏差 $4.6\times10^{-6}$（$c_0$）、$1.2\times10^{-5}$（$c_2$）。
- 评审给的四个数 $-3.000/-2.750/-2.750/-1.800$ 由闭式**复现到 $6$ 位**（$p=0.5/0.3/0.7/0.1$）。
- 评审反例池：$S_0=A=-6.5$、$C_{ab}=0$、$c_2(1/2)=-13.000000$（评审实测 $-12.99999886$）。

**注 13.17a（与 §13.9.1 的 $R_0,R_2$ 的关系）** $120^\circ$ 池的 $(R_0,R_2)$ 是命题 13.17 的特例：该池 $\Sigma_{01}=0$、$S_0=-\frac3{20}$、$A=-\frac{51}{40}$，故 $C_{01}=\frac98$、$\kappa_GC_{01}=\frac34$——正是引理 13.12′ 里的 $\frac34\sqrt{p(1-p)}$。所以旧引理 13.12′ 的**代数形式对、符号不对**：它把一个池常数写成了"$\ge c_I>0$"。

**注 13.17b（为什么 $c_0$ 必须是常数乘以 $\sqrt{p(1-p)}$）** 直观上，$\dot\pi_a$ 在 $s=0$ 处为 $0$（退化边上处处是平衡点），一阶项必然正比于"$\sigma_q$ 的 $s$ 修正"；而 $\sigma_q$ 的修正里 $p$ 的依赖只有 $b_q=e_q(e_q-2pd_q)$ 这一处，它与 $1/\sigma_q$ 的 $1/(p(1-p))$ 修正相乘后，$p$ 的二次项恰好被 $\sum_q\mu_qe_qd_q^2/|d_q|^3=S_0$ 这个恒等式吸收。命题 13.17 的证明把这个"吸收"写成了两行。

### 13.13.2 定理 13.15′（三支）

**定理 13.15′** 设 $|A|=3$、$K\ge1$、$\mu\in\Delta_K^\circ$、(H0)，且

(a) $F$ 在 $\operatorname{int}\Delta_3$ 上无零点。

> **（H0）的准确措辞（`review-r7.md` §2.3）**：要**对每个顶点图**都读一遍，即**所有** $r_q(a)$（$a\in A$，$q\in[K]$）**两两不等**。只按 $a=0$ 的图写一次不够：若某条边 $\{a,b\}$ 上 $r_q(a)=r_q(b)$，则该边上 $\sigma_q\equiv0$、$F$ 无定义，边上的流也就无从谈起。命题 13.17 的 $d_q=r_q(a)-r_q(b)\ne0$ 正是这一条。

则对任意 $\pi(0)\in\operatorname{int}\Delta_3$，$\omega(\pi(0))$ **属于**下列三类之一（②③ 可以重叠）：

① 单个顶点 $e_a$；
② 一个 cycle graph（由顶点与连接轨构成；**§13.18 已证**：3-顶点环在 (a) 下不可能（引理 13.29），$K=2$ 与 one-hot 族连 3-环都没有（引理 13.26/13.27）；剩下**同宿环与 2-顶点环**是 open 的）；
③ **含于**某条退化边（$\Sigma_{ab}=0$）——**允许含端点**（否则整条闭边既不属于 ①、也不在相对内部、也不是有限平衡点 $+$ 连接轨的 cycle graph）。在本文分析的情形里它是单点（命题 13.18），但分类陈述不能先验地排除闭子段。

**证明** $\Delta_3$ 紧、正向不变，故 $\omega\ne\varnothing$，紧、连通、不变。P–B 三分（在 $\tau$ 吹起坐标里做，§13.9.3）：$\omega$ 是平衡点、周期轨、或 cycle graph。

- 周期轨被**指标定理**排除：$\gamma$ 围成的圆盘 $D\subset\operatorname{int}\Delta_3$（凸），$\dot\pi$ 在 $\gamma$ 上无零点，故 $\gamma$ 的指标为 $+1$，等于 $D$ 内零点指标之和；由 (a)，$D$ 内无零点，矛盾。
- 内部平衡点被 (a) 排除。
- 边界上的平衡点：三个顶点；非退化边（$\Sigma_{ab}\ne0$）的内点**不是**平衡点（定理 13.5：限制流恒等于 $\Sigma_{ab}$ 的非零倍数），且由第 1 步的连续性论证这些点也**不可达**；退化边的内点**全部**是平衡点。
- 周期轨已被排除，故 $\omega$ 只能是：顶点、退化边内点、或 cycle graph。$\square$

**注 13.15′a（这一条不需要任何数值输入）** 13.15′ 的证明只用了 (a) $+$ 指标定理 $+$ P–B $+$ 定理 13.5 $+$ 第 1 步。它**不**声称第三支何时发生——那正是下一小节的事。所以旧 13.15 的"$\Sigma$ 条件"被完全去掉：$\Sigma$ 只在"哪些边是退化边"里出现。

### 13.13.3 定理 13.15″（可判定的横截条件）

**定理 13.15″** 在 13.15′ 的假设下再加

(c) 对**每条**退化边 $\{a,b\}$（$\Sigma_{ab}=0$）：或 $C_{ab}\ne0$，或（$C_{ab}=0$ 且 $S_{0,ab}>0$），

则对任意 $\pi(0)\in\operatorname{int}\Delta_3$，$\omega(\pi(0))$ 是**顶点或 cycle graph**——第三支不发生。

**证明** 设 $\omega$ 含退化边 $\{a,b\}$ 的内点 $\pi^\star=(\pi^\star_a,\pi^\star_b,0)$，$p^\star=\pi^\star_a\in(0,1)$。取紧区间 $I\ni p^\star$、$I\subset(0,1)$。

*情形 $C_{ab}\ne0$*：由命题 13.17，$\dot\pi_a=s\,c_0(p)(1+O(s))$、$\dot\pi_c=s^2c_2(p)(1+O(s))$，且 $|c_0(p)|=\kappa_G\sqrt{p(1-p)}|C_{ab}|\ge c_I>0$、$|c_2(p)|\le C_I$ 于 $I$。于是对 $s\le s_0$

$$
\Bigl|\frac{\mathrm ds}{\mathrm dp}\Bigr|=\Bigl|\frac{\dot\pi_c}{\dot\pi_a}\Bigr|\le\frac{C_I}{c_I}\,s \;\Longrightarrow\; s\ge s_1e^{-(C_I/c_I)|I|}>0,
$$

与 $s(t)\to0$ 矛盾 ✓。（**两种符号的 $C_{ab}$ 都一样**：被推离边的方向不影响"逼近不了"。）

*情形 $C_{ab}=0$、$S_{0,ab}>0$*：此时 $c_0\equiv0$，$\dot\pi_a=O(s^2)$；而 $c_2=\frac{3\kappa_GS_0}{2\sqrt{p(1-p)}}\ge\gamma>0$ 于 $I$，故 $s\le s_0$ 时 $\dot\pi_c\ge\frac\gamma2s^2>0$：$s$ 严格增，**不可能** $\to0$ ✓。$\square$

**注 13.15″a（"可判定"是什么意思）** (c) 是**闭式的有限和**：给定池，算 $K$ 项 $d_q,e_q$，做 $O(K)$ 次乘除和比较。**不需要 Sturm、不需要结式、不需要网格**。(a) 仍是逐池可判的（结式 $+$ 精确 Sturm，§13.9 第 1 步的工具链），但**不可由 $\Sigma$ 预判**（注 13.15a′ 的 $600$ 池实验，$1$ 个混合签名）。所以 13.15″ 的准确身份是：**假设可判定的条件定理**，而不是"由 $\Sigma$ 分类的族定理"。

**注 13.15″b（$C$ 不是 $\Sigma$ 的函数；`r10_edges.py` §C）** 三个池

$$
K=2,\ \mu=(\tfrac12,\tfrac12),\ r_1=(1,0,E_1),\ r_2=(0,1,1+E_2),\qquad (E_1,E_2)=(1.2,1.0),\ (2.0,0.1),\ (1.5,0.5)
$$

的 $\Sigma$ 签名**完全相同**（$(0,-1,-1)$，恰一条零边），而

$$
C_{01}=+0.880,\qquad -0.945,\qquad 0.000 .
$$

这直接否证了"只看 $\Sigma$ 就能分类池"的路线，也说明评审说的"$c$ 不是 $\Sigma$ 的函数"在**退化边上**依然成立（$c_0$ 的形状固定为 $\sqrt{p(1-p)}$ 乘常数，但那个常数不是 $\Sigma$ 的函数）。

### 13.13.4 命题 13.18（第三支**确实**发生）

**命题 13.18** 设某条退化边 $\{a,b\}$ 满足 $C_{ab}=0$、$S_{0,ab}<0$。则存在 $\operatorname{int}\Delta_3$ 中的非空开集 $U$，使对每个 $\pi(0)\in U$，$\omega(\pi(0))$ 是该边的一个相对内点。

**证明** 取紧区间 $I\subset(0,1)$ 与 $s_0>0$。由命题 13.17，$C_{ab}=0$ 时

$$
\dot\pi_a=O(s^2),\qquad \dot\pi_c=s^2c_2(p)(1+O(s)),\qquad c_2(p)=\frac{3\kappa_GS_0}{2\sqrt{p(1-p)}}.
$$

由 $S_0<0$，$c_2\le-\gamma<0$ 于 $I$。于是 $s\le s_0$ 时 $\dot\pi_c\le-\frac\gamma2s^2$，故 $s$ 单调降且 $s(t)\le 1/(\frac\gamma2t+s_0^{-1})\to0$；同时 $|\dot\pi_a|\le Ms^2$ 给出 $\int_0^\infty|\dot\pi_a|\,\mathrm dt\le\frac{2M}{\gamma}s_0$，故 $p(t)$ 收敛到某 $p^\star$，且 $|p^\star-p(0)|\le\frac{2M}\gamma s_0$。取 $U=\{\pi:\ p\in I\text{ 的内部},\ 0<s<s_0\text{ 充分小}\}$ 即可保证 $p^\star\in(0,1)$。$\square$

**注 13.18a（这条不需要 (a)）** 13.18 是**边附近的局部**陈述，不引用 (a)：即使池有内部平衡点，$s$ 足够小的初值仍然被边吸住。所以评审反例的第三支见证是**定理**，不是数值观察：该池 $C_{01}=0$、$S_{0,01}=-\frac{13}{2}<0$，故 13.18 直接给出一个开集收敛到 $\{0,1\}$ 的内点，而数值积分（$10^{-6}$ 精度）给出 $(0.4999935,0.4999935,1.29\times10^{-5})$，与 $\pi_2\sim1/(13t)$ 一致。

### 13.13.5 三支的见证与残余分支

| 分支 | 见证 | 状态 |
|---|---|---|
| ① 顶点 | $120^\circ$ 池：$\omega=\{e_0\}$（定理 13.9′，无条件） | **有** |
| ② cycle graph | 3-顶点环：(a) 下排除（§13.18.4）；$K=2$/one-hot：无 3-环（§13.18.1–2） | **同宿环/2-顶点环 open；无见证** |
| ③ 退化边相对内点 | 评审池 $K=2,\mu=(\frac12,\frac12),r_1=(1,0,-6),r_2=(0,1,-6)$，由命题 13.18（$C=0,S_0=-\frac{13}2<0$） | **有** |

**分支 ② 为什么难** 在 $|A|=3$ 的平面流里，$e_a$ 与 $e_b$ 之间的异宿连接需要一条把两者连起来的轨；由 13.9′ 的图表分析（$\varphi$ 的符号模式），$120^\circ$ 池的 $e_1,e_2$ 根本不是 $\omega$-极限点，所以那里没有环。要造环需要两个顶点**同时**被径向吸引且互相连接——这是 $|A|=3$ 里唯一没有构造的例子。**本文件不声称它不存在**（旧的"第 4 步"正是错在这里）。

**注 13.15c（残余的 $C_{ab}=0,S_{0,ab}=0$）** 此时 $c_0\equiv c_2\equiv0$，命题 13.17 的**二阶展开不能判定**；需要三阶项——**命题 13.20 已经把它做出来了**（闭式 $\alpha,\beta$ + 推论 13.20′ 的递归判据）。残余格因此不是 open：它要么在第三阶被判定（$\alpha$ 无零点），要么落到第四阶。它是代数余维 $2$ 的条件（两个有理数同时为零）。

**命题 13.20**（残余格的三阶胚：闭式） 在残余格 $C_{ab}=S_{0,ab}=0$ 上，沿用命题 13.17 的记号并令

$$
g_{q,1}=-\frac{b_q}{2S^3|d_q|^3},\qquad g_{q,2}=\frac{3b_q^2}{8S^5|d_q|^5}+\frac{e_q^2}{2S^3|d_q|^3},\qquad b_q=e_q(e_q-2pd_q),
$$

$$
X=\sum_q\mu_qd_qg_{q,2},\qquad Y=\sum_q\mu_qe_qg_{q,1},\qquad Z=\sum_q\mu_q(e_q-pd_q)g_{q,1}.
$$

则对每个紧 $I\subset(0,1)$、$p\in I$、$s\in(0,s_0)$

$$
\dot\pi_a=s^2\,\alpha(p)+O(s^3),\qquad \dot\pi_c=s^3\,\beta(p)+O(s^4),
$$

$$
\alpha(p)=\kappa_G\,p(1-p)\bigl[2p(1-p)X+(1-2p)Y\bigr],\qquad \beta(p)=\kappa_G\Bigl[Z+Xp(1-p)(1-2p)+Y\bigl(1-2p+2p^2\bigr)\Bigr].
$$

**证明** 同一台展开（命题 13.17 的证明）多做一阶：$\sigma_q^{-1}=g_0+sg_1+s^2g_2+O(s^3)$，于是 $\Phi_a^{(2)}=(1-p)X-Y$、$\Phi_b^{(2)}=-pX-Y$、$\Phi_c^{(1)}=Z$（最后一步用了 $\sum_q\mu_qe_qg_0=S_0/S=0$）。代入 $\dot\pi_a=p[p\Phi_a-\pi\cdot F]$、$\dot\pi_c=s[s\Phi_c-\pi\cdot F]$ 并收集 $s^2$、$s^3$ 即得。$\square$

**推论 13.20′**（残余格的判据；与 13.15″ 同一台 germ 论证） 若 $\alpha$ 在 $(0,1)$ 上**无零点**，则退化边不可达（第三阶）：由 $\dot p=s^2\alpha(1+O(s))$、$\dot s=s^3\beta(1+O(s))$ 得 $|\mathrm ds/\mathrm dp|=s|\beta/\alpha|\le Cs$，与 13.15″ 的情形 $C_{ab}\ne0$ 完全相同。若 $\alpha$ **有**零点，则这一格在第三阶不能判定，需第四阶；判据**逐阶递归**，每一阶都是"一个有理函数在 $(0,1)$ 上的符号问题"。

**机器核验**（`experiments/r11_edge3.py`，exit $0$）
- $\alpha,\beta$ 的闭式与全 ODE 的最大偏差 $2.4\times10^{-4}$（$5$ 个随机残余池 $+$ 具名 $K=4$ 例）。
- $78$ 个随机残余池（$K=4$，$\Sigma_{01}=0$、$S_0=A=0$、$F\not\equiv0$）：**$69$ 个** $\alpha$ 在 $(0,1)$ 无零点（第三阶即判定"边不可达"），**$9$ 个** 需要第四阶。
- 具名 $K=4$ 例（$d=(1,-1,1,-1)$、$e=(3,-1,\frac32,-\frac52)$、$\mu=(\frac16,\frac16,\frac13,\frac13)$）：$\alpha>0$ 于 $(0,1)$，故边不可达；全 ODE 从 $(0.4,0.35,0.25)$ 出发收敛到 $e_2$（顶点），与判据一致。

**命题 13.23**（$K\le3$ 时残余格真空：Cauchy–Schwarz 等式情形） 设 $K\in\{2,3\}$、$\mu\in\Delta_K^\circ$。则残余格 $C_{ab}=S_{0,ab}=A_{ab}=0$（在一条退化边上）推出 $F\equiv0$ 于开单纯形，故被 13.15′/13.15″ 的 (a) 排除。

**证明** 在 $\varepsilon=0$ 层写 $\rho_q:=e_q/d_q$、$g_q:=\sqrt{y_1+y_2\rho_q^2}>0$、$v_q:=\rho_q/g_q$，并记 $\sigma_q:=\mu_q\operatorname{sgn}d_q$（$\sum_q\sigma_q=\Sigma_{ab}=0$）。由 $s_q=|d_q|g_q$，三条条件变成

$$
\sum_q\sigma_q=0,\qquad \sum_q\sigma_qv_q=0,\qquad \sum_q\sigma_qv_q^2=0 .
$$

（中间一条是 $S_0=0$：$e_q/s_q=\operatorname{sgn}(d_q)\rho_q/g_q$；最后一条是 $A=0$：$e_q^2\operatorname{sgn}(d_q)/|d_q|^3=\operatorname{sgn}(d_q)\rho_q^2/(|d_q|g_q^2)$，乘 $|d_q|^2$ 并注意 $y$ 的归一化。）且 $v_q^2<1/y_2$，故 $v_q$ 有界。

$K=2$：$\sigma_1=-\sigma_2\ne0$ 给出 $v_1=v_2$、$v_1^2=v_2^2$，无需额外论证即 $v_1=v_2$。

$K=3$：$\sum\sigma_q=0$ 且三个 $\sigma_q\ne0$，故符号必是"两同一异"。不妨 $\sigma_1>0>\sigma_2,\sigma_3$，即 $\mu_1=\mu_2+\mu_3$（乘公因子后）。两条矩条件给出

$$
(\mu_2+\mu_3)v_1=\mu_2v_2+\mu_3v_3,\qquad (\mu_2+\mu_3)v_1^2=\mu_2v_2^2+\mu_3v_3^2 .
$$

第一式平方、与第二式乘 $(\mu_2+\mu_3)$ 比较，得

$$
(\mu_2v_2+\mu_3v_3)^2=(\mu_2+\mu_3)(\mu_2v_2^2+\mu_3v_3^2),
$$

这正是 Cauchy–Schwarz 的**等式情形**，故 $v_2=v_3$；代回得 $v_1=v_2$。于是 $\rho_1=\rho_2=\rho_3=:\rho$，即 $e_q=\rho\,d_q$ 对一切 $q$，亦即 $r_q=d_q(1,0,\rho)$——所有 prompt 的奖励向量**成比例**（符号由 $d_q$ 携带）。此时 $\Pi r_q/\sigma_q=\operatorname{sgn}(d_q)\cdot$（同一个向量），故

$$
F=\kappa_G\Bigl(\sum_q\mu_q\operatorname{sgn}d_q\Bigr)\cdot\frac{\Pi e_a}{\sqrt{\pi_a(1-\pi_a)}}=0
$$

（最后一步用 $\Sigma_{ab}=0$），即**整个开单纯形都是平衡点**，(a) 不成立 ✓。$\square$

**注 13.23a** $K\ge4$ 时结论**不成立**（命题 13.20 的具名 $K=4$ 例 $F\not\equiv0$）：$K=4$ 的矩条件 $\sum\sigma_qv_q^k=0$（$k=0,1,2$）有非平凡解，所以"残余格真空"只到 $K=3$。这与 `review-r8.md` §4 的 242 条射线（全部退化）一致，并解释了为什么。

**注 13.20a（残余格不是真空）** $K\ge4$ 时残余格有**非平凡**成员：上面的 $K=4$ 例 $F\not\equiv0$（$|F|\sim5\times10^{-3}$），轨道确实移动并收敛到顶点。所以 13.20 不是空转；$K=2$ 时残余格反而退化（$\Sigma=0$、$S_0=0$ 强制 $r_2=-\lambda r_1$，于是 $F\equiv0$，被 (a) 排除——这正是下面那条观察）。

**K=2 时残余格整格退化**：$\Sigma_{ab}=0$ 给出 $\mu_1=\mu_2$、$\varepsilon_2=-\varepsilon_1$，于是 $S_0=0$ 即 $e_2/D_2=-e_1/D_1$，故 $r_2=-(D_2/D_1)r_1$——两条 prompt 的奖励是**负倍数**，于是 $\Pi r_2=-\lambda\Pi r_1$、$\sigma_2=\lambda\sigma_1$、$F=\kappa_G(\mu_1-\mu_2)\Pi r_1/\sigma_1\equiv0$：**整个开单纯形都是平衡点**，被 (a) 排除。所以残余格在 $K=2$ 是真空的（注 13.20a 的 $K=4$ 例说明 $K\ge4$ 不是）。**另一个干净的观察**：子情形 $e_q\equiv0$（即 $r_q(c)\equiv r_q(b)$，动作 $b,c$ 在每条 prompt 上同值）**也不在 scope 内**。理由：此时 $\Pi r_q=d_q\Pi e_a$、$\sigma_q=|d_q|\sqrt{\pi_a(1-\pi_a)}$（$\Pi$ 是 §13.0 的投影，$\Pi e_a=e_a-\pi$），故 $s_q^{-1}\Pi r_q=\operatorname{sgn}(d_q)\,\Pi e_a/\sqrt{\pi_a(1-\pi_a)}$ 与 $q$ 无关（差一个符号），于是

$$
F=\kappa_G\sum_q\mu_q\frac{\Pi r_q}{\sigma_q}=\frac{\kappa_G\,\Sigma_{ab}}{\sqrt{\pi_a(1-\pi_a)}}\,\Pi e_a=0
$$

——**整个开单纯形都是平衡点**（$F\equiv0$），(a) 当然不成立。所以"残余格"至少在这个子情形里是**真空**的；一般情形（$e_q$ 有正负但 $S_0=A=0$）需要三阶分析，本文不做。

**注 13.15d（旧 13.15 的三处，逐条）**
1. **(b) 既不充分也不必要**（评审 §2.4）：不必要——两条零边共享一个顶点时，"$\{0,1\}$ 段 $\to e_0\to\{0,2\}$ 段"是合法异宿环；不充分——评审反例。**13.15′/13.15″ 已把 (b) 整个删掉**：$\Sigma$ 只用于**识别**退化边，(c) 才是判据。
2. **同宿环只能挂在退化边端点上**：13.9′ 里由图表分析成立，13.15 里没有对应证明——13.15′ 把它降级为"② 是一支"，不再声称排除。
3. **$K\ge3$**：评审反例的 $K=2$；他们的对称构造在 $K\ge3$ 失效（要保持 $0\leftrightarrow1$ 对称需 $r_3(0)=r_3(1)$，那会让 $\sigma_3\equiv0$ 于该边）。13.15′ 的 ③ 对**任意 $K$** 都可能，但见证目前只有 $K=2$。

---

## 13.14 引理 13.14（角点的二次排斥；`review-r6.md` §10.3 P0-1）

> 这一节回答 `review-r6.md` §3 的"真正的洞"：同宿轨从 $e_0$ 出发时可能在 $y_2=\pi_2/\varepsilon\ll1$ 处离开，那里 $\varphi=O(y_2^2)$ 与 $O(\sqrt\varepsilon)$ 余项同阶。**结果是好的，而且原因是结构性的。**

**设定** 顶点 $e_0$ 的图：$\varepsilon=1-\pi_0$、$y_b=\pi_b/\varepsilon$（$b=1,2$）、$y_1+y_2=1$。角点是 $y_2\to0$（即 $\pi_2\ll\pi_1$，$e_0$ 图与**退化边** $\{0,1\}$ 的交叠区）。

**引理 13.14**（角点的二次排斥） 对 §13.6.1 的 $120^\circ$ 池，

$$
\langle y^2,h\rangle\Big|_{y_2=0}=0,\qquad \dot y_2=\Xi\,y_2^2+O(y_2^3)+O(\varepsilon)\quad(\tau\text{-时间}),\qquad \Xi=+0.2250000\ldots>0 .
$$

即角点**以二次速率排斥**。于是存在 $c_1=\frac15$ 与 $K=5$：在 $\{y_2\ge K\sqrt\varepsilon\}$ 上 $\dot y_2\ge c_1y_2^2$。

**证明**

(1) *一阶项为零，而且原因是结构性的*。$s_q(y)=\sqrt{y_1\Delta_{q,1}^2+y_2\Delta_{q,2}^2}\to|\Delta_{q,1}|$ 于 $y_2\to0$，故

$$
h_1\big|_{y_2=0}=\kappa_G\sum_q\mu_q\frac{\Delta_{q,1}}{|\Delta_{q,1}|}=\kappa_G\sum_q\mu_q\operatorname{sgn}(\Delta_{q,1})=\kappa_G\,\Sigma_{01}=0 ,
$$

因为 $\{0,1\}$ 正是本池的**退化边**（$\Sigma_{01}=\frac12-\frac3{10}-\frac15=0$）。于是
$\langle y^2,h\rangle=y_1^2h_1+y_2^2h_2\to0$ ✓。**换句话说：退化边既是"边不可达"的来源，也是角点退化的来源——同一件事的两面。**

(2) *首项系数*。sympy 精确：$h_2|_{y_2=0}=\frac1{10}$、$\langle y^2,h\rangle=(0.325)\,y_2+O(y_2^2)$。代入
$\dot y_2=-y_2(y_2h_2-\langle y^2,h\rangle)$ 得 $\dot y_2=-y_2[(0.1)y_2-(0.325)y_2]+O(y_2^3)=0.225\,y_2^2+O(y_2^3)$ ✓。

(3) *数值确认*（`experiments/r7_corner.py`）：用全 ODE 算 $\dot y_2/y_2^2$（$\tau$-时间），

| $\varepsilon$ | $y_2=10^{-2}$ | $10^{-3}$ | $10^{-4}$ |
|---|---|---|---|
| $10^{-3}$ | 0.211535 | 0.223723 | 0.224973 |
| $10^{-5}$ | 0.211429 | 0.223613 | 0.224862 |
| $10^{-7}$ | 0.211428 | 0.223611 | 0.224861 |

与 $0.225$ 的偏差随 $y_2\to0$ 消失、且与 $\varepsilon$ **无关**——这正是"二次律 + $O(y_2^3)$"的签名 ✓。

(4) *余项比较*。$\tau$-方程的余项是 $O(\varepsilon)$，二次项是 $0.225y_2^2$，故二次项占优当且仅当 $y_2\gg\sqrt{\varepsilon/0.225}=2.11\sqrt\varepsilon$。取 $K=5$ 即得 $c_1=1/5$ ✓。$\square$

**注 13.14a（壳 $y_2\lesssim\sqrt\varepsilon$：第三次吹起）** 令 $w:=y_2/\sqrt\varepsilon$。由 $y_2=w\sqrt\varepsilon$ 与 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda$（角点处 $\Lambda=2h_1=O(y_2)=O(\sqrt\varepsilon)$，故 $\dot\varepsilon=O(\varepsilon^{5/2})$）得

$$
\dot w=\sqrt\varepsilon\,\bigl(\Xi\,w^2+O(\sqrt\varepsilon)\bigr),
$$

故在 $\{w\ge w_0>0\}$ 上 $\dot w\ge\frac{\Xi}{2}\sqrt\varepsilon\,w^2>0$：**壳内也排斥**，只是时间尺度是 $\tau=O(1/\sqrt\varepsilon)$（仍然有限）。所以整条角点通道都在把轨道推出去。**如实标注**：$w\lesssim\sqrt[4]{\varepsilon}$ 的最内层壳里 $\sqrt\varepsilon$ 余项与主项同阶，仍需要第四个尺度；本文不声称该最内层。

**注 13.14b（这条与 13.13′ 的关系：**不再是依赖**；第七轮改写后 13.13′ 由二分法闭合，13.14 只服务速率 scope**）**
1. **它支撑速率、不支撑 13.13′**：13.13′ 由 §13.9.2 的 (A)(B)(C) 三支闭合（不涉及壳）；13.14 说明角点二次排斥，从而使"$y$ 不会被卡在 $y_2=0$"更可信——但**不被 13.13′ 引用**。
2. **但仍不是完整的证明**：注 13.14a 的最内层壳（$y_2\lesssim\varepsilon^{1/4}$）未处理，且 13.13′ 的其余部分（$y$ 在 $[y^\star+\delta_0/2,1-\delta_0]$ 上的渡越）仍是原来的四行。
3. **速率需要这条引理（第八轮改回）**：全单纯形上的 $1-\pi_0\sim139.400/t^2$ 在 **(H-corner)** 下成立（§13.9.4 的 13.9″），而 (H-corner) **就是**这条引理只证了 $\{y_2\gtrsim\sqrt\varepsilon\}$ 的那一半。注 13.14a 的"最内层壳"正是缺口；§13.9.5 给出它的结构恒等式与一阶符号。

**注 13.14c（这条结论的形状值得记下来）** "**退化边 $\Rightarrow$ 角点退化 $\Rightarrow$ 二阶项为零 $\Rightarrow$ 角点二次排斥**"是一条**结构性**的链：池越接近退化边，角点排斥越"弱一阶"但仍然是排斥。这与"退化边本身不可达"（引理 13.12′）是同一枚硬币的两面。

---

## 13.15 命题 13.16（退化边 $\iff$ 角点一阶项消失）；V1/V2 的收尾

### 13.15.1 命题 13.16

**命题 13.16**（退化边与角点退化的等价） 设 $|A|=3$、$a\ne b$，$\Sigma_{ab}:=\sum_q\mu_q\operatorname{sgn}(r_q(a)-r_q(b))$。在顶点 $a$ 的图上（$y_c=\pi_c/\varepsilon$，$c\ne a$），角点 $y=e_b$（即 $y_b\to1$、其余 $y_c\to0$）处有**精确恒等式**

$$
h_b\big|_{y=e_b}=\kappa_G\sum_q\mu_q\frac{\Delta_{q,b}}{|\Delta_{q,b}|}=\kappa_G\,\Sigma_{ab}, \qquad \langle y^2,h\rangle\big|_{y=e_b}=h_b , \qquad \dot y_b=-\kappa_G\,\Sigma_{ab}\,(1-y_b)+O\bigl((1-y_b)^2\bigr).
$$

因此

$$
\boxed{\ \Sigma_{ab}=0\iff h_b(e_b)=0\iff \text{角点的线性项消失（此后为二次）}\ }
$$

**证明**（两行，两个方向同时给出）：$y\to e_b$ 时 $y_b\to1$，故 $s_q(y)=\bigl(\sum_c y_c\Delta_{q,c}^2\bigr)^{1/2}\to|\Delta_{q,b}|$，于是 $h_b\to\kappa_G\sum_q\mu_q\Delta_{q,b}/|\Delta_{q,b}|=\kappa_G\Sigma_{ab}$ ✓。又 $\langle y^2,h\rangle=y_b^2h_b+\sum_{c\ne b}y_c^2h_c\to h_b$ ✓。最后
$y_bh_b-\langle y^2,h\rangle=h_b[(1-\delta)-(1-\delta)^2]-\delta^2h_{c}+O(\delta^3)=\delta h_b+O(\delta^2)$（$\delta:=1-y_b$），代入 $\dot y_b=-y_b(y_bh_b-\langle y^2,h\rangle)$ 即得第三式 ✓。$\square$

**注 13.16a（为什么这条有独立价值）** 它把三件此前分开的事焊成一条链：

$$
\underbrace{\Sigma_{ab}=0}_{\text{边 }\{a,b\}\text{ 是退化边（定理 13.5）}} \iff \underbrace{h_b(e_b)=0}_{\text{角点处 }h\text{  vanish}} \iff \underbrace{\dot y_b=-\kappa_G\Sigma_{ab}(1-y_b)+\ldots\ \text{的一次项为 }0}_{\text{角点二次退化}}
$$

- **正向**解释了为什么第三支只能挂在**退化边**上：非退化边的角点是**指数**排斥/吸引的（速率 $\kappa_G|\Sigma_{ab}|$），只有当 $\Sigma_{ab}=0$ 时角点才退化成二次——那是唯一能让轨道在角点附近"停留"的通道。（第八轮：这个"必要条件"的说法只对**角点通道**成立；对**边内点**，真正的判据是命题 13.17 的 $C_{ab}$，见 §13.13。）
- **反向**给出构造：想造"角点慢通道"，必须让 $\Sigma_{ab}=0$。
- 对 $120^\circ$ 池：$\Sigma_{01}=0$ ⟹ $h_1(e_1)=0$ ⟹ $\langle y^2,h\rangle|_{y_2=0}=0$ ⟹ 二次；系数由引理 13.14 给出 $+0.225$。

**机器核验**：`experiments/r8_shell.py`（exit 0）在 $300$ 个随机池上验证恒等式 $h_b|_{y=e_b}=\kappa_G\Sigma_{ab}$（最大相对偏差 $3.4\times10^{-14}$）与动力学线性系数 $-\kappa_G\Sigma_{ab}$（偏差 $0$）。

### 13.15.2 V1：$w=y_2/\sqrt\varepsilon$ 的单调性

**结论：在扫描范围内 $w$ 单调不减，$30/30$ 个格点上 $\dot w>0$（最小 $+2.25\times10^{-11}$，在 $(\varepsilon,y_2)=(10^{-8},10^{-7})$）。**

理论形式（由引理 13.14 与 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda$）：

$$
\dot w=\sqrt\varepsilon\Bigl[\underbrace{\Xi\,w^2+\tfrac12w\Lambda}_{\text{主项 }\ge0\text{ 当 }w>0}\Bigr]+O(\sqrt\varepsilon),\qquad \Xi=0.225>0 .
$$

**它能做什么、不能做什么**：
- **能**：$w$ 单调 ⟹ 一旦 $w\ge K$ 就永远 $\ge K$，于是由引理 13.14 的 $c_1y_2^2$ 下界，$y_2$ **不会**再变小——角点通道一旦被穿过就不可回访。
- **不能**：单调性不给出**定量**的 $\dot w\ge c>0$，所以"$w$ 从 $w_0\ll1$ 增长到 $K$"这一步仍未证。要闭合它需要 $\dot w\ge c\sqrt\varepsilon w^2$ 型的一致下界（等价于第四次吹起）。
- **已证 vs 未证**：**已证**——$w$ 在数值扫描上单调、角点主部二次排斥（系数 $0.225$）；**未证**——壳内 $w$ 的定量增长率。所以 13.14 的准确 scope 是"$y_2\gtrsim5\sqrt\varepsilon$ 上二次排斥；壳 $y_2\lesssim5\sqrt\varepsilon$ 上行为未知但**不可回访**"。

### 13.15.3 V2：定理 13.15 的 (a) 无无参数判据（判死路）

在 U2（$\Sigma$-签名，600 池、13 个签名、1 个混合）之后，按任务书只再试**一个**不变量：**角点 $h$ 的符号向量**

$$
\bigl(\operatorname{sgn}h_b(e_b)\bigr)_{a\ne b}\in\{-1,0,+1\}^{6}
$$

（由命题 13.16，它等于 $\operatorname{sgn}\Sigma_{ab}$，所以这是 $\Sigma$-签名的重写；但按任务书要求仍做了独立实验以确认）。$600$ 个随机池、$8$ 个签名、**$1$ 个混合**（$(-1,+1,+1,-1,-1,+1)$：$1$ 个有内部零点、$13$ 个没有）。

**判定（死路，不再试第三个别的不变量）**：

$$
\boxed{\ \text{(a) 「}F\text{ 在 }\operatorname{int}\Delta_3\text{ 无零点」无无参数判据；对给定池可由结式 }+\text{Sturm 精确判定。}\ }
$$

因此 13.15′/13.15″ **只能是条件定理**，其假设 (a) 是**逐池可检查**的（`experiments/r5_q1.py` 的工具链：两条圆锥曲线、常首项系数、结式 $+$ 精确 Sturm），但**不可由 $\Sigma$ 或角点 $h$ 的符号预判**。在 report 里列为 **open problem**，不是"技术性条件"。（**第八轮补**：三条边全退化时 (b) 类的"至多一条零边"已被删掉，见 §13.13.3；这里死的只是 (a) 的**无参数**判据，不是 13.15″ 的可判定性——后者是闭式有限和。）

## 13.17 定理 13.25（$\Psi_a\ge0$ 的最优性判据：角点极限，任意 $|A|$）

> 这一节回答猜想 13.7‴′（"$\Psi_a\ge0$ $\Rightarrow$ 最优"）。结论不是无条件等价，而是**一条角点判据 + 一条反例**：
> - 若**所有** $\Sigma_{ab}>0$（每个角点都是径向吸引的），则 $\Psi_a\ge0$ 于整图 $\iff$ $e_a$ 最优（在 $\Lambda\ge0$ 的附加符号下）；
> - 若某个 $\Sigma_{ab}<0$，**蕴含失败**——给出一只显式池，$\Psi_a\ge0$ 于整图但 $e_a$ 严格非最优（命题 13.25′）。这比原猜想更强，且正接 13.7 的"结构性失明"。

**引理 13.25a**（角点极限） 在顶点 $e_a$ 的图上，

$$
\lim_{y\to e_b}\Lambda(y)=2\kappa_G\,\Sigma_{ab},\qquad \lim_{y\to e_b}\Psi_a(y)=\bar\delta_b\cdot 2\kappa_G\,\Sigma_{ab},
$$

其中 $\Psi_a(y)=\langle y,\bar\delta\rangle\Lambda(y)$、$\bar\delta_b=\bar r(a)-\bar r(b)$。

**证明** $y\to e_b$ 时 $\langle y,h\rangle\to h_b$、$\langle y^2,h\rangle\to h_b$（命题 13.16），故 $\Lambda\to2h_b=2\kappa_G\Sigma_{ab}$ ✓；$\langle y,\bar\delta\rangle\to\bar\delta_b$ ✓。$\square$

**定理 13.25**（$\Psi_a\ge0$ 的判据） 设 $e_a$ 是顶点、$\bar\delta_b=\bar r(a)-\bar r(b)$、$\Lambda$ 为其图上的径向指数。

(a) **（充分方向）** 若 $\Psi_a(y)\ge0$ 对**每个** $y\in\Delta_{K-2}^\circ$ 成立，且 $\Sigma_{ab}>0$，则 $\bar\delta_b\ge0$。特别地，若 $\Sigma_{ab}>0$ 对**所有** $b\ne a$ 成立，则 $e_a$ 是（弱）最优顶点。
(b) **（逆方向）** 若 $\bar\delta_b\ge0$ 对所有 $b$ 且 $\Lambda(y)\ge0$ 于整图，则 $\Psi_a\ge0$ 于整图。

**证明** (a) 由引理 13.25a，沿任意趋近 $e_b$ 的序列，$\Psi_a\to\bar\delta_b\cdot2\kappa_G\Sigma_{ab}$；左端 $\ge0$、$2\kappa_G\Sigma_{ab}>0$，故 $\bar\delta_b\ge0$ ✓；对每个 $b$ 都成立即 $\bar r(a)\ge\max_b\bar r(b)$ ✓。
(b) $\bar\delta\ge0\Rightarrow\langle y,\bar\delta\rangle\ge0$（$y$ 在单纯形上），再乘 $\Lambda\ge0$ ✓。$\square$

**命题 13.25′**（混合符号反例：$\Psi_a\ge0$ 不是最优性的充分条件） 在 one-hot 族取

$$
|A|=3,\quad a=0,\quad \mu=\Bigl(\tfrac3{10},\tfrac14,\tfrac9{20}\Bigr),\quad \sigma=(3.3333\ldots,\ 2,\ 27.2509\ldots),
$$

即 $\bar r=(1,\ \tfrac12,\ 12.2629\ldots)$、$\bar\delta=(\tfrac12,\ -11.2629\ldots)$。则

$$
\Sigma_{01}=\mu_0-\mu_1=+0.05>0,\qquad \Sigma_{02}=\mu_0-\mu_2=-0.15<0,
$$

$\Psi_0(y)\ge0$ 于**整图**（$\min\Psi_0=2.4\times10^{-6}>0$，`r14_lyap_gap_m2.py` §B2 的 $999$ 点扫描），但 $e_0$ **不是**最优顶点（$\bar r(0)=1<\bar r(2)=12.26$）。

**为什么可能** $\Lambda$ 在图上变号：$\Lambda(e_1)=2\kappa_G\Sigma_{01}>0$、$\Lambda(e_2)=2\kappa_G\Sigma_{02}<0$。反例把 $\langle y,\bar\delta\rangle$ 的零点**调到与 $\Lambda$ 的零点重合**（$y_1=0.9575$），于是两个因子的符号处处相同、乘积 $\ge0$，尽管 $\bar\delta_2<0$。$\square$

**注 13.25b（这把 13.7‴′ 变成了什么）** 原猜想是"$\Psi_a\ge0$ $\Rightarrow$ 最优"。现在是：

$$
\boxed{\ \Psi_a\ge0\ \text{于整图}\ \Longrightarrow\ \bar\delta_b\ge0\ \text{对每个}\ \Sigma_{ab}>0\ \text{的}\ b\ }
$$

即 **$\Psi_a$ 只能"看见"那些径向吸引的边**；对角点排斥的边（$\Sigma_{ab}<0$），它可以被 $\Lambda$ 的符号翻转"骗过"——命题 13.25′ 就是这样一个池。这正是 13.7 所说的**结构性失明**的一个精确形态：$Q/\|\nabla J\|^2\to-\infty$ 只保证在**吸引顶点**处更新方向与真实梯度反向；它**不能**保证该顶点是最优的，而当某条边是排斥的时候，连"$\Psi_a\ge0$"都不再是最优性的证据。

**机器核验**（`experiments/r14_lyap_gap_m2.py` §B，exit $0$）：(i) 六个角点上限 $\Lambda\to2\kappa_G\Sigma_{ab}$（偏差 $\le2\times10^{-6}$，来自 $y$ 的 $10^{-10}$ 截断）；(ii) 反例池上 $\min\Psi_0>0$ 且 $\bar r(0)<\max_b\bar r(b)$ ✓。

---

## 13.18 M4：cycle graph 支——两大族的严格无环、Condorcet 判据与指数引理

> 目标是把 13.15′ 的 ② 支处理掉。结论分四层：
> **(a)** $K=2$ 与 one-hot 族**严格无 3-环**（两条独立引理）；
> **(b)** 一般 $K$ 时循环 $\Sigma$ **确实可能**（显式 RPS 池），所以"由 $\Sigma$ 的代数结构普适排除"**是假的**；
> **(c)** 但**指数引理**说：循环 $\Sigma$ 迫使**内部平衡点存在**——于是在 13.15′ 的假设 (a)（无内部零点）下，**3-顶点 cycle graph 不可能**；
> **(d)** 剩下的只有同宿环与 2-顶点环；RPS 池给出它们的退化样本（内部中心，线性化 $0,\pm i\omega$）。

### 13.18.1 引理 13.26（$K=2$：加权多数是传递的）

**引理 13.26** 设 $K=2$、$\mu=(\mu_1,\mu_2)$、$\mu_1\ne\mu_2$。则对任意 $a\ne b$，

$$
\operatorname{sgn}\Sigma_{ab}=\operatorname{sgn}\bigl(r_{\hat q}(a)-r_{\hat q}(b)\bigr),\qquad \hat q:=\arg\max_q\mu_q .
$$

因而三个边符号 $\operatorname{sgn}\Sigma_{01},\operatorname{sgn}\Sigma_{12},\operatorname{sgn}\Sigma_{20}$ 是**同一个 prompt 的排序**，必传递，故**不可能**三者同号（不存在严格 3-环）。

**证明** $\Sigma_{ab}=\mu_1s_1+\mu_2s_2$，$s_q=\operatorname{sgn}(r_q(a)-r_q(b))\in\{\pm1\}$，$\mu_1+\mu_2=1$。若 $s_1=s_2$ 则 $\Sigma_{ab}=\pm1$，符号与两者一致 ✓；若 $s_1=-s_2$ 则 $\Sigma_{ab}=\pm(\mu_1-\mu_2)$，符号由较大的权重决定 ✓。两种情形都有 $\operatorname{sgn}\Sigma_{ab}=s_{\hat q}$。而 $(s_{\hat q}^{01},s_{\hat q}^{12},s_{\hat q}^{20})$ 是三个实数 $r_{\hat q}(0),r_{\hat q}(1),r_{\hat q}(2)$ 的两两比较，故不构成循环 ✓。$\square$

**注 13.26a** 这条**不**依赖 $\mu_1+\mu_2=1$ 之外的任何结构，也不依赖单 prompt 的权重对称性；它是"两选民多数不可能 Condorcet 循环"的定量版。

### 13.18.2 引理 13.27（one-hot 族：$\Sigma$ 是权重差）

**引理 13.27** 在 one-hot 族 $r_q=\sigma_qe_q$ 上（$\sigma_q>0$），

$$
\Sigma_{ab}=\mu_a-\mu_b\qquad(a\ne b).
$$

故 $\operatorname{sgn}\Sigma$ 是 $\mu$ 的**全序差**，必传递：$\Sigma_{ab}>0,\Sigma_{bc}>0\Rightarrow\Sigma_{ac}>0$。**不存在 3-环**。

**证明** $\Delta_{q,b}=r_q(a)-r_q(b)=\sigma_q(\delta_{qa}-\delta_{qb})$，故 $\operatorname{sgn}\Delta_{q,b}=+1$（$q=a$）、$-1$（$q=b$）、$0$（其余），于是 $\Sigma_{ab}=\mu_a\cdot1+\mu_b\cdot(-1)+0=\mu_a-\mu_b$ ✓。传递性由实数全序 ✓。$\square$

**推论 13.27a** one-hot 族**没有** 3-顶点 cycle graph；结合 17.8-C（图上流有严格 Lyapunov 函数、无周期轨）与 17.9b，其 $\omega$-极限只能是顶点、边点，或**同宿环**。

### 13.18.3 一般 $K$：循环 $\Sigma$ 存在（RPS 池），故普适排除为假

**命题 13.28**（Condorcet 循环的显式池） 取 $|A|=K=3$、$\mu=(\frac13,\frac13,\frac13)$、$r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=(-1,0,1)$（循环移位）。则

$$
\Sigma_{01}=\Sigma_{12}=\Sigma_{20}=-\frac13 ,
$$

即三边符号**同号**（循环优势），等价地边界三边上的流构成有向 3-环 $e_0\to e_1\to e_2\to e_0$。

**证明** 逐边代入：$\Sigma_{01}=\frac13[(+1)+(-1)+(-1)]=-\frac13$，$\Sigma_{12}=\frac13[(-1)+(+1)+(-1)]=-\frac13$，$\Sigma_{20}=\frac13[(-1)+(-1)+(+1)]=-\frac13$ ✓。（方向约定：定理 13.5，$\Sigma_{ab}>0$ 时边上流向 $e_a$；故三者同为负给出 $e_0\to e_1\to e_2\to e_0$。）$\square$

**所以"$\Sigma$ 的代数结构禁止三个同号"是假的**（sage 的猜测不成立）。

**注 13.28a（RPS 池是退化样本）** 在 $\pi=(1/3,1/3,1/3)$ 处线性化：$\mathrm{tr}J=0$、$\det J=0$、二阶主子式和 $=1.543\times10^{-3}>0$，故特征值为 $0,\pm i\omega$（$\omega=\sqrt{1.543\times10^{-3}}=0.0393$）。这是"鞍值比 $\prod\nu_a=1$"的退化情形：数值积分（`r14` 之外的探查）显示轨道绕中心游走、既不收敛到中心也不收敛到边界环。**它不是 cycle graph 的见证**（$\omega$-极限是中心或整个环，取决于守恒量），但它是"$\prod\nu=1$ 会出现"的精确证据。

### 13.18.4 指数引理：循环 $\Sigma$ 迫使内部平衡点存在

**引理 13.29**（指数引理，$|A|=3$） 若 $\Sigma_{01},\Sigma_{12},\Sigma_{20}$ 三者同号，则 $F$ 在 $\operatorname{int}\Delta_2$ 上**至少有一个零点**。

**证明（骨架）** 三边同号意味着在 $\partial\Delta_2$ 上流是**连续的**（每条边一个方向，首尾相接），即边界是一个**异宿环** $e_0\to e_1\to e_2\to e_0$。取 $\delta>0$ 足够小，把 $\partial\Delta_2$ 向内平移得到光滑闭曲线 $\gamma_\delta\subset\operatorname{int}\Delta_2$。在 $\gamma_\delta$ 上 $F\ne0$（因为 $F$ 在 $\partial\Delta_2\setminus\{e_0,e_1,e_2\}$ 上非零，且 $\gamma_\delta$ 一致逼近它；三个顶点邻域内的方向由 13.2/13.10 的吹起给出，仍然非零）。沿 $\gamma_\delta$ 走一圈，$F$ 的方向随之转一圈（边界流绕单纯形一周），故 $\gamma_\delta$ 关于 $F$ 的指标为 $+1$。由指标定理（Poincaré–Hopf，圆盘版），$\gamma_\delta$ 内部零点的指标之和为 $+1$，故至少有一个零点 ✓。$\square$

**注 13.29a（这条引理的价值）** 它把 13.15′ 的假设 (a)（"$F$ 在 $\operatorname{int}\Delta_3$ 无零点"）与 ② 支焊在一起：

$$
\boxed{\ \text{(a)}\ \Longrightarrow\ \text{不存在 3-顶点 cycle graph}\ }
$$

于是 **13.15′ 在 (a) 下的 ② 支只剩：同宿环（单顶点）与 2-顶点环**。这是 M4 能给出的最强普适结论（不依赖任何族假设、不依赖 $K$）。

**机器核验（线索，不作证据）**：对 $11$ 只循环 $\Sigma$ 的随机 $K=3$ 池，$120^2$ 网格上 $F$ 的最小残差为 $1.9\times10^{-5}$（全部有内部零点），与引理 13.29 一致。

### 13.18.5 M4 的最终状态

| 支 | 状态 |
|---|---|
| 3-顶点 cycle graph | **在 (a) 下排除**（引理 13.29） |
| $K=2$ / one-hot 族 | **严格无 3-环**（引理 13.26/13.27） |
| 同宿环（单顶点） | **open**：需要 $e_a$ 图上存在不稳定平衡点且轨返回；在 one-hot 族被 17.8-C 的 Lyapunov 排除 |
| 2-顶点环 | **open**：同理 |
| 一般 $K\ge3$ 的充要判据 | **open**：卡在回归映射——绕环一周的 Poincaré 映射含 $\int\mathrm d\tau/\varepsilon$ 型的不可积积分（RPS 的 $\prod\nu=1$ 退化为精确守恒，见注 13.28a） |

**结论**：13.15′ 的 ② 支现在被切成"**3-顶点环（(a) 下排除）** + **同宿/2-顶点环（open）**"。这不是完全闭合，但把 sage 预案里"最可能崩"的那一环削掉了一半，且给出了明确的数学标志（不可积积分）。

---

### 13.16.1 依赖图（第八轮，任务书 W1）

```
引理 13.A  (纯一维代数, 结式+Sturm, 无条件)          [r5_q1.py]
   |
   +--> 引理 13.13'  (A) phi <= -c0 于紧集           (无条件)
   |      (B) 角点 & eps 不趋于 0 --> 引理 13.12'    (无条件)
   |      (C) 角点 & eps -> 0     --> 即收敛到 e0    (无条件)
   |         => e0 盆地含相对邻域, 无同宿环
   |
引理 13.12' (边胚, 一页 Taylor, 无条件)              [r5_checks.py 数值核对]
   |
指标定理 + P-B (在 tau 吹起坐标里做, 13.9.3)          (无条件)
   |
   +--> 定理 13.15'  (|A|=3 的三支; 只需 (a))            [r10_edges.py: 三支各有见证(除②)]
   |      +--> 定理 13.15'' (加闭式判据 (c) => 无第三支)
   |
   +--> 定理 13.9'  (120 度池, 无条件): omega = {e0}
          速率 139.400/t^2  全单纯形 (13.9'', 引理 13.19)

命题 13.16  (退化边 <=> 角点一阶项消失, 两行恒等式)   [r8_shell.py]
   |
   +--> 命题 13.17 (退化边胚系数闭式) --> 13.15'' 的判据 (c)
   +--> 解释第三支只能挂在退化边上

引理 13.14  (角点二次排斥, 系数 0.225, y2 >= 5 sqrt(eps))   [r7_corner.py]
   |
   +--> 不被上述任何定理引用; 只服务速率的 scope 讨论
```

| 主张 | 依赖 | 状态 |
|---|---|---|
| 引理 13.A | 无 | **无条件**（精确 Sturm，`r5_q1.py` exit 0） |
| 引理 13.12′ | 无（一页 Taylor） | **无条件** |
| 引理 13.13′ | 13.A $+$ 13.12′ $+$ 指标/P–B | **无条件**（三支穷尽）；**不依赖 13.14** |
| 定理 13.9′ 的 $\omega$-极限 | 13.A $+$ 13.12′ $+$ 13.13′ $+$ 指标/P–B | **无条件** |
| 定理 13.9″ 的速率 | 13.9′ $+$ 引理 13.19 $+$ 13.A 的符号模式 $+$ 引理 13.24（角点，含 §13.24(a) 的 $\Lambda_{\rm exact}$ 证书） | **无条件**（第二十八轮改正：旧行写"条件定理（唯一缺口：角点）"，与 §13.9.4 的无条件版矛盾；角点已由 13.24 $+$ `r20_lambda.py` §C 闭合） |
| 定理 13.15′（三支） | 指标/P–B $+$ 定理 13.5 $+$ 条件 (a) | **条件定理**；①③ 有见证，② open |
| 命题 13.17（胚系数） | 无（精确展开，`r10_edges.py` §A） | **无条件**（闭式） |
| 定理 13.15″（可判定） | 13.15′ $+$ 13.17 $+$ 条件 (c) | **条件定理**；(c) 是闭式有限和 |
| 命题 13.18（第三支发生） | 13.17 | **无条件** |
| 命题 13.16 | 无 | **无条件**（恒等式） |
| 引理 13.14（主部） | 无（直接展开） | 在 $\{y_2\ge5\sqrt\varepsilon\}$ 上已证；壳内仅"单调 $+$ 不可回访" |

### 13.16.2 第二十六轮补入的子 DAG（§13.19，O-5 关闭）

```
命题 13.30  (图的精确代数: sigma_q^2 = eps Q_q,  F=0 <=> A=B=0)      [r19_equilibrium_cert.py §1]
命题 13.31  (叉积约化: A=B=0 => beta = t c => c_q^2 Q_q = lam^2)     [§1]
引理 13.32  (t_q 几何: sum mu t = 0; mu_1=mu_2+mu_3 => 公共根 u_0)   [§1.2-1.3]
引理 13.32b ((w,uv) 线性化)                                          [§1.4]
   |
   +--> 定理 13.33  (球内无内部平衡点 = 13.26-full 的 (i))            [§2, Xi >= 7.16e7]
   |       |
   |       +--> 推论 13.35 (13.26 (M6-1) 无条件: (i)+(ii)+(iii))      [r17_ball.py 给 (ii)(iii)]
   |
定理 13.34  (eps=0 层 Theta <= -1/4; 证书 -0.3173)                    [§3]
注 13.34a   (口径修正: exact Lambda_ex 在 eps>0 变号 +0.002076)       [§4]
```

| 主张 | 依赖 | 状态 |
|---|---|---|
| 命题 13.30 | 无（恒等式） | **无条件**（`r19_equilibrium_cert.py` §1.0–1.1 残差 $0$） |
| 命题 13.31 | 无（线性代数） | **无条件** |
| 引理 13.32 | 无（$\mu_1=\mu_2+\mu_3$） | **无条件**（§1.2–1.3 残差 $0$） |
| 定理 13.33 | 13.30 $+$ 13.31 $+$ 13.32 | **无条件**（球上 $\Xi\ge7.1568\times10^7$，有理区间证书） |
| 定理 13.34 | 13.30（$\sum\mu_qR_q=0$） | **无条件**（$\overline\Theta=-0.317287$） |
| 推论 13.35 | 13.33 $+$ `r17_ball.py` 的 (ii)(iii) | **无条件**（$\eta_\star=\frac1{200}$） |

**注 13.16b′（这一轮不引入新假设）** §13.19 的链条只用到：$\mu_1=\mu_2+\mu_3$（$=$ 退化边 $\Sigma_{01}=0$，在球上由符号稳定性保持）、$\Delta$ 的符号模式、以及有理区间算术。**没有**引用任何 open 节点，也没有引用 13.34（它只服务口径）。

**注 13.16a′（W1 的四项核对）** ① 13.13′ **不再引用 13.14** ✓（§13.9.2 的 (A)(B)(C) 三支）；② 13.15′ 的三支形式**不引用 13.13′**（${13.13}'$ 只用于 13.9′ 的第 ⑤ 步）；第十轮的三支/判据版本见 §13.13 ✓；③ 第十一轮把速率扩到全单纯形（13.9″），所以第九轮那句"只在入射集上"已被**取代**；现在 `grep "仅在入射集"` 为 0，13.14 不再被任何定理引用 ✓；④ 命题 13.16 被注 13.15a 与 §13.15.1 正确引用，用来解释 (b) 的必要性 ✓。

---

## 13.19 （第二十六轮，**O-5 关闭**）定理 13.26-full 的 (i)：球内的内部平衡点

> **这一节只做一件事**：把定理 13.26 (M6-1) 里唯一未证书的假设 **(i)「球内无内部平衡点」** 变成定理。结论：$\eta_\star=\frac1{200}$ 的球内**每个**池都满足 (i)，故 13.26 由条件定理变为**无条件**定理。
>
> **工具换了**：不是 $\Theta=\Lambda_{e_1}/(1-y)$ 的区间证书（那条路在第二十至二十五轮三次失败），而是 task 书里列的第二条路——**平衡方程本身的代数消元**。§13.19.4 给出 Λ 路线的一个附带结果（$\varepsilon=0$ 层的 $\Theta\le-\frac14$ 确实可证），同节也给出**口径修正**：精确径向指数在 $\varepsilon>0$ 会**变号**（定理 13.34a），所以"$\Lambda<0$ 于整张图"是**假的**，它本来就不足以推出 (i)。
>
> **编号**：本节用 $13.30$–$13.35$（$13.26$ 在 §13.18.1 已被"引理 13.26"占用；定理 13.26 一律写"定理 13.26 (M6-1)"）。

**设定（$e_1$ 图）** 固定顶点 $e_1$（动作 $1$）。图坐标
$$\pi=(\varepsilon u,\ 1-\varepsilon,\ \varepsilon v),\qquad u+v=1,\qquad \varepsilon=1-\pi_1,\quad u=\frac{\pi_0}{\varepsilon},\quad v=\frac{\pi_2}{\varepsilon},$$
记 $w:=1-\varepsilon=\pi_1$。差向量与约化量
$$\Delta_{q,b}:=r_q(1)-r_q(b)\ (b=0,2),\qquad a_q:=u\Delta_{q,0}+v\Delta_{q,2},\qquad d_q:=\Delta_{q,0}-\Delta_{q,2},$$
$$s_q^2:=u\Delta_{q,0}^2+v\Delta_{q,2}^2,\qquad Q_q:=s_q^2-\varepsilon a_q^2,\qquad D_q:=\sqrt{Q_q}>0 .$$
$\kappa_G=1-\frac1G=\frac23$、$\mu=(\frac12,\frac3{10},\frac15)$、（H0）。**内点 $\iff$ $(u,\varepsilon)\in(0,1)^2$**（$u=0$ 即 $\pi_0=0$，$v=0$ 即 $\pi_2=0$，$\varepsilon=1$ 即 $\pi_1=0$，都是边界）。

**基准池** $r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=(-10,0,10)$，即 $\Delta_{1,\cdot}=(-2,-1)$、$\Delta_{2,\cdot}=(1,2)$、$\Delta_{3,\cdot}=(10,-10)$。球
$$\mathcal B:=\Bigl\{r:\ \max_{q,a}|r_q(a)-r^0_q(a)|\le\tfrac1{200}\Bigr\},\qquad \|\Delta-\Delta^0\|_\infty\le\tfrac1{100}\ \text{于}\ \mathcal B .$$

---

### 13.19.1 命题 13.30（图的精确代数；$F=0\iff A=B=0$）

**命题 13.30** 在 $e_1$ 图上（$\varepsilon\in(0,1)$）恒有

$$
Q_q=w\,a_q^2+u\,v\,d_q^2=s_q^2-\varepsilon a_q^2=s_q^2-a_q^2+u v d_q^2,\qquad \sigma_q=\sqrt\varepsilon\,D_q ,
$$

并且对 $\pi\in\operatorname{int}\Delta_3$

$$
F=0\iff A=B=0,\qquad A:=\sum_q\mu_q\frac{\Delta_{q,0}}{D_q},\quad B:=\sum_q\mu_q\frac{\Delta_{q,2}}{D_q}.
$$

**证明** (1) 由 $\bar r_q=(1-\varepsilon)r_q(1)+\varepsilon(ur_q(0)+vr_q(2))$ 得 $r_q(1)-\bar r_q=\varepsilon a_q$、$r_q(0)-\bar r_q=-\Delta_{q,0}+\varepsilon a_q$、$r_q(2)-\bar r_q=-\Delta_{q,2}+\varepsilon a_q$，于是
$$\sigma_q^2=(1-\varepsilon)\varepsilon^2a_q^2+\varepsilon u(\Delta_{q,0}-\varepsilon a_q)^2+\varepsilon v(\Delta_{q,2}-\varepsilon a_q)^2=\varepsilon\bigl(s_q^2-\varepsilon a_q^2\bigr),$$
中间一步用了 $u+v=1$；再用恒等式 $s_q^2=a_q^2+uvd_q^2$ 即得 $Q_q=wa_q^2+uvd_q^2$ ✓（这三个恒等式由 `r19_equilibrium_cert.py` §1.0 以六个自由 $\Delta$ 符号精确核验，残差 $0$）。

(2) $F=0\iff\Phi_0=\Phi_1=\Phi_2$（内部 $\pi_c>0$，见 §13.0）。而
$$\Phi_0-\Phi_1=\kappa_G\sum_q\mu_q\frac{r_q(0)-r_q(1)}{\sigma_q}=-\frac{\kappa_G}{\sqrt\varepsilon}\sum_q\mu_q\frac{\Delta_{q,0}}{D_q}=-\frac{\kappa_G}{\sqrt\varepsilon}A,$$
$$\Phi_2-\Phi_1=-\frac{\kappa_G}{\sqrt\varepsilon}B ,$$
故 $\Phi_0=\Phi_1=\Phi_2\iff A=B=0$ ✓（`§1.1`：$\sqrt\varepsilon(\Phi_c-\Phi_1)+\kappa_GA_{(\cdot)}$ 的 sympy 残差 $0$）。$\square$

**注 13.30a** 命题 13.30 里**没有任何近似**：它不是 $\varepsilon\to0$ 的展开，而是图的精确重写。所以 (i) 的证明不需要 §13.2 的吹起渐近。

---

### 13.19.2 命题 13.31（叉积约化：$A=B=0$ 强制 $D_q\propto c_q$）

**命题 13.31** 记 $U_q:=\mu_q\Delta_{q,0}$、$W_q:=\mu_q\Delta_{q,2}$ 与**叉积**
$$c_1:=U_2W_3-U_3W_2,\qquad c_2:=U_3W_1-U_1W_3,\qquad c_3:=U_1W_2-U_2W_1 .$$
若 $c\ne0$（等价于 $U\not\parallel W$），则在内部

$$
A=B=0\iff \exists\,t\ne0\ \text{s.t.}\ \beta_q=t\,c_q\ (q=1,2,3),\qquad \beta_q:=\frac1{D_q}>0 .
$$

因此 $A=B=0$ 蕴含

$$
c_q^2Q_q=\lambda^2\ (q=1,2,3)\qquad\text{其中}\ \lambda:=\frac1{|t|}>0 .
$$

**证明** $A=B=0$ 是未知量 $\beta=(\beta_1,\beta_2,\beta_3)$ 的两条齐次线性方程，系数矩阵的两行是 $U$ 与 $W$；$c\ne0$ 给出秩 $2$，故解空间一维且等于 $\operatorname{span}(c)$（$c\perp U,W$）✓。于是 $\beta=tc$，$D_q=1/\beta_q=1/(tc_q)$，得 $c_q^2D_q^2=t^{-2}$ ✓。$\square$

**注 13.31a（符号）** $\beta>0$ 与 $tc>0$ 要求 $t$ 与 $c$ 同号（本池 $c<0$，见 §13.19.4 的区间证书），但**下面的论证只用 $c_q^2Q_q$ 是常数**，不用 $t$ 的符号。

---

### 13.19.3 引理 13.32 与定理 13.33（公共根 $u_0$、证书、无内部平衡点）

**引理 13.32**（$t_q$ 的几何） 令 $t_q:=c_q\,a_q$（$u$ 的一次式）。则

**(i)** $\sum_q\mu_q\,t_q(u)\equiv0$ 于一切 $u$；
**(ii)** 若 $\mu_1=\mu_2+\mu_3$，则 $\mu_1(t_1+t_2)+\mu_3(t_3-t_2)\equiv0$；因此 $t_1+t_2$ 与 $t_3-t_2$ 是成比例的一次式，记公共根
$$u_0:=-\frac{s_{10}}{s_{11}},\qquad s_{10}:=t_1(0)+t_2(0),\quad s_{11}:=t_1'(0)+t_2'(0)\ne0 ;$$
**(iii)** 令 $A_q:=t_q^2-t_2^2$（$q=1,3$）。则
$$A_1=(u-u_0)\tilde A_1,\quad \tilde A_1=(t_1-t_2)\,s_{11};\qquad A_3=(u-u_0)\tilde A_3,\quad \tilde A_3=(t_3+t_2)\,s_{31},$$
其中 $s_{31}:=t_3'(0)-t_2'(0)$；特别地 $A_1(u_0)=A_3(u_0)=0$，且 $\tilde A_1,\tilde A_3$ 都是一次式。

**证明** (i) $\sum_q\mu_qt_q=\sum_q\mu_qc_q\bigl(u\Delta_{q,0}+v\Delta_{q,2}\bigr)=u\langle c,U\rangle+v\langle c,W\rangle=0$，因为 $c=U\times W$ 与 $U,W$ 都正交 ✓。
(ii) 用 (i) 与 $\mu_1=\mu_2+\mu_3$：
$$\mu_1(t_1+t_2)+\mu_3(t_3-t_2)\equiv(\mu_2+\mu_3)t_1+(\mu_2+\mu_3)t_2+\mu_3t_3-\mu_3t_2=\mu_1t_1+\mu_2t_2+\mu_3t_3\equiv0 .$$
本池 $\mu_1=\frac12=\frac3{10}+\frac15=\mu_2+\mu_3$ ✓；比例常数是 $-\frac{\mu_3}{\mu_1}=-\frac25$（`§1.2` 精确核验）。$s_{11}\ne0$ 由 §13.19.4 的区间证书给出。
(iii) $A_1=t_1^2-t_2^2=(t_1-t_2)(t_1+t_2)$ 而 $t_1+t_2=s_{11}(u-u_0)$；$A_3=t_3^2-t_2^2=(t_3-t_2)(t_3+t_2)$ 而 $t_3-t_2=s_{31}(u-u_0)$ ✓。$\square$

**注 13.32a（这条与"退化边"是同一件事）** $\mu_1=\mu_2+\mu_3$ 正是退化边条件 $\Sigma_{01}=\sum_q\mu_q\operatorname{sgn}\Delta_{q,0}=-\mu_1+\mu_2+\mu_3=0$（符号 $-,+,+$，在 $\mathcal B$ 上稳定）。所以 §13.9.5 里"$\Theta$ 在角点零余量"与这里"$A_1,A_3$ 有公共根 $u_0$"是**同一枚硬币的两面**：退化边既是困难的来源，也正是证书能闭合的原因。**这是池特定的事实**（$\mu$ 固定），与定理 13.26 的定位一致。

**引理 13.32b**（$(w,uv)$ 线性化） 记 $B_q:=(c_qd_q)^2-(c_2d_2)^2$（常数）。由命题 13.30 的 $Q_q=wa_q^2+uvd_q^2$ 与 $t_q=c_qa_q$ 得

$$
c_q^2Q_q-c_2^2Q_2=w\,A_q+uv\,B_q\qquad(q=1,3),
$$

故命题 13.31 的三条等式等价于 $(w,uv)$ 的两条**线性**方程 $wA_q+uvB_q=0$（$q=1,3$）。

**证明** 展开即得（`r19_equilibrium_cert.py` §1.4 精确核验，残差 $0$）✓。$\square$

**定理 13.33**（球内无内部平衡点；13.26-full 的 (i)） 设 $\mu=(\frac12,\frac3{10},\frac15)$ 固定、$r\in\mathcal B$。则 $F\ne0$ 于 $\operatorname{int}\Delta_3$。

**证明** 反设 $F(\pi)=0$，$\pi\in\operatorname{int}\Delta_3$，取图的 $(u,\varepsilon)\in(0,1)^2$。

**第 1 步（约化）** 由命题 13.30 有 $A=B=0$；由命题 13.31 与引理 13.32b，存在 $u\in(0,1)$、$w=1-\varepsilon\in(0,1)$、$uv\in(0,\frac14]$ 使

$$
wA_1+uv\,B_1=0,\qquad wA_3+uv\,B_3=0 . \tag{13.19.1}
$$

**第 2 步（球上的四个符号；有理区间证书）** 在 $\mathcal B$ 上

$$
c_1\in[-1.81382,-1.78621],\quad c_2\in[-3.02302,-2.97702],\quad c_3\in[-0.45900,-0.44100],
$$

$$
B_1\in[-6.44365,-5.08887]<0,\qquad B_3\in[68.12904,75.92935]>0,\qquad s_{11}\in[4.66797,4.93357]>0 .
$$

于是由 (13.19.1) 与 $w,uv>0$：$A_1=-\frac{uv}{w}B_1>0$、$A_3=-\frac{uv}{w}B_3<0$，并且

$$
G(u):=A_1|B_3|+A_3|B_1|\overset{(\ast)}{=}A_1B_3-A_3B_1=0 , \tag{13.19.2}
$$

$(*)$ 用了 $B_1<0<B_3$（故 $|B_1|=-B_1$、$|B_3|=B_3$）。而 (13.19.2) 的推导是：把 (13.19.1) 的第一式乘 $|B_3|$、第二式乘 $|B_1|$ 再相加，左端得 $wG$，右端得 $-uv\bigl(B_1|B_3|+B_3|B_1|\bigr)=-uv\bigl(-|B_1||B_3|+|B_3||B_1|\bigr)=0$，故 $G=0$（用 $w>0$）✓。

**第 3 步（因式分解）** 由引理 13.32(iii)，$A_1=(u-u_0)\tilde A_1$、$A_3=(u-u_0)\tilde A_3$，故

$$
G(u)=(u-u_0)\,\hat G(u),\qquad \hat G:=\tilde A_1B_3-\tilde A_3B_1\ \text{是一次式} . \tag{13.19.3}
$$

若 $u=u_0$，则 $A_1=0$，与 $A_1>0$ 矛盾。故 $u\ne u_0$ 且 $\hat G(u)=0$。

**第 4 步（第二个根）** 记 $\hat G=\hat g_0+\hat g_1u$、$\tilde A_1=\alpha_0+\alpha_1u$。

*情形 $\hat g_1\ne0$*：唯一根 $u_1=-\hat g_0/\hat g_1$，并且

$$
A_1(u_1)=(u_1-u_0)\tilde A_1(u_1)=\frac{XY}{\hat g_1^2},\qquad X:=\hat g_1(u_1-u_0)=-\frac{\hat g_0s_{11}-\hat g_1s_{10}}{s_{11}},\quad Y:=\hat g_1\tilde A_1(u_1)=\alpha_0\hat g_1-\alpha_1\hat g_0 .
$$

而 $XY=-\Xi/s_{11}$，其中

$$
\Xi:=(\hat g_0s_{11}-s_{10}\hat g_1)\,(\alpha_0\hat g_1-\alpha_1\hat g_0).
$$

区间证书给 $\Xi\ge7.1568\times10^{7}>0$，配合 $s_{11}>0$ 得 $XY<0$，故 $A_1(u_1)<0$：与 $A_1(u)>0$ 矛盾 ✓。

*情形 $\hat g_1=0$*：此时 $\hat G\equiv\hat g_0$、$\Xi=-\alpha_1\hat g_0^2s_{11}$；$\Xi>0$ 给出 $\alpha_1\ne0$ 且 $\hat g_0\ne0$，故 $\hat G$ 无零点，"$\hat G(u)=0$"不可能 ✓。

两种情形都矛盾，故 $F$ 在内部无零点 ✓。$\square$

**注 13.33a（基准池的见证值）** 基准池上 $u_0=\frac78$、$\tilde A_1=37.44-5.76u$、$\tilde A_3=18+72u$、$\hat G\equiv2799.36$（即 $\hat g_1=0$，走的是第 4 步的退化支）、$\Xi=2.1666\times10^{8}$；整个球上 $\Xi\ge7.1568\times10^{7}$。**所以基准池恰好落在"$\hat G$ 退化"的那一支**——这正是 $\det=A_1B_3-A_3B_1$ 对基准池是**一次**式（$\frac{1600}3(8u-7)$）的原因（§13.19.5 的交叉核对）。

**注 13.33b（$\eta$ 的余量；主导约束仍是 (ii)）** 同一张证书（四个符号 $+\ \Xi>0$）可扩到

$$
\eta_{(i)}=0.008331\ldots\ (\text{二分}, \Xi_{\min}=69.0>0),\qquad \eta_{(ii)+(iii)}=0.006740\ldots\ (\texttt{r17\_ball.py}\ \text{的均值型证书}) .
$$

所以 $\eta_\star=\frac1{200}=0.005$ 处三条同时成立，且**主导约束是 (ii)**（(i) 的半径比 (ii) 大 $1.24$ 倍）。(i) 不再是 $\eta_\star$ 的约束。

---

### 13.19.4 定理 13.34（$\varepsilon=0$ 层：$\Theta\le-\frac14$）与口径修正 13.34a

> 这一小节的内容是**附带**的：它证明 task 书原定的 $\Theta$ 不等式在 $\varepsilon=0$ 层**是真的**（第二十至二十五轮的数值 $-0.38$ 因此有了证书），同时说明它**不足以**推出 (i)。

**定理 13.34**（$\Theta$ 的球上一致上界） 设 $r\in\mathcal B$、$u\in[0,1)$，$\Lambda_{e_1}$ 为 $e_1$ 图的 $\varepsilon=0$ 径向指数（命题 13.2 的 $\Lambda$；其闭式的口径见 report §8.24 的"命题 13.27"，与本文件的引理 13.27 无关）。则

$$
\Theta(u):=\frac{\Lambda_{e_1}(u)}{1-u}\ \le\ -\frac14,\qquad\text{证书给出更强的一句}\ \Theta\le-0.31729\ldots
$$

（真上界是 $-0.37137$，见 §13.19.5；证书的损失 $0.054$ 全部来自 $1024\times64$ 个盒的宽度。）

**证明（为什么要做代数重组）** 朴素地在 $\Theta=\Lambda/(1-u)$ 上做区间算术会得到 $+36.4$（第二十四轮）、中心形式 $+41.5$（第二十五轮），因为**三项各自有一个 $1/(1-u)$ 极点**、残差和为零：$\frac{T_q}{s_q}\to R_q:=2\operatorname{sgn}\Delta_{q,0}$（$u\to1$），而 $\sum_q\mu_qR_q=\kappa_G^{-1}\Lambda_{e_1}(1)=0$ 恰是退化边条件。**把残差逐项减掉**（利用 $\sum\mu_qR_q=0$，和不变）：

$$
\Theta=\kappa_G\sum_q\mu_q\,g_q,\qquad g_q:=\frac{1}{1-u}\Bigl[\frac{T_q}{s_q}-R_q\Bigr]=\frac{\operatorname{poly}_q(u)}{s_q\,\bigl(T_q+R_qs_q\bigr)} ,
$$

$$
\operatorname{poly}_q(u):=\frac{T_q^2-R_q^2s_q^2}{1-u}=-\Bigl[(d_0+d_2)^2u^3+\bigl(3d_0^2-2d_0d_2-5d_2^2\bigr)u^2+\bigl(4d_0^2-4d_0d_2+8d_2^2\bigr)u\Bigr],
$$

$$
T_q:=u(1+u)\Delta_{q,0}+v(1+v)\Delta_{q,2},\qquad R_q^2=4 .
$$

恒等性：$T_q(1)=2\Delta_{q,0}$、$s_q(1)=|\Delta_{q,0}|$、$R_q=2\operatorname{sgn}\Delta_{q,0}$，故 $T_q(1)^2=R_q^2s_q(1)^2$，$(1-u)$ 整除 $T_q^2-R_q^2s_q^2$（`§1.5`：三个 $q$ 的余式都是 $0$；商就是上面的 $\operatorname{poly}_q$，`§3` 的 Horner 系数核对残差 $0$）。这一形式在 $u=1$ **没有相消**（每个 $g_q$ 有有限极限），故有理区间算术（$\sqrt\cdot$ 用 `isqrt` 外向取整）在 $1024$ 个 $\Delta$ 子盒 $\times$ $64$ 个 $u$ 盒上给出 $\overline\Theta\le-0.31729$ ✓。$\square$

**注 13.34a（口径修正：$\Lambda_{e_1}<0$ 只在 $\varepsilon=0$ 层成立，且它不足以关 (i)）** 精确的径向指数可以完全算出。由 $\dot\pi_1=\pi_1(\pi_1\Phi_1-\langle\pi^2,\Phi\rangle)$ 与命题 13.30 的恒等式得（**精确，非展开**）

$$
\dot\pi_1=(1-\varepsilon)\,\varepsilon^{3/2}\kappa_G\sum_q\frac{\mu_qP_q}{D_q},\qquad P_q=u(1+u)\Delta_{q,0}+v(1+v)\Delta_{q,2}-\varepsilon\bar\Delta_q\bigl(1+u^2+v^2\bigr),
$$

即 $\Lambda_{\rm ex}:=-\dot\varepsilon/\varepsilon^{3/2}=\dot\pi_1/\varepsilon^{3/2}$ 有闭式（`r19_explore.py` §1 的 sympy 核验差**恒为 $0$**；浮点复核：该量在 $\varepsilon$ 相对变动 $10^{-6}$ 下只变 $1.7\times10^{-9}$，即它确实是 $\varepsilon$ 的光滑函数而非展开残差）。它在 $\varepsilon=0$ 处等于 $\Lambda_{e_1}$ ✓，但**在 $\varepsilon>0$ 会变号**：

$$
\Lambda_{\rm ex}\Bigl(\varepsilon=\frac{47}{50},\ u=\frac{23}{100}\Bigr)=+0.0020760115\ldots>0
$$

（有理区间证书给出同号的包含 $[0.0020760115,0.0020760115]$；另一点 $(\varepsilon,u)=(\frac9{10},\frac15)$ 给 $+0.00032$）。所以

$$
\boxed{\ \text{「}\Lambda_{e_1}<0\ \text{于整张 }e_1\text{ 图」是假命题；它只是 }\varepsilon=0\text{ 层的陈述。}\ }
$$

因此 $\Theta\le-c_0$ 这条路线**即使证明也不能单独关掉 (i)**：$F=0$ 要求 $A=B=0$（两个方程），而 $\Lambda_{\rm ex}\ne0$ 只是一个线性组合不为零。定理 13.33 直接对 $A=B=0$ 做消元，绕开了这一层。

**注 13.34b（为什么第二十至二十五轮的诊断要修正）** 那五轮的结论"障碍是相消，与 13.A 同源"**对 $\varepsilon=0$ 层是对的**（定理 13.34 的证明就是绕开它的办法），但"因此 13.26-full 需要 $\Lambda$ 的二维证书"这一步**不成立**：$\Lambda$ 在 $\varepsilon>0$ 变号，二维证书根本不可能存在（不是"没做出来"，是**假的**）。正确的口径是：$\Lambda$ 只是 $\varepsilon=0$ 层的量；(i) 的正确工具是 $A=B=0$ 的代数消元。

---

### 13.19.5 机器验证与交叉核对（`experiments/r19_equilibrium_cert.py`，exit $0$，$\approx61$ s）

| 节 | 内容 | 结果 |
|---|---|---|
| §1 | 六个自由 $\Delta$ 符号上的精确恒等式（13.30、13.32、13.32b、$\operatorname{poly}_q$ 整除） | 全部残差 $0$ |
| §1.2 | $(t_1+t_2)/(t_3-t_2)=-\frac{\mu_3}{\mu_1}=-\frac25$ | 精确 $\frac{-2}{5}$ |
| §2 | 球上四个符号 $+\ \Xi>0$（单盒，无需细分） | $c_q<0$、$B_1<0$、$B_3>0$、$s_{11}>0$、$\Xi\ge7.1568\times10^{7}$ |
| §3 | $\varepsilon=0$ 层 $\Theta\le-\frac14$（$1024\times64$ 盒） | $\overline\Theta=-0.317287$ |
| §4 | $\Lambda_{\rm ex}$ 在 $(\frac{47}{50},\frac{23}{100})$ 的符号 | $+0.0020760115$（正向包含） |
| §5.1 | 400 池 $\times 59^2$ 网格上 $\sqrt{A^2+B^2}$ 的最小值 | $8.17\times10^{-2}$（无零点） |
| §5.3 | $A_q=(u-u_0)\tilde A_q$、$G=(u-u_0)\hat G$ 的数值残差（200 池 $\times$ 3 点） | $9.1\times10^{-13}$ |
| §5.4 | **非平凡性**：把同一张证书放到更大的球上 | $\eta=\frac1{200}$ 通过；$\eta\ge\frac1{50}$ 全部失败（$\Xi<0$） |
| §5.5 | **可证伪性**：三只有**真内部平衡点**的池（Newton 解 $A=B=0$ 得到） | 三只都在假设上失败（$c$ 的符号、$B_1<0$、$B_3>0$、$s_{11}>0$ 至少一条不成立），`assert` 通过 |

§5.4 与 §5.5 是这张证书的"体检"：**它不是恒真的**（放大球就失败），而且**当真存在内部平衡点时它必然失败**——这与"证书通过 $\Rightarrow$ 无平衡点"是同一个命题的两面。

---

### 13.19.6 结论：定理 13.26 (M6-1) 无条件

**定理 13.26-M6**（$=$ report 的"定理 13.26 (M6-1)"；**命名说明**：本文件的 §13.18.1 已占用同一个编号（K=2 传递性），故这里加后缀 $-M6$ 以免混淆） 设 $\mu=(\frac12,\frac3{10},\frac15)$ 固定、$r\in\mathcal B$（$\|r-r_0\|_\infty\le\frac1{200}$）。则对球内**每个**池：(i) $F\ne0$ 于 $\operatorname{int}\Delta_3$（定理 13.33）；(ii) $e_0$ 图的横截平衡点 $y^\star$ 双曲、$\gamma\ge0.0142$、$\Lambda(y^\star)\ge0.1642>0$；(iii) $-\Psi_0(y^\star)\ge0.3020>0$（后两条由 `r17_ball.py` 的均值型有理区间证书给出）。

**推论 13.35**（13.26-full 关闭） 定理 13.26-M6 的三条假设在 $\eta_\star=\frac1{200}$ 的球上全部成立：

| 假设 | 状态 | 证据 |
|---|---|---|
| (i) 球内无内部平衡点 | **定理**（本轮，定理 13.33） | `r19_equilibrium_cert.py` §2（$\Xi\ge7.16\times10^7$） |
| (ii) $y^\star$ 双曲、$\Lambda(y^\star)>0$ | **定理**（`r17_ball.py`，均值型区间证书） | $\gamma\ge0.0142$、$\Lambda\ge0.1642$ |
| (iii) $-\Psi_0(y^\star)>0$（$e_0$ 仍最差） | **定理**（`r17_ball.py`） | $-\Psi_0\ge0.3020$ |

故 13.26 是**无条件定理**；O-5 关闭。球半径的极限：$\min\{\eta_{(i)},\eta_{(ii)+(iii)}\}=\eta_{(ii)+(iii)}=0.006740>\frac1{200}$。

**拆分取消**：第二十至二十五轮把 13.26 写成"mid（结式，$t\in[\delta,1-\delta]$）无条件 $+$ full 条件"。现在 full 无条件，故 **13.26-mid 只是 13.26-full 的推论**，结式那条 $\eta_i(\delta)$ 路线不再属于 13.26（其价值只剩下§13.9 第 1 步的精确无零点证书，那是基准池的、已无条件的）。

**注 13.35a（口径，不新声称）** 13.26 的**结论**沿用 report §8.18 与 `reviews/sage-a4-plan.md` M6 的表述（球内全局吸引 $+$ 速率 $4/\Lambda(y^\star(P))^2t^{-2}+o(t^{-2})$ $+$ 反学习保持）；本节只补 (i)，不改动其余部分，也不把 13.26 的结论外推到球外。
