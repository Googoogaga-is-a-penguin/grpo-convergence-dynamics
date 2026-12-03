# 17. one-hot 奖励族 $r_q=\sigma_qe_q$：精确全相图

> 本文件回答 `reviews/sage-a3.md` 的 Q4 改进方向（"扫过参数族的定理"）与本轮任务书第 2 条。**目标**：给出一条**对任意 $|A|$、任意 $\mu$、任意 $\sigma$** 成立的显式结构的定理——这正是前四轮审稿一直要的"扫过一般参数族"的形状。
>
> **结论摘要**：(i) 该族上 $\Phi$ 与 $\sigma$ **完全解耦**（注 13.12 的强化版，§17.1），故全相图只依赖 $\mu$；(ii) 顶点图的吹起系数有**闭式** $h_b=\kappa_G(\mu_a-\mu_b/\sqrt{y_b})$（§17.2），这是本文第一次把 $h$ 写成初等函数；(iii) 图上的平衡点满足**每坐标同一个二次方程**（共公常数 $K$，§17.3），因此内部平衡点的个数就是某个标量方程的根数；(iv) 对称情形 $\mu_b\equiv m$（$b\ne a$）有**完整闭式判据** $\Lambda(y^\star)>0\iff\mu_a>\frac1{1+\sqrt{|A|-1}}$（§17.4），其中 $y^\star$ 是图的**重心**；(v) 一般 $\mu$ 的完整分类仍缺"图上平衡点的稳定性"这一条（§17.6 如实写出）。

---

## 17.1 解耦

**命题 17.1** 设 $r_q=\sigma_qe_q$（$\sigma_q>0$，$e_q$ 为标准基向量），且题号与动作编号同为 $1..|A|$（$K=|A|$）。则对一切 $\pi\in\operatorname{int}\Delta_{|A|}$，

$$
\sigma_q(\pi)=\|\tilde r_q\|_\pi=\sigma_q\sqrt{\pi_q(1-\pi_q)},\qquad \frac{\tilde r_q(a)}{\sigma_q(\pi)}= \begin{cases}\sqrt{(1-\pi_q)/\pi_q},&a=q,\\[2pt] -\sqrt{\pi_q/(1-\pi_q)},&a\ne q,\end{cases}
$$

故

$$
\Phi_a=\kappa_G\Bigl[\frac{\mu_a}{\sqrt{\pi_a(1-\pi_a)}}-S\Bigr],\qquad S:=\sum_q\mu_q\sqrt{\frac{\pi_q}{1-\pi_q}},
$$

**与 $\sigma$ 无关**。因此该族的整个相图（内部平衡点、顶点吹起流、吸引顶点集合）只依赖 $(\mu,\pi)$。

**证明**：$\bar r_q=\pi_q\sigma_q$，$\tilde r_q(a)=\sigma_q(\delta_{aq}-\pi_q)$；$\|\tilde r_q\|_\pi^2=\sigma_q^2\sum_a\pi_a(\delta_{aq}-\pi_q)^2=\sigma_q^2\pi_q(1-\pi_q)$ ✓。代入即可。$\square$

**注 17.1'（这条的用途）** 命题 17.1 把一个"$2|A|$ 维参数族（$\mu,\sigma$）"压成"$|A|-1$ 维（$\mu$）"，且 $\Phi$ 有初等闭式——这是能做全相图的原因。**注意 $\sigma$ 不是完全无关**：它决定有限 $G$ 的采样噪声，只是不影响 population 流的相图。

---

## 17.2 顶点图的闭式

**定理 17.2** 在顶点 $e_a$ 的图上（$y_b=\pi_b/\varepsilon$，$b\in B=[A]\setminus\{a\}$），

$$
h_b=\kappa_G\Bigl(\mu_a-\frac{\mu_b}{\sqrt{y_b}}\Bigr),\qquad \Lambda(y)=\kappa_G\Bigl[\mu_a\Bigl(1+\sum_{c\in B}y_c^2\Bigr)-\sum_{c\in B}\mu_c\sqrt{y_c}\,(1+y_c)\Bigr],
$$

$$
\dot y_b=-\kappa_G\,y_b\Bigl[\mu_a y_b-\mu_b\sqrt{y_b}-\Bigl(\mu_a\sum_{c}y_c^2-\sum_{c}\mu_c y_c^{3/2}\Bigr)\Bigr].
$$

**证明**：$\Delta_{q,b}=r_q(a)-r_q(b)=\sigma_q(\delta_{qa}-\delta_{qb})$，故 $s_q^2=\sum_by_b\Delta_{q,b}^2$ 等于 $\sigma_a^2$（当 $q=a$，因 $\sum_by_b=1$）或 $\sigma_q^2y_q$（当 $q\ne a$）。于是 $h_b=\kappa_G\sum_q\mu_q\Delta_{q,b}/s_q=\kappa_G[\mu_a\cdot1-\mu_b/\sqrt{y_b}]$ ✓。$\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$ 与 $\dot y_b=-y_b(y_bh_b-\langle y^2,h\rangle)$ 直接代入。$\square$

**注 17.2'（机器核验）** `experiments/r6_onehot.py` §(i) 在 $400$ 组随机 $(\sigma,\mu,a,y)$ 上把上式与"按定义直接算 $\Delta_{q,b}$、$s_q$、$h_b$"以及"用全 ODE 的 $\dot\varepsilon$ 反解 $\Lambda$"对比，最大相对偏差 $9.4\times10^{-8}$（残差来自 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda$ 的有限差分截断）。

**注 17.2''（结构性观察）** $h_b\to-\infty$ 当 $y_b\to0$。这与先前实例（$h$ 在角上有界）**定性不同**：one-hot 族在图的边界上有**真奇点**，因为 $s_q=\sigma_q\sqrt{y_q}$ 在 $y_q=0$ 处退化（prompt $q$ 的奖励在该动作上恰好被"归零"）。这是该族值得单独研究的第二个理由。

---

## 17.3 图上平衡点的代数结构

**命题 17.3** 记 $w_b:=\sqrt{y_b}>0$。$y$ 是图流的平衡点 $\iff$ 存在常数 $K$ 使

$$
\mu_a w_b^2-\mu_b w_b=K\quad\text{对每个 }b\in\operatorname{supp}(y),\qquad K=\mu_a\sum_c w_c^4-\sum_c\mu_cw_c^3,\qquad \sum_c w_c^2=1 .
$$

即**每个坐标解同一个二次方程**，公共常数 $K$ 由一致性条件确定。

**证明**：由定理 17.2，$\dot y_b=0$ 且 $y_b>0$ 给出 $\mu_ay_b-\mu_b\sqrt{y_b}=\mu_a\sum_cy_c^2-\sum_c\mu_cy_c^{3/2}$；右边的两项正是 $K$（用 $y_c=w_c^2$）。$\square$

**推论 17.3'**（每坐标的闭式） 对给定的 $K$，每个 $w_b$ 取

$$
w_b=\frac{\mu_b\pm\sqrt{\mu_b^2+4\mu_aK}}{2\mu_a},
$$

（须 $w_b>0$）。故**图中的平衡点个数**$=$使 $\sum_b w_b(K)^2=1$ 与 $K=\mu_a\sum_bw_b(K)^4-\sum_b\mu_bw_b(K)^3$ 同时成立的 $K$ 的个数——一个**标量**问题。$|A|=3$ 时图是一维，该标量方程退化为单变量方程，可用 Sturm（如引理 13.A 的做法）精确计数。

**注 17.3''（为什么这算"闭式"）** 它把"$|A|-1$ 维代数方程组求根"降成"每坐标一个二次方程 $+$ 一个标量一致性条件"。代价是 $K$ 本身依赖 $w(K)$，所以对一般 $|A|$ 仍是隐式的；但 $|A|=3$ 时它可以完全解开（$B$ 只有两个元素，$\sum w^2=1$ 给 $w_2=\sqrt{1-w_1^2}$，代入即单变量方程）。

**注 17.2′（$\Lambda$ 是径向的）** 本文件的 $\Lambda(y)$ 指**径向**指数 $\Lambda(y)=g(0,y)=\kappa_G\langle y(1+y),h\rangle$（$h_c=w_c/\kappa_G$）；它**不是**横截的 $\tilde\lambda$。两者由 $g(0,y)=3\kappa_G\tilde\lambda(y)-\kappa_G(2y-1)\Phi(y)$ 相连，只在平衡点（$\Phi=0$）相等。17.8-J 里的 $\Lambda_\mu$ 是旧记号，现已统一为 $\Lambda$。

**注 17.3a（每个角点都是平衡点）** 对任意 $b$，$y=e_b$ 给 $w_b=\mu_a\cdot1-\mu_b\cdot1=\mu_a-\mu_b$、$\tilde\lambda=\sum_c y_cw_c=w_b$，故 $\dot y=0$：**所有角点恒为平衡点**（与 $\mu$ 的排序无关）。这条在 17.8-I 的证明里只用一次：$y=0,1$ 处的**排斥性**（$\Theta(0,0)=-\kappa_G\Phi(0)=\frac15>0$、$\Theta(0,1)=-\kappa_G\Phi(1)=-\frac2{15}<0$）正是靠 $\dot y|_{y=0,1}=0$（即角点是平衡点）来定符号的。

---

## 17.4 对称情形的完整判据

**定理 17.4**（对称 one-hot 族） 设 $\mu_a=:\mu$、$\mu_b\equiv m$ 对一切 $b\ne a$，且 $m=(1-\mu)/(|A|-1)$。则

1. **图的几何重心** $y^\star_b\equiv\frac1{|A|-1}$ **恒是图流的平衡点**（对任意 $\mu,m$）；
2. 该点的径向指数有闭式

$$
\Lambda(y^\star)=\kappa_G\,|A|\left[\frac{\mu}{|A|-1}-\frac{m}{\sqrt{|A|-1}}\right],
$$

3. 因此

$$
\boxed{\ \Lambda(y^\star)>0\iff\mu_a>\frac{1}{1+\sqrt{|A|-1}}\ }
$$

即**顶点 $e_a$ 沿重心方向是径向吸引的，当且仅当它的 prompt 权重超过临界值 $\frac1{1+\sqrt{|A|-1}}$**。

**证明**：(1) 取 $w_b=w$ 对一切 $b$；由 $\sum_bw_b^2=1$ 得 $w=1/\sqrt{|A|-1}$；此时 $\mu_aw^2-mw=K$ 对每个 $b$ 同式，故相容，$K=\mu_aw^2-mw$，命题 17.3 满足 ✓。(2) 代入定理 17.2 的 $\Lambda$：$\sum_c y_c^2=\frac1{|A|-1}$，$\sum_c\sqrt{y_c}(1+y_c)=(|A|-1)\frac1{\sqrt{|A|-1}}\left(1+\frac1{|A|-1}\right)=\frac{|A|}{\sqrt{|A|-1}}$，于是 $\Lambda=\kappa_G[\mu(1+\frac1{|A|-1})-\frac{m|A|}{\sqrt{|A|-1}}]=\kappa_G|A|[\frac{\mu}{|A|-1}-\frac{m}{\sqrt{|A|-1}}]$ ✓。(3) 把 $m=(1-\mu)/(|A|-1)$ 代入：$\Lambda>0\iff\frac{\mu}{|A|-1}>\frac{1-\mu}{(|A|-1)^{3/2}}\iff\mu\sqrt{|A|-1}>1-\mu\iff\mu>\frac1{1+\sqrt{|A|-1}}$ ✓。$\square$

**注 17.4'（读法；第八轮收窄 claim）** 临界值随 $|A|$ 递减：$|A|=3$ 时 $0.4142$，$|A|=4$ 时 $0.3660$，$|A|=5$ 时 $0.3333$，$|A|=6$ 时 $0.3090$。特别地，**均匀权重 $\mu_a=1/|A|$ 从不满足**（$1/3<0.414$、$1/4<0.366$、$1/5<1/3$、$1/6<0.309$）。

**精确的 scope（`review-r7.md` §7）** 定理 17.4 只说**重心**那一个平衡点满足 $\Lambda<0$；"均匀权重下**任何**顶点都不被径向吸引"需要**所有**图平衡点都有 $\Lambda<0$，这是另一件事：

- $|A|=3$：**已证**。混合平衡点要求 $w_++w_-=m/\mu=1$ 且 $w_+^2+w_-^2=1$，故 $w_+w_-=0$，无正解，重心 $y=(\frac12,\frac12)$ 是**唯一**内部平衡点，$\Lambda=-0.138071<0$。
- $|A|\ge4$：**混合平衡点确实存在**。均匀 $|A|=4$ 的 $y=(\frac19,\frac49,\frac49)$（及其置换）是平衡点，$\Lambda=-0.148148<0$（`experiments/r10_checks.py` §A 复算，$\kappa_G=2/3$；评审给 $-0.1481$）。$|A|=4,5,6$ 的**所有**内部平衡点的 $\Lambda$ 见下表——**全部 $<0$**，但这是数值枚举（Newton $+$ 随机初值），**没有证明**。

所以这一格的准确写法是"$|A|=3$ 已证；$|A|\ge4$ 数值一致"，不是"对任意 $|A|$ 成立"。

$$
\begin{array}{c|c|c|c} |A| & \text{内部平衡点个数} & \max\Lambda & \min\Lambda\\hline 3 & 1 & -0.138071 & -0.138071\\ 4 & 4 & -0.148148 & -0.162678\\ 5 & 1 & -0.166667 & -0.166667\\ 6 & 6 & -0.160000 & -0.164809 \end{array}
$$

**注 17.4''（与符号律的关系）** $\mu_a>\frac1{1+\sqrt{|A|-1}}$ 说的是"动作 $a$ 的 prompt 权重显著大于其他动作"。因为 $r_q=\sigma_qe_q$，$\bar r(a)=\mu_a\sigma_a$，所以这正是在说"$a$ 的总体奖励显著高于别人"——即**顶点吸引与最优性一致**。这与 §1.6 的"最优顶点吸引"现象吻合，但这里给出了**精确阈值**。

---

## 17.5 一般 $\mu$ 的顶点吸引：判据的形状

**命题 17.5** 对一般 $\mu$，若存在图流的平衡点 $y^\star$ 使 $\Lambda(y^\star)>0$ 且 $y^\star$ 在图上渐近稳定，则顶点 $e_a$ 被（径向）吸引（**只证了 $\Longleftarrow$**；反向见定理 13.4 的同一缺口）。

> **警告**：定理 13.4 只证了 $\Longleftarrow$，且其证明需要 $\Lambda$ 在 $y^\star$ 的邻域内有正下界。在 one-hot 族里，由注 17.2''，$h_b\to-\infty$ 于 $y_b\to0$，所以**图边界上有奇点**，正向不变性不能再"免费"得到——这是该族与 120° 实例的定性差别，也是 §17.6 的缺口所在。

---

---

## 17.5b 一般 $\mu$、$|A|=3$：可判定的完整分类

**命题 17.5b**（$|A|=3$ 的顶点判据） 对 one-hot 族与任意 $\mu\in\Delta_3^\circ$、任意 $\sigma$，顶点 $e_a$ 的图上（一维，$y=y_{b_1}$、$y_{b_2}=1-y$）：

$$
\dot y=-\kappa_G\,y(1-y)\Bigl[\mu_a(2y-1)-\mu_{b_1}\sqrt y+\mu_{b_2}\sqrt{1-y}\Bigr],
$$

且 $e_a$ 被吸引的**充分条件**是存在 $y^\star\in(0,1)$ 使

$$
\mu_a(2y^\star-1)=\mu_{b_1}\sqrt{y^\star}-\mu_{b_2}\sqrt{1-y^\star}\quad\text{（平衡）},\qquad \partial_y\dot y\big|_{y^\star}<0\ \text{（稳定）},\qquad \Lambda(y^\star)>0\ \text{（径向）}.
$$

**平衡方程是"一元二次 + 两个平方根"**，两次平方后得一个**四次多项式**（系数为 $\mu$ 的有理函数），故平衡点的个数与隔离区间可由**精确 Sturm** 判定；稳定性由 $\partial_y\dot y$ 的符号；$\Lambda$ 有闭式（定理 17.2）。**因此"$e_a$ 被吸引"的充分判据是完全可判定的，对任意 $|A|=3$、任意 $\mu$；反向（吸引 $\Rightarrow$ 存在这样的 $y^\star$）继承定理 13.4 的同一缺口，只证了 $\Longleftarrow$（`review-r8.md` §6）。**（$|A|\ge4$ 时图是 $(A-2)$ 维，降为"每坐标同一二次方程 $+$ 一个标量一致性方程"，见命题 17.3——**可判定但非闭式**。）

**命题 17.7**（相图与 $\sigma$ 完全无关） 由命题 17.1，$\Phi$、$\dot\pi$、$h$、$\Lambda$、$\dot y$、$\dot\varepsilon$ **全部不依赖 $\sigma$**；故

$$
\text{顶点吸引集合、内部平衡点、极限点、收敛速率常数 }4/\Lambda^2\ \text{ 都与 } \sigma \text{ 无关。}
$$

**这是一条反直觉结论**：$\sigma$ 只决定**有限 $G$ 的采样噪声**（`proof/15` 的 $1/\sigma_q$ 权重），**不决定 population 相图**。直觉上"奖励尺度越异质越容易出问题"，但在 one-hot 族里尺度异质性对相图**毫无影响**。

**机器核验**（`experiments/r9_onehot_general.py`，exit 0）：
- (a) 闭式 $\dot y$ 与全 ODE（随机 $\sigma$）的最大相对偏差 $3.5\times10^{-8}$ ⟹ $\sigma$-独立性 ✓；
- (b) 判据"存在稳定平衡且 $\Lambda>0$"包含全部数值极限：$38/38$（每个实例 $1$ 个随机初值，$\tau$-积分到 $5000$）。

**注 17.5b-a（为什么这不是"族定理"而只是"可判定分类"）** 它没有给出"$\mu$ 的一个显式开锥 $\iff$ 收敛到最差顶点"这样的**参数空间刻画**：平衡方程是四次多项式，其根的存在性对 $\mu$ 的依赖是高次的，没有简单的开锥描述。要做到那一步需要 $\mu$ 的一个显式不等式族——本文没有。所以 17.6 是**算法级**的完整分类（对每个 $\mu$ 可精确判定），不是**参数级**的。

---

## 17.8 任意 $|A|\ge3$：图上平衡点的闭式判据；以及对"对数比锥"的反例（M3 第一步）

> 本节是 `reviews/sage-a4-plan.md` 的 M3 第一步。结论分两块：
> **(A)** 任意 $|A|\ge3$、任意 $\mu$ 下，**图上内部平衡点的存在性、唯一性与 $\Lambda$ 的符号有闭式判据** $\mu_a^2>\sum_{b\ne a}\mu_b^2$，且 $\Lambda=K\kappa_G\tilde\lambda$（$\tilde\lambda$ 由一维单调方程确定）。这一条**不需要**任何锥、不需要计算机。
> **(B)** sage 草案里的"对数比吸收锥" $\mathcal{B}_a=\{\pi:\pi_a>\max_{b\ne a}\frac{\mu_b}{\mu_a}\pi_b\}$ **是假的**：给出精确有理反例。所以定理 17.8(ii) 的"锥"必须换成别的论证；本节给出任意锥都必须满足的**精确导数公式**。

### 17.8.1 定理 17.8-A（图上平衡点：存在、唯一、$\Lambda$）

**定理 17.8-A**（第九轮修正：判据是关于 $\Lambda>0$ 的平衡点，不是"存在平衡点"） 设 $|A|=K\ge3$、$\mu\in\Delta_{K-1}^\circ$、$a$ 固定。记 $\mu_{-a}:=(\mu_b)_{b\ne a}$。则 $e_a$ 图上（$\Delta_{K-2}^\circ$）存在 **$\Lambda>0$（等价地 $\tilde\lambda>0$）的**内部平衡点，当且仅当

$$
\mu_a^2>\sum_{b\ne a}\mu_b^2 \quad\Bigl(\iff \mu_a>\|\mu_{-a}\|_2\Bigr),
$$

且此时平衡点**唯一**，**并且不存在 $\Lambda\le0$ 的平衡点**（见下「混合取根」一句）。由下式给出：

$$
y_b^\star=v_b(\tilde\lambda)^2,\qquad v_b(\tilde\lambda)=\frac{\mu_b+\sqrt{\mu_b^2+4\mu_a\tilde\lambda}}{2\mu_a}, \qquad F(\tilde\lambda):=\sum_{b\ne a}v_b(\tilde\lambda)^2=1 ,
$$

其中 $F:(0,\infty)\to(0,\infty)$ 严格递增、$F(0)=\|\mu_{-a}\|_2^2/\mu_a^2$、$F(\infty)=\infty$，故 $\tilde\lambda$ 是 $(0,\infty)$ 上的**唯一**根。并且

$$
\Lambda(y^\star)=K\,\kappa_G\,\tilde\lambda\ >0 .
$$

**证明** 图上平衡方程是 $\dot y_b=0$，即 $y_bh_b=\langle y^2,h\rangle=:\lambda$ 对每个 $b\ne a$ 成立（$y_b>0$）。代入 $h_b=\kappa_G(\mu_a-\mu_b/\sqrt{y_b})$：

$$
\kappa_G\bigl(\mu_ay_b-\mu_b\sqrt{y_b}\bigr)=\lambda \iff \mu_av_b^2-\mu_bv_b=\tilde\lambda:=\lambda/\kappa_G,\qquad v_b:=\sqrt{y_b}.
$$

这是 $v_b$ 的二次方程，两根之积 $=-\tilde\lambda/\mu_a\le0$，故当 $\tilde\lambda>0$ 时**恰有一个正根** $v_b(\tilde\lambda)=\frac{\mu_b+\sqrt{\mu_b^2+4\mu_a\tilde\lambda}}{2\mu_a}$ ✓（当 $\tilde\lambda=0$ 时正根为 $\mu_b/\mu_a$，另一根为 $0$）。

约束 $\sum_b y_b=1$ 即 $F(\tilde\lambda)=1$。$F$ 严格递增（每个 $v_b$ 关于 $\tilde\lambda$ 严格递增），$F(0)=\sum_b\mu_b^2/\mu_a^2$、$F(\infty)=\infty$，故根存在唯一 $\iff F(0)<1$ ✓。

**「不存在 $\Lambda\le0$ 的平衡点」（第二十七轮补正；`review-r10.md` §2）** $\tilde\lambda<0$ 时每个坐标有**两个正根**，而 $F$ 只用了大根，所以「混合取根」的平衡点没有被 $F$ 覆盖（旧稿写「$F(\tilde\lambda)<F(0)<1$ 对一切 $\tilde\lambda<0$」，不成立）。正确的一句是：$\tilde\lambda<0$ 时**两根都** $<\mu_b/\mu_a$——大根 $\frac{\mu_b+\sqrt{\mu_b^2+4\mu_a\tilde\lambda}}{2\mu_a}<\frac{\mu_b}{\mu_a}$（因 $\tilde\lambda<0$ 给 $\sqrt{\cdot}<\mu_b$），小根更小——故**任意**取根都有
$$\sum_b y_b=\sum_bv_b^2<\sum_b\frac{\mu_b^2}{\mu_a^2}<1\quad(\text{由 (H)}),$$
与 $\sum_by_b=1$ 矛盾 ✓。所以 $\tilde\lambda\le0$ 时无平衡点，$\Lambda=K\kappa_G\tilde\lambda\le0$ 的平衡点不存在 ✓。

**反向的补充一句**：若存在 $\tilde\lambda>0$ 的平衡点，则每个 $y_b$ 取正根 $v_b(\tilde\lambda)\ge\mu_b/\mu_a$，故 $y_b\ge\mu_b^2/\mu_a^2$；由 $\sum y_b=1$ 得 $\mu_a^2>\sum\mu_b^2$ ✓。

**注 17.8-A0（判据不能推广成"存在平衡点"）** $\tilde\lambda<0$ 时二次方程 $\mu_av^2-\mu_bv=\tilde\lambda$ 的两根之积 $-\tilde\lambda/\mu_a>0$、之和 $\mu_b/\mu_a>0$，故**两个正根**，多出的平衡点族完全可能。精确反例：$K=3$、$\mu=(\frac1{10},\frac9{20},\frac9{20})$、$y=(\frac12,\frac12)$——此时 $w_1=w_2=\frac1{10}\cdot\frac12-\frac9{20}\cdot\frac1{\sqrt2}=-0.2682$ 相等，故是内部平衡点，$\Lambda=-0.5364<0$，而 $\mu_a^2=0.01\ll0.405$（`review-r9.md` §3.1 给出，本文件复算一致）。**所以判据的准确身份是"$\Lambda>0$ 的平衡点"，不是"平衡点"。**

最后算 $\Lambda$：平衡点上 $y_bh_b=\lambda$ 对每个 $b$，故

$$
\langle y,h\rangle=\sum_{b\ne a}y_bh_b=(K-1)\lambda,\qquad \langle y^2,h\rangle=\sum_{b\ne a}y_b^2h_b=\sum_{b\ne a}y_b\lambda=\lambda,
$$

于是 $\Lambda=\langle y,h\rangle+\langle y^2,h\rangle=K\lambda=K\kappa_G\tilde\lambda>0$ ✓。$\square$

**推论 17.8-A1**（充分条件 $\mu_a>\frac12$） $\|\mu_{-a}\|_2\le\sum_{b\ne a}\mu_b=1-\mu_a$，故 $\mu_a>\frac12\Rightarrow\mu_a>\|\mu_{-a}\|_2$ ✓。这正是 sage 草案中"$\mu_a>1/2$ 时对任意 $\mu_{-a}$ 成立"的来源，但它**不是**最优的：精确边界是 $\|\mu_{-a}\|_2$。

**推论 17.8-A2**（还原对称阈值） 取 $\mu_b=\frac{1-\mu_a}{K-1}$：$\|\mu_{-a}\|_2^2=\frac{(1-\mu_a)^2}{K-1}$，故判据 $\iff\mu_a>\frac{1}{1+\sqrt{K-1}}$ ✓——与定理 17.4 逐字一致。

**推论 17.8-A3**（与 sage 的 $\mu_\star$ 不同） sage 草案的 $\mu_\star(\mu_{-a})=\sup_y\frac{\sum\mu_by_b(1+y_b)}{\sqrt{1+\sum y_b^2}+\sum\mu_by_b(1+y_b)}$ 与上面的 $\|\mu_{-a}\|_2$ **不是同一个函数**（在 $K=3$、$\mu_{-a}=(\frac16,\frac25)$ 上：$\|\mu_{-a}\|_2=\sqrt{169/900}=\frac{13}{30}$，sage 的式子给出别的值）。**以定理 17.8-A 为准**：它有三行证明，且 $F$ 的单调性是显式的。

**机器核验**（`experiments/r13_onehot_cone.py` §B/§C，exit $0$）：在 $40$ 组随机 $(\mu,a)$（$|A|=3..6$）上验证"$\mu_a^2>\sum\mu_b^2$ $\iff$ $\tilde\lambda$ 存在"，并逐点验证 $y^\star$ 是精确图的平衡点（$|\dot y|_{\max}\le10^{-17}$）且 $\Lambda=K\kappa_G\tilde\lambda$（差 $\le10^{-10}$）；对称情形逐 $K$ 还原 $1/(1+\sqrt{K-1})$。

### 17.8.2 命题 17.8-B（对数比锥：**不变性判据**；第二十七轮改写）

> **第二十七轮修正（`reviews/review-r10.md` §1.3）**：第二十四轮写的"sage 的锥是**假的**"是**误判**。那个精确边界反例的 $\mu_0=\frac7{20}<\frac12=\mu_1$，**在 sage 自己的假设 $\mu_a>\frac12$（从而 $\mu_a=\max_b\mu_b$）之外**。在假设之内，锥**是正不变的**，而且证明只有 4 行。正确的陈述是三层的：
> **(1)** $\mu_a=\max_b\mu_b$ $\Rightarrow$ $\overline{\mathcal B_a}$ 正不变（命题 17.8-B 的 $\Longleftarrow$）；
> **(2)** $\mu_a<\mu_b$ 时锥**可以**被穿出（原有的精确有理反例）；
> **(3)** 即使锥正不变，"锥内 $\ln(\pi_a/\pi_b)$ 全局单调"也不成立，而且**锥不变不等于锥在吸引域内**（注 17.8-B3 给出锥内**吸引的内部平衡点**的反例）。所以锥的正确定位是**持久性**（$\pi_a$ 有正下界），不是收敛。收敛要另加条件，见 §17.8.5 的定理 17.8-D。

**命题 17.8-B**（不变性判据） 在 one-hot 族（任意 $|A|\ge3$）上记
$$\mathcal{B}_a:=\Bigl\{\pi\in\operatorname{int}\Delta:\ \mu_a\pi_a>\mu_b\pi_b\ \ \forall b\ne a\Bigr\},\qquad \overline{\mathcal B_a}=\bigcap_{b\ne a}\{\mu_a\pi_a\ge\mu_b\pi_b\}.$$
则 $\overline{\mathcal B_a}\cap\operatorname{int}\Delta$ **正不变** $\iff$ $\mu_a\ge\max_{b\ne a}\mu_b$。

**第 0 步（精确比值导数）** 由命题 17.1，$\Phi_c=\kappa_G\bigl[\frac{\mu_c}{u_cw_c}-S\bigr]$（$u_c=\sqrt{\pi_c}$、$w_c=\sqrt{1-\pi_c}$、$S=\sum_q\mu_q\frac{u_q}{w_q}$），故 $\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}=\pi_a\Phi_a-\pi_b\Phi_b$ 给出
$$\frac{1}{\kappa_G}\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}=\mu_a\frac{u_a}{w_a}(1-\pi_a+\pi_b)-\mu_b\frac{u_b}{w_b}(1-\pi_b+\pi_a)-(\pi_a-\pi_b)\sum_{c\ne a,b}\mu_c\frac{u_c}{w_c}. \tag{17.8.1}$$

**充分性（$\mu_a\ge\mu_b$，4 行）** 在面 $\mu_a\pi_a=\mu_b\pi_b=:c$ 上令 $r:=\mu_b/\mu_a\le1$，则 $\pi_a=r\pi_b\le\pi_b$，且
$$R:=\frac{\mu_bu_b/w_b}{\mu_au_a/w_a},\qquad R^2=\frac{r^2\pi_b(1-\pi_a)}{\pi_a(1-\pi_b)}=r\,\frac{1-r\pi_b}{1-\pi_b},\qquad 1-R^2=\frac{(1-r)\bigl[1-(1+r)\pi_b\bigr]}{1-\pi_b}.$$
由 $r\le1$ 与 $(1+r)\pi_b=\pi_a+\pi_b\le1$ 得 $R\le1$；又 $\pi_a\le\pi_b$ 给 $1-\pi_a+\pi_b\ge1-\pi_b+\pi_a>0$，于是
$$\mu_a\frac{u_a}{w_a}\Bigl[(1-\pi_a+\pi_b)-R(1-\pi_b+\pi_a)\Bigr]\ \ge\ \mu_a\frac{u_a}{w_a}(1-R)(1-\pi_b+\pi_a)\ \ge\ 0,$$
而最后一项 $(\pi_b-\pi_a)\sum_{c\ne a,b}\mu_c\frac{u_c}{w_c}\ge0$。故在面上 $\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}\ge0$，配合面上的恒等式
$$\frac{\mathrm d}{\mathrm dt}\bigl(\mu_a\pi_a-\mu_b\pi_b\bigr)=c\,\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}$$
得 $\frac{\mathrm d}{\mathrm dt}(\mu_a\pi_a-\mu_b\pi_b)\ge0$：约束 $\{\mu_a\pi_a\ge\mu_b\pi_b\}$ 正不变。对每个 $b\ne a$ 成立即得 $\overline{\mathcal B_a}$ 正不变 ✓。

**必要性（$\mu_a<\mu_b$：一般论证，两行；第二十八轮补）** 设 $\mu_a<\mu_b$。取面点 $\mu_a\pi_a=\mu_b\pi_b$（即 $\pi_a=r\pi_b$，$r=\mu_b/\mu_a>1$）并让第三个坐标 $\pi_c\to1$（$c\ne a,b$；$K\ge3$ 时存在）。由 (17.8.1)
$$\frac{1}{\kappa_G}\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}=\mu_at_a-\mu_bt_b-S(\pi_a-\pi_b),\qquad S=\mu_at_a+\mu_bt_b+\sum_{c\ne a,b}\mu_ct_c,$$
其中 $t_c=\sqrt{\pi_c/(1-\pi_c)}\to\infty$（$\pi_c\to1$）而 $t_a,t_b$ 有界、$\pi_a-\pi_b=(r-1)\pi_b>0$，故右端 $=-\bigl[(\pi_a-\pi_b)\mu_a-1\bigr]t_a-\bigl[(\pi_a-\pi_b)\mu_b+1\bigr]t_b-(\pi_a-\pi_b)\sum_{c}\mu_ct_c\to-\infty<0$。于是 $\frac{\mathrm d}{\mathrm dt}(\mu_a\pi_a-\mu_b\pi_b)=c\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}<0$ 于该面点（$c=\mu_a\pi_a>0$），**流穿出**——对**每个**满足 $\mu_a<\mu_b$ 的 $\mu$ 都成立 ✓。特例（$|A|=3$、$\mu=(\frac7{20},\frac12,\frac3{20})$、$\pi=(\frac14,\frac7{40},\frac{23}{40})$）给出 $-0.0491485\ldots$。`r21_cone_basin.py` §E 复算：$\pi_b=10^{-2},\dots,10^{-5}$ 时导数为 $-8.4\times10^{-3},\,-2.6\times10^{-3},\,-8.2\times10^{-4},\,-2.6\times10^{-4}$（负，且 $\to0$ 线性于 $\pi_b$——**不是** $\to-\infty$；旧稿写错了）。

**特例的具体数值** 取
$$|A|=3,\quad a=0,\quad \mu=\Bigl(\tfrac7{20},\tfrac12,\tfrac3{20}\Bigr),\quad \pi=\Bigl(\tfrac14,\tfrac7{40},\tfrac{23}{40}\Bigr),$$
则 $\mu_0\pi_0=\frac7{80}=\mu_1\pi_1$（在面 $\{0,1\}$ 上）、$\mu_2\pi_2=\frac{69}{800}<\frac7{80}$（其余约束满足），而
$$\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_0}{\pi_1}\Big|_\pi=-0.049148483689\ldots<0,\qquad \frac{\mathrm d}{\mathrm dt}\bigl(\mu_0\pi_0-\mu_1\pi_1\bigr)=-0.0043004\ldots<0,$$
即流**穿出** ✓。（此处 $r=\frac{\mu_1}{\mu_0}=\frac{10}{7}>1$：上面对 $R\le1$ 的推导第 1 步就失效，$R=1.1149\ldots>1$。）$\square$

**注 17.8-B0（两次裁决的记录）** (a) 注 17.8-B0 的第一条（导数公式与 $-1/270$）在 `review-r10.md` §1.1 被判 prover 胜 ✓；(b) 同审 §1.3 指出**双方都漏了** $\mu_a\ge\max\mu_b$ 时锥其实不变——本节据此改写。原来的"锥是假的"结论**不成立**，但**原始反例仍然有效**（它落在假设之外）：所以正确的说法是"**锥的不变性 ⟺ $\mu_a$ 是最大权重**"，不是"锥是假的"。

**注 17.8-B1（为什么 $\mu_a=\max\mu_b$ 恰好是临界）** 三项里第一、二项的权重 $(1-\pi_a+\pi_b)$ 与 $(1-\pi_b+\pi_a)$ 不对称，而面上的比值 $R$ 只由 $r=\mu_b/\mu_a$ 与 $\pi_a+\pi_b$ 决定。$R\le1$ 需要**两个**条件：$r\le1$（即 $\mu_b\le\mu_a$）与 $\pi_a+\pi_b\le1$（自动）。前者正是 $\mu_a=\max\mu_b$：**判据是紧的**（命题 17.8-B 的 $\iff$）。

**注 17.8-B2（修正记录：M3 的方向）** 第二十四轮写"全局吸引域（锥）仍未证，且候选锥已证伪"，并给出两条替代方向。第二十七轮的结论是：**这两条都不需要**——正确的路线是 $(i)$ 锥在 $\mu_a=\max\mu_b$ 下正不变（本节）+ $(ii)$ 收敛性由 $\mu$ 侧的判据 $\mu_a^2>\sum_b\mu_b^2$ 提供（§17.8.1 的 17.8-A、§17.8.3 的 17.8-C）+ $(iii)$ "最差动作"由 $\sigma$ 侧的开锥提供（命题 18.3′ 的缩放对称）。三条合起来就是 §17.8.5 的定理 17.8-D。**$\pi$-锥本身给不了收敛**（注 17.8-B3）。

**注 17.8-B3（锥不变 $\ne$ 锥在吸引域内；反例；第二十八轮修正 $\mu$ 的笔误）** 取 $|A|=3$、$\mu=(\frac25,\frac7{20},\frac14)$，此时 $\mu_a^2=0.16<\sum_{b\ne a}\mu_b^2=0.1225+0.0625=0.185$（判据失败）。则
$$\pi^\star=\Bigl(\tfrac{11}{15},\tfrac{11}{60},\tfrac1{12}\Bigr)=(0.7333\ldots,0.1833\ldots,0.0833\ldots)$$
是**精确**内部平衡点（$\mu_c^2/(\pi^\star_c(1-\pi^\star_c))\equiv0.81818\ldots=9/11$ 对三个 $c$ 相同），且 $\pi^\star\in\mathcal B_0$（$\mu_0\pi^\star_0=0.29333>\mu_1\pi^\star_1=0.06417>\mu_2\pi^\star_2=0.02083$）；从 $\pi(0)=(0.4,0.3,0.3)\in\mathcal B_0$ 出发的数值积分收敛到 $\pi^\star$（`r20_cone.py` §E/§F，残差 $1.4\times10^{-13}$）。

**笔误记录（第二十八轮）** 第二十七轮把 $\mu_1$ 误写成 $\frac7{40}$。那个池 $(\frac25,\frac7{40},\frac14)$ **反而满足 (H)**（$0.16>0.0931$）、且 $\pi^\star$ 在它下面**不是**平衡点（$\mu_c^2/(\pi^\star_c(1-\pi^\star_c))=(0.8182,0.2045,0.8182)$）、数值上从 $(0.4,0.3,0.3)$ 收敛到 $e_0$——即它是 D1 的**支持证据**，不是反例。正确的反例池是 $(\frac25,\frac7{20},\frac14)$（`r21_cone_basin.py` §A 复算）所以"锥不变"只给**持久性**：$\pi_a\ge\frac{1}{1+\sum_{b\ne a}\mu_a/\mu_b}>0$（由 $\mu_a\pi_a\ge\mu_b\pi_b$ 求和即得），不给收敛。

---

### 17.8.3 定理 17.8-C（约化图上流的全局 Lyapunov 函数；任意 $|A|$）

> 这一小节把 17.8.1 的平衡点判据升级为**全局**结论：图上（吹起）流没有周期轨、没有同宿/异宿环，且当平衡点存在时**从图上任意内点出发都收敛到它**。工具是一个显式 Lyapunov 函数，它的导数是一个**方差**（Cauchy–Schwarz 的差）。

**定理 17.8-C** 设 $|A|=K\ge3$、$\mu\in\Delta_{K-1}^\circ$、$a$ 固定，$y\in\Delta_{K-2}^\circ$，$v_b:=\sqrt{y_b}$，$w_b:=\mu_ay_b-\mu_b\sqrt{y_b}=\mu_av_b^2-\mu_bv_b$，$\tilde\lambda:=\langle y^2,h\rangle/\kappa_G=\sum_by_bw_b$。则**约化图上流**（$\varepsilon=0$ 的吹起层）

$$
\dot y_b=-\kappa_G\,y_b\bigl(w_b-\tilde\lambda\bigr),\qquad b\ne a,
$$

有严格 Lyapunov 函数

$$
\mathcal L(y):=\sum_{b\ne a}\Bigl(\frac{\mu_a}{4}y_b^2-\frac{\mu_b}{3}y_b^{3/2}\Bigr), \qquad \dot{\mathcal L}=-\frac{\kappa_G}{2}\Bigl[\sum_{b\ne a}y_bw_b^2-\Bigl(\sum_{b\ne a}y_bw_b\Bigr)^{2}\Bigr]\ \le 0,
$$

且 $\dot{\mathcal L}=0$ **当且仅当** $w_b$ 在 $\{b:y_b>0\}$ 上取常值，即当且仅当 $y$ 是图上的平衡点。

**证明** 由 $y_b=v_b^2$ 得 $\dot v_b=-\frac{\kappa_G}{2}v_b(w_b-\tilde\lambda)$，故

$$
\dot{\mathcal L}=\sum_b\Bigl(\frac{\mu_a}{2}y_b-\frac{\mu_b}{2}\sqrt{y_b}\Bigr)\dot y_b =\sum_b v_bw_b\cdot\Bigl(-\frac{\kappa_G}{2}\Bigr)v_b(w_b-\tilde\lambda) =-\frac{\kappa_G}{2}\Bigl[\sum_bv_b^2w_b^2-\tilde\lambda\sum_bv_b^2w_b\Bigr],
$$

而 $\tilde\lambda=\sum_bv_b^2w_b$（直接展开：$\sum v_b^2(\mu_av_b^2-\mu_bv_b)=\mu_a\sum v_b^4-\sum\mu_bv_b^3$）。于是

$$
\dot{\mathcal L}=-\frac{\kappa_G}{2}\Bigl[\sum_b\underbrace{v_b^2}_{\ge0,\ \sum_bv_b^2=1}w_b^2-\tilde\lambda^2\Bigr]\le0
$$

是**加权方差**（权 $v_b^2$ 是概率分布），等号 $\iff$ $w_b$ 在权为正处相同 $\iff$ 平衡 ✓。$\square$

**推论 17.8-C1**（图上无环） 约化图上流的 $\omega$-极限集只含平衡点，故**没有周期轨、没有同宿环、没有异宿环**——对**任意 $|A|\ge3$、任意 $\mu$**。

**理由需要一步（第二十七轮补；`review-r10.md` §4）** LaSalle 只给 $\omega\subset\{$平衡点$\}$，而**异宿环的 $\omega$-极限也是平衡点集**，所以 LaSalle 本身并不排除环。正确的理由是：沿任何连接轨 $\dot{\mathcal L}<0$ **严格**（定理 17.8-C 的等号刻画：$\dot{\mathcal L}=0\iff$ 平衡点），故绕环一圈会要求 $\mathcal L(e_{i_1})>\mathcal L(e_{i_2})>\cdots>\mathcal L(e_{i_1})$——矛盾。于是不存在同宿/异宿环 ✓。

**推论 17.8-C2**（$=$ 定理 17.8-G：**吹起边界面 $\varepsilon=0$ 的全局定理；任意 $|A|\ge3$，只需 (H)**） 设 $|A|\ge3$ 任意、$\mu\in\Delta^\circ$ 满足 $\mu_a^2>\sum_{b\ne a}\mu_b^2$（即 (H)，定理 17.8-A 的判据）。则图上有**唯一内点平衡点** $y^\star$，且**任意** $y(0)\in\Delta_{K-2}^\circ$ 满足 $y(t)\to y^\star$。

> **措辞更正（第三十一轮；`review-r13.md` §0-1）** 旧稿写"图上有唯一平衡点"，**那是假话**：每个**角点**恒是平衡点（$y=e_b$ 给 $\tilde\lambda=\mu_a-\mu_b>0$，且 $w_b=\tilde\lambda$ 自动成立），$K\ge4$ 还有大量**面**平衡点——$K=3$ 的见证池有 $3$ 个、$K=4$ 有 $7$ 个、$K=10$ 有 $511$ 个（`r23_eq_pos.py` §B，$\lambda$-扫描穷举）。定理只需要"**内点**平衡点唯一"（17.8-A），而第 1 步的两行命题保证**那些面平衡点也有 $\tilde\lambda>0$**——这正是它们不构成 $\omega$-极限的原因。

> **第二十九轮的 scope 变更（`review-r12.md` §4，最重要的一条）** 第二十八轮把"任意 $|A|$"写成需要加强条件 (H4)，**方向错了**：(H4) **不是**必要的。原因见下面第 1 步的两行引理——**每个**平衡点（含所有子面上的）在 (H) 下都自动有 $\tilde\lambda>0$，所以闭图上的点态负值（注 17.8-G2）与定理无关。(H4) 的角色是"$(T3)$ 的手算开关"：$(H4)\Rightarrow(\mathrm H_\Lambda)\Rightarrow(T3)$，**任意 $K$**（引理 A）。

> **定位（第二十九轮，`reviews/sage-a5.md` Q3）** 本定理是 **$\varepsilon=0$ 层**（吹起边界面）的陈述：$\mathcal L$ 单调、无环、**唯一内点平衡点**、全局收敛，**全部在 $\varepsilon=0$ 的图上流里**。它**不是**原流（$\varepsilon>0$）的全局定理；后者是定理 17.8-H，两者的传递条件见 §17.8.6。

**证明（第二十九轮重写：**只需 (H)，任意 $|A|$**；`review-r12.md` §4）**

**第 0 步（$\mathcal L$ 是严格 Lyapunov 函数）** 由 17.8-C，$\dot{\mathcal L}=-\frac{\kappa_G}{2}\mathrm{Var}_y(w)\le0$，且等号 $\iff$ $w$ 在 $\operatorname{supp}y$ 上为常数 $\iff$ $y$ 是平衡点。故 LaSalle 给
$$\omega(y(0))\subset E:=\{\text{图的平衡点}\},$$
且 $\omega$ 紧、连通、不变、非空。

**第 1 步（引理 17.8-G0：**每个**平衡点（含所有子面上的）都有 $\tilde\lambda>0$）** 设 $q\in\overline{\Delta_{K-2}}$ 是平衡点，$S=\operatorname{supp}q\ne\varnothing$，$\lambda:=\tilde\lambda(q)$。平衡条件给 $w_b(q)=\lambda$ 对一切 $b\in S$。若 $\lambda\le0$，则对 $b\in S$
$$\mu_aq_b\le\mu_b\sqrt{q_b}\ \Longrightarrow\ \sqrt{q_b}\le\frac{\mu_b}{\mu_a}\ \Longrightarrow\ q_b\le\Bigl(\frac{\mu_b}{\mu_a}\Bigr)^2,$$
求和（$\sum_{b\in S}q_b=1$）：
$$1=\sum_{b\in S}q_b\ \le\ \sum_{b\in S}\Bigl(\frac{\mu_b}{\mu_a}\Bigr)^2\ \le\ \frac{\sum_{b\ne a}\mu_b^2}{\mu_a^2}\ <\ 1\quad\text{（由 (H)）},$$
矛盾。故 $\lambda>0$ ✓。**这与 17.8-A 的"混合取根"是同一句话，只是把 $\sum_{b\ne a}$ 换成 $\sum_{b\in S}$（右端更小）**，因此覆盖了**所有**面上的平衡点，而不仅是内点。

**第 2 步（$\tilde\lambda$ 在 $\omega$ 上有正下界）** $\omega\subset E$ 紧、$\tilde\lambda$ 连续、第 1 步给逐点 $>0$，故 $\lambda_0:=\min_\omega\tilde\lambda>0$，且在 $\omega$ 的某个开邻域 $U$ 上 $\tilde\lambda\ge\frac{\lambda_0}{2}$。

**第 3 步（轨道不能落到任何面上）** $y(t)\to\omega$，故存在 $T$ 使 $t\ge T$ 时 $y(t)\in U$。对任意 $c$ 与 $t\ge T$
$$\dot y_c=\kappa_G\Bigl(\mu_cy_c^{3/2}+y_c\bigl(\tilde\lambda-\mu_ay_c\bigr)\Bigr)\ \ge\ \kappa_Gy_c\Bigl(\frac{\lambda_0}{2}-\mu_ay_c\Bigr),$$
故当 $y_c\le\frac{\lambda_0}{4\mu_a}$ 时 $\dot y_c\ge\frac{\kappa_G\lambda_0}{4}y_c>0$：$y_c$ 一旦落到该阈值以下就**严格增**。于是
$$y_c(t)\ \ge\ \min\Bigl\{y_c(T),\ \frac{\lambda_0}{4\mu_a}\Bigr\}=:\delta_c>0\qquad(t\ge T),$$
即 $\omega$ 落在 $\operatorname{int}\Delta_{K-2}$ 里（每个坐标都有正下界）。

**第 4 步（$\omega=\{y^\star\}$）** 由第 3 步 $\omega$ 全在内部；而 $\omega\subset E$，故 $\omega$ 只含**内部**平衡点。由 17.8-A，(H) 下内部平衡点**唯一** $=y^\star$，故 $E\cap\operatorname{int}\Delta_{K-2}=\{y^\star\}$，于是 $\omega=\{y^\star\}$ ✓。$\square$

**注 17.8-G1（两处必须写准的话；`review-r12.md` §5）** (i) 在面点 $y_b=0$ 处**速度本身是 $0$**（$\dot y_b$ 含因子 $y_b$），所以不能说"法向速度 $=\kappa_G\tilde\lambda y_b>0$"；正确的说法是**横向 Jacobi 量** $\partial\dot y_b/\partial y_b|_{y_b=0}=\kappa_G\tilde\lambda>0$，即面是**双曲排斥**的。(ii) 第 3 步的"一致化"不能省：点态 $\tilde\lambda>0$ 只给"每个面点附近排斥"，把"轨道不能落到面"落实需要第 2 步的 $\lambda_0>0$（在 $\omega$ 上取 min）与第 3 步的阈值 $\frac{\lambda_0}{4\mu_a}$。

**注 17.8-G2（$\tilde\lambda$ 在闭图上**不必**为正；这不影响定理）** $\tilde\lambda>0$ 于**闭图**是充分条件、**不是**必要条件：$|A|=4$、$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$（(H)：$0.1764>0.17375$ ✓）与 $y=(\frac{39}{50},\frac{7}{50},\frac{2}{25})$ 给 $\tilde\lambda=-0.013117760942\ldots<0$（$40$ 位 mpmath），而**该池的 $7$ 个平衡点的 $\tilde\lambda$ 全部为正，最小 $+1.070636\times10^{-3}$（在内点 $(0.88958643,0.07360409,0.03680949)$，不是角点）**（`r23_eq_pos.py` §B，$\lambda$-扫描穷举）。$K=3$ 也有同样的情形：$\mu=(0.47379,0.4511,0.07511)$ 在 $t=0.790140$ 处 $\tilde\lambda=-0.007389$，而它的 $3$ 个平衡点（$2$ 个角点 $+1$ 个内点）全正，最小 $+8.878316\times10^{-3}$（内点 $y^\star=0.94361839$）；$K=10$ 的见证池有 $511$ 个平衡点，最小 $+8.822275\times10^{-3}$ ✓。**第三十一轮更正**：上一轮把"最小 $+0.025$（角点）"当成真值，是因为当时的 Newton 枚举漏了内点平衡点（$8$ 个随机起点、无步长控制）——$\min$ 的真值在**内点**。**所以"$\tilde\lambda<0$ 于某点"与 17.8-G 完全无关**——这正是第二十八轮把它当成 C2 的缺口、又用 (H4) 去补的**路线错误**（`review-r12.md` §3–§4）。

**推论 17.8-C3**（$=$ 定理 17.8-H：**原流 $\varepsilon>0$ 的盆地定理**） 设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则存在 $e_a$ 在 $\Delta_{K-1}$ 中的邻域 $U$，使任意 $\pi(0)\in U$ 满足 $\pi(t)\to e_a$；**当 $K=3$ 时**还有（$K\ge4$ 的指数速率需要 (T1) 的统一版本，本文只给收敛）

$$
1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2\,t^2}=\frac{4}{K^2\kappa_G^2\tilde\lambda^2\,t^2}.
$$

**证明**：约化流全局吸引 $y^\star$（17.8-C2），$\Lambda(y^\star)=K\kappa_G\tilde\lambda>0$（17.8-A）；原流在 $e_a$ 附近是这一约化流的 $O(\sqrt\varepsilon)$ 扰动（定理 13.10），故标准扰动/Lyapunov 论证给出局部收敛与速率 ✓。**注意**：$\mathcal L$ **不是**原流的全局 Lyapunov 函数（数值上存在 $\dot{\mathcal L}>0$ 的内点：**测度依取样而变**——在 $\varepsilon$ 小的薄层里比例很小，在 $\Delta^\circ$ 上按均匀分布取 $4000$ 点则有 $42.5\%$ 满足 $\dot{\mathcal L}>0$ 且集中在 $\varepsilon$ 大的区域；`review-r11.md` §7 复现了这个数。旧稿的"约 $6\%$"没说测度，改为"$\dot{\mathcal L}>0$ 的集合有非空内部、且在均匀测度下占比 $O(1)$"），所以"原流的全局吸引域"未证——缺的正是"$\mathcal L$ 的导数在 $\varepsilon$ 不小时不保号"这一条。

**注 17.8-C4（sage 的锥与这条定理的关系）** sage 草案的锥 $\mathcal{B}_a=\{\pi:\pi_a>\max_b\frac{\mu_b}{\mu_a}\pi_b\}$ 已被 17.8.2 的精确反例否证；17.8-C 走的是完全不同的路线——**先在图上证全局吸引，再回到原流**——不需要任何"$\pi$-空间锥"。这也是为什么 17.8-C 对**任意** $\mu$（只要 $\mu_a^2>\sum\mu_b^2$）成立，而 sage 的锥连 $|A|=3$ 都不成立。

### 17.8.4 三个特例对照表

| 情形 | 判据（图上存在唯一 **$\Lambda>0$** 的平衡点） | 数值（$K=3$） |
|---|---|---|
| 一般 $\mu$（本条，任意 $|A|\ge3$） | $\mu_a^2>\sum_{b\ne a}\mu_b^2$ | 例：$\mu_a=0.45$、其余 $0.35,0.20$：$\mu_a^2=0.2025>0.1625$ ✓ |
| 对称 $\mu_b\equiv\frac{1-\mu_a}{K-1}$（定理 17.4） | $\mu_a>\frac{1}{1+\sqrt{K-1}}$ | $0.41421356$ |
| $K=2$（定理 13.4/13.5） | $\mu_a>\frac12$ | $0.5$ |
| 对任意 $\mu_{-a}$ 的**充分**条件（17.8-A1） | $\mu_a>\frac12$ | $0.5$ |

（$K=2$ 一行：判据 $\mu_a^2>(1-\mu_a)^2\iff\mu_a>\frac12$，与 13.5 的符号律一致。对称一行：$\frac{(1-\mu_a)^2}{K-1}<\mu_a^2\iff\mu_a>\frac1{1+\sqrt{K-1}}$，与 17.4 逐字一致。两行都是本条判据的**特例**，不是独立假设。）

### 17.8.5 定理 17.8-D（任意 $|A|$ 的反学习开锥）与定理 17.8-D1（无内部平衡点；**第二十七轮新增**）

> 这一小节是本轮的头条。它把 sage 规划里 M3 想要的"任意 $|A|$ 的全局反学习开锥"落成两条真定理：
> **(D1)** 判据 $\mu_a^2>\sum_{b\ne a}\mu_b^2$ 蕴含 **one-hot 流没有内部平衡点**（任意 $|A|$，4 行证明）；
> **(D)** 于是"最差动作"可以放在**开锥**上：$\sigma$ 侧的半空间交 $\mathcal K_{\rm worst}$ 是开锥且与动力学解耦，$\pi$ 侧的盆地在同一 $\mu$ 下不变。
> 与第二十四轮的差别：那条"锥已死"的结论是误判（§17.8.2 的修正记录），而"收敛"这一步**不能**由 $\pi$-锥提供（注 17.8-B3），必须由 $\mu$ 侧判据提供。

**定理 17.8-D1**（内部平衡点的必要条件；任意 $|A|\ge3$） 设 $|A|=K\ge3$、$r_q=\sigma_qe_q$、$\mu\in\Delta^\circ$，$\pi\in\operatorname{int}\Delta$ 是原流的平衡点（$F=0$）。则对**每个** $c$
$$\mu_c^2<\sum_{b\ne c}\mu_b^2 \qquad\Bigl(\iff 2\mu_c^2<\textstyle\sum_b\mu_b^2\Bigr).$$
特别地，若存在 $a$ 使
$$(\mathrm H)\qquad \mu_a^2>\sum_{b\ne a}\mu_b^2 ,$$
则原流在 $\operatorname{int}\Delta$ 上**没有**平衡点。

**证明** 先写清平衡条件（**第二十八轮补；`review-r11.md` §1**：旧稿写成"$\Phi_c$ 全相等"，那是**错的**）。由 §13.0 的流
$$\dot\pi_c=\pi_c\bigl(\pi_c\Phi_c-\langle\pi^2,\Phi\rangle\bigr),$$
故 $F=0$ 于 $\operatorname{int}\Delta$ $\iff$
$$\pi_c\Phi_c=m:=\langle\pi^2,\Phi\rangle\quad\text{对每个 }c\qquad(\text{不是 }\Phi_c\text{ 全相等}).$$
现在把 $K$ 个式子相加。由命题 17.1，$t_c:=\sqrt{\pi_c/(1-\pi_c)}=\frac{u_c}{w_c}$、$S=\sum_d\mu_dt_d$，故
$$\pi_c\Phi_c=\kappa_G\Bigl(\mu_c\pi_ct_c-S\pi_c\Bigr),$$
相加得
$$\sum_c\pi_c\Phi_c=\kappa_G\Bigl(\sum_c\mu_ct_c-S\underbrace{\sum_c\pi_c}_{=1}\Bigr)=\kappa_G(S-S)=0,$$
而右端 $\sum_cm=Km$，故 $m=0$。于是 $\pi_c\Phi_c=0$ 且 $\pi_c>0$ 给 $\Phi_c=0$，即 $\frac{\mu_c}{u_cw_c}=S$，也就是
$$\mu_c=S\,s_c,\qquad s_c:=\sqrt{\pi_c(1-\pi_c)}>0 .$$
对 $c$ 求和并用 $\sum_c\mu_c=1$ 得 $S=\bigl(\sum_d s_d\bigr)^{-1}$，即
$$\mu_c=\frac{s_c}{\sum_d s_d}\qquad(\forall c).$$
于是 $\mu_c^2<\frac12\sum_b\mu_b^2\iff 2s_c^2<\|s\|_2^2$，而
$$2s_c^2<\|s\|_2^2\iff 2\pi_c(1-\pi_c)<\sum_d\pi_d(1-\pi_d)\iff \pi_c\sum_{d\ne c}\pi_d<\sum_{d<e}\pi_d\pi_e .$$
右端 $=\pi_c\sum_{d\ne c}\pi_d+\sum_{d<e,\ d,e\ne c}\pi_d\pi_e$，且当 $K\ge3$、$\pi\in\operatorname{int}\Delta$ 时第二项 $>0$（至少有一对 $\{d,e\}$ 不含 $c$）。故不等式严格成立 ✓。最后 $2\mu_c^2<\sum_b\mu_b^2\iff\mu_c^2<\sum_{b\ne c}\mu_b^2$ ✓。$\square$

**注 17.8-D1a（这条与 $\Lambda>0$ 判据的关系）** 17.8-A 说的是"图上存在 $\Lambda>0$ 的平衡点 $\iff$ (H)"，是关于**约化图流**的；17.8-D1 说的是"**原流**无内部平衡点"，两者独立。(H) 对至多一个 $a$ 成立（因为 $\mu_a^2>\frac12\|\mu\|^2$ 至多一个解），所以**任选**满足 (H) 的顶点都自动无内部平衡点。

**注 17.8-D1b（机器核验，`r20_cone.py` §E/§E2）** $3000$ 组随机 $\mu$（$|A|=3,4,5$）中 $1619$ 组满足 (H)：用"每个坐标独立取大/小根 $+$ 二分 $\lambda$"的全组合搜索，**$0$ 组**有内部平衡点 ✓。对照组 $\mu=(\frac25,\frac7{20},\frac14)$（(H) 失败）恰有 $1$ 个内部平衡点 $\pi^\star=(\frac{11}{15},\frac{11}{60},\frac1{12})$，且它满足定理 17.8-D1 的必要条件 $\mu_c^2<\sum_{b\ne c}\mu_b^2$ ✓。关键不等式 $\sum_d\pi_d(1-\pi_d)-2\pi_c(1-\pi_c)$ 在 $2\times10^4$ 个随机 $\pi$（$|A|=3..8$）上最小 $+8.7\times10^{-6}>0$ ✓。

**定理 17.8-D**（任意 $|A|\ge3$ 的反学习开锥） 设 $|A|=K\ge3$、$r_q=\sigma_qe_q$、$\mu\in\Delta^\circ$、$a$ 固定，且 (H) 成立。则

1. **无内部平衡点**：$F\ne0$ 于 $\operatorname{int}\Delta$（定理 17.8-D1）。
2. **顶点吸引**：图上存在唯一的 $\Lambda>0$ 平衡点 $y^\star$，$\Lambda(y^\star)=K\kappa_G\tilde\lambda>0$；$e_a$ 的吸引盆地 $\mathcal U_a(\mu)$ 含 $e_a$ 的一个相对邻域，且沿它 $1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}$（17.8-C3）。
3. **$\pi$-锥正不变**：(H) $\Rightarrow$ $\mu_a>\|\mu_{-a}\|_2\ge\max_{b\ne a}\mu_b$，故 $\overline{\mathcal B_a}$ 正不变（命题 17.8-B）。**若 $\pi(0)\in\mathcal B_a$**（这个前提第二十八轮补上；`review-r11.md` §2），则沿轨迹
$$\pi_a(t)\ \ge\ \frac{1}{1+\sum_{b\ne a}\mu_a/\mu_b}\ >\ 0 .$$
4. **反学习开锥（$\sigma$ 空间）**：记 $\bar r(a)=\mu_a\sigma_a$（因为 $r_q=\sigma_qe_q$）。则
$$\mathcal K_{\rm worst}(a,\mu):=\Bigl\{\sigma\in\mathbb R^K_{>0}:\ \sigma_a<\min_{b\ne a}\frac{\mu_b}{\mu_a}\sigma_b\Bigr\}$$
是**非空开锥**（一个开半空间交），在其上
$$\bar r(a)=\mu_a\sigma_a<\mu_b\sigma_b=\bar r(b)\quad\forall b\ne a,$$
即 $e_a$ 是**严格最差**动作。又由命题 17.1/17.7（命题 18.3′），$\Phi$、$\dot\pi$、$\Lambda$、$y^\star$ **都与 $\sigma$ 无关**，故 $\mathcal U_a(\mu)$ 不依赖 $\sigma$，于是
$$\boxed{\ \forall\sigma\in\mathcal K_{\rm worst},\ \forall\pi(0)\in\mathcal U_a(\mu):\quad \pi(t)\to e_a=\arg\min_a\bar r(a),\quad 1-\pi_a(t)\sim\frac{4}{\Lambda_a(\mu)^2t^2}\ }$$
即**算法在开锥 $\mathcal K_{\rm worst}$ 上收敛到严格最差动作**。

**证明** 1. 定理 17.8-D1。2. 17.8-A（$\tilde\lambda$ 的唯一性与 $\Lambda=K\kappa_G\tilde\lambda$）$+$ 17.8-C3。3. (H) $\Rightarrow$ $\mu_a>\|\mu_{-a}\|_2$（由 $\mu_a^2>\sum_b\mu_b^2$ 开方）$\ge\max_{b\ne a}\mu_b$，用命题 17.8-B；下界由 $\mu_a\pi_a\ge\mu_b\pi_b$ 对 $b$ 求和：$\mu_a\pi_a(K-1)\ge\mu_a\sum_b\pi_b$ 不成立——正确的推导是 $\pi_b\le\frac{\mu_a}{\mu_b}\pi_a$，故 $1-\pi_a=\sum_b\pi_b\le\pi_a\sum_b\frac{\mu_a}{\mu_b}$，即 $\pi_a\ge\bigl(1+\sum_b\frac{\mu_a}{\mu_b}\bigr)^{-1}$ ✓。4. $\mathcal K_{\rm worst}$：条件 $\mu_a\sigma_a<\mu_b\sigma_b$（$\forall b$）是有限个开半空间的交，非空（取 $\sigma_a$ 充分小、其余固定）✓；$\bar r$ 的比较是 $r_q=\sigma_qe_q$ 的直接代入（$\bar r(c)=\sum_q\mu_qr_q(c)=\mu_c\sigma_c$）✓；$\sigma$-无关性由命题 17.1（$\sigma_q(\pi)$ 里的 $\sigma_q$ 在 $\tilde r_q/\sigma_q$ 中约掉）✓；收敛与速率由第 2 条 ✓。$\square$

**注 17.8-Da（"开锥"到底开在哪一侧 —— 必须写明）** 本定理的**开锥是 $\sigma$ 侧的**（奖励尺度），不是 $\pi$ 侧的。这是必然的：$\pi$ 侧的锥在 (H) 下正不变（第 3 条），但它**不含**吸引域（注 17.8-B3 给出锥内的吸引内部平衡点，那里 (H) 失败；而在 (H) 下锥是否落在盆地内本文**未证**，见注 17.8-Dc）。所以"任意 $|A|$ 的反学习开锥"的正确含义是：**对任意 $|A|$，存在一个非空开锥的奖励尺度，使算法从（同一个 $\mu$ 决定的）非空盆地收敛到严格最差动作**。这一条**不需要** $\pi$-锥，也**不声称** $\pi$-锥是盆地。

**注 17.8-Db（与 §13.5.3 猜想 13.7‴′ 的关系）** 这里是**无条件的**：不依赖 $\Psi_a\ge0$，也不依赖 $Q$ 的符号。机制是"$\sigma$ 只进目标的排序、不进相图"——这正是命题 18.3′ 的内容（缩放是流的精确对称、不是目标的对称）。**注意这与"反学习"的常见叙事不同**：反学习不是"归一化把梯度弄反了"，而是"相图只由 $\mu$ 决定，而最差动作只由 $\sigma$ 决定，两者解耦"。所以在 $\mathcal K_{\rm worst}$ 上，"收敛到最差顶点"是**结构必然**，不是巧合。

**注 17.8-Dc（本文不声称的三件事）** (1) **不声称**原流在 (H) 下全局收敛（即 $\mathcal U_a(\mu)$ 是全体内点）——那是 O-1；定理 17.8-D1 只排除了"内点平衡点"这一种 $\omega$-极限，$|A|\ge4$ 时非平衡的内部不变集没有被排除。(2) **不声称** $\pi$-锥 $\mathcal B_a$ 含于 $\mathcal U_a(\mu)$（数值上在 (H) 下未见反例，但没有证明）。(3) **不声称** $\mathcal K_{\rm worst}$ 是"最差动作"的**必要**条件：$\bar r(a)$ 最小 $\iff$ $\sigma_a\min$ 是对的，但若允许 $\mu$ 也变，则判据要换成 (H)，两者是不同坐标方向的条件。

**注 17.8-Dd（$|A|=3$ 时可以把 (1) 升级为全局收敛，本文不展开）** $|A|=3$ 时图是 $2$ 维、流在内部光滑。由定理 17.8-D1 无内部平衡点；由 17.8-C2 的证明，面 $\{\pi_b=0\}$ 是**排斥**的（$\dot\pi_b\approx\kappa_G\mu_b\pi_b^{3/2}>0$），故 $\omega$-极限在内部或为顶点；若 $\omega$ 含内部点，P–B 三分给周期轨或 cycle graph，而周期轨的内部指标为 $+1$，指标定理要求其内部有平衡点——矛盾。故 $\omega$ 是单个顶点，再由边符号 $\Sigma_{ab}=\mu_a-\mu_b>0$（引理 13.27）与 17.8-A 的 $\Lambda$ 判据可定位到 $e_a$。**这条只是路径说明，本文不写完整证明**（它与 O-1 的边界处理共用工具，留作下一步）。

**注 17.8-De（O-1 的「$\dot\pi_a>0$ 于锥」这条路是**假**的；第二十八轮否证）** `review-r11.md` §2 提议用"在 (H) 下证 $\dot\pi_a>0$ 于 $\mathcal B_a$"把锥从持久性升级为盆地（他们的证据：$100$ 条轨、$4\times10^5$ 步零违反）。**这条路不成立。** 取 $|A|=4$、$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$（(H)：$0.1764>0.17375$ ✓ 但不宽裕）与
$$\pi=\Bigl(\tfrac{970329}{10^6},\tfrac{5811}{250000},\tfrac{991}{250000},\tfrac{2463}{10^6}\Bigr)\in\mathcal B_a ,$$
则用 $40$ 位 mpmath 在**精确有理输入**上得
$$\dot\pi_a=-6.29162569849\times10^{-6}<0,\qquad \mu_a\pi_a-\mu_b\pi_b=(0.3984,\ 0.4071,\ 0.4074)>0 .$$
从该点出发积分：$\pi_a$ 先**降**到 $0.9699$（$t\approx130$）再回升，$t=575$ 时 $0.9740$——**仍收敛到 $e_a$**，但**不单调**。

**读法** 于是：(a) 锥很可能仍在盆地内（数值支持），但"$\pi_a$ 单调增"这个**机制**是假的；(b) 审稿的"零违反"可以理解——他们沿轨迹取样，而轨迹很快离开 $\dot\pi_a<0$ 的薄区（本反例的 $\pi_a=0.970$ 已贴近顶点，$\dot\pi_a=O(\varepsilon^{3/2})$ 的相消使它变号）；(c) 想把锥升级成盆地，需要的是**别的**不变量（例如 $\mathcal L$ 沿原流的行为，或"最终单调"而非"处处单调"），不是 $\dot\pi_a$ 的符号。脚本 `r21_cone_basin.py` §B（逐点 $51200$ 个锥点，最小 $\dot\pi_a=-1.04\times10^{-6}$，与上面的构造一致）。

**注 17.8-Df（记号）** 本文件的 $\Phi_c$（drift 势，命题 17.1）与 Lyapunov 函数 $\mathcal L$（定理 17.8-C）是**两个不同对象**；第二十八轮把后者从 $\Phi$ 改名为 $\mathcal L$（`review-r11.md` §7）。凡见 $\Phi$（无下标）均指 drift 势的向量形式 $(\Phi_c)_c$。

### 17.8.6 Hölder 充分条件：$\tilde\lambda>0$ 于闭图（任意 $|A|$）；奇异极限的传递条件

> 这一节做两件事（`reviews/sage-a5.md` Q2 $+$ Q3，第二十九轮）：
> **(A)** 给 $\tilde\lambda>0$ 于**整张闭图**的一个**可判定**充分条件 (H4)，它比 (H) 强、但**对任意 $|A|$ 都可用**；据此把定理 17.8-G 的边界排斥补全，**任意 $|A|$**。
> **(B)** 把"$\varepsilon=0$ 的图上全局"与"$\varepsilon>0$ 的原流盆地"写成两个独立定理（17.8-G / 17.8-H），并把两者之间的**传递条件**逐条列出、标明已证/未证。

**引理 17.8-E**（$\tilde\lambda$ 的 Hölder 下界） 记 $\mu_{-a}:=(\mu_b)_{b\ne a}\in\mathbb R^{K-1}_{>0}$、$S_2:=\sum_{b\ne a}y_b^2$。则对任意 $y\in\Delta_{K-2}$

$$
\frac{\tilde\lambda(y)}{\kappa_G}=\mu_aS_2-\sum_{b\ne a}\mu_by_b^{3/2}\ \ge\ S_2^{3/4}\Bigl(\mu_aS_2^{1/4}-\|\mu_{-a}\|_4\Bigr),
$$

其中 $\|\mu_{-a}\|_4=(\sum_{b\ne a}\mu_b^4)^{1/4}$。又由幂平均 $S_2\ge\frac{1}{K-1}$，故

$$
(\mathrm{H4})\qquad \mu_a>(K-1)^{1/4}\,\|\mu_{-a}\|_4\quad\Longrightarrow\quad \tilde\lambda>0\ \text{于整张闭图}\ \overline{\Delta_{K-2}} .
$$

在一张 **$m$-坐标面**上（$|S|=m$ 个非零分量）同样的两行给出 $\mu_a>m^{1/4}\bigl(\sum_{b\in S}\mu_b^4\bigr)^{1/4}$；特别地 **$m=2$** 时

$$
\mu_a>2^{1/4}\bigl(\mu_b^4+\mu_c^4\bigr)^{1/4}\quad\Longrightarrow\quad \tilde\lambda>0\ \text{于该面（含其内部）}.
$$

**证明** 由 17.8-C 的 $\tilde\lambda=\langle y^2,h\rangle/\kappa_G=\sum_b y_b(\mu_ay_b-\mu_b\sqrt{y_b})=\mu_aS_2-\sum_b\mu_by_b^{3/2}$。对 $p=4$、$q=\frac43$ 用 Hölder：
$$\sum_{b\ne a}\mu_by_b^{3/2}=\sum_{b\ne a}\mu_b\cdot\bigl(y_b^{3/2}\bigr)\ \le\ \Bigl(\sum_{b\ne a}\mu_b^4\Bigr)^{1/4}\Bigl(\sum_{b\ne a}\bigl(y_b^{3/2}\bigr)^{4/3}\Bigr)^{3/4}=\|\mu_{-a}\|_4\,S_2^{3/4}$$
（$\frac32\cdot\frac43=2$ ✓）。于是 $\tilde\lambda/\kappa_G\ge\mu_aS_2-\|\mu_{-a}\|_4S_2^{3/4}=S_2^{3/4}(\mu_aS_2^{1/4}-\|\mu_{-a}\|_4)$。再对 $m$ 个分量用幂平均 $S_2\ge\frac{(\sum y_b)^2}{m}=\frac1m$，得 $S_2^{1/4}\ge m^{-1/4}$，故 $\mu_a>m^{1/4}\|\mu_{-a}\|_4$ 即够 ✓。全图的 $m=K-1$、2-坐标面 $m=2$ ✓。$\square$

**注 17.8-E1（指数与"顾问版本"的差别，必须写明）** `reviews/sage-a5.md` Q2 给的是 $(K-1)^{3/8}\|\mu_{-a}\|_8$ 与 $2^{3/8}$，那是按 $\tilde\lambda=\mu_a\sum y_b^4-\sum\mu_by_b^{7/2}$ 算的（它的幂次假设 **不适用**：本族的真实幂次是 $y_b^2$ 与 $y_b^{3/2}$，见引理 17.8-E 的第一个等号）。按真实结构，正确的指数是 $\ell_4$ 与 $1/4$。两个判据都能排除同一个见证者，但只有 $(4,\frac43)$ 这一对是从真实公式推出来的（`r22_holder.py` §A 在 $2\times10^5$ 个样本上验证 Hölder 差 $\le0$、§E 对照两套指数）。

**推论 17.8-F**（(H4) 下 $\tilde\lambda$ 于闭图**一致**为正；第二十九轮从"定理"降为**推论**，因为它不再是 17.8-G 的桥） 设 $|A|=K\ge3$、$r_q=\sigma_qe_q$、$\mu\in\Delta^\circ$、$a$ 固定，且 (H4) 成立。则

1. $\tilde\lambda>0$ 于闭图（引理 17.8-E），故**每个面**（含 $2$-坐标面）的边界排斥 $\dot y_b=\kappa_G(\mu_by_b^{3/2}+y_b(\tilde\lambda-\mu_ay_b))>0$（$y_b>0$ 小）成立；
2. 于是定理 17.8-G（$=$ 推论 17.8-C2）的"$\omega$ 在内部"一步**对任意 $|A|$ 都成立**：$\mathcal L$ 严格单调 + $\omega\subset\{$平衡点$\}$ + 无边界 $\omega$ ⟹ $\omega=\{y^\star\}$，即**任意 $|A|$ 上从图的任意内点 $y(0)$ 收敛到 $y^\star$**；
3. (H4) $\Rightarrow$ (H)（因为 $(K-1)^{1/4}\|\mu_{-a}\|_4\ge\|\mu_{-a}\|_2$，幂平均），故 17.8-A/D1 的全部结论（唯一 $\Lambda>0$ 平衡点、无内部平衡点）一并成立。

**证明** 1. 引理 17.8-E。2. 由 1 有**一致**下界 $\tilde\lambda/\kappa_G\ge\lambda_0:=(K-1)^{-3/4}\bigl(\mu_a(K-1)^{-1/4}-\|\mu_{-a}\|_4\bigr)>0$ 于闭图，故边界排斥**一致成立**（不需要 17.8-G 第 1 步的平衡点引理）——这是本推论唯一的新内容，它服务 §17.8.6 的 (T2b)。3. 幂平均：$\|\mu_{-a}\|_4\ge m^{-1/4}\|\mu_{-a}\|_2$（$m=K-1$）⟹ $(K-1)^{1/4}\|\mu_{-a}\|_4\ge\|\mu_{-a}\|_2$ ✓。$\square$

**注 17.8-F1（为什么它不再必要）** 17.8-G 已由"平衡点上 $\tilde\lambda>0$"闭合（第 1 步），不需要闭图一致正性。**代价对照**（`review-r12.md` §2）：(H4) 在"竞争者均匀"整族上与 (H) 等价，但偏离均匀就要付钱且随 $K$ 变贵——$K=10$、$\mu=(0.5,0.45,0.00625\times8)$ 满足 (H)（$0.25>0.2028$）却要求 $\mu_a>9^{1/4}\|\mu_{-a}\|_4=0.7794$；采样覆盖 $P((H4)\mid(H))$ 从 $K=3$ 的 $0.907$ 掉到 $K=20$ 的 $0.261$。所以把它当定理是**净损失**。

**注 17.8-E0（"$\min\tilde\lambda$" 这类数只是采样产物）** 本文件引用的 $\min\tilde\lambda$（$+7.11\times10^{-4}$、$+1.0706\times10^{-3}$ 等）都是**有限采样上的最小值**，不该当常数引用：判据 (H) 是**紧**的——近阈值 $\mu=(x,\frac{1-x}2,\frac{1-x}2)$ 在 $x=0.414214$ 处给 $\lambda^\star=+3.74\times10^{-7}$（`review-r13.md` §2.3），即 $\inf\tilde\lambda$ 在平衡点集上可以任意接近 $0$。**所以不存在与 $\mu$ 无关的一致正界**：需要一致界的是 (T2b)，而且只在 (H4) 下才有（推论 17.8-F）。

**注 17.8-E2（(H4) 严格强于 (H)；$K=3$ 的反例因此被排除）** (H4) 强于 (H)（`r22_holder.py` §B：$9929$ 个 (H4) 池，$0$ 个违反 (H)），反之不然：$K=3$ 的见证者 $\mu=(0.47379,0.4511,0.07511)$ 满足 (H)（$0.2245>0.2091$）但违反 (H4)（$2^{1/4}(0.4511^4+0.07511^4)^{1/4}=0.5366>0.47379$）——而它**确实**在 $t=0.7902$ 处给 $\tilde\lambda=-0.0074$ ✓。所以 (H4) 是**充分但非必要**的条件：它把该反例排除，但离真阈值仍有 $10.7\%$ 的差距（注 17.8-E3）。(H4) 下的闭图扫描（$256$ 个池、面与内部共 $10^5$ 点）给 $\min\tilde\lambda=+0.003075>0$ ✓。

**注 17.8-E3（2-坐标面的精确包络；紧性）** 一张 2-坐标面上的**充要**条件是
$$\mu_a>M(\mu_b,\mu_c):=\max_{t\in[0,1]}\frac{\mu_bt^{3/2}+\mu_c(1-t)^{3/2}}{t^2+(1-t)^2}.$$
数值（`r22_holder.py` §D）：$M(1,1)=\sqrt2=1.414214$（$t=\frac12$）、$M(1,\frac12)=1.153157$（$t=0.674$）、$M(0.6,0.4)=0.731187$（$t=0.614$）、$M(1,0.1)=1.065424$（$t=0.799$）、$M(0.4511,0.07511)=0.484933$（$t=0.781$）。**Hölder 界 $2^{1/4}\|\cdot\|_4$ 在 $\mu_b=\mu_c$、$t=\frac12$ 处取等**（此时 $M=\sqrt2m=2^{1/4}(2m^4)^{1/4}$）。**亏损范围的准确写法**（第二十九轮按 `review-r12.md` §6 修正）：不是"$1\%$–$12\%$"，而是 $[0,\,12.9\%]$——两端分别是 $\mu_c/\mu_b=1$（$0\%$）与 $\mu_c/\mu_b\to0$：此时 $M\to1.05357$（$t\to1$）、Hölder 界 $\to2^{1/4}=1.189207$，比值 $1.1287$。注 17.8-E2 里的"紧到刚好抓住该反例"也应改成**离真阈值 $10.7\%$**（$M(0.4511,0.07511)=0.484933$ vs Hölder $0.536554$）。所以引理 17.8-E 的条件是"干净但略保守"的：要更紧就用 $M$ 这个一维最大化（$|S|$ 固定时可解 Lagrange 方程，$4$ 次），要可读性就用 (H4)。

**重要限定（第二十九轮补；`review-r12.md` §6）** $M$ 只是**该面**的充要包络；$K\ge4$ 时闭图的最大值**不必**落在 2-面上，所以**拼 2-面不能判闭图**。显式例：$K=10$、$\mu=(0.5,0.45,0.00625\times8)$（(H)：$0.25>0.2028$ ✓）——全单纯形上 $\max\frac{\sum\mu_by^{3/2}}{\sum y^2}=\mathbf{0.569698}$（投影梯度上升，**`r23_eq_pos.py` §C 复现**；`review-r13.md` §2.4；旧稿的 $0.5660$ 是随机搜索的下估，第三十一轮改正），而各 2-面上只有 $0.474775$。**而且 $K=4$ 就已经如此**：$\mu=(\frac{21}{50},\frac{79}{200},\frac{11}{100},\frac{3}{40})$ 的全图 $\max=0.456468$ vs 各 2-面 $0.432498/0.426102/0.134823$——所以这不是"大 $K$ 的病"。所以判闭图必须做 $K-1$ 维的那一个最大化，不是拼接。

**§17.8.6 的传递条件（$\varepsilon=0\to\varepsilon>0$；`reviews/sage-a5.md` Q3）** 把定理 17.8-G（$\varepsilon=0$）用到原流要三件东西：

| 条件 | 内容 | 状态 |
|---|---|---|
| **(T1) 双曲性** | $D_yF_{\rm trans}(y^\star)$ 的全部特征值实部 $<0$ | **部分**：17.8-A 给唯一性与 $\Lambda(y^\star)=K\kappa_G\tilde\lambda>0$；特征值符号在 $K=3$ 可精确判（一维，$\partial_y\dot y(y^\star)<0$），$K\ge4$ 只有 17.8-C 的 $\mathcal L$ 严格下降 + LaSalle（**稳定但不给指数**） |
| **(T2a) 平衡点上的正性** | 每个平衡点（含所有子面）$q$ 有 $\tilde\lambda(q)>0$ | **已证（(H) 下，两行；17.8-G 第 1 步 / 引理 17.8-G0）** —— 这一条**足够**支撑 17.8-G 对任意 $\|A\|$ |
| **(T2b′) 径向一致正性** | $\Lambda\ge\Lambda_0>0$ 于**整张闭图**，$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-\sqrt{1.05}\|\mu_{-a}\|_2)$（(20.14) 的显式版；$M_\Lambda$ 只作对照） | **$\iff(\mathrm H_\Lambda)$**（定理 20-A）；被 $(H4)$ 蕴涵（引理 A，Minkowski 两行）。**这才是 $(T3)$ 需要的量**：$(H)$ 只保证平衡点处 $\Lambda>0$，$(T2b)$ 原文的 $\tilde\lambda$ 在 $(H)$ 下可为负（注 17.8-G2）且与 $(T3)$ 无关 |
| **(T3) 慢流形管** | 存在 $\delta>0$ 使 $\mathcal T_\delta=\{\|y(\pi)-y^\star\|\le\delta\}\cap\{\varepsilon\le\varepsilon_0\}$ 正不变且其中原流与图上流的夹角一致小 | **$(\mathrm H_\Lambda)$ 下 $=$ 定理 20-A/20-B**（任意 $K\ge3$，常数显式）；$(H)$-only 仍 open（命题 20-D 的 $(E)$） |

因此：**17.8-G 是 $\varepsilon=0$ 的定理，17.8-H 是 $\varepsilon>0$ 的局部定理**，(T1)(T2) 基本就位、(T3) 缺——这正是 theorem 17.8-H 只能写成"相对邻域盆地"的原因，也是 O-1 的准确位置。

### 17.8.7 定理 17.8-I（$|A|=3$：**$\varepsilon<\varepsilon_1$ 的整个图表都是盆地**，`reviews/sage-a6.md`）

> 这是 (T3)-$K=3$ 的收口：**不需要锥、不需要角点带、不需要 P–B**。工具是一个**精确恒等式**加一个**约掉 $y(1-y)$ 的比值估计**。

**引理 17.8-I0（$\dot y$ 的无相消形式；两条恒等式均由 sympy 精确核验）** 在 $|A|=3$、one-hot、图表 $e_a$ 上记 $s:=\sqrt\varepsilon$、$\Phi_c$ 为命题 17.1 的势、$\Phi:=w_1-w_2$。则**恒有**
$$\dot y=\varepsilon\,y(1-y)\,\Psi,\qquad \Psi:=y\Phi_1-(1-y)\Phi_2,$$
且 $\Theta:=s\Psi$ 在 $s=0$ 处**有限**、$\Theta(0,y)=-\kappa_G\Phi(y)$（这两条——恒等式本身与 $\Theta$ 的极限——由 sympy `simplify` 精确核验，残差 $0$，脚本 §0/§1）。$y(1-y)$ 是**精确因子**（不是 $\sqrt{y(1-y)}$）。又 $\mathcal L'=\frac12\Phi$ 精确，故
$$\frac{d\mathcal L}{d\tau}=\frac{\dot{\mathcal L}}{\sqrt\varepsilon}=\frac12\,y(1-y)\,\Phi\,\Theta=-\frac{\kappa_G}{2}y(1-y)\Phi^2+\frac12\,y(1-y)\Phi\bigl(\Theta-\Theta_0\bigr).$$

**引理 17.8-I1（$M_\Theta$ 与 $g$ 的证书）** 记 $\delta=\frac1{10}$、$s_{\max}=0.605$（$\varepsilon\le0.366025$）。则
$$M_\Theta:=\sup_{0<\varepsilon\le s_{\max}^2}\Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.117505},\qquad
g(\varepsilon,y):=-\frac{\dot\varepsilon_t}{\varepsilon^{3/2}}\ \ge\ \mathbf{0.087}=:g_0 .$$
（`r25_t3_cert.py`：$s_{\max}$ 由**不动点** $s=\sqrt{\varepsilon_1(s)}$ 定出（$0.300\to0.643\to0.595\to0.605$，终盒 $s_{\max}=0.605$、$s_{\max}^2=0.366025$）；$M_\Theta$ 用 **$16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒**逐盒包围；$g$ 用**无相消的 8 项形式**（$g=\frac{M}{s}-s[y^2\Phi_1+(1-y)^2\Phi_2]$，代入 $s\Phi_1,s\Phi_2$ 后每项分母 $\ge\sqrt{1-s^2}$）做区间盒证书：$16\times200$ 给 $0.059393$、$32\times200$ 给 $0.073970$、$128\times200$ 给 $0.085100$、$256\times400$ 给 $\mathbf{0.087923}$（真值 $0.090750$），取 $g_0=0.087$（向下取整）。**这是全文最后一个数值常数，现在也是区间证书**。）

**引理 17.8-I2（cf 的推导）** 记 $A(z)=\frac{z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$、$T=\mu_1\sqrt{\frac{y}{1-s^2y}}+\mu_2\sqrt{\frac{1-y}{1-s^2(1-y)}}$。把 $\Phi_c=\kappa_G\sum_q\mu_q(\delta_{cq}-\pi_q)/\sigma_q$ 与 $\sigma_0=s\sqrt{1-s^2}$、$\sigma_1=s\sqrt{y(1-s^2y)}$、$\sigma_2=s\sqrt{(1-y)(1-s^2(1-y))}$ 代入，先得**两行精确式**
$$s\Phi_1=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}+\mu_1\sqrt{\tfrac{1-s^2y}{y}}-\mu_2s^2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}\Bigr],\qquad
s\Phi_2=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}-\mu_1s^2\sqrt{\tfrac{y}{1-s^2y}}+\mu_2\sqrt{\tfrac{1-s^2(1-y)}{1-y}}\Bigr]$$
（`r25_t3_cert.py` §1 对这**两行**也做 sympy 核验；它们只是把 $\sigma_q$ 中的 $s$ 提出来）。于是 $\Theta=y\,(s\Phi_1)-(1-y)(s\Phi_2)$ 的两组 $\mu_1$、$\mu_2$ 项各自合并：
$$y\sqrt{\tfrac{1-s^2y}{y}}+s^2(1-y)\sqrt{\tfrac{y}{1-s^2y}}=\sqrt{\tfrac{y}{1-s^2y}}\bigl(1-s^2(2y-1)\bigr),\qquad
s^2y\sqrt{\tfrac{1-y}{1-s^2(1-y)}}+(1-y)\sqrt{\tfrac{1-s^2(1-y)}{1-y}}=\sqrt{\tfrac{1-y}{1-s^2(1-y)}}\bigl(1+s^2(2y-1)\bigr),$$
即得
$$\Theta=\kappa_G\Bigl[\mu_1\sqrt{\tfrac y{1-s^2y}}-\mu_2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}-(2y-1)\bigl(\mu_0\sqrt{1-s^2}+s^2T\bigr)\Bigr]$$
（脚本 §1 在 $50$ 位精度下核对：与定义式的最大偏差 $1.67\times10^{-51}$）。再用两条**有理化恒等式**
$$\frac1{\sqrt{1-s^2z}}-1=\frac{s^2z}{\sqrt{1-s^2z}\,(1+\sqrt{1-s^2z})},\qquad \sqrt{1-s^2}-1=\frac{-s^2}{1+\sqrt{1-s^2}}$$
（sympy 残差 $0,0$），在 $\Theta-\Theta_0$（$\Theta_0=-\kappa_G\Phi=\kappa_G[-\mu_0(2y-1)+\mu_1\sqrt y-\mu_2\sqrt{1-y}]$）中逐项约去 $s^2$，即得
$$D:=\frac{\Theta-\Theta_0}{\varepsilon}=\kappa_G\Bigl[\mu_1\sqrt y\,A(y)-\mu_2\sqrt{1-y}\,A(1-y)-(2y-1)\Bigl(\frac{-\mu_0}{1+\sqrt{1-s^2}}+T\Bigr)\Bigr].$$
这就是 $M_\Theta$ 的证书所用的**无相消形式**（$s\to0$ 时有限，$A(z,0)=z/2$）。

**定理 17.8-I** 设 $|A|=3$、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（满足 (H) 与更强的 (H4)：$2^{1/4}(\mu_1^4+\mu_2^4)^{1/4}=0.373208<\mu_0$）。则存在**显式**
$$\boxed{\ \varepsilon_1:=s_{\max}^2=\mathbf{0.366025}\ }$$
（$\varepsilon_1$ **定义**为证书盒的上界，所以"证书范围 $=$ 结论范围"是定义即成立的，不再有悬边；$s_{\max}=0.605$ 只是选盒时让 $M_\Theta$ 够紧的一个值（脚本 §3 的不动点），换更大的盒只会让 $\varepsilon_1$ 变大、$M_\Theta$ 略松。$\inf|\Phi|\ge0.06430156$ 仍由脚本 §2 证书化，但**只是交叉核对，不进入定理**。）
使**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 满足 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$ 都有
$$\pi(t)\to e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}=\frac{4}{9\kappa_G^2\tilde\lambda^2t^2},\qquad \frac{4}{\Lambda(y^\star)^2}\in[201.7063604138,\,201.7063604139]\quad(t\to\infty).$$

**证明（`review-r15` 修正版）** 先说清**为什么旧的"$\frac{d\mathcal L}{d\tau}\le0$"是错的**：$\Theta=-\kappa_G\Phi+\varepsilon D$ 给出
$$\frac{d\mathcal L}{d\tau}=-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{\varepsilon}2y(1-y)\Phi D,$$
第二项是 $O(\varepsilon)$ 而第一项在 $y^\star$ 附近以 $\Phi^2$ 消失，所以**对每个 $\varepsilon>0$** 都有一条窄带上 $\frac{d\mathcal L}{d\tau}>0$（实测 $\varepsilon=0.1,y=0.61$ 给 $+8.98\times10^{-8}$）——LaSalle 不可用，旧证明作废。改用下面的**积分论证**（不需要 $\mathcal L$ 单调）。
(0) 记 $D=(\Theta-\Theta_0)/\varepsilon$，$|D|\le M_\Theta$（引理 I1），$\Theta_0=-\kappa_G\Phi$；$\dot y_\tau=y(1-y)\Theta$。
（$\inf|\Phi|\ge0.06430156$ 由脚本 §2 证书化，但本证明不用它，只作交叉核对。）
(1) **$\varepsilon$ 的衰减**：由 $\mathrm d\tau=\sqrt\varepsilon\,\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g(\varepsilon,y)$（原流 $\dot\varepsilon_t=\dot\pi_1+\dot\pi_2$ 的精确展开，脚本 §5）得
$$\frac{d\varepsilon}{d\tau}=\varepsilon^{-1/2}\dot\varepsilon_t=-\varepsilon\,g(\varepsilon,y)\le-g_0\varepsilon\quad\Longrightarrow\quad
\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau},\qquad \int_0^\infty\varepsilon\,d\tau\le\frac{\varepsilon_0}{g_0}<\infty .$$
(1′) **覆盖全时间**：$g$ 在紧盒上连续，故 $g\le g_{\max}<\infty$；由 $\dot\varepsilon_t=-\varepsilon^{3/2}g\ge-\varepsilon^{3/2}g_{\max}$ 得 $\varepsilon(t)\ge\varepsilon_0/(1+\frac{g_{\max}}2\sqrt{\varepsilon_0}\,t)^2$，于是 $\int_0^\infty\sqrt\varepsilon\,dt=\infty$，即 $\tau=\int dt/\sqrt\varepsilon\to\infty$——下面的 $\omega$-极限结论覆盖 $t\to\infty$ 的全时间。
(2) **$\int y(1-y)\Phi^2$ 有限**：余项是 $O(\varepsilon)$ 且有界，
$$\frac{d\mathcal L}{d\tau}=-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{\varepsilon}2y(1-y)\Phi D\le-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{M_\Theta\|\Phi\|_\infty}{2}\,\varepsilon
\quad\Longrightarrow\quad
\frac{\kappa_G}2\int_0^\infty y(1-y)\Phi^2\,d\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M_\Theta\|\Phi\|_\infty}{2}\cdot\frac{\varepsilon_0}{g_0}<\infty .$$
(3) **$y\to y^\star$**：$|\dot y_\tau|\le\frac14\max|\Theta|$ 一致有界，故被积函数 $y(1-y)\Phi^2$ 一致连续，由 (2) 它 $\to0$。$y=0,1$ **排斥（且对 $s$ 一致）**：由 $s\Phi_1,s\Phi_2$ 两行，$\Theta(s,0)=\kappa_G\sqrt{1-s^2}(\mu_0-\mu_2)>0$、$\Theta(s,1)=\kappa_G\sqrt{1-s^2}(\mu_1-\mu_0)<0$ 对**一切** $s\le s_{\max}$ 成立（$\mu_0-\mu_2=\frac3{10}$、$\mu_1-\mu_0=-\frac15$），故 $y$ 小时 $\dot y\ge cy$、$1-y$ 小时 $\dot y\le-c(1-y)$，轨道到不了边界。于是 $\Phi(y(\tau))\to0$；$\Phi$ 在 $(0,1)$ 上唯一零点为 $y^\star$——**两行**：$\Phi''=\frac{\mu_1}{4y^{3/2}}-\frac{\mu_2}{4(1-y)^{3/2}}$ 只有一个零点 $y_{\rm infl}=0.567169$（$(y/(1-y))^{3/2}=\mu_1/\mu_2$），$\Phi'(y_{\rm infl})=0.649>0$，故 $\Phi$ 降–升–降；$\Phi(0)=-\frac3{10}<0<\frac15=\Phi(1)$，且中间极大 $>\Phi(1)>0$，恰好一个零点（对一切 $\mu_0>\mu_1,\mu_2$ 成立；等价地 §17.8.3 的 Sturm 证书）⟹ $y\to y^\star$。
(4) **速率**：由 (1) 的 $\dot\varepsilon_t=-\varepsilon^{3/2}g$（即 $\frac{d\varepsilon}{d\tau}=-\varepsilon g$），
$$\frac{d}{dt}\varepsilon^{-1/2}=\frac12g(\varepsilon,y)\longrightarrow\frac12g(0,y^\star)=\frac12\Lambda(y^\star),$$
（因为 $g(0,y^\star)=\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$，17.8-A），故 $\varepsilon(t)\sim4/(\Lambda(y^\star)^2t^2)$；**区间牛顿**（`r25` §6：$\Phi(0.60)<0<\Phi(0.62)$、$\Phi'>0$ 于括号、收敛后 $0\in\Phi(Y)$）给 $\Lambda(y^\star)\in[0.1408218998442414,\,0.1408218998442416]$（宽 $1.0\times10^{-27}$），故 $4/\Lambda^2\in[201.7063604138700,\,201.7063604138702]$（宽 $2.9\times10^{-24}$）。$\square$

**§17.8.8 指针（$\mu$-球）** 17.8-I 对 $\mu$ 的开邻域延拓为 **17.8-J**，见 `proof/19-mu-neighborhood.md`（$r_\mu=0.06$，四个球上界与六顶点锐值）。

**§17.8.9 指针（任意 $K$）** 任意 $|A|=K\ge3$、单一假设 $(\mathrm H_\Lambda)$ 的整片盆地 $+$ 速率是 **定理 20-A/20-B**，见 `proof/20-k4-shell.md`（$M_\Theta$、$\varepsilon_1(\mu)$ 显式；命题 20-C 是 sharpness 反例）。

**注 17.8-I2′（与 17.8-G/H 的关系）** **17.8-G** 是 $\varepsilon=0$ **层**上的全局定理（$\mathcal L$ 单调、无环、唯一内点平衡点）；**17.8-H** 是原流在 $e_a$ 的**相对邻域**内的盆地（任意 $K$）$+$ 速率（**速率只对 $K=3$**，$K\ge4$ 的指数速率未证，17.9b(i) 是条件版）；**17.8-I** 是原流在 $\{\varepsilon<\varepsilon_1\}$ 的**整片**（对任意 $\pi(0)$，不限锥、不限管）上的盆地 $+$ 速率。三者层层加强，且 17.8-I 的证明**不复用** 17.8-H 的 IFT/邻域论证。

**注 17.8-I3（$\dot{\mathcal L}$ 的符号；$\varepsilon>\varepsilon_1$ 未证）** $\dot{\mathcal L}$ 对**每个** $\varepsilon>0$ 都会变号：在 $y^\star$ 附近 $|\Phi|^2$ 太小、$O(\varepsilon)$ 余项占优（上坡带宽 $O(\varepsilon)$、峰高 $O(\varepsilon^2)$）。$\varepsilon$ 大时上坡带更宽（数值证据：$\Delta^\circ$ 上均匀 $4000$ 点有 $42.5\%$ 满足 $\dot{\mathcal L}>0$；`review-r11.md` §7）。要覆盖 $\varepsilon\in(\varepsilon_1,1)$ 需 P–B $+$ 指标定理（在**二维原流**的单纯形内部做，不是在 $1$ 维图流上），本文**不做**。


---

## 17.10 原流上的 Lyapunov 缺口：精确展开、局部定理与二分（M3 补）

> 17.8-C 的 $\mathcal L$ 是**约化**图上流（$\varepsilon=0$ 层）的 Lyapunov 函数。本节把它在**原流**上的行为写清楚：$\dot{\mathcal L}=\sqrt\varepsilon[-\frac{\kappa_G}{2}\mathrm{Var}+O(\varepsilon)]$——所以 $\varepsilon$ 小时它在**远离 $y^\star$ 的紧集**上仍是 Lyapunov（推论 17.9a），但**在 $y^\star$ 附近不成立**（$O(\varepsilon)$ 余项压过 $\mathrm{Var}$；这正是 17.8-I 不能走 LaSalle 的原因）；由此得一条**无条件二分**（不需要任何关于 $\omega$-极限的额外假设）。

**命题 17.9**（原流上 $\dot{\mathcal L}$ 的精确展开） 在 one-hot 族、顶点 $e_a$ 的图上，沿**原流**（$\dot\pi_c=\pi_c(\pi_c\Phi_c-\langle\pi^2,\Phi\rangle)$，$\pi_c$ 含 $\varepsilon$）

$$
\frac{\mathrm d\mathcal L}{\mathrm dt}=\sqrt\varepsilon\Bigl[-\frac{\kappa_G}{2}\mathrm{Var}_y(w)+O(\varepsilon)\Bigr],\qquad \mathrm{Var}_y(w):=\sum_{b\ne a}y_bw_b^2-\Bigl(\sum_{b\ne a}y_bw_b\Bigr)^2\ \ge0,
$$

余项对 $(y,\varepsilon)\in\overline{\Delta_{K-2}}\times[0,\varepsilon_0]$ 一致。

**证明** 原流的图坐标满足 $\dot y=\sqrt\varepsilon(\varphi(y)+R)$、$|R|\le C\varepsilon$（定理 13.10 的吹起展开，one-hot 族逐项可算；`r14_lyap_gap_m2.py` §A 数值验证：$\dot{\mathcal L}/(\sqrt\varepsilon\cdot(-\frac{\kappa_G}{2}\mathrm{Var}))\to1$，偏差 $O(\varepsilon)$）。而 $\nabla\mathcal L\cdot\varphi=-\frac{\kappa_G}{2}\mathrm{Var}$（17.8-C 的证明）✓。$\square$

**推论 17.9a**（局部 Lyapunov；第二十七轮收窄定义域） 设 $D\subset\Delta_{K-2}^\circ$ 是**紧内点子集**（$\operatorname{dist}(D,\partial\Delta_{K-2})\ge\rho_D>0$）。则对每个 $\delta>0$ 存在 $\varepsilon_D>0$ 与 $c_D>0$，使

$$
y\in D,\quad \operatorname{dist}\bigl(y,\{y^\star\}\bigr)\ge\delta,\quad 0<\varepsilon\le\varepsilon_D \ \Longrightarrow\ \frac{\mathrm d\mathcal L}{\mathrm dt}\le-c_D\sqrt\varepsilon<0 .
$$

**上一版的错（`review-r10.md` §4）** 第二十六轮把定义域写成整个 $\Delta_{K-2}$，**那是假的**：图的顶点 $y=e_b$ 处 $\mathrm{Var}_y(w)=0$（$w$ 在单点支撑上平凡地为常数），而到顶点的距离可以很大（$|A|=3$、$\mu=(\frac12,\frac3{10},\frac15)$ 时 $y^\star=(0.60909,0.39091)$，到 $e_b$ 的距离是 $0.5528$、$0.8614$；第二十七轮误把 $y^\star_2=0.3909$ 当成了距离，第二十八轮改正）。原因：图的顶点也是约化流的平衡点（$h_b(e_b)=\kappa_G\Sigma_{ab}$，命题 13.16），而 17.8-A 的唯一性只对**内部**平衡点成立。

**证明** 在 $D$ 上 $\mathrm{Var}_y(w)=0\iff w$ 在 $\operatorname{supp}y$ 上为常数 $\iff y$ 是平衡点（定理 17.8-C 的等号刻画），而 $D$ 内的平衡点唯一（17.8-A），故 $\mathrm{Var}\ge v_D>0$ 于紧集 $D\cap\{\operatorname{dist}(y,y^\star)\ge\delta\}$；取 $\varepsilon_D$ 使 $|O(\varepsilon)|\le\frac{\kappa_G}{4}v_D$ ✓。$\square$

**定理 17.9b**（二分：要么到 $e_a$，要么 $\varepsilon$ 不趋于 $0$） 设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则对任意内点初值，下列二者必居其一：

**(i)** $\varepsilon(t)\to0$（即 $\pi_a\to1$），且此时 $y(t)\to y^\star$、$1-\pi_a(t)\sim\dfrac{4}{K^2\kappa_G^2\tilde\lambda^2\,t^2}$；
**(ii)** $\limsup_{t\to\infty}\varepsilon(t)>0$（轨道不收敛到 $e_a$）。

**证明** 设 (i) 的前件成立。由 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda$ 与 $\Lambda\le\Lambda_{\max}$ 得 $\int_0^\infty\sqrt\varepsilon\,\mathrm dt=\infty$。

**边界排斥（第三十一轮定稿；`review-r11.md` §5 $+$ `review-r12.md` §4）** 由 17.8-C 的精确恒等式 $\dot y_b=\kappa_G(\mu_by_b^{3/2}+y_b(\tilde\lambda-\mu_ay_b))$，当 $y_b\to0$ 时首项是 $O(y_b)$ 的 $\kappa_G\tilde\lambda y_b$（**不是** $y_b^{3/2}$；旧稿写 $\kappa_G\mu_by_b^{3/2}$ 是错的阶）。**闭图上 $\tilde\lambda$ 点态可以为负**（注 17.8-G2），所以"$\tilde\lambda>0$ 于整张图"是**假**的、也**不需要**：17.8-G 的第 1 步只要求**每个平衡点**处 $\tilde\lambda>0$，而那一命题对 (H) 下的所有面平衡点成立。本节的下述论证只需要 $\omega$-极限落在某个紧内点子集 $D$ 里——这在 $y$ 不收敛到边界时自动成立，与 $\tilde\lambda$ 的全局符号无关。

若 $y$ 不趋于 $y^\star$，则存在 $\delta>0$ 与一列 $t_n\to\infty$ 使 $\operatorname{dist}(y(t_n),y^\star)\ge\delta$；由推论 17.9a（内点版，$y(t_n)\in D$），在 $\varepsilon\le\varepsilon_D$ 的时段 $\dot{\mathcal L}\le-c_D\sqrt\varepsilon$，故

$$
\mathcal L(t)\le\mathcal L(0)-c_\delta\int_0^t\sqrt\varepsilon\,\mathbf 1_{\{\varepsilon\le\varepsilon_\delta\}}\,\mathrm ds\ \longrightarrow-\infty,
$$

与 $\mathcal L$ 在闭单纯形上有下界矛盾 ✓。故 $y\to y^\star$，速率由 $\frac{\mathrm d}{\mathrm dt}\varepsilon^{-1/2}=\frac12\Lambda(y(t))\to\frac12\Lambda(y^\star)$ 给出 ✓。$\square$

**注 17.9c（缺的那一步，精确写法）** 定理 17.9b 把"全局吸引"化归为"$\varepsilon(t)\to0$"。后者**未证**：它等价于"没有轨道能停在离开 $e_a$ 的区域"。缺的机制是：**在 $\varepsilon$ 不小时，什么力把 $\pi_a$ 推上去**。对 $|A|=3$，**原流是二维、图是一维**，P–B $+$ 指标定理 $+$ 17.9a（排除周期轨/环）原则上可走 13.9′ 的老路；对 $|A|\ge4$，图是 $(|A|-2)$ 维（原流仍是二维），P–B 失效，需要 Conley 指标或单调性——这是 M3 之后真正的开放项。**数学标志**：若存在一个 $\omega$-极限点满足 $\varepsilon^\star>0$ 且 $y^\star$ 是图上平衡点，则 (ii) 发生；目前没有任何理由排除它，也没有构造出来。

---

## 17.6 本文件**不**声称的内容

1. **一般 $\mu$ 的完整分类未完成**。缺的是"图流的平衡点稳定性"的封闭判据：由命题 17.3，平衡点由标量方程确定，但**稳定性**要做 $\partial\dot y$ 的雅可比在 $y^\star$ 处的符号分析，而那依赖 $w(K)$ 的导数。$|A|=3$ 时可以做完（一维，符号分析），$|A|\ge4$ 时没有。
2. **$\sigma$ 的作用**：命题 17.1 说 $\sigma$ 不影响 population 相图。**有限 $G$ 的采样噪声仍依赖 $\sigma$**（`proof/15` 的 $1/\sigma_q$ 权重），本文件不谈。
3. **数值复核**：闭式核对 $9.4\times10^{-8}$（注 17.2'）；$\sigma$-独立性 $3.5\times10^{-8}$；判据 vs ODE 极限 $38/38$（$|A|=3$，小样本，`r9_onehot_general.py`）。**$|A|=4..6$ 的判据对比未做**（一维图只有 $|A|=3$）。
4. **"吸引 $\Rightarrow$ 最优"** 在本族里由注 17.4'' 在对称情形成立；一般 $\mu$ 下**未证**（与 §13.5.3 的猜想 13.7‴′ 是同一个问题的不同侧面）。
