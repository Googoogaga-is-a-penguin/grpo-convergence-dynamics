# 14. 尺度–相关性安全锥：惯性恒等式、可读判据与随机几何测度界

> 本文件回答 `reviews/sage-a1.md` 的 Q5（**高价值**）与 `reviews/review-r2.md` 的 P1-4（把"非空开集"升级为"有 margin"）。
>
> **一句话**：符号律的二次型 $Q=(1-\frac1G)\mu^\top S\mu$ 里，$S=\frac12(D_\sigma M+MD_\sigma)$ **既不是相似也不是合同于** $M D_\sigma$；但一个 $\cosh/\sinh$ 的对角合同把它彻底对角化：$S\succeq0\iff M-D_tMD_t\succeq0$，其中 $t_q=\tanh(\xi_q-\bar\xi)$、$\xi_q=\tfrac12\log\sigma_q$、$\|D_t\|_\infty=\tau(\kappa)$。于是"尺度异质"被压缩成**一个标量** $\tau(\kappa)\in[0,1)$。这一条给出四个可读判据（谱、Gershgorin、$K=3$ 精确、单纯形上的余正定）与两个随机几何测度界。
>
> **与 sage 的差异**（逐条）：(a) 他的惯性恒等式与 $M-D_tMD_t$ 等价式**正确**（我们独立复核并用 2000 组随机 PSD Gram + 随机 $\sigma$ 检查惯性一致，0 例不符）；(b) 他的谱判据**需要** $M\succ0$（他隐含假设了），我们在 §14.2 补上并给出 $M$ 奇异时的替代；(c) 他的 $K=3$ 行列式公式写成了"$\det(M)-\sum_{\rm cyc}\cdots$"的形式，**量纲/符号都不对**，我们给出正确的三线性行列式；(d) 随机球面阈值：sage 的 $K\log K$ 与第二轮自制的 $K^2$ **都不是前沿**——标准矩阵集中（Vershynin HDP 4.6.1，正是 sage 引用的那条）直接给 $d\gtrsim K/c_0^2$，比两者都强（§14.6 第三轮重写；第二轮的 $d\ge885$ 是数值上空洞的自我设限，已删）。

---

## 14.0 设定

$K\ge2$、$M\in\mathbb S^K$ 半正定、$M_{qq}=1$（即 $M$ 是 $K$ 个单位向量的 Gram 矩阵；在本文的应用里 $M_{qr}=\langle v_q,v_r\rangle_{\pi^2}$、$M_{qq}=m_q\le1$，见注 14.0'）。$\sigma\in\mathbb R^K_{>0}$、$D_\sigma=\operatorname{diag}(\sigma)$、

$$
S:=\tfrac12\bigl(D_\sigma M+MD_\sigma\bigr)\in\mathbb S^K,\qquad Q(\mu):=\mu^\top S\mu=\sum_q\mu_q^2\sigma_q+\sum_{q\ne r}\mu_q\mu_r\frac{\sigma_q+\sigma_r}{2}M_{qr}.
$$

由 `proof/11` 引理 11.2，符号律的 progress 是 $\frac{\mathrm dJ}{\mathrm dH}=(1-\frac1G)Q(\mu)$，故"对一切 $\mu\in\Delta_K$ 有 $Q\ge0$"等价于"符号律在该 pool 上永不反向"。记 $\kappa:=\max_q\sigma_q/\min_q\sigma_q\ge1$。

**注 14.0'（$M_{qq}=1$ 的归一化）** 本文的 $m_q=\langle v_q,v_q\rangle_{\pi^2}=\sum_a\pi_a^2v_q(a)^2\le1$ 一般 $<1$。把 $v_q$ 换成 $\hat v_q:=v_q/\sqrt{m_q}$（$\pi^2$-单位）可令对角为 $1$，但尺度随之变成 $\sigma_qm_q$（因为 $\sigma_qM_{qr}=\sigma_q\sqrt{m_qm_r}\hat M_{qr}$，而 $\sigma_q\sqrt{m_qm_r}$ 不能写成 $\hat\sigma_q\hat M_{qr}$ 的形式，除非 $m_q$ 都相同）。因此本文的定理分两种陈述：对角为 $1$ 的干净版（下文），与一般对角 $D_m$ 的版本（注 14.3''：把 $\min_qm_q$ 提出即可）。

---

## 14.1 定理（惯性恒等式：把尺度异质压成一个标量）

**定理 14.1** 记 $\xi_q:=\frac12\log\sigma_q$、$\bar\xi:=\frac12\log\sqrt{\sigma_{\max}\sigma_{\min}}$、$t_q:=\tanh(\xi_q-\bar\xi)$、$D_t=\operatorname{diag}(t)$。则

1. $\displaystyle D_\sigma^{-1/2}SD_\sigma^{-1/2}=\bigl[\cosh(\xi_q-\xi_r)M_{qr}\bigr]_{q,r}$；
2. $\displaystyle D_\sigma^{-1/2}SD_\sigma^{-1/2}=D_{\cosh}MD_{\cosh}-D_{\sinh}MD_{\sinh}$，其中 $(D_{\cosh})_{qq}=\cosh(\xi_q-\bar\xi)$、$(D_{\sinh})_{qq}=\sinh(\xi_q-\bar\xi)$；
3. 从而（对角合同不改变惯性，Sylvester 惯性律）

$$
\boxed{\ S\succeq0\iff M-D_tMD_t\succeq0\ }\qquad\text{且}\qquad |t_q|\le\tau(\kappa):=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\ \ (\forall q).
$$

**证明**：(1) $(D_\sigma^{-1/2}SD_\sigma^{-1/2})_{qr}=\frac{1}{2}(\sigma_q^{-1/2}\sigma_qM_{qr}\sigma_r^{-1/2}+\sigma_q^{-1/2}M_{qr}\sigma_r\sigma_r^{-1/2})=\frac{\sigma_q+\sigma_r}{2\sqrt{\sigma_q\sigma_r}}M_{qr}=\cosh(\xi_q-\xi_r)M_{qr}$ ✓（用 $\frac{\sigma_q+\sigma_r}{2\sqrt{\sigma_q\sigma_r}}=\frac{e^{\xi_q-\xi_r}+e^{\xi_r-\xi_q}}{2}$）。

(2) 由 $\cosh(a-b)=\cosh a\cosh b-\sinh a\sinh b$，取 $a=\xi_q-\bar\xi$、$b=\xi_r-\bar\xi$，则 $\cosh(\xi_q-\xi_r)=\cosh a\cosh b-\sinh a\sinh b$，逐元素即得 ✓。

(3) $D_{\cosh}\succ0$（$\cosh>0$），故 $D_{\cosh}^{-1}\bigl(D_{\cosh}MD_{\cosh}-D_{\sinh}MD_{\sinh}\bigr)D_{\cosh}^{-1}=M-D_{\cosh}^{-1}D_{\sinh}MD_{\sinh}D_{\cosh}^{-1}=M-D_tMD_t$，是合同变换 ✓。$|t_q|$ 的最大值：$t_q=\frac{\sigma_q-c}{\sigma_q+c}$（$c=\sqrt{\sigma_{\max}\sigma_{\min}}$），它在 $[\sigma_{\min},\sigma_{\max}]$ 上单调，端点给出 $\frac{\sigma_{\max}-c}{\sigma_{\max}+c}=\frac{\sqrt{\sigma_{\max}}-\sqrt{\sigma_{\min}}}{\sqrt{\sigma_{\max}}+\sqrt{\sigma_{\min}}}=\tau(\kappa)$ ✓。$\square$

**注 14.1'（为什么这是"把问题解决掉"的那一步）** 原始困难是 $S$ 与 $M D_\sigma$ 既不相似也不同余：$D_\sigma M$ 的特征值可以是复数（例如 $K=2$、$M_{12}=1,\sigma=(1,4)$ 时 $D_\sigma M$ 有复特征值），而 $S$ 必须实对称。定理 14.1 把**尺度**（$\sigma$）与**几何**（$M$）彻底分离：尺度只通过 $t$ 进入，且 $t$ 的幅度由 $\kappa$ 单独控制。

**注 14.1''（数值复核）** `experiments/r2_checks.py` §D：2000 组随机 PSD Gram（单位对角，$K=2..5$，$\sigma$ 在 $10^{-1.5}$ 到 $10^{1.5}$ 之间对数均匀）上，$\operatorname{inertia}(S)$ 与 $\operatorname{inertia}(M-D_tMD_t)$ **0 例不符**。

---

## 14.2 推论（谱判据）

**推论 14.2** 若 $M\succ0$ 且

$$
\frac{\lambda_{\max}(M)}{\lambda_{\min}(M)}\ \le\ \Bigl(\frac{\sqrt\kappa+1}{\sqrt\kappa-1}\Bigr)^{2},
$$

则 $S\succeq0$，从而 $Q(\mu)\ge0$ 对一切 $\mu\in\mathbb R^K$（特别对 $\Delta_K$）。

**证明**：由定理 14.1(3)，只需 $M-D_tMD_t\succeq0$。对任意 $x$：$x^\top(M-D_tMD_t)x=\|z\|^2-\|M^{1/2}D_tM^{-1/2}z\|^2$（$z=M^{1/2}x$）$\ge\|z\|^2(1-\|M^{1/2}D_tM^{-1/2}\|_2^2)$。而

$$
\|M^{1/2}D_tM^{-1/2}\|_2\le\|M^{1/2}\|_2\,\|D_t\|_\infty\,\|M^{-1/2}\|_2=\sqrt{\frac{\lambda_{\max}}{\lambda_{\min}}}\,\tau(\kappa)\le1
$$

由假设 ✓。$\square$

**注 14.2'（$M$ 奇异时）** 若 $M$ 奇异（$K$ 个方向在 $\pi^2$ 度量下线性相关），$M^{-1/2}$ 不存在，推论 14.2 的证明失效。此时可用：(a) 把 $M$ 限制在其值域上（$M$ 的零空间方向给出 $x^\top Sx$ 的... 注意 $S$ 在 $M$ 的零空间上**不**为零：$x^\top Sx=\sigma$-加权的二次型，故零空间方向也可能有负曲率，需要单独检查）；(b) 或直接用推论 14.3 的扰动判据（不需要 $M\succ0$）。

---

## 14.3 推论（Gershgorin 型逐项判据）

**推论 14.3** 设 $M=I+E$（$E$ 对角为 $0$）。若

$$
\|E\|_2\ \le\ \frac{1-\tau(\kappa)^2}{1+\tau(\kappa)^2}\ =\ \frac{2\sqrt\kappa}{\kappa+1},
$$

则 $S\succeq0$。

**证明**：$M-D_tMD_t=(I-D_t^2)+(E-D_tED_t)$。第一项对角且 $\ge(1-\tau^2)I$；第二项 $\succeq-\|E-D_tED_t\|_2I\succeq-(1+\tau^2)\|E\|_2I$。故 $M-D_tMD_t\succeq\bigl[(1-\tau^2)-(1+\tau^2)\|E\|_2\bigr]I\succeq0$ ✓。$\square$

**注 14.3'（与 sage 的对应）** 这正是 sage 的 (ii)，**正确**，且我们补上了它的前提：$\|E\|$ 是 $K\times K$ 的算子范数，不需要 $\varepsilon$-网，也不需要 $M\succ0$。

**注 14.3''（一般对角 $D_m$ 的版本）** 若 $M=D_m+E$（$D_m=\operatorname{diag}(m_q)$、$E$ 对角为零），则 $D_m-D_tD_mD_t=\operatorname{diag}(m_q(1-t_q^2))\succeq\min_qm_q\,(1-\tau^2)I$，故条件变为

$$
\|E\|_2\ \le\ \frac{m_{\min}(1-\tau^2)}{1+\tau^2},\qquad m_{\min}=\min_qm_q .
$$

---

## 14.4 推论（$K=2$ 精确、$K=3$ 显式）

**推论 14.4**（$K=2$ 的充要条件） $K\ge2$ 时，$S$ 的任意 $2\times2$ 主子式 $\{q,r\}$ 半正定 $\iff$

$$
|M_{qr}|\ \le\ \frac{2\sqrt{\sigma_q\sigma_r}}{\sigma_q+\sigma_r}\qquad\Bigl(=\frac{2\sqrt{\kappa_{qr}}}{\kappa_{qr}+1},\ \kappa_{qr}=\frac{\max(\sigma_q,\sigma_r)}{\min(\sigma_q,\sigma_r)}\Bigr).
$$

特别地 $K=2$ 时 $S\succeq0$ 与该式**等价**（没有别的条件）。

**证明**：$2\times2$ 主子式为 $\begin{pmatrix}\sigma_q&b\\b&\sigma_r\end{pmatrix}$，$b=\frac{\sigma_q+\sigma_r}{2}M_{qr}$，其半正定 $\iff\sigma_q\sigma_r\ge b^2$ ✓。（也等价于 $\det(M-D_tMD_t)$ 的对应 $2\times2$ 子式：$\det=1-M_{qr}^2(1-t_qt_r)^2/((1-t_q^2)(1-t_r^2))$，与 §14.5 的恒等式一致。）

**推论 14.4'**（$K=3$ 的精确代数边界） $K=3$ 时（记 $a_q:=1-t_q^2\in(0,1]$、$b_{qr}:=M_{qr}(1-t_qt_r)$，$\tilde S:=M-D_tMD_t$）

$$
S\succeq0\iff \underbrace{a_qa_r\ \ge\ b_{qr}^2\ (\text{三对})}_{\text{三个 }2\times2\text{ 主子式}}\ \text{且}\ \underbrace{a_1a_2a_3+2b_{12}b_{23}b_{31}-a_1b_{23}^2-a_2b_{13}^2-a_3b_{12}^2\ \ge\ 0}_{\det\tilde S\ge0}.
$$

**证明**：$3\times3$ 实对称矩阵半正定 $\iff$ 所有主子式 $\ge0$（标准判据；$1\times1$ 的 $a_q>0$ 自动）。把 $\tilde S$ 的对角写成 $a_q$、非对角写成 $b_{qr}$，展开三阶行列式即得上式 ✓。$\square$

**注 14.4''（sage 的 $K=3$ 公式是**占位式**，不是可核对的闭式）** sage 写的是
$\det(S)=\sigma_1\sigma_2\sigma_3\bigl[\det(M)-\sum_{\rm cyc}\sigma_1\frac{(\sigma_2-\sigma_3)^2}{4\sigma_2\sigma_3}\bigl(M_{23}^2-M_{12}M_{13}\text{-型显式二次式}\bigr)\bigr]$。
他自己标注了"型显式二次式"，即**没有给出确定的式子**；因此它既不能被核对也不能被引用。可以核对的只有两点：(i) 在 $\sigma_1=\sigma_2=\sigma_3=\sigma$ 时它退化为 $\sigma^3\det M$，与真值 $\det(\sigma M)=\sigma^3\det M$ 一致 ✓；(ii) 它的"修正项"结构 $(\Delta\sigma)^2\cdot\sigma\cdot M^2$ 在量纲上与非对角修正相容。**本文用推论 14.4' 的显式三线性行列式**（可以逐项核对），或者用 $\det\tilde S=\det(M)\prod_q(1-\lambda_q^2)$（$M\succ0$ 时，$\lambda_q$ 是 $M^{1/2}D_tM^{-1/2}$ 的特征值）。**不要在论文里引用占位式。**

---

## 14.5 推论（单纯形上只需余正定 —— 更紧的逐项条件）

**推论 14.5** 记 $\nu:=\max_{q\ne r}(-M_{qr})_+$。若

$$
\nu\ \le\ \frac{1}{(K-1)\kappa},
$$

则 $Q(\mu)\ge0$ 对一切 $\mu\in\Delta_K$（即使 $S$ 有负特征值）。特别地，此时符号律在该 pool 上对所有 $\mu$ 都不反向。

**证明**：$\mu\ge0$ 且 $\sum_q\mu_q=1$。由 $M_{qr}\ge-\nu$ 与 $\frac{\sigma_q+\sigma_r}{2}\le\sigma_{\max}$：

$$
Q(\mu)\ \ge\ \sigma_{\min}\sum_q\mu_q^2-\sigma_{\max}\nu\sum_{q\ne r}\mu_q\mu_r =\sigma_{\min}\sum_q\mu_q^2-\sigma_{\max}\nu\Bigl(1-\sum_q\mu_q^2\Bigr) =\bigl(\sigma_{\min}+\sigma_{\max}\nu\bigr)\sum_q\mu_q^2-\sigma_{\max}\nu .
$$

又 $\sum_q\mu_q^2\ge\frac1K$（Cauchy–Schwarz），故

$$
Q(\mu)\ \ge\ \frac{\sigma_{\min}+\sigma_{\max}\nu}{K}-\sigma_{\max}\nu=\frac{\sigma_{\min}}{K}-\sigma_{\max}\nu\frac{K-1}{K}\ \ge\ 0 \iff \nu\le\frac{\sigma_{\min}}{\sigma_{\max}(K-1)}=\frac{1}{(K-1)\kappa}.\ \square
$$

**注 14.5'（为什么这比 $S\succeq0$ 更紧、以及 sage 的对应）** $S\succeq0$ 要求所有的 $x\in\mathbb R^K$，而 $\Delta_K$ 只是正象限的一个紧子集；余正定（copositive）判据丢掉的是"正负混合"的方向。sage 的 (ii) 里第二条正是这个条件，**正确**。它在随机几何下给出比谱判据好得多的维数阈值（§14.6）。

**注 14.5''（$\mu\in\Delta_K$ 之外）** 若 $\mu$ 只有非负性而无归一化（例如未归一化的 prompt 权重），结论不变（$\mu\to\mu/\sum\mu$ 不改变 $Q$ 的符号）。

---

## 14.6 随机球面几何：$Q<0$ 的指数小概率界（第三轮重写）

设 $d\ge2$、$v_q\stackrel{\mathrm{iid}}{\sim}\mathrm{Unif}(\mathbb S^{d-1})$、$M=(\langle v_q,v_r\rangle)$（故 $M_{qq}=1$）、$\sigma_q\in[1,\kappa_0]$。

> **第三轮换了工具**。第二轮的定理 14.7/14.8 走"逐对 Chernoff $+$ $\frac14$-网 $+$ 并集"，得到 $d\gtrsim K^2$，并在 $K=5,\kappa_0=2,\delta=0.05$ 时要求 $d\ge885$——而数值上 $d\approx20$ 已经足够（下面的 §I）。**这不是"如实记录差距"，而是没有用标准工具**：$K$ 个随机单位向量的 Gram 矩阵的谱偏离由矩阵集中不等式直接控制，维数阈值是 $K$，不是 $K^2$。审查（`reviews/review-r3.md` §2.2）指出这一点，成立；sage 的 $K\log K$ 也不是前沿。第三轮把小节改成一条标准矩阵集中的**引用 $+$ 一步推论**，并明确常数不是本文的贡献。

**定理 14.7**（矩阵集中版；$d\gtrsim K/c_0^2$ 即可） 设 $V\in\mathbb R^{d\times K}$ 的列是 $v_q$、$M=V^\top V$。则对任意 $t\ge0$，

$$
\Pr\bigl(\|M-I\|_2>\sqrt{K/d}+t\bigr)\ \le\ 2K\,e^{-dt^2/2},
$$

（Vershynin, *High-Dimensional Probability*, 定理 4.6.1；等价地 $\mathbb E\|M-I\|_2\lesssim\sqrt{K/d}$）。因此由推论 14.3（Gershgorin 型、**不需要** $M\succ0$），若

$$
\sqrt{K/d}+t\ \le\ c_0:=\frac{2\sqrt{\kappa_0}}{\kappa_0+1},
$$

则 $S\succeq0$（从而 $Q(\mu)\ge0$ 对一切 $\mu$）以概率 $\ge1-2Ke^{-dt^2/2}$。取 $t=c_0/2$ 得

$$
d\ \ge\ \max\Bigl(\frac{4K}{c_0^2},\ \frac{8\log(2K/\delta)}{c_0^2}\Bigr)\quad\Longrightarrow\quad \Pr\bigl(S\not\succeq0\bigr)\le2K\,e^{-dc_0^2/8}\le\delta .
$$

**证明**：定理 4.6.1 的陈述是 $\Pr(\|M-I\|_2\ge\max(\delta,\delta^2)) \le 2K\exp(-d\delta^2/2)$（$\delta=\sqrt{K/d}+t\in[0,1]$）；由于 $\delta\le1$ 时 $\max(\delta,\delta^2)=\delta$，得到上面的尾界。取 $t=c_0/2$，则 $d\ge4K/c_0^2$ 给出 $\sqrt{K/d}\le c_0/2$，故 $\delta=\sqrt{K/d}+t\le c_0\le1$（$c_0=2\sqrt{\kappa_0}/(\kappa_0+1)\le1$，等号在 $\kappa_0=1$），于是 $\max(\delta,\delta^2)=\delta$ 合法、且 $\|M-I\|_2\le c_0$ 推出推论 14.3 的 Gershgorin 条件。概率为 $2Ke^{-dc_0^2/8}$，再要求它 $\le\delta$ 得第二个阈值。$\square$

**注 14.6′（第四轮修正：第三轮丢了一个 $K$，而且 $\max(\delta,\delta^2)$ 的理由不对）**（`review-r4.md` §2.8）
1. **$K$ 因子**：HDP 4.6.1 的尾界带 $2K$（$K=\dim M=$ prompt 数），不是 $2$。所以正确结论是 $\Pr\le2Ke^{-dc_0^2/8}$，第三轮写的 $2e^{-dc_0^2/8}$ 强了 $K$ 倍。这不改渐近（仍是 $K/c_0^2$），但正是上一轮批评的"少一个 $\log$"那类问题：**阈值必须多一项** $8\log(2K/\delta)/c_0^2$。$K=5$、$\kappa_0=2$、$\delta=0.05$ 时 $4K/c_0^2=22.5$ 而 $8\log(2K/\delta)/c_0^2=47.7$（`experiments/r4_checks.py` §H）。
2. **$\max(\delta,\delta^2)=\delta$ 的理由**：第三轮写"$t\le2$ 时 $\delta^2\le\delta$"，那不是要点。要点是 $t=c_0/2$ 与 $d\ge4K/c_0^2$ 一起给出 $\delta=\sqrt{K/d}+t\le c_0/2+c_0/2=c_0\le1$。



**注 14.7'（数值：阈值确实是 $d\approx K/c_0^2$）** `experiments/r3_checks.py` §I（$v_q$ 均匀、幂迭代求 $\|M-I\|_2$、每个 $d$ 取 300 次）：

| $K$ | $d=10$ | $d=12$ | $d=20$ | $d=40$ | 阈值 $c_0$ |
|---|---|---|---|---|---|
| 5 | $0.966$（90\% $1.336$） | $0.847$（$1.181$） | $0.666$（$0.873$） | $0.475$（$0.633$） | $0.943$（$\kappa_0=2$） |
| 10 | $1.884$（$2.358$） | $1.691$（$2.147$） | $1.248$（$1.594$） | $0.860$（$1.093$） | $0.943$ |

（表中为 $\|M-I\|_2$ 的中位数与 90\% 分位。）$K=5$ 时 $d=20$ 的 90\% 分位 $0.873<0.943$，即 $d\approx20$ 已够；第二轮的显示条件 $d\ge885$ 在同一处虚高 40 倍。$K=10$ 时中位数在 $d=40$ 仍略高于阈值，符合 $\|M-I\|\approx\sqrt{K/d}$ 的 $\sqrt K$ 标度（$d\approx K/c_0^2\approx11$ 只是渐近阶，前置常数是 $4$）。

**注 14.7''（这一节现在值多少）** 定量内容只有 $\Pr(Q<0)\le 2Ke^{-dc_0^2/8}$ 一句（阈值 $d\ge\max(4K/c_0^2,8\log(2K/\delta)/c_0^2)$）。它**不是**本文的贡献（Vershynin 的定理加上推论 14.3 一行），也不声称是 $K\log K$ 或更优。第二轮把"我们只证到 $K^2$"当成诚实的自我设限，实际上是把一个已知的标准工具换成了自制的网估计；本轮改回标准工具。

## 14.7 与符号律拼接：margin 的形式

把 §14 的判据翻译回 `proof/11` 的语言：

**(S1) 安全侧（有 margin）**：若推论 14.5 的条件成立，则 $\frac{\mathrm dJ}{\mathrm dH}\ge(1-\frac1G)\bigl[\frac{\sigma_{\min}}{K}-\sigma_{\max}\nu\frac{K-1}{K}\bigr]=:\gamma>0$ 对一切 $\mu$；这是**正的 margin**（不是"非负"）。

**(S2) 危险侧的定量（第三轮修正：第二轮的 margin 数字错了 3 倍）** 定理 11.3 的实例给出 $Q=-\frac{29}{100}(1-\frac1G)$。由推论 14.4（$K=2$ 精确判据）可以读出它"离安全边界多远"，但**必须统一归一化**：

- 本文的 $M_{qr}=\langle v_q,v_r\rangle_{\pi^2}$ 有对角 $M_{qq}=\frac13$、非对角 $M_{qr}=-\frac16$（$\pi$ 均匀、$|A|=3$）。推论 14.4 的判据是 $|M_{qr}|\le\frac{2\sqrt{\sigma_q\sigma_r}}{\sigma_q+\sigma_r}\cdot M_{qq}$，即阈值 $\frac13$（$(\sigma_1,\sigma_2)=(3,3)$）与 $\frac13\cdot\frac{2\sqrt{90}}{33}=0.191653$（$(\sigma_1,\sigma_3)=(3,30)$）。于是 $|M_{qr}|=\frac16=0.166667$ 对两个阈值之比是 $0.5$ 与 $0.8696$。
- 若改用归一化 $\hat M_{qr}=M_{qr}/\sqrt{M_{qq}M_{rr}}$（对角 $1$），则 $|\hat M_{qr}|=\frac12$，阈值是 $1$ 与 $0.574960$，比值同样是 $0.5$ 与 $0.8696$。

**第二轮写的是「$|M_{qr}|=1/6$ 而阈值是 $1$ 与 $0.575$」，把两种归一化混用了**（拿未归一化的 $1/6$ 比归一化的阈值），于是把 margin 说成 $3.4$ 倍；真实 margin 是 $2$ 倍（$(3,3)$ 对）与 $1.15$ 倍（$(3,30)$ 两对）。三个 $2\times2$ 主子式仍全正（精确值 $\frac34,\frac{39}{16},\frac{39}{16}$，`r3_checks.py` §G），负性仍**只能**来自 $\det S=-\frac{243}{16}<0$——这一点不变，但"离边界很远"的说法必须撤回：$(3,30)$ 那两对离边界只有 $13\%$。

**(S3) 与 8.5aj 的 $\delta_{\rm hull}$ 的关系**：$\delta_{\rm hull}=\operatorname{dist}(0,\operatorname{conv}\{v_q\})$ 度量的是**零 drift** 的距离（$\mathbb E[g]=0$），而 §14 的 $\kappa$ 度量的是**符号反转**的距离（$Q<0$）。二者是不同的 margin：$\delta_{\rm hull}=0$（例如 §13.6.1 的 $120^\circ$ 实例，$\sum_qv_q=0$）时 $Q$ 可以在 $\mu$ 的开集上 $<0$，也可以 $\equiv0$（$\mu$ 均匀）；反过来 $\kappa=1$（等尺度）时 $\delta_{\rm hull}$ 可以任意小（$K=2$ 对径）而 $Q\ge0$ 恒成立。**因此"负集 margin"有两个正交的方向：尺度异质（$\kappa$）与方向平衡（$\delta_{\rm hull}$）**，任何一个单独都不能保证安全，这和 `proof/11` 定理 11.3(i)(ii) 的结论一致。

---

## 14.8 本文件**不**声称的内容

1. **不声称惯性恒等式是新的。** 它是一行 $\cosh$ 代数；在矩阵分析里属于"对角缩放 + 双曲参数化"的常见技巧。本文的贡献是把它接到符号律上并给出四个可读判据。
2. **随机球面的维数阈值只是 $d\gtrsim K/c_0^2$**（注 14.7''），且这一条是标准矩阵集中的推论，不是本文的贡献；不声称更优的 $K$ 常数。
3. **不声称这些判据是"典型 pool"的刻画**：它们都是**充分**条件，且只在 $M$ 的谱/逐项接近单位阵时有效。真正的"典型性"需要 $Q$ 在 $\Delta_K$ 上的直接集中不等式，本文没做。
4. **推论 14.2 需要 $M\succ0$**（注 14.2'）；$M$ 奇异时只能用推论 14.3 / 14.5。
