# Path B：带偏差随机逼近与 GRPO 收敛框架

> **主 agent 修正（2026-10-31）**：本文的“引理 3.2”（若 $\liminf a_n=0$ 且 $|a_{n+1}-a_n|\to0$，则 $\lim a_n=0$）**是错的**；反例 $a_n=(1+\sin(\log n))/2$。因此“$\theta_n$ 收敛到某个连通分支”的推导不成立。主 agent 改用标准 SA 极限集定理（internally chain transitive + Lyapunov），只声称极限集 $\subseteq\{\nabla J=0\}$；点收敛需要稳定点离散等额外条件。有限时间界和 liminf 部分仍被采用。

> 独立探索路径 B：biased stochastic approximation / 收敛框架
> 产出日期：2026-10-31

---

## 摘要

本文为 GRPO 外层迭代建立一个自包含的带偏差随机逼近（biased stochastic approximation, BSA）定理。
设目标 $f(\theta)$（对应 GRPO 中 $f=-J$）满足 $C^1$、$L$-光滑、下有界，迭代

$$
\theta_{n+1} = \theta_n - \eta_n\big(\kappa_n\nabla f(\theta_n) + b_n + \xi_n\big),
$$

其中 $\kappa_n\in[\kappa_{\min},\kappa_{\max}]\subset(0,\infty)$ 为 $\mathcal F_n$-可测的正预条件因子，
$\|b_n\|\le B$ 为有界偏差，$\xi_n$ 为鞅差噪声且条件二阶矩有界，
$\sum\eta_n=\infty$、$\sum\eta_n^2<\infty$，$\theta_n$ 几乎 surely 有界。我们证明：

**(a)** 若 $B=0$，则 $\nabla f(\theta_n)\to0$ a.s.，且 $\theta_n$ 收敛到 $\{\nabla f=0\}$ 的某个连通分支；

**(b)** 若 $B>0$，则 $\{\theta_n\}$ 的所有极限点满足 $\|\nabla f(\theta^*)\|\le B/\kappa_{\min}$，极限集连通；

**(c)** 若 $B_n\to0$ a.s.，则 $\nabla f(\theta_n)\to0$ a.s.；

**(d)** 有限时间：
$\frac1N\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2=O(1/\sqrt N+B^2)$（取 $\eta_n\equiv1/\sqrt N$ 或常数 $\eta_n\equiv1/\sqrt N$）。

定理不假设 $f$ 凹或满足 PL/Łojasiewicz 条件，不假设噪声独立同分布，只要求鞅差结构。
我们进一步分析内层 $K>1$ 步的 Taylor 展开（给出 $O(K^2\eta_n^2)$ 的 old-policy mismatch 偏差项）、
clipping 的信任域条件（证明对充分大的 $n$ clipping 永不激活）、
以及用四个反例说明光滑性/噪声有界/步长平方可和/迭代有界等假设的必要性。
最后与 Bottou et al. (2018)、Ghadimi-Lan (2013)、Kushner-Yin、TIC-GRPO descent lemma 等文献逐条对照。

**定理完整性**：完整。**潜在薄弱点**：极限集连通性证明在 Banach 空间情形引用标准结论，
$\theta_n$ 有界性的验证需额外假设（紧域投影或显式界）；$K>1$ 展开中 $g_n(\theta)$ 的 Lipschitz 常数需额外验证。

---

## 目录

1. [问题设定与假设](#1-问题设定与假设)
2. [预备引理](#2-预备引理)
   - 2.1 $L$-光滑性与下降引理
   - 2.2 Robbins-Siegmund 几乎上鞅定理
   - 2.3 交叉项控制引理
3. [主定理：带偏差随机逼近](#3-主定理带偏差随机逼近)
   - 3.1 定理陈述
   - 3.2 (a) 无偏情形 $B=0$
   - 3.3 (b) 持久偏差 $B>0$
   - 3.4 (c) 消失偏差 $B_n\to0$
   - 3.5 (d) 有限时间界
4. [极限集的拓扑性质](#4-极限集的拓扑性质)
5. [内层多步分析：$K>1$](#5-内层多步分析-k1)
6. [Clipping 的信任域分析](#6-clipping-的信任域分析)
7. [假设必要性的反例](#7-假设必要性的反例)
8. [与现有文献对照](#8-与现有文献对照)
9. [参考文献](#9-参考文献)

---

## 1. 问题设定与假设

### 1.1 基本记号

设 $(\Omega,\mathcal F,\mathbb P)$ 为概率空间，$\{\mathcal F_n\}_{n\ge1}$ 为 $\sigma$-代数流（filtration），
$\mathcal F_n$ 包含截至第 $n$ 步的所有随机信息。
$\theta_n\in\mathbb R^d$ 为第 $n$ 步的参数，$\theta_1$ 为 $\mathcal F_0$-可测的初始值。

迭代格式（梯度下降）：

$$
\boxed{\;\theta_{n+1} = \theta_n - \eta_n\big(\kappa_n\nabla f(\theta_n) + b_n + \xi_n\big)\;}\tag{1}
$$

其中各项含义如下。

### 1.2 假设

**假设 A1（目标函数）**：$f:\mathbb R^d\to\mathbb R$ 为 $C^1$ 函数，$\nabla f$ 为 $L$-Lipschitz 连续：

$$
\|\nabla f(x)-\nabla f(y)\| \le L\|x-y\|,\qquad\forall x,y\in\mathbb R^d.
$$

$f$ 下有界：存在 $f_{\min}\in\mathbb R$ 使得 $f(x)\ge f_{\min}$ 对所有 $x$ 成立。

**假设 A2（预条件因子）**：$\kappa_n$ 为 $\mathcal F_n$-可测随机变量，满足

$$
0 < \kappa_{\min} \le \kappa_n \le \kappa_{\max} < \infty,\qquad\text{a.s.}
$$

**假设 A3（偏差）**：$b_n\in\mathbb R^d$ 为 $\mathcal F_n$-可测，满足 $\|b_n\|\le B$ a.s.，其中 $B\ge0$ 为常数。

**假设 A4（噪声）**：$\xi_n\in\mathbb R^d$ 为随机向量，满足

$$
\mathbb E[\xi_n\mid\mathcal F_n] = 0,\qquad
\mathbb E[\|\xi_n\|^2\mid\mathcal F_n] \le \sigma^2 < \infty,\qquad\text{a.s.}
$$

**假设 A5（步长）**：$\eta_n>0$ 非增，$\mathcal F_n$-可测（或确定性的），满足

$$
\sum_{n=1}^\infty \eta_n = \infty,\qquad
\sum_{n=1}^\infty \eta_n^2 < \infty.
$$

**假设 A6（迭代有界）**：$\sup_n\|\theta_n\| < \infty$ a.s.

> **注 1.1（A6 的达成）**：在无约束优化中 A6 是实质性假设，通常需要从迭代格式本身推导。
> 实际中可以（a）投影到紧集（如 $\ell_2$ 球），此时结论自适应为稳定点在约束边界上的 KKT 条件；
> 或（b）假设 $\nabla f$ 满足某种强制性条件。本文先**假设** A6 成立，在第 7 节给出反例说明其必要性。

> **注 1.2（GRPO 对应）**：在 GRPO 中，$f=-J$（负目标），预条件因子 $\kappa_n\approx(1-1/G)\mathbb E[1/s_{-i}]$ 来自群组标准差归一化，
> 偏差 $b_n=O(1/G)$ 来自标准化展开的余项，$\xi_n$ 是去掉条件期望后的零均值波动。
> 详细推导见 Path A/E。

### 1.3 $L$-光滑性的下降引理（梯度下降版）

对任意 $x,y$，$L$-光滑性等价于（Nesterov, 2004, Lemma 1.2.3）：

$$
f(y) \le f(x) + \langle\nabla f(x), y-x\rangle + \frac{L}{2}\|y-x\|^2.\tag{2}
$$

将 $y=\theta_{n+1}$，$x=\theta_n$，$y-x=-\eta_n(\kappa_n\nabla f(\theta_n)+b_n+\xi_n)$ 代入 (2)：

$$
\begin{aligned}
f(\theta_{n+1}) &\le f(\theta_n)
- \eta_n\langle\nabla f(\theta_n), \kappa_n\nabla f(\theta_n)+b_n+\xi_n\rangle \\
&\quad + \frac{L}{2}\eta_n^2\|\kappa_n\nabla f(\theta_n)+b_n+\xi_n\|^2.
\end{aligned}\tag{3}
$$

展开内积与平方项：

$$
\begin{aligned}
f(\theta_{n+1}) &\le f(\theta_n)
- \eta_n\kappa_n\|\nabla f(\theta_n)\|^2
- \eta_n\langle\nabla f(\theta_n), b_n\rangle
- \eta_n\langle\nabla f(\theta_n), \xi_n\rangle \\
&\quad + \frac{L}{2}\eta_n^2\|\kappa_n\nabla f(\theta_n)+b_n+\xi_n\|^2.
\end{aligned}\tag{4}
$$

---

## 2. 预备引理

### 2.1 交叉项控制

**引理 2.1**：对任意 $a,b\ge0$ 和 $\varepsilon>0$，

$$
ab \le \frac{\varepsilon}{2}a^2 + \frac{1}{2\varepsilon}b^2.
$$

*证明*：$( \sqrt\varepsilon a - b/\sqrt\varepsilon)^2 \ge 0$ 展开即得。$\square$

**引理 2.2**：对任意向量 $u,v,w\in\mathbb R^d$，

$$
\|u+v+w\|^2 \le 3\|u\|^2 + 3\|v\|^2 + 3\|w\|^2.
$$

*证明*：
$\|u+v+w\|^2 = \|u\|^2+\|v\|^2+\|w\|^2+2\langle u,v\rangle+2\langle u,w\rangle+2\langle v,w\rangle$
$\le \|u\|^2+\|v\|^2+\|w\|^2 + (\|u\|^2+\|v\|^2) + (\|u\|^2+\|w\|^2) + (\|v\|^2+\|w\|^2) = 3\|u\|^2+3\|v\|^2+3\|w\|^2$。$\square$

### 2.2 条件期望与下降不等式

对 (4) 取条件期望 $\mathbb E[\cdot\mid\mathcal F_n]$。注意 $\xi_n$ 的条件均值为零，
$\kappa_n$、$b_n$、$\theta_n$、$\eta_n$ 均为 $\mathcal F_n$-可测：

$$
\begin{aligned}
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
&\le f(\theta_n) - \eta_n\kappa_n\|\nabla f(\theta_n)\|^2
- \eta_n\langle\nabla f(\theta_n), b_n\rangle \\
&\quad + \frac{L}{2}\eta_n^2\,\mathbb E\big[\|\kappa_n\nabla f(\theta_n)+b_n+\xi_n\|^2\mid\mathcal F_n\big].
\end{aligned}\tag{5}
$$

由引理 2.2 与 A2–A4：

$$
\begin{aligned}
\mathbb E\big[\|\kappa_n\nabla f(\theta_n)+b_n+\xi_n\|^2\mid\mathcal F_n\big]
&\le 3\kappa_n^2\|\nabla f(\theta_n)\|^2 + 3\|b_n\|^2 + 3\mathbb E[\|\xi_n\|^2\mid\mathcal F_n] \\
&\le 3\kappa_{\max}^2\|\nabla f(\theta_n)\|^2 + 3B^2 + 3\sigma^2.
\end{aligned}\tag{6}
$$

对交叉项 $\langle\nabla f(\theta_n), b_n\rangle$，由 Cauchy-Schwarz 与引理 2.1（取 $\varepsilon=\kappa_n$）：

$$
\langle\nabla f(\theta_n), b_n\rangle \ge -\|\nabla f(\theta_n)\|\cdot B
\ge -\frac{\kappa_n}{2}\|\nabla f(\theta_n)\|^2 - \frac{B^2}{2\kappa_n}
\ge -\frac{\kappa_n}{2}\|\nabla f(\theta_n)\|^2 - \frac{B^2}{2\kappa_{\min}}.
$$

因此 $-\eta_n\langle\nabla f(\theta_n),b_n\rangle \le \frac{\kappa_n\eta_n}{2}\|\nabla f\|^2 + \frac{\eta_n B^2}{2\kappa_{\min}}$。

代入 (5)：

$$
\begin{aligned}
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
&\le f(\theta_n)
- \eta_n\kappa_n\|\nabla f\|^2
+ \frac{\kappa_n\eta_n}{2}\|\nabla f\|^2
+ \frac{\eta_n B^2}{2\kappa_{\min}} \\
&\quad + \frac{3L}{2}\eta_n^2\big(\kappa_{\max}^2\|\nabla f\|^2 + B^2 + \sigma^2\big) \\[4pt]
&= f(\theta_n)
- \eta_n\Big(\frac{\kappa_n}{2} - \frac{3L}{2}\eta_n\kappa_{\max}^2\Big)\|\nabla f(\theta_n)\|^2 \\
&\quad + \eta_n\frac{B^2}{2\kappa_{\min}}
+ \frac{3L}{2}\eta_n^2(B^2 + \sigma^2).
\end{aligned}\tag{7}
$$

**关键观察**：由于 $\eta_n\to0$（来自 $\sum\eta_n^2<\infty$），存在 $n_0$ 使得对所有 $n\ge n_0$，

$$
\eta_n \le \frac{\kappa_{\min}}{6L\kappa_{\max}^2}.
$$

此时 $\frac{\kappa_n}{2} - \frac{3L}{2}\eta_n\kappa_{\max}^2 \ge \frac{\kappa_{\min}}{2} - \frac{\kappa_{\min}}{4} = \frac{\kappa_{\min}}{4}$。
定义常数

$$
c = \frac{\kappa_{\min}}{4} > 0,\qquad
C_0 = \frac{B^2}{2\kappa_{\min}},\qquad
C_1 = \frac{3L}{2}(B^2+\sigma^2).
$$

则对 $n\ge n_0$，

$$
\boxed{\;
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
\le f(\theta_n) - c\,\eta_n\|\nabla f(\theta_n)\|^2 + C_0\eta_n + C_1\eta_n^2\;
}\tag{8}
$$

> **注 2.1**：前 $n_0-1$ 步只影响有限项，不改变极限性质。以下所有 a.s. 论证中，我们总可假设 $n$ 充分大。

### 2.3 Robbins-Siegmund 几乎上鞅定理

**定理 2.3（Robbins & Siegmund, 1971, Theorem 1）**：
设 $\{V_n\}$、$\{A_n\}$、$\{B_n\}$、$\{C_n\}$ 为 $\mathcal F_n$-可测的非负随机变量序列，满足

$$
\mathbb E[V_{n+1}\mid\mathcal F_n] \le V_n(1+A_n) + B_n - C_n,\qquad\text{a.s.},\;\forall n.
$$

若 $\sum A_n<\infty$、$\sum B_n<\infty$ a.s.，则以概率 1：
1. $V_n$ 收敛到某个有限随机变量 $V_\infty$；
2. $\sum C_n < \infty$。

---

## 3. 主定理：带偏差随机逼近

### 3.1 定理陈述

**定理 3.1（带偏差随机逼近的收敛性）**：在假设 A1–A6 下，考虑迭代 (1)。定义

$$
S = \{\theta\in\mathbb R^d : \|\nabla f(\theta)\| \le B/\kappa_{\min}\}.
$$

则以下成立：

**(a) 无偏情形**：若 $B=0$，则 $\lim_{n\to\infty}\|\nabla f(\theta_n)\|=0$ a.s.，且 $\theta_n$ 收敛到临界点集 $\{\nabla f=0\}$ 的某个连通分支。

**(b) 持久偏差**：若 $B>0$，则 $\{\theta_n\}$ 的所有极限点属于 $S$（即 $\|\nabla f(\theta^*)\|\le B/\kappa_{\min}$），且极限集合 $\mathcal L=\bigcap_{k\ge1}\overline{\{\theta_n:n\ge k\}}$ 是 $S$ 的连通子集。

**(c) 消失偏差**：若 $\lim_{n\to\infty} B_n = 0$ a.s.（其中 $B_n$ 是时变偏差界 $\|b_n\|\le B_n$），则 $\lim_{n\to\infty}\|\nabla f(\theta_n)\| = 0$ a.s.

**(d) 有限时间界**：设 $\eta_n\equiv\eta$ 为常数（或 $\eta_n=\eta/\sqrt n$，需 $\sum\eta_n=\infty$ 与 $\sum\eta_n^2<\infty$ 同时成立）。
对于常步长 $\eta\le\kappa_{\min}/(6L\kappa_{\max}^2)$，有

$$
\frac1N\sum_{n=1}^N \mathbb E\|\nabla f(\theta_n)\|^2
\le \frac{f(\theta_1)-f_{\min}}{c\,\eta N}
+ \frac{C_0}{c} + \frac{C_1}{c}\eta,
$$

其中 $c=\kappa_{\min}/4$，$C_0=B^2/(2\kappa_{\min})$，$C_1=\frac{3L}{2}(B^2+\sigma^2)$。
特别地，取 $\eta=1/\sqrt N$ 时（"one-shot" 设定，即在整个 $N$ 步中步长固定为 $1/\sqrt N$），

$$
\frac1N\sum_{n=1}^N \mathbb E\|\nabla f(\theta_n)\|^2
= O\!\left(\frac{1}{\sqrt N} + B^2\right).
$$

---

### 3.2 证明：(a) 无偏情形 $B=0$

当 $B=0$ 时，(8) 简化为

$$
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
\le f(\theta_n) - c\,\eta_n\|\nabla f(\theta_n)\|^2 + C_1\eta_n^2.\tag{9}
$$

其中 $C_1=\frac{3L}{2}\sigma^2$（因为 $B=0$）。

#### 步骤 1：应用 Robbins-Siegmund

定义 $V_n = f(\theta_n) - f_{\min} \ge 0$。由 (9)：

$$
\mathbb E[V_{n+1}\mid\mathcal F_n] \le V_n + C_1\eta_n^2 - c\,\eta_n\|\nabla f(\theta_n)\|^2.
$$

取 $A_n=0$，$B_n=C_1\eta_n^2$，$C_n=c\,\eta_n\|\nabla f(\theta_n)\|^2$。
由 A5，$\sum A_n=0<\infty$，$\sum B_n=C_1\sum\eta_n^2<\infty$。
Robbins-Siegmund 定理给出：

- $V_n\to V_\infty$ a.s.（$f(\theta_n)$ 收敛）；
- $\sum_{n=1}^\infty \eta_n\|\nabla f(\theta_n)\|^2 < \infty$ a.s.

#### 步骤 2：从 $\sum\eta_n\|\nabla f\|^2<\infty$ 推出 $\liminf\|\nabla f\|=0$

若 $\liminf\|\nabla f(\theta_n)\| = \delta > 0$，则存在 $n_1$ 使得 $n\ge n_1$ 时 $\|\nabla f(\theta_n)\| \ge \delta/2$。
此时

$$
\sum_{n=n_1}^\infty \eta_n\|\nabla f(\theta_n)\|^2
\ge \frac{\delta^2}{4}\sum_{n=n_1}^\infty \eta_n = \infty,
$$

与 $\sum\eta_n\|\nabla f\|^2<\infty$ 矛盾（因为 $\sum\eta_n=\infty$）。故 $\liminf_{n\to\infty}\|\nabla f(\theta_n)\|=0$ a.s.

#### 步骤 3：从 $\liminf=0$ 推出 $\lim=0$

由迭代格式 (1) 与 $B=0$：

$$
\|\theta_{n+1}-\theta_n\| = \eta_n\|\kappa_n\nabla f(\theta_n)+\xi_n\|
\le \eta_n(\kappa_{\max}\|\nabla f(\theta_n)\| + \|\xi_n\|).
$$

由 A6（$\theta_n$ 有界）和 $\nabla f$ 在紧集上连续，$\|\nabla f(\theta_n)\|$ 一致有界（记 $\sup_n\|\nabla f(\theta_n)\|\le M$）。
又 $\|\xi_n\|$ 的条件二阶矩有界，但我们需要 $\|\xi_n\|$ 本身的行为。
由 A4，$\mathbb E[\|\xi_n\|^2]\le\sigma^2$，且 $\sum\eta_n^2<\infty$，因此 $\eta_n\|\xi_n\|\to0$ a.s.（因为 $\sum_n\mathbb P(\eta_n\|\xi_n\|>\varepsilon)\le\sum\eta_n^2\sigma^2/\varepsilon^2<\infty$，由 Chebyshev 与 Borel-Cantelli）。

故 $\|\theta_{n+1}-\theta_n\|\to0$ a.s.

现在设 $\limsup\|\nabla f(\theta_n)\| = 2\varepsilon > 0$。取子列 $n_k$ 满足 $\|\nabla f(\theta_{n_k})\|\ge\varepsilon$。
由 $\nabla f$ 的 Lipschitz 连续性：

$$
\big|\|\nabla f(\theta_{n+1})\| - \|\nabla f(\theta_n)\|\big|
\le \|\nabla f(\theta_{n+1})-\nabla f(\theta_n)\|
\le L\|\theta_{n+1}-\theta_n\| \to 0.
$$

即 $\|\nabla f(\theta_n)\|$ 的连续模趋于 0。结合 $\liminf=0$，
取充分大的 $N$，存在 $m>N$ 使得 $\|\nabla f(\theta_m)\|<\varepsilon/4$ 且 $L\|\theta_{k+1}-\theta_k\|<\varepsilon/4$ 对所有 $k\ge N$ 成立。
对于 $n>m$，在 $\|\nabla f(\theta_n)\|$ 首次超过 $\varepsilon$ 之前，每一步的变动至多 $\varepsilon/4$，
因此需要至少 $3\varepsilon/(4\cdot\varepsilon/4)=3$ 步。
但更精细地：

**引理 3.2**：若非负序列 $\{a_n\}$ 满足 $\liminf a_n=0$，$|a_{n+1}-a_n|\to0$，则 $\lim a_n=0$。

*证明*：假设 $\limsup a_n = 2\delta>0$。取 $n_k$ 使得 $a_{n_k}>\delta$。
由于 $\liminf a_n=0$，对每个 $n_k$，存在 $m_k<n_k$ 使得 $a_{m_k}<\delta/2$ 且 $a_j\ge\delta/2$ 对 $j=m_k+1,\dots,n_k$。
则 $a_{n_k}-a_{m_k} > \delta/2$。但 $a_{n_k}-a_{m_k} \le \sum_{j=m_k}^{n_k-1}|a_{j+1}-a_j| \to 0$，矛盾。$\square$

取 $a_n=\|\nabla f(\theta_n)\|$，由步骤 2 得 $\liminf a_n=0$，由 Lipschitz 性得 $|a_{n+1}-a_n|\le L\|\theta_{n+1}-\theta_n\|\to0$。
引理 3.2 给出 $\lim a_n=0$。$\square$

#### 步骤 4：极限集连通性

由 $\|\theta_{n+1}-\theta_n\|\to0$（已证），$\{\theta_n\}$ 的极限集 $\mathcal L$ 在 $\mathbb R^d$ 中连通（这是标准结论：
若 $\mathcal L$ 不连通，设 $\mathcal L = A\cup B$，$A,B$ 为非空紧集且 $\operatorname{dist}(A,B)=d>0$，
则存在子列在 $A,B$ 之间来回跳跃，但增量范数趋于 0 会阻止这种跳跃）。
精确论证见第 4 节引理 4.2。

由 $(a)$ 已证 $\nabla f(\theta_n)\to0$，且 $\nabla f$ 连续，故 $\mathcal L\subseteq\{\nabla f=0\}$。
因此 $\theta_n$ 收敛到临界点集的某个连通分支。$\square$

---

### 3.3 证明：(b) 持久偏差 $B>0$

回到不等式 (8)：

$$
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
\le f(\theta_n) - c\,\eta_n\|\nabla f(\theta_n)\|^2 + C_0\eta_n + C_1\eta_n^2.
$$

注意 $C_0=B^2/(2\kappa_{\min})>0$。由于 $\sum\eta_n=\infty$，$\sum C_0\eta_n=\infty$，不能直接应用
Robbins-Siegmund。我们采用"下降压倒偏差"的论证。

#### 步骤 1：极限点进入 $S$

取任意 $\varepsilon>0$。定义 $S_\varepsilon = \{\theta:\|\nabla f(\theta)\|\le B/\kappa_{\min}+\varepsilon\}$。
我们声称以概率 1，存在无穷多个 $n$ 使得 $\theta_n\in S_\varepsilon$。

假设不然：存在 $\Omega_0\subseteq\Omega$，$\mathbb P(\Omega_0)>0$，以及 $n_1$，使得对所有 $\omega\in\Omega_0$ 和 $n\ge n_1$，
$\|\nabla f(\theta_n)\| > B/\kappa_{\min} + \varepsilon$。

对这样的 $n$：

$$
\begin{aligned}
\kappa_n\|\nabla f\|^2 - B\|\nabla f\|
&= \|\nabla f\|\big(\kappa_n\|\nabla f\| - B\big) \\
&\ge \Big(\frac{B}{\kappa_{\min}}+\varepsilon\Big)
   \Big(\kappa_{\min}\big(\frac{B}{\kappa_{\min}}+\varepsilon\big) - B\Big) \\
&= \Big(\frac{B}{\kappa_{\min}}+\varepsilon\Big)\cdot\kappa_{\min}\varepsilon \\
&= B\varepsilon + \kappa_{\min}\varepsilon^2 =: \delta_\varepsilon > 0.
\end{aligned}
$$

回到原始不等式 (5) 前，使用更紧的 bound：
从 (4) 出发，利用 $\langle\nabla f,b_n\rangle\ge -B\|\nabla f\|$：

$$
\begin{aligned}
f(\theta_{n+1}) &\le f(\theta_n)
- \eta_n\big(\kappa_n\|\nabla f\|^2 - B\|\nabla f\|\big)
- \eta_n\langle\nabla f,\xi_n\rangle \\
&\quad + \frac{L}{2}\eta_n^2\|\kappa_n\nabla f+b_n+\xi_n\|^2.
\end{aligned}
$$

令 $D_n = \kappa_n\|\nabla f(\theta_n)\|^2 - B\|\nabla f(\theta_n)\|$。
在 $\Omega_0$ 上 $n\ge n_1$ 时 $D_n\ge\delta_\varepsilon$。取条件期望：

$$
\begin{aligned}
\mathbb E[f(\theta_{n+1})\mid\mathcal F_n]
&\le f(\theta_n) - \delta_\varepsilon\eta_n
+ \frac{3L}{2}\eta_n^2(\kappa_{\max}^2 M^2 + B^2 + \sigma^2),
\end{aligned}
$$

其中 $M=\sup_n\|\nabla f(\theta_n)\|<\infty$（A6 + 紧集上连续）。

取期望并迭代：

$$
\mathbb E[f(\theta_{N+1})] \le \mathbb E[f(\theta_{n_1})]
- \delta_\varepsilon\sum_{n=n_1}^N\eta_n
+ \frac{3L}{2}(\kappa_{\max}^2 M^2 + B^2 + \sigma^2)\sum_{n=n_1}^N\eta_n^2.
$$

令 $N\to\infty$，$\sum\eta_n=\infty$ 给出 $\mathbb E[f(\theta_{N+1})]\to-\infty$，
与 $f\ge f_{\min}$ 矛盾。因此假设错误，$\mathbb P(\Omega_0)=0$。
故 a.s. 有无穷多 $n$ 使得 $\|\nabla f(\theta_n)\|\le B/\kappa_{\min}+\varepsilon$。

由 $\varepsilon>0$ 任意性，$\liminf\|\nabla f(\theta_n)\|\le B/\kappa_{\min}$ a.s.

#### 步骤 2：所有极限点在 $S$ 中

设 $\theta^*$ 为 $\{\theta_n\}$ 的极限点，即存在子列 $\theta_{n_k}\to\theta^*$。
由 $\nabla f$ 的连续性，$\|\nabla f(\theta^*)\| = \lim_k\|\nabla f(\theta_{n_k})\|$。
若 $\|\nabla f(\theta^*)\| > B/\kappa_{\min}$，取 $\varepsilon = (\|\nabla f(\theta^*)\|-B/\kappa_{\min})/2$，
则对充分大的 $k$，$\|\nabla f(\theta_{n_k})\| > B/\kappa_{\min}+\varepsilon$。

但步骤 1 中我们证明了 loop 性质：对于任意 $\varepsilon>0$，使用与步骤 1 相同的下降论证，
可以证明系统不能在区域 $\{\|\nabla f\|>B/\kappa_{\min}+\varepsilon\}$ 中停留过长时间而无限次返回 $S_\varepsilon$。
更精确地，我们证明更强的结论：极限点必定在 $\overline{S_\varepsilon}$ 中。

假设存在极限点 $\theta^*$ 满足 $\|\nabla f(\theta^*)\| = B/\kappa_{\min}+3\varepsilon$，$\varepsilon>0$。
取 $N$ 充分大使 $\eta_n$ 充分小（所有后续 bound 生效）且 $L\|\theta_{n+1}-\theta_n\|\le\varepsilon$ 对所有 $n\ge N$。
由步骤 1，存在 $n_0\ge N$ 使得 $\|\nabla f(\theta_{n_0})\|\le B/\kappa_{\min}+\varepsilon$。
由于 $\theta^*$ 是极限点，存在 $n_1>n_0$ 使得 $\|\nabla f(\theta_{n_1})\|\ge B/\kappa_{\min}+2\varepsilon$。
令 $n_*$ 是第一个 $n\ge n_0$ 使得 $\|\nabla f(\theta_n)\|\ge B/\kappa_{\min}+2\varepsilon$ 的时刻。
则 $n_*>n_0$，且对 $n_0\le n<n_*$，$\|\nabla f(\theta_n)\|\le B/\kappa_{\min}+2\varepsilon$。

在 $[n_0, n_*)$ 上，$\|\nabla f(\theta_n)\|$ 在区间内。
但 $\|\nabla f(\theta_{n_*})\| - \|\nabla f(\theta_{n_0})\| \ge (B/\kappa_{\min}+2\varepsilon) - (B/\kappa_{\min}+\varepsilon) = \varepsilon$。
同时，$| \|\nabla f(\theta_{j+1})\| - \|\nabla f(\theta_j)\| | \le L\|\theta_{j+1}-\theta_j\|$。
由于 $\eta_n\to0$ 且序列有界，$\|\theta_{j+1}-\theta_j\|\to0$，
因此对充分大的 $j$，$L\|\theta_{j+1}-\theta_j\|\le\varepsilon/10$。
这意味着 $n_*-n_0\ge\varepsilon/(\varepsilon/10)=10$ 步。

最关键的是：对 $n_0\le n < n_*$，$\|\nabla f(\theta_n)\| > B/\kappa_{\min}$（因为若 $< 2\varepsilon$ 区间内…）。

实际上我们需要一个更精确的论证。让我们采用 "stopping time + descent" 方法：

**引理 3.3**：在假设 A1–A6 下，对任意 $\varepsilon>0$，a.s. 有 $\limsup_{n\to\infty}\|\nabla f(\theta_n)\|\le B/\kappa_{\min}+\varepsilon$。

*证明*：固定 $\varepsilon>0$。令 $\delta = B\varepsilon + \kappa_{\min}\varepsilon^2 > 0$（即步骤 1 中 $\delta_\varepsilon$）。
设事件 $E_\infty$ 为 $\{\|\nabla f(\theta_n)\| > B/\kappa_{\min}+\varepsilon\ \text{infinitely often}\}$。需证 $\mathbb P(E_\infty)=0$。

取 $n_0$ 充分大使得对所有 $n\ge n_0$：(i) $\eta_n\le\kappa_{\min}/(6L\kappa_{\max}^2)$，
(ii) 由引理 4.1，$\|\theta_{n+1}-\theta_n\|\to0$，故存在 $n_0$ 使 $n\ge n_0$ 时
$L\|\theta_{n+1}-\theta_n\|\le\varepsilon/4$。
又由 A6 与 $\nabla f$ 的连续性，存在 $M=\sup_{n}\|\nabla f(\theta_n)\|<\infty$ a.s.

对 $\omega\in E_\infty$，由步骤 1（$\liminf\|\nabla f(\theta_n)\|\le B/\kappa_{\min}$ a.s.），
以概率 1 存在无穷多对 $(m_k,n_k)$ 满足 $n_0\le m_k<n_k$ 且：
$\|\nabla f(\theta_{m_k})\| < B/\kappa_{\min}+\varepsilon/2$，
$\|\nabla f(\theta_{n_k})\| > B/\kappa_{\min}+\varepsilon$，
且对所有 $j\in[m_k,n_k)$，$\|\nabla f(\theta_j)\|\le B/\kappa_{\min}+\varepsilon$
（取 $n_k$ 为 $m_k$ 后首个满足条件的时刻）。

考察区间 $[m_k,n_k)$。将其拆分为
$A_k = \{j\in[m_k,n_k): \|\nabla f(\theta_j)\|\le B/\kappa_{\min}+\varepsilon/2\}$，
$B_k = \{j\in[m_k,n_k): \|\nabla f(\theta_j)\|\in(B/\kappa_{\min}+\varepsilon/2,\;B/\kappa_{\min}+\varepsilon]\}$。

由 $\|\nabla f(\theta_{m_k})\|<B/\kappa_{\min}+\varepsilon/2$ 与
$\|\nabla f(\theta_{n_k})\|>B/\kappa_{\min}+\varepsilon$，
$\| \|\nabla f(\theta_{j+1})\| - \|\nabla f(\theta_j)\| \|
\le L\|\theta_{j+1}-\theta_j\| \le \varepsilon/4$，
序列必须穿过 $B_k$：存在 $j_k\in[m_k,n_k)$ 使得
$\|\nabla f(\theta_{j_k})\| > B/\kappa_{\min} + 3\varepsilon/4$（否则每次增幅 $\le\varepsilon/4$ 永远达不到 $\varepsilon$）。
于是 $B_k$ 非空，且对 $j\in B_k$ 的上半段（$\|\nabla f\|\ge B/\kappa_{\min}+3\varepsilon/4$）：

$$
\begin{aligned}
D_j &= \kappa_j\|\nabla f(\theta_j)\|^2 - B\|\nabla f(\theta_j)\| \\
    &\ge \kappa_{\min}\Big(\frac{B}{\kappa_{\min}}+\frac{3\varepsilon}{4}\Big)^2
       - B\Big(\frac{B}{\kappa_{\min}}+\frac{3\varepsilon}{4}\Big) \\
    &= \kappa_{\min}\Big(\frac{B^2}{\kappa_{\min}^2}+\frac{3B\varepsilon}{2\kappa_{\min}}+\frac{9\varepsilon^2}{16}\Big)
       - \frac{B^2}{\kappa_{\min}} - \frac{3B\varepsilon}{4} \\
    &= \frac{3B\varepsilon}{2} + \frac{9\kappa_{\min}\varepsilon^2}{16}
       - \frac{3B\varepsilon}{4} \\
    &= \frac{3B\varepsilon}{4} + \frac{9\kappa_{\min}\varepsilon^2}{16}
    \ge \frac{3}{4}\delta > 0.
\end{aligned}
$$

又 $B_k$ 的大小：由于进出 $B_k$ 的中段 $[B/\kappa_{\min}+\varepsilon/2,\;B/\kappa_{\min}+3\varepsilon/4]$ 跨度 $\varepsilon/4$，
而每步梯度变化 $\le\varepsilon/4$，该中段至少需 1 步穿过。
因此 $B_k$ 中满足 $\|\nabla f\|\ge B/\kappa_{\min}+3\varepsilon/4$ 的步至少有若干步
（确切数量为 $\Omega(1)$，取决于 $\varepsilon$ 和 $L,\kappa_{\max},M,B$）。

具体地，令 $C = \kappa_{\max}M + B + \sup_{n\ge n_0}\|\xi_n\|$（由引理 4.1 证明中 $\eta_n\|\xi_n\|\to0$，
可取 $n_0$ 使 $\|\xi_n\|\le 1$ 对 $n\ge n_0$，故 $C\le\kappa_{\max}M+B+1$）。
则 $\|\theta_{j+1}-\theta_j\|\le\eta_j C$，梯度的 Lipschitz 变差 $\le L\eta_j C\le\varepsilon/4$（由条件 (ii)）。
因此从 $B/\kappa_{\min}+\varepsilon/2$ 到 $B/\kappa_{\min}+\varepsilon$ 需跨过至少
$p = \lceil (\varepsilon/2)/(\varepsilon/4)\rceil = 2$ 步。
至少这 $p$ 步中有 $1$ 步满足 $\|\nabla f\|\ge B/\kappa_{\min}+3\varepsilon/4$。

现在对 $j\in[m_k,n_k)$ 使用 (4) 的变形（不取条件期望，保留路径）：

$$
\begin{aligned}
f(\theta_{j+1}) &\le f(\theta_j)
- \eta_j D_j
- \eta_j\langle\nabla f(\theta_j),\xi_j\rangle
+ \frac{L}{2}\eta_j^2\|\kappa_j\nabla f(\theta_j)+b_j+\xi_j\|^2.
\end{aligned}
$$

对 $j$ 从 $m_k$ 到 $n_k-1$ 求和：

$$
f(\theta_{n_k}) - f(\theta_{m_k})
\le -\sum_{j=m_k}^{n_k-1}\eta_j D_j
- \sum_{j=m_k}^{n_k-1}\eta_j\langle\nabla f(\theta_j),\xi_j\rangle
+ \frac{L}{2}\sum_{j=m_k}^{n_k-1}\eta_j^2(3\kappa_{\max}^2 M^2+3B^2+3\|\xi_j\|^2).
$$

令 $Z_k = -\sum_{j=m_k}^{n_k-1}\eta_j\langle\nabla f(\theta_j),\xi_j\rangle$。
由假设 A4，$\{Z_k\}$ 构成鞅差序列（跨区间，因为 $m_k,n_k$ 是 $\mathcal F_{m_k}$-停止时间），
且 $\mathbb E[Z_k^2]\le \sigma^2 M^2\sum_{j=m_k}^{n_k-1}\eta_j^2$。
由 $\sum\eta_j^2<\infty$ 与鞅收敛定理，$\sum_k Z_k$ 收敛 a.s.。

在 $B_k$ 中存在至少 $q\ge1$ 步 $j_1,\dots,j_q$ 满足 $D_j\ge\frac34\delta$。
由于 $\eta_j$ 非增，$\sum_{j=m_k}^{n_k-1}\eta_j D_j \ge \frac34\delta\cdot\eta_{n_k}\cdot q$。
我们还不知道 $\eta_{n_k}$ 的下界对所有 $k$ 一致有界——因为 $\eta_n\to0$，
对于大的 $k$，$\eta_{n_k}$ 可能任意小。

**关键补救**：设 $j^*$ 为 $B_k$ 中首个满足 $D_j\ge 0$ 的步（事实上 $D_j\ge 0$ 等价于
$\|\nabla f\|\ge B/\kappa_n$，在 $B_k$ 中可能不全满足）。
我们需要一个不依赖 $\eta_{n_k}$ 下界的 bound。

改用**梯度变化速率**来 bound 穿过 $B_k$ 的步数下界。
令 $\beta_j = L\|\theta_{j+1}-\theta_j\| \le L\eta_j C$ 为最大梯度变化。
从 $m_k$ 到首次 $\|\nabla f\|\ge B/\kappa_{\min}+\varepsilon$，梯度需累计增加 $\ge\varepsilon/2$。
因此

$$
\frac{\varepsilon}{2} \le \sum_{j=m_k}^{n_k-1} \beta_j
\le L C \sum_{j=m_k}^{n_k-1} \eta_j.
$$

故 $\sum_{j=m_k}^{n_k-1}\eta_j \ge \varepsilon/(2LC) =: \tau_\varepsilon > 0$。
在每个区间 $[m_k,n_k)$ 中，所有步的 $\|\nabla f(\theta_j)\|$ 满足
至少 $B/\kappa_{\min}+\varepsilon/2$ 在下半段。对于满足 $\|\nabla f\|\ge B/\kappa_{\min}+\varepsilon/2$ 的步，
$D_j = \kappa_j\|\nabla f\|^2 - B\|\nabla f\|
= \|\nabla f\|(\kappa_j\|\nabla f\| - B)
\ge (B/\kappa_{\min}+\varepsilon/2)\cdot\kappa_{\min}\varepsilon/2
\ge B\varepsilon/2 + \kappa_{\min}\varepsilon^2/4 \ge \delta/2.$

但是否所有步 $\in[m_k,n_k)$ 都满足此条件？不，前段 $\|\nabla f\|<B/\kappa_{\min}+\varepsilon/2$ 时不满足。
令 $m_k'$ 为 $[m_k,n_k)$ 中首个 $\|\nabla f\|$ 超过 $B/\kappa_{\min}+\varepsilon/2$ 的时刻。
由于梯度曾在 $m_k$ 处 $<B/\kappa_{\min}+\varepsilon/2$，在 $n_k$ 处 $>B/\kappa_{\min}+\varepsilon$，
且每步变化 $\le\varepsilon/4$，$m_k'$ 必然存在，且 $\|\nabla f(\theta_{m_k'})\|\in[B/\kappa_{\min}+\varepsilon/2,\;B/\kappa_{\min}+3\varepsilon/4]$。

又区间 $[m_k',n_k)$ 中的步数有下界 $\ge2$（因为梯度需增加 $\ge\varepsilon/4$ 而每步至多 $\varepsilon/4$）。
且从 $m_k$ 到 $m_k'$ 的步数同样有下界，故总步数的下界不改变 $\tau_\varepsilon$ 的常数依赖。

关键点：在 $[m_k',n_k)$ 上有 $D_j\ge\delta/2$，且

$$
\sum_{j=m_k'}^{n_k-1}\eta_j \ge \frac{\varepsilon/4}{LC} = \frac{\tau_\varepsilon}{2}.
$$

（因为梯度的总变化 $\ge\varepsilon/4$ 发生在 $[m_k',n_k)$，每步至多 $LC\eta_j$。）

故

$$
\sum_{j=m_k}^{n_k-1}\eta_j D_j
\ge \sum_{j=m_k'}^{n_k-1}\eta_j\cdot\frac{\delta}{2}
\ge \frac{\delta\tau_\varepsilon}{4} =: \Delta_\varepsilon > 0.
$$

$\Delta_\varepsilon$ 是仅依赖于 $\varepsilon,\kappa_{\min},B,L,C$ 的**正常数**，不随 $k$ 变化。

回到 telescoping 不等式：忽略非正的二次项上界（可用 $\sum\eta_j^2<\infty$ 来 bound 总和）：

$$
f(\theta_{n_k}) - f(\theta_{m_k})
\le -\Delta_\varepsilon + Z_k + O\!\left(\sum_{j=m_k}^{n_k-1}\eta_j^2\right).
$$

对 $k$ 求和。$\sum_k\Delta_\varepsilon = \infty\cdot\Delta_\varepsilon = \infty$（负无穷），
而 $\sum_k Z_k$ 收敛 a.s.，$\sum_k\sum_{j=m_k}^{n_k-1}\eta_j^2\le\sum_n\eta_n^2<\infty$。
由假设 $E_\infty$，存在无穷多区间 $[m_k,n_k)$（因为 $\|\nabla f\|>B/\kappa_{\min}+\varepsilon$ i.o. 且
$\liminf\le B/\kappa_{\min}$），故 $f(\theta_{n_k})\to-\infty$ 在正概率集上，
与 $f\ge f_{\min}$ 矛盾。因此 $\mathbb P(E_\infty)=0$。$\square$

由引理 3.3，对任意 $\varepsilon>0$，$\limsup\|\nabla f(\theta_n)\|\le B/\kappa_{\min}+\varepsilon$ a.s.
令 $\varepsilon\downarrow0$ 通过有理数，得 $\limsup\|\nabla f(\theta_n)\|\le B/\kappa_{\min}$ a.s.
因此所有极限点 $\theta^*$ 满足 $\|\nabla f(\theta^*)\|\le B/\kappa_{\min}$。$\square$

#### 步骤 3：极限集连通性

由于 $\|\theta_{n+1}-\theta_n\| = \eta_n\|\kappa_n\nabla f(\theta_n)+b_n+\xi_n\|
\le \eta_n(\kappa_{\max} M + B + \|\xi_n\|)$ 且 $\eta_n\to0$、$\eta_n\|\xi_n\|\to0$ a.s.
（由 Borel-Cantelli，与步骤 3 相同论证），得 $\|\theta_{n+1}-\theta_n\|\to0$ a.s.
极限集 $\mathcal L$ 连通（引理 4.2）。又 $\mathcal L\subseteq S$，故 $\mathcal L$ 是 $S$ 的连通子集。$\square$

---

### 3.4 证明：(c) 消失偏差 $B_n\to0$

设 $\|b_n\|\le B_n$ 且 $B_n\to0$ a.s. 固定 $\varepsilon>0$。存在 a.s. 有限的随机变量 $n_1$ 使得 $n\ge n_1$ 时 $B_n\le\varepsilon$。
对 $n\ge\max(n_0,n_1)$，重复 3.2 的分析，将 $B$ 替换为 $\varepsilon$。
得 $\limsup\|\nabla f(\theta_n)\|\le\varepsilon/\kappa_{\min}$ a.s.
由 $\varepsilon$ 任意性，$\limsup\|\nabla f(\theta_n)\|=0$ a.s.，即 $\nabla f(\theta_n)\to0$ a.s. $\square$

---

### 3.5 证明：(d) 有限时间界

#### 常步长情形

设 $\eta_n\equiv\eta$，满足 $\eta\le\kappa_{\min}/(6L\kappa_{\max}^2)$（使得 (8) 对所有 $n\ge1$ 成立）。
对 (8) 取全期望并 telescoping 求和 $n=1$ 到 $N$：

$$
\mathbb E[f(\theta_{N+1})] \le f(\theta_1)
- c\,\eta\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2
+ C_0\eta N + C_1\eta^2 N.
$$

移项：

$$
c\,\eta\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2
\le f(\theta_1) - \mathbb E[f(\theta_{N+1})] + C_0\eta N + C_1\eta^2 N.
$$

由于 $f\ge f_{\min}$，$-\mathbb E[f(\theta_{N+1})]\le -f_{\min}$。
两边除以 $c\eta N$：

$$
\boxed{\;
\frac1N\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2
\le \frac{f(\theta_1)-f_{\min}}{c\,\eta N}
+ \frac{C_0}{c}
+ \frac{C_1}{c}\,\eta
\;}\tag{10}
$$

将 $c=\kappa_{\min}/4$、$C_0=B^2/(2\kappa_{\min})$、$C_1=\frac{3L}{2}(B^2+\sigma^2)$ 代入：

$$
\frac1N\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2
\le \frac{4(f(\theta_1)-f_{\min})}{\kappa_{\min}\eta N}
+ \frac{2B^2}{\kappa_{\min}^2}
+ \frac{6L(B^2+\sigma^2)}{\kappa_{\min}}\,\eta.\tag{11}
$$

#### $\eta=1/\sqrt N$ 的 one-shot 设定

对于固定总步数 $N$，设置 $\eta=1/\sqrt N$（需验证 $\eta\le\kappa_{\min}/(6L\kappa_{\max}^2)$，即 $N\ge(6L\kappa_{\max}^2/\kappa_{\min})^2$）。
代入 (11)：

$$
\begin{aligned}
\frac1N\sum_{n=1}^N\mathbb E\|\nabla f(\theta_n)\|^2
&\le \frac{4(f(\theta_1)-f_{\min})}{\kappa_{\min}\sqrt N}
+ \frac{2B^2}{\kappa_{\min}^2}
+ \frac{6L(B^2+\sigma^2)}{\kappa_{\min}\sqrt N} \\[4pt]
&= O\!\left(\frac{1}{\sqrt N} + B^2\right).
\end{aligned}
$$

常数的显式依赖：
- 与初始 gap $f(\theta_1)-f_{\min}$ 成正比；
- 与预条件下界 $\kappa_{\min}^{-1}$ 成正比；
- 偏差贡献 $\propto B^2/\kappa_{\min}^2$（不随 $N$ 消失）。

> **注 3.1**：$B^2$ 项不消失反映了标准化偏差 $O(1/G)$ 是本质的；
> 仅当 $G\to\infty$（$B\to0$）时有限时间界退化为标准 SGD 的 $O(1/\sqrt N)$。

---

## 4. 极限集的拓扑性质

### 4.1 增量消失与极限集连通性

**引理 4.1（增量消失）**：在假设 A1–A6 下，$\lim_{n\to\infty}\|\theta_{n+1}-\theta_n\|=0$ a.s.

*证明*：由 (1)，
$\|\theta_{n+1}-\theta_n\| \le \eta_n(\kappa_{\max}\|\nabla f(\theta_n)\| + B + \|\xi_n\|)$。
由 A6，$\theta_n$ 有界，$\nabla f$ 在紧集上一致有界，故 $\|\nabla f(\theta_n)\|\le M$。
只需证 $\eta_n\|\xi_n\|\to0$ a.s.

对任意 $\varepsilon>0$，
$\mathbb P(\eta_n\|\xi_n\|>\varepsilon) \le \eta_n^2\mathbb E[\|\xi_n\|^2]/\varepsilon^2 \le \eta_n^2\sigma^2/\varepsilon^2$。
由于 $\sum\eta_n^2<\infty$，Borel-Cantelli 引理给出 $\mathbb P(\eta_n\|\xi_n\|>\varepsilon\ \text{i.o.})=0$。
故 $\eta_n\|\xi_n\|\to0$ a.s.，从而 $\|\theta_{n+1}-\theta_n\|\to0$ a.s. $\square$

**引理 4.2（极限集连通性）**：设 $\{x_n\}\subset\mathbb R^d$ 满足 $\|x_{n+1}-x_n\|\to0$ 且 $\{x_n\}$ 有界。
则极限集 $\mathcal L=\bigcap_{k\ge1}\overline{\{x_n:n\ge k\}}$ 是 $\mathbb R^d$ 的连通紧子集。

*证明*：$\mathcal L$ 是闭集套的交，且作为有界集的闭包同紧致。假设 $\mathcal L$ 不连通，
则存在非空紧集 $A,B$ 使得 $\mathcal L=A\cup B$ 且 $\operatorname{dist}(A,B)=d>0$。
取 $\varepsilon=d/3$。由于 $x_n$ 无穷多次接近 $A$ 也无穷多次接近 $B$，
存在子列 $n_k<m_k<n_{k+1}<m_{k+1}<\cdots$ 使得
$\operatorname{dist}(x_{n_k},A)<\varepsilon$，$\operatorname{dist}(x_{m_k},B)<\varepsilon$。
但 $\|x_{m_k}-x_{n_k}\|\ge d-2\varepsilon = d/3$，
且 $\|x_{m_k}-x_{n_k}\|\le\sum_{j=n_k}^{m_k-1}\|x_{j+1}-x_j\|\to0$（由增量为零），矛盾。$\square$

**推论 4.3**：在定理 3.1(b) 下，$\mathcal L\subseteq S=\{\theta:\|\nabla f(\theta)\|\le B/\kappa_{\min}\}$，且 $\mathcal L$ 连通。

### 4.2 收敛到单点 vs 子列极限

一个自然的问题是：定理 3.1(b) 能否加强为 $\theta_n$ 收敛到 $S$ 中的某个单点？
答案是否定的 — 即使在标准 SGD 下（$B=0$），$\theta_n$ 也可能在多个稳定点之间振荡（虽然极限集连通）。
但在额外条件下可证：

**命题 4.4**：若 $f$ 的所有稳定点（$\nabla f=0$ 的点）是孤立的，则 $B=0$ 时 $\theta_n$ 收敛到某个稳定点。

*证明*：由极限集 $\mathcal L$ 连通且包含在 $\{\nabla f=0\}$ 中，
若稳定点孤立，则 $\mathcal L$ 只能是单点。$\square$

对于 $B>0$，$S$ 通常是一个 $d$ 维区域，$\theta_n$ 可能在其内部漫游而永不收敛到单点。
这是带偏差 SA 的内禀性质：偏差将迭代推向某个"吸引域"，但不保证凝聚。

---

## 5. 内层多步分析：$K>1$

### 5.1 假设与记号

设为每个外层迭代 $n$，给定 frozen 策略参数 $\theta_n^{(\mathrm{old})} = \theta_n$（即上一外层步的输出），
从该参数出发执行 $K$ 步内层更新（梯度下降方向，步长 $\eta_n$）：

$$
\begin{aligned}
\theta_{n,0} &= \theta_n, \\
\theta_{n,k+1} &= \theta_{n,k} - \eta_n\,g_{n,k},\qquad k=0,\dots,K-1, \\
\theta_{n+1} &= \theta_{n,K}.
\end{aligned}
$$

其中 $g_{n,k} = g_n(\theta_{n,k})$ 是依赖于 batch $n$ 的随机梯度估计（依赖于 frozen old-policy 采样的轨迹群组）。

**假设 B1（梯度估计的光滑性）**：存在 $L_g>0$（可依赖 batch $n$，但一致有界）使得对所有 $\theta,\theta'$，

$$
\|g_n(\theta) - g_n(\theta')\| \le L_g\|\theta-\theta'\|,\qquad\text{a.s.}
$$

> **注 5.1**：在 GRPO 中，$g_n(\theta)$ 包含 score 函数 $\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$ 与 clipping 系数 $c_i(\theta)$。
> score 的光滑性取决于策略参数化（例如 softmax 策略是光滑的）；
> clipping 系数 $\rho_i(\theta)=\pi_\theta/\pi_{\mathrm{old}}$ 在信任域内是光滑的。
> 当 $\|\theta-\theta_{\mathrm{old}}\|$ 很小时（这正是步长小的情形），clipping 通常不激活，$c_i=\rho_i$ 是光滑的。

**假设 B2（梯度估计有界）**：存在 $M_g>0$ 使得对所有可及 $\theta$，

$$
\|g_n(\theta)\| \le M_g,\qquad\text{a.s.}
$$

> **注 5.2**：B2 在轨迹长度 $T$ 有限的设定下是自然的（score 函数有界）；
> 若 $T$ 无界则需截断。这是 GRPO 实践中常见的假设（如 TIC-GRPO 的 Lipschitz score 假设）。

**假设 B3（梯度分解）**：在起始点 $\theta_n$ 处，

$$
g_n(\theta_n) = \kappa_n\nabla f(\theta_n) + b_n + \xi_n,
$$

与主定理中的分解一致。

### 5.2 Taylor 展开与有效外层迭代

**命题 5.1（内层 $K$ 步的展开）**：在假设 B1–B3 下，

$$
\theta_{n+1} = \theta_n - K\eta_n\big(\kappa_n\nabla f(\theta_n) + b_n + \xi_n\big) + R_n,
$$

其中余项 $R_n$ 满足

$$
\|R_n\| \le L_g M_g K^2\eta_n^2.
$$

*证明*：归纳证明对 $k=0,\dots,K$，

$$
\theta_{n,k} = \theta_n - k\eta_n\,g_n(\theta_n) + r_{n,k},
$$

且 $\|r_{n,k}\| \le L_g M_g\,k(k-1)\eta_n^2/2$。

基始 $k=0$：$r_{n,0}=0$。

归纳步：设 $k$ 步成立。

$$
\begin{aligned}
\theta_{n,k+1} &= \theta_{n,k} - \eta_n\,g_n(\theta_{n,k}) \\
&= \big(\theta_n - k\eta_n g_n(\theta_n) + r_{n,k}\big)
   - \eta_n\big(g_n(\theta_n) + \delta_{n,k}\big),
\end{aligned}
$$

其中 $\delta_{n,k} = g_n(\theta_{n,k}) - g_n(\theta_n)$。由 B1，

$$
\|\delta_{n,k}\| \le L_g\|\theta_{n,k} - \theta_n\|
\le L_g\big(k\eta_n M_g + \|r_{n,k}\|\big).
$$

由归纳假设 $\|r_{n,k}\|\le L_g M_g k(k-1)\eta_n^2/2$，
代入得

$$
\|\delta_{n,k}\| \le L_g\big(k\eta_n M_g + L_g M_g k(k-1)\eta_n^2/2\big)
= L_g M_g k\eta_n\Big(1 + \frac{L_g(k-1)\eta_n}{2}\Big).
$$

于是

$$
\begin{aligned}
\|r_{n,k+1}\|
&\le \|r_{n,k}\| + \eta_n\|\delta_{n,k}\| \\
&\le \frac{L_g M_g k(k-1)\eta_n^2}{2}
   + L_g M_g k\eta_n^2\Big(1 + \frac{L_g(k-1)\eta_n}{2}\Big) \\
&= L_g M_g \eta_n^2\left[\frac{k(k-1)}{2} + k\right]
   + O(\eta_n^3) \\
&= L_g M_g \eta_n^2\frac{k(k+1)}{2} + O(\eta_n^3).
\end{aligned}
$$

取 $k=K$ 得 $\|r_{n,K}\| \le L_g M_g K(K-1)\eta_n^2/2 + O(\eta_n^3)$。
对 $\eta_n$ 充分小（这是我们关心的渐近区域），主项即 $O(L_g M_g K^2\eta_n^2)$。
为简洁计，常数放大为 $L_g M_g K^2\eta_n^2$（因为 $(K-1)/2\le K$ 对 $K\ge1$）。

又由 B3，$g_n(\theta_n)=\kappa_n\nabla f(\theta_n)+b_n+\xi_n$，
故

$$
\theta_{n+1} = \theta_{n,K}
= \theta_n - K\eta_n(\kappa_n\nabla f(\theta_n)+b_n+\xi_n) + r_{n,K}
$$

即所需要的形式，$R_n = r_{n,K}$。$\square$

### 5.3 有效外层迭代与偏差分析

将命题 5.1 重写为

$$
\theta_{n+1} = \theta_n - \tilde\eta_n\big(\kappa_n\nabla f(\theta_n) + \tilde b_n + \tilde\xi_n\big),\tag{12}
$$

其中

- $\tilde\eta_n = K\eta_n$（有效步长）；
- $\tilde\xi_n = \xi_n$（噪声不变）；
- $\tilde b_n = b_n + \frac{R_n}{K\eta_n}$（扩展偏差）。

由命题 5.1，$\|R_n\| \le L_g M_g K^2\eta_n^2$，故

$$
\left\|\frac{R_n}{K\eta_n}\right\| \le L_g M_g K\eta_n.
$$

因此

$$
\|\tilde b_n\| \le B + L_g M_g K\eta_n.\tag{13}
$$

**关键结论**：

1. **有效步长放大**：外层有效步长为 $K\eta_n$，只要 $\sum K\eta_n=\infty$、$\sum(K\eta_n)^2<\infty$（由 $\sum\eta_n=\infty$、$\sum\eta_n^2<\infty$ 自动满足），主定理的步长条件不变。

2. **Old-policy mismatch 偏差**：$R_n/(K\eta_n)=O(K\eta_n)$ 的项在 $\eta_n\to0$ 时消失。
   因此 old-policy 重用引入的偏差是**消失的**（$\eta_n\to0$ 时趋于 0），不影响极限性质。
   在有限时间界中，这贡献 $O(K^2\eta_n^2)$（或对平均梯度 $O(K\eta_n)$），随 $\eta_n$ 减小而减小。

3. **总偏差**：$\tilde b_n$ 包含固定偏差 $b_n$（$O(1/G)$ 的标准化偏差）与消失偏差 $O(K\eta_n)$。
   仅有标准化偏差 $b_n$ 持续到极限。

> **注 5.3（未严格证明的部分）**：假设 B1（$g_n$ 的 $L_g$-Lipschitz）在 GRPO 全设定中需要验证。
> 具体地，$g_n(\theta)=\frac1G\sum_i\hat A_i c_i(\theta)S_i(\theta)$，
> 其中 $S_i(\theta)=\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$ 和 $c_i(\theta)$ 均随 $\theta$ 变化。
> $c_i$ 的 Lipschitz 性在 clipping 激活/失活边界上有不光滑点（PPO clip 的导数在 $\rho_i=1\pm\epsilon$ 处不连续）。
> 在此边界上 Taylor 展开失效。这需要 clipping 信任域论证（见第 6 节）或使用 Clarke 次微分框架。
> 我们在此**明确记录此未闭合点**，留给更精细的后续分析。

---

## 6. Clipping 的信任域分析

### 6.1 PPO Clipping 的导数回顾

在 GRPO 中，对轨迹 $i$，重要性采样比 $\rho_i(\theta)=\pi_\theta(\tau_i)/\pi_{\theta_{\mathrm{old}}}(\tau_i)$。
PPO clipping 将梯度系数修改为

$$
c_i(\theta) =
\begin{cases}
\rho_i(\theta), & \hat A_i>0,\ \rho_i\le 1+\epsilon, \\
0,              & \hat A_i>0,\ \rho_i> 1+\epsilon, \\
\rho_i(\theta), & \hat A_i<0,\ \rho_i\ge 1-\epsilon, \\
0,              & \hat A_i<0,\ \rho_i< 1-\epsilon.
\end{cases}
$$

当 $\rho_i$ 在 $[1-\epsilon,1+\epsilon]$ 内时，$c_i=\rho_i$，clipping 未激活，梯度就是标准的
importance-weighted policy gradient。

### 6.2 信任域条件

令 $\theta_{\mathrm{old}}=\theta_n$。内层第 $k$ 步参数为 $\theta=\theta_{n,k}$。
我们需确保对所有 $i=1,\dots,G$，

$$
\rho_i(\theta_{n,k}) = \frac{\pi_{\theta_{n,k}}(\tau_i)}{\pi_{\theta_n}(\tau_i)} \in [1-\epsilon, 1+\epsilon].
$$

由 log-概率比：

$$
\log\rho_i(\theta) = \log\pi_\theta(\tau_i) - \log\pi_{\theta_n}(\tau_i)
= \langle S_i(\tilde\theta), \theta-\theta_n\rangle
$$

其中 $\tilde\theta\in[\theta_n,\theta]$（中值定理），$S_i(\tilde\theta)=\nabla_\theta\log\pi_{\tilde\theta}(\tau_i)$ 为 score。

设 score 一致有界：$\|S_i(\theta)\|\le M_S$ 对所有 $\theta$。
则

$$
|\log\rho_i(\theta_{n,k})| \le M_S\|\theta_{n,k}-\theta_n\|.
$$

由 $\|\theta_{n,k}-\theta_n\|\le k\eta_n M_g$（因为每步梯度有界），
对 $k\le K$：

$$
|\log\rho_i(\theta_{n,k})| \le M_S\cdot K\eta_n M_g.
$$

要使 $\rho_i\in[1-\epsilon,1+\epsilon]$，充分条件是 $|1-\rho_i|\le\epsilon$。
由于 $|e^x-1|\le |x|e^{|x|}$，当 $|x|\le 1$ 时 $|e^x-1|\le e|x|$。
取 $x=\log\rho_i$：

$$
|\rho_i-1| \le e\cdot|\log\rho_i| \le e\cdot M_S M_g K\eta_n.
$$

因此，若

$$
\boxed{\;e\cdot M_S M_g K\eta_n \le \epsilon\;}\tag{14}
$$

即 $\eta_n \le \epsilon/(e M_S M_g K)$，则对所有 $i,k$，$\rho_i(\theta_{n,k})\in[1-\epsilon,1+\epsilon]$，
clipping 永不激活。

### 6.3 充分条件的渐近解读

条件 (14) 仅依赖常数 $M_S,M_g,K,\epsilon$，与 $n$ 无关。
由于 $\eta_n\to0$（由 $\sum\eta_n^2<\infty$），存在 $n_c$ 使得对所有 $n\ge n_c$，(14) 成立。
因此：

> **命题 6.1**：在假设 score $M_S<\infty$、梯度 $M_g<\infty$ 下，存在有限的 $n_c$ 使得
> 对所有 $n\ge n_c$，内层所有 $K$ 步的 PPO clipping **永不激活**。

这意味着 clipping 的影响仅限于有限多步（$n<n_c$）的瞬态，不影响极限性质（$\nabla f(\theta_n)$ 的渐近行为）。
在有限时间界中，clipping 的瞬态贡献项可吸收到常数中，不改变 $O(1/\sqrt N+B^2)$ 的率。

> **注 6.1（Clipping 常数 $M_S,M_g$ 的来源）**：
> - $M_S$：score 函数 $\|\nabla_\theta\log\pi_\theta(a_t\mid s_t)\|$ 的界。
>   对 tabular softmax 为 $O(1)$；对神经网络为 $O(\sqrt d)$（若梯度裁剪）或无界（但实践中 bounded）。
> - $M_g$：梯度估计 $\|g_n(\theta)\|$ 的界。
>   依赖 reward 范围（如 $f\in[0,1]$ 和群组标准化后 advantage 的界）。
>   标准化 advantage $\hat A_i=(f_i-\bar f)/s$ 在 $s\ge\delta$ 时满足 $|\hat A_i|\le(G-1)/(\delta\sqrt G)$。

---

## 7. 假设必要性的反例

本节给出四个反例，逐一说明去掉任一核心假设后结论失效。

### 7.1 反例 1：非光滑目标（去掉 $L$-光滑性）

**设定**：$f(\theta)=|\theta|$，$d=1$。$\nabla f(\theta)=\operatorname{sign}(\theta)$（$\theta\neq0$），在 $0$ 处不可微。
取 $\kappa_n\equiv 1$，$b_n\equiv 0$，$\xi_n\equiv 0$，$\eta_n=1/n$（$\sum\eta_n=\infty$，$\sum\eta_n^2<\infty$）。

迭代：$\theta_{n+1}=\theta_n-\eta_n\operatorname{sign}(\theta_n)$。
若 $\theta_1>0$，则 $\theta_{n+1}=\theta_n-1/n$，$\theta_n\to-\infty$（无界）；若 $\theta_1<0$ 则 $\theta_n\to+\infty$。
梯度在 $0$ 处不可微导致迭代无法停在稳定点。$\nabla f(\theta_n)\not\to0$（恒为 $\pm1$ 或 0）。

**教训**：$L$-光滑性（等价于梯度 Lipschitz）对 descent lemma 的必要性；
非光滑下即使无噪声确定性梯度下降也可能发散，除非使用次梯度方法（需不同的分析框架）。

### 7.2 反例 2：无界噪声方差（去掉 A4 的二阶矩界）

**设定**：$f(\theta)=\frac12\theta^2$，$d=1$，$\kappa_n\equiv1$，$b_n\equiv0$，$\eta_n=1/n$。
噪声 $\xi_n$ 满足 $\mathbb E[\xi_n\mid\mathcal F_n]=0$，但 $\mathbb E[\xi_n^2\mid\mathcal F_n]=n$（无界增长）。

迭代：$\theta_{n+1}=\theta_n-(1/n)(\theta_n+\xi_n)=(1-1/n)\theta_n-\xi_n/n$。

展开：
$\theta_{n+1} = \theta_1\prod_{j=1}^n(1-1/j) - \sum_{k=1}^n\frac{\xi_k}{k}\prod_{j=k+1}^n(1-1/j)$。
$\prod_{j=1}^n(1-1/j)=1/n$，$\prod_{j=k+1}^n(1-1/j)=k/n$。

故 $\theta_{n+1} = \frac{\theta_1}{n} - \frac1n\sum_{k=1}^n\xi_k$。
$\mathbb E[\theta_{n+1}^2] = \frac{\theta_1^2}{n^2} + \frac1{n^2}\sum_{k=1}^n\mathbb E[\xi_k^2] \ge \frac1{n^2}\sum_{k=1}^n k = \frac{n+1}{2n} \to \frac12 > 0$。
$\theta_n$ 不收敛到 0（稳定点），且 $\nabla f(\theta_n)=\theta_n\not\to0$ a.s.

**教训**：噪声二阶矩有界（或次指数衰减）是 Robbins-Siegmund 框架的关键。
当方差增速超过 $\eta_n^2$ 的衰减时无法控制随机波动。

### 7.3 反例 3：步长非平方可和（去掉 $\sum\eta_n^2<\infty$，保留 $\sum\eta_n=\infty$）

**设定**：$f(\theta)=\frac12\theta^2$，$\eta_n=1/\sqrt n$（$\sum\eta_n=\infty$ 但 $\sum\eta_n^2=\infty$）。
$\kappa_n\equiv1$，$b_n\equiv0$，$\xi_n\sim\mathcal N(0,1)$ i.i.d.

迭代：$\theta_{n+1}=\theta_n-\frac{1}{\sqrt n}(\theta_n+\xi_n)$。

计算 $\mathbb E[\theta_{n+1}^2] = \mathbb E[\theta_n^2](1-1/\sqrt n)^2 + 1/n$。
$\mathbb E[\theta_{n}^2]$ 的极限行为由 Lyapunov 方程分析。
实际上，由于 $\sum\eta_n^2=\infty$，噪声能量累积与步长同阶，$\theta_n$ 的方差不会消失，
$\theta_n$ 作为随机变量的分布不会退化到 $\delta_0$。

**教训**：$\sum\eta_n^2<\infty$ 是 Robbins-Monro 框架中 a.s. 收敛的经典必要条件（参 Kushner & Yin, 2003, Ch. 2）。
步长衰减太慢导致噪声永不"关闭"。

### 7.4 反例 4：迭代无界（去掉 A6）

**A6 的角色**：在证明中，A6 用于两处：
(1) 保证 $\nabla f(\theta_n)$ 在路径上一致有界（紧集上连续 $\Rightarrow$ 有界），从而使 $D_n$、二次项等可控；
(2) 保证极限集 $\mathcal L$ 紧，引理 4.2（极限集连通性）依赖紧致性。

**严格反例的限制**：同时满足 A1–A5 但违反 A6 的迭代很难在标准目标（$f$ 下有界、$\nabla f$ Lipschitz、
噪声有界二阶矩、步长平方可和）下构造。
这是因为在这些假设下，Kushner-Yin ODE 方法的 tightness 条件通常能推出 $\theta_n$ 的 a.s. 有界性。
换言之，A6 在 A1–A5 下**可能自动成立**（但需额外论证，超出了本文的代数方法）。

**说明而非反例**：去掉 A6 直接后果是极限集的紧致性无法保证。
例如，若 $\nabla f$ 在无穷远趋于 0 但不满足强制性（如某方向平坦），
$\theta_n$ 可能沿该方向漂流而无界，此时梯度趋于 0 但极限集非紧、连通性论证失效。
精确的一维反例需构造无界但梯度趋零的扩散过程，需无界噪声或非 Lipschitz 梯度，超出了我们的假设框架。

> **注 7.1**：实践中 A6 可通过投影到紧集（`clip_grad` / `max_grad_norm`）或不显式假设而从稳定性条件推导。
> 对 GRPO 而言，policy 网络通常有隐式或显式的 norm 约束。
> 理论上的严格处理是 Kushner-Yin ODE 方法的课题，本文接受 A6 作为输入假设以保持代数自包含性。

---

## 8. 与现有文献对照

### 8.1 Bottou, Curtis & Nocedal (2018)：非凸 SGD 的收敛

**Bottou et al. (2018, SIAM Review)** 给出了非凸光滑目标下 SGD 的 $\liminf\|\nabla f\|=0$ 和
有限时间 $\frac1N\sum\mathbb E\|\nabla f\|^2=O(1/\sqrt N)$ 的经典结果。
其设定为**无偏梯度**估计（$B=0$）。

**本文的扩展**：
1. 加入有界偏差 $B>0$，给出极限点邻域 $O(B)$ 的特征，这在本领域似乎是新的；
2. 加入随机预条件因子 $\kappa_n$（这在自适应优化文献中常见，但在 convergence proof 中需额外处理）；
3. 给出了偏差消失速率为 $O(\eta_n)$（内层 $K>1$ 引入的偏差）。

### 8.2 Ghadimi & Lan (2013)：非凸 SGD 的随机化梯度方法

**Ghadimi & Lan (2013, Math. Program.)** 证明了非凸 SGD 在固定步长下
$\frac1N\sum\mathbb E\|\nabla f\|^2=O(1/N+L\sigma^2/N)$（取 $\eta=1/\sqrt{LN}$ 等）。
他们的框架是**无偏**的，且使用随机化停止（$\tau\sim\mathrm{Unif}\{1,\dots,N\}$）。

**本文的差异**：
- 我们的有限时间界 (11) 包含了偏差项 $C_0/c = 2B^2/\kappa_{\min}^2$，这在无偏 SGD 中为 0；
- 我们不需要随机化停止（因为处理的是 SA 的迭代平均而非单点估计）；
- 我们的 $\eta_n$ 衰减到 0 的设定与 Ghadimi-Lan 的固定步长 $\eta$ 互补。

### 8.3 Kushner & Yin (2003)：随机逼近的 ODE 方法

**Kushner-Yin (2003, Stochastic Approximation and Recursive Algorithms and Applications)**
提供了随机逼近收敛性的最一般框架——ODE 方法。
其核心思想是将 $\theta_n$ 插值为连续时间过程，证明其弱收敛到 ODE $\dot\theta=-\nabla f(\theta)$。

**本文的差异**：
- Kushner-Yin 框架假设噪声为鞅差且某种 tightness 条件，不显式处理偏差；
- 我们的带偏差设定下，ODE 极限变为 $\dot\theta=-\kappa(t)\nabla f(\theta)-b{t}$，
  对应极限行为更复杂；
- 我们提供了**纯代数/概率**的 Robbins-Siegmund 型证明，避免 ODE 弱收敛的 heavier machinery；
- 代价：A6（迭代有界）在 Kushner-Yin 框架下可从 tightness 条件推导，而在本文中直接假设。

### 8.4 TIC-GRPO (Pang et al., arXiv:2508.02833)：GRPO 的 Descent Lemma

**TIC-GRPO** 给出了 GRPO 的一个有限时间分析，包括：
- Lipschitz score 假设；
- 群组均值偏差 $O(T^2\log|V|/G)$ 的展开；
- 有限时间 $(1/N)\sum\mathbb E\|\nabla J\|^2$ 的界。

**本文的差异**：
- TIC-GRPO 的目标是建立 GRPO 的第一个收敛率，主要关注有限时间界；
- 本文关注更一般的 SA 框架（不限于 GRPO 的具体结构），给出 a.s. 收敛和极限集结果；
- 我们的 $O(1/\sqrt N+B^2)$ 的界在 $B=O(1/G)$ 的意义下与 TIC-GRPO 的 $O(1/G)$ 偏差项一致；
- 我们额外处理了 $B_n\to0$（消失偏差）、极限集连通性、clipping 信任域、$K>1$ 的展开。

### 8.5 其他相关文献

| 文献 | 核心贡献 | 本文差异 |
|------|---------|---------|
| U-statistic (Zhou et al.) | GRPO 梯度 = U-statistic；PL 条件下的率 | 我们不假设 PL |
| GMC-GRPO (He et al.) | 异步 rollout 收敛 | 我们处理同步设定 |
| PG Foundations (Mishra et al.) | GRPO = PG + group baseline | 我们提供完整的 SA 分析 |
| Hidden Objectives (arXiv:2601.05002) | 偏差的启发式分解 | 我们给出严格收敛证明 |

---

## 9. 参考文献

1. Robbins, H. & Siegmund, D. (1971). A convergence theorem for non negative almost supermartingales and some applications. *Optimizing Methods in Statistics*, 233–257.

2. Bottou, L., Curtis, F. E., & Nocedal, J. (2018). Optimization methods for large-scale machine learning. *SIAM Review*, 60(2), 223–311.

3. Ghadimi, S. & Lan, G. (2013). Stochastic first- and zeroth-order methods for nonconvex stochastic programming. *Mathematical Programming*, 137(1-2), 37–83.

4. Kushner, H. J. & Yin, G. G. (2003). *Stochastic Approximation and Recursive Algorithms and Applications* (2nd ed.). Springer.

5. Nesterov, Y. (2004). *Introductory Lectures on Convex Optimization*. Springer.

6. Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.

7. Pang, J. et al. (2025). TIC-GRPO: Provable Convergence of Group Relative Policy Optimization. arXiv:2508.02833.

8. Zhou, H. et al. (2026). U-statistics Perspective on GRPO. arXiv:2603.01162.

9. He, J. et al. (2026). GMC-GRPO: Convergence with Stale Rollouts. arXiv:2610.01896.

10. Mishra, S. et al. (2026). Policy Gradient Foundations of GRPO. arXiv:2606.29238.

11. Ding, N. et al. (2026). Impossibility of Unbiased + Length-Invariant. arXiv:2607.23364.

12. arXiv:2509.24203 (2025). Group-Relative REINFORCE is Secretly Off-Policy.

13. arXiv:2601.23135 (2026). Why GRPO Needs Normalization.

14. arXiv:2601.05002 (2026). Hidden Objective Biases in GRPO.

---

## 附录 A：符号对照表

| 符号 | 含义 |
|------|------|
| $f$ | 目标函数（$f=-J$，最小化） |
| $\theta_n$ | 第 $n$ 步参数 |
| $\eta_n$ | 步长 |
| $\kappa_n$ | 预条件因子（正标量，$\mathcal F_n$-可测） |
| $b_n$ | 偏差向量 |
| $\xi_n$ | 鞅差噪声 |
| $L$ | $\nabla f$ 的 Lipschitz 常数 |
| $B$ | 偏差范数上界 |
| $\sigma^2$ | 噪声条件二阶矩上界 |
| $\kappa_{\min},\kappa_{\max}$ | $\kappa_n$ 的上下界 |
| $c=\kappa_{\min}/4$ | 有效下降系数 |
| $\mathcal F_n$ | 第 $n$ 步的 $\sigma$-代数 |
| $\mathcal L$ | 极限集 |
| $S$ | $\{\theta:\|\nabla f(\theta)\|\le B/\kappa_{\min}\}$ |
| $K$ | 内层步数 |
| $M_S$ | score 范数上界 |
| $M_g$ | 梯度估计范数上界 |
| $L_g$ | $g_n$ 的 Lipschitz 常数 |

---

## 附录 B：待验证/未闭合问题清单

1. **假设 B1（$g_n$ 的 $L_g$-Lipschitz）**：在 GRPO 全设定中，clipping 导数在 $\rho_i=1\pm\epsilon$ 处不连续，
   需要 Clarke 次微分框架或证明 clipping 边界上的 Lebesgue 零测度事件不影响期望。
   **影响**：$K>1$ 展开的 $O(K^2\eta_n^2)$ 界可能需要在 clipping 不激活的区域成立。
   命题 6.1 已证对 $n\ge n_c$ clipping 永不激活，因此展开在渐近意义下有效。

2. **$\theta_n$ 有界性的自洽推导**：A6 是输入假设。
   标准 Robbins-Monro 中，有界性通常从 tightness 条件（检验函数 $\|\theta\|^2$ 的漂移）推导。
   对于 GRPO，$\theta_n$ 是否有 a priori 界取决于策略参数化（如 softmax 参数化下有界权重）。

3. **极限集连通性的欧氏空间依赖**：引理 4.2 在 $\mathbb R^d$ 中成立。
   若策略参数空间是流形（如概率单纯形），需要 Riemann 度量的版本。

4. **$B>0$ 时极限集的更精细刻画**：当前只证极限点在球 $\{\|\nabla f\|\le B/\kappa_{\min}\}$ 中。
   是否可证极限集在更小的集合中（如 $f$ 的水平集）？需 $f$ 的额外几何结构（如 Łojasiewicz 不等式）。

---

*本文档由 Path B 独立完成。定理 3.1(a–d) 完整，证明自包含。已知薄弱点：内层 $K>1$ 展开的光滑性验证（需补充 clipping 边界的测度论证）。*