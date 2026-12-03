# GRPO 的有限 $G$ 期望流、随机噪声地板与 $t^{-2}$ 律的失效

> 本文件是 GOAL（命题 I / 命题 II / 命题 III）的主交付文档。设定、量词、证明与数值
> 全部自包含；**每一个数字都由单一复现脚本 `goal/run_all.py` 的 stdout 生成**
> （输出存档 `goal/results/run_all.txt`，固定种子；S0–S14 节号对应脚本节号）。
> 详细证明在 `goal/proof/w1.md`、`w2.md`、`w3.md`；证书表在 `goal/proof/certs.md`。
>
> 与父项目 `/dat/projects/rl/grpo`（`report.md`、`proof/13`、`proof/15`、`proof/17`、`proof/20`）
> 的关系：本文沿用其设定与记号（per-prompt 标准差归一化、$120^\circ$ 池、$\kappa_G、\Lambda、\Phi、\Theta$
> 的归一化约定），在**有限 $G$**、**随机链**与**命题 III 的证伪**三处推进。

---

## 0. 三条结论（一眼版）

**记号**：$G$ 组大小，$\eta$ 学习率，$\varepsilon=1-\pi_0$ 到顶点 $e_0$ 的**线性**距离，
$\kappa_G=1-\frac1G$，$y\in(0,1)$ 是横截坐标（$A=3$ 图）。

| # | 命题 | 结果 | 状态 |
|---|---|---|---|
| **I** | 有限 $G$ **期望 drift** 的显式盆地与阈值 $\varepsilon_1(G)$ | population std：$\Pi F_G=\kappa_G\,\Pi F_\infty$ **精确**，盆地/$\Phi$ 的零点与符号模式/$y^\ast$/边界符号/$\Lambda_G=\kappa_G\Lambda_\infty$/$\varepsilon_1$ **逐项迁移**；sample std：$F_G=F_\infty+G^{-1}\delta F+O(G^{-2})$ 只在 $\sigma_q\gtrsim\sigma_{\min}$ 的紧图内一致，顶点处**退化**：$\dot\varepsilon=-c_G(y)\varepsilon^{2}+O(\varepsilon^3)$（指数 $3/2\to2$）。$\varepsilon_1(G)$ 的证书表见 §3.4 | **已证**（population 精确；sample 有两条引理 + 一条退化定理 + 证书表） |
| **II** | 随机吸收、噪声地板 $\varepsilon_\star(\eta,G)$、停时界（$p=\tfrac32$ 需 $\rho\gg\eta^2$） | 精确一步矩引理（$\mathbb E[\Delta\varepsilon]$、$\mathrm{Var}[\Delta\varepsilon]$ 的闭式常数）；"退化乘性扩散的随机吹起引理"（新）：$V=\varepsilon^{1/2}$ 是**超鞅**、$u=2\varepsilon^{-1/2}$ 是**下鞅**（仅扩散区 $\varepsilon\ge\varepsilon_{\rm sat}=C_{\rm sat}\eta^2$；$p=2$ 用 $u=1/\varepsilon$）并给 $\mathbb E T_\rho$ 的显式上界；$\varepsilon_\star^{\rm step}=K_G/\Lambda_G^2\asymp 15.74/G$（$120^\circ$ 池，population std）、$\asymp 19.04/G$（sample std）；A=2 精确核：$\varepsilon_\star=S/(\Delta^2G)$、停滞（advantage collapse）判据 | **已证**（含显式常数与 $1-\delta$ 版本；A=2 处为闭式） |
| **III** | "样本过程按 ODE 以 $t^{-2}$ 收敛" 的**证伪** | A=2 精确见证（$2^G$ 枚举）：sample std 时 $\varepsilon_nt_n^2\xrightarrow{P}+\infty$（故不可能收敛到 $4/\Lambda^2$；固定 $\eta$ 的精确高斯 CLT 不声称，涨落 $\Theta(\sqrt\eta)$ 由 S4 数值支持）；population std 时 $\liminf n^2\varepsilon_n=0$、$\limsup n^2\varepsilon_n=\infty$ a.s.（无极限）；对称镜像池：$\mathrm{logit}(\varepsilon_n)$ **精确鞅**（停滞）；$120^\circ$ 池：$\log\varepsilon$ 每步噪声 $\eta\sqrt{K_G}$ **不随 $\varepsilon$ 消失**，$\varepsilon_nt_n^2$ 的 10/50/90% 分位带随 $t$ 增宽、$\mathrm{Var}/E^2$ 随 $t$ 增长；**鞅部分的自归一 CLT 给 $M_n/\sqrt{\langle M\rangle_n}\Rightarrow\mathcal N(0,1)$**（确定性归一见 §5.4），而 $D_n$ 的方差比实测 $\mathrm{Var}(D_n)/(\eta^2K_Gn)\approx0.77$–$0.88$（$t=20$–$200$，S13d），故 $D_n$ 也是 $\Theta(\eta\sqrt n)$ 的非退化涨落（**不**声称其精确 CLT）。**定理形式**：对每个固定 $\eta>0$，$t^{-2}$ 的**常数不依概率复现**；只有 $\eta\to0$（固定时间窗）或 population-std 理想化才恢复 $4/(\kappa_G\Lambda_\infty)^2 t^{-2}$ | **已证伪**（A=2 处严格；$120^\circ$ 池：鞅 CLT + 路径级数值，弱论断） |

**一句话**：$t^{-2}$ 律是 **population std（oracle）归一化 + $\eta\to0$** 的产物；真实的
sample std 有限 $G$ 算法在顶点附近因**冻结边退化**而更慢：$120^\circ$ 池的前导阶渐近是
$\varepsilon\sim Ct^{-1/2}$（$t^{-2}$ 与 $t^{-1}$ 都不对）；A=2 K=1 (S) 的 $\varepsilon_nt_n^2$ 依概率发散、
`nε_n` 的精确极限律不声称（扩散尺度见 §5.1(iii)）；A=2 K=1 (P) 的 $\liminf n^2\varepsilon_n=0$、$\limsup n^2\varepsilon_n=\infty$；
$120^\circ$ 池的随机链在固定 $\eta$ 下 $\log\varepsilon$ 的鞅部分满足 $M_n/(\eta\sqrt{K_Gn})\Rightarrow\mathcal N(0,1)$，
且实测 $\mathrm{Var}(D_n)=\Theta(\eta^2n)$（比值 $0.77$–$0.88$，不收缩），$t^{-2}$ 的常数不依概率复现。

---

## 1. 设定（与原文一致的量词）

### 1.1 算法

有限动作集 $\mathcal A=\{0,\dots,A-1\}$；$K$ 个 prompt，混合权重 $\mu\in\Delta_K^\circ$；
奖励向量 $r_q\in\mathbb R^A$；tabular softmax
$\pi_\theta(a)=e^{\theta_a}/\sum_b e^{\theta_b}$。一轮 GRPO：

1. 每个 prompt $q$ 独立采**自己的** $G$ 个 i.i.d. 动作 $a_{q,1},\dots,a_{q,G}\sim\pi_\theta$；
2. $R_{q,i}=r_q(a_{q,i})$、$\bar R_q=\frac1G\sum_iR_{q,i}$、
   $s_q=\bigl(\frac1G\sum_i(R_{q,i}-\bar R_q)^2\bigr)^{1/2}$；
3. 估计量
   $$
   \hat g=\sum_{q=1}^K\mu_q\,\hat g_q,\qquad
   \hat g_q=w_q\cdot\frac1G\sum_{i=1}^G (R_{q,i}-\bar R_q)\bigl(e_{a_{q,i}}-\pi\bigr);
   $$
4. 更新 $\theta_{n+1}=\theta_n+\eta\,\hat g,\quad \pi_{n+1}=\mathrm{softmax}(\theta_{n+1})$。

**两个权重类**（全项目统一）：
$$
\text{(P) population std：} w_q=\frac1{\sigma_q(\pi)},\quad \sigma_q=\mathrm{sd}_\pi(r_q);
\qquad
\text{(S) sample std：} w_q=\frac1{s_q}\ \ (s_q=0\Rightarrow\hat g_q=0).
$$
本文所有"$F_G$"都是**精确期望流**
$$
F_G(\pi)=\mathbb E[\hat g\mid\theta],\qquad \dot\theta=F_G,\qquad
\dot\pi=\Pi(\pi)F_G=\pi\circ(F_G-\langle\pi,F_G\rangle),
$$
（最后一个等号对 tabular softmax 精确）。$F_\infty:=\lim_{G\to\infty}F_G$（(P) 类）。

### 1.2 两个测试池（共享）

* **$120^\circ$ 池**（父项目 §13.6.1，反学习实例）：
  $|A|=K=3$、$\mu=(\tfrac12,\tfrac3{10},\tfrac15)$、
  $r_1=(1,-1,0)$、$r_2=(0,1,-1)$、$r_3=(-10,0,10)$；目标顶点 $e_0$（**最差**动作）。
* **one-hot 族**：$r_q=\sigma_qe_q$、$K=|A|=3$、$\mu=(\tfrac12,\tfrac3{10},\tfrac15)$、
  $\sigma=(3,3,30)$（本文的 $\varepsilon_1(G)$ 表用它；与父项目 17.8-I 同池）。

### 1.3 顶点图与吹起坐标

沿父项目约定：$\varepsilon=1-\pi_0$、$y_b=\pi_b/\varepsilon$、
$\Delta_{q,b}=r_q(0)-r_q(b)$、$s_q(y)=\bigl(\sum_by_b\Delta_{q,b}^2\bigr)^{1/2}$、
$h_b(y)=\kappa_G\sum_q\mu_q\Delta_{q,b}/s_q(y)$、
$\Lambda(y)=\sum_b(1+y_b)y_bh_b(y)$、
$\Theta(s,0):=\lim_{y\to0}\varphi(y)/y=-\Phi(0)$（一阶）、
$\Theta(s,1):=\lim_{y\to1}\varphi(y)/(1-y)^2=\Phi'(1)$（二阶系数）等（详见 §3.1）。
（$A=3$ 时 $y_1=y$、$y_2=1-y$，横截场 $\varphi(y)=-y(1-y)\Phi(y)$，
$\Phi(y)=y\,h_1(y)-(1-y)h_2(y)$。）

---

## 2. 精确事实（全部有初等证明）

**(2.1) 精确一步律与 $\kappa_G$ 因子。** 给定群组计数 $n_q$（$\sum_an_{q,a}=G$）记
$p_q=n_q/G$，则
$$
\hat g_q=w_qM_q(p_q),\qquad M_q(p)=\mathrm{diag}(p)r_q-(p\cdot r_q)\,p .
$$
**恒等式**（无条件、对任意 $\pi$、任意 $G\ge1$）：
$$
\mathbb E\bigl[M_q(\hat p_q)\bigr]=\kappa_G\,\Pi r_q,\qquad \kappa_G=1-\tfrac1G .
$$
故 **(P) 类**：$F_G=\kappa_G\sum_q\mu_q\sigma_q^{-1}\Pi r_q=\kappa_G F_\infty$（**精确**，非渐近）。
（M0 验证：40 组随机 $(\pi,G)$ 最大偏差 $1.4\times10^{-16}$，`run_all` S0。）

**(2.2) 样本 std 的精确期望是有限和。** (S) 类的 $\mathbb E[\hat g_q]=\sum_n P_\pi(n)\frac{M_q(n/G)}{s_q(n/G)}$
是对 $\binom{G+A-1}{A-1}$ 个计数的**有限有理和**（唯一非有理处是 $\sqrt{s_q^2}$）。
这就是"$2^G$ 精确枚举器"的全部内容（`infra/model.py`，`infra/kernel_a2.py`）。

**(2.3) 三项展开**（父项目 proof/15 定理 15.6，本文复用）：
对固定内点 $\pi$、$G\to\infty$，
$$
F_G^{(S)}=F_\infty+\frac1G\sum_q\mu_q\Bigl[-\frac{\Pi((r_q-\bar r_q)^3)}{2\sigma_q^3}
+\frac{3\,\Pi r_q\,\mathrm{Var}_\pi((r_q-\bar r_q)^2)}{8\sigma_q^5}\Bigr]+O(G^{-2}).
$$
（数值核对：$\pi=(0.5,0.3,0.2)$ 上 $G=4,8,16,32$ 的误差满足 $G^2\|\text{err}\|=O(1)$，
值域 $0.20$–$1.53$，`run_all` S1，其中 one-hot 行用 $\sigma=\mathbf 1$；
三段展开的 $\delta F$ 依赖 $\sigma$，但本文用到的 $c_G,C_G$（§3.4）只依赖 $\operatorname{sgn}(\Delta)$，
对任意 $\sigma>0$ 不变。）

---

## 3. 命题 I：有限 $G$ 期望 drift 的盆地与阈值

### 3.1 结构迁移的四个对象与它们的有限 $G$ 命运

父项目把 $\Pi F_\infty$ 在顶点附近的证明结构拆成四件可检验的事：
**(a)** 显式 Lyapunov 函数（图上无环）；**(b)** 横截场 $\Phi$ 的零点个数与符号模式；
**(c)** 径向指数 $\Lambda$；**(d)** 边界符号 $\Theta(s,0)>0>\Theta(s,1)$。下表是它们在有限 $G$ 的命运：

| 对象 | (P) population std | (S) sample std |
|---|---|---|
| $\Pi F_G$ 与 $\Pi F_\infty$ | **精确** $\Pi F_G=\kappa_G\Pi F_\infty$ | 只在内点紧图 $O(1/G)$；顶点处 $O(1/(G\varepsilon))$，**非一致** |
| $\Phi$ 的零点/符号 | $y^\ast_G=y^\ast_\infty$，符号模式一致 | 顶点区域结构改变（§3.3），$\varepsilon\lesssim1/G$ 时无意义 |
| $\Lambda_G$ | $\kappa_G\Lambda_\infty$ | 不存在（径向指数改为 $c_G$） |
| 边界符号 | $\Theta_G=\kappa_G\Theta_\infty$，同号 | $y=0$ 线性排斥（(S) 横向流 $\mathrm dy/\mathrm d\tau=+0.6\sqrt{G-1}\,y(1-y)^2$，$y\to0$ 系数 $+0.6\sqrt{G-1}>0$；$0.6=3/5=\sum_q\mu_q\operatorname{sgn}(\Delta_{q,2})$）；$y=1$ 是**精确冻结边**、样本流下横截吸引（与 (P) 的 $\Theta(s,1)=\Phi'(1)=-0.3375\kappa_G<0$ 反号） |
| 盆地 | 与 $G=\infty$ 相同 | 显式阈值楔形 $\{\varepsilon<\varepsilon_1(G,\delta)\}\cap\{y\le1-\delta\}$（I-C，精确）+ 冻结边；全单纯形版本仅数值 |

### 3.2 定理 I-P（population std：精确迁移；`run_all` S0b、S6）

**定理 I-P.** 对任意池、任意 $G\ge2$，恒等式 $\Pi F_G=\kappa_G\Pi F_\infty$ 成立；
因此**凡是对 $\Pi F_\infty$ 已证的轨道级结论**（本交付具体使用两个已证池：$120^\circ$ 池的
父项目 13.9″ 与 one-hot 族的 17.8-I）都可逐条迁移：
1. 两条流的轨道**相同**，时间按 $t\mapsto\kappa_G t$ 重标定；
2. 对 $120^\circ$ 池：$y^\ast_G=y^\ast_\infty=0.708577796\ldots$（与 $G$ 无关，
   $\Lambda_G=0.254091326\ldots\cdot\kappa_G$）、$\Theta(s,0)=\kappa_G\cdot0.6>0$、
   $\Theta(s,1)=-\kappa_G\cdot0.3375<0$；对任意 $\pi(0)\in\operatorname{int}\Delta_3$，
   $$
   \pi(t)\to e_0,\qquad 1-\pi_0(t)\sim\frac{4}{(\kappa_G\Lambda_\infty)^2\,t^2};
   $$
3. 对 one-hot 族：父项目 17.8-I 的认证阈值 $s_{\max}^2=0.366025\ldots$ 在 $\kappa_G$ 重标定下**不变**
   （本文定理 I-P 的迁移；**该数值来自父项目，本交付未独立重证**）。注意它与
   “$\Lambda_0/(2M_\Theta)$”型阈值（父项目给 $0.0140$）是**两个不同定义**，不可混用；
   本文自己的显式阈值是引理 I-C 的 $\varepsilon_1(G)$（§3.5）。
   盆地 $\{1-\pi_0<\varepsilon_1\}$ 对每个 $G$ 成立（因为 $\Lambda_0$ 与 $M_\Theta$ 同时乘 $\kappa_G$，
   比值不变；且 $\dot\varepsilon=-\varepsilon^{3/2}\kappa_G g$ 的符号与
   $\varepsilon\Theta$ 的比较都不含 $\kappa_G$）。

**证明**：1 是 (2.1) 的直接推论（$F_\infty=\sum\mu_q\sigma_q^{-1}\Pi r_q$ 与 $G$ 无关）；
2 中 $\Phi_G=\kappa_G\Phi_\infty$（$\kappa_G$ 是正常数，零点与符号模式不变），
故父项目定理 13.9′/13.9″ 的每条轨道结论逐字迁移，速率常数替换 $\Lambda_G=\kappa_G\Lambda_\infty$；
3 中 $\varepsilon_1=\Lambda_0/(2M_\Theta)$ 是"径向下界 / 横向余项上界"的比值，两者都 $\propto\kappa_G$。$\square$

**数值表**（`run_all` S0b）：

| $G$ | $y^\ast_G$ | $\Lambda_G$ | $\Lambda_G/\kappa_G$ | $4/\Lambda_G^2$ |
|---|---|---|---|---|
| 2 | 0.708577796691 | 0.127045663 | 0.254091326 | 247.82 |
| 3 | 0.708577796691 | 0.169394218 | 0.254091326 | 139.400 |
| 8 | 0.708577796691 | 0.222329911 | 0.254091326 | 80.922 |
| 16 | 0.708577796691 | 0.238210619 | 0.254091326 | 70.492 |

### 3.3 引理 I-A′（横向场的符号稳定性）与引理 I-B（阈值移动）

**引理 I-A′（横向场的符号稳定性，显式余项）.** 设横向场 $\varphi_\infty\in C^1[0,1]$（$\mathrm dy/\mathrm d\tau=\varphi_\infty$）
满足：$\varphi_\infty>0$ 于 $(0,y^\ast)$、$\varphi_\infty<0$ 于 $(y^\ast,1)$（$y^\ast$ 唯一零点，
**向上型 $\Phi_\infty$**：$\Phi_\infty<0$ 于 $(0,y^\ast)$、$>0$ 于 $(y^\ast,1)$），且
$\varphi_\infty'(y^\ast)\le-c_1<0$（$y^\ast$ 稳定）。又设 $\varphi_G=\varphi_\infty+\rho_G$，
$\|\rho_G\|_\infty\le r_0$、$\|\rho_G'\|_\infty\le r_1<c_1/2$。则由 $\varphi_\infty'$ 的连续性，
存在 $\delta_1>0$ 使 $\varphi_\infty'\le-c_1/2$ 于 $|y-y^\ast|<\delta_1$。则：
**(i)** 存在 $\delta\le\delta_1$ 使 $|y-y^\ast|\ge\delta$ 时 $\varphi_G$ 与 $\varphi_\infty$ 同号（只要
$r_0<\min_{|y-y^\ast|\ge\delta}|\varphi_\infty(y)|$）；**(ii)** 在 $|y-y^\ast|<\delta$ 内
$\varphi_G'\le-c_1/2+r_1<0$，故 $\varphi_G$ 严格递减、在 $(y^\ast-\delta,y^\ast+\delta)$ 内**恰有一个**零点 $y^\ast_G$，且
$$
|y^\ast_G-y^\ast|\le\frac{r_0}{c_1/2-r_1}.
$$
特别地符号模式（先正后负）不变。两个边界符号
$\Theta(s,0):=\lim_{y\to0}\varphi(y)/y>0$、$\Theta(s,1):=\lim_{y\to1}\varphi(y)/(1-y)^2=\Phi'(1)<0$
在**加权**条件下保持：$|\rho_G(y)|\le r_0$ 于 $y\le\tfrac12$ 且 $|\rho_G(y)|\le r_2(1-y)^2$ 于 $y\ge\tfrac12$，
只要 $r_0<\Theta(s,0)/2$、$r_2<|\Theta(s,1)|$（因为 $\varphi$ 在 $y=0$ 线性、在 $y=1$ 二次消失）。

**证明**：(i) 三角不等式；(ii) 中值定理（同报告 §3.3 的论证，但对象是**横向场 $\varphi$**，
不是 $\Phi$——注意 $\Phi$ 在 $y^\ast$ 处是**向上穿零**（$\Phi'(y^\ast)>0$），
而 $\varphi=-y(1-y)\Phi$ 向上到下方（$\varphi'(y^\ast)=-[y(1-y)]_{y^\ast}\Phi'(y^\ast)<0$），
两者相差一个正常因子 $y(1-y)$）。
**数值（$120^\circ$ 池）**：$\Phi'_\infty(y^\ast)>0$、$\varphi'_\infty(y^\ast)<0$、
$\Phi_\infty(0)=-0.6\kappa_G$（$\Theta(s,0)=0.6\kappa_G$）、$\Phi_\infty(1)=0$ 且
$\Phi_\infty'(1)=-0.3375\kappa_G$（二次退化：$\Theta(s,1)=\Phi'(1)=-0.3375\kappa_G<0$ 为二次系数）。$\square$

**引理 I-B（阈值移动）.** 记父项目的显式阈值
$\varepsilon_1=\Lambda_0/(2M_\Theta)$，其中 $\Lambda_0\le\min\Lambda$、
$M_\Theta$ 是半径 $\varepsilon$ 的横向余项上界。若 $\Lambda_G=\Lambda_\infty+\rho_\Lambda$、
$M_\Theta(G)=M_\Theta(\infty)+\rho_M$，则
$$
\bigl|\varepsilon_1(G)-\varepsilon_1(\infty)\bigr|\ \le\
\frac{M_\Theta(\infty)|\rho_\Lambda|+\Lambda_0|\rho_M|}{2M_\Theta(\infty)^2(1+\rho_M/M_\Theta(\infty))}
+O(\rho^2),
$$
且 $4/\Lambda_G(y^\ast_G)^2=4/\Lambda_\infty(y^\ast)^2+O(|y^\ast_G-y^\ast|+|\rho_\Lambda|)$。
**在 (P) 类**，由定理 I-P，$\rho_\Lambda=(\kappa_G-1)\Lambda_\infty$、$\rho_M=(\kappa_G-1)M_\Theta$，
代入即得 $\varepsilon_1(G)=\varepsilon_1(\infty)$ **精确**（两项误差抵消）。
**在 (S) 类**，由 (2.3) 与引理 I-A′，$\rho_\Lambda,\rho_M=O(1/G)$（紧图内），
于是 $\varepsilon_1(G)=\varepsilon_1(\infty)+O(1/G)$。
**诚实标注**：本文只证了 $O(1/G)$ 的**阶**，没有把 $\sigma_{\min},c_1$ 方向的显式常数算出来
（那需要把 (2.3) 的 $O(G^{-2})$ 余项常数显式化）；因此这一条是"存在 $G_0$"式的陈述。
下一步（若继续）：用 §3.4 的精确枚举器在每个盒上给 $r_0,r_1$ 的区间上界，把 $G_0$ 算成数字。

**注**：引理 I-A′/I-B 的适用区域要求 $r_0,r_1$ 有限；由 (2.3)，$r_0,r_1=O(1/(G\sigma_{\min}^3))$。
因此对每个固定紧图，$G\ge G_0(\sigma_{\min})$ 后结论成立；$G_0$ 可由三项展开的显式常数算出。
这正是计划里"$O(1/G)$ 界太松时退为存在 $G_0$"的预案的**可计算版本**。

### 3.4 定理 I-S（sample std 的顶点退化：指数 $3/2\to2$）

**定理 I-S（= `proof/w1.md` 定理 W1.6）.** 设池满足对一切 $q,b\ne0$：$\Delta_{q,b}\ne0$（$120^\circ$ 池满足）。
在顶点图内固定 $y\in(0,1)$，$G\ge2$，$\eta\to0$。则 (S) 类精确期望流满足
$$
\dot\varepsilon=-\,c_G(y)\,\varepsilon^{2}+O(\varepsilon^{3}),\qquad
c_G(y)=\sqrt{G-1}\sum_q\mu_q\sum_{b}y_b(1+y_b)\operatorname{sgn}(\Delta_{q,b})\ >0,
$$
$$
\mathrm{Var}(\Delta\varepsilon\mid\pi)=\eta^2C_G(y)\varepsilon^{3}+O(\eta^3,\eta^2\varepsilon^4),\qquad
C_G(y)=\Bigl(1-\frac1G\Bigr)\sum_q\mu_q^2\sum_{b}y_b(1+y_b)^2,
$$
其中第二个和只对 $\Delta_{q,b}\ne0$ 的 $b$ 取（$\Delta=0$ 的样本内 std 为 $0$，更新恒为零）。
**推论**：(i) 顶点吹起的指数从 $3/2$（population）变为 $2$，ODE 解是 $\varepsilon(t)\sim(c_Gt)^{-1}$，
**不是** $t^{-2}$；(ii) 横截速度 $\dot y=\varepsilon y(1-y)(V_1-V_2)+O(\varepsilon^2)$，一般 $\ne0$，
slow–fast 分离消失；(iii) 三项展开在顶点不可能是 $O(1/G)$ 的一致扰动
（修正项与主项之比为 $\Theta(1/(G\varepsilon))$）。

**证明**（要点）：对每个 $q$，按"非顶点样本数" $k$ 分解 $\mathbb E[\hat g_q]$：
$k=0$ 时 $M_q=0$；$k=1$（计数 $n=(G-1)e_0+e_b$）的概率为 $G\varepsilon y_b(1-\varepsilon)^{G-1}$，
且 $s_q=\sqrt{G-1}\,|\Delta_{q,b}|/G\,(1+O(\varepsilon))$、
$M_q=\frac1G(1-\frac1G)(r_q(b)-r_q(0))(e_b-e_0)$，故对 $\hat g_q$ 的贡献为
$-\varepsilon\sqrt{G-1}\,\mathrm{sgn}(\Delta_{q,b})\,y_b(e_b-e_0)+O(\varepsilon^2)$；
$k\ge2$ 的贡献 $O(\varepsilon^2)$。求和得 $\mathbb E[\hat g]=\varepsilon V(y)+O(\varepsilon^2)$，
$V=\sum_q\mu_qV_q$，$V_q=-\sqrt{G-1}\sum_by_b\mathrm{sgn}(\Delta_{q,b})(e_b-e_0)$。
代入 $\dot\pi=\pi\circ(F-\langle\pi,F\rangle)$ 得
$\dot\pi_b=\varepsilon^2y_b(V_b-V_0)+O(\varepsilon^3)$，故
$\dot\varepsilon=\sum_b\dot\pi_b=-\varepsilon^2\sum_by_b(V_b-V_0)+O(\varepsilon^3)$，
把 $V_b-V_0$ 展开即得 $c_G$。方差部分：对偶 $L(v)=\sum_by_b(v_b-v_0)$，
$\hat g$ 的各 prompt 部分独立，
$\mathrm{Var}(L(\hat g_q))=G\varepsilon\sum_by_b(Lu_{q,b})^2+O(\varepsilon^2)$，
其中 $u_{q,b}=-(1-\frac1G)(G-1)^{-1/2}\mathrm{sgn}(\Delta_{q,b})(e_b-e_0)$、
$Lu_{q,b}=-(1-\frac1G)(G-1)^{-1/2}(1+y_b)\mathrm{sgn}(\Delta_{q,b})$，
代入即得 $C_G$。$\square$

**证书表**（`run_all` S2、S8；S13 给区间证书；$y=y^\ast$；闭式，$G=2,4,8,16$）：

| 池 | $G$ | $c_G(y^\ast)$ | $C_G(y^\ast)$ | $\varepsilon_\star^{\rm step}=C_G/c_G^2$ | $\varepsilon_\star^{\rm step}\cdot G$ |
|---|---|---|---|---|---|
| $120^\circ$ | 2 | 0.225809462 | 0.485361247 | 9.518770 | 19.037540 |
| $120^\circ$ | 4 | 0.391113462 | 0.728041871 | 4.759385 | 19.037540 |
| $120^\circ$ | 8 | 0.597435681 | 0.849382183 | 2.379692 | 19.037540 |
| $120^\circ$ | 16 | 0.874556287 | 0.910052339 | 1.189846 | 19.037540 |
| one-hot | 2 | 0.359132726 | 0.377753566 | 2.928860 | 5.857720 |
| one-hot | 4 | 0.622036128 | 0.566630350 | 1.464430 | 5.857720 |
| one-hot | 8 | 0.950175881 | 0.661068741 | 0.732215 | 5.857720 |
| one-hot | 16 | 1.390915068 | 0.708287937 | 0.366107 | 5.857720 |

$c_G$ 与 $C_G$ 的闭式与精确枚举器的 $\eta\to0$ 生成元在 $\varepsilon=10^{-8}$ 处一致到
$\sim10^{-7}$ 相对误差（`run_all` S2）；在 $\varepsilon=10^{-4}$ 处截断误差为 $O(\varepsilon)$，
实测 $C_G$ 相对误差 $\le3.3\times10^{-3}$（$G\le32$；逐 $G$ 值见 S2 的 `C_G_rel_err` 列）。

### 3.5 盆地、冻结边与 $\varepsilon_1(G)$ 的完整陈述

**推论 W1.9（$120^\circ$ 池 sample std 的盆地；报告 §3.5 的 I-S′）.** 在 (S) 类：
1. **冻结边**：面 $\{\pi_2=0\}$（即 $\pi=(1-\varepsilon,\varepsilon,0)$）上
   $\mathbb E[\hat g]\equiv0$ **恒等**（不是"近似"）：因为在该面上每条 prompt 的贡献都是
   $\mathrm{sgn}(\Delta_{q,1})\sqrt{\hat p_0\hat p_1}(e_0-e_1)$，与奖励尺度无关，而
   $\sum_q\mu_q\mathrm{sgn}(\Delta_{q,1})=\frac12-\frac3{10}-\frac15=0$。
   故该面整体不变、流恒同（`proof/w1.md` §W1.5 的五行证明；
   精确枚举器在 $G=2,4,8,16$、$\varepsilon\in\{0.7,0.3,10^{-2},10^{-4},10^{-6}\}$ 上给
   $\max_{G}\max|\mathbb E[\hat g]|\le1.4\times10^{-17}$（浮点残差；精确算术下恒为 $0$），`run_all` S0c）。
2. 因 (1)，$e_0$ 的**盆地不含**冻结边。**显式阈值（引理 I-C）**：记
   $F=F_1+F_2$（$F_1$ 为恰一个非顶点样本的层，$F_2$ 为其余），则有**精确恒等式**
   $$
   \frac{\mathrm d\varepsilon}{\mathrm dt}=\varepsilon(1-\varepsilon)L(F),\qquad
   L(F)=\sum_by_bF_b-F_0,
   $$
   且 $F_1=\varepsilon(1-\varepsilon)^{G-1}V$、$L(F_1)=-\varepsilon(1-\varepsilon)^{G-1}c_G(y)$，
   故
   $$
   \dot\varepsilon=-c_G(y)\varepsilon^2(1-\varepsilon)^G+\varepsilon(1-\varepsilon)L(F_2),
   \qquad
   |L(F_2)|\le B_G(\varepsilon_0)\,\varepsilon^2\quad(\varepsilon\le\varepsilon_0),
   $$
   其中 $B_G(\varepsilon_0)$ 是**显式有限和**
   $$
   B_G(\varepsilon_0)=2\sum_q\mu_q\sum_{n:\,k_n\ge2}\binom{G}{n}M(n_1,n_2)\,\varepsilon_0^{k_n-2}\max_a|v_q(n)_a|,
   \quad M(n_1,n_2)=\max_{y\in[0,1]}y^{n_1}(1-y)^{n_2}.
   $$
   于是对任意 $\delta>0$、$\varepsilon\le\varepsilon_1(G,\delta):=\min\{\varepsilon_0,\ c_G^{\min}(\delta)(1-\varepsilon_0)^G/B_G(\varepsilon_0)\}$，
   $$
   \dot\varepsilon\le-c_G^{\min}\varepsilon^2(1-\varepsilon)^G+B_G\varepsilon^3(1-\varepsilon)
   =-\varepsilon^2(1-\varepsilon)\bigl[c_G^{\min}(1-\varepsilon)^{G-1}-B_G\varepsilon\bigr].
   $$
   括号 $\ge c_G^{\min}(1-\varepsilon_0)^{G-1}\varepsilon_0>0$（比值分支用
   $B_G\varepsilon\le c_G^{\min}(1-\varepsilon_0)^G$；cap 分支同理），故 $\dot\varepsilon<0$ **严格**，
   显式裕量 $c_G^{\min}\varepsilon_0(1-\varepsilon_0)^{G-1}\varepsilon^2(1-\varepsilon)$。
   **数值（$\delta=0.05$，`run_all` S12；S13 给区间证书）**：
   $\varepsilon_1=5.33\times10^{-2}$（$G=2$）、$3.42\times10^{-3}$（$G=4$）、
   $1.15\times10^{-3}$（$G=8$）、$4.06\times10^{-4}$（$G=16$）；在 $\varepsilon=\varepsilon_1$
   处精确枚举器对 $y\in\{0.5,0.8,0.9,0.95\}$ 全部给 $\dot\varepsilon<0$。
   S13 的区间证书（$\delta=0.05$，$\varepsilon_0=0.08,0.02,0.02,0.02$）宽度 $\le7\times10^{-13}$，逐项含上述值。
3. 对 $y<1$（$s:=1-y$），精确期望流满足
   $$
   \dot s=-0.6\sqrt{G-1}\,\varepsilon\,(1-s)s^2(1+O(\varepsilon)),\qquad
   \dot\varepsilon=-c_G(y)\varepsilon^2(1+O(\varepsilon)),
   $$
   $c_G(y)=0.6\sqrt{G-1}(1-y)(2-y)=0.6\sqrt{G-1}(1+s)s$。故 $s$ **单调减（$y\to1$，趋向冻结边）**、
   $\varepsilon$ 单调减。
4. **速率退化（新，修正前稿的 $t^{-1}$ 结论）**：合并两式得
   $$
   \frac{\mathrm ds}{\mathrm d\varepsilon}=\frac{(1-s)s}{(1+s)\varepsilon}+o(1)
   \quad\Longrightarrow\quad
   \frac{s}{(1-s)^2}=K\varepsilon,\quad K=\frac{s_0}{(1-s_0)^2\varepsilon_0}.
   $$
   于是 $s\approx K\varepsilon$（小 $s$），代入径向方程得
   $$
   \dot\varepsilon\approx-0.6\sqrt{G-1}\,K\,\varepsilon^3
   \quad\Longrightarrow\quad
   \varepsilon(t)\sim\frac{C}{\sqrt t},\qquad
   C=\bigl(1.2\sqrt{G-1}\,K\bigr)^{-1/2}.
   $$
   （$G=8$、$y_0=y^\ast$、$\varepsilon_0=10^{-2}$：$K=58.04$、$C=0.0737$；
   对**精确有限 $\varepsilon$ 流**做 RK4 积分（`run_all` S10）给
   $\varepsilon\sqrt t=0.07496$（$t=2\times10^4$）、$0.07434$（$4\times10^4$）、
   $0.07388$（$8\times10^4$），与 $C=0.0737$ 一致；不变式 $K(t)=s/((1-s)^2\varepsilon)$
   从 $58.04$ 漂到 $59.53$（$\le2.6\%$，$O(\varepsilon)$ 修正）。前稿把中间窗口误读成 $t^{-1}$；
   正确的渐近指数是 $1/2$。）
5. 数值：从冻结边外的任意随机内点出发，$\eta$ 小、$G=2,4,8,16$ 时
   轨迹都向 $\varepsilon\to0$（$\pi\to e_0$）收敛，但 $y\to1$（`run_all` S5 的 sample 行、
   S10 的精确流积分）。**严格证明的盆地**是楔形
   $\{\varepsilon<\varepsilon_1(G,\delta)\}\cap\{y\le1-\delta\}$（引理 I-C 的径向单调）；
   全单纯形 $\Delta^\circ\setminus\{$冻结边$\}$ 的版本目前只有数值支持，不是严格结论。

对 **one-hot 族**：$c_G(y)=\sqrt{G-1}\sum_q\mu_q\sum_by_b(1+y_b)\mathrm{sgn}(\Delta_{q,b})$
在 $[0,1]$ 上有正下界（本例最小值 $0.3550\sqrt{G-1}$，在 $y=0.7$），且 $y=1$ 不冻结。
**引理 I-C 同样适用**（$\delta=0$，$c_G^{\min}=0.3550\sqrt{G-1}$）：
$$
\varepsilon_1=3.00\times10^{-1}\ (G{=}2),\quad 4.10\times10^{-2}\ (G{=}4),\quad
1.61\times10^{-2}\ (G{=}8),\quad 5.69\times10^{-3}\ (G{=}16)
$$
（`run_all` S12；S13 给区间证书）；对 $\varepsilon\le\varepsilon_1(G)$ 有 $\dot\varepsilon<0$（严格证明），
故 $\{1-\pi_0<\varepsilon_1(G)\}$ 是显式盆地。

**（P）类的交叉检验**：对精确有限 $\varepsilon$ 流做积分（S10），$G=8$、$\varepsilon_0=10^{-2}$、
$y_0=y^\ast$ 时 $\varepsilon t^2=22.55$（$t=100$）、$38.66$（$t=200$），沿
$\varepsilon^{-1/2}(t)=10+\tfrac12\Lambda_Gt$ 收敛到 $4/\Lambda_G^2=80.922$；与 ODE 吻合。

**阈值表（$G=2,4,8,16$ 汇总；计划要求的"数字表"）**：

| 池 / 归一化 | $G=2$ | $G=4$ | $G=8$ | $G=16$ | 盆地 |
|---|---|---|---|---|---|
| one-hot，(P) | $\varepsilon_1=0.366025$ | 同 | 同 | 同 | $\{1-\pi_0<0.366025\}$（与 $G$ 无关） |
| one-hot，(S) | $c_G=0.3591$；$\varepsilon_1=0.300$ | $0.6220$；$4.10\times10^{-2}$ | $0.9502$；$1.61\times10^{-2}$ | $1.3909$；$5.69\times10^{-3}$ | $\{1-\pi_0<\varepsilon_1(G)\}$（引理 I-C，$\delta=0$；$c_G\ge0.3550\sqrt{G-1}>0$） |
| $120^\circ$，(P) | 全单纯形（$\Lambda_G>0$，13.9″ 迁移） | 同 | 同 | 同 | $\operatorname{int}\Delta_3$ |
| $120^\circ$，(S) | $c_G=0.2258$；$\varepsilon_1(2,0.05)=5.33\times10^{-2}$ | $0.3911$；$3.42\times10^{-3}$ | $0.5974$；$1.15\times10^{-3}$ | $0.8746$；$4.06\times10^{-4}$ | $\Delta^\circ\setminus\{$冻结边$\}$；$\{\varepsilon<\varepsilon_1(G,\delta)\}\cap\{y\le1-\delta\}$ 由引理 I-C 严格证明（$\delta=0.05$ 的值见列） |

**与计划预案的对照**：计划的"$\varepsilon_1(G)$ 数值表"在此实现为
$c_G,C_G,\varepsilon_\star$ 的闭式 + 证书（上表），以及 (P) 类的精确 $\varepsilon_1(G)=\varepsilon_1$；
没有出现"$G=2$ 时盆地为空集"的情形——$G=2$ 时 $c_G>0$、盆地非空（$120^\circ$ 池
$\varepsilon_1(2,\delta)>0$；one-hot 的 $\varepsilon_1(2)=0.300$）；已明确写出并给出见证（上表第一行）。

---

## 4. 命题 II：随机吸收、噪声地板与停时界

### 4.1 精确一步矩引理（`run_all` S3、S8）

**引理 II-1（A=2 镜像池，闭式；= `proof/w2.md` 命题 W2.1–系 W2.3）.** $A=2$、$K=2$、$r_1=(1,0)$、$r_2=(0,1)$、
$\mu=(\mu_1,\mu_2)$、(S) 类、独立群组，$\varepsilon=\pi_1$。记 $M_j\sim\mathrm{Bin}(G,\varepsilon)$、
$X(m)=\sqrt{m(G-m)}/G$。则**精确**：
$$
\hat g=\bigl(\mu_1X(M_1)-\mu_2X(M_2)\bigr)(1,-1),\qquad
\varepsilon'=\frac{\varepsilon e^{-2\eta c}}{1-\varepsilon+\varepsilon e^{-2\eta c}},\quad
c=\mu_1X(M_1)-\mu_2X(M_2),
$$
$$
\mathbb E[\Delta\varepsilon]=-2\eta\varepsilon(1-\varepsilon)(\mu_1-\mu_2)\mathbb E[X]+O(\eta^2),\qquad
\mathrm{Var}[\Delta\varepsilon]=4\eta^2\varepsilon^2(1-\varepsilon)^2(\mu_1^2+\mu_2^2)\bigl(\mathbb E[X^2]-\mathbb E[X]^2\bigr)+O(\eta^3),
$$
$$
\mathbb E[X]=\sqrt{G-1}\,\varepsilon\,(1+O(\varepsilon)),\qquad
\mathbb E[X^2]=\frac{G-1}{G}\varepsilon(1-\varepsilon).
$$
因此 $\mathbb E[\Delta\varepsilon]=-\eta c_G\varepsilon^2(1+O(\varepsilon))$、
$\mathrm{Var}[\Delta\varepsilon]=\eta^2C_G\varepsilon^3(1+O(\varepsilon))$，**精确常数**
$$
c_G=2(\mu_1-\mu_2)\sqrt{G-1},\qquad C_G=4(\mu_1^2+\mu_2^2)\bigl(1-\tfrac1G\bigr).
$$
（数值：$G=2,4,8,16$、$\mu=(0.6,0.4)$ 时 $c_G=0.4,0.6928,1.0583,1.5492$、
$C_G=1.04,1.56,1.82,1.95$，与 $\varepsilon=10^{-4}$ 的枚举器一致到 $O(\varepsilon)$，`run_all` S3。）

**引理 II-2（$120^\circ$ 池，(P) 类；= `proof/w2.md` 命题 W2.4）.** 在紧图上
$$
\mathbb E[\Delta\varepsilon\mid\pi]=-\eta\Lambda_G(y)\varepsilon^{3/2}+O(\eta\varepsilon^2+\eta^2\varepsilon^{3/2}),\qquad
\mathrm{Var}[\Delta\varepsilon\mid\pi]=\eta^2K_G(y)\varepsilon^2+O(\eta^2\varepsilon^3),
$$
$$
K_G(y)=\frac{(1-1/G)^2}{G}\,W(y),\qquad
W(y)=\sum_q\mu_q^2\sum_{b}\frac{y_b(1+y_b)^2\Delta_{q,b}^2}{s_q(y)^2}.
$$
（$G=8$、$y^\ast$：$W=1.016183745$、$K_G=0.097251960$、$\Lambda_G=0.222329911$；
`run_all` S6b 在 $\varepsilon=10^{-3},10^{-5},10^{-7}$ 处给 $CX/\varepsilon^2=0.096746,0.097247,0.097252$
（→$K_G$，差为 $O(\varepsilon)$）。）

**注意与计划口径的差异（如实写出）**：计划草稿写
$\mathrm{Var}=\Theta(\eta^2G\varepsilon^3)$；在本设定（独立群组、$1/s$ 或 $1/\sigma$ 权重）的
**精确**计算给出上面两条：sample std 是 $\eta^2(1-1/G)\varepsilon^3$（$G$ 在分子，
$\varepsilon^3$ 一致），population std 是 $\eta^2(1-1/G)^2W\varepsilon^2/G$（指数是 $2$）。
$\varepsilon$ 的指数**决定 $t^{-2}$ 律是否幸存**（§5.3），故这里以精确值为准。

### 4.2 随机吹起引理（修正版；= `proof/w2.md` 引理 W2.5′）

> **修正记录（验收后）**：原稿的路径跳跃界 (H3) $|\Delta X|\le C\eta X^{p-1/2}$ 对两个模型都**不成立**；
> 其后继 (H3″) 也不能作为路径 a.s. 界——S13b 的精确联合枚举给出的是**线性化系数**
> （$120^\circ$ (P) $0.354\sqrt\varepsilon$；A=2 (S) $0.99\varepsilon$），有限 $\eta$ 的极端共谋事件
> （概率指数小）跳跃可达 $O(\varepsilon)$。因此本文**不设绝对跳跃的路径界假设**；穿越步过冲改用
> 相对/对数增量的路径界（$|\Delta X|\le C_j\eta X$、$|\Delta\log X|\le C_\ell\eta/\sqrt X$），
> 无条件 $L^2$ 矩不足以控制被穿越事件选中的那一步（见 `proof/w2.md` 注 W2.5′c）。
> 且 $V=\varepsilon^{1/2}$ 的超鞅性只在**扩散区**成立
> （S13c 精确一步律：$\eta=10^{-2}$ 时 $\varepsilon=10^{-6}$ 处 $\mathbb E[\Delta V]=+1.58\times10^{-10}>0$，
> 而 $\varepsilon=10^{-5},10^{-4}$ 处为负）。以下改为三阶矩条件 + 扩散区限定；
> 逃逸概率的 gambler's ruin 公式已删除（未证）。

**设定**：$[0,1]$ 上的适应过程 $(X_n)$，
$$
\mathbb E[X_{n+1}\mid\mathcal F_n]=X_n-\eta g_nX_n^p\bigl(1+O(\eta)+O(X_n)+\mathbf 1_{p=3/2}O(\eta X_n^{1-p})\bigr),\qquad
\mathrm{Var}[X_{n+1}\mid\mathcal F_n]=\eta^2K_nX_n^{2p-1}(1+o(1)),
$$
$$
\mathbb E[|X_{n+1}-X_n|^3\mid\mathcal F_n]\le C_3\eta^3X_n^{p+1},
$$
$$
|\Delta\log X|\le C_\ell\eta X^{-1/2}\ (p=\tfrac32),\qquad
|\Delta X|\le C_j\eta X\ (p=2)\quad\text{（路径界）}.
$$
$g_n\in[g_-,g_+]$、$K_n\in[K_-,K_+]$、$p\in\{\tfrac32,2\}$。
两条相邻模型都满足：$120^\circ$ (P) 的精确联合枚举（S13b）给
$\max|\Delta\varepsilon|\approx0.354\eta\sqrt\varepsilon$、$\mathbb E|\Delta\varepsilon|^3\approx0.0083\eta^3\varepsilon^{5/2}$
（线性化系数；A=2 (S) 给 $0.99$ 与 $2.315\eta^3\varepsilon^4$）。引理取保守上界
$C_3=0.224$（三角/凸性；S13b 同时打印）。**关于跳跃**：$|\Delta X|\le C\eta X^{1/2}$ 是**假的**
（极端尾部可达 $O(\varepsilon)$），但 $\log$/相对增量的路径界成立（$p=\tfrac32$：
$|\Delta\log X|\le C_\ell\eta/\sqrt X$；$p=2$：$|\Delta X|\le C_j\eta X$），
穿越步过冲正是用它控制的（见 (c) 与 `proof/w2.md` 注 W2.5′c）。
S13c 用**真实（有限 $\eta$）一步律**验证 (H2)/(H3′)：$120^\circ$ (P) 在 $\varepsilon=10^{-4},10^{-6}$ 处
$\mathrm{Var}/(\eta^2\varepsilon^2)=0.0916,0.0740$、$\mathbb E|\Delta\varepsilon|^3/(\eta^3\varepsilon^{5/2})=0.0074,0.0048$；
A=2 (S) $3.476,3.477$、$2.292,2.292$。
令 $\varepsilon_{\rm sat}:=C_{\rm sat}\eta^2$（$C_{\rm sat}$ 由 $K_+/g_-$、$C_3/g_-$ 显式给出，取足够大）；
局部展开在 $X\le X_0$（固定小常数）上使用，$\varepsilon_0=10^{-2}$ 满足。

**(a)（超鞅；仅在扩散区 $X\ge\varepsilon_{\rm sat}=\Theta(\eta^2)$）**
$$
V=X^{1/2}\ \text{是超鞅：}\ \mathbb E[\Delta V\mid\mathcal F]\le-\tfrac12g_-\eta X^{\,p-1/2}\bigl(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})\bigr)\le0 .
$$
（$p=\tfrac32$ 时漂移 $-\tfrac12g_-\eta X$；$p=2$ 时 $-\tfrac12g_-\eta X^{3/2}$。）
**(b)（下鞅对，按 $p$ 分裂）**
$$
p=\tfrac32:\ u=2X^{-1/2},\quad \mathbb E[\Delta u\mid\mathcal F]\ge g_-\eta(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})),
\qquad
p=2:\ u=X^{-1},\quad \mathbb E[\Delta u\mid\mathcal F]\ge g_-\eta(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})).
$$
（$p=2$ 时 $2X^{-1/2}$ 的漂移 $g\eta\sqrt X$ 随 $X\to0$ 退化，不能用；$1/X$ 的漂移恒为 $g\eta$。）
**(c)（停时界）** $T_\rho=\inf\{n:X_n\le\rho\}$，$\rho\ge\varepsilon_{\rm sat}$。穿越步过冲用
**路径界**控制（无条件 $L^2$ 矩不够，见注 W2.5′c）：
$$
p=\tfrac32\ (\rho/\eta^2\to\infty):\quad
\mathbb E[T_\rho]\le\frac{(2/\sqrt\rho)(1+O(\eta/\sqrt\rho))-2/\sqrt{X_0}}{g_-\eta\bigl(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})\bigr)},
\qquad
p=2:\quad
\mathbb E[T_\rho]\le\frac{(1/\rho)(1+O(\eta))-1/X_0}{g_-\eta\bigl(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})\bigr)}.
$$
两情形都有 $\mathbb P(T_\rho>n)\le\mathbb E[T_\rho]/n$。过冲机制：穿越时
$X_T\ge\rho(1-C_j\eta)$（$p=2$）或 $X_T\ge\rho e^{-C_\ell\eta/\sqrt\rho}$（$p=\tfrac32$），
故 $u_T\le u(\rho)(1+O(\eta))$ 或 $u(\rho)(1+O(\eta/\sqrt\rho))$；
$p=\tfrac32$ 的过冲为 $o(1)$ 需要 $\rho\gg\eta^2$（$\rho=\Theta(\eta^2)$ 时不在渐近界内）。
**(d)（对数噪声与地板）** $p=\tfrac32$：$\mathrm{Var}[\Delta\log X]=\eta^2K_n+O(\eta^2\sqrt X)$；
$p=2$：$\mathbb E[\Delta\log X]=-\eta gX(1+O(\sqrt X))$、$\mathrm{Var}[\Delta\log X]=\eta^2K_nX$。
单步地板 $\varepsilon_\star^{\rm step}=K_-/g_+^2$；累计地板
（$p=\tfrac32$）$(2\eta K_-/g_-)^2$、（$p=2$）$\varepsilon_0e^{-g_-/(\eta K_-)}$。
**(e)（$\eta\to0$ 的扩散逼近）** 对每个 $T<\infty,\delta>0$，
$\mathbb P(\sup_{t\le T}|\log X_{\lfloor t/\eta\rfloor}-\log X^{\rm ODE}(t)|>C_T\sqrt{\eta\log(2/\delta)})\le\delta$。

**证明**：Taylor + 条件矩 + 可选停时 + Freedman（`proof/w2.md` §W2.3）。
**注**：$X<\varepsilon_{\rm sat}$ 为饱和/跳跃区，上述 ODE 型界**不适用**；该区的行为见 §4.4。

### 4.3 应用到 $120^\circ$ 池（`run_all` S6、S8、S13）

| 量 | 值（$G=8$，$y^\ast$，$\eta=10^{-2}$） | 缩放 |
|---|---|---|
| $\Lambda_G$ | $0.222329911$ | $\kappa_G\Lambda_\infty$ |
| $K_G$ | $0.097251960$ | $\propto1/G$ |
| $\varepsilon_\star^{\rm step}=K_G/\Lambda_G^2$ | $1.967445$ | $15.739559/G$ |
| **扩散区下界** $\varepsilon_{\rm sat}=C_{\rm sat}\eta^2$（充分条件，$C_{\rm sat}\approx4$，保守） | $\approx4\times10^{-4}$（$\eta=10^{-2}$） | $\propto\eta^2$ |
| 累计噪声地板（(P) 类）$\bigl(2\eta K_G/\Lambda_G\bigr)^2$ | $7.65\times10^{-5}$ | $\propto\eta^2$ |

**解读（修正后）**：
1. **单步地板** $\varepsilon_\star^{\rm step}=K_-/g_+^2\asymp15.74/G$，与 $\eta$ 无关（drift 与 diffusion 都是 $O(\eta)$/步）。
   $G=8$ 时它 $>1$，即按单步口径整个单纯形都在噪声侧——这是"单步"口径的局限，故本文主用累计口径。
2. **累计地板** $\varepsilon_\star^{\rm acc}=(2\eta K_G/\Lambda_G)^2\propto\eta^2$（$\eta=10^{-2}$ 时 $\sim7.65\times10^{-5}$）。
   注意它与第 3 条的扩散区下界 $\varepsilon_{\rm sat}\approx4.03\times10^{-4}$ 是**不同口径**：
   累计地板是"对数噪声累计到 $1$"的尺度，可以低于超鞅证明的有效域下界；两者不要求排序。
3. **扩散区下界** $\varepsilon_{\rm sat}=C_{\rm sat}\eta^2$：这是超鞅证明的**充分**条件（$C_{\rm sat}\approx4$，保守）。
   低于它，二阶均值移位 $+\tfrac12\eta^2K_GX$（正号）与三阶矩余项同主项竞争，论证失效。
   S13c 的精确一步律（$\eta=10^{-2}$）给 $\mathbb E[\Delta V]$ 在 $\varepsilon=1.2\times10^{-6}$ 为正、
   $2\times10^{-6}$ 为负，二分变号点 $\varepsilon=1.335\times10^{-6}$；解析前导阶交叉点
   $\varepsilon_c^V=(K_G/4\Lambda_G)^2\eta^2=1.196\times10^{-6}$（S13c 打印），两者一致。
   （$\mathbb E[\Delta\varepsilon]$ 自身的交叉点更大：$(K_G/2\Lambda_G)^2\eta^2=4.78\times10^{-6}$；
   对 $V=\sqrt\varepsilon$，方差修正抵消二阶均值移位的一半。）
4. **计划字面 $\varepsilon_\star\asymp1/(\eta G)$ 的负结果（修正代数）**：把计划方差约定
   $\mathrm{Var}=\Theta(\eta^2G\varepsilon^3)$（每步）与漂移 $\eta g\varepsilon^{3/2}$ 做平衡：
   * 漂移 $=$ 方差：$\eta g\varepsilon^{3/2}=\eta^2G\varepsilon^3\Rightarrow\varepsilon=(g/(\eta G))^{2/3}$（**不是** $1/(\eta G)$）；
   * 漂移 $=$ 标准差：$g\varepsilon^{3/2}=\sqrt G\varepsilon^{3/2}$（$\eta$ 约去）$\Rightarrow g=\sqrt G$，只给参数条件；
   * $1/(\eta G)$ 只在**漂移 $\propto\varepsilon^2$** 的链上由方差平衡出现：
     $\eta g\varepsilon^2=\eta^2G\varepsilon^3\Rightarrow\varepsilon=g/(\eta G)$（计划的 $p=2$ 额外假定）。
   本模型精确核：
   * $120^\circ$ (P)（$\mathrm{Var}=\eta^2K_G\varepsilon^2$、$K_G\propto1/G$）：单步漂移 $=$ 标准差
     $\Rightarrow\varepsilon_\star^{\rm step}=K_G/\Lambda_G^2\propto1/G$；连续时间漂移率 $=$ 标准差率
     （$\Lambda\varepsilon^{3/2}=\sqrt{\eta K_G}\varepsilon$）$\Rightarrow\varepsilon=\eta K_G/\Lambda_G^2\propto\eta/G$；
     累计对数噪声到 $1$ $\Rightarrow\varepsilon_\star^{\rm acc}=(2\eta K_G/\Lambda_G)^2\propto\eta^2/G^2$；
     字面"漂移 $=$ 方差"给 $(\Lambda_G/(\eta K_G))^2\propto G^2/\eta^2$（该平衡在本模型不描述地板）。
   * A=2 (S)（$p=2$、$\mathrm{Var}=\eta^2C_G\varepsilon^3$、$C_G=O(1)$）：漂移 $=$ 标准差给
     $C_G/c_G^2\propto1/G$；字面方差平衡给 $c_G/(\eta C_G)\propto\sqrt G/\eta$。
   **结论**：计划字面 $1/(\eta G)$ **不能**由计划自身约定下的自然平衡推出（它需要额外的
   $p=2$ 漂移假定；本模型对应的 $p=2$ 链给 $\sqrt G/\eta$）。本模型的正确地板口径为
   $1/G$（单步）、$\eta/G$（连续时间）、$\eta^2/G^2$（累计）。

### 4.4 吸收、停滞与相图分区（修正后）

* **停时界（$120^\circ$ 池 (P)）**：在扩散区 $\varepsilon\ge\varepsilon_{\rm sat}$、$\rho\gg\eta^2$，
  $$
  \mathbb E[T_\rho]\le\frac{(2/\sqrt\rho)(1+O(\eta/\sqrt\rho))-2/\sqrt{\varepsilon_0}}{g_-\eta\bigl(1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})\bigr)},
  \quad
  \mathbb P(T_\rho>n)\le\mathbb E[T_\rho]/n .
  $$
  A=2 镜像池 (S)（$p=2$）用 $u=1/\varepsilon$，界是
  $\mathbb E[T_\rho]\le((1/\rho)(1+O(\eta))-1/\varepsilon_0)/(c_G\eta(1-o(1)))$——
  注意 $t^{-1}$ 的尺度函数是 $1/\varepsilon$（不是 $2/\sqrt\varepsilon$）。
  $\rho<\varepsilon_{\rm sat}$ 时进入饱和/跳跃区，本文**不声称**上述 ODE 型停时界
  （也**不声称**逃逸概率的指数形式——原稿的 gambler's ruin 公式已删除，因为它把状态依赖扩散当常扩散）。
* **饱和区行为**：A=2 K=1 (P) 是纯死亡，$\varepsilon_n\downarrow0$ 且
  $\liminf n^2\varepsilon_n=0$、$\limsup n^2\varepsilon_n=\infty$（W3.3′）；
  A=2 K=1 (S) 见 W3.2′（$\varepsilon_nt_n^2$ 依概率发散；扩散尺度涨落见 §5.1(iii)）；
  $120^\circ$ 池 (S) 是 $t^{-1/2}$ 渐近（W1.9）；$120^\circ$ 池 (P) 在饱和区可跳出（数值观察）。
* **停滞 / advantage collapse（精确）**：A=2 镜像池 $\mu_1=\mu_2$ 时 $\mathbb E[\hat g]\equiv0$、
  $\mathrm{logit}(\varepsilon_n)$ 精确鞅（W3.4）；$120^\circ$ 池 (S) 类的冻结边 $\{\pi_2=0\}$ 精确停滞。
* **相图**（`run_all` S9；横轴 $\log_{10}(\eta G)$、纵轴 $\log_{10}\varepsilon$，切片 $G=8$；
  键：`X` 单纯形外、`A` 饱和/跳跃区（$\varepsilon<\eta^2$）、`S` 阶梯/稀有信息组（$\varepsilon<1/G$）、
  `D` drift/ODE 区（$\varepsilon\ge1/G$）、`n` 累计噪声地板以下（$(2\eta K_G/\Lambda_G)^2$））。
  边界线：竖直线 $\log\varepsilon=-\log G$；饱和斜线 $\log\varepsilon=2\log(\eta G)-2\log G$（即 $\eta^2$）；
  单步噪声地板（$K_G/\Lambda_G^2$，$\eta$-无关）与累计地板（$\propto\eta^2$）。
  `S9` 的边界表（$G=2,4,8,16,32$）给 $\Lambda_G$、$K_G$、$K_G/\Lambda_G^2$、$1/G$、$4/\Lambda_G^2$ 全表。

---

## 5. 命题 III：证伪

**被证伪的命题（先写清靶子，按计划纪律）**：

> **命题 III-全称**：存在 $\eta_0>0$，使对**每个** $\eta\le\eta_0$、每个 $G\ge2$、**每个池**，
> 以概率 1 有 $\pi_n\to e_a$ 且 $1-\pi_a(n)\sim4/(\Lambda^2(\eta n)^2)$，
> $e_a$ 为该池的吸引顶点、$\Lambda$ 为确定性吹起指数。
>
> **命题 III-$120^\circ$**：同上，但池固定为 $120^\circ$ 池、$e_a=e_0$、$\Lambda=\kappa_G\Lambda_\infty$。
>
> 本文证伪**全称版**（A=2 的严格反例，见 §5.1–§5.2）。对 $120^\circ$ 版给出的是**弱论断**：
> 鞅部分的自归一 CLT（条件 (L) 下）+ $D_n$ 的数值非退化性（$0.77$–$0.88$）+ 恢复定理（$\eta\to0$）；
> **不**声称 $D_n$ 的精确 CLT 或反馈项不抵消，故 $120^\circ$ 版的证伪不是严格结论
> （见 §5.4 与 `proof/certs.md` C5）。

本文对**两类归一化**都给出反例；$t^{-2}$ 只在 (P) 类 + $\eta\to0$ 的联合尺度下恢复。

### 5.1 A=2 精确见证（$2^G$ 枚举；`run_all` S4）

**定理 W3.2′（sample std：$t^{-2}$ 律失败；依概率不收敛到确定性常数）.**
$A=2$、$K=1$、$r=(1,0)$、(S) 类、$G\ge2$、$\eta>0$ 固定、$\varepsilon_0\in(0,1)$，$Y_n=1/\varepsilon_n$、$t_n=\eta n$。则
(i) $\varepsilon_n\to0$ a.s.；
(ii) $\mathbb E[Y_n]\le Y_0+C\eta n$，故 $\mathbb P(n\varepsilon_n\ge n^{-1/2})\ge1-Cn^{-1/2}$，特别地
$$
\varepsilon_nt_n^2\ \xrightarrow[n\to\infty]{P}\ +\infty
$$
（依概率发散，**不可能**收敛到 $4/\Lambda^2$）；
(iii)【扩散尺度；扩散逼近的启发式结论，不作严格定理】**在 $\eta\to0$、$n\to\infty$、$\eta^{3/2}n\to\infty$ 的联合极限下**，
$$
\frac{Y_n-\mathbb E[Y_n]}{\eta^{3/2}\sqrt{C_Gc_G/2}\,n}\Rightarrow\mathcal N(0,1);
$$
（以 $\eta c_Gn$ 中心化会多出初值项 $Y_0/(\eta^{3/2}\sqrt{C_Gc_G/2}\,n)$，需 $\eta^{3/2}n\gg Y_0$。）
**对固定 $\eta>0$ 存在 $O(\sqrt\eta)$ 的偏差与偏度修正**，本文不声称固定 $\eta$ 的精确高斯 CLT
（数值：$G=8$、$\eta=10^{-2}$、$\varepsilon_0=10^{-3}$，300 条路径（CRN）：$n=10^4$ 处
$n\varepsilon_n$ 的 5/50/95% 分位 $6.12/6.55/7.05$（相对半宽 $0.071$，ODE $6.54$）；
$n=4\times10^4$ 处 $11.69/12.83/14.17$（相对半宽 $0.096$）——带宽**不收缩**，
与 $\Theta(\sqrt\eta)$ 非退化涨落一致，`run_all` S4）。证伪 $t^{-2}$ 律只需 (ii) 的依概率发散。

**证明**（要点）：$\Delta\varepsilon=-2\eta\varepsilon(1-\varepsilon)c+O(\eta^2)$，$c=X(m)$；
$Y=1/\varepsilon$ 的 $\mathbb E[\Delta Y]=\eta c_G+O(\eta\varepsilon+\eta^2)$、
$\mathrm{Var}[\Delta Y]=\eta^2C_GY(1+o(1))$，增量的相对大小 $O(\eta)$（有界）。
(i) 下鞅 + 相对跳跃有界 ⇒ $Y\to\infty$。
(ii) 上界 $\mathbb E[\Delta Y]\le2\eta c_G$ ⇒ Markov。
(iii) 联合极限 $\eta\to0,n\to\infty$ 的扩散逼近给标准正态；固定 $\eta$ 的偏差/偏度为 $O(\sqrt\eta)$
（详见 `proof/w3.md` W3.2），不作精确高斯声称。
完整证明 `proof/w3.md` §W3.2（含 W3.2a 的不退化引理）。$\square$

**注**：旧稿声称 a.s. 的 LIL 与"$\varepsilon_nt_n^2\to+\infty$ a.s."；该证明链
（Grönwall、增量相对 $\sqrt{\langle M\rangle}$、$\langle M\rangle_n$ 的确定性渐近、Lindeberg）
在固定 $\eta$ 下不成立，已改为上述**依概率**陈述。依概率发散足以证伪 $t^{-2}$ 律。

**定理 W3.3′（population std：纯死亡，$n^2\varepsilon_n$ 的 liminf/limsup 发散）.**
$A=2$、$K=1$、$r=(1,0)$、(P) 类、$G\ge2$、$\eta>0$。
(i) $\varepsilon_n$ 单调不增（任何信息组都使 $\varepsilon$ 下降；全同组则不动），且 $\varepsilon_n\to0$ a.s.；
(ii) 沿事件时刻 $n_k$，
$$
\liminf_{n\to\infty}n^2\varepsilon_n=0,\qquad
\limsup_{n\to\infty}n^2\varepsilon_n=+\infty\quad\text{a.s.},
$$
故 $\varepsilon_nt_n^2$ **没有** a.s. 极限，不可能收敛到 $4/\Lambda^2$。

**证明**：单次事件把 $\varepsilon$ 乘 $1+\xi=1/(\varepsilon+(1-\varepsilon)e^{2\eta c})$，
$c=(G-1)/(G^2\sqrt{\varepsilon(1-\varepsilon)})$（$m=1$ 多数），故 $1+\xi\le e^{-c'/\sqrt\varepsilon}$。
纯死亡 + 事件无穷多次（W3.2a 同法）⇒ $\varepsilon\downarrow0$。
liminf：$n_k^2\varepsilon_k\le C\varepsilon_{k-1}^{-3}e^{-c'/\sqrt{\varepsilon_{k-1}}}\to0$（$n_k\le C/(\varepsilon p)$、$p\sim G\varepsilon$；等待区间内 $n^2\varepsilon_n$ 递增，最小值在 $n_k$）；
limsup：等待期间 $\varepsilon$ 不变、$n$ 增，$(n_{k+1}-1)^2\varepsilon_k\ge1/(4G^2\varepsilon_k)\to\infty$。
完整证明 `proof/w3.md` §W3.3。$\square$

**注**：旧稿的"上跳 $m=G-1$ + Borel–Cantelli"机制**不存在**——(P) A=2 K=1 的 $\hat g$ 符号固定，
是纯死亡；结论（无极限）仍真，但机制与旧稿不同。

### 5.2 A=2 镜像池：随机极限 vs 确定性极限（`run_all` S4）

**定理 W3.4（logit 鞅 / 停滞）.**
$A=2$、$K=2$、$r_1=(1,0)$、$r_2=(0,1)$、(S) 类、独立群组。
1. **对称 $\mu_1=\mu_2$**：$\mathrm{logit}(\varepsilon_n)$ 是**精确鞅**（给定 $\varepsilon$，
   增量 $-2\eta c$ 的分布对称），条件方差 $=\Theta(\eta^2\varepsilon(1-\varepsilon))>0$
   于内点。故**没有**向任何顶点的 logit 漂移：政策不塌缩（advantage collapse），
   $\varepsilon_n$ 的典型尺度保持 $\Theta(\varepsilon_0)$；$\varepsilon_nt_n^2$ 的分布随 $n$
   **单调张开**（`run_all` S4 的对称行，CRN：中位 $\varepsilon$ 在 $t=10\to200$ 时
   $1.01\times10^{-2}\to1.00\times10^{-2}$，而 $5/95\%$ 分位从 $(0.94,1.07)$ 张到 $(306,551)$），
   没有极限。
2. **非对称 $\mu_1\ne\mu_2$**：数值上 $\varepsilon_nt_n$ 的常数随路径变化（S4），
   $\varepsilon_nt_n^2\to\infty$；其精确极限律本文不作声称（只有 W3.2′ 的依概率发散部分为定理）。

### 5.3 $120^\circ$ 池路径级数值（`run_all` S5）

设定：$\pi_0=(1-\varepsilon_0,\varepsilon_0y^\ast,\varepsilon_0(1-y^\ast))$、$\varepsilon_0=10^{-2}$、
$y^\ast=0.7085777967$、120 条独立路径、固定种子（同一组种子跨 $G,\eta$）。

| 配置 | 量 | $t=20$ | $t=100$ | $t=180$ |
|---|---|---|---|---|
| (P), $G=8$, $\eta=10^{-2}$ | $\varepsilon_nt_n^2$ 10/50/90% | $2.21/2.65/3.25$ | $16.3/21.6/31.2$ | $22.8/35.5/54.3$ |
| (P), $G=8$, $\eta=10^{-2}$ | $\mathrm{Var}/E^2$ | 0.023 | 0.086 | 0.111 |
| (P), $G=2$, $\eta=10^{-2}$ | $\mathrm{Var}/E^2$ | 0.019 | 0.120 | 0.166 |
| (P), $G=8$, $\eta=10^{-3}$ | $\mathrm{Var}/E^2$（该行记录时刻为 $t=4,12,20,28,36$） | 0.000（$t=4$） | 0.001（$t=12$） | 0.003（$t=36$；$t=20$ 为 0.002） |
| (S), $G=8$, $\eta=10^{-2}$ | $\varepsilon_nt_n^2$ 10/50/90% | $3.42/3.58/3.76$ | $60.3/65.3/73.8$ | $157/172/200$ |

**读数**：
1. $\varepsilon_nt_n^2$ 的**分位带随 $t$ 单调增宽**（(P) 类）：
   相对带宽 $(\text{90\%}-\text{10\%})/\text{median}$ 从 $0.39$ 到 $0.89$；
   $\mathrm{Var}/E^2$ 随 $t$ 增长（$0.023\to0.111$，近似线性），
   与引理 II-2 的"每步对数噪声 $\eta\sqrt{K_G}$ 不随 $\varepsilon$ 消失"一致
   （预测 $\mathrm{Var}(\log\varepsilon)\approx\eta K_Gt$：$t=180$ 时 $0.175$，
   实测 $\log$-方差 $\approx\ln(1+0.111)=0.105$，同量级）。
2. 噪声随 $\eta$ 缩小：$G=8$、$\eta=10^{-3}$ 的行在 $t\le36$（$\eta t\le0.036$）内
   $\mathrm{Var}/E^2\le0.003$，而同 $\eta=10^{-2}$ 在 $t=180$（$\eta t=1.8$）为 $0.111$；
   按 $\mathrm{Var}/E^2\propto\eta t$ 的标度两者一致（0.003 vs 0.111 的比约 37，
   对应 $\eta t$ 之比 50，量级相符）。即 **ODE 极限只在 $\eta\to0$ 恢复**
   （注意这是跨时间点的比较，用 $\eta t$ 归一是其正当性所在）。
3. (S) 类：$\varepsilon_nt_n^2$ 在 $t=20\to180$ 从 $3.58\to172$（约 $t^{1.75}$），
   仍处**前渐近区**；精确流积分（S10）给出渐近 $\varepsilon\sim Ct^{-1/2}$
   （$C=0.0737$，$G=8$、$y_0=y^\ast$、$\varepsilon_0=10^{-2}$），故
   $\varepsilon_nt_n^2\propto t^{3/2}$。无论哪个窗口，$t^{-2}$ 都不成立；
   相对带宽 $\sim0.2$ 不收缩（前渐近区的随机涨落），长期趋势由 S10 的
   $\varepsilon\sim Ct^{-1/2}$ 接管（§W2.3(c)、W1.9）。

### 5.4 定理形式："$t^{-2}$ 是 $\eta\to0$ 的产物"

**定理 W3.6（恢复）.** 对 $120^\circ$ 池 (P) 与每个 $T<\infty$、$\delta>0$，
$$
\mathbb P\Bigl(\sup_{t\le T}\bigl|\log\varepsilon^{\eta}_t-\log\varepsilon^{\rm ODE}_t\bigr|
>C_T\sqrt{\eta\log(2/\delta)}\Bigr)\le\delta,
\qquad
\varepsilon^{-1/2}(t)=\varepsilon_0^{-1/2}+\tfrac12\kappa_G\Lambda_\infty t .
$$
**定理 W3.6′（固定 $\eta$ 的鞅涨落；严格部分）.** 同设定，令 $M_n$ 为 $\log\varepsilon_n$ 的鞅部分
（$\Delta M_i=\Delta\log\varepsilon_i-\mathbb E[\Delta\log\varepsilon_i\mid\mathcal F_i]$）。
**(i)（在显式 Lindeberg 条件 (L) 下；自归一）**：$M_n/\sqrt{\langle M\rangle_n}\Rightarrow\mathcal N(0,1)$，其中
$\langle M\rangle_n=\eta^2K_Gn\bigl(1+O(\frac1n\sum_{i\le n}\sqrt{\varepsilon_i})\bigr)$；
**(ii) 确定性归一**：若 Cesàro 平均 $\frac1n\sum_{i\le n}\sqrt{\varepsilon_i}\to0$
（A=2 两条链已证 $\varepsilon_n\to0$；$120^\circ$ (P) 在吸收窗口内数值成立），则
$$
\frac{M_n}{\eta\sqrt{K_Gn}}\xrightarrow{d}\mathcal N(0,1);
$$
若链停在地板，则常数为 $1+\Theta(\sqrt{\varepsilon_\star})$，仍是非退化的 $\Theta(n)$ 涨落。
即 $\log\varepsilon_n$ 的**鞅涨落**是 $\Theta_P(\eta\sqrt n)$（自归一意义），不随 $\varepsilon$ 消失。
（证明：条件方差由引理 II-2 给 $\eta^2K_G(1+O(\frac1n\sum\sqrt{\varepsilon_i}))$；
Lindeberg 以**显式条件** (L) $\max_{i\le n}|\Delta M_i|=o_P(\sqrt{\langle M\rangle_n})$ 陈述——
在噪声地板窗口由增量界 $O(1)$（相对 $\eta\sqrt n$）验证；(L) 下**自归一** CLT
$M_n/\sqrt{\langle M\rangle_n}\Rightarrow N(0,1)$ 成立。
**注意**：若 $120^\circ$ (P) 链按 ODE 衰减 $\varepsilon_i\approx4/(\kappa^2\Lambda^2\eta^2i^2)$，
路径界只给 $\max_i|\Delta M_i|\approx(C\kappa\Lambda/2)\eta^2n$，与 $\eta\sqrt{K_Gn}$ 之比随 $n$ 增长——
**不足以**验证 (L)。A=2 (S) 满足 (L)；A=2 (P) 不满足（数值 $\max|\Delta\log\varepsilon|\approx21.7$ vs $\sqrt{\langle M\rangle_n}\approx7.7$）；
$120^\circ$ (P) 只在地板窗口/数值上支持，衰减瞬态 CLT 不作定理。
确定性归一需要 Cesàro 平均 $\frac1n\sum\sqrt{\varepsilon_i}\to0$——A=2 两条链已证 $\varepsilon_n\to0$，
$120^\circ$ (P) 在吸收窗口内数值成立；若链停在地板则常数为 $1+\Theta(\sqrt{\varepsilon_\star})$，
仍是非退化的 $\Theta(n)$ 涨落。完整证明 `proof/w3.md` §W3.6。）

**命题 W3.6″（$D_n$ 的非退化性；数值，不声称 CLT）.** $D_n:=\log(\varepsilon_n^\eta/\varepsilon_n^{\rm ODE})$。
`run_all` S13d（120° 池 (P)、$G=8$、$\eta=10^{-2}$、300 条 CRN 路径）：
$$
\frac{\mathrm{Var}(D_n)}{\eta^2K_Gn}=0.8815,\ 0.8166,\ 0.7924,\ 0.7716\quad(t=20,50,100,200),
$$
中位数 $\approx0$，10/90% 分位从 $\pm0.16$ 张到 $\pm0.48$。故 $D_n$ 是 $\Theta(\eta\sqrt n)$ 的
非退化涨落：比值既**不**收敛到 $1$，也不收缩到 $0$；$t^{-2}$ 的常数不可复现。
**我们不给 $D_n$ 的精确 CLT**——反馈项（补偿子差）与 $M_n$ 同阶；$0.77$–$0.88$ 只是数值事实。

**注 W3.6′a（上一版的错误）** 上一版声称 $B_n=D_n-M_n=o_P(\eta\sqrt n)$，理由是
$\sum_i\varepsilon_i=O(1)$（$p=\frac32$ 的确定性 ODE 积分收敛）。该论证把 $\varepsilon_i$ 当成确定性 ODE 值；
随机路径上补偿子差由 $\log$-偏差反馈驱动，与 $M_n$ 同阶（S13d 的比值 $0.77$–$0.88$ 即其度量）。
故 $D_n/(\eta\sqrt{K_Gn})\Rightarrow\mathcal N(0,1)$ **不成立**；本版只保留 $M_n$ 的 CLT + $D_n$ 的数值非退化性。

**结论**：命题 III 的**全称版严格失败**（A=2 反例）；$120^\circ$ 版为**弱论断**
（自归一 CLT 条件 (L) + 路径级数值 + 恢复定理），不是严格证伪。
$t^{-2}$ 律只在 $\eta\to0$（固定时间窗）或 population-std 的理想化极限下成为定理。sample std 的确定性有限 $G$ 流也不是 $t^{-2}$：
$120^\circ$ 池因冻结边退化而是 $\varepsilon\sim Ct^{-1/2}$（§3.5、S10），
A=2 K=1 池是 $\varepsilon\sim1/(c_Gt)$（§5.1）。计划的"$\eta\lesssim e^{-c/\varepsilon}$"
修正为：**恢复窗口**是 $t\ll T_\star(\eta)$，其中 $T_\star$ 由
$\eta K_GT_\star=\bigl((2/\kappa_G\Lambda_\infty)\log T_\star\bigr)^2$ 隐式定义，
$T_\star(\eta)\uparrow\infty$（$\eta\downarrow0$）；在 $t\gtrsim T_\star$ 后 $t^{-2}$ 律被噪声淹没。

---

## 6. 判据与相图（给定池 $(\mu,r)$ 的可操作流程）

1. **符号律 / $\Lambda$**：算 $Q=(1-\frac1G)\sum_{q,r}\mu_q\mu_r\sigma_q\langle v_q,v_r\rangle_{\pi^2}$；
   若 $Q<0$（开集），方向是反学习。对 $120^\circ$ 池 $\theta=0$：
   $Q=-0.0526<0$（`run_all` S6，$G=3$ 的 $\kappa_G$；S11 在 $G=8$ 给 $Q=-0.0691$，差因子
   $\kappa_8/\kappa_3=0.875/0.6667$），预示 $e_0$（最差动作）被吸引。
2. **$y^\ast$ 与 $\Lambda_G$**：解 $\Phi(y)=0$；$\Lambda_G=\kappa_G\Lambda_\infty$。
3. **噪声系数**：$K_G=(1-1/G)^2W/G$（(P)）或 $C_G=(1-1/G)\sum\mu_q^2\sum_by_b(1+y_b)^2$（(S)）。
4. **预测**：(P) 类皮层 $\varepsilon_\star^{\rm acc}=(2\eta K_G/\Lambda_G)^2$；
   $\varepsilon_0\ll\varepsilon_\star^{\rm acc}$ 时**不会**塌到最差动作（噪声主导）；
   $\varepsilon_0\gg\varepsilon_\star^{\rm acc}$ 时塌缩，速率 $t^{-2}$ 但常数随机。
   (S) 类皮层 $C_G/c_G^2\asymp19.04/G$（本例）；
   $\varepsilon_0$ 低于它时单步噪声压过漂移，塌缩被阶梯化、变慢。
**端到端示例（`run_all` S11）**：
* $120^\circ$ 池：$J(e_a)=(-1.5,-0.2,1.7)$（$e_2$ 最优、$e_0$ 最差）、$Q=-0.0691<0$、
  $y^\ast=0.708578$、$\Lambda_G=0.222330>0$ ⇒ 判据输出"反学习：$e_0$ 是最差动作且 $\Lambda>0$，
  塌到 $e_0$"；$\varepsilon_\star^{\rm step}$（(P)/(S)）$=1.967/2.380$、
  $\varepsilon_\star^{\rm acc}=7.65\times10^{-5}$（$\eta=10^{-2}$）。
* one-hot 族：$J(e_a)=(0.5,0.3,0.2)$（$e_0$ 最优）、$Q=+0.0096>0$、$y^\ast=0.609085$、
  $\Lambda_G=0.184829>0$ ⇒ "对齐：$e_0$ 最优且 $\Lambda>0$，塌到 $e_0$"；
  $\varepsilon_\star^{\rm step}=2.5038$（(P)）/ $0.732$（(S)）。

5. **精度上限**（"可精确到多细"）：$\varepsilon$ 的可分辨下限是
   $\max\{\eta^2,\ \varepsilon_\star^{\rm acc}\}$（(P)）/$\max\{\eta^2,\ C_G/c_G^2\}$（(S)），
   低于该尺度的 $t^{-2}$ 或 $t^{-1}$ 常数**不可预测**（被噪声/饱和接管）。

---

## 7. 与计划（W1/W2/W3）的逐条对照

| 计划条目 | 本文结果 | 位置 |
|---|---|---|
| W1 迁移显式 Lyapunov、无环、$\Phi$ 单调、边界符号 | (P) 类**精确**迁移（定理 I-P）；(S) 类在紧图内成立（引理 I-A′/I-B） | §3.2, §3.3, `proof/w1.md` |
| W1 符号稳定性（IFT + 显式余项界） | 引理 I-A′（横向场 $\varphi$；显式 $r_0/(c_1-r_1)$ 界） | §3.3 |
| W1 阈值移动 $\varepsilon_1(G),\Lambda_G$ 的 $O(1/G)$ | 引理 I-B；(P) 类精确 $\varepsilon_1(G)=\varepsilon_1$ | §3.3 |
| W1 复用三项展开 | (2.3) + 数值 $G^2$err $=O(1)$ | §2, `run_all` S1 |
| W1 预案：$G_0$、$G=2..16$ 阈值表、$G=2$ 见证 | 表 §3.4（$c_G,C_G,\varepsilon_\star$ 证书）；$G=2$ 非空，见证在表内 | §3.4–3.5 |
| W2 按"全同组/信息组"分解、$\mathbb E[\Delta\varepsilon]$、$\mathrm{Var}$ | 引理 II-1/II-2（精确常数；指数与计划草稿的差异已注明） | §4.1 |
| W2 退化乘性 SDE、$V=\varepsilon^{-1/2}$ 与停时 | 引理 W2.5′（新）：$V=\varepsilon^{1/2}$ 超鞅 / $u=2\varepsilon^{-1/2}$（$p=\tfrac32$）或 $\varepsilon^{-1}$（$p=2$）下鞅（**仅在扩散区** $\varepsilon\ge\varepsilon_{\rm sat}$）、停时上界（$\rho\ge\varepsilon_{\rm sat}$；$p=\tfrac32$ 需 $\rho\gg\eta^2$；穿越步过冲用 (H3‴) 路径界） | §4.2–4.4 |
| W2 $\varepsilon_\star\asymp$ 标度 | 精确公式（单步 $\asymp1/G$、连续时间 $\propto\eta/G$、累计 $\propto\eta^2/G^2$）；计划字面 $1/(\eta G)$ 需额外的漂移 $\propto\varepsilon^2$ 假定，计划约定下自然平衡给 $(g/(\eta G))^{2/3}$（**修正代数**） | §4.3 |
| W2 预案（常数太差时退 $1-\delta$） | 定理 II-2(b)(d) 就是 $1-\delta$ 版本 | §4.2 |
| W3 A=2 最小严格见证、$2^G$ 枚举 | W3.2′/W3.3′（依概率发散）+ W3.4（logit 鞅）+ S14（字面精确枚举） | §5.1–5.2 |
| W3 嵌入链 + 乘性跳跃、$\mathbb E\log(1+\xi)<0$、$\mathrm{Var}>0$、指数随机 | 定理 W3.2′（依概率发散；扩散尺度 $\eta\to0$ 的 CLT，**不再用无效 LIL**）；W3.3′（纯死亡，liminf/limsup 发散）；对称情形 $\mathbb E\log=0$ | §5.1–5.2 |
| W3 排除初始瞬态（靶子定在 $n\to\infty$） | 全部结论是 $n\to\infty$ 的极限/limsup；瞬态被 ODE 对照吸收 | §5 |
| W3 $120^\circ$ 池 $\varepsilon_nt_n^2$ 分位带、$\mathrm{Var}/E^2$ | §5.3 表 | §5.3 |
| W3 "对每个固定 $\eta>0$ 失败，仅退化尺度恢复 ODE" | W3.6（恢复）+ W3.6′（自归一 CLT；确定性归一为条件陈述）；$D_n$ 数值非退化（弱论断） | §5.4 |
| 共用基础设施：$2^G$ 枚举器、区间证书、$(\varepsilon,y,\tau)$ 积分、CRN MC、单一脚本 | `infra/model.py`、`infra/kernel_a2.py`、`infra/iv.py`、`infra/pool.py`、`infra/mc.py`、`run_all.py`（S0–S14） | §8 |

---

## 8. 复现与证书

**证书的两层结构**（回应"所有声称常数必须有外向取整区间算术证书"）：
1. **精确有理数**（(P) 类）：边界数据 $\Theta(s,0)=0.6\kappa_G$（边 $\{0,2\}$ 的 $+3/5$）、$\Phi'(1)=-0.3375\kappa_G$、
   $\kappa_G=1-1/G$、$\mathcal A=2$ 核的 $c_G=2(\mu_1-\mu_2)\sqrt{G-1}$ 的平方、$C_G$ 的有理部分
   ——边界值是精确有理数（`run_all` S0b/S8 打印 $B0/\kappa_G=0.6$、$Phi1/\kappa_G=-0.3375$）；
   其余常数（$\Lambda,c_G,C_G,\varepsilon_\star,\varepsilon_1$）的**区间证书**由 `infra/certify.py`
   （`mpmath.iv`，dps=50；宽度由 $y^\ast$ 的区间括号决定，$\sim10^{-9}$）给出，`run_all` S13 打印；
   已与 60 位独立值核对，真值落在区间内。
2. **浮点外向区间**：依赖 $y^\ast$（代数数）的量（$\Lambda_\infty$、$c_G$、$C_G$、$\varepsilon_\star$）
   用 `infra/iv.py` 的区间算术（每步 $2^{-50}$ 相对外扩，约 4–8 ulp）给出包围盒；
   $y^\ast$ 的**存在性与唯一性**由父项目 `proof/13` 的精确 Sturm 证书保证，
   本交付给出的是区间定位（$\Phi([y_{\rm lo}])<0<\Phi([y_{\rm hi}])$，宽 $2\times10^{-12}$，`run_all` S8）。
3. **蒙特卡洛**不构成证书，只用于定位命题形态（报告所有"数值"字样处已标注）。

```bash
cd /dat/projects/rl/grpo && python3 goal/run_all.py    # ~85–140 s, 固定种子, 写 goal/results/run_all.txt
```

* 脚本节 S0–S14（含 S13b–S13d 子节）与本文数字一一对应；关键常数（$y^\ast$、$\Lambda_G$、边界数据、$c_G$、$C_G$、
  $\varepsilon_\star$）在 S7/S8 用**浮点外向区间算术**（`infra/iv.py`，每步 $2^{-50}$ 相对外扩，约 4–8 ulp）给出包围盒，
  正式区间证书在 S13（`infra/certify.py`，`mpmath.iv`）；
  $y^\ast$ 的存在性/唯一性由父项目 `proof/13` 的精确 Sturm 证书保证，本文只做区间定位
  （$[\Phi(y_{\rm lo}),\Phi(y_{\rm hi})]$ 的区间严格异号，宽 $2\times10^{-12}$；
  区间算术每步 $2^{-50}$ 相对外扩，约 4–8 ulp）。
* 精确枚举器：`infra/model.py` 的 `prompt_table/moments`（计数枚举，任意 $A,G$；概率为浮点），
  精确 Fraction 概率与区间平方根在 `infra/certify.py`（`multinom_prob_fraction`/`E_ghat_iv`，S13）；
  `infra/kernel_a2.py`（A=2 的闭式核与矩；**S14** 的字面 $2^G$ 元组精确枚举器
  `tuple_enum_exact`/`kernel_table_exact`：概率为 Fraction 且和严格为 $1$，
  $\mathbb E[\hat g_0]$ 以 $\sum_s c_s\sqrt s$ 的精确代数形式输出，转移核概率亦为 Fraction）。
* **$（\varepsilon,y,\tau）$ 吹起坐标积分器**：`infra/flow.py` 的 `integrate_tau`（前导阶约化流：
  (P) $\mathrm d\varepsilon/\mathrm d\tau=-\varepsilon\Lambda(y)$、$\mathrm dy/\mathrm d\tau=\varphi(y)$；
  (S) $\mathrm d\varepsilon/\mathrm d\tau=-\varepsilon c_G(y)$、$\mathrm dy/\mathrm d\tau=+0.6\sqrt{G-1}y(1-y)^2$），
  `run_all` S10 末尾校验：(P) $\mathrm d\log\varepsilon/\mathrm d\tau\to-\Lambda_G$、$y\to y^\ast$；
  (S) $y\to1$、速率 $\to0$。
* Monte Carlo 用公共随机数（同一 seed 跨 $G,\eta$），引擎在 `infra/mc.py`（按 replica 向量化）。
* **不声称**：minimax/信息论最优性；真实 LLM 实验；$|A|>3$ 的顶点图的全局定理；
  sample std 在冻结边邻域的全局盆地（只给了 $y\le1-\delta$ 的紧图版本与数值）。

---

## 附录 A. 命题 III 的"三条机制"清点（计划要求）

| 机制 | 在本文模型中的实现 | 出处 |
|---|---|---|
| 1. 退化组使 $\varepsilon$ 成阶梯函数，只在信息组跳 | 全同组（$m\in\{0,G\}$）更新**精确为零**；A=2 核只 $m\notin\{0,G\}$ 时动；$120^\circ$ 池 (S) 类冻结边更极端 | §5.1, §5.2, §3.5 |
| 2. 信息组相对跳幅 $\Theta(1)$（不随 $\varepsilon\to0$ 消失） | A=2 (S) 类：$e^{-2\eta c}-1$ 与 $\varepsilon$ **无关**（$c=X(m)$）；(P) 类：$\Theta(\eta/\sqrt\varepsilon)\to\infty$ | §5.1, §5.2 |
| 3. 到达率 $\asymp G\varepsilon$ 衰减、drift/noise 同时退化、$\log\varepsilon$ 变带消失漂移的随机游走 | 事件率 $1-(1-\varepsilon)^G=G\varepsilon(1+O(\varepsilon))$；A=2 (S) 类 $\mathbb E[\Delta\log\varepsilon]=-\eta c_G\varepsilon$；$120^\circ$ (P) 类每步对数噪声 $\eta\sqrt{K_G}$ 常数、漂移 $\eta\Lambda_G\sqrt\varepsilon\to0$ | §5.1–5.4 |
