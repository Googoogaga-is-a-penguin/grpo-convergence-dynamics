# 8. 多 prompt 的精确缺陷律、有限步预算下界与 global-std 修复

> 本章是对 `review.md` 中 S1（多 prompt 时 $\kappa_q$ 不是标量）的回应，也是本报告新的主结果。
>
> **核心结论**（按强度排序）：
>
> 1. **缺陷律（定理 8.3）**：对镜像 prompt 对 $r_1=c(1-r_0)$，任何**与当前群组无关**的 per-prompt 权重 $w_q$ 的 pooled drift 精确等于
>    $$
>    \mathbb E[g]=\left(1-\frac1G\right)\frac{\mu_0w_0\sigma_0-\mu_1w_1\sigma_1}{\mu_0\sigma_0-\mu_1\sigma_1}\,\nabla J .
>    $$
>    因此 per-prompt std（$w_q=1/\sigma_q$）在**平衡混合** $\mu_0=\mu_1$ 下**精确零 drift**；更一般地，在 $\nabla J\ne0$ 时，零 drift 当且仅当 $\mu_qw_q\sigma_q$ 为常数。这不是有限样本偏差，而是**估计量层面的对称性**：population std、oracle std、独立 pilot std 都中招。
> 2. **精确有限 $G$ 公式（定理 8.5）**：在两 action 镜像 bandit 中，样本 std（$\delta=0$）的 pooled 更新对每个群组**路径wise** 等于
>    $$
>    g=(\mu_0-\mu_1)\,s_X,
>    $$
>    故 $G$ 任意、$p$ 任意、reward 尺度 $c$ 任意时，$\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$。平衡混合给出精确零；不平衡混合给出精确的非零 drift，符号由哪一类 prompt 被过采样决定。
> 3. **有限步预算下界（定理 8.9–8.12）**：把 std 平滑为 $w_q=1/(\sigma_q+\delta)$（TRL 默认的 `std+eps`）时，缺陷 $|D_\delta|=\Theta(\delta)$，任何步长序列要把 gap 降低一个常数，**总步长预算**必须满足 $H=\sum_n\eta_n=\Omega(1/\delta)$；若用二次平滑 $1/\sqrt{\sigma_q^2+\delta^2}$，则 $|D_\delta|=\Theta(\delta^2)$，$H=\Omega(1/\delta^2)$。随机版本在显式小步长条件下给出同样的期望 gap 下界。
> 4. **global-std 修复（定理 8.14–8.15）**：与当前群组独立的全局尺度 $s_{\rm glob}$ 给出 drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$，有限步界 $O(1/\sqrt N)$，没有 $B^2=O(1/G^2)$ 的平方偏差地板（$B=O(1/G)$ 是偏差），也没有 $\delta$ 依赖。

## 8.1 多 prompt 的正确分解（S1 修正）

固定 context/prompt 分布 $\mu$。对每个 $q$，定义

$$
J_q(\theta)=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[R_q(a)],\qquad J(\theta)=\mathbb E_{q\sim\mu}[J_q(\theta)].
$$

每轮对每个 q 独立采 $G$ 个动作，计算

$$
\hat A_{q,i}=(R_{q,i}-\bar R_q)\,w(R_q),\qquad
g_q=\frac1G\sum_{i=1}^G\hat A_{q,i}S_{q,i},
\qquad S_{q,i}=\nabla_\theta\log\pi_\theta(a_{q,i}\mid q).
$$

这里 $w(R_q)$ 是 per-prompt 权重；标准 GRPO 取 $w=1/s_q$（样本标准差），$s_q=0$ 时约定 $\hat A=0$。

对固定 q，定理 2.5 给出（当 $w$ 与群组无关时）

$$
\mathbb E[g_q\mid q]=\kappa_q(\theta)\nabla J_q(\theta)+b_q(\theta),
\qquad
\kappa_q=\left(1-\frac1G\right)w_q,
\qquad
b_q=0\quad(\text{独立权重}).
$$

若 $w$ 依赖当前群组（样本 std），则有自引用偏差 $b_q$，且 $\kappa_q=(1-1/G)\mathbb E[1/s_{q,-i}\mid q]$（定理 2.5）。

对 batch $g=\sum_q\mu_qg_q$ 取期望：

$$
\mathbb E[g\mid\theta]
=\sum_q\mu_q\kappa_q(\theta)\nabla J_q(\theta)
+\sum_q\mu_qb_q(\theta).
$$

**关键**：$\kappa_q$ 依赖 q 的 reward 尺度，**不能**提出来变成 $\kappa(\theta)\nabla J(\theta)$。旧版把 batch drift 写成 $\kappa\nabla J+b$ 是 scope 错误；$O(1/G)$ 结论只在单个 q 上成立。下一节的缺陷律给出多 prompt 下的精确形式。

## 8.2 镜像对与缺陷律

旧版要额外假设 $\kappa_q$ 同质，才能把 batch drift 写成标量乘 $\nabla J$。本节证明：在镜像 prompt 对 + 与群组无关的 per-prompt 权重这个类上，**不需要同质假设**——$\kappa_q$ 的异质性被精确吸收进一个标量 $D/B$，drift 仍然是 $\kappa\nabla J$。这把 S1 的“$\kappa_q$ 不是标量”从一个障碍变成一个可计算的缺陷量。

**定义 8.1（镜像 prompt 对）** 称 context 对 $(0,1)$ 是尺度 $c>1$ 的镜像对，若它们共享动作集与策略，且
$$
r_1(a)=c\,(1-r_0(a))\quad(\forall a).
$$
（更一般的仿射反射 $r_1=c(b-r_0)$ 可通过中心化化归为此形式；常数 $b$ 不影响 advantage 与梯度。）

**定义 8.2（per-prompt 权重）** 权重 $w_q>0$ 是**与当前群组无关**的，若它是 $\theta$ 的确定性函数，或只依赖独立 pilot/历史（$w_q\in\mathcal F_{n-1}$）。样本 std $w=1/s(R_q)$ 依赖当前群组，不属于此列；它的精确有限 $G$ 行为由定理 8.5 单独处理。

### 8.2.1 缺陷律

**定理 8.3**（defect law） 设 $(0,1)$ 是尺度 $c>1$ 的镜像对，混合权重 $\mu_0,\mu_1>0$，$\mu_0+\mu_1=1$。设 $w_0,w_1>0$ 与当前群组无关（可以是 $\theta$ 的函数；证明中先固定 $\theta$），$\sigma_q=\mathrm{sd}_\pi(r_q)>0$。则 pooled 估计量 $g=\sum_q\mu_qg_q$ 满足

$$
\mathbb E[g\mid\theta]
=\kappa\,\nabla J(\theta),
\qquad
\kappa=\left(1-\frac1G\right)\frac{D}{B}\quad(B\ne0;\ \text{零 drift 判据另需 }\nabla J\ne0),
$$

其中

$$
D:=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1,
\qquad
B:=\mu_0\sigma_0-\mu_1\sigma_1,
\qquad
\nabla J=(\mu_0-c\mu_1)\nabla J_0 .
$$

特别地：

1. 若 $\nabla J\ne0$（例如 $\nabla J_0\ne0$ 且 $B\ne0$），$\mathbb E[g]=0$ 当且仅当 $D=0$，即 $\mu_0w_0\sigma_0=\mu_1w_1\sigma_1$。
2. 对 **per-prompt std** $w_q=1/\sigma_q$：$D=\mu_0-\mu_1$，故平衡混合 $\mu_0=\mu_1$ 给出**精确零 drift**，任何非平衡混合给出非零 drift。
3. 对 **population/oracle/独立 pilot std**：若 $w_q$ 是 $\sigma_q$ 的函数且 $w(c\sigma)=c^{-1}w(\sigma)$（尺度等变），则同样 $D=0$（平衡混合）。独立 pilot 不修复问题：把 $w_q$ 替换为 $\mathbb E[\hat w_q]$ 后仍满足 $w_1=c^{-1}w_0$。
4. 对 **全局权重** $w_0=w_1=w$：$D=wB$，故 $\kappa=(1-1/G)w>0$，方向与 $\nabla J$ 一致。
5. 对 $w_q=\sigma_q^{-\alpha}$：$D=\sigma_0^{1-\alpha}(\mu_0-\mu_1c^{1-\alpha})$，故零 drift 的临界指数为
   $$
   \alpha^\star=1-\frac{\ln(\mu_0/\mu_1)}{\ln c}.
   $$
   $\alpha^\star$ 只是 $D=0$ 的临界指数；$\kappa$ 的符号由 $\operatorname{sign}(D/B)$ 决定，**不能只比较 $\alpha$ 与 $\alpha^\star$**。在**平衡混合** $\mu_0=\mu_1$ 下 $B<0$、$D$ 随 $\alpha$ 递增，故 $\alpha<\alpha^\star$ 时 $\kappa>0$，$\alpha>\alpha^\star$ 时 $\kappa<0$；非平衡混合时符号可能翻转（例如 $\mu_0=0.99,\mu_1=0.01,c=10$ 时 $\alpha^\star\approx-0.996$，但 $\alpha=0.5>\alpha^\star$ 仍有 $\kappa>0$，因为此时 $B>0$）。
6. 对 **prompt 重加权**（IS-GRPO 式）$\mu_q\propto\sigma_q$：$D=\mu_0-\mu_1\ne0$，故重加权确实修复抵消。
7. **per-prompt std 的符号条件**：$w_q=1/\sigma_q$ 时 $D=\mu_0-\mu_1$，$B=\sigma_0(\mu_0-c\mu_1)$，故
   $$
   \kappa>0\iff(\mu_0-\mu_1)(\mu_0-c\mu_1)>0.
   $$
   即“非平衡混合”不一定修复：过采样容易 prompt（$\mu_0>\mu_1$）时，若 $\mu_0<c\mu_1$（中等过采样），$\kappa<0$，更新会**逆着** $\nabla J$ 走；只有极端过采样（$\mu_0>c\mu_1$）才 $\kappa>0$。过采样难 prompt（$\mu_1>\mu_0$）时 $\kappa>0$，才是正确的下降方向。

**证明**：由策略梯度恒等式，$\nabla J_q=\mathbb E_\pi[(r_q-\mathbb E r_q)S]$。由 $r_1=c(1-r_0)$ 得
$$
\nabla J_1=\mathbb E[c(1-r_0)S]=-c\,\mathbb E[r_0S]=-c\nabla J_0,
$$
且 $\sigma_1=c\sigma_0$。于是
$$
\nabla J=\mu_0\nabla J_0+\mu_1\nabla J_1=(\mu_0-c\mu_1)\nabla J_0.
$$
另一方面，固定 $\theta$。在该 $\theta$ 上 $w_q=w_q(\theta)$ 是常数（与当前群组无关）。由群组均值的分解 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$（定理 2.3）和引理 2.2（对 $R_i-\bar R_{-i}$ 用 baseline，固定 $\theta$ 下 $\mathbb E[S_i\mid\theta]=0$），得
$$
\mathbb E[g_q\mid q,\theta]=\left(1-\frac1G\right)w_q(\theta)\nabla J_q(\theta).
$$
合并：
$$
\mathbb E[g]=\left(1-\frac1G\right)(\mu_0w_0\nabla J_0+\mu_1w_1\nabla J_1)
=\left(1-\frac1G\right)(\mu_0w_0-c\mu_1w_1)\nabla J_0.
$$
用 $c=\sigma_1/\sigma_0$，
$$
\mu_0w_0-c\mu_1w_1=\frac{\mu_0w_0\sigma_0-\mu_1w_1\sigma_1}{\sigma_0}=\frac{D}{\sigma_0},
\qquad
\mu_0-c\mu_1=\frac{B}{\sigma_0}.
$$
故 $\mathbb E[g]=(1-1/G)(D/B)\nabla J$。其余各款由代入 $w_q$ 直接得到。$\square$

**注 8.4（为什么这不是“有限样本偏差”）** 定理 8.3 对**任何**与群组无关的权重成立，包括 population std $w_q=1/\sigma_q$、oracle std、以及独立 pilot 估计的 std。因此“用更多样本/更大 pilot 消除自归一化偏差”不能修复零 drift：只要权重保持尺度等变（$w(c\sigma)=c^{-1}w(\sigma)$），平衡镜像对的 drift 就精确为零。修复必须**破坏尺度等变性**：全局尺度、prompt 重加权、或向全局尺度收缩。

### 8.2.2 精确有限 $G$ 公式

定理 8.3 要求在 $w_q$ 与当前群组独立；样本 std 不满足。下面的定理给出样本 std 在有限 $G$ 下的**精确路径wise** 公式，证明抵消不是渐近现象。

**定理 8.5**（exact finite-$G$ formula） 两 action、共享策略 $p=\pi(a_1)$、镜像 reward
$$
r_0=(1,0),\qquad r_1=(0,c),\quad c>1,
$$
混合权重 $\mu_0,\mu_1$。取 $\delta=0$ 的**组内 $1/G$ 总体 std**（本文简称“样本 std”；$s_X=\sqrt{\frac1G\sum_i(X_i-\bar X)^2}$，不是 $1/(G-1)$ 的无偏样本 std），$X_i=\mathbf 1\{a_i=a_1\}$，退化群组（$s_X=0$）约定 advantage 为 0。则对每个群组 $X$，在把两个 context 耦合到同一动作序列的构造下，

$$
g=(\mu_0-\mu_1)\,s_X
$$

（沿 score 方向；两个 context 的 score 相同）。因此对任意 $G\ge2$、$p\in(0,1)$、$c>1$，

$$
\mathbb E[g]=(\mu_0-\mu_1)\,\mathbb E[s_X].
$$

特别地，平衡混合 $\mu_0=\mu_1$ 给出**精确零 drift**，与 $G,p,c$ 无关。由于两个 context 的群组同分布（都从共享策略 iid 采样），路径wise 公式的期望等于**独立群组算法**的期望；路径wise 恒等式本身只需在耦合构造下成立。

更一般地，若 $w$ 是尺度等变（degree $-1$）且反射不变的权重，则路径wise
$$
g=(\mu_0-\mu_1)\,s_X^2\,w(X).
$$

**证明**：$s_X=0$ 的退化群组由约定直接给出 $g=0=(\mu_0-\mu_1)s_X$；下面假设 $s_X>0$。固定群组 $X$。context 0 的 reward 为 $X_i$，context 1 的 reward 为 $c(1-X_i)$。对 context 0，
$$
g_0=\frac1G\sum_i(X_i-\bar X)w(X)(X_i-p)
=w(X)\cdot\frac1G\sum_i(X_i-\bar X)(X_i-p).
$$
用 $\sum_i(X_i-\bar X)(X_i-p)=G\bar X(1-\bar X)=Gs_X^2$，得 $g_0=w(X)s_X^2$。对 context 1，$R^1_i-\bar R^1=-c(X_i-\bar X)$，且由尺度等变与反射不变，$w(R^1)=c^{-1}w(X)$。故
$$
g_1=\frac1G\sum_i(-c)(X_i-\bar X)\,c^{-1}w(X)\,(X_i-p)=-w(X)s_X^2.
$$
合并 $g=\mu_0g_0+\mu_1g_1=(\mu_0-\mu_1)w(X)s_X^2$。取 $w=1/s_X$ 得 $g=(\mu_0-\mu_1)s_X$。$\square$

**注 8.6（$\delta>0$ 的精确公式）** 若 $w_q=1/\sqrt{s_q^2+\delta^2}$（二次平滑），在同样的耦合下
$$
g=\mu_0\frac{s_X^2}{\sqrt{s_X^2+\delta^2}}
-\mu_1\frac{c\,s_X^2}{\sqrt{c^2s_X^2+\delta^2}}.
$$
若 $w_q=1/(s_q+\delta)$（加法平滑，TRL 的 `std+eps`），则
$$
g=\mu_0\frac{s_X^2}{s_X+\delta}
-\mu_1\frac{c\,s_X^2}{cs_X+\delta}.
$$
两式在 $\delta=0$ 时都退化为 $(\mu_0-\mu_1)s_X$。平衡混合 $\mu_0=\mu_1=1/2$ 时，二次平滑的 drift 为 $\Theta(\delta^2)$，加法平滑的 drift 为 $\Theta(\delta)$（见 §8.3）。

**注 8.7（不平衡混合的符号）** 在 $\delta=0$、$\mu_0\ne\mu_1$ 时，耦合下 $g=(\mu_0-\mu_1)s_X$（独立采样时 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$）。若难 prompt（context 1，reward 尺度大）被过采样（$\mu_1>\mu_0$），则 $g<0$，沿 $p$ 减小方向移动；在例子中 $p=0$ 是最优边界，故这是正确的下降方向。反之，过采样容易 prompt 会把策略推向次优边界。这给出了“难度采样”的一个精确的有限 $G$ 解释。

**推论 8.8**（标准 GRPO 的精确不可能性） 在定理 8.5 的平衡混合例子中，**在把两个 context 耦合到同一动作序列的构造下**，任何尺度等变、反射不变的 per-prompt 权重的 pooled 更新路径wise 为零：$g=0$ 对每个群组成立。**在同样的耦合下，这个路径wise 抵消对任意动作集、任意策略、任意 $G$ 成立**：镜像对给出 $r_1-\bar r_1=-c(r_0-\bar r_0)$，尺度等变权重给出 $w_1=c^{-1}w_0$，故**加权** advantage $(r_1-\bar r_1)w_1=-(r_0-\bar r_0)w_0$ 相反；两 action 只是为了得到闭式 $g=(\mu_0-\mu_1)s_X$。对**独立采样**的真实算法，路径wise 更新为
$$
g=\tfrac12\big(s_{X_0}-s_{X_1}\big),
$$
其中 $X_0,X_1$ 独立同分布，一般非零；但 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]=0$，故 $\theta_n$ 是零均值鞅，$\mathbb E[\theta_N]=\theta_0$。因此正确的陈述是：**期望 drift 为零、平均动力学的固定点集是整个区间**；不是“单条路径不动”。目标梯度为
$$
\nabla J(p)=\frac{1-c}{2}p(1-p)\,(1,-1)^\top=-4.5p(1-p)(1,-1)^\top\ne0,
$$
故固定点集是整个区间 $(0,1)$，包含任意次优策略；这不是“$O(1/G)$ 邻域”，而是**精确的连续伪稳定点**。

**注 8.6a（独立群组取期望）** 注 8.6 的公式是**耦合构造**（两个 context 共用同一群组 $X$）下的路径wise 恒等式。真实算法对每个 context 独立采样群组；由于两个 context 的群组同分布，对注 8.6 取期望即得独立群组算法的期望 drift。下面的定理 8.5b 把这一点写成闭式，并给出有限步推论。

**定理 8.5b**（sample std + 加法平滑的精确有限 $G$ 律） 在定理 8.5 的平衡镜像对（$\mu_0=\mu_1=1/2$、$c>1$）中，对每个 context **独立**采样 $G$ 个动作，使用组内 $1/G$ 总体 std 的加法平滑 $w=1/(s_X+\delta)$（$\delta\ge0$；$s_X=0$ 时约定 advantage 为 0）。则对任意 $G\ge2$、$p\in(0,1)$、$c>1$、$\delta\ge0$，
$$
\mathbb E[g]
=-\frac12(c-1)\,\delta\,
\mathbb E\!\left[\frac{s_X^2}{(s_X+\delta)(c\,s_X+\delta)}\right],
\qquad
s_X=\sqrt{\hat p(1-\hat p)},\quad \hat p\sim \tfrac1G\mathrm{Bin}(G,p),
$$
其中被积式在 $s_X=0$ 时取 $0$。特别地，$\delta=0$ 时 $\mathbb E[g]=0$（定理 8.5），$\delta>0$ 时 $\mathbb E[g]<0$ 且
$$
\left|\mathbb E[g]\right|\le\frac{(c-1)\delta}{2c}.
$$
在耦合构造下更强的路径wise 恒等式成立：
$$
g=-\frac12(c-1)\,\delta\,\frac{s_X^2}{(s_X+\delta)(c\,s_X+\delta)}\le0 .
$$

**证明**：耦合情形直接来自注 8.6 的加法公式，合并两项即得显示式；独立群组情形对两个同分布的 $s_X$ 取期望。$\delta=0$ 时分子为零；$\delta>0$ 时每一项严格为负（$s_X>0$），故期望为负。上界用 $(s_X+\delta)(c s_X+\delta)\ge c s_X^2$（$s_X>0$），得每项 $\le1/c$；$s_X=0$ 时被积式为 $0$。$\square$

**注 8.5b'（与 population 版本的差别）** population/群组独立权重的 drift 含因子 $(1-1/G)$（定理 8.9），而定理 8.5b 的样本 std 版本**不含** $(1-1/G)$：$1/G$ 总体 std 的 $1/s_X$ 自归一化把群组规模效应吸收进 $s_X$。这也说明样本 std 与 population std 的有限步常数一般不同，不能互相代入。

**定理 8.5c**（sample std 的双边有限步预算） 在定理 8.5b 的平衡镜像对、$c=10$、加法平滑、Euler $p$-动力学、$p_n\in[1/4,3/4]$、$0<\delta\le\sigma_{\min}=\sqrt3/4$ 下，从 $p_0=1/2$ 到 $p=0.4$（$\mathrm{gap}=4.5p$ **降低** $\Delta=0.45$）的总步长预算 $H=\sum_n\eta_n$ 满足
$$
\frac{0.889}{\delta}\;\le\;H\;\le\;\frac{3.204}{(1-1/G)\,\delta}.
$$
**上界是连续时间/ODE 版本**；离散 Euler 的上界需要步长条件（注 8.5c''）。因此连续时间下 $H=\Theta(1/\delta)$；若 $\eta_n\le\eta_{\max}$，则步数 $N=\Theta(1/(\eta_{\max}\delta))$。**这是标准 sample std 估计量（bandit/无 clipping 版本）的定理**，不需要 population/oracle 权重。

**证明**：（i）**$H$ 的下界**（进度上界）。由定理 8.5b，$|\mathbb E[g]|\le(c-1)\delta/(2c)$。故
$$
|\Delta\mathrm{gap}|=4.5\,\eta\,p(1-p)\,|\mathbb E[g]|
\le4.5\,\eta\cdot\frac14\cdot\frac{(c-1)\delta}{2c}
=\frac{9(c-1)}{16c}\,\eta\delta .
$$
对 $c=10$，$9(c-1)/(16c)=81/160=0.50625$。要把 gap 降低 $\Delta=0.45$ 至少需要 $H\ge0.45/(0.50625\delta)=0.8889/\delta$。

（ii）**$H$ 的上界**（进度下界）。由 $s_X\le1/2$ 与 $\delta\le\sigma_{\min}$，
$$
(s_X+\delta)(c s_X+\delta)\le B_{\max}:=\left(\frac12+\sigma_{\min}\right)\left(\frac c2+\sigma_{\min}\right).
$$
于是定理 8.5b 的被积式 $\ge s_X^2/B_{\max}$，从而
$$
|\mathbb E[g]|\ge\frac{(c-1)\delta}{2B_{\max}}\,\mathbb E[s_X^2]
=\frac{(c-1)\delta}{2B_{\max}}\,p(1-p)\left(1-\frac1G\right),
$$
其中用了 $\mathbb E[\hat p(1-\hat p)]=p(1-p)(1-1/G)$。在 $p\in[1/4,3/4]$ 上 $p(1-p)\ge3/16$，故
$$
|\Delta\mathrm{gap}|
\ge4.5\,\eta\left(\frac3{16}\right)^2\frac{(c-1)\delta}{2B_{\max}}\left(1-\frac1G\right)
=\frac{0.07910\,(c-1)}{B_{\max}}\,\eta\delta\left(1-\frac1G\right).
$$
对 $c=10$，$B_{\max}=(1/2+\sqrt3/4)(5+\sqrt3/4)=5.069$，系数为 $0.14044$。每步至少把 gap 降低 $0.14044\,\eta\delta(1-1/G)$，故降低 $\Delta=0.45$ 需要
$$
H\le\frac{0.45}{0.14044\,\delta(1-1/G)}=\frac{3.204}{(1-1/G)\delta}.
$$
$\square$

**注 8.5c'（常数紧度与适用域）** 定理 8.5b 的上界 $|\mathbb E[g]|\le(c-1)\delta/(2c)$ 在 $\delta\to0$ 时**渐近紧**：对每个 $s_X>0$，被积式 $\to1/c$（仅 $s_X=0$ 的指数小质量使其略小于 $1/c$），故 $H\ge0.889/\delta$ 在 $\delta\to0$ 时几乎紧。反方向的上界 $3.204/((1-1/G)\delta)$ 用 $s_X\le1/2$、$\delta\le\sigma_{\min}$，偏保守（约 $3.5\times$）。对 $G=8$，窗为 $[0.889/\delta,\,3.662/\delta]$（约 $4.1\times$），与 population 加法窗 $[0.879/\delta,3.442/\delta]$ 同阶。若实现用 $1/(G-1)$ 无偏 std，同样的计算多一个正因子 $(G-1)/G$（$s_b^2=\frac{G-1}{G}s_u^2$），证明结构不变，$H=\Theta(1/\delta)$ 的率不变、常数相应调整。

**注 8.5d（一般 $c>1$）** 定理 8.5c 的证明对一般 $c>1$ 给出
$$
\frac{8\Delta c}{4.5(c-1)\delta}\;\le\;H\;\le\;
\frac{2B_{\max}(c)\,\Delta}{4.5\,(3/16)^2\,(c-1)\,(1-1/G)\,\delta},
\qquad
B_{\max}(c)=\left(\frac12+\sigma_{\min}\right)\left(\frac c2+\sigma_{\min}\right).
$$
对 $c=10,\Delta=0.45$ 即 $[0.889/\delta,\,3.204/((1-1/G)\delta)]$。因此 $H=\Theta(1/\delta)$ 对任意固定 $c>1$ 成立；只有常数依赖 $c$。

**注 8.5c''（离散 Euler 上界的步长条件）** 定理 8.5c 的**下界** $H\ge0.889/\delta$ 对任意步长序列成立（只要迭代保持在 $[1/4,3/4]$ 内）；**上界** $H\le3.204/((1-1/G)\delta)$ 是连续时间/ODE 版本。对离散 Euler，若
$$
\eta_n\le\eta_0(\delta):=\frac{0.444}{\delta},
$$
则 $|\Delta p_n|\le0.1125\,\eta_n\delta\le0.05$，交叉步的 gap 过冲最多 $4.5\cdot0.05=0.225$；用定理 8.5c 的每步进度下界 $0.14044\,\eta_n\delta(1-1/G)$ 求和得
$$
H\le\frac{0.45+0.225}{0.14044\,\delta(1-1/G)}=\frac{4.806}{(1-1/G)\,\delta}.
$$
若无此步长条件，大步长可以越过目标并使 $H$ 超过连续上界：例如 $G=3,\delta=0.4,\eta=16$ 时 $\eta_0=1.11$（条件失效），$H=16>12.0$；此时只有下界 $H\ge0.889/\delta$ 成立。$G=8,\delta=10^{-2},10^{-3},10^{-4}$ 的表中 $\eta=10^{-3}$ 均满足条件（$\eta_0=44.4,444,4440$）。

**定理 8.5e**（二次平滑 sample std 的严格双边界） 在定理 8.5b 的平衡镜像对中，改用二次平滑 $w=1/\sqrt{s_X^2+\delta^2}$，$0<\delta\le\sigma_{\min}=\sqrt3/4$。令
$$
s_{\min}(G)=\frac{\sqrt{G-1}}{G},\qquad
P_{\min}(G)=1-4^{-G}-\left(\frac34\right)^G>0,
$$
并记 $f(s,\delta)=s^2/\sqrt{s^2+\delta^2}-c s^2/\sqrt{c^2s^2+\delta^2}$。则 $\mathbb E[g]=\frac12\mathbb E[f(s_X,\delta)]$；对任意 $G\ge2$、$p\in(0,1)$、$c>1$，$|\mathbb E[g]|\le C_{\rm up}(G)\delta^2$，且对 $p\in[1/4,3/4]$ 还有
$$
C_{\rm low}(G)\,\delta^2\;\le\;\left|\mathbb E[g]\right|\;\le\;C_{\rm up}(G)\,\delta^2,
$$
其中
$$
C_{\rm up}=\frac{c^2-1}{4c^2s_{\min}},\qquad
C_{\rm low}=\frac{P_{\min}(G)(c^2-1)s_{\min}^2}{4c^2\left(1/4+\sigma_{\min}^2\right)^{3/2}}.
$$
在连续时间/Euler 小步长（ODE）、$p\in[1/4,3/4]$ 下，把 gap 降低 $\Delta$ 的预算满足（离散步长条件按 $\Theta(\delta^2)$ 缩放）
$$
\frac{8\Delta}{9C_{\rm up}\delta^2}\;\le\;H\;\le\;\frac{32\Delta}{27C_{\rm low}\delta^2}.
$$
对 $G=8,c=10,\Delta=0.45$：$0.5345/\delta^2\le H\le6.34/\delta^2$（旧版 $33.79$ 把反比系数误作 $512/81$；正确系数 $32/27$ 给出 $32\cdot0.45/(27C_{\rm low})=0.5333/C_{\rm low}=6.34$）。

**证明**：对 $s>0$ 令 $A=\sqrt{s^2+\delta^2}$，$B=\sqrt{c^2s^2+\delta^2}$。则
$$
B-cA=\frac{(c^2s^2+\delta^2)-c^2(s^2+\delta^2)}{B+cA}
=-\frac{\delta^2(c^2-1)}{B+cA},
$$
故
$$
f=s^2\left(\frac1A-\frac cB\right)=\frac{s^2(B-cA)}{AB}
=-\frac{\delta^2(c^2-1)s^2}{AB(B+cA)}.
$$
$s=0$ 时约定 $f=0$。

**上界**：$A\ge s$、$B\ge cs$、$B+cA\ge2cs$，故分母 $\ge2c^2s^3$，于是 $|f|\le\delta^2(c^2-1)/(2c^2s)\le\delta^2(c^2-1)/(2c^2s_{\min})$。取 $\mathbb E[g]=\frac12\mathbb E[f]$ 得 $C_{\rm up}$。

**下界**：在 $s>0$ 上 $s\ge s_{\min}$，且 $A\le\sqrt{1/4+\sigma_{\min}^2}$、$B\le c\sqrt{1/4+\sigma_{\min}^2}$、$B+cA\le2c\sqrt{1/4+\sigma_{\min}^2}$，故分母 $\le2c^2(1/4+\sigma_{\min}^2)^{3/2}$，从而 $|f|\ge\delta^2(c^2-1)s_{\min}^2/[2c^2(1/4+\sigma_{\min}^2)^{3/2}]$。$f\le0$，故 $|\mathbb E[g]|=\frac12\mathbb E[|f|]$。$s_X=0$ 的概率为 $p^G+(1-p)^G$，它在 $[1/4,3/4]$ 上的最大值在端点（函数凸），故 $P(s_X>0)\ge P_{\min}(G)$。于是 $\mathbb E[|f|]\ge P_{\min}(G)\min_{s\ge s_{\min}}|f|$，得 $C_{\rm low}$。

**有限步**：$|\Delta\mathrm{gap}|=4.5\eta\,p(1-p)\,|\mathbb E[g]|$。用 $p(1-p)\le1/4$ 与 $|\mathbb E[g]|\le C_{\rm up}\delta^2$ 得上界进度，积分得 $H\ge8\Delta/(9C_{\rm up}\delta^2)$；用 $p(1-p)\ge3/16$ 与 $|\mathbb E[g]|\ge C_{\rm low}\delta^2$ 得下界进度，积分得 $H\le32\Delta/(27C_{\rm low}\delta^2)$。$\square$

**定理 8.5f**（$K\ge3$ 的反学习障碍；$K=2$ 定理的 sharpness） 取 $K=3$、$G=2$、平衡混合、共享策略
$$
\pi=\left(\frac{131}{1000},\frac{752}{1000},\frac{117}{1000}\right),\qquad
r_0=\left(\frac{87}{1000},\frac{875}{1000},\frac{981}{1000}\right),
$$
镜像 $r_1=A-c r_0$（$A=c\max_a r_{0,a}$；常数 $A$ 不影响梯度），加法平滑 $w=1/(s_X+\delta)$。则对任意 $c>1$，
$$
\mathbb E[\langle\nabla J,g\rangle]
=\frac{(c-1)^2}{4c}\,C\,\delta+O(\delta^2),
\qquad
C=-\frac{12181977552105391}{388927250000000000}<0.
$$
因此存在 $\delta_0>0$，使得对所有 $0<\delta<\delta_0$，$\mathbb E[\langle\nabla J,g\rangle]<0$：算法在期望上**减小** $J$（增大 gap），而不是不前进。更定量地，存在 $\delta_0>0$ 使 $\mathbb E[\langle\nabla J,g\rangle]\le-\frac{(c-1)^2|C|}{8c}\delta<0$。特别地，**无条件、对所有 $K\ge3$ 镜像对一致成立**的正向有限步界不存在；但条件化版本（$C>0$）见定理 8.5g。$K=2$ 的结论是 sharp 的。

**证明**：$G=2$ 时非退化群组只有有序对 $(a,b)$、$a\ne b$。对这样的群组，$s=|r_a-r_b|/2$，
$$
V=\frac1G\sum_i d_iS_i=\frac{r_a-r_b}{4}(e_a-e_b),
$$
且（耦合或独立同分布取期望）
$$
g=-\frac12(c-1)\delta\,\frac{V}{(s+\delta)(cs+\delta)}.
$$
context 1 的梯度为 $\nabla J_1=-c\nabla J_0$（仿射镜像的常数项梯度为零），故 $\nabla J=\frac{1-c}{2}\nabla J_0$，$\nabla J_0=\pi\odot(r_0-J)$。于是该有序对的 $J$-progress 为
$$
\langle\nabla J,g\rangle
=\frac{(c-1)^2}{4}\,\delta\,
\frac{\langle\nabla J_0,V\rangle}{(s+\delta)(cs+\delta)}
=\frac{(c-1)^2}{16}\,\delta\,
\frac{(r_a-r_b)(\nabla J_{0,a}-\nabla J_{0,b})}{(s+\delta)(cs+\delta)}.
$$
按概率 $\pi_a\pi_b$ 求和，并在 $\delta\to0$ 用 $(s+\delta)(cs+\delta)\to cs^2=c(r_a-r_b)^2/4$，得
$$
\mathbb E[\langle\nabla J,g\rangle]
=\frac{(c-1)^2}{4c}\,\delta\,C+O(\delta^2),
\qquad
C=\sum_{a\ne b}\pi_a\pi_b\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b}.
$$
对本例的精确有理数直接计算得 $C=-12181977552105391/388927250000000000<0$。每个 $\delta$-项在 $\delta=0$ 处连续（$s\ge|r_a-r_b|/2>0$），故 $O(\delta^2)$ 余项一致，存在 $\delta_0>0$ 使其符号由一阶项决定。$\square$

**定理 8.5g**（条件化 $K=3$ 正向前进） 在定理 8.5f 的 $K=3,G=2$ 设定中（$r_0$ 分量两两不同），令
$$
C(\pi,r_0)=\sum_{a\ne b,\,r_a\ne r_b}\pi_a\pi_b\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b}.
$$
若 $C(\pi,r_0)>0$，则存在 $\delta_0>0$，使得对所有 $0<\delta<\delta_0$，
$$
\mathbb E[\langle\nabla J,g\rangle]\ge\frac{(c-1)^2C}{8c}\,\delta>0.
$$
因此期望 $J$-progress 在**固定 $\pi$ 处**以 $\Theta(\delta)$ 的速率前进（瞬时速率）。在 logit 连续时间流（每单位 $\eta$ 使 $J$ 的一阶变化为 $\langle\nabla J,g\rangle$；离散 Euler 需小步长条件）下，若 $\kappa(\delta)=(c-1)^2C/(8c)$ 在 $\pi$ 的某邻域内有正下界 $\kappa_0$，则在该邻域内把 $J$ 提高 $\Delta$ 的**局部**预算满足 $H\le\Delta/(\kappa_0\delta)$。**这不是全局轨迹预算**：沿轨迹 $C(\pi(\theta))$ 可能下降（$r_0=(0,1,2)$ 时 $C(\pi)$ 是 $\pi$ 的多项式，在边界 $\pi_a=0$ 处趋于 $0$，解析可验），用初始 $\pi$ 的常数为整条轨迹定界不成立（解析反例见注 8.5h''）。显式有限 $\delta$ 版本见定理 8.5h：去掉“存在 $\delta_0$”，把常数改进为 $ACL(\delta)$（$A=(c-1)^2/(4c)$），并给出固定 $\pi$ 处的瞬时速率与局部预算。一个充分条件：若对所有权重 $\pi_a\pi_b>0$、$r_a\ne r_b$ 的有序对都有 $(r_a-r_b)(\nabla J_{0,a}-\nabla J_{0,b})\ge0$，且至少一对严格，则 $C>0$。例：$\pi$ 均匀、$r_0=(0,1,2)$ 给出 $C=2/9>0$，$c=10$ 时在 $\pi$ 均匀处的瞬时常数为 $2/\delta$（定理 8.5h 改进为 $1/\delta$）。

**证明**：由定理 8.5f 的展开，$\mathbb E[\langle\nabla J,g\rangle]=(c-1)^2C\delta/(4c)+O(\delta^2)$。有限个有序对的项在 $\delta=0$ 连续且 $s\ge|r_a-r_b|/2>0$，故 $O(\delta^2)$ 余项一致；当 $C>0$ 时，对充分小的 $\delta$，一阶项至少占极限的一半，得第一条不等式。在 logit 参数的连续时间流下，$J$ 的变化率为该量（每单位 $\eta$）；在速率保持的邻域内，降低 $\Delta$ 的局部预算至多 $8c\Delta/((c-1)^2C\delta)$，加上 $o(1/\delta)$ 余项。充分条件：每项 $(r_a-r_b)(\nabla J_{0,a}-\nabla J_{0,b})\ge0$ 使 $C$ 的求和项非负；严格一对给出 $C>0$。$\square$

**定理 8.5h**（$K=3$ 条件化定理的显式有限 $\delta$ 版本） 在定理 8.5f 的设定中（$r_0$ 分量两两不同），记 $r_a:=r_{0,a}$、
$$
q_{ab}=\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b},\qquad
C=\sum_{a\ne b}\pi_a\pi_b q_{ab},\qquad
C_+=\sum_{q_{ab}>0}\pi_a\pi_b q_{ab},\qquad
C_-=\sum_{q_{ab}<0}\pi_a\pi_b(-q_{ab}),
$$
$s_{\min}=\min_{a\ne b}|r_a-r_b|/2>0$，$A=(c-1)^2/(4c)$，以及
$$
L(\delta)=\frac{c s_{\min}^2}{c s_{\min}^2+(c+1)s_{\min}\delta+\delta^2}\in(0,1).
$$
则对**任意** $\delta>0$（不是“存在 $\delta_0$”），
$$
A\delta\left[C-(1-L(\delta))C_+\right]\;\le\;\mathbb E[\langle\nabla J,g\rangle]\;\le\;A\delta\left[C+(1-L(\delta))C_-\right].
$$
因此：(i) 若 $C>(1-L(\delta))C_+$，则 $\mathbb E[\langle\nabla J,g\rangle]\ge A[C-(1-L(\delta))C_+]\delta>0$；(ii) 若 $C+(1-L(\delta))C_-<0$，则 $\mathbb E[\langle\nabla J,g\rangle]\le A[C+(1-L(\delta))C_-]\delta<0$；(iii) 若所有 $q_{ab}\ge0$（reward 序与梯度序一致），则 $C_-=0$、$C_+=C$，且对任意 $\delta>0$，$\mathbb E[\langle\nabla J,g\rangle]\ge A C L(\delta)\delta$。这把定理 8.5g 的“存在 $\delta_0$”升级为所有 $\delta>0$ 的显式双边界；$\delta\to0$ 时 $L(\delta)\to1$，常数从 8.5g 的 $1/8$（即 $AC/2$）改进为 $AC$（因子 2）。

**例**：$\pi$ 均匀、$r_0=(0,1,2)$ 时 $C=2/9$、$s_{\min}=1/2$；$c=10$ 时 $AC=0.45$、$L(\delta)=2.5/(2.5+5.5\delta+\delta^2)$，故对任意 $\delta>0$，$\mathbb E[\langle\nabla J,g\rangle]\ge0.45L(\delta)\delta$。在 logit 连续时间流（每单位 $\eta$ 使 $J$ 的一阶变化为 $\langle\nabla J,g\rangle$）下，$\pi$ 均匀处的瞬时速率为 $0.45L(\delta)\delta$，对应的**局部**预算常数为 $\Delta/(0.45L(\delta)\delta)$；$\delta\to0$ 时为 $1/\delta$（8.5g 的瞬时常数为 $2/\delta$），$\delta\le0.1$ 时为 $1.23/\delta$。这只是局部常数；全局轨迹预算需要对 $C(\pi(\theta))$ 沿轨迹的一致正下界，本文不声称（反例见注 8.5h''）。离散 Euler 需 $\eta=O(1/\delta)$ 的步长条件（与注 8.5c'' 同型）。

**反例的显式区间**：定理 8.5f 的参数给出 $C_-=0.0751558$、$|C|/C_-=0.41676$。条件 $C+(1-L)C_-<0$ 等价于 $L>1-|C|/C_-=0.5832391$；$c=10$ 时等价于 $\delta\le0.0326$，$c=2$ 时等价于 $\delta\le0.0221$。故在这些显式区间内
$$
\mathbb E[\langle\nabla J,g\rangle]\le A\left[C+(1-L(\delta))C_-\right]\delta<0,
$$
把定理 8.5f 的“存在 $\delta_0$”升级为显式区间；$\delta=10^{-2},10^{-3},10^{-4}$ 均落在区间内。

**证明**：由定理 8.5f 的逐对公式，对有序对 $(a,b)$ 有 $s=|r_a-r_b|/2$、$q=q_{ab}$，
$$
\mathbb E[\langle\nabla J,g\rangle]
=\sum_{a\ne b}\pi_a\pi_b\frac{(c-1)^2}{16}\delta\frac{(r_a-r_b)^2q}{(s+\delta)(cs+\delta)}
=A\delta\sum_{a\ne b}\pi_a\pi_b q\,\phi_{ab},
$$
其中
$$
\phi_{ab}=\frac{c s^2}{(s+\delta)(cs+\delta)}
=\frac{c}{c+(c+1)\delta/s+\delta^2/s^2}\in(0,1].
$$
$\phi_{ab}$ 对 $s$ 单调递增（分母随 $s$ 增大而减小），故 $s\ge s_{\min}$ 给出 $\phi_{ab}\ge L(\delta)$，即 $0\le1-\phi_{ab}\le1-L(\delta)$。记 $S=\sum_{a\ne b}\pi_a\pi_b q_{ab}\phi_{ab}=C-\sum_{a\ne b}\pi_a\pi_b q_{ab}(1-\phi_{ab})$。**下界**：对 $q>0$，$q(1-\phi)\le q(1-L)$；对 $q<0$，$q(1-\phi)\le0$（因 $q<0$、$1-\phi\ge0$）。故 $-\sum\pi\pi q(1-\phi)\ge-(1-L)C_+$，即 $S\ge C-(1-L)C_+$。**上界**：对 $q>0$，$q(1-\phi)\ge0$；对 $q<0$，$q(1-\phi)\ge q(1-L)$（乘负数翻转）。故 $-\sum\pi\pi q(1-\phi)\le(1-L)C_-$，即 $S\le C+(1-L)C_-$。乘以 $A\delta>0$ 即得双边界；(i)(ii)(iii) 为直接推论。$\square$

**推论 8.5h'**（局部有限步预算） 在定理 8.5h 的设定中固定 $\pi$，设 $U$ 是 $\pi$ 的邻域、$\kappa_0>0$，且对所有 $\pi'\in U$，
$$
A\left[C(\pi')-(1-L(\delta))C_+(\pi')\right]\ge\kappa_0
$$
（若所有 $q_{ab}\ge0$，可改用 $A C(\pi')L(\delta)\ge\kappa_0$）。若从 $\pi$ 出发的 logit 连续时间流在离开 $U$ 之前把 $J$ 提高 $\Delta$，则所用预算 $H$ 满足
$$
H\le\frac{\Delta}{\kappa_0\delta}.
$$
若轨迹先离开 $U$，则本推论不给出全局预算；这正是注 8.5h'' 的反例所示。**证明**：在 $U$ 内 $dJ/d\eta=\langle\nabla J,g\rangle\ge\kappa_0\delta$；积分到 $J$ 提高 $\Delta$ 得 $\Delta\ge\kappa_0\delta H$。$\square$

**注 8.5h''（为什么只声称瞬时/局部预算）** 对 $\pi$ 均匀、$r_0=(0,1,2)$、$c=10$，$C(\pi)$ 是 $\pi$ 的多项式且在边界 $\pi_a=0$ 处趋于 $0$；沿 logit 流 $\dot\theta=\mathbb E[g]$ 靠近边界时，初始速率 $\kappa_0\delta$ 会下降，故初始常数不能给整条轨迹的预算定界。这正是本文只声称**瞬时/局部**预算（定理 8.5h 与推论 8.5h'，要求 $C$ 在轨迹邻域内有正下界）的原因；全局轨迹预算需要对 $C(\pi(\theta))$ 的一致正下界，本文不声称。

**定理 8.5i**（$K\ge3$ 的尖锐安全相图） 在定理 8.5f 的设定中（任意 $K\ge3$、$G=2$、平衡混合、镜像对、加法平滑），记 $C$ 如 8.5f。

(i) 若 $\pi$ 均匀，则对任意分量两两不同的 $r_0$，
$$
C=\frac{K-1}{K^2}>0,
$$
故存在 $\delta_0>0$，使对所有 $0<\delta<\delta_0$，$\mathbb E[\langle\nabla J,g\rangle]>0$。

(ii) 若 $\pi$ 是任意非均匀 interior 策略（$\pi_a>0$ 且非均匀），则存在分量两两不同的 $r_0$ 使 $C<0$，故存在 $\delta_0>0$ 使小 $\delta$ 下反学习。

因此，在 interior 策略中，**均匀策略是唯一对所有 reward 都保证正向前进的策略**；每个非均匀策略都存在一个导致反学习的 mirror pair。这把 8.5f 的单个有理数反例升级为“反学习对每个非均匀 interior 策略都存在”的普遍现象。

**证明**：(i) 均匀时 $q_{ab}=1/K$，故
$$
C=\sum_{a\ne b}\frac1{K^2}\cdot\frac1K=\frac{K(K-1)}{K^3}=\frac{K-1}{K^2}.
$$
(ii) 取 $c$ 使得剩余指标 $\{k:k\ne c\}$ 中至少有两个不同的 $\pi$ 值（因 $\pi$ 非均匀且 $K\ge3$，这样的 $c$ 存在：取一对 $\pi_i\ne\pi_j$，再取 $c\notin\{i,j\}$）。令 $r_k=\pi_k+\epsilon_k$（$k\ne c$，$\epsilon_k$ 互异且充分小），$r_c=t$。则当 $|t|\to\infty$ 时
$$
C(t)=-\pi_c t\,D_c+O(1),\qquad
D_c=\sum_{\substack{k\ne l\\k,l\ne c}}\pi_k\pi_l\frac{\pi_k-\pi_l}{r_k-r_l}.
$$
当 $\epsilon_k\to0$ 时，$\pi_k=\pi_l$ 的项恰为 $0$，$\pi_k\ne\pi_l$ 的项趋于 $\pi_k\pi_l$；故
$$
D_c\to\sum_{\substack{k\ne l\\k,l\ne c\\ \pi_k\ne\pi_l}}\pi_k\pi_l>0
$$
（至少包含所选 $(i,j)$ 项）。取 $\epsilon_k$ 充分小使 $D_c>0$，再取 $t\to+\infty$，得 $C(t)\to-\infty$；于是存在 $r_0$（分量互异）使 $C<0$。$\square$

**注 8.5i'（显式见证与 $K=3$ 特例）** (ii) 的显式见证是：选 $c$ 使剩余指标中有两个不同的 $\pi$ 值，取 $r_k=\pi_k$（$k\ne c$）、$r_c=t$，则
$$
D_c=\sum_{\substack{k\ne l\\k,l\ne c\\ \pi_k\ne\pi_l}}\pi_k\pi_l>0,
\qquad
C(t)=-\pi_c tD_c+O(1),
$$
$t\to+\infty$ 即 $C<0$。**$c$ 不能任意取**：若剩余的 $\pi$ 值全相等，$D_c=0$，需换一个 $c$。例：$\pi=(1/2,1/4,1/4)$ 时，$c=0$ 的剩余为 $(1/4,1/4)$（全相等，失效）；$c=1$ 的剩余为 $(1/2,1/4)$（不同，$D_1=2\pi_0\pi_2=1/4>0$，$C(t)\to-\infty$）。$K=3$ 时也可取 $r_a=0,r_b=1,r_c=t$，得到 $C(t)=2\pi_a\pi_b\pi_c(\pi_a-\pi_b)t+O(1)$。这把 8.5f 的单个有理数反例升级为“每个非均匀 interior 策略都有反学习 mirror pair”的普遍现象。

**注 8.5i''（反学习的开性；负仿射族不是开集）** $C(\pi,r_0)$ 对 $(\pi,r_0)$ 连续，故 $C<0$ 在一个开邻域内保持；反学习不是孤立的参数点。但要注意：对 $K>2$，负仿射族 $r_1=\alpha r_0+\beta$（$\alpha<0$）是 $\operatorname{span}\{r_0,\mathbf 1\}$ 的二维子空间，余维 $K-2$，**不是开集**；开性只对 $C<0$ 的参数集成立，不对“零 drift 的负仿射族”成立。$K=2$ 时负仿射族恰是所有 opposite-order pairs（开锥），故对 $K=2$ 零 drift 集包含开锥；对 $K>2$ 负仿射族是余维 $K-2$ 的子流形，不是开集。

**注 8.5j（精确抵消的 fragility：不是余维 1 的刀锋）** 8.5f 的精确零 drift 是镜像对上的等式。对扰动 $r_1=r_1^\star+\epsilon h$，drift 映射在 $r_1^\star$ 处 Lipschitz 连续（估计量有界），故
$$
\mathbb E[g](r_1)=O(\epsilon),
$$
而 $\nabla J(r_1)=\nabla J(r_1^\star)+O(\epsilon)$ 在 $\|\nabla J(r_1^\star)\|>0$ 时保持非零。于是对任意 $\eta>0$，存在 $\epsilon_0>0$ 使 $|\epsilon|<\epsilon_0$ 时
$$
\frac{\|\mathbb E[g]\|}{\|\nabla J\|}\le\eta.
$$
即精确抵消不是余维 1 的孤立刀锋，而是**一个开邻域的中心**：近似镜像对也有任意小的相对 drift，“坏集”在该邻域内有正测度。这把“镜像条件是余维 1 的等式”的批评转化为“近似镜像同样失效”的更强陈述。

**定理 8.5k**（affine cancellation；任意 $K$） 任意 $K$、任意 $G$、共享策略 $\pi$、两个 prompt $r_0,r_1$、平衡混合、per-prompt 尺度等变权重 $w_q=w(\sigma_q)$（population std、独立 pilot std、sample std $\delta=0$ 都算）。若 $r_1=\alpha r_0+\beta$ 是**负仿射变换**（$\alpha<0$，$\beta$ 任意），则
$$
\mathbb E[g]=\frac12\bigl(\mathbb E[g_0]+\mathbb E[g_1]\bigr)=0.
$$
特别地，镜像对 $r_1=A-c r_0$（$c>0$）是 $\alpha=-c,\beta=A$ 的特例；因此精确抵消对**任意动作集、任意负仿射 reward 对**成立，不只是 $K=2$ 镜像对。

**证明**：固定 $\pi$。对单个 prompt，估计量只通过标准化奖励 $(R_i-\bar R_q)w(s_q)$ 依赖 $r_q$。对正仿射变换 $r_q\mapsto\alpha r_q+\beta$（$\alpha>0$），有 $\bar R\mapsto\alpha\bar R+\beta$、$s_q\mapsto\alpha s_q$、$w\mapsto\alpha^{-1}w$，故标准化奖励不变，$g_q$ 路径wise 不变。对 $\alpha<0$，$s_q\mapsto|\alpha|s_q$、$w\mapsto|\alpha|^{-1}w$、$R_i-\bar R\mapsto\alpha(R_i-\bar R)$，故标准化奖励乘以 $\operatorname{sign}(\alpha)=-1$，$g_q$ 路径wise 变号。$r_1=\alpha r_0+\beta$（$\alpha<0$）的每个样本路径都是 $r_0$ 对应路径的负仿射像，故 $\mathbb E[g_1]=-\mathbb E[g_0]$；平衡混合相加为零。$\square$

**注 8.5k'（$K=2$ ordering 是特例）** 对 $K=2$，任意两个相反 action ordering 的 reward 向量 $r_0=(a,b)$、$r_1=(a',b')$（$a>b$、$a'<b'$）都由负仿射变换联系：取 $\alpha=(a'-b')/(a-b)<0$、$\beta=a'-\alpha a$，则 $r_1=\alpha r_0+\beta$。故 8.5k 蕴含 $K=2$ 的 ordering cancellation；对 $K>2$，负仿射是“所有 pairwise ordering 反转”的一个自然子类。这把 8.5 的镜像假设减弱为“负仿射 reward 对”，对 $K=2$，零 drift 集包含开锥；对 $K>2$，负仿射族是余维 $K-2$ 的子流形，不是开集，直接回应“余维 1”的 scope 批评。

**定理 8.5l**（定量 fragility：到负仿射轨道的距离控制 drift） 两 prompt、平衡混合、population std。令 $u_q=\Pi r_q$（$\Pi=\operatorname{diag}(\pi)-\pi\pi^T$）为居中 reward，$\sigma_q=\|u_q\|_\pi$，$F_q=u_q/\sigma_q$。对任意 $r_1$，分解
$$
u_1=\alpha u_0+v,\qquad
\alpha=\frac{\langle u_1,u_0\rangle_\pi}{\sigma_0^2},\qquad v\perp u_0.
$$
则
$$
\mathbb E[g]=(1-1/G)\frac12\left(\frac{u_0}{\sigma_0}+\frac{\alpha u_0+v}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}}\right).
$$
其正交于 $u_0$ 的分量满足
$$
\|\mathbb E[g]_\perp\|=(1-1/G)\frac12\frac{\|v\|_\pi}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}},
$$
故
$$
\|\mathbb E[g]\|\ge\frac{1-1/G}{2}\frac{\|v\|_\pi}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}}
=\frac{1-1/G}{2|\alpha|\sigma_0}\|v\|_\pi\,(1+O(\|v\|_\pi^2)).
$$
若 $\alpha<0$，平行分量是 $O(\|v\|_\pi^2)$，故同一个量也是上界（差 $O(\|v\|_\pi^2)$）；因此 drift 的范数由**到负仿射轨道的正交距离** $\|v\|_\pi$ 精确控制，$v=0$ 时 drift 为零。若 $\alpha>0$，平行分量是 $O(1)$（例：$r_1=2r_0+5$、$v=0$ 时 drift 为 $\frac12(1-1/G)F_0\ne0$），上述距离控制不成立。

**证明**：population std 的 per-prompt drift 为 $F_q=\Pi r_q/\|\Pi r_q\|_\pi=u_q/\sigma_q$。代入 $u_1=\alpha u_0+v$ 得公式。$u_0\perp v$，故 $F_1$ 的 $v$ 分量为 $v/\sqrt{\alpha^2\sigma_0^2+\|v\|^2}$，$F_0$ 无 $v$ 分量，取平均得正交分量等式。$F_1$ 的 $u_0$ 分量为 $\alpha\sigma_0/\sqrt{\alpha^2\sigma_0^2+\|v\|^2}$，与 $F_0=u_0/\sigma_0$ 相加后为 $\frac{u_0}{\sigma_0}\bigl(1+\alpha\sigma_0/\sqrt{\alpha^2\sigma_0^2+\|v\|^2}\bigr)$；$v=0,\alpha<0$ 时为零，偏离量为 $O(\|v\|^2)$。$\square$

**注 8.5l''（$\pi$-范数尺度与方差 std 的换算）** 本节把 $\sigma_q=\|u_q\|_\pi$ 作为尺度（$\pi$-范数归一化）；它与方差 std $\mathrm{sd}_\pi(r_q)=\sqrt{\pi_0\pi_1}\,|r_q(a_0)-r_q(a_1)|$ 相差因子 $\sqrt{\pi_0\pi_1}$（对 $|A|=2$）。若改用方差 std，下面所有 drift 常数乘上 $\sqrt{\pi_0\pi_1}$；零 drift/正交性的结构结论不变。

**注 8.5l'（与 8.5j 的关系）** 8.5j 的 $O(\epsilon)$ 是 8.5l 在 $v=\epsilon h$、$\|h\|=1$ 时的特例；8.5l 在 $\alpha<0$ 一侧给出了精确的线性常数 $(1-1/G)/(2|\alpha|\sigma_0)$，并说明上界同阶；$\alpha>0$ 时平行分量是 $O(1)$，不适用。这把“近似镜像的连续性注记”升级为以 $\|v\|_\pi$（到负仿射轨道的距离）为参数的定量上下界。

**推论 8.5m**（定理 3.2 的多 prompt 实例：收敛到缺陷邻域） 在 (A1)–(A7) 下，对一般 prompt 分布 $\mu$、与群组无关的 per-prompt 权重，drift 为 $\mathbb E_q[\kappa_q\nabla J_q]+\mathbb E[b_q]$。令
$$
\mathcal{B}(\theta)=\mathbb E_q[\kappa_q(\theta)\nabla J_q(\theta)]-\nabla J(\theta)+\mathbb E_q[b_q(\theta)].
$$
则 drift $=\nabla J+\mathcal{B}$。若 $\|\mathcal{B}\|_\infty=B<\infty$，则定理 3.2（取 $\kappa=1$）给出
$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
\le\frac{4(J_{\max}-J(\theta_0))}{N\eta}
+4B^2+6L\eta(B^2+\sigma^2),
$$
故 $N^{-1}\sum\mathbb E\|\nabla J\|^2=O(1/\sqrt N+B^2)$：算法收敛到 $\|\nabla J\|=O(B)$ 的邻域，**不是** $\nabla J=0$。镜像对（平衡混合、per-prompt std）使 $\mathcal{B}=-\nabla J$、$B=\|\nabla J\|_\infty$，邻域不能去掉；非镜像对的 $\mathcal{B}$ 可更小（例如近似负仿射对的 $\mathcal{B}=O(\|v\|_\pi)$，由 8.5l）。

**证明**：把 drift $\nabla J+\mathcal{B}$ 代入定理 3.2（$\kappa=1$，$b=\mathcal{B}$）。镜像对的 $\mathbb E_q[\kappa_q\nabla J_q]=0$、$\nabla J\ne0$，故 $\mathcal{B}=-\nabla J$。$\square$

**定理 8.5n**（尺度偏差的齐次性下界） 单 prompt、两 action、共享策略，$w$ 是尺度等变 per-prompt 权重：$w(\alpha\sigma)=\alpha^{-1}w(\sigma)$（$\alpha>0$）。则期望 drift 为 $(1-1/G)w(\sigma)\nabla J$，相对 drift 比为 $\kappa(\sigma)=(1-1/G)w(\sigma)$，且
$$
\kappa(\alpha\sigma)=\frac{\kappa(\sigma)}{\alpha}.
$$
因此对任意 $w\not\equiv0$，
$$
\sup_{\sigma>0}|\kappa(\sigma)-1|=\infty.
$$
即**不存在在全 reward scale 上一致无偏的尺度等变 per-prompt 归一化**；最坏情形相对偏差无界。特别地，population std $w=1/\sigma$ 的 drift 是 $(1-1/G)\nabla J/\sigma$，不是 $\nabla J$；其相对偏差 $|(1-1/G)/\sigma-1|$ 随 $\sigma\to0$ 无界。

**证明**：由 $w$ 的尺度等变性直接得 $\kappa(\alpha\sigma)=\kappa(\sigma)/\alpha$。取 $\sigma_0$ 使 $\kappa(\sigma_0)\ne0$；$\alpha\to\infty$ 时 $\kappa\to0$，$|\kappa-1|\to1$；$\alpha\to0$ 时 $\kappa\to\infty$，偏差无界。$\square$

**定理 8.5o**（多 prompt 预算的 $M$-scaling；构造族内，不是问题类 minimax） 在 8.5c 的两 action 镜像对、$c=10$、加法平滑、$p\in[1/4,3/4]$ 下，取 $M\ge2$ 个 prompt、均匀混合 $1/M$：前两个为镜像对，其余 $M-2$ 个 reward 为常数（零梯度）。则 pooled gap 的每步变化满足
$$
|\Delta\mathrm{gap}|\le\frac{2}{M}\cdot0.50625\,\eta\delta,
$$
故把 gap 降低 $\Delta$ 的预算满足
$$
H\ge\frac{M\Delta}{1.0125\,\delta}.
$$
对 $\Delta=0.45$，$H\ge0.444M/\delta$。另一方面，8.5c 的上界给出 $H\le1.831M/\delta$（$G=8$）；因此 worst-case budget 为 $\Theta(M/\delta)$，随 prompt 数线性增长，这是在两 action、该构造族内的 $M$-scaling；上下界同阶（差约 $4.1\times$），但不是问题类 minimax。

**证明**：均匀混合下 $g=(1/M)\sum_q g_q$。后 $M-2$ 个 prompt 的 reward 为常数，梯度与 per-prompt std drift 均为零；故 pooled drift 是两 prompt 镜像 drift 的 $2/M$ 倍。8.5c 的 $|\Delta\mathrm{gap}|\le0.50625\eta\delta$ 乘 $2/M$ 即得每步上界，求和得 $H$ 下界。上界由 8.5c 的 $H\le3.204/((1-1/G)\delta)$ 乘 $M/2$ 得到。$\square$

**定理 8.5p**（hybrid normalization：任意 $\lambda<1$ 消除镜像抵消） 两 context、平衡混合、共享策略。取
$$
w_q=\frac{\lambda}{\hat\sigma_q}+\frac{1-\lambda}{s_{\rm glob}},\qquad \lambda\in[0,1],
$$
其中 $\hat\sigma_q$ 是与当前群组无关的 per-prompt std（population/pilot），$s_{\rm glob}$ 与当前群组独立。则
$$
\mathbb E[g]=(1-1/G)\left[\lambda\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right]+(1-\lambda)\frac{\nabla J}{s_{\rm glob}}\right].
$$
对平衡镜像对 $r_1=c(1-r_0)$，$\mathbb E_q[\nabla J_q/\hat\sigma_q]=0$，故
$$
\mathbb E[g]=(1-\lambda)(1-1/G)\frac{\nabla J}{s_{\rm glob}}.
$$
因此**任意 $\lambda<1$ 都消除精确抵消**；gap 的下降速率正比于 $(1-\lambda)$。$\lambda=0$ 是 global-std，$\lambda=1$ 是 per-prompt std。

**有限样本**：drift $=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$，其中
$$
\kappa_\lambda=\frac{(1-\lambda)(1-1/G)}{s_{\rm glob}},\qquad
\mathcal{B}_\lambda=\lambda(1-1/G)\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right].
$$
定理 3.2 给出有限时间界。对非镜像对，偏差地板 $\|\mathcal{B}_\lambda\|=\lambda(1-1/G)\|\mathbb E_q[\nabla J_q/\hat\sigma_q]\|$ 随 $\lambda$ 增大，而 $\kappa_\lambda$ 随 $\lambda$ 减小；对镜像对 $\mathcal{B}_\lambda=0$，但 $\kappa_\lambda$ 随 $\lambda$ 减小，$\lambda\to1$ 时 $\kappa_\lambda\to0$、界仍退化（抵消）。$\lambda\to0$ 时偏差地板消失但方差为 global-std 的方差。这给出可调的 bias-variance tradeoff。

**证明**：per-prompt 权重的 drift 为 $(1-1/G)w_q\nabla J_q$；代入 $w_q$ 并取期望得第一式。镜像对的 $\nabla J_1=-c\nabla J_0$、$\hat\sigma_1=c\hat\sigma_0$ 给出 $\mathbb E_q[\nabla J_q/\hat\sigma_q]=(1/2)(1-c/c)\nabla J_0/\hat\sigma_0=0$。有限样本部分直接套用定理 3.2。$\square$

**定理 8.5q**（leave-one-out 无偏归一化） 固定 prompt $q$、$G\ge2$、奖励有界；$w$ 是尺度等变权重（例如 $w(s)=1/(s+\delta)$，$\delta>0$）。令
$$
g_q^{\rm LOO}=\frac1G\sum_{i=1}^G (R_i-\bar R_{-i})\,w(s_{-i})\,S_i,
$$
其中 $\bar R_{-i},s_{-i}$ 是去掉第 $i$ 个样本后的均值与 std。则
$$
\mathbb E[g_q^{\rm LOO}\mid q]=\kappa\,\nabla J_q,
\qquad
\kappa=\mathbb E[w(s_{-1})],
$$
其中 $s_{-1}$ 是 $G-1$ 个样本的 std。若 $\kappa$ 已知（或用独立 pilot 估计 $\hat\kappa$），则 $g_q^{\rm LOO}/\kappa$ 是 $\nabla J_q$ 的无偏估计（pilot 误差另计）。方差满足 $\operatorname{Var}(g_q^{\rm LOO})=O(1/G)$（奖励有界、$\delta>0$）。

**证明**：条件在除 $i$ 外的样本上，$R_i$ 与 $\bar R_{-i},s_{-i}$ 独立；由 baseline 引理，$\mathbb E[(R_i-\bar R_{-i})S_i\mid\text{others}]=\nabla J_q$；乘以与 $R_i$ 独立的 $w(s_{-i})$ 并平均得 $\kappa\nabla J_q$。方差由各项有界与 LOO 结构给出 $O(1/G)$。$\square$

**注 8.5q'（scope）** LOO 去掉的是**自归一化偏差**（$\kappa\ne1$），不是跨 prompt 的镜像抵消：LOO 权重仍是逐 prompt 尺度等变，故镜像对的 pooled drift 仍为零。LOO 与 global-std/hybrid 是互补的：前者修自归一化，后者修跨 prompt 抵消。

**引理 8.5s**（population 缺陷的精确下界） 在 8.10b 的加法平滑、$\sigma_0\in[\sqrt{0.24},0.5]$、$\delta\le\sigma_{\min}=\sqrt3/4$、$c=10$ 下，
$$
|D|=\frac{(c-1)\sigma_0\delta}{2(\sigma_0+\delta)(c\sigma_0+\delta)}\ge0.4438\,\delta.
$$
**证明**：$|D|/\delta=(c-1)\sigma_0/[2(\sigma_0+\delta)(c\sigma_0+\delta)]$ 对 $\delta$ 递减，故最小值在 $\delta=\sigma_{\min}$；对 $\sigma_0$ 的导数符号为 $\delta^2-c\sigma_0^2<0$（因 $\sigma_0\ge\sqrt{0.24}=0.4899>\delta/\sqrt c\le0.137$），故对 $\sigma_0$ 递减，最小值在 $\sigma_0=0.5$；代入得 $9\cdot0.5/(2\cdot0.933\cdot5.433)=0.44387\ge0.4438$。$\square$

**定理 8.5r**（实际轨迹上的收紧常数） 在 8.5c/8.10b 的设定中，轨迹从 $p_0=0.5$ 单调下降到 $p=0.4$，故 $p\in[0.4,0.5]$。在该区间上
$$
p(1-p)\ge 0.4\cdot0.6=0.24,
$$
而 8.5c/8.10b 用的是保守的 $3/16=0.1875$。于是：

(i) **sample std 加法平滑**：$|\Delta\mathrm{gap}|\ge4.5\eta(0.24)^2\frac{(c-1)\delta}{2B_{\max}}(1-1/G)$，故
$$
H\le\frac{0.45}{4.5(0.24)^2(c-1)\delta/(2B_{\max})(1-1/G)}
=\frac{1.956}{(1-1/G)\delta},
$$
比 8.5c 的 $3.204/((1-1/G)\delta)$ 紧 $1.638\times$；下界 $0.889/\delta$ 不变。

(ii) **population 加法平滑**：$p(1-p)\ge0.24$ 使 $\sigma_0^3=(p(1-p))^{3/2}\ge0.24^{3/2}=0.11758$（8.10b 用的是 $(3/16)^{3/2}=0.08119$），故
$$
H\le\frac{0.45}{4.5(1-1/G)|D|_{\min}\cdot0.11758}
=\frac{1.917}{(1-1/G)\delta},
$$
比 8.10b 的 $3.012/((1-1/G)\delta)$ 紧 $1.571\times$；下界 $0.769/((1-1/G)\delta)$ 不变。

**证明**：drift 为负，$p$ 从 $0.5$ 单调降到 $0.4$，故 $p\in[0.4,0.5]$；该区间上 $p(1-p)$ 的最小值为 $0.24$。把 8.5c/8.10b 证明中的 $3/16$ 替换为 $0.24$（sample std 的两个 $p(1-p)$ 因子都替换），或把 $\sigma_{\min}^3=(3/16)^{3/2}$ 替换为 $0.24^{3/2}$（population），即得。$\square$

**注 8.5r'（ODE 与离散）** 上面的 $1.956/1.917$ 是 ODE/连续时间上界；对离散 Euler，沿用 8.5c''/8.10c 的步长条件（$\eta\le0.444/\delta$ 或 $0.3846/((1-1/G)\delta)$）并把过冲 $0.225$ 加上，得到 sample std 的离散上界 $0.675/0.23010=2.933/((1-1/G)\delta)$（原 $4.806$），population 的离散上界 $0.675/0.23485=2.875/((1-1/G)\delta)$（原 $4.517$）。

**定理 8.5x**（加法平滑有限步预算的精确常数） 在定理 8.5c 的平衡镜像对、$c=10$、耦合 sample std、加法平滑、Euler/ODE $p$-动力学设定中，令 $H(\delta)$ 为从 $p=0.5$ 到 $p=0.4$ 的 ODE 预算，$P_G(p)=1-p^G-(1-p)^G$，并定义
$$
C_G:=\frac{2c}{c-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)P_G(p)}=\frac{1}{0.45}\int_{0.4}^{0.5}\frac{dp}{p(1-p)P_G(p)} .
$$
则
$$
\lim_{\delta\to0}\delta\,H(\delta)=C_G .
$$
更强地，$f_\delta(s)=s^2/((s+\delta)(cs+\delta))$ 对 $s\ge s_{\min}$ 满足
$$
0\le\frac1c-f_\delta(s)\le\frac{\delta(1+c)s+\delta^2}{c^2s^2}\le\frac{\delta(1+c)}{c^2s_{\min}}+\frac{\delta^2}{c^2s_{\min}^2}=:\varepsilon(\delta)=O(\delta),
$$
故 $\frac{c-1}{2c}\delta P_G(p)(1-c\varepsilon(\delta))\le|\mathbb E[g]|\le\frac{c-1}{2c}\delta P_G(p)$。代入 $H=\int dp/(p(1-p)|\mathbb E[g]|)$ 得**双边尖锐律**
$$
\frac{C_G}{\delta}\le H(\delta)\le\frac{C_G}{\delta}\,(1+O(\delta))=\frac{C_G}{\delta}+O(1).
$$
即真实常数恰为 $C_G$，且下界对每个 $\delta>0$ 成立。注意 8.5c 的固定上界 $3.204/((1-1/G)\delta)$（$G=8$ 时 $3.662/\delta$）是更松的**有限 $\delta$** 界（比 $C_G/\delta$ 大约 $4\times$），本文**不**声称它收敛到 $C_G$。对 $G=8$（$c=10$）：$P_8(p)\in[0.98255,0.99219]$、$\int_{0.4}^{0.5}dp/(p(1-p))=\ln(1.5)=0.405465$，故
$$
0.9081\le C_8\le0.9170,
$$
把 8.5c 的下界 $0.889/\delta$ 提高到 $C_8/\delta\ge0.9081/\delta$（$2.1\%$）；真实常数由此被确定在 $1\%$ 以内。population 版本的同一计算（用 8.10b 的精确速率 $4.5(1-1/G)|D|\sigma_0^3$、$|D|\to(c-1)\delta/(2c\sigma_0)$）给出 $C=0.901/(1-1/G)$。

**注 8.5x''（$G$ 的边际收益；可操作判据）** $P_G(p)$ 随 $G$ 单调升向 $1$，故 $C_G$ 单调降向 $C_\infty=\frac{2c}{c-1}\ln1.5=0.9010$（即 population 常数 $0.901/(1-1/G)$ 的 $G\to\infty$ 值）。$G=8$ 时 $C_8\in[0.9081,0.9170]$，与 $C_\infty$ 只差 $0.8\%$–$1.8\%$：从有限步预算角度，$G=8$ 已获得几乎全部收益，继续增大 $G$ 对预算常数的改善不超过 $1.8\%$，而采样成本线性增加。这给出一个可操作的 $G$ 选择判据（预算视角）。

**证明**：由 8.5b，$|\mathbb E[g]|=\frac{c-1}{2}\delta\,\mathbb E[f_\delta(s_X)]$。$s_X=0$ 的概率为 $P_0(p)=p^G+(1-p)^G$，其余 $s_X\ge s_{\min}=\sqrt{G-1}/G$；$f_\delta(0)=0$。上面的括号不等式给出逐点双边界，乘 $P_G(p)$ 并代入 ODE 预算 $H(\delta)=\int_{0.4}^{0.5}dp/(p(1-p)|\mathbb E[g](p,\delta)|)$（由 $d\mathrm{gap}/dH=4.5p(1-p)\mathbb E[g]$、$\mathrm{gap}=4.5p$ 得到）即得双边尖锐律与极限。population 版本用同一积分公式与 8.10b 的速率。$\square$

**注 8.5x'（与 8.5c 窗口的关系）** 8.5c 的下界 $0.889/\delta$ 用 $p(1-p)\le1/4$、上界 $3.204/((1-1/G)\delta)$ 用 $p(1-p)\ge0.24$ 与 $s_X\le1/2$，两者都丢弃了 $P_G(p)$ 与积分的 $p$-依赖。定理 8.5x 给出真实常数 $C_G$：$p(1-p)$ 的端点效应与 $s_X=0$ 的退化质量都进入它。对 $G=8$，$C_8\in[0.9081,0.9170]$——旧下界 $0.889$ 已接近（差 $2.1\%$），旧固定上界 $3.662$ 仍松约 $4\times$；**收敛到 $C_G$ 的是真实的 $H\delta$，不是旧上界**。

**定理 8.5ae**（二次平滑的精确常数） 在定理 8.5e 的设定中（平衡镜像对、二次平滑 sample std、$G$ 固定、$c>1$），令 $H(\delta)$ 为从 $p=0.5$ 到 $p=0.4$ 的 ODE 预算，$s_X=\sqrt{\hat p(1-\hat p)}$ 为样本 std，并定义
$$
C'_G:=\frac{4c^2}{c^2-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)\,E[1/s_X;\,s_X>0]},
$$
其中 $E[1/s_X;\,s_X>0]=\sum_{k=1}^{G-1}\binom Gk p^k(1-p)^{G-k}/\sqrt{(k/G)(1-k/G)}$ 是有限和（$s_X\ge s_{\min}>0$ 使期望有限）。则
$$
\lim_{\delta\to0}\delta^2H(\delta)=C'_G,
\qquad
\frac{C'_G}{\delta^2}\le H(\delta)\le\frac{C'_G}{\delta^2}+O(1).
$$
**证明**：由 8.5e，$|\mathbb E[g]|=\frac{c^2-1}{2}\delta^2E\!\left[\frac{s_X^2}{AB(B+cA)}\right]$，$A=\sqrt{s_X^2+\delta^2}$、$B=\sqrt{c^2s_X^2+\delta^2}$。对 $s_X>0$，$\frac{s_X^2}{AB(B+cA)}\to\frac{1}{2c^2s_X}$（$\delta\to0$），且由 $s_X\in[s_{\min},1/2]$ 有逐点双边界
$$
\frac{1}{2c^2s_X}\Bigl(1-O\Bigl(\frac{\delta^2}{s_X^2}\Bigr)\Bigr)\le\frac{s_X^2}{AB(B+cA)}\le\frac{1}{2c^2s_X}
$$
（记 $x=\delta^2/s_X^2$：$A=s_X\sqrt{1+x}$、$B+cA=cs_X(\sqrt{1+x/c^2}+\sqrt{1+x})$，故相对误差为 $O(x)=O(\delta^2/s_X^2)\le O(\delta^2/s_{\min}^2)$）。因此
$$
\frac{|\mathbb E[g]|}{\delta^2}\ge\frac{c^2-1}{4c^2}E[1/s_X;s_X>0]\,(1-O(\delta^2/s_{\min}^2)),
$$
且上界同式无修正项；故
$$
\frac{|\mathbb E[g]|}{\delta^2}\longrightarrow\frac{c^2-1}{4c^2}E[1/s_X;s_X>0],
$$
在 $p\in[0.4,0.5]$ 上一致；代入 ODE 预算 $H(\delta)=\int_{0.4}^{0.5}dp/(p(1-p)|\mathbb E[g](p,\delta)|)$ 得
$$
\frac{C'_G}{\delta^2}\le H(\delta)\le\frac{C'_G}{\delta^2}\bigl(1+O(\delta^2/s_{\min}^2)\bigr)=\frac{C'_G}{\delta^2}+O(1),
$$
其中 $O(1)$ 来自 $(C'_G/\delta^2)\cdot O(\delta^2/s_{\min}^2)$。$\square$

**注 8.5ae'（与 8.5x 的对照）** 8.5x 的加法常数由 $P_G(p)=P(s_X>0)$ 决定（$s_X=0$ 的原子贡献零）；二次常数由 $E[1/s_X;s_X>0]$ 决定（$s_X$ 越小权重越大）。两者共同说明：**$\Theta(\delta^p)$ 律的常数完全由 $s_X$ 在非退化群组上的分布与 $p(1-p)$ 的积分决定**，不需要数值输入。对 $G=8$，$C'_8$ 可由上述有限和与一维积分解析算出（不在本文展开）。

**定理 8.5af**（MSE 最优的 prompt 采样；偏差-方差插值） 对**任意** prompt 池、population std（每个 prompt 的归一化 drift 为 $\pi$-范数单位方向；one-hot 二值族是实例），令 $\sigma_q:=\|u_q\|_\pi$（8.5l 的约定，使 $v_q:=u_q/\sigma_q$ 在 $\pi$-范数下为单位向量）、$S=\sum_q\mu_q\sigma_q$、$g_*=\nabla J/S\in\mathrm{conv}\{v_q\}$（因 $g_*=\sum_q(\mu_q\sigma_q/S)v_q$）。每次更新采一个 prompt $q\sim\nu$ 并用 $N$ 个样本的平均 $\hat g_N=\frac1N\sum_{i=1}^Nv_{q_i}$ 估计 $g_*$，记 $m=\sum_q\nu_qv_q$。则
$$
\mathrm{MSE}(\nu):=\mathbb E\|\hat g_N-g_*\|^2=\|m-g_*\|^2+\frac{1-\|m\|^2}{N},
$$
且最优均值是投影
$$
m^*=\Pi_{\mathrm{conv}\{v_q\}}\Bigl(\frac{g_*}{1-1/N}\Bigr)\quad(N>1),\qquad
m^*=\arg\max_{m\in\mathrm{conv}\{v_q\}}\langle m,g_*\rangle\quad(N=1),
$$
最优 $\mathrm{MSE}=\|m^*-g_*\|^2+(1-\|m^*\|^2)/N$；最优采样分布 $\nu^*$ 是 $m^*$ 的任一凸表示。特别地：
- **任务采样** $\nu=\mu$ 给出 $m=\sum_q\mu_qv_q$（方向平衡时 $m=0$），偏差 $\|g_*\|$、方差 $1/N$；
- **$\sigma$-倾斜采样** $\nu\propto\mu\sigma$ 给出 $m=g_*$（零偏差）、方差 $(1-\|g_*\|^2)/N$；
- **最优采样**在两者之间插值：$N$ 小时方差项 $(1-\|m\|^2)/N$ 主导，最优 $m$ 被推向范数最大的顶点（与 $g_*$ 最对齐者）；$N$ 大时偏差项主导，$m\to g_*$。
并且 $m^*\to g_*$（$N\to\infty$），故 $\min_\nu\mathrm{MSE}\to0$。

**证明**：$\mathbb E\|\hat g_N-g_*\|^2=\|\mathbb E\hat g_N-g_*\|^2+\mathrm{tr}\,\mathrm{Cov}(\hat g_N)$，而 $\mathrm{Cov}(\hat g_N)=\frac1N(\mathbb E[vv^T]-mm^T)$，$\mathrm{tr}=\frac1N(1-\|m\|^2)$（因 $\|v_q\|_\pi=1$），即得 MSE 公式。最优性是对 $m\in\mathrm{conv}\{v_q\}$ 最小化凸二次 $(1-1/N)\|m\|^2-2\langle m,g_*\rangle+\mathrm{const}$（$N>1$），其无约束极小点为 $g_*/(1-1/N)$，投影到凸集即得；$N=1$ 时退化为线性规划，取与 $g_*$ 内积最大的顶点。$m^*\to g_*$ 由投影的连续性与 $g_*\in\mathrm{conv}\{v_q\}$ 得到。$\square$

**注 8.5af'（与 8.5ab/8.5ad 的关系）** 8.5ab 给的是“保证对齐率为正”的定性分类（$g>0$ 当且仅当 $w$ 在每个 $T_\pi$ 上为常数），8.5ad 给的是零偏差的唯一精确修复；本定理给出**定量的 MSE 最优采样**：它不是任务分布（有偏），也不是 $\sigma$-倾斜分布（无偏但方差较大），而是 $(1-1/N)^{-1}g_*$ 到 $\mathrm{conv}\{v_q\}$ 的投影对应的凸组合。这给出了一个可操作的 prompt 采样规则：$N$ 越小越应偏向方差最小（范数最大、与 $g_*$ 最对齐）的顶点，$N$ 越大越应逼近 $\sigma$-倾斜分布。代价是 $g_*$（或 $\nabla J$ 与 $S$）需要估计；若用 pilot 估计，其误差进入偏差。

**定理 8.5ag**（免 pilot 的两阶段自适应采样；$O(1/N)$ 端到端保证） 设定同 8.5af。把 $N$ 个样本分成 $N_1+N_2=N$：第一阶段从任意满支撑 $\nu_0$ 采 $N_1$ 个 prompt 得 $\hat g_*$；第二阶段用 $\hat g_*$ 代替 $g_*$ 构造 8.5af 的最优分布 $\hat\nu=\nu^*(\hat g_*)$，从 $\hat\nu$ 采 $N_2$ 个样本并平均得 $\hat g$。则
$$
\mathbb E\|\hat g-g_*\|^2\;\le\;2\,\mathrm{MSE}^*(N_2)+\frac{2}{N_1(1-1/N_2)^2}+\frac{1}{N_2},
$$
其中 $\mathrm{MSE}^*(N_2)$ 是 8.5af 的 oracle 最优 MSE。取 $N_1=N_2=N/2$ 得
$$
\mathbb E\|\hat g-g_*\|^2\le2\,\mathrm{MSE}^*(N/2)+\frac{4}{N(1-2/N)^2}+\frac{2}{N}=O(1/N),
$$
附加项在 $N\ge20$ 时 $\le7/N$；不需要预先知道 $g_*$。

**证明**：给定 $\hat g_*$，第二阶段的最优均值为 $\hat m=\Pi_C(\hat g_*/(1-1/N_2))$，其 MSE 为 $\|\hat m-g_*\|^2+(1-\|\hat m\|^2)/N_2$。由投影的 $1$-Lipschitz 性与 $\|a-b\|^2\le2\|a-c\|^2+2\|c-b\|^2$，
$$
\|\hat m-g_*\|^2\le2\Bigl\|\Pi_C\Bigl(\frac{\hat g_*}{1-1/N_2}\Bigr)-\Pi_C\Bigl(\frac{g_*}{1-1/N_2}\Bigr)\Bigr\|^2+2\|m^*-g_*\|^2
\le\frac{2\|\hat g_*-g_*\|^2}{(1-1/N_2)^2}+2\|m^*-g_*\|^2,
$$
其中 $m^*=\Pi_C(g_*/(1-1/N_2))$。又 $\mathbb E\|\hat g_*-g_*\|^2=(1-\|m_0\|^2)/N_1\le1/N_1$（$m_0=\sum_q\nu_{0,q}v_q$），且 $(1-\|\hat m\|^2)/N_2\le1/N_2$。代入得
$$
\mathbb E\|\hat g-g_*\|^2\le2\Bigl(\|m^*-g_*\|^2+\frac{1-\|m^*\|^2}{N_2}\Bigr)+\frac{2}{N_1(1-1/N_2)^2}+\frac{1}{N_2}
=2\,\mathrm{MSE}^*(N_2)+O(1/N).
$$
取 $N_1=N_2=N/2$ 即得所示 $O(1/N)$ 界。$\square$

**注 8.5ag'（为什么需要两阶段）** 8.5af 的最优分布依赖 $g_*=\nabla J/S$，直接使用需 pilot；本定理说明用 $N/2$ 样本估计 $g_*$、再用 $N/2$ 样本按 $\hat\nu$ 采样的两阶段方案，其 MSE 至多为 oracle 的 $2$ 倍加 $O(1/N)$。代价是第一阶段样本不直接用于最终估计；若用 all-sample 的 cross-fitting 可把常数降到接近 $1$（标准 $K$-fold 论证），本文不展开。这里的关键是：**pilot 误差只以 $\|\hat g_*-g_*\|^2$ 的形式进入，且被投影的 Lipschitz 性放大为常数倍**，不会破坏 $O(1/N)$ 率。

**定理 8.5ah**（最小范数方向平衡修复） 设目标方向 $g_*\ne0$、当前归一化更新的均值 $m$（$\|m\|_\pi\le1$），对齐 $\langle m,g_*\rangle_\pi$ 可为零或负。定义
$$
u^*:=\arg\min\bigl\{\|u\|_\pi:\ \langle m+u,\,g_*\rangle_\pi\ge0\bigr\}.
$$
则
$$
u^*=-\frac{\min(0,\langle m,g_*\rangle_\pi)}{\|g_*\|_\pi^2}\,g_*,
$$
即 $u^*$ 是 $m$ 在 $\{u:\langle m+u,g_*\rangle_\pi\ge0\}$ 上的**最小范数投影修正**；对任意 $\varepsilon>0$，
$$
u^*_\varepsilon=u^*+\frac{\varepsilon}{\|g_*\|_\pi}g_*
$$
满足 $\langle m+u^*_\varepsilon,g_*\rangle_\pi\ge\varepsilon\|g_*\|_\pi$（当 $\langle m,g_*\rangle_\pi\le0$ 时取等）且
$$
\|u^*_\varepsilon\|_\pi=\frac{\max(0,-\langle m,g_*\rangle_\pi)}{\|g_*\|_\pi}+\varepsilon .
$$
把更新 $m$ 替换为 $m+u^*_\varepsilon$ 后 drift 为 $(1-1/G)(m+u^*_\varepsilon)$，故
$$
\frac{dJ}{dH}=(1-1/G)S\,\langle g_*,m+u^*_\varepsilon\rangle_\pi
\ge(1-1/G)S\,\varepsilon\|g_*\|_\pi,
$$
把 $J$ 提高 $\Delta$ 的预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$。**$u^*$ 在所有加性修正（不限于 $\operatorname{span}\{v_q\}$）中范数最小**；$\varepsilon=0$ 时为最小范数非负对齐修正，$\varepsilon>0$ 给出正对齐裕度。

**证明**：约束集是半空间 $\{u:\langle u,g_*\rangle_\pi\ge-\langle m,g_*\rangle_\pi\}$，其最小范数点是从 $0$ 到该半空间的投影，即沿法向 $g_*$ 的修正
$$
u^*=-\frac{\min(0,\langle m,g_*\rangle_\pi)}{\|g_*\|_\pi^2}g_* .
$$
若 $\langle m,g_*\rangle_\pi\ge0$，投影为 $0$；否则为 $-\langle m,g_*\rangle_\pi g_*/\|g_*\|_\pi^2$。加 $\varepsilon g_*/\|g_*\|_\pi$ 后对齐 $\ge\varepsilon\|g_*\|_\pi$（$\langle m,g_*\rangle_\pi\le0$ 时取等），范数为两项之和（同向）。drift 与预算由 $dJ/dH=\langle\nabla J,\text{drift}\rangle=(1-1/G)S\langle g_*,m+u^*_\varepsilon\rangle_\pi$ 积分得到。$\square$

**注 8.5ah'（与 8.5ad/8.5af 的关系；实现性与先例）** 半空间投影 $u^*=-\min(0,\langle m,g_*\rangle)g_*/\|g_*\|^2$ 是**经典闭式**（Boyd–Vandenberghe《Convex Optimization》§8.1.1 的半空间投影；A-GEM（Chaudhry et al. 2019, arXiv:1909.02691）对 $\langle\tilde g,g_{\rm ref}\rangle\ge0$ 的闭环式与之逐字相同；PCGrad（2001.06782）、safety-layer（Dalal et al. 2018）、CUP/PCPO（2209.07089）用同一 primitive 保证与参考/代价梯度的内积非负）。**本文不声称投影本身是新的**；GRPO-specific 的部分是：(a) $g_*=\sum(\mu_q\sigma_q/S)v_q$ 可由同一批观测直接算出（无需 pilot），(b) 把对齐 $\varepsilon\|g_*\|$ 直接代入 drift 恒等式得到有限步预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|)$，并把它与 8.5ad（分布级）、8.5af（统计最优）并列为三条互补修复。 8.5ad 通过改变采样分布实现零偏差，8.5af 选 MSE 最优采样，8.5ah 则是对**更新本身**做最小范数加性修正：它是使对齐非负的所有修正中欧氏（$\pi$-范数）最小者，几何上是 $m$ 到半空间 $\{\langle u,g_*\rangle_\pi\ge0\}$ 的投影。它不改变采样分布、不需要额外 pilot：对 population std，若采样为任务分布 $\nu=\mu$（或 batch 覆盖全部 prompt），$g_*=\sum_q(\mu_q\sigma_q/S)v_q$ 可由同一批观测的 $v_q,\sigma_q$ 与已知 $\mu_q$ 直接算出；若 $\nu\ne\mu$，则需重要性权重 $\mu_q/\nu_q$ 或全池估计，成本另计；若 $\sigma_q$ 为估计值，其误差进入对齐裕度。代价是引入有意的偏差（更新不再是无偏估计，而是安全投影版本）。三条修复互补：分布级（8.5ad）、统计最优（8.5af）、几何最小（8.5ah）。

**定理 8.5ai**（统一主定理：任意 $|A|$、任意平滑阶 $p$、匹配常数） 在平衡镜像对 $r_1=A-c\,r_0$（$c>1$）下：

(i) **任意 $|A|\ge2$ 的 drift 律**（两 prompt 镜像对；其余梯度为零的 prompt 不改变它）（population std 核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$，阶 $p$、$\varphi^{(p)}(0)<0$）：
$$
\|\mathbb E[g]\|_\pi=\frac12\left(1-\frac1G\right)\left|\varphi\!\left(\frac{\delta}{\sigma_0}\right)-\varphi\!\left(\frac{\delta}{c\sigma_0}\right)\right|=\Theta(\delta^p);
$$

(ii) **任意 $|A|\ge2$ 的有限步预算**（同一核）：若轨迹上 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$，则对任意 $\eta\in(0,1)$、$\delta\le\varepsilon(\eta)\sigma_{\min}$，
$$
H\le\frac{4\Delta\,\sigma_{\min}^{p-1}}{(1-1/G)(c-1)\,c_p(\eta)\,\delta^p},\qquad
c_p(\eta)=(1-\eta)\frac{|\varphi^{(p)}(0)|(1-c^{-p})}{p!};
$$

(iii) **$|A|=2$、sample std、$c=10$ 的匹配常数**（$p=1,2$；8.5x/8.5ae 的原文以 $c=10$ 陈述，其证明对一般 $c$ 的公式部分成立，但 gap 归一化 $4.5p$ 与积分区间 $[0.4,0.5]$ 是 $c=10$ 的）：
$$
\frac{C_G}{\delta^p}\le H(\delta)\le\frac{C_G}{\delta^p}+O(1)\quad(p=1),\qquad
\frac{C'_G}{\delta^p}\le H(\delta)\le\frac{C'_G}{\delta^p}+O(1)\quad(p=2),
$$
其中 $C_G=\frac{2c}{c-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)P_G(p)}$、$C'_G=\frac{4c^2}{c^2-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)E[1/s_X;s_X>0]}$。

**证明**：(i) 由 8.5y（$\nabla J_1=-c\nabla J_0$、$\sigma_1=c\sigma_0$ 的 Taylor 展开）；(ii) 由 8.5aa（$dJ/dH=\frac14(1-1/G)(c-1)|\mathrm{bracket}|\sigma_0$ 与 $|\mathrm{bracket}|\ge c_p(\eta)(\delta/\sigma_0)^p$）；(iii) 由 8.5x（加法）与 8.5ae（二次）的逐点双边界与控制收敛。三部分共享同一镜像结构与 $\sigma_1=c\sigma_0$。$\square$

**注 8.5ai'（主定理的统一范围）** (i)(ii) 覆盖任意 $|A|$ 与任意阶 $p$（两 prompt 镜像对；额外零梯度 prompt 不改变它）；(iii) 的**精确常数**按定理 scope 限定在 $|A|=2$、$c=10$ 的 sample std（$|A|\ge3$ 的 drift 与预算由 (i)(ii) 给出）。三者共享同一证明骨架：镜像给出 $\sigma_1=c\sigma_0$ 与 $\nabla J_1=-c\nabla J_0$，Taylor 展开给出阶 $p$，逐点双边界给出匹配常数。

> **⚠ 第三轮修正（本条第二轮的定量部分是错的，别再引用旧版）**：第 (i) 式的 $\mathbb E[g]=(1-1/G)\sum_q\mu_qv_q$ 与第 (ii) 式的 $\|\mathbb E[g]\|_\pi\ge(1-1/G)\delta_{\rm hull}$ 在**非均匀 $\pi$** 时是**假的**：正确恒等式是 $\mathbb E[g]=(1-1/G)\sum_q\mu_qDv_q=(1-1/G)D\bar v$（多一个 $D$），因此只能得到 $\|\mathbb E[g]\|_\pi\ge(1-1/G)\pi_{\min}\delta_{\rm hull}$。反例：$\pi=(0.98,0.01,0.01)$、三个两两 $\pi$-正交的单位方向、$G=3$ 时 $\delta_{\rm hull}=1/\sqrt3=0.57735$ 而 $\min_\mu\|\mathbb E[g]\|_\pi=0.004714$（比值 $0.0123$）。同时式 (ii) 把**欧氏**配对 $\langle\nabla J,\mathbb E[g]\rangle$ 写成了 $\pi$-内积，非均匀 $\pi$ 时不成立。修正版见 `report.md` §1.8 与 `experiments/r3_checks.py` §B；**零 drift 的精确判据 $\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}$ 仍然正确**（$D$ 可逆）。以下正文保留原文，仅作历史记录。

**定理 8.5aj**（零 drift 几何–预算字典；任意 $K$、$|A|$）〔**第三轮：定量部分已作废**，见上方警示与 `report.md` §1.8〕 对任意 prompt 池、population std，令 $v_q=u_q/\sigma_q$（$\pi$-范数单位方向）、任务权重 $\mu$、$\delta_{\rm hull}:=\operatorname{dist}(0,\operatorname{conv}\{v_q\})$。则：

(i) **零 drift 的精确几何**〔**成立**〕：$\mathbb E[g]=0\iff\sum_q\mu_qv_q=0$（等价地 $0$ 属于以 $\mu$ 为权的凸包）。若 $0\notin\operatorname{conv}\{v_q\}$，则对**所有** $\mu$ 有〔**作废**：应为 $\pi_{\min}$ 版〕
$$
\|\mathbb E[g]\|_\pi\ge(1-1/G)\,\delta_{\rm hull}\qquad\text{（错；应为 }(1-1/G)\pi_{\min}\delta_{\rm hull}\text{）};
$$
(ii) **有限步预算**：若 $\delta_{\rm hull}>0$、$\nabla J\ne0$，则〔**作废**：混合内积 + 缺 $\pi_{\min}$〕
$$
\left|\frac{dJ}{dH}\right|=\left|\langle\nabla J,\mathbb E[g]\rangle\right|\ge(1-1/G)\,\pi_{\min}\delta_{\rm hull}\|\bar\delta\|_{\pi^2}|\cos\phi|,
$$
故改变 $J$ 的量级 $\Delta$ 所需预算 $H\le\Delta/((1-1/G)\delta_{\rm hull}\|\nabla J\|_\pi|\cos\phi|)$，其中 $\phi$ 是 $\mathbb E[g]$ 与 $\nabla J$ 的夹角。**符号**：$\cos\phi\ge0$ 时是前进，$\cos\phi<0$ 时同一幅度是反学习（$J$ 下降），两者预算同为上式；若只声称前进，需额外假设 $\cos\phi>0$。
(iii) **三条实例统一**：$|A|=2$ 时 $v_q\in\{\pm e\}$；若池中同时有 $+e$ 与 $-e$，则 $\delta_{\rm hull}=0$，且零 drift 当且仅当 $W_+=W_-$（8.5u）；若池中只有一侧，则 $\delta_{\rm hull}=1$、预算 $O(1)$。one-hot 二值族（8.5z）的方向以权重 $\sigma_q/S$ 正张成 $0$，故 $\delta_{\rm hull}=0$。一般池若 $0\notin\operatorname{conv}\{v_q\}$，则 $\delta_{\rm hull}>0$ 且预算为 $O(1)$（不随 $\delta$ 退化）。

**证明**：(i) $\mathbb E[g]=(1-1/G)\sum\mu_qv_q$ 是凸组合，其范数不小于 $0$ 到凸包的距离 $\delta_{\rm hull}$（凸性）。零 drift 当且仅当该凸组合为 $0$。(ii) 由 Cauchy–Schwarz 与 $\|\mathbb E[g]\|\ge(1-1/G)\delta_{\rm hull}$，$dJ/dH=\langle\nabla J,\mathbb E[g]\rangle\ge\|\nabla J\|\|\mathbb E[g]\||\cos\phi|$。(iii) 直接代入 $v_q$ 的取值。$\square$

**注 8.5aj'（与 8.5ab/8.5u' 的关系；经典几何）** 凸包几何是经典的：MGDA/Pareto 平稳性用 $0\in\operatorname{conv}\{g_i\}$ 判“无公共下降方向”，Bertsekas 的 gradient-related 条件用 $\|g\|\ge\mu\|\nabla J\|$，Burke 的 gradient sampling 用 $\operatorname{dist}(0,\operatorname{conv})$ 作为下降幅度。本文不声称这些几何是新的；GRPO-specific 的部分是把 $\delta_{\rm hull}$ 与 per-prompt 单位方向的 drift 预算接起来（8.5u/8.5z 是实例）。 本定理把“零 drift 集”与“有限步预算”放进同一几何对象：$\delta_{\rm hull}$ 是 $0$ 到单位方向凸包的距离。8.5ab 的 minimax 分类是它在 one-hot 族上的细化（按 $T_\pi$ 分类）；8.5u' 的 margin 下界是 (ii) 的特例。**注意**：$\delta_{\rm hull}>0$ 只给预算的充分条件；$\delta_{\rm hull}=0$ 时仍可能有非零 drift（8.5z 的 $\mu\propto\sigma$ 就是零 drift，但其他 $\mu$ 非零），故 $\delta_{\rm hull}=0$ 不蕴含零 drift。

**定理 8.5ak**（唯一无偏 ≠ MSE 最优；与 IS-GRPO 的对比） 在 8.5af 的设定中（$g_*\in\operatorname{conv}\{v_q\}$、$g_*\ne0$、$N>1$，且存在 $m\in C=\operatorname{conv}\{v_q\}$ 使 $\langle m,g_*\rangle_\pi>\|g_*\|_\pi^2$，即 $g_*$ 不是 $\langle\cdot,g_*\rangle$ 在 $C$ 上的支撑点），$\sigma$-倾斜采样（$\nu\propto\mu\sigma$）无偏（$m=g_*$），其 MSE 为 $(1-\|g_*\|^2)/N$；而 8.5af 的最优 MSE **严格更小**。即：**$\sigma$-倾斜是方向独立族上唯一的无偏选择，但对每个有限 $N$ 都不是 MSE 最优**。

**证明**：MSE 的目标函数 $f(m)=(1-1/N)\|m\|^2-2\langle m,g_*\rangle+\mathrm{const}$ 严格凸，无约束极小点为 $g_*/(1-1/N)\ne g_*$。$g_*$ 是约束极小点当且仅当 $-\nabla f(g_*)/2=(1/N)g_*$ 属于 $C$ 在 $g_*$ 处的法锥；由假设存在 $m\in C$ 使 $\langle m,g_*\rangle>\|g_*\|^2$，沿 $g_*$ 方向移动可降低 $f$，故 $g_*$ 不是极小点，$m^*\ne g_*$ 给出严格更小的 MSE。若不存在这样的 $m$（如 $C$ 是一条以 $g_*$ 为中点、垂直于 $g_*$ 的线段），投影可退化为 $g_*$，等号成立。$\square$

**注 8.5ak'（与 2601.23135/IS-GRPO 的关系；经典偏差-方差）** 偏差-方差/Stein 收缩是教科书内容；更强地，robust constrained estimation（Beck–Eldar, SIMAX'07；Eldar–Beck–Teboulle, TSP'08）已证明 minimax 估计（Chebyshev 中心）支配约束最小二乘，“无偏但非 MSE 最优”在估计论中不是新现象；2511.03710/2602.05165 已在 RLVR 的 baseline 上展示“无偏但 MSE 次优”。本文不声称该现象是新的；GRPO-specific 的部分是把它落在 8.5af 的凸投影最优解上，并给出 $\sigma$-倾斜（IS-GRPO）与投影最优的精确对比。 IS-GRPO 以“保持与全梯度正对齐”为目标提出 $\sigma$-倾斜采样；8.5ad 证明它是方向独立族上唯一零偏差的选择，本定理进一步说明它在**有限 $N$ 的 MSE 意义下严格次优**：最优解是 $g_*/(1-1/N)$ 到 $\operatorname{conv}\{v_q\}$ 的投影（8.5af），在 $N$ 小时偏向低方差顶点、$N$ 大时才逼近 $\sigma$-倾斜。这把“无偏修复”与“统计最优修复”区分开：前者唯一但非最优，后者是偏差–方差最优。
**定理 8.5al**（广义匹配律：$J$-进度 $=\Theta(\Delta^2)$，预算 $=\Theta(1/\Delta^2)$；任意 $|A|$、任意 reward 对） 两 prompt、平衡混合、population std，设 $u_1=\alpha u_0+v$、$v\perp u_0$、$\alpha<0$（负仿射侧），$\sigma_0=\|u_0\|_\pi$、$\Delta=\|v\|_\pi$。则 drift 的范数为
$$
\frac{1-1/G}{2}\cdot\frac{\Delta}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}}
\le\|\mathbb E[g]\|_\pi
\le\frac{1-1/G}{2}\left(\frac{\Delta}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}}+\frac{\Delta^2}{\alpha^2\sigma_0^2}\right)=\Theta(\Delta),
$$
而 $J$-进度为
$$
\frac{dJ}{dH}=\langle\nabla J,\mathbb E[g]\rangle
=\frac14\left(1-\frac1G\right)\Delta^2\,B(\alpha,\sigma_0,\Delta),
$$
其中
$$
B=\frac{(1+\alpha)\sigma_0}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}\left(\sqrt{\alpha^2\sigma_0^2+\Delta^2}-\alpha\sigma_0\right)}+\frac{1}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}},
$$
当 $\Delta\le|\alpha|\sigma_0/2$ 时 $B=\Theta(1/(|\alpha|\sigma_0))>0$。因此**有限步预算**
$$
H=\Theta\!\left(\frac{1}{\Delta^2}\right),
$$
显式地 $\Delta_{\rm gap}/((9/8)C_{\rm up}\Delta^2)\le H\le\Delta_{\rm gap}/((27/32)C_{\rm low}\Delta^2)$，其中 $C_{\rm up}=\frac14(1-1/G)\sup B$、$C_{\rm low}=\frac14(1-1/G)\inf B$ 在 $\Delta\le|\alpha|\sigma_0/2$ 上取。

**证明**：由 8.5l，$\|\mathbb E[g]\|_\pi=\frac{1-1/G}{2}\|F_0+F_1\|_\pi$、$F_0=u_0/\sigma_0$、$F_1=(\alpha u_0+v)/\sqrt{\alpha^2\sigma_0^2+\Delta^2}$。正交分量为 $v/\sqrt{\alpha^2\sigma_0^2+\Delta^2}$，给出 drift 下界；平行分量的范数 $\le\Delta^2/(\alpha^2\sigma_0^2)$，给出 drift 上界。对 $J$-进度，$\nabla J=\frac12(u_0+\alpha u_0+v)$，
$$
\langle u_0,F_0+F_1\rangle=\frac{\sigma_0\,\Delta^2}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}\left(\sqrt{\alpha^2\sigma_0^2+\Delta^2}-\alpha\sigma_0\right)},\qquad
\langle v,F_0+F_1\rangle=\frac{\Delta^2}{\sqrt{\alpha^2\sigma_0^2+\Delta^2}},
$$
故 $\langle\nabla J,\mathbb E[g]\rangle=\frac14(1-1/G)\Delta^2B$。$\alpha<0$、$\Delta\le|\alpha|\sigma_0/2$ 时 $B\in[\Theta(1/(|\alpha|\sigma_0)),\Theta(1/(|\alpha|\sigma_0))]$，即 $\Theta(\Delta^2)$。预算由 $|dJ/dH|$ 的上下界积分得到。$\square$

**注 8.5al'（两种扰动、两个指数）** 本定理揭示**两种不同的慢化机制**：(a) **权重/平滑扰动**（$\sigma_q\mapsto\sigma_q+\delta$）使 drift 与 $\nabla J$ 平行，$J$-进度 $=\Theta(\delta)$、预算 $\Theta(1/\delta)$（8.5c/8.5x）；(b) **reward 空间的正交扰动**（$v\perp u_0$）使 drift 与 $\nabla J$ 正交到一阶，$J$-进度 $=\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$（本定理）。因此"到负仿射轨道的距离"分两类：沿权重方向的距离给出 $1/\delta$，沿 reward 方向的距离给出 $1/\delta^2$。这把 8.5l 的距离控制升级为**任意 $|A|$、任意 reward 对**的二分匹配律，并与 8.5c/8.5x 的镜像平滑律严格区分。

**定理 8.5am**（prompt 分布上的 minimax 最优加权：正则化 Chebyshev 中心；antipodal 池的零 drift 加权即 minimax 最优） 设方向 $v_q$ 满足 $\|v_q\|_\pi=1$、$C=\operatorname{conv}\{v_q\}$；任务权重 $\mu$ 使目标 $g=\sum_q(\mu_q\sigma_q/S)v_q$ 遍历 $C$（$\sigma_q>0$ 固定时 $\mu\mapsto(\mu_q\sigma_q/S)$ 是单纯形到单纯形的双射）。一个**设计**是采样分布 $w\in\Delta_K$，估计量取样本均值 $\hat g=\frac1N\sum_{i=1}^Nv_{q_i}$、$q_i\sim w$。则 $\mathbb E[\hat g]=m=\sum_qw_qv_q\in C$ 且

$$
\mathbb E\|\hat g-g\|_\pi^2=\|m-g\|_\pi^2+\frac{1-\|m\|_\pi^2}{N}.
$$

(i) **一般池**：在样本均值类上，minimax 设计均值为

$$
m^\star=\arg\min_{m\in C}\left\{\left(1-\frac1N\right)\|m\|_\pi^2+\max_q\left(1-2\langle m,v_q\rangle_\pi\right)\right\},
$$

等价地由 SOCP $\min t$、约束 $t\ge1-2\langle m,v_q\rangle_\pi+(1-\frac1N)\|m\|_\pi^2\ (\forall q)$、$m\in C$ 精确求出；minimax 风险为 $\frac1N+t^\star$。

(ii) **两 prompt**：$s=\langle v_0,v_1\rangle_\pi$、$N\ge1$ 时唯一 minimax 均值为 $m^\star=(v_0+v_1)/2$（即 $w_0=w_1=1/2$，与 $N$ 无关），minimax 风险为 $\frac{(1-s)(N+1)}{2N}$。

(iii) **antipodal 池**：若 $C=-C$（池对每个 $v_q$ 含 $-v_q$），则 $m^\star=0$ 是 minimax 设计，**最坏风险为 $1+1/N$**（各 $g$ 上的风险为 $\|g\|_\pi^2+1/N$，故 $m=0$ 时风险在整个 $C$ 上不是常数）；任一 $m\ne0$ 的最坏风险超出量 $\ge\|m\|_\pi^2(1-1/N)$。因此**镜像对（$v_1=-v_0$）的零 drift 加权 $\mu_0=\mu_1=1/2$ 恰是 minimax 最优加权**：8.5u/8.5z 的“零 drift 病态”在任务权重不确定时是最优的稳健设计。

(iv) **专门化 vs 稳健**：$s=0$ 时，为 $g=v_0$ 专门化的设计（只采 prompt 0）在其目标上风险为 $0$、在 $g=v_1$ 上为 $2$；minimax 设计在两端点各为 $\frac12+\frac1{2N}$、最坏 $\frac{N+1}{2N}$，比专门化的最坏情形好 $\frac{4N}{N+1}$ 倍。

**证明**：(i) 采样分布 $w$ 不依赖 $g$，故样本均值类的风险只通过 $m$ 与 $g$ 进入：对固定 $w$，$\mathbb E\|\hat g-g\|^2=\|m-g\|^2+\frac1N(\sum_qw_q\|v_q\|^2-\|m\|^2)=\|m-g\|^2+\frac{1-\|m\|^2}{N}$。对 $g\in C$ 取上确界：$\|g\|^2-2\langle m,g\rangle$ 是凸函数，在紧多面体 $C$ 上的最大值必在顶点 $v_q$ 取到，故 $\max_{g\in C}\|m-g\|^2=\max_q(1-2\langle m,v_q\rangle+\|m\|^2)$；再对 $m\in C$ 取极小即得 (i)。(ii) 令 $m=(1-t)v_0+tv_1$、$t\in[0,1/2]$，则 $\min_q\langle m,v_q\rangle=s+(1-s)t$、$\|m\|^2=1-2(1-s)t+2(1-s)t^2$，故

$$
\Phi(t)=1-2s-2(1-s)t+\left(1-\frac1N\right)\left[1-2(1-s)t+2(1-s)t^2\right]+\frac1N,
$$

$\Phi'(t)=(1-s)\left[-2-2(1-\frac1N)+4(1-\frac1N)t\right]$，在 $t=1/2$ 处等于 $-2(1-s)<0$，且 $\Phi'$ 严格递增（$s<1$），故 $\Phi$ 在 $[0,1/2]$ 上严格递减、最小值在 $t=1/2$；代入得 $\frac{(1-s)(N+1)}{2N}$。$s=1$ 时 $C$ 退化为单点，结论平凡。(iii) $m=0$ 时风险 $=\|g\|^2+\frac1N\le1+\frac1N$，最坏值在顶点取到、为 $1+\frac1N$；$m\ne0$ 时由 $C=-C$ 存在 $g\in C$ 使 $\langle m,g\rangle\le0$，于是 $\|m-g\|^2\ge1+\|m\|^2$，风险 $\ge1+\frac1N+\|m\|^2(1-\frac1N)$。(iv) 代入 $s=0$ 的 (ii)：$\|m^\star-v_i\|^2=(1-s)/2=1/2$，设计方差 $(1-\|m^\star\|^2)/N=1/(2N)$，合计 $\frac12+\frac1{2N}=\frac{N+1}{2N}$；$m=v_0$ 时在 $g=v_1$ 上的风险为 $\|v_0-v_1\|^2=2$。$\square$

**注 8.5am''（经典先例）** (i) 的 minimax 目标与 Chebyshev 中心是经典的：Duchi–Namkoong《Learning Models with Uniform Performance via Distributionally Robust Optimization》（arXiv:1810.08750, JMLR'21）明确写出 $\theta_{\rm minimax}=\arg\min_\theta\max_{v\in V}\|\theta-\theta_v\|^2$ 即 $\{\theta_v\}$ 的 Chebyshev 中心，并给出从经验风险解到 minimax 解的插值；Beck–Eldar（SIMAX'07）、Eldar–Beck–Teboulle（TSP'08）的 robust constrained estimation 进一步证明 minimax 估计（Chebyshev 中心）支配约束最小二乘，即“无偏 ≠ MSE 最优”在估计论中已是定理。中心对称体的 Chebyshev 中心是原点也是标准事实。**本文不声称这些经典结论是新的**；GRPO-specific 的内容只有：(a) 可实现均值集恰是方向凸包 $C$；(b) antipodal 池的 minimax 设计恰是 8.5u/8.5z 的零 drift 加权；(c) 专门化/稳健的精确风险比 $4N/(N+1)$。

**注 8.5am'（scope；与 8.5af 的关系；经典对照）** (i)–(iv) 的 minimax 是在**样本均值类**上取的：设计 $w$ 由算法选择、不依赖 $g$，故样本本身对 $g$ 不含信息，估计误差是纯偏差加设计方差，稳健化必然表现为向 $C$ 中心收缩。这与经典 Chebyshev 中心、minimax 估计与分布鲁棒优化一致；本文的 GRPO-specific 内容是：(a) 把可实现的均值集识别为方向凸包 $C$，(b) 证明 antipodal 池的 minimax 加权**恰是** 8.5u/8.5z 的零 drift 加权，(c) 给出专门化与稳健的精确风险比 $4N/(N+1)$。若任务权重 $\mu$ 已知，则 8.5af 的 $g$-专门化设计在该任务上严格更优（(iv) 的 $0$ vs $\frac14+\frac1{2N}$）；minimax 设计是 $\mu$ 不确定时的稳健选择。两者不是竞争关系而是同一设计问题的两个端点。

**定理 8.5an**（共享表示下的 prompt 级分离与交换率） 设策略共享参数 $\theta$、prompt $q$ 的梯度 $\nabla J_q=\sigma_qv_q$（$\|v_q\|_\pi=1$）、任务权重 $\mu$、$m=\sum_q\mu_qv_q$。

(i) **一般 $K$ 的受害阈值**：记冲突度 $\rho_q:=\max_{r\ne q}(-\langle v_q,v_r\rangle_\pi)$。若 $\mu_q<\rho_q/(1+\rho_q)$，则

$$
\langle\nabla J_q,m\rangle_\pi\le\sigma_q\left[\mu_q-\rho_q(1-\mu_q)\right]<0,
$$

即 prompt $q$ 在一步更新中**必然被损害**；阈值 $\rho/(1+\rho)$ 在镜像对（$\rho=1$）上为 $1/2$ 且不可改进。

(ii) **镜像对的精确式**：$v_1=-v_0$、$\sigma_1=c\sigma_0$ 时

$$
\langle\nabla J_0,m\rangle_\pi=\sigma_0(\mu_0-\mu_1),\qquad
\langle\nabla J_1,m\rangle_\pi=-c\sigma_0(\mu_0-\mu_1),
$$

故 $\mu_0\ne\mu_1$ 时 $\operatorname{sign}\Delta J_0=-\operatorname{sign}\Delta J_1$：更新**恰好帮助一个 prompt、损害另一个**，被损害者总是任务权重较小者、与 $c$ 无关。

(iii) **无进步带**：总进步 $\langle\nabla J,m\rangle_\pi=\sigma_0(\mu_0-c\mu_1)(\mu_0-\mu_1)$ 在 $\mu_0>c\mu_1$ 或 $\mu_0<\mu_1$ 时为正，在 $\mu_1<\mu_0<c\mu_1$（即 $1<\mu_0/\mu_1<c$）时为负；在后者内同时出现“损害 prompt 1”与“总目标下降”，严格劣于不更新。（$\mu_0<\mu_1$ 时受害的是 prompt 0，见 (ii) 的对称性。）

(iv) **交换率**：当 $\mu_0>c\mu_1$（此时总进步为正且受害的是 prompt 1）时

$$
\frac{\langle\nabla J,m\rangle_\pi}{|\langle\nabla J_1,m\rangle_\pi|}=\frac{\mu_0-c\mu_1}{c}=\frac{\mu_0}{c}-\mu_1\le\frac1c,
$$

故每单位总进步至少以 $c$ 倍的 prompt 1 损害为代价（$c=10$ 时为 $10$ 倍），等号在 $\mu_0\to1,\mu_1\to0$ 取得；若 $\mu_0<\mu_1$，对称地以 $c$ 倍的 prompt 0 损害为代价。

(v) **有限步**：$H$ 步后 $\Delta J_1=-\eta Hc\sigma_0(\mu_0-\mu_1)+O(H\eta^2)$、$\Delta J=\eta H\sigma_0(\mu_0-c\mu_1)(\mu_0-\mu_1)+O(H\eta^2)$；受害速率 $\Theta(1)$，由 8.5t₀ 的 $\sigma_0\ge\sigma_{\min}>0$ 不随 $\delta$ 退化。

**证明**：(i) $\langle\nabla J_q,m\rangle=\sigma_q[\mu_q+\sum_{r\ne q}\mu_r\langle v_q,v_r\rangle]\le\sigma_q[\mu_q-\rho_q\sum_{r\ne q}\mu_r]=\sigma_q[\mu_q-\rho_q(1-\mu_q)]$，后者在 $\mu_q<\rho_q/(1+\rho_q)$ 时 $<0$。(ii)–(v) 代入 $v_1=-v_0$、$\sigma_1=c\sigma_0$：$\nabla J=\mu_0\sigma_0v_0+\mu_1c\sigma_0v_1=\sigma_0(\mu_0-c\mu_1)v_0$、$m=(\mu_0-\mu_1)v_0$，逐项相乘即得；有限步由一阶 Taylor 展开得到。$\square$

**注 8.5an'（与方向平衡的关系；算法含义）** 8.5u/8.5z 给的是“总 drift 何时为零”，本定理给的是“**每个 prompt 何时被损害**”：两者不是同一件事。零 drift 加权（$\mu_0=\mu_1$）是镜像对上唯一无损害的加权，而任何非零 drift 必然损害少数方，且损害速率与总进步同阶。这解释了 GRPO 在冲突 prompt 池上的“跷跷板”现象，并给出可操作的权重约束：若要求 prompt $q$ 不被损害，必须 $\mu_q\ge\rho_q/(1+\rho_q)$；在 $c>1$ 的镜像对上，总进步为正的充要条件是 $\mu_0>c\mu_1$（受害者为权重较小的 prompt 1）或 $\mu_0<\mu_1$（受害者为 prompt 0）。与 PCGrad/MGDA 的“消除梯度冲突”不同，这里的结论是：**共享参数下冲突不可消除，只能选择让谁受害**；镜像对上不存在同时满足“总进步 $>0$”与“无人受害”的配置。

**定理 8.5ao**（clipping 的惰性区与饱和；MDP 归约） 设 batch 的行为策略为 $\pi_{\rm old}$、当前策略 $\pi_\theta$、比值 $\rho_i=\pi_\theta(a_i|x_i)/\pi_{\rm old}(a_i|x_i)$、band $[1-\epsilon,1+\epsilon]$。

(a) **精确性**：若 $\sup_i|\rho_i-1|\le\epsilon$，则逐样本 $\min(\rho_i\hat A_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)\hat A_i)=\rho_i\hat A_i$，clipped 与未 clipped 估计量逐点相等，8.5ai 的全部 drift/预算结论（含常数）原样成立。

(b) **惰性阈值**：若策略在 $m$ 次参数更新内累计变化满足 $\sup|\Delta\log\pi|\le\log(1+\epsilon)$（例如轨迹上 $\|\nabla\log\pi\|\le L$、每步更新量范数 $\le\eta B$ 时 $m\eta LB\le\log(1+\epsilon)$），则 (a) 成立；故 **clipping 在 $m\eta LB\le\log(1+\epsilon)$ 内不改变 $\Theta(\delta^{-p})$ 预算**。

(c) **饱和**：逐样本梯度为零当且仅当 $\hat A_i\ne0$、$\pi_\theta(a_i|x_i)>0$ 且“有利方向已越界”，即 $\{\hat A_i>0,\rho_i>1+\epsilon\}\cup\{\hat A_i<0,\rho_i<1-\epsilon\}$；此时 capped 分支 $(1\pm\epsilon)\hat A_i$ 与 $\theta$ 无关。故越界样本对 drift 的贡献**逐样本、在该样本越界时刻起**恰为零；当 batch 内每个样本都在其有利侧越界时 drift 恰为零（二动作 batch 可显式实现：好动作 $\rho_1>1+\epsilon$、坏动作 $\rho_0<1-\epsilon$）。若 batch 起始即越界（陈旧数据），drift 从一开始即为零、有限步预算变为无穷。**注意**：零 surrogate 梯度 $\ne$ 零 $\nabla J$——这是估计器塌缩，不是收敛。

(d) **MDP 归约**：对有限时域 MDP，$\nabla J_q=\mathbb E[\sum_t\nabla\log\pi(a_t|s_t)\hat A_t]$（$\hat A_t$ 为 return-to-go 减轨迹无关 baseline），$\sigma_q$ 取 8.5l'' 的约定 $\|u_q\|_\pi$（$\pi$-范数下的中心化优势尺度；组内回报标准差只是 bandit 实例，差 $\sqrt{\pi_0\pi_1}$ 因子）。§8.5 的全部定理只通过 $(v_q,\sigma_q,\mu_q)$ 依赖问题，故在 MDP 上逐字成立。镜像构造由“同初始分布、同 horizon、同折扣、同动力学、逐状态奖励 $r_1=-c\,r_0+\beta$”的两个 prompt 实现；$\beta$ 为常数时 $\nabla J_1=-c\nabla J_0$、$\sigma_1=c\sigma_0$（$c>0$），$J_1=-cJ_0+\beta$（仅 $\beta=0$ 时 $J_1=-cJ_0$）。

**证明**：(a) $\rho_i\in[1-\epsilon,1+\epsilon]$ 时 $\operatorname{clip}(\rho_i)=\rho_i$，两支相等。(b) $\rho_i=\exp(\Delta\log\pi)\in[(1+\epsilon)^{-1},1+\epsilon]$，而 $(1+\epsilon)^{-1}-(1-\epsilon)=\epsilon^2/(1+\epsilon)\ge0$，故 $\rho_i\in[1-\epsilon,1+\epsilon]$。(c) 分四类：$(\hat A>0,\rho>1+\epsilon)$ 与 $(\hat A<0,\rho<1-\epsilon)$ 的 min 取 capped 常数分支，对 $\theta$ 的梯度为零；其余两类 min 取 $\rho\hat A$，梯度非零。(d) 策略梯度定理给出 $\nabla J_q$，§8.5 的推导只使用每 prompt 梯度及其范数；$r_1=-cr_0$ 逐状态成立时 $J_1=-cJ_0$、$\nabla J_1=-c\nabla J_0$，奖励标准差按 $|c|$ 缩放。$\square$

**注 8.5ao'（与 PPO clipping 文献的关系）** “clipping 不是信任域”的定性观察已有；本定理给的是**可计算的 epoch 阈值** $m^\star=\log(1+\epsilon)/(\eta LB)$、**饱和的精确刻画**（零梯度区 = 有利方向已越界），并把它们接到 8.5ai 的预算律上：阈值内预算律不变，阈值外每 batch 的有效 drift 冻结。这把 clipping 从“实现细节”变成预算律的**适用条件**，也是首次把 $K>1$、clipping 与 std 归一化预算放进同一框架。

**定理 8.5ap**（无偏设计的唯一性分类） 设方向**互异**、$g_*\in C=\operatorname{conv}\{v_q\}$。无偏设计集

$$
\mathcal{W}(g_*)=\left\{w\in\Delta_K:\ \sum_qw_qv_q=g_*\right\}
$$

是凸多面体；$\mathcal{W}(g_*)$ 为单点当且仅当 $g_*$ 在 $C$ 中的**最小面**的顶点仿射无关（即该面是单纯形）。

(i) $K=2$、$v_0\ne v_1$、$g_*\in(v_0,v_1)$ 时唯一；

(ii) 若 $g_*$ 的最小面含 $d+2$ 个顶点（$d$ 为该面所在仿射空间的维数），则存在无穷多无偏设计，$\sigma$-倾斜设计（8.5ad）只是其中一个。

故 8.5ad 的唯一性在 $K=2$ 上成立，在 $K\ge3$ 的一般池上**只在 $g_*$ 的最小面是单纯形时**成立（若重复方向允许取不同权重，则须按互异几何顶点合并计；$v_0=v_1$、$g_*=v_0$ 时 $\mathcal{W}=\Delta_2$ 非单点）；这与 2601.23135 的 IS-GRPO 讨论相比是更强的分类：无偏性本身不选设计，除非最小面是单纯形。

**证明**：$\mathcal{W}(g_*)$ 是单纯形与仿射集 $\{w:\sum w_qv_q=g_*\}$ 的交，故为多面体。若最小面的顶点 $v_{q_1},\dots,v_{q_m}$ 仿射无关，则 $g_*$ 在该面上的重心坐标唯一，且任何 $w\in\mathcal{W}(g_*)$ 的支撑必含于该面（否则 $g_*$ 属于更小的面），故 $w$ 唯一。反之若顶点仿射相关，则存在非零系数 $\lambda$ 使 $\sum\lambda_qv_q=0$、$\sum\lambda_q=0$；取 $w\in\mathcal{W}(g_*)$ 支撑在该面上，$w\pm t\lambda$ 对充分小的 $t>0$ 仍非负且和为一、均值不变，故不唯一。$\square$

**注 8.5ap'（与 8.5ad/2601.23135 的对比；经典出处）** 最小面/顶点仿射无关的刻画是凸分析的教科书内容（Rockafellar《Convex Analysis》Thm 2.3；Grünbaum《Convex Polytopes》§2；Warren 2003 的重心坐标唯一性），本文只是把它套到 $\mathcal{W}(g_*)$ 上，**不声称数学是新的**；2607.23364 也已在无偏归一化的语境中论证严格不可能性与权衡族。8.5ad 证明了 $\sigma$-倾斜设计在方向独立族上无偏；本定理说明**无偏设计一般不唯一**，唯一性由 $C$ 的几何（最小面是否为单纯形）完全决定。因此“IS-GRPO 的采样是唯一无偏修复”这一说法只在 $K=2$ 或最小面为单纯形时成立；一般池上无偏性不能作为选择设计的依据，必须再引入二阶准则（8.5af 的 MSE 最优或 8.5am 的 minimax）。

**定理 8.5aq**（共振：minimax 最优平滑；$\Theta(\delta^{-p})$ 预算律是小时 $\delta$ 现象） 在 8.5y 的镜像对设定下（平衡混合 $\mu_0=\mu_1=1/2$、population std 核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$、$\sigma_1=c\sigma_0$、$c>1$），记

$$
D(\delta):=\left|\varphi\!\left(\frac{\delta}{\sigma_0}\right)-\varphi\!\left(\frac{\delta}{c\sigma_0}\right)\right|.
$$

(i) **存在性（任意核）**：若 $\varphi$ 在 $[0,\infty)$ 上连续、严格递减、$\varphi(0)>0$、$\varphi(\infty)=0$，则 $D(0^+)=0$、$D(\delta)>0\ (\delta>0)$、$D(\infty)=0$，故 $D$ 在 $(0,\infty)$ 内取得正的最大值 $D^\star=\max_{\delta>0}D(\delta)$，且

$$
\sup_{\delta>0}\|\mathbb E[g](\delta)\|_\pi=\frac12\left(1-\frac1G\right)D^\star>0 .
$$

(ii) **标准核族的闭式**：对 $\varphi_q(x)=1/(1+x^q)$（$q=1$ 加法平滑、$q=2$ 二次平滑，阶数 $p=q$），最优平滑为两个 prompt 尺度的**几何平均**

$$
\delta^\star=\sqrt{\sigma_0\sigma_1}=\sigma_0\sqrt c,
$$

且

$$
D^\star=\frac{c^q-1}{\left(1+c^{q/2}\right)^2}.
$$

对 8.5y 的二次核 $\varphi(x)=(1+x^2)^{-1/2}$，同样的存在性成立，闭式为

$$
\delta^\star=\sigma_0\,c^{1/3}\sqrt{c^{2/3}+1},\qquad
D^\star=\frac{\left(c^{2/3}-1\right)^{3/2}}{\sqrt{c^2-1}},
$$

（同样 $D^\star\to1$，$c\to1$ 时 $\to0$）。

(iii) **共振预算**：在 $\delta=\delta^\star$ 处

$$
\frac{dJ}{dH}=\frac14\left(1-\frac1G\right)(c-1)\,\sigma_0\,D^\star
=\frac14\left(1-\frac1G\right)(c-1)\,\sigma_0\,\frac{c^q-1}{\left(1+c^{q/2}\right)^2},
$$

故把 $J$ 提高 $\Delta$ 的预算为

$$
H(\delta^\star)\le\frac{4\Delta}{(1-1/G)(c-1)\,\sigma_{\min}\,D^\star}
=\frac{4\Delta\,(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\,\sigma_{\min}},
$$

其中 $O(1)_{\delta}$ 表示对 $\delta$ 一致（$\delta\to0$、$\delta\to\infty$ 均不取到）；对 $c$ 不一致（$c\to1$ 时 $\to\infty$、$c\to\infty$ 时 $\to0$）。轨迹上按 8.5aa 的 $\sigma$-条件以 $\sigma_{\min}$ 替换 $\sigma_0$。

(iv) **与小时 $\delta$ 律的关系**：$D(\delta)=\Theta(\delta^p)=\Theta(\delta^q)$（8.5y），故 8.5ai 的 $H=\Theta(\delta^{-p})$ 是**小时 $\delta$ 的渐近律**；对 $\delta$ 取下确界后

$$
\inf_{\delta>0}H(\delta)=H(\delta^\star)=\Theta(1),
$$

即 $\Theta(\delta^{-p})$ 不是算法类（允许调 $\delta$）的下界。$D^\star\to1$（$c\to\infty$，此处取 $\varphi(0)=1$），故异质性越强，共振可恢复的 drift 比例越接近 $1$；$c\to1$ 时 $D^\star\to0$、$H(\delta^\star)\to\infty$（两 prompt 完全同分布时无 drift）。

(v) **对 $\delta$ 的匹配下界（broad class）**：对任意上述核与任意 $\delta>0$，由 $D(\delta)\le D^\star$ 得

$$
\frac{dJ}{dH}=\frac14\left(1-\frac1G\right)(c-1)\sigma_0D(\delta)\le\frac14\left(1-\frac1G\right)(c-1)\sigma_0D^\star,
$$
故 $H(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_0D^\star}$ 对**所有** $\delta$（及所有单调核）成立；结合 (iii)，对 $\delta$ 取下确界的预算为

$$
\inf_{\delta>0}H(\delta)=\frac{4\Delta}{(1-1/G)(c-1)\sigma_0D^\star},
$$
即**上下界在 $\delta$ 上匹配**：最优平滑预算恰为最大 drift 的倒数。这是对“平滑旋钮”的 minimax 结论（不涉及对算法类的下界；该下界只针对本文的 std 归一化镜像对族）。

**证明**：(i) $\delta>0$ 时 $\delta/\sigma_0>\delta/(c\sigma_0)$，$\varphi$ 严格递减给出 $D(\delta)=\varphi(\delta/(c\sigma_0))-\varphi(\delta/\sigma_0)>0$；$D(0^+)=|\varphi(0)-\varphi(0)|=0$、$D(\infty)=0$，由连续性在紧化区间上取到最大值且为正。(ii) 令 $u=\delta/\sigma_0$，则

$$
D=\frac{1}{1+(u/c)^q}-\frac{1}{1+u^q}=\frac{u^q\left(1-c^{-q}\right)}{(1+u^q)\left(1+u^q/c^q\right)} .
$$

令 $v=u^q$、$C=c^q$，则 $D\propto\frac{v}{(1+v)(1+v/C)}$；求导得极值条件 $1-v^2/C=0$，即 $v=\sqrt C=c^{q/2}$，$u=\sqrt c$，$\delta^\star=\sigma_0\sqrt c=\sqrt{\sigma_0\sigma_1}$。代入得 $D^\star=\frac{C-1}{(1+\sqrt C)^2}=\frac{c^q-1}{(1+c^{q/2})^2}$。(iii) 由 8.5aa 的（平衡混合）恒等式 $dJ/dH=\frac14(1-1/G)(c-1)D(\delta)\sigma_0$ 在 $\delta^\star$ 取值并对 $H$ 积分。(iv) 由 (ii)(iii) 直接得到；$c\to\infty$ 时 $D^\star=\frac{1-c^{-q}}{(c^{-q/2}+1)^2}\to1$。(v) 由 $D(\delta)\le D^\star$ 与 (iii) 的恒等式；下界对每个 $\delta$ 成立，取 $\delta=\delta^\star$ 与 (iii) 相等。$\square$

**注 8.5aq'（scope；为什么这不是“调参 trick”）** (i)(ii) 的推导只用到 $\varphi$ 的单调性与镜像对的 $\sigma_1=c\sigma_0$；在镜像对上 drift 始终平行于 $\nabla J$（8.5y 的 $\nabla J_1=-c\nabla J_0$），故改变 $\delta$ 只改变**幅度**、不改变方向，共振点因此可解释为“用平滑把两个 prompt 的权重差调到最大”。对一般池，$\delta$ 同时旋转 drift 方向，故 $\delta^\star$ 必须与 8.5am 的加权联合优化，本文不声称一般池上的 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 仍最优。更基本的 scope：$\delta\to0$ 时 $\varphi\to\varphi(0)=1$，drift 趋于**未平滑 drift** $\sum_q\mu_qv_q$；只有当该未平滑 drift 近零（方向平衡池）时，共振才改变标度律。未平衡池上小 $\delta$ 已给出未平滑 drift（其量级已非零，没有 $\delta^{-p}$ 慢化需要修复），共振不改变标度律；共振的作用是当未平滑 drift 近零时把它抬到 $\Theta(1)$。共振的算法含义是：**在异质 prompt 池上，把 std 平滑设成 $\sqrt{\hat\sigma_0\hat\sigma_1}$（而不是越小越好）可把镜像对的 $O(1/\delta)$、$O(1/\delta^2)$ 预算降为 $O(1)$**；这也解释了为什么“$\varepsilon$ 越小越精确”的经验在方向平衡池上适得其反。

**注 8.5aq-b（经典结构先例）** 带宽/窗口的“内部最优”结构是经典的：Nesterov–Spokoiny 的高斯平滑、Berahas 等的最优有限差分区间、Polyak–Juditsky/Ruppert–Polyak 平均（跟踪偏差与方差的内部最优窗口）、McCandlish 等的 critical batch size（两个效应的比值论证）、以及 Gretton 等（NIPS'12）的最优核带宽（对两个平滑对象的差取内部最大）都属同一形状。**本文不声称这一结构是新的**；检索范围内未发现把 $\varepsilon$ 视为可调尺度、对 std 归一化 GRPO 的镜像对给出 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 与 $D^\star$ 闭式的结果，故本文的贡献限于该实例化与闭式。

**注 8.5aq''（与 8.5ai/8.5am 的关系；两个 minimax）** 8.5ai 是**固定 $\delta$、任意 $|A|$** 的匹配律；8.5am 是**固定 $\delta$、对任务权重 minimax** 的加权；本定理是**对 $\delta$ 取 minimax** 的平滑。三者合起来给出 GRPO 在两个旋钮（平滑尺度、prompt 权重）上的完整最优设计：对 $\delta$ 的最优是几何平均共振，对权重的稳健最优是（antipodal 池上的）零 drift 平衡。注意这两个最优在镜像对上是**相容**的：共振要求 $\sigma$ 尺度匹配、加权要求 $\mu_0=\mu_1$，二者互不冲突，且共振把零 drift 的“不可逃逸”变为以 $O(1)$ 步逃逸。

**定理 8.5ar**（算法级分离：共振调优 vs 固定小时 $\delta$） 在 8.5aq 的平衡镜像对设定下，记目标为把 $J$ 提高 $\Delta$。**参数化约定**：8.5y 的核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$ 对加法平滑即 $w_\delta(\sigma)=1/(\sigma+\delta)$，故 $\delta$ 正是实现中 std 归一化的加性常数 $\varepsilon$；$\delta\to0$ 给出纯 per-prompt std 归一化 $w=1/\sigma$（$\varphi\equiv1$，各 prompt 的 $\varphi$ 相等），$\delta\to\infty$ 给出 $w\approx1/\delta$（均匀权重，drift 同时趋于零）。

(i) **固定小时 $\delta$**：由 8.5y 的 Taylor 展开，存在 $\delta_0>0$ 与常数 $C_{\rm up}>0$ 使 $D(\delta)\le C_{\rm up}\delta^p$（$\delta\le\delta_0$）；在 $\sigma_0$ 固定的口径下（若 $\sigma$ 沿轨迹变动，用 $\sigma_{\max}$ 作保守界）

$$
H_{\rm fix}(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_0\,C_{\rm up}\,\delta^p}\qquad(\delta\le\delta_0),
$$

即 $\delta\to0$ 时 $H_{\rm fix}\to\infty$；默认的 $\delta=\varepsilon_0$（如 $10^{-4}$）给出 $H_{\rm fix}(\varepsilon_0)\ge\Theta(\varepsilon_0^{-p})$。**注意**：$C_{\rm up}$ 是 Taylor 展开的**上界**系数（给出 $H$ 的下界），对一般核与一般 $|A|$ 定义；8.5x/8.5ae 的 $C_G,C'_G$ 是**专门设定**（$|A|=2$、$c=10$、sample std、对应核）下的双侧极限常数。两者不是同一对象，不能把 $C_G$ 直接当作一般情形的 $C_{\rm up}$。

(ii) **共振调优**：取 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$（$\hat\sigma_q$ 为组内经验奖励标准差；population 口径 $\hat\sigma_q=\sigma_q$ 时如下），则

$$
H_{\rm res}\le\frac{4\Delta\,(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\,\sigma_{\min}},
$$

与 $\varepsilon_0$ 无关。

(iii) **分离比**：

$$
\frac{H_{\rm fix}(\varepsilon_0)}{H_{\rm res}}\ge\frac{(c^q-1)\,\sigma_{\min}}{(1+c^{q/2})^2\,\sigma_0\,C_{\rm up}\,\varepsilon_0^p}=\Theta\!\left(\varepsilon_0^{-p}\right),
$$

即同一实例族上，固定小时 $\delta$ 的算法比共振调优慢 $\Theta(\varepsilon_0^{-p})$ 倍。

(iv) **免 pilot 的实现**：$\hat\sigma_q$ 由当前 batch 的组内奖励直接得到，不需要额外采样；若用一维网格 $\{\delta_j\}$ 最大化经验 drift 代理 $\|\sum_q\mu_q\varphi(\delta/\hat\sigma_q)\hat v_q\|_\pi$，则所得 $\hat\delta$ 的**经验代理**不低于网格内任何点（定义即得）。**代理最优 $\ne$ 真 drift 最优**：网格含 $\sqrt{\sigma_0\sigma_1}$ 且 $\hat v_q,\hat\sigma_q$ 无估计误差时与 (ii) 同阶；有误差时由 $D$ 在 $[\delta^\star/2,2\delta^\star]$ 上的 Lipschitz 性，$D(\hat\delta)\ge D^\star-L\varrho$（$\varrho$ 为相对误差上界），故只要 $\varrho$ 小于与 $c$ 无关的常数即仍保持 $O(1)$ 预算。

**证明**：(i) 由 8.5y 的 Taylor 展开上侧 $D\le C_{\rm up}\delta^p$ 与 8.5aq(iii) 的恒等式。(ii) 由 8.5aq(iii)。(iii) 两式相除。(iv) $\hat\sigma_q$ 是 batch 内统计量；网格 argmax 的定义保证其 drift 不低于网格内任何点，包括 $\sqrt{\hat\sigma_0\hat\sigma_1}$（若在网格内）。$\square$

**注 8.5ar'（这是“调参规则”还是“算法”）** (i)–(iii) 给出的是**同一实例族上两个算法的可证明分离**：默认（固定小时 $\delta$）必须付 $\Theta(\delta^{-p})$ 的步数，共振调优付 $O(1)$；这不是把常数改小，而是改变 $\delta$ 的标度律。(iv) 说明调优不需要 pilot、不改变采样分布；但 $\hat\delta$ 与同批奖励相关，会引入 $O(1/G)$ 量级的偏差（与 §8.5 的有限 $G$ 偏差同阶），且镜像对上 drift 方向仍平行于 $\nabla J$（方向不变，只改幅度）。对一般池，$\delta$ 会旋转 drift 方向，故 (iv) 的网格应联合 8.5am 的加权使用；本文的闭式只覆盖镜像对，一般池的联合最优不在本文定理的 scope 内。

**定理 8.5as**（per-prompt 改善的可行性判据；min-norm 加权机制） 设方向 $v_q$ 满足 $\|v_q\|_\pi=1$、$C=\operatorname{conv}\{v_q\}$、$\delta_{\rm hull}=\operatorname{dist}_\pi(0,C)$；混合权重 $\mu\in\Delta$、更新均值 $m=\sum_q\mu_qv_q$、Gram 矩阵 $M_{qr}=\langle v_q,v_r\rangle_\pi$。per-prompt 进步为

$$
P_q(\mu):=\langle\nabla J_q,m\rangle_\pi=\sigma_q\,(M\mu)_q\qquad(\nabla J_q=\sigma_qv_q).
$$

(i) **可行（$0\notin C$）**：令 $m^\star=\Pi_C(0)$、$\mu^\star$ 为 $m^\star$ 的任一凸表示。则对**每个** $q$

$$
\frac{P_q(\mu^\star)}{\sigma_q}=\langle v_q,m^\star\rangle_\pi\ge\|m^\star\|_\pi^2=\delta_{\rm hull}^2>0,
$$

即混合 $\mu^\star$ **严格改善所有 prompt**；总 drift 为 $(1-1/G)m^\star$、范数 $(1-1/G)\delta_{\rm hull}$。

(ii) **不可行（$0\in C$）**：对**任意** $\mu\in\Delta$，存在 $q$ 使 $P_q(\mu)\le0$。若更有 $0\in\operatorname{ri}(C)$，则任何满足 $P_q(\mu)\ge0\ (\forall q)$ 的 $\mu$ 都有 $P_q(\mu)=0\ (\forall q)$——不存在严格改善所有 prompt 的混合。

(iii) **LP 刻画**：max-min 值

$$
t^\star=\max_{\mu\in\Delta}\min_q\frac{P_q(\mu)}{\sigma_q}
$$

等于 LP $\max t$、约束 $M\mu\ge t\mathbf 1$、$\mathbf 1^T\mu=1$、$\mu\ge0$ 的最优值，且 $t^\star>0\iff0\notin C$。

**证明**：(i) 投影变分不等式：对任意 $m\in C$，$\langle m^\star-0,m-m^\star\rangle_\pi\ge0$，即 $\langle m^\star,m\rangle_\pi\ge\|m^\star\|_\pi^2$；取 $m=v_q$ 得 $\langle v_q,m^\star\rangle\ge\delta_{\rm hull}^2$，再乘 $\sigma_q>0$。(ii) 由 $0\in C$ 存在 $\nu\ge0$、$\nu\ne0$、$\sum_q\nu_qv_q=0$，其支撑取为使 $0$ 落在相对内部的面的顶点。则

$$
\sum_q\nu_q\frac{P_q(\mu)}{\sigma_q}=\Bigl\langle\sum_q\nu_qv_q,\,m\Bigr\rangle_\pi=0;
$$

若所有 $P_q(\mu)>0$ 则左端 $>0$，矛盾，故某个 $P_q(\mu)\le0$。若 $0\in\operatorname{ri}(C)$ 则可取 $\nu_q>0$ 对所有 $q$，此时若所有 $P_q(\mu)\ge0$，左端为 $0$ 迫使每项为 $0$。(iii) 由 (i)(ii)：LP 值 $t^\star>0$ 等价于存在 $\mu$ 使 $M\mu>0$，即 (i) 的可行情形；否则由 (ii) 不可能。$\square$

**注 8.5as'（算法含义；先例；与 8.5ah/8.5am 的关系）** **判据本身的先例（详尽）**：$0\in\operatorname{conv}\{g_i\}$ 与"无公共下降方向"的等价是 MGDA/Pareto 平稳性的经典结论（Désidéri 2012, Thm 2.2；Wolfe 1976 的 min-norm 判据；Fliege–Svaiter 2000 Lemma 2.4；Sener–Koltun 2018）；不可行侧即 Gordan 1873/Stiemke 1915 的二择一（$0\in\operatorname{conv}\iff\exists\nu\ge0,\sum\nu_qv_q=0\iff\nexists d:V^Td>0$）；max-min 形式与 CAGrad 的 primal（Liu et al. NeurIPS'21, Eq. 7）及 Tchebycheff 标量化（Mao et al. ACL'20）同源；Nash-MTL（Navon et al. ICML'22）已用 $Gw=1/w>0$ 给出严格逐任务改善；GAPO（Li et al. ACL'25, Thm 3.2）已在策略梯度上给出逐目标严格改善。**本文不声称该等价或 max-min 形式是新的**。GRPO-specific 的内容是：(a) 把"任务"换成 prompt 混合、方向取 $v_q=u_q/\sigma_q$；(b) 给出可行侧的显式 min-norm 混合与定量下界 $P_q\ge\sigma_q\delta_{\rm hull}^2$；(c) 把它接到 8.5aj 的有限步预算（总 drift $=\delta_{\rm hull}$）与 8.5at 的宽类下界上，形成"无受害 + 有限预算 $\iff\delta_{\rm hull}>0$"的字典。 (i) 的机制是：用 $0$ 到方向凸包的最小范数点 $\mu^\star$ 作为 prompt 混合，可**同时**保证每个 prompt 的进步为正与总 drift 为 $\delta_{\rm hull}$（因而由 8.5aj 得 $O(1)$ 预算）。$\mu^\star$ 由一个 QP（投影到凸包）给出，不需要 pilot；$\delta_{\rm hull}>0$ 是可行性判据，与平滑 $\delta$、核形状、$|A|$ 都无关。(iii) 的 LP 给出**最优**的 max-min 加权（min-norm 加权只保证 $\delta_{\rm hull}^2$ 的下界，未必是 max-min 最优：细锥池上集中于单个 prompt 的混合可给出更大的 min 进步）。与 8.5ah（对更新做最小范数修复）和 8.5am（对任务分布 minimax）不同，本定理是对**混合权重本身**的可行性刻画，并且是 iff。

**定理 8.5at**（宽类不可能性下界：正则单纯形池；任意 $\delta$、任意核） 设 pool 是正则单纯形的顶点 $v_1,\dots,v_K$（两两内积为 $-1/(K-1)$、中心在 $0$，$2\le K\le d+1$；$K=3$ 即平面 $120^\circ$ 三方向），所有 prompt 的 $\sigma_q=\sigma$ 相同，核满足 $\varphi\ge0$（population std、任意平滑 $\delta>0$）。则：

(i) 对**任意**混合 $\mu\in\Delta$，$\min_qP_q(\mu)\le0$；均匀混合 $\mu_q=1/K$ 给出 $P_q=0\ (\forall q)$、$\mathbb E[g]=0$ **精确成立**，对**每个** $\delta>0$ 与每个上述核都成立。

(ii) 因此对该 pool 类、对每个 $\delta$ 与每个核，都不存在严格改善所有 prompt 的混合；均匀混合处的有限步预算为**无穷**。

(iii) 反之，任何满足 $0\notin C$ 的 pool 由 8.5as(i) 存在混合使 $P_q\ge\sigma_{\min}\delta_{\rm hull}^2>0\ (\forall q)$，且总 drift $\ge(1-1/G)\delta_{\rm hull}$（8.5aj），预算 $O(1)$ 且对 $\delta$ 一致。故"能否保证无受害 + 有限预算"的判据恰为 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$、核、$|A|$ 无关。

**证明**：(i) $M$ 的行和为 $1+(K-1)\cdot(-1/(K-1))=0$，即 $M\mathbf 1=0$。于是对任意 $\mu$，$\sum_q(M\mu)_q=\mathbf 1^TM\mu=(M\mathbf 1)^T\mu=0$，故 $\min_q(M\mu)_q\le0$，即 $\min_qP_q(\mu)\le0$。均匀混合时 $M\mu=(1/K)M\mathbf 1=0$，所有 $P_q=0$；平滑后 $\mathbb E[g]=(1-1/G)\sum_q\mu_q\varphi(\delta/\sigma)v_q=(1-1/G)\varphi(\delta/\sigma)\sum_q\mu_qv_q=0$，对任意 $\delta$ 与 $\varphi$ 成立。(ii) 由 (i)。(iii) 由 8.5as(i) 与 8.5aj。$\square$

**注 8.5at'（为什么这是宽类下界而非 one-hot/mirror 特例；经典成分）** $M\mathbf 1=0$ 就是"顶点重心在原点"的 Gram 行和恒等式（Rockafellar 的凸分析标准事实），"任意混合都损害某人"是 8.5as(ii) 的直接推论；故本定理应定位为**推论级**的宽类陈述（$\delta$ 与核一致这一点在检索范围内未见先例），而不是新的下界技术。见证 pool 是**正则单纯形**（$K=3$ 的 $120^\circ$ 三方向、$K=4$ 的正四面体方向等），方向两两夹角相同、中心在原点；它与 8.5z 的 one-hot 二值族（正张成）和镜像对（$K=2$、等 $\sigma$）都不同，且不可能性对 $\delta$ 与核**一致**（因为 $M\mathbf 1=0$ 与 $\varphi$ 无关）。这把"零 drift 是构造巧合"升级为"一整类自然 pool 上的精确零 drift"：只要方向的重心在原点且 $\sigma$ 相同，任何平滑都无法产生 drift。(iii) 给出匹配的可行性侧，故判据是 iff，而不是单侧下界。**scope**：$\sigma_q$ 不同或方向不正则时，$M\mathbf 1\ne0$，drift 一般非零（8.5aq 的共振即利用 $\sigma$ 差异）；本定理不排除这些情形。

**引理 8.5t₀**（两个平滑核的统一 bracketing） 设 $u\ge1$、$s>0$、$\delta>0$，定义
$$
E_u^{\rm add}(s)=s-\frac{u s^2}{us+\delta},\qquad
E_u^{\rm quad}(s)=s-\frac{u s^2}{\sqrt{u^2s^2+\delta^2}}.
$$
则
$$
0<E_u^{\rm add}(s)<\frac{\delta}{u},\qquad
0<E_u^{\rm quad}(s)\le\frac{\delta}{2u}.
$$
**证明**：$E_u^{\rm add}(s)=\delta s/(us+\delta)<\delta/u$。对二次核令 $v=us$，则 $E_u^{\rm quad}(s)=E_1^{\rm quad}(v)/u$，且
$$
E_1^{\rm quad}(v)=v-\frac{v^2}{\sqrt{v^2+\delta^2}}
=\frac{v\delta^2}{\sqrt{v^2+\delta^2}\bigl(\sqrt{v^2+\delta^2}+v\bigr)}
\le\frac{v\delta^2}{\delta\cdot 2v}=\frac{\delta}{2},
$$
其中用了 $\sqrt{v^2+\delta^2}\ge\delta$ 与 $\sqrt{v^2+\delta^2}\ge v$。$\square$

**定理 8.5t**（不平衡混合逃逸 $1/\delta$ 慢化；加法平滑） 在 8.5c 的两 action 镜像对、加法平滑、耦合样本 std、$G\ge2$ 下，设 $\mu_1>\mu_0$（难 prompt 被过采样），$A=\mu_1-\mu_0>0$，$s_{\min}=\sqrt{G-1}/G$、$P_{\min}(G)=1-4^{-G}-(3/4)^G$。定义
$$
\delta_0(A):=\frac{A\,s_{\min}}{2\max(\mu_0,\mu_1/c)}.
$$
则对任意 $0<\delta\le\delta_0(A)$，
$$
\left|\mathbb E[g]\right|\ge\frac{A}{2}P_{\min}(G)s_{\min},
$$
故把 gap 降低 $\Delta$ 的预算满足
$$
H\le\frac{64\Delta}{27\,A\,P_{\min}(G)\,s_{\min}}=O(1),
$$
**与 $\delta$ 无关**。

**证明**：由引理 8.5t₀，$s^2/(s+\delta)=s-E_1^{\rm add}(s)$、$cs^2/(cs+\delta)=s-E_c^{\rm add}(s)$，故
$$
g=-As+\mu_1E_c^{\rm add}(s)-\mu_0E_1^{\rm add}(s)
\in\left(-As-\mu_0\delta,\;-As+\frac{\mu_1\delta}{c}\right).
$$
由 $\delta\le\delta_0(A)$ 得 $\mu_0\delta\le As/2$ 与 $\mu_1\delta/c\le As/2$，故 $g\in(-3As/2,-As/2)$，即 $|g|\ge As/2$。$s=0$ 的退化群组 $g=0$，非退化概率 $\ge P_{\min}(G)$，故 $\mathbb E[|g|]\ge(A/2)P_{\min}(G)s_{\min}$。gap 每步至少降低 $4.5\eta(3/16)\mathbb E|g|$，求和得 $H\le\Delta/((27/32)(A/2)P_{\min}s_{\min})=64\Delta/(27AP_{\min}s_{\min})$。$\square$

**注 8.5t''（scope 与正确的不变量）** 8.5t/8.5t' 只覆盖 $\mu_1>\mu_0$ 一侧；$\mu_0>\mu_1$ 时 drift 反号，有限步结论应换成反学习版本，不在本定理范围。更重要的是，**平衡混合不是 $1/\delta$ 慢化的正确不变量**：定理 8.5u 将证明，对两个动作零 drift 的精确条件是**符号权重平衡** $W_+=W_-$；它对 $K=2$ 平衡混合自动成立，但对 $K\ge3$ 既不必要也不充分。

**定理 8.5t'**（二次平滑的不平衡类比；完整常数） 在定理 8.5t 的设定中改用二次平滑 $w=1/\sqrt{s_X^2+\delta^2}$，沿用同一个 $\delta_0(A)$。则对任意 $0<\delta\le\delta_0(A)$，
$$
\left|\mathbb E[g]\right|\ge\frac{3A}{4}P_{\min}(G)s_{\min},
\qquad
H\le\frac{128\Delta}{81\,A\,P_{\min}(G)\,s_{\min}}=O(1).
$$
**证明**：由引理 8.5t₀，$s^2/\sqrt{s^2+\delta^2}=s-E_1^{\rm quad}(s)$、$cs^2/\sqrt{c^2s^2+\delta^2}=s-E_c^{\rm quad}(s)$，故
$$
g\in\left(-As-\frac{\mu_0\delta}{2},\;-As+\frac{\mu_1\delta}{2c}\right)
\subset\left(-\frac54As,-\frac34As\right),
$$
最后一步用 $\mu_0\delta/2\le As/4$ 与 $\mu_1\delta/(2c)\le As/4$。故 $|g|\ge3As/4$。其余步骤同 8.5t，得 $H\le\Delta/((27/32)(3A/4)P_{\min}s_{\min})=128\Delta/(81AP_{\min}s_{\min})$。$\square$

**定理 8.5u**（$|A|=2$ 的精确权重不平衡律；任意 $K$） 设动作集只有两个动作，所有 prompt 共享策略 $\pi=(\pi_0,\pi_1)$，混合权重 $\mu_q>0$、$\sum_q\mu_q=1$（平衡与否不限），per-prompt 权重取**未平滑的 population/oracle std** $w_q=1/\sigma_q$，其中 $\sigma_q=\mathrm{sd}_\pi(r_q)=\sqrt{\pi_0\pi_1}\,|r_q(a_0)-r_q(a_1)|$。由 8.5n，$\mathbb E[g_q]=(1-1/G)w_q\nabla J_q$。设无并列 reward，记
$$
W_+=\sum_{q:\,r_q(a_0)>r_q(a_1)}\mu_q,\qquad W_-=1-W_+,\qquad \alpha=|W_+-W_-|.
$$
则对任意 $K\ge2$、任意 reward 大小、任意策略，
$$
\mathbb E[g]=\left(1-\frac1G\right)\sqrt{\pi_0\pi_1}\,(W_+-W_-)\,(1,-1),
$$
其中 $(1,-1)$ 是 $\pi$-范数下的单位方向（$\|(1,-1)\|_\pi=1$）；因子 $\sqrt{\pi_0\pi_1}$ 来自 $\|\nabla J_q\|_\pi=\sqrt{\pi_0\pi_1}\,\sigma_q$（方差 std 与 $\pi$-范数尺度相差 $\sqrt{\pi_0\pi_1}$）。因此：

(i) **精确零 drift 集**：$\mathbb E[g]=0\iff W_+=W_-$。这是权重单纯形里的一个超平面，与 $K$、reward 大小、策略都无关；在该超平面上 $\mathbb E[g]\equiv0$（期望意义下完全不前进，单条路径仍有零均值噪声）。

(ii) **logit 预算**：令 $\theta=\operatorname{logit}(p)$。由 $\dot p=p(1-p)(\dot\theta_0-\dot\theta_1)$ 与 $\dot\theta_0-\dot\theta_1=2(1-1/G)\sqrt{\pi_0\pi_1}(W_+-W_-)$，对**方差 std** 归一化有
$$
H=\frac{1}{2(1-1/G)\alpha}\int_{\theta_0}^{\theta_{\rm target}}\frac{d\theta}{\sqrt{\pi_0(\theta)\pi_1(\theta)}} ;
$$
在轨迹段 $\pi_0\pi_1\ge\pi_{\min}(1-\pi_{\min})$ 上给出双边界，特别地 $H\le\Delta\theta/(2(1-1/G)\alpha\sqrt{\pi_{\min}(1-\pi_{\min})})$。对 **$\pi$-范数归一化** $w_q=1/\|u_q\|_\pi$（8.5l 的记法），因子 $\sqrt{\pi_0\pi_1}$ 恰为 $1$，drift 为常数，预算精确为 $H=\Delta\theta/(2(1-1/G)\alpha)$，没有任何不等式损失。两种归一化的零 drift 集相同。

(iii) **与“平衡混合”的关系**：$K=2$ 平衡混合（$\mu_0=\mu_1=1/2$、符号相反）是 $\alpha=0$ 的特例；但对 $K\ge3$，平衡混合既不充分也不必要。反例：$\mu=(1/2,1/4,1/4)$ 与符号 $(+,-,-)$ 是不平衡混合，却有 $W_+=W_-=1/2$（$\alpha=0$，零 drift）；$\mu=(1/3,1/3,1/3)$ 与符号 $(+,+,-)$ 是平衡混合，却有 $\alpha=1/3$（非零 drift）。所以 $1/\delta$ 慢化的正确不变量是符号权重平衡 $W_+=W_-$，不是 $\mu_0=\mu_1$。

**证明**：$|A|=2$ 时 $\Pi r_q=\pi_0\pi_1(r_q(a_0)-r_q(a_1))(1,-1)$，故 $\sigma_q=\mathrm{sd}_\pi(r_q)=\sqrt{\pi_0\pi_1}|r_q(a_0)-r_q(a_1)|$，而
$$
\frac{\nabla J_q}{\sigma_q}=\frac{\Pi r_q}{\sigma_q}
=\sqrt{\pi_0\pi_1}\,\operatorname{sgn}(r_q(a_0)-r_q(a_1))\,(1,-1).
$$
按 8.5n，$\mathbb E[g_q]=(1-1/G)\nabla J_q/\sigma_q$；按 $\mu_q$ 加权求和即得 drift 公式。(ii) 由链式法则与 $\dot\theta_0-\dot\theta_1=2(1-1/G)\sqrt{\pi_0\pi_1}(W_+-W_-)$ 直接得到。$\square$

**注 8.5u''（两种归一化的换算、logit 参数化与 pilot std 的 scope）** **参数化口径**：本节 8.5u 的 $\mathbb E[g]$ 是两个自由 logit 的向量，$\dot\theta_0-\dot\theta_1=2(1-1/G)\sqrt{\pi_0\pi_1}(W_+-W_-)$；而 8.9/8.5c/8.5x 的 $\mathbb E[g]$ 是 $\theta$-差坐标下的标量，满足 $\Delta p=\eta p(1-p)\mathbb E[g]$。二者换算是 $g_{\rm scalar}=(\mathbb E[g])_0-(\mathbb E[g])_1$，即因子 $2$。因此 8.5u 的 logit 预算常数与 8.5c/8.5x 的预算常数属于不同参数化，跨定理比较时须乘 $2$。**归一化换算**：若改用 $\pi$-范数归一化 $w_q=1/\|u_q\|_\pi$（8.5l 的记法），则因子 $\sqrt{\pi_0\pi_1}$ 变为 $1$，零 drift 集与 (iii) 完全不变；两种归一化只差 $\pi$ 的常数。若用**独立 pilot std** $\hat\sigma_q$，则 $\mathbb E[1/\hat\sigma_q]=c_q/\sigma_q$ 且 $c_q$ 随 $q$ 变，drift 为 $(1-1/G)\sqrt{\pi_0\pi_1}\sum_q\mu_qc_q\operatorname{sgn}_q(1,-1)$，精确零 drift 条件变为 $\sum_+\mu_qc_q=\sum_-\mu_qc_q$，不再是 $W_+=W_-$：定理 8.5u 的**精确**律只对 population/oracle std 成立；对 pilot std，8.5k 的定性抵消结论（平衡混合、镜像对）仍成立。

**定理 8.5w**（任意 per-prompt 归一化的零 drift 分布；真/伪稳定点判据） 设 $|A|=2$、共享策略、无并列 reward，pool 中同时存在 $r_q(a_0)>r_q(a_1)$ 与 $r_q(a_0)<r_q(a_1)$ 的 prompt。设 per-prompt 权重 $w_q>0$（population/oracle/pilot std、sample std 及其任意平滑、global std、hybrid 都算），记单 prompt 的 drift 幅度为 $\psi_q>0$：
$$
\mathbb E[g]=\Bigl(\sum_{q\in+}\mu_q\psi_q-\sum_{q\in-}\mu_q\psi_q\Bigr)(1,-1),
$$
其中确定性权重时 $\psi_q=(1-1/G)\sqrt{\pi_0\pi_1}\,\sigma_qw_q$；sample std 时 $\psi_q>0$ 为单 prompt 的 drift 幅度（由路径wise 奇性；耦合加法情形由 8.5b 给出 $\psi_q=\mathbb E[s_X^2/(s_X+\delta)]>0$，无 $1-1/G$ 因子，见注 8.5b'）。则有：

(i) **任意权重都有零 drift 分布**：对任意 $\psi_q>0$，存在 $\mu_q>0$、$\sum_q\mu_q=1$ 使 $\mathbb E[g]=0$ 精确成立。$K=2$ 时显式 $\mu=(\psi_1,\psi_0)/(\psi_0+\psi_1)$；一般 $K$ 时取任意 $s_+\in I_+$、$s_-\in I_-$（$I_\pm$ 为该侧 $\psi$ 值的凸包；单点侧只能取该点，多点侧取开区间内的任意点），令侧质量 $t_\pm=s_\mp/(s_++s_-)$，再在每侧用正权重实现平均 $s_\pm$。

(ii) **真 vs 伪稳定点**：$K=2$ 时（公因子在 $\mu$ 中约去），零 drift 点的梯度为
$$
\nabla J=\sqrt{\pi_0\pi_1}\,\frac{\sigma_0\sigma_1(w_1-w_0)}{\sigma_0w_0+\sigma_1w_1}\,(1,-1),
$$
故零 drift 是**伪**稳定点（$\nabla J\ne0$）当且仅当 $w_0\ne w_1$。特别地：

- **per-prompt std** $w_q=1/\sigma_q$：$w_0\ne w_1$（只要 $\sigma_0\ne\sigma_1$），零 drift 点 $\mu=(1/2,1/2)$ 处 $\nabla J=\tfrac12\sqrt{\pi_0\pi_1}(\sigma_0-\sigma_1)(1,-1)\ne0$，是伪稳定点；对任意 $K$，$\psi_q$ 与 $q$ 无关使零 drift 条件为 $W_+=W_-=1/2$。
- **global std** $w_q\equiv w$：$\mathbb E[g]=(1-1/G)w\nabla J$，故零 drift $\iff\nabla J=0$——**真**稳定点（对所有 $\mu$）。
- **hybrid** $w_q=\lambda/\sigma_q+(1-\lambda)/s_{\rm glob}$，$\lambda>0$：$w_q$ 随 $q$ 变，故伪稳定点仍存在；hybrid 消除的只是**平衡镜像对**这个特例。

(iii) **平滑不消除零 drift**：sample std 的 $\psi_q$ 依赖 $\delta$，但 (i) 对每个 $\delta$ 都给出零 drift 的 $\mu$（只随 $\delta$ 移动）。因此平滑把精确零 drift 变成 $O(\delta)$ 的“慢”而不是“无”；这与 8.3 的缺陷律一致。

**证明**：(i) 只需 $\sum_+\mu_q\psi_q=\sum_-\mu_q\psi_q$。取侧质量 $t_\pm$ 与侧内平均 $s_\pm$，条件为 $t_+s_+=t_-s_-$ 且 $t_++t_-=1$，解得 $t_+=s_-/(s_++s_-)\in(0,1)$，故对任意正 $\psi$ 都有解。(ii) 代入 $K=2$ 的 $\mu$：$\mu_0\psi_0=\mu_1\psi_1=\psi_0\psi_1/(\psi_0+\psi_1)$，drift 为零；$\nabla J=\sqrt{\pi_0\pi_1}(\mu_0\sigma_0-\mu_1\sigma_1)(1,-1)$，用 $\psi_q\propto\sigma_qw_q$ 约去公因子即得显示式。(iii) 由 (i) 逐 $\delta$ 应用。$\square$

**注 8.5w'（对“修复”的重新定位）** 定理 (i) 说明：**没有任何逐 prompt 正权重能在所有 prompt 分布上保证正 drift**——对任意 pool 与任意 $\delta$，总能选出一个使 drift 精确为零的混合分布。真正的区别在 (ii)：global std 的零 drift 恰是 $\nabla J=0$（真稳定点，算法本就该停），per-prompt 归一化的零 drift 出现在 $\nabla J\ne0$ 处（伪稳定点）。因此 global std 是**真修复**：它把 drift 变成 $\nabla J$ 的正标量倍，从而把零集与最优点重合；hybrid/重加权只打破平衡镜像对，不改变“$w_q$ 随 $q$ 变 $\Rightarrow$ 伪稳定点存在”这一事实。要彻底消除伪稳定点，必须让有效权重与 prompt 无关，或引入跨 prompt 的耦合项（不是本文范围）。

**定理 8.5z**（二值 reward 的方向平衡抵消；任意 $|A|\ge2$，不需要平衡混合） 设 $K=|A|$，第 $q$ 个 prompt 对动作 $q$ 给 **one-hot 二值 reward** $r_q=e_q\in\{0,1\}^{|A|}$（尺度相同），所有 prompt 共享策略 $\pi$，且 $\sigma_q=\|\Pi e_q\|_\pi$ 互异（等价地 $\mu\propto\sigma$ 非均匀），per-prompt 权重为 population std $w_q=1/\sigma_q$，混合权重不要求平衡。定义
$$
\mu_q=\frac{\sigma_q}{\sum_j\sigma_j},\qquad \sigma_q=\|\Pi e_q\|_\pi=\pi_q\sqrt{\pi_q(1-\pi_q)^2+\sum_{a\ne q}\pi_a^3}.
$$
则
$$
\mathbb E[g]=0\quad\text{精确成立},\qquad
\nabla J=\sum_q\mu_q\pi_q(e_q-\pi)\ne0 .
$$
对 $\pi=(0.5,0.3,0.2)$：$\sigma=(0.2,0.1587,0.1058)$、$\mu=(0.4305,0.3417,0.2278)$、$\nabla J=(0.0336,-0.0065,-0.0271)$（按本文 $\nabla J=\sum_q\mu_q\Pi r_q$ 的约定）。

更一般地，population std 的 pooled drift 精确为
$$
\mathbb E[g]=\left(1-\frac1G\right)\sum_q\mu_q\frac{u_q}{\sigma_q},\qquad u_q=\Pi r_q,
$$
即 **$\pi$-范数单位方向 $u_q/\sigma_q$ 的凸组合**（$\|u_q/\sigma_q\|_\pi=1$）。因此 $\mathbb E[g]=0$ 当且仅当混合权重使这些方向的凸组合为零——**方向平衡**。镜像对（$|A|=2$，两个相反方向）是退化情形；one-hot 二值族（$K=|A|$ 个方向）是标准 RLVR 的情形，且 $\mu\propto\sigma_q$ 给出显式的零 drift 分布。

**证明**：$\nabla J_q=\Pi e_q=\pi_q(e_q-\pi)$，$\sigma_q=\pi_q\|e_q-\pi\|_\pi$（其中 $\|e_q-\pi\|_\pi^2=\pi_q(1-\pi_q)^2+\sum_{a\ne q}\pi_a^3$）。由 population std 的 per-prompt drift 恒等式，$\mathbb E[g]=(1-1/G)\sum_q\mu_qu_q/\sigma_q$。取 $\mu_q\propto\sigma_q$，则 $\mu_q/\sigma_q$ 为常数，故
$$
\sum_q\mu_q\frac{u_q}{\sigma_q}\propto\sum_qu_q=\sum_q\pi_q(e_q-\pi)=\pi-\pi=0 .
$$
$\nabla J=\sum_q\mu_q\pi_q(e_q-\pi)$；比较第 $q$ 个分量得它为零当且仅当 $\mu_q\pi_q=\pi_q\sum_j\mu_j\pi_j$ 对所有 $q$ 成立，即所有 $\mu_q$ 相等。$\mu\propto\sigma_q$ 非均匀（$\sigma_q$ 互异），故 $\nabla J\ne0$。$\square$

**注 8.5z'（意义：零 drift 集是方向平衡，不是镜像/非二值特例）** 8.5u 的 $W_+=W_-$ 是 $|A|=2$ 时“两个相反单位方向的凸组合为零”的特例；8.5z 把它推广到**标准 RLVR 的二值 reward** 与任意 $|A|$，且不需要平衡混合、不需要镜像对、不需要非二值 reward。这把原先“二值 reward 下非平凡精确抵消不直接适用”的自我限制删除：**归一化把更新变成单位方向的凸组合，凸组合可以为零而真实梯度不为零**。对 $|A|\ge3$，方向平衡并非对所有 pool 都成立（需要 $0\in\operatorname{conv}\{u_q/\sigma_q\}$），但 one-hot 族给出显式构造；这与 8.5u' 的 margin 下界互补：$0\notin\operatorname{conv}$ 时 drift 有正下界，$0\in\operatorname{conv}$ 时存在致零混合。

**定理 8.5aa**（任意 $|A|\ge2$ 的有限步预算；去掉两动作假设） 设 $|A|\ge2$、共享策略、平衡混合、镜像对 $r_1=A-c\,r_0$（$c>1$），population std 核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$ 满足 8.5y 的阶数条件（阶 $p$、$\varphi^{(p)}(0)<0$）。设 ODE 轨迹上 $\sigma_0(\theta)=\|\Pi r_0(\theta)\|_\pi\in[\sigma_{\min},\sigma_{\max}]$。则对任意 $\eta\in(0,1)$，只要 $\delta\le\varepsilon(\eta)\sigma_{\min}$ 使 Taylor 余项 $\le\eta$ 倍首项，把 $J$ 提高 $\Delta$ 的总预算就满足
$$
H\le\frac{4\Delta\,\sigma_{\min}^{\,p-1}}{(1-1/G)(c-1)\,c_p(\eta)\,\delta^p},\qquad
c_p(\eta)=(1-\eta)\frac{|\varphi^{(p)}(0)|\,(1-c^{-p})}{p!},
$$
即 $H=O(\delta^{-p})$；$\eta\to0$ 时 $c_p(\eta)$ 趋于渐近紧值 $|\varphi^{(p)}(0)|(1-c^{-p})/p!$，故上界没有固定的 2 倍余量。对加法核 $p=1$ 有 $H\le4c\Delta/((1-1/G)(c-1)^2(1-\eta)\delta)$，与 $\sigma_{\min}$ 无关（$\eta=1/2$ 时即 $8c\Delta/((1-1/G)(c-1)^2\delta)$）。

**证明**：由 8.5y，$\mathbb E[g]=\frac12(1-\frac1G)[\mathrm{bracket}]\nabla J_0/\sigma_0$、$\nabla J=\frac12(1-c)\nabla J_0$，故
$$
\frac{dJ}{dH}=\langle\nabla J,\mathbb E[g]\rangle
=\frac14\left(1-\frac1G\right)(c-1)|\mathrm{bracket}|\,\sigma_0
\ge\frac14\left(1-\frac1G\right)(c-1)c_p\delta^p\sigma_0^{1-p}
\ge\frac14\left(1-\frac1G\right)(c-1)c_p\delta^p\sigma_{\min}^{1-p},
$$
其中 $|\mathrm{bracket}|\ge c_p(\eta)(\delta/\sigma_0)^p$（Taylor 余项 $\le\eta$ 倍首项），且 $p\ge1$ 时 $\sigma_0^{1-p}\ge\sigma_{\min}^{1-p}$。积分得 $H\le4\Delta\sigma_{\min}^{p-1}/((1-1/G)(c-1)c_p(\eta)\delta^p)$。$\square$

**注 8.5aa'（与 8.5y/8.5c 的关系）** 8.5y 只给 drift 的 $\Theta(\delta^p)$；本定理把它转成**任意 $|A|$** 的有限步预算，去掉 8.5c 的两动作假设。代价是显式的轨迹条件 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$：$|A|=2$ 时它在 $p\in[0.4,0.5]$ 上自动满足（$\sigma_0=\sqrt{p(1-p)}$）；$|A|\ge3$ 时它要求轨迹不趋近 $\sigma_0=0$ 的边界（reward 在 $\pi$ 下趋于确定）。这不是纯技术条件：$\sigma_0\to0$ 时 $\nabla J_0\to0$，镜像对本身退化。

**定理 8.5ab**（可达三元组上变化的权重都可被致零；常数权重是 minimax 最优） 在 one-hot 二值族（$K=|A|\ge3$、$r_q=e_q$、population std、$\pi$ 为 interior 且非均匀，即 $\pi_q>0$ 且不全相等）上，令 $w:(0,\infty)\to(0,\infty)$ 为**完整的**逐 prompt 权重（$w_q=w(\sigma_q)$；$w(\sigma)=1/\sigma$ 是 per-prompt std，$w\equiv\kappa$ 是 global std），记可达三元组 $T_\pi=\{\sigma_q(\pi)\}_{q=1}^K$，并定义**保证对齐率**
$$
g(w):=\inf_{\pi,\mu:\,\nabla J\ne0}\frac{\langle\nabla J,\mathbb E[g]\rangle}{\|\nabla J\|^2},
\qquad
\mathbb E[g]=\left(1-\frac1G\right)\sum_q\mu_qw(\sigma_q)u_q,\quad
\nabla J=\sum_q\mu_qu_q .
$$
则：
(i) **逐 $\pi$ 二分**：对每个 $\pi$，若 $w$ 在 $T_\pi$ 上不全相等，则取 $\mu_q\propto1/w(\sigma_q)$ 得 $\mathbb E[g]=0$ 而 $\nabla J\ne0$；若 $w$ 在 $T_\pi$ 上为常数 $c_\pi$，则对**所有** $\mu$ 有 $\mathbb E[g]=(1-1/G)c_\pi\nabla J$；
(ii) 因此
$$
g(w)>0\iff w\text{ 在每个可达三元组 }T_\pi\text{ 上为常数}\ \text{且}\ \inf_\pi c_\pi>0,
$$
且此时 $g(w)=\inf_\pi(1-1/G)c_\pi$。若 $w$ 在可达集上有正下界（本文的核 $1/\sigma$、$1/(\sigma+\delta)$ 满足），第二个条件自动成立；否则可能出现 $c_\pi\to0$、$g=0$ 的边界情形。(iii) **充分条件**：若 $w$ 在可达集 $R=\bigcup_\pi T_\pi$ 上为常数 $\kappa$，则 $g=(1-1/G)\kappa>0$，故 global std（常数权重）是 minimax 最优的；per-prompt std（$1/\sigma$ 在某个 $T_\pi$ 上取不同值）不满足 (ii)。由于 $g$ 对 $w$ 正齐次（$\sup_wg=\infty$），“minimax 最优”应理解为 (ii) 的**正性分类**，而不是某个有限极大值。

**证明**：(i) 若 $w$ 在 $T_\pi$ 上不全相等，取 $\mu_q\propto1/w(\sigma_q)$，则 $\sum_q\mu_qw(\sigma_q)u_q\propto\sum_qu_q=\sum_q\pi_q(e_q-\pi)=0$；$\nabla J=\sum_q\mu_q\pi_q(e_q-\pi)$ 的第 $q$ 个分量为 $\pi_q(\mu_q-\sum_j\mu_j\pi_j)$，故 $\nabla J=0$ 当且仅当 $\mu$ 均匀，而 $\mu\propto1/w$ 非均匀（$w(\sigma_q)$ 不全相等）。若 $w$ 在 $T_\pi$ 上为常数 $c_\pi$，则 $w(\sigma_q)=c_\pi$ 对所有 $q$，故 $\mathbb E[g]=(1-1/G)c_\pi\nabla J$。(ii) 由 (i) 逐 $\pi$ 取交：$g>0$ 要求每个 $\pi$ 都不出现第一个分支，即 $w$ 在每个 $T_\pi$ 上为常数；并且 $\inf_\pi c_\pi>0$（否则 $\mathbb E[g]=(1-1/G)c_\pi\nabla J$ 的系数可任意小，$g=0$）。(iii) $R$ 上常数蕴含每个 $T_\pi$ 上常数。$\square$

**注 8.5ab'（与“在 $R$ 上常数”的关系）** “在 $R$ 上常数”是 (ii) 的充分条件；二者是否等价取决于可达三元组是否把 $R$ 连通（若 $T_\pi$ 随 $\pi$ 连续变化且彼此相交，则等价）。本文只使用充分方向 (iii)，并把分类 (ii) 作为精确刻画——这样不需要额外的连通性假设。

**定理 8.5ac**（prompt-dependent policy：跨 prompt 抵消消失，block-separable 目标） 设每个 prompt $q$ 有自己的策略参数 $\theta_q$，目标 $\bar J(\theta_1,\dots,\theta_K)=\sum_q\mu_qJ_q(\theta_q)$；每块用 per-prompt 归一化更新 $\dot\theta_q=w_q\nabla J_q(\theta_q)$，$w_q>0$。则
$$
\frac{d\bar J}{dH}=\sum_q\mu_qw_q\|\nabla J_q(\theta_q)\|^2>0
$$
对任意 $K$、$|A|$、reward、核与 $\delta$ 成立；若 $\|\nabla J_q\|\ge\sigma_{\min}$ 沿轨迹成立，则把 $\bar J$ 提高 $\Delta$ 的预算
$$
H\le\frac{\Delta}{\sigma_{\min}^2\sum_q\mu_qw_q}=O(1),
$$
**与 $\delta$ 无关**。**scope**：这里比较的是 block-separable 目标 $\bar J$（每块只依赖 $\theta_q$）与共享参数下的 pooled 目标——两者不是同一个优化问题。因此本定理说明的是“**跨 prompt 抵消是共享参数现象**”，而不是“同一个 $J$ 在独立策略下更快”；它把 8.5y/8.5aa 的 $\Theta(\delta^{-p})$ 归因于参数共享，而不是归一化本身。

**证明**：链式法则
$$
\frac{d\bar J}{dH}=\sum_q\mu_q\left\langle\nabla J_q,\frac{d\theta_q}{dH}\right\rangle
=\sum_q\mu_qw_q\|\nabla J_q\|^2>0 .
$$
其余由 $\|\nabla J_q\|\ge\sigma_{\min}$ 直接积分。$\square$

**定理 8.5ad**（$\sigma$-加权采样的精确修复；未平滑 population std，任意 $K,|A|$、任意 reward） 设 prompt 池与 reward 任意（不需要镜像对）、**未平滑** population std（$w_q=1/\sigma_q$，$\delta=0$）。若 prompt 以 $\nu_q\propto\mu_q\sigma_q$ 采样并使用归一化更新 $u_q/\sigma_q$，则
$$
\mathbb E_{q\sim\nu}\left[g_q\right]
=\left(1-\frac1G\right)\frac{\sum_q\mu_qu_q}{\sum_q\mu_q\sigma_q}
=\left(1-\frac1G\right)\frac{\nabla J}{\sum_q\mu_q\sigma_q},
$$
即归一化估计量**精确等于** $\nabla J$ 的正标量倍（零偏差、零抵消），对任意 $K,|A|$ 与任意 reward 成立。**唯一性的 scope**：若把性质加强为“同一个 $\nu$ 对一族**方向独立**的配置（如 $K\le|A|-1$，$F_q$ 线性无关）都给出 $\mathbb E_\nu[g]\propto\nabla J$”，则逐项比较得 $\nu_q\propto\mu_q\sigma_q$（$\sigma_q=0$ 的 prompt 上 $\nu$ 不受约束）。对**固定 pool**，唯一性不成立——例如 $K=2$ 且 $F_0=-F_1$ 时，任意与 $\mu_0-\mu_1$ 同号的 $\nu_0-\nu_1$ 都给出 $\mathbb E_\nu[g]\propto\nabla J$；$K>|A|-1$ 时方向相关，逐项比较也不适用。故本文只声称方向独立族上的唯一性，不声称固定 pool 或一般 $K$ 的唯一性。

**证明**：由 $\mathbb E[g_q]=(1-1/G)u_q/\sigma_q$，$\mathbb E_\nu[g_q]=(1-1/G)\sum_q\nu_qu_q/\sigma_q=(1-1/G)(1/S)\sum_q\mu_q\sigma_q\,u_q/\sigma_q=(1-1/G)\nabla J/S$，$S=\sum_q\mu_q\sigma_q$。唯一性（方向独立族）：记 $F_q=u_q/\sigma_q$（$\pi$-范数单位方向）；若在一族 $F_q$ 线性无关的配置上都有 $\sum_q\nu_qF_q=c\sum_q\mu_q\sigma_qF_q$，则逐项比较得 $\nu_q=c\mu_q\sigma_q$；$\sigma_q=0$ 时 $F_q$ 无定义，$\nu$ 不受约束。固定 pool 与 $K>|A|-1$ 的唯一性不成立（见正文的 $K=2$ 反例）。$\square$

**注 8.5ad'（两条修复路线与平滑 scope）** 这把 $\delta=0$ 的精确零 drift 定位为**采样分布错配**：在任务分布 $\mu$ 下归一化估计量的期望是 $\sum_q\mu_qu_q/\sigma_q$（可为零）；在 $\sigma$-倾斜分布 $\nu\propto\mu\sigma$ 下它精确等于 $\nabla J/S$。对**平滑**核 $w=\sigma^{-1}\varphi(\delta/\sigma)$，同一倾斜采样给出 $(1/S)\sum_q\mu_q\varphi(\delta/\sigma_q)u_q$，一般**不**正比于 $\nabla J$，且仍可能被某个 $\mu$ 致零；因此 8.5ad 是 $\delta=0$ 精确层面的修复，不消除 8.5y 的 $\Theta(\delta^p)$ 慢化。代价是改变 prompt 采样分布（IS-GRPO 的机制）。两条修复路线——global std 的**逐点**修复（8.5w/8.5ab）与 $\sigma$-倾斜采样的**分布级**修复（8.5ad）——对应两种不同的“打破方向平衡”方式：前者使 drift 等于 $\nabla J$ 的正标量倍，后者使归一化估计量的期望等于 $\nabla J$ 的正标量倍。

**注 8.5u'（$|A|\ge3$：margin 下界与零 drift 集）** 对一般 $|A|$，令 $F_q=\Pi r_q/\|\Pi r_q\|_\pi\in S^{d-1}$（$d=|A|-1$）。则 $\mathbb E[g]=(1-1/G)\sum_q\mu_qF_q$，且由凸性（$\pi$-范数）
$$
\|\mathbb E[g]\|_\pi\ge(1-1/G)\,\delta_{\rm hull},\qquad
\delta_{\rm hull}:=\operatorname{dist}\bigl(0,\operatorname{conv}\{F_q\}\bigr)=\max_{\|w\|\le1}\min_q\langle w,F_q\rangle .
$$
第二个等号是支撑超平面定理。因此 $\delta_{\rm hull}>0$ 时预算为 $O(1)$；零 drift 集是 $\{\sum_q\mu_qF_q=0\}$，在 $d\ge2$ 时是 $d$ 个标量方程，对 $K=3,|A|=3$ 是余维 $2$ 的条件。这与 8.5f 的反学习（$\langle\nabla J,\mathbb E[g]\rangle<0$，是开条件）不同：零 drift 是薄的，反学习不必是薄的；两者共同说明 $K\ge3$ 没有与 $K=2$ 同型的普适正向界。

**定理 8.5y**（平滑阶数律：预算指数 $=$ 尺度等变破坏的阶数；漂移部分任意 $|A|\ge2$） 设 $|A|\ge2$、所有 prompt 共享策略 $\pi$、平衡混合 $\mu_0=\mu_1=1/2$，reward 为镜像对 $r_1=A-c\,r_0$（$c>1$，$A$ 为常数向量）。设 per-prompt 权重族为
$$
w_\delta(\sigma)=\frac1\sigma\,\varphi\!\left(\frac{\delta}{\sigma}\right),
$$
其中 $\varphi\in C^{p+1}[0,\eta]$、$\varphi(0)=1$、$\varphi^{(k)}(0)=0$（$1\le k<p$）、$\varphi^{(p)}(0)\ne0$（$p\ge1$）。记 $\sigma_0=\|\Pi r_0\|_\pi$、$\sigma_1=c\sigma_0$。则 pooled drift 的 $\pi$-范数为
$$
\left\|\mathbb E[g]\right\|_\pi
=\frac12\left(1-\frac1G\right)\left|\varphi\!\left(\frac{\delta}{\sigma_0}\right)-\varphi\!\left(\frac{\delta}{c\sigma_0}\right)\right|
=\Theta(\delta^p)\qquad(\delta\to0),
$$
且相对 $\nabla J_0$ 的符号为 $\operatorname{sgn}(\varphi^{(p)}(0))$（$c>1$）。对 $|A|=2$，把该漂移代入 8.5c 的 gap 动力学（$p(1-p)\in[0.24,0.25]$）得有限步预算
$$
H=\Theta(\delta^{-p}).
$$
下降方向要求 $\varphi^{(p)}(0)<0$（本文的加法/二次核满足：$-1$ 与 $-1$）；$\varphi^{(p)}(0)>0$ 时同一幅度指向反学习方向（8.5f 的连续类比）。
**加法平滑** $w=1/(\sigma+\delta)$ 对应 $\varphi(x)=1/(1+x)$（$p=1$，$\varphi'(0)=-1$）；**二次平滑** $w=1/\sqrt{\sigma^2+\delta^2}$ 对应 $\varphi(x)=1/\sqrt{1+x^2}$（$p=2$，$\varphi''(0)=-1$）。因此 **$H=\Theta(1/\delta)$ 与 $H=\Theta(1/\delta^2)$ 不是两个孤立计算，而是同一条阶数律的前两阶**：预算指数恰为平滑核破坏尺度等变的阶数。

**证明**：由 $\Pi(A-c r_0)=-c\,\Pi r_0$ 得 $\nabla J_1=-c\nabla J_0$、$\sigma_1=c\sigma_0$。与群组无关的 per-prompt 权重（不必尺度等变）的 drift 为 $\mathbb E[g_q]=(1-1/G)w_q\nabla J_q$（对任意依赖 $\sigma_q$ 的 per-prompt 权重，由 score-function 恒等式 $\mathbb E[(R-\bar R)\nabla\log\pi]=\nabla J_q$ 得到；8.5n 是其尺度等变特例），故
$$
\mathbb E[g]=\frac12\left(1-\frac1G\right)(w_0\nabla J_0+w_1\nabla J_1)
=\frac12\left(1-\frac1G\right)\frac{\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))}{\sigma_0}\,\nabla J_0 .
$$
由 $\nabla J_0/\sigma_0$ 是 $\pi$-范数单位向量与 Taylor 展开 $\varphi(x)=1+\frac{\varphi^{(p)}(0)}{p!}x^p+O(x^{p+1})$，
$$
\varphi\!\left(\frac{\delta}{\sigma_0}\right)-\varphi\!\left(\frac{\delta}{c\sigma_0}\right)
=\frac{\varphi^{(p)}(0)}{p!}\left(\frac{\delta}{\sigma_0}\right)^p\left(1-c^{-p}\right)+O(\delta^{p+1}),
$$
其中 $1-c^{-p}\ne0$（$c>0$，$p\ge1$），故 $\|\mathbb E[g]\|_\pi=\Theta(\delta^p)$，相对 $\nabla J_0$ 的符号为 $\operatorname{sgn}(\varphi^{(p)}(0))$。有限步部分代入 8.5c 的 $|\Delta\mathrm{gap}|=4.5\eta p(1-p)\|\mathbb E[g]\|_\pi$ 与 $p(1-p)\in[0.24,0.25]$ 即得 $H=\Theta(\delta^{-p})$。$\square$

**注 8.5y'（阶数律的含义与设计后果）** (i) 该定理把 8.5c（$p=1$）与 8.5e（$p=2$）在**指数层面**统一为一条机制性结论（常数不同：8.5c/8.5e 是 sample std，本定理是 population 权重）：**慢化的指数由平滑核的展开阶数决定**，而不是由 $G$、$c$ 或 $K$ 决定；$G,c$ 只进入常数。(ii) 它同时**去掉了 $|A|=2$ 假设**（漂移部分对任意动作集成立）：$|A|$ 只通过 $\sigma_0$ 与 $\nabla J_0$ 进入常数。(iii) 设计后果：在给定 $\delta$ 下，要减小预算应选低阶核；高阶核（$\varphi^{(1)}=\dots=\varphi^{(p-1)}=0$）虽然使 drift 的高阶项更“平滑”，却把渐近指数推到 $\delta^{-p}$，在 $\delta\to0$ 时更慢。(iv) 若 $\varphi^{(p)}(0)=0$ 对所有 $p\le p_0$ 成立（例如 $\varphi\equiv1$，即未平滑的 population std），则 drift 恒为零——精确抵消是阶数律的 $p=\infty$ 端点。

**引理 8.5v₀**（有界增量超鞅的 Freedman 预算） 设 $(M_n)$ 是适应 $(\mathcal F_n)$ 的超鞅，$M_0=0$，增量 $X_n=M_n-M_{n-1}$ 满足 $\mathbb E[X_n\mid\mathcal F_{n-1}]\le0$、$|X_n|\le b$、$\mathbb E[X_n^2\mid\mathcal F_{n-1}]\le v$。则对任意 $t>0$，
$$
\mathbb P\left(\sup_{n\le N}M_n\ge t\right)\le\exp\left(-\frac{t^2}{2(Nv+bt)}\right).
$$
**证明**：Freedman 不等式（有界增量超鞅版本，Freedman 1975）。$\square$

**定理 8.5v**（随机轨迹的高概率有限步预算） 记 $G_{\max}=\max|\hat g_n|$。在定理 8.5c 的平衡镜像对、加法平滑、耦合 sample std 设定中，令算法每步独立采样群组并以 $\theta_{n+1}=\theta_n+\eta\hat g_n$ 更新，$\mathrm{gap}_n=4.5p_n$，$\tau=\inf\{n:\mathrm{gap}_n\le1.8\ \text{或}\ p_n\ge3/4\}$，$D=0.45$。记
$$
\mu=0.14044\,\delta(1-1/G),\quad C=0.5625,\quad
\mu_\eta=\eta\mu-CG_{\max}^2\eta^2,\quad
b_\eta=\eta(1.125G_{\max}+\mu)+CG_{\max}^2\eta^2,\quad
v_\eta=2.6\,G_{\max}^2\eta^2 ,
$$
对任意 $\beta\in(0,1)$，令 $L=\log(1/\beta)$ 与
$$
s=L\left(b_\eta+\frac{v_\eta}{\mu_\eta}\right)
+\sqrt{L^2\left(b_\eta+\frac{v_\eta}{\mu_\eta}\right)^2+\frac{2LD\,v_\eta}{\mu_\eta}},\qquad
N_\beta=\frac{D+s}{\mu_\eta}.
$$
则
$$
\mathbb P(\tau>N_\beta)\le\beta .
$$
**证明**：由 8.5c 的每步进度下界，$p\in[1/4,3/4]$ 时 $\mathbb E[\Delta\mathrm{gap}\mid\mathcal F_n]\le-\mu_\eta$；由 8.12 的二阶 Taylor 展开，$|\Delta\mathrm{gap}|\le b_\eta$ 且 $\mathbb E[(\Delta\mathrm{gap})^2\mid\mathcal F_n]\le v_\eta$。令 $M_n=\mathrm{gap}_{n\wedge\tau}-\mathrm{gap}_0+\mu_\eta(n\wedge\tau)$，则 $M$ 是超鞅，$M_0=0$，增量界为 $b_\eta$、条件二阶矩界为 $v_\eta$。在 $\{\tau>N\}$ 上 $\mathrm{gap}_N>1.8$，故 $M_N\ge N\mu_\eta-D$。取 $t=N\mu_\eta-D=s$ 即 $N=N_\beta$，由引理 8.5v₀ 得
$$
\mathbb P(\tau>N_\beta)\le\exp\left(-\frac{s^2}{2(N_\beta v_\eta+b_\eta s)}\right)=\beta,
$$
最后一个等号由 $s$ 的定义 $s^2=2L\bigl(b_\eta s+(D+s)v_\eta/\mu_\eta\bigr)$ 与 $N_\beta=(D+s)/\mu_\eta$ 得到。$\square$

**推论 8.5v'**（小步长下的显式常数；$G=2$） 在定理 8.5v 的设定中取 $G=2$（此时 $G_{\max}=1$，因为 $|A_i|=s/(s+\delta)\le1$），并取 $\eta\le\delta/(500L)$，其中 $L=\log(3/\beta)$。则
$$
N_\beta\le\frac{6000L}{\delta^2},\qquad H_\beta:=\eta N_\beta\le\frac{12}{\delta},
$$
且以概率 $\ge1-\beta$，在总步长预算 $H_\beta$ 内 $\mathrm{gap}$ 降到 $1.8$（即 $p\le0.4$）。
**证明**：$G=2$ 时 $\mu=0.14044\delta(1-1/G)=0.07022\delta$。代入 $\eta=\delta/(500L)$ 得 $\mu_\eta\ge1.38\times10^{-4}\delta^2/L$、$b_\eta\le2.32\times10^{-3}\delta/L$、$v_\eta/\mu_\eta\le0.0753/L$，故 $s\le0.35$、$N_\beta\le6000L/\delta^2$、$H_\beta\le12/\delta$。上穿 $p=3/4$ 的概率由引理 8.5v₀ 作用于同一个 $M$ 给出：上穿要求 $\sup_{n\le N}M_n\ge1.125$，指数为
$$
\frac{1.125^2}{2(N_\beta v_\eta+1.125b_\eta)}\ge9L .
$$
于是 $\mathbb P(\sigma>N_\beta)\le\mathbb P(\tau>N_\beta)+\exp(-9L)\le\beta/3+(\beta/3)^9\le\beta$，其中 $\sigma$ 是首次 $\mathrm{gap}\le1.8$ 的时刻。对一般 $G$，把 $1.125$ 换成 $1.125\sqrt{G-1}$，同样的计算给出**停时版本**（定理 8.5v 的 $\tau$）$N_\beta=O(\sqrt{G-1}L/((1-1/G)\delta^2))$；要把上穿也吸收进 $\sigma$ 版本，需把 $\eta$ 再缩小 $O((G-1)^{3/2})$ 倍（因为上穿指数按 $(G-1)^{-3/2}$ 退化）。固定 $G$ 时结论不变。$\square$

**注 8.5m'（缺陷地板的下界，不是精确 minimax）** 在 8.5k 的平衡镜像对上，$\mathcal{B}=-\nabla J$，故该点的 $B=\|\nabla J\|_\infty$。因此 8.5m 的 $\sup_\theta B$ 至少是 $\|\nabla J\|_\infty$，$B^2$ 项不能在全问题类上删除；但这只是点态下界，不是精确的 minimax 值（其他 $\theta$ 的 $B$ 可能更大）。

**注 8.5f'（为什么 $K=2$ 没有这个障碍）** $K=2$ 时非退化群组只有一个方向 $e_1-e_2$，$V$ 与 $\nabla J_0$ 共线且同向（定理 8.5b 的 $g_0=s_X^2/(s_X+\delta)\ge0$、$g_1\le0$），所以 $J$-progress 恒非负；$K\ge3$ 时 $V$ 可以在与 $\nabla J_0$ 正交甚至相反的方向上有分量，反例即利用这一点。因此定理 8.5c 的 $K=2$ 限制不是技术缺口，而是**本质的**。

**注 8.8a（$\kappa_q$ 去偏是有效修复）** 对与群组无关的权重（population std 或独立 pilot std），若已知 $\kappa_q=(1-1/G)w_q$，使用 $g'_q=g_q/\kappa_q$，则 $\mathbb E[g'_q\mid q]=\nabla J_q$；镜像对平衡混合的 pooled drift 为 $\frac12(\nabla J_0+\nabla J_1)\ne0$。有效权重 $w_q/\kappa_q=1/(1-1/G)$ 是全局常数，故不落入 $D=0$ 类。对样本 std，$\kappa_q$ 有自引用修正（定理 2.5 的 $\mathbb E[1/s_{q,-i}]$），同样的原理在 population/pilot 版本成立；精确的有限 $G$ 去偏需要 leave-one-out 核。这是 review 建议的“按 $\kappa_q$ 归一化去偏”的严格版本；代价是需要逐 prompt 的独立 pilot 估计 $\kappa_q$，pilot 误差进入 drift。global-std 是它的简化版：用单一全局常数替代逐 prompt $\kappa_q$。

**与 review S1 的关系**：review 用 $\delta=10^{-3}$ 的数值例子看到残差约 $0.12$、不随 $G$ 衰减。那个例子是一般的 prompt 异质性，不一定是镜像对；对一般 prompt 集，残差仍是 $\mathbb E_q[\kappa_q\nabla J_q]$ 的异质性，本文不声称它为零。定理 8.5 给出的是**镜像对**这一特例的精确行为：平衡混合**期望**残差精确为零（独立采样时单条路径仍有零均值波动），非平衡混合期望残差精确为 $(\mu_0-\mu_1)\mathbb E[s_X]$，而不是 $1/G$。这把“$O(1)$ 残差”的来源定位为**尺度等变性 + 镜像结构**，而不是自归一化的有限样本偏差。

## 8.3 有限步预算下界：进展正比于缺陷

定理 8.3 给出 drift 的精确幅度 $\kappa\propto D$。由于 $D$ 衡量权重偏离“尺度等变”的程度，**任何近等变的 per-prompt 平滑都只能以正比于 $|D|$ 的速率前进**。下面把这个陈述变成有限步定理。

**定位**：这是 **estimator-class 的 finite-step budget bound / no-progress bound**，不是 minimax 或信息论下界；它只说在镜像族内、对 per-prompt 尺度等变的估计量，任何步长序列要降低常数 gap 需要 $\Omega(1/|D|)$ 的总步长预算。**步长策略的 caveat**：若允许 $\eta_n$ 随 $1/|D|$ 增大（SA 稳定性允许 $\eta\lesssim1/\kappa\asymp1/|D|$），步数可以不变；$\Omega(1/|D|)$ 是**总预算**下界，只有在固定步长（或步长不随 $\delta$ 增大）时才等价于步数下界 $\Omega(1/(\eta_{\max}|D|))$。

**定理 8.9**（population finite-step lower bound） 在定理 8.5 的 $c=10$ 两 action 镜像例子中，设 $\mu_0=\mu_1=1/2$，使用与群组无关的权重 $w_0,w_1$，并沿用定理 8.3 的
$$
D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1=\tfrac12(w_0\sigma_0-w_1\sigma_1).
$$
令 $p_n$ 为 **Euler $p$-动力学** $p_{n+1}=p_n+\eta_n\,p_n(1-p_n)\,\mathbb E[g]$（即 logit 更新 $\theta_{n+1}=\theta_n+\eta_n g$ 的一阶 $p$-坐标形式；精确 logit 更新多出 $O(\eta_n^2)$ 项，由定理 8.12 的二阶 Taylor 处理）。则对任意 $p_n\in[1/4,3/4]$，

$$
\left|\Delta\mathrm{gap}_n\right|
=\left|\mathrm{gap}(p_{n+1})-\mathrm{gap}(p_n)\right|
\le 4.5\,\eta_n\,(1-1/G)\,|D|\,\sigma_0^3
\le \frac{9}{16}\,\eta_n\,(1-1/G)\,|D|,
\qquad
\mathrm{gap}(p)=4.5p.
$$

因此对任意 $N$，
$$
\mathrm{gap}(p_N)\ge \mathrm{gap}(p_0)-\frac{9}{16}(1-1/G)\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$
若记 $\overline{|D|}_N=\max_{n<N}|D(p_n)|$，则要把 gap 降低 $0<\Delta\le9/8$（目标 $p\ge1/4$），总步长预算 $H_N=\sum_{n<N}\eta_n$ 必须满足
$$
H_N\ge\frac{16\Delta}{9(1-1/G)\overline{|D|}_N}=\Omega\!\left(\frac1{(1-1/G)\overline{|D|}_N}\right).
$$

**证明**：由定理 8.3，$\mathbb E[g]=\kappa\nabla J$，且在此例中 $\nabla J=-4.5p(1-p)$，$\kappa=(1-1/G)D/B=2(1-1/G)D/(\sigma_0-\sigma_1)$（因 $B=\frac12(\sigma_0-\sigma_1)$），$\sigma_1=c\sigma_0$。代入得
$$
\mathbb E[g]=\left(1-\frac1G\right)D\sigma_0 .
$$
population 更新为 $\Delta p=\eta\,p(1-p)\mathbb E[g]=\eta(1-1/G)D\sigma_0^3$，故
$$
\Delta\mathrm{gap}=4.5\Delta p=4.5\eta\left(1-\frac1G\right)D\sigma_0^3.
$$
在 $p\in[1/4,3/4]$ 上 $\sigma_0^2=p(1-p)\le1/4$，$\sigma_0^3\le1/8$，故 $|\Delta\mathrm{gap}|\le4.5\eta(1-1/G)|D|\cdot\frac18=\frac{9}{16}\eta(1-1/G)|D|$。求和即得。$\square$

**推论 8.9b**（步数下界，标准有界步长假设） 若 $\eta_n\le\eta_{\max}$（例如 $\eta_{\max}=1/(3L\kappa_{\max})$），则
$$
N\ge\frac{16\Delta}{9\,\eta_{\max}\,\overline{|D|}_N}.
$$
对加法平滑 $N=\Omega(1/(\eta_{\max}\delta))$，对二次平滑 $N=\Omega(1/(\eta_{\max}\delta^2))$。这是标准有界步长假设下的步数下界；若允许 $\eta_n$ 随 $1/|D|$ 增长，则只有总预算下界。

**推论 8.10b**（双边同阶率，$c=10$，$\Delta=0.45$） 在定理 8.9 的 Euler $p$-动力学、$p\in[1/4,3/4]$、$\delta\le\sigma_{\min}$ 下，从 $p=0.5$ 到 $p=0.4$ 的预算 $H$ 满足
$$
\frac{0.769}{(1-1/G)\delta}\le H\le\frac{3.012}{(1-1/G)\delta}
\quad(\text{加法}),
\qquad
\frac{0.0289}{(1-1/G)\delta^2}\le H\le\frac{69.3}{(1-1/G)\delta^2}
\quad(\text{二次}).
$$
**上界是连续时间/ODE 版本**；离散 Euler 的上界需要步长条件（注 8.10c）。

**证明**：下界用 $|D|\le1.04\delta$（加法）/$|D|\le27.7\delta^2$（二次）与 $16\Delta/(9(1-1/G)|D|)$；上界用 $|D|\ge0.409\delta$（加法）/$|D|\ge0.01775\delta^2$（二次，均已含 $\mu$ 的 $D$，不是简写 $D_{\rm sh}$）与精确速率 $4.5(1-1/G)|D|\sigma_{\min}^3$：$H\le\Delta/(4.5(1-1/G)|D|_{\min}\sigma_{\min}^3)$。代入 $\Delta=0.45,\sigma_{\min}=\sqrt3/4$ 得上述常数。$|D|\ge0.409\delta$ 是一般区间上的保守下界（引理 8.5s 在实际轨迹区间把它改进为 $0.4438\delta$），故上界常数偏保守。$\square$

**注 8.10c（population 离散上界的步长条件）** 推论 8.10b 的**下界**对任意步长成立（迭代在 $[1/4,3/4]$ 内）；**上界**是连续时间/ODE 版本。离散 Euler 加法平滑下，$|\mathbb E[g]|=(1-1/G)|D|\sigma_0\le(1-1/G)\cdot1.04\delta\cdot\frac12=0.52(1-1/G)\delta$，故
$$
|\Delta p_n|=\eta_n p(1-p)|\mathbb E[g]|\le0.13(1-1/G)\eta_n\delta.
$$
若
$$
\eta_n\le\eta_0(\delta):=\frac{0.3846}{(1-1/G)\,\delta},
$$
则 $|\Delta p_n|\le0.05$，过冲 $\le4.5\cdot0.05=0.225$；用每步 gap 进度下界 $0.1495(1-1/G)\delta$ 得
$$
H\le\frac{0.45+0.225}{0.1495(1-1/G)\delta}=\frac{4.517}{(1-1/G)\,\delta}.
$$
无此步长条件时只有下界。例：$G=3,\delta=0.4$ 时 $\eta_0=1.442$；$\eta=20$ 时条件失效，$H=20>11.295$（population 连续上界）且 $>16.93$（修正后的离散上界），但下界 $2.884$ 仍成立。二次平滑同理，只是步长条件按 $\Theta(\delta^2)$ 缩放。

**注 8.9a（与简写 $D$ 的换算）** 若采用不含 $\mu$ 的简写 $D_{\rm sh}=w_0\sigma_0-w_1\sigma_1=2D$，则定理 8.9 的界等价地写成 $|\Delta\mathrm{gap}|\le(9/32)\eta(1-1/G)|D_{\rm sh}|$、$H\ge64\Delta/(9(1-1/G)|D_{\rm sh}|)$。两种写法只是 $D$ 的定义不同，物理结论一致；本文统一用含 $\mu$ 的 $D$。

**推论 8.10**（两种平滑的显式下界） 在平衡混合、$c>1$、$\delta\le\sigma_0$、$p\in[1/4,3/4]$（即 $\sigma_0\in[\sigma_{\min},1/2]$，$\sigma_{\min}=\sqrt3/4\approx0.433$）下。注意 $H\ge16\Delta/(9|D|)$ 需要 $|D|$ 的**上界**（$|D|$ 越大，所需预算越小）：

1. **加法平滑** $w_q=1/(\sigma_q+\delta)$（TRL 默认 `std+eps`）：
   $$
   |D|=\frac12\cdot\frac{\sigma_0\delta(c-1)}{(\sigma_0+\delta)(c\sigma_0+\delta)}
   \le\frac{\delta(c-1)}{2c\,\sigma_0}
   \le\frac{\delta(c-1)}{2c\,\sigma_{\min}}.
   $$
   对 $c=10$，$|D|\le1.04\,\delta$，故
   $$
   H_N\ge\frac{16\Delta}{9|D|}\ge\frac{1.71\,\Delta}{\delta}=\Omega(1/\delta).
   $$
2. **二次平滑** $w_q=1/\sqrt{\sigma_q^2+\delta^2}$：
   $$
   |D|=\frac12\left|\frac{\sigma_0}{\sqrt{\sigma_0^2+\delta^2}}
   -\frac{c\sigma_0}{\sqrt{c^2\sigma_0^2+\delta^2}}\right|
   \le\frac{(c-1)\sigma_0\delta^2}{2\sigma_{\min}^3}
   \le\frac{(c-1)\delta^2}{4\sigma_{\min}^3}.
   $$
   对 $c=10$，$|D|\le27.7\,\delta^2$，故
   $$
   H_N\ge\frac{16\Delta}{9|D|}\ge\frac{0.064\,\Delta}{\delta^2}=\Omega(1/\delta^2).
   $$
3. **一般平滑**：若 $|D_\delta|\le C\delta^k$，则 $H_N\ge16\Delta/(9C\delta^k)=\Omega(\delta^{-k})$。

**证明**：第 1 款：$(\sigma_0+\delta)(c\sigma_0+\delta)\ge c\sigma_0^2$，故 $|D|\le\frac12\sigma_0\delta(c-1)/(c\sigma_0^2)=\delta(c-1)/(2c\sigma_0)$。第 2 款：$h(\sigma)=\sigma/\sqrt{\sigma^2+\delta^2}$ 满足 $h'(\sigma)=\delta^2/(\sigma^2+\delta^2)^{3/2}\le\delta^2/\sigma_{\min}^3$，故 $|h(\sigma_0)-h(c\sigma_0)|\le(c-1)\sigma_0\,\delta^2/\sigma_{\min}^3$；又 $|D|=\frac12|h(\sigma_0)-h(c\sigma_0)|$，故 $|D|\le\frac12(c-1)\sigma_0\delta^2/\sigma_{\min}^3\le\frac14(c-1)\delta^2/\sigma_{\min}^3$。$\square$

> **方向说明**：旧稿曾用 $|D|$ 的**下界**去推 $H\ge c/\delta$，这是反的：$H\ge16\Delta/(9|D|)$ 中 $|D|$ 在分母，$|D|$ 的下界只会给出更**弱**的 $H$ 下界。上面的推论改用 $|D|$ 的**上界**，才是正确的显式预算下界。定性标度 $\Theta(\delta)$/$\Theta(\delta^2)$ 不受影响。

**注 8.11（与“$\delta\to0$ 精确卡死”的关系）** 定理 8.9 是**有限步**陈述：它不声称算法永不移动（$\delta>0$ 时 drift 非零），而是给出任何步长序列的**总预算下界**。$\delta\to0$ 时下界发散，恢复推论 8.8 的零进展。对加法平滑，步数下界是 $H=\Omega(1/\delta)$；对二次平滑是 $H=\Omega(1/\delta^2)$。TRL 的 `std+eps` 属于前者，故实际中 $\delta=10^{-4}$ 的平滑给出 $\Theta(10^{-4})$ 的 drift，而不是 $\Theta(10^{-8})$。

**定理 8.12**（stochastic finite-step lower bound） 在定理 8.9 的设定下，使用实际随机估计量（两个 context 的群组独立）。设存在常数 $C_D$ 使
$$
\left|\mathbb E[g\mid\theta]\right|\le C_D\,|D(\theta)|
\quad\text{且}\quad
|g|\le G_{\max}.
$$
（对与群组无关的权重，$C_D=1/2$。对**样本 std**，对每个固定 $\delta$，$|\mathbb E[g]|/|D|$ 在 $p\in[1/4,3/4]$ 上连续且 $|D|>0$，故 $C_D(\delta)$ 存在；但要得到 $H=\Omega(1/\delta^2)$，需要 $\delta$-**一致**的 $C_D$。本节把 $C_D$ 作为定理参数保留，不代入数值；二次平滑不能取 $1/2$。）若对轨迹上的每步满足 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$（$\varepsilon>0$），则对任意 $N$，
$$
\mathbb E[\mathrm{gap}(p_N)]
\ge\mathrm{gap}(p_0)-4.5\left(\frac{C_D}{4}+\frac{\varepsilon}{8}\right)\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$
若记 $\overline{|D|}_N=\max_{n<N}|D(p_n)|$，则同样有 $H_N=\Omega(1/\overline{|D|}_N)$。**$27/32$ 只是独立权重情形（$C_D=1/2$、$\varepsilon=1/2$）的显式常数**；对**加法平滑的样本 std**，定理 8.5b/8.5c 已给出不依赖 $C_D$ 的双边界；对**二次平滑的样本 std**，**population/Euler 版本**已由定理 8.5e 严格覆盖；随机版本（定理 8.12）保留一般 $C_D$：取 $\varepsilon=1/2$ 得系数 $4.5(C_D/4+1/16)$，对 $C_D=1/2$ 即 $27/32$。二次平滑的样本 std 需要 $C_D>1/2$，其随机版本的显式常数依赖 $C_D$ 的 $\delta$-一致界，本文以参数形式保留。

**证明**：对 $\mathrm{gap}(p(\theta))=4.5p(\theta)$ 做二阶 Taylor 展开：
$$
\mathrm{gap}(\theta_{n+1})=\mathrm{gap}(\theta_n)+4.5p'(\theta_n)\eta_ng_n+\frac12\cdot4.5\,p''(\xi_n)\eta_n^2g_n^2.
$$
取条件期望，$\mathbb E[g_n\mid\mathcal F_n]=\mathbb E[g]$，且 $|p'|\le1/4$，$|p''|\le1/4$，$|g_n|\le G_{\max}$。于是
$$
\mathbb E[\mathrm{gap}_{n+1}\mid\mathcal F_n]
\ge\mathrm{gap}_n-4.5\cdot\frac14\cdot C_D|D(p_n)|\eta_n
-4.5\cdot\frac12\cdot\frac14G_{\max}^2\eta_n^2
=\mathrm{gap}_n-\frac{9C_D}{8}|D(p_n)|\eta_n-\frac{9}{16}G_{\max}^2\eta_n^2.
$$
在 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$ 下，$\eta_n^2G_{\max}^2\le\varepsilon|D(p_n)|\eta_n$，求和得
$$
\mathbb E[\mathrm{gap}_N]\ge\mathrm{gap}_0-\left(\frac{9C_D}{8}+\frac{9\varepsilon}{16}\right)\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$
与定理中的系数 $4.5(C_D/4+\varepsilon/8)=9C_D/8+9\varepsilon/16$ 一致。$\square$

**推论 8.12a**（独立权重情形的显式常数） 对与群组无关的权重，$C_D=1/2$；取 $\varepsilon=1/2$，则
$$
\mathbb E[\mathrm{gap}(p_N)]\ge\mathrm{gap}(p_0)-\frac{27}{32}\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$



**注 8.13（步长条件的含义）** 条件 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$ 是说步长不能大到让二阶噪声项压过一阶 drift。**对固定 $G$**，样本 std 的组内标准差满足 $s\ge s_{\min}=\sqrt{G-1}/G>0$，故两种平滑的估计量都有 $|g|\le G_{\max}=O(1)$；条件为 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2=\Theta(|D(p_n)|)$，即**加法 $\Theta(\delta)$、二次 $\Theta(\delta^2)$**。二次平滑的条件更严格（$\eta$ 需随 $\delta^2$ 缩小），但定理仍成立。若用允许 $s\to0$ 的逐组最坏值会得到 $O(1/\delta)$ 的松界，本文不用那个口径。

## 8.4 Global-std GRPO：去掉 per-prompt 重加权

**算法**：选一个与当前群组独立的全局尺度 $s_{\rm glob}>0$（固定常数，或用**上一轮/独立 pilot** 估计的全局 reward std），把 advantage 改为
$$
\hat A^{\rm glob}_{q,i}=\frac{R_{q,i}-\bar R_q}{s_{\rm glob}},
\qquad
g^{\rm glob}_q=\frac1G\sum_i\hat A^{\rm glob}_{q,i}S_{q,i},
\qquad
g^{\rm glob}=\sum_q\mu_qg^{\rm glob}_q.
$$

**定理 8.14**（global-std 的精确 drift） 若 $s_{\rm glob}$ 与当前群组独立（确定性常数，或只依赖历史/独立 pilot 的可预测变量），则条件在 $s_{\rm glob}$ 上，对每个 q，
$$
\mathbb E[g^{\rm glob}_q\mid q,s_{\rm glob}]
=\left(1-\frac1G\right)\frac1{s_{\rm glob}}\nabla J_q(\theta),
$$
从而
$$
\mathbb E[g^{\rm glob}\mid\theta,s_{\rm glob}]
=\left(1-\frac1G\right)\frac1{s_{\rm glob}}\nabla J(\theta).
$$
若 $s_{\rm glob}$ 随机但独立，再对 $s_{\rm glob}$ 取期望得 $(1-1/G)\mathbb E[1/s_{\rm glob}]\nabla J$。

**没有加性偏差 $b_q$**，也没有 per-prompt 的 $\kappa_q$ 重加权；$s_{\rm glob}$ 只是一个**全局标量**，改变步长，不改变方向。在缺陷律的语言中，$w_0=w_1=1/s_{\rm glob}$，故 $D=B/s_{\rm glob}$，$\kappa=(1-1/G)/s_{\rm glob}$，永不抵消。

**证明**：对每个 $q$，由群组均值的分解 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$（定理 2.3）和引理 2.2（对 $R_i-\bar R_{-i}$ 用 baseline，取常数权重 $w=1/s_{\rm glob}$）。因为 $s_{\rm glob}$ 与当前群组独立，条件在 q 和历史上它也是常数；baseline 引理给出
$$
\mathbb E\left[\frac1G\sum_i(R_{q,i}-\bar R_q)\frac1{s_{\rm glob}}S_{q,i}\,\middle|\,q\right]
=\left(1-\frac1G\right)\frac1{s_{\rm glob}}\nabla J_q.
$$
对 q 取平均即得。$\square$

**定理 8.15**（global-std 的有限步界） 在 (A1)–(A7)（把 $s$ 换成 $s_{\rm glob}$，$s_{\rm glob}\ge s_{\min}>0$，$G_{\max}=R_{\max}w_{\max}HB_s/s_{\rm glob}$）下，令
$$
\kappa=\left(1-\frac1G\right)\frac1{s_{\rm glob}},
$$
并令 $\sigma^2$ 为噪声的条件二阶矩界。则对常数步长 $\eta\le1/(3L\kappa)$，
$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
\le\frac{4(J_{\max}-J(\theta_0))}{N\eta\kappa}
+\frac{6L\eta\sigma^2}{\kappa}.
$$
取 $\eta=1/\sqrt N$，得 $O(1/\sqrt N)$。**没有 $B^2=O(1/G^2)$ 的平方偏差地板（$B=O(1/G)$ 是偏差）**；$G$ 只通过 $\kappa=(1-1/G)/s_{\rm glob}$ 影响步长。若 $s_{\rm glob}$ 随机，上式条件在 $s_{\rm glob}$ 上；无条件版本用 $\kappa_{\min},\kappa_{\max}$ 的界（或对 $s_{\rm glob}$ 取期望）。

**证明**：由定理 8.14，drift 为 $\kappa\nabla J$、$b=0$；直接套用定理 3.2（$B=0$）。若 $s_{\rm glob}$ 是运行估计，假设 $s_{\rm glob}\in[s_{\min},s_{\max}]$，把 $\kappa$ 的上下界代入即可。$\square$

**推论 8.16**（分离） 在定理 8.5 的两 context 例子中：

- 标准 per-prompt std（$\delta=0$）：$\mathbb E[g]=0$，故 $\mathbb E[\theta_N]=\theta_0$；单条路径仍有零均值波动，但无系统性降低 gap 的方向；
- 平滑 per-prompt std：$|D|=\Theta(\delta)$ 或 $\Theta(\delta^2)$，故 $H=\Omega(1/\delta)$ 或 $\Omega(1/\delta^2)$；
- global-std：$D=B/s_{\rm glob}=\Theta(1)$，drift 为 $-(1-1/G)4.5/(s_{\rm glob})\cdot p(1-p)$，有限步界 $O(1/\sqrt N)$，与 $\delta$ 无关。

因此 global-std 在**没有任何 $O(1)$ 难度偏差、也没有 $\delta$ 依赖**的意义下严格优于 per-prompt 平滑 std；代价是方差常数可能变大（由 $s_{\rm glob}$ 的选择控制）。

## 8.5 全局尺度的估计误差

若 $s_{\rm glob}$ 不是固定常数，而是从独立 pilot 样本估计的 $\hat s$，设相对误差
$$
\left|\frac{\hat s}{s_{\rm glob}}-1\right|\le\delta_s.
$$
则
$$
\left\|\mathbb E[g^{\rm glob}\mid\theta]-\left(1-\frac1G\right)\frac1{s_{\rm glob}}\nabla J(\theta)\right\|
\le\frac{\delta_s}{1-\delta_s}\left(1-\frac1G\right)\frac1{s_{\rm glob}}\|\nabla J(\theta)\|.
$$
条件在 $\hat s$ 上，drift 为 $\hat\kappa\nabla J$，$\hat\kappa=(1-1/G)/\hat s$，且
$$
\frac{\hat\kappa}{\kappa}\in\left[\frac1{1+\delta_s},\frac1{1-\delta_s}\right].
$$
因此有限步界仍为 $O(1/\sqrt N)$，只是常数按 $\kappa_{\min}=(1-1/G)/(s_{\rm glob}(1+\delta_s))$ 放大 $1+\delta_s$（用更保守的 $1/(1-\delta_s)$ 也可）；**没有加性 $\delta_s^2$ 项**（乘性尺度误差只改变步长，不改变方向/稳定点）。若 pilot 大小为 $M$，在二阶矩有界下 $\delta_s=O(1/\sqrt M)$，常数放大 $1+O(1/\sqrt M)$。

**证明**：把 $1/\hat s=(1/s_{\rm glob})(1+O(\delta_s))$ 展开；drift 始终是 $\hat\kappa\nabla J$ 的形式，把 $\hat\kappa$ 的上下界代入定理 3.2 的 $\kappa_{\min},\kappa_{\max}$ 即可。$\square$

## 8.6 与已有工作的定位

- **Dr. GRPO**（arXiv:2503.20783）指出 per-prompt std 的 difficulty bias，并**移除** std；本文给出缺陷律（精确的 drift 幅度与零条件）和有限步预算下界（$\Omega(1/\delta)$ / $\Omega(1/\delta^2)$），比“difficulty bias”更强、更定量。
- **Why GRPO Needs Normalization**（arXiv:2601.23135）在 population std + stop-grad 下证明 per-prompt 梯度是 $\nabla J_q/\sqrt{V_q}$，并用 IS-GRPO 通过**改变 prompt 采样分布**来对齐全梯度。在缺陷律中，IS-GRPO 对应 $\mu_q\propto\sigma_q$，故 $D=\mu_0-\mu_1\ne0$，确实修复抵消；本文的 global-std 不改变采样分布、只改 advantage 的标量尺度，给出有限步界。
- **Your Group-Relative Advantage Is Biased**（arXiv:2601.08521）分析 group-mean baseline 的偏差；本文分析的是 std 的 per-prompt 重加权与尺度等变性，量不同。
- **TIC-GRPO**（2508.02833）给出非标准化 GRPO 的有限时间界；本文的缺陷律说明其 batch 结论不能直接用于 $J$，global-std 去掉 $B^2=O(1/G^2)$ 的平方偏差地板。
- **GMC-GRPO**（2610.01896）处理异步 delay + group rescaling bias；本文不处理 delay，但给出同步 multi-prompt 的精确缺陷律与有限步预算下界。
- **Group-Standard-Deviation Identity**（2607.00152）与 **Advantage Shaping as Surrogate Reward Maximization**（2510.23049）给出 std 的 population 隐式目标 $\mathbb E_x[2\arcsin\sqrt{p_x}]$；镜像对的聚合目标恒为 $\pi$，故抵消是其二行推论。本文的增量是：**有限 $G$ 路径wise 公式（定理 8.5）、一般权重缺陷律（定理 8.3）、以及有限步预算下界（定理 8.9/8.12）**；机制本身不是本文首次发现。
- **DGPO / MathForge**（2601.20614）定理 1/2 给出 std/MAD 下 $\sum_i|\hat A_i|$ 的闭式，STAR-GRPO（2609.36900）命名了 common-scale cancellation；这些是尺度不变性的定量证据。本文不声称首次观察到尺度不变性/抵消，而声称缺陷律与有限步预算下界的**定量形式**是新的。
- **REINFORCE++**（2501.03262）的 Global Advantage Normalization、**ScaleRL**（2510.13786）的 batch-level normalization、**SIGNBALANCE**（2609.04063）的 global scale 是 global-std 类算法的先例；本文不声称算法首次提出，而声称其有限步收敛定理（定理 8.15）与 per-prompt 的有限步预算下界（定理 8.9/8.12）是新的。

## 8.7 意义与边界

定理 8.3/8.5/8.8 在平衡混合下不是“收敛慢”，而是**估计量层面的精确抵消**：标准 per-prompt std 的**期望 drift** 在平衡镜像对上精确为零（独立采样时单条路径仍非零，但零均值），目标梯度非零。任何声称标准 GRPO 在 multi-prompt 下收敛到 $J$ 的定理都必须额外假设 $\kappa_q$ 同质、梯度共线，或排除“镜像对 + 平衡混合 + 尺度等变权重”这一结构；仅假设“混合不平衡”也不够（它只避开零 drift，不保证 $\kappa>0$，见定理 8.3 第 7 款）。这是 review S1 的最强版本。

定理 8.9/8.12 把 $\delta\to0$ 的“完全卡死”升级为**有限步预算下界**：近等变平滑只能以 $\Theta(|D|)$ 的速率前进，故总步长预算必须 $\Omega(1/|D|)$。这回答了“有限步而非极限”的问题。

global-std 的定理 8.15 给出**严格更强的有限步界**：没有 $B^2=O(1/G^2)$ 的平方偏差地板，$O(1/\sqrt N)$ 到 $\nabla J=0$，且与 $\delta$ 无关。代价是 $s_{\rm glob}$ 的选择/估计；推论 8.16 的两 context 例子给出明确分离。

**边界**：
- 镜像对要求两个 context 的 reward 互为仿射反射，且平衡混合；这是反例族，不是所有多 prompt 分布。缺陷律对一般镜像对成立，但对非镜像对，drift 不必是标量乘 $\nabla J$（仍可能是 $\mathbb E_q[\kappa_q\nabla J_q]$）。
- 定理 8.3/8.9 要求权重与当前群组无关；样本 std 的 $\delta=0$ 情形：两 action 有精确公式（定理 8.5），一般动作集有路径wise 抵消（推论 8.8）；样本 std 的 $\delta>0$ **加法平滑**由定理 8.5b/8.5c 精确覆盖（含双边界），**二次平滑**由定理 8.5e 精确覆盖（含双边界），都不依赖 $C_D$；**随机版本**（精确 logit 更新）由定理 8.12 的条件性版本覆盖，其中 $C_D$ 为参数（不代入数值）。定理 8.9 本身仍不覆盖样本 std；样本 std 的严格有限步定理是独立的 8.5c/8.5e。**$K\ge3$ 的无条件一致正向定理被定理 8.5f 的精确有理数反例否定**（反学习），但**条件化版本由定理 8.5g 给出**（$C>0$ 时正向前进）；$K=2$ 是无条件正向的特例。
- 定理 8.9 是 population 动力学；定理 8.12 是随机版本，但需要小步长条件。两者都不声称 a.s. 收敛或非收敛。
- 反例依赖共享策略（LLM 式参数共享）；标准 tabular MDP（每个 context 独立参数）不受影响，Mei et al. (2020, Theorem 4) 不受影响。
