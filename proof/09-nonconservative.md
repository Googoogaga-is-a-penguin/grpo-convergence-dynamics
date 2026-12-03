# 9. 非保守性：per-prompt std GRPO 不是任何目标的**欧氏**梯度流

> 本章给出一个**具体的三 action 计算**：per-prompt std GRPO 的 drift 场 $G$ 不是某个 $\Phi$ 的**欧氏**梯度。**但这不构成动力学障碍**：因为 $G=\kappa\nabla J$ 且 $\kappa>0$，ODE 轨迹与 $\nabla J$ 的欧氏梯度流只差**时间重参数化**，$V=J^*-J$ 是严格 Lyapunov 函数（$\dot V=-\kappa\|\nabla J\|^2<0$），$J$ 单调递增；标准的（时间重参数化后的）梯度流/极限集定理仍可套用。curl 只说明 $G$ 不能写成另一个目标 $\Phi$ 的欧氏梯度，**不说明算法不优化 $J$**。GradAlign（2602.21492）已给出同类反例（3 action、非二值 reward、expected normalized gradient 不是 $\nabla J$ 的标量倍）。  
> 这个结果不是 2607.00152 的精确有限 $G$ 恒等式的推论：后者给出单步梯度的**值**，本章讨论的是这个向量场在参数空间中的**可积性**（curl）。

## 9.1 设定

单个 prompt，$K=3$ 个动作，softmax 策略
$$
\pi_\theta(a)=\frac{e^{\theta_a}}{\sum_b e^{\theta_b}},\qquad \theta=(\theta_1,\theta_2,0),
$$
reward $r=(r_1,r_2,r_3)$，目标 $J(\theta)=\pi_\theta\cdot r$，方差
$$
\sigma^2(\theta)=\sum_a\pi_\theta(a)\big(r_a-J(\theta)\big)^2.
$$
population per-prompt std GRPO 的 drift 为
$$
G(\theta)=\left(1-\frac1G\right)\frac{\nabla J(\theta)}{\sigma(\theta)}
=:\kappa(\theta)\nabla J(\theta).
$$
（有限 $G$ 的样本 std 版本是 $\kappa_q=(1-1/G)\mathbb E[1/s]$；本章先对 population 版本证明非保守性，有限 $G$ 在 §9.4 数值验证。）

在二维坐标 $(\theta_1,\theta_2)$ 中，标量 curl 为
$$
\mathrm{curl}\,G=\partial_1G_2-\partial_2G_1.
$$
若 $G=\nabla\Phi$ 在某个开集上成立，则 $\mathrm{curl}\,G\equiv0$ 在该开集上成立（Schwarz 定理）。因此只要找到一点使 $\mathrm{curl}\,G\ne0$，就证明 $G$ 不是任何 $\Phi$ 的**欧氏**梯度。

## 9.2 精确 curl 公式

记 $d_a=r_a-J$，$\pi_a=\pi_\theta(a)$，并令
$$
\varepsilon_{12}=\pi_3,\quad
\varepsilon_{13}=-\pi_2,\quad
\varepsilon_{23}=\pi_1,\quad
\varepsilon_{ba}=-\varepsilon_{ab}.
$$
这是二维单纯形上的标准辛结构：$(e_a-\pi)\times(e_b-\pi)=\varepsilon_{ab}$（$e_a$ 是第 $a$ 个单位向量）。

**引理 9.1**（curl 公式） 对任意 reward $r$ 与任意 $\theta$，
$$
\mathrm{curl}\,G
=-\frac{C}{2\sigma^3}\,
N(\theta),
\qquad
C=1-\frac1G,
\qquad
N(\theta)=\sum_{a,b}\pi_a d_a^2\,\pi_b d_b\,\varepsilon_{ab}.
$$

**证明**：
$$
\nabla J=\sum_a\pi_a d_a(e_a-\pi),
\qquad
\nabla\sigma=\frac1{2\sigma}\sum_a\pi_a d_a^2(e_a-\pi),
$$
其中第二式用了 $\sum_a\pi_a(e_a-\pi)=0$。由 $\kappa=C/\sigma$，$\nabla\kappa=-(C/\sigma^2)\nabla\sigma$。于是
$$
\mathrm{curl}\,G
=\partial_1(\kappa\partial_2J)-\partial_2(\kappa\partial_1J)
=(\nabla\kappa\times\nabla J)_3
=-\frac{C}{\sigma^2}(\nabla\sigma\times\nabla J)_3.
$$
代入 $\nabla\sigma$ 与 $\nabla J$，并用 $(e_a-\pi)\times(e_b-\pi)=\varepsilon_{ab}$，得
$$
\mathrm{curl}\,G
=-\frac{C}{\sigma^2}\cdot\frac1{2\sigma}
\sum_{a,b}\pi_a d_a^2\pi_b d_b\,\varepsilon_{ab}
=-\frac{C}{2\sigma^3}N(\theta).\qquad\square
$$

## 9.3 精确反例（有理数）

取
$$
\pi=\left(\frac12,\frac14,\frac14\right),\qquad
r=\left(1,0,\frac12\right).
$$
对应 $\theta^\star=(\log2,0,0)$。则
$$
J=\frac12\cdot1+\frac14\cdot0+\frac14\cdot\frac12=\frac58,
\qquad
d=\left(\frac38,-\frac58,-\frac18\right),
$$
$$
\sigma^2=\frac12\cdot1^2+\frac14\cdot0^2+\frac14\cdot\left(\frac12\right)^2-J^2
=\frac{11}{64}.
$$
逐项计算 $N$：
$$
\begin{aligned}
N&=\pi_1d_1^2\,\pi_2d_2\,\varepsilon_{12}
+\pi_1d_1^2\,\pi_3d_3\,\varepsilon_{13}
+\pi_2d_2^2\,\pi_1d_1\,\varepsilon_{21}\\
&\quad+\pi_2d_2^2\,\pi_3d_3\,\varepsilon_{23}
+\pi_3d_3^2\,\pi_1d_1\,\varepsilon_{31}
+\pi_3d_3^2\,\pi_2d_2\,\varepsilon_{32}\\
&=-\frac{1}{128}\ne0.
\end{aligned}
$$
因此
$$
\mathrm{curl}\,G(\theta^\star)
=-\frac{C}{2(11/64)^{3/2}}\left(-\frac1{128}\right)
=\frac{C}{256(11/64)^{3/2}}>0.
$$
由连续性，$\mathrm{curl}\,G\ne0$ 在 $\theta^\star$ 的一个邻域内成立。

**定理 9.2**（非保守性） 在上述单 prompt、3 action、$r=(1,0,1/2)$ 的设定下，population per-prompt std GRPO 的 drift $G$ 在 $\theta^\star$ 的某个邻域内**不是梯度场**。因此不存在定义在该邻域上的目标 $\Phi$ 使 $\nabla\Phi=G$；算法不是任何目标的**欧氏**梯度流。

**证明**：引理 9.1 给出 $\mathrm{curl}\,G(\theta^\star)>0$；curl 是连续函数，故在邻域内非零。若 $G=\nabla\Phi$ 且 $\Phi$ 二阶连续可微，则 $\mathrm{curl}\,G\equiv0$，矛盾。$\square$

**注 9.3（与镜像对抵消的关系）** 第 8 章的镜像对抵消是“drift $=0$”的**零点**不可能性；本章是“drift 非零但不可积”的**结构**不可能性。两者独立：即使去掉镜像结构、只留一个 prompt，非保守性仍然成立。因此“per-prompt std 是良性预条件/自适应步长”的解释在**可积性**层面就是错的，而不只是在多 prompt 聚合层面。

**注 9.4（有限 $G$ 版本）** 对 **leave-one-out** 样本 std，drift 可写成 $\kappa_G(\theta)\nabla J(\theta)$，其中 $\kappa_G=(1-1/G)\mathbb E[1/s_{-i}]$ 是 $\theta$ 的函数；只要 $\kappa_G$ 不是 $J$ 的函数，同样的 curl 公式（把 $C/\sigma$ 换成 $\kappa_G$）就给出非零 curl。**full-group** 样本 std 的 drift 还含自引用项，不严格等于 $\kappa_G\nabla J$；数值上（`experiments/verify_nonconservative.py`），$G=2,4,6,8$、$\delta=0,10^{-3}$ 的 full-group 样本 std 在同一 $\theta^\star$ 的 curl 均非零（$0.062$–$0.0907$）。本文不声称对所有 $G$ 的解析证明，但 population 版本已经足够否定“梯度流”解释。

## 9.4 数值验证

`experiments/verify_nonconservative.py` 做三件事：

1. 用 `fractions.Fraction` 精确计算 $N=-1/128$；
2. 用中心差分计算 $\mathrm{curl}\,G$ 在 $\theta^\star$ 的值，与精确公式 $\frac{C}{256(11/64)^{3/2}}$ 比较；
3. 对 $G=2,4,6,8$ 的有限 $G$ 样本 std（$\delta=0$ 与 $\delta=10^{-3}$）数值计算 curl，确认非零。

数值结果见 `experiments/nonconservative_results.md`。

## 9.6 正向对照：单 prompt 的时间重参数化

**定理 9.3**（time-change） 单 prompt、$\sigma(\theta)>0$、population per-prompt std drift $G=\kappa\nabla J$，$\kappa=(1-1/G)/\sigma>0$。设 $\theta(t)$ 解 $\dot\theta=G(\theta)$，定义
$$
\tau(t)=\int_0^t\kappa(\theta(s))\,ds.
$$
则 $\theta(\tau)$ 是未标准化梯度流 $\dot\theta=\nabla J(\theta)$ 的轨迹；两者只差严格递增的时间重参数化。因此（在轨迹存在的时间内）**极限集相同**：per-prompt std 不改变单 prompt 的稳定点集，只改变到达速度。时钟速率为 $(1-1/G)/\sigma(\theta(t))$；$\sigma$ 小的地方更快，$\sigma$ 大的地方更慢。

**证明**：$\tau'(t)=\kappa(\theta(t))>0$，且
$$
\frac{d\theta}{d\tau}
=\frac{\dot\theta}{\tau'}
=\frac{\kappa\nabla J}{\kappa}
=\nabla J.
$$
时间重参数化不改变轨迹的几何和极限集。$\square$

**推论 9.4**（唯一的退化） 当 $\kappa(\theta^\star)=0$（即第 8 章镜像对的平衡混合）时，$\tau$ 停摆，轨迹不再与 $\nabla J$ 的梯度流相同；这正是“精确卡死”的几何来源。除此之外（$\kappa>0$），单 prompt 的 per-prompt std 是**良性的时间重参数化**，不是不同的目标。

**与多 prompt 的对比**：多 prompt 的 drift 是 $\sum_q\mu_q\kappa_q\nabla J_q$，一般不是任何标量乘 $\nabla J$（缺陷律的 $D/B$ 只在镜像对上是标量），所以时间重参数化论证**不适用于 batch**；失败发生在聚合层，不在单 prompt 层。

## 9.5 意义与边界

- **没有动力学后果**：$G=\kappa\nabla J$，$\kappa>0$，ODE 是 $\nabla J$ 梯度流的时间重参数化；$V=J^*-J$ 是严格 Lyapunov 函数（$\dot V=-\kappa\|\nabla J\|^2<0$），$J$ 单调递增。极限集/收敛定理仍适用；curl 只否定“$G$ 是另一个 $\Phi$ 的**欧氏**梯度”，不否定“$J$ 被优化”。
- **与 2607.00152 的关系**：该文的精确有限 $G$ 恒等式给出单步梯度的值；本章的 curl 是该向量场在参数空间中的可积性障碍，不是该恒等式的推论。
- **与 global-std 的对比**：两者都是 $G=\kappa\nabla J$ 且 $\kappa>0$；per-prompt std 的 $\kappa(\theta)$ 只改变**时间参数化**，不改变轨迹/极限集。因此非保守性**不是**两者的动力学结构分离；区别只是 $\kappa$ 的常数 vs $\theta$-依赖（影响有限步速度/偏差），不是优化目标或收敛性的区别。
- **二值 reward 的限制**：在 RLVR 的标准二值 reward 下，测试的单/多 prompt 例子 curl 均为零（数值）；本章例子 $r=(1,0,1/2)$ 是非二值的。因此非保守性不适用于标准二值 RLVR；多 prompt 非保守性只有数值验证。
- **边界**：population 版本严格证明；有限 $G$ 样本 std 是数值验证，未给出对所有 $G$ 的解析 curl 公式。3 action 是最小维度；2 action 时参数空间一维，任何场都保守，非保守性不可见。
