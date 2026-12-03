# Proof 26 — 函数逼近 GRPO 的吸引力盆、普适 $(H)$ 障碍、空隙恢复与多维坍缩锥

> **对应校验脚本**：[`r33_fa_basins_cones.py`](../experiments/r33_fa_basins_cones.py)（输出记录于 [`r33_fa_basins_cones.out`](../experiments/r33_fa_basins_cones.out)）。
> 本文档将 tabular 吸引力盆（[Proof 14](./14-safety-cone.md)、[Proof 20](./20-k4-shell.md)、[Proof 22](./22-c1-tightening.md)）、全局二元抗衡势函数与反例锥（[Proof 15](./15-sample-bias.md)、[W4](./../goal/proof/w4-c2-extensions.md)）推广到 **特征预处理 / 线性化神经 softmax**、**任意 $(K,d)$ 上下文二元特征线性 softmax** 以及 **异偏置不同策略上下文线性 softmax**。

---

## 26.1 特征预处理与线性化神经 Softmax（等相关不变性、普适 $(H)$ 障碍、B&B 空隙恢复与全图盆地）

考虑共享动作特征映射 $\Phi \in \mathbb{R}^{K \times d}$（第 $c$ 行为特征 $\phi(c)^\top \in \mathbb{R}^d$，$c \in \mathcal{A}$，$|\mathcal{A}|=K \ge 3$）及线性/线性化神经 logit 参数化：
$$
z_c(\theta) = z_c^{(0)} + \langle \phi(c), \theta - \theta_0 \rangle, \qquad \pi_\theta(c) = \frac{e^{z_c(\theta)}}{\sum_{d\in\mathcal{A}} e^{z_d(\theta)}}.
$$
在 one-hot 上下文奖励族（$q \in \mathcal{A}$，权重 $\mu_q > 0$，$\sum_q \mu_q = 1$，$r_q(c)=\mathbf{1}[c=q]$）与批大小 $G \ge 2$ 下，总体（期望近似）GRPO 更新对参数 $\theta$ 满足 $\dot{\theta} = P\Phi^\top F_{\mathrm{tab}}(\pi_\theta)$（其中 $P \succ 0$ 为任意对角或对称正定预条件子；标准梯度流取 $P=I_d$），从而诱导出 logit 空间精确闭合 ODE：
$$
\dot{z} = G_\Phi F_{\mathrm{tab}}(\pi), \qquad G_\Phi := \Phi P \Phi^\top \in \mathbb{R}^{K \times K}\ (\text{标准流为 } G_\Phi=\Phi\Phi^\top),
$$
其中 $F_{\mathrm{tab}}(\pi)_c = \kappa_G \sum_{q\in\mathcal{A}} \mu_q \frac{\pi_c(\delta_{cq}-\pi_q)}{\sqrt{\pi_q(1-\pi_q)}}$。固定最坏动作 $a \in \mathcal{A}$（不失一般性可令坐标首项为 $a$），采用全图单形坐标 $\pi_a = 1-\varepsilon$、$\pi_b = \varepsilon y_b$（$\varepsilon \in (0,1)$，$y \in \Delta_{K-1} := \{y \in \mathbb{R}_{\ge 0}^{K-1}: \sum_{b\neq a} y_b = 1\}$），并记归一化速度矢量与方向矢量：
$$
\hat{v}(\varepsilon, y) := \frac{F_{\mathrm{tab}}(\pi)}{\kappa_G \sqrt{\varepsilon}}, \qquad u(y) := (1, -y)^\top \in \mathbb{R}^K \ (\text{第 } a \text{ 分量为 } 1,\ \text{第 } b\neq a \text{ 分量为 } -y_b).
$$
直接展开 $F_{\mathrm{tab}}(\pi)/\kappa_G$ 可得精确分量表达式（记 $T(\varepsilon,y) := \sum_{b\neq a} \mu_b \sqrt{\frac{y_b}{1-\varepsilon y_b}}$ 与 $C(\varepsilon,y) := \mu_a\sqrt{1-\varepsilon} + \varepsilon T(\varepsilon,y)$）：
$$
\hat{v}_a(\varepsilon, y) = \mu_a\sqrt{1-\varepsilon} - (1-\varepsilon) T(\varepsilon, y), \qquad
\hat{v}_b(\varepsilon, y) = \mu_b\sqrt{\frac{y_b}{1-\varepsilon y_b}} - y_b C(\varepsilon, y) \quad (b \neq a),
$$
以及简洁的跨提示和形式：
$$
\hat{v}(\varepsilon, y) = \mu_a\sqrt{1-\varepsilon}\, u(y) + \sum_{b\neq a} \mu_b \sqrt{\frac{y_b}{1-\varepsilon y_b}}\,(e_b - \pi). \tag{26.1}
$$
由此给出一般预条件流下的最坏动作残余质量演化：
$$
\dot{\pi}_a = (G_\Phi F_{\mathrm{tab}}(\pi))_a \pi_a - \pi_a \sum_{c\in\mathcal{A}} \pi_c (G_\Phi F_{\mathrm{tab}}(\pi))_c = \pi_a \big[(G_\Phi F_{\mathrm{tab}})_a - \pi^\top G_\Phi F_{\mathrm{tab}}\big].
$$
代入 $\pi_a = 1-\varepsilon$、$\pi_b = \varepsilon y_b$（故 $e_a - \pi = \varepsilon u(y)$）并消去因子 $\varepsilon^{3/2}$，令
$$
g_G(\varepsilon, y) := -\frac{\dot{\varepsilon}}{\varepsilon^{3/2}} = +\frac{\dot{\pi}_a}{\varepsilon^{3/2}} = \kappa_G (1-\varepsilon)\, u(y)^\top G_\Phi \hat{v}(\varepsilon, y), \qquad \Lambda_G(y) := g_G(0, y) = \kappa_G\, u(y)^\top G_\Phi \hat{v}(0, y). \tag{26.2}
$$
对任意对称矩阵 $G_\Phi \in \mathbb{R}^{K\times K}$，可正交分解为等相关基底与对称扰动：
$$
G_\Phi = \alpha I_K + \rho \mathbf{1}\mathbf{1}^\top + E, \qquad \alpha > 0,\ \rho \in \mathbb{R},\ E = E^\top \in \mathbb{R}^{K\times K}.
$$
回忆常数 $M_\Lambda^{(a)} := \sqrt{1.05}\,\|\mu_{-a}\|_2$（[定理 22.2](./22-c1-tightening.md)），并定义特征扰动常数与判别阈值：
$$
B_\Phi(\mu) := \sqrt{\mu_a^2 + \frac{K-1}{K}\max_{b\neq a}\mu_b^2}, \qquad \varepsilon_{\mathrm{crit}}(\mu, G_\Phi) := \frac{\alpha(\mu_a - M_\Lambda^{(a)}) - \|E\|_2 B_\Phi(\mu)}{\alpha\big(\mu_a - \frac{1}{2} M_\Lambda^{(a)}\big)}.
$$

**定理 26.1（特征预处理与线性化神经 Softmax 的 $(H)$ 障碍与全图收敛盆）** 设 $K \ge 3$，特征或神经切线核矩阵为 $G_\Phi = \alpha I_K + \rho\mathbf{1}\mathbf{1}^\top + E$（$E=E^\top$）。则下列五项成立：

**(a)（$\sigma$-解耦与等相关不变性）**
1. 批尺度常数 $\kappa_G$ 对不同特征通道完全均匀缩放：将标准差尺度/批大小 $G$ 替换为任意 $G' \ge 2$，仅将时间流速整体乘以 $\kappa_{G'}/\kappa_G$，不改变 $(z, \pi)$ 空间中的相轨迹；
2. 若 $E = 0$（即特征相关性完全均匀，$G_\Phi = \alpha I_K + \rho\mathbf{1}\mathbf{1}^\top$，含任意偏置或共轭基线平移特征 $\langle \phi(c), \phi(c')\rangle = \alpha\delta_{cc'} + \rho$），则精确恒等式
$$
\Pi(\pi) G_\Phi F_{\mathrm{tab}}(\pi) = \alpha\, \Pi(\pi) F_{\mathrm{tab}}(\pi) \qquad (\Pi(\pi) := \mathrm{diag}(\pi) - \pi\pi^\top)
$$
在全单形上处处成立（即平移与均匀相关性 $\rho\mathbf{1}\mathbf{1}^\top$ 仅产生规范平移，对概率流完全隐身）；一般地，
$$
g_G(\varepsilon, y) = \alpha\, g_{\mathrm{tab}}(\varepsilon, y) + \kappa_G(1-\varepsilon)\, u(y)^\top E \hat{v}(\varepsilon, y). \tag{26.3}
$$

**(b)（特征不变的普适 $(H)$ 障碍）** 取非退化特征方向 $y^\circ \in \Delta_{K-1}$，定义 $y^\circ_b := \frac{\mu_b^2}{\|\mu_{-a}\|_2^2}$（$b\neq a$）。则在全单形边界 $\varepsilon \to 0^+$ 处，
$$
\hat{v}(0, y^\circ) = (\mu_a - \|\mu_{-a}\|_2)\, u(y^\circ). \tag{26.4}
$$
因而对**任意**对称矩阵 $G_\Phi$（无论 $\Phi$ 是否病态正交、无论加了何种预处理 $P$），边界阻尼系数在 $y^\circ$ 处恒为：
$$
\Lambda_G(y^\circ) = \kappa_G (\mu_a - \|\mu_{-a}\|_2)\, u(y^\circ)^\top G_\Phi u(y^\circ). \tag{26.5}
$$
特别地，只要特征方向 $u(y^\circ)^\top G_\Phi u(y^\circ) > 0$（对正定 $G_\Phi \succ 0$ 自动恒正），当 $(H)$ 违背（$\mu_a < \|\mu_{-a}\|_2$）时必有 $\Lambda_G(y^\circ) < 0$；于是开邻域 $(1-\varepsilon_0, y_0)$ 邻近 $(1, y^\circ)$ 中的轨迹不可能保持在最坏动作冻结区收敛到 $\pi_a=1$（至少沿该方向受排斥，边界锁死必然失败）。反之若 $G_\Phi$ 可逆且 $(H)$ 边界恰好取等或微弱违背，该障碍点随 $\mu_a - \|\mu_{-a}\|_2$ 精准变号。

**(c)（非正交扰动的零计算机辅助全图上界）** 若条件 $(H)$ 成立（即 $\|\mu_{-a}\|_2 \le \mu_a$），则对**一切** $\varepsilon \in [0, 1)$、$y \in \Delta_{K-1}$ 与对称矩阵 $E$，均有纯解析上界：
$$
\frac{(1-\varepsilon)|u(y)^\top E \hat{v}(\varepsilon, y)|}{1+\|y\|_2^2} \le \|E\|_2 \sqrt{1-\varepsilon}\, B_\Phi(\mu). \tag{26.6}
$$

**(d)（$(H)\setminus(H_\Lambda)$ 空隙中的预处理恢复：严格区间分支定界证书）** 在 tabular 流（$G_\Phi=I_K$）失效的理论空隙 $\mu_a \in \big(\|\mu_{-a}\|_2,\, \sqrt{1.05}\|\mu_{-a}\|_2\big)$ 内，存在严格满足 $(H)$ 却对 tabular 流产生负漂移（$\min_{y\in\Delta_{K-1}}\Lambda_{\mathrm{tab}}(y) < 0$）的实例（例如 $K=3$、$\mu=(426/1000,\, 374/1000,\, 200/1000)$ 在 $y_1=7033/10000$ 处）；而合理选择特征/预条件矩阵 $G_\Phi$（例如 $G_\Phi = \mathrm{diag}(1,\, 3/10,\, 3/2)$，$G=8$）可在不改变任何奖励分布的情况下将全单形边界系数整体拉回严格正区间 $\min_{y\in\Delta_{K-1}}\Lambda_G(y) > 0$，并通过 50 位区间分支定界与无抵消二维证书将全图区域 $[0,\varepsilon_{\mathrm{cert}}]\times \Delta_{K-1}$ 上的 $g_G(\varepsilon, y)$ 严格下界化。

**(e)（全局全图吸引力盆与 $O(t^{-2})$ 冻结率）** 假设 $\varepsilon_{\mathrm{crit}}(\mu, G_\Phi) > 0$（充分条件为 $\alpha \mu_a > \alpha M_\Lambda^{(a)} + \|E\|_2 B_\Phi(\mu)$，从而自动蕴含 $(H)$）。则对**一切**满足 $\pi_a(\theta(0)) > 1 - \varepsilon_{\mathrm{crit}}(\mu, G_\Phi)$ 的初始策略（对应全图区域 $\{(\varepsilon, y) : 0 < \varepsilon < \varepsilon_{\mathrm{crit}}(\mu, G_\Phi),\ y \in \Delta_{K-1}\}$，对 $y$ 没有任何形状限制），$\varepsilon(t) = 1-\pi_a(\theta(t))$ 严格单调递减趋于 $0$（收敛到 $\pi_a=1$ 的纯最坏动作策略）；且只要残余比例 $y(t) \to y_\infty$（或对边界下界 $\Lambda_{G,\min} := \inf_{y\in\Delta_{K-1}}\Lambda_G(y) > 0$），皆满足多项式级慢速冻结：
$$
\varepsilon(t) \le \left(\varepsilon(0)^{-1/2} + \frac{c_-}{2} t\right)^{-2} = O(t^{-2}), \qquad c_- := \inf_{0<\varepsilon<\varepsilon_0,\, y\in\Delta_{K-1}} g_G(\varepsilon, y) > 0,
$$
并在极限方向存在时满足精确首阶渐近 $t^2\varepsilon(t) \to 4/\Lambda_G(y_\infty)^2$。

**证明**：
- **(a)** 对任意概率向量 $\pi \in \Delta_K$ 与上下文奖励 $r_q$，$F_{\mathrm{tab}}(\pi) = \kappa_G \sum_{q} \mu_q \frac{\pi \odot (r_q - J_q \mathbf{1})}{\sigma_q}$。首先 $\kappa_G$ 对 $F_{\mathrm{tab}}$ 的全体坐标公因子提出，立即得到流方程 $\dot z = G_\Phi F_{\mathrm{tab}}(\pi)$ 关于时间的纯常数重参数化不变性。其次对全 $1$ 向量 $\mathbf{1}$，有 $\mathbf{1}^\top F_{\mathrm{tab}}(\pi) = \kappa_G \sum_q \mu_q \frac{\sum_c \pi_c r_q(c) - J_q \sum_c \pi_c}{\sigma_q} = 0$。于是 $(\alpha I_K + \rho\mathbf{1}\mathbf{1}^\top) F_{\mathrm{tab}}(\pi) = \alpha F_{\mathrm{tab}}(\pi)$。再结合 $\Pi(\pi) = \mathrm{diag}(\pi)-\pi\pi^\top$，即证 $\Pi(\pi) G_{\mathrm{eq}} F_{\mathrm{tab}}(\pi) = \alpha \Pi(\pi) F_{\mathrm{tab}}(\pi)$。将 $G_\Phi = \alpha I_K + \rho\mathbf{1}\mathbf{1}^\top + E$ 代入 (26.2) 中 $g_G(\varepsilon, y) = \kappa_G (1-\varepsilon) u(y)^\top G_\Phi \hat{v}(\varepsilon, y)$（注意 $u(y)^\top \mathbf{1} = 1 - \sum_{b\neq a} y_b = 0$，或 $\mathbf{1}^\top \hat{v} = 0$），立即拆出 (26.3)。
- **(b)** 在 (26.1) 或 $\hat v$ 坐标表达式中令 $\varepsilon \to 0^+$，由于 $1-\varepsilon y_b \to 1$，$T(0, y) = \sum_{b\neq a}\mu_b \sqrt{y_b}$ 且 $C(0, y) = \mu_a$，故
$$
\hat{v}_a(0, y) = \mu_a - \sum_{b\neq a} \mu_b\sqrt{y_b}, \qquad \hat{v}_b(0, y) = \mu_b\sqrt{y_b} - \mu_a y_b \quad (b\neq a).
$$
代入 $y = y^\circ$，其中 $\sqrt{y^\circ_b} = \frac{\mu_b}{\|\mu_{-a}\|_2}$，立得
$$
\hat{v}_a(0, y^\circ) = \mu_a - \frac{\sum_{b\neq a}\mu_b^2}{\|\mu_{-a}\|_2} = \mu_a - \|\mu_{-a}\|_2,
$$
$$
\hat{v}_b(0, y^\circ) = \frac{\mu_b^2}{\|\mu_{-a}\|_2} - \mu_a \frac{\mu_b^2}{\|\mu_{-a}\|_2^2} = -(\mu_a - \|\mu_{-a}\|_2) y^\circ_b.
$$
对照 $u(y^\circ)_a = 1$ 与 $u(y^\circ)_b = -y^\circ_b$，即得向量恒等式 (26.4)。再代入 (26.2) 即得 $\Lambda_G(y^\circ) = \kappa_G (\mu_a - \|\mu_{-a}\|_2) u(y^\circ)^\top G_\Phi u(y^\circ)$，对一切矩阵 $G_\Phi$ 成立。若 $\mu_a < \|\mu_{-a}\|_2$ 且 $u(y^\circ)^\top G_\Phi u(y^\circ) > 0$，则由连续性，存在 $(0, y^\circ)$ 的相对开邻域 $U_0 \subset [0,1)\times\Delta_{K-1}$ 使得 $g_G(\varepsilon, y) < 0$ 处处成立，即 $\dot{\varepsilon} > 0$，故进入 $U_0 \cap \{\varepsilon > 0\}$ 的轨道必被排斥出 $U_0$ 而不可能按 $(\varepsilon, y) \to (0, y^\circ)$ 冻结。
- **(c)** 设 $\|\mu_{-a}\|_2 \le \mu_a$（条件 $(H)$ 成立），$\varepsilon \in [0, 1)$，$y \in \Delta_{K-1}$。记 $S_2 := \|y\|_2^2 = \sum_{b\neq a} y_b^2$。首先由 $1 - \varepsilon y_b \ge 1 - \varepsilon > 0$ 与 Cauchy-Schwarz 不等式，
$$
T(\varepsilon, y) = \sum_{b\neq a}\mu_b\sqrt{\frac{y_b}{1-\varepsilon y_b}} \le \frac{1}{\sqrt{1-\varepsilon}}\sum_{b\neq a}\mu_b\sqrt{y_b} \le \frac{\|\mu_{-a}\|_2}{\sqrt{1-\varepsilon}}\sqrt{\sum_{b\neq a} y_b} = \frac{\|\mu_{-a}\|_2}{\sqrt{1-\varepsilon}} \le \frac{\mu_a}{\sqrt{1-\varepsilon}}.
$$
由此同时导出两项基础非负界：
1. $0 \le (1-\varepsilon) T(\varepsilon, y) \le \mu_a \sqrt{1-\varepsilon}$，故 $0 \le \hat{v}_a(\varepsilon, y) = \mu_a\sqrt{1-\varepsilon} - (1-\varepsilon)T \le \mu_a\sqrt{1-\varepsilon}$，即 $(1-\varepsilon)\hat{v}_a^2 \le (1-\varepsilon)^2 \mu_a^2 \le \mu_a^2$；
2. $0 \le C(\varepsilon, y) = \mu_a\sqrt{1-\varepsilon} + \varepsilon T \le \mu_a\sqrt{1-\varepsilon} + \frac{\varepsilon\mu_a}{\sqrt{1-\varepsilon}} = \frac{\mu_a}{\sqrt{1-\varepsilon}}$，故 $(1-\varepsilon) C(\varepsilon, y)^2 \le \mu_a^2$。

对每个 $b \neq a$，记 $r_b := \mu_b\sqrt{\frac{y_b}{1-\varepsilon y_b}} \ge 0$。由于 $\hat{v}_b = r_b - y_b C$ 且 $r_b, y_b C \ge 0$，有交叉项 $-2 r_b y_b C \le 0$，从而 $\hat{v}_b^2 \le r_b^2 + y_b^2 C^2$。关于 $b\neq a$ 求和并乘以 $(1-\varepsilon)$：
$$
(1-\varepsilon)\|\hat{v}(\varepsilon, y)\|_2^2 \le (1-\varepsilon)\hat{v}_a^2 + (1-\varepsilon)C^2\sum_{b\neq a}y_b^2 + (1-\varepsilon)\sum_{b\neq a}r_b^2 \le \mu_a^2 (1 + S_2) + \sum_{b\neq a}\mu_b^2\frac{(1-\varepsilon)y_b}{1-\varepsilon y_b}.
$$
又因 $y_b \in [0, 1]$ 与 $\varepsilon \in [0, 1)$ 给出 $1-\varepsilon y_b \ge 1-\varepsilon$，故 $\frac{(1-\varepsilon)y_b}{1-\varepsilon y_b} \le y_b$，进而
$$
\sum_{b\neq a}\mu_b^2 \frac{(1-\varepsilon)y_b}{1-\varepsilon y_b} \le \sum_{b\neq a}\mu_b^2 y_b \le \Big(\max_{b\neq a}\mu_b^2\Big)\sum_{b\neq a}y_b = \max_{b\neq a}\mu_b^2.
$$
再对 $\sum_{b\neq a} y_b = 1$ 应用 Cauchy-Schwarz 得 $S_2 = \sum_{b\neq a}y_b^2 \ge \frac{1}{K-1}$，即 $\frac{1}{1+S_2} \le \frac{K-1}{K}$。于是两端同除以 $1+S_2$ 得到：
$$
\frac{(1-\varepsilon)\|\hat{v}(\varepsilon, y)\|_2^2}{1+\|y\|_2^2} \le \mu_a^2 + \frac{1}{1+S_2}\max_{b\neq a}\mu_b^2 \le \mu_a^2 + \frac{K-1}{K}\max_{b\neq a}\mu_b^2 = B_\Phi(\mu)^2.
$$
最后因 $\|u(y)\|_2 = \sqrt{1+\|y\|_2^2}$，由 Cauchy-Schwarz 与谱范数定义直接完成 (26.6)：
$$
\frac{(1-\varepsilon)|u(y)^\top E \hat{v}(\varepsilon, y)|}{1+\|y\|_2^2} \le \|E\|_2 \sqrt{1-\varepsilon}\cdot \frac{\sqrt{1-\varepsilon}\|\hat{v}(\varepsilon,y)\|_2}{\sqrt{1+\|y\|_2^2}} \le \|E\|_2\sqrt{1-\varepsilon}\, B_\Phi(\mu).
$$
- **(d)** 按 50 位向外舍入区间算术 `mpmath.iv` 执行一维分支定界（B&B）与二维无相消差商上界：将 $g_G(\varepsilon, y) = \Lambda_G(y) + \varepsilon\,\delta g_G(\varepsilon, y)$ 利用恒等式 $\sqrt{1-\varepsilon}-1 = -\frac{\varepsilon}{1+\sqrt{1-\varepsilon}}$ 与 $(1-\varepsilon y_b)^{-1/2}-1 = \frac{\varepsilon y_b}{\sqrt{1-\varepsilon y_b}(1+\sqrt{1-\varepsilon y_b})}$ 改写为全盒上连续无奇异分母的 $\delta g_G(\varepsilon, y)$（见 [`r33_fa_basins_cones.py`](../experiments/r33_fa_basins_cones.py) 第 278–332 行）。由此对 $K=3$ 反例 $\mu=(426/1000,\, 374/1000,\, 200/1000)$（tabular 边界在 $y_1=7033/10000$ 处严格为负）及预条件 $G_\Phi=\mathrm{diag}(1,\, 3/10,\, 3/2)$，$G=8$ 给出严格正向认证，详列见 §26.1.1。
- **(e)** 由 (26.2) 与 (26.3)，将 $g_G(\varepsilon, y)$ 除以 $\kappa_G(1+S_2)\sqrt{1-\varepsilon}$：
$$
\frac{g_G(\varepsilon, y)}{\kappa_G(1+S_2)\sqrt{1-\varepsilon}} = \alpha\left[\mu_a(1-\varepsilon) - \frac{1}{1+S_2}\sum_{b\neq a}\mu_b\sqrt{\frac{1-\varepsilon}{1-\varepsilon y_b}}\sqrt{y_b}\big[(1+y_b)-\varepsilon(1+S_2)\big]\right] + \frac{\sqrt{1-\varepsilon}\, u(y)^\top E \hat{v}(\varepsilon, y)}{1+S_2}.
$$
考察第二项中的逐坐标因子：由于 $S_2 = \sum_{c\neq a} y_c^2 \ge y_b^2$，恒有
$$
1 + S_2 - y_b(1+y_b) \ge 1 + y_b^2 - y_b - y_b^2 = 1 - y_b \ge 0 \implies \frac{1+S_2}{1+y_b} \ge y_b.
$$
因此只要 $(1+y_b) - \varepsilon(1+S_2) > 0$，就有 $0 < 1 - \varepsilon\frac{1+S_2}{1+y_b} \le 1 - \varepsilon y_b \le \sqrt{1-\varepsilon y_b}$（若括号 $\le 0$ 则下界直接成立）。结合 $\sqrt{1-\varepsilon} \le 1 - \frac{\varepsilon}{2}$ 与[定理 22.2](./22-c1-tightening.md) 的 $M_\Lambda^{(a)}$ 界 $\frac{\sum_{b\neq a}\mu_b\sqrt{y_b}(1+y_b)}{1+S_2} \le \sqrt{1.05}\|\mu_{-a}\|_2 = M_\Lambda^{(a)}$，可得：
$$
\frac{1}{1+S_2}\sum_{b\neq a}\mu_b\sqrt{\frac{1-\varepsilon}{1-\varepsilon y_b}}\sqrt{y_b}\big[(1+y_b)-\varepsilon(1+S_2)\big] \le \left(1 - \frac{\varepsilon}{2}\right) M_\Lambda^{(a)}.
$$
联立 (26.6) 两端同除 $\sqrt{1-\varepsilon}$，即得全图正定下界：
$$
\frac{g_G(\varepsilon, y)}{\kappa_G(1+S_2)\sqrt{1-\varepsilon}} \ge \alpha\left[(1-\varepsilon)\mu_a - \left(1-\frac{\varepsilon}{2}\right)M_\Lambda^{(a)}\right] - \|E\|_2 B_\Phi(\mu). \tag{26.7}
$$
令 (26.7) 右端线性函数在 $\varepsilon = \varepsilon_{\mathrm{crit}}(\mu, G_\Phi)$ 处为零，即得 $\varepsilon_{\mathrm{crit}}(\mu, G_\Phi) = \frac{\alpha(\mu_a - M_\Lambda^{(a)}) - \|E\|_2 B_\Phi(\mu)}{\alpha(\mu_a - \frac{1}{2}M_\Lambda^{(a)})}$。在 $0 < \varepsilon < \varepsilon_{\mathrm{crit}}(\mu, G_\Phi)$ 内 (26.7) 右端严格为正，从而 $g_G(\varepsilon, y) > 0$ 即 $\dot{\varepsilon} = -\varepsilon^{3/2} g_G(\varepsilon, y) < 0$。故区间 $(0, \varepsilon(0)]$ 为流的前向不变集，$\varepsilon(t)$ 严格单调下降；由于在任何闭子区间 $[\delta, \varepsilon(0)]$ 上 $\varepsilon^{3/2}g_G(\varepsilon,y)$ 有严格正常数下界，$\varepsilon(t) \to 0$。进而在紧集 $[0,\varepsilon(0)]\times\Delta_{K-1}$ 上由正下界 $c_- > 0$ 对 $\dot{\varepsilon} \le -c_- \varepsilon^{3/2}$ 积分给出 $\varepsilon(t) \le (\varepsilon(0)^{-1/2} + \frac{c_-}{2}t)^{-2}$；若 $y(t) \to y_\infty$，则由 $\dot{\varepsilon}/\varepsilon^{3/2} \to -\Lambda_G(y_\infty)$ 得 $\lim_{t\to\infty} \varepsilon(t)^{-1/2}/t = \Lambda_G(y_\infty)/2$，即 $t^2\varepsilon(t) \to 4/\Lambda_G(y_\infty)^2$。$\square$

#### 26.1.1 符号与数值核对（逐字摘自 `r33_fa_basins_cones.out`）
- **Sympy 精确恒等式（S1）**：`Sympy K=3: equicorrelated, g_G decomposition, and universal (H) barrier residuals == 0 [PASS]`；`Sympy K=4: equicorrelated, g_G decomposition, and universal (H) barrier residuals == 0 [PASS]`。
- **10,000 次随机实证（S1）**：`10,000 random trials elementary B_Phi bound min(rhs - lhs) = 1.238e-01 >= 0 [PASS]`。
- **全图盆地与 $O(t^{-2})$ ODE 验证（S1）**：
  - `K3_witness: ||E||_2=0.0500, eps_crit(mu,G)=0.325759, from 0.98*eps_crit -> t=2000: eps=2.893e-05, t^2*eps=115.726 vs 4/Lam_G^2=117.347 [PASS]`；
  - `K4_wide: ||E||_2=0.0400, eps_crit(mu,G)=0.513614, from 0.98*eps_crit -> t=2000: eps=1.653e-05, t^2*eps=66.121 vs 4/Lam_G^2=66.687 [PASS]`。
- **空隙恢复 50 位 B&B 证书（S2，$\mu=(426/1000, 374/1000, 200/1000)$，$G=\mathrm{diag}(1, 3/10, 3/2)$，$G=8$）**：
  - `1D B&B certified min_{y in [0,1]} Lambda_G(y) in [[0.001934841166756944266665783360152930053286522663428241124, 0.001934841166756944266665783360152930053286522663428241124], [0.001938334287931326961835246095107027014334652658876225341, 0.001938334287931326961835246095107027014334652658876225341]] > 0 (boxes=2000) [CERTIFIED]`；
  - `Tabular ref at y=7033/10000: Lambda_tab in [[-0.001124305338582091933519431385061961696812162515913474654, -0.001124305338582091933519431385061961696812162515913474654], [-0.001124305338582091933519431385061961696812157812659056095, -0.001124305338582091933519431385061961696812157812659056095]] < 0`；
  - `2D cancellation-free B&B certified whole chart [0, [0.005000000000000000000000000000000000000000000006, 0.005000000000000000000000000000000000000000000006]]x[0, 1]: sup|delta_g_G| <= [0.2101593991485462001771207790430588773619786395680346055, 0.2101593991485462001771207790430588773619786395680346055], inf g_G >= [0.0008840441710142132657801794649376356664766294643271096997, 0.0008840441710142132657801794649376356664766294643271123098] > 0 [CERTIFIED]`。

---

## 26.2 任意 $(K,d)$ 上下文二元特征线性 Softmax：守恒势函数、非正交坍缩锥与精确 Poisson $1/G$ 标度

考虑 $K \ge 1$ 个二元 $\{0,1\}$ 奖励提示，特征化线性 logit 为 $z_q(\theta) = \langle \theta, \phi_q\rangle + b_q$（$\theta, \phi_q \in \mathbb{R}^d$，$b_q \in \mathbb{R}$），成功率 $p_q(\theta) = \sigma(z_q(\theta))$。有限批大小 $G \ge 2$ 与标准差正则化参数 $\delta \ge 0$ 下，组内 $m$ 次成功（$\hat{p}_m := m/G$，群内标准差 $s_m := \sqrt{\hat{p}_m(1-\hat{p}_m)}$）产生的样本均值相对估计量为：
$$
\bar{g}_q^{(S)}(m) = \frac{1}{G}\left[m \frac{1-\hat{p}_m}{s_m+\delta}(1-p_q) + (G-m)\frac{-\hat{p}_m}{s_m+\delta}(-p_q)\right]\phi_q = \frac{\hat{p}_m(1-\hat{p}_m)}{s_m+\delta}\phi_q \quad (1 \le m \le G-1),
$$
全一致样本 $m\in\{0,G\}$ 贡献为 $0$。对 $M \sim \mathrm{Bin}(G, p)$ 取期望，令权函数
$$
w_{G,\delta}(p) := \sum_{m=1}^{G-1}\binom{G}{m} p^m (1-p)^{G-m} \frac{\hat{p}_m(1-\hat{p}_m)}{\sqrt{\hat{p}_m(1-\hat{p}_m)}+\delta}, \qquad w_{\infty,0}(p) := \sqrt{p(1-p)}.
$$
特别地，当 $\delta=0$ 时 $\frac{\hat{p}_m(1-\hat{p}_m)}{s_m} = \sqrt{\hat{p}_m(1-\hat{p}_m)}$，逐点复现 Bay & Yearick（`arXiv:2607.00152`, Theorem 1）的单提示恒等式 $\mathbb{E}[g_q^{(S)}] = \mathbb{E}[\sqrt{\hat{p}(1-\hat{p})}]\,\nabla_\theta \operatorname{logit}(p_q)$。

再考虑任意 $(r, d)$（$1 \le r \le d$，$K=2r$）对径上下文特征线性模型：设有 $r$ 组独立反方向 $\psi_1,\dots,\psi_r \in \mathbb{R}^d$（矩阵 $\Psi \in \mathbb{R}^{r \times d}$ 行满秩，允许非正交，$G_\Psi := \Psi\Psi^\top \succ 0$），每组由一对反向提示构成：
$$
z_{j,+}(\theta) = \langle \psi_j, \theta\rangle, \qquad z_{j,-}(\theta) = b_j - \langle \psi_j, \theta\rangle \qquad (b_j > 0),
$$
概率 $p_{j,+}(z_j) = \sigma(z_j)$、$p_{j,-}(z_j) = \sigma(b_j - z_j)$（记 $z = \Psi\theta \in \mathbb{R}^r$），权重 $\mu_{j,+}, \mu_{j,-} > 0$ 满足 $\sum_{j=1}^r (\mu_{j,+}+\mu_{j,-})=1$ 且比例 $\rho_j := \mu_{j,-}/\mu_{j,+} \in (e^{-b_j}, e^{-b_j/2})$。

**定理 26.2（任意 $(K,d)$ 二元特征线性 Softmax：守恒势函数、多维坍缩上水平锥与精确 Poisson $1/G$ 标度）**

**(a)（精确有限-$G$ 全局守恒势函数）** 对任意 $(K, d)$、任意特征 $\Phi \in \mathbb{R}^{K\times d}$、任意 $b \in \mathbb{R}^K$、任意批大小 $G \ge 2$ 及 $\delta \ge 0$，有限样本期望 GRPO 场全局可积，即精确存在有限全局实解析有界势函数 $\tilde{J}_{G,\delta}^{(S)}$：
$$
\mathbb{E}\big[g^{(S)}(\theta)\big] = \sum_{q=1}^K \mu_q w_{G,\delta}(p_q(\theta))\, \phi_q = \nabla_\theta \tilde{J}_{G,\delta}^{(S)}(\theta), \qquad \tilde{J}_{G,\delta}^{(S)}(\theta) := \sum_{q=1}^K \mu_q \psi_{G,\delta}(p_q(\theta)), \tag{26.8}
$$
其中 $\psi_{G,\delta}(p) := \int_{1/2}^p \frac{w_{G,\delta}(u)}{u(1-u)}\,\mathrm{d}u$ 在 $[0, 1]$ 上有界且严格单调递增；在 $G \to \infty$、$\delta=0$ 极限下收敛为 $\tilde{J}_\infty(\theta) = \sum_{q=1}^K \mu_q \big(2\arcsin\sqrt{p_q(\theta)} - \frac{\pi}{2}\big)$（按常数值相差常数均等价，记 $\tilde{J}(\theta) := \sum_q \mu_q \cdot 2\arcsin\sqrt{p_q(\theta)}$）。

**(b)（非正交多对反径模型的全维度坍缩上水平锥 $\mathcal{U}_{\mathrm{col}}$）** 在上述 $K=2r$（$1\le r \le d$）、$\operatorname{rank}(\Psi)=r$、$\rho_j \in (e^{-b_j}, e^{-b_j/2})$ 设定下：
1. 真实平均奖励 $J(\theta) = \sum_{j=1}^r \big(\mu_{j,+}\sigma(z_j) + \mu_{j,-}\sigma(b_j-z_j)\big)$ 在 $z$-空间具有唯一有限全局极大值 $z^\star_J \in \mathbb{R}^r$（在 $z_j = z^\star_{j,J}$ 处满足 $\frac{\cosh^2((b_j-z)/2)}{\cosh^2(z/2)} = \frac{1}{\rho_j}$），满足 $p_{j,-}(\theta^\star_J) > 0$ 与 $J(\theta^\star_J) > \sum_{j=1}^r \mu_{j,+}$；
2. 定义非空开上水平集（并包含对任一沿 $\langle \psi_j, v\rangle > 0$ 延伸的无穷锥域）：
$$
\mathcal{U}_{\mathrm{col}} := \left\{\theta \in \mathbb{R}^d : \tilde{J}(\theta) > \max_{1\le j \le r}\left(\mu_{j,-}\pi + \sum_{k\neq j} \mu_{k,+}\pi\right)\right\}. \tag{26.9}
$$
若 $\theta(0) \in \mathcal{U}_{\mathrm{col}}$（特别是当 $z^\star_J$ 使 $\theta^\star_J \in \mathcal{U}_{\mathrm{col}}$ 时可从真实最优策略出发），则在总体梯度流 $\dot{\theta} = \nabla_\theta \tilde{J}(\theta)$ 下（尽管 $G_\Psi=\Psi\Psi^\top$ 非对角使各对坐标完全耦合），对**一切** $j \in \{1,\dots,r\}$ 均有 $\lim_{t\to\infty} z_j(t) = +\infty$，从而全部少数/高偏置提示同时彻底坍缩：
$$
\lim_{t\to\infty} p_{j,-}(\theta(t)) = 0, \qquad \lim_{t\to\infty} p_{j,+}(\theta(t)) = 1 \quad (\forall j=1,\dots,r), \qquad \lim_{t\to\infty} J(\theta(t)) = \sum_{j=1}^r \mu_{j,+} < J(\theta^\star_J).
$$

**(c)（有限 $G$ ($\delta=0$) 的精确双侧 Poisson $1/G$ 渐近标度）** 考察有限 $G \ge 2$、$\delta=0$ 时的 $\tilde{J}_{G,0}^{(S)}$ 稳定极大点（反径均衡解）$\theta^\star_S(G)$，设对应配对坐标 $z^\star_{S}(G) = \Psi\theta^\star_S(G)$ 满足均衡方程 $w_{G,0}(\sigma(z_j)) = \rho_j w_{G,0}(\sigma(b_j - z_j))$（$j=1,\dots,r$）。令 $\varphi_{\mathrm{Pois}}(\lambda) := \mathbb{E}_{N\sim\mathrm{Pois}(\lambda)}[\sqrt{N}]$ 与极限比值函数 $R_{b}(\lambda) := \frac{\varphi_{\mathrm{Pois}}(\lambda)}{\varphi_{\mathrm{Pois}}(e^{b}\lambda)}$。则对每对 $j$：
1. $R_{b_j}(\lambda)$ 在 $(0, \infty)$ 上连续且满足 $\lim_{\lambda\to 0^+} R_{b_j}(\lambda) = e^{-b_j} < \rho_j < e^{-b_j/2} = \lim_{\lambda\to+\infty} R_{b_j}(\lambda)$，故其根集 $S_j := \{\lambda \in (0,\infty) : R_{b_j}(\lambda) = \rho_j\}$ 为 $(0,\infty)$ 内的非空紧集，$S_j \subset [\lambda_{j,-}, \lambda_{j,+}] \subset (0, \infty)$；
2. 对充分大的 $G$，任意有限-$G$ 均衡解必满足 $z^\star_{S,j}(G) > 0$ 且 $G\sigma(-z^\star_{S,j}(G))$ 落入 $S_j$ 的任意小邻域内，从而成立严格的**双侧 $\Theta(1/G)$ 标度收敛**：
$$
\frac{e^{b_j}\lambda_{j,-}}{G}\big(1 - o(1)\big) \le p_{j,-}(\theta^\star_S(G)) \le \frac{e^{b_j}\lambda_{j,+}}{G}\big(1 + o(1)\big) \qquad (G \to \infty); \tag{26.10}
$$
当 $S_j = \{\lambda_j^\star\}$ 为单点时，精确收敛至 $\lim_{G\to\infty} G\, p_{j,-}(\theta^\star_S(G)) = e^{b_j}\lambda_j^\star$。

**证明**：
- **(a)** 由 $p_q(\theta) = \sigma(\langle \theta, \phi_q\rangle + b_q)$ 有 $\nabla_\theta p_q(\theta) = p_q(\theta)(1-p_q(\theta))\phi_q$。注意到 $w_{G,\delta}(u)$ 中每项 $1 \le m \le G-1$ 均含有多项式因子 $u^m(1-u)^{G-m} = u(1-u) \cdot u^{m-1}(1-u)^{G-m-1}$，因此 $\frac{w_{G,\delta}(u)}{u(1-u)}$ 是 $[0, 1]$ 上的严格正连续（实多项式）函数。由链式法则直接求导 $\nabla_\theta \psi_{G,\delta}(p_q(\theta)) = \frac{w_{G,\delta}(p_q)}{p_q(1-p_q)} \nabla_\theta p_q(\theta) = w_{G,\delta}(p_q)\phi_q$，加权求和即证 (26.8)。
- **(b)** 首先看 $J_j(z_j) := \mu_{j,+}\sigma(z_j) + \mu_{j,-}\sigma(b_j-z_j)$，其导数为 $J_j'(z_j) = \mu_{j,+}\sigma'(z_j) - \mu_{j,-}\sigma'(b_j-z_j)$，其中 $\frac{\sigma'(z)}{\sigma'(b_j-z)} = \frac{\cosh^2((b_j-z)/2)}{\cosh^2(z/2)}$ 沿 $z\in\mathbb{R}$ 从 $e^{b_j}$ 严格递减至 $e^{-b_j}$。因 $\rho_j \in (e^{-b_j}, e^{-b_j/2})$，有 $e^{-b_j} < \rho_j < e^{b_j}$，故 $J_j$ 在有限点 $z^\star_{j,J}$ 处取得唯一全局极大，且 $J_j(z^\star_{j,J}) > \lim_{z\to+\infty} J_j(z) = \mu_{j,+}$。
  接着看 GRPO 势函数 $\tilde{J}(\theta) = \sum_{j=1}^r \tilde{J}_j(z_j)$，其中 $\tilde{J}_j'(z_j) = \mu_{j,+}\sqrt{\sigma'(z_j)} - \mu_{j,-}\sqrt{\sigma'(b_j-z_j)}$。记 $\xi(z) := \frac{\sqrt{\sigma'(z)}}{\sqrt{\sigma'(b_j-z)}} = \frac{\cosh((b_j-z)/2)}{\cosh(z/2)}$，求对数导数得
  $$
  (\log\xi)'(z) = -\frac{1}{2}\tanh\frac{b_j-z}{2} - \frac{1}{2}\tanh\frac{z}{2} = -\frac{\sinh(b_j/2)}{2\cosh\frac{b_j-z}{2}\cosh\frac{z}{2}} < 0 \quad (\forall z\in\mathbb{R}).
  $$
  故 $\xi(z)$ 严格单调递减且 $\inf_{z\in\mathbb{R}} \xi(z) = \lim_{z\to+\infty} \xi(z) = e^{-b_j/2} > \rho_j$，这说明 $\tilde{J}_j'(z_j) > 0$ 在整条实轴上处处严格成立！于是 $\sup_{z_j\in\mathbb{R}}\tilde{J}_j(z_j) = \lim_{z_j\to+\infty}\tilde{J}_j(z_j) = \mu_{j,+}\pi$，而 $\lim_{z_j\to-\infty}\tilde{J}_j(z_j) = \mu_{j,-}\pi$。
  沿梯度流 $\dot{\theta} = \nabla_\theta\tilde{J}(\theta)$，有 $\frac{\mathrm d}{\mathrm dt}\tilde{J}(\theta(t)) = \|\nabla_\theta\tilde{J}(\theta(t))\|_2^2 \ge 0$。因 $\tilde{J}$ 全空间有上界且导数处处 Lipschitz 有界（从而 $\|\nabla_\theta\tilde{J}(\theta(t))\|_2^2$ 关于 $t$ 一致连续且 $\int_0^\infty \|\nabla_\theta\tilde{J}(\theta(t))\|_2^2\,\mathrm dt < \infty$），由 Barbalat 引理得 $\lim_{t\to\infty}\|\nabla_\theta\tilde{J}(\theta(t))\|_2 = 0$。由于 $\nabla_\theta\tilde{J}(\theta) = \Psi^\top \nabla_z\tilde{J}(z)$ 且 $\lambda_{\min}(G_\Psi) > 0$，必有 $\lim_{t\to\infty}\tilde{J}_j'(z_j(t)) = 0$ 对所有 $j=1,\dots,r$ 成立。
  另一方面，对 $\theta(0)\in\mathcal{U}_{\mathrm{col}}$，单调性保证 $\tilde{J}(\theta(t)) \ge \tilde{J}(\theta(0)) > \max_j\big(\mu_{j,-}\pi + \sum_{k\neq j}\mu_{k,+}\pi\big)$。若存在 $j$ 及时间子列使 $z_j(t_n) \to -\infty$，则由 $\tilde{J}_k(z_k) < \mu_{k,+}\pi$ 取上极限必得 $\limsup_{n\to\infty}\tilde{J}(\theta(t_n)) \le \mu_{j,-}\pi + \sum_{k\neq j}\mu_{k,+}\pi < \tilde{J}(\theta(0))$，矛盾！故所有坐标均一致有下界：$z_j(t) \ge z_{j,\min} > -\infty$（$\forall t\ge 0, \forall j$）。由于在任意有界闭区间 $[z_{j,\min}, M]$ 上连续函数 $\tilde{J}_j' > 0$ 有严格正下界，而 $\tilde{J}_j'(z_j(t)) \to 0$，故必迫使对所有 $j=1,\dots,r$ 成立 $\lim_{t\to\infty} z_j(t) = +\infty$，从而所有配对皆发生 $p_{j,-} \to 0$、$p_{j,+} \to 1$ 与奖励严降。
- **(c)** 首先对任意 $G \ge 2$ 与 $p \in (0, 1/2)$，利用 Bernstein 基展开的导数恒等式并按 $m$ 与 $G-1-m$ 配对（记 $\phi_G(m) := \sqrt{\frac{m}{G}(1-\frac{m}{G})}$）：
  $$
  w_{G,0}'(p) = G \sum_{0\le m < (G-1)/2}\binom{G-1}{m}\big[\phi_G(m+1)-\phi_G(m)\big]\big(p^m(1-p)^{G-1-m} - p^{G-1-m}(1-p)^m\big) > 0,
  $$
  故 $w_{G,0}$ 在 $[0, 1/2]$ 上严格递增（结合对称性 $w_{G,0}(p)=w_{G,0}(1-p)$ 在 $[1/2,1]$ 上严格递减）。当 $z < 0$ 时，$1-p_- = \sigma(z-b_j) < \sigma(z) = p_+ < 1/2$，故直接有 $w_{G,0}(p_+) > w_{G,0}(1-p_-) = w_{G,0}(p_-) > \rho_j w_{G,0}(p_-)$（因 $\rho_j < 1$），从而任何均衡点均不可能在 $z \le 0$ 处出现，必满足 $z > 0$。
  固定 $j$ 并令 $\lambda := G\sigma(-z) = G(1-p_+)$。此时 $p_- = \frac{e^{b_j}\lambda/G}{1 + (e^{b_j}-1)\lambda/G}$。按 $\lambda$ 划分三段：
  1. **小 $\lambda$ 区域** $\lambda \in (0, \delta_0]$：对二项随机变量 $N \sim \mathrm{Bin}(G, p)$，用 $Gp$ 展开可得 $G w_{G,0}(p) = Gp(1-p)^{G-1} + O((Gp)^2)$（因 $\sum_{k\ge 2} \mathbb{P}(N=k)\sqrt{k(1-k/G)} \le \mathbb{E}[N\mathbf{1}_{N\ge 2}] = Gp[1-(1-p)^{G-1}] \le G(G-1)p^2$）。因 $p_- / (1-p_+) = e^{b_j}/(1+(e^{b_j}-1)\lambda/G) \to e^{b_j}$，可选充分小 $\delta_0 > 0$ 使对一切充分大 $G$ 与 $\lambda \in (0, \delta_0]$，均有 $\frac{w_{G,0}(p_+)}{w_{G,0}(p_-)} \le e^{-b_j}(1 + C_{b_j}\delta_0) < \rho_j$。
  2. **大 $\lambda$ 与中位区域** $\lambda \ge M$ 且 $z > 0$：此时 $p_+ \ge 1/2$ 与 $1-p_- = \sigma(z-b_j) \ge \sigma(-b_j)$，故 $G p_+(1-p_+) \ge c_{b_j} M$ 且 $G p_-(1-p_-) \ge c_{b_j} M$。令 $Y := \frac{\hat{p}(1-\hat{p})}{p(1-p)} \ge 0$，由 $|\hat{p}(1-\hat{p})-p(1-p)| \le |\hat{p}-p| + (\hat{p}-p)^2$ 与 $|\sqrt{Y}-1|\le |Y-1|$（对 $Y\ge 0$），得
     $$
     \left|\frac{w_{G,0}(p)}{\sqrt{p(1-p)}} - 1\right| \le \mathbb{E}|Y-1| \le \frac{\sqrt{\mathrm{Var}(\hat{p})}+\mathrm{Var}(\hat{p})}{p(1-p)} = \frac{1}{\sqrt{Gp(1-p)}} + \frac{1}{G}.
     $$
     取充分大 $M$，则对一切充分大 $G$ 与此区域点均有 $\frac{w_{G,0}(p_+)}{w_{G,0}(p_-)} \ge \frac{\sqrt{p_+(1-p_+)}}{\sqrt{p_-(1-p_-)}}(1 - O(M^{-1/2})) \ge e^{-b_j/2}(1 - O(M^{-1/2})) > \rho_j$。
  3. **紧区间 $\lambda \in [\delta_0, M]$ 上的一致收敛**：对 $\lambda \in [\delta_0, M]$，$N_G^+ = G-M_+ \sim \mathrm{Bin}(G, \lambda/G)$ 与 $N_G^- = M_- \sim \mathrm{Bin}(G, p_-)$ 在全变差距离下以 $O(1/G)$ 一致收敛至 $\mathrm{Pois}(\lambda)$ 与 $\mathrm{Pois}(e^{b_j}\lambda)$（Le Cam 不等式），且二阶矩一致有界保证一致可积性，故 $G w_{G,0}(p_+) \to \varphi_{\mathrm{Pois}}(\lambda)$、$G w_{G,0}(p_-) \to \varphi_{\mathrm{Pois}}(e^{b_j}\lambda)$ 在 $[\delta_0, M]$ 上一致成立，从而 $R_{b_j,G}(\lambda) := \frac{w_{G,0}(p_+)}{w_{G,0}(p_-)} \to R_{b_j}(\lambda)$ 一致收敛。
  
  检验极限函数 $R_{b_j}(\lambda)$ 端点：$\lambda \to 0^+$ 时 $\varphi_{\mathrm{Pois}}(\lambda) = \lambda + O(\lambda^2)$ 得 $R_{b_j}(0^+) = e^{-b_j}$；$\lambda \to +\infty$ 时由 $|\sqrt{N/\lambda}-1| \le |N/\lambda - 1|$ 与 $\mathbb{E}|N/\lambda - 1| \le \lambda^{-1/2}$ 得 $\varphi_{\mathrm{Pois}}(\lambda) = \sqrt{\lambda}(1+o(1))$，故 $R_{b_j}(+\infty) = e^{-b_j/2}$。由连续性与介值定理，根集 $S_j \subset [\lambda_{j,-},\lambda_{j,+}] \subset (0,\infty)$ 非空紧且在 $(\delta_0,\lambda_{j,-})$ 与 $(\lambda_{j,+},M)$ 上 $R_{b_j}(\lambda) - \rho_j$ 保持严负/严正符号。结合一致收敛，任意充分大 $G$ 下根 $G\sigma(-z^\star_{S,j}(G))$ 必落入 $S_j$ 的任意 $\eta$-邻域中，而 $p_{j,-} = \frac{e^{b_j}\lambda/G}{1+(e^{b_j}-1)\lambda/G} = \frac{e^{b_j}\lambda}{G}(1 + O(1/G))$ 立即给出双侧标度 (26.10)。$\square$

#### 26.2.1 符号与数值核对（逐字摘自 `r33_fa_basins_cones.out`）
- **全局守恒势函数数值梯度的精确验证（S3）**：
  `Conservative potential grad tilde_J_S == E[g^(S)] (K=5,d=2,G=6,delta=0.05): err=3.146e-11 [PASS]`。
- **非正交 $d=2, K=4$ 坍缩锥（S3，$\Psi=[[1.0, 0.3],[0.4, 1.0]]$, $b=(4.0, 5.0)$, $\mu_{\mathrm{pair}}=[(0.45,0.05),(0.48,0.02)]$）**：
  `2D non-orthogonal collapse inside U_col (thresh=1.6648 < tildeJ(0)=2.8004):`
  `th*_J=[2.497  3.5877], J*=0.955168 -> at t=3000: J=0.930049, p_min=(0.00098, 0.00050) [PASS]`。
- **Poisson $1/G$ 精确标度验证（S3）**：
  - `Poisson 1/G scaling (b=2.0, rho=0.2500): Poisson root lam*=0.594228, e^b*lam*=4.390786`
    `G=  16: z*_S=3.72692, G*eps_+=0.37602, p_-(z*_S)=0.150982, G*p_-=2.415712`
    `G=  32: z*_S=4.25115, G*eps_+=0.44953, p_-(z*_S)=0.095251, G*p_-=3.048017`
    `G=  64: z*_S=4.83168, G*eps_+=0.50624, p_-(z*_S)=0.055636, G*p_-=3.560705`
    `G= 128: z*_S=5.45567, G*eps_+=0.54449, p_-(z*_S)=0.030600, G*p_-=3.916817`
    `G= 256: z*_S=6.10941, G*eps_+=0.56754, p_-(z*_S)=0.016152, G*p_-=4.134984`
    `G= 512: z*_S=6.78130, G*eps_+=0.58036, p_-(z*_S)=0.008315, G*p_-=4.257476`
    `G=1024: z*_S=7.46337, G*eps_+=0.58715, p_-(z*_S)=0.004221, G*p_-=4.322673`
  - `Poisson 1/G scaling (b=4.0, rho=0.1111): Poisson root lam*=1.254946, e^b*lam*=68.517715`
    `G=  16: z*_S=4.19957, G*eps_+=0.23648, p_-(z*_S)=0.450272, G*p_-=7.204345`
    `G=  64: z*_S=4.94747, G*eps_+=0.45128, p_-(z*_S)=0.279395, G*p_-=17.881270`
    `G= 256: z*_S=5.83694, G*eps_+=0.74477, p_-(z*_S)=0.137414, G*p_-=35.177878`
    `G=1024: z*_S=6.90985, G*eps_+=1.02084, p_-(z*_S)=0.051669, G*p_-=52.908707`
    `G=4096: z*_S=8.15413, G*eps_+=1.17745, p_-(z*_S)=0.015457, G*p_-=63.311096`

---

## 26.3 异偏置不同策略上下文线性 Softmax：守恒vs非守恒分离、显式闭式全图盆地与作用范围分界

本节将[定理 24.4](./24-fa-trichotomy-sample-bias.md)（此前已证多尺度共最坏动作的 $\delta=0$ 迁移与等尺度稳态条件）与定理 26.1 的**全图显式吸引力盆**汇合：允许每个提示 $q \in \mathcal{A}$ 拥有**互不相同的真实行为策略** $\pi_q(\cdot) = \pi_\theta(\cdot\mid q)$，由固定共享动作线性logit加上提示特定偏置产生：
$$
f_\theta(q, c) = \langle \theta, \phi_0(c)\rangle + b_{q, c}, \qquad b_{q, a} = 0,\ \ \max_{q\in\mathcal{A},\, b\neq a}|b_{q,b}| \le \Delta_b,
$$
其中参考策略（零偏置基线策略）为 $\bar{\pi} := \operatorname{softmax}(\Phi_0\theta)$（$\Phi_0 \in \mathbb{R}^{K\times d}$），在最坏动作 $a$ 全图坐标下写为 $\bar{\pi}_a = 1-\bar{\varepsilon}$、$\bar{\pi}_b = \bar{\varepsilon}\bar{y}_b$，相关矩阵 $G_0 := \Phi_0\Phi_0^\top = \alpha I_K + \rho\mathbf{1}\mathbf{1}^\top + E$。每个提示 $q$ 自身策略为 $\pi_q(c) = \frac{\bar{\pi}_c e^{b_{q,c}}}{Z_q}$，$Z_q := \sum_c \bar{\pi}_c e^{b_{q,c}}$。

定义偏置扰动常数（记 $\eta_b := e^{\Delta_b}-1$、$\kappa_{2b} := e^{2\Delta_b}-1$）：
$$
C_{\mathrm{bias}}(\mu, \Delta_b) := \eta_b\left(\mu_a + \sqrt{\frac{2(K-1)}{K}}\|\mu_{-a}\|_2\right) + e^{\Delta_b}\kappa_{2b}\big(\mu_a + \|\mu_{-a}\|_2\big),
$$
以及异偏置临界阈值：
$$
\varepsilon_{\mathrm{crit}}^{\mathrm{ctx}}(\mu, G_0, \Delta_b) := \frac{\alpha(\mu_a - M_\Lambda^{(a)}) - \|E\|_2 B_\Phi(\mu) - \|G_0\|_2 C_{\mathrm{bias}}(\mu, \Delta_b)}{\alpha\big(\mu_a - \frac{1}{2} M_\Lambda^{(a)}\big)}.
$$

**定理 26.3（异偏置不同策略上下文线性 Softmax：守恒性分界与全图收敛盆）**

**(a)（纯 One-Hot 精确守恒 vs 三级奖励微扰破缺）**
1. 在纯 one-hot 奖励 $r_q = e_q$ 下，即使各提示策略 $\pi_q \neq \pi_{q'}$ 处处互异，异偏置总体场仍精确为一个**守恒梯度场**：
$$
F_{\mathrm{ctx}}^{\mathrm{(1-hot)}}(\theta) = \nabla_\theta \tilde{J}_{\mathrm{ctx}}(\theta), \qquad \tilde{J}_{\mathrm{ctx}}(\theta) := \kappa_G \sum_{q\in\mathcal{A}} 2\mu_q \arcsin\sqrt{\pi_\theta(q\mid q)},
$$
从而 Jacobian 反对称部分恒为零：$\|D F_{\mathrm{ctx}}^{\mathrm{(1-hot)}}(\theta) - D F_{\mathrm{ctx}}^{\mathrm{(1-hot)}}(\theta)^\top\|_F \equiv 0$；
2. 若对各提示的奖励施加不破坏共同最坏动作与符号结构的微小三级奖励微扰 $r_q = e_q + \delta r_q$，由于各提示 $\pi_q$ 互不相同，其梯度场与标准差逆因子之楔积外微分 $\mathrm{d}\beta = \sum_q \mu_q\kappa_G\,\mathrm{d}(\sigma_q^{-1}) \wedge \mathrm{d}J_q$ 一般不再恒为零（不再存在势函数）。

**(b)（纯解析闭式 $C_{\mathrm{bias}}(\mu, \Delta_b)$ 扰动上界与全图吸引力盆）** 在上述 one-hot 异偏置上下文模型与 $(H)$（$\|\mu_{-a}\|_2 \le \mu_a$）下，将参数速度映射至参考 logit 速率 $g_{\mathrm{ctx}}(\theta) := -\dot{\bar{\varepsilon}}/\bar{\varepsilon}^{3/2} = \kappa_G(1-\bar{\varepsilon})u(\bar{y})^\top G_0 \hat{v}_{\mathrm{ctx}}(\theta)$（其中 $\hat{v}_{\mathrm{ctx}} := \frac{1}{\kappa_G\sqrt{\bar{\varepsilon}}}\sum_q \mu_q F_{\mathrm{tab}}^{(q)}(\pi_q)$，$G_0 = \Phi_0\Phi_0^\top$）。则相对参考零偏置基准流 $g_{G_0}(\bar{\pi})$（即定理 26.1 中的 $g_G(\bar{\varepsilon}, \bar{y})$），对一切 $(\bar{\varepsilon}, \bar{y}) \in [0, 1)\times\Delta_{K-1}$ 满足零计算机辅助紧致上界：
$$
\frac{|g_{\mathrm{ctx}}(\theta) - g_{G_0}(\bar{\pi})|}{\kappa_G (1+\|\bar{y}\|_2^2)} \le \|G_0\|_2 \sqrt{1-\bar{\varepsilon}}\, C_{\mathrm{bias}}(\mu, \Delta_b). \tag{26.11}
$$
进而只要 $\varepsilon_{\mathrm{crit}}^{\mathrm{ctx}}(\mu, G_0, \Delta_b) > 0$，则**全图开区域** $\{\theta : \bar{\pi}_\theta(a) > 1 - \varepsilon_{\mathrm{crit}}^{\mathrm{ctx}}(\mu, G_0, \Delta_b)\}$ 为流的前向不变冻结盆：任意从该区域出发的轨迹均满足 $\bar{\varepsilon}(t) = 1-\bar{\pi}_a(t)$ 单调趋于 $0$（收敛速率 $\bar{\varepsilon}(t) = O(t^{-2})$），且所有互异提示的真实策略一致锁死最坏动作：$\min_{q\in\mathcal{A}}\pi_\theta(q\text{ 处选 } a) \to 1$。

**推论 26.3a（提示特定动作特征 $\alpha\psi(q,a)$ 的适用边界）** 定理 26.3 的偏置异质模型 $f_\theta(q,a) = \langle\theta,\phi_0(a)\rangle + b_{q,a}$ 中，偏置仅在参数 $\theta$ 无关的常数加项上随 $q$ 变化；若特征本身含与参数耦合的提示特定交换分量 $f_\theta(q,a) = \langle\theta, \phi_0(a) + \alpha\psi(q,a)\rangle$（即 $\psi(q,a)$ 随 $(q,a)$ 实质变化且由 $\theta$ 缩放），则按[定理 24.3](./24-fa-trichotomy-sample-bias.md) 的特征秩分岔机制与定理 26.2 的跨提示对径机制：
- 仅在固定紧球 $\|\theta\|_2 \le R$ 且 $|\alpha|R \le \Delta_b$ 的局部意义下，有效偏置仍可被 $|b_{q,a}| \le \Delta_b$ 吸收；
- 全局（无界 $\theta \in \mathbb{R}^d$）而言，$\theta$ 沿 $\psi(q,a)$ 方向增长可任意放大跨提示 logit 差，不仅消除共同最坏动作约束、允许提示级过拟合，且当存在对径耦合分量（定理 26.2）时产生全局反学习坍缩，不存在不依赖参数范数界的统一全局最坏动作盆地。

**证明（定理 26.3）**：
- **(a)** 对 $r_q = e_q$，$J_q(\theta) = \pi_q(q)$，$\sigma_q(\theta) = \sqrt{\pi_q(q)(1-\pi_q(q))}$，且 $\nabla_\theta\big(2\arcsin\sqrt{\pi_q(q)}\big) = \frac{\nabla_\theta \pi_q(q)}{\sqrt{\pi_q(q)(1-\pi_q(q))}}$，关于 $q$ 加权求和即得 $F_{\mathrm{ctx}}^{\mathrm{(1-hot)}}(\theta) = \nabla_\theta\tilde{J}_{\mathrm{ctx}}(\theta)$，因而 Hessian 对称、外微分 $\mathrm{d}\beta \equiv 0$。当加入三级微扰 $\delta r_q$ 时，$\nabla_\theta \tilde{J}_q$ 不再是仅通过单标量 $J_q(\theta)$ 复合的函数（例如至少存在非零梯度分量正交于 $\nabla J_q$ 或多提示耦合的横截变化，使 $\sum_q \mu_q\,\mathrm{d}(\sigma_q^{-1})\wedge \mathrm{d}J_q \neq 0$，典型实例如 §26.3.1 的非零 Frobenius 范数检验）。
- **(b)** 写 $\hat{v}_{\mathrm{ctx}} - \hat{v}_{\mathrm{tab}}(\bar{\varepsilon},\bar{y}) = \sum_{q\in\mathcal{A}} \mu_q \big(v^{(q)}(\pi_q) - v^{(q)}(\bar{\pi})\big)$，其中
$$
v^{(q)}(\pi) := \frac{\pi \odot (e_q - \pi_q \mathbf{1})}{\sqrt{\bar{\varepsilon}\, \pi_q(1-\pi_q)}}.
$$
分 $q=a$ 与 $q \neq a$ 两类逐项估计：
1. **当 $q=a$**：因 $b_{a,a}=0$ 且 $\pi_a(c) = \bar{\pi}_c e^{b_{a,c}}/Z_a$，记 $W_a := \sum_{b\neq a}\bar{y}_b e^{b_{a,b}} \in [e^{-\Delta_b}, e^{\Delta_b}]$，则 $1-\pi_a(a) = \bar{\varepsilon} W_a / Z_a$ 且 $Z_a = (1-\bar{\varepsilon}) + \bar{\varepsilon} W_a \in [e^{-\Delta_b}, e^{\Delta_b}]$。直接计算给出：
   $$
   v^{(a)}(\pi_a)_a = \sqrt{\frac{\pi_a(a)(1-\pi_a(a))}{\bar{\varepsilon}}} = \frac{\sqrt{W_a}}{Z_a}\sqrt{1-\bar{\varepsilon}}, \qquad
   v^{(a)}(\pi_a)_b = -\bar{y}_b \frac{e^{b_{a,b}}}{Z_a\sqrt{W_a}}\sqrt{1-\bar{\varepsilon}}\quad (b\neq a).
   $$
   而基准向量 $v^{(a)}(\bar{\pi}) = \sqrt{1-\bar{\varepsilon}}\, u(\bar{y})$（第 $a$ 项为 $1$，第 $b\neq a$ 项为 $-\bar{y}_b$）。由于 $\frac{\sqrt{W_a}}{Z_a} \in [e^{-\frac{3}{2}\Delta_b}, e^{\frac{3}{2}\Delta_b}]$ 与 $\frac{e^{b_{a,b}}}{Z_a\sqrt{W_a}} \in [e^{-\frac{5}{2}\Delta_b}, e^{\frac{5}{2}\Delta_b}]$，对 $\Delta_b \ge 0$ 皆满足 $|x - 1| \le e^{3\Delta_b}-1 = \eta_b + e^{\Delta_b}\kappa_{2b}$（因为 $3/2 < 5/2 < 3$）。平方求和开方即得
   $$
   \|v^{(a)}(\pi_a) - v^{(a)}(\bar{\pi})\|_2 \le (\eta_b + e^{\Delta_b}\kappa_{2b})\sqrt{1-\bar{\varepsilon}}\sqrt{1+\|\bar{y}\|_2^2}.
   $$
2. **当 $q \neq a$**：将向量写作 $v^{(q)}(\pi_q) = \alpha_q(e_q - \pi_q)$ 与 $v^{(q)}(\bar{\pi}) = \bar{\alpha}_q(e_q - \bar{\pi})$，其中 $\alpha_q := \sqrt{\frac{\pi_q(q)}{\bar{\varepsilon}(1-\pi_q(q))}}$、$\bar{\alpha}_q := \sqrt{\frac{\bar{\pi}_q}{\bar{\varepsilon}(1-\bar{\pi}_q)}} = \sqrt{\frac{\bar{y}_q}{1-\bar{\varepsilon}\bar{y}_q}} \le \sqrt{\frac{\bar{y}_q}{1-\bar{\varepsilon}}}$。
   关键消去性质：归一化常数 $Z_q$ 在比值 $\frac{\pi_q(q)}{1-\pi_q(q)} = \frac{\bar{\pi}_q e^{b_{q,q}}}{\sum_{c\neq q}\bar{\pi}_c e^{b_{q,c}}}$ 中彻底相消！因此
   $$
   \frac{\alpha_q}{\bar{\alpha}_q} \in [e^{-\Delta_b}, e^{\Delta_b}] \implies \alpha_q \le e^{\Delta_b}\bar{\alpha}_q,\quad |\alpha_q - \bar{\alpha}_q| \le \eta_b \bar{\alpha}_q.
   $$
   分解 $v^{(q)}(\pi_q) - v^{(q)}(\bar{\pi}) = (\alpha_q - \bar{\alpha}_q)(e_q - \bar{\pi}) + \alpha_q(\bar{\pi} - \pi_q)$：
   - 对第一项：由于 $q\neq a$，有 $\|e_q - \bar{\pi}\|_2^2 = (1-\bar{\varepsilon})^2 + (1-\bar{\varepsilon}\bar{y}_q)^2 + \sum_{c\notin\{a,q\}}(\bar{\varepsilon}\bar{y}_c)^2 \le 2$；结合 $\sum_{q\neq a}\mu_q \bar{\alpha}_q \le \frac{\|\mu_{-a}\|_2}{\sqrt{1-\bar{\varepsilon}}}$，得
     $$
     \left\|\sum_{q\neq a}\mu_q(\alpha_q - \bar{\alpha}_q)(e_q - \bar{\pi})\right\|_2 \le \frac{\sqrt{2}\eta_b\|\mu_{-a}\|_2}{\sqrt{1-\bar{\varepsilon}}}.
     $$
   - 对第二项：由 $\pi_q(c) = \bar{\pi}_c \frac{e^{b_{q,c}}}{Z_q}$ 及 $\frac{e^{b_{q,c}}}{Z_q} \in [e^{-2\Delta_b}, e^{2\Delta_b}]$，得 $|\pi_q(c) - \bar{\pi}_c| \le \kappa_{2b}\bar{\pi}_c$，进而 $\|\bar{\pi} - \pi_q\|_2 \le \kappa_{2b}\|\bar{\pi}\|_2$。又注意到 $\|\bar{\pi}\|_2 = \sqrt{(1-\bar{\varepsilon})^2 + \bar{\varepsilon}^2\|\bar{y}\|_2^2} \le \sqrt{1+\|\bar{y}\|_2^2}$，故
     $$
     \left\|\sum_{q\neq a}\mu_q \alpha_q(\bar{\pi}-\pi_q)\right\|_2 \le e^{\Delta_b}\kappa_{2b}\sqrt{1+\|\bar{y}\|_2^2}\sum_{q\neq a}\mu_q\bar{\alpha}_q \le \frac{e^{\Delta_b}\kappa_{2b}\|\mu_{-a}\|_2}{\sqrt{1-\bar{\varepsilon}}}\sqrt{1+\|\bar{y}\|_2^2}.
     $$

现在将两类结果代入 $\frac{(1-\bar{\varepsilon})|u(\bar{y})^\top G_0 (\hat{v}_{\mathrm{ctx}}-\hat{v}_{\mathrm{tab}})|}{1+\|\bar{y}\|_2^2} \le \|G_0\|_2 \frac{1-\bar{\varepsilon}}{\sqrt{1+\|\bar{y}\|_2^2}}\|\hat{v}_{\mathrm{ctx}}-\hat{v}_{\mathrm{tab}}\|_2$（并在 $q\neq a$ 第一项处使用 $\frac{1}{\sqrt{1+\|\bar{y}\|_2^2}} \le \sqrt{\frac{K-1}{K}}$，而在 $q=a$ 项使用 $(1-\bar{\varepsilon})^{3/2} \le \sqrt{1-\bar{\varepsilon}}$），即精确合并出 (26.11) 中的全部系数 $C_{\mathrm{bias}}(\mu, \Delta_b)$。

最后将 (26.11) 与定理 26.1(e) 的下界 (26.7) 相减（注意 $|g_{\mathrm{ctx}}-g_{G_0}| \le \kappa_G(1+\|\bar{y}\|_2^2)\sqrt{1-\bar{\varepsilon}}\|G_0\|_2 C_{\mathrm{bias}}$），立刻得到：
$$
\frac{g_{\mathrm{ctx}}(\theta)}{\kappa_G(1+\|\bar{y}\|_2^2)\sqrt{1-\bar{\varepsilon}}} \ge \alpha\left[(1-\bar{\varepsilon})\mu_a - \left(1-\frac{\bar{\varepsilon}}{2}\right)M_\Lambda^{(a)}\right] - \|E\|_2 B_\Phi(\mu) - \|G_0\|_2 C_{\mathrm{bias}}(\mu,\Delta_b).
$$
当 $0 < \bar{\varepsilon} < \varepsilon_{\mathrm{crit}}^{\mathrm{ctx}}(\mu, G_0, \Delta_b)$ 时右端严格为正，因此 $\bar{\varepsilon}(t)$ 在该前向不变全图区域内严格单调递减以 $O(t^{-2})$ 速率趋于 $0$；因 $|b_{q,c}| \le \Delta_b$ 一致有界，对一切提示 $q$ 均有 $\pi_q(a) = \frac{1-\bar{\varepsilon}}{(1-\bar{\varepsilon})+\bar{\varepsilon}W_q} \ge \frac{1-\bar{\varepsilon}}{1-\bar{\varepsilon}+\bar{\varepsilon}e^{\Delta_b}} \to 1$。推论 26.3a 由推论表述本身结合定理 24.3 与定理 26.2 直接成立。$\square$

#### 26.3.1 符号与数值核对（逐字摘自 `r33_fa_basins_cones.out`）
- **守恒性分离（S4，$K=3, \Phi_0=I_3, \Delta_b=0.04$）**：
  - `One-hot exact conservativeness ||DF(0)-DF(0)^T||_F = 4.277e-11 == 0 [PASS]`；
  - `3-level perturbation non-conservativeness ||DF-DF^T||_F = 0.014736 > 0 [PASS]`。
- **10,000 次随机点 $C_{\mathrm{bias}}$ 界验证（S4）**：
  - `10,000 trials analytical C_bias=0.111994: max lhs/rhs = 0.145864 <= 1.0 [PASS]`。
- **全图盆地 ODE 轨迹（S4）**：
  - `[one-hot] Whole-chart basin eps_crit=0.058827; from 0.98*eps_crit -> t=2000: bar_eps=2.403e-05, t^2*bar_eps=96.118, min pi_q(0)=0.99997570 [PASS]`；
  - `[3-level non-cons] Whole-chart basin eps_crit=0.058827; from 0.98*eps_crit -> t=2000: bar_eps=3.367e-05, t^2*bar_eps=134.670, min pi_q(0)=0.99996585 [PASS]`（注：此行系在 `one-hot` 全图盆地门槛上额外施加三级奖励微扰后的数值对照验证）。

---

## 26.4 本文件不声称的内容

1. **$(H)$ 与 $(H_\Lambda)$ 之间未覆盖的普适恢复**：定理 26.1(d) 仅通过严格 50 位区间分支定界证明对某些在 tabular 流（$G_\Phi=I_K$）下属于 $(H)\setminus(H_\Lambda)$ 的池分布，**存在**对称预处理矩阵 $G_\Phi$ 能恢复全单形边界正性与全图盆地；本文件**不声称**对任意特征映射或任意 $\mu \in (H)\setminus(H_\Lambda)$ 都存在统一的纯解析临界半径 $\varepsilon_{\mathrm{crit}}(\mu, G_\Phi)$（该构造在 $K\ge 4$ 高维单形上目前仍依赖分实例认证）。
2. **大三级奖励微扰的解析盆地公式**：定理 26.3(b) 的显式解析常数 $C_{\mathrm{bias}}(\mu,\Delta_b)$ 与 $\varepsilon_{\mathrm{crit}}^{\mathrm{ctx}}$ 系针对 **one-hot 异偏置**模型证明；当存在三级及以上奖励差时（定理 26.3(a)(2)），流不再守恒，微小奖励微扰可在数值上保持冻结盆地（如 §26.3.1 的 `3-level non-cons` 对照），但本文件不声称对大振幅非单调多级奖励微扰成立同一闭式半径。
3. **非连续时间离散大步长或带动量优化器（$\beta_1 > 0$）**：所有动力学盆地与 $O(t^{-2})$ 冻结结论均针对连续时间梯度/预处理流 $\dot\theta$ 及其充分小步长渐近，不声称动量（Adam $\beta_1 > 0$）或大步长离散跳跃不越过临界表面。
4. **深层非线性神经网络在 NTK 线性化区外**：定理 26.1 将神经模型表述在固定切线核 $G_\Phi = \Phi\Phi^\top$ 的线性化体制中；在特征随 $\theta$ 大幅度演化的深层特征学习机制下，特征Gram矩阵 $G_{\Phi(\theta)}$ 随时间变化，不再适用固定 $\|E\|_2$ 的全局定常盆地公式。
