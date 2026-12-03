# GRPO 从 Tabular 到 Function Approximation (FA) 的纯解析推广总报告

> **范围与原则**：本报告汇总并统一 `rl/grpo` 项目中从 tabular softmax 向**一般平滑条件参数化策略 $\pi_\theta(\cdot\mid q)$（$\theta\in\mathbb R^d$）、特征预处理/线性化神经 softmax、任意 $(K,d)$ 上下文线性/自回归 State-Tied 策略及 PSD 预条件随机优化流**的全部解析推广成果（[`proof/21`](proof/21-general-param.md)、[`proof/24`](proof/24-fa-trichotomy-sample-bias.md)–[`proof/28`](proof/28-fa-statistical-minimax.md) 与 [`goal/proof/w4-c2-extensions.md`](goal/proof/w4-c2-extensions.md) 推论 W4.1a）。
> **严格纯理论原则**：所有定理均由逐行解析证明封闭；配套脚本 [`experiments/r28`](experiments/r28_general_param.py) 与 [`experiments/r31`](experiments/r31_fa_trichotomy_sample.py)–[`experiments/r36`](experiments/r36_fa_verify_all.py) 仅提供符号恒等式验算、有理/区间算术证书与控制验证，不替代任何证明步骤。所有已冻结的 tabular 交付文件（`report.md`、`proof/11`–`20` 与 `goal/` 9 个 MD5 锁定文件）均**零修改**保持原样。

---

## §0 Tabular → Function Approximation 逐条覆盖映射表

| Tabular 原支柱 | Tabular 局限 | FA 推广定理与证明文件 | 核心机制与关键推广 | 核验脚本 / 状态 |
| :--- | :--- | :--- | :--- | :--- |
| [`proof/11`](proof/11-sign-law.md) 符号律、三分与余维（定理 11.3–11.5，注 1.5″） | 共享策略 $\pi\in\Delta_A^\circ$，$Q=\mu^\top D_\sigma M\mu$，零漂移需 $K\ge|A|$ | [`proof/21`](proof/21-general-param.md) **定理 21.1, 21.3**；[`proof/24`](proof/24-fa-trichotomy-sample-bias.md) **定理 24.1** | 一般平滑 $\pi_\theta(\cdot\mid q)$ + PSD 预条件 $P(\theta)$ 二次型 $Q^P=\kappa_G\mu^\top D_\sigma M^P\mu$；$Q^P=0$ 非停滞；过参数化精确停滞余维 $\max\{0, d-K+1\}$ vs 子空间瓶颈开性（$K\ge r_{\rm eff}+1$）；PL 指数升级 $\alpha\in[1/2,1]$ | [`r28`](experiments/r28_general_param.py), [`r31`](experiments/r31_fa_trichotomy_sample.py) §S1 / **完全解析封闭** |
| [`proof/15`](proof/15-sample-bias.md) 样本 std 迁移（推论 15.2，定理 15.4–15.6） | 仅均匀 $\pi$ 逐路径非负，$G=3$ 仅共享策略数值存在 | [`proof/24`](proof/24-fa-trichotomy-sample-bias.md) **定理 24.2–24.4** | 一般 FA 逐路径恒等式与 NPG $P=F^\dagger$ Score-相容非负性（不可实现可 $-3<0$）；普适 FA 三项 $O(1/G)$ 偏度旋转展开；纯二值 Bay–Yearick 公式 & 异策略线性 softmax $G=3$ 反转 50 位区间证书；$\delta=0$ 多尺度 / $\lambda_q\equiv 1$ 任意 $\delta$ 群等变符号迁移 | [`r31`](experiments/r31_fa_trichotomy_sample.py) §S2–S4 / **完全解析封闭** |
| [`proof/13`](proof/13-boundary-dynamics.md) 边界吹起、$t^{-2}$ 速率与正性失明（定理 13.7, 13.10） | 所有 prompt 共用单 $\varepsilon$ 且等阶 $t^{-2}$ 衰减 | [`proof/25`](proof/25-fa-boundary-blowup.md) **定理 25.1–25.3** | 多 prompt 平滑 FA 耦合 $(\dot\varepsilon_p, \dot y_{p,c})$ ODE；线性 softmax 异质 margin 幂律谱 $\varepsilon_p\propto t^{-2\gamma_p/\gamma_{\min}}$ 与反向射线失稳 $\dot\varepsilon_p>0$；$Q^P/\|\nabla J\|_P^2\sim\pm\varepsilon_{\max}^{-1/2}$ vs 样本 std $O(1)$ 正性判据结构性失明 | [`r32`](experiments/r32_fa_boundary_blowup.py) §S1–S3 / **完全解析封闭** |
| [`proof/16`](proof/16-reductions.md) §16.4.4 State-Tied 序列（O-6 开放问题）与可积性 | 前缀完全不共享（Block-diagonal $F_{\rm seq}$），遗留跨层干涉项 | [`proof/25`](proof/25-fa-boundary-blowup.md) **定理 25.4**；[`proof/21`](proof/21-general-param.md) **定理 21.3**；[`proof/26`](proof/26-fa-basins-cones.md) **定理 26.3(a)** | 全参数共享 Fisher 鞅正交分解 $F_{\rm seq}=\sum_h\mathbb E[F_h]$；一般结局奖励必需 Off-Path 项 $\nabla_\theta Q_\theta(y_{<h}^\star,b)$；Exact-Match $H^2$ 加速 vs $\varepsilon_2/\varepsilon_1>C_{11}/|C_{12}|$ 破坏性干涉（**关闭 O-6**）；多动作非保守性 $\mathrm d\beta\ne 0$ vs 纯 one-hot 守恒分离 | [`r32`](experiments/r32_fa_boundary_blowup.py) §S4, [`r33`](experiments/r33_fa_basins_cones.py) §S4 / **完全解析封闭** |
| [`proof/14`](proof/14-safety-cone.md), [`17`](proof/17-onehot.md), [`19`](proof/19-mu-neighborhood.md), [`20`](proof/20-k4-shell.md), [`22`](proof/22-c1-tightening.md) One-hot 全图盆地与 $(H)$ 障碍 | 仅单位度规 $G_\Phi=I_K$，$K\ge 4$ 与异策略上下文尚缺盆地 | [`proof/26`](proof/26-fa-basins-cones.md) **定理 26.1, 26.3, 推论 26.3a** | $\sigma$-解耦与等相关不变性；特征不变 $(H)$ 障碍 $\Lambda_G(y^\circ)$；零计算机 $B_\Phi(\mu)$ 全图盆地 $\varepsilon_{\rm crit}(\mu,G_\Phi)$ 与 $O(t^{-2})$；$(H)\setminus(H_\Lambda)$ 50 位 B&B 恢复证书；异偏置不同策略闭式 $C_{\rm bias}(\mu,\Delta_b)$ 盆地；提示特定 $\alpha\psi(q,a)$ 边界 | [`r33`](experiments/r33_fa_basins_cones.py) §S1–S2, §S4 / **盆地解析封闭，空隙 B&B 分实例认证** |
| 二元 Verifier / 对径反学习锥（`proof/08`, [`21`](proof/21-general-param.md) 定理 21.2） | 仅单方向 $d=1$ 与 $K=2,3$ 示例 | [`proof/26`](proof/26-fa-basins-cones.md) **定理 26.2** | 任意 $(K,d)$ 二元特征线性 softmax 精确有限-$G$ 全局守恒势 $\tilde J_{G,\delta}^{(S)}$；非正交 $K=2r$ 全维度坍缩上水平锥 $\mathcal U_{\mathrm{col}}$；双侧 Poisson $\Theta(1/G)$ 渐近标度 | [`r33`](experiments/r33_fa_basins_cones.py) §S3 / **完全解析封闭** |
| [`goal/proof/w1`](goal/proof/w1.md)–[`w4`](goal/proof/w4-c2-extensions.md) 有限 $G$ 样本 std 退化、$K=4$ 超 $(H)$ 与随机证伪 | 仅 W4.1a 推过一般参数；$k=1$ 一阶矩、$K$-无关特征盆地与 $d$-维 W3.1 仍局限于 tabular | [`goal/proof/w4`](goal/proof/w4-c2-extensions.md) **推论 W4.1a**；[`proof/27`](proof/27-fa-finite-g-stochastic.md) **定理 27.1–27.3** | 一般 FA $k=1$ 漂移与 $\Theta(\varepsilon)$ 一步方差、奖励幅度遗忘冻结子流形 $\mathcal M_{\rm frz}$；特征畸变下 $K$-无关整片样本 std 盆地与双侧 $t^{-1}$ 包络（覆盖 $\mu_0<\|\mu_{-0}\|_2$）；普适 $(H3''')$ 与三档 FA 噪声地板；$d$-维正定预条件线性 logistic 对 W3.1 的精确逐路径归约 | [`run_c2`](goal/results/run_c2.txt), [`r34`](experiments/r34_fa_finite_g_stochastic.py) §S1–S3 / **完全解析封闭** |
| [`proof/12`](proof/12-statistical-resolution.md), [`18`](proof/18-sampling-lower-bound.md), [`23`](proof/23-minimax-lower-bound.md) 统计分辨率与 Le Cam 1-bit 下界 | 方差界含 $\sqrt{2G}$ 且 $\Sigma\succeq (A-1)c_-$ 在 $|A|=\infty$ 失效；仅 1 维判别下界 | [`proof/28`](proof/28-fa-statistical-minimax.md) **定理 28.1–28.2** | 逐路径 Cauchy–Schwarz 得 $|A|$-无关与 $G$-无关界 $\mathbb E\|g_q^{(S)}\|_2^2\le \operatorname{tr} F_q(\theta)$；高维方向分辨率 $\Theta(\delta^{-2p})$；$d$-维 Assouad 超立方体下界 $\Omega(d\gamma^{-2})$ 与 $\Omega(d\delta^{-2p})$ 并含值次优性 $\frac{c-1}{16}$ 对比 Global-Std $O(d\log(d/\beta))$ | [`r35`](experiments/r35_fa_statistical_minimax.py) §S1–S3 / **完全解析封闭** |

---

## §1 符号律、三岔定理、有效秩余维与样本 Std 偏差（`proof/21`, `proof/24`）

1. **一般参数化符号律与 PSD 安全等价（[`proof/21`](proof/21-general-param.md) 定理 21.1 & 21.3）**：在任意平滑条件策略 $\pi_\theta(\cdot\mid q)$ 与 PSD 预条件子 $P(\theta)\in\mathbb S_+^d$ 下，瞬时期望目标变化率严格由归一化相关性矩阵 $M_{qr}^P(\theta)=\langle u_q, u_r\rangle_P$ 控制：
   $$
   \dot J(\theta)=Q^P(\theta)=\kappa_G\,\mu^\top D_{\sigma(\theta)} M^P(\theta)\,\mu.
   $$
   在异策略多动作线性 softmax（$d=4,K=3$，[`r28`](experiments/r28_general_param.out) §S4）上，$Q(0)=-0.147632$（$\cos=-0.358062$），且流非保守（$\|DF(0)-DF(0)^\top\|_F=0.090651>0$），到 $t=100$ 时 GRPO 使 $J$ 从 $-0.250636$ 跌至 $-5.291680$。
2. **FA 三岔定理与有效秩余维律（[`proof/24`](proof/24-fa-trichotomy-sample-bias.md) 定理 24.1）**：
   - **正支升级**：在梯度相关条件 $Q^P\ge c\|\nabla J\|_P^2$ 下建立连续积分界、离散两项界，以及逼近误差 $\varepsilon_{\rm approx}\ge 0$ 与 PL 指数 $\alpha\in[\frac12,1]$ 下的收敛速率升级（$\alpha=\frac12$ 指数收敛，$\alpha\in(\frac12,1]$ 多项式 $O(t^{-1/(2\alpha-1)})$）。
   - **零支与有效秩余维**：$Q^P=0$ 不等价于 $F=0$（[`r31`](experiments/r31_fa_trichotomy_sample.out) §S1 见证 $\mu=[0.415172, 0.257586, 0.327243]$ 上 $Q^P=-9.714\times 10^{-17}$ 而 $\|F\|_2=0.107399,\|\nabla J\|_2=7.376174$）。令 $r_{\rm eff}=\operatorname{rank}[u_1,\dots,u_K]$：过参数化（$K\le r_{\rm eff}$）下精确停滞集余维为 $d-K+1\ge 1$（实薄集，但 $Q^P<0$ 仍为开集）；一旦特征受限于秩 $r_{\rm eff}<K$ 的瓶颈子空间 $\mathcal V$（如低秩 LoRA），停滞条件 $0\in\operatorname{int}_{\mathcal V}\operatorname{conv}\{u_q\}$ 恢复为**开集**（[`r31`](experiments/r31_fa_trichotomy_sample.out) $200/200$ 扰动通过）。
3. **FA 逐路径进度与样本 Std 偏差迁移（[`proof/24`](proof/24-fa-trichotomy-sample-bias.md) 定理 24.2–24.4）**：
   - **Fisher-相容非负性**：$\langle g^{(S)}, \nabla J\rangle_P = w\,\widehat{\operatorname{Cov}}_G(x, \langle S,\nabla J\rangle_P)$；取 NPG $P=F(\theta)^\dagger$ 并在 Score-相容（可实现）奖励下得逐路径 $\langle g^{(S)},\nabla J\rangle_{F^\dagger}=ws^2\ge 0$。[`r31`](experiments/r31_fa_trichotomy_sample.out) §S2 以精确 `Fraction` 分离：可实现路径欧氏内积为 $-16/529<0$ 而 NPG 为 $+1/2>0$；不可实现奖励在 NPG 下亦可取负 $-3<0$。
   - **普适 FA $O(1/G)$ 展开与机制二分**：利用 $\operatorname{Cov}(N_q,\delta_{q,G})$ 精确恒等式与指数尾部截断导出三项 $O(1/G)$ 展开（含三阶斜度旋转 $-J_q^{(3)}/(2G\sigma_q^3)$ 与四阶矩矫正项，[`r31`](experiments/r31_fa_trichotomy_sample.out) §S3 四阶矩项范数 $0.0109$、三项式残差按 $G^{-2}$ 衰减而缺项两项式仅按 $G^{-1}$ 衰减）。纯二值奖励嵌入 Bay & Yearick 恒等式无旋转；而三级异策略线性 softmax（$\|\pi_1-\pi_2\|_2=0.033616$）经 50 位区间算术在 $G=3$ 认证反转：$Q_{\rm pop}^P(G=3)\approx +0.020879>0$ 而 $Q_{\rm samp}^P(G=3)\approx -0.017148<0$（反转延续至 $G=6$，$G\ge 8$ 恢复为正）。
   - **群等变符号迁移（定理 24.4）**：在 $\delta=0$（或各 prompt 等尺度 $\lambda_q\equiv 1$ 下的任意 $\delta\ge 0$）及群等变 + 对合奇性 + Score-相容假设下，全 prompt 共享正缩放 $c_G>0$ 且 $\cos_P$ 对 $G$ 严格不变（[`r31`](experiments/r31_fa_trichotomy_sample.out) §S4 在 $d=3,K=3,|\mathcal A|=4$ 非均匀策略上 $\cos_P\equiv -0.68108152$ 贯穿 $G=2,3,4,6,8$）。

---

## §2 一般平滑 FA 边界吹起、异质 Margin 谱、正性失明与 State-Tied 序列（`proof/25`）

1. **耦合平滑 FA 吹起与异质 Margin 谱（[`proof/25`](proof/25-fa-boundary-blowup.md) 定理 25.1–25.2）**：
   沿全提示联合边界 $\varepsilon_{\max}\to 0$，标准差与归一化方向分别展开为 $\sigma_q=\sqrt{\varepsilon_q}s_q(1+O(\varepsilon_q))$ 与 $u_q=\sqrt{\varepsilon_q}\tilde\psi_q+O(\varepsilon_q^{3/2})$，形成耦合 ODE $(\dot\varepsilon_p,\dot y_{p,c})$（[`r32`](experiments/r32_fa_boundary_blowup.out) §S1 二次 logit 验证到 $\varepsilon_{\max}=1.434\times 10^{-8}$ 时 $\sigma$ 误差 $6.307\times 10^{-9}$、$\dot\varepsilon$ 误差 $2.073\times 10^{-8}$、$\dot y$ 误差 $2.379\times 10^{-13}$）。线性 softmax 沿正间隔射线 $\gamma_q>0$ 产生**异质幂律谱**：
   $$
   \varepsilon_q(t)\propto t^{-2\gamma_q/\gamma_{\min}},
   $$
   即最慢 prompt 维持 $t^{-2}$ 速率而高 margin prompt 以更陡幂指数衰减（[`r32`](experiments/r32_fa_boundary_blowup.out) §S2 在 1D $\gamma_2/\gamma_1=2$ 实测 $t^2\varepsilon_1=10.642629$ vs 理论 $10.662224$，$t^4\varepsilon_2=83.909183$ vs $84.218454$；2D 对齐锥实测幂指数 $3.2414$）；相反当内积为负（$\langle\psi_2,\psi_1\rangle=-0.50$）时最慢 prompt 主动推离最优 prompt 造成射线失稳（$\dot\varepsilon_2=+4.932336\times 10^{-9}>0$）。
2. **正性判据的结构性失明（[`proof/25`](proof/25-fa-boundary-blowup.md) 定理 25.3）**：Population std 下 $Q^P/\|\nabla J\|_P^2=\Theta(\pm\varepsilon_{\max}^{-1/2})\to\pm\infty$，因此边界满足 $Q^P\ge c\|\nabla J\|_P^2$ 无法区分真正最优边界与次优吸引边界（[`r32`](experiments/r32_fa_boundary_blowup.out) §S3 次优点从 `+8.1736e-01` 升至 `+6.9007e+02`、反学习点从 `-5.1975e-01` 降至 `-4.3426e+02`，而 $\times\sqrt{\varepsilon_{\max}}$ 精确守恒于 $+0.124180$ 与 $-0.078146$；样本 std $G=4$ 因退化回落为 $+0.184$ 与 $-0.170$ 的 $O(1)$ 有界比值）。
3. **State-Tied（跨层全参数共享）自回归序列——关闭 O-6（[`proof/25`](proof/25-fa-boundary-blowup.md) 定理 25.4）**：
   - **鞅正交分解**：即便跨层复用同一 $\theta$，序列 Fisher 仍精确满足 $F_{\rm seq}=\sum_{h=1}^H\mathbb E_{y_{<h}}[F_h(\theta\mid y_{<h})]$（[`r32`](experiments/r32_fa_boundary_blowup.out) §S4a $H=3,V=3,d=4$ 误差 $7.103\times 10^{-16}$）；
   - **一般结局奖励的 Off-Path 后缀项**：$\nabla_\theta J=\sum_{h=1}^H\varepsilon_h\sum_{b\ne y_h^\star}y_{h,b}[\Delta_h(b)\psi_{h,b}+\nabla_\theta Q_\theta(y_{<h}^\star,b)]+O(\varepsilon^2)$，省略 $\nabla_\theta Q_\theta$ 将导致 $\Theta(1)$ 不可消相对误差（[`r32`](experiments/r32_fa_boundary_blowup.out) §S4b 在 $\varepsilon_{\max}=8.050\times 10^{-7}$ 下含 $\nabla_\theta Q_\theta$ 误差 $1.550\times 10^{-6}$ vs 缺项卡在 $2.838\%$）；
   - **$H^2$ 建设性加速与破坏性干涉**：Exact-Match 对称共享（$C_{hh'}\equiv c>0$）相对前缀不共享实现精确 $H^2$ 倍加速（[`r32`](experiments/r32_fa_boundary_blowup.out) §S4c $H=2,3$ 实测加速比 $3.9730, 8.9025$ 对理论 $4, 9$）；而负跨层耦合 $C_{12}=-0.5$、$\varepsilon_2/\varepsilon_1=27.26>2.0$ 触发 $\dot\varepsilon_1=+1.022132\times 10^{-3}>0$ 的跨层恶化。

---

## §3 特征预处理盆地、普适 $(H)$ 障碍、空隙恢复与多维坍缩锥（`proof/26`）

1. **特征预处理与线性化神经 Softmax（[`proof/26`](proof/26-fa-basins-cones.md) 定理 26.1）**：
   由切线核/特征 Gram 矩阵 $G_\Phi=\alpha I_K+\rho\mathbf 1\mathbf 1^\top + E$ 驱动流 $\dot z=G_\Phi F_{\mathrm{tab}}(\pi)$：
   - **等相关不变性**：均匀相关性 $\rho\mathbf 1\mathbf 1^\top$ 在几率空间彻底隐身（$\Pi G_{\rm eq}F_{\rm tab}=\alpha\Pi F_{\rm tab}$）；
   - **普适特征不变 $(H)$ 障碍**：沿 $y^\circ_b=\mu_b^2/\|\mu_{-a}\|_2^2$ 处处精确成立 $\Lambda_G(y^\circ)=\kappa_G(\mu_a-\|\mu_{-a}\|_2)u(y^\circ)^\top G_\Phi u(y^\circ)$，因此任意对称 $G_\Phi\succ 0$ 下 $(H)$ 仍是必要边界障碍；
   - **零计算机 $B_\Phi(\mu)$ 全图盆地与 $O(t^{-2})$ 冻结**：在 $(H)$ 下纯解析证明扰动界 $B_\Phi(\mu)=\sqrt{\mu_a^2+\frac{K-1}{K}\max_{b\ne a}\mu_b^2}$（[`r33`](experiments/r33_fa_basins_cones.out) §S1 10,000 次检验最小松弛 $1.238\times 10^{-1}\ge 0$），给出闭式全图阈值 $\varepsilon_{\rm crit}(\mu,G_\Phi)=\frac{\alpha(\mu_a-M_\Lambda^{(a)})-\|E\|_2 B_\Phi(\mu)}{\alpha(\mu_a-\frac12 M_\Lambda^{(a)})}$（`K3_witness` $\varepsilon_{\rm crit}=0.325759$、`K4_wide` $\varepsilon_{\rm crit}=0.513614$，均从 $0.98\varepsilon_{\rm crit}$ 以精确 $4/\Lambda_G^2 t^2$ 冻结）；
   - **$(H)\setminus(H_\Lambda)$ 空隙预处理恢复**：在 tabular 流失效的 $\mu=(426/1000,374/1000,200/1000)$（$y_1=7033/10000$ 处 $\Lambda_{\mathrm{tab}}\approx -0.0011243053<0$）上，预处理 $G_\Phi=\mathrm{diag}(1,3/10,3/2)$（$G=8$）经 50 位 `mpmath.iv` B&B 在整个二维全图盒 $[0,0.005]\times[0,1]$ 上认证 $\inf g_G \ge 0.0008840441\dots > 0$（[`r33`](experiments/r33_fa_basins_cones.out) §S2）。
2. **任意 $(K,d)$ 二元特征线性 Softmax 坍缩锥与 Poisson 标度（[`proof/26`](proof/26-fa-basins-cones.md) 定理 26.2）**：
   对任意 $(K,d)$、任意有限 $G\ge 2$ 及 $\delta\ge 0$，二元样本 std 期望场 $\mathbb E[g^{(S)}]=\nabla_\theta\tilde J_{G,\delta}^{(S)}$ globally conservative（[`r33`](experiments/r33_fa_basins_cones.out) §S3 $K=5,d=2,G=6,\delta=0.05$ 数值梯度误差 $3.146\times 10^{-11}$）。在非正交行满秩多对反径子模型（$\rho_j\in(e^{-b_j},e^{-b_j/2})$）中，真最优 $\theta^\star_J$ 落在开上水平坍缩锥 $\mathcal U_{\rm col}$ 内时全体 $r$ 个少数/高偏置提示同时以 $\lim_{t\to\infty}p_{j,-}=0$ 坍缩（$d=2,K=4$ 实测 $J$ 由 $0.955168$ 跌至 $0.930049$，$p_{\min}=(0.00098, 0.00050)$）；而在有限 $G$（$\delta=0$）下，均衡解严格满足双侧 Poisson $1/G$ 标度律（$b=2.0, \rho=0.2500$ 下 $G\cdot p_-\to e^b\lambda^\star=4.390786$；$b=4.0, \rho=0.1111$ 下 $G\cdot p_-\to 68.517715$）。
3. **异偏置不同策略上下文线性 Softmax（[`proof/26`](proof/26-fa-basins-cones.md) 定理 26.3 & 推论 26.3a）**：
   即使每个提示策略 $\pi_q(\cdot)\propto\exp(\Phi_0\theta+b_q)$ 互异，在纯 one-hot 奖励下场仍**精确守恒**（$\|DF(0)-DF(0)^\top\|_F=4.277\times 10^{-11}$），而微小三级奖励微扰即破坏守恒性（$\|DF-DF^\top\|_F=0.014736>0$）。证明全单形闭式偏置上界 $C_{\rm bias}(\mu,\Delta_b)$（$K=3,\Delta_b=0.04$ 下 $C_{\rm bias}=0.111994$，10,000 次检验最大比值 $0.145864\le 1.0$），确立全图冻结盆地 $\varepsilon_{\rm crit}^{\rm ctx}=0.058827$（[`r33`](experiments/r33_fa_basins_cones.out) §S4 验证 `one-hot` 与 `3-level non-cons` 均使 $\min_q \pi_q(0)>0.99996$）。推论 26.3a 界定若特征自身随 $q$ 与 $\theta$ 乘性耦合（$\alpha\psi(q,a)$），则仅在有界参数球 $\|\theta\|_2\le R$ 局部适用。

---

## §4 有限 $G$ 样本 Std 退化、$(H)$ 外特征盆地与随机噪声地板（`proof/27`, `goal/w4`）

1. **FA $k=1$ 退化规律与冻结子流形（[`proof/27`](proof/27-fa-finite-g-stochastic.md) 定理 27.1）**：沿边界 $\varepsilon_{\max}\to 0$，样本 std 的主导漂移由 $\varepsilon^{3/2}$ 退化至 $\varepsilon^2$，一步方差由 $O(1)$ 退化至 $\Theta(\varepsilon)$，三阶中心绝对矩由 $O(\eta^3\varepsilon^{5/2})$ 退化至 $O(\eta^3\varepsilon^4)$（[`r34`](experiments/r34_fa_finite_g_stochastic.out) §S1 异策略 $d=3,K=2$ 精确枚举相对误差达 $10^{-5}$–$10^{-4}$）；且样本 std 遗忘回报幅度只保留 $\operatorname{sgn}(\Delta_{q,b})$，产生 FA 冻结子流形 $\mathcal M_{\rm frz}$（跨尺度 $(1,3,10)$ 冻结子流形上 $\max\|\mathbb E[g^{(S)}]\|=1.883\times 10^{-17}$）。
2. **特征预条件样本 Std 超越 $(H)$ 的 $K$-无关整片盆地（[`proof/27`](proof/27-fa-finite-g-stochastic.md) 定理 27.2）**：推广 [`goal/proof/w4`](goal/proof/w4-c2-extensions.md) 定理 W4.2，在仅需 $\mu_0>\mu_{\max}$ 与小特征畸变 $\|E\|_2 < \alpha(\mu_0-\mu_{\max})/\mu_0$ 的条件（宽于 $(H)$）下确立 $K$-无关整片盆地与双侧 $t^{-1}$ 包络（[`r34`](experiments/r34_fa_finite_g_stochastic.out) §S2 在 $\mu=(0.36,0.22,0.21,0.21)$ 使 $(H)$ 失败且 $\|E\|_2=0.0600$ 时，仍认证 $G=4,8,16$ 盆地 $\varepsilon_1^{\rm samp}=0.098584, 0.034465, 0.012467$ 及双侧 $t^{-1}$ 包络）。
3. **FA 随机吹起 W2.5′、三档噪声地板与普适预条件证伪（[`proof/27`](proof/27-fa-finite-g-stochastic.md) 定理 27.3，[`goal/w4`](goal/proof/w4-c2-extensions.md) 推论 W4.1a）**：
   - 全局建立普适逐路径对数增量界 $|\Delta\log\varepsilon_q|\le 2B_\phi\eta\|P_n\hat g\|_2$（[`r34`](experiments/r34_fa_finite_g_stochastic.out) §S3 5,000 步最大比 $0.744792\le 1.0$），验证 W2.5′ 的 $(H3''')$ 与三档 FA 噪声地板（`K3_witness` $G=8,\eta=0.01$ 下 $\varepsilon_\star^{\rm step}=2.480049$、$\varepsilon_\star^{\rm cont}=0.024800$、$\varepsilon_\star^{\rm acc}=8.377678\times 10^{-5}$）；
   - 推论 W4.1a 将“全同群组精确冻结导致 $\alpha>1$ 分布收敛不可能”推广到一切无记忆 PSD 预条件更新；且对任意 $d$-维正定预条件线性 logistic 策略，令 $\tilde\eta=\frac12\eta\|\phi\|_P^2$ 即精确逐路径归约到 [`goal/proof/w3`](goal/proof/w3.md) §W3.1 的一维有理核（[`r34`](experiments/r34_fa_finite_g_stochastic.out) $d=4$ 最大误差 $1.388\times 10^{-17}$）。

---

## §5 $|A|$-无关方差界、统计分辨率与 $d$-维 Assouad Minimax 下界（`proof/28`）

1. **$|A|$-无关与 $G$-无关全局二阶矩上界（[`proof/28`](proof/28-fa-statistical-minimax.md) 定理 28.1）**：由单条采样路径上的 Cauchy–Schwarz 精巧消去 $\sqrt{G}$ 因子，在任意 $|\mathcal A_q|\le \infty$ 与任意 $G\ge 2$ 下均逐路径成立 $\|g_q^{(S)}\|_2\le (\frac1G\sum_i\|S_q(a_{q,i};\theta)\|_2^2)^{1/2}$ 与 $\mathbb E[\|g_q^{(S)}\|_2^2\mid\theta]\le \operatorname{tr} F_q(\theta)$（[`r35`](experiments/r35_fa_statistical_minimax.out) §S1 跨越 $|A|\in\{4,20,100\}$、$G\in\{4,16,32\}$ 全比值 $\le 0.996274\le 1.0$，期望均显著低于 $\operatorname{tr}(F)$）。由此直接修复 [`proof/16`](proof/16-reductions.md) 注 16.1″(b)，得到 $|A|$-无关的镜像方向分辨率 $\Theta(\delta^{-2p})$。
2. **$d$-维 Assouad 超立方体 Minimax 下界与值次优性分离（[`proof/28`](proof/28-fa-statistical-minimax.md) 定理 28.2）**：
   在 $2^d$ 个多任务线性 softmax 池 $\mathcal P_d$ 与仅观测归一化梯度的黑箱预言机上：
   - **$\delta=0$ 离散预言机**：per-prompt GRPO 精确相邻 KL 为 $\frac1d(1-2^{-(G-1)})2\gamma\log\frac{1+2\gamma}{1-2\gamma}$，Assouad 引理给出样本轮数 $N\le \Omega(d\gamma^{-2})$ 时必定产生 $\ge d/4$ 个错判坐标与真实值次优性 $\ge\frac{c-1}{16}$（[`r35`](experiments/r35_fa_statistical_minimax.out) §S2a 枚举与闭式误差 $<10^{-14}$；§S2b $d=4,G=8,c=10,\gamma=0.05$ 下 GRPO $N=99$ 错判 Hamming $1.250\ge 1.007$、值差距 $0.789\ge 0.567$），而 known-scale global-std 仅需 $O(d\log(d/\beta))$ 次查询（$N=39$ 时 Hamming $0.0050$）；
   - **$\delta>0$ 平滑核噪声预言机**：无论是单 prompt 每轮还是全 $d$ 坐标批，按总 prompt 评价次数计皆统一为 $N_{\rm prompt}=\Omega(d\delta^{-2p})$ 对比 Global-Std 的 $O(d\log d)$（[`r35`](experiments/r35_fa_statistical_minimax.out) §S3 $d\in\{2,4,8\}$ 验证 $N_{\min}\delta^2/d\to 0.0775$、$N_{\min}\delta^4/d\to 0.06377$）。

---

## §6 诚实开放边界（Open Boundaries）

各文件末节“本文件不声称的内容”严格界定以下仍在理论闭合范围之外的边界：
1. **带动量优化器（$\beta_1>0$，如 AdamW / Heavy-Ball）**：推论 W4.1a 与定理 27.3(c)(i) 依赖于无记忆更新规则在全同群组下 $P_n\hat g_n\equiv 0$；存在非零历史动量缓冲时冻结机制不自动适用。
2. **NTK 线性化区外的深层特征演化网络**：定理 26.1 与定理 27.2 假设特征映射（及其 Gram 矩阵 $G_\Phi$）固定或处于线性化机制；当网络内部表征随 $\theta$ 大幅演化时，$G_{\Phi(\theta)}$ 随时间改变，无法套用常系数扰动界 $\|E\|_2$。
3. **$K\ge 4$ 时 $(H)\setminus(H_\Lambda)$ 的统一闭式恢复半径**：定理 26.1(d) 通过 50 位区间分支定界证明某些在 tabular 下属于 $(H)\setminus(H_\Lambda)$ 的池存在可恢复正盆地的预条件矩阵 $G_\Phi$，但对一般 $K\ge 4$ 尚未证明与实例无关的统一解析恢复公式。
4. **大振幅多级非守恒上下文奖励的闭式全图半径**：定理 26.3(b) 的解析常量 $C_{\rm bias}(\mu,\Delta_b)$ 对纯 one-hot 异偏置奖励严格成立；存在大振幅多级奖励时非守恒效应可使轨迹不再保持同一闭式半径。
5. **超越黑箱一阶随机梯度预言机**：定理 28.2 的 $\Omega(d\gamma^{-2})$ 与 $\Omega(d\delta^{-2p})$ 下界严格针对于“只观察 per-prompt 归一化梯度向量”的一阶黑箱预言机，不限制直接读取原始标量回报表的全信息算法。

---

## §7 文献定位与显式致谢

- **单提示二值有限 $G$ 样本标准差恒等式（显式致谢）**：单提示 $\delta=0$ 二元 $\{0,1\}$ 奖励在群大小 $G$ 下的精确期望公式 $\mathbb E[g_q^{(S)}]=\mathbb E[\sqrt{\hat p(1-\hat p)}]\,\nabla_\theta\operatorname{logit}(p_q)$ 严格归功于 **Bay & Yearick (`arXiv:2607.00152`, Theorem 1)**。本文档系列（定理 24.3(c) 与定理 26.2(a),(c)）的增量工作是在其基础上将该恒等式嵌入一般参数化多提示相关性二次型 $Q_{\rm samp}^P$、推广至任意 $(K,d)$ 全局实解析守恒势函数与坍缩锥，并推导双侧 Poisson $\Theta(1/G)$ 均衡标度。
- **与 Dr. GRPO 等方法及经典 PG 收敛文献的定位**：
  - 相对于 Liu et al. (Dr. GRPO) 在经验上移除 `std` 归一化以消除难度/长度偏置，本项目（定理 21.1–21.3、24.3–24.4、26.2、28.2）从纯理论上刻画了**保留逐提示标准差归一化**在函数逼近下引发的非保守环流、尺度异质反学习、少数提示坍缩与 $d$-维样本复杂度瓶颈，同时澄清在**全局尺度**或等尺度（及单调群等变）下不会出现尺度驱动反学习；
  - 相对于 Mei et al. (2020) 与 Agarwal et al. (2021) 关于常规策略梯度（Softmax PG / NPG）的非一致 PL 与全局收敛分析，本工作揭示 GRPO 的逐提示 $\sigma_q^{-1}$ 分母不仅把局部最优邻域边界速度从经典指数/多项式改为边界奇异 $\varepsilon^{3/2}$ ($O(t^{-2})$) 与退化 $\varepsilon^2$ ($O(t^{-1})$)，而且引入了 NPG 亦无法消除的可实现跨提示旋转（定理 24.2(b) 仅保单提示 Score-相容逐路径非负，不保多提示线性加权正性）与次优边界吸引（定理 25.3）。

---

## §8 可复现性总表（全脚本零出错验证清单）

| 脚本 / 存档 | 对应证明模块 | 运行命令（相对 `grpo/`） | 关键验证断言与实测标志 |
| :--- | :--- | :--- | :--- |
| [`r28_general_param.py`](experiments/r28_general_param.py) | `proof/21` 定理 21.1–21.3 | `python3 experiments/r28_general_param.py` | 符号残差 `0`；PSD 等价 `1000/1000`；非保守 `0.090651`；`ALL R28 CHECKS PASSED (exit 0)` |
| [`goal/infra/verify_c2.py`](goal/DELIVERY.md) / [`run_c2.txt`](goal/results/run_c2.txt) | `goal/w4` Cor W4.1a & Thm W4.2 | 见 `goal/results/run_c2.txt`（已存档） | $K=3,4$ 多项式枚举；$(H)$ 外 $K=4$ $t^{-1}$ 包络；`ALL GOAL C2 EXTENSION CHECKS PASSED (exit 0)` |
| [`r31_fa_trichotomy_sample.py`](experiments/r31_fa_trichotomy_sample.py) | `proof/24` 定理 24.1–24.4 | `python3 experiments/r31_fa_trichotomy_sample.py` | `Q^P=-9.714e-17` 非停滞；Rank-2 `200/200`；有理 NPG/欧氏证书；50 位 $G=3$ 反转；`cos_P=-0.68108152` 不变；`ALL R31 CHECKS PASSED (exit 0)` |
| [`r32_fa_boundary_blowup.py`](experiments/r32_fa_boundary_blowup.py) | `proof/25` 定理 25.1–25.4 | `python3 experiments/r32_fa_boundary_blowup.py` | 二次 logit 吹起误差 $\le 10^{-8}$；异质幂律；正性失明 `690.07`；State-Tied $H^2$ 加速 & 干涉；`ALL R32 CHECKS PASSED (exit 0)` |
| [`r33_fa_basins_cones.py`](experiments/r33_fa_basins_cones.py) | `proof/26` 定理 26.1–26.3, 26.3a | `python3 experiments/r33_fa_basins_cones.py` | Sympy 恒等式 `0`；50 位 B&B 全图 `inf g_G > 0`；2D 坍缩 & Poisson $1/G$；$C_{\rm bias}$ 全图盆地；`ALL R33 CHECKS PASSED (exit 0)` |
| [`r34_fa_finite_g_stochastic.py`](experiments/r34_fa_finite_g_stochastic.py) | `proof/27` 定理 27.1–27.3 | `python3 experiments/r34_fa_finite_g_stochastic.py` | $k=1$ 漂移/方差枚举误差 $\sim 10^{-4}$；$K=4$ $(H)$ 外盆地；5,000 步 `(H3''')`；$d=4$ W3.1 误差 `1.388e-17`；`ALL R34 CHECKS PASSED (exit 0)` |
| [`r35_fa_statistical_minimax.py`](experiments/r35_fa_statistical_minimax.py) | `proof/28` 定理 28.1–28.2 | `python3 experiments/r35_fa_statistical_minimax.py` | $|A|=100$ 比值 $\le 1$；KL 误差 $<10^{-14}$；MC Assouad Hamming vs Global-Std 分离；$p=1,2$ 标度；`ALL R35 CHECKS PASSED (exit 0)` |
| [`r36_fa_verify_all.py`](experiments/r36_fa_verify_all.py) | 全局一键总校验 + FA DAG + MD5 | `python3 experiments/r36_fa_verify_all.py` | 运行全部 `r28, r31..r35, r17_dag`；核验 FA 依赖无环；校对小数与全部 9 个冻结 `goal/` MD5 |
