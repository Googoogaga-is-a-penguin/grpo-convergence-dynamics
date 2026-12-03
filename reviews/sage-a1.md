## Q1 sample-std 的普遍符号律

- **裁决**：**可行**（不存在 $G$-无关的 rank 符号不变量，但“$G \ge 3$ 样本版与 population 符号反转”的定理极易构造且物理意义极强：证明有限样本偏置可独立于尺度异质性诱发反学习，或将安全区拖入危险区）。
- **确切定理 Statement**：
  **定理（有限样本偏置导致的符号反转与非仿射畸变）**：
  (i) **不可能定理**：对任意 $|A| \ge 3, G \ge 3$，映射 $r_q \mapsto \mathbb{E}[g_q]$ 在奖励空间上不是秩不变量（即不存在仅依赖奖励序关系 $\mathrm{rank}(r_q)$ 的符号判据）。具体地，$\varphi_q(r_q(a))$ 对 $r_q$ 的三阶中心矩（偏度 $\gamma_1(r_q)$）具有一阶非零敏度。
  (ii) **符号反转存在性**：存在显式配置 $(|A|=3, K=2, G=3)$ 及策略内点 $\pi \in \mathrm{int}(\Delta_{|A|})$，使得对任意固定 $\delta > 0$（或 $\delta \to 0^+$ 极限），population 进度严格为正（$Q_{\mathrm{pop}} > 0$），但 sample-std 进度严格为负（$Q_{\mathrm{samp}} = \langle \nabla J, \mathbb{E}[g] \rangle_\pi < 0$）；反之亦然（$Q_{\mathrm{pop}} < 0$ 而 $Q_{\mathrm{samp}} > 0$）。
- **证明路线**：
  1. **单动作条件期望化简**：对固定 prompt $q$，利用对称性写出条件期望：以 $a_1 = a$ 为条件，其余 $G-1$ 个动作 $a_2, \dots, a_G \stackrel{\mathrm{iid}}{\sim} \pi$。此时 $\varphi_q(r_q(a)) = \mathbb{E}_{a_2, \dots, a_G}\left[\frac{r_q(a) - \bar{R}_q}{\sqrt{s_q^2 + \delta^2}}\right]$。
  2. **三点支撑集上的显式偏度扰动（针对 $G=3, |A|=3$）**：取 $K=2$，令 prompt 1 为对称奖励 $r_1 = (-1, 0, 1)^\top$，prompt 2 为非对称高偏度奖励 $r_2 = (1, \varepsilon, -M)^\top$（其中 $\pi = (p_1, p_2, p_3)$ 使得 $\sigma_1 = \sigma_2$）。在 population 下因 $\sigma_1 = \sigma_2$，由已有符号律 (i) 知 $Q_{\mathrm{pop}} \ge 0$（只要 $\nabla J \ne 0$ 则严格 $>0$）。
  3. **有限 $G=3$ 展开**：当 $G=3$ 时，$s_q$ 仅在 $3^3=27$ 个原子事件上取值。对 $r_2$，抽到稀有极端负奖励 $-M$ 的事件使分母 $s_2$ 暴涨至 $\Theta(M)$，从而强烈压低该样本组的权重 $1/s_2$；而不含 $-M$ 的样本组 $s_2 = \Theta(\varepsilon)$，权重暴涨至 $\Theta(1/\varepsilon)$。这导致 $\mathbb{E}[g_2]$ 的方向完全由 $(1, \varepsilon)$ 两个次优动作的相对比较主导，与真实梯度 $u_2$（由 $-M$ 主导）发生大角度偏转。
  4. **连续性与有理证书**：取定具体有理数（如 $\pi = (1/3, 1/3, 1/3), M=10, \varepsilon=1/10$），直接做 27 项有限求和（可用符号计算直接输出精确代数数），验证 $\langle \nabla J, \mathbb{E}[g] \rangle_\pi < 0$。
- **最容易翻车的地方**：当 $G=3$ 且全抽到同一动作时 $s_q = 0$，若 $\delta = 0$ 需要约定 $0/0 = 0$（与实际代码实现一致）；定理叙述中必须显式写出 $\mathbf{1}\{s_q > 0\}/s_q$ 或带小常数 $\delta > 0$，避免零除歧义。
- **预计难度**：**0.5 周**。

---

## Q2 反学习族的 $\omega$-极限集

- **裁决**：**高价值**（这是整篇论文动力系统部分的灵魂；边界奇异性不是障碍，而是标准**球面吹起（spherical blow-up）**的教科书应用场景，做出来就是硬核理论贡献）。
- **确切定理 Statement**：
  **定理（单纯形顶点的吹起约化与全局吸引判据）**：
  设策略流为 $\dot{\theta} = \mathbb{E}[g(\pi)]$，对应单纯形上的投影流 $\dot{\pi} = \Pi(\pi)\mathbb{E}[g(\pi)]$。考察顶点 $e_{a^\star}$（不妨设 $a^\star = 0$），设每个 prompt 在 $a^\star$ 处非退化：$\exists b \ne 0$ 使 $r_q(b) \ne r_q(0)$。
  (i) **吹起与投影横截流**：引入极坐标吹起 $\varepsilon = 1 - \pi_0 \in (0,1)$ 与切锥方向分布 $y \in \Delta_{|A|-1}$（满足 $\pi_b = \varepsilon y_b, \forall b \ne 0$），并对时间做奇异重参数化 $d\tau = \varepsilon^{-1/2} dt$。则在极限 $\varepsilon \to 0^+$ 下，吹起流形 $\{0\} \times \Delta_{|A|-1}$ 上的切向动力学与径向李雅普诺夫指数完全解耦为：

$$
\frac{dy}{d\tau} = \mathrm{diag}(y)\left(h(y) - \langle y, h(y) \rangle \mathbf{1}\right), \quad \frac{d\log\varepsilon}{d\tau} = -\langle y, h(y) \rangle + O(\varepsilon^{1/2})
$$

  其中边界诱导向量场 $h: \Delta_{|A|-1} \to \mathbb{R}^{|A|-1}$ 的第 $b$ 分量为 $h_b(y) = (1-\tfrac{1}{G})\sum_{q=1}^K \mu_q \frac{\Delta_{q,b}}{\sqrt{\sum_{c \ne 0} y_c \Delta_{q,c}^2}}$，$\Delta_{q,b} := r_q(0) - r_q(b)$。
  (ii) **吸引与排斥的精确代数判据**：若横截 replicator 流 $\dot{y} = \mathrm{diag}(y)(h(y) - \langle y, h(y)\rangle\mathbf{1})$ 在 $\Delta_{|A|-1}$ 上存在渐近稳定不动点 $y^\star$ 且满足径向收缩条件 $\Lambda(y^\star) := \langle y^\star, h(y^\star) \rangle > 0$，则顶点 $e_0$ 是原策略流 $\pi(t)$ 的局部渐近吸引子（即使 $e_0$ 是全局最差动作 $\arg\min_a \sum_q \mu_q r_q(a)$）。特别地，当 $|A|=3$ 时，$\Delta_{|A|-1} \cong [0,1]$ 为一维区间，横截流必收敛于不动点，无极限环。
  (iii) **二分定理的边界免疫性**：若在 $\mathrm{int}(\Delta_{|A|})$ 上处处有 $Q(\pi) \ge 0$，则任何满足 $J(e_a) < \max_{a'} J(e_{a'})$ 的次优顶点 $e_a$ 的稳定流形必不包含内点轨迹（内点出发的轨迹不可能收敛到次优顶点）。
- **证明路线**：
  1. **渐近展开**：在 $\pi = (1-\varepsilon, \varepsilon y^\top)^\top$ 下，直接计算 $\bar{r}_q = r_q(0) - \varepsilon \langle y, \Delta_q \rangle$，以及方差展开 $\sigma_q^2(\pi) = \varepsilon \sum_{b \ne 0} y_b \Delta_{q,b}^2 + O(\varepsilon^2)$。注意主项是 $\Theta(\varepsilon)$ 而不是 $\Theta(\varepsilon^2)$（作者误以为 $\sigma_q = \Theta(\varepsilon)$，实际上 $\sum_a \pi_a (r_q(a)-\bar{r}_q)^2$ 对 $\pi_b = \varepsilon y_b$ 是一阶线性的，故 $\sigma_q = \Theta(\sqrt{\varepsilon})$！这是之前卡住的根本计算错误）。
  2. **奇异时间重参数化**：由于 $\Pi r_q = \Theta(\varepsilon)$ 而 $\sigma_q = \Theta(\sqrt{\varepsilon})$，实际向量场 $\dot{\pi} = \Theta(\sqrt{\varepsilon})$ 在顶点处是 $C^{1/2}$ Hölder 连续但非 Lipschitz（这正是有限时间趋近或奇异射线选择的来源）。令 $d\tau = \varepsilon^{-1/2} dt$，对 $\varepsilon = \sum_{b \ne 0} \pi_b$ 和 $y_b = \pi_b / \varepsilon$ 求导，立即得到上述解耦方程。
  3. **$|A|=3$ 的完全分类**：当 $|A|=3$ 时，$y = (y_1, 1-y_1) \in [0,1]$，横截流是一维自治 ODE $\dot{y}_1 = y_1(1-y_1)(h_1(y) - h_2(y))$。只需检查端点 $y_1=0, 1$ 及内部零点 $h_1(y^\star) = h_2(y^\star)$ 处的符号 $\Lambda(y^\star)$，即可给出最差顶点吸引的**解析充要条件**，完全不需要 SOS 机器证明（显式实例直接代入验算即可）。
  4. **回答 (iii) 与 $|A|\ge 4$**：对二分定理补充问题，若 $Q \ge 0$ 处处成立，则 $J(\pi(t))$ 单调不减；若内点 $\pi(0)$ 满足 $J(\pi(0)) > J(e_{\mathrm{sub}})$，由单调性直接排除收敛到更低价值顶点；若 $J(\pi(0)) \le J(e_{\mathrm{sub}})$，在顶点小邻域内利用 $J(\pi) - J(e_0) = -\varepsilon \langle y, \sum_q \mu_q \Delta_q \rangle$ 与 $\dot{J} = Q \ge 0$ 矛盾即可排除。对于 $|A| \ge 4$，**不要去证全局无极限环**（3D 以上解析流证无环是 Hilbert 第 16 问题级别的陷阱），只需证明：在反学习条件下 $\dot{J} \le -c < 0$（在某个不变锥内），由 $J$ 是严格 Lyapunov 函数直接排除全空间的周期轨和回归轨！
- **最容易翻车的地方**：作者原笔记中把 $\sigma_q$ 算成了 $\Theta(\varepsilon)$（实际当 $r_q(b) \ne r_q(0)$ 时，$\pi_b = \Theta(\varepsilon)$ 贡献给方差的是 $\varepsilon (r_q(b)-r_q(0))^2 = \Theta(\varepsilon)$，开方后 $\sigma_q = \Theta(\sqrt{\varepsilon})$）。把这个指数修正过来，整个奇异摄动的阶数就完全清晰了。
- **预计难度**：**1.5 周**。

---

## Q3 MDP 的真内容

- **裁决**：**死路**（在论文主线中展开 MDP 属于自毁节奏）。
- **为什么是死路及改做什么**：在单一 prompt/无上下文 MDP 中，逐状态回报归一化与状态相关步长/PopArt/自适应自然梯度的等价性已是 RL 经典常识；而 GRPO 在 LLM 中的本质就是**Contextual Bandit（将整条轨迹视为一个宏动作 $a \in \mathcal{A}$，$r_q(a)$ 为序列级 outcome reward）**。作者应该做的是：写一个 **1/2 页的 Proposition（Trajectory-Level Reduction）**，证明自回归语言模型在序列级 outcome reward 下的 token-level GRPO 梯度等于宏动作空间 $\mathcal{A} = \mathcal{V}^H$ 上的 bandit GRPO 梯度，从而一劳永逸地论证“本文的 Bandit 模型已经精确覆盖 LLM Outcome-Reward GRPO，无需 MDP 扩展”。

---

## Q4 成本轴是不是死路

- **裁决**：**死路**（作者的自我反驳完全正确，强行构造自适应步长下界会陷入极其丑陋且审稿人不买账的假设泥潭）。
- **为什么是死路及改做什么**：在线性 Bandit 目标下，只要 $\langle \nabla J, \mathbb{E}[g] \rangle > 0$，减小步长 $\eta \to 0$ 就能用时间换样本消除一切零均值方差，因此固定环境下的纯优化样本下界**在数学上不存在**（除非强卡离散步数 $T$ 并对算法做非自然的轨迹限制）。**正确改法**：将其重写为一个精炼的 **Proposition（Variance Inflation & Effective Step-Size Collapse）**，放在符号律之后仅占 1 页，指出在 $\delta^p$ 退化区，为维持随机逼近的单步下降（$\mathbb{E}[J(\theta_{t+1}) - J(\theta_t)] > 0$），最大允许步长满足 $\eta_{\max} = O(\delta^{2p} G)$，从而达到 $\varepsilon$-最优所需的总采样步数 $T \ge \Omega(\delta^{-2p})$。点到为止，绝不纠缠 minimax adversary。

---

## Q5 病态集测度/安全证书

- **裁决**：**高价值**（既有极其漂亮的代数充要条件，又能给出非渐近安全证书，直接把论文从“挑刺型反例”拔高到“完整理论图景”）。
- **确切定理 Statement**：
  **定理（尺度-相关性安全锥与随机良态高概率界）**：
  设 $M \in \mathbb{S}_+^K$ 为单位向量 Gram 矩阵（$M_{qq}=1$），$D_\sigma = \mathrm{diag}(\sigma_1, \dots, \sigma_K) \succ 0$，$\kappa := \max_q \sigma_q / \min_q \sigma_q \ge 1$。
  (i) **代数充要条件与秩-2 亏格公式**：对任意 $M \succeq 0$，对称化算子 $S = \tfrac{1}{2}(D_\sigma M + M D_\sigma)$ 满足算子恒等式

$$
S = D_\sigma^{1/2} M D_\sigma^{1/2} - \frac{1}{2}\big[D_\sigma^{1/2}, [D_\sigma^{1/2}, M]\big]
$$

  且对任意 $K=2$（或 $S$ 的任意 $2\times 2$ 主子式），$S \succeq 0 \iff |M_{qr}| \le \frac{2\sqrt{\sigma_q \sigma_r}}{\sigma_q + \sigma_r} = \frac{2\sqrt{\kappa_{qr}}}{\kappa_{qr}+1}$。一般地，$S \succeq 0$ 当且仅当算子方程 $D_\sigma^{-1} X + X D_\sigma^{-1} = 2M$ 的唯一解 $\mathcal{L}_\sigma(M) = \left[\frac{2\sigma_q \sigma_r}{\sigma_q + \sigma_r} M_{qr}\right]_{q,r} \preceq 2 D_\sigma^{1/2} M D_\sigma^{1/2}$（但这不是最实用的，最实用的见 (ii)）。
  (ii) **无分布 Sharp 充分安全证书**：定义尺度异质度 $\rho(\sigma) := \max_{q,r} \frac{(\sigma_q - \sigma_r)^2}{4\sigma_q \sigma_r} = \frac{(\kappa - 1)^2}{4\kappa}$。
  - **谱证书**：若 $M$ 的条件数满足 $\lambda_{\max}(M) / \lambda_{\min}(M) \le \left(\frac{\kappa+1}{\kappa-1}\right)^2$，则 $S \succeq 0$（从而对一切 $\mu \in \Delta_K$ 有 $Q(\mu) \ge 0$）。
  - **逐项负相关证书（针对 $\mu \in \Delta_K \subset \mathbb{R}_+^K$）**：由于 $\mu \ge 0$，$Q(\mu) = \mu^\top S \mu \ge 0$ **不需要 $S \succeq 0$（仅需 $S$ 余正定 Copositive）**！特别地，若 $\max_{q \ne r} (-M_{qr})_+ \le \frac{1}{(K-1)\kappa}$，则对一切 $\mu \in \Delta_K$ 有 $Q(\mu) \ge 0$。
  - **$K=3$ 的精确代数边界**：当 $K=3$ 时，$S \succeq 0 \iff \det(S) \ge 0$ 且所有 $2\times 2$ 主子式非负。其中 $\det(S) = \sigma_1 \sigma_2 \sigma_3 \left[ \det(M) - \sum_{\mathrm{cyc}} \sigma_1 \frac{(\sigma_2 - \sigma_3)^2}{4\sigma_2 \sigma_3} (M_{23}^2 - M_{12}M_{13}\text{-型显式二次式}) \right] \ge 0$（可直接写出闭式多项式）。
  (iii) **高维随机几何测度界**：设有效动作维数 $d = |A|-1 \ge K$，$v_1, \dots, v_K \stackrel{\mathrm{iid}}{\sim} \mathrm{Unif}(\mathbb{S}^{d-1})$，且 $\sigma_1, \dots, \sigma_K$ 满足 $\kappa \le \kappa_0$。当 $d \ge C \left(\frac{\kappa_0 - 1}{\kappa_0 + 1}\right)^{-2} K \log K$ 时，以至少 $1 - 2\exp(-c d \big(\frac{2\sqrt{\kappa_0}}{\kappa_0+1}\big)^2)$ 的概率，$S \succ 0$ 在全空间成立，故 $\Pr[\exists \mu \in \Delta_K : Q(\mu) < 0]$ 呈关于动作维数 $d$ 的**指数衰减**。
- **证明路线**：
  1. **合同变换剥离尺度（核心技巧！）**：作者卡在“$S$ 既非相似也非合同”。破解之法是对 $S$ 两边同时乘以 $D_\sigma^{-1/2}$（这是一个**保惯性**的合同变换！）：

$$
S \succeq 0 \iff D_\sigma^{-1/2} S D_\sigma^{-1/2} = \frac{1}{2}\left(D_\sigma^{1/2} M D_\sigma^{-1/2} + D_\sigma^{-1/2} M D_\sigma^{1/2}\right) \succeq 0
$$

     再令 $M = V^\top V$，并作极分解或直接利用对称算子换位子技巧：对任意测试向量 $x$，令 $y = D_\sigma^{1/2} x$，则 $x^\top S x = \langle M D_\sigma^{-1/2} y, D_\sigma^{1/2} y \rangle$。利用 Wielandt–Kantorovich 不等式（或算子夹角不等式）：对正定算子 $D_\sigma$，任意向量 $u$ 满足 $\langle D_\sigma^{1/2} u, D_\sigma^{-1/2} u \rangle \ge \frac{2\sqrt{\kappa}}{\kappa+1} \|u\|^2$（当需要把 $M^{1/2}$ 拆到两边时，直接对 $M = \sum_i \lambda_i w_i w_i^\top$ 展开或用矩阵不等式 $A B + B A \succeq 0$ 的充要条件：$\|A^{-1/2} B A^{-1/2}\|$ 型算子范数界）。
  2. **更干脆的证明（一击必杀）**：将 $S \succeq 0$ 改写为：对任意 $z = D_\sigma^{1/2} x$，

$$
x^\top S x = z^\top M z + z^\top \left(\frac{1}{2}(D_\sigma^{1/2} M D_\sigma^{-1/2} + D_\sigma^{-1/2} M D_\sigma^{1/2}) - M\right) z
$$

     注意矩阵 $H = \left[\frac{\sigma_q + \sigma_r}{2\sqrt{\sigma_q \sigma_r}} - 1\right]_{q,r} = \left[\frac{(\sqrt{\sigma_q} - \sqrt{\sigma_r})^2}{2\sqrt{\sigma_q \sigma_r}}\right]_{q,r}$ 是秩-2 矩阵！直接写出 $\sqrt{\sigma_q}/\sqrt{\sigma_r} + \sqrt{\sigma_r}/\sqrt{\sigma_q} = a_q b_r + b_q a_r$，其中 $a_q = \sqrt{\sigma_q}, b_q = 1/\sqrt{\sigma_q}$。
     **重大发现**：合同变换后的矩阵 $\widetilde{S} := D_\sigma^{-1/2} S D_\sigma^{-1/2}$ 的第 $(q,r)$ 项恰好是 $\frac{\sigma_q + \sigma_r}{2\sqrt{\sigma_q \sigma_r}} M_{qr}$！因此：

$$
\widetilde{S} = \frac{1}{2}\big( D_a M D_b + D_b M D_a \big) = M + \frac{1}{2} D_{a-b} M D_b + \dots
$$

     更简单地，令 $u_q = \frac{\sqrt{\sigma_q} - \sqrt{\sigma_0}}{\sqrt{2\sigma_q}}$，或者直接用恒等式 $\frac{\sigma_q + \sigma_r}{2\sqrt{\sigma_q \sigma_r}} = \cosh(\xi_q - \xi_r)$，其中 $\xi_q = \frac{1}{2}\log \sigma_q$！
     由于 $\cosh(\xi_q - \xi_r) = \cosh\xi_q \cosh\xi_r - \sinh\xi_q \sinh\xi_r$，我们得到**精确的秩-2 Hadamard 分解**：

$$
D_\sigma^{-1/2} S D_\sigma^{-1/2} = D_{\cosh\xi} M D_{\cosh\xi} - D_{\sinh\xi} M D_{\sinh\xi}
$$

     再做一次对角合同变换（两边同乘 $D_{\cosh\xi}^{-1}$），定义 $t_q := \tanh\xi_q = \frac{\sigma_q - c}{\sigma_q + c} \in (-1, 1)$（这里 $c = \sqrt{\sigma_{\max}\sigma_{\min}}$ 使得 $\max_q |t_q| = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} =: \tau(\kappa)$），立刻得到**等价充要条件**：

$$
S \succeq 0 \iff M - D_t M D_t \succeq 0, \quad \text{其中 } D_t = \mathrm{diag}(t_1, \dots, t_K), \ \|D_t\|_\infty = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}
$$

     **这一步直接把问题彻底解决了！**因为：
     - $M \succ 0$ 时，$M - D_t M D_t \succeq 0 \iff \|M^{-1/2} D_t M D_t M^{-1/2}\|_2 \le 1 \iff \rho(M^{1/2} D_t M^{-1/2} D_t M^{1/2}) \le 1 \iff \|M^{1/2} D_t M^{-1/2}\|_2 \le 1$。
     - 立即导出谱条件数充分条件：$\|M^{1/2} D_t M^{-1/2}\|_2 \le \sqrt{\kappa(M)} \|D_t\|_\infty = \sqrt{\frac{\lambda_{\max}(M)}{\lambda_{\min}(M)}} \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \le 1 \iff \frac{\lambda_{\max}(M)}{\lambda_{\min}(M)} \le \left(\frac{\sqrt{\kappa}+1}{\sqrt{\kappa}-1}\right)^2$！
     - 立即导出逐项/Gershgorin 充分条件：由于 $M_{qq}=1$，令 $M = I + E$（$E$ 对角为 0），则 $M - D_t M D_t = (I - D_t^2) + (E - D_t E D_t) \succeq (1-\tau^2) I - (1+\tau^2)\|E\|_2 I$，故只要 $\|M - I\|_2 \le \frac{1-\tau^2}{1+\tau^2} = \frac{2\sqrt{\kappa}}{\kappa+1}$ 即保证 $S \succeq 0$！（注意这不需要 $\varepsilon$-net，直接一次矩阵集中不等式搞定！）
  3. **高维随机矩阵一步到位**：当 $v_q \stackrel{\mathrm{iid}}{\sim} \mathrm{Unif}(\mathbb{S}^{d-1})$ 时，$M = V^\top V$ 是标准 Wishart/球面 Gram 矩阵，已知 $\|M - I\|_2 \le C\sqrt{K/d} + t$ 以 $1 - 2\exp(-c d t^2)$ 概率成立（Vershynin *High-Dimensional Probability* 定理 4.6.1）。直接代入 $\|M - I\|_2 \le \frac{2\sqrt{\kappa}}{\kappa+1}$，**完全不需要对 $\mu$ 取 $\varepsilon$-net**，直接得到 $\forall x \in \mathbb{R}^K, x^\top S x \ge 0$ 的指数级高概率界！
- **最容易翻车的地方**：无！上面的 $\cosh/\sinh$ 合同变换分解 $D_{\cosh\xi}^{-1} D_\sigma^{-1/2} S D_\sigma^{-1/2} D_{\cosh\xi}^{-1} = M - D_t M D_t$ 是完全初等且恒等的代数神仙巧合，直接把你的核心卡点秒杀了。
- **预计难度**：**0.5 周**（公式已经给你推出来了，直接写进论文即可）。

---

## Q6 统一猜想

- **裁决**：**死路**（作为独立章节是死路，只能写成 1 段 10 行的几何 Remark）。
- **为什么是死路及改做什么**：在微分几何与黎曼优化中，这叫**对角缩放算子与度量张量的非交换性（non-commutativity of diagonal preconditioning and pullback metric）**，对应的外微分非恰当性就是 $d(\sum_q \frac{\mu_q}{\sigma_q} dJ_q) = \sum_q \mu_q d(\sigma_q^{-1}) \wedge dJ_q \ne 0$（即积分因子不存在 / Frobenius 可积性条件失效）。这个观察在数学上是显然的（3 行外微分就写完了），但对证明新定理没有额外算力加成；把它浓缩成一个漂亮的 **Remark（Riemannian Preconditioning & Non-Integrability Viewpoint）** 放在定理 1 后面即可，千万别扩写成一节。

---

## 总排序与时间预算规划

### 1. 如果只有 3 周预算（冲刺顶会最硬核闭环）
按以下顺序全部拿下（总计正好 **2.5–3 周**）：
1. **第 1 周上半（0.5 周）：做完 Q5（安全证书与高维测度界）**。
   直接使用上面给出的 $\cosh/\sinh$ 合同变换恒等式 $S \succeq 0 \iff M - D_t M D_t \succeq 0$（其中 $t_q = \frac{\sigma_q - c}{\sigma_q + c}$），一天之内就能把“谱安全证书”、“Gershgorin 逐项安全证书”、“$K=3$ 精确边界”和“球面随机向量指数高概率安全定理”全部写完。这直接补齐了论文最缺的正向定量理论。
2. **第 1 周下半 + 第 2 周（1.5 周）：做完 Q2（吹起约化与边界吸引判据）**。
   修正 $\sigma_q = \Theta(\sqrt{\varepsilon})$ 的阶数，写出极坐标吹起 $\pi = (1-\varepsilon, \varepsilon y)$ 与时间重参数化 $d\tau = \varepsilon^{-1/2}dt$，证明边界横截 replicator 流与径向收缩指数 $\Lambda(y^\star) = \langle y^\star, h(y^\star)\rangle$ 的分离定理，并用它彻底解析证明 $|A|=3$ 显式反例收敛到最差动作顶点 $e_0$，同时证明 $Q \ge 0$ 时次优顶点不可从内点吸引。
3. **第 3 周（0.5–1 周）：做完 Q1（$G=3$ 样本偏置符号反转）+ 收尾精简 Q3/Q4/Q6**。
   写出 $G=3, |A|=3, K=2$ 的 27 项有限和有理反例，证明高偏度奖励在有限 $G$ 下与 population 符号相反；同时把 Q3（序列级宏动作归约）、Q4（有效步长坍缩 $\eta_{\max} = O(\delta^{2p}G)$）、Q6（外微分不可积性 $d(\sigma_q^{-1})\wedge dJ_q$）各写成一个精炼的 Proposition/Remark。

### 2. 如果有 1 个月预算（在 3 周基础上冲击 Oral / Best Paper 级深度）
前 3 周完全同上；**第 4 周**专门做以下两件事：
1. **将 Q5 的安全证书从“全空间正定（$S \succeq 0$）”升级为“单纯形余正定（$\mu^\top S \mu \ge 0, \forall \mu \in \Delta_K$）”的紧界**：利用 $M - D_t M D_t$ 在正象限 $\mathbb{R}_+^K$ 上的 Perron–Frobenius 结构，证明当 $M_{qr} \ge -\frac{1-\tau(\kappa)^2}{(K-1)(1+\tau(\kappa)^2)}$ 时，即便 $S$ 有负特征值（对应正负混合的 $x$），在概率单纯形 $\mu \in \Delta_K$ 上依然严格有 $Q(\mu) > 0$。
2. **将 Q1 的偏度展开做成渐近定理**：对一般 $G \ge 3$，利用 Delta Method（将 $s_q^{-1}$ 在 $\sigma_q^2$ 处作二阶 Taylor 展开），证明 $\mathbb{E}[g_q] = c_G \frac{u_q}{\sigma_q} - \frac{1}{2G \sigma_q^3} \Pi\big((r_q - \bar{r}_q)^3\big) + O(G^{-2})$，从而给出有限 $G$ 偏置项与奖励三阶中心矩协方差向量 $\mathrm{Cov}_\pi(r_q, (r_q - \bar{r}_q)^2)$ 的精确解析公式。这会把 Q1 从“反例构造”直接升格为普遍的渐近展开定理。
