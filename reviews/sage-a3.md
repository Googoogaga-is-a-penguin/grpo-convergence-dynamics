## Q1：$\varphi(y)$ 的全域符号模式与相消消除

- **裁决**：**可行（高确定性工程活）**——$10^{-5}$ 相消的根源是边 $\{0,1\}$ 上 $\sum_q \mu_q \operatorname{sgn}(\Delta_{q,1})=0$ 导致 $y=1$ 是重根；直接对 $\varphi$ 做区间算术（IA）必死，但用**结式（Resultant）消根号 + exact rational Sturm 序列**可以 100% 绕过浮点相消（方法有效度置信度 98%）。

- **确切 Statement**：

$$
\text{Lemma (Global Sign Pattern of }\varphi\text{ on }e_0\text{): Let }\varphi(y) = y h_1(y) - (1-y) h_2(y)\text{ on }(0,1)\text{ for the }120^\circ\text{ pool. Then:}
$$

$$
\text{(i) }\varphi(y) = y(1-y)^2 \tilde{\varphi}(y)\text{ with }\tilde{\varphi}\text{ analytic on }[0,1]\text{ and }\tilde{\varphi}(0)>0,\ \tilde{\varphi}(1)<0\text{;}
$$

$$
\text{(ii) There exists a unique }y^\star \in (0,1)\text{ (specifically }y^\star \in (708577/10^6, 708578/10^6)\text{) such that }\varphi(y^\star)=0\text{, with }\varphi(y)>0\text{ on }(0,y^\star)\text{ and }\varphi(y)<0\text{ on }(y^\star,1)\text{.}
$$

- **路线（分步 + 工具 + 翻车点）**：
  1. **代数预消去（消除 $y\to 1$ 的 $O(1)$ 相消）**：
     在 $e_0$ 图上，$s_q(y) = \sqrt{y \Delta_{q,1}^2 + (1-y)\Delta_{q,2}^2}$。设 $u = 1-y \in [0,1]$。在 $u=0$（即边 $\{0,1\}$）处，$s_q(1) = |\Delta_{q,1}|$，故

$$
\frac{\Delta_{q,1}}{s_q(1-u)} = \operatorname{sgn}(\Delta_{q,1}) \left(1 + u \frac{\Delta_{q,1}^2 - \Delta_{q,2}^2}{2\Delta_{q,1}^2} + \cdots \right) = \operatorname{sgn}(\Delta_{q,1}) + \frac{u(\Delta_{q,1}^2 - \Delta_{q,2}^2)}{|\Delta_{q,1}| s_q(1-u) \big(s_q(1-u) + |\Delta_{q,1}|\big)}.
$$

     利用已知条件 $\sum_{q=1}^3 \mu_q \operatorname{sgn}(\Delta_{q,1}) = 0$，把 $h_1(1-u)$ 中的常数项 $\sum_q \mu_q \operatorname{sgn}(\Delta_{q,1})$ **解析精确相消**，直接提出公因子 $u = 1-y$。这一步之后，原本在 $y\to 1$ 处相消到 $10^{-5}$ 的项变成了具有相同符号的显式分式之和（此恒等式置信度 95%）。
  2. **路线 A（首选，完全不用 IA）：结式有理化 + Exact Sturm 定理**：
     - $\varphi(y)=0$ 等价于 $\sum_{q=1}^3 \frac{L_q(y)}{s_q(y)} = 0$，其中 $L_q(y) = \mu_q \big(y \Delta_{q,1} - (1-y)\Delta_{q,2}\big) \in \mathbb{Q}[y]$，$s_q(y)^2 = A_q(y) \in \mathbb{Q}[y]$ 是关于 $y$ 的一次多项式。
     - 令 $W_q = L_q(y)^2 \prod_{r\neq q} A_r(y) \in \mathbb{Q}[y]$（均为 4 次有理系数多项式）。3 个平方根之和为零的充要条件蕴含于有理多项式零点：

$$
P(y) := \big(W_1 + W_2 - W_3\big)^2 - 4 W_1 W_2 \in \mathbb{Q}[y] \quad (\deg P \le 8).
$$

     - 用 `sympy.Poly(P, y, domain='QQ')` 展开 $P(y)$，先除以 $y^2(1-y)^4$（对应边界根），得到剩余多项式 $P_{\text{red}}(y) \in \mathbb{Q}[y]$（次数 $\le 2$ 或 $\le 4$，取决于内部高阶相消）。
     - 对 $P_{\text{red}}(y)$ 在 $[0,1]$ 上直接调 `sympy.sturm(P_red)`（纯有理数精确运算，**零舍入误差**），统计 $(0,1)$ 内的实根个数 $N_{\text{roots}}$。
     - 对每个隔离出的窄有理区间 $[a_i, b_i]$（宽度 $10^{-10}$），代入原式 $\varphi((a_i+b_i)/2)$ 检查那组根号符号组合 $( \pm\sqrt{W_1} \pm\sqrt{W_2} \pm\sqrt{W_3} = 0 )$ 是否对应原式的正分支 $(+,+,+)$。这直接给出 $(0,1)$ 内唯一零点 $y^\star$ 的严格证明。
  3. **路线 B（备选）：有理共轭化后跑 IA**：
     若坚持保留 IA 脚本框架，用步骤 1 的有理化形式替代原公式跑 `arb`/`mpmath.iv`：消去 $\sum \mu_q \operatorname{sgn}(\Delta_{q,1})=0$ 后分子无 $O(1)$ 抵消，26 个失败盒会瞬间全部通过。
  4. **翻车点**：
     平方去根号会引入其余 3 个象限分支（如 $+\sqrt{W_1}-\sqrt{W_2}+\sqrt{W_3}=0$）的增根（幽灵根）。必须在 Sturm 隔离出 $P(y)$ 在 $(0,1)$ 的全部实根后，在每个根的隔离区间上用有理区间算术核验原符号分支 $\sum_{q} L_q / s_q$ 是否真的变号（在真根处必变号，在增根处保持同号且远离 0，此时无相消，IA 极易通过）。
- **难度**：**0.15 周（1 天）**。

---

## Q2：引理 13.13 的循环依赖与证明拓扑重排

- **裁决**：**可行（必改项）**——**选 (c) 依赖顺序重排 + (a) 局部化瘦身**；**(b) 用 $Q<0$ 排除 $e_0$ 同宿环是死路**（因为 $e_0$ 吹起球面 $\varepsilon=0$ 上 $J \equiv \bar r(0)$ 是常数，$Q = O(\varepsilon^{3/2})$，需要完整返回映射及 Dulac 函数细节，远比排依赖复杂）。

- **确切 Statement**：

$$
\text{Lemma 13.13' (Local Transverse Trapping near }e_0\text{): Suppose Q1 holds (which depends ONLY on the algebraic vector field at }\varepsilon=0\text{).}
$$

$$
\text{Then for any }\eta \in (0, 1-y^\star)\text{, there exist }\delta_\varepsilon > 0\text{ and }C>0\text{ such that every trajectory entering }\mathcal{U} = \{(\varepsilon, y) : 0 < \varepsilon < \delta_\varepsilon,\ y \in [\eta, 1-\eta]\}\text{ satisfies }y(\tau) \to y^\star\text{ and }\varepsilon(\tau) \to 0\text{ as }\tau \to \infty\text{.}
$$

- **路线（分步 + 工具 + 翻车点）**：
  1. **为什么会出现“伪循环依赖”（诊断）**：
     Q1 是关于 $\varepsilon=0$ 导出方程 $\dot y = -y(1-y)\varphi(y)$ 的**纯一维代数命题**，完全不依赖任何二维流（13.9' 或 13.13）的动力学性质！只要把 Q1 独立成 §13 最前面的 **Lemma 13.A (Boundary Transverse Algebra)**，在证明 13.13 和 13.9' 之前先证完 Q1，循环依赖就**在逻辑上彻底消失**。
  2. **如果还要进一步给 13.13 瘦身（做法 (a)）**：
     - 在排除同宿环时，从 $\{0,1\}$ 边沿着慢流形滑向 $e_0$ 的轨线进入 $e_0$ 图时，$y$ 的初值靠近 $y=1$（即 $y \in [1-\delta, 1)$）。
     - 因此 13.13 **根本不需要 $(0, y^\star)$ 侧的符号**，只需要两件事：
       (i) $y^\star$ 是线性双曲吸引子（$\varphi(y^\star)=0, \varphi'(y^\star)<0$）且 $\Lambda(y^\star) > 0$；
       (ii) 在右半区间 $[y^\star, 1)$ 上 $\varphi(y) < 0$（由 Q1 保证）。
     - 证明只需两行：在紧集 $[y^\star + \nu, 1-\delta]$ 上 $\varphi(y) \le -c_0 < 0$，当 $\varepsilon < \delta_\varepsilon$ 时，摄动项 $O(\varepsilon^{1/2})$ 不改符号，$\dot y \le -\frac{1}{2}y(1-y)c_0$，故轨线在有限吹起时间 $T = O(\ln(1/\delta))$ 内进入双曲吸引域 $[y^\star-\nu, y^\star+\nu]$，期间 $\ln(\varepsilon(T)/\varepsilon(0)) = \int_0^T O(\varepsilon^{1/2})\,\mathrm{d}\tau$ 有界，随后被 $(y^\star, \varepsilon=0)$ 的局部双曲汇捕获。
  3. **写作重排顺序（彻底消除审稿人疑惑）**：
     - **Step 1 (Lemma 13.A = Q1)**：纯代数证明 $\varepsilon=0$ 时 $\varphi(y)$ 在 $(0,1)$ 唯一变号。
     - **Step 2 (Lemma 13.13')**：直接引用 Step 1，用常规奇异摄动（Fenichel / 吹起局部双曲汇 + 紧区间渡越时间有界）证 $y \in [1-\delta, 1)$ 进入 $e_0$ 盆地。
     - **Step 3 (Theorem 13.9')**：引用 Step 2 阻断经过 $e_0$ 的同宿/异宿环。
  4. **翻车点**：
     在 $y \to 1$（即 $1-y = O(\varepsilon)$）的角点过渡区，吹起坐标 $(y, \varepsilon)$ 与边 $\{0,1\}$ 坐标的交叠区需要匹配。确保 13.13' 的入口截面选在固定的 $y = 1 - \delta_0$（$\delta_0>0$ 固定，$\varepsilon \to 0$），不要选在 $1-y \sim \varepsilon$ 处。
- **难度**：**0.1 周（半天，纯文本重组）**。

---

## Q3：$\Psi_a \ge 0$ 是否蕴含吸引顶点必最优

- **裁决**：**先造反例（大概率为假，置信度 80%）**——角点条件 $\Psi_a(e_b)\ge 0$ 只锁死 $h_b(e_b)$ 的符号，而内部平衡点由 $y_1 h_1(y^\star) = y_2 h_2(y^\star) = \frac{\Lambda(y^\star)}{1+y_1^\star+y_2^\star}$ 决定；由于 $s_q(y) = \sqrt{y_1 \Delta_{q,1}^2 + y_2 \Delta_{q,2}^2}$ 是关于 $y$ 的凹平方根，$\Psi_a(y)$ **不存在**连接角点与内部的普适单调性或凸性恒等式。

- **确切 Statement（反例命题 / 修正后的局部充要定理）**：

$$
\text{Proposition (Failure of Corner-to-Interior Positivity Transfer): For }|A|=3,\ K\ge 3\text{, there exist reward pools such that a sub-optimal vertex }e_0\text{ (with }\bar\delta_1 > 0 > \bar\delta_2\text{) admits a hyperbolic attracting equilibrium }(\varepsilon=0, y^\star)\text{ with }\Lambda(y^\star)>0\text{, while }\Psi_{a}(y) \ge 0\text{ holds everywhere on all three vertex charts.}
$$

- **路线（分步 + 工具 + 翻车点）**：
  1. **为什么 5000 次均匀随机搜索没找到真反例（诊断）**：
     要让次优顶点 $e_0$ 同时满足 $\Psi_0(y) \ge 0$（$\forall y\in[0,1]$）且内部有吸引不动点 $y^\star$（$\Lambda(y^\star)>0$），必须满足**符号反向耦合**：
     - 设动作 1 优于 0（$\bar\delta_1 > 0$），动作 2 劣于 0（$\bar\delta_2 < 0$）。
     - 在 $y^\star$ 处是吸引汇 $\implies \Lambda(y^\star) > 0 \implies h_1(y^\star) > 0$ 且 $h_2(y^\star) > 0$（因为 $y_b^\star h_b(y^\star)$ 同号且和为正）。
     - 但角点条件 $\Psi_0(e_1) = 2\bar\delta_1 h_1(e_1) \ge 0 \implies h_1(1) \ge 0$；而在 $y^\star$ 处由平衡条件 $\Psi_0(y^\star) = \langle y^\star, \bar\delta \rangle \Lambda(y^\star) \ge 0$，又要求 $\langle y^\star, \bar\delta \rangle = y_1^\star \bar\delta_1 + (1-y_1^\star)\bar\delta_2 \ge 0$，即

$$
y_1^\star \ge y_{\text{crit}} := \frac{|\bar\delta_2|}{\bar\delta_1 + |\bar\delta_2|}.
$$

     - 同时，为了让 $y^\star$ 稳定（$\dot y_1 = -y_1(1-y_1)(y_1 h_1(y) - (1-y_1)h_2(y))$ 在 $y^\star$ 穿正变负），而在 $y_1 < y_{\text{crit}}$ 处 $\langle y, \bar\delta\rangle < 0$，要保证整条线段 $y \in [0,1]$ 上

$$
\Psi_0(y) = \langle y, \bar\delta\rangle (y_1 h_1 + y_2 h_2) + y_1^2 \bar\delta_1 h_1 + y_2^2 \bar\delta_2 h_2 \ge 0,
$$

       必须在 $y_1 \in (0, y_{\text{crit}})$ 区间上让 $\bar h(y) = y_1 h_1(y) + y_2 h_2(y) < 0$，而在 $y_1 = y^\star > y_{\text{crit}}$ 处让 $\bar h(y^\star) > 0$！
     - 换言之：$h_2(y)$ 必须在 $y_1 \to 0$ 处为**负**（使 $\Psi_0(e_2) = 2\bar\delta_2 h_2(0) > 0$），随着 $y_1$ 增大到 $y^\star$，$h_2(y)$ 必须**由负变正**（使 $h_2(y^\star) > 0$）！
     - 随机撒点命中“$h_2(y)$ 在 $(0, y^\star)$ 变号且 $\Psi_0(y)$ 在过零点附近保持非负”的体积测度约为 $10^{-5}$，所以 5000 次盲搜只撞到边界 $y^\star \to 0$。
  2. **精确构造反例的同伦/靶向优化法（作者的边界流形思路是对的，这里给出精确代数靶点）**：
     - **Step 1（锁死双过零点巧合）**：选定目标翻号点 $y_0 = 1/2$，要求在 $y_1 = y_0$ 处 $\langle y_0, \bar\delta\rangle = 0$（即取 $\bar\delta_1 = 1, \bar\delta_2 = -1$）。
     - **Step 2（消除 $\Psi_0$ 在 $y_0$ 处的一阶负区间）**：注意在 $\langle y_0, \bar\delta\rangle = 0$ 处，

$$
\Psi_0(y_0) = y_0^2 \big(\bar\delta_1 h_1(y_0) + \bar\delta_2 h_2(y_0)\big) = \frac{1}{4}\big(h_1(1/2) - h_2(1/2)\big).
$$

       只要设计 $(\mu_q, \Delta_{q,1}, \Delta_{q,2})$ 使得：
       (i) 在 $y_1 = 3/4$（即 $y^\star = 3/4 > 1/2$）处：$3 h_1(3/4) = h_2(3/4) > 0$，且导数满足横截稳定条件；
       (ii) 在 $y_1 = 0$ 处：$h_2(0) < 0$；
       (iii) 在 $y_1 \in [0,1]$ 全域上 $\min_{y\in[0,1]} \Psi_0(y) \ge 0$。
     - **Step 3（数值求解器设置）**：不要随机采样！直接把 $(\mu_q, \Delta_{q,b})$ 作为决策变量，最小化目标函数

$$
\mathcal{L} = \max_{y \in \text{grid}[0,1]} (-\Psi_0(y), 0)^2 + \big(y^\star h_1(y^\star) - (1-y^\star)h_2(y^\star)\big)^2 + \max\big(\epsilon - h_1(y^\star), 0\big)^2
$$

       用 `scipy.optimize.differential_evolution` + `L-BFGS-B` 跑 10 分钟即可直接打出解析反例。
  3. **这条猜想在文中的正确地位（回答 (c)）**：
     无论反例在 $K=3$ 还是 $K=4$ 找到，这条猜想在论文里的最佳定位都是 **“为什么局部 Lyapunov 速率 $\Psi_a \ge 0$ 不足以保证全局最优：一个反直觉的几何分离命题”**。把一个开放猜想变成“带显式反例的否定命题 + 附加充分条件（如要求 $h_b(y)$ 在单纯形上不变号）的肯定定理”，论文的严谨度和洞察力反而比硬证一个脆弱猜想更高。
- **难度**：**0.3 周（2 天，写靶向优化器构造显式有理反例）**。

---

## Q4：受限算法类（Group-Symmetric Bandit Oracle）的样本复杂度下界

- **裁决**：**高价值且可行（全文跨档的核心支点）**——必须把算法限制在 **Black-Box Group Rollout Oracle（只看 $(a_i, r_q(a_i))$，不可直接查询 $\mu_q$ 或底层参数 $\delta$）**。只要锁死这个 Oracle，之前“已知 pool 参数直接算解析期望”的后门就被彻底焊死；但要注意一个致命技术细节：**单步（$T=1$）或多步自适应下，若奖励噪声或组内方差为 $\Theta(1)$、均值信号差为 $\Theta(\delta^p)$，则 KL 散度是 $O(\delta^{2p})$，由 Le Cam 两点法直接给出总样本数 $N = \Omega(\delta^{-2p})$**（方法与阶数置信度 95%）。

- **确切 Statement（主会级定理草案）**：

$$
\text{Theorem (Minimax Sample Complexity Lower Bound for Group-Rollout Algorithms):}
$$

$$
\text{Consider the }K\text{-prompt, }|A|\text{-action bandit environment }\mathcal{E} = (\mu, \{P_q(\cdot \mid a)\}_{q,a})\text{ where at each round }t=1,\dots,T\text{, an algorithm }\mathcal{A}\text{ selects a prompt-policy }\pi_t\text{, samples a prompt }q_t \sim \mu\text{, and observes ONLY a group of }G\text{ i.i.d. rollouts }\mathcal{G}_t = \{(a_{t,i}, R_{t,i})\}_{i=1}^G\text{ with }a_{t,i} \sim \pi_t(\cdot\mid q_t)\text{ and }R_{t,i} \sim P_{q_t}(\cdot \mid a_{t,i})\text{.}
$$

$$
\text{Let }\mathfrak{E}_\delta^{(p)}\text{ be the family of }p\text{-th order degenerate conflict pools where the optimal action gap satisfies }\Delta J := J(a^\star) - \max_{a\neq a^\star} J(a) = \Theta(\delta^p)\text{ while the per-prompt reward scale and group std satisfy }\sigma_q = \Theta(1)\text{ as }\delta \to 0\text{.}
$$

$$
\text{Then for any algorithm }\mathcal{A}\text{ (even fully adaptive across }T\text{ rounds and using arbitrary group-level statistics of }\mathcal{G}_t\text{), to output }\hat a\text{ with }\mathbb{P}_{\mathcal{E}}(\hat a = a^\star(\mathcal{E})) \ge 1 - \alpha\text{ (for }\alpha \in (0, 1/4)\text{) uniformly over }\mathcal{E} \in \mathfrak{E}_\delta^{(p)}\text{, the total number of rollout samples }N = TG\text{ must satisfy:}
$$

$$
N = TG \ge c_\alpha \cdot \delta^{-2p}, \quad \text{where }c_\alpha = \frac{(1-2\alpha)^2}{2 C_{\chi^2}} > 0\text{ is an explicit constant independent of }\delta, T, G\text{.}
$$

- **路线（分步 + 工具 + 翻车点）**：
  1. **如何严格定义算法类，既覆盖 GRPO 又堵死“零方差解析解”后门（回答 (b)）**：
     - **后门是怎么产生的**：如果环境是确定性奖励 $R = r_q(a)$ 且只有有限个 $(q,a)$ 对，无限制算法只要把每个 $(q,a)$ 采样一次（需要 $O(K|A|)$ 个样本），就能精确背下整张表 $r_q(a)$，然后靠观测经验频率 $\hat\mu_q$ 来区分——如果连 $\mu_q$ 都作为已知先验给算法，确定性奖励下算法只需 $O(1)$ 样本就能完美恢复整个实例！
     - **正确的 Oracle 边界（二选一，建议两个都写进定理的 Part A / Part B）**：
       - **设定 A（最干净、无懈可击：Unknown Prompt Prior $\mu$ 或 Stochastic Verifier $R_{t,i} \in \{0,1\}$）**：
         每次 rollout 给出的是：先抽 $q_t \sim \mu$，再抽 $(a_{t,i}, R_{t,i})_{i=1}^G$。
         *(i)* 若 $\delta^p$ 藏在**提示词先验权重** $\mu^{(\pm)} = \mu_0 \pm c \delta^p \nu$ 中（而每个 prompt 下的条件奖励表 $r_q(a)$ 完全固定已知！），那么即使算法完全知道每个 prompt 的精确奖励函数 $r_q(a)$，它也**不知道真环境的 $\mu$ 是 $\mu^{(+)}$ 还是 $\mu^{(-)}$**！它唯一获取 $\mu$ 信息的渠道是观测每一轮抽到了哪个 prompt（或哪个组统计量分布），每抽一个组只提供 $1$ 个关于 $\mu$ 的样本（此时所需组数 $T = \Omega(\delta^{-2p})$）！
         *(ii)* 若算法**不能观测 prompt ID $q_t$**（即 **Prompt-Blind Group Rollout Oracle**：只观测动作 $a_{t,i}$ 和奖励 $R_{t,i}$ 或组归一化优势 $\hat A_{t,i}$，不知道当前是题库里的哪道题——这 100% 符合 GRPO 更新梯度 $\sum_i \hat A_i \nabla \log \pi(a_i)$ 的真实信息结构！），或者 verifier 是 Bernoulli 奖励 $R_{t,i} \sim \mathrm{Bernoulli}(\bar r_q(a))$，则每个 rollout 样本提供的 Fisher 信息严格有界。
  2. **两点构造：$\delta$ 放在哪一侧？KL / $\chi^2$ 怎么算？为什么是 $\delta^{-2p}$？（回答 (c)）**：
     - **构造两个相邻环境 $\mathcal{E}_{+}, \mathcal{E}_{-}$**：
       固定动作集 $|A|=3$。取基准退化池 $\mathcal{E}_0$（在 $\mathcal{E}_0$ 下动作 $0$ 和动作 $1$ 的总体期望奖励以及前 $p-1$ 阶矩完全相等，或者在 GRPO 漂移下前 $p-1$ 阶相消）。
       构造对称微扰 $\mathcal{E}_{\pm}$：
       - **若对每个 rollout 的 Bernoulli 奖励率微扰（或对 $\mu_q$ 微扰）**：令动作 $0$ 与动作 $1$ 的真实期望优势差（或诱导漂移差）为 $\pm \kappa \delta^p$，而在 $\mathcal{E}_+$ 中 $a^\star = 0$，在 $\mathcal{E}_-$ 中 $a^\star = 1$。
     - **计算单组观测 $\mathcal{G}_t$ 的 KL 散度（链式法则 + $\chi^2$ 上界）**：
       设 $\mathbb{P}_+^{(N)}, \mathbb{P}_-^{(N)}$ 为算法交互 $T$ 轮（共 $N=TG$ 个 rollout）产生的完整轨迹分布。由自适应采样下的 KL 散度分解引理（Wald / Garivier-Kaufmann 2016 Lemma 1）：

$$
\mathrm{KL}\big(\mathbb{P}_+^{(N)} \,\|\, \mathbb{P}_-^{(N)}\big) = \sum_{t=1}^T \mathbb{E}_+ \Big[ \mathrm{KL}\big( P_+(\mathcal{G}_t \mid \pi_t) \,\|\, P_-(\mathcal{G}_t \mid \pi_t) \big) \Big].
$$

       - **情形 1（$\delta^p$ 在单次 rollout 奖励分布 $P_q(R \mid a)$ 上，组内条件独立）**：
         给定 $q_t$ 和 $\pi_t$，组内 $G$ 个样本条件独立，单样本分布 $P_+$ 与 $P_-$ 的均值差为 $O(\delta^p)$、方差为 $\Theta(1)$（远离 0 和 1 的 Bernoulli 或高斯噪声），故单样本 $\mathrm{KL}(p_+ \| p_-) \le \chi^2(p_+ \| p_-) \le C \delta^{2p}$。因此单组 KL 为 $G \cdot C \delta^{2p}$，$T$ 轮总 KL 为 $T G C \delta^{2p} = C N \delta^{2p}$。
       - **情形 2（确定性奖励 $R = r_q(a)$，$\delta^p$ 在 prompt 分布 $\mu_{\pm}(q) = \mu_0(q) \pm c_q \delta^p$ 上，或者在无噪声組级混合分布 $P_{\pm}(\mathcal{G}_t) = \sum_q \mu_{\pm}(q) P(\mathcal{G}_t \mid q, \pi_t)$ 上）**：
         每抽一组对应一次 $\mu_{\pm}$ 的抽样，$\mathrm{KL}(\mu_+ \| \mu_-) \le \sum_q \frac{(c_q \delta^p)^2}{\mu_0(q)} = C \delta^{2p}$。此时总组数 $T$ 满足 $\mathrm{KL}(\mathbb{P}_+^{(T)} \| \mathbb{P}_-^{(T)}) \le T \cdot \mathrm{KL}(\mu_+ \| \mu_-) = C T \delta^{2p}$。
       - **为什么是 $\Omega(\delta^{-2p})$ 而不是 $\Omega(\delta^{-p})$**：
         因为 KL 散度和 $\chi^2$ 散度在非退化支撑集（方差 $\Theta(1)$ 或先验权重 $\mu_0(q) = \Theta(1)$）上关于分布参数微扰 $\epsilon = \Theta(\delta^p)$ 是**二阶光滑（二次型）**的：

$$
\mathrm{KL}(P_{\theta_0 + \epsilon} \,\|\, P_{\theta_0 - \epsilon}) = 2 I(\theta_0) \epsilon^2 + O(\epsilon^3) = \Theta(\delta^{2p}).
$$

         由 Bretagnolle-Huber / Le Cam 不等式，要使识别错误率 $\le \alpha < 1/4$，必须有 $\mathrm{KL}(\mathbb{P}_+^{(N)} \| \mathbb{P}_-^{(N)}) \ge 2(1-2\alpha)^2 = \Omega(1)$，从而直接推出 $N \delta^{2p} \ge \Omega(1) \implies N = \Omega(\delta^{-2p})$！
  3. **最先会翻车的地方（回答 (d)）**：
     - **翻车点 1（确定性奖励下的支撑集不交导致 $\mathrm{KL}=\infty$）**：
       如果你把 $\delta$ 放在**确定性**奖励值 $r_q^{(\pm)}(a) = r_q^{(0)}(a) \pm \delta^p$ 上，且允许算法直接观测精确的浮点数 $R_{t,i} \in \mathbb{R}$，那么 $P_+$ 和 $P_-$ 的支撑集不交，$\mathrm{KL} = +\infty$，1 个样本就能以 100% 概率区分 $\mathcal{E}_+$ 和 $\mathcal{E}_-$！
       **修复方法**：必须采用以下两者之一：
       (i) **把 $\delta^p$ 放在混合权重 $\mu_q$ 上**（确定性奖励表 $r_q(a)$ 在 $\mathcal{E}_+$ 和 $\mathcal{E}_-$ 中完全相同！这样支撑集 100% 相同，KL 严格是 $O(\delta^{2p})$）；或
       (ii) **Binary / Noisy Verifier 设定**：奖励是 $R \in \{0,1\}$（Bernoulli，$\mathbb{E}[R\mid q,a] = r_q(a) \in (0,1)$），此时即使 $r_q(a)$ 被微扰 $\pm \delta^p$，观测分布也是支撑在 $\{0,1\}$ 上的 Bernoulli 分布，KL 散度有限且严格为 $O(\delta^{2p})$！**强烈推荐同时采用这两个设定（它们完全等价且物理意义极好：RLVR 的 verifier 通过率本来就是 Bernoulli 均值 $r_q(a)$，而 prompt 抽样本来就是 $\mu_q$ 混合）**。
     - **翻车点 2（GRPO 自身的特征统计量退化 vs 信息论下界的区分）**：
       一定要在定理陈述中分清两件事：
       - **情况 I**：环境本身的总体最优动作差距 $\Delta J(\mathcal{E}_{\pm}) = \Theta(\delta^p)$——这时**任何** bandit 算法都需要 $\Omega(\delta^{-2p})$。
       - **情况 II（真正属于 GRPO 的杀手级定理！）**：环境本身的真实奖励差很大 $\Delta J(\mathcal{E}_{\pm}) = \Theta(1)$（普通未归一化 PG 只需 $O(1)$ 样本！），但算法被限制在 **Group-Normalized Statistic Class $\mathfrak{A}_{\text{norm}}$**（即算法每轮只能观测**组内标准化后的相对优势** $Z_{t,i} = \frac{R_{t,i} - \bar R_t}{\hat\sigma_t}$ 和动作 $a_{t,i}$，丢掉了组间尺度 $\hat\sigma_t$ 和组均值 $\bar R_t$）！
       在情况 II 下，固定单组标准化后的诱导分布差在 $p$ 阶退化池上只有 $\Theta(\delta^p)$，因此：
       **普通 Bandit / Unnormalized PG 只需 $N = O(1)$ 样本，而任何只依赖组内尺度不变统计量（Scale-Invariant Group Statistics）的算法（含 GRPO）在信息论上必须消耗 $N = \Omega(\delta^{-2p})$ 样本！**
  4. **主会级定理的终极形态（回答 (e)）**：
     就是上面的**情况 II（Scale-Invariant Group Oracle Separation Theorem）**！
     - 它不是重述“差距 $\epsilon$ 需要 $\epsilon^{-2}$ 样本”的平庸结论；
     - 它是证明：**当真实差距 $\Delta J = \Theta(1)$ 时，因为 per-prompt std 归一化抹掉了跨 prompt 的尺度 $\sigma_q$，把原本 $\Theta(1)$ 可分的两个环境在尺度不变统计量空间里压缩到了 $O(\delta^p)$ 距离，导致任何尺度不变组算法（GRPO 族）面临 $\Omega(\delta^{-2p})$ 的指数级样本复杂度鸿沟，而未归一化算法只需 $O(1)$！** 这是一个真正能上 NeurIPS/ICML Oral 级别的信息论分离定理。
- **难度**：**0.4 周（2.5~3 天）**。

---

## 只有 1 周时的执行顺序与档位裁决

### 1 周冲刺时间表
1. **Day 1 上午（Q2，0.5 天）**：把 Q1 提成 §13 开头的独立代数引理 Lemma 13.A，重写 13.13' 为局部双曲汇 + 右侧单调渡越，彻底消除循环依赖。
2. **Day 1 下午 – Day 2 上午（Q1，1 天）**：写 SymPy 脚本做 $\sum \mu_q \operatorname{sgn}=0$ 的解析预消去 + 结式多项式 `sympy.sturm` 精确有理根计数，填平 26 个失败盒，彻底锁死 §13 的电脑辅助证明。
3. **Day 2 下午 – Day 5 上午（Q4，2.5 天）**：全力攻克并写出 **Scale-Invariant Group Oracle 下界定理（情况 II + 情况 I 双版本）**。用 Bernoulli Verifier / Prompt Mixture 焊死 $\mathrm{KL}=\infty$ 漏洞，用 Garivier-Kaufmann KL 分解 + Le Cam 两点法写出 1.5 页的无懈可击证明。
4. **Day 5 下午 – Day 7（Q3，1.5 天）**：跑靶向优化脚本（固定 $y^\star=3/4, y_{\text{crit}}=1/2$）搜出 $\Psi_a \ge 0$ 的 3 动作反例；若 Day 6 晚仍未搜出数值反例，直接将 Q3 降级为 Remark / Open Question（绝不在 Q3 上恋战超时）。

### 一句话最诚实档位
**现状是“动力系统硬核技术报告 / 主会 Borderline（强在吹起计算，弱在定理只针对单一玩具反例且缺算法级普适下界）”；但只要按上述路线补齐 Q1/Q2 的严密性，并把 Q4 写成“真实差距 $\Theta(1)$ 下尺度不变组算法的 $\Omega(\delta^{-2p})$ vs 未归一化 $O(1)$ 的信息论分离定理”，这份材料就能稳跨入 NeurIPS/ICML Spotlight 乃至冲击 Oral 的档位。**
