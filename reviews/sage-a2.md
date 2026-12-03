### Q1 字面版“正性 $\Rightarrow$ 收敛到最优”

- **裁决**：**(a) 高价值（作为反例定理）；(b) 字面版也是假的（死路，勿证正定理，直接构造全单纯形反例）。**
  理由：作者对 (a) 的权重坍缩解释完全正确，且该机制直接把 (b) 也杀死了——在顶点 $e_0$ 附近，$Q/\|\nabla J\|^2$ 与吹起速率 $\Lambda$ 受控于完全解耦的自由度。

- **Statement 草案**：
  **Theorem (Global Positivity Does Not Imply Optimality).** There exist reward pools $\{r_q, \mu_q\}$ with $|A|=3$ and a constant $c>0$ such that $Q(\pi) \ge c \|\nabla J(\pi)\|_\pi^2$ holds on the entire open simplex $\mathrm{int}\,\Delta_{|A|}$, yet there is an open set of initializations $\pi(0) \in \mathrm{int}\,\Delta_{|A|}$ whose trajectories converge to a strictly suboptimal vertex $e_0$ ($\bar r(0) < \max_a \bar r(a)$).

- **路线**：
  1. **(a) 的精确机制验证（并用于拆解 (b)）**：当 $\pi = (1-\varepsilon, \varepsilon y)$ approaching $e_0$ 时：
     - 分子分母阶数：$\bar r(0) - J = \varepsilon \sum_{b\neq 0} y_b \bar\Delta_b = \Theta(\varepsilon)$，所以 $\pi_0^2 (\bar r(0)-J)^2 = \Theta(\varepsilon^2)$；对于 $b\neq 0$，$\pi_b^2 (\bar r(b)-J)^2 = \varepsilon^2 y_b^2 (\bar\Delta_b)^2 + O(\varepsilon^3)$。故 $\|\nabla J\|_\pi^2 = \Theta(\varepsilon^2)$，**主项中 $a=0$ 与 $b\neq 0$ 同阶！**（修正作者直觉：权重并非落到补集，而是更糟——在 $Q$ 的一阶展开中，$\Phi_0$ 项与 $\Phi_b$ 项精确抵消！）
     - 精确展开 $Q$：利用 $\pi_0 \Phi_0 + \varepsilon \sum_{b\neq 0} y_b \Phi_b = \langle \pi, \Phi \rangle = 0$，得 $\pi_0 \Phi_0 = -\varepsilon \sum_{b\neq 0} y_b \Phi_b$。代入 $Q = \pi_0^2(\bar r(0)-J)\Phi_0 + \varepsilon^2 \sum_{b\neq 0} y_b^2 (\bar r(b)-J)\Phi_b$，由于 $\Phi_b = \Theta(\varepsilon^{-1/2})$，得出 $Q = \Theta(\varepsilon^{3/2})$，而 $\|\nabla J\|_\pi^2 = \Theta(\varepsilon^2)$！
     - **致命推论**：在任何顶点 $e_0$ 的邻域内，只要 $Q$ 的系数 $>0$，就有 $Q / \|\nabla J\|_\pi^2 = \Theta(\varepsilon^{-1/2}) \to +\infty$！这意味着**顶点局部根本不约束 $Q \ge c\|\nabla J\|^2$ 的下界**（比值反而趋于无穷大）。
  2. **为什么 $Q>0$（从而 $J$ 递增）还能收敛到次优顶点 $e_0$？**
     只需 $e_0$ 是**鞍点型次优顶点**（例如 $\bar r(1) > \bar r(0) > \bar r(2)$）：轨迹从 $J(\pi(0)) < \bar r(0)$ 的区域出发，全程 $\dot J = Q > 0$ 单调递增逼近 $\bar r(0)$，同时在 $e_0$ 吹起图上 $\Lambda(y^\star) > 0$ 把轨迹吸进 $e_0$。
  3. **构造全单纯形反例**：在 $\bar r(1) > \bar r(0) > \bar r(2)$ 下，保持 $\bar r_q$ 与 $\bar r$ 夹角全锐角（保证全单纯形 $Q \ge c\|\nabla J\|^2$），仅微调其中一个 prompt 在 $e_0$ 方向的分量使 $\Lambda(y^\star)>0$。作者搜 400 组没搜到是因为随机池很难同时满足“全局锐角”和“次优顶点 $\Lambda>0$”，定向构造即可出。
  - **翻车点**：误以为 $J$ 递增就不能去次优顶点（只要不去**最差**顶点，去中间顶点完全兼容 $J$ 严格递增）。

- **难度**：**0.3 周**（反例构造与渐近展开）。

---

### Q2 闭轨/异宿环排除（Double Replicator 结构）

- **裁决**：**高价值，但“对任意 $K$ 和任意 $r_q$ 排除闭轨”是死路；必须退一步证“无零均值循环（no rock-paper-scissors）下的无环性”或用时间重标定化归。**
  理由：$\dot\pi_a = \pi_a (\pi_a \Phi_a - \langle \Phi \rangle_{\pi^2})$ 在 $\Phi_a$ 依赖于 $\pi$ 时是**带状态依赖收益的二次复制子方程**，当 $K \ge 3$ 时可嵌入广义 Rock-Paper-Scissors，必然存在 Hopf 分岔（极限环）。但你们的 $120^\circ$ 实例或给定 pool 可直接用**时间重标定 + 推广的 Hofbauer 变换**解决。

- **Statement 草案**：
  **Proposition ( Structural Reduction & Bendixson Criterion for Double Replicator).** Under the time-rescaling $d\tau = (\sum_b \pi_b^2) dt$ and projective coordinates $u_a = \pi_a / \pi_0$ on $\mathrm{int}\,\Delta_3$, the flow is topologically orbital-equivalent to planar system $\frac{du_a}{d\tau} = u_a (\tilde\Phi_a(u) - \tilde\Phi_0(u))$ where $\tilde\Phi_a = \pi_a \Phi_a$. Furthermore, on any forward-invariant region where $Q(\pi) > 0$, $J(\pi)$ is a strict Lyapunov function, ruling out all periodic orbits, homoclinic loops, and heteroclinic cycles in $\Delta_3$.

- **路线**：
  1. **(a) 文献定位**：无状态依赖（$\Phi_a$ 常数）的 $\dot\pi_a = \pi_a(\pi_a \Phi_a - \sum \pi_b^2 \Phi_b)$ 属于**高阶（二次）复制子方程 / 超循环方程（Hypercycle / nonlinear replicator with power-law fitness）**（Hofbauer, Schuster & Sigmund 1981; Bomze 1983）。但此处 $\Phi_a(\pi) = \sum_q \mu_q \tilde r_q(a)/\sigma_q(\pi)$ 强依赖于 $\pi$（分母 $\sigma_q(\pi)$ 是二次型的平方根）。
  2. **(b) 变量替换与化归**：
     - 令 $\Psi_a(\pi) := \pi_a \Phi_a(\pi)$。则方程正是**标准 replicator 形式**：
       $$
       \dot\pi_a = \pi_a \left( \Psi_a(\pi) - \sum_b \pi_b \Psi_b(\pi) \right).
       $$
     - 这解释了为什么它是 replicator 的变体：它是适应度为 $\Psi_a(\pi) = \pi_a \Phi_a(\pi)$ 的标准非线性 replicator！
     - 标准消去投影项变换（Hofbauer 变换）：取参照动作 $0$，令 $u_a = \ln(\pi_a / \pi_0)$（$a=1,2$），则：
       $$
       \dot u_a = \frac{\dot\pi_a}{\pi_a} - \frac{\dot\pi_0}{\pi_0} = \pi_a \Phi_a(\pi) - \pi_0 \Phi_0(\pi), \qquad a=1,2.
       $$
       投影项 $\langle \Phi \rangle_{\pi^2}$ **被完全消去**！
  3. **(c)/(d) 如何排除闭轨与异宿环**：
     - **路线 D1（最推荐，针对具体实例或正性区域）**：若目标只是解决 $120^\circ$ 实例（或某类参数族），不要用 Dulac！直接用 $J(\pi)$ 作 Lyapunov 函数——闭轨 $\gamma$ 上必有 $\oint_\gamma Q(\pi) dt = 0$，故闭轨必须穿过 $\{Q(\pi) = 0\}$。在 $120^\circ$ 实例中，$\{Q(\pi) \le 0\}$ 是否不与 $\mathrm{int}\,\Delta_3$ 的吸引域相交，或者 $\{Q=0\}$ 上切向量横截？若是，直接由 Poincaré–Bendixson + Lyapunov 杀掉闭轨和异宿环。
     - **路线 D2（在 $u_a = \ln(\pi_a/\pi_0)$ 坐标下算散度）**：在 $u=(u_1,u_2)$ 坐标下，无投影项干扰，向量场 $W_a(u) = \pi_a \Phi_a - \pi_0 \Phi_0$ 的散度为：
       $$
       \mathrm{div}_u W = \sum_{a=1}^2 \frac{\partial (\pi_a \Phi_a - \pi_0 \Phi_0)}{\partial u_a}.
       $$
       （注：这等价于在 $\pi$ 坐标下取 Dulac 乘子 $\rho = 1/(\pi_0\pi_1\pi_2)$，作者已测得该散度变号 $[-417, 278]$，说明**全局 Dulac 在拓扑上不存在**，因为靠近三个顶点吹起时吸引/排斥性不同，散度必然变号！）
     - **为什么全局 Dulac 必然失败（关键洞察）**：如果三个顶点吹起后有两个吸引、一个排斥（或边界上有多个同向鞍点），相空间里只要存在超过一个局部吸引子或鞍点，任何光滑 Dulac 乘子的散度在包含它们的单连通域上**必定变号**（否则违反指标定理/高斯散度定理）。因此**绝不可能在全 $\mathrm{int}\,\Delta_3$ 上找到定号 Dulac 乘子**。
  - **翻车点**：继续在全单纯形上盲试 Dulac 乘子是绝对死路（被不动点指标定理禁止）。必须先扣掉顶点邻域，或用水平集 $\{J = c\}$ 切分相空间。

- **难度**：若对 $120^\circ$ 实例用 $\{Q=0\}$ 几何隔离 + 区间算术：**0.5 周**；若想对任意 $|A|=3$ pool 证无闭轨：**死路（不成立）**。

---

### Q3 面内部点不可达（1-D 证书）

- **裁决**：**可行（且必需），但作者当前的 ODE 比较论证有一个逻辑漏洞，需微调后配合代数有理化证书闭合。**
  理由：面 $\{\pi_2=0\}$ 是退化平衡点流形，排除它只需法向与切向速率比可积性矛盾。

- **Statement 草案**：
  **Lemma (Inaccessibility of Open Edges).** Let $E_{01} = \{\pi \in \Delta_3 : \pi_2 = 0, \pi_0 \pi_1 > 0\}$. Suppose that along $E_{01}$, the tangential drift coefficient $g(\pi_0) := \lim_{\pi_2 \to 0^+} \frac{\dot\pi_0}{\pi_2}$ is strictly non-vanishing on $(0,1)$. Then no trajectory starting in $\mathrm{int}\,\Delta_3$ has an $\omega$-limit point in $E_{01}$.

- **路线**：
  1. **(a) 修正作者的积分矛盾论证**：
     - 在边 $E_{01}$ 上，$\pi_1 = 1-\pi_0$，由于只有两个动作支撑，对每个 $q$ 都有 $\tilde r_q(0)/\sigma_q$ 退化为 $\pm \sqrt{\pi_1/\pi_0}$，导致边上 $\pi_a^2 \Phi_a - \pi_a \langle\Phi\rangle_{\pi^2} \equiv 0$（假设作者已核实该退化）。
     - **作者论证的漏洞**：作者假设“若收敛到面内点 $p^* = (\pi_0^*, 1-\pi_0^*, 0)$”，这是安全的；但如果轨迹以**整条边 $E_{01}$ 的闭子区间**为 $\omega$-极限集（沿边滑动逼近），$g(\pi_0)$ 就不定常！
     - **无懈可击的修补（中心流形 / 轨线斜率法）**：对任意紧子区间 $I = [\delta, 1-\delta] \subset (0,1)$，在邻域 $U = \{\pi_0 \in I, 0 < s \le \varepsilon_0\}$ 内，有 $\dot\pi_0 \ge c_I s$（其中 $c_I = \frac{1}{2} \min_I g > 0$）且 $|\dot s| \le C_I s^2$。直接相除看轨线方程：
       $$
       \left|\frac{ds}{d\pi_0}\right| = \frac{|\dot s|}{\dot\pi_0} \le \frac{C_I}{c_I} s \implies s(\pi_0) \ge s(\pi_0(t_0)) \exp\left(-\frac{C_I}{c_I} |\pi_0 - \pi_0(t_0)|\right).
       $$
       因为 $|\pi_0 - \pi_0(t_0)| \le 1$，只要轨迹留在 $U$ 内，$s$ 有严格正下界 $s_0 e^{-C_I/c_I} > 0$，**根本不可能趋于 $0$**！这比积分 $\int s dt = \infty$ 简短十倍，且自动排除了“沿边滑动趋于边”的可能，甚至**不需要管 $g$ 在端点 $0,1$ 退化为 $0$**（因为内部点 $p^* \in (0,1)$ 只需要局部紧区间 $I \ni \pi_0^*$ 上的正性！）。
  2. **(b) 既然只需排除开边 $E_{01}$ 上的点，为什么不需要端点渐近？**
     - **关键简化**：要证明“没有轨迹收敛到开边 $E_{01}$ 的内部点 $\pi_0^* \in (0,1)$”，只需证明**对每个 $\pi_0 \in (0,1)$，$g(\pi_0) > 0$**。
     - 表达式简化：在 $s=\pi_2 \to 0$ 时，边上方差为 $\sigma_q^2 = \pi_0(1-\pi_0)(r_q(0)-r_q(1))^2 + O(s)$。因此 $\sigma_q$ 中的 $\sqrt{\pi_0(1-\pi_0)}$ 是**所有 $q$ 的公因子**！
     - 提取公因子 $\sqrt{\pi_0(1-\pi_0)}$ 后，$g(\pi_0)$ 化为 $\sqrt{\pi_0(1-\pi_0)} \cdot P(\pi_0)$，其中 $P(\pi_0)$ 是关于 $\pi_0$ 的**纯多项式**（最多二次或三次，取决于展开阶数）！
     - 检查这是否是真的：在二元支撑 $\{0,1\}$ 上，$\sigma_q = \sqrt{\pi_0(1-\pi_0)} |\Delta_{q,1}|$，完全不依赖于 $q$ 的 $\pi_0$ 形状！对 $s=\pi_2$ 求一阶导，$\partial_s \sigma_q|_{s=0}$ 同样只含 $\pi_0(1-\pi_0)$ 的有理幂次。因此 **$g(\pi_0)$ 除以 $\pi_0^\alpha (1-\pi_0)^\beta$ 后是一个闭式多项式（或有理函数）**，根本不需要区间算术和端点拼接，直接判别二次多项式在 $[0,1]$ 上无根即可！
  - **翻车点**：没注意到二元边上 $\sigma_q = \sqrt{\pi_0(1-\pi_0)}|\Delta_{q,1}|$ 可把根号从 $\sum_q$ 里彻底提出来，白白去做数值区间算术。

- **难度**：**0.1 周**（提出 $\sqrt{\pi_0(1-\pi_0)}$ 后是初等代数）。

---

### Q4 命题 13.9 的符号模式证书

- **裁决**：**可行（必做修复），用平方有理化或一阶 Taylor 余项 + Bernstein 多项式，淘汰网格采样。**
  理由：$2\times 10^4$ 网格加二分不是数学证明，审稿人一眼毙；两端退化只需把端点因子显式除掉。

- **Statement 草案**：
  （保持原 Proposition 13.9 Statement，将证明替换为代数/区间严格证书。）

- **路线**：
  1. **消去端点退化因子（核心技巧）**：
     既然已知 $\varphi(y)$ 在 $y\to 0$ 线性消失、在 $y\to 1$ 二次消失，定义正规化函数：
     $$
     \tilde\varphi(y) := \frac{\varphi(y)}{y(1-y)^2}.
     $$
     此时 $\tilde\varphi(0) = \varphi'(0) \neq 0$，$\tilde\varphi(1) = \frac{1}{2}\varphi''(1) \neq 0$。$\tilde\varphi(y)$ 在闭区间 $[0,1]$ 上**处处严格远离 0**！
  2. **三段式严格判定（若含根号 $\sqrt{a_q y + b_q}$ 无法直接多项式相除）**：
     - **左端 $[0, \epsilon]$**：用带 Lagrange 余项的二阶 Taylor 展开 $\varphi(y) = \varphi'(0) y + \frac{1}{2}\varphi''(\xi) y^2$。用粗略区间上界算 $M_0 \ge \sup_{[0,\epsilon]} |\varphi''(\xi)|$，只要取 $\epsilon < 2|\varphi'(0)| / M_0$，即严格证出 $(0,\epsilon]$ 上保号。
     - **右端 $[1-\epsilon, 1]$**：展开 $\varphi(y) = \frac{1}{2}\varphi''(1)(1-y)^2 + \frac{1}{6}\varphi'''(\xi)(1-y)^3$，取 $\epsilon < 3|\varphi''(1)| / M_1$（$M_1 \ge \sup_{[1-\epsilon,1]} |\varphi'''|$），严格证出 $[1-\epsilon, 1)$ 上保号。
     - **中段 $[\epsilon, 1-\epsilon]$**：此时函数严格远离 $0$（下界 $\ge \delta(\epsilon) > 0$），原本未判定的 5 个端点盒子直接落在 $(0,\epsilon)$ 和 $(1-\epsilon,1)$ 内被解析干掉，中间段用现成的区间算术（哪怕只有 100 个盒子）100% 全部一次通过！
  - **翻车点**：不要在中段手写 Bernstein 系数（因为 $\sigma_q(y) = \sqrt{\cdots}$ 不是多项式，转 Bernstein 还要做根号的多项式逼近，徒增工作量）；“两端解析 Taylor 上界 + 中段现成区间算术”只需改 10 行代码和 1 段证明。

- **难度**：**0.15 周**。

---

### Q5 Vershynin HDP 4.6.1 的常数

- **裁决**：**可行（案头核查），作者记忆的公式少了常数因子且指数项不对，必须改用下述精确引用或无常数安全表述。**
  理由：Vershynin (2018) *High-Dimensional Probability* Theorem 4.6.1 处理的是次高斯行向量的协方差估计，指数带有次高斯范数 $K^2$（或 $C$），绝不是裸的 $2e^{-dt^2/2}$（那是高斯矩阵奇异值 Theorem 4.4.5 的形式，且是单侧振幅）。

- **Statement 草案（最安全且100%防挑刺版）**：
  **Lemma (Covariance Concentration, Theorem 4.6.1 of Vershynin 2018).** Let $M = \frac{1}{d} \sum_{i=1}^d X_i X_i^\top \in \mathbb{R}^{K\times K}$ where $X_i$ are i.i.d. isotropic sub-Gaussian vectors with $\|X_i\|_{\psi_2} \le \kappa$ (or standard Gaussian with $\kappa = O(1)$). There exists an absolute constant $C > 0$ such that for every $u \ge 0$, with probability at least $1 - 2e^{-u^2}$,
  $$
  \|M - I\|_2 \le C \kappa^2 \max(\delta, \delta^2), \qquad \text{where } \delta = \sqrt{\frac{K}{d}} + \frac{u}{\sqrt{d}}.
  $$
  In particular, for any $c_0 \in (0, 1)$, whenever $d \ge \frac{4 C^2 \kappa^4 K}{c_0^2}$, setting $u = \frac{c_0 \sqrt{d}}{2 C \kappa^2}$ yields $\Pr(\|M - I\|_2 > c_0) \le 2 \exp\left(-\frac{c_0^2 d}{4 C^2 \kappa^4}\right)$.

  *(备选：若 $X$ 是**标准高斯矩阵**且只需奇异值界，改引 **Vershynin 2018, Theorem 4.4.5** 或 **Davidson & Szarek 2001**：此时奇异值满足 $1 - \sqrt{K/d} - t \le s_{\min} \le s_{\max} \le 1 + \sqrt{K/d} + t$，概率 $\ge 1 - 2e^{-dt^2/2}$，平方后得 $\|M-I\|_2 \le \max(\delta, \delta^2)$ where $\delta = 2(\sqrt{K/d}+t) + (\sqrt{K/d}+t)^2 \le 3(\sqrt{K/d}+t)$ for $\sqrt{K/d}+t \le 1$，这就能合法保留无未知常数 $C$ 的 $2e^{-dt^2/2}$！)*

- **路线**：
  1. 若矩阵元素是 i.i.d. $\mathcal{N}(0,1)$：直接改引 **Davidson & Szarek (2001, Theorem II.13)**，对奇异值写 $s_{\max}(A/\sqrt{d}) \le 1 + \sqrt{K/d} + t$ 和 $s_{\min}(A/\sqrt{d}) \ge 1 - \sqrt{K/d} - t$（概率 $1 - 2e^{-dt^2/2}$），再由 $\|M-I\|_2 = \max(s_{\max}^2 - 1, 1 - s_{\min}^2) \le 3(\sqrt{K/d}+t)$（当 $\sqrt{K/d}+t \le 1$ 时）推出带显式常数 $3$ 的界。
  2. 若元素是一般有界/次高斯：用上面带绝对常数 $C$ 的 Theorem 4.6.1 表述。
  - **翻车点**：把奇异值的偏差 $\sqrt{K/d}+t$ 直接当成特征值（平方后）的偏差，漏了 $(1+\delta)^2 - 1 = 2\delta + \delta^2 \le 3\delta$ 的因子 $3$。

- **难度**：**0.05 周**（半小时改写）。

---

### Q6 该扫哪条参数族（论文核心主定理定位）

- **裁决**：**反对作者死磕 (a) 的“任意 pool 全局分类”；推荐【第五条新族：顶点局部吹起谱 $\Lambda$ 的普适吸引性准则（任意 $|A|, K$）】+【(b) 等角族在 $\mu,\sigma$ 开集上的全局双稳态/次优相图】。**
  理由：(a) 对任意 $|A|=3$ pool 是不可能任务（内部平衡点个数和极限环随 $K$ 任意变化）；而顶点吹起速率 $\Lambda$ 的吸引定理**对任意 $|A|$ 和任意 $K$ 都成立**，是全文唯一能脱离“$3\times 3$ 玩具”上升到一般维度的真定理！

- **Statement 草案（第五条路：一般 $|A|, K$ 的次优顶点局部吸引与逃逸普适准则）**：
  **Theorem (Universal Vertex Blow-up Criterion for Arbitrary $|A|, K$).** For any bandit GRPO pool with $|A|$ actions and $K$ prompts:
  1. **(Suboptimal Trap Criterion)** A vertex $e_a$ (even if strictly suboptimal, $\bar r(a) < \max_b \bar r(b)$) is locally attracting on an open cone of trajectories with algebraic rate $1 - \pi_a(t) = \Theta(t^{-2})$ if the blow-up simplex $\Delta_{|A|-1}$ admits a hyperbolic sink $y^\star$ of the transverse flow with radial eigenvalue $\Lambda(y^\star) > 0$.
  2. **(Open-Set Suboptimality in Equiangular Family)** Within the $|A|=3, K=3$ equiangular family (Candidate b), there exists an explicit non-empty open set of $(\mu, \sigma)$ parameters where $\Lambda_{e_{\text{worst}}}(y^\star) \ge \Lambda_0 > 0$, guaranteeing convergence to the worst/suboptimal vertex from an open basin; and another open set where $J(\pi(t)) \to J^*$.

- **路线**：
  1. **为什么 (a)“任意 $|A|=3$ 完整分类”是陷阱**：任意 pool 下，$\mathrm{int}\,\Delta_3$ 内的平衡点方程 $\pi_a \Phi_a = \langle\Phi\rangle_{\pi^2}$ 是高次代数簇（每个 $\sigma_q$ 带一个根号，去根号后次数高达 $2^K$），根本不存在“对任意 pool 的完整分类”。作者所谓的 (a) 实际上只是**一个具体数值实例（$120^\circ$ 实例）的全局收敛证明**！一个具体数值点不能叫“族”，必须诚实认清这一点。
  2. **如何把 $120^\circ$ 实例升级成“开集族”（拯救 Candidate b）**：
     - 既然在 $(\mu_0, \sigma_0) = ((1/2, 3/10, 1/5), (3,3,30))$ 处已经算出 $y^\star$ 是双曲渐近稳定不动点且 $\Lambda(y^\star) = 0.169 > 0$，由**双曲不动点的结构稳定性（隐函数定理）**，在 $(\mu_0, \sigma_0)$ 的一个显式开球邻域 $B_\delta(\mu_0, \sigma_0)$ 内，$y^\star(\mu,\sigma)$ 光滑依赖于参数且保持 $\Lambda(y^\star(\mu,\sigma)) \ge 0.1 > 0$！
     - 这立刻白送你一个**参数开集上的严格次优吸引定理**，不需要重做全局相图（局部吸引盆开集性直接由吹起流形的双曲性保证）。
  3. **第五条新族（K=|A| 正交/One-hot 族，闭合全局相图）**：
     若令每个 prompt $q \in \{1,\dots,|A|\}$ 只奖励动作 $q$（即 $r_q = \sigma_q e_q$，one-hot 奖励族），则 $\sigma_q(\pi) = \sigma_q \sqrt{\pi_q(1-\pi_q)}$！此时**$\Phi_a$ 对 $\sigma_q$ 完全解耦**（因为 $\tilde r_q(a)/\sigma_q$ 与 $\sigma_q$ 的尺度完全抵消！）。在这个族里，可以用纯解析手段算出任意 $|A|$ 的全部内部不动点与顶点吹起流！
  - **翻车点**：把单个数值点 $(\mu_0, \sigma_0)$ 的计算机辅助证明包装成“$|A|=3$ 分类定理”，会被审稿人批为 overclaim。

- **难度**：隐函数定理扩开集 + 一般 $|A|$ 局部吹起定理包装：**0.4 周**。

---

### Q7 死路判定与全盘定位

- **裁决**：**同意“顶会（NeurIPS/ICML/ICLR）吃紧、TMLR 稳中”，但不同意“唯一翻盘点是 Q2”。真正的翻盘点是把叙事从“证明某个 $3\times 3$ 实例全局收敛”翻转为“揭示 GRPO per-prompt 归一化将复制子流扭曲为二次流（Double Replicator）并诱发次优顶点代数自锁（$t^{-2}$ 陷阱）的普适机制”。**

- **作者认为死但其实没死的方向**：
  1. **任意 $|A|$ 的局部陷阱定理没死**：顶点吹起方程 $\dot\varepsilon = -\Lambda \varepsilon^{3/2}$ 和横截流公式是**对任意 $|A|, K$ 推导出来的解析结构**！把它写成一般 $|A|$ 的定理（Theorem 1），$3\times 3$ 只是它的 Corollary / 最小非平凡实例，论文格局立刻从“$3\times 3$ 算例”升格为“一般维度渐近理论 + 低维精确相图”。
  2. **Q1 的反例是金矿**：很多理论工作试图通过证明局部/瞬时改善 $\langle \nabla J, \dot\pi \rangle > 0$ 来声称算法收敛到最优；你们证出“哪怕全单纯形 $Q \ge c\|\nabla J\|_\pi^2$，轨迹仍可被次优顶点的吹起奇点截胡”，这是极佳的**反直觉理论贡献**。

- **TMLR（或冲击顶会）的三条主线结构**：
  1. **主线一（核心机制方程，任意 $|A|, K$）**：Per-prompt $\sigma_q$ 归一化如何破坏标准 Replicator，产生 **Double Replicator 流** $\dot\pi_a = \pi_a^2 \Phi_a - \pi_a \langle\Phi\rangle_{\pi^2}$；以及有限 group size $G$ 的三阶矩/四阶矩精确偏置展开。
  2. **主线二（奇点吹起与正性幻觉，任意 $|A|$ + Q1 反例）**：一般顶点的 $\varepsilon^{1/2}$ 奇异吹起、$t^{-2}$ 代数收敛率与 $\Lambda(y^\star)$ 判据；配合 **Q1 定理**（即使 $Q \ge c\|\nabla J\|_\pi^2$ 处处成立，权重坍缩仍允许次优顶点捕获轨迹）。
  3. **主线三（低维精确相图：$|A|=2$ 全分类 + $|A|=3$ 计算机辅助全局收敛证明）**：$|A|=2$ 的精确符号律；$|A|=3$ 下通过面不可达引理（Q3）+ 区间证书（Q4）完成的 $120^\circ$ 实例全局吸引证明。

---

### 两周冲刺执行顺序 & 最终定位

**两周行动表（按性价比严格排序）**：
1. **第 1–2 天（Q5 + Q3 + Q4，清理硬伤，0.3 周）**：
   - 用 Davidson–Szarek 或带常数 $C$ 的 Vershynin 4.6.1 修掉 Q5（半小时）。
   - 用 $\sqrt{\pi_0(1-\pi_0)}$ 公因子提取 + $\frac{ds}{d\pi_0} \le \frac{C}{c}s$ 闭合 Q3（1 天）。
   - 用两端 Taylor 余界 $[0,\epsilon]\cup[1-\epsilon,1]$ + 中段区间算术修好 Q4 的 rigor regression（1 天）。
2. **第 3–6 天（Q1 + Q6，拔高主定理，0.6 周）**：
   - 把顶点吹起 $\dot\varepsilon = -\Lambda \varepsilon^{3/2}$ 正式提炼为**任意 $|A|, K$ 的一般定理**，并用隐函数定理把 $120^\circ$ 实例扩为 $(\mu,\sigma)$ 的**开集定理**（Q6）。
   - 把 Q1 写成正式的“Positivity Trap Theorem”（展示为什么 $Q \ge c\|\nabla J\|^2$ 不能阻止收敛到次优顶点）。
3. **第 7–12 天（Q2，封顶工作，0.8 周）**：
   - 放弃全单纯形 Dulac 乘子（理论上不存在）。对 $120^\circ$ 实例，直接利用 Lyapunov 函数 $J(\pi)$：用区间算术框出 $\{Q(\pi) \le 0\}$ 的位置，证明它不构成闭轨/异宿环（或用 Poincaré–Bendixson 在 $\{Q>0\}$ 子域上直接排除闭轨）。若 4 天内做不出全局排除，直接把 $|A|=3$ 定理写成“局部渐近稳定（开集吸引盆）+ 边内部点不可达”，依然是完全严格的真定理。

**一句话最诚实的定位**：
> 这是一篇**关于 Bandit GRPO 归一化动力学奇异性的高水准应用动力系统论文**——它没有给出大模型尺度的样本复杂度下界，但它首次严格揭示了 per-prompt 标准差归一化将策略演化扭曲为二次复制子流（Double Replicator），并给出了次优顶点通过边界奇性吹起（$\sigma_q = \Theta(\sqrt{\varepsilon})$）截胡正梯度流（$Q \ge c\|\nabla J\|^2$）的精确解析机制；稳过 TMLR，若将一般 $|A|$ 的吹起陷阱与 Q1 反例作为主轴包装，具备冲击 NeurIPS/ICLR 理论轨的成色。
