## A. 总体判断

在零外部新增（无新算力、数据、真实 LLM）约束下，半年后这份材料的**最高天花板是 COLT / AISTATS Strong Accept（或 JMLR / MOR 理论长文，保底 TMLR Featured）**；因无大规模实证，NeurIPS/ICML 仍非最优靶标。要越过审稿人 r8 指出的“$|A|=3$ + 池实例”天花板，**必须多出一条任意维度 $|A|\ge 3$ 的无条件全局反学习开锥定理**，把 one-hot 族从“对称截面”（定理 17.4）推进到“任意维一般参数开集 + 全局吸引域 + 精确渐近率”。

**核心提档定理草案（定理 M3，任意 $|A|$ 的全局反学习开锥）**：

> **定理（One-Hot 族任意维全局反学习开锥）** 设 $|A|=K\ge 3$，$r_q=\sigma_q e_q$（$\sigma_q>0$），权重 $\mu\in\Delta_{K-1}^\circ$ 满足严格排序 $\mu_1>\mu_2\ge\cdots\ge\mu_K>0$。若主权重满足严格超阈值条件
>
> $$
> \mu_1 > \mu_\star(\mu_{-1}) := \sup_{y\in\Delta_{K-2}}\frac{\sum_{b=2}^K \mu_b y_b(1+y_b)}{\sqrt{1+\sum_{b=2}^K y_b^2} + \sum_{b=2}^K \mu_b y_b(1+y_b)}
> $$
>
> （特别地，当 $\mu_1 > \frac{1}{2}$ 时对任意 $\mu_{-1}$ 恒成立；对称情形 $\mu_2=\cdots=\mu_K=\frac{1-\mu_1}{K-1}$ 下精确退化为 $\mu_1>\frac{1}{1+\sqrt{K-1}}$，[置信度：高，两点核验：$K=2$ 时 $1/(1+1)=1/2$，$K=3$ 时 $1/(1+\sqrt{2})=\sqrt{2}-1\approx 0.41421356$]），则：
> 1. **（与 $\sigma$ 解耦的吸收集）** 顶点 $e_1$ 的吹起横截流具有唯一稳定平衡点 $y^\star(\mu)\in\Delta_{K-2}^\circ$，径向特征值 $\Lambda(y^\star(\mu))>0$，且内点集 $\mathcal{B}_1:=\{\pi\in\Delta_{|A|-1}^\circ:\pi_1\Phi_1(\pi)>\max_{b\ge 2}\pi_b\Phi_b(\pi)\}$ 为精确正不变吸收集，从 $\mathcal{B}_1$ 出发的所有轨迹满足 $\pi(t)\to e_1$ 且 $1-\pi_1(t)=\frac{4}{\Lambda(y^\star)^2 t^2}+o(t^{-2})$。
> 2. **（无界的全局反学习开锥）** 对任意给定的 $\mu$（满足上述条件）及任意目标劣度阈值 $M>0$，存在非空开锥 $\mathcal{K}_{\text{anti}}(\mu,M):=\{\sigma\in\mathbb{R}_{>0}^K:\sigma_1 < \min_{b\ge 2}\frac{\mu_b}{\mu_1}\sigma_b - M\}$，使得对任意 $\sigma\in\mathcal{K}_{\text{anti}}$，最差动作 $1=\arg\min_a R(e_a)$ 以正测度初值集 $\mathcal{B}_1$（当 $\mu_1>\max_{b\ge 2}2\mu_b$ 时含均匀初值 $\pi(0)=\frac{1}{|A|}\mathbf{1}$）全局收敛于最差顶点 $e_1$，且沿轨迹 $Q(\pi(t))<0$ 最终恒成立。

---

## B. 半年路线图（26 周，6 个里程碑）

**分类定位**：
- **必做（不做则主定理带洞，无法投出）**：**M1**（4 周）、**M2**（4 周）。
- **提档（决定能否跳出“$|A|=3$ 特例”、冲击 COLT/AISTATS 主会）**：**M3**（6 周）、**M4**（5 周）。
- **高风险高回报（冲击新方法与序列级深度扩展）**：**M5**（4 周）、**M6**（3 周）。

---

### M1：【必做】封闭 (H-corner) 二维区间证书，使定理 13.9″ 彻底无条件化

1. **目标与可交付定理草案**：消除定理 13.9″ 中的条件假设 (H-corner)，使 $120^\circ$ 池全局渐近率 $1-\pi_0(t)\sim 139.400/t^2$ 成为无条件定理。
   > **引理 13.24（角点排斥的全局二维严格正性证书）** 在 $120^\circ$ 池（定理 13.9′ 设定）的顶点 $e_0$ 吹起坐标 $(\varepsilon,y_2)\in D_\star:=[0,\varepsilon_\star]\times[0,\delta_\star]$（其中 $\varepsilon_\star,\delta_\star\in(0,1/2]$ 为显式有理常数）上，定义正规化角点漂移函数 $\rho(\varepsilon,y_2):=y_2^{-2}\frac{\mathrm d y_2}{\mathrm d\tau}(\varepsilon,y_2)$。则 $\rho$ 在 $D_\star$ 上实解析，且满足严格下界
   >
   > $$
   > \inf_{(\varepsilon,y_2)\in D_\star}\rho(\varepsilon,y_2) \ge c_\star := \frac{1}{5} > 0 .
   > $$
   >
   > （已知精确边界值 $\rho(\varepsilon,0)=\frac{9}{40\sqrt{1-\varepsilon}}\ge\frac{9}{40}=0.225>0.2$，[置信度：极高，依定理 13.22；两点核验：$\varepsilon=0$ 时 $9/40=0.225$，$\varepsilon=19/100$ 时 $9/(40\times 0.9)=1/4=0.25$]）。推论：假设 (H-corner) 无条件成立，定理 13.9″ 的渐近率对全单纯形 $\Delta_2^\circ$ 上任意初值无条件成立。
2. **依赖**：直接依赖命题 13.21（$\mathrm dy_2/\mathrm d\tau$ 精确闭式）、定理 13.22（$y_2\to 0$ 极限 $\frac{9}{40\sqrt{1-\varepsilon}}$）及引理 13.A / 定理 13.9′（内点全局收敛至 $e_0$，保证轨迹有限时间进入 $\varepsilon\le\varepsilon_\star$）。无需等待其他里程碑。
3. **关键步骤**：
   - **Step 1（代数去奇异化，SymPy）**：将命题 13.21 中的 $\frac{\mathrm d y_2}{\mathrm d\tau}$ 在 $y_2=0$ 处做精确因式分解，提取 $y_2^2$ 因子，把 $\rho(\varepsilon,y_2)$ 写成有理函数与平方根复合形式 $\frac{P(\varepsilon,y_2,s_1,s_2,s_3)}{Q(\varepsilon,y_2,s_1,s_2,s_3)}$，其中 $s_q=\sigma_q/\sqrt{\varepsilon}$。
   - **Step 2（一阶 Taylor 余项显式界，SymPy + 手工不等式）**：将 $\rho(\varepsilon,y_2)=\frac{9}{40\sqrt{1-\varepsilon}}+y_2 R_1(\varepsilon,y_2)$ 展开，符号计算 $\partial_{y_2}\rho(\varepsilon,y_2)$ 的分子分母多项式，在 $(\varepsilon,y_2)\in[0,1/4]\times[0,1/16]$ 上用三角不等式给出 $|R_1(\varepsilon,y_2)|\le M_1$ 的显式有理上界。
   - **Step 3（二维有理区间算术网格验证，Python `mpmath.iv` / `flint` 精确有理细分）**：若解析界 $M_1$ 对应的 $\delta_\star$ 偏小，对整个 $[0,\varepsilon_\star]\times[0,\delta_\star]$ 及过渡带 $[0,\varepsilon_\star]\times[\delta_\star, y_{2,\min}]$ 运行二维 dyadic 区间细分（Moore–Skelboe 算法），输出有限个有理矩形盒的严格下界表。
   - **Step 4（与内部 Sturm 盆地拼接）**：核对引理 13.A 的横截吸收区间与 $y_2\le\delta_\star$ 区域存在严格重叠，封闭定理 13.9″ 的证明链。
4. **验收条件**：
   - 交付一份无条件定理 13.9″ 的完整 LaTeX 证明；
   - 若使用解析 Taylor 界，给出不依赖计算机的显式有理不等式链；若使用区间细分，盒总数 $\le 200$ 个，每个盒的上下界用精确有理数（`Fraction`）打印成附录核验表，脚本运行时间 $<5$ 秒且零浮点近似。
5. **失败的数学标志**：
   - 在 $(0,\varepsilon_\star)\times(0,\delta_\star)$ 内发现零点 $\rho(\varepsilon_0,y_{2,0})=0$（由于 $\rho(\varepsilon,0)\ge 9/40>0$ 且连续，在充分小的 $\delta_\star(\varepsilon_\star)$ 下**数学上不可能发生**；唯一的失效模式是人为把 $\varepsilon_\star$ 取到了某个使 $\sigma_q(\varepsilon,y_2)=0$ 退化的内点奇点上）。
   - **应对**：若 $\varepsilon_\star$ 过大导致盒内包含 $\sigma_q$ 退化点，立即缩小 $\varepsilon_\star$（因为定理 13.9′ 已无条件证明 $\varepsilon(t)\to 0$，只需任意正的 $\varepsilon_\star>0$ 即可衔接渐近阶段）。
6. **预计工作量**：**4 周**（第 1–4 周）。

---

### M2：【必做】证明 $|A|=3$ 时 $\Psi_a\ge 0 \iff$ 局部最优，并给出一般池局部-全局安全吸引的 Sturm–Lyapunov 充分准则

1. **目标与可交付定理草案**：解决已知缺口中的“$\Psi_a\ge 0 \Rightarrow$ 最优”猜想（先在 $|A|=3$ 完整解决，再用二元边归纳推到 $|A|\ge 4$），并把定理 13.7 的“结构性失明”正命题化。
   > **定理 13.25（顶点渐近方向泛函 $\Psi_a$ 的最优性刻画）** 设顶点 $e_a$ 满足非退化边条件（$\forall b\ne a,\Sigma_{ab}>0$）且在吹起横截面 $\Delta_{|A|-2}$ 上存在吸引平衡点 $y^\star\in\Delta_{|A|-2}^\circ$（即 $\Lambda(y^\star)>0$）。记边优劣差向量 $\bar\delta_b:=R(e_a)-R(e_b)$。则：
   > 1. **（必要与充分性准则）** $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)\ge 0$ 对所有容许横截平衡点 $y^\star$（满足边相容性约束 $\operatorname{sgn}(h_b|_{e_b})=\operatorname{sgn}(\Sigma_{ab})$）恒成立的充要条件是 $\bar\delta\in\mathcal{C}_a^\star$，其中 $\mathcal{C}_a^\star$ 为吹起平衡流可行方向锥的对偶锥；
   > 2. **（$|A|=3$ 的 Sturm 精确判定）** 当 $|A|=3$ 时，$y^\star=(y_1^\star,1-y_1^\star)$ 由一维代数方程 $h_1(y_1)-h_2(y_1)=0$ 唯一决定；若池满足边单调相容条件 $\bar\delta_b>0\iff \Sigma_{ab}>0$，则 $\Psi_a(y^\star)>0\iff e_a$ 为严格局部最优顶点（$\bar\delta_1>0,\bar\delta_2>0$）。反之，只要 $\bar\delta_1\bar\delta_2<0$，必存在保持 $\Lambda(y^\star)>0$ 的权重微扰使 $\Psi_a(y^\star)<0$（反学习开集紧邻鞍型奖励配置）。
2. **依赖**：依赖定理 13.7（$\Psi_a$ 公式）、定理 13.2/13.10（吹起横截流）、命题 13.16（角点斜率 $h_b|_{y=e_b}=\kappa_G\Sigma_{ab}$）。
3. **关键步骤**：
   - **Step 1（$|A|=3$ 横截平衡方程有理化，SymPy）**：在 $y_1+y_2=1$ 上引入平方根参数化（或消元理想），将平衡方程 $F_{\text{trans}}(y_1):=y_1 h_1(y_1)-(1-y_1)h_2(y_1)=0$ 与目标差线性零点 $L_{\bar\delta}(y_1):=y_1\bar\delta_1+(1-y_1)\bar\delta_2=0$ 转化为同变量的代数多项式。
   - **Step 2（Sturm 序列比较零点位置）**：利用命题 13.16 给出端点符号 $F_{\text{trans}}(0)=-\kappa_G\Sigma_{a2}$、$F_{\text{trans}}(1)=\kappa_G\Sigma_{a1}$，通过 Sturm 互余序列判定唯一根 $y_1^\star$ 落在区间 $(0, \frac{\bar\delta_2}{\bar\delta_2-\bar\delta_1})$ 的充要条件。
   - **Step 3（二元子面归纳至 $|A|\ge 4$）**：对 $|A|\ge 4$，取任意二元边 $\operatorname{conv}(e_a,e_b)$，限制流退化为 $|A|=2$ 情形（已证 13.5），利用角点排斥性（命题 13.16）将内部平衡点 $y^\star$ 的支撑锥与二元边符号绑定。
4. **验收条件**：
   - 给出定理 13.25 的完整证明；
   - 若“无条件 $\Psi_a\ge 0\Rightarrow \bar\delta\ge 0$”在某混合符号 $\bar\delta$ 下仅对参数锥成立，则必须明确写出充要代数判据 + 一个显式 3 动作池验证点。
5. **失败的数学标志**：
   - 构造出一个具体池，使得 $\bar\delta_1>0,\bar\delta_2<0$（$e_a$ 非全局最优），但对**所有**使 $\Lambda(y^\star)>0$ 的容许 $\mu$ 都有 $\langle y^\star,\bar\delta\rangle\ge 0$。
   - **应对**：这不是失败，而是更精细的定理——立刻将该反例升级为“定理 13.25(b)：即使在吸引顶点上要求 $\Psi_a>0$，也无法排除存在更优顶点 $e_b$（因为 $y^\star$ 在劣方向 $b$ 上的分量被横截流压制在 $y_b^\star < \frac{\bar\delta_1}{|\bar\delta_2|+\bar\delta_1}$）”，从而证明“连 $\Psi_a>0$ 都是最优性的不充分条件”，进一步强化定理 13.7 的“结构性失明”主旨！
6. **预计工作量**：**4 周**（第 5–8 周）。

---

### M3：【提档核心】One-Hot 族一般 $(\mu,\sigma)$ 与任意 $|A|\ge 3$ 的全局相图与反学习开锥定理

1. **目标与可交付定理草案**：攻克审稿人 r8 最核心的批评（“no general theorem, scope=3 actions”），完成 A 部分给出的核心提档定理，并给出一般 $\mu$ 下内部平衡点与顶点吸引域的完整 Sturm 代数分类。
   > **定理 17.8（任意 $|A|\ge 3$ 下 One-Hot 族的非对称平衡点分类与全局反学习开锥）** 设 $|A|=K\ge 3$，$r_q=\sigma_q e_q$，$\mu\in\Delta_{K-1}^\circ$。
   > 1. **（与 $\sigma$ 完全解耦的横截主值约化）** 在任意顶点 $e_a$ 的吹起横截流中，稳定平衡点 $y^\star\in\Delta_{K-2}^\circ$ 由一维标量参数 $\lambda=\langle y^2,h\rangle>0$ 唯一参数化：各分量满足三次/二次代数关系 $y_b^2 h_b(y)=\lambda y_b$，且当 $\mu_{-a}$ 具有 $m\le K-1$ 个不同取值时，平衡方程严格降维为 $m$ 维单调代数系统。
   > 2. **（任意维显式充分开集與全局吸引盆地）** 当 $\mu_a > \frac{1}{2}$ 时，对任意无约束的其余权重 $\mu_{-a}\in(0,1-\mu_a)^{K-1}$，集合 $\mathcal{B}_a(\mu):=\{\pi\in\Delta_{K-1}^\circ:\pi_a > \max_{b\ne a}\frac{\mu_b}{\mu_a}\pi_b\}$ 是流的精确正不变集；在 $\mathcal{B}_a(\mu)$ 上 $\frac{\mathrm d}{\mathrm dt}\ln(\pi_a/\pi_b)>0$ 严格单调，故无周期轨、无同宿环，所有 $\pi(0)\in\mathcal{B}_a(\mu)$ 无条件收敛到 $e_a$。
   > 3. **（反学习开锥的精确边界）** 结合定理 18.3′（逐 prompt 缩放对称性），对任意固定 $\mu$ 只要 $e_a$ 具备非空吸引盆地 $\mathcal{U}_a(\mu)$，则使 $e_a$ 成为严格最差顶点的奖励尺度集合为显式开半空间交 $\mathcal{K}_{\text{worst}}(a,\mu)=\{\sigma\in\mathbb{R}_{>0}^K:\sigma_a < \min_{b\ne a}\frac{\mu_b}{\mu_a}\sigma_b\}$；在该开锥上，流以 $\mathcal{U}_a(\mu)$ 的正 Lebesgue 测度初值收敛到全局最差策略，且渐近率恒为 $1-\pi_a(t)\sim \frac{4}{\Lambda_a(\mu)^2 t^2}$。
2. **依赖**：依赖定理 17.7（$\Phi$ 与 $\sigma$ 完全解耦）、命题 17.3（图上平衡点方程）、定理 17.4（对称情形 $\mu_a>\frac{1}{1+\sqrt{|A|-1}}$）、定理 18.3′（正缩放对称性）。
3. **关键步骤**：
   - **Step 1（对数比单调 Lyapunov 构造，任意 $|A|$ 手工证明）**：计算 $\frac{\mathrm d}{\mathrm dt}\ln\frac{\pi_a}{\pi_b}=\pi_a\Phi_a(\pi)-\pi_b\Phi_b(\pi)$。在 one-hot 族下，利用 $\tilde r_q(a)/\sigma_q = (\delta_{qa}-\pi_a)/\sqrt{\pi_q(1-\pi_q)^2+\sum_{c\ne q}\pi_q^2\pi_c}$ 的精确闭式，证明当 $\mu_a/\mu_b$ 跨过显式阈值时，商空间区域 $\pi_a/\pi_b > \gamma_{ab}$ 正不变且严格单调递增。
   - **Step 2（吹起横截平衡点的一维标量折合，IFT + Sturm）**：在顶点 $e_a$ 吹起极限 $\varepsilon\to 0$ 下，写出 $h_b(y)$ 的精确极限式（仅含 $\mu$ 与 $y_b/\sqrt{1+\|y\|_2^2}$），将 $y_b h_b(y)=\lambda$ 表示为每个 $y_b=g_b(\lambda;\mu_b)$ 的隐函数，证明 $\sum_{b\ne a}g_b(\lambda;\mu_b)=1$ 关于 $\lambda$ 严格单调，从而在任意维度 $|A|$ 下证明横截平衡点 $y^\star(\mu)$ 的存在唯一性与 $\Lambda(y^\star)>0$ 的充要判据。
   - **Step 3（$|A|=3$ 全参数空间 $(\mu_1,\mu_2,\mu_3)$ 的 Sturm 分岔图，SymPy）**：在 $|A|=3$ 下消去 $\lambda$，得到关于 $y_1\in(0,1)$ 的显式多项式 $\Phi_{\text{trans}}(y_1;\mu_1,\mu_2)=0$，求其关于 $y_1$ 的判别式 $\Delta(\mu_1,\mu_2)$，画出 $\Delta_2$ 上的精确吸引域相图（包含对称线 $\mu_2=\mu_3$ 上的已知分岔点 $\mu_1=\sqrt{2}-1$）。
4. **验收条件**：
   - 任意 $|A|\ge 3$ 的定理 17.8 证明完全不依赖计算机辅助（纯解析单调性 + 一维隐函数单调性）；
   - $|A|=3$ 的非对称分岔边界 $\mu_1=\mu_\star(\mu_2/\mu_3)$ 在 $\mu_2=\mu_3$ 处精确还原 $\sqrt{2}-1$，在 $\mu_3\to 0$ 处精确还原 $|A|=2$ 的阈值 $\frac{1}{2}$。
5. **失败的数学标志**：
   - 在吹起极限下，$h_b(y)$ 关于 $y$ 存在强非对角耦合，导致 $y_b h_b(y)=\lambda$ 无法解耦为单调的 $y_b=g_b(\lambda)$，或者在非对称 $\mu$ 下出现多个内部横截平衡点。
   - **应对**：若出现多平衡点，用 Brouwer 度 / 奇偶性加上角点排斥（命题 13.16：在 one-hot 下 $\Sigma_{ab}>0$ 恒成立）证明稳定集有界，并用 Step 1 的对数比锥 $\mathcal{B}_a(\mu)$ 直接绕开横截多平衡点问题，仍然无损交付任意 $|A|$ 的全局吸引域与反学习开锥！
6. **预计工作量**：**6 周**（第 9–14 周）。

---

### M4：【提档核心】$|A|=3$ 三分定理（13.15′）的闭环：Cycle Graph 支的 Dulac–Sturm 排除或显式分支见证

1. **目标与可交付定理草案**：彻底消除定理 13.15′ 中尴尬的“cycle graph 支无见证也无排除（open）”，将三分定理升级为**二分定理（无异宿环）**或**带显式见证的完整三分分类定理**。
   > **定理 13.15‴（$|A|=3$ 边界异宿环的鞍值判据与 One-Hot 族/非退化池的无环二分定理）** 设 $|A|=3$，记单纯形三顶点为 $e_0,e_1,e_2$。
   > 1. **（非退化池的边界异宿环不存在性）** 若池满足三边非退化条件（$\forall a\ne b,\Sigma_{ab}\ne 0$），则由二元边单向流性质（定理 13.5），边界 $\partial\Delta_2$ 上构成有向异宿 3-环 $e_0\to e_1\to e_2\to e_0$ 的必要条件是三边符号形成循环优势 $\Sigma_{10}>0,\Sigma_{21}>0,\Sigma_{02}>0$（即 Condorcet 循环池）。特别地，**任何只含 $K=2$ 个 prompt 的池、以及任意 $K$ 的正权重 one-hot 族，均不可能形成边界异宿环**，其 $\omega$-极限严格二分（仅含顶点或退化边平衡点）。
   > 2. **（Condorcet 循环池的吹起鞍值定性）** 对满足循环优势 $\Sigma_{10},\Sigma_{21},\Sigma_{02}>0$ 的 $K\ge 3$ 池，在每个顶点 $e_a$ 的吹起横截边 $E_a\cong[0,1]$ 上，角点入边 $y=0$ 与出边 $y=1$ 均为双曲鞍点，其对数回归映射由吹起鞍值比
   >
   > $$
   > \nu_a := \frac{|\lambda_{\text{out}}(e_a)|}{\lambda_{\text{in}}(e_a)} = \frac{\Sigma_{\text{next}(a),a}}{|\Sigma_{\text{prev}(a),a}|}
   > $$
   >
   > 控制 [置信度：中，具体系数依赖吹起时间重标定 $\mathrm d\tau=\sqrt{\varepsilon}\mathrm dt$ 在入边与出边上的渐近匹配因子 $\kappa_G$，需在 Step 1 中用命题 13.16 精确核对]：当 $\prod_{a=0}^2 \nu_a > 1$ 时异宿环排斥；当 $\prod_{a=0}^2 \nu_a < 1$ 时异宿环吸引（给出 cycle graph 支的显式开集见证）。
2. **依赖**：依赖定理 13.5（$|A|=2$ 边上单调流）、命题 13.16（角点特征值 $h_b|_{e_b}=\kappa_G\Sigma_{ab}$）、定理 13.15′（Poincaré–Bendixson 三分框架）。
3. **关键步骤**：
   - **Step 1（边界有向图拓扑阻塞分析，纯组合/线性代数）**：在每条二元边 $\operatorname{conv}(e_a,e_b)$ 上，利用定理 13.5 证明非退化时边上无内部平衡点且流向唯一由 $\Sigma_{ab}$ 的符号决定。证明若存在 cycle graph，有向边必须构成 3-cycle $0\to 1\to 2\to 0$。
   - **Step 2（$K=2$ 与 One-Hot 族的直接排除）**：证明 $K=2$ 时边符号由二维向量投影决定，不可能出现 3-cycle（平面上三个向量两两夹角关系禁止严格循环号）；证明 one-hot 族在任意边上由权重差 $\mu_a-\mu_b$ 定号，因实数全序性 $(\mu_0-\mu_1)+(\mu_1-\mu_2)+(\mu_2-\mu_0)=0$ 绝对禁止严格 3-cycle！
   - **Step 3（$K=3$ 循环对称池的检验，SymPy）**：构造旋转对称的 Rock-Paper-Scissors 奖励池 $r_q$（$K=3$，$\mu_q=1/3$，三动作循环移位），计算 $\Sigma_{ab}$。若 $\Sigma$ 反对称或同号，直接得到显式异宿环见证！
   - **Step 4（吹起 Dulac / 回归映射计算）**：在顶点吹起复形（将 $\Delta_2$ 的三个顶点吹起成六边形 $\widetilde{\Delta}_2$）上，沿异宿环计算 6 个双曲角点的特征值乘积（Hofbauer–Sigmund 边界环准则在吹起流上的推广）。
4. **验收条件**：
   - 无条件证明：$K=2$ 池与 one-hot 族**绝无** cycle graph 支（把定理 13.15′ 在这两大核心族上彻底降为干净的二分定理）；
   - 对一般 $K=3$ 池，要么给出一个显式的 $3\times 3$ 奖励矩阵 $R$ 使轨迹数值+解析缠绕边界 3-环（填入 13.15′ 作为第 3 支的显式见证），要么证明 $\Sigma_{ab}$ 的代数结构禁止 $\Sigma_{10},\Sigma_{21},\Sigma_{02}$ 同号（从而对**所有**池彻底排除 cycle graph 支！）。**无论哪一边成立，都是一个100% 闭合的定理！**
5. **失败的数学标志**：
   - 发现 $\Sigma_{ab}$ 其实是对称的或来自某个势差（如果是这样，Step 1 立即证出**对一切池都不存在 3-cycle**——这不仅不是失败，反而会在第 1 周就直接把定理 13.15′ 的 cycle graph 支彻底砍掉，升级为普适二分定理！）。
   - 若存在 3-cycle 但回归映射出现 $\prod \nu_a = 1$ 的全退化中心情形：此时用命题 13.20 的三阶残余系数打破退化，或直接将该对称循环池作为“Cycle Graph 存在性见证”写入定理。
6. **预计工作量**：**5 周**（第 15–19 周）。

---

### M5：【高风险高回报】从 Tabular 到长度为 $H$ 的自回归序列级 GRPO：前缀树缩并动力学与单瓶颈坍缩定理

1. **目标与可交付定理草案**：回应审稿人 r8 关于“tabular 3-action vs LLM sequence GRPO”的质疑，把第 16 节从“只搬代数的静态恒等式”升级为**真正的自回归动力学定理**。
   > **定理 16.4（深度 $H$ 自回归树上序列级 GRPO 的单瓶颈退化与反学习提升定理）** 设策略 $\pi_\theta(y_{1:H}\mid q)=\prod_{h=1}^H \pi^{(h)}(y_h\mid q, y_{<h})$ 定义在深度为 $H$、词表大小为 $V$ 的分叉树上，每个深度 $h$、前缀节点 $u$ 具有独立 tabular softmax 参数，奖励 $r_q(y_{1:H})$ 在序列末端给出，采用序列级 per-prompt 标准差 $\sigma_q=\operatorname{Std}_{y\sim\pi(\cdot\mid q)}[r_q(y)]$ 归一化。
   > 1. **（前缀边缘流缩并定理）** 若在某个前缀层 $h_\star\in\{1,\dots,H\}$ 上，后继子树奖励关于条件策略已收敛或呈条件常量（即 $r_q(y_{1:H})=\bar r_q(y_{1:h_\star})$），则顶层及直到 $h_\star$ 层的自回归参数梯度流诱导的边缘序列分布 $\Pi(y_{1:h_\star})$ 满足与单步 bandit GRPO 具有**相同符号二次型 $Q_{\text{seq}}(\mu,\sigma)$** 的修正流：
   >
   > $$
   > \frac{\mathrm d J}{\mathrm d t} = \sum_{u\in\mathcal{T}_{\le h_\star}} \pi(u)^2 \,\mathcal{Q}_u(\pi,\mu,\sigma) ,
   > $$
   >
   > 其中每个前缀节点 $u$ 的局部速度携带前缀到达概率平方因子 $\pi(u)^2$（**前缀减速效应**）。
   > 2. **（序列级 $t^{-2}$ 尾停滞与反学习的精确提升）** 对任意 tabular 反学习池 $(R,\mu)$（如 $120^\circ$ 池或 M3 的 one-hot 开锥池），将其嵌入深度 $H$ 树中任意深度为 $h_0$ 的前缀分叉节点 $u_0$（其余分支固定为确定性或均匀奖励），则自回归 GRPO 流以正测度初值使节点 $u_0$ 收敛到最差 token 分支，且收敛时间被前缀概率因子拉长至 $1-\pi(a_{\text{worst}}\mid u_0, t) \sim \frac{4}{\pi(u_0)^2\Lambda^2 t^2}$。
2. **依赖**：依赖第 16 节现有序列级归约代数、定理 11（符号律 $Q$）、定理 13.2（顶点吹起与 $t^{-2}$ 渐近率）。
3. **关键步骤**：
   - **Step 1（自回归树参数雅可比链式法则，手工推导）**：设叶子序列 $a=(y_1,\dots,y_H)$，写出 $\nabla_{\theta_u}\ln\pi_\theta(a)$ 在共享/非共享前缀节点 $u$ 上的显式投影，计算 Riemannian 度量张量 $G_{\text{tree}}(\pi) = \sum_{u}\pi(u)^2 G_u(\pi(\cdot\mid u))$。
   - **Step 2（单分叉层嵌入的精确不变流形，SymPy 核验 $H=2, V=2$）**：证明当奖励只依赖第 $h_0$ 层 token（或后续层已坍缩到顶点 $\varepsilon_{\text{leaf}}=0$）时，其余层参数梯度恒为零，第 $h_0$ 层的条件策略流 $\dot\pi(v\mid u_0)$ 精确同构于乘以时间重标定因子 $\pi(u_0)^2$ 的 tabular GRPO 流。
   - **Step 3（多层并发坍缩的主导指数比较）**：当第 1 层与第 2 层同时向各自顶点坍缩时（$\varepsilon_1(t)\to 0, \varepsilon_2(t)\to 0$），分析耦合常微分方程组 $\dot\varepsilon_1 = -\Lambda_1 \varepsilon_1^{3/2} + O(\varepsilon_1\varepsilon_2)$ 与 $\dot\varepsilon_2 = -(1-\varepsilon_1)^2\Lambda_2\varepsilon_2^{3/2}$，证明两层同以 $t^{-2}$ 收敛且渐近前因子可精确解耦。
4. **验收条件**：
   - 给出深度 $H$ 树上 Riemannian 度量矩阵 $G_{\text{tree}}(\pi)$ 的分块对角精确闭式；
   - 在 $H=2, V=2$（共 4 条序列路径）上用 SymPy 符号验证 $\dot\pi_{y_1,y_2}$ 表达式与叶子宏动作公式完全吻合；
   - 完成定理 16.4 的严格证明。
5. **失败的数学标志**：
   - 当全部 $H$ 层共享**同一个** token 词表参数矩阵 $\theta\in\mathbb{R}^V$（即状态无关的 tied weights）时，不同层的梯度发生跨层线性干涉，导致单节点不变流形破裂。
   - **应对**：在定理 16.4 的条件中明确区分 **Prefix-Tabular Autoregressive（每个前缀历史 $y_{<h}$ 拥有独立 logit，对应带上下文区分能力的 Transformer 表征极限）** 与 **State-Tied Homo-Token（状态盲共享参数）**，证明前者精确保持全部 tabular 定理，并对后者给出 $H=2$ 的跨层干涉修正项。
6. **预计工作量**：**4 周**（第 20–23 周）。

---

### M6：【收官整合】一般池的开集微扰稳定性定理（从“一个池”到“开球”）与全书精确证书总装

1. **目标与可交付定理草案**：把 $120^\circ$ 池（定理 13.9″）和三阶残余格（命题 13.20）从“孤立有理点池”推广为**参数空间中的显式开球定理**，并完成全论文定理依赖链总装。
   > **定理 13.26（全局反学习与 $t^{-2}$ 渐近率的双曲-吹起结构稳定性定理）** 设基准池 $P_0=(R_0,\mu_0)$（例如 $120^\circ$ 池）在吹起复形 $\widetilde{\Delta}_{|A|-1}$ 上满足：(i) 内部无平衡点且具有严格 Lyapunov/Sturm 耗散证书；(ii) 吸引顶点 $e_0$ 的吹起横截平衡点 $y^\star(P_0)$ 双曲吸引（$D_y F_{\text{trans}}(y^\star)$ 特征值实部 $\le -\gamma_0<0$）且 $\Lambda(y^\star(P_0))>0$；(iii) 吹起角点排斥常数 $c_\star(P_0)>0$（引理 13.24）。则存在显式可计算的扰动半径 $\eta_\star>0$，使得对开球 $\mathcal{B}_{\eta_\star}(P_0)$ 内的**任意**池 $P=(R,\mu)$：
   > 1. 全局吸引性不变：从任意内点 $\pi(0)\in\Delta_{|A|-1}^\circ$ 出发，$\pi(t)\to e_0$；
   > 2. 渐近率实解析连续变形：$1-\pi_0(t) = \frac{4}{\Lambda(y^\star(P))^2 t^2} + o(t^{-2})$，其中 $P\mapsto \Lambda(y^\star(P))$ 在 $\mathcal{B}_{\eta_\star}(P_0)$ 上实解析；
   > 3. 反学习保持：在 $\mathcal{B}_{\eta_\star}(P_0)$ 上 $\Psi_0(y^\star(P))<0$ 恒成立，故 $Q(\pi(t))/\|\nabla J\|^2 \to -\infty$ 在整个参数开球上无条件成立。
2. **依赖**：依赖 M1（引理 13.24）、M2–M5 的全部交付定理。
3. **关键步骤**：
   - **Step 1（紧致吹起流形 $\widetilde{\Delta}_2$ 上的向量场 $C^1$ 连续依赖性）**：验证去奇异化重标定向量场 $\widetilde{F}(\varepsilon,y;P)=\varepsilon^{-1/2}F(\varepsilon,y;P)$ 在紧集 $\widetilde{\Delta}_2\setminus\{\text{源顶点}\}$ 上关于参数 $P=(R,\mu)$ 是 $C^1$ 映射（要求 $\sigma_q(P_0)$ 在吸引区域外非退化）。
   - **Step 2（隐函数定理 + 区间 Lipschitz 半径估算）**：对 $120^\circ$ 池，计算 $y^\star(P_0)$ 处 $\partial_y F_{\text{trans}}$ 的精确值，用紧集上 Sturm 多项式系数的 Lipschitz 界给出保证无内部零点的显式半径 $\eta_\star>0$（如 $\eta_\star = 10^{-3}$）。
   - **Step 3（全稿形式化审计与脚本一键复现封装）**：整理 M1–M6 的所有符号核验与有理区间证书脚本，确保全部定理无循环依赖、无未证假设。
4. **验收条件**：
   - 给出定理 13.26 的完整证明，并为 $120^\circ$ 池计算出一个具体的显式正有理数半径 $\eta_\star>0$；
   - 全文所有定理（11 至 18）构成一张零缺口、零条件悬置的有向无环图（DAG）。
5. **失败的数学标志**：
   - 在源顶点 $e_1,e_2$ 附近，$\widetilde{F}$ 关于池参数 $P$ 不一致连续（因为 $R$ 微扰可能改变源顶点的边符号 $\Sigma_{12}$）。
   - **应对**：固定源顶点的非退化边符号（在开球内 $\Sigma_{ab}(P_0)\ne 0$ 自然保持同号），用命题 13.16 证明源顶点邻域始终存在固定大小的指数排斥隔离球，从而只需在挖去源顶点小邻域的紧致吸收子流形上应用 $C^1$ 扰动界。
6. **预计工作量**：**3 周**（第 24–26 周）。

---

## C. 三条候选“主会级”定理的可行性逐条判断

### 候选 1：$|A|\ge 4$ 的第一条结构性定理（吹起角点排斥传递与 $|A|\ge 4$ 吸收锥内无环定理）

- **Statement 草案**：
  > **定理 C.1（任意 $|A|\ge 4$ 下非退化顶点的局部吹起渐近分类与单调吸收锥）** 设 $|A|\ge 4$，顶点 $e_a$ 满足：(i) 强非退化边排斥：对所有 $b\ne a$，$\Sigma_{ab}>0$；(ii) 吹起横截流 $\dot y_b = -y_b(y_b h_b(y)-\langle y^2,h(y)\rangle)$ 在 $\Delta_{|A|-2}^\circ$ 上存在唯一稳定平衡点 $y^\star$（特征值实部 $<0$）且满足横截对数凹性/单调判据 $\frac{\partial (y_b h_b(y))}{\partial y_c}\le 0\ (\forall b\ne c)$。则：
  > 1. 横截面 $\Delta_{|A|-2}$ 上不存在周期轨、异宿环或混沌吸引子，$\Delta_{|A|-2}^\circ$ 内一切吹起轨迹收敛到 $y^\star$；
  > 2. 若 $\Lambda(y^\star)>0$，则原流在 $e_a$ 的开邻域内无同宿环，且任意进入该邻域的轨迹以精确普适率 $1-\pi_a(t) = \frac{4}{\Lambda(y^\star)^2 t^2}+o(t^{-2})$ 收敛到 $e_a$，渐近方向锁相于 $\frac{\pi_b(t)}{1-\pi_a(t)}\to y_b^\star$。
- **证明骨架**：
  1. 利用定理 13.2/13.10（已对任意 $|A|,K$ 成立）写出 $|A|-2$ 维吹起横截流；
  2. 利用命题 13.16（已证 $h_b|_{e_b}=\kappa_G\Sigma_{ab}$）证明当 $\Sigma_{ab}>0$ 时，$\partial\Delta_{|A|-2}$ 的所有低维面都是强排斥的（Hofbauer 持久性定理 / Conley 边界排斥指标）；
  3. 在条件 $\frac{\partial(y_b h_b)}{\partial y_c}\le 0$ 下，横截流构成投射单纯形上的**竞争型单调系统（Competitive Monotone System，Hirsch–Smith 理论）**，承载余维 1 不变流形；当 $|A|=4$ 时横截面为二维 $\Delta_2$，直接在吹起横截面上恢复 Poincaré–Bendixson 定理！
- **最大风险**：一般奖励池的 $h_b(y)$ 分母含 $\sigma_q(y)=\sqrt{\langle y,r_q^2\rangle-\langle y,r_q\rangle^2}$，求导后交叉项 $\frac{\partial h_b}{\partial y_c}$ 符号未必恒负；若只对 $|A|=4$ 做，横截面 $\Delta_2$ 是二维的（P–B 在吹起边界上依然有效！），但对 $|A|\ge 5$ 若无特殊池结构（如 one-hot 族），竞争单调条件会退化为较强的充分条件。
- **成功概率**：**$|A|=4$ 吹起边界 P–B 版本：85%**；**任意 $|A|\ge 5$ 一般池版本：45%**（限制在 one-hot 族时为 **95%**，已并入 M3）。

---

### 候选 2：One-Hot 族一般 $(\mu,\sigma)$ 的完整相图与任意 $|A|$ 全局反学习开锥

- **Statement 草案**：即 **A 部分与 M3 的定理 17.8**（任意 $|A|\ge 3$ 的对数比单调吸收锥 $\mathcal{B}_a(\mu)$ + 一维标量 $\lambda$ 折合横截平衡点唯一性 + $|A|=3$ 的全参数 $(\mu_1,\mu_2,\mu_3)$ Sturm 分岔图 + 任意维反学习开半空间交 $\mathcal{K}_{\text{worst}}(a,\mu)$）。
- **证明骨架**：
  1. 定理 17.7 已严格将 $\Phi$ 与 $\sigma$ 解耦，故相图、平衡点、吸引域和速率常数 $\Lambda(\mu)$ **100% 只依赖 $\mu\in\Delta_{|A|-1}$**；
  2. 在任意 $|A|$ 下，利用 $\ln(\pi_a/\pi_b)$ 的时间导数构造显式正不变锥 $\mathcal{B}_a(\mu)$，无需解高次多项式即可证明全局收敛与无环性；
  3. 在吹起极限 $\varepsilon\to 0$ 下，利用 $y_b^2 h_b(y)=\lambda y_b$ 的可分离结构，将 $|A|-2$ 维平衡方程缩并为关于标量 $\lambda$ 的一维单调方程 $\sum_{b\ne a} g_b(\lambda;\mu_b)=1$；
  4. 最后用定理 18.3′（逐 prompt 缩放对称性）在不触碰轨迹的前提下自由调节 $\sigma$，把期望奖励 $R(e_a)=\mu_a\sigma_a$ 压到全局最小，直接生成显式无界开锥。
- **最大风险**：吹起极限下 $h_b(y)$ 中第 $a$ 个 prompt 的归一化因子 $\sigma_a(\varepsilon,y)$ 与第 $b$ 个 prompt 的 $\sigma_b(\varepsilon,y)$ 对 $y$ 的依赖形式不同（一个含 $\sqrt{\sum_{c\ne a}y_c^2}$，一个含 $y_b$），需仔细验证 $g_b(\lambda;\mu_b)$ 在整个 $(0,1)$ 上的单调性不发生折叠。即便在极少数偏置 $\mu$ 下发生折叠，正不变锥 $\mathcal{B}_a(\mu)$ 的证明也完全独立成立。
- **成功概率**：**90%**。

---

### 候选 3：从“一个池”到“开集 + 可判定族”（一般池的双曲-Sturm 充分条件与开球稳定性）

- **Statement 草案**：即 **M2（定理 13.25）+ M6（定理 13.26）** 的组合：给出一般 $|A|=3$ 池通过“(i) 边符号 $\Sigma_{ab}$ 判定角点流向 + (ii) 吹起横截一维多项式 Sturm 根计数判定 $y^\star$ 唯一与 $\Lambda(y^\star)>0$ + (iii) 内部有理上界多项式二维 Sturm/Positivstellensatz 证书排除内部平衡点”的可判定算法流程，并证明满足该判据的池在 $(R,\mu)$ 空间中构成开集。
- **证明骨架**：
  1. 证明吹起向量场在挖去源顶点的紧致流形 $\widetilde{\Delta}_2\setminus U_{\text{source}}$ 上关于 $(R,\mu)$ 是 $C^1$ 的；
  2. 将引理 13.A（$120^\circ$ 池的 Sturm 证书）抽象为一般泛函不等式：只要目标池的多项式余项界严格为正，根据紧集上多项式系数的连续性，该不等式在显式开球 $\mathcal{B}_{\eta_\star}(P_0)$ 内保持；
  3. 结合双曲平衡点隐函数定理，给出 $\Lambda(y^\star(P))$ 的实解析性。
- **最大风险**：审稿人会认为这本质上是“把 $120^\circ$ 池的证明套了一层常微分方程结构稳定性 / 隐函数定理”，虽然把“单点”变成了“开球 $\mathcal{B}_{\eta_\star}(P_0)$”，但因为 $\eta_\star$ 很小，若单独拿出来作为唯一主定理，仍会被批评为“围绕 $|A|=3$ 单个数值池的局部微扰”。
- **成功概率**：**95%**（数学上极易成功，但单靠它提档力度不够，必须作为 M6 配合候选 2 一起用）。

---

### 唯一首选结论：如果只能集中火力做透一条主会级定理，选哪条？

**毫不犹豫选【候选 2（即 M3：One-Hot 族任意 $|A|\ge 3$、一般 $(\mu,\sigma)$ 的完整相图与全局反学习开锥定理）】**，并辅以候选 3（M6）作为收尾。
**理由**：
1. **精准击碎审稿人 r8 的三大拒稿理由**：r8 拒稿的核心是“no general theorem, scope=3 actions”。候选 2 直接给出**任意动作数 $|A|\ge 3$**、**显式开集参数锥 $(\mu,\sigma)$**、**零计算机辅助的纯解析证明**，一举拔掉 `scope=3 actions` 和 `only specific pools` 两颗钉子。
2. **最大化复用已有最强资产**：定理 17.7（$\Phi$ 与 $\sigma$ 完全解耦）和定理 18.3′（正缩放对称性）是你手里威力最大、却还没被彻底榨干的武器——它们把“非线性轨迹分析”（只看 $\mu$）和“目标函数优劣排序”（用 $\sigma$ 任意扭转）正交分离开来。在 one-hot 族上做任意 $|A|$ 的全局定理，顺水推舟，确定性最高。

---

## D. 关于“天花板”的两条补救路径评估

### 路径 1：Tabular $\to$ 序列级 GRPO 的桥（把第 16 节从代数升级为动力学）

- **最少需要什么（可行弱版本）**：**不需要也不应该去做一般状态转移的 MDP**，只需要做 **M5 中的定理 16.4（深度为 $H$ 的自回归前缀树 Prefix-Tree Tabular Softmax 下的边缘流缩并与单瓶颈 $t^{-2}$ 坍缩提升定理）**。LLM 的每次生成就是一棵深度为 $H$、分叉度为 $V$ 的有向树（无状态环！），树上每个前缀节点 $u=y_{<h}$ 的条件分布 $\pi(\cdot\mid u)$ 就是一个局部的 $|A|=V$ tabular softmax。只需证明：(1) 树上的 Riemannian 度量张量精确分块对角化为各前缀节点度量的 $\pi(u)^2$ 加权和；(2) 任何单步 $|A|=V$ 的反学习池嵌入树中任意前缀节点 $u_0$ 后，成为完整 $H$ 步序列流的一个**精确不变流形**，且收敛渐近率精确修正为 $1-\pi(a_{\text{worst}}\mid u_0,t)\sim \frac{4}{\pi(u_0)^2\Lambda^2 t^2}$（直接给出一个全新的物理预言：**深层 token 的坍缩与停滞不仅继承 $t^{-2}$ 幂律，还会被前缀到达概率的平方 $\pi(u_0)^2$ 进一步指数级放大！**）。
- **是否有必要**：**极有必要**。这是纯理论工作在零算力、零代码前提下，堵住“你只是在算 3 臂赌博机，和 LLM 序列生成无关”之口的唯一合法桥梁。
- **代价**：**4 周纯纸笔/SymPy 推导**（见 M5），零外部依赖。
- **不做的话 TMLR 能不能过**：**TMLR 能过**（TMLR 只看声明与证明的诚实匹配度，只要你在 Scope 里承认只做 bandit 就能过），但**不做的话 AISTATS/COLT 必被批“与序列级 RLHF/GRPO 脱节”**。

### 路径 2：一个真实 LLM 上的验证实验

- **硬性前提声明**：遵守你的全局约束，**本文 26 周主计划中不包含真实 LLM 实验（不假设新算力与新代码）**。以下仅回答“如果审稿人追问，最小可行实验设计是什么”。
- **最小可行实验设计（MVE，可在单张消费级 GPU 甚至 CPU 上用 Qwen2.5-0.5B / GPT-2 124M 在 2 小时内跑完）**：
  - **验证的具体理论预言**：联合验证 **定理 18.3′（流对逐 prompt 正缩放对称，但奖励不对称）** 与 **定理 13.7（顶点邻域 $\Psi_a<0$ 导致更新方向与真实奖励梯度反向）**。
  - **实验构造**：构造一个仅含 $K=3$ 条固定算术/选择题 prompt $(q_1,q_2,q_3)$ 的微型数据集，限制输出词表为 3 个候选答案 token $\{A,B,C\}$（通过 logit mask 屏蔽其余 token）。
    - **环境 I（等尺度基准）**：奖励配置取 $120^\circ$ 池的逐 prompt 重缩放版本 $\tilde r_q = r_q / \sigma_q^{(0)}$，使期望奖励下 $e_0$ 为**最优**顶点；
    - **环境 II（反学习陷阱）**：保持每个 prompt 内部的奖励相对顺序和线性比例完全不变，仅对各 prompt 乘以定理 18.3′ 的正尺度因子 $c_q>0$，还原为本文的 $120^\circ$ 池（使 $e_0$ 变为**最差**顶点）。
  - **观测指标**：从同一个预训练 checkpoint 出发，用大 group size（如 $N=256$）运行标准 per-prompt std 归一化 GRPO，画出：(1) 环境 I 与环境 II 下 token 概率轨迹 $\pi_\theta(A\mid q)$ 的重合度（验证定理 18.3′：两条轨迹重合，但在环境 I 中奖励上升、环境 II 中奖励单调下降！）；(2) 记录 $\ln(1-\pi_0(t))$ 对 $\ln t$ 的斜率（验证 $-2$ 幂律斜率）；(3) 记录每步参数更新与无归一化真实策略梯度之间的余弦相似度（验证 $\pi_0\to 1$ 时余弦变负）。
- **是否有必要**：对 TMLR / COLT **非必要**；若未来改投 ICML / NeurIPS 则为**必要通行证**。
- **代价**：若未来要做，约需 3–5 天编码与单卡运行；在当前“只基于现有材料”约束下**不排入 26 周主线**（用现有精确 ODE 数值积分轨迹图即可充当理论数值示例）。
- **不做的话 TMLR 能不能过**：**100% 能过**。TMLR 官方审稿准则明确规定：纯理论论文无需为了迎合审稿人而添加装饰性实验，只要定理严密、没有过度声称（overclaiming）即可接收。

---

## E. 一页“如果一切顺利”的最终论文结构

- **标题**：
  *Exact Riemannian Dynamics of Group-Normalized Policy Optimization: Blow-Up Asymptotics, Anti-Learning Open Cones, and Sequence-Level Reduction*
- **摘要首三句**：
  1. Per-prompt standard-deviation normalization in Group Relative Policy Optimization (GRPO) alters the policy gradient flow from the classical replicator dynamics to a singular, scale-invariant vector field whose inner product with the true expected-reward gradient is governed by an indefinite quadratic form $Q(\mu,\sigma)$.
  2. By introducing a vertex blow-up desingularization valid for arbitrary action spaces $|A|$ and prompt counts $K$, we prove that near any attracting deterministic policy $e_a$, the prompt standard deviations vanish as $\Theta(\sqrt{\varepsilon})$, retarding convergence to an initial-condition-independent algebraic rate $1-\pi_a(t)\sim 4/(\Lambda^2 t^2)$ while causing the normalized update direction to become structurally blind to true reward optimality ($Q/\|\nabla J\|^2=\Theta(\varepsilon^{-1/2})$).
  3. Combining exact scale-invariance symmetries with projective blow-up phase-plane analysis, we establish unconditional global anti-learning theorems—both for open parameter cones in arbitrary-dimension $|A|\ge 3$ one-hot reward families and for open perturbation balls around cyclic multi-prompt pools—and lift these stagnation and anti-learning laws to depth-$H$ autoregressive sequence-level GRPO.
- **五个 Section 的标题与承载的定理编号**：
  - **Section 1: Exact Continuum Flow, Scale Symmetry, and the Indefinite Sign Law**
    - 承载：流方程推导（非 replicator 恒等式 $\pi^\top F=\langle\pi^2,\Phi\rangle$）、**定理 11**（符号二次型 $Q$、等尺度正性、$K=2$ 阈值、等角族闭式）、**定理 18.3′**（逐 prompt 正缩放是流的精确对称而非目标的对称）、第 12 节 & 18.1（有限样本方差分辨率 Remark）。
  - **Section 2: Vertex Blow-Up Desingularization and Structural Blindness at Deterministic Policies**
    - 承载：**定理 13.2 / 13.10**（任意 $|A|,K$ 的顶点吹起、$\sigma_q=\Theta(\sqrt\varepsilon)$、横截流方程）、**命题 13.16**（非退化边角点斜率 $h_b|_{e_b}=\kappa_G\Sigma_{ab}$ 与指数排斥）、**定理 13.7**（顶点邻域 $Q/\|\nabla J\|^2=\varepsilon^{-1/2}\Psi_a/G$ 发散律）、**定理 13.25 [M2]**（$\Psi_a\ge 0$ 与局部最优性的 Sturm 刻画）。
  - **Section 3: Global Phase Portraits, Trichotomy, and Unconditional $t^{-2}$ Anti-Learning in $|A|=3$**
    - 承载：**定理 13.5**（$|A|=2$ 完整 $\omega$-极限）、**定理 13.15′ + 13.15‴ [M4] + 13.17/13.18**（$|A|=3$ 极限集分类、退化边横截判据 $c(p)$、边界异宿环的排除与鞍值判据）、**命题 13.20 & 13.23**（三阶残余格闭式与 $K=3$ 真空）、**引理 13.A + 命题 13.21 + 定理 13.22 + 引理 13.24 [M1] + 定理 13.9′/13.9″**（$120^\circ$ 池无条件全局收敛与 $139.400/t^2$ 精确渐近率）、**定理 13.26 [M6]**（双曲-Sturm 开球结构稳定性）。
  - **Section 4: Arbitrary-Dimension $|A|\ge 3$ Global Anti-Learning Cones in the One-Hot Family**
    - 承载：**定理 17.7**（$\Phi$ 与 $\sigma$ 完全解耦）、**命题 17.3 & 定理 17.4**（对称情形 $\mu_a>\frac{1}{1+\sqrt{|A|-1}}$）、**定理 17.8 [M3]**（任意 $|A|\ge 3$、一般非对称 $(\mu,\sigma)$ 的正不变吸收锥 $\mathcal{B}_a(\mu)$、一维标量折合横截唯一性与无界反学习开锥 $\mathcal{K}_{\text{worst}}$）。
  - **Section 5: From Tabular Bandits to Depth-$H$ Autoregressive Sequence-Level GRPO**
    - 承载：第 16 节宏动作归约与非可积性 Remark、**定理 16.4 [M5]**（深度 $H$ 前缀树上的 Riemannian 分块度量、前缀到达概率平方减速因子 $\pi(u)^2$、单瓶颈 $t^{-2}$ 坍缩与反学习的序列级提升定理）。
- **“我们明确不声称什么（Scope and Non-Claims）”**：
  > **Scope and Explicit Non-Claims.** To ensure strict alignment between our mathematical proofs and practical RLHF systems, we explicitly delineate what this paper does *not* claim: (1) **Shared Prompt-Conditioned Softmax vs. Deep Feature Sharing:** In Sections 1–4, the policy $\pi\in\Delta_{|A|-1}$ is shared across prompts within a prompt pool (capturing prompt-invariant action biases or single-node prefix bottlenecks under prompt mixture), rather than a deep neural network with arbitrary cross-prompt representation entanglement. (2) **Exact Global Classification Beyond $|A|=3$ and Structured Families:** Complete global $\omega$-limit classification without interior periodic orbits is proven for $|A|\le 3$ (via projective Poincaré–Bendixson and Sturm certificates) and for arbitrary $|A|\ge 3$ within the one-hot family and local blow-up neighborhoods; for unstructured general reward matrices with $|A|\ge 4$, global interior dynamics away from vertices remain open. (3) **Infinite-Sample Continuum Limit Without Clipping or KL Regularization:** Our ODE tracks the exact infinite-group ($N\to\infty$), vanishing-step-size limit of pure per-prompt standard-deviation-normalized GRPO without PPO ratio clipping or reference-policy KL penalty; adding a KL penalty $\beta D_{\text{KL}}(\pi\|\pi_{\text{ref}})$ regularizes the boundary $\varepsilon\to 0$ and prevents total vertex collapse above a floor $\varepsilon_\star=\Theta(\beta^2)$.

---

## F. 置信度自评与最大风险点

- **各里程碑半年内完成置信度**：
  - **M1（(H-corner) 二维区间证书）**：**高（95%）**——定理 13.22 已给出边界精确值 $\frac{9}{40\sqrt{1-\varepsilon}}\ge 0.225>0$，且 $\varepsilon>0$ 使排斥更强，只剩纯机械的 Taylor 余项上界或二维有理区间网格细分。
  - **M2（$\Psi_a\ge 0$ 最优性刻画）**：**高（85%）**——$|A|=3$ 下是一维代数方程根与线性零点的 Sturm 比较；即便在混合符号下存在例外参数锥，也能直接写成充要代数判据，进退皆出定理。
  - **M3（One-Hot 族任意 $|A|\ge 3$ 全局反学习开锥）**：**高（90%）**——定理 17.7（$\Phi\perp\sigma$ 解耦）与定理 18.3′（缩放对称）已把最难的耦合拆开，对数比 $\ln(\pi_a/\pi_b)$ 在 $\mu_a$ 主导时的单调性对任意 $|A|$ 都是初等解析不等式。
  - **M4（$|A|=3$ Cycle Graph 支的排除或见证）**：**中（70%）**——$K=2$ 和 one-hot 族的无环性（100% 把握）可在 1 周内证完；但对一般 $K\ge 3$ Condorcet 循环池，吹起六边形上 6 个双曲鞍点的回归映射乘积计算涉及非平凡的渐近匹配。
  - **M5（深度 $H$ 自回归序列级动力学提升）**：**中高（80%）**——在前缀树独立 tabular 参数（Prefix-Tabular）设定下，Riemannian 度量分块对角化与单节点不变流形是精确成立的代数恒等式。
  - **M6（开球结构稳定性与全书总装）**：**高（90%）**——挖去源顶点排斥球后，紧致吹起流形上的 $C^1$ 微扰与双曲隐函数定理是动力系统标准工具。

- **最可能整体失败的那一环**：
  **M4 的后半部分（对一般 $K\ge 3$ 非对称池给出边界异宿环存在/不存在的充要代数判据）**，以及 **M3 中试图对任意 $|A|\ge 4$、完全任意的 $\mu\in\Delta_{|A|-1}^\circ$（不加主权重阈值条件）给出全部内部平衡点个数的无条件分类**。
  - **防崩盘预案**：在 M3 中，一旦发现 $|A|\ge 4$ 在次要权重接近简并时内部横截平衡点发生复杂分岔，**绝不恋战全单纯形分类**，立即锁死在显式开集 $\mu_1>\mu_\star(\mu_{-1})$（或 $\mu_1>1/2$）上交付定理 17.8——因为审稿人要的是“任意 $|A|$ 下存在显式开集发生反学习”，而不是要你解一般高次代数方程的全局根分布；在 M4 中，一旦一般 $K=3$ 池的回归映射积分遇到椭圆积分不可积障碍，立即交付“$K=2$ 与 one-hot 族严格无环二分定理 + $K=3$ 循环对称池的显式异宿环存在性/排斥性定理”，照样 100% 终结审稿人对“cycle graph 支既无见证又无排除”的批评。
