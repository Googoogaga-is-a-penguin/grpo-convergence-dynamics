# 审查报告：GRPO 归一化收敛性定理体系

审阅对象：`/home/ithea/projects/rl/grpo`（`report.md` §1–§10、`proof/01`–`10`）。口径：只判数学强度与贡献，不看写作/实验/图表。我独立重算了缺陷律、8.5b/8.5x 的常数、8.5i 的 $C(\pi,r_0)$ 与 8.5al 的 $\Theta(\Delta^2)$ 律，并另外构造了一个**原报告没有的更强反例**（见 §7）。

---

## 0. 结论性判断

**判定：现形态 reject（NeurIPS / ICML / ICLR / COLT 理论 track，任何一个）。置信度高的理由不是"结果错了"，而是"结果对了但太浅、太窄、且把最弱的一条放在了最前面"。**

一句话给作者：**这份材料是一个正确、诚实、但技术密度约等于"一章硕士论文"的引理库；它把一个三行的对称性观察展开成了 99 个编号结果，而唯一可能成为主定理的东西（漂移对 $\nabla J$ 的内积是一个不定二次型，因而反学习在开集上发生）还没有被写成定理。**

强弱排名（我的判断）：

| 排名 | 结果 | 强度 | 说明 |
|---|---|---|---|
| 1 | 光滑扰动的**定量退化律**：$J$-progress $=\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$（8.5al；配 8.5l、8.5aj） | 中 | 唯一"定理形状"的结果：把零测集反例变成连续退化律；但仍是一次直接计算 |
| 2 | sample-std 加法/二次平滑的**精确有限 $G$ 律 + 匹配常数** $C_G,C'_G$（8.5b/c/x/e/ae） | 中低 | 正确、确实没人写过；但它是二项和的有理函数积分 |
| 3 | $K\ge3$ 反学习 + 安全相图（8.5f/i） | 低中 | 有效但只是 $O(\delta)$ 量级的符号翻转，且只在精确镜像 + 小 $\delta$ 的双重退化角落 |
| — | 缺陷律/affine cancellation/方向平衡/非保守性/global-std 有限步 | 低 | 见 §1，全部可归约为 2–3 行 |

**发表定位**：当前 ≈ TMLR 短文 / workshop（且需大幅删减）。完成 §6 的 P0+P1 后可到主会 borderline；再加 P2 或 P3 才有 accept 的现实可能。COLT 基本无望（没有下界、没有一般性定理、证明不需要新想法）。

**顶会审稿人会写的那句话**（我几乎可以逐字预言）：

> "The paper contains a large number of correct but elementary algebraic identities about a two-prompt, two-action bandit with exactly mirrored rewards. The 'lower bounds' are not lower bounds over any algorithm class (they are defeated by rescaling the learning rate and, by the authors' own Theorem 4.1am, by tuning $\varepsilon$). The main convergence theorem is a textbook biased-SA bound. I could not identify a single proof that requires an idea beyond the score-function identity, $\mathbb{Z}_2$-equivariance, and a first-order Taylor expansion."

---

## 1. 核心定理的数学强度：逐条判定

我把全库归约为**四个引擎**，所有 99 个编号结果都是它们的实例化：

- **E1（baseline 恒等式）**：$\mathbb E[g_q\mid\theta]=(1-1/G)w_q\nabla J_q$（Thm 2.1/2.3）。教科书级（REINFORCE + baseline + 群组均值修正）。
- **E2（$\mathbb Z_2$/仿射等变）**：正仿射不变、负仿射变号。
- **E3（Taylor + 二项闭式）**：$\varphi^{(p)}(0)\ne0\Rightarrow$ drift $=\Theta(\delta^p)$。
- **E4（凸几何）**：$0\in\operatorname{conv}\{v_q\}$、Chebyshev 中心、Gordan/MGDA。

| 结果 | 实质 | 判定 |
|---|---|---|
| 3.3 缺陷律 $\mathbb E[g]=(1-1/G)(D/B)\nabla J$ | E1 + 镜像代数 $\nabla J_1=-c\nabla J_0,\ \sigma_1=c\sigma_0$，**三行** | trivial；是 E1 的直接改写，不是新机制 |
| 3.5 精确有限 $G$（耦合）$g=(\mu_0-\mu_1)s_X$ | $\sum_i(X_i-\bar X)(X_i-p)=Gs_X^2$ + 反射不变，**两行** | trivial（作者自己也承认 2607.00152 更强） |
| 3.5b / 8.5k affine cancellation | E2，**两行**：估计量对正仿射不变、对负仿射变号 | trivial 但正确；是"对称性 ⇒ 零漂移"的标准论证 |
| 3.9 非保守性 | 一行一般事实：$f\nabla J$ 是梯度场 $\Rightarrow f$ 在 $J$ 的水平集上为常数；再加一个 3-action 有理数计算 | 弱结果；**无动力学后果**（作者承认）；目前却是 README「一句话结论」的第一条 —— 优先级完全放反 |
| 4.1c/d/e、4.1u/w/aa/ae/ai/y | E3：一次 Taylor + 有理函数积分/二项和 | 计算正确；不含想法 |
| 4.1l（$\kappa(\alpha\sigma)=\kappa(\sigma)/\alpha\Rightarrow\sup|\kappa-1|=\infty$） | 齐次性一句话 | **同义反复** |
| 4.1m（$M$-scaling）、4.1p（常数从 3.204 收到 1.956）、4.1c'/4.1d' | 常数打磨 | 填充物，审稿人视为 "constant chasing" |
| 4.1n（hybrid）、4.1o（LOO）、4.1q（不平衡逃逸） | 标准技巧（凸组合 / 留一法 / 反号） | 均为已知套路 |
| 4.1r/s/u/w（$|A|=2$ 精确律、真/伪稳定点） | E1 + 一维线性方程 | 8.5w 基本是 5.1 在 $|A|=2$ 的重推 |
| 4.1v/z、4.1x/ab、4.1af/ao/ap、4.1ai/aj/al | E4；**且 8.5z/8.5ab 隐含要求 $K=|A|$**（见 §2） | 见下 |
| 4.1f/i（$K\ge3$ 反学习 + 相图） | 有限有理数计算 + 一个 $t\to\infty$ 极限 | 有效，但只有 $O(\delta)$ 量级 |
| 4.1aq/ar/as（批量共振） | 一元函数单峰性 + Laplacian 分解 $D^2=\sum_{i<j}w_{ij}(z_i-z_j)^2$ | **全库唯一一个有点意思的技巧**；但结论限于两尺度、且是代理量 $D(\delta)$ 而非目标 |
| 5.1/5.2、7.1、3.2、4.1k | E1 + 教科书 biased-SA（Karimi et al./TIC 型） | 标准结果重推 |
| 8.5x/8.5ae 的 $C_G,C'_G$ | 逐点双边界 + 积分 | 正确、可发表级别的"常数"，但不是定理 |

**对"新颖性"的定量判断**：检索范围内确实没有直接先验的只有三样——(i) 平滑 sample-std 的精确有限 $G$ 律，(ii) 两个精确常数 $C_G,C'_G$，(iii) 8.5f 的有理数反学习证书。三者都不是"新机制"，而是"没人愿意花时间算的常数/例子"。报告自己在 §9 表格里已经逐条承认了机制与算法的全部先例；这份坦诚值得肯定，但坦诚不能替代贡献。

**结论**：没有一条结果需要"真正的技巧"。最强的一条（8.5al）证明了 8 行；最"深"的一条（10.5 的 Laplacian 分解）是初等恒等式。这在 COLT 是 desk-reject 级别。

---

## 2. 假设是否过强：存在真实的 setting 天花板

狭窄有五层，且是**叠加**的：

1. **bandit（单状态、有限动作）**：唯一"到 MDP"的桥（4.1ak）假设逐状态 $r_1=-cr_0+\beta$，即两个 prompt 是**同一 MDP 的逐状态取反**。这不是"多 prompt"，这是"同一个任务的镜像"，比 bandit 更特设。所以"MDP 归约"这一条应删除，而不是加固。
2. **两个 prompt + 精确负仿射**：余维 $K-2$ 的等式约束。作者已经诚实地说这是薄集，但**整篇文章的叙事、标题、摘要、有限步预算全部建立在薄集上**。一个只在余维 $\ge K-2$ 的集合上成立的"结构性错误"命题，其科学价值取决于该集合是否是某个真实现象的极限——而这一点全文没有证明（8.5l 做了第一步，见 §5 P0）。
3. **population / 群组独立权重**：这是最被低估的问题。$1/\sigma_q$ 的 population 极限与 sample-std 算法在 $\sigma_q$ 小的时候**不是同一个估计量**：算法对退化群组置零 advantage，且 $w=1/(s+\delta)\le1/\delta$，而 population 权重 $1/\sigma_q$ 无界。我实测（见 §7 的例子）：population 给出 $\langle\nabla J,\mathbb E[g]\rangle=-0.29$，而 $G=10$ 的精确枚举只有 $-0.091$，**差 3 倍且收敛极慢**（$G=2,4,6,8,10$ 依次 $-0.053,-0.079,-0.086,-0.089,-0.091$）。符号一致（这是幸运的），但**一切"精确常数"结论都不能从 population 迁移到算法**。全文 60 个定理里约 45 个是 population 版本。
4. **$K=|A|$ 的隐藏假设**：8.5z 与 8.5ab 的构造依赖 $\sum_{q=1}^{K}u_q=\Pi\mathbf 1=0$，这**要求 prompt 数等于动作数**，且每个 prompt 给一个不同的 one-hot 奖励。摘要写"对标准 RLVR 的二值 one-hot reward 也存在显式零 drift 混合"——但在 RLVR 里 $|A|$ 是可能回复的个数（天文数字），$K=|A|$ 不可实现。同理，4.1x 的"minimax 最优性"整个只活在这个 $K=|A|$ 的 one-hot 族里。**这不是 caveat，这是 scope 与 claim 不符。**
5. **一维动力学**：所有"动力学"陈述都是 $p\in[0,1]$ 的标量 Euler 方程，或者"$dJ/dH$ 的符号"。没有一条多维 $\omega$-极限集结果。

**是否存在根本天花板？** 是。当前结果全部是关于**一步估计量的一阶矩**的陈述；在这个层面上，能问的问题已经问完了，剩下的都是实例化。要突破必须换层面：(a) 样本复杂度/信息论下界；(b) 真正的多状态 MDP + 有限样本；(c) 全局动力学极限集。三者都不在现有框架内。

---

## 3. 定理之间的独立性：不是"一个恒等式 + 推论"，而是"三个引擎 × 40 个实例"

**严重高估贡献的风险很高。** 具体重复（我核对的）：

- 8.5aj（几何–预算字典）**严格包含** 8.5u（$|A|=2$ 的 $W_+=W_-$）、8.5z（one-hot）、8.5at（正则单纯形）、8.5ao(ii)；这四者都是"$0\in\operatorname{conv}\{v_q\}$"的实例。
- 8.5ai（统一主定理）**包含** 4.1c/d/e/aa/w；8.5aa 包含 8.5c 的漂移部分。
- 8.5w(i) 与 8.5aj 同义（都是"存在 μ 使 $\sum\mu_q\psi_q$ 两侧相等"）；8.5w(ii) 是 5.1 在 $|A|=2$ 的重推。
- 4.1x ≡ 8.5ab ≡ 8.5at 的"二分"部分；4.1ao ≡ MGDA/Pareto 平稳性（作者自己在 §9 承认）；4.1ai ≡ Duchi–Namkoong 的 Chebyshev 中心；4.1ap ≡ Gordan。
- 4.1k、4.1m、4.1l、4.1p、4.1c'、4.1d' 是填充。
- 3.9 是"正标量重标度破坏梯度性"的一般事实的一个 3-action 实例。

**定量**：99 个编号结果（`08` 一个文件 60 个），§4.1 一节 40 余个标签；支撑它们的**独立技术**是 4 个初等引擎。审稿人会明确写："the paper's contribution is better measured by its three or four ideas than by its ninety-nine numbered statements."

---

## 4. 最强 1–3 条能否撑起一篇顶会理论论文

**不能。逐条给判：**

**(A) 8.5al 的匹配律（$\Delta^2$ 退化）+ 8.5l（距离控制）+ 8.5aj（$\delta_{\rm hull}$ 字典）。**
这是唯一有"定量退化"形态的结果：距负仿射族 $\Delta$ 时 $J$-progress $=\Theta(\Delta^2)$，而未归一化基线是 $\Theta(1)$，故慢 $\Theta(\Delta^{-2})$。**判定：borderline（作为一节；作为全文主线不足）。** 理由：(i) 证明是直接计算；(ii) 它仍然只测"到镜像族的距离"，不是一般 pool 的 condition number（作者手里有 $\delta_{\rm hull}$ 却没把两者接起来）；(iii) 它没有回答"大多数 pool 会怎样"——而这是审稿人第一个问题。

**(B) 8.5b/c/x/e/ae 的精确有限 $G$ 律与匹配常数。**
**判定：workshop accept / 主会 reject。** 它是正确的、可核验的、可引用的"常数"，但科学信息是"$\varepsilon$ 在 `std+eps` 里只给线性 drift"。这个信息的价值已经被 2601.23135 的实证（per-prompt 优于 global）抵消了一半。

**(C) 8.5f/i 的 $K\ge3$ 反学习与相图。**
**判定：reject（单独）。** 三个硬伤：(i) 量级 $O(\delta)$，即"从不动变成极慢地倒退"，而实际危害在 $O(1)$ 尺度（见 §7）；(ii) 只在精确镜像 + $\delta\le0.03$ 的双重退化角落；(iii) "均匀策略唯一安全"是关于 $C(\pi,r_0)$ 符号的计算，不构成算法结论。

**合起来**：三条的并集仍然缺"一个必须用新想法才能证明的陈述"。**A+B+C 的最强打包 ≈ 主会 borderline-reject，workshop accept。**

---

## 5. 缺口清单（按优先级；每条给 statement 草案 + 证明路线 + 难度）

### P0（最高优先级）把"符号律"写成定理，并升级为收敛/失败二分

**缺什么**：全库只有"精确零"，没有"何时为正、何时为负"的**一般判据**。而这个判据是一行：

$$
\frac{dJ}{dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,\sigma_r\,\langle v_q,v_r\rangle_\pi
=\Bigl(1-\frac1G\Bigr)\bigl\langle \nabla J,\ \mathbb E[g]\bigr\rangle_\pi ,
\qquad v_q=\frac{u_q}{\sigma_q},\ \|v_q\|_\pi=1 .
$$

它是 $\mu$ 的**不定二次型**（对称部分 $\tfrac12(\mathrm{diag}(\sigma)G+G\,\mathrm{diag}(\sigma))$，$G$ 为 PSD Gram）。这一条**严格包含** 3.3(7) 的 $\kappa<0$、8.5u 的 $W_+-W_-$、8.5f、8.5i、8.5aj 的 $\cos\phi<0$。

**为什么必要**：现在整篇文章说"只在余维薄集上精确为零"；但符号律说的是"**负 progress 在开锥上发生**"。前者是弱主张（薄集 ⇒ 可忽略），后者是强主张（开集 ⇒ 真实风险）。作者选了弱的那条，等于主动把论文的重要性砍掉一个量级。

**期望定理形式**：

> **Theorem (sign law & dichotomy).** $K$ 个 prompt、有限动作、共享 tabular softmax、population per-prompt std。
> (i) 若 $\sigma_q\equiv\sigma$，则 $dJ/dH=(1-1/G)\sigma\|\mathbb E[g]\|_\pi^2\ge0$，等号 $\iff\mathbb E[g]=0$（per-prompt = global，无病）。
> (ii) $K=2$：$dJ/dH<0\iff\langle v_1,v_2\rangle_\pi<-\dfrac{\mu_1^2\sigma_1+\mu_2^2\sigma_2}{\mu_1\mu_2(\sigma_1+\sigma_2)}$；故负性要求方向近对径（近镜像）。
> (iii) $K\ge3$：$\{(\mu,\text{pool}):dJ/dH<0,\ \nabla J\ne0\}$ 有非空内部；给出显式有理数实例（见 §7）。
> (iv) 若 $\inf_\theta Q_\theta(\mu)\ge c\|\nabla J\|_\pi^2$（$c>0$），则 ODE 按标准 softmax-PG 论证全局收敛到最优，速率 $O(1/(cH))$；若某点 $Q_\theta(\mu)<0$，则存在开邻域使 $\dot J<0$。

**证明路线**：(i)(ii)(iii) 一行代数（我已核）；(iv) 把 $\mathbb E[g]$ 当作"gradient-related"方向场，套 Mei–Xiao–Szepesvári / Agarwal et al. 的 tabular softmax 全局收敛框架——关键条件 $\langle\nabla J,F\rangle\ge c\|\nabla J\|^2$ 恰好就是 $Q\ge c\|\nabla J\|^2$。**不需要新机器，只需要把已有的两套标准工具接起来。**

**难度**：低—中（2–4 周）。**现实性**：高。这是把现材料变成"有主线论文"的最短路径。

---

### P1 把 $H=\sum\eta$ 换成真正的样本复杂度下界（当前"下界"不成立）

**缺什么**：$H=\sum_n\eta_n$ 不是算法代价。它被两件事同时击穿：(a) $\eta\mapsto\eta/\delta$ 一步抵消（作者自己在 4.1 的定位段落承认）；(b) 作者自己的 4.1am 证明 $\inf_\delta H(\delta)=O(1)$。因此「$H=\Omega(1/\delta)$」与「$H(\delta^\star)=O(1)$」这两条"定理"放在同一篇里，等于宣布前者不是算法类结论。**审稿人一定会拿这两条互相对照。**

**期望定理形式**：

> **Theorem (statistical resolution).** 在镜像族上，per-sample 更新 $g$ 满足 $\|\mathbb E[g]\|=\Theta(\delta^p)$ 而 $\mathrm{Var}(g)=\Theta(1)$。故任何仅使用 $N$ 个独立样本、对 drift 做无偏/渐近无偏估计的估计量，其**角度误差**满足 $\mathbb E[\angle(\hat g,\mathbb E[g])]=\Omega\bigl(1/(\delta^p\sqrt N)\bigr)$；要把它压到常数，必需且充分 $N=\Theta(\delta^{-2p})$。对正交扰动族对应 $\Theta(\Delta^{-4})$。**与 prompt 无关的常数尺度把指数降到 $0$。**

**为什么必要**：这是唯一能把"drift 小"变成真实成本的表述，而且是 RL 里真正的货币（样本数，不是步长和）。它同时给出"normalized vs constant scale"的**可证明分离**——目前全文没有一条真正的分离定理。

**证明路线**：Cramér–Rao / Le Cam 的均值估计下界（$\mathrm{Var}\ge\sigma^2/N$，相对误差 $\ge\sigma/(\mu\sqrt N)$）＋ 8.5b/8.5al 给出的 $\mu=\Theta(\delta^p)$、$\sigma=\Theta(1)$；上界用 global-std 的 drift $(1-1/G)\nabla J/s_{\rm glob}$ 与标准鞅集中。**注意**：这是 per-instance 估计下界，不是 pool 类上的 minimax 下界；若要做成 minimax，需在 P4 的框架里做，且要处理"pool 已知 ⇒ 可解析计算 $\nabla J$"的退化（RLVR 中 verifier 是黑箱，故 Monte Carlo 问题是实的——这一点要在文中明确写出来，否则下界会被"你可以直接算"反驳）。

**难度**：中。**现实性**：高（1–2 周可出可写的版本）。

---

### P2 一条真正的多状态结果（或彻底删除 MDP 主张）

**缺什么**：4.1ak 的"MDP 归约"要求逐状态 $r_1=-cr_0+\beta$，把两个 prompt 变成同一 MDP 的逐状态镜像。这不是多 prompt，是"任务的相反数"。应当**删除该主张**（保留会更伤），或替换为：

> **Theorem.** 有限 horizon、tabular softmax、$K$ 个 prompt 各自任意奖励（无镜像假设）。则 pooled drift $=\sum_q\mu_qw_q\nabla J_q$，其与 $\nabla J$ 的内积为 $\sum_{q,r}\mu_q\mu_r w_q\langle\nabla J_q,\nabla J_r\rangle$；给出 $\{0\in\operatorname{cone}\{\nabla J_q\}\}$ 的充要条件与 margin $\operatorname{dist}(0,\operatorname{conv})$ 的显式估计；并给出 $\varepsilon$-最优策略的样本复杂度 $O(\cdot)$（$G,|S|,|A|,H,1/\varepsilon$）。

**为什么必要**：这是唯一能回应"setting 太玩具"的直接办法。注意：**仅把上面的线性代数搬到 MDP 不增加深度**，必须带样本复杂度或 landscape 条件，否则只是把 bandit 换成多状态重写。

**证明路线**：per-prompt 分解（已有）＋ tabular softmax 的 policy gradient 定理（Agarwal et al. 2021 Thm 5.2 型）＋ 方差/集中。**难度**：高（1–2 个月）。**现实性**：中；若只做线性代数搬运则意义有限。

---

### P3 全局动力学：$\omega$-极限集与"收敛到最差动作"

**缺什么**：全库没有一条多维 $\omega$-极限集定理。而 §7 的反例显示：population ODE 会**单调地**把 $J$ 推到全局最小并收敛到最差动作。这需要一个边界/奇异性分析。

> **Theorem.** 在显式 3×3 实例上，$\dot\theta=\sum_q(\mu_q/\sigma_q)u_q$ 满足 $\frac{d}{dt}J(\pi_\theta(t))<0$ 对所有 $t$，且 $\pi_\theta(t)\to e_{a^\star}$，其中 $a^\star=\arg\min_a\bar r(a)$（$\bar r=\sum\mu_qr_q$）。更一般地，刻画 $\omega$-极限集 $\subseteq\{Q_\theta(\mu)=0\}\cup\partial\Delta$，并给出边界极限由 $\lim\sigma_q$ 的比值决定的判据。

**为什么必要**：这是"反学习"从"瞬时符号"升级为"算法收敛到错误答案"的唯一途径，也是唯一能在审稿人心里留下印象的陈述。

**证明路线**：replicator 型方程的单调性 + 边界 blow-up 分析（$\sigma_q\to0$ 时 $1/\sigma_q$ 的奇异结构）；可借助 Poincaré–Bendixson（$|A|=3$ 时投影到 2D）排除极限环。**难度**：中—高。**现实性**：中（可能只能对构造族证明，但那也够）。

---

### P4 minimax 的 prompt 采样：要么补下界，要么删除

现在的 4.1ab/4.1ac/4.1ai/4.1al 是"对一个 strawman 估计量类（样本均值）的上界"，且与优化目标无关。4.1ai 的"minimax 最优 = 零 drift 加权"在**优化**语义下是**反的**：minimax MSE 估计量在对称池上取 $m=0$，即"最优设计恰好是永不前进的设计"。这不是 GRPO 的胜利，而是"用梯度 MSE 当设计准则"的失败。**必须删掉"minimax 最优性"这个提法**，或改为：

> **Theorem.** 在 $\{v_q\}$ 正则单纯形池上，任意设计的 worst-case 优化 regret 满足 $\ge c\cdot N^{-1/2}$，且 $\sigma$-倾斜采样达到该阶；任何无偏设计在 $K\ge3$ 时不唯一（8.5ap）。

**难度**：中。**现实性**：中低（与主线关联弱）。

---

### P5 常数与有限 $G$ 的"可迁移性"

**缺什么**：如 §2.3 所述，population 常数不能迁移到 sample-std 算法。需要：

> **Theorem.** 对固定 $\delta$、$G$，给出 $\mathbb E[g]$ 与 population 值之比的显式区间（$\kappa_q\in[\kappa_{\min},\kappa_{\max}]$ 已有，但需要**一致**的 $C_D(\delta)$ 界）；并证明 $G\to\infty$ 时该比值 $\to1$ 的速率（我实测极慢，可能是 $1-O(1/\sqrt G)$ 甚至 $1-O(1/\log G)$，需要定论）。

**为什么必要**：否则"精确常数 $C_G$"只是一族玩具模型的性质。**难度**：低—中。**现实性**：高。

---

## 6. 哪些结果其实是弱结果 / 自我循环 / 同义反复，**不要再加工**

按"应立即停止投入"排序：

1. **3.9 非保守性**：一行一般事实（正标量重标度破坏梯度性）＋ 一个 3-action 计算；作者自认"没有动力学后果"、GradAlign 已有同类反例。它现在还是 README「一句话结论」的第一条——**这是全库最严重的优先级错误**。降为脚注或删除。
2. **4.1l（齐次性"下界"）**：$\kappa(\alpha\sigma)=\kappa(\sigma)/\alpha$ 直接推出 $\sup|\kappa-1|=\infty$。同义反复。
3. **4.1x / 8.5ab 的"minimax 最优性"**：不是 minimax（作者自己写"应理解为正性分类，而不是有限极大值"），且只在 $K=|A|$ one-hot 族；结论"常数权重 ⇒ 正 drift"对任何族都成立。**删。**
4. **4.1m（$M$-scaling）**：构造族内 $1/M$ 混合使 drift 减半 ⇒ 预算加倍。恒等式的重述。
5. **4.1ai/8.5am（Chebyshev 中心）**：经典统计结论的实例化；且其"最优"在优化语义下指向停滞。**删或彻底重写。**
6. **4.1ao/4.1ap/8.5as/8.5at**：MGDA/Gordan/Pareto 平稳性的重述（§9 表格自认）。合并为一条 remark。
7. **8.5w**：5.1 在 $|A|=2$ 的重推 + 一维线性方程有正解。
8. **4.1p / 4.1c' / 4.1d' / 4.1r / 4.1s**：常数打磨与参数化换算（3.204→1.956，$O(\log(1/\beta))$ 因子）。审稿人视为 filling。
9. **4.1ar / 4.1as（批量共振的补救）**：作者自己用 10.1/10.2 否证了一般版，再在"冲突平衡池 + 两尺度"上救回 $\gamma=1/2$。这是典型的"越补越窄"，收益已为负。**停。**
10. **5.2 / 7.1 / 4.1k**：教科书 biased-SA。作为附录可以，作为"主定理"不行。

**内部表述错误（必须改，不是风格问题）**：

- **"$K=2$ 是无条件正向的主结果"**（§11 结论、8.5f'）与 3.3(7)、8.5u **直接矛盾**：$|A|=2$ 且 $1<\mu_0/\mu_1<c$ 时 $\kappa<0$，$J$ 下降。正确表述是"在平衡镜像 + 平滑下 $|A|=2$ 无条件正向；一般 $|A|=2$ pool 的符号是 $(\mu_0-\mu_1)(\mu_0\sigma_0-\mu_1\sigma_1)$，可为负"。
- **"标准 RLVR 的二值 one-hot reward"**：8.5z/8.5ab 需要 $K=|A|$。必须改写为"$K=|A|$ 的 one-hot 族"，否则是 claim 与 theorem 不符。
- **"$H=\Omega(1/\delta)$" 与 "$\inf_\delta H=O(1)$"**：前者不是算法类下界。必须统一为"drift 标度律 + 最优 $\delta$"，或按 P1 改造。

---

## 7. 附：我独立算出的一个更强反例（建议作为新主定理的种子）

这是本次审查最有建设性的一条。**原报告的"$K\ge3$ 反学习"只抓到了 $O(\delta)$ 的影子；真正的反学习是 $O(1)$ 的、开集的、不需要镜像的。**

**构造**（3 动作、3 prompt、$\theta=0$ 即 $\pi$ 均匀）：

- 取 $\pi$-范数单位方向 $v_1,v_2,v_3$ 两两夹角 $120^\circ$（$\langle v_q,v_r\rangle_\pi=-1/2$），
- $r_1=3v_1,\ r_2=3v_2,\ r_3=30v_3$（即 $\sigma=(1,1,10)$），
- $\mu=(0.5,0.3,0.2)$，population per-prompt std $w_q=1/\sigma_q$。

具体取 $b_1=(1,-1,0)/\sqrt{2/3}$、$b_2=(1,1,-2)/\sqrt2$，则
$$
r_1=(3.674,-3.674,0),\quad r_2=(0,3.674,-3.674),\quad r_3=(-36.74,0,36.74).
$$

**计算结果**（解析式 + 精确枚举 + Monte Carlo 三方一致）：

$$
\nabla J=(-1.837,-0.245,2.082),\qquad \mathbb E[g]=(0.367,-0.245,-0.123),
$$
$$
\bigl\langle\nabla J,\mathbb E[g]\bigr\rangle_\pi=-0.29<0,\qquad \cos=-0.68 .
$$

即**期望更新与真实梯度成 $133^\circ$**。没有任何镜像结构、没有平滑、没有 $K=|A|$ 要求。

**动力学**（population ODE $\dot\theta=\mathbb E[g]$）：$J$ 从 $0$ **单调下降**（模拟中每一步都下降）到 $-4.34$ 并继续，$\pi\to(1,0,0)$，而池内最优动作是 2（$J_{\max}=+6.246$），动作 0 是最差（$J_{\min}=-5.511$）。**算法单调地把目标推向全局最小。**

**有限 $G$ 稳健性**：$\pi$ 均匀时我的精确枚举是精确的（每个 $G$-元组等概率）：$\langle\nabla J,\mathbb E[g]\rangle_\pi=-0.0526\ (G{=}2),\ -0.0793\ (G{=}4),\ -0.0862\ (G{=}6),\ -0.0908\ (G{=}10)$，**符号全程为负**；$\delta=10^{-2}$ 平滑下仍为负。Monte Carlo 与枚举吻合到三位（$-0.05250$ vs $-0.0526$）。

**含义**：(a) 反学习不是刀锋，是开集；(b) 它需要**尺度异质性 + $K\ge3$**（$\sigma$ 全相等时 $Q=\sigma\|\mathbb E[g]\|^2\ge0$，$K=2$ 时需要近对径）；(c) 它给出 P0/P3 的具体靶子。**建议把这条写成全文 Theorem 1，把镜像对降为 $|A|=2$ 的退化特例。** 我未改动任何项目文件，脚本在 `/tmp/opencode/`（`k3_open.py`、`clean_enum.py`、`mc_confirm.py`），可直接复核。

---

## 8. 如果只做三件事

1. **删**：把 §6 列出的 10 类结果从正文移除（预计 130KB → 25KB），尤其是 3.9、4.1l、4.1ai、4.1x。
2. **写** P0 的符号律 + 二分定理，用 §7 的例子作 Theorem 2；把"精确抵消"降为 Corollary。
3. **写** P1 的统计可分辨性下界，替换所有 "$H=\Omega(1/\delta)$" 的措辞。

做完这三件，论文会从"99 条正确但琐碎的引理"变成"一条符号律 + 一个最坏情形收敛定理 + 一条真实成本下界"。那是一个**主会 borderline、workshop 稳过**的东西；也仍然不是 COLT，但至少不再是自我循环。
