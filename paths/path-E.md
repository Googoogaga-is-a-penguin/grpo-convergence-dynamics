# Path E：GRPO 收敛性的文献与 gap 分析

> 路径 E 产出。目录：本文件为 annotated bibliography + gap analysis；
> 逐字定理摘录见 [`path-E/quotes.md`](path-E/quotes.md)，书目表见 [`path-E/sources.tsv`](path-E/sources.tsv)，
> 检索式与命中数见 [`path-E/queries.md`](path-E/queries.md)，PDF/文本在 `path-E/papers/`（28 篇）。
> 核验标记：`[V]` = 原文 PDF 逐字核过；`[S]` = 二手核验（见 quotes.md 约定）。

---

## 摘要（10 行）

1. **在本次检索覆盖范围内（arXiv 全库关键词检索 32 条 + 8 条 websearch，见 `queries.md`），没有论文证明过 GRPO 的 a.s. 收敛**，也没有论文刻画过它的极限集。三条定向式 `abs:"GRPO" AND abs:"almost sure"` / `abs:"GRPO" AND abs:"global convergence"` / `abs:"GRPO" AND abs:"stochastic approximation"` 均为 **0 命中**；`all:"GRPO" AND all:"convergence"` 的 40 条已人工筛过。**这是「未找到」，不是「不存在」的证明**。
2. 已有 GRPO 理论全部是**非消失偏差下的有限时间稳定点界**：TIC-GRPO 的 $O(\cdot/\sqrt N)+O(T^2\log|V|/|G|)$（Thm 4.1）在 $G$ 固定时随 $N\to\infty$ 不趋于零；GMC-GRPO（Thm 1）同构；U-statistic 只在**PL 条件**下给 suboptimality 率。
3. 唯一"全局最优"声明（SeeUPO, Thm 2）依赖精确近端更新 + 精确 advantage + multi-turn bandit，不涉及 clip / 有限样本 / std，与我们的设定不同构。
4. **std normalization 的关键前驱被普遍忽略**：Davis & Recht (2510.13651) 与 U-statistic 论文 p.35 证明二元奖励下 population 极限是 $\nabla\,\mathbb E[2\arcsin\sqrt{V}]$，即**单调变换后的目标**，不是 $\nabla J$ 的标量倍。
5. 因此 `CONTEXT.md` §1 中"除 std = 正标量预条件 + $O(1/G)$ 偏差"这一表述**需要修正**：$1/\sigma(x)$ 是 prompt 依赖的，不是标量；只有在 stop-grad + population std 下才退化为预条件（2601.23135 Eq.5 正是这样假设的）。
6. 进一步，Vojnovic & Yun (2502.18548) Eq.(11) 给出 GRPO 稳定策略的 KKT 刻画 $\pi_\theta=g\big((P_G-\mathbb E P_G)/\beta\big)\pi_{ref}$；把 $P_G$ 乘 $1/\sigma$ **等价于把 $\beta$ 换成 $\beta\sigma$**，即 KL 正则下 std normalization **改变不动点**（$\beta=0$ 时才不改变 argmax）。
7. **per-response length normalization 从未被写成目标函数**：U-statistic 论文明确 "We leave these gaps for future research"；TIC 只把它当方差项 $\sigma_{\theta_{n,0}}$；2607.23364 只处理长度**权重**且不含 std，其 P1 是"对 $J=\mathbb E[R]$ 无偏"。
8. 我们补一条恒等式（§9.6，待 path-A 严格化）：无 std 时 $\mathbb E[\hat g_{GRPO}]=\frac{G-1}{G}\nabla_\theta\mathbb E\big[\frac{R(\tau)-\mu_R}{T(\tau)}\big]$，偏差是 **$O(1)$ 而非 $O(1/G)$**，方向为 $-\mu_R\nabla\mathbb E[1/T]$；Dr. GRPO 的"unbiased"版本对应 $\nabla\mathbb E[R]$。二者各自对自己的目标无偏——**这不是估计偏差问题，是目标选择问题**。
9. **"tabular softmax 下稳定点即全局最优"不是新结果**：它是 Bhandari & Russo (1906.01786) Thm 1 的特例，且该文条件比 tabular softmax 弱得多。我们的新意必须落在"带 bias 的 SA 极限集仍与该稳定点集重合"这一步。
10. 撞车风险：中低。最近的是 TIC-GRPO（同问题、不同结论类型）与 2610.10273（同期 PPO 闭环分析）；真正的正面冲突点只有 #9——若审稿人知道 Bhandari–Russo，全局收敛那一步必须重新定位。

---

## 0. 记号对照

本文件沿用 `CONTEXT.md` 的记号：$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[f(\tau)]$，群组 $G$，$\bar f$，$s$，$\hat A_i=(f_i-\bar f)/s$，$\rho_i=\pi_\theta(\tau_i)/\pi_{\theta_{old}}(\tau_i)$，$c_i(\theta)$ 为 clipping 的导数系数，$g=\frac1G\sum_i\hat A_ic_iS_i-\beta\nabla R$。

为对齐文献，额外记：
- $\mu_R=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$（期望奖励）；
- $T(\tau)=|o|$（response 长度，随机变量）；
- $V^{\pi_\theta}(x)=\mathbb E[R|x]$（二元奖励下的成功率）；
- $\sigma(x)=\sqrt{\mathrm{Var}(R|x)}$（population 组内标准差）。

---

## 1. GRPO 的算法事实（必须先钉死，后面所有讨论都依赖它）

**1.1 目标函数**（2402.03300 Eq.3, p.13）`[V]`

$$
J_{GRPO}(\theta)=\mathbb E\Big[\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big(\rho_{i,t}\hat A_{i,t},\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big)-\beta\,\mathbb D_{KL}\Big\}\Big]
$$

**三个归一化叠在一起，位置各不相同**，这是全部混乱的源头：

| 归一化 | 位置 | 数学形式 | 影响 |
|---|---|---|---|
| 群平均 baseline | 外层 $\frac1G\sum_i$ | $f_i-\bar f$ | 合法 baseline，但**含 $-\frac1G f_i$ 自相关** |
| per-response 长度 | **群平均之内** | $\frac{1}{\lvert o_i\rvert}\sum_t$ | 改变被优化的目标（§9.6） |
| 组内 std | advantage 内部、**prompt 级** | $\div\,s$，$s$ 与 $i$ 无关 | prompt 依赖重加权，非标量 |

> 最容易写错的一点：$s$ **只依赖 prompt 与整个群组，不依赖 $i$**。因此在**给定群组**的条件下 $1/s$ 是常数；但对群组取期望时它与 $f_i$ 相关。

**1.2 advantage 的确切形式**（2402.03300 §4.1.2, p.14）`[V]`

> "these rewards are normalized by subtracting the group average and dividing by the group standard deviation … $\hat A_{i,t}=\tilde r_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)}$"

推论：$\hat A_{i,t}$ **与 $t$ 无关**（token-uniform）。原论文未指定 $\mathrm{std}$ 是有偏还是无偏，也未加 $\delta$ 平滑。参考实现（DeepSeekMath/veRL）用 `std(unbiased=True)` 或 `+1e-4`，论文本身**没有** $\delta$。

**1.3 KL**（Eq.4, p.14）`[V]`：Schulman 的 $k_3$ 估计器 $\frac{\pi_{ref}}{\pi_\theta}-\log\frac{\pi_{ref}}{\pi_\theta}-1$，"guaranteed to be positive"；单样本非负但**有偏**，期望才是 KL。

**1.4 梯度形式**（Eq.20–21, p.29–30）`[V]`，$\pi_{\theta_{old}}=\pi_\theta$ 的简化下：

$$
\nabla_\theta J_{GRPO}=\mathbb E\Big[\frac1G\sum_i\frac{1}{|o_i|}\sum_t\big(\hat A_{i,t}+\beta(\tfrac{\pi_{ref}}{\pi_\theta}-1)\big)\nabla_\theta\log\pi_\theta\Big]
$$

**Eq.19–21 里没有 clip**（因为假定 $\pi_{\theta_{old}}=\pi_\theta$）。原论文**从未**给出 clip 生效时的目标函数性质，也没有单调改进定理。任何"GRPO 目标满足 TRPO 式单调改进"的说法都需要自己补证明。

**1.5 迭代结构**（Algorithm 1）：外层 $M$ 步，每步刷新 $\pi_{\theta_{old}}\leftarrow\pi_\theta$、采 $G$ 条、内层 $\mu$ 步（典型 $\mu\in[4,10]$）。即 `CONTEXT.md` 的 $K=\mu$。**注意 TIC-GRPO 的 $K$ 就是这里的 $\mu$**，读它的界时不要混淆。

---

## 2. 已有 GRPO 理论（逐篇）

### 2.1 TIC-GRPO — 2508.02833v7（首个收敛率）

- **模型**：token-level MDP，$\mathcal S_T^{(n)}$ 为第 $n$ 轮采到的轨迹集；$K$ 步内层更新；Lipschitz score。
- **假设**：**显式假设只有一条** — Assumption 4.1，$\nabla\log P_\theta$ 关于 $\theta$ 是 $L$-Lipschitz（另隐含 $J$ 下有界，由有界 reward 保证）。明确**不**假设 score 有界（"we do not impose boundedness of the score function itself"）。这是它最干净的地方。
- **主要定理**：Thm 4.1（GRPO）`[V]`

  $$
  \frac1N\sum_{n}\sum_k\mathbb E\|\nabla J(\theta_{n,k})\|^2\le O\!\Big(\frac{T^{7/2}\log|V|}{\sqrt N}\cdot\frac1N\sum_n M_n^2\sigma^2_{\theta_{n,0}}\Big)+O\!\Big(\frac{T^2\log|V|}{|G|}\Big)
  $$

  其中 $M_n=\max_{s_T}1/P_{\theta_{n,0}}(s_T|s_0)$，$\sigma^2_{\theta_{n,0}}=\mathrm{Var}(|s_T|)$。Thm 4.2（GRPO2 = up-only clip + 统一 $1/T$）去掉 $M_n,\sigma_\theta$ 得 $T^{5/2}$；Thm 4.3（TIC-GRPO，trajectory-level ratio）得 $O(T\log|V|/\sqrt N)+O(T\log|V|/|G|)$。
- **clipping**：只通过 $M_n$ 出现（"conventional clipping only truncates one side … leaving the other side uncontrolled"）。**没有**把 clip 建模为有偏算子。
- **std**：**完全没有**。$\hat A_i$ 就是群内均值 version，没有除 $s$。
- **length**：只作为 $\sigma_{\theta_{n,0}}^2$ 出现，作者自称"additional fixed error"，但**没有给出其函数形式或方向**。
- **全局收敛**：无。极限集：无。a.s.：无。
- **与我们的差异**：三条都不同。(i) 它给的是 $\mathbb E\|\nabla J\|^2$ 的**非消失**上界，我们给 a.s. 极限集 + 极限点满足 $\|\nabla J\|\le B/\kappa_{\min}$；(ii) 它没有 std，我们有 std 的显式 $O(1/G)$ 偏差 $b(\theta)$；(iii) 它把长度当方差，我们把它当目标变形。
- **一句话**：**同问题、不同结论类型**。它是"有限时间上界"，我们是"极限行为"。

### 2.2 U-statistic — 2603.01162v3

- **模型**：把整条 response 折叠成单步 bandit $(X,Y,Z)$，$B$ 个 prompt × $G$ 个输出；主分析用 **leave-one-out** baseline $\bar Z^{(b,-g)}$（Eq.4）。
- **假设**：Thm 2 只需 Assumption 1（$Z$ 有界）`[V]`；Thm 7/8 额外要 $L$-smooth、**PL 条件**（Assumption 4）、步长条件、紧支撑。
- **主要定理**：Thm 2 `[V]`

  $$
  \mathrm{MSE}(\hat g_{GRPO}(x;\theta))=\frac{\mathrm{trace}[\Sigma_{oracle}(x;\theta)]}{G}+O\!\Big(\frac{\mathbb E\|\nabla\log\pi\|^2}{G^2}\Big)
  $$

  Cor 4（oracle 性质）、Cor 5（在 "baseline 只依赖 $x$" 的类中 MSE 最优）、Lemma 6 + Thm 7（suboptimality 的 group-size 标度律）、Thm 8（相合性 + 渐近分布）。
- **clipping**：主分析**没有**。App. A 的 Lemma 11 / Thm 12 才把 token-level ratio、KL、std 加进来，且明确说"not exactly a U-statistic"（$s$ 使 kernel 依赖数据）。
- **std**：**只在这一步被处理**，且结论比文献通行的说法强得多 `[V]`：
  > "when $Z$ is binary, … the ground-truth gradient … is precisely the derivative of $\tilde J(\theta)=\mathbb E[2\arcsin\sqrt{V^{\pi_\theta}(X)}]-\kappa\mathrm{KL}$"
  > "the policy parameter does not directly maximize the value function but rather an arcsin transformation of it."
- **length**：**明确不做** `[V]`："the original GRPO uses length normalization, which further divides each advantage function by the length of $Y^{(g)}$ … **We leave these gaps for future research.**"
- **全局收敛**：无（PL 不是全局 landscape 的证明，是假设）。
- **与我们的差异**：它是 MSE/统计效率视角（$G\to\infty$，$N$ 也 $\to\infty$），没有 SA 迭代；我们的核心是 $G$ **固定**时的偏差如何影响 SA 的极限集。它的 arcsin 结果对我们**既是前驱也是威胁**（见 §9.5）。

### 2.3 GMC-GRPO — 2610.01896v1

- **模型**：异步/stale rollout，delay $\tau_n$；固定最大长度 $T$ 的统一 $1/T$ 归一化；trajectory-level importance weight $w_n\rho_n$，约束 $\frac1G\sum_iw\rho\le1+\epsilon$。
- **假设**：Assumption 1（token-level Lipschitz score）、2（token-level coverage $\pi\ge1/C$）、3（异步采样正则性，含延迟的四阶矩 $\bar\tau^4$）。
- **主要定理**：Thm 1 `[V]`

  $$
  \frac1N\sum_n\mathbb E\|\nabla J(\theta_n)\|^2=O\Big(\frac1{\eta N}+(1+\epsilon)\eta+\frac{(1+\epsilon)^3}{\log^2(1+2\epsilon)}\eta^4\bar\tau^4\Big)
  $$

  取 $\eta^\star$ 得 $O\big((1+\epsilon)^{1/2}N^{-1/2}+(\cdots/N^4)^{1/5}\big)$。
- **clipping**：核心。Prop 1 给出类内统一二阶矩界；Remark 1 明确指出 `[V]`
  > "the vanilla GRPO … **is not in this class**, because for negative advantages, it retains the gradient of tokens with arbitrarily large ratios, so that its second moment scales as $O(C^2)$"
- **std**：无。**length**：统一 $1/T$（固定最大长度），**不是** per-response，因此它绕开了长度偏差。
- **全局收敛**：无。
- **与我们的差异**：它是**同步性/延迟**问题，我们是**归一化偏差**问题。它的 $O(1/\eta N)$ 项随 $N$ 消失、只留下 $\eta$ 与 $\eta^4\bar\tau^4$（可调至零），因此**在 $\tau=0,\eta\to0$ 时它其实是趋于零的** —— 这一点比 TIC 强。但它仍然没有 a.s. 结论（$\sum\eta_n=\infty,\sum\eta_n^2<\infty$ 的框架不是它的框架）。
- **价值**：它给了我们一个"权重类 + 统一二阶矩"的模板，可以直接用来界定我们 $c_i(\theta)$ 的贡献。

### 2.4 Policy Gradient Foundations — 2606.29238v1

- **模型**：REINFORCE + 群均值 baseline，output-only reward，$\gamma=1$。Eq.(15) **没有** $1/|o_i|$。
- **主要定理**：Thm 3.1（uniform token-level credit）`[V]`、Thm 4.1（$\sum_i\hat A_i=0$ ⇒ 梯度矩阵有效秩 $\approx2$）。
- **贡献**：干净地把 GRPO 推成 PG + baseline，并指出 intra-rollout credit 完全缺失。
- **不处理**：clip、std、length、任何收敛性、SA。
- **与我们的差异**：它是**结构性/代数性**结果（rank、credit），我们是分析性结果。其 Thm 3.1 可以直接用来支持我们"$S_i$ 是整条轨迹的 score"这一建模选择（它与 per-token 分解等价，但当 advantage 与 $t$ 无关时，$\sum_t$ 可以整体提出）。
- **注意**：因为它省掉了 $1/|o_i|$，它的 Eq.(15) 对应的是 $\nabla\mathbb E[R]$，不是 $\nabla\mathbb E[R/T]$，**不能直接拿来当 GRPO 的定义**。

### 2.5 Impossibility — 2607.23364v1

- **模型**：$\hat g_f=\frac1G\sum_if(L_i)\tilde A_iS_i$，$f:\mathbb N\to\mathbb R_+$ **只依赖长度**，$\tilde A_i=R_i-\frac1G\sum_jR_j$（**无 std**）。
- **假设**：Assumption 2（固定长度可实现性：存在策略使长度 a.s. 恒为 $L$）、Assumption 3（尺度泛函 $\rho$ 一次正齐次）。
- **主要定理**：Thm 6 `[V]`（原文引用见 quotes.md §2.5）。论证核心：P1 迫使 $\mathbb E[\hat g_f]=f(L_0)\frac{G-1}{G}\nabla J(\pi^{(L_0)})=c\nabla J$ ⇒ $f\equiv$ 常；P2 迫使 $f$ 非常。矛盾。
- **作用域（作者自己划的）**：只排除"仅依赖长度的权重"；不排除 token 位置/上下文/score 几何相关的权重；不声称 $1/L$ 最优。
- **不处理**：std、clip、收敛性、$G$ 有限时的统计性质。
- **与我们的差异**：它是 **no-go**，我们是 **positive + no-go 的边界**。它的 P1 定义是"对 $J=\mathbb E[R]$ 无偏"，这个定义本身就把"优化了另一个目标"判成 bias；而 §9.6 表明更自然的读法是"GRPO 换了个目标"。**这是最值得在论文里正面回应的文献。**

### 2.6 Group-Relative REINFORCE is secretly off-policy — 2509.24203v2 (ICLR 2026)

- **模型**：从 KL-正则 surrogate（Eq.3）出发，其最优解满足 Eq.(4) 的 Gibbs 形式；对该 surrogate 走一步梯度即得 group-relative REINFORCE ⇒ "原生 off-policy"。
- **定理**：**无编号定理**（构造性推导）。ICLR 评审明确质疑："this objective normally does not hold in reality since the policy only takes gradient descent for each sample and won't achieve at the optimal point"（`literature/or2.json`, Reviewer 5sDW）。
- **不处理**：收敛性、clip、std、length。
- **价值**：给我们一个**替代建模**：把 GRPO 看成"对 Gibbs 目标的一步近端更新"，其不动点正是 Vojnovic–Yun Eq.(11) 的 $\pi_\theta=g(\cdot)\pi_{ref}$。这条线可以做"极限点 = KKT 点"的对照，但**不能**替代 SA 分析（评审的批评是对的）。

### 2.7 Why GRPO Needs Normalization — 2601.23135v2

- **模型**：log-linear softmax 策略 $\pi_\theta(o_j|q_i)\propto e^{x_{i,j}^\top\theta}$，二元奖励，**population** std 且 **stop-grad**。
- **假设**：Assumption 1（唯一正确答案）、2（Bernoulli 方差有界）、3（**正交表示** $X_iX_j^\top=0$，$i\ne j$）。
- **主要定理**：Eq.(5) `[V]`

  $$
  \nabla J^i_{GRPO}(\theta)=\frac{\mathbb E_o[r\nabla\ln\pi_\theta]}{\sqrt{V[\pi_\theta(i)]}}=\frac{\nabla J_i(\theta)}{\sqrt{V[\pi_\theta(i)]}}
  $$

  Lemma 3.1：$\|\nabla^2J_i\|\le4X_{\max}^2V[\pi_\theta(i)]$（方差 = 局部曲率）；Thm 3.1/3.2：min-iterate rate 比值 $\bar C(T)=\frac52\frac1T\sum_t\mu_{1,t}$。
- **关键局限（必须点明）**：Eq.(5) 成立**只因为** (i) std 被 `sg` 掉，(ii) std 是 population 的。**有限 $G$ 的经验 std 不满足任何这类恒等式**；本文完全没有 $O(1/G)$ 项，也没有 clip/old-policy mismatch。
- **Assumption 3 是本领域最 ad hoc 的假设**（$X_iX_j^\top=0$ 对所有 prompt 对），作者自己说依据是"empirically … nearly orthogonal"。
- **与我们的差异**：它是 **preconditioning/加速**故事，我们是 **bias/极限**故事。互补而非重叠。但它给了我们现成的 Lemma 3.1（曲率 ∝ 方差），可以用来解释 $\kappa(\theta)$ 的取值。

### 2.8 Hidden Objective Biases — 2601.05002v1

- **模型**：统一 GRPO-style surrogate（10 个变体为特例）。
- **主要结果**（全是 Proposition，无收敛定理）：
  - Prop 1 `[V]`：共享前缀 $y_{1:|k|}$ 的梯度被 $W_{agg}=\sum_{i\in\tilde G}\omega_iA_i$ 调制，$\omega_i=\alpha_is_i(\theta)$。若 $\omega_i\propto1/|o_i|$，短且正的答案对前缀贡献被放大 ⇒ 长度 bias。
  - Prop 4 `[V]`：$\sum_iA_i=0$ 时 $J_{GRPO\text{-}L}$ 是 performance 的 **inconsistent proxy**。
  - Prop 7：AdamW 动量可使更新**越过 clip 边界**。
- **意义**：Prop 7 直接说明"clip ⇒ 目标可积/单调"在实践层面不成立 —— 我们若声称"clip 最终不激活"，必须明确是在**无动量、$\eta\to0$** 的理想化下。
- **不处理**：收敛性、极限集。

### 2.9 其它必须知道的三篇

- **Davis & Recht 2510.13651** `[V]`（note，无定理）：二元奖励下所有主流 LLM-RL 算法都是对"正确率单调变换"的 SGA；GRPO 的变换是 $\arcsin\sqrt{\cdot}$。**这是 std 分析的真正源头**，被 2603.01162 引用但很少被其它 GRPO 理论论文提及。
- **Vojnovic & Yun 2502.18548** `[V]`（note）：Eq.(11) 的 KKT 刻画 `[V]`

  $$
  \Big(1-\frac{P_G(o)-\mathbb E_{o'\sim\pi_\theta}P_G(o')}{\beta}\Big)\pi_\theta(o|q)=\pi_{ref}(o|q)
  $$

  即 $\pi_\theta=g\big((P_G-\mathbb E P_G)/\beta\big)\pi_{ref}$，$g(x)=1/(1-x)$；明确"we ignore the clipping function"。**这是"std 改变不动点"的最精确证据**。
- **Mroueh 2503.06639v4** `[V]`：每步最优策略闭式解（Thm 1）、成功率递推不动点（Thm 2–3）、局部 Banach 收敛（Thm 6）。**纯确定性/population，无采样噪声、无 clip**。可作为"population 版本的收敛"对照，但它不是 SA。

---

## 3. PPO / clipping 理论

### 3.1 PPO 原文 — 1707.06347v2

Eq.(7) `[V]`：$L^{CLIP}=\hat{\mathbb E}_t[\min(r_t\hat A_t,\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)]$。

原文只说它是 unclipped surrogate 的 **pessimistic lower bound**，**没有**：(i) 说它是 $\eta$ 的下界；(ii) 任何单调改进定理；(iii) 任何收敛性。PPO 论文本身把 clip 定位为"stabilizing trick"，不是理论构造。**把 PPO/GRPO 的 clip 当 trust region 是后人的解读，不是原文。**

### 3.2 TRPO — 1502.05477v5

Thm 1 `[V]`：$\eta(\pi_{new})\ge L_{\pi_{old}}(\pi_{new})-\frac{4\epsilon\gamma}{(1-\gamma)^2}\alpha^2$，$\alpha=D_{TV}^{\max}$。Eq.(9)：$\eta(\tilde\pi)\ge L_\pi(\tilde\pi)-C\,D_{KL}^{\max}$。单调性由 **KL minorization（MM 算法）** 给出。

> **对本项目最重要的对比**：TRPO 的单调性来自 KL 惩罚的 minorize–maximize 结构，**不是**来自 ratio clipping。clip 只是 KL 约束的廉价近似，且**不带任何保证**。所以"GRPO 的 clip 让目标单调"这句话在两个层面都错：GRPO 的 clip 不是 KL，而且 GRPO 的 $\frac1G\sum_i\frac{1}{|o_i|}\sum_t$ 结构使得 $L$ 与 $J$ 之间连 performance difference lemma 的标准形式都对不上（长度权重破坏了 $d^{\pi}$ 的加权）。

### 3.3 Implementation Matters — 2005.12729

`[V]` "much of the observed improvement in reward brought by PPO may come from seemingly small modifications to the core algorithm which we call code-level optimizations"。

> 用途：当我们说"clip 在 $\eta\to0$ 时不激活"，需要预先回应"实践里真正起作用的可能根本不是 clip"。这是一条**限定作用域**的引用，不是反例。

### 3.4 Non-Asymptotic Global Convergence of PPO-Clip — 2512.16565v2（最相关的 PPO 理论）

- **设定**：**确定性** actor-only PPO，softmax 参数化，$f$-散度正则，general RL（非 bandit）。
- **假设**：3.1（$\pi_{ref}$ 每个 entry 有正下界）、3.2（explorative start，$u$ 严格正）、3.8（$f$ 的结构条件）。
- **关键引理**：Lemma 3.13（non-uniform Łojasiewicz）`[V]`

  $$
  \|\nabla\tilde V^{\pi_\theta}_\lambda(u)\|^2\ \ge\ 2\lambda c_mc_{\min}\min_{a,s}\pi_\theta(a|s)\big\|d^{\pi^*_\rho}/d^{\pi_\theta_u}\big\|_\infty^{-1}\big(\tilde V^{\pi^*}_\lambda-\tilde V^{\pi_\theta}_\lambda\big)^2
  $$

- **主要定理**：Thm 4.3（前向 KL 的稳定点率）、Thm 4.4（前向 KL 全局线性收敛）、Thm 4.7（反向 KL 从任意有限 softmax 初值全局线性收敛）。
- **clipping**：**在目标里保留**，但因为是确定性梯度上升 + softmax，clip 的作用被 absorption 进非均匀光滑性。
- **std / length / group baseline**：全无。
- **与我们的差异（关键）**：Łojasiewicz 常数 $\propto\lambda$。$\lambda\to0$ 时界退化。这**正好**与 Li et al. 2021 的指数下界一致：**没有正则化就没有多项式速率的全局收敛**。所以：
  > 我们的 tabular 全局收敛定理**必须**带正则化（KL），否则会被 2512.16565 的 $\lambda$-依赖 + 2102.11270 的指数下界夹死。
  这是一个必须在写作时处理的硬约束，`CONTEXT.md` §5 的"tabular softmax 下稳定点即全局最优"目前**没有** KL 项，需要补。

### 3.5 PPO-Clip Attains Global Optimality — 2312.12065v2

- **设定**：tabular（entropic mirror descent ascent, EMDA）+ 神经（two-step：EMDA 求目标策略 → 回归拟合）。
- **假设**：Assumption 2（每个 state-action 对被无限访问，a.s.）、3（每轮内 state 互异）。**这是强化学习里最强的探索假设之一**。
- **定理**：Thm 1 `[V]` "Under PPO-Clip, $V^{(t)}(s)\to V^{\pi^*}(s)$ as $t\to\infty$, $\forall s$, **with probability one**"；Thm 2 神经版 $O(1/\sqrt T)$。
- **要点**：clip 范围只影响**前常数**（"the clipping range affects only the pre-constant of the convergence rate"）。
- **与我们的差异**：它的 a.s. 来自"无限访问 + EMDA 精确近端"，不是来自 SA；没有群组 baseline，没有长度，没有 std。**但它是"PPO 类算法 a.s. 全局收敛"的既有声明**，我们若声称"首次给出 a.s. 全局收敛"会被它挡住 —— 必须限定到 GRPO 的**群组归一化**结构。

### 3.6 Closed-Loop PPO — 2610.10273v1（同期最危险的一篇）

- **设定**：actor–critic，学到的 critic，clip 保留，finite-batch reuse，同步 + 异步。
- **假设**：1–6：$J$ 有界 $L_J$-smooth；条件方差有界；$|A|\le A_{\max}$；critic 可学；value Lipschitz；**KL trust-region control**（每轮内层更新受 KL 约束）。
- **定理**：Thm 3.1（Eq.3.1–3.2）`[V]`

  $$
  \frac1T\sum_{t<T}\mathbb E\|\nabla J(\theta_t)\|^2\le\frac{A_0+4F+4aU+4ad\sigma_a^2}{1-\rho},\quad F=\underbrace{\cdots}_{\text{finite-batch}}+\underbrace{\cdots}_{\text{drift}}+\underbrace{\cdots}_{\text{clipping}}
  $$

  两步时间尺度给 $O(T^{-2/5})$。
- **与我们的差异**：它是 **PPO + critic**，我们是 **GRPO + group baseline**；它是 stationarity + critic tracking，我们是极限集 + （tabular 下）全局。
- **撞车风险**：中。它是 2026-10 的预印本，与我们的"clip 偏差分解"思路重叠度最高。必须在写作时明确区分：**我们的 clip 偏差是 $O(\eta_n)$ 且在 $\eta_n\to0$ 时消失**（因为 on-policy 刷新 + 步长趋零），**它的 clip 偏差是 $O(1)$ 地板**（因为每轮 $K$ 步内层更新、behavior policy 固定）。这两个结论不矛盾，但表述上必须分清"内层 $K$ 步"与"外层步长"。

### 3.7 其它

- **2202.00079**（You May Not Need Ratio Clipping, Sun et al. 2022）`[V]` —— **比我原先预期的更重要**，两条可直接用。

  (a) **Thm 5.1 给出 ratio-deviation 版的 CPI 界**，把 TRPO/CPI 里的 KL 换成**期望绝对 ratio 偏差**：

$$
J(\tilde\pi)-J(\pi)\ \ge\ \frac{1}{1-\gamma}\mathbb E_{(s,a)\sim d^\pi}\Big[\frac{\tilde\pi(a|s)}{\pi(a|s)}A^\pi(s,a)\Big]-C\cdot\mathbb E_{(s,a)\sim d^\pi}\Big[\Big|\frac{\tilde\pi(a|s)}{\pi(a|s)}-1\Big|\Big],\qquad C=\frac{\xi\gamma}{1-\gamma}
$$

  它与我们的 $\rho_i$ 直接同构，是"用 ratio 而非 KL 做信任域"的现成工具，比 KL 版更贴合 GRPO 的实际算子。

  (b) **反例性观察**：原文明确 "the ratios could become unbounded via ratio clipping"，并给出 Mujoco 上 ratio 跑出 $[0.5,2.0]$ 的实测曲线。
  → **clip 并不保证 ratio 有界**，所以 N5（"clip 何时不激活"）不能靠"clip 把 ratio 关在 $[1-\epsilon,1+\epsilon]$"来证，只能靠"$\eta_n\to0$ 使单步更新幅度本身变小"。这是一条重要的论证路径修正，建议直接写进 path-B 的引理假设里。
- 检索到但**未深入**：2110.13799（neural PPO-Clip 全局最优，同 2312.12065 作者线）、2205.10047（off-policyness 度量）、2601.03895（All-Quadrant Bounded Clipping GRPO）、2609.39634（PPO 的 dropped correction）。

---

## 4. 策略梯度全局收敛

| 文献 | 设定 | 关键定理 | 对本项目的作用 |
|---|---|---|---|
| **Sutton et al. 2000** | 一般 MDP | Thm 1（policy gradient theorem）`[V]` | 一切推导的起点；它是 $\nabla J=\mathbb E[\sum_t\nabla\log\pi\,Q]$，**没有** baseline、没有长度权重 |
| **Kakade & Langford 2002** | 一般 MDP | performance difference lemma + CPI 下界 `[S]` | TRPO Thm 1 的来源；我们若要证"$g$ 是某个 $\tilde J$ 的梯度"，需要 PDL 的变体 |
| **Mei et al. 2020** | tabular softmax | Thm 2（任意初值，非均匀，依赖 $\min_t\pi_t(a^*)$）、Thm 3（均匀初值，$(\pi^*-\pi_t)^\top r\le5K^2/t$）`[V]` | tabular 全局收敛的**速率**基准。注意 Thm 2 的常数依赖 $\pi_t(a^*)$ 可以任意小 —— 这正是"全局收敛但速率不可多项式"的缺口 |
| **Agarwal et al. 2021** | tabular / 线性 / 一般 | Thm 4.1（simplex PGA）、Thm 5.1（softmax 全局，需 $\mu>0$ 严格正）、Thm 5.3（NPG 全局）`[V]` | 提供"严格正 $\mu$ + 小步长 ⇒ 全局"的标准模板。§4.3 的下界说明分布 mismatch 系数不可去 |
| **Bhandari & Russo 2024**（Operations Research 72(5):1906–1927） | 一般闭策略类 | Thm 1：$\theta$ 是稳定点 $\iff$ $\ell(\pi_\theta)=\ell(\pi^*)$；Thm 2：梯度支配 `[V]` | **最重要的一条**：我们的"tabular 稳定点 ⇒ 全局"是它的特例。见 §9.5 R1 |
| **Li et al. 2021** | tabular softmax | Thm 1：存在 MDP 需 $\ge\frac{c_1}{\eta}\lvert S\rvert^{c_2/(1-\gamma)}$ 步才到 0.07 次优 `[V]` | **硬约束**：全局收敛可以成立但**没有多项式速率**。任何"GRPO 全局收敛 + 多项式速率"必须依赖额外结构 |

**综合判断**：
1. "softmax PG 全局收敛"是 2020 年就有的（Mei Thm 3、Agarwal Thm 5.1）。
2. "稳定点即全局"在 2019/2024 年就被做到**远比 tabular 一般**的程度（Bhandari–Russo Thm 1）。
3. 但"**带 $O(1/G)$ 偏差的随机逼近的极限点仍然落在该稳定点集里**"——这一句**没有人写过**，因为它需要同时控制 bias 与 SA 极限集。这**才是**我们的位置。
4. 速率必须诚实：$O(1/\sqrt N+B^2)$ 的 $B$ 依赖、或者带 KL 的 Łojasiewicz 线性收敛。不要声称"多项式速率下的全局收敛"而不加正则化。

---

## 5. 随机逼近 / 非凸优化（工具层）

### 5.1 三个必引的定理

- **Borkar Thm 2.1** `[V]`：$x_{n+1}=x_n+a(n)[h(x_n)+M_{n+1}]$ a.s. 收敛到 $\dot x=h(x)$ 的**连通内部链传递不变集**。
  → 这是我们"$\theta_n$ 收敛到稳定点集的某个连通分支"的直接引用。注意它的结论是**集合**而非点，这正是评审会问"是否收敛到单个点"时我们需要的诚实回答。
- **Bottou et al. Thm 4.8 / 4.9 / 4.10** `[V]`：
  - 固定步长：$\mathbb E[\frac1K\sum\|\nabla F\|^2]\le\frac{\bar\alpha LM}{\mu}+\frac{2(F(w_1)-F_{inf})}{K\mu\bar\alpha}$，$K\to\infty$ 后趋于 $\frac{\bar\alpha LM}{\mu}$ — **常数步长残差** $\frac{\bar\alpha LM}{\mu}$ 正是我们"$B>0$ ⇒ $\|\nabla J\|\le B/\kappa_{\min}$"的连续对应物。
  - 递减步长：$\liminf\mathbb E\|\nabla F\|^2=0$ 及 $\mathbb E\sum\alpha_k\|\nabla F\|^2<\infty$。
- **Robbins–Siegmund** `[S]`：几乎超鞅引理，$\mathbb E[X_{n+1}|\mathcal F_n]\le(1+\beta_n)X_n+Y_n-Z_n$，$\sum\beta_n<\infty$ ⇒ $X_n$ a.s. 收敛。这是证 $\sum\eta_n^2$ 项可控的标准工具。

### 5.2 两个需要注意的细节

- **Robbins–Monro 1951 Thm 1 的收敛模式是 in probability，不是 a.s.** `[S]`。a.s. 强化是 Blum (1954)。写"由 Robbins–Monro 定理 a.s. 收敛"是**错的**，评审会抓。
- **Ghadimi–Lan Thm 2.1** `[V]` 的界是 $\frac1L\mathbb E\|\nabla f(x_R)\|^2\le\frac{D_f^2+\sigma^2\sum\gamma_k^2}{\sum(2\gamma_k-L\gamma_k^2)}$，随机化输出 $R$。这是"min-iterate / random iterate"型结论，与我们 $\frac1N\sum\mathbb E\|\nabla J\|^2$ 的形式对齐，可直接引用。
- **Kushner–Yin 2003**：只作旁证，**不引具体定理号**（见 sources.tsv 的 `partial` 标记）。

### 5.3 一个必须自己搭的桥

上述所有工具都假设**无偏**或**偏差可控且 $\to0$**。我们的偏差有两类，性质完全不同：

| 偏差源 | 量级 | 是否随 $n\to\infty$ 消失 | 需要的工具 |
|---|---|---|---|
| std normalization | $O(1/G)$ | **不消失**（$G$ 固定） | 带**常数偏差**的 SA：Borkar 的框架要求 $h$ 连续且 ODE 有良好极限集；常数偏差使 ODE 变成 $\dot\theta=\kappa\nabla J+b$，极限集是 $\lVert\nabla J\rVert\le B/\kappa_{\min}$ 的邻域 |
| clipping（内层 $K$ 步） | $O(\eta_n)$ 或 $O(K\eta_n)$ | 消失 | 标准 SA（偏差可求和） |
| old-policy mismatch | $O(\eta_n)$ | 消失 | 同上 |
| length normalization | **$O(1)$**（见 §9.6） | **不消失** | 改变目标函数，不是"偏差" |

> 表格第 1 行与第 4 行的区别是本文档最重要的技术判断之一：**$O(1/G)$ 是"同一目标的偏差"，$O(1)$ 是"不同目标"**。把二者混为"bias"会让定理无法陈述（因为前者可以给 $\|\nabla J(\theta^*)\|\le B/\kappa_{\min}$，后者只能给"收敛到 $\tilde J$ 的稳定点"）。

---

## 6. Baseline / 方差缩减

- **Greensmith et al. 2004 Thm 10** `[V]`：

  $$
  \sigma_S^2(b_S)-\sigma_S^2(b_S^*)=\mathbb E_\pi\Big[\big(\tfrac{\nabla p_{ij}}{p_{ij}}\big)^2\big(b_S(i)-b_S^*(i)\big)^2\Big]
  $$

  即"任意 state-dependent baseline 无偏；偏离最优只付二次方差代价"。
- **RLOO / Ahmadian et al. 2024** `[V]`：$\frac1k\sum_i[R_i-\frac1{k-1}\sum_{j\ne i}R_j]\nabla\log\pi$。
- **GRPO 与 LOO 的代数关系**（本节自行推导，1 行）：

  $$
  \frac1G\sum_{i=1}^G(f_i-\bar f)S_i=\frac{G-1}{G}\cdot\frac1G\sum_{i=1}^G\big(f_i-\bar f^{(-i)}\big)S_i,\qquad \bar f^{(-i)}=\frac1{G-1}\sum_{j\ne i}f_j
  $$

  → GRPO 的群均值 baseline $\equiv$ RLOO 的 LOO baseline，**只差标量 $\frac{G-1}{G}$**。这解释了为什么 U-statistic 论文可以直接用 LOO 形式（Eq.4）而不失一般性，也解释了 $\frac{G-1}{G}$ 这个"看似是 bias 其实是缩放"的因子。
- **重要限定**：上述恒等式要求 $S_i$ **不带 $1/|o_i|$ 权重**。一旦加权，$E[S_i/|o_i|]\ne0$，baseline 的合法性失效（见 §9.6）。**这是我目前没在文献里找到的观察。**

---

## 7. 长度 / credit 偏差

### 7.1 Dr. GRPO — 2503.20783v2（COLM 2025）

`[V]` 原文命名两个 bias（§3.1, p.5）：
- **response-level length bias**：除以 $|o_i|$ ⇒ 正 advantage 时短答案更新更大 ⇒ 偏好简洁的正确回答；负 advantage 时长答案惩罚更轻 ⇒ 偏好冗长的错误回答。
- **question-level difficulty bias**：除以组内 $\mathrm{std}$ ⇒ 低方差（过易/过难）的 prompt 权重更高。

`[V]` 还指出 **trl / verl 用 per-batch 长度归一化，OpenRLHF 用 per-response**（Table 2），即"长度 bias 在开源 PPO 实现里普遍存在"。

> **本文档的判断**：Dr. GRPO 的描述（"更短的正确答案获得更大更新"）是**现象级**的正确，但它的因果归因（"$1/|o_i|$ 造成 bias"）在数学上不完整。§9.6 表明：$1/|o_i|$ 不是"加了个 bias"，而是"把目标从 $\mathbb E[R]$ 换成了 $\mathbb E[(R-\mu_R)/T]$"，而且**同时**让群均值 baseline 失效。这两个效应方向相反、量级不同（$O(1)$ vs $O(1)$），必须分开算。

### 7.2 DAPO — 2503.14476v2

`[V]` Eq.(12) 的 token-level loss：分母是 $\sum_{i=1}^G|o_i|$，**随机变量**。

$$
\implies J_{DAPO}=\mathbb E\Big[\frac{1}{\sum_i|o_i|}\sum_i\sum_t\min(\cdots)\Big]
$$

这不是任何固定目标的样本均值（自归一化估计量），因此**本身有 $O(1/\sqrt{G\cdot\text{token}})$ 的估计偏差**，且其"目标"随 batch 组成变化。DAPO 论文只做经验论证，未给理论。

`[V]` §2.2："GRPO computes the objective at the sample-level … first calculates the mean loss within each generated sequence, before averaging the loss of different samples" —— 这是对 §1.1 结构的正确描述，可直接引用。

### 7.3 token-level credit

- **2606.29238 Thm 3.1** `[V]`：output-only reward + $\gamma=1$ ⇒ 全 token 同一 advantage，"GRPO provides inter-rollout credit … but no intra-rollout credit"。
- **2605.21467 (DelTA)**：discriminator view，PG 更新方向是 token-gradient 向量的线性判别器。
- **2509.21154 Thm 1** `[V]`：GRPO(ORM) $\equiv$ PRM-aware objective with a Monte-Carlo PRM；但其 $L_{GRPO}$ 用 $\frac{1}{\sum_i\mathrm{len}(y^{(i)})}$（DAPO 式），**不是**原版 $1/|o_i|$。引用时必须注明，否则会被认为引错。

### 7.4 小结：长度问题的四种处理方式

| 处理 | 代表 | 结论 | 是否给目标函数 |
|---|---|---|---|
| 经验描述 | Dr. GRPO | 长度 bias 存在 | 否 |
| 方差项 | TIC-GRPO ($\sigma^2_{\theta}$) | 不消失的固定误差 | 否 |
| no-go | 2607.23364 Thm 6 | 长度权重不可能既无偏又长度中性 | 隐含（P1 定义为对 $J$ 无偏） |
| 统一 $1/T$ 规避 | GMC-GRPO | 绕开问题 | 是（$\mathbb E[R]/T$ 常数因子） |

**没有人给出"per-response $1/|o_i|$ 到底优化了什么"的显式答案。** 这是 §9.6 的位置。

---

## 8. 2025–2026 "GRPO converges" 的检索结论（覆盖范围见 queries.md）

检索式与命中数见 `queries.md` §2。**局限先说清楚**：arXiv 摘要检索对措辞敏感（同一结论可能写成 "limiting behavior"、"asymptotic"、"ODE"），所以下表是「检索到什么」，不是「存在什么」的判定。结论按可信度分三级：

**已确认存在（4 篇做收敛率）**

| 文献 | 结论类型 | 偏差是否随 $N\to\infty$ 消失 |
|---|---|---|
| TIC-GRPO 2508.02833 Thm 4.1 | $\frac1N\sum\mathbb E\lVert\nabla J\rVert^2$ 上界 | **否**（固定 $G$ 时留 $O(T^2\log\lvert V\rvert/\lvert G\rvert)$） |
| GMC-GRPO 2610.01896 Thm 1 | 同上 + 延迟项 | 是（$\eta\to0,\tau=0$ 时），但无 a.s. |
| U-stat 2603.01162 Thm 7 | suboptimality，需 **PL** | 是（$N\to\infty$，$G$ 固定，PL 下） |
| 2601.23135 Thm 3.2 | min-iterate rate，**population std** | 是（但设定里没有有限 $G$ 的 std） |

**已确认不存在**

- a.s. 收敛（任何 GRPO 变体）：0 篇。
- 极限集刻画：0 篇。
- 全局收敛：0 篇（SeeUPO 2602.06554 是不同设定，见下）。
- "clip 最终不激活"的形式化条件：0 篇。

**需要澄清的两篇（避免误判为撞车）**

- **SeeUPO 2602.06554**：声称 "REINFORCE with GRAE can converge to the globally optimal under undiscounted conditions"。但 Thm 2 的前提是 (i) multi-turn contextual bandit（无状态转移），(ii) HAML 的**精确近端**更新 $\arg\max_{\pi^t\in U(\hat\pi^t_k)}$，(iii) "Suppose the advantage function is **accurately estimated**"。它没有 clip、没有有限样本、没有 std、没有长度。**不是 SA，不构成本项目的先验。**
- **2608.15359 "A-GRPO"**：一条 websearch 摘要让人误以为它用 ODE 方法证了 GRPO 收敛。下载核对后：它只在相关工作里引用了 Borkar 的书（ref [34]），本文定理是 advantage separation（Thm 1）与对偶变量有界（Thm 2）。**假阳性，排除。**

---

## 9. Gap analysis

### 9.1 已有工作证明了什么（按强度排序）

| # | 命题 | 最强出处 | 条件 |
|---|---|---|---|
| P1 | 群均值/LOO baseline 的 PG 估计量无偏（up to $\frac{G-1}{G}$） | Greensmith Thm 10 + RLOO + U-stat Cor 5 | 无 std、无长度权重、无 clip、on-policy |
| P2 | 含 std 时，二元奖励下 population 梯度 = $\nabla\mathbb E[2\arcsin\sqrt V]$ | Davis–Recht；U-stat p.35 | 二元奖励、$G\to\infty$、无长度、无 clip |
| P3 | 含 std 且 $\beta>0$ 时，稳定策略满足 $\pi_\theta=g\big((P_G-\mathbb E P_G)/\beta\big)\pi_{ref}$ | Vojnovic–Yun Eq.(11) | 忽略 clip；population |
| P4 | 有限 $G$ 的 MSE $=\mathrm{tr}\Sigma_{oracle}/G+O(1/G^2)$ | U-stat Thm 2 / Prop 3 | 无 std、无长度、无 clip |
| P5 | 非消失偏差下的有限时间稳定点界 | TIC Thm 4.1；GMC Thm 1 | Lipschitz score（+coverage/delay） |
| P6 | PL 条件下 suboptimality 收敛率 | U-stat Lemma 6 + Thm 7 | **PL**（额外 landscape 假设） |
| P7 | 稳定点 ⇒ 全局最优（一般闭策略类） | Bhandari–Russo Thm 1 | closure + 单步 PI 目标无次优稳定点 |
| P8 | softmax PG / NPG 全局收敛速率 | Mei Thm 3；Agarwal Thm 5.1, 5.3 | $\mu>0$ 严格正、小步长 |
| P9 | 确定性 PPO-Clip 全局线性收敛 | 2512.16565 Thm 4.4, 4.7 | softmax + explorative start + **$\lambda>0$** |
| P10 | tabular PPO-Clip a.s. 全局收敛 | 2312.12065 Thm 1 | 无限访问 + EMDA |
| P11 | 仅依赖长度的权重不可能既无偏又长度中性 | 2607.23364 Thm 6 | 固定长度可实现；无 std |

### 9.2 没有证明什么（我们的六个入口）

**N1 — GRPO 递归的 a.s. 收敛与极限集。**
连"无 std、无 clip、on-policy、tabular"这个最简单情形都没人写。TIC/GMC 给的是 $\mathbb E\|\nabla J\|^2$ 的非消失上界；U-stat 给的是 MSE，不是迭代的极限。**Borkar Thm 2.1 从未被套到"每次采样是一个 $G$-元群组"的 SA 上**——而这一步不平凡，因为单步噪声 $\xi_n$ 的方差依赖 $G$，且 $\hat A_i$ 内部有 $-\frac1G f_i$ 的自相关。

**N2 — $O(1/G)$ 的 std 偏差是否移动极限集。**
TIC 把偏差当"误差项"塞进上界，从未问"极限点满足什么方程"。P2/P3 只回答 population（$G=\infty$）。**有限 $G$ 与 $N\to\infty$ 同时存在时，极限集是什么，是空白。**

**N3 — per-response 长度归一化究竟优化什么。**
U-stat 明确 "leave these gaps for future research"；TIC 只当方差项；2607.23364 只处理 $f(L)$ 且不含 std。**没有一篇写出显式目标。** 见 §9.6。

**N4 — 偏差是否会在 tabular softmax 下制造"伪稳定点"。**
P7 说"无偏时稳定点即全局"。带 $O(1/G)$ 偏差后，$\nabla J(\theta^*)=0$ 变成 $\kappa\nabla J(\theta^*)+b(\theta^*)=0$。**这一步会不会产生次优的稳定点？** 直觉上会（只要 $b$ 在某个次优点的方向恰好抵消 $\kappa\nabla J$）。这是一个**可以被反例钉死**的问题，也是本项目最有可能做出"正面定理 + 反例"双面结果的地方。
> 这也是唯一能绕开 P7 的路线：不去争"稳定点 ⇒ 全局"，而是问"**偏差下的稳定点集** 与 $\arg\max J$ 的关系"。

**N5 — clip 何时不激活。**
没有任何论文给出"在 on-policy 刷新 + $\eta_n\to0$ 下，clip 在有限步后必然不激活"的严格条件。TIC 只说"conventional clipping only truncates one side"；GMC 说 vanilla GRPO 的二阶矩是 $O(C^2)$；2601.05002 Prop 7 说动量会让它永远激活。**这是一个可证但没人证的引理**，且它对我们的主定理是必需的（否则 $c_i(\theta)$ 的指示函数让目标不可微）。

**N6 — std 与 length 的乘积。**
两者都在同一个系数 $\frac{\hat A_i}{|o_i|}$ 里。文献要么分析 std（2601.23135、U-stat），要么分析 length（Dr. GRPO、2607.23364），**没有一篇分析 $\frac{1}{s\,|o_i|}$ 的联合效应**。而 $s$ 本身就是 $|o_i|$ 的函数（奖励与长度相关！），所以这是一个真正的交互项，不是两个独立偏差的叠加。

### 9.3 我们的定理在哪里是新的（逐条对照）

| 我们的主张 | 最近的已有工作 | 新在哪里 | 风险 |
|---|---|---|---|
| 精确恒等式 $\mathbb E[\frac1G\sum_i(f_i-\bar f)S_i]=(1-\frac1G)\nabla J$ | Greensmith Thm 10；U-stat Lemma 1 | 只差"写出 $1-\frac1G$ 的显式形式" | **低**（几乎是 folklore） |
| $\mathbb E[\hat g]=\kappa(\theta)\nabla J+b(\theta)$，$\lVert b\rVert\le C/G$，**一般有界 $f$（非二元）** | U-stat p.35 只给二元 + $G\to\infty$ | 非二元、有限 $G$、显式常数 | 中（U-stat 可能跟进） |
| a.s. 收敛 + 极限集（Borkar Thm 2.1） | 无 | **完全空白** | 低 |
| $\lVert\nabla J(\theta^*)\rVert\le B/\kappa_{\min}$，有限时间 $O(1/\sqrt N+B^2)$ | Bottou Thm 4.8 是连续对应物 | 把它套到 group-sampling SA 上 | 低（但审稿人会说"这是标准 SA 的直接应用"，需强调 $G$-依赖） |
| tabular softmax：**偏差下的稳定点集** 刻画（含阈值与反例） | Bhandari–Russo Thm 1（无偏版） | **反例方向是新的**；"稳定点⇒全局"本身**不新** | **高**（见 §9.5 R1） |
| 长度：显式目标 $\mathbb E[(f-\mu_R)/T]$ 与稳定方程 $\nabla J_{len}=\mu_R\nabla\mathbb E[1/T]$ | 无（Dr. GRPO 只描述现象；2607.23364 只给 no-go） | **完全空白** | 低 |
| clip 最终不激活的充分条件 | 无 | 空白 | 低（但需 $\eta_n\to0$，与 LLM 实践不符，要限定） |

### 9.4 哪些假设是社区标准、哪些是特设

**社区标准（可直接引用，不必辩护）**

| 假设 | 出处 | 备注 |
|---|---|---|
| score 关于 $\theta$ 是 $L$-Lipschitz | TIC Assumption 4.1；2610.10273 Assumption 1；Bottou Assumption 4.1 | 等价于 $\log\pi$ 的一致光滑性；是 PG 理论的标准 |
| $f$ 有界 | U-stat Assumption 1；2610.10273 Assumption 3 | RLVR 下 $f\in[0,1]$ 或 $[0,2]$，天然满足 |
| $\sum\eta_n=\infty,\ \sum\eta_n^2<\infty$ | Robbins–Monro；Borkar Ch.2 | 标准 |
| 条件方差有界 | Bottou Assumption 4.3；Ghadimi–Lan A1 | 标准 |
| 迭代 a.s. 有界 | Borkar (A4)/Ch.3 | 标准但**必须显式假设**；LLM 里不可验证 |
| 覆盖 $\pi_\theta(a\mid s)\ge1/C$ | 2610.10273 Assumption 2 | 理论上标准、LLM 上不现实 → 应作为"可选加强" |
| explorative start / $\mu>0$ | Agarwal Thm 5.1；2512.16565 Assumption 3.2 | 景观类结果的标准 |
| $\mathrm{std}\ge\sigma_{\min}>0$ | 我们自己需要 | 见下"特设"栏的讨论 |

**特设 / 需要辩护（引用时必须标注"这是额外假设"）**

| 假设 | 出处 | 问题 |
|---|---|---|
| **PL 条件** | U-stat Assumption 4 | 对 MDP 不是自然条件；PL 蕴含"无次优稳定点"，等于把要证的结论当假设。**我们的 tabular 结果不应依赖 PL** |
| **正交特征 $X_iX_j^\top=0$** | 2601.23135 Assumption 3 | 对真实 LLM 无意义；只在"逐 prompt 分解"的意义下可接受。**不要沿用** |
| $\pi_{ref}$ 每项有正下界 | 2512.16565 Assumption 3.1 | 对 peaked LLM 不成立 |
| 无限访问每个 $(s,a)$ | 2312.12065 Assumption 2 | 强化学习经典，但与本问题（bandit 式群组采样）不匹配 |
| 固定长度可实现 | 2607.23364 Assumption 2 | 只为 no-go 服务，可以接受 |
| **$\sigma(x)\ge\sigma_{\min}$（组内 std 不为 0）** | 我们需要 | **这是本项目最脆弱的假设**，见下 |

**关于 $\sigma\ge\sigma_{\min}$ 的一个必须正视的问题。**
RLVR 下 $f\in\{0,1\}$，$p=\Pr(\text{correct})$，则

$$
\Pr(s=0)=p^G+(1-p)^G .
$$

$p=0.9,G=8$ 时约 $0.43$；$p=0.95,G=8$ 时约 $0.66$。也就是说**近一半的群组 std 恰为零**，DeepSeekMath 的 $G=64$ 才把它压到 $10^{-3}$ 量级。
因此：
1. $\delta>0$ 的数值平滑**不是**小技术细节，而是让算法有定义的必需品；
2. 我们的 $s\ge\sigma_{\min}$ 假设必须写成"**条件在 $\{s>0\}$ 上**"，并单独处理 $s=0$ 的群组（实现里加 $\delta$ 平滑后 $\hat A_i=0/\delta=0$，即**该群组贡献零梯度**，但仍然占据 $\frac1G\sum_i$ 中的一格、仍然消耗采样与算力）；
3. **丢弃 $s=0$ 的群组本身引入选择偏差**：被丢弃的是 $p$ 接近 0 或 1 的 prompt，即**最简单和最难的题**。这与 Dr. GRPO 说的 difficulty bias 同源，但机制不同（不是权重小，而是完全丢弃）。**这一点文献里我没有找到任何讨论，值得作为独立小节写。**

### 9.5 撞车风险清单（按严重程度）

**R1 — 【高】Bhandari & Russo Thm 1 已经涵盖"稳定点 ⇒ 全局最优"。**
我们的 `CONTEXT.md` §5 把"tabular softmax 下稳定点即全局最优"当成三件待证事项之一。**这一步在 2019 年就做完了，而且远比 tabular 一般**（任意闭策略类 + 单步 PI 目标无次优稳定点）。
- **后果**：如果我们在论文里写"我们首次证明 tabular softmax 下 GRPO 的稳定点是全局最优"，会被直接拒。
- **应对**：(i) 明确引用 Bhandari–Russo Thm 1，把它当作**已知输入**；(ii) 把新意移到"**带 $O(1/G)$ 偏差时，稳定点集是否仍是全局最优集**"，并给出**阈值 + 反例**。(iii) 如果 $b\ne0$ 确实能制造伪稳定点，那么结论应该是"**存在一个 $G$-阈值 $G_0(\theta)$，$G\ge G_0$ 时无伪稳定点**"，这才是新的、可发表的。

**R2 — 【中高】Davis–Recht 与 U-stat 已经指出 std 改变目标。**
"std normalization 让目标变成 $2\arcsin\sqrt V$"不是我们的发现。
- **应对**：我们的增量必须是"**有限 $G$、非二元、且该变换如何进入 SA 极限集**"。同时必须在引言里主动引用这两篇，否则会被认为漏引。

**R3 — 【中】TIC-GRPO 是同一问题的最近邻居。**
它已经有"first rigorous convergence guarantee for GRPO"的宣示。
- **应对**：不要说"首个收敛性分析"，说"首个**极限行为**分析"。并在正文里明确：TIC 的界在固定 $G$ 时不趋于 0，因此它**不能**回答"收敛到什么"。

**R4 — 【中】2610.10273（PPO 闭环，2026-10）与本项目时间上重叠。**
它的 $F$ 分解里已有 clipping 偏差项。
- **应对**：区分"内层 $K$ 步固定 behavior policy ⇒ clip 偏差 $O(1)$"与"on-policy 刷新 + $\eta_n\to0$ ⇒ clip 偏差 $O(\eta_n)$"。这两个结论都对，但适用域不同。**必须在定理陈述里把 $K$ 的角色写清楚**（`CONTEXT.md` 目前说"先取 $K=1$ 再讨论 $K>1$"，这个顺序是对的）。

**R5 — 【中低】U-stat 已把长度归一化列为 open gap。**
这意味着 (i) 我们做它是安全的（他们明确没做）；(ii) 他们可能正在做。
- **应对**：尽快把 §9.6 的恒等式形式化并落到 proof/ 里，形成时间戳。

**R6 — 【低】2607.23364 可能被审稿人当作"长度问题已被回答"。**
- **应对**：明确它的作用域（仅 $f(L)$、无 std、P1 定义为对 $J$ 无偏）。我们的 $\mathbb E[(f-\mu_R)/T]$ 是**比 no-go 更强的正面刻画**：它不仅说"不能既无偏又中性"，还说出"那它到底是什么"。

**R7 — 【低】2312.12065 已有 PPO 类算法的 a.s. 全局收敛。**
- **应对**：不要说"首个 a.s. 全局收敛"，说"首个针对 **GRPO 群组归一化结构** 的 a.s. 结果"，并指出其无限访问假设在 bandit 式群组采样下不适用。

### 9.6 一条待严格化的恒等式（本文档自行推导，交 path-A 复核）

> **状态**：这是我在核对文献时为了定位 gap 而推的，**不是**文献结论。已用两种方式自查（见下"自查"），但仍需 path-A 用 $\sigma$-代数语言重写并处理 $s=0$ 的情形。

**设定**：on-policy（$\pi_{\theta_{old}}=\pi_\theta$）、clip 不激活、$f$ 为终端 payoff、$T=|o|$。

**引理（草稿）**：记 $S_i=\nabla_\theta\log\pi_\theta(\tau_i)$，$\bar f=\frac1G\sum_j f_j$，则

$$
\mathbb E\Big[\frac1G\sum_{i=1}^G\frac{f_i-\bar f}{|o_i|}S_i\Big]
=\frac{G-1}{G}\Big(\nabla_\theta\mathbb E_{\pi_\theta}\Big[\frac{f}{T}\Big]-\mu_R\,\nabla_\theta\mathbb E_{\pi_\theta}\Big[\frac1T\Big]\Big)
$$

其中 $\mu_R:=\mathbb E_{\pi_\theta}[f]$，且在右端**视为冻结常数**——因为 $\bar f$ 是样本统计量，求 $\mathbb E[\hat g]$ 时不对它求导。

**推导**（三行）：由对称性，
$\mathbb E[\hat g]=\mathbb E[\frac{f_1-\bar f}{T_1}S_1]$；
其中 $\mathbb E[\frac{f_1}{T_1}S_1]=\nabla\mathbb E[f/T]$（score identity），
而 $j\ne1$ 的交叉项 $=\mathbb E[f_j]\,\mathbb E[\frac{S_1}{T_1}]=\mu_R\nabla\mathbb E[1/T]$（因 $f_j\perp(S_1,T_1)$ 给定 prompt，且 $\mathbb E[\frac{S}{T}]=\int\frac{1}{T}\nabla\pi\,d\tau=\nabla\mathbb E[1/T]$）。
自相关项 $\frac1G\mathbb E[\frac{f_1}{T_1}S_1]$ 给出 $-\frac1G\nabla\mathbb E[f/T]$。

**三条推论（每条都可独立成为论文的一节）**

1. **长度偏差是 $O(1)$ 而非 $O(1/G)$**。偏差项 $-\mu_R\nabla\mathbb E[1/T]$ 与 $G$ 无关（只被 $\frac{G-1}{G}$ 缩放）。这解释了为什么 TIC 的 $\sigma_{\theta_{n,0}}$ 项"不随 $N$ 消失"、为什么 Dr. GRPO 在 $G=64$ 下仍观察到长度漂移。**$G\to\infty$ 不能消除它。**

2. **$1/|o_i|$ 不是"加了个 bias"，而是"换了目标 + 让 baseline 失效"**。若 $1/|o_i|$ 是常数，则 $\nabla\mathbb E[1/T]=0$，偏差消失、退化为标准 PG。否则群均值 baseline $\bar f$ 不再合法——因为被乘的"score" $\frac{S_i}{T_i}$ 的期望不是零（$\mathbb E[\frac{S}{T}]=\nabla\mathbb E[1/T]\ne0$）。**这是 baseline 无偏性论证的一个此前未被指出的漏洞**。

3. **稳定方程**：$\nabla J_{len}(\theta)=\mu_R(\theta)\,\nabla\mathbb E_{\pi_\theta}[1/T]$。
   - $\mu_R=0$（零均值 payoff）或 $T$ 恒定时 ⇒ 退化为 $\nabla J_{len}=0$；
   - 与 2607.23364 的 P1 对照：他们的"无偏"要求 $\mathbb E[\hat g]\propto\nabla\mathbb E[f]$，而 GRPO 给的是 $\nabla\mathbb E[f/T]-\mu_R\nabla\mathbb E[1/T]$。**两者都不是"错"，是优化不同目标。** 这把"unbiased vs length-invariant 不可兼得"重述为"**目标选择问题**"——比 no-go 更有信息量。

**加 std 之后**：$\hat g=\frac1G\sum_i\frac{f_i-\bar f}{s\,T_i}S_i$。$s$ 依赖整组，不能提出。令 $s=\sigma(x)(1+O_p(G^{-1/2}))$，则

$$
\mathbb E[\hat g]=\mathbb E_x\Big[\frac{1}{\sigma(x)}\Big(\nabla J_{len}(x)-\mu_R(x)\nabla\mathbb E[1/T|x]\Big)\Big]+O(1/G)+O(G^{-1/2}\text{-交叉项})
$$

- 若 $\sigma$ 被 stop-grad（2601.23135 的做法）：$\frac{1}{\sigma(x)}$ 是**逐 prompt 正常数** ⇒ 正预条件，稳定点集不变，只改速率。
- 若不 stop-grad（Davis–Recht 的做法，二元奖励、无长度）：等价于 $\nabla\mathbb E[2\arcsin\sqrt V]$ ⇒ **单调变换**，argmax 不变。
- 若 $\beta>0$：由 Vojnovic–Yun Eq.(11)，$\frac{1}{\sigma}$ 等价于把 $\beta$ 换成 $\beta\sigma$ ⇒ **不动点改变**。

> 这三种情形给出同一个统一图景：**std 在 $\beta=0$ 时只改景观、不改最优；在 $\beta>0$ 时改不动点。length 在 $\beta=0$ 时就已经改了目标。** 我认为这比文献里任何单一叙述都更完整，是本项目最值得写的一段。

**自查**
- 量纲/极限检查：$T\equiv$ 常数 $c$ ⇒ $\mathbb E[1/T]=1/c$ 为常数 ⇒ $\nabla\mathbb E[1/T]=0$ ⇒ 偏差消失 ✓；同时 $\nabla\mathbb E[f/T]=\frac1c\nabla\mathbb E[f]$ ✓。
- $G=1$：$\bar f=f_1$，估计量恒为 $0$；公式给 $\frac{G-1}{G}=0$ ✓。
- 与 `CONTEXT.md` 的 $(1-\frac1G)\nabla J$ 对照：取 $T\equiv1$ 时公式退化为 $\frac{G-1}{G}\nabla\mathbb E[f]$ ✓ 完全一致。
- 遗留问题：$s=0$ 的群组被丢弃时，上述期望需改成条件期望 $\mathbb E[\cdot\,|\,s>0]$，此时 $\mu_R$ 与 $\nabla\mathbb E[1/T]$ 都变成条件量，偏差会**放大**（因为条件在 $s>0$ 上等价于条件在 $p$ 远离 0/1 上）。**这条要 path-A 单独算。**

### 9.7 给主 agent 的四条写作建议

1. **重排"三件待证事项"**。`CONTEXT.md` §5 的第 3 条（tabular 稳定点 ⇒ 全局）应降级为"引用 Bhandari–Russo Thm 1"，把腾出的位置给 **N4（偏差是否制造伪稳定点）**。这是唯一还没被人做过的、有正面定理也有反例的方向。
2. **主定理的表述建议**：不要写"GRPO 收敛到全局最优"。写
   > 在 (A1)–(A5) 下，$\theta_n\to\mathcal S^*$ a.s.，其中 $\mathcal S^*\subseteq\{\theta:\|\nabla J(\theta)\|\le B/\kappa_{\min}\}$；进一步，在 tabular softmax 且 $B<\kappa_{\min}\cdot\Delta_{\text{gap}}$ 时 $\mathcal S^*\subseteq\arg\max J$。
   这个"$B<\kappa_{\min}\Delta_{\text{gap}}$"阈值是新的、可检验的、且能写出反例（$B$ 超过阈值即有伪稳定点）。
3. **必须显式处理 $s=0$**。这是 RLVR 的常态（$p=0.9,G=8$ 时 43% 的群组），不处理会被实践派审稿人一击致命。建议单独一节"zero-variance groups and the selection bias they induce"。
4. **不要用 PL**。一旦用了 PL，就等于把"无次优稳定点"当假设，反而放弃了 §9.3 表格里唯一真正新的那一行。

---

## 附：文件清单

```
grpo/paths/path-E.md            本文件
grpo/paths/path-E/sources.tsv   39 条书目 + claim + 核验状态
grpo/paths/path-E/queries.md    检索式、命中数、失败记录、抽取命令
grpo/paths/path-E/quotes.md     逐字定理/原文摘录（含 [V]/[S] 标记）
grpo/paths/path-E/papers/       28 篇 PDF + 27 个 .txt
grpo/paths/path-E/raw/          ax.py + arXiv API 原始 XML
```

`sources.tsv` 统计：`yes` 35 条、`partial` 4 条、`no` 0 条。
`partial` 的 5 条全部是**书籍/无 arXiv 的经典文献**（Kakade–Langford、Robbins–Monro、Robbins–Siegmund、Kushner–Yin），原因见 `queries.md` §10。
