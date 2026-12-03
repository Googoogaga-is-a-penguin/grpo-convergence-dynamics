# Path F2 — 第二轮原创性审计：缺陷律、精确有限 $G$ 公式、有限步下界

> 对象：`report.md` §3–§5、`proof/08-multi-prompt.md` 定理 8.3 / 8.5 / 8.9 / 8.12 / 8.14 / 8.15。
> 方法：独立检索（websearch + OpenAlex + Semantic Scholar 被引）+ 独立数值复核（`paths/path-F/check_defect_law_indep.py`）。
> 证据：`paths/path-F/{queries.md,sources.tsv,quotes.md}`（已追加第三轮）。

## 0. 结论摘要

| # | 结果 | 判定 | 最近先验 | 撞车风险 | 值得当主结果？ |
|---|---|---|---|---|---|
| 1 | 缺陷律（定理 3.3，一般 $w$ 的 $D/B$ 闭式 + 零 drift 充要条件 + 临界指数） | **部分新** | 2609.19164 式(4)（一般 $s_q$，但只到单 prompt 重加权）；2607.00152（std、单 prompt）；2601.20614（只给 std/MAD 两种） | **低**（无成文公式） | 作为**引理**可以；当"主结果 1"偏薄 |
| 2 | 精确有限 $G$ 路径wise 公式 $g=(\mu_0-\mu_1)s_X$ | **部分新** | 2607.00152 Thm 1（单 prompt 精确恒等式）；DGPO Thm 1/2 与 STAR-GRPO（尺度不变的定量/文字陈述） | **低-中** | 可以当"反例的严格化"，但更像注记 |
| 3 | 有限步下界 $H=\Omega(1/\lvert D\rvert)$、$\Omega(1/\delta)$、$\Omega(1/\delta^2)$ | **新**（未找到任何先验下界） | GA-GRPO 2610.06861 的 matching minimax 下界（对象是 guidance 偏差 $\delta_G$，不是归一化）；2510.08539 的步长阈值停滞；biased-SGD 经典结论 | **低** | **是**，但必须改称呼与定位（见 §4） |

三句话：

1. **没有找到任何"per-prompt 归一化的有限步/样本复杂度下界"**。GRPO 文献里唯一的 matching lower bound 是 GA-GRPO 的 guidance-bias minimax bound，对象不同；长度轴上的不可能性（2607.23364）也没有步数预算。
2. **没有找到一般 $w$ 的缺陷律**（含混合权重 $\mu$、比值 $D/B$、零条件、临界指数）。但它是"逐 prompt drift 线性 + 镜像对 $\nabla J_q\propto\sigma_q$"的两行推论，**技术深度低**。
3. **$\delta$ 与 $\delta^2$ 的标度**在统计学上是平滑估计偏差的教科书结论（$O(\delta)$ vs $O(\delta^2)$），本文的增量是把偏差**换算成步长预算**；这部分是新的、可检验的，但审稿人会说"Taylor 展开"。

---

## 1. 我独立复核了什么

`check_defect_law_indep.py`（不 import 项目代码）：

| 检查 | 内容 | 结果 |
|---|---|---|
| A | 缺陷律 vs 穷举：group-independent $w=1/\sigma_{\rm pop}$，$G=2,4,8$，$p=0.3,0.5$，$\mu=(0.5,0.5)/(0.6,0.4)/(0.3,0.7)$ | 闭式与穷举**逐位吻合**（$\le10^{-10}$）；平衡混合精确为 0 |
| B | 路径wise 公式 $g=(\mu_0-\mu_1)s_X$，$G=2,3,5$，$p=0.3,0.5,0.8$，$c=2,10,100$ | 全部通过（误差 $<10^{-12}$），**且与 $c$ 无关** |
| C | $\delta$ 标度（平衡混合，$G=8,p=0.5,c=10$） | 加法平滑 log-log 斜率 $0.916\to0.991\to0.999\to1.000$；二次平滑 $1.985\to2.000$ ⇒ $\Theta(\delta)$、$\Theta(\delta^2)$ ✅ |
| D | population ODE：gap 减半所需步数 | $\delta=10^{-2}$：626 步；$\delta=10^{-3}$：6106 步 ⇒ 比值 $9.75$，即 $\Theta(1/\delta)$ ✅ |

补充（我在复核中发现的、报告没写的两个可加强点）：

**(i) 临界指数的一般式。** 对 $w_q=\sigma_q^{-\alpha}$ 且**不平衡**混合，$D=\sigma_0^{1-\alpha}\left(\mu_0-\mu_1c^{1-\alpha}\right)$，故
$$
D=0\iff \alpha^\star=1-\frac{\ln(\mu_0/\mu_1)}{\ln c}.
$$
平衡混合 $\mu_0=\mu_1$ 时 $\alpha^\star=1$（报告的 claim 5）；但 $\mu_0>\mu_1$（过采样容易 prompt）时 $\alpha^\star<1$，即**轻微的欠归一化也会卡死**。这比"临界指数恰为 1"更完整，且更容易记住/引用。

**(ii) 缺陷的符号条件。** $\kappa=\left(1-\frac1G\right)D/B$，$B=\sigma_0(\mu_0-c\mu_1)$，故
$$
\kappa>0\iff(\mu_0-\mu_1)(\mu_0-c\mu_1)>0 .
$$
数值确认：$\mu=(0.6,0.4)$ 时 $D=0.2,B=-1.7$，$\kappa<0$（更新**逆着** $\nabla J$）；$\mu=(0.3,0.7)$ 时 $\kappa>0$。报告的注 3.7 说"过采样容易 prompt 会推向次优边界"，方向对，但没给出这个充要符号条件；补上后"非平衡混合"就不是"部分修复"，而是"可能修好、也可能更糟"，叙事更诚实。

---

## 2. 缺陷律（定理 3.3）：部分新

### 2.1 它到底是什么

逐 prompt 的 drift 恒等式 $\mathbb E[g_q\mid q]=(1-1/G)w_q\nabla J_q$ 是已知的（baseline 引理；$w_q$ 与群组无关时成立，REINFORCE++ 附录 A 在 $w=1/s$ 的特例下就是这个）。镜像结构给出 $\nabla J_q=\pm\sigma_q\cdot(\text{公共因子})$。两者相乘，就得到

$$
\mathbb E[g]=\left(1-\tfrac1G\right)\frac{D}{B}\nabla J,\qquad D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1 .
$$

**所以缺陷律 = 已知恒等式 + 镜像比例关系。** 报告把它写成"law"并给出零条件与临界指数，是**包装上的贡献**，不是新机制。

### 2.2 先验对照

| 工作 | 已写到什么程度 | 缺什么 |
|---|---|---|
| **2609.19164**（式 4） | **任意** $s_q$：$g_q=(1/s_q)g^0_{R,q}-\beta g_{{\rm KL},q}$；$1/s_q$ 是 "prompt-level batch weight" | 只到单 prompt；无混合权重 $\mu$、无 $D/B$ 比值、无零条件、无临界指数 |
| **2607.00152** | 单 prompt 精确恒等式 $g=\sigma(\bar s_+-\bar s_-)$；$w(p)=1/\sqrt{p(1-p)}$ 是 difficulty weight | 只 std；不做多 prompt 混合；无 $w$ 族 |
| **2601.20614 (DGPO)** | 只给两种 $w$（std、MAD）的总幅度闭式 | 无一般 $w$，无混合，无零条件 |
| **2510.23049 / 2607.00152** | population 聚合目标 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ | std 专属；$\alpha=1$ 之外无话可说 |
| **2601.23135** | $1/\sqrt{V_i}$ 是自适应步长（褒义） | 无镜像对、无混合 |

**结论：一般 $w$ 的 $D/B$ 闭式、零 drift 充要条件、临界指数，我都没有找到成文版本。** 属于"新陈述、旧机制"。

### 2.3 判定

- 新颖性：**中低**（新公式，但推导两行）。
- 撞车风险：**低**（没人写过）。
- 是否值得当主结果：**不建议单独当主结果**。它最好的位置是"支撑下界的引理"，因为下界需要"drift $=\kappa\nabla J$"这个形式。若单独做卖点，审稿人会问"这不就是你的式 (3) 代进一个对称例子？"

---

## 3. 精确有限 $G$ 路径wise 公式（定理 3.5）：部分新

### 3.1 数学

对每个群组 $X$：$g_0=w_0\,s_X^2$、$g_1=-c\,w_1\,s_X^2$；取 $w=1/s$ 得 $g_0=s_X$、$g_1=-s_X$，故 $g=(\mu_0-\mu_1)s_X$。**我独立验证：对 $c\in\{2,10,100\}$ 与任意 $G,p$ 都成立**（误差 $<10^{-12}$），且 $c$ 完全抵消。

这是全文最"硬"的一句话：**不是期望为零，是每个群组、每个随机种子都不动**。它把"抵消"从"大 $G$ 极限/总体性质"降格为"逐样本恒等式"。

### 3.2 先验对照

- **2607.00152 Thm 1** 给出单 prompt 的精确有限 $G$ 恒等式（任意维度、baseline-free）。把两个 prompt 耦合并用尺度不变性，两步就能得到本文的式子。审稿人完全可能说"这是 Thm 1 的直接应用"。
- **STAR-GRPO 2609.36900** 已明写 GRPO 的 advantage "independently of $M>0$"，并命名为 "common-scale cancellation"——即 $c$ 抵消这一步是**已发表观察**。
- **DGPO 2601.20614** Thm 1/2 给出 std/MAD 下"总幅度与 reward 幅度无关"的闭式。

**没有找到**两 prompt 混合的路径wise 公式本身。

### 3.3 判定

- 新颖性：**中低**（形式新，推导两行，部件全已发表）。
- 撞车风险：**低-中**（"可两行推出"的风险高，"已被写出"的风险低）。
- 是否值得当主结果：**可以作为"反例严格化"的核心句**（比期望版强得多），但不要单独当"定理 1"。

---

## 4. 有限步下界（定理 4.1–4.4）：新，但要注意称呼

### 4.1 检索结论（这是本轮最重要的一条）

我按以下方向检索，**没有找到任何**"per-prompt 归一化 / advantage 归一化的有限步或样本复杂度下界"：

- `GRPO per-prompt normalization finite-step lower bound step budget Omega(1/epsilon)`
- `"lower bound" group relative policy optimization sample complexity normalization bias`
- `GRPO lower bound sample complexity normalization`（OpenAlex，1224 条里只命中 2601.23135 等上界/实证工作）
- `group relative policy optimization impossibility normalization`（OpenAlex）
- `"sigma^alpha" / power normalization / critical exponent`
- 2601.20614（28 条被引）、2609.19164（1 条）、2607.00152（2 条）的**全部被引**逐条看过，无下界工作。

最接近的四件事（都不是本文的对象）：

| 工作 | 有什么 | 为什么不是覆盖 |
|---|---|---|
| **GA-GRPO 2610.06861** | 明确"matching minimax lower bound"，但对象是**外部 guidance 的 TV 偏差 $\delta_G$**；速率为 $O(1/\sqrt T)$ 到 $O(\delta\sqrt T)$ 邻域 | 与归一化无关；$\delta$ 是 guidance 散度，不是平滑参数；没有 $\Omega(1/\delta)$ 的步长预算 |
| **2607.23364** | 不可能性定理（无偏 vs 长度不变不可兼得），含一族 $f_\alpha(L)=L^{\alpha-1}$ 的 tradeoff | 轴是**长度**，不是 reward 尺度；没有步数/预算下界 |
| **2510.08539** | 步长阈值：固定学习率下成功率可**严格停滞**在 100% 以下 | 机制是步长过大导致崩塌，不是归一化缺陷；无 $\Omega(1/\delta)$ 标度 |
| **经典 biased-SGD** | 偏差 $b$ 使收敛只能到 $O(b)$ 邻域 | 通用工具；没有 GRPO 结构，也没有 $\delta$ 与 $\delta^2$ 的对比 |

**结论：下界"未找到先验"。这是三条里唯一一条没有近似撞车的。**

### 4.2 但它的"技术含量"需要校准（诚实提醒）

1. **它不是信息论/极小极大意义的下界。** 没有对手、没有构造分布、没有样本复杂度换算。它是："若 drift $\le C|D|\cdot\|\nabla J\|$，则降低 $\Delta$ 的 gap 需要 $\sum\eta_n\ge\Delta/(C|D|)$"。这在给定 drift 律后是**一行积分**。
2. **它只在镜像族内成立**（一个 hardness construction），不能推广成"所有 GRPO 实例都慢"。报告 §4 的措辞"任何步长序列"限定在固定估计量内，这点是对的，但标题式的"finite-step lower bound"会被读成 minimax。
3. **技术上是 biased-SGD 标准论证的实例。** 熟悉该文献的审稿人会说"standard"。

⇒ 建议称呼：**"finite-step budget requirement" / "no-progress bound" / "lower bound on the step-size budget within the near-equivariant family"**，而不是裸的 "lower bound"。同时明确写"这是 estimator-class bound，不是 minimax bound"。

### 4.3 值得当主结果吗？

**值得，但要以"定量预测"而不是"困难性定理"的形式。** 理由：

- 它给出**可证伪的标度**：加法平滑 $\Theta(\delta)$ vs 二次平滑 $\Theta(\delta^2)$，差一个数量级；我独立验证斜率 $1.000$ / $2.000$，ODE 步数比 $9.75\approx1/\delta$。
- 它直接指向一个真实实现细节：**TRL 的 `std+eps` 属于加法平滑**，所以 $\delta$ 从 $10^{-4}$ 降到 $10^{-8}$ 只把 drift 从 $\Theta(10^{-4})$ 降到 $\Theta(10^{-8})$ 的**平方根级别改善**（即 $\delta$ 线性），而很多实现者以为"eps 越小越接近无偏"。这是有实践价值的结论。
- 它是三条里唯一"别人没说过的定量断言"，因此是**最像论文的一条**。

代价与要求：必须配一个**实测标度**（bandit 或小规模 LLM 上的 steps-to-halve-gap vs $\delta$ 的 log-log 斜率），否则纯理论会被当成 Taylor 展开。

### 4.4 两个技术问题（会影响审稿人信任）

1. **$D$ 在 §3 与 §4 定义不一致**：§3 的 $D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1$ 含 $\mu$；§4.1 写"$D=w_0\sigma_0-w_1\sigma_1$"不含 $\mu$。于是 §4.1 的"$\mathbb E[g]=\frac12(1-1/G)D\sigma_0$"与定理 3.3 差一个因子 2，读者核对时会以为算错。**统一符号**（建议 §4 用 $D_\mu$ 或全程保留 $\mu$）。
2. **$\lvert D\rvert$ 的下界常数**：§4.2 第 1 款在 $D$ 含 $\mu$ 的版本下会多一个 $1/2$；用 §4 的无 $\mu$ 定义则自洽。统一后重算一遍常数（$\Omega$ 标度不受影响，但 $\ge\frac{\delta(c-1)}{c+1}$ 这类显式常数要跟着改）。

---

## 5. 建议的定位（给主 agent）

如果目标是"能过审的理论 note"，我建议的顺序是：

1. **主结果**：有限步预算律 + 两种平滑的 $\delta$ / $\delta^2$ 分离 + 实测斜率（把"下界"改称 "budget requirement"，明确是 estimator-class）。
2. **支撑引理**：缺陷律（$D/B$、零条件、$\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$）——它给主结果提供 $\kappa\propto D$。
3. **反例严格化**：有限 $G$ 路径wise 公式（"任何种子都不动"），作为 §2 的强化句，而不是独立定理。
4. **明确不主张**：不主张首次发现 difficulty bias / 首次观察抵消 / 首次提出 global scale（§0 已写，保持）。

## 6. 未核实与局限

1. **arXiv 全库关键词检索仍受限**（本机 IP 429），依赖 OpenAlex（题名+摘要）、S2 被引、websearch；未索引的 workshop/博客可能已有 $\Omega(1/\delta)$ 类结果。
2. **GA-GRPO 2610.06861 的正文未逐页核对**：只读了摘要（"matching minimax lower bound"）。若其下界其实覆盖归一化偏差，claim 3 需下调。**建议主 agent 亲自核对其定理编号与对象。**
3. 2601.20614、2609.36900、2609.19164 均为 2026 新文，被引尚少（28 / 0 / 1），后续可能出现更近的撞车。
4. 未检索中文文献与非 arXiv 的会议论文集全文（除 ICLR/EMNLP 页面）。
5. 我的复核只覆盖两 action 镜像 bandit；多 action / 连续 reward 的版本未验证。

## 7. 第十轮新增：定理 8.5h 的原创性定位

定理 8.5h 是本文定理 8.5g 的**显式有限 $\delta$ 加强**，不是新的独立机制：

- 它把 8.5g 的“存在 $\delta_0>0$”替换为对**所有** $\delta>0$ 成立的显式双边界，常数从 $AC/2$ 改进为 $AC$；反例的“存在 $\delta_0$”也变成显式区间（$c=10$ 时 $\delta\le0.0326$）。
- 技术是逐对分解 + $\phi_{ab}\in[L(\delta),1]$ 的初等放缩，不深；但结论是非渐近的，且直接回应“有限步而非极限”的要求。
- 与最近先验的区别：GradAlign (2602.21492) Appendix C.3 是 population、无 smoothing、只否定“标量倍”，没有有限 $\delta$ 的 $J$-progress 双边界；2607.00152 Theorem 1 是二值 reward、$\delta=0$、单 prompt，不覆盖 $K=3$ 镜像对的 $\delta>0$ 条件化行为。检索范围内未发现相同或更强的 $K=3$ 有限-$\delta$ 双边界。
- 审稿风险：它是本文自身 8.5g 的加强，原创性主张应限定为“新的显式有限-$\delta$ 版本”，而不是“新的反学习/条件化机制”。

## 8. 第十一轮：affine cancellation 与尖锐安全相图

- **定理 8.5k（affine cancellation，任意 $K$）**：证明是仿射不变性（正仿射不变、负仿射变号）的两行推论，机制不新；但把精确抵消从“镜像等式”减弱为“负仿射 reward 对”（任意 $K$；$K=2$ opposite ordering 是特例）是新的、且直接回应“余维 1”的 scope 批评。定位应为“假设减弱 + $K=2$ 的开集现象 + $K>2$ 的余维子流形”，不是新机制。
- **定理 8.5i（尖锐安全相图）**：均匀 $\pi$ 的 $C=(K-1)/K^2$ 与非均匀 $\pi$ 的 $C(t)=-\pi_c tD_c+O(1)$ 都是初等计算；二分本身是新的，但不应声称深定理。它的价值在于把 $K\ge3$ 反学习从“一个特殊有理数例子”升级为“每个非均匀 interior 策略都有反学习 mirror pair”。
- **审稿风险**：这两条都可能被归约为“仿射不变性/连续性”的标准推论；论文的主张应限定为“尖锐相图 + $K=2$ 开集抵消 + 显式有限 $\delta$ 边界”，而不是“发现新机制”。
