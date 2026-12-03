# Path F — 独立新颖性审计

> 审计对象：`report.md` §3（精确抵消定理）与 §4（global-std 有限步定理）。
> 方法：独立检索（arXiv 429 → 改用 OpenAlex / Semantic Scholar / websearch / arXiv HTML 直取）+ 独立数值复核（`paths/path-F/check_novelty_math.py`）。
> 证据文件：`paths/path-F/queries.md`、`sources.tsv`、`quotes.md`、`raw/`。

## 0. 结论摘要

1. **精确抵消定理**：数学正确（我独立枚举复核，且发现它对任意 reward 尺度 $c$ 都成立，不是 $c=10$ 的巧合）。
2. 但"per-prompt std 把聚合目标换成 $\mathbb E_q[2\arcsin\sqrt{p_q}]$、从而按 $1/\sigma_q$ 重加权 prompt"这一机制**已经发表**：Thrampoulidis et al. 2510.23049（TMLR 2026）给出 population 隐式目标，2607.00152 §6 明确写出多 prompt 聚合式，2609.19164 把 $1/\sigma_q$ 命名为 "prompt-level batch weight" 并实测其集中度。
3. 我进一步证明：**population 版结论更强也更"显然"**——镜像对的聚合隐式目标恒等于 $\pi$，对任意 $p$ 为常值。这是上述已发表表征的两行推论。
4. 因此 claim 1 的**显式反例/固定点陈述本身在检索范围内未被写出（新）**，但**机制不新**。若按"新的不可能性定理"包装，审稿人可一句话归约为 2510.23049 的推论 → **撞车风险：中**。
5. **global-std 有限步定理**：算法**不新**。REINFORCE++（2501.03262，2025-01，345–562 引用）标题就叫 "Global Advantage Normalization"，附录 A 定理 1 已证 local normalization 有偏，并给出 batch 变大时 "effectively unbiased" 的论证。
6. 工程侧同样有先例：ScaleRL（2510.13786）用 batch-level advantage normalization；2601.23135 把 global std 当 baseline；SIGNBALANCE（2609.04063）"uses a global scale"。
7. 但**"global-std 的有限步 $O(1/\sqrt N)$ 定理"在检索范围内无出处**：2601.23135 的 global std 纯属 empirical baseline（定理只有 per-question / REINFORCE / IS-GRPO），REINFORCE++ 无收敛定理。
8. 该定理是**两行推论**：(i) 已知的 group-mean/LOO 恒等式 $\mathbb E[g]=(1-1/G)\nabla J$（U-stat 2603.01162、2607.00152 Prop.1）；(ii) 常数缩放 + 标准 SGD 有限步界。我独立数值验证 drift 恒等式到 $8\times10^{-17}$ → **定理新颖性：低（incremental）**。
9. 唯一实质 delta 是"$s_{\rm glob}$ 必须与当前群组独立"，而这恰好是实践中影响最小的部分（REINFORCE++ 用 1024 样本时自归一化偏差 $\sim O(1/B)$）。
10. **总判定**：claim 1 = 新的显式反例 + 旧的机制（中风险）；claim 2 = 旧的算法 + 新的（但平凡的）定理（算法高风险、定理低风险）。**ICLR 2026 `hm8b9CQQQY` 与两者无重叠**（标题/作者/摘要已核实，PDF 未核实）。
11. **第二轮补充（定理 8.1 推广到 admissible dispersion）**：命题正确（我复核 6 种 dispersion 全部精确抵消），但**新颖性更低**——它只是"归一化 ⇒ advantage 对 reward 正尺度不变"这一恒等式的重述，而该不变性已被两篇论文以**更强的定量形式**发表：DGPO（2601.20614, ICLR 2026）定理 1 给 $\sum_i|\hat A_{i}|=2G\sqrt{p(1-p)}$（与 reward 幅度无关），定理 2 给 MAD 下 $\sum_i|\hat A_i|=G$（任意 reward）；STAR-GRPO（2609.36900）明写 GRPO advantage "independently of $M>0$" 并把 "common-scale cancellation" 当作要修的病。**类陈述本身未见**，但撞车风险低、价值也低。详见 §7。

---

## 1. 独立复算了什么

`check_novelty_math.py`（不 import 项目代码，纯 numpy 枚举）：

| 检查 | 设定 | 结果 | 结论 |
|---|---|---|---|
| A | 镜像两 context，$c\in\{10,3,1,0.1\}$，$G=2\ldots6$，$p\in\{0.2,0.5,0.8\}$，$\delta=0$，穷举 $2^G$ | drift 全部 $\le 3\times10^{-17}$；$\nabla J=0.5(1-c)\neq0$ | 定理成立，**且对任意 $c$ 成立** |
| B | $2\arcsin\sqrt p+2\arcsin\sqrt{1-p}$ | 最大偏差 $3.5\times10^{-12}$ | 恒等于 $\pi$ |
| C | population drift $=\sum_q (1/\sigma_q)\nabla J_q$ | 任意 $c,p$ 下 $\le 5\times10^{-16}$ | 抵消在 $G\to\infty$ 极限下依然存在 |
| D | 3-action bandit，$G=3$，$s_{\rm glob}=0.7$ | $\mathbb E[g_{\rm glob}]$ 与 $(1-1/G)\nabla J/s_{\rm glob}$ 差 $8\times10^{-17}$ | 定理 4.1 成立 |

**A 的一个新观察**：抵消不依赖于 $10$ 这个具体数值。原因是 $\kappa_q\propto 1/c$（分母 std 随 $c$ 线性放大）而 $\nabla J_q\propto c$，两者对所有 $c$ 都相消。这也是它"看起来像巧合、其实结构必然"的原因——正是这点让审稿人容易说"这是 $1/\sigma$ 重加权的直接后果"。

---

## 2. 结果一：精确抵消定理

### 2.1 定理陈述（本文）

两 context、两动作、共享 $p$；rewards $(1,0)$ 与 $(0,10)$；$\mu$ 均匀；$\delta=0$；同组 reward 全同时 $\hat A=0$。
则 $\forall G\ge2$、$\forall p\in(0,1)$：$\mathbb E[g]=0$，而 $J(p)=5-4.5p$、$\nabla J=-4.5\neq0$。

### 2.2 逐篇对照

| 工作 | 设定/结论 | 是否覆盖精确抵消 | 差异 |
|---|---|---|---|
| **Dr. GRPO 2503.20783** | 定性："question-level normalization results in varying weights in the objective for different questions, leading to a difficulty bias" | **否** | 无 $\kappa_q$、无 $\mathbb E[1/s]$、无固定点、无抵消；只是"权重不同" |
| **2601.23135** | 精确梯度模型下 $1/\sqrt{V_i}$ 是自适应步长（**褒义**）；定理只到 per-question / REINFORCE / IS-GRPO | **否** | 直接把 per-prompt 归一化当 feature；作者明说 finite-$G$ 自归一化不在其理论内（`quotes.md` §2.4） |
| **2601.08521** | 定理 1：$\mathbb E[\hat A_{t,i}\mid S]$ 相对 $A_{t,i}=r-p_t$ 有偏，符号随 $p_t\lessgtr0.5$ 变 | **否** | 量是 advantage 值而非梯度；条件在 $S=\{1\le R\le G-1\}$，正好排除退化组 |
| **TIC 2508.02833** | 主动采用 non-normalized 变体 | **否** | 明确回避 std，故其 batch 界不触及本问题 |
| **GMC 2610.01896** | "bias introduced by group rescaling vanishes as $G\to\infty$" | **否** | "group rescaling" 是重要性比率 mass cap，不是 std |
| **U-stat 2603.01162** | 主文省略 reward normalization；附录补 | **否** | 只提供 $(G-1)/G$ 缩放这一既有事实 |
| **2607.00152** | 单 prompt 精确有限 $G$ 恒等式 $g=\sigma(\bar s_+-\bar s_-)$；§6：GRPO 聚合目标是 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ | **机制覆盖，显式反例无** | 把"除以 $\sigma$ 改变隐式目标"完全公开；但只做单 prompt，未构造聚合漂移为零的例子 |
| **2510.23049 (TMLR)** | $K=1$ 的 GRPO = 对 surrogate $2\arcsin\sqrt{\rho}$ 的 RLOO | **population 版覆盖（隐含）** | 作者结论是"最优解相同、只是路径不同"——没有意识到共享参数下聚合可恒为常数 |
| **2609.19164** | 明确把 $1/\sigma_q$ 叫 "prompt-level batch weight"，给出 $g_q=(1/s_q)g^0_q-\beta g_{{\rm KL},q}$（式 4），实测 top-25% prompt 占 >60% 质量 | **重加权事实覆盖，抵消无** | 最接近"机制"的表述；但没有"两项相消、drift $\equiv0$、固定点集为整区间" |
| **ICLR 2026 `hm8b9CQQQY`** | PAC-Bayes + SGDM/AdamW + 下界 | **否** | 不涉及 prompt 级归一化 |

### 2.3 我找到的"更强/更一般"同型结果（关键）

把本文定理推到 population 极限（$G\to\infty$，用 population std $\sigma_q$），得到

$$
\mathbb E[g]=\sum_q \frac{1}{\sigma_q}\nabla J_q ,
$$

而 2510.23049 / 2607.00152 已证明该式等价于"对隐式目标 $\sum_q 2\arcsin\sqrt{p_q}$ 做梯度上升"。在镜像对上 $p_1=1-p$，于是

$$
2\arcsin\sqrt{p}+2\arcsin\sqrt{1-p}=\pi\quad(\forall p),
$$

即**聚合隐式目标恒为常数**，漂移对所有 $p$ 为零。这比本文定理更强（不依赖有限 $G$、不依赖 $\delta=0$ 的 $\hat A=0$ 约定），但**完全是已发表表征的两行推论**。

⇒ 这是本审计对 claim 1 最重要的发现：**"更强版本"存在，而且它把本文定理降格为"该推论在有限 $G$ 下的精确实例 + 一个显式反例"**。

### 2.4 判定与风险

- **是否已被明确写出**：在检索范围内 **没有**。OpenAlex / S2 / websearch / arXiv HTML 都没有命中"per-prompt std 导致 pooled gradient 精确为零"或"GRPO 固定点集包含整段次优策略"的陈述。
- **机制是否新**：**不新**。$1/\sigma_q$ 的 prompt 重加权（2609.19164）、聚合目标变成 $\sum2\arcsin\sqrt p$（2510.23049、2607.00152）、"除以 $\sigma$ 改变目标"（2607.00152）都已发表。
- **新颖性**：**显式陈述新，机制旧**。作为"counterexample / cautionary note"是合格的；作为"新的不可能性定理"会被判为**两行推论**。
- **撞车风险：中**（若正确引用 2510.23049 + 2607.00152 并声明"我们把其隐式目标表征推到显式抵消"，风险降到低-中；若不引用，风险高）。

### 2.5 顺带发现的 scope 问题（会影响审稿人观感）

1. 抵消条件是 $\sum_q\kappa_q\nabla J_q=0$，是**余维 1 的等式**，不是开集。因此"fixed point set 是整个区间"只对这**一个问题族**成立，不能推出"一般的 multi-prompt 训练会卡住"。文中"连续伪稳定点"的措辞容易被读成后者。
2. 报告 §5/§8.6 写"任何声称收敛的定理都必须额外假设 $\kappa_q$ 同质或梯度共线"——**过强**。邻域收敛定理（bias 有界 → 收敛到 $O(\mathcal B)$ 邻域）不需要这个假设。正确措辞应是"若要**精确**收敛到 $J$ 的稳定点，必须排除 $\sum_q\kappa_q\nabla J_q$ 与 $\nabla J$ 反向相消"。
3. $\delta>0$ 的 $\Omega(1/\delta)$ 步依赖 drift $=O(\delta)$ 与 $\nabla J=O(1)$ 的对比；这只在该特定构造里成立（其中 raw drift 也 $\sim O(1)$），不宜作为一般结论。

---

## 3. 结果二：global-std 有限步定理

### 3.1 算法层面：已经被提出过（高风险）

| 工作 | 时间 | 做了什么 | 与本算法的关系 |
|---|---|---|---|
| **REINFORCE++ 2501.03262** | 2025-01（v9 2025-11） | 标题即 "Global Advantage Normalization"；附录 A 定理 1 证 local normalization 有偏（$\mathbb E[A_i\mid\epsilon_i]=(1-1/N)\epsilon_i g(\epsilon_i)$）；主张 batch 变大时 "effectively unbiased" | **就是 global-std GRPO（$k>1$ 变体 = group-mean + 全局 std）** |
| ScaleRL 2510.13786 | 2025-10 | batch-level advantage normalization 作为标准组件 | 工程先例 |
| 2601.23135 | 2026-01 | global std 作为对照 baseline（mini-batch-wide std） | 算法先例 + 相反实证 |
| SIGNBALANCE 2609.04063 | 2026-09 | "uses a global scale" | 算法先例（不同动机） |

⇒ **"提出 global-std GRPO"这一表述会被直接打掉。** 报告 §4.1 的算法描述与 REINFORCE++-Baseline 实质相同（group-mean 减法 + 全局 std）。

### 3.2 定理层面：检索范围内无出处，但是平凡推论（低风险 / 低新颖性）

- 2601.23135 的定理清单：3.1（REINFORCE per question）、3.2（GRPO per question）、3.4（REINFORCE mean）、3.5（IS-GRPO mean）。**没有 global-std 定理**；global std 只出现在 Table 1/3、Fig. 2/3、§4.2 的方法清单里（`quotes.md` §2.1）。而且其**实证结论是 per-prompt 更好**（1.1 / 1.8 / 2.6 pp），与"global-std 是修复"的叙事相反。
- REINFORCE++ **无有限步收敛定理**：我核对了 v9 全文（HTML）的完整章节表——Abstract、1 Introduction、2 Background、3 Method、4 Experiments、5 Best Practices、6 Conclusion、References、A "Proof: The GRPO Advantage Estimator is Biased"（仅 Theorem 1）、B "Algorithm Details"、C Acknowledgements。**正文没有任何收敛率/有限步界**；"effectively unbiased" 是论证（附录 A.2），不是定理。
- 2026 年新增的、同样使用**共享/全局尺度**的工作 **STAR-GRPO（2609.36900）** 有定理，但都是**逐点幅度控制**（Theorem 5.1：$\frac1G\sum_i A_i^2\le\bar w_b^2$、$|A_i|\le w_i$）、中心化与 reliability 校准，**没有**优化收敛率或有限步界 → 不构成对 claim 2 定理的覆盖。
- 到目前为止我仍**没有**找到任何"global / batch / 共享尺度归一化"的有限步收敛定理。
- 定理本身 = 已知恒等式 + 常数缩放 + 标准 SGD 界：
  - $(1-1/G)$ 因子：U-stat 2603.01162 明确 "up to LR rescaling $G/(G-1)$"；2607.00152 Prop.1 给出同样的 RLOO 等价；
  - 我的数值复核（检查 D）确认 $\mathbb E[g_{\rm glob}]=(1-1/G)\nabla J/s_{\rm glob}$ 到 $8\times10^{-17}$。
- 因此"定理未被写出"是真的，但它是**两行推论**，审稿人会问"这为什么需要一篇论文"。

### 3.3 唯一实质 delta 及其价值

本文要求 $s_{\rm glob}$ **与当前群组独立**（常数 / 历史 / 独立 pilot）。REINFORCE++ 与 2601.23135 的 std 都**包含当前群组**，所以严格说本文定理不是关于这两个已发表算法的定理，而是关于其理想化变体。

- **理论意义**：把自归一化的 $\mathbb E[1/\hat s]$ 偏差彻底移除，drift 精确等于常数乘 $\nabla J$，于是"无 $1/G^2$ 地板"是干净的。
- **实践意义**：很小。REINFORCE++ 用 1024 样本做全局归一化时，自归一化偏差 $\sim O(1/B)\approx10^{-3}$，本来就可忽略。

⇒ 新颖性定位应为："对**已存在**的 global advantage normalization 给出**干净的有限步刻画**，并指出其**独立性条件**是定理成立的关键"，而**不是**"提出新算法"。

### 3.4 判定与风险

- **算法**：已有 → **撞车风险 高**。
- **定理**：未见 → **撞车风险 低**；**新颖性 低**（平凡推论）。
- 另有一处叙事风险：把 global-std 说成"修复"与 2601.23135 的实证（per-prompt 更好）直接冲突。二者可以共存（本文说的是退化构造下的正确性，不是平均性能），但必须在文中明确"我们不主张平均性能更优"，否则会被当作与实证矛盾的过度声明。

---

## 4. ICLR 2026 投稿 `hm8b9CQQQY`

- **标题/作者/摘要：已核实**（OpenReview forum 页快照，经 websearch 命中；`openreview.net/pdf`、`api2.openreview.net`、`r.jina.ai` 均被 challenge 拦截）。
  - "On Computation and Generalization of Group Relative Policy Optimization"，Yizhou Wang, Yun Fu，ICLR 2026 Submission #12896。
  - 内容：sequential PAC-Bayes–Bernstein 泛化界、TRPO-style return bridge、SGDM/AdamW 非 PL 平稳性 $\tilde O(1/\sqrt K)$、PL rates、信息论下界。
- **正文（定理/假设/常数）：未核实**。
- **与两个新结果的关系**：**无重叠**。它不处理 prompt 级 $1/\sigma$ 重加权，也不处理 global std。唯一冲突是 "first unified theory" 这一**定位**措辞（本文不应使用 "first"）。

---

## 5. 撞车风险矩阵与建议改写

| 主张 | 现状 | 最近先验 | 撞车风险 | 建议措辞 |
|---|---|---|---|---|
| "per-prompt std 在多 prompt 下会精确抵消梯度"（作为**显式反例**） | 未见 | 2510.23049 / 2607.00152（population 隐式目标）；2609.19164（$1/\sigma_q$ 重加权） | 中 | "我们给出该现象的**显式有限 $G$ 反例与整段固定点**；population 版是 [Thrampoulidis et al.] 隐式目标的两行推论（我们在 §X 给出）" |
| "per-prompt std 改变聚合目标 / 难度重加权" | 已发表 | Dr.GRPO（定性）、2607.00152 §6（精确）、2609.19164（命名+实测） | 高 | 只能作为引用，不能作为贡献 |
| "提出 global-std GRPO" | 已发表 | REINFORCE++ 2501.03262 | **高** | 删除"提出"；改为"分析已有的 global advantage normalization" |
| "global-std 有限步 $O(1/\sqrt N)$、无 $1/G^2$ 地板" | 未见（但平凡） | U-stat 的 $(1-1/G)$ 恒等式 + 标准 SGD | 低 | "给出该既有算法的干净有限步刻画，并指出**尺度独立性**是定理成立的关键" |
| "两 context 的有限步分离（$\Omega(1/\delta)$ vs $O(1/\sqrt N)$）" | 未见 | — | 低 | 可作为**主要可发表卖点**（最不容易被归约的部分） |
| "first unified theory" | 被 ICLR 投稿占位 | `hm8b9CQQQY` | 高 | 删掉 "first" |

**最稳的重写**：把论文定位为

> "对**已被提出但缺少理论**的 global advantage normalization（REINFORCE++）给出有限步收敛刻画，并用一个精确反例说明 per-prompt std 在多 prompt 下可以**完全抹掉梯度**（该反例是已发表的 arcsin-surrogate 表征的显式化）。"

这样：claim 1 = 显式化 + 反例（新，风险低-中）；claim 2 = 既有算法的第一个有限步定理（新，但平凡，风险低）。**收益主要在"分离 + 反例"，不在"新算法"或"新定理"。**

---

## 6. 未核实项与局限

1. **ICLR `hm8b9CQQQY` 正文**：未核实（仅标题/作者/摘要）。若其附录含 per-prompt 归一化讨论，结论需更新。
2. **arXiv 检索受限**：本机 IP 对 `export.arxiv.org` / `arxiv.org/search` 返回 429，arXiv 全库**关键词检索不完整**；我用 OpenAlex（title+abstract）、S2 citations、websearch 覆盖作为替代。可能存在未被索引的 workshop 短文/博客已写出同样的抵消例子。
3. **中文/非英语文献**未检索。
4. **REINFORCE++ 的 "effectively unbiased"**：只读了 arXiv v9 的 HTML 全文（附录 A、A.2），未核对其各版本差异。
5. 我**没有**核对 2601.23135 附录 F.5 是否另有 global-std 命题（正文定理清单 + 全文 grep "global" 未见）；若其附录藏有 global-std 定理，claim 2 的"定理未见"需下调。
6. **未做** LLM 规模实验；所有性能相关判断来自文献。

---

## 7. 补充审计（第二轮）：定理 8.1 推广到任意 admissible dispersion

> 本节针对 `proof/08-multi-prompt.md` 新加强的定理 8.1（std → 任意 admissible dispersion）。§2 的结论仍成立，本节**下调**其新颖性并给出更稳的改写建议。

### 7.1 独立复核

`check_dispersion.py` 对 6 种 dispersion（std、mean-abs-dev、range、IQR、median-abs-dev、max-abs-dev）逐动作序列检查，$G=2\ldots6$、$p\in\{0.3,0.5,0.7\}$：

- **全部满足逐序列抵消**（$|g_0+g_1|$ 最大 $4\times10^{-16}$），汇总 drift 到 $10^{-15}$ 量级；
- 退化情形（IQR/MAD 在二元奖励上常为 0）由"$s=0\Rightarrow$ advantage 0"约定吸收，两个 context 的退化事件同步，结论不受影响。

**Axiom 精度**：命题列举的 4 条里，**(1) 排列对称性在证明中完全没用到**（证明只对向量做平移、乘 $-1$、乘正数）。因此实际适用类更大："任意平移不变、正齐次、偶的泛函"。建议改为 3 条，或把 (1) 标为"充分非必要"。

### 7.2 这个一般化在数学上是什么

把 advantage 写成 $\hat A(R)=(R-\bar R\mathbf 1)/s(R)$。定理 8.1 的证明用到的只有：

$$
s(R+c\mathbf1)=s(R),\qquad s(cR)=c\,s(R)\ (c>0),\qquad s(-R)=s(R)
\ \Longrightarrow\ \hat A\big(c(\mathbf1-R)\big)=-\hat A(R).
$$

最后一步正是 $\hat A$ 对 reward **正尺度不变**（$\hat A(cR)=\hat A(R)$）的直接后果：镜像对的 reward 向量是"负的尺度倍数 + 平移"，于是 advantage 精确取负。**这不是一个关于 GRPO 的事实，而是关于"归一化"这个操作的定义性事实**。任何被构造为"两个 prompt 的 reward 互为负的尺度倍数"的例子都会抵消，与 $s$ 的具体形状无关。

### 7.3 已发表到什么程度（关键）

| 工作 | 已发表的定量陈述 | 与本一般化的关系 |
|---|---|---|
| **DGPO / MathForge 2601.20614（ICLR 2026，2026-01）** | **Theorem 1**：std 归一化下，单问题总更新幅度 $\sum_i\lvert\hat A_{{\rm GR},i}\rvert=2G\sqrt{p(1-p)}$——**只依赖正确率 $p$，与 reward 幅度无关**。**Theorem 2**：把分母换成 **MAD** 后 $\sum_i\lvert\hat A_{{\rm DG},i}\rvert=G$，**对任意 reward 成立**（明确声称去掉了二元约束） | **这就是"尺度不变性"的定量定理，而且已经包含 MAD 这一非 std 的 admissible dispersion**。镜像对两 prompt 的 $p$ 相同 ⇒ 总幅度相同 + 方向相反 ⇒ 抵消。审稿人会直接说"定理 8.1 = DGPO Thm 1/2 + 一个对称例子" |
| **STAR-GRPO 2609.36900（2026-09）** | 明写 "for the same quality vector $r=(0,\ldots,0,M)$, ordinary GRPO has one advantage $\sqrt{G-1}$ and $G-1$ advantages $-1/\sqrt{G-1}$, **independently of $M>0$**"；并把 "**common-scale cancellation**" 命名成需要修的失效模式；同时采用 **minibatch-shared scale** | 尺度不变性 + 抵消已被点名；且它已经在用"共享尺度"作为修复（对 claim 2 也是新的算法先例） |
| **2609.19164** | 式 (4) 写成**任意** $s_q$：$g_q=(1/s_q)g^0_{R,q}-\beta g_{{\rm KL},q}$；$1/s_q$ 是 "prompt-level batch weight" | "任意尺度分母 ⇒ prompt 权重 $1/s_q$" 已是通用写法；其 MaxNorm、p90、Huber、MAD **在固定下界 $\tau$ 未激活时**都落在 admissible 类里 ⇒ **定理 8.1 正好覆盖它提出的整族"稳健尺度"修复**（这是本一般化唯一有价值的落点）。注意 $\tau$ 激活时 $s_q\equiv\tau$ 破坏正齐次性，定理不覆盖 |
| **MO-GRPO（TACL 2026）** | 正仿射不变性（positive affine invariance）作为卖点 | 同一不变性在别处已被当作性质使用 |
| 2510.23049 / 2607.00152 | std 专属的 arcsin 表征 | 只覆盖 std；**不覆盖**一般 $s$。这是本一般化相对 §2.3 的唯一"增量" |

**检索结论：没有找到"任意 scale-equivariant / dispersion 归一化的精确抵消/不可能性"的成文结果。**（查询见 `queries.md` §6。）但它的两个组成部件——(i) 归一化使 advantage 对 reward 正尺度不变、(ii) 该不变性导致 per-question 更新幅度与 reward 幅度脱钩——都已发表，且 (ii) 有比本文更强的闭式（DGPO Thm 1/2）。

### 7.4 判定

- **数学**：正确，且比 std 版更容易证明（两行）。
- **新颖性**：**低于 std 版**。std 版至少绑定 GRPO 的具体形式与 arcsin 表征；一般版是"归一化的定义 + 一个为此定制的对称例子"，属于**同义反复**（tautology）级别。
- **撞车风险**：**低**（没有成文的反例），但**"被判为 trivial"的风险高**。
- **叙事副作用（重要）**：一般化之后，论文不能再暗示"std 有问题"。定理 8.1 成立说明**问题不在 std，而在"per-prompt 尺度等变 + 共享参数 + 两个 prompt 梯度反向"这三件事同时出现**。这其实是更正确、更有力的结论，但需要改写叙事；若仍以"per-prompt std 归一化是错的"为主线，一般化会自相矛盾。

### 7.5 可以真正加强的地方（建议给主 agent）

把"任意 admissible dispersion"从**卖点**降为**注记**，改用下面这个二分法做主结论（它是定理 8.1 的正确抽象，且**同时**给出修复的刻画）：

> **命题（per-prompt 等变 vs 公共尺度）** 设 $\hat A_q=(R_q-\bar R_q\mathbf1)/s_q$。
> (i) 若 $s_q$ 是**逐 prompt、尺度等变**的（admissible dispersion），则在镜像构造下两个 context 的梯度精确相消，drift $\equiv0$；
> (ii) 若分母是**与 prompt 无关的公共尺度**（$s_q\equiv s$，$s$ 可以是当前 batch 的统计量、甚至随机），则 $g_0+g_1\propto(1-c)\,(1/G)\sum_i(X_i-\bar X)S_i\neq0$（$c\neq1$），**不会相消**。

我复核了 (ii)：即使 $s$ 依赖当前 batch（REINFORCE++ 的做法），抵消也不发生——**独立性只对 drift 恒等式 $(1-1/G)(1/s)\nabla J$ 必要，对"逃出抵消"并不必要**。数值上，取 $s$ 为两 prompt 合并后的 batch std：$G=4,p=0.5,c=10$ 时 drift $=+0.421$；$G=6,p=0.5$ 时 $+0.467$；$G=6,p=0.3,c=3$ 时 $+0.332$（均远非零，`check_dispersion.out`）。这个区分比"必须独立"更精确，也能顺手解释为什么实践中 batch-level 归一化"看起来没问题"。

这样写的好处：一般化不再是"定理变大"，而是"**把失败条件与修复条件同时精确化**"——这才是审稿人会认的增量。

---

> **第三轮审计见 `paths/path-F2.md`**（缺陷律、精确有限 $G$ 公式、有限步下界）。一句话：缺陷律与有限 $G$ 公式"部分新"（新陈述、旧机制，两行可推），**有限步下界在检索范围内无先验**，是三条里唯一没有近似撞车的结果——但它是 estimator-class 的预算界而非 minimax 下界，建议改称呼并配实测标度。
