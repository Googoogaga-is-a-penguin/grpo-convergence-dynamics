# Path F — 检索记录（queries）

审计人：path-f-novelty（独立新颖性审计，group `grpo-review2`）
日期：2026-10-31
工作目录：`/dat/projects/rl/grpo`（产出：`paths/path-F.md`、`paths/path-F/`）

## 0. 目标

只判定两件事的原创性，不复述本文：

1. **精确抵消定理**（two-context，$\mathrm{drift}\equiv0$，$\nabla J=-4.5$，任意 $G$、$p$、$\delta=0$）
2. **global-std 有限步定理**（独立全局尺度 $s_{\rm glob}$，$\mathrm{drift}=(1-1/G)(1/s_{\rm glob})\nabla J$，$O(1/\sqrt N)$，无 $1/G^2$ 地板）

## 1. 已读本地材料

| 文件 | 用途 |
|---|---|
| `report.md` | 新版报告：§3 精确抵消、§4 global-std、§8 对照表、§9 局限 |
| `proof/08-multi-prompt.md` | 两个主结果的证明（定理 8.1/8.4/8.5） |
| `review.md` | 旧审查（S1、ICLR 投稿 `hm8b9CQQQY` 线索） |
| `literature/*.txt` | Dr. GRPO 2503.20783、2601.23135、2601.08521、TIC 2508.02833、GMC 2610.01896、U-stat 2603.01162、2607.23364、2606.29238、hidden_bias 2601.05002 |
| `experiments/verify_cancellation.py` | 项目自带的枚举脚本（我另写独立脚本复核，见 §2） |

## 2. 独立复核脚本

`paths/path-F/check_novelty_math.py`（numpy，独立重写，不 import 项目代码）：

- A：对 c ∈ {10, 3, 1, 0.1}、G ∈ {2..6}、p ∈ {0.2, 0.5, 0.8} 穷举 2^G 个动作序列，
  确认 drift ≡ 0（1e-17 量级），∇J = 0.5(1−c) ≠ 0。**顺带发现：抵消对任意 reward 尺度 c 成立，
  不是 c=10 的巧合**（κ_q ∝ 1/c 与 ∇J_q ∝ c 相消）。
- B：`2asin√p + 2asin√(1−p) ≡ π`（最大偏差 3.5e-12）。
  **这是 population 版的更强结论：镜像对的 GRPO 隐式目标恒为常数**，见 path-F.md §2.3。
- C：population drift = Σ_q (1/σ_q)∇J_q，对任意 c 恒为 0。

输出：`paths/path-F/check_novelty_math.out`

## 3. 检索渠道与状态

| 渠道 | 状态 | 备注 |
|---|---|---|
| OpenAlex `api.openalex.org/works?search=` | ✅ 200 | 无 key，共享日额度；返回 abstract_inverted_index，可重建摘要 |
| Semantic Scholar Graph API | ⚠️ 部分可用 | 单篇 paper / citations 端点可用；`/paper/search` 频繁 429 |
| arXiv API `export.arxiv.org/api/query` | ❌ 429 | 本机 IP 被限流（多轮重试仍 429，含 `arxiv.org/search`） |
| arxiv.org HTML 全文（`/html/<id>vN`） | ✅ | 但仅按 id 直取；列表页 429 |
| websearch（集成搜索引擎） | ✅ | 主要发现来源之一（能命中 arXiv HTML 全文片段） |
| OpenReview `api2/api` + `/pdf` | ❌ 403 challenge / 验证码 | 含 `r.jina.ai` 代理也失败 |
| OpenReview 搜索页快照 | ✅ | 通过 websearch 命中 `openreview.net/forum?id=hm8b9CQQQY` 的标题+完整摘要 |
| OpenReview `forum?id=...`（jina 代理） | ❌ | 落到 `/challenge` |

## 4. 关键词（英文原样记录）

### 4.1 精确抵消 / per-prompt 归一化

1. `GRPO per-prompt standard deviation normalization gradient cancellation multi-prompt bias theorem`
2. `GRPO standard deviation normalization "reweighted objective" prompt weight 1/sigma "does not vanish" multi-prompt bias theorem`
3. `GRPO advantage normalization creates spurious stationary points fixed point suboptimal "not a stationary point" theorem 2026`
4. `GRPO "arcsin" surrogate objective "flat" OR "constant" mirror prompts cancellation zero gradient counterexample`
5. OpenAlex: `GRPO normalization bias`、`per-prompt standard deviation reward normalization`、`advantage normalization policy gradient bias`

### 4.2 global-std

6. `"GRPO" "global standard deviation" OR "batch-level normalization" convergence guarantee theorem arXiv 2026`
7. `REINFORCE++ global advantage normalization batch-level reward normalization convergence analysis arXiv 2501.03262`
8. OpenAlex: `GRPO global standard deviation`、`group relative policy optimization convergence`

### 4.3 引用/被引

9. Semantic Scholar citations of `arXiv:2601.23135` → 12 条，全部列为标题核对（见 sources.tsv）。
10. `Thrampoulidis GRPO "2 arcsin" surrogate reward Pass@K variance stabilizing transform RLOO theorem`

### 4.4 ICLR 2026 投稿

11. `openreview hm8b9CQQQY ICLR 2026 GRPO convergence`
12. `"hm8b9CQQQY"`
13. `"multi-iteration statistical and computational guarantees for GRPO with function approximation" ICLR 2026` ← **命中标题与完整摘要**

## 5. 关键判定用到的全文位置（本地 txt 行号）

| 论文 | 行号 | 内容 |
|---|---|---|
| 2503.20783 | 562–570 | difficulty bias 的定性表述 |
| 2601.23135 | 41, 530–532, 500–505 | global std 只是 empirical baseline；per-prompt 更强的实证结论 |
| 2601.23135 | 361–400, 451–480 | 定理 3.1/3.2/3.4/3.5 的对象是 per-question / REINFORCE / IS-GRPO，无 global-std 定理 |
| 2601.08521 | 128–170 | 定理 1：Â 相对 A=r−p 的偏差，按 p_t ⋚ 0.5 变号；条件在 S={1≤R≤G−1} |
| 2508.02833 (TIC) | 193–201 | 明确采用 non-normalized 变体，不做 std 分析 |
| 2610.01896 (GMC) | 33–39 | group rescaling 的 bias 随 G→∞ 消失；与 std 归一化无关 |
| 2603.01162 (U-stat) | 455–465, 517 | 主分析省略 reward normalization，附录补 |
| 2501.03262 (REINFORCE++) | 附录 A 定理 1 | E[A_i|ε_i]=(1−1/N)ε_i g(ε_i) ≠ ε_i：本地归一化有偏 + 全局归一化算法 |

## 6. 第二轮（admissible dispersion 一般化）

14. `"scale-invariant" OR "scale-equivariant" advantage normalization policy gradient theorem GRPO per-prompt reward scale invariance`
15. `GRPO robust scale denominator MAD IQR range advantage normalization theory per-prompt weight arbitrary dispersion`
16. `MathForge DGPO "mean absolute deviation" GRPO difficulty-balanced arXiv ICLR 2026 question-level normalization constant update magnitude`
17. `"advantage normalization" invariant positive affine reward transform "same update" per-prompt scale cancellation general normalizer theorem`
18. 直取全文：`arxiv.org/html/2601.20614v1`（DGPO）、`arxiv.org/html/2609.36900v1`（STAR-GRPO）

新增结论：未找到"任意 admissible dispersion 的精确抵消"成文结果；但发现两条强先验——DGPO 定理 1/2（尺度不变的闭式幅度）与 STAR-GRPO（"independently of M>0" + "common-scale cancellation"）。见 quotes.md §13–14。

## 7. 第二轮：global-std 有限步定理的复核

19. 复核 REINFORCE++ v9 全文 HTML 的章节表：Abstract / 1–6 / References / A（Theorem 1，偏差）/ B（算法细节）/ C（致谢）——**无收敛定理**。
20. 复核 STAR-GRPO 定理清单：Thm 3.1（可辨识性）、Thm 5.1（幅度控制）、Thm 5.3（reliability 校准）、Cor 5.4（初始影响上界）——**无有限步收敛率**。
21. 复核 2601.23135 定理清单：3.1/3.2/3.4/3.5——无 global-std 定理。

## 8. 第三轮（缺陷律 / 有限 $G$ / 有限步下界）

22. `GRPO per-prompt normalization finite-step lower bound step budget Omega(1/epsilon) advantage normalization bias smoothing`
23. `"lower bound" group relative policy optimization sample complexity normalization bias 2026 arXiv theorem`
24. `"sigma^alpha" OR "power normalization" advantage GRPO "alpha" interpolate normalized unnormalized critical exponent reward scale`
25. OpenAlex: `GRPO lower bound sample complexity normalization`、`advantage normalization bias epsilon smoothing order`、`group relative policy optimization impossibility normalization`、`biased stochastic gradient lower bound step size`
26. S2 被引全量核对：2601.20614（28 条）、2609.19164（1 条）、2607.00152（2 条）——**无任何下界工作**。
27. 直取摘要：`arxiv.org/abs/2610.06861`（GA-GRPO）、`2510.08539`、`2602.05548`、`2604.06298`、`2610.06993`。

结论：未找到 per-prompt 归一化的有限步/样本复杂度下界；未找到一般 $w$ 的缺陷律；未找到两 prompt 混合的路径wise 公式。
