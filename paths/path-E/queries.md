# path-E / queries.md — 检索记录（可复现）

所有命令都在 `/dat/projects/rl/grpo/paths/path-E/raw/` 下执行。脚本：`raw/ax.py`。

```bash
# 用法
python3 ax.py id   "2402.03300,2508.02833"  40
python3 ax.py search 'abs:"GRPO" AND abs:"convergence"' 40
```

> 环境注意：本机 `http://export.arxiv.org` **不可达**，必须用 `https://`。`ax.py` 已用 https 且带 4 次重试。
> Crossref：`https://api.crossref.org/works?query.bibliographic=...`（需带 User-Agent）。
> DBLP `https://dblp.org/search/publ/api` 在本环境返回空 body，**未能使用**；经典文献改用 Crossref + websearch 交叉核验。

---

## 0. 输入材料（已由主 agent 预置，未重新检索）

`/dat/projects/rl/grpo/literature/` 下已有：`2402.03300`, `2503.14476`, `2503.20783`, `2601.23135`, `2606.29238`, `2607.23364`, `2610.01896`, `tic.pdf`(=2508.02833), `ustat.pdf`(=2603.01162), `hidden_bias.pdf`(=2601.05002)。

---

## 1. arXiv id_list 批量核验（15 个 id，全部命中）

```bash
python3 ax.py id "2402.03300,2508.02833,2603.01162,2610.01896,2606.29238,2607.23364,2509.24203,2601.23135,2601.05002,1707.06347,1502.05477,2005.12729,2402.14740,2503.20783,2503.14476" 40
```

结果：15/15 命中。注意 `2508.02833` 最新版已是 **v7 (2026-10-05)**，标题从 "TIC-GRPO: …" 保持；`2610.01896` 标题为 "Asynchronous LLM Post-Training: Group-Mass Capping and Convergence Analysis"（**不是** "GMC-GRPO"；GMC 是方法名）。

| 查询 | 命中数 | 关键命中 |
|---|---|---|
| 上述 id_list | 15 | 全部 |
| `id 2601.05002` 单独复核 | 1 | "On the Hidden Objective Biases of Group-based Reinforcement Learning" |

---

## 2. GRPO 收敛性专向检索（核心）

| # | 查询式 | 命中数 | 备注 |
|---|---|---|---|
| G1 | `all:"GRPO" AND all:"convergence"` (40) | 40 | 绝大多数是应用/变体，非理论 |
| G2 | `abs:"GRPO" AND abs:"global convergence"` | **0** | ★ 阴性 |
| G3 | `abs:"GRPO" AND abs:"almost sure"` | **0** | ★ 阴性 |
| G4 | `abs:"GRPO" AND abs:"stochastic approximation"` | **0** | ★ 阴性 |
| G5 | `abs:"GRPO" AND abs:"stationary point"` | 3 | 2610.06861, 2604.19857, 2610.25725（均非 GRPO 收敛证明） |
| G6 | `ti:"GRPO" AND (ti:"converge" OR ti:"convergence" OR ti:"theory" OR ti:"provable")` | 3 | 2508.02833, 2607.21626(实证/连续控制), 2610.06861 |
| G7 | `abs:"group relative policy optimization" AND abs:"convergence rate"` | 3 | 2510.10767, 2510.01037, 2601.23135 |
| G8 | `abs:"group-relative" AND abs:"convergence"` | 20 | 噪声大；唯一相关 2602.06554 (SeeUPO) |
| G9 | `abs:"GRPO" AND abs:"variance" AND abs:"gradient estimator"` | **0** | 阴性 |
| G10 | `abs:"group relative policy optimization" AND abs:"theoretical"` (25) | 25 | 人工筛出 2603.01162, 2601.05002, 2507.19555, 2510.18924 |
| G11 | `abs:"GRPO" AND abs:"ODE"` (20) | 20 | 全是 flow-matching GRPO（ODE=常微分方程），**零相关** |
| G12 | `abs:"critic-free" AND abs:"ODE method"` | **0** | 用来追查一条 websearch 摘要的可疑线索，追到 2608.15359 后排除 |

**结论**：截至 2026-10-31，arXiv 上**没有**任何论文在标题/摘要层面声称 GRPO 的 a.s. 收敛或全局收敛。

---

## 3. PPO / clipping 理论

| # | 查询式 | 命中数 | 关键命中 |
|---|---|---|---|
| P1 | `all:"PPO" AND all:"clipping"` (30) | 30 | 2512.16565, 2312.12065, 2610.10273, 2110.13799, 2202.00079 |
| P2 | `all:"proximal policy optimization" AND all:"global convergence"` | 6 | 2512.16565 ★, 1906.10306, 2312.12065, 2110.13799 |

追加核验：`id 1707.06347,1502.05477,2005.12729` → 3/3 命中。

---

## 4. 策略梯度全局收敛

| # | 查询式 | 命中数 | 关键命中 |
|---|---|---|---|
| C1 | `ti:"Global Convergence Rates of Softmax Policy Gradient"` | 1 | 2005.06392 (Mei et al.) |
| C2 | `ti:"On the Theory of Policy Gradient Methods"` | 1 | 1908.00261 (Agarwal et al.) |
| C3 | `au:"Bhandari" AND au:"Russo"` | 3 | 1906.01786 ★, 2007.11120, 1806.02450 |
| C4 | `ti:"Policy Gradient Methods for Reinforcement Learning with Function Approximation"` | 1 | 仅命中 1706.06643（Thomas & Brunskill），Sutton 2000 无 arXiv → 走 NeurIPS 页面 |
| C5 | `abs:"lower bound" AND abs:"policy gradient" AND abs:"convergence"` (25) | 20 | 2102.11270 ★（指数下界）, 2105.06072 |
| C6 | `ti:"policy gradient" AND ti:"lower bound"` | 1 | 2610.03165（方差缩减 PG 的样本复杂度下界） |
| C7 | `all:"approximately optimal approximate reinforcement learning"` | 0 | Kakade-Langford 无 arXiv → 走 Berkeley 课程镜像 |

> **关于"Bhandari & Russo 2024 lower bound"**：任务书里这样写，但实际检索显示 Bhandari–Russo 是**上界/景观结果**（1906.01786 Thm 1 无次优稳定点 + Thm 2 梯度支配）；
> 真正的 softmax PG **下界**是 Li, Wei, Chi, Gu 2021（2102.11270, Thm 1，指数时间）。
> 另有一篇 Mei et al. 2021（2105.06072）给非均匀 Łojasiewicz 条件下的 $\Omega(1/t)$ 下界。
> 本文件按事实修正：上界引 Bhandari–Russo，下界引 Li et al. 2021（并注 Mei et al. 2021 为可选）。

---

## 5. 随机逼近 / 非凸优化

arXiv 只覆盖 Bottou 2018 与 Ghadimi–Lan 2013；其余为书籍/期刊，走 Crossref + websearch。

| # | 查询 | 结果 |
|---|---|---|
| S1 | Crossref `Robbins Monro 1951 stochastic approximation method` | DOI 10.1214/aoms/1177729586, Ann. Math. Statist. 22(3), 1951-09 ✓ |
| S2 | Crossref `Robbins Siegmund 1971 convergence theorems almost supermartingales` | DOI 10.1016/B978-0-12-604550-5.50015-8, pp.233-257, 1971 ✓ |
| S3 | Crossref `Kushner Yin Stochastic Approximation and Recursive Algorithms` | 命中 1997 初版 DOI 10.1007/978-1-4899-2696-8；2003 二版由 websearch 多源确认（Springer, Applications of Mathematics 35）✓（书） |
| S4 | Crossref `Borkar Stochastic Approximation A Dynamical Systems Viewpoint` | DOI 10.1007/978-981-99-8277-6（2023 版，Texts and Readings in Mathematics）✓ |
| S5 | websearch `Borkar Theorem 2.1 …` → Springer Ch.2 页面 | 逐字取到 Thm 2.1 陈述 ✓ |
| S6 | Crossref `Optimization methods for large-scale machine learning` | DOI 10.1137/16M1080173, SIAM Review 60(2):223-311 ✓ |
| S7 | Crossref `Stochastic first- and zeroth-order methods for nonconvex stochastic programming` | DOI 10.1137/120880811, SIAM J. Optim. 23(4):2341-2368 ✓ |
| S8 | arXiv `id 1606.04838,1309.5549` | 2/2 ✓（用于逐字核对 Thm 4.8–4.10 / Thm 2.1） |

---

## 6. Baseline / 方差缩减

| # | 查询 | 结果 |
|---|---|---|
| B1 | `ti:"Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning"` | **0**（JMLR，无 arXiv）→ websearch 定位 jmlr.org/papers/volume5/greensmith04a，vol 5, pp.1471-1530 ✓ |
| B2 | `id 2402.14740` | 1/1 ✓（RLOO） |
| B3 | `ti:"Buy 4 REINFORCE Samples"` | **0**（ICLR 2019 workshop，无 arXiv）；**未独立核验**，仅在正文提及其为 RLOO 源头，不列入 sources.tsv |
| B4 | `abs:"leave-one-out" AND abs:"baseline" AND abs:"policy gradient"` | 4，无新增关键文献 |

---

## 7. 长度 / credit 偏差

| # | 查询式 | 命中数 | 关键命中 |
|---|---|---|---|
| L1 | `abs:"length bias" AND abs:"GRPO"` | 6 | 2607.23364 ★, 2601.03703, 2510.06870, 2602.05261 |
| L2 | `abs:"token-level" AND abs:"credit assignment" AND abs:"policy gradient"` | 5 | 2606.29238 ★, 2605.21467 ★ |
| L3 | `abs:"group relative" AND abs:"policy gradient" AND abs:"convergence"` | 10 | 噪声大 |

`2503.20783`(Dr.GRPO) 与 `2503.14476`(DAPO) 为预置材料。

---

## 8. 追查链条（记录一次假阳性排查）

websearch 命中一条片段：

> "…GRPO), a ranking-augmented, critic-free policy gradient method employing a … stochastic recursion converges by the ODE method. We further derive …"

排查过程：
1. `abs:"critic-free" AND abs:"ODE method"` → 0。
2. `abs:"group relative" AND abs:"ranking"` → 命中 **2608.15359** "Ranking-Augmented On-Policy Optimization with Adaptive Advantage-Normalization for Constrained Control"（A-GRPO，eess.SY）。
3. 下载 `papers/2608.15359.pdf` 并 grep `ODE method|stochastic recursion|Borkar`：只在相关工作里引用了 Borkar 的书（ref [34]），**本文没有 ODE 收敛定理**；其定理是 advantage separation（Thm 1）与对偶变量有界性（Thm 2）。

→ **假阳性，非撞车。**

---

## 9. 其它 websearch（用于确认"是否有人已证 GRPO 全局收敛"）

| 查询 | 结论 |
|---|---|
| `GRPO convergence proof global optimum almost sure 2026 arXiv "group relative policy optimization" theoretical guarantee` | 只回到 2603.01162 / 2610.01896 / 2504.19599，无新证据 |
| `"GRPO" "converges" theorem stochastic approximation stationary point 2025 2026 paper` | 回到 2603.01162、Mroueh 的 OpenReview 版（WARDS）、以及上条假阳性 |
| `"ranking-augmented" "critic-free" policy gradient GRPO stochastic recursion ODE method convergence arxiv` | 只回到 ResearchGate 聚合页（假阳性源头） |

---

## 10. 抽取与核验命令

```bash
# PDF -> text（保留双栏布局，便于按列阅读）
pdftotext -layout in.pdf out.txt

# 双栏交错严重时，按页 + raw 模式抽取
pdftotext -f 6 -l 7 -raw in.pdf -

# 批量下载
for id in 2512.16565 2312.12065 ...; do
  curl -sL -m 90 -A "Mozilla/5.0 (research)" "https://arxiv.org/pdf/$id" -o "$id.pdf"
done
```

**已知抽取失败**（`quotes.md` 中标 `[S]`）：
- `papers/kakade2002.pdf`：Type3 字体，`pdftotext -layout/-raw/-nopgbrk` 与 `pypdf`（未安装）均不可用。
- `projecteuclid.org` RM1951 页面：返回 1166 字节 JS 壳，无正文。
- `ndl.ethernet.edu.et` 的 Kushner–Yin 扫描件：下载超时（>110s）。

---

## 11. 总计

| 类别 | 检索式 | 命中（人工相关） |
|---|---|---|
| arXiv id_list 核验 | 4 次批量 | 21 篇 |
| arXiv 关键词检索 | 32 条 | 计入 43 篇 |
| Crossref | 8 条 | 6 篇 |
| websearch | 8 条 | 5 篇（含 2 条用于证伪） |

最终 `sources.tsv`：**39 条**（其中 `verified=yes` 35 条，`partial` 4 条，`no` 0 条）。
