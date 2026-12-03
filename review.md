# GRPO 收敛性报告：独立复审

- **审查对象**：`/dat/projects/rl/grpo`（`report.md`、`proof/01–09`、`experiments/`、`paths/`、`literature/`）
- **审查日期**：2026-10-31
- **审查方式**：逐节阅读 + 独立重写数值脚本复算（不 import 仓库代码）+ arXiv API / OpenAlex / Semantic Scholar 文献检索 + 本地 PDF/HTML 对照
- **审查口径**：只评价“作为研究贡献”的价值；写作、排版、目录组织不在评价范围内
- **说明**：旧版 `review.md` 的 S1（多 prompt 时 $\kappa_q$ 不是标量）已被当前报告 §0/§1.1 修正；本复审针对修正后的版本

---

## 0. 结论摘要

| 维度 | 评价 |
|---|---|
| 数学正确性 | **高**。主要定量结论我均独立复算通过；未发现符号或常数错误 |
| 新颖性 | **低–中**。机制与算法都有先例；真正没有先验的是有限步预算标度与 $K\ge3$ 反学习 |
| 工程可复现性 | **好**。脚本无外部依赖，数值与报告一致 |
| 文档诚实度 | **高**。报告主动披露了二值 reward 限制、2601.23135 的相反实证、GradAlign 的同类反例 |
| 作为主会论文 | **当前形态不可投**；修掉过度声明并补真实实验后可考虑 workshop / 短文 |
| 作为内部资料 | **有价值**。建议保留，作为“归一化动力学”的诊断文档与后续论文的引理库 |

三条最重要的话：

1. **“per-prompt std 会改变隐式目标、按 $1/\sigma_q$ 重加权 prompt”是已发表结论**，不是本文首次发现；2607.00152 的 Theorem 1 已给出任意维、任意 $G$、任意二值 prompt 的精确有限 $G$ 恒等式，2510.23049 已给出 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ 的 population 目标。
2. **镜像对上的精确零 drift 是上述 arcsine 表征的两行推论**：$2\arcsin\sqrt p+2\arcsin\sqrt{1-p}=\pi$。报告没有找到明文写出这一点，这是它最干净的“新反例”；但审稿人可以直接把它归约为已知结论。
3. **真正没有找到先验的是两件事**：有限步预算标度 $H=\Theta(1/\delta)$ / $\Theta(1/\delta^2)$，以及 $K\ge3$ 的量化反学习（期望 $J$-progress 为负）。前者证明初等，后者是特定有理数例子；两者都还不足以单独撑起一篇主会论文。

---

## 1. 独立复算

我没有调用仓库的 `experiments/` 代码，另写了纯 numpy/枚举脚本（`/tmp/opencode/grpo_check.py`），结果如下。

| 检查 | 设定 | 我的结果 | 与报告对照 |
|---|---|---|---|
| 精确抵消 | 两 action 镜像对，$\delta=0$，$G=2,3,5,8$，$p=0.3,0.5,0.7$ | 每个 context 的 $\mathbb E[g_q]=\mathbb E[s_X]$；平衡混合 pooled 为 0；$\nabla J\ne0$ | ✅ 一致 |
| 加法平滑闭式 | $G=2,3,8$，$\delta=10^{-2},10^{-4}$，$c=10$ | 直接枚举与公式 $\mathbb E[g]=-\frac12(c-1)\delta\mathbb E[\frac{s_X^2}{(s_X+\delta)(cs_X+\delta)}]$ **逐位相同**（12 位小数） | ✅ 一致（定理 4.1d） |
| 有限步预算 | Euler $p$-动力学，$G=8,c=10$，$p:0.5\to0.4$ | $H\delta=0.9329/0.9132/0.9112$（$\delta=10^{-2}/10^{-3}/10^{-4}$） | ✅ 与报告 0.933/0.913/0.911 一致 |
| $K=3$ 反学习 | $\pi=(0.131,0.752,0.117)$，$r_0=(0.087,0.875,0.981)$，$r_1=1-10r_0$，$G=2$ | $\langle\nabla J,g\rangle/(A\delta)=-0.0194/-0.0299/-0.03118$，收敛到约 $-0.0312$ | ✅ 与报告 $C=-0.0313$ 一致 |
| 非保守 curl | 单 prompt、$r=(1,0,1/2)$、$\pi=(1/2,1/4,1/4)$、$G=8$ | 数值 $0.0479677137$；公式 $C/(256(11/64)^{3/2})=0.0479677139$ | ✅ 一致 |

**结论**：报告的核心代数与数值是可信的。需要注意的一个口径问题是：§6.3 的 $H$ 表（$105.3,1032,1.03\times10^4$）是 **population/群组独立权重** 版本，而定理 4.1d 的 $H\delta=0.933/0.913/0.911$ 是 **sample std** 版本；两者不要混用。报告在文字上区分了，但表格相邻，读者容易误读。

我没有逐行核对 `proof/03-sa.md` 的随机逼近细节；这部分是标准 Borkar/Kushner–Yin 套用，风险主要不在正确性，而在“是否值得作为贡献”。

---

## 2. 文献审计

### 2.1 机制：已发表

| 工作 | 已给出的东西 | 与本文的关系 |
|---|---|---|
| Dr. GRPO（2503.20783，COLM 2025） | per-prompt std 的 question-level **difficulty bias**；移除 std | 本文的定性前身；没有精确抵消、没有固定点陈述 |
| 2601.23135（2026） | 把 population std 解释为**局部曲率/自适应梯度**；证明 GRPO 比 unnormalized REINFORCE 有更好收敛率；IS-GRPO 用 prompt 重加权修复偏差；**1.5B 实验显示 per-prompt normalization 优于 global normalization** | 与本文“归一化结构性错误”的叙事**方向相反**；本文只声称 mirror-pair worst-case，不矛盾，但必须显著披露 |
| 2510.23049（TMLR 2026） | $K=1$ GRPO（up to clip）等价于对 surrogate reward $2\arcsin\sqrt\rho$ 的 RLOO；population 隐式目标 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ | **本文精确抵消的最强先验**：镜像抵消是该目标的两行推论 |
| 2607.00152 | **Theorem 1**：任意维、任意 $G$、任意二值 prompt 的精确有限 $G$ 恒等式；明确写出 $1/\sigma$ 就是 difficulty bias，删除 $\sigma$ 把目标从 $\arcsin p$ 变回 $p$ | 比本文定理 3.5 更强；本文的“新”只剩两 prompt 耦合 + 混合系数 |
| 2503.06639 | mean+variance calibration 诱导 weighted contrastive loss；最优策略有显式形式；成功概率递推 | 又一条“归一化改变隐式目标”的已发表路径 |
| 2609.19164 | 明确把 $1/\sigma_q$ 命名为 “prompt-level batch weight”，给出 $g_q=(1/s_q)g^0_{R,q}-\beta g_{KL,q}$（式 4），实测 prompt 权重集中度 | **重加权事实已被命名并定量**；本文没有“漂移恒为零”的反例 |
| 2602.05548 | GRAE 的 implicit advantage symmetry：正确/错误轨迹权重严格对称 | 本文缺陷律的机制先例；本文不声称首次观察到 advantage symmetry |

### 2.2 精确抵消：新反例，旧机制

报告定理 3.3 的推导本身是干净的：

$$
\nabla J_1=-c\nabla J_0,\qquad \sigma_1=c\sigma_0,\qquad \nabla J=(\mu_0-c\mu_1)\nabla J_0,
$$

于是对与群组无关的 $w_q$，

$$
\mathbb E[g]=\left(1-\frac1G\right)(\mu_0w_0-c\mu_1w_1)\nabla J_0=\left(1-\frac1G\right)\frac{D}{B}\nabla J.
$$

取 $w_q=1/\sigma_q$、$\mu_0=\mu_1$，分子 $\mu_0-\mu_1=0$，而 $\nabla J\propto 1-c\ne0$，故精确零 drift。这个计算正确，但它是“$1/\sigma$ 重加权”的直接后果，不是新机制。

**关键风险**：在 population 极限下，per-prompt std 的聚合目标就是 $\sum_q 2\arcsin\sqrt{p_q}$；镜像对 $p_1=1-p$ 给出 $2\arcsin\sqrt p+2\arcsin\sqrt{1-p}=\pi$，目标恒为常数。这个推导比本文的有限 $G$ 版本更强、更短，而且是已发表表征的两行推论。审稿人完全可以用这一句话把定理 3.3 降格为“该推论在有限 $G$ 下的精确实例 + 一个显式反例”。

因此：**作为 counterexample / cautionary note 合格；作为“新的不可能性定理”会被判为两行推论。**

### 2.3 真正没有先验的部分

| 结论 | 检索结果 | 评价 |
|---|---|---|
| 有限步预算 $H=\Omega(1/\delta)$、$\Theta(1/\delta^2)$，含双边常数（定理 4.1d/4.1e） | 未找到直接先验；最近的 2602.11128 是 time-to-target prompt weighting，2510.08539 是 gradient gap 与步长阈值，对象不同 | **算新**；但证明是“drift 有界 ⇒ 总进展有界”的初等推论，非平凡处只在 $|D|$ 的精确标度 |
| $K\ge3$ 量化反学习（定理 4.1f，精确有理数证书） | 未找到直接先验；GradAlign（2602.21492）Appendix C.3 只到“expected normalized gradient 不是 $\nabla J$ 的标量倍” | **全文最强的新点**；但构造特殊，且“反学习”是有限 $\delta$ 的渐近结论 |
| 条件化正向前进（定理 4.1g/4.1h） | 未找到直接先验 | 技术上是 4.1f 的补集；价值取决于 $C>0$ 在实际中有多常见（未验证） |
| global-std 的 $O(1/\sqrt N)$ 定理 | 未找到“global/batch/shared scale 归一化”的有限步收敛定理 | **定理未写出，但算法已存在**；定理本身是常数缩放 + 标准 SGD 界，两行 |

### 2.4 算法先例：global-std 不是新算法

- **REINFORCE++（2501.03262）**：标题就是 “Global Advantage Normalization”，附录 A 定理 1 已证 local normalization 有偏，并论证 batch 变大时 “effectively unbiased”。
- **ScaleRL（2510.13786）**：batch-level advantage normalization 作为标准组件。
- **SIGNBALANCE（2609.04063）**：保留符号、使用 global scale。
- **2601.23135**：把 global std 作为 empirical baseline。

因此，“提出 global-std GRPO”这一表述会被直接打掉。本文能声称的只是“global-std 的有限步定理”，而且该定理要求 $s_{\rm glob}$ 与当前群组**独立**；REINFORCE++ 与 2601.23135 的 global std 都包含当前群组，严格说定理不是关于这两个已发表算法的，而是关于其理想化变体。

### 2.5 其它需要修正的引用

- 报告 §9 把 **2601.10201** 标为 “Binary-reward standardization”。该文实际标题是 *Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization*；其摘要确实写了“for binary verifier rewards, this utility is $2\arcsin\sqrt p$”，但表格标签会误导读者，应改成正确标题。
- **2602.11128** 的标题是 *Asymmetric Prompt Weighting for Reinforcement Learning with Verifiable Rewards*，不是 “Time-to-target”；报告用的是内容描述，建议引用标题。
- **2602.21492 GradAlign** 是 COLM 2026 的数据选择论文，不是“归一化理论”论文；引用其 Appendix C.3 时要说清楚上下文，否则读者会以为它专门研究了 GRPO 归一化。

---

## 3. Scope：触发条件比摘要暗示的窄得多

这是本文最需要收紧的地方。

1. **必须是非二值 reward**。镜像对 $r_1=c(1-r_0)$ 在 $c\ne1$ 时不是二值 $0/1$ reward；标准 RLVR 的 $c=1$ 情形下 $\nabla J=(\mu_0-\mu_1)\nabla J_0$，平衡混合时目标本身为零，精确抵消退化为“没有可学的信号”，不是本文机制。报告在 §3.2/§10 承认了这一点，但摘要第一句“结构性地错误”会被读成对标准 GRPO 的普遍陈述。
2. **必须是平衡混合** $\mu_0=\mu_1$ 才有精确零 drift；不平衡时 drift 为 $(\mu_0-\mu_1)\mathbb E[s_X]$，符号由哪类 prompt 被过采样决定，不是“卡死”。
3. **镜像条件是余维 1 的等式**，不是开集。真实 prompt 分布几乎不会精确满足；报告只能说“这一族上会卡死”，不能说“多 prompt 训练一般会卡死”。
4. **“更多步”依赖步长有界**。$H=\Omega(1/\delta)$ 是总步长预算；若允许 $\eta$ 随 $1/|D|$ 增大，步数可以不变。报告在 §4 注明了，但摘要把 $H$ 直接读成“步数下界”会误导。
5. **global-std 的定理要求尺度与当前群组独立**。用当前 batch 的 std 不满足定理；这恰好是 REINFORCE++ 和 2601.23135 的实际做法。报告的“修复”因此是理想化变体的修复，不是对已部署算法的修复。

---

## 4. 实用价值

**有，但不是报告标题暗示的那种。**

1. **实现细节**：TRL 的 `std+eps` 是加法平滑，drift 是 $\Theta(\delta)$；二次平滑 $\sqrt{s^2+\delta^2}$ 是 $\Theta(\delta^2)$。很多实现者以为 `eps` 越小越接近无偏，实际只线性改善。这是一个可以直接拿去做 ablation 的可检验预测。
2. **多级 reward 的风险**：随着 RLVR 从二值 reward 走向 rubric / partial-credit / dense reward，$K\ge3$ 的反学习例子变得相关；虽然构造特殊，但它至少说明“标准化不总是良性预条件”。
3. **诊断工具**：缺陷律 $\mathbb E[g]=(1-1/G)(D/B)\nabla J$ 可以作为一个廉价的诊断量：给定 reward 尺度和 prompt 混合，估计 pooled drift 是否被抵消。

**不能拿它论证的**：

- 标准二值 RLVR 的日常停滞；
- “per-prompt std 在实践中总是更差”（2601.23135 的 1.5B 实验给出相反结果）；
- “global-std 是更好的算法”（它只是 worst-case 修复，平均性能未必更好）；
- “多 prompt 训练一定会卡住”（镜像对是特例）。

---

## 5. 发表定位

**当前形态不建议投主会。** 审稿人最可能的质疑是：

1. “精确抵消是 arcsine 目标的两行推论；机制已在 2510.23049 / 2607.00152 发表。”
2. “有限步预算是 drift 有界的初等推论；$|D|=\Theta(\delta)$ 是 Taylor 展开的教科书结论。”
3. “global-std 算法已由 REINFORCE++ 提出，定理是两行 SGD 界；而且 2601.23135 的实验显示 per-prompt 更好。”

**可以接受的定位**：

- **workshop / short note**：主题定为 “finite-step defect of scale-equivariant normalization”，把镜像对作为最干净的显式反例，把 $K\ge3$ 反学习作为主结果，把 global-std 定理降为附录。
- **并入更大的论文**：作为“归一化动力学”论文的一节，与真实实验（rubric reward、steps-to-target 标度）一起出现。
- **内部技术报告**：当前版本已经足够好，且诚实度高于平均水平。

---

## 6. 修改清单（按优先级）

1. **降调摘要与标题**：把“结构性地错误”改为“在镜像 prompt 对上的精确缺陷”；把“二值 RLVR 不适用”从 §3.2 末尾提到摘要。
2. **把 $K\ge3$ 反学习提为主结果**：它是最没有先验、也最容易被记住的结论；mirror-pair 抵消降为引理/例子。
3. **把“下界”改称 “finite-step budget requirement / no-progress bound”**：明确它是 estimator-class bound，不是 minimax/信息论下界；避免“步数下界”的误导。
4. **统一 $D$ 记号**：§3 的 $D$ 含 $\mu$，§4.1 的 $D_{\rm sh}$ 不含 $\mu$；虽然注 4.1a 解释了，但正文仍混用，建议全程用 $D_\mu$ 或全程保留 $\mu$。
5. **修正 2601.10201 的引用标签**，并补引 2503.06639、2607.00152 的 Theorem 1、2601.23135 的定理清单、2609.19164 的式 4。
6. **显著披露 2601.23135 的相反实证**：不要只在 §5.4 的小字里写；放在摘要或引言，否则会被认为选择性引用。
7. **把 global-std 的“修复”限定为 worst-case**，并明确它要求 $s_{\rm glob}$ 与当前群组独立，不是 REINFORCE++ 的原算法。
8. **补一个真实实验，或删掉“实践修复”的强主张**：最小可行动作是 bandit 上的 steps-to-target vs $\delta$ 曲线（验证斜率 $-1/-2$）；更强的是小模型 rubric reward 的 RLVR 实验。

---

## 7. 如果要把它做成“真创新”

按性价比排序：

1. **把镜像条件放松成“近似镜像 / 异质 reward 尺度”的一般缺陷界**。现在的结果是余维 1 的精确构造；若能证明 $\|\mathbb E[g]-\nabla J\|$ 被 reward-shape 异质性控制，并给出“可以任意小”的下界，就从 counterexample 升级为 fragility theorem。这是最值得做的理论方向。
2. **补真实实验**：rubric/partial-credit reward 的小模型 RLVR，测 steps-to-target 对 $\delta=10^{-2},10^{-3},10^{-4}$ 的 log-log 斜率；再对比 `std+eps` 与 `sqrt(std²+eps²)`。只要真实曲线出现预测斜率，文章的实践说服力会完全不同。
3. **换卖点**：不要写“GRPO 结构性错误”，改写为“scale-equivariant 归一化的有限步缺陷律 + 实现细节选择 + 多级 reward 的反学习边界”。

---

## 8. 总结

- **数学**：可信；我独立复算的五个定量结论全部通过。
- **新颖性**：机制旧、算法旧；精确镜像反例是新的但两行可推；有限步预算与 $K\ge3$ 反学习是真正没有先验的部分，但前者初等、后者是特例。
- **实用性**：作为诊断与实现指导有价值；作为“GRPO 日常会卡死”的论据不成立。
- **发表**：当前形态不可投主会；workshop / 短文 / 大论文一节是合理定位。
- **建议**：保留这份报告作为内部资料；若继续投入，优先做“近似镜像的一般缺陷界”或“真实 rubric reward 实验”，而不是继续加固现有定理。
