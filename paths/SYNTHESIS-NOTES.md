# 路径结果的交叉核验与取舍

> 本文件记录主 agent 对五条独立探索路径的审查结论。`path-*.md` 是探索笔记，允许包含未完成/后来被修正的猜想；**最终结论以 `grpo/proof/` 与 `grpo/report.md` 为准**。

## Path A（estimator bias）

**接受**：

- 未标准化群组均值的精确恒等式 $\mathbb E[g_{\rm raw}]=(1-1/G)\nabla J$。主 agent 用 2-state MDP 数值复核，误差 $<10^{-16}$（`experiments/mdp_identity_output.txt`）。
- 标准化分解 $\hat A_i=(1-1/G)(R_i-\bar R_{-i})(1/s_{-i}-\Delta_i/(ss_{-i}))$，以及 $O(1/G)$ 偏差界。主 agent 的定理 2.5 采用该分解，并把常数写成 $R_{\max}^3w_{\max}HB_s/\delta^3$。
- $G=2$ 与 $G\ge3$ 的本质区别；$\delta>0$ 平滑的作用。
- 长度归一化应吸收进终端 payoff $f=R/T$。

**不接受/修正**：

- Path A 的“定理 7（$\Omega(1/G)$ 下界）”按原文表述不成立。对 2-action bandit，$D$ 与 $\nabla J$ 都沿 $(1,-1)$ 方向，**对任意固定 $\theta$ 都存在标量 $\kappa(\theta)$ 使 $D=\kappa(\theta)\nabla J$**；Path A 实际证明的是“$\kappa(\theta)$ 依赖 $\theta$，不能取一个全局常数”，这不是方向偏差的下界。主 agent 不采用该定理；把“方向偏差的 $\Omega(1/G)$ 下界”列为开放问题。
- Path A 的“命题 8（伪稳定点存在性）”在正文中自我否定（$p=0,1$ 时 $\nabla J=0$）；数值搜索也未发现 $\mathbb E[g]=0,\nabla J\ne0$ 的点。主 agent 不采用该命题，只保留“3-action bandit 中 $D$ 与 $\nabla J$ 不共线”的数值观察，并标注为未证明下界。

## Path B（stochastic approximation）

**接受**：

- 有限时间界 $(1/N)\sum\mathbb E\|\nabla f\|^2=O(1/\sqrt N+B^2)$ 的结构与常数。
- 持久偏差的 liminf 界 $\liminf\|\nabla f\|\le B/\kappa_{\min}$。
- 用 Robbins-Siegmund 得到 $\sum\eta_n\|\nabla f\|^2<\infty$。
- 极限集连通性、$B_n\to0$ 的处理、$K>1$ 的 Taylor 展开框架。

**不接受/修正**：

- Path B 的“引理 3.2”：若 $\liminf a_n=0$ 且 $|a_{n+1}-a_n|\to0$，则 $\lim a_n=0$。**这是错的**；反例 $a_n=(1+\sin(\log n))/2$ 的增量趋于 0，liminf=0，limsup=1。Path B 用它从 liminf 推出 lim，进而声称 $\theta_n$ 收敛到临界点；该步骤不成立。主 agent 改用标准 SA 极限集定理（ODE 不变集），只声称极限集包含在稳定点集内；点收敛需要稳定点离散等额外条件。
- Path B 摘要中的“$\theta_n$ 收敛到某个连通分支”过强；主 agent 的定理 3.3/7.1 只声称极限集 $\subseteq\{\nabla J=0\}$，并在稳定点离散时才有单点收敛。
- Path B 的 $B>0$“所有极限点 $\|\nabla f\|\le B/\kappa_{\min}$”依赖其引理 3.3 的较长区间累积论证；主 agent 没有采用这个更强的逐点结论，只保留 liminf 和有限时间平均界，以避免未完全核验的步骤。若需要逐点结论，应把引理 3.3 单独审计。
- Path B 的有限时间界条件用了 $\kappa_{\min}/(L\kappa_{\max}^2)$；主 agent 改为更紧的 $1/(3L\kappa_{\max})$（保留 $\kappa_n^2$ 而不是放大到 $\kappa_{\max}^2$）。

## Path C（tabular softmax global）

**接受**：

- 终端 payoff 版 performance difference lemma 的推导。
- Bandit / contextual bandit 下“稳定点即全局最优”的证明。
- 梯度支配常数的退化；Li et al. (2021, arXiv:2102.11270) 的 softmax PG 指数时间下界，以及 Bhandari & Russo (2019, arXiv:1906.01786) 的无次优稳定点结构条件的对照。
- GRPO 的 std 是正标量预条件、不是自然梯度的观察。

**不接受/修正**：

- Path C 的“定理 3.1：full MDP + stationary tabular softmax 的每个稳定点都是全局最优”**不成立**。主 agent 给出 $H=2$ 反例：一个状态、两个动作、payoff “两次相同得 3，不同得 1”，$J(p)=3-4p(1-p)$，$p=1/2$ 是稳定点但 $J=2<3=J^*$。Path C 试图用时间平均 Q 或“标准技巧”绕过时间步抵消，但没有给出可验证的证明；该结论被主 agent 的例 5.4 否定。
- 因此 Path C 的“unstandardized GRPO a.s. 全局收敛（full MDP）”也不成立；主 agent 只保留 bandit/contextual bandit 版本，以及 full MDP 在额外 gradient dominance 下的版本。
- Path C 的数值实验若使用 full MDP，其“稳定点全局”验证可能只覆盖了 bandit 或梯度支配成立的特例；主 agent 不把它作为 full MDP 的证据。
- 验收后进一步修正：bandit 的算法全局性**不能**由紧 $\Theta$ 的第 3 章 SA 定理直接推出——unregularized bandit 的最优常在边界（确定性策略），可能没有有限稳定点，$\theta_n$ 会发散。报告现在只对**未标准化 population/exact-gradient variant** 用 Mei et al. (2020) 的 softmax PG 归约证明 $J\to J^*$；**随机有限样本**的标准 full-group std 只有 $O(1/G)$ 邻域，unregularized 边界的随机版本不声称。`05-global.md` 注 5.3、命题 5.3A 记录了这一点。

## Path D（counterexamples）

**接受**：

- 探索失败的 $\mathbb E[T_{\rm first}]=1/(1-(1-p)^G)$ 与 $\Omega(1/(Gp))$ 下界。
- Clipping 在冻结 old policy 下的平坦死区；$p_{\rm old}=0.5,\epsilon=0.2$ 时 $[0.6,1]$ 上 surrogate 恒为 0.2。
- 长度归一化的最优策略反转例子（$\tau_1=(T=50,R=1)$ vs $\tau_2=(T=10,R=0.5)$）。
- 3-action bandit 中 $D$ 与 $\nabla J$ 不共线的数值观察（不同 reward 设置下夹角可达约 $6^\circ$–$11^\circ$；具体角度依实例，非共线是稳健现象）。
- 假设必要性分类表。

**不接受/修正**：

- Path D 的“$D(\pi)=K(\pi)\nabla J$，$K$ 是状态依赖正定矩阵”的表述不严谨：GRPO 估计量对 $\theta$ 是非线性的，$D$ 一般不能写成某个矩阵乘 $\nabla J$。可保留的严格陈述是“$D$ 一般不与 $\nabla J$ 共线”；数值角度（约 6°–11°）是观察，不是定理。
- Path D 未找到 $D=0,\nabla J\ne0$ 的显式例子；主 agent 把“标准化是否产生伪稳定点”列为开放问题，不声称存在。
- Path D 的“tabular softmax 稳定点全局”陈述同样忽略了 full MDP 的 $H=2$ 反例；以主 agent 的例 5.4 为准。
- Path D 的 bump 策略例子（$\pi(a_1)=\sigma(\theta)\sigma(4-\theta)$，$\theta=2$ 处 $\pi=0.776<1$）是**表示能力限制**：该参数化无法表示 $\pi(a_1)=1$，所以 0.776 是参数类内的最优，不是“稳定点≠全局”的严格反例。主 agent 用 $H=2$ tabular 反例替代。

## Path E（literature）

**接受**：

- TIC-GRPO、U-statistic、GMC-GRPO、Policy Gradient Foundations、Impossibility、off-policy interpretation、normalization curvature 等文献的定位。
- 与本文的差异：本文的 a.s. liminf/极限集、$O(1/G)$ std 分解、K=1 clipping 不激活、full MDP 反例。
- Path E 关于 std normalization 的 population 极限与 KL 有效系数的提醒（#4–#6）：我们把它纳入 `proof/03-sa.md` §3.6 与 `report.md` §3.8——$\kappa(\theta)\nabla J-\beta\nabla KL$ 一般不是 $\kappa\nabla(J-\beta KL)$，标准化会改变 KL 的有效系数。这个细节修正了早期“把 $\nabla J$ 换成 $\nabla J_\beta$”的简化说法。

**待核验**：

- Path E 的 `sources.tsv` 中标注 `unverified` 的条目不得在最终报告中当作已核实事实引用；主 agent 只引用已下载/摘录的论文。

## 结论

五条路径提供了有价值的材料，但也包含若干过度声明。主 agent 的职责不是拼接，而是**逐条核验、纠正、重新证明**。最终报告中每个**明确声称**的定理都有完整证明或明确的引用/假设：K=1 的恒等式、liminf、有限时间界、精确 $B=0$ 极限集（极限集引用 Borkar 2008 + A8b 的总体漂移 Lipschitz）；K>1 信任域内的 pathwise 展开、liminf、有限时间界（A8a 推出样本漂移 Lipschitz；liminf/有限时间只需偏差有界，不需要 A8b；A8b 仅用于 K=1 的 ODE 极限集）；bandit population 全局性引用 Mei et al. (2020)；H=2 与长度反例自包含。**K>1 的 vanishing-bias 极限集、K>1 且 clipping 激活、process-level/Adam/异步等明确列为未覆盖或未声称。** 每个反例都能在 `grpo/experiments/` 或 `proof/06-counterexamples.md` 找到可复现计算。Path 文件保留为探索记录，不作为最终结论。

## 验收后修正（2026-10-31）

针对独立验收指出的问题，主 agent 做了以下实质修改：

1. **K>1 内层展开**：`proof/04-inner-clipping.md` 不再写“证明（要点）”；新增引理 4.2（从 (A2) 推出样本漂移 Lipschitz）和引理 4.3（逐样本路径展开），给出 $\|R_n\|\le C_gK^2\eta_n^2$ 的完整证明。信任域条件在 $\eta_n\to0$ 下对足够大的 $n$ 自动成立，只排除早期瞬态；clipping 激活的 regime 仍明确列为 open。
2. **liminf 代数错误**：`proof/03-sa.md` 的 $B>0$ 证明改为 $\varepsilon$-吸收论证：先让二次项损失 $\le\varepsilon$，阈值 $B/((1-\varepsilon)\kappa_{\min})+\delta$，再令 $\varepsilon,\delta\to0$。不再使用 $\kappa_{\min}/2$ 系数直接得到 $B/\kappa_{\min}$。
3. **Bandit 全局性**：`proof/05-global.md` 增加注 5.3（边界最优、无有限稳定点、紧 $\Theta$ 不适用）和命题 5.3A（未标准化 **population/exact-gradient** variant 到 Mei et al. 2020 的归约）。随机有限样本的标准 full-group std 只声称 $O(1/G)$ 邻域；unregularized 边界的随机版本不声称。另加推论 5.3B：KL 正则化 bandit 的未标准化 variant 有随机全局收敛。
4. **Gradient dominance 证明**：`proof/03-sa.md` 补证 $J(\theta_n)$ 几乎必然收敛（增量分解：可和梯度项 + 收敛鞅 + 可和 $O(\eta_n^2)$）；`proof/05-global.md` 用“极限集 $\subseteq\{\nabla J=0\}$ + $J$ 收敛”推出 $J\to J^*$，不再把 liminf 当 lim。
5. **完整性声明**：`report.md` §4、`README.md`、本文件均改为“覆盖范围内的完整证明；bandit population 引用 Mei et al. 2020；K>1 clipping 激活等明确列为未覆盖”。
6. **常数统一**：信任域半径统一为 $r_\epsilon=\epsilon/(4B_s)$（`proof/04`、`proof/07`、`report` 一致）。
7. **A8 拆分**：A8a = 固定 $\theta_{\rm old}$/固定群组的**样本漂移** Lipschitz，由 `04` 引理 4.2 从 (A2) 推出；A8b = **总体漂移** $G(\theta;\theta)$（及 leave-one-out 的 $\kappa(\theta)$）Lipschitz，是额外标准正则性假设，不能由 A8a 推出。报告与 `07` 已不再声称 A8 整体“不是独立假设”。
8. **推论 3.6 修正**：删除“若 $\sum\eta_nB_n<\infty$ 则 $\nabla J\to0$”的结论；只保留 $B_n\to0$ ⇒ liminf $=0$。从 $\sum\eta_n\|g_n\|^2<\infty$ 只能得到 liminf，不能得到 lim；这与拒绝 Path B “引理 3.2”的理由一致。
9. **K>1 极限集降级**：删除定理 7.3 的“$\tilde B_n\to0$ ⇒ 极限集是稳定点集”声明。K>1 即使 $B=0$ 也有 $C_gK\eta_n>0$（渐近消失而非精确零），引理 3.4 要求精确 $B=0$；K>1 只保留 liminf 和有限时间界，vanishing-bias 极限集列为 open。
10. **K>1 时变偏差**：新增 `03-sa.md` 推论 3.7（$\|b_n\|\le B_n$、$B_n\to B$ ⇒ $\liminf\|\nabla J\|\le B/\kappa_{\min}$）。`04` 定理 4.4 与 `07` 定理 7.3 改为：有限时间界用定理 3.2，liminf 用推论 3.7；不再把时变偏差 $B+C_gK\eta_n$ 直接套进只处理常数偏差的定理 3.3。
11. **极限集证明修补**：`03-sa.md` 引理 3.4 不再用“沿短链取极限”的写法（链步数随 $\varepsilon\to0$ 增长，Lipschitz 误差无法直接控制）；改用已证的 $J(\theta_n)$ 几乎必然收敛 + 极限集不变性：$J$ 在极限集上为常数，ODE 轨线仍在极限集内，故 $dJ/dt=\kappa\|\nabla J\|^2=0$，每点 $\nabla J=0$。
12. **$G_{\max}$ 限定**：`04` 明确 $G_{\max}$ 只是**信任域内**的上界；信任域外负 advantage 的 clipping 系数是 $\rho$，估计量可超过 $G_{\max}$。推论 4.2 的归纳从 $\rho=1$ 出发，是自洽的，但不再称其为“全局确定性上界”。
13. **$J$ 光滑性**：`02-estimator.md` 新增引理 2.7，从 (A2)、$f$ 有界、$\Theta$ 紧推出 $L\le F_{\max}((HB_s)^2+HL_s)$；`01-model.md` A4 的悬空引用改为“§2.7 引理 2.7”。
14. **H=2 与 Mei et al. 定位**：`05-global.md`、`report.md`、`06`、`07` 明确 H=2 例子是 **tied/parameter-shared stationary softmax（LLM 式）**，不是标准 tabular MDP（独立参数/加性 reward）的反例；Mei et al. (2020, Theorem 4) 的一般 tabular MDP 全局收敛定理不受影响。

## Review #2 后的重构（2026-10-31）

`review.md` 指出 S1（多 prompt 时 $\kappa_q$ 不是标量）和新颖性不足。主 agent 没有只修 scope，而是把 S1 提升为新的主结果：

1. **S1 修正**：`01-model.md`、`02-estimator.md` §2.4b、`07-main-theorem.md` 明确 per-prompt 条件分解与 batch weighted drift
   $\mathbb E[g]=\mathbb E_q[\kappa_q\nabla J_q]+\mathbb E[b_q]$，不再声称 batch 是标量乘 $\nabla J$。
2. **精确抵消定理 8.3/8.5**：两 context bandit，reward $(1,0)$ 与 $(0,10)$、共享策略 $p$。对任意 $G,p$、$\delta=0$，标准 per-prompt std GRPO 的 drift 恒为零，而 $\nabla J=-4.5\neq0$；固定点集是整个区间。这是新的不可能性结果，强于 difficulty bias / $O(1/G)$。
3. **global-std 定理 8.14/8.15**：与当前群组独立的全局尺度 $s_{\rm glob}$ 使 drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$；有限步界 $O(1/\sqrt N)$，没有 $1/G^2$ 偏差地板；pilot 误差 $O(\delta_s^2)$。
4. **有限步分离**：标准 per-prompt std 的 drift 为 $0$（$\delta=0$）或 $O(\delta^2)$（$\delta>0$），移动常数量需 $\Omega(1/\delta^2)$；global-std 不依赖 $\delta$。
5. **实验**：`experiments/verify_cancellation.py` 精确枚举 + 随机模拟：标准从 $p=0.95$ 只到 $0.938$（gap 4.22），global-std 到 $0.003$（gap 0.013）。
6. **定位**：与 Dr. GRPO（移除 std）、2601.23135/IS-GRPO（population std + 重要性采样）、2601.08521（group-mean bias）、TIC/GMC 区分；精确抵消 + global-std 有限步是本文相对旧版的核心新结果。

## 最终定位（Review #2 后）

旧版的单 prompt $O(1/G)$ 分解、K=1/K>1 clipping、tied counterexample 作为**支撑与边界**保留；新的主结果是：

1. **精确抵消定理 8.3/8.5**：标准 per-prompt std GRPO 在 multi-prompt 下可以 drift 恒零而 $\nabla J\neq0$；这是 review S1 的精确版本，也是相对已有 difficulty-bias 文献的更强不可能性结果。
2. **global-std 有限步定理 8.14/8.15**：与当前群组独立的全局尺度使 drift 精确为正标量乘 $\nabla J$，有限步 $O(1/\sqrt N)$，无 $1/G^2$ 偏差地板。
3. **有限步分离**：$\delta=0$ 严格零进展；$\delta>0$ 一阶/实验上 $\Omega(1/\delta^2)$；global-std 不依赖 $\delta$。

因此本报告不再把“标准 GRPO 收敛到 $J$”作为主结论；标准 per-prompt std 的 batch 版本明确失败，global-std 是可证明的修复。


## Review #2 第二轮：Path F 判定后的转向（2026-10-31）

Path F 对“任意 admissible dispersion 的精确抵消”给出低新颖性判定：机制是“归一化 ⇒ advantage 对 reward 正尺度不变”的定义性后果，DGPO（2601.20614）定理 1/2 已给出 std/MAD 的更强闭式，STAR-GRPO（2609.36900）已命名 common-scale cancellation。因此 general-class 抵消不能作主结果。

主 agent 据此把主结果升级为**定量缺陷律 + 有限步下界**：

1. **缺陷律（定理 8.3）**：镜像对 + 与群组无关的权重，drift 精确为
   $\mathbb E[g]=(1-1/G)(D/B)\nabla J$，$D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1$，$B=\mu_0\sigma_0-\mu_1\sigma_1$。
   零 drift ⇔ $\mu_qw_q\sigma_q$ 常数；per-prompt std 在平衡混合下精确卡死；population/oracle/独立 pilot std 都中招；临界指数 $\alpha=1$。这把“difficulty bias”从定性/渐近陈述升级为**充要判据**。
2. **精确有限 $G$ 公式（定理 8.5）**：两 action 镜像 bandit 中，样本 std（$\delta=0$）路径wise 满足
   $g=(\mu_0-\mu_1)s_X$，故 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$ 对任意 $G,p,c$ 精确。这把抵消从 population/大 $G$ 极限降格为**每个群组成立的恒等式**。
3. **有限步下界（定理 8.9/8.12）**：$H=\Omega(1/|D|)$；加法平滑（TRL `std+eps`）$|D|=\Theta(\delta)$ ⇒ $H=\Omega(1/\delta)$；二次平滑 $|D|=\Theta(\delta^2)$ ⇒ $H=\Omega(1/\delta^2)$。随机版本在 $\eta_n\le\varepsilon|D|/G_{\max}^2$ 下给出期望 gap 下界。这把“$\delta\to0$ 卡死”升级为**有限步定理**。
4. **global-std（定理 8.14/8.15）**：$w_0=w_1=1/s_{\rm glob}$ 给出 $D=B/s_{\rm glob}$，drift $=(1-1/G)(1/s_{\rm glob})\nabla J$，$O(1/\sqrt N)$，无 $1/G^2$ 地板、无 $\delta$ 依赖。
5. **实验**：新增 `experiments/verify_defect_law.py` / `defect_law_results.md`，精确验证有限 $G$ 公式（误差 $\le8\times10^{-17}$）、缺陷律、独立 pilot 抵消、加法斜率 $1.000$、二次斜率 $2.000$、不平衡线性、$H\propto1/\delta$（每十倍 $\delta$ 约 $10\times$ 预算）。

**对 Path F 的回应**：不再把 general-class 抵消当卖点；general class 只作为缺陷律的特例（$D=0$ 的判据），主结果是缺陷律的定量形式、有限 $G$ 恒等式与有限步下界。**对 Path G 的补充验证请求**：验证缺陷律的充要条件、$D$ 的常数、两种平滑的 $|D|$ 下界、以及 stochastic 下界的系数。

## Review #2 第三轮：Path F2 意见的落实（2026-10-31）

Path F2 的判定：缺陷律与精确有限 $G$ 公式“部分新”（新陈述、旧机制），有限步下界“未找到先验”但属 estimator-class 预算界而非 minimax。主 agent 据此做了以下修改：

1. **统一 $D$ 的定义**：§3（定理 3.3/8.3）与 §4（定理 4.1/8.9）都使用含 $\mu$ 的
   $D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1$，删除了“本节 $D$ 是定理 3.3 的两倍”的临时记号。连带把常数改为
   $|\Delta\mathrm{gap}|\le(9/16)\eta|D|$、$H\ge16\Delta/(9|D|)$，并把两种平滑的 $|D|$ 下界改为含 $1/2$ 的版本（数值阈值不变）。为便于对照旧稿/Path G，新增注 4.1a/8.9a：若用简写 $D_{\rm sh}=2D$，则界等价地写成 $9/32$ 与 $32/(9|D_{\rm sh}|)$。
2. **临界指数一般化**：$w_q=\sigma_q^{-\alpha}$ 的零 drift 指数改为
   $\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$；平衡混合时 $\alpha^\star=1$，过采样容易 prompt 时 $\alpha^\star<1$。
3. **符号条件**：per-prompt std 的 $\kappa>0\iff(\mu_0-\mu_1)(\mu_0-c\mu_1)>0$；中等过采样容易 prompt 时 $\kappa<0$（逆着 $\nabla J$），只有极端过采样才 $\kappa>0$。
4. **改称呼**：把“finite-step lower bound”改成“finite-step budget bound / no-progress bound”，并在 §4 开头明确“不是 minimax/信息论下界；是 estimator-class 的总步长预算下界”。补充 step-size-policy caveat：若允许 $\eta$ 随 $1/|D|$ 增大，步数可以不变，$H=\Omega(1/|D|)$ 只在固定步长下等价于步数下界。
5. **κ_q 去偏的定位修正**：review 的“按 κ_q 归一化”在原理上是**对的**；对 population std，它等价于有效权重 $1/(1-1/G)$，即 global-std 取 $s_{\rm glob}=1-1/G$ 的特例。已加入 `注 8.8a` 和数值验证（独立 pilot，误差 $\le1.1\times10^{-16}$）。
6. **新增验证**：3-action 镜像对 + softmax 策略（$c=7$，$G=5$）上缺陷律误差 $\le1.4\times10^{-17}$，per-prompt std drift $\le5.6\times10^{-18}$；确认结论不依赖两 action/二值 reward。
7. **实验标度**：`defect_law_results.md` 的 population 预算表显示 $H$ 每十倍 $\delta$ 约 $10\times$（log-log 斜率 $\approx-1.0$），与 $\Omega(1/\delta)$ 一致；加法/二次平滑的 drift 对数斜率分别为 $1.000$/$2.000$。
8. **贡献排序**：按 Path F2 建议，把有限步预算下界标为“三条中唯一没有先验”的结果；缺陷律与精确公式作为支撑引理，不再暗示“首次发现 difficulty bias/抵消/global scale”。

## 独立验收后的修正（2026-10-31，第二轮）

针对独立验收指出的 8 个问题，逐条修正：

1. **路径wise “从不移动”过度声明**：`report.md` 推论 3.8 与 `proof/08` 推论 8.8 现在明确区分：
   - **耦合构造下**路径wise $g=0$；
   - **独立采样**的真实算法路径wise $g=\frac12(s_{X_0}-s_{X_1})$，一般非零，但 $\mathbb E[g]=0$，$\theta_n$ 是零均值鞅，$\mathbb E[\theta_N]=\theta_0$。
   删除了“从不移动，与步长/种子/迭代次数无关”的表述；摘要、§6.2、§11、README 同步修正。
2. **引理 2.2 的 $\theta$ 依赖**：定理 8.3/3.3 证明改为“先固定 $\theta$，在该 $\theta$ 上 $w_q(\theta)$ 是常数；引理 2.2 只需固定 $\theta$ 下 $\mathbb E[S_i\mid\theta]=0$”。定理陈述注明 $w_q$ 可以是 $\theta$ 的函数。
3. **定理 8.9 的因子 2**：证明中的 $\kappa$ 改为 $(1-1/G)D/B=2(1-1/G)D/(\sigma_0-\sigma_1)$，与后续 $\mathbb E[g]=(1-1/G)D\sigma_0$ 一致。
4. **$C_D=1/2$ 不覆盖二次平滑样本 std**：定理 8.12/4.4 现在只说“独立权重 $C_D=1/2$”；样本 std 的 $C_D$ 是只依赖 $G,c,p$ 区间的常数（$C_D>1/2$；第二十轮起在定理正文中只作参数，不代入数值）。$27/32$ 只作为独立权重情形的显式常数（推论 8.12a），样本 std 需按 $C_D$ 重算。
5. **$H$ 表漏 $(1-1/G)$ 且方向错**：`verify_defect_law.py` 的 `drift_p` 补上 $(1-1/G)$，$H$ 表改为 105.3/1032/$1.03\times10^4$。推论 4.2/8.10 原来用 $|D|$ 的**下界**推 $H\ge c/\delta$，方向反了；现改用 $|D|$ 的**上界**（加法 $|D|\le1.04\delta$、二次 $|D|\le10.4\delta^2$），给出 $H\ge1.71\Delta/\delta$ 与 $0.171\Delta/\delta^2$。§6.3 的“2×”改为正确的 $1.37\times$（$\Delta=0.45$）。
6. **随机模拟未检验样本 std、系数错**：`verify_defect_law.py` §11 标注“独立权重（population），不是样本 std”，下界改用定理 4.4 的 $27/32$；样本 std 的 $C_D$ 不在该显式常数内。数值细节存档于 `experiments/HISTORICAL-VERIFICATION.md`；第二十轮起定理正文只用参数 $C_D$，不代入数值。
7. **pilot 误差 $O(\delta_s^2)$ 无依据**：§5.3/§8.5 改为乘性 $\hat\kappa$ 界：$\hat\kappa/\kappa\in[1/(1+\delta_s),1/(1-\delta_s)]$，有限步界仍为 $O(1/\sqrt N)$，常数放大 $1/(1-\delta_s)$，**没有加性 $\delta_s^2$ 项**。摘要/贡献/§7 的“pilot 误差 $O(\delta_s^2)$”全部删除。
8. **$B\ne0$ 与 $\nabla J\ne0$ 不等价**：定理 8.3/3.3 的零 drift 判据改为“若 $\nabla J\ne0$（例如 $\nabla J_0\ne0$ 且 $B\ne0$）”，不再把 $B\ne0$ 当作 $\nabla J\ne0$ 的等价条件。

## 独立验收后的修正（2026-10-31，第三轮）

针对第二次验收指出的 9 个问题，逐条修正：

1. **临界指数方向**：$\alpha^\star$ 只是 $D=0$ 的零点，$\kappa$ 的符号由 $\operatorname{sign}(D/B)$ 决定，不能只比较 $\alpha$ 与 $\alpha^\star$。平衡混合下原方向成立；非平衡混合可翻转（$\mu_0=0.99,\mu_1=0.01,c=10$ 时 $\alpha^\star=-0.996$，但 $\alpha=0.5,1.0>\alpha^\star$ 仍有 $\kappa>0$；$\alpha=-1.2$ 时 $\kappa<0$）。已加数值符号表（`defect_law_results.md` §10）。
2. **$A_1=-A_0$ 改为加权优势**：正确关系是 $r_1-\bar r_1=-c(r_0-\bar r_0)$，$w_1=c^{-1}w_0$，故 $(r_1-\bar r_1)w_1=-(r_0-\bar r_0)w_0$；原文的 $A_1=-A_0$ 是错的。
3. **logit vs $p$-update**：定理 4.1/8.9 明确改为 **Euler $p$-动力学** $p_{n+1}=p_n+\eta_n p_n(1-p_n)\mathbb E[g]$（一阶 logit 步）；精确 logit 更新的 $O(\eta^2)$ 项由定理 4.4/8.12 的二阶 Taylor 处理。H 表与脚本积分的是 Euler $p$-动力学，与定理一致。
4. **$C_D$ 的 $\delta$-一致性**：原文只说“连续故有界”，只给出 $C_D(\delta)$。现明确：要得到 $H=\Omega(1/\delta^2)$ 需 $\delta$-一致 $C_D$；数值上曾用经验常数；第二十轮起定理正文只保留参数 $C_D$，不代入数值。加法平滑的样本 std ratio $\le0.496<1/2$，$27/32$ 仍适用。
5. **$D(\theta)$ 不能当常数**：定理 4.1/8.9 的求和改为 $\sum|D(p_n)|\eta_n$、$H\ge16\Delta/(9\overline{|D|}_N)$；定理 4.4/8.12 同样改为 $\sum|D(p_n)|\eta_n$。推论 4.2 的 uniform 界用 $|D|\le1.04\delta$/$10.4\delta^2$；H 表的 90.9 用轨迹上的 $\max|D|=0.008806$（$p=0.5$）。
6. **baseline 引用**：定理 3.3/8.3 与 8.14 的证明改为先写群组均值分解 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$（定理 2.3），再对 $R_i-\bar R_{-i}$ 用引理 2.2；不再直接说“引理 2.2 给 $(1-1/G)$”。
7. **$G_{\max}$ 口径**：注 4.5/8.13 改为：对固定 $G$，$s\ge s_{\min}>0$，两种平滑的 $G_{\max}=O(1)$；条件 $\eta\le\varepsilon|D(p_n)|/G_{\max}^2=\Theta(|D|)$，即加法 $\Theta(\delta)$、二次 $\Theta(\delta^2)$；不再用 $O(1/\delta)$ 的松口径。
8. **pilot 放大因子**：$\kappa_{\min}$ 的倒数是 $(1+\delta_s)/\kappa$，常数放大 $1+\delta_s$（原文写 $1/(1-\delta_s)$ 虽更保守但不一致）；已改，并注明可用后者作为更保守的界。
9. **固定单 prompt 的 drift**：§7.1 改为“固定单 prompt 的未标准化/leave-one-out，或 global-std batch，drift 是正标量乘 $\nabla J$；固定单 prompt 的标准 full-group std 有 $b\ne0$，drift 是 $\kappa\nabla J+b$”。

## 原创性补强：非保守性定理（2026-10-31，第四轮）

第二次验收的 lit-search 判定：缺陷律/精确有限 $G$/global-std/有限步预算均可归约为已有恒等式或教科书 SGD；主定理原创性不足。主 agent 因此新增一个**结构上不同**的结果：

- **定理 9.2（非保守性）**：单 prompt、3 action、softmax 策略、reward $r=(1,0,1/2)$，population per-prompt std drift $G=C\nabla J/\sigma$。在 $\pi=(1/2,1/4,1/4)$（$\theta^\star=(\log2,0,0)$）处，标量 curl 为
  $$
  \mathrm{curl}\,G=\frac{C}{256(11/64)^{3/2}}>0,
  $$
  故 $G$ 不是任何 $\Phi$ 的梯度；per-prompt std GRPO 不是任何目标的梯度流。
- **证明**：闭式 curl 公式 $\mathrm{curl}\,G=-C N/(2\sigma^3)$，$N=\sum_{a,b}\pi_ad_a^2\pi_bd_b\varepsilon_{ab}$；在有理数例子中精确算出 $N=-1/128\ne0$。
- **验证**：`experiments/verify_nonconservative.py` / `nonconservative_results.md`：精确有理数 $N=-1/128$；数值 curl 与公式差 $1.9\times10^{-12}$；有限 $G=2,4,6,8$、$\delta=0,10^{-3}$ 的 full-group 样本 std curl 均非零（$0.062$–$0.099$）。
- **定位**：这不是 2607.00152 精确恒等式的推论（后者给单步梯度值，本文讨论向量场的可积性）；也不依赖镜像对/多 prompt/尺度等变权重。它说明 per-prompt std 甚至不是“良性预条件/自适应步长”，因为预条件子不可积。

报告已新增 §3.3、摘要第 3 点、贡献声明第 1 条；`proof/09-nonconservative.md` 为完整证明。

## 第五轮：二值/度量限定与双边匹配率

1. **非保守性只否定欧氏梯度**：报告明确 $G$ 仍可能是度量（如 Fisher）梯度流、可能有 Lyapunov 函数；不再声称“不是任何目标的梯度流/标准梯度流理论不适用”。
2. **二值 reward 限定**：非保守性例子 $r=(1,0,1/2)$ 是非二值的；二值 RLVR 下测试的 curl 为零，结果不适用。镜像对 $c\ne1$ 也非二值，故精确抵消同样不直接适用于二值 RLVR。
3. **披露 2601.23135 的 1.5B 实验**：per-prompt normalization 优于 global normalization；本文只声称 global-std 是 mirror-pair worst-case 修复，不声称平均基准更优。
4. **双边匹配率（推论 4.1c/8.10b）**：加法 $0.769/\delta\le H\le1.505/\delta$，二次 $0.0289/\delta^2\le H\le69.6/\delta^2$（$c=10,\Delta=0.45$），即 $H=\Theta(1/\delta)$/ $\Theta(1/\delta^2)$；H 表 105.3/1032/$1.03\times10^4$ 全部落在双边界内。这把有限步结果从单边下界升级为双边匹配率。

## 第六轮：验收后的闭合性、适用范围与非保守性降级

1. **定理 4.1/8.9 的 (1-1/G) 闭合**：显示式、求和式、H 下界全部改为含 $(1-1/G)$；证明中间式与推论 4.1c/8.10b 的 $16\Delta/(9(1-1/G)|D|)$ 一致。H 表的实例下界改为 $101.8$（$G=8$），uniform 下界 $0.879/\delta$；$G=3,\delta=0.4$ 的反例 $H=6.5919$ 落在 $[2.8837,11.2950]$ 内（`verify_defect_law.py` §6 新增 G=3 检查）。
2. **样本 std 的适用范围**：明确定理 8.9/4.1 只覆盖**群组独立权重**；样本 std 的 $\delta>0$ 由定理 8.12 的条件性版本覆盖，其中 $C_D$ 为参数（第二十轮起不代入数值）。`proof/08` line 422、report §11、README 全部改正。
3. **非保守性降级为“无动力学后果”**：$G=\kappa\nabla J$，$\kappa>0$，ODE 是 $\nabla J$ 梯度流的时间重参数化；$J$ 是严格 Lyapunov 函数。curl 只否定“$G$ 是另一个 $\Phi$ 的欧氏梯度”，不否定“$J$ 被优化”。删除“标准梯度流理论不适用/动力学结构分离”两处过度声明；报告标题移除“非保守性”。
4. **补引先验**：GradAlign（2602.21492, COLM 2026）Appendix C.3 已给出 3-action 非二值反例，Theorem 4.2 给出二值正标量倍（比本文更强）；2601.10201、Nota & Thomas 1906.07073、2609.19164、2502.18548、2610.22942 全部加入 §9 表。2607.00152 Theorem 1 明确标注为“任意维/任意 G/任意二值 prompt 的更强恒等式”。
5. **证据补齐**：`verify_nonconservative.py` §4 新增二值单/多 prompt curl（$\sim10^{-11}$，零）与非二值 multi-prompt 例子（curl $4.1\times10^{-2}$）；多 prompt 非保守性明确标注为数值验证。

## 第七轮：把 sample std 从“数值验证”升级为严格有限步定理

1. **精确有限 $G$ 律（定理 8.5b / 报告 4.1d）**：平衡镜像对、每 context 独立采 $G$ 个动作、组内 $1/G$ 总体 std 的加法平滑 $w=1/(s_X+\delta)$（TRL `std+eps`）。由注 8.6 的耦合路径wise 公式取期望，得到
$$
\mathbb E[g]=-\frac12(c-1)\delta\,\mathbb E\!\left[\frac{s_X^2}{(s_X+\delta)(c s_X+\delta)}\right],
\qquad s_X=\sqrt{\hat p(1-\hat p)},\ \hat p\sim\mathrm{Bin}(G,p)/G.
$$
$\delta=0$ 退化为定理 8.5 的零 drift；$\delta>0$ 时严格为负。上界 $(c-1)\delta/(2c)$ 来自 $(s+\delta)(cs+\delta)\ge cs^2$。

2. **双边有限步界（定理 8.5c）**：用 $|\mathbb E[g]|\le(c-1)\delta/(2c)$ 得 $H\ge0.889/\delta$；用 $s_X\le1/2$、$\delta\le\sigma_{\min}$ 与 $\mathbb E[s_X^2]=p(1-p)(1-1/G)$ 得 $H\le3.204/((1-1/G)\delta)$（$c=10,\Delta=0.45$）。因此 $H=\Theta(1/\delta)$、$N=\Theta(1/(\eta_{\max}\delta))$ **对标准算法本身**成立，不再是数值 $C_D$。

3. **数值**：`verify_defect_law.py` §13 用精确枚举 vs $2\times10^6$ 样本 MC 复核公式（18 组全部落在 4 s.e. 内）；Euler $p$-动力学测得 $G=8$ 的 $H\delta=0.933,0.913,0.911$（$\delta=10^{-2},10^{-3},10^{-4}$），$G=3$ 的 $1.247,1.221,1.218$，全部落在 $[0.889,\,3.204/(1-1/G)]$ 内。

4. **适用范围**：只覆盖两 action 镜像对 + 加法平滑；二次平滑的 sample std 与一般 $K$ action 以参数 $C_D$ 表示（第二十轮起不代入数值）。这补上了上一轮验收的“严格定理不覆盖真正 sample std GRPO”缺口，但不声称对所有 GRPO 实例成立。

## 第八轮：二次平滑升级为严格定理；K≥3 正向定理被反例否定

1. **二次平滑 sample std（定理 8.5e / 报告 4.1e）**：用恒等式
$$
f(s,\delta)=\frac{s^2}{\sqrt{s^2+\delta^2}}-\frac{c s^2}{\sqrt{c^2s^2+\delta^2}}
=-\frac{\delta^2(c^2-1)s^2}{AB(B+cA)},\quad A=\sqrt{s^2+\delta^2},\ B=\sqrt{c^2s^2+\delta^2}
$$
得到 $C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$，其中 $s_{\min}=\sqrt{G-1}/G$、$P_{\min}=1-4^{-G}-(3/4)^G$，$C_{\rm up}=(c^2-1)/(4c^2s_{\min})$，$C_{\rm low}=P_{\min}(c^2-1)s_{\min}^2/[4c^2(1/4+\sigma_{\min}^2)^{3/2}]$。Euler 动力学给出 $8\Delta/(9C_{\rm up}\delta^2)\le H\le512\Delta/(81C_{\rm low}\delta^2)$。$G=8,c=10,\Delta=0.45$ 的窗为 $[0.5345,33.79]/\delta^2$，实测 $H\delta^2=0.7611,0.7609,0.7608$。

2. **K≥3 反学习障碍（定理 8.5f / 报告 4.1f）**：取 $K=3,G=2,\pi=(131,752,117)/1000,r_0=(87,875,981)/1000$，镜像 $r_1=A-c r_0$。精确枚举有序对得到
$$
\mathbb E[\langle\nabla J,g\rangle]=\frac{(c-1)^2}{4c}C\delta+O(\delta^2),\quad
C=-\frac{12181977552105391}{388927250000000000}<0.
$$
因此存在 $\delta_0>0$，小 $\delta$ 下算法在期望上**减小** $J$（增大 gap）；无条件、对所有 $K\ge3$ 镜像对一致成立的正向有限步界不可能成立（条件化版本见第九轮定理 8.5g）。精确有理数证书：$\delta=10^{-2}$ 时 $\mathbb E[\langle\nabla J,g\rangle]=-3209188433359994532417/8167942720000000000000000<0$。

3. **数值**：`verify_defect_law.py` §14 用 Simpson 积分算二次平滑的 $H$ 表（$G=3,8$，$\delta=10^{-2},10^{-3},10^{-4}$，全部在严格窗内）；§15 用 `Fraction` 精确复核 $K=3$ 反例（$c=2,10$，$\delta=10^{-2},10^{-3},10^{-4}$ 全部为 NEG）。

4. **定位变化**：上一轮把二次平滑与一般 $K$ 留作“数值标度”，本轮分别以严格双边界和“量化反学习 + 条件化正向定理”（第九轮）完成。$K=2$ 的限制现在有明确理由：$K\ge3$ 时经验梯度可与总体梯度反平行，算法反学习；这不是技术缺口。

## 第九轮：离散上界的步长条件、条件化 K=3 正向定理、量化反学习

1. **离散步长条件**：K=2 的 H 上界（population 加法 $3.012/((1-1/G)\delta)$、sample std 加法 $3.204/((1-1/G)\delta)$、二次 $69.3/((1-1/G)\delta^2)$、sample std 二次 $512\Delta/(81C_{\rm low}\delta^2)$）都是**连续时间/ODE** 版本。离散 Euler 下，交叉步可越过目标并产生过冲。补上：
   - population 加法：$|\Delta p_n|\le0.13(1-1/G)\eta_n\delta$，若 $\eta_n\le0.3846/((1-1/G)\delta)$，则 $H\le4.517/((1-1/G)\delta)$；例 $G=3,\delta=0.4,\eta=20$：$\eta_0=1.442$（条件失效），$H=20>11.295$（连续）且 $>16.93$（修正离散），下界 $2.884$ 仍成立。
   - sample std 加法：$|\Delta p_n|\le0.1125\eta_n\delta$，若 $\eta_n\le0.444/\delta$，则 $H\le4.806/((1-1/G)\delta)$；例 $G=3,\delta=0.4,\eta=16$：$\eta_0=1.11$（条件失效），$H=16>12.015$（连续），但离散上界 $18.02$ 仍成立，下界 $2.222$ 也成立。
   - 二次平滑按 $\Theta(\delta^2)$ 缩放。
   下界对任意步长成立（迭代在 $[1/4,3/4]$ 内）。见 `proof/08` 注 8.5c''/8.10c，报告注 4.1c'/4.1d'。

2. **条件化 $K=3$ 正向前进（定理 8.5g / 报告 4.1g）**：在 $K=3,G=2$ 镜像对中，若
$$
C(\pi,r_0)=\sum_{a\ne b,\ r_a\ne r_b}\pi_a\pi_b\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b}>0,
$$
则存在 $\delta_0>0$，使 $\mathbb E[\langle\nabla J,g\rangle]\ge(c-1)^2C\delta/(8c)>0$；固定 $\pi$ 处的瞬时速率为 $\Theta(\delta)$（全局/局部预算的 scope 见第十轮修正）。充分条件：reward 序与梯度序一致。例：$\pi$ 均匀、$r_0=(0,1,2)$ 给出 $C=2/9>0$，$c=10$ 时在 $\pi$ 均匀处的瞬时常数为 $2/\delta$（局部预算；`verify_defect_law.py` §16 精确复核，$\delta=10^{-2},10^{-3},10^{-4}$ 全部 POS）。

3. **量化反学习（定理 8.5f 加强）**：$C<0$ 的反例给出 $\mathbb E[\langle\nabla J,g\rangle]\le-(c-1)^2|C|\delta/(8c)<0$，即期望 gap 以 $\Theta(\delta)$ 增大。精确证书：$C=-12181977552105391/388927250000000000$；$c=10,\delta=10^{-2}$ 时 $-3209188433359994532417/8167942720000000000000000$。

4. **定位修正**：不再把 $K\ge3$ 写成“目标不可能”。完整图景是：$K=2$ 无条件正向（主结果）；$K=3$ 在 $C>0$ 时条件化正向，$C<0$ 时量化反学习。无条件一致正向定理不存在，但条件化版本存在；反例是 sharpness，不是不可能性。

## 第十轮：K=3 条件化定理的显式有限 δ 版本（定理 8.5h）

1. **动机**：定理 8.5g 的“存在 $\delta_0>0$”与 $H$ 的 $o(1/\delta)$ 余项仍是渐近陈述，不满足“有限步而非极限”的验收要求。定理 8.5h 把它升级为对**任意** $\delta>0$ 成立的显式双边界。

2. **推导**：逐对公式写成 $E[\langle\nabla J,g\rangle]=A\delta\sum_{a\ne b}\pi_a\pi_b q_{ab}\phi_{ab}$，其中 $q_{ab}=(\nabla J_{0,a}-\nabla J_{0,b})/(r_a-r_b)$，$\phi_{ab}=c s^2/((s+\delta)(cs+\delta))\in(0,1]$ 对 $s$ 单调递增。令 $s_{\min}=\min|r_a-r_b|/2$、$L(\delta)=\phi(s_{\min})$，则 $L\le\phi\le1$。对 $q>0$/$q<0$ 的项分别放缩，得
$$
A\delta[C-(1-L)C_+]\le E[\langle\nabla J,g\rangle]\le A\delta[C+(1-L)C_-],
$$
$C_+=\sum_{q>0}\pi\pi q$、$C_-=\sum_{q<0}\pi\pi(-q)$、$A=(c-1)^2/(4c)$。

3. **推论**：若所有 $q_{ab}\ge0$，则 $C_-=0,C_+=C$，$E\ge ACL(\delta)\delta$ 对**所有** $\delta>0$ 成立；常数从 8.5g 的 $AC/2$ 改进为 $AC$，瞬时常数从 $2/\delta$ 改进为 $1/\delta$（$\delta\to0$；这是局部预算，不是全局轨迹预算）。反例的显式区间：$C+(1-L)C_-<0$ 等价于 $L>1-|C|/C_-$；$c=10$ 时 $\delta\le0.0326$，$c=2$ 时 $\delta\le0.0221$。

4. **验证**：`verify_defect_law.py` §17 用 `Fraction` 精确枚举，对正例/反例在 $\delta=10^{-2},10^{-3},10^{-4},s_{\min}$、$c=2,10$ 逐项检查双边不等式，全部 inside；另做 197 个随机精确例，0 违反；显式阈值 $0.022160/0.032605$ 与解析解一致；正例瞬时常数 $1.224/\delta$（$\delta=0.1$）、$1.0022/\delta$（$\delta=10^{-3}$）；全局轨迹预算的数值反例见第十轮第 6 条。定理 8.5g 的动力学措辞也从“Euler $p$-动力学”改为“logit 连续时间流”（K=3 的策略是共享 softmax，$dJ/d\eta=\langle\nabla J,g\rangle$ 精确成立；离散 Euler 需步长条件）。

5. **定位**：这是对本文自身 8.5g 的有限 $\delta$ 加强，不是新的独立机制；它把条件化 $K=3$ 结果与 $K=2$ 的精确有限步结果在“非渐近”这一点上对齐。

6. **全局轨迹预算的修正（重要）**：8.5g/8.5h 的 $H$ 预算原先写成全局，但初始速率不能为整条轨迹定界。数值反例（$r_0=(0,1,2)$、$c=10$、$\delta=10^{-2}$，从 $\pi$ 均匀出发的 logit 连续时间流）：$\Delta=2$ 时实际 $H=466.3>$ 名义 $454.2$（$+2.7\%$），$\Delta=3$ 时 $814.5>681.4$（$+19.5\%$）；小 $\Delta$ 时碰巧成立（$\Delta=0.45$：$101.7<102.2$，$\Delta=1$：$225.9<227.1$）。原因是数值上 $C(\pi)$ 沿轨迹下降（靠近边界时 $C\to0$）。修正：8.5g/8.5h 只声称**固定 $\pi$ 处的瞬时速率**与**速率有正下界的邻域内的局部预算**（推论 8.5h'）；全局轨迹预算不声称。报告 4.1g/4.1h、摘要、README、`proof/07` 已同步；`verify_defect_law.py` §18 复现。

## 第十一轮：减弱镜像假设与尖锐安全相图（定理 3.5b/8.5k、8.5i）

1. **affine cancellation（定理 8.5k / 报告 3.5b）**：任意 $K$、任意 $G$、任意尺度等变 per-prompt 权重，若 $r_1=\alpha r_0+\beta$（$\alpha<0$）是负仿射变换，则平衡混合的 pooled drift 精确为零；$K=2$ 的 opposite ordering 是特例。证明：估计量对正仿射 reward 变换不变、对负仿射变号；相反 ordering 的两个 prompt drift 相反。这把镜像假设减弱为负仿射条件，对 $K=2$ 零 drift 集是开锥；对 $K>2$ 负仿射族是余维 $K-2$ 的子流形，不是开集，镜像对只是代表。数值：§19 对 $G=2,3,4,8$、多组相反 ordering reward 精确枚举，drift $\le1.2\times10^{-16}$；同 ordering 的 drift 非零（$0.35/0.66$）。

2. **尖锐安全相图（定理 8.5i / 报告 4.1i）**：任意 $K\ge3$ 均匀 $\pi$ 给出 $C=(K-1)/K^2>0$（对任意 $r$）；任意非均匀 interior $\pi$ 存在 $r$ 使 $C<0$（选 $c$ 使剩余 $\pi$ 值不全相等，取 $r_i=\pi_i+\epsilon_i$（$i\ne c$）、$r_c=t$，则 $D_c\to\sum_{\pi_i\ne\pi_j}\pi_i\pi_j>0$，$C(t)=-\pi_c tD_c+O(1)\to-\infty$；$\pi=(1/2,1/4,1/4)$ 取 $c=1$ 而非 $c=0$）。因此均匀策略是唯一对所有 reward 安全的 interior 策略；反学习不是特殊构造。数值：§19 均匀 $K=3,4,5,7$ 的 $C=(K-1)/K^2$ 精确 match；非均匀例子 $C<0$。

3. **fragility（注 8.5j）**：近似镜像对的相对 drift 为 $O(\epsilon)$，故近似抵消在镜像点的开邻域内成立；精确零 drift 只在负仿射/镜像子流形上（$K>2$ 时不是开集）。

4. **验证**：`verify_defect_law.py` §19；五个脚本全过；结果在 `defect_law_results.md` §19。

5. **定位**：8.5k 是仿射不变性的直接推论（机制不新），但把假设从镜像减弱为负仿射是新的、且直接回应 review 的“余维 1”批评（$K=2$ 是开锥；$K>2$ 是余维 $K-2$ 子流形）；8.5i 的相图是新的简单二分。两者把 $K\ge3$ 反学习从单个有理数例子升级为对每个非均匀策略存在的普遍现象。

## 第十二轮：定量 fragility（定理 8.5l / 报告 4.1j）

1. **动机**：复审要求把 8.5j 的 $O(\epsilon)$ 连续性升级为以“到负仿射轨道的距离”为参数的定量上下界。

2. **定理**：population std、平衡混合。令 $u_q=\Pi r_q$、$\sigma_q=\|u_q\|_\pi$、$F_q=u_q/\sigma_q$。对任意 $r_1$ 分解 $u_1=\alpha u_0+v$（$v\perp u_0$），则
$$
\mathbb E[g]=(1-1/G)\frac12\left(\frac{u_0}{\sigma_0}+\frac{\alpha u_0+v}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}}\right),
$$
正交分量为 $(1-1/G)\frac12\|v\|_\pi/\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}$，故小 $\|v\|_\pi$ 时 $\|\mathbb E[g]\|=\frac{1-1/G}{2|\alpha|\sigma_0}\|v\|_\pi(1+O(\|v\|_\pi^2))$，平行分量 $O(\|v\|_\pi^2)$。

3. **验证**：§20 用 $r_0=(0,1,2)$、$r_1=-2r_0+5+\epsilon h$、$h\perp u_0$，$\epsilon=10^{-1},10^{-2},10^{-3}$；numeric drift 与精确公式逐位一致，比值 $\|\mathbb E[g]\|_\pi/\|v\|_\pi\to0.4592793$ 与预测常数 $\frac{1-1/G}{2|\alpha|\sigma_0}=0.4592793$ 一致。

4. **定位**：这把“近似镜像的 $O(\epsilon)$ 连续性”升级为精确的线性常数与匹配上界；仍是 population std 的几何计算，不是新机制，但直接回应复审的定量 fragility 要求。

## 第十三轮：8.5l 的 $\alpha$ scope 修正与一般多 prompt 收敛定理（8.5m）

1. **8.5l scope 修正**：定理 8.5l 的“平行分量 $O(\|v\|^2)$、同一量也是上界”只在 $\alpha<0$（负仿射轨道一侧）成立；$\alpha>0$ 时平行分量是 $O(1)$。§20 增加反例：$r_1=2r_0+5$（$\alpha=2,v=0$）时 $\|\mathbb E[g]\|_\pi=0.5$，而 $\|v\|_\pi=0$，距离控制不成立。定理文字已限定 $\alpha<0$；并删除“或任何尺度等变权重”的过 claim（population std 的 $\kappa=1$；一般 $w$ 需显式乘 $\kappa=w(\sigma)\sigma$）。

2. **一般多 prompt 收敛定理（推论 8.5m / 报告 4.1k）**：对一般 prompt 分布、与群组无关的 per-prompt 权重，drift $=\nabla J+\mathcal{B}$，$\mathcal{B}=\mathbb E_q[\kappa_q\nabla J_q]-\nabla J+\mathbb E[b_q]$。定理 3.2 给出
$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
\le\frac{4(J_{\max}-J(\theta_0))}{N\eta}+4B^2+6L\eta(B^2+\sigma^2),
$$
故收敛到 $\|\nabla J\|=O(B)$ 的邻域，不是 $\nabla J=0$；镜像对使 $\mathcal{B}=-\nabla J$、$B=\|\nabla J\|_\infty$，是紧的例子。这把“镜像对特例”升级为一般多 prompt 的有限样本收敛界（复审方向 3）。

3. **验证**：§20 增加 $\alpha>0$ 反例；§21 给出 mirror/aligned/perturbed 三种 pair 的 $B$ 表，mirror 的 $B=1/6=\|\nabla J\|_\infty$ 为 worst case。五个脚本全过，定界符均为偶数。

## 第十四轮：尺度偏差的齐次性下界（定理 8.5n / 报告 4.1l）

1. **定理**：单 prompt、两 action、尺度等变 per-prompt 权重 $w$（$w(\alpha\sigma)=\alpha^{-1}w(\sigma)$）。期望 drift 为 $w(\sigma)\nabla J$，相对比 $\kappa(\sigma)=w(\sigma)$ 满足 $\kappa(\alpha\sigma)=\kappa(\sigma)/\alpha$。故对任意 $w\not\equiv0$，$\sup_{\sigma>0}|\kappa(\sigma)-1|=\infty$：不存在全 reward scale 一致无偏的尺度等变归一化；最坏情形相对偏差无界。population std 的 drift 是 $\nabla J/\sigma$，不是 $\nabla J$。

2. **数值**：§23 对 $w=1/\sigma$ 给出 $\sigma=0.01,0.1,0.5,1,2,10$ 的 $\kappa=1/\sigma$ 与 $|\kappa-1|$；$\sigma\to0$ 时偏差无界（$\sigma=0.01$ 时 99）。

3. **定位**：这是对“difficulty bias”的形式化齐次性下界（不是问题类 minimax），说明偏差不是实现细节，而是尺度等变性的必然结果；它与 8.5c/8.5e 的有限步上界、8.5m 的缺陷地板共同构成“偏差不可避免 + 预算下界”的完整图景。

## 第十五轮：多 prompt 预算的 $M$-scaling（构造族内）（定理 8.5o / 报告 4.1m）

1. **定理**：$M\ge2$ 个 prompt、均匀混合 $1/M$；前两个为 8.5c 的两 action 镜像对，其余 $M-2$ 个 reward 为常数（零梯度）。则 pooled drift 是两 prompt 镜像 drift 的 $2/M$ 倍，故
$$
|\Delta\mathrm{gap}|\le\frac{2}{M}\cdot0.50625\,\eta\delta,
\qquad
H\ge\frac{M\Delta}{1.0125\,\delta}.
$$
对 $\Delta=0.45$，$H\ge0.444M/\delta$；8.5c 上界给出 $H\le1.831M/\delta$（$G=8$）。故 worst-case budget $=\Theta(M/\delta)$，随 prompt 数线性增长，两 action、该构造族内；上下界同阶（差约 4.1 倍），不是问题类 minimax。

2. **数值**：§24 表给出 $M=2,4,8,16$ 的 lower/upper $H\delta$：$0.8889/3.6620$、$1.7778/7.3240$、$3.5556/14.6480$、$7.1111/29.2960$，线性 $M$-scaling。

3. **定位**：这把 8.5c 的两 prompt 预算下界升级为以 prompt 数 $M$ 为参数的 worst-case 界（复审方向 1 的参数化要求）；$K$ 只通过镜像对嵌入（任意 $K\ge2$）进入，reward 异质性通过 $c=10$ 进入。它仍是构造性下界 + 匹配上界，不是对算法类的深度 minimax，但给出了 $M$ 依赖的 tight scaling。

## 第十六轮：hybrid normalization 新算法（定理 8.5p / 报告 4.1n）

1. **算法**：$w_q=\lambda/\hat\sigma_q+(1-\lambda)/s_{\rm glob}$，$\lambda\in[0,1]$；$\lambda=0$ 为 global-std，$\lambda=1$ 为 per-prompt std，中间为 hybrid。
2. **定理**：$\mathbb E[g]=(1-1/G)[\lambda\mathbb E_q[\nabla J_q/\hat\sigma_q]+(1-\lambda)\nabla J/s_{\rm glob}]$。平衡镜像对使第一项为零，故 $\mathbb E[g]=(1-\lambda)(1-1/G)\nabla J/s_{\rm glob}$：**任意 $\lambda<1$ 消除精确抵消**，gap 速率 $\propto(1-\lambda)$。
3. **有限样本**：drift $=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$，$\kappa_\lambda=(1-\lambda)(1-1/G)/s_{\rm glob}$，$\mathcal{B}_\lambda=\lambda(1-1/G)(\mathbb E_q[\nabla J_q/\hat\sigma_q]-\nabla J)$；$\lambda\to1$ 时界退化，$\lambda\to0$ 时偏差地板消失但方差为 global-std 方差。§26 表：$\lambda=0,0.25,0.5,0.75,1$ 对应 $\kappa=0.875,0.656,0.4375,0.219,0$、$\|\mathcal{B}\|=0,0.348,0.696,1.044,1.392$。
4. **定位**：这是新的 hybrid 算法 + bias-variance tradeoff 定理（复审方向 4）；它把“只有 global-std 能修复”扩展为“任意 $\lambda<1$ 的连续族都能消除镜像抵消”，并给出可调的偏差-方差权衡。

## 第十七轮：实际轨迹上的收紧常数（定理 8.5r / 报告 4.1p）

1. **轨迹单调性**：$p$-动力学的 drift 为负，$p$ 从 $p_0=0.5$ 单调下降到 $p=0.4$，故整条轨迹在 $[0.4,0.5]$ 内。
2. **关键改进**：在 $[0.4,0.5]$ 上 $p(1-p)\ge0.24$，而 8.5c/8.10b 用的是保守的 $3/16=0.1875$。sample std 的两个 $p(1-p)$ 因子都替换为 $0.24$，population 的 $\sigma_0^3$ 替换为 $0.24^{3/2}$。
3. **收紧后的常数**：
   - sample std 加法平滑：$H\le1.956/((1-1/G)\delta)$，比 $3.204$ 紧 $1.638\times$；
   - population 加法平滑：$H\le1.917/((1-1/G)\delta)$，比 $3.012$ 紧 $1.571\times$（用引理 8.5s 的 $|D|\ge0.4438\delta$，取代原来的 $0.409\delta$）。
   下界 $0.889/\delta$ 与 $0.769/((1-1/G)\delta)$ 不变；固定 $G=8$ 的窗口：sample std 从 $[0.889,3.662]$ 收窄到 $[0.889,2.236]$，population 从 $[0.879,3.442]$ 收窄到 $[0.879,2.191]$。
4. **复核**：`math-check-tightening` 复核常数与单调性，`lit-check-tightening` 检索先验；两者完成后写入交付。

**复核结论（第十七轮）**：`math-check-tightening` 独立复算后判 **correct as written**：单调性、$p(1-p)\ge0.24$、$B_{\max}=5.06905$、$1.9556\approx1.956$、$2.0793\approx2.079$（旧版；本轮用引理 8.5s 的 $|D|\ge0.4438\delta$ 进一步改为 $1.917$）、因子 $1.638/1.448$（旧版；population 因子改为 $1.571$）、下界不变均正确；唯一 nit 是上界为 ODE 版本，已在注 8.5r' 补离散上界 $2.933/2.875$。`lit-check-tightening` 判 **novel**：没有先验给出这些常数或更强的有限步预算；最接近的是 2607.00152（精确有限 $G$ 恒等式）、2510.23049（arcsine 目标）、2601.23135（$O(1/\sqrt T)$ 速率）、2603.01162（U-statistic MSE）、2503.20783（Dr. GRPO）、2503.06639；建议把 8.5r 定位为“对本文 8.5c/8.10b 的收紧”，而非文献首次常数。

## 第十八轮：|D| 引理的复核与舍入修正

1. **`math-check-85s`（本轮新复核）**：判 **correct, with one rounding nit**。
   - 定义域应为 $\sigma_0\in[\sqrt{0.24},0.5]=[0.48990,0.5]$，已改；
   - 单调性：$\partial_\delta<0$（分子 $2c\sigma_0+(1+c)\delta>0$），$\partial_{\sigma_0}$ 的符号为 $\delta^2-c\sigma_0^2<0$（$c\sigma_0^2\ge2.4>\delta^2\le3/16$），最小值在 $(0.5,\sqrt3/4)$；正确；
   - 代入值 $2.25/5.069070=0.4438684\ge0.4438$，正确但很紧（0.015%）；
   - ODE $0.45/(4.5\cdot0.4438\cdot0.24^{3/2})=1.91644$，离散 $0.675/0.23485=2.87466$；为避免向下舍入，正文用 **1.917** 与 **2.875**（均为安全上界），因子 $3.012/1.917=1.5712$、$4.517/2.875=1.5711$；
   - 旧离散 population 常数应为 $0.675/(4.5\cdot0.409\cdot(3/16)^{3/2})=4.517$（不是 4.515），已改。
2. **`lit-check-85s`（本轮新复核）**：判 **not novel but not preempted**；引理是两行端点极值计算，没有独立新意；没有先验给出 GRPO 的双边 $\Theta(1/\delta)$ 预算；最接近 2601.23135（单侧速率）、2607.00152（group-size 预算）、2602.11128（prompt 权重 time-to-target）；把它定位为“对本文 8.5c/8.10b 的收紧”是恰当的。

## 第十九轮：四个方向的推导（已被第二十轮取代并修正）

1. **去掉平衡混合**：定理 8.5t（加法）与 8.5t'（二次），$O(1)$ 预算；但"平衡是必要条件"的表述过宽，第二十轮改为"正确的不变量是符号权重平衡 $W_+=W_-$"。
2. **去掉加法平滑**：8.5t'；第二十轮补成完整常数证明（引理 8.5t₀ + 128Δ/81）。
3. **去掉 $K=2$**：第二十轮给出定理 8.5u（$|A|=2$ 任意 $K$）与注 8.5u'（$|A|\ge3$ margin）。
4. **去掉 ODE**：第二十轮给出定理 8.5v/推论 8.5v'（Freedman 高概率预算）。

## 第二十轮：四个方向的完整推导与修正

1. **统一 bracketing 引理 8.5t₀**：对加法核 $E_u^{\rm add}=s-us^2/(us+\delta)\in(0,\delta/u)$、二次核 $E_u^{\rm quad}=s-us^2/\sqrt{u^2s^2+\delta^2}\in(0,\delta/(2u)]$。两个核共用同一个 $\delta_0(A)=As_{\min}/(2\max(\mu_0,\mu_1/c))$。
2. **定理 8.5t（修正版）**：用 $g=-As+\mu_1E_c^{\rm add}-\mu_0E_1^{\rm add}\in(-3As/2,-As/2)$ 得 $|g|\ge As/2$，$H\le64\Delta/(27AP_{\min}s_{\min})$。$\delta_0$ 从旧的 $As_{\min}^2/(2(\mu_0+\mu_1/c))$ 换成 $As_{\min}/(2\max(\mu_0,\mu_1/c))$（新的充分条件，旧证明的结论不变）。
3. **定理 8.5t'（二次；完整常数）**：同一 bracketing 得 $g\in(-5As/4,-3As/4)$，$|g|\ge3As/4$，$H\le128\Delta/(81AP_{\min}s_{\min})$。这取代了原来只有 $g=-As+O(\delta^2/s)$ 的草图。
4. **定理 8.5u（$|A|=2$ 任意 $K$ 的精确律）**：对未平滑 population/oracle std，$\mathbb E[g]=(1-1/G)\sqrt{\pi_0\pi_1}(W_+-W_-)(1,-1)$；零 drift $\iff W_+=W_-$（权重超平面）；logit 预算：方差 std 下为 $H=\frac{1}{2(1-1/G)\alpha}\int d\theta/\sqrt{\pi_0\pi_1}$；$\pi$-范数归一化下精确为 $H=\Delta\theta/(2(1-1/G)\alpha)$。独立 pilot std 因 $c_q$ 因子不满足精确律。$K=2$ 平衡混合只是 $\alpha=0$ 的特例；$K\ge3$ 时平衡混合既不充分（$\mu=(1/3,1/3,1/3)$、符号 $(+,+,-)$ 有 $\alpha=1/3$）也不必要（$\mu=(1/2,1/4,1/4)$、符号 $(+,-,-)$ 有 $\alpha=0$）。这把"平衡混合"降级为 $K=2$ 的巧合，把**符号权重平衡**升格为正确不变量。
5. **注 8.5u'（$|A|\ge3$）**：$\|\mathbb E[g]\|\ge(1-1/G)\operatorname{dist}(0,\operatorname{conv}\{F_q\})$；零 drift 集在 $d=|A|-1\ge2$ 时是 $d$ 个标量方程（$K=3,|A|=3$ 余维 2）。与 8.5f 的反学习（开条件）区分：零 drift 薄，反学习不必薄。
6. **定理 8.5v + 推论 8.5v'（随机轨迹）**：Freedman 有界增量超鞅预算给出显式 $N_\beta$；$G=2$、$\eta\le\delta/(500\log(3/\beta))$ 时 $N_\beta\le6000L/\delta^2$、$H_\beta\le12/\delta$，以概率 $1-\beta$ 达到 $p\le0.4$。一般 $G$ 的停时版本为 $N_\beta=O(\sqrt{G-1}L/((1-1/G)\delta^2))$。这把"随机轨迹不适用"的 scope 声明换成了实际的高概率定理；代价是步长需 $\Theta(\delta/\log)$、步数 $\Theta(\log/\delta^2)$。
7. **定理 8.5x（有限步预算的精确渐近常数）**：$\lim_{\delta\to0}\delta H(\delta)=C_G=\frac{2c}{c-1}\int_{0.4}^{0.5}dp/(p(1-p)P_G(p))$，$P_G=1-p^G-(1-p)^G$；$G=8$ 时 $C_8\in[0.9081,0.9170]$；逐点双边界给出 $C_G/\delta\le H(\delta)\le C_G/\delta+O(1)$，即真实常数恰为 $C_G$（旧固定上界 $3.662/\delta$ 仍松约 $4\times$，**不**收敛到 $C_G$）；8.5c 的下界从 $0.889/\delta$ 提高到 $0.9081/\delta$；population 版本 $0.901/(1-1/G)$。$C_G$ 随 $G$ 单调降向 $C_\infty=0.9010$，$G=8$ 只差 $0.8\%$–$1.8\%$，给出预算视角下的 $G$ 选择判据（注 8.5x''）。证明用 8.5b 的精确律（$f\to1/c$ 于 $s>0$、$s=0$ 质量 $P_0$）+ 控制收敛；`math-check-x` 发现显示式中多余的 $4.5$，已删；其复核判其余（$P_G$、积分、$[0.9081,0.9170]$、population $0.901$）正确。验收随后指出：旧固定上界并不收敛到 $C_G$，先前“上界渐近值重合/窗口坍缩”的措辞错误；已改为逐点双边界 $C_G/\delta\le H\le C_G/\delta+O(1)$，并明确旧上界 $3.204/((1-1/G)\delta)$ 只是更松的有限 $\delta$ 界（$G=8$ 时 $3.662/\delta$，约 $4\times$）。最终版由 `math-check-x2` 独立复核，判 **CORRECT**：括号不等式、$P_G$ 的 $s=0$ 质量、$C_G/\delta\le H\le C_G/\delta+O(1)$ 的方向、$C_8\in[0.90813,0.91704]$、$C_\infty=0.90103$、population $0.901/(1-1/G)$ 均正确；其唯一 caveat（$3.662$ 已含 $(1-1/G)$）已在正文改为 $3.204/((1-1/G)\delta)$。`lit-check-x` 判 novel but incremental，无先验的 GRPO 精确常数结果。
8. **定理 8.5w（零 drift 分布与真/伪稳定点）**：对任意 per-prompt 正权重、任意含双 ordering 的 pool，存在 $\mu>0$ 使 $\mathbb E[g]=0$ 精确成立（$K=2$ 时 $\mu=(\psi_1,\psi_0)/(\psi_0+\psi_1)$；一般 $K$ 用侧质量 $t_\pm=s_\mp/(s_++s_-)$）。$K=2$ 时 $\nabla J\propto\sigma_0\sigma_1(w_1-w_0)$，故 global std 的零 drift 恰为 $\nabla J=0$（真稳定点），per-prompt std 的零 drift 是伪稳定点；平滑只让 $\mu$ 随 $\delta$ 移动，hybrid/重加权只消除平衡镜像对。`math-check-w` 指出先前“区间相交”判据错误（侧质量不是固定的 $1/2$），已按 $t_\pm=s_\mp/(s_++s_-)$ 修正为普适构造。
9. **定理 8.5y（平滑阶数律）**：$w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$，$\varphi(0)=1$、前 $p-1$ 阶导数为零、$\varphi^{(p)}(0)\ne0$ $\Rightarrow$ $\|\mathbb E[g]\|_\pi=\frac12(1-1/G)|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|=\Theta(\delta^p)$；漂移部分对**任意 $|A|\ge2$** 成立（去掉 2-action 假设，$|A|$ 只进常数），$|A|=2$ 时 $H=\Theta(\delta^{-p})$。加法/二次是 $p=1,2$。这把 8.5c/8.5e 统一为一条机制性阶数律，并给出设计后果（低阶核预算更小；未平滑 $p=\infty$ 是精确抵消端点）。
10. **定理 8.5z（二值 reward 的方向平衡抵消）**：$K=|A|$ 个 one-hot 二值 prompt（$r_q=e_q$）、共享 $\pi$、population std、$\mu_q\propto\sigma_q$ 时 $\mathbb E[g]=0$ 精确成立而 $\nabla J=\sum_q\mu_q\pi_q(e_q-\pi)\ne0$（$\pi=(0.5,0.3,0.2)$ 时 $\sigma=(0.2,0.158745,0.105830)$、$\mu=(0.430501,0.341699,0.227800)$、$\nabla J=(0.033590,-0.006486,-0.027104)$）。一般地 $\mathbb E[g]=(1-1/G)\sum_q\mu_q u_q/\sigma_q$，零 drift $\iff$ $\pi$-范数单位方向 $u_q/\sigma_q$ 的凸组合为零（方向平衡）；镜像对是 $|A|=2$ 特例。这修正了报告中“二值 reward 下精确抵消不适用”的错误自我限制，把零 drift 域扩展到标准 RLVR。`math-check-z` 判 **CORRECT**：$\|e_q-\pi\|_\pi^2=\pi_q(1-\pi_q)^2+\sum_{a\ne q}\pi_a^3$（原先误写为 $\pi_q(1-\pi_q)$，已改），$\sigma,\mu,\nabla J$ 数值与 $\mu_q/\sigma_q$ 常数性均复核一致；零 drift 证明只用 $\mu_q/\sigma_q$ 为常数与 $\sum_q u_q=0$，不依赖 $\sigma$ 的闭式。`lit-check-z` 判 **novel（small but genuine）**：无先验的跨 prompt 二值零 drift 条件；最接近的是 2607.00152（组内）、2603.06743（把 per-sample 梯度的凸包用于稳定性界，而非消失条件）、2601.23135（global-vs-per-prompt 对齐，速率语言）、2602.11128（prompt 权重优化）；凸包/最小范数点几何是经典的，贡献在于二值 RLVR 的显式混合族实例；其评价是“与既有 budget/defect 结果结合可望支撑主会投稿，但单独不足以撑起全文”。
11. **定理 8.5y 的复核**：`math-check-y` 判 **CORRECT**（$\Pi A=0\Rightarrow\Pi r_1=-c\Pi r_0$、$\sigma_1=c\sigma_0$、$\nabla J_1=-c\nabla J_0$ 对任意 $|A|$ 成立；$\varphi(\delta/\sigma_q)$ 的单位向量分解、Taylor 括号、$p=1,2$ 的识别、$H=\Theta(\delta^{-p})$ 均正确）；其三个 caveat 已落实：(i) 下降要求 $\varphi^{(p)}(0)<0$ 已写入正文；(ii) $w_\delta$ 不尺度等变，已改引一般 $\sigma$-权重 drift 恒等式而非 8.5n；(iii) 与 8.5c/8.5e 的统一仅在指数层面，已注明常数因 sample/population 而异。`lit-check-y` 判 **incremental-to-novel**：无先验工作陈述“阶数 $=$ 指数”（最接近 2601.23135、2607.00152；相邻的 Mei et al. 2009.12011 plateau 速率与 2111.00185 的 Łojasiewicz 指数给出速率，但机制是 Taylor + 标准 bias-floor）；其评价是“若以任意 $|A|\ge2$ 的一般机制 + 精确常数来组织，主会可讨论，否则 workshop”。本包的 8.5y（任意 $|A|$ 机制）+ 8.5x（精确常数）正是按这一框架组织的。
12. **复核（本轮新增，均为 pencil-and-paper）**：`math-check-t20` 判 CORRECT（引理 8.5t₀、8.5t、8.5t' 的 bracketing、δ₀ 与 64/27、128/81 常数）。`math-check-u` 首轮发现两处：8.5u 少了方差 std 与 π-范数尺度的换算因子 $\sqrt{\pi_0\pi_1}$，以及独立 pilot std 的 $c_q$ 因子破坏精确律；已在 8.5u/注 8.5u''/注 8.5l'' 修正，二次复核判 CORRECT。`math-check-v` 发现 $G=2$ 时 $1-1/G=1/2$ 被漏掉，8.5v' 常数已改为 $N_\beta\le6000L/\delta^2$、$H_\beta\le12/\delta$、上穿指数 $\ge9L$，二次复核判 CORRECT。`math-check-w` 首轮发现平滑 sample std 并不尺度等变，且“$\mu\propto c^{-1}$ 固定侧质量”的构造错误（侧质量不是 $1/2$）；最终版改为普适构造：取侧质量 $t_\pm=s_\mp/(s_++s_-)$，并给出 $K=2$ 的 $\nabla J$ 公式与真/伪稳定点判据；其最终复核判 **CORRECT**（$t_++t_-=1$、$t_+s_+=t_-s_-$、$\nabla J=\sqrt{\pi_0\pi_1}\sigma_0\sigma_1(w_1-w_0)/(\sigma_0w_0+\sigma_1w_1)$、global/per-prompt/hybrid/平滑四个情形均正确）。`lit-check-t20` 判 8.5u “not preempted but thin”、8.5v “standard technique, novel instantiation”；`lit-check-w` 判 8.5w 为 “trivial（至多 tidy lemma）”，均未发现先验的 GRPO 版精确零集/高概率预算。

## 第二十一轮：算法级结论（任意 $|A|$、minimax、独立策略、采样修复）

1. **定理 8.5aa（任意 $|A|\ge2$ 的有限步预算）**：沿轨迹 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$、$\delta\le\varepsilon\sigma_{\min}$ 时
$$
\frac{dJ}{dH}=\frac14\left(1-\frac1G\right)(c-1)|\mathrm{bracket}|\sigma_0\ge\frac14\left(1-\frac1G\right)(c-1)c_p\delta^p\sigma_{\min}^{1-p},
$$
故 $H\le4\Delta\sigma_{\min}^{p-1}/((1-1/G)(c-1)c_p\delta^p)$，$c_p=|\varphi^{(p)}(0)|(1-c^{-p})/(2p!)$。这把 8.5c 的两动作有限步定理去掉 $|A|=2$ 假设；$p=1$ 时与 $\sigma_{\min}$ 无关。代价是显式轨迹条件 $\sigma_0\ge\sigma_{\min}$（$|A|=2$ 自动满足；$|A|\ge3$ 要求不趋近 reward 确定边界）。

2. **定理 8.5ab（常数权重的 minimax 最优性）**：one-hot 二值族上，对任意非常数 $\varphi$ 取 $\mu_q\propto1/\varphi(\sigma_q)$ 得 $\sum_q\mu_q\varphi(\sigma_q)u_q\propto\sum_qu_q=0$，而 $\nabla J=\sum_q\mu_q\pi_q(e_q-\pi)\ne0$（$\mu$ 非均匀），故保证对齐率 $g(\varphi)\le0$；常数 $\varphi\equiv w$ 给 $g=(1-1/G)w>0$。因此**常数权重（global std）是唯一使最坏对齐为正的 per-prompt 加权**，与平滑阶数/核形状无关——任何 per-prompt 核都能被某个 prompt 分布精确致零。

3. **定理 8.5ac（prompt-dependent policy：慢化消失）**：独立策略 $\theta_q$、目标 $\bar J=\sum_q\mu_qJ_q(\theta_q)$、更新 $\dot\theta_q=w_q\nabla J_q(\theta_q)$ 时
$$
\frac{d\bar J}{dH}=\sum_q\mu_qw_q\|\nabla J_q(\theta_q)\|^2>0
$$
对任意 $K,|A|$、reward、核与 $\delta$ 成立；$\|\nabla J_q\|\ge\sigma_{\min}$ 时预算 $H\le\Delta/(\sigma_{\min}^2\sum_q\mu_qw_q)=O(1)$。故 $\Theta(\delta^{-p})$ 慢化是**共享参数**现象：独立策略下 per-prompt 归一化只是各块的正常时间重参数化。

4. **定理 8.5ad（$\sigma$-加权采样的精确修复）**：任意 $K,|A|$、任意 reward（不需要镜像对），若 $\nu_q\propto\mu_q\sigma_q$ 且使用 $u_q/\sigma_q$，则
$$
\mathbb E_{q\sim\nu}[u_q/\sigma_q]=\frac{\sum_q\mu_qu_q}{\sum_q\mu_q\sigma_q}=\frac{\nabla J}{\sum_q\mu_q\sigma_q},
$$
且 $\nu\propto\mu\sigma$ 唯一。这把零 drift 定位为**采样分布错配**，并给出与 global std 不同的分布级修复（IS-GRPO 机制）。

5. **复核**：`math-check-aa` 判 8.5aa/8.5ab **CORRECT**，并提出 8.5ab 的三处表述修正（$w$ 是完整权重而非核、补 $(1-1/G)$、唯一性到正标量倍），均已落实；`math-check-ac` 判 8.5ac **CORRECT**（但指出 block-separable 目标与 pooled 目标不是同一问题，已在正文加 scope 说明）与 8.5ad **CORRECT**（但唯一性证明需“固定范数、扰动方向”，且平滑核下不正比于 $\nabla J$；均已修正，8.5ad 已限定为未平滑 $\delta=0$）。`lit-check-new` 的判定：8.5aa **incremental**（自身 8.5y/8.5c 的簿记推广）；8.5ab **novel**（survey 范围内无 per-prompt 加权上的 minimax/唯一性定理；Dr. GRPO/DAPO 对常数归一化只有非正式论证）；8.5ac **novel**（“慢化是共享参数现象”的分野在 survey 范围内未出现）；8.5ad **incremental / 实质上可能被 IS-GRPO 抢先**，唯一性是唯一可辩护的新点；整体评价“strong workshop/spotlight，不对比 2601.23135 的唯一性证明则不算明确的主会”。已在 §9 的 2601.23135 行加入 8.5ad 的精确/唯一性对照。
6. **验收反例后的修正（本轮）**：
   - **8.5ab 更正**：原陈述“任意非常数 $w$ 都有 $g(w)\le0$”为假——反例 $w(\sigma)=1$（$\sigma\le1$）、$w(\sigma)=1+\varepsilon(\sigma-1)$（$\sigma>1$）在可达集 $R\subset(0,1/4]$ 上恒为 $1$，故 $\mathbb E[g]=(1-1/G)\nabla J$。正确陈述是：**在可达集 $R$ 上变化的 $w$ 满足 $g(w)\le0$；在 $R$ 上为常数 $\kappa$ 的 $w$ 满足 $g=(1-1/G)\kappa>0$**；唯一性只在 $R$ 上（$R$ 之外任意取值不可区分）。
   - **8.5w 更正**：删除错误的 sample-std 幅度闭式 $\psi_q=\tfrac12|\Delta_q|\mathbb E[w_q\mathbf 1\{R_0\ne R_1\}]$（$G=2,\delta=0$ 时给 $P$，实际 $\mathbb E[g_q]=P/2$）；改为 $\psi_q>0$（路径wise 奇性），耦合加法情形用 8.5b 的 $\mathbb E[s_X^2/(s_X+\delta)]$。
   - **8.5e 更正**：每步进度 $4.5\cdot(3/16)C_{\rm low}\delta^2$ 的反比是 $32/27$，不是 $512/81$；$G=8$ 窗口上端 $33.79\to6.34$。
   - **参数化口径**：注 8.5u'' 声明 8.5u 的向量 drift 与 8.9/8.5c/8.5x 的标量 drift 相差因子 $2$（$g_{\rm scalar}=(\mathbb E[g])_0-(\mathbb E[g])_1$）。
   - **纯理论**：`proof/08` 的“实测 $H\delta$”、ODE 数值表与 `verify_*.py` 引用已删除；只保留解析陈述。

7. **复核**：`lit-check-fix` 判 **novel (narrow), effectively incremental-strength**：无先验的“对齐率对权重函数的 minimax 分类”；最接近 2601.23135（IS-GRPO，预占了 σ-采样修复的动机与 8.5ad 的定性内容）、REINFORCE++（2501.03262，global 近似无偏的经验论断）、2602.11128（prompt 权重的 time-to-target）；并指出 $g$ 对 $w$ 正齐次，使“maximizer”措辞不当——已改为“使 $g>0$ 的权重恰为在 $R$ 上为常数者”的正性分类，并在 4.1x 加入 REINFORCE++ 对照。`math-check-fix` 判 **CORRECT on all four**：(A) $\Sigma u_q=0$、$\mu\propto1/w$、$\nabla J=0\iff\mu$ 均匀、$w\equiv\kappa$ 于 $R$ ⇒ 正对齐，唯一性只在 $R$ 上；(B) $G=2,\delta=0$ 时路径系数为 $(|\Delta|/4)w=1/2$，$\mathbb E[g_q]=P/2$，旧式给 $P$ 是错的；(C) $4.5\cdot(3/16)=27/32\Rightarrow H\le32\Delta/(27C_{\rm low}\delta^2)$，$C_{\rm low}=0.08418$、$0.5333/C_{\rm low}=6.34$；(D) 因子 $2$ 的换算式正确。
8. **第 2 轮验收后的修正（本轮）**：
   - **8.5ab 量化缺口已补**：改为“逐 $\pi$ 二分”——若 $w$ 在 $T_\pi=\{\sigma_q(\pi)\}$ 上不全相等，则 $\mu\propto1/w$ 致零；若在 $T_\pi$ 上为常数 $c_\pi$，则 drift $=(1-1/G)c_\pi\nabla J$。因此 $g(w)>0\iff w$ 在**每个**可达三元组 $T_\pi$ 上为常数；并补上“每个 $T_\pi$ 上常数 ⇒ 整体为正”的证明。“在 $R$ 上常数”只作为充分条件（注 8.5ab'），不再声称它与 (ii) 等价。
   - **8.5ad 唯一性改为强意义**：仅当同一个 $\nu$ 对**所有 reward 配置**都给出 $\mathbb E_\nu[g]\propto\nabla J$ 时，$\nu_q\propto\mu_q\sigma_q$ 唯一；固定 pool 不唯一——$K=2$、$F_0=-F_1$ 时任意与 $\mu_0-\mu_1$ 同号的 $\nu_0-\nu_1$ 都可。定理正文与证明均加入该反例。
   - **8.5aa 常数说明**：$c_p$ 中的 $1/2$ 是 Taylor 余项的安全余量；$\delta/\sigma_{\min}\to0$ 时系数可取 $|\varphi^{(p)}(0)|(1-c^{-p})/p!$（渐近紧）。
   - **纯理论残留**：`proof/08:360` “数值反例”改为“解析反例”；`:1149` “数值 $C_D$”改为“参数 $C_D$（不代入数值）”。
9. **复核**：`math-check-fix2` 判 **CORRECT**，两点 caveat 已落实——(A) “$g>0\iff$ 每个 $T_\pi$ 上常数”需加 $\inf_\pi c_\pi>0$（否则 $c_\pi\to0$ 时 $g=0$），已在定理/report/README 补上；(B) 8.5ad 的逐项比较只在方向独立时严格（$K\le|A|-1$），唯一性已限定为“方向独立族”，并保留固定-pool 的 $K=2$ 反例。
10. **§9 表格旧声明修正（验收第 3 轮发现）**：`report.md:668` 的 2601.23135 行原写 8.5ad“在 $\sigma_q>0$ 上唯一”，与定理 4.1z 的固定-pool 反例矛盾；已改为“唯一性限于方向独立族，固定 pool 不唯一；见定理 4.1z”。`math-check-fix2` 只检查了定理文本，未检查报告表格，故该矛盾由验收发现并修正。
11. **定理 8.5ae（二次平滑的精确常数）**：$|\mathbb Eg|=\frac{c^2-1}{2}\delta^2E[s_X^2/(AB(B+cA))]$，$A=\sqrt{s_X^2+\delta^2}$、$B=\sqrt{c^2s_X^2+\delta^2}$；对 $s_X>0$ 有 $s_X^2/(AB(B+cA))\to1/(2c^2s_X)$，故 $|\mathbb Eg|/\delta^2\to\frac{c^2-1}{4c^2}E[1/s_X;s_X>0]$，代入 $H=\int dp/(p(1-p)|\mathbb Eg|)$ 得
$$
\lim_{\delta\to0}\delta^2H(\delta)=C'_G=\frac{4c^2}{c^2-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)E[1/s_X;s_X>0]},\qquad \frac{C'_G}{\delta^2}\le H\le\frac{C'_G}{\delta^2}+O(1).
$$
与 8.5x（加法，常数由 $P(s_X>0)$ 决定）一起，两种平滑的 $\Theta(\delta^p)$ 常数都被解析确定，不需要数值输入。

12. **复核**：`math-check-ae` 判 **接近 CORRECT，发现一处系数错误**——由 8.5e 的 $\mathbb E[g]=\tfrac12\mathbb E[f]$，证明的第一式应为 $|\mathbb Eg|=\frac{c^2-1}{2}\delta^2E[s^2/(AB(B+cA))]$，原文误作 $\frac{c^2-1}{4}$（差 2 倍）；最终常数 $C'_G$ 不受影响（用 $\tfrac12\cdot\tfrac{1}{2c^2s}=\tfrac{1}{4c^2}$ 恰好一致）。已把第一式改为 $\frac{c^2-1}{2}$；其余（极限、$1/(2c^2s)$、逐点双边界、$C'_G=4c^2/(c^2-1)\int\cdots$、有限和、双边界）均判正确。**验收第 4 轮补正 remainder 缺口**：逐点下界的相对误差应为 $O(\delta^2/s_X^2)$（由 $A=s\sqrt{1+x}$、$B+cA=cs(\sqrt{1+x/c^2}+\sqrt{1+x})$，$x=\delta^2/s^2$），不是 $O(\delta)$；已改为 $1-O(\delta^2/s_{\min}^2)$，从而 $H\le C'_G/\delta^2+O(1)$ 严格成立（原写法只给出 $O(1/\delta)$）。
13. **定理 8.5af（MSE 最优的 prompt 采样）**：$v_q=u_q/\sigma_q$、$g_*=\nabla J/S$、$m=\sum_q\nu_qv_q$，则 $\mathrm{MSE}(\nu)=\|m-g_*\|^2+(1-\|m\|^2)/N$；最优 $m^*=\Pi_{\mathrm{conv}\{v_q\}}(g_*/(1-1/N))$（$N>1$）、$N=1$ 时取 $\arg\max\langle m,g_*\rangle$。任务采样（$m=\sum\mu_qv_q$，有偏）与 $\sigma$-倾斜采样（$m=g_*$，零偏）是两个端点；$N$ 小时方差项主导、最优 $m$ 被推向范数最大的顶点，$N$ 大时 $m\to g_*$；$m^*\to g_*$、$\min_\nu\mathrm{MSE}\to0$。这给出一个可操作的 prompt 采样规则（需 pilot 估计 $g_*$）。
14. **复核**：`math-check-af` 判 **mostly CORRECT**，两点 caveat 已落实：(i) $v_q=u_q/\sigma_q$ 的单位性要求 $\sigma_q:=\|u_q\|_\pi$（8.5l 约定；8.5u 的方差 std 约定下范数为 $\sqrt{\pi_0\pi_1}$，不可混用），已在定理中显式定义；(ii) 原文“$N$ 小时 $m$ 靠近 0”方向写反——$N$ 小时方差项 $(1-\|m\|^2)/N$ 主导，最优 $m$ 被推向范数最大的顶点，$N$ 大时才 $m\to g_*$；已在定理、report 4.1ab 与注 8.5af' 改正。其余（MSE 分解、投影最优性、$N=1$ 的线性退化、$m^*\to g_*$、任意 $m\in C$ 可实现）均判正确。
15. **8.5aa 常数去余量（验收第 5 轮）**：原 $c_p$ 固定含 $1/2$，被指“比直接计算松 2 倍”；现改为对任意 $\eta\in(0,1)$ 的 $c_p(\eta)=(1-\eta)|\varphi^{(p)}(0)|(1-c^{-p})/p!$，条件是 $\delta\le\varepsilon(\eta)\sigma_{\min}$ 使 Taylor 余项 $\le\eta$ 倍首项；$\eta\to0$ 时系数趋于渐近紧值。定理、证明、report 4.1w 已同步。
16. **8.5af 的文献定位（验收第 5 轮）**：report §9 新增一行对照经典重要性采样/最优分配（Neyman allocation、defensive IS）；`lit-check-af` 判 **novel but incremental**：未检索到 GRPO/PG 中给出 $\Pi_{\mathrm{conv}\{v_q\}}(g_*/(1-1/N))$ 形式的 MSE 最优 prompt 分布（最接近 2601.23135 的 IS-GRPO 只做无偏对齐、2602.11128 的 success-probability 目标、2503.20783 的去偏、2603.01162 的固定采样 MSE、2507.11269/2610.02828 的方差最优重采样）；其数学本质是经典 Neyman allocation / multiple importance sampling / constrained shrinkage 的凸 QP 特化，故单独不足以抬到主会，定位仍 workshop。report §9 已加入对应行。
17. **定理 8.5ag（免 pilot 的两阶段自适应采样）**：$N_1$ 样本估 $\hat g_*$，$N_2$ 样本按 $\nu^*(\hat g_*)$ 采样，则 $\mathbb E\|\hat g-g_*\|^2\le2\mathrm{MSE}^*(N_2)+2/(N_1(1-1/N_2)^2)+1/N_2$；$N_1=N_2=N/2$ 时为 $2\mathrm{MSE}^*(N/2)+4/(N(1-2/N)^2)+2/N=O(1/N)$（$N\ge20$ 时附加项 $\le7/N$）。这把 8.5af 的 oracle 采样规则变成免 pilot 的端到端保证（投影的 1-Lipschitz 性使 pilot 误差只放大常数倍）。
18. **复核**：`math-check-ag` 判 **CORRECT**：$1$-Lipschitz 投影 + $\|a+b\|^2\le2\|a\|^2+2\|b\|^2$ 给出 $2/D^2\cdot\mathbb E\|\hat g_*-g_*\|^2+2\|m^*-g_*\|^2$，$2\mathrm{MSE}^*$ 项支配；$(1-\|\hat m\|^2)/N_2\le1/N_2$；附加项 $\le7/N$ 的阈值精确为 $N\ge10+\sqrt{80}\approx18.95$（故 $N\ge20$ 成立）。
19. **报告/主定理表的常数同步（验收第 6 轮）**：`report.md:379` 的定理 4.1e 显示式仍写 $512/81$，与同段文字、`proof/08:291` 的 $32/27$ 及数值 $6.34/\delta^2$ 矛盾；已改为 $32\Delta/(27C_{\rm low}\delta^2)$，并删去解释句中的旧值。`proof/07:246` 的旧窗 $[0.5345,33.79]/\delta^2$ 与“实测 $0.761$”也已改为 $[0.5345,6.34]/\delta^2$。全交付扫描确认无其它 $512/81$、$33.79$、$4.515$、$2.079$、$1.916$、$0.54$、$2.874$、$2.190$、$2.235$ 残留。
20. **复核**：`lit-check-ag` 判 8.5ag 为 **incremental**：(a) 无论 GRPO/PG 还是 adaptive IS 都没有“MSE 最优 proposal 的两阶段 plug-in + 显式 $2\mathrm{MSE}^*+O(1/N)$ 常数”的陈述；最接近的 IS 类比 Aeckerle-Willems et al.（arXiv:2605.19989）做 pilot/estimation 分离与 $O(1/n)$ 加 proposal 近似偏差，但无投影与 oracle 常数；(b) 最近先验为 He–Owen 2014（MIS 最优混合权重）、Veach–Guibas 1995（constant-factor oracle）、Cappé et al. 2008 / Delyon–Portier 2018（AIS 估计最优 proposal）、Neyman allocation plug-in；(c) 各元素都是分层抽样/IS 理论的初等 staple，正确干净但 workshop 级，除非配实证增益。
21. **定理 8.5ah（最小范数方向平衡修复）**：给定目标 $g_*$ 与当前更新均值 $m$，使 $\langle m+u,g_*\rangle_\pi\ge0$ 的最小范数加性修正为 $u^*=-\min(0,\langle m,g_*\rangle_\pi)g_*/\|g_*\|_\pi^2$（半空间投影）；$u^*_\varepsilon=u^*+\varepsilon g_*/\|g_*\|_\pi$ 给出对齐 $\varepsilon\|g_*\|_\pi$、范数 $\max(0,-\langle m,g_*\rangle_\pi)/\|g_*\|_\pi+\varepsilon$，预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$。与 8.5ad（分布级）、8.5af（统计最优）互补，且不需要 pilot（population std 下 $g_*$ 由同一批观测直接算出）。这直接交付实现要求中的“最小范数方向平衡修复”。
22. **定理 8.5ai（统一主定理）**：把 8.5y（任意 $|A|$ drift $\Theta(\delta^p)$）、8.5aa（任意 $|A|$ 预算）、8.5x/8.5ae（$|A|=2$ 精确常数 $C_G,C'_G$）组织为一个主定理，共享 $\sigma_1=c\sigma_0$、$\nabla J_1=-c\nabla J_0$ 的骨架；$K$ 只进入混合权重。
23. **复核**：`math-check-ah` 判 **8.5ah CORRECT**（投影、范数、预算、全空间最小范数；唯一 nit 是等号仅在 $\langle m,g_*\rangle\le0$ 时成立，已改为 $\ge$）与 **8.5ai CORRECT**（(i)(ii) 与 (iii) 的 scope；并指出“任意 $K$”只对两 prompt 镜像对成立，已改为“两 prompt 镜像对 + 额外零梯度 prompt”）。`lit-check-ah` 判 8.5ah **preempted**：半空间投影是 Boyd–Vandenberghe §8.1.1 的教科书闭式，A-GEM（1909.02691）对 $\langle\tilde g,g_{\rm ref}\rangle\ge0$ 的公式与之逐字相同，PCGrad（2001.06782）、safety-layer（Dalal 2018）、CUP/PCPO（2209.07089）用同一 primitive；GRPO-specific 的原创性仅在于 (a) $g_*$ 由同一批观测算出、(b) 对齐代入 drift 得到预算，属两行推论，仍 workshop。
24. **定理 8.5aj（零 drift 几何–预算字典）**：$\mathbb E[g]=(1-1/G)\sum\mu_qv_q$，零 drift $\iff\sum\mu_qv_q=0$；$0\notin\mathrm{conv}\{v_q\}$ 时 $\|\mathbb E[g]\|\ge(1-1/G)\delta_{\rm hull}$、$|dJ/dH|\ge(1-1/G)\delta_{\rm hull}\|\nabla J\||\cos\phi|$（$\cos\phi\ge0$ 前进、$<0$ 反学习）。$|A|=2$ 的 $W_+=W_-$、one-hot 正张成、一般池 $O(1)$ 预算统一为实例；$\delta_{\rm hull}=0$ 不蕴含零 drift。`math-check-ajk` 指出初版漏了 $|\cos\phi|$（$\cos\phi<0$ 时预算不成立），已改为 $|dJ/dH|$ 并加符号说明；`lit-check-ajk` 判 **incremental**（MGDA/Pareto、Bertsekas gradient-related、Burke gradient sampling 均为经典），已在注 8.5aj' 如实标注。
25. **定理 8.5ak（唯一无偏 ≠ MSE 最优）**：$\sigma$-倾斜无偏、MSE $(1-\|g_*\|^2)/N$；8.5af 的最优 MSE 严格更小，条件是**存在 $m\in C$ 使 $\langle m,g_*\rangle>\|g_*\|^2$**（$g_*$ 不是支撑点），否则投影可退化为 $g_*$、等号成立。`math-check-ajk` 用垂直中线反例证明“$g_*$ 在相对内部”不充分，已据此改写假设与证明；`lit-check-ajk` 判 **incremental**（偏差–方差/Stein 教科书；2511.03710/2602.05165 已在 RLVR baseline 上示出无偏但 MSE 次优）。
26. **定理 8.5al（广义匹配律）**：两 prompt、平衡混合、population std，$u_1=\alpha u_0+v$、$v\perp u_0$、$\alpha<0$，$\Delta=\|v\|_\pi$ 时 drift $=\Theta(\Delta)$；但 $J$-进度 $=\frac14(1-1/G)\Delta^2B$、$B=\Theta(1/(|\alpha|\sigma_0))$，故预算 $H=\Theta(1/\Delta^2)$（初版误写为 $\Theta(1/\Delta)$）。**两种扰动**：权重/平滑扰动（$\sigma_q\mapsto\sigma_q+\delta$）给平行 drift、预算 $\Theta(1/\delta)$；reward 正交扰动给正交 drift、预算 $\Theta(1/\Delta^2)$。`math-check-al` 指出证明中 $\langle u_0,F_0+F_1\rangle$ 漏了 $\sigma_0$ 因子、且 $B$ 必须含 $(1+\alpha)\sigma_0$ 与 $1/\sqrt D$ 两项，已修正；最终判 **CORRECT**。
27. **定理 8.5am（minimax 最优加权）**：设计取采样分布 $w$、估计量为样本均值，风险 $=\|m-g\|^2+(1-\|m\|^2)/N$；minimax 设计为 $m^\star=\arg\min_{m\in C}\{(1-1/N)\|m\|^2+\max_q(1-2\langle m,v_q\rangle)\}$（一般池为 SOCP）。两 prompt 唯一解为等权中点、风险 $\frac{(1-s)(N+1)}{2N}$；**antipodal 池（$C=-C$）上 $m^\star=0$、最坏风险 $1+1/N$**（各 $g$ 上为 $\|g\|^2+1/N$），即镜像对的零 drift 加权恰是 minimax 最优加权，8.5u/8.5z 的“病态”在权重不确定时是最优稳健设计；专门化 vs 稳健的最坏风险比为 $4N/(N+1)$。这把“对 prompt 分布 minimax 最优的加权”落成闭式，并把零 drift 结果重新解释为稳健最优。`math-check-am` 判 (i)(ii) 正确、指出 (iii) “风险恒为 $1+1/N$” 应为“最坏风险”（各 $g$ 上为 $\|g\|^2+1/N$）、且 (iv) 的端点风险应为 $\frac12+\frac1{2N}$（初版误写 $\frac14$），已改。`lit-check-am` 判 **incremental（一般形式接近 preempted）**：Duchi–Namkoong（1810.08750）已把 minimax 解写成 Chebyshev 中心并给出插值；Beck–Eldar（SIMAX'07）、Eldar–Beck–Teboulle（TSP'08）已证明 minimax 估计支配约束最小二乘；中心对称体的 Chebyshev 中心是原点亦为标准事实。已在注 8.5am'' 与 §9 如实标注，本文只主张 GRPO 实例化（可实现均值集 = 方向凸包；antipodal 池的零 drift 加权 = minimax 加权；专门化/稳健精确风险比）。
28. **定理 8.5an（prompt 级分离与交换率）**：冲突度 $\rho_q=\max_{r\ne q}(-\langle v_q,v_r\rangle)$，若 $\mu_q<\rho_q/(1+\rho_q)$ 则 prompt $q$ 必然被损害（镜像对阈值 $1/2$ 且不可改进）。镜像对上两人进步恰反号、被损害者总是权重较小者（与 $c$ 无关）；总进步在 $\mu_0>c\mu_1$ 或 $\mu_0<\mu_1$ 时为正，$1<\mu_0/\mu_1<c$ 是“损害少数方且总目标下降”的无进步带（初版误写为“仅在 $\mu_0>c\mu_1$ 时为正”，`math-check-anp` 给出 $\mu_0=0.05,\mu_1=0.1,c=10$ 的反例后已修正）；$\mu_0>c\mu_1$ 时交换率 $=\mu_0/c-\mu_1\le1/c$（初版未限定时符号会错，已修正）；镜像对上不存在“总进步 $>0$ 且无人受害”的配置。这把“方向平衡”从总 drift 层面推进到每个 prompt 的受害层面，是共享参数下冲突不可消除的定量表述。`math-check-anp` 指出 (iii) “仅在 $\mu_0>c\mu_1$ 时为正” 漏了 $\mu_0<\mu_1$ 的情形（反例 $\mu_0=0.05,\mu_1=0.1,c=10$），且 (iv) 的交换率仅在 $\mu_0>c\mu_1$ 时符号正确、$H$ 步余项应为 $O(H\eta^2)$，均已修正。`lit-check-anp` 判 **incremental（接近平凡）**：受害阈值是标准下降方向检验（PCGrad tragic triad、CAGrad、FairGrad、MT-GRPO 2602.05547 均有相关内容），交换率在 $J_1=-cJ_0$ 下是函数关系的重述；真正新的只有“正总进步 + 无人受害”的不可能性陈述（简单）。已在注中如实定位。
29. **定理 8.5ao（clipping 惰性区/饱和 + MDP 归约）**：$\sup|\rho_i-1|\le\epsilon$ 时 clipped 与未 clipped 估计量逐点相等，8.5ai 预算律与常数不变；充分条件为 inner epoch 数 $m\le\log(1+\epsilon)/(\eta LB)$。逐样本梯度为零当且仅当有利方向已越界（$\{\hat A>0,\rho>1+\epsilon\}\cup\{\hat A<0,\rho<1-\epsilon\}$），故每 batch 有效 drift 在 $m^\star$ 后饱和、陈旧数据可使其恰为零。有限时域 MDP 中两 prompt 共享初始分布/horizon/折扣/动力学且逐状态 $r_1=-cr_0+\beta$ 时全部结论逐字成立（$\sigma_q=\|u_q\|_\pi$，组内回报标准差只是 bandit 实例）。`math-check-ao` 核对 (a)(b)(c) 的区域分类与 $1/(1+\epsilon)\ge1-\epsilon$，并指出“饱和”需逐样本表述、零 surrogate 梯度不是收敛，均已改。这是把 full MDP/clipping/$K>1$ 纳入同一预算框架的 scope 定理。
30. **定理 8.5ap（无偏设计唯一性分类）**：$\mathcal{W}(g_*)=\{w\in\Delta_K:\sum w_qv_q=g_*\}$ 为凸多面体，单点 $\iff$ $g_*$ 的最小面是单纯形（顶点仿射无关）。$K=2$ 恒唯一，$K\ge3$ 一般池上无穷多；故“$\sigma$-倾斜是唯一无偏修复”只在 $K=2$/单纯形面成立。这是对 8.5ad 唯一性与 2601.23135 对比的强化（验收路径 8）。`math-check-anp` 指出方向重复时“单点 $\iff$ 单纯形”失效（$v_0=v_1$、$g_*=v_0$ 时 $\mathcal{W}=\Delta_2$），已在定理中加“方向互异”。`lit-check-anp` 判 **数学上 preempted**：最小面/仿射无关是 Rockafellar Thm 2.3、Grünbaum §2、Warren（2003）的教科书内容；2607.23364 已论证无偏归一化的严格不可能性与权衡族。已在注 8.5ap' 引用并声明不声称数学是新的；本文只把它作为 8.5ad 唯一性 scope 的备注级分类。
31. **复核**：round34 已确认 8.5aj/8.5ak（修正后）**CORRECT**，round35 确认 8.5al（修正后）**CORRECT**；round36 复核 8.5am/an/ao/ap（math-check-am/an/ao、lit-check-am/ap）。
32. **定理 8.5aq（共振：minimax 最优平滑）**：平衡镜像对上 $D(\delta)=|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|$，对任意连续严格递减、$\varphi(0)>0,\varphi(\infty)=0$ 的核有 $D(0^+)=D(\infty)=0$、$D>0$（$\delta>0$），故有正最大值；对 $\varphi_q(x)=1/(1+x^q)$（$q=1$ 加法、$q=2$ 二次）有闭式 $\delta^\star=\sqrt{\sigma_0\sigma_1}=\sigma_0\sqrt c$、$D^\star=\frac{c^q-1}{(1+c^{q/2})^2}$，共振预算 $H(\delta^\star)=\frac{4\Delta(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\sigma_0}=O(1)$，且对**所有** $\delta$ 有 $H(\delta)\ge$ 同一值（因 $D\le D^\star$），故 $\inf_\delta H(\delta)$ 上下匹配。这把 8.5ai 的 $\Theta(\delta^{-p})$ 定位为小时 $\delta$ 渐近律、而非平滑旋钮的 minimax 下界；算法含义是 $\varepsilon=\sqrt{\hat\sigma_0\hat\sigma_1}$。`math-check-aq` 判 **核心代数全部正确**（存在性、闭式、极限、小 $\delta$、预算、scope），并指出三处精度问题：$\varphi_2=1/(1+x^2)$ 并非 8.5y 的 $(1+x^2)^{-1/2}$ 二次核；$O(1)$ 只对 $\delta$ 一致、对 $c$ 不一致；积分应以 $\sigma_{\min}$ 替换 $\sigma_0$。均已修正，并补上 8.5y 二次核的闭式 $\delta^\star=\sigma_0c^{1/3}\sqrt{c^{2/3}+1}$、$D^\star=(c^{2/3}-1)^{3/2}/\sqrt{c^2-1}$。
33. **复核状态**：round36 复核 8.5am/an/ao/ap（math-check-am、math-check-anp、math-check-ao）+ lit-check-am、lit-check-anp；round37 复核 8.5aq（math-check-aq、lit-check-aq）。
34. **定理 8.5ar（算法级分离）**：同一平衡镜像对实例族上，固定小时 $\delta$ 的默认归一化需 $H_{\rm fix}\ge\Theta(\delta^{-p})$ 步（由 8.5y 的 Taylor 上侧与 8.5aq 的恒等式；$C_{\rm up}$ 是 Taylor 上界系数（一般核/一般 $|A|$），不能把 8.5x/8.5ae 的专门设定（$|A|=2,c=10$、sample std）双侧极限常数 $C_G,C'_G$ 直接搬来表达一般情形，`math-check-aq` 已指出 scope 问题），而共振调优 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$ 只需 $H_{\rm res}=O(1)$；分离比 $\Theta(\varepsilon_0^{-p})$。$\hat\sigma_q$ 由 batch 内奖励 std 直接得到，不需要 pilot、不改变采样分布（但 $\hat\delta$ 与同批奖励相关，引入 $O(1/G)$ 偏差）；一维网格最大化经验 drift 代理即可实现，代理最优 ≠ 真 drift 最优，需在估计误差内。这把 8.5aq 的“最优平滑”提升为**两个算法的可证明分离**（改标度律，不是改常数）。`lit-check-aq` 判 8.5aq 整体 **incremental**（带宽内部最优的结构是经典：Nesterov–Spokoiny、Berahas 有限差分区间、Polyak–Juditsky 平均、McCandlish critical batch size、Gretton NIPS'12 最优核带宽；但未检索到 std 归一化 GRPO 上的 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 闭式），已在注 8.5aq-b 引用。
35. **定理 8.5as（per-prompt 改善可行性判据；min-norm 加权）**：per-prompt 进步 $P_q(\mu)=\sigma_q(M\mu)_q$，$M$ 为方向 Gram 矩阵。**精确 iff**：存在 $\mu\in\Delta$ 使 $P_q>0\ (\forall q)$ $\iff$ $0\notin\operatorname{conv}\{v_q\}$。可行侧给出显式机制：取 $m^\star=\Pi_C(0)$ 的凸表示 $\mu^\star$，则 $P_q(\mu^\star)\ge\sigma_q\|m^\star\|^2=\sigma_q\delta_{\rm hull}^2>0$（投影变分不等式），总 drift $(1-1/G)\delta_{\rm hull}$、预算 $O(1)$；不可行侧用零和组合 $\sum\nu_qv_q=0$ 得 $\sum\nu_qP_q/\sigma_q=0$，故某个 $P_q\le0$；$0\in\operatorname{ri}(C)$ 时不存在严格改善所有 prompt 的混合。max-min 最优值是 LP $\max t$ s.t. $M\mu\ge t\mathbf 1$。`math-check-as` 判 **CORRECT**（投影不等式、$\delta_{\rm hull}>0\iff0\notin C$、零和组合的不可行侧、LP iff、细锥反例 $\delta_{\rm hull}=\cos10^\circ$ vs $\cos^210^\circ$ 全部核对）；`lit-check-as` 判 **incremental**：iff 是 MGDA（Désidéri 2012 Thm 2.2、Wolfe 1976、Fliege–Svaiter 2000）与 Gordan/Stiemke 的逐字重述，max-min 是 CAGrad primal（NeurIPS'21 Eq. 7）/Tchebycheff，Nash-MTL 已有 $Gw=1/w>0$，GAPO（ACL'25 Thm 3.2）已在策略梯度上给逐目标严格改善；仅 GRPO prompt-mixture 打包、$\sigma_q\delta_{\rm hull}^2$ 下界与预算链接是新的。已在注 8.5as' 与 §9 如实标注。
36. **定理 8.5at（宽类不可能性下界）**：正则单纯形池（两两内积 $-1/(K-1)$、中心在 0，$K=3$ 即 $120^\circ$ 三方向）且 $\sigma_q$ 相同、核 $\varphi\ge0$ 时，$M\mathbf 1=0$，故任意混合都有 $\min_qP_q\le0$；均匀混合使 $\mathbb E[g]=(1-1/G)\varphi(\delta/\sigma)\sum\mu_qv_q=0$ 对**任意** $\delta$ 与核精确成立、预算无穷。反之 $0\notin\operatorname{conv}$ 时 8.5as 给出所有 prompt 严格改善且 $O(1)$ 预算。故“无受害 + 有限预算”的判据恰为 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$、核、$|A|$ 无关；见证不是 one-hot/mirror 构造。`lit-check-as` 判 **incremental（near-corollary）**：$M\mathbf 1=0$ 是重心在原点的标准恒等式，"任意混合损害某人"是 8.5as(ii) 的直接推论；$\delta$/核一致性未见先例但属推论级。已在注 8.5at' 标注。
37. **本轮（38 轮）复核**：`lit-check-ai` 判 8.5ai **narrow-novel（机制）/ incremental（组织）**——没有 GRPO/PPO 工作把任意 $|A|$ 与平滑阶 $p$ 的 drift+有限步预算统一，也没有 $\Theta(\delta^{-p})$ 的显式 $c_p(\eta)$ 与 $C_G,C'_G$ 双侧常数；最近的是 2601.23135（workshop）、2607.00152（$G$-预算）、2602.11128、2503.06639。`lit-check-ar` 判 8.5aq/8.5ar **narrow-novel**（新实例化；内部最优的结构被 Gretton NIPS'12、Nesterov–Spokoiny、Berahas、Polyak–Juditsky、McCandlish 预占），未发现把 std 归一化的 $\varepsilon$ 当作可优化尺度并给出 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 与预算分离的工作；并提醒核参数化：$\delta$ 即实现中的 $\varepsilon$，$\delta\to0$ 是纯 per-prompt std 归一化（$w=1/\sigma$），$\delta\to\infty$ 是均匀权重（drift 同时趋零）——已在 8.5ar 的“参数化约定”中写明。`math-check-as` 核对 8.5as/8.5at 全部 **CORRECT**（含细锥反例：$\mu=e_0$ 的 $\min_q=\cos10^\circ=0.9848>\cos^210^\circ=0.9698$）；`lit-check-as` 判两者 **incremental**（MGDA/Gordan/Stiemke/CAGrad/Nash-MTL/GAPO 为经典或近期先例），仅 GRPO 打包与预算链接为新增。
38. **批量共振（`proof/10`，第 39 轮）**：审稿意见要求把 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 推广到任意池并给出池无关 $\gamma$。结论分两步：
    - **字面版为假**（定理 10.1/10.2）：(L) 的反例是 $K=2$ 不平衡池（$\varepsilon<\min\{1/2,1/(1+c)\}$ 时 $D$ 严格递减、$\sup D=D(0^+)$ 在 $\delta=0\notin[1,c]$）。(G) 的反例是 $K=4$ 正方形池：$q=1$、$v_i$ 为 $(1,0),(-1,0),(0,1),(0,-1)$、$\mu_i=1/4$、$\sigma=(1,1+\eta,M,M(1+\eta))$，该池**在冲突平衡池内且权重均匀**；$\delta_{\rm geo}=\sqrt M\sqrt{1+\eta}$，$D(1)\ge\eta/24$，$D(\delta_{\rm geo})\le(\sqrt2/4)\eta/(\sqrt M\sqrt{1+\eta})$，故比值 $\le6\sqrt2/(\sqrt M\sqrt{1+\eta})\to0$。失效机制是**多尺度**（低/高尺度对在 $\delta_{\rm geo}$ 处的差分都只有 $O(\eta/\sqrt M)$）。
    - **修正定理**：定义冲突平衡池 $\mathcal C$（$\sum_i\mu_iv_i=0$ 且 $\langle v_i,v_j\rangle\le0$）。引理 10.4 给出 Laplacian 分解 $D^2=\sum_{i<j}w_{ij}(z_i-z_j)^2$，$w_{ij}=-\mu_i\mu_j\langle v_i,v_j\rangle\ge0$（任意权重）。定理 10.5：任意 $K$、任意 $\mu_i$、任意 $\sigma_i$、任意核阶 $q>0$，最优 $\delta\in[\sigma_{\min},\sigma_{\max}]$（每个最大化点，除非 $D\equiv0$）。定理 10.6：两尺度时 $D(\delta_{\rm geo})\ge\frac12D^\star$，且 $p\to0,c\to\infty$ 时比值 $\to1/2$（sharp；在 $\mathcal C$ 内用正则单纯形 + 一个顶点取 $\sigma_b$ 实现）。$K=2,p=1/2$ 时比值 1，回到 8.5aq；注意 $D^\star=C\Delta_{\max}$，$q=1,c=10$ 时 $\Delta_{\max}\approx0.52$（$K=2$ 等权 $C=1/2$）。
    - **复核**：`math-check-batch-1` 初版发现定理 10.2 的致命错误（$K=2$、$\varepsilon=1/(2c)$ 时 $\delta_{\rm geo}=c^{1/(2c)}\to1$ 而非 $\sqrt c$，比值 $\to1/2$ 而非 0），已用 $K=4$ 正方形多尺度池替换；复核对新定理 10.1/10.2、引理 10.4、定理 10.5 判 **CORRECT**。`math-check-batch-2` 初版发现定理 10.6 的符号（$\Delta$ 方向）、$C=0$ 退化、sharpness 联合极限（$p\log c\to0$）与 $D^\star=C\Delta_{\max}$ 的混淆，均已修正；复核判 **CORRECT**（含 $K\to\infty,p=1/K,\log c=\sqrt K$ 的 sharp 族与 $d=K-1$ 单纯形可行性）。
