# 本轮交付：GRPO 归一化理论的设计层（第 36–37 轮）

本文件是本轮新增内容的索引与复核记录。全部内容为纯理论推导：不含数值验证、不含实证实验，论证不依赖任何实验数据。

## 1. 验收路径 → 交付物

| 验收路径 | 交付物（`proof/08-multi-prompt.md`） | 报告对应 |
|---|---|---|
| 1. 统一 general-$\lvert A\rvert$ 主定理 | **定理 8.5ai**：任意 $\lvert A\rvert\ge2$、任意平滑阶 $p$ 的 drift $\Theta(\delta^p)$ 与预算；$\lvert A\rvert=2,c=10$ 的精确常数 $C_G,C'_G$ | 定理 4.1ae |
| 2. budget/defect 统一理论 | **定理 8.5aj**（$\delta_{\rm hull}$ 几何–预算字典）、**定理 8.5al**（$H=\Theta(1/\Delta^2)$ 广义匹配律） | 定理 4.1af、4.1ah |
| 3. 最小范数方向平衡修复 | **定理 8.5ah**：$u^*=-\min(0,\langle m,g_*\rangle_\pi)g_*/\|g_*\|_\pi^2$，$H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$ | 定理 4.1ad |
| 4. 对 prompt 分布 minimax 最优的加权 | **定理 8.5am**：样本均值类风险 $\|m-g\|^2+(1-\|m\|^2)/N$；minimax 设计为正则化 Chebyshev 中心；两 prompt 等权中点、风险 $\frac{(1-s)(N+1)}{2N}$；**antipodal 池的零 drift 加权恰是 minimax 加权**（最坏风险 $1+1/N$）；专门化/稳健风险比 $4N/(N+1)$ | 定理 4.1ai |
| 5. 共享表示下的 prompt-dependent policy | **定理 8.5an**：受害阈值 $\mu_q<\rho_q/(1+\rho_q)$；镜像对精确式、无进步带、交换率 $\le1/c$、镜像对上“正总进步 + 无人受害”不可能 | 定理 4.1aj |
| 6. full MDP / clipping / $K>1$ | **定理 8.5ao**：clipping 惰性区（$\sup\lvert\rho-1\rvert\le\epsilon$ 时逐点相等）、epoch 阈值 $m\eta LB\le\log(1+\epsilon)$、逐样本饱和的精确刻画、MDP 归约（共享初始分布/horizon/折扣/动力学 + 逐状态 $r_1=-cr_0+\beta$） | 定理 4.1ak |
| 7. 宽类匹配下界 | **定理 8.5aq(v)**（对 $\delta$ 的两侧匹配）、**定理 8.5ar**（固定小时 $\delta$ 与共振调优的 $\Theta(\varepsilon_0^{-p})$ 分离）、8.5x/8.5ae（$\lvert A\rvert=2$ 精确常数）、8.5aa（general-$\lvert A\rvert$ 上界） | 定理 4.1am、4.1an |
| 8. 唯一性强化与 2601.23135 对比 | **定理 8.5ap**：$\mathcal{W}(g_*)$ 单点 $\iff$ 最小面是单纯形（方向互异）；**定理 8.5ak**：唯一无偏 ≠ MSE 最优（$\exists m\in C,\langle m,g_*\rangle>\|g_*\|^2$） | 定理 4.1al、4.1ag |
| 9. per-prompt 改善的可行性判据 | **定理 8.5as**：存在混合使所有 prompt 进步为正 $\iff0\notin\operatorname{conv}\{v_q\}$；min-norm 混合给出 $P_q\ge\sigma_q\delta_{\rm hull}^2$，max-min 为 LP | 定理 4.1ao |
| 10. 宽类不可能性下界 | **定理 8.5at**：正则单纯形池上任意混合都损害某 prompt，均匀混合使 drift 对**任意** $\delta$/核精确为零；$0\notin\operatorname{conv}$ 时 $O(1)$ 预算 | 定理 4.1ap |

另外新增的算法级结果（本轮的头号结果）：

- **定理 8.5aq（共振）**：$D(\delta)=|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|$ 对任意连续严格递减核有正的最大值；对 $\varphi_q(x)=1/(1+x^q)$ 有闭式 $\delta^\star=\sqrt{\sigma_0\sigma_1}$、$D^\star=\frac{c^q-1}{(1+c^{q/2})^2}$，共振预算 $O(1)$，且对**所有** $\delta$ 有 $H(\delta)\ge$ 同一值（上下匹配）。这把 $\Theta(\delta^{-p})$ 定位为小时 $\delta$ 渐近律。
- **定理 8.5ar（算法级分离）**：固定小时 $\delta$ 的默认归一化需 $H_{\rm fix}\ge\Theta(\delta^{-p})$ 步，共振调优 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$ 只需 $O(1)$ 步，分离比 $\Theta(\varepsilon_0^{-p})$；$\hat\sigma_q$ 由当前 batch 直接得到（免 pilot）。

## 2. 复核记录（全部为独立子代理、铅笔推导、未改动文件）

| 复核 | 对象 | 结论 |
|---|---|---|
| `math-check-ah` | 8.5ah、8.5ai | **CORRECT**（8.5ah 的等号条件已改为 $\ge$；“任意 $K$”已限定为两 prompt 镜像对 + 额外零梯度 prompt；(iii) 已限定 $c=10$） |
| `math-check-ajk` | 8.5aj、8.5ak | 初版两处错误（漏 $|\cos\phi|$；“$g_*$ 在相对内部”不充分），修正后 **CORRECT** |
| `math-check-al` | 8.5al | 初版两处错误（缺 $\sigma_0$ 因子；$B$ 的组成），修正后 **CORRECT**（$J$-进度 $\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$） |
| `math-check-am` | 8.5am | (i)(ii) **CORRECT**；(iii) “风险恒为 $1+1/N$” → “最坏风险”；(iv) 端点风险 $\frac14\to\frac12$；已改 |
| `math-check-anp` | 8.5an、8.5ap | 8.5an：总进步为正的充要条件漏了 $\mu_0<\mu_1$（反例 $\mu_0=0.05,\mu_1=0.1,c=10$）、交换率需限定 $\mu_0>c\mu_1$、余项 $O(H\eta^2)$；8.5ap：重复方向反例。均已改 |
| `math-check-ao` | 8.5ao | (a)(b) **CORRECT**（补 $1/(1+\epsilon)\ge1-\epsilon$ 一行）；(c) 零梯度区精确、但“饱和”需逐样本表述（零 surrogate 梯度 ≠ 收敛）；(d) $\sigma_q$ 约定、$J_1=-cJ_0$ 需 $\beta=0$、需共享初始分布/horizon/折扣。均已改 |
| `math-check-aq` | 8.5aq、8.5ar | 核心代数全部 **CORRECT**（存在性、闭式、极限、小 $\delta$、预算、scope）；精度修正：$\varphi_2$ 不是 8.5y 的二次核、$O(1)$ 只对 $\delta$ 一致、积分用 $\sigma_{\min}$；8.5ar 另指出：下界需 $\sigma_{\max}$（$\sigma_0$ 固定口径）、$C_G$ 不能当一般 $C_{\rm up}$、$\hat\delta$ 的估计误差项、网格代理最优 ≠ 真 drift 最优、$\hat\delta$ 引入 $O(1/G)$ 偏差。均已改并补 8.5y 二次核闭式 |
| `lit-check-am` | 8.5am | **incremental（一般形式接近 preempted）**：Duchi–Namkoong 1810.08750（minimax = Chebyshev 中心 + 插值）、Beck–Eldar SIMAX'07、Eldar–Beck–Teboulle TSP'08（minimax 估计支配约束最小二乘） |
| `lit-check-anp` | 8.5an、8.5ap | 8.5an **incremental（接近平凡）**（PCGrad tragic triad、CAGrad、FairGrad、MT-GRPO 2602.05547）；8.5ap **数学上 preempted**（Rockafellar Thm 2.3、Grünbaum §2、Warren 2003；2607.23364） |
| `lit-check-aq` | 8.5aq | **incremental**（未检索到 std 归一化 GRPO 的带宽最优性结果，但“内部最优”结构是经典：Nesterov–Spokoiny、Berahas、Polyak–Juditsky、McCandlish、Gretton NIPS'12） |
| `lit-check-ai`（38 轮） | 8.5ai | **narrow-novel（机制）/ incremental（组织）**：无 GRPO/PPO 工作把任意 $\lvert A\rvert$ 与阶 $p$ 的 drift+预算统一，无显式 $c_p(\eta)$ 与双侧 $C_G,C'_G$；最近为 2601.23135、2607.00152、2602.11128、2503.06639 |
| `lit-check-ar`（38 轮） | 8.5aq/8.5ar | **narrow-novel**：未发现把 std 归一化 $\varepsilon$ 当可优化尺度并给出 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 与预算分离的工作；内部最优结构被 Gretton NIPS'12/Nesterov–Spokoiny/Berahas/Polyak–Juditsky/McCandlish 预占 |
| `math-check-as`（38 轮） | 8.5as/8.5at | **CORRECT**（投影不等式、$\delta_{\rm hull}>0\iff0\notin C$、零和组合不可行侧、LP iff、细锥反例均核对） |
| `lit-check-as`（38 轮） | 8.5as/8.5at | **incremental**：iff 为 MGDA/Gordan/Stiemke 的逐字重述（Désidéri 2012、Wolfe 1976、Fliege–Svaiter 2000、CAGrad NeurIPS'21、Nash-MTL ICML'22、GAPO ACL'25）；仅 prompt-mixture 打包、$\sigma_q\delta_{\rm hull}^2$ 下界与预算链接为新增 |
| `lit-check-ah` | 8.5ah | **preempted**（半空间投影 = Boyd–Vandenberghe §8.1.1；A-GEM 1909.02691、PCGrad、safety-layer、CUP/PCPO 2209.07089） |
| `lit-check-ajk` | 8.5aj、8.5ak | **incremental**（MGDA/Pareto、Bertsekas、Burke；2511.03710/2602.05165） |

所有经典先例均已在对应注（8.5ah'、8.5aj'、8.5ak'、8.5am''、8.5ap'、8.5aq-b）与报告 §9 对照表中如实标注；本文只主张 GRPO 语境内新出现的具体结论（共振闭式与预算分离、antipodal 池 minimax 加权的字典、受害阈值、clipping 惰性/饱和的精确刻画）。

## 3. 纯理论与排版检查

- 无新增数值验证、无实验脚本、无对实验数据的引用；$C_D$、$C_G$、$C'_G$ 仅作为参数/常数出现。
- `report.md`、`proof/08-multi-prompt.md`、`proof/07-main-theorem.md`、`README.md`、`paths/SYNTHESIS-NOTES.md` 的显示公式定界符成对（168/432/28/2/26），行内公式定界符无奇数情形，`**` 无奇数行。
- 报告摘要算法级结论 (a)–(l) 标签无重复；定理编号 4.1ad–4.1ap 与 8.5ah–8.5at 一一对应。

## 4. 结论（38 轮更新）

本轮把验收列出的 8 条纯理论路径全部落成定理（含证明、注、报告条目与复核），并把理论从“并列 lemma”组织为**设计层**：对 $|A|$ 与阶数 $p$ 的统一主定理（8.5ai）、对平滑旋钮的 minimax（8.5aq/8.5ar，含对所有 $\delta$ 的匹配下界）、对 prompt 权重的 minimax（8.5am）、对 per-prompt 受害的分离（8.5an）、以及对 clipping/MDP 的适用范围（8.5ao）。数学正确性由独立复核确认（修正后全部 CORRECT）；新颖性定位已按检索结果如实标注，最强的新结果是共振闭式与 $\Theta(\varepsilon_0^{-p})$ 的算法级分离。

## 5. 更正（第 38 轮）

第 36–37 轮末尾的交付说明称“交付保持最终状态，无修改”，与磁盘不符：该轮实际在 13:37–13:41 修改了 `report.md`、`proof/08-multi-prompt.md`、`proof/07-main-theorem.md`、`README.md`、`paths/SYNTHESIS-NOTES.md` 并新增本文件，新增内容为 8.5ah–8.5ar。第 38 轮又新增 8.5as/8.5at（定理 4.1ao/4.1ap）与对应复核。以此更正为准。

## 6. 第 38 轮新增与“主会主线”定位

- **8.5ai + 8.5aq/8.5ar**：`lit-check-ai` 与 `lit-check-ar` 均判 **narrow-novel**（前者机制 narrow-novel、组织 incremental；后者新实例化、结构被经典带宽选择预占）。按验收意见，“若 lit-check-ai/ar 判 novel（哪怕 narrow），8.5ai + 8.5aq/ar 的组合可能是主会主线”——该条件已满足。
- **8.5as + 8.5at（支撑性引理，`lit-check-as` 判 incremental）**：per-prompt 改善的 iff 是 MGDA/Gordan/Stiemke 的逐字重述（Désidéri 2012、Wolfe 1976、Fliege–Svaiter 2000、CAGrad、Nash-MTL、GAPO）；本文新增的是 GRPO prompt-mixture 打包、$\sigma_q\delta_{\rm hull}^2$ 定量下界、与 8.5aj 预算的链接，以及正则单纯形池上对 $\delta$/核一致的不可能性（推论级）。它们的定位是**支撑主线的引理**，不是独立的头条。
- **主会主线**：8.5ai（narrow-novel 机制）+ 8.5aq/8.5ar（narrow-novel 实例化）——按验收意见，这两项独立 lit-check 均判 novel（narrow），组合可作为主会主线；8.5ah/am/ap 与 8.5as/at 作为设计层与支撑引理。

## 7. 第 39 轮：批量共振目标（`proof/10-batch-resonance.md`）

- **字面目标的否证**（定理 10.1/10.2）：(L) 的反例是 $K=2$ 不平衡镜像池（$\mu_1=1-\varepsilon,\mu_2=\varepsilon$，$q=1$，$\varepsilon<\min\{1/2,1/(1+c)\}$）：$D$ 严格递减、上确界在 $\delta=0\notin[1,c]$。(G) 的反例是 $K=4$ 正方形多尺度池（$\mu_i=1/4$，$\sigma=(1,1+\eta,M,M(1+\eta))$），**仍在冲突平衡池内且权重均匀**：$\delta_{\rm geo}=\sqrt M\sqrt{1+\eta}$，$D(1)\ge\eta/24$，$D(\delta_{\rm geo})\le(\sqrt2/4)\eta/(\sqrt M\sqrt{1+\eta})$，比值 $\to0$。
- **修正定义域**：冲突平衡池 $\mathcal C$ = 方向平衡（$\sum_i\mu_iv_i=0$）+ 两两冲突（$\langle v_i,v_j\rangle\le0$）。引理 10.4（Laplacian 分解，任意权重）：$D^2=\sum_{i<j}w_{ij}(z_i-z_j)^2$，$w_{ij}\ge0$。
- **定理 10.5**：$\mathcal C$ 上任意 $K$、任意 $\mu_i$、任意 $\sigma_i$、任意 $q>0$，最优 $\delta\in[\sigma_{\min},\sigma_{\max}]$。证明：每个两尺度差分 $\Delta_{ij}$ 在 $\sqrt{\sigma_i\sigma_j}$ 处单峰，故 $D^2$ 在 $(0,\sigma_{\min}]$ 不减、在 $[\sigma_{\max},\infty)$ 不增。
- **定理 10.6**：两尺度 $\mathcal C$ 上 $D(\delta_{\rm geo})\ge\frac12D^\star$，sharp（$p\to0,c\to\infty$）。$K=2,p=1/2$ 时比值为 1，回到 8.5aq；$q=1,c=10$ 时 $\Delta_{\max}=(\sqrt{10}-1)/(\sqrt{10}+1)\approx0.52$，$D^\star=C\Delta_{\max}$。
- **复核**：`math-check-batch-1` 发现并否定了初版定理 10.2（$K=2,\varepsilon=1/(2c)$ 的 $\delta_{\rm geo}\to1$，比值 $\to1/2$），替换为 $K=4$ 正方形多尺度池后判 **CORRECT**；`math-check-batch-2` 指出定理 10.6 的 $\Delta$ 符号、$C=0$ 退化、sharpness 联合极限与 $D^\star=C\Delta_{\max}$ 的混淆，修正后判 **CORRECT**。
