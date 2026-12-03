# 独立验收记录（第 1 轮）

> 按 GOAL 要求，用独立 deepseek subagent 检验。三路并行：
> `verify-math-w1`（dawnfm/deepseek-v4-pro, high）、`verify-math-w2w3`（同）、
> `verify-numerics`（dawnfm/deepseek-v4.1-flash-1017, high）。子代理只读仓库，
> 自写临时脚本独立复算。本文件记录其结论与主 agent 的处置。

## verify-math-w1 的结论（2026-11-24）

**OVERALL: FAIL**（核心结论正确，但 1 处实质错误 + 5–7 处口径/声明问题）

| # | 发现 | 处置 |
|---|---|---|
| 1 | **引理 I-A 的假设"$\Phi'$ 全区间 $\le-c_1$"对 $120^\circ$ 池为假**：$\Phi$ 在 $y^\ast$ 处**向上穿零**（$\Phi'(y^\ast)>0$）；单调对象应是横向场 $\varphi=-y(1-y)\Phi$（$\varphi'(y^\ast)<0$） | **已改**：报告 §3.3 与 `proof/w1.md` §W1.3 重写为 **引理 I-A′**（对 $\varphi$；局部单调 + 邻域外符号控制 + 显式误差界），并加注 W1.3a 说明修正 |
| 2 | 报告 §3.3 写 $|\Phi_\infty(0)|=0.225$ | **已改**：$120^\circ$ 池真值 $\Phi_\infty(0)=-0.15\kappa_G$（0.225 是 one-hot 角点系数，误搬）；报告与 w1 已更正 |
| 3 | `run_all` S2 的 $c_G$ 数值验证打印符号易误读（`−bpi[0]/ε²` 实为 $\mathrm d\varepsilon/\mathrm dt/\varepsilon^2=-c_G$） | **已改**：打印改为 `d(eps)/dt/eps^2 = … (i.e. -c_G)`，并新加 $C_G$ 在 $\varepsilon=10^{-4}$ 的相对误差列 |
| 4 | 报告 §3.4 写"$\varepsilon=10^{-4}$、误差 $5\times10^{-4}$"与代码（$\varepsilon=10^{-8}$）不符 | **已改**：改为"$\varepsilon=10^{-8}$ 时 $\sim10^{-7}$；$\varepsilon=10^{-4}$ 时 $\le1.75\times10^{-3}$"，与 S2 输出一致 |
| 5 | one-hot $\varepsilon_1=0.366025$ 无本交付内复现 | **已标注**：来自父项目 17.8-I，经定理 I-P 迁移，未独立重证（报告 §3.2、`certs.md` C5） |
| 6 | "定理 I-P 对任意池"措辞偏强 | **已改**：恒等式对任意池；具体轨道结论注明只对两个已证池（13.9″、17.8-I） |
| 7 | one-hot "(S) 全单纯形盆地"是一阶断言 | **已改**：报告 §3.5 标注为一阶（$\eta\to0$ 生成元）意义 + 显式阈值 $\varepsilon_1=\min\{1,c_G^{\min}/2B_G\}$ |
| 8 | W1.9 "有限时间到 $y=0$" 措辞 | **已改**：为 $t\to\infty$ 渐近 |

**保留（verifier 确认正确）**：精确一步恒等式、定理 I-P 的迁移链、引理 I-B 的 (P) 精确抵消、
定理 I-S 的 $c_G/C_G$ 独立重推（逐位一致）、冻结边命题 W1.8、$\Lambda_G/\kappa_G$ 不变性、
Q/速率常数表。

## verify-math-w2w3 的结论（2026-11-24）

**OVERALL: FAIL**（核心机制结论全部正确且可复现；7 处陈述级公式错误）

| # | 发现 | 处置 |
|---|---|---|
| 1 | 引理 II-1 中间一步矩漏 $\varepsilon(1-\varepsilon)$、$\varepsilon^2(1-\varepsilon)^2$ 因子（最终 $c_G,C_G$ 对）；`w2.md` 证明里 $\hat g_1=-c$ 的符号笔误 | **已改**：报告 §4.1 与 `w2.md` 系 W2.2/证明均补因子并修正符号；最终 $c_G,C_G$ 不变（独立复算确认与精确核吻合） |
| 2 | 报告 §4.2(a) $V=\varepsilon^{1/2}$ 的超鞅漂移写成 $\varepsilon^{3/2}$，应为 $\varepsilon$ | **已改**：改为 $-\tfrac12g_-\eta\varepsilon_n(1-O(\eta))$（`w2.md` 原本正确，报告与证明同步） |
| 3 | 定理 W3.2 的鞅 LIL 系数错：$\langle M\rangle_n\approx\tfrac12\eta^3C_Gc_Gn^2$，正确振幅 $\eta^{3/2}\sqrt{C_Gc_G}n\sqrt{\log\log n}$（差 $\eta^{1/2}\sqrt{c_G}$ 因子，n=1e4 处约 6.8×）；"涨落 $\Theta(\eta\sqrt{\log\log n})$"标度错 | **已改**：`w3.md` 的 LIL 公式与报告 §5.1 的相对涨落改为 $\Theta(\sqrt\eta\sqrt{\log\log n})$（依分布相对宽 $\Theta(\sqrt\eta)$） |
| 4 | 报告 §5.4 对 $D_n$ 的 CLT 过度声明（漂移差 $O(\eta n)$ 未控） | **已改**：只声称 $M_n/(\eta\sqrt n)\Rightarrow\mathcal N(0,K_G)$（鞅部分）与 $\mathrm{Var}(D_n)\to\infty$ ⇒ 不依概率收敛到 0；明确不声称 $D_n$ 的高斯极限 |
| 5 | `w3.md` 先声称 limsup=∞/liminf=0 又撤回（内部矛盾） | **已改**：删除该声称段落，定理 W3.6′ 只保留非退化性；报告与证明一致列为"不声称" |
| 6 | $p=2$ 的累计对数噪声式与 $\int\varepsilon\,dt$ 文本错；$g_+^2/g_-^2$ 下标互换 | **已改**：$\eta K/g\cdot\log(\varepsilon_0/\rho)$、$\rho_\star=\varepsilon_0e^{-g_-/(\eta K_-)}$；单步地板统一为 $K_-/g_+^2$ |
| 7 | "CIR 平稳律"用词不当（CIR 只是 $\eta\to0$ 扩散极限） | **已改**：改为"非退化跳跃型极限（$\eta\to0$ 时退化为 CIR 扩散）" |

**verifier 确认 PASS**：引理 II-2 的 $\varepsilon^2$（非计划草稿的 $\varepsilon^3$）、引理 W2.5(b)(e)、
定理 W3.4 的 logit 精确鞅、$\varepsilon_nt_n^2\to\infty$ 论证链、$\S3$–$\S5$ 全部数字与 `run_all.txt` 一致。

## verify-numerics 的结论（2026-11-24）

**OVERALL: PASS**（核心数值与代码正确性全部经独立复算通过）

| 项 | 结论 |
|---|---|
| 从零运行 `run_all.py`（exit 0、~25 s、重写 results） | PASS |
| 固定种子：连跑两次逐字节一致（除 wall-clock 行） | PASS |
| population 恒等式（独立 Fraction 精确枚举） | PASS（max 6.9e-17） |
| sample std 枚举 + 三项展开误差 $G^2\|err\|\in[0.199,1.527]$ | PASS |
| A=2 精确核（独立枚举 25 个 $(m_1,m_2)$） | PASS（差 0.0） |
| 独立 MC 分位带（$n=10^4,2\times10^4,4\times10^4$） | PASS（落在报告带内，带宽不收缩） |
| S6b $CX/\varepsilon^2\to K_G$（独立代码逐位复现；$\varepsilon=10^{-7}$ 相对误差 $\le5.4\times10^{-7}$） | PASS |
| S8 区间外向性/严格异号（与 60 位 mpmath 真值比对） | PASS |
| S0c 冻结边（最终版 $\le1.4\times10^{-17}$） | PASS |
| 报告 ↔ results 抽 15 个数字 | PASS（15/15） |
| 代码审计（$s=0$、独立群组、两种权重、CRN 嵌套） | PASS |

**审计期间仓库被并发重写 3 次**（16:39 报告与产物不一致；17:21 的 S8 曾因循环变量泄漏短暂回归；
17:25 修复）。verifier 的最终结论基于 17:25 快照，并指出 6 项残留（3 项文档级 + 死代码 + 潜在健壮性 + 措辞），
主 agent 已全部修正：
1. `certs.md` C2 的"$\varepsilon=10^{-4}$ 一致到 $5\times10^{-4}$" → 改为"$\varepsilon=10^{-8}$ 时 $\sim10^{-7}$；$\varepsilon=10^{-4}$ 时 $\le3.3\times10^{-3}$" ✓
2. 四处"每步 1 ulp 外扩" → "每步 $2^{-50}$ 相对外扩（约 4–8 ulp）" ✓
3. `w1.md` 的 $\frac12-\frac3{10}-\frac15\cdot2$ 笔误 → $\frac12-\frac3{10}-\frac15$ ✓
4. 删除 `kernel_a2.tuple_kernel`（死代码，docstring 与实现不符）✓
5. `model.prompt_table` 的 'pop' 分支加 $\sigma=0$ 保护 ✓
6. §5.3 读数 2 的跨时间点比较措辞写明 $\eta t$ 归一 ✓

**（另：verifier 独立把 one-hot 的 $y^\ast$ 用 60 位 mpmath 定为 $0.6090854666$，
确认了其发现的 S2/S8 复用 120° 池 $y^\ast$ 的 bug 已在最终版修复，修正后的
$c_G,C_G,\varepsilon_\star$ 与我的独立复算逐位吻合。）**


## 第二轮（group `goal-verify-2`，2026-11-24）

两个子代理：`verify2-fixes`（dawnfm/deepseek-v4-pro, high）与 `verify2-freeze`
（dawnfm/deepseek-v4.1-flash-1017, high）。

**verify2-freeze：OVERALL FAIL（仅文档/死代码，无科学错误）。** 两次从零运行逐字节一致
（除秒数行）；38 个关键数字全部命中；round-1 的 6 项修正全部落地。FAIL 原因：
§5.3 的 η=1e-3 行列头与记录时刻不符、Θ(s,1) 记号两处矛盾、运行时间断言过期（实测 ~40 s）、
"约 4 ulp" 与 "4–8 ulp" 混用、model.py 的死分支。**已全部修正**。

**verify2-fixes：OVERALL FAIL（发现两处实质残留 + 三处小瑕疵，均已修正）：**

| # | 发现 | 处置 |
|---|---|---|
| 1 | **边界数据错**：$\Phi(0)$ 应为 $-0.6\kappa_G$（边 $\{0,2\}$ 的 $+3/5$），报告写 $-0.15\kappa_G$（差 4×）；根因是 `infra/pool.py` 的 `boundary_terms` 把 $h_2(0)$ 的分母误用 $|\Delta_{q,1}|$ | **已修**：`pool.py` 分母改为 $|\Delta_{q,2}|$；$\Theta(s,0)=+0.6\kappa_G$（S0b 现打印 `B0/kappa_G=0.600000000`）；报告/w1/certs 全部更新；**独立复算**：$\lim\varphi/y=0.399998\,(G{=}3)$、$0.524998\,(G{=}8)$ |
| 2 | $\Theta(s,1)$ 记号在三处取不同值/符号 | **已统一**：$\Theta(s,0):=\lim\varphi/y=-\Phi(0)=+0.6\kappa_G$（一阶）、$\Theta(s,1):=\lim\varphi/(1-y)^2=\Phi'(1)=-0.3375\kappa_G$（二阶系数）；加权保持条件写明 |
| 3 | `w3.md` 的 LIL 振幅仍是 $\eta\sqrt{2C_G}$（应为 $\eta^{3/2}\sqrt{C_Gc_G}$），$\langle M\rangle_n$ 界缺 $\eta^3$ | **已修**：振幅与 $\langle M\rangle_n=\tfrac12\eta^3C_Gc_Gn^2$ 均改正 |
| 4 | `report` 的 $\varphi_G'\le-r_1-c_1$ 应为 $-(c_1-r_1)$ | **已修** |
| 5 | "最小漂移、最大噪声"与 $K_-/g_+^2$ 的括号反了 | **已改**为"最小噪声 $K_-$、最大漂移 $g_+$" |
| 6 | `w2.md` 的 $p=\tfrac32$ 累计地板写成 $\eta K\int\varepsilon\,dt$（应为 $\eta K\,T(\rho)$） | **已修** |

**第二轮同时确认 PASS**：引理 II-1 修正后的公式、V 超鞅漂移、D_n 陈述、limsup 段、
$p=2$ 累计地板、one-hot 表（各自 $y^\ast$）。

## 第三轮（group `goal-verify-3`，2026-11-24）

`verify3-final`（dawnfm/deepseek-v4-pro, high）对最终冻结快照（B0 修复 + $t^{-1/2}$ + S10/S11 之后）终审：

**OVERALL: PASS**（核心数学/数值全部经独立复核成立）。

逐项：边界数据 PASS（`B0/kappa_G=0.600000000`；独立算 $h_2(1)=0.15\kappa_G$、$h_1'(1)=-0.4875\kappa_G$
⇒ $\Phi'(1)=-0.3375\kappa_G$）；$t^{-1/2}$ 首次积分 PASS（$s/(1-s)^2=K\varepsilon$、
$C=(1.2\sqrt{G-1}K)^{-1/2}$，S10 的 $\varepsilon\sqrt t=0.07496/0.07434/0.07388$ 与 $K(t)=58.04\to59.53$）；
LIL 振幅 PASS（$\eta^{3/2}\sqrt{C_Gc_G}$、$\langle M\rangle_n=\tfrac12\eta^3C_Gc_Gn^2$）；
抽 10 个数字全部命中；三命题强度："I = (P) 已证（迁移）+ (S) 退化定理已证、全局盆地前导阶+数值；
II = 已证；III = 已证伪（A=2 严格；120° 池非退化条件方差 + 数值）"——无实质过度声明。

3 处文档级残留已修：
1. `w1.md` W1.9 引用旧数值（0.0757/0.0743）→ 改为 S10 的 0.07496/0.07434/0.07388、$K(t)=58.04\to59.53$；
2. `w3.md` 证明体残留占位符 `C_7` → 改为 $\eta^{3/2}\sqrt{C_Gc_G}$；
3. 报告 §6 的 $Q=-0.0526$（S6，$G=3$）与 $Q=-0.0691$（S11，$G=8$）→ 已注明 $\kappa_G$ 归一化差异。

**最终状态：三个独立轮次（6 个子代理）、两轮 FAIL 修正 + 一轮 PASS。可签。**

## 第三轮之后的补强（最终）

验收初筛指出「显式阈值中的余项常数 $B_G$ 未数值化」。已用**解析推导 + 脚本计算**闭环：
- 新增 **引理 I-C**（`proof/w1.md`、`report.md` §3.5）：精确恒等式
  $\dot\varepsilon=\varepsilon(1-\varepsilon)L(F)$、$F_1=\varepsilon(1-\varepsilon)^{G-1}V$、
  $|L(F_2)|\le B_G(\varepsilon_0)\varepsilon^2$，其中 $B_G$ 是显式有限和（不是未定常数）；
  由此 $\varepsilon_1(G,\delta)=\min\{\varepsilon_0,c_G^{\min}(\delta)(1-\varepsilon_0)^G/B_G(\varepsilon_0)\}$。
- 新增 **S12**（`run_all`）计算并打印：
  $120^\circ$ 池 (S)（$\delta=0.05$）$\varepsilon_1=5.33\times10^{-2},3.42\times10^{-3},1.15\times10^{-3},4.06\times10^{-4}$（$G=2,4,8,16$）；
  one-hot (S)（$\delta=0$）$\varepsilon_1=0.300,4.10\times10^{-2},1.61\times10^{-2},5.69\times10^{-3}$。
  精确枚举器在 $\varepsilon=\varepsilon_1$、$y\in\{0.5,0.8,0.9,0.95\}$ 处验证 $\dot\varepsilon<0$。
- 该补强不改变任何已有结论，只把「显式阈值」从"公式中留一个未算常数"变为**可算的数字**。

## 验收 FAIL 后的系统性修正（第四轮，2026-11-24）

官方验收（独立 3 个子代理 + 主编）判定 FAIL，列出 5 类实质问题；逐项修正如下：

| # | 验收意见 | 修正 | 证据 |
|---|---|---|---|
| 1 | W2.5 的路径跳跃假设 (H3) 对两模型都不成立；$V$ 在饱和区不是超鞅；逃逸公式未证 | 重写 `proof/w2.md` 为 **W2.5′**：三阶矩条件 (H3′) + 路径界 (H3″)（精确联合枚举 S13b：$120^\circ$ (P) $0.354\eta\sqrt\varepsilon$、$0.0083\eta^3\varepsilon^{5/2}$；A=2 (S) $0.99\eta\varepsilon$、$2.315\eta^3\varepsilon^4$）；扩散区 $X\ge\varepsilon_{\rm sat}=\Theta(\eta^{4/3})$；停时界只对 $\rho\ge\varepsilon_{\rm sat},\rho/\eta^2\to\infty$；**删除** escape/gambler's ruin | `w2.md` §W2.3, S13b |
| 2 | 计划字面 $\varepsilon_\star\asymp1/(\eta G)$ 未交付 | 作为**口径负结果**给出（**注**：此行的代数在后续详细验收中被指出有误，已在文末"详细验收 FAIL（噪声地板代数）"一节逐式修正为 $(g/(\eta G))^{2/3}$、$\propto\eta/G$、$\propto\eta^2/G^2$ 等） | 报告 §4.3 第 4 条、certs C5 |
| 3 | 区间证书/有理枚举未实现，报告却声称已实现 | 新增 `infra/certify.py`（`mpmath.iv` dps=50，Fraction 概率 + 区间 sqrt）；$y^\ast$ 用**straddle-aware 二分**（宽度 ~3e-11），$\Lambda,c_G,C_G,\varepsilon_\star,\varepsilon_1,B_G$ 在 $y^\ast$ 括号上取 hull（宽度 ~1e-9）；已与 60 位独立值逐一核对**真值落在区间内**（两池、$G=2,8,16$）；恒等式差区间含 0（宽 ~2e-12）；`run_all` S13 打印 | `certify.py`, S13 |
| 4 | Prop I 的过强声明：(S) 全盆地"精确"、逐路径 $\hat g\ne0$、$\varepsilon_1=0.366025$ 定义混用、I-B 分母、横截速度、$K$% | 全部修正：盆地改为"楔形（I-C 精确）+ 全单纯形仅数值"；$\hat g$ 改为"不恒为零"；0.366025 与 $\Lambda_0/(2M_\Theta)=0.0140$ **明确区分**（不同定义）；I-B 补 $(1+\rho_M/M_\Theta)$；横截速度改为 $\varepsilon y(1-y)(V_1-V_2)$；$K$ 守恒 2.6% | 报告 §3.2/§3.1/§3.3、w1.md |
| 5 | Prop III：$\xi$ 公式缺 $(1-\varepsilon)$；W3.2 LIL 链无效；W3.3 上跳机制不存在；W3.6′ 用无效蕴含；靶子歧义；w3 数字过期 | 重写 `proof/w3.md`：$\xi$ 精确为 $1+\xi=1/(\varepsilon+(1-\varepsilon)e^{2\eta c})$；W3.2′ 改为**依概率**发散 + 依分布非退化极限；W3.3′ 改为纯死亡 + $\liminf n^2\varepsilon_n=0,\limsup=\infty$；W3.6′ 先改为概率型（$D_n$ 的精确 CLT 在第四轮被否，见下）；§5 靶子分"全称/120°"两版；数字更新为当前 S5 | `w3.md`, 报告 §5 |
| 6 | CRN 网格缺 G=4,16；S0–S11 过期；运行时间过期 | S5 增加 $G=4,16$ 与 (S) G=4 行；全部改为 S0–S13；~85–100 s（含 S13b–S13d） | `run_all` S5, 报告/README |

**结论**：上述修正不改变任何最终结论，但把"未证/夸大"的部分改为可复核的严格陈述或明确的负结果/scope。

---

## 第四轮独立复核（verify4-fixes）的 FAIL 与再修正

独立复核（`dawnfm/deepseek-v4-pro`，2026-11-24）判定 **OVERALL: FAIL**，列出 6 条必须修正项。
逐项处置如下（全部可复核）：

| # | 复核意见 | 再修正 | 证据 |
|---|---|---|---|
| 1 | $120^\circ$ (P) 声称 $0.46$/$0.224$，独立枚举为 $0.354$/$0.0083$，且 `run_all` 中无出处 | 并入 **S13b**：精确联合枚举 $45^3$ 个组成三元组给 $0.3514$–$0.3537$ 与 $0.0083$；保守上界 $0.47$/$0.224$（三角/凸性）同时打印。`w2.md`、报告 §4.2 全部改引 S13b | `run_all` S13b |
| 2 | W2.3b 把 $2.315$ 误归 K=2 镜像（真值 $0.648$，即 $G=4$） | 改为**闭式**：K=1 为 $8(G-1)^{3/2}/G^2\eta^3\varepsilon^4$（$G=8$：$2.315$），K=2 镜像 $\mu=\frac12$ 为 $2(G-1)^{3/2}/G^2$（$G=8$：$0.5788$；$G=4$：$0.6495$）。S13b 打印 $G=8$ 两行 | `w2.md` W2.3b, S13b |
| 3 | W3.6′ 的 $B_n=o_P(\eta\sqrt n)$ 与 $D_n/(\eta\sqrt{K_Gn})\Rightarrow N(0,1)$ 不成立（实测方差比 $0.77$–$0.88\ne1$） | **删除**该 CLT：只保留鞅部分 $M_n$ 的严格 CLT；$D_n$ 降为数值命题 W3.6″（S13d：$0.8815/0.8166/0.7924/0.7716$，$t=20/50/100/200$），明确"不声称 $D_n$ 的精确 CLT" | `w3.md` W3.6′, 报告 §5.4, S13d |
| 4 | `certify.py` 的 `_pad_iv` 外扩 $10^{-30}$ 使 $y^\ast$ 偏离真值，区间不含真值 | `_pad_iv` 改为 $10^{-12}$ 相对外扩 + straddle-aware 二分；在 $y^\ast$ 的**整个括号**上取 hull；与 60 位独立值核对：$y^\ast,\Lambda,c_G,C_G,\varepsilon_\star$ 对两池、$G=2,8,16$ **全部含真值**。另修 `cGmin` 的 $y_2$ 坐标错误（原把 $y_2$ 也取成 $y_1$，使 $\varepsilon_1$ 偏大 30 倍），现 $\varepsilon_1$ 区间与 S12 逐项一致（宽 $\le7\times10^{-13}$） | `certify.py`, S13 |
| 5 | 报告 §8 "~$10^{-50}$ 宽" 不实；区间证书出处应指 S13 | §8 改述为"宽度由 $y^\ast$ 括号决定，$\sim10^{-9}$"；出处改为 S7/S8（浮点外向区间）+ S13（`mpmath.iv` 形式证书） | 报告 §8 |
| 6 | `w1.md` 末行"盆地 $=\Delta^\circ\setminus D$"未限定 | 改为"严格只覆盖 I-C 楔形；全单纯形仅数值"；报告 §3.5 同步 | `w1.md` W1.9, 报告 §3 |

复核后自查（同一轮内）又发现并修正 **W2.5′ 对 $p=2$ 的两处实质问题**（复核未列，但影响数学正确性）：
(i) (H1) 余项改为**相对形式** $\mathbb E[\Delta X]=-\eta gX^p(1+O(\eta)+O(X))$
（原 $O(\eta^2X^{p-1/2})$ 在 $X\ll\eta$ 时比两条模型的真实余项松，PASS 不了超鞅估计）；
(ii) $p=2$ 的停时不能用 $u=2X^{-1/2}$（其漂移 $g\eta\sqrt X$ 随 $X\to0$ 退化），
改用 $u=1/X$（漂移恒为 $g\eta$），界相应改为
$\mathbb E[T_\rho]\le(1/\rho-1/X_0+O(\eta/\rho))/(g_-\eta)$；
扩散区下界统一为 $\varepsilon_{\rm sat}=C_{\rm sat}\eta^2$（$C_{\rm sat}=O(1)$）。
两条链的 $(a)$ 超鞅与 $(b)$ 下鞅漂移已在 $\varepsilon$ 网格上精确枚举核对（120 (P)：$\mathbb E[\Delta(2/\sqrt\varepsilon)]\approx\eta\Lambda_G$；
A=2 (S)：$\mathbb E[\Delta(1/\varepsilon)]\approx\eta c_G$）。

复核同时确认：$\varepsilon_\star\asymp1/(\eta G)$ 的**负结果/口径修正**已交付（PASS）；
S7/S8/S12/S13 的其余数字与当前 stdout 一致（PASS）；CRN 含 $G=4,16$（PASS）。

**结论**：上述再修正把唯一剩余的定量错误（W3.6′ 的 $D_n$ CLT）删除并降级为数值命题，
其余为出处/措辞/区间实现修正。三条命题的强度分类不变：
命题 I（population 精确迁移；sample 楔形严格 + 全单纯形数值）、
命题 II（超鞅/停时结构严格，常数 S13b 可复核）、
命题 III（A=2 严格证伪；$120^\circ$ 池为鞅 CLT + 路径级数值的弱论断）。

### 最终冻结快照（重跑自检后）

* `python3 goal/run_all.py` 连续两次运行除 `[done in X s]` 外**逐字节一致**（固定种子）；最近一次 `[done in 83.2 s]`。
* md5（**第二版快照**；第五轮复核开始后执行方又修正了 W2.5′ 的 (H1) 二阶项与 S13c 的交叉点打印，
  复核员看到的是第一版快照，差异见下）：
  `run_all.py 12e3172b…`、`report.md 26f9ed02…`、`proof/w2.md 306d8c33…`、`results/run_all.txt 1f8ce3ef…`；
  第一版（复核员快照）：`run_all.py 0cf30ae9…`、`report.md caa42be4…`、`proof/w2.md c938ec55…`、
  `results/run_all.txt 6daa2175…`；`w1.md fdd81d94…`、`w3.md 399e9ddb…`、`certs.md a5062e0e…`、
  `infra/certify.py 1848b46e…` 两版相同。
* 本轮修正后的 W2.5′ 结构说明：(H1) 相对形式 $O(\eta)+O(X)$；$p=\tfrac32$ 用
  $u=2X^{-1/2}$、$p=2$ 用 $u=1/X$；扩散区 $\varepsilon_{\rm sat}=C_{\rm sat}\eta^2$（$C_{\rm sat}=O(1)$）；
  两条链的漂移已在 $\varepsilon$ 网格上用精确枚举核对。

**第五轮复核期间的修正（自查，共三处收紧）**：
1. W2.5′ 的 (H1) 相对余项补上 $p=\tfrac32$ 的二阶均值移位项 $+\tfrac12\eta^2K_GX$
（相对误差 $\tfrac{\eta K_G}{2\Lambda}X^{-1/2}$，**正**号）；
2. S13c 打印解析交叉点；
3. **交叉点自纠**：$\mathbb E[\Delta V]$（$V=\sqrt X$）的变号不能直接用
$\mathbb E[\Delta X]$ 的交叉点 $(K_G/2\Lambda_G)^2\eta^2=4.783\times10^{-6}$——
对 $V$ 的展开里方差项 $-\tfrac18\eta^2KX^{1/2}$ 抵消均值移位 $+\tfrac14\eta^2KX^{1/2}$ 的一半，
故超鞅交叉点是 $\varepsilon_c^V=(K_G/4\Lambda_G)^2\eta^2=1.196\times10^{-6}$；
S13c 的精确一步律二分为 $1.335\times10^{-6}$（$\eta=10^{-2}$），一致。
$\mathbb E[\Delta X]$ 自己的交叉点 $4.78\times10^{-6}$ 仍打印，避免混淆。

第三版快照 md5：`run_all.py ebd7b6e6…`、`report.md ad929e28…`、`proof/w2.md 425b8677…`、
`results/run_all.txt 2258746a…`（第二版之前的快照见上；复核员看到的是第一/第二版，
差异仅为上述收紧）。

---

## 第五轮独立复核（verify5-final）：**OVERALL: PASS**

复核员（`dawnfm/deepseek-v4-pro`，high）对 A–G 全部逐项 PASS：
W2.5′ 的 Taylor/下鞅对/停时/过冲、两条链的精确枚举漂移、ε_sat 充分性；
W3.6′ 的降级与 S13d；命题 I 的盆地限定与 ε1 区间；区间证书（60 位独立复算含真值）；
数字一致性（15 处抽检）；复现（exit 0，两次运行逐字节一致）。
分类：命题 I 已证（(P) 精确 + (S) 楔形；全单纯形仅数值）；命题 II 在扩散区已证；
命题 III 对固定 η 已证伪（A=2 严格 + 120°(P) 鞅 CLT）。

**3 条轻微项的处置（核准后当轮修正）**：
1. `w2.md` (b) 的 `¾η²K√X` 指数错 → 改为显式 `−½η²KX^{−1/2}+¾η²KX^{−1/2}=+¼η²KX^{−1/2}`；
2. `C_sat` 公式方差项 `K_+/g_-²` → `(K_+/g_-)^2`；
3. `w3.md` 的 `Σ√ε_i<∞` 技术错误 → 删除；改为「无条件自归一 CLT + 确定性归一需
   Cesàro 平均 (1/n)Σ√ε_i→0」的两段式陈述（固定 η 下链可能停在地板，不再声称 ε_n→0）。

---

## 第五轮复核之后的第三批自查修正（极端尾部与过冲控制）

复核员 PASS 后，执行方自查发现两处**更深的诚实性问题**（不在复核清单内），已修正：

1. **(H3″) 不能作为路径 a.s. 界**。S13b 的 $0.354$/$0.99$ 是**线性化系数**；有限 $\eta$ 的
   极端共谋事件（概率指数小，$45^3$ 枚举的最大概率 $\sim10^{-98}$）可使 $|\Delta\varepsilon|=O(\varepsilon)$。
   故 W2.5′ **删除路径界假设**，overshoot 改用 (H2) 的 $L^2$ 控制：
   $\mathbb E[(\Delta u)^2\mid\mathcal F]\le K\eta^2X^{-1}\le K\eta^2/\rho$
   （$p=\tfrac32$ 与 $p=2$ 同一形式），$\mathbb E|\Delta u|\le\eta\sqrt{K/\rho}$，
   相对量级 $O(\eta)$；停时界不再需要 $\rho\gg\eta^2$。
2. **W3.6′ 的增量界** $|\Delta M|\le C\eta$ 对 $p=\tfrac32$ 不成立（真实
   $\max|\Delta\log\varepsilon|$ 在 $\varepsilon=10^{-6}$ 处为 $3.34$）。改为
   $|\Delta M|\le C\eta/\sqrt{\varepsilon_\star}=:C_\eta$（固定 $\eta$ 常数，噪声地板图景），
   Lindeberg 仍成立（$C_\eta/(\eta\sqrt{K_Gn})\to0$）。
3. S13c 新增**真实（有限 $\eta$）一步矩**检查：(H2)/(H3′) 的常数在两条链上都被真实更新满足
   （$120^\circ$ (P)：$0.0916/0.0740$、$0.0074/0.0048$、$\max|\Delta\varepsilon|=2.965\times10^{-5}/8.251\times10^{-6}$；
   A=2 (S)：$3.476/3.477$、$2.292/2.292$、$\max|\Delta\varepsilon|\approx\varepsilon$）。

这些修正**只收紧、不放松**结论：停时界与鞅 CLT 的结论不变，证明不再依赖任何未证的路径界。

**最终快照（第三批修正后，两次重跑逐字节一致，`[done in ~101 s]`）**：
`run_all.py f125d443…`、`report.md c817e29e…`、`proof/w1.md`（同前 `fdd81d94…`）、
`proof/w2.md 291dfdd5…`、`proof/w3.md af55d567…`、`proof/certs.md`（同前 `a5062e0e…`）、
`infra/certify.py`（同前 `1848b46e…`）、`results/run_all.txt a6910368…`。

**第三批增量核验结果（FIXES2）**：第 1、2 条 PASS（(H3″) 删除 + $L^2$ 过冲；S13c 真实一步矩）；
第 3 条 FAIL（仅一处）：`w3.md` 的**定理陈述框**未同步——仍写 `|\Delta M|\le C\eta` 与无条件
$M_n/(\eta\sqrt{K_Gn})\Rightarrow N(0,1)$，与已改好的证明与报告矛盾。**已当轮修正**：
陈述框改为 (i) 无条件自归一 / (ii) 确定性归一（Cesàro 条件）结构；
`proof/w3.md` 新 md5 = `76d6ac9a…`，已提交 `FIXES3` 复验。

**`FIXES3: PASS`**（复核员）：陈述框（md5 `76d6ac9a…`）已与证明、报告 §5.4 完全一致，
无残留旧表述。**至此复核闭环：OVERALL PASS、FIXES PASS、FIXES2/FIXES3 PASS，必须修正清单清零。**

### 最终冻结快照（收尾）

```
run_all.py          f125d443d65fd24884cd4c4389647bb6
report.md           c817e29ed21c59eb423adddf2309d09d
proof/w1.md         fdd81d94c849e772e0c8869300e002ba
proof/w2.md         291dfdd5332d9e01965ab04af81378a2
proof/w3.md         76d6ac9a3a20972c0e72fd435328ee22
proof/certs.md      a5062e0e06b7476916e37f55994ac5d2
infra/certify.py    1848b46e538d45f452f569067807b2bf
results/run_all.txt a691036817f3efe10b5dd527d00ae048
DELIVERY.md         a27b20aac481f6abe02c1726175132d7（更新前）
```

---

## 详细验收 FAIL（噪声地板代数）与修正

独立验收（第三轮详细验收）判定 FAIL，核心是**命题 II 明确交付项的代数错误**：
`report.md` §4.3 第 4 条、`proof/w2.md` W2.8(iii)、`certs.md` C5、`DELIVERY.md` 曾写
"$\eta g\varepsilon^{3/2}=\eta^2G\varepsilon^3\Rightarrow\varepsilon_\star=g/(\eta G)$" 与
"同一平衡给 $\Lambda_G/(\eta K_G)\propto G/\eta$"——两处代数都错。处置：

1. **逐式修正**（四处文本统一）：
   * 计划约定（$\mathrm{Var}=\Theta(\eta^2G\varepsilon^3)$/步）漂移=方差：
     $\varepsilon=(g/(\eta G))^{2/3}$（不是 $1/(\eta G)$）；漂移=标准差只给 $g=\sqrt G$；
     $1/(\eta G)$ 仅当漂移 $\propto\varepsilon^2$（额外假定）。
   * 本模型 $120^\circ$ (P)：单步漂移=标准差给 $K_G/\Lambda_G^2\propto1/G$；
     连续时间给 $\eta K_G/\Lambda_G^2\propto\eta/G$；累计给 $(2\eta K_G/\Lambda_G)^2\propto\eta^2/G^2$；
     字面方差平衡给 $(\Lambda_G/(\eta K_G))^2\propto G^2/\eta^2$（非地板）。
   * A=2 (S)：漂移=标准差给 $C_G/c_G^2\propto1/G$；字面方差平衡给 $c_G/(\eta C_G)\propto\sqrt G/\eta$。
2. **120° 版证伪不再写成严格**：§5 开头改为"弱论断（自归一 CLT + 数值 + 恢复定理）"，
   与 §5.4、§0、DELIVERY 一致。
3. 过期引用：§7 的"定理 III-C"改为 W3.6/W3.6′；§8 的"有理概率"改指 `infra/certify.py`；
   §0 的命题 II 行补"仅扩散区；$p=2$ 用 $u=1/\varepsilon$"。
4. S13 区间打印改为 17 位有效数字（原先 9 位小数把 one-hot 的 $\varepsilon_\star$ 宽度抹平）。

### 详细验收 FAIL 修正后的最终快照

```
run_all.py          03cf8b465bc47c3880d9a89db75ce0c0
report.md           bcb7645fb50a318065298d29f78f0820
proof/w1.md         fdd81d94c849e772e0c8869300e002ba
proof/w2.md         2afa495b01b7bd52cce4d81929ef9e06
proof/w3.md         76d6ac9a3a20972c0e72fd435328ee22
proof/certs.md      7ccab7e144440676777fbd1a2ee08e21
infra/certify.py    1848b46e538d45f452f569067807b2bf
results/run_all.txt 49af04c06a70fcfcfaef799d091296b4
```
两次运行 exit 0、除 `[done in X s]` 外逐字节一致（120.2 s / 120 s 量级，受机器负载影响）。

---

## 详细验收再次 FAIL（I-C 中间式 / §3.1 标注 / 严格负性 / 2^G 工件）与修正

1. **I-C 证明的中间恒等式错误**（`w1.md` §I-C 第 1 条）：原写
   $\dot\varepsilon=\sum_b\pi_b(F_b-\langle\pi,F\rangle)$（恒为 0）且一个不成立的"精确重排"。
   已改为正确推导：$\dot\varepsilon=-\dot\pi_0=\pi_0(\langle\pi,F\rangle-F_0)$，
   $\langle\pi,F\rangle-F_0=\varepsilon(\sum_b y_bF_b-F_0)$，故
   $\dot\varepsilon=\varepsilon(1-\varepsilon)L(F)$（无余项）。
2. **§3.1 表 (S) 列边界系数**：原写 $\Theta(s,0)=+0.6\kappa_G$（把 (P) 的 $\kappa_G$ 乘子
   误用于 (S)）。已改为 (S) 横向流 $\mathrm dy/\mathrm d\tau=+0.6\sqrt{G-1}\,y(1-y)^2$，
   $y\to0$ 系数 $+0.6\sqrt{G-1}$（$0.6=3/5=\sum_q\mu_q\operatorname{sgn}(\Delta_{q,2})$）。
3. **I-C 在 $\varepsilon=\varepsilon_1$ 的严格负性缺口**：原不等式丢掉 $(1-\varepsilon)$ 因子，
   在比值分支括号恰为 0。已改为保留因子：
   $\dot\varepsilon\le-\varepsilon^2(1-\varepsilon)[c_G^{\min}(1-\varepsilon)^{G-1}-B_G\varepsilon]$，
   并用 $B_G\varepsilon\le c_G^{\min}(1-\varepsilon_0)^G$ 得括号
   $\ge c_G^{\min}\varepsilon_0(1-\varepsilon_0)^{G-1}>0$（两个分支都成立），
   显式裕量写出。I-C 的阈值公式与 S12/S13 数值不变。
4. **$2^G$ 精确枚举器字面工件**：新增 `infra/kernel_a2.py` 的
   `tuple_enum_exact` / `kernel_table_exact` 与 `run_all` **S14**：
   字面枚举 $2^G$ 个有序元组（$G=2,4,8,16$），返回
   (i) 精确 Fraction 概率（和严格为 $1$，计数和 $=2^G$）；
   (ii) $\mathbb E[\hat g_0]$ 的精确代数形式 $\sum_s c_s\sqrt s$（$c_s\in\mathbb Q$），
   并与 `certify.E_ghat_iv` 的区间交叉验证（S14 打印"inside: True"）；
   (iii) K=2 镜像的转移核，概率为 Fraction 且和严格为 1。
5. **文档级**：`certs.md` 头部改为 S13 正式证书；README/DELIVERY 的运行时间改为 ~85–140 s；
   `certify.py` 的 A≠3 fallback 加注"非真正最小值、报告不使用"。

### 本轮（I-C/2^G）修正后的最终快照

```
run_all.py          4d9cf9131a62b7eebbad04de4f25bf07
report.md           ea67978cbdeb5d7be23a79c72d27e5d4
proof/w1.md         67016909a4f6cee6d849eeaf02c15759
proof/w2.md         2afa495b01b7bd52cce4d81929ef9e06
proof/w3.md         76d6ac9a3a20972c0e72fd435328ee22
proof/certs.md      22e36843f644beb4754700115632d9ad
infra/certify.py    ee564eecb50a5d0aea6f6eec5d53b718
infra/kernel_a2.py  ebc96a01833fc0d872e7b160e90042a8
results/run_all.txt 49233bf37a9f84c21bd0da64c5d8c773
```
两次运行 exit 0、除 `[done in X s]` 外逐字节一致（127 s / ~130 s）。

---

## 详细验收第三轮 FAIL（停时界 / W3.2(iii) / 其余）与修正

1. **命题 II 停时界的穿越步过冲**（`w2.md` (c)）：原用无条件 $L^2$ 矩
   $\mathbb E[|\Delta u|^2]\le K\eta^2/\rho\Rightarrow\mathbb E|\Delta u|\le\eta\sqrt{K/\rho}$
   控制首次穿越步——**错误**（穿越步被事件偏置；独立模拟：A2K1(S)、$\rho=10^{-4}$ 处过冲均值 32.0
   vs 声称 1.87）。已改为**路径过冲**：新增假设 (H3‴)
   （$|\Delta\log X|\le C_\ell\eta X^{-1/2}$ 或 $|\Delta X|\le C_j\eta X$，由更新公式给出），
   穿越步给 $X_T\ge\rho(1-C_j\eta)$（$p=2$）或 $X_T\ge\rho e^{-C_\ell\eta/\sqrt\rho}$（$p=\tfrac32$），
   从而 $u_T\le u(\rho)(1+O(\eta))$ 或 $u(\rho)(1+O(\eta/\sqrt\rho))$；
   $p=\tfrac32$ 恢复条件 $\rho\gg\eta^2$。W2.6/W2.7 相应改写；旧 $L^2$ 论证删除并写入注 W2.5′c。
2. **W3.2′(iii) 固定 $\eta$ 高斯 CLT**：原式在固定 $\eta$ 下有 $O(\sqrt\eta)$ 偏差与偏度
   （非高斯）。已改为**联合极限**（$\eta\to0,n\to\infty$）的标准正态 + 固定 $\eta$ 的 $O(\sqrt\eta)$
   修正声明；证伪 $t^{-2}$ 律只依赖 (ii) 的依概率发散；报告 §0/§5.1/§7 同步降级措辞。
3. **W3.6′(i) Lindeberg**：原"噪声地板上均匀有界"非 a.s.；改为**显式条件** (L)
   $\max_{i\le n}|\Delta M_i|=o_P(\sqrt{\langle M\rangle_n})$，并给出两种情形的验证
   （停地板：界 $O(1)$；漂移衰减：$O(\log n)$）。
4. 此前一轮的 I-C 恒等式、§3.1 (S) 边界系数、$\varepsilon_1$ 严格负性、$2^G$ 字面精确枚举器
   （S14）均已修正（见上节）。

**快照**：`run_all.py 4d9cf913`、`report.md dea3838c`、`w1 67016909`、`w2 7c1a5de7`、
`w3 2770fa81`、`certs 22e36843`、`certify.py ee564eec`、`kernel_a2.py ebc96a01`、
`results/run_all.txt 49233bf3`（脚本未再改动；最后一次两次重跑逐字节一致）。

---

## 详细验收第四轮 FAIL（W3 残留与显示/引用）与修正

1. **W3.1 (P) 的 $c(m)$ 公式**：已改为 $c=X(m)^2/\sqrt{\varepsilon(1-\varepsilon)}$
   （$=p_0p_1/\sqrt{\varepsilon(1-\varepsilon)}$；$m=1$ 时与 W3.3 的 $(G-1)/(G^2\sqrt{\cdot})$ 一致），
   并加注"原式漏平方"。
2. **W3.3 的 liminf/limsup 证明**：删除草稿残句，补全：
   liminf 用 $M_i=2\log i$ 的几何尾界 + BCL 给 $W_i\le M_i/p_i$ 最终成立，
   $n_k\le C'kM_k/\varepsilon_{k-1}$，配合 $k=O(\varepsilon^{-1/2})$、指数衰减得 $n_k^2\varepsilon_k\to0$；
   limsup 用 $\mathbb P(W_k\ge1/(2p_k)\mid\mathcal F)\ge e^{-1/2}$ + Lévy 条件 BCL 得无穷多次，
   末端 $n=n_{k+1}-1\ge W_k$ 给 $n^2\varepsilon_n\ge c/\varepsilon_k\to\infty$。
3. **W3.2′(iii)**：标准化改为 $Z=(Y_n-\eta c_Gn)/(\eta^{3/2}\sqrt{C_Gc_G/2}n)$（$\mathrm{Var}\to1$），
   并明确标注为**扩散逼近的启发式**（联合极限 $\eta\to0$），不作严格定理；主证伪只依赖 (ii)。
4. **W3.6′ (L)**：删除"衰减时 $O(\log n)$"的错误验证；明确衰减路径下
   $\max|\Delta M_i|/\sqrt{\langle M\rangle_n}\asymp\sqrt{\Lambda\eta/K_G}\approx0.107\ne o(1)$，
   自归一 CLT 严格地只在 (L) 成立时陈述（地板窗口/A=2），120° 衰减瞬态只作数值。
5. **S13(C) 打印**：改为 17 位有效数字（$G=8,\varepsilon=10^{-2}$ 的 $E[X]$ 显示
   $[0.025827736210774038,0.025827736210911473]$，真值 $0.02582773621084275703$ 在区间内）。
6. **文档**：`report`/`w1`/`README` 的 S0–S13 → S0–S14；§7 旧定理名 III-A1/A2/III-B 改为
   W3.2′/W3.3′/W3.4 + S14；DELIVERY 快照 md5 随最终重跑更新。

### 第四轮修正后的最终快照

```
run_all.py          6fc31df36313955341f52ca82430f026
report.md           26d1591c40861bd3ee40ec90be190298
proof/w1.md         27adf79d434492383cc51ec880933dc5
proof/w2.md         d3293f46eff22889b70b24c0ba5bd05a
proof/w3.md         11a4121dd5f83db43a3f6594760d61b4
proof/certs.md      22e36843f644beb4754700115632d9ad
infra/certify.py    ee564eecb50a5d0aea6f6eec5d53b718
infra/kernel_a2.py  ebc96a01833fc0d872e7b160e90042a8
results/run_all.txt 9c117c6a7c760e7eeb33eb1b187e6fbb
```
两次运行 exit 0、除 `[done in X s]` 外逐字节一致（89.8 s / ~100 s）。

---

## 详细验收第五轮 FAIL（W3.2(iii) 初值项与 W3 残留）与修正

1. **W3.2′(iii) 显示式在声明区间内为假**：$\eta n\to\infty$ 不足以保证初值项消失。
   已改为以**精确均值** $\mathbb E[Y_n]$ 中心化：
   $(Y_n-\mathbb E[Y_n])/(\eta^{3/2}\sqrt{C_Gc_G/2}n)\Rightarrow N(0,1)$，
   条件改为 $\eta^{3/2}n\to\infty$；并注明以 $\eta c_Gn$ 中心化需额外的
   $\eta^{3/2}n\gg Y_0$。仍标注为扩散逼近的启发式，主证伪只依赖 (ii)。
2. **W3.6′(L) 的衰减速率/比值**：120° (P) 的 ODE 是 $\varepsilon_i\approx4/(\kappa^2\Lambda^2\eta^2i^2)$
   （$\sqrt{\varepsilon_i}\approx2/(\kappa\Lambda\eta i)$），不是 $1/(\Lambda\eta i)$；
   粗糙界给 $\max|\Delta M_i|\approx(C\kappa\Lambda/2)\eta^2n$，比值随 $n$ 增长，
   **不能**验证 (L)（删除错误的 0.107）。明确：A=2 (S) 满足 (L)；A=2 (P) **不**满足
   （数值 max$|\Delta\log\varepsilon|\approx21.7$ vs $\sqrt{\langle M\rangle}\approx7.7$），
   其结论只依赖 W3.3；120° (P) 只在地板窗口/数值上支持。
3. **w2.md D1–D4**：(H3‴) 的 p=3/2 推导改为**积分/中值形式**
   $\Delta\log\varepsilon=\eta\int_0^1\sum_b\partial_{\theta_b}\log\varepsilon\,\hat g_b\,ds$、
   $\sum_b|\partial_{\theta_b}\log\varepsilon|\le2$（无 $O(\eta^2|\hat g|^2)$ 余项）；
   停时分母的 $(1-o(1))$ 改为显式 $1-O(\eta)-O(X_0)-O(C_{\rm sat}^{-1/2})$；
   注明累计地板 $7.65\times10^{-5}<$ 扩散区下界 $4.03\times10^{-4}$ 是**不同口径**；
   (H2) 加 $\eta^2\ll X$ 的有效域注记。
4. **报告残留**：§0 的"$n\varepsilon_n$ 依分布到非退化极限"改为"精确极限律不声称"；
   §5.2 的"非退化跳跃型极限"改为数值陈述；删除"III-B"旧名；§5.4 结论明确
   "全称版严格失败、120° 版弱论断"；S4 的 `eps_t` 标签改为 `eps_n`（实为 $\varepsilon_n n^2$）；
   S13b 节标题的 H3″ 改为 (H3‴)。

### 第五轮修正后的最终快照

```
run_all.py          6e3cff0a6bdabfcc696e76df9ee23ff6
report.md           59154747e1c163cc0667ef9fd8670fd9
proof/w1.md         27adf79d434492383cc51ec880933dc5
proof/w2.md         cfa633e5c348698a3cf077193e8c1828
proof/w3.md         c4db4444d445740f46ee1c96600b55d5
proof/certs.md      22e36843f644beb4754700115632d9ad
infra/certify.py    ee564eecb50a5d0aea6f6eec5d53b718
infra/kernel_a2.py  ebc96a01833fc0d872e7b160e90042a8
results/run_all.txt 4d386c3ac6de58251f8c4f31d426415d
```
两次运行 exit 0、除 `[done in X s]` 外逐字节一致（113.7 s / ~110 s）。
