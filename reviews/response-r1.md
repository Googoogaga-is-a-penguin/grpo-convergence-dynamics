# 对 `review-r1.md` 的逐条回应与自检记录

> 审阅对象：`report.md`（本轮重写后）、`proof/11-sign-law.md`（新增）、`proof/12-statistical-resolution.md`（新增）、`proof/99-archive.md`（新增）、`README.md`（重写）。旧稿逐字备份：`proof/98-report-r0-verbatim.md`。
>
> 口径：本文件只记录**做了什么、没做什么、为什么**，以及每条新定理的自检。不重复数学内容。

---

## 0. 结构变化一览

| 旧结构 | 新结构 |
|---|---|
| §1 缺陷律（主定理） | §1 定理 1.1 符号律（主定理），缺陷律降为**推论 1.4**（$|A|=2$ 退化特例） |
| — | §2 定理 2.1 统计可分辨性下界 + 命题 2.2（$\eta$-free 样本成本）+ 推论 2.3（$H$ 陈述统一） |
| §4.1 40+ 条并列定理 | §3 六条（精确有限 $G$、负仿射、匹配律 $\Theta(\Delta^2)$、阶数律+精确常数、样本 std 双边界、$K\ge3$ 相图），其余移入 `proof/99-archive.md` |
| §5 global-std | §4（保留，含与定理 1.1(i)/1.2(a) 的接口） |
| §9 与已有工作（25 行表） | §7（保留并修正 3 行错误表述） |
| §11 结论 | 并入摘要与 §1；删掉"$K=2$ 是无条件正向的主结果" |

新增文件：`proof/11-sign-law.md`（约 250 行）、`proof/12-statistical-resolution.md`（约 150 行）、`proof/99-archive.md`（约 300 行，含移出理由）、`reviews/response-r1.md`（本文件）、`experiments/sign_law_check.py` + `.out`（核对脚本）。

---

## 1. P0：符号律与二分 —— 完成

**定理 1.1（`proof/11` 定理 11.3）**

- 进度恒等式 $\mathrm dJ/\mathrm dH=(1-1/G)\sum_{q,r}\mu_q\mu_r\sigma_q\langle v_q,v_r\rangle_{\pi^2}=(1-1/G)\mu^\top D_\sigma M\mu$（引理 11.2，三行，用到引理 11.1 的 baseline 恒等式）。
- (i) 等尺度 $\Rightarrow$ $Q=\sigma\|\mathbb E[g]\|^2/(1-1/G)\ge0$，等号 $\iff\mathbb E[g]=0\iff\nabla J=0$。
- (ii) $K=2$ 的显式阈值 $M_{12}<-T$（$T$ 显式，且证了"反序 $\Rightarrow T<\sqrt{m_1m_2}$"，故判据非空；等尺度 $\Rightarrow T\ge\sqrt{m_1m_2}$，判据空）。
- (iii) $K\ge3$：显式有理数证书 $Q=-29/100\cdot(1-1/G)$ + 开邻域（$|\delta\mu|_\infty\le1/20$ 内全负）。
- (iv) 二分（定理 1.2 / `proof/11` 定理 11.4）：$Q\ge c\|\nabla J\|^2$ $\Rightarrow$ 单调 + $\omega$-极限无伪稳定点（bandit）+ 平均平方梯度 $O(1/(cH))$；$Q<0$ $\Rightarrow$ 开邻域反学习。等尺度给 $c=(1-1/G)/\sigma$，实例给 $Q<0$，两支都非空。

**与 review §P0 期望形式的差异（有意为之）**：

1. review 写的 $Q=(1-1/G)\sum\mu_q\mu_r\sigma_r\langle v_q,v_r\rangle_\pi$ 与"$\|v_q\|_\pi=1$"**不能同时成立**：$\pi$ 度量下单位方向的 Gram 对角元是 $1$，而 $\mathrm dJ/\mathrm dH$ 的二次型对角元是 $\mathrm{sd}\times m_q$。我把它写成 $\langle\cdot,\cdot\rangle_{\pi^2}$（写法 1）并说明两种写法只差一个逐项正因子（$\pi$ 均匀时是常数 $|A|$）。**符号结论完全相同**，但数值必须按统一口径报（见 §3 的核对）。
2. (iv) 的 $O(1/(cH))$ 是**平均平方梯度**的速率，不是 suboptimality 速率；后者需要 $\pi_{\min}$ 正下界（定理 1.2(a3)(a4) 已写明）。这避免了 review 自己警告的"过度声称"。

**自检**：假设是否用到？——用到 (a) 有限动作 + 共享 tabular softmax（引理 11.1 的 $\mathbb E[S]=0$），(b) $w_q$ 与群组无关（否则 $\mathbb E[g_q]\ne(1-1/G)w_q\Pi r_q$），(c) $\sigma_q>0$（$r_q$ 非常数）。反例：$K=2$ 反序 + 近对径给出 $Q<0$，与 (i) 不冲突（等尺度时 $T\ge\sqrt{m_1m_2}$）。不等式方向：$|M_{12}|\le\sqrt{m_1m_2}$ 给出的**下界**用于"$(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)\ge0\Rightarrow Q\ge0$"，方向正确。与旧结果重复：严格包含 8.3(7)/8.5u/8.5f/8.5i/8.5aj，已在 `proof/11` 开头与推论 11.6 写明。

---

## 2. P1：$H=\Omega(1/\delta)$ 降级为统计可分辨性 —— 完成（含明确的 scope 限制）

**定理 2.1（`proof/12` 定理 12.2）**：$\|m\|=\Theta(\delta^p)$、$c_-I\preceq\Sigma\preceq c_+I$（$c_+ \le 2G$ 由引理 12.1 显式给出）$\Rightarrow$

- (a) 无偏估计 CR 下界 $\mathbb E\|\hat m_N-m\|^2\ge(A-1)c_-/N$；
- (b) Gaussian 位置族上 van Trees（覆盖有偏估计器）同阶；
- (c) 角度 $\mathbb E[\sin^2\angle]\ge c_-/(N\|m\|^2)=\Theta(1/(\delta^{2p}N))$，故常数角度需 $N=\Omega(\delta^{-2p})$；
- (d) 匹配上界：样本均值以 $O(1/(\delta^{2p}))$ 个样本达到常数角度（Hoeffding）；
- (e) $\Delta$ 族 $N=\Theta(\Delta^{-4})$；
- (f) 分离：constant-scale 只需 $\Theta(1)$。

**命题 2.2**：$\eta$-free 的 SNR 视界 $HN=\Omega(\delta^{-2p})$。这是把"$H=\Omega(1/\delta)$ 可被 $\eta\mapsto\eta/\delta$ 抵消"这一批评真正解决的地方：$\eta$ 在两个量中同阶出现，比值只依赖 $HN$。

**推论 2.3**：把 $H$ 的三句话（固定 $\delta$ 的预算 / 有界步长的步数 / 无条件样本成本）分开写，并显式说明 $\inf_\delta H=O(1)$ 是"允许调 $\delta$"时的另一句话——即 review §6 指出的内部矛盾。

**如实说明的局限**（`proof/12` §12.6 与 `report.md` §2.4）：

- 是 **per-instance 估计下界**，不是 pool 类 minimax；
- **不是优化下界**（不分辨方向的算法不受约束）；
- van Trees 只对 Gaussian 位置族证明；真实离散分布的 two-point 版本未逐条写出（标准技术，但未做）；
- 常数 $c_-$ 只证存在性；
- RLVR 黑箱 verifier 的论证只用于说明"为什么 Monte Carlo 问题是实的"，定理本身仍在有限 $A$ 上。

---

## 3. review §7 反例的独立复算 —— 数字全对，但有三处必须写明的差异

复算脚本：`experiments/sign_law_check.py`，输出 `experiments/sign_law_check.out`。算术为精确有理数 + 50 位精度，枚举按计数向量精确求和（非 Monte Carlo）。

**核对结果（全部一致）**：

| 量 | review §7 | 我的复算 |
|---|---|---|
| $\mathrm dJ/\mathrm dH$（population，$1-1/G=1$） | $-0.29$ | $-\frac{29}{100}$（精确） |
| $\nabla J$ | $(-1.837,-0.245,2.082)$ | $(-1.8371,-0.2449,2.0821)$ |
| $\mathbb E[g]$ | $(0.367,-0.245,-0.123)$ | $(0.1225,-0.0816,-0.0408)$（**写法差异，见下**） |
| $\cos$ / 角度 | $-0.68$ / $133^\circ$ | $-0.6811$ / $132.93^\circ$ |
| $G=2,4,6,8,10$ 的精确枚举 | $-0.053,-0.079,-0.086,-0.089,-0.091$ | $-0.05262,-0.07928,-0.08621,-0.08914,-0.09079$ |
| $\delta=10^{-2}$ 平滑仍为负 | 是 | 是（$\mathrm dJ/\mathrm dH$：加法 $-0.27043$、二次 $-0.27235$，$G=10$；$\pi$-内积：$-0.09014$、$-0.09078$） |
| $J^*$ / $J_{\min}$ | $6.246$ / $-5.511$ | $6.2462$ / $-5.5114$ |
| $\pi\to$ 最差动作、$J$ 单调下降 | 是 | 是（6000 步无一上升，$\pi\to e_0$、$\arg\min\bar r=0$） |

**三处差异（必须写明）**：

1. **review §7 打印的方向坐标不自洽**：$b_1=(1,-1,0)/\sqrt{2/3}$、$b_2=(1,1,-2)/\sqrt2$ 的 $\pi$-范数都是 $1$，但 $\langle b_1,b_2\rangle_\pi=0$，不是声称的 $-1/2$。其数值结果对应抽象 Gram $M_{qr}=-1/2$（我的 $v_q$）。结论不受影响。
2. **review §7 的 $\mathbb E[g]$ 与 $\mathrm dJ/\mathrm dH$ 用了不同归一化**：其 $\mathbb E[g]=(0.367,-0.245,-0.123)$ 是 $\sum_q\mu_qv_q$（即权重 $w_q=1/\sigma'_q=|A|/\mathrm{sd}_q$），而真算法用 $w_q=1/\mathrm{sd}_q$，故真 drift 是其 $1/|A|=1/3$：$(0.1225,-0.0816,-0.0408)$。两种写法下 $\mathrm dJ/\mathrm dH=-0.29$ 都成立（$\pi$ 均匀时逐项相消），但 $\mathbb E[g]$ 的**分量值**不同。
3. **review §2.3 的"population $-0.29$ vs $G=10$ 的 $-0.091$，差 3 倍且收敛极慢"是口径混用**：$-0.29$ 是欧氏配对的 $\mathrm dJ/\mathrm dH$，$-0.091$ 是 $\pi$-内积 $\langle\nabla J,\mathbb E[g]\rangle_\pi$，两者相差因子 $|A|=3$（$\pi$ 均匀）。**同一口径**下 $G=10$ 与 population 只差 $6\%$（$-0.2724$ vs $-0.29$；或 $-0.0908$ vs $-0.0967$），且收敛为 $O(1/G)$（差分 $0.044,0.017,0.010,0.0075,0.0059$）。因此"population 常数不能迁移"的批评在**量级**上过强；真正的缺口只是 $O(1/G)$ 的常数偏差（`report.md` §6.3）。

---

## 4. review §6 的四条内部表述错误 —— 全部改掉

1. **"$K=2$ 是无条件正向的主结果"**：删除。改为推论 1.4 + 注 1.5' 第 1 条：平衡镜像 + 平滑下 $|A|=2$ 无条件正向；一般 $|A|=2$ 池的符号是 $(\mu_0-\mu_1)(\mu_0\sigma_0-\mu_1\sigma_1)$，可为负。旧稿 §11 与 8.5f' 的句子不再存在（旧稿全文见 `proof/98`，但 `report.md` 与 `README.md` 已无此表述）。
2. **"标准 RLVR 的二值 one-hot reward"**：改写为"$K=|A|$ 的 one-hot 族"，并说明 $K=|A|$ 在 RLVR 中不可实现；保留的普遍陈述是零 drift 判据 $0\in\operatorname{conv}\{v_q\}$（推论 3.0，任意 $K,|A|$），one-hot 族只作为非空性见证。
3. **"minimax 最优性"**（4.1x/8.5ab、4.1ai/8.5am）：从全文删除（`grep -c "minimax 最优" report.md` 只剩 §1.5 与 §8 的"已删除"说明）。条目移入 archive §E，并写下方法论教训："对称池上 MSE minimax 设计取 $m=0$，即最优设计恰好是永不前进的设计"。
4. **"$H=\Omega(1/\delta)$" vs "$\inf_\delta H=O(1)$"**：用推论 2.3 的三句话统一；$\inf_\delta H=O(1)$ 的完整陈述移入 archive §H1。

---

## 5. P2–P5 的状态（诚实版）

| 条目 | 状态 | 说明 |
|---|---|---|
| **P2 多状态 / MDP** | **未做，主张撤回** | 旧 4.1ak 的"逐状态 $r_1=-cr_0+\beta$"不是多 prompt 而是"同一任务的相反数"。`report.md` §6.1 与 archive §J 明确撤回；真正的多状态结果需要 landscape/探索条件与样本复杂度，本文没有。这是最大的缺口。 |
| **P3 全局动力学 / $\omega$-极限集** | **部分** | 定理 1.2(a) 给 interior 全局收敛（bandit 无伪稳定点）；**边界分析未证明**（注 11.4'''）。"population ODE 单调把 $J$ 推到全局最小并收敛到最差动作"目前只有数值（6000 步单调、$\pi\to e_0$、$J\to J_{\min}$），**不是定理**。我把它写成观察而非结果。 |
| **P4 minimax prompt 采样** | **未做，提法删除** | 旧 4.1ai/4.1x 的"minimax"不是 minimax；且优化语义下 minimax 设计指向停滞。已删除并归档。若要做真正的 P4，需要在 pool 类上做 Le Cam + 与目标耦合，本文没有。 |
| **P5 population ↔ sample std 可迁移性** | **部分** | 给出 $1+O(1/G)$ 的偏差阶（$\mathbb E[1/s]\cdot\sigma=1+O(1/G)$，靠 $|R_i-\bar R|/s\le\sqrt G$ 的一致有界性 + delta 方法）与 $G=10$ 的 $6\%$ 数值；**没有**符号的普遍定理（定理 1.1 要求 $w_q$ 与群组无关）。$G\to\infty$ 的速率是 $1-O(1/G)$，不是 review 猜的 $1-O(1/\sqrt G)$ 或 $1-O(1/\log G)$。 |

---

## 6. 每条新定理的自检记录

| 定理 | 假设是否被用到 | 是否有反例 | 常数/方向 | 是否与旧结果重复 |
|---|---|---|---|---|
| 引理 11.1 | $w_q$ 与群组无关（证明中先固定 $\theta$）；$\mathbb E[S]=0$ | 样本 std 反例：$w$ 依赖群组，恒等式失效（已知） | — | 教科书（REINFORCE+baseline），明确注明 |
| 引理 11.2 | 同上；$\pi$ interior（$\sigma_q>0$） | $\pi$ 在边界时 $\sigma_q$ 可为零（$r_q$ 常数） | $(Dx)\cdot(Dy)=\langle x,y\rangle_{\pi^2}$ 正确；$m_q\le1$ 用了 $\pi_a\le1$ | 是 8.3/8.5u 的一般化，已注明 |
| 定理 11.3(i) | 等尺度 | 无 | 等号条件 $\bar v=0\iff\mathbb E[g]=0$（用 $\|D\bar v\|=(1-1/G)^{-1}\|\mathbb E[g]\|$） | 新（旧稿无此陈述） |
| 定理 11.3(ii) | $K=2$ | 等尺度时判据空（正确，不是反例） | Cauchy–Schwarz 等号条件 → $M_{12}=-\sqrt{m_1m_2}$；$T$ 的区间由 $(\sigma_1\sigma_2/A_1A_2)$ 缩放得到，已用随机实例 3000 次核对（0 次符号不符） | 严格包含 8.3(7) |
| 定理 11.3(iii) | $|A|=3$、$\pi$ 均匀 | 已核对 $Q=-29/100$ 与开性 | 有理数证书；$|A|\ge4$ 的嵌入未逐条写（已声明） | 新 |
| 定理 11.4(a) | gradient-related；bandit（interior 无伪稳定点）；$\pi_{\min}$ 下界（仅 (a3) 后半与 (a4) 的 suboptimality） | 边界情形未证（已声明） | $O(1/(cH))$ 是平均平方梯度；suboptimality 需 $\mu_0$（已写明） | 重述 Mei/Agarwal 框架，常数来自符号律 |
| 定理 11.4(b) | $Q$ 对 $\theta$ 连续 | 无 | 单步展开 $O(\eta^2)$ | 新（作为二分的一支） |
| 定理 12.2 | 位置族 / CR 正则性；$c_-\le\lambda_{\min}$ | 有偏估计器只在 van Trees 下覆盖 | 维数 $A-1$（均值零子空间）；$\operatorname{tr}\Sigma\ge(A-1)c_-$ | CR/van Trees 是标准工具，已注明 |
| 命题 12.3 | 独立同分布、$\mathbb E\hat g_n=m$ | 若 drift 估计有偏则均值项需改 | 方差相加，$\eta$ 同阶出现 → $HN$ 判据 | 新（这是"真实成本"的关键一步） |

**数值核对的独立验证**：`experiments/sign_law_check.py` §A 在 3000 个随机实例（$|A|\in\{2,3,4,5\}$、$K\in\{2,3,4\}$、随机 $\pi$、随机奖励、$G\in\{2,3,8\}$）上核对三条恒等式：

- $\max|\mathrm dJ/\mathrm dH-(1-1/G)\sum\mu_q\mu_r\sigma_q\Xi(v_q,v_r)|=1.8\times10^{-16}$；
- 等尺度时 $\max|\mathrm dJ/\mathrm dH-\sigma\|\mathbb E[g]\|^2/(1-1/G)|=0$；
- $K=2$ 闭式 $\max$ 误差 $1.8\times10^{-16}$，符号判据 0 次不符；
- $|A|=2$ 的因式分解在 $\varepsilon=\pm1$ 两种情形下均成立（初版脚本把 $\varepsilon=-1$ 的公式用在 $\varepsilon=+1$ 上，产生 50% 假"不符"，已修正）。

有限 $G$ 的枚举代码用**元组暴力枚举**（$G\le4$）与**计数向量求和**（$G\le10$）交叉验证，误差 $1.8\times10^{-17}$。

**另两项独立核对**（防止沿用旧稿的常数）：

- 8.5f 的有理数常数：按 $C(\pi,r_0)=\sum_{a\ne b}\pi_a\pi_b(\nabla J_{0,a}-\nabla J_{0,b})/(r_a-r_b)$ 用 `Fraction` 精确重算，得 $-12181977552105391/388927250000000000$，与 8.5f 逐位一致。
- $C_8$ 的积分：$\frac{2c}{c-1}\int_{0.4}^{0.5}\frac{\mathrm dp}{p(1-p)(1-p^8-(1-p)^8)}=0.911008$，落在 $[0.9081,0.9170]$ 内。$C_\infty=0.9010$ 是 **$G\to\infty$**（固定 $c=10$）的极限 $\frac{20}{9}\ln\frac32=0.9010$；若误取 $c\to\infty$ 会得到 $0.8199$（旧稿未混用，我核对过）。

---

## 7. 仍需读者注意的已知问题

1. `proof/08` 内部两种尺度约定并存：8.5y 用 $\sigma'_q=\|\Pi r_q\|_\pi$（梯度范数），8.5b/c/e/f 用样本 std。二者在 $|A|=2$ 与 $\pi$ 均匀时只差常数；**一般情形是不同估计量**。`proof/11` 注 11.1'/11.2' 已说明，但 `proof/08` 原文未改（保留原样以免破坏引用）。若要统一，需要重写 8.5y 的陈述——本轮没做。
2. `report.md` §3 的定理 3.1–3.6 是从旧稿浓缩的，原证明仍在 `proof/08`；**编号映射在 `report.md` 头部表格**中给出。旧稿的许多"定理 4.1x"标签在 archive 中保留，与正文编号不连续（这是有意的：便于对照）。
3. 定理 1.2(a3) 的"$\pi_{\min}\ge\varepsilon_0$ 轨迹段"是一个**条件**，不是结论；边界情形（$\pi\to$ 顶点）没有定理。若审稿人追问"你的二分是否覆盖真实轨迹"，答案是不完全覆盖。
4. 定理 1.1 的 (iii) 只给 $|A|=3$、$\pi$ 均匀的证书；$|A|\ge4$ 与 $\pi$ 非均匀的实例缺失（陈述仍成立）。
5. `proof/12` 的 van Trees 版本只覆盖 Gaussian 位置族；对真实离散分布的 two-point 版本没有写出来。
