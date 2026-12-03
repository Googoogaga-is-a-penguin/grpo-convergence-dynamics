五处快照稳定，所有复核完成。下面是复审。

---

# r15 投稿前最后复核

## 0. 快照（本轮全程未变，我在 06:2x 与 07:0x 各算一次，逐位相同）

| 文件 | sha256 前 16 | mtime |
|---|---|---|
| `report.md` | `2cae3d1c9ce78106` | 06:17:57 |
| `proof/17-onehot.md` | `15c49458f2dc9fcb` | 06:17:38 |
| `experiments/r25_t3_cert.py` | `4ccf93abe44f6d68` | 06:10:11 |
| `experiments/r23_eq_pos.py` | `9d40348fcb4751fb` | 06:12:36 |
| `experiments/r17_dag.py` | `afa1aeb08c64b922` | 06:17:23 |

我的复算脚本在 `/tmp/opencode/r15_*.py`，**没有修改仓库任何文件**。

---

## 1. 裁决：**no-go，但只剩一条**

| 维度 | 判断 |
|---|---|
| r14 的 5 条 P0 + 9 条 P1 + 6 处 changelog | **全部真落实**（我逐条 grep 磁盘，见 §2.7） |
| 不动点自洽性 `eps1 <= s_max^2` | **成立**，余量 0.98% |
| $\inf\lvert\Phi\rvert\ge0.06430156$ 的 6000 盒证书 | **通过**（覆盖、端点、`isqrt` 方向、argmin 全对） |
| $M_\Theta$ 的区间证书 | 合法但**松 26%**（不是错，是浪费） |
| **$\dot{\mathcal L}\le0\qquad(\varepsilon\le\varepsilon_1)$** | **假的。** 我用两条互不依赖的路径证伪（§2.4）。17.8-I 的 LaSalle 步骤因此断裂 |
| 17.8-I 的**陈述** | **真**（数值全区间 + 1-D 结构），常数也对 |

r14 说"数学 go、稿件 no-go"，**这一轮反过来了**：稿件 go，数学剩一个洞。这个洞比 r14 那四条更难糊弄过去——它不是"没证到声称的地方"，是"证明里有一句可以用一行反例打掉的假命题"。

---

## 2. 逐条独立复算（全部是我自己的数）

### 2.1 不动点与自洽性 —— 断言成立，但 $M$ 松了 26%

我**不复用**他们的 $\Theta$。我从 $\dot\pi_c=\pi_c(\pi_c\Phi_c-\langle\pi^2,\Phi\rangle)$ 出发，用 $\dot y=(\dot\pi_1\pi_2-\pi_1\dot\pi_2)/(\pi_1+\pi_2)^2$ 直接算 $\dot y$，50 位精度：

- **恒等式 I0 逐位为真**：$\dot y$ vs $\varepsilon y(1-y)\Psi$ 在 20 组 $(\varepsilon,y)$ 上最大相对偏差 $7.3\times10^{-47}$（纯浮点噪声）。这条我顺手给出了纯代数证明：$\dot\pi_1\pi_2-\pi_1\dot\pi_2=\varepsilon^3y(1-y)\Psi$，三行。**比"sympy 核验"强。**
- $\Theta(0,y)=-\kappa_G\Phi$：$\varepsilon=10^{-24}$ 处差 $1.4\times10^{-26}$ ✓。
- 真 $\sup\lvert D\rvert$（$D=(\Theta-\Theta_0)/\varepsilon$，900×140 网格 + 局部细化）：

| 盒 | 我的稠密 $\sup\lvert D\rvert$ | argmax | 他们的区间界 |
|---|---|---|---|
| $s\le0.3$ | **0.102357** | $(0.3,\,0)$ | — |
| $s\le0.5611$ | **0.109424** | $(0.5611,\,0)$ | **0.137507** |
| $s\le0.626751$ | **0.112409** | $(0.626751,\,0)$ | — |

**他们的界比我紧算值高 25.7%。** 我定位到原因了：全部来自那一个 $y$-盒 $[0,0.005]$。在那里区间算术把 $A(1-y)$ 的 $s\in[0,0.5611]$ 与 $z\in[0.995,1]$ 独立求值，丢掉了 $s,z$ 的相关性，于是 $-\mu_2\sqrt{1-y}A(1-y)$ 从真区间 $[-0.1321,-0.1310]$ 被估成 $[-0.1321,-0.0993]$，把盒界推到 $-0.1375$。**松在 $s$ 维，不在 $y$ 维**——所以"无相消形式使盒是紧的"这句话对 $y$ 成立、对 $s$ 不成立。

**这是一个便宜的可观收益**（不是阻断项）：把 $s$ 分盒。

| $s$-盒数 | $M\le$ | 高出真值 | 对应 $\varepsilon_1$ |
|---|---|---|---|
| 1 | 0.137504 | +25.7% | 0.3117 |
| 4 | 0.123969 | +13.3% | 0.3459 |
| 16 | **0.114269** | **+4.4%** | **0.3751** ($\sqrt{\varepsilon_1}=0.6125$) |
| 32 | 0.112217 | +2.6% | 0.3820 |

16 个 $s$-盒的算力是现在的 16 倍，即 **40 秒**。$\varepsilon_1$ 从 0.3117 涨到 0.375（+20%），而且余量从 1% 变成 60%。

**自洽性断言本身**：$\varepsilon_1=0.311749$ vs $s_{\max}^2=0.3148526$，**余量 $0.00310$，即 0.98%**。成立（$M$ 是上界，方向安全），但这是个 1% 的数。注意脚本实际的 $s_{\max}$ 是 $0.56111730$（`Fr(0.560117).limit_denominator(1000)` 给的是 $191/341$ 而不是 $560/1000$，所以打印的 `0.5611` 是截断），正文写 $s_{\max}^2=0.3149$ 而盒只到 $0.3148526$——**四舍五入方向错了 5e-5**，无害但露馅。

两处**唯一不严格**的行（都给 1e-16 量级，被 1% 余量盖住，但既然叫"严格证书"就该改）：
- `M = Fr(Mv).limit_denominator(10**6)` —— 本次恰好**向上**舍（$+4.9\times10^{-14}$），但 `limit_denominator` **不保证向上**。改 `Fr(math.ceil(Mv*10**6), 10**6)` 一行。
- `KINF = float(KAP)*float(infl)` —— 把有理下界转成 float。保留 `Fraction` 即可。

### 2.2 $\inf\lvert\Phi\rvert\ge0.06430156$ 的证书 —— 全对

| 检查 | 结果 |
|---|---|
| $D\subset D'$？ | ✓ 被挖掉的带宽 $2\times0.099999999<0.2$ |
| 端点精确？ | ✓ 首盒从 $\mathrm{Fr}(0)$ 起，末盒到 $\mathrm{Fr}(1)$ 止 |
| 6000 盒覆盖？ | ✓（我重跑：6000 盒，$\ge0.0643015616$） |
| `isqrt` 方向？ | ✓ 我抽 3 个有理数独立验 $\mathrm{lo}^2\le q\le \mathrm{hi}^2$，相对误差 $-3\times10^{-27}$ |
| argmin 位置？ | ✓ 证书最劣盒 $[0.70908547,0.70918244]$ **包含** $y^\star+0.1=0.7090854666$ |
| 我的稠密值（$2\times200001$ 点） | $0.06433681567$ @ $y=0.709085466644$ ✓ |
| 端点值 | $\lvert\Phi(0)\rvert=0.3$，$\lvert\Phi(y^\star-0.1)\rvert=0.0648346$，$\lvert\Phi(y^\star+0.1)\rvert=0.0643368$，$\lvert\Phi(1)\rvert=0.2$ |

**方向正确**：证书 0.06430156 $<$ 真值 0.06433682，差的 0.06% 正是把 $\delta$ 缩了 $10^{-9}$ 的代价。argmin 确实在 $y^\star+0.1$。

**P0-4 的解析论证（新增的那条）我逐步验了，它是有效的**：$\Phi''=\frac{\mu_1}{4y^{3/2}}-\frac{\mu_2}{4(1-y)^{3/2}}$，唯一零点 $y_{\rm infl}=0.567169$ ✓（论文 0.5672 ✓）；$[0,0.5091]$ 上 $\Phi''>0$ ⟹ $\Phi'$ 严格增、$\Phi'(0^+)=-\infty$、$\Phi'(0.5091)=+0.6470$ ⟹ 恰一零点；该处 $\Phi<0$ 取**最小**，故 $\lvert\Phi\rvert$ 取**最大**，$\inf$ 在端点 ✓。$[0.7091,1]$ 上 $\Phi''<0$ ⟹ $\Phi'$ 严格减、$\Phi'(0.7091)=+0.6365$、$\Phi'(1^-)=-\infty$ ⟹ 恰一零点，$\Phi>0$ 取最大，$\inf$ 在端点 ✓。**这条比 r14 要求的还干净。**

### 2.3 cf 改写 —— **它不是"条件"，是 4 行有理化。P0-3 的诚实说得过头了**

prover 现在的写法是"定理严格性**条件于**这个代数恒等式"。我从定义手推了一遍，它**有闭式证明**，不需要任何数值证据：

1. $S=\sum_q\mu_q\sqrt{\pi_q/(1-\pi_q)}=\dfrac{\mu_0\sqrt{1-s^2}}{s}+sT$，$T=\mu_1\sqrt{\frac y{1-s^2y}}+\mu_2\sqrt{\frac{1-y}{1-s^2(1-y)}}$。
2. $\Theta=s[y\Phi_1-(1-y)\Phi_2]$，代入 $sS=\mu_0\sqrt{1-s^2}+s^2T$，得**闭式**
   $$\Theta=\kappa_G\Bigl[\mu_1\sqrt{\tfrac y{1-s^2y}}-\mu_2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}-(2y-1)\bigl(\mu_0\sqrt{1-s^2}+s^2T\bigr)\Bigr].$$
3. 两条有理化（**sympy 各自精确给 0**，我实测）：
   $\dfrac1{\sqrt{1-s^2z}}-1=\dfrac{s^2z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$，$\sqrt{1-s^2}-1=\dfrac{-s^2}{1+\sqrt{1-s^2}}$。
4. 逐项减 $\Theta_0$ 再除 $s^2$ ⟹ 就是 cf。

我数值上验到 $\lvert D_{\text{定义}}-\mathrm{cf}\rvert\le6.0\times10^{-47}$（50 位，400 点），且 `Theta_closed(0)+\kappa_G\Phi=0` 由 sympy 精确给 $0$。

**结论：cf 恒等式是初等的，写进正文四行即可。** 现在这段"条件于数值恒等式"是**自伤**——它把一条可证的代数恒等式卖成了一条假设，而它恰是全文头牌的严格性基础。审稿人看到"定理条件于一个未符号化的恒等式"会直接要求 major revision，成本远高于补四行推导。

### 2.4 ⚠️ **$\dot{\mathcal L}\le0$ 是假的** —— 本轮唯一的硬阻断

`proof/17` 第 508–510 行：

$$\frac{d\mathcal L}{d\tau}\le-\frac{y(1-y)}2\lvert\Phi\rvert\bigl[\kappa_G\lvert\Phi\rvert-\varepsilon M_\Theta\bigr]\le0\qquad(\varepsilon\le\varepsilon_1)$$

第二个 $\le0$ 是假的：括号 $\ge0$ 需要 $\lvert\Phi\rvert\ge\varepsilon M_\Theta/\kappa_G$，而 $\lvert\Phi\rvert\to0$ 于 $y^\star$。紧接着那句"故括号 $>\kappa_G(\lvert\Phi\rvert-\inf\lvert\Phi\rvert)\ge0$"把 $\lvert\Phi\rvert\ge\inf\lvert\Phi\rvert$ 用在了 $\lvert\Phi\rvert<\inf\lvert\Phi\rvert$ 的地方——**这正是 r13 打掉的那类无效推理，换了个位置复发**。

**证伪路径 A（完全不用 $\Theta$）**：直接算 $\frac{d\mathcal L}{d\tau}=\mathcal L'(y)\cdot\dot y/\sqrt\varepsilon$，$\dot y$ 取自原始 $\pi$-ODE：

| $\varepsilon$ | $\dot{\mathcal L}>0$ 的 $y$ 带 | 带宽 | $\max\dot{\mathcal L}$ |
|---|---|---|---|
| 0.01 | $[0.60933,0.60933]$ | $\approx0$ | $9.1\times10^{-10}$ |
| 0.03 | $[0.60933,0.61000]$ | 0.00067 | $9.9\times10^{-9}$ |
| 0.1 | $[0.60933,0.61267]$ | 0.00333 | $1.25\times10^{-7}$ |
| 0.2 | $[0.60933,0.61767]$ | 0.00833 | $5.99\times10^{-7}$ |
| **0.3117** | $[0.60933,0.62400]$ | **0.01467** | $1.82\times10^{-6}$ |

显式见证（审稿人一眼可验）：$\varepsilon=0.1,\ y=0.61$ 给 $\dot{\mathcal L}=+8.98\times10^{-8}$；$\varepsilon=0.3117,\ y=0.62$ 给 $+1.46\times10^{-6}$。同时 $\mathcal L(y^\star)=0.001645346721$ 而 $\mathcal L(0.61)=0.001645482181$——**$\mathcal L$ 被推离最小值**。

**证伪路径 B（解析）**：令 $u=y-y^\star$、$c=y^\star(1-y^\star)=0.2381$，则
$$\dot{\mathcal L}\approx\frac{c}{2}\Phi'\,u\bigl(\varepsilon D-\kappa_G\Phi' u\bigr)$$
是一条开口向下的抛物线，一根在 $u=0$、一根在 $u=\varepsilon D/(\kappa_G\Phi')$。于是**对每个 $\varepsilon>0$ 必然有一侧上坡带**，宽度 $\varepsilon\lvert D(y^\star)\rvert/(\kappa_G\Phi'(y^\star))$、峰高 $c\varepsilon^2D^2/(8\kappa_G)$。预测 vs 实测：

| $\varepsilon$ | 预测带宽 | 实测带宽 | 预测峰高 | 实测峰高 |
|---|---|---|---|---|
| 0.1 | 0.00386 | 0.00333–0.0039 | — | $1.25\times10^{-7}$ |
| 0.3117 | 0.01454 | 0.01467 | $1.75\times10^{-6}$ | $1.82\times10^{-6}$ |

三位吻合。**所以这不是数值意外，是结构性的：$\dot{\mathcal L}$ 的上坡峰是 $O(\varepsilon^2)$，对任何 $\varepsilon>0$ 都存在。** 一句"$\varepsilon\le\varepsilon_1$ 时 $\dot{\mathcal L}\le0$"在 $(0,1)$ 上不可能成立，LaSalle 步骤 (3) 没有 Lyapunov 函数可用。

同一句话还出现在：`r25_t3_cert.py` docstring 第 14 行（`=> dL/dtau <= 0 whenever eps <= eps_1`，而且上一行把 $\lvert\Phi\rvert$ 悄悄换成 $\inf\lvert\Phi\rvert$，错误步骤可见）、`report.md` 第 62 行摘要、第 1097 行 §10、第 1316 行 §8.34、`r17_dag.py` 的 `LaSalle + eps 单调`。**六处。**

**但定理本身是真的**，我验了：$\tau$-流 RK4 积分（$\tau=2000$），$\varepsilon_0\in\{0.01,0.05,0.15,0.25,0.3117\}$ × $y_0\in\{10^{-3},0.02,0.3,0.5,0.7,0.95,0.999\}$ 共 35 条，**全部收敛到同一个 $\hat y(\varepsilon)$**，且 $\Lambda(\hat y)>0$：

| $\varepsilon$ | $\hat y(\varepsilon)$ | $\lvert\hat y-y^\star\rvert$ | $\Lambda(\hat y)$ |
|---|---|---|---|
| 0.01 | 0.609444 | 0.00036 | 0.14086 |
| 0.1 | 0.612976 | 0.00389 | 0.14127 |
| 0.3117 | **0.624235** | 0.01515 | **0.14281** |

$\hat y$ 的偏移量 $0.01515$ 与上坡带宽度 $0.01467$ 一致——同一个 $O(\varepsilon)$ 量。

**修法（半天，材料全在论文里）**：

1. **$\varepsilon\downarrow0$ 不需要任何 $\omega$-极限论证。** $\mu=(\frac12,\frac3{10},\frac15)$ 满足 (H4)（$2^{1/4}(0.3^4+0.2^4)^{1/4}=0.37307<0.5$ ✓），故**推论 17.8-F 直接给** $\tilde\lambda\ge\lambda_0=0.063468$ 于整张闭图，即 $\Lambda\ge0.12694>0$ 处处。于是 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda\le-\Lambda_0\varepsilon^{3/2}$，$d\varepsilon^{-1/2}/dt\ge\Lambda_0/2$，**无条件**得 $\varepsilon\to0$ 且 $\varepsilon(t)\le4/(\Lambda_0^2t^2)=248/t^2$。这一步把原文的步骤 (4) 从"在 $y^\star$ 处"升级成"处处"，更简单也更强。
2. **$y\to y^\star$ 换成 $\int\lvert\Phi\rvert^2$ 论证**（四行）：$\varepsilon(\tau)\le\varepsilon_0e^{-\Lambda_0\tau}$，故 $\int_0^\infty\varepsilon\,d\tau<\infty$。由
   $\frac{d\mathcal L}{d\tau}=-\frac{\kappa_G}{2}y(1-y)\Phi^2+\frac{\varepsilon}{2}y(1-y)\Phi D$ 与 $\mathcal L\ge\mathcal L_{\min}$，得
   $\frac{\kappa_G}{2}\int_0^\infty y(1-y)\Phi^2d\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M\lVert\Phi\rVert_\infty}{2}\int_0^\infty\varepsilon\,d\tau<\infty$。
   $\lvert\dot y\rvert\le\frac14\max\lvert\Theta\rvert$ 一致有界，故 $\Phi(y(\tau))\to0$；$y=0,1$ 排斥（原文这一步是对的），故 $y\to y^\star$。
3. 速率：$\frac{d}{dt}\varepsilon^{-1/2}=\frac12\Lambda(y(t))\to\frac12\Lambda(y^\star)$ 照旧。

**关键点：修复用的是论文里已有的两块砖（推论 17.8-F + 同一个 $\mathcal L$ 恒等式），不需要新数学。** 代价是 17.8-I 的"叙事"要改：它不再是"LaSalle 一步收口、不用管"，而是"图上 $\mathcal L$ 单调 + (H4) 给 $\Lambda$ 一致正 ⟹ $\varepsilon$ 指数降 ⟹ $\int\lvert\Phi\rvert^2<\infty$"。**这句话比原来的更站得住，而且仍然不用 P–B、不用锥、不用管。**

### 2.5 17.8-I 的其余陈述

| 项 | 判断 |
|---|---|
| $\varepsilon<\varepsilon_1$ 严格不等号 | ✓ 且理由（argmin 处括号恰为零）正确 |
| 任意内点初值、不限锥 | ✓ 数值 35 条全过；结构上只要 (H4)⟹$\Lambda>0$ 处处就成立 |
| 速率 $4/(\Lambda^2t^2)$ | ✓ 推导对；且现在可给无条件版 $248/t^2$ |
| 陈述写"(H)" | **半个问题**：常数按 $\mu=(\frac12,\frac3{10},\frac15)$ 计算，(H) 只是配色。建议陈述写"$\mu=(\frac12,\frac3{10},\frac15)$（它满足更强的 (H4)）"，或写"(H4)" |
| 引理 17.8-I1 说 $M_\Theta$ 覆盖 $\varepsilon\le0.3149$ | 盒只到 $0.3148526$；差 5e-5，建议照实写 $0.3149$ 下取 $0.3148$ 或写 $s\le0.5611$ |

### 2.6 §8.19 主表 / `r23` §C / DAG —— 全过

- **§8.19**：无条件行计 **19**，我逐条数了代表串（11.3、13.5、13.9′、13.9″、13.19、13.24、13.16、13.17、13.20、13.22、13.23、17.8-A、17.8-C、**17.8-G**、13.26、17.8-B、17.8-D1、17.8-D、**17.8-I**）= **19 ✓**；同页正文"19 / 3 / 5" ✓；表内 3/5 亦符 ✓。骨架 1 已改"收敛到某个平衡点" ✓。
- **`r23_eq_pos.py` §C**：我用**自己的** Dinkelbach 迭代（子问题 $\sum\mu_by_b^{3/2}-t\sum y_b^2$ 在单纯形上**凹**，投影梯度必达全局）独立算：$K=10$ 得 **0.569697822**，argmax $(0.470397,0.0662\times8)$，支撑 9；$K=4$ 得 **0.456467776**，argmax $(0.634299,0.197793,0.167908)$，2-面 $0.432498/0.426102/0.134823$。**与论文、与 `.out` 逐位一致。** 直接代论文给的 argmax 点也得 0.569697822 / 0.456467776 ✓。
- **DAG**：104 标号、`acyclic: True`、uncond **42** + cond **5**、open **5** ✓；`定理 17.8-I` 节点在、tag U、边指向 17.8-A/17.8-C ✓；`推论 17.8-F` 为 cond ✓；`STATUS` 已无 0.104527 ✓。

### 2.7 6 + 9 处 changelog —— **15/15 落实**

| 项 | 磁盘证据 |
|---|---|
| 注 17.3a | ✓ `proof/17` line 73，内容正确（角点恒为平衡点；且正确说明它只服务 17.8-I 的边界排斥） |
| 摘要"阅读顺序" | ✓ `report` line 64 |
| §8.31 第 7 项标题 | ✓ 现为"7. §10 主张排序（`sage-a5` Q5）" |
| §8.19 加 17.8-G、19 项、"19/3/5" | ✓（见 §2.6） |
| `0.566030`→`0.569698` | ✓ 正文与 `.out` 均新值；`0.5660` 只在 `proof/17` line 469 作历史 |
| 题名"局部" | ✓ H1 与 §10 题名两处 |
| 重复标签 | ✓ `grep "C3\*\*\*\*"` = 0 |
| `r23` §C 投影梯度上升 | ✓ 且我的独立算法复现 |
| 归一化前诊断、相切检测、"exhaustive up to the grid" | ✓ `.out` line 4：`6.66e-16 / 6.66e-16 / tangency roots = 0`；docstring line 51 |

**残留两处（都不阻断）**：
- `注 17.8-E2` 仍写"(H4) 是紧到'刚好抓住该反例'的条件"（加了引号但没改实质），而 `注 17.8-E3` 同页写着"应改成**离真阈值 10.7%**"。**r14 checklist 第 7 条这一小项只做了一半**，两处自相矛盾。
- `r25_t3_cert.py` docstring 第 1 行仍写 `eps = s^2 in [0, 0.3136]`（旧盒），与现在的 $0.3149$ 不符。

---

## 3. 仅剩阻断项（就一条）

| # | 阻断项 | 半天内可完成？ |
|---|---|---|
| **B1** | **17.8-I 证明的步骤 (2)(3)：$\dot{\mathcal L}\le0$ 在 $y^\star$ 邻域为假**（$O(\varepsilon)$ 宽上坡带，$\varepsilon=0.3117$ 时宽 0.0147、峰 $1.8\times10^{-6}$），故无 LaSalle 可用的 Lyapunov 函数。定理为真，须改用「(H4)⟹$\Lambda\ge0.1269$ 于整张图 ⟹ $\varepsilon\le\varepsilon_0e^{-\Lambda_0\tau}$ ⟹ $\int\lvert\Phi\rvert^2<\infty$ ⟹ $y\to y^\star$」，并同步改摘要/§10/§8.34/§8.35/DAG/docstring 六处措辞 | **是**（≈4 小时：半页证明 + 一处 $\lambda_0$ 引用 + 六处措辞） |
| **B2**（我判为阻断，但它其实是**减法**） | 17.8-I 现在**自称"条件于 cf 恒等式"**。该恒等式有 4 行初等证明（§2.3）。不补 = 把头牌卖成条件定理；补 = 删掉整段免责 | **是**（≈30 分钟） |

除此之外**没有第二类问题**：r14 的 5 条 P0、9 条 P1、6 处 changelog、DAG 全数落实，且我逐条独立复算过数。

---

## 4. 问题 2：17.8-I 的"诚实代价"，以及值不值得做 cf-free 证书

**先纠正前提：cf 改写根本不是"代价"。** prover 自己诊断对了（"根式分支表示不同，`simplify` 返回非零残式"），但把结论下反了——**sympy 不能封闭 ≠ 不能封闭**。两条有理化恒等式 sympy 各自精确给 $0$；第三步 $\Theta$ 的闭式也是三行代数（$\pi_0=1-s^2$ 提出 $1/s$，$sS=\mu_0\sqrt{1-s^2}+s^2T$）。我已经把整条链写完（§2.3）。

**审稿人会怎么打？** 照现在的写法打得很重，而且打得对：

> "The authors state that Lemma I1 is conditional on an unproven algebraic identity, verified numerically at 500 points to $1.2\times10^{-10}$. A numerical check at $10^{-10}$ on a compact box is not a proof; and a theorem whose central constant rests on it is conditional. Either prove the identity or state the theorem conditionally."

这条一旦出现，**整条 17.8-I 从"无条件全局定理"降级为"条件定理"**，而那正是它作为提档核心的全部价值。所以这不是"审稿人可能会问"，是"必然会被问，而且问了没法答"。

**便宜的补法，按性价比排序**：

1. **（首选，30 分钟）把 4 行推导写进正文**，把"严格性说明"整段删掉。这比我下面两条都便宜，而且彻底。具体就是 §2.3 的 4 步，可以在 `proof/17` 里作为一个两行的"引理 17.8-I0′（$\Theta$ 的闭式）"呈现，然后说"cf 由两次有理化得到"。
2. **（它提的 cf-free 路线）值不值得做？不值得。** 对 $D$ 直接做区间、$s\ge s_0$ 分盒、$s<s_0$ 用 $\partial\Theta/\partial(s^2)$ 的均值界——这条能work，但要重新搭一台区间机器，而且**它解决的是一个不存在的问题**（恒等式是可证的）。花了钱买不到新东西。
   - 如果非要做，**最便宜的正确版本**是我在 §2.1 发现的那个：**不用换证书，只把现有 cf 证书的 $s$ 分 16 盒**，$M$ 从 0.137507 降到 0.114269（+4.4%），$\varepsilon_1$ 从 0.3117 涨到 0.3751，余量从 1% 涨到 60%。**40 秒算力，不改一行数学。** 这一步同时顺手把"盒是紧的"这句话变成真的。

**一句话：cf 那段现在是全文性价比最差的一段——它把一个 30 分钟的推导写成了 30 页的负担。**

---

## 5. 问题 3：一句最终定位 + 再上一档缺的那条定理

**定位：够 TMLR 的 accept-after-minor-revision（前提：修完 B1）。AISTATS 可以投但不划算**（它是纯 ODE 相图，没有实验面，AISTATS 的审稿习惯会要 empirical 支撑或更一般的模型）。**COLT 不够。**

r14 说 COLT 不够的理由是"$\lvert A\rvert=3$ 的可积性是结构红利"。**这一轮我把这个诊断修正得更准了**，因为我现在知道真正卡在哪：

> **（T3-高维）** 设 (H)、$\lvert A\rvert\ge4$。则存在与 $\lvert A\rvert$ 无关的 $\varepsilon_1>0$，使 $\{\varepsilon\le\varepsilon_1\}$ 整片落在 $e_a$ 的原流盆地内，且 $1-\pi_a\sim4/(\Lambda^2t^2)$。

**它卡在哪，现在可以说得非常精确——不是 r14 说的"找不到 $y(1-y)$ 的高维类比"，而是两件更具体的事：**

1. **$\mathcal L$ 失效的地方是一个 $O(\varepsilon)$ 厚的壳，不是角点。** 我这轮量出来了：$\dot{\mathcal L}$ 的上坡带在 $y^\star$ 两侧各宽 $\varepsilon\lvert D\rvert/(\kappa_G\Phi')$、峰高 $O(\varepsilon^2)$。角点那边 $y(1-y)$ 约掉之后是干净的（$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$ 都是常数级）。**所以真正的障碍在管（shell），不在角。**
2. **1 维里"壳"可以用无环一句消掉；$\lvert A\rvert\ge4$ 没有无环。** $K=3$ 时图表是 1 维，$\hat y(\varepsilon)$ 是唯一内点平衡点，任何有界轨道必收敛——壳里长不出周期轨。$K\ge4$ 时图表是 $(K-2)$ 维，壳是一张闭合曲面，**小振幅极限环恰好住在那里**（而且 $K=10$ 的 $\tilde\lambda<0$ 点就在 $\mathrm{supp}=9$ 的内部，说明壳的结构已经非线性化了）。所以要 $K\ge4$，必须给壳一个**真正的高维论证**：双曲性 $+$ 中心流形/跟踪，或者 Conley 指标。**这正是 (T3) 那张表里的 (T1)$+$(T3)，一个字都省不掉。**

所以"再上一档缺的那条定理"= **(T3-高维)，且它的技术核心是"给 $\lvert\Phi\rvert\lesssim\varepsilon M/\kappa_G$ 的壳一个 $\lvert A\rvert$-一致的吸引论证"，不是"找高维的 $y(1-y)$"**。这条做出来，题名才配去掉"局部"两个字；在 $\lvert A\rvert=3$ 上做到整片，是红利，不是机制。

---

## 6. Checklist

### 投稿前必须做（2 条，都 ≤ 半天）

1. **B1：重写 17.8-I 的步骤 (2)(3)**。删掉 $\dot{\mathcal L}\le0$ 的假命题；换上：(H4)$\Rightarrow$推论 17.8-F$\Rightarrow$$\tilde\lambda\ge\lambda_0=0.063468$$\Rightarrow$$\Lambda\ge0.12694>0$ 于闭图 $\Rightarrow$$\varepsilon\le\varepsilon_0e^{-\Lambda_0\tau}$ $\Rightarrow$$\int_0^\infty y(1-y)\Phi^2d\tau<\infty$$\Rightarrow$$y\to y^\star$。同步改：`report` 第 62 行（摘要）、第 1097 行（§10）、第 1115 行（"$\varepsilon>\varepsilon_1$ 处 $\dot{\mathcal L}$ 可变号"这句现在误导）、第 1316 行（§8.34-4）、§8.35 加一行自纠、`r25_t3_cert.py` docstring、`r17_dag.py` 的 `LaSalle + eps 单调`。
2. **B2：把 cf 的 4 行推导写进 `proof/17`，删掉整段"严格性说明"**。顺手把 `report` §8.34 第 3 行、§8.35 P0-3 的"条件于它"改掉。

### 同一趟里做（30 分钟，白赚）

3. **`r25` 的 $s$ 分 16 盒**：$M:0.137507\to0.114269$，$\varepsilon_1:0.3117\to0.3751$，自洽余量 $1\%\to60\%$。同时把 `limit_denominator` 换成 `ceil`、`KINF` 保留 `Fraction`。
4. **17.8-I 的陈述**：把"(H)"改成"$\mu=(\frac12,\frac3{10},\frac15)$（满足更强的 (H4)）"；把"$M_\Theta$ 覆盖 $\varepsilon\le0.3149$"改成实际盒 $s\le0.5611$（$\varepsilon\le0.3148$）。
5. **`注 17.8-E2`** 的"紧到刚好抓住该反例"直接改成"离真阈值 $10.7\%$"（r14 第 7 条残留）。
6. **`r25` docstring** 的 `[0, 0.3136]` 改掉。

### 可以在 revision 做

- `§17.8.6` 标题与引言里"据此把 17.8-G 的边界排斥补全"的 stale 句（17.8-G 已不吃 (H4)）。
- `proof/17` line 456 附近 `Φ'(y^\star)=0.648` 与 line 505 的 `Φ'(y^\star-\frac1{10})=0.648` 是巧合相等，加一句区分免得读者以为是复制粘贴错误（真值：$\Phi'(y^\star)=0.64786$、$\Phi'(y^\star-0.1)=0.64705$）。
- 摘要第 62 行末"这是全文唯一'对任意初值、无锥无管'的原流全局结论"——修好 B1 后仍然成立，但**把"LaSalle 一步收口"换成"$\Lambda$ 一致正 $\Rightarrow$ $\varepsilon$ 指数降 $\Rightarrow$ $\int\lvert\Phi\rvert^2<\infty$"**，因为这轮之后它才是真的。

---

**一句话总结**：稿件侧 15/15 全落实、DAG 与三个脚本我逐位复现、$\inf\lvert\Phi\rvert$ 与 $M_\Theta$ 的证书都合法；但 17.8-I 里"$\dot{\mathcal L}\le0$"是假命题（$O(\varepsilon)$ 上坡带，两条独立路径证伪，峰高 $O(\varepsilon^2)$），LaSalle 断裂——定理真、常数对、修法短且材料全在论文里，**半天可收口**；而它自报的那个"cf 条件性"是假警报，四行有理化即可删除，**建议一并做掉**。
