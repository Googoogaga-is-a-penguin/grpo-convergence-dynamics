# r16 复核（第 16 轮）：$\dot{\mathcal L}\le0$ 已真修好；但 prover 的两条"修正"本身有错，且把一条假等式写进了摘要

## 0. 快照（本轮只读，未改任何文件）

| 文件 | sha256 前 16 | mtime |
|---|---|---|
| `report.md` | `24e1c6afc190c473` | 07:16:50 |
| `proof/17-onehot.md` | `73071f4d3d275561` | 07:16:43 |
| `experiments/r25_t3_cert.py` | `929133aed4a2ce77` | 07:11:32 |
| `experiments/r17_dag.py` | `e32e2c2eb50dea28` | 07:12:28 |

仓库这一层是 untracked（`git status` 显示 `?? ./`），所以用哈希而非 commit 绑定快照。`r25_t3_cert.py` exit 0、`r17_dag.py` exit 0。我的复算脚本在 `/tmp/opencode/r16_*.py`。

---

## 1. 裁决

| 项 | 判断 |
|---|---|
| **r15 的硬错（$\dot{\mathcal L}\le0$）是否真修好** | **是。** §17.8.7 的 $\le0$ 链与 LaSalle 段已删，换成四步积分论证，且四步**真闭合**（§2.7） |
| **prover 的修正 #1（$\tau$-时间衰减是 $\varepsilon^2$、$\int\varepsilon$ 发散、必须 Young）** | **错。** 真恒等式是 $\dfrac{d\varepsilon}{d\tau}=-\varepsilon g$，$\tau$-时间**指数**衰减，$\int\varepsilon\,d\tau\le\varepsilon_0/g_0<\infty$（§2.1，符号化 + 数值 + 论文内部三行互证） |
| **prover 的修正 #2（"$\Lambda\ge\Lambda_0$ 处处"逐点是假的）** | **措辞错、担心对。** $\Lambda$ 在图上的真下确界是 $0.138802$（我算），所以"$\Lambda\ge0.12694$ 处处"**是真的**且松 8.6%；$g(0.5,0.6)=0.1073$ 是 $\varepsilon=0.25$ 处的 $g$，不是 $\Lambda$。但 r15 把它当 $\varepsilon>0$ 的速率用是**真的不严谨**——那一步必须换成"$g\ge g_0$ 于盒内"（§2.2） |
| prover 的 #3（新常数） | **全部复现**：$M_\Theta\le0.117525$、$s_{\max}=0.605251$、$\varepsilon_1=0.364751$、余量 $0.431\%$、$4/\Lambda^2=201.706$（§2.3–2.4） |
| prover 的 #4（cf 符号化） | **恒等式真**（60 位下 $|{\rm cf}-D|\le1.0\times10^{-57}$），两条有理化 sympy 精确 $0$；但"直接化简"那一步仍未写出，且**论文引错了自己脚本的输出**（§2.6） |
| prover 的 #5（六处假句已删） | **六处主位点全删 ✓，但留下 5 处陈旧句**，其中两处是**假命题**（§2.8） |
| 新论证的正确性 | **成立**，唯一非严格输入是 $g_0$（网格下确界，未证书），论文已诚实标注 |
| **go / no-go** | **no-go（就当前快照）**——不是数学洞，是**摘要里有一条假等式**+**changelog 里两条假陈述（含一条用错误理由驳回审稿的正确修法）**。4 条文本修完（≤1 小时）即 go（§4） |

一句话：**r15 打掉的洞填上了；这一轮新挖的洞是一个 $\varepsilon$ 的指数，深浅一小时，但位置在摘要。**

---

## 2. 逐条独立复算（都是我自己的数）

### 2.1 τ-时间的指数：$-\varepsilon g$，不是 $-\varepsilon^2 g$ —— 这是本轮的决定性发现

我不复用他们的表达式。从 $\dot\pi_c=\pi_c(\pi_c\Phi_c-\langle\pi^2,\Phi\rangle)$、$\pi=(1-s^2,s^2y,s^2(1-y))$ 重建，sympy 给：

| 恒等式 | 残差 |
|---|---|
| $\dot y_t-\varepsilon y(1-y)\Psi$ | **0**（精确） |
| $\dot y_\tau-y(1-y)\Theta$（$\tau$-时间，$d\tau=\sqrt\varepsilon\,dt$） | **0** |
| $\dfrac{d\varepsilon}{d\tau}+\varepsilon\,g$，其中 $g:=-\dot\varepsilon_t/\varepsilon^{3/2}$ | **0** |
| $\dfrac{d\varepsilon}{d\tau}+\varepsilon^2 g$ | $\ne0$，差恰为因子 $\varepsilon$ |
| $\mathcal L'-\Phi/2$、$\dfrac{d\mathcal L}{d\tau}-\frac12y(1-y)\Phi\Theta$ | **0, 0** |
| $\Theta(0,y)+\kappa_G\Phi(y)$ | **0** |

数值点验（$s=0.6,y=0.3$）：$\dot\varepsilon_t=-2.635086\times10^{-2}$，$g=0.121995$；$d\varepsilon/d\tau=-4.391811\times10^{-2}$，而 $-\varepsilon g=-0.36\times0.121995=-4.3918\times10^{-2}$ ✓，$-\varepsilon^2g=-1.58\times10^{-2}$ ✗（差 2.8 倍，$\varepsilon$ 越小差越大）。

**论文内部就能定案（三行互证）：**
- 式 (I0)：$\frac{d\mathcal L}{d\tau}=\frac{\dot{\mathcal L}}{\sqrt\varepsilon}$ ⟹ $d\tau=\sqrt\varepsilon\,dt$；
- 第 513 行：$\dot y_\tau=y(1-y)\Theta$（我用 sympy 验了，是**对的**）；
- 第 522 行：$\dot\varepsilon_t=-\varepsilon^{3/2}g$。
三者联立只能得 $d\varepsilon/d\tau=-\varepsilon^{3/2}g/\sqrt\varepsilon=\boldsymbol{-\varepsilon g}$。**第 515 行的 $-\varepsilon^2g$ 与同一证明的第 522 行矛盾。**

**为什么 "$-\varepsilon^2g$" 会推出 $1/\tau$**：$\dot\varepsilon=-\varepsilon^2g$ ⟹ $\varepsilon(\tau)\le\varepsilon_0/(1+g_0\varepsilon_0\tau)$，于是 $\int_0^\infty\frac{\varepsilon_0\,d\tau}{1+g_0\varepsilon_0\tau}=\frac1{g_0}\ln(1+g_0\varepsilon_0\tau)\big|_0^\infty=\infty$ —— **在你给的 ansatz 下 $\int\varepsilon$ 确实发散**，你的推理本身自洽；**错的是 ansatz**。

真律的后果（我从 $0.36$ 起 RK4 积分 τ-系统，float 精度只在 $\varepsilon\ll10^{-4}$ 失效，已验证）：
$\varepsilon:0.36\to0.1136(\tau{=}10)\to0.0543(\tau{=}20)$，$\ln\varepsilon$ 对 $\tau$ 斜率 $-0.13\sim-0.095$ —— **指数衰减**，不是 $1/\tau$。于是 $\int_0^\infty\varepsilon\,d\tau\le\varepsilon_0/g_0<5$：**r15 的 $\int\varepsilon<\infty$ 是对的**。

**它有没有毁掉证明？没有。** 因为
$$-\varepsilon g\;\le\;-g_0\varepsilon\;\le\;-g_0\varepsilon^2\qquad(\varepsilon\le1),$$
所以论文写下的**不等式** $d\varepsilon/d\tau\le-g_0\varepsilon^2$ 仍真，$\varepsilon\le\varepsilon_0/(1+g_0\varepsilon_0\tau)$ 与 $\int\varepsilon^2\le\varepsilon_0/g_0$ 也都真。**结论不受影响，只有三处展示的等式是假的。**

**一行修法（建议照抄）**：把 $-\varepsilon^2g$ 改成 $-\varepsilon g$，得 $\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau}$、$\int_0^\infty\varepsilon\,d\tau\le\varepsilon_0/g_0$；第二步的 Young 项 $C\varepsilon^2$ 照样可积（甚至可以直接丢掉 Young，用 $\int\varepsilon|\Phi|\le\|\Phi\|_\infty\varepsilon_0/g_0$，正是 r15 的写法）。**修完这一行，论文比现在更强，而且不再需要"$\int\varepsilon$ 发散"这句自我辩护。**

### 2.2 "$\Lambda\ge\Lambda_0$ 逐点"到底谁错

我独立算了三个量（mpmath 40 位）：

| 量 | 我的值 | 备注 |
|---|---|---|
| $\inf_{y}g(0,y)$ | $0.1407316$ @ $y=0.5970$ | $g(0,\cdot)$ 的下确界 |
| $\inf_{y}\Lambda(y)=\inf 2\tilde\lambda(y)$ | $\mathbf{0.1388015}$ @ $y=0.5720$ | $\Lambda=3\kappa_G\tilde\lambda=2\tilde\lambda$ |
| $\Lambda(y^\star)=g(0,y^\star)$ | $0.1408219$ | 两者逐位相等（12 位） |
| $g(0.5,0.6)$ | $\mathbf{0.1073390}$ | prover 说 0.1073 ✓ |
| $g(0.6053,0.6)$ | $0.0908578$ | $g$ 沿 $s$ **确实下降** ✓ |

裁决：
1. **"$\Lambda\ge\Lambda_0=0.12694$ 于整张闭图上处处"是真的**（真下确界 $0.138802$，$\Lambda_0$ 是 (H4) 给的合法但松 8.6% 的界）——**这一条 r15 没说错**。
2. **$g(0.5,0.6)=0.1073<0.12694$ 是真的，但与 $\Lambda$ 无关**：$g$ 是 $(\varepsilon,y)$ 盒上的函数，$\Lambda$ 只在图上（$\varepsilon=0$）有定义。用它反驳"$\Lambda\ge\Lambda_0$ 处处"是**换了对象**。
3. **但 r15 的用法确实有洞**：r15 写的 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda\le-\Lambda_0\varepsilon^{3/2}$ 在 $\varepsilon>0$ 处**把图上函数 $\Lambda$ 当成了速率**。正解必须插入盒内的 $g\ge g_0$（这就是现在论文做的，也是 prover 那一步的正当内核）。所以：**prover 的"症状"判断错、"病"判断对。** 我的 r15 修法：方向正确，某一步不严谨，需要补 $g_0$，但**不需要**把 $\int\varepsilon$ 换成 $\int\varepsilon^2$。

### 2.3 $M_\Theta=0.117526$ —— 证书合法，且 16 个 $s$-盒确实分对了

- **我重跑他们的 16 盒 × 200 盒**（用他们的 `iv_expr`，只读调用）：$M\le\mathbf{0.117525}$，argmax 在 $s$-盒 $[0.5674,0.6053]$、$y$-盒 $[0,0.005]$ —— 与脚本逐位一致。
- **我的稠密真值**（cf 的闭式，$121\times2401$ 网格 + 边界加密，mpmath 40 位）：$\sup|cf|=\mathbf{0.1113587}$，位于 $(s=s_{\max},y\to0^+)$；在 $y=0.5611$ 处我给 $0.1094243$，与 r15 的 $0.109424$ 逐位相同（互相校验 ✓）。
- **盒子加密收敛梯子**（我自己跑的）：1 盒 $0.145854$（+31.0%）→ $16\times200$ $0.117525$（**+5.5%**）→ $32\times400$ $0.114571$（+2.9%）→ $64\times800$ $0.112999$（+1.5%）。**单调向下收敛到 0.11136，所以 0.117526 是真上界**（$0.1175\ge$ 真值 ✓）。
- $s$-盒覆盖：`s0=SMq*i/16, s1=SMq*(i+1)/16, i=0..15`，首尾相接覆盖 $[0,0.605251]$ ✓；$y$-盒 `[j/200,(j+1)/200]` 覆盖 $[0,1]$ ✓（含 $y=0,1$ 端点，cf 在端点有限）。**分对了。**

### 2.4 不动点与常数

| 量 | 我的复算 | 论文 |
|---|---|---|
| 最终盒 $s_{\max}$ | $0.605251$（$s_{\max}^2=0.3663288$） | $0.6053$（$\varepsilon\le0.36633$）✓ |
| $\kappa_G\inf|\Phi|$ | $0.0428931$（$\inf|\Phi|=0.0643397$，$\kappa_G=2/3$） | $0.042868$（证书值 $0.06430156$）✓ |
| $\varepsilon_1$ | $0.364751$（脚本值）；用真 $\inf|\Phi|$ 则 $0.364967$ | $0.3648$ ✓ |
| 自洽余量 | $1-0.364751/0.3663288=\mathbf{0.431\%}$ | "0.4%" ✓ |
| $\Lambda(y^\star)$ | $0.1408219$ | $0.140822$ ✓ |
| $4/\Lambda^2$ | $201.706$ | $201.7$ ✓ |
| $\Phi$ 零点 | 唯一变号 $0.60909$；$\Phi(0)=-0.3,\Phi(1)=0.2,\Phi(y^\star)=-1.7\times10^{-17}$ | ✓ |

**余量 0.431% 是真的，方向也安全**（$M$ 是上界，$\varepsilon_1$ 是下调过的）。

**但要说一句结构性的**：$\inf|\Phi|$ 在**新证明里一次都没用到**（我 grep 全文，只有定理陈述第 505 行出现）。新证明真正需要的只是 $\varepsilon_0<s_{\max}^2=0.3663288$。也就是说：
- 定理其实可以写成 $\varepsilon_1=0.3663$（**更大**），余量从 0.43% 变成 0；
- 那个 6000 盒的 $\inf|\Phi|$ 证书现在是**装饰**，0.43% 的自洽余量也是**自找的**。

这不是错（结论为真且更弱），但它是"补丁没整合"的显眼证据，审稿人一定会问"$\inf|\Phi|$ 用在哪"。

### 2.5 Young 吸收 —— 我要撤回一个怀疑：常数是对的

我一开始算出应该 $\frac{M^2}{4\kappa_G}$、怀疑论文差 4 倍。逐点验算后**论文对**：把 $\Phi\ge0$、$c=y(1-y)$，要证的
$$\tfrac{\varepsilon}{2}cM\Phi\le\tfrac{\kappa_G}{4}c\Phi^2+\tfrac{M^2}{16\kappa_G}\varepsilon^2$$
对 $\Phi$ 取极大，极大值 $=\frac{\varepsilon^2M^2}{4\kappa_G}\bigl(c-\frac14\bigr)\le0$ —— **关键正是 $c\le\frac14$，恰好在 $y=\frac12$ 取等**。数值扫（$c\in\{.01,.1,.25\}$、$\Phi\in[0,1]$、$\varepsilon\in\{.01,...,.365\}$）：$\sup(\text{LHS}-\text{RHS})=-9.8\times10^{-15}$（数值零）。**$\frac{M^2}{16\kappa_G}$ 精确、且紧。**
唯一小瑕疵：括号里写"取 $\eta=\frac{\kappa_G}4$"应为 $\eta=\frac{\kappa_G}2$（要吸收 $\frac{\kappa_G}4$ 那一半，$\eta/2=\kappa_G/4$）。不影响结论。

### 2.6 cf 符号化 —— 恒等式真，但"直接化简"仍没写出来，且引错了脚本输出

- 两条有理化：sympy 残差 **$0,0,0$**（含 $A(1-y)$ 那条）✓。
- 闭式 vs 定义：我在 60 位、30 个点上给 $\max|\text{cf}-D|=\mathbf{9.99\times10^{-58}}$；脚本自打 $1.67\times10^{-51}$（闭式）/ $2.78\times10^{-47}$（cf）。**恒等式成立。**
- **但**：`sp.simplify(Θ-闭式)` 仍非 $0$（我实测，和他们 r14 的描述一致）；论文写"直接化简"却**没有给出中间两行**（$s\Phi_1,s\Phi_2$ 的显式形式，两行就够）。所以严格说：cf 现在**不再"条件于一个数值恒等式"**（有理化是精确的），但"闭式"这一步仍是"断言 + 50 位数值核对"。这比 r14/r15 时好得多，**不阻断**，但把 $s\Phi_1,s\Phi_2$ 印出来 30 分钟就能彻底关门。
- **引错自己的输出**：`proof/17` 第 498 行写"$2.7\times10^{-51}$"，脚本自打 **$1.67\times10^{-51}$**；报告第 1365 行写"cf 与 $(\Theta-\Theta_0)/s^2$ 偏差 $\mathbf{0.0}$"，脚本自打 **$2.78\times10^{-47}$**。审稿人跑一次脚本就会发现对不上——小，但属于"可自证性"问题。

### 2.7 四步是否闭合 —— 闭合（除 $g_0$）

我逐步验：

1. **$\varepsilon\to0$**：$d\varepsilon/d\tau=-\varepsilon g\le-g_0\varepsilon^2$，$\varepsilon\le\varepsilon_0/(1+g_0\varepsilon_0\tau)$，$\int\varepsilon^2\le\varepsilon_0/g_0$ ✓（真律更强：指数）。
2. **$\int y(1-y)\Phi^2<\infty$**：$\mathcal L$ 在 $[0,1]$ 上有下界 ✓；Young 常数 ✓（§2.5）；$|D|\le M_\Theta$ 只在盒内需要，而盒正向不变（$\varepsilon$ 单调降，$\varepsilon_0<\varepsilon_1<s_{\max}^2$）✓ —— **bootstrap 合法，不循环**。
3. **$y\to y^\star$**：$|\dot y_\tau|\le\frac14\max|\Theta|$ 有限 ✓；$y(1-y)\Phi^2$ 一致连续 + 可积 ⟹ $\to0$ ✓；$y=0,1$ 排斥需 $\Theta(\varepsilon,0)>0$：$0.2-M_\Theta\varepsilon_1=0.2-0.0429=0.157>0$ ✓，$\Theta(\varepsilon,1)\le-0.1333+0.0429=-0.090<0$ ✓；$\Phi$ 在 $(0,1)$ 唯一零点 $y^\star$（我扫 $10^5$ 点，唯一变号 $0.60909$）✓。
4. **速率**：$\frac{d}{dt}\varepsilon^{-1/2}=\frac12g\to\frac12g(0,y^\star)=\frac12\Lambda(y^\star)$ ✓；$g(0,y^\star)=\Lambda(y^\star)$ 我验到 12 位 ✓；$4/\Lambda^2=201.706$ ✓。

**唯一非严格输入**：$g\ge g_0$。这个值的真下确界是 $\mathbf{0.09070583}$（我独立的 $61\times181$ 网格 + 局部加密，@ $(s=0.605251,y=0.6235)$，与脚本的 $0.090706$ 逐位一致），$g_0=0.085$ 留 $6.7\%$。**但它是网格值，且下确界落在盒的角上**——"网格最小值"不等于"下界"，正因为极值在边界，必须有区间/单调性论证。这条要补（约 1 小时：$g$ 的结构与 cf 同类，`iv_expr` 已在仓库里）。

### 2.8 六处删除 + 五处陈旧句

**六处主位点：全删 ✓**（`r25` docstring、摘要把"$\dot{\mathcal L}\le0$"标成假、§10 主张 1、§8.34 行 4 改"第三十五轮修正"、`r17_dag.py` 的 STATUS 改"积分论证"、`proof/17` §17.8.7 整段重写）。`grep "dL/dtau <=0"` 在 17.8.7 内为 0 ✓。

**但留下 5 处陈旧句，其中两处是假命题：**

| 位置 | 现在写的 | 问题 |
|---|---|---|
| `report.md` §8.35 **P0-1**（1337 行） | "$s_{\max}=0.5611$（$\varepsilon\le0.3149$）… 断言 `eps1<=s_max^2`（$\mathbf{0.3648\le0.3149}$ ✓）" | **假不等式还打了 ✓**。现在的真值是 $0.364751\le0.366329$。这一行是上一轮的旧数，未随 §8.36 更新 |
| `report.md` §8.35 **P0-3**（1339 行） | "cf 恒等…是 $500$ 点数值吻合 $1.2\times10^{-10}$，**严格性条件于它**" | 与 §8.36 第 5 项（"已删除条件性"）**直接矛盾** |
| `report.md` §8.35 收尾（1353 行） | "它**唯一未符号化的地方是 cf 改写**（数值 $1.2\times10^{-10}$），已在定理前显式声明" | 声明已被删，此句现在描述的不是论文 |
| `report.md` §8.34 行 3（1317 行） | "$s\in[0,\frac3{10}]$：$\sup M_\Theta\le0.117526$（旧采样 $0.08657$）"；"sympy 无法封闭…故用数值核验" | **盒与常数不匹配**（$s\le0.3$ 的界是 $0.103564$，$0.117526$ 是 $s\le0.6053$ 的）；且仍说 cf 只能数值 |
| `proof/17` **注 17.3a**（73 行） | "17.8-I 的证明**在闭图上用 LaSalle** 时…" | 新证明**不用 LaSalle**；这条注释的存在理由已消失 |
| `proof/17` 注 17.8-E2（463 行） | "(H4) 是紧到'刚好抓住该反例'的条件" | 同页注 E3 自己写"应改成离真阈值 $10.7\%$"（r15 第 7 条残留，仍未改） |

---

## 3. 四个问题的回答

### 3.1 go / no-go（TMLR）

**当前快照：no-go。** 但**没有数学洞**，只剩阻断项 3 条（全部文本级，≤1 小时）：

| # | 阻断项 | 成本 |
|---|---|---|
| **N1** | **摘要（62 行）+ §10（1097 行）+ §17.8.7（515 行）+ §8.36（1362 行）的 $\dot\varepsilon_\tau=-\varepsilon^2g$ 是假等式**（真为 $-\varepsilon g$）；§8.36 还据此断言"$\int\varepsilon\,d\tau$ **发散**——审稿的这一步不成立"，**用错误理由驳回了一条正确的审稿意见** | 10 分钟（改成 $-\varepsilon g$，并把"发散/不成立"整句删掉；顺手可去掉 Young） |
| **N2** | §8.35 的 P0-1 / P0-3 / 收尾句 + §8.34 行 3 与新文本冲突，其中 "$0.3648\le0.3149$ ✓" 是**假不等式** | 30 分钟 |
| **N3** | 注 17.3a 仍说 17.8-I 用 LaSalle（假）；注 17.8-E2 与 E3 自相矛盾 | 10 分钟 |

做完 N1–N3：**go（minor revision 级）**。§8.36 第 4 项的措辞（"$\Lambda\ge\Lambda_0$ 逐点是假的"）也要改，理由见 §2.2——它不是假的，是"$\Lambda$ 不该在 $\varepsilon>0$ 处被当速率用"。

**建议同期做（非阻断，但性价比极高）**：
- **给 $g_0$ 上区间证书**（现在唯一的非严格常数；下确界在盒角，网格值不能当界）。做完这一条，`r17_dag.py` 把 17.8-I 标 `U` 才和 13.9″（凭引理 13.24 的区间证书标 U）同一标准；否则应标 `C: g≥0.085 on box (grid-verified)`。现在这个 `U` 是**超出证据的**。
- **删掉 $\inf|\Phi|$ 或说明它的用处**，把 $\varepsilon_1$ 改成 $s_{\max}^2=0.3663$ —— 0.43% 的悬边一起消失。
- 印出 $s\Phi_1,s\Phi_2$ 两行，cf 彻底变成"精确推导"。

### 3.2 上一轮我的修法是否也错

| 我的 step | 裁决 |
|---|---|
| $\tau$-衰减是 $\varepsilon$、$\int\varepsilon\,d\tau<\infty$ | **对。** 精确恒等式 $d\varepsilon/d\tau=-\varepsilon g$（sympy 残差 0），$\varepsilon\le\varepsilon_0e^{-g_0\tau}$，$\int\varepsilon\le\varepsilon_0/g_0$。prover 的"$\varepsilon^2$"与"$\int\varepsilon$ 发散"**都错** |
| "$\Lambda\ge\Lambda_0=0.12694$ 于整张闭图" | **对。** 真下确界 $\inf\Lambda=0.138802$（我算），$\Lambda_0$ 是合法的松界 |
| "于是 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda\le-\Lambda_0\varepsilon^{3/2}$" | **不严谨（我的锅）。** $\Lambda$ 只在图上定义，$\varepsilon>0$ 处必须换成 $g\ge g_0$。这一步需要补，prover 的"病"判断对、"症状"描述错 |
| Young 吸收（$\eta$、$M^2/16\kappa_G$） | 论文写的**是对的**（我再三验，$c\le1/4$ 正好给出 $1/16$）；不是 4 倍错 |

**净结论：我的修法在同一件事上是 90% 正确（$\varepsilon$、$\int\varepsilon$、$\Lambda_0$ 的界），错在把图上速率直接搬到 $\varepsilon>0$；prover 修对了那一步，却在修的过程中把指数改错了，并把我正确的那一步判成"发散"。**

### 3.3 17.8-I 现在的准确陈述与代价，可接受吗

**现在的陈述（我认可的版本）**：$|A|=3$、one-hot、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（它满足 (H) 与 (H4)），$\varepsilon_1=0.3648$ 显式；任意内点 $\pi(0)$ 满足 $1-\pi_a(0)<\varepsilon_1$ ⟹ $\pi\to e_a$、$1-\pi_a\sim201.7/t^2$。

**代价逐条**：
1. **$\mu$ 固定** —— 可接受。论证对任意满足"盒内 $g>0$ + $\Phi$ 唯一零点"的 $\mu$ 同构，常数逐个重算；这不是"只对一个 $\mu$ 成立"的巧合，只是没写成族。**建议陈述里写明这一点**（否则读者以为常数是碰巧）。
2. **$g_0$ 未证书** —— **这是唯一的实质代价**，且**定理陈述里没写它是数值的**（只在引理 I1 里写）。两种可接受写法：(a) 补区间证书（1 小时，推荐）；(b) 把"$g\ge0.085$ 于 $s\le0.6053$（$121\times400$ 网格，余量 $6.7\%$）"**作为定理的显式数值假设**写进陈述。现状（定理无条件、引理里悄悄数值）是**不可接受**的那一种。
3. **$\inf|\Phi|$ 是废常数 + 0.43% 悬边** —— 不是错，是自伤。删掉它，$\varepsilon_1$ 反而变大。
4. **scope 是 1 维图表** —— 这是结构性红利，必须继续诚实标注（现在的"$|A|=3$"已经标了 ✓）。

**总评：可接受（在 (1) 写明、(2) 补证书或写进假设、(3) 清理之后）。** 数学上 17.8-I 现在**是真的、且证明是对的**——这是三轮以来第一次。

### 3.4 一句最终定位 + "再上一档缺的那条定理"

**定位**：**TMLR：修完 N1–N3 即达 accept 线（minor revision），建议补 $g_0$ 证书以保住"无条件"这个卖点。AISTATS 可投但不划算（无实验面、纯 ODE 相图）。COLT 不够——不是因为 17.8-I 假，而是因为它靠 1 维。**

**再上一档缺的那条定理（比 r15 的说法更精确）**：

> **(T3-高维)** 设 (H)、$|A|\ge4$。则对每个 $\mu$ 存在**可计算**的 $\varepsilon_1(\mu)>0$，使 $\{\varepsilon\le\varepsilon_1\}$ 整片落在 $e_a$ 的原流盆地内，且 $1-\pi_a\sim4/(\Lambda(y^\star)^2t^2)$。

**它缺的不是"$y(1-y)$ 的高维类比"，而是"壳层的 $\lvert A\rvert$-一致双曲性"。** 现在这套证明的引擎是三件：$\dot\varepsilon=-\varepsilon g$（标量、盒内一致正）$+$ 一维横截事实（$\Phi$ 唯一零点、角点排斥）$+$ 一个**不需要任何一致速率**的积分收敛。第三件是 1 维的护身符：$\mathcal L$ 的等号集只有有限个平衡点，$\omega$-极限只能是点。$K\ge4$ 时图表是 $(K-2)$ 维，壳 $\{|\Phi|\lesssim\varepsilon M_\Theta/\kappa_G\}$ 是**闭合曲面**，小振幅不变集（极限环及其高维类比）正好住在那里，$\int y(1-y)\Phi^2<\infty$ 只能给出"$\Phi\to0$ 于一个零测/无结构的集合"，**推不出收敛**。要跨过去，必须给壳一个截面/跟踪论证（Conley 指标，或 $C^1$ graph transform + 双曲性），而且**常数只能逐 $\mu$ 用证书给**——注 17.8-E0 已经证明 $\inf\tilde\lambda$ 在平衡点集上可任意接近 $0$，**不存在 $\mu$-一致正界**。所以 (T3-高维) 的正确形状是"$\varepsilon_1(\mu)$ 可计算 + 壳内一致双曲"，不是"找一个一致常数"。

---

## 4. Checklist（按阻断性排序）

**必须（≤1 小时，做完即 go）**
1. **N1**：4 处 $-\varepsilon^2g\to-\varepsilon g$（`proof/17` 515、`report` 62、1097、1362），删掉"$\int\varepsilon$ 发散/审稿这一步不成立"，改成 $\varepsilon\le\varepsilon_0e^{-g_0\tau}$、$\int\varepsilon\le\varepsilon_0/g_0$（顺带可去 Young）。
2. **N2**：`report` §8.35 P0-1 的 "$0.3648\le0.3149$ ✓" 改成 $0.364751\le0.366329$；P0-3 与 §8.35 收尾句、§8.34 行 3 的"cf 数值/条件"与 "$s\le3/10$" 全部对齐 §8.36。
3. **N3**：注 17.3a 删掉"17.8-I 用 LaSalle"；注 17.8-E2 改成"离真阈值 $10.7\%$"。
4. **§8.36 第 4 项**改口径：不是"$\Lambda\ge\Lambda_0$ 逐点假"，而是"$\Lambda$ 只定义在图上，$\varepsilon>0$ 处必须用 $g\ge g_0$"。

**强烈建议（半天，换掉"无条件"这个卖点）**
5. **$g$ 的区间证书**（现在唯一的非严格常数，下确界在盒角）；做完后 `r17_dag.py` 的 `U` 才站得住，否则改标 `C`。
6. **删 $\inf|\Phi|$**，$\varepsilon_1\to s_{\max}^2=0.3663$，0.43% 悬边消失（顺带省掉 6000 盒）。
7. 印出 $s\Phi_1,s\Phi_2$ 两行，cf 成为精确推导；把 "$1.67\times10^{-51}$/$2.78\times10^{-47}$" 与正文的 "$2.7\times10^{-51}$/$0.0$" 对齐。

**revision 再做**
8. 定理陈述写明"论证对任意 $\mu$ 同构，常数逐个重算"。
9. §17.8.6 引言里"据此把 17.8-G 的边界排斥补全"的 stale 句（r15 已列，仍未改）。

---

**最后一句**：这轮 prover 干对了两件难事（把 LaSalle 换成积分论证、把 cf 变成有理化），但**在替我纠正一个错误时引入了一个更大的错误**——把 $\tau$-时间的指数从 $\varepsilon$ 写成 $\varepsilon^2$，并据此宣布我的 $\int\varepsilon$ 修法"不成立"，这句话现在印在摘要里。**改一个字符，论文就比上一轮更强；不改，审稿人会用 $\dot y_\tau=y(1-y)\Theta$ 这一行把摘要打掉。**
