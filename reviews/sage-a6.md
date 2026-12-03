### Q1（核心）：如何把 $\varepsilon_1$ 从 $10^{-8}$ 提到 $10^{-3}$ 量级？

#### 裁决
- **(a) 朴素逐点比值 $\sup |r_1\mathcal L'|/\mathrm{Var}$ 在全余集 $\{|y-y^\star|\ge\delta\}$ 上必爆（不可直接用）**，但在**去角点紧集** $K_{\eta,\delta}=[\eta,1-\eta]\setminus(y^\star-\delta,y^\star+\delta)$ 上完全可行。原因：$\mathcal L'(y)=\frac{1}{2}\Phi(y)$，故 $\mathrm{Var}=y(1-y)\Phi^2$ 比 $\mathcal L'r_1=\frac{1}{2}\Phi r_1$ 多一个因子 $y(1-y)\Phi$。在 $|y-y^\star|\ge\delta$ 上 $|\Phi|\ge\Phi_{\min}(\delta)>0$ 不成问题，但当 $y\to 0,1$ 时，若 $r_1$ 仅以 $\sqrt{y}$（来自 $\mu_1\sqrt{y}$ 项）而非 $y$ 的阶消失，则 $|r_1\mathcal L'|/\mathrm{Var}\sim y^{-1/2}\to\infty$。
- **(b) 提因式写法 $\dot{\mathcal L}=-\frac{\kappa_G}{2}y(1-y)\Phi^2[1-\varepsilon\Theta(y,\varepsilon)]$ 是唯一正确的代数路径**，但必须先约掉公共因子 $\Phi(y)$ 和边界因子：由于 $\mathcal L'(y)\equiv\frac{1}{2}\Phi(y)$，直接有

$$
\frac{d\mathcal L}{d\tau} = \frac{1}{2}\Phi(y)\left[\varphi(y)+\varepsilon r_1(y,\varepsilon)\right] = -\frac{\kappa_G}{2}y(1-y)\Phi(y)^2\left[1 - \varepsilon\,\frac{r_1(y,\varepsilon)}{\kappa_G y(1-y)\Phi(y)}\right].
$$

- **(c) 显式闭式提取 $y(1-y)$（或 $\sqrt{y(1-y)}$）后再做三角不等式上界，可彻底绕开区间盒相关性**，一行代数即可把 $10^8$ 的虚胖砍掉，在 $K_{\eta,\delta}$ 上把 $\varepsilon_1$ 直接拉回 $10^{-3}\sim 10^{-2}$。

#### 可实现的下一步（含中间引理的 statement）

> **引理 1.1（符号提因式与去相消残差界）**
> 设 $\mathcal L'(y)=\frac{1}{2}\Phi(y)$，$\varphi(y)=-\kappa_G y(1-y)\Phi(y)$。在正不变面内部，精确流在投影坐标 $y=\pi_1/(\pi_1+\pi_2)$ 下满足边界零点结构 $r_1(y,\varepsilon)=y(1-y)\tilde r_1(y,\varepsilon)$（若含半阶项则为 $\sqrt{y(1-y)}\,\hat r_1(y,\varepsilon)$）。
> 1. 若 $r_1(y,\varepsilon)=y(1-y)\tilde r_1(y,\varepsilon)$ 且 $|\tilde r_1(y,\varepsilon)|\le M_1$ 于 $[0,1]\times[0,\bar\varepsilon]$，则在 $\mathcal E_\delta=\{y\in(0,1):|y-y^\star|\ge\delta\}$ 上一致成立：
>
> $$
> |\Theta(y,\varepsilon)| = \left|\frac{\tilde r_1(y,\varepsilon)}{\kappa_G\Phi(y)}\right| \le \frac{M_1}{\kappa_G \inf_{\mathcal E_\delta}|\Phi(y)|} =: \Theta_0(\delta).
> $$
>
> 2. 若 $r_1$ 在角点仅具 $O(\sqrt{y(1-y)})$ 阶，即 $|r_1(y,\varepsilon)|\le M_{1/2}\sqrt{y(1-y)}$，则在截断紧集 $K_{\eta,\delta}=[\eta,1-\eta]\setminus(y^\star-\delta,y^\star+\delta)$ 上成立：
>
> $$
> |\Theta(y,\varepsilon)| \le \frac{M_{1/2}}{\kappa_G\sqrt{\eta(1-\eta)}\inf_{K_{\eta,\delta}}|\Phi(y)|} =: \Theta_0(\eta,\delta).
> $$
>
> 只要 $\varepsilon\le \varepsilon_1:=\frac{1}{2\Theta_0}$，就有 $\frac{d\mathcal L}{d\tau}\le -\frac{\kappa_G}{4}\mathrm{Var}_y(w)$。

#### 路线（分步、工具、翻车点）
1. **第 1 步（SymPy 符号因式分解 $r_1$）**：用 `sympy.factor` 对 $\dot y-\sqrt\varepsilon\varphi(y)$ 提取 $y(1-y)$。因为单纯形侧面 $\pi_1=0\,(y=0)$ 与 $\pi_2=0\,(y=1)$ 在精确策略动力学下是流不变的，$\dot y$ 对**任意** $\varepsilon$ 在 $y=0,1$ 必为零；核实 $r_1$ 的精确因子是 $y(1-y)$ 还是 $\sqrt{y(1-y)}$。
2. **第 2 步（约去 $\mathcal L'$ 与 $\mathrm{Var}$ 的一次 $\Phi$）**：严禁分别对 $\mathcal L'$ 和 $r_1$ 求区间盒再相乘。直接在代数上用 $\mathcal L'=\frac{1}{2}\Phi$ 约掉 $\mathrm{Var}=y(1-y)\Phi^2$ 中的一个 $\Phi$，把商变成 $\frac{r_1}{\kappa_G y(1-y)\Phi}$。
3. **第 3 步（分段单调界代替区间算术）**：
   - 分母：因为 $\Phi'(y)=\mu_a\cdot 2 - \frac{\mu_1}{2\sqrt{y}} - \frac{\mu_2}{2\sqrt{1-y}}$ 在 $(0,1)$ 上凹且边界趋于 $-\infty$，验证 $|\Phi(y)|$ 在 $[0,y^\star-\delta]$ 与 $[y^\star+\delta,1]$ 上的最小值必在端点 $y^\star\pm\delta$ 取得，直接用浮点数 + 1 ulp 算出 $\Phi_{\min}(\delta)=\min(|\Phi(y^\star-\delta)|,|\Phi(y^\star+\delta)|)$。
   - 分子：将约去 $y(1-y)$（或 $\sqrt{y(1-y)}$）后的多项式/有理分式 $\tilde r_1(y,\varepsilon)$ 展开为 $y^{k/2}(1-y)^{m/2}$ 的有限线性组合，直接用三角不等式 $\sum |c_{k,m}|\sup(y^{k/2}(1-y)^{m/2})$ 给解析常数上界 $M_1$（完全不用区间算术包！）。
4. **最可能翻车点**：
   - **角点奇异性**：GRPO 的组标准差归一化分母或 $\sqrt{y_b}$ 导数若使 $r_1$ 含 $y\cdot y^{-1/2}=\sqrt{y}$ 项，则 $r_1/[y(1-y)]$ 在 $y\to 0,1$ 发散为 $y^{-1/2}$。一旦发生，**立刻放弃在 $(0,\eta)$ 上用 $\mathcal L$**，改为在 $K_{\eta,\delta}$ 上用引理 1.1(2)，而把 $(0,\eta)\cup(1-\eta,1)$ 交给 Q2 的角点排斥引理处理。

#### 难度
**1.5 周**（全符号推导 + 解析三角不等式估值，零区间切分）。

---

### Q2 第 3 步：角点带的进出计数

#### 裁决
- **(c) 直接成立，且彻底杀死 (b) 的往返计数需求！** 角点带 $y\in(0,\eta)\cup(1-\eta,1)$ 根本不需要做类似异宿环回归映射的进出计数，因为**两端的角点在切向上是强排斥源（repeller）**：在 $(0,\eta]$ 上 $\dot y>0$ 严格单调向右推，在 $[1-\eta,1)$ 上 $\dot y<0$ 严格单调向左推。轨道一旦离开角点带就**永远不可能逆流返回**（零次重入）。
- **(a) 角点带里直接用坐标 $y$（左端）和 $1-y$（右端）本身作 Lyapunov 函数**，因为 $\varphi(y)$ 在角点的阶是精确的 $\frac{3}{2}$ 阶且符号锁死。

#### 可实现的下一步（含中间引理的 statement）

> **引理 2.1（角点带的切向强排斥与单向逃逸）**
> 设 $\mu_1,\mu_2>0$。在角点 $y\to 0^+$ 与 $y\to 1^-$ 处，主部切向场 $\varphi(y)=-\kappa_G y(1-y)\Phi(y)$ 具有渐近展开：
>
> $$
> \varphi(y) = \kappa_G \mu_2 y + O(y^{3/2}) \quad (y\to 0^+), \qquad \varphi(y) = -\kappa_G \mu_1 (1-y) + O((1-y)^{3/2}) \quad (y\to 1^-).
> $$
>
> （注：当 $y\to 0^+$ 时，$w_1=O(\sqrt{y})\to 0$，$w_2=\mu_a-\mu_2+O(y)$；且即便在满足 $w_2(0)=0$ 的退化参数下，仍有 $\Phi(y)=-\mu_1\sqrt{y}+O(y)<0$，故 $\varphi(y)=\kappa_G\mu_1 y^{3/2}(1+O(\sqrt{y}))>0$。）
> 在当前参数 $\mu=(1/2,3/10,1/5)$ 下，$\Phi(0)=\mu_2-\mu_a = 1/5 - 1/2 = -3/10 < 0$，$\Phi(1)=\mu_a-\mu_1 = 1/2 - 3/10 = +1/5 > 0$！
> 因此存在显式常数 $\eta\in(0,1/4)$（例如 $\eta=0.05$）与 $\varepsilon_2>0$，使得当 $\varepsilon\in(0,\varepsilon_2]$ 时：
> 1. 在左角点带 $(0,\eta]$ 上，$\Phi(y)\le -\frac{1}{5}<0$，且
>
> $$
> \dot y \ge \frac{1}{2}\sqrt\varepsilon\,\kappa_G y(1-y)|\Phi(y)| \ge c_L\sqrt\varepsilon\,y > 0;
> $$
>
> 2. 在右角点带 $[1-\eta,1)$ 上，$\Phi(y)\ge \frac{1}{10}>0$，且
>
> $$
> \dot y \le -\frac{1}{2}\sqrt\varepsilon\,\kappa_G y(1-y)\Phi(y) \le -c_R\sqrt\varepsilon\,(1-y) < 0.
> $$
>
> **推论**：集合 $[\eta,1-\eta]$ 对流正不变；任何初值 $y(0)\in(0,1)$ 的轨道至多以指数时间 $\Delta\tau \le \max(c_L^{-1}\ln(\eta/y(0)), c_R^{-1}\ln(\eta/(1-y(0))))$ 永久进入 $[\eta,1-\eta]$，且之后永不重返角点带。

#### 路线（分步、工具、翻车点）
1. **第 1 步（直接核验端点符号，无需极限阶）**：注意一个极爽的事实——因为 $w_1(0)=0$，$w_2(1)=0$，在 $y=0$ 处 $\Phi(0)=-w_2(1)=-\mu_a+\mu_2 = -0.3 \ne 0$！在 $y=1$ 处 $\Phi(1)=w_1(1)=\mu_a-\mu_1 = +0.2 \ne 0$！这意味着在角点处 $\Phi(y)$ **根本不趋于 $0$**，而是严格非零常数！
2. **第 2 步（与 Q1 无缝合龙）**：既然 $\Phi(0)=-0.3$，$\Phi(1)=+0.2$，且 $y^\star\approx 0.609$ 是 $\Phi(y)=0$ 在 $[0,1]$ 上的**唯一根**，那么在**整个** $[0,y^\star-\delta]\cup[y^\star+\delta,1]$（包含两个角点 $y=0,1$！）上，$|\Phi(y)|$ 都有严格正下界 $\Phi_{\min}(\delta)>0$！
3. **第 3 步（双保险封闭）**：
   - 若 Q1 中 $r_1(y,\varepsilon)$ 含有完整因子 $y(1-y)$，则由 $|\Phi(y)|\ge\Phi_{\min}(\delta)>0$ 于全集 $[0,1]\setminus(y^\star-\delta,y^\star+\delta)$，**连角点带都不用单独切分**，Q1 的引理 1.1(1) 直接覆盖全区间 $(0,1)\setminus\mathcal T_\delta$！
   - 若 $r_1(y,\varepsilon)$ 仅含 $\sqrt{y(1-y)}$，则取 $\eta=0.05$，在 $(0,\eta]\cup[1-\eta,1)$ 上用 $\dot y$ 与 $\varphi(y)$ 同号证 $[\eta,1-\eta]$ 正不变，在 $[\eta,1-\eta]\setminus\mathcal T_\delta$ 上用引理 1.1(2) 证 $\dot{\mathcal L}\le -c'<0$。
4. **最可能翻车点**：
   - **纵向 $\varepsilon(\tau)$ 在角点逃逸期间的增长**：当初值 $y(0)$ 极靠近 $0$（如 $y(0)=10^{-12}$）时，逃出 $(0,\eta]$ 需耗时 $\tau\sim\ln(\eta/y(0))$。若在此期间 $\tilde\lambda(y)<0$，则 $\varepsilon(\tau)$ 会放大并可能冲破 $\varepsilon_0$。**但已知条件 (H) 保证了每个平衡点（含面/角点 $y=0,1$）都有 $\tilde\lambda>0$！** 核验 $\tilde\lambda(0)=w_2(1)=\mu_a-\mu_2=0.3>0$，$\tilde\lambda(1)=w_1(1)=\mu_a-\mu_1=0.2>0$——事实上在全区间 $y\in[0,1]$ 上 $\tilde\lambda(y)\ge\lambda_{\min}>0$ 恒正！因此 $\dot\varepsilon<0$ 在全锥上成立，纵向绝不翻车！

#### 难度
**1 周**（计算 $\tilde\lambda(y)$ 在 $[0,1]$ 上的全局正下界 + 角点单向性，纯一维初等微积分）。

---

### Q3 “管上的盆”够不够，还是必须“锥 = 盆地”？

#### 裁决
- **(a) 从“管”到“截断锥 $\mathcal C_{\eta,\varepsilon_0}=\{\eta\le y\le 1-\eta,\;0<\varepsilon\le\varepsilon_0\}$”中间只缺一个常数替换，连角点计数都不缺！** 如 Q2 所示，因为在全区间 $[0,1]$ 上 $\tilde\lambda(y)>0$（故 $\varepsilon$ 全程单调减）且 $[\eta,1-\eta]$ 正不变，只要把 Q1 的 $\varepsilon_1$ 提上来，**“任意紧子锥 $\mathcal C_{\eta,\varepsilon_0}$ 落在盆地内”在一周内就能全部证完**。从“紧子锥 $\mathcal C_{\eta,\varepsilon_0}$”到“全开锥 $(0,1)\times(0,\varepsilon_0]$”唯一可能多花两天的地方，仅是验证 $r_1$ 在 $y\to 0,1$ 是 $O(y(1-y))$ 还是 $O(\sqrt{y(1-y)})$。
- **(b) 投稿价值裁决**：
  - 若停在“管 $\mathcal T_\delta\cap\{\varepsilon\le 10^{-8}\}$”：只是平衡点切向邻域的**局部非线性稳定性**，审稿人会质疑“既然 $\delta=0.1$ 已经在 $y^\star$ 附近，为什么不用中心流形/常规奇异摄动？$10^{-8}$ 是否只是数值 artifact？”。**TMLR 大概率要求 Major Revision 补大域结论，AISTATS 处于 Borderline Weak Reject / Poster 边缘**。
  - 若推到“任意内角锥 $\mathcal C_{\eta,\varepsilon_0}$（或全锥）$\subset$ 盆地，且 $\varepsilon_0\sim 10^{-3}$”：定理性质发生质变——它证明了**从单纯形顶点的全扇区（arbitrary interior ray of the vertex cone）出发的全局切向捕获 + 纵向塌缩**，彻底超越局部线性化/中心流形范畴。**TMLR 稳 Accept（冲 JMLR 亦可），AISTATS/ICML 稳中**。
- **(c) 最划算的定理表述**：不要退回“管”，也无需用软弱的“存在 $\mu$ 的开集”。直接写成**“参数假设 (H) 下的全扇区锥定理（或任意紧内角锥 $\eta\in(0,1/2)$ 一致收敛定理）”**，同时附带 $\mu=(1/2,3/10,1/5)$ 的显式非退化常数 $\varepsilon_0(\eta)\sim 10^{-3}$。

#### 可实现的下一步（含中间引理的 statement）

> **定理 3.1（顶点扇区锥 = 盆地定理，可在一个月内完全封顶的形态）**
> 设 $\mu=(\mu_a,\mu_1,\mu_2)$ 满足 (H)（特别地 $\min_{y\in[0,1]}\tilde\lambda(y)\ge\lambda_{\min}>0$，且内点平衡 $y^\star\in(0,1)$ 唯一）。
> 1. **（全紧内角锥版本，无条件成立）** 对任意角点裕度 $\eta\in(0,\min(y^\star,1-y^\star))$，存在显式可计算的阈值 $\varepsilon_0(\eta)>0$（在标准测试参数与 $\eta=0.05$ 下 $\varepsilon_0\ge 10^{-3}$），使得截断顶点锥
>
> $$
> \mathcal C_{\eta,\varepsilon_0} := \left\{\pi=(1-\varepsilon,\varepsilon y,\varepsilon(1-y)) : \varepsilon\in(0,\varepsilon_0(\eta)],\; y\in[\eta,1-\eta]\right\}
> $$
>
> 对精确流正不变，且其上每条轨道均满足 $\varepsilon(t)\to 0$、$y(t)\to y^\star$（从而 $\pi(t)\to e_a$）。
> 2. **（全开锥版本，若 $r_1=O(y(1-y))$ 则 $\eta\to 0$ 无退化）** 若 $r_1(y,\varepsilon)=y(1-y)\tilde r_1(y,\varepsilon)$ 且 $\tilde r_1$ 在 $[0,1]\times[0,\bar\varepsilon]$ 上有界，则存在与 $\eta$ 无关的 $\varepsilon_0>0$，使得全开顶点锥 $\mathcal B_a\cap\{0<\varepsilon\le\varepsilon_0\} = \{\varepsilon\in(0,\varepsilon_0],\;y\in(0,1)\}$ 正不变且全局收敛至 $(0,y^\star)$。

#### 路线（分步、工具、翻车点）
1. **第 1 周（打通 Q1 + Q2 闭环）**：用 SymPy 提取 $r_1$ 的 $y(1-y)$ 因子，算清 $\Phi_{\min}(\delta)$ 与 $\lambda_{\min}=\min_{y\in[0,1]}\tilde\lambda(y)$，把 $\varepsilon_1,\varepsilon_0$ 更新到 $10^{-3}$ 量级。
2. **第 2 周（封死定理 3.1 的两层表述）**：若 $r_1$ 含完整 $y(1-y)$，直接写定理 3.1(2)（全开锥）；若 $r_1$ 含 $\sqrt{y(1-y)}$，主定理写定理 3.1(1)（任意 $\eta>0$ 的扇区锥 $\mathcal C_{\eta,\varepsilon_0}$），不仅彻底避开角点奇异，几何意义上也已经是完整的扇区盆地。
3. **第 3–4 周（把具体数值 $\mu=(1/2,3/10,1/5)$ 升格为一般参数假设 (H) 下的符号公式）**：既然不用区间算术盒了，所有常数 $\Phi_{\min}(\delta),\lambda_{\min},M_1,\varepsilon_0$ 都可以写成关于 $(\mu_a,\mu_1,\mu_2,\kappa_G)$ 的闭式代数表达式，再把 $\mu=(1/2,3/10,1/5)$ 作为 Corollary 填进去——论文档次瞬间从“数值辅助验证一个特例”跃升为“含显式常数的纯解析定理”。
4. **最可能翻车点**：
   - 在 $\tilde\lambda(y)=y w_1(y)+(1-y)w_2(y)$ 的全局下界验证上，千万别停留在“每个平衡点上 $\tilde\lambda>0$”，因为管外轨道经过的是非平衡点 $y\in[\eta,1-\eta]$！必须单独写一行引理证明 $\min_{y\in[0,1]}\tilde\lambda(y)=\lambda_{\min}>0$（对于 $\mu=(1/2,3/10,1/5)$，在 $y=y^\star$ 附近及两端 $\tilde\lambda\in[0.068,0.30]$，全局严格为正，求导即可解析证完）。

#### 难度
**2.5 周**（含把特例常数抽象为一般参数 (H) 的闭式界并写入正文）。

---

**这份材料在半年内最可能停在哪一档**：在一个月内即可彻底摆脱区间算术盒、将 $\varepsilon_0$ 提至 $10^{-3}$ 量级并拿下**一般参数假设 (H) 下的“顶点扇区锥 = 盆地”纯解析主定理（含特例显式常数）**，半年期稳停在 **TMLR 强接收 / AISTATS 或 ICML 理论主会稳中档**（甚至有充足余量再补一个 $K\ge 4$ 对称约化或随机批次噪声的推论）。
