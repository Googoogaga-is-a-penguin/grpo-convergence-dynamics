# W4：Route C Part 2 扩展——普适 $\alpha>1$ 不可能性定理与任意 $K$ 有限 $G$ 样本 std 盆地

> 本文件作为 [`grpo/goal/`](../) 冻结交付包的增量扩展（**不改动**已验证 MD5 的原始交付文件），解决命题 I 与命题 III 的两处关键推广：
> 1. **定理 W4.1（普适冻结不可能性定理）**：将原报告在 $120^\circ$ 池上的“弱论断”升级为**对任意池 $(\mu,r)$、任意 $|A|\ge 2, K\ge 1$、population 与 sample std 均无条件成立的严格定理**——对固定 $\eta>0$ 与有限 $G\ge 2$，**任何**速率 $n^{-\alpha}$（$\alpha>1$，特别是 $t^{-2}$）都不可能依分布收敛到 $(0,\infty)$ 上的任何随机变量或常数；
> 2. **定理 W4.2（任意 $K\ge 3$ one-hot 有限 $G$ 样本 std 退化与 $K$-无关盆地）**：将 `w1.md` 引理 I-C 的 $K=3$ sample-std 盆地推广至**任意 $K\ge 3$**，证明 sample-std 的全局图正性条件 $\mu_0 > \max_{c\ge 1}\mu_c$ **严格宽于** population-std 的 $(H)$ 条件，且 $k\ge 2$ 余项界完全独立于 $K$。
>
> **验证脚本**：[`goal/run_c2.py`](../run_c2.py)（输出存 [`goal/results/run_c2.txt`](../results/run_c2.txt)，exit 0）。

---

## W4.1 定理 W4.1（固定 $\eta>0$、有限 $G\ge 2$ 下 $\alpha>1$ 收敛律的普适不可能性）

**定理 W4.1.** 固定任意步长 $\eta>0$、组大小 $G\ge 2$、有限动作空间 $\mathcal A$ 上任意奖励池 $(\mu,r)$、以及任意目标顶点 $e_{a^\star}$。令 $\varepsilon_n := 1 - \pi_n(a^\star)$ 为由 (P) 或 (S) 类 GRPO 算法生成的离散时间随机链（实际上对任意满足“全同群组输出 $\hat g=0$”的群组中心化/缩放/clipping 估计量均成立，平滑 $\delta\ge 0$ 亦然）。则对**任意**指数 $\alpha > 1$（特别地 $\alpha=2$），**不存在**任何取值为正有限数的随机变量 $Z$（满足 $\mathbb P(0<Z<\infty)=1$，特别地也不存在任何非零有限常数 $c\in(0,\infty)$），使得
$$
\varepsilon_n\,n^\alpha \xrightarrow[n\to\infty]{d} Z.
$$
特别地，$t^{-2}$ 律（$\alpha=2,\ Z\equiv 4/(\Lambda^2\eta^2)$）在 $120^\circ$ 池（(P) 与 (S) 类）、任意 $K$ one-hot 族以及**一切其他有限动作池**上**无条件失效**。

### 证明

设存在满足 $\mathbb P(0<Z<\infty)=1$ 的极限随机变量 $Z$ 使得 $X_n:=\varepsilon_n n^\alpha \Rightarrow Z$。任取 $M>0$（为 $Z$ 分布函数的连续点），定义事件 $E_{n,M}:=\{X_n \le M\}=\{\varepsilon_n \le M n^{-\alpha}\}$ 与停时
$$
\tau_n := \inf\bigl\{i\ge n : \text{第 } i \text{ 步的 } KG \text{ 个采样动作中至少有一个不等于 } a^\star\bigr\}.
$$
在每一步 $i$，若 $KG$ 个独立样本全部取到 $a^\star$，则每个 prompt 的群组内部所有奖励相等（$R_{q,j}-\bar R_q=0$），从而 $\hat g_i \equiv 0$ 且 $\pi_{i+1}=\pi_i$。因此，在事件 $\{\tau_n \ge 2n\}$ 上必有 $\pi_n = \pi_{n+1} = \dots = \pi_{2n}$，即 $\varepsilon_{2n}=\varepsilon_n$。

又由 Markov 性，在 $\{\tau_n \ge i\}$ 上 $\pi_i=\pi_n$，故第 $i$ 步出现非 $a^\star$ 样本的条件概率满足
$$
\mathbb P(\tau_n = i \mid \mathcal F_i) = \mathbf 1_{\{\tau_n \ge i\}}\bigl[1-(1-\varepsilon_n)^{KG}\bigr] \le KG\,\varepsilon_n.
$$
对 $i=n,n+1,\dots,2n-1$ 求和并条件于 $\mathcal F_n$ 取期望，得 $\mathbb P(\tau_n < 2n \mid \mathcal F_n) \le nKG\,\varepsilon_n$。于是
$$
\mathbb P(\varepsilon_{2n}\ne \varepsilon_n) \le \mathbb P(E_{n,M}^c) + \mathbb E\bigl[\mathbf 1_{E_{n,M}}\mathbb P(\tau_n < 2n\mid\mathcal F_n)\bigr] \le \mathbb P(X_n > M) + KGM\,n^{1-\alpha}.
$$
因 $\alpha > 1$，$n^{1-\alpha}\to 0$，取上极限得 $\limsup_{n\to\infty}\mathbb P(\varepsilon_{2n}\ne\varepsilon_n)\le\mathbb P(Z>M)$。令 $M\to\infty$ 得 $\mathbb P(\varepsilon_{2n}=\varepsilon_n)\to 1$。

由此在事件 $\{\varepsilon_{2n}=\varepsilon_n\}$ 上 $X_{2n} = 2^\alpha X_n$，故 $X_{2n} - 2^\alpha X_n \xrightarrow{P} 0$。由 Slutsky 定理 $X_{2n} \Rightarrow 2^\alpha Z$；但 $X_{2n}$ 同时是 $X_n$ 的子列，故 $X_{2n} \Rightarrow Z$。因此 $Z \stackrel{d}{=} 2^\alpha Z$。对任意 $z>0$ 迭代 $k$ 次得
$$
\mathbb P(Z > z) = \mathbb P\bigl(Z > z/2^{k\alpha}\bigr) \xrightarrow[k\to\infty]{} \mathbb P(Z > 0) = 1,
$$
迫使 $\mathbb P(Z=\infty)=1$，与 $\mathbb P(0<Z<\infty)=1$ 矛盾。$\square$

**推论 W4.1a（一般参数化版本）.** 对任意共享参数策略 $\pi_\theta(\cdot\mid q)$，只需将 $\varepsilon_n$ 替换为 $\varepsilon_n := \max_{q=1,\dots,K}(1-\pi_{\theta_n}(a_q^\star\mid q))$（全同群组下同样必有 $\hat g_n\equiv 0$），定理 W4.1 逐字成立。

**注 W4.1b（与 W3.6 $\eta\to 0$ ODE 恢复定理的一致性）.** 本定理并不与 W3.6 冲突：在 $t=\eta n$ 的物理时间窗口上，冻结概率上界为 $K G n \varepsilon_n \approx K G n \cdot \frac{4}{\Lambda^2 \eta^2 n^2} = \frac{4KG}{\Lambda^2 \eta t}$，只有当步数达到 $n \gg 1/\eta^2$（即 $\varepsilon \lesssim \eta^2$，正好对应命题 II 的饱和区 $\varepsilon_{\rm sat}=\Theta(\eta^2)$）时冻结才接管动力学；而在 $\eta\to 0$ 的固定 $T$ 极限中 $\eta n \le T$ 与 $n\gg 1/\eta^2$ 永不相交。

> **机器核验（`run_c2.py` §S3）**：在 $120^\circ$ 池 $\varepsilon_0=5\times 10^{-4},\ G=8,\ \eta=10^{-2}$、窗口 $n=100$ 上模拟 400 条轨迹：**(P) 类** 138/400（$34.5\%$）全程零更新精确冻结，非冻结比例 $0.655 \le K G n \varepsilon_0 = 1.200$；**(S) 类** 122/400（$30.5\%$）精确冻结，非冻结比例 $0.695 \le 1.200$。

---

## W4.2 定理 W4.2（任意 $K\ge 3$ one-hot 有限 $G$ 样本 std 退化与 $K$-无关盆地）

考虑任意 $K=|A|\ge 3$ 的 one-hot 族 $r_q=\sigma_q e_q$（$\sigma_q>0$），在顶点 $e_0$ 附近考察有限 $G\ge 2$ **样本 std（(S) 类）** 的精确期望流 $\dot\pi = \Pi(\pi)F_G^{(S)}(\pi)$。

**定理 W4.2.** 设 $K=|A|\ge 3$、$G\ge 2$、$\mu\in\Delta_K^\circ$、$\varepsilon=1-\pi_0$、$y_c=\pi_c/\varepsilon$（$c=1,\dots,K-1$），记 $\mu_{\max}:=\max_{c\ge 1}\mu_c$。则：

1. **径向退化系数与更宽的充要条件**：样本 std 在 $e_0$ 图上的 $k=1$ 主项系数为
   $$
   c_G(y) = \sqrt{G-1}\sum_{c=1}^{K-1}(\mu_0 - \mu_c)\,y_c(1+y_c),
   $$
   且 $\min_{y\in\overline{\Delta_{K-2}}}c_G(y)>0 \;\Longleftrightarrow\; \mu_0 > \mu_{\max}$。**该条件对一切 $K\ge 3$ 严格宽于 population std 的 $(H)$ 条件**（$\mu_0 > \|\mu_{-0}\|_2$）。
2. **$q=0$ 的免费符号与 $K$-无关的 $k\ge 2$ 余项界**：在精确分解 $\dot\varepsilon = \varepsilon(1-\varepsilon)(L(F_1)+L(F_2))$ 中（其中 $L(F)=\sum_{c=1}^{K-1}y_c F_c - F_0$）：
   - prompt $q=0$ 的每个群组实现了 $L(v_0(n))\le 0$，故 $L(F_{2,0})\le 0$ 恒成立；
   - 对 $q=c\ge 1$，每个 $k\ge 2$ 实现满足 $L(v_c(n))\le \frac{1+y_c}{2}$，且概率之和 $\mathbb P(n_c\ge 1, k_n\ge 2) \le G(G-1)\varepsilon^2 y_c$，从而
     $$
     L(F_2) \le \frac{1}{2}G(G-1)\varepsilon^2\sum_{c=1}^{K-1}\mu_c\,y_c(1+y_c),
     $$
     进而
     $$
     \dot\varepsilon \le -\varepsilon^2(1-\varepsilon)\sum_{c=1}^{K-1}y_c(1+y_c)\Bigl[\sqrt{G-1}(1-\varepsilon)^{G-1}(\mu_0-\mu_c) - \frac{1}{2}G(G-1)\mu_c\varepsilon\Bigr].
     $$
3. **显式 $K$-无关盆地与双侧 $t^{-1}$ 速率**：设 $\mu_0 > \mu_{\max}$，令 $\varepsilon_1^{\rm samp}(G,\mu)\in(0,1)$ 为方程
   $$
   \frac{\varepsilon}{(1-\varepsilon)^{G-1}} = \frac{2(\mu_0-\mu_{\max})}{G\sqrt{G-1}\,\mu_{\max}}
   $$
   的唯一正根（它满足显式闭式下界 $\varepsilon_1^{\rm explicit}(G,\mu):=\frac{2(\mu_0-\mu_{\max})}{G\sqrt{G-1}\mu_{\max}+2(G-1)(\mu_0-\mu_{\max})}$）。则对**任意** $K\ge 3$、**任意** $\pi(0)$ 只要 $\varepsilon_0 := 1-\pi_0(0) < \varepsilon_1^{\rm samp}(G,\mu)$，均有 $\dot\varepsilon < 0$ 严格成立、$\pi(t)\to e_0$，且存在显式常数 $0<C_-\le C_+$ 使
   $$
   \frac{1}{\varepsilon_0^{-1} + C_+ t} \le \varepsilon(t) \le \frac{1}{\varepsilon_0^{-1} + C_- t}\qquad(t\ge 0),
   $$
   即 $\varepsilon(t)=\Theta(t^{-1})$（较 population std 的 $t^{-2}$ 严格更慢，但反学习参数锥 $\{\mu_0>\mu_{\max}\}$ 严格更大）。

### 证明

**(1)** 对 one-hot 奖励 $r_q=\sigma_q e_q$，有 $\Delta_{0,b}=+1$（$\forall b\ge 1$），而对 $q=c\ge 1$，$\Delta_{c,c}=-1$ 且 $\Delta_{c,b}=0$（$\forall b\ne c$）。代入 `w1.md` 定理 W1.6 中 $c_G(y)=\sqrt{G-1}\sum_q\mu_q\sum_{b:\Delta_{q,b}\ne 0}y_b(1+y_b)\operatorname{sgn}(\Delta_{q,b})$ 即得 $c_G(y)=\sqrt{G-1}\sum_{c=1}^{K-1}(\mu_0-\mu_c)y_c(1+y_c)$。因为 $y_c(1+y_c)\ge 0$ 且 $\sum y_c=1$，其最小值大于零当且仅当在所有顶点 $y=e_c$ 上均正，即 $\mu_0>\mu_{\max}$。由于 $\mu_{\max}<\|\mu_{-0}\|_2$（对所有 $K\ge 3$ 且至少两个非零分量时严格），该锥严格大于 $(H)$。✓

**(2)** 考察任意样本计数 $n=(n_0,n_1,\dots,n_{K-1})$（$\sum n_a=G$，$k_n=G-n_0$）：
- 当 $q=0$ 且 $0<n_0<G$ 时，记 $\hat p_0 = n_0/G$，$s_0 = \sqrt{\hat p_0(1-\hat p_0)}$。$v_0(n)_0 = +\frac{n_0(1-\hat p_0)}{Gs_0}>0$ 而对所有 $b\ge 1$ 有 $v_0(n)_b = -\frac{n_b\hat p_0}{Gs_0}\le 0$，故 $L(v_0(n)) = \sum_{b\ge 1}y_b v_0(n)_b - v_0(n)_0 \le 0$ 逐实现成立，即 $L(F_{2,0})\le 0$。
- 当 $q=c\ge 1$ 且 $0<n_c<G$ 时，$v_c(n)_c = \frac{n_c(1-\hat p_c)}{G s_c} = \sqrt{\frac{n_c(G-n_c)}{G^2}}$、$v_c(n)_0 = -\frac{n_0}{G-n_c}\sqrt{\frac{n_c(G-n_c)}{G^2}}$、其余 $v_c(n)_b \le 0$（$b\notin\{0,c\}$）。由于 $\frac{n_0}{G-n_c}\le 1$ 且 $\frac{\sqrt{n_c(G-n_c)}}{G}\le \frac{1}{2}$，直接得
  $$
  L(v_c(n)) \le \frac{\sqrt{n_c(G-n_c)}}{G}\Bigl(y_c + \frac{n_0}{G-n_c}\Bigr) \le \frac{1+y_c}{2}.
  $$
  再算触发事件概率：$\{n_c\ge 1, k_n\ge 2\} = \{n_c\ge 1\}\setminus\{n_0=G-1, n_c=1\}$，而 $\{n_c\ge 1\}$ 必包含至少一个第 $c$ 类样本（按该样本下标做并界）且其余 $G-1$ 个样本不全为 $0$，严格代数上：
  $$
  \mathbb P(n_c\ge 1, k_n\ge 2) = 1-(1-\varepsilon y_c)^G - G\varepsilon y_c(1-\varepsilon)^{G-1}
  \le G\varepsilon y_c\bigl(1-(1-\varepsilon)^{G-1}\bigr) \le G(G-1)\varepsilon^2 y_c
  $$
  （利用对 $t=\varepsilon y_c\in[0,\varepsilon]$ 的凸函数界 $1-(1-t)^G \le G t$ 之前还可直接验证差 $1-(1-t)^G - Gt(1-\varepsilon)^{G-1}$ 在 $t=\varepsilon y_c$ 上的导数 $G[(1-t)^{G-1}-(1-\varepsilon)^{G-1}] \le G[1-(1-\varepsilon)^{G-1}] \le G(G-1)\varepsilon$，积分即得 $G(G-1)\varepsilon^2 y_c$！）。相乘求和得 (2) 的余项上界。✓

**(3)** 由 (2)，只要 $\sqrt{G-1}(1-\varepsilon)^{G-1}(\mu_0-\mu_{\max}) > \frac12 G(G-1)\mu_{\max}\varepsilon$（即 $\varepsilon < \varepsilon_1^{\rm samp}(G,\mu)$），每一项 $c$ 的方括号均严格为正；取 $\varepsilon \le \varepsilon_0 < \varepsilon_1^{\rm samp}$ 得 $C_- := (1-\varepsilon_0)(1+\frac{1}{K-1})[\sqrt{G-1}(1-\varepsilon_0)^{G-1}(\mu_0-\mu_{\max})-\frac12 G(G-1)\mu_{\max}\varepsilon_0]>0$，故 $\dot\varepsilon \le -C_-\varepsilon^2$；而对 $-\dot\varepsilon/\varepsilon^2$ 的上界同样给出常数 $C_+<\infty$ 使 $\dot\varepsilon \ge -C_+\varepsilon^2$，积分即得双侧 $t^{-1}$ 包络。$\square$

> **机器核验（`run_c2.py` §S1–§S2）**：
> - **$K=3$（$\mu=(0.5,0.3,0.2)$）**：新 $K$-无关盆地 $\varepsilon_1^{\rm samp} = 0.4000,\ 0.1277,\ 0.0455,\ 0.0167$（$G=2,4,8,16$），全面优于旧 `S12` 界（$0.300,\ 0.0410,\ 0.0161,\ 0.00569$），且精确多项式枚举验证 $\max L(F_{2,0})\le 0$、余项界无例外成立。
> - **$K=4$（$\mu=(0.5,0.2,0.15,0.15)$）**：$\varepsilon_1^{\rm samp}=0.6000,\ 0.2119,\ 0.1188,\ 0.0794$（$G=2,4,6,8$），$0.99\,\varepsilon_1^{\rm samp}$ 处 $\dot\varepsilon<0$ 严格成立。
> - **超越 $(H)$ 的 $K=4$ 反常域见证（§S2）**：取 $\mu=(0.34, 0.22, 0.22, 0.22),\ G=4$，$(H)$ 失败（$\mu_0^2=0.1156 < \sum\mu_c^2=0.1452$），但 $\mu_0=0.34>\mu_{\max}=0.22$ 给出 $\varepsilon_1^{\rm samp}=0.110731$；精确流积分至 $t=1500$ 给出 $t\varepsilon=3.575262 \to 1/c_G=3.589416$（严格落在双侧 $t^{-1}$ 包络 $[4.12\times 10^{-4},\ 2.16\times 10^{-2}]$ 内）。
