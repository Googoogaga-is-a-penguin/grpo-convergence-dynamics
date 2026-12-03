# 22. Route C Part 1：任意 $K$ one-hot 整片盆地常数紧化与区间 B&B 证书

> 本文件解决 `reviews/review-r21.md` §6 指出的“任意 $K$ 主定理 20-A/20-B 的解析半径过小（覆盖单纯形体积比 17.8-I 小 $700\text{--}2\times 10^4$ 倍）”以及 §5 #1/#4 的两项证书需求：
> 1. **引理 22.1 与定理 22.2（纯解析，零计算机辅助）**：通过无相消因式分解与单侧径向估计，**彻底替代** `proof/20` §20.3 的粗放全局 Lipschitz 界 $M_\Theta$，将任意 $K\ge 3$ 的解析盆地半径从 $\sim 0.004\text{--}0.019$ 一举提升至 $\mathbf{0.202\text{--}0.574}$（体积提升 **$876\times \sim 1.03\times 10^7\times$**），甚至在 $K=3$ 见证池上**以零盒子解析常数 $0.4141$ 反超 17.8-I 的 $0.366025$**；
> 2. **命题 22.3（`mpmath.iv` 50 位区间分支定界证书）**：对 `K3_witness`、`K4_wide`、`K4_sym` 认证 $M_\Lambda(\mu)$ 的精确上界（间隙 $<10^{-4}$），并将 $K=3$ 满足 $(H)$ 却 $\Lambda<0$ 的反例从 `[数值]` 升级为 `[C]` 区间证书。
>
> **验证脚本**：[`experiments/r29_c1_tight.py`](../experiments/r29_c1_tight.py)（输出存 [`experiments/r29_c1_tight.out`](../experiments/r29_c1_tight.out)，exit 0）。

---

## 22.1 引理 22.1（精确因式分解与单侧径向下界——零计算机辅助）

沿用 `proof/20-k4-shell.md` §20.1 的记号：one-hot 族 $r_q=\sigma_q e_q$（$K=|A|\ge 3$），$B=\{1,\dots,m\}$（$m=K-1$），$\varepsilon=1-\pi_a\in(0,1)$，$y_c=\pi_c/\varepsilon\in\overline{\Delta_{K-2}}$，$S_2=\sum_{c\in B}y_c^2\in[\frac1m, 1]$，归一化径向衰减率 $g^\ast(\varepsilon, y):=g(\varepsilon, y)/\kappa_G = -\dot\varepsilon/(\kappa_G\varepsilon^{3/2})$。

**引理 22.1.** 对一切 $K\ge 3$、一切 $y\in\overline{\Delta_{K-2}}$ 与一切 $\varepsilon\in[0,1)$：

1. **精确恒等式**：
   $$
   g^\ast(\varepsilon,y) = \mu_a(1+S_2)(1-\varepsilon)^{3/2} - \sum_{c\in B}\mu_c\sqrt{y_c}(1+y_c)\,f_c(\varepsilon,y),
   $$
   其中
   $$
   f_c(\varepsilon,y) := \frac{1-\varepsilon}{\sqrt{1-\varepsilon y_c}}\Bigl(1 - \varepsilon\frac{1+S_2}{1+y_c}\Bigr).
   $$
2. **一致单侧上界**：对每个 $c\in B$，
   $$
   f_c(\varepsilon, y) \le \sqrt{1-\varepsilon}\Bigl(1-\frac{\varepsilon}{2}\Bigr).
   $$
3. **径向下界**：记 $R(y):=\frac{\sum_{c\in B}\mu_c\sqrt{y_c}(1+y_c)}{1+S_2}$ 与 $M_\Lambda(\mu):=\max_{y\in\overline{\Delta_{K-2}}}R(y)$，则
   $$
   \frac{g^\ast(\varepsilon,y)}{1+S_2} \ge \sqrt{1-\varepsilon}\Bigl[\mu_a(1-\varepsilon) - R(y)\Bigl(1-\frac{\varepsilon}{2}\Bigr)\Bigr] \ge \sqrt{1-\varepsilon}\Bigl[\bigl(\mu_a-M_\Lambda(\mu)\bigr)-\Bigl(\mu_a-\frac{M_\Lambda(\mu)}{2}\Bigr)\varepsilon\Bigr].
   $$

### 证明

**(1)** 由 `proof/20` §20.1：$g^\ast = (1-\varepsilon)^2 A_0 - (1-\varepsilon)B$，其中 $A_0 = \frac{\mu_a}{\sqrt{1-\varepsilon}} - \sum_c\mu_c\frac{\sqrt{y_c}}{\sqrt{1-\varepsilon y_c}}$、$B = \sum_c\mu_c\frac{y_c^{3/2}}{\sqrt{1-\varepsilon y_c}} - \bigl(\mu_a\sqrt{1-\varepsilon}+\varepsilon\sum_c\mu_c\frac{\sqrt{y_c}}{\sqrt{1-\varepsilon y_c}}\bigr)S_2$。合并含 $\mu_a$ 项得
$$
\mu_a\Bigl[(1-\varepsilon)^2(1-\varepsilon)^{-1/2} + (1-\varepsilon)^{3/2}S_2\Bigr] = \mu_a(1+S_2)(1-\varepsilon)^{3/2};
$$
合并含 $\mu_c\sqrt{y_c}/\sqrt{1-\varepsilon y_c}$ 项得系数
$$
-(1-\varepsilon)\Bigl[(1-\varepsilon) + y_c - \varepsilon S_2\Bigr] = -(1-\varepsilon)\bigl[(1+y_c)-\varepsilon(1+S_2)\bigr],
$$
提出 $(1+y_c)$ 即得 $- (1-\varepsilon)\frac{1}{\sqrt{1-\varepsilon y_c}}(1-\varepsilon\frac{1+S_2}{1+y_c})\cdot (1+y_c) = -(1+y_c)f_c(\varepsilon,y)$。✓

**(2)** 记 $A:=\frac{1-\varepsilon}{\sqrt{1-\varepsilon y_c}}$ 与 $B_c:=1-\varepsilon\frac{1+S_2}{1+y_c}$。因 $y_c\in[0,1]$ 且 $\varepsilon\in[0,1)$，有 $1-\varepsilon y_c \ge 1-\varepsilon > 0$，故
$$
0 < A \le \frac{1-\varepsilon}{\sqrt{1-\varepsilon}} = \sqrt{1-\varepsilon}.
$$
又因 $S_2\ge 0$ 且 $y_c\le 1$，有 $\frac{1+S_2}{1+y_c}\ge \frac{1}{2}$，故 $B_c \le 1 - \frac{\varepsilon}{2}$。若 $B_c\ge 0$，则 $AB_c \le \sqrt{1-\varepsilon}(1-\frac{\varepsilon}{2})$；若 $B_c < 0$，则 $f_c = A B_c < 0 < \sqrt{1-\varepsilon}(1-\frac{\varepsilon}{2})$。两支均成立。✓

**(3)** 将 (2) 代入 (1) 并两边同除 $1+S_2>0$，再由 $1-\frac{\varepsilon}{2}>0$ 与 $R(y)\le M_\Lambda(\mu)$ 即得。$\square$

> **机器核验（`r29_c1_tight.py` §S1–§S2）**：`sympy` 对 $K=3,4,5$ 检验恒等式 (1) 残差严格为 $0$；10,000 组随机 $(K\in\{3,4,5,6,8\},\mu,y,\varepsilon\in[0,0.95])$ 试验验证 $\min(\sqrt{1-\varepsilon}(1-\frac{\varepsilon}{2})-f_c)=2.217\times 10^{-4}\ge 0$，$\min\bigl(g^\ast/(1+S_2)-\text{下界}\bigr)=1.433\times 10^{-4}\ge 0$。

---

## 22.2 定理 22.2（紧致任意 $K$ 球冠吸引盆与精确 $t^{-2}$ 速率）

**定理 22.2.** 设 $|A|=K\ge 3$、one-hot 族、$\mu\in\Delta_{K-1}^\circ$ 满足单一假设 $(\mathrm H_\Lambda)$：$\mu_a>M_\Lambda(\mu)$（或满足零计算解析充分条件 $\mu_a > \sqrt{1.05}\|\mu_{-a}\|_2$，记 $M_\Lambda^{(a)}:=\sqrt{1.05}\|\mu_{-a}\|_2$）。定义临界半径：
$$
\varepsilon_{\rm crit}(\mu) := \frac{\mu_a - M_\Lambda(\mu)}{\mu_a - \frac{1}{2}M_\Lambda(\mu)}\in(0,1),\qquad
\varepsilon_{\rm crit}^{(a)}(\mu) := \frac{\mu_a - \sqrt{1.05}\|\mu_{-a}\|_2}{\mu_a - \frac{1}{2}\sqrt{1.05}\|\mu_{-a}\|_2}\in(0,1).
$$
则对**任意**满足 $\varepsilon_0 := 1-\pi_a(0) < \varepsilon_{\rm crit}(\mu)$（相应地 $<\varepsilon_{\rm crit}^{(a)}(\mu)$）的内点初值 $\pi(0)\in\operatorname{int}\Delta_{K-1}$：
1. 盒 $[0,\varepsilon_0]\times\overline{\Delta_{K-2}}$ 正不变，且 $\varepsilon(t)=1-\pi_a(t)$ 满足 $\dot\varepsilon \le -g_0(\varepsilon_0)\varepsilon^{3/2} < 0$（严格单调降），其中
   $$
   g_0(\varepsilon_0) := \kappa_G\frac{K}{K-1}\sqrt{1-\varepsilon_0}\Bigl[(\mu_a - M_\Lambda) - \Bigl(\mu_a - \frac{M_\Lambda}{2}\Bigr)\varepsilon_0\Bigr] > 0;
   $$
2. $\pi(t)\to e_a$，$y(\tau)\to y^\star$，且精确速率成立：
   $$
   1-\pi_a(t) \sim \frac{4}{\Lambda(y^\star)^2\,t^2}\qquad(t\to\infty).
   $$

### 证明

由 $1+S_2\ge \frac{K}{K-1}$ 与引理 22.1(3)，函数 $\varepsilon\mapsto \sqrt{1-\varepsilon}[(\mu_a-M_\Lambda)-(\mu_a-\frac{M_\Lambda}{2})\varepsilon]$ 在 $[0,\varepsilon_{\rm crit})$ 上严格正且关于 $\varepsilon$ 严格递减。故对所有 $\varepsilon\in[0,\varepsilon_0]$ 与 $y\in\overline{\Delta_{K-2}}$，均有 $g(\varepsilon,y)\ge g_0(\varepsilon_0) > 0$。于是 $\dot\varepsilon_\tau = -\varepsilon g \le -g_0(\varepsilon_0)\varepsilon$ 保证 $[0,\varepsilon_0]$ 正不变、$\varepsilon(\tau)\le\varepsilon_0 e^{-g_0(\varepsilon_0)\tau}$，且 $\int_0^\infty\varepsilon(\tau)\mathrm d\tau<\infty$。又因 $\varepsilon_0 < 1$ 严格远离 $1$，`proof/20` §20.1 的图表向量场 $G_b(\varepsilon,y)$ 与 $\mathcal L$-余项系数在紧集 $[0,\varepsilon_0]\times\overline{\Delta_{K-2}}$ 上一致有界，引理 20.8–20.11 与引理 B 逐字生效，给出 $y(\tau)\to y^\star$ 及 $1-\pi_a(t)\sim 4/(\Lambda(y^\star)^2 t^2)$。$\square$

---

## 22.3 命题 22.3（区间分支定界证书、量级跃迁表与 $K=3$ 反例认证）

利用 50 位外向取整 `mpmath.iv` 区间算术在 $(K-2)$ 维单纯形 $\overline{\Delta_{K-2}}$ 上运行分支定界（内点盒子结合一阶中心型 `iv` 包围给出 $O(h^2)$ 收敛；`r29_c1_tight.py` §S3–§S5），得到下表与反例证书：

| 池 | 旧 $\varepsilon_1$ (`proof/20`) | 零计算 $\varepsilon_{\rm crit}^{(a)}$ | B&B 认证 $M_\Lambda^{\rm UB}$ | B&B 认证 $\varepsilon_{\rm crit}^{\rm cert}$ | 体积增益 $(\varepsilon_{\rm crit}^{(a)}/\varepsilon_1^{\rm old})^{K-1}$ | B&B 间隙 / 用时 |
|---|---|---|---|---|---|---|
| `K3_witness` $(\frac12,\frac3{10},\frac15)$ | $0.01399$ | **$0.414060$** | $0.361748$ | **$0.433221$** | **$876.0\times$** | $6.49\times 10^{-7}$ / $0.06\text{s}$ |
| `K4_wide` $(\frac12,\frac15,\frac3{20},\frac3{20})$ | $0.01917$ | **$0.573980$** | $0.292042$ | **$0.587487$** | **$26{,}842.6\times$** | $9.86\times 10^{-5}$ / $0.66\text{s}$ |
| `K4_sym` $(\frac25,\frac15,\frac15,\frac15)$ | $0.00390$ | **$0.202389$** | $0.346508$ | **$0.235913$** | **$139{,}755.8\times$** | $9.83\times 10^{-5}$ / $0.60\text{s}$ |
| `K5_wide` $(\frac25,\frac4{25},\frac3{20},\frac3{20},\frac7{50})$ | $0.00749$ | **$0.374810$** | — | — | **$6{,}270{,}712.2\times$** | — |
| `K5_sym` $(\frac{19}{50},\frac{31}{200}\times 4)$ | $0.00497$ | **$0.281882$** | — | — | **$10{,}347{,}730.6\times$** | — |

**ODE 轨道验证（从 $\varepsilon_0 = 0.98\,\varepsilon_{\rm crit}^{(a)}$ 出发，§S3–§S4）**：5 个池全部严格单调降且精确收敛到理论速率 $4/\Lambda(y^\star)^2$：
* `K3_witness`：$\varepsilon_0=0.4058\to\varepsilon(1500)=8.816\times 10^{-5}$，$t^2\varepsilon=198.3556$ vs $4/\Lambda^2=201.7064$（比值 $0.9834$）；
* `K4_wide`：$\varepsilon_0=0.5625\to\varepsilon(1500)=5.106\times 10^{-5}$，$t^2\varepsilon=114.8800$ vs $115.4103$（比值 $0.9954$）；
* `K4_sym`：$\varepsilon_0=0.1983\to\varepsilon(6000)=4.723\times 10^{-5}$，$t^2\varepsilon=1700.3632$ vs $1762.7882$（比值 $0.9646$）；
* `K5_wide` / `K5_sym`：分别收敛至比值 $0.9882$ 与 $0.9762$。

**$K=3$ 反例的 `[C]` 区间证书（关闭 `review-r21` §5 #4，§S5）**：取 $\mu=(\frac{426}{1000}, \frac{374}{1000}, \frac{200}{1000})$：
1. 精确有理核验 $(H)$：$\mu_0^2 = \frac{45369}{250000} (0.181476) > \mu_1^2+\mu_2^2 = \frac{44969}{250000} (0.179876)$，裕量 $\frac{1}{625}=0.001600$；
2. `mpmath.iv` 50 位区间认证：在盒子 $y_1\in[0.70329, 0.70331]$ 上，$\Lambda(y)\in[-8.6922988146\times 10^{-4},\ -8.4399719701\times 10^{-4}] < 0$；在有理点 $y_1=\frac{7033}{10000}$ 上，$\Lambda(y)\in[-8.566135913006\times 10^{-4},\ -8.566135913006\times 10^{-4}] < 0$。$\square$
