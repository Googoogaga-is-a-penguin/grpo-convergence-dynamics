I have completed all independent checks. Note first: **the files changed twice while I was reviewing** — I bind to the hashes I just re-verified.

---

# 第九轮审查（reviewer-r9）

## 0. 快照声明（实测重算，非沿用）

| 文件 | md5 | 大小 | mtime |
|---|---|---|---|
| `proof/13-boundary-dynamics.md` | `fa5cc469…` | 135539 | 01:45:01 |
| `proof/17-onehot.md` | `3dc6226e…` | 27801 | 01:41:36 |
| `proof/18-sampling-lower-bound.md` | `8e3ec75a…` | 11993 | 00:25 |
| `report.md` | `ad4e5c04…` | 133899 | 01:48:56 |
| `experiments/r13_corner_cert.py` | `aa3b2d0b…` | — | — |
| `experiments/r13_onehot_cone.py` | `4e9afeec…` | — | — |

**我开工时是另一套**：`proof/13` 是 `5ac9a42e…`/124534 B（01:30:48）、`proof/17` 是 `a6fa87b5…`/19243 B（01:31:30）、`report.md` 是 `18d933f6…`/127381 B（01:32:33）。三份文件在我审读期间被重写（`proof/17` 新增了整个 §17.10），因此**本报告的全部裁决绑定上表这一套哈希**；我复核过的每一条结论都对当前文本重新核对过。我的脚本在 `/tmp/opencode/r9/`（`corner1–6.py`、`onehot.py`、`cone.py`–`cone6.py`、`misc.py`、`lam.py`、`basis.py`、`prop179b.py`、`final_table.py`）。

---

## 1. 结论

**这一轮真的补上了一个洞，也真的新开了两个。**

| 声称 | 裁决 |
|---|---|
| M1：引理 13.24 的二维区间证书 | **通过**。无相消形式与 $y_2^{-2}\mathrm dy_2/\mathrm d\tau$ 逐位相同（8 点，相对偏差 $\le2\times10^{-40}$）；100 盒精确覆盖；`isqrt` 取整方向正确且我抽样无一违反；真 inf $=0.2143380$（非 $9/40$），下界损失 3.6%，余量 3.3%。**13.9″ 确实无条件**，只差一句 $\varepsilon$ 不变性（3 行，见 §2.4） |
| 定理 17.8-A | **判据对、闭式对、$\Lambda=K\kappa_G\tilde\lambda$ 对；但定理的 $\iff$ 是假的。** 反例：$\mu=(0.1,0.45,0.45)$、$y=(\frac12,\frac12)$ 是内部平衡点且 $\Lambda=-0.5364<0$，而 $\mu_a^2=0.01\ll0.405$。判据真正的身份是"**存在 $\Lambda>0$ 的**平衡点 $\iff$"，不是"存在平衡点 $\iff$" |
| 否证 sage 的锥 | **一半对一半错，而且错的那一半更重要。** $-0.0037$ 精确等于 $-1/270$ ✓；但 paper 显示的"精确导数公式"代进同一个点给 $-0.366$（差 100 倍），是错的；**"不是正不变"是错的**——我给出精确边界恒等式，边界上导数恒 $>0$，锥是不变集 |
| 17.8-C / 17.9 / 17.9b（本轮新增） | **正确**。$\dot\Phi$ 的 Lyapunov 恒等式我验到 $10^{-42}$；17.9 的 $O(\varepsilon)$ 展开数值是干净的 $O(\varepsilon)$；17.9b 的二分逻辑成立 |
| report 同步 | **6 处 stale "(H-corner)"**（其中 §6 第 1 条是"当前主张"章节），与新摘要直接打架 |
| 新出现的无出处数字 | `3019/5300`（report 918 行）在全仓库无任何脚本产生 |

净评价：**头条终于站住了，但同一轮里出现了两次"$\iff$ 越界"**（17.8-A 的存在性、17.8-B 的不变性），其中 17.8-A 的那句已经进了摘要。

---

## 2. M1 逐条独立复算

### 2.1 ① 无相消形式 = $y_2^{-2}\mathrm dy_2/\mathrm d\tau$：**恒等，成立**

我先钉死流的口径（这一步 r8 已经踩过坑，值得再写一遍）：`r13_corner_cert.py` 的 `flow()` 里 `out[a] = κ_GΣμ_qπ_aD_{qa}/σ_q`，`mF = Σπ_a·out[a] = ⟨π²,Φ⟩`，返回 `π_a(out[a]−mF)`，即
$$\dot\pi_a=\pi_a\bigl(\pi_a\Phi_a-\langle\pi^2,\Phi\rangle\bigr),\qquad \Phi_a=\kappa_G\sum_q\mu_q\frac{r_{qa}-\bar r_q}{\sigma_q}.$$
这是 $\pi^2$ 口径（不是 §13.0 字面的 $\langle\Phi\rangle_\pi$）。我另算：$\langle\Phi\rangle_\pi=0$ 精确成立（$10^{-49}$），而 $\langle\pi^2,\Phi\rangle\ne0$——**两种口径是不同的流**，13.21 与代码用的是 $\pi^2$ 口径。用这个口径我独立重推 13.21 的闭式，与代码逐位相同（`corner1.py` check C：$\varepsilon=10^{-6},y=10^{-4}$ 处 $2.248609295\times10^{-9}$ 三方一致）。

然后直接对拍（`final_table.py`，精确流 vs 13.24 的分解式）：

| $\varepsilon$ | $y_2$ | 精确流 $\rho$ | 13.24 公式 | 相对偏差 |
|---|---|---|---|---|
| $0$ | $10^{-6}$ | 0.2249986078160807 | 同 | $2.2\times10^{-40}$ |
| $0$ | $1/128$ | 0.2143379800909065 | 同 | $2.2\times10^{-40}$ |
| $10^{-4}$ | $10^{-5}$ | 0.2249973288136017 | 同 | $1.7\times10^{-44}$ |
| $10^{-3}$ | $1/128$ | 0.2144467287927911 | 同 | $1.9\times10^{-43}$ |
| $10^{-2}$ | $10^{-3}$ | 0.2247397650313921 | 同 | $9.6\times10^{-43}$ |
| $1/16$ | $10^{-6}$ | 0.2323775755183503 | 同 | $1.9\times10^{-42}$ |
| $1/16$ | $10^{-3}$ | 0.2309575100161109 | 同 | $1.9\times10^{-42}$ |
| $1/16$ | $1/128$ | 0.2214702075844222 | 同 | $1.9\times10^{-42}$ |

$\varepsilon$ 从 0 扫到 $\varepsilon_\star$、$y_2$ 从 $10^{-6}$ 扫到 $\delta_\star$，全部 20 位吻合。**① 通过，而且是这一轮质量最高的一段工程。**

$\Delta Q_q/y_2$ 的整除我手推核过：$D_0^2-Q_q=y_2[-2(1-\varepsilon)\Delta_{q,1}\delta-\delta^2(1-\varepsilon y_2)]$（$\delta=\Delta_{q,2}-\Delta_{q,1}$），与代码 `c0+c1*Y` 的 $(D_1^2-D_2^2+2\varepsilon D_1\delta)+\varepsilon\delta^2y$ 恒等 ✓。

### 2.2 ② 100 盒覆盖：**精确**

`n_eps=n_y=10`，边为 $i/160$、$j/1280$；10×10 个闭矩形**无缝且无重叠**地铺满 $[0,\frac1{16}]\times[0,\frac1{128}]$，端点都取到（$y=0$ 那一行不触发除零，因为形式无相消）✓。

### 2.3 ③ `isqrt` 外向取整：**方向正确**

$\sqrt{m/n}=\sqrt{mn}/n$，`lo_of` 取 $\lfloor\sqrt{mn\,10^{2p}}\rfloor/(n10^p)\le$、`hi_of` 取 $(\lfloor\cdot\rfloor+1)/(n10^p)\ge$，两端各差 $<10^{-40}$，方向都对。我另做**抽样soundness 检验**（`corner6.py` B）：对 100 个盒每盒采 16 个内点，**没有**任何采样点落在区间下界之下；最紧的盒（右上角 $(9,9)$）下界比采样最小值低 3.9%。区间包含是真的。

### 2.4 ④ $\varepsilon_\star=1/16$ 够不够：**够，但"$y_2$ 此后严格增"这一步少一句话**

`13.9′` 的 $\omega$-极限部分确实无条件给 $\varepsilon\to0$（r8 已核，我同意）。所以"取 $t$ 大使 $\varepsilon\le\varepsilon_\star$、$y_2\le\delta_\star$"没毛病。**但 13.24 只在盒内给下界**：若轨迹从 $\varepsilon=1/16$ 的边界往上跑出去，$y_2$ 可以在 $\{y_2\le1/128\}$ 内回落，trap 论证就不闭合。缺的一句是"**$\varepsilon$ 在盒内单调不增**"，即 $\Lambda\ge0$ 于 $D_\star$。我算了（`corner5.py`）：

$$
\Lambda\big|_{\varepsilon=1/16}=8.3312\times10^{-3}\,y_2+O(y_2^2)>0,\qquad \min_{D_\star}\Lambda=0\ (\text{只在 }y_2=0),
$$

网格最小 $-1.1\times10^{-41}$（浮点零）。于是 $\dot\varepsilon=-\varepsilon^{3/2}\Lambda\le0$，trap 闭合：$\varepsilon\le1/16$ 永续，$y_2$ 严格增直到越过 $1/128$，而**回落**需要 $y_2=1/128$ 处 $\dot y_2\le0$，与 13.24 矛盾。**补 3 行即可，结论不变。**

### 2.5 ⑤ 下界损失：**问题里的基准取错了**

真值不是 $9/40=0.225$。$0.225$ 是 $(\varepsilon,y_2)\to(0,0)$ 的**角点极限**；盒上的真下界在 $(\varepsilon,y_2)=(0,1/128)$：

$$
\inf_{D_\star}\rho=0.2143379801\qquad(\text{我 81×400 网格 + 对角点高精度复核}).
$$

所以正确的对照是 $0.2065365/0.2143380=0.9636$，**下界损失 3.6%**（盒宽 $\Delta y=1/1280$，$\rho$ 在该处对 $y$ 的斜率约 $-0.13$，$\Rightarrow 1.0\times10^{-4}$ 的量级损失… 实际 3.6% 主要来自 $D_q$ 的区间宽度，合理）；对阈值 $1/5$ 的余量是 **3.27%**。两个数都健康，只是别拿 $0.225$ 当基准（差 5%）。

**M1 总评：通过。** 这是本项目第一条"由机器可复核的有限计算闭合一个分析缺口"的引理，而且真把 13.9″ 变成了无条件定理。附带三个小修：docstring 里 `eps_* = 1/4` 是旧的（代码与 13.24a 都是 $1/16$）；`rho_exact` 那段注释"the factor sqrt(eps) is the time change"对但读起来容易误以为分母多一个 $\varepsilon$（实际 `(v2-y2(v1+v2))` 已经是 $\varepsilon\dot y_2$，除以 $\varepsilon$ 恰好抵消）；补 §2.4 那句 $\Lambda\ge0$。

---

## 3. 定理 17.8-A：判据对，定理陈述错

### 3.1 ① 判据推导：**正确，但它不是"存在平衡点"的判据**

我自己重推：图上平衡条件 $y_bh_b=\langle y^2,h\rangle=:\lambda$ 每个 $b$，$h_b=\kappa_G(\mu_a-\mu_b/\sqrt{y_b})$，令 $v_b=\sqrt{y_b}$ 得 $\mu_av_b^2-\mu_bv_b=\tilde\lambda$ ✓。$F(\tilde\lambda)=\sum v_b^2=1$，$F$ 严格增（$v_b'=1/\sqrt{\mu_b^2+4\mu_a\tilde\lambda}>0$），$F(0)=\|\mu_{-a}\|_2^2/\mu_a^2$ ⟹ 根存在唯一 $\iff\mu_a^2>\sum_{b\ne a}\mu_b^2$ ✓。数值验证（`onehot.py`，5 组 $(K,\mu)$）：残差 $\max|\dot y|\le7\times10^{-43}$，$\tilde\lambda$ 用二分求出后 $F=1$ 到 15 位 ✓。

**关键区分（这是问题里点名要判的）**：

- **"存在 $\Lambda>0$ 的内部平衡点 $\iff\mu_a^2>\sum\mu_b^2$" — 真。** 证明只需补一句：$\tilde\lambda>0$ ⟹ 每个 $y_b>\mu_b^2/\mu_a^2$（正根唯一）⟹ $1>\sum\mu_b^2/\mu_a^2$；反之 17.8-A 已给。
- **"存在内部平衡点 $\iff\mu_a^2>\sum\mu_b^2$" — 假。** $\tilde\lambda<0$ 时二次方程两根之积 $-\tilde\lambda/\mu_a>0$，**两个正根**，多出来的平衡点族完全可能。

**反例（我的，精确）**：$K=3$、$\mu=(0.1,0.45,0.45)$、$y=(\frac12,\frac12)$。此时 $w_1=w_2=0.1\cdot\frac12-0.45\cdot\frac1{\sqrt2}=-0.2682$ 相等 ⟹ 平衡；$\mu_a^2=0.01$，$\sum_{b\ne a}\mu_b^2=0.405$，判据严
