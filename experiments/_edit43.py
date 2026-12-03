import io, sys

p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()
ok = True


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---- global number refresh
for a, b in [("0.311749", "0.364751"), ("0.137507", "0.117526"), ("0.3117", "0.3648")]:
    n = s.count(a)
    s = s.replace(a, b)
    print("num", a, "->", b, n)

# ---- abstract: replace the LaSalle sentence
rep(r"""证明不用 P–B、不用锥、不用管：精确恒等式 $\dot y=\varepsilon y(1-y)\Psi$ 使耗散与余项中的 $y(1-y)$ 自动约掉，$|\Phi|$ 在角点不退化（$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$），LaSalle 一步收口——这是全文唯一"对任意初值、无锥无管"的原流全局结论。""",
    r"""证明不用 P–B、不用锥、不用管，**也不是用 $\dot{\mathcal L}\le0$**（那条对任何 $\varepsilon>0$ 都假：$\varepsilon$ 的余项在 $y^\star$ 附近压过 $\Phi^2$，`review-r15` 用 $\varepsilon=0.1,y=0.61$ 给出 $+8.98\times10^{-8}$）。用的是两条**积分**事实：$\dot\varepsilon_\tau=-\varepsilon^2g$（$g\ge0.085$ 于证书盒内）给 $\int\varepsilon^2d\tau<\infty$；用 $2ab\le a^2+b^2$ 吸收余项得 $\int y(1-y)\Phi^2d\tau<\infty$，于是 $\Phi(y(\tau))\to0$、$y\to y^\star$；速率由 $\frac{d}{dt}\varepsilon^{-1/2}\to\frac12\Lambda(y^\star)$ 给出。这是全文唯一"对任意初值、无锥无管"的原流全局结论。""",
    "摘要 LaSalle")

# ---- §10 item 1
rep(r"""证明只用两个事实：$\dot y=\varepsilon y(1-y)\Psi$（精确恒等式）、$\Theta(0,y)=-\kappa_G\Phi$，于是 $\frac{d\mathcal L}{d\tau}\le-\frac{y(1-y)}2|\Phi|[\kappa_G|\Phi|-\varepsilon M_\Theta]\le0$、等号集（内部）$=\{y^\star\}$ 且边界 $y=0,1$ 排斥，LaSalle 收口——**不用 P–B、不用指标定理、不用锥、不用管**。$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$ 保证角点不退化（$y(1-y)$ 在耗散项与余项里是同一因子，自动约掉）。""",
    r"""证明**不用** $\dot{\mathcal L}\le0$（对任何 $\varepsilon>0$ 都假），而是：$\dot\varepsilon_\tau=-\varepsilon^2g$（$g\ge0.085$）⟹ $\int\varepsilon^2d\tau<\infty$；再用 $2ab\le a^2+b^2$ 把 $O(\varepsilon)$ 余项吸收一半 ⟹ $\int y(1-y)\Phi^2d\tau<\infty$ ⟹ $\Phi(y(\tau))\to0$；$y=0,1$ 由 $\Theta(0,0)=\frac15>0$、$\Theta(0,1)=-\frac2{15}<0$ 排斥 ⟹ $y\to y^\star$；速率 $\frac{d}{dt}\varepsilon^{-1/2}\to\frac12\Lambda(y^\star)$。**不用 P–B、不用指标定理、不用锥、不用管**。""",
    "§10 主张 1")

# ---- "strongest five" item 1
rep(r"""$\varepsilon<0.3648$ 的**整片**图表都是 $e_a$ 的盆地，速率 $4/(\Lambda^2t^2)$，LaSalle 一步到位，不用 P–B""",
    r"""$\varepsilon<0.3648$ 的**整片**图表都是 $e_a$ 的盆地，速率 $4/(\Lambda^2t^2)$，积分论证（不是 LaSalle），不用 P–B""",
    "最强五条 ①")

# ---- §8.34 row 4
rep(r"""| **4. 新定理 17.8-I** | $\varepsilon_1=\kappa_G\inf|\Phi|/M_\Theta=\frac{(2/3)(0.064302)}{0.117526}=\mathbf{0.3648}$；任意 $\pi(0)$ 满足 $1-\pi_a(0)<\varepsilon_1$ ⟹ $\pi(t)\to e_a$、$1-\pi_a\sim4/(\Lambda^2t^2)$。证明：比值 $\le-\frac{y(1-y)}2\|\Phi\|[\kappa_G\|\Phi\|-\varepsilon M_\Theta]\le0$、等号集（内部）$=\{y^\star\}$、边界 $y=0,1$ 线性排斥，LaSalle ⟹ $\omega=\{y^\star\}$；在 $y^\star$ 处 $\Lambda>0$ ⟹ $\varepsilon\downarrow0$。**不用 P–B、不用指标定理、不用锥、不用管** |""",
    r"""| **4. 新定理 17.8-I** | **第三十五轮修正**（`review-r15`）：本行原写的 $\dot{\mathcal L}\le0\Rightarrow$ LaSalle 是**错的**（对每个 $\varepsilon>0$ 都有上坡带）。现版本的常数与证明见 **§8.36**：$\varepsilon_1=\mathbf{0.3648}$、$g_0=0.085$、速率 $201.7/t^2$，用 $\int\varepsilon^2+\int y(1-y)\Phi^2$ 的积分论证 |""",
    "§8.34 行 4")

# ---- §8.35 P0-5 / P0-6 rows: mark superseded
rep(r"""| **P0-5** | **等号问题**：陈述改成 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$，并在证明里说明 $\varepsilon=\varepsilon_1$ 时括号在 argmin 点恰为零、LaSalle 等号集会多一个点 | `proof/17-onehot.md` §17.8.7 |""",
    r"""| **P0-5** | **等号问题**：陈述改成 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$（**第三十五轮更新**：整个"括号/LaSalle"论证已作废，严格不等号保留，理由改为 $\varepsilon<\varepsilon_1$ 时证书盒不变且 $g\ge g_0$） | `proof/17-onehot.md` §17.8.7 |""",
    "§8.35 P0-5")

rep(r"""| **P0-6** | **摘要有 17.8-I 了**：新增一段（$\varepsilon_1=0.3648$、任意初值、LaSalle、不用 P–B/锥/管），并加"**阅读顺序**"指针 | `report.md` `## 摘要` 末段 |""",
    r"""| **P0-6** | **摘要有 17.8-I 了**：新增一段（$\varepsilon_1=0.3648$、任意初值、**积分论证**（第三十五轮替换掉 LaSalle）、不用 P–B/锥/管），并加"**阅读顺序**"指针 | `report.md` `## 摘要` 末段 |""",
    "§8.35 P0-6")

io.open(p, 'w', encoding='utf-8').write(s)

# ---- DAG status
q = '/home/ithea/projects/rl/grpo/experiments/r17_dag.py'
t = io.open(q, encoding='utf-8').read()
old = "'|A|=3: {eps<0.3648} 整片图表都是 e_a 的盆地 (任意初值); sup M_Theta<=0.117526 不动点自洽证书; LaSalle + eps 单调'"
new = "'|A|=3: {eps<0.3648} 整片图表都是 e_a 的盆地 (任意初值); sup M_Theta<=0.117526; 积分论证: int eps^2 + int y(1-y)Phi^2; g0=0.085; 速率 201.7/t^2'"
if old in t:
    t = t.replace(old, new, 1)
    print("ok dag")
else:
    print("MISS dag")
io.open(q, 'w', encoding='utf-8').write(t)
sys.exit(0 if ok else 1)
