import io, sys

ok = True
p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---------- §8.36 item 3 : the g certificate
rep(r"""| **3. 新常数** | $16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒（旧值只分 $1$ 个 $s$-盒，松在 $s$ 维）：$s_{\max}=0.6053$（$\varepsilon\le0.36633$）、$\sup M_\Theta\le\mathbf{0.117526}$、$\varepsilon_1=\frac{(2/3)(0.064302)}{0.117526}=\mathbf{0.3648}<0.36633$ ✓（断言 `eps1 <= s_max^2`）；$g$ 的数值下确界 $0.0907$（$121\times400$ 网格），取 $g_0=0.085$ 留 $6.7\%$ 余量。**$g_0$ 是全文最后一个数值常数**（严格区间证书见 §9.0c 下一步） |""",
    r"""| **3. 新常数（第三十七轮更新）** | $16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒：$s_{\max}=\mathbf{0.605}$（$\varepsilon\le\mathbf{0.366025}$）、$\sup M_\Theta\le\mathbf{0.117505}$、$\varepsilon_1=\frac{(2/3)(0.064302)}{0.117505}=\mathbf{0.364816}<0.366025$ ✓（断言 `eps1 <= s_max^2`）。$g$ 的区间证书（无相消 8 项形式）：$16\times200\to0.059393$、$32\times200\to0.073970$、$128\times200\to0.085100$、$256\times400\to\mathbf{0.087923}$（真值 $0.090750$），取 $g_0=\mathbf{0.087}$ |""",
    "§8.36 常数")

# ---------- §8.36 closing : back to U
rep(r"""**这一轮的口径**：17.8-I = "$|A|=3$、one-hot、$\mu=(\frac12,\frac3{10},\frac15)$、$\varepsilon<\mathbf{0.3648}$ ⟹ 对**任意**初值 $\pi\to e_a$、$1-\pi_a\sim\mathbf{201.7}/t^2$"。证明不依赖 $\dot{\mathcal L}\le0$；唯一非区间常数是 $g_0$（网格下确界 $0.0907$，取 $0.085$）。**因此 DAG 把 17.8-I 标 `C`**（条件 = $g\ge0.085$ 于盒内），计数变成 **unconditional 41 $+$ conditional 6**——区间证书做出来后改回 `U` 即可（§9.0c 的第一步）。""",
    r"""**这一轮的口径**：17.8-I = "$|A|=3$、one-hot、$\mu=(\frac12,\frac3{10},\frac15)$、$\varepsilon<\mathbf{0.3648}$ ⟹ 对**任意**初值 $\pi\to e_a$、$1-\pi_a\sim\mathbf{201.7}/t^2$"。证明不依赖 $\dot{\mathcal L}\le0$；$g_0$ 现在**也是区间证书**（$256\times400$，$0.087923$，取 $0.087$）。**DAG 已把 17.8-I 改回 `U`**，计数 **unconditional 43 $+$ conditional 5**。""",
    "§8.36 U")

# ---------- §8.19 counts / table
rep(r"（**unconditional 41 $+$ conditional 6**；`推论 17.8-F` 因挂 (H4) 与 **17.8-I**（条件 = $g\ge0.085$ 的网格证书）归入 conditional）",
    r"（**unconditional 43 $+$ conditional 5**；`推论 17.8-F` 因挂 (H4) 归入 conditional）",
    "§8.19 counts")
rep(r"**主定理的计数见下面这张表（18 / 4 / 5）**", r"**主定理的计数见下面这张表（19 / 3 / 5）**", "§8.19 表计数")
rep(r"其中进入 curated 状态表的节点 $46$ 个", r"其中进入 curated 状态表的节点 $48$ 个", "节点数 46->48")
rep(r"| **无条件已证** | **18**（+ 若干推论/引理） |", r"| **无条件已证** | **19**（+ 若干推论/引理） |", "无条件 18->19")
rep(r"| **条件已证** | 4 | 13.15′（(a)）、13.15″（(a)+(c)）、16.5（对称初值）、**17.8-I**（$|A|=3$、one-hot：$\varepsilon<0.3648$ 的整片图表，任意初值；**条件 = $g\ge0.085$ 于盒内**，网格下确界 $0.0907$，区间证书待做；§8.36） |",
    r"| **条件已证** | 3 | 13.15′（(a)）、13.15″（(a)+(c)）、16.5（对称初值） |",
    "条件行 4->3")
rep(r"、**13.26（M6-1，第二十六轮升级，§8.28）**", r"、**17.8-I（$|A|=3$；$g\ge0.087$ 的 $256\times400$ 区间证书，§8.36）**、**13.26（M6-1，第二十六轮升级，§8.28）**", "无条件行加 17.8-I")

# ---------- §10 title
rep(r"## 10. 一页摘要（按当前 18 条无条件主定理 + 4 条条件定理写）", r"## 10. 一页摘要（按当前 19 条无条件主定理写）", "§10 title")

# ---------- §8.34 row 9 false inequality
rep(r"""**第三十四轮又改成不动点**（$s_{\max}=0.5611$、$\varepsilon\le0.3149$、$\varepsilon_1=0.364751<0.3149$ ✓），最终值与迭代表见 §8.35 的 P0-1；本行的 $0.56$ 是中间版本""",
    r"""**第三十四轮又改成不动点**（当轮 $s_{\max}=0.5611$、$\varepsilon\le0.314833$、$\varepsilon_1=0.311749$ ✓；第三十七轮 $s_{\max}=0.605$、$\varepsilon_1=0.364816\le0.366025$ ✓，见 §8.36），本行的 $0.56$ 是中间版本""",
    "§8.34 行 9")

# ---------- §8.34 banner values
rep(r"""（当轮的值是 $M_\Theta=0.137315$、$\varepsilon_1=0.3117$，只分了 $1$ 个 $s$-盒且依赖后来被证伪的 $\dot{\mathcal L}\le0$）""",
    r"""（当轮的值是 $M_\Theta=0.137315$（对应 $\varepsilon_1=0.31219$；第三十四轮 $M_\Theta=0.137507$ 给 $0.311749$），只分了 $1$ 个 $s$-盒且依赖后来被证伪的 $\dot{\mathcal L}\le0$）""",
    "§8.34 banner")

# ---------- §8.35 P0-1 : 0.3149 -> 0.314833
rep(r"""$s_{\max}=0.5611$（$\varepsilon\le0.3149$）""", r"""$s_{\max}=0.5611$（$\varepsilon\le0.314833$）""", "P0-1 0.3149")

# ---------- :1365 citation
s = s.replace(r"$2.7\times10^{-51}$", r"$1.67\times10^{-51}$")

# ---------- H4 constant
s = s.replace("0.37326", "0.373208")

io.open(p, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
