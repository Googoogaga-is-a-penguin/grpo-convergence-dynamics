import io, sys

ok = True


def patch(path, pairs):
    global ok
    s = io.open(path, encoding='utf-8').read()
    for a, b, tag in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            print("ok", path.split('/')[-1], tag)
        else:
            ok = False
            print("MISS", path.split('/')[-1], tag)
    io.open(path, 'w', encoding='utf-8').write(s)


proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
patch(proof, [
    # P0-1: the definition of g
    (r"""g(\varepsilon,y):=-\frac{\dot\varepsilon_\tau}{\varepsilon^2}\ \ge\ \mathbf{0.085}=:g_0 .$$""",
     r"""g(\varepsilon,y):=-\frac{\dot\varepsilon_t}{\varepsilon^{3/2}}\ \ge\ \mathbf{0.087}=:g_0 .$$""",
     "P0-1 g 定义"),
    # I1 parenthetical: the interval certificate
    (r"""（`r25_t3_cert.py`：$s_{\max}$ 由**不动点** $s=\sqrt{\varepsilon_1(s)}$ 定出（$0.300\to0.643\to0.595\to0.606\to0.604$，终盒 $0.6053$）；$M_\Theta$ 用 **$16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒**逐盒包围（$M_\Theta$ 的旧值 $0.1375$ 只分了 $1$ 个 $s$-盒，松在 $s$ 维）；$g$ 的下界是 $121\times400$ 网格上的**数值**下确界 $0.0907$，取 $g_0=0.085$ 留 $6.7\%$ 余量——**这是全文最后一个数值常数**；$g$ 的严格区间证书（结构化求值，避开 $y=0,1$ 的角点）列为 §9.0c 的下一步。）""",
     r"""（`r25_t3_cert.py`：$s_{\max}$ 由**不动点** $s=\sqrt{\varepsilon_1(s)}$ 定出（$0.300\to0.643\to0.595\to0.605$，终盒 $s_{\max}=0.605$、$s_{\max}^2=0.366025$）；$M_\Theta$ 用 **$16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒**逐盒包围；$g$ 用**无相消的 8 项形式**（$g=\frac{M}{s}-s[y^2\Phi_1+(1-y)^2\Phi_2]$，代入 $s\Phi_1,s\Phi_2$ 后每项分母 $\ge\sqrt{1-s^2}$）做区间盒证书：$16\times200$ 给 $0.059393$、$32\times200$ 给 $0.073970$、$128\times200$ 给 $0.085100$、$256\times400$ 给 $\mathbf{0.087923}$（真值 $0.090750$），取 $g_0=0.087$（向下取整）。**这是全文最后一个数值常数，现在也是区间证书**。）""",
     "I1 g 证书"),
    # theorem: eps1 and box numbers
    (r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.117526}=\mathbf{0.3648}\ }$$""",
     r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.117505}=\mathbf{0.364816}\ }$$""",
     "定理框"),
    (r"""（**自洽性**：证书盒 $s\le0.6053$ 即 $\varepsilon\le0.36633$，而 $\varepsilon_1=0.3648<0.36633$——证书覆盖结论所需的全部 $\varepsilon$；脚本断言 `eps1 <= s_max^2`。**$\inf|\Phi|$ 只用来给一个保守的 $\varepsilon_1$**：证明本身只需要 $\varepsilon<s_{\max}^2=0.36633$ 这一条，换成它定理照样成立。）""",
     r"""（**自洽性**：证书盒 $s\le0.605$ 即 $\varepsilon\le0.366025$，而 $\varepsilon_1=0.364816<0.366025$——证书覆盖结论所需的全部 $\varepsilon$；脚本断言 `eps1 <= s_max^2`。**$\inf|\Phi|$ 只用来给一个保守的 $\varepsilon_1$**：证明本身只需要 $\varepsilon<s_{\max}^2=0.366025$ 这一条，换成它定理照样成立。）""",
     "定理自洽性"),
])

rep = '/home/ithea/projects/rl/grpo/report.md'
patch(rep, [
    (r"""$\dot\varepsilon_\tau=-\varepsilon g$（由 $\mathrm d\tau=\sqrt\varepsilon\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g$；$g\ge0.085$ 于证书盒内）""",
     r"""$\dot\varepsilon_\tau=-\varepsilon g$（由 $\mathrm d\tau=\sqrt\varepsilon\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g$；$g\ge0.087$ 由 $256\times400$ 盒的区间证书给出）""",
     "摘要 g0"),
    (r"""$\dot\varepsilon_\tau=-\varepsilon g$（$g\ge0.085$）""",
     r"""$\dot\varepsilon_\tau=-\varepsilon g$（$g\ge0.087$，区间证书）""",
     "§10 g0"),
    (r"""**这是全文唯一"对任意初值、无锥无管"的原流全局结论。""",
     r"""**这是 one-hot 族上唯一对整族 $\mu$ 成立的"任意初值、无锥无管"结论**（$120^\circ$ 池的 13.9″ 也是任意初值，但它只覆盖一个池）。""",
     "摘要 唯一"),
    (r"""**17.8-I 排第一**——它是唯一"对任意初值、无锥无管"的原流全局结论）""",
     r"""**17.8-I 排第一**——它是 one-hot 族上唯一对整族 $\mu$ 成立的"任意初值、无锥无管"结论）""",
     "最强五条 唯一"),
])

sys.exit(0 if ok else 1)
