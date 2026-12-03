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


# ---------- N1 in the abstract
rep(r"""用的是两条**积分**事实：$\dot\varepsilon_\tau=-\varepsilon^2g$（$g\ge0.085$ 于证书盒内）给 $\int\varepsilon^2d\tau<\infty$；用 $2ab\le a^2+b^2$ 吸收余项得 $\int y(1-y)\Phi^2d\tau<\infty$，于是 $\Phi(y(\tau))\to0$、$y\to y^\star$；""",
    r"""用的是两条**积分**事实：$\dot\varepsilon_\tau=-\varepsilon g$（由 $\mathrm d\tau=\sqrt\varepsilon\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g$；$g\ge0.085$ 于证书盒内）给 $\varepsilon\le\varepsilon_0e^{-g_0\tau}$、$\int\varepsilon\,d\tau<\infty$；余项 $O(\varepsilon)$ 有界，故 $\int y(1-y)\Phi^2d\tau<\infty$，于是 $\Phi(y(\tau))\to0$、$y\to y^\star$；""",
    "abstract decay")

# ---------- N1 in §10 item 1
rep(r"""而是：$\dot\varepsilon_\tau=-\varepsilon^2g$（$g\ge0.085$）⟹ $\int\varepsilon^2d\tau<\infty$；再用 $2ab\le a^2+b^2$ 把 $O(\varepsilon)$ 余项吸收一半 ⟹ $\int y(1-y)\Phi^2d\tau<\infty$""",
    r"""而是：$\dot\varepsilon_\tau=-\varepsilon g$（$g\ge0.085$）⟹ $\varepsilon\le\varepsilon_0e^{-g_0\tau}$、$\int\varepsilon\,d\tau<\infty$；$O(\varepsilon)$ 余项有界 ⟹ $\int y(1-y)\Phi^2d\tau<\infty$""",
    "§10 decay")

# ---------- §8.36 item 2 : decay + remove the wrong "int eps diverges"
rep(r"""(i) $\dot\varepsilon_\tau=-\varepsilon^2g$、$g\ge g_0=0.085$ ⟹ $\varepsilon(\tau)\le\varepsilon_0/(1+g_0\varepsilon_0\tau)$、$\int_0^\infty\varepsilon^2d\tau\le\varepsilon_0/g_0$。**注意 $\tau$-时间的衰减是 $\varepsilon^2$（即 $t$-时间的 $\varepsilon^{3/2}$），$\int\varepsilon\,d\tau$ **发散**——审稿的"$\int\varepsilon<\infty$"这一步不成立**；(ii) 用 $2ab\le a^2+b^2$（$\eta=\frac{\kappa_G}4$）：$\frac{d\mathcal L}{d\tau}\le-\frac{\kappa_G}4y(1-y)\Phi^2+\frac{M_\Theta^2}{16\kappa_G}\varepsilon^2$ ⟹ $\int y(1-y)\Phi^2d\tau<\infty$；""",
    r"""(i) 由 $\mathrm d\tau=\sqrt\varepsilon\,\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g$ 得 $\dot\varepsilon_\tau=-\varepsilon g\le-g_0\varepsilon$ ⟹ $\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau}$、$\int_0^\infty\varepsilon\,d\tau\le\varepsilon_0/g_0$（**第三十五轮二次更正**：第一版误写为 $-\varepsilon^2g$，那是把 $\mathrm d/\mathrm d\tau=\sqrt\varepsilon\,\mathrm d/\mathrm dt$ 写反了）；(ii) 余项 $O(\varepsilon)$ 有界：$\frac{d\mathcal L}{d\tau}\le-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{M_\Theta\|\Phi\|_\infty}2\varepsilon$ ⟹ $\int y(1-y)\Phi^2d\tau<\infty$；""",
    "§8.36 item 2")

# ---------- §8.36 item 4 : correct the judgment on Lambda
rep(r"""| **4. 审稿的 $\Lambda_0$ 不能逐点用** | 审稿写"(H4) ⟹ $\Lambda\ge\Lambda_0=0.12694$ 处处 ⟹ $\dot\varepsilon\le-\Lambda_0\varepsilon^{3/2}$"。**逐点是假的**：$g(0.5,0.6)=0.1073<0.12694$（$g$ 在 $s$ 方向下降），且 $\tau$-时间衰减是 $\varepsilon^2$ 不是 $\varepsilon$。正确的替代是 $g_0=0.085$ + Young 吸收；最终速率仍由 $g(0,y^\star)=\Lambda(y^\star)=0.14082$ 给出，与旧稿一致 |""",
    r"""| **4. 审稿的 $\Lambda_0$ 判词（第三十五轮修正）** | 审稿写"(H4) ⟹ $\Lambda\ge\Lambda_0=0.12694$ 处处 ⟹ $\dot\varepsilon\le-\Lambda_0\varepsilon^{3/2}$"。**$\Lambda\ge\Lambda_0$ 本身是对的**（图上 $\inf\Lambda=0.138802>0.12694$）；不严谨的是**用法**：$\Lambda$ 只定义在 $\varepsilon=0$ 的图上，$\varepsilon>0$ 处必须用盒内的一致下界 $g\ge g_0=0.085$（$g$ 在 $s$ 方向下降，$g(0.5,0.6)=0.1073$，与 $\Lambda$ 不是同一个对象）。最终速率仍由 $g(0,y^\star)=\Lambda(y^\star)=0.14082$ 给出 |""",
    "§8.36 item 4")

# ---------- §8.35 P0-1: restore the round-34 values, fix the false inequality
rep(r"""打印 $6$ 轮：$0.300\to0.627\to0.534\to0.568\to0.556\to0.560\to0.559$；最终盒 $s_{\max}=\mathbf{0.5611}$（$\varepsilon\le0.3149$）、$\sup M_\Theta\le\mathbf{0.117526}$、$\varepsilon_1=\mathbf{0.364751}$，断言 `eps1 <= s_max^2`（$0.3648\le0.3149$ ✓），不成立即 exit 1 |""",
    r"""打印 $6$ 轮：$0.300\to0.627\to0.534\to0.568\to0.556\to0.560\to0.559$；**当轮**终盒 $s_{\max}=0.5611$（$\varepsilon\le0.3136$）、$\sup M_\Theta\le0.137507$、$\varepsilon_1=0.311749$，断言 `eps1 <= s_max^2`（$0.3117\le0.3136$ ✓）。**第三十五轮重算**（$16$ 个 $s$-盒、$s_{\max}=0.6053$）给 $\sup M_\Theta\le0.117526$、$\varepsilon_1=0.364751\le0.366329$ ✓，见 §8.36 |""",
    "§8.35 P0-1")

# ---------- §8.35 P0-3: cf is no longer conditional
rep(r"""| **P0-3** | **"sympy 残差 $0$"限定范围**：只有**两条结构性恒等式**（$\dot y=\varepsilon y(1-y)\Psi$、$\Theta(0,y)=-\kappa_G\Phi$）是 sympy 精确核验；cf 改写**不是**——§17.8.7 新增"严格性说明"：cf 恒等目前是 $500$ 点数值吻合 $1.2\times10^{-10}$，**严格性条件于它**，cf-free 证书（对 $D$ 直接做 $s$-分盒 $+$ 零点均值界）列为 §9.0c 下一步 | `proof/17-onehot.md` §17.8.7；`r25_t3_cert.out` §1 自打印该句 |""",
    r"""| **P0-3** | **"sympy 残差 $0$"限定范围**：当轮只把两条结构性恒等式标成 sympy 精确，cf 改写标成"数值吻合"——**第三十五轮已补成精确推导**（引理 17.8-I2：$s\Phi_1,s\Phi_2$ 两行 + 两条有理化恒等式，sympy 残差 $0,0$），"条件于数值恒等式"整段删除，见 §8.36 第 5 项 | `proof/17-onehot.md` §17.8.7；§8.36 |""",
    "§8.35 P0-3")

# ---------- §8.35 closing line
rep(r"""**这一轮的口径**：17.8-I 现在是"$\varepsilon<\mathbf{0.3648}$、**任意初值**、速率 $4/(\Lambda^2t^2)$"，常数来自不动点自洽的区间证书；它唯一未符号化的地方是 cf 改写（数值 $1.2\times10^{-10}$），已在定理前显式声明。""",
    r"""**这一轮的口径**：17.8-I 现在是"$\varepsilon<\mathbf{0.3648}$、**任意初值**、速率 $4/(\Lambda^2t^2)$"，常数来自不动点自洽的区间证书。**第三十五轮更新**：cf 已符号化（§8.36 第 5 项），$\dot\varepsilon$ 的 $\tau$-时间衰减改成 $-\varepsilon g$（§8.36 第 2 项），唯一剩下的数值常数是 $g_0$。""",
    "§8.35 closing")

# ---------- §8.34 row 3: box/constant mismatch
rep(r"""$y$ 分 $200$ 盒、$s\in[0,\frac3{10}]$：$\sup M_\Theta\le\mathbf{0.117526}$（旧采样 $0.08657$，同量级 ✓） |""",
    r"""**当轮** $y$ 分 $200$ 盒、$s$ 一盒 $[0,\tfrac3{10}]$：$\sup M_\Theta\le0.103564$（早期错误例程给过 $0.104527$、采样给过 $0.08657$，均已作废）。**第三十五轮重算**：$16$ 个 $s$-盒、$s\le0.6053$ 给 $0.117526$（见 §8.36） |""",
    "§8.34 row 3")

# ---------- numeric citations
rep(r"（脚本 §1 在 $50$ 位精度下核对：与定义式的最大偏差 $2.7\times10^{-51}$）",
    r"（脚本 §1 在 $50$ 位精度下核对：与定义式的最大偏差 $1.67\times10^{-51}$）",
    "proof 2.7e-51") if False else None

io.open(p, 'w', encoding='utf-8').write(s)

# proof citation fix
q = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
t = io.open(q, encoding='utf-8').read()
t = t.replace(r"与定义式的最大偏差 $2.7\times10^{-51}$", r"与定义式的最大偏差 $1.67\times10^{-51}$", 1)
io.open(q, 'w', encoding='utf-8').write(t)
sys.exit(0 if ok else 1)
