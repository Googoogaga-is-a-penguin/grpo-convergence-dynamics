import io, sys

ok = True


def patch(path, pairs):
    global ok
    s = io.open(path, encoding='utf-8').read()
    for a, b, tag in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            print("ok", tag)
        else:
            ok = False
            print("MISS", tag)
    io.open(path, 'w', encoding='utf-8').write(s)


proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
patch(proof, [
    # P1: name clash 注 17.8-I2 -> 17.8-I2'
    (r"**注 17.8-I2（与 17.8-G/H 的关系）**", r"**注 17.8-I2′（与 17.8-G/H 的关系）**", "注 I2 改名"),

    # inf|Phi| : = -> >=
    (r"""于是 $\inf|\Phi|=\min\{|\Phi(0)|,\,|\Phi(y^\star-\frac1{10})|,\,|\Phi(y^\star+\frac1{10})|,\,|\Phi(1)|\}$，**argmin 在 $y^\star+\frac1{10}$**（$|\Phi|=0.06434$；其余三点 $0.30,\,0.06483,\,0.20$），与 (i) 的证书一致。""",
     r"""于是 $\inf|\Phi|\ge\min\{|\Phi(0)|,\,|\Phi(y^\star-\frac1{10})|,\,|\Phi(y^\star+\frac1{10})|,\,|\Phi(1)|\}$，**argmin 在 $y^\star+\frac1{10}$**（真值 $0.06434$，证书给 $0.06430156$；其余三点 $0.30,\,0.06483,\,0.20$），与 (i) 的证书一致。""",
     "inf 的 = 改 >="),

    # uniform-in-s boundary repulsion
    (r"""$y=0,1$ **排斥**：$\Theta(0,0)=-\kappa_G\Phi(0)=\frac15>0$、$\Theta(0,1)=-\kappa_G\Phi(1)=-\frac2{15}<0$，故 $y$ 小时 $\dot y\ge cy$、$1-y$ 小时 $\dot y\le-c(1-y)$，轨道到不了边界。""",
     r"""$y=0,1$ **排斥（且对 $s$ 一致）**：由 $s\Phi_1,s\Phi_2$ 两行，$\Theta(s,0)=\kappa_G\sqrt{1-s^2}(\mu_0-\mu_2)>0$、$\Theta(s,1)=\kappa_G\sqrt{1-s^2}(\mu_1-\mu_0)<0$ 对**一切** $s\le s_{\max}$ 成立（$\mu_0-\mu_2=\frac3{10}$、$\mu_1-\mu_0=-\frac15$），故 $y$ 小时 $\dot y\ge cy$、$1-y$ 小时 $\dot y\le-c(1-y)$，轨道到不了边界。""",
     "边界排斥一致版"),

    # tau -> infinity (all time)
    (r"""(2) **$\int y(1-y)\Phi^2$ 有限**：余项是 $O(\varepsilon)$ 且有界，""",
     r"""(1′) **覆盖全时间**：$g$ 在紧盒上连续，故 $g\le g_{\max}<\infty$；由 $\dot\varepsilon_t=-\varepsilon^{3/2}g\ge-\varepsilon^{3/2}g_{\max}$ 得 $\varepsilon(t)\ge\varepsilon_0/(1+\frac{g_{\max}}2\sqrt{\varepsilon_0}\,t)^2$，于是 $\int_0^\infty\sqrt\varepsilon\,dt=\infty$，即 $\tau=\int dt/\sqrt\varepsilon\to\infty$——下面的 $\omega$-极限结论覆盖 $t\to\infty$ 的全时间。
(2) **$\int y(1-y)\Phi^2$ 有限**：余项是 $O(\varepsilon)$ 且有界，""",
     "tau 全时间"),

    # 17.8-H scope: rate only for K=3
    (r"""**推论 17.8-C3**（$=$ 定理 17.8-H：**原流 $\varepsilon>0$ 的盆地定理**） 设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则存在 $e_a$ 在 $\Delta_{K-1}$ 中的邻域 $U$，使任意 $\pi(0)\in U$ 满足 $\pi(t)\to e_a$ 且
$$""",
     r"""**推论 17.8-C3**（$=$ 定理 17.8-H：**原流 $\varepsilon>0$ 的盆地定理**） 设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则存在 $e_a$ 在 $\Delta_{K-1}$ 中的邻域 $U$，使任意 $\pi(0)\in U$ 满足 $\pi(t)\to e_a$；**当 $K=3$ 时**还有（$K\ge4$ 的指数速率需要 (T1) 的统一版本，本文只给收敛）
$$""",
     "17.8-H K=3 速率"),
])

rep = '/home/ithea/projects/rl/grpo/report.md'
patch(rep, [
    # M1: the "whole family mu" overclaim
    (r"""这是 one-hot 族上唯一对整族 $\mu$ 成立的"任意初值、无锥无管"结论（$120^\circ$ 池的 13.9″ 也是任意初值，但它只覆盖一个池）。""",
     r"""这是 one-hot 族上唯一对**整片图表**成立的结论——**对那个显式 $\mu=(\frac12,\frac3{10},\frac15)$**（不是对整族 $\mu$；$120^\circ$ 池的 13.9″ 也是任意初值，但它只覆盖一个池）。""",
     "M1 摘要"),
    (r"""**17.8-I 排第一**——它是 one-hot 族上唯一对整族 $\mu$ 成立的"任意初值、无锥无管"结论）""",
     r"""**17.8-I 排第一**——它是 one-hot 族上唯一对整片图表成立的结论（对那个显式 $\mu$））""",
     "M1 最强五条"),
])

sys.exit(0 if ok else 1)
