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


p20 = '/home/ithea/projects/rl/grpo/proof/20-k4-shell.md'
patch(p20, [
    # M1: (20.9) only under (H_Lambda)
    (r"""则 $\Lambda(y)=\kappa_G\bigl(1+S_2\bigr)\bigl(\mu_a-R(y)\bigr)$，故**于整张闭图**""",
     r"""则 $\Lambda(y)=\kappa_G\bigl(1+S_2\bigr)\bigl(\mu_a-R(y)\bigr)$。**若 $\mu_a\ge M_\Lambda$（即 $(H_\Lambda)$）**，则于整张闭图""",
     "M1 前提"),
    # M5: (20.9) Lambda0 -> Lambda0^(M)
    (r"""\boxed{\ \Lambda(y)\ \ge\ \kappa_G\Bigl(1+\frac1m\Bigr)\bigl(\mu_a-M_\Lambda\bigr)\ =:\ \Lambda_0\ }\tag{20.9}""",
     r"""\boxed{\ \Lambda(y)\ \ge\ \kappa_G\Bigl(1+\frac1m\Bigr)\bigl(\mu_a-M_\Lambda\bigr)\ =:\ \Lambda_0^{(M)}\ }\tag{20.9}""",
     "M5 20.9"),
    # M5: (20.14) Lambda0 -> Lambda0^(a), and mathcal eps1 uses it
    (r"""\boxed{\ \Lambda_0:=\kappa_G\frac{K}{K-1}\bigl(\mu_a-\sqrt{1.05}\,\|\mu_{-a}\|_2\bigr),\qquad""",
     r"""\boxed{\ \Lambda_0^{(a)}:=\kappa_G\frac{K}{K-1}\bigl(\mu_a-\sqrt{1.05}\,\|\mu_{-a}\|_2\bigr),\qquad""",
     "M5 20.14"),
    (r"""\varepsilon_1:=\min\Bigl\{\frac12,\ \frac{\Lambda_0}{2M_\Theta}\Bigr\},\qquad
g_0:=\frac{\Lambda_0}{2}.\ }\tag{20.14}""",
     r"""\varepsilon_1:=\min\Bigl\{\frac12,\ \frac{\Lambda_0^{(a)}}{2M_\Theta}\Bigr\},\qquad
g_0:=\frac{\Lambda_0^{(a)}}{2}.\ }\tag{20.14}""",
     "M5 eps1"),
    # E9: drop the "we use numerical M_Lambda" item
    (r"""2. **$M_\Lambda$ 的证书**：本文件用的是数值 $M_\Lambda$。要写成"$[C]$"，需要 $R$ 在闭单纯形上的区间分支定界（$K=4$：$3$ 维；$K=5$：$4$ 维；$R$ 无奇点，比 17.8-I 的 $g$ 证书容易）。**不影响定理的正确性**：用 (20.11)/(20.12) 就完全不需要计算。""",
     r"""2. **$M_\Lambda$ 的证书**：定理 20-A/20-B 的 $\varepsilon_1$ 用 (20.14) 的 $\Lambda_0^{(a)}$（$\sqrt{1.05}$，解析），**不用 $M_\Lambda$**；$M_\Lambda$（数值）只作对照。若要把它也写成证书，需对 $R$ 做区间分支定界（$K=4$：$3$ 维，$R$ 无奇点）。""",
     "E9 第 2 条"),
])

rep = '/home/ithea/projects/rl/grpo/report.md'
patch(rep, [
    # E7: report Lambda0 -> sqrt(1.05)
    (r"""$\varepsilon_1(\mu)=\min\{\frac12,\Lambda_0/(2M_\Theta)\}$，$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-M_\Lambda)$。""",
     r"""$\varepsilon_1(\mu)=\min\{\frac12,\Lambda_0^{(a)}/(2M_\Theta)\}$，$\Lambda_0^{(a)}=\kappa_G\frac{K}{K-1}(\mu_a-\sqrt{1.05}\|\mu_{-a}\|_2)$（显式；$M_\Lambda$ 只作对照）。""",
     "E7"),
])

p17 = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
patch(p17, [
    # E6a: (T2b') Lambda0
    (r"""$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-M_\Lambda)$ | **$\iff(\mathrm H_\Lambda)$**""",
     r"""$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-\sqrt{1.05}\|\mu_{-a}\|_2)$（(20.14) 的显式版；$M_\Lambda$ 只作对照） | **$\iff(\mathrm H_\Lambda)$**""",
     "E6a"),
    # E6b: (T3) row
    (r"""| **未证**（O-1 的核心；`reviews/sage-a5.md` Q1 的 6–8 周路线） |""",
     r"""| **$(\mathrm H_\Lambda)$ 下 $=$ 定理 20-A/20-B**（任意 $K\ge3$，常数显式）；$(H)$-only 仍 open（命题 20-D 的 $(E)$） |""",
     "E6b"),
])

sys.exit(0 if ok else 1)
