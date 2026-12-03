import io, sys

p = '/home/ithea/projects/rl/grpo/proof/20-k4-shell.md'
s = io.open(p, encoding='utf-8').read()
missing = []


def rep(a, b, tag):
    global s
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        missing.append(tag)
        print("MISS", tag)


# E1a: Lemma A replaces the numerical sup Psi sentence
rep(r"""$y$ 均匀时 $\Psi=m^{1/4}$（$m^{1/3}(1+\frac1m)^{4/3}$ 的 $3/4$ 次方 $=m^{1/4}(1+\frac1m)$，除以 $1+\frac1m$）；数值上 $\sup\Psi=m^{1/4}$（$m=2,3,4,6,9$ 的 $2\times10^4$ 点扫描，相对偏差 $<10^{-3}$，`r27` §S1b）。故""",
    r"""**引理 A（$(H4)\Rightarrow(\mathrm H_\Lambda)$，Minkowski 两行）** 记 $\Psi=\|y^{1/2}(1+y)\|_{4/3}/(1+S_2)$。由 Minkowski 于 $L^{4/3}$ 与 Jensen（$t^{2/3}$ 凹，$\sum y_c=1$）：
$$\|y^{1/2}+y^{3/2}\|_{4/3}\le\Bigl(\sum_c y_c^{2/3}\Bigr)^{3/4}+S_2^{3/4}\le m^{1/4}+S_2^{3/4},$$
$$\Psi\le\frac{m^{1/4}+S_2^{3/4}}{1+S_2}\le m^{1/4}\iff S_2^{3/4}\le m^{1/4}S_2\iff S_2\ge\frac1m,$$
最后一步是幂平均 $S_2\ge(\sum y_c)^2/m=1/m$。故 $\sup\Psi=m^{1/4}$ **是定理**（`r27` §S1c 的 $m=2..6$ 扫描只作核对）。故""",
    "E1 引理 A")

# E1b: theorem 20-B single hypothesis
rep(r"""**定理 20-B** 设 $|A|=K\ge3$、one-hot 族、$(\mathrm H_\Lambda)$ 与 $(H)$ 同时成立（$(H4)$ 同时蕴涵两者：$(H4)\Rightarrow(\mathrm H_\Lambda)$ 见注 20.3，$(H4)\Rightarrow(H)$ 见推论 17.8-F 第 3 条），$\varepsilon_0<\varepsilon_1$。则""",
    r"""**定理 20-B** 设 $|A|=K\ge3$、one-hot 族、$(\mathrm H_\Lambda)$ 成立（**$(H)$ 自动**，引理 B；$(H4)\Rightarrow(\mathrm H_\Lambda)$ 见引理 A），$\varepsilon_0<\varepsilon_1$。则""",
    "E1 20-B 单假设")

# E1c: Lemma B replaces the 20.B1 gap
rep(r"""数值上 $(\mathrm H_\Lambda)\Rightarrow(H)$（§20.8，$m=2$ 上 $1224/1224$、$K=4,5,10$ 上 $0$ 反例），若能证这件事，$(T3)_{K\ge4}$ 就变成单假设定理；本文件不证它。""",
    r"""**这一步现在有证明了。引理 B（$(\mathrm H_\Lambda)\Rightarrow(H)$，一行）** 取 $y_c=\mu_c^2/\|\mu_{-a}\|_2^2$（$c\ne a$）。则 $\sqrt{y_c}=\mu_c/\|\mu_{-a}\|_2$、$S_2=\sum_c\mu_c^4/\|\mu_{-a}\|_2^4$，代入 $R$：
$$R(y)=\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^3}\Big/\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^4}=\|\mu_{-a}\|_2,$$
故 $M_\Lambda\ge\|\mu_{-a}\|_2$，$\mu_a>M_\Lambda\Rightarrow(H)$。六池残差 $\le5.6\times10^{-17}$（`r27` §S1c）。**因此 $(T3)_{K\ge4}$ 是单假设定理。**""",
    "E1 引理 B")

# E2a: 注 20.5 numbers
s = s.replace(r"""（$K=3,4,5$ 的 $6$ 个池上最小特征值 $0.109$–$0.213$，`r27` §S3）""",
              r"""（统一归一化下 $H_{\tan}\in[0.1088,\,0.1821]$，`r27` §S3）""", 1)

# E2b: 6.324 / 5.89
s = s.replace(r"""即 $\varepsilon$ **先涨 $6.3\%$**，随后才回落（`r27` §S7）。""",
              r"""即 $\varepsilon$ **先涨 $6.324\%$**（从 $y^{(0)}$ 出发；从 $(0.6,0.25,0.15)$ 出发是 $5.89\%$），随后才回落（`r27` §S7）。""", 1)
s = s.replace(r"""从 $\varepsilon_0=10^{-4}$、$y_0\propto(0.6,0.25,0.15)$ 出发，$\varepsilon$ 先涨 $6.3\%$、随后 $\to0$，且""",
              r"""从 $\varepsilon_0=10^{-4}$、$y_0\propto(0.6,0.25,0.15)$ 出发，$\varepsilon$ 先涨 $5.89\%$、随后 $\to0$，且""", 1)

# E2c: table value
s = s.replace(r"**−0.002818**", r"**−0.002902**", 1)

# E2d: K=3 counterexample replaces Z=empty
rep(r"""对 $K=3$ 这一步是空的（$Z=\varnothing$，因为 $(\mathrm H_\Lambda)\Leftarrow(H)$，$m=2$ 上数值 $1224/1224$）。""",
    r"""**这个缺口在 $K=3$ 也非空**（旧稿"$Z=\varnothing$"是错的）：$\mu=(0.426,0.374,0.200)$ 满足 $(H)$（余量 $+1.6\times10^{-3}$），但 $\min_y\Lambda=-8.566\times10^{-4}<0$（$y=0.70332$），$\sup M_\Lambda/\|\mu_{-a}\|_2=1.0104>1$（$m=2$）。故 $(H)\Rightarrow(\mathrm H_\Lambda)$ 在 $K=3$ 就假；$(H_\Lambda)$ 至多比 $(H)$ 强 $1.0\%/1.41\%/1.53\%/1.63\%$（$m=2,3,4,6$）。旧的 $1224/1224$ 测的是反方向（引理 B）。""",
    "E2 K=3 反例")

# E2e: |E| pool-specific
rep(r"""与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）""",
    r"""与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）。**这些计数是池特定的，不是定理**：$\mu$ 均匀时 $|E|=\mathbf{10}$、有 $4$ 个内点平衡点、全部 $\Lambda\le0$；引理 20.8 只断言**有限性**，"每层一个"不能当结论""",
    "E2 |E|")

io.open(p, 'w', encoding='utf-8').write(s)
print("written; missing:", missing)
sys.exit(0 if not missing else 1)
