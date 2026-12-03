import io, sys

ok = True
p = '/home/ithea/projects/rl/grpo/proof/20-k4-shell.md'
s = io.open(p, encoding='utf-8').read()


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---- Lemma A : replace the numerical sup Psi claim
rep(r"""$y$ 均匀时 $\Psi=m^{1/4}$（$m^{1/3}(1+\frac1m)^{4/3}$ 的 $3/4$ 次方 $=m^{1/4}(1+\frac1m)$，除以 $1+\frac1m$）；数值上 $\sup\Psi=m^{1/4}$（$m=2,3,4,6,9$ 的 $2\times10^4$ 点扫描，相对偏差 $<10^{-3}$，`r27` §S1b）。故""",
    r"""**引理 A（$(H4)\Rightarrow(\mathrm H_\Lambda)$，Minkowski 两行；替换掉原先的数值扫描）** 记 $\Psi=\|y^{1/2}(1+y)\|_{4/3}/(1+S_2)$。由 Minkowski 于 $L^{4/3}$ 与 Jensen（$t^{2/3}$ 凹，$\sum y_c=1$）：
$$\|y^{1/2}+y^{3/2}\|_{4/3}\le\|y^{1/2}\|_{4/3}+\|y^{3/2}\|_{4/3}=\Bigl(\sum_c y_c^{2/3}\Bigr)^{3/4}+S_2^{3/4}\le m^{1/4}+S_2^{3/4},$$
于是
$$\Psi\le\frac{m^{1/4}+S_2^{3/4}}{1+S_2}\le m^{1/4}\iff S_2^{3/4}\le m^{1/4}S_2\iff S_2\ge\frac1m,$$
最后一步是幂平均 $S_2\ge(\sum y_c)^2/m=1/m$ ✓。故 $\sup\Psi=m^{1/4}$ **是定理，不是数值观察**（`r27` §S1b 的扫描只作核对）。故""",
    "引理 A")

# ---- theorem 20-B : single hypothesis
rep(r"""**定理 20-B** 设 $|A|=K\ge3$、one-hot 族、$(\mathrm H_\Lambda)$ 与 $(H)$ 同时成立（$(H4)$ 同时蕴涵两者：$(H4)\Rightarrow(\mathrm H_\Lambda)$ 见注 20.3，$(H4)\Rightarrow(H)$ 见推论 17.8-F 第 3 条），$\varepsilon_0<\varepsilon_1$。则""",
    r"""**定理 20-B** 设 $|A|=K\ge3$、one-hot 族、$(\mathrm H_\Lambda)$ 成立（**$(H)$ 自动**，引理 B；$(H4)\Rightarrow(\mathrm H_\Lambda)$ 见引理 A），$\varepsilon_0<\varepsilon_1$。则""",
    "20-B 单假设")

# ---- Lemma B : replace the 20.B1 gap
rep(r"""数值上 $(\mathrm H_\Lambda)\Rightarrow(H)$（§20.8，$m=2$ 上 $1224/1224$、$K=4,5,10$ 上 $0$ 反例），若能证这件事，$(T3)_{K\ge4}$ 就变成单假设定理；本文件不证它。""",
    r"""**这一步现在有证明了。** **引理 B（$(\mathrm H_\Lambda)\Rightarrow(H)$，一行）** 取 $y_c=\mu_c^2/\|\mu_{-a}\|_2^2$（$c\ne a$，这是单纯形上的一点）。则 $\sqrt{y_c}=\mu_c/\|\mu_{-a}\|_2$、$S_2=\sum_c\mu_c^4/\|\mu_{-a}\|_2^4$，代入 $R$ 的定义（(20.4)）：
$$R(y)=\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^3}\Big/\frac{\|\mu_{-a}\|_2^4+\sum_c\mu_c^4}{\|\mu_{-a}\|_2^4}=\|\mu_{-a}\|_2,$$
故 $M_\Lambda\ge\|\mu_{-a}\|_2$，于是 $\mu_a>M_\Lambda\Rightarrow\mu_a>\|\mu_{-a}\|_2\iff(H)$（17.8-A）✓。这与 §20.8 的 $1224/1224$ 数值扫描一致（那个扫描测的是**这个方向**；反方向 $(H)\Rightarrow(\mathrm H_\Lambda)$ 是假的，见命题 20-C 与 §20.9 的 $K=3$ 反例）。**因此 $(T3)_{K\ge4}$ 是单假设定理。**""",
    "引理 B")

sys.exit(0 if ok else 1)
