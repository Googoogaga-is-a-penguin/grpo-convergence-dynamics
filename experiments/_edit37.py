import io, sys

ok = True
proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
s = io.open(proof, encoding='utf-8').read()

pairs = [
    (r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.09}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.109129}$$
（`r25_t3_cert.py`：$y$ 分 $200$ 盒、$s$ 取一盒 $[0,\frac3{10}]$；**无相消**形式""",
     r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.3136}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.137315}$$
（`r25_t3_cert.py`：$y$ 分 $200$ 盒、$s$ 取一盒 $[0,0.56]$，即 $\varepsilon\le0.3136$；**无相消**形式""",
     "lemma I1 数值/范围"),

    (r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.109129}=\mathbf{0.3928}\ }$$""",
     r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.137315}=\mathbf{0.3122}\ }$$
（**自洽性**：$M_\Theta$ 的证书范围是 $\varepsilon\le0.3136$，而 $\varepsilon_1=0.3122<0.3136$——证书覆盖了结论所需的全部 $\varepsilon$；脚本里有断言 `eps1 <= s_max^2`，不成立即 exit $1$。）""",
     "定理框"),
]
for a, b, tag in pairs:
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)
io.open(proof, 'w', encoding='utf-8').write(s)

rep = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(rep, encoding='utf-8').read()
for a, b in [("0.392817", "0.312185"), ("0.3928", "0.3122"), ("0.109129", "0.137315")]:
    n = s.count(a)
    s = s.replace(a, b)
    print("report", a, "->", b, "count", n)
io.open(rep, 'w', encoding='utf-8').write(s)

dag = '/home/ithea/projects/rl/grpo/experiments/r17_dag.py'
s = io.open(dag, encoding='utf-8').read()
s2 = s.replace("{eps<=0.3928}", "{eps<=0.3122}").replace("sup M_Theta<=0.109129", "sup M_Theta<=0.137315")
print("dag changed:", s != s2)
io.open(dag, 'w', encoding='utf-8').write(s2)

sys.exit(0 if ok else 1)
