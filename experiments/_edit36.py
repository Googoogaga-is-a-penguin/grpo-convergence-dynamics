import io, sys

ok = True


def patch(path, pairs):
    global ok
    s = io.open(path, encoding='utf-8').read()
    for old, new, tag in pairs:
        if old in s:
            s = s.replace(old, new)
            print("ok", path.split('/')[-1], tag)
        else:
            ok = False
            print("MISS", path.split('/')[-1], tag)
    io.open(path, 'w', encoding='utf-8').write(s)


# ---------- proof file: rewrite the lemma I1 paragraph and the theorem box/proof step
proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'

patch(proof, [
    (r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.09}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.104527}$$
（`r25_t3_cert.py`：$y$ 分 $200$ 盒、$s\in[0,\frac3{10}]$，用；**无相消**形式""",
     r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.09}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.109129}$$
（`r25_t3_cert.py`：$y$ 分 $200$ 盒、$s$ 取一盒 $[0,\frac3{10}]$；**无相消**形式""",
     "lemma I1 数值"),

    (r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064337}{0.104527}=\mathbf{0.4103}\ }$$""",
     r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.109129}=\mathbf{0.3928}\ }$$""",
     "定理框"),

    (r"""故 $|\Phi|$ 在**整个** $\{|y-y^\star|\ge\frac1{10}\}$（**含两角点**）上 $\ge0.064337$。""",
     r"""且 $|\Phi|$ 在**整个** $\{|y-y^\star|\ge\frac1{10}\}$（**含两角点**）上 $\ge\mathbf{0.064302}$（区间证书：把该集合放大成有理集 $\{|y-y_s|\ge\frac1{10}-10^{-9}\}$（$y_s$ 是 $y^\star$ 的 $10^{-15}$ 有理近似，放大后的集合包含原集合），分 $6000$ 个有理盒，每盒取 $\Phi$ 的区间包围到 $0$ 的距离，下确界即得）。""",
     "证明 (1)"),
])

# ---------- report: global number refresh
rep = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(rep, encoding='utf-8').read()
for a, b in [("0.104527", "0.109129"), ("0.410337", "0.392817"),
             ("0.4103", "0.3928"), ("0.064337", "0.064302")]:
    n = s.count(a)
    s = s.replace(a, b)
    print("report", a, "->", b, "count", n)
io.open(rep, 'w', encoding='utf-8').write(s)

# ---------- dag status note
dag = '/home/ithea/projects/rl/grpo/experiments/r17_dag.py'
s = io.open(dag, encoding='utf-8').read()
s2 = s.replace("{eps<=0.4103}", "{eps<=0.3928}").replace("sup M_Theta<=0.104527", "sup M_Theta<=0.109129")
print("dag changed:", s != s2)
io.open(dag, 'w', encoding='utf-8').write(s2)

sys.exit(0 if ok else 1)
