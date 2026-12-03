import io, sys

ok = True
proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
s = io.open(proof, encoding='utf-8').read()

pairs = [
    (r"""且等号 $\iff y(1-y)|\Phi|(\kappa_G|\Phi|-\varepsilon M_\Theta)=0\iff\Phi=0\iff y=y^\star$（$\varepsilon\le\varepsilon_1<1$、$y(1-y)>0$ 于内部）。""",
     r"""且等号 $\iff y(1-y)|\Phi|(\kappa_G|\Phi|-\varepsilon M_\Theta)=0\iff y\in\{0,1\}\cup\{\Phi=0\}=\{0,1,y^\star\}$（$\varepsilon\le\varepsilon_1<1$）。""",
     "等号集"),

    (r"""(3) LaSalle：$\mathcal L$ 在闭图 $[0,1]$ 上连续、下有界，$\frac{d\mathcal L}{d\tau}\le0$ 且等号集 $=\{y^\star\}$，故 $\omega=\{y^\star\}$ ✓。""",
     r"""(3) LaSalle：$\mathcal L$ 在闭图 $[0,1]$ 上连续、下有界、$\frac{d\mathcal L}{d\tau}\le0$。等号集里的两个**边界点** $y=0,1$ 要先排除：由 $\varphi=-\kappa_Gy(w_1-\tilde\lambda)$，$w_1-\tilde\lambda\big|_0=-(\mu_a-\mu_2)=-\frac3{10}<0$、$w_1-\tilde\lambda\big|_1=0$ 且 $\frac{d}{dy}(w_1-\tilde\lambda)\big|_1=-(\mu_a-\mu_1)=-\frac15<0$，故 $y$ 小时 $\dot y\ge c_0y$、$1-y$ 小时 $\dot y\le-c_1(1-y)$，$c_0=\kappa_G(\mu_a-\mu_2)>0$、$c_1=\kappa_G(\mu_a-\mu_1)>0$——**两者都是排斥的**，从 $y(0)\in(0,1)$ 出发的轨道到不了边界。故 $\omega$-集落在开区间 $(0,1)$ 内；在 $(0,1)$ 上等号集 $=\{y^\star\}$，由 LaSalle 得 $\omega=\{y^\star\}$ ✓。""",
     "LaSalle 边界"),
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
old = r"""、等号集 $=\{y^\star\}$，LaSalle 收口"""
new = r"""、等号集（内部）$=\{y^\star\}$ 且边界 $y=0,1$ 排斥，LaSalle 收口"""
if old in s:
    s = s.replace(old, new, 1)
    print("ok §10 等号集")
else:
    ok = False
    print("MISS §10 等号集")
io.open(rep, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
