import io, sys

p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()
ok = True


def rep(old, new, tag):
    global s, ok
    if old in s:
        s = s.replace(old, new, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


rep(r"（旧形式 $\dot\pi_1/\varepsilon+\pi_1\dot\pi_0/\varepsilon^2$ 有 $O(\varepsilon^{-3/2})$ 项相消到 $O(\sqrt\varepsilon)$——这正是 $C_1$ 被压到 $1.39\times10^4$ 的原因。）",
    r"（旧形式 $\dot\pi_1/\varepsilon+\pi_1\dot\pi_0/\varepsilon^2$ 有 $O(\varepsilon^{-3/2})$ 项相消到 $O(\sqrt\varepsilon)$——这正是盒界被压到 $10^4$ 的原因。）",
    "去 1.39")

rep(r"""$R$ 有**显式闭式** $R(0,y)$（见脚本），采样 $\sup|R|=\mathbf{5\times10^{-4}}$（旧盒界 $1.39\times10^4$，**收紧 $3\times10^{7}$ 倍**）⟹ $\varepsilon_1=\frac{\kappa_Gc}{4\sup|R|}\approx\mathbf{0.15}$（旧 $10^{-8}$）、$\varepsilon_0=\min(\varepsilon_1,\frac{\lambda_0}{4\mu_a})\approx0.15$。**诚实标注**：$5\times10^{-4}$ 是采样上确界，严格包需对 $R$ 在 $s$ 上做均值型处理（$R(0,y)$ 已闭式，是纯记账）。""",
    r"""$R$ 有**显式闭式** $R(0,y)$（见脚本），采样 $\sup|R|=\mathbf{5\times10^{-4}}$。**（第三十三轮撤回旧盒界）** $C_1=1.39\times10^4$ 那次计算用了**错误的根式区间**（$y^{3/2}$ 被算成 $y^{3/4}$，已修），修正后 $C_1=3.136\times10^4$——比原来的更松，说明"对 $\mathcal L'$ 与 $r_1$ 分别取盒再相乘"这条路从一开始就不可用；该路已由 17.8-I 的精确恒等式取代（$M_\Theta\le0.104527$、$\varepsilon_1=0.4103$，严格证书）。""",
    "撤回 C1")

rep(r"""| 脚本 | `experiments/r25_t3_cert.py`（exit $0$：§0 角点值 $+$ 唯一零点、§1 无相消形式（数值核验）、§2 覆盖表（$200$ 盒 $+$ 每盒判定方式）、§3 $\inf|\Phi|$、§4 $\varepsilon_1$） |""",
    r"""| 脚本 | `experiments/r25_t3_cert.py`（exit $0$：§0 角点值 $+$ 唯一零点、§1 无相消形式（数值核验）、§2 覆盖表（$200$ 盒 $+$ 每盒判定方式）、§3 $\inf|\Phi|$、§4 $\varepsilon_1$） |
| **7. DAG/计数** | 新增节点 **定理 17.8-I**（tag U，边 17.8-I $\to$ 17.8-A/17.8-C）⟹ **104 标号、无环、unconditional $\mathbf{42}$ $+$ conditional 5、open 5**；主定理计数 $18\to\mathbf{19}$（§8.19 表与 §10 标题同步） |
| **8. 旧盒界的撤回** | 第三十一轮的 $C_1=1.39\times10^4$ 用了错误的根式区间（$y^{3/2}\mapsto y^{3/4}$）；修正后 $C_1=3.136\times10^4$（`r24_tube.py`，exit $0$）。两个数都被 17.8-I 取代（定理不用 $C_1$），此处只作"盒相乘不可用"的记录 |""",
    "§8.34 DAG 行")

if ok:
    io.open(p, 'w', encoding='utf-8').write(s)
    print("written")
else:
    sys.exit(1)
