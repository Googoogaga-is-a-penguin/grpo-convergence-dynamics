import io, sys

ok = True
p = '/home/ithea/projects/rl/grpo/proof/19-mu-neighborhood.md'
s = io.open(p, encoding='utf-8').read()


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


rep(r"""| 漂移在整张图表上为正：$\min_y\Lambda(y)>0$ | $0.0685$ | 数值（$800$ 个 $y$ 盒 + 六顶点，区间算术） |
| $\Lambda(y^\star_\mu)>0$（本节的 C5） | $0.0686$ | 证书（宽 $Y$ 的保守） |
| $\inf g>0$（C2） | $0.0703$ | 证书（$48\times100$ 盒） |""",
    r"""| **径向 $\Lambda>0$ 于闭图（$(\mathrm H_\Lambda)$）** | $\mathbf{0.073573}$ | **精确**（$\mu_0>M_\Lambda$）；与 $\inf g>0$ **同一阈值**（$g$ 的下确界在 $s=0$ 层取到，那里 $g=\Lambda$） |
| $\min_y3\kappa_G\tilde\lambda>0$（C5 的 $2\tilde\lambda$ 版） | $0.069058$ | 证书（宽 $Y$ 的保守）；**不是** $g$ 的地板 |
| $\inf g>0$（C2，盒证书） | $0.073573$ | 与 $(\mathrm H_\Lambda)$ 同阈值（不是独立约束） |
| **$(\mathrm H4)$ 球** | $\mathbf{0.060964}$ | **精确**（$m=2$ 的 Hölder；$v_1$ 处余量 $+2.0\times10^{-3}$，$r=0.061$ 就翻号） |""",
    "19.7.3 表")

rep(r"""所以**先耗尽的是漂移率**（$\Lambda$ 型条件），$M_\Theta$ 与 $\inf|\Phi|$ 根本不接近临界""",
    r"""所以**真正的天花板是 $(H)$ 系**：$(H)$ 的精确阈值 $0.075$、$(\mathrm H_\Lambda)$ 的 $0.073573$（只差 $1.9\%$），而 $M_\Theta$ 与 $\inf|\Phi|$ 根本不接近临界""",
    "天花板句")

rep(r"""定理 17.8-J 的球实质上是"$\mu_0$ 的 (H)-邻域"，$r_\mu=0.06$ 距天花板 $0.075$ 有 $20\%$。""",
    r"""定理 17.8-J 的球实质上是"$\mu_0$ 的 $(H)$-邻域"。$r_\mu=0.06$ 的选法有一个**更硬的理由**：它是 $(H4)$ 球上限的 $\mathbf{98.4\%}$（$0.06/0.060964$，$v_1$ 处余量 $+2.0\times10^{-3}$，$r=0.061$ 就翻号）——也就是说，$0.06$ 是**唯一能让整球用手算 $(H4)$ 覆盖**的半径。三档口径：$98.4\%$（$(H4)$）／$81.6\%$（$(\mathrm H_\Lambda)$ 的 $0.073573$）／$80.0\%$（$(H)$ 的 $0.075$）。""",
    "20% -> 三档")

sys.exit(0 if ok else 1)
