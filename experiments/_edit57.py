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


# ---- 注 20.5 : Fisher-Rao + Sylvester + normalization
rep(r"""在 $y^\star$ 处**切向 Hessian 正定**（$K=3,4,5$ 的 $6$ 个池上最小特征值 $0.109$–$0.213$，`r27` §S3），这与 $\mathcal L$ 在 $y^\star$ 取**极小**、从而成为 Lyapunov 函数一致。而且这个等价是**恒等式级**的：""",
    r"""在 $y^\star$ 处**切向 Hessian 正定**（统一归一化下 $H_{\tan}\in[0.107,\,0.182]$，`r27` §S3；旧稿的 $[0.109,0.213]$ 是另一个未声明的基，已在 §20.8.2 统一），这与 $\mathcal L$ 在 $y^\star$ 取**极小**、从而成为 Lyapunov 函数一致。这个等价有干净的证明，**不需要相似变换**：$\varphi=-2\kappa_G\Pi_y\nabla\mathcal L$ 是 Fisher–Rao 度量下的梯度流（$\Pi_y=\mathrm{diag}(y)-yy^\top$），临界点处 $D\varphi=-\mathrm{Hess}_{\rm FR}\mathcal L$ 自伴，Sylvester 定律给 $\mathrm{Re}\,\sigma(D\varphi|_{\tan})<0\iff H_{\tan}>0$。等价也可写成恒等式（仅作核对）：""",
    "注 20.5")

# ---- §20.7 percentages
rep(r"""即 $\varepsilon$ **先涨 $6.3\%$**，随后才回落（`r27` §S7）。""",
    r"""即 $\varepsilon$ **先涨 $6.324\%$**（从 $y^{(0)}$ 出发；从 $(0.6,0.25,0.15)$ 出发是 $5.89\%$），随后才回落（`r27` §S7）。""",
    "20.7 6.324")
rep(r"""从 $\varepsilon_0=10^{-4}$、$y_0\propto(0.6,0.25,0.15)$ 出发，$\varepsilon$ 先涨 $6.3\%$、随后 $\to0$，且""",
    r"""从 $\varepsilon_0=10^{-4}$、$y_0\propto(0.6,0.25,0.15)$ 出发，$\varepsilon$ 先涨 $5.89\%$、随后 $\to0$，且""",
    "20.7 5.89")

# ---- table value
s = s.replace(r"**−0.002818**", r"**−0.00290**", 1)

# ---- §20.9 item 1 : K=3 counterexample
rep(r"""对 $K=3$ 这一步是空的（$Z=\varnothing$，因为 $(\mathrm H_\Lambda)\Leftarrow(H)$，$m=2$ 上数值 $1224/1224$）。""",
    r"""**这个缺口在 $K=3$ 也非空**（旧稿"$Z=\varnothing$"是错的）：$\mu=(0.426,0.374,0.200)$ 满足 $(H)$（余量 $+1.6\times10^{-3}$），但 $\min_y\Lambda(y)=-8.566\times10^{-4}<0$（$y=0.70332$），且 $\sup M_\Lambda/\|\mu_{-a}\|_2=1.0104>1$（$m=2$）。所以 $(H)\Rightarrow(\mathrm H_\Lambda)$ 在 $K=3$ 就假；$(H_\Lambda)$ 至多比 $(H)$ 强 $1.0\%/1.41\%/1.53\%/1.63\%$（$m=2,3,4,6$）——这不是削弱论文，是把 $99\%$ 的 $(H)$ 区域换成一条能证的假设。（旧的 $1224/1224$ 测的是反方向 $(H_\Lambda)\Rightarrow(H)$，那正是引理 B。）""",
    "20.9 K=3 反例")

# ---- §20.8.2 |E| note
rep(r"""**核验** `r27` §S4 用 (20.16) 逐层枚举：$|E|=3$（$K=3$）、$7$（$K=4$）、$15$（$K=5$），与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）""",
    r"""**核验** `r27` §S4 用 (20.16) 逐层枚举：$|E|=3$（$K=3$）、$7$（$K=4$）、$15$（$K=5$），与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）""",
    "|E| anchor")

sys.exit(0 if ok else 1)
