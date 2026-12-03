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


# ---- 0) the notation: Lambda is the radial object, never 2 lambda~
rep(r"""其中 $y^\star_\mu$ 是 $\Phi(\cdot;\mu)$ 在 $(0,1)$ 上的唯一零点、$\Lambda_\mu(y):=3\kappa_G\tilde\lambda(y;\mu)=2\tilde\lambda(y;\mu)$，并且在整个球上**一致地**""",
    r"""其中 $y^\star_\mu$ 是 $\Phi(\cdot;\mu)$ 在 $(0,1)$ 上的唯一零点，$\Lambda(y):=g(0,y;\mu)=\kappa_G[\mu_0(1+S_2)-\sum_b\mu_b\sqrt{y_b}(1+y_b)]$ 是**径向**指数（与 §17.2 的 $\Lambda$ 同一记号；$2\tilde\lambda$ 只在平衡点处与之相等，见注 19.3a），并且在整个球上**一致地**""",
    "定义")

rep(r"""5. **$g$ 在 $s=0$ 的精确恒等式**
$$
g(0,y)=\Lambda_\mu(y)-\kappa_G\,(2y-1)\,\Phi(y;\mu),\qquad\text{故}\qquad g(0,y^\star_\mu)=\Lambda_\mu(y^\star_\mu).
$$""",
    r"""5. **$g$ 在 $s=0$ 的精确恒等式**
$$
g(0,y)=\Lambda(y):=\kappa_G\bigl[\mu_0(1+S_2)-\textstyle\sum_b\mu_b\sqrt{y_b}(1+y_b)\bigr],
$$
且 $\Lambda(y)=3\kappa_G\tilde\lambda(y)-\kappa_G(2y-1)\Phi(y;\mu)$（两个表达式是**同一个**函数；见注 19.3a）。""",
    "第 5 条")

# ---- 1) 注 19.3a : notation correction, not a difference
rep(r"""**注 19.3a（对 17.8-I 的一处措辞更正）** 17.8-I 第 (4) 步写 $g(0,y^\star)=\Lambda(y^\star)$，**只在 $y=y^\star$ 成立**；$g(0,\cdot)$ 与 $\Lambda(\cdot)$ **不是同一个函数**，差 $\kappa_G(2y-1)\Phi(y)$。这条差别在 17.8-I 里无害（那里只在对衡点用），但它是 §19.5 的一个关键提醒：**"$\Lambda>0$ 于整张图表"与"$g$ 在 $s\to0$ 端的下界 $>0$"是两条不同的条件**，后者的阈值略早（数值上 $0.0685$ vs $0.075$）。""",
    r"""**注 19.3a（记号更正，不是两个函数）** 17.8-J 原先写 $\Lambda_\mu:=3\kappa_G\tilde\lambda$，与 §17.2 的 $\Lambda$（径向）**撞名**。统一的写法是：**$\Lambda$ 只指径向** $\Lambda(y)=g(0,y)=\kappa_G\langle y(1+y),h\rangle$；若要点名 $2\tilde\lambda$，写 $3\kappa_G\tilde\lambda$。两者只在平衡点重合（$\Phi(y^\star)=0$）：
$$\Lambda(y)=3\kappa_G\tilde\lambda(y)-\kappa_G(2y-1)\Phi(y),\qquad \Lambda(y^\star_\mu)=3\kappa_G\tilde\lambda(y^\star_\mu).$$
所以定理 17.8-J 的陈述与速率常数不变（它只在 $y^\star_\mu$ 用），变化的只是辅助量：§19.5 的 C5$'$（$0.018345$ 是 $\min_y3\kappa_G\tilde\lambda$，**不是** $g$ 的地板；后者是 $\min_y\Lambda=0.14073$）与 §19.7.3 的第 2/3 行。""",
    "注 19.3a")

# ---- 2) the ball statement
rep(r"""球**外**结论本身失效（§19.7.3）。""",
    r"""球**外**要分清两件事：$r>0.0736$ 时**证明引擎**失效（$(\mathrm H_\Lambda)$ 失败），$r>0.075$ 时**结论本身**才不可能（$(H)$ 失败、$e_a$ 不再吸引）；见 §19.7.3。""",
    "球外")

# ---- 3) lemma 19.8 proof
rep(r"""**证明** $\Lambda=2\tilde\lambda$、$\tilde\lambda=\sum_i\mu_iL_i$ 仿射""",
    r"""**证明** 在 $y=y^\star_\mu$ 处 $\Lambda(y^\star_\mu)=3\kappa_G\tilde\lambda(y^\star_\mu)$（注 19.3a），而 $\tilde\lambda=\sum_i\mu_iL_i$ 仿射""",
    "引理 19.8 证明")

sys.exit(0 if ok else 1)
