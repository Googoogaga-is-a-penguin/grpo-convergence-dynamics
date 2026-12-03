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


rep = '/home/ithea/projects/rl/grpo/report.md'
patch(rep, [
    # 1) §10 merge
    (r"""1. **$|A|=3$ 的整片盆地（第三十三轮，定理 17.8-I；提档核心中的核心）。** one-hot、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（满足 (H4)）下，存在**显式** $\varepsilon_1:=s_{\max}^2=\mathbf{0.366025}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)<\varepsilon_1$ 就有""",
     r"""1. **整片盆地（一条层级：17.8-I / 17.8-J / 20-A/20-B；提档核心中的核心）。** 三层都断言同一形状"$\{1-\pi_a<\varepsilon_1\}$ 整片是盆地 $+$ 速率 $4/\Lambda(y^\star)^2t^2$"，只是范围不同：**(a)** $K=3$、单池 $\mu=(\frac12,\frac3{10},\frac15)$（17.8-I）：$\varepsilon_1=0.366025$（常数最紧）；**(b)** 同一 $\mu$ 的 $\ell_\infty$ 球 $r_\mu=0.06$（17.8-J）：$\varepsilon_1$ 不变、速率随 $\mu$ 变；**(c)** **任意 $K\ge3$、任意 $(\mathrm H_\Lambda)$ 池**（20-A/20-B，**单一假设**）：$\varepsilon_1(\mu)=\min\{\frac12,\Lambda_0/(2M_\Theta)\}$，$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-M_\Lambda)$。所以 (a)(b) 是 (c) 在 $K=3$、单池/小球上的特例，不是三条并列的定理。下面先给 (a) 的证明骨架：one-hot、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（满足 (H4)）下，**显式** $\varepsilon_1:=s_{\max}^2=\mathbf{0.366025}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)<\varepsilon_1$ 就有""",
     "§10 合并"),
    # 2) §1.6 / §1.7 pointers
    (r"""### 1.6 定理 1.4（边界动力学：吹起、$|A|=2$ 的完整刻画、顶点吸引判据；`proof/13`；**第四轮重写**）""",
     r"""### 1.6 定理 1.4（边界动力学：吹起、$|A|=2$ 的完整刻画、顶点吸引判据；`proof/13`；**第四轮重写**）

> **记号（投稿前统一）**：本节的 $\Lambda$ 是**径向**指数 $\Lambda(y)=g(0,\cdot)=\kappa_G\langle y(1+y),h\rangle$，**不是**横截的 $\tilde\lambda$；$\Lambda=3\kappa_G\tilde\lambda$ 只在平衡点成立。见 §17.8.6 的 (T2b′) 与 §17.2 的注。""",
     "§1.6 指针"),
    (r"""### 1.7 定理 1.5（尺度–相关性安全锥；`proof/14`；第三轮修正两处）""",
     r"""### 1.7 定理 1.5（尺度–相关性安全锥；`proof/14`；第三轮修正两处）

> **记号**：$\Lambda$（径向）$\ne\tilde\lambda$（横截）；$g(0,\cdot)\equiv\Lambda(\cdot)$，而 $\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$。见 §17.8.6 的 (T2b′)。""",
     "§1.7 指针"),
])

proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
patch(proof, [
    # 3a) §17.2 note: find the end of the 17.3a note? use the 注 17.3a anchor
    (r"""**注 17.3a（每个角点都是平衡点）**""",
     r"""**注 17.2′（$\Lambda$ 是径向的）** 本文件的 $\Lambda(y)$ 指**径向**指数 $\Lambda(y)=g(0,y)=\kappa_G\langle y(1+y),h\rangle$（$h_c=w_c/\kappa_G$）；它**不是**横截的 $\tilde\lambda$。两者由 $g(0,y)=3\kappa_G\tilde\lambda(y)-\kappa_G(2y-1)\Phi(y)$ 相连，只在平衡点（$\Phi=0$）相等。17.8-J 里的 $\Lambda_\mu$ 是旧记号，现已统一为 $\Lambda$。

**注 17.3a（每个角点都是平衡点）**""",
     "17.2 注"),
    # 3b) (T2b) row -> (T2b')
    (r"""| **(T2b) 闭图上的一致正界** | $\tilde\lambda\ge\lambda_0>0$ 于**整张闭图** | **(H4) 下已证（推论 17.8-F，显式 $\lambda_0=(K-1)^{-3/4}(\mu_a(K-1)^{-1/4}-\|\mu_{-a}\|_4)$）**；一般 (H) 下**假**（注 17.8-G2 的反例）。**只服务 (T3)**，不是 17.8-G 的传递条件（第二十九轮从 (T2) 拆开；旧表把它当 G 的前提是逻辑错位） |""",
     r"""| **(T2b′) 径向一致正性** | $\Lambda\ge\Lambda_0>0$ 于**整张闭图**，$\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-M_\Lambda)$ | **$\iff(\mathrm H_\Lambda)$**（定理 20-A）；被 $(H4)$ 蕴涵（引理 A，Minkowski 两行）。**这才是 $(T3)$ 需要的量**：$(H)$ 只保证平衡点处 $\Lambda>0$，$(T2b)$ 原文的 $\tilde\lambda$ 在 $(H)$ 下可为负（注 17.8-G2）且与 $(T3)$ 无关 |""",
     "(T2b′）"),
    # 3c) delete the "H4 only for T2b" sentence
    (r"""(H4) 现在只用于 §17.8.6 的 (T2b)（闭图**一致**正性，慢流形管那条路线）。""",
     r"""(H4) 的角色是"$(T3)$ 的手算开关"：$(H4)\Rightarrow(\mathrm H_\Lambda)\Rightarrow(T3)$，**任意 $K$**（引理 A）。""",
     "H4 角色"),
])

# 3d) pointers at the end of 17.8.7 (before 注 17.8-I2')
patch(proof, [
    (r"""**注 17.8-I2′（与 17.8-G/H 的关系）**""",
     r"""**§17.8.8 指针（$\mu$-球）** 17.8-I 对 $\mu$ 的开邻域延拓为 **17.8-J**，见 `proof/19-mu-neighborhood.md`（$r_\mu=0.06$，四个球上界与六顶点锐值）。

**§17.8.9 指针（任意 $K$）** 任意 $|A|=K\ge3$、单一假设 $(\mathrm H_\Lambda)$ 的整片盆地 $+$ 速率是 **定理 20-A/20-B**，见 `proof/20-k4-shell.md`（$M_\Theta$、$\varepsilon_1(\mu)$ 显式；命题 20-C 是 sharpness 反例）。

**注 17.8-I2′（与 17.8-G/H 的关系）**""",
     "17.8.8/9 指针"),
])

# 4) proof/20 |E| note
p20 = '/home/ithea/projects/rl/grpo/proof/20-k4-shell.md'
patch(p20, [
    (r"""与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）""",
     r"""与 `r23_eq_pos.py` 的 $3/7/511$（$K=3/4/10$）。**这些计数是池特定的，不是定理**：$\Lambda_{\min}$ 列的池上恰为 $3/7/15$；取 $\mu$ 均匀（$(H)$ 失败）时 $|E|=\mathbf{10}$、有 $4$ 个内点平衡点、全部 $\Lambda\le0$。引理 20.8 只断言**有限性**；"每层一个"（$|E|=2^{K-1}-1$）不能当结论写""",
     "|E| 池特定"),
])

# 5) r27 last line
p27 = '/home/ithea/projects/rl/grpo/experiments/r27_k4.py'
patch(p27, [
    (r'''    print("  rate constant 4/Lambda(y*)^2 : <= (H) & (H_Lambda)  [E finite + transverse repulsion]")''',
     r'''    print("  rate constant 4/Lambda(y*)^2 : <= (H_Lambda)  [single hypothesis: (H) is automatic, Lemma B]")''',
     "r27 末行"),
])

sys.exit(0 if ok else 1)
