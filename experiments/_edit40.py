import io, sys

ok = True
p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()


def rep(a, b, tag, count=1):
    global s, ok
    if a in s:
        s = s.replace(a, b, count)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---------- numbers (final fixed-point values)
for a, b in [("0.137315", "0.137507"), ("0.312185", "0.311749"), ("0.3122", "0.3117")]:
    n = s.count(a)
    s = s.replace(a, b)
    print("num", a, "->", b, n)

# ---------- P1-12 titles
rep("反学习参数锥及渐近吸引盆\n", "反学习参数锥及局部渐近吸引盆\n", "H1 题目")
rep("**反学习参数锥**及**渐近吸引盆***", "**反学习参数锥**及**局部渐近吸引盆***", "§10 题目串")

# ---------- P0-6 + P1-8: abstract paragraph + reading order
rep("**明确不声称**：",
    r"""**$|A|=3$ 的整片盆地（定理 17.8-I，新增；对任意初值）**：one-hot、$r_q=\sigma_qe_q$、(H) 下，$\mu=(\frac12,\frac3{10},\frac15)$ 的显式证书给 $\varepsilon_1=\mathbf{0.3117}$；**任意**内点 $\pi(0)$ 满足 $1-\pi_a(0)<\varepsilon_1$ 都有 $\pi(t)\to e_a$、$1-\pi_a(t)\sim4/(\Lambda(y^\star)^2t^2)$。证明不用 P–B、不用锥、不用管：精确恒等式 $\dot y=\varepsilon y(1-y)\Psi$ 使耗散与余项中的 $y(1-y)$ 自动约掉，$|\Phi|$ 在角点不退化（$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$），LaSalle 一步收口——这是全文唯一"对任意初值、无锥无管"的原流全局结论。

**阅读顺序**：§10 的主张按"族 → 一般判据 → 定量高潮"排；若只读一条，读定理 17.8-I（$|A|=3$ 的整片盆地，$\varepsilon\le0.31$）。

**明确不声称**：""",
    "摘要 17.8-I + 阅读顺序")

# ---------- P1-10 / P1-13: §8.19
rep("**主定理的计数见下面这张表（17 / 3 / 5）**", "**主定理的计数见下面这张表（19 / 3 / 5）**", "17/3/5")
rep("**17.8-C**、**13.26（M6-1，第二十六轮升级，§8.28）**",
    "**17.8-C**、**17.8-G（$\\varepsilon=0$ 的全局定理，$=$ 推论 17.8-C2）**、**13.26（M6-1，第二十六轮升级，§8.28）**",
    "表加 17.8-G")
rep("故无环、全局收敛；", "故无环、**收敛到某个平衡点**（(H) 下为 $y^\\star$）；", "骨架 1")

# ---------- P1-9
rep("| **7. 摘要排序（`sage-a5` Q5）** |", "| **7. §10 主张排序（`sage-a5` Q5）** |", "§8.31 第 7 项标题")

# ---------- P1-7 changelog
rep("新增注 17.3a（平衡点集有限、每个角点必是平衡点）",
    "新增注 17.3a（**每个角点必是平衡点**：$y=e_b$ 给 $w_b=\\tilde\\lambda=\\mu_a-\\mu_b$）；\"平衡点集有限\"**未写**（等 $\\mu$ 时可退化，不声称）",
    "17.3a changelog")

io.open(p, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
