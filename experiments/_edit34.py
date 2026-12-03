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


# ---- §8.19 counts
rep(r"第三十一轮后 **103 个标号**", r"第三十三轮后 **104 个标号**", "标号数")
rep(r"**unconditional 41 $+$ conditional 5**", r"**unconditional 42 $+$ conditional 5**", "uncond 计数")
rep(r"| **无条件已证** | **18**（+ 若干推论/引理） |",
    r"| **无条件已证** | **19**（+ 若干推论/引理） |", "主定理 18->19")
rep(r"**17.8-D（反学习开锥）**（后三条第二十七轮新增，§8.29）",
    r"**17.8-D（反学习开锥）**（后三条第二十七轮新增，§8.29）、**17.8-I（$|A|=3$、one-hot：$\varepsilon\le0.4103$ 的**整片**图表都是盆地，对任意初值；第三十三轮新增，§8.34）**",
    "代表列加 17.8-I")

# ---- §10 title
rep(r"## 10. 一页摘要（按当前 18 条无条件主定理写）",
    r"## 10. 一页摘要（按当前 19 条无条件主定理写）", "§10 标题")

# ---- §10 主张: put 17.8-I in as its own first item (renumber 1,2,3 -> 1,2,3,4 is risky;
#      instead insert as item 1 and demote the old item 1 to "1′")
rep(r"""1. **任意 $|A|\ge3$ 的 one-hot 族（提档核心）。**""",
    r"""1. **$|A|=3$ 的整片盆地（第三十三轮，定理 17.8-I；提档核心中的核心）。** one-hot、$r_q=\sigma_qe_q$、(H) 下，存在**显式** $\varepsilon_1=\dfrac{\kappa_G\inf_{|y-y^\star|\ge1/10}|\Phi|}{M_\Theta}=\dfrac{(2/3)(0.064337)}{0.104527}=\mathbf{0.4103}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)\le\varepsilon_1$ 就有
   $$\pi(t)\to e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}.$$
   证明只用两个事实：$\dot y=\varepsilon y(1-y)\Psi$（精确恒等式）、$\Theta(0,y)=-\kappa_G\Phi$，于是 $\frac{d\mathcal L}{d\tau}\le-\frac{y(1-y)}2|\Phi|[\kappa_G|\Phi|-\varepsilon M_\Theta]\le0$、等号集 $=\{y^\star\}$，LaSalle 收口——**不用 P–B、不用指标定理、不用锥、不用管**。$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$ 保证角点不退化（$y(1-y)$ 在耗散项与余项里是同一因子，自动约掉）。

1′. **任意 $|A|\ge3$ 的 one-hot 族（提档核心）。**""", "§10 主张插入 17.8-I")

if ok:
    io.open(p, 'w', encoding='utf-8').write(s)
    print("written")
else:
    sys.exit(1)
