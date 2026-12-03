import io, sys

p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()
ok = True


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---- §8.19 counts 42/5 -> 41/6 ; 19 -> 18 ; (19/3/5) -> (18/4/5)
rep(r"（**unconditional 42 $+$ conditional 5**；`推论 17.8-F` 因挂 (H4) 归入 conditional）",
    r"（**unconditional 41 $+$ conditional 6**；`推论 17.8-F` 因挂 (H4) 与 **17.8-I**（条件 = $g\ge0.085$ 的网格证书）归入 conditional）",
    "§8.19 counts")
rep(r"**主定理的计数见下面这张表（19 / 3 / 5）**", r"**主定理的计数见下面这张表（18 / 4 / 5）**", "§8.19 table counts")
rep(r"| **无条件已证** | **19**（+ 若干推论/引理） |", r"| **无条件已证** | **18**（+ 若干推论/引理） |", "无条件 19->18")
rep(r"、**17.8-I**（$|A|=3$、one-hot：$\varepsilon<0.3648$ 的整片图表都是盆地，对任意初值；第三十三轮新增，§8.34） |",
    r" |", "移除 17.8-I 于无条件行")
rep(r"| **条件已证** | 3 | 13.15′（(a)）、13.15″（(a)+(c)）、16.5（对称初值） |",
    r"| **条件已证** | 4 | 13.15′（(a)）、13.15″（(a)+(c)）、16.5（对称初值）、**17.8-I**（$|A|=3$、one-hot：$\varepsilon<0.3648$ 的整片图表，任意初值；**条件 = $g\ge0.085$ 于盒内**，网格下确界 $0.0907$，区间证书待做；§8.36） |",
    "条件行 3->4")

# ---- §10 title
rep(r"## 10. 一页摘要（按当前 19 条无条件主定理写）", r"## 10. 一页摘要（按当前 18 条无条件主定理 + 4 条条件定理写）", "§10 title")

# ---- §8.36: add the tag note
rep(r"""**这一轮的口径**：17.8-I = "$|A|=3$、one-hot、$\mu=(\frac12,\frac3{10},\frac15)$、$\varepsilon<\mathbf{0.3648}$ ⟹ 对**任意**初值 $\pi\to e_a$、$1-\pi_a\sim\mathbf{201.7}/t^2$"。证明不依赖 $\dot{\mathcal L}\le0$；唯一非区间常数是 $g_0$（网格下确界 $0.0907$，取 $0.085$）。""",
    r"""**这一轮的口径**：17.8-I = "$|A|=3$、one-hot、$\mu=(\frac12,\frac3{10},\frac15)$、$\varepsilon<\mathbf{0.3648}$ ⟹ 对**任意**初值 $\pi\to e_a$、$1-\pi_a\sim\mathbf{201.7}/t^2$"。证明不依赖 $\dot{\mathcal L}\le0$；唯一非区间常数是 $g_0$（网格下确界 $0.0907$，取 $0.085$）。**因此 DAG 把 17.8-I 标 `C`**（条件 = $g\ge0.085$ 于盒内），计数变成 **unconditional 41 $+$ conditional 6**——区间证书做出来后改回 `U` 即可（§9.0c 的第一步）。""",
    "§8.36 tag note")

io.open(p, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
