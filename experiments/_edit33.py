import io, sys

p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()
ok = True

# ---- 1) "最强的四条" -> "最强的五条", new ordering with 17.8-I first
old1 = r"""**最强的四条**（第二十九轮按 `sage-a5` Q5 同步："""
new1 = r"""**最强的五条**（第三十三轮按 `sage-a6` 重排：**17.8-I 排第一**——它是唯一"对任意初值、无锥无管"的原流全局结论）：① **定理 17.8-I**（$|A|=3$、one-hot、(H)：$\varepsilon\le0.4103$ 的**整片**图表都是 $e_a$ 的盆地，速率 $4/(\Lambda^2t^2)$，LaSalle 一步到位，不用 P–B）；② 符号律（定理 1.1/11.3）；③ 17.8-A $+$ 17.8-G（任意 $|A|$ 的闭式判据 $+$ $\varepsilon=0$ 层全局）；④ 17.8-D（参数锥 $+$ 局部盆）；⑤ 13.9″（$120^\circ$ 池全单纯形 $139.400/t^2$）。原注（第二十九轮按 `sage-a5` Q5 同步："""
if old1 in s:
    s = s.replace(old1, new1, 1)
    print("ok1 最强的五条")
else:
    ok = False
    print("MISS1")

# ---- 2) 明确不主张 : add the large-eps clause before the pi-cone clause
old2 = r"""；**$\pi$-锥含于吸引域**（注 17.8-Da：锥给持久性，不给收敛）"""
new2 = r"""；**$\varepsilon>\varepsilon_1=0.4103$ 的原流盆地**（大 $\varepsilon$ 处 $\dot{\mathcal L}$ 可变号，均匀 $4000$ 内点有 $42.5\%$ 满足 $\dot{\mathcal L}>0$；要覆盖它需**二维原流**上的 P–B $+$ 指标定理，本文不做）；**$\pi$-锥含于吸引域**（注 17.8-Da：锥给持久性，不给收敛）"""
if old2 in s:
    s = s.replace(old2, new2, 1)
    print("ok2 不主张")
else:
    ok = False
    print("MISS2")

# ---- 3) §10 摘要 item 2 : replace the "只证到 要么 eps->0 要么不" scope note
old3 = r"""one-hot 原流的**全局**吸引域（只证到"要么 $\varepsilon\to0$ 要么不"）"""
new3 = r"""one-hot 原流在 $\varepsilon>\varepsilon_1$ 上的盆地（**$|A|=3$ 的 $\varepsilon\le0.4103$ 已对任意初值证明**，定理 17.8-I；$\varepsilon$ 更大时 $\dot{\mathcal L}$ 可变号）；$|A|\ge4$ 的全局吸引域（O-1，非平衡的内部不变集未排除）"""
if old3 in s:
    s = s.replace(old3, new3, 1)
    print("ok3 摘要不主张")
else:
    ok = False
    print("MISS3")

if ok:
    io.open(p, 'w', encoding='utf-8').write(s)
    print("written")
else:
    sys.exit(1)
