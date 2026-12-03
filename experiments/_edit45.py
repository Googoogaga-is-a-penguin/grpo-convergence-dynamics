import io
p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()
a1 = r"### 8.34 第三十三轮（`sage-a6`：**$\Phi$ 在角点不退化** ⇒ $\varepsilon_1$ 从 $10^{-8}$ 回到 $O(1)$，17.8-I）"
b1 = a1 + "\n\n> **第三十五轮注**：本节的 $M_\\Theta$ 与 $\\varepsilon_1$（$0.3648$）以及「$\\dot{\\mathcal L}\\le0$」的证明方式已被 **§8.36** 取代（当轮的值是 $M_\\Theta=0.137315$、$\\varepsilon_1=0.3117$，只分了 $1$ 个 $s$-盒且依赖后来被证伪的 $\\dot{\\mathcal L}\\le0$）。本节其余结论（角点不退化、精确恒等式、DAG）仍有效。"
assert a1 in s
s = s.replace(a1, b1, 1)

a2 = r"### 8.35 第三十四轮（`review-r14`：投稿前 15 条；数学不变，只改陈述/证书/文本）"
b2 = a2 + "\n\n> **第三十五轮注**：本表是**当时**的记录；表中的 $M_\\Theta$、$\\varepsilon_1$ 与「LaSalle」已被 **§8.36** 取代（当时的 $M_\\Theta=0.137507$、$\\varepsilon_1=0.311749$）。"
assert a2 in s
s = s.replace(a2, b2, 1)
io.open(p, 'w', encoding='utf-8').write(s)
print("banners added")
