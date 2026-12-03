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


rep(r"（投影梯度上升，`review-r13.md` §2.4；旧稿的 $0.5660$ 是随机搜索的下估，第三十一轮改正）",
    r"（投影梯度上升，`r23_eq_pos.py` §C 复现；`review-r13.md` §2.4；旧稿的 $0.5660$ 是随机搜索的下估，第三十一轮改正）",
    "proof: r23 复现引用")

rep(r"| **P1-9 闭图最大值** | $K=10$ 的 $0.5660\to\mathbf{0.569698}$（审稿的投影梯度上升；旧值是随机搜索的下估）",
    r"| **P1-9 闭图最大值** | $K=10$ 的 $0.5660\to\mathbf{0.569698}$（**`r23_eq_pos.py` §C 现在用投影梯度上升复现**；旧值是随机搜索的下估）",
    "report: r23 复现引用")

append = r"""

### 8.35 第三十四轮（`review-r14`：投稿前 15 条；数学不变，只改陈述/证书/文本）

> 一句话：**数学没变**（17.8-G 与 17.8-I 的机制被审稿独立重推确认），但 17.8-I 的**陈述**有一处真问题（证书范围 $<$ 结论范围），另有 6 处 changelog 与磁盘不符。本轮只做这 15 条，不加新数学。

| # | 改了什么 | 证据 / 位置 |
|---|---|---|
| **P0-1** | **不动点**：`r25_t3_cert.py` §3 改成 $s\leftarrow\sqrt{\varepsilon_1(s)}$ 的迭代（$s\leftarrow\sqrt{\kappa_G\inf|\Phi|/M_\Theta(s)}$），打印 $6$ 轮：$0.300\to0.627\to0.534\to0.568\to0.556\to0.560\to0.559$；最终盒 $s_{\max}=\mathbf{0.5611}$（$\varepsilon\le0.3149$）、$\sup M_\Theta\le\mathbf{0.137507}$、$\varepsilon_1=\mathbf{0.311749}$，断言 `eps1 <= s_max^2`（$0.3117\le0.3149$ ✓），不成立即 exit 1 | `r25_t3_cert.out` 第 3–4 节；exit 0 |
| **P0-2** | **数字统一**：正文/§8.34/DAG 只剩 $\mathbf{0.137507\to0.3117}$；历史值（采样 $0.08657$、错误例程 $0.104527$）只在 §8.34 第 8 行作为"历史"出现 | `grep -c 0.104527/0.4103` 在两个文档里为 $0$ |
| **P0-3** | **"sympy 残差 $0$"限定范围**：只有**两条结构性恒等式**（$\dot y=\varepsilon y(1-y)\Psi$、$\Theta(0,y)=-\kappa_G\Phi$）是 sympy 精确核验；cf 改写**不是**——§17.8.7 新增"严格性说明"：cf 恒等目前是 $500$ 点数值吻合 $1.2\times10^{-10}$，**严格性条件于它**，cf-free 证书（对 $D$ 直接做 $s$-分盒 $+$ 零点均值界）列为 §9.0c 下一步 | `proof/17-onehot.md` §17.8.7；`r25_t3_cert.out` §1 自打印该句 |
| **P0-4** | **$\inf\lvert\Phi\rvert$ 的真理由**：删掉"唯一零点 $\Rightarrow$ 下界"；改为 (i) $6000$ 个有理盒的覆盖证书 $\ge0.064302$（不依赖唯一性），(ii) 解析定位：$\Phi''=0$ 只在 $y_{\rm infl}=0.5672$（$(y/(1-y))^{3/2}=\mu_1/\mu_2$），两个区间分居两侧、$\Phi'$ 各恰有一个零点 ⟹ 最小值在端点，**argmin 在 $y^\star+\frac1{10}$**（$0.06434$） | `proof/17-onehot.md` 定理 17.8-I 证明 (1)；`r25_t3_cert.out` §2 |
| **P0-5** | **等号问题**：陈述改成 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$，并在证明里说明 $\varepsilon=\varepsilon_1$ 时括号在 argmin 点恰为零、LaSalle 等号集会多一点 | `proof/17-onehot.md` §17.8.7 |
| **P0-6** | **摘要有 17.8-I 了**：新增一段（$\varepsilon_1=0.3117$、任意初值、LaSalle、不用 P–B/锥/管），并加"**阅读顺序**"指针 | `report.md` `## 摘要` 末段 |
| **P1-7** | **注 17.3a 补上了**：只写**每个角点都是平衡点**（$y=e_b\Rightarrow w_b=\tilde\lambda=\mu_a-\mu_b$）；"平衡点集有限"**没有写**（等 $\mu$ 时会退化），changelog 已同步改 | `proof/17-onehot.md` 注 17.3a；§8.33 的 P2-12 行 |
| **P1-8** | **"阅读顺序"指针真加了**（摘要末段），§10 括注/§8.31 第 8 项/§8.33 P0-4② 的三处声明现在为真 | `report.md` `## 摘要` |
| **P1-9** | §8.31 第 7 项标题"摘要排序" → "**§10 主张排序**" | §8.31 表格 |
| **P1-10** | §8.19 主表补 **17.8-G**（$=$ 推论 17.8-C2），计数 $18\to\mathbf{19}$ 与表内 $19$ 项一致；同页正文"17 / 3 / 5" → "**19 / 3 / 5**" | §8.19 |
| **P1-11** | `r23_eq_pos.py` §C **重写为投影梯度上升**（单纯形投影 $+$ 回溯，$40$ 个 Dirichlet 重启）：$K=10$ 全图 $\mathbf{0.569698}$（argmax $(0.4704,0.0662\times8)$）、2-面 $0.474775$；$K=4$ 全图 $\mathbf{0.456468}$、2-面 $0.432498/0.426102/0.134823$——**与论文逐位一致**，随机搜索的 $0.566030$ 已删除 | `r23_eq_pos.out` §C |
| **P1-12** | 题名两处加"**局部**"：H1 与 §10 题目串均为"…反学习参数锥及**局部**渐近吸引盆" | `report.md` 第 1 行、§10 |
| **P1-13** | §8.19 骨架 1"故无环、全局收敛" → "故无环、**收敛到某个平衡点**（(H) 下为 $y^\star$）" | §8.19 骨架 |
| **P1-14** | 删掉 `proof/17` 的重复标签 `**推论 17.8-C3****推论 17.8-C3**` | `proof/17-onehot.md`（原第 331 行） |
| **P1-15** | `r23_eq_pos.py`：归一化**前**记 $\lvert\sum y-1\rvert$ 与 $\lvert G(\lambda)\rvert$（$354$ 池：$6.66\times10^{-16}$ / $6.66\times10^{-16}$）；加**相切根检测**（$\lvert G\rvert$ 局部极小 $+$ 黄金分割细化，本轮 $0$ 个）；"穷举"改成 "exhaustive up to the grid" | `r23_eq_pos.out` §A 诊断行；docstring |

**这一轮的口径**：17.8-I 现在是"$\varepsilon<\mathbf{0.3117}$、**任意初值**、速率 $4/(\Lambda^2t^2)$"，常数来自不动点自洽的区间证书；它唯一未符号化的地方是 cf 改写（数值 $1.2\times10^{-10}$），已在定理前显式声明。
"""
s = s.rstrip('\n') + append
io.open(p, 'w', encoding='utf-8').write(s)
print("8.35 appended")
sys.exit(0 if ok else 1)
