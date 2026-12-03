import io, re

p = '/home/ithea/projects/rl/grpo/report.md'
L = io.open(p, encoding='utf-8').read().split('\n')

# ---- 1) locate and extract the 8.19 table
def block_end(i):
    for t in range(i + 1, len(L)):
        if L[t].startswith('#'):
            return t
    return len(L)

blocks = []
for i, l in enumerate(L):
    if l.startswith('### 8.'):
        blocks.append((i, block_end(i), l))
print("8.x blocks:", len(blocks))

tbl = None
for (a, b, h) in blocks:
    if h.startswith('### 8.19'):
        seg = L[a:b]
        # the table: from the line starting with '| 类别' to the last consecutive '|' line
        k0 = next(k for k in range(len(seg)) if seg[k].startswith('| **类别**') or seg[k].startswith('| 类别'))
        k1 = k0
        while k1 + 1 < len(seg) and seg[k1 + 1].startswith('|'):
            k1 += 1
        tbl = seg[k0:k1 + 1]
        print("table lines:", len(tbl))

# ---- 2) delete every 8.x block (bottom-up)
for (a, b, h) in reversed(blocks):
    del L[a:b]

# ---- 3) replace the "## 8. 修订记录" section
i8 = next(i for i, l in enumerate(L) if l.startswith('## 8.'))
i9 = next(i for i in range(i8 + 1, len(L)) if L[i].startswith('## '))
new8 = ["## 8. 数值常数、DAG 与脚本", "",
        "**主定理计数**（下表与 §10 标题一致；**标号数**与**定理数**是两套口径：`r17_dag.py` 统计的是被 curated `STATUS` 标记且被 DAG 提取的**节点**（$48$ 个，unconditional $43$ + conditional $5$），下表统计的是**主定理**（$19$ / $3$ / $5$）。两者不能混用）：", ""]
new8 += (tbl if tbl else ["| — | — | — |"])
new8 += ["",
         "**数值常数与脚本**：$|A|=3$ 的 17.8-I 用 $\\mu=(\\frac12,\\frac3{10},\\frac15)$、$\\delta=\\frac1{10}$：$\\sup M_\\Theta\\le0.117505$（$16\\times200$ 盒）、$\\inf|\\Phi|\\ge0.06430156$（$6000$ 盒）、$g_0=0.087$（$256\\times400$ 盒给 $0.087923$，真值 $0.090750$）、$\\varepsilon_1=0.364816$、$s_{\\max}=0.605$（$s_{\\max}^2=0.366025$）、速率 $201.706/t^2$。脚本：`experiments/r25_t3_cert.py`（全部常数，exit 0）、`r23_eq_pos.py`（平衡点枚举与 $0.569698/0.456468$）、`r22_holder.py`（(H4) 的 $\\lambda_0$）、`r17_dag.py`（DAG）。**所有数字来自脚本 stdout；`proof/17` 的 §17.8.7 是 17.8-I 的完整证明**。",
         ""]
L = L[:i8] + new8 + L[i9:]

s = '\n'.join(L)
# ---- 4) dangling §8.x references -> §8
s = re.sub(r'§8\.\d+[′″]?', '§8', s)
# ---- 5) neutral version note in the header
s = s.replace("**第五轮按 `reviews/review-r5.md` 修订**（第一轮 `review-r1`、第二轮 `review-r2`+`sage-a1`、第三轮 `review-r3`、第四轮 `review-r4`+`sage-a2`）。",
              "**版本说明**：本文经多轮内部审阅（`review-r1` 起，最新为 `review-r15`—`r17` 的外部复核）定稿；数学内容以正文定理与 `proof/` 为准。", 1)
io.open(p, 'w', encoding='utf-8').write(s)
print("written; lines:", len(s.split('\n')))
