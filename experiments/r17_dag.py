#!/usr/bin/env python3
"""R17a / M6-2 : 全书依赖 DAG（从 proof/*.md 抽取标号与前向引用）

    python3 experiments/r17_dag.py        # exits 0 iff the DAG is acyclic

WHAT IT DOES
  * scans proof/11,12,13,14,15,16,17,18 for label definitions of the form
        **定理 13.15′**  /  **命题 17.8-A**  /  **引理 13.24**  /  ...
  * for each label, takes the text up to the next label (or the next `## ` heading)
    and extracts every reference to another label in it;
  * builds the dependency graph, checks acyclicity, and prints
        - the topological order,
        - for every node its dependencies,
        - a status table (from the curated STATUS dict below),
        - counts: unconditional / conditional / open.

  The STATUS dict is curated by hand (the docs are prose; "open" is not a
  syntactic property).  Everything else is extracted mechanically.
"""

import os
import re
import sys
from collections import defaultdict

PROOF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'proof')
FILES = ['11-sign-law.md', '12-statistical-resolution.md', '13-boundary-dynamics.md',
         '14-safety-cone.md', '15-sample-bias.md', '16-reductions.md',
         '17-onehot.md', '18-sampling-lower-bound.md', '19-mu-neighborhood.md',
         '20-k4-shell.md']

LABEL_RE = re.compile(r'\*\*(定理|命题|引理|推论)\s*([0-9]+(?:\.[0-9A-Za-z]+)?[′″\-A-Za-z0-9]*)\s*(?:（[^）]*）)?\*\*')
REF_RE = re.compile(r'(定理|命题|引理|推论|注)\s*([0-9]+(?:\.[0-9A-Za-z]+)?[′″\-A-Za-z0-9]*)')

# ---------------------------------------------------------------------------
# curated status: U = unconditional, C = conditional (condition named), O = open
# ---------------------------------------------------------------------------
STATUS = {
    '定理 11.3': ('U', ''),
    '定理 13.5': ('U', ''),
    '引理 13.A': ('U', ''),
    '引理 13.12′': ('U', ''),
    '引理 13.13′': ('U', ''),
    '定理 13.9′': ('U', ''),
    '定理 13.9″': ('U', '引理 13.24 的区间证书'),
    '引理 13.19': ('U', ''),
    '引理 13.24': ('U', '100 盒有理区间证书'),
    '命题 13.16': ('U', ''),
    '命题 13.17': ('U', ''),
    '定理 13.22': ('U', ''),
    '命题 13.20': ('U', ''),
    '命题 13.23': ('U', ''),
    '定理 13.15′': ('C', '(a) F 在内部无零点'),
    '定理 13.15″': ('C', '(a) + (c) 闭式判据'),
    '命题 13.18': ('U', ''),
    '引理 13.26': ('U', ''),
    '引理 13.27': ('U', ''),
    '命题 13.28': ('U', ''),
    '引理 13.29': ('U', ''),
    '定理 13.25': ('U', ''),
    '命题 13.25′': ('U', ''),
    '定理 17.4': ('U', ''),
    '命题 17.7': ('U', ''),
    '定理 17.8-A': ('U', ''),
    '定理 17.8-C': ('U', ''),
    '定理 17.9b': ('C', '(i) eps -> 0 未证'),
    '命题 17.9': ('U', ''),
    '定理 16.4': ('U', ''),
    '定理 16.5': ('C', '(i)(ii) 对称初值'),
    '命题 16.6': ('U', ''),
    # --- round 26 (O-5 closure), section 13.19
    '命题 13.30': ('U', '精确图恒等式 sigma^2=eps Q, F=0 <=> A=B=0'),
    '命题 13.31': ('U', '叉积约化 beta = t c  =>  c_q^2 Q_q = lam^2'),
    '引理 13.32': ('U', 't_q 几何: sum mu t = 0; 公共根 u_0; A_q=(u-u_0)At_q'),
    '引理 13.32b': ('U', '(w,uv) 线性化'),
    '定理 13.33': ('U', '球内无内部平衡点 (13.26-full 的 (i)); Xi >= 7.16e7 证书'),
    '定理 13.34': ('U', 'eps=0 层 Theta <= -1/4 (证书 -0.3173)'),
    '推论 13.35': ('U', '13.26 (M6-1) 无条件: (i)+(ii)+(iii) 全部成立'),
    # --- round 27 (review-r10): the cone criterion + the anti-learning open cone
    '命题 17.8-B': ('U', '对数比锥的不变性判据: 正不变 <=> mu_a = max mu_b (4 行); 反例在假设外'),
    '定理 17.8-D1': ('U', '内部平衡点 => mu_c^2 < sum_{b!=c} mu_b^2; (H) => 无内部平衡点'),
    '定理 17.8-D': ('U', 'one-hot 族: 无内点平衡 + pi-锥不变 + sigma-锥上最差动作 + 局部速率'),
    '定理 13.26-M6': ('U', '球内结构稳定性 (= report 的 13.26 (M6-1)): (i) 13.33 + (ii)(iii) r17_ball'),
    '引理 17.8-E': ('U', 'Hölder: lambda~ >= S2^{3/4}(mu_a S2^{1/4} - ||mu_-a||_4); (H4) => lambda~>0 于闭图'),
    '推论 17.8-F': ('C', '(H4) 下闭图一致正性 lambda~>=lambda_0 (只服务 T2b; 不再是 G 的桥)'),
    '推论 17.8-C2': ('U', '= 定理 17.8-G: 吹起面 (eps=0) 全局, (H) 下任意 |A|'),
    '推论 17.8-C3': ('U', '= 定理 17.8-H: 原流局部盆地 (任意 K); 速率只对 K=3 (17.8-I); K>=4 指数速率未证'),
    # --- round 33 (sage-a6): the K=3 whole-chart basin
    '定理 17.8-I': ('U', '|A|=3: {eps<0.3660} 整片图表都是盆地 (任意初值); 积分论证; g>=0.087 区间证书 (256x400); eps1=s_max^2=0.366025; 4/Lambda^2 in [201.7063604138,201.7063604139] (区间牛顿)'),
    # --- round 20: the (H_Λ) theorem and its sharpness
    '定理 17.8-J': ('U', 'mu-球 r=0.06: 整片盆地 (eps1=0.366025) + 速率; 17.8-I 的 mu-延拓'),
    '定理 20-A': ('U', '任意 K>=3, (H_Λ): {eps<eps1(mu)} 整片是盆地 (常数显式)'),
    '定理 20-B': ('U', '(H_Λ) => y->y* + 速率 4/Λ(y*)^2 t^2; (H) 自动 (引理 B)'),
    '命题 20-C': ('U', '认证反例: (H) 余量 0.76% 但 Λ<0, eps 先涨 6.324%'),
    '引理 A': ('U', '(H4) => (H_Λ): Minkowski 两行, sup Ψ = m^{1/4}'),
    '引理 B': ('U', '(H_Λ) => (H): y∝μ^2 一行, R=||μ_-a||_2'),
}
OPEN = {
    'O-1': 'one-hot 原流的 eps->0（17.9b 的 (i)）：缺“eps 不小时谁把 pi_a 推上去”',
    'O-2': '13.15′ 的 ② 支：同宿环 / 2-顶点环（3-顶点环已在 (a) 下排除）',
    'O-3': '一般 K>=3 的 cycle-graph 充要判据：绕环 Poincaré 映射不可积',
    'O-4': '13.15″ 的 (a)：无无参数判据（逐池可判，不可预判）',
    'O-6': 'State-Tied：跨层共享参数下的干涉项（明确非声称）',
}



# ---------------------------------------------------------------------------
# curated edges that the text extraction misses (the dependency is stated in a
# remark paragraph, which the extractor deliberately drops)
# ---------------------------------------------------------------------------
EXTRA = [
    ('定理 13.9″', '引理 13.24'), ('定理 13.9″', '引理 13.19'),
    ('引理 13.19', '引理 13.A'), ('定理 13.9″', '引理 13.A'),
    ('定理 13.15′', '引理 13.12′'), ('定理 13.15″', '引理 13.12′'),
    ('命题 13.23', '命题 13.20'), ('命题 13.20', '命题 13.17'),
    ('定理 13.25', '命题 13.16'), ('命题 13.25′', '定理 13.25'),
    ('定理 17.8-C', '命题 17.3'), ('定理 17.9b', '命题 17.9'),
    ('命题 17.9', '定理 17.8-C'), ('命题 16.6', '定理 16.5'),
    ('引理 13.29', '定理 13.5'), ('引理 13.26', '定理 13.5'),
    ('引理 13.27', '定理 13.5'),
    ('定理 17.8-D', '定理 17.8-A'), ('定理 17.8-D', '定理 17.8-C'),
    ('推论 13.35', '定理 13.33'), ('推论 13.35', '定理 13.26-M6'),
    ('推论 17.8-F', '引理 17.8-E'), ('推论 17.8-F', '定理 17.8-A'),
    ('推论 17.8-C2', '定理 17.8-C'), ('推论 17.8-C3', '推论 17.8-C2'),
    ('定理 17.8-I', '定理 17.8-A'), ('定理 17.8-I', '定理 17.8-C'),
]


# edges that the paragraph-level extractor picks up but that are NOT dependencies
# (a forward "see also" inside the earlier theorem's block).  Documented, not silent.
PRUNE = {
    ('定理 11.3', '推论 11.6'),
    ('引理 19.7', '引理 19.4'),   # paragraph-level 'see also', not a dependency      # 11.3's block mentions 11.6; 11.6 depends on 11.3
}


def clean(label):
    return re.sub(r'\s+', ' ', label).strip()


def scan():
    defs = {}          # label -> text block
    order = []
    for fn in FILES:
        path = os.path.join(PROOF_DIR, fn)
        with open(path, encoding='utf-8') as f:
            lines = f.read().split('\n')
        # find label definitions with their line index
        marks = []
        for i, ln in enumerate(lines):
            for m in LABEL_RE.finditer(ln):
                marks.append((i, clean(m.group(1) + ' ' + m.group(2))))
        for k, (i, lab) in enumerate(marks):
            j = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
            # stop at the next section heading too
            for t in range(i + 1, j):
                if lines[t].lstrip().startswith('#'):
                    j = t
                    break
            # paragraph-level filter: drop remark paragraphs and headings, so
            # that "注 13.9a 说 ⑤ 由 13.13' 补上" does not become a dependency
            paras, cur = [], []
            for ln in lines[i:j]:
                if ln.strip() == '':
                    if cur:
                        paras.append(cur)
                        cur = []
                else:
                    cur.append(ln)
            if cur:
                paras.append(cur)
            keep = []
            for par in paras:
                head = par[0].lstrip()
                if head.startswith('#') or head.startswith('**注') or head.startswith('> **注'):
                    continue
                keep.extend(par)
                keep.append('')
            text = '\n'.join(keep)
            if lab not in defs:
                defs[lab] = text
                order.append(lab)
    return defs, order


def edges(defs):
    adj = defaultdict(set)
    for lab, text in defs.items():
        for m in REF_RE.finditer(text):
            ref = clean(m.group(1) + ' ' + m.group(2))
            if ref != lab and ref in defs:
                adj[lab].add(ref)
    return adj


def topo(adj, nodes):
    indeg = {n: 0 for n in nodes}
    for u in adj:
        for v in adj[u]:
            indeg[v] += 1
    ready = [n for n in nodes if indeg[n] == 0]
    out = []
    while ready:
        ready.sort()
        u = ready.pop(0)
        out.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return out if len(out) == len(nodes) else None


def main():
    print("=" * 78)
    print("R17a  M6-2 : dependency DAG of the proof files")
    print("-" * 78)
    defs, order = scan()
    adj = edges(defs)
    for a, b in EXTRA:
        if a in defs and b in defs:
            adj[a].add(b)
    for a, b in PRUNE:
        adj[a].discard(b)
    nodes = sorted(defs)
    print("  labels extracted : %d" % len(nodes))
    top = topo(adj, nodes)
    if top is None:
        print("  *** CYCLE DETECTED ***")
        # find one
        return False
    print("  DAG is acyclic : True")
    # reverse edges (who depends on me)
    rev = defaultdict(set)
    for u in adj:
        for v in adj[u]:
            rev[v].add(u)

    print()
    print("  %-16s %-3s %-4s %s" % ("label", "out", "in", "depends on"))
    for n in top:
        print("  %-16s %-3d %-4d %s"
              % (n, len(adj[n]), len(rev[n]), ", ".join(sorted(adj[n]))[:70]))

    u = c = o = 0
    print()
    print("  status:")
    for n in top:
        if n in STATUS:
            st, note = STATUS[n]
            tag = {'U': 'uncond', 'C': 'cond', 'O': 'open'}[st]
            if st == 'U':
                u += 1
            elif st == 'C':
                c += 1
            else:
                o += 1
            print("    %-16s %-7s %s" % (n, tag, note))
    print()
    print("  counts : unconditional %d , conditional %d , open(listed separately) %d"
          % (u, c, len(OPEN)))
    print("  NOTE: these count LABELLED NODES that appear in the curated STATUS dict --")
    print("        they are NOT a count of main theorems (many nodes are lemmas/remarks).")
    print()
    print("  OPEN nodes (not theorems; each with the missing mathematical fact):")
    for k in sorted(OPEN):
        print("    %-4s %s" % (k, OPEN[k]))
    print("=" * 78)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
