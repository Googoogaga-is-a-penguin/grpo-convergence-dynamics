# 交付说明（GRPO 研究计划：命题 I / II / III）

本目录是研究计划的最终交付：在 **GRPO 原始设定**（tabular softmax、K 个 prompt、
per-prompt std 归一化、120° 测试池）下，三条线共用同一设定、同一测试池与同一套数值基础设施。
完成状态：**命题 I、II 已证（含显式范围），命题 III 已证伪（A=2 处严格；120° 池为鞅 CLT +
路径级数值的弱论断）**。

## 1. 交付物

| 文件 | 内容 |
|---|---|
| `report.md` | 主文档（§0 结论、§1 设定、§2–3 命题 I、§4 命题 II、§5 命题 III、§6 判据/相图、§7 计划对照、§8 复现） |
| `proof/w1.md` | 命题 I 的完整证明（精确迁移、引理 I-A′/I-B/I-C、冻结边、$t^{-1/2}$） |
| `proof/w2.md` | 命题 II（精确一步矩、W2.5′ 随机吹起引理、停时界、噪声地板、$1/(\eta G)$ 负结果） |
| `proof/w3.md` | 命题 III 的证伪（W3.2′/W3.3′/W3.4/W3.6′） |
| `proof/certs.md` | 证书表与未证项（C5 诚实清单） |
| `run_all.py` + `infra/` | **单一复现脚本**（S0–S14），全部数字由它生成；含 A=2 的字面 $2^G$ 精确有理元组枚举器（S14） |
| `results/run_all.txt` | stdout 存档（固定种子） |
| `reviews/verify-round1.md` | 五轮独立复核记录与逐条处置 |

## 2. 复现

```bash
cd /dat/projects/rl/grpo && python3 goal/run_all.py    # ~85-100 s, 固定种子, 写 goal/results/run_all.txt
```

两次运行除 `[done in X s]` 外**逐字节一致**（已多次验证；最近两次各 exit 0）。所有论文数字来自 stdout 或文中闭式。

## 3. 三条结论的强度

* **命题 I**：population std 下 $F_G$ 与 $F_\infty$ 的转移**精确**（盆地/$\Phi$ 零点/符号/$y^\ast$/
  边界符号/$\Lambda_G=\kappa_G\Lambda_\infty$）；sample std 下给出三项展开、顶点退化
  $\dot\varepsilon=-c_G\varepsilon^2$，以及**显式阈值** $\varepsilon_1(G,\delta)$（引理 I-C，
  $B_G$ 为显式有限和，S12/S13 给数值与区间证书）。**(S) 全单纯形盆地只到"楔形严格 + 数值"**，
  已在 §3.5、certs C5 明确。
* **命题 II**：精确一步矩（含 A=2 闭式）；W2.5′ 在扩散区 $\varepsilon\ge C_{\rm sat}\eta^2$
  给出超鞅/下鞅对（$p=\tfrac32$ 用 $2X^{-1/2}$、$p=2$ 用 $X^{-1}$）、穿越步路径过冲控制与停时上界；
  噪声地板；计划字面 $\varepsilon_\star\asymp1/(\eta G)$ 作为**负结果/口径修正**交付——
  修正代数：计划约定下自然平衡给 $(g/(\eta G))^{2/3}$，$1/(\eta G)$ 需额外的漂移 $\propto\varepsilon^2$ 假定；
  本模型正确地板为 $1/G$（单步）、$\eta/G$（连续时间）、$\eta^2/G^2$（累计）。
* **命题 III**：A=2 精确反例严格证伪 $t^{-2}$ 律（sample std 依概率发散、population std
  liminf/limsup 发散；对称池 logit 精确鞅）；120° 池给自归一鞅 CLT
  $M_n/\sqrt{\langle M\rangle_n}\Rightarrow N(0,1)$（无条件）、确定性归一的条件版本、
  以及路径级数值（分位带增宽、$\mathrm{Var}(D_n)/(\eta^2K_Gn)=0.77$–$0.88\ne1$）。

## 4. 独立验收

五轮独立复核（`dawnfm/deepseek-v4-pro`，含独立精确枚举、60 位高精度复算、两次重跑）：
**第五轮 `OVERALL: PASS`**；三条轻微项修正后复核 **`FIXES: PASS`**；
第三批自查收紧（绝对跳跃界降级为线性化说明、穿越步过冲改用路径界 (H3‴)、W3.6′ 增量界与陈述框改正、
S13c 增真实有限 $\eta$ 矩检查）复核 **`FIXES2` 1/2 项 PASS、第 3 项陈述框同步后 `FIXES3: PASS`**。

**随后的详细验收判定 FAIL（仅命题 II 噪声地板口径的代数），并已逐式修正**：
计划约定下漂移=方差给 $(g/(\eta G))^{2/3}$（非 $1/(\eta G)$)；$1/(\eta G)$ 需额外的漂移
$\propto\varepsilon^2$ 假定；本模型正确地板为 $1/G$（单步）、$\eta/G$（连续时间）、
$\eta^2/G^2$（累计）。同时删去了 §5 开头对 $120^\circ$ 版"亦不成立"的过强表述
（现为弱论断）、修正 §7/§8/§0 的过期引用与 S13 打印精度。
随后又一轮详细验收指出 I-C 证明中间式、§3.1 (S) 边界系数、ε=ε₁ 严格负性、
以及 $2^G$ 字面精确枚举器工件缺失；均已修正：I-C 改为正确恒等式
$\dot\varepsilon=\pi_0(\langle\pi,F\rangle-F_0)$，严格负性保留 $(1-\varepsilon)$ 因子
（显式裕量 $c_G^{\min}\varepsilon_0(1-\varepsilon_0)^{G-1}$）；(S) 边界系数改为 $0.6\sqrt{G-1}$；
新增 `kernel_a2.tuple_enum_exact`/`kernel_table_exact` 与 **S14**（字面 $2^G$ 元组、Fraction 概率、
$\mathbb E[\hat g]=\sum c_s\sqrt s$ 精确代数形式、转移核）。
随后第三轮详细验收指出 **停时界的穿越步过冲不能用无条件 $L^2$ 矩控制**（独立模拟证伪），
以及 W3.2′(iii) 的固定 $\eta$ 高斯 CLT 有 $O(\sqrt\eta)$ 修正。均已修正：
停时证明改用 (H3‴) 的**路径**增量界（$|\Delta X|\le C_j\eta X$ / $|\Delta\log X|\le C_\ell\eta/\sqrt X$），
$p=\tfrac32$ 恢复 $\rho\gg\eta^2$ 条件；W3.2′(iii) 改为联合极限 $\eta\to0$ 的高斯 CLT
（标注为扩散逼近的启发式，主证伪只依赖 (ii)）；W3.6′ 的 Lindeberg 改为显式条件 (L)
（并承认衰减瞬态下 (L) 未被路径界验证）。随后第四轮又修正：W3.1 (P) 的 $c=X^2/\sqrt{\varepsilon(1-\varepsilon)}$、
W3.3 的 liminf/limsup 证明补全（BCL + Lévy 条件 BCL）、S13(C) 打印改 17 位、
S0–S14 节号与旧定理名引用统一。
第五轮又修正：W3.2′(iii) 改为以 $\mathbb E[Y_n]$ 中心化（条件 $\eta^{3/2}n\to\infty$，
以 $\eta c_Gn$ 中心化需 $\eta^{3/2}n\gg Y_0$）；W3.6′(L) 的衰减速率改为
$\varepsilon_i\approx4/(\kappa^2\Lambda^2\eta^2i^2)$ 并明确 A=2 (S) 满足 (L)、A=2 (P) 不满足；
w2 的 (H3‴) 改用积分/中值恒等式、停时分母写明显式因子、补累计地板/扩散区口径与 (H2) 有效域注记；
报告 §0/§5.2/§5.4 的未证断言与旧名清理，S4/S13b 标签修正。
详见 `reviews/verify-round1.md` 末节。

## 5. 快照（md5，第三批修正后）

```
run_all.py          6e3cff0a6bdabfcc696e76df9ee23ff6
report.md           59154747e1c163cc0667ef9fd8670fd9
proof/w1.md         27adf79d434492383cc51ec880933dc5
proof/w2.md         cfa633e5c348698a3cf077193e8c1828
proof/w3.md         c4db4444d445740f46ee1c96600b55d5
proof/certs.md      22e36843f644beb4754700115632d9ad
infra/certify.py    ee564eecb50a5d0aea6f6eec5d53b718
infra/kernel_a2.py  ebc96a01833fc0d872e7b160e90042a8
results/run_all.txt 4d386c3ac6de58251f8c4f31d426415d
```

## 6. 诚实的范围说明

* 父项目输入（13.9″ 的全盆地迁移、17.8-I 的 one-hot 阈值 $0.366025$）未在本交付内重证；
* (P) 类 120° 池的整片盆地依赖父项目转移；本交付独立给出的是冻结边、楔形与全部数值；
* 120° 池固定 $\eta$ 的"t^{-2} 常数不可复现"以鞅 CLT + 路径级数值给出（弱论断），
  严格证伪由 A=2 两条链完成；
* `infra/iv.py` 为浮点外向区间（S7/S8），正式区间证书由 `infra/certify.py`（S13）给出。
