# GOAL 交付包：GRPO 的有限 G 期望流、随机噪声地板与 t^{-2} 律的失效

本目录是持久 GOAL（命题 I / II / III）的完整交付。**入口**：

| 文件 | 内容 |
|---|---|
| `report.md` | **主文档**：设定、三条命题的陈述与结论、相图、判据、逐条对照 |
| `proof/w1.md` | 命题 I 的证明（精确迁移、符号稳定性、阈值移动、顶点退化、冻结边） |
| `proof/w2.md` | 命题 II 的证明（精确一步矩、退化乘性扩散的随机吹起引理、停时界、噪声地板） |
| `proof/w3.md` | 命题 III 的证伪（A=2 精确见证、logit 鞅、120° 池数值与恢复定理） |
| `proof/certs.md` | 所有声称常数的证书表（解析/区间/父项目引用/未证清单） |
| `infra/` | 精确枚举器（`model.py`）、A=2 闭式核（`kernel_a2.py`）、区间算术（`iv.py`）、顶点吹起（`pool.py`）、公共随机数 MC（`mc.py`）、吹起坐标积分器（`flow.py`）、显式阈值（`explicit.py`）、区间证书（`certify.py`） |
| `run_all.py` | **单一复现脚本**：`python3 goal/run_all.py`，固定种子，~85–140 s，输出 `results/run_all.txt`（S0–S14） |
| `results/run_all.txt` | 全部数字的 stdout 存档（S0–S14 与报告节号一一对应） |
| `reviews/verify-round1.md` | 三轮独立子代理验收记录（6 个 deepseek 子代理）与全部修正 |

## 与 GOAL 要求的对应

* **W1（命题 I）**：population std 下 $F_G=\kappa_GF_\infty$ **精确**迁移（盆地、$\Phi$ 零点、
  $\Lambda_G$、边界符号、$\varepsilon_1$）；sample std 下引理 I-A（隐函数/单调性 + 显式余项界）
  与 I-B（阈值移动）；顶点退化定理 $d\varepsilon/dt=-c_G\varepsilon^2$（指数 $3/2\to2$）；
  $\varepsilon_1(G)$/$\varepsilon_\star$ 的 $G=2,4,8,16$ 证书表；$G=2$ 盆地非空（见证见 C2）。
* **W2（命题 II）**：精确一步矩（闭式常数）；新引理"退化乘性扩散的随机吹起"（$\varepsilon^{1/2}$
  超鞅、$2\varepsilon^{-1/2}$ 下鞅、可选停时 $\mathbb E T_\rho$ 上界、噪声地板、$1-\delta$ 版本）；
  A=2 闭式核与停滞/吸收二分。
* **W3（命题 III）**：A=2 精确见证（$n\varepsilon_n$ 无极限、$\varepsilon_nt_n^2\to\infty$；
  (P) 类饱和吸收 $\to0$；对称镜像池 logit 精确鞅/停滞）；$120^\circ$ 池分位带与
  $\mathrm{Var}/E^2$；定理形式"$t^{-2}$ 只在 population-std + $\eta\to0$ 恢复"。

## 复现

```bash
cd /dat/projects/rl/grpo
python3 goal/run_all.py      # 写 goal/results/run_all.txt，退出码 0
```

## 纪律与不声称

* 每个命题都写清了量词（a.s./依概率/依分布/期望）与对 $(G,\eta,\delta)$ 的依赖。
* 数值只用于定位与核对；证据是 `proof/*.md` 的推导 + `certs.md` 的证书。
* 不声称：minimax 最优性、真实 LLM 实验、$|A|>3$ 的顶点图全局定理、$120^\circ$ 池随机链的
  $\limsup/\liminf$ 精确 a.s. 陈述、A=2 对称镜像池锁定概率的精确值（见 `certs.md` C5）。
