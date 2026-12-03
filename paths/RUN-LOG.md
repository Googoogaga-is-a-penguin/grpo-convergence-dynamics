# 子代理并行运行记录

> 本文件记录本次 GRPO 收敛性研究中，主 agent 通过 extended-subagent 插件实际派生的五条独立路径。  
> 会话 ID 来自 `spawn` 返回与 `agent_list` 状态；文件时间戳对应当天的实际产出。  
> 说明：文件本身不是“会话数”的密码学证明，但给出了可复核的 session id、模型、分组和产出路径。

## 分组

- group id: `grpo-paths-1`
- 全部 5 个 subagent 共享同一反馈组；组完成通知在全部达到终态后触发。
- 主 agent session: `ses_e72261c41ffezwqiULTY5UrnSQ`

## 路径列表

| 路径 | subagent 名称 | session id | 模型 | variant | 任务 | 状态 | 主产出 |
|---|---|---|---|---|---|---|---|
| A | `path-a-bias` | `ses_e721d6bfcffe6zL5gClR9Eue6Y` | `dawnfm/deepseek-v4-pro` | high | 群组标准化偏差、精确恒等式、长度归一化 | idle（完成） | `paths/path-A.md`, `paths/path-A/numerics.py` |
| B | `path-b-sa` | `ses_e721d6bfcffdpDoJRGFCjqp4s0` | `dawnfm/deepseek-v4-pro` | high | 带偏差随机逼近、有限时间界、K>1 框架 | idle（完成） | `paths/path-B.md` |
| C | `path-c-global` | `ses_e721d6bfbffee7kE0cBNt5m2D7` | `dawnfm/deepseek-v4-pro` | high | tabular softmax 全局性、数值验证 | interrupted（主 agent 中止；文件顶部有修正说明） | `paths/path-C.md`, `paths/path-C/verify_tabular.py` |
| D | `path-d-counter` | `ses_e721d6bfaffeSQSK20wbBQEGLA` | `dawnfm/deepseek-v4-pro` | high | 反例、下界、假设必要性 | idle（完成） | `paths/path-D.md`, `paths/path-D/*.py` |
| E | `path-e-lit` | `ses_e721d6bfaffdOWrYahb7QRrGFL` | `dawnfm/deepseek-v4.1-flash` | high | 文献检索、定理摘录、gap 分析 | idle（完成） | `paths/path-E.md`, `paths/path-E/sources.tsv`, `paths/path-E/queries.md` |

## 主流程监控与纠偏

主 agent 在路径运行期间和完成后做了以下核验（详见 `SYNTHESIS-NOTES.md`）：

- Path A：拒绝其把 2-action collinearity 误写成方向偏差下界的“定理 7”；接受精确恒等式、$O(1/G)$ 分解、$G=2$/长度归一化结论。
- Path B：拒绝其“引理 3.2（liminf + 增量→0 ⇒ lim=0）”；主 proof 改用 ODE 极限集定理。Path B 的有限时间界/liminf 框架被吸收。
- Path C：用 $H=2$ tied/parameter-shared 反例否定其“full MDP 稳定点全局”定理；主 proof 将全局性限制到 bandit/contextual population、gradient dominance、time-dependent policy。
- Path D：把“矩阵预条件”降级为“非共线数值观察”；接受探索/clipping/长度反例。
- Path E：采用其 KL 有效系数与 std population 极限的提醒；在 `proof/03-sa.md` §3.6 / `report.md` §3.8 修正。

## 备注

- Path C 的数值脚本在 2026-10-31 02:09 左右被主 agent 中止，因为其 full MDP 全局定理已被 $H=2$ 反例否定；文件顶部保留主 agent 的修正说明。
- 所有路径产出均在 `grpo/paths/` 下；最终结论以 `grpo/report.md` 与 `grpo/proof/` 为准。

## Review #2 独立审计（group `grpo-review2`）

| 路径 | subagent 名称 | session id | 模型 | variant | 任务 | 主产出 |
|---|---|---|---|---|---|---|
| F | `path-f-novelty` | `ses_e6ff9da55ffeN4HEzfGQAOMlyW` | `dawnfm/deepseek-v4.1-flash` | high | 精确抵消/global-std 的原创性与撞车审计 | `paths/path-F.md`, `paths/path-F/` |
| G | `path-g-check` | `ses_e6ff9da54ffet9QRbt7FZFbYoJ` | `dawnfm/deepseek-v4-pro` | high | 独立逐式验证精确抵消、global-std、有限步界 | `paths/path-G.md`, `paths/path-G/` |

这两个审计是为回应 `review.md` 的 S1 与新颖性意见而启动；结果将在完成后追加到 `paths/SYNTHESIS-NOTES.md`。

## Review #2 第二轮（同一 group `grpo-review2`，2026-10-31）

Path F 第一轮判定：std 机制已被 2510.23049/2607.00152 覆盖，global-std 算法已有 REINFORCE++ 2501.03262 等先例，一般类抵消是“归一化定义 + 对称例子”的同义反复。主 agent 据此把主结果升级为**缺陷律 + 有限步下界**，并向 F/G 发送第二轮任务：

| 路径 | 新增任务 | 新增产出 |
|---|---|---|
| F | 审计缺陷律（一般 $w$ 的 $D/B$ 公式）、精确有限 $G$ 公式（$g=(\mu_0-\mu_1)s_X$）、有限步下界（$\Omega(1/\delta)$/$\Omega(1/\delta^2)$）是否已有先例 | `paths/path-F.md` 追加节 / `path-F2.md` |
| G | 独立验证缺陷律、精确有限 $G$ 公式、population/stochastic 下界常数、两种平滑的 $\lvert D\rvert$ 下界、反例搜索 | `paths/path-G.md` 追加节 / `path-G/*.py` |

新增数值证据：`experiments/verify_defect_law.py` → `defect_law_results.md`（有限 $G$ 公式误差 $\le8.3\times10^{-17}$，pilot 抵消 $\le2.8\times10^{-16}$，加法斜率 $1.000$，二次斜率 $2.000$，$H\propto1/\delta$）。

## 独立验收后的修正轮（2026-10-31）

验收指出 8 个问题，主 agent 逐条修正（详见 `paths/SYNTHESIS-NOTES.md` 的“独立验收后的修正”）：

1. 路径wise “从不移动” → 区分耦合路径wise 零与独立采样零期望 drift（θ 为零均值鞅）；
2. 引理 2.2 的 θ 依赖 → 证明先固定 θ；
3. 定理 8.9 的 κ 因子 2；
4. 样本 std 的 C_D（二次平滑 ≈0.54，27/32 只用于独立权重）；
5. H 表补 (1-1/G)、改用 |D| 上界（105.3/1032/1.03e4，Δ=0.45 下界 90.9/77）；
6. 随机模拟改为独立权重 + 27/32，并新增样本 std 的 §12 模拟（2.2443 vs 2.2415）；
7. pilot 误差改为乘性 κ 界（无 δ_s² 项）；
8. B≠0 改为 ∇J≠0。

新增/更新数值：`defect_law_results.md` §6/§11/§12；`report.md` §0 验收后修正、§4.2、§5.3、§6.3。
