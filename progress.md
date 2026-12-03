# 进展

**快照冻结（TMLR 可投；COLT 2027 形状已够）**

- 数学：符号律（一般 $K$、$|A|$）→ 顶点吹起 + one-hot 图 Lyapunov（任意 $|A|\ge3$）→ **整片盆地 + 精确速率**：17.8-I（$K=3$，$\varepsilon_1=0.366025$，$201.70636041387/t^2$）→ 17.8-J（$\mu$-球 $r_\mu=0.06$）→ **20-A/20-B（任意 $K\ge3$，单假设 $(H_\Lambda)$，零数值常数）**；20-C 是认证反例（$(H)$ 对 $K\ge4$ 不够，$(H_\Lambda)$ 只贵 1.6%）。
- 计数：主定理 **22 / 3 / 5**；DAG **128 标号、acyclic、47U + 5C + open 5**（刚自查确认）。
- 口径：双假设残留已清零（`proof/20:8` 改单假设，全文 grep 无 `(H_Λ)+(H)`）；摘要/20-B/§10 三处一致。
- open（都写明缺什么）：$|A|\ge4$ 的 $(H)$-only（$(E)$：$Z=\{\Lambda\le0\}$ 无捕获集）、同宿/2-顶点环、一般 $K$ 的 Poincaré 映射、13.15″(a) 无参数判据、state-tied。
- 再上一档（COLT 2027）缺三件：$M_\Lambda$ 的区间 B&B、$M_\Theta$ 紧 8 倍、$H_{\tan}$ 归一化。

## RLVR 实验管线（2026-11-25，EXPERIMENT_PLAN.md Stage 1）

- 代码：`grpo/experiments/rlvr/`（synth/llm/analysis/colab + README），手写 LoRA（无 peft）、token 级 GRPO、四臂、JSONL schema、`--resume`、在线 $\hat Q_t/\cos_t$。
- 合成环境锁定：Exp1 lin+overlap0.9+scales(1,1,20) 复现 anti-learning（J 净降）；Exp2 A=2 对径+eps_init(0.2,0.6) 复现少数类高原；Exp3 K=2 近抵消镜像（fixed 模式对计数向量精确枚举 E[g]）；Exp4 eps0=0.1 精确初始化。
- Colab：账号同时只允许 1 个 GPU session（L4 无 entitlement）。单 T4 统一队列 `queue_all.sh`（MLP sweep 后台 CPU + 2B LLM 前台 GPU），双 supervisor 互备自动重建。T4 需 `--dtype bf16` + conv1d fp32 patch（sm75 无 bf16 conv kernel）。
- 运行中：rltrain2(T4) 跑 Exp1-perprompt seed0；MLP sweep 1034 runs；rltrain supervisor 等 T4 名额。

## Function Approximation (FA) 纯理论全支柱推广完成（2026-11-26）

- 证明文件：新增 [`grpo/proof/24-fa-trichotomy-sample-bias.md`](grpo/proof/24-fa-trichotomy-sample-bias.md)–[`grpo/proof/28-fa-statistical-minimax.md`](grpo/proof/28-fa-statistical-minimax.md) 与综合总报告 [`grpo/FA_REPORT.md`](grpo/FA_REPORT.md)（连同 [`grpo/proof/21-general-param.md`](grpo/proof/21-general-param.md) 与 `goal/w4` Cor W4.1a 完成对 `proof/11`–`23` 与 `goal/w1`–`w4` 的逐条 FA 推广）。
- 校验管线：[`grpo/experiments/r31_fa_trichotomy_sample.py`](grpo/experiments/r31_fa_trichotomy_sample.py)–[`r36_fa_verify_all.py`](grpo/experiments/r36_fa_verify_all.py) 全部 exit 0，含 FA 依赖 DAG 拓扑排序（0 环）与 9 个冻结 `goal/` MD5 完整性校验。
