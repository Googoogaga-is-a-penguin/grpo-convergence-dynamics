# RLVR 实验套件（EXPERIMENT_PLAN.md 的实现）

`grpo/experiments/rlvr/` 下两个平台、四组实验、一套 JSONL 合并协议。

## 目录

```
synth/    合成 contextual-softmax 平台（linear / 2层 ReLU MLP，CPU 分钟级）
  common.py        策略、奖励、四算法臂、精确诊断（∇J_q, σ_q, π_q）
  runner.py        单 run 驱动：--exp exp1..4、--mode train|fixed
  gen_manifest.py  展开 Stage-1a 全部 sweep 配置 -> manifest.txt
  manifest.txt     1034 行，一行一个 run（本地生成，勿手改）
  run_sweep.py     进程池驱动：python3 run_sweep.py manifest OUT --par N --skip-done
llm/      LLM RLVR 平台（Qwen3.5 手写 LoRA，不依赖 peft）
  tasks.py         三类实验的 prompt 池 + 可复现 verifier
  train_llm.py     token 级 GRPO 训练器（四臂、JSONL、--resume、Q̂_t 诊断）
analysis/
  aggregate.py     合并所有 jsonl/json -> summary.json + exp*.png
```

## 锁定的合成环境（冒烟调参记录）

- **Exp1**：linear + `overlap=0.9` + `scales=1,1,20` + `mu=(0.5,0.3,0.2)`。
  冒烟确认 perprompt $J$ 净降（0.858 < 初值 1.12，600 步），drgrpo/globalstd
  恢复上升；MLP(hidden=64) 变体作为隐层耦合对照一并入 manifest。
- **Exp2**：`A=2, pref 0,1` 使两类梯度近对径（cos≈-0.9）；`eps_init=0.2,0.6`
  让多数类先饱和（σ₁ 小 → w₁ 放大），复制定理 21.2 的「低权多数类先到位、
  归一化放大其梯度压垮少数类」机制。冒烟确认 perprompt ε₂ 高原
  （~0.3–0.45）而 drgrpo/globalstd 单调降。e2c 变体从 θ*_J 滑落。
- **Exp3**：K=2 近抵消镜像（`mu=0.5,0.5, overlap=0.95`）。fixed 模式对
  计数向量精确枚举 E[g]（G=16,A=2 仅 17 项），测 |E[g]| 对 δ 的幂次
  与 g_N 的 sin 角噪声地板；train 模式测动态 horizon H(δ)。
- **Exp4**：K=4 相同二值任务，`eps0=0.1` 精确初始化（坐标下降 1500 轮），
  跟踪 per-prompt ε_n、all-same 冻结率、ε_n t_n² 分位带。

## 算法臂（两边一致）

`perprompt` (1/(s+δ) 或 1/√(s²+δ²)，p 由 --kernel 定) / `drgrpo` /
`globalstd`（跨 batch EMA，β=0.98，stop-grad）/ `hybrid`（λ/s_q+(1-λ)/s_glob）
/ `popema`（per-prompt EMA σ，仅 synth，用于 Exp4）。

## LLM 平台说明

- 手写 LoRA：冻结全模型 → 给 `q/k/v/o_proj + in_proj_qkv/z/b/a + out_proj`
  注入 r=16 fp32 adapter（0.8B 时 ~2.8M 参数；2B 按比例）。adapter 存
  fp32、base 存 bf16/fp32，forward 内 cast。
- `seq_logprobs` 用 hidden-state × lm_head 分块 + checkpoint 计算 token
  logprob，避免物化全 vocab logits（T4 上 OOM 的主要来源）。
- `--resume` 存 LoRA+opt+RNG+step 到 `ckpt_latest.pt`（每 --ckpt_every 步）。
- T4 (sm75) 不支持 bf16 → 用 `--dtype fp32`；L4 (sm89) 可用 bf16。

## JSONL schema（跨机合并键）

每步一行：`step, seed, config_hash, arm, J_t, J_q, s_q, s_glob,
all_same_frac, bq, wall_t`；每 eval_every 步附加 `Q_hat_t, cos_t, M_t`。
合成端还写 `eps_q, gJ_norm, F_norm, sigma_q`。`config_hash` = cfg 全量
md5 前 10 位；合并时按 (exp, arm, G, seed, config_hash) 对齐。

## Colab 执行（Stage 1a → 1b）

```bash
# VM 上
cd /content/work/code/synth
python3 run_sweep.py manifest.txt /content/work/out/synth --par 2 --skip-done
# LLM（0.8B 联调/正式 2B）
cd /content/work/code/llm && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 train_llm.py --exp exp1 --arm perprompt --model Qwen/Qwen3.5-2B \
    --dtype bf16 --lora_r 16 --B 8 --G 16 --steps 200 --max_new 192 \
    --eval_every 10 --ckpt_every 25 --seed 0 --out /content/work/out/exp1/ \
    --resume
```
