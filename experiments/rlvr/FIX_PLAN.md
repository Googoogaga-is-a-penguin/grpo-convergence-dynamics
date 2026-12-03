# LLM 实验修复方案（交接给好卡那边执行）

## 1. 症状与根因（已确诊，非训练代码 bug）

2B + 现有 verifier 上，`all_same_frac ≈ 1.0`、`J_t` 恒定、`s_q = 0`、$\hat Q_t = 0$
——组内 8 条采样奖励完全相同 ⇒ advantage 恒为 0 ⇒ 训练空转。

直接证据（`exp1_perprompt_G8_s0.jsonl`，step 0–17）：

| 类 | 8 采样奖励观测 | 问题 |
| :-- | :-- | :-- |
| `fmt_json` | `[1,1,1,1]`、`[1,1,1,1]`、`[1,1,1,0.5]` | 太简单，几乎全对 |
| `fmt_count` | 多数 `1.0`，偶发 `0` | 方差偏低 |
| `math` | `[2,2,2,2]`、`[15,2,2,2]`、`[15,5,2,2]` | 所有样本都拿 2.0「尝试分」地板，方差被抹平 |

结论：**任务难度与奖励粒度不合格**，需要每个 prompt 的 8 条采样有 20%–80% 分化。

## 2. 已实施的修复（`llm/tasks.py`，本地已改好）

1. **`math`（大尺度类）** 改成两阶段、按中间量正确性给分的阶梯，删掉「长度 > 40 就给 2.0」的地板：
   - 20：`Answer:` 格式且最终答案正确
   - 14：正文出现正确最终数值
   - 8 / 6：第一阶段 `a op b` 正确（含 ≥2 个算式 / 否则）
   - 4：第二阶段乘积正确
   - 1：至少两个算式（有推理痕迹）
   - 0：其他
   数字难度提高为 `(3位数 ± 3位数) * 2位数`。
2. **`fmt_json`（小尺度类）** 改成 3 键 compact JSON（str + int + bool，键名随机），阶梯 1.0 / 0.75 / 0.4 / 0.15。
3. **`fmt_count`** 词串加长（更长计数、更难数）。
4. **`bin_math`（Exp2 少数类）** 改为 `(a + b) * c`，二元 verifier 不变（保持纯 `{0,1}`）。
5. **`bin_fmt`（Exp2 多数类）保持简单**——定理 21.2 的塌缩机制需要多数类高准确率（$\sigma_1$ 小）。

## 3. 重启前 5 分钟验收（必须做，否则可能再空转一晚）

```bash
cd grpo/experiments/rlvr/llm && python3 - <<'EOF'
import torch, tasks, train_llm as T
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL)
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
for exp in ["exp1", "exp2"]:
    pool = tasks.build_pool(exp, 1234)
    for c in pool["classes"]:
        for it in [x for x in pool["items"] if x["cls"] == c][:3]:
            ids = tok(T.chat_ids(tok, it["prompt"]), return_tensors="pt").to("cuda")
            out = m.generate(**ids, max_new_tokens=128, do_sample=True,
                             temperature=1.0, top_p=1.0,
                             pad_token_id=tok.eos_token_id,
                             num_return_sequences=8)
            txts = tok.batch_decode(out[:, ids.input_ids.shape[1]:],
                                    skip_special_tokens=True)
            print(exp, c, [it["verify"](t) for t in txts])
EOF
```

**合格判据**：每个类至少 1/3 的 prompt 满足「8 采样奖励 std > 0」，且通过率落在
0.15–0.85。不达标就调难度（`math` 数字位数、`fmt_json` 键数），不要直接开跑。

## 4. 正式 run 配置（2B，seed=0，Colab 已经验证可跑）

```bash
# 通用：--model Qwen/Qwen3.5-2B --lora_r 16 --lr 1e-5 --seed 0 --resume
#       --max_new 128 --eval_every 30 --eval_n 3 --eval_G 4 --eval_max_new 64
#       --ckpt_every 50
```

| 实验 | arm | mu | B | G | steps | out |
| :-- | :-- | :-- | --: | --: | --: | :-- |
| Exp1 | perprompt | 0.5,0.3,0.2 | 2 | 8 | 120 | e1_s0_perprompt |
| Exp1 | drgrpo | 0.5,0.3,0.2 | 2 | 8 | 120 | e1_s0_drgrpo |
| Exp1 | globalstd | 0.5,0.3,0.2 | 2 | 8 | 120 | e1_s0_globalstd |
| Exp1 安全区 | perprompt | 0.2,0.2,0.6 | 2 | 8 | 120 | e1safe_s0_perprompt |
| Exp2 | perprompt | 0.95,0.05 · 0.90,0.10 · 0.75,0.25 | 4 | 8 | 100 | e2a_s0_perprompt_r* |
| Exp2 | drgrpo | 同上三比例 | 4 | 8 | 100 | e2a_s0_drgrpo_r* |
| Exp2 | globalstd | 0.95,0.05 · 0.90,0.10 | 4 | 8 | 100 | e2a_s0_globalstd_r* |

驱动脚本：`colab/queue_all.sh`（已按此表更新；`run()` 里就是上面这套参数）。

## 5. 移植到好卡上的注意事项

1. **LoRA 是手写的**（无 peft 依赖）：`inject_lora` 先冻结全模型，再给
   `q/k/v/o_proj + in_proj_qkv/z/b/a + out_proj` 注入 r=16 的 fp32 adapter
   （0.8B ≈ 2.8M，2B ≈ 7.4M 参数）。**不要**用 `--lora_targets proj`
   粗匹配，会把 delta-net 全层包进去（260M 参数）。
2. **`patch_conv_fp32` 只有 T4（sm75）需要**——bf16 conv1d 在 Turing 上无
   kernel。sm80+ 直接删掉该调用，全程 bf16 即可。
3. **`seq_logprobs` 的 hidden→lm_head 分块 + checkpoint 必须保留**：
   vocab 248k，物化全 logits 会 OOM。训练用 `chunk=8`，`class_grads` 用
   `chunk=4, t_chunk=4`。
4. **评测纪律**：`eval_every=30`（随机梯度评估太贵），`class_grads` 用固定
   eval 集的 per-class PG 向量算 $M_t$、$\hat Q_t$、$\cos_t$；`s_glob` 是
   跨 batch 奖励 std 的 EMA（β=0.98，stop-grad）。
5. **JSONL 合并键**：`step, seed, config_hash (=cfg md5 前 10), arm, J_t,
   J_q, s_q, s_glob, all_same_frac, bq, wall_t`，每 30 步附
   `Q_hat_t, cos_t, M_t`。跨机合并按 `(exp, arm, G, seed, config_hash)`。
6. **断点**：`ckpt_latest.pt`（LoRA+opt+RNG+step），`--resume` 自动接；
   被抢卡/重启不丢进度。

## 6. 范围（按用户要求）

- **只跑 Stage 1a/1b 的 seed=0 部分**：Exp1 / Exp2 上表 8 个 run。
- **不跑**：`seed ≥ 1`、$G\in\{4,8,32\}$ 扫描、Exp4 LLM、4B、Full-FT
  ——这些交给已有更好卡的那条线。
- MLP 合成套件（Exp1–4 全量 1034 runs）在被叫停时已完成 **874/1034**
  （Exp1 140/192、Exp2 65/126、Exp3 632/632 全中、Exp4 37/96），产物已拉回
  `grpo/experiments/rlvr/results_colab/synth/`（493 MB）。
  续跑只需 `python3 run_sweep.py manifest.txt OUT --par N --skip-done`；
  `run_sweep.py` 的幂等判定已修（按 `_d*_` 前缀 glob + 「写满步数才算完成」），
  之前的 `1e-4` vs `0.0001` 命名不一致会导致误判重跑，现已不成立。
- 缺的 160 个 run 主要是 Exp2 的 tail（globalstd / G-scan）和 Exp4（噪声地板
  长时间跑），都是最容易重跑的部分。
