# 交接文档：PRO 6000 上跑 LLM RLVR 实验

> 更新时间：2026-11-25 15:35。给接手的 agent。前置阅读：`grpo/experiments/rlvr/FIX_PLAN.md`、`grpo/EXPERIMENT_PLAN.md`。

## 1. 连接方式

```bash
ssh -p 30042 root@connect.weste.seetacloud.com
# 密码：OaUWCPiiHd8AzL3AsCJM8v5b6h1xAqf8
# 本机可用 sshpass：
sshpass -p 'OaUWCPiiHd8AzL3AsCJM8v5b6h1xAqf8' ssh -o StrictHostKeyChecking=no -p 30042 root@connect.weste.seetacloud.com
```

机器信息：

- GPU：**NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition，97887 MiB（~96GB）**，sm120，驱动 595 / CUDA 13.2，功耗上限 300W（Max-Q 版）。bf16 matmul 实测 ~283 TFLOPS。
- CPU 环境：Python **3.12.3**，解释器在 `/root/miniconda3/bin/python`（系统没有 `python`/`python3` 在默认 PATH，必须先 source 环境脚本）。
- 磁盘：`/` 30G（系统盘），`/root/autodl-tmp` 50G（数据盘，放模型/输出）。注意数据盘只有 50G，4B(9.3G)+2B(4.3G)+0.8B(1.7G)+checkpoint 要盯着别撑爆。
- 网络：远端直连 modelscope/hf-mirror 只有 ~2MB/s；本机到远端 ssh 上传 ~11.5MB/s。**下载必须走本地中转**（见 §4）。

**每次远程开 shell 的第一步永远是：**

```bash
source /root/autodl-tmp/env.sh
```

`env.sh` 内容（已写入 `/root/.bashrc`，但非交互式 ssh 命令不读 bashrc，必须手动 source）：

```bash
export PATH=/root/miniconda3/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
```

## 2. 软件环境状态

- `torch 2.8.0+cu128`（预装，可用）、`numpy 2.3.2`、`transformers 5.24.0`（已 pip 装，支持 Qwen3.5 的 qwen3_5 架构）。
- `flash-linear-attention 0.6.0` 已装但**导入报错**（`cannot import name 'extra' from triton.experimental.gluon.language`，triton 3.4.0 版本不匹配）→ 实际上 transformers 会静默回退到**参考 PyTorch 实现**（正确但慢 ~2–3×）。
- `causal_conv1d` 源码编译中/可能失败（同样受 triton/编译器影响）。没有它就回退参考 impl，功能不受影响。
- **建议**：不折腾 fla/conv1d 也能跑通；若要提速再单独解决 triton 版本（这是性能优化，不是正确性必需）。

## 3. 代码位置与已做修改

远端代码：`/root/autodl-tmp/rlvr/`（从本机 `grpo/experiments/rlvr/` 打包同步，md5 已核对一致）。

已做的修改（相对原始交接版本）：

1. `llm/tasks.py`：已含 FIX_PLAN §2 的难度/奖励修复（3 键 compact JSON、阶梯 math 删地板、bin_math 改 `(a+b)*c`、fmt_count 加长）。**这是任务难度修复，尚未经过真实 GPU 验收**（FIX_PLAN 自己也说没测）。
2. `llm/train_llm.py`：`patch_conv_fp32` 改为只在 sm<80 调用（sm120 上全程 bf16，避免无谓 fp32 conv）。
3. 新增 `llm/accept_check.py`：FIX_PLAN §3 的 5 分钟奖励分化验收脚本（见 §6）。

## 4. 模型状态（关键：还没下载完）

远端 `/root/autodl-tmp/models/`：

| 模型 | 状态 |
| :-- | :-- |
| `Qwen3.5-0.8B` | ✅ 完整（safetensors 1746942600 字节 + 全部小文件） |
| `Qwen3.5-2B` | ⏳ **上传中**，safetensors 约 2.8/4.55 GB，小文件（index/tokenizer/vocab 等）在 safetensors 之后才传，**此刻还不完整** |
| `Qwen3.5-4B` | ❌ 未开始（本地也只有 16K 元数据） |

**中转方案（务必用这个，远端直连太慢）：**

- 本机脚本：`/tmp/opencode/relay/relay2.sh`，本地模型目录 `/tmp/opencode/relay/Qwen3.5-2B/`、`Qwen3.5-0.8B/`（本地 2B/0.8B 权重已完整下载好）。
- 用法：
  ```bash
  cd /tmp/opencode/relay
  MSMODEL=Qwen/Qwen3.5-2B nohup bash /tmp/opencode/relay/relay2.sh /tmp/opencode/relay/Qwen3.5-2B > 2b.relay.log 2>&1 &
  ```
  逻辑：本地 `curl` 从 modelscope 拉（~15MB/s）→ `cat | ssh 'cat > dest'` 管道上传（~11.5MB/s）→ 校验远端字节数。
- 4B 尚未本地下载。补下载：
  ```bash
  cd /tmp/opencode/relay
  MSMODEL=Qwen/Qwen3.5-4B nohup bash relay2.sh /tmp/opencode/relay/Qwen3.5-4B > 4b.relay.log 2>&1 &
  ```
  （`/tmp/opencode/relay/Qwen3.5-4B/files.txt` 已生成好；本地目录会自动下载。）
- **坑**：不要同时起多个 relay 写同一模型（`cat >` 会截断重写，我第一次就因此反复重置）。确认 `ps aux | grep relay` 只有一个再启动。
- **坑**：所有 ssh 命令用绝对路径，别用相对 `models/`（每个 ssh 会话 cwd 是 `/root`，不是 `/root/autodl-tmp`）。
- 断点：relay 会按字节数跳过已完整的文件，中断后重跑即可续。

## 5. 已完成 / 待做

**已完成：**

- 远端环境装好（transformers 5.24、fla/cc 尝试安装）。
- 代码同步 + 2 处修改 + 验收脚本。
- `Qwen3.5-0.8B` 全链路 smoke test 通过：`/root/autodl-tmp/out/smoke_08b/exp2_perprompt_G4_s0.jsonl`（2 步，模型加载/LoRA 注入/generate/logprob/backward/$\hat Q_t$ 诊断全程无报错）。smoke 里 `J=nan` 是 `B=2` 分到两个类导致空类 mean 的假象，`B>=4` 不会出现。
- 队列脚本已写好并推到远端 `/root/autodl-tmp/queue_pro6k.sh`（按 FIX_PLAN §4 参数）。

**待做（按顺序）：**

1. 等 2B 传完（小文件也要等齐，缺 tokenizer.json 会加载失败）——校验：`ls /root/autodl-tmp/models/Qwen3.5-2B/` 应有 config/tokenizer.json/tokenizer_config/vocab/merges/index.json/preprocessor 等全部文件。
2. **先跑验收，别直接开训**（见 §6）。
3. 验收通过 → 后台启动队列（见 §7）。
4. 4B 下载 + 队列 Phase 4。
5. 回传结果：`/root/autodl-tmp/out/` 用 `tar czf - | ssh` 拉回本机，或用现有 `rsync` 习惯。

## 6. 开训前必做的验收（FIX_PLAN §3，5 分钟）

```bash
/tmp/opencode/pro6k.sh 'source /root/autodl-tmp/env.sh; cd /root/autodl-tmp/rlvr/llm && python accept_check.py /root/autodl-tmp/models/Qwen3.5-2B 4'
```

（`pro6k.sh` 是本机写好的 ssh 包装：`sshpass ... ssh -p 30042 ... "$@"`，在 `/tmp/opencode/pro6k.sh`。）

判据：每类至少 1/3 prompt 的 8 采样奖励 `std>0`，通过率落在 0.15–0.85。看到大量 `BAD` 就调难度：

- math 太难/全 0 → 降低位数（`tasks.py` 里 `make_math` 的 `digits`/c 范围）。
- fmt_json 全对 → 加键或加随机值。
- 改完 `tasks.py` 重新同步（`tar czf` + scp + 解包到 `/root/autodl-tmp/rlvr`）再验收。

**不要跳过这步**——原交接记录显示未修时 `all_same_frac≈1.0`、`J_t` 恒定、训练完全空转。

## 7. 启动训练队列

```bash
/tmp/opencode/pro6k.sh 'cd /root/autodl-tmp && nohup bash queue_pro6k.sh > queue.log 2>&1 & echo started'
# 监控
/tmp/opencode/pro6k.sh 'tail -20 /root/autodl-tmp/queue.log; ls /root/autodl-tmp/out/'
# 停止（当前 run 结束后退出）
/tmp/opencode/pro6k.sh 'touch /root/autodl-tmp/STOP'
```

队列内容（`queue_pro6k.sh`，严格按 FIX_PLAN §4 参数）：

- Phase 0（seed=0，主图）：Exp1 三臂 perprompt/drgrpo/globalstd（B=2,G=8,steps=120,max_new=128）+ 安全区对照；Exp2 三比例 0.05/0.10/0.25 × 三臂（B=4,G=8,steps=100）。
- Phase 1：seed=1,2 重复 Exp1/Exp2。
- Phase 2：Exp2 G∈{4,8,16,32} 扫描（ratio≈0.08，perprompt vs drgrpo）。
- Phase 3：Exp4（max_new=64，6 seeds，G∈{4,16}，perprompt vs globalstd）。
- Phase 4：4B 抽检（Exp2/Exp1，perprompt vs drgrpo）。
- 每 run 输出 `out/<name>/`，完成打 `RUN_DONE`，`--resume` 自动续；`queue.log` 有每 run START/DONE/FAIL。

单 run 耗时未知（本次未实测 2B 真实吞吐）。**第一次务必先手动跑 1–2 步测吞吐**，再决定是否调大 `B`/`G`：

```bash
/tmp/opencode/pro6k.sh 'source /root/autodl-tmp/env.sh; cd /root/autodl-tmp/rlvr/llm && python train_llm.py --exp exp2 --arm perprompt --model /root/autodl-tmp/models/Qwen3.5-2B --dtype bf16 --lora_r 16 --mu 0.9,0.1 --B 4 --G 8 --steps 2 --max_new 128 --eval_every 99 --ckpt_every 99 --seed 0 --out /root/autodl-tmp/out/bench_2b 2>&1 | tail -20'
```

看 `train.log` 里每步 `wall_t` 增量估每步耗时。

## 8. 已知坑汇总

1. 非交互 ssh 不读 `.bashrc` → 每条命令先 `source /root/autodl-tmp/env.sh`。
2. 相对路径 `/root` vs `/root/autodl-tmp`，一律写绝对路径。
3. fla 导入报错 → 回退参考 impl（慢但正确），transformers 会自动处理，看到那行 Warning 属正常。
4. `use_cache=True is incompatible with gradient checkpointing` 警告正常。
5. 多 relay 并发写同一文件会互相截断，务必单进程。
6. 2B/4B 的 config 是 `Qwen3_5ForConditionalGeneration`（多模态包装），`AutoModelForCausalLM` 能正确加载文本部分（0.8B smoke 已验证）。
7. 数据盘 50G：3 个模型 + 输出若不够，先删 `out/smoke_*`、`out/bench_*` 和 `/root/autodl-tmp/hf`（旧的 huggingface 缓存残留）。
