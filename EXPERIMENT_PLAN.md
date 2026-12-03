# RLVR 实验验证计划：检验 GRPO 归一化动力学的四个可证伪理论预测

> **定位说明**：本实验计划旨在针对本项目提出的四个核心理论预测进行**高精度、可证伪的机制性诊断验证**，而不是做无差别的通用大模型刷榜（SOTA chasing）。我们明确承认并引用已有实证（如 *Why GRPO Needs Normalization*, `2601.23135` 在常规单尺度平均基准上观察到 per-prompt std 优于 global-std），因此本计划专门瞄准理论所预言的**四大非平凡边界与失效机制**：多尺度/冲突 rubric 下的在线符号律反转、纯二值 `{0,1}` RLVR 下的少数 prompt 塌缩、平滑核阶数标度律，以及有限组大小 $G$ 在近确定性区的退化与速率不可复现性。
>
> **执行策略**：采用 **“Colab 先行（调试 + 轻实验 + 正式 `seed=0` 基线） $\to$ 24h RTX 4090 接力（零重复补齐剩余 seeds 与大模型确认）”** 的无浪费接力流水线。

---

## 一、 统一实验设定与对照基线

### 1.1 分层模型平台（2026 年底最新开源小模型体系）
1. **Tier 1（调试 / 轻量扫描 / Colab T4 专用）**：
   - **合成连续参数化平台**：线性 Softmax & 双层 MLP 上下文策略（直接跑满 $G\in\{4,8,16,32\}$、$\delta\in\{10^{-1},10^{-2},10^{-3},10^{-4}\}$ 与 $\ge 20$ seeds，交叉验证理论公式与网络隐层耦合，以及 **SGD vs AdamW**）。
   - **轻量 LLM RLVR 平台**：**`Qwen/Qwen3.5-0.8B`**（已缓存于本机 `~/.cache/huggingface/hub/`，零下载成本，用于全链路代码联调、Exp 3 完整平滑核消融及可选轻量化统计对照）。
2. **Tier 2（主实验主力模型）**：
   - **`Qwen/Qwen3.5-2B`**（主力 LoRA `r=16/32`，关闭 thinking 模式 `enable_thinking=False`，严格控制生成长度 `max_new_tokens=64–192`；计算 $\hat Q_t$ 时直接截取 LoRA 适配器梯度，几乎零额外显存开销）。
3. **Tier 3（规模外推与 Full-FT 确认，仅在 4090 接力阶段执行）**：
   - **`Qwen/Qwen3.5-4B`**（LoRA）抽检 Exp 2 与 Exp 1 最核心对照点 + **`Qwen3.5-2B` Full Fine-Tuning** 抽检 Exp 2，用于堵死审稿人“是否只在 2B 或 LoRA 上成立”的质疑。
4. **纯 Transformer 架构兼容备选**：
   - `Qwen3.5` 采用 Gated DeltaNet + Attention 混合架构；若训练/gradient-hook 框架出现算子兼容问题，则无缝切换至同代纯 Transformer 开源权重 **`Qwen/Qwen3-1.7B` / `Qwen/Qwen3-4B`**（不再使用过时的 `Qwen2.5`）。

### 1.2 四个标准算法臂（所有实验共享）
为严格剥离变量，四个对照臂使用完全相同的采样预算（每步 $B$ 个 prompt、每个 prompt 采 $G$ 条回复）、相同生成设置（`enable_thinking=False`）与相同的优化器（固定学习率，无 warmup 干扰；主体实验关闭 PPO clipping，或另行单独检验 clipping 消融）：
1. **Standard GRPO（Per-prompt Sample Std）**：$\hat A_{q,i} = \frac{R_{q,i}-\bar R_q}{s_q + \delta}$（默认 $1/G$ 有偏 std）。
2. **Dr. GRPO（Unnormalized / Constant Scale）**：$\hat A_{q,i} = R_{q,i}-\bar R_q$（无标准差归一化）。
3. **Global-Std GRPO（REINFORCE++ Style）**：$\hat A_{q,i} = \frac{R_{q,i}-\bar R_q}{s_{\rm glob}}$，其中 $s_{\rm glob}$ 采用跨 batch 的停梯度 EMA 全局标准差（贴合定理 4.1 的独立尺度假设）。
4. **Hybrid / $\hat Q$-Gated GRPO（可选对照）**：$w_q = \lambda/s_q + (1-\lambda)/s_{\rm glob}$ 或 $w_q = 1/\max(s_q, s_{\min})$。

---

## 二、 四个核心诊断实验设计

### 实验 1：多尺度冲突 Rubric RLVR 下的在线符号律诊断（检验定理 1.1、21.1 与 21.3）

* **检验目标**：验证在现实的多目标/rubric 奖励下，当大尺度维度与小尺度维度的 prompt 梯度发生几何冲突时，经验二次型 $\hat Q_t < 0$ 是否能**在线预警并解释真实总回报 $J_t$ 的下降或停滞**，且 Global-Std / Dr. GRPO 能恢复正常上升。
* **任务与奖励构造**（`Qwen3.5-2B` LoRA，200 步，`enable_thinking=False`, `max_new_tokens=192`）：
  构造含 $K=3$ 类异质 prompt/任务子集的混合池（每步按混合权重 $\mu=(0.50, 0.30, 0.20)$ 采样）：
  - **Prompt 类 1 & 2（小尺度格式/约束型，奖励范围 $[0, 1]$，$\sigma_{1,2}\approx 0.3$）**：例如严格 JSON 格式 + 精确字数约束验证 / 简短回答验证。
  - **Prompt 类 3（大尺度数学推理型，奖励范围 $[0, 20]$，$\sigma_3\approx 8\text{--}10$）**：例如 GSM8K / MATH 多步推理评分（正确得 $+20$，步骤部分得分 $+5$，错误 $0$），且在设计上使类 1/2 的偏好（如“极简输出/特定模板”）与类 3 的偏好（“展开多步推理”）在策略梯度方向上呈负相关（$\cos(\nabla J_1, \nabla J_3) < 0$、$\cos(\nabla J_2, \nabla J_3) < 0$）。
* **核心观测量**：
  1. 在线记录真实总期望回报 $J_t = \sum_q \mu_q \bar R_{q,t}$ 与各分任务回报 $J_{q,t}$；
  2. 每隔 10 步抽取固定验证 mini-batch 计算各任务类的策略梯度向量 $g^{(q)}_{\rm val}$（直接取 LoRA 适配器全部参数梯度，零额外显存压力），计算经验梯度余弦矩阵 $\hat M_t$、经验标准差 $\hat\sigma_{q,t}$ 与**在线符号律诊断量**：
     $$\hat Q_t = \kappa_G\,\mu^\top D_{\hat\sigma_t} M_t \mu, \qquad \cos_t = \frac{\langle \nabla \hat J_t, \hat g_t\rangle}{\|\nabla \hat J_t\|\,\|\hat g_t\|}.$$
* **实验矩阵与随机种子**：反学习区 $\mu=(0.5, 0.3, 0.2)$ × 4 臂（Standard GRPO / Global-Std / Dr. GRPO / Hybrid）× 3 seeds（`seed=0` 在 Colab L4 跑完并固化，剩余 `seed=1,2` 在 4090 接力）+ 安全区对照 $\mu=(0.2, 0.2, 0.6)$ 2 runs。
* **理论预期与证伪标准**：
  - **预期**：在 $(0.5, 0.3, 0.2)$ 混合下，Standard GRPO 出现持续的 $\hat Q_t < 0$（$\cos_t < 0$）窗口，伴随类 3 正确率暴跌导致总加权分 $J_t$ 显著低于初值或低于 Dr. GRPO / Global-Std；而 Global-Std 全程保持 $\hat Q_t > 0$ 且 $J_t$ 单调提升。
  - **证伪条件**：若 $\hat Q_t$ 连续为负但 $J_t$ 仍稳步上升（说明梯度余弦投影与高阶曲率/Adam动量抵消了反向效应），或 Global-Std 同样出现相同程度的退化，则该预测在真实 LLM 上被证伪。

---

### 实验 2：纯二值 $\{0,1\}$ Verifier 下的少数 Prompt 塌缩相变（直接检验定理 21.2）

* **检验目标**：验证定理 21.2 揭示的“**即使全任务均为标准 $\{0,1\}$ 二值对错验证器**，仅靠难度异质与混合权重不平衡，per-prompt std 归一化仍会驱动模型越过全局最优 $\theta^\star_J$、彻底牺牲少数 prompt 准确率，且增大 $G$ 反而加剧塌缩”。
* **任务与奖励构造**（`Qwen3.5-2B` LoRA，200 步，`enable_thinking=False`, `max_new_tokens=128`）：
  使用纯粹的 $\{0,1\}$ 精确匹配（Exact Match）验证器，构造一对存在表征冲突的二值任务（如：任务 1 为高权重基础指令遵循/特定极简输出格式题，初始通过率偏高；任务 2 为低权重且依赖多步推导或相反模板模式的推理题）。
  - 先用 SFT / warmup 将初始策略调至两者均有中等通过率（或先跑少量 Dr. GRPO 接近真实最优解 $\theta^\star_J$，再切换至 Standard GRPO 观察是否沿 $\hat Q<0$ 从最优点“滑落”）。
* **核心观测量**：
  1. 少数 prompt 准确率 $p_2(t)$ 随步数的演化轨迹；
  2. 全局加权准确率 $J_t = \mu_1 p_1(t) + \mu_2 p_2(t)$ 的峰值与最终稳态值（记录相对 Dr. GRPO / Global-Std 的准确率损失 $\Delta J = J_{\rm Dr.GRPO} - J_{\rm GRPO}$）；
  3. 验证 $G$ 越大（$G\in\{4, 8, 16, 32\}$），样本 std 越逼近 population std 的完全塌缩行为（定理 21.2(c) 预言）。
* **实验矩阵与随机种子**：
  - **2a（相变扫描）**：固定 $G=16$，$\mu_2/\mu_1 \in \{0.05, 0.10, 0.25\}$ × (GRPO / Dr. GRPO / Global-Std) × 3 seeds（`seed=0` 在 Colab L4 验证与固化，`seed=1,2` 在 4090 跑完）；
  - **2b（杀手图：$G$ 扫描）**：固定塌缩区 $\mu_2/\mu_1\approx 0.08$，扫 $G\in\{4, 8, 16, 32\}$ × (GRPO vs Dr. GRPO) × 3 seeds（复用 $G=16$ 结果，仅在 4090 补其余 $G$）。
* **理论预期与证伪标准**：
  - **预期**：随着 $\mu_2/\mu_1$ 跨过相变阈值，Dr. GRPO / Global-Std 保持 $p_2 > 0$ 且总准确率达到较高平台；Standard GRPO 则系统性地压低 $p_2(t)$，且 $G$ 越大塌缩越严重（$G=32$ 显著比 $G=4$ 更偏离 $\theta^\star_J$）。从 $\theta^\star_J$ 附近重启 Standard GRPO 时，出现 $J_t$ 净下降。
  - **证伪条件**：若增大 $G$ 并未加剧 $p_2$ 偏移，或在所有 $\mu_2/\mu_1$ 比例下 Standard GRPO 与 Dr. GRPO 稳态 $p_2$ 无统计学差异（95% bootstrap CI 重叠），则定理 21.2 的实际相关性被证伪。

---

### 实验 3：平滑核阶数标度律——`std + eps` vs `sqrt(std^2 + eps^2)`（检验定理 2.1、3.4 与 23.2）

* **检验目标**：检验实践中最常被忽视的数值稳定化超参 $\delta$（如 TRL 默认 `std + 1e-4`）是否如定理 3.4、2.1 与 23.2 所预言：在近抵消/异尺度冲突下，加法平滑（$p=1$）产生 $\Theta(\delta)$ 漂移与 $H=\Theta(\delta^{-1})$ 步长预算（样本分辨率 $\Theta(\delta^{-2})$），而二次平滑 $\sqrt{s^2+\delta^2}$（$p=2$）产生 $\Theta(\delta^2)$ 漂移与 $H=\Theta(\delta^{-2})$ 预算，同时在 $\delta^p \lesssim 1/G$ 时被样本 std 的 $O(1/G)$ 偏置接管饱和。
* **任务与奖励构造**（**全部在 Colab T4/MLP 上完整跑完，不占用 4090**）：
  1. **可控合成 MLP 镜像/近抵消实验**（精确检验幂次斜率）：两个互逆/近正交特征 prompt，奖励尺度比 $c=10$，近平衡混合。
  2. **轻量 LLM 对照消融（`Qwen3.5-0.8B` LoRA）**：在实验 1 的多尺度 rubric 环境下构造近抵消混合，对比两种平滑核：
     - **Additive（$p=1$）**：$w_q = 1/(s_q + \delta)$
     - **Quadratic（$p=2$）**：$w_q = 1/\sqrt{s_q^2 + \delta^2}$
* **核心观测量**：
  - 固定小学习率 $\eta$ 下达到目标回报提升所需的步数 $H(\delta)$，拟合 $\log H$ 对 $\log(1/\delta)$ 的回归斜率；
  - 固定策略点处不同样本量 $N$ 下的经验梯度方向余弦误差 $\sin\angle(\bar g_N, \mathbb E[g])$，检验信噪比标度与 $1/G$ 饱和拐点。
* **实验矩阵与随机种子**：$\delta \in \{10^{-1}, 3\times 10^{-2}, 10^{-2}, 3\times 10^{-3}, 10^{-3}, 10^{-4}\}$，$G\in\{4, 16\}$，MLP 20 seeds + `Qwen3.5-0.8B` 3 seeds。
* **理论预期与证伪标准**：
  - **预期**：在 $\delta^p \gg 1/G$ 区间内，加法平滑的 $\log H\text{--}\log(1/\delta)$ 斜率接近 $+1.0$（二次平滑接近 $+2.0$），且二次平滑在相同 $\delta$ 下卡死得更严重；当 $\delta$ 小到 $\delta^p \lesssim 1/G$ 时，曲线进入平台饱和区（`G=4` 比 `G=16` 更早饱和）。
  - **证伪条件**：若加法平滑与二次平滑在 $\delta\in[10^{-3}, 10^{-1}]$ 间无斜率差异，或 $\delta\to 0$ 时不出现任何变慢与 $1/G$ 饱和平台，则被证伪。

---

### 实验 4：有限 $G$ 样本 std 后期退化、噪声地板与冻结率（检验 `grpo/goal/` 命题 I、II、III 与定理 W4.1–W4.2）

* **检验目标**：验证在真实随机 RLVR 训练后期（低熵/近确定性区 $\varepsilon_t := 1 - \pi_t(a^\star)\in [10^{-3}, 10^{-1}]$）：
  1. Population std（用大样本 EMA 近似）保持比 Sample std 更快的晚期收敛，而 Sample std 因全同群组与 $k=1$ 阶梯退化使 $\varepsilon_t$ 衰减指数变慢（定理 W4.2）；
  2. 固定学习率 $\eta$ 与有限 $G$ 下，全同群组触发概率按 $1-(1-\varepsilon_n)^{KG}$ 升高导致频繁零更新冻结窗口（定理 W4.1），同时后期精度受噪声地板支配，且跨种子 $\varepsilon_n t_n^2$ 的 10%–90% 分位带随训练时间张开（命题 III，常数不可复现）。
* **任务与奖励构造**（`Qwen3.5-2B` LoRA，高确定性易题子集，`enable_thinking=False`, `max_new_tokens=64`）：
  挑选模型初始准确率已达 $85\%\text{--}92\%$ 的高确定性可验证数学/格式子集（令 $\varepsilon_0 \approx 0.08\text{--}0.15$），在纯 SGD（无动量干扰）与标准 AdamW 下长程训练，观察后期向 $\varepsilon\to 0$ 的收敛尾部。
* **核心观测量**：
  1. 跟踪每个 prompt 的剩余错误率 $\varepsilon_{q,n} := 1 - p_{q,n}$ 与全同零梯度群组比例 $P(\text{all-same})_n$；
  2. 估计尾部衰减的对数-对数斜率 $-\frac{\mathrm d\log\varepsilon_n}{\mathrm d\log n}$；
  3. 计算跨 $\ge 6$ 个随机种子的 $\varepsilon_n t_n^2$ 的 10% / 50% / 90% 分位带宽度与相对方差 $\mathrm{Var}(\varepsilon_n)/\mathbb E[\varepsilon_n]^2$；
  4. 对比 $G\in\{4, 16\}$ 与 Sample std vs EMA-Population std 下的平台地板高度 $\varepsilon_{\rm floor}$。
* **实验矩阵与随机种子**：(P-EMA vs S-sample) × $G\in\{4, 16\}$ × 6 seeds（共 24 个短 run，每 run ~10 分钟）。
* **理论预期与证伪标准**：
  - **预期**：随着 $\varepsilon_n$ 减小，全同零更新群组比例按 $(1-\varepsilon)^G+\varepsilon^G$ 急剧攀升；Sample std 的晚期收敛显著慢于 Population-EMA；固定 $\eta$ 下所有组别均进入噪声地板，且 $\varepsilon_n t_n^2$ 的跨 seed 相对分位带宽随 $t$ 张开而非收缩到确定性常数。
  - **证伪条件**：若在固定 $\eta>0$ 的晚期训练中 $\varepsilon_n t_n^2$ 的跨 seed 相对方差随 $t$ 收缩至 $0$，或 Sample std 在 $\varepsilon<10^{-2}$ 区段的平均衰减率仍快于 Population std，则被证伪。

---

## 三、 Colab 先行 $\to$ 24h RTX 4090 接力执行方案（零重复计算）

**核心原则**：在等待 RTX 4090 到位的一天内，利用 Google AI Pro Colab 完成代码定型、轻实验与官方 `seed=0` 正式结果；所有在 Colab 上已产出的正式数据与超参锁定配置**绝不在 4090 上重复跑**，4090 开机即直接补跑 `seed >= 1` 与重型确认实验。

### 3.1 分阶段零重复接力表

| 阶段 | 平台与额度 | 执行内容（不重复） | 正式产出（直接进论文） |
| :--- | :--- | :--- | :--- |
| **Stage 1a（今日：调试 + 轻实验完结）** | **Colab T4**（~6–8h，约 **10 CU**） | 1. 跑完 **Phase 1 合成 MLP 全套（Exp 1–4，含 SGD vs AdamW）**；<br>2. 用本地已缓存的 **`Qwen3.5-0.8B`** 联调并锁定所有脚本、`--resume` 断点与 JSONL 日志格式；<br>3. **完整跑完 Exp 3（`std+eps` vs `sqrt(std^2+eps^2)`）**（MLP 20 seeds + `Qwen3.5-0.8B` 3 seeds） | • MLP 全套标度与优化器对照图<br>• **Exp 3 完整定稿数据**（4090 上彻底跳过）<br>• 冻结版训练/评估代码包 |
| **Stage 1b（今日：2B 基线与 `seed=0`）** | **Colab L4-24GB**（~10–12h，约 **22–28 CU**） | 1. 在 **`Qwen3.5-2B` LoRA** 上完成 Exp 2 与 Exp 1 的单 seed 超参确认（锁定塌缩带 $\mu_2/\mu_1$、$\eta$ 与冲突 rubric 权重）；<br>2. 直接以正式配置与规范日志跑完 **Exp 2（$G=16$ 三比例 × 3 臂）与 Exp 1（反学习区 3 主臂 + 安全区对照）的 `seed=0`** 正式实验 | • 锁定的 `2B` 最优超参配置<br>• **Exp 1 & Exp 2 的全部 `seed=0` 正式 checkpoint 与日志**（4090 只跑 `seed>=1`） |
| **Stage 2（4090 到位后：24h 冲刺）** | **RTX 4090-24GB**（~22h 有效计算） | 1. **Exp 2 补齐（~7.5h）**：`Qwen3.5-2B` 跑完 `seed=1,2` 的三比例对照 + $G\in\{4,8,32\}$ 扫描（3 seeds，复用 $G=16$）；<br>2. **Exp 1 补齐（~4.5h）**：`Qwen3.5-2B` 跑完 `seed=1,2` 的 4 臂（含 $\hat Q$-Hybrid 门控臂）；<br>3. **Exp 4 完整（~4h）**：`Qwen3.5-2B`（`max_tok=64`），$G\in\{4,16\}$ × (Sample vs EMA-Pop) × 6 seeds（24 短 runs）；<br>4. **规模与 Full-FT 抽检（~5h）**：**`Qwen3.5-4B` LoRA** 复现 Exp 2（$G=16$，GRPO vs Dr.GRPO，2 seeds）与 Exp 1（2 seeds），加 **`Qwen3.5-2B` Full-FT** Exp 2 抽检（1 seed） | • 完整的 3–6 seeds 论文主曲线（含 95% bootstrap CI）<br>• `Qwen3.5-4B` 与 Full-FT 规模一致性确认表 |

> **纯 Colab 应急预案（若 4090 延迟或不可用）**：Stage 1 完成（仅耗 ~32–38 CU）后，剩余 ~62–68 CU 全部投入 Colab L4：继续在 L4 上跑完 Exp 2 的 `seed=1,2` 与 $G\in\{4,32\}$ 扫描（~25 CU）、Exp 1 的 `seed=1,2`（~15 CU），并将 Exp 4 改用 `Qwen3.5-0.8B`（L4 上 ~14 CU，6 seeds），同样可在纯 Colab 预算内产出足以支撑主会投稿的完整曲线（仅舍弃 `4B` 与 `Full-FT` 抽检）。

### 3.2 接力工程与统计规范
1. **无头 Colab 管线与断点续训**：基于 `colab-gpu` 技能的 headless CLI + `supervisor.sh` 守护，所有训练脚本强制支持 `--resume`（每 25 步保存全量模型/LoRA/优化器/RNG 状态至 `/content/work/out` 并定时 `rsync` 回传本机），防范 12h session 回收。
2. **跨机零重复合并协议**：Colab 与 4090 共用同一份代码提交哈希、固定数据集切片与统一种子编号约定（Colab 负责 `seed=0` 及 Exp 3；4090 负责 `seed=1,2,...` 及 Exp 4/`4B`），每步指标写入统一 JSONL schema（记录 `step`, `seed`, `config_hash`, `s_q`, `s_glob`, `all_same_frac`, `Q_hat_t`, `cos_t`, `J_t`, `p_1`, `p_2`），事后直接合并绘图，确保零算力浪费。
3. **代码基座**：基于 `trl` / `verl` 或轻量 PyTorch RLVR 循环实现，**仅改动 advantage 计算钩子**，严格保持采样、解码与优化器设置完全一致。
4. **统计报告**：所有曲线均报告均值/中位数及 **95% 分层 bootstrap 置信区间**；涉及幂律斜率（Exp 3 & Exp 4）须同时给出拟合窗口、$R^2$ 与残差检验；主动报告失败或饱和区间（如 Exp 3 的 $1/G$ 饱和拐点）。
