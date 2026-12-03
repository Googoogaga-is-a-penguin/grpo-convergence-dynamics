# 23. Route C Part 2c：池类上的真 Minimax 样本复杂度下界

> 本文件关闭 [`proof/12-statistical-resolution.md`](12-statistical-resolution.md) §12.6 第 1 条指出的理论缺口：将“样本均值方差恒等式 + 替代位置族 van Trees”升级为**真正针对未知池类 $\mathcal P$、对任意估计量（含任意有偏、非线性、自适应判决器）成立的 Le Cam 两点 Minimax 下界**。
>
> **验证脚本**：[`experiments/r30_minimax.py`](../experiments/r30_minimax.py)（输出存 [`experiments/r30_minimax.out`](../experiments/r30_minimax.out)，exit 0）。

---

## 23.1 一阶随机梯度预言机模型（明确界定信息结构）

为避免“若已知整个池 $(\mu,r)$ 则无需采样即可解析算出 $\nabla J$”的退化情况（正是 `proof/12` §12.6 第 1 条的限制），在真实的黑箱一阶随机梯度预言机下陈述 minimax 下界：

- 设存在未知奖励池 $\mathcal M = (\mu, r_0, r_1)\in\mathcal P$，固定当前测试策略 $\pi=(\frac12,\frac12)$（$A=2, K=2$）。
- 在每一轮 $n=1,\dots,N$，预言机独立抽样一个 prompt $Q_n\sim\mu$ 及 $G\ge 2$ 个独立动作 $a_{n,1},\dots,a_{n,G}\stackrel{\mathrm{iid}}{\sim}\pi$，**仅向算法返回单个归一化随机梯度向量** $g_n\in\mathbb R^2$（per-prompt GRPO 预言机返回 $g_n^{\rm GRPO}$，global-std 预言机返回 $g_n^{\rm glob}$），算法不能直接观测原始未归一化奖励标量。
- 算法基于 $N$ 轮观测 $(g_1,\dots,g_N)$ 输出最优动作估计 $\hat a = \hat a(g_1,\dots,g_N)\in\{0,1\}$，目标是最小化池类 $\mathcal P$ 上的极大极小误判风险 $\inf_{\hat a}\sup_{\mathcal M\in\mathcal P}\mathbb P_{\mathcal M}(\hat a \ne a^\star(\mathcal M))$。

---

## 23.2 定理 23.1（无平滑样本 std GRPO vs Global-Std 的精确离散 Minimax 分离）

构造两点池族 $\{\mathcal M_+, \mathcal M_-\}$（取 $c>1$，如 $c=10$，$\gamma\in[0,\frac14)$）：
- **$\mathcal M_+$**：$\mu^+ = (\frac12-\gamma, \frac12+\gamma)$，$r_0^+=(1,0)$，$r_1^+=(0,c)$，故 $\bar r_+(0)=\frac12-\gamma < \bar r_+(1)=c(\frac12+\gamma)\implies a^\star(\mathcal M_+)=1$；
- **$\mathcal M_-$**：$\mu^- = (\frac12+\gamma, \frac12-\gamma)$，$r_0^-=(c,0)$，$r_1^-=(0,1)$，故 $\bar r_-(0)=c(\frac12+\gamma) > \bar r_-(1)=\frac12-\gamma\implies a^\star(\mathcal M_-)=0$。

**定理 23.1.** 在上述两点池族上（$\delta=0$ 样本 std GRPO 预言机 vs known-scale global-std 预言机，$G\ge 2$）：

1. **精确离散 KL 散度**：在 $\delta=0$ per-prompt 样本 std 下，$P_+^{\rm GRPO}$ 与 $P_-^{\rm GRPO}$ 具有**完全相同的离散支集**，且单步 KL 散度精确等于
   $$
   \mathrm{KL}\bigl(P_+^{\rm GRPO}\,\|\,P_-^{\rm GRPO}\bigr) = \bigl(1 - 2^{-(G-1)}\bigr)\,2\gamma\log\frac{1+2\gamma}{1-2\gamma} \le \frac{8\bigl(1-2^{-(G-1)}\bigr)\gamma^2}{1-4\gamma^2}.
   $$
2. **Minimax 样本复杂度下界（Le Cam 两点引理）**：对**任意**（可随机化、任意非线性）估计量 $\hat a(g_1,\dots,g_N)$，
   $$
   \inf_{\hat a}\max_{\mathcal M\in\{\mathcal M_+,\mathcal M_-\}}\mathbb P_{\mathcal M}\bigl(\hat a\ne a^\star(\mathcal M)\bigr) \ge \frac{1}{2}\Bigl(1 - \sqrt{\frac{N}{2}\mathrm{KL}(P_+^{\rm GRPO}\|P_-^{\rm GRPO})}\Bigr) \ge \frac{1}{4},
   $$
   只要样本步数
   $$
   N \le \frac{1-4\gamma^2}{16\bigl(1-2^{-(G-1)}\bigr)\gamma^2} = \Omega(\gamma^{-2}).
   $$
   特别地，当 $\gamma=0$（完全平衡混合）时 $\mathrm{KL}=0$，故对**一切** $N<\infty$ 极大极小错误率恒为 $\frac12$（统计上完全不可辨识）。
3. **Global-Std 预言机的 $O(1)$ 匹配上界（指数级/无穷分离）**：在完全相同的 $\{\mathcal M_+,\mathcal M_-\}$ 上使用 global-std 预言机（$s_{\rm glob}>0$ 固定），只要采到一次尺度为 $c$ 的非全同群组即可零误差区分 $\mathcal M_+$ 与 $\mathcal M_-$，故仅需 $N = \bigl\lceil\frac{\log(1/\beta)}{(\frac12+\gamma)(1-2^{-(G-1)})}\bigr\rceil = O(\log(1/\beta))$ 步即可达错误率 $\le\beta$，产生 **$\Omega(\gamma^{-2})$ vs $O(1)$**（$\gamma=0$ 时 $\infty$ vs $O(1)$）的严格 Minimax 分离。

### 证明

**(1)** 在 $\pi=(\frac12,\frac12)$ 下，计动作 1 出现次数 $M\sim\mathrm{Bin}(G,\frac12)$。当 $M\in\{0,G\}$ 时 $g^{\rm GRPO}=(0,0)$，事件概率为 $2^{-(G-1)}$（在 $\mathcal M_+$ 与 $\mathcal M_-$ 下相同）。当 $1\le M\le G-1$ 时，$s_q=\sqrt{\frac{M}{G}(1-\frac{M}{G})}$ 彻底消去了尺度 $c$，故 $q=0$ 给出 $g_0 = \sqrt{\frac{M}{G}(1-\frac{M}{G})}(1,-1)$，而 $q=1$ 给出 $g_1 = -\sqrt{\frac{M}{G}(1-\frac{M}{G})}(1,-1)$。因为 $M$ 与 $G-M$ 分布对称且各原子由对称 $(+1,-1)$ 与 $(-1,+1)$ 分离（当 $M\ne G/2$ 时各原子唯一对应于 $(q,M)$；当 $G$ 为偶且 $M=G/2$ 时 $g_0,g_1$ 仍由符号相反分离），故对于任意非零原子，其概率在 $P_+^{\rm GRPO}$ 与 $P_-^{\rm GRPO}$ 中恰为 $(\frac12-\gamma)p_M$ 与 $(\frac12+\gamma)p_M$（对 $q=0$）以及 $(\frac12+\gamma)p_M$ 与 $(\frac12-\gamma)p_M$（对 $q=1$）。求和即得
$$
\mathrm{KL} = \Bigl(\sum_{M=1}^{G-1} p_M\Bigr)\Bigl[\Bigl(\frac12-\gamma\Bigr)\log\frac{1/2-\gamma}{1/2+\gamma} + \Bigl(\frac12+\gamma\Bigr)\log\frac{1/2+\gamma}{1/2-\gamma}\Bigr] = (1-2^{-(G-1)})\,2\gamma\log\frac{1+2\gamma}{1-2\gamma}.
$$
由 $\log\frac{1+u}{1-u} \le \frac{2u}{1-u^2}$（$u=2\gamma\in[0,\frac12)$）得上界。✓

**(2)** 由 Le Cam 引理，两点极大极小错误率 $\ge \frac12(1-\mathrm{TV}((P_+^{\rm GRPO})^{\otimes N}, (P_-^{\rm GRPO})^{\otimes N}))$，结合 Pinsker 不等式 $\mathrm{TV}\le\sqrt{\frac12 \mathrm{KL}((P_+^{\rm GRPO})^{\otimes N}\|(P_-^{\rm GRPO})^{\otimes N})} = \sqrt{\frac{N}{2}\mathrm{KL}(P_+^{\rm GRPO}\|P_-^{\rm GRPO})}$，令上界 $\le\frac12$ 即得 $N$ 的下界。✓

**(3)** 在 global-std 下，来自尺度 $1$ 的最大 $|g_1|$ 值为 $\frac{1}{4 s_{\rm glob}}$，而来自尺度 $c>2$ 的非全同群组（至少当 $c>2$ 且取到接近均衡的 $M$ 或任意 $M$ 只需 $c$ 足够大；对 $c=10$，$M=1, G=16$ 时 $\frac{10\cdot 15}{256}=0.586 > 0.25$）其向量幅度与符号立即唯一指明 $a^\star$，故只需至少出现一次大尺度非全同样本，错误率不超过 $(1-(\frac12+\gamma)(1-2^{-(G-1)}))^N$。$\square$

---

## 23.3 定理 23.2（平滑核下的连续噪声预言机 Minimax 下界 $\Omega(\delta^{-2p})$）

**技术注记（为何平滑 $\delta>0$ 必须配加性/连续噪声）**：若 $\delta>0$ 却仍沿用零加性噪声的**确定性离散原子**观测 $g_n$，无限精度的观测者可从单个原子的精确浮点位置 $w_\delta(s_0) vs w_\delta(c s_0)$ 反推出 $c$（此时两个分布支集不再重合，$\mathrm{KL}=\infty$）。而在任意真实的随机梯度（含 minibatch/连续奖励或加性高斯噪声）下，观测的是均值 $+ $ 连续随机扰动。

**定理 23.2.** 在定理 23.1 的平滑镜像族上（$K=2, \mu=(\frac12,\frac12), r_1=A-c r_0$，$p$ 阶平滑核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$，$\|m_\delta(\mathcal M_+)\| = \|m_\delta(\mathcal M_-)\| = \Theta(\delta^p)$ 且 $m_\delta(\mathcal M_+)=-m_\delta(\mathcal M_-)$），设随机梯度预言机返回带噪声观测 $g_n = m_\delta(\mathcal M) + \xi_n$，其中 $\xi_n \stackrel{\mathrm{iid}}{\sim}\mathcal N(0, \Sigma)$ 且 $\Sigma \succeq c_- I_2$（$c_->0$ 不依赖 $\delta$，匹配 `proof/12` 引理 12.1）。则：
$$
\inf_{\hat a}\max_{\mathcal M\in\{\mathcal M_+,\mathcal M_-\}}\mathbb P_{\mathcal M}\bigl(\hat a\ne a^\star(\mathcal M)\bigr) \ge \frac{1}{2}\Bigl(1 - \sqrt{\frac{N\|m_\delta\|_2^2}{c_-}}\Bigr) \ge \frac{1}{4}
\quad\forall\, N \le \frac{c_-}{4\|m_\delta\|_2^2} = \Omega(\delta^{-2p}),
$$
而同一噪声预言机下 global-std 的期望均值满足 $\|m^{\rm glob}\|_2=\Theta(1)$，仅需 $N=O(1)$ 即可将极大极小风险压到任意常数之下。

### 证明

两个高斯分布 $\mathcal N(m_\delta, \Sigma)$ 与 $\mathcal N(-m_\delta, \Sigma)$ 的精确 KL 散度为 $\frac{1}{2}(2m_\delta)^\top \Sigma^{-1}(2m_\delta) = 2 m_\delta^\top \Sigma^{-1} m_\delta \le \frac{2\|m_\delta\|_2^2}{c_-}$。代入 Le Cam + Pinsker 即得 $\mathrm{TV} \le \sqrt{N \|m_\delta\|_2^2 / c_-}$，令其 $\le \frac12$ 得 $N \le \frac{c_-}{4\|m_\delta\|_2^2} = \Omega(\delta^{-2p})$。$\square$

> **机器核验（`r30_minimax.py` §S1–§S3）**：
> - **§S1**：对 $G\in\{2,4,8,16\}$ 与 $\gamma\in\{0.1, 0.05, 0.01, 0.001\}$ 精确枚举离散分布，闭式 KL 公式与枚举 KL 误差 $<10^{-14}$（例如 $G=8, \gamma=0.01$ 时 $\mathrm{KL}=7.938559\times 10^{-4}$，Le Cam 下界 $N_{\min}=629$）。
> - **§S2（4000 次 MC Bayes 最优似然比检验，$G=8, c=10$）**：
>   - $\gamma=0.10,\ N=6$：GRPO Bayes 最优错误率 $=0.3132 \ge 0.2543$；Global-std $N=10$ 错误率 $=0.0005$；
>   - $\gamma=0.05,\ N=24$：GRPO Bayes 最优错误率 $=0.3083 \ge 0.2556$；Global-std $N=10$ 错误率 $=0.0003$；
>   - $\gamma=0.02,\ N=157$：GRPO Bayes 最优错误率 $=0.2953 \ge 0.2503$；Global-std $N=10$ 错误率 $=0.0008$。
> - **§S3**：$\delta\in\{10^{-1}, 10^{-2}, 10^{-3}\}$ 下 $N_{\min}\delta^2 \to 0.8098$（$p=1$ 加法平滑），$N_{\min}\delta^4 \to 0.6663$（$p=2$ 二次平滑），严格验证 $\Omega(\delta^{-2p})$ 标度律。
