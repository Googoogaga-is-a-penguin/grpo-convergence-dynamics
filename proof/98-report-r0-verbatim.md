# 98. 旧稿全文（重构前逐字备份）

> **用途**：2026-11 按 `reviews/review-r1.md` 重构前 `report.md` 的**逐字**备份，仅用于可追溯与"不物理删除用户内容"的要求。**它不是交付内容**，其中的主张已被 `report.md` 修正（尤其：$K=2$ 无条件正向、标准 RLVR 二值 one-hot、minimax 最优性、$H=\Omega(1/\delta)$ 与 $\inf_\delta H=O(1)$ 的并列）。被移出主线的条目已按原样收进 `proof/99-archive.md`。
>
> 若需要旧稿的某段具体推导，从这里取；需要当前版本的对应陈述，看 `report.md` 与 `proof/11`、`proof/12`。

---

# Per-prompt 归一化的尖锐安全相图与有限步预算：affine cancellation、$K\ge3$ 反学习边界与 global-std 修复

> 项目目录：`/dat/projects/rl/grpo`。最终报告；证明在 `proof/01`–`08`，独立路径与修正记录在 `paths/`；历史数值材料（非交付内容）存档于 `experiments/HISTORICAL-VERIFICATION.md`。  
> 本文回应 `review.md` 的 S1（多 prompt 时 $\kappa_q$ 不是标量）与“只是引用已有结论”的批评：S1 被提升为一个**估计量层面的精确缺陷律**，并给出**有限步预算下界**和一个可证明的修复（global-std）。
>
> **编号对照**：本报告的定理 3.3 / 3.5 / 3.5b / 4.1 / 4.1d / 4.1e / 4.1f / 4.1g / 4.1h / 4.1i / 4.4 / 5.1 / 5.2 分别对应 `proof/08-multi-prompt.md` 的定理 8.3 / 8.5 / 8.5k / 8.9 / 8.5b–8.5c / 8.5e / 8.5f / 8.5g / 8.5h / 8.5i / 8.12 / 8.14 / 8.15；定理 4.1p / 4.1q / 4.1r / 4.1r' / 4.1s 分别对应 8.5r / 8.5t+8.5t' / 8.5u / 8.5w / 8.5v+8.5v'。

> **纯理论交付说明**：本报告是纯解析理论交付，内容为 §1–§5、§7–§10 的定理与证明，不包含也不依赖数值验证或实证实验。原 §6 的数值/实验材料已移至 `experiments/HISTORICAL-VERIFICATION.md`，仅为历史记录。

## 摘要

GRPO 的 per-prompt 标准差归一化通常被解释为“良性预条件”：把每个 prompt 的梯度按 $1/\sigma_q$ 缩放。本文证明这个解释在**负仿射 reward 对**上会精确失效，并且对**标准 RLVR 的二值 one-hot reward** 也存在显式的零 drift 混合：对任意 $K$、任意 $G$、任意尺度等变 per-prompt 权重，若两个 prompt 的 reward 由负仿射变换 $r_1=\alpha r_0+\beta$（$\alpha<0$）联系，则平衡混合下的 pooled 梯度**精确为零**（定理 3.5b）；镜像对与 $K=2$ 的 opposite-ordering 对都是特例；二值 one-hot 族取 $\mu_q\propto\sigma_q$ 即有 $\mathbb E[g]=0$ 而 $\nabla J\ne0$（定理 4.1v，方向平衡）。对 $K=2$，零 drift 集包含开锥；对 $K>2$，负仿射族是余维 $K-2$ 的子流形，不是开集。对 $K\ge3$，反学习对**每个非均匀 interior 策略**都存在（定理 4.1i），均匀策略是唯一对所有 reward 安全的 interior 策略；这把单个有理数反例升级为尖锐安全相图。必须披露：2601.23135 的 1.5B 实验显示 per-prompt normalization 在实践中优于 global normalization；本文只声称 affine/mirror worst-case 的精确失效，不声称日常训练普遍更差。另外，即使只有一个 prompt、**非二值** reward，per-prompt std 的 drift 场也不是任何目标的**欧氏**梯度场（非保守性，定理 3.9）；但这不构成动力学障碍（$G=\kappa\nabla J$，$J$ 仍被优化），本文把它作为一个窄义的精确计算报告。

1. **缺陷律（定理 3.3）**：设 context 对满足 $r_1=c(1-r_0)$（镜像对），混合权重 $\mu_0,\mu_1$，per-prompt 权重 $w_q$ 与当前群组无关（population/oracle/独立 pilot 都算）。则
   $$
   \mathbb E[g]=\left(1-\frac1G\right)\frac{D}{B}\,\nabla J,\qquad D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1,\quad B=\mu_0\sigma_0-\mu_1\sigma_1.
   $$
   在 $\nabla J\ne0$ 时，零 drift 当且仅当 $\mu_qw_q\sigma_q$ 为常数。对 per-prompt std $w_q=1/\sigma_q$ 与平衡混合 $\mu_0=\mu_1$，$D=0$：**精确零 drift**。这不是有限样本偏差；增大样本、使用 population std、或使用独立 pilot 都不能修复。
2. **精确有限 $G$ 公式（定理 3.5）**：在两 action 镜像 bandit 中，样本 std（$\delta=0$）的 pooled 更新对每个群组路径wise 等于
   $$
   g=(\mu_0-\mu_1)\,s_X,
   $$
   故 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$ 对任意 $G,p,c$ 精确成立。平衡混合在耦合下路径wise 零更新；对独立采样算法 $\mathbb E[g]=0$（零期望 drift），单条路径仍有零均值波动。不平衡混合给出非零期望 drift，符号由哪类 prompt 被过采样决定。**定理 3.5b 进一步把镜像假设减弱为负仿射条件**：任意 $K$、任意 $G$、任意尺度等变 per-prompt 权重，只要 $r_1=\alpha r_0+\beta$（$\alpha<0$），平衡混合的 drift 就精确为零；镜像对与 $K=2$ 的 opposite-ordering 对都是特例，对 $K=2$，零 drift 集包含开锥；对 $K>2$，负仿射族是余维 $K-2$ 的子流形，不是开集。
3. **非保守性（定理 3.9，窄义新计算）**：单 prompt、3 action、**非二值** reward $r=(1,0,1/2)$ 时，population per-prompt std 的 drift 场在 $\pi=(1/2,1/4,1/4)$ 处的 curl 为 $C/(256(11/64)^{3/2})>0$，故它不是任何目标的**欧氏**梯度场；它仍可能是某个度量（如 Fisher）下的梯度流，也可能有 Lyapunov 函数。**二值 reward（标准 RLVR）下 curl 为零，因此本结果不适用于二值 RLVR**；多 prompt 的非保守性不在本文范围。这个结果不依赖镜像对/多 prompt/尺度等变权重，是单 prompt 的窄义结构观察；**GradAlign (2602.21492) 已有同类反例，且 $G=\kappa\nabla J$ 意味着无动力学后果（$J$ 仍是 Lyapunov 函数）**。
4. **有限步预算下界（定理 4.1–4.4）**：在 **Euler $p$-动力学**（一阶 logit 步）下，把 std 平滑为 $w_q=1/(\sigma_q+\delta)$（population/确定性权重；TRL 默认的 `std+eps` 对应加法平滑）时，缺陷 $|D_\delta|=\Theta(\delta)$；任何步长序列要把 gap 降低一个常数，**总步长预算**必须满足 $H=\sum_n\eta_n=\Omega(1/\delta)$；若步长有界 $\eta_n\le\eta_{\max}$（标准稳定性假设），则**步数下界** $N=\Omega(1/(\eta_{\max}\delta))$。若用二次平滑 $1/\sqrt{\sigma_q^2+\delta^2}$，则 $|D_\delta|=\Theta(\delta^2)$，$H=\Omega(1/\delta^2)$、$N=\Omega(1/(\eta_{\max}\delta^2))$。**定理 4.1u 进一步给出统一机制**：$w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$ 且 $\varphi^{(p)}(0)\ne0$ 时 drift $=\Theta(\delta^p)$、$H=\Theta(\delta^{-p})$，加法/二次平滑是 $p=1,2$ 两阶（漂移部分对任意 $|A|\ge2$ 成立）；定理 4.1w 把它升级为任意 $|A|$ 的有限步预算 $H\le4\Delta\sigma_{\min}^{p-1}/((1-1/G)(c-1)c_p(\eta)\delta^p)$（带显式轨迹条件 $\sigma_0\ge\sigma_{\min}$，$\eta\to0$ 常数渐近紧）。**推论 4.1c 进一步给出双边同阶界**：加法 $\frac{0.769}{(1-1/G)\delta}\le H\le\frac{3.012}{(1-1/G)\delta}$，二次 $\frac{0.0289}{(1-1/G)\delta^2}\le H\le\frac{69.3}{(1-1/G)\delta^2}$（$c=10,\Delta=0.45$），即连续时间下 $H=\Theta(1/\delta)$/ $\Theta(1/\delta^2)$（离散步长条件见注 4.1c'/4.1d'）。随机版本在显式小步长条件下给出期望 gap 下界。**标准 sample std（TRL 的 `std+eps` 加法平滑）也有严格有限步定理**：定理 4.1d 给出精确有限 $G$ 律 $\mathbb E[g]=-\frac12(c-1)\delta\,\mathbb E[s_X^2/((s_X+\delta)(c s_X+\delta))]$ 与双边界 $\frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}$（$c=10,\Delta=0.45$），不依赖经验常数 $C_D$；定理 4.1t 进一步确定**渐近常数** $\lim_{\delta\to0}\delta H(\delta)=\frac{2c}{c-1}\int_{0.4}^{0.5}dp/(p(1-p)P_G(p))$（$G=8$ 时 $[0.9081,0.9170]$），定理 4.1aa 给出二次平滑的对应常数 $C'_G$；这覆盖了标准 sample std 估计量（bandit 版本），而不只是 population/群组独立权重。**二次平滑的 sample std 也有严格双边界（定理 4.1e）**：$C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$，$H=\Theta(1/\delta^2)$（$G=8$ 窗 $[0.5345,6.34]/\delta^2$）。**一般 $K\ge3$ 的无条件正向定理不成立，但条件化版本成立**：定理 4.1f 的精确有理数反例（$C=-0.0313<0$）给出量化反学习（$c=10$ 时系数 $-0.0634$），说明条件不能去掉；定理 4.1g 在 $C(\pi,r_0)>0$ 时给出正向前进（固定 $\pi$ 处的瞬时速率；局部预算需速率有正下界）；定理 4.1h 进一步把它升级为**所有 $\delta>0$ 的显式双边界**（$L(\delta)$ 因子），常数从 $AC/2$ 改进为 $AC$，反例的显式区间为 $\delta\le0.0326$（$c=10$）。**定理 4.1i 进一步给出尖锐安全相图**：均匀策略对所有 reward 都安全（$C=(K-1)/K^2>0$），而每个非均匀 interior 策略都存在导致反学习的 mirror pair；反学习因此不是特殊构造。**定理 4.1j 给出定量 fragility**：drift 的范数由到负仿射轨道的正交距离 $\|v\|_\pi$ 控制，小距离且 $\alpha<0$ 时为 $\frac{1-1/G}{2|\alpha|\sigma_0}\|v\|_\pi(1+O(\|v\|_\pi^2))$，平行分量是 $O(\|v\|_\pi^2)$。**定理 4.1m 给出多 prompt 预算的族内 $M$-scaling**：$M$ 个 prompt 均匀混合、前两个镜像对、其余常数时，$H\ge M\Delta/(1.0125\delta)$，且 $H\le1.831M/\delta$（$G=8$），故该构造族内 budget $=\Theta(M/\delta)$，随 prompt 数线性增长；这是两 action、族内的 scaling，不是问题类 minimax。**定理 4.1n 给出 hybrid normalization**：$w_q=\lambda/\hat\sigma_q+(1-\lambda)/s_{\rm glob}$；任意 $\lambda<1$ 消除镜像抵消，$\mathbb E[g]=(1-\lambda)(1-1/G)\nabla J/s_{\rm glob}$，gap 速率 $\propto(1-\lambda)$；有限样本有可调的 bias-variance tradeoff。**定理 4.1l 给出尺度偏差的齐次性下界**：任何尺度等变 per-prompt 权重的相对 drift 比满足 $\kappa(\alpha\sigma)=\kappa(\sigma)/\alpha$，故 $\sup_{\sigma>0}|\kappa(\sigma)-1|=\infty$；不存在全 reward scale 一致无偏的归一化。这是齐次性观察，不是问题类 minimax。**推论 4.1k 给出一般多 prompt 的有限样本收敛界**（定理 3.2 的实例）：drift $=\nabla J+\mathcal{B}$，$N^{-1}\sum\mathbb E\|\nabla J\|^2=O(1/\sqrt N+B^2)$，镜像对使 $B=\|\nabla J\|_\infty$，因此算法收敛到缺陷邻域而非 $\nabla J=0$。$K=2$ 的定理 4.1c/4.1d/4.1e 是无条件正向主结果（其上界为连续时间版本；离散步长条件见注 4.1c'/4.1d'）。
5. **global-std 修复（定理 5.1–5.2）**：用与当前群组独立的全局尺度 $s_{\rm glob}$，drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$，有限步界 $O(1/\sqrt N)$，**没有 $B^2=O(1/G^2)$ 的平方偏差地板（标准 full-group std 的偏差 $B=O(1/G)$ 本身仍存在），也没有 $\delta$ 依赖**。
6. **纯理论交付**：本报告的论证是解析的；所有数值/实验材料已移出正文（历史存档见 `experiments/HISTORICAL-VERIFICATION.md`），正文的定理与证明不依赖任何数值结果。
## 0. 对 `review.md` 的回应

- **S1（多 prompt $\kappa_q$ 不是标量）**：已修正。`01-model.md`、`02-estimator.md` §2.4b、`07-main-theorem.md` 不再把 batch drift 写成标量乘 $\nabla J$；正确形式是 $\mathbb E_q[\kappa_q\nabla J_q]+\mathbb E[b_q]$。本文进一步给出**何时**它退化为标量乘 $\nabla J$ 的精确判据（缺陷律）。
- **新颖性**：单 prompt 的 $O(1/G)$ 分解、std 的 population arcsine 目标（2510.23049、2607.00152）、尺度不变性导致的幅度脱钩（DGPO 2601.20614、STAR-GRPO 2609.36900）、以及 global-std 类算法（REINFORCE++ 2501.03262、ScaleRL 2510.13786、SIGNBALANCE 2609.04063）都已有先例。本文**不声称**首次发现 difficulty bias、首次观察到抵消、或首次提出 global scale。特别地，**2607.00152 Theorem 1 已给出任意维、任意 $G$、任意二值 prompt 的精确有限 $G$ 恒等式**，比本文的定理 3.5（两 prompt 耦合 + 混合系数）更强；本文的定理 3.5 只是该恒等式在两 prompt 镜像构造下的扩展，不是新机制。本文声称的新内容是：
  1. **非保守性（定理 3.9，窄义新计算）**：单 prompt、3 action、**非二值** $r=(1,0,1/2)$ 时，population per-prompt std 的 drift 场在 $\pi=(1/2,1/4,1/4)$ 处 curl $=C/(256(11/64)^{3/2})>0$，故不是任何目标的**欧氏**梯度场（仍可能是度量梯度流/有 Lyapunov 函数）。二值 RLVR 下 curl 为零，本结果不适用于二值 RLVR；多 prompt 的非保守性不在本文范围。GradAlign (2602.21492) 已有同类反例；$G=\kappa\nabla J$ 意味着无动力学后果。
  2. **缺陷律**：一般 per-prompt 权重 $w_q$ 的 drift 精确为 $(1-1/G)(D/B)\nabla J$，并给出零 drift 的充要条件与临界指数 $\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$（平衡混合时 $\alpha^\star=1$）；
  3. **精确有限 $G$ 公式（耦合下路径wise）**：$g=(\mu_0-\mu_1)s_X$，把抵消从“population/大 $G$ 极限”变成对每个群组成立的恒等式；独立采样时 $\mathbb E[g]=0$。
  4. **有限步预算要求（budget requirement，不是复杂度下界）**：$H=\Omega(1/|D|)$，加法平滑 $\Omega(1/\delta)$、二次平滑 $\Omega(1/\delta^2)$。必须说明：这一步是 drift 标度 $|D|=\Theta(\delta^p)$ 的直接后果（“drift 是 $O(\delta^p)$ ⇒ 走不快”），真正的定量内容是**阶数 $p$ 与精确常数 $C_G$**（定理 4.1u/4.1t），而不是一个独立的复杂度下界。
  5. **$K\ge3$ 的二分（定理 4.1f/4.1g/4.1h）**：精确有理数镜像对（$C<0$）给出量化反学习；但 $C(\pi,r_0)>0$ 时同一展开给出正向前进（定理 4.1g，正向 drift（瞬时速率））。定理 4.1h 把“存在 $\delta_0$”升级为所有 $\delta>0$ 的显式双边界；定理 4.1i 进一步给出尖锐安全相图：均匀策略是唯一对所有 reward 安全的 interior 策略，每个非均匀策略都有反学习 mirror pair。因此无条件版本不成立、条件化版本成立；$K=2$ 是无条件正向的特例。

  6. **零 drift 的方向平衡几何（定理 4.1v / `proof/08` 定理 8.5z）**：population std 的 drift 精确为 $(1-1/G)\sum_q\mu_q u_q/\sigma_q$，即单位方向的凸组合；零 drift $\iff$ 凸组合为零。one-hot **二值** reward 族取 $\mu_q\propto\sigma_q$ 即有 $\mathbb E[g]=0$ 而 $\nabla J\ne0$（$\pi=(0.5,0.3,0.2)$ 时 $\nabla J=(0.0336,-0.0065,-0.0271)$），不需要平衡混合、不需要镜像对。镜像对是 $|A|=2$ 的退化特例。这把零 drift 域从“非二值镜像对”扩展到**标准 RLVR 的二值 reward**。

  7. **算法级结论**：（a）**minimax 最优性**（定理 4.1x）：$g(w)>0\iff w$ 在每个可达三元组 $T_\pi=\{\sigma_q(\pi)\}$ 上为常数且 $\inf_\pi c_\pi>0$（本文核自动满足）；在 $T_\pi$ 上变化的权重都存在使 drift 精确为零的 prompt 分布。global std（在可达集上常数）是 minimax 最优的，且与平滑阶数/核形状无关；（b）**prompt-dependent policy 的跨 prompt 抵消消失**（定理 4.1y，block-separable 目标）：独立策略下 $d\bar J/dH=\sum_q\mu_qw_q\|\nabla J_q\|^2>0$，预算 $O(1)$ 与 $\delta$ 无关，故 $\Theta(\delta^{-p})$ 是共享参数现象；（c）**MSE 最优的 prompt 采样**（定理 4.1ab）：$\mathrm{MSE}(\nu)=\|m-g_*\|^2+(1-\|m\|^2)/N$，最优 $m^*$ 是 $g_*/(1-1/N)$ 在 $\mathrm{conv}\{v_q\}$ 上的投影；任务采样（有偏）与 $\sigma$-倾斜采样（零偏）是两个端点，最优采样随 $N$ 在两者间插值。（d）**最小范数方向平衡修复**（定理 4.1ad）：$u^*=-\min(0,\langle m,g_*\rangle_\pi)g_*/\|g_*\|_\pi^2$ 是所有加性修正中范数最小者，$u^*_\varepsilon$ 给出正对齐与预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$；**统一主定理**（定理 4.1ae）覆盖任意 $|A|$、任意阶 $p$。（e）**零 drift 几何–预算字典**（定理 4.1af）与**唯一无偏 ≠ MSE 最优**（定理 4.1ag）：$\delta_{\rm hull}$ 统一零 drift 几何与预算；$\sigma$-倾斜无偏但有限 $N$ 下严格 MSE 次优。（f）**免 pilot 的两阶段自适应采样**（定理 4.1ac）：$2\mathrm{MSE}^*(N_2)+2/(N_1(1-1/N_2)^2)+1/N_2=O(1/N)$，不预知 $g_*$。（g）**$\sigma$-加权采样精确修复**（定理 4.1z，未平滑）：$\nu\propto\mu\sigma$ 时归一化估计量精确等于 $\nabla J/\sum_q\mu_q\sigma_q$，对任意 $K,|A|$、任意 reward 成立；方向独立族（如 $K\le|A|-1$）上的唯一性为 $\nu_q\propto\mu_q\sigma_q$，固定 pool 与 $K>|A|-1$ 的唯一性不成立。（h）**minimax 最优加权、prompt 级分离、clipping 与唯一性分类**：样本均值类上的风险为 $\|m-g\|^2+(1-\|m\|^2)/N$，minimax 设计为 $m^\star=\arg\min_{m\in C}\{(1-1/N)\|m\|^2+\max_q(1-2\langle m,v_q\rangle)\}$；两 prompt 为等权中点、风险 $\frac{(1-s)(N+1)}{2N}$，**antipodal 池上零 drift 加权恰是 minimax 最优加权**（定理 4.1ai）。冲突度 $\rho_q$ 下 $\mu_q<\rho_q/(1+\rho_q)$ 的 prompt 必然受害；镜像对交换率 $\le1/c$，不存在“总进步 $>0$ 且无人受害”的配置（定理 4.1aj）。clipping 在 $m\le\log(1+\epsilon)/(\eta LB)$ 内不改变预算律、越界样本梯度恰为零，全部结论在有限时域 MDP 上逐字成立（定理 4.1ak）。无偏设计唯一 $\iff$ $g_*$ 的最小面是单纯形（定理 4.1al）。（i）**共振：最优先验平滑**：对镜像对，$D(\delta)=|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|$ 在 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 取正最大值；标准核族 $\varphi_q(x)=1/(1+x^q)$ 的最大 drift 为 $\frac12(1-1/G)\frac{c^q-1}{(1+c^{q/2})^2}$、预算 $O(1)$（定理 4.1am）。这把 $\Theta(\delta^{-p})$ 预算律定位为小时 $\delta$ 现象，并给出闭式调参规则。（j）**算法级分离**：固定小时 $\delta$ 的默认归一化在镜像对上需 $H\ge\Theta(\delta^{-p})$ 步，而共振调优 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$ 只需 $O(1)$ 步，分离比 $\Theta(\varepsilon_0^{-p})$（定理 4.1an）；$\hat\sigma_q$ 由 batch 内奖励 std 直接得到，无需 pilot。

**在七项中，$K\ge3$ 的反学习/条件化二分、有限步预算的阶数律/精确常数、二值 reward 的方向平衡几何是检索范围内没有直接先验的；反学习与条件化定理是精确有理数计算（技术简单但结论强），有限步界的技术（Taylor 展开 + biased-SA 精度地板）是标准的；方向平衡是凸几何观察，但二值 one-hot 的显式致零混合此前未见。非保守性是已有体裁（Nota & Thomas 1906.07073）的具体 GRPO 计算，不是新现象。** 缺陷律与精确公式是支撑引理，机制本身有文献先例。
- **有限步/假设**：global-std 去掉了 per-prompt 难度偏差，给出无偏有限步界；per-prompt 平滑 std 的有限步预算下界在 §4 给出（population、随机、加法/二次 sample std 的严格双边界，以及 $K\ge3$ 的量化反学习与显式有限 $\delta$ 条件化定理），不再只是“实验观察”。
- **对 review 建议的“按 $\kappa_q$ 归一化去偏”的回应**：这个建议在原理上是**对的**：对与群组无关的权重（population std 或独立 pilot std），$\kappa_q=(1-1/G)w_q$，所以除以 $\kappa_q$ 把有效权重变成 $w_q/\kappa_q=1/(1-1/G)$，即与 $q$ 无关的常数；drift 恢复为 $\nabla J_q$，pooled drift 变成 $(1/2)(\nabla J_0+\nabla J_1)\ne0$（镜像对平衡混合）。代价是需要一个与当前群组独立的 pilot 逐 prompt 估计 $\kappa_q$（否则自引用偏差），且 pilot 方差进入估计量。本文的 global-std 是这个思路的**极端简化**：把所有 $\kappa_q$ 换成一个全局常数，无需逐 prompt pilot。事实上，对 population std，$\kappa_q$ 去偏后的有效权重恰为 $1/(1-1/G)$，即 global-std 取 $s_{\rm glob}=1-1/G$ 的特例；global-std 用单一 $s_{\rm glob}$ 近似它，避免了逐 prompt pilot。缺陷律说明 per-prompt std 本身（**不除以** $\kappa_q$）会精确抵消，而 κ_q 去偏或 global-std 都能恢复 pooled 梯度。
- **验收后修正**：路径wise“从不移动”已改为“耦合下路径wise 为零；独立采样时期望为零（$\theta$ 为零均值鞅）”；引理 2.2 的应用改为先固定 $\theta$；定理 4.1/8.9 的 $\kappa$ 补上因子 2；样本 std 的 $C_D$ 曾用经验值（$27/32$ 只用于独立权重；第七轮已由定理 4.1d/4.1e 的严格界取代）；$H$ 表补上 $(1-1/G)$ 并用 $|D|$ 上界重算；pilot 误差改为乘性 $\kappa$ 界（无 $\delta_s^2$ 项）；$B\ne0$ 改为 $\nabla J\ne0$。详见 `paths/SYNTHESIS-NOTES.md`。
- **本轮加强（sample std 的严格有限步定理）**：新增定理 4.1d / `proof/08` 定理 8.5b/8.5c。对**标准组内 $1/G$ 总体 std 的加法平滑**（TRL `std+eps` 的加法平滑形式），给出精确有限 $G$ 律 $\mathbb E[g]=-\frac12(c-1)\delta\mathbb E[s_X^2/((s_X+\delta)(cs_X+\delta))]$ 和双边有限步界 $\frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}$（$c=10,\Delta=0.45$），不依赖经验常数 $C_D$。这把“严格定理只覆盖 population/群组独立权重”的缺口补上。**二次平滑**随后由定理 4.1e 升级为严格双边界（$C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$、$H=\Theta(1/\delta^2)$）；**一般 $K\ge3$** 由定理 4.1f 的量化反学习（$C<0$ 时期望 $J$-progress 为负）与定理 4.1g 的条件化正向前进（$C>0$ 时正向 drift；瞬时速率）处理：无条件版本不成立，条件化版本成立；定理 4.1h 进一步给出所有 $\delta>0$ 的显式双边界。
- **第三轮验收后修正**：新增非保守性定理（定理 3.9 / `proof/09`）；二次平滑 $|D|$ 上界改为 $0.25(c-1)\delta^2/\sigma_{\min}^3$（修正 $c=1.1$ 反例，$c=10$ 时为 $27.7\delta^2$）；H 表的 $\max|D|$ 口径改为在 $p=0.4$ 取到；删除“任何步长/步数都不能降低 gap”，改为“零期望 drift、$\theta$ 为零均值鞅”；§11/§12 改为精确 logit 更新；样本 std 的有限步标度当时未作为定理（第七轮已把**加法/二次平滑**分别升级为定理 4.1d/4.1e 的严格双边界；一般 $K\ge3$ 由反学习定理 4.1f 与条件化定理 4.1g 处理）。**非保守性只否定欧氏梯度**（仍可能是度量梯度流/有 Lyapunov 函数）；**二值 RLVR 下 curl 为零，结果不适用**；新增**有界步长下的步数下界**推论 4.1b；披露 2601.23135 的 1.5B 实验显示 per-prompt 优于 global，本文只声称 mirror-pair worst-case 修复。
- **第二轮验收后修正**：临界指数方向改为“$\alpha^\star$ 只是 $D=0$ 零点，符号由 $D/B$ 决定”；$A_1=-A_0$ 改为加权优势 $(r_1-\bar r_1)w_1=-(r_0-\bar r_0)w_0$；定理 4.1/8.9 明确为 Euler $p$-动力学（精确 logit 的 $O(\eta^2)$ 项由定理 4.4 处理）；$C_D$ 的 $\delta$-一致界当时未解析证明；求和改为 $\sum|D(p_n)|\eta_n$；baseline 引用补上群组均值分解；$G_{\max}$ 口径改为固定 $G$ 下 $O(1)$；pilot 放大因子改为 $1+\delta_s$；固定单 prompt 的 drift 改为 $\kappa\nabla J+b$。详见 `paths/SYNTHESIS-NOTES.md`。
- **独立验证**：`paths/path-G.md` 用独立枚举/模拟复核了精确抵消、缺陷律、global-std drift 与有限步界；`path-F`/`path-F2` 负责原创性/撞车审计。本文早期把 $\delta$ 标度写成 $O(\delta)$，现已按实现区分：加法平滑 $\Theta(\delta)$、二次平滑 $\Theta(\delta^2)$。
- **对 2026-10-31 复审的回应**：复审指出镜像条件是余维 1、$K\ge3$ 构造特殊、机制有先例。本文新增定理 3.5b/8.5k（affine cancellation：把镜像假设减弱为负仿射 reward 对，任意 $K$；对 $K=2$ 零 drift 集是开锥；对 $K>2$ 负仿射族是余维 $K-2$ 的子流形，不是开集）、定理 4.1i/8.5i（均匀策略唯一对所有 reward 安全；每个非均匀 interior 策略都有反学习 mirror pair）、注 8.5j（近似镜像的相对 drift 为 $O(\epsilon)$）；摘要已显著披露 2601.23135 的相反实证。机制先例（2510.23049、2607.00152、2609.19164）仍明确承认，不声称首次发现。

## 1. 模型与 S1 修正

### 1.1 单 prompt 与多 prompt

固定 context/prompt 分布 $\mu$。对每个 $q$，$J_q(\theta)=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[R_q(a)]$，$J(\theta)=\mathbb E_{q\sim\mu}[J_q(\theta)]$。每轮对每个 q 采 $G$ 个动作，计算

$$
\hat A_{q,i}=(R_{q,i}-\bar R_q)\,w_q,\qquad
g_q=\frac1G\sum_{i=1}^G\hat A_{q,i}S_{q,i},\qquad
S_{q,i}=\nabla_\theta\log\pi_\theta(a_{q,i}\mid q).
$$

batch 估计量 $g=\sum_q\mu_qg_q$。标准 GRPO 取 $w_q=1/s_q$（样本标准差）。

**S1 修正**：旧版把 batch drift 写成 $\kappa(\theta)\nabla J(\theta)+b(\theta)$，这是错的。正确的条件是：

- 固定 $q$：$\mathbb E[g_q\mid q]=\kappa_q\nabla J_q+b_q$；
- batch：$\mathbb E[g]=\mathbb E_q[\kappa_q\nabla J_q]+\mathbb E_q[b_q]$。

$\kappa_q$ 依赖 q 的 reward 方差，不能提出来。$\mathcal B=\mathbb E_q[(\kappa_q-1)\nabla J_q]$ 是 $O(1)$ 的 difficulty bias。详细推导见 `proof/02-estimator.md` §2.4b 与 `proof/08-multi-prompt.md` §8.1。缺陷律进一步指出：在镜像对 + 平衡混合 + 尺度等变权重时，$\mathbb E_q[\kappa_q\nabla J_q]$ 不只是“不等于 $\kappa\nabla J$”，而是**精确等于零**。

### 1.2 模型范围

- 任意有限 horizon MDP、终端 payoff $f=Rw$、任意可微 full-support 策略；per-prompt 结果对固定 q 成立。
- 多 prompt 的新结果在 bandit/contextual bandit 上给出精确缺陷律、反例与修复；full MDP 的多 prompt 版本留作 open（见 §10）。
- 长度归一化吸收进 $w$；KL 作为额外漂移项；$K=1$ 与信任域内 $K>1$ 的 clipping 分析见 §7。
- 标准假设 (A1)–(A7)：有界 reward、Lipschitz score、紧参数集、Robbins-Monro 步长、$G\ge3$、$\delta>0$。A8a（样本漂移 Lipschitz）由引理 4.2 推出；A8b（总体漂移 Lipschitz）是额外的 ODE 正则性假设。**缺陷律与精确有限 $G$ 公式是代数结果，只需要有限动作集、可微策略、$G\ge2$、$\delta=0$，不需要 (A1)–(A7)**；标准假设只用于第 4/5 节的 SA 有限步界。

## 2. 单 prompt 的精确分解（支撑结果）

**定理 2.1**（group-mean identity） 对固定 q，未标准化群组均值估计量满足

$$
\mathbb E\left[\frac1G\sum_i(R_{q,i}-\bar R_q)w_{q,i}S_{q,i}\right]=\left(1-\frac1G\right)\nabla J_q(\theta).
$$

**定理 2.2**（std 分解） 对固定 q、$G\ge3$、$\delta>0$，

$$
\mathbb E[g_q\mid q]=\kappa_q\nabla J_q+b_q,
\qquad
\kappa_q=\left(1-\frac1G\right)\mathbb E[1/s_{q,-i}\mid q]\in[\kappa_{q,\min},\kappa_{q,\max}],
\qquad
\|b_q\|\le C_q/G,
$$

$$
\kappa_{q,\min}=\frac{1-1/G}{R_{\max}+\delta},\qquad
\kappa_{q,\max}=\frac{1-1/G}{\delta},\qquad
C_q=\frac{R_{\max}w_{\max}HB_s(R_{\max}^2+\delta^2)}{\delta^3}.
$$

证明见 `proof/02-estimator.md` 引理 2.4、定理 2.5。**注意**：这是单 q 的条件结论；$b_q$ 是 $O(1/G)$，但 $\kappa_q$ 的 prompt 异质性会在 batch 中产生 $O(1)$ 的 $\mathcal B$。

## 3. 缺陷律与精确有限 $G$ 抵消

旧版要额外假设 $\kappa_q$ 同质，才能把 batch drift 写成标量乘 $\nabla J$。本节证明：在镜像 prompt 对 + 与群组无关的 per-prompt 权重这个类上，**不需要同质假设**——$\kappa_q$ 的异质性被精确吸收进一个标量 $D/B$，drift 仍然是 $\kappa\nabla J$。这把 S1 的“$\kappa_q$ 不是标量”从一个障碍变成一个可计算的缺陷量。

### 3.1 镜像对与缺陷律

**定义 3.1（镜像 prompt 对）** 称 context 对 $(0,1)$ 是尺度 $c>1$ 的镜像对，若它们共享动作集与策略，且
$$
r_1(a)=c\,(1-r_0(a))\quad(\forall a).
$$
（更一般的仿射反射 $r_1=c(b-r_0)$ 可通过中心化化归为此形式。）

**定义 3.2（per-prompt 权重）** 权重 $w_q>0$ 与当前群组无关，若它是 $\theta$ 的确定性函数，或只依赖独立 pilot/历史（$w_q\in\mathcal F_{n-1}$）。样本 std 依赖当前群组，由 §3.2 的精确公式覆盖。

**定理 3.3**（defect law） 设 $(0,1)$ 是尺度 $c>1$ 的镜像对，混合权重 $\mu_0,\mu_1>0$，$\mu_0+\mu_1=1$。设 $w_0,w_1>0$ 与当前群组无关（可以是 $\theta$ 的函数；证明中先固定 $\theta$），$\sigma_q=\mathrm{sd}_\pi(r_q)>0$。则 pooled 估计量 $g=\sum_q\mu_qg_q$ 满足

$$
\mathbb E[g\mid\theta]=\kappa\,\nabla J(\theta),
\qquad
\kappa=\left(1-\frac1G\right)\frac{\mu_0w_0\sigma_0-\mu_1w_1\sigma_1}{\mu_0\sigma_0-\mu_1\sigma_1}\quad(B\ne0;\ \text{零 drift 判据另需 }\nabla J\ne0).
$$

特别地：

1. 若 $\nabla J\ne0$（例如 $\nabla J_0\ne0$ 且 $B\ne0$），$\mathbb E[g]=0$ 当且仅当 $\mu_0w_0\sigma_0=\mu_1w_1\sigma_1$。
2. **per-prompt std** $w_q=1/\sigma_q$：$\mu_0w_0\sigma_0-\mu_1w_1\sigma_1=\mu_0-\mu_1$，故平衡混合给出精确零 drift，非平衡混合给出非零 drift。
3. **population/oracle/独立 pilot std**：只要权重是尺度等变的（$w(c\sigma)=c^{-1}w(\sigma)$），平衡混合仍给出 $D=0$。独立 pilot 不修复问题。
4. **全局权重** $w_0=w_1=w$：$\kappa=(1-1/G)w>0$，方向与 $\nabla J$ 一致。
5. **幂权重** $w_q=\sigma_q^{-\alpha}$：零 drift 的临界指数为 $\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$。$\alpha^\star$ 只是 $D=0$ 的临界指数；$\kappa$ 的符号由 $\operatorname{sign}(D/B)$ 决定，**不能只比较 $\alpha$ 与 $\alpha^\star$**。在**平衡混合** $\mu_0=\mu_1$ 下 $B<0$、$D$ 随 $\alpha$ 递增，故 $\alpha<\alpha^\star$ 时 $\kappa>0$，$\alpha>\alpha^\star$ 时 $\kappa<0$；非平衡混合时符号可能翻转（例如 $\mu_0=0.99,\mu_1=0.01,c=10$ 时 $\alpha^\star\approx-0.996$，但 $\alpha=0.5>\alpha^\star$ 仍有 $\kappa>0$，因为此时 $B>0$）。
6. **prompt 重加权** $\mu_q\propto\sigma_q$（IS-GRPO 式）：$D=\mu_0-\mu_1\ne0$，故重加权确实修复抵消。
7. **per-prompt std 的符号条件**：$w_q=1/\sigma_q$ 时 $\kappa>0\iff(\mu_0-\mu_1)(\mu_0-c\mu_1)>0$。过采样容易 prompt（$\mu_0>\mu_1$）时，若 $\mu_0<c\mu_1$（中等过采样），$\kappa<0$，更新**逆着** $\nabla J$ 走；只有极端过采样（$\mu_0>c\mu_1$）才 $\kappa>0$。过采样难 prompt（$\mu_1>\mu_0$）时 $\kappa>0$，是正确的下降方向。

**证明**：由 $r_1=c(1-r_0)$ 得 $\nabla J_1=-c\nabla J_0$，$\sigma_1=c\sigma_0$，故 $\nabla J=(\mu_0-c\mu_1)\nabla J_0$。另一方面，固定 $\theta$。在该 $\theta$ 上 $w_q=w_q(\theta)$ 是常数（与当前群组无关）。由群组均值的分解 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$（定理 2.3）和引理 2.2（对 $R_i-\bar R_{-i}$ 用 baseline，固定 $\theta$ 下 $\mathbb E[S_i\mid\theta]=0$），得 $\mathbb E[g_q\mid q,\theta]=(1-1/G)w_q(\theta)\nabla J_q(\theta)$。合并得
$$
\mathbb E[g]=\left(1-\frac1G\right)(\mu_0w_0-c\mu_1w_1)\nabla J_0
=\left(1-\frac1G\right)\frac{D}{B}\nabla J,
$$
其中 $c=\sigma_1/\sigma_0$，$D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1$，$B=\mu_0\sigma_0-\mu_1\sigma_1$。其余各款由代入 $w_q$ 直接得到。$\square$

**注 3.4（这不是有限样本偏差）** 定理 3.3 对 population std、oracle std、独立 pilot std 都成立。因此“用更多样本/更大 pilot 消除自归一化偏差”不能修复零 drift：只要权重保持尺度等变，平衡镜像对的 drift 就精确为零。修复必须**破坏尺度等变性**：全局尺度、prompt 重加权、或向全局尺度收缩。

### 3.2 精确有限 $G$ 公式与路径wise 抵消

**定理 3.5**（exact finite-$G$ formula） 两 action、共享策略 $p=\pi(a_1)$、镜像 reward $r_0=(1,0)$、$r_1=(0,c)$（$c>1$），混合权重 $\mu_0,\mu_1$。取 $\delta=0$ 的**组内 $1/G$ 总体 std**（本文简称“样本 std”；$s_X=\sqrt{\frac1G\sum_i(X_i-\bar X)^2}$；本文统一用这个 $1/G$ 总体 std，不是 $1/(G-1)$ 的无偏样本 std。若实现用无偏 std，率不变、常数按比例调整），$X_i=\mathbf 1\{a_i=a_1\}$，退化群组（$s_X=0$）约定 advantage 为 0。则对每个群组 $X$，在把两个 context 耦合到同一动作序列的构造下，

$$
g=(\mu_0-\mu_1)\,s_X
$$

（沿 score 方向）。因此对任意 $G\ge2$、$p\in(0,1)$、$c>1$，

$$
\mathbb E[g]=(\mu_0-\mu_1)\,\mathbb E[s_X].
$$

特别地，平衡混合 $\mu_0=\mu_1$ 给出**精确零期望 drift**，与 $G,p,c$ 无关（独立采样时 $\mathbb E[g]=0$）。由于两个 context 的群组同分布（都从共享策略 iid 采样），路径wise 公式的期望等于**独立群组算法**的期望。更一般地，若 $w$ 是尺度等变（degree $-1$）且反射不变的权重，则路径wise
$$
g=(\mu_0-\mu_1)\,s_X^2\,w(X).
$$

**证明**：$s_X=0$ 的退化群组由约定直接给出 $g=0=(\mu_0-\mu_1)s_X$；下面假设 $s_X>0$。固定群组 $X$。context 0 的 reward 为 $X_i$，context 1 的 reward 为 $c(1-X_i)$。对 context 0，
$$
g_0=w(X)\cdot\frac1G\sum_i(X_i-\bar X)(X_i-p)=w(X)s_X^2,
$$
因为 $\sum_i(X_i-\bar X)(X_i-p)=G\bar X(1-\bar X)=Gs_X^2$。对 context 1，$R^1_i-\bar R^1=-c(X_i-\bar X)$，且由尺度等变与反射不变，$w(R^1)=c^{-1}w(X)$，故 $g_1=-w(X)s_X^2$。合并得 $g=(\mu_0-\mu_1)w(X)s_X^2$；取 $w=1/s_X$ 即得。$\square$

**定理 3.5b**（affine cancellation；任意 $K$；`proof/08` 定理 8.5k） 任意 $K$、任意 $G$、共享策略、两个 prompt $r_0,r_1$、平衡混合、per-prompt 尺度等变权重 $w_q=w(\sigma_q)$（population std、独立 pilot std、sample std $\delta=0$ 都算）。若 $r_1=\alpha r_0+\beta$ 是**负仿射变换**（$\alpha<0$，$\beta$ 任意），则
$$
\mathbb E[g]=\frac12\bigl(\mathbb E[g_0]+\mathbb E[g_1]\bigr)=0.
$$
镜像对 $r_1=A-c r_0$（$c>0$）是 $\alpha=-c,\beta=A$ 的特例；对 $K=2$，任意相反 action ordering 的 reward 对都是负仿射像，故 opposite-order cancellation 也是特例。因此精确抵消对**任意动作集、任意负仿射 reward 对**成立，对 $K=2$，零 drift 集包含开锥；对 $K>2$，负仿射族是余维 $K-2$ 的子流形，不是开集。这把定理 3.5 的镜像假设减弱为“负仿射 reward 对”。证明见 `proof/08` 定理 8.5k：估计量对正仿射 reward 变换不变、对负仿射变号，故负仿射联系的两个 prompt 的 drift 精确相反，平衡混合相消。

**注 3.6（$\delta>0$ 的精确公式与两种平滑）** 在同样的耦合下，
- 二次平滑 $w_q=1/\sqrt{s_q^2+\delta^2}$：
  $$
  g=\mu_0\frac{s_X^2}{\sqrt{s_X^2+\delta^2}}-\mu_1\frac{c\,s_X^2}{\sqrt{c^2s_X^2+\delta^2}};
  $$
- 加法平滑 $w_q=1/(s_q+\delta)$（TRL 的 `std+eps`）：
  $$
  g=\mu_0\frac{s_X^2}{s_X+\delta}-\mu_1\frac{c\,s_X^2}{cs_X+\delta}.
  $$

两式在 $\delta=0$ 时都退化为 $(\mu_0-\mu_1)s_X$。平衡混合时，二次平滑的 drift 为 $\Theta(\delta^2)$，加法平滑的 drift 为 $\Theta(\delta)$（§4 给出严格下界）。**实现细节很重要**：默认的 `std+eps` 比二次平滑的 drift 大得多（$\delta$ 而非 $\delta^2$；$\delta=10^{-4}$ 时差四个数量级），因此实际中更容易“勉强移动”，但仍需 $\Omega(1/\delta)$ 的步长预算。

**注 3.7（不平衡混合的符号）** 在 $\delta=0$、$\mu_0\ne\mu_1$ 时，耦合下 $g=(\mu_0-\mu_1)s_X$（独立采样时 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$）。若难 prompt（context 1，reward 尺度大）被过采样（$\mu_1>\mu_0$），则 $g<0$，沿 $p$ 减小方向移动；在例子中 $p=0$ 是最优边界，故这是正确的下降方向。反之，过采样容易 prompt 会把策略推向次优边界。这给出了“难度采样”的一个精确的有限 $G$ 解释。

**推论 3.8**（标准 GRPO 的精确不可能性） 在定理 3.5 的平衡混合例子中，**在把两个 context 耦合到同一动作序列的构造下**，任何尺度等变、反射不变的 per-prompt 权重的 pooled 更新路径wise 为零：$g=0$ 对每个群组成立。**在同样的耦合下，这个路径wise 抵消对任意动作集、任意策略、任意 $G$ 成立**：镜像对给出 $r_1-\bar r_1=-c(r_0-\bar r_0)$，尺度等变权重给出 $w_1=c^{-1}w_0$，故**加权** advantage $(r_1-\bar r_1)w_1=-(r_0-\bar r_0)w_0$ 相反；两 action 只是为了得到闭式 $g=(\mu_0-\mu_1)s_X$。对**独立采样**的真实算法，路径wise 更新为 $g=\frac12(s_{X_0}-s_{X_1})$，其中 $X_0,X_1$ 独立同分布，一般非零；但 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]=0$，故 $\theta_n$ 是零均值鞅，$\mathbb E[\theta_N]=\theta_0$。因此正确的陈述是：**期望 drift 为零、平均动力学的固定点集是整个区间**；不是“单条路径不动”。目标梯度为
$$
\nabla J(p)=\frac{1-c}{2}p(1-p)\,(1,-1)^\top=-4.5p(1-p)(1,-1)^\top\ne0,
$$
故固定点集是整个区间 $(0,1)$，包含任意次优策略；这不是“$O(1/G)$ 邻域”，而是**精确的连续伪稳定点**。

**二值 reward 的说明**：镜像对 $r_1=c(1-r_0)$ 在 $c\ne1$ 时不是二值 $0/1$ reward，但**标准 RLVR 的二值 reward 同样在零 drift 域内**：one-hot 二值族取 $\mu_q\propto\sigma_q$ 即有 $\mathbb E[g]=0$ 而 $\nabla J\ne0$（定理 4.1v）。一般条件是方向平衡 $\sum_q\mu_q u_q/\sigma_q=0$；镜像对与 one-hot 族分别是 $|A|=2$ 与任意 $|A|$ 的实例。非保守性的例子仍是多级 reward 的。

**与 review S1 的关系**：review 用 $\delta=10^{-3}$ 的数值例子看到残差约 $0.12$、不随 $G$ 衰减。那个例子是一般的 prompt 异质性，不一定是镜像对；对一般 prompt 集，残差仍是 $\mathbb E_q[\kappa_q\nabla J_q]$ 的异质性，本文不声称它为零。定理 3.5 给出的是**镜像对**这一特例的精确行为：平衡混合**期望**残差精确为零（独立采样时单条路径仍有零均值波动），非平衡混合期望残差精确为 $(\mu_0-\mu_1)\mathbb E[s_X]$，而不是 $1/G$。这把“$O(1)$ 残差”的来源定位为**尺度等变性 + 镜像结构**，而不是自归一化的有限样本偏差。

### 3.3 非保守性：per-prompt std 不是任何目标的**欧氏**梯度流

第 3.1–3.2 节说明 per-prompt std 可以精确抵消；本节给出一个**不同但无动力学后果**的具体计算：即使只有一个 prompt、算法在移动，per-prompt std 的 drift 场也**不是某个 $\Phi$ 的欧氏梯度场**，因此不能写成另一个目标的欧氏梯度流；但 $G=\kappa\nabla J$（$\kappa>0$），算法仍是 $J$ 的时间重参数化梯度流。

**定理 3.9**（非保守性；`proof/09-nonconservative.md` 定理 9.2） 单 prompt、3 action、softmax 策略 $\pi=(\pi_1,\pi_2,\pi_3)$、reward $r=(1,0,1/2)$，population per-prompt std drift
$$
G(\theta)=\left(1-\frac1G\right)\frac{\nabla J(\theta)}{\sigma(\theta)}.
$$
在 $\pi=(1/2,1/4,1/4)$（即 $\theta^\star=(\log2,0,0)$）处，标量 curl 为
$$
\mathrm{curl}\,G(\theta^\star)
=\frac{C}{256\,(11/64)^{3/2}}>0,
\qquad C=1-\frac1G.
$$
因此 $G$ 在 $\theta^\star$ 的某个邻域内不是任何 $\Phi$ 的**欧氏**梯度；per-prompt std GRPO 不是任何目标的**欧氏**梯度流。

**证明（要点）**：令 $d_a=r_a-J$，$\pi_a=\pi_\theta(a)$，$\varepsilon_{12}=\pi_3,\varepsilon_{13}=-\pi_2,\varepsilon_{23}=\pi_1,\varepsilon_{ba}=-\varepsilon_{ab}$。直接计算给出
$$
\mathrm{curl}\,G=-\frac{C}{2\sigma^3}\sum_{a,b}\pi_ad_a^2\,\pi_bd_b\,\varepsilon_{ab}.
$$
在 $\pi=(1/2,1/4,1/4)$、$r=(1,0,1/2)$ 处，$J=5/8$，$d=(3/8,-5/8,-1/8)$，$\sigma^2=11/64$，求和为 $-1/128\ne0$，故 curl $>0$。若 $G=\nabla\Phi$ 且 $\Phi$ 二阶连续可微，则 curl $\equiv0$，矛盾。完整推导见 `proof/09`。$\square$

**为什么这是新的**：2607.00152 的精确有限 $G$ 恒等式给出单步梯度的**值**；本节讨论的是这个向量场在参数空间中的**可积性**。两者是不同层面的陈述：一个场可以有正确的单步梯度值，但不是任何目标的梯度。在一般自适应优化中，状态依赖预条件子通常不是梯度（Adam 等），这不是新的一般现象；**2601.10201** 已指出二值 reward 下标准化 GRPO 的 drift 是 $2\arcsin\sqrt p$ 的 score，**Nota & Thomas (1906.07073)** 已确立“某个 PG 变体不是任何函数的梯度”这一体裁；**GradAlign (2602.21492) Appendix C.3 已给出 3 action、非二值 $R=(0,1,3)$、uniform $\pi$ 的同类反例（expected normalized gradient 不是 $\nabla J$ 的标量倍），Theorem 4.2 还证明二值 reward 下是正标量倍**。本文的新意只是给出 GRPO per-prompt std 的**精确 curl 公式与有理数反例**（一个具体的三 action 计算），**不声称发现新现象，也没有动力学后果**。这个结果也不依赖镜像对/多 prompt/尺度等变权重，是单 prompt 的窄义计算。

**没有动力学后果（关键限定）**：per-prompt std 的 $G=\kappa(\theta)\nabla J$ 且 $\kappa>0$，所以 ODE 轨迹与 $\nabla J$ 的欧氏梯度流只差**时间重参数化**；$V=J^*-J$ 是严格 Lyapunov 函数（$\dot V=-\kappa\|\nabla J\|^2<0$），$J$ 单调递增，极限集/收敛定理仍可套用。$\kappa(\theta)$ 只改变速度，不改变轨迹/极限集。因此非保守性**不构成** per-prompt 与 global-std 的动力学分离；两者的区别只是 $\kappa$ 的常数 vs $\theta$-依赖（影响有限步速度/偏差），不是优化目标或收敛性的区别。curl 只否定“$G$ 是另一个 $\Phi$ 的欧氏梯度”，不否定“$J$ 被优化”。

**正向对照（定理 9.3）**：单 prompt、$\sigma>0$ 时，per-prompt std 的 population ODE 是未标准化梯度流的时间重参数化，时钟速率 $(1-1/G)/\sigma(\theta(t))$；轨迹/极限集相同，只改变速度。**镜像对的 $\kappa=0$ 是唯一退化**（时钟停摆）；除此之外，单 prompt 的 per-prompt std 不是不同的目标。多 prompt 的失败发生在聚合层（drift 一般不是标量乘 $\nabla J$），不在单 prompt 层。这把第 3.3 节的负结果与单 prompt 的正结果统一成一个二分。

**重要限定（度量梯度流）**：非零欧氏 curl 只否定“$G$ 是某个 $\Phi$ 的**欧氏**梯度”；$G$ 仍可能是某个非欧氏度量（如 Fisher 信息度量）下的梯度流，也可能存在 Lyapunov 函数。因此本文只否定**欧氏梯度/普通梯度流**解释，不声称“标准梯度流理论不适用”。

**二值 reward 的限制**：本节定理的例子 $r=(1,0,1/2)$ 是**非二值**的；二值 RLVR 下本节的非保守性机制是否出现不在本文定理范围（即便出现，由 5.1 的 Lyapunov 论证它也没有动力学后果）。因此本文只声称：一般（非二值）reward 下 per-prompt std 的欧氏梯度解释不成立。多 prompt 的非保守性不在本文定理范围。

**边界**：population 版本严格证明；有限 $G$ 样本 std 的解析 curl 不在本文定理范围。2 action 时参数空间一维，任何场都保守，非保守性不可见。

## 4. 有限步预算下界：进展正比于缺陷

定理 3.3 给出 drift 的精确幅度 $\kappa\propto D$。由于 $D$ 衡量权重偏离“尺度等变”的程度，**任何近等变的 per-prompt 平滑都只能以正比于 $|D|$ 的速率前进**。下面把这个陈述变成有限步定理。

**定位**：这是 **estimator-class 的 finite-step budget bound / no-progress bound**，不是 minimax 或信息论下界；它只说在镜像族内、对 per-prompt 尺度等变的估计量，任何步长序列要降低常数 gap 需要 $\Omega(1/|D|)$ 的总步长预算。它不声称所有 GRPO 实例都慢，也不声称样本复杂度下界。**步长策略的 caveat**：若允许 $\eta_n$ 随 $1/|D|$ 增大（SA 稳定性允许 $\eta\lesssim1/\kappa\asymp1/|D|$），步数可以不变；$\Omega(1/|D|)$ 是**总预算**下界，只有在固定步长（或步长不随 $\delta$ 增大）时才等价于步数下界 $\Omega(1/(\eta_{\max}|D|))$。证明本身是初等的（drift 有界 ⇒ 总进展有界）；非平凡的部分是缺陷 $D$ 的**精确标度**（定理 3.3/推论 4.2），它把“偏差小”转化为“步数下界”。

### 4.1 population 版本

**定理 4.1**（population finite-step lower bound） 在定理 3.5 的 $c=10$ 两 action 镜像例子中，设 $\mu_0=\mu_1=1/2$，使用与群组无关的权重 $w_0,w_1$，并沿用定理 3.3 的
$$
D=\mu_0w_0\sigma_0-\mu_1w_1\sigma_1=\tfrac12(w_0\sigma_0-w_1\sigma_1).
$$
令 $p_n$ 为 **Euler $p$-动力学** $p_{n+1}=p_n+\eta_n\,p_n(1-p_n)\,\mathbb E[g]$（即 logit 更新 $\theta_{n+1}=\theta_n+\eta_n g$ 的一阶 $p$-坐标形式；精确 logit 更新多出 $O(\eta_n^2)$ 项，由定理 4.4 的二阶 Taylor 处理）。则对任意 $p_n\in[1/4,3/4]$，

$$
\left|\Delta\mathrm{gap}_n\right|\le 4.5\,\eta_n\,(1-1/G)\,|D|\,\sigma_0^3\le \frac{9}{16}\,\eta_n\,(1-1/G)\,|D|,
\qquad
\mathrm{gap}(p)=4.5p.
$$

因此对任意 $N$，
$$
\mathrm{gap}(p_N)\ge \mathrm{gap}(p_0)-\frac{9}{16}(1-1/G)\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$
若记 $\overline{|D|}_N=\max_{n<N}|D(p_n)|$，则要把 gap 降低 $0<\Delta\le9/8$（目标 $p\ge1/4$），总步长预算 $H_N=\sum_{n<N}\eta_n$ 必须满足
$$
H_N\ge\frac{16\Delta}{9(1-1/G)\overline{|D|}_N}=\Omega\!\left(\frac1{(1-1/G)\overline{|D|}_N}\right).
$$

**证明**：由定理 3.3，$\mathbb E[g]=\kappa\nabla J$，$\nabla J=-4.5p(1-p)$，$\kappa=(1-1/G)D/B=2(1-1/G)D/(\sigma_0-\sigma_1)$（因 $B=\frac12(\sigma_0-\sigma_1)$），$\sigma_1=c\sigma_0$。代入得 $\mathbb E[g]=(1-1/G)D\sigma_0$。population 更新为 $\Delta p=\eta p(1-p)\mathbb E[g]=\eta(1-1/G)D\sigma_0^3$，故 $\Delta\mathrm{gap}=4.5\eta(1-1/G)D\sigma_0^3$。在 $p\in[1/4,3/4]$ 上 $\sigma_0^3\le1/8$，故 $|\Delta\mathrm{gap}|\le4.5\eta(1-1/G)|D|/8=\frac{9}{16}\eta(1-1/G)|D|$。求和即得。$\square$

**推论 4.1b**（步数下界，标准有界步长假设） 若步长满足标准稳定性界 $\eta_n\le\eta_{\max}$（例如 $\eta_{\max}=1/(3L\kappa_{\max})$），则任何 per-prompt scale-equivariant 方法要把 gap 降低 $0<\Delta\le9/8$ 需要
$$
N\ge\frac{16\Delta}{9\,\eta_{\max}\,\overline{|D|}_N}
$$
步。对加法平滑，$N=\Omega(1/(\eta_{\max}\delta))$；对二次平滑，$N=\Omega(1/(\eta_{\max}\delta^2))$。**这是一个真正的步数下界**（在标准有界步长假设下），而不只是总步长预算；若允许 $\eta_n$ 随 $1/|D|$ 增长，步数可以不变，此时只有预算下界。

**推论 4.1c**（双边同阶率，$c=10$，$\Delta=0.45$，$p\in[1/4,3/4]$） 在 Euler $p$-动力学、$\delta\le\sigma_{\min}$ 下，从 $p=0.5$ 到 $p=0.4$（$\Delta=0.45$）的预算 $H$ 满足
$$
\frac{0.769}{(1-1/G)\delta}\le H\le\frac{3.012}{(1-1/G)\delta}
\quad(\text{加法平滑}),
\qquad
\frac{0.0289}{(1-1/G)\delta^2}\le H\le\frac{69.3}{(1-1/G)\delta^2}
\quad(\text{二次平滑}).
$$
因此连续时间下 $H=\Theta(1/\delta)$ / $\Theta(1/\delta^2)$（离散上界的步长条件见注 4.1c'）：下界不是松的单边界，而是与上界同阶的**双边界**（加法情形的上下界只差约 $3.9\times$；二次情形的常数区间较宽但同阶）。对 $G=8$，加法为 $[0.879/\delta,3.442/\delta]$，二次为 $[0.0330/\delta^2,79.2/\delta^2]$。证明见 `proof/08` 推论 8.10b。**注意 $(1-1/G)$ 因子**：$G=3$ 时区间变为 $[1.154/\delta,4.517/\delta]$，覆盖验收指出的 $G=3,\delta=0.4$ 反例（$H=6.59<11.29$）。**注**：$|D|\ge0.409\delta$ 是更一般区间 $[1/4,3/4]$ 的保守下界；在定理 4.1p 的实际轨迹区间 $p\in[0.4,0.5]$ 上，引理 8.5s 已把它改进为 $|D|\ge0.4438\delta$（故 population 上界进一步收紧到 $1.917$），$0.409$ 仅用于 4.1c 的一般区间。

**注 4.1c'（population 离散步长条件）** 推论 4.1c 的**下界**对任意步长成立（迭代在 $[1/4,3/4]$ 内）；**上界** $3.012/((1-1/G)\delta)$ 是连续时间/ODE 版本。离散 Euler 加法平滑下，$|\Delta p_n|\le0.13(1-1/G)\eta_n\delta$，故若 $\eta_n\le0.3846/((1-1/G)\delta)$，则 $H\le4.517/((1-1/G)\delta)$。无此步长条件时大步长可越过目标，上界失效（例：$G=3,\delta=0.4$ 时 $\eta_0=1.442$；$\eta=20$ 时 $H=20>11.295$（连续）且 $>16.93$（修正离散），但 $H\ge0.769/((1-1/G)\delta)=2.884$ 仍成立）。二次平滑同理，步长条件按 $\delta^2$ 缩放。

**定理 4.1d**（sample std 的精确有限 $G$ 律与双边有限步界；`proof/08` 定理 8.5b/8.5c） 在平衡镜像对（$\mu_0=\mu_1=1/2$，$c>1$）中，对每个 context 独立采 $G$ 个动作，使用**标准组内 $1/G$ 总体 std 的加法平滑** $w=1/(s_X+\delta)$（即 TRL `std+eps` 的加法平滑形式；本文用 $1/G$ 总体 std，无偏 std 只改常数，见注 8.5c'，$\delta\ge0$）。则对任意 $G\ge2$、$p\in(0,1)$，
$$
\mathbb E[g]=-\frac12(c-1)\delta\,\mathbb E\!\left[\frac{s_X^2}{(s_X+\delta)(c s_X+\delta)}\right],
\qquad
\left|\mathbb E[g]\right|\le\frac{(c-1)\delta}{2c},
$$
其中 $s_X=\sqrt{\hat p(1-\hat p)}$，$\hat p\sim\mathrm{Bin}(G,p)/G$，被积式在 $s_X=0$ 时取 $0$；$\delta=0$ 时 $\mathbb E[g]=0$，$\delta>0$ 时 $\mathbb E[g]<0$。在 Euler $p$-动力学、$p\in[1/4,3/4]$、$\delta\le\sigma_{\min}$ 下，从 $p=0.5$ 到 $p=0.4$ 的预算满足
$$
\frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}
\qquad(c=10,\ \Delta=0.45),
$$
故连续时间下 $H=\Theta(1/\delta)$（离散上界的步长条件见注 4.1d'）；有界步长下 $N=\Theta(1/(\eta_{\max}\delta))$。**这是标准 sample std 估计量（bandit/无 clipping 版本）的有限步定理**，不需要 population/oracle 权重；与 population 版本不同，它不含 $(1-1/G)$ 的 drift 因子（$1/G$ 总体 std 把群组规模效应吸收进 $s_X$）。证明见 `proof/08` 定理 8.5b/8.5c。

**注 4.1d'（sample std 的离散步长条件）** 定理 4.1d 的**下界** $H\ge0.889/\delta$ 对任意步长成立（迭代在 $[1/4,3/4]$ 内）；**上界** $3.204/((1-1/G)\delta)$ 是连续时间/ODE 版本。离散 Euler 下若 $\eta_n\le0.444/\delta$，则 $H\le4.806/((1-1/G)\delta)$。条件失效时连续/离散上界不再由定理保证，但下界 $0.889/\delta$ 仍成立；该条件是充分的，不是必要的。

**定位**：2607.00152 Theorem 1 覆盖 $\delta=0$ 的精确有限 $G$ 恒等式；2602.05548/2604.06159 是缺陷律/prompt 重加权的机制先例；2602.11128 给出 time-to-target 的 prompt 权重。定理 4.1d 是 $\delta>0$ 的**组内样本 std 的精确闭式期望**（不是 population 近似），并直接给出标准算法的双边有限步预算；检索范围内没有相同陈述。技术难度不高（镜像结构 + 二项期望 + 两个初等不等式），但它是把“严格有限步”从 population/群组独立权重推进到**实际 sample std 算法**的关键一步；本文不声称它是深定理。对一般 $c>1$，两个常数分别变为 $\frac{8\Delta c}{4.5(c-1)\delta}$ 与 $\frac{2B_{\max}(c)\Delta}{4.5(3/16)^2(c-1)(1-1/G)\delta}$，$B_{\max}(c)=(\frac12+\sigma_{\min})(\frac c2+\sigma_{\min})$（`proof/08` 注 8.5d）；率不变。

**定理 4.1t**（有限步预算的精确渐近常数；`proof/08` 定理 8.5x） 在定理 4.1d 的设定中令 $H(\delta)$ 为从 $p=0.5$ 到 $0.4$ 的 ODE 预算、$P_G(p)=1-p^G-(1-p)^G$。则
$$
\lim_{\delta\to0}\delta H(\delta)=\frac{2c}{c-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)P_G(p)} .
$$
更强地，$f_\delta$ 的逐点双边界（$0\le1/c-f_\delta\le\varepsilon(\delta)=O(\delta)$）给出
$$
\frac{C_G}{\delta}\le H(\delta)\le\frac{C_G}{\delta}+O(1),
$$
即真实常数恰为 $C_G$，且下界对每个 $\delta>0$ 成立。对 $G=8$（$c=10$）$C_8\in[0.9081,0.9170]$：定理 4.1d 的下界 $0.889/\delta$ 提高到 $0.9081/\delta$；旧固定上界 $3.662/\delta$ 仍是更松的**有限 $\delta$** 界（约 $4\times$），不由本定理收敛到 $C_8$。population 版本的 $H$ 由同一积分精确给出（无期望），$\delta\to0$ 时趋于 $0.901/(1-1/G)$。又 $C_G$ 随 $G$ 单调降向 $C_\infty=0.9010$，$G=8$ 与它相差 $0.8\%$–$1.8\%$：预算视角下 $G=8$ 已获得几乎全部收益（`proof/08` 注 8.5x''）。这把加法平滑的有限步律从“同阶 $\Theta(1/\delta)$”升级为**上下界共享同一常数 $C_G$ 的尖锐律**（差 $O(1)$）。

**定理 4.1u**（平滑阶数律；`proof/08` 定理 8.5y） 在平衡镜像对 $r_1=A-c\,r_0$、per-prompt 权重族 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$（$\varphi(0)=1$、$\varphi^{(k)}(0)=0$ 对 $1\le k<p$、$\varphi^{(p)}(0)\ne0$）下，pooled drift 的 $\pi$-范数为
$$
\|\mathbb E[g]\|_\pi=\frac12\left(1-\frac1G\right)\left|\varphi\!\left(\frac{\delta}{\sigma_0}\right)-\varphi\!\left(\frac{\delta}{c\sigma_0}\right)\right|=\Theta(\delta^p),
$$
且对**任意 $|A|\ge2$** 成立（$|A|$ 只进入 $\sigma_0$ 与 $\nabla J_0$）；对 $|A|=2$，有限步预算 $H=\Theta(\delta^{-p})$（下降要求 $\varphi^{(p)}(0)<0$，加法/二次核满足；$\varphi^{(p)}(0)>0$ 时同幅反学习）。加法平滑对应 $p=1$、二次平滑对应 $p=2$：**预算指数等于平滑核破坏尺度等变的阶数**，两个已知的 $\Theta(1/\delta)$、$\Theta(1/\delta^2)$ 是同一阶数律的前两阶（指数层面；常数因 sample/population 权重而异）。

**定理 4.1v**（二值 reward 的方向平衡抵消；`proof/08` 定理 8.5z） $K=|A|$ 个 prompt 各对动作 $q$ 给 one-hot 二值 reward $r_q=e_q$、共享策略 $\pi$（$\sigma_q=\|\Pi e_q\|_\pi$ 互异）、population std。取混合 $\mu_q\propto\sigma_q$（一般**不**平衡），则
$$
\mathbb E[g]=0\ \text{精确成立},\qquad \nabla J=\sum_q\mu_q\pi_q(e_q-\pi)\ne0 .
$$
对 $\pi=(0.5,0.3,0.2)$，$\mu=(0.4305,0.3417,0.2278)$、$\nabla J=(0.0336,-0.0065,-0.0271)$。更一般地，$\mathbb E[g]=(1-1/G)\sum_q\mu_q u_q/\sigma_q$，故零 drift $\iff$ 单位方向 $u_q/\sigma_q$ 的凸组合为零（**方向平衡**）；镜像对的 $W_+=W_-$ 是 $|A|=2$ 的退化特例。这把零 drift 域从"非二值镜像对"扩展到**标准 RLVR 的二值 one-hot reward**，且不需要平衡混合。

**定理 4.1w**（任意 $|A|\ge2$ 的有限步预算；`proof/08` 定理 8.5aa） 在定理 4.1u 的镜像对与阶数 $p$ 的核下，若轨迹上 $\sigma_0(\theta)\in[\sigma_{\min},\sigma_{\max}]$，则对任意 $\eta\in(0,1)$、$\delta\le\varepsilon(\eta)\sigma_{\min}$（Taylor 余项 $\le\eta$ 倍首项），
$$
H\le\frac{4\Delta\,\sigma_{\min}^{p-1}}{(1-1/G)(c-1)c_p(\eta)\,\delta^p},\qquad
c_p(\eta)=(1-\eta)\frac{|\varphi^{(p)}(0)|(1-c^{-p})}{p!},
$$
即 $H=O(\delta^{-p})$ 对**任意 $|A|$** 成立（$p=1$ 时与 $\sigma_{\min}$ 无关；$\eta\to0$ 时系数渐近紧，无固定 2 倍余量）。这把 8.5c 的两动作有限步定理去掉了 $|A|=2$ 假设；代价是显式轨迹条件 $\sigma_0>0$（$|A|=2$ 自动满足，$|A|\ge3$ 要求轨迹不趋近 reward 确定的边界）。

**定理 4.1x**（可达三元组上变化的权重都可被致零；常数权重是 minimax 最优；`proof/08` 定理 8.5ab） 在 one-hot 二值族（$K=|A|\ge3$、$r_q=e_q$、population std、$\pi$ interior 且非均匀）上，令 $w$ 为完整逐 prompt 权重，$T_\pi=\{\sigma_q(\pi)\}_{q=1}^K$，并定义保证对齐率
$$
g(w)=\inf_{\pi,\mu:\,\nabla J\ne0}\frac{\langle\nabla J,\mathbb E[g]\rangle}{\|\nabla J\|^2}.
$$
**逐 $\pi$ 二分**：若 $w$ 在 $T_\pi$ 上不全相等，取 $\mu_q\propto1/w(\sigma_q)$ 得 $\mathbb E[g]=0$ 而 $\nabla J\ne0$；若 $w$ 在 $T_\pi$ 上为常数 $c_\pi$，则对所有 $\mu$ 有 $\mathbb E[g]=(1-1/G)c_\pi\nabla J$。因此
$$
g(w)>0\iff w\text{ 在每个可达三元组 }T_\pi\text{ 上为常数}\ \text{且}\ \inf_\pi c_\pi>0 ;
$$
本文的核在可达集上有正下界，第二个条件自动成立。
**充分条件**：$w$ 在可达集 $R=\bigcup_\pi T_\pi$ 上为常数 $\kappa$ ⇒ $g=(1-1/G)\kappa>0$，故 global std 是 minimax 最优；per-prompt std（$1/\sigma$ 在某个 $T_\pi$ 上取不同值）不满足。由于 $g$ 对 $w$ 正齐次，“minimax 最优”指这一正性分类而非有限极大值。这与 REINFORCE++（2501.03262）关于“prompt-level normalization 有偏、global 近似无偏”的论断一致；本文给出的是 worst-case 构造与三元组上的精确分类。

**定理 4.1y（prompt-dependent policy：跨 prompt 抵消消失（block-separable 目标）；`proof/08` 定理 8.5ac）** 若每个 prompt 有自己的策略参数 $\theta_q$、目标 $\bar J=\sum_q\mu_qJ_q(\theta_q)$、每块用归一化更新 $\dot\theta_q=w_q\nabla J_q(\theta_q)$，则
$$
\frac{d\bar J}{dH}=\sum_q\mu_qw_q\|\nabla J_q\|^2>0
$$
对任意 $K,|A|$、reward、核与 $\delta$ 成立；若 $\|\nabla J_q\|\ge\sigma_{\min}$，则预算 $H\le\Delta/(\sigma_{\min}^2\sum_q\mu_qw_q)=O(1)$ 与 $\delta$ 无关。**scope**：比较的是 block-separable 目标 $\bar J$（每块只依赖 $\theta_q$）与共享参数下的 pooled 目标，两者不是同一个优化问题。因此本定理说明“跨 prompt 抵消是共享参数现象”，而不是“同一个 $J$ 在独立策略下更快”；它把 $\Theta(\delta^{-p})$ 归因于参数共享，而非归一化本身。

**定理 4.1z**（$\sigma$-加权采样的精确修复；未平滑 population std；`proof/08` 定理 8.5ad） 对任意 prompt 池与 reward（不需要镜像对）、未平滑 population std $w_q=1/\sigma_q$，若 prompt 以 $\nu_q\propto\mu_q\sigma_q$ 采样并使用 $u_q/\sigma_q$，则
$$
\mathbb E_{q\sim\nu}\left[g_q\right]=\left(1-\frac1G\right)\frac{\nabla J}{\sum_q\mu_q\sigma_q},
$$
即归一化估计量精确等于 $\nabla J$ 的正标量倍。**唯一性的 scope**：若同一个 $\nu$ 对一族**方向独立**的配置（如 $K\le|A|-1$、$F_q$ 线性无关）都给出 $\mathbb E_\nu[g]\propto\nabla J$，则 $\nu_q\propto\mu_q\sigma_q$ 唯一；对**固定 pool** 唯一性不成立（$K=2$、$F_0=-F_1$ 时任意同号的 $\nu_0-\nu_1$ 都可），$K>|A|-1$ 时也不适用。这把 $\delta=0$ 的精确零 drift 定位为采样分布错配，并给出与 global std 不同的**分布级**修复（IS-GRPO 机制）；对平滑核，同一倾斜采样给出 $(1/S)\sum_q\mu_q\varphi(\delta/\sigma_q)u_q$，一般不正比于 $\nabla J$，故不消除 8.5y 的 $\Theta(\delta^p)$ 慢化。

**定理 4.1aa**（二次平滑的精确常数；`proof/08` 定理 8.5ae） 在定理 4.1e 的设定中，令 $s_X$ 为样本 std、
$$
C'_G=\frac{4c^2}{c^2-1}\int_{0.4}^{0.5}\frac{dp}{p(1-p)\,E[1/s_X;\,s_X>0]},
$$
其中 $E[1/s_X;s_X>0]$ 是 $s_X$ 在非退化群组上的调和型期望（有限和）。则
$$
\lim_{\delta\to0}\delta^2H(\delta)=C'_G,\qquad
\frac{C'_G}{\delta^2}\le H(\delta)\le\frac{C'_G}{\delta^2}+O(1).
$$
与 8.5x 一起，两种平滑的 $\Theta(\delta^p)$ 常数都被解析确定（加法由 $P(s_X>0)$、二次由 $E[1/s_X;s_X>0]$ 决定），不需要数值输入。

**定理 4.1ab**（MSE 最优的 prompt 采样；`proof/08` 定理 8.5af） 对任意 prompt 池、population std（$v_q$ 为单位方向；one-hot 族是实例），令 $v_q=u_q/\sigma_q$、$S=\sum_q\mu_q\sigma_q$、$g_*=\nabla J/S\in\mathrm{conv}\{v_q\}$，用 $N$ 个样本的平均估计 $g_*$。对采样分布 $\nu$，$m=\sum_q\nu_qv_q$，
$$
\mathrm{MSE}(\nu)=\|m-g_*\|^2+\frac{1-\|m\|^2}{N},
$$
最优 $m^*=\Pi_{\mathrm{conv}\{v_q\}}\bigl(g_*/(1-1/N)\bigr)$（$N>1$）；最优 $\nu^*$ 为 $m^*$ 的任一凸表示，最优 MSE 为上式。任务采样（$m=\sum\mu_qv_q$，有偏）与 $\sigma$-倾斜采样（$m=g_*$，零偏）是两个端点；最优采样在 $N$ 小时偏向方差最小（范数最大、与 $g_*$ 最对齐）的顶点，$N$ 大时逼近零偏差，且 $m^*\to g_*$（$N\to\infty$），$\min_\nu\mathrm{MSE}\to0$。这给出一个可操作的 prompt 采样规则（需 pilot 估计 $g_*$，其误差进入偏差）。

**定理 4.1ac**（免 pilot 的两阶段自适应采样；`proof/08` 定理 8.5ag） 在定理 4.1ab 的设定中，把 $N$ 个样本分为 $N_1+N_2=N$：第一阶段估计 $\hat g_*$，第二阶段按 8.5af 的最优分布 $\hat\nu=\nu^*(\hat g_*)$ 采样并平均得 $\hat g$。则
$$
\mathbb E\|\hat g-g_*\|^2\le2\,\mathrm{MSE}^*(N_2)+\frac{2}{N_1(1-1/N_2)^2}+\frac{1}{N_2},
$$
取 $N_1=N_2=N/2$ 得 $2\mathrm{MSE}^*(N/2)+4/(N(1-2/N)^2)+2/N=O(1/N)$（$N\ge20$ 时附加项 $\le7/N$），不需要预先知道 $g_*$。这把 8.5af 的 oracle 采样规则变成**免 pilot 的端到端算法保证**：pilot 误差以 $\|\hat g_*-g_*\|^2$ 进入，被投影的 $1$-Lipschitz 性放大为常数倍，不改变 $O(1/N)$ 率。

**定理 4.1ad**（最小范数方向平衡修复；`proof/08` 定理 8.5ah） 设目标方向 $g_*\ne0$、当前归一化更新均值 $m$。则使对齐 $\langle m+u,g_*\rangle_\pi\ge0$ 的**最小范数加性修正**为
$$
u^*=-\frac{\min(0,\langle m,g_*\rangle_\pi)}{\|g_*\|_\pi^2}g_*,
$$
对任意 $\varepsilon>0$，$u^*_\varepsilon=u^*+\varepsilon g_*/\|g_*\|_\pi$ 给出对齐 $\varepsilon\|g_*\|_\pi$ 与范数 $\max(0,-\langle m,g_*\rangle_\pi)/\|g_*\|_\pi+\varepsilon$。修复后的 drift 对齐 $\ge(1-1/G)S\varepsilon\|g_*\|_\pi$，预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|_\pi)$。$u^*$ 在**所有**加性修正中范数最小（不限 $\operatorname{span}\{v_q\}$）；对 population std 且任务分布采样（或 batch 覆盖全池），$g_*$ 可由同一批观测直接算出，不需要额外 pilot、不改变采样分布；$\nu\ne\mu$ 时需重要性权重。代价是有意偏差。三条修复互补：分布级（4.1z）、统计最优（4.1ab）、几何最小（4.1ad）。

**定理 4.1ae**（统一主定理：任意 $|A|$、任意平滑阶 $p$、匹配常数；`proof/08` 定理 8.5ai） 在平衡镜像对 $r_1=A-c\,r_0$ 下：

- (i) **任意 $|A|\ge2$**（两 prompt 镜像对；额外零梯度 prompt 不改变它）（population std 核阶 $p$）：$\|\mathbb E[g]\|_\pi=\frac12(1-1/G)|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|=\Theta(\delta^p)$；
- (ii) **任意 $|A|\ge2$**：若轨迹上 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$，则 $H\le4\Delta\sigma_{\min}^{p-1}/((1-1/G)(c-1)c_p(\eta)\delta^p)$，$c_p(\eta)=(1-\eta)|\varphi^{(p)}(0)|(1-c^{-p})/p!$；
- (iii) **$|A|=2$、sample std、$c=10$ 的匹配常数**（$p=1,2$）：$C_G/\delta^p\le H\le C_G/\delta^p+O(1)$（加法）、$C'_G/\delta^p\le H\le C'_G/\delta^p+O(1)$（二次），$C_G,C'_G$ 见定理 4.1t/4.1aa。

三部分共享同一骨架：镜像给出 $\sigma_1=c\sigma_0,\nabla J_1=-c\nabla J_0$，Taylor 给出阶 $p$，逐点双边界给出匹配常数。这把此前 12 个并列结果组织为一个覆盖任意 $|A|$、任意阶的主定理。

**定理 4.1af**（零 drift 几何–预算字典；任意 $K,|A|$；`proof/08` 定理 8.5aj） 对任意 prompt 池、population std，令 $v_q=u_q/\sigma_q$、$\delta_{\rm hull}=\operatorname{dist}(0,\operatorname{conv}\{v_q\})$。则 $\mathbb E[g]=(1-1/G)\sum_q\mu_qv_q$，零 drift $\iff\sum_q\mu_qv_q=0$；若 $0\notin\operatorname{conv}\{v_q\}$，则对所有 $\mu$ 有 $\|\mathbb E[g]\|_\pi\ge(1-1/G)\delta_{\rm hull}$，且 $|dJ/dH|\ge(1-1/G)\delta_{\rm hull}\|\nabla J\|_\pi|\cos\phi|$，改变 $J$ 的量级 $\Delta$ 所需预算 $H\le\Delta/((1-1/G)\delta_{\rm hull}\|\nabla J\|_\pi|\cos\phi|)$（$\cos\phi\ge0$ 前进、$<0$ 反学习）。$|A|=2$ 的 $W_+=W_-$、one-hot 二值族的正张成、一般池的 $O(1)$ 预算都是它的实例。

**定理 4.1ag**（唯一无偏 ≠ MSE 最优；`proof/08` 定理 8.5ak） 在定理 4.1ab 的设定中（$g_*\ne0$、$N>1$，且存在 $m\in C$ 使 $\langle m,g_*\rangle>\|g_*\|^2$，即 $g_*$ 不是支撑点），$\sigma$-倾斜采样无偏、MSE 为 $(1-\|g_*\|^2)/N$，而 8.5af 的最优 MSE **严格更小**。即 $\sigma$-倾斜是方向独立族上唯一的无偏选择，但对每个有限 $N$ 都不是 MSE 最优；这与 IS-GRPO 的“正对齐”目标形成定量区分。

**定理 4.1ah**（广义匹配律：$J$-进度 $\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$；任意 $|A|$、任意 reward 对；`proof/08` 定理 8.5al） 两 prompt、平衡混合、population std，$u_1=\alpha u_0+v$、$v\perp u_0$、$\alpha<0$、$\Delta=\|v\|_\pi$。则 drift 范数为 $\Theta(\Delta)$，但 $J$-进度为
$$
\frac{dJ}{dH}=\frac14\left(1-\frac1G\right)\Delta^2B(\alpha,\sigma_0,\Delta),
$$
其中 $B=\Theta(1/(|\alpha|\sigma_0))>0$（$\Delta\le|\alpha|\sigma_0/2$），故有限步预算 $H=\Theta(1/\Delta^2)$。**两种扰动、两个指数**：(a) 权重/平滑扰动（$\sigma_q\mapsto\sigma_q+\delta$）产生平行 drift，$J$-进度 $\Theta(\delta)$、预算 $\Theta(1/\delta)$（8.5c/8.5x）；(b) reward 空间正交扰动产生正交 drift，$J$-进度 $\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$（本定理）。这把 8.5l 的距离控制升级为任意 $|A|$、任意 reward 对上的二分匹配律。

**定理 4.1ai**（prompt 分布上的 minimax 最优加权；`proof/08` 定理 8.5am） 设方向 $v_q$（$\|v_q\|_\pi=1$）、$C=\operatorname{conv}\{v_q\}$，任务权重使目标 $g$ 遍历 $C$；设计为采样分布 $w$、估计量为 $N$ 个样本的均值，则风险 $\mathbb E\|\hat g-g\|_\pi^2=\|m-g\|_\pi^2+(1-\|m\|_\pi^2)/N$，$m=\sum_qw_qv_q$。minimax 设计为

$$
m^\star=\arg\min_{m\in C}\left\{\left(1-\frac1N\right)\|m\|_\pi^2+\max_q\left(1-2\langle m,v_q\rangle_\pi\right)\right\},
$$

（一般池为 SOCP）。两 prompt 时唯一 minimax 均值为 $(v_0+v_1)/2$（等权），风险 $\frac{(1-s)(N+1)}{2N}$，$s=\langle v_0,v_1\rangle_\pi$。**antipodal 池（$C=-C$）上 $m^\star=0$、最坏风险为 $1+1/N$**（各 $g$ 上为 $\|g\|^2+1/N$）：故镜像对的零 drift 加权 $\mu_0=\mu_1=1/2$ 恰是 minimax 最优加权；$s=0$ 时专门化设计的风险在两端点为 $(0,2)$，minimax 设计在两端点各为 $\frac12+\frac1{2N}$，最坏情形好 $\frac{4N}{N+1}$ 倍。

**定理 4.1aj**（共享表示下的 prompt 级分离与交换率；`proof/08` 定理 8.5an） 共享参数策略下，若 prompt $q$ 的冲突度 $\rho_q=\max_{r\ne q}(-\langle v_q,v_r\rangle_\pi)$ 满足 $\mu_q<\rho_q/(1+\rho_q)$，则 $\langle\nabla J_q,m\rangle_\pi<0$：prompt $q$ **必然被损害**（镜像对阈值 $1/2$ 且不可改进）。镜像对上 $\langle\nabla J_0,m\rangle=\sigma_0(\mu_0-\mu_1)$、$\langle\nabla J_1,m\rangle=-c\sigma_0(\mu_0-\mu_1)$，故恰好帮助权重较大者、损害较小者；总进步 $\sigma_0(\mu_0-c\mu_1)(\mu_0-\mu_1)$ 在 $\mu_0>c\mu_1$ 或 $\mu_0<\mu_1$ 时为正、在 $1<\mu_0/\mu_1<c$ 时为负（此时同时损害 prompt 1 并使总目标下降）。当 $\mu_0>c\mu_1$ 时交换率 $=\mu_0/c-\mu_1\le1/c$：每单位总进步至少以 $c$ 倍损害为代价（$\mu_0<\mu_1$ 时对称地损害 prompt 0）。镜像对上不存在“总进步 $>0$ 且无人受害”的配置。

**定理 4.1ak**（clipping 的惰性区与饱和；MDP 归约；`proof/08` 定理 8.5ao） 若比值满足 $\sup|\rho_i-1|\le\epsilon$，则 clipped 与未 clipped 估计量逐点相等，定理 4.1ae 的预算律与常数原样成立；充分条件为 inner epoch 数 $m\le\log(1+\epsilon)/(\eta LB)$。逐样本梯度为零当且仅当有利方向已越界（$\{\hat A>0,\rho>1+\epsilon\}\cup\{\hat A<0,\rho<1-\epsilon\}$），此时 capped 分支与 $\theta$ 无关，故越界样本逐样本、自其越界时刻起不再贡献，batch 内全部样本都越界时 drift 恰为零（陈旧数据可从一开始即如此；零 surrogate 梯度 $\ne$ 零 $\nabla J$）。有限时域 MDP 中若两 prompt 共享初始分布、horizon、折扣与动力学，且逐状态奖励满足 $r_1=-cr_0+\beta$（$\beta$ 常数），则 $\nabla J_1=-c\nabla J_0$、$\sigma_1=c\sigma_0$（$c>0$），全部结论逐字成立（$\sigma_q$ 取 $\|u_q\|_\pi$ 约定，组内回报标准差只是 bandit 实例）$\beta\ne0$ 时 $J_1=-cJ_0+\beta$。

**定理 4.1al**（无偏设计的唯一性分类；`proof/08` 定理 8.5ap） 无偏设计集 $\mathcal{W}(g_*)=\{w\in\Delta_K:\sum_qw_qv_q=g_*\}$ 为凸多面体，它是单点**当且仅当 $g_*$ 的最小面是单纯形**（顶点仿射无关）。$K=2$ 时恒唯一；$K\ge3$ 时一般池上存在无穷多无偏设计。故“IS-GRPO 的 $\sigma$-倾斜采样是唯一无偏修复”只在 $K=2$ 或最小面为单纯形时成立；一般池上无偏性不能选择设计，必须再引入二阶准则（定理 4.1ab 的 MSE 最优或定理 4.1ai 的 minimax）。

**定理 4.1am**（共振：minimax 最优平滑；$\Theta(\delta^{-p})$ 只是小时 $\delta$ 现象；`proof/08` 定理 8.5aq） 平衡镜像对（$\mu_0=\mu_1=1/2$、$\sigma_1=c\sigma_0$）上，令 $D(\delta)=|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|$。对任意连续、严格递减、$\varphi(0)>0$、$\varphi(\infty)=0$ 的核，$D(0^+)=D(\infty)=0$、$D(\delta)>0$（$\delta>0$），故 $\delta\mapsto\|\mathbb E[g](\delta)\|_\pi=\frac12(1-1/G)D(\delta)$ 有正的最大值。对标准核族 $\varphi_q(x)=1/(1+x^q)$（$q=1$ 精确对应加法平滑；$q=2$ 对应核 $w=\sigma/(\sigma^2+\delta^2)$，与 8.5y 的 $(1+x^2)^{-1/2}$ 核不同，后者共振点为 $\delta^\star=\sigma_0c^{1/3}\sqrt{c^{2/3}+1}$），最优平滑是两个 prompt 尺度的**几何平均**

$$
\delta^\star=\sqrt{\sigma_0\sigma_1}=\sigma_0\sqrt c,\qquad
D^\star=\frac{c^q-1}{\left(1+c^{q/2}\right)^2},
$$

共振处的 $J$-进度为 $\frac14(1-1/G)(c-1)\sigma_0D^\star$，预算

$$
H(\delta^\star)\le\frac{4\Delta\,(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\,\sigma_{\min}}
$$

且对**所有** $\delta$ 与所有上述核有 $H(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_{\min}D^\star}$（因 $D\le D^\star$），故 $\inf_{\delta>0}H(\delta)=\frac{4\Delta}{(1-1/G)(c-1)\sigma_{\min}D^\star}$：**上下界在 $\delta$ 上匹配**，而 8.5ai 的 $H=\Theta(\delta^{-p})$ 是固定小时 $\delta$ 的渐近律、不是平滑旋钮的 minimax 下界；$D^\star\to1$（$c\to\infty$），异质性越强共振恢复的 drift 比例越接近 $1$。算法含义：**在方向平衡（未平滑 drift 近零）的异质 prompt 池上**应把 std 平滑设为 $\sqrt{\hat\sigma_0\hat\sigma_1}$，而非越小越好；未平衡池上 $\delta\to0$ 已给出未平滑 drift（量级已非零，没有 $\delta^{-p}$ 慢化需要修复）。

**定理 4.1an**（算法级分离：共振调优 vs 固定小时 $\delta$；`proof/08` 定理 8.5ar） 在定理 4.1am 的平衡镜像对设定下：

(i) 对任意固定 $\delta\le\delta_0$，由 8.5y 的 Taylor 上侧存在 $C_{\rm up}>0$ 使 $D(\delta)\le C_{\rm up}\delta^p$，故 $H_{\rm fix}(\delta)\ge\frac{4\Delta}{(1-1/G)(c-1)\sigma_0C_{\rm up}\delta^p}$（$\sigma_0$ 固定口径；轨迹上变动时用 $\sigma_{\max}$）；默认 $\varepsilon_0=10^{-4}$ 给出 $H_{\rm fix}(\varepsilon_0)\ge\Theta(\varepsilon_0^{-p})$。**$C_{\rm up}$ 是 Taylor 上界系数（一般核/一般 $|A|$），不可与 8.5x/8.5ae 的专门设定（$|A|=2,c=10$、sample std）双侧极限常数 $C_G,C'_G$ 混用。**

(ii) 取共振调优 $\hat\delta=\sqrt{\hat\sigma_0\hat\sigma_1}$，则 $H_{\rm res}\le\frac{4\Delta(1+c^{q/2})^2}{(1-1/G)(c-1)(c^q-1)\sigma_{\min}}$，与 $\varepsilon_0$ 无关。

(iii) 分离比 $\frac{H_{\rm fix}(\varepsilon_0)}{H_{\rm res}}\ge\frac{(c^q-1)\sigma_{\min}}{(1+c^{q/2})^2\sigma_0C_{\rm up}\varepsilon_0^p}=\Theta(\varepsilon_0^{-p})$：**同一实例族上，固定小时 $\delta$ 的算法比共振调优慢 $\Theta(\varepsilon_0^{-p})$ 倍**——这不是把常数改小，而是改变 $\delta$ 的标度律。

(iv) $\hat\sigma_q$ 由当前 batch 的组内奖励直接得到（无需 pilot、不改变采样分布）；一维网格最大化经验 drift 代理 $\|\sum_q\mu_q\varphi(\delta/\hat\sigma_q)\hat v_q\|_\pi$ 即可实现，网格含 $\sqrt{\hat\sigma_0\hat\sigma_1}$ 时与 (ii) 同阶（同批估计误差内；相对误差 $\varrho$ 只要小于与 $c$ 无关的常数即保持 $O(1)$ 预算）。$\hat\delta$ 与同批奖励相关，引入 $O(1/G)$ 量级偏差；镜像对上 drift 方向不变、只改幅度。（k）**per-prompt 改善的可行性判据**（定理 4.1ao）：存在混合使所有 prompt 的进步严格为正 $\iff$ $0\notin\operatorname{conv}\{v_q\}$；min-norm 混合 $\mu^\star$ 给出显式下界 $P_q\ge\sigma_q\delta_{\rm hull}^2$，max-min 最优值由 LP 给出。（l）**宽类不可能性**（定理 4.1ap）：正则单纯形池（$120^\circ$ 三方向等）上，任意混合都损害某个 prompt，均匀混合使 drift 对**任意** $\delta$ 与核精确为零；故“无受害 + 有限预算”的精确判据是 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$/核/$|A|$ 无关。**算法**：每 batch 由各 prompt 的组内奖励 std 取几何平均作为平滑尺度，再按 8.5am 的权重约束（$\mu_q\ge\rho_q/(1+\rho_q)$ 以保护少数方）选择 prompt 混合。（m）**批量共振**：字面版为假（定理 4.1aq；$\gamma$ 的反例即使在冲突平衡池内、权重均匀也成立）；冲突平衡池（零 drift + 两两冲突）上最优 $\delta\in[\sigma_{\min},\sigma_{\max}]$（定理 4.1ar），两尺度时 $D(\delta_{\rm geo})\ge\frac12D^\star$ 且 sharp（定理 4.1as），$K=2$ 回到 8.5aq 的精确最优。

**定理 4.1ao**（per-prompt 改善的可行性判据；min-norm 加权机制；`proof/08` 定理 8.5as） 设方向 $v_q$（$\|v_q\|_\pi=1$）、$C=\operatorname{conv}\{v_q\}$、$\delta_{\rm hull}=\operatorname{dist}_\pi(0,C)$、Gram 矩阵 $M_{qr}=\langle v_q,v_r\rangle_\pi$，per-prompt 进步 $P_q(\mu)=\langle\nabla J_q,\sum_r\mu_rv_r\rangle_\pi=\sigma_q(M\mu)_q$。则：

(i) 若 $0\notin C$，取 $m^\star=\Pi_C(0)$ 的凸表示 $\mu^\star$，则对每个 $q$ 有 $P_q(\mu^\star)\ge\sigma_q\delta_{\rm hull}^2>0$：混合 $\mu^\star$ **严格改善所有 prompt**，总 drift 为 $(1-1/G)\delta_{\rm hull}$；

(ii) 若 $0\in C$，任意 $\mu\in\Delta$ 都至少损害一个 prompt（某个 $P_q(\mu)\le0$）；若 $0\in\operatorname{ri}(C)$，则不存在严格改善所有 prompt 的混合；

(iii) max-min 值 $t^\star=\max_{\mu}\min_qP_q(\mu)/\sigma_q$ 等于 LP $\max t$、$M\mu\ge t\mathbf 1$、$\mathbf 1^T\mu=1$、$\mu\ge0$ 的最优值，且 $t^\star>0\iff0\notin C$。

这是“无受害加权”的**精确 iff**（判据与 MGDA/Pareto 平稳性的 $0\in\operatorname{conv}$ 等价同源，见 `proof/08` 注 8.5as'），并给出 GRPO 侧的 min-norm 加权机制与定量下界（$\mu^\star$ 由投影到凸包的 QP 给出，无需 pilot）；它与 8.5ah（更新级最小范数修复）、8.5am（任务分布 minimax）互补。

**定理 4.1ap**（宽类不可能性下界：正则单纯形池；`proof/08` 定理 8.5at） 若 pool 是正则单纯形顶点 $v_1,\dots,v_K$（两两内积 $-1/(K-1)$、中心在 $0$；$K=3$ 即平面 $120^\circ$ 三方向）、所有 $\sigma_q$ 相同、核 $\varphi\ge0$，则对任意混合 $\mu\in\Delta$ 有 $\min_qP_q(\mu)\le0$；均匀混合使 $\mathbb E[g]=0$ 对**任意** $\delta>0$ 与任意核精确成立，预算无穷。反之若 $0\notin C$，定理 4.1ao 给出所有 prompt 严格改善且总 drift $\ge(1-1/G)\delta_{\rm hull}$、预算 $O(1)$。故“无受害 + 有限预算”的判据恰为 $0\notin\operatorname{conv}\{v_q\}$，与 $\delta$、核、$|A|$ 无关；见证是正则单纯形池（不是 one-hot/mirror 构造）。

**定理 4.1aq**（批量共振的字面版为假；`proof/10` 定理 10.1/10.2） 一般池上，最大化

$$
D(\delta)=\Bigl\|\sum_{i=1}^K\mu_i\,\varphi_q\!\left(\frac{\delta}{\sigma_i}\right)v_i\Bigr\|_\pi
$$

的最优 $\delta$ 不必落在 $[\sigma_{\min},\sigma_{\max}]$，且不存在与池无关的 $\gamma>0$ 使 $D(\delta_{\rm geo})\ge\gamma D^\star$。

- **(L) 的反例**：$K=2$、$v_2=-v_1$、$\mu_1=1-\varepsilon$、$\mu_2=\varepsilon$、$\sigma_1=1$、$\sigma_2=c>1$、$q=1$。当 $\varepsilon<\min\{1/2,1/(1+c)\}$ 时 $D$ 严格递减，$\sup_{\delta>0}D=D(0^+)=1-2\varepsilon$ 位于 $\delta=0\notin[1,c]$。
- **(G) 的反例（即使在冲突平衡池 $\mathcal C$ 内、权重均匀）**：$K=4$、$q=1$、正方形方向 $v_1=(1,0)$、$v_2=(-1,0)$、$v_3=(0,1)$、$v_4=(0,-1)$、$\mu_i=1/4$、$\sigma=(1,1+\eta,M,M(1+\eta))$。则池属于 $\mathcal C$，且

$$
\delta_{\rm geo}=\sqrt M\sqrt{1+\eta},\qquad
D(1)\ge\frac{\eta}{24},\qquad
D(\delta_{\rm geo})\le\frac{\sqrt2}{4}\cdot\frac{\eta}{\sqrt M\sqrt{1+\eta}},
$$

故 $D(\delta_{\rm geo})/D^\star\le\frac{6\sqrt2}{\sqrt M\sqrt{1+\eta}}\to0$（$M\to\infty$）：任何与池无关的 $\gamma$ 都不成立。失效机制是**多尺度**（低尺度对与高尺度对在 $\delta_{\rm geo}$ 处的差分都只有 $O(\eta/\sqrt M)$），而不是池不平衡。

**定理 4.1ar**（冲突平衡池上的位置定理；`proof/10` 定理 10.5） 若池满足方向平衡 $\sum_i\mu_iv_i=0$ 与两两冲突 $\langle v_i,v_j\rangle_\pi\le0$，则对任意 $K$、任意 $\mu_i$、任意 $\sigma_i$、任意核阶 $q>0$，$D$ 的最大值在 $[\sigma_{\min},\sigma_{\max}]$ 内取得；若 $D\not\equiv0$，则每个全局最大化点都在其中。证明：Laplacian 分解

$$
D(\delta)^2=\sum_{i<j}w_{ij}\bigl(z_i(\delta)-z_j(\delta)\bigr)^2,
\qquad
w_{ij}=-\mu_i\mu_j\langle v_i,v_j\rangle_\pi\ge0,
$$

且每个两尺度差分 $\Delta_{ij}=|\varphi_q(\delta/\sigma_i)-\varphi_q(\delta/\sigma_j)|$ 在 $\sqrt{\sigma_i\sigma_j}$ 处单峰，故 $D^2$ 在 $(0,\sigma_{\min}]$ 不减、在 $[\sigma_{\max},\infty)$ 不增。

**定理 4.1as**（两尺度 $\gamma=1/2$，sharp；`proof/10` 定理 10.6） 在冲突平衡池上若 $\sigma_i$ 只取两值 $\sigma_a<\sigma_b$、$c=\sigma_b/\sigma_a>1$、大尺度组总权重 $p\in(0,1)$，则

$$
D(\delta_{\rm geo})\ge\frac12D^\star,
$$

且常数不可改进：取 $K\to\infty$、$p=1/K$、$\log c=\sqrt K$，比值 $\to1/2$。$K=2$、$p=1/2$ 时比值为 $1$，回到 8.5aq 的精确最优；$q=1,c=10$ 时 $\Delta_{\max}=\frac{\sqrt{10}-1}{\sqrt{10}+1}\approx0.52$，$D^\star=C\Delta_{\max}$（$K=2$ 等权时 $C=1/2$）。**边界**：定理 4.1aq 的多尺度反例表明 $1/2$ 保证在 $\mathcal C$ 内也不能推广到多尺度，故“几何平均规则”精确地是两尺度现象；batch 算法的正确用法是由定理 4.1ar 把搜索限制在 $[\sigma_{\min},\sigma_{\max}]$，几何平均作为两尺度池的初始化。与 Adam 的 $\varepsilon$ 不同：这里的 $\delta$ 是跨 prompt 的相对权重尺度（改变配比），而 Adam 的 $\varepsilon$ 是单坐标学习率地板（不改变方向）。

**定理 4.1e**（二次平滑 sample std 的严格双边界；`proof/08` 定理 8.5e） 在定理 4.1d 的平衡镜像对中改用二次平滑 $w=1/\sqrt{s_X^2+\delta^2}$，$0<\delta\le\sigma_{\min}$。令 $s_{\min}(G)=\sqrt{G-1}/G$、$P_{\min}(G)=1-4^{-G}-(3/4)^G$。则对任意 $G\ge2$、$p\in(0,1)$、$c>1$，$|\mathbb E[g]|\le C_{\rm up}(G)\delta^2$；对 $p\in[1/4,3/4]$ 还有
$$
C_{\rm low}(G)\,\delta^2\le\left|\mathbb E[g]\right|\le C_{\rm up}(G)\,\delta^2,
\qquad
C_{\rm up}=\frac{c^2-1}{4c^2s_{\min}},
\quad
C_{\rm low}=\frac{P_{\min}(G)(c^2-1)s_{\min}^2}{4c^2(1/4+\sigma_{\min}^2)^{3/2}},
$$
且连续时间/Euler 小步长（ODE）下（离散步长条件按 $\Theta(\delta^2)$ 缩放）
$$
\frac{8\Delta}{9C_{\rm up}\delta^2}\le H\le\frac{32\Delta}{27C_{\rm low}\delta^2}.
$$
对 $G=8,c=10,\Delta=0.45$：$0.5345/\delta^2\le H\le6.34/\delta^2$（$32\cdot0.45/(27C_{\rm low})=0.5333/C_{\rm low}=6.34$）。这把二次平滑的 sample std 从标度观察升级为严格的 $\Theta(1/\delta^2)$ 定理。

**定理 4.1f**（$K\ge3$ 的反学习障碍；`proof/08` 定理 8.5f） 取 $K=3$、$G=2$、平衡混合、共享策略
$$
\pi=\left(\frac{131}{1000},\frac{752}{1000},\frac{117}{1000}\right),
\qquad
r_0=\left(\frac{87}{1000},\frac{875}{1000},\frac{981}{1000}\right),
$$
镜像 $r_1=A-c r_0$（逐元素仿射反射；常数 $A$ 不影响梯度），加法平滑。则对任意 $c>1$，
$$
\mathbb E[\langle\nabla J,g\rangle]
=\frac{(c-1)^2}{4c}\,C\,\delta+O(\delta^2),
\qquad
C=-\frac{12181977552105391}{388927250000000000}<0.
$$
因此存在 $\delta_0>0$，对所有 $0<\delta<\delta_0$ 算法在期望上**减小** $J$（增大 gap），而不是不前进；更定量地 $\mathbb E[\langle\nabla J,g\rangle]\le-\frac{(c-1)^2|C|}{8c}\delta<0$。**无条件、对所有 $K\ge3$ 镜像对一致成立的正向有限步界不存在**；但条件化版本（$C>0$）见定理 4.1g。$K=2$ 的定理 4.1c/4.1d/4.1e 是 sharp 的。精确有理数证书：$\delta=10^{-2}$ 时 $\mathbb E[\langle\nabla J,g\rangle]=-3209188433359994532417/8167942720000000000000000<0$。

**定理 4.1g**（条件化 $K=3$ 正向前进；`proof/08` 定理 8.5g） 在定理 4.1f 的 $K=3,G=2$ 设定中（$r_0$ 分量两两不同），令
$$
C(\pi,r_0)=\sum_{a\ne b,\,r_a\ne r_b}\pi_a\pi_b\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b}.
$$
若 $C(\pi,r_0)>0$，则存在 $\delta_0>0$，使对所有 $0<\delta<\delta_0$，
$$
\mathbb E[\langle\nabla J,g\rangle]\ge\frac{(c-1)^2C}{8c}\,\delta>0.
$$
因此期望 $J$-progress 在**固定 $\pi$ 处**以 $\Theta(\delta)$ 的速率前进（瞬时速率）。在 logit 连续时间流（或满足小步长条件）下，若 $\kappa(\delta)=(c-1)^2C/(8c)$ 在 $\pi$ 的某邻域内有正下界 $\kappa_0$，则在该邻域内把 $J$ 提高 $\Delta$ 的**局部**预算满足 $H\le\Delta/(\kappa_0\delta)$（`proof/08` 推论 8.5h'）。**这不是全局轨迹预算**：沿轨迹 $C(\pi(\theta))$ 可能下降（$r_0=(0,1,2)$ 时 $C(\pi)$ 随 $\pi$ 靠近边界而趋于 $0$，这是解析可验证的），用初始 $\pi$ 的常数为整条轨迹定界不成立（反例见 `proof/08` 注 8.5h''）。充分条件：若所有 $\pi_a\pi_b>0$、$r_a\ne r_b$ 的有序对都满足 $(r_a-r_b)(\nabla J_{0,a}-\nabla J_{0,b})\ge0$，且至少一对严格，则 $C>0$。例：$\pi$ 均匀、$r_0=(0,1,2)$ 给出 $C=2/9>0$，$c=10$ 时在 $\pi$ 均匀处的瞬时常数为 $2/\delta$（定理 4.1h 改进为 $1/\delta$）。

**定理 4.1h**（$K=3$ 条件化定理的显式有限 $\delta$ 版本；`proof/08` 定理 8.5h） 在定理 4.1g 的设定中，令
$$
q_{ab}=\frac{\nabla J_{0,a}-\nabla J_{0,b}}{r_a-r_b},\quad
C_+=\sum_{q_{ab}>0}\pi_a\pi_b q_{ab},\quad
C_-=\sum_{q_{ab}<0}\pi_a\pi_b(-q_{ab}),
$$
$s_{\min}=\min_{a\ne b}|r_a-r_b|/2$、$A=(c-1)^2/(4c)$，以及
$$
L(\delta)=\frac{c s_{\min}^2}{c s_{\min}^2+(c+1)s_{\min}\delta+\delta^2}\in(0,1).
$$
则对**任意** $\delta>0$，
$$
A\delta\left[C-(1-L(\delta))C_+\right]\le\mathbb E[\langle\nabla J,g\rangle]\le A\delta\left[C+(1-L(\delta))C_-\right].
$$
因此 $C>(1-L(\delta))C_+$ 时正向前进、$C+(1-L(\delta))C_-<0$ 时反学习；若所有 $q_{ab}\ge0$，则 $C_-=0,C_+=C$，且对任意 $\delta>0$，$\mathbb E[\langle\nabla J,g\rangle]\ge A C L(\delta)\delta$。这把定理 4.1g 的“存在 $\delta_0$”升级为所有 $\delta>0$ 的显式界，常数从 $AC/2$ 改进为 $AC$。例：$\pi$ 均匀、$r_0=(0,1,2)$、$c=10$ 时 $AC=0.45$、$L(\delta)=2.5/(2.5+5.5\delta+\delta^2)$，$\pi$ 均匀处的瞬时常数为 $1/(L(\delta)\delta)$（$\delta\to0$ 为 $1/\delta$，$\delta\le0.1$ 时为 $1.23/\delta$）；这只是局部常数（`proof/08` 推论 8.5h'），全局轨迹预算需一致正下界，本文不声称（`proof/08` 注 8.5h''）。反例的显式区间：$c=10$ 时 $0<\delta\le0.0326$，$c=2$ 时 $0<\delta\le0.0221$。

**定理 4.1i**（$K\ge3$ 的尖锐安全相图；`proof/08` 定理 8.5i） 在定理 4.1f 的镜像对设定中（任意 $K\ge3$、$G=2$、平衡混合、加法平滑）：

(i) 若 $\pi$ 均匀，则对任意分量两两不同的 $r_0$，
$$
C=\frac{K-1}{K^2}>0,
$$
故小 $\delta$ 下 $\mathbb E[\langle\nabla J,g\rangle]>0$。

(ii) 若 $\pi$ 是任意非均匀 interior 策略（$\pi_a>0$），则存在 $r_0$ 使 $C<0$，故小 $\delta$ 下反学习。显式构造：选 $c$ 使剩余指标中有两个不同的 $\pi$ 值（因 $\pi$ 非均匀且 $K\ge3$ 存在；例 $\pi=(1/2,1/4,1/4)$ 取 $c=1$，不能取 $c=0$），取 $r_i=\pi_i+\epsilon_i$（$i\ne c$，$\epsilon_i$ 互异且充分小）、$r_c=t$，则
$$
D_c\to\sum_{\substack{i\ne j\\i,j\ne c\\ \pi_i\ne\pi_j}}\pi_i\pi_j>0,\qquad
C(t)=-\pi_c t\,D_c+O(1),
$$
$t\to+\infty$ 给出 $C<0$（取 $\epsilon_i$ 充分小使 $D_c>0$）。

因此，在 interior 策略中，**均匀策略是唯一对所有 reward 都保证正向前进的策略**；每个非均匀策略都存在一个导致反学习的 mirror pair。这把定理 4.1f 的单个有理数反例升级为“反学习对每个非均匀 interior 策略都存在”的普遍现象。**注意**：对 $K>2$，负仿射族 $r_1=\alpha r_0+\beta$ 是余维 $K-2$ 的子流形，**不是开集**；开性只对 $C<0$ 的参数集成立（`proof/08` 注 8.5i''）。近似镜像对的相对 drift 为 $O(\epsilon)$（`proof/08` 注 8.5j）。

**定理 4.1j**（定量 fragility：到负仿射轨道的距离控制 drift；`proof/08` 定理 8.5l） 两 prompt、平衡混合、population std。令 $u_q=\Pi r_q$（$\Pi=\operatorname{diag}(\pi)-\pi\pi^T$）、$\sigma_q=\|u_q\|_\pi$。对任意 $r_1$，分解 $u_1=\alpha u_0+v$（$v\perp u_0$），则
$$
\mathbb E[g]=(1-1/G)\frac12\left(\frac{u_0}{\sigma_0}+\frac{\alpha u_0+v}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}}\right),
$$
其正交于 $u_0$ 的分量满足
$$
\|\mathbb E[g]_\perp\|=(1-1/G)\frac12\frac{\|v\|_\pi}{\sqrt{\alpha^2\sigma_0^2+\|v\|_\pi^2}},
$$
故 drift 的范数由**到负仿射轨道的正交距离** $\|v\|_\pi$ 精确控制：小 $\|v\|_\pi$ 且 $\alpha<0$ 时为
$$
\|\mathbb E[g]\|=\frac{1-1/G}{2|\alpha|\sigma_0}\|v\|_\pi\,(1+O(\|v\|_\pi^2)),
$$
平行分量是 $O(\|v\|_\pi^2)$；$\alpha>0$ 时平行分量是 $O(1)$，距离控制不成立。这把注 8.5j 的 $O(\epsilon)$ 连续性升级为以 $\|v\|_\pi$ 为参数的定量上下界。

**推论 4.1k**（定理 3.2 的多 prompt 实例：收敛到缺陷邻域；`proof/08` 推论 8.5m） 对一般 prompt 分布、与群组无关的 per-prompt 权重，drift $=\nabla J+\mathcal{B}$，其中
$$
\mathcal{B}(\theta)=\mathbb E_q[\kappa_q(\theta)\nabla J_q(\theta)]-\nabla J(\theta)+\mathbb E_q[b_q(\theta)].
$$
若 $\|\mathcal{B}\|_\infty=B<\infty$，则
$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
\le\frac{4(J_{\max}-J(\theta_0))}{N\eta}+4B^2+6L\eta(B^2+\sigma^2),
$$
故 $N^{-1}\sum\mathbb E\|\nabla J\|^2=O(1/\sqrt N+B^2)$：算法收敛到 $\|\nabla J\|=O(B)$ 的邻域，**不是** $\nabla J=0$。镜像对使 $\mathcal{B}=-\nabla J$、$B=\|\nabla J\|_\infty$，邻域不能去掉；非镜像对的 $B$ 可更小（近似负仿射对的 $\mathcal{B}=O(\|v\|_\pi)$）。**注 4.1k'（缺陷地板的下界）** 平衡镜像对在该点使 $B=\|\nabla J\|_\infty$，故 $\sup_\theta B\ge\|\nabla J\|_\infty$，$B^2$ 项不能在全问题类上删除；这只是点态下界，不是精确 minimax 值。

**定理 4.1l**（尺度偏差的齐次性下界；`proof/08` 定理 8.5n） 单 prompt、两 action、尺度等变 per-prompt 权重 $w$。期望 drift 为 $(1-1/G)w(\sigma)\nabla J$，相对 drift 比 $\kappa(\sigma)=(1-1/G)w(\sigma)$ 满足
$$
\kappa(\alpha\sigma)=\frac{\kappa(\sigma)}{\alpha}.
$$
因此对任意 $w\not\equiv0$，
$$
\sup_{\sigma>0}|\kappa(\sigma)-1|=\infty:
$$
不存在在全 reward scale 上一致无偏的尺度等变 per-prompt 归一化；最坏情形相对偏差无界。population std 的 drift 是 $(1-1/G)\nabla J/\sigma$，不是 $\nabla J$。

**定理 4.1m**（多 prompt 预算的 $M$-scaling；构造族内；`proof/08` 定理 8.5o） 在 8.5c 的两 action 镜像对、$c=10$、加法平滑下，取 $M$ 个 prompt、均匀混合 $1/M$：前两个为镜像对，其余 $M-2$ 个 reward 为常数。则
$$
|\Delta\mathrm{gap}|\le\frac{2}{M}\cdot0.50625\,\eta\delta,
\qquad
H\ge\frac{M\Delta}{1.0125\,\delta}.
$$
对 $\Delta=0.45$，$H\ge0.444M/\delta$；8.5c 的上界给出 $H\le1.831M/\delta$（$G=8$）。因此 worst-case budget 为 $\Theta(M/\delta)$，随 prompt 数线性增长，这是两 action、该构造族内的 $M$-scaling；上下界同阶（差约 $4.1\times$），不是问题类 minimax。

**定理 4.1n**（hybrid normalization：任意 $\lambda<1$ 消除镜像抵消；`proof/08` 定理 8.5p） 取
$$
w_q=\frac{\lambda}{\hat\sigma_q}+\frac{1-\lambda}{s_{\rm glob}},\qquad \lambda\in[0,1].
$$
则
$$
\mathbb E[g]=(1-1/G)\left[\lambda\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right]+(1-\lambda)\frac{\nabla J}{s_{\rm glob}}\right].
$$
平衡镜像对使第一项为零，故
$$
\mathbb E[g]=(1-\lambda)(1-1/G)\frac{\nabla J}{s_{\rm glob}}:
$$
**任意 $\lambda<1$ 都消除精确抵消**，gap 下降速率正比于 $(1-\lambda)$。有限样本 drift $=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$，其中
$$
\kappa_\lambda=\frac{(1-\lambda)(1-1/G)}{s_{\rm glob}},\qquad
\mathcal{B}_\lambda=\lambda(1-1/G)\,\mathbb E_q\left[\frac{\nabla J_q}{\hat\sigma_q}\right].
$$
对非镜像对，偏差地板 $\|\mathcal{B}_\lambda\|=\lambda(1-1/G)\|\mathbb E_q[\nabla J_q/\hat\sigma_q]\|$ 随 $\lambda$ 增大；对镜像对 $\mathcal{B}_\lambda=0$，但 $\kappa_\lambda$ 随 $\lambda$ 减小，$\lambda\to1$ 时 $\kappa_\lambda\to0$、界仍退化（抵消）。$\lambda\to0$ 时偏差地板消失但方差为 global-std 的方差。这给出一个可调的 bias-variance tradeoff。分解恒等式 $\mathbb E[g]=\kappa_\lambda\nabla J+\mathcal{B}_\lambda$ 由构造直接成立。

**定理 4.1o**（leave-one-out 无偏归一化；`proof/08` 定理 8.5q） 固定 prompt、$G\ge2$、奖励有界、$w$ 是尺度等变权重。令
$$
g^{\rm LOO}=\frac1G\sum_{i=1}^G (R_i-\bar R_{-i})\,w(s_{-i})\,S_i,
$$
其中 $\bar R_{-i},s_{-i}$ 是去掉第 $i$ 个样本后的均值与 std。则
$$
\mathbb E[g^{\rm LOO}\mid q]=\kappa\,\nabla J_q,\qquad \kappa=\mathbb E[w(s_{-1})].
$$
若 $\kappa$ 已知（或用独立 pilot 估计 $\hat\kappa$），则 $g^{\rm LOO}/\kappa$ 是 $\nabla J_q$ 的无偏估计（pilot 误差另计）；方差为 $O(1/G)$。**scope**：LOO 去掉的是自归一化偏差（$\kappa\ne1$），不是跨 prompt 的镜像抵消——LOO 权重仍是逐 prompt 尺度等变，镜像对的 pooled drift 仍为零；LOO 与 global-std/hybrid 互补。

**定理 4.1p**（实际轨迹上的收紧常数；`proof/08` 定理 8.5r） 在定理 4.1d/推论 4.1c 的设定中，drift 为负，轨迹从 $p=0.5$ 单调降到 $0.4$，故 $p\in[0.4,0.5]$，$p(1-p)\ge0.24$（原证明用的是保守的 $3/16=0.1875$）。于是：

- **sample std 加法平滑**：$H\le\frac{1.956}{(1-1/G)\delta}$，比定理 4.1d 的 $3.204/((1-1/G)\delta)$ 紧 $1.638\times$；
- **population 加法平滑**：$H\le\frac{1.917}{(1-1/G)\delta}$，比推论 4.1c 的 $3.012/((1-1/G)\delta)$ 紧 $1.571\times$。

下界 $0.889/\delta$（sample std）与 $0.769/((1-1/G)\delta)$（population）不变。在固定 $G$ 下比较窗口：$G=8$ 时 sample std 从 $[0.889,3.662]$ 收窄到 $[0.889,2.236]$，population 从 $[0.879,3.442]$ 收窄到 $[0.879,2.191]$（sample std 的下界不含 $(1-1/G)$，上界含之，不能把 $3.204$ 直接换成 $1.956$ 当窗口）。上面的上界是 ODE/连续时间版本；对离散 Euler，沿用 8.5c''/8.10c 的步长条件并把过冲 $0.225$ 加上，得到 sample std 的离散上界 $2.933/((1-1/G)\delta)$（原 $4.806$）与 population 的 $2.875/((1-1/G)\delta)$（原 $4.517$）。

**定理 4.1q**（不平衡混合逃逸 $1/\delta$ 慢化；`proof/08` 定理 8.5t/8.5t'） 在定理 4.1d 的镜像对、加法平滑、耦合样本 std 下，若 $\mu_1>\mu_0$（难 prompt 过采样），令 $A=\mu_1-\mu_0>0$、$s_{\min}=\sqrt{G-1}/G$、$P_{\min}(G)=1-4^{-G}-(3/4)^G$，并定义
$$
\delta_0(A)=\frac{A\,s_{\min}}{2\max(\mu_0,\mu_1/c)}.
$$
则对任意 $0<\delta\le\delta_0(A)$：

- **加法平滑**：$|\mathbb E[g]|\ge\frac{A}{2}P_{\min}(G)s_{\min}$，$H\le\frac{64\Delta}{27AP_{\min}(G)s_{\min}}=O(1)$；
- **二次平滑**（`proof/08` 定理 8.5t'）：$|\mathbb E[g]|\ge\frac{3A}{4}P_{\min}(G)s_{\min}$，$H\le\frac{128\Delta}{81AP_{\min}(G)s_{\min}}=O(1)$。

两者都**与 $\delta$ 无关**。因此在 $\mu_1>\mu_0$ 侧，$\Omega(1/\delta)$（或 $\Omega(1/\delta^2)$）下界不能推广到不平衡混合；$\mu_0>\mu_1$ 侧 drift 反号，不在本定理范围。

**定理 4.1r**（$|A|=2$ 的精确权重不平衡律；任意 $K$；`proof/08` 定理 8.5u） 两个动作、共享策略 $\pi$、任意混合权重 $\mu_q>0$（平衡与否不限）、未平滑的 population/oracle std $w_q=1/\sigma_q$（$\sigma_q=\mathrm{sd}_\pi(r_q)$）时，
$$
\mathbb E[g]=\left(1-\frac1G\right)\sqrt{\pi_0\pi_1}\,(W_+-W_-)\,(1,-1),\qquad
W_\pm=\sum_{q:\,\pm(r_q(a_0)-r_q(a_1))>0}\mu_q .
$$
因此零 drift 的精确条件是符号权重平衡 $W_+=W_-$（权重单纯形里的一个超平面，与 $K$、reward 大小、策略无关）；在该超平面上 $\mathbb E[g]\equiv0$（期望不前进）；若 $\alpha=|W_+-W_-|>0$，则 logit 预算为 $H=\frac{1}{2(1-1/G)\alpha}\int d\theta/\sqrt{\pi_0(\theta)\pi_1(\theta)}$（方差 std）；对 $\pi$-范数归一化 $w_q=1/\|u_q\|_\pi$ 则精确为 $H=\Delta\theta/(2(1-1/G)\alpha)$，无不等式损失。零 drift 集在两种归一化下相同。独立 pilot std 不满足该精确律（$\mathbb E[1/\hat\sigma_q]=c_q/\sigma_q$，$c_q$ 随 $q$ 变，零条件变为 $\sum_+\mu_qc_q=\sum_-\mu_qc_q$），但平衡镜像对的定性抵消（8.5k）仍成立。**平衡混合不是正确的不变量**：对 $K\ge3$ 它既不充分也不必要（$\mu=(1/2,1/4,1/4)$ 配符号 $(+,-,-)$ 是不平衡混合但零 drift；$\mu=(1/3,1/3,1/3)$ 配 $(+,+,-)$ 是平衡混合但非零 drift）。对 $|A|\ge3$，drift 的 margin 下界 $\|\mathbb E[g]\|\ge(1-1/G)\operatorname{dist}(0,\operatorname{conv}\{F_q\})$ 见 `proof/08` 注 8.5u'。

**推论 4.1r'**（零 drift 分布与真/伪稳定点；`proof/08` 定理 8.5w） 对 $|A|=2$、无并列 reward、含两种 ordering 的 pool，任意 per-prompt 正权重 $w_q>0$（population/oracle/pilot std、sample std 及其任意平滑、global std、hybrid）都有：存在 $\mu_q>0$、$\sum\mu_q=1$ 使 $\mathbb E[g]=0$ **精确成立**。$K=2$ 时显式 $\mu=(\psi_1,\psi_0)/(\psi_0+\psi_1)$（$\psi_q$ 为单 prompt 的 drift 幅度），该点
$$
\nabla J=\sqrt{\pi_0\pi_1}\,\frac{\sigma_0\sigma_1(w_1-w_0)}{\sigma_0w_0+\sigma_1w_1}(1,-1).
$$
因此：**global std**（$w_q\equiv w$）的 drift 恒为 $(1-1/G)w\nabla J$，零 drift 恰是 $\nabla J=0$（**真**稳定点）；**per-prompt std**（$w_q=1/\sigma_q$，$\sigma_0\ne\sigma_1$）的零 drift 是**伪**稳定点（$\nabla J\ne0$）。平滑只让零 drift 的 $\mu$ 随 $\delta$ 移动，不消除零 drift；hybrid/重加权只消除平衡镜像对这个特例，不消除伪稳定点。所以 per-prompt 归一化的危险不是“存在零 drift”，而是零 drift 落在 $\nabla J\ne0$ 处；只有与 prompt 无关的有效权重才把两者绑定。

**定理 4.1s**（随机轨迹的高概率预算；`proof/08` 定理 8.5v/推论 8.5v'） 随机算法每步独立采样群组，步长 $\eta\le\delta/(500\log(3/\beta))$，$G=2$。则在总步长预算
$$
H_\beta\le\frac{12}{\delta}
$$
内，以概率 $\ge1-\beta$ 有 $\mathrm{gap}\le1.8$（即 $p\le0.4$）；对应步数 $N_\beta\le6000\log(3/\beta)/\delta^2$。也就是说，随机噪声只让总预算多出一个 $\log(1/\beta)$ 因子，$H=\Theta(1/\delta)$ 的率在高概率意义下保持；代价是步长必须小到 $\Theta(\delta/\log(1/\beta))$、步数达到 $\Theta(\log(1/\beta)/\delta^2)$。一般 $G$ 的停时版本为 $N_\beta=O(\sqrt{G-1}\log(1/\beta)/((1-1/G)\delta^2))$；把上穿也吸收进 $\sigma$ 版本需再缩小步长 $O((G-1)^{3/2})$ 倍。

**注 4.1a（与简写 $D$ 的换算）** 若采用不含 $\mu$ 的简写 $D_{\rm sh}=w_0\sigma_0-w_1\sigma_1=2D$，则定理 4.1 的界等价地写成 $|\Delta\mathrm{gap}|\le(9/32)\eta(1-1/G)|D_{\rm sh}|$、$H\ge64\Delta/(9(1-1/G)|D_{\rm sh}|)$。两种写法只是 $D$ 的定义不同，物理结论一致；本文统一用含 $\mu$ 的 $D$。

**推论 4.2**（两种平滑的显式下界） 在平衡混合、$c>1$、$\delta\le\sigma_0$、$p\in[1/4,3/4]$（即 $\sigma_0\in[\sigma_{\min},1/2]$，$\sigma_{\min}=\sqrt3/4\approx0.433$）下。注意 $H\ge16\Delta/(9|D|)$ 需要 $|D|$ 的**上界**（$|D|$ 越大，所需预算越小）：

1. **加法平滑** $w_q=1/(\sigma_q+\delta)$（TRL 默认 `std+eps`）：
   $$
   |D|\le\frac{\delta(c-1)}{2c\,\sigma_{\min}}.
   $$
   对 $c=10$，$|D|\le1.04\,\delta$，故 $H_N\ge16\Delta/(9|D|)\ge1.71\,\Delta/\delta=\Omega(1/\delta)$。
2. **二次平滑** $w_q=1/\sqrt{\sigma_q^2+\delta^2}$：
   $$
   |D|\le\frac{(c-1)\sigma_0\delta^2}{2\sigma_{\min}^3}\le\frac{(c-1)\delta^2}{4\sigma_{\min}^3}.
   $$
   对 $c=10$，$|D|\le27.7\,\delta^2$，故 $H_N\ge16\Delta/(9|D|)\ge0.064\,\Delta/\delta^2=\Omega(1/\delta^2)$。
3. **一般平滑**：若 $|D_\delta|\le C\delta^k$，则 $H_N\ge16\Delta/(9C\delta^k)=\Omega(\delta^{-k})$。

**证明**：第 1 款：$(\sigma_0+\delta)(c\sigma_0+\delta)\ge c\sigma_0^2$，故 $|D|\le\delta(c-1)/(2c\sigma_0)\le\delta(c-1)/(2c\sigma_{\min})$。第 2 款：$h(\sigma)=\sigma/\sqrt{\sigma^2+\delta^2}$ 满足 $h'(\sigma)=\delta^2/(\sigma^2+\delta^2)^{3/2}\le\delta^2/\sigma_{\min}^3$，故 $|h(\sigma_0)-h(c\sigma_0)|\le(c-1)\sigma_0\,\delta^2/\sigma_{\min}^3$；又 $|D|=\frac12|h(\sigma_0)-h(c\sigma_0)|$，故 $|D|\le\frac12(c-1)\sigma_0\delta^2/\sigma_{\min}^3\le\frac14(c-1)\delta^2/\sigma_{\min}^3$。$\square$

> **方向说明**：旧稿曾用 $|D|$ 的**下界**去推 $H\ge c/\delta$，这是反的：$H\ge16\Delta/(9|D|)$ 中 $|D|$ 在分母，$|D|$ 的下界只会给出更**弱**的 $H$ 下界。上面的推论改用 $|D|$ 的**上界**，才是正确的显式预算下界。定性标度 $\Theta(\delta)$/$\Theta(\delta^2)$ 不受影响。

**注 4.3（与“$\delta\to0$ 精确卡死”的关系）** 定理 4.1 是**有限步**陈述：它不声称算法永不移动（$\delta>0$ 时 drift 非零），而是给出任何步长序列的**总预算下界**。$\delta\to0$ 时下界发散，恢复推论 3.8 的零进展。对加法平滑，步数下界是 $H=\Omega(1/\delta)$；对二次平滑是 $H=\Omega(1/\delta^2)$。TRL 的 `std+eps` 属于前者，故实际中 $\delta=10^{-4}$ 的平滑给出 $\Theta(10^{-4})$ 的 drift，而不是 $\Theta(10^{-8})$。

### 4.2 随机版本

**定理 4.4**（stochastic finite-step lower bound） 在定理 4.1 的设定下，使用实际随机估计量（两个 context 的群组独立）。设存在常数 $C_D$ 使
$$
\left|\mathbb E[g\mid\theta]\right|\le C_D\,|D(\theta)|
\quad\text{且}\quad
|g|\le G_{\max}.
$$
（对与群组无关的权重，$C_D=1/2$。对**样本 std**，对每个固定 $\delta$，$|\mathbb E[g]|/|D|$ 在 $p\in[1/4,3/4]$ 上连续且 $|D|>0$，故 $C_D(\delta)$ 存在；但要得到 $H=\Omega(1/\delta^2)$，需要 $\delta$-**一致**的 $C_D$。$C_D(\delta)$ 按定义存在；本节把它作为参数保留在定理陈述中，不对其 $\delta$-一致上界作数值断言。）若对轨迹上的每步满足 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$（$\varepsilon>0$），则对任意 $N$，
$$
\mathbb E[\mathrm{gap}(p_N)]
\ge\mathrm{gap}(p_0)-4.5\left(\frac{C_D}{4}+\frac{\varepsilon}{8}\right)\sum_{n=0}^{N-1}|D(p_n)|\eta_n.
$$
若记 $\overline{|D|}_N=\max_{n<N}|D(p_n)|$，则同样有 $H_N=\Omega(1/\overline{|D|}_N)$。**$27/32$ 只是独立权重情形（$C_D=1/2$、$\varepsilon=1/2$）的显式常数**；对**加法平滑的样本 std**，定理 4.1d 已给出不依赖 $C_D$ 的双边界；对**二次平滑的样本 std**，**population/Euler 版本**已由定理 4.1e 严格覆盖；随机版本（定理 4.4）保留一般 $C_D$：取 $\varepsilon=1/2$ 得系数 $4.5(C_D/4+1/16)$，对 $C_D=1/2$ 即 $27/32$。对二次平滑的样本 std，$C_D$ 不能取 $1/2$；本节保留一般 $C_D$ 的常数形式，不代入数值。

**证明**：对 $\mathrm{gap}(p(\theta))=4.5p(\theta)$ 做二阶 Taylor 展开：
$$
\mathrm{gap}(\theta_{n+1})=\mathrm{gap}(\theta_n)+4.5p'(\theta_n)\eta_ng_n+\frac12\cdot4.5\,p''(\xi_n)\eta_n^2g_n^2.
$$
取条件期望，$|p'|\le1/4$，$|p''|\le1/4$，$|g_n|\le G_{\max}$，故
$$
\mathbb E[\mathrm{gap}_{n+1}\mid\mathcal F_n]
\ge\mathrm{gap}_n-\frac{9C_D}{8}|D(p_n)|\eta_n-\frac{9}{16}G_{\max}^2\eta_n^2.
$$
在 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$ 下，$\eta_n^2G_{\max}^2\le\varepsilon|D(p_n)|\eta_n$，求和即得。$\square$

**注 4.5（步长条件的含义）** 条件 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2$ 是说步长不能大到让二阶噪声项压过一阶 drift。**对固定 $G$**，样本 std 的组内标准差满足 $s\ge s_{\min}=\sqrt{G-1}/G>0$，故两种平滑的估计量都有 $|g|\le G_{\max}=O(1)$；条件为 $\eta_n\le\varepsilon|D(p_n)|/G_{\max}^2=\Theta(|D(p_n)|)$，即**加法 $\Theta(\delta)$、二次 $\Theta(\delta^2)$**。二次平滑的条件更严格（$\eta$ 需随 $\delta^2$ 缩小），但定理仍成立。若用允许 $s\to0$ 的逐组最坏值会得到 $O(1/\delta)$ 的松界，本文不用那个口径。

## 5. global-std GRPO：有限步修复

### 5.1 算法

选一个与当前群组独立的全局尺度 $s_{\rm glob}>0$（固定常数，或用上一轮/独立 pilot 估计的全局 reward std），把 advantage 改为

$$
\hat A^{\rm glob}_{q,i}=\frac{R_{q,i}-\bar R_q}{s_{\rm glob}},\qquad
g^{\rm glob}_q=\frac1G\sum_i\hat A^{\rm glob}_{q,i}S_{q,i},\qquad
g^{\rm glob}=\sum_q\mu_qg^{\rm glob}_q.
$$

### 5.2 定理

**定理 5.1**（精确 drift） 若 $s_{\rm glob}$ 与当前群组独立（固定常数，或只依赖历史的可预测运行估计），则条件在 $s_{\rm glob}$ 上
$$
\mathbb E[g^{\rm glob}\mid\theta,s_{\rm glob}]=\left(1-\frac1G\right)\frac1{s_{\rm glob}}\nabla J(\theta).
$$
若 $s_{\rm glob}$ 是随机但独立的，再对 $s_{\rm glob}$ 取期望得 $(1-1/G)\mathbb E[1/s_{\rm glob}]\nabla J$。在缺陷律的语言中，$w_0=w_1=1/s_{\rm glob}$，故 $D=B/s_{\rm glob}$，$\kappa=(1-1/G)/s_{\rm glob}$，永不抵消。

**证明**：由定理 2.1 的 group-mean 恒等式（其分解 $R_i-\bar R=(1-1/G)(R_i-\bar R_{-i})$ 来自定理 2.3）取常数权重 $w=1/s_{\rm glob}$，并用引理 2.2 对 $R_i-\bar R_{-i}$ 用 baseline；得每个 q 的 drift $(1-1/G)(1/s_{\rm glob})\nabla J_q$，对 q 平均即得。$\square$

**定理 5.2**（有限步界） 在 (A1)–(A7)、$G\ge3$、$s_{\rm glob}\ge s_{\min}>0$ 下，令 $\kappa=(1-1/G)/s_{\rm glob}$，$\sigma^2$ 为噪声的条件二阶矩界。对常数步长 $\eta\le1/(3L\kappa)$，
$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
\le\frac{4(J_{\max}-J(\theta_0))}{N\eta\kappa}
+\frac{6L\eta\sigma^2}{\kappa}.
$$
取 $\eta=1/\sqrt N$，得 $O(1/\sqrt N)$；**没有 $B^2=O(1/G^2)$ 的平方偏差地板（$B=O(1/G)$ 是偏差）**。若 $s_{\rm glob}$ 是随机的，上式应理解为**条件在 $s_{\rm glob}$ 上**的界；无条件版本把 $\kappa$ 换成 $\kappa_{\min}=(1-1/G)/s_{\max}$、$\kappa_{\max}=(1-1/G)/s_{\min}$（或对 $s_{\rm glob}$ 取期望）。

**证明**：由定理 5.1，drift 为 $\kappa\nabla J$、$b=0$；套用定理 3.2（$B=0$）。若 $s_{\rm glob}$ 是运行估计，假设它落在 $[s_{\min},s_{\max}]$，把 $\kappa$ 的上下界代入即可。$\square$

**推论 5.3**（分离） 在定理 3.5 的两 context 例子中：

- 标准 per-prompt std（$\delta=0$）：$\mathbb E[g]=0$，故 $\mathbb E[\theta_N]=\theta_0$；单条路径仍有零均值波动，但无系统性降低 gap 的方向；
- 平滑 per-prompt std：$|D|=\Theta(\delta)$ 或 $\Theta(\delta^2)$，故 $H=\Omega(1/\delta)$ 或 $\Omega(1/\delta^2)$；
- global-std：$D=B/s_{\rm glob}=\Theta(1)$，drift 为 $-(1-1/G)4.5/(s_{\rm glob})\cdot p(1-p)$，有限步界 $O(1/\sqrt N)$，与 $\delta$ 无关。

### 5.3 全局尺度的估计误差

若 $s_{\rm glob}$ 由独立 pilot 估计为 $\hat s$，相对误差 $|\hat s/s_{\rm glob}-1|\le\delta_s$，则条件在 $\hat s$ 上 drift 为 $\hat\kappa\nabla J$，$\hat\kappa=(1-1/G)/\hat s$，且 $\hat\kappa/\kappa\in[1/(1+\delta_s),1/(1-\delta_s)]$。因此有限步界仍为 $O(1/\sqrt N)$，只是常数按 $\kappa_{\min}=(1-1/G)/(s_{\rm glob}(1+\delta_s))$ 放大 $1+\delta_s$（用更保守的 $1/(1-\delta_s)$ 也可）；**没有加性 $\delta_s^2$ 项**（乘性尺度误差只改变步长，不改变方向/稳定点）。若 pilot 大小为 $M$，在二阶矩有界下 $\delta_s=O(1/\sqrt M)$，常数放大 $1+O(1/\sqrt M)$。证明见 `08-multi-prompt.md` §8.5。

### 5.4 实现要点

- 定理 5.1 要求 $s_{\rm glob}$ 与当前群组独立：用固定常数、上一轮的运行估计、或独立 pilot。**用当前 batch 的 std** 不满足定理（会重新引入自归一化偏差），但它一般不满足定理的独立性条件、也不在本文的严格保证范围内。
- 全局尺度只改变步长，不改变方向；若 $s_{\rm glob}$ 用运行估计，它保留一个标量方差归一化；若用固定常数，则退化为 unstandardized（Dr. GRPO 的极端情形），但仍有相同的有限步界。两种都去掉了 per-prompt 难度重加权。
- 代价/收益：方差常数取决于 $s_{\rm glob}$，可能比 per-prompt std 大或小；独立验证（`paths/path-G.md`）显示选 $s_{\rm glob}\approx\mathbb E[\sigma]$ 时方差可低于 per-prompt std（约 $0.61\times$）。$s_{\rm glob}$ 的选择控制 bias-variance 权衡。
- **与 2601.23135 实验的关系（重要披露）**：该文的 1.5B 实验显示 **per-prompt normalization 优于 global normalization**。这与本文不矛盾：本文的 global-std 是**平衡镜像对 worst-case** 的精确修复，不是平均基准上的更优算法。真实 prompt 分布不是平衡镜像对，per-prompt 的 difficulty reweighting 可能带来平均收益；本文只声称它在平衡镜像对上会精确抵消，**不声称 global-std 在所有分布上更好**，也不声称 per-prompt std 在实践中总是更差。

## 6. 数值/实验材料（已移出交付正文）

本报告的论证是**纯解析**的：全部定理与证明见 §1–§5、§7–§10 与 `proof/`，不依赖任何数值验证或实证实验。原 §6 的精确枚举、随机模拟、Euler 数值检验、MLP 学习实验与 Qwen3-0.6B 实验已移至 `experiments/HISTORICAL-VERIFICATION.md`（历史材料，不属于本报告论证的一部分）。

## 7. 全局最优性的边界（支撑结果）

### 7.1 Bandit / contextual bandit

对**固定单 prompt 的未标准化/leave-one-out**，或 **global-std/unstandardized batch**，drift 是正标量乘 $\nabla J$；**固定单 prompt 的标准 full-group std** 则有 $b\ne0$，drift 是 $\kappa\nabla J+b$，不是纯标量乘梯度。在 tabular softmax 下，有限稳定点全局（定理 5.2 of `05-global.md`），但 unregularized 最优可能在边界（无有限稳定点），所以算法全局性用 population softmax PG 归约（Mei et al. 2020）或 KL 正则化的内点分析。标准 per-prompt std 的 batch 版本不能用这些结论（推论 3.8）。不过，单 prompt 的 per-prompt std 仍满足 $G=\kappa\nabla J$（$\kappa>0$），ODE 是 $\nabla J$ 梯度流的时间重参数化，$V=J^*-J$ 是 Lyapunov 函数；非保守性（定理 3.9）只是说 $G$ 不是另一个 $\Phi$ 的欧氏梯度，**不构成动力学障碍**。

### 7.2 Tied/parameter-shared stationary softmax

$H=2$ 反例：一个物理状态、两个动作、同一个 $p$ 两步复用、非加性终端 payoff，$J(p)=3-4p(1-p)$，$p=1/2$ 稳定但 $J=2<3=J^*$。限定：这不是标准 tabular MDP（独立参数/加性 reward）的反例；Mei et al. (2020, Theorem 4) 不受影响。它说明 LLM 式参数共享下不能仅靠 stationarity 推出全局。

### 7.3 Gradient dominance / time-dependent policy

若 $J$ 在轨迹上满足 $\|\nabla J\|\ge\mu(J^*-J)$，则 $B=0$ 时 $J\to J^*$ a.s.；$B=C/G$ 时 gap $O(1/G)$（固定单 prompt/global-std）。Time-dependent policy 可恢复稳定点全局性；LLM 不符合。详见 `05-global.md`。

## 8. Clipping、K>1、长度与 KL（支撑结果）

- **K=1**：$\rho=1$，clipping 不激活；per-prompt 分解精确。
- **K>1（固定 q 或 global-std）**：在信任域内（$\eta_n\to0$ 下渐近自动），pathwise 内层展开给出有效步长 $K\eta_n$、时变偏差 $B+C_gK\eta_n\to B$；liminf 用推论 3.7（time-varying bias），有限时间界用定理 3.2。K>1 的 vanishing-bias 极限集不声称。标准 per-prompt std 的 batch 版本不适用（见 §3）。
- **Clipping 激活**：信任域外算法优化冻结 surrogate，可能停在伪稳定点；该 regime 本文不证明收敛到 $J$ 的稳定点（TIC/GMC 给带 bias 的有限时间界）。
- **长度归一化**：$J=\mathbb E[Rw]$，$w=1/|o|$ 改变目标；不破坏 score identity。无加权 $J=\mathbb E[R]$ 需 $w=1$。
- **KL**：完整 drift 为 $\kappa\nabla J-\beta\nabla KL+b$，不是 $\kappa\nabla(J-\beta KL)$；未标准化/常数 $\kappa$ 时可解释为 $J-(\beta/\kappa)KL$ 的梯度；标准化会缩放有效 $\beta$。k3 的 KL 梯度不一定无偏。

## 9. 与已有工作的关系

| 工作 | 主要结论 | 与本文的差异 |
|---|---|---|
| Dr. GRPO (2503.20783) | per-prompt std 有 difficulty bias；移除 std | 本文给出**缺陷律**（精确 drift 幅度与零条件）和**有限步预算下界**，比“bias”更强、更定量 |
| Group-Standard-Deviation Identity (2607.00152) | **Theorem 1：任意维、任意 $G$、任意二值 prompt 的精确有限 $G$ 恒等式**；大 $G$ 极限下隐式优化 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ | 本文的定理 3.5 只是两 prompt 耦合 + 混合系数的扩展，**不是新机制**；该文没有有限步预算下界 |
| **二值方向平衡（本文 8.5z）** | 本文：one-hot 二值族 $\mu\propto\sigma$ 给出**跨 prompt** 的精确零 drift（$\nabla J\ne0$）；一般条件是单位方向凸组合为零 | 2607.00152 给的是**组内** $\sum_i\hat A_i=0$ 的有限 $G$ 恒等式与单 prompt 精确律，不含跨 prompt 混合权重的方向平衡；本文的 one-hot 构造是不同层面的陈述 |
| **MSE 最优采样（本文 8.5af）** | 本文：$\mathrm{MSE}(\nu)=\|m-g_*\|^2+(1-\|m\|^2)/N$，最优 $m^*=\Pi_{\mathrm{conv}\{v_q\}}(g_*/(1-1/N))$；任务采样与 $\sigma$-倾斜采样为两端点 | 经典重要性采样/最优分配（Neyman allocation、defensive IS）在标量或独立样本模型上给出最优 proposal；本文的几何是**单位方向凸包上的投影**与 $N$-依赖的收缩，且与 8.5ab 的 minimax 分类互补 |
| **最小范数修复（本文 8.5ah）** | 本文：$u^*=-\min(0,\langle m,g_*\rangle)g_*/\|g_*\|^2$，$u^*_\varepsilon$ 给出对齐 $\varepsilon\|g_*\|$ 与预算 $H\le\Delta/((1-1/G)S\varepsilon\|g_*\|)$ | **经典半空间投影**（Boyd–Vandenberghe §8.1.1）与 **A-GEM**（1909.02691）、PCGrad（2001.06782）、safety-layer（Dalal 2018）、CUP/PCPO（2209.07089）的闭式相同；本文不声称投影是新的，GRPO-specific 部分是 $g_*$ 由同一批观测算出并代入 drift 得预算 |
| **几何字典（本文 8.5aj）** | $\mathbb E[g]=(1-1/G)\sum\mu_qv_q$，$\delta_{\rm hull}>0$ 时 $|dJ/dH|\ge(1-1/G)\delta_{\rm hull}\|\nabla J\||\cos\phi|$ | 经典凸包几何：MGDA/Pareto 平稳性（$0\in\operatorname{conv}$）、Bertsekas gradient-related、Burke gradient sampling（用 $\operatorname{dist}(0,\operatorname{conv})$ 作下降幅度）；本文的 GRPO 实例化 |
| **无偏 ≠ MSE 最优（本文 8.5ak）** | $\sigma$-倾斜无偏但有限 $N$ 下 MSE 次优；最优为 8.5af 的凸投影 | 偏差-方差/Stein 收缩教科书；2511.03710/2602.05165 在 RLVR baseline 上已示“无偏但 MSE 次优”；IS-GRPO 预占 $\sigma$-倾斜动机 |
| **minimax 最优加权（本文 8.5am）** | 风险 $\|m-g\|^2+(1-\|m\|^2)/N$；minimax $m^\star$ 为正则化 Chebyshev 中心；两 prompt 等权中点、风险 $\frac{(1-s)(N+1)}{2N}$；**antipodal 池上零 drift 加权即 minimax 最优**（最坏风险 $1+1/N$） | **Duchi–Namkoong（1810.08750）** 已把 minimax 解写成 Chebyshev 中心并给出插值；Beck–Eldar（SIMAX'07）、Eldar–Beck–Teboulle（TSP'08）证明 minimax 估计支配约束最小二乘；本文的 GRPO 实例化是把可实现均值集识别为方向凸包 $C$、证明 antipodal 池的零 drift 加权恰为 minimax 最优，并给出专门化/稳健的精确风险比 |
| **prompt 级分离（本文 8.5an）** | $\mu_q<\rho_q/(1+\rho_q)$ 则 prompt $q$ 必然受害（镜像对阈值 $1/2$）；$\mu_0>c\mu_1$ 时交换率 $\le1/c$（$\mu_0<\mu_1$ 时对称）；镜像对上不存在“总进步 $>0$ 且无人受害” | 多任务冲突：MGDA/PCGrad 消除冲突；本文证明共享参数下冲突不可消除、只能选择受害方，并给出精确阈值 |
| **clipping 惰性/饱和（本文 8.5ao）** | $m\le\log(1+\epsilon)/(\eta LB)$ 内预算律不变；越界样本梯度恰为零；MDP 归约 | PPO clipping 分析（“clipping 不是信任域”）；本文给出可计算 epoch 阈值与饱和的精确刻画，并接到 std 归一化预算律 |
| **无偏设计唯一性（本文 8.5ap）** | （方向互异）$\mathcal{W}(g_*)$ 单点 $\iff$ $g_*$ 的最小面是单纯形 | 凸集重心坐标的唯一性（经典）；本文用它分类 GRPO 无偏采样设计，强化 8.5ad 与 2601.23135 的对比 |
| **共振：最优平滑（本文 8.5aq）** | $D(\delta)$ 在 $\delta^\star=\sqrt{\sigma_0\sigma_1}$ 取正最大值；$\varphi_q$ 族 $D^\star=\frac{c^q-1}{(1+c^{q/2})^2}$、预算 $O(1)$ | 平滑参数选择/核带宽选择（经典非参数与随机近似）；本文给出镜像对上的闭式共振点，并说明 $\Theta(\delta^{-p})$ 是小时 $\delta$ 渐近而非算法类下界 |
| **per-prompt 可行性判据（本文 8.5as）** | 存在混合使 $P_q>0\ (\forall q)\iff0\notin\operatorname{conv}\{v_q\}$；min-norm 混合给出 $P_q\ge\sigma_q\delta_{\rm hull}^2$；max-min 为 LP | **iff 本身是 MGDA/Pareto 平稳性**（Désidéri 2012 Thm 2.2；Wolfe 1976；Gordan/Stiemke；CAGrad Eq. 7；Nash-MTL；GAPO ACL'25 Thm 3.2）；本文只新增 GRPO prompt-mixture 实例化、$\sigma_q\delta_{\rm hull}^2$ 下界与预算链接 |
| **宽类不可能性（本文 8.5at）** | 正则单纯形池上任意混合都损害某 prompt；均匀混合使 drift 对任意 $\delta$/核精确为零 | $M\mathbf 1=0$ 是重心在原点的标准恒等式，"任意混合损害某人"是 8.5as(ii) 的推论；$\delta$/核一致性在检索范围内未见先例，整体定位为**推论级**宽类陈述 |
| **Per-sample 梯度凸包（2603.06743）** | 把 per-sample 梯度的凸包用于**更新幅度/稳定性**的界 | 本文把同样的凸包几何用于**消失条件**（$0\in\operatorname{conv}\{u_q/\sigma_q\}$），并给出二值 one-hot 的显式 $\mu\propto\sigma$ 构造；几何是经典的，新意在 RLVR 的实例与零 drift 判据 |
| Implicit Advantage Symmetry (2602.05548) | 识别 GRAE 的 implicit advantage symmetry（正确/错误轨迹的权重严格对称），并据此解释探索与难度适应瓶颈 | 该对称性是缺陷律的机制先例；本文给出多 prompt 聚合的精确 drift $D/B$ 与有限步预算，**不声称首次观察到 advantage symmetry** |
| Target Policy Optimization (2604.06159) | 分离 target construction 与参数更新；sampled-logit 的 loss gradient 为 $p^\theta-q$；App. B 给出 CE/DG/GRPO/TPO 的 prompt 权重 $\beta(p_n)$；GRPO baseline 用 z-scored advantages + reverse-KL | 该文给出 prompt 重加权的统一视角；本文的缺陷律给出 per-prompt std 在镜像对上的精确 $D/B$ 聚合与有限步预算下界，**不声称首次给出 prompt 重加权或归一化梯度结构** |
| **GradAlign (2602.21492, COLM 2026)** | Appendix C.3：3 action、非二值 $R=(0,1,3)$、uniform $\pi$，expected normalized GRPO gradient **不是** $\nabla J$ 的标量倍；Theorem 4.2：二值 reward 下是**正标量倍** | 本文的 3-action curl 是在同类已发表反例上多做一步 curl 计算，**不是新现象**；其 binary positive-scalar 结果比本文的“二值 curl 为零”更强；本文不声称首次发现非标量倍 |
| Shift/scale invariance (2502.18548) | z-score 的 shift/scale 不变性 | 本文的 $|D|$ 标度分析与之相关；不声称首次观察到 scale invariance |
| Time-to-target prompt weighting (2602.11128) | 在固定更新预算下刻画使 success probability 从初始水平升到目标精度所需时间最短的 prompt 权重；低 success 区域最优权重不对称 | 本文的 $H=\Omega(1/\delta)$ 也是 time-to-target/budget 视角，但对象是 **per-prompt 归一化尺度** 而非 prompt 权重；time-to-target 框架不是本文首次提出，本文只给 GRPO-specific 的 $\delta$ 标度与双边常数 |
| Advantage Scale Calibration Imbalance (2609.19164) | 一般 $s_q$：$g_q=(1/s_q)g^0_{R,q}-\beta g_{{\rm KL},q}$；$1/s_q$ 是 prompt-level batch weight；实测权重集中度 | 本文的缺陷律把一般 $s_q$ 的 drift 写成 $D/B$，是其单 prompt 重加权在多 prompt 镜像对上的精确聚合；**不声称首次观察到 prompt 重加权** |
| Binary-reward standardization (2601.10201) / Nota & Thomas (1906.07073) | 二值 reward 下标准化 GRPO 的 drift 是 $2\arcsin\sqrt p$ 的 score；“PG 变体不是任何函数的梯度”已有体裁 | 本文的三 action curl 是 GRPO-specific 的具体计算，不是新现象，也没有动力学后果 |
| Advantage Shaping as Surrogate Reward Maximization (2510.23049) | K=1 GRPO 等价于对 $2\arcsin\sqrt{\rho}$ 的 RLOO | std-specific 的 population 目标已发表；本文把它强化为有限 $G$ + 一般权重的缺陷律 |
| Why GRPO Needs Normalization (2601.23135) | population std 下 per-prompt 梯度为 $\nabla J_q/\sqrt{V_q}$；IS-GRPO 用 prompt 重加权修复；**1.5B 实验显示 per-prompt normalization 优于 global normalization** | 本文的缺陷律解释 IS-GRPO 为何有效，且定理 8.5ad 给出精确形式：$\nu\propto\mu\sigma$ 时归一化估计量**精确**等于 $\nabla J/\sum_q\mu_q\sigma_q$（唯一性限于方向独立族，固定 pool 不唯一；见定理 4.1z），而平滑核下同一倾斜采样不正比于 $\nabla J$；本文的 global-std 是 mirror-pair worst-case 修复，**不声称平均基准更优**；该文的实证反例与本文的 worst-case 结论可以同时成立 |
| DGPO / MathForge (2601.20614) | std/MAD 下 $\sum_i\lvert\hat A_i\rvert$ 的闭式；尺度不变性 | 本文不声称首次观察到尺度不变性；缺陷律给出**一般权重**的 drift 与**有限步**后果 |
| STAR-GRPO (2609.36900) | 命名 common-scale cancellation；采用 minibatch-shared scale | 本文给出缺陷律的定量形式与 $\Omega(1/\delta)$/$\Omega(1/\delta^2)$ 下界 |
| REINFORCE++ (2501.03262) | Global Advantage Normalization；local normalization 有偏 | **算法层面最大撞车**：global-std 已存在；该文没有有限步收敛定理。本文给出 $O(1/\sqrt N)$ 界 |
| ScaleRL (2510.13786) | batch-level advantage normalization | 工程先例；本文给出有限步定理 |
| SIGNBALANCE (2609.04063) | 保留符号、global scale、stop-grad | 再一例 global-scale 算子；本文的贡献是有限步定理与下界 |
| Your Group-Relative Advantage Is Biased (2601.08521) | group-mean baseline 的偏差 | 本文分析 std 的 per-prompt 重加权，量不同 |
| TIC-GRPO (2508.02833) | 有限时间稳定点界 + group-mean bias | 本文的精确抵消说明其 batch 结论不能直接用于 $J$；global-std 去掉 $B^2=O(1/G^2)$ 的平方偏差地板 |
| GMC-GRPO (2610.01896) | 异步 delay + group rescaling bias | 本文不处理 delay；global-std 是同步 multi-prompt 的修复 |
| U-statistic (2603.01162) | $(1-1/G)$ 缩放、MSE、oracle 性 | 本文接受 per-prompt 部分；指出镜像对上的精确抵消与有限步预算下界 |
| Mei et al. 2020 | tabular softmax PG 全局收敛 | 本文的 global-std drift 是正标量乘梯度，可归约；标准 per-prompt std 的 batch 不能 |

**关于 $K\ge3$ 反学习（定理 4.1f）**：GradAlign (2602.21492) Appendix C.3 给出 expected normalized gradient 不是 $\nabla J$ 标量倍的反例，但它是 population、无 smoothing、且只否定标量倍；本文的定理 4.1f 给出的是**有限 $\delta$ 的期望 $J$-progress 为负**（精确有理数证书），即算法在期望上反向移动，强于“不是标量倍”。检索范围内没有相同结果；但反学习的机制（$K\ge3$ 时经验梯度可与总体梯度反平行）与 GradAlign 的非标量倍现象同源，本文不声称首次发现非标量倍。**定理 4.1g 进一步给出 $C(\pi,r_0)>0$ 时的条件化正向前进**：同一展开给出正 drift（瞬时速率；局部预算需速率有正下界）。**定理 4.1h 把这一条件化结果升级为显式有限 $\delta$ 双边界**：对任意 $\delta>0$，$\mathbb E[\langle\nabla J,g\rangle]$ 夹在 $A\delta[C-(1-L)C_+]$ 与 $A\delta[C+(1-L)C_-]$ 之间；当所有 $q_{ab}\ge0$ 时正向前进对所有 $\delta>0$ 成立（无需“存在 $\delta_0$”），常数从 $AC/2$ 改进为 $AC$。因此 $K\ge3$ 的完整图景是“无条件版本不成立、条件化版本成立”，而不是“$K\ge3$ 不可做”。**定理 4.1i 进一步把反学习从单个有理数构造升级为尖锐相图**：均匀策略对所有 reward 安全，而每个非均匀 interior 策略都存在导致反学习的 mirror pair；近似镜像对的相对 drift 为 $O(\epsilon)$（注 8.5j），所以精确抵消是一个开邻域的中心，不是余维 1 的孤立刀锋。

> **算法先例说明**：REINFORCE++（2501.03262）的 Global Advantage Normalization、ScaleRL（2510.13786）的 batch-level normalization、SIGNBALANCE（2609.04063）的 global scale 已经是 global-std 类算法；2601.23135 也把 global std 作为实证 baseline。本文**不声称算法首次提出**，而声称：(i) 一般 per-prompt 权重的缺陷律与精确有限 $G$ 公式；(ii) per-prompt 平滑 std 的有限步预算下界；(iii) global-std 的有限步收敛定理（$O(1/\sqrt N)$，无 $B^2=O(1/G^2)$ 平方偏差地板）。

**贡献声明**：

1. **非保守性（定理 3.9，窄义新计算）**：单 prompt、3 action、非二值 $r=(1,0,1/2)$ 时 population per-prompt std 的 drift 场 curl 非零，故不是任何目标的**欧氏**梯度流；仍可能是度量梯度流/有 Lyapunov 函数。二值 RLVR 下 curl 为零，本结果不适用于二值 RLVR；多 prompt 的非保守性不在本文范围。GradAlign (2602.21492) 已有同类反例；$G=\kappa\nabla J$ 意味着无动力学后果。
2. **缺陷律（定理 3.3）**：镜像对 + 与群组无关的 per-prompt 权重，drift 精确为 $(1-1/G)(D/B)\nabla J$；在 $\nabla J\ne0$ 时，零 drift 当且仅当 $\mu_qw_q\sigma_q$ 为常数；per-prompt std 在平衡混合下精确卡死；population/oracle/独立 pilot std 都中招；临界指数为 $\alpha^\star=1-\ln(\mu_0/\mu_1)/\ln c$（平衡混合时 $=1$）。
3. **精确有限 $G$ 公式（定理 3.5）**：耦合下 $g=(\mu_0-\mu_1)s_X$ 路径wise，$\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$；平衡混合在耦合下路径wise 零更新、独立采样时 $\mathbb E[g]=0$；不平衡混合的符号与幅度精确。**定理 3.5b** 把镜像条件减弱为负仿射条件（任意 $K$、任意 $G$、任意尺度等变权重；$r_1=\alpha r_0+\beta$，$\alpha<0$；平衡混合精确抵消），对 $K=2$，零 drift 集包含开锥；对 $K>2$，负仿射族是余维 $K-2$ 的子流形，不是开集。
4. **有限步预算/步数下界（定理 4.1/4.4，推论 4.1b/4.1c）**：在 Euler $p$-动力学下 $H=\Omega(1/\overline{|D|})$；加法平滑 $\Omega(1/\delta)$，二次平滑 $\Omega(1/\delta^2)$；**双边同阶界**给出连续时间下 $H=\Theta(1/\delta)$/ $\Theta(1/\delta^2)$（上界为连续时间版本；离散需步长条件；加法上下界只差约 $3.9\times$）；若步长有界 $\eta_n\le\eta_{\max}$，则步数下界 $N=\Omega(1/(\eta_{\max}\overline{|D|}))$，即加法 $\Omega(1/(\eta_{\max}\delta))$、二次 $\Omega(1/(\eta_{\max}\delta^2))$；随机版本（精确 logit 更新）在显式小步长条件下成立。这把“$\delta\to0$ 卡死”从极限陈述升级为有限步陈述。**标准 sample std 的加法平滑（TRL `std+eps`）也有精确有限 $G$ 律与双边界**：$\mathbb E[g]=-\frac12(c-1)\delta\mathbb E[s_X^2/((s_X+\delta)(cs_X+\delta))]$，$\frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}$（$c=10,\Delta=0.45$），不依赖数值 $C_D$。**二次平滑的 sample std** 有严格双边界 $C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$、$H=\Theta(1/\delta^2)$（定理 4.1e）。**一般 $K\ge3$ 的无条件一致正向定理被定理 4.1f 的反例否定**：存在精确有理数镜像对使期望 $J$-progress 在小 $\delta$ 下为负，算法反向移动；但**条件化版本由定理 4.1g 给出**（$C>0$ 时正向前进）。$K=2$ 是无条件正向的特例。
5. **global-std 有限步定理（定理 5.1/5.2）**：drift 精确为 $(1-1/G)(1/s_{\rm glob})\nabla J$，$O(1/\sqrt N)$，无 $B^2=O(1/G^2)$ 平方偏差地板，无 $\delta$ 依赖；pilot 误差只放大 $\kappa$ 的常数（$1+\delta_s$，或用更保守的 $1/(1-\delta_s)$），不改变 $O(1/\sqrt N)$ 率，也没有加性 $\delta_s^2$ 项。
6. 单 prompt 的 $O(1/G)$ 分解、K=1/K>1 clipping、tied counterexample、长度/KL 作为支撑与边界。

## 10. 局限与开放

- **Full MDP 多 prompt**：缺陷律与有限步预算下界在 bandit/contextual bandit 上；full MDP 的 per-prompt scale $\kappa_q$ 仍依赖 q 的轨迹分布，global-std 的 drift 仍是标量乘 $\nabla J$（如果全局尺度与群组独立），但 full MDP 的全局性需要额外的 landscape/探索条件。我们不在 full MDP 上声称全局最优。
- **镜像对/ordering 反例族**：缺陷律对一般镜像对成立；**定理 3.5b 把精确抵消减弱为负仿射条件**（任意 $K$；$r_1=\alpha r_0+\beta$，$\alpha<0$；对 $K=2$ 零 drift 集是开锥；对 $K>2$ 负仿射族是余维 $K-2$ 的子流形，不是开集），但 $K\ge3$ 的精确镜像构造仍不是所有多 prompt 分布；非镜像对的 batch drift 仍可能是 $\mathbb E_q[\kappa_q\nabla J_q]$，不一定为零。
- **二值 reward 的说明**：镜像对不是二值 $0/1$ reward，但标准 RLVR 的二值 one-hot 族有显式零 drift 构造（$\mu_q\propto\sigma_q$，定理 4.1v）；零 drift 的一般条件是方向平衡，镜像对与 one-hot 族都是实例。非保守性的例子仍是多级 reward 的。
- **全局尺度的选择**：固定常数/运行估计/独立 pilot；当前 batch 的 std 不满足定理的独立性条件（会重新引入自归一化偏差，尽管可能仍避免精确抵消）。最优 $s_{\rm glob}$ 的 bias-variance 权衡未完全解决。
- **平滑**：加法平滑给 $\Theta(\delta)$，二次平滑给 $\Theta(\delta^2)$；一般平滑的 $|D_\delta|=\Theta(\delta^k)$ 给出 $H=\Omega(\delta^{-k})$。随机下界需要小步长条件。
- **有限步预算下界的 scope**：它是 estimator-class 的 no-progress bound，不是 minimax/信息论下界；只覆盖镜像族。$H=\Omega(1/|D|)$ 是总步长预算；若允许 $\eta$ 随 $1/|D|$ 增大，步数可以不变。
- **sample std 定理的 scope**：定理 4.1d（加法平滑）与定理 4.1e（二次平滑）覆盖两 action 镜像对、平衡混合；常数依赖 $G$（$s_{\min},P_{\min}$）。**$K\ge3$ 的无条件一致正向定理不成立，但条件化版本成立**：定理 4.1f 的精确有理数反例（$C<0$）给出量化反学习；定理 4.1g 在 $C(\pi,r_0)>0$ 时给出正向前进（瞬时速率）；定理 4.1h 给出所有 $\delta>0$ 的显式双边界。$K=2$ 是无条件正向的特例。$K\ge3$ 的安全相图是尖锐的：均匀 interior 策略对所有 reward 安全，每个非均匀 interior 策略都有反学习 mirror pair；近似镜像对有 $O(\epsilon)$ 的相对 drift。无偏 std 只改常数、率不变。**随机版本**（精确 logit 更新而非 Euler $p$-动力学）的二次平滑以一般 $C_D$ 为参数（定理 4.4/§4.4）；population/Euler 版本由定理 4.1e 严格覆盖。
- **K>1 且 clipping 激活**：未证明收敛到 $J$ 的稳定点；TIC/GMC 给带 bias 的界。
- **Process-level/Adam/异步/KL+std**：未覆盖。

## 11. 结论

标准 GRPO 的 per-prompt std 归一化不是一个可以随意提成标量的“良性预条件”。对**标准 RLVR 的二值 one-hot reward**，零 drift 域同样非空：取 $\mu_q\propto\sigma_q$ 即有 $\mathbb E[g]=0$ 而 $\nabla J\ne0$（定理 4.1v）；一般几何是 $\pi$-范数单位方向的凸组合为零（方向平衡），镜像对是 $|A|=2$ 的退化特例。在多 prompt、共享策略、镜像 prompt 对的设定下，它可以让 pooled 梯度**精确为零**：平衡混合 + $\delta=0$ 时，期望 drift 为零（耦合下路径wise 为零，独立采样时单条路径仍有零均值波动）；$\delta>0$ 时，**population/群组独立权重的平滑 std** 的 drift 正比于缺陷 $D$，任何步长序列要以常数速率前进都需要 $H=\Omega(1/|D|)$（加法平滑 $\Omega(1/\delta)$，二次平滑 $\Omega(1/\delta^2)$）；**标准 sample std 的加法平滑**有精确有限 $G$ 律与双边界 $\frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}$（$c=10,\Delta=0.45$），**二次平滑**有严格双边界 $C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$、$H=\Theta(1/\delta^2)$（定理 4.1e），即连续时间下 $H=\Theta(1/\delta)$/ $\Theta(1/\delta^2)$ 对**标准 sample std 估计量（bandit 版本）**成立（离散上界需步长条件）。**一般 $K\ge3$ 的无条件一致正向定理不成立，但条件化版本成立**：定理 4.1f 给出精确有理数反例（$C<0$），期望 $J$-progress 在小 $\delta$ 下为负（量化反学习）；定理 4.1g 在 $C(\pi,r_0)>0$ 时给出正向前进（瞬时速率）；定理 4.1h 把它升级为所有 $\delta>0$ 的显式双边界；定理 4.1i 进一步给出尖锐安全相图：均匀策略是唯一对所有 reward 安全的 interior 策略，每个非均匀策略都有反学习 mirror pair。$K=2$ 是无条件正向的主结果。

global-std GRPO 给出一个最小的、可证明的修复：用与当前群组独立的全局尺度，drift 精确为正标量乘 $\nabla J$，有限步界 $O(1/\sqrt N)$，没有 $B^2=O(1/G^2)$ 的平方偏差地板（$B=O(1/G)$ 是偏差）。缺陷律与有限步预算下界是本文相对旧版的核心新结果；**定理 3.5b 把 $K=2$ 的镜像假设减弱为 ordering 条件**，证明对 $K=2$ 零 drift 集是开锥；对 $K>2$ 负仿射族是余维 $K-2$ 的子流形，不是开集而非余维 1 的构造；定理 4.1i 进一步给出 $K\ge3$ 的尖锐安全相图。尺度不变性/抵消机制本身已有文献先例，本文不声称首次发现。
