# 4. 内层多步、old-policy mismatch 与 clipping

前两章的主定理针对 $K=1$：每个群组只做一步梯度更新，此时 $\theta=\theta_{\rm old}$，clipping 严格不激活。真实 GRPO 通常对同一批数据做 $K>1$ 次内层更新（PPO 的 multiple epochs），这时 $\theta$ 会偏离 $\theta_{\rm old}$，clipping 和 old-policy mismatch 都会出现。本章证明：在信任域条件 $K\eta_nG_{\max}\le r_\epsilon$ 下，内层多步可以化归为一个有效步长为 $K\eta_n$ 的带偏差 SA，额外偏差是 $O(K\eta_n)$，随步长消失。

## 4.1 信任域引理

**引理 4.1**（clipping inactivity） 设 $\epsilon\in(0,1)$，$r_\epsilon=\epsilon/(4B_s)$。若 $\|\theta-\theta_{\rm old}\|\le r_\epsilon$，则对所有 $i,t$，

$$
1-\epsilon\le\rho_{i,t}(\theta)\le1+\epsilon,
$$

从而 $c_{i,t}(\theta)=\rho_{i,t}(\theta)$，clipped 估计量等于 unclipped 估计量。

**证明**：由 (A2)，

$$
|\log\rho_{i,t}(\theta)|=\left|\log\pi_\theta(a_{i,t}\mid s_{i,t})-\log\pi_{\theta_{\rm old}}(a_{i,t}\mid s_{i,t})\right|
\le B_s\|\theta-\theta_{\rm old}\|\le\frac\epsilon4.
$$

对 $|x|\le1$，$|e^x-1|\le2|x|$。因此

$$
|\rho_{i,t}-1|\le2\cdot\frac\epsilon4=\frac\epsilon2,
$$

即 $\rho_{i,t}\in[1-\epsilon/2,1+\epsilon/2]\subset[1-\epsilon,1+\epsilon]$。由于 $\hat A_i>0$ 的激活条件是 $\rho_{i,t}\le1+\epsilon$，$\hat A_i<0$ 的激活条件是 $\rho_{i,t}\ge1-\epsilon$，两种情形都激活，故 $c_{i,t}=\rho_{i,t}$。$\square$

**推论 4.2**：若 $G_{\max}$ 是估计量在**信任域内**的一个确定性上界，且 $K\eta_nG_{\max}\le r_\epsilon$，则从 $\theta_{n,0}=\theta_{\rm old}$ 出发的所有内层迭代 $\theta_{n,k}$（$k=0,\ldots,K$）都满足 $\|\theta_{n,k}-\theta_{\rm old}\|\le r_\epsilon$，因此整个内层循环中 clipping 都不激活。

**证明**：对 $k$ 归纳。$\|\theta_{n,k+1}-\theta_{n,0}\|\le\sum_{j=0}^k\eta_n\|g_{n,j}\|\le(k+1)\eta_nG_{\max}\le K\eta_nG_{\max}\le r_\epsilon$。$\square$

信任域内的估计量上界 $G_{\max}$ 可取

$$
G_{\max}=\frac{R_{\max}}{\delta}w_{\max}HB_s(1+\epsilon)+\beta B_{\rm KL},
$$

其中 $B_{\rm KL}$ 是 $\|\nabla\mathrm{KL}\|$ 在 $\Theta$ 上的上界。若 KL 项不可微/无界，可把它单独处理或取 $\beta=0$。

> **重要限定**：$G_{\max}$ **不是全局上界**。在信任域外，若 $\hat A_i<0$ 且 $\rho_{i,t}>1+\epsilon$，clipping 系数是 $\rho_{i,t}$（不是 $1+\epsilon$），估计量可能超过 $G_{\max}$。推论 4.2 的归纳从 $\theta_{\rm old}$（$\rho=1$）出发，先假设前一步在信任域内，因此是自洽的；但文字上不能把 $G_{\max}$ 称为“全局确定性上界”。

## 4.2 内层映射的严格展开

记 $\theta_{\rm old}=\theta_{n,0}$。内层映射为

$$
\theta_{n,k+1}=\theta_{n,k}+\eta_n\,g(\theta_{n,k};\theta_{\rm old}),\qquad k=0,\ldots,K-1,
$$

其中 $g(\theta;\theta_{\rm old})$ 是**给定群组、给定 old policy 的样本漂移**（不是对群组取期望后的 $G$）。对群组取条件期望得到

$$
G(\theta;\theta_{\rm old})=\mathbb E[g(\theta;\theta_{\rm old})\mid\theta,\theta_{\rm old}].
$$

由第 2 章，在 $\theta=\theta_{\rm old}$ 时 $G(\theta_{\rm old};\theta_{\rm old})=\kappa(\theta_{\rm old})\nabla J(\theta_{\rm old})+b(\theta_{\rm old})$。

我们需要样本漂移在信任域内的局部 Lipschitz 性。下面的引理把它从 (A2) 和信任域条件推出，而不是把它当作独立假设。

**引理 4.2**（sample drift Lipschitz） 在推论 4.2 的信任域内，对每个固定群组，

$$
\|g(\theta;\theta_{\rm old})-g(\theta';\theta_{\rm old})\|\le L_g\|\theta-\theta'\|,
\qquad
L_g=\frac{R_{\max}}{\delta}w_{\max}H(1+\epsilon)(B_s^2+L_s).
$$

**证明**：信任域内 clipping 不激活，$g$ 是未截断估计量：

$$
g(\theta;\theta_{\rm old})=\frac1G\sum_{i=1}^G\hat A_iw_i\sum_{t=1}^{T_i}\rho_{i,t}(\theta)S_{i,t}(\theta),
\qquad S_{i,t}(\theta)=\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t}).
$$

对每一项，$\rho_{i,t}$ 的导数是 $\rho_{i,t}S_{i,t}$，$S_{i,t}$ 的 Jacobian 是 $\nabla^2\log\pi_\theta$；由 (A2) 的 Lipschitz 性和 Rademacher 定理，$\nabla^2\log\pi_\theta$ 在 a.e. 处存在且范数 $\le L_s$，Lipschitz 常数由积分得到。因此

$$
\|\nabla_\theta(\rho_{i,t}S_{i,t})\|
\le\rho_{i,t}(\|S_{i,t}\|^2+\|\nabla^2\log\pi_\theta\|)
\le(1+\epsilon)(B_s^2+L_s),
$$

其中用了信任域内 $\rho_{i,t}\le1+\epsilon$。又 $|\hat A_i|\le R_{\max}/\delta$、$w_i\le w_{\max}$，对 $i,t$ 求和并除以 $G$ 得

$$
L_g\le\frac1G\cdot\frac{R_{\max}}{\delta}w_{\max}\cdot G\cdot H\cdot(1+\epsilon)(B_s^2+L_s)
=\frac{R_{\max}}{\delta}w_{\max}H(1+\epsilon)(B_s^2+L_s).
$$

$\square$

于是主定理中的 **(A8a) 样本漂移 Lipschitz** 不再是独立假设，而是引理 4.2 的推论；但 **(A8b) 总体漂移 $G(\theta;\theta)$ 的 Lipschitz 性**仍是一个独立的标准正则性假设——$G(\theta;\theta)$ 还依赖采样分布 $\pi_\theta$ 对 $\theta$ 的导数，不能由固定 $\theta_{\rm old}$ 的样本漂移引理推出；它用于 ODE 极限集分析。若 $\beta>0$ 且 KL 梯度精确，$L_g$ 再加上 $\beta L_{\mathrm{KL}}$（KL 的光滑常数）；KL 的有效系数问题见 §3.8 / `03-sa.md`。

**引理 4.3**（pathwise inner-loop expansion） 在 (A1)–(A4)、(A8a) 和 $K\eta_nG_{\max}\le r_\epsilon$ 下，对每个固定群组，

$$
\left\|\theta_{n,K}-\theta_{\rm old}-K\eta_n\,g(\theta_{\rm old};\theta_{\rm old})\right\|
\le\frac{L_gG_{\max}}2K(K-1)\eta_n^2
\le\frac{L_gG_{\max}}2K^2\eta_n^2.
$$

**证明**：由推论 4.2，所有内层点满足 $\|\theta_{n,k}-\theta_{\rm old}\|\le k\eta_nG_{\max}$。于是

$$
\|g(\theta_{n,k};\theta_{\rm old})-g(\theta_{\rm old};\theta_{\rm old})\|
\le L_g\|\theta_{n,k}-\theta_{\rm old}\|
\le L_gk\eta_nG_{\max}.
$$

把 K 步位移减去 $K\eta_ng(\theta_{\rm old};\theta_{\rm old})$，误差是

$$
\left\|\sum_{k=0}^{K-1}\eta_n\big(g(\theta_{n,k};\theta_{\rm old})-g(\theta_{\rm old};\theta_{\rm old})\big)\right\|
\le\sum_{k=0}^{K-1}\eta_nL_gk\eta_nG_{\max}
=\frac{L_gG_{\max}}2K(K-1)\eta_n^2.
$$

$\square$

**关键点**：这个展开是**逐样本路径**的，不需要对同一群组复用时 $\xi_k$ 的条件零均值做任何假设；它只用了样本漂移的 Lipschitz 性和信任域。这正是旧版草稿中缺失的严格步骤（旧版只写了“证明要点”，本版给出完整路径证明）。

## 4.3 外层有效 SA

把引理 4.3 写成外层递推：

$$
\theta_{n+1}=\theta_n+K\eta_n\,g(\theta_n;\theta_n)+R_n,
\qquad
\|R_n\|\le C_gK^2\eta_n^2,\quad C_g=\frac{L_gG_{\max}}2.
$$

这里 $g(\theta_n;\theta_n)$ 是第 $n$ 轮群组在 on-policy 点的样本漂移。它的条件期望是 $G(\theta_n;\theta_n)=\kappa(\theta_n)\nabla J(\theta_n)+b(\theta_n)$，条件方差有界（因为 $\|g\|\le G_{\max}$）。把 $g$ 写成“期望 + 零均值噪声”，令 $\tilde\eta_n=K\eta_n$、$\tilde b_n=b(\theta_n)+\mathbb E[R_n\mid\mathcal F_n]/(K\eta_n)$。则

$$
\|\tilde b_n\|\le B+C_gK\eta_n.
$$

这里 $\tilde b_n$ 是**时变偏差**（$\|\tilde b_n\|\le B+C_gK\eta_n\to B$），不是常数 $B$。因此不能直接引用只处理常数偏差的定理 3.3；liminf 要用 `03-sa.md` 的**推论 3.7**（time-varying bias, $B_n\to B$），有限时间界用定理 3.2。于是得到：

**定理 4.4**（K-step GRPO 的收敛） 在 §4.2 的条件下，若 $K\eta_nG_{\max}\le r_\epsilon$ 对所有足够大的 $n$ 成立，则

$$
\liminf_{n\to\infty}\|\nabla J(\theta_n)\|\le\frac{B}{\kappa_{\min}},
$$

并且有限时间平均界为

$$
\frac1N\sum_{n=0}^{N-1}\mathbb E\|\nabla J(\theta_n)\|^2
=O\left(\frac1{NK\eta}+\frac{(B+C_gK\eta)^2}{\kappa_{\min}^2}+K\eta\right).
$$

若 $B=0$（未标准化/leave-one-out 变体），则 $\liminf\|\nabla J(\theta_n)\|=0$；但 K>1 的有效偏差是 $C_gK\eta_n>0$（只是渐近消失），**不能**直接把引理 3.4 的精确 $B=0$ 极限集定理套到这里。K>1 的 vanishing-bias 极限集需要额外论证，本文不声称；若 $B=C/G$，则 liminf 是 $O(1/G)$ 邻域。

**证明**：把引理 4.3 的余项并入偏差，得到时变偏差 $\tilde B_n=B+C_gK\eta_n\to B$。有限时间界用定理 3.2；liminf 用推论 3.7（$B_n\to B$），得到 $B/\kappa_{\min}$。$\square$

**解读**：

- 内层多步不改变极限的**阶**，只把步长放大 $K$ 倍，并引入 $O(K\eta_n)$ 的瞬时偏差。由于 $\eta_n\to0$，这个偏差最终消失。
- 信任域条件 $K\eta_nG_{\max}\le r_\epsilon$ 是**可检验的**：给定 $\epsilon$、$B_s$ 和**信任域内**的估计量上界，选择足够小的学习率即可。由于 $\eta_n\to0$ 且 $\Theta$ 紧、on-policy 梯度有界，$K\eta_nG_{\max}\to0$，所以该条件对足够大的 $n$ **自动成立**；它只排除早期/大步长的瞬态，不是额外的算法限制。它不是“为了证明而假设算法不会离开信任域”，而是 PPO/GRPO 的 $\epsilon$ 本来就要求的行为；如果实际训练违反它，clipping 就会激活，算法优化的是 clipped surrogate 而非 $J$，不能指望收敛到 $J$ 的稳定点。
- 当 $K\eta_nG_{\max}>r_\epsilon$ 时，clipping 可能激活。此时不能把 clipped 估计量当作 $J$ 的梯度；它优化的是冻结 old policy 下的 surrogate。若 old policy 每轮刷新，第一步仍然是无偏的，后续步骤的偏差是 $O(\eta_n)$ 量级；若 old policy 长期不刷新（offline 多 epoch），则可能收敛到 surrogate 的伪稳定点（见 §6.6）。

**global-std 版本**：把 per-prompt $s_q$ 换成与当前群组独立的 $s_{\rm glob}$，则 $G_{\max}=R_{\max}w_{\max}HB_s/s_{\rm glob}$，引理 4.2 的 $L_g$ 中的 $\delta^{-1}$ 换成 $s_{\rm glob}^{-1}$；路径展开与定理 4.4 的形式不变。多 prompt 的 per-prompt std 版本不能直接用本章结论，见 `08-multi-prompt.md`。

## 4.4 clipping 会不会制造新的稳定点？

在 on-policy 刷新、$K=1$ 的设定下，答案是**不会**：每个外层第一步都在 $\rho=1$，clipping 不激活，稳定点条件就是 $\kappa\nabla J+b=0$。在 $K>1$ 但信任域条件成立时，整个内层都在 $\rho\in[1-\epsilon,1+\epsilon]$，clipping 也不激活，稳定点条件仍是 $\nabla J$ 的（加 $O(1/G)$ 偏差）。

只有在 $K\eta G_{\max}>r_\epsilon$、clipping 激活时，clipped surrogate 才可能在某些区域平坦。一个简单的 bandit 例子（§6.6）显示：若 old policy 固定、$\hat A_1>0$，则 surrogate 在 $p\ge p_{\rm old}(1+\epsilon)$ 后平坦，inner loop 会停在 $p=p_{\rm old}(1+\epsilon)$，即使真实目标仍在增加。这个伪稳定点是**冻结 old policy** 的产物；下一轮刷新 old policy 后，信任域重新居中，算法会继续移动。因此：

- **on-policy refresh + 小步长**：clipping 不改变极限；
- **offline/长期不刷新 + 大步长**：clipping 可以制造伪稳定点，收敛性不能保证到 $J$ 的稳定点。

这解释了为什么本文的主定理需要“每轮刷新 old policy”或“信任域条件”，而不是无条件声称 clipping 无害。

## 4.5 与 TIC-GRPO 的差异

TIC-GRPO 的定理 4.1 对原始 GRPO 给出有限时间界，其中包含 $M_n=\max_{s_T}1/P_{\theta_{\rm old}}(s_T)$ 和 $\sigma_{\theta_{\rm old}}^2$（长度方差）等项；这些项来自 token-level importance ratio 和长度归一化。我们的定理 4.4 在 $K=1$ 时把这些项都消掉（因为 $\rho=1$），在 $K>1$ 时用信任域条件控制。TIC-GRPO 额外提出 up-only clipping 和 trajectory-level IS 来改善 $T$ 的依赖；本文不讨论算法改进，只讨论原始 GRPO 的收敛性。两者的偏差项 $O(1/G)$ 是一致的。
