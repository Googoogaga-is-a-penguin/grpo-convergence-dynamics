import io

p = '/home/ithea/projects/rl/grpo/report.md'
s = io.open(p, encoding='utf-8').read()

append = r"""

### 8.36 第三十五轮（`review-r15`：**$\dot{\mathcal L}\le0$ 是假的**，17.8-I 改用积分论证）

> 一句话：审稿第 15 轮打掉的是**证明**而不是定理。$\dot{\mathcal L}=-\frac{\kappa_G}2y(1-y)\Phi^2+\frac\varepsilon2y(1-y)\Phi D$ 的余项是 $O(\varepsilon)$，第一项在 $y^\star$ 附近以 $\Phi^2$ 消失，所以**对每个 $\varepsilon>0$** 都有上坡带（$\varepsilon=0.1,y=0.61$ 给 $+8.98\times10^{-8}$；结构上是开口向下的抛物线，一根在 $u=0$）。LaSalle 不可用。改用**积分论证**，定理保留。

| 条目 | 结果 |
|---|---|
| **1. 删掉的错误（$6$ 处）** | `proof/17` §17.8.7 的 $\le0$ 链与 LaSalle 段（原 508–513 行）；`report.md` 摘要（现写"**不是用 $\dot{\mathcal L}\le0$**"）、§10 主张 1、§8.34 行 4（改为"第三十五轮修正"）；`r25_t3_cert.py` 的 docstring；`r17_dag.py` 的 `LaSalle + eps 单调`（改为 `积分论证 ... g0=0.085`）。**grep `dL/dtau <=0` 在 `proof/17` 的 17.8.7 内为 $0$**；`LaSalle` 仅剩 $\varepsilon=0$ 层（17.8-C/G，那里 $\dot{\mathcal L}=-\frac{\kappa_G}2\mathrm{Var}\le0$ 是**真的**）与"旧证明作废"的说明 |
| **2. 新论证（四步）** | (i) $\dot\varepsilon_\tau=-\varepsilon^2g$、$g\ge g_0=0.085$ ⟹ $\varepsilon(\tau)\le\varepsilon_0/(1+g_0\varepsilon_0\tau)$、$\int_0^\infty\varepsilon^2d\tau\le\varepsilon_0/g_0$。**注意 $\tau$-时间的衰减是 $\varepsilon^2$（即 $t$-时间的 $\varepsilon^{3/2}$），$\int\varepsilon\,d\tau$ **发散**——审稿的"$\int\varepsilon<\infty$"这一步不成立**；(ii) 用 $2ab\le a^2+b^2$（$\eta=\frac{\kappa_G}4$）：$\frac{d\mathcal L}{d\tau}\le-\frac{\kappa_G}4y(1-y)\Phi^2+\frac{M_\Theta^2}{16\kappa_G}\varepsilon^2$ ⟹ $\int y(1-y)\Phi^2d\tau<\infty$；(iii) $|\dot y_\tau|\le\frac14\max\|\Theta\|$ + $\Theta(0,0)=\frac15>0$、$\Theta(0,1)=-\frac2{15}<0$ ⟹ $y\to y^\star$；(iv) $\frac{d}{dt}\varepsilon^{-1/2}=\frac12g\to\frac12\Lambda(y^\star)$ ⟹ $4/(\Lambda^2t^2)=\mathbf{201.7/t^2}$ |
| **3. 新常数** | $16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒（旧值只分 $1$ 个 $s$-盒，松在 $s$ 维）：$s_{\max}=0.6053$（$\varepsilon\le0.36633$）、$\sup M_\Theta\le\mathbf{0.117526}$、$\varepsilon_1=\frac{(2/3)(0.064302)}{0.117526}=\mathbf{0.3648}<0.36633$ ✓（断言 `eps1 <= s_max^2`）；$g$ 的数值下确界 $0.0907$（$121\times400$ 网格），取 $g_0=0.085$ 留 $6.7\%$ 余量。**$g_0$ 是全文最后一个数值常数**（严格区间证书见 §9.0c 下一步） |
| **4. 审稿的 $\Lambda_0$ 不能逐点用** | 审稿写"(H4) ⟹ $\Lambda\ge\Lambda_0=0.12694$ 处处 ⟹ $\dot\varepsilon\le-\Lambda_0\varepsilon^{3/2}$"。**逐点是假的**：$g(0.5,0.6)=0.1073<0.12694$（$g$ 在 $s$ 方向下降），且 $\tau$-时间衰减是 $\varepsilon^2$ 不是 $\varepsilon$。正确的替代是 $g_0=0.085$ + Young 吸收；最终速率仍由 $g(0,y^\star)=\Lambda(y^\star)=0.14082$ 给出，与旧稿一致 |
| **5. cf 不再是"条件"** | §17.8.7 新增**引理 17.8-I2**：$\Theta$ 的闭式（直接展开）+ 两条有理化恒等式（sympy 残差 $0,0$）⟹ $\Theta-\Theta_0=s^2\cdot$cf。`r25_t3_cert.py` §1 在 $50$ 位精度下核对：闭式偏差 $2.7\times10^{-51}$、cf 与 $(\Theta-\Theta_0)/s^2$ 偏差 $0.0$。"定理条件于数值恒等式"那句**已删除** |
| **6. 陈述/算术** | 陈述含 **(H4)**（$\mu=(\frac12,\frac3{10},\frac15)$，$2^{1/4}(\mu_1^4+\mu_2^4)^{1/4}=0.37307<0.5$）；$s\le\mathbf{0.6053}$（$\varepsilon\le0.36633$，不是 $0.3149$）；严格 $<$；$M_\Theta$ 用 `ceil` **向上**取整；$\kappa_G\inf|\Phi|$ 全程 `Fraction`（不再先转 float） |
| **7. 脚本** | `experiments/r25_t3_cert.py` 重写（§0 恒等式、§1 闭式/有理化、§2 $\inf|\Phi|$、§3 不动点、§4 $\varepsilon_1$、§5 $g$ 的网格下确界），exit $0$；其余脚本全部 exit $0$ |

**这一轮的口径**：17.8-I = "$|A|=3$、one-hot、$\mu=(\frac12,\frac3{10},\frac15)$、$\varepsilon<\mathbf{0.3648}$ ⟹ 对**任意**初值 $\pi\to e_a$、$1-\pi_a\sim\mathbf{201.7}/t^2$"。证明不依赖 $\dot{\mathcal L}\le0$；唯一非区间常数是 $g_0$（网格下确界 $0.0907$，取 $0.085$）。
"""
s = s.rstrip('\n') + append
io.open(p, 'w', encoding='utf-8').write(s)
print("8.36 appended")
