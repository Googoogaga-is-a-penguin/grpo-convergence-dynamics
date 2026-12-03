# Per-prompt 方差归一化的精确动力学：符号律、吹起速率与 one-hot 族上任意动作数的反学习参数锥及局部渐近吸引盆

> *Exact dynamics of per-prompt variance normalisation: sign laws, blow-up rates, parameter cones of anti-learning, and their attracting basins on arbitrary-action one-hot families.*

> 项目目录：`/home/ithea/projects/rl/grpo`。**版本说明**：本文经多轮内部审阅（`review-r1` 起，最新为 `review-r15`—`r17` 的外部复核）定稿；数学内容以正文定理与 `proof/` 为准。第五轮的主线是**把第四轮新引入的三处新账清掉**：改正推论 13.7″ 缺失的假设（$\Lambda>0$ 单独不够，本文 $120^\circ$ 池的吸引顶点 $e_0$ 上比值 $\to-\infty$）、**删掉引理 13.12 的依赖**（改用边胚，一页 Taylor，二维区间算术整块作废）、补第⑤步的同宿环缺口（引理 13.13），并把 13.11 的错误常数删成「存在开球」、$Q$ 值域换成精确值、编号与 $g/\varphi$ 命名统一。**所有数字由 `experiments/r5_checks.py` 与 `experiments/r4_checks.py` 的 stdout 生成。**
>
> **第二轮改了什么（一眼版）**：① 修正了定理 1.2(a4) 的离散步（现在是**两项界**，含 $O(\eta)$ 噪声地板）；② 把"二分"改成**三分**（$Q>0$ / $Q\equiv0$ / $Q<0$，第三支正是旧主结果）；③ 删除了"精确零 drift 是薄集"的错误说法（$K\ge|A|$ 时它是**开集**）；④ 把 §2 的"下界"改成三条互不冒充的陈述（样本均值恒等式 / Gaussian 位置模型的 van Trees / 角度分辨率），并修正 $\Delta$ 族的指数（$\Delta^{-2}$，不是 $\Delta^{-4}$）；⑤ 新增等角池判据、$|A|=2$ 的全局动力学定理、安全锥的四个判据、样本 std 的有限 $G$ 反例（其中"正支的次优顶点排除"**第三轮已撤回**）；⑥ 所有"全局收敛"改成"单调 + 驻定"，或标注为**未证**。
>
> **编号对照**：本文 §3 的定理 3.1/3.2/3.3/3.4/3.5/3.6 分别对应 `proof/08` 的 8.5（精确有限 $G$）/8.5k（负仿射）/8.5al（匹配律）/8.5y+8.5aa+8.5x+8.5ae（阶数律与精确常数）/8.5f+8.5g+8.5h+8.5i（$K\ge3$）/8.5b+8.5c+8.5e（样本 std 双边界）；§4 的定理 4.1/4.2 对应 `proof/07` 与 `proof/03` 的 global-std 组装。
>
> **纯理论交付说明**：本报告是纯解析理论交付，定理与证明不依赖数值验证或实证实验。文中标注"数值"的数字来自 `experiments/sign_law_check.py`（第一轮，精确枚举 / 高精度算术）与 `experiments/r2_checks.py`（第二轮，**精确有理算术 + 区间算术**），只用于**核对**与**发现代数错误**，不作为定理证据；例外是 §1.6 的区间算术证书与 §3.8 的有理数证书——它们是可复核的**证书**，本身构成证明的一部分。

## 摘要

GRPO 的 per-prompt 标准差归一化通常被解释为"良性预条件"：把每个 prompt 的梯度按 $1/\sigma_q$ 缩放。本文证明这个解释在**一个开集**上失效，给出精确判据，并把判据推到算法的真实估计量上。

**主结果（定理 1.1）**：在 $K$ 个 prompt、共享 tabular softmax、population per-prompt std 下，期望 drift 与真实梯度的内积精确等于一个**不定二次型**

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,\sigma_q\,\langle v_q,v_r\rangle_{\pi^2} =\Bigl(1-\frac1G\Bigr)\mu^\top D_\sigma M\mu,
$$

其中 $\sigma_q=\mathrm{sd}_\pi(r_q)$、$v_q=\tilde r_q/\sigma_q$ 是 $\pi$-范数单位方向、$M$ 是 $v_q$ 的 Gram 矩阵、$\langle x,y\rangle_{\pi^2}=\sum_a\pi_a^2x_ay_a$。四项即时推论：

1. **等尺度时无病**：$\sigma_q\equiv\sigma$ 时 $\mathrm dJ/\mathrm dH=\sigma\|\mathbb E[g]\|^2/(1-1/G)\ge0$。病态的**必要条件**是尺度异质。
2. **$K=2$ 有显式阈值**：负性 $\iff$ 尺度与混合权重反序**且**两方向在 $\pi^2$ 度量下接近对径。镜像对的 $|A|=2$ 缺陷律是它的退化特例。
3. **等角池有闭式判据（新增，定理 1.1(iv)）**：$\pi$ 均匀、$\langle v_q,v_r\rangle_\pi=-\frac1{K-1}$（$q\ne r$）时

$$
Q=\Bigl(1-\frac1G\Bigr)\frac{K}{(K-1)|A|}\sum_q\mu_q\sigma_q\Bigl(\mu_q-\frac1K\Bigr),
$$

故 $\operatorname{sgn}Q=\operatorname{sgn}\sum_q\mu_q\sigma_q(\mu_q-\frac1K)$。它把 (ii) 与 (iii) 统一成一条公式：$K=2$ 退化为缺陷律，$K=3$、$120^\circ$ 给出 $-0.29$。
4. **$K\ge3$ 负集有非空内部**：3 动作、3 prompt、$\pi$ 均匀、三方向两两 $120^\circ$、$\sigma=(3,3,30)$、$\mu=(1/2,3/10,1/5)$ 给出 $Q=-\frac{29}{100}(1-\frac1G)$（精确）、$\cos_\pi=-0.681$、$133^\circ$，$\nabla J\ne0$。

**三分（定理 1.2）**：$Q>0$ 时 drift 是 gradient-related 的，$J$ 单调、$\omega$-极限集无伪稳定点（bandit）、平均平方梯度有**两项界**（第一项 $O(1/(cH))$、第二项是 $O(\eta)$ 的噪声地板）；$Q=0$ 的点上 $\dot J=0$，但**只有** $\mathbb E[g]=0$（$\iff0\in\operatorname{conv}\{v_q\}$，旧主结果；$K\ge|A|$ 时是**开**条件）才是**精确停滞**——$Q=0$ 不蕴含 $\mathbb E[g]=0$（$120^\circ$ 池上 $Q=-1.7\times10^{-7}$ 而 $\|\sum_q\mu_qv_q\|=1.0035$，§1.3(c)）；$Q<0$ 时开邻域内 $J$ 严格下降。**第四支已删除**（第三轮把它单列，但它没有见证、且"由 $\delta_{\rm hull}$ 控制"在进入该 regime 时退化）；正确的补充是 (a) 的 scope 一句：$120^\circ$ 池上 $Q/\|\nabla J\|^2$ 的值域含 $0$（**一致 $c$ 不存在**），见 §1.3(a) 注。

**边界动力学（定理 1.4；第四轮重写）**：顶点附近 $\sigma_q=\Theta(\sqrt\varepsilon)$，正确的球面吹起（$\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$）给出横截流 $\frac{\mathrm dy}{\mathrm d\tau}=-\operatorname{diag}(y)(\operatorname{diag}(y)h-\langle y^2,h\rangle\mathbf 1)$ 与径向指数 $\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$，该推导对**任意 $|A|,K$** 成立（定理 13.10；$|A|=3$ 只是其推论）。据此得到：**$|A|=2$ 时符号律完全决定 $\omega$-极限**（定理 1.4(ii)）；**$e_a$ 被吸引的充分判据**是约化流在 $e_a$ 的图上有一个稳定平衡点 $y^\star$ 且 $\Lambda(y^\star)>0$，速率 $1-\pi_0\sim4/(\Lambda^2t^2)$（定理 1.4(iii)；**反向未证**，$|A|=3$ 时成立）；对 $120^\circ$ 反例，**从任意内点出发**都有 $\pi\to e_0$ **且** $1-\pi_0\sim139.400/t^2$（全单纯形，第十一轮）（定理 13.9′：$\omega$-极限部分**无欠账**——精确结式（内部无平衡点）、指标定理 $+$ P–B、边胚、结式 $+$ 精确 Sturm 的符号模式（真根/增根过滤用**有理平方根界**，第八轮已证书化）、引理 13.13′ 的三支穷尽；**速率 $139.400/t^2$ 在全单纯形上无条件成立**（定理 13.9″；角点由 M1 的引理 13.24 用 100 个有理区间盒证书化））。

**正性判据的结构性失效（新增，定理 13.7）**：$Q=\varepsilon^{3/2}\Psi_a(y)+O(\varepsilon^{5/2})$ 而 $\|\nabla J\|^2=\varepsilon^2G(y)+O(\varepsilon^3)$，故

$$
\frac{Q}{\|\nabla J\|^2}=\varepsilon^{-1/2}\frac{\Psi_a(y)}{G(y)}+O(1),\qquad \Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star).
$$

**因此若沿 $J$ 不减的轨迹逼近一个吸引顶点、并且 $\langle y^\star,\bar\delta\rangle>0$，则 $Q\ge c\|\nabla J\|^2$ 对每个 $c>0$ 自动成立**（注意是"若"不是"仅当"：$\langle y^\star,\bar\delta\rangle=0$ 且 $\mu<\Lambda/2$ 时比值同样 $\to+\infty$）：这个不等式刻画的是 $J$ 的单调性，不是极限点的位置，**任何只用它在顶点邻域内的局部信息的排除论证都不可能成立**（推论 13.7″/13.7‴）。**两个条件缺一不可**：$\Lambda>0$ 只说明顶点吸引，而 $\langle y^\star,\bar\delta\rangle$ 的符号是独立的——本文自己的 $120^\circ$ 池在**吸引顶点** $e_0$ 上 $\langle y^\star,\bar\delta\rangle=-1.853702$，实测 $Q/\|\nabla J\|^2\to-\infty$（$\varepsilon=10^{-8}$ 处 $-678.7$），见 §1.3 注 1.3′。第二轮据此声称的"正支排除次优顶点"因此不是"被反例推翻"，而是**机制上不可能成立**；字面的**全局**版仍是开放的**猜想 13.7‴′**（可操作形式：三张顶点图上 $\Psi_a\ge0$ $\Rightarrow$ 唯一吸引顶点最优；$3000$ 组随机池未找到反例）。

**安全证书（定理 1.5，新增）**：$S=\frac12(D_\sigma M+MD_\sigma)$ 经 $\cosh/\sinh$ 合同变换后满足 $S\succeq0\iff M-D_tMD_t\succeq0$（$t_q=\tanh(\xi_q-\bar\xi)$，$\|D_t\|_\infty=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$）。由此得到谱判据、Gershgorin 判据、$K=3$ 精确判据、单纯形上的余正定判据，以及随机球面方向下 $Q<0$ 的指数小概率界。

**真实成本（定理 2.1）**：per-prompt 归一化把 drift 幅度压到 $\Theta(\delta^p)$ 而单样本噪声保持 $\Theta(1)$，故分辨 drift 方向到常数角度需 $N=\Theta(\delta^{-2p})$ 个样本；同一实例上 constant-scale 归一化只需 $\Theta(1)$。**这是"样本均值的方差恒等式 + 角度分辨率"的合成，不是逐实例下界**（pool 已知时 $m$ 可直接算，零方差估计量存在）；van Trees 界只对 Gaussian **位置**模型成立。$\Delta$ 族的正确指数是 $N=\Theta(\Delta^{-2})$（第一轮的 $\Delta^{-4}$ 是口径混用）。

**迁移到样本 std（定理 3.7，新增）**：逐路径恒等式 $\langle g_q,\Pi r_q\rangle=\frac{w_q}{G}[\sum_i\pi_{a_i}x_i^2-\frac1G(\sum_ix_i)(\sum_i\pi_{a_i}x_i)]$，$\pi$ 均匀时 $=w_qs_q^2/|A|\ge0$（单 prompt 逐路径安全；**非均匀 $\pi$ 时可以为负**，反例 $-597/722$）。在"置换 $\times$ 缩放"结构下 $\mathbb E[g_q]=\kappa_Gv_q$、$\kappa_G>0$，故符号对**所有** $G$ 成立（把第一轮的数值升级为定理）。一般情形 $\mathbb E[g_q]=\frac{\Pi r_q}{\sigma_q}-\frac{\Pi(x_q^3)}{2G\sigma_q^3}+\frac{3\Pi r_q\operatorname{Var}_\pi(x_q^2)}{8G\sigma_q^5}+O(G^{-2})$，且存在 $G=3$ 的**精确有理反例**使 population 正、样本负。

**保留的精确结果**（§3）：镜像族上 $J$-progress $=\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$；平滑阶数律与两个**精确渐近常数** $C_G,C'_G$（$G=8,c=10$ 时 $C_8\in[0.9081,0.9170]$）；样本 std 的严格双边界；$K\ge3$ 的显式有理数反例与安全相图。

**无条件全局速率（定理 13.9″，M1 后）**：对 $120^\circ$ 池，**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 都有 $\pi(t)\to e_0$ 且 $1-\pi_0(t)\sim139.400/t^2$。这条**没有任何条件**：角点由引理 13.24 的 $100$ 个有理区间盒证书化（$\rho=y_2^{-2}\mathrm dy_2/\mathrm d\tau\ge\frac15$ 于 $[0,\frac1{16}]\times[0,\frac1{128}]$），不需要入射集、不需要额外假设。

**任意 $|A|\ge3$ 的 one-hot 族（定理 17.8-A/C）**：图上存在**唯一 $\Lambda>0$ 的**内部平衡点 $\iff\mu_a^2>\sum_{b\ne a}\mu_b^2$（闭式；对称情形还原 $\frac1{1+\sqrt{K-1}}$，$K=2$ 还原 $\frac12$；判据**不是**"存在平衡点"——$\Lambda<0$ 的平衡点可以在判据失败时存在，见 §17.8-A0），此时 $\Lambda=K\kappa_G\tilde\lambda>0$，且约化图上流有**显式 Lyapunov 函数** $\mathcal L=\sum_b(\frac{\mu_a}4y_b^2-\frac{\mu_b}3y_b^{3/2})$、$\dot{\mathcal L}=-\frac{\kappa_G}2[\sum y_bw_b^2-(\sum y_bw_b)^2]\le0$，故图上**无环**且从任意内点全局收敛到 $y^\star$；回到原流得局部收敛与速率 $4/(\Lambda^2t^2)$。

**one-hot 族上任意 $|A|\ge3$ 的反学习开锥（定理 17.8-D；**scope 诚实版**）**：设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则 (1) 原流**无内部平衡点**（定理 17.8-D1，4 行）；(2) **$\pi$-锥** $\mathcal B_a=\{\mu_a\pi_a\ge\mu_b\pi_b\ \forall b\}$ **正不变**（命题 17.8-B，判据是 $\iff$：$\mu_a=\max_b\mu_b$），给**持久性** $\pi_a\ge1/(1+\sum_b\mu_a/\mu_b)$，但**不是**盆地（\S17.8-B3 的锥内吸引平衡点）；(3) 收敛只到**局部**：$e_a$ 的盆地含相对邻域、速率 $4/(\Lambda_a^2t^2)$（17.8-C3）；(4) **$\sigma$ 侧的"开锥"** $\mathcal K_{\rm worst}=\{\sigma_a<\min_{b\ne a}\frac{\mu_b}{\mu_a}\sigma_b\}$ 上 $e_a$ 是**严格最差**动作，而相图与 $\sigma$ 无关——这是**命题 18.3′ 的重标定**（逐 prompt 正缩放是流的精确对称），**不是新动力学**。**因此本文的开锥 = one-hot 族 $+$ 任意 $|A|$ $+$ $\pi$ 侧局部盆地 $+$ $\sigma$ 侧重标定**；把 $\pi$-锥升级为盆地的 O-1 仍未证。

**$|A|=3$ 的整片盆地（定理 17.8-I，新增；对任意初值）**：one-hot、$r_q=\sigma_qe_q$、(H) 下，$\mu=(\frac12,\frac3{10},\frac15)$ 的显式证书给 $\varepsilon_1=s_{\max}^2=\mathbf{0.366025}$；**任意**内点 $\pi(0)$ 满足 $1-\pi_a(0)<\varepsilon_1$ 都有 $\pi(t)\to e_a$、$1-\pi_a(t)\sim4/(\Lambda(y^\star)^2t^2)$。证明不用 P–B、不用锥、不用管，**也不是用 $\dot{\mathcal L}\le0$**（那条对任何 $\varepsilon>0$ 都假：$\varepsilon$ 的余项在 $y^\star$ 附近压过 $\Phi^2$，`review-r15` 用 $\varepsilon=0.1,y=0.61$ 给出 $+8.98\times10^{-8}$）。用的是两条**积分**事实：$\dot\varepsilon_\tau=-\varepsilon g$（由 $\mathrm d\tau=\sqrt\varepsilon\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g$；$g\ge0.087$ 由 $256\times400$ 盒的区间证书给出）给 $\varepsilon\le\varepsilon_0e^{-g_0\tau}$、$\int\varepsilon\,d\tau<\infty$；余项 $O(\varepsilon)$ 有界，故 $\int y(1-y)\Phi^2d\tau<\infty$，于是 $\Phi(y(\tau))\to0$、$y\to y^\star$；速率由 $\frac{d}{dt}\varepsilon^{-1/2}\to\frac12\Lambda(y^\star)$ 给出。**任意 $|A|=K\ge3$、任意 $(\mathrm H_\Lambda)$ 池**（$(H4)$ 是它的手算充分条件）：$\{1-\pi_a<\varepsilon_1(\mu)\}$ 整片是盆地，速率 $4/\Lambda(y^\star)^2t^2$，$\varepsilon_1(\mu)$ 显式（定理 20-A/20-B，单一假设；$\Lambda_0$ 用 $\sqrt{1.05}$ 的解析界，**零数值常数**）。**$(H)$ 本身不够**：命题 20-C 给出认证反例（$(H)$ 余量 $0.76\%$ 却有 $\Lambda<0$ 的点，$\varepsilon$ 先涨 $6.3\%$）；换成 $(\mathrm H_\Lambda)$ 至多损失 $1.6\%$ 的 $(H)$ 区域。$120^\circ$ 池的 13.9″ 也是任意初值，但它只覆盖一个池。

**阅读顺序**：§10 的主张按"族 → 一般判据 → 定量高潮"排；若只读一条，读定理 17.8-I（$|A|=3$ 的整片盆地，$\varepsilon<0.366025$）。

**明确不声称**：(a) 任何 minimax 或信息论最优性；(b) 逐实例的估计下界（§2）；(c) "全局收敛到 $J^*$"（只有单调 + 驻定 + 定理 1.4 的部分边界结论 + $|A|=3$ 的三支分类 13.15′ 与可判定判据 13.15″；第三支"退化边内点"确实会发生，命题 13.18）；(d) "样本 std 与 population std 恒同号"（有 $G=3$ 反例）；(e) 对"标准 RLVR 二值 one-hot reward"的结论（需要 $K=|A|$）；(f) global-std 在实践中更优。

---

## 1. 主定理：符号律与三分

### 1.1 设定与记号

有限动作集 $A$（$|A|=A$），$K$ 个 prompt，混合权重 $\mu\in\Delta_K$，共享 tabular softmax 策略 $\pi_\theta(a)=e^{\theta_a}/\sum_be^{\theta_b}$，奖励向量 $r_q\in\mathbb R^A$，目标 $J(\theta)=\sum_q\mu_qJ_q(\theta)$、$J_q=\pi_\theta^\top r_q$。记 $D=\operatorname{diag}(\pi)$、$\Pi=D-\pi\pi^\top$（Fisher 信息矩阵）、$\bar r_q=\pi^\top r_q$、$\tilde r_q=r_q-\bar r_q\mathbf 1$、$\sigma_q=\|\tilde r_q\|_\pi=(\sum_a\pi_a\tilde r_q(a)^2)^{1/2}=\mathrm{sd}_\pi(r_q)$、$v_q=\tilde r_q/\sigma_q$（故 $\|v_q\|_\pi=1$）。对 $k=1,2$ 记 $\langle x,y\rangle_{\pi^k}=\sum_a\pi_a^kx(a)y(a)$。

估计量：每 prompt 采 $G$ 个动作，$g_q=\frac1G\sum_i(R_{q,i}-\bar R_q)w_qS_{q,i}$、$g=\sum_q\mu_qg_q$、$S_{q,i}=e_{a_{q,i}}-\pi$。**权重类**：$w_q>0$ 与当前群组无关（$\theta$ 的函数或只依赖独立 pilot/历史）。**population per-prompt std** 指 $w_q=1/\sigma_q$。样本 std（$w_q=1/s_q$）不属定理 1.1 的权重类，见 §3.7 与 §6。

$\mathrm dJ/\mathrm dH:=\nabla_\theta J\cdot\mathbb E[g]$ 是 $\theta$ 坐标下的**欧氏**配对（$=\dot J$ 沿 ODE $\dot\theta=\mathbb E[g]$），无歧义。

### 1.2 定理 1.1（符号律，`proof/11` 定理 11.3）

**引理（进度恒等式）** $\mathbb E[g_q\mid\theta]=(1-1/G)w_q\Pi r_q$；对 $w_q=1/\sigma_q$，

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\sigma_q\langle v_q,v_r\rangle_{\pi^2} =\Bigl(1-\frac1G\Bigr)\bigl\langle\bar r,\bar v\bigr\rangle_{\pi^2}, \qquad \bar r=\sum_q\mu_q\sigma_qv_q,\ \bar v=\sum_q\mu_qv_q .
$$

记 $M_{qr}=\langle v_q,v_r\rangle_{\pi^2}$（对称半正定）、$m_q=M_{qq}\in(0,1]$。

**(i) 等尺度** 若 $\sigma_q\equiv\sigma$，则对任意 $\mu,\pi,\theta$

$$
\frac{\mathrm dJ}{\mathrm dH}=\frac{\sigma}{1-1/G}\bigl\|\mathbb E[g]\bigr\|^2\ge0,
$$

等号 $\iff\mathbb E[g]=0\iff\nabla J=0$；且 $\mathbb E[g]=(1-1/G)\nabla J/\sigma$，即 per-prompt 归一化 $\equiv$ global 归一化。

**(ii) $K=2$** 令 $A_q=\mu_q\sigma_q\sqrt{m_q}$。则

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\bigl[\mu_1^2\sigma_1m_1+\mu_2^2\sigma_2m_2+\mu_1\mu_2(\sigma_1+\sigma_2)M_{12}\bigr] \ \ge\ \Bigl(1-\frac1G\Bigr)\frac{(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)}{\sigma_1\sigma_2},
$$

等号 $\iff M_{12}=-\sqrt{m_1m_2}$（$\pi^2$ 度量下精确对径）。故 $(A_1-A_2)(A_1\sigma_2-A_2\sigma_1)\ge0$（"$\mu$ 与 $\mu\sigma$ 同序"）$\Rightarrow$ 非负，与方向无关；反序时

$$
\frac{\mathrm dJ}{\mathrm dH}<0\iff M_{12}<-T,\qquad T=\frac{\mu_1^2\sigma_1m_1+\mu_2^2\sigma_2m_2}{\mu_1\mu_2(\sigma_1+\sigma_2)}\in\bigl(0,\sqrt{m_1m_2}\bigr).
$$

即负性 $=$ 反序 $+$ 近对径。等尺度时 $T\ge\sqrt{m_1m_2}$，判据空。

**(iii) $K\ge3$ 的开集** 见定理 1.3。

**(iv) 等角池的闭式判据（$\pi$ 均匀，$K\le|A|$）** 若 $\langle v_q,v_r\rangle_\pi=-\frac1{K-1}$（$q\ne r$），则

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\frac{K}{(K-1)|A|}\sum_q\mu_q\sigma_q\Bigl(\mu_q-\frac1K\Bigr),
$$

故 $\operatorname{sgn}Q=\operatorname{sgn}\sum_q\mu_q\sigma_q(\mu_q-\frac1K)$；负集是 $\Delta_K$ 中由一条二次不等式给出的显式开区域。写 $\mu_q=\frac1K+\delta_q$（$\sum\delta_q=0$）则 $\sum_q\mu_q\sigma_q(\mu_q-\frac1K)=\frac1K\sum_q\sigma_q\delta_q+\sum_q\sigma_q\delta_q^2$：**负性需要"$\delta$ 与 $\sigma$ 反相关"强到压过永远为正的二次项**。

$K=2$（对径）退化为推论 1.4 的缺陷律；$K=3$、$120^\circ$ 给出 $Q=-\frac{29}{100}(1-\frac1G)$。

**证明**：见 `proof/11` 引理 11.2 与定理 11.3。三行：(1) 由 baseline 恒等式 $\mathbb E[(R_i-\bar R_{-i})S_i\mid\text{其余}]=\Pi r_q$，得 $\mathbb E[g_q]=(1-1/G)w_q\Pi r_q$；(2) 取点积并用 $(Dx)\cdot(Dy)=\langle x,y\rangle_{\pi^2}$；(3) 对 $K=2$ 用 $|M_{12}|\le\sqrt{m_1m_2}$ 配方。$\square$

**注 1.1'（三种内积约定，务必区分）** 同一个数有三种写法：(1) 本文：$\sigma_q=\mathrm{sd}$、配对 $\langle\cdot,\cdot\rangle_{\pi^2}$、对角元 $m_q$；(2) 梯度范数**归一化**：$\sigma'_q=\|\Pi r_q\|_\pi$、配对 $\langle\cdot,\cdot\rangle_\pi$、对角元 $1$——这是**另一个估计量**（按 $1/\sigma'_q$ 而非 $1/\mathrm{sd}_\pi$ 加权），只在 $\pi$ 均匀时与 (1) 只差常数因子（$\sigma_q=A\sigma'_q$、$\langle\cdot,\cdot\rangle_{\pi^2}=A^{-1}\langle\cdot,\cdot\rangle_\pi$）；(3) 混合写法（`review-r1` §7）：用 $\sigma'_q$ 作尺度但把 $\langle\nabla J,\mathbb E[g]\rangle_\pi$ 称为内积——$\pi$ 均匀时它 $=\mathrm dJ/\mathrm dH/|A|$，与 (1) 差因子 $|A|$（同号）。**本文一律用 (1)**；$\pi$ 非均匀时只有 (1) 对应实际算法。

### 1.3 定理 1.2（**三分** $+$ 一项 scope；`proof/11` 定理 11.4；第四轮删掉"第四支"）

设 $F(\theta)=\mathbb E[g\mid\theta]$（population），$J^*=\max_a\bar r(a)$（bandit 全局最优）。

**(a) 正性 $\Rightarrow$ 单调 + 驻定** 若 $Q_\theta(\mu)\ge c\|\nabla_\theta J\|^2$ 对所有 $\theta$ 成立（$c>0$），则

1. $J(\pi(t))$ 单调不减，$\int_0^\infty\|\nabla J\|^2\mathrm dt\le(J^*-J_0)/c$；
2. $\|\nabla J(\theta(t))\|\to0$（Barbalat），$\omega$-极限集中每点 $\nabla J=0$；
3. bandit 的 interior 点 $\nabla J=0\iff\bar r$ 常数 $\iff J=J^*$。故在 $\pi_{\min}\ge\varepsilon_0>0$ 的轨迹段上 $J\to J^*$，且 $J^*-J\le\|\nabla J\|/\varepsilon_0$（欧氏范数）；
4. **Euler 离散（两项界；修正）** 设 $L_F$ 是 $\|\nabla^2J\|$ 与 $\mathrm{Lip}(F)$ 的公共上界、$\bar B=\sup\|F\|$。则

$$
\min_{n<N}\|\nabla J_n\|^2\ \le\ \frac{J^*-J_0}{c\,H_N}+\underbrace{\frac{\eta L_F\bar B^2}{2c}}_{\text{噪声地板}},\qquad H_N=N\eta .
$$

**第二项不能丢**：固定 $\eta$ 时迭代停在 $\|\nabla J_n\|=O(\sqrt\eta)$ 的邻域。若额外有 $\|F\|\le C\|\nabla J\|$（**等尺度时自动成立**：$F=(1-\frac1G)\nabla J/\sigma$），则第二项并入第一项，$\min_n\|\nabla J_n\|^2\le(J^*-J_0)/(c'H_N)$，$c'=c-\eta L_FC^2/2$。（第一轮写"$\|F\|\le1\Rightarrow J_{n+1}\ge J_n+\frac{c\eta}2\|\nabla J_n\|^2$"是**错的**；第二轮的 $\eta\le c/(2L_F)$ 这个假设在修正后的推导里**用不到**，第三轮删掉。）

**(b) 负性 $\Rightarrow$ 开邻域反学习** 若 $Q_{\theta_0}(\mu)<0$，则存在开邻域 $U\ni\theta_0$ 使 $\nabla J\cdot F<0$ 于 $U$；只要 $\theta(t)\in U$，$J(\pi(t))$ 严格下降。随机算法下 $\mathbb E[J_{n+1}-J_n\mid\theta_n]=\eta Q_{\theta_n}+O(\eta^2)$。

**(c) $Q=0$ 这一支：$\dot J=0$ 但一般**不**停滞（第三轮修正）**

1. $Q>0$：$J$ 沿流局部严格增；
2. $Q=0$：$\dot J=0$（该瞬间 $J$ 不动），但**策略仍在动**——只有 $\mathbb E[g]=0$ 才是精确停滞。精确判据仍是 $\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}$（推论 3.0），此时 $Q\equiv0$ 而 $\nabla J$ 可非零：这正是旧主结果（精确零 drift）。**第二轮把它写成「$Q\equiv0$ 时精确停滞」是错的**：$120^\circ$ 池上取 $\mu=(0.718224,\,0.169066,\,0.112711)$ 得 $Q=-1.7\times10^{-7}\approx0$ 而 $\|\sum_q\mu_qv_q\|=1.0035\ne0$（`experiments/r3_checks.py` §J），即 $J$ 不动而策略在动，下一时刻 $J$ 就离开该水平集；
3. $Q<0$：$J$ 沿流局部严格减。

**第四支已删除（第四轮）**：第三轮把"$Q>0$ 但 $\inf_\theta Q/\|\nabla J\|^2=0$"单列为第四支，并说它"由 $\delta_{\rm hull}$ 控制"。**删掉的两个理由**：(a) 它没有见证——论文给的 $120^\circ$ 点是 $Q=-1.7\times10^{-7}$（**负**的），见证的是第三支；(b) "增速 $\ge(1-\frac1G)\pi_{\min}\delta_{\rm hull}\|\bar\delta\|_{\pi^2}|\cos\phi|$"在进入该 regime 时右端 $\propto\delta_{\rm hull}\to0$，所以它没有量化任何东西。正确的说法是注 1.3″：在 $120^\circ$ 池上一致 $c$ **不存在**（比值值域含 $0$，且如 §1.6(iii) 所示负值出现在一个**内部开集**上）。

**三支是否闭合**：作为**实数符号**的划分，$Q>0$/$Q=0$/$Q<0$ 闭合；作为**动力学分类**，"$Q>0$ 但比值退化到 $0$"落在 (a) 的 scope 之外（一致 $c$ 不存在），第四轮不再称它为"支"。

**注 1.3′（正支"局部失明"；`proof/13` 定理 13.7、推论 13.7″/13.7‴；**第五轮修正**）** 第二轮在此处写「$Q\ge c\|\nabla J\|^2$ 时轨迹不收敛到严格次优顶点」（旧定理 13.6）。第三轮撤回它，第四轮给出的理由是"该假设在每个吸引顶点附近自动成立"——**这句话本身是错的**（缺一个假设），第五轮改正。精确地说（定理 13.7），沿一条收敛到 $e_a$ 的轨迹，$Q=\varepsilon^{3/2}\Psi_a(y)+O(\varepsilon^{5/2})$、$\|\nabla J\|^2=\varepsilon^2G(y)+O(\varepsilon^3)$，且在约化流平衡点 $y^\star$ 上

$$
\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\,\Lambda(y^\star),\qquad\text{故}\qquad \frac{Q}{\|\nabla J\|^2}=\varepsilon^{-1/2}\frac{\Psi_a(y)}{G(y)}+O(1).
$$

**两个因子都要正。** 设 $Q\ge0$ 沿轨迹、$\Lambda(y^\star)>0$、$G(y^\star)>0$，则 $J$ 不减迫使 $\langle y^\star,\bar\delta\rangle\ge0$；**若 $>0$** 则比值 $\to+\infty$，于是对每个 $c>0$ 有 $Q\ge c\|\nabla J\|^2$ 于轨迹的某尾邻域；**若 $=0$**（余维 1、可达，`review-r5.md` §2.2 给出 $\Lambda=0.091911$ 的例子）则主项消失，比值的极限由 $y$ 的收敛速率与 $\Lambda$ 竞争决定，可为 $0$、有限或 $+\infty$——这不是定理 13.7 能回答的。

**$\Lambda>0$ 单独不够：本文自己的实例就是反例。** §1.4 的 $120^\circ$ 池在**吸引顶点** $e_0$ 上 $y^\star=0.7085777967$、$\Lambda(y^\star)=+0.1693942176>0$，但 $\langle y^\star,\bar\delta\rangle=-1.853702$、$\Psi_a(y^\star)=-0.31400643$，故 $Q/\|\nabla J\|^2\to-\infty$（$\varepsilon=10^{-2}/10^{-4}/10^{-6}/10^{-8}$ 处依次 $-0.68/-6.79/-67.87/-678.67$；`experiments/r5_checks.py` §A）。所以旧措辞"每个吸引顶点附近 $Q\ge c\|\nabla J\|^2$ 自动成立"是**假**的。

**由此得到的正确结论**：任何**只用该不等式在顶点邻域内的局部信息**来排除严格次优顶点的论证必然失败（推论 13.7‴）——因为在 $\langle y^\star,\bar\delta\rangle>0$ 的吸引顶点近旁它自动成立、在 $\langle y^\star,\bar\delta\rangle<0$ 的吸引顶点近旁它反向成立，故它不能区分顶点的最优性。**这与猜想 13.7‴′（全局一致常数是否存在）是两件事**，第四轮把二者写成互斥的两句是错的。旧证明另有两处独立错误（梯度下界方向、末步代数方向），一句话见 §1.6(iii)。

**注 1.3″（一致 $c$ 不存在：第四支删除后的正确补充）** 由 $Q=\langle\nabla J,\mathbb E[g]\rangle\le\|\nabla J\|\|\mathbb E[g]\|$ 得 $Q/\|\nabla J\|^2\le\|\mathbb E[g]\|/\|\nabla J\|$，故在零 drift 集附近比值必然退化；$120^\circ$ 池上 $Q/\|\nabla J\|^2$ 的值域含 $0$（并且如 §1.6(iii) 所示，负值出现在一个**内部开集**上），所以定理 1.2(a) 的一致常数 $c$ 在该 pool 上**不存在**。第三轮把这个现象单列为"第四支"，但它没有见证（那个 $Q=-1.7\times10^{-7}$ 的点见证的是第三支），且"增速由 $\delta_{\rm hull}$ 控制"在进入该 regime 时右端 $\propto\delta_{\rm hull}\to0$ 恰好退化；第四轮删除该支，只保留这一句 scope。

**注 1.2'（这条定理"接"了什么）** $\langle\nabla J,F\rangle\ge c\|\nabla J\|^2$ 就是 Bertsekas 的 **gradient-related** 条件，也是 tabular softmax PG 全局收敛分析里唯一的几何条件（Mei–Xiao–Szepesvári 2020；Agarwal–Kakade–Lee–Mahajan 2021 第 5 章）。本文的贡献不是新收敛定理，而是：常数 $c$ 恰是符号律二次型的下界；bandit 的 interior 无伪稳定点，故单调性在 interior 直接给全局最优；等尺度时 $c=(1-1/G)/\sigma$ 显式（注 1.2''）。**边界情形**：$|A|=2$ 有完整刻画（定理 1.4(ii)）；$e_a$ 的吸引由约化流判据给出（定理 1.4(iii)）；非顶点边界极限仍未排除（§6 第 2 条）。

**注 1.2''（(a) 何时成立）** 等尺度是充分条件：$c=(1-1/G)/\sigma$。尺度异质时 (a) 可能失效——定理 1.3 的实例在 $\theta=0$ 处 $Q<0$。因此 (a)(b) 两支都非空。

### 1.4 定理 1.3（显式实例与有限 $G$ 稳健性）

**数据**：$|A|=3$、$\pi$ 均匀、$\mu=(1/2,3/10,1/5)$、三方向 $v_1=\sqrt{3/2}(1,-1,0)$、$v_2=\sqrt{3/2}(0,1,-1)$、$v_3=\sqrt{3/2}(-1,0,1)$（两两 $\langle v_q,v_r\rangle_\pi=-1/2$，即 $120^\circ$），奖励 $r_q\propto v_q$ 取

$$
r_1=(3.674,-3.674,0),\quad r_2=(0,3.674,-3.674),\quad r_3=(-36.74,0,36.74),
$$

即标准差 $\sigma=(3,3,30)$、梯度范数 $\sigma'=(\|\Pi r_q\|_\pi)=(1,1,10)$。（`review-r1` §7 写的 $\sigma=(1,1,10)$ 就是这个 $\sigma'$，它称其为 "population per-prompt std"；真正的 std 是 $3\sigma'$，见注 1.1'。）

**结论**（population，$1-1/G=1$；写法 (2) 的算术，全部为有理数）：

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\Bigl[\underbrace{0.74}_{\sum\mu_q^2\sigma'_q}-\underbrace{1.03}_{\frac12\sum_{q\ne r}\mu_q\mu_r\sigma'_q}\Bigr]=-\frac{29}{100}\Bigl(1-\frac1G\Bigr),
$$

$$
\nabla J=(-1.8371,-0.2449,2.0821),\quad \mathbb E[g]=(0.1225,-0.0816,-0.0408),\quad \langle\nabla J,\mathbb E[g]\rangle_\pi=-\frac{29}{300},
$$

$$
\cos_\pi=-0.6811,\qquad \angle=132.93^\circ,\qquad J^*=6.2462,\ J_{\min}=-5.5114,\ \arg\min_a\bar r(a)=0 .
$$

**开性**：$Q$ 是 $(\mu,v,\sigma)$ 的多项式，$-\frac{29}{100}<0$ 严格，故含开邻域；数值上 $|\delta\mu|_\infty\le1/20$ 内 $Q\in[-0.3125,-0.1025]$ 全负。

**有限 $G$ / 平滑的稳健性**（样本 std、$\delta=0$；**数字由 `experiments/r3_checks.py` §C 直接生成**）：$\mathrm dJ/\mathrm dH$ 在 $G=2,3,4,6,8,10,16,32$ 依次为

$$
-0.157856,\ -0.213273,\ -0.237843,\ -0.258560,\ -0.267423,\ -0.272354,\ -0.279318,\ -0.284787
$$

（$\sigma=(3,3,30)$ 尺度；有理数区间算术，另用 $3^G$ 有序元组枚举独立复核 $G\le6$。population 值 $-0.29$，$G=10$ 差 $6\%$；$\delta=10^{-2},10^{-3}$ 的加法/二次平滑下均为负）。**符号对所有 $G$ 成立是定理**（定理 3.7(ii)）：这些奖励满足"置换 $\times$ 缩放"结构，故 $\mathbb E[g_q]=\kappa_Gv_q$、$\kappa_G>0$，且 $\cos_\pi\equiv-0.6810815$ 与 $G$ 无关。population ODE 数值（第三轮重跑 $\theta$-流）：$t=100.437$ 时 $\pi=(0.992514385,0.004612066,0.002873549)$、$J=-1.48480896$，$\pi\to e_0$ 而 $e_0$ 是**最差**动作；**「$J$ 单调」不作为一般陈述**（$Q$ 在 $\{1,2\}$ 边附近为正，§1.6(v)）；$1-\pi_0(t)\sim139.4/t^2$ 的**全单纯形**版本是**无条件定理**（13.9″；角点由引理 13.24 的区间证书给出，§1.6(v)、`proof/13` §13.9.4–§13.9.5）。

**修正记录（第三轮：一次可复现性事故）** 第二轮这三处（本节、`proof/11` §11.5.3、`proof/15` §15.5'）的表里 $G=3,4,6,10$ 写错了 $10^{-5}$ 量级（$-0.213263,-0.237845,-0.258546,-0.272360$），并且写了"与 `review-r2.md` 逐位一致"——**这句话是假的**（$4,6,10$ 都不一致，`review-r2.md` 的数反而是对的），而项目自带脚本 `r2_checks.py` 跑出来的就是正确的数。原因是**手抄**，不是算法。第三轮的规矩：表格数字必须由脚本 stdout 生成并粘贴，脚本能从零复跑（`experiments/r3_checks.py` 只用 `fractions` 与 `math.isqrt`）。第一轮那个 $G=6=-0.258628$ 的 bug（浮点判据 `abs(m2)==0` 失效）已由精确算术消除。

**与 `review-r1` §7 的差异（核对结果）**：其 §7 打印的 $b_1,b_2$ 坐标并不实现声称的 $120^\circ$ Gram（实测 $\langle b_1,b_2\rangle_\pi=0$ 而非 $-1/2$）；但其数值结论（$-0.29$、$\cos=-0.68$、$133^\circ$）对应抽象 Gram $M_{qr}=-1/2$，我独立复算完全一致。另：§2.3 的"population $-0.29$ vs $G=10$ 的 $-0.091$，差 3 倍且收敛极慢"是**口径混用**——两者相差因子 $|A|=3$（写法 (1) vs (3)），同一口径下 $G=10$ 只差 $6\%$，且收敛为 $O(1/G)$。详见 `proof/11` §11.5.4。

### 1.5 推论 1.4（$|A|=2$ 缺陷律：退化特例）

$|A|=2$ 时 $v_q\in\{\pm e\}$，故 $M_{12}=\varepsilon m$（$\varepsilon=\pm1$，$m=m_1=m_2$），定理 1.1(ii) 取等号：

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)m\bigl(\mu_1\sigma_1+\varepsilon\mu_2\sigma_2\bigr)\bigl(\mu_1+\varepsilon\mu_2\bigr).
$$

- **反序/镜像（$\varepsilon=-1$）**：$\mathrm dJ/\mathrm dH=(1-1/G)m(\mu_1\sigma_1-\mu_2\sigma_2)(\mu_1-\mu_2)$，故负性 $\iff(\mu_1-\mu_2)(\mu_1\sigma_1-\mu_2\sigma_2)<0$。配一般权重 $w_q$ 并把 $\sigma_q$ 换成 $w_q\sigma_q$，即旧稿定理 3.3 的缺陷律

$$
\mathbb E[g]=\Bigl(1-\frac1G\Bigr)\frac{D}{B}\nabla J,\qquad D=\mu_1w_1\sigma_1-\mu_2w_2\sigma_2,\quad B=\mu_1\sigma_1-\mu_2\sigma_2 ,
$$

  以及旧稿 3.3(7)：$w_q=1/\sigma_q$ 时 $\kappa>0\iff(\mu_1-\mu_2)(\mu_1-\mu_2c)>0$（$c=\sigma_2/\sigma_1>1$），即 $1<\mu_1/\mu_2<c$ 时 $\kappa<0$、$J$ 下降。
- **同序（$\varepsilon=+1$）**：恒正。

**注 1.5''（零 drift 集的余维：$K\ge|A|$ 时它是**开集**，不是薄集）** 第一轮在 `proof/11` 注 11.3' 里写"精确零 drift 是余维 $\ge K-2$ 的薄集"，**这是错的**（审稿人 P0-4③ 指出，成立）。由推论 3.0，零 drift 集 $=\{0\in\operatorname{conv}\{v_q\}\}$。把 $(v_q)$ 看作 $(\mathcal S^{A-2})^K$ 上的点（维数 $K(A-2)$），条件"存在 $\mu\in\Delta_K^\circ$ 使 $\sum_q\mu_qv_q=0$"的余维是

$$
(A-1)-(K-1)=A-K .
$$

故 **$K<A$ 时是薄集**（$K=2$ 退化为 $v_2=-v_1$，余维 $A-2$，即镜像/负仿射族），**$K\ge A$ 时是开条件**（$0\in\operatorname{int}\operatorname{conv}\{v_q\}$ 稳定于小扰动）。$K=|A|$ 的 one-hot 族就是内部点。**这一条对本文有利**：旧缺陷律比第一轮说的更重要，真正薄的只有 $K<A$ 的零 drift 集与负仿射族（后者在奖励参数中余维 $K-2$）。三个象限互不包含（§1.7 的 (S3)）。

**注 1.5'（三个必须修掉的表述错误，`review-r1` §6）**

1. **"$K=2$ 无条件正向"** 与旧稿 3.3(7)/8.5u 直接矛盾。正确表述：**平衡镜像 $+$ 平滑下** $|A|=2$ 无条件正向；**一般** $|A|=2$ 池的符号是 $(\mu_0-\mu_1)(\mu_0\sigma_0-\mu_1\sigma_1)$，可为负。本文用推论 1.4 统一，不再有"主结果"式表述。
2. **"标准 RLVR 的二值 one-hot reward"**：旧稿 8.5z/8.5ab 的构造依赖 $K=|A|$（每个 prompt 给一个不同动作的 one-hot），而 RLVR 的 $|A|$ 是可能回复数（天文数字），$K=|A|$ 不可实现。**已改写**为"$K=|A|$ 的 one-hot 族"。可保留的普遍陈述是零 drift 判据 $\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}$（推论 3.0，任意 $K,|A|$），它的非空性只需该 one-hot 族作为见证。
3. **"minimax 最优性"**（旧 4.1x/8.5ab、4.1ai/8.5am）**不是 minimax**，且只在 $K=|A|$ 族；该提法已从全文删除，条目移入 `proof/99-archive.md` §E。方法论教训：对称池上"MSE minimax 设计"取 $m=0$，即"最优设计恰好是永不前进的设计"——这不是算法的胜利，而是用梯度 MSE 当设计准则的失败。

### 1.6 定理 1.4（边界动力学：吹起、$|A|=2$ 的完整刻画、顶点吸引判据；`proof/13`；**第四轮重写**）

> **记号（投稿前统一）**：本节的 $\Lambda$ 是**径向**指数 $\Lambda(y)=g(0,\cdot)=\kappa_G\langle y(1+y),h\rangle$，**不是**横截的 $\tilde\lambda$；$\Lambda=3\kappa_G\tilde\lambda$ 只在平衡点成立。见 §17.8.6 的 (T2b′) 与 §17.2 的注。

**(i) 顶点附近的正确阶数与横截流（命题 13.2 / 定理 13.10）** 记 $\varepsilon=1-\pi_0$、$y_b=\pi_b/\varepsilon$、$\Delta_{q,b}=r_q(0)-r_q(b)$、$s_q(y)=(\sum_by_b\Delta_{q,b}^2)^{1/2}$。则 $\sigma_q=\sqrt\varepsilon s_q(y)(1+O(\varepsilon))$，且令 $\mathrm d\tau=\varepsilon^{1/2}\mathrm dt$ 后

$$
\frac{\mathrm dy}{\mathrm d\tau}=-\operatorname{diag}(y)\bigl(\operatorname{diag}(y)h(y)-\langle y^2,h\rangle\mathbf 1\bigr)+O(\varepsilon),\qquad \frac{\mathrm d\log\varepsilon}{\mathrm d\tau}=-\Lambda(y)+O(\sqrt\varepsilon),
$$

其中 $h_b=(1-\frac1G)\sum_q\mu_q\Delta_{q,b}/s_q(y)$、$\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$。**这条推导对任意 $|A|,K$ 成立**（第四轮把它写成定理 13.10；$|A|=3$ 只是横截流恰好一维的推论）。**这不是 replicator 流**（数值判据：$\mathrm dy_1/\mathrm d\tau$ 的真值 $+0.09540916$、本文 $+0.09540916$、replicator $-0.18693675$）。径向速率给出**多项式收敛**：若 $y(t)\to y^\star$ 且 $\Lambda(y^\star)>0$，则 $1-\pi_0(t)\sim4/(\Lambda(y^\star)^2t^2)$。

**(ii) $|A|=2$：符号律完全决定 $\omega$-极限（定理 13.5）** $F\propto(\sum_q\mu_qs_q)w$，

$$
Q=\Bigl(1-\frac1G\Bigr)m\Bigl(\sum_q\mu_qs_q\Bigr)\Bigl(\sum_q\mu_q\sigma_qs_q\Bigr),\qquad m=2\pi_1\pi_2,
$$

$\operatorname{sgn}Q$ 沿整条轨迹恒定，且 $Q>0\iff$ 极限是最优顶点、$Q<0\iff$ 极限是**最差**顶点、$Q\equiv0\iff$ 精确停滞。**不需要任何边界分析。**

**(iii) 顶点吸引判据（定理 13.4，只证了 $\Longleftarrow$）** $\Lambda(y^\star)>0$ 且 $y^\star$ 稳定 $\Rightarrow$ $e_a$ 吸引；若 $\Lambda(y^\star)<0$ 则 $\varepsilon$ 在 $\tau$ 中不减、$e_a$ 不吸引。**反向（吸引 $\Rightarrow$ 稳定 $+\Lambda>0$）未证**：第三轮写成 $\iff$ 是 overclaim（`review-r4.md` §2.4）；$|A|=3$ 时反向成立（一维单调性），$|A|\ge4$ 时未知。

**撤回旧定理 13.6，但理由换了（第四轮）** 第二轮写「正支（$Q\ge c\|\nabla J\|^2$）下轨迹不收敛到严格次优顶点」。第三轮说"陈述本身为假，有反例"。**正确的版本是定理 13.7（`proof/13` §13.5.1）**：沿收敛到 $e_a$ 的轨迹

$$
\frac{Q}{\|\nabla J\|^2}=\varepsilon^{-1/2}\frac{\Psi_a(y)}{G(y)}+O(1),\qquad \Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\,\Lambda(y^\star),
$$

其中 $\Psi_a(y)=\langle y,\bar\delta\rangle\bar h+\sum_by_b^2\bar\delta_bh_b$、$G(y)=\langle y,\bar\delta\rangle^2+\sum_by_b^2\bar\delta_b^2$。**所以若 $J$ 沿轨迹不减且 $\Lambda(y^\star)>0$，该比值 $\to+\infty$：$Q\ge c\|\nabla J\|^2$ 对每个 $c>0$ 在吸引顶点附近自动成立，无论顶点最优与否**（推论 13.7″）。于是"用这条不等式排除次优顶点"**在结构上不可能成立，不需要反例**（推论 13.7‴）。**数值实例 13.6′（不是定理）**：$|A|=3$、$K=3$、$G=3$、$\mu=(0.2285926,0.28244853,0.48895887)$、$r_1=(-1,1,1)$、$r_2=(3,-4,2)$、$r_3=(-1,2,-4)$，$\bar r=(0.12979412,0.07671622,-1.16234582)$，从 $\pi(0)=(0.4,0.3,0.3)$ 出发 $\pi(t)\to e_1$（严格次优，gap $=0.05307790$），$J$ 从 $-0.27377$ 单调升到 $0.07671622$，沿轨迹 $Q/\|\nabla J\|^2$ 的**下确界 $=0.20825$（在 $t=0$ 取到）、上确界 $=+\infty$**（第三轮写成 $48.12$ 是把某采样时刻的极大当成了上确界）。机制：$e_1$ 图有稳定平衡 $y^\star=0.532355750024$、$\Lambda(y^\star)=0.348096622389>0$、速率 $33.011129/t^2$。

**同一实例的两个"读数"必须分开（第四轮修正）**：(a) **沿轨迹**成立（下确界 $0.20825$，由上面的定理 13.7 在顶点处发散）；(b) **字面的全局版不成立**，因为 $Q/\|\nabla J\|^2$ 的**负集是 $\operatorname{int}\Delta_3$ 的一个开子集**：内部网格 $n=150$ 的最小值 $-8.348410$（在 $(0.33333,0.66,0.00667)$）、$n=400$ 的 $-14.867758$、$n=800$ 的 $-21.427708$（$(0.055,0.94375,0.00125)$），在 $(0.245,0.75,0.005)$ 处 $-10.040577$ 且其 $10^{-3}$ 邻域全负；边上的值是 $-77.48$。**第三轮原文写"负集只在 $\pi_2=0$ 这条边上（零测）"是错的，被它自己脚本的上一行输出反证**（`review-r4.md` §2.3、`proof/13` §13.5.2b）。**所以 13.6′ 只是 trajectory-wise 的数值实例；字面的全局版既未证明也未反证，本轮写成猜想 13.7‴′**（可操作形式：三张顶点图上 $\Psi_a\ge0$ $\Rightarrow$ 唯一吸引顶点最优；$3000$ 组随机池未找到反例，所有近失都退化，$y^\star\to0/1$）。

**(iv) $120^\circ$ 实例：** 三个顶点图的约化流全部算出（`experiments/r4_checks.py` §E4）：

| 顶点 | 内部平衡点 | $\varphi$ 的符号 | $\Lambda$ | 结论 |
|---|---|---|---|---|
| $e_0$ | $y^\star=0.7085777967$，$g'=-0.03340870$（稳定；真 $\varphi'=+0.161789$） | $+$ 于 $(0,y^\star)$，$-$ 于 $(y^\star,1)$ | $\Lambda(y^\star)=0.1693942176>0$ | **吸引**，速率 $139.400/t^2$ |
| $e_1$ | $y^\star=0.3792419526$，$g'=+0.08491280$（不稳定） | $-$ 于 $(0,y^\star)$，$+$ 于 $(y^\star,1)$ | 恒负（值域 $[-0.533,\,-7.5\times10^{-10}]$） | **不吸引** |
| $e_2$ | 无 | 恒 $+$ | 端点 $+0.533$、$-0.800$ | **不吸引** |

**命题 13.9（局部定理）** 若 $\pi(0)$ 已在 $e_0$ 的奇异邻域内（$\varepsilon(0)$ 充分小、$y_1(0)\le1-\delta$），则 $y\to y^\star$、$\pi(t)\to e_0$、$1-\pi_0(t)\sim139.400/t^2$。

**(v) 全局定理 13.9′（第六轮同步：13.12 已删、速率降 scope）：** 对同一个 $120^\circ$ 池，**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 都有 $\omega(\pi(0))=\{e_0\}$，即 $\pi(t)\to e_0$。五步：①（**精确代数证书**）$F$ 在 $\operatorname{int}\Delta_3$ 上无零点——$F=0\iff\Phi_0=\Phi_1=\Phi_2$ 化归为 $u_1=u_2=10u_3$，去根号后是两条圆锥曲线，结式 $161280000\,t^2(t-1)$，公共零点只有三个顶点（两条曲线在 $s$ 方向首项系数是常数 $-16,-384$，故这一步**充分**）；②（**指标定理**）二维无内部平衡点 $\Rightarrow$ 无周期轨；配合 P–B 三分（平衡点 / 周期轨 / cycle graph）把 $\omega$-极限化到边界（P–B 在 $\tau$ 吹起坐标里做，见 §13.9.3）；③ 开边不可达：$\{0,2\}$、$\{1,2\}$ 上限制流为 $+\frac35$、$-\frac25\ne0$（连续性两行）；退化边 $\{0,1\}$ 用**边胚**（引理 13.12′）——$\dot\pi_0=\frac34\sqrt{p(1-p)}\,s(1+sR_0(p))+O(s^3)$、$\dot\pi_2=s^2R_2(p)+O(s^3)$，$R_0=\frac{189-64p}{80p(p-1)}$、$R_2=\frac{3(3-10p)}{40\sqrt{p(1-p)}}$——再配轨线斜率法 $|\mathrm ds/\mathrm dp|\le(C_I/c_I)s$；④ $e_1,e_2$ 不是 $\omega$-极限点（$e_2$ 图 $\varphi>0$ 恒成立、$\Lambda(1-)=-0.800<0$；$e_1$ 图 $\Lambda<0$ 于 $(0,1)$，故轨迹必须 $y\to1$，进带 $\{\pi_2\le\pi_0/100\}$ 后由边胚得 $\dot\pi_0>0$，使 $\pi_0$ 单调增）；⑤ 由 P–B 三分 $\omega$-极限要么 $=\{e_0\}$、要么是含 $e_0$ 的同宿环；**后者由引理 13.13′ 排除**。

**速率现在是全单纯形的、无条件的（13.9″ + 引理 13.24）。** ⑤ 只给 $\omega=\{e_0\}$，即 $\varepsilon\to0$；要得到 $1-\pi_0(t)\sim4/(\Lambda(y^\star)^2t^2)$ 还**必须** $y(t)\to y^\star$。$\varepsilon\to0$ 后约化方程是渐近自治的一维方程，引理 13.19 只给出"**$y\to y^\star$ 或 $y\to1$**"——$y\to1$ 正是角点 $y_2=\pi_2/\varepsilon\to0$；旧条件 (H-corner)（角点二次排斥对 $\varepsilon$ 一致）正是用来排除它的，**现在它是定理**。命题 13.21/定理 13.22 把角点二次项写成闭式 $\frac{9}{40\sqrt{1-\varepsilon}}$；**引理 13.24（M1）** 再用 $100$ 个有理区间盒证明 $\rho\ge\frac15$ 于 $[0,\frac1{16}]\times[0,\frac1{128}]$，故 (H-corner) 成立、13.9″ 无条件（`proof/13` §13.9.4–§13.9.5，`r13_corner_cert.py` exit 0）。

**欠账清单（第六轮终版）**：① 精确证书 ✓；② 指标定理 $+$ P–B（$\tau$ 坐标）✓；③ 两条双曲边精确、退化边为边胚 $\square$；④ 三张图的符号由**引理 13.A** 的结式 $+$ 精确 Sturm 证书化（$P=81y(y-1)Q_4$，$Q_4$ 在 $(0,1)$ 恰 3 实根、1 个真根；另两图同理），$e_1$ 的 $\Lambda<0$ 另由 862 盒区间算术 $+$ 端点 Taylor 壳独立覆盖 ✓；⑤ 由 13.13′ 补上（**第七轮：角点由"$\varepsilon\not\to0$ ⟹ 边内点（13.12′ 排除）／$\varepsilon\to0$ ⟹ 收敛到 $e_0$"两支穷尽，见注 13.13b**）；13.13′ 的渡越部分依赖**引理 13.14**（角点二次排斥）：$\langle y^2,h\rangle|_{y_2=0}=0$（因 $\Sigma_{01}=0$，退化边与角点退化是同一件事），$\dot y_2=+0.225y_2^2+O(y_2^3)+O(\varepsilon)$，故在 $\{y_2\ge5\sqrt\varepsilon\}$ 上 $\dot y_2\ge\frac15y_2^2$（`experiments/r7_corner.py`，数值与 $0.225$ 差 $0.0136$ 且随 $y_2\to0$ 消失）。**第二十七轮更新（`review-r10.md` §6）**：这一行的前半句（"13.13′ 的渡越部分依赖引理 13.14"）与"壳未处理"**都已过期**——13.13′ 由 §13.9.2 的 (A)(B)(C) 三支闭合、**不引用 13.14**；壳的最内层也不再挡任何定理（速率用 13.19 $+$ 13.24，13.24 的精确符号在 §13.24(a) 已由 $\Lambda_{\rm exact}$ 的区间证书闭合）。13.14 现在只服务"角点二次排斥"的定量说明。

### 1.7 定理 1.5（尺度–相关性安全锥；`proof/14`；第三轮修正两处）

> **记号**：$\Lambda$（径向）$\ne\tilde\lambda$（横截）；$g(0,\cdot)\equiv\Lambda(\cdot)$，而 $\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$。见 §17.8.6 的 (T2b′)。

记 $S=\frac12(D_\sigma M+MD_\sigma)$、$Q=(1-\frac1G)\mu^\top S\mu$、$\kappa=\sigma_{\max}/\sigma_{\min}$、$M_{qq}=1$。**归一化约定（第四轮统一，`proof/11` §11.0）**：本文的 $Q$ **一律含** $\kappa_G:=1-\frac1G$；第三轮 §1.3(d)/§1.7 里那句「$120^\circ$ 池上 $Q$ 的值域 $[-0.206,+0.081]$」是 $Q/\kappa_G$ 的值，含 $\kappa_G$ 的**精确**值域是 $[-\frac8{25},\frac{19}{150}]=[-0.32,0.126666\ldots]$（population 值 $[-0.48,0.19]$），取到 $-\frac8{25}$ 于 $(\frac12,0,\frac12)$、$\frac{19}{150}$ 于 $(0,\frac12,\frac12)$；三条边上有闭式 $Q|_{\pi_1=0}=-\frac{64}{25}s^{3/2}(1-s)^{3/2}$、$Q|_{\pi_0=0}=\frac{76}{75}s^{3/2}(1-s)^{3/2}$、$Q|_{\pi_2=0}\equiv0$，且 $Q(\frac13,\frac13,\frac13)=-\frac{29\sqrt6}{1350}$（`experiments/r5_checks.py` §D，sympy 精确）。第四轮与 `review-r4.md` 报告的 $[-0.314094,+0.123737]$ 是**粗网格极值、不是值域**，两个网格犯同一个错；而同一节的 §1.4 用的是含 $\kappa_G$ 的 $Q$——同一符号两种归一化，正是第三轮的复发错误，已在本轮统一（`r4_checks.py` §D）。则（$\xi_q=\frac12\log\sigma_q$、$t_q=\tanh(\xi_q-\bar\xi)$）

$$
S\succeq0\iff M-D_tMD_t\succeq0,\qquad \|D_t\|_\infty=\tau(\kappa)=\frac{\sqrt\kappa-1}{\sqrt\kappa+1},
$$

即**尺度异质被压缩成一个标量**。四个可读判据：

1. **谱**：$M\succ0$ 且 $\lambda_{\max}(M)/\lambda_{\min}(M)\le(\frac{\sqrt\kappa+1}{\sqrt\kappa-1})^2\Rightarrow S\succeq0$；
2. **Gershgorin**：$\|M-I\|_2\le\frac{1-\tau^2}{1+\tau^2}=\frac{2\sqrt\kappa}{\kappa+1}\Rightarrow S\succeq0$（不需要 $M\succ0$）；
3. **$K=3$ 精确**：$S\succeq0\iff$ 三个 $2\times2$ 主子式 $\ge0$ 且 $\det(M-D_tMD_t)\ge0$（显式三线性形式见 `proof/14` 推论 14.4'）；
4. **单纯形上的余正定**：$\nu:=\max_{q\ne r}(-M_{qr})_+\le\frac1{(K-1)\kappa}\Rightarrow Q(\mu)\ge0$ 对**一切** $\mu\in\Delta_K$（即使 $S$ 有负特征值）。

**随机几何（第三轮重写）**：$v_q$ iid 均匀于 $\mathbb S^{d-1}$ 时，矩阵集中（Vershynin HDP 4.6.1）直接给 $\|M-I\|_2\lesssim\sqrt{K/d}$，配判据 2 得

$$
d\ \ge\ \max\Bigl(\frac{4K}{c_0^2},\ \frac{8\log(2K/\delta)}{c_0^2}\Bigr)\ \Longrightarrow\ \Pr(S\not\succeq0)\le2K\,e^{-dc_0^2/8}\le\delta,\qquad c_0=\frac{2\sqrt{\kappa_0}}{\kappa_0+1}.
$$

即阈值的维数是 $K$，不是 $K^2$。**第四轮修正（`review-r4.md` §2.8）**：HDP 4.6.1 的尾界带 $2K$ 因子（$K=\dim M=$ prompt 数），第三轮写成 $2$ 强了 $K$ 倍；因此阈值必须加 $8\log(2K/\delta)/c_0^2$（$K=5$、$\kappa_0=2$、$\delta=0.05$ 时从 $22.5$ 变成 $47.7$），而 $\max(\delta,\delta^2)=\delta$ 的正确理由是 $\sqrt{K/d}+t\le c_0/2+c_0/2=c_0\le1$（不是"$t\le2$"）。**第二轮此处的 $d\gtrsim K^2$（在 $K=5,\kappa_0=2,\delta=0.05$ 时要求 $d\ge885$）是自设天花板**：数值上 $K=5$、$d=20$ 的 90\% 分位 $\|M-I\|=0.873$ 已低于阈值 $0.943$（`r3_checks.py` §I）。sage 的 $K\log K$ 也不是前沿；本轮把这一节降级为「标准工具的一步推论」，不声称贡献。

**危险侧的 margin（第三轮修正：第二轮的 margin 数字错了 3 倍）** 定理 1.3 实例的 $2\times2$ 判据：$M_{qq}=\frac13$、$M_{qr}=-\frac16$，阈值（推论 14.4）是 $\frac13$（$\sigma=(3,3)$）与 $\frac13\cdot\frac{2\sqrt{90}}{33}=0.191653$（$\sigma=(3,30)$），故 $|M_{qr}|=\frac16$ 的比值是 $0.5$ 与 $0.8696$；归一化后 $|\hat M_{qr}|=\frac12$ 与阈值 $1$、$\mathbf{0.574960}$，比值相同。**第二轮写「$|M_{qr}|=1/6$ 而阈值是 $1$ 与 $0.575$」是两种归一化混用**，把 margin 说成 $3.4$ 倍；真实 margin 是 $2$ 倍与 $1.15$ 倍（后者只有 $13\%$）。三个 $2\times2$ 主子式仍全正（$\frac34,\frac{39}{16},\frac{39}{16}$），负性仍只来自 $\det S=-\frac{243}{16}<0$。

**与 §1 的拼装（margin 的两个正交方向）**：$\kappa$（尺度异质）与 $\delta_{\rm hull}=\operatorname{dist}(0,\operatorname{conv}\{v_q\})$（方向平衡）**互不蕴含**：$\delta_{\rm hull}=0$ 时 $Q$ 可在开集上 $<0$（定理 1.3 的实例）也可 $\equiv0$（$\mu$ 均匀）；$\kappa=1$ 时 $\delta_{\rm hull}$ 可任意小而 $Q\ge0$ 恒成立。因此"负集有多大"必须同时报告这两个 margin。

### 1.8 命题 1.6（零 drift 的几何–预算字典；**第三轮修正：非均匀 $\pi$ 时第二轮版本是假的**）

**精确恒等式**：$\mathbb E[g]=(1-\frac1G)\sum_q\mu_qDv_q=(1-\frac1G)D\bar v$，$\bar v=\sum_q\mu_qv_q$。因此

$$
\mathbb E[g]=0\iff\bar v=0\iff0\in\operatorname{conv}\{v_q\}\qquad(\text{任意 }\pi,\ \mu\in\Delta_K^\circ)
$$

——这一条对非均匀 $\pi$ 仍成立（$D$ 可逆）。**但**第二轮的定量版 $\|\mathbb E[g]\|_\pi\ge(1-\frac1G)\delta_{\rm hull}$ 是**假的**：它把 $D\bar v$ 当成了凸组合。反例（`r3_checks.py` §B1，$\pi=(0.98,0.01,0.01)$、$v_1=(0,10,0)$、$v_2=(0,0,10)$、$v_3=(1/\sqrt{0.98},0,0)$ 两两 $\pi$-正交、$G=3$）：$\delta_{\rm hull}=1/\sqrt3=0.577350$，而 $\min_{\mu}\|\mathbb E[g]\|_\pi=0.004714$，与 $(1-\frac1G)\delta_{\rm hull}=0.384900$ 之比仅 $0.0123$。

**修正后的版本**（$\pi_{\min}=\min_a\pi_a$）**且它是无条件成立的，证明两行**：$\mathbb E[g]=(1-\frac1G)D\bar v$，故

$$
\|\mathbb E[g]\|_\pi^2=\Bigl(1-\frac1G\Bigr)^2\sum_a\pi_a^3\bar v_a^2\ \ge\ \Bigl(1-\frac1G\Bigr)^2\pi_{\min}^2\sum_a\pi_a\bar v_a^2=\Bigl(1-\frac1G\Bigr)^2\pi_{\min}^2\|\bar v\|_\pi^2\ \ge\ \Bigl(1-\frac1G\Bigr)^2\pi_{\min}^2\delta_{\rm hull}^2,
$$

最后一步用 $\bar v\in\operatorname{conv}\{v_q\}$。**指数 $\pi_{\min}^2$（不是 $\pi_{\min}$）是最优的**：当 $\bar v$ 的质量全落在 $\pi_{\min}$ 那个坐标上时取等。第三轮用 $2000$ 组随机 pool 去"验证"一条两行可证的引理是浪费，而且随机测试确实没有覆盖最坏情形（$\pi\sim U(0.02,1)$ 归一化后 $\pi_{\min}$ 很少小于 $10^{-3}$；`r3_checks.py` §B2 的最坏比值 $1.0007$ 只是确认界是紧的）：

$$
\|{\mathbb E[g]}\|_\pi\ \ge\ \Bigl(1-\frac1G\Bigr)\pi_{\min}\,\delta_{\rm hull},\qquad \Bigl|\frac{\mathrm dJ}{\mathrm dH}\Bigr|\ \ge\ \Bigl(1-\frac1G\Bigr)\pi_{\min}\,\delta_{\rm hull}\,\|\bar\delta\|_{\pi^2}\,|\cos\phi|,
$$

其中 $\bar\delta_a=\bar r(a)-J$、$\phi$ 是 $\bar\delta$ 与 $\bar v$ 在 $\pi^2$ 度量下的夹角。**第二个式子的记号必须写清**：$\mathrm dJ/\mathrm dH=\langle\nabla J,\mathbb E[g]\rangle$ 是**欧氏**配对，而 $\langle\nabla J,\mathbb E[g]\rangle_\pi=\mathrm dJ/\mathrm dH/|A|$ 只在 $\pi$ 均匀时成立（非均匀时比值 $0.413\ne1/3$，`r3_checks.py` §B3）；第二轮把欧氏点积写成 $\pi$-内积，是混合记号错误。$\pi$ 均匀时 $\delta_{\rm hull}$ 那一项没有 $\pi_{\min}$ 因子（$\pi_{\min}=1/|A|$），这就是旧版唯一正确的场合。

**用法与边界**：该字典度量的是**零 drift 的距离**，是定理 1.2(a) 的一致常数 $c$ 失效时的定量伴随（注 1.3″；第三轮把它当作"第四支"，本轮已删）；它与 §1.7 的 $\kappa$（符号反转的距离）是两个不同的 margin。改变 $J$ 一个量级 $\Delta$ 的预算 $H\le\Delta/[(1-\frac1G)\pi_{\min}\delta_{\rm hull}\|\bar\delta\|_{\pi^2}|\cos\phi|]$（$\cos\phi\ge0$ 前进、$<0$ 反学习）。

## 2. 真实成本：统计可分辨性下界

### 2.1 定理 2.1（`proof/12` 定理 12.2；**陈述已按第二轮重写**）

**设定**：镜像族（定理 3.4 的设定，kernel/population 权重），$\|\mathbb E[g]\|_\pi=\frac12(1-\frac1G)|\varphi(\delta/\sigma_0)-\varphi(\delta/(c\sigma_0))|=\Theta(\delta^p)$；记 $m=\mathbb E[g]$、$\Sigma=\operatorname{Cov}(g)$，设 $c_-I\preceq\Sigma\preceq c_+I$（$c_\pm$ 不依赖 $\delta$）。

**(a)（样本均值类：**方差恒等式**，不是下界）** 若 $\hat m_N=\frac1N\sum_{n=1}^Ng_n$，则 $\mathbb E\|\hat m_N-m\|^2=\operatorname{tr}\Sigma/N\in[(A-1)c_-/N,(A-1)c_+/N]$。"$\operatorname{tr}\Sigma/N$ 是下界"**不成立**：Cramér–Rao 的 $\operatorname{Cov}(\hat m)\succeq\Sigma/N$ 需要**位置族**，而 $\delta$-族不是位置族（$\delta$ 同时改均值与形状）；更根本地，pool、$\delta$、$G$ 已知时 $m$ 是有限和、**可直接算**，$\hat m\equiv m$ 是无偏零方差估计量——任何逐实例正下界都是假的（审稿人 P0-2 指出，成立）。

**(b)（Gaussian **位置**模型的 van Trees 界；全估计器类）** 若样本服从位置族 $g_n=m+\eta_n$、$\eta_n\sim\mathcal N(0,\Sigma)$，则先验 $m\sim\mathcal N(0,\tau^2I)$ 下任意（可有偏）估计器满足 $\mathbb E\|\hat m_N-m\|^2\ge(A-1)/(1/\tau^2+N/c_-)\to(A-1)c_-/N$。**这是替代模型的界，不是算法族的界**（$\delta$-族不是位置族）。

**(c)（角度；用尾概率补掉 Markov gap）** 若 $\|\hat m_N-m\|=o(\|m\|)$（$L^2$），则对任意单位 $e\perp m$，

$$
\mathbb E[\sin^2\angle(\hat m_N,m)]\ \ge\ (1-o(1))\frac{\mathbb E\langle\hat m_N-m,e\rangle^2}{\|m\|^2}\ \ge\ (1-o(1))\frac{c_-}{N\|m\|^2}=\Theta\!\Bigl(\frac{1}{\delta^{2p}N}\Bigr).
$$

故角度压到常数 $\alpha$ 需 $N=\Omega(c_-/(\alpha^2\delta^{2p}))$。**证明用尾概率**（第四轮修正一处方向错的不等式）：记 $\xi:=\langle\Pi_{m^\perp}\hat m,e\rangle$，则 $\xi=\langle\Pi\hat m,e\rangle$ 且 $\|\Pi\hat m\|=\|\Pi(\hat m-m)\|$（投影杀掉 $m$）。第三轮写 $\sqrt{\mathbb E\|\Pi\hat m\|^4}\le\sqrt{\mathbb E\|\xi\|^4}$ 是**方向反的**（由 $|\xi|\le\|\Pi\hat m\|$ 得 $\mathbb E\xi^4\le\mathbb E\|\Pi\hat m\|^4$）。正确写法是用$\|\Pi\hat m\|=\|\Pi(\hat m-m)\rVert\le\|\hat m-m\|$ 与 $\mathbb E\|\hat m-m\|^4=O(N^{-2})$，同阶，结论不变：$\mathbb E[\xi^2\mathbf 1\{\|\hat m\|>(1+\kappa_N)\|m\|\}]\le\sqrt{\mathbb E\|\hat m-m\|^4}\sqrt{P(\|\hat m-m\|>\kappa_N\|m\|)}=O(N^{-1})\cdot o(1)=o(\|m\|^2)$，其中 $\kappa_N\to\infty$ 慢。**顺带一个常数注记**：$\|\Pi\hat m\|$ 的下界其实是 $(A-1)c_-/N$ 而不是 $c_-/N$，所以 $1/4$ 那个常数比必要的松 $A-1$ 倍——写 $\ge$ 没问题，但不要把它当成紧的（`review-r4.md` §2.7）。第一轮直接用 Markov 截断会损失与主项同阶的量（`proof/12` 定理 12.2(c)）。

**(d)（匹配上界）** 若 $\|g_n\|\le B=\sqrt{2G}$，则 $\sin\angle(\bar g_N,m)\le2B\sqrt{\log(2/\beta)/(2N\|m\|^2)}$ 以概率 $\ge1-\beta$。**故 $N=\Theta(\delta^{-2p})$**（忽略常数与 $\log$）。

**(e)（$\Delta$ 族：$N=\Theta(\Delta^{-2})$ —— 修正第一轮的 $\Delta^{-4}$）** 正交扰动族（定理 3.3）有 $\|m\|=\Theta(\Delta)$ 而 $J$-progress $=\Theta(\Delta^2)$（数值：$\|\mathbb E[g]\|_\pi/\Delta\to1/12$、progress$/\Delta^2\to1/8$）。**分辨率看 $\|m\|$**，故 $N=\Theta(\Delta^{-2})$。要写成**总样本** $HN$ 必须同时给 $H$：由定理 3.3 的预算 $H=\Theta(\Delta^{-2})$ 得 $HN=\Theta(\Delta^{-4})$——另一个量，不能与 (f) 的 $N$ 直接比。（审稿人 P0-3 指出，成立。）

**(f)（分离）** 同一实例、同一 $\theta$ 上，constant-scale 权重的 drift 为 $\Theta(1)$ 而噪声仍为 $\Theta(1)$，故 $N=\Theta(1)$ 足够。于是 $N_{\text{per-prompt}}/N_{\text{constant scale}}=\Theta(\delta^{-2p})$。

**(g)（饱和：样本 std 权重的真实指数）** 上面的 $\Theta(\delta^{-2p})$ 属于 kernel/population 权重 $w=\varphi(\delta/\sigma)/\sigma$。实际算法用 $1/(s_q+\delta)$，由定理 3.7(iii) 它有 $O(1/G)$ 的**非消失**偏置，故当 $\delta^p\lesssim1/G$ 时 drift 幅度被 $O(1/G)$ 地板接管，分辨率律饱和在 $N=\Theta(G^2)$ 而不是 $\delta^{-2p}$。第一轮把两个不同估计量的 drift 律与噪声界并列，已修正。

### 2.2 命题 2.2（无 $\eta$ 的样本成本，`proof/12` 命题 12.3）

对 $\theta_{n+1}=\theta_n+\eta\hat g_n$（每步 $N$ 个样本，$\operatorname{Cov}(\hat g_n)=\Sigma/N$），记 $\hat e=m/\|m\|$，则

$$
\mathbb E\langle\theta_H-\theta_0,\hat e\rangle=H\eta\|m\|,\qquad \operatorname{Var}\bigl(\langle\theta_H-\theta_0,\hat e\rangle\bigr)=\frac{H\eta^2}{N}\hat e^\top\Sigma\hat e .
$$

"累计 drift 超过累计噪声 $\varkappa$ 倍" $\iff HN\ge \varkappa^2\hat e^\top\Sigma\hat e/\|m\|^2=\Theta(\delta^{-2p})$，**与 $\eta$ 无关**。这是把"drift 小"翻译成真实成本的正确方式，指数从 $\delta^{-p}$ 变为 $\delta^{-2p}$。

### 2.3 推论 2.3（$H$ 陈述的统一；替代旧稿的"下界"）

旧稿同时写 (i) $H=\Omega(1/\delta)$、(ii) $\inf_\delta H=O(1)$。二者不矛盾但都不是算法类结论（$H=\sum\eta$ 可被 $\eta\mapsto\eta/\delta$ 抵消）。统一为三句话：

1. **固定 $\delta$ 的步长预算**：$H(\delta)=\Theta(\delta^{-p})$，双边，精确常数 $C_G,C'_G$（定理 3.4）。
2. **固定 $\delta$、步长上限 $\eta\le\eta_{\max}$ 的步数**：$N_{\rm step}=\Omega(1/(\eta_{\max}\delta^p))$（有条件的步数下界）。
3. **无条件真实成本**：分辨 drift 方向需 $N_{\rm sample}=\Theta(\delta^{-2p})$；累计 drift 超过噪声需 $HN=\Omega(\delta^{-2p})$（定理 2.1、命题 2.2）。**这是本文唯一的真实成本下界。**

$\inf_\delta H=O(1)$（旧 4.1am，见 archive §H）是在**允许调 $\delta$** 时的最小预算，与第 1、2 条（固定 $\delta$）不是同一句话；旧稿把二者并列成"两条定理"，读者会正确读成"前者不是算法类结论"。

### 2.4 scope（必须写明）

**(i) 不是逐实例下界，而且逐实例下界不可能存在。** pool、$\theta$、$\delta$ 已知时 $\nabla J$（以及 $m=\mathbb E[g]$）是有限和、可解析算，零方差估计量存在。"样本均值需要 $\Sigma/N$"是恒等式；真正的下界要在 **pool 类**上做 minimax，本文没做。

**(ii) 不是优化下界。** 不需要分辨方向的算法（已知方向、大步长）不受 (c) 约束；命题 2.2 只约束"drift 主导噪声"。

**(iii) 为什么 Monte Carlo 问题是实的。** tabular bandit 里 $\nabla J$ 可解析算，下界会被"直接算"击败。RLVR 里 $r$ 由**黑箱 verifier** 给出，$|A|$ 是全部可能回复，$\nabla J=\mathbb E_{a\sim\pi}[r(a)S(a)]$ 不可解析计算，逐点查询是唯一信息。**但**本文定理仍在有限 $A$ 上陈述；LLM 版本需要 $|A|=\infty$ 与非 tabular Fisher 几何，本文不声称**统计**结论。**符号型结论可以搬过去**：由 `proof/16` 命题 16.1（Trajectory-Level Reduction），序列级 outcome reward 下 token 级 GRPO 精确等于宏动作空间 $\mathcal V^H$ 上的 bandit GRPO，故符号律的代数部分逐字成立（Gram 换成梯度余弦矩阵，维数型结论失效）。

**(iv) 常数不精确**：$c_-$ 只证存在性，$c_+\le2G$ 显式但松；上界含 $\log(1/\beta)$。

**(v) van Trees 只对位置族**（(b)），不是算法族的界；(a) 是恒等式。

**(vi) $Q=0$ 不蕴含 $\mathbb E[g]=0$**（第三轮修正摘要与 §1.3(c)）。零 drift 的**精确**判据是 $\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}$（任意 $\pi$）；$Q=\langle
abla J,\mathbb E[g]
angle=0$ 只是瞬间 $J$ 不动。$120^\circ$ 池上 $\mu=(0.718224,0.169066,0.112711)$ 给 $Q=-1.7	imes10^{-7}$ 而 $\|\sum_q\mu_qv_q\|=1.0035$、$\|\mathbb E[g]\|_\pi=0.1288$（`experiments/r3_checks.py` §J）。因此**"$Q\equiv0$ 时精确停滞"这个措辞在摘要与 §1.3 里已删**：只有 $\mathbb E[g]=0$ 才是停滞。

---

## 3. 退化特例与精确常数（保留的强结果）

本节是"少量精确结果"一腿：镜像族上的定量退化律、两个精确常数、样本 std 的严格双边界。它们是定理 1.1 的补充（说"多快"），不是主线（说"朝哪"）。

### 3.1 推论 3.0（零 drift 的几何；任意 $K,|A|$）

population per-prompt std 下 $\mathbb E[g]=(1-1/G)D\sum_q\mu_qv_q$，故

$$
\mathbb E[g]=0\iff0\in\operatorname{conv}\{v_q\}\quad(\text{取 }\mu\text{ 为该凸组合的系数}).
$$

这是任意 $K,|A|$ 的精确判据（`proof/11` 推论 11.7）；$|A|=2$ 的 $W_+=W_-$、$K=|A|$ 的 one-hot 族（$\mu_q\propto\sigma_q$）都是它的实例。注意 $\mathbb E[g]=0\Rightarrow\mathrm dJ/\mathrm dH=0$ 但反向不成立。

### 3.2 定理 3.1（精确有限 $G$ 公式；`proof/08` 定理 8.5）

两 action、共享策略 $p$、镜像 reward $r_0=(1,0)$、$r_1=(0,c)$，$\delta=0$ 的组内 $1/G$ 总体 std（退化群组 advantage 取 $0$）。把两 context 耦合到同一动作序列时，对每个群组

$$
g=(\mu_0-\mu_1)\,s_X,\qquad s_X=\sqrt{\tfrac1G\textstyle\sum_i(X_i-\bar X)^2},\ X_i=\mathbf 1\{a_i=a_1\},
$$

故 $\mathbb E[g]=(\mu_0-\mu_1)\mathbb E[s_X]$ 对任意 $G,p,c$ 精确成立；平衡混合给精确零期望 drift。一般尺度等变、反射不变的权重给 $g=(\mu_0-\mu_1)s_X^2w(X)$。**scope**：2607.00152 定理 1 已给任意维、任意 $G$、任意二值 prompt 的精确恒等式，本条只是两 prompt 耦合 + 混合系数的扩展，不是新机制。

### 3.3 定理 3.2（负仿射抵消；`proof/08` 定理 8.5k）

任意 $K$、任意 $G$、共享策略、平衡混合、per-prompt 尺度等变权重，若 $r_1=\alpha r_0+\beta$（$\alpha<0$），则 $\mathbb E[g]=0$。镜像对与 $K=2$ 的 opposite-ordering 对都是特例。$K=2$ 时零 drift 集含开锥；$K>2$ 时负仿射族是余维 $K-2$ 的子流形，**不是开集**（开性只在 $C<0$ 的参数集上成立）。证明：估计量对正仿射不变、对负仿射变号，故两支 drift 精确相反。

### 3.4 定理 3.3（匹配律：$J$-progress $=\Theta(\Delta^2)$、预算 $\Theta(1/\Delta^2)$；`proof/08` 定理 8.5al）

两 prompt、平衡混合、population std，$u_1=\alpha u_0+v$、$v\perp u_0$、$\alpha<0$、$\Delta=\|v\|_\pi$、$\sigma_0=\|u_0\|_\pi$（8.5al 用梯度范数约定，见注 1.1'）。则 drift 范数为 $\Theta(\Delta)$，但

$$
\frac{\mathrm dJ}{\mathrm dH}=\frac14\Bigl(1-\frac1G\Bigr)\Delta^2B(\alpha,\sigma_0,\Delta),\qquad B=\Theta\bigl(1/(|\alpha|\sigma_0)\bigr)>0\ (\Delta\le|\alpha|\sigma_0/2),
$$

故预算 $H=\Theta(1/\Delta^2)$。**两个指数**：权重/平滑扰动产生平行 drift，$J$-progress $\Theta(\delta^p)$、预算 $\Theta(\delta^{-p})$（定理 3.4）；reward 空间正交扰动产生正交 drift，$J$-progress $\Theta(\Delta^2)$、预算 $\Theta(\Delta^{-2})$。这把 8.5l 的距离控制升级为任意 $|A|$、任意 reward 对的匹配律。这是全库唯一具"定量退化律"形状的结果；它的意义是**零测集反例变成连续退化律**，而不是"存在反例"。

### 3.5 定理 3.4（平滑阶数律 + 任意 $|A|$ 的预算 + 两个精确常数）

**(a) 阶数律（`proof/08` 定理 8.5y、8.5aa）** 平衡镜像对 $r_1=A-cr_0$、核 $w_\delta(\sigma)=\sigma^{-1}\varphi(\delta/\sigma)$（$\varphi(0)=1$、$\varphi^{(k)}(0)=0\ (1\le k<p)$、$\varphi^{(p)}(0)\ne0$）下

$$
\|\mathbb E[g]\|_\pi=\frac12\Bigl(1-\frac1G\Bigr)\Bigl|\varphi\Bigl(\frac{\delta}{\sigma_0}\Bigr)-\varphi\Bigl(\frac{\delta}{c\sigma_0}\Bigr)\Bigr|=\Theta(\delta^p),
$$

对**任意** $|A|\ge2$ 成立。任意 $|A|$ 的有限步预算（$|A|\ge3$ 需显式轨迹条件 $\sigma_0\in[\sigma_{\min},\sigma_{\max}]$）：

$$
H\le\frac{4\Delta\,\sigma_{\min}^{p-1}}{(1-1/G)(c-1)c_p(\eta)\delta^p},\qquad c_p(\eta)=(1-\eta)\frac{|\varphi^{(p)}(0)|(1-c^{-p})}{p!}.
$$

加法平滑 $p=1$、二次平滑 $p=2$；**预算指数 $=$ 平滑核破坏尺度等变的阶数**。

**(b) 精确渐近常数（`proof/08` 定理 8.5x、8.5ae）** $|A|=2$、样本 std、$P_G(p)=1-p^G-(1-p)^G$：

$$
\lim_{\delta\to0}\delta H(\delta)=\frac{2c}{c-1}\int_{0.4}^{0.5}\frac{\mathrm dp}{p(1-p)P_G(p)}=:C_G, \qquad \frac{C_G}{\delta}\le H(\delta)\le\frac{C_G}{\delta}+O(1),
$$

$$
\lim_{\delta\to0}\delta^2H(\delta)=\frac{4c^2}{c^2-1}\int_{0.4}^{0.5}\frac{\mathrm dp}{p(1-p)\mathbb E[1/s_X;s_X>0]}=:C'_G, \qquad \frac{C'_G}{\delta^2}\le H\le\frac{C'_G}{\delta^2}+O(1).
$$

$G=8,c=10$：$C_8\in[0.9081,0.9170]$，且 $C_G\downarrow C_\infty=0.9010$（$G=8$ 与极限差 $0.8\%$–$1.8\%$）。**这是全库唯一"上下界共享同一常数"的尖锐律**；旧稿的 $0.889/\delta$ 与 $3.204/((1-1/G)\delta)$ 是它的松有限 $\delta$ 版本。

### 3.6 定理 3.5（样本 std 的严格双边界；`proof/08` 定理 8.5b/8.5c/8.5e）

平衡镜像对、$1/G$ 总体 std 的加法平滑 $w=1/(s_X+\delta)$：

$$
\mathbb E[g]=-\frac12(c-1)\delta\,\mathbb E\Bigl[\frac{s_X^2}{(s_X+\delta)(cs_X+\delta)}\Bigr],\qquad \frac{0.889}{\delta}\le H\le\frac{3.204}{(1-1/G)\delta}\quad(c=10,\Delta=0.45),
$$

二次平滑给 $C_{\rm low}\delta^2\le|\mathbb E[g]|\le C_{\rm up}\delta^2$、$H=\Theta(1/\delta^2)$（$G=8$ 窗 $[0.5345,6.34]/\delta^2$）。这是**标准 sample std 估计量**（bandit、无 clipping）的有限步定理，不依赖经验常数 $C_D$。

### 3.7 定理 3.6（$K\ge3$：符号律的显式反例与安全相图；`proof/08` 定理 8.5f/8.5g/8.5h/8.5i）

这是旧稿唯一的 $K\ge3$ 反学习结果；现在把它定位为**同一现象在平滑 $+$ 样本 std 下的 $\delta>0$ 版本**（它的 $O(\delta)$ 量级正是"平滑把符号律推到小量级"的表现；真正的 $O(1)$ 反学习是定理 1.3，$\delta=0$ 的 population 判据是定理 1.1）。

**(a) 精确有理数反例** $K=3$、$G=2$、平衡混合、$\pi=(131,752,117)/1000$、$r_0=(87,875,981)/1000$、$r_1=A-cr_0$、加法平滑：

$$
\mathbb E[\langle\nabla J,g\rangle]=\frac{(c-1)^2}{4c}C\delta+O(\delta^2),\qquad C=-\frac{12181977552105391}{388927250000000000}<0 .
$$

故存在 $\delta_0>0$ 使所有 $0<\delta<\delta_0$ 期望 $J$ **下降**。$\delta=10^{-2}$ 的精确证书：$-3209188433359994532417/8167942720000000000000000<0$。

**(b) 条件化正性** $C(\pi,r_0)=\sum_{a\ne b}\pi_a\pi_b(\nabla J_{0,a}-\nabla J_{0,b})/(r_a-r_b)>0$ 时 $\mathbb E[\langle\nabla J,g\rangle]\ge\frac{(c-1)^2C}{8c}\delta>0$（瞬时速率；局部预算需速率有正下界）；对所有 $\delta>0$ 的显式双边界见 8.5h。

**(c) 安全相图（必须带 scope —— 否则与定理 1.3 直接对撞）** 在**以下三个限定同时成立**时：① $K$ 个 prompt 构成**镜像对/负仿射族**（$r_1=\alpha r_0+\beta$，$\alpha<0$）；② 权重是**加法平滑** $w=1/(s+\delta)$（或同阶核）；③ 只看**一阶 $\delta$ 系数** $C(\pi,r_0)$——均匀 $\pi$ 给 $C=(K-1)/K^2>0$（对任意分量互异的 $r_0$），而每个非均匀 interior $\pi$ 都存在导致 $C<0$ 的 mirror pair，故在该族内**均匀策略是唯一对所有 reward 安全者**。

**scope（第一轮缺，审稿人 P0-4② 指出）**：这句话**不能**读成"均匀 $\pi$ 对任意 reward 安全"。**定理 1.3 的反例本身就是 $\pi$ 均匀**（三方向 $120^\circ$、$\sigma=(3,3,30)$），其 $Q=-\frac{29}{100}(1-\frac1G)<0$；两者不矛盾，因为上面的 $C$ 是**镜像对 $+$ 加法平滑 $+$ 一阶 $\delta$ 系数**这个三重限定下的量，而定理 1.3 是 $\delta=0$ 的 population 符号律、且池不是负仿射族。正确的普遍陈述见定理 1.1（以及 1.1(iv) 的等角判据：均匀 $\pi$ 在等角族上恰恰给出 $Q\equiv0$ 或 $Q<0$）。

### 3.8 定理 3.7（迁移到样本 std；`proof/15`）

**(i) 逐路径恒等式（定理 15.1）** 对单个 prompt、任意 $\pi$、任意 $G$、任意 $\delta\ge0$、任意一条路径，

$$
\bigl\langle g_q,\Pi r_q\bigr\rangle=\frac{w_q}{G}\Bigl[\sum_i\pi_{a_i}x_i^2-\frac1G\Bigl(\sum_ix_i\Bigr)\Bigl(\sum_i\pi_{a_i}x_i\Bigr)\Bigr],\qquad x_i=r_q(a_i)-\bar r_q .
$$

**$\pi$ 均匀时** $=w_qs_q^2/|A|\ge0$（$w_q=1/(s_q+\delta)$）：单 prompt **逐路径**永不反向，反向必为 pooling 的产物。**但非均匀 $\pi$ 时可以为负**：$\pi=(\frac8{19},\frac9{19},\frac1{19},\frac1{19})$、$r=(-4,5,4,-5)$、$G=2$、路径 $(3,0)$ 给 $-\frac{597}{722}<0$。故 `review-r2.md` §8 那条"对任意 $G$、任意 $\delta$ 逐路径成立"**只在均匀 $\pi$ 下成立**（且少一个 $1/|A|$ 因子）。

**(ii) 符号迁移定理（定理 15.5）** 在"置换 $\times$ 缩放"结构下（$\pi$ 均匀、存在对换 $\tau$ 使 $v_1\circ\tau=-v_1$ 且 $v_1$ 在 $\tau$ 的不动坐标上为零、$v_q=P^{q-1}v_1$），$\mathbb E[g_q]=\kappa_Gv_q$ 且 $\kappa_G>0$，故

$$
\operatorname{sgn}\Bigl(\frac{\mathrm dJ}{\mathrm dH}\Big|_{\rm samp}\Bigr)=\operatorname{sgn}Q_{\rm pop}\ (\forall G),\qquad \cos_\pi(\nabla J,\mathbb E[g])\ \text{与}\ G\ \text{无关}.
$$

这把 §1.4 的符号从"$G\le10$ 的数值"升级为定理，并解释了 $\cos_\pi\equiv-0.6810815$。

**(iii) 有限 $G$ 偏置展开（定理 15.6）** $\delta=0$ 时

$$
\mathbb E[g_q]=\frac{\Pi r_q}{\sigma_q}-\frac{\Pi\bigl((r_q-\bar r_q)^3\bigr)}{2G\sigma_q^3}+\frac{3\,\Pi r_q\operatorname{Var}_\pi\bigl((r_q-\bar r_q)^2\bigr)}{8G\sigma_q^5}+O(G^{-2}).
$$

**第三项不能省**：sage/主控给的二项式有 $O(1/G)$ 误差（数值表见 `proof/15` 注 15.6'）。

**(iv) $G=3$ 的精确有理反例（定理 15.8）** $\pi=(\frac23,\frac16,\frac16)$、$r_1=(-2,0,-3)$、$r_2=(-3,-5,4)$、$\mu=(\frac{13}{20},\frac7{20})$、$G=3$、$\delta=0$：

$$
Q_{\rm pop}=+0.02776137\ldots>0,\qquad Q_{\rm samp}=-0.00847845\ldots<0,
$$

两者都有**有理数区间算术证书**（非浮点）。反转只在 $G\le4$ 出现，$G\ge5$ 恢复为正（$G=5,6,8,10,16,32,64$ 依次 $+0.003983,+0.008018,+0.012744,+0.015011,+0.017160,+0.017983,+0.018229$）。机制不是"s 暴涨"，而是 **pooling 的近抵消**：$\nabla J$ 本身是两个 prompt 梯度的近抵消，故每个 prompt 方向上 $O(1/G)$ 的偏置足以让 $Q$ 变号。

**推论 15.7（$|A|=3$、$\pi$ 均匀时一阶偏置是纯缩放）** 此时 $\Pi(x^3)=\kappa x$ 且 $\kappa/\sigma^2=\frac12$、$\operatorname{Var}_\pi(x^2)/\sigma^4=\frac12$ 对**所有**形状相同，故一阶偏置只把每个 prompt 的 drift 乘同一个正因子——**不产生转动**。

---

## 4. 修复与相关算法

### 4.1 定理 4.1（global-std 的精确 drift；`proof/07`、`proof/02` 定理 2.1）

取与当前群组独立的 $s_{\rm glob}>0$（固定常数、上一轮运行估计、或独立 pilot），$\hat A^{\rm glob}_{q,i}=(R_{q,i}-\bar R_q)/s_{\rm glob}$。则

$$
\mathbb E[g^{\rm glob}\mid\theta,s_{\rm glob}]=\Bigl(1-\frac1G\Bigr)\frac{1}{s_{\rm glob}}\nabla J(\theta).
$$

在缺陷律语言中 $w_0=w_1=1/s_{\rm glob}$，$D=B/s_{\rm glob}$，$\kappa=(1-1/G)/s_{\rm glob}>0$，**永不抵消**；由定理 1.1(i) 的等尺度情形，这也是 $Q=\frac{1-1/G}{s_{\rm glob}}\|\nabla J\|^2$ 的情形，故定理 1.2(a) 以 $c=(1-1/G)/s_{\rm glob}$ 生效。

### 4.2 定理 4.2（有限步界；`proof/03` 定理 3.2）

在 (A1)–(A7)、$G\ge3$、$s_{\rm glob}\ge s_{\min}$ 下，常数步长 $\eta\le1/(3L\kappa)$：

$$
\frac1N\sum_{n<N}\mathbb E\|\nabla J(\theta_n)\|^2\le\frac{4(J_{\max}-J_0)}{N\eta\kappa}+\frac{6L\eta\sigma^2}{\kappa},\qquad \kappa=\frac{1-1/G}{s_{\rm glob}},
$$

取 $\eta=1/\sqrt N$ 得 $O(1/\sqrt N)$，**没有 $B^2=O(1/G^2)$ 的平方偏差地板**（$B=O(1/G)$ 是偏差）。pilot 误差只把 $\kappa$ 的常数放大 $1+\delta_s$（或 $1/(1-\delta_s)$），无加性 $\delta_s^2$ 项。

### 4.3 推论 4.3（三条分离）

在定理 3.1 的两 context 例子上：per-prompt std（$\delta=0$）$\mathbb E[g]=0$（$\theta_n$ 为零均值鞅）；平滑 per-prompt std 的 $|D|=\Theta(\delta^p)$、$H=\Theta(\delta^{-p})$；global-std 的 drift $=\Theta(1)$、界 $O(1/\sqrt N)$。**注意**：前两条是"步长预算"，其真实成本版本是定理 2.1 的 $\Theta(\delta^{-2p})$ 个样本。

### 4.4 其他归一化（各一句，全文见 archive）

- **hybrid** $w_q=\lambda/\sigma_q+(1-\lambda)/s_{\rm glob}$：$\mathbb E[g]=(1-\lambda)(1-1/G)\nabla J/s_{\rm glob}$，任意 $\lambda<1$ 消除精确抵消（archive §D3）。
- **leave-one-out** $g^{\rm LOO}$：$\mathbb E[g^{\rm LOO}]=\kappa\nabla J_q$、$\kappa=\mathbb E[w(s_{-1})]$，去掉自归一化偏差但**不**消除跨 prompt 镜像抵消（archive §D4）。
- **$\sigma$-倾斜采样** $\nu_q\propto\mu_q\sigma_q$：$\delta=0$ 时归一化估计量精确等于 $\nabla J/\sum_q\mu_q\sigma_q$（分布级修复；平滑后不成立；archive §G3）。
- **block-separable（每 prompt 独立策略）**：$\mathrm d\bar J/\mathrm dH=\sum_q\mu_qw_q\|\nabla J_q\|^2>0$，预算 $O(1)$ 与 $\delta$ 无关；这证明 $\Theta(\delta^{-p})$ 是**共享参数**现象，但比较的是不同优化问题（archive §G2）。
- **共振平滑** $\delta^\star=\sqrt{\sigma_0\sigma_1}$：镜像族上 $D(\delta)$ 的单峰最大值，$\inf_\delta H=O(1)$；$\Theta(\delta^{-p})$ 只是小时 $\delta$ 现象（archive §H1，另见 §2.3）。
- **批量共振**：字面版为假（多尺度反例，archive §H3 的 Laplacian 分解 $D(\delta)^2=\sum_{i<j}w_{ij}(z_i-z_j)^2$ 是全库唯一有点意思的技巧）；两尺度 $\gamma=1/2$ 的补救移入 archive §H4/H5。

### 4.5 三条短件（`proof/16`）

**命题 4.4（Trajectory-Level Reduction）** 序列级 outcome reward 下，token 级 GRPO 的估计量 $\frac1G\sum_i(R_i-\bar R)w\sum_t\nabla\log\pi(a_{i,t}\mid a_{i,<t})$ **精确等于**宏动作空间 $\mathcal V^H$ 上的 bandit GRPO 估计量（宏动作 $x$、奖励 $R(x)$、特征 $S^{\rm tr}(x)=\nabla\log\pi(x)$）。故 §1 的**代数结论**逐字覆盖 LLM outcome-reward GRPO，不需要 MDP 扩展。两处确实变了：$m_q\le1$ 变成 $m_q\le\operatorname{tr}F(\theta)$；维数型结论（$\operatorname{tr}\Sigma\ge(A-1)c_-$）在 $|A|=\infty$ 时失效。

**命题 4.5（成本轴重述）** 在退化区 $\|m\|=\Theta(\delta^p)$、$\operatorname{tr}\Sigma/G=\Theta(1)$ 下，SA 递推的单步"不增"临界步长 $\eta_{\max}=\Theta(\delta^{2p}G/L)$；结合命题 2.2，$\delta$-无关的 $\eta$ 给 $T=\Omega(\delta^{-2p}/(\eta G))$ 步，取 $\eta=\eta_{\max}$ 则总样本 $TG=\Omega(\delta^{-4p})$。**这是同一个恒等式的重排，不是算法类下界**（不排除"已知方向 + 大步长"）。

**注 4.6（非可积性）** $F=(1-\frac1G)\sum_q\mu_q\sigma_q^{-1}\nabla J_q$ 一般**不是**梯度场：$\mathrm d\beta=\sum_q\mu_q\,\mathrm d(\sigma_q^{-1})\wedge\mathrm dJ_q\ne0$（积分因子不存在）。archive §A 的"curl $\ne0$"是这个坐标无关事实的平直特例；符号律只依赖 $Q$ 的符号，不受此影响。

---

## 5. 已移出主线的结果（`proof/99-archive.md` 索引）

按 `review-r1` §6 移出，**原文保留**在 `proof/99-archive.md`，证明位置（`proof/08`、`proof/09`）未动：

| 旧编号 | 内容 | 移出理由 | archive |
|---|---|---|---|
| 3.9 | 非保守性（curl $\ne0$） | 一行一般事实 + 3-action 计算；无动力学后果；GradAlign 已有 | §A |
| 4.1r/4.1r' | $\|A\|=2$ 精确律、真/伪稳定点 | 被推论 1.4 / 3.0 一行覆盖 | §B |
| 4.1p/c'/d' | 常数 3.204→1.956、离散步长换算 | constant chasing | §C |
| 4.1l/m/n/o | 齐次性、$M$-scaling、hybrid、LOO | 同义反复 / 恒等式重述 / 标准技巧 | §D |
| 4.1x/4.1ai/4.1ab/ac/ad/ag/al | minimax 与估计器设计 | 不是 minimax；优化语义下方向相反；经典先例 | §E |
| 4.1ae/4.1af | 统一主定理、$\delta_{\rm hull}$ 字典 | 并列重组 / 凸包几何实例 | §F |
| 4.1q/y/z/aj | 不平衡逃逸、block-separable、$\sigma$-倾斜、prompt 级分离 | 符号律直接推论 / 平凡事实 / IS 已占 | §G |
| 4.1am/an/aq/ar/as | 共振、批量共振 | 平滑超参；"越补越窄"；$\inf_\delta H=O(1)$ 的表述已在 §2.3 修正 | §H |
| 4.1ao/ap | $0\notin\operatorname{conv}$ 判据、正则单纯形池 | MGDA/Pareto/Gordan 的标准重述 | §I |
| 4.1ak | MDP 归约 | 逐状态镜像不是多 prompt，是"同一任务的相反数"；**主张撤回** | §J |

**补全的 1:1 落点（审稿人 P2 指出第一轮不是 1:1）**：旧编号 4.1a–4.1j、4.1k、4.1s/t/v、4.1ah 的当前落点如下（"折进 §3 的 8.5 映射"者仍在此表列出，便于逐条核对）：

| 旧编号 | 内容 | 现在的落点 |
|---|---|---|
| 注 4.1a | 简写 $D_{\rm sh}=2D$ 的换算 | archive §C（常数换算） |
| 推论 4.1b | 步数下界（标准有界步长假设） | §2.3 第 2 条 |
| 推论 4.1c | 双边同阶率（$p\in[1/4,3/4]$） | 定理 3.4(a) |
| 4.1d / 4.1e | sample std 的加法 / 二次平滑双边界 | 定理 3.5 |
| 4.1f / 4.1g / 4.1h / 4.1i | $K\ge3$ 反例 / 条件化正向 / 有限 $\delta$ 版 / 安全相图 | 定理 3.6 |
| 4.1j | 到负仿射轨道的距离控制（8.5l） | 定理 3.3 的证明（$u_1=\alpha u_0+v$ 分解） |
| 推论 4.1k | 定理 3.2 的多 prompt 实例（8.5m） | archive §B（与 4.1r 合并） |
| 4.1s | 随机轨迹的高概率预算（8.5v/v'） | 只保留**期望版**：§2.3 第 3 条；高概率版（把定理 2.1(d) 的 $\log(1/\beta)$ 与预算相乘）不再单列，并入 archive §C |
| 4.1t | 精确渐近常数 $C_G$ | 定理 3.4(b) |
| 4.1u / 4.1w | 平滑阶数律 / 任意 $|A|$ 的有限步预算 | 定理 3.4(a) |
| 4.1v | one-hot 二值族的零 drift（8.5z） | 推论 3.0 |
| 4.1ah | 匹配律（$J$-progress $=\Theta(\Delta^2)$） | 定理 3.3 |

**提回主线的两条**：8.5aj（$\delta_{\rm hull}$ 几何–预算字典）现在是 **§1.8 命题 1.6**（审稿人 P1-4 认为它是符号律的定量伴随，不该归档；成立）；8.5k（负仿射族）仍在**定理 3.2**。archive §F 的条目保留原文，但指向 §1.8。

保留在正文的判据是：**能由符号律一行推出、或只是常数收紧、或"最优性"在优化语义下方向相反**的条目移出。

---

## 6. 局限与开放（第四轮重写）

1. **对"一般池"没有一条扫过参数族的定理；对一个显式族有（定理 17.4）。** 三条最强结果——符号律（定理 1.1）、$|A|=2$ 的 $\omega$-极限刻画（定理 1.4(ii)）、样本 std 的符号迁移（定理 3.7）——都是几行恒等式或对称性论证的推论；**定理 17.4** 是第一条真正的族定理（对称 one-hot 族、任意 $|A|$、任意 $\mu$、任意 $\sigma$，精确阈值 $\mu_a>1/(1+\sqrt{|A|-1})$）。$|A|=3$ 的边界形状另有三支分类 13.15′ 与**闭式可判定**判据 13.15″（见下条），后者是"对每一类池都可算"而非"对一类池统一"。**第四条**（负支下从任意内点到最差顶点的全局定理）现在有**定理 13.9′-13.9″**：$\omega$-极限 $=\{e_0\}$，**且 $1-\pi_0(t)\sim139.400/t^2$ 于全单纯形无条件成立**（不再限入射集；角点由引理 13.24 的 100 盒证书给出，见 §6 第 8 条）。**13.9′ 的 $\omega$-极限部分现在无任何欠账**（第九轮）：13.13′ 改写为三支穷尽（(A) 紧集上 $\varphi\le-c_0$；(B) 角点且 $\varepsilon\not\to0$ 由边胚 13.12′ 排除；(C) 角点且 $\varepsilon\to0$ 即收敛到 $e_0$），**不再引用 13.14**。速率无条件成立（13.9″ + 引理 13.24）。

**$|A|=3$ 的边界形状：三支（定理 13.15′）与可判定判据（13.15″）**（`proof/13` §13.13）。**第七轮写的"定理 13.15"是假的，已撤**：评审构造了 $K=2$、$\mu=(\frac12,\frac12)$、$r_1=(1,0,-6)$、$r_2=(0,1,-6)$ 的池，(b) 成立（$\Sigma_{01}=0$、$\Sigma_{02}=\Sigma_{12}=+1$）、(a) 也成立，但从 $(0.45,0.45,0.10)$ 出发 $\omega=\{(\frac12,\frac12,0)\}$——**退化边的相对内点**。死因：旧第 2 步的 $c_I>0$ 只是 $120^\circ$ 池的巧合；旧第 4 步（异宿环被排除）无依据。**替代形式**：设 (a) $F$ 在 $\operatorname{int}\Delta_3$ 无零点，则 $\omega(\pi(0))$ 只能是 ① 顶点、② cycle graph、③ 某条退化边（$\Sigma_{ab}=0$）的相对内点（13.15′）；三支中 ①③ 有见证（① $120^\circ$ 池；③ 评审那个池，由**命题 13.18** 给出一个**开集**），② 无见证（open）。再加 (c)：**每条**退化边满足 $C_{ab}\ne0$，或 $C_{ab}=0$ 且 $S_{0,ab}>0$，则第三支不发生（13.15″）。**(c) 是闭式的有限和**：$C_{ab}=\sum_q\frac{\mu_qe_q}{|d_q|}\bigl(1-\frac{e_qd_q}{d_q^2}\bigr)$、$S_{0,ab}=\sum_q\frac{\mu_qe_q}{|d_q|}$，其中 $d_q=r_q(a)-r_q(b)$、$e_q=r_q(c)-r_q(b)$（$c$ 是第三个动作）。**关键事实（命题 13.17，`r10_edges.py`）**：在退化边上 $c_0(p)=\lim_{s\to0}\dot\pi_a/s=\kappa_G\sqrt{p(1-p)}\,C_{ab}$——**$c_0$ 的符号是池常数，不会在 $(0,1)$ 内变号**；$C_{ab}=0$ 时 $c_0\equiv0$ 且 $c_2=\frac{3\kappa_GS_{0}}{2\sqrt{p(1-p)}}$（符号 $=\operatorname{sgn}S_0$）。$C$ **不是 $\Sigma$ 的函数**（同一签名 $(0,-1,-1)$ 下 $C=+0.880/-0.945/0$）。所以 13.15″ 的准确身份是"**假设可判定的条件定理**"：(a) 逐池可判但不可预判（注 13.15a′），(c) 是 $O(K)$ 次算术。
2. **边界动力学只到 $|A|\le3$ 的全局结论。** 已证：定理 13.10（任意 $|A|,K$ 的局部吹起）；$|A|=2$ 的完整定理；$|A|=3$ 的一维完全分类；$120^\circ$ 实例的全局定理 13.9′（$\omega$-极限 $=\{e_0\}$，**且**第十一轮起 **$1-\pi_0\sim139.400/t^2$ 在全单纯形上成立**（定理 13.9″））。未证：**一般池**上 $|A|\ge4$ 的约化流收敛（**没有任何**全局 Lyapunov 函数，§13.8a 证明一般不可积；**注意 one-hot 族不是这个缺口**——那里有显式 $\mathcal L$，定理 17.8-C/G 对任意 $|A|$ 成立）；定理 13.4 的反向。
3. **"正支不收敛到次优顶点"：局部信息必败（定理），全局一致常数开放（猜想）。** 由定理 13.7，$Q/\|\nabla J\|^2=\varepsilon^{-1/2}\Psi_a/G+O(1)$ 且 $\Psi_a(y^\star)=\langle y^\star,\bar\delta\rangle\Lambda(y^\star)$——**两个因子都要正**。故任何只用该不等式在顶点邻域内**局部**信息的排除论证必败（推论 13.7‴）；$\Lambda>0$ 单独不够：本文自己的 $120^\circ$ 池在吸引顶点 $e_0$ 上 $\langle y^\star,\bar\delta\rangle=-1.8537$、比值 $\to-\infty$（$\varepsilon=10^{-8}$ 处 $-678.7$）。字面的**全局**版本是 **Open Question 13.7‴′**（$4000$ 池无反例；第六轮的靶向构造搜索在 $K=3$ 上 $4136$ 个候选里 $0$ 个满足三条条件，见 `proof/13` §13.5.3）。**$\Psi_a\ge0$ 只是必要条件，既未证充分、也未证必要。**第三轮的"反例 13.6′"仍是数值实例。
4. **第四支已删除。** 它没有见证、且"由 $\delta_{\rm hull}$ 控制"在进入该 regime 时退化。正确保留的是 (a) 的 scope：一致常数 $c$ 不存在（注 1.3″），其定量伴随是 §1.8 的 $\pi_{\min}$ 字典（现在**两行证明、无条件**）。
5. **§2 不是逐实例下界，也不是优化下界。** $\Theta(\delta^{-2p})$ 是"估计 $\Theta(\delta^p)$ 的小均值方向需要 $\delta^{-2p}$ 个样本"这一标准事实的重述；唯一价值是关掉"$H=\Omega(1/\delta)$ 可被 $\eta$ 重标度抵消"这条批评。
6. **规模的限制不变**：$|A|=3$、$K\le3$、$90^\circ/120^\circ$ 的等角族，全部结论都在 tabular bandit 上。序列级归约（`proof/16`）只搬代数部分。
7. **随机几何与安全锥只给充分条件**，且已降级为标准工具的推论（§1.7），不声称贡献。
8. **严格性欠账只剩角点壳内的定量增长**（第七轮更新）：引理 13.12 已**删除**（改用边胚 13.12′，一页 Taylor，无需计算机），三张图的符号模式已由**结式 $+$ 精确 Sturm** 证书化（`experiments/r5_q1.py`，exit 0），引理 13.12′ 的 $R_0,R_2$ 闭式与 `r4_checks` §E3 的六个数逐位吻合。**这个洞已经补上（M1，引理 13.24）**：$\rho=y_2^{-2}\mathrm dy_2/\mathrm d\tau\ge\frac15$ 于 $[0,\frac1{16}]\times[0,\frac1{128}]$，由 $100$ 个有理端点矩形盒的外向取整区间算术给出（$\inf=0.2065365$，`r13_corner_cert.py` exit 0，$0.17$ s）。故 13.9″ 无条件。
9. **可复现性纪律**：所有数字由 `experiments/r4_checks.py` 的 stdout 生成（`experiments/r4_checks.out`）；该脚本文件头写明了三处归一化约定（$F$ 的 $\kappa_G$、$h$ 与 $\Lambda$ 的 $\kappa_G$、$Q$ 的 $\kappa_G$）。`r3_checks.py` 保留原样作为第三轮记录，但它 §A5 的 $h$ 漏了 $\kappa_G$（这就是第三轮 $\Lambda$ 差 $3/2$ 倍的原因）。

## 7. 与已有工作的关系

| 工作 | 主要结论 | 与本文的差异 |
|---|---|---|
| Dr. GRPO (2503.20783) | per-prompt std 有 difficulty bias；移除 std | 本文给出**符号律**（何时前进/倒退的精确判据）与**真实成本**，比"bias"更强、更定量 |
| Group-Standard-Deviation Identity (2607.00152) | 任意维、任意 $G$、任意二值 prompt 的精确有限 $G$ 恒等式；大 $G$ 极限隐式优化 $\mathbb E_x[2\arcsin\sqrt{p_x}]$ | 本文定理 3.1 只是两 prompt 耦合 + 混合系数扩展，**不是新机制**；该文没有符号律/成本下界 |
| 2610.10273 / 2601.10201（二值标准化） | 二值 reward 下标准化 GRPO 的 drift 是 $2\arcsin\sqrt p$ 的 score | 单 prompt 的 population 目标已发表；本文的多 prompt 符号律与成本是不同层面 |
| GradAlign (2602.21492) | App. C.3：3 action、非二值 $R=(0,1,3)$、uniform $\pi$ 下期望归一化梯度**不是** $\nabla J$ 的标量倍；Thm 4.2：二值下是正标量倍 | 本文的符号律给出**何时为负**（不定二次型的显式判据）与**开集实例**；非保守性（旧 3.9）只是"不是标量倍"的一个 curl 计算，已移出主线 |
| Nota & Thomas (1906.07073) | "PG 变体不是任何函数的梯度"体裁 | 旧 3.9 属此体裁的具体计算；已归档 |
| Advantage symmetry (2602.05548) | GRAE 的 implicit advantage symmetry | 该对称性是缺陷律的机制先例；本文不声称首次观察到 advantage symmetry |
| Target Policy Optimization (2604.06159) | prompt 权重 $\beta(p_n)$ 的统一视角 | 本文的符号律给 per-prompt std 的精确 $D/B$ 聚合（$|A|=2$）与二次型（一般 $|A|$） |
| REINFORCE++ (2501.03262) / ScaleRL (2510.13786) / SIGNBALANCE (2609.04063) | global / batch-level advantage normalization | **算法层面最大撞车**：global-std 已存在。本文不声称算法首次提出；给出的是定理 4.1/4.2 的精确 drift 与有限步界 |
| Why GRPO Needs Normalization (2601.23135) | population std 下 per-prompt 梯度为 $\nabla J_q/\sqrt{V_q}$；IS-GRPO 修复；**1.5B 实验显示 per-prompt 优于 global** | 符号律解释 worst-case 失效；本文**不声称**平均基准更优；该文实证与本文 worst-case 结论可同时成立 |
| TIC-GRPO (2508.02833) / GMC-GRPO (2610.01896) / U-statistic (2603.01162) | 有限时间界 / 异步偏差 / $(1-1/G)$ 缩放 | 本文的精确抵消说明其 batch 结论不能直接用于 $J$；global-std 去掉 $B^2=O(1/G^2)$ 地板 |
| Mei et al. 2020 / Agarwal et al. 2021 | tabular softmax PG 全局收敛 | 定理 1.2(a) 是"gradient-related 向量场 + 无伪稳定点"的重述，常数 $c$ 来自符号律；**不是新收敛定理** |
| MGDA / PCGrad / Gordan / Duchi–Namkoong / Chebyshev 中心 | $0\in\operatorname{conv}$、minimax 估计、投影 | 旧 4.1x/ai/ao/ap 全是这些的重述，已归档（archive §E/§I）；本文不声称其中任何数学是新的 |

**新颖性声明（收敛后的版本）**：检索范围内没有直接先验的是三样：(i) **符号律作为不定二次型判据**（含 $K=2$ 阈值与 $K\ge3$ 的开集实例）；(ii) **统计可分辨性的 $\Theta(\delta^{-2p})$ 成本**（把"drift 小"翻译成样本数）；(iii) 镜像族上的两个**精确常数** $C_G,C'_G$。三者都不是新机器，而是"没人愿意花时间算/写下来的判据与常数"。

---

## 8. 数值常数、DAG 与脚本

**主定理计数**（下表与 §10 标题一致；**标号数**与**定理数**是两套口径：`r17_dag.py` 统计的是被 curated `STATUS` 标记且被 DAG 提取的**节点**（$52$ 个，unconditional $47$ + conditional $5$），下表统计的是**主定理**（$22$ / $3$ / $5$）。两者不能混用；DAG 的 $C=5$ 比主表的 $C=3$ 多出的两个是 **17.9b**（二分定理）与 **17.8-F**（(H4) 下的技术引理），它们不是主定理）：

| 类别 | 计数 | 代表 |
|---|---|---|
| **无条件已证** | **22**（+ 若干推论/引理） | 11.3、13.5、13.9′、**13.9″**、13.19、**13.24**、13.16、**13.17**、13.20、13.22、13.23、**17.8-A（修正后）**、**17.8-C**、**17.8-G（$\varepsilon=0$ 的全局定理，$=$ 推论 17.8-C2）**、**17.8-I（$|A|=3$；$g\ge0.087$ 的 $256\times400$ 区间证书）**、**17.8-J**（17.8-I 的 $\mu$-球 $r=0.06$ 延拓，同一 $\varepsilon_1$）、**13.26（M6-1，第二十六轮升级）**、**17.8-B（不变性判据）**、**17.8-D1**、**17.8-D（反学习开锥）**（后三条第二十七轮新增）、**定理 20-A/20-B**（任意 $K\ge3$、单一假设 $(\mathrm H_\Lambda)$：$\{\varepsilon<\varepsilon_1(\mu)\}$ 整片盆地 $+$ 速率）、**命题 20-C**（认证反例：$(H)$ 余量 $0.76\%$ 却 $\Lambda<0$，$\varepsilon$ 先涨 $6.3\%$） |
| **认证反例（无条件）** | 1 | **命题 20-C**：$(H)$ 余量 $0.76\%$ 但 $\Lambda<0$、$\varepsilon$ 先涨 $6.324\%$ —— 证明 $(H)$ 单独不够、$(\mathrm H_\Lambda)$ 是 sharp 的 |
| **条件已证** | 3 | 13.15′（(a)）、13.15″（(a)+(c)）、16.5（对称初值） |
| **open** | **5** | O-1、O-2、O-3、O-4、O-6（O-5 已于第二十六轮关闭） |

**数值常数与脚本**：$|A|=3$ 的 17.8-I 用 $\mu=(\frac12,\frac3{10},\frac15)$、$\delta=\frac1{10}$：$\sup M_\Theta\le0.117505$（$16\times200$ 盒）、$\inf|\Phi|\ge0.06430156$（$6000$ 盒）、$g_0=0.087$（$256\times400$ 盒给 $0.087923$，真值 $0.090750$）、$\varepsilon_1=s_{\max}^2=0.366025$（$s_{\max}=0.605$）、速率 $4/\Lambda^2\in[201.7063604138700,201.7063604138702]$（区间牛顿，`r25` §6；宽度 $2.9\times10^{-24}$）。定理 20-A/20-B 的 $\Lambda_0=\kappa_G\frac{K}{K-1}(\mu_a-\sqrt{1.05}\,\|\mu_{-a}\|_2)$ 是**解析**的（$\sqrt{1.05}$ 来自注 20.4 的多项式正性），$M_\Lambda$ 的数值只作对照。脚本：`experiments/r25_t3_cert.py`（全部常数，exit 0）、`r23_eq_pos.py`（平衡点枚举与 $0.569698/0.456468$）、`r22_holder.py`（(H4) 的 $\lambda_0$）、`r17_dag.py`（DAG）。**所有数字来自脚本 stdout；`proof/17` 的 §17.8.7 是 17.8-I 的完整证明**。

## 9. 两个月尺度的工作计划（**无时间裁剪**）

**规矩**：本文件此后不以"来不及/只有一周/先降级"作为任何陈述的理由。降级的唯一合法理由是数学的：命题为假、或缺少一个已明确定位并写清缺什么的引理。每个"open"必须写成"**卡在哪一步**"。

**历史：第十一轮的 13.9″ 曾被第八轮审查降级（现由 M1 解决）**：它当时写的"无条件"依赖引理 13.19 的 step (2)，而该步在 $y=1$ 处为假（$\varphi(1)=0$）。当时的正确形态是 13.9″（在旧条件 (H-corner) 下）：$\pi\to e_0$ 后约化方程渐近自治、引理 13.19 给"$y\to y^\star$ 或 $y\to1$"、再用 (H-corner) 排除后者。**缺的正是角点壳**——第十一轮那句"13.14 不再挡任何定理"已撤回。

下面六项按"能做完"排，每项给出**验收条件**（不是时间）。**第八轮后 9.0 排在第一位**：它是唯一让 13.9″ 配叫定理的一步。

### 9.0 角点 —— **已完成（M1，引理 13.24）**

**交付**：分解式（无 $0/0$）+ $100$ 个有理端点矩形盒的外向取整区间证书，$\inf\rho=0.2065365\ge\frac15$ 于 $[0,\frac1{16}]\times[0,\frac1{128}]$；脚本 `r13_corner_cert.py` exit 0（$0.17$ s，$100\le200$ 盒）。**13.9″ 已无条件。**

### 9.0b O-1 的慢流形管路线（`reviews/sage-a5.md` Q1）—— **下一阶段主攻，6–8 周**

**目标（statement 草案）** 设 (H) 成立。则锥 $\mathcal B_a$ 内一切初值的 $\omega$-极限落在 $e_a$ 的局部吸引盆内；若 (H4)（$\mu_a>(K-1)^{1/4}\|\mu_{-a}\|_4$）成立，则 $\mathcal B_a\cap\{\pi_a\ge1-\varepsilon_\star\}\subseteq\mathrm{Basin}(e_a)$。

**为什么不能靠单调性** 第二十八轮已证否：$\dot\pi_a>0$ 在锥内可达 $<0$（注 17.8-De，$\pi_a=0.970$ 处 $\dot\pi_a=-6.3\times10^{-6}$）。所以必须用**分区能量捕获**，而不是任何商/乘积单调量。

**路线（两步）**
1. **管外耗散**：$\mathcal T_\delta=\{\|y(\pi)-y^\star\|\le\delta\}$。管外 $\mathrm{Var}_y(w)\ge c(\delta)>0$，把原流下 $\frac{\mathrm d}{\mathrm dt}\mathcal L(y(\pi))$ 写成 $-\frac{\kappa_G}{\varepsilon}\mathrm{Var}+R(\pi,y)$（$R$ 是 $\varepsilon$ 与 $(1-\pi_b)^{-1/2}-1$ 的显式多项式），解出使管外 $\dot{\mathcal L}<0$ 的 $\varepsilon$ 阈值或 $\mu$ 条件。
2. **管内陷阱 + 纵向恢复**：管内 $y\approx y^\star$ 给 $\tilde\lambda(y^\star)\approx\Lambda\sum_b(y^\star_b)^2>0$，故 $\varepsilon$ 小时 $\dot\pi_a>0$ 恢复；证 $\mathcal T_\delta\cap\{\varepsilon\le\varepsilon_0\}$ 正不变。
3. **退一步（若全锥证不出）**：证**高占优条件** $\mu_a\ge C_K\|\mu_{-a}\|_2$（$C_K>1$）下的"全锥 $\subseteq$ 盆地"，以及一般 (H) 下的"顶锥截段 $\subseteq$ 盆地"。这两条比全锥弱但都是真定理，且 $C_K$ 可与 (H4) 的 $(K-1)^{1/4}\|\cdot\|_4$ 挂钩。

**验收条件**：(a) $R(\pi,y)$ 的显式上界（sympy，精确）；(b) 至少一条 $\dot{\mathcal L}<0$ 的**可判定**充分条件（闭式有限和，或 ($\mu,\varepsilon$) 的一个显式区域）；(c) 若只能做到第 3 步，必须给出 $C_K$ 的显式值并注明 scope。

**与已交付的关系**：定理 17.8-G（$\varepsilon=0$ 全局）与 17.8-H（$\varepsilon>0$ 局部）已分开陈述；本项就是把 (T3)（慢流形管）补上、把 17.8-H 的"相对邻域"扩到锥。**不做的后果**：题名里的"参数锥"依然精确（$\sigma$ 侧严格开），但"渐近吸引盆"只能是局部的。

### 9.0c (T3) 的 $K=3$ 版：**"锥 $=$ 盆地"的第一个定理**（`review-r13.md` 的下一阶段主攻；本轮不做）

**为什么先做 $K=3$**：图表是 $2$ 维，P–B 三分 $+$ 指标定理 $+$ 17.9a（内点版）全都可用；而 $|A|\ge3$ 的一般 $K$ 需要 Conley 指标或 (T3) 本身。这一条是**把 17.8-D 从"局部盆地 $+$ 参数锥"升级为"锥 $=$ 盆地"**的最短路径。

**Statement 草案（$K=3$）** 设 $|A|=3$、$r_q=\sigma_qe_q$、$\mu\in\Delta_3^\circ$ 满足 (H)，$a$ 固定。则存在 $\varepsilon_0=\varepsilon_0(\mu)>0$ 与一个**与 $\varepsilon$ 无关**的开集 $U\supseteq\mathcal B_a\cap\{\varepsilon\le\varepsilon_0\}$，使任意 $\pi(0)\in U$
$$\pi(t)\to e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}\quad(t\to\infty),$$
且对每个 $\sigma$ 在 $\sigma$ 侧开锥 $\mathcal K_{\rm worst}(a,\mu)$ 上 $e_a$ 是**严格最差**动作。也就是说：**锥（在 $\varepsilon$ 小的截段上）就是盆地**。

**两步路线（与 §9.0b 同一台工具，但只在 $K=3$ 上做）**
1. **$\varepsilon$-一致的管外耗散**：在 $\mathcal B_a\cap\{\|y-y^\star\|\ge\delta\}$ 上用 $\mathrm{Var}_y(w)\ge c(\delta)>0$ 与 17.9 的展开 $\dot{\mathcal L}=\sqrt\varepsilon[-\frac{\kappa_G}2\mathrm{Var}+O(\varepsilon)]$ 得到 $\dot{\mathcal L}\le-c'(\delta)\sqrt\varepsilon$ **对一切 $\varepsilon\le\varepsilon_1(\delta)$ 成立**；配合 17.9a 的内点版把轨道压进管 $\mathcal T_\delta$。
2. **管内纵向恢复**：$\mathcal T_\delta$ 内 $\tilde\lambda\ge\lambda_0(\delta)>0$（由 17.8-G 第 1 步的平衡点正性 $+$ 连续性），于是 $\dot\pi_a\ge\kappa y$ 恢复单调；证 $\mathcal T_\delta\cap\{\varepsilon\le\varepsilon_0\}$ 正不变。**$K=3$ 时补上 P–B：若 $\omega$ 含内部非平衡点则周期轨，指标定理要求其内含平衡点，与"内点平衡点唯一"矛盾**——这一步在 $K=3$ 是免费的，$K\ge4$ 不是。

**验收条件**：(a) 管外耗散的常数 $c'(\delta)$ 与阈值 $\varepsilon_1(\delta)$ **显式**（sympy，精确）；(b) 管内的 $\lambda_0(\delta)$ 显式；(c) $K=3$ 上给出"锥 $\cap\{\varepsilon\le\varepsilon_0\}\subseteq$ 盆地"的完整证明（含 P–B + 指标定理）；(d) 若只能做到"某个 $\delta$ 下的管"，必须写明 $\delta$ 与 $\varepsilon_0$ 的依赖。**(e) 第三十一轮的降级条款**（`review-r13` 允许的口径）：**若第 1、2 步成功而第 3 步失败**，定理降级为"**$\mathcal T_\delta$-管上的盆地**"——"存在 $\delta>0$ 使 $\mathcal T_\delta\cap\{\varepsilon\le\varepsilon_0\}\subseteq\mathrm{Basin}(e_a)$，且 $\varepsilon$ 在管内单调 ⟹ $\pi(t)\to e_a$、$1-\pi_a\sim4/(\Lambda^2t^2)$"，并在 §10 的"不主张"里写明"锥 $\subseteq$ 盆地"未证。这一版**今天就可投**（管与常数全显式），只是不如"整条锥"强。

**第 1、2 步的进度（第三十一/三十二轮，`experiments/r24_tube.py`）** 取 $\mu=(\frac12,\frac3{10},\frac15)$、$\delta=\frac1{10}$、角点带 $\eta=\frac1{100}$：$c(\delta)=\inf\mathrm{Var}=\mathbf{4.3721\times10^{-4}}$、$\lambda_0=\inf\tilde\lambda=\mathbf{6.9017\times10^{-2}}$、$c'=\frac{\kappa_Gc}{4}=\mathbf{7.287\times10^{-5}}$。**第三十二轮的关键结构改进**：把 $\dot y$ 写成**无相消**的精确恒等式（sympy 残差 $0$）
$$\dot y=\varepsilon\,y(1-y)\,\Psi,\qquad \Psi:=y\Phi_1-(1-y)\Phi_2,\qquad \Theta:=\sqrt\varepsilon\,\Psi\ \text{在}\ \varepsilon=0\ \text{有限},\ \ \Theta(0,y)=-\kappa_G\Phi .$$
（旧形式 $\dot\pi_1/\varepsilon+\pi_1\dot\pi_0/\varepsilon^2$ 有 $O(\varepsilon^{-3/2})$ 项相消到 $O(\sqrt\varepsilon)$——这正是盒界被压到 $10^4$ 的原因。）于是余项变成
$$R:=\mathcal L'\,y(1-y)\,\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon},\qquad \dot{\mathcal L}=\sqrt\varepsilon\Bigl[-\frac{\kappa_G}{2}\mathrm{Var}+\varepsilon R\Bigr],$$
$R$ 有**显式闭式** $R(0,y)$（见脚本），采样 $\sup|R|=\mathbf{5\times10^{-4}}$。**（第三十三轮撤回旧盒界）** $C_1=1.39\times10^4$ 那次计算用了**错误的根式区间**（$y^{3/2}$ 被算成 $y^{3/4}$，已修），修正后 $C_1=3.136\times10^4$——比原来的更松，说明"对 $\mathcal L'$ 与 $r_1$ 分别取盒再相乘"这条路从一开始就不可用；该路已由 17.8-I 的精确恒等式取代（$M_\Theta\le0.117505$、$\varepsilon_1=0.366025$，严格证书）。

**状态**：**本轮不做**。已就位的零件：17.8-G（$\varepsilon=0$ 的图上全局，任意 $|A|$）、17.9/17.9a/17.9b（原流的展开与二分）、17.8-B（锥不变）、17.8-D1（无内点平衡点）。缺的正是 (a)(b) 两个显式常数与 $K=3$ 的 P–B 收尾。

### 9.1 13.15 三支的 ② 支（cycle graph）：判定存在或不存在

**现状**：① ③ 有见证；② 无。

**卡点（数学的）**：需要一条从 $e_a$ 出发又回到 $e_a$（或 $e_a\to e_b\to e_a$）的轨。在 $|A|=3$ 的顶点图里，$y$ 是**一维**，故"离开 $e_a$"只能沿 $\varphi_a$ 的不稳定零点；"回到 $e_a$"要求 $\Lambda_a(y)>0$ 于回程。所以**必要条件是 $\Lambda_a$ 在 $e_a$ 图上变号**。

**路线**：
1. 证明必要条件：cycle graph $\Rightarrow$ 某个顶点图上 $\Lambda$ 变号且 $\varphi$ 有稳定/不稳定零点对。
2. 在满足必要条件的池族上做**定向搜索**（不是随机撒点）：固定 $e_a$ 图的两个零点结构，扫 $K\in\{2,3\}$、$\mu$，用高精度积分检测"轨在顶点间循环"（诊断量：$\pi_a$ 的局部极小值的单调性）。
3. 若找到：写成分支 ② 的见证（与 ① ③ 同级）。
4. 若找不到：证明不可能。可用的结构是：$\dot\varepsilon=-\varepsilon^{3/2}\Lambda$ 使 $\varepsilon$ **在两个 Λ 变号点之间单调**；配合图上 $y$ 的一维性，可把二维流压成"$\varepsilon$ 单调段 + $y$ 的一维过渡"的拼接，再证明拼接不能闭合。

**验收**：要么给出一个满足 (a) 且 $\omega$ 是 cycle graph 的显式池（含数值证书），要么给出"cycle graph 不存在"的定理（含上面第 4 步的完整证明）。

### 9.2 13.15″ 的残余格（$C_{ab}=0,S_{0,ab}=0$）：三阶系数

**状态（第十一轮）：已完成到第三阶**（命题 13.20）——闭式 $\alpha,\beta$ 给出 $\dot\pi_a=s^2\alpha$、$\dot\pi_c=s^3\beta$；$\alpha$ 在 $(0,1)$ 无零点 ⟹ 边不可达；$78$ 个随机残余池里 **$69$ 个**在此判定、$9$ 个需第四阶。$K=2$ 的残余格整格退化（$r_2=-\lambda r_1$，$F\equiv0$，被 (a) 排除），$K\ge4$ 有非平凡成员（已给具名例）。**剩余**：$\alpha$ 有零点的子格 → 第四阶（同一台机器再推一阶）。

**卡点**：需要 $\sigma_q^{-1}$ 的二阶展开，得到

$$
\dot\pi_a=s^2\alpha(p)+O(s^3),\qquad \dot\pi_c=s^3\beta(p)+O(s^4).
$$

**路线**：
1. 用 `r10_edges.py` §A 的同一台机器算 $\alpha,\beta$ 的闭式（rational in $p$，系数是 $\sum_q\mu_q e_q^k d_q^l/|d_q|^m$ 型有限和）。
2. 判据递归化：若 $\alpha$ 在 $(0,1)$ 无零点 ⟹ 边不可达（与 13.15″ 同样的 germ 论证）；若 $\alpha$ 有零点，则继续到四阶。**每一阶都是"一个有理函数的符号问题"**（Sturm 可判）。
3. 证明（或否证）："残余格 ⟹ $\alpha$ 无零点"——若是，则 13.15″ 的假设 (c) 可以完全去掉。

**验收**：$\alpha,\beta$ 的闭式 + 可判定的递归判据（**已交付**，`r11_edge3.py` exit 0）；剩余子格推到第四阶，并把随机池扩到 $\ge500$。

### 9.3 one-hot 族的一般 $(\mu,\sigma)$：参数级刻画

**状态（第十三轮）：主要部分已完成**。命题 17.7（$\Phi$ 与 $\sigma$ 解耦）；**定理 17.8-A**：任意 $|A|\ge3$ 的图上存在**唯一 $\Lambda>0$ 的**平衡点 $\iff\mu_a^2>\sum_{b\ne a}\mu_b^2$（闭式、纯解析；第九轮修正）；**定理 17.8-C**：约化图上流的显式 Lyapunov 函数 ⟹ 图上无环、全局收敛；**命题 17.8-B（第二十七轮改写为不变性判据）**：$\pi$-锥在 $\mu_a=\max_b\mu_b$ 下**正不变**（4 行），$\mu_a<\mu_b$ 时可穿出（精确反例）——第二十四轮"锥是假的"是误判；并新增**定理 17.8-D**（任意 $|A|$ 的反学习开锥）与 **17.8-D1**（(H) $\Rightarrow$ 无内部平衡点，定理 17.8-D/D1）。**剩余**：原流的全局吸引域（$\Phi$ 在 $\varepsilon$ 不小时不保号；$\omega$-极限的非平衡内部不变集未排除）。

**卡点**：一般 $|A|$ 时图是 $(|A|-2)$ 维，"每坐标解同一二次方程 $+$ 标量一致性"（命题 17.3）是隐式的，没有显式开锥。

**路线**：
1. 把命题 17.3 的标量方程写成 $K$ 的**显式多项式** $\Phi_n(K)$（$n=|A|$；每坐标 $w_b(K)$ 是二次方程的根，$\sum_bw_b(K)^2=1$ 消去根号后是 $K$ 的多项式），并用 Sturm 给"平衡点个数 + 每个的稳定性"的完整分类（对任意 $n$）。
2. 求**充分**的显式锥：猜测 $\mu_a>\frac{1}{1+\sqrt{n}}$（对称阈值）**且** $\mu_a$ 是最大分量 ⟹ $e_a$ 吸引；用 1 的多项式证明。
3. 求**必要**条件：用 $\Lambda$ 在重心的符号 + 平衡点的 Schwartz 类论证。
4. 数值：$|A|=3..6$、≥2000 组 $\mu$，判据 vs 积分。

**验收**：对任意 $|A|$ 的可判定判据（Sturm 版）+ 至少一条显式充分锥 + 一致率表。

### 9.4 猜想 13.7‴′（$\Psi_a\ge0$ 处处 $\Rightarrow$ 唯一吸引顶点最优）

**现状**：$4000$ 池无反例；$172$ 个粗网格全正者细分后全失败（实际都去最优顶点）。

**卡点**：需要把"$\Psi_a\ge0$ 于图"与"$y^\star$ 处 $\langle y^\star,\bar\delta\rangle>0$"连起来。$\Psi_a(y)=\langle y,\bar\delta\rangle\Lambda(y)$，所以 $\Psi_a\ge0$ 说的是"$\langle y,\bar\delta\rangle$ 与 $\Lambda$ 同号"。若 $\Lambda(y^\star)>0$，则需 $\langle y^\star,\bar\delta\rangle\ge0$。

**路线**：
1. 把 $\langle y,\bar\delta\rangle$ 写成图上的一次函数：$\langle y,\bar\delta\rangle=\sum_b y_b\delta_b$，$\delta_b=\bar r(a)-\bar r(b)$。
2. 关键引理（待证）：若 $\Psi_a\ge0$ 于图且 $\Lambda(y^\star)>0$，则 $y^\star$ 落在单纯形内 $\{\langle y,\bar\delta\rangle\ge0\}$ 的一侧——这可由"$\Lambda$ 的零点集与 $\langle y,\bar\delta\rangle$ 的零点集的相对位置"给出，两者都是图上的一维代数曲线（$|A|=3$ 时是点集，可用 Sturm 精确比较）。
3. $|A|\ge4$：先做 $|A|=3$ 的完整定理，再看能否用"每个二元子面上的同一论证"归纳。

**验收**：$|A|=3$ 的定理（含证明），$|A|\ge4$ 的明确卡点说明。

### 9.5 审稿人点出的"真活"的收尾

| 项 | 状态 | 剩余 |
|---|---|---|
| `sign_G_exact` 证书化 | **完成**（有理平方根界 + 有理隔离区间） | — |
| 命题 18.1/18.3 的措辞 | **完成**（18.1 降 remark、18.3′ 改写、$N\le K|A|$） | — |
| 注 17.4′ 的 $|A|\ge4$ | **数值一致** | 证明"均匀权重下所有图平衡点 $\Lambda<0$"：用 9.3 的 $\Phi_n(K)$ 把它变成多项式的符号问题 |
| 13.14 的地位 | 重新定位为机制解释 | — |

## 10. 一页摘要（按当前 22 条无条件主定理写）

**题目**：*Per-prompt 方差归一化的精确动力学：符号律、吹起速率与 one-hot 族上任意动作数的**反学习参数锥**及**局部渐近吸引盆***（第二十九轮按 `reviews/sage-a5.md` Q2 的 C1 措辞：**"锥"锚定在 $(\mu,\sigma)$ 参数侧**——那确实是严格开锥——$\pi$ 侧只写"**局部**渐近吸引盆"，不写"锥"；第三十一轮按 `review-r13.md` §0-3 把"渐近"改成"局部"，与摘要一致）

**主张（四段：第 1 段是第三十三轮新增的 17.8-I；后三段沿用第二十九轮按 `reviews/sage-a5.md` Q5 的排序：族 → 一般判据 → 定量高潮）**

1. **整片盆地（一条层级：17.8-I / 17.8-J / 20-A/20-B；提档核心中的核心）。** 三层都断言同一形状"$\{1-\pi_a<\varepsilon_1\}$ 整片是盆地 $+$ 速率 $4/\Lambda(y^\star)^2t^2$"，只是范围不同：**(a)** $K=3$、单池 $\mu=(\frac12,\frac3{10},\frac15)$（17.8-I）：$\varepsilon_1=0.366025$（常数最紧）；**(b)** 同一 $\mu$ 的 $\ell_\infty$ 球 $r_\mu=0.06$（17.8-J）：$\varepsilon_1$ 不变、速率随 $\mu$ 变；**(c)** **任意 $K\ge3$、任意 $(\mathrm H_\Lambda)$ 池**（20-A/20-B，**单一假设**）：$\varepsilon_1(\mu)=\min\{\frac12,\Lambda_0^{(a)}/(2M_\Theta)\}$，$\Lambda_0^{(a)}=\kappa_G\frac{K}{K-1}(\mu_a-\sqrt{1.05}\|\mu_{-a}\|_2)$（显式；$M_\Lambda$ 只作对照）。所以 (a)(b) 是 (c) 在 $K=3$、单池/小球上的特例，不是三条并列的定理。下面先给 (a) 的证明骨架：one-hot、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（满足 (H4)）下，**显式** $\varepsilon_1:=s_{\max}^2=\mathbf{0.366025}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)<\varepsilon_1$ 就有
   $$\pi(t)\to e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}.$$
   证明**不用** $\dot{\mathcal L}\le0$（对任何 $\varepsilon>0$ 都假），而是：$\dot\varepsilon_\tau=-\varepsilon g$（$g\ge0.087$，区间证书）⟹ $\varepsilon\le\varepsilon_0e^{-g_0\tau}$、$\int\varepsilon\,d\tau<\infty$；$O(\varepsilon)$ 余项有界 ⟹ $\int y(1-y)\Phi^2d\tau<\infty$ ⟹ $\Phi(y(\tau))\to0$；$y=0,1$ 由 $\Theta(s,0)=\kappa_G\sqrt{1-s^2}(\mu_0-\mu_2)>0$、$\Theta(s,1)=\kappa_G\sqrt{1-s^2}(\mu_1-\mu_0)<0$ **对一切 $s\le s_{\max}$** 排斥 ⟹ $y\to y^\star$；速率 $\frac{d}{dt}\varepsilon^{-1/2}\to\frac12\Lambda(y^\star)$。**不用 P–B、不用指标定理、不用锥、不用管**。本文不放图：$g$ 的盒证书（$16/32/128/256$ 盒的收敛表）与 $\Phi$ 的单调性是脚本 stdout 与 §17.8.7 的两行推导。

1′. **任意 $|A|\ge3$ 的 one-hot 族（提档核心）。** 图上流有**显式 Lyapunov 函数**
   $\mathcal L=\sum_b(\frac{\mu_a}4y_b^2-\frac{\mu_b}3y_b^{3/2})$，$\dot{\mathcal L}=-\frac{\kappa_G}2\mathrm{Var}_y(w)\le0$，等号刻画平衡点 ⟹ **图上无环**；**一般 $\mu$ 下 $\omega$-极限是某个平衡点**（$\omega$ 连通 $+$ 平衡点有限且孤立；第三十一轮按 `review-r13.md` P1-10 加此限定），**(H) 下是唯一内点平衡点 $y^\star$**（定理 17.8-C/17.8-G，任意 $|A|$）；**存在唯一 $\Lambda>0$ 的内部平衡点 $\iff\mu_a^2>\sum_{b\ne a}\mu_b^2$**（定理 17.8-A，$\Lambda=K\kappa_G\tilde\lambda$；旧稿写成"平衡点存在唯一"，是假 $\iff$），对称情形还原 $\frac1{1+\sqrt{K-1}}$、$K=2$ 还原 $\frac12$。序列级（Prefix-Tabular）：$G_{\rm tree}=\bigoplus_u\pi(u)G_u$、单节点嵌入、前缀平方减速 $4/(\pi(u_0)^2\Lambda^2t^2)$（定理 16.4/16.5）。


**one-hot 族上任意 $|A|\ge3$ 的反学习参数锥与局部渐近吸引盆（定理 17.8-D / 17.8-G / 17.8-H）。** 设 $\mu_a^2>\sum_{b\ne a}\mu_b^2$。则 (1) 原流**没有内部平衡点**（定理 17.8-D1，4 行：内部平衡强制 $\mu_c=s_c/\sum_d s_d$，而 $2s_c^2<\|s\|^2$ 恒成立）；(2) $e_a$ 的**渐近吸引盆** $\mathcal U_a(\mu)$ **含相对邻域**（定理 17.8-H：盆地任意 $K$；速率 $K=3$ 见 17.8-I，$K\ge4$ 的指数速率未证）——$\pi$ 侧只到局部，全局盆地是 O-1。**吹起边界面上的全局定理（17.8-G）在 (H) 下对任意 $|A|$ 无条件成立**（第三十轮：`review-r12.md` 的两行命题给"每个平衡点 $\tilde\lambda>0$"，不需要 (H4)）；(3) 其上的 $\pi$-锥 $\mathcal B_a$ **正不变**（命题 17.8-B：$\mu_a=\max_b\mu_b$ 时 4 行证明；旧稿"锥是假的"是误判，原始反例的 $\mu_0<\mu_1$ 落在 sage 假设之外）；(4) **$\sigma$ 侧的开锥** $\mathcal K_{\rm worst}=\{\sigma:\sigma_a<\min_{b\ne a}\frac{\mu_b}{\mu_a}\sigma_b\}$ 上 $e_a$ 是**严格最差**动作，而相图与 $\sigma$ 无关——**这是命题 18.3′ 的重标定**（逐 prompt 正缩放是流的精确对称），**不是新动力学**；故**对任意 $|A|$，存在非空开锥的奖励尺度，使算法从（同一个 $\mu$ 决定的、**局部**的）非空盆地收敛到严格最差动作**。不依赖 $\Psi_a\ge0$、不依赖 $Q$ 的符号。

2. **流与判据。** per-prompt 标准差归一化把策略梯度流变成
   $\dot\pi_a=\pi_a(\pi_a\Phi_a-\langle\pi^2,\Phi\rangle)$（$\pi\cdot F\ne0$，**不是** replicator）。其与真实梯度的内积是一个**不定二次型** $Q=(1-\frac1G)\mu^\top D_\sigma M\mu$，故"何时反学习"是**可判定的代数问题**（定理 11.3 及 $K=2$/等角族的闭式）。

3. **边界与速率。** 顶点吹起（任意 $|A|,K$）给出 $\sigma_q=\Theta(\sqrt\varepsilon)$、横截流与径向指数 $\Lambda$；在 $120^\circ$ 池上，**任意**内点 $\pi(0)$ 满足 $\pi(t)\to e_0$ 且
   $$1-\pi_0(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}=\frac{139.400}{t^2}$$
   **无条件**——角点由 100 个有理区间盒证书（引理 13.24），无需入射集假设。**并且这条结论在参数开球上稳定**：$\|r-r_0\|_\infty\le\frac1{200}$ 内每个池都没有内部平衡点（定理 13.33；证书是一个多项式不等式 $\Xi\ge7.16\times10^7$，其链条是 $F=0\iff A=B=0\Rightarrow\beta\propto(\mu_q\Delta_{q,0})\times(\mu_q\Delta_{q,2})$；关键是退化边 $\Sigma_{01}=0$ 使两个二次式共享根 $u_0$），配合 (ii)(iii) 的区间证书得**定理 13.26 (M6-1) 无条件**。


**最强的五条**（第三十三轮按 `sage-a6` 重排：**17.8-I 排第一**——它是 one-hot 族上唯一对整片图表成立的结论（对那个显式 $\mu$））：① **定理 17.8-I**（$|A|=3$、one-hot、(H)：$\varepsilon<0.366025$ 的**整片**图表都是 $e_a$ 的盆地，速率 $4/(\Lambda^2t^2)$，积分论证（不是 LaSalle），不用 P–B）；② 符号律（定理 1.1/11.3）；③ 17.8-A $+$ 17.8-G（任意 $|A|$ 的闭式判据 $+$ $\varepsilon=0$ 层全局）；④ 17.8-D（参数锥 $+$ 局部盆）；⑤ 13.9″（$120^\circ$ 池全单纯形 $139.400/t^2$）。旧排序（第二十九轮按 `sage-a5` Q5 的同步版，保留备查：**§10 的主张顺序**是 族 → 一般判据 → 定量高潮——注意 `## 摘要` 仍以符号律开头（那里加了"阅读顺序"指针），所以第三十一轮按 `review-r13.md` §0-3 把这里的"摘要"改成"§10 主张"；本行的"最强"排序是**作者对贡献强度的判断**，与两者都不必同序）：① **符号律作为不定二次型**（定理 1.1/11.3 + $K=2$ 阈值 + $K\ge3$ 开集反例）——全文唯一"一般 $K$、一般 $|A|$、可引用"的判据，也是叙事支点；② **定理 17.8-D**（任意 $|A|$ 的反学习开锥：无内部平衡点 $+$ $\pi$-锥不变 $+$ $\sigma$-锥上的最差动作 $+$ 速率）；③ **17.8-A $+$ 17.8-C**（闭式判据 $+$ 图上显式 Lyapunov，任意 $|A|$）；④ **13.9″**（唯一无条件的全单纯形速率，但 scope 是一个池）。

**明确不主张**：一般 $K\ge3$ 的 cycle-graph 充要判据；one-hot 原流的**全局**吸引域（O-1 $=$ $(E)$：$Z=\{\Lambda\le0\}$ 上无捕获集；$K=3$ 时 $Z$ 已非空——$\mu=(0.426,0.374,0.200)$ 满足 $(H)$ 但 $\min\Lambda<0$）；**$\varepsilon>\varepsilon_1=0.366025$ 的原流盆地**（大 $\varepsilon$ 处 $\dot{\mathcal L}$ 可变号，均匀 $4000$ 内点有 $42.5\%$ 满足 $\dot{\mathcal L}>0$；要覆盖它需**二维原流**上的 P–B $+$ 指标定理，本文不做）；**$\pi$-锥含于吸引域**（注 17.8-Da：锥给持久性，不给收敛）；State-Tied 参数共享下的序列级结论；13.26 的球半径之外（$\eta_\star=\frac1{200}$ 是显式有理数，不外推）。

**open（5 条，各缺一句）**：

| # | 缺什么 |
|---|---|
| O-1 | one-hot 原流 $\varepsilon\to0$："$\varepsilon$ 不小时谁把 $\pi_a$ 推上去" |
| O-2 | 13.15′ ② 的同宿环 / 2-顶点环 |
| O-3 | 一般 $K$ 的绕环 Poincaré 映射（不可积积分） |
| O-4 | 13.15″ 的 (a)：无无参数判据 |
| O-6 | State-Tied 的跨层干涉项 |

**原 O-5（13.26-full 的 (i)）已关闭**（定理 13.33 $+$ 推论 13.35）。
