import io

p = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
L = io.open(p, encoding='utf-8').read().split('\n')

i0 = next(i for i, l in enumerate(L) if l.startswith('**（严格性说明，`review-r14` P0-3）**'))
i1 = next(i for i, l in enumerate(L) if l.startswith('**注 17.8-I2'))

new = r"""**引理 17.8-I1（$M_\Theta$ 与 $g$ 的证书）** 记 $\delta=\frac1{10}$、$s_{\max}=0.6053$（$\varepsilon\le0.36633$）。则
$$M_\Theta:=\sup_{0<\varepsilon\le s_{\max}^2}\Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.117526},\qquad
g(\varepsilon,y):=-\frac{\dot\varepsilon_\tau}{\varepsilon^2}\ \ge\ \mathbf{0.085}=:g_0 .$$
（`r25_t3_cert.py`：$s_{\max}$ 由**不动点** $s=\sqrt{\varepsilon_1(s)}$ 定出（$0.300\to0.643\to0.595\to0.606\to0.604$，终盒 $0.6053$）；$M_\Theta$ 用 **$16$ 个 $s$-盒 $\times$ $200$ 个 $y$-盒**逐盒包围（$M_\Theta$ 的旧值 $0.1375$ 只分了 $1$ 个 $s$-盒，松在 $s$ 维）；$g$ 的下界是 $121\times400$ 网格上的**数值**下确界 $0.0907$，取 $g_0=0.085$ 留 $6.7\%$ 余量——**这是全文最后一个数值常数**；$g$ 的严格区间证书（结构化求值，避开 $y=0,1$ 的角点）列为 §9.0c 的下一步。）

**引理 17.8-I2（cf 的推导）** 记 $A(z)=\frac{z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$、$T=\mu_1\sqrt{\frac{y}{1-s^2y}}+\mu_2\sqrt{\frac{1-y}{1-s^2(1-y)}}$。把 $\Phi_c=\kappa_G\sum_q\mu_q(\delta_{cq}-\pi_q)/\sigma_q$ 与 $\sigma_0=s\sqrt{1-s^2}$、$\sigma_1=s\sqrt{y(1-s^2y)}$、$\sigma_2=s\sqrt{(1-y)(1-s^2(1-y))}$ 代入 $\Theta=s[y\Phi_1-(1-y)\Phi_2]$ 直接化简，得
$$\Theta=\kappa_G\Bigl[\mu_1\sqrt{\tfrac y{1-s^2y}}-\mu_2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}-(2y-1)\bigl(\mu_0\sqrt{1-s^2}+s^2T\bigr)\Bigr]$$
（脚本 §1 在 $50$ 位精度下核对：与定义式的最大偏差 $2.7\times10^{-51}$）。再用两条**有理化恒等式**
$$\frac1{\sqrt{1-s^2z}}-1=\frac{s^2z}{\sqrt{1-s^2z}\,(1+\sqrt{1-s^2z})},\qquad \sqrt{1-s^2}-1=\frac{-s^2}{1+\sqrt{1-s^2}}$$
（sympy 残差 $0,0$），在 $\Theta-\Theta_0$（$\Theta_0=-\kappa_G\Phi=\kappa_G[-\mu_0(2y-1)+\mu_1\sqrt y-\mu_2\sqrt{1-y}]$）中逐项约去 $s^2$，即得
$$D:=\frac{\Theta-\Theta_0}{\varepsilon}=\kappa_G\Bigl[\mu_1\sqrt y\,A(y)-\mu_2\sqrt{1-y}\,A(1-y)-(2y-1)\Bigl(\frac{-\mu_0}{1+\sqrt{1-s^2}}+T\Bigr)\Bigr].$$
这就是 $M_\Theta$ 的证书所用的**无相消形式**（$s\to0$ 时有限，$A(z,0)=z/2$）。

**定理 17.8-I** 设 $|A|=3$、$r_q=\sigma_qe_q$、$\mu=(\frac12,\frac3{10},\frac15)$（满足 (H) 与更强的 (H4)：$2^{1/4}(\mu_1^4+\mu_2^4)^{1/4}=0.37307<\mu_0$）。则存在**显式**
$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.117526}=\mathbf{0.3648}\ }$$
（**自洽性**：证书盒 $s\le0.6053$ 即 $\varepsilon\le0.36633$，而 $\varepsilon_1=0.3648<0.36633$——证书覆盖结论所需的全部 $\varepsilon$；脚本断言 `eps1 <= s_max^2`。）
使**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 满足 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$ 都有
$$\pi(t)\to e_a,\qquad 1-\pi_a(t)\sim\frac{4}{\Lambda(y^\star)^2t^2}=\frac{4}{9\kappa_G^2\tilde\lambda^2t^2}=\frac{\mathbf{201.7}}{t^2}\quad(t\to\infty).$$

**证明（`review-r15` 修正版）** 先说清**为什么旧的"$\frac{d\mathcal L}{d\tau}\le0$"是错的**：$\Theta=-\kappa_G\Phi+\varepsilon D$ 给出
$$\frac{d\mathcal L}{d\tau}=-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{\varepsilon}2y(1-y)\Phi D,$$
第二项是 $O(\varepsilon)$ 而第一项在 $y^\star$ 附近以 $\Phi^2$ 消失，所以**对每个 $\varepsilon>0$** 都有一条窄带上 $\frac{d\mathcal L}{d\tau}>0$（实测 $\varepsilon=0.1,y=0.61$ 给 $+8.98\times10^{-8}$）——LaSalle 不可用，旧证明作废。改用下面的**积分论证**（不需要 $\mathcal L$ 单调）。
(0) 记 $D=(\Theta-\Theta_0)/\varepsilon$，$|D|\le M_\Theta$（引理 I1），$\Theta_0=-\kappa_G\Phi$；$\dot y_\tau=y(1-y)\Theta$。
(1) **$\varepsilon$ 的衰减**：由原流 $\dot\varepsilon_t=\dot\pi_1+\dot\pi_2$ 的精确展开（脚本 §5，$g$ 就是 $-\dot\varepsilon_t/\varepsilon^{3/2}$ 的极限函数），在证书盒内
$$\frac{d\varepsilon}{d\tau}=-\varepsilon^2g(\varepsilon,y)\le-g_0\varepsilon^2\quad\Longrightarrow\quad
\varepsilon(\tau)\le\frac{\varepsilon_0}{1+g_0\varepsilon_0\tau},\qquad \int_0^\infty\varepsilon^2\,d\tau\le\frac{\varepsilon_0}{g_0}<\infty .$$
(2) **$\int y(1-y)\Phi^2$ 有限**：用 $2ab\le a^2+b^2$（取 $\eta=\frac{\kappa_G}4$）把余项吸收一半，
$$\frac{d\mathcal L}{d\tau}\le-\frac{\kappa_G}4y(1-y)\Phi^2+\frac{M_\Theta^2}{16\kappa_G}\varepsilon^2
\quad\Longrightarrow\quad
\frac{\kappa_G}4\int_0^\infty y(1-y)\Phi^2\,d\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M_\Theta^2}{16\kappa_G}\cdot\frac{\varepsilon_0}{g_0}<\infty .$$
(3) **$y\to y^\star$**：$|\dot y_\tau|\le\frac14\max|\Theta|$ 一致有界，故被积函数 $y(1-y)\Phi^2$ 一致连续，由 (2) 它 $\to0$。$y=0,1$ **排斥**：$\Theta(0,0)=-\kappa_G\Phi(0)=\frac15>0$、$\Theta(0,1)=-\kappa_G\Phi(1)=-\frac2{15}<0$，故 $y$ 小时 $\dot y\ge cy$、$1-y$ 小时 $\dot y\le-c(1-y)$，轨道到不了边界。于是 $\Phi(y(\tau))\to0$；$\Phi$ 在 $(0,1)$ 上唯一零点为 $y^\star$（§17.8.3 的 Sturm）⟹ $y\to y^\star$。
(4) **速率**：由 (1) 的 $\dot\varepsilon_t=-\varepsilon^{3/2}g$，
$$\frac{d}{dt}\varepsilon^{-1/2}=\frac12g(\varepsilon,y)\longrightarrow\frac12g(0,y^\star)=\frac12\Lambda(y^\star),$$
（因为 $g(0,y^\star)=\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$，17.8-A），故 $\varepsilon(t)\sim4/(\Lambda(y^\star)^2t^2)=\mathbf{201.7/t^2}$。$\square$
"""
L = L[:i0] + new.split('\n') + L[i1:]
io.open(p, 'w', encoding='utf-8').write('\n'.join(L))
print("proof 17.8.7 rewritten")
