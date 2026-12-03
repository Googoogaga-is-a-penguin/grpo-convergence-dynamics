import io, sys

ok = True
p = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
s = io.open(p, encoding='utf-8').read()


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# (P0-3) heading: say exactly which identities are sympy-exact
rep(r"**引理 17.8-I0（$\dot y$ 的无相消形式；sympy 残差 $0$）**",
    r"**引理 17.8-I0（$\dot y$ 的无相消形式；**两条恒等式** sympy 残差 $0$）**",
    "I0 标题")

rep(r"""且 $\Theta:=s\Psi$ 在 $s=0$ 处**有限**、$\Theta(0,y)=-\kappa_G\Phi(y)$（两者都由 sympy 精确核验，残差 $0$）。""",
    r"""且 $\Theta:=s\Psi$ 在 $s=0$ 处**有限**、$\Theta(0,y)=-\kappa_G\Phi(y)$（这两条——恒等式本身与 $\Theta$ 的极限——由 sympy `simplify` 精确核验，残差 $0$，脚本 §0/§1）。""",
    "I0 精确性措辞")

# (P0-1/P0-4) lemma I1: fixed-point range + endpoint argument + strictness note
rep(r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.3136}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.137315}$$
（`r25_t3_cert.py`：$y$ 分 $200$ 盒、$s$ 取一盒 $[0,0.56]$，即 $\varepsilon\le0.3136$；**无相消**形式""",
    r"""$$M_\Theta:=\sup_{0<\varepsilon\le0.3149}\ \Bigl|\frac{\Theta(\varepsilon,y)-\Theta(0,y)}{\varepsilon}\Bigr|\ \le\ \mathbf{0.137507}$$
（`r25_t3_cert.py`：$s_{\max}=\mathbf{0.5611}$ 由**不动点** $s=\sqrt{\varepsilon_1(s)}$ 定出（脚本 §3 打印 $6$ 轮迭代：$0.3\to0.627\to0.534\to0.568\to0.556\to0.560\to0.559$）；$y$ 分 $200$ 盒、$s$ 取一盒 $[0,0.5611]$；**无相消**形式""",
    "I1 不动点数值")

rep(r"""**定理 17.8-I** 设 $|A|=3$、$r_q=\sigma_qe_q$、$\mu$ 满足 (H)（本文件取 $\mu=(\frac12,\frac3{10},\frac15)$ 作证书）。则存在**显式**
$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.137315}=\mathbf{0.3122}\ }$$
（**自洽性**：$M_\Theta$ 的证书范围是 $\varepsilon\le0.3136$，而 $\varepsilon_1=0.3122<0.3136$——证书覆盖了结论所需的全部 $\varepsilon$；脚本里有断言 `eps1 <= s_max^2`，不成立即 exit $1$。）
使**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 满足 $1-\pi_a(0)\le\varepsilon_1$ 都有""",
    r"""**定理 17.8-I** 设 $|A|=3$、$r_q=\sigma_qe_q$、$\mu$ 满足 (H)（本文件取 $\mu=(\frac12,\frac3{10},\frac15)$ 作证书）。则存在**显式**
$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.137507}=\mathbf{0.3117}\ }$$
（**自洽性**：$M_\Theta$ 的证书范围是 $\varepsilon\le s_{\max}^2=0.3149$，而 $\varepsilon_1=0.3117<0.3149$——证书覆盖了结论所需的全部 $\varepsilon$；脚本里有断言 `eps1 <= s_max^2`，不成立即 exit $1$。）
使**任意** $\pi(0)\in\operatorname{int}\Delta_3$ 满足 $1-\pi_a(0)\boldsymbol{<}\varepsilon_1$ 都有""",
    "定理框 + 严格不等号")

# (P0-4) proof step (1): replace the bogus "unique zero => bound" with the real argument
rep(r"""(1) $\inf|\Phi|$：$\Phi(0)=-\mu_a+\mu_2=-\frac3{10}$、$\Phi(1)=\mu_a-\mu_1=+\frac15$ **都非零**（sage-a6 的关键观察 ✓ 已核验），$\Phi$ 在 $(0,1)$ 的唯一零点为 $y^\star$（Sturm，§17.8.3），且 $|\Phi|$ 在**整个** $\{|y-y^\star|\ge\frac1{10}\}$（**含两角点**）上 $\ge\mathbf{0.064302}$（区间证书：把该集合放大成有理集 $\{|y-y_s|\ge\frac1{10}-10^{-9}\}$（$y_s$ 是 $y^\star$ 的 $10^{-15}$ 有理近似，放大后的集合包含原集合），分 $6000$ 个有理盒，每盒取 $\Phi$ 的区间包围到 $0$ 的距离，下确界即得）。""",
    r"""(1) $\inf|\Phi|$：$\Phi(0)=-\mu_a+\mu_2=-\frac3{10}$、$\Phi(1)=\mu_a-\mu_1=+\frac15$ **都非零**（sage-a6 的关键观察 ✓ 已核验），$\Phi$ 在 $(0,1)$ 的唯一零点为 $y^\star$（Sturm，§17.8.3）。**定量下界不靠"唯一零点"这种无效推理**，而是两条独立理由：
  (i) **区间证书**：把 $\{|y-y^\star|\ge\frac1{10}\}$ 放大成有理集 $\{|y-y_s|\ge\frac1{10}-10^{-9}\}$（$y_s$ 是 $y^\star$ 的 $10^{-15}$ 有理近似，放大集包含原集），分 $6000$ 个有理盒，每盒取 $\Phi$ 的区间包围到 $0$ 的距离，下确界 $\ge\mathbf{0.064302}$（脚本 §2）；
  (ii) **解析定位 argmin**：$\Phi''=\frac{\mu_1}{4y^{3/2}}-\frac{\mu_2}{4(1-y)^{3/2}}$ 只有一个零点 $y_{\rm infl}$（由 $(y/(1-y))^{3/2}=\mu_1/\mu_2=\frac32$ 给 $y_{\rm infl}=0.5672$）。在 $[0,y^\star-\frac1{10}]=[0,0.5091]\subset[0,y_{\rm infl})$ 上 $\Phi''>0$，$\Phi'$ 严格增且 $\Phi'(0^+)=-\infty$、$\Phi'(y^\star-\frac1{10})=+0.648>0$，故 $\Phi'$ 恰有一个零点（$\Phi$ 的唯一极小），$|\Phi|=-\Phi$ 的最小值在**端点**；在 $[y^\star+\frac1{10},1]=[0.7091,1]\subset(y_{\rm infl},1]$ 上 $\Phi''<0$，$\Phi'$ 严格减且 $\Phi'(y^\star+\frac1{10})>0$、$\Phi'(1^-)=-\infty$，故 $\Phi'$ 恰有一个零点（$\Phi$ 的唯一极大），最小值也在**端点**。于是 $\inf|\Phi|=\min\{|\Phi(0)|,\,|\Phi(y^\star-\frac1{10})|,\,|\Phi(y^\star+\frac1{10})|,\,|\Phi(1)|\}$，**argmin 在 $y^\star+\frac1{10}$**（$|\Phi|=0.06434$；其余三点 $0.30,\,0.06483,\,0.20$），与 (i) 的证书一致。""",
    "证明 (1)")

# (P0-5) strict inequality inside the estimate
rep(r"""$$\frac{d\mathcal L}{d\tau}\le-\frac{y(1-y)}2|\Phi|\Bigl[\kappa_G|\Phi|-\varepsilon M_\Theta\Bigr]\le0\qquad(\varepsilon\le\varepsilon_1),$$""",
    r"""$$\frac{d\mathcal L}{d\tau}\le-\frac{y(1-y)}2|\Phi|\Bigl[\kappa_G|\Phi|-\varepsilon M_\Theta\Bigr]\le0\qquad(\varepsilon\le\varepsilon_1),$$
且当 $\varepsilon<\varepsilon_1$ 时括号 $\ge\kappa_G|\Phi|-\varepsilon_1M_\Theta\ge\kappa_G(\inf|\Phi|-|\Phi|)+\ldots$ 在 $y\ne y^\star$ 处**严格为正**（因为 $\varepsilon_1M_\Theta=\kappa_G\inf|\Phi|$ 而 $|\Phi|>\inf|\Phi|$）——这正是陈述里用**严格**不等号 $1-\pi_a(0)<\varepsilon_1$ 的原因（$\varepsilon=\varepsilon_1$ 时括号在 argmin 点恰为零，LaSalle 的等号集会多出一个点）。""",
    "严格化说明")

# (P0-3) strictness note after lemma I1
rep(r"""**定理 17.8-I** 设 $|A|=3$""",
    r"""**（严格性说明，`review-r14` P0-3）** 引理 17.8-I1 里的 cf 是 $(\Theta-\Theta_0)/s^2$ 的**无相消改写**；该改写的**符号**恒等 sympy 未能封闭（根式分支表示不同，`simplify` 返回非零残式），目前的证据是 $500$ 个随机点上**数值吻合到 $1.2\times10^{-10}$**（脚本 §1 自打印这句话）。所以 I1 的严格性**条件于这个代数恒等式**；完全 cf-free 的证书（对 $D$ 直接做区间：$s\ge s_0$ 用 $s$-分盒，$s<s_0$ 用 $\partial\Theta/\partial(s^2)$ 的均值界）列为 §9.0c 的下一步。两条**结构性**恒等式（$\dot y=\varepsilon y(1-y)\Psi$ 与 $\Theta(0,y)=-\kappa_G\Phi$）不依赖 cf，是 sympy 精确核验的。

**定理 17.8-I** 设 $|A|=3$""",
    "I1 严格性说明")

# (P1-14) duplicate label
rep(r"**推论 17.8-C3****推论 17.8-C3**", r"**推论 17.8-C3**", "重复标签")

io.open(p, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
