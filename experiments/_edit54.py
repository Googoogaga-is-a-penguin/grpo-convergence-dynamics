import io, sys

ok = True


def patch(path, pairs):
    global ok
    s = io.open(path, encoding='utf-8').read()
    for a, b, tag in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            print("ok", path.split('/')[-1], tag)
        else:
            ok = False
            print("MISS", path.split('/')[-1], tag)
    io.open(path, 'w', encoding='utf-8').write(s)


proof = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
patch(proof, [
    # F7 + F3: eps1 := s_max^2 (no inf|Phi| in the statement)
    (r"""$$\boxed{\ \varepsilon_1=\frac{\kappa_G\inf_{|y-y^\star|\ge\frac1{10}}|\Phi|}{M_\Theta}=\frac{(2/3)\cdot0.064302}{0.117505}=\mathbf{0.364816}\ }$$""",
     r"""$$\boxed{\ \varepsilon_1:=s_{\max}^2=\mathbf{0.366025}\ }$$""", "F7 定理框"),
    (r"""（**自洽性**：证书盒 $s\le0.605$ 即 $\varepsilon\le0.366025$，而 $\varepsilon_1=0.364816<0.366025$——证书覆盖结论所需的全部 $\varepsilon$；脚本断言 `eps1 <= s_max^2`。**$\inf|\Phi|$ 只用来给一个保守的 $\varepsilon_1$**：证明本身只需要 $\varepsilon<s_{\max}^2=0.366025$ 这一条，换成它定理照样成立。）""",
     r"""（$\varepsilon_1$ **定义**为证书盒的上界，所以"证书范围 $=$ 结论范围"是定义即成立的，不再有悬边；$s_{\max}=0.605$ 只是选盒时让 $M_\Theta$ 够紧的一个值（脚本 §3 的不动点），换更大的盒只会让 $\varepsilon_1$ 变大、$M_\Theta$ 略松。$\inf|\Phi|\ge0.06430156$ 仍由脚本 §2 证书化，但**只是交叉核对，不进入定理**。）""",
     "F7 自洽性"),
    # remove the (0') inf|Phi| step
    (r"""(0′) **$\inf|\Phi|$ 的证书**（定理里的 $\varepsilon_1$ 用它）：$\Phi(0)=-\frac3{10}$、$\Phi(1)=\frac15$ 都非零，$\Phi$ 在 $(0,1)$ 的唯一零点是 $y^\star$（Sturm，§17.8.3）。(a) **区间证书**：把 $\{|y-y^\star|\ge\frac1{10}\}$ 放大成有理集 $\{|y-y_s|\ge\frac1{10}-10^{-9}\}$（$y_s$ 是 $y^\star$ 的 $10^{-15}$ 有理近似），$6000$ 个有理盒给 $\inf|\Phi|\ge\mathbf{0.06430156}$（脚本 §2）。(b) **解析定位 argmin**：$\Phi''$ 的唯一零点是 $y_{\rm infl}=0.5672$（$(y/(1-y))^{3/2}=\mu_1/\mu_2$），两个区间分居两侧且 $\Phi'$ 在各自区间恰有一个零点，故最小值在端点——**argmin 在 $y^\star+\frac1{10}$**（真值 $0.06434$）。两条独立理由一致。
""",
     r"""（$\inf|\Phi|\ge0.06430156$ 由脚本 §2 证书化，但本证明不用它，只作交叉核对。）
""",
     "删 (0′)"),
    # F2: 注 I2' K scope
    (r"""**17.8-H** 是原流在 $e_a$ 的**相对邻域**内的盆地 $+$ 速率；""",
     r"""**17.8-H** 是原流在 $e_a$ 的**相对邻域**内的盆地（任意 $K$）$+$ 速率（**速率只对 $K=3$**，$K\ge4$ 的指数速率未证，17.9b(i) 是条件版）；""",
     "F2 注 I2′"),
    # F4: |Phi|^2
    (r"""在 $y^\star$ 附近 $|Phi|^2$ 太小""", r"""在 $y^\star$ 附近 $|\Phi|^2$ 太小""", "F4"),
    # F5: 2-D vs 1-D
    (r"""对 $|A|=3$，图表是二维，P–B $+$ 指标定理 $+$ 17.9a（排除周期轨/环）原则上可走 13.9′ 的老路；对 $|A|\ge4$，图表是 $(|A|-2)$ 维，P–B 失效""",
     r"""对 $|A|=3$，**原流是二维、图是一维**，P–B $+$ 指标定理 $+$ 17.9a（排除周期轨/环）原则上可走 13.9′ 的老路；对 $|A|\ge4$，图是 $(|A|-2)$ 维（原流仍是二维），P–B 失效""",
     "F5"),
    # Lambda interval + rate
    (r"""（因为 $g(0,y^\star)=\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$，17.8-A），故 $\varepsilon(t)\sim4/(\Lambda(y^\star)^2t^2)=\mathbf{201.7/t^2}$。$\square$""",
     r"""（因为 $g(0,y^\star)=\Lambda(y^\star)=3\kappa_G\tilde\lambda(y^\star)$，17.8-A），故 $\varepsilon(t)\sim4/(\Lambda(y^\star)^2t^2)$；**区间牛顿**（`r25` §6，$\Phi(0.60)<0<\Phi(0.62)$）给 $y^\star\in[0.6090854666436671,0.6090854666436671]$、$\Lambda(y^\star)\in[0.1408218998442415,0.1408218998442415]$，故 $4/\Lambda^2\in[201.7063604138,201.7063604139]$（即 $\mathbf{201.70636\pm10^{-9}}$）。$\square$""",
     "Lambda 区间"),
])

rep = '/home/ithea/projects/rl/grpo/report.md'
patch(rep, [
    # abstract number
    (r"""$\mu=(\frac12,\frac3{10},\frac15)$ 的显式证书给 $\varepsilon_1=\mathbf{0.3648}$""",
     r"""$\mu=(\frac12,\frac3{10},\frac15)$ 的显式证书给 $\varepsilon_1=s_{\max}^2=\mathbf{0.366025}$""", "摘要 eps1"),
    # F6 + eps1 in §10 item 1
    (r"""存在**显式** $\varepsilon_1=\dfrac{\kappa_G\inf_{|y-y^\star|\ge1/10}|\Phi|}{M_\Theta}=\dfrac{(2/3)(0.064302)}{0.117505}=\mathbf{0.3648}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)<\varepsilon_1$ 就有""",
     r"""存在**显式** $\varepsilon_1:=s_{\max}^2=\mathbf{0.366025}$，使**任意**内点 $\pi(0)$ 只要 $1-\pi_a(0)<\varepsilon_1$ 就有""",
     "§10 eps1"),
    (r"""$y=0,1$ 由 $\Theta(0,0)=\frac15>0$、$\Theta(0,1)=-\frac2{15}<0$ 排斥""",
     r"""$y=0,1$ 由 $\Theta(s,0)=\kappa_G\sqrt{1-s^2}(\mu_0-\mu_2)>0$、$\Theta(s,1)=\kappa_G\sqrt{1-s^2}(\mu_1-\mu_0)<0$ **对一切 $s\le s_{\max}$** 排斥""",
     "F6 §10"),
    # F2 in report
    (r"""（定理 17.8-H，速率 $4/(\Lambda_a^2t^2)$）""",
     r"""（定理 17.8-H：盆地任意 $K$；速率 $K=3$ 见 17.8-I，$K\ge4$ 的指数速率未证）""",
     "F2 report"),
    # §8 constants paragraph: eps1 and the rate interval
    (r"""$\varepsilon_1=0.364816$、$s_{\max}=0.605$（$s_{\max}^2=0.366025$）、速率 $201.706/t^2$""",
     r"""$\varepsilon_1=s_{\max}^2=0.366025$（$s_{\max}=0.605$）、速率 $4/\Lambda^2\in[201.7063604138,201.7063604139]$（区间牛顿，`r25` §6）""",
     "§8 常数"),
])

# global number refresh
for path in (proof, rep):
    s = io.open(path, encoding='utf-8').read()
    n1 = s.count("0.364816"); n2 = s.count("0.3648")
    s = s.replace("0.364816", "0.366025").replace(r"\mathbf{0.3648}", r"\mathbf{0.366025}").replace("0.3648", "0.366025")
    io.open(path, 'w', encoding='utf-8').write(s)
    print(path.split('/')[-1], "0.364816:", n1, "0.3648:", n2)

sys.exit(0 if ok else 1)
