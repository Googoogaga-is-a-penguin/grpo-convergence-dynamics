import io, sys

p = '/home/ithea/projects/rl/grpo/proof/17-onehot.md'
s = io.open(p, encoding='utf-8').read()
ok = True


def rep(a, b, tag):
    global s, ok
    if a in s:
        s = s.replace(a, b, 1)
        print("ok", tag)
    else:
        ok = False
        print("MISS", tag)


# ---------- N1: the tau-time decay is -eps*g (not -eps^2*g)
rep(r"""(1) **$\varepsilon$ 的衰减**：由原流 $\dot\varepsilon_t=\dot\pi_1+\dot\pi_2$ 的精确展开（脚本 §5，$g$ 就是 $-\dot\varepsilon_t/\varepsilon^{3/2}$ 的极限函数），在证书盒内
$$\frac{d\varepsilon}{d\tau}=-\varepsilon^2g(\varepsilon,y)\le-g_0\varepsilon^2\quad\Longrightarrow\quad
\varepsilon(\tau)\le\frac{\varepsilon_0}{1+g_0\varepsilon_0\tau},\qquad \int_0^\infty\varepsilon^2\,d\tau\le\frac{\varepsilon_0}{g_0}<\infty .$$
(2) **$\int y(1-y)\Phi^2$ 有限**：用 $2ab\le a^2+b^2$（取 $\eta=\frac{\kappa_G}4$）把余项吸收一半，
$$\frac{d\mathcal L}{d\tau}\le-\frac{\kappa_G}4y(1-y)\Phi^2+\frac{M_\Theta^2}{16\kappa_G}\varepsilon^2
\quad\Longrightarrow\quad
\frac{\kappa_G}4\int_0^\infty y(1-y)\Phi^2\,d\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M_\Theta^2}{16\kappa_G}\cdot\frac{\varepsilon_0}{g_0}<\infty .$$""",
    r"""(1) **$\varepsilon$ 的衰减**：由 $\mathrm d\tau=\sqrt\varepsilon\,\mathrm dt$ 与 $\dot\varepsilon_t=-\varepsilon^{3/2}g(\varepsilon,y)$（原流 $\dot\varepsilon_t=\dot\pi_1+\dot\pi_2$ 的精确展开，脚本 §5）得
$$\frac{d\varepsilon}{d\tau}=\varepsilon^{-1/2}\dot\varepsilon_t=-\varepsilon\,g(\varepsilon,y)\le-g_0\varepsilon\quad\Longrightarrow\quad
\varepsilon(\tau)\le\varepsilon_0e^{-g_0\tau},\qquad \int_0^\infty\varepsilon\,d\tau\le\frac{\varepsilon_0}{g_0}<\infty .$$
(2) **$\int y(1-y)\Phi^2$ 有限**：余项是 $O(\varepsilon)$ 且有界，
$$\frac{d\mathcal L}{d\tau}=-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{\varepsilon}2y(1-y)\Phi D\le-\frac{\kappa_G}2y(1-y)\Phi^2+\frac{M_\Theta\|\Phi\|_\infty}{2}\,\varepsilon
\quad\Longrightarrow\quad
\frac{\kappa_G}2\int_0^\infty y(1-y)\Phi^2\,d\tau\le\mathcal L(0)-\mathcal L_{\min}+\frac{M_\Theta\|\Phi\|_\infty}{2}\cdot\frac{\varepsilon_0}{g_0}<\infty .$$""",
    "N1 steps 1-2")

rep(r"""(4) **速率**：由 (1) 的 $\dot\varepsilon_t=-\varepsilon^{3/2}g$，""",
    r"""(4) **速率**：由 (1) 的 $\dot\varepsilon_t=-\varepsilon^{3/2}g$（即 $\frac{d\varepsilon}{d\tau}=-\varepsilon g$），""",
    "N1 step 4")

# ---------- the two exact lines for s*Phi_1, s*Phi_2 before the closed form
rep(r"""**引理 17.8-I2（cf 的推导）** 记 $A(z)=\frac{z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$、$T=\mu_1\sqrt{\frac{y}{1-s^2y}}+\mu_2\sqrt{\frac{1-y}{1-s^2(1-y)}}$。把 $\Phi_c=\kappa_G\sum_q\mu_q(\delta_{cq}-\pi_q)/\sigma_q$ 与 $\sigma_0=s\sqrt{1-s^2}$、$\sigma_1=s\sqrt{y(1-s^2y)}$、$\sigma_2=s\sqrt{(1-y)(1-s^2(1-y))}$ 代入 $\Theta=s[y\Phi_1-(1-y)\Phi_2]$ 直接化简，得""",
    r"""**引理 17.8-I2（cf 的推导）** 记 $A(z)=\frac{z}{\sqrt{1-s^2z}(1+\sqrt{1-s^2z})}$、$T=\mu_1\sqrt{\frac{y}{1-s^2y}}+\mu_2\sqrt{\frac{1-y}{1-s^2(1-y)}}$。把 $\Phi_c=\kappa_G\sum_q\mu_q(\delta_{cq}-\pi_q)/\sigma_q$ 与 $\sigma_0=s\sqrt{1-s^2}$、$\sigma_1=s\sqrt{y(1-s^2y)}$、$\sigma_2=s\sqrt{(1-y)(1-s^2(1-y))}$ 代入，先得**两行精确式**
$$s\Phi_1=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}+\mu_1\sqrt{\tfrac{1-s^2y}{y}}-\mu_2s^2\sqrt{\tfrac{1-y}{1-s^2(1-y)}}\Bigr],\qquad
s\Phi_2=\kappa_G\Bigl[-\mu_0\sqrt{1-s^2}-\mu_1s^2\sqrt{\tfrac{y}{1-s^2y}}+\mu_2\sqrt{\tfrac{1-s^2(1-y)}{1-y}}\Bigr]$$
（`r25_t3_cert.py` §1 对这**两行**也做 sympy 核验；它们只是把 $\sigma_q$ 中的 $s$ 提出来）。于是 $\Theta=y\,(s\Phi_1)-(1-y)(s\Phi_2)$ 的两组 $\mu_1$、$\mu_2$ 项各自合并：
$$y\sqrt{\tfrac{1-s^2y}{y}}+s^2(1-y)\sqrt{\tfrac{y}{1-s^2y}}=\sqrt{\tfrac{y}{1-s^2y}}\bigl(1-s^2(2y-1)\bigr),\qquad
s^2y\sqrt{\tfrac{1-y}{1-s^2(1-y)}}+(1-y)\sqrt{\tfrac{1-s^2(1-y)}{1-y}}=\sqrt{\tfrac{1-y}{1-s^2(1-y)}}\bigl(1+s^2(2y-1)\bigr),$$
即得""",
    "two lines phi1/phi2")

io.open(p, 'w', encoding='utf-8').write(s)
sys.exit(0 if ok else 1)
