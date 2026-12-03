#!/usr/bin/env python3
"""R32 / FA Module 2: General Smooth FA Boundary Blow-Up, Heterogeneous-Margin
Power-Law Spectrum, Structural Blindness of Positivity, and State-Tied
Autoregressive Sequences.

    python3 grpo/experiments/r32_fa_boundary_blowup.py
"""

import math
import numpy as np
import sympy as sp


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# S1: Theorem 25.1 -- General Smooth FA Blow-Up & Tabular Reduction
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Theorem 25.1 (Smooth FA Coupled Blow-Up ODE & Tabular Reduction)")

    # 1a. Sympy exact reduction to tabular Prop 13.2 / Thm 13.10 for A=3, K=2
    eps = sp.Symbol("eps", positive=True)
    y1, y2 = sp.symbols("y1 y2", positive=True)
    d11, d12, d21, d22 = sp.symbols("d11 d12 d21 d22", real=True)
    mu1, mu2 = sp.symbols("mu1 mu2", positive=True)
    kap = sp.Symbol("kap", positive=True)

    # Leading FA formula for single shared tabular policy pi=(1-eps, eps*y1, eps*y2), psi_{q,b} = e0 - e_b
    # bar_psi = y1*(e0-e1) + y2*(e0-e2) = (y1+y2, -y1, -y2)
    # tilde_psi_q = (1/s_q) * (y1*d_{q,1}*(e0-e1) + y2*d_{q,2}*(e0-e2))
    # For tabular: d_{q,b}/s_q = h_{q,b}/mu_q, where h_b = kap * sum_q mu_q * d_{q,b}/s_q
    # Check <bar_psi, tilde_psi_q> with y1 + y2 = 1:
    # (y1+y2) * (y1*d_{q,1} + y2*d_{q,2}) + (-y1)*(-y1*d_{q,1}) + (-y2)*(-y2*d_{q,2})
    # = (y1+y2)*(y1*d_{q,1} + y2*d_{q,2}) + y1^2 d_{q,1} + y2^2 d_{q,2}
    # When y1+y2 = 1: y1(1+y1)d_{q,1} + y2(1+y2)d_{q,2} -> sums to Lambda = sum_b y_b(1+y_b)h_b!
    e0 = sp.Matrix([1, 0, 0])
    e1 = sp.Matrix([0, 1, 0])
    e2 = sp.Matrix([0, 0, 1])
    psi1, psi2 = e0 - e1, e0 - e2
    bar_psi = y1 * psi1 + (1 - y1) * psi2
    h1, h2 = sp.symbols("h1 h2", real=True)
    H_sum = bar_psi.dot(y1 * h1 * psi1 + (1 - y1) * h2 * psi2)
    Lambda_tab = y1 * (1 + y1) * h1 + (1 - y1) * (2 - y1) * h2
    assert sp.simplify(H_sum - Lambda_tab) == 0

    # Also check transverse y1: -y1 * <(psi1 - bar_psi), Hvec> == -y1*(1-y1)*(y1*h1 - (1-y1)*h2)
    trans_fa = -y1 * (psi1 - bar_psi).dot(y1 * h1 * psi1 + (1 - y1) * h2 * psi2)
    trans_tab = -y1 * (1 - y1) * (y1 * h1 - (1 - y1) * h2)
    assert sp.simplify(trans_fa - trans_tab) == 0
    print("Sympy Thm 25.1 tabular reduction (Lambda & transverse Phi): residual = 0 [PASS]")

    # 1b. Nonlinear smooth FA verification: quadratic feature map f_theta(q,a) = theta^T phi(q,a) + 0.5*theta^T A_{q,a} theta
    rng = np.random.default_rng(2501)
    d, K = 4, 2
    A_sizes = [3, 4]
    phi_list = [rng.normal(size=(Aq, d)) * 0.3 for Aq in A_sizes]
    A_mats = []
    for Aq in A_sizes:
        mats = []
        for a in range(Aq):
            M = rng.normal(size=(d, d)) * 0.05
            mats.append(0.5 * (M + M.T))
        A_mats.append(mats)
    # Force a* = 0 along ray v0 = (1, 0.5, -0.3, 0.2) by setting phi[0] larger and A_{q,0} = 0.05*I
    v0 = np.array([1.0, 0.5, -0.3, 0.2])
    v0 /= np.linalg.norm(v0)
    for q in range(K):
        phi_list[q][0] = 2.0 * v0
        for a in range(1, A_sizes[q]):
            phi_list[q][a] = phi_list[q][a] - (phi_list[q][a] @ v0) * v0
        A_mats[q][0] = 0.02 * np.eye(d)
        for a in range(1, A_sizes[q]):
            A_mats[q][a] = -0.01 * np.eye(d)

    r_list = [np.array([2.0, -1.0, 0.5]), np.array([3.0, 1.0, -2.0, 0.0])]
    mu = np.array([0.6, 0.4])
    kap_val = 7.0 / 8.0
    B_P = rng.normal(size=(d, d))
    P_base = B_P.T @ B_P + 0.5 * np.eye(d)

    print("  Nonlinear quadratic-logit FA boundary expansion across eps_max:")
    for R in [4.0, 6.5, 9.0]:
        th = R * v0 + np.array([0.1, -0.2, 0.05, 0.1])
        P_th = P_base + 0.02 * np.tanh(R * 0.1) * np.eye(d)
        eps_q, y_q, s_q, psi_q, bar_psi_q, tilde_psi_q, gradJ_q, u_q, sig_q = [], [], [], [], [], [], [], [], []
        for q in range(K):
            Aq = A_sizes[q]
            logits = np.array([float(th @ phi_list[q][a] + 0.5 * th @ A_mats[q][a] @ th) for a in range(Aq)])
            # exact jacobian df(q,a)/dtheta = phi(q,a) + A_{q,a} @ theta
            jac = np.array([phi_list[q][a] + A_mats[q][a] @ th for a in range(Aq)])
            ex = np.exp(logits - logits.max())
            pi = ex / ex.sum()
            eq = 1.0 - pi[0]
            yq = pi[1:] / eq
            Delta = r_list[q][0] - r_list[q][1:]
            sq = math.sqrt(float(yq @ (Delta ** 2)))
            rb = float(pi @ r_list[q])
            sigq = math.sqrt(float(pi @ ((r_list[q] - rb) ** 2)))
            S = jac - (pi @ jac)[None, :]
            gJq = (pi * (r_list[q] - rb)) @ S
            uq = gJq / sigq
            psiq = jac[0][None, :] - jac[1:]  # (Aq-1, d)
            bpsi = yq @ psiq
            tpsi = ((yq * Delta) / sq) @ psiq
            eps_q.append(eq); y_q.append(yq); s_q.append(sq)
            psi_q.append(psiq); bar_psi_q.append(bpsi); tilde_psi_q.append(tpsi)
            gradJ_q.append(gJq); u_q.append(uq); sig_q.append(sigq)

        F_tot = kap_val * sum(mu[q] * u_q[q] for q in range(K))
        dth = P_th @ F_tot
        # Exact deps_p/dt = -pi_p(0) * sum_c y_{p,c} (psi_{p,c} @ dth) -> wait:
        # exact d/dt log(pi_p(0)) = sum_a pi_p(a) <jac_p(0)-jac_p(a), dth> = eps_p <bar_psi_p, dth>
        # so d(eps_p)/dt = -(1-eps_p)*eps_p*<bar_psi_p, dth>!
        deps_exact = [-(1.0 - eps_q[p]) * eps_q[p] * float(bar_psi_q[p] @ dth) for p in range(K)]
        deps_lead = [-eps_q[p] * kap_val * sum(mu[q] * math.sqrt(eps_q[q]) * float(bar_psi_q[p] @ P_th @ tilde_psi_q[q]) for q in range(K)) for p in range(K)]
        sig_rel_err = max(abs(sig_q[q] - math.sqrt(eps_q[q]) * s_q[q]) / (math.sqrt(eps_q[q]) * s_q[q]) for q in range(K))
        deps_rel_err = max(abs(deps_exact[p] - deps_lead[p]) / abs(deps_lead[p]) for p in range(K))
        # Also check transverse dy_{0,0}/dt = (dpi_0(1)*eps_0 - pi_0(1)*deps_0)/eps_0^2
        # exact d(log(pi_p(c)/eps_p))/dt = -<psi_{p,c} - bar_psi_p, dth> - (deps_p/eps_p) * ... wait:
        # exact dpi_p(c)/dt = pi_p(c) * (jac_p(c) - sum_a pi_p(a) jac_p(a)) @ dth
        jac0 = np.array([phi_list[0][a] + A_mats[0][a] @ th for a in range(A_sizes[0])])
        ex0 = np.exp([float(th @ phi_list[0][a] + 0.5 * th @ A_mats[0][a] @ th) for a in range(A_sizes[0])])
        pi0 = ex0 / ex0.sum()
        dpi0 = pi0 * ((jac0 - (pi0 @ jac0)[None, :]) @ dth)
        dy0_exact = (dpi0[1] * eps_q[0] - pi0[1] * deps_exact[0]) / (eps_q[0] ** 2)
        dy0_lead = -y_q[0][0] * kap_val * sum(mu[q] * math.sqrt(eps_q[q]) * float((psi_q[0][0] - bar_psi_q[0]) @ P_th @ tilde_psi_q[q]) for q in range(K))
        dy0_err = abs(dy0_exact - dy0_lead)
        eps_max = max(eps_q)
        print(f"    R={R:3.1f}: eps_max={eps_max:.3e}, sig_rel_err={sig_rel_err:.3e}, "
              f"deps_rel_err={deps_rel_err:.3e}, dy_err={dy0_err:.3e}")
        if R == 9.0:
            assert sig_rel_err < 1e-4 and deps_rel_err < 1e-4 and dy0_err < 1e-7


# ---------------------------------------------------------------------------
# S2: Theorem 25.2 -- Heterogeneous-Margin Power-Law Spectrum & Destabilization
# ---------------------------------------------------------------------------
def run_s2():
    banner("S2: Theorem 25.2 (Heterogeneous-Margin Spectrum, Cone & Destabilization)")

    kap = 7.0 / 8.0

    # 2a. 1D unequal-margin exact spectrum: gamma1=1, gamma2=2, b1=0, b2=0.3
    mu = np.array([0.5, 0.5])
    P1 = 1.4
    b1, b2 = 0.0, 0.3
    g1, g2 = 1.0, 2.0
    th = 3.0
    dt = 0.2
    t = 0.0
    steps = 300000  # t_end = 60000 (fast scalar RK4)

    def rhs_1d(th_val):
        p1 = 1.0 / (1.0 + math.exp(-(g1 * th_val + b1)))
        p2 = 1.0 / (1.0 + math.exp(-(g2 * th_val + b2)))
        s1 = math.sqrt(p1 * (1.0 - p1))
        s2 = math.sqrt(p2 * (1.0 - p2))
        return kap * P1 * (mu[0] * s1 * g1 + mu[1] * s2 * g2)

    for _ in range(steps):
        k1 = rhs_1d(th)
        k2 = rhs_1d(th + 0.5 * dt * k1)
        k3 = rhs_1d(th + 0.5 * dt * k2)
        k4 = rhs_1d(th + dt * k3)
        th += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt

    eps1 = 1.0 / (1.0 + math.exp(g1 * th + b1))
    eps2 = 1.0 / (1.0 + math.exp(g2 * th + b2))
    Lam_ray = kap * (g1 ** 2) * P1 * mu[0]  # 0.875 * 1 * 1.4 * 0.5 = 0.6125
    pred1 = 4.0 / (Lam_ray ** 2)
    pred2 = math.exp(-b2) * (pred1 ** (g2 / g1))
    obs1 = (t ** 2) * eps1
    obs2 = (t ** 4) * eps2
    rel1 = abs(obs1 - pred1) / pred1
    rel2 = abs(obs2 - pred2) / pred2
    assert rel1 < 5e-3 and rel2 < 1e-2
    print(f"  1D unequal margin (gamma2/gamma1=2, b2=0.3, t={t:.0f}):")
    print(f"    Lambda_ray={Lam_ray:.6f}, t^2*eps1={obs1:.6f} vs 4/Lam^2={pred1:.6f} (rel_err={rel1:.3e})")
    print(f"    t^4*eps2={obs2:.6f} vs e^-b2*(4/Lam^2)^2={pred2:.6f} (rel_err={rel2:.3e}) [PASS]")

    # 2b. d=2 aligned-cone power-law spectrum + transverse contraction w(t) -> w*
    # Prompt 1: psi1 = (1.0, 0.4) (slower margin along v* = psi1 / ||psi1||)
    # Prompt 2: psi2 = (2.0, -0.3) -> along v*, gamma2/gamma1 = <v*, psi2>/<v*, psi1> > 1!
    psi1 = np.array([1.0, 0.4])
    psi2 = np.array([2.0, -0.3])
    v_star = psi1 / np.linalg.norm(psi1)
    gam1 = float(v_star @ psi1)
    gam2 = float(v_star @ psi2)
    assert gam2 > gam1
    P2 = np.eye(2)
    mu2 = np.array([0.4, 0.6])
    th2 = np.array([6.0, 0.0])  # boundary cone, transverse offset orthogonal to v_star
    dt2 = 0.5
    t2 = 0.0
    p10, p11 = float(psi1[0]), float(psi1[1])
    p20, p21 = float(psi2[0]), float(psi2[1])
    m0, m1 = float(mu2[0]), float(mu2[1])
    tx, ty = float(th2[0]), float(th2[1])

    def rhs_2d_s(x, y):
        z1 = p10 * x + p11 * y
        z2 = p20 * x + p21 * y
        pr1 = 1.0 / (1.0 + math.exp(-z1))
        pr2 = 1.0 / (1.0 + math.exp(-z2))
        s1 = math.sqrt(pr1 * (1.0 - pr1))
        s2 = math.sqrt(pr2 * (1.0 - pr2))
        return kap * (m0 * s1 * p10 + m1 * s2 * p20), kap * (m0 * s1 * p11 + m1 * s2 * p21)

    for _ in range(400000):  # t_end = 200000 (fast scalar RK4)
        k1x, k1y = rhs_2d_s(tx, ty)
        k2x, k2y = rhs_2d_s(tx + 0.5 * dt2 * k1x, ty + 0.5 * dt2 * k1y)
        k3x, k3y = rhs_2d_s(tx + 0.5 * dt2 * k2x, ty + 0.5 * dt2 * k2y)
        k4x, k4y = rhs_2d_s(tx + dt2 * k3x, ty + dt2 * k3y)
        tx += (dt2 / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        ty += (dt2 / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
        t2 += dt2
    th2 = np.array([tx, ty])

    eps2_1 = 1.0 / (1.0 + math.exp(float(th2 @ psi1)))
    eps2_2 = 1.0 / (1.0 + math.exp(float(th2 @ psi2)))
    R_proj = float(th2 @ v_star)
    w_perp = th2 - R_proj * v_star
    Lam_2d = kap * gam1 * float(v_star @ (mu2[0] * psi1))
    pred2_1 = 4.0 / (Lam_2d ** 2)
    # Note: transverse offset w_perp gives rho_2(w*) = exp(-psi2^T w*)
    rho2_w = math.exp(-float(psi2 @ w_perp))
    exp_ratio = 2.0 * gam2 / gam1
    pred2_2 = rho2_w * (pred2_1 ** (gam2 / gam1))
    obs2_1 = (t2 ** 2) * eps2_1
    obs2_2 = (t2 ** exp_ratio) * eps2_2
    # Check cosine with v_star -> 1 and spectrum matches
    cos_ray = float(th2 @ v_star) / float(np.linalg.norm(th2))
    assert cos_ray > 0.99 and abs(obs2_1 - pred2_1) / pred2_1 < 8e-3 and abs(obs2_2 - pred2_2) / pred2_2 < 1.5e-2
    print(f"  2D aligned cone (t={t2:.0f}, cos(theta,v*)={cos_ray:.6f}, 2*gam2/gam1={exp_ratio:.4f}):")
    print(f"    t^2*eps1={obs2_1:.6f} vs {pred2_1:.6f}, t^(2g2/g1)*eps2={obs2_2:.6f} vs {pred2_2:.6f} [PASS]")

    # 2c. Ray destabilization witness: psi1=(1, 0.5), psi2=(2.0, -5.0) => <psi2, psi1> = -0.5 < 0!
    psi_slow = np.array([1.0, 0.5])
    psi_fast = np.array([2.0, -5.0])
    assert float(psi_slow @ psi_fast) < 0
    th_destab = np.array([7.0, 0.0])  # eps_slow~9.1e-4 >> eps_fast~8.3e-7
    p_s = 1.0 / (1.0 + math.exp(-float(th_destab @ psi_slow)))
    p_f = 1.0 / (1.0 + math.exp(-float(th_destab @ psi_fast)))
    F_destab = kap * (0.8 * math.sqrt(p_s * (1 - p_s)) * psi_slow + 0.2 * math.sqrt(p_f * (1 - p_f)) * psi_fast)
    deps_fast = -(1.0 - p_f) * p_f * float(psi_fast @ F_destab)
    assert deps_fast > 0
    print(f"  Ray destabilization witness: <psi2,psi1>={float(psi_slow @ psi_fast):.2f} < 0 => d(eps_2)/dt={deps_fast:+.6e} > 0 [PASS]")


# ---------------------------------------------------------------------------
# S3: Theorem 25.3 -- Structural Blindness of Q^P >= c ||grad J||_P^2
# ---------------------------------------------------------------------------
def run_s3():
    banner("S3: Theorem 25.3 (Structural Blindness of Positivity vs Sample-Std)")

    # Heterogeneous-policy 3-action linear softmax (d=3, K=3), Phi_q = I_3 + tiny shift, theta = R*(1,0,0)
    Phi_list = [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 1.0]]),
    ]
    b_list = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.2, -0.1]), np.array([0.0, -0.15, 0.15])]
    P = np.diag([1.0, 1.3, 0.8])
    mu = np.array([0.5, 0.3, 0.2])
    kap = 7.0 / 8.0

    # (i) Suboptimal boundary with Q^P / ||grad_J||_P^2 -> +inf:
    # Make r_0=(1, 2, 0)? No, for e_0 to be attracting yet SUBOPTIMAL, put small-weight prompt 0/1 favoring e_0 slightly
    # while large-scale prompt 2 has HUGE penalty on e_0 (actually r_2=(0, 10, 10), wait if r_2=(0, 10, 10) then <y, delta_bar> < 0!)
    # To get Q^P / ||grad J||_P^2 -> +inf at a SUBOPTIMAL boundary:
    # Make J(e_0) < J(e_1) via a 3rd prompt? Wait: if J(e_0) < J(e_1), then <y*, delta_bar> can STILL be > 0 whenever y*_2 (with r_bar(0)>r_bar(2)) dominates y*_1 (with r_bar(0)<r_bar(1))!
    # E.g. r_bar = (0.0, +0.5, -10.0) with y* near (0.3, 0.7) => delta_bar = (r_bar(0)-r_bar(1), r_bar(0)-r_bar(2)) = (-0.5, +10.0) => <y*, delta_bar> = 0.3*(-0.5) + 0.7*(10) > 0, YET e_0 is STRICTLY SUBOPTIMAL because r_bar(1)=+0.5 > r_bar(0)=0.0!!
    # Construct:
    r_sub_pos = [
        np.array([5.0, 0.0, 5.0]),    # favors a=0 and a=2 over a=1? No, a=0 attracting => make mu_0 large, r_0=(10,0,10) -> wait Delta_{0,1}=10, Delta_{0,2}=0
        np.array([2.0, 4.0, -20.0]),  # favors a=1 over a=0 (r_1(1)>r_1(0)), huge penalty at a=2
        np.array([1.0, 3.0, -30.0]),
    ]
    # Check: J_bar = (0.5*5 + 0.3*2 + 0.2*1, 0.5*0 + 0.3*4 + 0.2*3, 0.5*5 - 6 - 6) = (3.3, 1.8, -9.5) -> wait we want J_bar(1) > J_bar(0)!
    # Take r_0 = (1.0, 0.0, -5.0), r_1 = (0.0, 3.0, -5.0), r_2 = (0.0, 0.0, -5.0) -> then Delta_{0,2}=6, etc.
    # Let's just use explicit rewards where J_bar = (0.0, +1.0, -5.0) (e_0 strictly suboptimal vs e_1!) while u_lim gives Lambda > 0 AND <g_lim, u_lim>_P > 0!
    r_sub_pos = [
        np.array([2.0, 0.0, 10.0]),    # mu=0.5
        np.array([0.0, 4.0, -10.0]),   # mu=0.3
        np.array([0.0, 2.0, -25.0]),   # mu=0.2
    ]
    # Check mean reward at actions: a=0: 1.0, a=1: 0 + 1.2 + 0.4 = 1.6 > 1.0 (e_0 SUBOPTIMAL!), a=2: 5 - 3 - 5 = -3.0!
    # Wait: does e_0 attract or does a=1 attract? If r_0(0)=2, r_0(1)=0, r_0(2)=10, Delta_{0,2}=-8 -> repels from e_0 in y2!
    # We want Delta_{q,1}, Delta_{q,2} > 0 for prompt 0 (dominating mu_0=0.5), and r_1, r_2 preferring a=1 over a=0 slightly in scale!
    r_sub_pos = [
        np.array([1.0, 0.0, 0.0]),     # mu=0.5, scale=1, Delta_{0,1}=+1, Delta_{0,2}=+1 -> attracts e_0!
        np.array([0.0, 5.0, -20.0]),   # mu=0.3: a=1 gets +1.5 > a=0 (+0.5), a=2 gets -6.0!
        np.array([0.0, 0.0, -20.0]),   # mu=0.2: a=2 gets -4.0!
    ]
    # Mean rewards: J(e_0) = 0.5, J(e_1) = 1.5 > 0.5 (e_0 SUBOPTIMAL!), J(e_2) = -10.0!
    # And near e_0 (y_1, y_2 ~ 0.5), r_2 has Delta_{2,2}=+20 so tilde_psi_2 points strongly to e_0!

    # (ii) Anti-learning boundary with Q^P / ||grad_J||_P^2 -> -inf: 120-deg rewards
    r_neg = [
        np.array([1.0, -1.0, 0.0]),
        np.array([0.0, 1.0, -1.0]),
        np.array([-10.0, 0.0, 10.0]),
    ]

    def eval_Q_ratios(r_pool, label):
        print(f"  Case [{label}]:")
        J_act = sum(mu[q] * r_pool[q] for q in range(3))
        print(f"    Action mean rewards J(e_a) = {np.round(J_act, 3)} (e_0 vs max={np.max(J_act):.2f})")
        for R in [4.5, 9.0, 13.5, 18.0]:
            th = np.array([R, 0.0, 0.0])
            gJ_tot = np.zeros(3)
            F_pop = np.zeros(3)
            eps_list = []
            for q in range(3):
                logits = Phi_list[q] @ th + b_list[q]
                ex = np.exp(logits - logits.max())
                pi = ex / ex.sum()
                eps_list.append(1.0 - pi[0])
                S = Phi_list[q] - (pi @ Phi_list[q])[None, :]
                rb = float(pi @ r_pool[q])
                xt = r_pool[q] - rb
                sig = math.sqrt(float(pi @ (xt ** 2)))
                gJq = (pi * xt) @ S
                gJ_tot += mu[q] * gJq
                F_pop += kap * mu[q] * (gJq / sig)
            eps_max = max(eps_list)
            QP = float(gJ_tot @ P @ F_pop)
            gJ_P2 = float(gJ_tot @ P @ gJ_tot)
            ratio_pop = QP / gJ_P2
            scaled_pop = ratio_pop * math.sqrt(eps_max)

            # Exact sample-std G=4 at same theta
            if R <= 13.5:
                F_samp = np.zeros(3)
                G_s = 4
                for q in range(3):
                    logits = Phi_list[q] @ th + b_list[q]
                    ex = np.exp(logits - logits.max())
                    pi = ex / ex.sum()
                    S = Phi_list[q] - (pi @ Phi_list[q])[None, :]
                    Eg_q = np.zeros(3)
                    # G=4, A=3 -> 15 counts
                    for n0 in range(G_s + 1):
                        for n1 in range(G_s + 1 - n0):
                            n2 = G_s - n0 - n1
                            cnt = (n0, n1, n2)
                            pr = (math.factorial(G_s) / (math.factorial(n0) * math.factorial(n1) * math.factorial(n2))) * (pi[0] ** n0) * (pi[1] ** n1) * (pi[2] ** n2)
                            ph = np.array(cnt, dtype=float) / G_s
                            rb_s = float(ph @ r_pool[q])
                            sv2 = float(ph @ ((r_pool[q] - rb_s) ** 2))
                            if sv2 <= 1e-18:
                                continue
                            Eg_q += pr * (S.T @ (ph * (r_pool[q] - rb_s))) / math.sqrt(sv2)
                    F_samp += mu[q] * Eg_q
                ratio_samp = float(gJ_tot @ P @ F_samp) / gJ_P2
                print(f"    eps_max={eps_max:.3e}: Q_pop/||gJ||^2={ratio_pop:+.4e} (x sqrt(eps)={scaled_pop:+.6f}), Q_samp(G=4)/||gJ||^2={ratio_samp:+.6f}")
            else:
                print(f"    eps_max={eps_max:.3e}: Q_pop/||gJ||^2={ratio_pop:+.4e} (x sqrt(eps)={scaled_pop:+.6f})")
        return scaled_pop, ratio_samp

    sc_pos, rs_pos = eval_Q_ratios(r_sub_pos, "Suboptimal e_0 with Q^P/||gJ||_P^2 -> +inf")
    sc_neg, rs_neg = eval_Q_ratios(r_neg, "Anti-learning e_0 with Q^P/||gJ||_P^2 -> -inf")
    assert sc_pos > 0.1 and sc_neg < -0.05 and abs(rs_pos) < 50.0 and abs(rs_neg) < 50.0
    print("  Verified Q^P/||gJ||_P^2 ~ +/- eps_max^{-1/2} vs sample-std O(1) [PASS]")


# ---------------------------------------------------------------------------
# S4: Theorem 25.4 -- State-Tied Autoregressive Sequences
# ---------------------------------------------------------------------------
def run_s4():
    banner("S4: Theorem 25.4 (State-Tied Sequences: Fisher, General Off-Path, H^2 Speedup & Interference)")

    rng = np.random.default_rng(2504)
    H, V, d = 3, 3, 4

    # 4a. Exact Fisher Martingale Decomposition F_seq == sum_{h=1}^H E_{y_{<h}}[F_h(theta | y_{<h})]
    # Build arbitrary prefix-dependent features phi(prefix_tuple, tok) in R^d
    phi_tables = {}
    for h in range(H):
        # all prefixes of length h
        from itertools import product
        for pref in product(range(V), repeat=h):
            phi_tables[pref] = rng.normal(size=(V, d))
    th = rng.normal(size=d) * 0.5

    def step_probs_scores(pref, th_v):
        M = phi_tables[pref]
        lg = M @ th_v
        ex = np.exp(lg - lg.max())
        p = ex / ex.sum()
        S = M - (p @ M)[None, :]
        Fh = (S.T * p) @ S
        return p, S, Fh

    F_seq_exact = np.zeros((d, d))
    F_mart_sum = np.zeros((d, d))
    from itertools import product
    # Depth-by-depth martingale sum + exact trajectory Fisher
    for y in product(range(V), repeat=H):
        p_y = 1.0
        s_tr = np.zeros(d)
        for h in range(H):
            p_h, S_h, _ = step_probs_scores(y[:h], th)
            p_y *= p_h[y[h]]
            s_tr += S_h[y[h]]
        F_seq_exact += p_y * np.outer(s_tr, s_tr)

    for h in range(H):
        for pref in product(range(V), repeat=h):
            p_pref = 1.0
            for t_idx in range(h):
                p_t, _, _ = step_probs_scores(pref[:t_idx], th)
                p_pref *= p_t[pref[t_idx]]
            _, _, Fh = step_probs_scores(pref, th)
            F_mart_sum += p_pref * Fh

    f_err = float(np.linalg.norm(F_seq_exact - F_mart_sum))
    assert f_err < 1e-14
    print(f"  4a. State-Tied Fisher Martingale Decomp (H={H}, V={V}, d={d}): ||F_seq - sum E[F_h]||_F = {f_err:.3e} [PASS]")

    # 4b. General outcome-reward boundary gradient WITH off-path dQ/dtheta
    # Choose non-exact-match reward R(y) in R (arbitrary) and theta pushing y* = (0,0,0)
    R_table = {y: float(rng.normal()) for y in product(range(V), repeat=H)}
    R_table[(0, 0, 0)] = 5.0
    v_dir = np.array([1.0, -0.5, 0.3, 0.2])
    v_dir /= np.linalg.norm(v_dir)
    for h in range(H):
        for pref in product(range(V), repeat=h):
            if pref == (0,) * h:
                # On-path prefix: push optimal token 0 along v_dir
                phi_tables[pref][0] = 2.0 * v_dir
                for tok in range(1, V):
                    phi_tables[pref][tok] = phi_tables[pref][tok] - (phi_tables[pref][tok] @ v_dir) * v_dir + rng.normal(size=d) * 0.2
            else:
                # Off-path prefix: orthogonalize ALL tokens against v_dir so suffix Q(y*_{<h}, b) remains non-saturated!
                for tok in range(V):
                    phi_tables[pref][tok] = phi_tables[pref][tok] - (phi_tables[pref][tok] @ v_dir) * v_dir

    print("  4b. General outcome-reward boundary grad_J (with vs without off-path grad_theta Q):")
    for R_mag in [4.0, 6.0, 8.0]:
        th_b = R_mag * v_dir
        # Exact J and grad_J by summing over all V^H trajectories
        J_ex = 0.0
        gradJ_ex = np.zeros(d)
        for y in product(range(V), repeat=H):
            p_y = 1.0
            s_tr = np.zeros(d)
            for h in range(H):
                p_h, S_h, _ = step_probs_scores(y[:h], th_b)
                p_y *= p_h[y[h]]
                s_tr += S_h[y[h]]
            J_ex += p_y * R_table[y]
            gradJ_ex += p_y * R_table[y] * s_tr

        # Compute leading formula: sum_h eps_h sum_{b!=0} y_{h,b} [Delta_h(b) psi_{h,b} + grad_theta Q_theta(y*_{<h}, b)]
        # Also compute Q_theta(pref) and grad_theta Q_theta(pref) recursively
        def eval_Q_and_grad(pref):
            if len(pref) == H:
                return R_table[pref], np.zeros(d)
            p_h, S_h, _ = step_probs_scores(pref, th_b)
            q_val = 0.0
            q_grad = np.zeros(d)
            for tok in range(V):
                sub_v, sub_g = eval_Q_and_grad(pref + (tok,))
                q_val += p_h[tok] * sub_v
                q_grad += p_h[tok] * (sub_g + sub_v * S_h[tok])
            return q_val, q_grad

        gradJ_pred = np.zeros(d)
        gradJ_no_offpath = np.zeros(d)
        eps_max_b = 0.0
        R_star = R_table[(0,) * H]
        for h in range(H):
            pref_star = (0,) * h
            p_h, _, _ = step_probs_scores(pref_star, th_b)
            eps_h = 1.0 - p_h[0]
            eps_max_b = max(eps_max_b, eps_h)
            y_h = p_h[1:] / eps_h
            M_h = phi_tables[pref_star]
            for b in range(1, V):
                q_b, gq_b = eval_Q_and_grad(pref_star + (b,))
                Delta_hb = R_star - q_b
                psi_hb = M_h[0] - M_h[b]
                gradJ_pred += eps_h * y_h[b - 1] * (Delta_hb * psi_hb + gq_b)
                gradJ_no_offpath += eps_h * y_h[b - 1] * (Delta_hb * psi_hb)
        rel_with = float(np.linalg.norm(gradJ_ex - gradJ_pred) / np.linalg.norm(gradJ_ex))
        rel_without = float(np.linalg.norm(gradJ_ex - gradJ_no_offpath) / np.linalg.norm(gradJ_ex))
        print(f"    R={R_mag:.1f} (eps_max={eps_max_b:.3e}): rel_err(with gradQ)={rel_with:.3e}, rel_err(no gradQ)={rel_without:.3e}")
        if R_mag == 8.0:
            assert rel_with < 5e-4 and rel_without > 0.01

    # 4c. Exact-match state-tied blow-up:
    # (i) Constructive tying (H=2,3; shared psi across all depths: phi(pref, tok) = phi_base[tok]) -> H^2 speedup vs Prefix-Tabular!
    kap = 7.0 / 8.0
    print("  4c(i). Exact-match constructive state-tying (H^2 speedup over untied Prefix-Tabular):")
    for H_c in [2, 3]:
        # 1D parameter th, V=2, phi(0)=1, phi(1)=0 -> psi_h = 1 for all h, C_{hh'} = 1!
        # Symmetry: eps_h === eps_0; untied Prefix-Tabular has dot_eps0 = -kap*sqrt(H)*eps0^{3/2}/H?
        # Wait: let's check both ODEs!
        # State-tied (dot_th = kap * (p*^(-1) * p* * H * eps_0) / sqrt(H*eps_0) = kap * sqrt(H * eps_0)):
        # Wait: p* = (1-eps_0)^H => sigma = sqrt(H*eps_0)(1+O(eps)), grad_J = H*eps_0*(1+O(eps)) => dth/dt = kap * sqrt(H * eps_0)!
        # Then deps_0/dt = -eps_0*(1-eps_0)*dth/dt = -kap * sqrt(H) * eps_0^{3/2} (1+O(eps))!
        # Wait: so Lambda_tied = kap * sqrt(H) => eps_0(t) ~ 4 / (H * kap^2 * t^2)!
        # While untied Prefix-Tabular (each depth h has its own th_h, still identical symmetric initial eps_h = eps_0):
        # grad_{th_h} J = p* (1-p_h) -> NO sum over h! So d(th_h)/dt = kap * eps_0 / sqrt(H * eps_0) = kap * sqrt(eps_0 / H)!
        # So deps_0/dt = - (kap / sqrt(H)) * eps_0^{3/2} => Lambda_untied = kap / sqrt(H) => eps_0(t) ~ 4*H / (kap^2 * t^2)!
        # RATIO: (4*H/kap^2) / (4/(H*kap^2)) == H^2!!
        th_tied = 3.0  # eps0 = 1/(1+e^3) ~ 0.0474
        th_untied = np.full(H_c, 3.0)
        dt_c = 0.05
        t_c = 0.0
        for _ in range(40000):  # t_end = 2000
            # Tied RK4
            def rhs_tied(tv):
                p0 = 1.0 / (1.0 + math.exp(-tv))
                ps = p0 ** H_c
                sig = math.sqrt(ps * (1.0 - ps))
                gJ = ps * H_c * (1.0 - p0)
                return kap * gJ / sig
            k1 = rhs_tied(th_tied)
            k2 = rhs_tied(th_tied + 0.5 * dt_c * k1)
            k3 = rhs_tied(th_tied + 0.5 * dt_c * k2)
            k4 = rhs_tied(th_tied + dt_c * k3)
            th_tied += (dt_c / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            # Untied RK4
            def rhs_untied(tv):
                p0s = 1.0 / (1.0 + np.exp(-tv))
                ps = float(np.prod(p0s))
                sig = math.sqrt(ps * (1.0 - ps))
                gJ = ps * (1.0 - p0s)
                return kap * gJ / sig
            u1 = rhs_untied(th_untied)
            u2 = rhs_untied(th_untied + 0.5 * dt_c * u1)
            u3 = rhs_untied(th_untied + 0.5 * dt_c * u2)
            u4 = rhs_untied(th_untied + dt_c * u3)
            th_untied += (dt_c / 6.0) * (u1 + 2 * u2 + 2 * u3 + u4)
            t_c += dt_c

        e_tied = 1.0 / (1.0 + math.exp(th_tied))
        e_untied = 1.0 / (1.0 + math.exp(float(th_untied[0])))
        pred_tied = 4.0 / (H_c * (kap ** 2))
        pred_untied = 4.0 * H_c / (kap ** 2)
        ratio = e_untied / e_tied
        assert abs(t_c ** 2 * e_tied - pred_tied) / pred_tied < 0.05 and abs(ratio - H_c ** 2) / (H_c ** 2) < 0.06
        print(f"    H={H_c} (t={t_c:.0f}): t^2*eps_tied={t_c**2*e_tied:.4f} (pred {pred_tied:.4f}), "
              f"t^2*eps_untied={t_c**2*e_untied:.4f} (pred {pred_untied:.4f}), ratio={ratio:.4f} vs H^2={H_c**2} [PASS]")

    # (ii) Destructive cross-depth tying (H=2, V=2, d=2):
    # psi_1 = (1, 0), psi_2 = (-0.5, 1.0) => C_{11}=1, C_{12}=-0.5, threshold eps2/eps1 > 1/0.5 = 2!
    psi_d1 = np.array([1.0, 0.0])
    psi_d2 = np.array([-0.5, 1.0])
    # Choose th = (5.0, 4.0): log-odds z_1 = <th, psi_d1> = 5.0 (eps1 ~ exp(-5) = 6.69e-3),
    # z_2 = <th, psi_d2> = -2.5 + 4.0 = 1.5 (eps2 ~ exp(-1.5)/(1+exp(-1.5)) = 0.182) -> eps2/eps1 >> 2!
    th_des = np.array([5.0, 4.0])
    p_d1 = 1.0 / (1.0 + math.exp(-float(th_des @ psi_d1)))
    p_d2 = 1.0 / (1.0 + math.exp(-float(th_des @ psi_d2)))
    e_d1, e_d2 = 1.0 - p_d1, 1.0 - p_d2
    ps_d = p_d1 * p_d2
    sig_d = math.sqrt(ps_d * (1.0 - ps_d))
    gJ_d = ps_d * (e_d1 * psi_d1 + e_d2 * psi_d2)
    dth_d = kap * gJ_d / sig_d
    deps_d1 = -p_d1 * e_d1 * float(psi_d1 @ dth_d)
    assert e_d2 / e_d1 > 2.0 and deps_d1 > 0
    print(f"  4c(ii). Destructive cross-depth tying: C11=1.0, C12=-0.5, eps2/eps1={e_d2/e_d1:.2f} > 2.0 => d(eps_1)/dt={deps_d1:+.6e} > 0 [PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    run_s4()
    print("\nALL R32 CHECKS PASSED (exit 0).")
