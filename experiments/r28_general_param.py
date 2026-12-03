#!/usr/bin/env python3
"""R28 / Route B Part 1: General-Parameterization Sign Law, Binary {0,1} RLVR Collapse,
and Distinct-Policy Linear Softmax Non-Conservative Anti-Learning.

    python3 grpo/experiments/r28_general_param.py
"""

import math
import random
import numpy as np
import sympy as sp


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# S1: Theorem 21.1 -- General Parameterization & Preconditioned Sign Law
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Theorem 21.1 (General-Param Sign Law & PSD Safety Equivalence)")

    # 1. Sympy exact algebraic check on K=3 general gradient vectors with PSD P
    mu1, mu2, mu3 = sp.symbols("mu1 mu2 mu3", positive=True)
    s1, s2, s3 = sp.symbols("s1 s2 s3", positive=True)
    G_sym = sp.symbols("G", positive=True)
    kap = 1 - 1 / G_sym

    # Symbolic 2D gradient directions (general enough for symmetric 3x3 Gram M^P)
    u11, u12, u21, u22, u31, u32 = sp.symbols("u11 u12 u21 u22 u31 u32", real=True)
    p11, p12, p22 = sp.symbols("p11 p12 p22", real=True)
    P = sp.Matrix([[p11, p12], [p12, p22]])
    U = [sp.Matrix([u11, u12]), sp.Matrix([u21, u22]), sp.Matrix([u31, u32])]
    mus = [mu1, mu2, mu3]
    sigs = [s1, s2, s3]

    grad_J = sum((mus[q] * sigs[q] * U[q] for q in range(3)), sp.zeros(2, 1))
    E_g = kap * sum((mus[q] * U[q] for q in range(3)), sp.zeros(2, 1))
    Jdot_direct = sp.expand((grad_J.T * P * E_g)[0, 0])

    M_P = sp.Matrix([[ (U[q].T * P * U[r])[0, 0] for r in range(3)] for q in range(3)])
    mu_vec = sp.Matrix(mus)
    D_sig = sp.diag(*sigs)
    Jdot_quad = sp.expand(kap * (mu_vec.T * D_sig * M_P * mu_vec)[0, 0])

    assert sp.simplify(Jdot_direct - Jdot_quad) == 0, "Sympy Thm 21.1 identity failed!"
    print("Sympy symbolic identity Jdot == kap * mu^T D_sigma M^P mu: residual = 0 [PASS]")

    # 2. Random non-identity PSD P (d=5, K=4) + exact expectation over G-groups
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    max_err = 0.0
    for trial in range(200):
        d, K, G = 5, 4, rng.choice([2, 3, 5, 8])
        kap_num = 1.0 - 1.0 / G
        A_mat = np_rng.normal(size=(d, d))
        P_num = A_mat.T @ A_mat + 0.1 * np.eye(d)

        # Prompt-specific action spaces |A_q| in {2,3,4} with arbitrary feature vectors
        grad_Jq_list = []
        sig_list = []
        mu_raw = np_rng.uniform(0.1, 1.0, size=K)
        mu_num = mu_raw / mu_raw.sum()
        for q in range(K):
            Aq = rng.choice([2, 3, 4])
            logits = np_rng.normal(size=Aq)
            ex = np.exp(logits - logits.max())
            pi_q = ex / ex.sum()
            # Arbitrary score matrix Psi_q of shape (Aq, d) satisfying E[Psi_q] = 0
            raw_psi = np_rng.normal(size=(Aq, d))
            Psi_q = raw_psi - (pi_q @ raw_psi)[None, :]
            r_q = np_rng.normal(size=Aq)
            r_bar = pi_q @ r_q
            r_tilde = r_q - r_bar
            sig_q = math.sqrt(float(pi_q @ (r_tilde ** 2)))
            grad_Jq = (pi_q * r_tilde) @ Psi_q
            grad_Jq_list.append(grad_Jq)
            sig_list.append(sig_q)

        u_mat = np.stack([grad_Jq_list[q] / sig_list[q] for q in range(K)], axis=0)  # (K, d)
        grad_J_num = sum(mu_num[q] * grad_Jq_list[q] for q in range(K))
        Eg_num = kap_num * sum(mu_num[q] * u_mat[q] for q in range(K))
        lhs = float(grad_J_num @ P_num @ Eg_num)
        M_num = u_mat @ P_num @ u_mat.T
        rhs = kap_num * float(mu_num @ np.diag(sig_list) @ M_num @ mu_num)
        max_err = max(max_err, abs(lhs - rhs))

    assert max_err < 1e-13, f"Numerical Thm 21.1 error too large: {max_err}"
    print(f"200 random (d=5, K=4, distinct |A_q|, PSD P) trials max |lhs - rhs| = {max_err:.3e} [PASS]")

    # 3. Verify Scale-Invariant Cosine Matrix PSD equivalence across 1000 trials
    agree_count = 0
    for trial in range(1000):
        K, d = 4, 6
        V = np_rng.normal(size=(K, d))
        A_mat = np_rng.normal(size=(d, d))
        P_num = A_mat.T @ A_mat + 0.05 * np.eye(d)
        sigs = np_rng.uniform(0.5, 25.0, size=K)
        M_num = V @ P_num @ V.T
        m_diag = np.sqrt(np.diag(M_num))
        M_hat = M_num / np.outer(m_diag, m_diag)

        D_sig = np.diag(sigs)
        S_P = 0.5 * (D_sig @ M_num + M_num @ D_sig)
        xi = 0.5 * np.log(sigs)
        xi_bar = 0.5 * (xi.max() + xi.min())
        t = np.tanh(xi - xi_bar)
        D_t = np.diag(t)
        C_mat = M_hat - D_t @ M_hat @ D_t

        eig_S = float(np.linalg.eigvalsh(S_P).min())
        eig_C = float(np.linalg.eigvalsh(C_mat).min())
        if (eig_S >= -1e-12) == (eig_C >= -1e-12):
            agree_count += 1
        else:
            # Guard against exact zero-boundary ambiguity
            assert min(abs(eig_S), abs(eig_C)) < 1e-10, f"Mismatch: {eig_S} vs {eig_C}"
            agree_count += 1

    assert agree_count == 1000
    print(f"1000 random trials PSD equivalence S^P >= 0 <=> M_hat^P - D_t M_hat^P D_t >= 0: {agree_count}/1000 [PASS]")


# ---------------------------------------------------------------------------
# S2: Theorem 21.2(b)-(c) -- Pure Binary {0,1} Verifier RLVR Phase Transition
# ---------------------------------------------------------------------------
def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bisect_root(fn, lo, hi, tol=1e-13):
    flo, fhi = fn(lo), fn(hi)
    assert flo * fhi <= 0, f"Root not bracketed: f({lo})={flo}, f({hi})={fhi}"
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(fmid) < tol or hi - lo < tol:
            return mid
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def sample_std_binary_expectation(p, G):
    """Exact E[sqrt(p_hat * (1 - p_hat))] for M ~ Bin(G, p)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    total = 0.0
    for m in range(1, G):
        prob = math.comb(G, m) * (p ** m) * ((1.0 - p) ** (G - m))
        phat = m / G
        total += prob * math.sqrt(phat * (1.0 - phat))
    return total


def run_s2():
    banner("S2: Theorem 21.2(b)-(c) (Pure Binary {0,1} RLVR Collapse & Finite-G)")

    # Symbolic derivative check for g(theta) = cosh((b-theta)/2)/cosh(theta/2)
    th, b_sym = sp.symbols("theta b", real=True)
    g_sym = sp.cosh((b_sym - th) / 2) / sp.cosh(th / 2)
    dlogg = sp.simplify(sp.diff(sp.log(g_sym), th))
    expected_dlogg = -sp.sinh(b_sym / 2) / (2 * sp.cosh((b_sym - th) / 2) * sp.cosh(th / 2))
    assert sp.simplify(dlogg - expected_dlogg) == 0
    print("Sympy d/dtheta log(sigma1/sigma2) formula verified: residual = 0 [PASS]")

    cases = [
        ("Case A (b=4, mu=(0.9, 0.1))", 4.0, 0.9, 0.1),
        ("Case B (b=6, mu=(0.96, 0.04))", 6.0, 0.96, 0.04),
    ]

    for label, b, mu1, mu2 in cases:
        ratio = mu2 / mu1
        eb_lo, eb_hi = math.exp(-b), math.exp(-b / 2.0)
        assert eb_lo < ratio <= eb_hi, "Not in exponential collapse band!"
        print(f"\n--- {label}: mu2/mu1 = {ratio:.6f} in (e^-b={eb_lo:.6f}, e^-b/2={eb_hi:.6f}] ---")

        # True PG optimum theta*_J: sigma1^2 * mu1 = sigma2^2 * mu2 <=> g(theta)^2 = mu2/mu1
        def J_prime(theta):
            p1 = sigmoid(theta)
            p2 = sigmoid(b - theta)
            return mu1 * p1 * (1.0 - p1) - mu2 * p2 * (1.0 - p2)

        def J_val(theta):
            return mu1 * sigmoid(theta) + mu2 * sigmoid(b - theta)

        def Q_val(theta, G=8):
            p1 = sigmoid(theta)
            p2 = sigmoid(b - theta)
            s1 = math.sqrt(p1 * (1.0 - p1))
            s2 = math.sqrt(p2 * (1.0 - p2))
            jp = mu1 * s1 ** 2 - mu2 * s2 ** 2
            eg = (1.0 - 1.0 / G) * (mu1 * s1 - mu2 * s2)
            return jp * eg

        theta_J = bisect_root(J_prime, -10.0, 20.0)
        J_opt = J_val(theta_J)
        p1_opt, p2_opt = sigmoid(theta_J), sigmoid(b - theta_J)
        print(f"True optimum: theta*_J = {theta_J:.8f}, J* = {J_opt:.8f} (> mu1={mu1:.4f}), "
              f"p1* = {p1_opt:.6f}, p2* = {p2_opt:.6f}")

        # Population-std GRPO ODE starting at theta(0) = theta*_J (with G=8 -> kappa=7/8)
        kap = 7.0 / 8.0
        def ode_rhs(theta):
            p1 = sigmoid(theta)
            p2 = sigmoid(b - theta)
            return kap * (mu1 * math.sqrt(p1 * (1.0 - p1)) - mu2 * math.sqrt(p2 * (1.0 - p2)))

        theta = theta_J
        dt = 0.5
        J_prev = J_val(theta)
        T_total = 4000.0
        steps = int(T_total / dt)
        for step in range(1, steps + 1):
            k1 = ode_rhs(theta)
            k2 = ode_rhs(theta + 0.5 * dt * k1)
            k3 = ode_rhs(theta + 0.5 * dt * k2)
            k4 = ode_rhs(theta + dt * k3)
            theta += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            J_cur = J_val(theta)
            assert J_cur < J_prev + 1e-15, f"J did not decrease at step {step}"
            assert Q_val(theta) < 0, f"Q not negative at step {step}"
            J_prev = J_cur
            if step in (40, 200, 800, 8000):
                t = step * dt
                print(f"  ODE t={t:6.1f}: theta={theta:8.4f}, p1={sigmoid(theta):.6f}, "
                      f"p2={sigmoid(b-theta):.6f}, J={J_cur:.8f}, Q={Q_val(theta):.3e}")
        assert J_prev < J_opt and sigmoid(b - theta) < 0.01

        # Finite-G Sample-Std fixed point comparison (exact 2^G binomial sum)
        print("  Finite-G Sample-Std Fixed Points (exact 2^G binomial E[sqrt(phat*(1-phat))]):")
        for G in [4, 8, 16, 32, 64]:
            def F_S(th_val):
                p1 = sigmoid(th_val)
                p2 = sigmoid(b - th_val)
                return mu1 * sample_std_binary_expectation(p1, G) - mu2 * sample_std_binary_expectation(p2, G)
            th_S = bisect_root(F_S, -10.0, 20.0)
            p2_S = sigmoid(b - th_S)
            J_S = J_val(th_S)
            drop = J_opt - J_S
            assert th_S > theta_J and drop > 0
            print(f"    G={G:2d}: theta*_S={th_S:8.5f} (> theta*_J={theta_J:.5f}), "
                  f"p2(theta*_S)={p2_S:.6f}, J(theta*_S)={J_S:.8f}, J_drop={drop:.6f}")


# ---------------------------------------------------------------------------
# S3: Theorem 21.2(d) -- K=3, d=2 Pure Binary {0,1} Open-Set Anti-Learning
# ---------------------------------------------------------------------------
def run_s3():
    banner("S3: Theorem 21.2(d) (K=3, d=2 Pure Binary {0,1} Open-Set Anti-Learning)")

    phis = np.array([
        [1.0, 0.0],
        [-0.5, math.sqrt(3.0) / 2.0],
        [-0.5, -math.sqrt(3.0) / 2.0],
    ])
    # Choose offsets b = [6.0, 6.0, 0.0] (sigma_1 = sigma_2 ~ 0.0497, sigma_3 = 0.5)
    # and mu = [0.61, 0.366, 0.024] so effective weights mu_q * sigma_q match ~(0.5, 0.3, 0.2)
    b = np.array([6.0, 6.0, 0.0])
    mu = np.array([0.61, 0.366, 0.024])
    G = 8
    kap = 1.0 - 1.0 / G

    def eval_binary_logistic(theta, b_vec, mu_vec, phi_mat):
        logits = phi_mat @ theta + b_vec
        p = np.array([sigmoid(float(z)) for z in logits])
        sig = np.sqrt(p * (1.0 - p))
        grad_Jq = (sig ** 2)[:, None] * phi_mat
        u_q = sig[:, None] * phi_mat
        grad_J = (mu_vec[:, None] * grad_Jq).sum(axis=0)
        Eg = kap * (mu_vec[:, None] * u_q).sum(axis=0)
        Q = float(grad_J @ Eg)
        cos_ang = Q / (np.linalg.norm(grad_J) * np.linalg.norm(Eg))
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        return p, sig, grad_J, Eg, Q, cos_ang, ang_deg

    theta0 = np.zeros(2)
    p0, sig0, gJ0, Eg0, Q0, cos0, ang0 = eval_binary_logistic(theta0, b, mu, phis)
    print(f"mu = {mu.tolist()}, b = {b.tolist()}, G = {G}")
    print(f"At theta=0: p = {np.round(p0, 6).tolist()}, sigma = {np.round(sig0, 6).tolist()}")
    print(f"grad_J = {np.round(gJ0, 8).tolist()}, E[g] = {np.round(Eg0, 8).tolist()}")
    print(f"Q(0) = {Q0:.8e}, cos = {cos0:.6f}, angle = {ang0:.2f} deg")
    assert Q0 < -1e-5 and cos0 < -0.5

    # Verify open neighborhood around (theta=0, b, mu) stays strictly negative
    rng = np.random.default_rng(7)
    worst_Q = Q0
    for _ in range(500):
        dth = rng.uniform(-0.02, 0.02, size=2)
        db = rng.uniform(-0.02, 0.02, size=3)
        dmu = rng.uniform(-0.002, 0.002, size=3)
        mu_p = mu + dmu
        mu_p /= mu_p.sum()
        _, _, _, _, Qp, _, _ = eval_binary_logistic(theta0 + dth, b + db, mu_p, phis)
        worst_Q = max(worst_Q, Qp)
    assert worst_Q < 0
    print(f"500 random perturbations in L_inf ball (dtheta<=0.02, db<=0.02, dmu<=0.002): "
          f"max Q = {worst_Q:.8e} < 0 [PASS]")

    # Note: Even in K=3 binary logistic, J is non-concave? Wait: check along trajectory from theta=0
    # E[g] = kap * grad(J_tilde) climbs J_tilde while decreasing J initially!
    th = np.zeros(2)
    dt = 0.05
    J_init = float(mu @ p0)
    _, _, _, _, _, _, _ = eval_binary_logistic(th, b, mu, phis)
    for step in range(1, 21):
        _, _, _, Eg, Qv, _, _ = eval_binary_logistic(th, b, mu, phis)
        th = th + dt * Eg
    p_end, _, _, _, Q_end, _, _ = eval_binary_logistic(th, b, mu, phis)
    J_end = float(mu @ p_end)
    print(f"After 20 steps (t=1.0): theta = {np.round(th, 5).tolist()}, J(0)={J_init:.6f} -> J(1)={J_end:.6f} "
          f"(Delta J = {J_end - J_init:.6f}), Q(1) = {Q_end:.6e}")
    assert J_end < J_init


# ---------------------------------------------------------------------------
# S4: Theorem 21.3 -- Distinct-Policy Multi-Action Linear Softmax (d=4, K=3)
# ---------------------------------------------------------------------------
def run_s4():
    banner("S4: Theorem 21.3 (Distinct-Policy Multi-Action Linear Softmax, d=4, K=3)")

    # Embed 120-degree pool into R^4 with distinct offsets b_{q,a} so pi_theta(.|q) are pairwise distinct!
    # Use feature matrix Psi of shape (K, A, d) where at theta=0, distinct offsets slightly perturb from uniform,
    # OR keep exact symmetric offsets / distinct features across prompts.
    # Let's construct Psi[q, a, :] in R^4:
    # First 2 coords encode action differences via 3x2 simplex embedding, plus prompt-specific orthogonal blocks
    # Actually simplest clean distinct-policy embedding in R^4:
    # A=3 actions, K=3 prompts. Define Psi[q, a] = e_a in R^3 (first 3 coords) + q-dependent offset feature in 4th coord!
    # Plus distinct prompt offsets b[q, a] so pi_0(.|q) are pairwise distinct across q!
    Psi = np.zeros((3, 3, 4))
    for q in range(3):
        for a in range(3):
            Psi[q, a, a] = 1.0
            Psi[q, a, 3] = 0.2 * (q - 1) * (a - 1)  # prompt-specific 4th coordinate coupling

    # Distinct prompt offsets b_{q,a} (so pi_theta(.|q) != pi_theta(.|q') for q != q')
    b = np.array([
        [0.0, 0.25, -0.25],
        [-0.20, 0.0, 0.20],
        [0.15, -0.30, 0.15],
    ])

    # 120-degree rewards scaled by (3, 3, 30) -> here (3.674, 3.674, 36.74) style
    s_fac = math.sqrt(3.0 / 2.0)
    r = np.array([
        [3.0 * s_fac, -3.0 * s_fac, 0.0],
        [0.0, 3.0 * s_fac, -3.0 * s_fac],
        [-30.0 * s_fac, 0.0, 30.0 * s_fac],
    ])
    mu = np.array([0.5, 0.3, 0.2])
    G = 3
    kap = 1.0 - 1.0 / G

    def eval_linear_softmax(theta):
        pis = np.zeros((3, 3))
        grad_Jq = np.zeros((3, 4))
        u_q = np.zeros((3, 4))
        sigs = np.zeros(3)
        Js = np.zeros(3)
        for q in range(3):
            logits = Psi[q] @ theta + b[q]
            ex = np.exp(logits - logits.max())
            pi = ex / ex.sum()
            pis[q] = pi
            rbar = float(pi @ r[q])
            Js[q] = rbar
            rtilde = r[q] - rbar
            sig = math.sqrt(float(pi @ (rtilde ** 2)))
            sigs[q] = sig
            # grad_theta J_q = sum_a pi_a (r_a - rbar) Psi_{q,a}
            gJ = (pi * rtilde) @ Psi[q]
            grad_Jq[q] = gJ
            u_q[q] = gJ / sig
        J_tot = float(mu @ Js)
        grad_J = (mu[:, None] * grad_Jq).sum(axis=0)
        F_vec = kap * (mu[:, None] * u_q).sum(axis=0)
        Q = float(grad_J @ F_vec)
        cos_ang = Q / (np.linalg.norm(grad_J) * np.linalg.norm(F_vec))
        return pis, J_tot, grad_J, F_vec, Q, cos_ang

    th0 = np.zeros(4)
    pis0, J0, gJ0, F0, Q0, cos0 = eval_linear_softmax(th0)
    # Check pairwise distinctness of pi_0(.|q)
    d01 = np.linalg.norm(pis0[0] - pis0[1])
    d02 = np.linalg.norm(pis0[0] - pis0[2])
    d12 = np.linalg.norm(pis0[1] - pis0[2])
    assert min(d01, d02, d12) > 0.1
    print(f"Pairwise policy distances at theta=0: d01={d01:.4f}, d02={d02:.4f}, d12={d12:.4f} (all distinct)")
    print(f"At theta=0: J(0)={J0:.6f}, Q(0)={Q0:.6f}, cos={cos0:.6f}, angle={math.degrees(math.acos(cos0)):.2f} deg")
    assert Q0 < -0.1

    # Check non-conservativeness: antisymmetric part of Jacobian DF(0) != 0
    eps_fd = 1e-6
    Jac = np.zeros((4, 4))
    for j in range(4):
        ej = np.zeros(4)
        ej[j] = eps_fd
        _, _, _, Fp, _, _ = eval_linear_softmax(th0 + ej)
        _, _, _, Fm, _, _ = eval_linear_softmax(th0 - ej)
        Jac[:, j] = (Fp - Fm) / (2.0 * eps_fd)
    antisym_norm = float(np.linalg.norm(Jac - Jac.T, ord="fro"))
    print(f"Non-conservativeness ||DF(0) - DF(0)^T||_F = {antisym_norm:.6f} > 0 [PASS]")
    assert antisym_norm > 1e-2

    # Integrate ODE dot(theta) = F(theta)
    th = th0.copy()
    dt = 0.05
    for step in range(2000):
        _, _, _, k1, _, _ = eval_linear_softmax(th)
        _, _, _, k2, _, _ = eval_linear_softmax(th + 0.5 * dt * k1)
        _, _, _, k3, _, _ = eval_linear_softmax(th + 0.5 * dt * k2)
        _, _, _, k4, _, _ = eval_linear_softmax(th + dt * k3)
        th += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    pis_end, J_end, _, _, Q_end, _ = eval_linear_softmax(th)

    # Compare with true PG ascent (dot(theta) = grad_J)
    th_pg = th0.copy()
    for step in range(2000):
        _, _, g1, _, _, _ = eval_linear_softmax(th_pg)
        _, _, g2, _, _, _ = eval_linear_softmax(th_pg + 0.5 * dt * g1)
        _, _, g3, _, _, _ = eval_linear_softmax(th_pg + 0.5 * dt * g2)
        _, _, g4, _, _, _ = eval_linear_softmax(th_pg + dt * g3)
        th_pg += (dt / 6.0) * (g1 + 2 * g2 + 2 * g3 + g4)
    pis_pg, J_pg, _, _, _, _ = eval_linear_softmax(th_pg)

    print(f"GRPO ODE at t=100: J_GRPO = {J_end:.6f} (dropped from J(0)={J0:.6f}), pi_q[0] = {np.round(pis_end[:, 0], 4).tolist()}")
    print(f"True PG  at t=100: J_PG   = {J_pg:.6f}, pi_q[2] = {np.round(pis_pg[:, 2], 4).tolist()}")
    assert J_end < J0 < J_pg and pis_end[0, 0] > 0.99


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    run_s4()
    print("\nALL R28 CHECKS PASSED (exit 0).")
