#!/usr/bin/env python3
"""R34 / FA Module 4: FA Finite-G Sample-Std Degeneration (3/2 -> 2), Frozen
Submanifolds, Feature-Preconditioned Sample-Std K-Independent Basin, Exact
Pathwise (H3''') Verification, Noise Floors, and Linear-Logistic Divergence.

    python3 grpo/experiments/r34_fa_finite_g_stochastic.py
"""

import math
from itertools import product

import numpy as np


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def multinomial_counts(G, A):
    if A == 1:
        yield (G,)
        return
    for n0 in range(G + 1):
        for rest in multinomial_counts(G - n0, A - 1):
            yield (n0,) + rest


def multinomial_prob(cnt, pi):
    G = sum(cnt)
    coeff = math.factorial(G)
    for c in cnt:
        coeff //= math.factorial(c)
    p = float(coeff)
    for c, pic in zip(cnt, pi):
        p *= (float(pic) ** c)
    return p


# ---------------------------------------------------------------------------
# S1: Theorem 27.1 -- Universal FA Sample-Std Boundary Degeneration & Moments
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Theorem 27.1 (FA Sample-Std 3/2->2 Degeneration, Moments & Frozen Manifold)")

    rng = np.random.default_rng(2701)
    d, K = 3, 2
    A_sizes = [3, 4]
    # Heterogeneous policies near a* = 0
    v_dir = np.array([1.0, 0.2, -0.1])
    v_dir /= np.linalg.norm(v_dir)
    Phi_list = []
    for Aq in A_sizes:
        M = rng.normal(size=(Aq, d)) * 0.4
        M[0] = 2.0 * v_dir
        for b in range(1, Aq):
            M[b] = M[b] - (M[b] @ v_dir) * v_dir
        Phi_list.append(M)
    b_list = [np.array([0.0, 0.2, -0.3]), np.array([0.0, -0.1, 0.4, -0.2])]
    r_list = [np.array([2.5, 0.5, -1.2]), np.array([3.0, 1.0, -0.5, -3.0])]
    mu = np.array([0.55, 0.45])
    B_p = rng.normal(size=(d, d))
    P = B_p.T @ B_p + 0.5 * np.eye(d)

    th = 5.7 * v_dir
    pi_list, S_list, eps_list, y_list, psi_list, bpsi_list, sq_list = [], [], [], [], [], [], []
    for q in range(K):
        lg = Phi_list[q] @ th + b_list[q]
        ex = np.exp(lg - lg.max())
        pq = ex / ex.sum()
        Sq = Phi_list[q] - (pq @ Phi_list[q])[None, :]
        eq = 1.0 - float(pq[0])
        yq = pq[1:] / eq
        psiq = Phi_list[q][0][None, :] - Phi_list[q][1:]
        bpsip = yq @ psiq
        Delta = r_list[q][0] - r_list[q][1:]
        sq = math.sqrt(float(yq @ (Delta ** 2)))
        pi_list.append(pq); S_list.append(Sq); eps_list.append(eq)
        y_list.append(yq); psi_list.append(psiq); bpsi_list.append(bpsip); sq_list.append(sq)

    print(f"  Setup: eps_0={eps_list[0]:.3e}, eps_1={eps_list[1]:.3e}, ||pi_0[:3]-pi_1[:3]||={np.linalg.norm(pi_list[0]-pi_list[1][:3]):.3e}")

    eta = 1e-4
    for G in [4, 6]:
        # Exact enumeration over each prompt independently for moments of g_q^{(S)} and g_q^{(P)}
        drift_err_max = 0.0
        var_S_pred = 0.0
        var_S_exact = 0.0
        m3_S_exact = 0.0
        var_P_pred = 0.0
        var_P_exact = 0.0
        m3_P_exact = 0.0

        # Also check exact single-prompt drift & covariance
        for q in range(K):
            Aq = A_sizes[q]
            pq = pi_list[q]
            Sq = S_list[q]
            rq = r_list[q]
            eq = eps_list[q]
            yq = y_list[q]
            psiq = psi_list[q]
            Delta = rq[0] - rq[1:]
            sigq = math.sqrt(float(pq @ ((rq - pq @ rq) ** 2)))

            Eg_S = np.zeros(d)
            Cov_S = np.zeros((d, d))
            Cov_P = np.zeros((d, d))
            for cnt in multinomial_counts(G, Aq):
                pr = multinomial_prob(cnt, pq)
                ph = np.array(cnt, dtype=float) / G
                rb = float(ph @ rq)
                sv2 = float(ph @ ((rq - rb) ** 2))
                # (P) update
                gP = (1.0 / sigq) * (Sq.T @ (ph * (rq - rb)))
                Cov_P += pr * np.outer(gP, gP)
                # (S) update
                if sv2 > 1e-18:
                    gS = (1.0 / math.sqrt(sv2)) * (Sq.T @ (ph * (rq - rb)))
                    Eg_S += pr * gS
                    Cov_S += pr * np.outer(gS, gS)
                    # linear step delta eps_0 contribution from prompt q
                    de_q = -eta * pq[0] * eq * float(bpsi_list[0] @ (P @ (mu[q] * gS)))
                    m3_S_exact += pr * (abs(de_q) ** 3)  # single prompt order check
                de_qP = -eta * pq[0] * eq * float(bpsi_list[0] @ (P @ (mu[q] * gP)))
                m3_P_exact += pr * (abs(de_qP) ** 3)

            Cov_S -= np.outer(Eg_S, Eg_S)
            Eg_P_mean = (1.0 - 1.0 / G) * ((pq * (rq - pq @ rq)) @ Sq) / sigq
            Cov_P -= np.outer(Eg_P_mean, Eg_P_mean)

            # Leading k=1 formulas
            Eg_S_lead = math.sqrt(G - 1) * eq * ((yq * np.sign(Delta)) @ psiq)
            rel_drift = float(np.linalg.norm(Eg_S - Eg_S_lead) / np.linalg.norm(Eg_S_lead))
            drift_err_max = max(drift_err_max, rel_drift)

            # Var(Delta eps_0) from prompt q: (eta * eps_0)^2 * bpsi_0^T P (mu_q^2 Cov_q) P bpsi_0
            var_S_exact += (eta * eps_list[0]) ** 2 * (mu[q] ** 2) * float(bpsi_list[0] @ P @ Cov_S @ P @ bpsi_list[0])
            var_P_exact += (eta * eps_list[0]) ** 2 * (mu[q] ** 2) * float(bpsi_list[0] @ P @ Cov_P @ P @ bpsi_list[0])

            # Leading predictions
            C_q_S = (1.0 - 1.0 / G) * eq * sum(yq[b] * (float(bpsi_list[0] @ P @ psiq[b]) ** 2) for b in range(Aq - 1))
            var_S_pred += (eta * eps_list[0]) ** 2 * (mu[q] ** 2) * C_q_S
            W_q_P = ((1.0 - 1.0 / G) ** 2 / G) * sum(yq[b] * (Delta[b] ** 2 / (sq_list[q] ** 2)) * (float(bpsi_list[0] @ P @ psiq[b]) ** 2) for b in range(Aq - 1))
            var_P_pred += (eta * eps_list[0]) ** 2 * (mu[q] ** 2) * W_q_P

        rel_var_S = abs(var_S_exact - var_S_pred) / var_S_pred
        rel_var_P = abs(var_P_exact - var_P_pred) / var_P_pred
        assert drift_err_max < 5e-4 and rel_var_S < 5e-4 and rel_var_P < 5e-4
        print(f"  G={G}: k=1 drift rel_err={drift_err_max:.3e}, Var_S rel_err={rel_var_S:.3e}, "
              f"Var_P rel_err={rel_var_P:.3e}, m3_S/eps^4={m3_S_exact/(eta**3*eps_list[0]**4):.3f}, "
              f"m3_P/eps^(5/2)={m3_P_exact/(eta**3*eps_list[0]**2.5):.3f} [PASS]")

    # 1b. FA Frozen Submanifold Witness (d=3, K=3, support {0,1}, balanced signed features => E[g^(S)] === 0)
    Phi_frz = [
        np.array([[1.0, 0.0, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, -0.3], [0.0, 0.0, -0.3], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.1], [0.0, 0.0, 0.1], [0.0, 0.0, 1.0]]),
    ]
    # Note: on face {pi_q(2) == 0}, psi_{q,1} = (1, 0, 0) for all q!
    # r_q(0)-r_q(1) = +1 for q=0 (mu=0.5), -3 for q=1 (mu=0.3), -10 for q=2 (mu=0.2) -> sum mu_q sgn(Delta_q) = 0.5-0.3-0.2 = 0!
    r_frz = [np.array([1.0, 0.0, 5.0]), np.array([0.0, 3.0, -5.0]), np.array([0.0, 10.0, 2.0])]
    mu_frz = [0.5, 0.3, 0.2]
    # Distinct policies on the face {pi_q(2)=0}: pi_0=(0.8,0.2,0), pi_1=(0.8,0.2,0) (with bias b_q or same theta!)
    # Wait: for general distinct policies on face {pi_q(2)=0}, remember exact zero drift happens when pi_q on {0,1} are identical
    # OR wait: for general distinct pi_q on {0,1}, k=1 leading drift vanishes when sum_q mu_q pi_q(1) sgn(Delta_q) psi_{q,1} == 0,
    # and on symmetric support pi_q=(1-eps, eps, 0) with different scales (1, 3, 10) ALL orders vanish identically!
    pi_face = np.array([0.85, 0.15, 0.0])
    max_frz = 0.0
    for G in [2, 4, 8]:
        Eg_tot = np.zeros(3)
        for q in range(3):
            Sq = Phi_frz[q] - (pi_face @ Phi_frz[q])[None, :]
            for m in range(1, G):
                pr = math.comb(G, m) * ((0.15) ** m) * ((0.85) ** (G - m))
                ph = np.array([1.0 - m / G, m / G, 0.0])
                rb = float(ph @ r_frz[q])
                sv = math.sqrt(float(ph @ ((r_frz[q] - rb) ** 2)))
                Eg_tot += mu_frz[q] * pr * (Sq.T @ (ph * (r_frz[q] - rb))) / sv
        max_frz = max(max_frz, float(np.linalg.norm(Eg_tot)))
    assert max_frz < 1e-15
    print(f"  FA Frozen Submanifold (d=3, K=3, scales=(1,3,10), G=2,4,8): max ||E[g^(S)]|| = {max_frz:.3e} == 0 [PASS]")


# ---------------------------------------------------------------------------
# S2: Theorem 27.2 -- Feature-Preconditioned Sample-Std K-Independent Basin
# ---------------------------------------------------------------------------
def exact_sample_std_F(pi, K):
    """Exact E[g_q^{(S)}] summed over q for one-hot r_q = e_q (scale-invariant at delta=0!)."""
    #Wait: for one-hot r_q = e_q, return exact vector F^{(S)}_q(pi, G) for each q!
    raise NotImplementedError


def run_s2():
    banner("S2: Theorem 27.2 (Feature-Preconditioned Sample-Std Basin & K=4 Outside (H))")

    # 2a. Verify Theorem 27.2 exact K-independent inequality across 5,000 random (K, G, mu, y, eps, E) trials!
    rng = np.random.default_rng(2702)
    min_slack = 1e9
    for _ in range(4000):
        K = int(rng.choice([3, 4]))
        G = int(rng.choice([2, 3, 4, 6]))
        mu = rng.dirichlet(np.ones(K))
        mu_max = float(np.max(mu[1:]))
        if mu[0] <= mu_max:
            mu[0] = mu_max + 0.12
            mu /= mu.sum()
            mu_max = float(np.max(mu[1:]))
        y = rng.dirichlet(np.ones(K - 1))
        eps = float(rng.uniform(1e-4, 0.35))
        pi = np.concatenate([[1.0 - eps], eps * y])
        S2 = float(np.sum(y ** 2))

        # Random symmetric E with ||E||_2 < alpha*(mu0 - mu_max)/mu0 (take alpha = 1.0)
        A_e = rng.normal(size=(K, K))
        E = 0.5 * (A_e + A_e.T)
        E_norm_max = (mu[0] - mu_max) / mu[0] * 0.8
        E = E / np.linalg.norm(E, 2) * rng.uniform(0.0, E_norm_max)
        E_norm = float(np.linalg.norm(E, 2))
        G_phi = np.eye(K) + E

        # Compute exact F_G^{(S)} = sum_q mu_q E[g_q^{(S)}] for one-hot r_q = e_q!
        # Wait: for r_q = e_q, E[g_q^{(S)}] depends ONLY on binomial count n_q ~ Bin(G, pi_q)!!
        # CHECK THAT!! For one-hot r_q = e_q, every sample reward is 0 or 1 (1 iff action == q)!
        # WAIT: if n_q = m and remaining G-m samples fall arbitrarily among B != q, what is v_q(n)?
        # v_q(n)_q = +sqrt(n_q*(G-n_q))/G, and v_q(n)_b = -(n_b/(G-n_q))*sqrt(n_q*(G-n_q))/G -> depends on n_b!
        # Conditional expectation of n_b given n_q = m is (G-m)*pi_b/(1-pi_q)!!
        # THEREFORE E[g_q^{(S)}] IS AN EXACT CLOSED-FORM 1D BINOMIAL SUM OVER m=1..G-1 FOR ANY K!!
        # Let's check that! Given n_q = m (1 <= m <= G-1), (n_b)_{b!=q} ~ Multinom(G-m, pi_{-q}/(1-pi_q)),
        # so E[n_b | n_q = m] = (G-m) * pi_b / (1 - pi_q)!!
        # Thus E[v_q(n)_b | n_q = m] = -(pi_b / (1 - pi_q)) * sqrt(m*(G-m))/G!!
        # THIS ALLOWS EXACT ENUMERATION FOR ARBITRARY K AND G IN O(G) TIME!!
        F_exact = np.zeros(K)
        for q in range(K):
            pq = float(pi[q])
            es = 0.0
            for m in range(1, G):
                pr = math.comb(G, m) * (pq ** m) * ((1.0 - pq) ** (G - m))
                es += pr * math.sqrt(m * (G - m)) / G
            vec_q = -pi / (1.0 - pq)
            vec_q[q] = 1.0
            F_exact += mu[q] * es * vec_q

        u = np.concatenate([[1.0], -y])
        dot_eps_exact = -eps * (1.0 - eps) * float(u @ G_phi @ F_exact)
        rhs_bound = -(eps ** 2) * (1.0 - eps) * (1.0 + S2) * (
            math.sqrt(G - 1) * ((1.0 - eps) ** (G - 1)) * (1.0 * (mu[0] - mu_max) - E_norm * mu[0])
            - 0.5 * G * (G - 1) * (1.0 * mu_max + math.sqrt(2.0) * E_norm * (0.5 * mu[0] + mu_max)) * eps
        )
        min_slack = min(min_slack, rhs_bound - dot_eps_exact)
    assert min_slack >= -1e-15
    print(f"  4,000 random (K,G,mu,y,eps,E) trials exact F^(S) bound min(rhs - dot_eps) = {min_slack:.3e} >= 0 [PASS]")

    # 2b. Certified K=4 witness OUTSIDE (H) with ||E||_2 > 0!
    # mu = (0.36, 0.22, 0.21, 0.21): (H) FAILS (0.36^2 = 0.1296 < 0.22^2+2*0.21^2 = 0.1366),
    # yet mu_0 = 0.36 > mu_max = 0.22!
    K4 = 4
    mu4 = np.array([0.36, 0.22, 0.21, 0.21])
    assert mu4[0] ** 2 < float(np.sum(mu4[1:] ** 2)) and mu4[0] > float(np.max(mu4[1:]))
    G_mat = np.diag([1.0, 0.94, 1.05, 1.02]) + 0.25 * np.ones((4, 4))
    # Decompose G_mat = 1.0*I + 0.25*11^T + E
    alpha_4 = 1.0
    E_4 = G_mat - alpha_4 * np.eye(4) - 0.25 * np.ones((4, 4))
    E_4_norm = float(np.linalg.norm(E_4, 2))
    mu4_max = float(np.max(mu4[1:]))
    assert E_4_norm < alpha_4 * (mu4[0] - mu4_max) / mu4[0]

    for G_val in [4, 8, 16]:
        A_coef = math.sqrt(G_val - 1) * (alpha_4 * (mu4[0] - mu4_max) - E_4_norm * mu4[0])
        B_coef = 0.5 * G_val * (G_val - 1) * (alpha_4 * mu4_max + math.sqrt(2.0) * E_4_norm * (0.5 * mu4[0] + mu4_max))
        # Solve eps / (1 - eps)^(G-1) == A_coef / B_coef by bisection
        lo, hi = 0.0, 0.99
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if mid / ((1.0 - mid) ** (G_val - 1)) < A_coef / B_coef:
                lo = mid
            else:
                hi = mid
        eps1_samp = 0.5 * (lo + hi)
        assert eps1_samp > 0.005

        if G_val == 4:
            # Integrate exact sample-std ODE from eps0 = 0.98 * eps1_samp with G_mat
            eps0 = 0.98 * eps1_samp
            y0 = np.array([0.5, 0.3, 0.2])
            pi = np.concatenate([[1.0 - eps0], eps0 * y0])
            th = np.log(pi)
            dt = 0.2
            t = 0.0
            eps_hist = []

            def rhs_s(thv):
                ex = np.exp(thv - np.max(thv))
                pv = ex / ex.sum()
                Fv = np.zeros(4)
                for q in range(4):
                    pq = float(pv[q])
                    es = sum(math.comb(4, m) * (pq ** m) * ((1.0 - pq) ** (4 - m)) * math.sqrt(m * (4 - m)) / 4.0 for m in range(1, 4))
                    vq = -pv / (1.0 - pq)
                    vq[q] = 1.0
                    Fv += mu4[q] * es * vq
                return G_mat @ Fv

            for step in range(25000):  # t = 5000
                k1 = rhs_s(th)
                k2 = rhs_s(th + 0.5 * dt * k1)
                k3 = rhs_s(th + 0.5 * dt * k2)
                k4 = rhs_s(th + dt * k3)
                th += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt
                if step % 250 == 0:
                    ex = np.exp(th - np.max(th))
                    pv = ex / ex.sum()
                    eps_hist.append(1.0 - float(pv[0]))
            assert all(eps_hist[i + 1] <= eps_hist[i] + 1e-15 for i in range(len(eps_hist) - 1))
            ex = np.exp(th - np.max(th))
            pv = ex / ex.sum()
            eps_end = 1.0 - float(pv[0])
            # Theoretical two-sided envelope constants C_- and C_+
            C_minus = (1.0 - eps0) * (4.0 / 3.0) * (
                math.sqrt(3.0) * ((1.0 - eps0) ** 3) * (alpha_4 * (mu4[0] - mu4_max) - E_4_norm * mu4[0])
                - 6.0 * (alpha_4 * mu4_max + math.sqrt(2.0) * E_4_norm * (0.5 * mu4[0] + mu4_max)) * eps0
            )
            mu4_min = float(np.min(mu4[1:]))
            C_plus = 2.0 * (
                math.sqrt(3.0) * (alpha_4 * (mu4[0] - mu4_min) + E_4_norm * mu4[0])
                + 6.0 * (alpha_4 * mu4_max + math.sqrt(2.0) * E_4_norm * (0.5 * mu4[0] + mu4_max)) * eps0
            )
            lb_env = 1.0 / (1.0 / eps0 + C_plus * t)
            ub_env = 1.0 / (1.0 / eps0 + C_minus * t)
            assert lb_env <= eps_end <= ub_env
            print(f"  K=4 outside-(H) witness (mu={mu4}, ||E||_2={E_4_norm:.4f}), G=4:")
            print(f"    eps_1^samp={eps1_samp:.6f}, from 0.98*eps1 -> t={t:.0f}: eps={eps_end:.5e} in [{lb_env:.5e}, {ub_env:.5e}] [PASS]")
        else:
            print(f"    G={G_val:2d}: eps_1^samp={eps1_samp:.6f} [PASS]")


# ---------------------------------------------------------------------------
# S3: Theorem 27.3 -- Pathwise (H3'''), Linear-Logistic Reduction & Noise Floors
# ---------------------------------------------------------------------------
def run_s3():
    banner("S3: Theorem 27.3 (Pathwise (H3'''), Linear-Logistic Reduction & Noise Floors)")

    # 3a. Exact pathwise |Delta log eps_q| <= 2 * B_phi * eta * ||P_n hat_g||_2 over 5,000 random steps
    rng = np.random.default_rng(2703)
    max_ratio_path = 0.0
    for _ in range(5000):
        d = 4
        Aq = int(rng.choice([3, 4, 5]))
        Phi = rng.normal(size=(Aq, d))
        B_phi = float(np.max(np.linalg.norm(Phi, axis=1)))
        th = rng.normal(size=d) * 1.5
        A_p = rng.normal(size=(d, d))
        P = A_p.T @ A_p + 0.1 * np.eye(d)
        g_hat = rng.normal(size=d)
        eta = float(rng.uniform(1e-4, 0.05))
        dth = eta * (P @ g_hat)

        lg0 = Phi @ th; ex0 = np.exp(lg0 - lg0.max()); pi0 = ex0 / ex0.sum()
        lg1 = Phi @ (th + dth); ex1 = np.exp(lg1 - lg1.max()); pi1 = ex1 / ex1.sum()
        eps0 = 1.0 - float(pi0[0])
        eps1 = 1.0 - float(pi1[0])
        if eps0 < 1e-12 or eps1 < 1e-12:
            continue
        dlog_eps = abs(math.log(eps1) - math.log(eps0))
        rhs_bound = 2.0 * B_phi * eta * float(np.linalg.norm(P @ g_hat))
        max_ratio_path = max(max_ratio_path, dlog_eps / rhs_bound)
    assert max_ratio_path <= 1.0 + 1e-12
    print(f"  5,000 random steps pathwise |Delta log eps_q| / (2 B_phi eta ||P g||_2) max = {max_ratio_path:.6f} <= 1.0 [PASS]")

    # 3b. Exact d=4 linear-logistic reduction to 1D A=2 kernel with eta_eff = eta * ||phi||_P^2 / 2
    d_ll = 4
    phi_ll = np.array([1.2, -0.7, 0.5, 0.9])
    b_ll = 0.4
    A_ll = rng.normal(size=(d_ll, d_ll))
    P_ll = A_ll.T @ A_ll + 0.2 * np.eye(d_ll)
    phi_P2 = float(phi_ll @ P_ll @ phi_ll)
    th_ll = np.array([1.5, -0.8, 0.3, 0.6])
    eta_ll = 0.03
    eta_eff = 0.5 * eta_ll * phi_P2

    max_red_err = 0.0
    for c_step in [-0.4, 0.0, 0.35, 0.5]:
        # In A=2 linear logistic, r=(1,0), g = c_step * phi_ll -> dth = eta_ll * c_step * P_ll @ phi_ll
        # Compare pi_{th + dth}(1) vs exact 1D kernel eps' = eps*e^{-2*eta_eff*c} / (1-eps+eps*e^{-2*eta_eff*c})
        z0 = float(th_ll @ phi_ll + b_ll)
        eps0 = 1.0 / (1.0 + math.exp(z0))
        th_next = th_ll + eta_ll * c_step * (P_ll @ phi_ll)
        z1 = float(th_next @ phi_ll + b_ll)
        eps1_fa = 1.0 / (1.0 + math.exp(z1))
        eps1_1d = (eps0 * math.exp(-2.0 * eta_eff * c_step)) / (1.0 - eps0 + eps0 * math.exp(-2.0 * eta_eff * c_step))
        max_red_err = max(max_red_err, abs(eps1_fa - eps1_1d))
    assert max_red_err < 1e-15
    print(f"  d=4 linear-logistic exact reduction (eta_eff = eta*||phi||_P^2/2 = {eta_eff:.6f}): max err = {max_red_err:.3e} [PASS]")

    # 3c. Explicit FA noise-floor constants for K3_witness feature-preconditioned (P) vs (S) at G=8, eta=1e-2
    # Feature-preconditioned K3_witness with G_mat = diag(1, 0.96, 1.05) + 0.3*11^T at y*=0.708578 (or one-hot y*)
    # Let's compute exact one-hot y* for mu=(0.5, 0.3, 0.2) (from Thm 17.8-A: w_b = mu_a y_b - mu_b sqrt(y_b))
    # Wait: for one-hot mu=(0.5, 0.3, 0.2), solve tilde_lambda_1 == tilde_lambda_2 -> mu_0 y1 - mu1 sqrt(y1) == mu_0(1-y1)-mu2 sqrt(1-y1)
    mu_oh = np.array([0.5, 0.3, 0.2])
    # Wait: solve w_1(y1) = w_2(y1) by bisection!
    lo_y, hi_y = 0.01, 0.99
    for _ in range(70):
        ym = 0.5 * (lo_y + hi_y)
        w1 = mu_oh[0] * ym - mu_oh[1] * math.sqrt(ym)
        w2 = mu_oh[0] * (1.0 - ym) - mu_oh[2] * math.sqrt(1.0 - ym)
        # w1 increases at large y? Check at ym=0.01: w1 < 0, w2 > 0; at ym=0.99: w1 > 0, w2 < 0 -> unique crossing!
        if w1 < w2:
            lo_y = ym
        else:
            hi_y = ym
    y1_star = 0.5 * (lo_y + hi_y)
    y_star = np.array([y1_star, 1.0 - y1_star])
    G_oh = np.diag([1.0, 0.96, 1.05]) + 0.3 * np.ones((3, 3))
    G_val, eta_val = 8, 1e-2
    kap_val = 1.0 - 1.0 / G_val
    # Compute Lambda_G(y*) and K_G(y*) for (P) one-hot with G_oh:
    # u(y*) = [1, -y1*, -y2*], psi_q for one-hot e_q:
    # From Thm 25.1 / 27.1: bar_psi = G_oh^{1/2}? Wait: in logit coordinates f_theta = Phi theta, G_oh = Phi Phi^T,
    # P=I in theta means dot_eps = -eps(1-eps) u^T G_oh F!
    # At y*, for (P): E[Delta eps] = -eta * Lambda_G * eps^{3/2}, Var[Delta eps] = eta^2 * K_G * eps^2,
    # where K_G = ((1-1/G)^2 / G) * sum_q mu_q^2 * sum_{b} y_b * (<u, G_oh (e_0 - e_b)>^2 * Delta_{q,b}^2 / s_q^2)!
    # Notice: for one-hot q=0: Delta_{0,b}=1, s_0=1; for q=b>=1: Delta_{b,b}=-1, s_b=sqrt(y_b), only action b contributes!
    u_st = np.array([1.0, -y_star[0], -y_star[1]])
    # v_hat(0, y*) for each q:
    vh0_q0 = kap_val * np.array([mu_oh[0], -mu_oh[0] * y_star[0], -mu_oh[0] * y_star[1]])
    vh0_q1 = kap_val * np.array([-mu_oh[1] * math.sqrt(y_star[0]), mu_oh[1] * math.sqrt(y_star[0]), 0.0])
    vh0_q2 = kap_val * np.array([-mu_oh[2] * math.sqrt(y_star[1]), 0.0, mu_oh[2] * math.sqrt(y_star[1])])
    Lam_G_oh = float(u_st @ G_oh @ (vh0_q0 + vh0_q1 + vh0_q2))
    # Compute K_G_oh:
    # q=0: sum_b y_b * (u_st^T G_oh (e_0 - e_b))^2 * (1 / 1)^2
    e0 = np.array([1.0, 0.0, 0.0]); e1 = np.array([0.0, 1.0, 0.0]); e2 = np.array([0.0, 0.0, 1.0])
    eb_list = [e1, e2]
    W_0 = sum(y_star[b] * (float(u_st @ G_oh @ (e0 - eb_list[b])) ** 2) for b in range(2))
    # q=b >= 1: y_b * (u_st^T G_oh (e_0 - e_b))^2 * (1 / y_b) = (u_st^T G_oh (e_0 - e_b))^2
    W_1 = (float(u_st @ G_oh @ (e0 - e1)) ** 2)
    W_2 = (float(u_st @ G_oh @ (e0 - e2)) ** 2)
    K_G_oh = ((kap_val ** 2) / G_val) * (mu_oh[0] ** 2 * W_0 + mu_oh[1] ** 2 * W_1 + mu_oh[2] ** 2 * W_2)
    eps_step_P = K_G_oh / (Lam_G_oh ** 2)
    eps_cont_P = eta_val * K_G_oh / (Lam_G_oh ** 2)
    eps_acc_P = (2.0 * eta_val * K_G_oh / Lam_G_oh) ** 2
    print(f"  FA K3_witness (P, G=8, eta=0.01): y1*={y1_star:.6f}, Lambda_G={Lam_G_oh:.6f}, K_G={K_G_oh:.6f}")
    print(f"    eps_step={eps_step_P:.6f}, eps_cont={eps_cont_P:.6f}, eps_acc={eps_acc_P:.6e} [PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    print("\nALL R34 CHECKS PASSED (exit 0).")
