#!/usr/bin/env python3
"""R33 / FA Module 3: FA Feature-Preconditioned Basins, Universal (H) Barrier,
Gap Recovery via B&B, Arbitrary (K,d) Binary Collapse Cones & Poisson Scaling,
and Distinct-Policy Contextual Linear Softmax Open Basin.

    python3 grpo/experiments/r33_fa_basins_cones.py
"""

import heapq
import math
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from mpmath import iv, mp

iv.dps = 50
mp.dps = 60


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# Helpers: Tabular / Feature-Preconditioned One-Hot Formulas
# ---------------------------------------------------------------------------
def v_hat_tab(y, eps, mu, kap=1.0):
    """Exact F_tab(pi) / sqrt(eps) * (kap if included) for pi=(1-eps, eps*y)."""
    m = len(y)
    T = sum(mu[b + 1] * math.sqrt(y[b] / (1.0 - eps * y[b])) for b in range(m))
    v0 = kap * (mu[0] * math.sqrt(1.0 - eps) - (1.0 - eps) * T)
    C = mu[0] * math.sqrt(1.0 - eps) + eps * T
    vb = [kap * (mu[b + 1] * math.sqrt(y[b] / (1.0 - eps * y[b])) - y[b] * C) for b in range(m)]
    return np.array([v0] + vb, dtype=float)


def g_tab_star(y, eps, mu):
    """Normalized tabular g*(eps, y) = g_tab / kappa_G."""
    m = len(y)
    S2 = sum(v * v for v in y)
    term_a = mu[0] * ((1.0 - eps) ** 1.5) * (1.0 + S2)
    term_c = (1.0 - eps) * sum(
        mu[b + 1] * math.sqrt(y[b]) * ((1.0 + y[b]) - eps * (1.0 + S2)) / math.sqrt(1.0 - eps * y[b])
        for b in range(m)
    )
    return term_a - term_c


def R_func(y, mu):
    S2 = sum(v * v for v in y)
    return sum(mu[b + 1] * math.sqrt(y[b]) * (1.0 + y[b]) for b in range(len(y))) / (1.0 + S2)


# ---------------------------------------------------------------------------
# S1: Theorem 26.1(a)-(c),(e) -- Feature-Preconditioned Softmax
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Theorem 26.1 (Feature-Preconditioned Basin & Universal (H) Barrier)")

    # 1a. Sympy exact identities for K=3, 4
    for K in [3, 4]:
        m = K - 1
        eps = sp.Symbol("eps", positive=True)
        kap = sp.Symbol("kap", positive=True)
        alpha = sp.Symbol("alpha", positive=True)
        rho = sp.Symbol("rho", real=True)
        mu = sp.symbols(f"mu0:{K}", positive=True)
        y = sp.symbols(f"y1:{K}", positive=True)

        pi = sp.Matrix([1 - eps] + [eps * y[b] for b in range(m)])
        Pi = sp.diag(*pi) - pi * pi.T
        S_term = mu[0] * sp.sqrt((1 - eps) / eps) + sum(mu[b + 1] * sp.sqrt(eps * y[b] / (1 - eps * y[b])) for b in range(m))
        Phi = sp.Matrix([
            kap * (mu[0] / sp.sqrt((1 - eps) * eps) - S_term)
        ] + [
            kap * (mu[b + 1] / sp.sqrt(eps * y[b] * (1 - eps * y[b])) - S_term) for b in range(m)
        ])
        F_tab = sp.Matrix([pi[c] * Phi[c] for c in range(K)])

        # Equicorrelated invariance: G_eq = alpha*I + rho*1*1^T -> Pi * G_eq * F_tab == alpha * Pi * F_tab
        ones = sp.ones(K, K)
        G_eq = alpha * sp.eye(K) + rho * ones
        subs_y = {y[-1]: 1 - sum(y[:-1])}
        diff_eq = sp.simplify((Pi * G_eq * F_tab - alpha * Pi * F_tab).subs(subs_y))
        assert diff_eq == sp.zeros(K, 1)

        # Symmetric perturbation G = alpha*I + rho*1*1^T + E: check g_G == alpha*g_tab + (1-eps)*u^T E v_hat
        E_sym = sp.Matrix(K, K, lambda i, j: sp.Symbol(f"e{min(i,j)}{max(i,j)}", real=True))
        G_pert = G_eq + E_sym
        g_G_lhs = sp.simplify(((Pi * G_pert * F_tab)[0]) / (eps ** sp.Rational(3, 2)))
        u_vec = sp.Matrix([1] + [-y[b] for b in range(m)])
        v_hat = F_tab / sp.sqrt(eps)
        g_tab_sym = ((Pi * F_tab)[0]) / (eps ** sp.Rational(3, 2))
        g_G_rhs = alpha * g_tab_sym + (1 - eps) * (u_vec.T * E_sym * v_hat)[0, 0]
        assert sp.simplify((g_G_lhs - g_G_rhs).subs(subs_y)) == 0

        # Universal (H) barrier at y_circ_b = mu_b^2 / L^2 (L = ||mu_{-0}||_2)
        L_sym = sp.Symbol("L", positive=True)
        y_circ = [mu[b + 1] ** 2 / (L_sym ** 2) for b in range(m)]
        # Limit as eps -> 0: v_hat_0(0, y) = kap*(mu0 - sum mu_b sqrt(y_b)), v_hat_b(0, y) = kap*(mu_b sqrt(y_b) - mu0 y_b)
        v_hat_0_lim = kap * (mu[0] - sum(mu[b + 1] * sp.sqrt(y_circ[b]) for b in range(m)))
        v_hat_b_lim = [kap * (mu[b + 1] * sp.sqrt(y_circ[b]) - mu[0] * y_circ[b]) for b in range(m)]
        v_hat_lim = sp.Matrix([v_hat_0_lim] + v_hat_b_lim)
        u_circ = sp.Matrix([1] + [-y_circ[b] for b in range(m)])
        # Substitute sum_{b>=1} mu_{b+1}^2 = L_sym^2
        # Check v_hat_lim == kap * (mu0 - L_sym) * u_circ under sum mu_b^2 == L^2
        ratio_expr = v_hat_lim - kap * (mu[0] - L_sym) * u_circ
        # Replace mu_{K-1}^2 = L^2 - sum_{b=0}^{m-2} mu_{b+1}^2
        sub_L = {mu[-1]: sp.sqrt(L_sym ** 2 - sum(mu[b + 1] ** 2 for b in range(m - 1)))}
        diff_circ = sp.simplify(ratio_expr.subs(sub_L))
        assert diff_circ == sp.zeros(K, 1)
        print(f"  Sympy K={K}: equicorrelated, g_G decomposition, and universal (H) barrier residuals == 0 [PASS]")

    # 1b. 10,000 random trials verifying elementary B_Phi(mu) perturbation bound
    rng = np.random.default_rng(2601)
    min_slack = 1e9
    for _ in range(10000):
        K = int(rng.choice([3, 4, 5]))
        mu = rng.dirichlet(np.ones(K))
        if mu[0] < np.linalg.norm(mu[1:]):
            mu[0] = np.linalg.norm(mu[1:]) + 0.05
            mu /= mu.sum()
        y = rng.dirichlet(np.ones(K - 1))
        eps = float(rng.uniform(0.0, 0.92))
        S2 = float(np.sum(y ** 2))
        u = np.concatenate([[1.0], -y])
        vh = v_hat_tab(y, eps, mu, kap=1.0)
        A_e = rng.normal(size=(K, K))
        E = 0.5 * (A_e + A_e.T)
        E_norm = float(np.linalg.norm(E, 2))
        lhs = (1.0 - eps) * abs(float(u @ E @ vh)) / (1.0 + S2)
        B_phi = math.sqrt(mu[0] ** 2 + ((K - 1) / K) * (float(np.max(mu[1:])) ** 2))
        rhs = E_norm * math.sqrt(1.0 - eps) * B_phi
        min_slack = min(min_slack, rhs - lhs)
    assert min_slack >= -1e-15
    print(f"  10,000 random trials elementary B_Phi bound min(rhs - lhs) = {min_slack:.3e} >= 0 [PASS]")

    # 1c. Whole-chart basin radii and ODE verification under non-equicorrelated G = alpha*I + rho*11^T + E
    # Use analytic bound M_Lambda^(a) = sqrt(1.05)*||mu_{-0}||_2 (Thm 22.2 / Thm 26.1(e))
    pools = [
        ("K3_witness", np.array([0.5, 0.3, 0.2]), np.diag([1.0, 0.96, 1.05]) + 0.3 * np.ones((3, 3))),
        ("K4_wide", np.array([0.5, 0.2, 0.15, 0.15]), np.diag([1.0, 1.04, 0.96, 1.02]) + 0.2 * np.ones((4, 4))),
    ]
    for name, mu, G_mat in pools:
        # Decompose G = alpha*I + rho*11^T + E choosing alpha=1.0 and rho from mean off-diagonal
        K = len(mu)
        off = (np.sum(G_mat) - np.trace(G_mat)) / (K * (K - 1))
        alpha_val = 1.0
        E_mat = G_mat - alpha_val * np.eye(K) - off * np.ones((K, K))
        E_norm = float(np.linalg.norm(E_mat, 2))
        ML_a = math.sqrt(1.05) * float(np.linalg.norm(mu[1:]))
        B_phi = math.sqrt(mu[0] ** 2 + ((K - 1) / K) * (float(np.max(mu[1:])) ** 2))
        eps_crit_G = (alpha_val * (mu[0] - ML_a) - E_norm * B_phi) / (alpha_val * (mu[0] - 0.5 * ML_a))
        assert eps_crit_G > 0.15

        # Run RK4 ODE from 0.98 * eps_crit_G with skewed initial y
        eps0 = 0.98 * eps_crit_G
        y0 = np.ones(K - 1) / (K - 1)
        y0[0] += 0.25
        y0[-1] -= 0.25
        pi = np.concatenate([[1.0 - eps0], eps0 * y0])
        th = np.log(pi)
        kap_g = 7.0 / 8.0
        dt = 0.05
        eps_hist = []
        t = 0.0
        for step in range(40000):  # t = 2000
            def rhs(thv):
                ex = np.exp(thv - np.max(thv))
                pv = ex / ex.sum()
                S_tm = np.sum(mu * np.sqrt(pv / (1.0 - pv)))
                Fv = kap_g * pv * (mu / np.sqrt(pv * (1.0 - pv)) - S_tm)
                return G_mat @ Fv
            k1 = rhs(th)
            k2 = rhs(th + 0.5 * dt * k1)
            k3 = rhs(th + 0.5 * dt * k2)
            k4 = rhs(th + dt * k3)
            th += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
            if step % 200 == 0:
                ex = np.exp(th - np.max(th))
                pv = ex / ex.sum()
                eps_hist.append(1.0 - float(pv[0]))
        # Check monotonic decrease of eps
        assert all(eps_hist[i + 1] <= eps_hist[i] + 1e-15 for i in range(len(eps_hist) - 1))
        ex = np.exp(th - np.max(th))
        pv = ex / ex.sum()
        eps_end = 1.0 - float(pv[0])
        y_end = pv[1:] / eps_end
        # Compute Lambda_G(y_end) and compare t^2*eps_end vs 4/Lambda_G(y_end)^2
        vh0 = v_hat_tab(y_end, 0.0, mu, kap=kap_g)
        u_end = np.concatenate([[1.0], -y_end])
        Lam_end = float(u_end @ G_mat @ vh0)
        pred_rate = 4.0 / (Lam_end ** 2)
        obs_rate = (t ** 2) * eps_end
        assert abs(obs_rate - pred_rate) / pred_rate < 0.05
        print(f"  {name}: ||E||_2={E_norm:.4f}, eps_crit(mu,G)={eps_crit_G:.6f}, "
              f"from 0.98*eps_crit -> t={t:.0f}: eps={eps_end:.3e}, t^2*eps={obs_rate:.3f} vs 4/Lam_G^2={pred_rate:.3f} [PASS]")


# ---------------------------------------------------------------------------
# S2: Theorem 26.1(d) -- Gap Recovery in (H)\(H_Lambda) via 50-digit mpmath.iv B&B
# ---------------------------------------------------------------------------
def _fr_iv(fr):
    x = mp.mpf(fr.numerator) / fr.denominator
    d = abs(x) * mp.mpf("1e-45") + mp.mpf("1e-48")
    return iv.mpf([x - d, x + d])


def run_s2():
    banner("S2: Theorem 26.1(d) (50-digit mpmath.iv B&B Gap Recovery Certificate)")

    # Certified K=3 counterexample mu = (426/1000, 374/1000, 200/1000) where tabular min Lambda_tab < 0
    mu_r = [Fr(426, 1000), Fr(374, 1000), Fr(200, 1000)]
    mu_iv = [_fr_iv(v) for v in mu_r]
    # G = diag(1, 3/10, 3/2) -> alpha=1, E = diag(0, -7/10, 1/2)
    G_diag_r = [Fr(1), Fr(3, 10), Fr(3, 2)]
    G_iv = [_fr_iv(v) for v in G_diag_r]
    kap_r = Fr(7, 8)
    kap_iv = _fr_iv(kap_r)

    def Lambda_G_iv(y1_iv):
        y2_iv = iv.mpf(1) - y1_iv
        if y2_iv.a < 0:
            y2_iv = iv.mpf([mp.mpf(0), y2_iv.b])
        sy1 = iv.sqrt(y1_iv) if y1_iv.a >= 0 else iv.mpf([mp.mpf(0), mp.sqrt(y1_iv.b)])
        sy2 = iv.sqrt(y2_iv) if y2_iv.a >= 0 else iv.mpf([mp.mpf(0), mp.sqrt(y2_iv.b)])
        vh0 = kap_iv * (mu_iv[0] - mu_iv[1] * sy1 - mu_iv[2] * sy2)
        vh1 = kap_iv * (mu_iv[1] * sy1 - mu_iv[0] * y1_iv)
        vh2 = kap_iv * (mu_iv[2] * sy2 - mu_iv[0] * y2_iv)
        return G_iv[0] * vh0 - y1_iv * G_iv[1] * vh1 - y2_iv * G_iv[2] * vh2

    # 1D B&B over y1 in [0, 1] for min Lambda_G(y1)
    # To avoid overestimation of y1*(...), evaluate with 1-step splitting (fast in 1D!)
    pq = []
    lo0, hi0 = mp.mpf(0), mp.mpf(1)
    val0 = Lambda_G_iv(iv.mpf([lo0, hi0]))
    heapq.heappush(pq, (val0.a, 0, lo0, hi0, val0.b))
    global_ub = mp.mpf("1e9")
    boxes_1d = 0
    while pq and boxes_1d < 2000:
        lb, _, lo, hi, ub = heapq.heappop(pq)
        mid = (lo + hi) * mp.mpf("0.5")
        vm = Lambda_G_iv(iv.mpf([mid, mid]))
        if vm.b < global_ub:
            global_ub = vm.b
        if global_ub - lb <= mp.mpf("1e-7"):
            heapq.heappush(pq, (lb, boxes_1d, lo, hi, ub))
            break
        for a, b in [(lo, mid), (mid, hi)]:
            v = Lambda_G_iv(iv.mpf([a, b]))
            boxes_1d += 1
            heapq.heappush(pq, (v.a, boxes_1d, a, b, v.b))
    min_lb_1d = min(item[0] for item in pq)
    assert min_lb_1d > 0
    print(f"  1D B&B certified min_{{y in [0,1]}} Lambda_G(y) in [{mp.nstr(min_lb_1d, 10)}, {mp.nstr(global_ub, 10)}] > 0 (boxes={boxes_1d}) [CERTIFIED]")

    # Also certify tabular counterexample fails at y1 = 7033/10000 for reference:
    def Lambda_tab_iv(y1_iv):
        y2_iv = iv.mpf(1) - y1_iv
        sy1, sy2 = iv.sqrt(y1_iv), iv.sqrt(y2_iv)
        return kap_iv * (mu_iv[0] * (1 + y1_iv ** 2 + y2_iv ** 2) - mu_iv[1] * sy1 * (1 + y1_iv) - mu_iv[2] * sy2 * (1 + y2_iv))

    ltab_pt = Lambda_tab_iv(_fr_iv(Fr(7033, 10000)))
    assert ltab_pt.b < 0

    # 2D certification over (eps, y1) in [0, eps_cert] x [0, 1] without O(h) dependency blow-up:
    # Write g_G(eps, y) = Lambda_G(y) + eps * delta_g_G(eps, y) with cancellation-free delta_g_G!
    # Since sqrt(1-eps) - 1 = -eps/(1+sqrt(1-eps)) and 1/sqrt(1-eps*yb) - 1 = eps*yb/(sqrt(1-eps*yb)*(1+sqrt(1-eps*yb))),
    # delta_g_G = (g_G(eps,y) - Lambda_G(y)) / eps is bounded continuously on [0, eps_cert] x [0, 1]!
    eps_cert_r = Fr(1, 200)  # 0.005
    eps_cert = _fr_iv(eps_cert_r).b
    eps_box_iv = iv.mpf([mp.mpf(0), eps_cert])

    def delta_g_G_iv(eps_iv, y1_iv):
        y2_iv = iv.mpf(1) - y1_iv
        if y2_iv.a < 0:
            y2_iv = iv.mpf([mp.mpf(0), y2_iv.b])
        sy1 = iv.sqrt(y1_iv) if y1_iv.a >= 0 else iv.mpf([mp.mpf(0), mp.sqrt(y1_iv.b)])
        sy2 = iv.sqrt(y2_iv) if y2_iv.a >= 0 else iv.mpf([mp.mpf(0), mp.sqrt(y2_iv.b)])
        om_eps = iv.mpf(1) - eps_iv
        sq_om = iv.sqrt(om_eps)
        u1 = iv.sqrt(iv.mpf(1) - eps_iv * y1_iv)
        u2 = iv.sqrt(iv.mpf(1) - eps_iv * y2_iv)
        # (sqrt(1-eps) - 1) / eps = -1 / (1 + sqrt(1-eps))
        d_sq = -iv.mpf(1) / (iv.mpf(1) + sq_om)
        # (1/u_b - 1) / eps = y_b / (u_b * (1 + u_b))
        d_u1 = y1_iv / (u1 * (iv.mpf(1) + u1))
        d_u2 = y2_iv / (u2 * (iv.mpf(1) + u2))
        T0_iv = mu_iv[1] * sy1 + mu_iv[2] * sy2
        dT_iv = mu_iv[1] * sy1 * d_u1 + mu_iv[2] * sy2 * d_u2
        # vh0(eps) - vh0(0) = eps * kap * (mu0 * d_sq + T0 - (1-eps)*dT) -> check:
        # mu0*(sqrt(1-eps)-1) - (1-eps)*T + T0 = mu0*(sqrt(1-eps)-1) - (1-eps)*(T-T0) + eps*T0
        dvh0 = kap_iv * (mu_iv[0] * d_sq - om_eps * dT_iv + T0_iv)
        # vh1(eps) - vh1(0) = eps * kap * (mu1*sy1*d_u1 - y1*(mu0*sq_om + eps*T))
        T_iv = mu_iv[1] * sy1 / u1 + mu_iv[2] * sy2 / u2
        C_iv = mu_iv[0] * sq_om + eps_iv * T_iv
        dvh1 = kap_iv * (mu_iv[1] * sy1 * d_u1 - y1_iv * C_iv)
        dvh2 = kap_iv * (mu_iv[2] * sy2 * d_u2 - y2_iv * C_iv)
        # g_G(eps) = (1-eps)*L(vh(eps)) = L(vh(0)) + eps * ((1-eps)*L(dvh) - L(vh(0)))
        L_vh0 = G_iv[0] * kap_iv * (mu_iv[0] - T0_iv) - y1_iv * G_iv[1] * kap_iv * (mu_iv[1] * sy1 - mu_iv[0] * y1_iv) - y2_iv * G_iv[2] * kap_iv * (mu_iv[2] * sy2 - mu_iv[0] * y2_iv)
        L_dvh = G_iv[0] * dvh0 - y1_iv * G_iv[1] * dvh1 - y2_iv * G_iv[2] * dvh2
        return om_eps * L_dvh - L_vh0

    n_bins = 32
    max_abs_dg = mp.mpf(0)
    for k in range(n_bins):
        ya = mp.mpf(k) / n_bins
        yb = mp.mpf(k + 1) / n_bins
        dg = delta_g_G_iv(eps_box_iv, iv.mpf([ya, yb]))
        max_abs_dg = max(max_abs_dg, abs(dg.a), abs(dg.b))
    # Also try finer eps_cert2 if needed, check margin:
    margin_005 = min_lb_1d - eps_cert * max_abs_dg
    eps_cert_used = eps_cert
    if margin_005 <= 0:
        eps_cert_r = Fr(1, 1000)
        eps_cert_used = _fr_iv(eps_cert_r).b
        eps_box_iv = iv.mpf([mp.mpf(0), eps_cert_used])
        max_abs_dg = mp.mpf(0)
        for k in range(n_bins):
            ya = mp.mpf(k) / n_bins
            yb = mp.mpf(k + 1) / n_bins
            dg = delta_g_G_iv(eps_box_iv, iv.mpf([ya, yb]))
            max_abs_dg = max(max_abs_dg, abs(dg.a), abs(dg.b))
    min_g_lb = min_lb_1d - eps_cert_used * max_abs_dg
    assert min_g_lb > 0
    print(f"  Tabular ref at y=7033/10000: Lambda_tab in [{mp.nstr(ltab_pt.a, 8)}, {mp.nstr(ltab_pt.b, 8)}] < 0")
    print(f"  2D cancellation-free B&B certified whole chart [0, {mp.nstr(eps_cert_used, 4)}]x[0, 1]: "
          f"sup|delta_g_G| <= {mp.nstr(max_abs_dg, 8)}, inf g_G >= {mp.nstr(min_g_lb, 10)} > 0 [CERTIFIED]")


# ---------------------------------------------------------------------------
# S3: Theorem 26.2 -- Arbitrary (K,d) Binary Collapse Cones & Poisson Scaling
# ---------------------------------------------------------------------------
def _log_binom_pmf(G, m, p):
    if p <= 0.0:
        return 1.0 if m == 0 else 0.0
    if p >= 1.0:
        return 1.0 if m == G else 0.0
    lp = math.lgamma(G + 1) - math.lgamma(m + 1) - math.lgamma(G - m + 1) + m * math.log(p) + (G - m) * math.log(1.0 - p)
    return math.exp(lp)


def E_sqrt_bin(G, p):
    """Exact E[sqrt((M/G)*(1-M/G))] for M ~ Bin(G, p)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    # Sum around mean for large G so even G=512 is exact and super fast
    mean = G * p
    sd = math.sqrt(G * p * (1.0 - p))
    lo = max(1, int(math.floor(mean - 14.0 * sd - 20)))
    hi = min(G - 1, int(math.ceil(mean + 14.0 * sd + 20)))
    s = 0.0
    for m in range(lo, hi + 1):
        s += _log_binom_pmf(G, m, p) * math.sqrt((m / G) * (1.0 - m / G))
    return s


def E_sqrt_pois(lam):
    """Exact E[sqrt(N)] for N ~ Pois(lam) using lgamma for large lam."""
    if lam <= 0.0:
        return 0.0
    sd = math.sqrt(lam)
    lo = max(1, int(math.floor(lam - 14.0 * sd - 20)))
    hi = int(math.ceil(lam + 14.0 * sd + 20))
    s = 0.0
    for k in range(lo, hi + 1):
        lp = -lam + k * math.log(lam) - math.lgamma(k + 1)
        s += math.exp(lp) * math.sqrt(k)
    return s


def run_s3():
    banner("S3: Theorem 26.2 (Arbitrary (K,d) Binary Cones & Exact Poisson 1/G Scaling)")

    # 3a. Exact conservative potential E[g^(S)] == grad tilde_J_{G,delta}^(S) for K=5, d=2, G=6, delta=0.05
    rng = np.random.default_rng(2602)
    K_p, d_p, G_p, delta_p = 5, 2, 6, 0.05
    Phi_p = rng.normal(size=(K_p, d_p))
    b_p = rng.normal(size=K_p)
    mu_p = rng.dirichlet(np.ones(K_p))
    th_p = rng.normal(size=d_p)

    def tilde_J_S(thv):
        # Antiderivative via numerical quadrature of E[sqrt(phat*(1-phat)) / (sqrt(...) + delta)] / sqrt(p(1-p))?
        # Wait: exact d/dz tilde_j(z) = sum_{m=1}^{G-1} Bin(G,p;m) * sqrt(m(G-m))/G / (sqrt(m(G-m))/G + delta) * sqrt(m(G-m))/G?
        # Wait: for general delta, w = 1/(s+delta), g_q = s/(s+delta) * sqrt(s^2)? Careful:
        # Let's check exact formula: M_q = p_hat(1-p_hat) * [phi_q], so g_q = (p_hat(1-p_hat))/(s_q + delta) * phi_q!
        # Since p_q'(z) = p_q(1-p_q), d/dz [int_0^{p_q(z)} (E_{Bin(G,u)}[u_hat(1-u_hat)/(sqrt(u_hat(1-u_hat))+delta)] / (u(1-u))) du] = E[...]!
        # Let's verify exact finite-G potential at delta=0 (or numerical quadrature at delta>0):
        # For clean check, use delta=0.05 with Gauss-Legendre 64-pt quadrature on [0.5, p_q]
        total = 0.0
        nodes, weights = np.polynomial.legendre.leggauss(48)
        for q in range(K_p):
            z = float(Phi_p[q] @ thv + b_p[q])
            pq = 1.0 / (1.0 + math.exp(-z))
            a, b_lim = 0.5, pq
            mid, half = 0.5 * (a + b_lim), 0.5 * (b_lim - a)
            integral = 0.0
            for x_n, w_n in zip(nodes, weights):
                u = mid + half * float(x_n)
                es = 0.0
                for m in range(1, G_p):
                    s_m = math.sqrt((m / G_p) * (1.0 - m / G_p))
                    es += _log_binom_pmf(G_p, m, u) * ((s_m * s_m) / (s_m + delta_p))
                integral += float(w_n) * es / (u * (1.0 - u))
            total += mu_p[q] * half * integral
        return total

    # Exact E[g^(S)] directly from discrete sum
    Eg_exact = np.zeros(d_p)
    for q in range(K_p):
        z = float(Phi_p[q] @ th_p + b_p[q])
        pq = 1.0 / (1.0 + math.exp(-z))
        es = 0.0
        for m in range(1, G_p):
            s_m = math.sqrt((m / G_p) * (1.0 - m / G_p))
            es += _log_binom_pmf(G_p, m, pq) * ((s_m * s_m) / (s_m + delta_p))
        Eg_exact += mu_p[q] * es * Phi_p[q]

    # Central finite diff of tilde_J_S
    h_fd = 1e-6
    grad_pot = np.zeros(d_p)
    for j in range(d_p):
        e = np.zeros(d_p); e[j] = h_fd
        grad_pot[j] = (tilde_J_S(th_p + e) - tilde_J_S(th_p - e)) / (2.0 * h_fd)
    pot_err = float(np.linalg.norm(Eg_exact - grad_pot))
    assert pot_err < 1e-9
    print(f"  Conservative potential grad tilde_J_S == E[g^(S)] (K=5,d=2,G=6,delta=0.05): err={pot_err:.3e} [PASS]")

    # 3b. d=2, K=4 non-orthogonal antipodal collapse inside superlevel set U_col
    # Psi = [[1.0, 0.3], [0.4, 1.0]] (invertible, non-orthogonal!), G_psi = Psi Psi^T > 0
    Psi = np.array([[1.0, 0.3], [0.4, 1.0]])
    b_vals = np.array([4.0, 5.0])
    # Pair 1: mu1+ = 0.45, mu1- = 0.05 => rho1 = 1/9 = 0.1111 in (e^-4=0.0183, e^-2=0.1353)
    # Pair 2: mu2+ = 0.48, mu2- = 0.02 => rho2 = 1/24 = 0.0417 in (e^-5=0.0067, e^-2.5=0.0821)
    mu_pair = [(0.45, 0.05), (0.48, 0.02)]

    # Solve exact true optimum theta*_J via z*_j where e^{-b_j/2}? No, for J: p_+(1-p_+) mu_+ = p_-(1-p_-) mu_-
    # From Thm 21.2(b): sig(z)/sig(b-z) = mu_-/mu_+ => cosh((b-z)/2)/cosh(z/2) = sqrt(mu_-/mu_+)!
    # Wait: let's solve z*_J by bisection on mu_+ * p_+(1-p_+) - mu_- * p_-(1-p_-) = 0
    z_star_J = []
    for j in range(2):
        mp_j, mm_j = mu_pair[j]
        bj = b_vals[j]
        lo, hi = 0.0, 12.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            p1 = 1.0 / (1.0 + math.exp(-mid))
            p2 = 1.0 / (1.0 + math.exp(-(bj - mid)))
            if mp_j * p1 * (1 - p1) > mm_j * p2 * (1 - p2):
                lo = mid
            else:
                hi = mid
        z_star_J.append(0.5 * (lo + hi))
    z_star_J = np.array(z_star_J)
    th_star_J = np.linalg.solve(Psi, z_star_J)

    def eval_J_tilde(thv):
        z = Psi @ thv
        J_v = 0.0
        tJ_v = 0.0
        for j in range(2):
            mp_j, mm_j = mu_pair[j]
            bj = b_vals[j]
            p1 = 1.0 / (1.0 + math.exp(-float(z[j])))
            p2 = 1.0 / (1.0 + math.exp(-(bj - float(z[j]))))
            J_v += mp_j * p1 + mm_j * p2
            tJ_v += mp_j * 2.0 * math.asin(math.sqrt(p1)) + mm_j * 2.0 * math.asin(math.sqrt(p2))
        return J_v, tJ_v

    J_star_val, tJ_init = eval_J_tilde(th_star_J)
    # Check superlevel threshold U_col: tilde_J(theta) > max_j (mu_{j,-}*pi + sum_{k!=j} sup tilde_J_k)
    sup_pair = [(mu_pair[k][0] + mu_pair[k][1]) * math.pi for k in range(2)]  # conservative upper bound <= (mu++mu-)*pi
    thresh_col = max(mu_pair[0][1] * math.pi + sup_pair[1], mu_pair[1][1] * math.pi + sup_pair[0])
    # Wait: tighter sup tilde_J_k is computed by 1D scan for exact threshold:
    sup_k = []
    for k in range(2):
        zs = np.linspace(-15, 15, 3001)
        mp_k, mm_k, bk = mu_pair[k][0], mu_pair[k][1], b_vals[k]
        sup_k.append(max(mp_k * 2 * math.asin(math.sqrt(1 / (1 + math.exp(-zz)))) + mm_k * 2 * math.asin(math.sqrt(1 / (1 + math.exp(-(bk - zz))))) for zz in zs))
    thresh_col = max(mu_pair[0][1] * math.pi + sup_k[1], mu_pair[1][1] * math.pi + sup_k[0])
    assert tJ_init > thresh_col

    # Integrate population GRPO ODE from theta*_J
    th_ode = th_star_J.copy()
    kap = 7.0 / 8.0
    dt = 0.1
    for _ in range(30000):  # t = 3000
        def rhs_col(thv):
            z = Psi @ thv
            g = np.zeros(2)
            for j in range(2):
                mp_j, mm_j = mu_pair[j]
                bj = b_vals[j]
                p1 = 1.0 / (1.0 + math.exp(-float(z[j])))
                p2 = 1.0 / (1.0 + math.exp(-(bj - float(z[j]))))
                s1 = math.sqrt(p1 * (1 - p1))
                s2 = math.sqrt(p2 * (1 - p2))
                g += (mp_j * s1 - mm_j * s2) * Psi[j]
            return kap * g
        k1 = rhs_col(th_ode)
        k2 = rhs_col(th_ode + 0.5 * dt * k1)
        k3 = rhs_col(th_ode + 0.5 * dt * k2)
        k4 = rhs_col(th_ode + dt * k3)
        th_ode += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    z_end = Psi @ th_ode
    J_end, tJ_end = eval_J_tilde(th_ode)
    p_min_end = [1.0 / (1.0 + math.exp(-(b_vals[j] - float(z_end[j])))) for j in range(2)]
    assert tJ_end > tJ_init and J_end < J_star_val and max(p_min_end) < 0.01
    print(f"  2D non-orthogonal collapse inside U_col (thresh={thresh_col:.4f} < tildeJ(0)={tJ_init:.4f}):")
    print(f"    th*_J={np.round(th_star_J, 4)}, J*={J_star_val:.6f} -> at t=3000: J={J_end:.6f}, p_min=({p_min_end[0]:.5f}, {p_min_end[1]:.5f}) [PASS]")

    # 3c. Exact Poisson 1/G scaling check on Pair 1 (b=4, rho=1/9, continuing r28 Case A) and (b=2, rho=0.25)
    for b_t, rho_t, g_list in [
        (2.0, 0.25, [16, 32, 64, 128, 256, 512, 1024]),
        (4.0, 1.0 / 9.0, [16, 64, 256, 1024, 4096]),
    ]:
        lo_l, hi_l = 0.01, 5.0
        for _ in range(70):
            mid = 0.5 * (lo_l + hi_l)
            R_m = E_sqrt_pois(mid) / E_sqrt_pois(math.exp(b_t) * mid)
            if R_m < rho_t:
                lo_l = mid
            else:
                hi_l = mid
        lam_star = 0.5 * (lo_l + hi_l)
        pred_G_pmin = math.exp(b_t) * lam_star
        print(f"  Poisson 1/G scaling (b={b_t}, rho={rho_t:.4f}): Poisson root lam*={lam_star:.6f}, e^b*lam*={pred_G_pmin:.6f}")
        for G_sw in g_list:
            lo_z, hi_z = 1.0, 12.0
            for _ in range(70):
                mid = 0.5 * (lo_z + hi_z)
                p1 = 1.0 / (1.0 + math.exp(-mid))
                p2 = 1.0 / (1.0 + math.exp(-(b_t - mid)))
                if E_sqrt_bin(G_sw, p1) / E_sqrt_bin(G_sw, p2) > rho_t:
                    lo_z = mid
                else:
                    hi_z = mid
            z_G = 0.5 * (lo_z + hi_z)
            p_min_G = 1.0 / (1.0 + math.exp(-(b_t - z_G)))
            eps1_G = 1.0 / (1.0 + math.exp(z_G))
            print(f"    G={G_sw:4d}: z*_S={z_G:.5f}, G*eps_+={G_sw * eps1_G:.5f}, p_-(z*_S)={p_min_G:.6f}, G*p_-={G_sw * p_min_G:.6f}")
        if b_t == 2.0:
            assert abs(1024 * p_min_G - pred_G_pmin) / pred_G_pmin < 0.02
        else:
            assert abs(4096 * p_min_G - pred_G_pmin) / pred_G_pmin < 0.10


# ---------------------------------------------------------------------------
# S4: Theorem 26.3 -- Distinct-Policy Bias-Heterogeneous Contextual Linear Softmax
# ---------------------------------------------------------------------------
def run_s4():
    banner("S4: Theorem 26.3 (Distinct-Policy Bias-Heterogeneous Whole-Chart Basin)")

    # Model: f_theta(q,a) = <theta, phi0(a)> + b_{q,a}, b_{q,0}=0, |b_{q,b}| <= Delta_b
    # Reference policy: bar_pi = softmax(Phi0 theta), bar_eps = 1 - bar_pi[0], bar_y = bar_pi[1:] / bar_eps
    K = 3
    Phi0 = np.eye(3)  # G_0 = I_3 -> alpha=1, E=0 (also test general E != 0)
    mu = np.array([0.5, 0.3, 0.2])
    b_mat = np.array([
        [0.0, 0.04, -0.03],
        [0.0, -0.04, 0.03],
        [0.0, 0.02, -0.04],
    ])
    Delta_b = float(np.max(np.abs(b_mat)))
    kap = 7.0 / 8.0

    # Check exact conservativeness for pure one-hot (tilde_J = sum mu_q * 2*arcsin(sqrt(pi_q(q))))
    # vs strict non-conservativeness under small 3-level reward perturbation r_q = e_q + eta_r * delta_r_q!
    def F_ctx_vec(thv, r_pert=None):
        v = np.zeros(3)
        for q in range(K):
            lg = Phi0 @ thv + b_mat[q]
            ex = np.exp(lg - lg.max())
            pq = ex / ex.sum()
            rq = np.zeros(3); rq[q] = 1.0
            if r_pert is not None:
                rq = rq + r_pert[q]
            rb = float(pq @ rq)
            rt = rq - rb
            sig_q = math.sqrt(float(pq @ (rt ** 2)))
            S_q = Phi0 - (pq @ Phi0)[None, :]
            gJq = (pq * rt) @ S_q
            v += kap * mu[q] * (gJq / sig_q)
        return v

    h_d = 1e-6
    DF_oh = np.zeros((3, 3))
    th0 = np.zeros(3)
    for j in range(3):
        e = np.zeros(3); e[j] = h_d
        DF_oh[:, j] = (F_ctx_vec(th0 + e) - F_ctx_vec(th0 - e)) / (2.0 * h_d)
    noncons_oh = float(np.linalg.norm(DF_oh - DF_oh.T, "fro"))
    assert noncons_oh < 1e-9

    # 3-level reward perturbation (preserving same Delta_{q,b} sign and worst action e_0)
    r_pert = np.array([
        [0.0, 0.04, -0.04],
        [0.0, 0.0, 0.05],
        [-0.04, 0.04, 0.0],
    ])
    DF_ml = np.zeros((3, 3))
    th_test = np.array([0.2, -0.1, 0.15])
    for j in range(3):
        e = np.zeros(3); e[j] = h_d
        DF_ml[:, j] = (F_ctx_vec(th_test + e, r_pert) - F_ctx_vec(th_test - e, r_pert)) / (2.0 * h_d)
    noncons_ml = float(np.linalg.norm(DF_ml - DF_ml.T, "fro"))
    assert noncons_ml > 1e-3
    print(f"  Distinct-policy bias-hetero K=3 (Delta_b={Delta_b:.2f}):")
    print(f"    One-hot exact conservativeness ||DF(0)-DF(0)^T||_F = {noncons_oh:.3e} == 0 [PASS]")
    print(f"    3-level perturbation non-conservativeness ||DF-DF^T||_F = {noncons_ml:.6f} > 0 [PASS]")

    # Verify uniform bias perturbation bound on 10,000 random (bar_eps, bar_y) points
    # Exact analytical bound:
    # Let eta_b = e^{Delta_b} - 1, kappa_b = e^{2*Delta_b} - 1 (or let's test tight factor!).
    # Wait: let's compute the exact empirical max of |g_ctx - g_G0| / (kap * (1 + S2) * sqrt(1 - bar_eps))
    # and check our clean analytical bound!
    # Analytical bound derivation:
    # Since pi_q(a) / bar_pi(a) in [e^{-2 Delta_b}, e^{2 Delta_b}]? Wait:
    # Actually: Z_q = sum_c bar_pi(c) e^{b_{q,c}} in [e^{-Delta_b}, e^{Delta_b}] (in fact [1 - bar_eps + bar_eps*e^{-Delta_b}, 1 - bar_eps + bar_eps*e^{Delta_b}]).
    # Even tighter: for b >= 1, pi_q(b) = bar_pi(b) * e^{b_{q,b}} / Z_q, and 1 - pi_q(0) = bar_eps * (sum_b bar_y_b e^{b_{q,b}}) / Z_q!
    # Wait: let's check both (v_hat_ctx - v_hat_tab) analytically AND numerically in 10,000 trials!
    rng = np.random.default_rng(2603)
    eta_b = math.exp(Delta_b) - 1.0
    # Bound: |e^{b_{q,b}} / Z_q - 1| <= e^{2 Delta_b} - 1? Better:
    # Z_q in [e^{-Delta_b}, e^{Delta_b}], numerator e^{b_{q,b}} in [e^{-Delta_b}, e^{Delta_b}] -> ratio in [e^{-2 Delta_b}, e^{2 Delta_b}]!
    # And for sigma_q: sigma_q / bar_sigma_q in [e^{-Delta_b}, e^{Delta_b}]? Let's check!
    # Wait: pi_q(b)*(1-pi_q(b)) vs bar_pi(b)*(1-bar_pi(b)):
    # Since pi_q(b) in [e^{-2 Delta_b} bar_pi(b), e^{2 Delta_b} bar_pi(b)] AND 1-pi_q(b) in [e^{-2 Delta_b}(1-bar_pi(b)), e^{2 Delta_b}(1-bar_pi(b))],
    # sqrt(pi_q(b)(1-pi_q(b))) / sqrt(bar_pi(b)(1-bar_pi(b))) in [e^{-2 Delta_b}, e^{2 Delta_b}]!
    # Even simpler: check the ratio |g_ctx - g_tab| / (kap * (1 + S2) * (e^{2*Delta_b} - 1)) in 10,000 trials!
    # Closed-form analytically proved C_bias(mu, Delta_b) bound
    G0 = Phi0 @ Phi0.T
    G0_norm = float(np.linalg.norm(G0, 2))
    eta_b = math.exp(Delta_b) - 1.0
    kap_2b = math.exp(2.0 * Delta_b) - 1.0
    C_bias = (
        eta_b * (mu[0] + math.sqrt(2.0 * (K - 1) / K) * float(np.linalg.norm(mu[1:])))
        + math.exp(Delta_b) * kap_2b * (mu[0] + float(np.linalg.norm(mu[1:])))
    )
    # Verify across 10,000 random points that |g_ctx - g_G0|/(1+S2) <= ||G0||_2 * sqrt(1-bar_eps) * C_bias
    max_ratio_vs_Cbias = 0.0
    for _ in range(10000):
        bar_eps = float(rng.uniform(1e-6, 0.6))
        bar_y = rng.dirichlet(np.ones(2))
        bar_pi = np.concatenate([[1.0 - bar_eps], bar_eps * bar_y])
        th = np.log(bar_pi)
        F_c = F_ctx_vec(th)
        v_hat_c = F_c / (kap * math.sqrt(bar_eps))
        u_by = np.concatenate([[1.0], -bar_y])
        g_ctx_val = (1.0 - bar_eps) * float(u_by @ G0 @ v_hat_c)
        g_tab_val = g_tab_star(bar_y, bar_eps, mu)
        S2 = float(np.sum(bar_y ** 2))
        lhs_b = abs(g_ctx_val - g_tab_val) / (1.0 + S2)
        rhs_b = G0_norm * math.sqrt(1.0 - bar_eps) * C_bias
        max_ratio_vs_Cbias = max(max_ratio_vs_Cbias, lhs_b / rhs_b)
    assert max_ratio_vs_Cbias <= 1.0
    print(f"  10,000 trials analytical C_bias={C_bias:.6f}: max lhs/rhs = {max_ratio_vs_Cbias:.6f} <= 1.0 [PASS]")

    ML_a = math.sqrt(1.05) * float(np.linalg.norm(mu[1:]))
    eps_crit_ctx = (mu[0] - ML_a - G0_norm * C_bias) / (mu[0] - 0.5 * ML_a)
    assert eps_crit_ctx > 0.02
    eps0 = 0.98 * eps_crit_ctx
    bar_pi0 = np.array([1.0 - eps0, eps0 * 0.8, eps0 * 0.2])

    for label, rp in [("one-hot", None), ("3-level non-cons", r_pert)]:
        th_ctx = np.log(bar_pi0)
        dt_ctx = 0.05
        t_ctx = 0.0
        bar_eps_hist = []
        for step in range(40000):  # t=2000
            k1 = F_ctx_vec(th_ctx, rp)
            k2 = F_ctx_vec(th_ctx + 0.5 * dt_ctx * k1, rp)
            k3 = F_ctx_vec(th_ctx + 0.5 * dt_ctx * k2, rp)
            k4 = F_ctx_vec(th_ctx + dt_ctx * k3, rp)
            th_ctx += (dt_ctx / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t_ctx += dt_ctx
            if step % 400 == 0:
                ex = np.exp(th_ctx - np.max(th_ctx))
                bp = ex / ex.sum()
                bar_eps_hist.append(1.0 - float(bp[0]))
        assert all(bar_eps_hist[i + 1] <= bar_eps_hist[i] + 1e-15 for i in range(len(bar_eps_hist) - 1))
        ex = np.exp(th_ctx - np.max(th_ctx))
        bp_end = ex / ex.sum()
        eps_bar_end = 1.0 - float(bp_end[0])
        pi_q_end = []
        for q in range(K):
            lg = th_ctx + b_mat[q]
            exq = np.exp(lg - lg.max())
            pi_q_end.append(exq / exq.sum())
        assert all(float(pq[0]) > 0.9999 for pq in pi_q_end)
        print(f"  [{label}] Whole-chart basin eps_crit={eps_crit_ctx:.6f}; from 0.98*eps_crit -> t={t_ctx:.0f}: "
              f"bar_eps={eps_bar_end:.3e}, t^2*bar_eps={t_ctx**2 * eps_bar_end:.3f}, "
              f"min pi_q(0)={min(float(pq[0]) for pq in pi_q_end):.8f} [PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    run_s4()
    print("\nALL R33 CHECKS PASSED (exit 0).")
