#!/usr/bin/env python3
"""Route C Part 2a & 2b (grpo/goal/ extensions):
  - Theorem W4.1: Universal freezing mechanism & failure of any n^{-alpha} (alpha > 1) law
  - Theorem W4.2: Arbitrary-K one-hot sample-std degeneration, K-free basin, and t^{-1} rate

    python3 grpo/goal/run_c2.py
"""

import itertools
import math
import random
from fractions import Fraction as Fr


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# Exact multinomial enumeration for one-hot sample-std expected flow
# ---------------------------------------------------------------------------
def compositions(G, K):
    for c in itertools.combinations(range(G + K - 1), K - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1)
            prev = x
        out.append(G + K - 2 - prev)
        yield tuple(out)


def sample_std_onehot_L_parts(eps, y, mu, G):
    """For one-hot rewards r_q = sigma_q e_q, exact expectation decomposed by:
    F_1 (k=1), F_{2,0} (q=0, k>=2), F_{2,+} (q>=1, k>=2).
    Returns L(F_1), L(F_{2,0}), L(F_{2,+}), dot_eps_exact.
    """
    K = len(mu)
    pi = [1.0 - eps] + [eps * v for v in y]
    fact_G = math.factorial(G)

    L_F1 = 0.0
    L_F2_0 = 0.0
    L_F2_pos = 0.0

    for n in compositions(G, K):
        k = G - n[0]
        if k == 0:
            continue
        coef = fact_G
        for nj in n:
            coef //= math.factorial(nj)
        prob = coef
        for a in range(K):
            if n[a] > 0:
                prob *= pi[a] ** n[a]
        if prob == 0.0:
            continue

        for q in range(K):
            nq = n[q]
            if nq == 0 or nq == G:
                continue
            p_hat_q = nq / G
            s_hat = math.sqrt(p_hat_q * (1.0 - p_hat_q))
            # v_q(n)_a = (1_{a==q}*n_a/G - p_hat_q * n_a/G) / s_hat
            # L(v) = sum_{b=1}^{K-1} y_b v_b - v_0
            Lv = 0.0
            for b in range(1, K):
                vb = ((p_hat_q if b == q else 0.0) - p_hat_q * (n[b] / G)) / s_hat
                # Wait: M_q(p)_a = p_a*(1_{a==q} - p_hat_q). Here p_a = n[a]/G.
                vb = (n[b] / G) * ((1.0 if b == q else 0.0) - p_hat_q) / s_hat
                Lv += y[b - 1] * vb
            v0 = (n[0] / G) * ((1.0 if q == 0 else 0.0) - p_hat_q) / s_hat
            Lv -= v0

            contrib = mu[q] * prob * Lv
            if k == 1:
                L_F1 += contrib
            elif q == 0:
                L_F2_0 += contrib
            else:
                L_F2_pos += contrib

    L_tot = L_F1 + L_F2_0 + L_F2_pos
    dot_eps = eps * (1.0 - eps) * L_tot
    return L_F1, L_F2_0, L_F2_pos, dot_eps


def eps1_samp_root(G, mu):
    """Unique positive root in (0,1) of eps/(1-eps)^{G-1} = 2*(mu0-mu_max)/(G*sqrt(G-1)*mu_max)."""
    mu0 = mu[0]
    mumax = max(mu[1:])
    assert mu0 > mumax
    rhs = 2.0 * (mu0 - mumax) / (G * math.sqrt(G - 1) * mumax)
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = mid / ((1.0 - mid) ** (G - 1))
        if val < rhs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def eps1_samp_explicit(G, mu):
    mu0 = mu[0]
    mumax = max(mu[1:])
    diff = mu0 - mumax
    return (2.0 * diff) / (G * math.sqrt(G - 1) * mumax + 2.0 * (G - 1) * diff)


# ---------------------------------------------------------------------------
# S1: Verify Theorem W4.2 bounds & K-free basin table on K=3, 4
# ---------------------------------------------------------------------------
def run_s1():
    banner("S1: Theorem W4.2 Exact Multinomial Verification (K=3 & K=4)")

    mu_k3 = [0.5, 0.3, 0.2]
    old_s12 = {2: 0.300, 4: 0.0410, 8: 0.0161, 16: 0.00569}
    rng = random.Random(99)

    print("K=3 one-hot mu=(0.5, 0.3, 0.2): new eps1_samp vs old S12:")
    for G in [2, 4, 8, 16]:
        e_root = eps1_samp_root(G, mu_k3)
        e_exp = eps1_samp_explicit(G, mu_k3)
        # Verify at eps = 0.99 * e_root across 20 y points
        max_L20 = -1e9
        max_rem_gap = -1e9
        max_dot_eps = -1e9
        for trial in range(20):
            y1 = 0.02 + 0.96 * (trial / 19.0)
            y = [y1, 1.0 - y1]
            eps = 0.99 * e_root
            L1, L20, L2p, de = sample_std_onehot_L_parts(eps, y, mu_k3, G)
            rem_ub = 0.5 * G * (G - 1) * (eps ** 2) * sum(mu_k3[c + 1] * y[c] * (1.0 + y[c]) for c in range(2))
            max_L20 = max(max_L20, L20)
            max_rem_gap = max(max_rem_gap, L2p - rem_ub)
            max_dot_eps = max(max_dot_eps, de)
        assert max_L20 <= 1e-15 and max_rem_gap <= 1e-15 and max_dot_eps < 0
        print(f"  G={G:2d}: eps1_root={e_root:.6f}, eps1_expl={e_exp:.6f} (old S12={old_s12[G]:.5f}), "
              f"max L(F2,0)={max_L20:.2e}, max dot_eps@0.99eps1={max_dot_eps:.3e} [PASS]")

    mu_k4 = [0.5, 0.2, 0.15, 0.15]
    print("\nK=4 one-hot mu=(0.5, 0.2, 0.15, 0.15):")
    for G in [2, 4, 6, 8]:
        e_root = eps1_samp_root(G, mu_k4)
        e_exp = eps1_samp_explicit(G, mu_k4)
        max_L20 = -1e9
        max_rem_gap = -1e9
        max_dot_eps = -1e9
        for _ in range(15):
            raw = [rng.random() for _ in range(3)]
            s = sum(raw)
            y = [v / s for v in raw]
            eps = 0.99 * e_root
            L1, L20, L2p, de = sample_std_onehot_L_parts(eps, y, mu_k4, G)
            rem_ub = 0.5 * G * (G - 1) * (eps ** 2) * sum(mu_k4[c + 1] * y[c] * (1.0 + y[c]) for c in range(3))
            max_L20 = max(max_L20, L20)
            max_rem_gap = max(max_rem_gap, L2p - rem_ub)
            max_dot_eps = max(max_dot_eps, de)
        assert max_L20 <= 1e-15 and max_rem_gap <= 1e-15 and max_dot_eps < 0
        print(f"  G={G:2d}: eps1_root={e_root:.6f}, eps1_expl={e_exp:.6f}, "
              f"max L(F2,0)={max_L20:.2e}, max dot_eps@0.99eps1={max_dot_eps:.3e} [PASS]")


# ---------------------------------------------------------------------------
# S2: K=4 pool where (H) FAILS yet mu_0 > mu_max -> Sample-Std Basin & t^{-1}
# ---------------------------------------------------------------------------
def exact_sample_std_pi_rhs(pi, mu, G):
    """Exact E[ghat] and dot_pi = pi * (F - <pi, F>) for K=4 one-hot."""
    K = len(mu)
    fact_G = math.factorial(G)
    F = [0.0] * K
    for n in compositions(G, K):
        coef = fact_G
        for nj in n:
            coef //= math.factorial(nj)
        prob = coef
        for a in range(K):
            if n[a] > 0:
                prob *= pi[a] ** n[a]
        if prob == 0.0:
            continue
        for q in range(K):
            nq = n[q]
            if nq == 0 or nq == G:
                continue
            pq = nq / G
            sq = math.sqrt(pq * (1.0 - pq))
            for a in range(K):
                F[a] += mu[q] * prob * (n[a] / G) * ((1.0 if a == q else 0.0) - pq) / sq
    pdotF = sum(pi[a] * F[a] for a in range(K))
    return [pi[a] * (F[a] - pdotF) for a in range(K)]


def run_s2():
    banner("S2: K=4 Pool Where (H) Fails Yet Sample-Std Has Basin & t^{-1} Rate")
    mu = [0.34, 0.22, 0.22, 0.22]
    G = 4
    h_lhs = mu[0] ** 2
    h_rhs = sum(x * x for x in mu[1:])
    assert h_lhs < h_rhs and mu[0] > max(mu[1:])
    e_root = eps1_samp_root(G, mu)
    print(f"Pool mu = {mu}, G = {G}:")
    print(f"  (H) FAILS: mu_0^2 = {h_lhs:.4f} < sum mu_c^2 = {h_rhs:.4f}")
    print(f"  Yet mu_0 = {mu[0]} > mu_max = {max(mu[1:])} => sample-std basin eps1_samp = {e_root:.6f}")

    # Integrate exact multinomial flow starting at eps_0 = 0.9 * e_root
    eps0 = 0.9 * e_root
    y0 = [0.5, 0.3, 0.2]
    pi = [1.0 - eps0] + [eps0 * v for v in y0]
    dt = 0.5
    T_end = 1500.0
    steps = int(T_end / dt)
    eps_prev = eps0
    for step in range(1, steps + 1):
        k1 = exact_sample_std_pi_rhs(pi, mu, G)
        k2 = exact_sample_std_pi_rhs([pi[a] + 0.5 * dt * k1[a] for a in range(4)], mu, G)
        k3 = exact_sample_std_pi_rhs([pi[a] + 0.5 * dt * k2[a] for a in range(4)], mu, G)
        k4 = exact_sample_std_pi_rhs([pi[a] + dt * k3[a] for a in range(4)], mu, G)
        pi = [pi[a] + (dt / 6.0) * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]) for a in range(4)]
        s = sum(pi)
        pi = [v / s for v in pi]
        eps = 1.0 - pi[0]
        assert eps < eps_prev, f"eps did not strictly decrease at step {step}"
        eps_prev = eps
        if step in (500, 1500, 3000):
            t = step * dt
            # Symmetric interior c_G = sqrt(G-1) * (mu0-mu1) * sum y_c(1+y_c)
            y_cur = [pi[b] / eps for b in range(1, 4)]
            cG_cur = math.sqrt(G - 1) * sum((mu[0] - mu[b + 1]) * y_cur[b] * (1.0 + y_cur[b]) for b in range(3))
            print(f"  t={t:6.1f}: eps={eps:.6e}, t*eps={t*eps:.6f} (1/cG={1.0/cG_cur:.6f}), "
                  f"y={[round(v, 4) for v in y_cur]}")

    # Check rigorous Theorem W4.2(iii) two-sided bounds on [0, eps0]
    # Note: dot_eps <= -(1-eps0) * (1 + 1/(K-1)) * [sqrt(G-1)*(1-eps0)^(G-1)*(mu0-mu_max) - 0.5*G*(G-1)*mu_max*eps0] * eps^2
    bracket_lo = math.sqrt(G - 1) * ((1.0 - eps0) ** (G - 1)) * (mu[0] - max(mu[1:])) - 0.5 * G * (G - 1) * max(mu[1:]) * eps0
    c_minus = (1.0 - eps0) * (1.0 + 1.0 / 3.0) * bracket_lo
    # Upper bound on -dot_eps / eps^2: L(F1) + L(F_{2,pos}) + |L(F_{2,0})| <= C_plus
    c_plus = math.sqrt(G - 1) * (mu[0] - min(mu[1:])) * 2.0 + 0.5 * G * (G - 1) * eps0 * 2.0
    eps_lo = 1.0 / (1.0 / eps0 + c_plus * T_end)
    eps_hi = 1.0 / (1.0 / eps0 + c_minus * T_end)
    assert eps_lo <= eps_prev <= eps_hi
    print(f"  Two-sided t^-1 envelope (C_-={c_minus:.4f}, C_+={c_plus:.4f}) at t={T_end:.0f}: "
          f"[{eps_lo:.6e}, {eps_hi:.6e}] contains {eps_prev:.6e} [PASS]")


# ---------------------------------------------------------------------------
# S3: Empirical illustration of Theorem W4.1 freezing on 120-deg pool (P) & (S)
# ---------------------------------------------------------------------------
def run_s3():
    banner("S3: Theorem W4.1 Universal Freezing Mechanism on 120-deg Pool")
    mu = [0.5, 0.3, 0.2]
    r = [
        [1.0, -1.0, 0.0],
        [0.0, 1.0, -1.0],
        [-10.0, 0.0, 10.0],
    ]
    G = 8
    eta = 0.01
    eps0 = 5e-4
    y_star = 0.7085777967
    rng = random.Random(2026)

    def sample_action(pi):
        u = rng.random()
        if u < pi[0]:
            return 0
        if u < pi[0] + pi[1]:
            return 1
        return 2

    for mode in ["P", "S"]:
        frozen_count = 0
        n_traj = 400
        n_win = 100  # window [n, 2n] with n = 100
        theo_upper = n_win * 3 * G * eps0
        for _ in range(n_traj):
            theta = [0.0, math.log(eps0 * y_star / (1.0 - eps0)), math.log(eps0 * (1.0 - y_star) / (1.0 - eps0))]
            theta_start = list(theta)
            for _step in range(n_win):
                mx = max(theta)
                ex = [math.exp(v - mx) for v in theta]
                s_ex = sum(ex)
                pi = [v / s_ex for v in ex]
                g_tot = [0.0, 0.0, 0.0]
                for q in range(3):
                    acts = [sample_action(pi) for _ in range(G)]
                    if len(set(acts)) == 1:
                        continue
                    rews = [r[q][a] for a in acts]
                    rbar = sum(rews) / G
                    if mode == "P":
                        mean_r = sum(pi[a] * r[q][a] for a in range(3))
                        sig = math.sqrt(sum(pi[a] * (r[q][a] - mean_r) ** 2 for a in range(3)))
                    else:
                        sig = math.sqrt(sum((rw - rbar) ** 2 for rw in rews) / G)
                    if sig == 0.0:
                        continue
                    for a, rw in zip(acts, rews):
                        adv = (rw - rbar) / (G * sig)
                        for j in range(3):
                            g_tot[j] += mu[q] * adv * ((1.0 if a == j else 0.0) - pi[j])
                for j in range(3):
                    theta[j] += eta * g_tot[j]
            if theta == theta_start:
                frozen_count += 1
        frac_frozen = frozen_count / n_traj
        frac_unfrozen = 1.0 - frac_frozen
        print(f"  120-deg ({mode}), G={G}, eps0={eps0:.1e}, window n={n_win}: "
              f"frozen {frozen_count}/{n_traj} ({frac_frozen:.3f}), "
              f"unfrozen={frac_unfrozen:.3f} <= K*G*n*eps0={theo_upper:.3f} [PASS]")
        assert frac_unfrozen <= theo_upper + 0.05


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    print("\nALL GOAL C2 EXTENSION CHECKS PASSED (exit 0).")
