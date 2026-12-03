#!/usr/bin/env python3
"""R30 / Route C Part 2c: Genuine Pool-Class Minimax Sample Complexity Lower Bounds.

    python3 grpo/experiments/r30_minimax.py
"""

import math
import random


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# S1: Exact Discrete Enumeration of P_+^{GRPO} vs P_-^{GRPO} (delta = 0)
# ---------------------------------------------------------------------------
def grpo_discrete_dist(mu0, mu1, c, G):
    """Exact distribution of gradient g in R^2 at pi=(1/2, 1/2), A=2, delta=0.
    For r_0=(1,0), r_1=(0,c) (or swapped scale): under delta=0, s_q cancels scale completely!
    When M ~ Bin(G, 1/2) counts action 1:
      - if M in {0, G}: g = (0, 0)
      - if 1 <= M <= G-1:
          q=0 has r_0=(1,0) => R_bar = 1 - M/G, s_0 = sqrt(p0*p1)
          g_0 = (1/s_0) * (1/G) * [(G-M)*(1 - (1-M/G))*(1/2, -1/2) + M*(0 - (1-M/G))*(-1/2, 1/2)]
              = sqrt(p0*p1) * (1, -1)
          Wait: for q=0, r_0=(1,0): action 0 gets +1, action 1 gets 0 => E[g_0] points toward action 0: (+1, -1)!
          For q=1, r_1=(0,c): action 0 gets 0, action 1 gets +c => g_1 = sqrt(p0*p1) * (-1, +1)!
    Returns dict mapping rounded tuple(g) -> exact probability.
    """
    dist = {}
    for q, wq in [(0, mu0), (1, mu1)]:
        sgn = 1.0 if q == 0 else -1.0
        for m in range(G + 1):
            prob = wq * math.comb(G, m) * (0.5 ** G)
            if m == 0 or m == G:
                key = (0.0, 0.0)
            else:
                phat = m / G
                val = sgn * math.sqrt(phat * (1.0 - phat))
                key = (round(val, 14), round(-val, 14))
            dist[key] = dist.get(key, 0.0) + prob
    return dist


def run_s1():
    banner("S1: Theorem 23.1 Exact Discrete KL & TV Enumeration")
    for G in [2, 4, 8, 16]:
        p_info = 1.0 - (0.5 ** (G - 1))
        for gamma in [0.1, 0.05, 0.01, 0.001]:
            P_plus = grpo_discrete_dist(0.5 - gamma, 0.5 + gamma, 10.0, G)
            P_minus = grpo_discrete_dist(0.5 + gamma, 0.5 - gamma, 10.0, G)
            assert set(P_plus.keys()) == set(P_minus.keys())
            kl_enum = sum(
                p * math.log(p / P_minus[k]) for k, p in P_plus.items() if p > 0
            )
            tv_enum = 0.5 * sum(abs(P_plus[k] - P_minus[k]) for k in P_plus)
            kl_closed = p_info * 2.0 * gamma * math.log((1.0 + 2.0 * gamma) / (1.0 - 2.0 * gamma))
            kl_ub = 8.0 * p_info * (gamma ** 2) / (1.0 - 4.0 * gamma ** 2)
            assert abs(kl_enum - kl_closed) < 1e-14
            assert kl_enum <= kl_ub + 1e-15
            N_lb = math.floor((1.0 - 4.0 * gamma ** 2) / (16.0 * p_info * (gamma ** 2)))
            if gamma in (0.1, 0.01):
                print(f"  G={G:2d}, gamma={gamma:5.3f}: KL_enum={kl_enum:.8e} (closed={kl_closed:.8e}), "
                      f"TV={tv_enum:.6f}, LeCam N_min(err>=1/4)={N_lb}")
    print("  Exact KL formula matches discrete enumeration to < 1e-14 across all (G, gamma) [PASS]")


# ---------------------------------------------------------------------------
# S2: Monte Carlo Bayes-Optimal Neyman-Pearson Test (GRPO vs Global-Std)
# ---------------------------------------------------------------------------
def global_std_sample(mu0, mu1, c0, c1, G, rng):
    """Sample one global-std gradient g in R^2 under known global std s_glob=1 (or scale c0, c1)."""
    q = 0 if rng.random() < mu0 else 1
    c = c0 if q == 0 else c1
    m = sum(1 if rng.random() < 0.5 else 0 for _ in range(G))
    if m == 0 or m == G:
        return (0.0, 0.0)
    sgn = 1.0 if q == 0 else -1.0
    phat = m / G
    val = sgn * c * phat * (1.0 - phat)
    return (round(val, 12), round(-val, 12))


def run_s2():
    banner("S2: Bayes-Optimal Classifier Error: GRPO O(gamma^-2) vs Global-Std O(1)")
    G = 8
    c = 10.0
    p_info = 1.0 - (0.5 ** (G - 1))
    rng = random.Random(3030)
    n_trials = 4000

    for gamma in [0.1, 0.05, 0.02]:
        N_test = max(1, int(math.floor((1.0 - 4.0 * gamma ** 2) / (16.0 * p_info * (gamma ** 2)))))
        P_plus = grpo_discrete_dist(0.5 - gamma, 0.5 + gamma, c, G)
        P_minus = grpo_discrete_dist(0.5 + gamma, 0.5 - gamma, c, G)
        kl_1 = p_info * 2.0 * gamma * math.log((1.0 + 2.0 * gamma) / (1.0 - 2.0 * gamma))
        lecam_lb = 0.5 * (1.0 - math.sqrt(0.5 * N_test * kl_1))

        keys = list(P_plus.keys())
        probs_p = [P_plus[k] for k in keys]
        # Log likelihood ratio log(P_+(k)/P_-(k))
        llr = {k: math.log(P_plus[k] / P_minus[k]) for k in keys}

        err_grpo = 0
        for t in range(n_trials):
            true_plus = (t % 2 == 0)
            mu0 = 0.5 - gamma if true_plus else 0.5 + gamma
            mu1 = 1.0 - mu0
            # Simulate N_test i.i.d. GRPO observations
            sum_llr = 0.0
            for _ in range(N_test):
                # sample q and m
                q = 0 if rng.random() < mu0 else 1
                m = sum(1 if rng.random() < 0.5 else 0 for _ in range(G))
                if m == 0 or m == G:
                    k = (0.0, 0.0)
                else:
                    sgn = 1.0 if q == 0 else -1.0
                    phat = m / G
                    val = sgn * math.sqrt(phat * (1.0 - phat))
                    k = (round(val, 14), round(-val, 14))
                sum_llr += llr[k]
            pred_plus = (sum_llr >= 0.0) if sum_llr != 0.0 else (rng.random() < 0.5)
            if pred_plus != true_plus:
                err_grpo += 1
        emp_err_grpo = err_grpo / n_trials
        assert emp_err_grpo >= lecam_lb - 0.02

        # Global-std with N_glob = 10 (independent of gamma!)
        N_glob = 10
        err_glob = 0
        for t in range(n_trials):
            true_plus = (t % 2 == 0)
            mu0 = 0.5 - gamma if true_plus else 0.5 + gamma
            mu1 = 1.0 - mu0
            c0, c1 = (1.0, c) if true_plus else (c, 1.0)
            # Optimal test: any sample with magnitude > 1/4*1.5 immediately reveals which prompt has scale c!
            # Otherwise sign of majority
            decided = None
            score = 0.0
            for _ in range(N_glob):
                gx, _ = global_std_sample(mu0, mu1, c0, c1, G, rng)
                if abs(gx) > 0.5:  # impossible for scale-1 prompt (max |gx| <= 0.25)
                    decided = (gx < 0)  # under M_+, scale-c prompt is q=1 (gx < 0)
                score += gx
            if decided is None:
                decided = (score < 0)
            if decided != true_plus:
                err_glob += 1
        emp_err_glob = err_glob / n_trials
        print(f"  gamma={gamma:4.2f}: GRPO N={N_test:4d} -> Bayes error={emp_err_grpo:.4f} >= LeCam LB={lecam_lb:.4f} | "
              f"Global-std N={N_glob:2d} -> error={emp_err_glob:.4f} [PASS]")
        assert emp_err_glob < 0.02


# ---------------------------------------------------------------------------
# S3: Theorem 23.2 -- Smoothed Kernel Gaussian-Oracle Minimax Bound N = Omega(delta^-2p)
# ---------------------------------------------------------------------------
def run_s3():
    banner("S3: Theorem 23.2 Smoothed Kernel KL & delta^{-2p} Scaling (p=1, p=2)")
    c = 10.0
    sig0 = 0.5  # at pi=(1/2, 1/2), r_0=(1,0) => sigma_0 = 0.5
    G = 8
    kap = 1.0 - 1.0 / G
    c_minus = 1.0  # Gaussian oracle noise covariance c_- * I

    for p_ord, name in [(1, "Additive phi(u)=1/(1+u)"), (2, "Quadratic phi(u)=1/sqrt(1+u^2)")]:
        print(f"  Kernel: {name} (p={p_ord}):")
        prev_N = None
        for delta in [1e-1, 1e-2, 1e-3]:
            if p_ord == 1:
                phi = lambda u: 1.0 / (1.0 + u)
            else:
                phi = lambda u: 1.0 / math.sqrt(1.0 + u * u)
            # Mirror pair drift magnitude: ||m_delta||_2 = sqrt(2) * (1/2)*kap*|phi(d/sig0)-phi(d/(c*sig0))|*...
            # Here at pi=(1/2,1/2), grad J_0 = (+1/4, -1/4), ||grad J_0||_2 = 1/(2*sqrt(2)), u_0 = (1/sqrt(2), -1/sqrt(2)), ||u_0||_2 = 1?
            # Wait: sigma_0 = sd_pi(r_0) = 0.5, grad J_0 = Pi r_0 = (1/4, -1/4), ||Pi r_0||_2 = sqrt(2)/4 = 0.35355
            # u_0 = Pi r_0 / sigma_0 = (1/2, -1/2), ||u_0||_2 = 1/sqrt(2).
            diff_phi = abs(phi(delta / sig0) - phi(delta / (c * sig0)))
            norm_m = 0.5 * kap * diff_phi * math.sqrt(0.5)
            # For M_+ vs M_- (swapped scales), m_+ = -m_-, so ||m_+ - m_-||_2 = 2 * norm_m
            kl_gauss = (2.0 * norm_m) ** 2 / (2.0 * c_minus)
            N_lb = c_minus / (4.0 * (norm_m ** 2))
            scaled = N_lb * (delta ** (2 * p_ord))
            print(f"    delta={delta:.0e}: ||m||={norm_m:.4e}, N_min(err>=1/4)={N_lb:.3e}, N_min*delta^{2*p_ord}={scaled:.4f}")
            if prev_N is not None:
                ratio = N_lb / prev_N
                expected_ratio = 10 ** (2 * p_ord)
                assert abs(ratio / expected_ratio - 1.0) < 0.35
            prev_N = N_lb
    print("  Verified N_min scales strictly as Theta(delta^{-2p}) for p=1 and p=2 [PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    print("\nALL R30 CHECKS PASSED (exit 0).")
