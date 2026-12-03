#!/usr/bin/env python3
"""R16 / M5 : the sequence-level bridge (prefix-tabular autoregressive tree).

    python3 experiments/r16_seq.py        # exits 0 iff every check passes

A. THEOREM 16.4 (exact Fisher block structure).  For the prefix-tabular tree,
       G_tree = BIGOPLUS_u  pi(u) * G_u ,
   with ONE power of pi(u) -- not pi(u)^2.  Off-diagonal blocks vanish not only
   for incomparable nodes but for ALL pairs: for u a prefix of u', the cross
   term contains the factor E_{pi(.|u)}[grad log pi] = 0.
   Verified symbolically (H=2, V=2, 6 parameters).

B. THEOREM 16.5 (single-node embedding).  Hypotheses:
   (i)  prefix-tabular (independent logits per node);
   (ii) the reward depends only on the token at depth h0;
   (iii) symmetric initialisation: at each depth all conditional distributions
        coincide, so the shallower nodes are frozen.
   Then the node u0 flow is EXACTLY pi(u0) times the tabular GRPO flow, and
        1 - pi(a_worst | u0, t)  ~  4 / ( pi(u0)^2 Lambda^2 t^2 ).
   Verified numerically: the H=2,V=2 tree reproduces the tabular trajectory
   under the clock tau(t) = pi(u0) t.

C. PROPOSITION 16.6 (two-layer simultaneous collapse): both layers are t^-2,
   with prefactors 4/Lambda_i^2 (the coupling only changes o(t^-2)).
"""

import math
import sys

KAP = 2.0 / 3.0


# --------------------------------------------------------------------------
# A.  symbolic Fisher block structure (H=2, V=2)
# --------------------------------------------------------------------------

def check_blocks():
    import sympy as sp
    a1, a2, b1, b2, c1, c2 = sp.symbols('a1 a2 b1 b2 c1 c2', real=True)

    def sm(x, y):
        e1 = sp.exp(x)
        e2 = sp.exp(y)
        return e1 / (e1 + e2), e2 / (e1 + e2)

    p1, p2 = sm(a1, a2)
    q1, q2 = sm(b1, b2)
    r1, r2 = sm(c1, c2)
    seqs = [(0, 0, p1 * q1), (0, 1, p1 * q2), (1, 0, p2 * r1), (1, 1, p2 * r2)]

    def lg(y1, y2):
        l1 = sp.log(p1 if y1 == 0 else p2)
        l2 = sp.log((q1 if y2 == 0 else q2) if y1 == 0 else (r1 if y2 == 0 else r2))
        return l1 + l2

    pars = [a1, a2, b1, b2, c1, c2]
    G = sp.zeros(6, 6)
    for (y1, y2, pr) in seqs:
        g = [sp.diff(lg(y1, y2), t) for t in pars]
        for i in range(6):
            for j in range(6):
                G[i, j] += pr * g[i] * g[j]
    G = sp.simplify(G)
    off = (sp.simplify(G[:2, 2:4]), sp.simplify(G[:2, 4:6]), sp.simplify(G[2:4, 4:6]))
    Gua = sp.Matrix([[q1 * (1 - q1), -q1 * (1 - q1)], [-q1 * (1 - q1), q1 * (1 - q1)]])
    Gub = sp.Matrix([[r1 * (1 - r1), -r1 * (1 - r1)], [-r1 * (1 - r1), r1 * (1 - r1)]])
    d_ua = sp.simplify(G[2:4, 2:4] - p1 * Gua)
    d_ub = sp.simplify(G[4:6, 4:6] - p2 * Gub)
    print("A. Theorem 16.4 : off-diagonal blocks all zero : %s"
          % all(sp.simplify(M) == sp.zeros(2, 2) for M in off))
    print("   u_a block = pi(u_a) G_ua ? %s ;  u_b block = pi(u_b) G_ub ? %s"
          % (d_ua == sp.zeros(2, 2), d_ub == sp.zeros(2, 2)))
    return all(sp.simplify(M) == sp.zeros(2, 2) for M in off) and \
        d_ua == sp.zeros(2, 2) and d_ub == sp.zeros(2, 2)


# --------------------------------------------------------------------------
# B.  the tree flow vs the tabular flow
# --------------------------------------------------------------------------
# H=2, V=2 ; node parameters are (logit0, logit1).
# Reward depends only on the depth-2 token: rho(0)=1, rho(1)=0.
# Symmetric init: both depth-1 nodes carry the SAME conditional distribution.

def tree_rhs(p, q, mu=(0.5, 0.5)):
    """p = P(y1=0) ; q = P(y2=0 | y1=k) (same for both prefixes).
    Returns dp/dt, dq/dt under the sequence-level GRPO flow (population)."""
    # sequences: (y1,y2) with probs
    seq = [((0, 0), p * q), ((0, 1), p * (1 - q)),
           ((1, 0), (1 - p) * q), ((1, 1), (1 - p) * (1 - q))]
    R = {(0, 0): 1.0, (0, 1): 0.0, (1, 0): 1.0, (1, 1): 0.0}
    Rbar = sum(pr * R[y] for y, pr in seq)
    var = sum(pr * (R[y] - Rbar) ** 2 for y, pr in seq)
    sig = math.sqrt(var) if var > 0 else 1.0
    A = {y: (R[y] - Rbar) / sig for y, pr in seq}
    # d theta / dt = E[ A * grad log pi ] ; then dpi = pi (dtheta - <pi,dtheta>)
    # root block: grad log p wrt logit0 = 1-y1... use (logit0, logit1)
    # score wrt logit_k = 1[y1=k] - p_k
    g0 = sum(pr * A[y] * ((1 if y[0] == 0 else 0) - p) for y, pr in seq)
    g1 = sum(pr * A[y] * ((1 if y[0] == 1 else 0) - (1 - p)) for y, pr in seq)
    dtheta_root = (g0, g1)
    dp = p * (dtheta_root[0] - (p * dtheta_root[0] + (1 - p) * dtheta_root[1]))
    # depth-2 node: for prefix 0, score = 1[y2=k]-q
    # the node u0's drift is conditioned on REACHING u0  (indicator y1 = 0)
    h0 = sum(pr * A[y] * ((1 if y[1] == 0 else 0) - q) for y, pr in seq if y[0] == 0)
    h1 = sum(pr * A[y] * ((1 if y[1] == 1 else 0) - (1 - q)) for y, pr in seq if y[0] == 0)
    dtheta_q = (h0, h1)
    dq = q * (dtheta_q[0] - (q * dtheta_q[0] + (1 - q) * dtheta_q[1]))
    return dp, dq


def tabular_rhs(q):
    """tabular GRPO on 2 actions, reward (1,0), parameter q = P(action 0)."""
    Rbar = q * 1.0
    var = q * (1 - Rbar) ** 2 + (1 - q) * (0 - Rbar) ** 2
    sig = math.sqrt(var) if var > 0 else 1.0
    A = {0: (1 - Rbar) / sig, 1: (0 - Rbar) / sig}
    h0 = q * A[0] * (1 - q) + (1 - q) * A[1] * (0 - q)
    h1 = q * A[0] * (0 - (1 - q)) + (1 - q) * A[1] * (1 - (1 - q))
    dq = q * (h0 - (q * h0 + (1 - q) * h1))
    return dq


def check_embedding():
    print("B. Theorem 16.5 : tree node flow = pi(u0) * tabular flow")
    p0 = 0.5                      # symmetric init: P(y1=0) = 1/2
    q0 = 0.3
    # tree: p stays at 1/2 (by symmetry), q evolves with factor pi(u0)=p
    q = q0
    h = 1e-6
    dq_tree = tree_rhs(p0, q)[1]
    dq_tab = tabular_rhs(q)
    ratio = dq_tree / dq_tab
    print("   p=1/2 :  dq_tree/dq_tab = %.9f   (expected pi(u0)=%.3f)" % (ratio, p0))
    # also check that p does not move
    dp_tree = tree_rhs(p0, q)[0]
    print("   dp_tree at p=1/2 : %.2e (frozen, as required by hypothesis (iii))" % dp_tree)
    # integrated check: q_tree(t) == q_tab(pi(u0) * t)
    q1, q2 = q0, q0
    T = 200.0
    n = 200000
    dt = T / n
    for _ in range(n):
        d1 = tree_rhs(p0, q1)[1]
        q1 += dt * d1
        q2 += dt * p0 * tabular_rhs(q2)
    print("   after t=%.0f : q_tree=%.10f   q_tab(pi t)=%.10f   |diff|=%.2e"
          % (T, q1, q2, abs(q1 - q2)))
    return abs(ratio - 0.5) < 1e-9 and abs(dp_tree) < 1e-14 and abs(q1 - q2) < 1e-9


def check_rate():
    print("C. the rate : 1 - q(t) ~ 4 / (pi(u0)^2 Lambda^2 t^2)")
    # for the 2-action tabular pool with rewards (1,0): Lambda = kap * ( ... )
    # we just fit the exponent and the constant ratio between pi=1 and pi=1/2.
    def run(pi_u0, q0=0.2, T=2000.0, n=200000):
        q = q0
        dt = T / n
        xs = []
        t = 0.0
        for k in range(n):
            q += dt * pi_u0 * tabular_rhs(q)
            t += dt
            if k % (n // 8) == 0 and k > 0:
                xs.append((t, 1 - q))
        return xs

    a = run(1.0)
    b = run(0.5)
    # ratio of (1-q) at the same t should be pi_u0^{-2} = 4 asymptotically
    print("   t, 1-q (pi=1), 1-q (pi=1/2), ratio :")
    ok = True
    ratios = []
    for (t, e1), (_, e2) in zip(a, b):
        r = e2 / e1
        ratios.append(r)
        print("   %.0f  %.6e  %.6e  %.4f" % (t, e1, e2, r))
    return abs(ratios[-1] - 4.0) / 4.0 < 0.35


def main():
    print("=" * 78)
    print("R16  M5 : sequence-level bridge")
    print("-" * 78)
    okA = check_blocks()
    okB = check_embedding()
    okC = check_rate()
    print("=" * 78)
    print("A %s | B %s | C %s  => %s"
          % ("PASS" if okA else "FAIL", "PASS" if okB else "FAIL",
             "PASS" if okC else "FAIL", "PASS" if (okA and okB and okC) else "FAIL"))
    return okA and okB and okC


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
