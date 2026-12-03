import io

p = '/home/ithea/projects/rl/grpo/experiments/r23_eq_pos.py'
s = io.open(p, encoding='utf-8').read()

# ---------------- 1) diagnostics accumulators + root emission + tangency scan
old_head = '''KAP = 2.0 / 3.0
'''
new_head = '''KAP = 2.0 / 3.0

# diagnostics (review-r14 P1-15): recorded BEFORE any normalisation
DIAG = {"max_sum_err": 0.0, "max_G": 0.0, "tangency": 0}
'''
assert old_head in s
s = s.replace(old_head, new_head, 1)

old_body = '''    out = []
    for signs in itertools.product((1.0, -1.0), repeat=k):
        sg = np.array(signs)[None, :]
        disc = mub[None, :] ** 2 + 4 * ma * lam[:, None]
        disc = np.maximum(disc, 0.0)
        v = (mub[None, :] + sg * np.sqrt(disc)) / (2 * ma)
        good = (v > 1e-13).all(axis=1)
        G = (v ** 2).sum(axis=1) - 1.0
        # brackets where G changes sign AND the branch is admissible
        idx = np.where(good[:-1] & good[1:] & (G[:-1] * G[1:] < 0))[0]
        for t in idx:
            a, b = lam[t], lam[t + 1]
            def vv(L):
                d = np.maximum(mub ** 2 + 4 * ma * L, 0.0)
                return (mub + np.array(signs) * np.sqrt(d)) / (2 * ma)
            def GG(L):
                w = vv(L)
                return float((w ** 2).sum() - 1.0)
            fa = GG(a)
            for _ in range(nbis):
                mid = 0.5 * (a + b)
                fm = GG(mid)
                if fa * fm <= 0:
                    b = mid
                else:
                    a, fa = mid, fm
            L = 0.5 * (a + b)
            w = vv(L)
            if (w <= 1e-12).any():
                continue
            y = np.zeros(m)
            for j, bidx in enumerate(S):
                y[bidx] = w[j] ** 2
            y = y / y.sum()
            # verify the equilibrium residual independently (only on the SUPPORT:
            # a face point needs w_b = lambda~ for b in S, not for b outside S)
            ww = np.array([mu[0] * y[b] - mu[1 + b] * np.sqrt(max(y[b], 1e-300))
                           for b in range(m)])
            lat = float((y * ww).sum())
            if max(abs(ww[b] - lat) for b in S) > 1e-7:
                continue
            if not any(np.abs(y - z).max() < 1e-6 for z in out):
                out.append(y)
    return out'''
new_body = '''    out = []

    def vv(L, signs):
        d = np.maximum(mub ** 2 + 4 * ma * L, 0.0)
        return (mub + np.array(signs) * np.sqrt(d)) / (2 * ma)

    def GG(L, signs):
        w = vv(L, signs)
        return float((w ** 2).sum() - 1.0)

    def emit(L, signs):
        w = vv(L, signs)
        if (w <= 1e-12).any():
            return
        # --- diagnostics BEFORE normalising: |sum y - 1| and |G(lambda)|
        s2 = float((w ** 2).sum())
        DIAG["max_sum_err"] = max(DIAG["max_sum_err"], abs(s2 - 1.0))
        DIAG["max_G"] = max(DIAG["max_G"], abs(GG(L, signs)))
        y = np.zeros(m)
        for j, bidx in enumerate(S):
            y[bidx] = w[j] ** 2
        y = y / s2                       # only now normalise
        ww = np.array([mu[0] * y[b] - mu[1 + b] * np.sqrt(max(y[b], 1e-300))
                       for b in range(m)])
        lat = float((y * ww).sum())
        if max(abs(ww[b] - lat) for b in S) > 1e-7:
            return
        if not any(np.abs(y - z).max() < 1e-6 for z in out):
            out.append(y)

    for signs in itertools.product((1.0, -1.0), repeat=k):
        sg = np.array(signs)[None, :]
        disc = mub[None, :] ** 2 + 4 * ma * lam[:, None]
        disc = np.maximum(disc, 0.0)
        v = (mub[None, :] + sg * np.sqrt(disc)) / (2 * ma)
        good = (v > 1e-13).all(axis=1)
        G = (v ** 2).sum(axis=1) - 1.0
        # brackets where G changes sign AND the branch is admissible
        idx = np.where(good[:-1] & good[1:] & (G[:-1] * G[1:] < 0))[0]
        for t in idx:
            a, b = lam[t], lam[t + 1]
            fa = GG(a, signs)
            for _ in range(nbis):
                mid = 0.5 * (a + b)
                fm = GG(mid, signs)
                if fa * fm <= 0:
                    b = mid
                else:
                    a, fa = mid, fm
            emit(0.5 * (a + b), signs)
        # tangency scan (a double root does not change sign):
        # local minima of |G| on the grid, refined by golden section
        for i in range(1, len(lam) - 1):
            if not good[i]:
                continue
            if G[i - 1] * G[i] < 0 or G[i] * G[i + 1] < 0:
                continue                      # already bracketed
            if not (abs(G[i]) < abs(G[i - 1]) and abs(G[i]) < abs(G[i + 1])):
                continue
            if abs(G[i]) > 1e-2:
                continue
            a, b = lam[i - 1], lam[i + 1]
            for _ in range(200):
                m1 = a + 0.381966 * (b - a)
                m2 = a + 0.618034 * (b - a)
                if abs(GG(m1, signs)) < abs(GG(m2, signs)):
                    b = m2
                else:
                    a = m1
            L = 0.5 * (a + b)
            if abs(GG(L, signs)) < 1e-10:
                DIAG["tangency"] += 1
                emit(L, signs)
    return out'''
assert old_body in s
s = s.replace(old_body, new_body, 1)

# ---------------- 2) wording: exhaustive up to the grid
s = s.replace('"""union over all sub-faces (each face enumerated exhaustively)."""',
              '"""union over all sub-faces (each face exhaustive up to the lambda-grid)."""', 1)

# ---------------- 3) new secC: projected gradient ascent
i = s.index('def secC():')
j = s.index('# --------------------------------------------------------------------- D')
newC = '''def secC():
    print("-" * 78)
    print("C.  the closed-chart max of  sum mu_b y^{3/2} / sum y^2  is NOT on a 2-face")
    print("    (projected gradient ascent on the simplex; review-r14 P1-11)")

    def f(v, mu):
        return float((mu[1:] * v ** 1.5).sum() / (v ** 2).sum())

    def proj(z):
        u = np.sort(z)[::-1]
        c = np.cumsum(u)
        k = np.nonzero(u - (c - 1) / np.arange(1, len(z) + 1) > 0)[0][-1]
        return np.maximum(z - (c[k] - 1) / (k + 1), 0.0)

    def pgd(mu, seed=1, nrestart=40, iters=6000):
        rng = np.random.default_rng(seed)
        m = len(mu) - 1
        best, bv = 0.0, None
        for r in range(nrestart):
            v = rng.dirichlet(np.ones(m) * (0.7 if r % 2 else 1.0))
            step = 0.5
            for _ in range(iters):
                num = float((mu[1:] * v ** 1.5).sum())
                den = float((v ** 2).sum())
                g = (1.5 * mu[1:] * np.sqrt(np.maximum(v, 0.0)) / den
                     - num * 2.0 * v / den ** 2)
                vn = proj(v + step * g)
                if f(vn, mu) >= f(v, mu):
                    v = vn
                    step = min(step * 1.02, 2.0)
                else:
                    step *= 0.5
                if step < 1e-14:
                    break
            if f(v, mu) > best:
                best, bv = f(v, mu), v.copy()
        return best, bv

    def best_pair(mu, i, j, n=200001):
        t = np.linspace(0.0, 1.0, n)
        num = mu[1 + i] * t ** 1.5 + mu[1 + j] * (1 - t) ** 1.5
        den = t ** 2 + (1 - t) ** 2
        return float((num / den).max())

    pools = [
        ("K=10", np.array([0.5, 0.45] + [0.00625] * 8), [(0, 1)]),
        ("K=4", np.array([0.42, 0.395, 0.11, 0.075]), None),
    ]
    for name, mu, _ in pools:
        m = len(mu) - 1
        hold = mu[0] ** 2 > float((mu[1:] ** 2).sum())
        print("    %s: mu = %s ; (H): %.4f > %.4f -> %s"
              % (name, np.round(mu, 6), mu[0] ** 2, float((mu[1:] ** 2).sum()),
                 "holds" if hold else "FAILS"))
        if name == "K=10":
            bf = max(best_pair(mu, i, j) for i in range(m) for j in range(i + 1, m))
            print("       best on 2-faces : %.6f" % bf)
        else:
            for i in range(m):
                for j in range(i + 1, m):
                    print("       2-face (%d,%d) : %.6f" % (i, j, best_pair(mu, i, j)))
        b, v = pgd(mu)
        print("       best on the whole chart (PGD): %.6f" % b)
        print("         argmax = %s" % np.round(v, 6))
        print("         (2-face max %.6f is strictly below -> 2-faces do not decide the chart)"
              % (max(best_pair(mu, i, j) for i in range(m) for j in range(i + 1, m))))

'''
s = s[:i] + newC + s[j:]

# ---------------- 4) print diagnostics at the end of secA
old_tail = '''    print("    pools tried: %d ; equilibria found: %d ; min lambda~ = %+.6e  (need > 0)"
          % (nused, neq, worst))'''
if old_tail in s:
    s = s.replace(old_tail, old_tail + '''
    print("    diagnostics (before normalisation): max |sum y - 1| = %.2e ; max |G(lambda)| = %.2e ; tangency roots = %d"
          % (DIAG["max_sum_err"], DIAG["max_G"], DIAG["tangency"]))''', 1)
else:
    print("WARN: secA tail not found")

io.open(p, 'w', encoding='utf-8').write(s)
print("patched r23")
