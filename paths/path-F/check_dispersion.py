#!/usr/bin/env python3
"""Independent check of Theorem 8.1 (general admissible dispersion), path F.

For s in {std, mean-abs-dev, range, IQR, MAD, max-abs-dev} enumerate all 2^G
action sequences of the mirror pair and check  g_0 + g_1 == 0  pointwise.
Convention: s(R) == 0  ->  advantage 0.
"""
import itertools
import numpy as np

def std_(x):   return x.std()
def mad_(x):   return np.mean(np.abs(x - x.mean()))
def rng_(x):   return x.max() - x.min()
def iqr_(x):   return np.percentile(x, 75) - np.percentile(x, 25)
def madm_(x):  return np.median(np.abs(x - np.median(x)))
def maxabs_(x):return np.abs(x - x.mean()).max()

FUNS = {"std": std_, "meanAD": mad_, "range": rng_, "IQR": iqr_,
        "medianAD": madm_, "maxAD": maxabs_}

def run(G, p, c=10.0):
    out = {}
    for name, s in FUNS.items():
        tot = 0.0
        worst = 0.0
        nz = 0            # sequences where s != 0 for both contexts
        for seq in itertools.product((0, 1), repeat=G):
            X = np.array(seq, float)
            S = np.where(X == 0, 1 - p, -p)
            g = 0.0
            both_nz = True
            for R in (X, c * (1 - X)):
                if s(R) < 1e-12:
                    both_nz = False
                    continue          # advantage 0
                g += ((R - R.mean()) / s(R)) @ S / G
            worst = max(worst, abs(g))
            tot += g
            nz += both_nz
        out[name] = (abs(tot), worst, nz, 2 ** G)
    return out

for G in (2, 3, 4, 5, 6):
    for p in (0.3, 0.5, 0.7):
        r = run(G, p)
        line = f"G={G} p={p:.1f}  " + "  ".join(
            f"{k}:|sum|={v[0]:.1e},max|seq|={v[1]:.1e},nz={v[2]}/{v[3]}" for k, v in r.items())
        print(line)
