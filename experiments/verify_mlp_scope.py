#!/usr/bin/env python3
"""Small MLP learning experiment: shared vs context-dependent policy.

Two contexts with mirror rewards r0=(0,1,2), r1=20-10*r0; G=8 samples per
context per step; per-prompt population-std weights vs global-std weights.
The shared-policy variant uses the same policy for both contexts (the
assumption of the mirror-pair cancellation theorems); the context-dependent
variant uses one-hot context inputs, so the shared-policy assumption fails.
"""
import numpy as np

OUT = []
def p(s=""):
    OUT.append(s)

def run(seed=0, shared=True, mode="perprompt", eta=0.02, G=8, steps=1200, H=16):
    rng = np.random.default_rng(seed)
    r0 = np.array([0.0, 1.0, 2.0]); c = 10.0; A = c * r0.max(); r1 = A - c * r0
    contexts = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    rewards = [r0, r1]
    W1 = rng.normal(0, 0.5, size=(2, H)); b1 = np.zeros(H)
    W2 = rng.normal(0, 0.5, size=(H, 3)); b2 = np.zeros(3)
    def forward(x):
        h = np.tanh(x @ W1 + b1); z = h @ W2 + b2; z = z - z.max()
        q = np.exp(z); return h, q / q.sum()
    def backward(x, h, q, ga):
        gW2 = np.outer(h, ga); gb2 = ga
        gh = (W2 @ ga) * (1 - h * h)
        return np.outer(x, gh), gh, gW2, gb2
    Js = []
    for _ in range(steps):
        gW1 = np.zeros_like(W1); gb1 = np.zeros(H)
        gW2 = np.zeros_like(W2); gb2 = np.zeros(3); Jt = 0.0
        for x, r in zip(contexts, rewards):
            xin = x if not shared else np.zeros(2)
            h, q = forward(xin); Jq = q @ r; Jt += 0.5 * Jq
            sigma = np.sqrt(q @ ((r - Jq) ** 2))
            acts = rng.choice(3, size=G, p=q); X = r[acts]; mean = X.mean()
            w = (1.0 / sigma if sigma > 0 else 0.0) if mode == "perprompt" else 1.0
            ga = np.zeros(3)
            for a, xx in zip(acts, X):
                score = -q.copy(); score[a] += 1.0
                ga += (xx - mean) * w * score / G
            a1, b1_, a2, b2_ = backward(xin, h, q, ga)
            gW1 += 0.5 * a1; gb1 += 0.5 * b1_; gW2 += 0.5 * a2; gb2 += 0.5 * b2_
        W1 += eta * gW1; b1 += eta * gb1; W2 += eta * gW2; b2 += eta * gb2
        Js.append(Jt)
    return np.array(Js)

p("# MLP scope experiment: shared vs context-dependent policy")
p("")
p("Two contexts, mirror rewards r0=(0,1,2), r1=20-10*r0; G=8, eta=0.02, 1200 steps, 10 seeds.")
p("Per-prompt population-std weights vs global-std weights. Shared policy: both contexts use")
p("the same policy (the assumption of the cancellation theorems). Context-dependent: one-hot")
p("context inputs, so the shared-policy assumption fails.")
p("")
p("10 seeds per condition; entries are mean +/- std of J at the given step, and the mean of the last 100 steps.")
p("")
p("| policy | weights | J(0) | J(400) | J(800) | J(1200) | mean last 100 |")
p("|---|---|---:|---:|---:|---:|---:|")
for shared in [True, False]:
    for mode in ["perprompt", "global"]:
        runs = [run(seed=seed, shared=shared, mode=mode) for seed in range(10)]
        pol = "shared" if shared else "context-dependent"
        cols = []
        for idx in [0, 400, 800, 1199]:
            vals = np.array([Js[idx] for Js in runs])
            cols.append(f"{vals.mean():.3f} +/- {vals.std():.3f}")
        last = np.array([Js[-100:].mean() for Js in runs])
        p(f"| {pol} | {mode} | {cols[0]} | {cols[1]} | {cols[2]} | {cols[3]} | {last.mean():.3f} +/- {last.std():.3f} |")
p("")
p("Expected: shared + per-prompt std stays near initialization (mirror cancellation);")
p("shared + global std learns; context-dependent + per-prompt std learns (cancellation breaks).")
p("")
with open("mlp_scope_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote mlp_scope_results.md")
