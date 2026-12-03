"""Generate the Stage-1a MLP sweep manifest: one command per line.

Each line: `python3 runner.py <args> --out $OUT`
$OUT is substituted by the driver (colab or local).
"""
import itertools

LINES = []


def add(**kw):
    args = " ".join(f"--{k} {v}" for k, v in kw.items() if v is not None)
    LINES.append(f"python3 runner.py {args} --out $OUT")


SEEDS_MLP = list(range(20))
SEEDS_S = list(range(6))

# ---------------- Exp 1: multi-scale conflict (linear & MLP)
# locked env: linear + overlap 0.9 + scales 1,1,20 gives sustained anti-learning
for hidden, tag in [(0, "lin"), (64, "mlp")]:
    for arm, mu, seed in itertools.product(
            ["perprompt", "drgrpo", "globalstd", "hybrid"],
            ["0.5,0.3,0.2", "0.2,0.2,0.6"],
            SEEDS_S):
        mutag = "anti" if mu.startswith("0.5") else "safe"
        for opt in ["sgd", "adamw"]:
            add(exp="exp1", arm=arm, mu=mu, scales="1,1,20", n_act=4,
                feat="shared", overlap=0.9, hidden=hidden, G=16,
                steps=600, seed=seed, opt=opt, lr=0.05,
                runtag=f"e1_{tag}_{mutag}")

# ---------------- Exp 2: pure binary minority suppression (K=2, antipodal)
# locked env: A=2, pref 0,1 -> near-antipodal grads; eps_init starts majority
# near-saturated so sigma_1 small => w_1 amplification mechanism active.
E2 = dict(scales="1,1", reward="binary", n_act=2, pref="0,1",
          feat="shared", overlap=0.9, hidden=0, eps_init="0.2,0.6",
          opt="sgd", lr=0.05)
# 2a phase scan G=16
for arm, ratio, seed in itertools.product(
        ["perprompt", "drgrpo", "globalstd"], [0.05, 0.10, 0.25], SEEDS_S):
    add(exp="exp2", arm=arm, mu=f"{1 - ratio},{ratio}", G=16, seed=seed,
        steps=3000, runtag=f"e2a_r{ratio}", **E2)
# 2b G scan at collapse ratio mu2/mu1 = 0.08
for arm, G, seed in itertools.product(
        ["perprompt", "drgrpo"], [4, 8, 16, 32], SEEDS_S):
    add(exp="exp2", arm=arm, mu="0.92,0.08", G=G, seed=seed,
        steps=3000, runtag=f"e2b_G{G}", **E2)
# 2c fall-from-theta*: warm drgrpo to optimum then switch
for seed in SEEDS_S:
    add(exp="exp2", arm="perprompt", warm_arm="drgrpo", warm_steps=500,
        mu="0.92,0.08", G=16, seed=seed, steps=3000, runtag="e2c_fall", **E2)
    add(exp="exp2", arm="drgrpo", warm_arm="drgrpo", warm_steps=500,
        mu="0.92,0.08", G=16, seed=seed, steps=3000, runtag="e2c_ctrl", **E2)

# ---------------- Exp 3: smoothing kernel scaling law
# fixed-point drift vs delta at a near-cancellation binary mirror pair
E3 = dict(arm="perprompt", mu="0.5,0.5", scales="1,1", reward="binary",
          n_act=2, feat="shared", overlap=0.95, hidden=0)
for kernel, delta, G, seed in itertools.product(
        [1, 2],
        ["1e-1", "3e-2", "1e-2", "3e-3", "1e-3", "1e-4", "0"],
        [4, 16], SEEDS_MLP):
    add(exp="exp3", mode="fixed", kernel=kernel, delta=delta,
        G=G, seed=seed, n_grep=48, runtag=f"e3f_k{kernel}_G{G}", **E3)
# dynamic horizon H(delta)
for kernel, delta, seed in itertools.product(
        [1, 2], ["1e-1", "3e-2", "1e-2", "3e-3", "1e-3", "1e-4"], SEEDS_S):
    add(exp="exp3", mode="train", kernel=kernel, delta=delta,
        G=16, seed=seed, steps=4000, opt="sgd", lr=0.02,
        runtag=f"e3t_k{kernel}", **E3)

# ---------------- Exp 4: late-time freeze / noise floor
# K=4 identical binary tasks, init error eps0=0.1
E4 = dict(mu="0.25,0.25,0.25,0.25", scales="1,1,1,1", reward="binary",
          n_act=2, pref="0,0,0,0", feat="shared", overlap=0.9, hidden=0,
          eps0=0.1, steps=4000, lr=0.02)
for arm, G, seed in itertools.product(
        ["perprompt", "popema", "drgrpo", "globalstd"], [4, 16], SEEDS_S):
    for opt in ["sgd", "adamw"]:
        add(exp="exp4", arm=arm, G=G, seed=seed, opt=opt,
            runtag=f"e4_{arm}_G{G}_{opt}", **E4)

if __name__ == "__main__":
    print("\n".join(LINES))
    import sys
    print(f"# {len(LINES)} runs", file=sys.stderr)
