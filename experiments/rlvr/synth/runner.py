"""Synthetic RLVR runner for Exp 1/2/3/4 (MLP & linear contextual softmax).

Single-run executable: every invocation writes one JSONL file.
See common.py for arm/kernel semantics and the JSONL schema.

Usage examples:
  python runner.py --exp exp1 --arm perprompt --mu 0.5,0.3,0.2 --scales 1,1,20 \
      --feat shared --overlap 0.6 --hidden 64 --G 16 --steps 300 --seed 0 \
      --opt sgd --lr 0.05 --out out/exp1/
  python runner.py --exp exp3 --mode fixed --kernel 1 --delta 1e-2 ...
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from common import (LinearPolicy, Run, advantage_weights, exact_grads,
                    make_prompt_features, make_rewards, s_glob_update)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=["exp1", "exp2", "exp3", "exp4"])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    # pool / env
    p.add_argument("--mu", type=str, default="0.5,0.3,0.2")
    p.add_argument("--scales", type=str, default="1,1,20")
    p.add_argument("--reward", default="onehot", choices=["onehot", "binary", "graded"])
    p.add_argument("--n_act", type=int, default=4)
    p.add_argument("--pref", type=str, default="")  # preferred action per class
    p.add_argument("--feat", default="shared", choices=["onehot", "shared"])
    p.add_argument("--overlap", type=float, default=0.6)
    p.add_argument("--d_feat", type=int, default=64)
    p.add_argument("--hidden", type=int, default=64, help="0 = linear policy")
    p.add_argument("--eps0", type=float, default=0.0,
                   help="bias preferred-action logit to set init error rate")
    p.add_argument("--eps_init", type=str, default="",
                   help="per-class init error rates, e.g. '0.15,0.5'")
    # algorithm
    p.add_argument("--arm", default="perprompt",
                   choices=["perprompt", "drgrpo", "globalstd", "hybrid", "popema"])
    p.add_argument("--kernel", type=int, default=1, choices=[1, 2])
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.98, help="EMA coef for s_glob / popema")
    p.add_argument("--G", type=int, default=16)
    p.add_argument("--opt", default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=300)
    # warm start under a different arm (exp2 "fall from theta*")
    p.add_argument("--warm_arm", default="")
    p.add_argument("--warm_steps", type=int, default=0)
    # exp3 fixed-point mode
    p.add_argument("--mode", default="train", choices=["train", "fixed"])
    p.add_argument("--fixed_theta", type=str, default="",
                   help="JSON file with flattened param init; empty = built-in cancellation point")
    p.add_argument("--n_mc", type=int, default=20000, help="MC samples for E[g] in fixed mode")
    p.add_argument("--n_grep", type=int, default=64, help="reps of g_N for sin-angle stats")
    p.add_argument("--runtag", default="")
    args = p.parse_args()
    return args


def build(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    mu = np.array([float(x) for x in args.mu.split(",")])
    mu = mu / mu.sum()
    scales = [float(x) for x in args.scales.split(",")]
    K = len(mu)
    assert len(scales) == K
    pref = [int(x) for x in args.pref.split(",")] if args.pref else [q % args.n_act for q in range(K)]
    Phi = make_prompt_features(K, args.d_feat, args.feat, rng, args.overlap)
    R = make_rewards(args.reward, K, args.n_act, scales, rng, pref)
    d = Phi.shape[1]
    policy = LinearPolicy(d, args.n_act, hidden=args.hidden, seed=args.seed)
    mu_t = torch.tensor(mu)
    return rng, policy, Phi, R, mu_t, pref


def set_eps0(policy, Phi, pref, eps0, eps_init=None):
    """Shift preferred-action logits so 1-pi(a*) = target error per class.

    eps0: single target for all classes; eps_init: optional per-class list
    (overrides eps0). Exact closed form: adding d to z_{a*} under context q
    gives pi_q(a*) = e^d z / (e^d z + S) with S = sum_{b!=a*} e^{z_b}, so
    d = log(S*(1-eps)/eps) - z_{a*}. Implemented as a rank-1 update of W2
    along the feature direction phi_q.
    """
    targets = eps_init if eps_init is not None else [eps0] * len(pref)
    with torch.no_grad():
        # feature coupling makes per-class updates interfere; coordinate
        # descent converges geometrically at rate ~ max feature cosine
        for _ in range(1500):
            max_dev = 0.0
            for q, (a, eps) in enumerate(zip(pref, targets)):
                if eps <= 0:
                    continue
                phi = Phi[q]
                z = policy.logits(phi[None])[0]
                p_a = float(z.softmax(-1)[a])
                max_dev = max(max_dev, abs((1 - p_a) - eps))
                S = float((z.exp().sum() - z[a].exp()).clamp(min=1e-30))
                d = math.log(S * (1 - eps) / eps) - float(z[a])
                policy.w2.data[a] += d * (phi / (phi @ phi))
            if max_dev < 1e-6:
                break
        else:
            print(f"[warn] set_eps0 did not converge, residual {max_dev:.4f}")
    return


def step_metrics(policy, Phi, R, mu_t, info, F_flat, gq_emp, s_emp):
    """Exact + empirical diagnostics. Returns dict for logging."""
    gq_exact, J_q, sigma_q, pi_q = exact_grads(policy, Phi, R, mu_t)
    gJ = sum(float(mu_t[q]) * gq_exact[q] for q in range(R.shape[0]))
    J_t = float((mu_t * J_q).sum())
    # empirical sign-law quadratic form: Q = kappa * mu' M D(1/s) mu
    K = R.shape[0]
    kappa = 1.0
    M = torch.stack([g for g in gq_emp])  # (K, d)
    Mm = M @ M.t()  # Gram
    D = torch.diag(1.0 / torch.clamp(torch.tensor(s_emp, dtype=torch.float64), min=1e-12))
    Qhat = float(kappa * (mu_t @ Mm @ D @ mu_t))
    num = float((gJ * F_flat).sum())
    cos_t = num / max(float(gJ.norm() * F_flat.norm()), 1e-30)
    eps_q = [float(1 - pi_q[q].max()) for q in range(K)]
    return dict(J_t=J_t, J_q=[float(x) for x in J_q],
                s_q=info["s_q"], sigma_q=[float(x) for x in sigma_q],
                Q_hat_t=Qhat, cos_t=cos_t,
                gJ_norm=float(gJ.norm()), F_norm=float(F_flat.norm()),
                eps_q=eps_q, all_same_frac=info["all_same_frac"])


def emp_class_grads(policy, Phi, R, acts_per_q, rr_per_q, mu_t):
    """Per-class raw (unnormalized) PG vectors on the same samples."""
    logits = policy.logits(Phi)
    logpi = torch.log_softmax(logits, dim=-1)
    params = policy.params_list()
    gq = []
    for q, acts in enumerate(acts_per_q):
        x = torch.tensor(rr_per_q[q] - rr_per_q[q].mean(), dtype=torch.float64)
        lq = -(x * logpi[q][torch.tensor(acts)]).mean()
        g = torch.autograd.grad(lq, params, retain_graph=True)
        gq.append(torch.cat([-x.reshape(-1) for x in g]).detach())  # ascent dir
    return gq


def train(args):
    rng, policy, Phi, R, mu_t, pref = build(args)
    eps_init = ([float(x) for x in args.eps_init.split(",")]
                if args.eps_init else None)
    set_eps0(policy, Phi, pref, args.eps0, eps_init)
    if args.opt == "sgd":
        opt = torch.optim.SGD(policy.params_list(), lr=args.lr)
    else:
        opt = torch.optim.AdamW(policy.params_list(), lr=args.lr)
    tag = (f"{args.exp}_{args.arm}_k{args.kernel}_d{args.delta}_G{args.G}_"
           f"{args.opt}_s{args.seed}" + (f"_{args.runtag}" if args.runtag else ""))
    os.makedirs(args.out, exist_ok=True)
    run = Run(vars(args), os.path.join(args.out, tag + ".jsonl"))
    s_glob, s_ema = None, [None] * R.shape[0]
    total = args.steps + args.warm_steps
    for step in range(total):
        run.step = step
        arm = args.warm_arm if (args.warm_arm and step < args.warm_steps) else args.arm
        # sample once, reuse for loss and per-class empirical grads
        logits = policy.logits(Phi)
        pi = torch.softmax(logits, -1).detach()
        acts_per_q, rr_per_q = [], []
        batch_r = []
        for q in range(R.shape[0]):
            acts = rng.choice(R.shape[1], size=args.G, p=pi[q].numpy())
            acts_per_q.append(acts)
            rr = R[q].numpy()[acts]
            rr_per_q.append(rr)
            batch_r.extend(rr.tolist())
        s_glob = s_glob_update(s_glob, np.array(batch_r), args.beta)
        # build weighted loss
        logits = policy.logits(Phi)
        logpi = torch.log_softmax(logits, -1)
        loss = torch.zeros((), dtype=torch.float64)
        s_emp, all_same = [], 0
        for q in range(R.shape[0]):
            rr = rr_per_q[q]
            if arm == "popema":
                mean = rr.mean(); s = rr.std()
                s_ema[q] = s if s_ema[q] is None else math.sqrt(
                    args.beta * s_ema[q] ** 2 + (1 - args.beta) * s * s)
                w = 1.0 / max(s_ema[q], 1e-12)
                adv, skipped = rr - mean, s <= 0
            else:
                adv, s, skipped = advantage_weights(
                    rr, arm, args.delta, s_glob, args.lam, args.kernel)
            s_emp.append(float(s)); all_same += int(skipped or s <= 0)
            if skipped:
                continue
            adv_t = torch.tensor(adv, dtype=torch.float64)
            loss = loss - mu_t[q] * (adv_t * logpi[q][torch.tensor(acts_per_q[q])]).mean()
        info = dict(s_q=s_emp, all_same_frac=all_same / R.shape[0])
        # per-class unnormalized PG vectors (empirical M_t) on the same graph,
        # then loss.backward() frees it
        gq_emp = []
        for q in range(R.shape[0]):
            x = torch.tensor(rr_per_q[q] - rr_per_q[q].mean(), dtype=torch.float64)
            lq = (x * logpi[q][torch.tensor(acts_per_q[q])]).mean()
            g = torch.autograd.grad(lq, policy.params_list(), retain_graph=True)
            gq_emp.append(torch.cat([-x_.reshape(-1) for x_ in g]).detach())
        if loss.requires_grad:
            opt.zero_grad(); loss.backward()
            F_flat = torch.cat([-p.grad.reshape(-1) for p in policy.params_list()]).detach()
            opt.step()
        else:
            F_flat = torch.zeros_like(gq_emp[0])
        met = step_metrics(policy, Phi, R, mu_t, info, F_flat, gq_emp, s_emp)
        met.update(arm=arm, s_glob=float(s_glob or 0.0))
        run.log(**met)
    run.close()
    print("wrote", os.path.join(args.out, tag + ".jsonl"))


def count_vectors(G, A):
    """All count vectors n_a >= 0 summing to G."""
    out = []

    def rec(k, rem, cur):
        if k == A - 1:
            out.append(tuple(cur + [rem]))
            return
        for v in range(rem + 1):
            rec(k + 1, rem - v, cur + [v])

    rec(0, G, [])
    return out


def log_multinomial_prob(counts, pi):
    """log P(counts | pi) under multinomial(G, pi)."""
    G = sum(counts)
    lp = math.lgamma(G + 1) - sum(math.lgamma(n + 1) for n in counts)
    for n, p in zip(counts, pi):
        if n > 0:
            lp += n * math.log(max(float(p), 1e-300))
    return lp


def group_adv(counts, r, arm, delta, kernel, lam=0.5, s_glob=1.0):
    """Advantage contribution vector u = (1/G) sum_a n_a (r_a - rbar) e_a
    times the group's weight w, exactly as the sampled estimator computes."""
    G = sum(counts)
    rbar = sum(n * ra for n, ra in zip(counts, r)) / G
    s = math.sqrt(sum(n * (ra - rbar) ** 2 for n, ra in zip(counts, r)) / G)
    u = [n / G * (ra - rbar) for n, ra in zip(counts, r)]
    if arm == "drgrpo":
        return u, s, False
    if arm == "globalstd":
        return [v / max(s_glob, 1e-12) for v in u], s, False
    if s <= 0:
        return u, s, True
    if kernel == 1:
        w = 1.0 / (s + delta)
    else:
        w = 1.0 / math.sqrt(s * s + delta * delta)
    return [v * w for v in u], s, False


def class_grad_from_u(policy, Phi, q, u, params):
    """theta-space ascent direction for reward-direction u: grad_theta <u, logpi_q>."""
    logpi = torch.log_softmax(policy.logits(Phi), -1)
    lq = (torch.tensor(u, dtype=torch.float64) * logpi[q]).sum()
    g = torch.autograd.grad(lq, params, retain_graph=True)
    return torch.cat([x.reshape(-1) for x in g]).detach()


def fixed(args):
    """Exp3 fixed-point mode: at a fixed theta near cancellation, measure
    |E[g]| exactly (enumerate count vectors) and the sin-angle noise floor
    vs delta/kernel/G."""
    rng, policy, Phi, R, mu_t, pref = build(args)
    if args.fixed_theta:
        flat = torch.tensor(json.load(open(args.fixed_theta))["theta"])
        i = 0
        with torch.no_grad():
            for p_ in policy.params_list():
                n = p_.numel()
                p_.copy_(flat[i:i + n].reshape(p_.shape)); i += n
    K, A = R.shape
    params = policy.params_list()
    pi = torch.softmax(policy.logits(Phi), -1).detach()
    cvs = count_vectors(args.G, A)
    # per-class E[g_q] by enumeration
    Egq = []
    for q in range(K):
        acc = None
        for cv in cvs:
            lp = log_multinomial_prob(cv, pi[q].numpy())
            pr = math.exp(lp)
            u, s, sk = group_adv(cv, R[q].numpy(), args.arm, args.delta,
                                 args.kernel, args.lam)
            if sk:
                continue
            gc = class_grad_from_u(policy, Phi, q, u, params)
            acc = pr * gc if acc is None else acc + pr * gc
        Egq.append(acc)
    Eg = sum(float(mu_t[q]) * Egq[q] for q in range(K))
    gq_exact, J_q, sigma_q, pi_q = exact_grads(policy, Phi, R, mu_t)
    gJ = sum(float(mu_t[q]) * gq_exact[q] for q in range(K))
    # single-group estimator g_N: sample count vectors per class
    sins = []
    for _ in range(args.n_grep):
        gN = None
        for q in range(K):
            acts = rng.choice(A, size=args.G, p=pi[q].numpy())
            cv = [int((acts == a).sum()) for a in range(A)]
            u, s, sk = group_adv(cv, R[q].numpy(), args.arm, args.delta,
                                 args.kernel, args.lam)
            if sk:
                continue
            gc = class_grad_from_u(policy, Phi, q, u, params) * float(mu_t[q])
            gN = gc if gN is None else gN + gc
        if gN is None or float(gN.norm()) < 1e-30 or float(Eg.norm()) < 1e-30:
            continue
        c = float((gN * Eg).sum() / (gN.norm() * Eg.norm()))
        sins.append(math.sqrt(max(0.0, 1 - c * c)))
    out = dict(mode="fixed", delta=args.delta, kernel=args.kernel, G=args.G,
               Eg_norm=float(Eg.norm()),
               cos_Eg_gJ=float((Eg * gJ).sum() /
                                max(float(Eg.norm() * gJ.norm()), 1e-30)),
               sin_mean=float(np.mean(sins)) if sins else None,
               sin_p10=float(np.percentile(sins, 10)) if sins else None,
               sin_p90=float(np.percentile(sins, 90)) if sins else None,
               sigma_q=[float(x) for x in sigma_q], J_q=[float(x) for x in J_q],
               pi=pi.tolist())
    os.makedirs(args.out, exist_ok=True)
    fn = os.path.join(args.out,
                      f"{args.exp}_fixed_k{args.kernel}_d{args.delta}_G{args.G}_s{args.seed}.json")
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", fn, json.dumps(out))


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "fixed":
        fixed(a)
    else:
        train(a)
