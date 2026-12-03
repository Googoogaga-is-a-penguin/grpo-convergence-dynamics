"""Common infrastructure for the synthetic MLP/linear RLVR suite.

Implements the shared contextual-softmax platform used by Exp 1-4:
  * policy: logits z = W phi_q (linear) or 2-layer ReLU MLP over prompt features
  * reward families: onehot / binary / graded, per-class scale c_q
  * four algorithm arms sharing identical sampling budget:
      perprompt  : A = (R - mean) / (s + delta)          [Standard GRPO]
      drgrpo     : A = R - mean                        [Dr. GRPO]
      globalstd  : A = (R - mean) / s_glob (EMA)       [REINFORCE++-style]
      hybrid     : w_q = lam/s_q + (1-lam)/s_glob
    kernels: p=1 -> w = 1/(s + delta);  p=2 -> w = 1/sqrt(s^2 + delta^2)
  * exact population diagnostics every step (cheap for small A):
      gradJ_q  : exact d E[R]/d theta via autograd on analytic J_q(theta)
      F_t      : actual update direction used this step
      Q_hat    : <gradJ, F_t>  (sign of dJ/dH per theorem 1.1)
      cos_t    : <gradJ, F_t> / (|gradJ| |F_t|)
JSONL schema (one line per step):
  step, seed, config_hash, J_t, p_q[], s_q[], s_glob, all_same_frac,
  Q_hat_t, cos_t, eps_q[], wall_t
"""
import hashlib
import json
import math
import time

import numpy as np
import torch


# ---------------------------------------------------------------- policies
class LinearPolicy(torch.nn.Module):
    """z = W2 @ act(W1 @ phi) if hidden>0 else W @ phi."""

    def __init__(self, d_feat, n_act, hidden=0, seed=0, scale=0.5):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        if hidden > 0:
            self.w1 = torch.nn.Parameter(torch.randn(hidden, d_feat, generator=g, dtype=torch.float64) * scale / math.sqrt(d_feat))
            self.w2 = torch.nn.Parameter(torch.randn(n_act, hidden, generator=g, dtype=torch.float64) * scale / math.sqrt(hidden))
        else:
            self.w1 = None
            self.w2 = torch.nn.Parameter(torch.randn(n_act, d_feat, generator=g, dtype=torch.float64) * scale / math.sqrt(d_feat))
        self.n_act = n_act

    def logits(self, phi):  # phi: (K, d) -> (K, A)
        if self.w1 is not None:
            h = torch.relu(phi @ self.w1.t())
            return h @ self.w2.t()
        return phi @ self.w2.t()

    def params_list(self):
        return [p for p in self.parameters()]


# ---------------------------------------------------------------- rewards
def make_rewards(kind, n_classes, n_act, scales, rng, pref=None):
    """Return R: (K, A) reward matrix.

    onehot: R[q] = c_q * e_{a_q}
    binary: R[q] in {0,1}^A with a 'good' action subset (size>=1)
    graded: R[q] = c_q * scores_q, scores in {0, 0.25, 1} spread over actions
    """
    K, A = n_classes, n_act
    if pref is None:
        pref = [q % A for q in range(K)]
    R = np.zeros((K, A), dtype=np.float64)
    if kind == "onehot":
        for q in range(K):
            R[q, pref[q]] = scales[q]
    elif kind == "binary":
        for q in range(K):
            good = {pref[q]}
            for a in good:
                R[q, a] = scales[q]
    elif kind == "graded":
        for q in range(K):
            scores = np.zeros(A)
            scores[pref[q]] = 1.0
            # partial credit on a neighboring action
            scores[(pref[q] + 1) % A] = 0.25
            R[q] = scales[q] * scores
    else:
        raise ValueError(kind)
    return torch.tensor(R, dtype=torch.float64)


# ---------------------------------------------------------------- core
class Run:
    def __init__(self, cfg, out_path):
        self.cfg = cfg
        # truncate: a rerun restarts the file so --skip-done stays honest
        self.out = open(out_path, "w", buffering=1)
        self.t0 = time.time()
        self.s_glob = None  # EMA global std state
        cfg["config_hash"] = hashlib.md5(
            json.dumps({k: v for k, v in cfg.items() if k != "resume"},
                       sort_keys=True, default=str).encode()).hexdigest()[:10]

    def log(self, **kw):
        kw.update(step=self.step, seed=self.cfg["seed"],
                  config_hash=self.cfg["config_hash"],
                  wall_t=round(time.time() - self.t0, 3))
        self.out.write(json.dumps(kw) + "\n")

    def close(self):
        self.out.close()


def make_prompt_features(n_classes, d_feat, mode, rng, overlap=0.5):
    """Prompt feature matrix Phi: (K, d).

    mode 'onehot'  : phi_q = e_q (no coupling; degenerate control)
    mode 'shared'  : phi_q = sqrt(overlap)*e_shared + sqrt(1-overlap)*e_q
                     -> feature-space cosine = overlap between any two classes
    """
    K = n_classes
    if mode == "onehot":
        return torch.eye(K, dtype=torch.float64)
    assert mode == "shared"
    d = K + 1
    Phi = np.zeros((K, d))
    Phi[:, 0] = math.sqrt(overlap)
    for q in range(K):
        Phi[q, q + 1] = math.sqrt(1 - overlap)
    return torch.tensor(Phi[:, :d_feat] if d_feat < d else Phi, dtype=torch.float64)


def advantage_weights(r, arm, delta, s_glob, lam=0.5, kernel=1):
    """r: (G,) rewards of one prompt group -> advantages (G,), weight used.

    Returns (adv np array, s_q, skipped flag).
    """
    mean = r.mean()
    s = r.std()  # ddof=0, biased as in GRPO
    x = r - mean
    if arm == "drgrpo":
        return x, s, False
    if arm == "globalstd":
        w = 1.0 / max(s_glob, 1e-12)
        return x * w, s, s_glob is None
    if arm == "hybrid":
        w = lam / (s + delta) + (1 - lam) / max(s_glob or 1.0, 1e-12)
        return x * w, s, False
    # perprompt, kernel p
    if s <= 0:
        return x, s, True  # all-same group: zero update, flagged
    if kernel == 1:
        w = 1.0 / (s + delta)
    elif kernel == 2:
        w = 1.0 / math.sqrt(s * s + delta * delta)
    else:
        raise ValueError(kernel)
    return x * w, s, False


def exact_grads(policy, Phi, R, mu):
    """Exact population gradients: returns gradJ_q list (flat), J_q, sigma_q, pi_q.

    J_q(theta) = sum_a pi_theta(a|phi_q) R[q,a];  grad via autograd.
    """
    logits = policy.logits(Phi)  # (K,A)
    pi = torch.softmax(logits, dim=-1)  # (K,A)
    J_q = (pi * R).sum(-1)  # (K,)
    params = policy.params_list()
    gq = []
    for q in range(R.shape[0]):
        g = torch.autograd.grad(J_q[q], params, retain_graph=True)
        gq.append(torch.cat([x.reshape(-1) for x in g]).detach())
    sigma_q = (pi * (R - J_q[:, None]) ** 2).sum(-1).sqrt()  # (K,)
    return gq, J_q.detach(), sigma_q.detach(), pi.detach()


def run_episode(policy, Phi, R, mu, G, rng_np, arm, delta, s_glob, lam, kernel):
    """One GRPO step over the whole prompt pool.

    Returns (loss, info dict) where info has per-class s_q, all-same count,
    and adv tensors. Sampling: per class q we draw n_q ~ round(mu_q * B)
    prompt instances? -- No: the batch is G responses per class per step,
    weighted by mu inside the loss (matches theory F = sum mu_q g_q).
    """
    K, A = R.shape
    logits = policy.logits(Phi)
    pi = torch.softmax(logits, dim=-1)
    logpi = torch.log_softmax(logits, dim=-1)
    loss = torch.zeros((), dtype=torch.float64)
    s_qs, all_same, ps = [], 0, []
    grads_used = []
    for q in range(K):
        p = pi[q].detach().numpy()
        acts = rng_np.choice(A, size=G, p=p)
        rr = R[q].numpy()[acts]
        adv, s, skipped = advantage_weights(rr, arm, delta, s_glob, lam, kernel)
        s_qs.append(float(s))
        all_same += int(skipped or s <= 0)
        ps.append(float(rr.mean()))
        if skipped:
            continue
        adv_t = torch.tensor(adv, dtype=torch.float64)
        loss = loss - mu[q] * (adv_t * logpi[q][torch.tensor(acts)]).mean()
        grads_used.append(adv)
    info = dict(s_q=s_qs, all_same_frac=all_same / K, p_sample=ps)
    return loss, info


def s_glob_update(s_glob, batch_rewards, beta):
    """EMA of reward variance (stop-grad). Returns new s_glob."""
    v = float(np.var(batch_rewards))
    if s_glob is None:
        return math.sqrt(v) if v > 0 else 1e-8
    return math.sqrt(beta * s_glob ** 2 + (1 - beta) * v)
