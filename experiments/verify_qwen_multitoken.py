#!/usr/bin/env python3
"""Qwen3-0.6B two-token mirror experiment (head-only, multi-token, corrected).

Shared prompt; the model generates two tokens from {" A", " B"}.  The reward
depends on the second token: r0=(1,0), r1=(0,2) (mirror pair).  Only the two
output-head rows for " A"/" B" are trained; the transformer is frozen.

Policy: p(t1) = softmax(h0 . w), p(t2 | t1) = softmax(h1[t1] . w).
Gradient for a sequence (t1,t2):
  d log pi / d w_A = h0 * s0_A + h1[t1] * s1_A,   s0 = e_t1 - p0, s1 = e_t2 - p1[t1].
The marginal p2A is p0[0]*p1[0][0] + p0[1]*p1[1][0] (NOT the 0.5 average).
"""
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PATH = "/home/ithea/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
OUT = []
def p(s=""):
    OUT.append(s)

tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32)
model.eval()
idA = tok.encode(" A", add_special_tokens=False)[0]
idB = tok.encode(" B", add_special_tokens=False)[0]
wA0 = model.lm_head.weight[idA].detach().clone()
wB0 = model.lm_head.weight[idB].detach().clone()

def hidden(prefix):
    ids = tok(prefix, return_tensors="pt")
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    return out.hidden_states[-1][0, -1].detach()

base = "Answer with two tokens, A or B, twice. Question: Which option is better? Answer:"
h0 = hidden(base)
h1 = {0: hidden(base + " A"), 1: hidden(base + " B")}
print("hidden dims", h0.shape, h1[0].shape, h1[1].shape)

r0 = np.array([1.0, 0.0]); r1 = np.array([0.0, 2.0])

def softmax2(z):
    z = z - z.max(); q = np.exp(z); return q / q.sum()

def run(seed=0, mode="perprompt", eta=0.001, G=8, steps=400, coupling="coupled"):
    rng = np.random.default_rng(seed)
    wA = wA0.clone(); wB = wB0.clone()
    p2A_hist = []
    z_hist = []
    for _ in range(steps):
        p0 = softmax2(np.array([float(h0 @ wA), float(h0 @ wB)]))
        p1s = {a: softmax2(np.array([float(h1[a] @ wA), float(h1[a] @ wB)])) for a in [0, 1]}
        p2A_hist.append(p0[0] * p1s[0][0] + p0[1] * p1s[1][0])
        z0 = float(h1[0] @ (wA - wB)); z1 = float(h1[1] @ (wA - wB))
        z_hist.append(p0[0] * z0 + p0[1] * z1)
        common = [(int(rng.choice(2, p=p0)), None) for _ in range(G)]
        common = [(a, int(rng.choice(2, p=p1s[a]))) for a, _ in common]
        gA = torch.zeros_like(wA); gB = torch.zeros_like(wB)
        for r in [r0, r1]:
            if coupling == "coupled":
                seqs = common
            else:
                seqs = []
                for _ in range(G):
                    a = int(rng.choice(2, p=p0)); b = int(rng.choice(2, p=p1s[a]))
                    seqs.append((a, b))
            X = np.array([r[t2] for _, t2 in seqs]); mean = X.mean()
            s = np.sqrt(((X - mean) ** 2).mean())
            if mode == "perprompt":
                if s <= 0:
                    continue
                w = 1.0 / s
            else:
                w = 1.0
            for (t1, t2), xx in zip(seqs, X):
                adv = (xx - mean) * w
                s0 = -p0.copy(); s0[t1] += 1.0
                s1 = -p1s[t1].copy(); s1[t2] += 1.0
                gA += adv * (h0 * s0[0] + h1[t1] * s1[0]) / G
                gB += adv * (h0 * s0[1] + h1[t1] * s1[1]) / G
        gA *= 0.5; gB *= 0.5
        with torch.no_grad():
            wA += eta * gA
            wB += eta * gB
    return np.array(p2A_hist), np.array(z_hist)

p("# Qwen3-0.6B two-token mirror experiment (head-only, corrected)")
p("")
p("Shared prompt; two tokens from {A,B}; reward depends on the second token;")
p("r0=(1,0), r1=(0,2); only the two output-head rows are trained; 400 steps, 100 seeds, eta=0.001.")
p("p2A = p0[0]*p1[0][0] + p0[1]*p1[1][0] (correct marginal); z = p0-weighted logit difference at position 2.")
p("")
p("| coupling | mode | seeds | mean p2A(final) | std p2A | mean z(final) | std z | 95% CI (z) |")
p("|---|---|---:|---:|---:|---:|---:|---|")
for coupling in ["coupled", "independent"]:
    for mode in ["perprompt", "global"]:
        runs = [run(seed=seed, mode=mode, coupling=coupling) for seed in range(100)]
        p2f = np.array([a[-1] for a, _ in runs])
        zf = np.array([z[-1] for _, z in runs])
        ci = 1.96 * zf.std() / np.sqrt(len(zf))
        p(f"| {coupling} | {mode} | 100 | {p2f.mean():.4f} | {p2f.std():.4f} | {zf.mean():.4f} | {zf.std():.4f} | [{zf.mean()-ci:.2f}, {zf.mean()+ci:.2f}] |")
p("")
p("Expected: coupled per-prompt p2A and z constant (pathwise cancellation);")
p("independent per-prompt z has mean near its initial value with non-zero fluctuation;")
p("global-std moves p2A toward B and z negative.")
p("")
with open("qwen_multitoken_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote qwen_multitoken_results.md")
