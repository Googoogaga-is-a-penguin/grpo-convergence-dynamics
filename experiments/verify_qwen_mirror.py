#!/usr/bin/env python3
"""Small Qwen3-0.6B feature-head experiment: mirror-pair cancellation.

The prompt is shared by both reward contexts (shared policy).  We take the
hidden state h of Qwen3-0.6B at the answer position and train only the two
output-head rows for the tokens " A" and " B" with REINFORCE.  Rewards are
the mirror pair r0=(1,0), r1=(0,2); balanced mixture.  Per-prompt population
std should cancel (p_A stays at its initial value); global-std should move
p_A toward B (the better average reward).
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
prompt = "Answer with A or B. Question: Which option is better? Answer:"
ids = tok(prompt, return_tensors="pt")
with torch.no_grad():
    out = model(**ids, output_hidden_states=True)
h = out.hidden_states[-1][0, -1].detach()          # hidden state at answer position
idA = tok.encode(" A", add_special_tokens=False)[0]
idB = tok.encode(" B", add_special_tokens=False)[0]
wA0 = model.lm_head.weight[idA].detach().clone()
wB0 = model.lm_head.weight[idB].detach().clone()
print("hidden", tuple(h.shape), "idA", idA, "idB", idB,
      "init logits", float(h @ wA0), float(h @ wB0))

r0 = np.array([1.0, 0.0]); r1 = np.array([0.0, 2.0])   # mirror pair, c=2

def run(seed=0, mode="perprompt", delta=0.0, eta=0.001, G=8, steps=400, coupling="coupled"):
    rng = np.random.default_rng(seed)
    wA = wA0.clone(); wB = wB0.clone()
    pA_hist = []
    zdiff_hist = []
    for _ in range(steps):
        zraw = np.array([float(h @ wA), float(h @ wB)])
        zdiff_hist.append(zraw[0] - zraw[1])
        z = zraw - zraw.max(); q = np.exp(z); q = q / q.sum()
        pA_hist.append(q[0])
        common_acts = rng.choice(2, size=G, p=q)
        ga = np.zeros(2)
        for r in [r0, r1]:
            acts = common_acts if coupling == "coupled" else rng.choice(2, size=G, p=q)
            X = r[acts]; mean = X.mean(); s = np.sqrt(((X - mean) ** 2).mean())
            if mode == "perprompt":
                if s <= 0:
                    continue
                w = 1.0 / s
            else:
                w = 1.0
            for a, xx in zip(acts, X):
                score = -q.copy(); score[a] += 1.0
                ga += (xx - mean) * w * score / G
        ga *= 0.5
        with torch.no_grad():
            wA += eta * float(ga[0]) * h
            wB += eta * float(ga[1]) * h
    return np.array(pA_hist), np.array(zdiff_hist)

p("# Qwen3-0.6B feature-head mirror experiment")
p("")
p("Shared prompt, hidden state of Qwen3-0.6B, only the two output-head rows for ' A'/' B' trained.")
p("Rewards r0=(1,0), r1=(0,2), balanced mixture, G=8, eta=0.001, 400 steps, 100 seeds, delta=0.")
p("")
p("Coupled: the same G action samples are used for both reward contexts (the construction of")
p("Theorem 8.8); the per-prompt weighted advantages cancel pathwise, so the logit difference zdiff is exactly constant.")
p("Independent: each context samples its own G actions; the per-prompt drift has zero mean but")
p("non-zero pathwise fluctuations, so zdiff should random-walk around its initial value (mean drift zero).")
p("")
p("| coupling | mode | seeds | mean z(final) | std z(final) | 95% CI (z) | mean z last-100 | mean p_A(final) |")
p("|---|---|---:|---:|---:|---|---:|---:|")
for coupling in ["coupled", "independent"]:
    for mode in ["perprompt", "global"]:
        runs = [run(seed=seed, mode=mode, coupling=coupling) for seed in range(100)]
        zfinals = np.array([z[-1] for _, z in runs])
        zlast = np.array([z[-100:].mean() for _, z in runs])
        pfinals = np.array([h[-1] for h, _ in runs])
        se = zfinals.std() / np.sqrt(len(zfinals)); ci = 1.96 * se
        p(f"| {coupling} | {mode} | 100 | {zfinals.mean():.4f} | {zfinals.std():.4f} | [{zfinals.mean()-ci:.2f}, {zfinals.mean()+ci:.2f}] | {zlast.mean():.4f} | {pfinals.mean():.4f} |")
p("")
p("Expected: coupled per-prompt is exactly constant; independent per-prompt has mean near the")
p("initial value with non-zero seed-to-seed fluctuation; global std moves p_A toward B.")
p("")
with open("qwen_mirror_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote qwen_mirror_results.md")
