#!/usr/bin/env python3
"""Qwen3-0.6B full-backprop RLVR mirror experiment.

Unlike the head-only scripts, this updates all transformer parameters with a
full policy-gradient backward pass.  Shared prompt, two actions " A"/" B",
mirror rewards r0=(1,0), r1=(0,2); coupled and independent sampling.
"""
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PATH = "/home/ithea/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
OUT = []
def p(s=""):
    OUT.append(s)

tok = AutoTokenizer.from_pretrained(PATH)
prompt = "Answer A or B. Question: Which option is better? Answer:"
ids = tok(prompt, return_tensors="pt")
idA = tok.encode(" A", add_special_tokens=False)[0]
idB = tok.encode(" B", add_special_tokens=False)[0]
r0 = np.array([1.0, 0.0]); r1 = np.array([0.0, 2.0])

def fresh_model():
    m = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32)
    m.train()
    return m

def run(seed=0, mode="perprompt", coupling="coupled", steps=20, G=8, lr=1e-5, delta=0.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = fresh_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    pA_hist = []
    for _ in range(steps):
        out = model(**ids)
        logits = out.logits[0, -1]
        logits2 = torch.stack([logits[idA], logits[idB]])
        logp = torch.log_softmax(logits2, dim=-1)
        q = torch.softmax(logits2, dim=-1).detach().numpy().astype(np.float64)
        q = q / q.sum()
        pA_hist.append(float(q[0]))
        acts0 = rng.choice(2, size=G, p=q)
        loss = torch.zeros(())
        for r in [r0, r1]:
            acts = acts0 if coupling == "coupled" else rng.choice(2, size=G, p=q)
            X = r[acts]; mean = X.mean(); s = np.sqrt(((X - mean) ** 2).mean())
            if mode == "perprompt":
                if s <= 0:
                    continue
                w = 1.0 / s
            else:
                w = 1.0
            adv = torch.tensor((X - mean) * w, dtype=torch.float32)
            loss = loss - (adv * logp[torch.tensor(acts)]).sum() / G
        loss = 0.5 * loss
        if not loss.requires_grad:
            opt.zero_grad(); continue
        opt.zero_grad(); loss.backward(); opt.step()
    return np.array(pA_hist)

p("# Qwen3-0.6B full-backprop RLVR mirror experiment")
p("")
p("Full transformer policy-gradient update (not head-only). Shared prompt, two actions A/B,")
p("mirror rewards r0=(1,0), r1=(0,2), G=8, SGD lr=1e-5, 20 steps, 2 seeds, delta=0.")
p("p_A(t) is recorded BEFORE the update at step t (so p_A(19) is after 19 updates).")
p("")
p("| coupling | mode | seed | p_A(0) | p_A(5) | p_A(10) | p_A(19) |")
p("|---|---|---:|---:|---:|---:|---:|")
for coupling in ["coupled", "independent"]:
    for mode in ["perprompt", "global"]:
        for seed in range(2):
            h = run(seed=seed, mode=mode, coupling=coupling)
            p(f"| {coupling} | {mode} | {seed} | {h[0]:.4f} | {h[5]:.4f} | {h[10]:.4f} | {h[19]:.4f} |")
p("")
p("Expected: coupled per-prompt p_A constant (pathwise cancellation, zero gradient);")
p("global-std moves p_A toward B; independent per-prompt fluctuates with zero mean drift.")
p("")
with open("qwen_fullrlvr_results.md", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("wrote qwen_fullrlvr_results.md")
