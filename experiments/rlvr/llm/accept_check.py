"""FIX_PLAN §3 acceptance: check reward dispersion per class/exemplar.

Criterion: each class should have >=1/3 of prompts with std>0 over 8 samples,
and pass-rate within 0.15-0.85. Run BEFORE launching training.
"""
import os, sys
import numpy as np
import torch
import tasks
import train_llm as T
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/models/Qwen3.5-2B"
NPROMPT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
NPER = 8
MAXNEW_BY_EXP = {"exp1": 160, "exp2": 128, "exp4": 64}

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
m.eval()

@torch.no_grad()
def rewards_for(it, max_new):
    s = T.chat_ids(tok, it["prompt"])
    ids = tok(s, return_tensors="pt").to("cuda")
    out = m.generate(**ids, max_new_tokens=max_new, do_sample=True,
                     temperature=1.0, top_p=1.0,
                     pad_token_id=tok.eos_token_id, num_return_sequences=NPER)
    txts = tok.batch_decode(out[:, ids["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    return [it["verify"](t) for t in txts]

for exp in ["exp1", "exp2", "exp4"]:
    print(f"\n===== {exp} =====", flush=True)
    pool = tasks.build_pool(exp, 1234)
    max_new = MAXNEW_BY_EXP[exp]
    for c in pool["classes"]:
        items = [x for x in pool["items"] if x["cls"] == c][:NPROMPT]
        stds = []
        prs = []
        for it in items:
            rs = rewards_for(it, max_new)
            a = np.array(rs)
            stds.append(a.std())
            # pass rate: >=14 for large-scale math, ==1 for unit/binary
            pr = (a >= 14).mean() if a.max() > 1 else (a == 1).mean()
            prs.append(pr)
            flag = "OK " if (a.std() > 0 and 0.15 <= pr <= 0.85) else "BAD"
            print(f"  [{flag}] {c:10s} {it['id']:16s} mean={a.mean():.2f} "
                  f"std={a.std():.2f} pass={pr:.2f} rewards={[round(float(x),2) for x in rs]}",
                  flush=True)
        good = sum(1 for s in stds if s > 0)
        print(f"  -> {c}: {good}/{len(items)} prompts with std>0, mean_pass={np.mean(prs):.2f}", flush=True)
print("\n[acceptance done]", flush=True)
