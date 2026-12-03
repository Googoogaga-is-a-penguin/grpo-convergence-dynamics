"""LLM RLVR trainer for Exp 1/2/4 (Qwen3.5 LoRA, headless Colab-ready).

Single-file trainer implementing the four algorithm arms of
EXPERIMENT_PLAN.md on a frozen-base + manual-LoRA model, with:
  * JSONL per-step logging (unified schema, mergeable across machines)
  * --resume full checkpoint (LoRA + optimizer + RNG + step)
  * online sign-law diagnostics every --eval_every steps:
      per-class raw PG vectors g_q over a fixed eval set ->
      cosine matrix M_t, Q_hat_t = kappa * mu' D_{1/s_hat} M mu, cos_t

Usage:
  python train_llm.py --exp exp1 --arm perprompt --model <path-or-repo> \
      --lora_r 16 --mu 0.5,0.3,0.2 --B 8 --G 16 --steps 200 \
      --lr 1e-5 --max_new 192 --out out/exp1/ --seed 0
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import types

# Block fla's optional gluon backends that fail on triton 3.4 (missing language.extra)
# so transformers loads native Triton chunk_gated_delta_rule / fused_recurrent kernels.
for _m in ("fla.modules.fused_cross_entropy.gluon",
           "fla.modules.causal_conv1d.backends.gluon"):
    sys.modules.setdefault(_m, types.ModuleType("dummy"))

import numpy as np
import torch
import torch.nn as nn

import tasks as tasklib


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear: y = base(x) + drop(x) @ A^T @ B^T * alpha/r."""

    def __init__(self, base: nn.Linear, r, alpha, seed):
        super().__init__()
        self.base = base
        for p_ in self.base.parameters():
            p_.requires_grad_(False)
        d_in, d_out = base.in_features, base.out_features
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(r, d_in, generator=g) * (1.0 / math.sqrt(r))
        b = torch.zeros(d_out, r)
        # adapters in fp32 for stable optimization, cast in forward
        self.A = nn.Parameter(a.to(base.weight.device, torch.float32))
        self.B = nn.Parameter(b.to(base.weight.device, torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        d = (x.float() @ self.A.t() @ self.B.t()) * self.scale
        return self.base(x) + d.to(x.dtype)


def inject_lora(model, r, alpha, targets, seed=0, exclude=("lm_head", "embed")):
    """Freeze the whole model, then wrap every nn.Linear whose name contains
    a target substring in a LoRALinear."""
    for p_ in model.parameters():
        p_.requires_grad_(False)
    n = 0
    for mod_name, mod in list(model.named_modules()):
        if any(e in mod_name for e in exclude):
            continue
        for attr, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear) \
                    and any(t in f"{mod_name}.{attr}" for t in targets):
                setattr(mod, attr, LoRALinear(child, r, alpha, seed + n))
                n += 1
    return n


def lora_params(model):
    return [p for n, p in model.named_parameters() if p.requires_grad]


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters()
            if p.requires_grad}


def load_lora_state(model, sd):
    named = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            named[k].copy_(v.to(named[k].device, named[k].dtype))


def patch_conv_fp32(model):
    """bf16 conv1d has no kernel on sm75 (T4). Cast the depthwise conv1d
    weights (3-dim parameters inside linear_attn) to fp32 so
    causal_conv1d_fn's F.conv1d fallback runs in fp32."""
    n = 0
    for name, p_ in model.named_parameters():
        if "conv1d" in name and p_.dim() == 3:
            p_.data = p_.data.float()
            n += 1
    return n


# ------------------------------------------------------------------ utils
def chat_ids(tok, prompt, think=False):
    try:
        s = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True,
                                    enable_thinking=think)
    except TypeError:
        s = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True)
    return s


def generate_batch(model, tok, prompts, G, max_new, temperature, top_p, rng_seeds):
    """Generate G samples per prompt. Returns list-of-lists of response texts
    plus the padded id tensor and response mask for logprob recomputation."""
    texts = [chat_ids(tok, p) for p in prompts]
    expanded = [t for t in texts for _ in range(G)]
    old_side = tok.padding_side
    tok.padding_side = "left"
    enc = tok(expanded, return_tensors="pt", padding=True).to(model.device)
    tok.padding_side = old_side
    gen_kwargs = dict(max_new_tokens=max_new, do_sample=True,
                      temperature=temperature, top_p=top_p,
                      pad_token_id=tok.eos_token_id)
    if rng_seeds is not None:
        gen_kwargs["seed"] = rng_seeds
    was_train = model.training
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc:
        model.gradient_checkpointing_disable()
    old_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    model.eval()
    try:
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
    finally:
        if old_cache is not None:
            model.config.use_cache = old_cache
        if was_gc:
            model.gradient_checkpointing_enable()
        if was_train:
            model.train()
    resp = out[:, enc["input_ids"].shape[1]:]
    return enc, resp


def seq_logprobs(model, tok, enc, resp, chunk=8, t_chunk=8):
    """Per-seq mean logprob over response tokens, computed in sequence chunks
    to bound peak memory (full-vocab logits are huge)."""
    ids = torch.cat([enc["input_ids"], resp], dim=1)
    att = torch.cat([enc["attention_mask"],
                     torch.ones_like(resp)], dim=1)
    n = ids.shape[0]
    plen = enc["input_ids"].shape[1]
    lps, masks = [], []
    for i in range(0, n, chunk):
        # last hidden states instead of full logits to bound vocab memory:
        # lp_t = h_t . W_emb[tgt_t] - logsumexp(h_t @ W_emb^T)
        hidden = model.model(input_ids=ids[i:i + chunk],
                             attention_mask=att[i:i + chunk]).last_hidden_state
        hs = hidden[:, plen - 1:-1].float()          # (b, T, d)
        tgt = resp[i:i + chunk]
        emb = model.get_output_embeddings().weight   # (V, d) in model dtype
        T = hs.shape[1]

        def lp_chunk(h, tg, e):
            logits = h @ e.float().t()               # (b, t, V)
            return torch.log_softmax(logits, -1).gather(
                -1, tg.clamp(min=0).unsqueeze(-1)).squeeze(-1)

        tok_lp = []
        for t0 in range(0, T, t_chunk):
            h = hs[:, t0:t0 + t_chunk]               # (b, t, d)
            tg = tgt[:, t0:t0 + t_chunk]
            if hs.requires_grad:
                lp = torch.utils.checkpoint.checkpoint(
                    lp_chunk, h, tg, emb, use_reentrant=False)
            else:
                lp = lp_chunk(h, tg, emb)
            tok_lp.append(lp)
        tok_lp = torch.cat(tok_lp, 1)
        is_eos = (tgt == tok.eos_token_id) | (tgt == tok.pad_token_id)
        after_eos = is_eos.long().cumsum(-1) - is_eos.long()
        mask = ~(after_eos.bool())
        # Fixed-constant normalization avoids 1/T_i length bias across short vs CoT tasks.
        lps.append((tok_lp * mask).sum(-1) / 64.0)
        masks.append(mask)
    return torch.cat(lps), torch.cat(masks)


def adv_weights(r, arm, delta, s_glob, lam=0.5, kernel=1, pop_ema=None):
    """Same semantics as synth/common.advantage_weights on np array r."""
    r = np.asarray(r, dtype=np.float64)
    mean = r.mean(); s = r.std()
    x = r - mean
    if arm == "drgrpo":
        return x, s, False
    if arm == "globalstd":
        return x / max(s_glob, 1e-12), s, s_glob is None
    if arm == "popema":
        if s <= 0:
            return x, s, True
        return x / max(pop_ema or s, 1e-12), s, False
    if arm == "hybrid":
        w = lam / (s + delta) + (1 - lam) / max(s_glob or 1.0, 1e-12)
        return x * w, s, s <= 0 and delta <= 0
    if s <= 0:
        return x, s, True
    w = 1.0 / (s + delta) if kernel == 1 else 1.0 / math.sqrt(s * s + delta * delta)
    return x * w, s, False


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["exp1", "exp2", "exp4"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="perprompt",
                    choices=["perprompt", "drgrpo", "globalstd", "hybrid", "popema"])
    ap.add_argument("--kernel", type=int, default=1)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.98)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=float, default=32)
    ap.add_argument("--lora_targets",
                    default="q_proj,k_proj,v_proj,o_proj,in_proj,out_proj")
    ap.add_argument("--full_ft", action="store_true",
                    help="train all model parameters instead of LoRA")
    ap.add_argument("--seq_chunk", type=int, default=4,
                    help="sequence chunk size in seq_logprobs")
    ap.add_argument("--mu", default="0.5,0.3,0.2")
    ap.add_argument("--B", type=int, default=8, help="prompts per step")
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--opt", default="adamw", choices=["sgd", "adamw"])
    ap.add_argument("--max_new", type=int, default=192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_n", type=int, default=8, help="eval prompts/class")
    ap.add_argument("--eval_G", type=int, default=8)
    ap.add_argument("--eval_max_new", type=int, default=192)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_seed", type=int, default=1234)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--warm_arm", default="")
    ap.add_argument("--warm_steps", type=int, default=0)
    ap.add_argument("--init_ckpt", default="", help="load LoRA weights at start")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="", choices=["", "cpu", "cuda"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mu = np.array([float(x) for x in args.mu.split(",")]); mu /= mu.sum()
    cfg = {k: v for k, v in vars(args).items() if k != "resume"}
    cfg["config_hash"] = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dt = dict(bf16=torch.bfloat16, fp16=torch.float16,
              fp32=torch.float32)[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt).to(device)
    if args.dtype != "fp32":
        sm = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
        if sm < 8:
            print(f"[init] conv1d->fp32 patched: {patch_conv_fp32(model)}")
        else:
            print(f"[init] sm{sm}>=80, conv1d kept in bf16 (no patch)")
    if args.full_ft:
        for p_ in model.parameters():
            p_.requires_grad_(True)
        model.gradient_checkpointing_enable()
        model.train()
        print(f"[init] full_ft params={sum(p.numel() for p in lora_params(model))/1e6:.2f}M", flush=True)
    else:
        n_lora = inject_lora(model, args.lora_r, args.lora_alpha,
                             args.lora_targets.split(","), seed=args.seed)
        model.gradient_checkpointing_enable()
        model.train()
        print(f"[init] lora modules={n_lora} params={sum(p.numel() for p in lora_params(model))/1e6:.2f}M", flush=True)

    opt = (torch.optim.SGD(lora_params(model), lr=args.lr) if args.opt == "sgd"
           else torch.optim.AdamW(lora_params(model), lr=args.lr, weight_decay=0.0))

    pool = tasklib.build_pool(args.exp, args.pool_seed)
    classes = pool["classes"]
    items_by_cls = {c: [it for it in pool["items"] if it["cls"] == c]
                    for c in classes}
    assert len(classes) == len(mu), f"mu has {len(mu)} but pool has {len(classes)} classes"
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # fixed eval prompts per class
    eval_items = {c: items_by_cls[c][:args.eval_n] for c in classes}

    s_glob = None
    sig_ema = {c: None for c in classes}
    pop_ema = {c: None for c in classes}
    start_step = 0
    ckpt_path = os.path.join(args.out, "ckpt_latest.pt")
    log_path = os.path.join(
        args.out, f"{args.exp}_{args.arm}_G{args.G}_s{args.seed}.jsonl")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        load_lora_state(model, ck["lora"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        s_glob = ck["s_glob"]; sig_ema = ck["sig_ema"]
        pop_ema = ck.get("pop_ema", pop_ema)
        rng.setstate(ck["rng"]); np_rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        if os.path.exists(log_path):
            kept = []
            for line in open(log_path):
                try:
                    if json.loads(line).get("step", -1) < start_step:
                        kept.append(line)
                except Exception:
                    pass
            with open(log_path, "w") as f_:
                f_.writelines(kept)
        print(f"[resume] from step {start_step}", flush=True)
    elif args.init_ckpt and os.path.exists(args.init_ckpt):
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        load_lora_state(model, ck["lora"])
        print(f"[init_ckpt] loaded {args.init_ckpt}", flush=True)

    log = open(log_path, "a", buffering=1)
    t0 = time.time()

    def sample_batch():
        """B prompts split across classes: guarantee >=1/class when B>=K so no
        class is starved; otherwise sample stochastically from mu."""
        K = len(classes)
        if args.B >= K:
            bq = np.ones(K, dtype=int)
            rem = args.B - K
            if rem > 0:
                want = np.maximum(mu * args.B - 1.0, 0.0)
                if want.sum() > 0:
                    want = want * (rem / want.sum())
                else:
                    want = mu * rem
                extra = np.floor(want).astype(int)
                bq += extra
                left = rem - int(extra.sum())
                for i in np.argsort(-(want - extra))[:left]:
                    bq[i] += 1
        else:
            bq = np.zeros(K, dtype=int)
            for q in rng.choices(range(K), weights=mu.tolist(), k=args.B):
                bq[q] += 1
        batch = []  # list of (class_idx, item)
        for q, n in enumerate(bq):
            for _ in range(n):
                batch.append((q, rng.choice(items_by_cls[classes[q]])))
        return batch, bq

    def gen_and_score(picked, G, max_new):
        """picked: list of (q, item). Returns texts, rewards (n,G), enc, resp."""
        prompts = [it["prompt"] for _, it in picked]
        enc, resp = generate_batch(model, tok, prompts, G, max_new,
                                   args.temperature, args.top_p, None)
        texts = tok.batch_decode(resp, skip_special_tokens=True)
        n = len(picked)
        rewards = np.zeros((n, G))
        for i, (q, it) in enumerate(picked):
            for j in range(G):
                rewards[i, j] = it["verify"](texts[i * G + j])
        return texts, rewards, enc, resp

    def class_grads(eval_mode=True):
        """Per-class unnormalized PG vectors on fixed eval set."""
        gq = []
        eval_Jq = {}
        for q, c in enumerate(classes):
            picked = [(q, it) for it in eval_items[c]]
            _, rewards, enc, resp = gen_and_score(picked, args.eval_G,
                                                args.eval_max_new)
            eval_Jq[c] = float(rewards.mean())
            advs = rewards - rewards.mean(axis=1, keepdims=True)
            lp, mask = seq_logprobs(model, tok, enc, resp, chunk=4, t_chunk=4)
            G_ = args.eval_G
            lp_g = lp.reshape(len(picked), G_)
            loss = -(torch.tensor(advs.reshape(-1), dtype=torch.float32,
                                  device=lp.device) * lp).mean()
            g = torch.autograd.grad(loss, lora_params(model), retain_graph=False)
            gq.append(torch.cat([-x.reshape(-1).float().cpu() for x in g]))
            del lp, loss, g
            torch.cuda.empty_cache()
            sig_ema[c] = (rewards.std() if sig_ema[c] is None else
                          math.sqrt(args.beta * sig_ema[c] ** 2 +
                                    (1 - args.beta) * rewards.std() ** 2))
        M = torch.stack(gq)
        Gram = M @ M.t()
        norms = M.norm(dim=1)
        Mm = Gram / (norms[:, None] * norms[None, :]).clamp(min=1e-12)
        D = torch.diag(1.0 / torch.clamp(
            torch.tensor([sig_ema[c] or 1.0 for c in classes]), min=1e-12))
        mu_t = torch.tensor(mu, dtype=torch.float32)
        Qhat = float(mu_t @ Gram.float() @ D.float() @ mu_t)
        gJ = sum(float(mu_t[q]) * gq[q] for q in range(len(classes)))
        ghat = sum(float(mu_t[q]) * gq[q] / max(sig_ema[classes[q]] or 1.0, 1e-12)
                   for q in range(len(classes)))
        cos_t = float((gJ * ghat).sum() /
                      (gJ.norm() * ghat.norm()).clamp(min=1e-30))
        return Qhat, cos_t, Mm.tolist(), eval_Jq

    for step in range(start_step, args.steps + args.warm_steps):
        arm = args.warm_arm if (args.warm_arm and step < args.warm_steps) else args.arm
        picked, bq = sample_batch()
        texts, rewards, enc, resp = gen_and_score(picked, args.G, args.max_new)

        # update global EMA std (mu-weighted over classes present) & per-class pop_ema
        if args.B >= len(classes):
            ws = np.array([mu[q] / (bq[q] * args.G) for q, _ in picked for _ in range(args.G)])
            ws /= ws.sum()
            r_flat = rewards.reshape(-1)
            rm = float((ws * r_flat).sum())
            v = float((ws * (r_flat - rm) ** 2).sum())
        else:
            v = float(rewards.var())
        s_glob = math.sqrt(v) if s_glob is None else math.sqrt(
            args.beta * s_glob ** 2 + (1 - args.beta) * v)
        for q, c in enumerate(classes):
            cls_rs = [rewards[i] for i, (qi, _) in enumerate(picked) if qi == q]
            if cls_rs:
                sq_b = float(np.mean([r.std() for r in cls_rs]))
                pop_ema[c] = sq_b if pop_ema[c] is None else math.sqrt(
                    args.beta * pop_ema[c] ** 2 + (1 - args.beta) * sq_b ** 2)

        # advantages per prompt row
        s_q_step = {c: [] for c in classes}
        all_same = 0
        adv = np.zeros_like(rewards)
        for i, (q, it) in enumerate(picked):
            a, s, sk = adv_weights(rewards[i], arm, args.delta, s_glob,
                                   args.lam, args.kernel, pop_ema[classes[q]])
            s_q_step[classes[q]].append(float(s))
            all_same += int(sk or s <= 0)
            adv[i] = a
        # token-level GRPO loss: unbiased sum_q mu_q * E[A_q * logpi_q]
        if np.any(adv):
            lp, mask = seq_logprobs(model, tok, enc, resp, chunk=args.seq_chunk)
            loss = torch.zeros((), device=lp.device, dtype=torch.float32)
            for i, (q, it) in enumerate(picked):
                seg = lp[i * args.G:(i + 1) * args.G]
                w = torch.tensor(adv[i], dtype=torch.float32, device=lp.device)
                wt = (float(mu[q]) / int(bq[q])) if args.B >= len(classes) else (1.0 / len(picked))
                loss = loss - wt * (w * seg).mean()
            if loss.requires_grad:
                opt.zero_grad(); loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(lora_params(model), args.grad_clip)
                opt.step()

        J_q = {c: (float(np.mean([rewards[i].mean() for i, (q, _) in
                                  enumerate(picked) if classes[q] == c]))
                   if bq[qi] > 0 else None)
               for qi, c in enumerate(classes)}
        valid_q = [q for q in range(len(classes)) if J_q[classes[q]] is not None]
        w_sum = sum(mu[q] for q in valid_q) or 1.0
        rec = dict(step=step, seed=args.seed, config_hash=cfg["config_hash"],
                   arm=arm, J_t=float(sum(mu[q] * J_q[classes[q]] for q in valid_q) / w_sum),
                   J_q=J_q,
                   s_q={c: float(np.mean(s_q_step[c])) if s_q_step[c] else 0.0
                        for c in classes},
                   s_glob=float(s_glob or 0.0),
                   all_same_frac=all_same / max(len(picked), 1),
                   bq=bq.tolist(), wall_t=round(time.time() - t0, 2))
        if step % args.eval_every == 0 or step == args.steps + args.warm_steps - 1:
            Qhat, cos_t, Mm, eval_Jq = class_grads()
            eval_J = float(sum(float(mu[q]) * eval_Jq[c] for q, c in enumerate(classes)))
            rec.update(Q_hat_t=Qhat, cos_t=cos_t, eval_J=eval_J, eval_J_q=eval_Jq,
                       M_t=[[round(x, 4) for x in row] for row in Mm])
        log.write(json.dumps(rec) + "\n")
        print(f"[{args.exp}/{arm}/s{args.seed}] step {step} "
              f"J={rec['J_t']:.3f} allsame={rec['all_same_frac']:.2f}",
              flush=True)

        if (step + 1) % args.ckpt_every == 0 or step == args.steps + args.warm_steps - 1:
            ck = dict(lora=lora_state(model), opt=opt.state_dict(), step=step,
                      s_glob=s_glob, sig_ema=sig_ema, pop_ema=pop_ema,
                      rng=rng.getstate(),
                      np_rng=np_rng.bit_generator.state,
                      torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                      cfg=cfg)
            torch.save(ck, ckpt_path)
    log.close()
    print("[done]", log_path, flush=True)


if __name__ == "__main__":
    main()
