"""Priority-ordered parallel job dispatcher for PRO 6000 (96 GB VRAM).

Runs Colab-impossible / heavy jobs FIRST (4B LoRA, 2B Full-FT, Exp2b G=32/16,
Exp2a/Exp1 multi-seed, Exp4), and leaves Colab-friendly 0.8B Exp3 for LAST.
Executes stage-by-stage in order so high-priority results land first.
"""
import argparse
import glob
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "/root/autodl-tmp"
OUT = f"{ROOT}/out"
CODE = f"{ROOT}/rlvr/llm"
M08 = f"{ROOT}/models/Qwen3.5-0.8B"
M2 = f"{ROOT}/models/Qwen3.5-2B"
M4 = f"{ROOT}/models/Qwen3.5-4B"
STOP_FILE = f"{ROOT}/STOP_PAR"


def mu_ratio(r):
    return f"{1 / (1 + r):.4f},{r / (1 + r):.4f}"


def build_stages():
    """Returns list of (stage_name, workers, [(name, args, cleanup_ckpt), ...])."""
    e1 = (f"--exp exp1 --model {M2} --lora_r 16 --B 4 --G 8 --steps 45 "
          f"--opt sgd --lr 1.5e-4 --grad_clip 200 --max_new 192 --eval_every 15 "
          f"--eval_n 4 --eval_G 6 --eval_max_new 192 --ckpt_every 45 --dtype bf16 --seq_chunk 4")
    e2 = (f"--exp exp2 --model {M2} --lora_r 16 --B 4 --G 8 --steps 45 "
          f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 "
          f"--eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 45 --dtype bf16 --seq_chunk 4")
    mu012 = mu_ratio(0.12)

    stages = []

    # Stage 1 (Colab-impossible FIRST): Qwen3.5-4B LoRA SGD (par=2)
    s1 = []
    for arm in ["perprompt", "drgrpo", "globalstd", "hybrid"]:
        s1.append((f"e1_4B_sgd_{arm}_s0",
                   f"--exp exp1 --model {M4} --lora_r 16 --B 3 --G 8 --steps 45 "
                   f"--opt sgd --lr 1.5e-4 --grad_clip 200 --max_new 192 --eval_every 15 "
                   f"--eval_n 4 --eval_G 6 --eval_max_new 192 --ckpt_every 45 "
                   f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu 0.55,0.33,0.12 --seed 0", False))
    for arm in ["perprompt", "drgrpo"]:
        s1.append((f"e1_4B_sgd_{arm}_s1",
                   f"--exp exp1 --model {M4} --lora_r 16 --B 3 --G 8 --steps 45 "
                   f"--opt sgd --lr 1.5e-4 --grad_clip 200 --max_new 192 --eval_every 15 "
                   f"--eval_n 4 --eval_G 6 --eval_max_new 192 --ckpt_every 45 "
                   f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu 0.55,0.33,0.12 --seed 1", False))
    for r in [0.10, 0.15]:
        for arm in ["perprompt", "drgrpo"]:
            s1.append((f"e2_4B_sgd_{arm}_r{r:.2f}_s0",
                       f"--exp exp2 --model {M4} --lora_r 16 --B 4 --G 8 --steps 45 "
                       f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 "
                       f"--eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 45 "
                       f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu {mu_ratio(r)} --seed 0", False))
    stages.append(("S1_4B_LoRA_SGD", 2, s1))

    # Stage 2 (Colab-impossible): Qwen3.5-2B Full-FT SGD (solo) + 4B Exp2v2
    s2 = []
    for arm in ["perprompt", "drgrpo", "globalstd"]:
        s2.append((f"e1_2Bfull_sgd_{arm}_s0",
                   f"--exp exp1 --model {M2} --full_ft --B 4 --G 8 --steps 45 "
                   f"--opt sgd --lr 2e-4 --grad_clip 500 --max_new 192 --eval_every 15 "
                   f"--eval_n 4 --eval_G 6 --eval_max_new 192 --ckpt_every 999 "
                   f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu 0.55,0.33,0.12 --seed 0", True))
    for arm in ["perprompt", "drgrpo"]:
        s2.append((f"e2_2Bfull_sgd_{arm}_s0",
                   f"--exp exp2 --model {M2} --full_ft --B 4 --G 8 --steps 45 "
                   f"--opt sgd --lr 5e-4 --grad_clip 500 --max_new 160 --eval_every 15 "
                   f"--eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 999 "
                   f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu {mu012} --seed 0", True))
    stages.append(("S2a_2B_FullFT_SGD", 1, s2))
    stages.append(("S2b_4B_Exp2v2", 2, [
        (f"e2v2_4B_sgd_{arm}_r{r:.2f}_s0",
         f"--exp exp2 --model {M4} --lora_r 16 --B 4 --G 8 --steps 45 "
         f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 "
         f"--eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 45 "
         f"--dtype bf16 --seq_chunk 2 --arm {arm} --mu {mu_ratio(r)} --seed 0", False)
        for r in [0.12, 0.18] for arm in ["perprompt", "drgrpo"]
    ]))

    # Stage 3 (Exp2b G-scan): fast G=4,8 canary first (~8m), then heavy G=16 (par=2) & G=32 (par=1)
    stages.append(("S3a_Exp2b_G4_8", 3, [
        (f"e2b_sgd_G{G}_{arm}_s{s}",
         f"--exp exp2 --model {M2} --lora_r 16 --B 4 --G {G} --steps 45 "
         f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 --eval_n 4 --eval_G 6 "
         f"--eval_max_new 160 --ckpt_every 45 --dtype bf16 --seq_chunk 4 "
         f"--arm {arm} --mu {mu012} --seed {s}", False)
        for s in [0, 1] for G in [4, 8] for arm in ["perprompt", "drgrpo"]
    ]))
    stages.append(("S3b_Exp2b_G16", 2, [
        (f"e2b_sgd_G16_{arm}_s{s}",
         f"--exp exp2 --model {M2} --lora_r 16 --B 4 --G 16 --steps 45 "
         f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 --eval_n 4 --eval_G 6 "
         f"--eval_max_new 160 --ckpt_every 45 --dtype bf16 --seq_chunk 4 "
         f"--arm {arm} --mu {mu012} --seed {s}", False)
        for s in [0, 1] for arm in ["perprompt", "drgrpo"]
    ]))
    stages.append(("S3c_Exp2b_G32", 1, [
        (f"e2b_sgd_G32_{arm}_s{s}",
         f"--exp exp2 --model {M2} --lora_r 16 --B 4 --G 32 --steps 45 "
         f"--opt sgd --lr 5e-4 --grad_clip 200 --max_new 160 --eval_every 15 --eval_n 4 --eval_G 6 "
         f"--eval_max_new 160 --ckpt_every 45 --dtype bf16 --seq_chunk 4 "
         f"--arm {arm} --mu {mu012} --seed {s}", False)
        for s in [0, 1] for arm in ["perprompt", "drgrpo"]
    ]))

    # Stage 4: Exp1 (4 arms x 3 seeds + safe control) & Exp2a r-scan x 3 seeds + warm-start
    s4 = []
    for arm in ["perprompt", "drgrpo", "globalstd", "hybrid"]:
        for s in [0, 1, 2]:
            s4.append((f"e1_sgd_s{s}_{arm}", f"{e1} --arm {arm} --mu 0.55,0.33,0.12 --seed {s}", False))
    for arm in ["perprompt", "drgrpo"]:
        s4.append((f"e1safe_sgd_s0_{arm}", f"{e1} --arm {arm} --mu 0.2,0.2,0.6 --seed 0", False))
    for r in [0.08, 0.12, 0.18, 0.25]:
        for s in [0, 1, 2]:
            for arm in ["perprompt", "drgrpo", "globalstd"]:
                s4.append((f"e2a_sgd_s{s}_{arm}_r{r:.2f}", f"{e2} --arm {arm} --mu {mu_ratio(r)} --seed {s}", False))
    for arm in ["perprompt", "drgrpo"]:
        s4.append((f"e2warm_sgd_s0_{arm}",
                   f"{e2} --warm_arm drgrpo --warm_steps 15 --steps 35 --arm {arm} --mu {mu012} --seed 0",
                   False))
    stages.append(("S4_Exp1_Exp2a_multiseed", 3, s4))

    # Stage 5: Exp4 (2B, max_new=64)
    stages.append(("S5a_Exp4_G16", 4, [
        (f"e4_G16_{arm}_{opt}_s{s}",
         f"--exp exp4 --model {M2} --lora_r 16 --B 4 --G 16 --steps 60 "
         f"--lr {'1e-5' if opt == 'adamw' else '5e-4'} --grad_clip 200 --opt {opt} --max_new 64 "
         f"--eval_every 20 --eval_n 4 --eval_G 4 --eval_max_new 64 --ckpt_every 60 "
         f"--dtype bf16 --seq_chunk 4 --arm {arm} --mu 0.5,0.5 --seed {s}", False)
        for opt, seeds in [("sgd", range(4)), ("adamw", range(2))]
        for s in seeds for arm in ["perprompt", "popema"]
    ]))
    stages.append(("S5b_Exp4_G4", 6, [
        (f"e4_G4_{arm}_{opt}_s{s}",
         f"--exp exp4 --model {M2} --lora_r 16 --B 4 --G 4 --steps 60 "
         f"--lr {'1e-5' if opt == 'adamw' else '5e-4'} --grad_clip 200 --opt {opt} --max_new 64 "
         f"--eval_every 20 --eval_n 4 --eval_G 4 --eval_max_new 64 --ckpt_every 60 "
         f"--dtype bf16 --seq_chunk 4 --arm {arm} --mu 0.5,0.5 --seed {s}", False)
        for opt, seeds in [("sgd", range(4)), ("adamw", range(2))]
        for s in seeds for arm in ["perprompt", "popema"]
    ]))

    # Stage 6 (Colab-friendly, LAST): Exp3 0.8B smoothing kernel
    stages.append(("S6_Exp3_08B", 6, [
        (f"e3_08B_sgd_k{k}_d{d}_G{G}_s{s}",
         f"--exp exp1 --model {M08} --lora_r 16 --B 3 --G {G} --steps 40 "
         f"--opt sgd --lr 1.5e-4 --grad_clip 200 --max_new 128 --eval_every 20 --eval_n 3 --eval_G 4 "
         f"--eval_max_new 128 --ckpt_every 40 --dtype bf16 --seq_chunk 2 "
         f"--arm perprompt --kernel {k} --delta {d} --mu 0.55,0.33,0.12 --seed {s}", False)
        for s in [0, 1, 2] for G in [4, 16] for k in [1, 2]
        for d in ["1e-1", "3e-2", "1e-2", "3e-3", "1e-3", "1e-4"]
    ]))
    return stages


def is_running(name):
    r = subprocess.run(["pgrep", "-f", f"/out/{name} "], capture_output=True)
    return r.returncode == 0


def expected_steps(args):
    m_s = re.search(r"--steps (\d+)", args)
    m_w = re.search(r"--warm_steps (\d+)", args)
    return (int(m_s.group(1)) if m_s else 0) + (int(m_w.group(1)) if m_w else 0)


def jsonl_lines(d):
    fs = glob.glob(os.path.join(d, "*.jsonl"))
    return sum(len(open(f).readlines()) for f in fs)


def run_one(job):
    name, args, cleanup_ckpt = job
    if os.path.exists(STOP_FILE):
        return name, "STOPPED"
    if "_4B_" in name and not os.path.exists(f"{M4}/tokenizer.json"):
        return name, "SKIP_NO_4B"
    d = os.path.join(OUT, name)
    if os.path.exists(os.path.join(d, "RUN_DONE")):
        return name, "SKIP_DONE"
    if is_running(name):
        print(f"=== [{time.strftime('%H:%M:%S')}] WAIT_LIVE {name}", flush=True)
        while is_running(name):
            time.sleep(10)
        if os.path.exists(os.path.join(d, "RUN_DONE")) or jsonl_lines(d) >= expected_steps(args):
            open(os.path.join(d, "RUN_DONE"), "w").close()
            print(f"=== [{time.strftime('%H:%M:%S')}] DONE_LIVE {name}", flush=True)
            return name, "DONE_LIVE"
    os.makedirs(d, exist_ok=True)
    print(f"=== [{time.strftime('%H:%M:%S')}] START {name}", flush=True)
    cmd = f"python train_llm.py --out {d} --resume {args}"
    env = dict(os.environ,
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               TOKENIZERS_PARALLELISM="false")
    with open(os.path.join(d, "train.log"), "a") as lf:
        rc = subprocess.run(cmd, shell=True, cwd=CODE, stdout=lf,
                            stderr=subprocess.STDOUT, env=env).returncode
    if rc == 0:
        open(os.path.join(d, "RUN_DONE"), "w").close()
        if cleanup_ckpt:
            ck = os.path.join(d, "ckpt_latest.pt")
            if os.path.exists(ck):
                os.remove(ck)
        print(f"=== [{time.strftime('%H:%M:%S')}] DONE {name}", flush=True)
        return name, "DONE"
    print(f"=== [{time.strftime('%H:%M:%S')}] FAIL({rc}) {name}", flush=True)
    return name, f"FAIL({rc})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_stage", default="", help="stop after this stage name prefix")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    stages = build_stages()
    total = sum(len(jobs) for _, _, jobs in stages)
    print(f"[par_queue] stages={len(stages)} total_jobs={total}", flush=True)
    for sname, workers, jobs in stages:
        if os.path.exists(STOP_FILE):
            break
        print(f"--- [{time.strftime('%H:%M:%S')}] STAGE {sname} ({len(jobs)} jobs, par={workers}) ---", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fu in as_completed(futs):
                fu.result()
        if args.max_stage and sname.startswith(args.max_stage):
            print(f"--- stopped at max_stage={args.max_stage} ---", flush=True)
            break
    if not os.path.exists(STOP_FILE) and not args.max_stage:
        open(f"{ROOT}/QUEUE_DONE", "w").close()
    print(f"=== PAR QUEUE FINISHED {time.strftime('%Y-%m-%d %H:%M:%S')} ===", flush=True)


if __name__ == "__main__":
    main()
