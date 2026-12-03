"""Sweep driver: run manifest lines with a process pool (portable, no xargs quirks).

Usage: python3 run_sweep.py manifest.txt OUTDIR [--par N] [--skip-done]
--skip-done: skip runs whose expected output jsonl/json already exists.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed


def expected_file(cmd, outdir):
    """Best-effort output path; run_finished() also globs by prefix so that
    float formatting of --delta (1e-4 vs 0.0001) cannot cause a false miss."""
    def get(name, default=""):
        m = re.search(rf"--{name} ([^ ]+)", cmd)
        return m.group(1) if m else default
    exp = get("exp")
    if "--mode fixed" in cmd:
        return os.path.join(
            outdir,
            f"{exp}_fixed_k{get('kernel','1')}_d{get('delta','0')}_"
            f"G{get('G','16')}_s{get('seed','0')}.json")
    tag = (f"{exp}_{get('arm','perprompt')}_k{get('kernel','1')}_"
           f"d{get('delta','1e-4')}_G{get('G','16')}_{get('opt','sgd')}_"
           f"s{get('seed','0')}")
    rt = get("runtag")
    return os.path.join(outdir, tag + (f"_{rt}" if rt else "") + ".jsonl")


def resolve_file(cmd, outdir):
    """Locate the real output file: exact name first, else prefix glob."""
    f = expected_file(cmd, outdir)
    if os.path.exists(f):
        return f
    base = os.path.basename(f)
    if base.endswith(".json"):
        pat = re.sub(r"_d[0-9][^_]*_", "_d*_", base, count=1)
    else:
        pat = re.sub(r"_d[0-9][^_]*_", "_d*_", base.replace(".jsonl", ""), count=1) + ".jsonl"
    hits = sorted(glob.glob(os.path.join(outdir, pat)))
    return hits[0] if hits else f


def run_finished(cmd, f):
    """A run counts as done only if its file has >= expected step lines."""
    try:
        if f.endswith(".json"):
            return os.path.exists(f) and os.path.getsize(f) > 50
        steps = int(re.search(r"--steps (\d+)", cmd).group(1))
        warm = int(re.search(r"--warm_steps (\d+)", cmd).group(1)
                   ) if re.search(r"--warm_steps (\d+)", cmd) else 0
        last = open(f).readlines()
        return len(last) >= steps + warm
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("outdir")
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.outdir)
    os.makedirs(os.path.join(out, "_logs"), exist_ok=True)
    lines = [l.strip() for l in open(a.manifest) if l.strip()]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    todo = []
    for i, cmd in enumerate(lines):
        cmd = cmd.replace("$OUT", out)
        f = resolve_file(cmd, out)
        if a.skip_done and run_finished(cmd, f):
            continue
        todo.append((i, cmd, f))
    print(f"[sweep] {len(todo)}/{len(lines)} runs -> {out}", flush=True)
    done = 0

    def one(job):
        i, cmd, f = job
        log = open(os.path.join(out, "_logs", f"run_{i:06d}.log"), "w")
        r = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
                           cwd=os.path.dirname(os.path.abspath(__file__)),
                           env=env)
        log.close()
        return i, cmd, r.returncode

    with ThreadPoolExecutor(max_workers=a.par) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for fu in as_completed(futs):
            i, cmd, rc = fu.result()
            done += 1
            if rc != 0:
                with open(os.path.join(out, "_logs", "failures.txt"), "a") as fo:
                    fo.write(f"[FAIL i={i}] {cmd}\n")
            if done % 20 == 0:
                print(f"[sweep] {done}/{len(todo)}", flush=True)
    print(f"[sweep done] {done} runs", flush=True)


if __name__ == "__main__":
    main()
