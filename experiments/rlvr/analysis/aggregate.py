"""Aggregate RLVR sweep JSONL into per-experiment summary tables + matplotlib figs.

Usage:
  python3 aggregate.py OUTDIR [--save PREFIX]
Reads every *.jsonl / exp*_fixed_*.json under OUTDIR (recursively), groups by
exp/arm/config, computes mean +/- 95% bootstrap CI across seeds, writes
summary.json + PNG figures next to --save prefix.
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np


def load_jsonl(outdir):
    runs = defaultdict(list)  # key -> list of step dicts (one per seed)
    for f in glob.glob(os.path.join(outdir, "**", "*.jsonl"), recursive=True):
        steps = [json.loads(l) for l in open(f)]
        if not steps:
            continue
        cfg = steps[0].get("config_hash", os.path.basename(f))
        runs[f].append(steps)
    fixed = []
    for f in glob.glob(os.path.join(outdir, "**", "*_fixed_*.json"), recursive=True):
        fixed.append(json.load(open(f)))
    return runs, fixed


def boot_ci(vals, n_boot=2000, seed=0):
    """95% percentile bootstrap CI of the mean."""
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return float(np.mean(v)), float(np.mean(v))
    rng = np.random.default_rng(seed)
    m = rng.integers(0, len(v), size=(n_boot, len(v))).mean(axis=1) \
        if False else rng.choice(v, size=(n_boot, len(v))).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def curve_ci(run_steps_list, key, idx=None):
    """For a metric that is scalar (or list element idx) per step, compute
    mean and CI band across runs (assumes equal step grids)."""
    n = min(len(r) for r in run_steps_list)
    mat = []
    for r in run_steps_list:
        col = []
        for s in r[:n]:
            v = s.get(key)
            if v is None:
                col.append(np.nan)
            elif idx is not None:
                col.append(v[idx] if idx < len(v) else np.nan)
            else:
                col.append(v)
        mat.append(col)
    mat = np.array(mat, dtype=float)  # (n_runs, n_steps)
    mean = np.nanmean(mat, axis=0)
    lo = np.nanpercentile(mat, 10, axis=0)
    hi = np.nanpercentile(mat, 90, axis=0)
    return mean, lo, hi, mat


def group_runs(runs):
    """Parse filename tags -> group dict {(exp,arm,G,opt,extra): [steps...]}."""
    groups = defaultdict(list)
    for f, sts in runs.items():
        base = os.path.basename(f).replace(".jsonl", "")
        parts = base.split("_")
        exp = parts[0]
        arm = parts[1]
        G = next((p[1:] for p in parts if p.startswith("G") and p[1:].isdigit()), "?")
        seed = next((p[1:] for p in parts if p.startswith("s") and p[1:].isdigit()), "?")
        tag = "_".join(p for p in parts[2:] if not p.startswith(("G", "s", "k", "d"))
                       or p in (f"G{G}",))
        key = (exp, arm, tag)
        groups[key].append(sts[0])
    return groups


def fig_exp1(groups, save):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["perprompt", "drgrpo", "globalstd", "hybrid"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (exp, arm, tag), sts in groups.items():
        if exp != "exp1" or "e1_lin" not in tag:
            continue
        mu_tag = "neg" if "0.5,0.3,0.2" in json.dumps(sts[0][0]) or True else "?"
        mean, lo, hi, mat = curve_ci(sts, "J_t")
        axes[0].plot(mean, label=f"{arm} ({len(sts)}s)")
        axes[0].fill_between(range(len(mean)), lo, hi, alpha=0.2)
        q, lo_, hi_, _ = curve_ci(sts, "Q_hat_t")
        axes[1].plot(q, label=arm)
        axes[1].fill_between(range(len(q)), lo_, hi_, alpha=0.2)
        e3, l3, h3, _ = curve_ci(sts, "eps_q", idx=2)
        axes[2].plot(e3, label=arm)
        axes[2].fill_between(range(len(e3)), l3, h3, alpha=0.2)
    for ax, t, yl in zip(axes, ["J_t", "Q_hat_t", "eps_3 (large class)"],
                         ["J", "Q", "eps"]):
        ax.set_title(t); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.suptitle("Exp1 multi-scale conflict (lin, mu=anti)")
    fig.tight_layout(); fig.savefig(save + "_exp1.png", dpi=130)


def fig_exp2(groups, save):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (exp, arm, tag), sts in groups.items():
        if exp != "exp2":
            continue
        mean, lo, hi, _ = curve_ci(sts, "eps_q", idx=1)
        ax = axes[0] if "e2a" in tag or "e2c" in tag else axes[1]
        ax.plot(mean, label=f"{arm}/{tag} ({len(sts)}s)")
        ax.fill_between(range(len(mean)), lo, hi, alpha=0.2)
    axes[0].set_title("eps_minority, ratio/G16 & fall-from-theta*")
    axes[1].set_title("eps_minority, G-scan @0.08")
    for ax in axes:
        ax.legend(fontsize=6); ax.grid(alpha=0.3); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(save + "_exp2.png", dpi=130)


def fig_exp3(fixed, save):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for kernel in [1, 2]:
        for G in [4, 16]:
            pts = [f for f in fixed if f["kernel"] == kernel and f["G"] == G]
            by_d = defaultdict(list)
            for f in pts:
                by_d[f["delta"]].append(f["Eg_norm"])
            ds = sorted(d for d in by_d if d > 0)
            if not ds:
                continue
            mean = [np.mean(by_d[d]) for d in ds]
            lo = [boot_ci(by_d[d])[0] for d in ds]
            hi = [boot_ci(by_d[d])[1] for d in ds]
            axes[0].errorbar(ds, mean, yerr=[np.array(mean) - lo, np.array(hi) - mean],
                             marker="o", label=f"k{kernel} G{G}", capsize=3)
            sin = [np.mean([f["sin_mean"] for f in pts if f["delta"] == d]) for d in ds]
            axes[1].plot(ds, sin, marker="s", label=f"k{kernel} G{G}")
    for ax in axes[:2]:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    axes[0].set_title("|E[g]| drift vs delta")
    axes[0].set_xlabel("delta"); axes[1].set_title("sin angle (g_N vs E[g])")
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    # fitted slopes in the unsaturated window
    for kernel in [1, 2]:
        pts = [f for f in fixed if f["kernel"] == kernel and f["G"] == 16]
        by_d = defaultdict(list)
        for f in pts:
            if f["delta"] > 0:
                by_d[f["delta"]].append(f["Eg_norm"])
        ds = np.array(sorted(by_d))
        m = [np.mean(by_d[d]) for d in ds]
        w = (ds >= 1e-3) & (ds <= 1e-1)
        if w.sum() >= 3:
            sl, ic = np.polyfit(np.log(1 / ds[w]), np.log(np.array(m)[w]), 1)
            axes[2].text(0.05, 0.9 - 0.1 * kernel,
                         f"k{kernel}: slope {sl:.2f}", transform=axes[2].transAxes)
            axes[2].plot(ds, np.exp(ic) * (1 / ds) ** sl, "--",
                         label=f"k{kernel} fit")
            axes[2].plot(ds, m, "o", label=f"k{kernel} data")
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_title("drift scaling (G=16)"); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(save + "_exp3.png", dpi=130)


def fig_exp4(groups, save):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (exp, arm, tag), sts in groups.items():
        if exp != "exp4" or "sgd" not in tag:
            continue
        e, lo, hi, _ = curve_ci(sts, "eps_q", idx=0)
        axes[0].plot(e, label=f"{arm} ({len(sts)}s)")
        axes[0].fill_between(range(len(e)), lo, hi, alpha=0.2)
        a, la, ha, _ = curve_ci(sts, "all_same_frac")
        axes[1].plot(a, label=arm)
    axes[0].set_yscale("log"); axes[0].set_title("eps (class 0)")
    axes[1].set_title("all-same freeze frac")
    # eps_n * t_n^2 band
    for (exp, arm, tag), sts in groups.items():
        if exp != "exp4" or "sgd" not in tag or arm != "perprompt":
            continue
        n = min(len(r) for r in sts)
        mat = np.array([[r["eps_q"][0] for r in sts2] for sts2 in [r[:n] for r in sts]])
        t2 = (np.arange(n) + 1) ** 2 * 0.02 ** 2
        band = mat * t2[None, :]
        axes[2].fill_between(range(n), np.percentile(band, 10, 0),
                             np.percentile(band, 90, 0), alpha=0.3,
                             label=f"{arm} 10-90%")
        axes[2].plot(np.median(band, 0), label="median")
    axes[2].set_yscale("log"); axes[2].set_title("eps_n t_n^2 band")
    for ax in axes:
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(save + "_exp4.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--save", default="figs/rlvr")
    a = ap.parse_args()
    runs, fixed = load_jsonl(a.outdir)
    groups = group_runs(runs)
    os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
    summary = {}
    for (exp, arm, tag), sts in sorted(groups.items()):
        n_steps = min(len(r) for r in sts)
        finalJ = [r[n_steps - 1]["J_t"] for r in sts]
        lo, hi = boot_ci(finalJ)
        summary[f"{exp}/{arm}/{tag}"] = dict(
            n_seeds=len(sts), steps=n_steps,
            J_final_mean=float(np.mean(finalJ)), J_final_ci=[lo, hi],
            allsame_mean=float(np.mean([r[-1].get("all_same_frac", 0)
                                        for r in sts])))
    json.dump(summary, open(a.save + "_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)[:3000])
    try:
        fig_exp1(groups, a.save)
        fig_exp2(groups, a.save)
        fig_exp3(fixed, a.save)
        fig_exp4(groups, a.save)
        print("[figs] wrote", a.save + "_exp*.png")
    except Exception as e:
        print("[figs] skipped:", e)


if __name__ == "__main__":
    main()
