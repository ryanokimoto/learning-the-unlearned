"""Step 3: aggregate results/*.json into tables and figures.

    python analyze.py                       # all runs in results/
    python analyze.py --tag mnist_h500x500_T25_e5_b0.9   # only runs with this tag

Writes to results/analysis/:
  runs.csv              one row per (lambda, seed, class)
  by_lambda.csv         mean and std across seeds/classes, per lambda
  fig1_main.png         probe residual and relearning savings vs. firing rate
  fig2_relearn.png      relearning curves, unlearned vs. retrained
  fig3_silenced.png     firing drop and weight similarity of class-selective neurons
  fig4_reactivation.png forget accuracy vs. gain (only if --reactivation was used)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_runs(results_dir, tag=None):
    pattern = os.path.join(results_dir, f"run_{tag}_*.json" if tag else "run_*.json")
    runs = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    if not runs:
        raise SystemExit(f"no runs found matching {pattern}")
    return runs


def mean_rate(firing):
    return float(np.mean([l["mean_rate"] for l in firing]))


def flatten(r):
    m = r["models"]
    row = {
        "lambda": r["lambda"], "seed": r["seed"], "class": r["forget_class"],
        "rate_original": mean_rate(m["original"]["firing"]),
        "rate_unlearned": mean_rate(m["unlearned"]["firing"]),
        "dead_original": float(np.mean([l["frac_dead"] for l in m["original"]["firing"]])),
        "orig_forget_acc": m["original"]["forget_test_acc"],
        "orig_retain_acc": m["original"]["retain_test_acc"],
        "unl_forget_acc": m["unlearned"]["forget_test_acc"],
        "unl_retain_acc": m["unlearned"]["retain_test_acc"],
        "retr_retain_acc": m["retrained"]["retain_test_acc"],
        "unlearn_steps": r["unlearning"]["steps"],
        "unlearn_success": r["unlearning"]["success"],
        "savings_auc": r["relearn"]["savings_auc"],
        "relearn_steps_unl": r["relearn"]["unlearned"]["steps_to_threshold"],
        "relearn_steps_retr": r["relearn"]["retrained"]["steps_to_threshold"],
        "pixel_probe_fewshot_auc": r["probes"]["pixels"]["fewshot"]["auc"],
    }
    for L, v in r["probe_residual"].items():
        for kind in ("full", "fewshot"):
            for met in ("acc", "auc"):
                row[f"resid_{L}_{kind}_{met}"] = v[kind][met]
        for model in ("original", "unlearned", "retrained", "random_init"):
            row[f"probe_{model}_{L}_fewshot_auc"] = r["probes"][model][L]["fewshot"]["auc"]
    for L, v in r["silenced"].items():
        for grp in ("top", "ctrl"):
            row[f"sil_{L}_{grp}_drop"] = v[grp]["fire_c_drop"]
            row[f"sil_{L}_{grp}_wcos"] = v[grp]["w_cos_mean"]
            row[f"sil_{L}_{grp}_wnorm"] = v[grp]["w_norm_ratio_mean"]
            row[f"sil_{L}_{grp}_wchange"] = v[grp]["w_rel_change_mean"]
    if "reactivation" in r:
        for grp in ("top", "ctrl"):
            for p in r["reactivation"][grp]:
                row[f"react_{grp}_g{p['gain']:g}_forget"] = p["forget_acc"]
                row[f"react_{grp}_g{p['gain']:g}_retain"] = p["retain_acc"]
    return row


def errplot(ax, df, x, y, label, **kw):
    g = df.groupby("lambda")
    ax.errorbar(g[x].mean(), g[y].mean(), yerr=g[y].std().fillna(0),
                marker="o", capsize=3, label=label, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    runs = load_runs(args.results, args.tag)
    df = pd.DataFrame([flatten(r) for r in runs]).sort_values(["lambda", "seed", "class"])
    out = os.path.join(args.results, "analysis")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "runs.csv"), index=False)

    agg = df.groupby("lambda").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(os.path.join(out, "by_lambda.csv"))
    layers = sorted({c.split("_")[1] for c in df.columns if c.startswith("resid_")})
    lams = sorted(df["lambda"].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(lams)))

    # ---- console summary ------------------------------------------------
    cols = ["rate_original", "dead_original", "orig_retain_acc", "unl_forget_acc",
            "unl_retain_acc", "unlearn_steps", "savings_auc",
            f"resid_{layers[-1]}_fewshot_auc"]
    print(f"{len(df)} runs | {df['unlearn_success'].mean():.0%} met the unlearning stopping rule\n")
    print(df.groupby("lambda")[cols].mean().round(4).to_string())

    # ---- fig 1: main result ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for L, ls in zip(layers, ["-", "--", ":"]):
        errplot(axes[0], df, "rate_original", f"resid_{L}_fewshot_auc", f"hidden {L}",
                linestyle=ls, color="k")
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].set(xscale="log", xlabel="firing rate of original model (spikes/neuron/step)",
                ylabel="probe residual (few-shot AUC)\nunlearned minus retrained",
                title="Decodability of the forgotten class")
    axes[0].legend(frameon=False)
    errplot(axes[1], df, "rate_original", "savings_auc", "savings", color="k")
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set(xscale="log", xlabel="firing rate of original model (spikes/neuron/step)",
                ylabel="relearning savings\n(mean forget acc, unlearned minus retrained)",
                title="Recoverability of the forgotten class")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_main.png"), dpi=200)

    # ---- fig 2: relearning curves -------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for lam, col in zip(lams, colors):
        sub = [r for r in runs if r["lambda"] == lam]
        for kind, ls in (("unlearned", "-"), ("retrained", "--")):
            curves = np.array([[p["forget_acc"] for p in r["relearn"][kind]["curve"]] for r in sub])
            steps = [p["step"] for p in sub[0]["relearn"][kind]["curve"]]
            ax.plot(steps, curves.mean(0), ls, color=col,
                    label=f"λ={lam:g} {kind}" if kind == "unlearned" else None)
    ax.plot([], [], "k--", label="retrained (dashed)")
    ax.set(xlabel="relearning step", ylabel="forget-class test accuracy",
           title="Relearning: unlearned (solid) vs. retrained (dashed)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_relearn.png"), dpi=200)

    # ---- fig 3: silenced neurons ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for L, ls in zip(layers, ["-", "--", ":"]):
        for grp, col in (("top", "C3"), ("ctrl", "C7")):
            name = "class-selective" if grp == "top" else "random control"
            errplot(axes[0], df, "rate_original", f"sil_{L}_{grp}_drop",
                    f"{L} {name}", linestyle=ls, color=col)
            errplot(axes[1], df, "rate_original", f"sil_{L}_{grp}_wchange",
                    f"{L} {name}", linestyle=ls, color=col)
    axes[0].set(xscale="log", xlabel="firing rate of original model",
                ylabel="drop in firing to forgotten class\n(1 = fully silenced)",
                title="Are selective neurons silenced?")
    axes[1].set(xscale="log", xlabel="firing rate of original model",
                ylabel="relative change in incoming weights\n||W_after - W_before|| / ||W_before||",
                title="How much did their weights change?")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_silenced.png"), dpi=200)

    # ---- fig 4: reactivation -----------------------------------------------
    if "reactivation" in runs[0]:
        gains = [p["gain"] for p in runs[0]["reactivation"]["top"]]
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for lam, col in zip(lams, colors):
            sub = df[df["lambda"] == lam]
            for grp, ls in (("top", "-"), ("ctrl", "--")):
                y = [sub[f"react_{grp}_g{g:g}_forget"].mean() for g in gains]
                ax.plot(gains, y, ls, marker="o", color=col,
                        label=f"λ={lam:g}" if grp == "top" else None)
        ax.plot([], [], "k--", label="random-control neurons")
        ax.set(xlabel="gain on selected neurons (= threshold ÷ gain)",
               ylabel="forget-class test accuracy",
               title="Reactivation without training")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig4_reactivation.png"), dpi=200)

    print(f"\nwrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
