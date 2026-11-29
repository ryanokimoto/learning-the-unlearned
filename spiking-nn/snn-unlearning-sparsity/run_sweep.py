"""Step 2+: the full experiment.

For every (lambda, seed, forget class):
  original model  -> retrained-without-c model -> unlearned model
  then measure: accuracies, sparsity, probes (orig / unlearned / retrained / random
  init / pixels), relearning savings, silenced neurons, and (optionally) reactivation.

One JSON file per run in results/. Runs whose JSON already exists are skipped, and
trained models are cached in checkpoints/, so the sweep can be stopped and resumed.

Pilot (two extremes, one seed, one class) -- do this first:
    python run_sweep.py --lams 0 1 --seeds 0 --classes 3
Full sweep:
    python run_sweep.py --lams 0 0.1 0.3 1 --seeds 0 1 2 --classes 3 7 --reactivation
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from snnu.config import Config, resolve_device
from snnu.data import forget_split, load_data, relearn_subset
from snnu.experiment import get_original, get_random_init, get_retrained, get_unlearned
from snnu.measure import (probe_all_layers, probe_pixels, reactivation, relearn_curve,
                          select_neurons, silenced_neurons, summarize_curve)
from snnu.train import collect, firing_stats, predict


def acc_split(model, fs, cfg, device):
    of, hf = collect(model, fs.Xf_test, cfg, device)
    orr, hr = collect(model, fs.Xr_test, cfg, device)
    return {
        "forget_test_acc": (predict(of) == fs.yf_test).float().mean().item(),
        "retain_test_acc": (predict(orr) == fs.yr_test).float().mean().item(),
        "firing": firing_stats([torch.cat([a, b]) for a, b in zip(hf, hr)], cfg.num_steps),
    }


def residual(p_model, p_ref):
    """probe score of model minus probe score of reference, per layer/probe/metric."""
    return {L: {kind: {m: p_model[L][kind][m] - p_ref[L][kind][m] for m in ("acc", "auc")}
                for kind in p_model[L]} for L in p_model}


def run_one(cfg, data, lam, seed, c, device, do_reactivation):
    t0 = time.time()
    fs = forget_split(data, c)
    orig = get_original(cfg, data, lam, seed, device)
    retr = get_retrained(cfg, fs, lam, seed, device)
    unl, uinfo = get_unlearned(cfg, fs, orig, lam, seed, device)
    rand = get_random_init(cfg, seed, device)

    print("  measuring: accuracy + sparsity", flush=True)
    res = {"dataset": cfg.dataset, "lambda": lam, "seed": seed, "forget_class": c,
           "config": cfg.to_dict(),
           "unlearning": {"steps": uinfo["steps"], "success": uinfo["success"],
                          "history": uinfo["history"]}}
    res["models"] = {name: acc_split(m, fs, cfg, device)
                     for name, m in [("original", orig), ("unlearned", unl), ("retrained", retr)]}

    print("  measuring: probes", flush=True)
    probes = {name: probe_all_layers(m, data, c, cfg, device, seed)
              for name, m in [("original", orig), ("unlearned", unl),
                              ("retrained", retr), ("random_init", rand)]}
    probes["pixels"] = probe_pixels(data, c, cfg, seed)
    res["probes"] = probes
    res["probe_residual"] = residual(probes["unlearned"], probes["retrained"])

    print("  measuring: relearning savings", flush=True)
    Xk, yk = relearn_subset(fs, cfg.relearn_k, seed)
    curve_u = relearn_curve(unl, fs, Xk, yk, cfg, lam, device, seed)
    curve_r = relearn_curve(retr, fs, Xk, yk, cfg, lam, device, seed)
    su = summarize_curve(curve_u, cfg.relearn_threshold)
    sr = summarize_curve(curve_r, cfg.relearn_threshold)
    res["relearn"] = {"unlearned": {**su, "curve": curve_u},
                      "retrained": {**sr, "curve": curve_r},
                      "savings_auc": su["auc"] - sr["auc"]}

    print("  measuring: silenced neurons", flush=True)
    _, H_orig_val = collect(orig, data.X_val, cfg, device)
    _, H_unl_val = collect(unl, data.X_val, cfg, device)
    sel = select_neurons(H_orig_val, data.y_val, c, cfg.topk_selective, seed)
    res["silenced"] = silenced_neurons(orig, unl, H_orig_val, H_unl_val, data.y_val, c, sel)

    if do_reactivation:
        print("  measuring: reactivation", flush=True)
        res["reactivation"] = reactivation(unl, fs, sel, cfg, device)

    res["elapsed_s"] = time.time() - t0
    return res


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.1, 0.3, 1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--classes", type=int, nargs="+", default=[3])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--reactivation", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = Config(dataset=args.dataset, device=args.device)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    device = resolve_device(cfg.device)
    print(f"device: {device}   tag: {cfg.tag()}")
    data = load_data(cfg)
    os.makedirs(cfg.results_dir, exist_ok=True)

    for lam in args.lams:
        for seed in args.seeds:
            for c in args.classes:
                path = os.path.join(cfg.results_dir, f"run_{cfg.tag()}_lam{lam:g}_s{seed}_c{c}.json")
                if os.path.exists(path):
                    print(f"skip (exists): {path}")
                    continue
                print(f"\n=== lambda={lam:g}  seed={seed}  forget class={c} ===", flush=True)
                res = run_one(cfg, data, lam, seed, c, device, args.reactivation)
                with open(path, "w") as f:
                    json.dump(_jsonable(res), f)
                m = res["models"]
                L2 = res["probe_residual"][f"L{len(cfg.hidden)}"]["fewshot"]["auc"]
                print(f"  done in {res['elapsed_s']:.0f}s | forget acc "
                      f"{m['original']['forget_test_acc']:.3f} -> {m['unlearned']['forget_test_acc']:.3f} "
                      f"| retain {m['unlearned']['retain_test_acc']:.3f} "
                      f"| probe residual (last layer, few-shot AUC) {L2:+.3f} "
                      f"| savings {res['relearn']['savings_auc']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
