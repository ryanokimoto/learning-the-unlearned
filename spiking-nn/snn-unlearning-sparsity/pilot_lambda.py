"""Step 1: choose sparsity levels.

Trains one original model per lambda (single seed) and reports test accuracy and
measured sparsity. Pick ~4 lambdas that (a) span a wide range of firing rates and
(b) stay within ~2% of the lambda=0 test accuracy, with few dead neurons.

Checkpoints are shared with run_sweep.py, so these models are reused later.

    python pilot_lambda.py --dataset mnist --lams 0 0.03 0.1 0.3 1 3
"""
import argparse
import csv
import os

from snnu.config import Config, resolve_device
from snnu.data import load_data
from snnu.experiment import get_original
from snnu.train import collect, firing_stats, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--lams", type=float, nargs="+", default=[0, 0.03, 0.1, 0.3, 1, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = Config(dataset=args.dataset, device=args.device)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    device = resolve_device(cfg.device)
    print(f"device: {device}")
    data = load_data(cfg)

    rows = []
    for lam in args.lams:
        m = get_original(cfg, data, lam, args.seed, device)
        out, hid = collect(m, data.X_test, cfg, device)
        acc = (predict(out) == data.y_test).float().mean().item()
        st = firing_stats(hid, cfg.num_steps)
        row = {"lambda": lam, "test_acc": round(acc, 4)}
        for i, s in enumerate(st):
            row.update({f"L{i + 1}_{k}": round(v, 4) for k, v in s.items()})
        rows.append(row)

    base = rows[0]["test_acc"]
    print("\n lambda | test acc (vs first) | L1 rate  L1 active  L1 dead | L2 rate  L2 active  L2 dead")
    for r in rows:
        print(f" {r['lambda']:6g} | {r['test_acc']:.4f} ({r['test_acc'] - base:+.4f})    | "
              f"{r['L1_mean_rate']:.4f}  {r['L1_frac_active']:.3f}      {r['L1_frac_dead']:.3f}  | "
              f"{r['L2_mean_rate']:.4f}  {r['L2_frac_active']:.3f}      {r['L2_frac_dead']:.3f}")

    os.makedirs(cfg.results_dir, exist_ok=True)
    out_path = os.path.join(cfg.results_dir, f"pilot_{cfg.tag()}.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
