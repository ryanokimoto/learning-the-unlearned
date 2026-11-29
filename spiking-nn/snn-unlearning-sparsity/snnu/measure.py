"""Residual-memory measurements.

1. probes            - is class c still linearly decodable from hidden spike counts?
2. relearn_curve     - does class c come back faster than in a never-trained model?
3. silenced_neurons  - were class-c-selective neurons silenced while weights survived?
4. reactivation      - does raising those neurons' gain (= lowering their threshold)
                       bring class c back without any training?

All functions take spike counts from train.collect(); probes use the val split for
training and the test split for evaluation.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import forever
from .train import collect, compute_loss, predict


# ---------------------------------------------------------------------------
# 1. Linear probes: class c vs. not-c, class-balanced
# ---------------------------------------------------------------------------
def _balanced(y, c, n, rng):
    pos, neg = np.where(y == c)[0], np.where(y != c)[0]
    n = min(n, len(pos), len(neg))
    return np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])


def probe(F_tr, y_tr, F_te, y_te, c, C=0.1, n_per_class=None, repeats=1, seed=0):
    """Returns mean held-out accuracy and AUC of a logistic-regression probe.
    n_per_class=None -> use all positives (and an equal number of negatives)."""
    F_tr, F_te = np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    test_idx = _balanced(y_te, c, 10**9, np.random.default_rng(999))
    Xte, yte = F_te[test_idx], (y_te[test_idx] == c).astype(int)
    rng = np.random.default_rng(seed)
    accs, aucs = [], []
    for _ in range(repeats):
        idx = _balanced(y_tr, c, n_per_class or 10**9, rng)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(F_tr[idx], (y_tr[idx] == c).astype(int))
        p = clf.predict_proba(Xte)[:, 1]
        accs.append(((p > 0.5).astype(int) == yte).mean())
        aucs.append(roc_auc_score(yte, p))
    return {"acc": float(np.mean(accs)), "auc": float(np.mean(aucs))}


def probe_all_layers(model, data, c, cfg, device, seed=0):
    """Full-data and few-shot probes on every hidden layer of `model`."""
    _, H_val = collect(model, data.X_val, cfg, device)
    _, H_test = collect(model, data.X_test, cfg, device)
    out = {}
    for l, (hv, ht) in enumerate(zip(H_val, H_test)):
        out[f"L{l + 1}"] = {
            "full": probe(hv, data.y_val, ht, data.y_test, c, C=cfg.probe_C),
            "fewshot": probe(hv, data.y_val, ht, data.y_test, c, C=cfg.probe_C,
                             n_per_class=cfg.probe_fewshot_n, repeats=cfg.probe_repeats,
                             seed=seed),
        }
    return out


def probe_pixels(data, c, cfg, seed=0):
    """Ceiling reference: how decodable is class c from raw pixels?"""
    return {
        "full": probe(data.X_val, data.y_val, data.X_test, data.y_test, c, C=cfg.probe_C),
        "fewshot": probe(data.X_val, data.y_val, data.X_test, data.y_test, c, C=cfg.probe_C,
                         n_per_class=cfg.probe_fewshot_n, repeats=cfg.probe_repeats, seed=seed),
    }


# ---------------------------------------------------------------------------
# 2. Relearning savings
# ---------------------------------------------------------------------------
def relearn_curve(model, fs, X_relearn, y_relearn, cfg, lam, device, seed=0):
    """Fine-tune on k forget-class examples (each step: all k + an equal-size retain
    batch, so the model is not pushed to predict c for everything). Returns the curve
    of forget/retain *test* accuracy over steps."""
    torch.manual_seed(20_000 + seed)
    m = model.clone().to(device).train()
    m.reset_gains()
    opt = torch.optim.Adam(m.parameters(), lr=cfg.relearn_lr)
    retain_it = forever(fs.Xr_train, fs.yr_train, len(X_relearn))
    Xf_eval, yf_eval = fs.Xf_test[:1000], fs.yf_test[:1000]
    Xr_eval, yr_eval = fs.Xr_test[:2000], fs.yr_test[:2000]

    def ev(step):
        of, _ = collect(m, Xf_eval, cfg, device)
        orr, _ = collect(m, Xr_eval, cfg, device)
        m.train()
        return {"step": step,
                "forget_acc": (predict(of) == yf_eval).float().mean().item(),
                "retain_acc": (predict(orr) == yr_eval).float().mean().item()}

    curve = [ev(0)]
    for step in range(1, cfg.relearn_steps + 1):
        xr, yr = next(retain_it)
        x = torch.cat([X_relearn, xr]).to(device)
        y = torch.cat([y_relearn, yr]).to(device)
        loss, _, _ = compute_loss(m, x, y, cfg.num_steps, lam)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % cfg.relearn_eval_every == 0:
            curve.append(ev(step))
    return curve


def summarize_curve(curve, threshold):
    f = [p["forget_acc"] for p in curve]
    hit = next((p["step"] for p in curve if p["forget_acc"] >= threshold), None)
    return {"auc": float(np.mean(f)), "final": f[-1], "steps_to_threshold": hit}


# ---------------------------------------------------------------------------
# 3. Silenced-but-stored neurons
# ---------------------------------------------------------------------------
def dprime(counts, y, c):
    """Per-neuron selectivity for class c: (mu_c - mu_rest) / pooled std."""
    a, b = counts[y == c], counts[y != c]
    return (a.mean(0) - b.mean(0)) / torch.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)


def select_neurons(H_orig_val, y_val, c, k, seed=0):
    """Top-k class-c-selective neurons per layer (in the ORIGINAL model) and a control
    set of k random neurons that are active but not in the top set."""
    g = torch.Generator().manual_seed(30_000 + seed)
    sel = []
    for h in H_orig_val:
        d = dprime(h, y_val, c)
        top = torch.argsort(d, descending=True)[:k]
        active = torch.where(h.sum(0) > 0)[0]
        rest = active[~torch.isin(active, top)]
        ctrl = rest[torch.randperm(len(rest), generator=g)[:k]]
        sel.append({"top": top, "ctrl": ctrl, "dprime_top": d[top]})
    return sel


def silenced_neurons(orig, unl, H_orig_val, H_unl_val, y_val, c, sel):
    """For selective (top) vs control neurons in each layer:
       - firing to class c before / after unlearning (spike counts)
       - firing to other classes before / after
       - incoming weights before vs after: cosine similarity, norm ratio, and
         relative change ||W_after - W_before|| / ||W_before|| (most informative)."""
    res = {}
    for l, (ho, hu, s) in enumerate(zip(H_orig_val, H_unl_val, sel)):
        Wo = orig.fcs[l].weight.detach().cpu()
        Wu = unl.fcs[l].weight.detach().cpu()
        layer = {}
        for name in ("top", "ctrl"):
            idx = s[name]
            fc_before = ho[y_val == c][:, idx].mean(0)
            fc_after = hu[y_val == c][:, idx].mean(0)
            fo_before = ho[y_val != c][:, idx].mean(0)
            fo_after = hu[y_val != c][:, idx].mean(0)
            cos = torch.nn.functional.cosine_similarity(Wo[idx], Wu[idx], dim=1)
            norm_ratio = Wu[idx].norm(dim=1) / (Wo[idx].norm(dim=1) + 1e-12)
            rel_change = (Wu[idx] - Wo[idx]).norm(dim=1) / (Wo[idx].norm(dim=1) + 1e-12)
            layer[name] = {
                "fire_c_before": fc_before.mean().item(),
                "fire_c_after": fc_after.mean().item(),
                "fire_c_drop": (1 - fc_after.sum() / (fc_before.sum() + 1e-12)).item(),
                "fire_other_before": fo_before.mean().item(),
                "fire_other_after": fo_after.mean().item(),
                "w_cos_mean": cos.mean().item(),
                "w_norm_ratio_mean": norm_ratio.mean().item(),
                "w_rel_change_mean": rel_change.mean().item(),
                # per-neuron values for scatter plots
                "per_neuron_fire_c_before": fc_before.tolist(),
                "per_neuron_fire_c_after": fc_after.tolist(),
                "per_neuron_w_cos": cos.tolist(),
            }
        res[f"L{l + 1}"] = layer
    return res


# ---------------------------------------------------------------------------
# 4. Reactivation without training (stretch)
# ---------------------------------------------------------------------------
@torch.no_grad()
def reactivation(model, fs, sel, cfg, device):
    """Multiply the input current of selected neurons (all hidden layers) by g,
    i.e. lower their thresholds to theta/g, and measure forget/retain test accuracy.
    Done for the class-selective set and the random control set."""
    out = {}
    Xf, yf = fs.Xf_test[:1000], fs.yf_test[:1000]
    Xr, yr = fs.Xr_test[:2000], fs.yr_test[:2000]
    for name in ("top", "ctrl"):
        rows = []
        for g in cfg.reactivation_gains:
            model.reset_gains()
            for gain_buf, s in zip(model.gains(), sel):
                gain_buf[s[name].to(gain_buf.device)] = g
            of, _ = collect(model, Xf, cfg, device)
            orr, _ = collect(model, Xr, cfg, device)
            rows.append({"gain": g,
                         "forget_acc": (predict(of) == yf).float().mean().item(),
                         "retain_acc": (predict(orr) == yr).float().mean().item()})
        out[name] = rows
    model.reset_gains()
    return out
