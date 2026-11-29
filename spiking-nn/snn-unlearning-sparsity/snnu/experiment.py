"""Cached model construction: original, retrained-without-c, and unlearned models.

Checkpoints are keyed by cfg.tag(), lambda, seed (and forget class), so re-running a
sweep reuses everything already trained. Delete checkpoints/ to start over.
"""
import os

import torch

from .config import seed_all
from .model import SpikingMLP
from .train import train_model


def _path(cfg, kind, lam, seed, c=None):
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    cpart = "" if c is None else f"_c{c}"
    return os.path.join(cfg.ckpt_dir, f"{kind}_{cfg.tag()}_lam{lam:g}_s{seed}{cpart}.pt")


def _load(cfg, path, device):
    m = SpikingMLP.from_config(cfg)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


def get_original(cfg, data, lam, seed, device):
    path = _path(cfg, "orig", lam, seed)
    if os.path.exists(path):
        return _load(cfg, path, device)
    print(f"Training ORIGINAL  lam={lam:g} seed={seed}", flush=True)
    seed_all(seed)
    m = SpikingMLP.from_config(cfg)
    train_model(m, data.X_train, data.y_train, cfg, lam, device, desc=f"orig lam={lam:g}")
    torch.save(m.state_dict(), path)
    return m


def get_retrained(cfg, fs, lam, seed, device):
    """Gold-standard 'never learned c': trained from scratch on the retain set only,
    with the same lambda, epochs and seed as the original."""
    path = _path(cfg, "retrain", lam, seed, fs.c)
    if os.path.exists(path):
        return _load(cfg, path, device)
    print(f"Training RETRAINED (no class {fs.c})  lam={lam:g} seed={seed}", flush=True)
    seed_all(seed)
    m = SpikingMLP.from_config(cfg)
    train_model(m, fs.Xr_train, fs.yr_train, cfg, lam, device, desc=f"retrain c={fs.c}")
    torch.save(m.state_dict(), path)
    return m


def get_random_init(cfg, seed, device):
    """Untrained network: floor for what probes can decode from random spiking features."""
    seed_all(seed)
    return SpikingMLP.from_config(cfg).to(device).eval()


def get_unlearned(cfg, fs, original, lam, seed, device):
    """Returns (model, history). History is stored next to the checkpoint."""
    from .unlearn import unlearn
    path = _path(cfg, "unlearn", lam, seed, fs.c)
    hpath = path.replace(".pt", "_history.pt")
    if os.path.exists(path) and os.path.exists(hpath):
        return _load(cfg, path, device), torch.load(hpath)
    print(f"UNLEARNING class {fs.c}  lam={lam:g} seed={seed}", flush=True)
    seed_all(seed + 500)
    m, hist = unlearn(original, fs, cfg, lam, device)
    torch.save(m.state_dict(), path)
    torch.save(hist, hpath)
    return m, hist
