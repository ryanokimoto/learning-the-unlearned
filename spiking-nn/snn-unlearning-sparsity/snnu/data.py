"""Datasets and splits.

All data is loaded once into flat float tensors in [0, 1] (shape [N, 784]); spike
encoding happens inside the model. Splits:

  train  -> used to train the original / retrained models and to unlearn
  val    -> early stopping for unlearning, and *training* data for probes
  test   -> all reported accuracies, and *test* data for probes
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Data:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    n_classes: int = 10


@dataclass
class ForgetSplit:
    """Everything split into retain (all classes except c) and forget (class c)."""
    c: int
    Xr_train: torch.Tensor
    yr_train: torch.Tensor
    Xf_train: torch.Tensor
    yf_train: torch.Tensor
    Xr_val: torch.Tensor
    yr_val: torch.Tensor
    Xf_val: torch.Tensor
    yf_val: torch.Tensor
    Xr_test: torch.Tensor
    yr_test: torch.Tensor
    Xf_test: torch.Tensor
    yf_test: torch.Tensor


def _load_raw(name: str, data_dir: str):
    if name in ("mnist", "fashion"):
        import torchvision
        cls = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.FashionMNIST
        tr = cls(data_dir, train=True, download=True)
        te = cls(data_dir, train=False, download=True)

        def flat(d):
            return d.data.float().div(255.0).reshape(len(d.data), -1), d.targets.long()

        return (*flat(tr), *flat(te))

    if name == "digits":
        # sklearn's bundled 8x8 handwritten digits, upsampled to 28x28.
        # Works offline; for smoke tests only (1,797 images).
        from sklearn.datasets import load_digits
        d = load_digits()
        X = torch.tensor(d.images, dtype=torch.float32) / 16.0
        X = F.interpolate(X[:, None], size=(28, 28), mode="bilinear", align_corners=False)
        X = X.clamp(0, 1).reshape(len(X), -1)
        y = torch.tensor(d.target, dtype=torch.long)
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
        te, tr = perm[:400], perm[400:]
        return X[tr], y[tr], X[te], y[te]

    raise ValueError(f"unknown dataset {name!r}")


def load_data(cfg) -> Data:
    X_tr, y_tr, X_te, y_te = _load_raw(cfg.dataset, cfg.data_dir)
    # Fixed validation split (same for every seed, so probes see identical data).
    n_val = min(cfg.val_size, len(X_tr) // 10)
    perm = torch.randperm(len(X_tr), generator=torch.Generator().manual_seed(1234))
    val, tr = perm[:n_val], perm[n_val:]
    return Data(X_tr[tr], y_tr[tr], X_tr[val], y_tr[val], X_te, y_te)


def forget_split(data: Data, c: int) -> ForgetSplit:
    def split(X, y):
        f = y == c
        return X[~f], y[~f], X[f], y[f]

    return ForgetSplit(
        c,
        *split(data.X_train, data.y_train),
        *split(data.X_val, data.y_val),
        *split(data.X_test, data.y_test),
    )


def relearn_subset(fs: ForgetSplit, k: int, seed: int):
    """k forget-class training examples used for the relearning (savings) test."""
    g = torch.Generator().manual_seed(10_000 + seed)
    idx = torch.randperm(len(fs.Xf_train), generator=g)[:k]
    return fs.Xf_train[idx], fs.yf_train[idx]


def iterate(X, y, batch_size, shuffle=True):
    """One pass over (X, y) in mini-batches."""
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]


def forever(X, y, batch_size):
    """Endless shuffled mini-batches (for step-based loops)."""
    while True:
        yield from iterate(X, y, batch_size, shuffle=True)
