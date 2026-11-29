"""Training, evaluation and activity collection.

Loss = CE(output spike counts, y) + lambda * mean hidden firing rate

The firing rate is spikes per neuron per timestep, averaged over neurons, batch and
hidden layers, so it lies in [0, 1] and lambda is comparable across T and widths.
"""
import time

import torch
import torch.nn.functional as F

from .data import iterate


def firing_rate(hidden_counts, T):
    """Mean spikes / neuron / timestep across all hidden layers (differentiable)."""
    return torch.stack([h.mean() for h in hidden_counts]).mean() / T


def compute_loss(model, x, y, T, lam):
    out, hid = model(x, T)
    ce = F.cross_entropy(out, y)
    rate = firing_rate(hid, T)
    return ce + lam * rate, ce, rate


def train_model(model, X, y, cfg, lam, device, epochs=None, desc="train"):
    """Lambda is ramped linearly from 0 over the first cfg.sparsity_warmup fraction of
    training. Without the ramp, a freshly initialised (nearly silent) network is pushed
    to total silence by the penalty before cross-entropy can make it learn anything."""
    epochs = cfg.epochs if epochs is None else epochs
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    steps_per_epoch = (len(X) + cfg.batch_size - 1) // cfg.batch_size
    warm = max(1, int(cfg.sparsity_warmup * epochs * steps_per_epoch))
    step = 0
    for ep in range(epochs):
        t0, tot, tot_ce, tot_rate, n = time.time(), 0.0, 0.0, 0.0, 0
        for xb, yb in iterate(X, y, cfg.batch_size):
            xb, yb = xb.to(device), yb.to(device)
            lam_t = lam * min(1.0, step / warm)
            step += 1
            loss, ce, rate = compute_loss(model, xb, yb, cfg.num_steps, lam_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item(); tot_ce += ce.item(); tot_rate += rate.item(); n += 1
        print(f"  [{desc}] epoch {ep + 1}/{epochs}  loss {tot / n:.3f}  ce {tot_ce / n:.3f}  "
              f"rate {tot_rate / n:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model


@torch.no_grad()
def collect(model, X, cfg, device, seed=0):
    """Run the model on X and return (out_counts, [hidden_counts per layer]) on CPU.
    The Poisson encoding is seeded so repeated calls see the same input spikes."""
    model.to(device).eval()
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    outs, hids = [], None
    for i in range(0, len(X), cfg.eval_batch):
        out, hid = model(X[i:i + cfg.eval_batch].to(device), cfg.num_steps)
        outs.append(out.cpu())
        hid = [h.cpu() for h in hid]
        hids = [[h] for h in hid] if hids is None else [a + [h] for a, h in zip(hids, hid)]
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return torch.cat(outs), [torch.cat(h) for h in hids]


def predict(out_counts):
    """Argmax over spike counts; ties (incl. all-zero) broken randomly-but-fixed by
    adding tiny seeded noise, so a silent output layer scores ~chance, not class 0."""
    g = torch.Generator().manual_seed(0)
    return (out_counts + 1e-3 * torch.rand(out_counts.shape, generator=g)).argmax(1)


@torch.no_grad()
def accuracy(model, X, y, cfg, device):
    if len(X) == 0:
        return float("nan")
    out, _ = collect(model, X, cfg, device)
    return (predict(out) == y).float().mean().item()


def firing_stats(hidden_counts, T):
    """Sparsity statistics per hidden layer (from collect() output)."""
    stats = []
    for h in hidden_counts:
        stats.append({
            "mean_rate": (h.mean() / T).item(),                    # spikes/neuron/step
            "frac_active": (h > 0).float().mean(1).mean().item(),  # population sparsity
            "frac_dead": (h.sum(0) == 0).float().mean().item(),    # never fire on this set
        })
    return stats
