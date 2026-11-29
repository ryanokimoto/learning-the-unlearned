"""Rate-coded spiking MLP built from snnTorch LIF neurons.

Input: pixel intensities in [0, 1] are converted to Poisson (Bernoulli-per-step)
spike trains over T timesteps (rate coding). Output: spike *counts* per class,
used directly as logits for cross-entropy (rate-coded readout).

forward() returns spike counts rather than full spike trains: everything in the
experiment (loss, sparsity penalty, probes) uses counts, and this keeps memory low.

Each hidden layer has a per-neuron `gain` buffer that multiplies its input current.
For LIF neurons with subtractive reset, scaling the input by g is exactly equivalent
to dividing that neuron's threshold by g, so gain > 1 == "lowering the threshold".
Gains are 1 everywhere except during the reactivation experiment.
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


def rate_encode(x: torch.Tensor, T: int) -> torch.Tensor:
    """[B, D] intensities -> [T, B, D] binary spikes with P(spike) = intensity."""
    return (torch.rand((T, *x.shape), device=x.device) < x).float()


class SpikingMLP(nn.Module):
    def __init__(self, n_in=784, hidden=(500, 500), n_out=10, beta=0.9, slope=25.0):
        super().__init__()
        self._init_args = dict(n_in=n_in, hidden=tuple(hidden), n_out=n_out, beta=beta, slope=slope)
        sizes = [n_in, *hidden, n_out]
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        spike_grad = surrogate.fast_sigmoid(slope=slope)
        self.lifs = nn.ModuleList(
            snn.Leaky(beta=beta, spike_grad=spike_grad) for _ in sizes[1:]
        )
        self.n_hidden = len(hidden)
        for i, h in enumerate(hidden):
            self.register_buffer(f"gain{i}", torch.ones(h))

    @classmethod
    def from_config(cls, cfg):
        return cls(hidden=tuple(cfg.hidden), beta=cfg.beta, slope=cfg.surrogate_slope)

    def clone(self):
        """Independent copy (weights + gain buffers). Used instead of copy.deepcopy,
        which fails on snnTorch neurons that still hold graph state from training."""
        m = SpikingMLP(**self._init_args)
        m.load_state_dict(self.state_dict())
        return m.to(next(self.parameters()).device)

    # -- gains (threshold manipulation) ------------------------------------
    def gains(self):
        return [getattr(self, f"gain{i}") for i in range(self.n_hidden)]

    @torch.no_grad()
    def reset_gains(self):
        for g in self.gains():
            g.fill_(1.0)

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor, T: int):
        """Returns (out_counts [B, n_out], [hidden_counts [B, H_l] for each layer])."""
        spk_in = rate_encode(x, T)
        B = x.shape[0]
        mems = [torch.zeros(B, fc.out_features, device=x.device) for fc in self.fcs]
        counts = [torch.zeros_like(m) for m in mems]
        gains = self.gains()
        for t in range(T):
            cur = spk_in[t]
            for l, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
                cur = fc(cur)
                if l < self.n_hidden:
                    cur = cur * gains[l]
                spk, mems[l] = lif(cur, mems[l])
                counts[l] = counts[l] + spk
                cur = spk
        return counts[-1], counts[:-1]
