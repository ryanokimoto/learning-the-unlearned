"""Experiment configuration. Every tunable number lives here."""
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass
class Config:
    # ---- data -------------------------------------------------------------
    dataset: str = "mnist"          # "mnist" | "fashion" | "digits" (offline smoke test)
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    results_dir: str = "results"
    device: str = "auto"            # "auto" | "cpu" | "cuda" | "mps"
    val_size: int = 5000            # held out from train; used for stopping + probe training

    # ---- model ------------------------------------------------------------
    hidden: tuple = (500, 500)
    num_steps: int = 25             # T: simulation timesteps per image
    beta: float = 0.9               # LIF membrane decay
    surrogate_slope: float = 25.0   # fast-sigmoid surrogate gradient slope

    # ---- training ---------------------------------------------------------
    epochs: int = 5
    batch_size: int = 128
    lr: float = 5e-4
    sparsity_warmup: float = 0.3    # ramp lambda 0 -> full over this fraction of training

    # ---- unlearning (gradient difference) ---------------------------------
    unlearn_lr: float = 1e-4
    unlearn_alpha: float = 1.0      # weight on the forget-set ascent term
    unlearn_ce_cap: float = 5.0     # forget CE stops pushing past this (prevents blow-up)
    unlearn_max_steps: int = 2000
    unlearn_eval_every: int = 10
    forget_target: float = 0.05     # stop when forget-class val accuracy < this ...
    retain_floor: float = 0.90      # ... and retain val accuracy > this
    grad_clip: float = 1.0

    # ---- measurement ------------------------------------------------------
    probe_C: float = 0.1            # inverse L2 strength for logistic-regression probes
    probe_fewshot_n: int = 20       # examples per class for few-shot probes
    probe_repeats: int = 10         # few-shot draws to average over
    relearn_k: int = 50             # forget-class examples available for relearning
    relearn_steps: int = 100
    relearn_eval_every: int = 2
    relearn_lr: float = 5e-4
    relearn_threshold: float = 0.8  # "steps to recover" = first step forget acc >= this
    topk_selective: int = 50        # class-selective neurons tracked per layer
    reactivation_gains: tuple = (1.0, 1.25, 1.5, 2.0, 3.0)
    eval_batch: int = 1000

    def tag(self) -> str:
        """Short string identifying settings that change trained weights.
        Checkpoints are keyed on this, so changing these settings retrains."""
        h = "x".join(str(x) for x in self.hidden)
        return f"{self.dataset}_h{h}_T{self.num_steps}_e{self.epochs}_b{self.beta}"

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
