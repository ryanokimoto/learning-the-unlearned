"""Gradient-difference unlearning with the same sparsity penalty as training.

    L = CE(retain) - alpha * min(CE(forget), cap) + lambda * firing_rate

* The sparsity term is kept so the network's sparsity level does not drift during
  unlearning (otherwise "sparse" and "dense" models would converge to similar rates).
* The forget term is capped: once forget CE exceeds `cap`, it stops contributing
  gradient, which prevents the usual gradient-ascent blow-up.
* Stopping rule (identical for every lambda): forget-class val accuracy < target AND
  retain val accuracy > floor. Checked every `eval_every` steps.
"""
import torch

from .data import forever
from .train import accuracy, compute_loss, firing_rate


def unlearn(original, fs, cfg, lam, device):
    model = original.clone().to(device).train()
    model.reset_gains()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.unlearn_lr)
    retain_it = forever(fs.Xr_train, fs.yr_train, cfg.batch_size)
    forget_it = forever(fs.Xf_train, fs.yf_train, cfg.batch_size)

    def evaluate(step):
        model.eval()
        fa = accuracy(model, fs.Xf_val, fs.yf_val, cfg, device)
        ra = accuracy(model, fs.Xr_val[:2000], fs.yr_val[:2000], cfg, device)
        model.train()
        return {"step": step, "forget_val_acc": fa, "retain_val_acc": ra}

    history = [evaluate(0)]
    success = False
    for step in range(1, cfg.unlearn_max_steps + 1):
        xr, yr = (t.to(device) for t in next(retain_it))
        xf, yf = (t.to(device) for t in next(forget_it))

        _, ce_r, rate_r = compute_loss(model, xr, yr, cfg.num_steps, 0.0)
        _, ce_f, rate_f = compute_loss(model, xf, yf, cfg.num_steps, 0.0)
        loss = (ce_r
                - cfg.unlearn_alpha * torch.clamp(ce_f, max=cfg.unlearn_ce_cap)
                + lam * 0.5 * (rate_r + rate_f))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % cfg.unlearn_eval_every == 0:
            h = evaluate(step)
            h.update(ce_retain=ce_r.item(), ce_forget=ce_f.item(),
                     rate=0.5 * (rate_r.item() + rate_f.item()))
            history.append(h)
            print(f"  [unlearn c={fs.c}] step {step:5d}  forget {h['forget_val_acc']:.3f}  "
                  f"retain {h['retain_val_acc']:.3f}  rate {h['rate']:.4f}", flush=True)
            if h["forget_val_acc"] < cfg.forget_target and h["retain_val_acc"] > cfg.retain_floor:
                success = True
                break

    model.eval()
    info = {"steps": history[-1]["step"], "success": success, "history": history}
    if not success:
        print(f"  WARNING: stopping rule not met within {cfg.unlearn_max_steps} steps "
              f"(final forget {history[-1]['forget_val_acc']:.3f}, "
              f"retain {history[-1]['retain_val_acc']:.3f})", flush=True)
    return model, info
