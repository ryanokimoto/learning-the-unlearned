# Sparsity and Residual Memory in Unlearned SNNs

**Question:** how does the sparsity of hidden-layer spiking affect whether an
unlearned class is truly *erased* or only made *inaccessible*?

Rate-coded LIF network (snnTorch), Poisson input encoding, cross-entropy on output
spike counts, plus an L1-style penalty on hidden firing rate whose strength (λ) sets
the sparsity level. For each λ we compare three models: **original**, **unlearned**
(gradient difference), and **retrained** from scratch without the forget class (the
"never learned it" reference).

## Layout

```
snnu/
  config.py      every hyperparameter, in one dataclass
  data.py        MNIST / Fashion-MNIST / offline "digits"; retain/forget splits
  model.py       SpikingMLP: LIF layers, returns spike counts, per-neuron gain buffers
  train.py       loss = CE(counts) + λ·firing_rate (λ warmed up); eval; sparsity stats
  unlearn.py     gradient difference with capped forget loss + same sparsity penalty
  experiment.py  cached original / retrained / unlearned / random-init models
  measure.py     probes, relearning savings, silenced neurons, reactivation
pilot_lambda.py  step 1: choose λ values
run_sweep.py     step 2: the experiment (one JSON per run, resumable)
analyze.py       step 3: tables + figures
```

## Setup

```bash
pip install -r requirements.txt
```

**On Colab:** upload the zip, then run
```python
!unzip -q snn-unlearning-sparsity.zip && %cd snn-unlearning-sparsity
!pip install -q snntorch
```
and set *Runtime → Change runtime type → GPU*. MNIST downloads automatically on first use.

**Offline smoke test** (no download, about 5 minutes on a laptop CPU; small and
not for reporting):
```bash
python run_sweep.py --dataset digits --epochs 15 --lams 0 1 --seeds 0 --classes 3
python analyze.py
```

## Workflow

**1. Choose sparsity levels.**
```bash
python pilot_lambda.py --dataset mnist --lams 0 0.03 0.1 0.3 1 3
```
Pick about 4 λ values whose firing rates span a wide range (aim for 10× or more)
while test accuracy stays within about 2% of λ=0 and the dead-neuron fraction stays
reasonable. Models trained here are reused by the sweep.

**2. Pilot the two extremes first** (the go/no-go check):
```bash
python run_sweep.py --lams 0 1 --seeds 0 --classes 3 --reactivation
python analyze.py
```
If the dense and sparse ends differ clearly in savings, probe residual, or the
silenced-neuron and reactivation results, run the full sweep. If not, put the
silenced-neuron mechanism at the center of the project instead (see the proposal notes).

**3. Full sweep** (resumable; re-run the same command after an interruption):
```bash
python run_sweep.py --lams 0 0.1 0.3 1 --seeds 0 1 2 --classes 3 7 --reactivation
python analyze.py
```

## What gets measured (per run, in `results/run_*.json`)

| Key | Meaning |
|---|---|
| `models.*` | forget/retain test accuracy and firing stats (rate, fraction active, fraction dead) |
| `unlearning` | steps taken, whether the stopping rule was met, val-accuracy history |
| `probes` | logistic-regression probe ("c vs. not c") on each hidden layer: full-data and few-shot (20/class), accuracy and AUC, for original / unlearned / retrained / random-init, plus raw pixels |
| `probe_residual` | unlearned minus retrained probe score (the main decodability measure) |
| `relearn` | forget-accuracy curves while fine-tuning on 50 examples; `savings_auc` = unlearned minus retrained |
| `silenced` | for the top-20 class-selective neurons (and 20 random controls) per layer: firing to the forgotten class before and after, and change in incoming weights |
| `reactivation` | forget/retain accuracy when the selective neurons' gain is raised (equivalent to dividing their threshold by the gain) with **no training**; random controls for comparison |

## Things to check on real MNIST

* **Unlearning speed.** If `unlearn_steps` is always the first check (10), the
  forget class is wiped almost instantly and different λ values can't be told apart
  on that axis. Lower `unlearn_lr` (e.g. 3e-5) so unlearning takes tens to hundreds
  of steps, then compare the step counts across λ.
* **Probe ceiling.** Compare unlearned and retrained probe scores against `random_init`
  and `pixels`. If all of them are around 0.97 AUC or higher, the probe can't separate
  them; lean on the few-shot probe and on the savings and silencing measures.
* **Savings baseline.** Sparse *retrained* models may also learn a new class more
  slowly, which inflates `savings_auc` at high λ. Report the raw unlearned
  `steps_to_threshold` alongside savings, and look at `fig2_relearn.png`.
* **Dead neurons.** If the dead fraction rises a lot with λ, part of the "sparsity"
  is lost capacity rather than sparse coding. Say so, or choose smaller λ values.
* **Matched accuracy.** Keep original test accuracy within about 2% across λ.

Changing anything in `Config.tag()` (dataset, width, T, epochs, β) automatically
retrains models. For other config changes, delete `checkpoints/` (and `results/`) by
hand.
