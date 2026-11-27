# Experiment Spec: Where Does Random Feedback Break?

Nov 13, 2026 · @Kirk Mungai

## 1. Purpose and how to use this spec

This spec defines one study: how narrow and how deep a multilayer perceptron can get before learning with random feedback stops working. It is written so a coding agent (Claude Code) can build everything, three people can run the experiments independently (section 12), and the combined results can be turned into a research paper.

Save this document in the repository as `SPEC.md`. It is the source of truth.

**Rules for the coding agent**

1. Follow the spec. If something must change, make the change, then record what changed and why in `RESEARCH_LOG.md` under a `DEVIATION` heading.
2. Never invent, estimate or round a result by hand. Every number in a table, figure or document must be computed by code from the run files in `results/raw/`.
3. Never use the test set to choose anything (learning rate, epoch, architecture). Selection uses the validation set only.
4. Do not start a sweep until every test in section 9 passes.
5. Update `PROGRESS.md` at the end of every work session.
6. Within each worker's assignment, work through the tiers in order. Tier 1 alone is a complete study.
7. If a choice is not covered here and affects results, stop and ask the project owner.
8. The experiments are split into three worker slots (section 12), and one person can run any or all of them. Only the project lead changes this spec, the code or the configuration. Workers run the commands in section 12 and record problems in their own log.

## 2. Research questions and hypotheses

The study compares three learning rules on the same networks: backpropagation (BP), feedback alignment (FA) and direct feedback alignment (DFA).

| ID | Question |
| --- | --- |
| RQ1 | As one hidden layer is narrowed, how does the accuracy gap between random feedback and BP change? |
| RQ2 | Where in the network does alignment with the true gradient fail: before, at, or after the narrow layer? |
| RQ3 | Do FA and DFA fail differently? |
| RQ4 | As plain MLPs get deeper, does alignment fade, and do the hidden layers still learn anything useful? |
| RQ5 | Is the failure caused by the narrow layer carrying less information, or by it having too few weights to align? |

The hypotheses are fixed before any run. Report each as supported, refuted or inconclusive.

| ID | Hypothesis | Supported if |
| --- | --- | --- |
| H1 | The FA gap to BP grows as the bottleneck width k shrinks. | The paired gap at k = 8 exceeds the gap at k = 256, with a 95% interval excluding zero, on both datasets. |
| H2 | FA loses more alignment than DFA in layers before the bottleneck. | At k ≤ 16, mean gradient cosine in layers 1–2 is lower for FA than DFA, interval excluding zero. |
| H3 | Alignment in the earliest layers falls as depth grows, for both FA and DFA. | Layer-1 gradient cosine at depth 12 is lower than at depth 2, interval excluding zero. |
| H4 | At extreme width or depth, random feedback is no better than leaving hidden layers untrained. | Accuracy minus the frozen baseline is under 2 points at k = 2 or depth 12. |
| H5 | Limited alignment capacity alone, with full information flow, already hurts FA and DFA. | In the masking ablation (section 7), the gap to BP grows as fewer units are trainable. |

H2 is this project's own prediction and has not been tested before, as far as the literature check found.

**What is new here.** The bottleneck effect itself is not a new finding (see section 16). The contribution is a controlled map: a physically narrowed layer swept over eight widths, FA and DFA under identical conditions, alignment measured per layer, a frozen-layer control, and a direct comparison of the two candidate causes in RQ5.

## 3. Datasets and preprocessing

Two datasets are used, both loaded with `torchvision.datasets` and downloaded to `data/` (not committed to git).

| Dataset | Loader | Inputs | Classes |
| --- | --- | --- | --- |
| MNIST | `torchvision.datasets.MNIST` | 28×28 grey images | 10 |
| Fashion-MNIST | `torchvision.datasets.FashionMNIST` | 28×28 grey images | 10 |

- **Splits:** the official 60,000 training images are split into 50,000 train and 10,000 validation, using one fixed permutation (seed 12345) saved to `data/splits/<dataset>_split.npy`. The official 10,000 test images are the test set.
- **Preprocessing:** convert to float32, divide by 255, subtract the mean and divide by the standard deviation of the 50,000 training pixels (one scalar each), then flatten to 784 values.
- **No augmentation.**
- **Loading:** hold each full split as one tensor on the device. Shuffle the training indices each epoch with the run's data-order seed. Batch size 128; keep the last partial batch.
- **Autoencoder targets:** the preprocessed input itself.
- **Probe set:** the first 1,024 validation examples (after the fixed permutation), identical for every run on that dataset. All alignment measurements use it.

## 4. Architectures

All networks are plain fully connected MLPs with no residual connections, normalization layers or dropout. Hidden units use tanh. Output units are linear.

| Name | Layer sizes | Swept value |
| --- | --- | --- |
| BN-k (bottleneck classifier) | 784-256-256-k-256-10 | k = 256, 128, 64, 32, 16, 8, 4, 2 |
| D-L (depth classifier) | 784, then L layers of 256, then 10 | L = 2, 4, 6, 8, 12 |
| AE-k (autoencoder) | 784-256-k-256-784 | k = 256, 128, 64, 32, 16, 8, 4, 2 |

Hidden layers are numbered from 1 at the input side. In BN-k the bottleneck is hidden layer 3. In AE-k it is hidden layer 2.

- **Forward weights:** Glorot uniform. Biases start at zero.
- **Feedback matrices:** drawn once per run from Glorot uniform using their own shape, then fixed. They are never updated and never receive gradients.
- **Precision:** float32 for training. Tests use float64.

## 5. Learning rules

The three rules differ only in how the error signal `delta` reaches a hidden layer. Everything else is shared, including the optimizer. `B` is the batch size.

```
# Forward pass (rows are examples)
h[0] = x                                   # shape (B, n_0)
for l in 1..L:
    a[l] = h[l-1] @ W[l].T + b[l]          # W[l] has shape (n_l, n_{l-1})
    h[l] = tanh(a[l])
z = h[L] @ W[L+1].T + b[L+1]               # output, shape (B, n_out)

# Output error
classification: loss = mean cross-entropy;  e = (softmax(z) - onehot(y)) / B
autoencoder:    loss = mean((z - x)**2);     e = 2 * (z - x) / (B * 784)

# Error signal for each layer
delta[L+1] = e                                           # all three rules
BP : delta[l] = (delta[l+1] @ W[l+1])  * (1 - h[l]**2)
FA : delta[l] = (delta[l+1] @ FB[l+1]) * (1 - h[l]**2)   # FB[l+1]: fixed random, same shape as W[l+1]
DFA: delta[l] = (e @ DB[l])            * (1 - h[l]**2)   # DB[l]: fixed random, shape (n_out, n_l)

# Parameter update direction, for l in 1..L+1
gW[l] = delta[l].T @ h[l-1]
gb[l] = delta[l].sum(axis=0)
```

- In FA, `delta[l+1]` on the right-hand side is FA's own signal from the layer above, not BP's.
- The output layer receives the true gradient under all three rules.
- Implement the rules by hand under `torch.no_grad()`. Write `gW` and `gb` into each parameter's `.grad`, then call the shared optimizer.
- A fourth mode, **Frozen**, is the control: hidden layers stay at their initial values and only the output layer is trained.

## 6. Training protocol

Every run uses the same optimizer and schedule, so the learning rule is the only difference between methods.

| Setting | Value |
| --- | --- |
| Optimizer | SGD with momentum 0.9, no Nesterov, no weight decay |
| Batch size | 128 |
| Epochs | 30, fixed; no early stopping |
| Learning rate | Constant within a run; chosen per configuration as below |
| Reported epoch | The epoch with the best validation metric; the final epoch is also recorded |

**Seeds.** Main runs use seeds 0–4. Each seed sets three independent random streams:

- forward weight initialization: `seed`
- feedback matrices: `1000 + seed`
- data order: `2000 + seed`

BP, FA, DFA and Frozen runs with the same seed therefore start from identical forward weights and see identical batches. All comparisons between methods are paired by seed.

**Learning-rate selection.** A configuration is one combination of dataset, architecture and method.

1. **Reference grid.** For each dataset and method, at the reference architecture (BN-256, D-4 or AE-256), run seed 100 at learning rates 0.3, 0.1, 0.03, 0.01, 0.003 and 0.001. The best validation result gives `lr_ref`.
2. **Local grid.** For every configuration, run seed 100 at `lr_ref / 3`, `lr_ref` and `3 * lr_ref`. Pick the best on validation. If the pick sits at an edge of the local grid, extend one more step in that direction and repeat once.
3. **Main runs.** Run seeds 0–4 at the chosen rate.

A run whose loss becomes NaN or infinite is recorded as `diverged` and counts as the worst result for that learning rate. Seed 100 runs are pilots and never enter results tables.

## 7. Experiment tiers and run budget

The tiers are in priority order. Within each worker's assignment, finish one tier before starting the next (section 12).

| Tier | What it tests | Configurations | Seeds | Runs (with pilots) |
| --- | --- | --- | --- | --- |
| 1 | BN-k classifiers: BP, FA, DFA, Frozen × 8 widths × 2 datasets | 64 | 5 | about 510 |
| 2 | D-L classifiers: BP, FA, DFA, Frozen × 5 depths × 2 datasets | 40 | 5 | about 320 |
| 3 | AE-k autoencoders: BP, FA, DFA, Frozen × 8 widths × 2 datasets | 64 | 3 | about 380 |
| 4 | Ablations, listed below | about 40 | 3 | about 240 |

**Tier 4 ablations.** MNIST only, BN-k at k = 256, 32 and 4 unless stated.

- **4a. Alignment-capacity mask (tests H5).** Keep hidden layer 3 at 256 units, but update the incoming weights and bias of only m of them (m = 256, 64, 16, 4), chosen by a fixed random mask. The rest keep their initial weights. Information still flows through all 256 units. This repeats the manipulation of Launay et al. (2019) under this study's conditions.
- **4b. Activation.** ReLU hidden units with He uniform initialization, in place of tanh.
- **4c. Optimizer.** Adam, with the reference grid 0.01, 0.001 and 0.0001.
- **4d. Bottleneck position.** With k = 8, place the narrow layer at hidden layer 1, 2, 3 or 4.

**Budget.** The total is about 1,450 runs. A run should take 30–60 seconds on a Colab GPU with data held on the device, giving 12–24 GPU-hours. Phase 0 must time 10 real runs and write the measured projection to `PROGRESS.md`. If the projection exceeds 40 GPU-hours, cut Tier 2 and Tier 3 to 3 seeds before removing any configuration.

## 8. Measurements

Every run logs performance each epoch and alignment at fixed probe points. Measurements never change the weights.

**Each epoch**

- Training loss (mean over the epoch's batches).
- Validation and test loss. For classifiers, validation and test accuracy as well.
- Wall-clock seconds for the epoch.

**Alignment probes.** Taken at training steps 0, 10, 30, 100, 300 and 1,000, and at the end of every epoch, on the fixed probe set. At each probe, run one forward pass, then compute the BP quantities as the reference and the run's own rule using its feedback matrices.

| ID | Measure | Definition (per hidden layer l) |
| --- | --- | --- |
| M1 | Gradient cosine | Cosine between flattened `gW[l]` of the run's rule and of BP |
| M2 | Error-signal cosine | Mean and standard deviation, over probe examples, of the cosine between the rule's `delta[l]` and BP's `delta[l]` |
| M3 | Reference norm | Norm of BP's `gW[l]`. If below 1e-7, set `ref_floor = true`; M1 and M2 are then invalid for that layer |
| M4 | Weight alignment | FA: cosine between `W[l+1]` and `FB[l+1]`. DFA: cosine between `DB[l]` and the product `W[L+1] @ W[L] @ ... @ W[l+1]` |
| M5 | Saturation | Fraction of the layer's activations with absolute value above 0.99 |
| M6 | Update-size ratio | Norm of the rule's `gW[l]` divided by the norm of BP's |

For BP runs, M1 and M2 must equal 1 to within 1e-5. Frozen runs skip the probes. Report angles in degrees alongside cosines in the dossier.

**End of training**

| ID | Measure | Definition |
| --- | --- | --- |
| M7 | Linear readout | For each hidden layer, train a softmax classifier on that layer's activations for the training split (Adam, learning rate 0.001, batch 256, 20 epochs). Report its test accuracy and its gap to BP at the same width and seed. A linear probe on a very narrow layer is limited even for BP, so at k ≤ 4 only the gap is interpreted. Classifier tiers only |
| M8 | Effective dimension | Participation ratio of each layer's activations on the probe set: squared sum of the covariance eigenvalues divided by the sum of their squares |
| M9 | Reconstruction | Autoencoders only: test mean squared error, plus a PNG grid of 16 fixed test images and their reconstructions |

**Derived quantities**, computed during aggregation:

- **Gap to BP:** BP's test metric minus the method's, paired by seed.
- **Breakpoint k\*:** the largest k at which the mean gap exceeds 2 accuracy points and its 95% interval excludes zero.
- **Depth utility:** the method's test accuracy minus the Frozen baseline's, paired by seed. Under 2 points means training the hidden layers did not help.
- **Readout gap to BP:** BP's M7 minus the method's M7, per layer, paired by seed. This, not the absolute readout, is the figure used to judge information loss.
- **PCA baseline:** for each AE-k, the test error of PCA with k components fitted on the training split. This is the best any linear autoencoder can do.

## 9. Correctness tests

All tests live in `tests/` and run with `pytest`. No sweep starts until all pass.

1. **Manual BP matches autograd.** In float64, on a random batch, hand-computed `gW` and `gb` match `loss.backward()` to within 1e-8 relative error, for a classifier and an autoencoder.
2. **FA reduces to BP.** Setting `FB[l+1] = W[l+1]` gives gradients identical to BP.
3. **FA and DFA agree with one hidden layer.** With the same feedback matrix, the two give identical updates.
4. **BP self-alignment.** M1 and M2 equal 1 for a BP run.
5. **Feedback is frozen.** Feedback matrices are bit-identical before and after 100 training steps.
6. **Frozen mode.** Hidden weights are bit-identical before and after training; output weights change.
7. **Pairing.** Two methods with the same seed start from identical forward weights and see the same first three batches.
8. **Determinism.** The same configuration and seed run twice gives the same final validation loss to within 1e-6.
9. **Mask ablation.** Masked units' incoming weights are unchanged after training.
10. **Resume.** A sweep interrupted and restarted skips finished runs and does not duplicate any.
11. **Baseline sanity.** BP on BN-256 reaches at least 97.5% validation accuracy on MNIST and 87% on Fashion-MNIST in 30 epochs. Failure means a bug or a bad learning-rate grid.
12. **Smoke run.** One 2-epoch run per method writes every file listed in section 10.
13. **Parallel equivalence.** The same short runs give the same final validation loss, to within 1e-6, with `--parallel 1` and `--parallel 2`, and no run is done twice.
14. **Colab dry run.** `fab colab start --dry-run` prints every Colab CLI command it would run, in order, without contacting Colab.

## 10. Repository and run outputs

One git repository holds the code, the documents and the small result files. Large files stay out of git.

```
fa-bottleneck/
  README.md              what this is, how to reproduce
  WORKER_GUIDE.md        one-page guide for the people running experiments
  PROPOSAL.md            the short proposal
  SPEC.md                this document
  PROGRESS.md            current status (section 14)
  RESEARCH_LOG.md        dated history (section 14)
  pyproject.toml         makes `pip install -e .` work
  requirements.txt       pinned package versions
  assignments/
    RELEASE              the git tag every worker runs from
    w1.yaml  w2.yaml  w3.yaml    each worker's runs, in order
  configs/               one YAML file per tier, plus calibration.json
  src/fab/
    __main__.py          commands: plan, check, run, status, package, restore, collect, merge, colab (kaggle deferred)
    data.py              loading, splits, preprocessing
    models.py            MLP, initialization, feedback matrices
    rules.py             BP, FA, DFA, Frozen update directions
    train.py             one run from a config
    metrics.py           M1-M9
    sweep.py             runs a worker's assignment; resumable
    aggregate.py         results/raw -> results/tables/*.csv
    plots.py             tables -> results/figures/*
    dossier.py           builds report/RESULTS_DOSSIER.md
  tests/
  notebooks/
    colab_runner.ipynb
    kaggle_runner.ipynb
  kaggle/                kernel-metadata template for the deferred `fab kaggle`
  logs/                  one log per worker: w1.md, w2.md, w3.md
  data/                  downloaded datasets and splits    (not in git)
  runs/                  local run folders                 (not in git)
  submissions/           workers' zips, collected by lead  (not in git)
  results/
    raw/<worker>/        small files from every run        (in git)
    tables/              CSV tables                        (in git)
    figures/             PNG and PDF figures               (in git)
  report/
    RESULTS_DOSSIER.md   everything needed to write the paper
```

**Run folder.** Each run writes to `runs/<tier>/<run_id>/`, where

```
run_id = <tier>__<dataset>__<arch>__<method>__lr<rate>__s<seed>
example: t1__mnist__bn-k8__dfa__lr0.03__s2
```

| File | Contents |
| --- | --- |
| `config.json` | Every setting for the run, fully resolved |
| `env.json` | Worker slot, operator name, release tag, git commit hash, Python and package versions, GPU or CPU name, platform (local, Colab or Kaggle), start time |
| `metrics.jsonl` | One JSON line per epoch and per probe (schema below) |
| `summary.json` | Final and best-validation metrics, chosen epoch, status, total seconds |
| `ckpt_final.pt` | Forward weights, biases and feedback matrices at the end of training |
| `ckpt_init.pt` | The same at initialization. Seed 0 only |
| `recon.png` | Autoencoder runs only: the M9 image grid |
| `stdout.log` | Console output |
| `DONE` | Empty file written last. A run without it is treated as unfinished and rerun |

`metrics.jsonl` records have a `type` field:

```
{"type":"epoch","epoch":3,"step":1173,"train_loss":..,"val_loss":..,"val_acc":..,"test_loss":..,"test_acc":..,"seconds":..}
{"type":"probe","epoch":3,"step":1173,"layer":2,"grad_cos":..,"delta_cos_mean":..,"delta_cos_std":..,"ref_norm":..,"ref_floor":false,"weight_align":..,"saturation":..,"norm_ratio":..}
{"type":"final","layer":2,"readout_acc":..,"participation_ratio":..}
```

`summary.json` has `status` equal to `ok`, `diverged` or `failed`. Write files to a temporary name and rename, so an interrupted run never leaves a half-written file.

## 11. Weights, compute and reproducibility

**Model weights**

- Every run saves `ckpt_final.pt`. Seed-0 runs also save `ckpt_init.pt`. Other initial weights can be regenerated from the seed.
- Checkpoints are 1–4 MB each, about 3 GB in total, and never go in git. Each worker uploads their checkpoint zips to the shared Drive folder; the lead keeps the combined copy.
- `results/raw/CHECKPOINTS.csv`, built by `collect`, lists every checkpoint with its run ID, worker, file and SHA-256 hash.
- To share the work publicly, upload the combined checkpoints to a data archive such as Zenodo and put its link in `README.md`.

**Where things run**

- **Lead's machine (Windows laptop; VS Code connected to WSL, with Claude Code):** code, tests, the calibration value, collecting, merging, plotting and documents. A CPU is enough.
- **Experiment runs:** the lead on Colab Pro through the Colab CLI from WSL; teammates on Colab, Kaggle or any machine with Python, as set out in section 12.
- **Interruptions:** any session can end without warning. `fab run` skips finished runs and restarts unfinished ones. Where the run folder does not persist, such as Kaggle, `fab restore` comes first.
- **Syncing:** workers never push to git. The lead collects their zips, then commits `results/raw/<worker>/`.

**Reproducibility**

- Pin versions in `requirements.txt` and use Python 3.11. PyTorch is the exception: Colab and Kaggle come with a PyTorch 2.x build matched to their GPUs, so it is not reinstalled there. Its exact version is recorded in `env.json`.
- Set the Python, NumPy and PyTorch seeds, and use a dedicated `torch.Generator` for each of the three random streams in section 6.
- Enable deterministic PyTorch settings.
- All workers run from the same release tag. `check` and `run` refuse to start from any other commit or with local changes.
- Small numerical differences between GPU types are expected. Every configuration's methods and seeds run on one worker, so paired comparisons are unaffected. The GPU is recorded in `env.json`.
- `README.md` gives the commands that rebuild every table and figure from `results/raw/`.

## 12. Running the study across three people

The study is split into three worker slots, w1, w2 and w3. Three people can run one slot each, or one person can run any or all of them; the results are the same either way, because every run is independent and fully seeded. The project lead merges the results.

**Roles**

- **Project lead (worker w1):** builds and tests the code in Phase 0, tags the release, runs w1's assignment, collects everyone's results, merges them and maintains the documents.
- **Workers w2 and w3:** set up once, then run their own assignment with the commands below. They never change code, configuration or this spec.

**Running it alone, or taking over a slot**

A slot is a block of work, not a person. Anyone can run any slot, or all of them, with the same commands:

```
# run the whole study yourself, in priority order
python -m fab check --worker all
python -m fab run --worker all --hours 10

# or run some slots together, in priority order, e.g. w1 and w2
python -m fab run --worker w1,w2 --hours 10

# take over one slot, for example if a teammate drops out
python -m fab restore --worker w3 submissions/w3/w3_results_<latest>.zip
python -m fab run --worker w3
```

- `--worker` takes one slot, a comma-separated list of slots such as `w1,w2`, or `all`, in every command that has it.
- With a list or `all`, the chosen slots run together in priority order: all of their Tier 1 runs first, then Tiers 2, 3 and 4. Each run is still filed under its own slot, so merging works the same way.
- Running `w1,w2` first and leaving `w3` untouched keeps `w3` free to hand to a teammate later. Decide about a slot before anyone starts it; handing over an untouched slot needs no restore.
- Before taking over a slot that has been started, restore its latest submitted results so finished runs are skipped, and tell its previous operator to stop. Two people must never run the same slot at once.
- One person can run two slots at the same time on different platforms, for example w1 on Colab and w2 on Kaggle.
- Alone, the full study is about 1,450 runs and 12–24 GPU-hours (section 7). That fits the Nov 28–Dec 1 window only with long sessions, such as Colab Pro, or with slots run in parallel; otherwise apply the cut order in section 15.
- `check` asks for the operator's name once and stores it in `.fab_operator` (not in git), so every run records who ran it.

**Assignments**

Each worker owns whole blocks of configurations, pilot runs included, so no worker waits on another. The GPU-hour figures are estimates until Phase 0 times real runs.

| Worker | Assignment, in order | Runs | GPU-hours (est.) |
| --- | --- | --- | --- |
| w1 | Tier 1 MNIST, then Tier 3 MNIST | about 445 | 4–7 |
| w2 | Tier 1 Fashion-MNIST, then Tier 3 Fashion-MNIST | about 445 | 4–7 |
| w3 | Tier 2 (both datasets), then Tier 4 | about 600 | 5–10 |

- **No learning rate is shared between workers.** Each block runs its own reference grid (section 6). For Tier 4, w3 runs a reference grid for each ablation at its widest setting, which adds a few dozen pilot runs.
- **All methods and seeds of one configuration stay with one worker,** so paired comparisons always come from the same hardware.
- **Assignment files** `assignments/w1.yaml`, `w2.yaml` and `w3.yaml` list each worker's blocks in run order. `python -m fab plan --worker w2` prints the full run list.
- **Rebalancing:** the lead can move a configuration that has not started to another worker by editing these files and tagging a new release. A half-finished configuration is never moved.

**Platforms**

The lead's main platform is Colab Pro, driven from WSL on the lead's laptop with Google's Colab CLI. Teammates can use the Colab notebook in a browser, the Colab CLI on Linux, macOS or WSL, Kaggle, or a local machine. Kaggle is a fallback only, because its GPU queue can exceed three hours.

| Platform | GPU | Limits | Notes |
| --- | --- | --- | --- |
| Colab Pro via the Colab CLI (lead's main) | T4, or faster if chosen | 100 compute units a month; a T4 uses about 1.2 an hour, so about 84 T4-hours; Pro sessions run longer than free ones, but the limit is not published | Started and watched from VS Code in WSL with `fab colab`. The laptop must stay on and connected while it runs. Results live on Google Drive |
| Colab in the browser (free or Pro) | Usually a T4 | Free sessions up to 12 hours, often less; the browser tab must stay open; GPU not guaranteed on the free tier | For teammates. Run folder on Google Drive, so resuming is automatic |
| Kaggle (fallback) | One P100 or two T4s | About 30 GPU-hours a week; 12 hours per version; GPU queue can exceed three hours | Browser route only, using the Kaggle notebook. `fab kaggle` is deferred |
| Local machine | Any, or CPU only | None | Slower on CPU; `fab check` reports the time per run |

Sources: [Colab CLI README](https://github.com/googlecolab/google-colab-cli), [Colab compute units per hour (GPU per Hour, Sept 2026)](https://gpuperhour.com/blog/google-colab-alternatives), [Kaggle and Colab free-tier limits (AIMultiple, Nov 2026)](https://aimultiple.com/free-cloud-gpu), [Colab FAQ](https://research.google.com/colaboratory/faq.html).

**Commands for every worker**

```
# one-time setup (any platform)
git clone https://github.com/<owner>/fa-bottleneck.git
cd fa-bottleneck
git checkout v1.0              # the tag named in assignments/RELEASE
pip install -e .

# before the first run: tests, a 2-epoch smoke run and a calibration check
python -m fab check --worker w2

# run the assignment; stops cleanly when the time budget is used, then packages results
python -m fab run --worker w2 --hours 5

# progress
python -m fab status --worker w2

# make submission zips by hand (run also does this at the end of each session)
python -m fab package --worker w2

# new session without Drive (e.g. Kaggle): restore earlier results so finished runs are skipped
python -m fab restore --worker w2 path/to/w2_results_<timestamp>.zip
```

**Commands for the lead only**

```
python -m fab collect submissions/   # unpack all workers' zips into results/raw/<worker>/
python -m fab merge                  # check the inventory, then build tables, figures and dossier
python -m fab status --all           # progress across all workers
```

**What each command must do**

| Command | Behaviour |
| --- | --- |
| `check` | Refuses to continue unless the repository is at the release tag with no local changes. Runs the tests, a 2-epoch smoke run, and a calibration run: BP, MNIST, BN-256, seed 0, 2 epochs. Compares its final validation loss with the lead's value in `configs/calibration.json`; a difference above 1% stops the worker, who reports it to the lead. Writes the result and the measured seconds per run to the worker's log |
| `run` | Runs the slot given by --worker, pilots for a configuration before its main runs. With a list such as --worker w1,w2, or with --worker all, runs those slots together in priority order: all of Tier 1, then Tiers 2, 3 and 4. Skips runs with a `DONE` file. Uses the GPU if present, otherwise the CPU. With --parallel N, runs N processes at once (section 12). With `--hours`, starts no new run once the budget is used and lets the current one finish. Ends by running `package` |
| `status` | Shows planned, done, diverged, failed and remaining runs per tier, and the estimated time to finish |
| `package` | Writes `<worker>_results_<UTC time>.zip` (all small run files and the worker's log) and `<worker>_ckpts_<UTC time>.zip` (checkpoints) to the submit folder, then prints the next step |
| `restore` | Unpacks an earlier results zip into the run folder so finished runs are skipped |
| `collect` | Lead only. Unpacks every zip into `results/raw/<worker>/` and the checkpoint store, and updates `CHECKPOINTS.csv`. Rejects runs from another release tag. If the same run arrives twice from one operator, keeps the newest; if it arrives from two different operators, stops and reports it |
| `merge` | Lead only. Confirms every planned run is present exactly once with status `ok`, `diverged` or `failed`. Writes T10 with a worker column, then runs aggregation, plots and the dossier build |

**Where files go on each platform**

| Platform | Run folder | Submit folder |
| --- | --- | --- |
| Colab | `MyDrive/fa-bottleneck-runs/<worker>/` | `MyDrive/fa-bottleneck-runs/<worker>/submit/` |
| Kaggle | `/kaggle/working/runs/<worker>/` | `/kaggle/working/submit/` |
| Local | `runs/<worker>/` | `submit/` |

`FAB_RUNS_DIR` overrides the run folder on any platform.

**Submitting results.** After each session, and at least once a day, the worker uploads both new zips to their folder in the shared Google Drive folder `fa-bottleneck-submissions/`, whose link is in `WORKER_GUIDE.md`. Workers never push to git. Tier 1 zips are due by Nov 30, so the lead can start the main analysis.

**Running on Colab from WSL with the Colab CLI (the lead's main route).** Google's Colab CLI allocates a Colab GPU from a terminal and runs code on it. It supports Linux and macOS but not Windows, so on a Windows laptop it runs inside WSL 2.

One-time setup in WSL:

- Keep the repository in the WSL filesystem, for example `~/fa-bottleneck`, not under `/mnt/c`, which is slow.
- Install Python 3.11, git with GitHub access, the project (`pip install -e .`) and the Colab CLI (`pip install google-colab-cli`).
- Log the CLI in once, as its `--help` describes. If WSL cannot open a browser, copy the printed link into a Windows browser.
- Set Windows not to sleep while plugged in. The runtime is kept alive from the laptop, so sleep or a lost connection can end it. Finished runs are safe on Drive either way.

```
# start: allocate a GPU, mount Drive, launch the run, then keep watching
python -m fab colab start --worker all --parallel 2 --hours 20 --gpu T4

# check from another terminal
python -m fab colab status

# download the result zips into submissions/
python -m fab colab pull

# release the runtime so it stops using compute units
python -m fab colab stop
```

| Command | Behaviour |
| --- | --- |
| `colab start` | 1. Checks the compute-unit balance with `colab usage` and stops if it is too low for the requested hours, using the Phase 0 timing. 2. Allocates a runtime named `fab` with the requested GPU; refuses if a `fab` runtime already exists, so a slot never runs twice. 3. Mounts Google Drive on it. 4. On the runtime: clones the repository at the release tag, installs it, runs `fab check`, then launches `fab run` with the given options as a background process writing to the Drive run folder. 5. Stays in the foreground and polls every 10 minutes: prints progress, reconnects after network errors and keeps the runtime active. Ctrl+C detaches without stopping the runtime. When the run ends, it packages results to the Drive submit folder and releases the runtime unless `--keep` is given. `--dry-run` prints every Colab CLI command without running any |
| `colab status` | Shows the runtime's state and runs `fab status` on it |
| `colab pull` | Downloads the newest zips from the Drive submit folder into `submissions/<slot>/`, using a CPU runtime if no runtime is running |
| `colab stop` | Packages results, then releases the runtime |

The Colab CLI is new and its commands may change. The build uses the installed CLI's `--help` as the reference, and `env.json` records its version.

**Phase 0 checks for this route,** each recorded in `RESEARCH_LOG.md`:

1. The CLI logs in from WSL.
2. A T4 runtime can be allocated and Drive mounted without a browser prompt each time.
3. A background run keeps going after the command that started it returns.
4. A run survives a 5-minute network disconnect of the laptop. If it does not, the foreground poller must run for the whole session, and `WORKER_GUIDE.md` says so.

**Running on Kaggle (fallback).** Kaggle's GPU queue can exceed three hours, so it is a fallback only. The browser route below uses `notebooks/kaggle_runner.ipynb`, built in Phase 0. The `fab kaggle` command described below is deferred and is not built unless the lead asks for it later.

- **From VS Code (deferred):** use `fab kaggle`, below. It starts saved versions, checks on them, downloads results and carries finished runs forward.
- **From the browser:** open the notebook on Kaggle, set slot, hours and parallel in the first cell, choose GPU T4 ×2, turn on internet, and choose Save Version. When it finishes, download the zips from the Output tab, and add that output as an input to the next version; the notebook restores it automatically.

```
# one-time: install the Kaggle CLI and save a Kaggle API token as its documentation describes
pip install kaggle

# start a background run (a Kaggle saved version)
python -m fab kaggle push --worker all --parallel 2 --hours 11

# check on it
python -m fab kaggle status --worker all

# when it has finished: download the result zips into submissions/
python -m fab kaggle pull --worker all

# push again for the next 12-hour block; finished runs are carried forward and skipped
python -m fab kaggle push --worker all --parallel 2 --hours 11
```

`--hours 11` stops new runs an hour before Kaggle's 12-hour limit, so results are always packaged. A teammate uses the same commands with their own slot, for example `--worker w2`.

| Command | Behaviour |
| --- | --- |
| `kaggle push` | 1. Refuses if this slot group's kernel is still running, so a slot never runs twice. 2. Uploads the latest result zips for these slots from `submissions/` as a new version of the private dataset `<kaggle user>/fa-bottleneck-state`, creating it the first time. Checkpoints are not uploaded. 3. Builds the kernel folder from `kaggle/`: the runner notebook with slot, hours and parallel filled in, and `kernel-metadata.json` set to private, GPU on (two T4s), internet on, with the state dataset as an input. 4. Runs `kaggle kernels push`. The kernel is named `fa-bottleneck-<slots>`, so different slot groups can run as separate kernels. `--dry-run` does steps 1–3 without contacting Kaggle |
| `kaggle status` | Shows the kernel's state (queued, running, complete or error) and, once complete, how many runs it finished |
| `kaggle pull` | Downloads the finished version's output into `submissions/<slot>/` with `kaggle kernels output`, then prints the next step. The lead follows it with `fab collect`; a teammate uploads the zips to the shared Drive folder |
| Runner notebook | Clones the repository at the release tag and installs it, restores from the state dataset, runs `fab check` once per session, runs `fab run` with the given options, and packages results into `/kaggle/working/submit/` |

**Parallel runs (`--parallel N`).** `fab run --parallel N` starts N processes and assigns them to GPUs in turn, so on two T4s each process gets its own GPU.

- Each process takes the next available run in priority order and claims it with a lock file in the run folder, so no run is done twice.
- A configuration's main runs become available only after its pilot runs have chosen the learning rate. Until then, processes take other runs.
- Claims left by a crashed process are cleared at the next start.
- Results are the same with or without `--parallel`, because every run is seeded independently (test 13).
- Phase 0 times `--parallel 2` and `--parallel 3` on a single GPU, to see whether running more processes than GPUs helps.

**Running on Colab in the browser.** Open `notebooks/colab_runner.ipynb`, set the worker ID, choose a GPU runtime and run all cells. The run folder lives on Google Drive, so a new session continues where the last one stopped.

**Bug fixes after release.** If the lead finds a bug after runs have started:

1. Fix it, tag a new release (for example v1.1) and log a `BUG` entry in `RESEARCH_LOG.md` listing the affected runs.
2. List the runs to redo in `assignments/RERUN_v1.1.yaml`.
3. Workers check out the new tag and run `fab run` again; it reruns only those runs.

Runs from different releases never appear in the same table.

**WORKER\_GUIDE.md.** The lead writes a one-page guide for w2 and w3 containing:

- the project in three sentences;
- which platform to use and how to set it up;
- the commands above;
- how and when to submit;
- what to do when something fails;
- who to contact.

## 13. Tables, figures and statistics

`aggregate.py` builds every table from `results/raw/`, and `plots.py` builds every figure from the tables. Nothing is edited by hand.

**Statistics**

- Report the mean and sample standard deviation over seeds, with the number of seeds.
- Compare methods on paired differences by seed. Give a 95% confidence interval from the t distribution.
- With 5 seeds the intervals are wide. Describe results as supported, refuted or inconclusive, and avoid the word "significant" unless the interval supports it.
- Exclude `diverged` and `failed` runs from means, and report how many were excluded in every table.
- Mark any alignment value with `ref_floor = true` as invalid and leave it out of means.

**Tables** (CSV in `results/tables/`, also rendered as Markdown inside the dossier)

| ID | File | Contents |
| --- | --- | --- |
| T1 | `t1_bottleneck.csv` | Test accuracy by dataset, k and method; gap to BP; depth utility |
| T2 | `t1_breakpoints.csv` | Breakpoint k\* for FA and DFA on each dataset |
| T3 | `t1_alignment.csv` | Final M1, M2, M4, M5, M6 by dataset, k, method and layer |
| T4 | `t1_readout.csv` | M7 (absolute and as the gap to BP) and M8 by dataset, k, method and layer |
| T5 | `t2_depth.csv` | Test accuracy, gap and depth utility by dataset, L and method |
| T6 | `t2_alignment.csv` | Final M1 and M2 by dataset, L, method and layer |
| T7 | `t3_autoencoder.csv` | Test error by dataset, k and method, with the PCA and Frozen baselines |
| T8 | `t4_ablations.csv` | Results of ablations 4a–4d |
| T9 | `learning_rates.csv` | Chosen learning rate for every configuration, with the pilot results |
| T10 | `run_inventory.csv` | Planned, finished, diverged and failed runs for every configuration, with the worker who ran them |
| T11 | `hypotheses.csv` | For H1–H5: the statistic, its interval and the verdict |

**Figures** (each saved as 300-dpi PNG and as PDF in `results/figures/`)

| ID | Shows |
| --- | --- |
| F1 | Test accuracy against k for BP, FA, DFA and Frozen; one panel per dataset |
| F2 | Gap to BP against k for FA and DFA, with 95% intervals |
| F3 | Heatmaps of final gradient cosine (M1), layer by k; one panel each for FA and DFA |
| F4 | Gradient cosine over training steps for each layer, at k = 256, 32 and 4 |
| F5 | Linear readout gap to BP (M7) at each layer against k |
| F6 | Test accuracy against depth L for all four modes |
| F7 | Final gradient cosine against layer index, one line per depth; panels for FA and DFA |
| F8 | Autoencoder test error against k, with the PCA baseline |
| F9 | Sample reconstructions at k = 32 and k = 2 for each method |
| F10 | Mask ablation 4a: gap to BP against the number of trainable units, beside the same curve for physical width from F2 |
| F11 | Appendix: validation curves for every Tier 1 configuration |

**Figure style**

- Use one fixed colour per method in every figure, from a colour-blind-safe palette. Also vary line style or marker, so figures work in greyscale.
- Plot k and L on a base-2 log axis with the actual values as tick labels.
- Show the mean as a line with markers and one standard deviation as a shaded band, unless the figure states otherwise.
- Label axes in plain words with units. No titles inside the image; captions go in the documents.
- For each figure, write `results/figures/<ID>.caption.md` holding a one-sentence caption and the table it was drawn from.

## 14. Project documents

Three living documents record the project. They have different jobs and must not be merged.

| Document | Answers | Written by | Updated |
| --- | --- | --- | --- |
| `PROGRESS.md` | Where is the project right now? | Lead | After each merge and work session; overwritten |
| `RESEARCH_LOG.md` | What happened, in order, and why? | Lead | Whenever something happens; append only. Worker log entries are copied in at each merge |
| `logs/<worker>.md` | What happened in this worker's sessions? | Each worker; `check` and `run` also add entries | Every session; append only |
| `report/RESULTS_DOSSIER.md` | What was done and found, in full? | Lead, with `dossier.py` | Regenerated after each merge |

The dossier is the document to hand to any AI or person to write the paper.

**PROGRESS.md** is short and always current:

```
# Progress
Last updated: <date and time>, commit <hash>

## Phase status
| Phase | Status | Notes |

## Runs
| Worker | Tier | Planned | Done | Diverged | Failed | Remaining |

## Compute
Measured seconds per run, GPU-hours used, GPU-hours projected to finish

## Latest findings (3-5 bullets, each citing a table or figure)

## Blockers and open questions for the project owner

## Next steps
```

**RESEARCH\_LOG.md** is a dated journal. Entries are never edited or deleted; corrections are new entries. Use these entry types:

- `DECISION`: a choice the spec left open, and the reason.
- `DEVIATION`: any departure from the spec, the reason, and which results it affects.
- `BUG`: what was wrong, when it was introduced and fixed, and which runs were rerun.
- `OBSERVATION`: something noticed in the results, with the file it came from.
- `FAILURE`: runs that diverged or crashed, and what was done.
- `SESSION`: a two-line summary at the end of each work session.

**RESULTS\_DOSSIER.md** must stand alone. A reader with no access to the repository or this conversation should be able to write an accurate paper from it. `dossier.py` assembles the generated parts; the agent writes the prose parts and marks them clearly. Required sections:

1. **Summary.** The question, the method in three sentences, and the main findings with their numbers.
2. **Background and motivation.** The biological neuron, the perceptron, backpropagation and the weight transport problem, FA and DFA, and the prior bottleneck and depth reports. Written for a reader new to the topic.
3. **Research questions and hypotheses.** Copied from section 2.
4. **Methods as actually run.** Datasets, architectures, the rules as equations, training protocol, learning-rate selection, seeds, measurements. Where practice differed from the spec, describe what was done.
5. **Results.** Every table T1–T11 rendered in Markdown. Every figure listed with its file path, its caption, and a plain-language reading of what it shows.
6. **Hypothesis verdicts.** For H1–H5: the statistic, the interval, the verdict, and one sentence of interpretation.
7. **Unexpected and negative results.** Anything that did not fit, including things that failed.
8. **Deviations and bugs.** Collected from the research log.
9. **Limitations and threats to validity.** Start from section 15 and add what the work revealed.
10. **Relation to prior work.** How each result agrees or disagrees with the papers in section 16.
11. **Suggested future work.** Including the follow-up question of how much exact feedback is needed to repair the failures.
12. **Reproducibility appendix.** Release tag, commit hash, each worker's platform and hardware, which worker ran which runs, total compute, the commands to rebuild everything, and where the checkpoints are stored.
13. **Glossary.** Every technical term used, in one sentence each.
14. **References.** Full citations with links.
15. **Use of AI tools.** Which tools wrote code, ran experiments or drafted text, for disclosure in the paper.

**Rules for the dossier**

- Every number must match a CSV in `results/tables/`. Cite the table ID beside each claim.
- Separate what was measured from what is interpretation. Label interpretation as such.
- Do not claim a cause that the experiments did not test.
- Report results that contradict the hypotheses as prominently as those that support them.

`README.md` and `PROPOSAL.md` are written once. `README.md` is updated at the end with the reproduction commands.

## 15. Phases, risks and limitations

The work runs in five phases between Nov 25 and Dec 6. Each phase has a gate that must be met before the next begins.

| Phase | Dates | Who | Work | Gate |
| --- | --- | --- | --- | --- |
| 0. Build | Nov 25–27 | Lead | Code, tests, notebooks, assignment files, `WORKER_GUIDE.md`, calibration value, 10 timed runs, Colab CLI checks (section 12); tag v1.0 | All section 9 tests pass; calibration recorded; time projection per worker written |
| 1. Hand-off | Nov 28 | All | Each worker sets up and passes `fab check` | Three passing checks in the worker logs |
| 2. Runs | Nov 28–Dec 1 | All | w1 and w2: Tier 1, then Tier 3. w3: Tier 2, then Tier 4. Tier 1 zips submitted by Nov 30 | Every assignment finished, or cut by the order below |
| 3. Merge and analysis | Dec 1–2 | Lead | Collect, merge, T1–T11, F1–F11, hypothesis verdicts, dossier | Dossier complete and checked against the tables |
| 4. Paper | Dec 3–6 | Lead and co-authors | Write the paper from the dossier | Paper submitted |

The build falls over the Thanksgiving holiday, so the hand-off date is the one to protect. If time runs short on Dec 1, cut in this order: Tier 2 down to 3 seeds, then ablations 4b and 4c, then depth 12. Tier 1 must finish; on its own it answers RQ1–RQ3.

**Risks and how the design handles them**

| Risk | Mitigation |
| --- | --- |
| BP also gets worse at small k, hiding the effect | Report the gap to BP, the readout gap to BP and the PCA baseline, never raw accuracy alone |
| A method looks bad only because its learning rate was wrong for that width or depth | Learning rate re-chosen for every configuration; all pilot results kept in T9 |
| Alignment falls late in training simply because the error is nearly zero | Report alignment over the whole of training (F4) and the reference norm (M3), not only the final value |
| Five seeds give wide intervals | Paired comparisons; verdicts allow "inconclusive"; add seeds 5–9 to Tier 1 only if a key verdict is borderline and time allows |
| BP itself trains poorly at depth 12 with tanh | Depth utility is only meaningful where BP beats Frozen; state this where it applies |
| A Colab or Kaggle session ends mid-run, or a weekly quota runs out | Resumable runs with `DONE` markers, the `--hours` budget and `restore`; workers can switch between Kaggle and Colab |
| A worker's setup differs and silently changes results | Release tag enforced by `check` and `run`; calibration run compared with the lead's value; environment recorded for every run |
| Results are lost before they are submitted | `package` after every session; on Colab the run folder lives on Google Drive |
| A worker becomes unavailable | The lead moves that worker's unstarted configurations to another worker by editing the assignment files |
| Workers get different GPU types | All methods and seeds of a configuration run on one worker; GPU recorded in `env.json`; stated as a limitation |
| A bug is found after runs finish | Log it as `BUG`, release a fixed version, rerun every affected run (section 12), and keep the old runs in a dated archive folder |
| Time overrun | Tiers are in priority order; cut seeds before configurations |
| The Colab runtime stops because the laptop sleeps or loses its connection | Laptop set not to sleep while plugged in; fab colab start keeps polling and reconnects; finished runs are on Drive and the next start resumes from them |

**Known limitations to state in the paper**

- Small images and small fully connected networks only. The results are evidence about a mechanism, not proof that it holds at scale.
- One optimizer and one activation in the main tiers; the ablations cover a subset.
- Narrowing a layer changes both information flow and alignment capacity. Ablation 4a separates them at three widths only.
- Cosine with the BP gradient is an imperfect guide to whether learning is useful, which is why the Frozen baseline and readout are included.
- FA and DFA are abstract models. The study says which versions of the random-feedback idea stay plausible, and makes no direct claim about real neurons.

## 16. Related work and references

The bottleneck and depth effects have been reported before in separate, narrower settings. This study must be positioned against them accurately.

| Paper | What it showed | How this study differs |
| --- | --- | --- |
| [Launay, Poli and Krzakala (2019)](https://arxiv.org/abs/1906.04554) | Named a "bottleneck effect" for DFA. In a 3-layer, 800-unit network on CIFAR-10, limiting how many units in the second layer received gradients reduced alignment and accuracy below roughly 100 units. [Code](https://github.com/lightonai/principled-dfa-training) | DFA only, one manipulation. Here: physically narrow layers, FA beside DFA, per-layer alignment, and their manipulation repeated as ablation 4a |
| [Lansdell, Prakash and Kording (2019)](https://arxiv.org/abs/1906.00889) | FA performed poorly on a 784-200-2-200-784 MNIST autoencoder and did not separate digits in the 2-unit layer | One width, FA only. Here: eight widths, with DFA and a PCA baseline |
| [Hinton (2022)](https://arxiv.org/abs/2212.13345) | Remarks in a footnote that random feedback is especially poor with narrow bottlenecks | A remark with no experiment; H1 tests it |
| [What accuracy and gradient cosine miss (2026)](https://arxiv.org/abs/2606.21126) | In residual MLPs on CIFAR, FA's deep-layer cosine fell from about 0.96 at 2 blocks to 0.09 at 12; DFA's deep-block cosine stayed near zero. Recommends per-layer cosine, a reference-norm check and a frozen-block baseline. Widths 128–512 only | Plain MLPs, simpler data, and narrow layers. Their three recommendations are adopted as M1, M3 and the Frozen mode |
| [Caillon et al. (2026), GrAPE](https://openreview.net/pdf/469e300076aa4ad9af36fcf14cb3601297c35b80.pdf) | Learned feedback plus occasional exact BP steps recovers much of the lost accuracy in deep networks | Basis for the follow-up question; not tested here |

**Foundational and background references**

- Rosenblatt (1958), [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519)
- Rumelhart, Hinton and Williams (1986), [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0)
- Crick (1989), [The recent excitement about neural networks](https://www.nature.com/articles/337129a0)
- Lillicrap et al. (2016), [Random synaptic feedback weights support error backpropagation for deep learning](https://www.nature.com/articles/ncomms13276)
- Nøkland (2016), [Direct feedback alignment provides learning in deep neural networks](https://arxiv.org/abs/1609.01596)
- Bartunov et al. (2018), [Assessing the scalability of biologically-motivated deep learning algorithms and architectures](https://arxiv.org/abs/1807.04587)
- Crafton et al. (2019), [Direct feedback alignment with sparse connections for local learning](https://arxiv.org/abs/1903.02083)
- Launay et al. (2020), [Direct feedback alignment scales to modern deep learning tasks and architectures](https://arxiv.org/abs/2006.12878)
- Lillicrap et al. (2020), [Backpropagation and the brain](https://www.nature.com/articles/s41583-020-0277-3)
- Refinetti et al. (2021), [Align, then memorise: the dynamics of learning with feedback alignment](https://arxiv.org/abs/2011.12428)

**Before writing the paper**

- The five papers in the table were read for this spec, the first two only in the sections quoted. The background list was not re-read; check each claim against the paper before citing it.
- Read Launay et al. (2019) section 4.2 and Lansdell et al. (2019) section 4.2 in full, since they are the closest prior work.
- Run a fresh literature search for "feedback alignment bottleneck" and "feedback alignment depth" and add anything new to the dossier.
