# Research log

Dated journal (SPEC section 14). Entries are never edited or deleted; corrections are new
entries. Types: DECISION, DEVIATION, BUG, OBSERVATION, FAILURE, SESSION. Decision IDs (D-xx)
are referenced from the code.

### 2026-11-27 DECISION D-01: PROPOSAL.md is not created
SPEC section 10 lists `PROPOSAL.md`, but the project owner instructed that it is not part of this
repository. Nothing in the code depends on it.

### 2026-11-27 DECISION D-02: Python and package versions
Python 3.11.18 locally, in a `uv` virtual environment (`.venv`), with the CPU build of torch 2.15.0.
`pyproject.toml` accepts Python >= 3.10 and gives lower bounds only, so `pip install -e .` on Colab and
Kaggle keeps their preinstalled CUDA build of torch (SPEC section 11 allows this for torch). Colab's
Python is not 3.11; the actual Python and torch versions are recorded in every run's `env.json`.
`requirements.txt` pins the exact local versions.

### 2026-11-27 DECISION D-03: run folder layout
SPEC section 10 says `runs/<tier>/<run_id>/` and section 12 says the run folder is per worker. Runs live in
`<runs root>/<worker>/<tier>/<run_id>/`. `FAB_RUNS_DIR` sets the runs root (default `runs/` locally,
`MyDrive/fa-bottleneck-runs/` on Colab, `/kaggle/working/runs/` on Kaggle).

### 2026-11-27 DECISION D-04: worker logs live in the run folder
SPEC section 14 says `check` and `run` append to `logs/<worker>.md`, which is in git, while section 11 says
`check` and `run` refuse to start with local changes; the second command would always refuse. The worker log is
kept at `<runs root>/<worker>/LOG.md` (on Drive for Colab), included in every results zip, and `collect`
copies the newest one into `logs/<worker>.md`.

### 2026-11-27 DECISION D-05: dependencies
numpy, torch, torchvision, pyyaml, matplotlib, scipy (t-distribution intervals), pandas (aggregation) and
pytest. Approved by the project owner.

### 2026-11-27 DECISION D-06: learning-rate ladder and selection details
`lr_ref / 3` and `3 * lr_ref` fall off the reference grid (e.g. 0.1 / 3 = 0.0333). The local grid instead uses
one step either side on the 1-3 ladder (..., 1, 0.3, 0.1, 0.03, 0.01, ...), which is the reference grid's own
spacing; approved by the project owner. The edge extension happens at most once; if the extended rate is again
best, it is accepted. Selection metric: best-epoch validation accuracy for classifiers (ties -> lower validation
loss), best-epoch validation MSE for autoencoders; remaining ties go to the lower learning rate. Diverged and
failed pilots rank worst; if all are, the lowest rate is chosen and the case shows in T9.

### 2026-11-27 DECISION D-07: names in run IDs
Datasets are `mnist` and `fmnist`. Tier 4 variants are encoded in the architecture field:
`bn-k256-mask<m>` (4a), `bn-k<k>-relu` (4b), `bn-k<k>-adam` (4c), `bn-k8-pos<p>` (4d).

### 2026-11-27 DECISION D-08: Tier 4 composition (52 configurations)
The owner allowed all four methods in Tier 4. Frozen is kept in 4b, 4c and 4d but left out of 4a: with hidden
layers untrained, a Frozen run is identical for every mask size m, so it would add four copies of the same
configuration. 4a: 4 x 3 = 12; 4b: 3 x 4 = 12; 4c: 3 x 4 = 12; 4d: 4 x 4 = 16; total 52.

### 2026-11-27 DECISION D-09: mask ablation 4a
The mask is drawn once per run from a fourth random stream, seed `3000 + seed` (same mask for every method with
that seed). Masked units' incoming weights and bias get a zero update; their error signals still flow to lower
layers. BP runs are masked identically, and the 4a gap is measured against masked BP, mirroring how physical
width affects BP too. Alignment probes (M1, M2, M6) compare the rule's unmasked signal with BP's.

### 2026-11-27 DECISION D-10: ablation 4b (ReLU)
He-uniform initialisation for hidden-layer weights only; the output layer and all feedback matrices stay
Glorot-uniform (SPEC section 4 says feedback is always Glorot). The derivative is the ReLU step function. M5
(saturation) is reported as the fraction of exactly-zero activations, since |h| > 0.99 means nothing for ReLU.

### 2026-11-27 DECISION D-11: ablation 4d reference grid
All 4d settings have k = 8, so there is no "widest" setting. The reference grid runs at position 3, which is
the standard BN-8 layout.

### 2026-11-27 DECISION D-12: M7 linear readout details
Readout weights start at zero; batches are shuffled with a fifth stream, seed `5000 + seed`. The readouts of
all layers are trained together with separate parameters, which is mathematically identical to training them
one by one (each layer has its own loss term; Adam is per element); a test confirms identical accuracies.
Readouts use the final weights (end of training). Pilot runs (seed 100) skip M7, since they never enter
results tables.

### 2026-11-27 DECISION D-13: reported epoch and AE gap sign
The headline test metric is the one at the best-validation epoch (D-06 metric); the final epoch is also
recorded. M7, M8, M9 and the checkpoints use the final weights. For autoencoders the gap to BP is
`method MSE - BP MSE`, so a positive gap means worse, matching the classifier convention.

### 2026-11-27 DECISION D-14: scratch folder on Colab
On Colab a run is written to local disk (`/content/fab_scratch`) and copied into the Drive run folder when it
finishes, with `DONE` written last. This keeps Drive traffic small and never leaves a half-written run on
Drive. Elsewhere runs write straight into the run folder, every file via a temporary name and rename.

### 2026-11-27 DECISION D-15: divergence and failures
Divergence is checked every 50 steps on the accumulated training loss and at every epoch end (training,
validation and test loss); a non-finite value stops the run as `diverged`. A Python exception during a run
records `failed`, and `DONE` is still written so the run is not retried forever; `fab run --retry-failed`
reruns failed runs. A process that dies (no `DONE`) is rerun at the next start.

### 2026-11-27 DECISION D-16: how --parallel claims runs
One parent process plans, writes the `LOCK` claim in the run folder and hands the run to one of N long-lived
worker processes (assigned to GPUs in turn). This avoids processes racing to create lock files on Google
Drive's file system. Stale `LOCK` files are cleared at every start.

### 2026-11-27 DECISION D-17: hypothesis verdict rules
Each hypothesis is evaluated in cells with a paired 95% t-interval by seed. A cell is supported if the interval
excludes zero in the predicted direction, refuted if it excludes zero the other way, inconclusive otherwise.
A hypothesis is supported if all cells are supported, refuted if any is refuted. Cells: H1 per dataset (FA gap
at k=8 minus gap at k=256); H2 per dataset (final M1 averaged over k in {16,8,4,2} and layers 1-2, FA minus
DFA); H3 per dataset and method (final layer-1 M1 at L=12 minus L=2); H4 per setting (k=2, L=12), dataset and
method, supported if the interval of (accuracy - Frozen) lies entirely below 2 points, refuted if entirely at
or above 2; H4 overall is supported if supported at k=2 or at L=12 (the hypothesis says "or"); H5 per method
(gap to masked BP at m=4 minus at m=256). Approved by the project owner.

### 2026-11-27 DECISION D-18: PCA baseline
Computed by `aggregate.py` from the datasets themselves (mean-centred PCA with k components fitted on the
50,000 training images, test MSE in the same preprocessed space as the autoencoder loss), cached in
`results/tables/pca_baseline.csv`. It is the one number not derived from run files, because it involves no
training.

### 2026-11-27 DECISION D-19: supplementary tables
F4 and F11 need per-step and per-epoch curves that T1-T11 do not hold, so aggregation also writes
S1 `t1_alignment_curves.csv`, S2 `t1_val_curves.csv` and S3 `pca_baseline.csv`. F9 is drawn directly from the
`recon.png` files of seed-0 Tier 3 runs. `runs.csv` (one row per run) feeds the reproducibility appendix.

### 2026-11-27 DECISION D-20: getting the code onto Colab
`fab colab start` makes a `git bundle` of the release tag locally, uploads it with `colab upload` and clones it
on the runtime. The repository need not be public and no GitHub token is needed on Colab. All remote steps use
`colab exec` (Python sent to the kernel), so no SSH key is needed. Repository URL for the README and
notebooks: https://github.com/francismungai/fa-bottleneck.

### 2026-11-27 DECISION D-21: fixed learning rates for checks
Test 11 (baseline sanity) tries lr 0.03, then 0.1, then 0.01, and passes as soon as one reaches the threshold;
it turns probes and readout off for speed. The calibration run (BP, MNIST, BN-256, seed 0, 2 epochs) uses lr
0.03. `fab check` runs the whole test suite, including the two 30-epoch test-11 runs.

### 2026-11-27 DECISION D-22: development mode
`check`, `run` and `colab start` accept `--allow-dev` for Phase 0 work before the release tag exists. Such runs
are labelled `dev-<commit>[-dirty]` and `collect` rejects them.

### 2026-11-27 DECISION D-23: submission zips
Results zips are cumulative (every finished run of the slot plus its log), so the newest one is enough to
restore. Checkpoint zips are incremental: each holds only checkpoints not in an earlier checkpoint zip of the
slot. `FAB_SUBMIT_DIR` overrides the submit folder.

### 2026-11-27 DECISION D-24: releases after a bug fix
SPEC section 12 says `collect` rejects runs from another release, but also that after a fix (e.g. v1.1) workers
rerun only the affected runs. `assignments/RERUN_<tag>.yaml` therefore lists `release`, `supersedes` and
`runs`. `collect` accepts the current release plus superseded releases, except for runs listed for rerun, which
must come from the new release. `fab run` moves a superseded run into `<worker>/archive/<UTC time>/` before
rerunning it.

### 2026-11-27 DECISION D-25: merge with an incomplete inventory
`fab merge` reports missing or duplicated runs and continues, so a partial analysis (e.g. Tier 1 on Nov 30) is
possible; `fab merge --strict` stops instead. Missing runs show in T10.

### 2026-11-27 DECISION D-26: numerical details of the probes
Cosines are computed in float64 from the float32 tensors. M2's per-example standard deviation is the
population SD. A per-example cosine with a zero vector is undefined and dropped. M8 uses the sample covariance
of the probe-set activations.

### 2026-11-27 DECISION D-27: probe and epoch numbering
Epoch records are numbered 1-30 and carry the step count at the end of the epoch (391 steps per epoch). A probe's
`epoch` field is the number of completed epochs (0 for steps 0-300, 2 for step 1,000).

### 2026-11-27 DECISION D-28: extra command `fab calibrate`
Lead only. Computes the calibration run's final validation loss, and with `--write` records it in
`configs/calibration.json`. Not in SPEC section 12, but needed to produce the value `check` compares against.

### 2026-11-27 DECISION D-29: dossier prose
`dossier.py` builds every generated part now. Prose sections are read from `report/prose/<name>.md`, marked as
agent-written, and appear as clearly marked placeholders until written in Phase 3.

### 2026-11-27 DECISION D-30: Kaggle
`fab kaggle` is not built (deferred). `kaggle/` holds only the kernel-metadata template from the file layout,
and `notebooks/kaggle_runner.ipynb` is the browser route.

### 2026-11-27 OBSERVATION: M7 readout cost
A first readout implementation re-ran the network for every readout batch and took 28 s for BN-8 and 37 s for
D-12 on the lead's CPU, longer than training itself. Precomputing the activations once and training all heads
with one batched matmul gives identical accuracies in 7.5 s and 20 s.

### 2026-11-27 OBSERVATION: Colab CLI login from WSL (Phase 0 check 1)
`colab usage` and `colab sessions` fail from this WSL shell: the CLI (google-colab-cli 0.8.0, installed as a
uv tool) cannot read its OAuth token because no OS keyring backend exists in WSL, so every command starts a
new browser login and aborts when no code is entered. Check 1 has not passed yet. A likely fix is adding the
`keyrings.alt` file backend to the CLI's environment and logging in once; awaiting the owner's approval.

### 2026-11-27 BUG: M7 readout failed on CUDA under deterministic mode
Introduced in the readout rewrite (commit 7daa3c2's parent series, `metrics.linear_readout`), found on the first
Colab T4 timing run: the readout's 3-D `cross_entropy` uses `nll_loss2d`, which has no deterministic CUDA
kernel, so every classifier main run ended `failed` on GPU (pilots and autoencoders, which have no readout, were
fine). CPU tests could not see it. Fixed by flattening the logits to 2-D (identical mathematics; the
separate-heads equivalence test still passes). No study runs were affected (none had started). `fab check` runs
the smoke test and calibration on the GPU, which would have caught it on any worker's GPU.

### 2026-11-27 OBSERVATION: Colab CLI Phase 0 checks (T4)
Check 1 (login from WSL) passes after adding `keyrings.alt` to the CLI's uv tool environment (owner approved)
and one interactive login; later commands reuse the stored token. Check 2: a T4 allocates in about 15 s, but
`colab drivemount` hangs at Google's Drive credential-propagation step when run from a script (no prompt is
visible); pending an interactive test by the owner. Check 3 passes: a process launched with
`start_new_session=True` through `colab exec` keeps running after the command returns. Check 4 passes: with no
contact at all for 6 minutes the background job went from 1 to 19 finished runs, so the poller is not required
for the runtime to keep working over a short disconnect. The runtime reported torch 2.14.1+cu130 on Python 3.13.

### 2026-11-27 OBSERVATION: Phase 0 timing (10 standard real runs, 30 epochs, full probes and readout)
Source: `python -m fab.timing`; raw files in runs/phase0_timing/ (not in git), summary in configs/compute.json.
Lead's laptop CPU (i7-1165G7): 50.5 s per run at --parallel 1 (Frozen 26 s, D-12 126 s). Colab T4 (torch
2.14.1+cu130, Python 3.13, 2 vCPUs): steady-state 24.5 s per run at --parallel 1, 20.1 s at 2, 19.6 s at 3; the
small networks are limited by CPU/Python overhead, not the GPU, so more processes give little. Compute-unit rates
measured with `colab usage` while allocated: T4 1.24 CU/h, L4 2.33 CU/h. Projected whole study (about 1,780 runs
including an assumed extension pilot for half the configurations): 8.4 h and 10.4 CU on one T4 at --parallel 3
(171 runs per CU), 8.7 h / 10.8 CU at --parallel 2, 10.3 h / 12.8 CU at --parallel 1; 24 h on the laptop CPU.
Well under the 40 GPU-hour limit in SPEC section 7, so no seed cuts are needed.

### 2026-11-27 FAILURE: L4 timing runtime lost
The L4 timing runtime (session `fab-timing`) disappeared about 25 minutes after allocation, at about 22:55 UTC,
after 26 of 30 timing runs; its kernel then returned 404 and its timing files were lost with the VM. Partial
evidence (one surviving per-run time, 25.7 s vs 24.5 s on the T4, and progress counts matching the T4's pace)
shows the L4 is no faster for these networks while costing 1.9x the T4 rate, so the L4 timing was not repeated.
Possibly related: another L4 runtime on the account, not created by this session, appeared around then. This
shows a runtime can vanish without warning; run folders on Drive (or packaged zips) are what preserve results.

### 2026-11-27 DECISION D-31: recommended Colab setting
Colab T4 at --parallel 2 for workers (164 runs per CU; --parallel 3 adds about 4% for more memory and CPU
contention). L4 and faster GPUs are not worth their rate for this study.

### 2026-11-27 OBSERVATION: correction to the BUG entry above
The readout code with the CUDA problem was introduced in commit 5e50932 (metrics.py), not in the commit named
in that entry.

### 2026-11-28 OBSERVATION: calibration value recorded
The project owner confirmed the calibration value. `python -m fab calibrate --write` gave final validation loss
0.11501606553792953 (BP, MNIST, BN-256, seed 0, 2 epochs, lr 0.03) on the lead's CPU (i7-1165G7, torch 2.15.0+cpu),
the same value as the two earlier runs. Recorded in configs/calibration.json with a 1% tolerance.

### 2026-11-28 OBSERVATION: Colab check 2 (Drive mount) fails as worded
SPEC section 15 check 2: "A T4 runtime can be allocated and Drive mounted without a browser prompt each time."
Tested with CPU runtimes (the mount step does not depend on the GPU). On a new runtime `colab drivemount` prints
a Google consent link and waits for Enter; the owner approved it and Drive mounted. A second mount on the same
runtime needed no approval. A further new runtime, mounted with no one to approve, asked again and failed with
HTTP 400 from Google's credential step, while `colab drivemount` still exited with code 0. So Drive needs one
browser approval per new runtime. This also explains the earlier scripted hang (OBSERVATION above).

### 2026-11-28 DEVIATION: `fab colab start` and `fab colab pull` need one Drive approval per runtime
SPEC section 12 describes `fab colab start` as unattended after launch and section 15 assumes no browser prompt.
Because of check 2, the Drive mount step now runs in the user's terminal (not captured), so they see the link,
approve it and press Enter; it is then confirmed by checking `/content/drive/MyDrive` on the runtime, because the
CLI's exit code cannot be trusted. Everything after the mount is unattended as specified. WORKER_GUIDE.md tells
workers to stay at the keyboard for the first minutes of each start (and to attach to tmux at once). The
alternative, keeping runs on the runtime's disk and pulling zips at the end, was not adopted: a lost runtime
(as with the L4 on 2026-11-27) would lose the whole session's runs.

### 2026-11-28 OBSERVATION: interactive Drive approval works end to end
The owner ran `python -m fab colab pull --worker w1`: it allocated a CPU runtime, showed the Drive approval link,
mounted Drive after approval, found no zips (none exist yet) and released the runtime.

### 2026-11-28 DECISION D-32: release v1.0
Phase 0 is complete and v1.0 is tagged at the owner's go-ahead. The shared Drive submissions link is added to
WORKER_GUIDE.md on main after the tag; it is documentation only and does not change any run.

### 2026-11-28 OBSERVATION: `fab check` at v1.0 passes on a Colab T4; calibration matches the CPU value
At the owner's go-ahead, a T4 runtime (`fab-calcheck`, no Drive, results on the runtime's disk, no study runs)
installed v1.0 and ran `fab check --worker w1`: 57 tests passed in 145 s, smoke run ok, calibration 0.115016 vs
the lead's 0.115016 (difference 0.000% at the printed precision), estimated 26 s per 30-epoch run. Colab's torch
is 2.14.1+cu130, not the pinned 2.15.0; this did not matter. Runtime stopped afterwards (about 0.7 T4-hours).

### 2026-11-28 FAILURE: a `colab exec` call hung on the client side
In the same session the first `colab exec` (the setup step) hung for 25 minutes on the laptop while the runtime
reported IDLE and had not received the code; rerun by hand, the same step took 19 s. `fab colab` at v1.0 gives
its `colab exec` calls no local time limit, so such a hang would stall `fab colab start` (and, in the polling
loop, could leave a finished runtime allocated). Fixed in v1.0.1 (below).

### 2026-11-28 BUG fix: time limits and safe retries in `fab colab` (release v1.0.1)
Fixes the client hang above. Every Colab CLI command now has a local time limit (a `colab exec` gets its remote
timeout plus 180 s). Steps that are safe to repeat are retried: setup (it re-clones from scratch), `fab check`,
the Drive confirmation, polling, listing and downloading zips, packaging, `colab stop`. Two steps are never
retried, because repeating them after a success that did not reach the laptop would do harm: `colab new` (a second
runtime) and the background launch of `fab run` (the slot running twice). If `colab new` fails, the runtime is
released; if the launch is not confirmed, start stops and tells the worker to check `fab colab status` before
doing anything else. If start fails after allocation (Drive, setup or check), it releases the runtime instead of
leaving it to use compute units. `fab colab pull` always releases its runtime and downloads to a `.part` file
renamed on completion. Covered by tests/test_colab_hang.py (fake `colab` executable). Only src/fab/colab.py
changed; training, metrics and analysis are identical to v1.0.

### 2026-11-28 DEVIATION: the release tag is v1.0.1, not v1.0
SPEC section 15 names the Phase 0 tag v1.0. v1.0 was tagged and pushed, then the `fab colab` fix above was needed
before any study run existed, so the owner approved tagging v1.0.1 and `assignments/RELEASE` now names it. v1.0
is left in place on GitHub (deleting a pushed tag was not requested) but is superseded: workers check out v1.0.1,
and `fab collect` accepts only the release in `assignments/RELEASE`, so a run made at v1.0 would be rejected.

### 2026-11-28 DECISION D-33: `fab colab start` downloads the zips itself and needs only the tag, not a checkout
At the owner's request to make the terminal route need as little as possible (option B of three; the owner
declined a route without Drive, which would lose up to one poll interval of runs if a runtime died):
1. When the run ends, and on `fab colab stop`, the zips are downloaded into `submissions/<slot>/` from the same
   runtime before it is released. Before, the user had to run `fab colab pull`, which allocates a second runtime
   and so needs a second Drive approval. `pull` remains for downloads that were missed.
2. `fab colab start` no longer requires the local HEAD to be at the release tag. The runtime receives a git
   bundle of the tag named in assignments/RELEASE, never the working copy, and its own `fab check` and `fab run`
   still enforce HEAD-at-tag there (SPEC section 11), so every run is still made from the release. Locally it
   only requires the tag to exist. The lead can stay on `main`. `fab run` on a local machine is unchanged.
Only src/fab/colab.py changed (with tests); released as v1.0.2.

### 2026-11-28 DEVIATION (update): the release tag is v1.0.2
The DEVIATION above (v1.0.1 instead of v1.0) now applies to v1.0.2, tagged for D-33 before any study run.
v1.0 and v1.0.1 stay on GitHub, superseded; `fab collect` accepts only the tag in assignments/RELEASE.

### 2026-11-29 OBSERVATION: the whole study finished in one T4 session
`fab colab start --worker all --parallel 2 --hours 10 --gpu T4` at v1.0.2 ran from 2026-11-28 20:40 to
2026-11-29 05:38 UTC (8.96 h, about 11 compute units): 1,774 runs, 1,769 ok, 5 diverged, 0 failed, 0 left.
The planned count grew from 1,738 at the first poll to 1,774 as learning-rate extension pilots were added.
All five diverged runs are seed-100 learning-rate pilots in ablation 4b (ReLU): BP at 0.3 and DFA at 0.03,
0.1 and 0.3 for BN-256, DFA at 0.01 for BN-32. Mean speed about 198 runs per hour, slower in Tier 2 (deep
networks, 55-63 s per run at --parallel 2) than in Tier 1 (36-45 s).

### 2026-11-29 FAILURE: one checkpoint zip did not download at the end of the run
At the end of the session, 5 of the 6 zips downloaded into `submissions/`; `colab download` of
`w3_ckpts_20261129T053913Z.zip` failed twice with no error message, and the runtime was released as designed
(D-33). The zip is intact on Drive (`MyDrive/fa-bottleneck-runs/w3/submit/`). The results zips, which hold
everything the tables need, all downloaded, so collect and merge were not affected. To be copied into
`submissions/w3/` by hand, or with `fab colab pull`.

### 2026-11-29 OBSERVATION: collect and merge
`fab collect submissions/`: 5 zips, 1,774 runs added, 1,162 checkpoint files indexed, 0 rejected,
0 conflicts. `fab merge`: every planned run present exactly once; 14 tables, 11 figures and the dossier
written. The laptop's C: drive (which holds the WSL disk image) was down to 314 MB free before merge; the
owner freed space first. Checkpoint zips are 1.7 GB each, so keep them off C: or check space before copying.

### 2026-11-29 BUG fix (analysis only): overall rows of T11 showed the rule as the statistic
The OVERALL rows of hypotheses.csv put the support rule ("supported on both datasets") in the `statistic`
column, so a refuted hypothesis read "supported on both datasets | refuted". The column now reads
"rule: ...". Labels only: no verdict, number or run changed; aggregate.py only, no release needed (runs are
unaffected and `fab merge` is run by the lead from main).

### 2026-11-29 DECISION D-34: no extra Tier 1 seeds
SPEC section 15 allows seeds 5-9 for Tier 1 only if a key verdict is borderline. No Tier 1 verdict is:
H1's intervals exclude zero on both datasets (lower ends 0.10 and 0.14 points), H2 and H4 are refuted by
wide margins, and H3 is supported with intervals far from zero. H5 is inconclusive, but it comes from Tier 4,
which the rule does not cover; adding seeds there would be a departure from the spec and is left to the owner.

### 2026-11-29 OBSERVATION: negative alignment after the bottleneck at k = 2 is real, not a probe bug
At k = 2, FA's final gradient cosine in hidden layer 4 (the 256-unit layer after the bottleneck) is negative
on average (-0.14 MNIST, -0.29 Fashion-MNIST; T3), varying by seed from -0.65 to +0.14, while DFA's is positive.
FA's weight alignment for that layer (W5 against FB5) stays low (about 0.1-0.2) and drifts toward zero on
Fashion-MNIST, where DFA's grows to about 0.2-0.4. Checked independently: for three saved checkpoints (FA k = 2,
DFA k = 2, FA k = 256; MNIST, seed 2) M1 was recomputed with autograd for BP and hand-written FA/DFA deltas,
without fab.rules or fab.metrics. All 12 layer values match the logged ones to 4 decimals, including -0.648.
A likely reason, for the dossier to examine: with a 2-unit input, layer 4's activity can only change through
the bottleneck, which FA trains through FB4 rather than W4, so layer 4's changes do not follow its own
feedback direction.

### 2026-11-29 DEVIATION: learning-rate extension repeated up to 3 times (release v1.1)
SPEC section 6 extends the local grid once when the pick is at an edge (D-06). In the finished study, 30 of
220 configurations still had their chosen rate at the edge of the tried range after that one step, so their
rate may be under-tuned: 15 Frozen baselines (13 of them autoencoders, all at the top rate tried, 3.0; also
MNIST BN-32 and D-12); nine FA/DFA cells (Tier 1: MNIST DFA k = 2, 8, 64, MNIST FA k = 4, Fashion-MNIST FA
k = 2; Tier 3: MNIST DFA k = 2 and 64, Fashion-MNIST FA k = 2 and 4); and six Tier 4 cells (4a DFA m = 4; 4b DFA k = 4, whose result was
48 +/- 14 % with four diverged pilots; 4c FA and DFA k = 4; 4d BP and FA at position 1). The owner asked to
address this. From v1.1 the extension repeats in the same direction while the newest rate is still the best,
up to `lr_extensions: 3` steps (configs/defaults.yaml; a diverged pilot ranks worst, so a run of divergence
ends it). Configurations whose pick was already inside the tried range are unaffected, so 190 of 220
selections and all their runs stand. Where a configuration's chosen rate changes, its main runs are rerun at
the new rate and `fab collect` moves the old ones to `results/archive/superseded-lr/` so the two rates never
mix in a table (`archive_superseded`, pack.py). The training code (train, rules, models, metrics, data,
sweep) is identical to v1.0.2, so v1.0.2 runs stay valid: `assignments/RERUN_v1.1.yaml` marks v1.0.2 as
superseded-compatible (D-24) and redoes one run, `t1__mnist__bn-k256__fa__lr0.03__s0`, as a check that
v1.1 reproduces it exactly. At most 30 x 3 pilots plus the reruns: about 100-190 runs.

### 2026-11-29 OBSERVATION: v1.1 follow-up (wider learning-rate extension)
`fab colab start --worker all --parallel 2 --hours 3 --gpu T4` at v1.1, 2026-11-29 12:13-12:50 UTC on the
runs (packaging on Drive then took until 13:24): 79 runs, all ok. 30 configurations got more pilots; 12 changed
their chosen rate and their main runs were rerun (36 runs), and `fab collect` moved the 36 old main runs to
`results/archive/superseded-lr/`. The other 18 kept their rate after the extra pilot, so their main runs stand.
- **Tiers 1 and 2 are unchanged**: all seven edge configurations there (MNIST DFA k = 2, 8, 64, FA k = 4,
  Fashion-MNIST FA k = 2, Frozen BN-32 and D-12) kept their rate. T1-T6, T11 (all verdicts), breakpoints and
  alignment are identical to before.
- **Tier 3**: 8 Frozen autoencoders moved to rate 10 or 30 and improved by 0.2-9 % (e.g. Fashion-MNIST k = 16
  0.321 -> 0.293). Three FA/DFA cells moved from 0.03 to 0.01 with no change beyond the 4th decimal (the error
  is flat between those rates).
- **Tier 4**: ReLU DFA k = 4 moved to 3e-05: 52.97 +/- 12.01 % (was 48.36 +/- 14.40). Its pilots get worse at
  every higher rate (63.8, 61.7, 53.8, 12.8, 10.6, 9.9 % from 3e-05 to 0.01): DFA with ReLU through a 4-unit
  layer fails at every rate tried, which is a result, not a tuning problem. 4a, 4c and 4d are unchanged.
- **Still at an edge after 3 extra steps (the limit)**: four Frozen autoencoders (rate 30, still improving) and
  ReLU DFA k = 4 (above). See D-35 for the Frozen autoencoders.
- **Reproducibility**: `t1__mnist__bn-k256__fa__lr0.03__s0`, rerun at v1.1 on a T4, matches its v1.0.2 run
  exactly (all 178 records, best and final metrics; timings excluded).
- The two w3 checkpoint zips failed to download again (`colab download` fails with no message, for w3 only);
  both are on Drive. Not needed for any table.

### 2026-11-29 DECISION D-35: least-squares optimum of the Frozen autoencoder as an extra reference
A Frozen autoencoder trains only its output layer, a linear map from fixed features, so its best possible test
error is a least-squares fit. Computed from the checkpoints and again from the seeds (the hidden layers are the
seeded initial weights; both ways agree), it shows the SGD-trained Frozen baseline is 10-20 % above that
optimum at k = 8-32 even at rate 30, and within 1-2 % at k = 2 and 256: with 30 epochs SGD cannot converge
on those ill-conditioned features. T7 keeps the SPEC's SGD-trained Frozen baseline and adds
`frozen_opt_test_mse` (supplementary table S4 `frozen_ae_optimum.csv`, computed by aggregate.py like the PCA
baseline, D-18; dash-dot line in F8). Against this stricter reference, DFA autoencoders are worse than the
best untrained-hidden-layer network at k = 4-32 (MNIST) and k = 8-64 (Fashion-MNIST); FA is better at every
width except k <= 4, where they are about equal. No hypothesis uses Tier 3, so no verdict changes.

### 2026-11-29 DEVIATION: ablation 4a run with 8 seeds instead of 3 (release v1.2)
SPEC section 7 gives Tier 4 three seeds, and section 15 allows extra seeds only for Tier 1. H5, which is the
test of RQ5, came out inconclusive with 3 seeds (gap growth from m = 256 to m = 4: FA +0.16, DFA +0.13 points,
intervals spanning zero). At the owner's request, 4a (all four m values, BP, FA and DFA) gets seeds 3-7 as
well: 60 runs at the learning rates already chosen. Only configs/t4.yaml changed; the training code and the
planner are identical to v1.1, so `assignments/RERUN_v1.2.yaml` keeps v1.1 and v1.0.2 runs valid and lists
nothing to redo. 4b-4d keep 3 seeds. Each seed draws its own unit mask (stream 3000 + seed), so the extra
seeds also sample more masks.

### 2026-11-29 OBSERVATION: correction to D-35
D-35 says FA beats the Frozen least-squares optimum "at every width except k <= 4, where they are about equal".
Precisely (T7, S4): FA is better at every width except MNIST k = 2 (0.6602 vs 0.6609) and Fashion-MNIST k = 4
(0.4192 vs 0.4173), where the two are within 0.002; at MNIST k = 4 and Fashion-MNIST k = 2 FA is clearly better.

### 2026-11-29 OBSERVATION: correction about the diverged ReLU pilots
The v1.1 DEVIATION entry describes ablation 4b DFA k = 4 as "48 +/- 14 % with four diverged pilots". That is
wrong: the five diverged pilots (T9) are BP at 0.3 and DFA at 0.03, 0.1 and 0.3 for BN-256-ReLU, and DFA at
0.01 for BN-32-ReLU. All pilots of DFA BN-4-ReLU finished normally; that configuration is poor at every rate.

### 2026-11-29 OBSERVATION: v1.2 results (ablation 4a with 8 seeds) and H5
`fab colab start` at v1.2, one T4, 2026-11-29 about 14:02-15:36 UTC (runs 0.39 h, the rest packaging on
Drive): 60 runs, all ok. The w3 checkpoint zips again failed to download and stay on Drive. `fab collect`
re-added the 36 superseded v1.0.2 runs from the older zips and archived them again; inventory complete at
1,876 runs. Only T8 (4a rows), T10, T11 (H5) and F10 changed. With 8 seeds the 4a gaps are flat: FA 1.07,
1.16, 1.11, 1.11 and DFA 0.79, 0.84, 0.72, 0.75 points at m = 256, 64, 16, 4 (T8). H5 (gap at m = 4 minus at
m = 256): FA +0.04 (-0.15 to 0.22), DFA -0.03 (-0.23 to 0.17), still **inconclusive**, both means closer to
zero than with 3 seeds (+0.16, +0.13). The intervals rule out an increase above about 0.2 points, against
1.67 (FA) and 5.00 (DFA) at a physical k = 4 (T1): under these conditions the mask has no measurable effect.

### 2026-11-29 SESSION
v1.2 run, collected and merged; H5 inconclusive with 8 seeds (no mask effect). Phase 3 prose finished (summary,
verdicts, F10 reading, H5 updates); dossier has no placeholders. Not pushed.
