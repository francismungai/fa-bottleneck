# Progress
Last updated: 2026-11-27 16:05 local (WSL), commit 839bcd6 + uncommitted analysis modules

## Phase status
| Phase | Status | Notes |
|---|---|---|
| 0. Build | In progress | Code, tests 1-14 written and passing; analysis pipeline being checked on a smoke study; Colab checks blocked on CLI login |
| 1. Hand-off | Not started | |
| 2. Runs | Not started | No sweep may start before every section 9 test passes and v1.0 is tagged |
| 3. Merge and analysis | Not started | |
| 4. Paper | Not started | |

## Phase 0 checklist
| Item | Status |
|---|---|
| Environment: Python 3.11 `.venv` (uv), CPU torch 2.15.0, pinned requirements | done |
| `data.py`, `models.py`, `rules.py` (BP/FA/DFA/Frozen by hand) | done |
| Test 1 manual BP = autograd (float64), then tests 2-3 | passing |
| `metrics.py` M1-M9, `train.py` single run with every section 10 file | done |
| Tests 4-9, 12 | passing |
| Test 11 baseline sanity (BN-256, 30 epochs, MNIST >= 97.5%, Fashion-MNIST >= 87%) | passing (6 min on CPU) |
| Configs t1-t4, assignments w1-w3, planner with learning-rate selection | done (64 + 40 + 64 + 52 configurations) |
| `sweep.py` resumable, `--parallel`, locks, `--hours`; tests 10, 13 | passing |
| CLI: plan, check, calibrate, run, status, package, restore, collect, merge, colab | done |
| Test 14 `fab colab start --dry-run` | passing |
| `aggregate.py` (T1-T11, S1-S3), `plots.py` (F1-F11), `dossier.py` | written; end-to-end smoke study running |
| Colab and Kaggle runner notebooks | to do |
| WORKER_GUIDE.md (with WSL/tmux section, Drive-link placeholder), README.md | to do |
| 10 timed real runs on this machine | to do |
| Calibration value in configs/calibration.json | to do (needs owner confirmation) |
| Colab T4 (and L4) timing at --parallel 1, 2, 3; four Colab CLI checks | blocked: Colab CLI cannot keep its login in WSL (see RESEARCH_LOG) |
| Per-slot time and compute-unit projection | to do |
| Release tag v1.0, push | waiting for owner |

## Runs
| Worker | Tier | Planned | Done | Diverged | Failed | Remaining |
|---|---|---|---|---|---|---|
| all | all | about 1,450 | 0 | 0 | 0 | all |

## Compute
Measured seconds per run: not yet measured on full runs. First CPU numbers on this laptop (i7-1165G7):
training about 2.3 s per epoch for BN-8; M7 readout 7.5 s (BN-8) to 20 s (D-12).
GPU-hours used: 0. GPU-hours projected to finish: not yet measured.

## Latest findings
None: no study runs yet.

## Blockers and open questions for the project owner
1. Colab CLI login from WSL fails (no keyring backend). Proposed fix: add `keyrings.alt` to the CLI's uv tool
   environment and log in once in your own terminal (the token is then stored unencrypted in a file readable
   only by your user). Needs your approval.
2. Calibration value: confirm before it is recorded.
3. Approve allocating Colab GPUs (T4, and L4) for the timing runs.

## Next steps
1. Finish the end-to-end smoke study of aggregation, plots and dossier; commit.
2. Notebooks, WORKER_GUIDE.md, README.md.
3. Ten timed local runs (tmux).
4. Calibration value, then Colab checks and timing once the CLI login works.
