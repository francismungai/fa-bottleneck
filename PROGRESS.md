# Progress
Last updated: 2026-11-27 17:35 local (WSL), see `git log`

## Phase status
| Phase | Status | Notes |
|---|---|---|
| 0. Build | Nearly done | All code and 57 tests pass; timing done; waiting on calibration confirmation, Drive-mount check, tag |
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
| `aggregate.py` (T1-T11, S1-S3), `plots.py` (F1-F11), `dossier.py` | done; verified on a 286-run smoke study and tests/test_pipeline.py |
| Colab and Kaggle runner notebooks | done (Kaggle untested: fallback route) |
| WORKER_GUIDE.md (with WSL/tmux section, Drive-link placeholder), README.md | done; Drive link still a TODO for the lead |
| 10 timed real runs on this machine | done: 50.5 s per run (CPU) |
| Calibration value in configs/calibration.json | measured 0.11501606553792953 (twice, identical); waiting for owner confirmation to record |
| Colab T4 (and L4) timing at --parallel 1, 2, 3; four Colab CLI checks | T4 done; L4 runtime lost mid-timing (partial); checks 1, 3, 4 pass (4 written into WORKER_GUIDE); check 2 (Drive mount) needs an interactive test by the owner |
| Per-slot time and compute-unit projection | done (below) |
| Release tag v1.0, push | waiting for owner |

## Runs
| Worker | Tier | Planned | Done | Diverged | Failed | Remaining |
|---|---|---|---|---|---|---|
| all | all | about 1,450 | 0 | 0 | 0 | all |

## Compute
Measured with `python -m fab.timing` (10 standard real 30-epoch runs; RESEARCH_LOG 2026-11-27). Rates measured
with `colab usage`: T4 1.24 CU/h, L4 2.33 CU/h. GPU-hours used so far: about 1.2 (Phase 0 timing and checks).

| Setting | s per run (steady) | w1 (~512 runs) | w2 (~512 runs) | w3 (~758 runs) | Whole study | Compute units | Runs per CU |
|---|---|---|---|---|---|---|---|
| Laptop CPU, --parallel 1 | 50.5 | 6.5 h | 6.5 h | 10.8 h | 23.8 h | 0 | - |
| Colab T4, --parallel 1 | 24.5 | 2.7 h | 2.7 h | 4.9 h | 10.3 h | 12.8 | 140 |
| Colab T4, --parallel 2 | 20.1 | 2.3 h | 2.3 h | 4.2 h | 8.7 h | 10.8 | 164 |
| Colab T4, --parallel 3 | 19.6 | 2.2 h | 2.2 h | 4.1 h | 8.4 h | 10.4 | 171 |
| Colab L4 | about T4 speed (partial) | | | | | about 2x T4 | worse |

Run counts are estimates: pilots depend on learning-rate selection (half the configurations are assumed to
need one extension pilot). Best value: T4 at --parallel 3 (171 runs per CU); workers are told to use
**T4 at --parallel 2** (164 runs per CU, within 4%, more memory and CPU headroom; DECISION D-31).
The whole study fits well under SPEC section 7's 40 GPU-hour limit; no seed cuts needed.

## Latest findings
None: no study runs yet.

## Blockers and open questions for the project owner
1. Confirm the calibration value 0.11501606553792953 (BP, MNIST, BN-256, seed 0, 2 epochs, lr 0.03, lead's CPU).
2. Colab check 2: run `colab drivemount` once interactively to see whether Drive needs a consent prompt each time.
3. Paste the shared Drive submissions link into WORKER_GUIDE.md.
4. Say when to push and tag v1.0.

## Next steps
1. Record the calibration value once confirmed; finish check 2 with the owner.
2. Push, tag v1.0 (owner's go-ahead), then Phase 1 hand-off: each worker passes `fab check`.
