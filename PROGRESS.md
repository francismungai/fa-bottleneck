# Progress
Last updated: 2026-11-27 17:35 local (WSL), see `git log`

## Phase status
| Phase | Status | Notes |
|---|---|---|
| 0. Build | Done | Released as v1.0.2 on 2026-11-28 (v1.0 and v1.0.1 superseded before any runs); 62 tests pass; `fab check` passes on CPU and T4. Drive link still to add |
| 1. Hand-off | Not started | |
| 2. Runs | Running | Started 2026-11-28 about 20:45 UTC by the lead: `fab colab start --worker all --parallel 2 --hours 10 --gpu T4`, release v1.0.2; 1,738 runs planned at the first poll |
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
| Colab and Kaggle runner notebooks | done; Colab notebook simplified 2026-11-28 (one-click link, T4 by default, copies zips to the shared folder). Kaggle untested: fallback route |
| WORKER_GUIDE.md (with WSL/tmux section, Drive-link placeholder), README.md | done; Drive link still a TODO for the lead |
| 10 timed real runs on this machine | done: 50.5 s per run (CPU) |
| Calibration value in configs/calibration.json | done: 0.11501606553792953, confirmed by the owner and recorded 2026-11-28 (three identical runs) |
| Colab T4 (and L4) timing at --parallel 1, 2, 3; four Colab CLI checks | T4 done; L4 runtime lost mid-timing (partial); checks 1, 3, 4 pass; check 2 fails as worded (Drive needs one browser approval per new runtime): DEVIATION, `fab colab` mount made interactive |
| Per-slot time and compute-unit projection | done (below) |
| Release tag, push | v1.0 tagged and pushed 2026-11-28; v1.0.1 (Colab CLI hang fix) and v1.0.2 (zips downloaded at the end of `fab colab start`) tagged the same day at the owner's go-ahead |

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
1. Share the Drive submissions folder with the team and give its link for WORKER_GUIDE.md.

## Next steps
1. Phase 1 hand-off: each worker passes `fab check` (the Colab notebook does it every session) at v1.0.2 and `fab check`.
2. Phase 2: start the sweeps. Lead: `fab colab start --worker all` from WSL (WORKER_GUIDE section 4); teammates: the Colab notebook.
