# Progress
Last updated: 2026-11-29 (WSL), see `git log`

## Phase status
| Phase | Status | Notes |
|---|---|---|
| 0. Build | Done | Released as v1.0.2 on 2026-11-28 (v1.0 and v1.0.1 superseded before any runs); 62 tests pass; `fab check` passes on CPU and T4. Drive link still to add |
| 1. Hand-off | Not needed | The lead ran all three slots (SPEC section 12, "run the whole study yourself"); `fab check` passed for w1, w2 and w3 on the T4 (logs/w1-w3.md) |
| 2. Runs | Done | 2026-11-28 20:40 to 2026-11-29 05:38 UTC, one Colab T4, `fab colab start --worker all --parallel 2 --hours 10`, release v1.0.2: 1,774 runs, 1,769 ok, 5 diverged, 0 failed, 0 missing, in 8.96 h. Follow-up at v1.1 done 2026-11-29: wider learning-rate extension for the 30 configurations whose rate sat at the edge of the tried range; 79 runs, 12 configurations got a new rate (36 main runs rerun, old ones archived); Tiers 1-2 and all verdicts unchanged (RESEARCH_LOG 2026-11-29). v1.2 done 2026-11-29: seeds 3-7 for ablation 4a (H5), 60 runs, all ok, 0.39 h of runs on one T4 |
| 3. Merge and analysis | Done (awaiting owner review) | `fab collect` and `fab merge` done 2026-11-29 after v1.2: 1,876 runs, inventory complete, T1-T11, S1-S4, F1-F11 and report/RESULTS_DOSSIER.md built. All dossier prose written (report/prose/, no placeholders left) and checked against the tables by the agent. Open for the authors: a fresh literature search, and checking Crick (1989) and Lillicrap et al. (2016) by hand |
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
| w1 | 1 (MNIST) | 290 | 290 | 0 | 0 | 0 |
| w1 | 3 (MNIST) | 245 | 245 | 0 | 0 | 0 |
| w2 | 1 (Fashion-MNIST) | 286 | 286 | 0 | 0 | 0 |
| w2 | 3 (Fashion-MNIST) | 247 | 247 | 0 | 0 | 0 |
| w3 | 2 | 363 | 363 | 0 | 0 | 0 |
| w3 | 4 | 445 | 440 | 5 | 0 | 0 |
| all | all | 1,876 | 1,871 | 5 | 0 | 0 |

Counts include learning-rate pilots, the v1.1 follow-up and the v1.2 extra 4a seeds; 36 main runs at superseded rates are in
results/archive/superseded-lr/ and not counted. The 5 diverged runs are all learning-rate pilots (seed 100) in the ReLU ablation 4b (four DFA, one BP);
pilots that diverge are expected, and none is a main-seed run. They are excluded from means and counted (T9, T10). Source: results/tables/run_inventory.csv.

## Compute
Measured with `python -m fab.timing` (10 standard real 30-epoch runs; RESEARCH_LOG 2026-11-27). Rates measured
with `colab usage`: T4 1.24 CU/h, L4 2.33 CU/h. GPU-hours used so far: about 13.3 (Phase 0 timing and checks about 1.2; the study 8.96 T4-hours, about 11 CU; v1.1 about 1.5 and v1.2 about 1.6 T4-hours of runtime including packaging on Drive, about 4 CU).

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
- The FA gap to BP grows as the bottleneck narrows: by 0.42 points (MNIST) and 0.50 points (Fashion-MNIST)
  from k = 256 to k = 8, both intervals above zero; at k = 2 it reaches 6.2 points (MNIST, FA). H1 supported (T1, T2, T11).
- H2 refuted, in the opposite direction: at k <= 16, FA keeps *more* alignment than DFA in layers 1-2
  (M1 higher by 0.13 and 0.12 on MNIST and Fashion-MNIST, intervals 0.08-0.17) (T3, T11).
- Layer-1 alignment falls with depth for both FA and DFA on both datasets (L = 12 vs L = 2). H3 supported (T6, T11).
- Random feedback stays far above the untrained-hidden-layer baseline even at k = 2 (48-69 points) and L = 12
  (6-10 points). H4 refuted (T1, T5, T11).
- Autoencoders: DFA reconstructs worse than the best possible untrained-hidden-layer network (least-squares
  Frozen optimum) at k = 4-32 (MNIST) and 8-64 (Fashion-MNIST); FA beats it except at MNIST k = 2 and Fashion-MNIST k = 4, where they tie (T7, D-35).
- The mask ablation (H5) stays inconclusive with 8 seeds, now tight around zero: gap change from m = 256 to m = 4 is
  FA +0.04 (-0.15 to 0.22), DFA -0.03 (-0.23 to 0.17) points, against 1.67 and 5.00 points at a physical k = 4.
  The failure follows lost information flow, not too few trainable weights (T8, T11, T1, F10).

## Blockers and open questions for the project owner
1. Share the Drive submissions folder with the team and give its link for WORKER_GUIDE.md.
2. The two w3 checkpoint zips (on Drive in `MyDrive/fa-bottleneck-runs/w3/submit/`) do not download through the
   Colab CLI (failed in both sessions). Not needed for the tables; copy it into `submissions/w3/` when C: has room.
3. Extra Tier 1 seeds (5-9, SPEC section 15) are not needed: no Tier 1 verdict is borderline. H5 got 8 seeds
   (v1.2) and stays inconclusive, with intervals that rule out an effect above about 0.2 points; no more runs planned.
4. v1.2 and the Phase 3 commits are not pushed yet (push needs the owner's go-ahead).
5. The dossier prose is agent-written: the authors should review it, run a fresh literature search, and check
   Crick (1989) and Lillicrap et al. (2016), which could not be read online.

## Next steps
1. Owner review of report/RESULTS_DOSSIER.md; push v1.2 and the Phase 3 commits when approved.
2. Phase 4: the paper, from the dossier.
