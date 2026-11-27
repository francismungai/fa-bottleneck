"""Phase 0 timing (SPEC sections 7 and 15): time real 30-epoch runs and project the study's cost.

    python -m fab.timing run --out DIR [--parallel N] [--device cuda]   # time the 10 standard runs
    python -m fab.timing project FILE.json [FILE.json ...]              # per-slot hours and compute units

The ten runs cover every kind of run in the study: classifier main runs (with the M7 readout) at
several widths and depths, a pilot (no readout), Frozen, and an autoencoder. Their measured time is
fitted per kind as  seconds = a + b * (number of hidden layers)  and applied to the full plan.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import env as envmod
from . import fileio
from .models import parse_arch
from .plan import (Planner, Registry, RunSpec, lr_from_index, lr_index, load_assignments, make_run_id,
                   resolve_config)

STANDARD = [  # (tier, dataset, arch, method, lr, seed)
    ("t1", "mnist", "bn-k256", "bp", 0.03, 0),
    ("t1", "mnist", "bn-k256", "fa", 0.03, 0),
    ("t1", "mnist", "bn-k256", "dfa", 0.03, 0),
    ("t1", "mnist", "bn-k256", "frozen", 0.03, 1),
    ("t1", "mnist", "bn-k8", "fa", 0.03, 1),
    ("t1", "fmnist", "bn-k2", "dfa", 0.03, 1),
    ("t1", "mnist", "bn-k256", "bp", 0.03, 100),
    ("t2", "mnist", "d-2", "bp", 0.03, 1),
    ("t2", "mnist", "d-12", "fa", 0.03, 1),
    ("t3", "mnist", "ae-k32", "fa", 0.03, 1),
]


def _kind(spec_kind: str, pilot: bool) -> str:
    return "ae" if spec_kind == "autoencoder" else ("cls_pilot" if pilot else "cls_main")


def run(out: Path, parallel: int = 1, device: str | None = None, say=print) -> dict:
    from . import data as datamod
    from .sweep import _devices, _execute_remote, _init_worker
    from .train import execute

    reg = Registry.load()
    for ds in ("mnist", "fmnist"):
        datamod.ensure_downloaded(ds)
    cfgs = []
    for tier, ds, arch, method, lr, seed in STANDARD:
        rid = make_run_id(tier, ds, arch, method, lr, seed)
        phase = "ref" if seed == 100 else "main"
        cfgs.append(resolve_config(reg, RunSpec(rid, "timing", tier, "timing", ds, arch, method, lr, seed, phase, ())))
    env = envmod.base_env("timing", "timing")
    root = Path(out) / f"p{parallel}"
    t0 = time.time()
    results = []
    if parallel == 1:
        for c in cfgs:
            s = execute(c, root / c["run_id"], env, device=device)
            results.append((c["run_id"], s["status"], s.get("total_seconds")))
            say(f"{c['run_id']}: {s['status']} {s.get('total_seconds', 0):.1f}s")
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        devs = _devices(parallel, device)
        for d in devs:
            q.put(d)
        threads = max(1, (os.cpu_count() or 1) // parallel) if all(d == "cpu" for d in devs) else None
        with cf.ProcessPoolExecutor(parallel, mp_context=ctx, initializer=_init_worker, initargs=(q, threads)) as ex:
            futs = [ex.submit(_execute_remote, c, str(root / c["run_id"]), env) for c in cfgs]
            for f in cf.as_completed(futs):
                rid, st, secs = f.result()
                results.append((rid, st, secs))
                say(f"{rid}: {st} {secs:.1f}s")
    wall = time.time() - t0
    rows = []
    for rid, st, secs in results:
        c = next(c for c in cfgs if c["run_id"] == rid)
        a = parse_arch(c["arch"])
        rows.append({"run_id": rid, "status": st, "seconds": secs, "kind": _kind(a.kind, c["pilot"]), "L": a.L})
    rec = {"device": envmod.device_name(envmod.pick_device(device if parallel == 1 else _devices(1, device)[0])),
           "parallel": parallel, "n_runs": len(rows), "wall_seconds": wall,
           "wall_seconds_per_run": wall / len(rows), "runs": rows, "time": envmod.utc_now(),
           "torch": envmod.package_versions().get("torch")}
    fileio.write_json(Path(out) / f"timing_p{parallel}.json", rec)
    say(f"parallel {parallel}: {len(rows)} runs in {wall:.0f} s wall clock = {wall / len(rows):.1f} s per run")
    return rec


def _fit(rows) -> dict:
    """seconds = a + b * L per kind (b = 0 when only one depth was measured)."""
    out = {}
    for kind in {r["kind"] for r in rows}:
        R = [r for r in rows if r["kind"] == kind and r["status"] == "ok"]
        L = np.array([r["L"] for r in R], float)
        y = np.array([r["seconds"] for r in R], float)
        if len(set(L)) > 1:
            b, a = np.polyfit(L, y, 1)
        else:
            a, b = float(y.mean()), 0.0
        out[kind] = (float(a), float(b))
    return out


def plan_mix(workers) -> dict[str, Counter]:
    """Expected runs per slot by (kind, L). Local grids count their new runs; one extension is
    assumed for half of the configurations (an estimate until pilots run)."""
    reg = Registry.load()
    pilot_seed = reg.defaults["pilot_seed"]
    mix = {}
    for w in workers:
        c = Counter()
        for block in load_assignments([w])[w]:
            for fam in reg.families[block["tier"]]:
                if block["dataset"] not in fam.datasets:
                    continue
                for m in fam.methods:
                    ref_L = parse_arch(fam.reference).L
                    ref_kind = "ae" if parse_arch(fam.reference).kind == "autoencoder" else "cls_pilot"
                    c[(ref_kind, ref_L)] += len(fam.reference_grid)
                    for arch in fam.archs:
                        a = parse_arch(arch)
                        pk = "ae" if a.kind == "autoencoder" else "cls_pilot"
                        mk = "ae" if a.kind == "autoencoder" else "cls_main"
                        new_local = 1 if arch == fam.reference else 3   # reference grid covers 2 of 3
                        c[(pk, a.L)] += new_local + 0.5
                        c[(mk, a.L)] += len(fam.seeds)
        mix[w] = c
    return mix


def project(files: list[Path], say=print) -> dict:
    recs = [fileio.read_json(f) for f in files]
    workers = ["w1", "w2", "w3"]
    mix = plan_mix(workers)
    cu = fileio.read_json(Path(__file__).resolve().parents[2] / "configs" / "compute.json").get("cu_per_hour", {})
    out = {}
    for r in recs:
        # Per-run times are measured while N processes share the machine, so in a long sweep N runs
        # finish every per-run time: steady-state throughput = N / per-run time. (Dividing by the
        # 10-run batch's wall clock would also count the idle tail at its end.)
        fit = _fit(r["runs"])
        speedup = float(r["parallel"])
        per = {}
        for w, c in mix.items():
            secs = sum(n * (fit.get(k, fit.get("cls_main"))[0] + fit.get(k, fit.get("cls_main"))[1] * L)
                       for (k, L), n in c.items())
            per[w] = {"runs": round(sum(c.values())), "hours": secs / speedup / 3600}
        gpu = next((g for g in ("T4", "L4", "A100", "H100", "G4") if g in r["device"]), None)
        rate = cu.get(gpu) if gpu else None
        total_h = sum(p["hours"] for p in per.values())
        key = f"{r['device']} --parallel {r['parallel']}"
        out[key] = {"per_slot": per, "total_hours": total_h, "cu_per_hour": rate,
                    "total_cu": total_h * rate if rate else None,
                    "runs_per_cu": (sum(p["runs"] for p in per.values()) / (total_h * rate)) if rate else None,
                    "wall_seconds_per_run": r["wall_seconds_per_run"], "speedup_vs_serial": speedup}
        say(f"\n{key}: {r['wall_seconds_per_run']:.1f} s per run (wall), steady-state: {speedup:.0f} runs per per-run time")
        for w, p in per.items():
            say(f"  {w}: about {p['runs']} runs, {p['hours']:.1f} h" + (f", {p['hours'] * rate:.1f} CU" if rate else ""))
        say(f"  total: {total_h:.1f} h" + (f", {total_h * rate:.1f} compute units, "
                                            f"{out[key]['runs_per_cu']:.1f} runs per unit" if rate else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fab.timing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--parallel", type=int, default=1)
    r.add_argument("--device")
    p = sub.add_parser("project")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(Path(a.out), a.parallel, a.device)
    else:
        print(json.dumps(project([Path(f) for f in a.files]), indent=1, default=str))


if __name__ == "__main__":
    main()
