"""Command line: python -m fab <command> (SPEC section 12).

Commands: plan, check, run, status, package, restore, collect, merge, colab, calibrate.
`fab kaggle` is deferred (SPEC section 12) and not built.
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from . import env as envmod
from . import fileio, paths
from .plan import TIER_ORDER, Planner, Registry, RunSpec, load_assignments, parse_workers, resolve_config


def say(msg: str = "") -> None:
    print(msg, flush=True)


def log_entry(workers, kind: str, lines: list[str], root: Path | None = None) -> None:
    """Append an entry to each worker's log (logs live in the run folder, DECISION D-04)."""
    head = (f"\n## {envmod.utc_now()} {kind} (operator {envmod.operator_name() or '?'}, "
            f"platform {paths.platform()})\n")
    body = "".join(f"- {l}\n" for l in lines)
    for w in workers:
        p = paths.worker_log(w, root)
        if not p.exists():
            fileio.append_text(p, f"# Worker log: {w}\n\nAppend-only. `fab check` and `fab run` add entries; "
                                  "add your own notes about problems below them.\n")
        fileio.append_text(p, head + body)


# ---------------------------------------------------------------- plan
def cmd_plan(a) -> int:
    workers = parse_workers(a.worker)
    planner = Planner(Registry.load(), load_assignments(workers), paths.runs_root(), release=envmod.release_tag())
    p = planner.plan()
    for r in p.runs:
        st = r.status if r.state == "done" else r.state
        say(f"{r.worker}  {r.phase:5s}  {st:8s}  {r.run_id}")
    for x in p.pending:
        say(f"{x.worker}  {x.phase:5s}  waiting   {x.tier}__{x.dataset}__{x.arch}__{x.method}__lrTBD  x{x.count}")
    n_known = len(p.runs)
    n_pend = sum(x.count for x in p.pending)
    say(f"\n{n_known} runs named, {n_pend} more once pilots choose learning rates (local grid counted as 3, "
        "plus at most one extension per configuration)")
    return 0


# ---------------------------------------------------------------- status
def _status_rows(workers, root: Path):
    planner = Planner(Registry.load(), load_assignments(workers), root, release=envmod.release_tag())
    p = planner.plan()
    rows = defaultdict(lambda: defaultdict(int))
    secs = []
    for r in p.runs:
        d = rows[(r.worker, r.tier)]
        d["planned"] += 1
        if r.state == "done":
            d[r.status or "failed"] += 1
            if r.summary and r.summary.get("total_seconds"):
                secs.append(r.summary["total_seconds"])
        else:
            d["remaining"] += 1
    for x in p.pending:
        d = rows[(x.worker, x.tier)]
        d["planned"] += x.count
        d["remaining"] += x.count
    return rows, secs


def cmd_status(a) -> int:
    if a.all:
        workers = list(parse_workers("all"))
        root = Path(a.root) if a.root else paths.RAW_DIR
    else:
        workers = parse_workers(a.worker)
        root = Path(a.root) if a.root else paths.runs_root()
    rows, secs = _status_rows(workers, root)
    say(f"runs root: {root}")
    say(f"{'worker':6s} {'tier':4s} {'planned':>7s} {'done':>5s} {'diverged':>8s} {'failed':>6s} {'remaining':>9s}")
    tot = defaultdict(int)
    for (w, t) in sorted(rows, key=lambda k: (k[0], TIER_ORDER.index(k[1]))):
        d = rows[(w, t)]
        say(f"{w:6s} {t:4s} {d['planned']:7d} {d['ok']:5d} {d['diverged']:8d} {d['failed']:6d} {d['remaining']:9d}")
        for k, v in d.items():
            tot[k] += v
    say(f"{'total':11s} {tot['planned']:7d} {tot['ok']:5d} {tot['diverged']:8d} {tot['failed']:6d} {tot['remaining']:9d}")
    if secs:
        med = statistics.median(secs)
        say(f"median seconds per finished run: {med:.0f}; estimated time to finish at --parallel 1: "
            f"{tot['remaining'] * med / 3600:.1f} h (divide by the measured --parallel speed-up)")
    else:
        say("no finished runs yet, so no time estimate")
    return 0


# ---------------------------------------------------------------- calibration and check
def _calibration_cfg() -> tuple[dict, dict]:
    cal = fileio.read_json(paths.CONFIG_DIR / "calibration.json")
    c = cal["config"]
    spec = RunSpec(f"calibration__{c['dataset']}__{c['arch']}__{c['method']}__lr{c['lr']:g}__s{c['seed']}",
                   "calibration", "t1", "calibration", c["dataset"], c["arch"], c["method"], c["lr"], c["seed"],
                   "main", ())
    cfg = resolve_config(Registry.load(), spec, {"epochs": c["epochs"]})
    return cal, cfg


def run_calibration(device=None) -> dict:
    from .train import execute

    cal, cfg = _calibration_cfg()
    with tempfile.TemporaryDirectory() as td:
        os.environ.pop("FAB_SCRATCH", None)
        s = execute(cfg, Path(td) / "calibration", envmod.base_env("calibration", "calibration"), device=device)
    return {"status": s["status"], "final_val_loss": s["final"]["val_loss"] if s.get("final") else None,
            "seconds": s.get("total_seconds"), "train_seconds": s.get("train_seconds"),
            "end_seconds": s.get("end_of_training_seconds"), "device": s.get("device"), "epochs": cfg["epochs"]}


def cmd_calibrate(a) -> int:
    """Lead only: compute the calibration value; with --write record it in configs/calibration.json."""
    r = run_calibration(a.device)
    say(f"calibration run: status {r['status']}, final validation loss {r['final_val_loss']!r}, "
        f"{r['seconds']:.1f} s on {r['device']}")
    if a.write:
        cal = fileio.read_json(paths.CONFIG_DIR / "calibration.json")
        cal["final_val_loss"] = r["final_val_loss"]
        cal["recorded"] = {"device": r["device"], "time": envmod.utc_now(), "release_commit": envmod.git_commit(),
                           "torch": envmod.package_versions().get("torch")}
        fileio.write_json(paths.CONFIG_DIR / "calibration.json", cal)
        say("recorded in configs/calibration.json")
    return 0


def _ensure_operator(a) -> str:
    p = paths.REPO_ROOT / ".fab_operator"
    if a.operator:
        p.write_text(a.operator.strip() + "\n")
    elif not p.exists() and not os.environ.get("FAB_OPERATOR"):
        if not sys.stdin.isatty():
            raise SystemExit("operator name unknown: run `python -m fab check --operator \"Your Name\"` once")
        name = input("Your name (recorded in every run as the operator): ").strip()
        if not name:
            raise SystemExit("an operator name is required")
        p.write_text(name + "\n")
    return envmod.operator_name()


def cmd_check(a) -> int:
    workers = parse_workers(a.worker)
    release = envmod.release_label(a.allow_dev)
    operator = _ensure_operator(a)
    say(f"fab check: release {release}, operator {operator}, platform {paths.platform()}, "
        f"device {envmod.device_name(envmod.pick_device(a.device))}")
    lines = [f"release {release}", f"device {envmod.device_name(envmod.pick_device(a.device))}"]
    ok = True

    # 1. tests
    from . import data as datamod

    for ds in ("mnist", "fmnist"):
        datamod.ensure_downloaded(ds)
    say("running the test suite (includes two 30-epoch baseline runs)...")
    t0 = time.time()
    cmd = [sys.executable, "-m", "pytest", str(paths.REPO_ROOT / "tests"), "-q", "-p", "no:cacheprovider"]
    if a.skip_slow:
        cmd += ["-m", "not slow"]
    r = subprocess.run(cmd, cwd=paths.REPO_ROOT, capture_output=True, text=True)
    tail = [l for l in r.stdout.strip().splitlines() if l.strip()][-1:] or ["(no output)"]
    say(r.stdout[-3000:] if r.returncode else tail[0])
    lines.append(f"tests: {'PASSED' if r.returncode == 0 else 'FAILED'} ({tail[0]}; {time.time() - t0:.0f} s)"
                 + (" [slow tests skipped]" if a.skip_slow else ""))
    ok &= r.returncode == 0

    # 2. smoke run
    from .train import RUN_FILES, execute

    with tempfile.TemporaryDirectory() as td:
        spec = RunSpec("smoke__mnist__bn-k8__fa__lr0.03__s0", "smoke", "t1", "smoke", "mnist", "bn-k8", "fa", 0.03,
                       0, "main", ())
        cfg = resolve_config(Registry.load(), spec, {"epochs": 2})
        s = execute(cfg, Path(td) / "smoke", envmod.base_env("smoke", release), device=a.device)
        missing = [f for f in RUN_FILES + ("DONE",) if not (Path(td) / "smoke" / f).exists()]
    smoke_ok = s["status"] == "ok" and not missing
    say(f"smoke run: {'ok' if smoke_ok else 'FAILED'} ({s['status']}, missing {missing})")
    lines.append(f"smoke run (2 epochs, FA, BN-8): {'ok' if smoke_ok else 'FAILED'}")
    ok &= smoke_ok

    # 3. calibration
    cal = fileio.read_json(paths.CONFIG_DIR / "calibration.json")
    c = run_calibration(a.device)
    ref = cal.get("final_val_loss")
    if ref is None:
        say("no calibration value recorded by the lead yet (configs/calibration.json)")
        lines.append(f"calibration: value {c['final_val_loss']:.6f}; lead value not recorded yet -> NOT CHECKED")
        ok = False if not a.allow_dev else ok
    else:
        diff = abs(c["final_val_loss"] - ref) / abs(ref)
        good = diff <= 0.01
        say(f"calibration: {c['final_val_loss']:.6f} vs lead {ref:.6f} -> difference {100 * diff:.3f}% "
            f"({'PASS' if good else 'FAIL: report this to the lead and stop'})")
        lines.append(f"calibration: {c['final_val_loss']:.6f} vs lead {ref:.6f}, difference {100 * diff:.3f}% -> "
                     f"{'PASS' if good else 'FAIL'}")
        ok &= good
    est = 15 * (c["train_seconds"] or 0) + (c["end_seconds"] or 0)
    say(f"measured: 2-epoch calibration run {c['seconds']:.1f} s; estimated full 30-epoch run about {est:.0f} s")
    lines.append(f"measured seconds: 2-epoch calibration run {c['seconds']:.1f} s; estimated 30-epoch run {est:.0f} s")
    lines.append(f"RESULT: {'PASS' if ok else 'FAIL'}")
    log_entry(workers, "CHECK", lines)
    say(f"\nfab check {'PASSED' if ok else 'FAILED'}; entry written to the worker log(s)")
    return 0 if ok else 1


# ---------------------------------------------------------------- run
def cmd_run(a) -> int:
    from .pack import package
    from .sweep import run_sweep

    workers = parse_workers(a.worker)
    release = envmod.release_label(a.allow_dev)
    if not envmod.operator_name():
        raise SystemExit("operator name unknown: run `python -m fab check` first")
    say(f"fab run: slots {','.join(workers)}, release {release}, parallel {a.parallel}, "
        f"hours {a.hours}, runs root {paths.runs_root()}")
    log_entry(workers, "RUN START", [f"release {release}", f"parallel {a.parallel}, hours {a.hours}",
                                     f"device {envmod.device_name(envmod.pick_device(a.device))}"])
    res = run_sweep(workers, release, parallel=a.parallel, hours=a.hours, device=a.device,
                    retry_failed=a.retry_failed, say=say)
    rr = res["results"]
    summary = (f"{res['dispatched']} runs started, ok {rr.get('ok', 0)}, diverged {rr.get('diverged', 0)}, "
               f"failed {rr.get('failed', 0)}, crashed {rr.get('crashed', 0)}; {res['elapsed'] / 3600:.2f} h; "
               f"stopped: {res['stop_reason']}; {res['remaining']} runs remain")
    say(summary)
    log_entry(workers, "RUN END", [summary])
    for w in workers:
        package(w, say=say)
    return 0


# ---------------------------------------------------------------- package / restore / collect / merge
def cmd_package(a) -> int:
    from .pack import package

    for w in parse_workers(a.worker):
        package(w, say=say)
    return 0


def cmd_restore(a) -> int:
    from .pack import restore

    ws = parse_workers(a.worker)
    if len(ws) != 1:
        raise SystemExit("restore takes one slot")
    restore(ws[0], Path(a.zip), say=say)
    return 0


def cmd_collect(a) -> int:
    from .pack import collect

    collect(Path(a.dir), say=say)
    return 0


def cmd_merge(a) -> int:
    from . import aggregate, dossier, plots

    ok = aggregate.inventory_check(say=say, strict=a.strict)
    if not ok and a.strict:
        return 1
    aggregate.build_all(say=say)
    plots.build_all(say=say)
    dossier.build(say=say)
    return 0


# ---------------------------------------------------------------- colab
def cmd_colab(a) -> int:
    from . import colab

    if a.colab_cmd == "start":
        colab.start(parse_workers(a.worker), a.parallel, a.hours, a.gpu, a.keep, a.dry_run, a.allow_dev,
                    skip_check=a.skip_check, poll_seconds=a.poll_seconds, say=say)
    elif a.colab_cmd == "status":
        colab.status(say=say)
    elif a.colab_cmd == "watch":
        colab.watch_cmd(say=say)
    elif a.colab_cmd == "pull":
        colab.pull(parse_workers(a.worker), dry_run=a.dry_run, say=say)
    elif a.colab_cmd == "stop":
        colab.stop(dry_run=a.dry_run, say=say)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def worker(sp, default=None, required=True):
        sp.add_argument("--worker", default=default, required=required and default is None,
                        help="w1, w2, w3, a list such as w1,w2, or all")

    def dev(sp):
        sp.add_argument("--allow-dev", action="store_true",
                        help="Phase 0 only: skip the release-tag check; runs are labelled dev-<commit>")

    sp = sub.add_parser("plan", help="print the run list for a slot")
    worker(sp)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("check", help="tests, smoke run and calibration before the first run")
    worker(sp)
    dev(sp)
    sp.add_argument("--operator", help="your name, stored once in .fab_operator")
    sp.add_argument("--device", help="cpu or cuda[:i]; default: GPU if present")
    sp.add_argument("--skip-slow", action="store_true", help="skip the 30-epoch baseline test (debugging only)")
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("calibrate", help="lead only: compute (and with --write record) the calibration value")
    sp.add_argument("--write", action="store_true")
    sp.add_argument("--device")
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("run", help="run a slot's assignment (resumable)")
    worker(sp)
    dev(sp)
    sp.add_argument("--parallel", type=int, default=1)
    sp.add_argument("--hours", type=float)
    sp.add_argument("--device")
    sp.add_argument("--retry-failed", action="store_true", help="rerun runs whose status is failed")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("status", help="planned, done, diverged, failed and remaining runs")
    sp.add_argument("--worker", default="all")
    sp.add_argument("--all", action="store_true", help="lead: progress across all workers from results/raw")
    sp.add_argument("--root", help="runs root to inspect (default: this platform's run folder)")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("package", help="write the submission zips")
    worker(sp)
    sp.set_defaults(func=cmd_package)

    sp = sub.add_parser("restore", help="unpack an earlier results zip so finished runs are skipped")
    worker(sp)
    sp.add_argument("zip")
    sp.set_defaults(func=cmd_restore)

    sp = sub.add_parser("collect", help="lead: unpack all zips into results/raw/<worker>/")
    sp.add_argument("dir")
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("merge", help="lead: inventory check, tables, figures and dossier")
    sp.add_argument("--strict", action="store_true", help="stop if any planned run is missing")
    sp.set_defaults(func=cmd_merge)

    sp = sub.add_parser("colab", help="run on Colab Pro through the Colab CLI")
    csub = sp.add_subparsers(dest="colab_cmd", required=True)
    cs = csub.add_parser("start")
    worker(cs)
    dev(cs)
    cs.add_argument("--parallel", type=int, default=2)
    cs.add_argument("--hours", type=float, required=True)
    cs.add_argument("--gpu", default="T4")
    cs.add_argument("--keep", action="store_true", help="do not release the runtime at the end")
    cs.add_argument("--dry-run", action="store_true", help="print every Colab CLI command without running any")
    cs.add_argument("--skip-check", action="store_true", help="skip fab check on the runtime (Phase 0 timing only)")
    cs.add_argument("--poll-seconds", type=int, default=600)
    csub.add_parser("status")
    csub.add_parser("watch", help="reattach the foreground poller")
    cs = csub.add_parser("pull")
    cs.add_argument("--worker", default="all")
    cs.add_argument("--dry-run", action="store_true")
    cs = csub.add_parser("stop")
    cs.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_colab)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a) or 0
    except envmod.ReleaseError as exc:
        say(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
