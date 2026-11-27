"""Runs one or more worker slots' assignments; resumable (SPEC section 12).

- Runs with a DONE file are skipped; anything else is (re)run from the start.
- ``parallel`` N > 1 starts N long-lived worker processes, assigned to GPUs in turn. The parent
  process takes the next available run in priority order, claims it with a LOCK file in its
  run folder and hands it to a free worker, so no run is done twice (DECISION D-16).
- A configuration's main runs only become available once its pilots have chosen the
  learning rate; until then free processes take other runs.
- Claims left by a crashed process are cleared at the next start.
- With ``hours``, no new run starts once the budget is used; running ones finish.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import shutil
import socket
import time
from pathlib import Path

from . import env as envmod
from . import fileio, paths
from .plan import Planner, Registry, RunSpec, load_assignments, load_reruns

_DEVICE: str | None = None


def _init_worker(device_queue, threads: int | None):
    global _DEVICE
    import torch

    _DEVICE = device_queue.get()
    if threads:
        torch.set_num_threads(threads)
    if _DEVICE.startswith("cuda"):
        torch.cuda.set_device(torch.device(_DEVICE))


def _execute_remote(cfg: dict, run_dir: str, env: dict) -> tuple[str, str, float]:
    from .train import execute

    s = execute(cfg, Path(run_dir), env, device=_DEVICE)
    _exec_hook(cfg["run_id"])
    return cfg["run_id"], s["status"], s.get("total_seconds", 0.0)


def _exec_hook(run_id: str) -> None:
    """Test hook: FAB_EXEC_LOG names a file that receives one line per executed run."""
    p = os.environ.get("FAB_EXEC_LOG")
    if p:
        fileio.append_text(Path(p), run_id + "\n")


class _SyncExecutor:
    """In-process executor used for --parallel 1."""

    def __init__(self, device):
        self.device = device

    def submit(self, cfg, run_dir, env):
        from .train import execute

        fut: cf.Future = cf.Future()
        s = execute(cfg, Path(run_dir), env, device=self.device, echo=True)
        _exec_hook(cfg["run_id"])
        fut.set_result((cfg["run_id"], s["status"], s.get("total_seconds", 0.0)))
        return fut

    def shutdown(self, **kw):
        pass


def _devices(parallel: int, device: str | None) -> list[str]:
    import torch

    if device:
        return [device] * parallel
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return [f"cuda:{i % n}" for i in range(parallel)]
    return ["cpu"] * parallel


def clear_locks(root: Path, workers) -> list[Path]:
    cleared = []
    for w in workers:
        for lock in (Path(root) / w).glob("*/*/LOCK"):
            lock.unlink(missing_ok=True)
            cleared.append(lock)
    return cleared


def _write_lock(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    fileio.write_json(run_dir / "LOCK", {"host": socket.gethostname(), "pid": os.getpid(), "time": envmod.utc_now()})


def _archive(run_dir: Path, root: Path, worker: str) -> None:
    """Move a run superseded by a bug-fix release into a dated archive folder (SPEC section 15)."""
    rel = run_dir.relative_to(root / worker)
    dest = root / worker / "archive" / envmod.utc_stamp() / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(dest))


def make_planner(workers, root=None, registry=None, assignments=None, release=None, overrides=None) -> Planner:
    registry = registry or Registry.load()
    assignments = assignments or load_assignments(workers)
    rel = release or envmod.release_tag()
    rerun_ids, _ = load_reruns(rel)
    return Planner(registry, assignments, Path(root or paths.runs_root()), release=rel,
                   rerun_ids=rerun_ids, overrides=overrides)


def run_sweep(
    workers: list[str],
    release: str,
    *,
    parallel: int = 1,
    hours: float | None = None,
    root: Path | None = None,
    registry: Registry | None = None,
    assignments: dict | None = None,
    overrides: dict | None = None,
    device: str | None = None,
    max_runs: int | None = None,
    retry_failed: bool = False,
    say=print,
) -> dict:
    root = Path(root or paths.runs_root())
    planner = make_planner(workers, root, registry, assignments, release, overrides)
    # `release` may be a dev label; the planner keeps the tag for rerun checks
    cleared = clear_locks(root, workers)
    if cleared:
        say(f"cleared {len(cleared)} stale claim(s) left by an earlier session")

    plan = planner.plan()
    if retry_failed:
        n = 0
        for r in plan.runs:
            if r.state == "done" and r.status == "failed":
                (planner.run_dir(r.worker, r.tier, r.run_id) / "DONE").unlink()
                planner.forget(planner.run_dir(r.worker, r.tier, r.run_id))
                n += 1
        say(f"--retry-failed: {n} failed run(s) will be rerun")
        plan = planner.plan()

    from . import data as datamod

    for ds in sorted({r.dataset for r in plan.runs}):
        datamod.ensure_downloaded(ds)

    envs = {w: envmod.base_env(w, release) for w in workers}
    if parallel > 1:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for d in _devices(parallel, device):
            q.put(d)
        threads = None
        if all(d == "cpu" for d in _devices(parallel, device)):
            threads = max(1, (os.cpu_count() or 1) // parallel)
        executor = cf.ProcessPoolExecutor(max_workers=parallel, mp_context=ctx,
                                          initializer=_init_worker, initargs=(q, threads))
    else:
        executor = _SyncExecutor(_devices(1, device)[0])

    t_start = time.time()
    in_flight: dict[cf.Future, RunSpec] = {}
    dispatched = 0
    results = {"ok": 0, "diverged": 0, "failed": 0, "crashed": 0}
    crashed: set[str] = set()
    stop_reason = "finished"

    def budget_left() -> bool:
        if max_runs is not None and dispatched >= max_runs:
            return False
        return hours is None or (time.time() - t_start) < hours * 3600

    def handle(fut: cf.Future, spec: RunSpec):
        rd = planner.run_dir(spec.worker, spec.tier, spec.run_id)
        (rd / "LOCK").unlink(missing_ok=True)
        planner.forget(rd)
        try:
            _, status, secs = fut.result()
            results[status] = results.get(status, 0) + 1
            say(f"[{spec.worker}] {status:8s} {spec.run_id} ({secs:.0f}s)")
        except Exception as exc:  # worker process died; the run has no DONE and is retried later
            results["crashed"] += 1
            crashed.add(spec.run_id)
            say(f"[{spec.worker}] CRASHED  {spec.run_id}: {type(exc).__name__}: {exc}")

    try:
        while True:
            plan = planner.plan()
            busy = {s.run_id for s in in_flight.values()}
            todo = [r for r in plan.todo() if r.run_id not in busy and r.run_id not in crashed]
            while todo and len(in_flight) < parallel and budget_left():
                spec = todo.pop(0)
                rd = planner.run_dir(spec.worker, spec.tier, spec.run_id)
                if spec.state == "rerun":
                    _archive(rd, root, spec.worker)
                _write_lock(rd)
                cfg = planner.config(spec)
                env = {**envs[spec.worker]}
                if parallel > 1:
                    fut = executor.submit(_execute_remote, cfg, str(rd), env)
                else:
                    fut = executor.submit(cfg, rd, env)
                in_flight[fut] = spec
                dispatched += 1
                if parallel == 1:
                    break  # re-plan after every run so new runs become available
            if not in_flight:
                if not budget_left() and todo:
                    stop_reason = "time budget used" if hours is not None else "run limit reached"
                elif plan.pending and not todo:
                    stop_reason = "blocked: pilots missing (see `fab status`)"
                break
            done, _ = cf.wait(list(in_flight), return_when=cf.FIRST_COMPLETED)
            for fut in done:
                handle(fut, in_flight.pop(fut))
            if isinstance(executor, cf.ProcessPoolExecutor) and executor._broken:  # type: ignore[attr-defined]
                stop_reason = "a worker process crashed; restart `fab run` to continue"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        say("interrupted: unfinished runs will restart next time")
    finally:
        executor.shutdown(wait=False, cancel_futures=True) if parallel > 1 else None

    elapsed = time.time() - t_start
    plan = planner.plan()
    remaining = len(plan.todo()) + sum(p.count for p in plan.pending)
    return {"dispatched": dispatched, "results": results, "elapsed": elapsed,
            "stop_reason": stop_reason, "remaining": remaining}
