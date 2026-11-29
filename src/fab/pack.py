"""package, restore and collect (SPEC section 12).

Zip layout (paths inside the zip are relative to the runs root):
  <worker>/LOG.md
  <worker>/<tier>/<run_id>/{config.json, env.json, metrics.jsonl, summary.json, recon.png, stdout.log, DONE}
Results zips are cumulative (every finished run of the slot). Checkpoint zips are incremental:
each holds only checkpoints not in an earlier checkpoint zip of the slot (DECISION D-23).
"""
from __future__ import annotations

import csv
import hashlib
import io
import shutil
import zipfile
from pathlib import Path

from . import env as envmod
from . import fileio, paths

SMALL_FILES = ("config.json", "env.json", "metrics.jsonl", "summary.json", "recon.png", "stdout.log", "DONE")
CKPT_FILES = ("ckpt_final.pt", "ckpt_init.pt")


def _run_dirs(wdir: Path):
    for done in sorted(wdir.glob("t*/*/DONE")):
        yield done.parent


def package(worker: str, root: Path | None = None, submit: Path | None = None, say=print) -> list[Path]:
    root = Path(root or paths.runs_root())
    submit = Path(submit or paths.submit_dir(worker))
    submit.mkdir(parents=True, exist_ok=True)
    wdir = root / worker
    stamp = envmod.utc_stamp()
    made = []

    res = submit / f"{worker}_results_{stamp}.zip"
    tmp = res.with_suffix(".zip.partial")
    n_runs = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        log = paths.worker_log(worker, root)
        if log.exists():
            z.write(log, f"{worker}/LOG.md")
        for rd in _run_dirs(wdir):
            n_runs += 1
            for f in SMALL_FILES:
                if (rd / f).exists():
                    z.write(rd / f, f"{rd.relative_to(root)}/{f}")
    tmp.replace(res)
    made.append(res)

    manifest_path = wdir / "ckpt_manifest.json"
    manifest = set(fileio.read_json(manifest_path)) if manifest_path.exists() else set()
    new = []
    for rd in _run_dirs(wdir):
        for f in CKPT_FILES:
            p = rd / f
            rel = f"{rd.relative_to(root)}/{f}"
            if p.exists() and rel not in manifest:
                new.append((p, rel))
    if new:
        ck = submit / f"{worker}_ckpts_{stamp}.zip"
        tmp = ck.with_suffix(".zip.partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for p, rel in new:
                z.write(p, rel)
        tmp.replace(ck)
        made.append(ck)
        fileio.write_json(manifest_path, sorted(manifest | {rel for _, rel in new}))
    say(f"packaged {worker}: {n_runs} finished runs, {len(new)} new checkpoint files")
    for m in made:
        say(f"  {m}")
    say(f"Next step: upload these zips to your folder `{worker}/` in the shared Drive folder "
        "fa-bottleneck-submissions/ (link in WORKER_GUIDE.md).")
    return made


def _zip_workers(z: zipfile.ZipFile) -> set[str]:
    return {n.split("/", 1)[0] for n in z.namelist() if "/" in n}


def restore(worker: str, zip_path: Path, root: Path | None = None, say=print) -> int:
    """Unpack an earlier results zip so finished runs are skipped. Existing finished runs are
    never overwritten."""
    root = Path(root or paths.runs_root())
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        ws = _zip_workers(z)
        if ws != {worker}:
            raise SystemExit(f"{zip_path} holds slot(s) {sorted(ws)}, not {worker}")
        names = z.namelist()
        run_prefixes = sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/DONE")})
        for pre in run_prefixes:
            dest = root / pre
            if (dest / "DONE").exists():
                continue
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True)
            members = [m for m in names if m.startswith(pre + "/") and not m.endswith("/DONE")]
            for m in members:
                with z.open(m) as src, open(dest / m.rsplit("/", 1)[1], "wb") as dst:
                    shutil.copyfileobj(src, dst)
            fileio.touch_atomic(dest / "DONE")
            n += 1
        log_name = f"{worker}/LOG.md"
        if log_name in names:
            log = paths.worker_log(worker, root)
            if not log.exists():
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_bytes(z.read(log_name))
    say(f"restored {n} finished run(s) for {worker} into {root / worker}")
    return n


# ---------------------------------------------------------------- collect (lead only)
def archive_superseded(raw: Path | None = None, archive: Path | None = None, registry=None,
                       assignments=None, say=print) -> list[str]:
    """Move main runs whose configuration's chosen learning rate has since changed out of
    results/raw into results/archive/superseded-lr/ (beside raw; SPEC section 15: old runs are kept, never
    mixed into the tables; DEVIATION 2026-11-29). Only final selections count: while a
    configuration still waits for a pilot, its runs stay where they are."""
    from .plan import ALL_WORKERS, Planner, Registry, load_assignments, parse_run_id

    raw = Path(raw or paths.RAW_DIR)
    archive = Path(archive or raw.parent / "archive" / "superseded-lr")
    reg = registry or Registry.load()
    asg = assignments or load_assignments(list(ALL_WORKERS))
    plan = Planner(reg, asg, raw, release=envmod.release_tag()).plan()
    chosen = {(s.tier, s.dataset, s.arch, s.method): s.chosen for s in plan.selections if s.chosen is not None}
    pilot_seed = reg.defaults["pilot_seed"]
    moved = []
    for rd in sorted(raw.glob("w*/t*/*/DONE")):
        rd = rd.parent
        try:
            p = parse_run_id(rd.name)
        except ValueError:
            continue
        lr = chosen.get((p["tier"], p["dataset"], p["arch"], p["method"]))
        if p["seed"] == pilot_seed or lr is None or p["lr"] == lr:
            continue
        dest = archive / rd.relative_to(raw)
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(rd), str(dest))
        moved.append(rd.name)
    if moved:
        say(f"collect: {len(moved)} main run(s) at a superseded learning rate moved to {archive}")
    return moved


class CollectConflict(SystemExit):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def accepted_releases() -> set[str]:
    from .plan import load_reruns

    rel = envmod.release_tag()
    _, compatible = load_reruns(rel)
    return {rel} | compatible


def collect(sub_dir: Path, raw: Path | None = None, store: Path | None = None, logs: Path | None = None,
            accept: set[str] | None = None, say=print) -> dict:
    """Unpack every zip under ``sub_dir`` into results/raw/<worker>/ and the checkpoint store.

    Rejects runs from another release. The same run from one operator twice: keep the newest
    (by env.json start_time). From two different operators: stop and report.
    """
    from .plan import load_reruns

    raw = Path(raw or paths.RAW_DIR)
    store = Path(store or paths.CHECKPOINT_STORE)
    logs = Path(logs or paths.LOGS_DIR)
    accept = accept or accepted_releases()
    rerun_ids, _ = load_reruns(envmod.release_tag())
    current = envmod.release_tag()
    zips = sorted(Path(sub_dir).rglob("*.zip"))
    stats = {"zips": len(zips), "added": 0, "replaced": 0, "kept": 0, "rejected": [], "conflicts": [], "ckpts": 0}
    newest_log: dict[str, tuple[str, bytes]] = {}

    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            if "_results_" in zp.name:
                for n in names:
                    if n.endswith("/LOG.md"):
                        w = n.split("/", 1)[0]
                        if w not in newest_log or zp.name > newest_log[w][0]:
                            newest_log[w] = (zp.name, z.read(n))
                for pre in sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/DONE")}):
                    files = {m.rsplit("/", 1)[1]: m for m in names if m.startswith(pre + "/")}
                    env = __import__("json").loads(z.read(files["env.json"])) if "env.json" in files else {}
                    run_id = pre.rsplit("/", 1)[1]
                    rel = env.get("release")
                    if rel not in accept or (run_id in rerun_ids and rel != current):
                        stats["rejected"].append(f"{run_id} (release {rel}) from {zp.name}")
                        continue
                    dest = raw / pre
                    if (dest / "DONE").exists():
                        old = fileio.read_json(dest / "env.json")
                        if old.get("operator") != env.get("operator"):
                            stats["conflicts"].append(
                                f"{run_id}: operators {old.get('operator')!r} and {env.get('operator')!r} ({zp.name})")
                            continue
                        if (env.get("start_time") or "") <= (old.get("start_time") or ""):
                            stats["kept"] += 1
                            continue
                        stats["replaced"] += 1
                        shutil.rmtree(dest)
                    else:
                        stats["added"] += 1
                    dest.mkdir(parents=True, exist_ok=True)
                    for fname, m in files.items():
                        if fname != "DONE":
                            (dest / fname).write_bytes(z.read(m))
                    fileio.touch_atomic(dest / "DONE")
            elif "_ckpts_" in zp.name:
                for n in names:
                    target = store / n
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(n) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        stats["ckpts"] += 1

    for w, (_, data) in newest_log.items():
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{w}.md").write_bytes(data)

    # CHECKPOINTS.csv: every checkpoint with run ID, worker, file and SHA-256
    rows = []
    for p in sorted(store.glob("w*/t*/*/ckpt_*.pt")):
        rel = p.relative_to(store)
        rows.append({"run_id": rel.parts[2], "worker": rel.parts[0], "file": str(rel), "sha256": _sha256(p)})
    raw.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=["run_id", "worker", "file", "sha256"])
    wr.writeheader()
    wr.writerows(rows)
    fileio.write_text(raw / "CHECKPOINTS.csv", buf.getvalue())

    say(f"collect: {stats['zips']} zip(s); {stats['added']} runs added, {stats['replaced']} replaced by newer, "
        f"{stats['kept']} already present; {stats['ckpts']} checkpoint files stored; "
        f"{len(stats['rejected'])} rejected; {len(stats['conflicts'])} conflicts")
    for r in stats["rejected"]:
        say(f"  REJECTED {r}")
    moved = archive_superseded(raw, say=say)
    stats["archived"] = len(moved)
    if stats["conflicts"]:
        for c in stats["conflicts"]:
            say(f"  CONFLICT {c}")
        raise CollectConflict("collect stopped: the same run arrived from two different operators (see above)")
    return stats
