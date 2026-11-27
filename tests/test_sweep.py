"""SPEC section 9, tests 10 and 13, plus the planner and learning-rate selection."""
from collections import Counter
from pathlib import Path

import pytest

from fab import fileio
from fab.plan import (Planner, Registry, fmt_lr, load_assignments, lr_from_index, lr_index,
                      make_run_id, parse_run_id, parse_workers)
from fab.sweep import run_sweep

MINI = {
    "t1": {
        "families": [
            {"name": "mini", "datasets": ["mnist"], "archs": ["bn-k8", "bn-k4"], "reference": "bn-k8",
             "methods": ["bp", "fa"], "reference_grid": [0.1, 0.03], "seeds": [0, 1]}
        ]
    }
}
FAST = {"epochs": 1, "train_subset": 1024, "readout": {"epochs": 1}, "probe_steps": [0, 4]}
ASSIGN = {"w1": [{"tier": "t1", "dataset": "mnist"}]}


def mini_registry():
    reg = Registry.load()
    return Registry(MINI, reg.defaults)


def sweep(root, parallel=1, **kw):
    return run_sweep(["w1"], "test", parallel=parallel, root=root, registry=mini_registry(),
                     assignments=ASSIGN, overrides=FAST, device="cpu", say=lambda m: None, **kw)


def final_planner(root):
    return Planner(mini_registry(), ASSIGN, root, release="test")


def val_losses(root):
    out = {}
    for s in Path(root).glob("w1/t1/*/summary.json"):
        out[s.parent.name] = fileio.read_json(s)["final"]["val_loss"]
    return out


# ---------------------------------------------------------------- ladder and IDs
def test_lr_ladder():
    grid = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
    idx = [lr_index(x) for x in grid]
    assert idx == sorted(idx, reverse=True) and all(a - b == 1 for a, b in zip(idx, idx[1:]))
    for x in grid + [1.0, 0.0003, 0.0001, 3.0]:
        assert lr_from_index(lr_index(x)) == x
    assert lr_from_index(lr_index(0.1) - 1) == 0.03
    assert lr_from_index(lr_index(0.001) + 1) == 0.003
    assert make_run_id("t1", "mnist", "bn-k8", "dfa", 0.03, 2) == "t1__mnist__bn-k8__dfa__lr0.03__s2"
    assert fmt_lr(0.0003) == "0.0003"
    assert parse_run_id("t1__mnist__bn-k8__dfa__lr0.03__s2")["lr"] == 0.03


def test_parse_workers():
    assert parse_workers("all") == ["w1", "w2", "w3"]
    assert parse_workers("w2,w1") == ["w1", "w2"]
    with pytest.raises(SystemExit):
        parse_workers("w4")


def _fake_done(root, spec, val_acc, status="ok"):
    rd = Path(root) / spec.worker / spec.tier / spec.run_id
    rd.mkdir(parents=True, exist_ok=True)
    fileio.write_json(rd / "summary.json", {"status": status, "kind": "classifier",
                                            "best": {"val_acc": val_acc, "val_loss": 1 - val_acc}})
    (rd / "DONE").touch()


def test_planner_lr_selection_with_extension(tmp_path):
    """Reference grid -> lr_ref; local grid; edge pick extends once; ties go to the lower lr."""
    reg = Registry.load()
    reg = Registry({"t1": {"families": [{"name": "bn", "datasets": ["mnist"], "archs": ["bn-k256", "bn-k8"],
                                          "reference": "bn-k256", "methods": ["fa"],
                                          "reference_grid": [0.3, 0.1, 0.03, 0.01, 0.003, 0.001],
                                          "seeds": [0, 1, 2]}]}}, reg.defaults)
    P = Planner(reg, ASSIGN, tmp_path, release="test")
    p = P.plan()
    assert [r.phase for r in p.runs] == ["ref"] * 6
    assert sum(x.count for x in p.pending if x.phase == "main") == 6
    scores = {0.3: 0.5, 0.1: 0.9, 0.03: 0.95, 0.01: 0.94, 0.003: 0.9, 0.001: 0.8}
    for r in p.runs:
        _fake_done(tmp_path, r, scores[r.lr])
    p = P.plan()
    todo = p.todo()
    # reference arch: local grid 0.1/0.03/0.01 all done already -> mains at 0.03
    mains = [r for r in todo if r.arch == "bn-k256"]
    assert {r.lr for r in mains} == {0.03} and {r.seed for r in mains} == {0, 1, 2}
    local = [r for r in todo if r.arch == "bn-k8"]
    assert sorted(r.lr for r in local) == [0.01, 0.03, 0.1]
    # bn-k8: best at the low edge (0.01) -> extend to 0.003
    for r in local:
        _fake_done(tmp_path, r, {0.1: 0.5, 0.03: 0.6, 0.01: 0.7}[r.lr])
    p = P.plan()
    ext = [r for r in p.todo() if r.arch == "bn-k8"]
    assert [(r.phase, r.lr) for r in ext] == [("ext", 0.003)]
    # extension also at the edge and best -> accepted, no second extension
    _fake_done(tmp_path, ext[0], 0.8)
    p = P.plan()
    k8 = [r for r in p.todo() if r.arch == "bn-k8"]
    assert {(r.phase, r.lr) for r in k8} == {("main", 0.003)}
    sel = [s for s in p.selections if s.arch == "bn-k8"][0]
    assert sel.extended and sel.chosen == 0.003


def test_diverged_pilot_is_worst(tmp_path):
    reg = Registry.load()
    reg = Registry({"t1": {"families": [{"name": "bn", "datasets": ["mnist"], "archs": ["bn-k256"],
                                          "reference": "bn-k256", "methods": ["bp"],
                                          "reference_grid": [0.3, 0.1, 0.03], "seeds": [0]}]}}, reg.defaults)
    P = Planner(reg, ASSIGN, tmp_path, release="test")
    for r in P.plan().runs:
        _fake_done(tmp_path, r, 0.99 if r.lr == 0.3 else 0.5, status="diverged" if r.lr == 0.3 else "ok")
    p = P.plan()
    assert all(s.lr_ref == 0.03 for s in p.selections)  # tie between 0.1 and 0.03 -> lower lr


def test_real_assignments_cover_every_configuration_once():
    reg = Registry.load()
    P = Planner(reg, load_assignments(["w1", "w2", "w3"]), Path("/nonexistent"), release="test")
    p = P.plan()
    configs = Counter((s.tier, s.dataset, s.arch, s.method) for s in p.selections)
    assert all(v == 1 for v in configs.values())
    per_tier = Counter(k[0] for k in configs)
    assert per_tier == {"t1": 64, "t2": 40, "t3": 64, "t4": 52}
    owners = {}
    for s in p.selections:
        owners.setdefault((s.tier, s.dataset, s.arch), set()).add(s.worker)
    assert all(len(v) == 1 for v in owners.values()), "all methods of a configuration stay on one worker"


# ---------------------------------------------------------------- test 10
def test_10_resume_skips_finished_and_never_duplicates(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    log = tmp_path / "exec.log"
    monkeypatch.setenv("FAB_EXEC_LOG", str(log))
    r1 = sweep(root, max_runs=5)
    assert r1["dispatched"] == 5
    done_first = {p.parent.name for p in root.glob("w1/t1/*/DONE")}
    assert len(done_first) == 5
    # simulate a run killed half way: files present, no DONE, stale LOCK
    P = final_planner(root)
    nxt = P.plan().todo()[0]
    half = root / "w1" / "t1" / nxt.run_id
    half.mkdir(parents=True)
    (half / "metrics.jsonl").write_text('{"type": "epoch"}\n')
    (half / "LOCK").write_text("{}")
    r2 = sweep(root)
    assert r2["stop_reason"] == "finished" and r2["remaining"] == 0
    runs = log.read_text().split()
    assert len(runs) == len(set(runs)), "a run was executed twice"
    p = final_planner(root).plan()
    assert all(r.state == "done" for r in p.runs) and not p.pending
    assert set(runs) == {r.run_id for r in p.runs}
    assert not list(root.glob("w1/t1/*/LOCK"))
    assert (half / "DONE").exists() and (half / "summary.json").exists()


# ---------------------------------------------------------------- test 13
def test_13_parallel_equivalence(tmp_path, monkeypatch):
    out = {}
    for n in (1, 2):
        root = tmp_path / f"p{n}"
        log = tmp_path / f"exec{n}.log"
        monkeypatch.setenv("FAB_EXEC_LOG", str(log))
        r = sweep(root, parallel=n)
        assert r["stop_reason"] == "finished"
        runs = log.read_text().split()
        assert len(runs) == len(set(runs)), f"--parallel {n} ran something twice"
        out[n] = val_losses(root)
    assert set(out[1]) == set(out[2])
    for rid in out[1]:
        assert abs(out[1][rid] - out[2][rid]) < 1e-6, rid
