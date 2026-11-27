import os
from pathlib import Path

import pytest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    """Isolated runs root and scratch for one test."""
    root = tmp_path / "runs"
    monkeypatch.setenv("FAB_RUNS_DIR", str(root))
    monkeypatch.delenv("FAB_SCRATCH", raising=False)
    monkeypatch.setenv("FAB_PLATFORM", "local")
    return root


def make_cfg(arch="bn-k8", method="fa", lr=0.03, seed=0, **over):
    from fab.plan import Registry, RunSpec, make_run_id, resolve_config

    reg = Registry.load()
    dataset = over.pop("dataset", "mnist")
    rid = make_run_id("t1", dataset, arch, method, lr, seed)
    spec = RunSpec(rid, "w1", "t1", "test", dataset, arch, method, lr, seed, "main", ())
    return resolve_config(reg, spec, over)
