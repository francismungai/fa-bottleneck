"""SPEC section 9, test 14, plus package / restore / collect and the command line."""
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from fab import colab, fileio
from fab import env as envmod
from fab.__main__ import main
from fab.pack import CollectConflict, collect, package, restore


# ---------------------------------------------------------------- test 14
def test_14_colab_dry_run_prints_commands_in_order(capsys, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError(f"dry run must not execute anything: {a}")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    rc = main(["colab", "start", "--worker", "all", "--parallel", "2", "--hours", "20", "--gpu", "T4", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    cmds = [l[2:] for l in out.splitlines() if l.startswith("$ ")]
    expected_order = ["colab usage", "colab sessions", "colab new -s fab --gpu T4", "colab drivemount -s fab",
                      "colab exec -s fab", "colab upload -s fab", "colab exec -s fab", "colab exec -s fab",
                      "colab exec -s fab", "colab exec -s fab", "colab exec -s fab", "colab exec -s fab",
                      "colab download -s fab", "colab download -s fab", "colab download -s fab",  # w1-w3
                      "colab stop -s fab"]
    assert len(cmds) == len(expected_order), cmds
    for got, want in zip(cmds, expected_order):
        assert got.startswith(want), (got, want)
    assert "fab check" in out and "launch fab run in the background" in out and "poll progress" in out
    assert "'--parallel', '2'" not in out  # args are JSON-encoded
    assert '"--parallel", "2"' in out and '"--hours", "20.0"' in out


def test_colab_pull_and_stop_dry_run(capsys, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed")))
    assert main(["colab", "pull", "--worker", "w1", "--dry-run"]) == 0
    assert main(["colab", "stop", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "$ colab new -s fab-pull" in out and "$ colab download -s fab-pull" in out
    assert "$ colab stop -s fab" in out


def test_parse_balance():
    assert colab.parse_balance("Compute units balance: 87.5\nRate: 1.2/h") == 87.5
    assert colab.parse_balance("nothing here") is None


# ---------------------------------------------------------------- package / restore / collect
def _fake_run(root, worker, run_id, operator="Ann", start="2026-11-28T00:00:00Z", release="v1.0"):
    rd = Path(root) / worker / run_id.split("__")[0] / run_id
    rd.mkdir(parents=True, exist_ok=True)
    fileio.write_json(rd / "config.json", {"run_id": run_id})
    fileio.write_json(rd / "env.json", {"operator": operator, "start_time": start, "release": release})
    fileio.write_json(rd / "summary.json", {"status": "ok"})
    (rd / "metrics.jsonl").write_text("")
    (rd / "stdout.log").write_text("log")
    (rd / "ckpt_final.pt").write_bytes(b"ckpt")
    (rd / "DONE").touch()
    return rd


def test_package_restore_collect_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(envmod, "release_tag", lambda: "v1.0")
    root, sub = tmp_path / "runs", tmp_path / "submit"
    _fake_run(root, "w2", "t1__fmnist__bn-k8__fa__lr0.03__s0")
    _fake_run(root, "w2", "t1__fmnist__bn-k8__fa__lr0.03__s1")
    (root / "w2" / "t1" / "t1__fmnist__bn-k8__fa__lr0.03__s2").mkdir(parents=True)  # unfinished: not packaged
    (root / "w2" / "LOG.md").write_text("# log\n")
    made = package("w2", root=root, submit=sub, say=lambda m: None)
    assert len(made) == 2
    with zipfile.ZipFile(made[0]) as z:
        names = z.namelist()
        assert "w2/LOG.md" in names and not any(n.endswith(".pt") for n in names)
        assert not any("lr0.03__s2" in n for n in names)
    # incremental checkpoints: a second package has no new checkpoints
    made2 = package("w2", root=root, submit=sub, say=lambda m: None)
    assert len(made2) == 1

    # restore into an empty root on another machine
    root2 = tmp_path / "runs2"
    assert restore("w2", made[0], root=root2, say=lambda m: None) == 2
    assert (root2 / "w2" / "t1" / "t1__fmnist__bn-k8__fa__lr0.03__s0" / "DONE").exists()
    with pytest.raises(SystemExit):
        restore("w3", made[0], root=root2, say=lambda m: None)

    # collect
    raw, store, logs = tmp_path / "raw", tmp_path / "ckpts", tmp_path / "logs"
    st = collect(sub, raw=raw, store=store, logs=logs, accept={"v1.0"}, say=lambda m: None)
    assert st["added"] == 2 and st["ckpts"] == 2
    assert (logs / "w2.md").read_text() == "# log\n"
    csv = (raw / "CHECKPOINTS.csv").read_text().splitlines()
    assert len(csv) == 3 and csv[0] == "run_id,worker,file,sha256"


def test_collect_rejects_other_release_and_reports_two_operators(tmp_path, monkeypatch):
    monkeypatch.setattr(envmod, "release_tag", lambda: "v1.0")
    raw, store, logs = tmp_path / "raw", tmp_path / "ckpts", tmp_path / "logs"
    rid = "t1__mnist__bn-k8__fa__lr0.03__s0"
    # same operator twice: newest kept
    for i, start in enumerate(["2026-11-28T00:00:00Z", "2026-11-29T00:00:00Z"]):
        r = tmp_path / f"r{i}"
        _fake_run(r, "w1", rid, start=start)
        package("w1", root=r, submit=tmp_path / f"s{i}", say=lambda m: None)
    st = collect(tmp_path / "s0", raw=raw, store=store, logs=logs, accept={"v1.0"}, say=lambda m: None)
    st = collect(tmp_path / "s1", raw=raw, store=store, logs=logs, accept={"v1.0"}, say=lambda m: None)
    assert st["replaced"] == 1
    assert fileio.read_json(raw / "w1" / "t1" / rid / "env.json")["start_time"] == "2026-11-29T00:00:00Z"
    # another release: rejected
    r = tmp_path / "rdev"
    _fake_run(r, "w1", "t1__mnist__bn-k8__fa__lr0.03__s1", release="dev-abc")
    package("w1", root=r, submit=tmp_path / "sdev", say=lambda m: None)
    st = collect(tmp_path / "sdev", raw=raw, store=store, logs=logs, accept={"v1.0"}, say=lambda m: None)
    assert st["added"] == 0 and len(st["rejected"]) == 1
    # two operators: stop
    r = tmp_path / "rbob"
    _fake_run(r, "w1", rid, operator="Bob", start="2026-11-30T00:00:00Z")
    package("w1", root=r, submit=tmp_path / "sbob", say=lambda m: None)
    with pytest.raises(CollectConflict):
        collect(tmp_path / "sbob", raw=raw, store=store, logs=logs, accept={"v1.0"}, say=lambda m: None)


def test_release_gate_refuses_without_tag(monkeypatch):
    monkeypatch.setattr(envmod, "release_tag", lambda: "v9.9")
    monkeypatch.delenv("FAB_ALLOW_DEV", raising=False)
    with pytest.raises(envmod.ReleaseError):
        envmod.release_label(allow_dev=False)
    assert envmod.release_label(allow_dev=True).startswith("dev-")


def test_cli_plan_runs():
    r = subprocess.run([sys.executable, "-m", "fab", "plan", "--worker", "w3"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "t2__mnist__d-4__bp__lr0.3__s100" in r.stdout and "lrTBD" in r.stdout
