"""`fab colab` against a fake `colab` executable: a client that does not answer is timed out and retried
only where that is safe, and a start that fails after allocation releases the runtime
(RESEARCH_LOG 2026-11-28 FAILURE)."""
import sys

import pytest

from fab import colab as C

FAKE = r'''#!{python}
import pathlib, sys, time
log = pathlib.Path({log!r})
args = sys.argv[1:]
stdin = sys.stdin.read() if args and args[0] == "exec" else ""
n = len(log.read_text().splitlines()) if log.exists() else 0
with log.open("a") as f:
    f.write(" ".join(args) + "\n")
mode = {mode!r}
if mode == "hang_once" and n == 0:
    time.sleep(60)
if mode == "hang":
    time.sleep(60)
if args[0] == "usage":
    print("Balance: 90.0 compute units")
if args[0] == "exec":
    if "DRIVE_OK" in stdin:
        print("DRIVE_OK True")
    if mode == "setup_fails" and "SETUP_OK" in stdin:
        sys.exit(1)
    print("OK")
'''


def fake_colab(tmp_path, mode):
    log = tmp_path / "calls.log"
    exe = tmp_path / "colab"
    exe.write_text(FAKE.format(python=sys.executable, log=str(log), mode=mode))
    exe.chmod(0o755)
    return str(exe), log


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)


def test_hung_client_is_timed_out_and_retried(tmp_path):
    exe, log = fake_colab(tmp_path, "hang_once")
    r = C.Colab(exe=exe, say=lambda *a: None).exec_py("s", "print(1)", "probe", timeout_s=60, retries=1,
                                                      local_timeout=3)
    assert r.returncode == 0 and "OK" in r.stdout
    assert len(log.read_text().splitlines()) == 2


def test_launch_is_never_retried(tmp_path, monkeypatch):
    exe, log = fake_colab(tmp_path, "hang")
    monkeypatch.setattr(C, "EXEC_SLACK", 3 - 120)  # launch's local limit becomes 3 s
    with pytest.raises(SystemExit, match="fab colab status"):
        C.launch(C.Colab(exe=exe, say=lambda *a: None), "print('LAUNCHED')")
    assert len(log.read_text().splitlines()) == 1


def test_failed_start_releases_the_runtime(tmp_path, monkeypatch):
    exe, log = fake_colab(tmp_path, "setup_fails")
    real = C.Colab
    monkeypatch.setattr(C, "Colab", lambda **k: real(exe=exe, **k))
    monkeypatch.setattr(C, "STATE_FILE", tmp_path / "state.json")
    with pytest.raises(SystemExit):
        C.start(["w1"], parallel=1, hours=1, gpu="T4", keep=False, dry_run=False, allow_dev=True,
                say=lambda *a: None)
    calls = log.read_text().splitlines()
    assert calls[-1] == "stop -s fab"
    assert sum(c.startswith("exec") and "--timeout 900" in c for c in calls) == 3  # setup tried 3 times
    assert not any("launch" in c for c in calls) and not (tmp_path / "state.json").exists()
