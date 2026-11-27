"""Phase 0 only: time the standard runs on a Colab GPU at --parallel 1, 2, 3 and run the Colab CLI
checks 2-4 (SPEC section 12) in the same session.

    python -m fab.colab_timing --gpu T4 --out DIR [--detach-minutes 6] [--parallel 1 2 3]

Steps: allocate a runtime named `fab-timing`; mount Drive and write a file there (check 2); upload a git
bundle of HEAD and install; launch the timing as a background process and return (check 3); make no
contact for --detach-minutes, then confirm the runs advanced meanwhile (check 4); poll until done;
download the timing JSON files; release the runtime. Results go to DIR/<gpu>/.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from . import env as envmod
from .colab import REMOTE_SETUP, Colab, _bundle, _py

SESSION = "fab-timing"
REPO = "/content/fa-bottleneck"
OUT = "/content/fab_timing"
LOG = "/content/fab_timing/timing.log"
PID = "/content/fab_timing/pid"

LAUNCH = """
import os, subprocess, sys
os.makedirs(OUT, exist_ok=True)
script = " && ".join(f"{sys.executable} -m fab.timing run --out {OUT} --parallel {p}" for p in PARALLEL)
script += f" && echo ALL_TIMING_DONE"
env = dict(os.environ, FAB_PLATFORM="colab", FAB_SCRATCH="/content/fab_scratch", PYTHONUNBUFFERED="1")
p = subprocess.Popen(["bash", "-c", script], cwd=REPO, env=env, stdout=open(LOG, "a"),
                     stderr=subprocess.STDOUT, start_new_session=True)
open(PID, "w").write(str(p.pid))
print("LAUNCHED", p.pid)
"""

POLL = """
import os, glob
alive = False
try:
    pid = int(open(PID).read()); os.kill(pid, 0)
    alive = "zombie" not in open(f"/proc/{pid}/status").read().lower()
except Exception:
    pass
lines = open(LOG).read().splitlines() if os.path.exists(LOG) else []
done_runs = len([l for l in lines if ": ok " in l or ": diverged " in l or ": failed " in l])
print("ALIVE", alive, "RUNS_DONE", done_runs, "FILES", sorted(os.path.basename(f) for f in glob.glob(OUT + "/timing_p*.json")))
print("\\n".join(lines[-4:]))
"""

DRIVE_CHECK = """
import os, time
p = "/content/drive/MyDrive/fa-bottleneck-runs/phase0_drive_check.txt"
os.makedirs(os.path.dirname(p), exist_ok=True)
open(p, "w").write("written " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print("DRIVE_WRITE_OK", open(p).read())
"""

GPU_INFO = """
import subprocess, torch
print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout)
"""


def _poll(colab, retries=5):
    r = colab.exec_py(SESSION, _py(POLL, PID=PID, LOG=LOG, OUT=OUT), "poll", timeout_s=120, check=False, retries=retries)
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"ALIVE (\w+) RUNS_DONE (\d+)", out)
    return (m.group(1) == "True", int(m.group(2))) if m else (None, None), out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--detach-minutes", type=float, default=6.0)
    ap.add_argument("--skip-drive", action="store_true")
    a = ap.parse_args(argv)
    say = lambda m: print(f"[{envmod.utc_now()}] {m}", flush=True)  # noqa: E731
    colab = Colab(say=say)
    out = Path(a.out) / a.gpu
    out.mkdir(parents=True, exist_ok=True)
    report = {"gpu": a.gpu, "checks": {}}

    say(colab("usage").stdout.strip())
    t0 = time.time()
    colab("new", "-s", SESSION, "--gpu", a.gpu)
    report["allocate_seconds"] = time.time() - t0
    try:
        say(colab.exec_py(SESSION, GPU_INFO, "gpu info", timeout_s=120).stdout.strip())
        if not a.skip_drive:
            t1 = time.time()
            r = colab("drivemount", "-s", SESSION, check=False, timeout=600)
            say(f"drivemount rc={r.returncode}: {(r.stdout + r.stderr).strip()[-500:]}")
            w = colab.exec_py(SESSION, DRIVE_CHECK, "write a file to Drive", timeout_s=120, check=False)
            ok = "DRIVE_WRITE_OK" in (w.stdout or "")
            report["checks"]["2_drive_mount"] = {"ok": ok, "seconds": time.time() - t1,
                                                 "output": (r.stdout + r.stderr).strip()[-300:]}
            say(f"check 2 (Drive mounted and writable): {ok}")
        bundle = _bundle("main", False, say)
        colab("upload", "-s", SESSION, str(bundle), "/content/fa-bottleneck.bundle")
        say(colab.exec_py(SESSION, _py(REMOTE_SETUP, REPO=REPO, BUNDLE="/content/fa-bottleneck.bundle", REF="main",
                                       OPERATOR=envmod.operator_name() or "lead"), "setup", timeout_s=0).stdout[-800:])
        # check 3: background run continues after the launching command returns
        r = colab.exec_py(SESSION, _py(LAUNCH, OUT=OUT, LOG=LOG, PID=PID, REPO=REPO, PARALLEL=a.parallel),
                          "launch timing in background", timeout_s=120)
        say(r.stdout.strip())
        time.sleep(60)
        (alive, n0), txt = _poll(colab)
        report["checks"]["3_background"] = {"ok": bool(alive), "detail": txt[-300:]}
        say(f"check 3 (background process alive after launch returned): {alive}\n{txt}")
        # check 4: no contact at all for detach-minutes
        say(f"no contact with the runtime for {a.detach_minutes} minutes (check 4)...")
        time.sleep(a.detach_minutes * 60)
        (alive2, n1), txt = _poll(colab, retries=10)
        ok4 = bool(alive2 is not None and (n1 > n0 or (alive2 is False and "ALL_TIMING_DONE" in txt)))
        report["checks"]["4_no_contact"] = {"ok": ok4, "minutes": a.detach_minutes, "runs_before": n0,
                                            "runs_after": n1, "alive": alive2}
        say(f"check 4 (runs advanced during {a.detach_minutes} min without contact): {ok4} ({n0} -> {n1})\n{txt}")
        # finish
        while True:
            (alive, n), txt = _poll(colab, retries=10)
            say(f"runs done {n}; alive {alive}")
            if alive is False:
                break
            time.sleep(120)
        for p in a.parallel:
            colab("download", "-s", SESSION, f"{OUT}/timing_p{p}.json", str(out / f"timing_p{p}.json"), check=False)
        colab("download", "-s", SESSION, LOG, str(out / "timing.log"), check=False)
    finally:
        colab("stop", "-s", SESSION, check=False)
        say(colab("usage", check=False).stdout.strip())
    report["total_minutes"] = (time.time() - t0) / 60
    (out / "colab_checks.json").write_text(json.dumps(report, indent=2))
    say(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
