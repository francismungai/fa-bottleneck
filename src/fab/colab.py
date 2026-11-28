"""`fab colab`: run a worker's assignment on Colab Pro from WSL through Google's Colab CLI
(SPEC section 12). Written against `colab --help` of google-colab-cli 0.8.0.

Remote steps go through `colab exec` (Python sent to the runtime's kernel over stdin), so no
SSH key is needed. The code reaches the runtime as a `git bundle` of the release tag, uploaded
with `colab upload` and cloned there, so the repository need not be public and no GitHub
token is needed on Colab (DECISION D-20).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import env as envmod
from . import fileio, paths

SESSION = "fab"
PULL_SESSION = "fab-pull"
REMOTE_REPO = "/content/fa-bottleneck"
REMOTE_BUNDLE = "/content/fa-bottleneck.bundle"
REMOTE_RUNS = str(paths.COLAB_DRIVE_ROOT)
REMOTE_PID = "/content/fab_run.pid"
POLL_SECONDS = 600
# The Colab CLI client can hang without reaching the runtime (RESEARCH_LOG 2026-11-28 FAILURE), so every
# command gets a local time limit (seconds) and only steps that are safe to repeat are retried.
LOCAL_TIMEOUT = {"new": 900, "upload": 1800, "download": 1800, "stop": 300, "sessions": 120, "usage": 120,
                 "status": 120, "version": 60}
DEFAULT_LOCAL_TIMEOUT = 600
EXEC_SLACK = 180          # local limit for `colab exec` = its remote --timeout + this
EXEC_UNLIMITED = 2400     # local limit for `colab exec` with no remote timeout
STATE_FILE = paths.REPO_ROOT / ".fab_colab_session.json"


def compute_config() -> dict:
    p = paths.CONFIG_DIR / "compute.json"
    return fileio.read_json(p) if p.exists() else {}


class Colab:
    """Thin wrapper around the `colab` executable. In dry-run mode every command is printed
    in order and nothing is executed (SPEC section 9, test 14)."""

    def __init__(self, dry_run: bool = False, say=print, exe: str = "colab"):
        self.dry_run = dry_run
        self.say = say
        self.exe = exe
        self.commands: list[str] = []

    def __call__(self, *args: str, stdin: str | None = None, check: bool = True, timeout: float | None = None,
                 label: str = "", retries: int = 0) -> subprocess.CompletedProcess:
        cmd = [self.exe, *args]
        if timeout is None:
            timeout = LOCAL_TIMEOUT.get(args[0] if args else "", DEFAULT_LOCAL_TIMEOUT)
        shown = " ".join(shlex.quote(c) for c in cmd)
        if stdin is not None:
            shown += f"   <<< python: {label or 'remote code'}"
        self.commands.append(shown)
        if self.dry_run:
            self.say(f"$ {shown}")
            if stdin is not None:
                for line in stdin.strip().splitlines():
                    self.say(f"    | {line}")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        attempt = 0
        while True:
            try:
                r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                so = exc.stdout or ""
                if isinstance(so, bytes):
                    so = so.decode(errors="replace")
                r = subprocess.CompletedProcess(cmd, 124, stdout=so,
                                                stderr=f"no answer from the Colab CLI after {timeout:.0f} s")
            if r.returncode == 0 or attempt >= retries:
                break
            attempt += 1
            self.say(f"  colab command failed (attempt {attempt}/{retries}), retrying in 30 s: {r.stderr.strip()[-200:]}")
            time.sleep(30)
        if check and r.returncode != 0:
            raise SystemExit(f"`{shown}` failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        return r

    def mount_drive(self, session: str) -> None:
        """Mount Google Drive on the runtime. Every new runtime asks once for approval in the browser
        (Phase 0 check 2; DEVIATION in RESEARCH_LOG 2026-11-28), so this command runs in the user's own
        terminal, not captured: they see the link, approve it and press Enter."""
        cmd = [self.exe, "drivemount", "-s", session]
        self.commands.append(" ".join(shlex.quote(c) for c in cmd))
        if self.dry_run:
            self.say(f"$ {self.commands[-1]}   (interactive: approve Drive access in the browser)")
            self.exec_py(session, _ensure_mount_code(), "confirm Drive is mounted", timeout_s=120, retries=2)
            return
        self.say("\nGoogle Drive needs your approval for this runtime. If a link appears below, open it in your\n"
                 "browser (copy it if it does not open by itself), approve access, then come back and press Enter.\n")
        subprocess.run(cmd)  # its exit code is 0 even when the mount fails, so check the mount itself
        r = self.exec_py(session, _ensure_mount_code(), "confirm Drive is mounted", timeout_s=120, check=False,
                         retries=2)
        if "DRIVE_OK True" not in (r.stdout or ""):
            raise SystemExit(f"Google Drive is not mounted on runtime {session!r} (was access approved?). "
                             "Start again and approve the link.")

    def exec_py(self, session: str, code: str, label: str, timeout_s: float = 0, check=True, retries=0, env=None,
                local_timeout: float | None = None):
        """Run Python on the runtime. `timeout_s` is the runtime's limit (0 = none); the local limit
        defaults to that plus EXEC_SLACK, or EXEC_UNLIMITED when there is no remote limit."""
        args = ["exec", "-s", session, "--timeout", str(timeout_s)]
        for k, v in (env or {}).items():
            args += ["--env", f"{k}={v}"]
        if local_timeout is None:
            local_timeout = timeout_s + EXEC_SLACK if timeout_s else EXEC_UNLIMITED
        return self(*args, stdin=code, label=label, check=check, retries=retries, timeout=local_timeout)


# ---------------------------------------------------------------- remote code snippets
def _py(lines: str, **params) -> str:
    head = "".join(f"{k} = {json.dumps(v)}\n" for k, v in params.items())
    return head + lines.strip() + "\n"


REMOTE_SETUP = """
import os, subprocess, sys
def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-4000:], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"remote command failed: {cmd}")
if os.path.exists(REPO):
    sh(f"rm -rf {REPO}")
sh(f"git clone --quiet {BUNDLE} {REPO}")
sh(f"git checkout --quiet {REF}", cwd=REPO)
sh("pip install --quiet -e .", cwd=REPO)
open(os.path.join(REPO, ".fab_operator"), "w").write(OPERATOR + "\\n")
sh("python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\"no GPU\\")'")
print("SETUP_OK")
"""

REMOTE_CHECK = """
import subprocess, sys
env = dict(__import__("os").environ, FAB_PLATFORM="colab", FAB_RUNS_DIR=RUNS, FAB_COLAB_CLI_VERSION=CLI)
r = subprocess.run([sys.executable, "-m", "fab", "check", "--worker", WORKER] + EXTRA, cwd=REPO, env=env)
print("CHECK_EXIT", r.returncode)
if r.returncode != 0:
    raise SystemExit("fab check failed on the runtime; see the output above")
"""

REMOTE_LAUNCH = """
import os, subprocess, sys
os.makedirs(RUNS, exist_ok=True)
env = dict(os.environ, FAB_PLATFORM="colab", FAB_RUNS_DIR=RUNS, FAB_COLAB_CLI_VERSION=CLI, PYTHONUNBUFFERED="1")
log = open(LOG, "a")
p = subprocess.Popen([sys.executable, "-m", "fab", "run"] + ARGS, cwd=REPO, env=env,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
open(PID, "w").write(str(p.pid))
print("LAUNCHED pid", p.pid, "log", LOG)
"""

REMOTE_POLL = """
import os, subprocess, sys
alive = False
if os.path.exists(PID):
    pid = int(open(PID).read())
    try:
        os.kill(pid, 0)
        alive = os.path.exists(f"/proc/{pid}") and "zombie" not in open(f"/proc/{pid}/status").read().lower()
    except OSError:
        alive = False
print("RUN_ALIVE", alive)
if os.path.exists(LOG):
    print("".join(open(LOG).readlines()[-8:]))
env = dict(os.environ, FAB_PLATFORM="colab", FAB_RUNS_DIR=RUNS)
r = subprocess.run([sys.executable, "-m", "fab", "status", "--worker", WORKER], cwd=REPO, env=env,
                   capture_output=True, text=True)
print(r.stdout[-3000:])
"""

REMOTE_STOP_RUN = """
import os, signal
if os.path.exists(PID):
    pid = int(open(PID).read())
    try:
        os.killpg(pid, signal.SIGINT)
        print("sent SIGINT to", pid)
    except OSError as e:
        print("no running fab run:", e)
"""

REMOTE_PACKAGE = """
import os, subprocess, sys
env = dict(os.environ, FAB_PLATFORM="colab", FAB_RUNS_DIR=RUNS)
for w in WORKERS:
    subprocess.run([sys.executable, "-m", "fab", "package", "--worker", w], cwd=REPO, env=env)
"""

REMOTE_LIST_ZIPS = """
import glob, os, json
out = {}
for w in WORKERS:
    sub = os.path.join(RUNS, w, "submit")
    zips = sorted(glob.glob(os.path.join(sub, f"{w}_*.zip")))
    res = [z for z in zips if "_results_" in z]
    ck = [z for z in zips if "_ckpts_" in z]
    out[w] = (res[-1:] if res else []) + ck
print("ZIPS_JSON " + json.dumps(out))
"""


# ---------------------------------------------------------------- helpers
def _ensure_mount_code() -> str:
    return "import os\nprint('DRIVE_OK', os.path.isdir('/content/drive/MyDrive'))\n"


def parse_balance(text: str) -> float | None:
    """Best-effort parse of `colab usage` output for the compute-unit balance."""
    for line in text.splitlines():
        if re.search(r"balance|remaining|available", line, re.I):
            m = re.findall(r"(\d+(?:\.\d+)?)", line)
            if m:
                return float(m[0])
    return None


def session_exists(colab: Colab, name: str) -> bool:
    r = colab("sessions", check=False)
    return bool(re.search(rf"(^|\s|\b){re.escape(name)}(\s|$|\b)", r.stdout or "", re.M))


def _cli_version() -> str:
    try:
        r = subprocess.run(["colab", "version"], capture_output=True, text=True, timeout=30)
        m = re.search(r"(\d+\.\d+\.\d+)", r.stdout + r.stderr)
        return m.group(1) if m else "unknown"
    except Exception:
        return "unknown"


def _bundle(ref: str, dry_run: bool, say) -> Path:
    path = Path(tempfile.gettempdir()) / "fa-bottleneck.bundle"
    cmd = ["git", "bundle", "create", str(path), ref]
    if dry_run:
        say(f"# local: {' '.join(cmd)}")
        return path
    subprocess.run(cmd, cwd=paths.REPO_ROOT, check=True, capture_output=True)
    return path


def _release_to_run(allow_dev: bool, dry_run: bool) -> str:
    """The release the runtime will run. The runtime gets a bundle of the release tag itself, not this working
    copy, so unlike `fab run` this does not need HEAD at the tag (DECISION D-33): it only needs the tag named in
    assignments/RELEASE to exist here. The runtime's own `fab check` and `fab run` still check HEAD there."""
    if dry_run:
        return envmod.release_tag() or "v1.0.2"
    if allow_dev:
        return envmod.release_label(allow_dev=True)
    tag = envmod.release_tag()
    if not tag:
        raise SystemExit("assignments/RELEASE is missing")
    if not envmod._git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"):
        raise SystemExit(f"release tag {tag} is not in this clone; run `git pull --tags` and try again")
    return tag


def _save_state(d: dict) -> None:
    fileio.write_json(STATE_FILE, d)


def _load_state() -> dict:
    return fileio.read_json(STATE_FILE) if STATE_FILE.exists() else {}


# ---------------------------------------------------------------- commands
def start(workers: list[str], parallel: int, hours: float, gpu: str, keep: bool, dry_run: bool,
          allow_dev: bool, skip_check: bool = False, poll_seconds: int = POLL_SECONDS, say=print) -> None:
    colab = Colab(dry_run=dry_run, say=say)
    worker_arg = ",".join(workers) if len(workers) < 3 else "all"
    release = _release_to_run(allow_dev, dry_run)
    ref = release if not release.startswith("dev-") else (envmod._git("rev-parse", "--abbrev-ref", "HEAD") or "HEAD")
    operator = envmod.operator_name() or "unknown"
    cli = "dry-run" if dry_run else _cli_version()
    comp = compute_config()

    # 1. compute-unit balance
    r = colab("usage", check=False)
    if not dry_run:
        bal = parse_balance(r.stdout + r.stderr)
        rate = comp.get("cu_per_hour", {}).get(gpu.upper())
        need = hours * rate if rate else None
        say(f"compute units: balance {bal}, need about {need} for {hours} h on {gpu}")
        if bal is None or need is None:
            raise SystemExit("could not read the compute-unit balance or rate; see `colab usage` "
                             "and configs/compute.json")
        if bal < need:
            raise SystemExit(f"balance {bal} is below the {need:.1f} units needed for {hours} h on {gpu}; "
                             "lower --hours or buy units")
        spr = comp.get("seconds_per_run", {}).get(f"{gpu.upper()}_p{parallel}")
        if spr:
            say(f"expected throughput: about {3600 / spr:.0f} runs/hour (Phase 0 timing)")

    # 2. allocate, refusing if a `fab` runtime exists
    if session_exists(colab, SESSION) and not dry_run:
        raise SystemExit(f"a Colab runtime named {SESSION!r} already exists; a slot must never run twice. "
                         "Use `fab colab status` or `fab colab stop`.")
    _new_runtime(colab, SESSION, ["--gpu", gpu], dry_run, say)
    extra = ["--allow-dev"] if release.startswith("dev-") else []
    try:
        # 3. Drive
        colab.mount_drive(SESSION)
        # 4. code at the release tag, check, then launch in the background
        bundle = _bundle(ref, dry_run, say)
        colab("upload", "-s", SESSION, str(bundle), REMOTE_BUNDLE, retries=2)
        # setup and check are safe to repeat (setup re-clones from scratch), so a hung client is retried
        colab.exec_py(SESSION, _py(REMOTE_SETUP, REPO=REMOTE_REPO, BUNDLE=REMOTE_BUNDLE, REF=ref, OPERATOR=operator),
                      "clone the release, pip install -e .", timeout_s=900, retries=2)
        if not skip_check:
            colab.exec_py(SESSION, _py(REMOTE_CHECK, REPO=REMOTE_REPO, RUNS=REMOTE_RUNS, CLI=cli, WORKER=worker_arg,
                                       EXTRA=extra), "fab check", timeout_s=1800, retries=1)
    except (SystemExit, Exception, KeyboardInterrupt):
        say("start did not complete; releasing the runtime so it stops using compute units")
        _release(colab, SESSION, dry_run, say)
        raise
    log = f"{REMOTE_RUNS}/colab_{envmod.utc_stamp()}.log"
    args = ["--worker", worker_arg, "--parallel", str(parallel), "--hours", str(hours)] + extra
    if not dry_run:  # saved first, so `fab colab status` and `watch` work even if the launch is not confirmed
        _save_state({"session": SESSION, "workers": workers, "worker_arg": worker_arg, "log": log, "gpu": gpu,
                     "started": envmod.utc_now(), "parallel": parallel, "hours": hours, "keep": keep})
    launch(colab, _py(REMOTE_LAUNCH, REPO=REMOTE_REPO, RUNS=REMOTE_RUNS, CLI=cli, LOG=log, PID=REMOTE_PID,
                      ARGS=args), dry_run)
    # 5. poll
    watch(colab, worker_arg, workers, log, keep, poll_seconds=poll_seconds, dry_run=dry_run, say=say)


def _new_runtime(colab: Colab, session: str, extra: list[str], dry_run: bool, say) -> None:
    """Allocate a runtime. Not retried (a retry could allocate a second one); if the CLI fails or does not
    answer, a runtime may exist anyway, so it is released before stopping."""
    r = colab("new", "-s", session, *extra, check=False)
    if not dry_run and r.returncode != 0:
        say(f"`colab new` failed or did not answer: {(r.stderr or r.stdout).strip()[-300:]}")
        _release(colab, session, dry_run, say)
        raise SystemExit("could not allocate a Colab runtime; try again later")


def launch(colab: Colab, code: str, dry_run: bool = False) -> None:
    """Start `fab run` in the background on the runtime. Never retried: a retry after a launch that did
    happen would run the slot twice."""
    r = colab.exec_py(SESSION, code, "launch fab run in the background", timeout_s=120, check=False)
    if not dry_run and "LAUNCHED" not in (r.stdout or ""):
        raise SystemExit(
            "could not confirm that `fab run` started on the runtime (the Colab CLI did not answer).\n"
            "Do not start again yet. Run `python -m fab colab status`: if it shows the run alive, reattach with\n"
            "`python -m fab colab watch`; if not, run `python -m fab colab stop` and then start again.")


def watch(colab: Colab, worker_arg: str, workers: list[str], log: str, keep: bool, poll_seconds: int = POLL_SECONDS,
          dry_run: bool = False, say=print) -> None:
    poll = _py(REMOTE_POLL, PID=REMOTE_PID, LOG=log, REPO=REMOTE_REPO, RUNS=REMOTE_RUNS, WORKER=worker_arg)
    if dry_run:
        colab.exec_py(SESSION, poll, f"poll progress (repeated every {poll_seconds // 60} minutes)", timeout_s=300)
        _finish(colab, workers, keep, dry_run, say)
        return
    say(f"watching runtime {SESSION!r}; Ctrl+C detaches without stopping it "
        f"(reattach: python -m fab colab watch)")
    try:
        while True:
            r = colab.exec_py(SESSION, poll, "poll", timeout_s=300, check=False, retries=5)
            out = (r.stdout or "") + (r.stderr or "")
            say(f"--- {envmod.utc_now()}\n{out.strip()}")
            if "RUN_ALIVE False" in out:
                say("fab run has finished on the runtime")
                _finish(colab, workers, keep, dry_run, say)
                return
            if r.returncode != 0:
                say("poll failed (network?); retrying next cycle")
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        say("\ndetached; the runtime keeps running. Check with `python -m fab colab status`.")


def _finish(colab: Colab, workers, keep, dry_run, say):
    # fab run packages at its end; package again so the newest log is included
    colab.exec_py(SESSION, _py(REMOTE_PACKAGE, REPO=REMOTE_REPO, RUNS=REMOTE_RUNS, WORKERS=workers),
                  "fab package", timeout_s=1200, check=False, retries=1)
    # download now, on this runtime, so getting the results needs no second runtime and Drive approval
    _download_zips(colab, SESSION, workers, dry_run, say)
    if keep:
        say("--keep given: the runtime is left running; release it with `python -m fab colab stop`")
        return
    _release(colab, SESSION, dry_run, say)
    if not dry_run:
        STATE_FILE.unlink(missing_ok=True)
    say("Next (lead): python -m fab collect submissions/")


def _release(colab: Colab, session: str, dry_run: bool, say) -> None:
    r = colab("stop", "-s", session, check=False, retries=2)
    if dry_run or r.returncode == 0:
        say(f"runtime {session!r} released")
    else:
        say(f"WARNING: could not confirm that runtime {session!r} was released, and it may still be using compute "
            f"units. Run `colab sessions`, and `colab stop -s {session}` if it is listed.")


def status(say=print) -> None:
    colab = Colab(say=say)
    st = _load_state()
    r = colab("status", "-s", SESSION, check=False)
    say((r.stdout or r.stderr).strip())
    if r.returncode != 0:
        say(f"no runtime named {SESSION!r} is running")
        return
    if st:
        r = colab.exec_py(SESSION, _py(REMOTE_POLL, PID=REMOTE_PID, LOG=st["log"], REPO=REMOTE_REPO,
                                       RUNS=REMOTE_RUNS, WORKER=st["worker_arg"]), "status", timeout_s=300,
                          check=False, retries=1)
        say((r.stdout or "").strip())


def watch_cmd(say=print) -> None:
    st = _load_state()
    if not st:
        raise SystemExit("no fab colab session recorded on this machine")
    watch(Colab(say=say), st["worker_arg"], st["workers"], st["log"], st.get("keep", False), say=say)


def pull(workers: list[str], dry_run: bool = False, say=print) -> list[Path]:
    """Download the newest zips from the Drive submit folders into submissions/<slot>/."""
    colab = Colab(dry_run=dry_run, say=say)
    use = SESSION
    created = False
    if dry_run or not session_exists(colab, SESSION):
        use = PULL_SESSION
        _new_runtime(colab, use, [], dry_run, say)
        created = True
    got = []
    try:
        if created:
            colab.mount_drive(use)
        got = _download_zips(colab, use, workers, dry_run, say)
    finally:
        if created:
            _release(colab, use, dry_run, say)
    say("Next (lead): python -m fab collect submissions/")
    return got


def _download_zips(colab: Colab, session: str, workers: list[str], dry_run: bool, say) -> list[Path]:
    """Download the newest results zip and every checkpoint zip of each slot from the runtime's Drive submit
    folders into submissions/<slot>/, skipping files already here."""
    r = colab.exec_py(session, _py(REMOTE_LIST_ZIPS, RUNS=REMOTE_RUNS, WORKERS=workers), "list newest zips",
                      timeout_s=300, check=False, retries=2)
    m = re.search(r"ZIPS_JSON (.*)", r.stdout or "")
    if not m and not dry_run:
        say("WARNING: could not list the zips on the runtime; they are still on Drive. Get them later with "
            "`python -m fab colab pull`.")
        return []
    listing = json.loads(m.group(1)) if m else {w: [f"{REMOTE_RUNS}/{w}/submit/<newest>.zip"] for w in workers}
    got = []
    for w, files in listing.items():
        dest = paths.SUBMISSIONS_DIR / w
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            local = dest / Path(f).name
            if local.exists():
                continue
            part = local.with_name(local.name + ".part")  # renamed only when complete, so a cut-off
            r = colab("download", "-s", session, f, str(part), check=False, retries=2)  # download is redone
            if dry_run or (r.returncode == 0 and part.exists()):
                if not dry_run:
                    os.replace(part, local)
                got.append(local)
            else:
                say(f"WARNING: could not download {f}; it is still on Drive (`python -m fab colab pull` later)")
    say(f"downloaded {len(got)} zip(s) into submissions/")
    return got


def stop(dry_run: bool = False, say=print) -> None:
    colab = Colab(dry_run=dry_run, say=say)
    st = _load_state()
    workers = st.get("workers", ["w1", "w2", "w3"])
    colab.exec_py(SESSION, _py(REMOTE_STOP_RUN, PID=REMOTE_PID), "stop the background fab run", timeout_s=120,
                  check=False, retries=1)
    if not dry_run:
        time.sleep(20)
    colab.exec_py(SESSION, _py(REMOTE_PACKAGE, REPO=REMOTE_REPO, RUNS=REMOTE_RUNS, WORKERS=workers), "fab package",
                  timeout_s=1200, check=False, retries=1)
    _download_zips(colab, SESSION, workers, dry_run, say)
    _release(colab, SESSION, dry_run, say)
    if not dry_run:
        STATE_FILE.unlink(missing_ok=True)
