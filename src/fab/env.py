"""Environment, release and determinism helpers (SPEC section 11)."""
from __future__ import annotations

import datetime as dt
import os
import platform as _platform
import random
import socket
import subprocess
import sys
from pathlib import Path

from . import paths

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def setup_determinism() -> None:
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def pick_device(requested: str | None = None) -> str:
    import torch

    if requested:
        return requested
    if os.environ.get("FAB_DEVICE"):
        return os.environ["FAB_DEVICE"]
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_name(device: str) -> str:
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        return torch.cuda.get_device_name(idx)
    name = _platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"CPU: {name}" if name else "CPU"


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=paths.REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def git_commit() -> str:
    return _git("rev-parse", "HEAD")


def git_dirty() -> bool:
    return bool(_git("status", "--porcelain"))


def git_tags_at_head() -> list[str]:
    out = _git("tag", "--points-at", "HEAD")
    return [t for t in out.splitlines() if t]


def release_tag() -> str:
    """The tag every worker must run from, from assignments/RELEASE (first line)."""
    p = paths.ASSIGN_DIR / "RELEASE"
    return p.read_text().splitlines()[0].strip() if p.exists() else ""


class ReleaseError(RuntimeError):
    pass


def release_label(allow_dev: bool = False) -> str:
    """Check that HEAD is at the release tag with no local changes (SPEC section 11).

    With ``allow_dev`` (Phase 0 development only) the check is skipped and runs are labelled
    ``dev-<commit>[-dirty]``; ``collect`` rejects such runs (DECISION D-22).
    """
    tag = release_tag()
    commit = git_commit()
    dirty = git_dirty()
    at_tag = tag and tag in git_tags_at_head()
    if at_tag and not dirty:
        return tag
    if allow_dev or os.environ.get("FAB_ALLOW_DEV") == "1":
        return f"dev-{commit[:8]}" + ("-dirty" if dirty else "")
    problems = []
    if not tag:
        problems.append("assignments/RELEASE is missing")
    elif not at_tag:
        problems.append(f"HEAD ({commit[:8]}) is not at release tag {tag}; run `git checkout {tag}`")
    if dirty:
        problems.append("the repository has local changes; run `git status` and undo them")
    raise ReleaseError("Refusing to start: " + "; ".join(problems))


def package_versions() -> dict:
    out = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib", "yaml"):
        try:
            mod = __import__(name)
            out[name if name != "yaml" else "pyyaml"] = getattr(mod, "__version__", "?")
        except Exception:
            out[name] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
    except Exception:
        pass
    return out


def operator_name() -> str:
    if os.environ.get("FAB_OPERATOR"):
        return os.environ["FAB_OPERATOR"]
    p = paths.REPO_ROOT / ".fab_operator"
    return p.read_text().strip() if p.exists() else ""


def base_env(worker: str, release: str) -> dict:
    return {
        "worker": worker,
        "operator": operator_name(),
        "release": release,
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "platform": paths.platform(),
        "hostname": socket.gethostname(),
        "colab_cli_version": os.environ.get("FAB_COLAB_CLI_VERSION"),
    }
