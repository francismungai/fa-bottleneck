"""Locations of the repository, data, run folders and submit folders on each platform.

SPEC section 12, "Where files go on each platform". The run folder for a worker is
``<runs root>/<worker>/`` and each run lives in ``<runs root>/<worker>/<tier>/<run_id>/``
(RESEARCH_LOG DECISION D-03). ``FAB_RUNS_DIR`` overrides the runs root everywhere.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
ASSIGN_DIR = REPO_ROOT / "assignments"
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = REPO_ROOT / "report"
LOGS_DIR = REPO_ROOT / "logs"
CHECKPOINT_STORE = REPO_ROOT / "checkpoints"
SUBMISSIONS_DIR = REPO_ROOT / "submissions"

COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/fa-bottleneck-runs")
KAGGLE_WORKING = Path("/kaggle/working")


def platform() -> str:
    """Return 'colab', 'kaggle' or 'local'."""
    if os.environ.get("FAB_PLATFORM"):
        return os.environ["FAB_PLATFORM"]
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") or os.environ.get(
        "COLAB_GPU"
    ) is not None:
        return "colab"
    return "local"


def data_dir() -> Path:
    return Path(os.environ.get("FAB_DATA_DIR", REPO_ROOT / "data"))


def runs_root() -> Path:
    if os.environ.get("FAB_RUNS_DIR"):
        return Path(os.environ["FAB_RUNS_DIR"])
    p = platform()
    if p == "colab":
        return COLAB_DRIVE_ROOT
    if p == "kaggle":
        return KAGGLE_WORKING / "runs"
    return REPO_ROOT / "runs"


def worker_dir(worker: str, root: Path | None = None) -> Path:
    return (root or runs_root()) / worker


def worker_log(worker: str, root: Path | None = None) -> Path:
    """The worker's append-only log. Lives in the run folder so it persists on Drive and
    never dirties the git tree (DECISION D-04); ``collect`` copies it to logs/<worker>.md."""
    return worker_dir(worker, root) / "LOG.md"


def submit_dir(worker: str) -> Path:
    if os.environ.get("FAB_SUBMIT_DIR"):
        return Path(os.environ["FAB_SUBMIT_DIR"])
    p = platform()
    if p == "colab":
        return runs_root() / worker / "submit"
    if p == "kaggle":
        return KAGGLE_WORKING / "submit"
    return REPO_ROOT / "submit"


def scratch_dir() -> Path | None:
    """Local scratch area where a run is written before it is moved into the run folder.

    On Colab the run folder is on Google Drive, so runs are written to local disk first and
    copied when finished (DECISION D-14). Elsewhere runs write straight into the run folder.
    """
    if os.environ.get("FAB_SCRATCH"):
        return Path(os.environ["FAB_SCRATCH"])
    if platform() == "colab":
        return Path("/content/fab_scratch")
    return None
