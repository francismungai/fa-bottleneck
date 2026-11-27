"""Atomic file writes: write to a temporary name in the same folder, then rename (SPEC section 10)."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path


def _clean(obj):
    """Replace non-finite floats with None so the JSON is strict."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def dumps(obj) -> str:
    return json.dumps(_clean(obj), sort_keys=False)


def _tmp_for(path: Path, suffix: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=suffix or ".tmp")
    os.close(fd)
    return Path(tmp)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = _tmp_for(path)
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj, indent: int = 2) -> None:
    write_text(path, json.dumps(_clean(obj), indent=indent) + "\n")


def write_jsonl(path: Path, records) -> None:
    write_text(path, "".join(dumps(r) + "\n" for r in records))


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def torch_save(obj, path: Path) -> None:
    import torch

    path = Path(path)
    tmp = _tmp_for(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def copy_atomic(src: Path, dst: Path) -> None:
    dst = Path(dst)
    tmp = _tmp_for(dst)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def touch_atomic(path: Path) -> None:
    write_text(Path(path), "")


def append_text(path: Path, text: str) -> None:
    """Append-only logs (worker logs). Not atomic by design; entries are never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(text)
