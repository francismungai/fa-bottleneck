"""Datasets, fixed splits and preprocessing (SPEC section 3).

- 60,000 official training images -> 50,000 train + 10,000 validation, using one fixed
  permutation (numpy default_rng(12345)) saved to data/splits/<dataset>_split.npy.
- float32, /255, subtract the scalar mean and divide by the scalar (population) standard
  deviation of the 50,000 training pixels, flatten to 784.
- Every split is held as one tensor on the device.
- Probe set: the first 1,024 validation examples.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import paths

SPLIT_SEED = 12345
N_TRAIN = 50_000
N_PROBE = 1024
DATASETS = ("mnist", "fmnist")
DISPLAY_NAMES = {"mnist": "MNIST", "fmnist": "Fashion-MNIST"}


@dataclass
class DataBundle:
    name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    mean: float
    std: float

    @property
    def probe_x(self) -> torch.Tensor:
        return self.val_x[:N_PROBE]

    @property
    def probe_y(self) -> torch.Tensor:
        return self.val_y[:N_PROBE]

    @property
    def n_train(self) -> int:
        return self.train_x.shape[0]


def _tv_class(name: str):
    import torchvision

    if name == "mnist":
        return torchvision.datasets.MNIST
    if name == "fmnist":
        return torchvision.datasets.FashionMNIST
    raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")


def _raw(name: str, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    root = paths.data_dir()
    root.mkdir(parents=True, exist_ok=True)
    ds = _tv_class(name)(str(root), train=train, download=True)
    return ds.data.clone(), ds.targets.clone()


def ensure_downloaded(name: str) -> None:
    """Download the dataset and create its split file. Called once by the parent process
    before parallel workers start, so they never race on the download."""
    _raw(name, True)
    _raw(name, False)
    split_permutation(name)


def split_permutation(name: str) -> np.ndarray:
    path = paths.data_dir() / "splits" / f"{name}_split.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    perm = np.random.default_rng(SPLIT_SEED).permutation(60_000)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npy")
    os.close(fd)
    np.save(tmp, perm)
    os.replace(tmp, path)
    return perm


_CACHE: dict = {}


def load(
    name: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    train_subset: int | None = None,
) -> DataBundle:
    """Load one dataset, fully preprocessed and resident on ``device``.

    ``train_subset`` keeps only the first N training examples; it is used by fast tests only
    and never by a study run.
    """
    key = (name, str(device), dtype, train_subset)
    if key in _CACHE:
        return _CACHE[key]
    x_all, y_all = _raw(name, True)
    x_test, y_test = _raw(name, False)
    perm = torch.from_numpy(split_permutation(name)).long()
    tr_idx, va_idx = perm[:N_TRAIN], perm[N_TRAIN:]

    x_all = x_all.reshape(60_000, -1).to(torch.float64) / 255.0
    x_test = x_test.reshape(x_test.shape[0], -1).to(torch.float64) / 255.0
    train_x = x_all[tr_idx]
    mean = float(train_x.mean())
    std = float(train_x.std(unbiased=False))

    def prep(x: torch.Tensor) -> torch.Tensor:
        return ((x - mean) / std).to(dtype).to(device).contiguous()

    tx = train_x if train_subset is None else train_x[:train_subset]
    ty = y_all[tr_idx] if train_subset is None else y_all[tr_idx][:train_subset]
    bundle = DataBundle(
        name=name,
        train_x=prep(tx),
        train_y=ty.to(device),
        val_x=prep(x_all[va_idx]),
        val_y=y_all[va_idx].to(device),
        test_x=prep(x_test),
        test_y=y_test.to(device),
        mean=mean,
        std=std,
    )
    _CACHE[key] = bundle
    return bundle


def epoch_order(n: int, generator: torch.Generator) -> torch.Tensor:
    """One epoch's shuffled training indices, drawn on the CPU from the data-order stream so
    the order is identical on every device."""
    return torch.randperm(n, generator=generator)


def batches(order: torch.Tensor, batch_size: int):
    """Yield index batches; the last partial batch is kept (SPEC section 3)."""
    for i in range(0, order.shape[0], batch_size):
        yield order[i : i + batch_size]
