"""Architectures, initialisation and feedback matrices (SPEC section 4).

Indexing follows SPEC section 5: hidden layers are numbered 1..L from the input side and
the output layer is L+1. ``net.Wl(l)`` is the spec's ``W[l]`` with shape ``(n_l, n_{l-1})``.

Architecture names (also used in run IDs, DECISION D-07):
  bn-k<k>              784-256-256-k-256-10
  bn-k<k>-pos<p>       four hidden layers of 256, hidden layer p has k units (ablation 4d)
  bn-k256-mask<m>      BN-256 with only m units of hidden layer 3 trainable (ablation 4a)
  bn-k<k>-relu         ReLU hidden units, He-uniform hidden weights (ablation 4b)
  bn-k<k>-adam         Adam optimiser (ablation 4c); the network itself is BN-k
  d-<L>                784, L layers of 256, 10
  ae-k<k>              784-256-k-256-784
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
from torch import nn

N_IN = 784
N_CLASSES = 10
WIDTH = 256

# Independent random streams (SPEC section 6, plus DECISIONS D-11 and D-12).
STREAM_INIT = 0
STREAM_FEEDBACK = 1000
STREAM_DATA = 2000
STREAM_MASK = 3000
STREAM_READOUT = 5000


@dataclass(frozen=True)
class Arch:
    name: str
    sizes: tuple[int, ...]
    kind: str  # "classifier" or "autoencoder"
    activation: str = "tanh"
    optimizer: str = "sgd"
    mask_layer: int | None = None
    mask_m: int | None = None
    narrow_layer: int | None = None  # hidden layer index of the bottleneck, if any
    swept: str = ""  # name of the swept quantity: k, L, m or pos
    value: int = 0  # its value

    @property
    def L(self) -> int:
        return len(self.sizes) - 2

    @property
    def n_out(self) -> int:
        return self.sizes[-1]


def parse_arch(name: str) -> Arch:
    toks = name.split("-")
    base = toks[0]
    mods = toks[1:]
    activation, optimizer = "tanh", "sgd"
    mask_m = pos = None
    k = L = None
    rest = []
    for t in mods:
        if t == "relu":
            activation = "relu"
        elif t == "adam":
            optimizer = "adam"
        elif m := re.fullmatch(r"mask(\d+)", t):
            mask_m = int(m.group(1))
        elif m := re.fullmatch(r"pos(\d+)", t):
            pos = int(m.group(1))
        elif m := re.fullmatch(r"k(\d+)", t):
            k = int(m.group(1))
        elif re.fullmatch(r"\d+", t):
            L = int(t)
        else:
            rest.append(t)
    if rest:
        raise ValueError(f"cannot parse architecture {name!r}")

    if base == "bn":
        if k is None:
            raise ValueError(name)
        if pos is not None:
            hidden = [WIDTH] * 4
            hidden[pos - 1] = k
            narrow, swept, value = pos, "pos", pos
        else:
            hidden = [WIDTH, WIDTH, k, WIDTH]
            narrow, swept, value = 3, "k", k
        mask_layer = None
        if mask_m is not None:
            if k != WIDTH:
                raise ValueError("mask ablation is defined on BN-256 only")
            mask_layer, swept, value = 3, "m", mask_m
        return Arch(
            name, (N_IN, *hidden, N_CLASSES), "classifier", activation, optimizer,
            mask_layer, mask_m, narrow, swept, value,
        )
    if base == "d":
        if L is None:
            raise ValueError(name)
        return Arch(name, (N_IN, *([WIDTH] * L), N_CLASSES), "classifier", activation,
                    optimizer, None, None, None, "L", L)
    if base == "ae":
        if k is None:
            raise ValueError(name)
        return Arch(name, (N_IN, WIDTH, k, WIDTH, N_IN), "autoencoder", activation, optimizer,
                    None, None, 2, "k", k)
    raise ValueError(f"unknown architecture family in {name!r}")


def uniform(shape, bound: float, g: torch.Generator) -> torch.Tensor:
    """U(-bound, bound), drawn in float64 on the CPU so every dtype/device gets the same values."""
    return (torch.rand(shape, generator=g, dtype=torch.float64) * 2.0 - 1.0) * bound


def glorot_bound(fan_out: int, fan_in: int) -> float:
    return math.sqrt(6.0 / (fan_in + fan_out))


def he_bound(fan_in: int) -> float:
    return math.sqrt(6.0 / fan_in)


class MLP(nn.Module):
    """Plain fully connected network with fixed random feedback matrices.

    Forward weights come from stream ``seed`` (init), feedback from ``1000 + seed``, the 4a
    unit mask from ``3000 + seed``. Feedback matrices are buffers: never trained, never given
    gradients. Both FA (FB) and DFA (DB) matrices are drawn for every run, in a fixed order, so
    the draws do not depend on the method.
    """

    def __init__(self, arch: Arch, seed: int, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.arch = arch
        self.seed = seed
        sizes = arch.sizes
        L = arch.L
        self.L = L

        g = torch.Generator().manual_seed(STREAM_INIT + seed)
        Ws, bs = [], []
        for l in range(1, L + 2):
            n_l, n_prev = sizes[l], sizes[l - 1]
            if arch.activation == "relu" and l <= L:
                bound = he_bound(n_prev)
            else:
                bound = glorot_bound(n_l, n_prev)
            Ws.append(nn.Parameter(uniform((n_l, n_prev), bound, g).to(dtype)))
            bs.append(nn.Parameter(torch.zeros(n_l, dtype=dtype)))
        self.W = nn.ParameterList(Ws)
        self.b = nn.ParameterList(bs)

        gf = torch.Generator().manual_seed(STREAM_FEEDBACK + seed)
        # FB[l] for l = 2..L+1, same shape as W[l]
        for l in range(2, L + 2):
            n_l, n_prev = sizes[l], sizes[l - 1]
            self.register_buffer(f"FB{l}", uniform((n_l, n_prev), glorot_bound(n_l, n_prev), gf).to(dtype))
        # DB[l] for l = 1..L, shape (n_out, n_l)
        n_out = sizes[-1]
        for l in range(1, L + 1):
            n_l = sizes[l]
            self.register_buffer(f"DB{l}", uniform((n_out, n_l), glorot_bound(n_out, n_l), gf).to(dtype))

        if arch.mask_layer is not None:
            gm = torch.Generator().manual_seed(STREAM_MASK + seed)
            n = sizes[arch.mask_layer]
            idx = torch.randperm(n, generator=gm)[: arch.mask_m]
            mask = torch.zeros(n, dtype=torch.bool)
            mask[idx] = True
            self.register_buffer("unit_mask", mask)
        else:
            self.unit_mask = None
        self.to(device)

    # Spec-style accessors (1-based layer indices)
    def Wl(self, l: int) -> torch.Tensor:
        return self.W[l - 1]

    def bl(self, l: int) -> torch.Tensor:
        return self.b[l - 1]

    def FB(self, l: int) -> torch.Tensor:
        return getattr(self, f"FB{l}")

    def DB(self, l: int) -> torch.Tensor:
        return getattr(self, f"DB{l}")

    def set_FB(self, l: int, value: torch.Tensor) -> None:
        getattr(self, f"FB{l}").copy_(value)

    def set_DB(self, l: int, value: torch.Tensor) -> None:
        getattr(self, f"DB{l}").copy_(value)

    def hidden_params(self):
        return [p for l in range(1, self.L + 1) for p in (self.Wl(l), self.bl(l))]

    def output_params(self):
        return [self.Wl(self.L + 1), self.bl(self.L + 1)]

    def state_for_checkpoint(self) -> dict:
        d = {
            "arch": self.arch.name,
            "seed": self.seed,
            "W": [w.detach().cpu().clone() for w in self.W],
            "b": [b.detach().cpu().clone() for b in self.b],
            "FB": {l: self.FB(l).detach().cpu().clone() for l in range(2, self.L + 2)},
            "DB": {l: self.DB(l).detach().cpu().clone() for l in range(1, self.L + 1)},
        }
        if self.unit_mask is not None:
            d["unit_mask"] = self.unit_mask.detach().cpu().clone()
        return d
