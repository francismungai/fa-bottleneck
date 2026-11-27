"""Measurements M1-M9 (SPEC section 8). None of these change the weights.

Cosines are computed in float64 from the training-precision tensors.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import MLP, STREAM_READOUT
from .rules import compute_deltas, forward, output_error, update_directions

REF_FLOOR = 1e-7
SAT_THRESHOLD = 0.99


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    den = float(a.norm() * b.norm())
    if den == 0.0 or not math.isfinite(den):
        return float("nan")
    return float(a @ b) / den


def _rowwise_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.double()
    b = b.double()
    den = a.norm(dim=1) * b.norm(dim=1)
    num = (a * b).sum(dim=1)
    out = torch.where(den > 0, num / den.clamp_min(1e-300), torch.full_like(num, float("nan")))
    return out


def saturation(activation: str, h: torch.Tensor) -> float:
    """M5. tanh: fraction with |h| > 0.99. ReLU: fraction exactly zero (DECISION D-10)."""
    if activation == "relu":
        return float((h == 0).double().mean())
    return float((h.abs() > SAT_THRESHOLD).double().mean())


@torch.no_grad()
def probe(net: MLP, method: str, x: torch.Tensor, target: torch.Tensor) -> list[dict]:
    """M1-M6 for every hidden layer, on the fixed probe set.

    One forward pass; BP's deltas are the reference and the run's own rule uses its
    feedback matrices. For ablation 4a the unmasked signals are compared (DECISION D-09).
    """
    hs, as_, z = forward(net, x)
    _, e = output_error(net.arch.kind, z, target)
    L = net.L
    layers = list(range(1, L + 1))
    d_bp = compute_deltas("bp", net, hs, as_, e)
    gW_bp, _ = update_directions(d_bp, hs, layers)
    if method == "bp":
        d_rule, gW_rule = d_bp, gW_bp
    else:
        d_rule = compute_deltas(method, net, hs, as_, e)
        gW_rule, _ = update_directions(d_rule, hs, layers)

    # products W[L+1] @ W[L] @ ... @ W[l+1] for DFA's M4
    prod = {}
    if method == "dfa":
        P = net.Wl(L + 1)
        prod[L] = P
        for l in range(L - 1, 0, -1):
            P = P @ net.Wl(l + 1)
            prod[l] = P

    out = []
    for l in layers:
        ref_norm = float(gW_bp[l].double().norm())
        dc = _rowwise_cos(d_rule[l], d_bp[l])
        dc_valid = dc[~torch.isnan(dc)]
        if method == "fa":
            walign = _cos(net.Wl(l + 1), net.FB(l + 1))
        elif method == "dfa":
            walign = _cos(net.DB(l), prod[l])
        else:
            walign = None
        rule_norm = float(gW_rule[l].double().norm())
        out.append(
            {
                "layer": l,
                "grad_cos": _cos(gW_rule[l], gW_bp[l]),
                "delta_cos_mean": float(dc_valid.mean()) if dc_valid.numel() else float("nan"),
                "delta_cos_std": float(dc_valid.std(unbiased=False)) if dc_valid.numel() else float("nan"),
                "ref_norm": ref_norm,
                "ref_floor": bool(ref_norm < REF_FLOOR),
                "weight_align": walign,
                "saturation": saturation(net.arch.activation, hs[l]),
                "norm_ratio": rule_norm / ref_norm if ref_norm > 0 else float("nan"),
            }
        )
    return out


@torch.no_grad()
def participation_ratio(h: torch.Tensor) -> float:
    """M8: (sum of covariance eigenvalues)^2 / sum of their squares = tr(C)^2 / ||C||_F^2."""
    h = h.double()
    hc = h - h.mean(dim=0, keepdim=True)
    C = hc.T @ hc / max(h.shape[0] - 1, 1)
    tr = float(torch.trace(C))
    fro2 = float((C * C).sum())
    return tr * tr / fro2 if fro2 > 0 else float("nan")


@torch.no_grad()
def hidden_activations(net: MLP, x: torch.Tensor, chunk: int = 4096) -> list[torch.Tensor]:
    """Hidden activations h[1..L] for x, computed in chunks. Returned list is 1-based."""
    parts = [[] for _ in range(net.L + 1)]
    for i in range(0, x.shape[0], chunk):
        hs, _, _ = forward(net, x[i : i + chunk])
        for l in range(1, net.L + 1):
            parts[l].append(hs[l])
    return [None] + [torch.cat(parts[l]) for l in range(1, net.L + 1)]


def linear_readout(net: MLP, data, seed: int, lr=1e-3, batch=256, epochs=20) -> dict[int, float]:
    """M7: a softmax classifier per hidden layer on that layer's activations for the training
    split, Adam(lr) with the given batch size and epochs. Returns test accuracy per layer.

    All layers' classifiers are trained together with separate parameters, which is equivalent
    to training them one by one (each layer has its own loss term and Adam is per-element).
    Implementation: every hidden layer's activations are computed once and zero-padded to the
    widest layer, then one batched matmul gives each layer its own logits. Padded features are
    zero, so the matching weights get zero gradient and stay exactly zero. Weights start at zero
    and batches are shuffled with stream 5000 + seed (DECISION D-12).
    """
    dev = data.train_x.device
    dt = data.train_x.dtype
    L = net.L
    widths = [net.arch.sizes[l] for l in range(1, L + 1)]
    wmax = max(widths)

    def features(x):
        acts = hidden_activations(net, x)
        X = torch.zeros(L, x.shape[0], wmax, dtype=dt, device=dev)
        for l in range(1, L + 1):
            X[l - 1, :, : widths[l - 1]] = acts[l]
        return X

    with torch.no_grad():
        Xtr = features(data.train_x)
    W = torch.zeros(L, wmax, 10, dtype=dt, device=dev, requires_grad=True)
    b = torch.zeros(L, 1, 10, dtype=dt, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    g = torch.Generator().manual_seed(STREAM_READOUT + seed)
    n = data.n_train
    for _ in range(epochs):
        order = torch.randperm(n, generator=g).to(dev)
        for i in range(0, n, batch):
            idx = order[i : i + batch]
            y = data.train_y[idx]
            logits = torch.bmm(Xtr[:, idx, :], W) + b  # (L, B, 10)
            # Sum over layers of each layer's mean cross-entropy: the mean over all L*B rows times L.
            # Flattened to 2-D because the 3-D form (nll_loss2d) has no deterministic CUDA kernel.
            loss = F.cross_entropy(logits.reshape(-1, 10), y.repeat(L)) * L
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    del Xtr
    acc = {}
    with torch.no_grad():
        Xte = features(data.test_x)
        logits = torch.bmm(Xte, W) + b
        correct = (logits.argmax(2) == data.test_y[None, :]).sum(1)
        for l in range(1, L + 1):
            acc[l] = float(correct[l - 1]) / data.test_x.shape[0]
    return acc


@torch.no_grad()
def evaluate(net: MLP, x: torch.Tensor, target: torch.Tensor, chunk: int = 5000):
    """Mean loss (and accuracy for classifiers) over a full split."""
    kind = net.arch.kind
    tot_loss = 0.0
    correct = 0
    n = x.shape[0]
    for i in range(0, n, chunk):
        xb, tb = x[i : i + chunk], target[i : i + chunk]
        _, _, z = forward(net, xb)
        loss, _ = output_error(kind, z, tb)
        tot_loss += float(loss) * xb.shape[0]
        if kind == "classifier":
            correct += int((z.argmax(1) == tb).sum())
    return tot_loss / n, (correct / n if kind == "classifier" else None)


@torch.no_grad()
def save_reconstructions(net: MLP, data, path, n: int = 16) -> None:
    """M9 image grid: the first 16 test images (top row) and their reconstructions (bottom)."""
    from torchvision.utils import save_image

    x = data.test_x[:n]
    _, _, z = forward(net, x)
    imgs = torch.cat([x, z]).float().cpu() * data.std + data.mean
    imgs = imgs.clamp(0, 1).reshape(-1, 1, 28, 28)
    save_image(imgs, str(path), nrow=n, padding=2, pad_value=1.0)
