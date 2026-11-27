"""BP, FA, DFA and Frozen update directions, written by hand (SPEC section 5).

All functions run under ``torch.no_grad()``. ``apply_rule`` writes gW and gb into each
parameter's ``.grad``; the caller then steps the shared optimizer.

Lists use the spec's 1-based layer indices: index 0 of ``hs`` is the input, ``as_[0]`` and
``deltas[0]`` are unused (None).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import MLP

METHODS = ("bp", "fa", "dfa", "frozen")


def act(name: str, a: torch.Tensor) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(a)
    if name == "relu":
        return torch.relu(a)
    raise ValueError(name)


def act_deriv(name: str, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """f'(a[l]). For tanh this is (1 - h**2), exactly as in SPEC section 5."""
    if name == "tanh":
        return 1.0 - h * h
    if name == "relu":
        return (a > 0).to(h.dtype)
    raise ValueError(name)


def forward(net: MLP, x: torch.Tensor):
    """Returns (hs, as_, z) with hs[0] = x, hs[l] = f(a[l]) for l = 1..L."""
    hs = [x]
    as_ = [None]
    actname = net.arch.activation
    for l in range(1, net.L + 1):
        a = hs[l - 1] @ net.Wl(l).T + net.bl(l)
        as_.append(a)
        hs.append(act(actname, a))
    z = hs[net.L] @ net.Wl(net.L + 1).T + net.bl(net.L + 1)
    return hs, as_, z


def output_error(kind: str, z: torch.Tensor, target: torch.Tensor):
    """Returns (loss, e). Classification: mean cross-entropy, e = (softmax(z) - onehot)/B.
    Autoencoder: mean squared error over all B*n_out entries, e = 2(z - x)/(B*n_out)."""
    B = z.shape[0]
    if kind == "classifier":
        loss = F.cross_entropy(z, target)
        e = torch.softmax(z, dim=1)
        e[torch.arange(B, device=z.device), target] -= 1.0
        e = e / B
        return loss, e
    if kind == "autoencoder":
        diff = z - target
        n_out = z.shape[1]
        loss = (diff * diff).mean()
        e = 2.0 * diff / (B * n_out)
        return loss, e
    raise ValueError(kind)


def compute_deltas(method: str, net: MLP, hs, as_, e: torch.Tensor):
    """Error signal delta[l] for every layer under the given rule.

    BP : delta[l] = (delta[l+1] @ W[l+1])  * f'(a[l])
    FA : delta[l] = (delta[l+1] @ FB[l+1]) * f'(a[l])   (its own delta from above)
    DFA: delta[l] = (e @ DB[l])            * f'(a[l])
    Frozen: only the output layer's delta is needed.
    """
    L = net.L
    actname = net.arch.activation
    d = [None] * (L + 2)
    d[L + 1] = e
    if method == "frozen":
        return d
    for l in range(L, 0, -1):
        if method == "bp":
            back = d[l + 1] @ net.Wl(l + 1)
        elif method == "fa":
            back = d[l + 1] @ net.FB(l + 1)
        elif method == "dfa":
            back = e @ net.DB(l)
        else:
            raise ValueError(method)
        d[l] = back * act_deriv(actname, as_[l], hs[l])
    return d


def update_directions(d, hs, layers):
    """gW[l] = delta[l].T @ h[l-1], gb[l] = delta[l].sum(0) for each l in ``layers``."""
    gW, gb = {}, {}
    for l in layers:
        gW[l] = d[l].T @ hs[l - 1]
        gb[l] = d[l].sum(dim=0)
    return gW, gb


def trainable_layers(method: str, net: MLP):
    return [net.L + 1] if method == "frozen" else list(range(1, net.L + 2))


@torch.no_grad()
def rule_gradients(method: str, net: MLP, x: torch.Tensor, target: torch.Tensor):
    """Forward pass plus the rule's update directions. Returns (loss, gW, gb, cache)."""
    hs, as_, z = forward(net, x)
    loss, e = output_error(net.arch.kind, z, target)
    d = compute_deltas(method, net, hs, as_, e)
    gW, gb = update_directions(d, hs, trainable_layers(method, net))
    return loss, gW, gb, (hs, as_, z, e, d)


@torch.no_grad()
def apply_rule(method: str, net: MLP, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute the rule's update directions and write them into ``.grad``.

    Ablation 4a: rows of the masked layer whose unit is not trainable get a zero update
    (incoming weights and bias). Error signals still flow through every unit.
    """
    loss, gW, gb, _ = rule_gradients(method, net, x, target)
    mask = net.unit_mask
    for l in gW:
        gw, gbl = gW[l], gb[l]
        if mask is not None and l == net.arch.mask_layer:
            keep = mask.to(gw.dtype)
            gw = gw * keep[:, None]
            gbl = gbl * keep
        net.Wl(l).grad = gw
        net.bl(l).grad = gbl
    return loss


def make_optimizer(name: str, params, lr: float, momentum: float = 0.9):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, nesterov=False, weight_decay=0.0)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(name)


def optimizer_params(method: str, net: MLP):
    """Frozen trains only the output layer; the other modes train everything."""
    return net.output_params() if method == "frozen" else list(net.parameters())
