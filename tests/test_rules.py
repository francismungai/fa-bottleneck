"""SPEC section 9, tests 1-3: the hand-written learning rules."""
import pytest
import torch

from fab.models import MLP, Arch, parse_arch
from fab.rules import forward, output_error, rule_gradients

ARCHS = ["bn-k8", "bn-k256", "ae-k4", "d-6", "bn-k32-relu", "bn-k8-pos1"]


def _batch(arch, B=37, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, arch.sizes[0], generator=g, dtype=torch.float64)
    if arch.kind == "classifier":
        y = torch.randint(0, arch.n_out, (B,), generator=g)
    else:
        y = x
    return x, y


def _perturb(net, seed=1):
    """Move away from zero biases so every term of the gradient is exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for b in net.b:
            b.copy_(0.1 * torch.randn(b.shape, generator=g, dtype=b.dtype))


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("name", ARCHS)
def test_1_manual_bp_matches_autograd(name):
    arch = parse_arch(name)
    net = MLP(arch, seed=3, dtype=torch.float64)
    _perturb(net)
    x, y = _batch(arch)

    # autograd reference
    net.zero_grad()
    with torch.enable_grad():
        _, _, z = forward(net, x)
        loss, _ = output_error(arch.kind, z, y)
        loss.backward()
    ref = {l: (net.Wl(l).grad.clone(), net.bl(l).grad.clone()) for l in range(1, net.L + 2)}

    _, gW, gb, _ = rule_gradients("bp", net, x, y)
    for l in range(1, net.L + 2):
        assert _rel(gW[l], ref[l][0]) < 1e-8, (name, l, "W")
        assert _rel(gb[l], ref[l][1]) < 1e-8, (name, l, "b")


def test_1_classifier_and_autoencoder_both_covered():
    kinds = {parse_arch(n).kind for n in ARCHS}
    assert kinds == {"classifier", "autoencoder"}


@pytest.mark.parametrize("name", ARCHS)
def test_2_fa_reduces_to_bp(name):
    arch = parse_arch(name)
    net = MLP(arch, seed=5, dtype=torch.float64)
    _perturb(net)
    for l in range(2, net.L + 2):
        net.set_FB(l, net.Wl(l).detach())
    x, y = _batch(arch)
    _, gW_bp, gb_bp, _ = rule_gradients("bp", net, x, y)
    _, gW_fa, gb_fa, _ = rule_gradients("fa", net, x, y)
    for l in gW_bp:
        assert torch.equal(gW_bp[l], gW_fa[l])
        assert torch.equal(gb_bp[l], gb_fa[l])


@pytest.mark.parametrize("kind_sizes", [((784, 64, 10), "classifier"), ((784, 16, 784), "autoencoder")])
def test_3_fa_and_dfa_agree_with_one_hidden_layer(kind_sizes):
    sizes, kind = kind_sizes
    arch = Arch("one-hidden", sizes, kind)
    net = MLP(arch, seed=7, dtype=torch.float64)
    _perturb(net)
    net.set_DB(1, net.FB(2))  # same feedback matrix, shape (n_out, n_1)
    x, y = _batch(arch)
    _, gW_fa, gb_fa, _ = rule_gradients("fa", net, x, y)
    _, gW_dfa, gb_dfa, _ = rule_gradients("dfa", net, x, y)
    for l in gW_fa:
        assert torch.equal(gW_fa[l], gW_dfa[l])
        assert torch.equal(gb_fa[l], gb_dfa[l])


def test_feedback_shapes_and_independence_from_method():
    arch = parse_arch("bn-k8")
    a = MLP(arch, seed=0)
    b = MLP(arch, seed=0)
    for l in range(2, a.L + 2):
        assert a.FB(l).shape == a.Wl(l).shape
        assert torch.equal(a.FB(l), b.FB(l))
    for l in range(1, a.L + 1):
        assert a.DB(l).shape == (arch.n_out, arch.sizes[l])
    assert not any(p.requires_grad for p in a.buffers())


def test_parse_arch_sizes():
    assert parse_arch("bn-k8").sizes == (784, 256, 256, 8, 256, 10)
    assert parse_arch("d-4").sizes == (784, 256, 256, 256, 256, 10)
    assert parse_arch("ae-k2").sizes == (784, 256, 2, 256, 784)
    assert parse_arch("bn-k8-pos1").sizes == (784, 8, 256, 256, 256, 10)
    a = parse_arch("bn-k256-mask16")
    assert a.mask_layer == 3 and a.mask_m == 16 and a.sizes == (784, 256, 256, 256, 256, 10)
    assert parse_arch("bn-k32-adam").optimizer == "adam"
    assert parse_arch("bn-k32-relu").activation == "relu"
