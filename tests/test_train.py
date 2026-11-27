"""SPEC section 9, tests 4-9, 11 and 12: training behaviour on real data."""
import math

import pytest
import torch

from conftest import make_cfg
from fab import fileio
from fab.metrics import probe
from fab.train import build, execute, train_loop

FAST = {"train_subset": 2560, "readout": {"epochs": 1}}


def _loop(cfg, on_batch=None):
    data, net, opt = build(cfg, "cpu")
    recs = []
    status, epochs, steps = train_loop(cfg, data, net, opt, lambda m: None, recs, on_batch=on_batch)
    return data, net, status, recs, steps


def _snapshot(t):
    return [x.detach().clone() for x in t]


# ---------------------------------------------------------------- test 4
def test_4_bp_self_alignment():
    cfg = make_cfg("bn-k8", "bp", 0.03, epochs=2, **FAST)
    data, net, status, recs, _ = _loop(cfg)
    assert status == "ok"
    probes = [r for r in recs if r["type"] == "probe"]
    assert probes, "BP runs must record probes"
    for r in probes:
        assert abs(r["grad_cos"] - 1) < 1e-5
        assert abs(r["delta_cos_mean"] - 1) < 1e-5
        assert abs(r["norm_ratio"] - 1) < 1e-5
    # and directly on a deep network
    cfg = make_cfg("d-6", "bp", 0.03)
    data, net, _ = build(cfg, "cpu")
    for r in probe(net, "bp", data.probe_x, data.probe_y):
        assert abs(r["grad_cos"] - 1) < 1e-5 and abs(r["delta_cos_mean"] - 1) < 1e-5


# ---------------------------------------------------------------- test 5
@pytest.mark.parametrize("method", ["fa", "dfa"])
def test_5_feedback_is_frozen(method):
    cfg = make_cfg("bn-k8", method, 0.03, epochs=5, **FAST)  # 20 steps/epoch x 5 = 100 steps
    data, net, opt = build(cfg, "cpu")
    before = {n: b.clone() for n, b in net.named_buffers()}
    recs = []
    _, _, steps = train_loop(cfg, data, net, opt, lambda m: None, recs)
    assert steps == 100
    for n, b in net.named_buffers():
        assert torch.equal(before[n], b), n
        assert not b.requires_grad and b.grad is None
    # the forward weights did change
    assert not torch.equal(net.Wl(1), build(cfg, "cpu")[1].Wl(1))


# ---------------------------------------------------------------- test 6
def test_6_frozen_mode():
    cfg = make_cfg("bn-k8", "frozen", 0.03, epochs=2, **FAST)
    data, net, opt = build(cfg, "cpu")
    hidden = _snapshot(net.hidden_params())
    out = _snapshot(net.output_params())
    train_loop(cfg, data, net, opt, lambda m: None, [])
    for a, b in zip(hidden, net.hidden_params()):
        assert torch.equal(a, b)
    assert not torch.equal(out[0], net.output_params()[0])
    assert not torch.equal(out[1], net.output_params()[1])


# ---------------------------------------------------------------- test 7
def test_7_pairing_same_init_and_batches():
    inits, batches = {}, {}
    for method in ("bp", "fa", "dfa", "frozen"):
        cfg = make_cfg("bn-k8", method, 0.03, seed=3, epochs=1, **FAST)
        seen = []

        def on_batch(step, idx):
            if step < 3:
                seen.append(idx.clone())

        data, net, opt = build(cfg, "cpu")
        inits[method] = _snapshot(list(net.W) + list(net.b))
        train_loop(cfg, data, net, opt, lambda m: None, [], on_batch=on_batch)
        batches[method] = seen
    for m in ("fa", "dfa", "frozen"):
        assert all(torch.equal(a, b) for a, b in zip(inits["bp"], inits[m]))
        assert len(batches[m]) == 3
        assert all(torch.equal(a, b) for a, b in zip(batches["bp"], batches[m]))
    # a different seed gives different weights and batches
    cfg = make_cfg("bn-k8", "bp", 0.03, seed=4, epochs=1, **FAST)
    _, net4, _ = build(cfg, "cpu")
    assert not torch.equal(net4.Wl(1), inits["bp"][0])


# ---------------------------------------------------------------- test 8
@pytest.mark.parametrize("arch,method", [("bn-k8", "fa"), ("ae-k8", "dfa")])
def test_8_determinism(tmp_path, runs_root, arch, method):
    vals = []
    for i in range(2):
        cfg = make_cfg(arch, method, 0.03, seed=1, epochs=2, **FAST)
        s = execute(cfg, tmp_path / f"r{i}", {"worker": "w1", "release": "test"}, device="cpu")
        assert s["status"] == "ok"
        vals.append(s["final"]["val_loss"])
    assert abs(vals[0] - vals[1]) < 1e-6


# ---------------------------------------------------------------- test 9
@pytest.mark.parametrize("arch", ["bn-k256-mask16", "bn-k256-mask4-adam"])
@pytest.mark.parametrize("method", ["bp", "fa", "dfa"])
def test_9_mask_ablation(arch, method):
    lr = 0.001 if "adam" in arch else 0.03
    cfg = make_cfg(arch, method, lr, epochs=2, **FAST)
    data, net, opt = build(cfg, "cpu")
    mask = net.unit_mask
    l = net.arch.mask_layer
    assert int(mask.sum()) == net.arch.mask_m
    W0, b0 = net.Wl(l).detach().clone(), net.bl(l).detach().clone()
    train_loop(cfg, data, net, opt, lambda m: None, [])
    W1, b1 = net.Wl(l).detach(), net.bl(l).detach()
    assert torch.equal(W0[~mask], W1[~mask])
    assert torch.equal(b0[~mask], b1[~mask])
    assert not torch.equal(W0[mask], W1[mask])
    # other layers train normally
    assert not torch.equal(build(cfg, "cpu")[1].Wl(l - 1), net.Wl(l - 1))


def test_mask_stream_is_fixed_per_seed():
    a = build(make_cfg("bn-k256-mask16", "fa", 0.03, seed=2), "cpu")[1].unit_mask
    b = build(make_cfg("bn-k256-mask16", "dfa", 0.03, seed=2), "cpu")[1].unit_mask
    c = build(make_cfg("bn-k256-mask16", "fa", 0.03, seed=3), "cpu")[1].unit_mask
    assert torch.equal(a, b) and not torch.equal(a, c)


# ---------------------------------------------------------------- test 11
@pytest.mark.slow
@pytest.mark.parametrize("dataset,threshold", [("mnist", 0.975), ("fmnist", 0.87)])
def test_11_baseline_sanity(tmp_path, runs_root, dataset, threshold):
    """BP on BN-256 reaches the threshold in 30 epochs. Tries lr 0.03, then 0.1, then 0.01
    (DECISION D-21); passes as soon as one does. Probes and readout are off for speed."""
    best = {}
    for lr in (0.03, 0.1, 0.01):
        cfg = make_cfg("bn-k256", "bp", lr, seed=0, dataset=dataset, probes=False,
                       readout={"enabled": False}, save_init=False)
        s = execute(cfg, tmp_path / f"lr{lr}", {"worker": "w1", "release": "test"})
        best[lr] = s["best"]["val_acc"] if s.get("best") else float("nan")
        if best[lr] >= threshold:
            break
    assert max(v for v in best.values() if not math.isnan(v)) >= threshold, best


# ---------------------------------------------------------------- test 12
REQUIRED = ["config.json", "env.json", "metrics.jsonl", "summary.json", "ckpt_final.pt",
            "ckpt_init.pt", "stdout.log", "DONE"]
EPOCH_KEYS = {"type", "epoch", "step", "train_loss", "val_loss", "val_acc", "test_loss", "test_acc", "seconds"}
PROBE_KEYS = {"type", "epoch", "step", "layer", "grad_cos", "delta_cos_mean", "delta_cos_std", "ref_norm",
              "ref_floor", "weight_align", "saturation", "norm_ratio"}
FINAL_KEYS = {"type", "layer", "readout_acc", "participation_ratio"}
ENV_KEYS = {"worker", "operator", "release", "git_commit", "python", "packages", "device", "platform", "start_time"}


@pytest.mark.parametrize("arch", ["bn-k8", "ae-k8"])
@pytest.mark.parametrize("method", ["bp", "fa", "dfa", "frozen"])
def test_12_smoke_run_writes_every_file(tmp_path, runs_root, arch, method):
    cfg = make_cfg(arch, method, 0.03, seed=0, epochs=2, readout={"epochs": 1})
    rd = tmp_path / cfg["run_id"]
    from fab import env as envmod

    s = execute(cfg, rd, envmod.base_env("w1", "test"))
    assert s["status"] == "ok", s
    files = REQUIRED + (["recon.png"] if arch.startswith("ae") else [])
    for f in files:
        assert (rd / f).exists(), f
    assert not list(rd.glob(".*")), "no temporary files may remain"
    recs = fileio.read_jsonl(rd / "metrics.jsonl")
    ep = [r for r in recs if r["type"] == "epoch"]
    pr = [r for r in recs if r["type"] == "probe"]
    fi = [r for r in recs if r["type"] == "final"]
    assert [r["epoch"] for r in ep] == [1, 2]
    assert all(set(r) == EPOCH_KEYS for r in ep)
    L = len(cfg["sizes"]) - 2
    if method == "frozen":
        assert not pr
    else:
        assert all(set(r) == PROBE_KEYS for r in pr)
        steps = sorted({r["step"] for r in pr})
        assert steps[:5] == [0, 10, 30, 100, 300] and 391 in steps and 782 in steps
    assert len(fi) == L and all(set(r) == FINAL_KEYS for r in fi)
    if arch.startswith("bn"):
        assert all(r["readout_acc"] is not None for r in fi)
    assert ENV_KEYS <= set(fileio.read_json(rd / "env.json"))
    summ = fileio.read_json(rd / "summary.json")
    assert summ["status"] == "ok" and summ["best_epoch"] in (1, 2)
    ck = torch.load(rd / "ckpt_final.pt")
    assert len(ck["W"]) == L + 1 and len(ck["FB"]) == L and len(ck["DB"]) == L


def test_readout_matches_separate_heads():
    """The batched readout equals training one softmax head per layer separately."""
    import torch.nn.functional as F

    from fab import data as datamod
    from fab.metrics import hidden_activations, linear_readout
    from fab.models import MLP, STREAM_READOUT, parse_arch

    d = datamod.load("mnist", dtype=torch.float64, train_subset=1024)
    net = MLP(parse_arch("bn-k8"), seed=0, dtype=torch.float64)
    got = linear_readout(net, d, seed=0, epochs=2)
    acts_tr = hidden_activations(net, d.train_x)
    acts_te = hidden_activations(net, d.test_x)
    for l in range(1, net.L + 1):
        W = torch.zeros(10, acts_tr[l].shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=1e-3)
        g = torch.Generator().manual_seed(STREAM_READOUT + 0)
        for _ in range(2):
            order = torch.randperm(1024, generator=g)
            for i in range(0, 1024, 256):
                idx = order[i : i + 256]
                loss = F.cross_entropy(acts_tr[l][idx] @ W.T + b, d.train_y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        acc = float(((acts_te[l] @ W.T + b).argmax(1) == d.test_y).double().mean())
        assert abs(acc - got[l]) < 1e-9, (l, acc, got[l])
