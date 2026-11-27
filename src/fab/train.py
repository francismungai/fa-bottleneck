"""One training run from a fully resolved config (SPEC sections 6, 8 and 10).

``execute(cfg, run_dir, env)`` writes config.json, env.json, metrics.jsonl, summary.json,
ckpt_final.pt, ckpt_init.pt (seed 0), recon.png (autoencoders) and stdout.log, then DONE last.
Every file is written to a temporary name and renamed.
"""
from __future__ import annotations

import math
import os
import shutil
import time
import traceback
from pathlib import Path

import torch

from . import data as datamod
from . import env as envmod
from . import fileio, paths
from .metrics import (
    evaluate,
    hidden_activations,
    linear_readout,
    participation_ratio,
    probe,
    save_reconstructions,
)
from .models import MLP, STREAM_DATA, STREAM_FEEDBACK, STREAM_INIT, STREAM_MASK, STREAM_READOUT, parse_arch
from .rules import apply_rule, make_optimizer, optimizer_params

RUN_FILES = ("config.json", "env.json", "metrics.jsonl", "summary.json", "ckpt_final.pt", "stdout.log")
DIVERGENCE_CHECK_EVERY = 50


class Diverged(Exception):
    pass


def _finite(x: float | None) -> bool:
    return x is None or math.isfinite(x)


def build(cfg: dict, device: str, dtype=torch.float32):
    arch = parse_arch(cfg["arch"])
    data = datamod.load(cfg["dataset"], device=device, dtype=dtype, train_subset=cfg.get("train_subset"))
    envmod.seed_everything(cfg["seed"])
    net = MLP(arch, seed=cfg["seed"], dtype=dtype, device=device)
    opt = make_optimizer(cfg["optimizer"], optimizer_params(cfg["method"], net), cfg["lr"], cfg.get("momentum", 0.9))
    return data, net, opt


def best_epoch(epochs: list[dict], kind: str) -> dict | None:
    """Epoch with the best validation metric (DECISION D-13).
    Classifier: highest val_acc, ties -> lower val_loss, then earlier epoch.
    Autoencoder: lowest val_loss, ties -> earlier epoch."""
    ok = [r for r in epochs if r.get("val_loss") is not None and math.isfinite(r["val_loss"])]
    if not ok:
        return None
    if kind == "classifier":
        return min(ok, key=lambda r: (-r["val_acc"], r["val_loss"], r["epoch"]))
    return min(ok, key=lambda r: (r["val_loss"], r["epoch"]))


def train_loop(cfg, data, net, opt, log, records: list, on_batch=None, flush=None):
    """Runs the epochs. Appends epoch and probe records to ``records``.
    Returns (status, epoch_records, steps)."""
    method = cfg["method"]
    kind = net.arch.kind
    B = cfg["batch_size"]
    probe_steps = set(cfg["probe_steps"])
    do_probes = cfg.get("probes", True) and method != "frozen"
    g_data = torch.Generator().manual_seed(STREAM_DATA + cfg["seed"])
    dev = data.train_x.device
    n = data.n_train
    steps_per_epoch = math.ceil(n / B)
    epochs_out = []
    step = 0

    def run_probe(epoch):
        if not do_probes:
            return
        target = data.probe_y if kind == "classifier" else data.probe_x
        for r in probe(net, method, data.probe_x, target):
            records.append({"type": "probe", "epoch": epoch, "step": step, **r})

    if 0 in probe_steps:
        run_probe(0)

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        order = datamod.epoch_order(n, g_data).to(dev)
        loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
        nb = 0
        for idx in datamod.batches(order, B):
            xb = data.train_x[idx]
            tb = data.train_y[idx] if kind == "classifier" else xb
            if on_batch is not None:
                on_batch(step, idx)
            loss = apply_rule(method, net, xb, tb)
            opt.step()
            step += 1
            nb += 1
            loss_sum += loss.detach().double()
            if step % DIVERGENCE_CHECK_EVERY == 0 and not torch.isfinite(loss_sum):
                log(f"diverged at step {step} (epoch {epoch})")
                return "diverged", epochs_out, step
            if step in probe_steps and step != epoch * steps_per_epoch:
                run_probe(epoch - 1)
        train_loss = float(loss_sum) / nb
        val_loss, val_acc = evaluate(net, data.val_x, data.val_y if kind == "classifier" else data.val_x)
        test_loss, test_acc = evaluate(net, data.test_x, data.test_y if kind == "classifier" else data.test_x)
        if not all(math.isfinite(v) for v in (train_loss, val_loss, test_loss)):
            log(f"diverged in epoch {epoch} (train {train_loss}, val {val_loss})")
            return "diverged", epochs_out, step
        run_probe(epoch)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        rec = {
            "type": "epoch",
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "seconds": time.perf_counter() - t0,
        }
        records.append(rec)
        epochs_out.append(rec)
        acc_s = f" val_acc {val_acc:.4f}" if val_acc is not None else ""
        log(f"epoch {epoch:2d} step {step} train {train_loss:.4f} val {val_loss:.4f}{acc_s} ({rec['seconds']:.1f}s)")
        if flush is not None:
            flush()
    return "ok", epochs_out, step


def _train(cfg: dict, work: Path, env: dict, device: str, log) -> dict:
    t_start = time.perf_counter()
    arch = parse_arch(cfg["arch"])
    data, net, opt = build(cfg, device)
    if cfg.get("save_init"):
        fileio.torch_save(net.state_for_checkpoint(), work / "ckpt_init.pt")

    records: list[dict] = []
    flush = lambda: fileio.write_jsonl(work / "metrics.jsonl", records)  # noqa: E731
    status, epochs, steps = train_loop(cfg, data, net, opt, log, records, flush=flush)
    train_seconds = time.perf_counter() - t_start

    # End of training: M7 (classifiers, not pilots), M8, M9
    t_end = time.perf_counter()
    if status == "ok":
        readout = {}
        ro = cfg.get("readout", {})
        if arch.kind == "classifier" and ro.get("enabled", True):
            readout = linear_readout(net, data, cfg["seed"], lr=ro.get("lr", 1e-3),
                                     batch=ro.get("batch", 256), epochs=ro.get("epochs", 20))
        acts = hidden_activations(net, data.probe_x)
        for l in range(1, net.L + 1):
            records.append({
                "type": "final",
                "layer": l,
                "readout_acc": readout.get(l),
                "participation_ratio": participation_ratio(acts[l]),
            })
    if arch.kind == "autoencoder":
        tmp = work / "recon.tmp.png"
        save_reconstructions(net, data, tmp)
        os.replace(tmp, work / "recon.png")
    fileio.write_jsonl(work / "metrics.jsonl", records)
    fileio.torch_save(net.state_for_checkpoint(), work / "ckpt_final.pt")
    end_seconds = time.perf_counter() - t_end

    best = best_epoch(epochs, arch.kind)
    summary = {
        "run_id": cfg["run_id"],
        "status": status,
        "kind": arch.kind,
        "selection_metric": "val_acc" if arch.kind == "classifier" else "val_loss",
        "epochs_completed": len(epochs),
        "steps": steps,
        "best_epoch": best["epoch"] if best else None,
        "best": {k: best[k] for k in ("val_loss", "val_acc", "test_loss", "test_acc")} if best else None,
        "final": {k: epochs[-1][k] for k in ("val_loss", "val_acc", "test_loss", "test_acc")} if epochs else None,
        "train_seconds": train_seconds,
        "end_of_training_seconds": end_seconds,
        "total_seconds": time.perf_counter() - t_start,
        "device": env.get("device"),
        "error": None,
    }
    return summary


def execute(cfg: dict, run_dir: Path, env: dict, device: str | None = None, echo: bool = False) -> dict:
    """Run one configuration and write its run folder. Never raises on a training error:
    the run is recorded as ``failed`` (with DONE written, DECISION D-15)."""
    envmod.setup_determinism()
    device = envmod.pick_device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scratch = paths.scratch_dir()
    work = (scratch / cfg["worker"] / cfg["tier"] / cfg["run_id"]) if scratch else run_dir
    if work != run_dir and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    for p in run_dir.iterdir():  # stale files from an interrupted attempt
        if p.name != "LOCK":
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()

    log_path = work / "stdout.log.partial"
    log_f = open(log_path, "w")

    def log(msg: str) -> None:
        line = f"[{envmod.utc_now()}] {msg}"
        log_f.write(line + "\n")
        log_f.flush()
        if echo:
            print(f"{cfg['run_id']}: {msg}", flush=True)

    env = {**env, "device": envmod.device_name(device), "start_time": envmod.utc_now()}
    fileio.write_json(work / "config.json", cfg)
    fileio.write_json(work / "env.json", env)
    log(f"start {cfg['run_id']} on {env['device']} (release {env.get('release')})")
    t0 = time.perf_counter()
    try:
        summary = _train(cfg, work, env, device, log)
    except Exception as exc:  # recorded, not raised
        tb = traceback.format_exc()
        log("FAILED\n" + tb)
        summary = {
            "run_id": cfg["run_id"],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": time.perf_counter() - t0,
            "device": env.get("device"),
        }
    summary["end_time"] = envmod.utc_now()
    fileio.write_json(work / "summary.json", summary)
    log(f"end status={summary['status']} total {summary['total_seconds']:.1f}s")
    log_f.close()
    os.replace(log_path, work / "stdout.log")

    if work != run_dir:
        for p in sorted(work.iterdir()):
            fileio.copy_atomic(p, run_dir / p.name)
        shutil.rmtree(work, ignore_errors=True)
    fileio.touch_atomic(run_dir / "DONE")
    return summary


def is_done(run_dir: Path) -> bool:
    return (Path(run_dir) / "DONE").exists()
