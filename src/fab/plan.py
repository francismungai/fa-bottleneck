"""Configurations, assignments and the run plan, including learning-rate selection (SPEC 6, 7, 12).

Learning-rate selection (SPEC section 6, DECISION D-06):
  1. Reference grid at the family's reference architecture, seed 100 -> lr_ref.
  2. Local grid for every configuration: one step either side of lr_ref on the 1-3 ladder
     (..., 0.3, 0.1, 0.03, 0.01, ...). If the pick is at an edge, run one more step in that
     direction and pick again. SPEC: at most once. From v1.1 (DEVIATION 2026-11-29) the step is
     repeated while the newest rate is still the best, up to `lr_extensions` (configs/defaults.yaml).
  3. Main runs at the chosen rate.
A configuration's main runs are only planned once its pilots have finished, so the plan is
recomputed from the run folders whenever a run finishes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import fileio, paths
from .models import STREAM_DATA, STREAM_FEEDBACK, STREAM_INIT, STREAM_MASK, STREAM_READOUT, parse_arch

TIER_ORDER = ("t1", "t2", "t3", "t4")
METHOD_ORDER = ("bp", "fa", "dfa", "frozen")
PHASE_ORDER = {"ref": 0, "local": 1, "ext": 2, "main": 3}
ALL_WORKERS = ("w1", "w2", "w3")


# ---------------------------------------------------------------- learning-rate ladder
def lr_index(lr: float) -> int:
    n = math.floor(math.log10(lr) + 1e-9)
    mant = lr / 10**n
    if abs(mant - 1) < 1e-6:
        return 2 * n
    if abs(mant - 3) < 1e-5:
        return 2 * n + 1
    if abs(mant - 10) < 1e-5:
        return 2 * (n + 1)
    raise ValueError(f"learning rate {lr} is not on the 1-3 ladder")


def lr_from_index(i: int) -> float:
    n, odd = divmod(i, 2)
    return float(f"{3 if odd else 1}e{n}")


def fmt_lr(lr: float) -> str:
    return f"{lr:g}"


def make_run_id(tier, dataset, arch, method, lr, seed) -> str:
    return f"{tier}__{dataset}__{arch}__{method}__lr{fmt_lr(lr)}__s{seed}"


def parse_run_id(run_id: str) -> dict:
    tier, dataset, arch, method, lr, seed = run_id.split("__")
    return {"tier": tier, "dataset": dataset, "arch": arch, "method": method,
            "lr": float(lr[2:]), "seed": int(seed[1:])}


# ---------------------------------------------------------------- configuration registry
@dataclass
class Family:
    tier: str
    name: str
    datasets: list
    archs: list
    reference: str
    methods: list
    reference_grid: list
    seeds: list


class Registry:
    def __init__(self, tiers: dict[str, dict], defaults: dict):
        self.defaults = defaults
        self.tiers = tiers
        self.families: dict[str, list[Family]] = {}
        for tier, spec in tiers.items():
            fams = []
            for f in spec["families"]:
                fams.append(Family(tier, f["name"], list(f["datasets"]), list(f["archs"]), f["reference"],
                                   list(f["methods"]), [float(x) for x in f["reference_grid"]], list(f["seeds"])))
            self.families[tier] = fams

    @classmethod
    def load(cls, config_dir: Path | None = None) -> "Registry":
        d = Path(config_dir or paths.CONFIG_DIR)
        defaults = yaml.safe_load((d / "defaults.yaml").read_text())
        tiers = {}
        for t in TIER_ORDER:
            p = d / f"{t}.yaml"
            if p.exists():
                tiers[t] = yaml.safe_load(p.read_text())
        return cls(tiers, defaults)

    def family(self, tier: str, name: str) -> Family:
        for f in self.families[tier]:
            if f.name == name:
                return f
        raise KeyError((tier, name))


def load_assignments(workers, assign_dir: Path | None = None) -> dict[str, list[dict]]:
    d = Path(assign_dir or paths.ASSIGN_DIR)
    out = {}
    for w in workers:
        spec = yaml.safe_load((d / f"{w}.yaml").read_text())
        out[w] = list(spec["blocks"])
    return out


def parse_workers(arg: str) -> list[str]:
    if arg in ("all", None, ""):
        return list(ALL_WORKERS)
    ws = [w.strip() for w in arg.split(",") if w.strip()]
    for w in ws:
        if w not in ALL_WORKERS:
            raise SystemExit(f"unknown worker slot {w!r}; expected w1, w2, w3, a list such as w1,w2, or all")
    # keep the canonical priority order
    return [w for w in ALL_WORKERS if w in ws]


def load_reruns(release: str, assign_dir: Path | None = None) -> tuple[set, set]:
    """RERUN_<tag>.yaml files (SPEC section 12, bug fixes). Returns (run IDs to redo in the
    current release, compatible older releases) (DECISION D-24)."""
    d = Path(assign_dir or paths.ASSIGN_DIR)
    ids, compatible = set(), set()
    for p in sorted(d.glob("RERUN_*.yaml")):
        spec = yaml.safe_load(p.read_text()) or {}
        if spec.get("release") == release or p.stem == f"RERUN_{release}":
            ids.update(spec.get("runs", []))
        if spec.get("supersedes"):
            compatible.add(spec["supersedes"])
    return ids, compatible


# ---------------------------------------------------------------- plan
@dataclass
class RunSpec:
    run_id: str
    worker: str
    tier: str
    family: str
    dataset: str
    arch: str
    method: str
    lr: float
    seed: int
    phase: str
    priority: tuple
    state: str = "todo"  # todo | done | rerun
    summary: dict | None = None

    @property
    def status(self) -> str | None:
        return self.summary.get("status") if self.summary else None


@dataclass
class Pending:
    """Runs that exist but cannot be named yet because their learning rate is not chosen."""
    worker: str
    tier: str
    family: str
    dataset: str
    arch: str
    method: str
    phase: str
    count: int
    priority: tuple


@dataclass
class Selection:
    worker: str
    tier: str
    family: str
    dataset: str
    arch: str
    method: str
    lr_ref: float | None = None
    candidates: list = field(default_factory=list)  # run IDs considered for this configuration
    chosen: float | None = None
    extended: bool = False


@dataclass
class Plan:
    runs: list[RunSpec]
    pending: list[Pending]
    selections: list[Selection]

    def todo(self) -> list[RunSpec]:
        return [r for r in self.runs if r.state != "done"]


def selection_key(summary: dict | None, lr: float) -> tuple:
    """Smaller is better. Diverged or failed runs are the worst; ties go to the lower rate."""
    if not summary or summary.get("status") != "ok" or not summary.get("best"):
        return (1, 0.0, 0.0, lr)
    b = summary["best"]
    if summary.get("kind") == "classifier":
        return (0, -b["val_acc"], b["val_loss"], lr)
    return (0, b["val_loss"], 0.0, lr)


class Planner:
    def __init__(self, registry: Registry, assignments: dict[str, list[dict]], root: Path,
                 release: str | None = None, rerun_ids: set | None = None, overrides: dict | None = None,
                 layout: str = "worker"):
        self.registry = registry
        self.assignments = assignments
        self.root = Path(root)
        self.release = release
        self.rerun_ids = rerun_ids or set()
        self.overrides = overrides or {}
        self.layout = layout
        self._summary_cache: dict[str, dict] = {}

    # -- run folders
    def run_dir(self, worker: str, tier: str, run_id: str) -> Path:
        return self.root / worker / tier / run_id

    def _done_summary(self, worker, tier, run_id) -> tuple[str, dict | None]:
        rd = self.run_dir(worker, tier, run_id)
        key = str(rd)
        if key in self._summary_cache:
            return "done", self._summary_cache[key]
        if not (rd / "DONE").exists():
            return "todo", None
        if run_id in self.rerun_ids and self.release:
            try:
                rel = fileio.read_json(rd / "env.json").get("release")
            except Exception:
                rel = None
            if rel != self.release:
                return "rerun", None
        try:
            s = fileio.read_json(rd / "summary.json")
        except Exception:
            s = {"status": "failed", "error": "summary.json unreadable"}
        self._summary_cache[key] = s
        return "done", s

    def forget(self, run_dir: Path) -> None:
        self._summary_cache.pop(str(run_dir), None)

    # -- the plan
    def plan(self) -> Plan:
        runs: dict[str, RunSpec] = {}
        pending: list[Pending] = []
        selections: list[Selection] = []
        workers = list(self.assignments)

        def add(worker, fam, block_rank, dataset, arch, method, lr, seed, phase):
            rid = make_run_id(fam.tier, dataset, arch, method, lr, seed)
            if rid in runs:
                return runs[rid]
            prio = (
                TIER_ORDER.index(fam.tier), workers.index(worker), block_rank,
                [f.name for f in self.registry.families[fam.tier]].index(fam.name),
                0 if phase == "ref" else 1,
                fam.archs.index(arch), METHOD_ORDER.index(method), PHASE_ORDER[phase], lr_index(lr), seed,
            )
            state, summ = self._done_summary(worker, fam.tier, rid)
            spec = RunSpec(rid, worker, fam.tier, fam.name, dataset, arch, method, lr, seed, phase, prio, state, summ)
            runs[rid] = spec
            return spec

        def pend(worker, fam, block_rank, dataset, arch, method, phase, count):
            prio = (TIER_ORDER.index(fam.tier), workers.index(worker), block_rank,
                    [f.name for f in self.registry.families[fam.tier]].index(fam.name), 1,
                    fam.archs.index(arch), METHOD_ORDER.index(method), PHASE_ORDER[phase], 0, 0)
            pending.append(Pending(worker, fam.tier, fam.name, dataset, arch, method, phase, count, prio))

        pilot_seed = self.registry.defaults["pilot_seed"]
        max_ext = int(self.registry.defaults.get("lr_extensions", 1))
        for worker, blocks in self.assignments.items():
            for block_rank, block in enumerate(blocks):
                tier, dataset = block["tier"], block["dataset"]
                for fam in self.registry.families[tier]:
                    if dataset not in fam.datasets:
                        continue
                    if block.get("families") and fam.name not in block["families"]:
                        continue
                    archs = [a for a in fam.archs if not block.get("archs") or a in block["archs"]]
                    methods = [m for m in fam.methods if not block.get("methods") or m in block["methods"]]
                    for method in methods:
                        refs = [add(worker, fam, block_rank, dataset, fam.reference, method, lr, pilot_seed, "ref")
                                for lr in fam.reference_grid]
                        ref_done = all(r.state == "done" for r in refs)
                        lr_ref = min(refs, key=lambda r: selection_key(r.summary, r.lr)).lr if ref_done else None
                        for arch in archs:
                            sel = Selection(worker, tier, fam.name, dataset, arch, method, lr_ref)
                            selections.append(sel)
                            if lr_ref is None:
                                pend(worker, fam, block_rank, dataset, arch, method, "local", 3)
                                pend(worker, fam, block_rank, dataset, arch, method, "main", len(fam.seeds))
                                continue
                            i = lr_index(lr_ref)
                            local = [add(worker, fam, block_rank, dataset, arch, method, lr_from_index(j), pilot_seed, "local")
                                     for j in (i - 1, i, i + 1)]
                            sel.candidates = [r.run_id for r in local]
                            if not all(r.state == "done" for r in local):
                                pend(worker, fam, block_rank, dataset, arch, method, "main", len(fam.seeds))
                                continue
                            pick = min(local, key=lambda r: selection_key(r.summary, r.lr))
                            pj = lr_index(pick.lr)
                            cands = list(local)
                            if pj in (i - 1, i + 1):
                                # extend in the pick's direction while the newest step is the best
                                # (SPEC: once; DEVIATION 2026-11-29: up to `lr_extensions` steps)
                                sel.extended = True
                                step, edge, waiting = pj - i, pj, False
                                for _ in range(max_ext):
                                    ext = add(worker, fam, block_rank, dataset, arch, method,
                                              lr_from_index(edge + step), pilot_seed, "ext")
                                    sel.candidates.append(ext.run_id)
                                    if ext.state != "done":
                                        waiting = True
                                        break
                                    cands.append(ext)
                                    pick = min(cands, key=lambda r: selection_key(r.summary, r.lr))
                                    if lr_index(pick.lr) != edge + step:
                                        break
                                    edge += step
                                if waiting:
                                    pend(worker, fam, block_rank, dataset, arch, method, "main", len(fam.seeds))
                                    continue
                            sel.chosen = pick.lr
                            for s in fam.seeds:
                                add(worker, fam, block_rank, dataset, arch, method, pick.lr, s, "main")
        ordered = sorted(runs.values(), key=lambda r: r.priority)
        return Plan(ordered, sorted(pending, key=lambda p: p.priority), selections)

    # -- resolved configuration for one run
    def config(self, spec: RunSpec) -> dict:
        return resolve_config(self.registry, spec, self.overrides)


def resolve_config(registry: Registry, spec: RunSpec, overrides: dict | None = None) -> dict:
    d = registry.defaults
    arch = parse_arch(spec.arch)
    pilot = spec.seed == d["pilot_seed"]
    cfg = {
        "run_id": spec.run_id,
        "worker": spec.worker,
        "tier": spec.tier,
        "family": spec.family,
        "dataset": spec.dataset,
        "arch": spec.arch,
        "kind": arch.kind,
        "sizes": list(arch.sizes),
        "activation": arch.activation,
        "init": "he_uniform hidden, glorot_uniform output" if arch.activation == "relu" else "glorot_uniform",
        "feedback_init": "glorot_uniform",
        "mask_layer": arch.mask_layer,
        "mask_m": arch.mask_m,
        "method": spec.method,
        "optimizer": arch.optimizer,
        "lr": spec.lr,
        "momentum": d["momentum"] if arch.optimizer == "sgd" else None,
        "seed": spec.seed,
        "pilot": pilot,
        "phase": spec.phase,
        "epochs": d["epochs"],
        "batch_size": d["batch_size"],
        "probe_steps": list(d["probe_steps"]),
        "probes": True,
        "readout": {**d["readout"], "enabled": (arch.kind == "classifier" and not pilot)},
        "save_init": spec.seed == 0,
        "streams": {
            "init": STREAM_INIT + spec.seed,
            "feedback": STREAM_FEEDBACK + spec.seed,
            "data": STREAM_DATA + spec.seed,
            "mask": STREAM_MASK + spec.seed if arch.mask_layer else None,
            "readout": STREAM_READOUT + spec.seed,
        },
        "train_subset": None,
    }
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg
