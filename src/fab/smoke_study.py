"""A tiny end-to-end study used to exercise aggregation, plots and the dossier in Phase 0.

    python -m fab.smoke_study --out <dir> [--parallel 3]

It runs a reduced version of every tier (few widths, 2 seeds, 2 epochs on a 2,048-example
training subset) through the real planner and sweep, then builds the tables, figures and
dossier into <dir>. Its numbers are meaningless and never enter results/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import aggregate, dossier, plots
from .plan import Registry
from .sweep import run_sweep

MINI = {
    "t1": {"families": [{"name": "bn", "datasets": ["mnist", "fmnist"], "archs": ["bn-k256", "bn-k8", "bn-k2"],
                         "reference": "bn-k256", "methods": ["bp", "fa", "dfa", "frozen"],
                         "reference_grid": [0.1, 0.03], "seeds": [0, 1]}]},
    "t2": {"families": [{"name": "depth", "datasets": ["mnist"], "archs": ["d-2", "d-12"], "reference": "d-2",
                         "methods": ["bp", "fa", "dfa", "frozen"], "reference_grid": [0.03], "seeds": [0, 1]}]},
    "t3": {"families": [{"name": "ae", "datasets": ["mnist"], "archs": ["ae-k256", "ae-k32", "ae-k2"],
                         "reference": "ae-k256", "methods": ["bp", "fa", "dfa", "frozen"], "reference_grid": [0.03],
                         "seeds": [0, 1]}]},
    "t4": {"families": [{"name": "4a-mask", "datasets": ["mnist"], "archs": ["bn-k256-mask256", "bn-k256-mask4"],
                         "reference": "bn-k256-mask256", "methods": ["bp", "fa", "dfa"], "reference_grid": [0.03],
                         "seeds": [0, 1]}]},
}
ASSIGN = {
    "w1": [{"tier": "t1", "dataset": "mnist"}, {"tier": "t3", "dataset": "mnist"}],
    "w2": [{"tier": "t1", "dataset": "fmnist"}],
    "w3": [{"tier": "t2", "dataset": "mnist"}, {"tier": "t4", "dataset": "mnist"}],
}
OVERRIDES = {"epochs": 2, "train_subset": 2048, "readout": {"epochs": 1}, "probe_steps": [0, 10]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    raw = out / "raw"
    reg = Registry(MINI, Registry.load().defaults)
    res = run_sweep(list(ASSIGN), "smoke", parallel=a.parallel, root=raw, registry=reg, assignments=ASSIGN,
                    overrides=OVERRIDES, device="cpu", say=lambda m: None)
    print("sweep:", res)
    aggregate.inventory_check(raw=raw, registry=reg, assignments=ASSIGN)
    aggregate.build_all(raw=raw, out=out / "tables", registry=reg, assignments=ASSIGN)
    plots.build_all(tables=out / "tables", out=out / "figures", raw=raw)
    dossier.build(tables=out / "tables", figures=out / "figures", out=out / "RESULTS_DOSSIER.md")


if __name__ == "__main__":
    main()
