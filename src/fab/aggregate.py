"""results/raw -> results/tables/*.csv (SPEC section 13). Nothing here is edited by hand.

Main tables T1-T11 plus supplementary tables used by figures (DECISION D-19):
  S1 t1_alignment_curves.csv  M1 over training steps (F4)
  S2 t1_val_curves.csv        validation curves (F11)
  S3 pca_baseline.csv         PCA reconstruction error (T7, F8; DECISION D-18)
  S4 frozen_ae_optimum.csv    least-squares optimum of the Frozen autoencoder (T7, F8; DECISION D-35)
Accuracies are in percent; gaps are in accuracy points. Diverged and failed runs are excluded
from means and counted in n_excluded. Alignment values with ref_floor = true are excluded.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import env as envmod
from . import fileio, paths
from .models import parse_arch
from .plan import ALL_WORKERS, Planner, Registry, load_assignments
from .stats import angle_deg, ci, combine, describe, directional_verdict, paired, threshold_verdict

METHODS = ["bp", "fa", "dfa", "frozen"]


# ---------------------------------------------------------------- loading
def load_raw(raw: Path | None = None):
    raw = Path(raw or paths.RAW_DIR)
    runs, epochs, probes, finals = [], [], [], []
    for done in sorted(raw.glob("w*/t*/*/DONE")):
        rd = done.parent
        try:
            cfg = fileio.read_json(rd / "config.json")
            summ = fileio.read_json(rd / "summary.json")
            env = fileio.read_json(rd / "env.json") if (rd / "env.json").exists() else {}
        except Exception:
            continue
        arch = parse_arch(cfg["arch"])
        best = summ.get("best") or {}
        final = summ.get("final") or {}
        row = {
            "run_id": cfg["run_id"], "worker": rd.parts[-3], "tier": cfg["tier"], "family": cfg["family"],
            "dataset": cfg["dataset"], "arch": cfg["arch"], "method": cfg["method"], "lr": cfg["lr"],
            "seed": cfg["seed"], "phase": cfg["phase"], "pilot": cfg["pilot"], "kind": arch.kind,
            "swept": arch.swept, "value": arch.value, "L": arch.L, "narrow_layer": arch.narrow_layer,
            "status": summ.get("status"), "best_epoch": summ.get("best_epoch"),
            "val_acc": _pct(best.get("val_acc")), "val_loss": best.get("val_loss"),
            "test_acc": _pct(best.get("test_acc")), "test_loss": best.get("test_loss"),
            "final_test_acc": _pct(final.get("test_acc")), "final_test_loss": final.get("test_loss"),
            "total_seconds": summ.get("total_seconds"), "device": summ.get("device") or env.get("device"),
            "operator": env.get("operator"), "release": env.get("release"), "platform": env.get("platform"),
            "git_commit": env.get("git_commit"), "torch": (env.get("packages") or {}).get("torch"),
            "python": env.get("python"), "path": str(rd),
        }
        runs.append(row)
        if (rd / "metrics.jsonl").exists():
            for r in fileio.read_jsonl(rd / "metrics.jsonl"):
                t = r.get("type")
                base = {"run_id": cfg["run_id"]}
                if t == "epoch":
                    epochs.append({**base, **r})
                elif t == "probe":
                    probes.append({**base, **r})
                elif t == "final":
                    finals.append({**base, **r})
    cols = ["run_id"]
    R = pd.DataFrame(runs)
    E = pd.DataFrame(epochs) if epochs else pd.DataFrame(columns=cols + ["epoch"])
    P = pd.DataFrame(probes) if probes else pd.DataFrame(columns=cols + ["step", "layer", "grad_cos", "ref_floor"])
    F = pd.DataFrame(finals) if finals else pd.DataFrame(columns=cols + ["layer"])
    if len(R):
        meta = R[["run_id", "tier", "family", "dataset", "arch", "method", "seed", "phase", "status", "swept",
                  "value", "L", "kind", "worker"]]
        E = E.merge(meta, on="run_id") if len(E) else E
        P = P.merge(meta, on="run_id") if len(P) else P
        F = F.merge(meta, on="run_id") if len(F) else F
    if len(P):
        P["ref_floor"] = P["ref_floor"].fillna(False).astype(bool)
        for c in ("grad_cos", "delta_cos_mean", "delta_cos_std"):
            P[c + "_valid"] = P[c].where(~P["ref_floor"])
    return R, E, P, F


def _pct(x):
    return None if x is None else 100.0 * x


def main_runs(R: pd.DataFrame, tier: str | None = None) -> pd.DataFrame:
    if not len(R):
        return R
    M = R[R["phase"] == "main"]
    return M[M["tier"] == tier] if tier else M


def _by_seed(df: pd.DataFrame, col: str) -> dict:
    ok = df[df["status"] == "ok"]
    return {int(s): float(v) for s, v in zip(ok["seed"], ok[col]) if v is not None and np.isfinite(v)}


# ---------------------------------------------------------------- performance tables
def perf_table(M: pd.DataFrame, value_name: str, metric: str = "test_acc", higher_better: bool = True,
               group_extra=("dataset",)) -> pd.DataFrame:
    """Mean/SD of the metric, paired gap to BP and depth utility (minus Frozen) per configuration."""
    rows = []
    if not len(M):
        return pd.DataFrame()
    keys = list(group_extra) + ["family", "value"]
    for gkey, G in M.groupby(keys):
        g = dict(zip(keys, gkey))
        bp = _by_seed(G[G["method"] == "bp"], metric)
        fr = _by_seed(G[G["method"] == "frozen"], metric)
        for method in METHODS:
            S = G[G["method"] == method]
            if not len(S):
                continue
            vals = _by_seed(S, metric)
            d = describe(vals.values())
            row = {**{k: g[k] for k in group_extra}, "family": g["family"], value_name: g["value"],
                   "arch": S["arch"].iloc[0], "method": method, "n": d["n"],
                   "n_excluded": int((S["status"] != "ok").sum()), f"{metric}_mean": d["mean"], f"{metric}_sd": d["sd"],
                   "lr": S["lr"].iloc[0]}
            if method != "bp":
                diffs = paired(bp, vals) if higher_better else paired(vals, bp)
                c = ci(diffs)
                row.update(gap_mean=c["mean"], gap_sd=c["sd"], gap_lo=c["lo"], gap_hi=c["hi"], gap_n=c["n"])
            if method != "frozen" and fr:
                diffs = paired(vals, fr) if higher_better else paired(fr, vals)
                c = ci(diffs)
                row.update(util_mean=c["mean"], util_lo=c["lo"], util_hi=c["hi"], util_n=c["n"])
            rows.append(row)
    T = pd.DataFrame(rows)
    order = [c for c in T.columns if not c.startswith(("gap_", "util_"))]
    order += [c for c in T.columns if c.startswith("gap_")] + [c for c in T.columns if c.startswith("util_")]
    return _sorted(T[order], list(group_extra) + ["family"], value_name)


def _method_rank(m):
    return METHODS.index(m) if m in METHODS else 99


def _sorted(T: pd.DataFrame, first: list, value_name: str, after: list | None = None) -> pd.DataFrame:
    """Sort by the grouping columns, then the swept value (widths descending), method, layer."""
    if not len(T):
        return T
    after = after or []
    T = T.assign(_m=T["method"].map(_method_rank))
    cols = first + [value_name, "_m"] + after
    asc = [True] * len(first) + [value_name != "k", True] + [True] * len(after)
    return T.sort_values(cols, ascending=asc).drop(columns="_m").reset_index(drop=True)


def breakpoints(T1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not len(T1):
        return pd.DataFrame()
    for ds, G in T1.groupby("dataset"):
        for method in ("fa", "dfa"):
            S = G[G["method"] == method].sort_values("k", ascending=False)
            hit = S[(S["gap_mean"] > 2) & (S["gap_lo"] > 0)]
            if len(hit):
                h = hit.iloc[0]
                rows.append({"dataset": ds, "method": method, "k_star": int(h["k"]), "gap_mean": h["gap_mean"],
                             "gap_lo": h["gap_lo"], "gap_hi": h["gap_hi"], "n": int(h["gap_n"]),
                             "widths_tested": len(S)})
            else:
                rows.append({"dataset": ds, "method": method, "k_star": "none", "gap_mean": math.nan,
                             "gap_lo": math.nan, "gap_hi": math.nan, "n": 0, "widths_tested": len(S)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- alignment tables
def final_probes(P: pd.DataFrame) -> pd.DataFrame:
    """The last probe of each run (end of training)."""
    if not len(P):
        return P
    P = P[P["phase"] == "main"]
    last = P.groupby("run_id")["step"].transform("max")
    return P[P["step"] == last]


def alignment_table(P: pd.DataFrame, tier: str, value_name: str, full: bool = True) -> pd.DataFrame:
    FP = final_probes(P)
    if not len(FP):
        return pd.DataFrame()
    FP = FP[(FP["tier"] == tier) & (FP["status"] == "ok")]
    rows = []
    for (ds, fam, v, m, l), G in FP.groupby(["dataset", "family", "value", "method", "layer"]):
        gc = describe(G["grad_cos_valid"])
        row = {"dataset": ds, "family": fam, value_name: v, "method": m, "layer": int(l), "n": gc["n"],
               "n_ref_floor": int(G["ref_floor"].sum()),
               "grad_cos_mean": gc["mean"], "grad_cos_sd": gc["sd"], "grad_angle_deg": angle_deg(gc["mean"]),
               "delta_cos_mean": describe(G["delta_cos_mean_valid"])["mean"],
               "delta_cos_mean_sd": describe(G["delta_cos_mean_valid"])["sd"],
               "delta_cos_within_sd": describe(G["delta_cos_std_valid"])["mean"],
               "delta_angle_deg": angle_deg(describe(G["delta_cos_mean_valid"])["mean"])}
        if full:
            for c in ("weight_align", "saturation", "norm_ratio"):
                d = describe(pd.to_numeric(G[c], errors="coerce"))
                row[f"{c}_mean"], row[f"{c}_sd"] = d["mean"], d["sd"]
        rows.append(row)
    return _sorted(pd.DataFrame(rows), ["dataset", "family"], value_name, ["layer"])


def readout_table(F: pd.DataFrame, tier: str, value_name: str) -> pd.DataFrame:
    if not len(F):
        return pd.DataFrame()
    F = F[(F["tier"] == tier) & (F["phase"] == "main") & (F["status"] == "ok")].copy()
    if not len(F):
        return pd.DataFrame()
    F["readout_pct"] = pd.to_numeric(F["readout_acc"], errors="coerce") * 100
    rows = []
    for (ds, v, l), G in F.groupby(["dataset", "value", "layer"]):
        bp = {int(s): x for s, x in zip(G[G["method"] == "bp"]["seed"], G[G["method"] == "bp"]["readout_pct"])}
        for m in METHODS:
            S = G[G["method"] == m]
            if not len(S):
                continue
            vals = {int(s): x for s, x in zip(S["seed"], S["readout_pct"])}
            d = describe(vals.values())
            pr = describe(pd.to_numeric(S["participation_ratio"], errors="coerce"))
            row = {"dataset": ds, value_name: v, "method": m, "layer": int(l), "n": d["n"],
                   "readout_acc_mean": d["mean"], "readout_acc_sd": d["sd"],
                   "participation_ratio_mean": pr["mean"], "participation_ratio_sd": pr["sd"]}
            if m != "bp":
                c = ci(paired(bp, vals))
                row.update(readout_gap_mean=c["mean"], readout_gap_lo=c["lo"], readout_gap_hi=c["hi"],
                           readout_gap_n=c["n"])
            rows.append(row)
    return _sorted(pd.DataFrame(rows), ["dataset"], value_name, ["layer"])


# ---------------------------------------------------------------- PCA baseline
def pca_baseline(ks=(256, 128, 64, 32, 16, 8, 4, 2), datasets=("mnist", "fmnist"), path: Path | None = None,
                 recompute: bool = False) -> pd.DataFrame:
    """Test MSE of the best linear autoencoder (mean-centred PCA, k components fitted on the
    training split), in the same preprocessed space as the AE loss."""
    path = Path(path or paths.TABLES_DIR / "pca_baseline.csv")
    if path.exists() and not recompute:
        return pd.read_csv(path)
    import torch

    from . import data as datamod

    rows = []
    for ds in datasets:
        d = datamod.load(ds, dtype=torch.float64)
        X = d.train_x
        mu = X.mean(0, keepdim=True)
        C = (X - mu).T @ (X - mu) / X.shape[0]
        evals, evecs = torch.linalg.eigh(C)
        V = evecs.flip(1)
        Xt = d.test_x - mu
        for k in ks:
            Vk = V[:, :k]
            rec = Xt @ Vk @ Vk.T
            rows.append({"dataset": ds, "k": k, "pca_test_mse": float(((Xt - rec) ** 2).mean())})
    T = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fileio.write_text(path, T.to_csv(index=False))
    return T


def frozen_ae_optimum(ks=(256, 128, 64, 32, 16, 8, 4, 2), datasets=("mnist", "fmnist"), seeds=(0, 1, 2),
                      path: Path | None = None, recompute: bool = False) -> pd.DataFrame:
    """Best test MSE a Frozen autoencoder could reach (DECISION D-35). Frozen trains only the output
    layer, a linear map from the fixed last hidden layer, so its optimum is the least-squares fit on
    the training split. The hidden layers are the seeded initial weights, rebuilt here from the seed
    exactly as a run builds them; no run file is needed."""
    path = Path(path or paths.TABLES_DIR / "frozen_ae_optimum.csv")
    if path.exists() and not recompute:
        return pd.read_csv(path)
    import torch

    from . import data as datamod
    from .models import MLP, parse_arch

    rows = []
    for ds in datasets:
        d = datamod.load(ds, dtype=torch.float64)
        for k in ks:
            vals = []
            for s in seeds:
                net = MLP(parse_arch(f"ae-k{k}"), s)  # float32, as in the runs
                W = [w.detach().double() for w in net.W]
                b = [x.detach().double() for x in net.b]

                def feats(x):
                    h = x
                    for l in range(len(W) - 1):
                        h = torch.tanh(h @ W[l].T + b[l])
                    return torch.cat([h, torch.ones(h.shape[0], 1, dtype=h.dtype)], 1)

                H, Ht = feats(d.train_x), feats(d.test_x)
                A = H.T @ H + 1e-8 * torch.eye(H.shape[1], dtype=H.dtype)
                coef = torch.linalg.solve(A, H.T @ d.train_x)
                vals.append(float(((Ht @ coef - d.test_x) ** 2).mean()))
            dd = describe(vals)
            rows.append({"dataset": ds, "k": k, "n": dd["n"], "frozen_opt_test_mse": dd["mean"],
                         "frozen_opt_test_mse_sd": dd["sd"]})
    T = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fileio.write_text(path, T.to_csv(index=False))
    return T


# ---------------------------------------------------------------- learning rates and inventory
_CTX: dict = {}


def _planner(raw: Path) -> Planner:
    reg = _CTX.get("registry") or Registry.load()
    asg = _CTX.get("assignments") or load_assignments(list(ALL_WORKERS))
    return Planner(reg, asg, raw, release=envmod.release_tag())


def learning_rates(R: pd.DataFrame, raw: Path) -> pd.DataFrame:
    if not len(R):
        return pd.DataFrame()
    plan = _planner(raw).plan()
    sel = {(s.tier, s.dataset, s.arch, s.method): s for s in plan.selections}
    pil = R[R["phase"] != "main"]
    rows = []
    for key, s in sel.items():
        for rid in s.candidates or []:
            r = pil[pil["run_id"] == rid]
            r = r.iloc[0] if len(r) else None
            rows.append({"worker": s.worker, "tier": s.tier, "dataset": s.dataset, "arch": s.arch, "method": s.method,
                         "lr_ref": s.lr_ref, "pilot_lr": float(rid.split("__lr")[1].split("__")[0]),
                         "pilot_status": None if r is None else r["status"],
                         "pilot_val_acc": None if r is None else r["val_acc"],
                         "pilot_val_loss": None if r is None else r["val_loss"],
                         "chosen_lr": s.chosen, "extended": s.extended, "run_id": rid})
    # the reference grids
    for _, r in pil[pil["phase"] == "ref"].iterrows():
        rows.append({"worker": r["worker"], "tier": r["tier"], "dataset": r["dataset"], "arch": r["arch"],
                     "method": r["method"], "lr_ref": None, "pilot_lr": r["lr"], "pilot_status": r["status"],
                     "pilot_val_acc": r["val_acc"], "pilot_val_loss": r["val_loss"], "chosen_lr": None,
                     "extended": None, "run_id": r["run_id"], "grid": "reference"})
    T = pd.DataFrame(rows)
    if "grid" not in T:
        T["grid"] = None
    T["grid"] = T["grid"].fillna("local")
    return T.sort_values(["tier", "dataset", "arch", "method", "grid", "pilot_lr"]).reset_index(drop=True)


def inventory(R: pd.DataFrame, raw: Path) -> tuple[pd.DataFrame, list[str]]:
    """T10 and a list of problems (missing or duplicated runs)."""
    plan = _planner(raw).plan()
    problems = []
    counts = defaultdict(lambda: defaultdict(int))
    for r in plan.runs:
        k = (r.worker, r.tier, r.dataset, r.arch, r.method)
        counts[k]["planned"] += 1
        if r.state == "done":
            counts[k][r.status or "failed"] += 1
        else:
            counts[k]["missing"] += 1
    for x in plan.pending:
        k = (x.worker, x.tier, x.dataset, x.arch, x.method)
        counts[k]["planned"] += x.count
        counts[k]["missing"] += x.count
    if len(R):
        dup = R.groupby("run_id")["worker"].nunique()
        for rid in dup[dup > 1].index:
            problems.append(f"run {rid} is present under more than one worker")
        planned_ids = {r.run_id for r in plan.runs}
        for rid in sorted(set(R["run_id"]) - planned_ids):
            problems.append(f"run {rid} is in results/raw but not in the plan")
        bad = R[~R["status"].isin(["ok", "diverged", "failed"])]
        for rid in bad["run_id"]:
            problems.append(f"run {rid} has an invalid status")
    rows = [{"worker": k[0], "tier": k[1], "dataset": k[2], "arch": k[3], "method": k[4],
             "planned": c["planned"], "finished_ok": c["ok"], "diverged": c["diverged"], "failed": c["failed"],
             "missing": c["missing"]} for k, c in counts.items()]
    T = pd.DataFrame(rows).sort_values(["tier", "dataset", "worker", "arch", "method"]).reset_index(drop=True)
    n_missing = int(T["missing"].sum()) if len(T) else 0
    if n_missing:
        problems.append(f"{n_missing} planned runs are missing")
    return T, problems


def inventory_check(raw: Path | None = None, strict: bool = False, say=print, registry=None,
                    assignments=None) -> bool:
    _CTX.update(registry=registry, assignments=assignments)
    raw = Path(raw or paths.RAW_DIR)
    R, *_ = load_raw(raw)
    _, problems = inventory(R, raw)
    if problems:
        say("inventory check: " + ("FAILED" if strict else "incomplete (continuing; use --strict to stop)"))
        for p in problems[:50]:
            say(f"  - {p}")
        return False
    say("inventory check: every planned run is present exactly once")
    return True


# ---------------------------------------------------------------- hypotheses
def _final_cos(P: pd.DataFrame, tier, dataset, method, value, layers) -> dict:
    """Per seed: mean final gradient cosine over the given layers (valid values only)."""
    FP = final_probes(P)
    if not len(FP):
        return {}
    G = FP[(FP["tier"] == tier) & (FP["dataset"] == dataset) & (FP["method"] == method) & (FP["status"] == "ok")
           & (FP["value"].isin(value if isinstance(value, (list, tuple)) else [value])) & FP["layer"].isin(layers)]
    out = {}
    for s, S in G.groupby("seed"):
        v = S["grad_cos_valid"].dropna()
        if len(v):
            out[int(s)] = float(v.mean())
    return out


def _acc(M, tier, dataset, method, value, family=None):
    S = M[(M["tier"] == tier) & (M["dataset"] == dataset) & (M["method"] == method) & (M["value"] == value)]
    if family:
        S = S[S["family"] == family]
    return _by_seed(S, "test_acc")


def hypotheses(R: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    M = main_runs(R)
    rows = []

    def cell(h, name, stat, diffs, verdict_fn):
        c = ci(diffs)
        v = verdict_fn(c)
        rows.append({"hypothesis": h, "cell": name, "statistic": stat, "n": c["n"], "mean": c["mean"],
                     "ci_lo": c["lo"], "ci_hi": c["hi"], "verdict": v})
        return v

    def overall(h, verdicts, rule):
        rows.append({"hypothesis": h, "cell": "OVERALL", "statistic": f"rule: {rule}", "n": None, "mean": None,
                     "ci_lo": None, "ci_hi": None, "verdict": combine(verdicts)})

    datasets = sorted(M["dataset"].unique()) if len(M) else []
    # H1
    vs = []
    for ds in [d for d in ("mnist", "fmnist")]:
        bp8, fa8 = _acc(M, "t1", ds, "bp", 8), _acc(M, "t1", ds, "fa", 8)
        bp256, fa256 = _acc(M, "t1", ds, "bp", 256), _acc(M, "t1", ds, "fa", 256)
        g8 = dict(zip(*_pairs(bp8, fa8)))
        g256 = dict(zip(*_pairs(bp256, fa256)))
        vs.append(cell("H1", ds, "FA gap to BP at k=8 minus gap at k=256 (points), paired by seed",
                       paired(g8, g256), lambda c: directional_verdict(c["lo"], c["hi"], c["n"], ">0")))
    overall("H1", vs, "supported on both datasets")
    # H2
    vs = []
    for ds in ("mnist", "fmnist"):
        fa = _final_cos(P, "t1", ds, "fa", [16, 8, 4, 2], [1, 2])
        dfa = _final_cos(P, "t1", ds, "dfa", [16, 8, 4, 2], [1, 2])
        vs.append(cell("H2", ds, "final M1, layers 1-2, k<=16: FA minus DFA", paired(fa, dfa),
                       lambda c: directional_verdict(c["lo"], c["hi"], c["n"], "<0")))
    overall("H2", vs, "supported on both datasets")
    # H3
    vs = []
    for ds in ("mnist", "fmnist"):
        for m in ("fa", "dfa"):
            a = _final_cos(P, "t2", ds, m, 12, [1])
            b = _final_cos(P, "t2", ds, m, 2, [1])
            vs.append(cell("H3", f"{ds}/{m}", "final layer-1 M1 at L=12 minus L=2", paired(a, b),
                           lambda c: directional_verdict(c["lo"], c["hi"], c["n"], "<0")))
    overall("H3", vs, "supported for FA and DFA on both datasets")
    # H4
    sub = {}
    for setting, tier, value in (("k=2", "t1", 2), ("L=12", "t2", 12)):
        vs = []
        for ds in ("mnist", "fmnist"):
            fr = _acc(M, tier, ds, "frozen", value)
            for m in ("fa", "dfa"):
                vs.append(cell("H4", f"{setting}/{ds}/{m}", "test accuracy minus Frozen (points); supported if "
                               "the 95% interval is entirely below 2", paired(_acc(M, tier, ds, m, value), fr),
                               lambda c: threshold_verdict(c["lo"], c["hi"], c["n"], 2.0)))
        sub[setting] = combine(vs)
        rows.append({"hypothesis": "H4", "cell": f"{setting} (all cells)", "statistic": "combined", "n": None,
                     "mean": None, "ci_lo": None, "ci_hi": None, "verdict": sub[setting]})
    v4 = sub.values()
    h4 = ("supported" if "supported" in v4 else "refuted" if all(v == "refuted" for v in v4)
          else "insufficient data" if all(v == "insufficient data" for v in v4) else "inconclusive")
    rows.append({"hypothesis": "H4", "cell": "OVERALL", "statistic": "rule: supported at k=2 or at L=12", "n": None,
                 "mean": None, "ci_lo": None, "ci_hi": None, "verdict": h4})
    # H5
    vs = []
    for m in ("fa", "dfa"):
        g = {}
        for mm in (4, 256):
            bp = _acc(M, "t4", "mnist", "bp", mm, family="4a-mask")
            x = _acc(M, "t4", "mnist", m, mm, family="4a-mask")
            g[mm] = dict(zip(*_pairs(bp, x)))
        vs.append(cell("H5", f"mnist/{m}", "gap to masked BP at m=4 minus gap at m=256 (points)",
                       paired(g[4], g[256]), lambda c: directional_verdict(c["lo"], c["hi"], c["n"], ">0")))
    overall("H5", vs, "supported for FA and DFA")
    return pd.DataFrame(rows)


def _pairs(a: dict, b: dict):
    seeds = sorted(set(a) & set(b))
    return seeds, [a[s] - b[s] for s in seeds]


# ---------------------------------------------------------------- curves
def alignment_curves(P: pd.DataFrame, tier="t1") -> pd.DataFrame:
    if not len(P):
        return pd.DataFrame()
    G = P[(P["tier"] == tier) & (P["phase"] == "main") & (P["status"] == "ok")]
    if not len(G):
        return pd.DataFrame()
    T = G.groupby(["dataset", "value", "method", "layer", "step"])["grad_cos_valid"].agg(["mean", "std", "count"])
    T = T.reset_index().rename(columns={"value": "k", "mean": "grad_cos_mean", "std": "grad_cos_sd", "count": "n"})
    return T


def val_curves(E: pd.DataFrame, tier="t1") -> pd.DataFrame:
    if not len(E):
        return pd.DataFrame()
    G = E[(E["tier"] == tier) & (E["phase"] == "main") & (E["status"] == "ok")].copy()
    if not len(G):
        return pd.DataFrame()
    G["val_acc_pct"] = G["val_acc"] * 100
    T = G.groupby(["dataset", "value", "method", "epoch"]).agg(
        val_acc_mean=("val_acc_pct", "mean"), val_acc_sd=("val_acc_pct", "std"),
        val_loss_mean=("val_loss", "mean"), val_loss_sd=("val_loss", "std"), n=("val_loss", "count"))
    return T.reset_index().rename(columns={"value": "k"})


# ---------------------------------------------------------------- build everything
TABLES = {
    "T1": "t1_bottleneck.csv", "T2": "t1_breakpoints.csv", "T3": "t1_alignment.csv", "T4": "t1_readout.csv",
    "T5": "t2_depth.csv", "T6": "t2_alignment.csv", "T7": "t3_autoencoder.csv", "T8": "t4_ablations.csv",
    "T9": "learning_rates.csv", "T10": "run_inventory.csv", "T11": "hypotheses.csv",
    "S1": "t1_alignment_curves.csv", "S2": "t1_val_curves.csv", "S3": "pca_baseline.csv",
    "S4": "frozen_ae_optimum.csv",
}


def _write(T: pd.DataFrame, name: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fileio.write_text(out / name, T.to_csv(index=False, float_format="%.6g") if len(T) else "")


def build_all(raw: Path | None = None, out: Path | None = None, say=print, with_pca: bool = True,
              registry=None, assignments=None) -> dict:
    _CTX.update(registry=registry, assignments=assignments)
    raw = Path(raw or paths.RAW_DIR)
    out = Path(out or paths.TABLES_DIR)
    R, E, P, F = load_raw(raw)
    say(f"aggregate: {len(R)} runs, {len(E)} epoch records, {len(P)} probe records from {raw}")
    tabs = {}
    M = main_runs(R)
    t1 = perf_table(main_runs(R, "t1"), "k")
    tabs["T1"] = t1
    tabs["T2"] = breakpoints(t1)
    tabs["T3"] = alignment_table(P, "t1", "k")
    tabs["T4"] = readout_table(F, "t1", "k")
    tabs["T5"] = perf_table(main_runs(R, "t2"), "L")
    tabs["T6"] = alignment_table(P, "t2", "L", full=False)
    pca = pca_baseline(path=out / "pca_baseline.csv") if with_pca else pd.DataFrame()
    has_t3 = len(R) and (R["tier"] == "t3").any()
    fopt = (frozen_ae_optimum(path=out / "frozen_ae_optimum.csv") if with_pca and has_t3 else pd.DataFrame())
    t7 =perf_table(main_runs(R, "t3"), "k", metric="test_loss", higher_better=False)
    if len(t7):
        t7 = t7.drop(columns=[c for c in t7.columns if c.startswith("util_")], errors="ignore")
        fr = t7[t7["method"] == "frozen"][["dataset", "k", "test_loss_mean"]].rename(
            columns={"test_loss_mean": "frozen_test_mse"})
        t7 = t7.rename(columns={"test_loss_mean": "test_mse_mean", "test_loss_sd": "test_mse_sd"})
        t7 = t7.merge(fr, on=["dataset", "k"], how="left")
        if len(pca):
            t7 = t7.merge(pca, on=["dataset", "k"], how="left")
        if len(fopt):
            t7 = t7.merge(fopt[["dataset", "k", "frozen_opt_test_mse"]], on=["dataset", "k"], how="left")
    tabs["T7"] = t7
    t8 = perf_table(main_runs(R, "t4"), "setting")
    tabs["T8"] = t8
    tabs["T9"] = learning_rates(R, raw)
    tabs["T10"], problems = inventory(R, raw)
    tabs["T11"] = hypotheses(R, P) if len(R) else pd.DataFrame()
    tabs["S1"] = alignment_curves(P)
    tabs["S2"] = val_curves(E)
    tabs["S3"] = pca
    tabs["S4"] = fopt
    for tid, T in tabs.items():
        _write(T, TABLES[tid], out)
    # run-level table used by the dossier's reproducibility appendix
    if len(R):
        _write(R.drop(columns=["path"]), "runs.csv", out)
    say(f"aggregate: wrote {len(tabs)} tables to {out}")
    return tabs
