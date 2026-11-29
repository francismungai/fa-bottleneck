"""results/tables -> results/figures (SPEC section 13). Every figure is drawn from a table
(F9 from the reconstruction images in results/raw), saved as 300-dpi PNG and PDF, and gets a
<ID>.caption.md with a one-sentence caption and its source table.

Style: one fixed colour per method from a colour-blind-checked palette (validated with the
dataviz validator: CVD dE >= 12.6), plus a distinct marker and line style per method so the
figures read in greyscale; k and L on base-2 log axes with the actual values as ticks; mean
line with markers and a one-SD band unless stated; no titles inside images.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import fileio, paths  # noqa: E402
from .data import DISPLAY_NAMES  # noqa: E402

STYLE = {
    "bp": {"color": "#257de0", "marker": "o", "ls": "-", "label": "BP"},
    "fa": {"color": "#f47230", "marker": "s", "ls": "--", "label": "FA"},
    "dfa": {"color": "#00b894", "marker": "^", "ls": "-.", "label": "DFA"},
    "frozen": {"color": "#555555", "marker": "D", "ls": ":", "label": "Frozen"},
}
METHODS = ["bp", "fa", "dfa", "frozen"]
LAYER_RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7"]
LAYER_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]


def layer_style(i: int, n: int) -> dict:
    """Ordinal colour (dark = early) spread over the ramp, plus a marker per layer for greyscale."""
    j = 0 if n <= 1 else round(i * (len(LAYER_RAMP) - 1) / (n - 1))
    return {"color": LAYER_RAMP[j], "marker": LAYER_MARKERS[i % len(LAYER_MARKERS)], "ls": "-"}


def _legend(axes, **kw) -> None:
    """Put the legend on the last panel that has labelled lines (panels can be empty in partial data)."""
    for a in reversed(list(np.ravel(axes))):
        if a.get_legend_handles_labels()[0]:
            a.legend(**kw)
            return


def _tag(ax, text: str) -> None:
    """Small panel label above the axes (identifies the panel; not a figure title)."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, fontsize=8, color="#222222", ha="left", va="bottom")

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
    "xtick.color": "#444444", "ytick.color": "#444444", "legend.frameon": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def _read(tables: Path, name: str) -> pd.DataFrame:
    p = tables / name
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(p)


def _log2_axis(ax, values, axis="x"):
    vals = sorted({int(v) for v in values})
    if axis == "x":
        ax.set_xscale("log", base=2)
        ax.set_xticks(vals)
        ax.set_xticklabels([str(v) for v in vals])
        ax.minorticks_off()
    else:
        ax.set_yscale("log", base=2)
        ax.set_yticks(vals)
        ax.set_yticklabels([str(v) for v in vals])


def _line(ax, x, y, sd=None, lo=None, hi=None, style=None, label=None, color=None, ls=None, marker=None):
    st = dict(style or {})
    c = color or st.get("color")
    ax.plot(x, y, color=c, ls=ls or st.get("ls", "-"), marker=marker or st.get("marker", "o"),
            label=label or st.get("label"), markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    if sd is not None:
        sd = np.nan_to_num(np.asarray(sd, float))
        ax.fill_between(x, np.asarray(y) - sd, np.asarray(y) + sd, color=c, alpha=0.15, lw=0, zorder=2)
    if lo is not None and hi is not None:
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0, zorder=2)


def _save(fig, fid: str, caption: str, source: str, out: Path, made: list):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{fid}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{fid}.pdf", bbox_inches="tight")
    plt.close(fig)
    fileio.write_text(out / f"{fid}.caption.md", f"**{fid}.** {caption}\n\nSource: {source}\n")
    made.append(fid)


def _panels(n, w=3.2, h=2.6, rows=1):
    cols = math.ceil(n / rows)
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False, layout="constrained")
    return fig, axes


def _ds_name(d):
    return DISPLAY_NAMES.get(d, d)


# ---------------------------------------------------------------- figures
def f1(t, out, made):
    T = _read(t, "t1_bottleneck.csv")
    if not len(T):
        return
    ds = sorted(T["dataset"].unique())
    fig, ax = _panels(len(ds))
    for i, d in enumerate(ds):
        a = ax[0, i]
        for m in METHODS:
            S = T[(T["dataset"] == d) & (T["method"] == m)].sort_values("k")
            if len(S):
                _line(a, S["k"], S["test_acc_mean"], sd=S["test_acc_sd"], style=STYLE[m])
        _log2_axis(a, T["k"])
        _tag(a, _ds_name(d))
        a.set_xlabel("Bottleneck width k (units)")
        a.set_ylabel("Test accuracy (%)")
    _legend(ax, loc="lower right")
    _save(fig, "F1", "Test accuracy against bottleneck width k for BP, FA, DFA and Frozen; mean over seeds with a "
          "one-standard-deviation band, one panel per dataset.", "T1 (results/tables/t1_bottleneck.csv)", out, made)


def f2(t, out, made):
    T = _read(t, "t1_bottleneck.csv")
    if not len(T) or "gap_mean" not in T:
        return
    ds = sorted(T["dataset"].unique())
    fig, ax = _panels(len(ds))
    for i, d in enumerate(ds):
        a = ax[0, i]
        for m in ("fa", "dfa"):
            S = T[(T["dataset"] == d) & (T["method"] == m)].sort_values("k")
            if len(S):
                _line(a, S["k"], S["gap_mean"], lo=S["gap_lo"], hi=S["gap_hi"], style=STYLE[m])
        a.axhline(0, color="#888888", lw=0.8)
        a.axhline(2, color="#888888", lw=0.8, ls=":")
        _log2_axis(a, T["k"])
        _tag(a, _ds_name(d))
        a.set_xlabel("Bottleneck width k (units)")
        a.set_ylabel("Gap to BP (accuracy points)")
    _legend(ax, loc="upper right")
    _save(fig, "F2", "Paired test-accuracy gap to BP against bottleneck width k for FA and DFA; shaded bands are 95% "
          "t-intervals over seeds (not standard deviations), and the dotted line marks the 2-point breakpoint "
          "threshold.", "T1 (results/tables/t1_bottleneck.csv)", out, made)


def f3(t, out, made):
    T = _read(t, "t1_alignment.csv")
    if not len(T):
        return
    ds = sorted(T["dataset"].unique())
    meths = [m for m in ("fa", "dfa") if m in set(T["method"])]
    if not meths:
        return
    fig, ax = plt.subplots(len(ds), len(meths), figsize=(3.6 * len(meths), 2.8 * len(ds)), squeeze=False,
                           layout="constrained")
    im = None
    for i, d in enumerate(ds):
        for j, m in enumerate(meths):
            S = T[(T["dataset"] == d) & (T["method"] == m)]
            ks = sorted(S["k"].unique(), reverse=True)
            ls = sorted(S["layer"].unique())
            Z = np.full((len(ls), len(ks)), np.nan)
            for _, r in S.iterrows():
                Z[ls.index(r["layer"]), ks.index(r["k"])] = r["grad_cos_mean"]
            a = ax[i, j]
            im = a.imshow(Z, cmap="RdBu", vmin=-1, vmax=1, aspect="auto", origin="lower")
            a.set_xticks(range(len(ks)))
            a.set_xticklabels([str(int(k)) for k in ks])
            a.set_yticks(range(len(ls)))
            a.set_yticklabels([str(int(l)) for l in ls])
            a.grid(False)
            for (yy, xx), v in np.ndenumerate(Z):
                if np.isfinite(v):
                    a.text(xx, yy, f"{v:.2f}", ha="center", va="center", fontsize=6,
                           color="white" if abs(v) > 0.6 else "#222222")
            _tag(a, f"{_ds_name(d)}, {STYLE[m]['label']}")
            a.set_xlabel("Bottleneck width k (units)")
            a.set_ylabel("Hidden layer")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Final gradient cosine with BP (M1)")
    _save(fig, "F3", "Heatmaps of the final gradient cosine with BP (M1) by hidden layer and bottleneck width k, for "
          "FA and DFA on each dataset; the bottleneck is hidden layer 3.", "T3 (results/tables/t1_alignment.csv)",
          out, made)


def f4(t, out, made):
    T = _read(t, "t1_alignment_curves.csv")
    if not len(T):
        return
    ks = [k for k in (256, 32, 4) if k in set(T["k"])] or sorted(T["k"].unique(), reverse=True)[:3]
    rows = [(d, m) for d in sorted(T["dataset"].unique()) for m in ("fa", "dfa") if m in set(T["method"])]
    if not rows:
        return
    fig, ax = plt.subplots(len(rows), len(ks), figsize=(3.0 * len(ks), 2.4 * len(rows)), squeeze=False, sharey=True,
                           layout="constrained")
    for i, (d, m) in enumerate(rows):
        for j, k in enumerate(ks):
            a = ax[i, j]
            S = T[(T["dataset"] == d) & (T["method"] == m) & (T["k"] == k)]
            groups = list(S.groupby("layer"))
            for li, (l, G) in enumerate(groups):
                G = G.sort_values("step")
                _line(a, G["step"] + 1, G["grad_cos_mean"], sd=G["grad_cos_sd"], style=layer_style(li, len(groups)),
                      label=f"layer {int(l)}")
            a.set_xscale("log")
            _tag(a, f"{_ds_name(d)}, {STYLE[m]['label']}, k = {k}")
            a.set_xlabel("Training step + 1 (log scale)")
            if j == 0:
                a.set_ylabel("Gradient cosine (M1)")
    _legend(ax, loc="lower right", fontsize=7)
    _save(fig, "F4", "Gradient cosine with BP (M1) over training steps for each hidden layer at k = 256, 32 and 4, "
          "for FA and DFA; mean over seeds with a one-SD band, darker lines are earlier layers.",
          "S1 (results/tables/t1_alignment_curves.csv)", out, made)


def f5(t, out, made):
    T = _read(t, "t1_readout.csv")
    if not len(T) or "readout_gap_mean" not in T:
        return
    panels = [(d, m) for d in sorted(T["dataset"].unique()) for m in ("fa", "dfa", "frozen") if m in set(T["method"])]
    fig, ax = plt.subplots(len(sorted(T["dataset"].unique())), 3, figsize=(9.6, 2.6 * len(T["dataset"].unique())),
                           squeeze=False, sharey=True, layout="constrained")
    dss = sorted(T["dataset"].unique())
    for d, m in panels:
        a = ax[dss.index(d), ("fa", "dfa", "frozen").index(m)]
        S = T[(T["dataset"] == d) & (T["method"] == m)]
        groups = list(S.groupby("layer"))
        for li, (l, G) in enumerate(groups):
            G = G.sort_values("k")
            _line(a, G["k"], G["readout_gap_mean"], lo=G["readout_gap_lo"], hi=G["readout_gap_hi"],
                  style=layer_style(li, len(groups)), label=f"layer {int(l)}")
        a.axhline(0, color="#888888", lw=0.8)
        _log2_axis(a, T["k"])
        _tag(a, f"{_ds_name(d)}, {STYLE[m]['label']}")
        a.set_xlabel("Bottleneck width k (units)")
        a.set_ylabel("Readout gap to BP (points)")
    _legend(ax, loc="upper right", fontsize=7)
    _save(fig, "F5", "Linear-readout accuracy gap to BP (M7) at each hidden layer against bottleneck width k; bands "
          "are 95% t-intervals over seeds; at k <= 4 only the gap is interpreted.", "T4 (results/tables/t1_readout.csv)",
          out, made)


def f6(t, out, made):
    T = _read(t, "t2_depth.csv")
    if not len(T):
        return
    ds = sorted(T["dataset"].unique())
    fig, ax = _panels(len(ds))
    for i, d in enumerate(ds):
        a = ax[0, i]
        for m in METHODS:
            S = T[(T["dataset"] == d) & (T["method"] == m)].sort_values("L")
            if len(S):
                _line(a, S["L"], S["test_acc_mean"], sd=S["test_acc_sd"], style=STYLE[m])
        _log2_axis(a, T["L"])
        _tag(a, _ds_name(d))
        a.set_xlabel("Number of hidden layers L")
        a.set_ylabel("Test accuracy (%)")
    _legend(ax, loc="lower left")
    _save(fig, "F6", "Test accuracy against depth L for BP, FA, DFA and Frozen; mean over seeds with a one-SD band, "
          "one panel per dataset.", "T5 (results/tables/t2_depth.csv)", out, made)


def f7(t, out, made):
    T = _read(t, "t2_alignment.csv")
    if not len(T):
        return
    dss = sorted(T["dataset"].unique())
    fig, ax = plt.subplots(len(dss), 2, figsize=(7.0, 2.8 * len(dss)), squeeze=False, sharey=True,
                           layout="constrained")
    for i, d in enumerate(dss):
        for j, m in enumerate(("fa", "dfa")):
            a = ax[i, j]
            S = T[(T["dataset"] == d) & (T["method"] == m)]
            Ls = sorted(S["L"].unique())
            for li, L in enumerate(Ls):
                G = S[S["L"] == L].sort_values("layer")
                _line(a, G["layer"], G["grad_cos_mean"], sd=G["grad_cos_sd"], style=layer_style(li, len(Ls)),
                      label=f"L = {int(L)}")
            _tag(a, f"{_ds_name(d)}, {STYLE[m]['label']}")
            a.set_xlabel("Hidden layer index (1 = input side)")
            a.set_ylabel("Final gradient cosine (M1)")
    _legend(ax, loc="lower right", fontsize=7)
    _save(fig, "F7", "Final gradient cosine with BP (M1) against hidden-layer index, one line per depth L (darker is "
          "shallower), for FA and DFA; mean over seeds with a one-SD band.", "T6 (results/tables/t2_alignment.csv)",
          out, made)


def f8(t, out, made):
    T = _read(t, "t3_autoencoder.csv")
    if not len(T):
        return
    ds = sorted(T["dataset"].unique())
    fig, ax = _panels(len(ds))
    for i, d in enumerate(ds):
        a = ax[0, i]
        for m in METHODS:
            S = T[(T["dataset"] == d) & (T["method"] == m)].sort_values("k")
            if len(S):
                _line(a, S["k"], S["test_mse_mean"], sd=S["test_mse_sd"], style=STYLE[m])
        if "pca_test_mse" in T:
            P = T[(T["dataset"] == d)].drop_duplicates("k").sort_values("k")
            a.plot(P["k"], P["pca_test_mse"], color="#111111", ls=(0, (6, 2)), lw=1.2, label="PCA (best linear)")
        if "frozen_opt_test_mse" in T:
            P = T[(T["dataset"] == d)].drop_duplicates("k").sort_values("k")
            a.plot(P["k"], P["frozen_opt_test_mse"], color=STYLE["frozen"]["color"], ls=(0, (3, 1, 1, 1, 1, 1)), lw=1.4,
                   label="Frozen, least-squares optimum")
        _log2_axis(a, T["k"])
        _tag(a, _ds_name(d))
        a.set_xlabel("Bottleneck width k (units)")
        a.set_ylabel("Test reconstruction MSE")
    _legend(ax, loc="upper right")
    _save(fig, "F8", "Autoencoder test reconstruction error against bottleneck width k for each method, with the PCA "
          "baseline (best possible linear autoencoder) and the least-squares optimum of the Frozen decoder (grey dash-dot line); "
          "mean over seeds with a one-SD band.",
          "T7 (results/tables/t3_autoencoder.csv)", out, made)


def f9(t, out, made, raw: Path):
    from PIL import Image

    imgs = []
    for d in ("mnist", "fmnist"):
        for k in (32, 2):
            for m in METHODS:
                hits = sorted(raw.glob(f"w*/t3/t3__{d}__ae-k{k}__{m}__lr*__s0/recon.png"))
                if hits:
                    imgs.append((d, k, m, hits[0]))
    if not imgs:
        return
    fig, ax = plt.subplots(len(imgs), 1, figsize=(8, 0.75 * len(imgs)), squeeze=False, layout="constrained")
    for i, (d, k, m, p) in enumerate(imgs):
        a = ax[i, 0]
        a.imshow(np.asarray(Image.open(p).convert("L")), cmap="gray", vmin=0, vmax=255)
        a.set_xticks([])
        a.set_yticks([])
        a.set_ylabel(f"{_ds_name(d)}\nk={k} {STYLE[m]['label']}", rotation=0, ha="right", va="center", fontsize=7)
        a.grid(False)
    _save(fig, "F9", "Sample reconstructions (seed 0) at k = 32 and k = 2 for each method: in each strip the top row "
          "is 16 fixed test images and the bottom row their reconstructions.",
          "recon.png files of Tier 3 seed-0 runs in results/raw (no table)", out, made)


def f10(t, out, made):
    T8 = _read(t, "t4_ablations.csv")
    T1 = _read(t, "t1_bottleneck.csv")
    if not len(T8) or "family" not in T8:
        return
    M = T8[T8["family"] == "4a-mask"]
    if not len(M) or "gap_mean" not in M:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, layout="constrained")
    for m in ("fa", "dfa"):
        S = M[M["method"] == m].sort_values("setting")
        if len(S):
            _line(ax[0], S["setting"], S["gap_mean"], lo=S["gap_lo"], hi=S["gap_hi"], style=STYLE[m])
        if len(T1) and "gap_mean" in T1:
            P = T1[(T1["dataset"] == "mnist") & (T1["method"] == m)].sort_values("k")
            if len(P):
                _line(ax[1], P["k"], P["gap_mean"], lo=P["gap_lo"], hi=P["gap_hi"], style=STYLE[m])
    _log2_axis(ax[0], M["setting"])
    ax[0].set_xlabel("Trainable units m in hidden layer 3 (of 256)")
    ax[0].set_ylabel("Gap to BP (accuracy points)")
    if len(T1):
        _log2_axis(ax[1], T1["k"])
    ax[1].set_xlabel("Physical bottleneck width k (MNIST)")
    for a in ax:
        a.axhline(0, color="#888888", lw=0.8)
    _legend(ax, loc="upper right")
    _save(fig, "F10", "Mask ablation 4a: gap to identically masked BP against the number of trainable units m (left), "
          "beside the gap against physical width k from F2 (right), MNIST; bands are 95% t-intervals.",
          "T8 (results/tables/t4_ablations.csv) and T1", out, made)


def f11(t, out, made):
    T = _read(t, "t1_val_curves.csv")
    if not len(T):
        return
    dss = sorted(T["dataset"].unique())
    ks = sorted(T["k"].unique(), reverse=True)
    fig, ax = plt.subplots(len(dss), len(ks), figsize=(2.0 * len(ks), 2.1 * len(dss)), squeeze=False, sharey=True,
                           layout="constrained")
    for i, d in enumerate(dss):
        for j, k in enumerate(ks):
            a = ax[i, j]
            for m in METHODS:
                S = T[(T["dataset"] == d) & (T["k"] == k) & (T["method"] == m)].sort_values("epoch")
                if len(S):
                    _line(a, S["epoch"], S["val_acc_mean"], sd=S["val_acc_sd"], style=STYLE[m])
                    a.lines[-1].set_markersize(2)
            _tag(a, f"{_ds_name(d)}, k = {int(k)}")
            a.set_xlabel("Epoch", fontsize=7)
            if j == 0:
                a.set_ylabel("Validation accuracy (%)")
    _legend(ax, loc="lower right", fontsize=6)
    _save(fig, "F11", "Appendix: validation accuracy over epochs for every Tier 1 configuration, mean over seeds with "
          "a one-SD band.", "S2 (results/tables/t1_val_curves.csv)", out, made)


FIGURES = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11"]


def build_all(tables: Path | None = None, out: Path | None = None, raw: Path | None = None, say=print) -> list[str]:
    tables = Path(tables or paths.TABLES_DIR)
    out = Path(out or paths.FIGURES_DIR)
    raw = Path(raw or paths.RAW_DIR)
    made: list[str] = []
    for fn in (f1, f2, f3, f4, f5, f6, f7, f8, f10, f11):
        try:
            fn(tables, out, made)
        except Exception as exc:  # a figure that cannot be drawn is reported, not fatal
            say(f"  figure {fn.__name__.upper()} failed: {type(exc).__name__}: {exc}")
    try:
        f9(tables, out, made, raw)
    except Exception as exc:
        say(f"  figure F9 failed: {type(exc).__name__}: {exc}")
    missing = [f for f in FIGURES if f not in made]
    say(f"plots: wrote {len(made)} figures to {out}" + (f"; no data yet for {', '.join(missing)}" if missing else ""))
    return made
