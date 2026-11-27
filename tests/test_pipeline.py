"""End to end: a tiny sweep -> aggregate -> plots -> dossier (SPEC sections 13-14)."""
import pandas as pd

from fab import aggregate, dossier, plots
from test_sweep import ASSIGN, mini_registry, sweep


def test_pipeline_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    r = sweep(raw, parallel=1)
    assert r["stop_reason"] == "finished"
    reg = mini_registry()
    assert aggregate.inventory_check(raw=raw, registry=reg, assignments=ASSIGN, say=lambda m: None)
    tabs = aggregate.build_all(raw=raw, out=tmp_path / "tables", registry=reg, assignments=ASSIGN,
                               with_pca=False, say=lambda m: None)
    t1 = tabs["T1"]
    assert set(t1["method"]) == {"bp", "fa"} and set(t1["k"]) == {8, 4}
    fa = t1[t1["method"] == "fa"]
    assert fa["gap_n"].eq(2).all()  # paired over both seeds
    # gap = BP minus FA, recomputed by hand from runs.csv for one width
    runs = pd.read_csv(tmp_path / "tables" / "runs.csv")
    m = runs[(runs["phase"] == "main") & (runs["arch"] == "bn-k8")]
    bp = m[m["method"] == "bp"].set_index("seed")["test_acc"]
    f = m[m["method"] == "fa"].set_index("seed")["test_acc"]
    assert abs((bp - f).mean() - fa[fa["k"] == 8]["gap_mean"].iloc[0]) < 1e-9
    inv = tabs["T10"]
    assert inv["missing"].sum() == 0 and inv["finished_ok"].sum() == len(runs)
    assert len(tabs["T11"]) and "verdict" in tabs["T11"]
    made = plots.build_all(tables=tmp_path / "tables", out=tmp_path / "figures", raw=raw, say=lambda m: None)
    assert {"F1", "F2", "F3", "F4", "F5", "F11"} <= set(made)
    for fid in made:
        assert (tmp_path / "figures" / f"{fid}.png").exists() and (tmp_path / "figures" / f"{fid}.pdf").exists()
        assert (tmp_path / "figures" / f"{fid}.caption.md").read_text().startswith(f"**{fid}.**")
    out = dossier.build(tables=tmp_path / "tables", figures=tmp_path / "figures", out=tmp_path / "D.md",
                        say=lambda m: None)
    text = out.read_text()
    for i in range(1, 16):
        assert f"\n## {i}. " in text
    for t in range(1, 12):
        assert f"#### T{t}." in text
