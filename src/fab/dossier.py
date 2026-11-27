"""Builds report/RESULTS_DOSSIER.md (SPEC section 14).

Generated parts come from results/tables, results/figures, results/raw, RESEARCH_LOG.md and
SPEC.md. Prose parts are read from report/prose/<name>.md and are marked as agent-written
prose; a missing prose file appears as a clearly marked placeholder.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from . import env as envmod
from . import fileio, paths
from .aggregate import TABLES
from .plots import FIGURES

PROSE_MARK = "> *Prose section, written by the agent (Claude Code); interpretation is labelled as such.*\n\n"

TABLE_TITLES = {
    "T1": "Tier 1: test accuracy by dataset, k and method; gap to BP; depth utility",
    "T2": "Tier 1: breakpoint k* for FA and DFA",
    "T3": "Tier 1: final alignment M1, M2, M4, M5, M6 by layer",
    "T4": "Tier 1: linear readout M7 (absolute and gap to BP) and effective dimension M8",
    "T5": "Tier 2: test accuracy, gap and depth utility by depth L",
    "T6": "Tier 2: final M1 and M2 by depth and layer",
    "T7": "Tier 3: autoencoder test error with Frozen and PCA baselines",
    "T8": "Tier 4: ablations 4a-4d",
    "T9": "Learning rates: chosen rate for every configuration, with pilot results",
    "T10": "Run inventory",
    "T11": "Hypotheses H1-H5: statistic, interval and verdict",
}


def md_table(T: pd.DataFrame, max_rows: int | None = None) -> str:
    if T is None or not len(T):
        return "*No data yet.*\n"
    T = T.copy()
    if max_rows and len(T) > max_rows:
        T = T.head(max_rows)

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v).replace("|", "\\|")

    head = "| " + " | ".join(map(str, T.columns)) + " |\n"
    sep = "|" + "|".join(["---"] * len(T.columns)) + "|\n"
    body = "".join("| " + " | ".join(fmt(v) for v in row) + " |\n" for row in T.itertuples(index=False))
    return head + sep + body


def _read_table(tables: Path, tid: str) -> pd.DataFrame:
    p = tables / TABLES[tid]
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(p)


def _spec_section(num: int, spec: str) -> str:
    m = re.search(rf"^## {num}\. .*?$(.*?)(?=^## \d+\. |\Z)", spec, re.S | re.M)
    return m.group(1).strip() if m else ""


def _prose(prose_dir: Path, name: str, what: str) -> str:
    p = prose_dir / f"{name}.md"
    if p.exists() and p.read_text().strip():
        return PROSE_MARK + p.read_text().strip() + "\n"
    return (f"> **PROSE PLACEHOLDER** (`report/prose/{name}.md`): {what} To be written by the agent in Phase 3 "
            "from the tables and figures in this dossier.\n")


def _log_entries(log_text: str, kinds: tuple[str, ...]) -> str:
    """Entries of the given types from RESEARCH_LOG.md (### <date> <TYPE> ... blocks)."""
    blocks = re.split(r"(?=^### )", log_text, flags=re.M)
    keep = [b.strip() for b in blocks if re.match(rf"^### \S+ ({'|'.join(kinds)})\b", b)]
    return "\n\n".join(keep) + "\n" if keep else "*None recorded.*\n"


def reproducibility(tables: Path) -> str:
    p = tables / "runs.csv"
    out = []
    out.append(f"- Release tag: `{envmod.release_tag()}`; dossier built from commit `{envmod.git_commit()[:12]}` "
               f"at {envmod.utc_now()}.")
    if p.exists() and p.stat().st_size:
        R = pd.read_csv(p)
        out.append(f"- Runs in results/raw: {len(R)} (main {int((R['phase'] == 'main').sum())}, "
                   f"pilots {int((R['phase'] != 'main').sum())}).")
        out.append(f"- Releases present: {', '.join(sorted(map(str, R['release'].dropna().unique())))}; "
                   f"code commits: {', '.join(sorted(str(c)[:12] for c in R['git_commit'].dropna().unique()))}.")
        tot = R["total_seconds"].fillna(0).sum() / 3600
        out.append(f"- Total compute (sum of per-run wall-clock time): {tot:.2f} hours.")
        g = R.groupby(["worker", "operator", "platform", "device", "torch", "python"], dropna=False).size()
        out.append("\n| worker | operator | platform | device | torch | python | runs |\n|---|---|---|---|---|---|---|")
        for k, n in g.items():
            out.append("| " + " | ".join("" if (isinstance(x, float) and math.isnan(x)) else str(x) for x in k)
                       + f" | {n} |")
        tiers = R.groupby(["worker", "tier"]).size().unstack(fill_value=0)
        out.append("\nRuns per worker and tier:\n\n" + md_table(tiers.reset_index()))
    else:
        out.append("- No runs collected yet.")
    out.append("\nCommands that rebuild every table, figure and this dossier from `results/raw/`:\n")
    out.append("```\npip install -e .\npython -m fab merge\n```\n")
    out.append("- Checkpoints: not in git; each worker uploads checkpoint zips to the shared Drive folder "
               "`fa-bottleneck-submissions/`; the lead keeps the combined store in `checkpoints/`. "
               "`results/raw/CHECKPOINTS.csv` lists every file with its SHA-256. Public archive link: "
               "see README.md (added when uploaded).")
    return "\n".join(out) + "\n"


def build(tables: Path | None = None, figures: Path | None = None, out: Path | None = None,
          prose_dir: Path | None = None, say=print) -> Path:
    tables = Path(tables or paths.TABLES_DIR)
    figures = Path(figures or paths.FIGURES_DIR)
    out = Path(out or paths.REPORT_DIR / "RESULTS_DOSSIER.md")
    prose_dir = Path(prose_dir or paths.REPORT_DIR / "prose")
    spec = (paths.REPO_ROOT / "SPEC.md").read_text()
    log_p = paths.REPO_ROOT / "RESEARCH_LOG.md"
    log_text = log_p.read_text() if log_p.exists() else ""
    rel_fig = lambda p: Path("..") / p.relative_to(paths.REPO_ROOT) if p.is_relative_to(paths.REPO_ROOT) else p  # noqa: E731

    s = []
    s.append("# Results dossier: where does random feedback break?\n")
    s.append(f"*Generated by `python -m fab merge` (src/fab/dossier.py) on {envmod.utc_now()}, release "
             f"`{envmod.release_tag()}`, commit `{envmod.git_commit()[:12]}`. Do not edit by hand: generated parts "
             "are rebuilt from results/; prose parts live in report/prose/. Every number below comes from a CSV in "
             "results/tables/, cited by table ID.*\n")

    s.append("## 1. Summary\n")
    s.append(_prose(prose_dir, "01_summary", "The question, the method in three sentences, and the main findings "
                    "with their numbers (cite T1-T11)."))
    T11 = _read_table(tables, "T11")
    if len(T11):
        s.append("\nHypothesis verdicts at a glance (T11, overall rows):\n\n"
                 + md_table(T11[T11["cell"] == "OVERALL"][["hypothesis", "statistic", "verdict"]]))

    s.append("\n## 2. Background and motivation\n")
    s.append(_prose(prose_dir, "02_background", "The biological neuron, the perceptron, backpropagation and the "
                    "weight transport problem, FA and DFA, and the prior bottleneck and depth reports, for a reader new "
                    "to the topic. Check each claim against the cited paper (SPEC section 16)."))

    s.append("\n## 3. Research questions and hypotheses\n\n*Copied from SPEC.md section 2.*\n")
    s.append(_spec_section(2, spec) + "\n")

    s.append("\n## 4. Methods as actually run\n")
    s.append(_prose(prose_dir, "04_methods", "Datasets, architectures, the rules as equations, training protocol, "
                    "learning-rate selection, seeds and measurements, as implemented."))
    s.append("\nDepartures from the spec are listed in section 8.\n")

    s.append("\n## 5. Results\n\n### Tables\n")
    for tid in [f"T{i}" for i in range(1, 12)]:
        T = _read_table(tables, tid)
        s.append(f"\n#### {tid}. {TABLE_TITLES[tid]}\n\nSource: `results/tables/{TABLES[tid]}`"
                 f"{f' ({len(T)} rows)' if len(T) else ''}.\n\n")
        s.append(md_table(T))
    s.append("\n### Figures\n")
    for fid in FIGURES:
        png = figures / f"{fid}.png"
        cap = figures / f"{fid}.caption.md"
        s.append(f"\n#### {fid}\n\n")
        if png.exists():
            s.append(f"File: `{png.relative_to(paths.REPO_ROOT) if png.is_relative_to(paths.REPO_ROOT) else png}` "
                     f"(and `.pdf`).\n\n![{fid}]({rel_fig(png)})\n\n")
            s.append((cap.read_text().strip() if cap.exists() else "") + "\n\n")
        else:
            s.append("*Not produced yet (no data).*\n\n")
        s.append("**Reading.**\n\n" + _prose(prose_dir, f"fig_{fid}", f"A plain-language reading of what {fid} shows."))

    s.append("\n## 6. Hypothesis verdicts\n\nRule (RESEARCH_LOG DECISION D-17): each cell is a paired 95% t-interval "
             "by seed. A cell is *supported* if the interval excludes zero in the predicted direction, *refuted* if it "
             "excludes zero in the other direction, otherwise *inconclusive*; a hypothesis is supported if all its "
             "cells are, refuted if any is. H4 cells are supported if the interval lies entirely below 2 points.\n\n")
    s.append(md_table(T11))
    s.append("\n" + _prose(prose_dir, "06_verdicts", "One sentence of interpretation per hypothesis."))

    s.append("\n## 7. Unexpected and negative results\n")
    s.append(_prose(prose_dir, "07_unexpected", "Anything that did not fit, including things that failed."))
    s.append("\nFrom the research log (OBSERVATION and FAILURE entries):\n\n" + _log_entries(log_text, ("OBSERVATION", "FAILURE")))

    s.append("\n## 8. Deviations and bugs\n\n*Collected from RESEARCH_LOG.md.*\n\n")
    s.append(_log_entries(log_text, ("DEVIATION", "BUG")))

    s.append("\n## 9. Limitations and threats to validity\n\nFrom SPEC.md section 15 (known limitations):\n\n")
    m = re.search(r"\*\*Known limitations to state in the paper\*\*(.*?)(?=^## |\Z)", spec, re.S | re.M)
    s.append((m.group(1).strip() if m else "") + "\n\n")
    s.append(_prose(prose_dir, "09_limitations", "What the work itself revealed beyond the spec's list."))

    s.append("\n## 10. Relation to prior work\n")
    s.append(_prose(prose_dir, "10_prior_work", "How each result agrees or disagrees with the papers in SPEC section 16."))

    s.append("\n## 11. Suggested future work\n")
    s.append(_prose(prose_dir, "11_future_work", "Including how much exact feedback is needed to repair the failures."))

    s.append("\n## 12. Reproducibility appendix\n\n" + reproducibility(tables))

    s.append("\n## 13. Glossary\n")
    s.append(_prose(prose_dir, "13_glossary", "Every technical term used, one sentence each."))

    s.append("\n## 14. References\n\n*From SPEC.md section 16.*\n\n" + _spec_section(16, spec) + "\n")

    s.append("\n## 15. Use of AI tools\n")
    s.append(_prose(prose_dir, "15_ai_use", "Which tools wrote code, ran experiments or drafted text."))

    out.parent.mkdir(parents=True, exist_ok=True)
    fileio.write_text(out, "\n".join(s))
    say(f"dossier: wrote {out}")
    return out
