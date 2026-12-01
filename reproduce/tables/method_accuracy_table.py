#!/usr/bin/env python3
"""Build Table 1: C/A/T/H accuracy with confidence intervals for every method.

Accuracy is computed against the *full* test roster, so a method that declines
to answer (Foldseek returns no hit for some queries) is counted wrong rather
than being credited with a smaller denominator.

Confidence intervals come from bootstrapping over test queries. That is a
superfamily-level resample here, not a domain-level one: the S20 and S40 test
sets hold exactly one domain per superfamily, so resampling queries resamples
superfamilies. Live S20 n is 1028; the emitter reads n from the table.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

LEVELS = ("C", "A", "T", "H")


def cath_level(code: str, level: str) -> str:
    parts = code.split(".")
    if level == "C":
        return parts[0] if parts else ""
    if level == "A":
        return ".".join(parts[:2])
    if level == "T":
        return ".".join(parts[:3])
    return code


@dataclass(frozen=True)
class Method:
    label: str
    kind: str  # sequence | structure | embedding
    path: Path
    retrieval: str = "1-NN"
    reachable_file: Path | None = None


def level_hits(results: pl.DataFrame, roster: pl.DataFrame) -> dict[str, np.ndarray]:
    """Per-query correctness at each CATH level, over the full roster."""
    joined = roster.join(
        results.select(["query_id", "predicted_sf"]), on="query_id", how="left"
    )
    true_sf = joined["true_sf"].to_list()
    pred_sf = joined["predicted_sf"].to_list()
    hits = {}
    for level in LEVELS:
        hits[level] = np.array(
            [
                p is not None
                and p not in ("no_hit", "unknown")
                and cath_level(t, level) == cath_level(p, level)
                for t, p in zip(true_sf, pred_sf, strict=True)
            ],
            dtype=bool,
        )
    return hits


def bootstrap_ci(
    hits: np.ndarray, n_replicates: int, rng: np.random.Generator
) -> tuple[float, float]:
    n = len(hits)
    draws = rng.integers(0, n, size=(n_replicates, n))
    means = hits[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(
    method: Method, roster: pl.DataFrame, n_replicates: int, seed: int
) -> dict:
    if method.reachable_file is not None and method.reachable_file.exists():
        reachable_ids = set(method.reachable_file.read_text().splitlines())
        eval_roster = roster.filter(pl.col("query_id").is_in(reachable_ids))
    else:
        eval_roster = roster
    results = pl.read_csv(method.path, separator="\t")
    hits = level_hits(results, eval_roster)
    rng = np.random.default_rng(seed)
    row: dict = {
        "method": method.label,
        "kind": method.kind,
        "retrieval": method.retrieval,
        "n_queries": eval_roster.height,
        "answered": int(results.height),
    }
    for level in LEVELS:
        acc = float(hits[level].mean())
        lo, hi = bootstrap_ci(hits[level], n_replicates, rng)
        row[f"acc_{level}"] = acc
        row[f"lo_{level}"] = lo
        row[f"hi_{level}"] = hi
    return row


def apply_production_multiseed_summary(
    table: pl.DataFrame, audit_path: Path
) -> pl.DataFrame:
    """Replace the production concat seed-40 row with the reported seed mean.

    The checkpoint audit stores the exact per-query three-seed mean and its
    paired query-bootstrap interval. Keeping the merge here prevents a later
    Table 1 rebuild from silently reverting to the seed-40 prediction TSV.
    """
    if not audit_path.exists():
        logger.warning("production checkpoint audit not found: %s", audit_path)
        return table
    audit = json.loads(audit_path.read_text())["three_seed_summary"]
    rows = table.to_dicts()
    for row in rows:
        if row["method"] != "ContrasTED-AA||3Di":
            continue
        mode = "1nn" if row["retrieval"] == "1-NN" else row["retrieval"]
        if mode not in ("1nn", "centroid"):
            continue
        summary = audit[row["split"]][mode]
        for level in LEVELS:
            level_summary = summary[level]
            row[f"acc_{level}"] = level_summary["mean"]
            row[f"lo_{level}"], row[f"hi_{level}"] = level_summary[
                "query_bootstrap_ci95"
            ]
    return pl.DataFrame(rows, schema=table.schema)


def methods_for(
    split: str,
    root: Path,
    *,
    preds_root: Path | None = None,
    eval_root: Path | None = None,
) -> list[Method]:
    lower = split.lower()
    base = eval_root or (
        root / f"outputs/classification_accuracy/cath_{lower}_split_ccl_concat"
    )
    struct = Path(f"{base}_structure")
    preds = preds_root or (root / "outputs/classification_accuracy/table1_preds")
    reachable_path = (
        root / f"analysis/baselines/tedlh/reachability/reachable_{lower}.txt"
    )
    # The two evaluation directories carry different frozen baselines under the
    # same file name: the ccl_concat run scored AA||3Di, the pa_m01_a64 run
    # scored AA alone. Verified against reports/prostt5_modality_split
    # (AA 78.65/79.97, concat 83.71/85.31) -- mixing them up makes the trained
    # AA model look worse than its own input representation.
    return [
        Method("MMseqs2", "sequence", base / "mmseqs2_results.tsv"),
        Method(
            "TEDLH",
            "sequence",
            preds / f"{split}_tedlh_trainonly/tedlh_results.tsv",
            retrieval="profile",
        ),
        Method("ProtT5", "embedding", base / "prott5_baseline_results.tsv"),
        Method("ProtTucker", "embedding", base / "prottucker_results.tsv"),
        Method(
            "ProstT5-AA (frozen)",
            "embedding",
            preds / f"{split}_frozen_aa/contrasted_results.tsv",
        ),
        Method(
            "ProstT5-AA (frozen)",
            "embedding",
            preds / f"{split}_frozen_aa/contrasted_centroid_results.tsv",
            retrieval="centroid",
        ),
        Method(
            "ProstT5-AA||3Di (frozen)",
            "embedding",
            preds / f"{split}_frozen_concat/contrasted_results.tsv",
        ),
        Method(
            "ProstT5-AA||3Di (frozen)",
            "embedding",
            preds / f"{split}_frozen_concat/contrasted_centroid_results.tsv",
            retrieval="centroid",
        ),
        Method("Foldseek", "structure", struct / f"foldseek_results_{lower}.tsv"),
        Method(
            "Foldseek (sensitive)",
            "structure",
            struct / f"foldseek_sensitive_results_{lower}.tsv",
        ),
        Method("Progres", "structure", struct / f"progres_results_{lower}.tsv"),
        Method("Foldclass", "structure", struct / f"foldclass_results_{lower}.tsv"),
        Method(
            "ContrasTED-AA",
            "embedding",
            preds / f"{split}_aa/contrasted_results.tsv",
        ),
        Method(
            "ContrasTED-AA",
            "embedding",
            preds / f"{split}_aa/contrasted_centroid_results.tsv",
            retrieval="centroid",
        ),
        Method(
            "ContrasTED-AA||3Di",
            "embedding",
            preds / f"{split}_concat/contrasted_results.tsv",
        ),
        Method(
            "ContrasTED-AA||3Di",
            "embedding",
            preds / f"{split}_concat/contrasted_centroid_results.tsv",
            retrieval="centroid",
        ),
        Method(
            "CATHe2-AA",
            "classifier",
            preds / f"{split}_cathe2_aa/contrasted_results.tsv",
            retrieval="softmax",
        ),
        Method(
            "CATHe2-AA||3Di",
            "classifier",
            preds / f"{split}_cathe2_concat/contrasted_results.tsv",
            retrieval="softmax",
        ),
    ]


def si_tm20_methods_for(
    split: str,
    *,
    preds_root: Path,
    eval_root: Path,
) -> list[Method]:
    """Retrieve-20 then TM-best (Foldclass protocol). SI only, not Table 1."""
    lower = split.lower()
    struct = Path(f"{eval_root}_structure")
    return [
        Method(
            "ContrasTED-AA||3Di",
            "embedding",
            preds_root / f"{split}_concat/contrasted_top20_tm.tsv",
            retrieval="top20-TM",
        ),
        Method(
            "Foldseek",
            "structure",
            struct / f"foldseek_top20_tm_{lower}.tsv",
            retrieval="top20-TM",
        ),
        Method(
            "Progres",
            "structure",
            struct / f"progres_top20_tm_{lower}.tsv",
            retrieval="top20-TM",
        ),
        Method(
            "Foldclass",
            "structure",
            struct / f"foldclass_top20_tm_{lower}.tsv",
            retrieval="top20-TM",
        ),
    ]


SI_TM20_LAYOUT: tuple[tuple[str, str, str], ...] = (
    ("ContrasTED-AA||3Di", "top20-TM", "ContrasTED-AA||3Di"),
    ("Foldseek", "top20-TM", "Foldseek"),
    ("Progres", "top20-TM", "Progres"),
    ("Foldclass", "top20-TM", "Foldclass"),
)


# Row order for the manuscript table. Grouping is by *what the method does*
# rather than by input type, so each frozen embedding sits directly above the
# contrastively projected version of itself (ProtT5 -> ProtTucker,
# ProstT5-AA -> ContrasTED-AA, ProstT5-AA||3Di -> ContrasTED-AA||3Di) and the
# projection delta can be read off adjacent groups.
LAYOUT: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "Sequence search",
        (
            ("MMseqs2", "1-NN", "MMseqs2"),
            ("TEDLH", "profile", "HH-suite3$^{\\dagger}$"),
        ),
    ),
    (
        "Structure search",
        (
            ("Foldseek", "1-NN", "Foldseek (default)$^{\\ddagger}$"),
            ("Foldseek (sensitive)", "1-NN", "Foldseek (sensitive)"),
            ("Progres", "1-NN", "Progres"),
            ("Foldclass", "1-NN", "Foldclass"),
        ),
    ),
    (
        "Frozen pLM embeddings",
        (
            ("ProtT5", "1-NN", "ProtT5"),
            ("ProstT5-AA (frozen)", "1-NN", "ProstT5-AA"),
            ("ProstT5-AA (frozen)", "centroid", ""),
            ("ProstT5-AA||3Di (frozen)", "1-NN", "ProstT5-AA||3Di"),
            ("ProstT5-AA||3Di (frozen)", "centroid", ""),
        ),
    ),
    (
        "Supervised ANN",
        (
            ("CATHe2-AA", "softmax", "CATHe2-AA$^{\\S}$"),
            ("CATHe2-AA||3Di", "softmax", "CATHe2-AA||3Di$^{\\S}$"),
        ),
    ),
    (
        "Contrastively projected embeddings",
        (
            ("ProtTucker", "1-NN", "ProtTucker"),
            ("ContrasTED-AA", "1-NN", "ContrasTED-AA"),
            ("ContrasTED-AA", "centroid", ""),
            ("ContrasTED-AA||3Di", "1-NN", "ContrasTED-AA||3Di"),
            ("ContrasTED-AA||3Di", "centroid", ""),
        ),
    ),
)

N_COLS = 2 + 2 * len(LEVELS)


def _index(table: pl.DataFrame) -> dict[tuple[str, str, str], dict]:
    return {
        (r["split"], r["method"], r["retrieval"]): r
        for r in table.iter_rows(named=True)
    }


def _tex(label: str) -> str:
    return label.replace("||", "$\\parallel$")


def write_latex(table: pl.DataFrame, path: Path) -> None:
    """Emit the manuscript table so no number is ever hand-typed.

    Splits run side by side as column groups rather than stacked, which halves
    the table height and puts the S20/S40 comparison the text makes on one row.
    Intervals are carried on H only -- the level every claim rests on -- because
    an interval in all eight numeric columns is unreadable at this width; the
    companion ``table1_full.tex`` keeps intervals at every level for the SI.
    """
    rows = _index(table)
    splits = ("S20", "S40")

    # Best value per (split, level), compared at display precision so genuine
    # ties are both marked rather than decided by float noise.
    best = {
        (split, lv): max(
            round(100 * r[f"acc_{lv}"], 1)
            for (s, _, _), r in rows.items()
            if s == split
        )
        for split in splits
        for lv in LEVELS
    }

    lines = [
        "% Generated by reproduce/tables/method_accuracy_table.py"
        " -- do not edit by hand.",
        # Ten columns at the default 6pt tabcolsep overflow \textwidth; the
        # \fill between column groups carries the visual separation instead.
        "\\setlength{\\tabcolsep}{3.5pt}%",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll rrrl rrrl@{}}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{S20 split ($n=712$)}"
        " & \\multicolumn{4}{c}{S40 split ($n=769$)} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
        "Method & Retrieval & C & A & T & H & C & A & T & H \\\\",
    ]
    for i, (group, specs) in enumerate(LAYOUT):
        # One rule under the header; groups after that are set off by space,
        # per booktabs' rule that horizontal lines are for major divisions only.
        lines.append("\\midrule" if i == 0 else "\\addlinespace[0.65em]")
        lines.append(f"\\multicolumn{{{N_COLS}}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\")
        for method, retrieval, label in specs:
            cells = []
            for split in splits:
                row = rows.get((split, method, retrieval))
                for lv in LEVELS:
                    if row is None:
                        cells.append("--")
                        continue
                    acc = round(100 * row[f"acc_{lv}"], 1)
                    cell = f"{acc:.1f}"
                    if acc >= best[split, lv]:
                        cell = f"\\textbf{{{cell}}}"
                    if lv == "H":
                        lo, hi = 100 * row["lo_H"], 100 * row["hi_H"]
                        cell += f"\\,{{\\tiny[{lo:.1f}--{hi:.1f}]}}"
                    cells.append(cell)
            name = f"\\hspace{{0.5em}}{_tex(label)}" if label else ""
            lines.append(f"{name} & {retrieval} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    path.write_text("\n".join(lines) + "\n")


# --- Compact main-text form (table1.tex) --------------------------
#
# Same rows and order as LAYOUT -- that stays the single source of truth -- but
# with S20/S40 collapsed into one paired cell per level, so the table fits the
# main text at six columns instead of ten. Intervals live in Supplementary
# Table S2 (``write_latex_full``). These three maps carry only what differs.

COMPACT_GROUPS = {
    "Sequence search": "Sequence",
    "Structure search": "Structure",
    "Frozen pLM embeddings": "Frozen embeddings",
    "Supervised ANN": "Supervised ANN",
    "Contrastively projected embeddings": "Contrastively projected",
}

COMPACT_MODES: dict[tuple[str, str], str] = {}

# Footnote markers the main-text caption defines but the SI table does not.
COMPACT_LABELS = {
    "ContrasTED-AA||3Di": "ContrasTED-AA||3Di$^{*}$",
}

COMPACT_N_COLS = 2 + len(LEVELS)


def render_latex_compact(table: pl.DataFrame) -> str:
    """Render the compact main-text Table 1 (``table1.tex``).

    Returns the text rather than writing it so the caller can diff against the
    file on disk: this table was hand-maintained for a long time, so it is
    verified before it is ever allowed to overwrite the live manuscript copy.
    """
    rows = _index(table)
    splits = ("S20", "S40")

    # Best per (split, level) at display precision, so genuine ties both bold.
    # Applied independently to each half of a paired cell.
    best = {
        (split, lv): max(
            round(100 * r[f"acc_{lv}"], 1)
            for (s, _, _), r in rows.items()
            if s == split
        )
        for split in splits
        for lv in LEVELS
    }

    lines = [
        "% Production CCL Table 1 (main text). Cells are S20 / S40."
        " Full CIs: Supplementary Table~S2.",
        "% Encoder: CATH+TED dualfilt CCL; lookup = CATH train only.",
        "\\setlength{\\tabcolsep}{4pt}%",
        "\\begin{tabular}{@{}llcccc@{}}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Accuracy (\\%; S20\\,/\\,S40)} \\\\",
        "\\cmidrule(lr){3-6}",
        "Method & Mode & C & A & T & H \\\\",
    ]
    for i, (group, specs) in enumerate(LAYOUT):
        lines.append("\\midrule" if i == 0 else "\\addlinespace[0.35em]")
        short = COMPACT_GROUPS[group]
        lines.append(
            f"\\multicolumn{{{COMPACT_N_COLS}}}{{@{{}}l}}{{\\textit{{{short}}}}} \\\\"
        )
        for method, retrieval, label in specs:
            cells = []
            for lv in LEVELS:
                halves = []
                for split in splits:
                    row = rows.get((split, method, retrieval))
                    if row is None:
                        halves.append("--")
                        continue
                    acc = round(100 * row[f"acc_{lv}"], 1)
                    half = f"{acc:.1f}"
                    if acc >= best[split, lv]:
                        half = f"\\textbf{{{half}}}"
                    halves.append(half)
                cells.append("\\,/\\,".join(halves))
            mode = COMPACT_MODES.get((method, retrieval), retrieval)
            name = _tex(COMPACT_LABELS.get(method, label)) if label else ""
            lines.append(f"\\quad {name} & {mode}")
            lines.append("  & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_latex_compact(table: pl.DataFrame, path: Path) -> None:
    path.write_text(render_latex_compact(table))


def render_latex_compact_s20(table: pl.DataFrame, n_query: int = 1028) -> str:
    """S20-only compact Table 1 for the S20 lock."""
    rows = _index(table)
    split = "S20"
    best = {
        lv: max(
            round(100 * r[f"acc_{lv}"], 1)
            for (s, _, _), r in rows.items()
            if s == split
        )
        for lv in LEVELS
    }
    lines = [
        "% Production CCL Table 1 (main text), CATH S20.",
        "% Encoder: CATH+TED S20 CCL; lookup = CATH train only.",
        "\\setlength{\\tabcolsep}{4pt}%",
        "\\begin{tabular}{@{}llcccc@{}}",
        "\\toprule",
        f" & & \\multicolumn{{4}}{{c}}{{Accuracy (\\%; S20 $n={n_query}$)}} \\\\",
        "\\cmidrule(lr){3-6}",
        "Method & Mode & C & A & T & H \\\\",
    ]
    for i, (group, specs) in enumerate(LAYOUT):
        lines.append("\\midrule" if i == 0 else "\\addlinespace[0.35em]")
        short = COMPACT_GROUPS[group]
        lines.append(
            f"\\multicolumn{{{COMPACT_N_COLS}}}{{@{{}}l}}{{\\textit{{{short}}}}} \\\\"
        )
        for method, retrieval, label in specs:
            cells = []
            row = rows.get((split, method, retrieval))
            for lv in LEVELS:
                if row is None:
                    cells.append("--")
                    continue
                acc = round(100 * row[f"acc_{lv}"], 1)
                cell = f"{acc:.1f}"
                if acc >= best[lv]:
                    cell = f"\\textbf{{{cell}}}"
                if lv == "H":
                    lo, hi = 100 * row["lo_H"], 100 * row["hi_H"]
                    cell += f"\\,{{\\tiny[{lo:.1f}--{hi:.1f}]}}"
                cells.append(cell)
            mode = COMPACT_MODES.get((method, retrieval), retrieval)
            name = _tex(COMPACT_LABELS.get(method, label)) if label else ""
            lines.append(f"\\quad {name} & {mode}")
            lines.append("  & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def render_latex_si_tm20(table: pl.DataFrame, n_query: int = 1028) -> str:
    """SI table: top-20 retrieval then TM-best, same protocol on four methods."""
    rows = _index(table)
    split = "S20"
    scored = [
        r
        for (s, _, retrieval), r in rows.items()
        if s == split and retrieval == "top20-TM"
    ]
    best = {
        lv: max((round(100 * r[f"acc_{lv}"], 1) for r in scored), default=0.0)
        for lv in LEVELS
    }
    lines = [
        "% SI: retrieve 20 neighbours, TM-align, assign the TM-best hit.",
        "% Same protocol for ContrasTED, Foldseek, Progres, and Foldclass.",
        "% Generated by reproduce/tables/method_accuracy_table.py -- do not edit.",
        "\\setlength{\\tabcolsep}{4pt}%",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        f" & \\multicolumn{{4}}{{c}}{{Accuracy (\\%; S20 $n={n_query}$)}} \\\\",
        "\\cmidrule(lr){2-5}",
        "Method & C & A & T & H \\\\",
        "\\midrule",
    ]
    for method, retrieval, label in SI_TM20_LAYOUT:
        row = rows.get((split, method, retrieval))
        cells = []
        for lv in LEVELS:
            if row is None:
                cells.append("--")
                continue
            acc = round(100 * row[f"acc_{lv}"], 1)
            cell = f"{acc:.1f}"
            if acc >= best[lv]:
                cell = f"\\textbf{{{cell}}}"
            if lv == "H":
                lo, hi = 100 * row["lo_H"], 100 * row["hi_H"]
                cell += f"\\,{{\\tiny[{lo:.1f}--{hi:.1f}]}}"
            cells.append(cell)
        lines.append(f"{_tex(label)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def check_latex_compact(table: pl.DataFrame, path: Path) -> bool:
    """Diff the rendered compact table against ``path``; True when identical."""
    rendered = render_latex_compact(table)
    if not path.exists():
        print(f"MISSING {path}")
        return False
    current = path.read_text()
    if rendered == current:
        print(f"OK {path} matches the generated table exactly")
        return True
    import difflib

    diff = difflib.unified_diff(
        current.splitlines(keepends=True),
        rendered.splitlines(keepends=True),
        fromfile=f"{path} (on disk)",
        tofile="generated",
    )
    print("".join(diff), end="")
    return False


def _acc_ci_cell(acc: float, lo: float, hi: float) -> str:
    """Stacked Acc / [CI] cell: point estimate above, interval below."""
    return (
        "\\begin{tabular}{@{}c@{}}"
        f"{100 * acc:.1f}\\\\[-0.15em]"
        f"{{\\footnotesize[{100 * lo:.1f}--{100 * hi:.1f}]}}"
        "\\end{tabular}"
    )


def _split_n_queries(table: pl.DataFrame, split: str) -> int:
    values = (
        table.filter(pl.col("split") == split)["n_queries"].to_list()
    )
    if not values:
        raise ValueError(f"no queries found for {split}")
    return max(values)


def _full_table_rows(table: pl.DataFrame) -> list[str]:
    """SI Table S2 body: stacked Acc/[CI], grouped like main-text Table 1."""
    rows = _index(table)
    present = [split for split in ("S20", "S40") if split in table["split"].to_list()]
    lines: list[str] = []
    for si, split in enumerate(present):
        if si:
            # Extra space on the preceding \\, then midrule — never
            # \\addlinespace before \\multicolumn (Misplaced \\omit).
            if lines:
                lines[-1] = lines[-1].rstrip() + "[0.6em]"
            lines.append("\\midrule")
        n_query = _split_n_queries(table, split)
        lines.append(
            f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{split} split "
            f"($n={n_query}$)}}}} \\\\"
        )
        for gi, (group, specs) in enumerate(LAYOUT):
            if gi and lines:
                lines[-1] = lines[-1].rstrip() + "[0.4em]"
            short = COMPACT_GROUPS[group]
            lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{short}}}}} \\\\")
            for method, retrieval, label in specs:
                row = rows.get((split, method, retrieval))
                if row is None:
                    continue
                cells = [
                    _acc_ci_cell(row[f"acc_{lv}"], row[f"lo_{lv}"], row[f"hi_{lv}"])
                    for lv in LEVELS
                ]
                display = label
                if method == "ContrasTED-AA||3Di" and label:
                    display = f"{label} (mean)"
                name = _tex(display) if display else ""
                name = f"\\hspace{{0.75em}}{name}" if name else ""
                lines.append(f"{name} & {retrieval} & " + " & ".join(cells) + " \\\\")
    return lines


def write_latex_full(table: pl.DataFrame, path: Path) -> None:
    """Supplementary companion: every level keeps its interval.

    Stacked Acc / [CI] cells stay narrow enough for SI ``\\small``. Method
    groups match main-text Table 1. Also writes ``table1_full_body.tex`` for
    the SI ``longtable``.
    """
    body = _full_table_rows(table)
    lines = [
        "% Generated by reproduce/tables/method_accuracy_table.py"
        " -- do not edit by hand.",
        "% Stacked Acc / [CI]; method groups match main-text Table 1.",
        "\\setlength{\\tabcolsep}{5pt}%",
        "\\renewcommand{\\arraystretch}{1.1}%",
        "\\begin{tabular}{@{}llcccc@{}}",
        "\\toprule",
        "Method & Mode & C & A & T & H \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    path.write_text("\n".join(lines) + "\n")
    body_path = path.with_name("table1_full_body.tex")
    body_path.write_text(
        "% Body rows for longtable S2 (header lives in contrasted-supplementary.tex).\n"
        "% Generated by reproduce/tables/method_accuracy_table.py"
        " -- do not edit by hand.\n"
        "% Stacked Acc / [CI]; method groups match main-text Table 1.\n"
        + "\n".join(body)
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/cath_s20/table1"),
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument(
        "--production-audit",
        type=Path,
        default=Path(
            "outputs/cath_s20/table1/complete_store_checkpoint_audit.json"
        ),
    )
    parser.add_argument(
        "--emit-compact",
        type=Path,
        help="Write the compact main-text Table 1 (table1.tex) here.",
    )
    parser.add_argument(
        "--check-compact",
        type=Path,
        help=(
            "Diff the compact main-text Table 1 against this file and exit "
            "non-zero on any difference. Does not write."
        ),
    )
    parser.add_argument(
        "--splits",
        default="S20",
        help="Comma-separated splits to score (default S20).",
    )
    parser.add_argument(
        "--preds-root",
        type=Path,
        default=Path("outputs/cath_s20/table1_preds"),
        help="Override table1_preds root (default S20).",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path(
            "outputs/cath_s20/classification_accuracy"
            "/cath_s20_split_ccl_concat"
        ),
        help="Override cath_<split>_split_ccl_concat eval directory.",
    )
    parser.add_argument("--s20-n-query", type=int, default=1028)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = tuple(item.strip() for item in args.splits.split(",") if item.strip())
    preds_root = args.preds_root
    if preds_root is not None and not preds_root.is_absolute():
        preds_root = args.project_root / preds_root
    eval_root = args.eval_root
    if eval_root is not None and not eval_root.is_absolute():
        eval_root = args.project_root / eval_root

    table_preds = preds_root or (
        args.project_root / "outputs/classification_accuracy/table1_preds"
    )
    frames: list[pl.DataFrame] = []
    for split in splits:
        roster_path = table_preds / f"{split}_concat/contrasted_results.tsv"
        if not roster_path.exists():
            frozen = table_preds / f"{split}_frozen_concat/contrasted_results.tsv"
            roster_path = frozen if frozen.exists() else roster_path
        roster = pl.read_csv(roster_path, separator="\t").select(
            ["query_id", "true_sf"]
        )
        logger.info("%s roster: %d queries from %s", split, roster.height, roster_path)

        rows = []
        for method in methods_for(
            split,
            args.project_root,
            preds_root=preds_root,
            eval_root=eval_root,
        ):
            if not method.path.exists():
                logger.warning("missing %s (%s)", method.label, method.path)
                continue
            row = evaluate(method, roster, args.bootstrap, args.seed)
            row["split"] = split
            rows.append(row)
        if not rows:
            logger.warning("no methods scored for %s", split)
            continue
        frames.append(pl.DataFrame(rows))

    if not frames:
        raise SystemExit("no Table 1 prediction files were found")
    table = pl.concat(frames, how="diagonal_relaxed")
    audit_path = args.production_audit
    if not audit_path.is_absolute():
        audit_path = args.project_root / audit_path
    table = apply_production_multiseed_summary(table, audit_path)
    tsv = args.output_dir / "table1.tsv"
    table.write_csv(tsv, separator="\t")
    (args.output_dir / "table1.json").write_text(json.dumps(table.to_dicts(), indent=2))

    for split in splits:
        print(f"\n=== {split} ===")
        print(
            f"{'method':26s} {'retrieval':10s} "
            + " ".join(f"{lv:>18s}" for lv in LEVELS)
        )
        for row in table.filter(pl.col("split") == split).iter_rows(named=True):
            cells = " ".join(
                f"{100 * row[f'acc_{lv}']:6.2f} "
                f"[{100 * row[f'lo_{lv}']:.1f},{100 * row[f'hi_{lv}']:.1f}]"
                for lv in LEVELS
            )
            print(f"{row['method']:26s} {row['retrieval']:10s} {cells}")
    if splits == ("S20",):
        (args.output_dir / "table1.tex").write_text(
            render_latex_compact_s20(table, n_query=args.s20_n_query)
        )
        write_latex_full(table, args.output_dir / "table1_full.tex")
    else:
        write_latex(table, args.output_dir / "table1.tex")
        write_latex_full(table, args.output_dir / "table1_full.tex")
    logger.info("wrote %s", tsv)

    if "S20" in splits:
        if eval_root is None:
            eval_root = (
                args.project_root
                / "outputs/classification_accuracy/cath_s20_split_ccl_concat"
            )
        roster_path = table_preds / "S20_concat/contrasted_results.tsv"
        if not roster_path.exists():
            frozen = table_preds / "S20_frozen_concat/contrasted_results.tsv"
            roster_path = frozen if frozen.exists() else roster_path
        if roster_path.exists():
            roster = pl.read_csv(roster_path, separator="\t").select(
                ["query_id", "true_sf"]
            )
            si_rows = []
            for method in si_tm20_methods_for(
                "S20", preds_root=table_preds, eval_root=eval_root
            ):
                if not method.path.exists():
                    logger.debug("missing SI TM20 %s (%s)", method.label, method.path)
                    continue
                row = evaluate(method, roster, args.bootstrap, args.seed)
                row["split"] = "S20"
                si_rows.append(row)
            if si_rows:
                si_table = pl.DataFrame(si_rows)
                si_tsv = args.output_dir / "si_tm20.tsv"
                si_table.write_csv(si_tsv, separator="\t")
                (args.output_dir / "si_tm20.tex").write_text(
                    render_latex_si_tm20(si_table, n_query=args.s20_n_query)
                )
                logger.info("wrote %s", si_tsv)
                print("\n=== S20 SI top20-TM ===")
                for row in si_table.iter_rows(named=True):
                    print(
                        f"{row['method']:26s} {row['retrieval']:10s} "
                        f"{100 * row['acc_H']:6.2f} "
                        f"[{100 * row['lo_H']:.1f},{100 * row['hi_H']:.1f}]"
                    )

    if args.emit_compact:
        if splits == ("S20",):
            args.emit_compact.write_text(
                render_latex_compact_s20(table, n_query=args.s20_n_query)
            )
        else:
            write_latex_compact(table, args.emit_compact)
        write_latex_full(table, args.emit_compact.with_name("table1_full.tex"))
        logger.info("wrote %s", args.emit_compact)
    if args.check_compact and not check_latex_compact(table, args.check_compact):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
