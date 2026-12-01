#!/usr/bin/env python3
"""Build the manuscript's 1-NN classification table on the locked CATH S20 split.

The full benchmark table supplies the method rows. CATH-only ContrasTED rows
average per-query correctness across seeds 40–42 before bootstrapping. The
TM-Vec rows use cosine 1-NN predictions from the deposited methods.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from reproduce.tables.method_accuracy_table import LEVELS, bootstrap_ci, cath_level

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "outputs/tables"
CONTRASTED_ROW = "\\quad ContrasTED-AA$\\parallel$3Di$^{*}$ & 1-NN"
CATH_ONLY_LABEL = "\\quad ContrasTED-AA$\\parallel$3Di, CATH only$^{\\P}$ & 1-NN"
AA_ROW = "\\quad ContrasTED-AA & 1-NN"
AA_CATH_ONLY_LABEL = "\\quad ContrasTED-AA, CATH only$^{\\|}$ & 1-NN"
METHOD_PREDICTIONS = ROOT / "outputs/analysis/reference_evidence/benchmark_controls/method_predictions"
TMVEC_ROWS = (
    ("tm_vec_cath_model_large", "TM-Vec, CATH model$^{\\#}$"),
    ("tm_vec_swiss_model_large", "TM-Vec, SWISS-MODEL model$^{\\#}$"),
)


def prediction_row(
    label: str, predictions: list[Path], n_replicates: int, seed: int
) -> str:
    """One table row; with several files, per-query correctness is averaged over them."""
    frames = [pl.read_csv(path, separator="\t") for path in predictions]
    rng = np.random.default_rng(seed)
    cells = []
    for level in LEVELS:
        hits = np.mean(
            [
                [
                    cath_level(t, level) == cath_level(p, level)
                    for t, p in zip(
                        f["true_sf"].to_list(), f["predicted_sf"].to_list(), strict=True
                    )
                ]
                for f in frames
            ],
            axis=0,
        )
        acc = 100 * hits.mean()
        if level == LEVELS[-1]:
            lo, hi = bootstrap_ci(hits, n_replicates, rng)
            cells.append(f"{acc:.1f}\\,{{\\tiny[{100 * lo:.1f}--{100 * hi:.1f}]}}")
        else:
            bootstrap_ci(hits, n_replicates, rng)  # keep the RNG stream aligned
            cells.append(f"{acc:.1f}")
    return f"{label}\n  & " + " & ".join(cells) + " \\\\\n"


def cath_only_row(predictions: list[Path], n_replicates: int, seed: int) -> str:
    return prediction_row(CATH_ONLY_LABEL, predictions, n_replicates, seed)


# Footnote symbols in top-to-bottom reading order (review.md m6, 2026-11-15).
# Old symbols come from table1.tex and this script; the caption in contrasted-article.tex uses the new ones.
FOOTNOTE_REMAP = {
    "$^{\\dagger}$": "$^{*}$",  # HH-suite3
    "$^{\\ddagger}$": "$^{\\dagger}$",  # Foldseek default
    "$^{\\#}$": "$^{\\ddagger}$",  # TM-Vec
    "$^{\\S}$": "$^{\\S}$",  # CATHe2
    "$^{\\|}$": "$^{\\|}$",  # ContrasTED-AA, CATH only
    "$^{\\P}$": "$^{\\P}$",  # ContrasTED-AA||3Di, CATH only
    "$^{*}$": "$^{\\#}$",  # ContrasTED-AA||3Di
}


def remap_footnotes(text: str) -> str:
    """Swap footnote symbols simultaneously via placeholders."""
    for i, old in enumerate(FOOTNOTE_REMAP):
        text = text.replace(old, f"@@FN{i}@@")
    for i, new in enumerate(FOOTNOTE_REMAP.values()):
        text = text.replace(f"@@FN{i}@@", new)
    return text


def require(path: Path) -> None:
    """Stop rather than write a table with rows missing."""
    if not path.exists():
        raise FileNotFoundError(f"Table 1 input not found: {path}")


def tmvec_block(n_replicates: int, seed: int) -> list[str]:
    """TM-Vec rows (cosine 1-NN) as a table group."""
    rows = []
    for model, label in TMVEC_ROWS:
        path = METHOD_PREDICTIONS / "tmvec_pred" / f"{model}_cosine.tsv"
        require(path)
        rows.append(
            prediction_row(f"\\quad {label} & 1-NN", [path], n_replicates, seed)
        )
    return [
        "\\addlinespace[0.35em]\n",
        "\\multicolumn{6}{@{}l}{\\textit{Structure-similarity prediction}} \\\\\n",
        *rows,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "reproduce/data/table_inputs/all_classification_methods.tex")
    parser.add_argument(
        "--cath-only",
        type=Path,
        default=ROOT
        / "outputs/cath_s20/table1_preds/S20_cath_only/contrasted_results.tsv",
    )
    parser.add_argument("--output", type=Path, default=GENERATED / "table_1_classification.tex")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260806)
    args = parser.parse_args()

    lines = args.table.read_text().splitlines(keepends=True)
    kept: list[str] = []
    skip_next = False
    aa_seed_files = [
        METHOD_PREDICTIONS / f"aa_cath_only_seed{seed}.tsv" for seed in (40, 41, 42)
    ]
    # CATH-only AA||3Di row: per-query correctness averaged over seeds 40-42 (matched CCL runs,
    # Supplementary Table 4), as for the CATH-only AA row; falls back to the single seed-40 file.
    ccl_seed_files = [
        ROOT / f"outputs/cath_s20/loss_ablation/ccl/seed_{seed}/scores/contrasted_results.tsv"
        for seed in (40, 41, 42)
    ]
    for path in [*aa_seed_files, *ccl_seed_files]:
        require(path)
    cath_only_files = ccl_seed_files
    tmvec = tmvec_block(args.bootstrap, args.seed)
    for i, line in enumerate(lines):
        if skip_next:
            skip_next = False
            continue
        if line.strip().endswith("& centroid"):
            skip_next = True
            continue
        if (
            tmvec
            and line.startswith("\\addlinespace")
            and i + 1 < len(lines)
            and "Supervised ANN" in lines[i + 1]
        ):
            kept.extend(tmvec)
        if line.startswith(AA_ROW):
            kept.append(
                prediction_row(
                    AA_CATH_ONLY_LABEL, aa_seed_files, args.bootstrap, args.seed
                )
            )
        if line.startswith(CONTRASTED_ROW):
            kept.append(cath_only_row(cath_only_files, args.bootstrap, args.seed))
        kept.append(line.replace("$n=1028$", "$n=1{,}028$"))
    if not any(line.startswith(CATH_ONLY_LABEL) for line in kept):
        raise ValueError("ContrasTED row not found; table layout changed")
    kept.insert(0, "% Generated by reproduce/tables/table_1_classification.py from table1.tex.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(remap_footnotes("".join(kept)))
    print(args.output)


if __name__ == "__main__":
    main()
