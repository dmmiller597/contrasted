"""Rename the folders and files of an earlier ContrasTED data bundle to the public layout, in place."""

import argparse
from pathlib import Path

# Each entry gives the old directory, its public location and any renamed children.
DIRECTORIES = {
    "natcomms_figures_2026-10-29": (
        "analysis/reference_evidence",
        {
            "ws_a_homology_evidence": "within_fold_homology",
            "ws_b_ted_precision": "ted_precision",
            "ws_d_novelty_landscape": "pfam_coverage",
            "ws_g_fig3_calibration": "calibration",
            "ws_h_submission": "benchmark_controls",
            "ws_i_review2": "validation_controls",
        },
    ),
    "natcomms_v2": ("analysis/sequence_structure", {}),
    "natcomms_v3": (
        "analysis/annotation_gains",
        {
            "ws1": "original_baseline",
            "ws1_v11": "ted_v1_1",
        },
    ),
    "natcomms_v4": (
        "analysis/assignment_quality",
        {
            "e8_benchmark_evidence_classes": "benchmark_evidence",
        },
    ),
    "natcomms_v6": ("analysis/model_evaluation", {}),
    "natcomms_v7": (
        "analysis/functional_evidence",
        {
            "e1b": "functional_sites",
            "e1b_act": "active_sites",
            "e2": "assignment_tiers",
            "e5": "variants",
            "e5_burial_full": "variant_burial",
            "e6": "first_assignments",
            "e10": "sequence_detectability",
            "e11": "enzyme_classes",
            "e12_case": "usb1_example",
        },
    ),
    "natcomms_v9": ("analysis/superfamily_discovery", {}),
    "natcomms_v10": ("analysis/fold_statistics", {}),
    "natcomms_v11": ("analysis/family_annotations", {}),
    "natcomms_v12": ("analysis/domain_architectures", {}),
    "natcomms_v13": ("analysis/structure_images", {}),
    "natcomms_v15": (
        "analysis/superfamily_validation",
        {
            "e1": "conserved_sites",
            "e2": "fold_matches",
            "e3": "human_variants",
            "e4": "ecod_homology",
        },
    ),
    "fig1_assets": ("figure_assets/overview", {}),
}

# Files and folders inside the public directories that were named after draft figure numbers
# or internal analysis codes. Applied in order, after DIRECTORIES.
RENAMES = [
    ("analysis/annotation_gains/fig1/label_sets.tsv", "analysis/annotation_gains/label_sets.tsv"),
    ("analysis/annotation_gains/fig3/fig3a_globular_tally_v11.tsv", "analysis/annotation_gains/globular_tally.tsv"),
    ("analysis/annotation_gains/fig3/midnight_edge", "analysis/annotation_gains/structure_pair_candidates"),
    ("analysis/sequence_structure/fig2", "analysis/sequence_structure/benchmark_summaries"),
    ("analysis/sequence_structure/benchmark_summaries/nc2_fig2a_source.tsv", "analysis/sequence_structure/benchmark_summaries/method_accuracy.tsv"),
    ("analysis/sequence_structure/benchmark_summaries/nc2_fig2b_source.tsv", "analysis/sequence_structure/benchmark_summaries/quartile_accuracy_source.tsv"),
    ("analysis/sequence_structure/benchmark_summaries/nc2_fig2d_source.tsv", "analysis/sequence_structure/benchmark_summaries/homology_auc_by_tm.tsv"),
    ("analysis/sequence_structure/benchmark_summaries/nc2_fig2f_source.tsv", "analysis/sequence_structure/benchmark_summaries/held_out_recall.tsv"),
    ("analysis/sequence_structure/midnight", "analysis/sequence_structure/midnight_zone"),
    ("analysis/assignment_quality/fig3e", "analysis/assignment_quality/structure_examples"),
    ("analysis/assignment_quality/e6_fig3e_candidates", "analysis/assignment_quality/structure_example_candidates"),
    ("analysis/family_annotations/fig5_exemplars", "analysis/family_annotations/exemplar_structures"),
    ("analysis/structure_images/renders/fig5", "analysis/structure_images/unclassified_pool"),
    ("analysis/superfamily_validation/renders/fig6_cards_B", "analysis/superfamily_validation/structure_cards"),
    ("analysis/superfamily_validation/verify/v1_e2", "analysis/superfamily_validation/symmetric_folds"),
    ("analysis/superfamily_validation/symmetric_folds/v1_e2_summary.json", "analysis/superfamily_validation/symmetric_folds/summary.json"),
    ("analysis/superfamily_validation/verify/v2_s20", "analysis/superfamily_validation/s20_cath_only"),
    ("analysis/superfamily_validation/s20_cath_only/v2_s20_summary.json", "analysis/superfamily_validation/s20_cath_only/summary.json"),
    ("analysis/superfamily_validation/verify/v3_pfam_g2989", "analysis/superfamily_validation/pfam_merge_g2989"),
    ("analysis/superfamily_validation/pfam_merge_g2989/v3_pfam_g2989_summary.json", "analysis/superfamily_validation/pfam_merge_g2989/summary.json"),
    ("analysis/superfamily_validation/human_variants/renders_v15", "analysis/superfamily_validation/human_variants/renders"),
    ("analysis/superfamily_validation/e4_candidates_raw.tsv", "analysis/superfamily_validation/ecod_candidates_raw.tsv"),
    ("analysis/superfamily_validation/optionA_census.json", "analysis/superfamily_validation/domain_census.json"),
    ("analysis/reference_evidence/benchmark_controls/h2", "analysis/reference_evidence/benchmark_controls/foldseek_deployed_gate"),
    ("analysis/reference_evidence/validation_controls/i3", "analysis/reference_evidence/validation_controls/matched_recall"),
    ("analysis/reference_evidence/calibration/g1_operating_curves", "analysis/reference_evidence/calibration/operating_curves"),
    ("analysis/model_evaluation/fig2a_quartiles.tsv", "analysis/model_evaluation/identity_quartiles.tsv"),
    ("analysis/model_evaluation/fig2b_bins.json", "analysis/model_evaluation/homology_auc_by_tm.json"),
    ("analysis/domain_architectures/fig6_pairs.tsv", "analysis/domain_architectures/closest_cath_matches.tsv"),
    ("analysis/functional_evidence/e3_error_budget.tsv", "analysis/functional_evidence/error_budget.tsv"),
]


def migrate(outputs: Path) -> int:
    """Preflight every destination, then rename directories without copying data."""
    if not outputs.is_dir():
        raise ValueError(f"Missing outputs directory: {outputs}")
    moves = []
    for old, (new, children) in DIRECTORIES.items():
        source, target = outputs / old, outputs / new
        for path in (source, target, target.parent):
            if path.is_symlink():
                raise ValueError(f"Directory is a symlink: {path}")
            if path.exists() and not path.is_dir():
                raise ValueError(f"Expected a directory: {path}")
        if source.exists() and target.exists():
            raise ValueError(f"Both {source} and {target} exist")
        current = source if source.exists() else target
        if new == "analysis/reference_evidence":
            controls = current / "ws_h_submission"
            if not controls.exists():
                controls = current / "benchmark_controls"
            old_predictions = controls / "h5_review"
            if old_predictions.exists():
                predictions = controls / "method_predictions"
                if (
                    controls.is_symlink()
                    or old_predictions.is_symlink()
                    or not old_predictions.is_dir()
                    or predictions.exists()
                    or predictions.is_symlink()
                ):
                    raise ValueError(
                        f"Cannot rename {old_predictions} to {predictions}"
                    )
                moves.append((old_predictions, predictions))
        for name, renamed in children.items():
            child, destination = current / name, current / renamed
            if child.is_symlink() or destination.is_symlink():
                raise ValueError(f"Unexpected symlink under {current}")
            if child.exists():
                if not child.is_dir() or destination.exists():
                    raise ValueError(f"Cannot rename {child} to {destination}")
                moves.append((child, destination))
        if source.exists():
            moves.append((source, target))
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    return len(moves) + rename_paths(outputs)


def rename_paths(outputs: Path) -> int:
    """Apply RENAMES, then remove folders the renames left empty."""
    for old, new in RENAMES:
        if (outputs / old).exists() and (outputs / new).exists():
            raise ValueError(f"Both {outputs / old} and {outputs / new} exist")
    count = 0
    for old, new in RENAMES:
        source, target = outputs / old, outputs / new
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink: {source}")
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            count += 1
    for old, _ in RENAMES:
        for parent in (outputs / old).parents:
            if parent == outputs or not parent.is_dir() or any(parent.iterdir()):
                break
            parent.rmdir()
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, nargs="?", default=Path("outputs"))
    args = parser.parse_args()
    try:
        count = migrate(args.outputs)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Renamed {count} paths under {args.outputs}")
