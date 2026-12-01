#!/usr/bin/env python3
"""Stage the compact local Zenodo bundle, Source Data archive, and SHA-256 manifest.

Run from the repository root:
    python reproduce/release/stage_zenodo_bundle.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT / "outputs/release/zenodo"

# Model checkpoints & projection heads (all canonical S20 + H50 weights)
MODEL_FILES = [
    "checkpoints/cath_s95_index.pt",
    "checkpoints/REGISTRY.json",
    "checkpoints/production/PROVENANCE.txt",
    "checkpoints/production/aa3di_s20_seed40.ckpt",
    "checkpoints/production/aa3di_s20_seed40_head.pt",
    "checkpoints/production/aa3di_s20_seed41.ckpt",
    "checkpoints/production/aa3di_s20_seed41_head.pt",
    "checkpoints/production/aa3di_s20_seed42.ckpt",
    "checkpoints/production/aa3di_s20_seed42_head.pt",
    "checkpoints/production/aa_s20_seed40.ckpt",
    "checkpoints/production/aa_s20_seed40_head.pt",
    "checkpoints/held_out_superfamilies/PROVENANCE.txt",
    "checkpoints/held_out_superfamilies/aa3di_s20_seed40.ckpt",
    "checkpoints/held_out_superfamilies/aa3di_s20_seed40_head.pt",
]

# Benchmark splits & predictions (excludes raw 2 GB h50/data/train.fasta)
BENCHMARK_DIRS = [
    "data/cath_s20_split",
    "outputs/cath_s20/table1_preds",
    "outputs/cath_s20/table1",
    "outputs/cath_s20/embedding_quality",
    "outputs/cath_s20/figure3_operating_points",
    "outputs/cath_s20/homcheck_rule",
    "outputs/cath_s20/loss_ablation",
    "outputs/cath_s20/ted_deploy",
    "outputs/cath_s20/h50/ood",
    "outputs/cath_s20/calibration",
]

BENCHMARK_FILES = [
    "outputs/cath_s20/component_ablation.tsv",
    "outputs/output_dim_sweep_s20/accuracy_vs_output_dim.tsv",
    "data/cath-domain-sf-list-c123-v4_4.txt",
]

# Minimal curated intermediate tables/renders required by reproduce/figures & reproduce/tables
REPRODUCE_INPUT_PATHS = [
    "outputs/figure_assets/overview",
    "outputs/analysis/superfamily_validation",
    "outputs/analysis/domain_architectures/closest_cath_matches.tsv",
    "outputs/analysis/domain_architectures/g830_arch.json",
    "outputs/analysis/domain_architectures/g1429_arch.json",
    "outputs/analysis/structure_images/unclassified_pool",
    "outputs/analysis/family_annotations/group_tiers.tsv",
    "outputs/analysis/family_annotations/pfam_units.tsv",
    "outputs/analysis/family_annotations/conservation_tasks.tsv",
    "outputs/analysis/family_annotations/conservation_task_defs.parquet",
    "outputs/analysis/family_annotations/pfam_links.tsv",
    "outputs/analysis/family_annotations/examples",
    "outputs/analysis/family_annotations/exemplar_structures",
    "outputs/analysis/superfamily_discovery/sankey_crosstab.tsv",
    "outputs/analysis/superfamily_discovery/pool_outcomes.tsv",
    "outputs/analysis/superfamily_discovery/ted_sf_agreement.tsv",
    "outputs/analysis/superfamily_discovery/fig_data.json",
    "outputs/analysis/superfamily_discovery/purity.json",
    "outputs/analysis/superfamily_discovery/sf_equivalents.tsv",
    "outputs/analysis/superfamily_discovery/group_kingdoms.tsv",
    "outputs/analysis/superfamily_discovery/groups_scatter.tsv",
    "outputs/analysis/superfamily_discovery/paper_numbers.json",
    "outputs/analysis/superfamily_discovery/tseed_precedent.json",
    "outputs/analysis/superfamily_discovery/universe_partition.tsv",
    "outputs/analysis/superfamily_discovery/supplement/data",
    "outputs/analysis/fold_statistics/fail_breakdown.json",
    "outputs/analysis/fold_statistics/rossmann_stats.json",
    "outputs/analysis/functional_evidence/functional_sites",
    "outputs/analysis/functional_evidence/active_sites",
    "outputs/analysis/functional_evidence/assignment_tiers",
    "outputs/analysis/functional_evidence/error_budget.tsv",
    "outputs/analysis/functional_evidence/variants",
    "outputs/analysis/functional_evidence/variant_burial",
    "outputs/analysis/functional_evidence/first_assignments",
    "outputs/analysis/functional_evidence/sequence_detectability",
    "outputs/analysis/functional_evidence/enzyme_classes",
    "outputs/analysis/functional_evidence/usb1_example",
    "outputs/analysis/model_evaluation/conformal",
    "outputs/analysis/model_evaluation/identity_quartiles.tsv",
    "outputs/analysis/model_evaluation/homology_auc_by_tm.json",
    "outputs/analysis/model_evaluation/sf_counts_v11.tsv",
    "outputs/analysis/model_evaluation/t_only_by_topology_v11.tsv",
    "outputs/analysis/model_evaluation/umap_top8_ted_sample_big.npz",
    "outputs/analysis/model_evaluation/umap_top8_xy.npy",
    "outputs/analysis/model_evaluation/groups_bucket_counts.tsv",
    "outputs/analysis/model_evaluation/species_coverage_v11.tsv",
    "outputs/analysis/model_evaluation/ntd_species_v11.tsv",
    "outputs/analysis/model_evaluation/nsse_hist.tsv",
    "outputs/analysis/model_evaluation/speed_benchmark.json",
    "outputs/analysis/assignment_quality/benchmark_evidence",
    "outputs/analysis/assignment_quality/structure_examples",
    "outputs/analysis/annotation_gains/original_baseline",
    "outputs/analysis/annotation_gains/ted_v1_1",
    "outputs/analysis/annotation_gains/label_sets.tsv",
    "outputs/analysis/annotation_gains/globular_tally.tsv",
    "outputs/analysis/sequence_structure/midnight_zone/pairs_annotated.tsv",
    "outputs/analysis/sequence_structure/benchmark_summaries",
    "outputs/analysis/reference_evidence/within_fold_homology/a1_summary.json",
    "outputs/analysis/reference_evidence/ted_precision/data/inventory.json",
    "outputs/analysis/reference_evidence/pfam_coverage/inputs/pfam_names.tsv",
    "outputs/analysis/reference_evidence/calibration/operating_curves",
    "outputs/analysis/reference_evidence/benchmark_controls/foldseek_deployed_gate",
    "outputs/analysis/reference_evidence/benchmark_controls/method_predictions",
    "outputs/analysis/reference_evidence/validation_controls/matched_recall/i3_summary.json",
]

SOURCE_DATA_FILES = [
    ("outputs/figures/figure_1_overview_panels_cde_source.tsv", "Fig1_source_data.tsv"),
    ("outputs/figures/figure_2_benchmark_source.tsv", "Fig2_source_data.tsv"),
    ("outputs/figures/figure_3_assignment_evidence_source.tsv", "Fig3_source_data.tsv"),
    ("outputs/figures/figure_4_functional_annotations_source.tsv", "Fig4_source_data.tsv"),
    ("outputs/figures/figure_5_unclassified_domains_source.tsv", "Fig5_source_data.tsv"),
    ("outputs/figures/figure_6_novel_superfamilies_source.tsv", "Fig6_source_data.tsv"),
    ("outputs/figures/supplementary_figure_5_operating_points_source.tsv", "SFig5_benchmark_source_data.tsv"),
    ("outputs/cath_s20/table1/table1.tsv", "Table1_s20_benchmark.tsv"),
    ("outputs/tables/supplementary_data_1.tsv", "SupplementaryData1_putative_novel_superfamilies.tsv"),
]


_EXCLUDED_REL_FILES = {
    "ecod_homology/tir/render.py",
    "ecod_homology/tir/tir_query_analogue.png",
    "ecod_homology/tir/tir_query_homologue.png",
    "tir/render.py",
    "tir/tir_query_analogue.png",
    "tir/tir_query_homologue.png",
}


def _is_draft_artifact(path: Path) -> bool:
    """Return True for temporary/draft files that should not ship in Zenodo."""
    name = path.name
    if name == ".DS_Store" or "__pycache__" in path.parts:
        return True
    if name.startswith("tmp_") and name.endswith(".png"):
        return True
    if name.startswith("contact_sheet") and name.endswith(".png"):
        return True
    posix = path.as_posix()
    return any(posix.endswith(suffix) for suffix in _EXCLUDED_REL_FILES)


def copy_entry(src: Path, dst: Path) -> int:
    """Copy file or directory; return number of files copied."""
    if not src.exists():
        return 0
    if src.is_file():
        if _is_draft_artifact(src):
            return 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    count = 0
    for f in src.rglob("*"):
        if f.is_file() and not _is_draft_artifact(f):
            rel = f.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
            count += 1
    return count


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human_size(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0:
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGING)
    parser.add_argument("--clean", action="store_true", help="Replace the default staging tree.")
    args = parser.parse_args()
    if args.output.is_symlink():
        parser.error("Choose a staging path that is not a symlink.")
    staging = args.output.resolve()
    if args.clean and staging != STAGING.resolve():
        parser.error("--clean applies only to the default staging tree; choose a fresh --output.")
    if staging.exists() and not args.clean:
        parser.error(f"{staging} already exists. Use a fresh --output or --clean.")
    registry = json.loads((ROOT / "src/contrasted/registry.json").read_text())
    canonical = (
        ROOT / "checkpoints/production" / registry["default_head"],
        ROOT / "checkpoints" / registry["default_index"],
    )
    for model_path in canonical:
        digest = registry["files"][model_path.name]["sha256"]
        if not model_path.is_file() or sha256_file(model_path) != digest:
            parser.error(f"Missing or invalid canonical artifact: {model_path}")
    for rel, _ in SOURCE_DATA_FILES:
        if not (ROOT / rel).is_file():
            parser.error(f"Missing Source Data: {rel}. Run the figure and table drivers first.")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    missing: list[str] = []

    # 1. Models
    optional_models = ("checkpoints/cath_s20_centroids.pt",)
    for rel in MODEL_FILES + [p for p in optional_models if (ROOT / p).is_file()]:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = staging / "models" / Path(rel).relative_to("checkpoints")
        copy_entry(src, dst)

    # 2. Benchmarks
    for rel in BENCHMARK_DIRS + BENCHMARK_FILES:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = staging / "benchmarks" / rel
        copy_entry(src, dst)

    train_ids = ROOT / "data/ted_s40_train_ids.txt.gz"
    if train_ids.exists():
        copy_entry(train_ids, staging / "benchmarks" / train_ids.name)
    else:
        missing.append(str(train_ids.relative_to(ROOT)))

    # 3. Curated reproduce_inputs
    for rel in REPRODUCE_INPUT_PATHS:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = staging / "reproduce_inputs" / rel
        copy_entry(src, dst)

    # 4. Source Data zip + SupplementaryData1
    sd_dir = staging / "source_data"
    sd_dir.mkdir(parents=True, exist_ok=True)
    zip_path = sd_dir / "Source_Data_NatComms.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, arcname in SOURCE_DATA_FILES:
            src = ROOT / rel
            if not src.exists():
                missing.append(rel)
                continue
            zf.write(src, arcname=arcname)
            if arcname == "SupplementaryData1_putative_novel_superfamilies.tsv":
                shutil.copy2(src, sd_dir / arcname)

    # 5. SHA-256 manifest
    all_files = sorted(p for p in staging.rglob("*") if p.is_file())
    sha_lines = []
    total_bytes = 0
    section_bytes: dict[str, int] = {}
    for p in all_files:
        sz = p.stat().st_size
        total_bytes += sz
        sec = p.relative_to(staging).parts[0]
        section_bytes[sec] = section_bytes.get(sec, 0) + sz
        sha_lines.append(f"{sha256_file(p)}  {p.relative_to(staging).as_posix()}\n")
    (staging / "SHA256SUMS.txt").write_text("".join(sha_lines), encoding="utf-8")

    # 6. ZENODO_MANIFEST.md
    manifest_lines = [
        "# ContrasTED Zenodo Staging Manifest (Local Bundle)",
        "",
        f"Total staged files: **{len(all_files)}** ({human_size(total_bytes)})",
        "",
        "## Staged Sections",
        "",
        "| Section | Size | Contents |",
        "|---|---:|---|",
    ]
    descs = {
        "models": "S20 AA∥3Di seeds 40–42, AA seed 40, H50 checkpoints & projection heads + `REGISTRY.json`",
        "benchmarks": "Locked CATH S20 split, Table 1 predictions, loss/component/dim ablations, H50 OOD, calibration",
        "reproduce_inputs": "Minimal curated tables & renders required to run `reproduce/figures/` and `reproduce/tables/` offline",
        "source_data": "`Source_Data_NatComms.zip` (Figs. 1–6, Table 1, SFig. 5) + `SupplementaryData1_putative_novel_superfamilies.tsv`",
    }
    for sec in ("models", "benchmarks", "reproduce_inputs", "source_data"):
        manifest_lines.append(
            f"| `{sec}/` | {human_size(section_bytes.get(sec, 0))} | {descs[sec]} |"
        )
    manifest_lines += [
        "",
        "## Remaining Items to Pull / Stage from UCL SAN (`cs`)",
        "",
        "1. Raw ESMC per-layer values for Supplementary Fig. 12a. The public driver can also read the deposited vector curves.",
        "2. **Large TED v6 Atlas & Novel Superfamilies (upload from `cs`)**: 296.1M TED v6 superfamily assignments & census table, unclassified-domain cluster memberships, 24,298 putative novel superfamily MSAs / profile HMMs (or full 585k HMMs depending on compressed size & Zenodo quota).",
        "",
    ]
    if missing:
        manifest_lines += ["## Inputs unavailable when this bundle was staged", ""]
        manifest_lines += [f"- `{m}`" for m in missing]
    (staging / "ZENODO_MANIFEST.md").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print(f"Staged {len(all_files)} files ({human_size(total_bytes)}) into {staging}")
    for sec in ("models", "benchmarks", "reproduce_inputs", "source_data"):
        print(f"  {sec:18s}: {human_size(section_bytes.get(sec, 0))}")
    if missing:
        print(f"  Skipped/missing ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
