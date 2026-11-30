#!/usr/bin/env python3
"""Stage the compact local Zenodo bundle, Source Data archive, and SHA-256 manifest.

Run from the repository root:
    python reproduce/release/stage_zenodo_bundle.py
"""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT / "outputs" / "zenodo_staging"

# Model checkpoints & projection heads (all canonical S20 + H50 weights)
MODEL_FILES = [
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
    "outputs/natcomms_v15",
    "outputs/natcomms_v12/fig6_pairs.tsv",
    "outputs/natcomms_v12/g830_arch.json",
    "outputs/natcomms_v12/g1429_arch.json",
    "outputs/natcomms_v13/renders/fig5",
    "outputs/natcomms_v11/group_tiers.tsv",
    "outputs/natcomms_v11/pfam_units.tsv",
    "outputs/natcomms_v11/conservation_tasks.tsv",
    "outputs/natcomms_v11/conservation_task_defs.parquet",
    "outputs/natcomms_v11/pfam_links.tsv",
    "outputs/natcomms_v11/examples",
    "outputs/natcomms_v11/fig5_exemplars",
    "outputs/natcomms_v9/sankey_crosstab.tsv",
    "outputs/natcomms_v9/pool_outcomes.tsv",
    "outputs/natcomms_v9/ted_sf_agreement.tsv",
    "outputs/natcomms_v9/fig_data.json",
    "outputs/natcomms_v9/purity.json",
    "outputs/natcomms_v9/sf_equivalents.tsv",
    "outputs/natcomms_v9/group_kingdoms.tsv",
    "outputs/natcomms_v9/groups_scatter.tsv",
    "outputs/natcomms_v9/paper_numbers.json",
    "outputs/natcomms_v9/tseed_precedent.json",
    "outputs/natcomms_v9/universe_partition.tsv",
    "outputs/natcomms_v9/supplement/data",
    "outputs/natcomms_v10/fail_breakdown.json",
    "outputs/natcomms_v10/rossmann_stats.json",
    "outputs/natcomms_v7/e1b",
    "outputs/natcomms_v7/e1b_act",
    "outputs/natcomms_v7/e2",
    "outputs/natcomms_v7/e3_error_budget.tsv",
    "outputs/natcomms_v7/e5",
    "outputs/natcomms_v7/e5_burial_full",
    "outputs/natcomms_v7/e6",
    "outputs/natcomms_v7/e10",
    "outputs/natcomms_v7/e11",
    "outputs/natcomms_v7/e12_case",
    "outputs/natcomms_v6/conformal",
    "outputs/natcomms_v6/fig2a_quartiles.tsv",
    "outputs/natcomms_v6/fig2b_bins.json",
    "outputs/natcomms_v6/sf_counts_v11.tsv",
    "outputs/natcomms_v6/t_only_by_topology_v11.tsv",
    "outputs/natcomms_v6/umap_top8_ted_sample_big.npz",
    "outputs/natcomms_v6/umap_top8_xy.npy",
    "outputs/natcomms_v6/groups_bucket_counts.tsv",
    "outputs/natcomms_v6/species_coverage_v11.tsv",
    "outputs/natcomms_v6/ntd_species_v11.tsv",
    "outputs/natcomms_v6/nsse_hist.tsv",
    "outputs/natcomms_v6/speed_benchmark.json",
    "outputs/natcomms_v4/e8_benchmark_evidence_classes",
    "outputs/natcomms_v4/fig3e",
    "outputs/natcomms_v3/ws1_v11",
    "outputs/natcomms_v3/fig1/label_sets.tsv",
    "outputs/natcomms_v3/fig3/fig3a_globular_tally_v11.tsv",
    "outputs/natcomms_v2/midnight/pairs_annotated.tsv",
    "outputs/natcomms_v2/fig2",
    "outputs/natcomms_figures_2026-10-29/ws_a_homology_evidence/a1_summary.json",
    "outputs/natcomms_figures_2026-10-29/ws_b_ted_precision/data/inventory.json",
    "outputs/natcomms_figures_2026-10-29/ws_d_novelty_landscape/inputs/pfam_names.tsv",
    "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g1_operating_curves",
    "outputs/natcomms_figures_2026-10-29/ws_h_submission/h2",
    "outputs/natcomms_figures_2026-10-29/ws_i_review2/i3/i3_summary.json",
]

SOURCE_DATA_FILES = [
    ("_contrasted-manuscript/figures/nc15/nc15_fig1_source.tsv", "Fig1_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc15/nc15_fig2_source.tsv", "Fig2_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc15/nc15_fig3_source.tsv", "Fig3_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc15/nc15_fig4_source.tsv", "Fig4_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc15/nc15_fig5_source.tsv", "Fig5_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc15/nc15_fig6_source.tsv", "Fig6_source_data.tsv"),
    ("_contrasted-manuscript/figures/nc10_figS_benchmark_source.tsv", "SFig5_benchmark_source_data.tsv"),
    ("outputs/cath_s20/table1/table1.tsv", "Table1_s20_benchmark.tsv"),
    ("_contrasted-manuscript/natcomms/SupplementaryData1_putative_novel_superfamilies.tsv", "SupplementaryData1_putative_novel_superfamilies.tsv"),
]


def copy_entry(src: Path, dst: Path) -> int:
    """Copy file or directory; return number of files copied."""
    if not src.exists():
        return 0
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    count = 0
    for f in src.rglob("*"):
        if f.is_file() and f.name != ".DS_Store" and "__pycache__" not in f.parts:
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
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []

    # 1. Models
    for rel in MODEL_FILES:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = STAGING / "models" / Path(rel).relative_to("checkpoints")
        copy_entry(src, dst)

    # 2. Benchmarks
    for rel in BENCHMARK_DIRS + BENCHMARK_FILES:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = STAGING / "benchmarks" / rel
        copy_entry(src, dst)

    # 3. Curated reproduce_inputs
    for rel in REPRODUCE_INPUT_PATHS:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = STAGING / "reproduce_inputs" / rel
        copy_entry(src, dst)

    # 4. Source Data zip + SupplementaryData1
    sd_dir = STAGING / "source_data"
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
    all_files = sorted(p for p in STAGING.rglob("*") if p.is_file())
    sha_lines = []
    total_bytes = 0
    section_bytes: dict[str, int] = {}
    for p in all_files:
        sz = p.stat().st_size
        total_bytes += sz
        sec = p.relative_to(STAGING).parts[0]
        section_bytes[sec] = section_bytes.get(sec, 0) + sz
        sha_lines.append(f"{sha256_file(p)}  {p.relative_to(STAGING).as_posix()}\n")
    (STAGING / "SHA256SUMS.txt").write_text("".join(sha_lines), encoding="utf-8")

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
        "1. `models/cath_s95_index.pt` — Projected CATH v4.4 S95 reference embeddings (71,806 domains, ~18.4 MB fp16 + lengths + labels) -> also update sha256 in `src/contrasted/registry.json`.",
        "2. `benchmarks/ted_s40_train_ids.txt.gz` — 11,014,087 TED Gold S40 training domain IDs.",
        "3. `reproduce/clustering/gavg.cpp` — C++ exact average-linkage source (commit into GitHub repo).",
        "4. `reproduce/baselines/results/` — Raw CSVs for SFig. 12a (`esmc_layer_loo`) and SFig. 12c–d (`prostt5_modality_layer_loo`).",
        "5. **Large TED v6 Atlas & Novel Superfamilies (upload from `cs`)**: 296.1M TED v6 superfamily assignments & census table, unclassified-domain cluster memberships, 24,298 putative novel superfamily MSAs / profile HMMs (or full 585k HMMs depending on compressed size & Zenodo quota).",
        "",
    ]
    if missing:
        manifest_lines += ["## Missing Optional Paths During Local Staging", ""]
        manifest_lines += [f"- `{m}`" for m in missing]
    (STAGING / "ZENODO_MANIFEST.md").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print(f"Staged {len(all_files)} files ({human_size(total_bytes)}) into {STAGING}")
    for sec in ("models", "benchmarks", "reproduce_inputs", "source_data"):
        print(f"  {sec:18s}: {human_size(section_bytes.get(sec, 0))}")
    if missing:
        print(f"  Skipped/missing ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
