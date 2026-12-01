"""Select structure pairs for the ContrasTED manuscript figures."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reproduce.figures.panels import remote_homology_examples as B
from reproduce.figures.panels import render_aligned_cores as R
from reproduce.figures.panels import render_structure_pairs as C

MID = ROOT / "outputs/analysis/sequence_structure/midnight_zone"
OUT = ROOT / "outputs/analysis/annotation_gains/structure_pair_candidates"
EX = OUT / "examples"
NOHIT = OUT.with_name("midnight_nohit")


def select() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    eligible = d[
        d["class"].eq("chft_tonly") & (d.aa_id_shorter < .20) & (d.plddt >= 90)
        & (d.distance <= .15) & (d.min_tm >= .55) & (d.qlen >= 80)
        & (d.qtmscore >= .50) & (d.ttmscore >= .50) & (d.qcov >= .60) & (d.tcov >= .60)
        & d.evalue.between(.01, .012, inclusive="right")
        & d.g3d_agree.eq(1) & d.foldseek_code.eq(d.contrasted_h)
    ].sort_values(["cath_class", "distance", "evalue", "domain"])
    eligible.to_csv(OUT / "eligible.tsv", sep="\t", index=False)
    chosen = eligible.groupby("cath_class", sort=True).head(1).copy()
    assert set(chosen.cath_class) == {1, 2, 3}
    chosen["example_source"] = "POST HOC: near Foldseek E-value gate, Gene3D confirmed, smallest d per class"
    chosen.to_csv(OUT / "examples.tsv", sep="\t", index=False)
    print(chosen[["domain", "ref", "contrasted_h", "distance", "evalue", "aa_id_shorter", "min_tm"]].to_string(index=False))


def select_nohit() -> None:
    tiers = pd.read_csv(ROOT / "outputs/analysis/annotation_gains/ws7/alignment/tiers_by_domain.tsv", sep="\t")
    sample = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    d = sample.merge(tiers[["domain", "tier"]], on="domain", validate="1:1")
    eligible = d[d["class"].eq("co_tonly") & (d.aa_id_shorter < .20) & (d.min_tm >= .55)
                 & (d.qlen >= 80) & d.g3d_agree.eq(1) & ~d.contrasted_h.str.startswith("1.20.5.")]
    choices = []
    for kind in (1, 2, 3):
        group = eligible[eligible.cath_class == kind]
        for step, allowed, distance, plddt in (
            ("none", ("other_sf", "no_hit"), .15, 90),
            ("allow tier 5", ("other_sf", "no_hit", "fails_structure"), .15, 90),
            ("distance <= 0.20", ("other_sf", "no_hit", "fails_structure"), .20, 90),
            ("pLDDT >= 80", ("other_sf", "no_hit", "fails_structure"), .20, 80),
        ):
            rows = group[group.tier.isin(allowed) & (group.distance <= distance) & (group.plddt >= plddt)]
            if not rows.empty:
                choices.append(rows.sort_values(["distance", "domain"]).head(1).assign(relaxation=step))
                break
        else:
            raise SystemExit(f"No example after all relaxations for CATH class {kind}")
    NOHIT.mkdir(parents=True, exist_ok=True)
    pd.concat(choices).to_csv(NOHIT / "examples.tsv", sep="\t", index=False)


def render() -> None:
    EX.mkdir(parents=True, exist_ok=True)
    (EX / "ref_pdb").mkdir(exist_ok=True)
    if not (EX / "seq").exists():
        (EX / "seq").symlink_to(MID / "examples/seq", target_is_directory=True)
    chosen = pd.read_csv(OUT / "examples.tsv", sep="\t")
    for ref in chosen.ref:
        shutil.copy2(ROOT / f"data/non-redundant-data-sets/s40_pdbs/dompdb/{ref}.pdb", EX / f"ref_pdb/{ref}.pdb")
    B.M, B.E = OUT, EX
    B.main()
    assets = pd.read_csv(EX / "examples_assets.tsv", sep="\t")
    for r in assets.itertuples(index=False):
        old = chosen.set_index("domain").loc[r.domain]
        assert np.isclose(min(r.qtm, r.ttm), old.min_tm, atol=0.003), (r.domain, r.qtm, r.ttm, old.min_tm)
        assert np.isclose(r.aa_sw_shorter, old.aa_id_shorter, atol=.001)
    metadata = ["domain", "foldseek_neighbor", "evalue", "qtmscore", "ttmscore", "qcov", "tcov", "g3d_call"]
    if "tier" in chosen:
        metadata += ["tier", "relaxation"]
    assets = assets.merge(chosen[metadata], on="domain", validate="1:1")
    assets.to_csv(EX / "examples_assets.tsv", sep="\t", index=False)
    R.EX = EX
    C.main()


if __name__ == "__main__":
    if sys.argv[1] == "render_nohit":
        OUT, EX = NOHIT, NOHIT / "examples"
        render()
    else:
        {"select": select, "render": render, "select_nohit": select_nohit}[sys.argv[1]]()
