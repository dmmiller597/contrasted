"""Foldseek comparison for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from reproduce.figures.panels import alignment_metrics as ml  # noqa: E402
from reproduce.figures.panels import remote_homology_examples as B  # noqa: E402
from reproduce.figures.panels import ted_assignments as F3  # noqa: E402
from reproduce.figures.panels import figure_style as S  # noqa: E402
from reproduce.figures.panels import superfamily_expansion as N3  # noqa: E402
from reproduce.figures.panels import sequence_identity as D  # noqa: E402
from reproduce.figures.panels import proteome_coverage as FX  # noqa: E402

E6 = ROOT / "outputs/analysis/assignment_quality/structure_example_candidates"
OUT = ROOT / "outputs/analysis/assignment_quality/structure_examples"
EX = OUT / "examples"
SEQ = ROOT / "outputs/analysis/sequence_structure/midnight_zone/examples/seq"
PICKS = (
    "AF-A0A4S1XGC7-F1-model_v4_TED02",
    "AF-A0A5C4NKY6-F1-model_v4_TED01",
    "AF-A0A1I5KKH6-F1-model_v4_TED01",
)
STEM = "foldseek_comparison"


def prepare() -> pd.DataFrame:
    """Assemble the three examples in the layout ted_assignments.plot_examples reads."""
    EX.mkdir(parents=True, exist_ok=True)
    assets = pd.read_csv(E6 / "examples/examples_assets.tsv", sep="\t").set_index("domain")
    cand = pd.read_csv(E6 / "candidates.tsv", sep="\t").set_index("domain")
    wanted = set(PICKS) | set(assets.loc[list(PICKS), "ref"])
    ted_aa, ted_3di = B.read_fasta(SEQ / "ted_aa.fasta", wanted), B.read_fasta(SEQ / "ted_3di.fasta", wanted)
    cath_aa, cath_3di = B.read_fasta(SEQ / "cath_aa.fasta", wanted), B.read_fasta(SEQ / "cath_3di.fasta", wanted)
    rows = []
    for rank, dom in enumerate(PICKS, start=1):
        a, c = assets.loc[dom], cand.loc[dom]
        stem = a.png.removesuffix(".png")
        for suffix in ("_core_alt.png", "_tmalign.txt", "_matrix.txt", "_query.pdb", "_query_superposed.pdb"):
            shutil.copy2(E6 / "examples" / f"{stem}{suffix}", EX / f"{stem}{suffix}")
        t = ml.parse_tmalign((EX / f"{stem}_tmalign.txt").read_text())
        s1, s2 = ml.ungapped(t.aln1), ml.ungapped(t.aln2)
        qmap, tmap = ml.subsequence_map(s1, ted_aa[dom]), ml.subsequence_map(s2, cath_aa[a.ref])
        if qmap is None or tmap is None:
            raise RuntimeError(f"residue map failed for {dom} / {a.ref}")
        q3, t3 = B.gapped_states(t.aln1, ted_3di[dom], qmap), B.gapped_states(t.aln2, cath_3di[a.ref], tmap)
        pairs = ml.aligned_pairs(t.aln1, t.aln2)
        di3, n3 = ml.state_identity(q3.replace("-", ""), t3.replace("-", ""), pairs)
        aa_tm = sum(s1[i] == s2[j] for i, j in pairs) / min(t.len1, t.len2)
        # review.md M9 (2026-11-16): AA identity on the same footing as 3Di (over aligned pairs) for the Fig. 3e strips.
        aa_aln = sum(s1[i] == s2[j] for i, j in pairs) / len(pairs)
        aa_sw = ml.aa_identity_over_shorter(s1, s2)
        assert abs(min(t.tm1, t.tm2) - c.min_tm) < 0.003 and abs(aa_sw - c.aa_id_shorter) < 0.001, dom
        source = {
            "query": dom, "target": a.ref, "cath_h": a.cath_h, "stratum": "co_tonly",
            "ted_v11_state": c.v11_state, "contrasted_cosine_distance": float(c.distance),
            "foldseek_homcheck_hit": "none", "mean_plddt": float(c.plddt), "gene3d_call": c.g3d_call,
            "tmalign": {"tm_query": t.tm1, "tm_target": t.tm2, "aligned_residues": t.lali, "rmsd_angstrom": t.rmsd,
                        "query_length": t.len1, "target_length": t.len2},
            "alignment": {"qaln": t.aln1, "taln": t.aln2, "q_3di_aln": q3, "t_3di_aln": t3},
            "sequence_identity_over_shorter": aa_sw, "tmalign_identity_over_shorter": aa_tm,
            "tmalign_identity_over_aligned": aa_aln,
            "three_di_identity": di3, "three_di_paired_columns": n3,
            "selection": "POST HOC: ContrasTED-only, no HomCheck Foldseek hit, Gene3D confirmed, lowest d per class "
                         "(class 3: second-ranked row after visual inspection)",
        }
        (EX / f"{stem}_source.json").write_text(json.dumps(source, indent=1))
        rows.append({"rank": rank, "domain": dom, "ref": a.ref, "cath_h": a.cath_h, "d": float(c.distance),
                     "qtm": t.tm1, "ttm": t.tm2, "lali": t.lali, "rmsd": t.rmsd, "aa_sw_shorter": aa_sw,
                     "aa_tmalign_shorter": aa_tm, "aa_tmalign_aligned": aa_aln, "di3_id": di3, "plddt": float(c.plddt), "png": a.png,
                     "g3d_call": c.g3d_call, "cath_class": int(c.cath_class), "rank_in_class": int(c.rank_in_class),
                     "ted_v11_state": c.v11_state})
    out = pd.DataFrame(rows)
    out.to_csv(EX / "examples_assets.tsv", sep="\t", index=False)
    return out


def plot_alignment_pie(fig) -> pd.DataFrame:
    """Foldseek outcomes across all globular-like gains, preserving the established palette."""
    tally = pd.read_csv(N3.TALLY, sep="\t")
    counts = tally[tally.globular_like].groupby("hc_bucket")["domains"].sum()
    total = int(counts.sum())
    assert total == N3.GAINS_GLOB
    assert set(counts.index) == {r[0] for r in N3.POPULATION}
    values = [int(counts[key]) for key, _, _ in N3.POPULATION]
    colours = [colour for _, _, colour in N3.POPULATION]
    S.fig_text(fig, 4, 59, f"Globular-like gains ({total/1e6:.2f} M)")
    pie = S.axes_mm(fig, 2, 66, 32, 32)
    pie.pie(values, colors=colours, startangle=90, counterclock=False,
            wedgeprops={"edgecolor": "white", "linewidth": .5}, radius=1)
    pie.set_axis_off()
    key_ax = S.axes_mm(fig, 36, 66, 28, 35)
    key_ax.set(xlim=(0, 1), ylim=(0, 1))
    key_ax.set_axis_off()
    data = []
    for i, ((key, label, colour), count) in enumerate(zip(N3.POPULATION, values, strict=True)):
        y = .97 - i*.255
        share = count/total
        key_ax.plot(.025, y-.045, marker="s", markersize=5, color=colour, clip_on=False)
        key_ax.text(.13, y, f"{label}\n{100*share:.1f}%", va="top", fontsize=S.FS_TICK,
                    linespacing=1.35)
        data.append({"item": f"Globular-like gains ({total/1e6:.2f} M)",
                     "class": label, "n": count, "share": share})
    return pd.DataFrame(data)


def build() -> None:
    examples = prepare()
    S.init()
    pairs = pd.read_csv(ROOT / "outputs/analysis/sequence_structure/midnight_zone/pairs_annotated.tsv", sep="\t", low_memory=False)
    pfam = pd.read_csv(N3.WS7 / "pfam/agreement.tsv", sep="\t")
    null = pd.read_csv(N3.WS7 / "pfam/null.tsv", sep="\t")
    source = []
    rows = N3.agreement_rows()

    fig = S.new_figure(215)
    S.letter(fig, .5, 1, "a")
    F3.plot_agreement(S.axes_mm(fig, 38, 9, 32, 34), rows)
    F3.plot_bands(S.axes_mm(fig, 86, 9, 30, 34))
    source.append(pd.DataFrame([r[:5] for r in rows], columns=["class", "agreement", "lo", "hi", "n"]).assign(panel="a"))
    bands = pd.read_csv(F3.WSB / "subclasses.tsv", sep="\t")
    source.append(bands[bands["subclass"].str.startswith("distance_")
                        & bands["class"].isin(["agreed", "contrasted_only"])].assign(panel="a"))
    S.letter(fig, 121, 1, "b")
    source.append(N3.plot_pfam(S.axes_mm(fig, 151, 9, 22, 34), pfam, null).assign(panel="b"))

    S.letter(fig, .5, 54, "c")
    source.append(plot_alignment_pie(fig).assign(panel="c"))
    S.letter(fig, 66, 54, "d")
    d_info = D.plot_midnight_panel(fig, 66, 58, pairs, examples)
    D.add_key_marks(fig, d_info, example_panel="e")
    source.append(pd.DataFrame([d_info["stats"]]).assign(panel="d"))

    S.letter(fig, .5, 107, "e")
    F3.Q_LANE, F3.R_LANE = "#8CCFCB", "#E6A9CC"
    F3.MID = OUT
    F3.plot_examples(fig, 4, 108, examples, core_suffix="_core_alt", numeral_colour="#0E8C8C")
    for i, r in enumerate(examples.itertuples(index=False)):
        xx = 31 + i * 58
        S.fig_text(fig, xx, 164, "Foldseek: no qualifying hit", ha="center", fontsize=S.FS_TICK)
        S.fig_text(fig, xx, 168, f"Gene3D agrees · pLDDT {r.plddt:.1f}", ha="center", fontsize=S.FS_TICK, color=S.MUTED)
    source.append(examples.assign(panel="e", selection="post hoc"))

    S.letter(fig, .5, 172.5, "f")
    gains_sf = FX.load(N3.GAINS_SF, N3.GAINS_GLOB)
    f_rows = FX.radial_expansion(fig, 4, 177, 34, gains_sf)
    FX.key_table(fig, 46, 180, gains_sf, N3.KEY_NAMES)
    f_rows += FX.completion_bars(fig, 122, 183, 52, pd.read_csv(N3.MDA, sep="\t").set_index("metric")["value"])
    source.append(pd.DataFrame(f_rows).assign(panel="f"))
    pd.concat(source, ignore_index=True).to_csv(S.MS_FIGS / f"{STEM}_source.tsv", sep="\t", index=False)
    S.save(fig, STEM)


if __name__ == "__main__":
    build()
