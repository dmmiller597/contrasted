"""Superfamily expansion for the ContrasTED manuscript figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from reproduce.figures.panels import ted_assignments as F3  # noqa: E402
from reproduce.figures.panels import figure_style as S  # noqa: E402
from reproduce.figures.panels import sequence_identity as D  # noqa: E402
from reproduce.figures.panels import proteome_coverage as FX  # noqa: E402
from reproduce.figures.panels.select_structure_pairs import NOHIT, OUT as EDGE  # noqa: E402

TALLY = ROOT / "outputs/analysis/annotation_gains/globular_tally.tsv"
TRANSITIONS = F3.EXP / "label_transitions_v11.tsv"
GENE3D = F3.EXP / "gene3d_tonly_v11.tsv"
LABEL_SETS = ROOT / "outputs/analysis/annotation_gains/label_sets.tsv"
NAVY_BUCKETS = ("agreed", "disagree", "contrasted_only", "contrasted_h_foldseek_t")
STATES = (("H", "TED v1.1\nsuperfamily"), ("T_fs", "Topology only,\nFoldseek"), ("T_fc", "Topology only,\nFoldclass"),
          ("none", "No CATH label"))
GAINS = 12_379_247
GAINS_GLOB = 5_949_345
HATCH = "//////"
GAINS_SF = ROOT / "outputs/analysis/annotation_gains/ted_v1_1/gains_per_sf.tsv"
MDA = ROOT / "outputs/analysis/annotation_gains/ws6/mda_overview.tsv"
MIN_GLOB_GAIN = 40_000
F_OFFSETS: dict[str, tuple[float, float]] = {
    "3.40.50.300": (1.0, 1.9), "1.10.3470.10": (1.0, 1.9), "1.10.357.10": (0.85, 1.75), "3.80.10.10": (1.7, 1.0),
    "3.40.50.1820": (1.0, 1.85), "2.160.20.10": (0.72, 0.62), "3.30.2320.20": (1.0, 1.7), "1.20.144.10": (0.55, 1.0),
}
KEY_NAMES = {
    "3.40.50.300": "P-loop NTPases", "1.10.3470.10": "BtuC, B12 ABC transporter",
    "1.10.357.10": "Tetracycline repressor", "3.80.10.10": "Leucine-rich repeat", "3.40.50.1820": "Alpha/beta hydrolase",
    "2.160.20.10": "Pectin lyase-like", "3.30.2320.20": "Class I aaRS", "1.20.144.10": "PAP2 / haloperoxidase",
}
  # label nudges (x factor, y factor) for the numbered points in 3f
# Short labels for panel f; superfamilies CATH v4.4 leaves unnamed are shown by code.
SHORT = {
    "3.40.50.300": "P-loop NTPases",
    "1.10.3470.10": "BtuC, vitamin B12 ABC transporter",
    "1.10.357.10": "Tetracycline repressor, domain 2",
    "3.80.10.10": "Leucine-rich repeat (RNase inhibitor)",
    "3.40.50.1820": "Alpha/beta hydrolase",
    "2.160.20.10": "Pectin lyase-like beta-helix",
    "3.40.720.10": "Alkaline phosphatase, subunit A",
    "1.20.1070.10": "Rhodopsin-like 7TM",
    "3.90.1200.10": "Aminoglycoside phosphotransferase",
    "3.60.21.10": "Metallo-dependent phosphatase",
    "3.30.420.10": "Ribonuclease H-like",
    "3.30.2320.20": "Class I aminoacyl-tRNA synthetase",
    "1.20.144.10": "PAP2 / haloperoxidase",
    "3.40.1090.10": "Cytosolic phospholipase A2",
}


def globular_split(lt: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_csv(TALLY, sep="\t")
    assert t["domains"].sum() == GAINS
    assert t["hc_bucket"].isin(NAVY_BUCKETS).all()
    g = t.pivot_table(index="state", columns="globular_like", values="domains", aggfunc="sum")
    g.columns = ["non_globular" if not c else "globular_like" for c in g.columns]
    lti = lt.set_index("state")
    for state in g.index:
        navy = lti.loc[state, list(NAVY_BUCKETS)].sum()
        assert g.loc[state].sum() == navy == lti.loc[state, "contrasted_h"], (state, g.loc[state].sum(), navy)
    # the ContrasTED segments are exactly the Fig. 1c ribbons
    ls = pd.read_csv(LABEL_SETS, sep="\t")
    flows = ls[ls["set"] == "flow v1.1 -> ContrasTED H"].set_index("level")["domains"]
    for state in ("T_fs", "T_fc", "none"):
        assert flows[state] == lti.loc[state, "contrasted_h"], state
    return g


def agreement_rows() -> list[tuple]:
    """ted_assignments.agreement_rows with the TED topology-only row on TED v1.1 states (other rows are state-free)."""
    rows = F3.agreement_rows()
    g = pd.read_csv(GENE3D, sep="\t")
    r = g[(g["class"] == "contrasted_only+contrasted_h_foldseek_t") & (g["ted_state"] == "T-only")].iloc[0]
    old = rows[-1]
    assert "topology-only" in old[0]
    rows[-1] = ("ContrasTED on TED v1.1\ntopology-only domains", r["agreement"], r["lo"], r["hi"], int(r["n"]),
                old[5], old[6])
    return rows


def plot_transitions(ax, lt: pd.DataFrame, split: pd.DataFrame) -> list[dict]:
    lt = lt.set_index("state")
    ys = np.arange(len(STATES))[::-1]
    rows = []
    for y, (key, _) in zip(ys, STATES, strict=True):
        r = lt.loc[key]
        tot = r["total"]
        navy = r["contrasted_h"]
        assert navy == sum(r[b] for b in NAVY_BUCKETS)
        sky = r["foldseek_only"]
        grey = r["t_seed"] + r["neither"]
        if key in split.index:
            glob, nonglob = split.loc[key, "globular_like"], split.loc[key, "non_globular"]
        else:
            glob, nonglob = navy, 0
        left = 0.0
        for v, colour, hatch in ((glob, S.NAVY, None), (nonglob, S.NAVY, HATCH), (sky, S.SKY, None),
                                 (grey, S.GREY_LIGHT, None)):
            w = 100 * v / tot
            if hatch:
                ax.barh(y, w, left=left, height=0.62, facecolor=S.NAVY_LIGHT, edgecolor=S.NAVY, hatch=hatch, lw=0)
            else:
                ax.barh(y, w, left=left, height=0.62, color=colour, lw=0)
            left += w
        rows.append({"state": key, "total": int(tot), "contrasted_globular_like": int(glob),
                     "contrasted_short_or_nonglobular": int(nonglob), "foldseek_only": int(sky),
                     "no_superfamily": int(grey), "split_shown": key in split.index})
        ax.text(101.5, y, f"{tot / 1e6:.1f} M", va="center", ha="left", fontsize=S.FS_TICK, color=S.MUTED)
        if key != "H":
            x = 100 * (navy + sky) / tot + 1.2
            t1 = ax.text(x, y + 0.02, f"{navy / 1e6:.1f} M", va="center", ha="left", fontsize=S.FS_TICK,
                         color=S.NAVY, fontweight="bold")
            ax.annotate(f"  {glob / 1e6:.1f} M globular", xy=(1.0, 0.5), xycoords=t1, va="center", ha="left",
                        fontsize=S.FS_TICK, color=S.NAVY)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in STATES])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, len(STATES) - 0.4)
    S.apply_style(ax, None)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Domains (%)", labelpad=2)
    handles = [Rectangle((0, 0), 1, 1, color=S.NAVY),
               Rectangle((0, 0), 1, 1, facecolor=S.NAVY_LIGHT, edgecolor=S.NAVY, hatch=HATCH, lw=0),
               Rectangle((0, 0), 1, 1, color=S.SKY), Rectangle((0, 0), 1, 1, color=S.GREY_LIGHT)]
    ax.legend(handles, ["ContrasTED superfamily, globular-like", "ContrasTED superfamily, short / non-globular",
                        "Foldseek only", "No superfamily"], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              fontsize=S.FS_TICK, handlelength=1.0, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1,
              labelspacing=0.3)
    return rows


def top_globular_superfamilies() -> pd.DataFrame:
    """Superfamilies with >= MIN_GLOB_GAIN globular-like gains, single helices (1.20.5) excluded, largest first."""
    d = pd.read_csv(GAINS_SF, sep="\t")
    assert int(d["n_gain_glob"].sum()) == GAINS_GLOB, d["n_gain_glob"].sum()
    d = d[~d["sf"].str.startswith("1.20.5.")]
    top = d[d["n_gain_glob"] >= MIN_GLOB_GAIN].sort_values("n_gain_glob", ascending=False).reset_index(drop=True)
    fold = (top["n_ted_h"] + top["n_gain_glob"]) / top["n_ted_h"]
    assert np.allclose(fold, top["fold_change_glob"]), "fold_change_glob mismatch"
    return top


def plot_top_sf(ax, top: pd.DataFrame) -> list[dict]:
    n = len(top)
    ys = np.arange(n)[::-1]
    rows = []
    for y, r in zip(ys, top.itertuples(index=False), strict=True):
        ax.barh(y, r.n_gain_glob / 1e3, height=0.68, color=S.NAVY, lw=0)
        ax.text(r.n_gain_glob / 1e3 + 4, y, f"{r.n_gain_glob / 1e3:.0f} k", va="center", ha="left",
                fontsize=S.FS_TICK, color=S.INK)
        big = round(r.fold_change_glob, 1) >= 2.0  # same rounding as the label
        ax.text(1.0, y, f"\u00d7{r.fold_change_glob:.1f}", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=S.FS_TICK, color=S.NAVY if big else S.MUTED,
                fontweight="bold" if big else "normal", clip_on=False)
        rows.append({"panel": "f", "item": r.sf, "name": SHORT.get(r.sf, r.name if isinstance(r.name, str) else ""),
                     "n_gain_glob": int(r.n_gain_glob), "n_ted_h": int(r.n_ted_h),
                     "fold_change_glob": round(float(r.fold_change_glob), 4)})
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT.get(sf, nm if isinstance(nm, str) and nm else sf)
                        for sf, nm in zip(top["sf"], top["name"], strict=True)])
    for lab, sf, nm in zip(ax.get_yticklabels(), top["sf"], top["name"], strict=True):
        if sf not in SHORT and not (isinstance(nm, str) and nm):
            lab.set_color(S.MUTED)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 235)
    ax.set_xticks([0, 100, 200])
    S.apply_style(ax, None)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Globular-like ContrasTED gains (thousands)", labelpad=2)
    ax.text(1.0, 1.0, "\u00d7 TED v1.1", transform=ax.transAxes, va="bottom", ha="left", fontsize=S.FS_TICK,
            color=S.MUTED, clip_on=False)
    return rows


def plot_mda(fig, x: float, top: float) -> list[dict]:
    """Multidomain completion: proteins with every domain in a superfamily, and co-occurring superfamily pairs."""
    m = pd.read_csv(MDA, sep="\t").set_index("metric")["value"]
    prot0, prot1 = int(m["multidomain_fully_h_ted_v11"]), int(m["multidomain_fully_h_plus_contrasted_glob"])
    pair0, pair1 = int(m["sf_pairs_all_ted_v11"]), int(m["sf_pairs_all_plus_contrasted_glob"])
    assert int(m["multidomain_completed_by_contrasted_glob"]) == prot1 - prot0
    assert int(m["sf_pairs_all_gained_glob"]) == pair1 - pair0
    specs = (
        ("Multidomain proteins with every\ndomain in a superfamily (millions)", prot0 / 1e6, (prot1 - prot0) / 1e6,
         f"{prot0 / 1e6:.1f} M", f"+{(prot1 - prot0) / 1e6:.2f} M", 50.0, [0, 20, 40]),
        ("Superfamily pairs co-occurring\non one chain (thousands)", pair0 / 1e3, (pair1 - pair0) / 1e3,
         f"{pair0 / 1e3:.0f} k", f"+{pair1 - pair0:,}", 215.0, [0, 100, 200]),
    )
    rows = []
    for i, (label, base, gain, base_text, gain_text, xmax, ticks) in enumerate(specs):
        ax = S.axes_mm(fig, x, top + i * 25.0, 40.0, 7.0)
        ax.barh(0, base, height=0.9, color=S.GREY_DARK, lw=0)
        ax.barh(0, gain, left=base, height=0.9, color=S.NAVY, lw=0)
        ax.text(base / 2, 0, base_text, va="center", ha="center", fontsize=S.FS_TICK, color="white",
                fontweight="bold")
        ax.text(base + gain + xmax * 0.025, 0, gain_text, va="center", ha="left", fontsize=S.FS_TICK,
                color=S.NAVY, fontweight="bold")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        S.apply_style(ax, None)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(label, labelpad=2, linespacing=1.15)
        if i == 0:
            ax.legend([Rectangle((0, 0), 1, 1, color=S.GREY_DARK), Rectangle((0, 0), 1, 1, color=S.NAVY)],
                      ["TED v1.1 superfamilies", "+ ContrasTED, globular-like"], loc="lower left",
                      bbox_to_anchor=(-0.02, 1.0), frameon=False, fontsize=S.FS_TICK, handlelength=1.0,
                      handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    rows += [{"panel": "f", "item": "multidomain proteins, every domain in a superfamily, TED v1.1", "value": prot0},
             {"panel": "f", "item": "  + globular-like ContrasTED gains", "value": prot1 - prot0},
             {"panel": "f", "item": "superfamily pairs on one chain, TED v1.1", "value": pair0},
             {"panel": "f", "item": "  + globular-like ContrasTED gains", "value": pair1 - pair0},
             {"panel": "f", "item": "multidomain proteins in the store", "value": int(m["multidomain_proteins"])}]
    return rows


WS7 = TALLY.parents[3] / "ws7"
POPULATION = (
    ("contrasted_only", "No Foldseek call", S.NAVY),
    ("agreed", "Same superfamily", S.SKY),
    ("contrasted_h_foldseek_t", "Topology only", "#C5D8E4"),
    ("disagree", "Other superfamily", S.GREY),
)
SAMPLE_TIERS = (
    (("gate", "relaxed_e", "lower_rank"), "Passes TM and coverage", S.SKY),
    (("exhaustive_only",), "Exhaustive only", "#C5D8E4"),
    (("fails_structure",), "Fails TM or coverage", S.GREY),
    (("other_sf",), "Other superfamilies only", S.GREY_LIGHT),
    (("no_hit",), "No hit", S.NAVY),
)


def plot_pfam(ax, agree, null):
    cohorts = (("Agreed", S.INK, "D"), ("ContrasTED only", S.NAVY, "o"),
               ("ContrasTED +\nFoldseek T", S.NAVY, "o"), ("Foldseek only", S.SKY, "s"),
               ("Labels shuffled", S.GREY_DARK, "o"))
    rows = pd.concat([agree, null.assign(**{"class": "labels_shuffled"})], ignore_index=True)
    for y, row, (_, colour, marker) in zip(range(4, -1, -1), rows.itertuples(index=False), cohorts, strict=True):
        ax.hlines(y, 100 * row.lo, 100 * row.hi, color=colour, lw=1.1)
        ax.plot(100 * row.agreement, y, marker, color=colour, mfc="white" if y == 0 else colour, ms=4)
        ax.text(100 * row.hi + 5, y, f"{100 * row.agreement:.1f}", va="center", fontsize=S.FS_TICK)
    S.apply_style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set(xlim=(0, 108), ylim=(-.6, 4.6), xlabel="Agreement with\nPfam clans (%)")
    ax.set_xticks([0, 50, 100])
    ax.set_yticks(range(4, -1, -1), [label for label, _, _ in cohorts])
    return rows


def plot_alignment(ax):
    tally = pd.read_csv(TALLY, sep="\t")
    counts = tally[tally.globular_like].groupby("hc_bucket")["domains"].sum()
    total = int(counts.sum())
    assert total == GAINS_GLOB and counts["contrasted_only"] == 4_094_977
    summary = WS7 / "alignment/tiers_summary.tsv"
    tiers = pd.read_csv(summary, sep="\t").query("class == 'co_tonly'").set_index("tier") if summary.exists() else None
    data = []

    def bar(y, label, values, sizes, n):
        ax.text(0, y + .35, label, va="bottom", fontsize=S.FS)
        left = 0
        handles = []
        for name, colour, count in zip(values, sizes, n, strict=True):
            share = 100 * count / sum(n)
            ax.barh(y, share, left=left, height=.46, color=colour)
            if share >= 100 * 8 / 56:
                ax.text(left + share/2, y, f"{share:.1f}%", ha="center", va="center", fontsize=S.FS_TICK,
                        color="white" if colour == S.NAVY else S.INK)
            left += share
            handles.append(Rectangle((0, 0), 1, 1, color=colour, label=name))
            data.append({"item": label, "class": name, "n": count, "share": share / 100})
        return handles

    upper_y = 1.5 if tiers is not None else 1.02
    handles = bar(upper_y, f"Globular-like gains ({total/1e6:.2f} M)",
                  [row[1] for row in POPULATION], [row[2] for row in POPULATION],
                  [int(counts[row[0]]) for row in POPULATION])
    if tiers is not None:
        wedge = Polygon([(0, upper_y-.23), (100*counts["contrasted_only"]/total, upper_y-.23),
                         (100, .23), (0, .23)], color="#F3F4F6", zorder=-1)
        ax.add_patch(wedge)
        handles += bar(0, f"ContrasTED only, sample (n = {tiers.n.sum():,})",
                       [r[1] for r in SAMPLE_TIERS], [r[2] for r in SAMPLE_TIERS],
                       [int(tiers.loc[list(r[0]), "n"].sum()) for r in SAMPLE_TIERS])
    ax.set(xlim=(0, 100), ylim=(-.25, 2.3))
    ax.axis("off")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -.08 if tiers is not None else .40),
              frameon=False, fontsize=S.FS_TICK, ncol=2, borderaxespad=0,
              handlelength=.85, handletextpad=.35, columnspacing=.65)
    return pd.DataFrame(data)


def build() -> None:
    S.init()
    pairs = pd.read_csv(F3.MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    asset_file = Path("examples/examples_assets.tsv")
    example_dir = NOHIT if (NOHIT / asset_file).exists() else EDGE
    examples = pd.read_csv(example_dir / asset_file, sep="\t").sort_values("rank")
    agree_path, null_path = WS7 / "pfam/agreement.tsv", WS7 / "pfam/null.tsv"
    pfam = pd.read_csv(agree_path, sep="\t") if agree_path.exists() else None
    null = pd.read_csv(null_path, sep="\t") if null_path.exists() else None
    show_pfam = (pfam is not None and null is not None and null.agreement.item() < .50
                 and pfam.set_index("class").loc["agreed", "agreement"] >= .90)
    letters = "abcdef" if show_pfam else "a bcde"
    a, b, c, d, e, f = letters
    source = []
    rows = agreement_rows()

    fig = S.new_figure(215)
    S.letter(fig, .5, 1, a)
    left = (38, 9, 32, 34) if show_pfam else (44, 9, 50, 34)
    right = (86, 9, 30, 34) if show_pfam else (118, 9, 54, 34)
    F3.plot_agreement(S.axes_mm(fig, *left), rows)
    F3.plot_bands(S.axes_mm(fig, *right))
    source.append(pd.DataFrame([r[:5] for r in rows], columns=["class", "agreement", "lo", "hi", "n"]).assign(panel=a))
    bands = pd.read_csv(F3.WSB / "subclasses.tsv", sep="\t")
    source.append(bands[bands["subclass"].str.startswith("distance_") &
                        bands["class"].isin(["agreed", "contrasted_only"])].assign(panel=a))
    if show_pfam:
        S.letter(fig, 121, 1, b)
        source.append(plot_pfam(S.axes_mm(fig, 151, 9, 22, 34), pfam, null).assign(panel=b))

    S.letter(fig, .5, 54, c)
    source.append(plot_alignment(S.axes_mm(fig, 4, 62, 56, 30)).assign(panel=c))
    S.letter(fig, 66, 54, d)
    d_info = D.plot_midnight_panel(fig, 66, 58, pairs, examples)
    D.add_key_marks(fig, d_info, example_panel=e)
    source.append(pd.DataFrame([d_info["stats"]]).assign(panel=d))

    S.letter(fig, .5, 107, e)
    F3.Q_LANE, F3.R_LANE = "#8CCFCB", "#E6A9CC"
    F3.MID = example_dir
    F3.plot_examples(fig, 4, 108, examples, core_suffix="_core_alt", numeral_colour="#0E8C8C")
    for i, r in enumerate(examples.itertuples(index=False)):
        xx = 31 + i * 58
        if example_dir == EDGE:
            evidence = f"Foldseek E = {r.evalue:.5f} > 0.01"
        elif r.tier == "fails_structure":
            evidence = "Same-SF hit fails TM or coverage"
        else:
            evidence = "Foldseek: no hit to this superfamily"
        S.fig_text(fig, xx, 164, evidence, ha="center", fontsize=S.FS_TICK)
        S.fig_text(fig, xx, 168, f"Gene3D agrees · pLDDT {r.plddt:.1f}", ha="center",
                   fontsize=S.FS_TICK, color=S.MUTED)
    source.append(examples.assign(panel=e, selection="post hoc"))

    S.letter(fig, .5, 172.5, f)
    gains_sf = FX.load(GAINS_SF, GAINS_GLOB)
    f_rows = FX.radial_expansion(fig, 4, 177, 34, gains_sf)
    FX.key_table(fig, 46, 180, gains_sf, KEY_NAMES)
    f_rows += FX.completion_bars(fig, 122, 183, 52, pd.read_csv(MDA, sep="\t").set_index("metric")["value"])
    source.append(pd.DataFrame(f_rows).assign(panel=f))
    pd.concat(source, ignore_index=True).to_csv(S.MS_FIGS / "superfamily_expansion_source.tsv", sep="\t", index=False)
    S.save(fig, "superfamily_expansion")


if __name__ == "__main__":
    build()
