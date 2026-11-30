"""Fig. 5 (v8): what remains unclassified in TED.

  a  ribbons from the TED v1.1 label of each domain without a superfamily (Foldseek topology, Foldclass topology, no label) to one outcome per domain
  b  a typical domain of each unresolved outcome (rules in analysis/natcomms_v7/30_fig5_outcomes.py and 35_fig5_gallery_candidates.py; renders in
     31_fig5_nearmiss_render.py and 36_fig5_gallery_render.py)
  c  per-species superfamily coverage before and after ContrasTED, by superkingdom
  d  putative novel superfamilies: median within-group TM-score and identity of the CATH-calibrated groups against CATH superfamilies
  e  an example group: its cluster representatives superposed, and the TM-score and HHsearch probability of each pair
  f  structure-based alignment of the example group's representatives, shaded by secondary structure
panel_c and panel_d (secondary-structure elements; looser cutoffs) are drawn in the supplementary figure nc8_sfig_unclassified.py.

Inputs: outputs/natcomms_v8/{outcome_crosstab.tsv, typical.json, nearmiss_curve.tsv, gallery/*_crop.png}; outputs/natcomms_v6/{nsse_hist.tsv,
species_coverage_v11.tsv, human_domains_v11.tsv, ntd_species_v11.tsv, conformal/final_curves.tsv}.

    uv run --frozen --no-sync python analysis/natcomms_v7/nc8_fig5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/natcomms_v6"))

import common as C  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

S = C.S
STEM = "nc8_fig5"
HEIGHT = 185.0  # a, b; c-e; f (core alignment)
V6, V8 = ROOT / "outputs/natcomms_v6", ROOT / "outputs/natcomms_v8"
NAVY, INK, RED, GOLD = S.NAVY, S.INK, S.RED, S.GOLD
NOVEL = "#00897B"  # candidate novel folds: own accent, distinct from red (no label, errors); also in 37_fig5_gallery_plddt_novel.py
PLDDT_KEY = (("> 90", "#0053D6"), ("70–90", "#65CBF3"), ("50–70", "#FFDB13"), ("< 50", "#FF7D45"))  # AlphaFold DB scheme
SOURCE: list[dict] = []
SOURCES = [("Foldseek topology", C.SKY), ("Foldclass topology", C.MINT), ("No label", RED)]
OUT = [  # outcome, label, colour, gallery key
    ("ContrasTED superfamily", "ContrasTED superfamily", GOLD, None),
    ("Foldseek superfamily", "Foldseek superfamily", C.tint(GOLD, 0.5), None),
    ("Near miss", "Near miss, d 0.25–0.30", "#8C90C0", "nearmiss"),
    ("Fold only", "Fold label only", "#7E9DB2", "foldonly"),
    ("Short", "Short, < 6 SSEs", "#9EA2A9", "short"),
    ("Low confidence or non-globular", "Failed quality filters", "#6B6F76", "lowconf"),
    ("Matches known structure", "Matches a known structure", "#B49A78", "match"),
    ("Candidate novel fold", "Candidate novel fold", NOVEL, "novel"),
]


def src(**kw) -> None:
    SOURCE.append(kw)


def style(ax, grid: str = "x") -> None:
    S.apply_style(ax, grid)
    ax.tick_params(colors=INK)


# ------------------------------------------------------------------ a: ribbons
def panel_a(cv, top: float) -> None:
    ct = pd.read_csv(V8 / "outcome_crosstab.tsv", sep="\t", index_col=0)
    total = int(ct.values.sum())
    assert total == 121_851_827, total
    H, gap_s, gap_o, MIN = 62.0, 2.4, 1.6, 0.7
    k = min((H - gap_s * (len(SOURCES) - 1)) / total, (H - gap_o * (len(OUT) - 1) - MIN * 2) / total)
    xs0, xs1, xo0, xo1 = 30.0, 35.0, 104.0, 109.0
    y0 = top + 5.0
    sy, y = {}, y0
    for nm, col in SOURCES:
        n = int(ct.loc[nm].sum())
        h = n * k
        C.rect(cv, xs0, y, xs1 - xs0, h, col, edge="none")
        C.T(cv, xs0 - 1.6, y + h / 2 - 1.5, nm, ha="right", weight="bold")
        C.T(cv, xs0 - 1.6, y + h / 2 + 1.6, f"{n / 1e6:.1f} M", ha="right")
        sy[nm] = y
        y += h + gap_s
        src(panel="a", source=nm, domains=n)
    oy, y = {}, y0
    for key, lab, col, _ in OUT:
        n = int(ct[key].sum())
        h = max(n * k, MIN)
        C.rect(cv, xo0, y, xo1 - xo0, h, col, edge="none")
        oy[key] = [y, h, n]
        share = 100 * n / total
        num = f"{n / 1e6:.1f} M" if n >= 1e6 else f"{n / 1e6:.2f} M"
        nov = key == "Candidate novel fold"
        C.T(cv, xo1 + 1.6, y + h / 2, lab, weight="bold", color=NOVEL if nov else INK)
        C.T(cv, xo1 + 52.0, y + h / 2, num, ha="right")
        C.T(cv, xo1 + 64.0, y + h / 2, f"{share:.1f}%" if share >= 1 else f"{share:.2f}%", ha="right", weight="bold" if nov else "normal",
            color=NOVEL if nov else INK)
        src(panel="a", outcome=key, domains=n, pct=round(share, 3))
        y += h + gap_o
    t = np.linspace(0, 1, 60)
    s_ = t * t * (3 - 2 * t)
    xx = xs1 + (xo0 - xs1) * t
    run_o = {key: oy[key][0] for key in oy}
    for key, lab, col, _ in OUT:
        ntot = oy[key][2]
        for nm, scol in SOURCES:
            n = int(ct.loc[nm, key])
            if n == 0:
                continue
            ha = n * k
            hb = oy[key][1] * n / ntot
            a0, b0 = sy[nm], run_o[key]
            top_ = a0 + (b0 - a0) * s_
            bot_ = (a0 + ha) + ((b0 + hb) - (a0 + ha)) * s_
            assigned = key in ("ContrasTED superfamily", "Foldseek superfamily")
            cv.fill(np.r_[xx, xx[::-1]], np.r_[top_, bot_[::-1]], facecolor=col if assigned else C.tint(col, 0.45), alpha=0.9 if assigned else 0.55, lw=0, zorder=1)
            sy[nm] += ha
            run_o[key] += hb
            src(panel="a", source=nm, outcome=key, domains=n)
    C.T(cv, (xs0 + xs1) / 2, top + 1.8, "TED v1.1", ha="center", weight="bold")
    C.T(cv, (xo0 + xo1) / 2, top + 1.8, "Outcome", ha="center", weight="bold")


# ------------------------------------------------------------------ b: gallery
def panel_b(fig, cv, top: float) -> None:
    typ = json.loads((V8 / "typical.json").read_text())
    meta = json.loads((V8 / "gallery/gallery_meta.json").read_text())
    cand = pd.read_csv(V8 / "candidates.tsv", sep="\t").query("rank == 0").set_index("key")
    lc, mt = cand.loc["lowconf"], cand.loc["match_pdb"]
    allc = pd.read_csv(V8 / "candidates.tsv", sep="\t")
    ng = allc[(allc.key == "nonglob") & (allc["rank"] == 3)].iloc[0]  # chosen after review: extended, no packed core (37_fig5_...py)
    nv = allc[(allc.key == "novel") & (allc["rank"] == 5)].iloc[0]  # chosen after review: most compact, clearly folded of the eight (37_fig5_...py)
    tiles = [  # gallery image, label, caption, colour, source-data fields
        ("nearmiss", "Near miss", f"d {typ['Near miss']['d']:.2f} · TM {meta['nearmiss']['tm_query']:.2f}", INK,
         dict(id=meta["nearmiss"]["query"], ref=meta["nearmiss"]["ref"], tm=meta["nearmiss"]["tm_query"], distance=round(typ["Near miss"]["d"], 3))),
        ("foldonly", "Fold label only", f"TM {meta['foldonly']['tm_query']:.2f} to CATH", INK,
         dict(id=meta["foldonly"]["query"], ref=meta["foldonly"]["ref"], tm=meta["foldonly"]["tm_query"])),
        ("short", "Short", f"{typ['Short']['nres']} aa · {typ['Short']['nsse']} SSEs", INK,
         dict(row=typ["Short"]["row"], nres=typ["Short"]["nres"], nsse=typ["Short"]["nsse"])),
        ("nonglob", "Non-globular", f"{int(ng.nres)} aa · {int(ng.nsse)} SSEs", INK,
         dict(id=ng.id, row=int(ng.store_row), bucket=int(ng.bucket), note="rank 3 of the class-median candidates; most extended with fewest long-range contacts")),
        ("lowconf", "Low confidence", f"{int(lc.nres)} aa · pLDDT {lc.plddt:.0f}", INK, dict(id=lc.id, row=int(lc.store_row), plddt=float(lc.plddt))),
        ("match", "Known structure", f"TM {meta['match']['tm_query']:.2f} to PDB", INK,
         dict(id=mt.id, ref="3c5i chain C", tm=meta["match"]["tm_query"])),
        ("novel", "Candidate novel fold", f"{int(nv.nres)} aa · pLDDT {nv.plddt:.0f}", NOVEL,
         dict(id=nv.id, row=int(nv.store_row), nres=int(nv.nres), plddt=float(nv.plddt), note="rank 5 of the class-median candidates; most compact")),
    ]
    w, gap, x, hmax = 23.4, 2.0, 2.6, 18.0
    for g, lab, cap, col, extra in tiles:
        img = mpimg.imread(V8 / f"gallery/{g}_crop.png")
        ww = min(w, hmax * img.shape[1] / img.shape[0])
        hh = ww * img.shape[0] / img.shape[1]
        ax = S.axes_mm(fig, x + (w - ww) / 2, top + 3.0 + (hmax - hh) / 2, ww, hh)
        ax.imshow(img)
        ax.axis("off")
        C.T(cv, x + w / 2, top + 24.5, lab, ha="center", weight="bold", color=col)
        C.T(cv, x + w / 2, top + 28.0, cap, ha="center")
        src(panel="b", tile=lab, caption=cap, **{k: (str(v) if isinstance(v, str) else v) for k, v in extra.items()})
        if g == "lowconf":  # pLDDT key under the low-confidence tile, which is coloured by per-residue pLDDT
            kx = x + w / 2 - 16.5
            C.T(cv, kx, top + 32.0, "pLDDT", weight="bold")
            kx += 10.2
            for lab_k, hex_k in PLDDT_KEY:
                C.rect(cv, kx, top + 30.9, 2.2, 2.2, hex_k, edge="none")
                C.T(cv, kx + 2.8, top + 32.0, lab_k)
                kx += 2.8 + 1.65 * len(lab_k) + 1.6
        x += w + gap


# ------------------------------------------------------------------ c: secondary-structure elements
def panel_c(fig, top: float) -> None:
    full = pd.read_csv(V6 / "nsse_hist.tsv", sep="\t")
    h = full[full["nsse"] <= 20]
    ax = S.axes_mm(fig, 13.0, top + 6.0, 40.0, 27.0)
    x = h["nsse"].to_numpy()
    for col, key, lab, yl in ((RED, "unclassified", "Unclassified", 13.2), (GOLD, "ted_superfamily", "TED superfamily", 10.8)):
        v = full[key].to_numpy(dtype=float)
        pct = 100 * h[key].to_numpy(dtype=float) / v.sum()
        ax.fill_between(x, pct, step="mid", color=C.tint(col, 0.6), alpha=0.5, lw=0)
        ax.step(x, pct, where="mid", color=col, lw=1.2)
        lt6 = 100 * full.loc[full.nsse < 6, key].sum() / v.sum()
        ax.text(7.5, yl, f"{lab}: {lt6:.0f}% < 6", fontsize=S.FS_TICK, color=col if key == "unclassified" else "#9a6a00", weight="bold")
        src(panel="c", group=lab, domains=int(v.sum()), pct_lt6_sse=round(float(lt6), 2))
    ax.axvline(5.5, color=INK, lw=0.6, ls=(0, (2, 2)))
    style(ax, "y")
    ax.set(xlim=(-0.5, 20.5), ylim=(0, 14.5), xticks=[0, 5, 10, 15, 20], yticks=[0, 5, 10])
    ax.set_xlabel("Secondary-structure elements", labelpad=1.5)
    ax.set_ylabel("Domains (%)", labelpad=1.5)


# ------------------------------------------------------------------ d: looser cutoffs
def panel_d(fig, top: float) -> None:
    t = pd.read_csv(V8 / "nearmiss_curve.tsv", sep="\t")  # same partition as a (32_fig5_nearmiss_curve.py)
    cf = pd.read_csv(V6 / "conformal/final_curves.tsv", sep="\t")
    cf["d"] = cf["d"].round(4)
    cf = cf.set_index("d")
    cut = np.r_[0.25, t.d_hi.to_numpy()]
    add = np.r_[0.0, np.cumsum(t.domains.to_numpy())] / 1e6
    near = int(t.loc[t.d_hi <= 0.30 + 1e-9, "domains"].sum() - t.loc[t.d_hi <= 0.30 + 1e-9, "novel_fold"].sum())
    ct = pd.read_csv(V8 / "outcome_crosstab.tsv", sep="\t", index_col=0)
    assert near == int(ct["Near miss"].sum()), (near, int(ct["Near miss"].sum()))
    ax = S.axes_mm(fig, 76.0, top + 6.0, 40.0, 27.0)
    ax.axvspan(0.25, 0.30, color=C.tint("#8C90C0", 0.6), lw=0, zorder=0)
    ax.text(0.275, 33.0, "Near miss", fontsize=S.FS_TICK, ha="center", va="top", color="#4F5388", weight="bold")
    ax.plot(cut, add, color=NAVY, lw=1.4, zorder=2)
    for c, dx, dy, ha in ((0.30, -0.003, 3.5, "right"), (0.35, 0.006, -1.4, "left")):
        a = float(np.interp(c, cut, add))
        bnd = 100 * float(cf.loc[round(c, 4), "absent_bound"])
        ax.scatter([c], [a], s=20, color=NAVY, zorder=3, edgecolor="white", linewidth=0.5)
        ax.text(c + dx, a + dy, f"+{a:.1f} M\nerror ≤ {bnd:.0f}%", fontsize=S.FS_TICK, ha=ha, va="bottom" if dy > 0 else "top", color=INK,
                linespacing=1.05)
        src(panel="d", cutoff=c, additional_domains_millions=round(a, 3), absent_superfamily_bound_pct=round(bnd, 2))
    style(ax, "y")
    ax.set(xlim=(0.25, 0.40), ylim=(0, 34), xticks=[0.25, 0.30, 0.35, 0.40], yticks=[0, 10, 20, 30])
    ax.set_xlabel("ContrasTED distance cutoff", labelpad=1.5)
    ax.set_ylabel("Additional domains (M)", labelpad=1.5)


# ------------------------------------------------------------------ e: coverage across species
def panel_e(fig, cv, top: float, x0: float = 140.0, panel: str = "e") -> None:
    sp = pd.read_csv(V6 / "species_coverage_v11.tsv", sep="\t")
    sp["before"] = 100 * sp.b0 / sp.n
    sp["after"] = 100 * (sp.b0 + sp.b1) / sp.n
    ax = S.axes_mm(fig, x0, top + 6.0, 38.0, 27.0)
    xs = np.linspace(20, 95, 300)
    for i, kd in enumerate(("Bacteria", "Archaea", "Eukaryota")):
        s = sp[sp.superkingdom == kd]
        base = 2 - i
        for key, fill in (("after", True), ("before", False)):
            dens = gaussian_kde(s[key])(xs)
            dens = 0.85 * dens / dens.max()
            if fill:
                ax.fill_between(xs, base, base + dens, color=C.tint(NAVY, 0.55), alpha=0.85, lw=0, zorder=2)
                ax.plot(xs, base + dens, color=NAVY, lw=0.9, zorder=3)
            else:
                ax.plot(xs, base + dens, color=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=4)
        ax.text(94, base + 0.62, kd, fontsize=S.FS_TICK, color=INK, weight="bold", ha="right")
        src(panel=panel, superkingdom=kd, species=len(s), median_before=round(float(s.before.median()), 2), median_after=round(float(s.after.median()), 2))
    marks = []
    h = pd.read_csv(V6 / "human_domains_v11.tsv", sep="\t")
    marks.append(("Human", 100 * (h.bucket == 0).mean(), 100 * h.bucket.isin([0, 1]).mean()))
    n = pd.read_csv(V6 / "ntd_species_v11.tsv", sep="\t")
    marks.append(("NTD", 100 * n.b0.sum() / n.n.sum(), 100 * (n.b0.sum() + n.b1.sum()) / n.n.sum()))
    for (lab, b4, af), yy in zip(marks, (-0.22, -0.55), strict=True):
        ax.annotate("", xy=(af, yy), xytext=(b4, yy), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8, mutation_scale=5,
                                                                         shrinkA=2.2, shrinkB=2.2), zorder=5)
        ax.scatter([b4], [yy], s=12, facecolor="white", edgecolor=NAVY, linewidth=0.8, zorder=6, clip_on=False)
        ax.scatter([af], [yy], s=12, color=NAVY, zorder=6, clip_on=False)
        ax.text(b4 - 1.8, yy, lab, fontsize=S.FS_TICK, ha="right", va="center", color=INK, weight="bold")
        src(panel=panel, group=lab, before=round(b4, 2), after=round(af, 2))
    ax.set(xlim=(20, 95), ylim=(-0.75, 3.0), yticks=[], xticks=[25, 50, 75])
    ax.set_xlabel("Domains with a superfamily (%)", labelpad=1.5)
    style(ax, "x")
    ax.spines["left"].set_visible(False)
    cv.plot([x0 - 6.0, x0 - 2.0], [top + 2.2, top + 2.2], color=INK, lw=0.8, ls=(0, (2, 1.5)))
    C.T(cv, x0 - 1.0, top + 2.2, "TED v1.1")
    cv.add_patch(Rectangle((x0 + 13.0, top + 1.2), 2.8, 2.0, facecolor=C.tint(NAVY, 0.55), edgecolor=NAVY, lw=0.6))
    C.T(cv, x0 + 16.8, top + 2.2, "With ContrasTED")


# ------------------------------------------------------------------ f-h: putative superfamilies among candidate new folds
# CATH-calibrated grouping (analysis/sf_grouping/02_calibrate.py iteration 3, inputs from 05_fig5_groups.py): logistic P(same superfamily) from
# Foldseek and HHsearch pair features trained on CATH, average linkage at the cutoff that best matches CATH within-superfamily TM-score and
# identity distributions with held-out pair precision >= 0.90.
SFG = ROOT / "outputs/sf_grouping_2026-11-16/fig5"
GROUPS_TSV = SFG / "groups.tsv"
CATH_SF_TSV = SFG / "cath_superfamilies.tsv"
DIST_TSV = SFG / "distributions.tsv"
EXAMPLE_GROUP = 4748  # compact group close to a typical CATH superfamily; selection in analysis/sf_grouping/05_fig5_groups.py
EXAMPLE_PFAM = "DUF8219"  # PF26656 annotates both clusters (outputs/natcomms_v2/fig5/annotation/units_annotation.tsv); not used in the grouping
EXAMPLE_NAME = "DUF8219 / Imm19-like"  # the larger cluster also carries InterPro IPR029086, Immunity protein 19
EXAMPLE_D = 0.404  # ContrasTED cosine distance between the two cluster representatives (outputs/natcomms_v2/novel_groups/units.npz rep_vecs)
KINGDOM = {"AF-A0A2H3GX88-F1-model_v4_TED01": "eukaryotic", "AF-A0A2P8D316-F1-model_v4_TED01": "bacterial"}  # >90% of members (units_annotation)
PLUM = "#A8327A"  # CATH reference colour, as in Figs. 3e and 4f and panel b


def panel_f(fig, top: float) -> None:
    """Every candidate group and every CATH superfamily (>= 2 representatives) as a point: median within-group TM-score against median identity."""
    g = pd.read_csv(GROUPS_TSV, sep="\t")
    cs = pd.read_csv(CATH_SF_TSV, sep="\t")
    ax = S.axes_mm(fig, 72.0, top + 6.0, 36.0, 27.0)
    ax.scatter(100 * cs.median_aa_identity, cs.median_max_tm, s=6, facecolor="none", edgecolor=C.tint(PLUM, 0.35), linewidth=0.45, zorder=2)
    ex = g.group == EXAMPLE_GROUP
    ax.scatter(100 * g.loc[~ex, "median_aa_identity"], g.loc[~ex, "median_max_tm"], s=5, color=S.GREY_LIGHT, edgecolor="none", alpha=0.9, zorder=3)
    r = g.loc[ex].iloc[0]
    ax.scatter([100 * r.median_aa_identity], [r.median_max_tm], s=24, color=NOVEL, edgecolor="white", linewidth=0.4, zorder=5)
    # key above the axes, so no point is hidden
    ax.scatter([0.03], [1.23], s=5, color=S.GREY_LIGHT, edgecolor="none", transform=ax.transAxes, clip_on=False)
    ax.text(0.07, 1.23, f"{len(g)} putative novel SFs", transform=ax.transAxes, ha="left", va="center", fontsize=S.FS_TICK, color=INK)
    ax.scatter([0.03], [1.11], s=6, facecolor="none", edgecolor=C.tint(PLUM, 0.35), linewidth=0.45, transform=ax.transAxes, clip_on=False)
    ax.text(0.07, 1.11, f"{len(cs)} CATH SFs", transform=ax.transAxes, ha="left", va="center", fontsize=S.FS_TICK, color=PLUM)
    ax.set(xlim=(0, 60), ylim=(0.1, 1.02), xticks=[0, 20, 40, 60], yticks=[0.2, 0.6, 1.0])
    ax.set_xlabel("Median sequence identity (%)", labelpad=1.5)
    ax.set_ylabel("Median TM-score\nwithin group", labelpad=1.5, linespacing=1.0)
    style(ax, None)
    for row in g.itertuples():
        src(panel="d", set="candidate group", id=int(row.group), clusters=int(row.n_units), domains=int(row.n_domains), median_tm=row.median_max_tm,
            median_identity=row.median_aa_identity)
    for row in cs.itertuples():
        src(panel="d", set="CATH superfamily", id=row.sf, clusters=int(row.n_reps), median_tm=row.median_max_tm, median_identity=row.median_aa_identity)


def panel_g(fig, cv, top: float, x0: float = 118.0, panel: str = "e") -> None:
    """Example group: its cluster representatives superposed (render: analysis/sf_grouping/05_fig5_groups.py), and every pair of them with the
    TM-score, identity and the HHsearch probability between their sequence profiles."""
    g = pd.read_csv(GROUPS_TSV, sep="\t").set_index("group").loc[EXAMPLE_GROUP]
    pr = pd.read_csv(SFG / "example_pairs.tsv", sep="\t")
    ref = json.loads((SFG / "example_group.json").read_text())["reference"]
    img = mpimg.imread(SFG / f"overlay/group_{EXAMPLE_GROUP}/overlay_cropped.png")
    C.T(cv, x0, top + 2.0, f"Putative novel SF: {EXAMPLE_NAME}", weight="bold", color=NOVEL)
    C.T(cv, x0, top + 5.6, f"{int(g.n_domains)} domains")
    hh = 27.0
    ww = min(hh * img.shape[1] / img.shape[0], 27.0)
    ax = S.axes_mm(fig, x0 - 1.0, top + 8.5, ww, hh)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    units = sorted(set(pr.a) | set(pr.b))
    units = [ref] + [u for u in units if u != ref]
    info = {}
    for r in pr.itertuples():
        info[r.a] = (r.nres_a, r.domains_a)
        info[r.b] = (r.nres_b, r.domains_b)
    if len(units) == 2:
        pos = {units[0]: (0.05, 0.86), units[1]: (0.05, 0.14)}
    else:
        pos = {units[0]: (0.5, 0.84), units[1]: (0.05, 0.16), units[2]: (0.95, 0.16)}
    lx = S.axes_mm(fig, x0 + 27.0, top + 8.5, 30.0, 27.0)
    lx.set(xlim=(-0.2, 1.2), ylim=(-0.3, 1.08))
    lx.axis("off")
    for r in pr.itertuples():
        (xa, ya), (xb, yb) = pos[r.a], pos[r.b]
        lx.plot([xa, xb], [ya, yb], color=NOVEL, lw=0.4 + 1.6 * r.hh_prob / 100, alpha=0.8, solid_capstyle="round", zorder=1)
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        if len(units) == 2:
            lx.text(mx + 0.12, my, f"TM {r.tm_max:.2f}\nidentity {100 * r.fident:.0f}%\nHHsearch {r.hh_prob:.0f}%",
                    ha="left", va="center", fontsize=S.FS_TICK, color=INK, linespacing=1.1, zorder=3)
        else:
            bottom = abs(ya - yb) < 0.1
            dy = 0.2 if bottom else 0.0
            dx = 0.0 if bottom else (-0.31 if mx < 0.5 else 0.31)
            lx.text(mx + dx, my + dy, f"TM {r.tm_max:.2f}\nHH {r.hh_prob:.0f}%", ha="center", va="center", fontsize=S.FS_TICK, color=INK,
                    linespacing=1.0, zorder=3)
        src(panel=panel, pair=f"{r.a}|{r.b}", tm=r.tm_max, identity=r.fident, p_same_sf=round(r.p, 3), hhsearch_prob=r.hh_prob,
            hhsearch_evalue=r.hh_evalue)
    for u, (x, y) in pos.items():
        filled = u == ref
        lx.scatter([x], [y], s=26, color=NOVEL if filled else C.tint(NOVEL, 0.65), edgecolor="white", linewidth=0.5, zorder=4)
        n, d = info[u]
        lx.text(x, y + (0.09 if y > 0.5 else -0.1), f"{d} dom., {KINGDOM.get(u, '')}".rstrip(", "), ha="center" if len(units) > 2 else "left",
                va="bottom" if y > 0.5 else "top", fontsize=S.FS_TICK, color=S.GREY, zorder=4)
    src(panel=panel, group=EXAMPLE_GROUP, clusters=int(g.n_units), domains=int(g.n_domains), median_tm=g.median_max_tm,
        median_identity=g.median_aa_identity, render=f"outputs/sf_grouping_2026-11-16/fig5/overlay/group_{EXAMPLE_GROUP}/render.pml")


HELIX_BG, STRAND_BG = "#D6EBC6", "#C9E0F2"  # residue shading (helix, strand), as in common alignment figures
HELIX_FG, STRAND_FG = "#6FA855", "#4A8CC4"  # secondary-structure cartoon
SIMILAR = ["ILVM", "FYW", "KRH", "DE", "ST", "NQ", "AG"]


def panel_i(cv, top: float, panel: str = "f") -> None:
    """Structure-based alignment of the example group's representatives (analysis/sf_grouping/06_fig5_alignment.py), shaded by secondary
    structure, with the reference's secondary structure drawn above each block and identical (*) or similar (:) columns marked below."""
    from matplotlib.patches import Polygon

    al = pd.read_csv(SFG / "core_alignment.tsv", sep="\t", keep_default_na=False, dtype={"core": str})
    ref = al.name.iloc[0]
    n = len(al.seq.iloc[0])
    pitch, row_h = 2.0, 3.0
    x_seq = 43.0
    nb = -(-n // 62)
    step = -(-n // nb)
    blocks = [(k, min(k + step, n)) for k in range(0, n, step)]
    y = top + 3.0
    labels = {r.name: r.name.replace("AF-", "").split("-F1-")[0] for r in al.itertuples()}
    tags = {r.name: KINGDOM.get(r.cluster, "") for r in al.itertuples()}
    for b0, b1 in blocks:
        # secondary-structure cartoon of the reference
        ss = al.ss.iloc[0][b0:b1]
        c = 0
        while c < len(ss):
            k = c
            while k < len(ss) and ss[k] == ss[c]:
                k += 1
            xa, xb = x_seq + c * pitch, x_seq + k * pitch
            if ss[c] == "H" and k - c >= 3:
                t = np.linspace(0, 1, 60)
                cv.plot(xa + t * (xb - xa), y + 1.1 - 0.8 * np.sin(t * (k - c) / 3.6 * 2 * np.pi), color=HELIX_FG, lw=1.1, solid_capstyle="round")
            elif ss[c] == "E" and k - c >= 2:
                cv.add_patch(Polygon([(xa, y + 0.75), (xb - 1.2, y + 0.75), (xb - 1.2, y + 0.2), (xb, y + 1.1), (xb - 1.2, y + 2.0),
                                      (xb - 1.2, y + 1.45), (xa, y + 1.45)], closed=True, facecolor=STRAND_FG, edgecolor="none"))
            else:
                cv.plot([xa, xb], [y + 1.1, y + 1.1], color=S.GREY_LIGHT, lw=0.6)
            c = k
        y += 2.8
        for r in al.itertuples():
            seq, sse = r.seq, r.ss
            before = len(seq[:b0].replace("-", ""))
            first = r.start + before
            last = first + len(seq[b0:b1].replace("-", "")) - 1
            C.T(cv, 2.0, y + row_h / 2, labels[r.name], color=NOVEL if r.name == ref else INK, va="center")
            C.T(cv, 21.5, y + row_h / 2, tags[r.name], color=S.GREY, va="center")
            C.T(cv, x_seq - 1.0, y + row_h / 2, f"{first}", ha="right", va="center", color=S.GREY)
            C.T(cv, x_seq + (b1 - b0) * pitch + 1.0, y + row_h / 2, f"{last}", ha="left", va="center", color=S.GREY)
            for c in range(b0, b1):
                x = x_seq + (c - b0) * pitch
                bg = HELIX_BG if sse[c] == "H" else STRAND_BG if sse[c] == "E" else None
                if bg:
                    cv.add_patch(Rectangle((x, y + 0.2), pitch, row_h - 0.4, facecolor=bg, edgecolor="none", zorder=1))
                cv.text(x + pitch / 2, y + row_h / 2, seq[c], ha="center", va="center", fontsize=S.FS_TICK, family="DejaVu Sans Mono",
                        color=INK if seq[c] != "-" and r.core[c] == "1" else S.GREY, zorder=2)
            for ins in filter(None, r.inserts.split(";")):
                col, ln = (int(v) for v in ins.split(":"))
                if b0 < col < b1:
                    xi = x_seq + (col - b0) * pitch
                    cv.plot([xi, xi], [y + 0.2, y + row_h - 0.2], color=S.MUTED, lw=0.6, zorder=3)
            y += row_h
        for c in range(b0, b1):
            col = {q[c] for q in al.seq}
            mark = "*" if len(col) == 1 and "-" not in col else ":" if "-" not in col and any(col <= set(g) for g in SIMILAR) else ""
            if mark:
                cv.text(x_seq + (c - b0) * pitch + pitch / 2, y + 1.5, mark, ha="center", va="center", fontsize=S.FS_TICK, color=INK,
                        family="DejaVu Sans Mono")
        y += 3.0
    for r in al.itertuples():
        src(panel=panel, name=r.name, start=r.start, end=r.end, aligned=r.seq, secondary_structure=r.ss, omitted_inserts=r.inserts)


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 1.0, "a")
    panel_a(cv, 2.0)
    r2 = 76.0
    S.letter(fig, 0.5, r2, "b")
    panel_b(fig, cv, r2)
    r3 = 116.0
    S.letter(fig, 0.5, r3, "c")
    S.letter(fig, 58.0, r3, "d")
    S.letter(fig, 114.0, r3, "e")
    panel_e(fig, cv, r3, x0=13.0, panel="c")
    panel_f(fig, r3)
    panel_g(fig, cv, r3, x0=118.0, panel="e")
    r4 = 160.0
    S.letter(fig, 0.5, r4, "f")
    panel_i(cv, r4, panel="f")
    C.save(fig, STEM, SOURCE)


if __name__ == "__main__":
    build()
