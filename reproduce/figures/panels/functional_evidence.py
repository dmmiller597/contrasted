"""Functional evidence for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from reproduce.figures.panels import common as C  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

S = C.S
STEM = "functional_evidence"
HEIGHT = 144.0
MODEL_EVALUATION, FUNCTIONAL_EVIDENCE = ROOT / "outputs/analysis/model_evaluation", ROOT / "outputs/analysis/functional_evidence"
NAVY, INK, RED = S.NAVY, S.INK, S.RED
HOM, ANA = S.GOLD, "#009E73"  # Fig. 2c: same superfamily, same topology
GREY_TRACK = "#E4E5E7"
TEAL, PLUM, SPHERE, LIG = "#0E8C8C", "#A8327A", "#222222", "#29304C"  # Fig. 3e query and reference colours
SOURCE: list[dict] = []
CLADES = {
    "Kinetoplastids": ("Leishmania", "Trypanosoma"),
    "Nematodes": ("Ancylostoma", "Ascaris", "Brugia", "Dracunculus", "Necator", "Onchocerca", "Strongyloides", "Trichuris", "Wuchereria"),
    "Trematodes": ("Clonorchis", "Fasciola", "Opisthorchis", "Paragonimus", "Schistosoma"),
    "Cestodes": ("Echinococcus", "Taenia"),
    "Bacterial pathogens": ("Chlamydia", "Mycobacterium", "Treponema"),
}


def src(**kw) -> None:
    SOURCE.append(kw)


def cov(counts: pd.Series) -> tuple[float, float, int]:
    n = int(counts.sum())
    return 100 * counts["b0"] / n, 100 * (counts["b0"] + counts["b1"]) / n, n


def style(ax, grid: str = "x") -> None:
    S.apply_style(ax, grid)
    ax.tick_params(colors=INK)


# ------------------------------------------------------------------ a: coverage by proteome
def panel_a(fig) -> None:
    g = pd.read_csv(MODEL_EVALUATION / "groups_bucket_counts.tsv", sep="\t", index_col=0)
    ntd = pd.read_csv(MODEL_EVALUATION / "ntd_species_v11.tsv", sep="\t")
    sp = pd.read_csv(MODEL_EVALUATION / "species_coverage_v11.tsv", sep="\t")
    rows = [("All TED domains", *cov(g.loc["All TED domains"]), "plain")]
    b, a = 100 * sp["b0"] / sp["n"], 100 * (sp["b0"] + sp["b1"]) / sp["n"]
    rows.append((f"Species, median (n = {len(sp):,})", float(b.median()), float(a.median()), None, "plain"))
    for k in ("Bacteria", "Archaea", "Eukaryota"):
        rows.append((k, *cov(g.loc[k]), "plain"))
    rows.append(("Human, reviewed", *cov(g.loc["Human, reviewed proteins"]), "bold"))
    rows.append(("Human, Mendelian disease", *cov(g.loc["Human, Mendelian disease proteins"]), "bold"))
    for k, lab in (("Mus musculus", "Mouse"), ("Saccharomyces cerevisiae", "Yeast"), ("Arabidopsis thaliana", "Arabidopsis"), ("Escherichia coli", "E. coli")):
        rows.append((lab, *cov(g.loc[k]), "plain"))
    rows.append(("NTD pathogens, 42 species", *cov(g.loc["NTD pathogens (42 species)"]), "bold"))
    for cl, pre in CLADES.items():
        sel = ntd[ntd["species"].str.startswith(pre)]
        tot = sel[[f"b{k}" for k in range(28)]].sum(axis=1).sum()
        rows.append((cl, 100 * sel["b0"].sum() / tot, 100 * (sel["b0"].sum() + sel["b1"].sum()) / tot, int(tot), "plain"))
    ax = S.axes_mm(fig, 41.0, 7.0, 49.0, 66.0)
    n = len(rows)
    for i, (lab, b0, a0, nn, _) in enumerate(rows):
        y = n - 1 - i
        ax.plot([b0, a0], [y, y], color=GREY_TRACK, lw=2.2, zorder=1, solid_capstyle="round")
        ax.scatter([b0], [y], s=15, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3)
        ax.scatter([a0], [y], s=15, color=NAVY, zorder=4)
        src(panel="a", group=lab, domains=nn if nn is not None else "", ted_v11_pct=round(b0, 2), with_contrasted_pct=round(a0, 2))
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    for lab, r in zip(ax.get_yticklabels(), rows[::-1]):
        if r[4] == "bold":
            lab.set_fontweight("bold")
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(35, 80)
    ax.set_xticks([40, 50, 60, 70, 80])
    ax.set_xlabel("Domains with a superfamily (%)", labelpad=1.5)
    style(ax, "x")
    ax.tick_params(axis="y", length=0)
    for cut in (4.5, 6.5, 10.5):
        ax.axhline(n - 1 - cut, color=GREY_TRACK, lw=0.5, zorder=0)
    ax.scatter([], [], s=15, facecolor="white", edgecolor=INK, linewidth=0.7, label="TED v1.1")
    ax.scatter([], [], s=15, color=NAVY, label="With ContrasTED")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.3, frameon=False)


# ------------------------------------------------------------------ b: first superfamily
def panel_b(fig, cv) -> None:
    t = pd.read_csv(FUNCTIONAL_EVIDENCE / "first_assignments/summary.tsv", sep="\t")  # no_hit_proteins = proteins with TED domains but no TED v1.1 superfamily
    named = pd.read_csv(FUNCTIONAL_EVIDENCE / "first_assignments/summary_named.tsv", sep="\t")[["species", "name"]].astype({"species": str})
    hum = t[t["group"] == "human_reviewed"].iloc[0]
    ntd = t[t["group"] == "ntd"].astype({"species": str}).merge(named, on="species", how="left")
    rows = [("Human, reviewed", int(hum["first_sf"]), int(hum["no_hit_proteins"]), True),
            ("NTD pathogens, 42 species", int(ntd["first_sf"].sum()), int(ntd["no_hit_proteins"].sum()), True)]
    for r in ntd.sort_values("first_sf", ascending=False).head(5).itertuples():
        rows.append((r.name, int(r.first_sf), int(r.no_hit_proteins), False))
    x0, w, y0, step, h = 104.0, 40.0, 15.5, 7.6, 2.8
    C.T(cv, x0, y0 - 8.4, "Proteins without a TED superfamily", weight="bold")
    C.T(cv, x0, y0 - 5.2, "that gain their first one from ContrasTED")
    for i, (lab, k, none, bold) in enumerate(rows):
        y = y0 + 2.2 + i * step + (1.8 if i >= 2 else 0.0)
        share = k / none
        C.T(cv, x0, y - 1.6, lab, weight="bold" if bold else "normal", style="normal" if bold else "italic")
        C.rect(cv, x0, y, w, h, GREY_TRACK, edge="none")
        C.rect(cv, x0, y, w * share / 0.25, h, NAVY, edge="none")
        C.T(cv, x0 + w + 1.6, y + h / 2, f"{k:,}", weight="bold")
        C.T(cv, x0 + w + 10.6, y + h / 2, f"of {none:,} ({100 * share:.0f}%)")
        src(panel="b", group=lab, first_superfamily=k, proteins_without_superfamily=none, pct=round(100 * share, 2))
    ya = y0 + 2.2 + len(rows) * step + 1.8 - 2.4
    cv.plot([x0, x0 + w], [ya, ya], color=INK, lw=0.5)
    for v in (0, 0.1, 0.2):
        xv = x0 + w * v / 0.25
        cv.plot([xv, xv], [ya, ya + 0.9], color=INK, lw=0.5)
        C.T(cv, xv, ya + 2.9, f"{int(100 * v)}", ha="center")
    C.T(cv, x0 + w / 2, ya + 6.4, "Proteins (%)", ha="center")
    src(panel="b", note="first superfamily = >= 1 TED domain, none with a TED v1.1 superfamily, >= 1 ContrasTED assignment")


# ------------------------------------------------------------------ c: catalytic and binding sites
def panel_c(fig, cv, top: float) -> None:
    """Two small dumbbell plots side by side (site types), shared row labels; the difference sits above each dumbbell."""
    act = pd.read_csv(FUNCTIONAL_EVIDENCE / "active_sites/e1b_summary.tsv", sep="\t").set_index("group")
    allsite = pd.read_csv(FUNCTIONAL_EVIDENCE / "functional_sites/e1b_summary.tsv", sep="\t").set_index("group")
    groups = [("gain_co_ct", "ContrasTED additions"), ("agreed_control", "TED superfamily")]
    x_left, w, gap, y_ax, h = 34.0, 23.0, 5.0, top + 11.5, 17.0
    for ci, (blab, tab) in enumerate((("Catalytic sites", act), ("Catalytic and\nbinding sites", allsite))):
        ax = S.axes_mm(fig, x_left + ci * (w + gap), y_ax, w, h)
        for yi, (gk, glab) in enumerate(groups):
            r = tab.loc[gk]
            y = 1 - yi
            ax.plot([r.excess_analogue, r.excess_homologue], [y, y], color=GREY_TRACK, lw=2.6, zorder=1, solid_capstyle="round")
            ax.scatter([r.excess_analogue], [y], s=24, color=ANA, zorder=3, edgecolor="white", linewidth=0.5)
            ax.scatter([r.excess_homologue], [y], s=24, color=HOM, zorder=4, edgecolor="white", linewidth=0.5)
            ax.text((r.excess_analogue + r.excess_homologue) / 2, y + 0.3, f"+{r.difference:.2f}", ha="center", va="bottom", fontsize=S.FS_TICK, color=INK, weight="bold")
            src(panel="c", sites=blab.replace("\n", " "), query_set=glab, domains=int(r.query_domains), proteins=int(r.query_proteins), homologue_pairs=int(r.hom_pairs),
                analogue_pairs=int(r.ana_pairs), excess_homologue=round(r.excess_homologue, 4), excess_analogue=round(r.excess_analogue, 4), difference=round(r.difference, 4),
                lo=round(r.lo, 4), hi=round(r.hi, 4))
        ax.set_ylim(-0.6, 1.75)
        ax.set_xlim(0.35, 0.9)
        ax.set_xticks([0.4, 0.6, 0.8])
        ax.set_yticks([1, 0])
        ax.set_yticklabels([g for _, g in groups] if ci == 0 else ["", ""])
        style(ax, "x")
        ax.tick_params(axis="y", length=0)
        if ci:
            ax.spines["left"].set_visible(False)
        C.T(cv, x_left + ci * (w + gap) + w / 2, y_ax - 3.2, blab, ha="center", weight="bold", linespacing=1.0)
    C.T(cv, x_left + w + gap / 2, y_ax + h + 7.4, "Site residues aligned to a reference site (excess)", ha="center")


# ------------------------------------------------------------------ d: disease variants
def panel_d(fig, cv, top: float) -> None:
    e5 = pd.read_csv(FUNCTIONAL_EVIDENCE / "variants/e5_summary.tsv", sep="\t")
    eb = pd.read_csv(FUNCTIONAL_EVIDENCE / "variant_burial/e5_summary.tsv", sep="\t")
    eb = eb[eb["set"] == "burial_subset_domain_x_burial_tertile"]
    sets = [(e5, "known_v11H", "TED superfamily", "all_domains"), (eb, "known_v11H", "Burial-matched", "burial"),
            (e5, "contrasted_called_any", "Assigned by ContrasTED", "all_domains")]
    ax = S.axes_mm(fig, 34.0, top + 7.0, 25.0, 34.0)
    ys, labels = [], []
    for i, (tab, cls, lab, tag) in enumerate(sets):
        y = -i
        for kind, col, dy in (("homologue", HOM, 0.16), ("analogue", ANA, -0.16)):
            r = tab[(tab["class"] == cls) & (tab["kind"] == kind)].iloc[0]
            est, lo, hi = float(r.OR_MH), float(r.lo), float(r.hi)
            lo_c, hi_c = max(lo, 0.31), min(hi, 5.6)
            ax.plot([lo_c, hi_c], [y + dy, y + dy], color=col, lw=1.2, zorder=2, solid_capstyle="butt")
            if hi > 5.6:
                ax.annotate("", xy=(6.0, y + dy), xytext=(5.4, y + dy), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=5))
            if lo < 0.31:
                ax.annotate("", xy=(0.3, y + dy), xytext=(0.33, y + dy), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=5))
            ax.scatter([est], [y + dy], s=22, color=col, zorder=3, edgecolor="white", linewidth=0.5)
            src(panel="d", set=tag, domains_class=lab, kind=kind, domains=int(r.domains), proteins=int(r.proteins), positions=int(r.positions), OR_MH=round(est, 3), lo=round(lo, 3),
                hi=round(hi, 3))
        ys.append(y)
        n_dom = int(tab[(tab["class"] == cls) & (tab["kind"] == "homologue")]["domains"].iloc[0])
        labels.append(f"{lab}\n(n = {n_dom:,})")
    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 3.5)
    ax.set_xticks([0.5, 1, 2])
    ax.set_xticklabels(["0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, linespacing=1.0)
    ax.set_ylim(-len(sets) + 0.45, 0.45)
    ax.set_xlabel("Odds ratio", labelpad=1.5)
    style(ax, "x")
    ax.tick_params(axis="y", length=0)


# ------------------------------------------------------------------ f: worked case
CASE = FUNCTIONAL_EVIDENCE / "usb1_example"


def motif_windows(flank: int = 5) -> list[tuple[str, str, int, int, list[int]]]:
    """Columns of the TM-align alignment around the two His-x-Thr/Ser motifs: (pathogen row, yeast row, first pathogen residue, first yeast residue,
    column offsets of His and Thr/Ser)."""
    L = (CASE / "tm_ld.txt").read_text().splitlines()
    i = [k for k, l in enumerate(L) if l.startswith('(":"')][0]
    a, b = L[i + 1], L[i + 3]
    qn, rn = list(range(4, 234)), list(range(74, 288))  # TED domain boundaries: L. donovani 4-233, USB1 74-287
    cols, qi, ri = [], 0, 0
    for x, z in zip(a, b):
        cols.append((x, qn[qi] if x != "-" else None, z, rn[ri] if z != "-" else None))
        qi += x != "-"
        ri += z != "-"
    out = []
    for his in (59, 189):
        k = [j for j, c in enumerate(cols) if c[1] == his][0]
        w = cols[k - flank : k + flank + 1]
        q0 = next(c[1] for c in w if c[1] is not None)
        r0 = next(c[3] for c in w if c[3] is not None)
        out.append(("".join(c[0] for c in w), "".join(c[2] for c in w), q0, r0, [flank, flank + 2]))
    return out


def panel_f(fig, cv, top: float) -> None:
    from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: PLC0415

    x0, w = 66.0, 113.0
    # left: whole superposition; right: active site
    full = mpimg.imread(CASE / "ld_full_crop.png")
    wf = 54.0
    hf = wf * full.shape[0] / full.shape[1]
    ax = S.axes_mm(fig, x0, top + 6.0, wf, hf)
    ax.imshow(full)
    ax.axis("off")
    # active site: soft backdrop, side chains of the two motifs on short backbone segments
    zoom = mpimg.imread(CASE / "ld_zoom4_crop.png")
    zp = json.loads((CASE / "ld_zoom4_px.json").read_text())
    bx0, bw = x0 + wf + 4.0, w - wf - 4.0  # backdrop spans the rest of the column
    yb0, bh = top + 6.0, hf
    cv.add_patch(FancyBboxPatch((bx0, yb0), bw, bh, boxstyle="round,pad=0,rounding_size=2.2", facecolor="#F4F5F6", edgecolor="none", zorder=0))
    hz = bh - 8.0
    wz = hz * zoom.shape[1] / zoom.shape[0]
    wz = bw - 2.0
    hz = wz * zoom.shape[0] / zoom.shape[1]
    xz, yz = bx0 + (bw - wz) / 2 - 4.0, yb0 + (bh - hz) / 2
    az = S.axes_mm(fig, xz, yz, wz, hz)
    az.imshow(zoom)
    az.axis("off")
    mm = lambda k: (xz + zp["px"][k][0] * wz / zp["size"][0], yz + zp["px"][k][1] * hz / zp["size"][1])
    for k, lab, dx, dy, ha, col in (("ldon59", "His59", -3.4, 0.0, "right", TEAL), ("ldon61", "Thr61", 0.0, -2.8, "center", TEAL),
                                     ("ldon189", "His189", 3.6, 7.6, "left", TEAL), ("ldon191", "Thr191", 0.0, 3.0, "center", TEAL),
                                     ("ump", "UMP", 6.4, -2.0, "left", LIG)):
        xk, yk_ = mm(k)
        dx, dy = dx * wz / 33.0, dy * wz / 33.0  # offsets were set for a 33 mm image
        if k == "ldon189":  # label in open space below the ribose, joined to the ring by a short leader
            cv.plot([xk + 0.6, xk + dx - 0.3], [yk_ + 1.0, yk_ + dy - 1.0], color=TEAL, lw=0.5, zorder=5)
        C.T(cv, xk + dx, yk_ + dy, lab, ha=ha, color=col, weight="bold",
            path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.4, foreground="#F4F5F6")])
    # callout from the active site in the full view to the backdrop
    sx, sy = x0 + wf * 0.47, top + 6.0 + hf * 0.47
    for yy in (yb0 + 3.0, yb0 + bh - 3.0):
        cv.plot([sx, bx0], [sy, yy], color=INK, lw=0.45, ls=(0, (2, 2)), zorder=1)
    C.T(cv, bx0 + bw / 2, top + 4.2, "Active site", ha="center", weight="bold")
    # key
    yk = top + 6.0 + hf + 4.0
    C.rect(cv, x0, yk - 1.3, 2.6, 2.6, TEAL, edge="none")
    C.T(cv, x0 + 3.8, yk, "Leishmania donovani", weight="bold", style="italic")
    C.T(cv, x0 + 33.0, yk, "A0A3Q8IPJ6, uncharacterised protein")
    C.rect(cv, x0, yk + 3.7, 2.6, 2.6, PLUM, edge="none")
    C.T(cv, x0 + 3.8, yk + 5.0, "Yeast USB1", weight="bold")
    C.T(cv, x0 + 33.0, yk + 5.0, "U6 snRNA phosphodiesterase")
    C.rect(cv, x0, yk + 8.7, 2.6, 2.6, LIG, edge="none")
    C.T(cv, x0 + 3.8, yk + 10.0, "UMP", weight="bold")
    C.T(cv, x0 + 33.0, yk + 10.0, "from human USB1 (PDB 5V1M)")
    C.T(cv, x0, yk + 15.0, "2H phosphoesterase superfamily · TM-score 0.52 · identity 9%")
    # motif strip: two windows, one character per column
    cw, rh = 2.25, 3.6
    ys = yk + 24.0
    xs = x0 + 34.0
    for wi, (qa, ra, q0, r0, hot) in enumerate(motif_windows()):
        xw = xs + wi * (len(qa) * cw + 5.0)
        for j in hot:
            cv.add_patch(FancyBboxPatch((xw + j * cw - cw / 2 + 0.15, ys - rh / 2 - 0.4), cw - 0.3, 2 * rh + 0.8, boxstyle="round,pad=0,rounding_size=0.5",
                                        facecolor="#F0E3B5", edgecolor="none", zorder=0))
        for j, (cq, cr) in enumerate(zip(qa, ra)):
            same = cq == cr and cq != "-"
            for row, (ch, col) in enumerate(((cq, TEAL), (cr, PLUM))):
                C.T(cv, xw + j * cw, ys + row * rh, ch, ha="center", family="monospace", color=col if ch != "-" else INK,
                    weight="bold" if (j in hot or same) else "normal")
        hq = q0 + sum(c != "-" for c in qa[: hot[0]])
        C.T(cv, xw + (hot[0] + 1) * cw, ys - rh - 0.4, f"His{hq}–Thr{hq + 2}", ha="center", color=TEAL, weight="bold")
        hr = r0 + sum(c != "-" for c in ra[: hot[0]])
        C.T(cv, xw + (hot[0] + 1) * cw, ys + 2 * rh + 0.4, f"His{hr}–Ser{hr + 2}", ha="center", color=PLUM, weight="bold")
    C.T(cv, xs - 2.0, ys, "L. donovani", ha="right", weight="bold", style="italic")
    C.T(cv, xs - 2.0, ys + rh, "USB1", ha="right", weight="bold")
    src(panel="f", pathogen_domain="AF-A0A3Q8IPJ6-F1-model_v4_TED01", pathogen_annotation="Uncharacterized protein (UniProt annotation score 1)",
        reference_domain="AF-Q12208-F1-model_v4_TED01", reference="Saccharomyces cerevisiae USB1, U6 snRNA phosphodiesterase 1", superfamily="3.90.1140.10",
        contrasted_distance_to_reference=0.124, tm_score_pathogen=0.518, tm_score_reference=0.549, sequence_identity=0.091,
        catalytic_pairs="His59-His133, Thr61-Ser135, His189-His231, Thr191-Ser233")


def tint(hex_: str, f: float) -> str:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * f) for c in (r, g, b))



E11 = FUNCTIONAL_EVIDENCE / "enzyme_classes/e11_summary.tsv"


def key(cv, x: float, y: float) -> None:
    cv.scatter([x + 1.0], [y], s=18, color=HOM, clip_on=False)
    C.T(cv, x + 3.0, y, "Same superfamily")
    cv.scatter([x + 1.0], [y + 3.6], s=18, color=ANA, clip_on=False)
    C.T(cv, x + 3.0, y + 3.6, "Same topology, other superfamily")


# ------------------------------------------------------------------ a: sites (two small multiples)
def dumbbells(fig, cv, panel: str, blocks, groups, x_left: float, y_ax: float, w: float, h: float, gap: float, xlim, xticks, xlabel: str,
              row_labels: bool = True) -> None:
    """Small multiples of dumbbells (one per block), same-topology (green) to same-superfamily (gold), difference above each; shared row labels and x label."""
    for ci, (blab, getter) in enumerate(blocks):
        ax = S.axes_mm(fig, x_left + ci * (w + gap), y_ax, w, h)
        for yi, (gk, glab) in enumerate(groups):
            hom, ana, diff, extra = getter(gk)
            y = 1 - yi
            ax.plot([ana, hom], [y, y], color=GREY_TRACK, lw=2.6, zorder=1, solid_capstyle="round")
            ax.scatter([ana], [y], s=22, color=ANA, zorder=3, edgecolor="white", linewidth=0.5)
            ax.scatter([hom], [y], s=22, color=HOM, zorder=4, edgecolor="white", linewidth=0.5)
            ax.text((ana + hom) / 2, y + 0.3, f"+{diff:.2f}", ha="center", va="bottom", fontsize=S.FS_TICK, color=INK, weight="bold")
            src(panel=panel, block=blab.replace("\n", " "), query_set=glab.replace("\n", " "), share_or_excess_homologue=round(hom, 4), share_or_excess_analogue=round(ana, 4),
                difference=round(diff, 4), **extra)
        ax.set_ylim(-0.6, 1.8)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_yticks([1, 0])
        ax.set_yticklabels([g for _, g in groups] if ci == 0 and row_labels else ["", ""], linespacing=1.0)
        style(ax, "x")
        ax.tick_params(axis="y", length=0)
        if ci:
            ax.spines["left"].set_visible(False)
        C.T(cv, x_left + ci * (w + gap) + w / 2, y_ax - 3.6, blab, ha="center", weight="bold", linespacing=1.0)
    C.T(cv, x_left + w + gap / 2, y_ax + h + 6.6, xlabel, ha="center")


GROUPS = [("ContrasTED additions", "ContrasTED\nadditions"), ("TED superfamily, agreed", "TED\nsuperfamily")]


def panel_sites(fig, cv, top: float) -> None:
    act = pd.read_csv(FUNCTIONAL_EVIDENCE / "active_sites/e1b_summary.tsv", sep="\t").set_index("group")
    allsite = pd.read_csv(FUNCTIONAL_EVIDENCE / "functional_sites/e1b_summary.tsv", sep="\t").set_index("group")
    key_ = {"ContrasTED additions": "gain_co_ct", "TED superfamily, agreed": "agreed_control"}

    def getter(tab):
        def g(gk):
            r = tab.loc[key_[gk]]
            return r.excess_homologue, r.excess_analogue, r.difference, dict(lo=round(r.lo, 4), hi=round(r.hi, 4), domains=int(r.query_domains), proteins=int(r.query_proteins))
        return g

    dumbbells(fig, cv, "a", [("Catalytic", getter(act)), ("Catalytic\nand binding", getter(allsite))], GROUPS, 21.0, top + 15.0, 17.5, 20.0, 4.0, (0.35, 0.92), [0.4, 0.8],
              "Sites aligned to a reference site (excess)")


# ------------------------------------------------------------------ b: by ContrasTED distance
def panel_bands(fig, cv, top: float) -> None:
    e = pd.read_csv(E11, sep="\t")
    bands = ["<= 0.15", "0.15-0.20", "0.20-0.25"]
    series = [(e[(e.analysis == "site_excess_by_band") & (e.sites == "catalytic_binding") & (e.query_set == "ContrasTED additions")], "Sites", "o", -0.09),
              (e[(e.analysis == "ec3_agreement") & (e.query_set == "ContrasTED additions")], "EC class", "s", 0.09)]
    ax = S.axes_mm(fig, 126.0, top + 8.0, 42.0, 27.0)
    for tab, lab, mk, dx in series:
        tab = tab.set_index("band").reindex(bands)
        x = np.arange(len(bands)) + dx
        ax.vlines(x, tab["lo"].clip(lower=-0.05), tab["hi"].clip(upper=1.0), color=NAVY, lw=1.0, zorder=2)
        ax.plot(x, tab["diff"], color=NAVY, lw=0.8, zorder=2, alpha=0.6)
        ax.scatter(x, tab["diff"], marker=mk, s=20, color=NAVY if mk == "s" else "white", edgecolor=NAVY, linewidth=1.0, zorder=3)
        ax.text(x[-1] + 0.22, tab["diff"].iloc[-1], lab, ha="left", va="center", fontsize=S.FS_TICK, color=INK, weight="bold")
        for b, r in tab.iterrows():
            src(panel="c", measure=lab, band=b, difference=round(r["diff"], 4), lo=round(r["lo"], 4), hi=round(r["hi"], 4), queries=int(r["queries"]),
                homologue_pairs=int(r["hom_pairs"]), analogue_pairs=int(r["ana_pairs"]))
    ax.axhline(0, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(["≤ 0.15", "0.15–0.20", "0.20–0.25"], fontsize=S.FS_TICK)
    ax.set_xlim(-0.45, len(bands) - 0.2)
    ax.set_ylim(-0.1, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Difference", labelpad=1.5)
    ax.set_xlabel("ContrasTED distance of the assignment", labelpad=1.5)
    style(ax, "y")


# ------------------------------------------------------------------ c: enzyme function
def panel_ec(fig, cv, top: float) -> None:
    e = pd.read_csv(E11, sep="\t")
    e = e[e.band == "all"]

    def getter(an):
        def g(qs):
            r = e[(e.analysis == an) & (e.query_set == qs)].iloc[0]
            return r.hom, r.ana, r["diff"], dict(lo=round(r.lo, 4), hi=round(r.hi, 4), domains=int(r.queries), proteins=int(r.proteins), homologue_pairs=int(r.hom_pairs),
                                                  analogue_pairs=int(r.ana_pairs))
        return g

    dumbbells(fig, cv, "b", [("EC, three\nlevels", getter("ec3_agreement")), ("EC, four\nlevels", getter("ec4_agreement"))], GROUPS, 70.0, top + 15.0, 17.0, 20.0, 4.0,
              (0.0, 0.85), [0.2, 0.6], "Pairs sharing the EC number", row_labels=False)  # same rows as a, labelled there


# ------------------------------------------------------------------ e: who gains
def panel_who(fig, cv, top: float) -> None:
    g = pd.read_csv(MODEL_EVALUATION / "groups_bucket_counts.tsv", sep="\t", index_col=0)
    sp = pd.read_csv(MODEL_EVALUATION / "species_coverage_v11.tsv", sep="\t")
    e6 = pd.read_csv(FUNCTIONAL_EVIDENCE / "first_assignments/summary.tsv", sep="\t")
    hum, ntd = e6[e6.group == "human_reviewed"], e6[e6.group == "ntd"]
    b, a = 100 * sp["b0"] / sp["n"], 100 * (sp["b0"] + sp["b1"]) / sp["n"]
    rows = [("All TED domains", *cov(g.loc["All TED domains"])[:2], ""),
            ("Species, median", float(b.median()), float(a.median()), ""),
            ("Human, reviewed", *cov(g.loc["Human, reviewed proteins"])[:2], f"{int(hum.first_sf.sum()):,} of {int(hum.no_hit_proteins.sum()):,}"),
            ("Mendelian disease", *cov(g.loc["Human, Mendelian disease proteins"])[:2], ""),
            ("NTD pathogens", *cov(g.loc["NTD pathogens (42 species)"])[:2], f"{int(ntd.first_sf.sum()):,} of {int(ntd.no_hit_proteins.sum()):,}")]
    ax = S.axes_mm(fig, 34.0, top + 6.0, 34.0, 24.0)
    n = len(rows)
    for i, (lab, b0, a0, first) in enumerate(rows):
        y = n - 1 - i
        ax.plot([b0, a0], [y, y], color=GREY_TRACK, lw=2.4, zorder=1, solid_capstyle="round")
        ax.scatter([b0], [y], s=18, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3)
        ax.scatter([a0], [y], s=18, color=NAVY, zorder=4)
        src(panel="e", group=lab, ted_v11_pct=round(b0, 2), with_contrasted_pct=round(a0, 2), first_superfamily=first)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(40, 78)
    ax.set_xticks([40, 50, 60, 70])
    ax.set_xlabel("Domains with a superfamily (%)", labelpad=1.5)
    style(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=18, facecolor="white", edgecolor=INK, linewidth=0.7, label="TED v1.1")
    ax.scatter([], [], s=18, color=NAVY, label="With ContrasTED")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=1.2, borderaxespad=0.3, frameon=False)


# ------------------------------------------------------------------ f: first superfamily
def panel_first(fig, cv, top: float) -> None:
    """Proteins with TED domains but no TED v1.1 superfamily that gain a first superfamily from ContrasTED; same frame as d."""
    t = pd.read_csv(FUNCTIONAL_EVIDENCE / "first_assignments/summary.tsv", sep="\t", dtype={"species": str})
    hum, ntd = t[t.group == "human_reviewed"], t[t.group == "ntd"]
    rows = [("Human, reviewed", hum), ("NTD pathogens", ntd), ("$\\it{L. donovani}$", ntd[ntd.species == "2559"])]
    ax = S.axes_mm(fig, 34.0, top + 4.0, 25.0, 22.0)
    labels = []
    for i, (lab, s) in enumerate(rows):
        k, n = int(s.first_sf.sum()), int(s.no_hit_proteins.sum())
        y = -i
        ax.barh([y], [100 * k / n], height=0.32, color=NAVY, lw=0, zorder=2)
        ax.text(100 * k / n + 0.6, y, f"{100 * k / n:.1f}%", va="center", ha="left", fontsize=S.FS_TICK, color=INK)
        labels.append(f"{lab}\n({k:,} of {n:,})")
        src(panel="e", group=lab, first_superfamily=k, proteins_without_superfamily=n, pct=round(100 * k / n, 2))
    ax.set_yticks([0, -1, -2])
    ax.set_yticklabels(labels, linespacing=1.0)
    ax.set_ylim(-2.55, 0.6)
    ax.set_xlim(0, 25)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("First superfamily (%)", labelpad=1.5)
    style(ax, "x")
    ax.tick_params(axis="y", length=0)


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 1.0, "a")
    S.letter(fig, 64.0, 1.0, "b")  # EC dumbbells, beside the site dumbbells they share a key with
    S.letter(fig, 114.0, 1.0, "c")  # site and EC differences by ContrasTED distance
    key(cv, 5.0, 3.6)
    panel_sites(fig, cv, 0.0)
    panel_bands(fig, cv, 0.0)
    panel_ec(fig, cv, 0.0)
    r2 = 49.0
    S.letter(fig, 0.5, r2, "d")
    S.letter(fig, 62.0, r2, "f")
    panel_d(fig, cv, r2)
    S.letter(fig, 0.5, r2 + 52.0, "e")
    panel_first(fig, cv, r2 + 52.0)
    panel_f(fig, cv, r2)
    C.save(fig, STEM, SOURCE)


if __name__ == "__main__":
    build()
