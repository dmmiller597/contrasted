"""Functional transfer for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from reproduce.figures.panels import common as C  # noqa: E402
from reproduce.figures.panels import functional_evidence as F4  # noqa: E402

S = C.S
STEM = "functional_transfer"
HEIGHT = 153.0
FUNCTIONAL_EVIDENCE = F4.FUNCTIONAL_EVIDENCE
SOURCE = F4.SOURCE            # F4.src and F4.dumbbells write here
src = F4.src
HOM, ANA, INK, NAVY, TEAL, PLUM, LIG = F4.HOM, F4.ANA, F4.INK, F4.NAVY, F4.TEAL, F4.PLUM, F4.LIG


def panel_a(fig, cv, top: float) -> None:
    act = pd.read_csv(FUNCTIONAL_EVIDENCE / "active_sites/e1b_summary.tsv", sep="\t").set_index("group")
    allsite = pd.read_csv(FUNCTIONAL_EVIDENCE / "functional_sites/e1b_summary.tsv", sep="\t").set_index("group")
    e = pd.read_csv(F4.E11, sep="\t"); e = e[e.band == "all"]
    key_ = {"ContrasTED additions": "gain_co_ct", "TED superfamily, agreed": "agreed_control"}

    def sites(tab):
        def g(gk):
            r = tab.loc[key_[gk]]
            return r.excess_homologue, r.excess_analogue, r.difference, dict(lo=round(r.lo, 4), hi=round(r.hi, 4), domains=int(r.query_domains),
                                                                               proteins=int(r.query_proteins))
        return g

    def ec(an):
        def g(qs):
            r = e[(e.analysis == an) & (e.query_set == qs)].iloc[0]
            return r.hom, r.ana, r["diff"], dict(lo=round(r.lo, 4), hi=round(r.hi, 4), domains=int(r.queries), proteins=int(r.proteins),
                                                  homologue_pairs=int(r.hom_pairs), analogue_pairs=int(r.ana_pairs))
        return g

    F4.key(cv, 5.0, top + 3.6)
    F4.dumbbells(fig, cv, "a", [("Catalytic", sites(act)), ("Catalytic\nand binding", sites(allsite))], F4.GROUPS, 21.0, top + 16.0, 18.0, 20.0, 4.0,
                 (0.35, 0.92), [0.4, 0.8], "Sites aligned to a reference site (excess)")
    F4.dumbbells(fig, cv, "a", [("EC, three\nlevels", ec("ec3_agreement")), ("EC, four\nlevels", ec("ec4_agreement"))], F4.GROUPS, 68.0, top + 16.0, 18.0,
                 20.0, 4.0, (0.0, 0.85), [0.2, 0.6], "Pairs sharing the EC number", row_labels=False)


def panel_b(fig, cv, top: float) -> None:
    e5 = pd.read_csv(FUNCTIONAL_EVIDENCE / "variants/e5_summary.tsv", sep="\t")
    eb = pd.read_csv(FUNCTIONAL_EVIDENCE / "variant_burial/e5_summary.tsv", sep="\t")
    eb = eb[eb["set"] == "burial_subset_domain_x_burial_tertile"]
    sets = [(e5, "Human domains", "all_domains"), (eb, "Burial-matched", "burial")]
    ax = S.axes_mm(fig, 146.0, top + 7.0, 31.0, 17.0)
    ys, labels = [], []
    for i, (tab, lab, tag) in enumerate(sets):
        y = -i
        for kind, col, dy in (("homologue", HOM, 0.16), ("analogue", ANA, -0.16)):
            r = tab[(tab["class"] == "known_v11H") & (tab["kind"] == kind)].iloc[0]
            est, lo, hi = float(r.OR_MH), float(r.lo), float(r.hi)
            ax.plot([max(lo, 0.41), min(hi, 3.4)], [y + dy, y + dy], color=col, lw=1.2, zorder=2, solid_capstyle="butt")
            ax.scatter([est], [y + dy], s=22, color=col, zorder=3, edgecolor="white", linewidth=0.5)
            src(panel="b", set=tag, domains_class="TED v1.1 superfamily, reviewed human", kind=kind, domains=int(r.domains), proteins=int(r.proteins),
                positions=int(r.positions), OR_MH=round(est, 3), lo=round(lo, 3), hi=round(hi, 3))
        ys.append(y)
        n_dom = int(tab[(tab["class"] == "known_v11H") & (tab["kind"] == "homologue")]["domains"].iloc[0])
        labels.append(f"{lab}\n(n = {n_dom:,})")
    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.4, 3.5); ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["0.5", "1", "2"]); ax.minorticks_off()
    ax.set_yticks(ys); ax.set_yticklabels(labels, linespacing=1.0); ax.set_ylim(-1.5, 0.5)
    ax.set_xlabel("Odds ratio", labelpad=1.5)
    F4.style(ax, "x"); ax.tick_params(axis="y", length=0)


def panel_c(fig, cv, top: float) -> None:
    t = pd.read_csv(FUNCTIONAL_EVIDENCE / "first_assignments/summary.tsv", sep="\t", dtype={"species": str})
    hum, ntd = t[t.group == "human_reviewed"], t[t.group == "ntd"]
    rows = [("Human, reviewed", hum), ("NTD pathogens", ntd), ("$\\it{L. donovani}$", ntd[ntd.species == "2559"])]
    ax = S.axes_mm(fig, 146.0, top + 6.0, 24.0, 20.0)
    labels = []
    for i, (lab, s) in enumerate(rows):
        k, n = int(s.first_sf.sum()), int(s.no_hit_proteins.sum())
        ax.barh([-i], [100 * k / n], height=0.36, color=NAVY, lw=0, zorder=2)
        ax.text(100 * k / n + 0.6, -i, f"{100 * k / n:.1f}%", va="center", ha="left", fontsize=S.FS_TICK, color=INK)
        labels.append(f"{lab}\n({k:,} of {n:,})")
        src(panel="c", group=lab, first_superfamily=k, proteins_without_superfamily=n, pct=round(100 * k / n, 2))
    ax.set_yticks([0, -1, -2]); ax.set_yticklabels(labels, linespacing=1.0); ax.set_ylim(-2.55, 0.6)
    ax.set_xlim(0, 25); ax.set_xticks([0, 10, 20]); ax.set_xlabel("First superfamily (%)", labelpad=1.5)
    F4.style(ax, "x"); ax.tick_params(axis="y", length=0)


def panel_d(fig, cv, top: float) -> None:
    case = F4.CASE
    full = mpimg.imread(case / "ld_full_crop.png")
    x0, wf = 4.0, 62.0
    hf = wf * full.shape[0] / full.shape[1]
    ax = S.axes_mm(fig, x0, top + 6.0, wf, hf); ax.imshow(full); ax.axis("off")
    zoom = mpimg.imread(case / "ld_zoom4_crop.png")
    zp = json.loads((case / "ld_zoom4_px.json").read_text())
    bx0, bw, yb0, bh = x0 + wf + 4.0, 58.0, top + 6.0, hf
    cv.add_patch(FancyBboxPatch((bx0, yb0), bw, bh, boxstyle="round,pad=0,rounding_size=2.2", facecolor="#F4F5F6", edgecolor="none", zorder=0))
    wz = bw - 2.0
    hz = wz * zoom.shape[0] / zoom.shape[1]
    xz, yz = bx0 + (bw - wz) / 2 - 3.0, yb0 + (bh - hz) / 2
    az = S.axes_mm(fig, xz, yz, wz, hz); az.imshow(zoom); az.axis("off")
    mm = lambda k: (xz + zp["px"][k][0] * wz / zp["size"][0], yz + zp["px"][k][1] * hz / zp["size"][1])  # noqa: E731
    halo = [pe.withStroke(linewidth=2.4, foreground="#F4F5F6")]
    for k, lab, dx, dy, ha, col in (("ldon59", "His59", -3.4, 0.0, "right", TEAL), ("ldon61", "Thr61", 0.0, -2.8, "center", TEAL),
                                     ("ldon189", "His189", 3.6, 7.6, "left", TEAL), ("ldon191", "Thr191", 0.0, 3.0, "center", TEAL),
                                     ("ump", "UMP", 6.4, -2.0, "left", LIG)):
        xk, yk_ = mm(k)
        dx, dy = dx * wz / 33.0, dy * wz / 33.0
        if k == "ldon189":
            cv.plot([xk + 0.6, xk + dx - 0.3], [yk_ + 1.0, yk_ + dy - 1.0], color=TEAL, lw=0.5, zorder=5)
        C.T(cv, xk + dx, yk_ + dy, lab, ha=ha, color=col, weight="bold", path_effects=halo)
    sx, sy = x0 + wf * 0.47, top + 6.0 + hf * 0.47
    for yy in (yb0 + 3.0, yb0 + bh - 3.0):
        cv.plot([sx, bx0], [sy, yy], color=INK, lw=0.45, ls=(0, (2, 2)), zorder=1)
    C.T(cv, bx0 + bw / 2, top + 3.6, "Active site", ha="center", weight="bold")
    # key and summary, right column
    kx, ky = bx0 + bw + 5.0, top + 9.0
    for col, name, desc, it in ((TEAL, "Leishmania donovani", "A0A3Q8IPJ6, uncharacterised", True), (PLUM, "Yeast USB1", "U6 snRNA phosphodiesterase", False),
                                (LIG, "UMP", "from human USB1 (PDB 5V1M)", False)):
        C.rect(cv, kx, ky - 1.3, 2.6, 2.6, col, edge="none")
        C.T(cv, kx + 3.8, ky, name, weight="bold", style="italic" if it else "normal")
        C.T(cv, kx + 3.8, ky + 3.7, desc)
        ky += 9.0
    C.T(cv, kx, ky + 0.5, "2H phosphoesterase superfamily", weight="bold")
    C.T(cv, kx, ky + 4.2, "TM-score 0.52 · identity 9%")
    C.T(cv, kx, ky + 7.9, "ContrasTED distance 0.12")
    # motif strip under the structures: two windows, one character per column
    cw, rh = 2.25, 3.6
    ys = top + 6.0 + hf + 13.0
    xs = 40.0
    for wi, (qa, ra, q0, r0, hot) in enumerate(F4.motif_windows()):
        xw = xs + wi * (len(qa) * cw + 22.0)
        for j in hot:
            cv.add_patch(FancyBboxPatch((xw + j * cw - cw / 2 + 0.15, ys - rh / 2 - 0.4), cw - 0.3, 2 * rh + 0.8, boxstyle="round,pad=0,rounding_size=0.5",
                                        facecolor="#F0E3B5", edgecolor="none", zorder=0))
        for j, (cq, cr) in enumerate(zip(qa, ra)):
            same = cq == cr and cq != "-"
            for row, (ch, col) in enumerate(((cq, TEAL), (cr, PLUM))):
                C.T(cv, xw + j * cw, ys + row * rh, ch, ha="center", family="monospace", color=col if ch != "-" else INK,
                    weight="bold" if (j in hot or same) else "normal")
        mid = xw + (hot[0] + 1) * cw
        C.T(cv, mid, ys - rh - 4.2, f"Motif {'I' if wi == 0 else 'II'}: H-x-T/S", ha="center", weight="bold")
        hq = q0 + sum(c != "-" for c in qa[: hot[0]])
        C.T(cv, mid, ys - rh - 0.4, f"His{hq}–Thr{hq + 2}", ha="center", color=TEAL, weight="bold")
        hr = r0 + sum(c != "-" for c in ra[: hot[0]])
        C.T(cv, mid, ys + 2 * rh + 0.4, f"His{hr}–Ser{hr + 2}", ha="center", color=PLUM, weight="bold")
    C.T(cv, xs - 2.0, ys, "L. donovani", ha="right", weight="bold", style="italic")
    C.T(cv, xs - 2.0, ys + rh, "USB1", ha="right", weight="bold")
    src(panel="d", pathogen_domain="AF-A0A3Q8IPJ6-F1-model_v4_TED01", pathogen_annotation="Uncharacterized protein (UniProt annotation score 1)",
        reference_domain="AF-Q12208-F1-model_v4_TED01", reference="Saccharomyces cerevisiae USB1, U6 snRNA phosphodiesterase 1", superfamily="3.90.1140.10",
        contrasted_distance_to_reference=0.124, tm_score_pathogen=0.518, tm_score_reference=0.549, sequence_identity=0.091,
        catalytic_pairs="His59-His133, Thr61-Ser135, His189-His231, Thr191-Ser233")


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 1.0, "a"); panel_a(fig, cv, 0.0)
    S.letter(fig, 112.0, 1.0, "b"); panel_b(fig, cv, 0.0)
    S.letter(fig, 112.0, 32.0, "c"); panel_c(fig, cv, 32.0)
    r2 = 66.0
    S.letter(fig, 0.5, r2, "d"); panel_d(fig, cv, r2)
    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:6])


if __name__ == "__main__":
    build()
