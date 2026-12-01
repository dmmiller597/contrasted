"""Figure 4. Functional sites and disease variants in newly classified domains."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from reproduce.figures.panels import common as C  # noqa: E402
from reproduce.plotting import colors
from reproduce.figures.panels import functional_transfer as transfer  # noqa: E402

S = C.S
STEM = "figure_4_functional_annotations"
evidence, src, SOURCE = transfer.F4, transfer.src, transfer.SOURCE
INK, TEAL, PLUM, LIG = transfer.INK, transfer.TEAL, transfer.PLUM, transfer.LIG


def panel_d(fig, cv, top: float) -> None:
    case = evidence.CASE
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
    # labels sit in open space found on the render (pixel positions), each joined to its atom by a short teal leader
    PLACE = {  # key: (label, label x px, label y px, ha, va, colour)
        "ldon59": ("His59", 235, 205, "center", "center", TEAL),
        "ldon61": ("Thr61", 400, 45, "center", "center", TEAL),
        "ldon189": ("His189", 860, 620, "left", "center", TEAL),
        "ldon191": ("Thr191", 660, 690, "left", "center", TEAL),
        "ump": ("UMP", 935, 455, "left", "center", LIG),
    }
    px2mm = lambda p: (xz + p[0] * wz / zp["size"][0], yz + p[1] * hz / zp["size"][1])  # noqa: E731
    for k, (lab, lx, ly, ha, va, col) in PLACE.items():
        ax_, ay_ = mm(k)
        tx, ty = px2mm((lx, ly))
        if k != "ump":
            ex = tx - 0.6 if ha == "left" else tx
            ey = ty + (1.3 if ty < ay_ else -1.3) if ha == "center" else ty
            vx, vy = ex - ax_, ey - ay_
            d = (vx ** 2 + vy ** 2) ** 0.5
            cv.plot([ax_ + vx * 1.0 / d, ex], [ay_ + vy * 1.0 / d, ey], color=col, lw=0.5, zorder=5, solid_capstyle="butt")
        C.T(cv, tx, ty, lab, ha=ha, va=va, color=col, weight="bold", path_effects=halo, zorder=6)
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
    C.T(cv, kx, ky + 4.2, "TM-score 0.52 · sequence identity 9%")
    C.T(cv, kx, ky + 7.9, "ContrasTED distance 0.12")
    # motif strip under the structures: two windows, one character per column
    cw, rh = 2.25, 3.6
    ys = top + 6.0 + hf + 13.0
    xs = 40.0
    for wi, (qa, ra, q0, r0, hot) in enumerate(evidence.motif_windows()):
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
    evidence.HOM = transfer.HOM = colors.PAPER["same_superfamily"]
    evidence.ANA = transfer.ANA = colors.PAPER["same_topology"]
    evidence.NAVY = transfer.NAVY = colors.PAPER["contrasted"]
    evidence.INK = transfer.INK = colors.INK
    fig, cv = C.new_fig(transfer.HEIGHT)
    S.letter(fig, 0.5, 1.0, "a"); transfer.panel_a(fig, cv, 0.0)
    S.letter(fig, 112.0, 1.0, "b"); transfer.panel_b(fig, cv, 0.0)
    S.letter(fig, 112.0, 32.0, "c"); transfer.panel_c(fig, cv, 32.0)
    r2 = 66.0
    S.letter(fig, 0.5, r2, "d"); panel_d(fig, cv, r2)
    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:6])


if __name__ == "__main__":
    build()
