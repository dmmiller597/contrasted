"""Fig. 6 (v15, final): Putative novel superfamilies in TED (streamlined Nature Communications layout):
  a  Concise 5-stage discovery pipeline (embedding-space ContrasTED clustering echoing Fig. 1a-b)
  b  Structural library match x 4-tier Pfam/DUF coverage + merge-matched Pfam absence comparison
  c  A0A7W7FRY3_TED01 (G3239): Pfam-unannotated TIM barrel preserving the B. halodurans DERA catalytic triad
     + quantitative ScoreCons sequence-conservation profile
  d  A0A4Y8UW81_TED02 (G2989): putative novel all-alpha fold coloured by ScoreCons, showing a conserved
     5-residue catalytic-like cleft, ScoreCons profile, and M10 metalloprotease fusion architecture (A0A518ANM6)

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_fig6.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "reproduce/_compat/analysis/natcomms_v6", ROOT / "reproduce/_compat/analysis/natcomms_v12", ROOT / "reproduce"):
    sys.path.insert(0, str(p))

import common as C  # noqa: E402
import nc12_fig6 as B12  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figs import colors as FC  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402

S = C.S
S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
S.MS_FIGS.mkdir(parents=True, exist_ok=True)
STEM = "nc15_fig6"
HEIGHT = 180.0
B12.HEIGHT = HEIGHT
B12.SOURCE.clear()
SOURCE = B12.SOURCE
src = B12.src

INK = FC.INK
GREY = FC.GREY
GREY_LIGHT = FC.GREY_LIGHT
P = FC.PAPER
NOVEL = P["novel"]
NOVEL_DARK = FC.RED_DARK
SECOND_TEXT = "#8a422c"
KNOWN = P["same_superfamily"]
KNOWN_LIGHT = P["superfamily_existing"]
REF_DARK = P["reference_dark"]
TRACK = FC.TRACK
SHADE = FC.SHADE
FS = S.FS_TICK
T = C.T

E1 = ROOT / "outputs/natcomms_v15/e1"
V11 = ROOT / "outputs/natcomms_v11"
V15_VERIFY = ROOT / "outputs/natcomms_v15/verify/v3_pfam_g2989"
CARDS_V15 = ROOT / "outputs/natcomms_v15/renders/fig6_cards_B"
PFAM_NAMES = ROOT / "outputs/natcomms_figures_2026-10-29/ws_d_novelty_landscape/inputs/pfam_names.tsv"

C_UNANN = "#8d1c06"
C_PARTIAL = "#c45e41"
C_DUF = "#e4a793"
C_PFAM = "#cfd4db"

CONS_CMAP = LinearSegmentedColormap.from_list(
    "cons_crimson",
    [(0.00, "#d6d8db"), (0.42, "#dcd5d2"), (0.68, "#e2967d"), (0.84, "#bd3106"), (1.00, "#781102")],
)


def res_numbers(pdb_path: Path) -> np.ndarray:
    res, seen = [], set()
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            r = int(ln[22:26])
            if r not in seen:
                seen.add(r)
                res.append(r)
    return np.asarray(res, dtype=int)


def draw_cons_bar(fig, cv, x: float, y: float, w: float = 26.0, h: float = 2.0) -> None:
    T(cv, x - 1.2, y + h / 2, "ScoreCons", ha="right", fontsize=FS, fontweight="bold")
    ax = S.axes_mm(fig, x, y, w, h)
    grad = np.linspace(0, 1, 256)[None, :]
    ax.imshow(grad, aspect="auto", cmap=CONS_CMAP, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.35)
    T(cv, x, y + h + 2.0, "0", ha="left", fontsize=FS)
    T(cv, x + w * 0.5, y + h + 2.0, "0.5", ha="center", fontsize=FS)
    T(cv, x + w, y + h + 2.0, "1.0", ha="right", fontsize=FS)


def panel_a(cv, top: float) -> None:
    gy = top + 8.0
    xs = [13.0, 48.0, 84.5, 121.0, 161.5]

    # 1. 29.2 M domains
    for k, ln in enumerate((11.5, 9.2, 10.8, 8.2, 10.0)):
        C.rect(cv, xs[0] - 5.8, gy - 4.8 + 1.95 * k, ln, 1.1, NOVEL, edge="none", z=3)

    # 2. 7.0 M structural units — 4 clean non-overlapping cluster badges
    units = [
        (-2.9, -2.7, 2.25, [(-0.98, -0.72), (0.98, -0.75), (-0.90, 0.85), (0.92, 0.82)]),
        (2.9, -2.7, 1.98, [(-0.82, -0.60), (0.85, -0.55), (0.02, 0.90)]),
        (-2.9, 2.7, 1.98, [(-0.82, -0.55), (0.82, -0.58), (0.0, 0.88)]),
        (2.9, 2.7, 2.25, [(-0.95, -0.70), (0.95, -0.70), (-0.85, 0.82), (0.88, 0.80)]),
    ]
    for dx, dy, rad, mems in units:
        ux, uy = xs[1] + dx, gy + dy
        cv.add_patch(Circle((ux, uy), rad, facecolor=FC.tint(NOVEL, 0.84), edgecolor=NOVEL, lw=0.6, zorder=3))
        for mx, my in mems:
            cv.add_patch(Circle((ux + mx, uy + my), 0.30, facecolor=FC.tint(NOVEL, 0.42), edgecolor="none", zorder=4))
        cv.add_patch(Circle((ux, uy), 0.52, facecolor=NOVEL_DARK, edgecolor="none", zorder=5))

    # 3. 585,215 clusters — 3D-triad ContrasTED embedding space (echoing Fig. 1a-b)
    ox, oy = xs[2] - 2.3, gy + 1.8
    cv.plot([ox, ox], [oy, gy - 5.4], color=INK, lw=0.62, solid_capstyle="round", zorder=2)
    cv.plot([ox, xs[2] + 6.9], [oy, oy], color=INK, lw=0.62, solid_capstyle="round", zorder=2)
    cv.plot([ox, xs[2] - 6.8], [oy, gy + 5.2], color=INK, lw=0.62, solid_capstyle="round", zorder=2)

    clusters = [
        (
            xs[2] - 4.7,
            gy - 1.6,
            3.7,
            5.0,
            -8.0,
            NOVEL,
            NOVEL_DARK,
            [(-0.55, -1.25), (0.65, -0.45), (-0.45, 0.95), (0.55, 1.35)],
            [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)],
        ),
        (
            xs[2] + 2.6,
            gy - 2.5,
            6.8,
            4.2,
            6.0,
            NOVEL,
            NOVEL_DARK,
            [(-1.95, 0.15), (-0.45, -0.85), (0.65, 0.70), (2.00, -0.25)],
            [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)],
        ),
        (
            xs[2] + 2.4,
            gy + 4.3,
            6.2,
            3.1,
            -4.0,
            KNOWN,
            FC.GOLD_DARK,
            [(-1.75, 0.10), (-0.15, -0.45), (1.65, 0.20)],
            [(0, 1), (1, 2), (0, 2)],
        ),
    ]
    for cx, cy, w, h, ang, col, dcol, pts, edges in clusters:
        cv.add_patch(
            Ellipse((cx, cy), w, h, angle=ang, facecolor=FC.tint(col, 0.84), edgecolor=col, lw=0.65, zorder=3)
        )
        for i, j in edges:
            x1, y1 = cx + pts[i][0], cy + pts[i][1]
            x2, y2 = cx + pts[j][0], cy + pts[j][1]
            cv.plot([x1, x2], [y1, y2], color=FC.tint(col, 0.35), lw=0.45, zorder=4)
        for dx_p, dy_p in pts:
            cv.add_patch(Circle((cx + dx_p, cy + dy_p), 0.44, facecolor=dcol, edgecolor="white", lw=0.30, zorder=5))
    ex0 = xs[2] - 7.0
    emb_x1 = xs[2] + 7.0

    # 4. 466,392 without CATH homology
    n_un, n_kn, n_rl = 466_392, 102_089, 16_732
    tot = n_un + n_kn + n_rl
    bw, bh = 4.8, 11.2
    fx, fy = xs[3] - bw / 2, gy - bh / 2
    h_un, h_kn = bh * n_un / tot, bh * n_kn / tot
    C.rect(cv, fx, fy, bw, h_un, NOVEL, edge="white", lw=0.4, z=3)
    C.rect(cv, fx, fy + h_un, bw, h_kn, KNOWN, edge="white", lw=0.4, z=3)
    C.rect(cv, fx, fy + h_un + h_kn, bw, bh - h_un - h_kn, KNOWN_LIGHT, edge="white", lw=0.4, z=3)

    # 5. 24,298 putative novel superfamilies
    px0, pw, ph = xs[4] - 6.6, 13.2, 2.3
    for yy in (gy - 4.3, gy + 2.0):
        C.rect(cv, px0, yy, pw, ph, FC.tint(NOVEL, 0.55), edge=NOVEL, lw=0.5, z=3)
    for tx in (1.3, 2.8, 4.1, 5.9, 7.3, 8.6, 10.2, 11.7):
        cv.plot([px0 + tx, px0 + tx], [gy - 2.0, gy + 2.0], color=NOVEL, lw=0.55, zorder=2)
        for yy in (gy - 4.3, gy + 2.0):
            C.rect(cv, px0 + tx - 0.32, yy, 0.64, ph, NOVEL_DARK, edge="none", z=4)

    arrows = [
        (xs[0] + 6.6, xs[1] - 6.6, "MMseqs2 50%\n+ Foldseek", "90% cov."),
        (xs[1] + 6.6, ex0 - 1.8, "ContrasTED\naverage linkage", "d ≤ 0.35"),
        (emb_x1 + 1.8, fx - 2.0, "compare with\nCATH", "fold + profile"),
        (fx + bw + 2.0, px0 - 2.0, "merge by\nprofile homology", "reciprocal"),
    ]
    for x0, x1, above, below in arrows:
        C.arrow(cv, x0, gy, x1, gy, color=INK, lw=0.75)
        T(cv, (x0 + x1) / 2, gy - 1.5, above, ha="center", va="bottom", linespacing=1.05, fontsize=FS)
        T(cv, (x0 + x1) / 2, gy + 1.6, below, ha="center", va="top", fontsize=FS)

    counts = [
        (xs[0], "29.2 M", "domains\n(+3.3 M controls)"),
        (xs[1], "7.0 M", "structural units"),
        (xs[2], "585,215", "clusters"),
        (xs[3], "466,392", "without CATH\nhomology"),
        (xs[4], "24,298", "putative novel\nsuperfamilies (15.4 M)"),
    ]
    for x, n, line in counts:
        T(cv, x, gy + 10.6, n, ha="center", fontsize=S.FS, fontweight="bold")
        T(cv, x, gy + 13.5, line, ha="center", va="top", linespacing=1.05, fontsize=FS)

    src(
        panel="a",
        retained_domains=29191381,
        s50_clusters_m=10.3,
        structural_units=7021343,
        clusters=585215,
        unassigned_clusters=466392,
        putative_novel_superfamilies_ge20_s50=24298,
        putative_novel_domains_m=15.4,
    )


def panel_b(cv, top: float) -> None:
    pn = pd.read_csv(PFAM_NAMES, sep="\t", header=None, names=["acc", "id", "desc"])
    id_map = dict(zip(pn["acc"].astype(str), pn["id"].astype(str)))

    def is_duf(acc: str) -> bool:
        return bool(re.match(r"^(DUF|UPF)\d+", id_map.get(acc, ""), re.I))

    gt = pd.read_csv(V11 / "group_tiers.tsv", sep="\t").query("s50 >= 20")
    pu = pd.read_csv(V11 / "pfam_units.tsv", sep="\t")
    pu = pu[pu.set == "novel"].assign(group=lambda d: d.unit.str[1:].astype(int))
    m = gt.merge(pu[["group", "coverage", "families"]], on="group")
    assert len(m) == 24298

    def cat4(row) -> str:
        if row["coverage"] == "dark":
            return "unann"
        if row["coverage"] == "sparse":
            return "partial"
        fams = str(row["families"]).split() if pd.notna(row["families"]) else []
        return "duf" if (fams and all(is_duf(f) for f in fams)) else "pfam"

    m["c4"] = m.apply(cat4, axis=1)
    v3 = json.loads((V15_VERIFY / "v3_pfam_g2989_summary.json").read_text())["pfam_merge_parity"]
    kn_d = v3["known_merged_reciprocal_all_with_scanned"]
    nv_d = v3["novel_merged_groups_ge20"]

    T(cv, 26.0, top + 1.5, "Structure first matched in (n = 24,298)", fontweight="bold", fontsize=S.FS)
    x0, x1, max_g = 26.0, 96.0, 18705
    bh, pitch, y0 = 4.6, 6.4, top + 5.2
    rows = [("cath", "CATH fold"), ("ecod", "ECOD"), ("pdb", "PDB"), ("never", "No match")]
    for i, (key, lab) in enumerate(rows):
        sub = m[m.tier == key]
        n = len(sub)
        vc = sub["c4"].value_counts()
        un, pt, df, pf = (int(vc.get(k, 0)) for k in ("unann", "partial", "duf", "pfam"))
        dom = int(sub.domains.sum())
        y = y0 + i * pitch
        T(cv, x0 - 1.6, y + bh / 2, lab, ha="right")
        w = max(0.7, (x1 - x0) * n / max_g)
        xx = x0
        for k, col in ((un, C_UNANN), (pt, C_PARTIAL), (df, C_DUF), (pf, C_PFAM)):
            if k:
                C.rect(cv, xx, y, w * k / n, bh, col, edge="none", z=3)
            xx += w * k / n
        dtxt = f"{dom / 1e6:.1f} M" if dom >= 1e6 else f"{dom / 1e3:.0f} k"
        B12.rich(cv, x0 + w + 1.5, y + bh / 2, [(f"{n:,}", INK, "bold"), (f"  ({dtxt})", INK, "normal")])
        src(
            panel="b_tiers",
            tier=key,
            superfamilies=n,
            unannotated_pfam=un,
            partial_pfam=pt,
            duf_upf_only=df,
            pfam_other=pf,
            unannotated_pct=round(100 * un / n, 1),
            duf_pct=round(100 * df / n, 1),
            domains=dom,
        )

    B12.tag(cv, 7.5, y0 + bh / 2, "c")
    B12.tag(cv, 7.5, y0 + 3 * pitch + bh / 2, "d")

    ky = y0 + 4 * pitch + 2.2
    for x, col, lab in (
        (x0, C_UNANN, "Unannotated in Pfam"),
        (x0 + 35.5, C_PARTIAL, "Partial (< 10%)"),
        (x0 + 63.5, C_DUF, "DUF / UPF only"),
        (x0 + 91.5, C_PFAM, "Pfam"),
    ):
        C.rect(cv, x, ky - 1.0, 2.5, 2.0, col, edge="none")
        T(cv, x + 3.2, ky, lab)

    # Right: clean merge-matched Pfam absence comparison with direct 2.2x step bracket
    X0 = 141.0
    cv.plot([X0 - 5.5, X0 - 5.5], [top + 0.5, top + 36.0], color=TRACK, lw=0.55, zorder=1)
    T(cv, X0 + 15.5, top + 1.5, "Without Pfam hit", ha="center", fontweight="bold", fontsize=S.FS)
    base, hmax, bw = top + 27.5, 20.0, 9.2
    x_kn, x_nv = X0 + 1.5, X0 + 20.5
    p_kn, p_nv = kn_d["top20_dark_strict_pct"], nv_d["top20_dark_strict_pct"]
    h_kn, h_nv = hmax * p_kn / 100, hmax * p_nv / 100
    cv.plot([X0 - 1.5, X0 + 32.5], [base, base], color=INK, lw=0.6)
    for x, h, pct, lab, n_g, col in (
        (x_kn, h_kn, p_kn, "Known\nCATH", kn_d["n_groups"], KNOWN),
        (x_nv, h_nv, p_nv, "Putative\nnovel", nv_d["n_groups"], NOVEL_DARK),
    ):
        C.rect(cv, x, base - h, bw, h, col, edge="none", z=3)
        T(cv, x + bw / 2, base - h - 1.5, f"{pct:.0f}%", ha="center", fontweight="bold")
        T(cv, x + bw / 2, base + 3.4, lab, ha="center", linespacing=1.02)
        src(panel="b_matched_top20", set=lab.replace("\n", " "), n=n_g, unannotated_pct=round(pct, 1))

    ratio = p_nv / p_kn
    y_brk = base - h_nv - 5.2
    cx_kn, cx_nv = x_kn + bw / 2, x_nv + bw / 2
    cv.plot([cx_kn, cx_kn, cx_nv, cx_nv], [base - h_kn - 3.4, y_brk, y_brk, base - h_nv - 3.4], color=INK, lw=0.55, zorder=4)
    T(cv, (cx_kn + cx_nv) / 2, y_brk - 1.3, f"{ratio:.1f}×", ha="center", fontweight="bold", fontsize=FS)


def cons_profile(
    fig,
    x: float,
    y: float,
    w: float,
    h: float,
    res: np.ndarray,
    scores: np.ndarray,
    highlights: list[tuple[int, str, str, float, float, str]],
    xticks: list[int],
    xlabel: str = "Residue",
) -> None:
    ax = S.axes_mm(fig, x, y, w, h)
    ax.fill_between(res, 0.0, scores, color=FC.tint(NOVEL, 0.82), lw=0, zorder=1)
    ax.plot(res, scores, color=GREY, lw=0.55, zorder=2)
    ax.axhline(0.80, color=GREY_LIGHT, lw=0.55, ls=(0, (2.0, 1.5)), zorder=2)
    for r_hi, lab, col, dx, dy, ha in highlights:
        idx = int(np.where(res == r_hi)[0][0])
        sc = float(scores[idx])
        ax.plot([r_hi, r_hi], [0.0, sc], color=col, lw=0.85, zorder=3)
        ax.scatter([r_hi], [sc], s=14, facecolor=col, edgecolor="white", lw=0.35, zorder=5, clip_on=False)
        ax.annotate(
            lab,
            (r_hi, sc),
            xytext=(r_hi + dx, sc + dy),
            fontsize=FS,
            fontweight="bold",
            color=col,
            ha=ha,
            va="bottom",
            annotation_clip=False,
            zorder=6,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.45, shrinkA=0.5, shrinkB=2.0)
            if (abs(dx) > 5 or abs(dy) > 0.09)
            else None,
        )
    ax.set_xlim(int(res[0]), int(res[-1]))
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(xticks)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=FS)
    ax.tick_params(axis="both", length=2.2, width=0.55, pad=2.0, labelsize=FS, colors=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.set_ylabel("ScoreCons", fontsize=FS, color=INK, labelpad=2.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS, color=INK, labelpad=1.5)


def panel_c_g3239(fig, cv, top: float) -> None:
    B12.rich(
        cv,
        6.0,
        top + 2.2,
        [
            ("Putative novel superfamily in a known fold", INK, "bold"),
            ("  ·  ", INK, "normal"),
            ("A0A7W7FRY3_TED01", NOVEL_DARK, "bold"),
            ("  ///  ", INK, "normal"),
            ("$\\it{B.\\ halodurans}$", REF_DARK, "bold"),
            (" DERA (6D33)", REF_DARK, "bold"),
        ],
    )

    old_cards = B12.CARDS
    B12.CARDS = CARDS_V15
    try:
        meta, z2mm, _, (zy, zh) = B12.card(fig, cv, top - 2.8, "g3239")
    finally:
        B12.CARDS = old_cards

    ov = B12.overlay(fig)
    L = meta["labels"]
    zx, zw = B12.ZOOM_X, B12.ZOOM_W
    B12.leader(ov, z2mm(*L["Lys184"]), (zx + 11.2, zy + 4.8), "Lys184", REF_DARK)
    B12.leader(ov, z2mm(*L["Lys205"]), (zx + 25.5, zy + 4.8), "Lys205", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["Lys155"]), (zx + 10.5, z2mm(*L["Lys155"])[1] - 1.5), "Lys155", REF_DARK)
    B12.leader(ov, z2mm(*L["Lys173"]), (zx + 11.5, zy + zh - 4.6), "Lys173", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["Glu114"]), (zx + zw - 11.4, zy + 8.5), "Glu114", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["Asp92"]), (zx + zw - 10.6, zy + zh - 5.2), "Asp92", REF_DARK)

    d_ek173 = next(d for d in meta["distances"] if d["who"] == "g3239_ek173")
    d_ek205 = next(d for d in meta["distances"] if d["who"] == "g3239_ek205")
    a1, b1 = z2mm(*d_ek173["a"]), z2mm(*d_ek173["b"])
    ov.plot([a1[0], b1[0]], [a1[1], b1[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    T(
        ov,
        (a1[0] + b1[0]) / 2 - 1.2,
        (a1[1] + b1[1]) / 2 + 4.0,
        f"{d_ek173['d']:.1f} Å",
        ha="center",
        fontsize=FS,
        zorder=9,
        bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.45),
    )
    a2, b2 = z2mm(*d_ek205["a"]), z2mm(*d_ek205["b"])
    ov.plot([a2[0], b2[0]], [a2[1], b2[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    T(
        ov,
        (a2[0] + b2[0]) / 2 + 1.8,
        (a2[1] + b2[1]) / 2 - 2.6,
        f"{d_ek205['d']:.1f} Å",
        ha="left",
        fontsize=FS,
        zorder=9,
        bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.45),
    )

    res3 = res_numbers(E1 / "pdb/AF-A0A7W7FRY3-F1-model_v4_TED01.pdb")
    sc3 = np.load(E1 / "scores/N3239.npy")
    T(cv, 114.5, top + 6.4, "Sequence conservation (192 S50)", fontweight="bold", fontsize=FS)
    cons_profile(
        fig,
        118.0,
        top + 12.2,
        58.5,
        24.0,
        res3,
        sc3,
        [
            (114, "Glu114", NOVEL_DARK, -8, 0.08, "center"),
            (173, "Lys173", NOVEL_DARK, -6, 0.14, "center"),
            (205, "Lys205", NOVEL_DARK, 18, 0.14, "center"),
        ],
        xticks=[50, 100, 150, 200, 250],
        xlabel="Residue",
    )

    src(
        panel="c",
        selection="post hoc",
        group=3239,
        ted_id="A0A7W7FRY3_TED01",
        anchor="AF-A0A7W7FRY3-F1-model_v4_TED01",
        reference="6d33A (Bacillus halodurans DERA, CATH 3.20.20.70)",
        s50=192,
        domains=520,
        tm_norm_ref=round(meta["tm_ref"], 3),
        tm_norm_query=round(meta["tm_q"], 3),
        seq_id=0.137,
        glu114_scorecons=0.943,
        lys173_scorecons=0.879,
        lys205_scorecons=0.885,
        top_sc80_in_pocket="17/19",
        dist_glu114_lys173=round(d_ek173["d"], 2),
        dist_glu114_lys205=round(d_ek205["d"], 2),
        d_nearest_cath=0.277,
        single_domain_sampled="37/37",
    )


def panel_d_g2989(fig, cv, top: float) -> None:
    B12.rich(
        cv,
        6.0,
        top + 2.2,
        [
            ("Putative novel superfamily in a novel fold", INK, "bold"),
            ("  ·  ", INK, "normal"),
            ("A0A4Y8UW81_TED02", NOVEL_DARK, "bold"),
        ],
    )

    old_cards = B12.CARDS
    B12.CARDS = CARDS_V15
    try:
        meta, z2mm, _, (zy, zh) = B12.card(fig, cv, top - 2.8, "g2989")
    finally:
        B12.CARDS = old_cards

    draw_cons_bar(fig, cv, 19.5, top + 40.0, w=26.0, h=2.0)

    ov = B12.overlay(fig)
    L = meta["labels"]
    zx, zw = B12.ZOOM_X, B12.ZOOM_W
    B12.leader(ov, z2mm(*L["Asp384"]), (zx + zw - 11.8, zy + 4.8), "Asp384", SECOND_TEXT)
    B12.leader(ov, z2mm(*L["Glu381"]), (zx + zw - 11.8, zy + 15.6), "Glu381", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["Asp395"]), (zx + zw - 11.8, zy + zh - 4.8), "Asp395", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["His357"]), (zx + 11.5, zy + 16.0), "His357", NOVEL_DARK)
    B12.leader(ov, z2mm(*L["Lys380"]), (zx + 11.5, zy + 5.0), "Lys380", SECOND_TEXT)

    dists = {d["pair"]: d for d in meta["distances"]}
    d_he = dists["His357-Glu381"]
    a, b = z2mm(*d_he["a"]), z2mm(*d_he["b"])
    ov.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    T(
        ov,
        (a[0] + b[0]) / 2 - 1.0,
        (a[1] + b[1]) / 2 - 2.6,
        f"{d_he['d']:.1f} Å",
        ha="center",
        fontsize=FS,
        zorder=9,
        bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.4),
    )

    d_ed = dists["Glu381-Asp395"]
    a, b = z2mm(*d_ed["a"]), z2mm(*d_ed["b"])
    ov.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    T(
        ov,
        (a[0] + b[0]) / 2 + 1.8,
        (a[1] + b[1]) / 2 + 0.4,
        f"{d_ed['d']:.1f} Å",
        ha="left",
        fontsize=FS,
        zorder=9,
        bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.4),
    )

    d_hd = dists["His357-Asp395"]
    a, b = z2mm(*d_hd["a"]), z2mm(*d_hd["b"])
    ov.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    tx, ty = mx - 1.5, zy + zh - 3.6
    ov.plot([mx - 0.2, tx + 0.4], [my + 0.6, ty - 1.5], color=INK, lw=0.5, zorder=8)
    T(
        ov,
        tx,
        ty,
        f"{d_hd['d']:.1f} Å",
        ha="center",
        fontsize=FS,
        zorder=9,
        bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.4),
    )

    d_kd = dists["Lys380-Asp384"]
    ak, ad = z2mm(*d_kd["a"]), z2mm(*d_kd["b"])
    ov.plot([ak[0], ad[0]], [ak[1], ad[1]], color=SECOND_TEXT, lw=0.75, ls=(0, (1.2, 1.1)), zorder=8)

    res2 = res_numbers(E1 / "pdb/AF-A0A4Y8UW81-F1-model_v4_TED02.pdb")
    sc2 = np.load(E1 / "scores/N2989.npy")
    T(cv, 114.5, top + 5.8, "Sequence conservation (202 S50)", fontweight="bold", fontsize=FS)
    cons_profile(
        fig,
        118.0,
        top + 12.2,
        58.5,
        14.2,
        res2,
        sc2,
        [
            (357, "His357", NOVEL_DARK, -20, 0.04, "right"),
            (381, "Glu381", NOVEL_DARK, -2, 0.22, "center"),
            (395, "Asp395", NOVEL_DARK, 28, 0.02, "left"),
        ],
        xticks=[250, 300, 350, 400, 450],
        xlabel="Residue",
    )

    yc = top + 40.0
    fx_d = 114.5
    T(cv, fx_d, yc - 4.0, "Domain architecture (A0A518ANM6; C-term: 85%)", fontweight="bold", fontsize=FS)
    L_, x0, x1 = 595.0, fx_d, 176.5
    sx = lambda r: x0 + (x1 - x0) * r / L_  # noqa: E731
    cv.plot([sx(1), sx(L_)], [yc, yc], color=GREY_LIGHT, lw=1.0, zorder=1)
    for a, b, col, lab, tc in (
        (18, 155, KNOWN_LIGHT, "Ig-like", INK),
        (170, 355, KNOWN, "M10 protease", INK),
        (370, 590, NOVEL, "TED03", "white"),
    ):
        C.box(cv, sx(a), yc - 2.3, sx(b) - sx(a), 4.6, face=col, edge="none", r=0.8, z=3)
        T(cv, (sx(a) + sx(b)) / 2, yc, lab, ha="center", color=tc, fontsize=FS, zorder=4)

    v3_g2989 = json.loads((V15_VERIFY / "v3_pfam_g2989_summary.json").read_text())["g2989_full_architecture"]
    src(
        panel="d",
        selection="post hoc",
        group=2989,
        ted_id="A0A4Y8UW81_TED02",
        anchor="AF-A0A4Y8UW81-F1-model_v4_TED02",
        s50=202,
        domains=653,
        plddt=88.1,
        his357_scorecons=0.984,
        glu381_scorecons=0.935,
        lys380_scorecons=0.952,
        asp384_scorecons=0.919,
        asp395_scorecons=0.985,
        top_sc80_in_cleft="21/21",
        centre_dists_A=[round(x, 2) for x in meta["centre_dists"]],
        tri_dists_A={k: round(dists[k]["d"], 2) for k in ("His357-Glu381", "His357-Asp395", "Glu381-Asp395", "Lys380-Asp384")},
        c_terminal_all_s50=f"{v3_g2989['position_counts']['C-term']}/{v3_g2989['n_proteins']}",
        prev_m10_ted="17/17",
        prev_m10_any="17/21",
        example_chain="A0A518ANM6 (595 aa): 2.60.40.2890; 3.40.390.10 (M10 metalloprotease); A0A518ANM6_TED03",
    )


def build() -> None:
    B12._OV.clear()
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 0.5, "a")
    panel_a(cv, 1.5)

    r2 = 34.0
    S.letter(fig, 0.5, r2, "b")
    panel_b(cv, r2)

    r3 = 78.0
    cv.plot([4.0, 176.0], [r3 - 3.0, r3 - 3.0], color=TRACK, lw=0.6)
    S.letter(fig, 0.5, r3, "c")
    panel_c_g3239(fig, cv, r3)

    r4 = r3 + 49.0
    S.letter(fig, 0.5, r4, "d")
    panel_d_g2989(fig, cv, r4)

    issues = C.save(fig, STEM, SOURCE)
    print(f"Wrote {S.MS_FIGS / STEM}.{{pdf,png,svg}}; audit issues: {len(issues)}", issues[:10])


if __name__ == "__main__":
    build()
