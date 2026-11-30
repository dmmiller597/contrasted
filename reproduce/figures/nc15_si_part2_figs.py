"""Generate palette-harmonised Supplementary Figures S3 (TIR) and S11 (extra cases)
strictly following figs/figs/colors.py (ZERO grey text, ZERO grey/pastel card backdrops):

  - _contrasted-manuscript/figures/nc15/nc15_figS_tir.{pdf,png}
  - _contrasted-manuscript/figures/nc15/nc15_figS_extra_cases.{pdf,png}

Run:
    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_si_part2_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "reproduce/_compat/analysis/natcomms_v6", ROOT / "reproduce"):
    sys.path.insert(0, str(p))

import common as C  # noqa: E402
from figs import colors as FC  # noqa: E402

S = C.S
OUT = ROOT / "_contrasted-manuscript/figures/nc15"
OUT.mkdir(parents=True, exist_ok=True)
V15 = ROOT / "outputs/natcomms_v15"
V11 = ROOT / "outputs/natcomms_v11"

# Strict figs/figs/colors.py palette
INK = FC.INK                  # #222222 — all neutral text, axes, spines, curves
GOLD = FC.GOLD                # #e9a00e — same-superfamily homologue bars
GOLD_DARK = FC.GOLD_DARK      # #99610a — homologue header & TcpB sequence text
FOREST = FC.FOREST            # #5b7314 — same-topology analogue header, text & bars
RED = FC.RED                  # #bd3106 — novel / TIR box 1 accent
RED_DARK = FC.RED_DARK        # #8d1c06 — novel IDs, TIR box 1 label, ScoreCons peaks
NAVY = FC.NAVY                # #454b87 — ContrasTED cutoff line & label
HIGHLIGHT = FC.HIGHLIGHT      # #ffe6b7 — conserved-residue column highlight
GREY = FC.GREY                # #8A8F96 — ScoreCons 0.70 reference line ONLY (never text)
GREY_LIGHT = FC.GREY_LIGHT    # #C9CCD1 — hairline rules ONLY (never text)
TRACK = FC.TRACK              # #E4E5E7 — subtle divider rules ONLY (never text)


def clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="both", colors=INK, width=0.55, length=2.4, pad=2.0)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def rich(cv: plt.Axes, x: float, y: float, parts: list[tuple[str, str, str]], gap: float = 0.0, **kw) -> None:
    """Draw inline (text, color, fontweight) segments with exact symmetric gap spacing."""
    cv.figure.canvas.draw()
    r = cv.figure.canvas.get_renderer()
    for i, (txt, col, wt) in enumerate(parts):
        if i > 0 and gap > 0:
            x += gap
        t = C.T(cv, x, y, txt, color=col, fontweight=wt, **kw)
        bb = t.get_window_extent(renderer=r).transformed(cv.transData.inverted())
        x = bb.x1


def alpha_mask(arr: np.ndarray) -> np.ndarray:
    if arr.shape[-1] == 4 and arr[:, :, 3].min() < 250:
        return arr[:, :, 3] > 10
    return (arr[:, :, :3] < 248).any(axis=2)


def tight_crop_rgba(path: Path, pad: int = 12) -> np.ndarray:
    arr = np.array(Image.open(path).convert("RGBA"))
    ys, xs = np.where(alpha_mask(arr))
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
    return arr[y0:y1, x0:x1]


def shared_crop_rgba(paths: list[Path], pad: int = 14) -> list[np.ndarray]:
    """Crop a matched pair of renders using their union bounding box so shared query scale is identical."""
    arrs = [np.array(Image.open(p).convert("RGBA")) for p in paths]
    mask = np.zeros(arrs[0].shape[:2], dtype=bool)
    for arr in arrs:
        mask |= alpha_mask(arr)
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arrs[0].shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(arrs[0].shape[1], int(xs.max()) + pad)
    return [arr[y0:y1, x0:x1] for arr in arrs]


def save_fig(fig: plt.Figure, stem: str) -> None:
    issues = S.audit(fig, min_pt=6.3)
    fig.savefig(OUT / f"{stem}.pdf", dpi=300)
    fig.savefig(OUT / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT / stem}.{{pdf,png}} (audit issues: {len(issues)})")
    for issue in issues:
        print("  AUDIT:", issue)


# ---------------------------------------------------------------------------
# 1. Supplementary Fig. 3: TICAM-1 TIR (crowded Rossmann fold)
# ---------------------------------------------------------------------------
def build_tir() -> None:
    H = 107.0
    fig, cv = C.new_fig(H)
    tir_dir = V15 / "e4/tir"
    im_hom, im_ana = shared_crop_rgba(
        [tir_dir / "tir_query_homologue_v15.png", tir_dir / "tir_query_analogue_v15.png"],
        pad=14,
    )

    # Shared display size for both structural superpositions
    max_w, max_h = 78.0, 54.5
    asp = im_hom.shape[1] / im_hom.shape[0]
    if max_w / max_h > asp:
        h_im = max_h
        w_im = h_im * asp
    else:
        w_im = max_w
        h_im = w_im / asp
    y_im = 10.2 + (max_h - h_im) / 2

    # Panel a: Homologue (GOLD / GOLD_DARK)
    S.letter(fig, 0.5, 1.0, "a")
    C.T(cv, 6.0, 2.7, "Homologue · CATH 3.40.50.10140 (ECOD 2007.9)",
        fontsize=7.8, weight="bold", color=GOLD_DARK)
    rich(cv, 6.0, 6.7, [
        ("Human TICAM-1 (2m1xA00)", INK, "normal"),
        ("vs", INK, "normal"),
        ("TcpB TIR (4lqcB00)", GOLD_DARK, "bold"),
    ], gap=1.8, fontsize=7.0)
    ax_a = S.axes_mm(fig, 6.0 + (80.0 - w_im) / 2, y_im, w_im, h_im)
    ax_a.imshow(im_hom, interpolation="lanczos")
    ax_a.axis("off")

    # Panel b: Analogue (FOREST)
    S.letter(fig, 91.5, 1.0, "b")
    C.T(cv, 97.0, 2.7, "Analogue · CATH 3.40.50.300 (ECOD 2004.1)",
        fontsize=7.8, weight="bold", color=FOREST)
    rich(cv, 97.0, 6.7, [
        ("Human TICAM-1 (2m1xA00)", INK, "normal"),
        ("vs", INK, "normal"),
        ("LepA GTPase (3cb4A01)", FOREST, "bold"),
    ], gap=1.8, fontsize=7.0)
    ax_b = S.axes_mm(fig, 97.0 + (80.0 - w_im) / 2, y_im, w_im, h_im)
    ax_b.imshow(im_ana, interpolation="lanczos")
    ax_b.axis("off")

    # Subtle divider between structure row and quantitative/motif row
    cv.plot([4.0, 176.0], [66.8, 66.8], color=TRACK, lw=0.6, zorder=1)

    # Panel c: Aligned strand 1-helix 1 motif (left) + TM vs ContrasTED bars (right)
    y_c = 70.5
    S.letter(fig, 0.5, y_c - 1.5, "c")
    C.T(cv, 6.0, y_c, "Strand 1–helix 1 motif (TICAM-1 res. 397–407)",
        fontsize=7.8, weight="bold", color=INK)
    C.T(cv, 114.5, y_c, "Geometry vs ContrasTED",
        fontsize=7.8, weight="bold", color=INK)

    # Open motif strip on crisp white with thin top/bottom hairline rules (matching Fig. 4d)
    strip_x0, strip_x1 = 6.0, 102.0
    y_top_rule = y_c + 6.8
    y_bot_rule = y_c + 29.8
    cv.plot([strip_x0, strip_x1], [y_top_rule, y_top_rule], color=GREY_LIGHT, lw=0.55, zorder=1)
    cv.plot([strip_x0, strip_x1], [y_bot_rule, y_bot_rule], color=GREY_LIGHT, lw=0.55, zorder=1)

    seqs = [
        ("TICAM-1 TIR", "FVILHARADEH", INK,       "TIR box 1 (red)",       RED_DARK),
        ("TcpB TIR",    "FFIAHAIEDKE", GOLD_DARK, "TIR box 1 (conserved)", INK),
        ("LepA GTPase", "IIAHIDHGKST", FOREST,    "Strand 1 → Walker A",   INK),
    ]
    cw = 3.35
    xs = 27.0
    row_ys = [y_top_rule + 4.4, y_top_rule + 11.4, y_top_rule + 18.4]

    # Column highlights for conserved TIR box 1 His401 (idx 4) & Asp405 (idx 8) in FC.HIGHLIGHT
    for hi, hlab in ((4, "His401"), (8, "Asp405")):
        cx = xs + hi * cw
        C.T(cv, cx, y_top_rule - 2.1, hlab, ha="center", va="center",
            fontsize=6.4, weight="bold", color=RED_DARK)
        cv.add_patch(FancyBboxPatch(
            (cx - cw / 2 + 0.25, row_ys[0] - 2.9),
            cw - 0.50,
            (row_ys[1] - row_ys[0]) + 5.8,
            boxstyle="round,pad=0,rounding_size=0.5",
            facecolor=HIGHLIGHT,
            edgecolor="none",
            zorder=0,
        ))

    for r_i, (label, seq, col, note, note_col) in enumerate(seqs):
        yr = row_ys[r_i]
        C.T(cv, xs - 2.6, yr, label, ha="right", weight="bold", color=col, fontsize=7.0)
        for j, ch in enumerate(seq):
            is_tir_id = r_i in (0, 1) and j in (0, 2, 4, 5, 8)
            C.T(cv, xs + j * cw, yr, ch, ha="center", family="monospace", color=col,
                weight="bold" if is_tir_id else "normal", fontsize=7.3)
        C.T(cv, xs + len(seq) * cw + 2.2, yr, note, color=note_col,
            weight="bold" if r_i == 0 else "normal", fontsize=6.7)

    # Bar comparison (right): TM-score vs ContrasTED distance
    ax_bar = S.axes_mm(fig, 120.5, y_c + 6.5, 55.5, 22.8)
    clean_ax(ax_bar)
    x = np.array([0.0, 1.0])
    w = 0.30
    hom_vals = [0.55, 0.23]
    ana_vals = [0.53, 0.91]
    b1 = ax_bar.bar(x - w / 2, hom_vals, width=w, color=GOLD, label="Homologue (TcpB)")
    b2 = ax_bar.bar(x + w / 2, ana_vals, width=w, color=FOREST, label="Analogue (LepA)")
    ax_bar.axhline(0.25, color=NAVY, ls="--", lw=0.85, zorder=3)
    ax_bar.text(
        0.50, 0.295, "d = 0.25",
        color=NAVY, fontsize=6.5, fontweight="bold", ha="center", va="bottom",
        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        zorder=4,
    )
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            y_txt = max(v + 0.03, 0.285) if v < 0.25 else v + 0.03
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2, y_txt, f"{v:.2f}",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=INK,
            )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["TM-score\n(query norm.)", "ContrasTED\ndistance d"], fontsize=6.8, color=INK)
    ax_bar.set_xlim(-0.46, 1.46)
    ax_bar.set_ylim(0.0, 1.14)
    ax_bar.set_yticks([0.0, 0.5, 1.0])
    ax_bar.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.6, color=INK)
    ax_bar.legend(
        frameon=False, fontsize=6.4, labelcolor=INK,
        loc="upper left", bbox_to_anchor=(-0.02, 1.12),
        handlelength=1.1, handletextpad=0.45, labelspacing=0.25,
    )

    save_fig(fig, "nc15_figS_tir")


# ---------------------------------------------------------------------------
# 2. Supplementary Fig. 11: Additional conserved-patch families (G830 & G1429)
# ---------------------------------------------------------------------------
def draw_scorecons_profile(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    res: np.ndarray,
    scores: np.ndarray,
    highlights: list[tuple[int, str, float, float, str]],
    xticks: list[int],
    xlim: tuple[int, int],
) -> None:
    """ScoreCons profile matching main Fig. 6c,d styling (FC.RED_DARK peaks, tint fill, FC.INK curve/axes)."""
    ax = S.axes_mm(fig, x, y, w, h)
    clean_ax(ax)
    ax.fill_between(res, 0.0, scores, color=FC.tint(RED, 0.85), lw=0, zorder=1)
    ax.plot(res, scores, color=INK, lw=0.55, zorder=2)
    ax.axhline(0.70, color=GREY, ls=(0, (2.0, 1.5)), lw=0.6, zorder=2)

    r2i = {int(r): i for i, r in enumerate(res)}
    for rnum, rlab, dx, dy, ha in highlights:
        if rnum not in r2i:
            continue
        sc = float(scores[r2i[rnum]])
        ax.plot([rnum, rnum], [0.0, sc], color=RED_DARK, lw=0.88, zorder=3)
        ax.scatter([rnum], [sc], s=14, facecolor=RED_DARK, edgecolor="white", lw=0.35, zorder=5, clip_on=False)
        use_arrow = abs(dx) > 4.0 or abs(dy) > 0.11
        ax.annotate(
            rlab,
            (rnum, sc),
            xytext=(rnum + dx, sc + dy),
            fontsize=6.5,
            fontweight="bold",
            color=RED_DARK,
            ha=ha,
            va="bottom",
            annotation_clip=False,
            zorder=6,
            arrowprops=dict(arrowstyle="-", color=RED_DARK, lw=0.45, shrinkA=0.5, shrinkB=2.0)
            if use_arrow
            else None,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.12)
    ax.set_xticks(xticks)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=6.8, color=INK)
    ax.tick_params(axis="x", labelsize=6.8, colors=INK)
    ax.set_ylabel("ScoreCons", fontsize=7.2, color=INK, labelpad=2.5)
    ax.set_xlabel("Residue", fontsize=7.2, color=INK, labelpad=1.8)


def place_zoom_no_card(
    fig: plt.Figure,
    cv: plt.Axes,
    bx0: float,
    yb0: float,
    bw: float,
    bh: float,
    zoom_img: Path,
    zoom_pts_json: Path,
    label_specs: list[tuple[str, float, float, str, str]],
) -> None:
    """Place close-up render on pure white (zero card backdrop) with white-haloed RED_DARK labels."""
    im_z = mpimg.imread(zoom_img)
    zp = json.loads(zoom_pts_json.read_text())
    ar = im_z.shape[1] / im_z.shape[0]
    wz, hz = bw, bh
    if wz / hz > ar:
        wz = hz * ar
    else:
        hz = wz / ar
    xz, yz = bx0 + (bw - wz) / 2, yb0 + (bh - hz) / 2
    ax_z = S.axes_mm(fig, xz, yz, wz, hz)
    ax_z.imshow(im_z, interpolation="lanczos")
    ax_z.axis("off")

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for key, dx, dy, ha, text in label_specs:
        px, py = zp["pts"][key]
        ax_mm = xz + px * wz / zp["size"][0]
        ay_mm = yz + py * hz / zp["size"][1]
        tx, ty = ax_mm + dx, ay_mm + dy
        cv.plot([ax_mm, tx - (0.7 if ha == "left" else -0.7)], [ay_mm, ty],
                color=RED_DARK, lw=0.6, zorder=8)
        cv.add_patch(Circle((ax_mm, ay_mm), 0.32, facecolor=RED_DARK, edgecolor="none", zorder=9))
        C.T(cv, tx, ty, text, ha=ha, va="center", color=RED_DARK,
            weight="bold", fontsize=6.7, path_effects=halo, zorder=10)


def build_extra_cases() -> None:
    H = 104.0
    fig, cv = C.new_fig(H)
    ex_dir = V11 / "examples"

    # ---------- Row a: A0A1Y2R010_TED01 (G830, known fold) ----------
    ya = 1.5
    S.letter(fig, 0.5, ya, "a")
    rich(cv, 6.0, ya + 1.5, [
        ("A0A1Y2R010_TED01", RED_DARK, "bold"),
        ("·", INK, "normal"),
        ("putative novel superfamily in a known fold", INK, "bold"),
    ], gap=1.5, fontsize=7.8)

    im_f_a = tight_crop_rgba(ex_dir / "renders/fig6_cath_G830_warm_full.png", pad=12)
    hf_a = 40.5
    wf_a = min(46.0, hf_a * im_f_a.shape[1] / im_f_a.shape[0])
    hf_a = wf_a * im_f_a.shape[0] / im_f_a.shape[1]
    ax_fa = S.axes_mm(fig, 5.5 + (46.0 - wf_a) / 2, ya + 5.5 + (40.5 - hf_a) / 2, wf_a, hf_a)
    ax_fa.imshow(im_f_a, interpolation="lanczos")
    ax_fa.axis("off")

    place_zoom_no_card(
        fig, cv,
        bx0=54.5, yb0=ya + 5.0, bw=51.0, bh=41.5,
        zoom_img=ex_dir / "renders/fig6_cath_G830_warm_zoom.png",
        zoom_pts_json=ex_dir / "renders/fig6_cath_G830_warm_zoom_pts.json",
        label_specs=[
            ("Arg65", -6.5, -4.5, "right", "Arg65"),
            ("Lys47", -13.5, -3.0, "right", "Lys47"),
            ("Glu72",  9.5, -10.5, "left", "Glu72"),
            ("Tyr89",  7.0,  5.5, "left",  "Tyr89"),
        ],
    )

    scores_a = np.load(ex_dir / "scores/N830.npy")
    res_a = np.arange(2, 2 + len(scores_a))
    C.T(cv, 116.5, ya + 6.2, "Sequence conservation (741 S50)",
        fontsize=7.3, weight="bold", color=INK)
    draw_scorecons_profile(
        fig,
        x=119.5, y=ya + 11.2, w=56.5, h=28.0,
        res=res_a, scores=scores_a,
        highlights=[
            (47, "Lys47", -2.0, 0.05, "center"),
            (72, "Glu72",  2.0, 0.05, "center"),
        ],
        xticks=[20, 40, 60, 80, 100, 120],
        xlim=(1, 126),
    )

    # Subtle separator between row a and row b
    cv.plot([4.0, 176.0], [50.8, 50.8], color=TRACK, lw=0.6, zorder=1)

    # ---------- Row b: A0A0B4HA38_TED01 (G1429, novel fold) ----------
    yb = 53.5
    S.letter(fig, 0.5, yb, "b")
    rich(cv, 6.0, yb + 1.5, [
        ("A0A0B4HA38_TED01", RED_DARK, "bold"),
        ("·", INK, "normal"),
        ("putative novel superfamily in a novel fold", INK, "bold"),
    ], gap=1.5, fontsize=7.8)

    im_f_b = tight_crop_rgba(ex_dir / "renders/fig6_never_G1429_vg_full.png", pad=12)
    hf_b = 40.5
    wf_b = min(46.0, hf_b * im_f_b.shape[1] / im_f_b.shape[0])
    hf_b = wf_b * im_f_b.shape[0] / im_f_b.shape[1]
    ax_fb = S.axes_mm(fig, 5.5 + (46.0 - wf_b) / 2, yb + 5.5 + (40.5 - hf_b) / 2, wf_b, hf_b)
    ax_fb.imshow(im_f_b, interpolation="lanczos")
    ax_fb.axis("off")

    place_zoom_no_card(
        fig, cv,
        bx0=54.5, yb0=yb + 5.0, bw=51.0, bh=41.5,
        zoom_img=ex_dir / "renders/fig6_never_G1429_vg_zoom.png",
        zoom_pts_json=ex_dir / "renders/fig6_never_G1429_vg_zoom_pts.json",
        label_specs=[
            ("Cys154", -4.5, -5.0, "right", "Cys154–Cys166"),
            ("Cys93",   9.5, -0.5, "left",  "Cys93–Cys153"),
            ("Cys28",   5.8,  4.8, "left",  "Cys28–Cys61"),
        ],
    )

    pdb_1429 = sorted((ex_dir / "pdbs").glob("*A0A0B4HA38*"))[0]
    res_1429: list[int] = []
    seen: set[int] = set()
    for line in pdb_1429.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            rn = int(line[22:26])
            if rn not in seen:
                seen.add(rn)
                res_1429.append(rn)
    res_b = np.asarray(res_1429, dtype=int)
    scores_b = np.load(ex_dir / "scores/N1429.npy")

    C.T(cv, 116.5, yb + 6.2, "Sequence conservation (138 S50)",
        fontsize=7.3, weight="bold", color=INK)
    draw_scorecons_profile(
        fig,
        x=119.5, y=yb + 11.2, w=56.5, h=28.0,
        res=res_b, scores=scores_b,
        highlights=[
            (28,  "Cys28",      -3.0, 0.25, "center"),
            (61,  "Cys61",       0.0, 0.05, "center"),
            (93,  "Cys93",      -2.0, 0.06, "center"),
            (153, "Cys153/154",  0.0, 0.08, "center"),
            (166, "Cys166",     24.0, -0.10, "left"),
        ],
        xticks=[50, 100, 150, 200, 250],
        xlim=(1, 286),
    )

    save_fig(fig, "nc15_figS_extra_cases")


if __name__ == "__main__":
    build_tir()
    build_extra_cases()
