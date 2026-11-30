"""Generate the four new v15 Supplementary Figures in _contrasted-manuscript/figures/nc15/:
  - nc15_figS_tir.{pdf,png}: Crowded Rossmann-fold separation (TICAM-1 TIR vs TcpB & LepA)
  - nc15_figS_esco2.{pdf,png}: Human first-superfamily pathogenic-variant transfer (ESCO2 / 4MXE)
  - nc15_figS_fold_pfam.{pdf,png}: Symmetric fold-match geometry, superfold enrichment & SSE-stratified Pfam parity
  - nc15_figS_extra_cases.{pdf,png}: Additional conserved-patch families (A0A1Y2R010_TED01 & A0A0B4HA38_TED01)

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_si_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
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

INK = FC.INK
MUTED = "#555D6E"
TEAL = "#178f92"
PLUM = "#b86092"
NAVY = "#262d42"
RUST = "#a8240a"
RUST_DARK = "#8d1c06"
GOLD = "#d69412"
STEEL = "#4b79a1"
GREEN = "#5b7314"
LIGHT_BG = "#F4F5F6"


def clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=2.5)


def tight_crop_rgb(path: Path, pad: int = 12) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    # Use alpha if transparent; otherwise non-white mask
    if arr[:, :, 3].min() < 250:
        mask = arr[:, :, 3] > 10
    else:
        mask = (arr[:, :, :3] < 248).any(axis=2)
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
    return arr[y0:y1, x0:x1]


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", dpi=300)
    fig.savefig(OUT / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT / stem}.{{pdf,png}}")


# ---------------------------------------------------------------------------
# 1. Supplementary Fig. S4: TICAM-1 TIR (crowded Rossmann fold, E4)
# ---------------------------------------------------------------------------
def build_tir() -> None:
    H = 104.0
    fig, cv = C.new_fig(H)
    tir_dir = V15 / "e4/tir"
    im_hom = tight_crop_rgb(tir_dir / "tir_query_homologue.png", pad=16)
    im_ana = tight_crop_rgb(tir_dir / "tir_query_analogue.png", pad=16)

    # Panel a: Homologue
    S.letter(fig, 1.0, 1.5, "a")
    C.T(cv, 6.5, 3.0, "Homologue · CATH 3.40.50.10140 (ECOD 2007.9)", weight="bold", color=TEAL)
    C.T(cv, 6.5, 6.8, "Human TICAM-1 TIR (2m1xA00, grey) vs Brucella TcpB TIR (4lqcB00, teal)", color=MUTED, fontsize=6.5)
    w_im = 72.0
    h_hom = w_im * im_hom.shape[0] / im_hom.shape[1]
    h_hom = min(h_hom, 56.0)
    w_hom = h_hom * im_hom.shape[1] / im_hom.shape[0]
    ax_a = S.axes_mm(fig, 10.0, 10.0, w_hom, h_hom)
    ax_a.imshow(im_hom); ax_a.axis("off")

    # Panel b: Analogue
    S.letter(fig, 92.0, 1.5, "b")
    C.T(cv, 97.5, 3.0, "Analogue · CATH 3.40.50.300 (ECOD 2004.1)", weight="bold", color="#b06a00")
    C.T(cv, 97.5, 6.8, "Human TICAM-1 TIR (2m1xA00, grey) vs LepA GTPase (3cb4A01, gold)", color=MUTED, fontsize=6.5)
    h_ana = min(w_im * im_ana.shape[0] / im_ana.shape[1], 56.0)
    w_ana = h_ana * im_ana.shape[1] / im_ana.shape[0]
    ax_b = S.axes_mm(fig, 101.0, 10.0, w_ana, h_ana)
    ax_b.imshow(im_ana); ax_b.axis("off")

    # Panel c: Aligned strand 1-helix 1 motif & quantitative distance vs TM comparison
    y_c = 70.0
    S.letter(fig, 1.0, y_c - 1.5, "c")
    C.T(cv, 6.5, y_c, "Structurally equivalent strand 1–helix 1 motif (TICAM-1 res. 397–407)", weight="bold")
    C.T(cv, 114.0, y_c, "Geometry vs ContrasTED separation", weight="bold")

    # Motif strip (left)
    box_x, box_y, box_w, box_h = 6.5, y_c + 4.5, 99.0, 26.5
    cv.add_patch(FancyBboxPatch((box_x, box_y), box_w, box_h, boxstyle="round,pad=0,rounding_size=1.8",
                                facecolor=LIGHT_BG, edgecolor="none", zorder=0))
    seqs = [
        ("TICAM-1 TIR", "FVILHARADEH", INK, "TIR box 1 (red)"),
        ("TcpB TIR",    "FFIAHAIEDKE", TEAL, "TIR box 1 (identical His/Asp)"),
        ("LepA GTPase", "IIAHIDHGKST", "#b06a00", "Strand 1 → Walker A (P-loop)"),
    ]
    cw = 3.2
    xs = box_x + 28.0
    # Highlight His401 (idx 4) and Asp405 (idx 8) shared by TIR box 1
    for hi in (4, 8):
        cv.add_patch(FancyBboxPatch((xs + hi * cw - cw / 2 + 0.2, box_y + 3.0), cw - 0.4, 13.0,
                                    boxstyle="round,pad=0,rounding_size=0.5", facecolor="#D7EFEF", edgecolor="none", zorder=1))
    for r_i, (label, seq, col, note) in enumerate(seqs):
        yr = box_y + 6.5 + r_i * 7.2
        C.T(cv, xs - 2.5, yr, label, ha="right", weight="bold", color=col, fontsize=6.6)
        for j, ch in enumerate(seq):
            is_tir_id = r_i in (0, 1) and j in (0, 2, 4, 5, 8)
            C.T(cv, xs + j * cw, yr, ch, ha="center", family="monospace", color=col,
                weight="bold" if is_tir_id else "normal", fontsize=6.8)
        C.T(cv, xs + len(seq) * cw + 2.0, yr, note, color=MUTED, fontsize=6.1)

    # Bar comparison (right): TM-score vs ContrasTED distance
    ax_bar = S.axes_mm(fig, 118.0, y_c + 5.5, 56.0, 24.0)
    clean_ax(ax_bar)
    x = np.array([0.0, 1.0])
    w = 0.30
    hom_vals = [0.55, 0.23]
    ana_vals = [0.53, 0.91]
    b1 = ax_bar.bar(x - w / 2, hom_vals, width=w, color=TEAL, label="Homologue (TcpB TIR)")
    b2 = ax_bar.bar(x + w / 2, ana_vals, width=w, color=GOLD, label="Analogue (LepA GTPase)")
    ax_bar.axhline(0.25, color=RUST_DARK, ls="--", lw=0.75)
    ax_bar.text(0.50, 0.29, "cutoff d = 0.25", color=RUST_DARK, fontsize=5.6, ha="center")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["TM-score\n(query norm.)", "ContrasTED\ndistance d"], fontsize=6.3)
    ax_bar.set_ylim(0, 1.12)
    ax_bar.set_yticks([0.0, 0.5, 1.0])
    ax_bar.tick_params(axis="y", labelsize=6.0)
    ax_bar.legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 1.06), handlelength=1.0)

    save_fig(fig, "nc15_figS_tir")


# ---------------------------------------------------------------------------
# 2. Supplementary Fig. S8: Human ESCO2 pathogenic-variant validation (E3)
# ---------------------------------------------------------------------------
def build_esco2() -> None:
    H = 74.0
    fig, cv = C.new_fig(H)
    rdir = V15 / "e3/renders_v15"
    full = mpimg.imread(rdir / "esco2_full_crop.png")
    zoom = mpimg.imread(rdir / "esco2_zoom_crop.png")
    zp = json.loads((rdir / "esco2_zoom_px.json").read_text())

    S.letter(fig, 1.0, 1.5, "a")
    C.T(cv, 6.5, 3.0, "Human ESCO2 (Q56NI9_TED02) · GNAT", weight="bold")
    x0, wf = 4.0, 58.0
    hf = wf * full.shape[0] / full.shape[1]
    ax_f = S.axes_mm(fig, x0, 8.0, wf, hf)
    ax_f.imshow(full); ax_f.axis("off")

    S.letter(fig, 66.0, 1.5, "b")
    C.T(cv, 71.5, 3.0, "Acetyl-CoA binding cleft (Motif A)", weight="bold")
    bx0, bw, yb0, bh = 68.0, 58.0, 8.0, hf
    cv.add_patch(FancyBboxPatch((bx0, yb0), bw, bh, boxstyle="round,pad=0,rounding_size=2.2",
                                facecolor=LIGHT_BG, edgecolor="none", zorder=0))
    wz = bw - 4.0
    hz = wz * zoom.shape[0] / zoom.shape[1]
    xz, yz = bx0 + (bw - wz) / 2, yb0 + (bh - hz) / 2
    ax_z = S.axes_mm(fig, xz, yz, wz, hz)
    ax_z.imshow(zoom); ax_z.axis("off")

    px2mm = lambda p: (xz + p[0] * wz / zp["size"][0], yz + p[1] * hz / zp["size"][1])  # noqa: E731
    halo = [pe.withStroke(linewidth=2.4, foreground=LIGHT_BG)]

    # Place labels cleanly in open space around zoom coordinates
    w_pt = px2mm(zp["px"]["w539"])
    l_pt = px2mm(zp["px"]["l221"])
    d_pt = px2mm(zp["px"]["dash_mid"])

    # Trp539 (pathogenic Roberts syndrome variant)
    tx_w, ty_w = bx0 + bw - 3.0, yb0 + 7.0
    cv.plot([w_pt[0], tx_w - 11.5], [w_pt[1] - 1.5, ty_w + 1.5], color=RUST, lw=0.6, zorder=5)
    C.T(cv, tx_w, ty_w, "Trp539 (p.Trp539Gly)", ha="right", color=RUST, weight="bold", fontsize=6.5, path_effects=halo, zorder=6)

    # Yeast Hat1 Leu221 — open space to right of cleft
    tx_l, ty_l = bx0 + bw - 2.0, yb0 + bh - 4.0
    cv.plot([l_pt[0] + 1.0, tx_l - 6.0], [l_pt[1] + 1.5, ty_l - 2.2], color=PLUM, lw=0.55, zorder=5)
    C.T(cv, tx_l, ty_l, "Hat1 Leu221", ha="right", color=PLUM, weight="bold", fontsize=6.3, path_effects=halo, zorder=6)

    # Acetyl-CoA
    C.T(cv, bx0 + 3.5, yb0 + bh - 4.5, "Acetyl-CoA\n(from ESCO1 4MXE)", ha="left", va="bottom",
        color=NAVY, weight="bold", fontsize=6.2, path_effects=halo, zorder=6)

    # Distance 4.2 A cleanly on right side of dash in open space
    C.T(cv, d_pt[0] + 1.8, d_pt[1] + 0.5, "4.2 Å", ha="left", va="center",
        color=INK, weight="bold", fontsize=6.2, path_effects=halo, zorder=6)

    # Connector lines from full structure to zoom box
    sx, sy = x0 + wf * 0.50, 8.0 + hf * 0.62
    for yy in (yb0 + 3.0, yb0 + bh - 3.0):
        cv.plot([sx, bx0], [sy, yy], color=INK, lw=0.45, ls=(0, (2, 2)), zorder=1)

    # Right-hand key & verification summary
    kx, ky = bx0 + bw + 5.0, 10.0
    entries = [
        (TEAL, "Human ESCO2", "Q56NI9_TED02 (res. 420–598)"),
        (RUST, "p.Trp539Gly", "Roberts syndrome (humsavar LP/P)"),
        (PLUM, "Yeast Hat1", "GNAT core (PDB 1BOB, 13–20% id.)"),
        (NAVY, "Acetyl-CoA", "Placed from human ESCO1 (4MXE)"),
    ]
    for col, title, sub in entries:
        C.rect(cv, kx, ky - 1.2, 2.5, 2.5, col, edge="none")
        C.T(cv, kx + 3.6, ky, title, weight="bold", fontsize=6.7)
        C.T(cv, kx + 3.6, ky + 3.5, sub, color=MUTED, fontsize=6.1)
        ky += 9.2

    ky += 1.5
    C.T(cv, kx, ky, "ContrasTED distance: 0.19", weight="bold", fontsize=6.4)
    C.T(cv, kx, ky + 3.8, "Aligned to acetyl-CoA site in 8/8", color=MUTED, fontsize=6.1)
    C.T(cv, kx, ky + 7.2, "distant Swiss-Prot GNAT relatives", color=MUTED, fontsize=6.1)
    C.T(cv, kx, ky + 11.4, "Independent check: ESCO1 4MXE", weight="bold", fontsize=6.3)
    C.T(cv, kx, ky + 15.0, "TM-score 0.90 · 60% id. · Trp773", color=MUTED, fontsize=6.1)

    save_fig(fig, "nc15_figS_esco2")


# ---------------------------------------------------------------------------
# 3. Supplementary Fig. S12: Fold geometry, superfold enrichment & SSE Pfam parity
# ---------------------------------------------------------------------------
def build_fold_pfam() -> None:
    H = 128.0
    fig, cv = C.new_fig(H)

    v1 = json.loads((V15 / "verify/v1_e2/v1_e2_summary.json").read_text())
    topo = pd.read_csv(V15 / "verify/v1_e2/topo_bidir_cov70_nsse6.tsv", sep="\t").head(10)
    sse = pd.read_csv(V15 / "e2/pfam_gap_by_sse.tsv", sep="\t")

    # Panel a: Structural match geometry across reference libraries
    S.letter(fig, 1.0, 1.5, "a")
    C.T(cv, 6.5, 3.0, "Structural match geometry across reference libraries", weight="bold")
    ax_a = S.axes_mm(fig, 42.0, 15.5, 132.0, 32.0)
    clean_ax(ax_a)
    g = v1["geometry"]
    rows_a = [
        ("CATH S95 (all)", g["novel_cath_all24298"]),
        ("ECOD F40 (all)", g["novel_ecod_all24298"]),
        ("PDB chains (all)", g["novel_pdb_all24298"]),
        ("Union (all 24,298)", g["novel_union_cath_ecod_pdb"]),
        ("Union (≥ 6 SSEs)", g["novel_union_nsse_ge6"]),
    ]
    y_pos = np.arange(len(rows_a))[::-1]
    cols_g = [RUST_DARK, "#c45e41", "#e4a793", "#d5dae0"]
    labs_g = ["Bidirectional full domain (≥ 70% both)", "Query-covered only (≥ 70% query)",
              "Target-covered motif / subdomain", "No match"]
    for idx, (lab, d) in enumerate(rows_a):
        n = d["n_units"]
        p1 = 100 * d["excl_strict_bidir70"] / n
        p2 = 100 * d["excl_qcovered_not_bidir70"] / n
        p3 = 100 * d["excl_tonly_motif_70"] / n
        p4 = 100 * d["excl_no_match"] / n
        left = 0.0
        for j, pct in enumerate((p1, p2, p3, p4)):
            ax_a.barh(y_pos[idx], pct, left=left, height=0.62, color=cols_g[j],
                      label=labs_g[j] if idx == 0 else None)
            if pct >= 9.0:
                ax_a.text(left + pct / 2, y_pos[idx], f"{pct:.1f}%", ha="center", va="center",
                          fontsize=5.8, color="white" if j < 2 else INK, fontweight="bold" if j == 0 else "normal")
            left += pct
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=6.4)
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Share of putative novel superfamilies (%)", fontsize=6.5)
    ax_a.tick_params(axis="x", labelsize=6.0)
    ax_a.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.03))

    # Panel b: Top 10 CATH topologies in strict bidirectional >= 6 SSE subset
    y_b = 60.0
    S.letter(fig, 1.0, y_b - 1.5, "b")
    C.T(cv, 6.5, y_b, "Top CATH folds (strict bidirectional, ≥ 6 SSEs)", weight="bold")
    ax_b = S.axes_mm(fig, 42.0, y_b + 6.5, 48.0, 50.0)
    clean_ax(ax_b)
    short_names = {
        "2.60.40": "Ig-like (2.60.40)",
        "3.30.70": "α/β-plait (3.30.70)",
        "2.60.120": "Jelly roll (2.60.120)",
        "1.20.120": "4-helix bundle (1.20.120)",
        "3.40.50": "Rossmann (3.40.50)",
        "1.20.58": "MMO-like (1.20.58)",
        "1.10.10": "Winged helix (1.10.10)",
        "2.40.128": "Lipocalin (2.40.128)",
        "1.25.40": "TPR (1.25.40)",
        "2.30.30": "SH3 barrel (2.30.30)",
    }
    yb = np.arange(len(topo))[::-1]
    ax_b.axvline(1.0, color=MUTED, ls="--", lw=0.75)
    for i, (_, r) in enumerate(topo.iterrows()):
        col = STEEL if r["ratio"] < 0.7 else (RUST_DARK if r["ratio"] > 1.2 else GOLD)
        ax_b.plot([r["ratio_lo"], r["ratio_hi"]], [yb[i], yb[i]], color=col, lw=1.3)
        ax_b.scatter([r["ratio"]], [yb[i]], color=col, s=18, zorder=4)
        ax_b.text(14.5, yb[i], f"{r['ratio']:.2f}× ({100 * r['dark_share_in_T']:.0f}%)",
                  va="center", ha="left", fontsize=5.5, color=INK)
    ax_b.text(14.5, yb[0] + 0.85, "Ratio (unann.)", va="bottom", ha="left", fontsize=5.4, color=MUTED, fontweight="bold")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.2, 12.5)
    ax_b.set_xticks([0.25, 0.5, 1, 2, 4, 8])
    ax_b.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"], fontsize=6.0)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([short_names.get(str(t), str(t)) for t in topo["topology"]], fontsize=6.0)
    ax_b.set_xlabel("Enrichment ratio (novel / known share)", fontsize=6.3)

    # Panel c: Pfam absence by SSE stratum (strict >=50% vs any hit)
    S.letter(fig, 125.0, y_b - 1.5, "c")
    C.T(cv, 130.5, y_b, "Pfam absence across SSE bins", weight="bold")
    ax_c = S.axes_mm(fig, 134.0, y_b + 6.5, 42.0, 50.0)
    clean_ax(ax_c)
    bins = ["<6", "6-9", "10-14", ">=15"]
    x_c = np.arange(len(bins))
    w = 0.34
    kn_dark = [100 * sse[(sse.sse_bin == b) & (sse.set == "known")].iloc[0]["dark"] for b in bins]
    nv_dark = [100 * sse[(sse.sse_bin == b) & (sse.set == "novel")].iloc[0]["dark"] for b in bins]
    kn_nohit = [100 * sse[(sse.sse_bin == b) & (sse.set == "known")].iloc[0]["nohit"] for b in bins]
    nv_nohit = [100 * sse[(sse.sse_bin == b) & (sse.set == "novel")].iloc[0]["nohit"] for b in bins]
    ax_c.bar(x_c - w / 2, kn_dark, width=w, color=GOLD, label="Known CATH (≥ 50% cov.)")
    ax_c.bar(x_c + w / 2, nv_dark, width=w, color=RUST_DARK, label="Putative novel (≥ 50% cov.)")
    ax_c.scatter(x_c - w / 2, kn_nohit, facecolors="white", edgecolors=INK, s=15, lw=0.8, zorder=5, label="Zero Pfam hit (any length)")
    ax_c.scatter(x_c + w / 2, nv_nohit, facecolors="white", edgecolors=INK, s=15, lw=0.8, zorder=5)
    for i in range(len(bins)):
        ax_c.text(x_c[i] - w / 2, kn_dark[i] + 1.8, f"{kn_dark[i]:.0f}%", ha="center", fontsize=5.5, color=INK)
        ax_c.text(x_c[i] + w / 2, nv_dark[i] + 1.8, f"{nv_dark[i]:.0f}%", ha="center", fontsize=5.5, color=RUST_DARK, fontweight="bold")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["< 6", "6–9", "10–14", "≥ 15"], fontsize=6.2)
    ax_c.set_xlabel("Secondary-structure elements", fontsize=6.3)
    ax_c.set_ylabel("Unannotated in Pfam (%)", fontsize=6.3)
    ax_c.set_ylim(0, 102)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.tick_params(axis="y", labelsize=6.0)
    ax_c.legend(frameon=False, fontsize=5.4, loc="upper right", handlelength=1.0)

    save_fig(fig, "nc15_figS_fold_pfam")


# ---------------------------------------------------------------------------
# 4. Supplementary Fig. S13: Additional conserved-patch families (N830 & N1429)
# ---------------------------------------------------------------------------
def build_extra_cases() -> None:
    H = 114.0
    fig, cv = C.new_fig(H)
    ex_dir = V11 / "examples"

    def draw_row(letter: str, y0: float, title: str, subtitle: str,
                 full_img: Path, zoom_img: Path, zoom_pts_json: Path,
                 label_specs: list[tuple[str, float, float, str]],
                 score_npy: Path, res_start: int, peaks: list[tuple[int, str]],
                 profile_title: str) -> None:
        S.letter(fig, 1.0, y0, letter)
        C.T(cv, 6.5, y0 + 1.4, title, weight="bold", color=RUST_DARK)
        C.T(cv, 6.5, y0 + 5.0, subtitle, color=MUTED, fontsize=6.3)

        # Full overview
        im_f = tight_crop_rgb(full_img, pad=12)
        hf = 41.0
        wf = min(46.0, hf * im_f.shape[1] / im_f.shape[0])
        hf = wf * im_f.shape[0] / im_f.shape[1]
        ax_f = S.axes_mm(fig, 6.0, y0 + 9.0 + (41.0 - hf) / 2, wf, hf)
        ax_f.imshow(im_f); ax_f.axis("off")

        # Zoom panel inside light grey card
        bx0, bw, yb0, bh = 56.0, 50.0, y0 + 8.5, 42.0
        cv.add_patch(FancyBboxPatch((bx0, yb0), bw, bh, boxstyle="round,pad=0,rounding_size=2.0",
                                    facecolor=LIGHT_BG, edgecolor="none", zorder=0))
        im_z = mpimg.imread(zoom_img)
        zp = json.loads(zoom_pts_json.read_text())
        wz, hz = bw - 2.0, bh - 2.0
        # keep aspect ratio
        ar = im_z.shape[1] / im_z.shape[0]
        if wz / hz > ar:
            wz = hz * ar
        else:
            hz = wz / ar
        xz, yz = bx0 + (bw - wz) / 2, yb0 + (bh - hz) / 2
        ax_z = S.axes_mm(fig, xz, yz, wz, hz)
        ax_z.imshow(im_z); ax_z.axis("off")

        halo = [pe.withStroke(linewidth=2.2, foreground=LIGHT_BG)]
        for key, dx, dy, ha in label_specs:
            px, py = zp["pts"][key]
            ax_mm = xz + px * wz / zp["size"][0]
            ay_mm = yz + py * hz / zp["size"][1]
            tx, ty = ax_mm + dx, ay_mm + dy
            cv.plot([ax_mm, tx - (0.6 if ha == "left" else -0.6)], [ay_mm, ty], color=RUST_DARK, lw=0.55, zorder=5)
            C.T(cv, tx, ty, key, ha=ha, va="center", color=RUST_DARK, weight="bold", fontsize=6.1, path_effects=halo, zorder=6)

        # ScoreCons profile (right)
        scores = np.load(score_npy)
        res_x = np.arange(res_start, res_start + len(scores))
        ax_p = S.axes_mm(fig, 118.0, y0 + 13.0, 56.0, 31.0)
        clean_ax(ax_p)
        ax_p.fill_between(res_x, 0, scores, color="#f0d5cd", alpha=0.8)
        ax_p.plot(res_x, scores, color="#7b8494", lw=0.65)
        ax_p.axhline(0.70, color="#9ba3b0", ls="--", lw=0.6)
        for rnum, rlab in peaks:
            idx = rnum - res_start
            if 0 <= idx < len(scores):
                sc = float(scores[idx])
                ax_p.plot([rnum, rnum], [0, sc], color=RUST_DARK, lw=0.95)
                ax_p.scatter([rnum], [sc], color=RUST_DARK, s=11, zorder=5)
                ax_p.text(rnum, min(1.06, sc + 0.04), rlab, ha="center", va="bottom",
                          fontsize=5.6, color=RUST_DARK, fontweight="bold")
        ax_p.set_title(profile_title, fontsize=6.6, fontweight="bold", pad=6)
        ax_p.set_ylim(0, 1.15)
        ax_p.set_yticks([0, 0.5, 1.0])
        ax_p.set_yticklabels(["0", "0.5", "1"], fontsize=5.8)
        ax_p.set_ylabel("ScoreCons", fontsize=6.2)
        ax_p.set_xlabel("Residue", fontsize=6.2)
        ax_p.tick_params(axis="x", labelsize=5.8)

    # Row a: A0A1Y2R010_TED01 (G830, kinase-like N-lobe)
    draw_row(
        "a", 1.5,
        "Putative novel superfamily in a known fold · A0A1Y2R010_TED01",
        "Kinase-like N-lobe (759 S50 clusters; unannotated in Pfam; followed by a kinase C-lobe in 9/10 sampled proteins)",
        ex_dir / "renders/fig6_cath_G830_warm_full.png",
        ex_dir / "renders/fig6_cath_G830_warm_zoom.png",
        ex_dir / "renders/fig6_cath_G830_warm_zoom_pts.json",
        [("Lys47", -13.0, -3.5, "right"), ("Glu72", 7.5, -5.5, "left"),
         ("Arg65", -5.5, -4.0, "right"), ("Tyr89", 6.5, 5.5, "left")],
        ex_dir / "scores/N830.npy", 2,
        [(47, "Lys47"), (72, "Glu72")],
        "Sequence conservation (741 aligned S50)",
    )

    # Row b: A0A0B4HA38_TED01 (G1429, fungal disulfide-stabilised putative novel fold)
    # Note: N1429 PDB spans res 7..282 with 260 residues; map exact residue numbers from PDB
    pdb_1429 = sorted((ex_dir / "pdbs").glob("*A0A0B4HA38*"))[0]
    res_1429 = []
    seen = set()
    for line in pdb_1429.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            rn = int(line[22:26])
            if rn not in seen:
                seen.add(rn); res_1429.append(rn)
    # Draw row b with custom x-axis mapping via actual PDB residue numbers
    y0 = 58.5
    S.letter(fig, 1.0, y0, "b")
    C.T(cv, 6.5, y0 + 1.4, "Putative novel superfamily in a novel fold · A0A0B4HA38_TED01", weight="bold", color=RUST_DARK)
    C.T(cv, 6.5, y0 + 5.0, "Fungal single-domain fold (451 S50 clusters; no Pfam, CATH, ECOD or PDB match; 6 conserved cysteines in 3 disulfides)",
        color=MUTED, fontsize=6.3)

    im_f = tight_crop_rgb(ex_dir / "renders/fig6_never_G1429_vg_full.png", pad=12)
    hf = 41.0
    wf = min(46.0, hf * im_f.shape[1] / im_f.shape[0])
    hf = wf * im_f.shape[0] / im_f.shape[1]
    ax_f = S.axes_mm(fig, 6.0, y0 + 9.0 + (41.0 - hf) / 2, wf, hf)
    ax_f.imshow(im_f); ax_f.axis("off")

    bx0, bw, yb0, bh = 56.0, 50.0, y0 + 8.5, 42.0
    cv.add_patch(FancyBboxPatch((bx0, yb0), bw, bh, boxstyle="round,pad=0,rounding_size=2.0",
                                facecolor=LIGHT_BG, edgecolor="none", zorder=0))
    im_z = mpimg.imread(ex_dir / "renders/fig6_never_G1429_vg_zoom.png")
    zp = json.loads((ex_dir / "renders/fig6_never_G1429_vg_zoom_pts.json").read_text())
    wz, hz = bw - 2.0, bh - 2.0
    ar = im_z.shape[1] / im_z.shape[0]
    if wz / hz > ar:
        wz = hz * ar
    else:
        hz = wz / ar
    xz, yz = bx0 + (bw - wz) / 2, yb0 + (bh - hz) / 2
    ax_z = S.axes_mm(fig, xz, yz, wz, hz)
    ax_z.imshow(im_z); ax_z.axis("off")

    halo = [pe.withStroke(linewidth=2.2, foreground=LIGHT_BG)]
    cys_labels = [
        ("Cys28",   5.5,  5.0, "left",  "Cys28–Cys61"),
        ("Cys93",   7.5,  2.5, "left",  "Cys93–Cys153"),
        ("Cys154", -4.5, -5.0, "right", "Cys154–Cys166"),
    ]
    for key, dx, dy, ha, text in cys_labels:
        px, py = zp["pts"][key]
        ax_mm = xz + px * wz / zp["size"][0]
        ay_mm = yz + py * hz / zp["size"][1]
        tx, ty = ax_mm + dx, ay_mm + dy
        cv.plot([ax_mm, tx - (0.6 if ha == "left" else -0.6)], [ay_mm, ty], color=RUST_DARK, lw=0.55, zorder=5)
        C.T(cv, tx, ty, text, ha=ha, va="center", color=RUST_DARK, weight="bold", fontsize=5.9, path_effects=halo, zorder=6)

    scores = np.load(ex_dir / "scores/N1429.npy")
    res_x = np.array(res_1429)
    ax_p = S.axes_mm(fig, 118.0, y0 + 13.0, 56.0, 31.0)
    clean_ax(ax_p)
    ax_p.fill_between(res_x, 0, scores, color="#f0d5cd", alpha=0.8)
    ax_p.plot(res_x, scores, color="#7b8494", lw=0.65)
    ax_p.axhline(0.70, color="#9ba3b0", ls="--", lw=0.6)
    r2i = {rn: i for i, rn in enumerate(res_1429)}
    for rnum, rlab, xoff, ha_p, ypad in [(28, "Cys28", 0, "center", 0.04), (61, "Cys61", 0, "center", 0.04),
                                         (93, "Cys93", -3, "right", 0.04), (153, "Cys153/154", -4, "right", 0.05),
                                         (166, "Cys166", 7, "left", 0.04)]:
        if rnum in r2i:
            sc = float(scores[r2i[rnum]])
            ax_p.plot([rnum, rnum], [0, sc], color=RUST_DARK, lw=0.9)
            ax_p.scatter([rnum], [sc], color=RUST_DARK, s=10, zorder=5)
            if rlab:
                ax_p.text(rnum + xoff, min(1.08, sc + ypad), rlab, ha=ha_p, va="bottom",
                          fontsize=5.2, color=RUST_DARK, fontweight="bold")
    ax_p.set_title("Sequence conservation (138 aligned S50)", fontsize=6.6, fontweight="bold", pad=6)
    ax_p.set_ylim(0, 1.15)
    ax_p.set_yticks([0, 0.5, 1.0])
    ax_p.set_yticklabels(["0", "0.5", "1"], fontsize=5.8)
    ax_p.set_ylabel("ScoreCons", fontsize=6.2)
    ax_p.set_xlabel("Residue", fontsize=6.2)
    ax_p.tick_params(axis="x", labelsize=5.8)

    save_fig(fig, "nc15_figS_extra_cases")


if __name__ == "__main__":
    build_tir()
    build_esco2()
    build_fold_pfam()
    build_extra_cases()
