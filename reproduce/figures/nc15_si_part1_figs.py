"""Generate four polished Supplementary Figures (Part 1) for the v15 Nature Communications manuscript.

Outputs (PDF + 300 dpi PNG in _contrasted-manuscript/figures/nc15/):
  1. nc15_figS_gains.{pdf,png}              SFig. 1: Cumulative gain share & >=40k globular-like gains
  2. nc15_figS_homology.{pdf,png}           SFig. 2: Seen-superfamily within-fold AUC & gain over structure model
  3. nc15_figS_conformal.{pdf,png}          SFig. 4: Conformal risk-control stability across splits & seeds
  4. nc15_figS_prostt5_layer_loo.{pdf,png}  SFig. 12a: Pooled S40+S20 H-level LOO accuracy vs encoder layer

Run:
    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_si_part1_figs.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "reproduce", ROOT / "reproduce/_compat/analysis/natcomms_v6/conformal"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from figs import colors as FC  # noqa: E402
from figs.audit import audit as audit_fig  # noqa: E402
from figs.layout import T, axes_mm, letter, new_figure  # noqa: E402
from figs.profiles import MM  # noqa: E402
from figs.style import apply_style, init as init_style  # noqa: E402

OUT = ROOT / "_contrasted-manuscript/figures/nc15"
OUT.mkdir(parents=True, exist_ok=True)

# Verified data roots
GAINS_DIR = ROOT / "outputs/natcomms_v3/ws1_v11"
A1_SUMMARY = ROOT / "outputs/natcomms_figures_2026-10-29/ws_a_homology_evidence/a1_summary.json"
H2_PANEL_B = ROOT / "outputs/natcomms_figures_2026-10-29/ws_h_submission/h2/h2_panel_b.tsv"
CONFORMAL_DIR = ROOT / "outputs/natcomms_v6/conformal"
PROSTT5_LOO_DIR = ROOT / "reproduce/baselines/results/prostt5_layer_loo"
ESMC_LOO_DIR = ROOT / "reports/esmc_layer_loo"
LEGACY_LOO_PDF = ROOT / "_contrasted-manuscript/figures/prostt5_layer_loo.pdf"

FS = 8.0
FS_TICK = 7.5
MINUS = FC.MINUS
EN = FC.EN


def save_and_audit(fig: plt.Figure, stem: str, *, min_pt: float = 7.5) -> None:
    """Run automated typography/overlap/contrast audit and save PDF + 300 dpi PNG."""
    issues = audit_fig(fig, min_pt=min_pt)
    for ext in (".pdf", ".png"):
        fig.savefig(OUT / f"{stem}{ext}", dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {OUT / stem}.{{pdf,png}}; audit issues: {len(issues)}")
    for issue in issues:
        print(f"  AUDIT [{stem}]: {issue}")


# ---------------------------------------------------------------------------
# 1. nc15_figS_gains (SFig. 1)
# ---------------------------------------------------------------------------
def _cumulative_share(values: np.ndarray) -> np.ndarray:
    v = np.sort(values)[::-1]
    return np.cumsum(v) / v.sum()


def _shorten_sf_label(sf: str, name: object, max_chars: int = 64) -> str:
    full = f"{sf}  {name}" if isinstance(name, str) and name.strip() else sf
    if len(full) <= max_chars:
        return full
    # Trim cleanly at a word boundary
    cut = full[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:/-")
    return cut + "…"


def build_gains() -> None:
    init_style("natcomms")

    g = pd.read_csv(GAINS_DIR / "gains_per_sf.tsv", sep="\t")
    g = g[g["n_gain"] > 0].copy()
    summ = pd.read_csv(GAINS_DIR / "gains_summary.tsv", sep="\t").set_index("view").loc["v4.4"]
    assert summ["baseline"] == "v11"
    assert len(g) == int(summ["sf_with_gain"])
    assert int(g["n_gain"].sum()) == int(summ["gained_domains"]) == 12_379_247
    g["is_1205"] = g["sf"].str.startswith("1.20.5.")

    fig, _ = new_figure(148.0, width=180.0)

    # Panel a: Cumulative share (%) vs Superfamily rank
    letter(fig, 1.0, 1.5, "a")
    ax_a = axes_mm(fig, 16.0, 5.5, 158.0, 45.0)

    cg = _cumulative_share(g["n_gain"].to_numpy())
    ct = _cumulative_share(g["n_ted_h"].to_numpy())
    r = np.arange(1, len(g) + 1)

    ax_a.plot(r, 100.0 * cg, color=FC.NAVY, lw=1.5, zorder=3)
    ax_a.plot(r, 100.0 * ct, color=FC.GOLD, lw=1.5, zorder=2)
    ax_a.plot(10, 100.0 * cg[9], "o", color=FC.NAVY, ms=4.2, zorder=4)
    ax_a.plot(10, 100.0 * ct[9], "o", color=FC.GOLD, mec=FC.GOLD_DARK, mew=0.6, ms=4.2, zorder=4)

    # Crisp direct labels in semantic hue (high contrast on white; zero grey text)
    ax_a.text(
        8.2,
        100.0 * cg[9] + 3.0,
        f"top 10: {100.0 * cg[9]:.1f}%",
        fontsize=FS_TICK,
        color=FC.NAVY,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        13.0,
        100.0 * ct[9] - 3.0,
        f"top 10: {100.0 * ct[9]:.1f}%",
        fontsize=FS_TICK,
        color=FC.GOLD_DARK,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax_a.text(
        70.0,
        70.0,
        "ContrasTED gains",
        fontsize=FS,
        color=FC.NAVY,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        260.0,
        62.0,
        "TED v1.1 superfamily",
        fontsize=FS,
        color=FC.GOLD_DARK,
        fontweight="bold",
        ha="left",
        va="top",
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(1, len(g))
    ax_a.set_xticks([1, 10, 100, 1000])
    ax_a.set_xticklabels(["1", "10", "100", "1,000"])
    ax_a.minorticks_off()
    ax_a.set_ylim(0, 100)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    apply_style(ax_a, "y")
    ax_a.set_xlabel("Superfamily rank", labelpad=2.5)
    ax_a.set_ylabel("Cumulative share (%)", labelpad=2.5)

    # Panel b: Superfamilies with >= 40,000 globular-like gains (excluding 1.20.5)
    letter(fig, 1.0, 62.5, "b")
    ax_b = axes_mm(fig, 103.0, 66.0, 71.0, 70.0)

    d = g[~g["is_1205"]].sort_values("n_gain_glob", ascending=False)
    d = d[d["n_gain_glob"] >= 40_000].iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))

    ax_b.barh(y, d["n_gain_glob"] / 1e3, height=0.68, color=FC.NAVY, lw=0, zorder=2)
    labels = [_shorten_sf_label(sf, nm, max_chars=80) for sf, nm in zip(d["sf"], d["name"], strict=True)]
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=FS_TICK, color=FC.INK)

    for yy, v, fc in zip(y, d["n_gain_glob"] / 1e3, d["fold_change_glob"], strict=True):
        ax_b.text(v + 3.2, yy, f"×{fc:.1f}", fontsize=FS_TICK, va="center", ha="left", color=FC.INK)

    ax_b.set_xlim(0, 232)
    ax_b.set_xticks([0, 50, 100, 150, 200])
    ax_b.set_ylim(-0.6, len(d) - 0.4)
    apply_style(ax_b, "x")
    ax_b.tick_params(axis="y", length=0, pad=3)
    ax_b.set_xlabel("Globular-like gains (thousands)", labelpad=2.5)

    save_and_audit(fig, "nc15_figS_gains")


# ---------------------------------------------------------------------------
# 2. nc15_figS_homology (SFig. 2)
# ---------------------------------------------------------------------------
def _bin_label(name: str) -> str:
    low, high = (float(v) for v in name.strip("[)").split(","))
    if high > 1.0:
        return f"≥{low:.1f}"
    return f"{low:.1f}{EN}{high:.1f}"


def build_homology() -> None:
    init_style("natcomms")

    a1 = json.loads(A1_SUMMARY.read_text())
    panel_b = pd.read_csv(H2_PANEL_B, sep="\t").set_index("row")

    assert a1["n_test_queries"] == 830
    seen_ct = panel_b.loc["Seen: + ContrasTED"]
    seen_pt = panel_b.loc["Seen: + ProstT5"]
    # Cross-check h2_panel_b.tsv against a1_summary.json
    assert abs(float(seen_ct["value"]) - a1["delta_auc: structure + trained distance - structure"]["value"]) < 1e-12
    assert abs(float(seen_pt["value"]) - a1["delta_auc: structure + frozen distance - structure"]["value"]) < 1e-12

    fig, cv = new_figure(68.0, width=180.0)

    # Panel a: Within-query AUC across all five max(qTM, tTM) bins (seen superfamilies only)
    letter(fig, 1.0, 1.5, "a")

    ax_key = axes_mm(fig, 13.5, 1.5, 92.0, 4.5)
    ax_key.axis("off")
    key_items = (
        ("o", FC.NAVY, FC.NAVY, "ContrasTED"),
        ("s", FC.LAVENDER, FC.LAVENDER, "Frozen ProstT5"),
        ("^", "white", FC.INK, "TM-score"),
    )
    leg = ax_key.legend(
        [Line2D([], [], ls="none", marker=m, mfc=f, mec=e, mew=0.95, ms=4.5) for m, f, e, _ in key_items],
        [lbl for *_, lbl in key_items],
        loc="center left",
        ncol=3,
        frameon=False,
        fontsize=FS_TICK,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=1.4,
        borderaxespad=0,
    )
    for txt in leg.get_texts():
        txt.set_color(FC.INK)

    ax_a = axes_mm(fig, 14.0, 13.0, 89.0, 43.0)
    bins = [_bin_label(b["bin"]) for b in a1["tm_bins_test"]]
    series_a = (
        ("d_trained", FC.NAVY, "o", FC.NAVY, 4.4),
        ("d_frozen", FC.LAVENDER, "s", FC.LAVENDER, 4.2),
        ("max_tm", FC.INK, "^", "white", 4.5),
    )
    for offset, (key, col, marker, face, ms) in zip((-0.22, 0.0, 0.22), series_a, strict=True):
        xs = np.arange(len(bins)) + offset
        ys = [b[f"auc_{key}"] for b in a1["tm_bins_test"]]
        lo = [b[f"auc_{key}_ci"][0] for b in a1["tm_bins_test"]]
        hi = [b[f"auc_{key}_ci"][1] for b in a1["tm_bins_test"]]
        ax_a.vlines(xs, lo, hi, color=col, lw=1.1, zorder=2)
        ax_a.plot(xs, ys, marker, color=col, mfc=face, mec=col, mew=0.95, ms=ms, ls="none", zorder=3)

    ax_a.axhline(0.5, color=FC.GREY, lw=0.7, ls=(0, (3, 2.5)), zorder=1)
    apply_style(ax_a, "y")
    ax_a.set_xticks(range(len(bins)))
    ax_a.set_xticklabels(bins, fontsize=FS_TICK, color=FC.INK)
    ax_a.tick_params(axis="x", length=0, pad=3)
    ax_a.set_xlim(-0.55, len(bins) - 0.45)
    ax_a.set_ylim(0.4, 1.0)
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("max(qTM, tTM) bin", labelpad=3)
    ax_a.set_ylabel("AUC, homologue vs analogue", labelpad=2.5)
    ax_a.set_title(
        f"Seen superfamilies (n = {a1['n_test_queries']:,} queries)",
        fontsize=FS,
        fontweight="bold",
        color=FC.INK,
        loc="left",
        pad=4.5,
    )

    # Panel b: AUC gain over structural-alignment logistic model (seen superfamilies only)
    letter(fig, 111.0, 1.5, "b")
    T(cv, 116.5, 4.0, "Gain over structure model", fontsize=FS, weight="bold", color=FC.INK)
    T(cv, 116.5, 8.6, "qTM, tTM, min cov., log(1 + bit score)", fontsize=FS_TICK, color=FC.INK)

    ax_b = axes_mm(fig, 138.0, 15.0, 39.0, 41.0)
    rows_b = (
        ("+ ContrasTED", seen_ct, FC.NAVY, "o", 4.8),
        ("+ Frozen ProstT5", seen_pt, FC.LAVENDER, "s", 4.6),
    )
    ys_b = [1.0, 0.0]
    ax_b.axvline(0.0, color=FC.GREY, lw=0.75, ls=(0, (3, 2.5)), zorder=1)

    for yy, (label, row, col, marker, ms) in zip(ys_b, rows_b, strict=True):
        val, lo, hi = float(row["value"]), float(row["ci_low"]), float(row["ci_high"])
        ax_b.plot([lo, hi], [yy, yy], color=col, lw=1.4, solid_capstyle="round", zorder=2)
        ax_b.plot(val, yy, marker, color=col, mfc=col, mec=col, mew=0.9, ms=ms, ls="none", zorder=3)
        ax_b.text(
            hi + 0.0045,
            yy,
            f"+{val:.3f}",
            va="center",
            ha="left",
            fontsize=FS_TICK,
            fontweight="bold" if col == FC.NAVY else "normal",
            color=FC.INK,
        )

    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=FS_TICK, color=FC.INK)
    ax_b.set_ylim(-0.65, 1.65)
    ax_b.set_xlim(-0.012, 0.105)
    ax_b.set_xticks([0.0, 0.02, 0.04, 0.06, 0.08])
    ax_b.set_xticklabels(["0", "0.02", "0.04", "0.06", "0.08"], fontsize=FS_TICK, color=FC.INK)
    apply_style(ax_b, "x")
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.set_xlabel("AUC gain (95% CI)", labelpad=3)

    save_and_audit(fig, "nc15_figS_homology")


# ---------------------------------------------------------------------------
# 3. nc15_figS_conformal (SFig. 4)
# ---------------------------------------------------------------------------
def _plot_conformal_hist(ax: plt.Axes, x: pd.Series, col: str, target: float, xlabel: str, note: str) -> None:
    ax.hist(100.0 * x, bins=24, color=col, edgecolor="white", linewidth=0.35, zorder=2)
    ax.axvline(100.0 * target, color=FC.INK, lw=0.8, zorder=3)
    ax.axvline(100.0 * x.mean(), color=FC.INK, lw=0.8, ls=(0, (2.2, 1.5)), zorder=3)
    apply_style(ax, "y")
    ax.set_xlabel(xlabel, labelpad=2.0)
    ax.text(1.0, 1.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_TICK, color=FC.INK)


def build_conformal() -> None:
    import c2_conformal as K

    init_style("natcomms")

    res = json.loads((CONFORMAL_DIR / "final.json").read_text())
    ch = pd.read_csv(CONFORMAL_DIR / "final_checks.tsv", sep="\t")
    rs, cv_df = ch[ch["kind"] == "resplit"], ch[ch["kind"] == "sf_cv"]
    alpha = float(res["alpha"])

    fig, cv = new_figure(103.0, width=180.0)

    # Row 1: panels a, b, c
    letter(fig, 1.0, 1.5, "a")
    ax_a = axes_mm(fig, 14.0, 8.0, 44.0, 31.0)
    _plot_conformal_hist(
        ax_a,
        rs["known_wrong"],
        FC.NAVY,
        alpha,
        "Wrong superfamily (%)",
        f"known, mean {100.0 * rs['known_wrong'].mean():.2f}%",
    )
    ax_a.set_ylabel("Re-splits", labelpad=2.0)

    letter(fig, 63.0, 1.5, "b")
    ax_b = axes_mm(fig, 74.0, 8.0, 44.0, 31.0)
    _plot_conformal_hist(
        ax_b,
        rs["absent_rate"],
        FC.RED,
        alpha,
        "Absent domains assigned (%)",
        f"random splits, mean {100.0 * rs['absent_rate'].mean():.2f}%",
    )

    letter(fig, 122.0, 1.5, "c")
    ax_c = axes_mm(fig, 134.0, 8.0, 44.0, 31.0)
    _plot_conformal_hist(
        ax_c,
        cv_df["absent_rate"],
        FC.RED,
        alpha,
        "Absent domains assigned (%)",
        f"superfamilies held out, mean {100.0 * cv_df['absent_rate'].mean():.2f}%",
    )
    ax_c.set_xlim(0, 25)
    ax_c.set_ylabel("Folds", labelpad=2.0)

    # Row 2: panels d and e (tightly aligned vertically, no grey explanatory text block)
    letter(fig, 1.0, 52.0, "d")
    P = K.load_known("prod_s40")
    H = K.load_known("h50")

    ax_d = axes_mm(fig, 14.0, 58.0, 54.0, 34.0)
    ecdf_specs = (
        (P[P["split"] == "val"], FC.NAVY, "-", "validation (production)"),
        (P[P["split"] == "test"], FC.NAVY, (0, (2.2, 1.5)), "test (production)"),
        (H, FC.GOLD, "-", "validation + test (H50 model)"),
    )
    for df_sub, col, ls, lab in ecdf_specs:
        x = np.sort(df_sub["d"].to_numpy())
        ax_d.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1.15, label=lab)
    apply_style(ax_d, "y")
    ax_d.set_xlim(0.0, 0.6)
    ax_d.set_ylim(0.0, 1.02)
    ax_d.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("Nearest-reference distance", labelpad=2.0)
    ax_d.set_ylabel("Cumulative share", labelpad=2.0)
    leg_d = ax_d.legend(
        frameon=False,
        fontsize=FS_TICK,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.01),
        handlelength=1.4,
        handletextpad=0.45,
        labelspacing=0.32,
        borderaxespad=0.2,
    )
    for txt in leg_d.get_texts():
        txt.set_color(FC.INK)

    # Panel e: clean Seed 40–42 table vertically centered with panel d (y = 58..92 mm)
    letter(fig, 76.0, 52.0, "e")
    head = ("Model", "Known", "Absent", "Cutoff", "Recall", "Precision")
    rows = [head]
    for s, lab in (("prod_s40", "Seed 40"), ("prod_s41", "Seed 41"), ("prod_s42", "Seed 42")):
        r = res["seeds"][s]
        rows.append(
            (
                lab,
                f"{r['lambda_known']:.3f}",
                f"{r['lambda_absent']:.3f}",
                f"{r['lambda']:.3f}",
                f"{100.0 * r['coverage']:.1f}%",
                f"{100.0 * r['precision']:.1f}%",
            )
        )

    # Left-align Model; right-align numerical columns
    col_x = (82.0, 111.0, 127.0, 143.0, 159.5, 177.0)
    col_ha = ("left", "right", "right", "right", "right", "right")
    y_top_rule = 61.0
    y_header = 65.0
    y_mid_rule = 68.5
    row_ys = (73.5, 80.5, 87.5)
    y_bot_rule = 91.5

    cv.plot([82.0, 177.0], [y_top_rule, y_top_rule], color=FC.INK, lw=0.75)
    for x, ha, cell in zip(col_x, col_ha, rows[0], strict=True):
        T(cv, x, y_header, cell, fontsize=FS_TICK, weight="bold", color=FC.INK, ha=ha)
    cv.plot([82.0, 177.0], [y_mid_rule, y_mid_rule], color=FC.GREY, lw=0.55)
    for y_row, row in zip(row_ys, rows[1:], strict=True):
        for x, ha, cell in zip(col_x, col_ha, row, strict=True):
            T(cv, x, y_row, cell, fontsize=FS_TICK, weight="normal", color=FC.INK, ha=ha)
    cv.plot([82.0, 177.0], [y_bot_rule, y_bot_rule], color=FC.INK, lw=0.75)

    save_and_audit(fig, "nc15_figS_conformal")


# ---------------------------------------------------------------------------
# 4. nc15_figS_prostt5_layer_loo (SFig. 12a)
# ---------------------------------------------------------------------------
N_S40 = 30_480
N_S20 = 11_057


def _load_h_micro_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    layers = np.asarray(
        [int(float(r["layer"])) if "layer" in r else i + 1 for i, r in enumerate(rows)],
        dtype=int,
    )
    h_micro = 100.0 * np.asarray([float(r["H_micro"]) for r in rows], dtype=float)
    return layers, h_micro


def _pooled_h_micro(s40: tuple[np.ndarray, np.ndarray], s20: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    l40, h40 = s40
    l20, h20 = s20
    n = min(len(l40), len(l20))
    assert np.array_equal(l40[:n], l20[:n])
    return l40[:n], (N_S40 * h40[:n] + N_S20 * h20[:n]) / (N_S40 + N_S20)


def _extract_series_from_legacy_pdf(pdf_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract exact vector polyline coordinates from the authoritative prostt5_layer_loo.pdf."""
    raw = pdf_path.read_bytes()
    m = re.search(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S)
    if not m:
        raise RuntimeError(f"Could not find PDF content stream in {pdf_path}")
    dec = zlib.decompress(m.group(1)).decode("latin1")

    # Axes patch rectangle (white plot area) defines the exact affine transform from pt -> data
    # xlim = (0.5, 80.5), ylim = (0.0, 100.0)
    rects = re.findall(
        r"([0-9.]+)\s+([0-9.]+)\s+m\s+([0-9.]+)\s+[0-9.]+\s+l\s+[0-9.]+\s+([0-9.]+)\s+l\s+[0-9.]+\s+[0-9.]+\s+l\s+h\s+f",
        dec,
    )
    if len(rects) < 2:
        raise RuntimeError("Could not parse axes bounding box from legacy PDF")
    x0, y0, x1, y1 = (float(v) for v in rects[1])

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    blocks = re.split(r"\n(?=[^\n]*RG\b)", dec)
    for blk in blocks:
        cm = re.search(r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+RG", blk)
        pts = re.findall(r"([0-9.]+)\s+([0-9.]+)\s+[ml]", blk)
        if not cm or len(pts) not in (24, 30, 36, 80):
            continue
        hex_c = "#%02x%02x%02x" % tuple(round(float(v) * 255) for v in cm.groups())
        xs = np.array([0.5 + (float(x) - x0) / (x1 - x0) * 80.0 for x, _ in pts])
        ys = np.array([(float(y) - y0) / (y1 - y0) * 100.0 for _, y in pts])
        expected = np.arange(1, len(pts) + 1, dtype=float)
        if np.max(np.abs(xs - expected)) < 1e-3:
            out[hex_c] = (expected.astype(int), ys)
    return out


def build_prostt5_layer_loo() -> None:
    init_style("natcomms")

    # Always load ProstT5 directly from its CSVs
    prost_layers, prost_h = _pooled_h_micro(
        _load_h_micro_csv(PROSTT5_LOO_DIR / "S40_layer_loo_metrics.csv"),
        _load_h_micro_csv(PROSTT5_LOO_DIR / "S20_layer_loo_metrics.csv"),
    )

    # Load ESMC series from CSVs if present, otherwise from the verified vector PDF (cross-checked via ProstT5)
    esmc_csv_map = {
        "ESMC-300M (30L)": (
            ESMC_LOO_DIR / "ESMC300M_S40_layer_loo_metrics.csv",
            ESMC_LOO_DIR / "ESMC300M_S20_layer_loo_metrics.csv",
            FC.SKY,
        ),
        "ESMC-600M (36L)": (
            ESMC_LOO_DIR / "ESMC600M_S40_layer_loo_metrics.csv",
            ESMC_LOO_DIR / "ESMC600M_S20_layer_loo_metrics.csv",
            FC.FOREST,
        ),
        "ESMC-6B (80L)": (
            ESMC_LOO_DIR / "6B" / "S40_metrics.csv",
            ESMC_LOO_DIR / "6B" / "S20_metrics.csv",
            FC.NAVY,
        ),
    }

    pdf_curves: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    series: list[tuple[str, str, np.ndarray, np.ndarray, float, int]] = [
        ("ProstT5 (24L)", FC.GOLD, prost_layers, prost_h, 2.1, 4),
    ]
    for name, (p40, p20, col) in esmc_csv_map.items():
        if p40.exists() and p20.exists():
            layers, h = _pooled_h_micro(_load_h_micro_csv(p40), _load_h_micro_csv(p20))
        else:
            if pdf_curves is None:
                pdf_curves = _extract_series_from_legacy_pdf(LEGACY_LOO_PDF)
                # Cross-check exact ProstT5 vector extraction against CSVs (< 1e-4 pct pt)
                assert FC.GOLD in pdf_curves
                diff = float(np.max(np.abs(pdf_curves[FC.GOLD][1] - prost_h)))
                assert diff < 1e-4, f"ProstT5 PDF vs CSV mismatch: {diff}"
            layers, h = pdf_curves[col]
        lw = 2.0 if "6B" in name else 1.8
        zo = 5 if "6B" in name else 3
        series.append((name, col, layers, h, lw, zo))

    # Match sibling panels c & d (FIGSIZE["panel_half_width_wide"] = 136 x 102 mm, 4:3 aspect)
    fig, _ = new_figure(102.0, width=136.0)
    ax = axes_mm(fig, 15.5, 4.0, 116.5, 84.5)

    for name, col, layers, h, lw, zo in series:
        ax.plot(layers, h, color=col, linewidth=lw, label=name, zorder=zo)

    # Clean Tufte spines & crisp FC.INK typography matching sibling panels c & d
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(FC.INK)
    ax.spines["bottom"].set_color(FC.INK)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", color=FC.GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    ax.set_xlim(0.5, 80.5)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(colors=FC.INK, labelsize=8.0, length=3.5, width=0.8, pad=2.5)
    ax.set_xlabel("Encoder layer", fontsize=9.0, color=FC.INK, labelpad=3.5)
    ax.set_ylabel("H-level LOO 1-NN accuracy (%)", fontsize=9.0, color=FC.INK, labelpad=3.5)

    leg = ax.legend(
        loc="lower right",
        fontsize=8.0,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
        labelspacing=0.45,
        borderaxespad=0.6,
    )
    for txt in leg.get_texts():
        txt.set_color(FC.INK)

    save_and_audit(fig, "nc15_figS_prostt5_layer_loo")


def main() -> None:
    build_gains()
    build_homology()
    build_conformal()
    build_prostt5_layer_loo()


if __name__ == "__main__":
    main()
