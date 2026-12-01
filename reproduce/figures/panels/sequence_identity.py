"""Sequence identity for the ContrasTED manuscript figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

from reproduce.figures.panels import figure_style as S

ID_MAX, TM_MIN, TM_MAX = 60.0, 0.3, 1.0
BAND = "#E9EBF4"  # midnight-zone band, a tint of the ContrasTED navy
CTD_CLASSES = ("co_tonly", "chft_tonly")


def _prepare(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep = ["aa_id_shorter", "min_tm"]
    ctd = pairs[pairs["class"].isin(CTD_CLASSES)].dropna(subset=keep)
    ref = pairs[pairs["class"] == "agreed"].dropna(subset=keep)
    return ctd, ref


def _hdr_levels(z: np.ndarray, masses: tuple[float, ...]) -> list[float]:
    """Density thresholds whose superlevel sets hold the given probability masses (ascending thresholds)."""
    flat = np.sort(z.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return sorted(float(flat[np.searchsorted(cum, q)]) for q in masses)


def _kde2(df: pd.DataFrame, grid: tuple[np.ndarray, np.ndarray], n: int = 8000, bw: float = 0.22) -> np.ndarray:
    sub = df.sample(min(len(df), n), random_state=1)
    k = gaussian_kde(np.vstack([100 * sub["aa_id_shorter"], sub["min_tm"]]), bw_method=bw)
    xx, yy = grid
    return k(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)


def summary(pairs: pd.DataFrame) -> dict:
    ctd, ref = _prepare(pairs)
    return {
        "n_ctd": len(ctd), "n_ref": len(ref),
        "lt20_ctd": float((ctd["aa_id_shorter"] < 0.2).mean()), "lt20_ref": float((ref["aa_id_shorter"] < 0.2).mean()),
        "tm_med_ctd": float(ctd["min_tm"].median()), "tm_med_ref": float(ref["min_tm"].median()),
        "tm_ge05_ctd": float((ctd["min_tm"] >= 0.5).mean()),
    }


def plot_midnight_panel(fig, x0: float, top: float, pairs: pd.DataFrame, examples: pd.DataFrame | None) -> dict:
    """Draw panel d with its marginals and key; (x0, top) is the top-left of the whole block in mm."""
    ctd, ref = _prepare(pairs)
    st = summary(pairs)
    mh, mw = 6.5, 7.0  # marginal height / width
    w, h = 50.0, 27.0
    ax = S.axes_mm(fig, x0 + 11.0, top + mh + 1.2, w, h)
    ax_t = S.axes_mm(fig, x0 + 11.0, top, w, mh)
    ax_r = S.axes_mm(fig, x0 + 11.0 + w + 1.2, top + mh + 1.2, mw, h)

    # midnight-zone band
    ax.add_patch(Rectangle((0, TM_MIN), 20, TM_MAX - TM_MIN, facecolor=BAND, edgecolor="none", zorder=0))
    ax.axvline(20, color=S.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(10, TM_MAX - 0.02, "midnight\nzone", ha="center", va="top", fontsize=S.FS_TICK, color=S.NAVY_LIGHT,
            linespacing=0.95)

    # ContrasTED calls: filled highest-density regions
    # Define contour masses on the full physical support, then crop the display.
    xx, yy = np.meshgrid(np.linspace(0, 100, 220), np.linspace(0, 1, 220))
    z = _kde2(ctd, (xx, yy))
    lv = _hdr_levels(z, (0.95, 0.80, 0.50))
    top_z = float(z.max()) * 1.01
    ax.contourf(xx, yy, z, levels=[*lv, top_z], colors=[to_rgba(S.NAVY, a) for a in (0.16, 0.34, 0.62)], zorder=2)
    ax.contour(xx, yy, z, levels=lv[:1], colors=S.NAVY, linewidths=0.5, zorder=2)

    # agreed calls: one outline
    zr = _kde2(ref, (xx, yy))
    ax.contour(xx, yy, zr, levels=_hdr_levels(zr, (0.8,)), colors=S.INK, linewidths=0.9, zorder=3)

    # examples (swappable table)
    if examples is not None and len(examples):
        for i, r in enumerate(examples.itertuples(index=False)):
            ax.plot(100 * r.aa_sw_shorter, min(r.qtm, r.ttm), "o", mfc="white", mec=S.INK, mew=1.0, ms=5.2, zorder=5)
            ax.annotate(("i", "ii", "iii")[i], (100 * r.aa_sw_shorter, min(r.qtm, r.ttm)),
                        xytext=((5, 6), (-10, -8), (7, -5))[i], textcoords="offset points", fontsize=S.FS_TICK,
                        color=S.INK, zorder=6, fontweight="bold")

    S.apply_style(ax, None)
    ax.set_xlim(0, ID_MAX)
    ax.set_ylim(TM_MIN, TM_MAX)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Sequence identity (%)", labelpad=2)
    ax.set_ylabel("TM-score", labelpad=2)

    # marginals
    xs = np.linspace(0, ID_MAX, 240)
    ys = np.linspace(TM_MIN, TM_MAX, 240)
    for data, col, fill in ((ref, S.INK, False), (ctd, S.NAVY, True)):
        kx = gaussian_kde(100 * data["aa_id_shorter"].clip(upper=ID_MAX), bw_method=0.18)(xs)
        ky = gaussian_kde(data["min_tm"], bw_method=0.18)(ys)
        kx, ky = kx / kx.max(), ky / ky.max()
        if fill:
            ax_t.fill_between(xs, kx, color=to_rgba(col, 0.35), lw=0)
            ax_r.fill_betweenx(ys, ky, color=to_rgba(col, 0.35), lw=0)
        ax_t.plot(xs, kx, color=col, lw=0.8)
        ax_r.plot(ky, ys, color=col, lw=0.8)
    ax_t.axvline(20, color=S.MUTED, lw=0.6, ls=(0, (2, 2)))
    ax_t.set_xlim(0, ID_MAX)
    ax_r.set_ylim(TM_MIN, TM_MAX)
    for a in (ax_t, ax_r):
        a.axis("off")

    # key with the numbers (right of the block)
    kx0 = x0 + 11.0 + w + 1.2 + mw + 3.0
    ky0 = top + mh + 2.0
    sw = 4.0
    rows = (
        ("ctd", f"ContrasTED (n = {st['n_ctd']:,})",
         f"{100 * st['lt20_ctd']:.0f}% below 20% identity", f"median TM {st['tm_med_ctd']:.2f}"),
        ("ref", f"Agreed (n = {st['n_ref']:,})",
         f"{100 * st['lt20_ref']:.0f}% below 20% identity", f"median TM {st['tm_med_ref']:.2f}"),
    )
    keys = {}
    for i, (kind, head, line1, line2) in enumerate(rows):
        yy_ = ky0 + i * 13.0
        keys[kind] = (kx0, yy_)
        S.fig_text(fig, kx0 + sw + 1.5, yy_ - 0.2, head, fontsize=S.FS_TICK)
        S.fig_text(fig, kx0 + sw + 1.5, yy_ + 3.3, line1, fontsize=S.FS_TICK, color=S.MUTED)
        S.fig_text(fig, kx0 + sw + 1.5, yy_ + 6.4, line2, fontsize=S.FS_TICK, color=S.MUTED)
    return {"ax": ax, "keys": keys, "stats": st, "key_x": kx0}


def add_key_marks(fig, info: dict, example_panel: str = "e") -> None:
    """Swatches of the key, drawn on a full-figure overlay axes (mm coordinates are converted from the key anchors)."""
    from reproduce.figures.panels.figure_style import MM
    fw, fh = (v / MM for v in fig.get_size_inches())
    ov = fig.add_axes((0, 0, 1, 1), facecolor="none")
    ov.set_xlim(0, fw)
    ov.set_ylim(fh, 0)
    ov.axis("off")
    (kx, ky) = info["keys"]["ctd"]
    ov.add_patch(Rectangle((kx, ky + 0.4), 4.0, 2.6, facecolor=to_rgba(S.NAVY, 0.55), edgecolor=S.NAVY, lw=0.4))
    (kx, ky) = info["keys"]["ref"]
    ov.add_line(Line2D([kx, kx + 4.0], [ky + 1.7, ky + 1.7], color=S.INK, lw=0.9))
    ey = info["keys"]["ref"][1] + 13.0
    ov.plot([kx + 2.0], [ey + 1.7], "o", mfc="white", mec=S.INK, mew=1.0, ms=5.2)
    S.fig_text(fig, kx + 5.5, ey, f"Examples ({example_panel})", fontsize=S.FS_TICK)
