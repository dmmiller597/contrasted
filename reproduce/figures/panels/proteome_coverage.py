"""Proteome coverage for the ContrasTED manuscript figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from reproduce.figures.panels import figure_style as S

MIN_GLOB_GAIN = 40_000
X_ZERO = 0.4  # x position of superfamilies absent from TED v1.1
KEY_CODES = (  # numbered superfamilies, in key order (largest gain first)
    "3.40.50.300", "1.10.3470.10", "1.10.357.10", "3.80.10.10", "3.40.50.1820", "2.160.20.10", "3.30.2320.20",
    "1.20.144.10",
)


def load(path, total: int) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    assert int(d["n_gain_glob"].sum()) == total, d["n_gain_glob"].sum()
    d = d[~d["sf"].str.startswith("1.20.5.")]
    d = d[d["n_gain_glob"] > 0].copy()
    fold = (d["n_ted_h"] + d["n_gain_glob"]) / d["n_ted_h"].replace(0, np.nan)
    ok = d["n_ted_h"] > 0
    assert np.allclose(fold[ok], d.loc[ok, "fold_change_glob"]), "fold_change_glob mismatch"
    return d.reset_index(drop=True)


def plot_expansion(ax, d: pd.DataFrame, offsets: dict[str, tuple[float, float]]) -> list[dict]:
    """Scatter of gains against TED v1.1 membership; returns source rows."""
    x = d["n_ted_h"].astype(float).where(d["n_ted_h"] > 0, X_ZERO)
    y = d["n_gain_glob"].astype(float)
    big = d["n_gain_glob"] >= MIN_GLOB_GAIN
    doubles = (d["n_ted_h"] > 0) & (d["fold_change_glob"] >= 2.0)
    new = d["n_ted_h"] == 0
    rest = ~(big | doubles | new)

    xs = np.logspace(-0.4, 7.4, 4)
    ax.plot(xs, xs, color=S.GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)  # gains = TED v1.1 membership: doubles
    ax.plot(xs, 0.1 * xs, color=S.GREY_LIGHT, lw=0.8, ls=(0, (1, 2)), zorder=1)  # a tenth
    ax.scatter(x[rest], y[rest], s=3.2, color=to_rgba(S.NAVY_LIGHT, 0.32), lw=0, zorder=2)
    ax.scatter(x[doubles & ~big], y[doubles & ~big], s=6.0, color=to_rgba(S.NAVY, 0.55), lw=0, zorder=3)
    ax.scatter(x[new], y[new], s=6.0, color=to_rgba(S.NAVY, 0.55), lw=0, zorder=3)
    ax.scatter(x[big], y[big], s=17, color=S.NAVY, edgecolor="white", linewidth=0.4, zorder=4)

    rows = []
    for i, code in enumerate(KEY_CODES, start=1):
        r = d[d["sf"] == code].iloc[0]
        px, py = (r["n_ted_h"], r["n_gain_glob"])
        dx, dy = offsets.get(code, (1.0, 1.0))
        ax.text(px * dx, py * dy, str(i), ha="center", va="center", fontsize=S.FS_TICK, color=S.INK,
                fontweight="bold", zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
        rows.append({"panel": "f", "item": code, "n_ted_h": int(r["n_ted_h"]), "n_gain_glob": int(r["n_gain_glob"]),
                     "fold_change_glob": round(float(r["fold_change_glob"]), 4), "key": i})

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.22, 3e7)
    ax.set_ylim(0.7, 1.2e6)
    ax.set_xticks([X_ZERO, 1e1, 1e3, 1e5, 1e7])
    ax.set_xticklabels(["0", "10", r"$10^3$", r"$10^5$", r"$10^7$"])
    ax.set_yticks([1, 1e2, 1e4, 1e6])
    ax.set_yticklabels(["1", r"$10^2$", r"$10^4$", r"$10^6$"])
    ax.minorticks_off()
    S.apply_style(ax, None)
    ax.axvline(0.7, color=S.GRID, lw=0.6, zorder=0)
    ax.set_xlabel("Superfamily domains in TED v1.1", labelpad=2)
    ax.set_ylabel("Globular-like gains", labelpad=2)
    return rows


def line_labels(ax, fig_h_mm: float, fig_w_mm: float) -> None:
    """Direct labels on the two reference lines, rotated to the lines' on-screen slope."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    bb = ax.get_position()
    slope = ((bb.height * fig_h_mm) / np.log10(y1 / y0)) / ((bb.width * fig_w_mm) / np.log10(x1 / x0))
    ang = float(np.degrees(np.arctan(slope)))
    ax.text(3.6e5, 3.2e5, "doubles", rotation=ang, rotation_mode="anchor", ha="right", va="bottom",
            fontsize=S.FS_TICK, color=S.GREY)
    ax.text(2.4e6, 2.9e5, "+10%", rotation=ang, rotation_mode="anchor", ha="right", va="bottom",
            fontsize=S.FS_TICK, color=S.GREY_LIGHT if False else S.GREY)


def key_table(fig, x: float, top: float, d: pd.DataFrame, short: dict[str, str]) -> None:
    """Numbered key: name, gains (thousands) and fold change over TED v1.1."""
    pitch = 3.8
    S.fig_text(fig, x + 3.2, top - 4.0, "Superfamily", fontsize=S.FS_TICK, color=S.MUTED)
    S.fig_text(fig, x + 55.0, top - 4.0, "Added", fontsize=S.FS_TICK, color=S.MUTED, ha="right")
    S.fig_text(fig, x + 67.0, top - 4.0, "Fold", fontsize=S.FS_TICK, color=S.MUTED, ha="right")
    for i, code in enumerate(KEY_CODES):
        r = d[d["sf"] == code].iloc[0]
        yy = top + i * pitch
        S.fig_text(fig, x, yy, f"{i + 1}", fontsize=S.FS_TICK, fontweight="bold")
        S.fig_text(fig, x + 3.2, yy, short[code], fontsize=S.FS_TICK)
        big = round(r["fold_change_glob"], 1) >= 2.0
        S.fig_text(fig, x + 55.0, yy, f"+{r['n_gain_glob'] / 1e3:.0f}k", fontsize=S.FS_TICK, ha="right")
        fold_text = f"×{r['fold_change_glob']:.1f}" if r['fold_change_glob'] >= 2 else f"×{r['fold_change_glob']:.2f}"
        S.fig_text(fig, x + 67.0, yy, fold_text, fontsize=S.FS_TICK, ha="right",
                   color=S.NAVY if big else S.MUTED, fontweight="bold" if big else "normal")


def radial_expansion(fig, x: float, top: float, size: float, d: pd.DataFrame) -> list[dict]:
    """TED Fig. 2a-inspired class-grouped radial counts; linear bar length = added domains.

    Show the 100 largest gains in each CATH class. Class colours identify the
    inner sectors; navy consistently denotes ContrasTED additions. The full
    population is retained in source data, with a `shown_radial` flag.
    """
    from reproduce.figures.panels.figure_style import MM
    fw, fh = (v / MM for v in fig.get_size_inches())
    ax = fig.add_axes((x / fw, 1 - (top + size) / fh, size / fw, size / fh), projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    inner, scale = 12.0, 23.0 / 200_000
    class_colours = {"1": S.NAVY, "2": "#009E73", "3": "#CC79A7"}
    class_names = {"1": "Mainly α", "2": "Mainly β", "3": "α/β"}
    positions, shown = {}, set()
    for k, cls in enumerate(("1", "2", "3")):
        sub = d[d.sf.str.startswith(cls + ".")].nlargest(100, "n_gain_glob").sort_values("sf")
        start, end = np.radians(k * 120 + 5), np.radians((k + 1) * 120 - 5)
        theta = np.linspace(start, end, len(sub), endpoint=False) + (end - start) / (2 * len(sub))
        width = (end - start) / len(sub) * .82
        ax.bar(theta, sub.n_gain_glob.to_numpy() * scale, bottom=inner, width=width,
               color=S.NAVY, edgecolor="none", zorder=3)
        ax.bar((start + end) / 2, 2.5, bottom=inner - 4, width=end - start,
               color=class_colours[cls], edgecolor="white", linewidth=.5, zorder=4)
        # Class names are outside the ring to keep the centre uncluttered.
        angle = (start + end) / 2
        ax.text(angle, 39.2, class_names[cls], ha="center", va="center", fontsize=S.FS_TICK,
                color=class_colours[cls], fontweight="bold")
        positions.update({sf: (th, inner + val * scale) for sf, th, val in
                          zip(sub.sf, theta, sub.n_gain_glob, strict=True)})
        shown.update(sub.sf)
    circle = np.linspace(0, 2 * np.pi, 500)
    for value in ((50_000, 200_000) if size < 40 else (50_000, 100_000, 200_000)):
        radius = inner + value * scale
        ax.plot(circle, np.repeat(radius, len(circle)), color=S.GRID, lw=.45, zorder=0)
        ax.text(np.radians(0), radius, f"{value // 1000}k", color=S.MUTED,
                fontsize=S.FS_TICK, ha="center", va="center", backgroundcolor="white", zorder=6)
    for i, sf in enumerate(KEY_CODES, start=1):
        th, radius = positions[sf]
        label_r = max(radius + 2, 20 + (i % 3) * 3)
        ax.plot([th, th], [radius, label_r - 1.0], color=S.MUTED, lw=.45, zorder=4)
        ax.text(th, label_r, str(i), ha="center", va="center", fontsize=S.FS_TICK,
                fontweight="bold", zorder=7, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    if size >= 40:
        ax.text(0, 0, "Added\ndomains", ha="center", va="center", fontsize=S.FS, color=S.NAVY,
                fontweight="bold", linespacing=1.2)
    ax.set_ylim(0, 42)
    ax.set_axis_off()
    if size >= 40:
        S.fig_text(fig, x + size / 2, top + size - 1.0, "100 per class · radial length = domains added",
                   fontsize=S.FS_TICK, ha="center", color=S.MUTED)
    rows = []
    for r in d.itertuples(index=False):
        rows.append({"panel": "f", "item": r.sf, "n_ted_h": int(r.n_ted_h), "n_gain_glob": int(r.n_gain_glob),
                     "fold_change_glob": r.fold_change_glob, "shown_radial": r.sf in shown,
                     "key": KEY_CODES.index(r.sf) + 1 if r.sf in KEY_CODES else None})
    return rows


def completion_bars(fig, x: float, top: float, w: float, ov: dict) -> list[dict]:
    """Two stacked bars (before / after) for the multidomain completion; text only, no axes."""
    from reproduce.figures.panels.figure_style import MM
    prot0, prot1 = ov["multidomain_fully_h_ted_v11"], ov["multidomain_fully_h_plus_contrasted_glob"]
    pair0, pair1 = ov["sf_pairs_all_ted_v11"], ov["sf_pairs_all_plus_contrasted_glob"]
    assert int(ov["multidomain_completed_by_contrasted_glob"]) == int(prot1 - prot0)
    assert int(ov["sf_pairs_all_gained_glob"]) == int(pair1 - pair0)
    fw, fh = (v / MM for v in fig.get_size_inches())
    axo = fig.add_axes((0, 0, 1, 1), facecolor="none")
    axo.set_xlim(0, fw)
    axo.set_ylim(fh, 0)
    axo.axis("off")
    specs = (
        ("Multidomain proteins fully assigned", prot0, prot1, f"{prot0 / 1e6:.1f} M",
         f"+{(prot1 - prot0) / 1e6:.2f} M"),
        ("Co-occurring superfamily pairs", pair0, pair1, f"{pair0 / 1e3:.0f} k", f"+{int(pair1 - pair0):,}"),
    )
    rows = []
    bh = 4.6
    for j, (txt, col) in enumerate((("TED v1.1", S.GREY_DARK), ("+ globular-like gains", S.NAVY))):
        xx = x + (0.0 if j == 0 else 17.0)
        axo.add_patch(Rectangle((xx, top - 0.2), 2.6, 2.6, facecolor=col, edgecolor="none"))
        S.fig_text(fig, xx + 3.6, top - 0.6, txt, fontsize=S.FS_TICK, color=S.INK)
    top = top + 5.0
    for i, (label, a, b, ta, tb) in enumerate(specs):
        y = top + i * 13.0
        S.fig_text(fig, x, y, label, fontsize=S.FS_TICK)
        wa = w * 0.80 * a / b
        wb = w * 0.80
        axo.add_patch(Rectangle((x, y + 4.4), wa, bh, facecolor=S.GREY_DARK, edgecolor="none"))
        axo.add_patch(Rectangle((x + wa, y + 4.4), wb - wa, bh, facecolor=S.NAVY, edgecolor="none"))
        S.fig_text(fig, x + wa / 2, y + 4.4 + bh / 2, ta, fontsize=S.FS_TICK, color="white", fontweight="bold",
                   ha="center", va="center")
        S.fig_text(fig, x + wb + 1.2, y + 4.4 + bh / 2, tb, fontsize=S.FS_TICK, color=S.NAVY, fontweight="bold",
                   ha="left", va="center")
        rows += [{"panel": "f", "item": f"{label}, TED v1.1", "value": int(a)},
                 {"panel": "f", "item": f"{label}, + globular-like gains", "value": int(b - a)}]
    return rows
