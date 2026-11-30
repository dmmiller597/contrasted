"""Small plot primitives for fixed-size figures."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import ScaledTranslation

from .colors import INK, TRACK, tint
from .profiles import MM
from .style import current


def embedding_axes(ax, basis: str = "UMAP", arrow_mm: float = 5.0, gap_mm: float = 0.8) -> None:
    """Replace an embedding's frame and ticks with two short arrows in its lower-left corner.

    The arrows keep the same printed length whatever the axes size and are labelled
    ``<basis>1`` (below, along the horizontal arrow) and ``<basis>2`` (left, along the
    vertical one). The labels sit outside the axes, so leave about 4 mm below and to the
    left. When one embedding repeats across panels, draw the indicator once.
    """
    p = current()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    length = arrow_mm * MM  # inches
    for dx, dy in ((length, 0), (0, length)):
        tip = ax.transAxes + ScaledTranslation(dx, dy, ax.figure.dpi_scale_trans)
        ax.annotate("", xy=(0, 0), xycoords=tip, xytext=(0, 0), textcoords="axes fraction", annotation_clip=False, zorder=5,
                    arrowprops={"arrowstyle": "-|>", "color": INK, "lw": p.lw, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5 * p.scale})
    pt = 72 * MM  # points per mm
    label = {"xy": (0, 0), "xycoords": "axes fraction", "textcoords": "offset points", "fontsize": p.fs_tick, "color": INK,
             "annotation_clip": False}
    ax.annotate(f"{basis}1", xytext=(0, -gap_mm * pt), ha="left", va="top", **label)
    ax.annotate(f"{basis}2", xytext=(-gap_mm * pt, 0), ha="right", va="bottom", rotation=90, **label)


def dumbbell(ax, y, left, right, colours, size=None):
    """Draw a paired comparison on a single row; marker area ``size`` in pt² (profile-scaled default)."""
    k = current().scale
    size = 22 * k**2 if size is None else size
    ax.plot([left, right], [y, y], color=TRACK, lw=2.6 * k, solid_capstyle="round", zorder=1)
    ax.scatter([left, right], [y, y], s=size, c=colours, edgecolors="white", linewidths=0.5 * k, zorder=3)


def interval_dot(ax, position, estimate, lo, hi, colour, marker="o", *, horizontal=False):
    """Draw one point estimate with a supplied interval."""
    k = current().scale
    if horizontal:
        ax.hlines(position, lo, hi, color=colour, lw=0.9 * k)
        x, y = estimate, position
    else:
        ax.vlines(position, lo, hi, color=colour, lw=0.9 * k)
        x, y = position, estimate
    ax.scatter(x, y, s=20 * k**2, marker=marker, color=colour, edgecolors="white", linewidths=0.45 * k, zorder=3)


def density_1d(grid, sample, bandwidth):
    """Evaluate a Gaussian KDE with bandwidth in data units."""
    z = (np.asarray(grid)[:, None] - np.asarray(sample)[None, :]) / bandwidth
    return np.exp(-0.5 * z**2).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))


def density_contours(ax, x, y, bounds, bandwidth, colour, *, fill=False):
    """Draw contours enclosing 50% and 85% of the in-view density on a shared grid."""
    (xmin, xmax), (ymin, ymax) = bounds
    xs = np.linspace(xmin, xmax, 80)
    ys = np.linspace(ymin, ymax, 80)
    kx = np.exp(-0.5 * ((xs[:, None] - np.asarray(x)[None, :]) / bandwidth[0])**2)
    ky = np.exp(-0.5 * ((ys[:, None] - np.asarray(y)[None, :]) / bandwidth[1])**2)
    density = ky @ kx.T
    ranked = np.sort(density.ravel())[::-1]
    mass = np.cumsum(ranked) / ranked.sum()
    levels = [ranked[np.searchsorted(mass, fraction)] for fraction in (0.85, 0.50)]
    if fill:
        ax.contourf(xs, ys, density, levels=[*levels, ranked[0] + 1],
                    colors=[tint(colour, 0.84), tint(colour, 0.62)])
    k = current().scale
    ax.contour(xs, ys, density, levels=levels, colors=[colour], linewidths=[0.65 * k, 0.95 * k],
               linestyles=["dashed", "solid"])


def alignment_lanes(ax, rows, colours):
    """Draw aligned residue lanes, with darker columns shared by every sequence."""
    matrix = np.asarray([list(row) for row in rows])
    if matrix.ndim != 2 or len(matrix) != len(colours):
        raise ValueError("alignment needs equal-length rows and one colour per row")
    consensus = np.all(matrix == matrix[0], axis=0) & (matrix[0] != "-")
    for i, (row, colour) in enumerate(zip(matrix, colours)):
        xs = np.flatnonzero(row != "-")
        ax.bar(xs, np.full(len(xs), 0.65), width=1.01, bottom=i + 0.15,
               color=[colour if consensus[x] else tint(colour, 0.65) for x in xs], linewidth=0)
    ax.set(xlim=(-0.5, matrix.shape[1] - 0.5), ylim=(matrix.shape[0], 0))
    ax.axis("off")


def ribbon(ax, x0, x1, y0, y1, height, colour, alpha=0.6, *, vertical=False):
    """Connect equal-height source and target spans on a millimetre canvas."""
    dx = (x1 - x0) * 0.45
    vertices = [(x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1), (x1, y1 + height),
                (x1 - dx, y1 + height), (x0 + dx, y0 + height), (x0, y0 + height), (x0, y0)]
    if vertical:
        vertices = [(y, x) for x, y in vertices]
    codes = [Path.MOVETO, *([Path.CURVE4] * 3), Path.LINETO, *([Path.CURVE4] * 3), Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(vertices, codes), facecolor=colour, lw=0, alpha=alpha, zorder=1))
