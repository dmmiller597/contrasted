"""Millimetre layout from the figure's top-left corner.

    fig, cv = new_figure(144)              # full-width canvas, 144 mm tall
    ax = axes_mm(fig, 34, 8, 42, 27)       # x, top, width, height in mm
    letter(fig, 0.5, 1.0, "a")
    T(cv, 104, 12, "Annotation", weight="bold")   # text on the mm canvas

``cv`` is a transparent full-figure axes in mm (y grows downwards) for schematics,
keys, labels, leaders and backdrops.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .colors import GREY, INK, MUTED
from .profiles import MM
from .style import current


def new_figure(height: float, width: float | None = None):
    """Figure of exact size in mm plus an mm canvas axes; returns (fig, cv). ``audit`` checks the size."""
    w = width or current().width
    fig = plt.figure(figsize=(w * MM, height * MM))
    return fig, canvas(fig)


def canvas(fig):
    """Add a transparent full-figure axes in mm (y grows downwards); returns it."""
    fw, fh = (s / MM for s in fig.get_size_inches())
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, fw)
    ax.set_ylim(fh, 0)
    ax.axis("off")
    ax.set_zorder(0)
    return ax


def axes_mm(fig, x: float, top: float, w: float, h: float):
    """Axes at x, top (mm from the top-left corner) with size w x h mm."""
    fw, fh = (s / MM for s in fig.get_size_inches())
    return fig.add_axes((x / fw, 1 - (top + h) / fh, w / fw, h / fh))


def fig_text(fig, x: float, top: float, s: str, **kw):
    """Text on the figure at label size, in ink, aligned top-left."""
    fw, fh = (v / MM for v in fig.get_size_inches())
    kw.setdefault("fontsize", current().fs)
    kw.setdefault("color", INK)
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    return fig.text(x / fw, 1 - top / fh, s, **kw)


def letter(fig, x: float, top: float, s: str):
    """Bold lowercase panel letter."""
    return fig_text(fig, x, top, s, fontsize=current().fs_letter, fontweight="bold")


def T(ax, x, y, s, **kw):
    """Text on the mm canvas; tick-size, ink, left/centre aligned by default."""
    kw.setdefault("fontsize", current().fs_tick)
    kw.setdefault("color", INK)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


def box(ax, x, y, w, h, face="white", edge=GREY, lw=None, r=1.2, z=2):
    """Rounded box on the mm canvas, for schematic stages and nodes (not as a backdrop behind panels)."""
    lw = current().lw if lw is None else lw
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, face, edge="white", lw=None, z=2):
    """Plain filled rectangle on the mm canvas."""
    lw = 0.4 * current().scale if lw is None else lw
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=None, z=3):
    """Arrow between two points on the mm canvas."""
    k = current().scale
    lw = 0.8 * k if lw is None else lw
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6 * k, linewidth=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))


def load_render(stem, margin: int = 6):
    """Load a figs.render output (stem.png + stem_px.json), crop to the non-transparent
    pixels and shift the anchors; returns (img, anchors_px) with anchors relative to the crop."""
    import json
    from pathlib import Path

    stem = Path(stem)
    img = plt.imread(stem.with_suffix(".png"))
    meta = json.loads(stem.with_name(stem.name + "_px.json").read_text())
    alpha = img[..., 3] if img.shape[-1] == 4 else (img[..., :3].min(axis=-1) < 0.99)
    ys, xs = (alpha > 0.02).nonzero()
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, img.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, img.shape[1])
    anchors = {k: (x - x0, y - y0) for k, (x, y) in meta["px"].items()}
    return img[y0:y1, x0:x1], anchors


def anchor_mm(anchor_px, img, x: float, top: float, w: float):
    """Map a pixel anchor in an image placed at (x, top) with width w mm to canvas mm."""
    s = w / img.shape[1]
    return x + anchor_px[0] * s, top + anchor_px[1] * s


def image_mm(fig, img, x: float, top: float, w: float):
    """Place an image at width w mm keeping its aspect; returns (ax, h_mm)."""
    h = w * img.shape[0] / img.shape[1]
    ax = axes_mm(fig, x, top, w, h)
    ax.imshow(img)
    ax.axis("off")
    return ax, h
