"""Render-time audit, source tables and saving.

``audit(fig)`` measures every visible text artist and reports type below the profile
floor, grey or low-contrast text, overlapping text, text outside the canvas, and a
canvas larger than the profile allows. ``save`` writes PDF and PNG at the exact canvas
size and the plotted values as a source TSV, then raises if the audit found anything.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from .profiles import MM
from .style import current


class AuditError(RuntimeError):
    """``save`` found audit issues; the exports were still written so you can inspect them."""


def _luminance(rgb) -> float:
    """WCAG relative luminance of an RGB triple in 0–1."""
    r, g, b = ((c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_colour_issue(colour, alpha: float | None = None) -> str | None:
    """Name the problem with a text colour on a white page: grey, low contrast, or None.

    Readable text is ink. Greys belong to spines, grids, reference lines and secondary
    marks. White text is allowed because it only appears on a dark fill.
    """
    r, g, b, a = to_rgba(colour)
    a = a if alpha is None else alpha * a
    r, g, b = (a * c + (1 - a) for c in (r, g, b))  # composite over white
    lum = _luminance((r, g, b))
    if lum > 0.95:
        return None
    if max(r, g, b) - min(r, g, b) < 0.06:
        return "grey text" if lum > 0.03 else None
    contrast = 1.05 / (lum + 0.05)
    return f"low-contrast text ({contrast:.1f}:1)" if contrast < 3.0 else None


def audit(fig, min_pt: float | None = None, pad_px: float = 0.5) -> list[str]:
    p = current()
    min_pt = p.floor if min_pt is None else min_pt
    issues: list[str] = []
    w_mm, h_mm = (s / MM for s in fig.get_size_inches())
    if w_mm > p.max_width + 0.5:
        issues.append(f"canvas width {w_mm:.1f} mm > {p.name} maximum {p.max_width:g} mm")
    if p.max_height and h_mm > p.max_height + 0.5:
        issues.append(f"canvas height {h_mm:.1f} mm > {p.name} maximum {p.max_height:g} mm")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.canvas.get_width_height()
    texts = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        try:
            bb = t.get_window_extent(renderer)
        except RuntimeError:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        texts.append((t, bb))
    for t, bb in texts:
        if t.get_fontsize() < min_pt - 1e-6:
            issues.append(f"font {t.get_fontsize():.1f} pt < {min_pt}: '{t.get_text()[:40]}'")
        problem = text_colour_issue(t.get_color(), t.get_alpha())
        if problem:
            issues.append(f"{problem}, use ink: '{t.get_text()[:40]}'")
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
            issues.append(f"outside canvas: '{t.get_text()[:40]}'")
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1 :]:
            if ba.x0 < bb.x1 - pad_px and bb.x0 < ba.x1 - pad_px and ba.y0 < bb.y1 - pad_px and bb.y0 < ba.y1 - pad_px:
                issues.append(f"overlap: '{a.get_text()[:30]}' / '{b.get_text()[:30]}'")
    return issues


def save(fig, path: str | Path, source: list[dict] | None = None, formats=(".pdf", ".png"), dpi: int = 450,
         check: bool = True, strict: bool = True) -> list[str]:
    """Audit, write path.{pdf,png} (and path_source.tsv if source rows are given), close the figure.

    The files are always written, so a failing figure can still be opened and inspected.
    With ``strict`` (the default) any audit issue then raises ``AuditError``. Pass
    ``formats=(".pdf", ".png", ".svg")`` for an SVG as well.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    issues = audit(fig) if check else []
    for ext in formats:
        fig.savefig(path.with_suffix(ext), dpi=dpi, bbox_inches=None)
    plt.close(fig)
    if source:
        keys: list[str] = []
        for row in source:
            keys += [k for k in row if k not in keys]
        with open(path.parent / f"{path.name}_source.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
            w.writeheader()
            w.writerows(source)
    print(f"Wrote {path}.{{{','.join(e[1:] for e in formats)}}}; audit issues: {len(issues)}")
    for issue in issues:
        print("  AUDIT", issue)
    if strict and issues:
        raise AuditError(f"{len(issues)} audit issue(s) in {path.name}; fix them and look at {path.with_suffix('.png').name}:\n  "
                         + "\n  ".join(issues))
    return issues


class Source(list):
    """Collect plotted values: src = Source(); src(panel="a", group=..., value=...)."""

    def __call__(self, **kw):
        self.append(kw)


def read_tsv(path: str | Path, *, panel: str | None = None, source: list | None = None):
    """Read a tab-separated table as a pandas DataFrame.

    With ``source``, every row is also appended to it (tagged ``panel=`` when given), for
    a table that a panel plots as-is. When a script filters, aggregates or splits a table
    across panels, leave ``source`` out and record the plotted values with ``src(...)``.
    """
    import pandas as pd

    table = pd.read_csv(path, sep="\t")
    if source is not None:
        tag = {} if panel is None else {"panel": panel}
        source.extend({**tag, **row} for row in table.to_dict("records"))
    return table
