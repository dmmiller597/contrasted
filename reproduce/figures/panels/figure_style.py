"""Figure style for the ContrasTED manuscript figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reproduce.plotting.benchmark_style import C, COLORS, setup  # noqa: E402

MS_FIGS = ROOT / "outputs/figures"
OUT = ROOT / "outputs/analysis/sequence_structure"

MM = 1 / 25.4
WIDTH = 180.0
FS = 8.0
FS_TICK = 7.5
FS_LETTER = 9.0
LW = 0.6
LW_THIN = 0.45

NAVY = C["contrasted"]
NAVY_LIGHT = "#8f93c0"
SKY = C["foldseek"]
SKY_EDGE = "#4f6f86"
GOLD = COLORS[2]
RED = COLORS[0]
RED_LIGHT = "#e8a48c"
MINT = COLORS[5]
INK = "#222222"
MUTED = "#6E6E6E"
GRID = "#E6E6E6"
GREY = "#8A8F96"
GREY_DARK = "#5c6066"
GREY_LIGHT = "#C9CCD1"

MINUS = "−"
EN = "–"


def init() -> None:
    """Apply the base style plus the nc2 overrides; call once per script."""
    setup()
    plt.rcParams.update(
        {
            "font.size": FS,
            "axes.labelsize": FS,
            "axes.titlesize": FS,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_TICK,
            "legend.frameon": False,
            "axes.linewidth": LW,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )


def new_figure(height_mm: float, width_mm: float = WIDTH) -> plt.Figure:
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def apply_style(ax: plt.Axes, grid: str | None = "y") -> None:
    """Open axes, thin muted spines, light grid behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.spines[["left", "bottom"]].set_linewidth(LW)
    ax.tick_params(colors=INK, labelsize=FS_TICK, length=2.5, width=LW, pad=2)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def axes_mm(fig: plt.Figure, x: float, top: float, w: float, h: float) -> plt.Axes:
    """Axes from a position in mm, measured from the figure's top-left corner."""
    fw, fh = (s / MM for s in fig.get_size_inches())
    return fig.add_axes((x / fw, 1 - (top + h) / fh, w / fw, h / fh))


def fig_text(fig: plt.Figure, x: float, top: float, s: str, **kw):
    fw, fh = (v / MM for v in fig.get_size_inches())
    kw.setdefault("fontsize", FS)
    kw.setdefault("color", INK)
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    return fig.text(x / fw, 1 - top / fh, s, **kw)


def letter(fig: plt.Figure, x: float, top: float, s: str):
    return fig_text(fig, x, top, s, fontsize=FS_LETTER, fontweight="bold")


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", MINUS)


def thousands(n: float) -> str:
    return f"{int(round(n)):,}"


def millions(n: float, digits: int = 1) -> str:
    return f"{n / 1e6:.{digits}f}M"


def audit(fig: plt.Figure, min_pt: float = 7.5, pad_px: float = 0.5) -> list[str]:
    """Measure rendered text and return layout problems.

    Checks every visible text artist (figure texts, axes texts, tick labels, axis
    labels, legend texts) for: font size below ``min_pt``; overlap with another
    text box; falling outside the canvas.
    """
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
    issues: list[str] = []
    for t, bb in texts:
        if t.get_fontsize() < min_pt - 1e-6:
            issues.append(f"font {t.get_fontsize():.1f} pt < {min_pt}: '{t.get_text()[:40]}'")
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
            issues.append(f"outside canvas: '{t.get_text()[:40]}'")
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1 :]:
            if (
                ba.x0 < bb.x1 - pad_px
                and bb.x0 < ba.x1 - pad_px
                and ba.y0 < bb.y1 - pad_px
                and bb.y0 < ba.y1 - pad_px
            ):
                issues.append(f"overlap: '{a.get_text()[:30]}' / '{b.get_text()[:30]}'")
    return issues


def save(fig: plt.Figure, stem: str, check: bool = True) -> list[str]:
    """Audit, then write pdf/png/svg into the manuscript figures folder."""
    issues = audit(fig) if check else []
    MS_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png", ".svg"):
        fig.savefig(MS_FIGS / f"{stem}{ext}", dpi=450, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {MS_FIGS / stem}.{{pdf,png,svg}}; audit issues: {len(issues)}")
    for issue in issues:
        print("  AUDIT", issue)
    return issues
