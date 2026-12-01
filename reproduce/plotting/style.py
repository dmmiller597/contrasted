"""rcParams for figures drawn at their final printed size.

Pick a profile per destination (see ``reproduce.plotting.profiles``), call ``init(profile)`` once per
script, and draw everything in millimetres at that width. Type sizes are the printed
sizes: never draw on a large canvas and shrink afterwards.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

from .colors import GRID, INK, MUTED
from .profiles import PROFILES, Profile

_current: Profile = PROFILES["natcomms"]


def current() -> Profile:
    return _current


def init(profile: str | Profile = "natcomms") -> Profile:
    """Apply the house rcParams for a profile; call once per script before drawing."""
    global _current
    matplotlib.use("Agg")
    p = PROFILES[profile] if isinstance(profile, str) else profile
    _current = p
    k = p.scale
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.monospace": ["DejaVu Sans Mono"],
            "font.size": p.fs,
            "axes.labelsize": p.fs,
            "axes.titlesize": p.fs,
            "axes.titleweight": "bold",
            "xtick.labelsize": p.fs_tick,
            "ytick.labelsize": p.fs_tick,
            "legend.fontsize": p.fs_tick,
            "legend.frameon": False,
            # math text in the body font, so italics and superscripts do not fall back to DejaVu
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "axes.unicode_minus": True,
            "axes.linewidth": p.lw,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5 * k,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5 * k,
            "ytick.major.size": 2.5 * k,
            "xtick.major.width": p.lw,
            "ytick.major.width": p.lw,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "lines.linewidth": 1.0 * k,
            "lines.markersize": 4 * k,
            "patch.linewidth": p.lw,
            "hatch.linewidth": 0.7,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": None,  # never crop: cropping changes the printed size
            "pdf.fonttype": 42,  # editable TrueType text, not Type 3
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    return p


def apply_style(ax, grid: str | None = "y") -> None:
    """Open axes, thin muted spines, light grid behind the data ("x", "y", "both" or None)."""
    p = _current
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.spines[["left", "bottom"]].set_linewidth(p.lw)
    ax.tick_params(colors=INK, labelsize=p.fs_tick, length=2.5 * p.scale, width=p.lw, pad=2)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5 * p.scale)
    ax.set_axisbelow(True)
