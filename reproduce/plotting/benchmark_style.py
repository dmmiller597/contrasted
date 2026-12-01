"""Shared plotting style for ContrasTED publication figures.

Usage:
    from reproduce.plotting.benchmark_style import (
        setup,
        COLORS,
        C,
        FIGSIZE,
        TEXT_SIZES,
        standardize_plot,
        save_figure,
    )

    setup()  # Call once at script start

    # Create plot with standardized dimensions (for LaTeX side-by-side assembly)
    fig, ax = plt.subplots(figsize=FIGSIZE["panel_single"])

    # ... plotting code ...

    # Apply standardized styling
    standardize_plot(ax, title="My Plot", xlabel="X Label", ylabel="Y Label")

    ax.plot(x, y, color=C["contrasted"])
    ax.bar(x, heights, color=COLORS[0])

    # Save as vector PDF for LaTeX inclusion
    save_figure(fig, "outputs/figure_name")
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

# =============================================================================
# VanGogh2 Color Palette
# =============================================================================
# Deep, rich, natural tones inspired by Van Gogh's later works

COLORS: tuple[str, ...] = (
    "#bd3106",  # 0: Deep red
    "#d9700e",  # 1: Orange-red
    "#e9a00e",  # 2: Golden yellow
    "#eebe04",  # 3: Bright yellow
    "#5b7314",  # 4: Forest green
    "#c3d6ce",  # 5: Light blue-green / mint
    "#89a6bb",  # 6: Sky blue
    "#454b87",  # 7: Deep blue / navy
    "#9085a4",  # 8: Lavender
    "#7d4a36",  # 9: Earth brown
)

# Semantic color shortcuts for common use cases
C = {
    # Methods
    'contrasted': COLORS[7],   # navy - our method (prominent)
    'center_contrastive': COLORS[3],  # bright yellow - center-contrastive variant
    'baseline': COLORS[2],     # gold - ProstT5 baseline
    'prostt5': COLORS[2],      # gold - alias
    'prott5': COLORS[1],       # orange-red - ProtT5 baseline
    'prottucker': COLORS[4],   # forest green - ProtTucker
    'cathe2': COLORS[8],       # lavender - CATHe2
    'mmseqs2': COLORS[0],      # red
    'foldseek': COLORS[6],     # sky blue
    'progres': COLORS[9],      # earth brown - Progres
    'foldclass': COLORS[5],    # mint
    'tedlh': COLORS[3],        # bright yellow - HH-suite3

    # Distance distributions
    'intra': COLORS[6],        # sky blue - same superfamily
    'inter': COLORS[7],        # navy - different superfamily

    # Clustering / holdouts
    'train': COLORS[6],        # sky blue
    'test': COLORS[2],         # gold
    'holdout': COLORS[0],      # red
    'novel': COLORS[4],        # green - novel clusters
    'noise': COLORS[0],        # red - noise points
    'small': COLORS[2],        # gold - small clusters

    # General purpose
    'primary': COLORS[7],      # navy
    'secondary': COLORS[6],    # sky blue
    'accent': COLORS[0],       # red
    'neutral': COLORS[9],      # brown
}

# =============================================================================
# Standardized Text Sizes
# =============================================================================
# Consistent font sizes for all plots to ensure uniformity when combined in LaTeX

TEXT_SIZES = {
    "title": 10,        # Plot/panel titles
    "axis_label": 9,    # X/Y axis labels
    "tick": 8,          # Tick labels
    "legend": 8,        # Legend text
    "annotation": 8,    # Annotations and text boxes
}


@dataclass(frozen=True)
class FigureTheme:
    """Per-figure colors for light or black-background rendering."""

    fig_bg: str
    ax_bg: str
    text: str
    text_muted: str
    grid_color: str
    grid_alpha: float
    spine_color: str
    bar_edge: str
    hist_edge: str
    threshold_line: str
    annotation_box_face: str
    annotation_box_edge: str
    control_shade: str
    reference_line: str
    diag_line: str


THEME_LIGHT = FigureTheme(
    fig_bg="white",
    ax_bg="white",
    text="#1a1a1a",
    text_muted="#555555",
    grid_color="#d0d0d0",
    grid_alpha=0.25,
    spine_color="#333333",
    bar_edge="white",
    hist_edge="white",
    threshold_line="#555555",
    annotation_box_face="white",
    annotation_box_edge="#CCCCCC",
    control_shade="#f3f3f3",
    reference_line="#666666",
    diag_line="#cfcfcf",
)

THEME_DARK = FigureTheme(
    fig_bg="#000000",
    ax_bg="#000000",
    text="#f0f0f2",
    text_muted="#b0b0b8",
    grid_color="#3a3a42",
    grid_alpha=0.55,
    spine_color="#888890",
    bar_edge="#1a1a1a",
    hist_edge="#1a1a1a",
    threshold_line="#b0b0b8",
    annotation_box_face="#141414",
    annotation_box_edge="#404048",
    control_shade="#141414",
    reference_line="#a8a8b0",
    diag_line="#505058",
)


def use_theme(theme: FigureTheme) -> None:
    """Call ``setup()`` or ``setup_dark()`` from a :class:`FigureTheme`."""
    if theme is THEME_DARK:
        setup_dark()
    else:
        setup()


def style_axes_theme(ax, theme: FigureTheme) -> None:
    """Apply background, spine, and tick colors for *theme*."""
    ax.set_facecolor(theme.ax_bg)
    ax.tick_params(colors=theme.text_muted)
    for spine in ax.spines.values():
        spine.set_color(theme.spine_color)


def themed_grid(
    ax, theme: FigureTheme, *, axis: str = "both", enabled: bool = True
) -> None:
    if enabled:
        ax.grid(
            True,
            axis=axis,
            alpha=theme.grid_alpha,
            linewidth=0.5,
            color=theme.grid_color,
        )


def themed_standardize_plot(
    ax,
    theme: FigureTheme,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_pad: float = 8.0,
    grid: bool | None = None,
    grid_axis: str = "y",
    **kwargs,
) -> None:
    """Like :func:`standardize_plot` but applies *theme* text and grid colors."""
    style_axes_theme(ax, theme)
    apply_axis_style(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        title_pad=title_pad,
        grid=False,
        grid_axis=grid_axis,
        **kwargs,
    )
    if title is not None:
        ax.title.set_color(theme.text)
    if xlabel is not None:
        ax.xaxis.label.set_color(theme.text)
    if ylabel is not None:
        ax.yaxis.label.set_color(theme.text)
    if grid is not None:
        themed_grid(ax, theme, axis=grid_axis, enabled=grid)


def annotation_bbox(theme: FigureTheme) -> dict:
    return {
        "boxstyle": "round,pad=0.25",
        "facecolor": theme.annotation_box_face,
        "edgecolor": theme.annotation_box_edge,
        "linewidth": 0.5,
    }


# =============================================================================
# Figure Dimensions (inches)
# =============================================================================
# Common sizes for publication layouts
# For side-by-side plots: use same height, widths proportional to LaTeX column widths

INCH_PER_MM = 1.0 / 25.4

COLUMN_WIDTHS_MM = {
    "single": 89,   # Nature single column
    "one_half": 120,  # 1.5 columns (narrow)
    "one_half_wide": 136,  # 1.5 columns (wide)
    "double": 183,  # Nature double column
}

def _mm_to_inch(value_mm: float) -> float:
    return value_mm * INCH_PER_MM


def figsize_for_column(column: str, aspect: float = 4 / 3) -> tuple[float, float]:
    """Return (width, height) in inches for a journal column width."""
    if column not in COLUMN_WIDTHS_MM:
        raise ValueError(f"Unknown column width: {column}")
    width = _mm_to_inch(COLUMN_WIDTHS_MM[column])
    height = width / aspect
    return (width, height)


PANEL_SINGLE = figsize_for_column("single", aspect=4 / 3)
PANEL_DOUBLE = figsize_for_column("double", aspect=4 / 3)

FIGSIZE = {
    "single": PANEL_SINGLE,            # Single column (89 mm)
    "double": PANEL_DOUBLE,            # Double column (183 mm)
    "square": (PANEL_SINGLE[0], PANEL_SINGLE[0]),
    "wide": (PANEL_DOUBLE[0], PANEL_SINGLE[1]),
    "tall": (PANEL_SINGLE[0], PANEL_SINGLE[1] * 2),
    "full": (PANEL_DOUBLE[0], PANEL_DOUBLE[0]),

    # Specific layouts
    "side_by_side": (PANEL_SINGLE[0] * 2, PANEL_SINGLE[1]),
    "three_panel": (PANEL_SINGLE[0] * 3, PANEL_SINGLE[1]),
    "two_by_two": (PANEL_SINGLE[0] * 2, PANEL_SINGLE[1] * 2),
    "two_by_three": (PANEL_SINGLE[0] * 3, PANEL_SINGLE[1] * 2),
    "dashboard": (PANEL_DOUBLE[0] * 2, PANEL_SINGLE[1] * 2.5),

    # Standardized panel sizes for LaTeX assembly (4:3 aspect ratio)
    # IMPORTANT: For side-by-side plots in LaTeX, use panel_single for BOTH plots.
    "panel_single": PANEL_SINGLE,
    "panel_half_width": figsize_for_column("one_half", aspect=4 / 3),
    "panel_half_width_wide": figsize_for_column("one_half_wide", aspect=4 / 3),
    "panel_full_width": PANEL_DOUBLE,
}


# =============================================================================
# Style Setup
# =============================================================================

def setup():
    """Apply Tufte-style publication-ready aesthetics.

    Call this once at the start of any plotting script.

    Features:
    - Clean white background
    - Minimal spines (no top/right)
    - Subtle grid
    - Professional fonts
    - 300 DPI output
    - Standardized text sizes from TEXT_SIZES dict
    """
    plt.style.use("seaborn-v0_8-white")
    plt.rcParams.update({
        # Font
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": TEXT_SIZES["axis_label"],
        "font.weight": "regular",
        "axes.titlesize": TEXT_SIZES["title"],
        "axes.titleweight": "regular",
        "axes.labelweight": "regular",
        "axes.labelsize": TEXT_SIZES["axis_label"],
        "xtick.labelsize": TEXT_SIZES["tick"],
        "ytick.labelsize": TEXT_SIZES["tick"],
        "legend.fontsize": TEXT_SIZES["legend"],
        "legend.frameon": False,

        # Spines (Tufte-style: minimal)
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",

        # Grid
        "axes.grid": False,
        "grid.alpha": 0.2,
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "grid.color": "#d0d0d0",
        "axes.axisbelow": True,

        # Lines and markers
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "patch.linewidth": 0.8,

        # Figure
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",

        # Ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # PDF/PS font embedding for LaTeX workflows
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def setup_dark():
    """Black-background variant of :func:`setup` for slides and dark-themed layouts.

    Keeps the same typography and spine layout as ``setup()`` but uses a pure
    black figure/axes background with light tick and label colors.
    """
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update(
        {
            # Font (match light theme)
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": TEXT_SIZES["axis_label"],
            "font.weight": "regular",
            "text.color": "#e8e8ec",
            "axes.titlesize": TEXT_SIZES["title"],
            "axes.titleweight": "regular",
            "axes.titlecolor": "#e8e8ec",
            "axes.labelweight": "regular",
            "axes.labelsize": TEXT_SIZES["axis_label"],
            "axes.labelcolor": "#e8e8ec",
            "xtick.labelsize": TEXT_SIZES["tick"],
            "ytick.labelsize": TEXT_SIZES["tick"],
            "xtick.color": "#c8c8d0",
            "ytick.color": "#c8c8d0",
            "legend.fontsize": TEXT_SIZES["legend"],
            "legend.frameon": False,
            "legend.labelcolor": "#e8e8ec",
            # Spines
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#909098",
            # Grid
            "axes.grid": False,
            "grid.alpha": 0.35,
            "grid.linewidth": 0.4,
            "grid.linestyle": "-",
            "grid.color": "#505058",
            "axes.axisbelow": True,
            # Lines and markers
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "patch.linewidth": 0.8,
            # Figure
            "figure.facecolor": "#000000",
            "axes.facecolor": "#000000",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "savefig.facecolor": "#000000",
            "savefig.edgecolor": "none",
            # Ticks
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # PDF/PS font embedding
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def setup_minimal():
    """Even more minimal style - no grid, thinner lines.

    Good for scatter plots and t-SNE visualizations.
    """
    setup()
    plt.rcParams.update({
        "axes.grid": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
    })


# =============================================================================
# Utility Functions
# =============================================================================

def get_method_style(method: str) -> dict:
    """Get consistent style kwargs for a method.

    Args:
        method: One of 'contrasted', 'prostt5', 'mmseqs2', 'prott5',
                'prottucker', 'foldseek', 'progres', 'foldclass', 'baseline'

    Returns:
        Dict with 'color' and 'label' keys for use in plotting

    Example:
        ax.plot(x, y, **get_method_style('contrasted'))
    """
    labels = {
        'contrasted': 'ContrasTED',
        'center_contrastive': 'CenterContrastive',
        # Figure 3 now uses frozen AA||3Di concat in the ProstT5 slot (AA dropped).
        # ASCII '||' — Arial lacks U+8741 PARALLEL TO.
        'baseline': 'ProstT5-AA||3Di',
        'prostt5': 'ProstT5-AA||3Di',
        'prott5': 'ProtT5',
        'prottucker': 'ProtTucker',
        'cathe2': 'CATHe2',
        'mmseqs2': 'MMseqs2',
        'foldseek': 'Foldseek',
        'progres': 'Progres',
        'foldclass': 'Foldclass',
        'tedlh': 'HH-suite3',
    }
    return {
        'color': C.get(method, COLORS[0]),
        'label': labels.get(method, method.title()),
    }


def categorical_colors(n: int) -> list:
    """Get n distinct colors from the palette.

    Args:
        n: Number of colors needed

    Returns:
        List of hex color strings
    """
    if n <= len(COLORS):
        return list(COLORS[:n])
    # Cycle if more colors needed
    return [COLORS[i % len(COLORS)] for i in range(n)]


def despine(ax=None, left: bool = False, bottom: bool = False):
    """Remove spines from axes (Tufte-style).

    Args:
        ax: Matplotlib axes (uses current axes if None)
        left: Also remove left spine
        bottom: Also remove bottom spine
    """
    if ax is None:
        ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def apply_axis_style(
    ax,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_pad: float = 8.0,
    grid: bool | None = None,
    grid_axis: str = "y",
    **kwargs,
) -> None:
    """Apply standardized axis styling with optional gridlines."""
    if title is not None:
        ax.set_title(
            title,
            fontsize=TEXT_SIZES["title"],
            weight="regular",
            pad=title_pad,
            **kwargs,
        )
    if xlabel is not None:
        ax.set_xlabel(
            xlabel,
            fontsize=TEXT_SIZES["axis_label"],
            weight="regular",
            **kwargs,
        )
    if ylabel is not None:
        ax.set_ylabel(
            ylabel,
            fontsize=TEXT_SIZES["axis_label"],
            weight="regular",
            **kwargs,
        )

    ax.tick_params(labelsize=TEXT_SIZES["tick"])
    despine(ax)

    if grid is not None:
        ax.grid(grid, axis=grid_axis)


def standardize_plot(
    ax,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_pad: float = 8.0,
    grid: bool | None = None,
    grid_axis: str = "y",
    **kwargs,
):
    """Apply standardized styling to a plot for consistent appearance.

    This ensures plots have matching text sizes and formatting when combined
    side-by-side in LaTeX. Uses TEXT_SIZES for all font sizes.

    Args:
        ax: Matplotlib axes object to style
        title: Optional plot title (uses TEXT_SIZES['title'])
        xlabel: Optional x-axis label (uses TEXT_SIZES['axis_label'])
        ylabel: Optional y-axis label (uses TEXT_SIZES['axis_label'])
        title_pad: Padding for title (default: 12.0)
        **kwargs: Additional keyword arguments passed to set_title, set_xlabel, set_ylabel
    """
    apply_axis_style(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        title_pad=title_pad,
        grid=grid,
        grid_axis=grid_axis,
        **kwargs,
    )


def save_figure(
    fig,
    output_path: str | Path,
    *,
    formats: tuple[str, ...] = ("pdf",),
    dpi: int = 300,
) -> None:
    """Save figure in vector-friendly formats with consistent settings."""
    path = Path(output_path)
    if path.suffix:
        fig.savefig(path, dpi=dpi)
        return

    for fmt in formats:
        fig.savefig(path.with_suffix(f".{fmt}"), dpi=dpi)


# =============================================================================
# For backwards compatibility with existing code
# =============================================================================

# Direct alias for easier import (used by plotting scripts)
VANGOGH2 = COLORS

# Dict format used in some existing scripts
VanGogh2 = {'colors': COLORS}

def setup_tufte_style():
    """Alias for setup() - backwards compatibility."""
    setup()
