"""House colours.

Every colour is from MetBrewer (https://github.com/BlakeRMills/MetBrewer, CC0): the house palette is
VanGogh2 plus a few colours from other MetBrewer palettes, each commented with its palette. Greys and
ink are neutrals for text, context and reference marks.

Colours carry meaning: assign them to entities (methods, conditions, chains) once per
paper with ``Roles`` and reuse the same mapping in every figure.
"""

from __future__ import annotations

# Ten-colour house palette (warm to cool), qualitative: VanGogh2, then two from other palettes.
COLORS: tuple[str, ...] = (
    "#bd3106",  # 0 deep red     VanGogh2
    "#d9700e",  # 1 orange       VanGogh2
    "#e9a00e",  # 2 gold         VanGogh2
    "#eebe04",  # 3 yellow       VanGogh2
    "#5b7314",  # 4 forest green VanGogh2
    "#c3d6ce",  # 5 mint         VanGogh2
    "#89a6bb",  # 6 sky          VanGogh2
    "#454b87",  # 7 navy         VanGogh2
    "#8282aa",  # 8 lavender     Cassatt1
    "#9c6849",  # 9 brown        NewKingdom
)
RED, ORANGE, GOLD, YELLOW, FOREST, MINT, SKY, NAVY, LAVENDER, BROWN = COLORS

GREEN = "#43b284"  # Egypt: pairs with GOLD for a two-class contrast

# Two-entity structure colours (query / reference) and ligand
TEAL, PLUM, LIGAND = "#178f92", "#b86092", "#262d42"  # Isfahan1, Austria, Demuth

HIGHLIGHT = "#ffe6b7"  # residue / cell highlight; Hiroshige

# Neutrals. INK is the only text colour (white is allowed on a dark fill); the greys are for
# spines, grids, reference lines, tracks and secondary marks, never for text.
INK = "#222222"
MUTED = "#6E6E6E"
GRID = "#E6E6E6"
GREY = "#8A8F96"
GREY_DARK = "#5c6066"
GREY_LIGHT = "#C9CCD1"
TRACK = "#E4E5E7"  # dumbbell / bar tracks
SHADE = "#F4F5F6"  # light fill for a shaded data range (axvspan); never a card backdrop behind panels
NEUTRALS = (INK, MUTED, GRID, GREY, GREY_DARK, GREY_LIGHT, TRACK, SHADE)

MINUS = "−"
EN = "–"


def tint(hex_: str, f: float) -> str:
    """Mix a colour towards white by fraction f (0 = unchanged, 1 = white)."""
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + (255 - c) * f):02x}" for c in (r, g, b))


class Roles(dict):
    """Fixed entity -> colour mapping for one paper.

    roles = Roles(ours=NAVY, foldseek=SKY, cath=GOLD, novel=RED)
    roles["ours"]  # same colour in every figure
    """

    def __missing__(self, key):
        raise KeyError(f"no colour assigned to {key!r}; add it to the paper's Roles")


# ---------------------------------------------------------------------------
# ContrasTED manuscript palette
#
# Recovered on 2026-11-30 from the published figure SVGs in
# _contrasted-manuscript/figures/nc15/ after the original module was lost. Each
# figure was re-rendered with a unique placeholder per name, and the placeholders
# were matched element by element to the published SVG (every rendered element
# aligned). Only names drawn in the final figures are defined.
# ---------------------------------------------------------------------------

GOLD_DARK = "#99610a"  # text and lines on GOLD fills
RED_DARK = "#8d1c06"  # text and lines on RED fills
SKY_DARK = "#44728c"
SAGE_DARK, SAGE, SAGE_LIGHT = "#1f5b25", "#447243", "#9cc184"  # the Rossmann fold
ROSE = "#b1615c"
PERIWINKLE = "#6b6ca3"

PAPER = Roles(
    # methods
    contrasted=NAVY,
    foldseek=SKY,
    foldclass=MINT,
    prostt5=LAVENDER,
    hhsuite=BROWN,
    cathe2="#e3aba7",
    tmvec="#d88782",
    progres="#5d6174",
    prott5="#c9c9dd",
    prottucker="#b9b9b8",
    # relationship to the query
    same_superfamily=GOLD,
    same_topology=FOREST,
    different_topology=GREY,
    # TED label states
    superfamily_existing="#f7dba3",
    superfamily_contrasted=GOLD,
    topology_foldseek=SKY,
    topology_foldclass=MINT,
    unclassified=RED,
    excluded_quality=GREY_DARK,
    # discovery
    novel=RED,
    query_novel=RED,
    reference_dark=SKY_DARK,
)

# The eight largest CATH superfamilies in TED (Fig. 1e).
SUPERFAMILIES = {
    "P-loop NTPases": SAGE_DARK,
    "NAD(P)-binding Rossmann-like": SAGE,
    "Response regulator": SAGE_LIGHT,
    "Winged helix-like DNA-binding": SKY_DARK,
    "Immunoglobulins": ROSE,
    "Periplasmic binding protein-like II": BROWN,
    "MFS transporter": ORANGE,
    "Nucleic acid-binding proteins": PERIWINKLE,
}
