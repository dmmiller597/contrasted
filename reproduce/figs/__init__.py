"""figs: house style for paper figures drawn at final printed size.

    import figs as fs
    p = fs.init("natcomms")                 # profile: natcomms | nature | reviews | slides
    fig, cv = fs.new_figure(144)            # mm canvas, full profile width
    ax = fs.axes_mm(fig, 34, 8, 42, 27)     # x, top, w, h in mm
    fs.apply_style(ax, "y")
    fs.letter(fig, 0.5, 1.0, "a")
    src = fs.Source()
    tab = fs.read_tsv("data/scores.tsv")    # pass source=src, panel="a" to record every row
    src(panel="a", value=1.0)               # or record exactly what is plotted
    fs.save(fig, "out/fig1", src)           # pdf + png + fig1_source.tsv; raises on audit issues

PDF checks against journal specs: python -m figs.check_pdf --profile natcomms out/fig1.pdf
PyMOL renders (run under PyMOL's Python): figs.render
"""

from .audit import AuditError, Source, audit, read_tsv, save
from .colors import *  # noqa: F403
from .colors import Roles, tint
from .layout import T, anchor_mm, arrow, axes_mm, box, canvas, fig_text, image_mm, letter, load_render, new_figure, rect
from .profiles import MM, PROFILES, Profile
from .style import apply_style, current, init

__all__ = ["init", "current", "apply_style", "PROFILES", "Profile", "MM", "new_figure", "canvas", "axes_mm", "fig_text", "letter", "T",
           "box", "rect", "arrow", "image_mm", "load_render", "anchor_mm", "audit", "save", "AuditError", "Source", "read_tsv", "Roles",
           "tint"]
