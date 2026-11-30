"""Destination profiles: page limits, type sizes, line widths and raster resolution.

Dependency-free on purpose: ``figs.style`` and ``figs.check_pdf`` both read these, and
PyMOL render scripts can import this file on its own. Check the journal's current guide
before submission.

  natcomms  180 mm full width, 8 pt labels, 7.5 pt ticks, 9 pt panel letters (house default)
  nature    183 mm double / 89 mm single column, 7 pt labels, 6 pt ticks, 8 pt letters, 450 ppi
  reviews   Nature Reviews: max 180 x 215 mm portrait, all text 8 pt, CMYK at delivery
  slides    254 mm (16:9 at 10 in), 14 pt labels, 12 pt ticks; no height limit
"""

from __future__ import annotations

from dataclasses import dataclass, field

MM = 1 / 25.4  # inches per mm
BASE_LW = 0.6  # the natcomms line width that the default mark sizes are tuned for


@dataclass(frozen=True)
class Profile:
    name: str
    width: float  # default full width, mm
    fs: float  # labels, body text
    fs_tick: float
    fs_letter: float
    lw: float = BASE_LW  # axes and main strokes
    lw_thin: float = 0.45
    min_pt: float = 0.0  # audit floor; defaults to fs_tick
    max_height: float | None = None
    colour_mode: str = "RGB"
    widths: dict = field(default_factory=dict)  # named widths, mm
    min_ppi: int = 300  # embedded raster resolution at placed size
    portrait: bool = False  # the destination publishes figures in portrait orientation only

    @property
    def floor(self) -> float:
        """Smallest allowed type size, in pt."""
        return self.min_pt or self.fs_tick

    @property
    def max_width(self) -> float:
        """Widest allowed canvas, in mm."""
        return max([self.width, *self.widths.values()])

    @property
    def text_range(self) -> tuple[float, float]:
        """Allowed printed text sizes, in pt: from the floor to the panel-letter size."""
        return self.floor, self.fs_letter

    @property
    def scale(self) -> float:
        """Factor for marks (line widths, marker and tick sizes) relative to natcomms."""
        return self.lw / BASE_LW


PROFILES: dict[str, Profile] = {
    "natcomms": Profile("natcomms", 180.0, 8.0, 7.5, 9.0, max_height=230.0, widths={"single": 88.0, "double": 180.0}),
    "nature": Profile("nature", 183.0, 7.0, 6.0, 8.0, lw=0.5, lw_thin=0.35, min_pt=5.0, max_height=247.0,
                      widths={"single": 89.0, "double": 183.0}, min_ppi=450),
    "reviews": Profile("reviews", 180.0, 8.0, 8.0, 8.0, max_height=215.0, colour_mode="CMYK", widths={"full": 180.0},
                       portrait=True),
    "slides": Profile("slides", 254.0, 14.0, 12.0, 16.0, lw=1.0, lw_thin=0.8, widths={"full": 254.0, "half": 120.0}),
}
