#!/usr/bin/env python3
"""Check exported figure files against a destination profile (default: natcomms).

Uses poppler (pdfinfo, pdffonts, pdfimages, pdftotext) for PDFs and Pillow for bitmaps.
The limits come from ``figs.profiles``.

Usage:
    python -m figs.check_pdf FILE [FILE ...] [--profile natcomms|nature|reviews|slides] [--width-mm 180]

Checks (PDF):
  - page size within the profile's maximum width and height (portrait only for reviews)
  - fonts embedded; no Type 3 fonts (poorly editable); warns if no text at all
    (text converted to outlines is not editable)
  - estimated text size (Arial-calibrated) within the profile's range
  - embedded bitmaps at or above the profile's minimum ppi at placed size
  - colour operators: RGB vs CMYK, against the profile's colour mode
Checks (PNG/TIFF/JPG):
  - resolution at final size (pass --width-mm for the placed width)
  - colour mode, and a reminder that labels must not be flattened into the image

Exit code 0 if no FAIL, 1 otherwise. Font-size and colour checks are heuristics
and are reported as WARN, never FAIL.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

from .profiles import PROFILES, Profile

PT_PER_MM = 72 / 25.4
ARIAL_BOX_RATIO = 1.118  # poppler word-box height / font size for Arial


class ToolError(ValueError):
    """A poppler program is missing or failed."""


def poppler(program: str, *args) -> str:
    """Run a poppler program in the C locale and return its stdout; raise ToolError if it is missing or fails."""
    try:
        result = subprocess.run([program, *map(str, args)], capture_output=True, text=True, errors="replace", check=True,
                                env={**os.environ, "LC_ALL": "C"})
    except FileNotFoundError as exc:
        raise ToolError(f"{program} not found: install poppler (brew install poppler / apt install poppler-utils)") from exc
    except subprocess.CalledProcessError as exc:
        raise ToolError(f"{program}: {exc.stderr.strip() or f'exit {exc.returncode}'}") from exc
    return result.stdout


def pdf_images(path: Path) -> list[dict]:
    """Embedded images from ``pdfimages -list``: type, pixel size, colour space and placed ppi."""
    images = []
    for line in poppler("pdfimages", "-list", path).splitlines()[2:]:
        p = line.split()
        if len(p) < 14:
            continue
        try:
            images.append({"type": p[2], "width": int(p[3]), "height": int(p[4]), "color": p[5],
                           "ppi": min(int(p[12]), int(p[13]))})
        except ValueError:
            continue
    return images


class Report:
    def __init__(self, name: str):
        self.name = name
        self.rows: list[tuple[str, str]] = []

    def add(self, level: str, msg: str):
        self.rows.append((level, msg))

    @property
    def failed(self) -> bool:
        return any(lvl == "FAIL" for lvl, _ in self.rows)

    def print(self):
        print(f"\n== {self.name}")
        for lvl, msg in self.rows:
            print(f"  [{lvl}] {msg}")


# ---------------------------------------------------------------- PDF checks
def check_pdf(path: Path, rep: Report, prof: Profile):
    try:
        info = poppler("pdfinfo", path)
    except ToolError as exc:
        rep.add("FAIL", str(exc))
        return
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1)) if "Pages:" in info else 1
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    if m:
        w_mm, h_mm = float(m.group(1)) / PT_PER_MM, float(m.group(2)) / PT_PER_MM
        size = f"{w_mm:.1f} x {h_mm:.1f} mm"
        limit = f"{prof.max_width:g} x {prof.max_height:g} mm" if prof.max_height else f"{prof.max_width:g} mm wide"
        if w_mm > prof.max_width + 0.5 or (prof.max_height and h_mm > prof.max_height + 0.5):
            rep.add("FAIL", f"page {size} exceeds max {limit}")
        else:
            rep.add("OK", f"page {size} within {limit}")
        if prof.portrait and w_mm > h_mm * 1.05 and w_mm > 100:
            rep.add("WARN", f"landscape page; the {prof.name} profile publishes figures in portrait orientation")
    if pages > 1:
        rep.add("WARN", f"{pages} pages; supply one figure (or one panel) per file")

    # Fonts
    fonts = []
    for line in poppler("pdffonts", path).splitlines()[2:]:
        parts = line.split()
        if len(parts) < 7:
            continue
        # columns: name type... encoding emb sub uni objnum gen ; type may be 2 words
        fonts.append((parts[0], " ".join(parts[1:-6]), parts[-5]))
    if not fonts:
        rep.add("WARN", "no fonts: text is absent or converted to outlines (not editable). "
                        "Art editors need live, editable text.")
    seen = set()
    for name, ftype, emb in fonts:
        clean = name.split("+")[-1]
        if clean in seen:
            continue
        seen.add(clean)
        if ftype.startswith("Type 3"):
            rep.add("FAIL", f"Type 3 font {clean}: text is not cleanly editable. "
                            "matplotlib: set pdf.fonttype = 42 (ps.fonttype = 42 for EPS)")
        elif emb != "yes":
            rep.add("WARN", f"font {clean} not embedded")
        else:
            rep.add("OK", f"font {clean} ({ftype}) embedded")
        if re.search(r"mono|courier|menlo", clean, re.I):
            rep.add("INFO", f"monospace font {clean}: expected for sequence strips")
        elif not re.search(r"arial|helvetica", clean, re.I):
            rep.add("WARN", f"font {clean} is not Arial/Helvetica (matplotlib mathtext falls back to "
                            "DejaVu unless mathtext.fontset='custom'); size estimates less reliable")

    # Text size estimate
    lo, hi = prof.text_range
    heights = []
    word_re = r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]+)<'
    for m in re.finditer(word_re, poppler("pdftotext", "-bbox", path, "-")):
        x0, y0, x1, y1 = map(float, m.groups()[:4])
        w, h, word = x1 - x0, y1 - y0, m.group(5)
        if h <= 0 or (len(word) > 1 and h > w):  # skip rotated words (e.g. y-axis labels)
            continue
        heights.append(round(h / ARIAL_BOX_RATIO * 2) / 2)  # nearest 0.5 pt
    if heights:
        dist = Counter(heights)
        summary = ", ".join(f"{s:g} pt x{n}" for s, n in sorted(dist.items()))
        off = sum(n for s, n in dist.items() if s < lo - 0.5 or s > hi + 0.5)
        rep.add("OK" if off == 0 else "WARN",
                f"estimated text sizes: {summary} (profile: {lo:g}-{hi:g} pt; {off} word(s) off-target). "
                "Heuristic: calibrated for Arial in matplotlib/Illustrator output; super/subscripts read small, "
                "and files rewritten by Ghostscript read ~1 pt large, so check sizes before CMYK conversion")

    # Embedded images
    for img in pdf_images(path):
        if img["type"] in ("smask", "mask", "stencil"):
            continue
        desc = f"bitmap {img['width']}x{img['height']} px, {img['color']}, {img['ppi']} ppi as placed"
        rep.add("FAIL" if img["ppi"] < prof.min_ppi else "OK", desc + (f" (< {prof.min_ppi} ppi)" if img["ppi"] < prof.min_ppi else ""))
        if prof.colour_mode == "CMYK" and img["color"] != "cmyk":
            rep.add("WARN", f"bitmap colour space '{img['color']}'; this profile delivers CMYK")

    # Colour operators (heuristic scan of content streams)
    rgb, cmyk = scan_pdf_colour(path)
    if prof.colour_mode == "RGB":
        if cmyk:
            rep.add("WARN", f"{cmyk} CMYK colour ops; this profile expects RGB")
        else:
            rep.add("OK", f"vector colour is RGB ({rgb} ops), as this profile expects")
    elif rgb and not cmyk:
        rep.add("WARN", f"vector colour is RGB ({rgb} RGB ops, 0 CMYK). This profile delivers CMYK; "
                        "see skills/journal-specs/references/nature-reviews-artwork.md")
    elif rgb:
        rep.add("WARN", f"mixed colour: {rgb} RGB ops, {cmyk} CMYK ops")
    elif cmyk:
        rep.add("OK", f"vector colour is CMYK ({cmyk} ops)")


def scan_pdf_colour(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    rgb = cmyk = 0
    num = rb"-?(?:\d+\.?\d*|\.\d+)"
    rgb_re = re.compile(rb"(?:" + num + rb"\s+){3}(?:rg|RG)\b")
    cmyk_re = re.compile(rb"(?:" + num + rb"\s+){4}(?:k|K)\b")
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            break
        chunk = data[start:end]
        try:
            chunk = zlib.decompress(chunk)
        except zlib.error:
            try:
                chunk = zlib.decompressobj().decompress(chunk)
            except zlib.error:
                pass
        rgb += len(rgb_re.findall(chunk))
        cmyk += len(cmyk_re.findall(chunk))
    return rgb, cmyk


# ------------------------------------------------------------- bitmap checks
def bitmap_info(path: Path):
    """(width px, height px, stated dpi or None, colour mode) from Pillow, or None if unreadable."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
            return image.width, image.height, float(dpi[0]) if dpi else None, image.mode
    except OSError:
        return None


def check_bitmap(path: Path, rep: Report, width_mm: float | None, prof: Profile):
    info = bitmap_info(path)
    if info is None:
        rep.add("WARN", "could not read the bitmap; check it manually")
        return
    w, h, dpi, mode = info
    rep.add("INFO", f"{w}x{h} px, colour {mode}, " + (f"stated {dpi:.0f} dpi" if dpi else "no dpi stored"))
    if width_mm:
        eff = w / (width_mm / 25.4)
        rep.add("OK" if eff >= prof.min_ppi else "FAIL",
                f"effective {eff:.0f} ppi when placed {width_mm:g} mm wide (need >= {prof.min_ppi})")
    elif dpi:
        rep.add("OK" if dpi >= prof.min_ppi else "FAIL",
                f"{dpi:.0f} dpi -> {w / dpi * 25.4:.0f} mm wide at that resolution "
                f"(need >= {prof.min_ppi} dpi at final size; pass --width-mm to check placement)")
    if prof.colour_mode == "CMYK" and mode.upper().startswith("RGB"):
        rep.add("WARN", "RGB bitmap; this profile delivers CMYK")
    rep.add("INFO", "bitmaps should be unlabelled: keep text, arrows and scale bars as separate "
                    "editable vector layers, never flattened into the image")
    if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
        rep.add("INFO", "a graph, chart or schematic must be supplied as vector (PDF/AI/EPS); a bitmap is for previews")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--width-mm", type=float, help="intended placed width for bitmaps")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="natcomms")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    lo, hi = prof.text_range
    height = f"{prof.max_height:g} mm" if prof.max_height else "any height"
    print(f"profile {prof.name}: max {prof.max_width:g} mm wide x {height}, text {lo:g}-{hi:g} pt, "
          f">= {prof.min_ppi} ppi, {prof.colour_mode}")

    any_fail = False
    for f in args.files:
        rep = Report(str(f))
        suffix = f.suffix.lower()
        if not f.exists():
            rep.add("FAIL", "file not found")
        elif suffix == ".pdf":
            check_pdf(f, rep, prof)
        elif suffix in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".gif", ".bmp"):
            check_bitmap(f, rep, args.width_mm, prof)
        elif suffix in (".eps", ".ai", ".svg"):
            rep.add("INFO", "vector format accepted (AI/EPS/PDF; SVG is not on the list, so export "
                            "PDF). Convert to PDF to run detailed checks: "
                            "gs -o out.pdf -sDEVICE=pdfwrite -dEPSCrop in.eps")
        else:
            rep.add("WARN", "unrecognised file type")
        rep.print()
        any_fail |= rep.failed
    print("\nResult:", "FAIL" if any_fail else "no hard failures (review WARN lines)")
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
