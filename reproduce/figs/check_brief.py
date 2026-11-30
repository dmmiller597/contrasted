#!/usr/bin/env python3
"""Check a figure brief, inspect final exports, and optionally render a PDF preview."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from PIL import Image

from .check_pdf import pdf_images, poppler

MM_PER_INCH = 25.4
POINTS_PER_INCH = 72
PDF_TOLERANCE_MM = 0.2
PNG_TOLERANCE_PX = 1


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value


def positive_number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return value


def existing_file(root, value, field):
    path = root / require_text(value, field)
    if not path.is_file():
        raise ValueError(f"{field} file missing: {path}")
    return path


def read_brief(path):
    brief = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(brief, dict) or type(brief.get("version")) is not int or brief["version"] != 1:
        raise ValueError("expected a figure brief object with version 1")

    for field in ("figure_id", "claim", "build_command"):
        require_text(brief.get(field), field)
    canvas = brief.get("canvas_mm")
    if not isinstance(canvas, list) or len(canvas) != 2:
        raise ValueError("canvas_mm must be [width, height]")
    for value in canvas:
        positive_number(value, "canvas_mm")

    sources = brief.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources must name at least one input")
    for name, source in sources.items():
        require_text(name, "source name")
        if not isinstance(source, dict):
            raise ValueError(f"source {name} must be an object")
        if "path" in source:
            existing_file(path.parent, source["path"], f"source {name}")
        if "identifier" in source or "path" not in source:
            require_text(source.get("identifier"), f"source {name} identifier")

    panels = brief.get("panels")
    if not isinstance(panels, list) or not panels:
        raise ValueError("panels must describe at least one panel")
    panel_ids = set()
    for panel in panels:
        if not isinstance(panel, dict):
            raise ValueError("each panel must be an object")
        name = require_text(panel.get("id"), "panel ID")
        if name in panel_ids:
            raise ValueError(f"duplicate panel ID: {name}")
        panel_ids.add(name)
        require_text(panel.get("purpose"), f"panel {name} purpose")
        refs = panel.get("sources")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"panel {name} must cite a source")
        for ref in refs:
            require_text(ref, f"panel {name} source reference")
            if ref not in sources:
                raise ValueError(f"panel {name} cites an unknown source: {ref}")

    exports = brief.get("exports")
    if not isinstance(exports, dict) or not {"pdf", "png"} & exports.keys():
        raise ValueError("exports must name a PDF or PNG")
    for extension in ("pdf", "png"):
        if extension in exports:
            file = existing_file(path.parent, exports[extension], f"{extension} export")
            if file.suffix.lower() != "." + extension:
                raise ValueError(f"{extension} export has an unexpected extension: {file.name}")
    if "png" in exports:
        positive_number(exports.get("png_dpi"), "exports.png_dpi")
    if "min_pdf_image_ppi" in exports:
        if "pdf" not in exports:
            raise ValueError("exports.min_pdf_image_ppi requires a PDF export")
        positive_number(exports["min_pdf_image_ppi"], "exports.min_pdf_image_ppi")
    return brief


def check_pdf_canvas(path, canvas, min_ppi, errors):
    info = poppler("pdfinfo", "-box", path)
    if not re.search(r"^Pages:\s+1\s*$", info, re.MULTILINE):
        errors.append(f"{path.name}: figure PDF must have one page")
        return False
    crop = re.search(r"^CropBox:\s+(.+)$", info, re.MULTILINE)
    rotation = re.search(r"^Page rot:\s+(\d+)\s*$", info, re.MULTILINE)
    if not crop or not rotation:
        raise ValueError(f"could not read the PDF page bounds: {path.name}")
    left, bottom, right, top = map(float, crop[1].split())
    actual = [(right - left) * MM_PER_INCH / POINTS_PER_INCH,
              (top - bottom) * MM_PER_INCH / POINTS_PER_INCH]
    if int(rotation[1]) % 180:
        actual.reverse()
    print(f"PDF {path.name}: {actual[0]:.2f} × {actual[1]:.2f} mm")
    if any(abs(a - b) > PDF_TOLERANCE_MM for a, b in zip(actual, canvas)):
        errors.append(f"{path.name}: PDF dimensions differ from {canvas} mm by more than 0.2 mm")

    if min_ppi is not None:
        for number, image in enumerate(pdf_images(path), 1):
            if image["type"] == "image" and image["ppi"] < min_ppi:
                errors.append(f"{path.name}: raster {number} ({image['ppi']} ppi) falls below {min_ppi:g} PPI")
    return True


def check_png(path, canvas, dpi, errors):
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"expected a PNG export: {path.name}")
            width, height = image.size
            tagged_dpi = image.info.get("dpi")
            image.verify()
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"{path.name}: PNG decode failed ({exc})") from exc

    expected = [mm * dpi / MM_PER_INCH for mm in canvas]
    print(f"PNG {path.name}: {width} × {height} px at intended {dpi:g} DPI")
    if any(abs(a - b) > PNG_TOLERANCE_PX for a, b in zip((width, height), expected)):
        errors.append(f"{path.name}: PNG pixel dimensions differ from the canvas and stated DPI")
    if tagged_dpi is None or any(abs(value - dpi) > 1 for value in tagged_dpi):
        print(f"ADVISORY {path.name}: PNG DPI metadata is missing or differs from {dpi:g}")


def audit(path, preview_dir):
    brief = read_brief(path)
    canvas, exports = brief["canvas_mm"], brief["exports"]
    errors = []
    print(f"{brief['figure_id']}: {len(brief['panels'])} panels, {len(brief['sources'])} source entries")
    if "png" in exports:
        try:
            check_png((path.parent / exports["png"]).resolve(), canvas, exports["png_dpi"], errors)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if "pdf" in exports:
        pdf = (path.parent / exports["pdf"]).resolve()
        can_preview = check_pdf_canvas(pdf, canvas, exports.get("min_pdf_image_ppi"), errors)
        if preview_dir is not None and can_preview:
            preview = preview_dir / (pdf.stem + ".preview.png")
            protected = [path]
            protected.extend(path.parent / exports[key] for key in ("pdf", "png") if key in exports)
            protected.extend(path.parent / source["path"] for source in brief["sources"].values() if "path" in source)
            if preview.is_symlink() or preview.resolve() in {item.resolve() for item in protected}:
                raise ValueError(f"preview path overlaps a source or export: {preview}")
            preview.parent.mkdir(parents=True, exist_ok=True)
            poppler("pdftoppm", "-cropbox", "-scale-to", "2400", "-singlefile", "-png",
                    pdf, preview.with_suffix(""))
            print(f"Preview: {preview}")
    elif preview_dir is not None:
        print("ADVISORY PNG-only brief. Inspect the existing PNG export.")

    for message in errors:
        print(f"FAIL {message}", file=sys.stderr)
    if errors:
        return 1
    print("PASS Brief and export checks. Review the scientific evidence and the rendered figure.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brief", type=Path, help="figure brief JSON")
    parser.add_argument("--preview-dir", type=Path, help="directory for an optional rendered PDF preview")
    args = parser.parse_args()
    try:
        return audit(args.brief.resolve(), args.preview_dir)
    except (OSError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
