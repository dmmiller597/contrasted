"""PyMOL rendering helpers: a fixed view to a PNG plus pixel positions for labels.

Run render scripts with a Python that can import pymol (e.g. Homebrew's python3), not
``pymol -cq script.py`` (PyMOL's runner breaks ``__file__``). Needs only pymol and numpy:

    python3 examples/case-study/render_structures.py

The figs package imports matplotlib, which PyMOL's Python may lack, so a render script
puts the figs/ folder on sys.path and imports this module (and ``colors``, ``residues``)
on its own:

    sys.path.insert(0, os.environ.get("FIGS_CODE") or "<repo>/figs")
    from render import ray_with_anchors, start
    start()                                   # launch PyMOL headless, apply house_look()
    ray_with_anchors("renders/zoom", 1600, 1200, {"glu35": "hen and resi 35 and name CD"})

writes renders/zoom.png and renders/zoom_px.json ({"size": [w, h], "px": {key: [x, y]}}).
In the figure script, ``figs.layout.load_render`` crops to the molecule and maps
the anchors to mm so labels and leaders follow the atoms. Keep all labels in
matplotlib (editable text); never label inside PyMOL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pymol
from pymol import cmd


def start(bg_transparent: bool = True) -> None:
    """Launch PyMOL without a window and apply ``house_look``; call once at the top of a render script."""
    pymol.finish_launching(["pymol", "-cq"])
    house_look(bg_transparent)


def house_look(bg_transparent: bool = True) -> None:
    """Flat, light, outline-free cartoon look that sits well beside 2D plots."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0 if bg_transparent else 1)
    cmd.set("ray_trace_mode", 0)
    cmd.set("antialias", 2)
    cmd.set("ambient", 0.45)
    cmd.set("direct", 0.55)
    cmd.set("specular", 0.08)
    cmd.set("shininess", 10)
    cmd.set("reflect", 0.3)
    cmd.set("spec_count", 1)
    cmd.set("depth_cue", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_transparency", 0)
    cmd.set("stick_radius", 0.2)
    cmd.set("orthoscopic", 1)


def project(selection: str, width: int, height: int) -> tuple[float, float]:
    """Pixel (x, y from the top-left) of a selection's centroid in the current view."""
    xyz = cmd.get_coords(selection)
    if xyz is None:
        raise ValueError(f"empty selection: {selection}")
    v = cmd.get_view()
    rot = np.array(v[0:9]).reshape(3, 3)  # model -> camera rotation (PyMOL column-major)
    cam = np.array(v[9:12])
    origin = np.array(v[12:15])
    p = (xyz.mean(axis=0) - origin) @ rot + cam
    fov = math.radians(float(cmd.get("field_of_view")))
    depth = -cam[2] if cmd.get_setting_boolean("orthoscopic") else -p[2]
    half_h = depth * math.tan(fov / 2)
    half_w = half_h * width / height
    return (p[0] / half_w + 1) / 2 * width, (1 - p[1] / half_h) / 2 * height


def ray_with_anchors(stem: str | Path, width: int, height: int, anchors: dict[str, str]) -> dict:
    """Ray-trace the current view to stem.png and record anchor pixels in stem_px.json."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    cmd.viewport(width, height)
    px = {k: [round(c, 1) for c in project(sel, width, height)] for k, sel in anchors.items()}
    cmd.png(str(stem.with_suffix(".png")), width=width, height=height, ray=1)
    meta = {"size": [width, height], "px": px, "view": list(cmd.get_view())}
    stem.with_name(stem.name + "_px.json").write_text(json.dumps(meta, indent=1))
    return meta


def protein_card(stem, entries, colours, coordinate_dir):
    """Render one or two (accession, chain) entries and return Cα alignment columns."""
    if not 1 <= len(entries) <= 2:
        raise ValueError("a structure card needs one or two PDB entries")
    cmd.delete("all")
    cmd.set("state", 1)
    records = []
    for i, ((accession, chain), colour) in enumerate(zip(entries, colours, strict=True)):
        obj = f"protein_{i}"
        local = Path(coordinate_dir) / f"{accession.upper()}.pdb"
        if local.exists():
            cmd.load(str(local), obj)
        else:
            cmd.fetch(accession.lower(), obj, type="pdb", path=str(coordinate_dir))
        cmd.remove(f"{obj} and not (polymer.protein and chain {chain} and alt ''+A)")
        atoms = cmd.get_model(f"{obj} and name CA", state=1).atom
        if not atoms:
            raise ValueError(f"No Cα atoms for {accession} chain {chain}")
        records.append({a.index: {"resi": a.resi, "aa": a.resn} for a in atoms})
        cmd.show("cartoon", obj)
        cmd.color("0x" + colour.lstrip("#"), obj)

    result = {"entries": entries}
    if len(entries) == 2:
        mobile, target = "protein_1 and name CA", "protein_0 and name CA"
        rmsd, n, *_ = cmd.align(mobile, target, cycles=0, mobile_state=1, target_state=1, object="pairs")
        cmd.set("cartoon_transparency", 0.38, "protein_1")
        columns, last = [], [-1, -1]
        atoms = [list(group) for group in records]
        offsets = [{index: offset for offset, index in enumerate(group)} for group in atoms]
        for group in cmd.get_raw_alignment("pairs"):
            paired = dict(group)
            positions = [offsets[i][paired[f"protein_{i}"]] for i in range(2)]
            for i, position in enumerate(positions):
                for j in range(last[i] + 1, position):
                    column = [None, None]
                    column[i] = records[i][atoms[i][j]]
                    columns.append(column)
            columns.append([records[i][atoms[i][position]] for i, position in enumerate(positions)])
            last = positions
        for i, indices in enumerate(atoms):
            for index in indices[last[i] + 1:]:
                column = [None, None]
                column[i] = records[i][index]
                columns.append(column)
        result.update(rmsd=round(rmsd, 3), aligned_ca=n, columns=columns)
    cmd.orient()
    cmd.turn("x", -15)
    cmd.turn("y", 20)
    cmd.zoom(complete=1, buffer=2)
    ray_with_anchors(stem, 1050, 1050, {})
    return result
