"""Render Human ESCO2 (AF-Q56NI9-F1-model_v4_TED02) superposed on yeast Hat1 GNAT core (PDB 1BOB)
with acetyl-CoA placed by superposition of human ESCO1 (PDB 4MXE) in the exact nc7/nc11 Fig. 4 PyMOL style:
  - Query (Human ESCO2): teal #178f92 (Trp539 pathogenic variant sticks in deep red #bd3106)
  - Remote superfamily relative (Yeast Hat1 GNAT core, resi 138-314): plum #b86092 (translucent)
  - Ligand (Acetyl-CoA from human ESCO1 PDB 4MXE): dark navy #262d42 (heteroatoms N blue, O red, P orange, S yellow)

Outputs: outputs/analysis/superfamily_validation/human_variants/renders/{esco2_full_crop.png, esco2_zoom_crop.png, esco2_zoom_px.json}

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python reproduce/figures/render_esco2.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
STRUCT = ROOT / "outputs/analysis/superfamily_validation/human_variants/struct"
OUT = ROOT / "outputs/analysis/superfamily_validation/human_variants/renders"
OUT.mkdir(parents=True, exist_ok=True)
PYMOL = "/opt/homebrew/bin/pymol"

FULL_PML = f"""python
from pymol import cmd
S = '{STRUCT}/'
O = '{OUT}/'
cmd.load(S + 'esco2_ted02.pdb', 'esco2')
cmd.load(S + '1BOB.pdb', 'hat_raw')
cmd.load(S + '4MXE.pdb', 'esco1')
cmd.remove('hydro')

# Superpose both references onto ESCO2
cmd.super('esco1 and chain A and name CA', 'esco2 and name CA')
cmd.super('hat_raw and chain A and resi 138-314 and name CA', 'esco2 and name CA')

# Extract clean Hat1 GNAT core domain and ESCO1 acetyl-CoA ligand
cmd.create('hat', 'hat_raw and chain A and polymer and resi 138-314')
cmd.create('accoa', 'esco1 and chain A and resn ACO')
cmd.delete('hat_raw')
cmd.delete('esco1')

cmd.hide('everything', 'all')
cmd.dss('all')
cmd.show('cartoon', 'esco2 or hat')

# Colours matching nc7/nc11 Fig. 4 (teal query, plum reference, navy ligand, red pathogenic variant)
cmd.set_color('qc', [23/255, 143/255, 146/255])    # #178f92 TEAL
cmd.set_color('rc', [184/255, 96/255, 146/255])    # #b86092 PLUM
cmd.set_color('var', [189/255, 49/255, 6/255])     # #bd3106 RED (pathogenic variant)
cmd.set_color('lig', [38/255, 45/255, 66/255])     # #262d42 LIGAND
cmd.set_color('nb', [0.20, 0.42, 0.86])
cmd.set_color('or', [0.86, 0.20, 0.16])
cmd.set_color('po', [0.96, 0.56, 0.12])
cmd.set_color('sy', [0.88, 0.72, 0.12])

cmd.color('qc', 'esco2')
cmd.color('rc', 'hat')
cmd.set('cartoon_transparency', 0.0, 'esco2')
cmd.set('cartoon_transparency', 0.50, 'hat')

# Show Trp539 and Acetyl-CoA sticks on full view
cmd.select('w539', 'esco2 and resi 539 and (sidechain or name CA)')
cmd.show('sticks', 'w539 or accoa')
cmd.set('stick_radius', 0.28)
cmd.color('var', 'w539')
cmd.color('nb', 'w539 and elem N')
cmd.color('lig', 'accoa')
cmd.color('nb', 'accoa and elem N')
cmd.color('or', 'accoa and elem O')
cmd.color('po', 'accoa and elem P')
cmd.color('sy', 'accoa and elem S')

cmd.set('cartoon_fancy_helices', 1)
cmd.set('cartoon_rect_width', 0.28)
cmd.set('cartoon_oval_width', 0.22)
cmd.set('cartoon_smooth_loops', 1)
cmd.set('cartoon_sampling', 14)
cmd.set('cartoon_loop_radius', 0.22)
cmd.bg_color('white')
cmd.set('ray_opaque_background', 0)
cmd.set('ray_trace_mode', 1)
cmd.set('ray_trace_color', [0.25, 0.25, 0.25])
cmd.set('antialias', 4)
cmd.set('specular', 0)
cmd.set('ambient', 0.5)
cmd.set('ray_trace_fog', 0)
cmd.set('orthoscopic', 1)

# Orient so the beta-sheet cleft, Trp539, and Acetyl-CoA face the viewer cleanly
cmd.orient('esco2')
cmd.turn('y', 25)
cmd.turn('x', -15)
cmd.zoom('esco2 or hat or accoa', 1.2)
cmd.png(O + 'esco2_full.png', width=1600, height=1300, dpi=300, ray=1)
cmd.quit()
python end
"""

ZOOM_PML = f"""python
from pymol import cmd
import json
S = '{STRUCT}/'
O = '{OUT}/'
cmd.load(S + 'esco2_ted02.pdb', 'esco2')
cmd.load(S + '1BOB.pdb', 'hat_raw')
cmd.load(S + '4MXE.pdb', 'esco1')
cmd.remove('hydro')

cmd.super('esco1 and chain A and name CA', 'esco2 and name CA')
cmd.super('hat_raw and chain A and resi 138-314 and name CA', 'esco2 and name CA')

cmd.create('hat', 'hat_raw and chain A and polymer and resi 138-314')
cmd.create('accoa', 'esco1 and chain A and resn ACO')
cmd.delete('hat_raw')
cmd.delete('esco1')

cmd.hide('everything', 'all')
cmd.set_color('qc', [23/255, 143/255, 146/255])
cmd.set_color('qd', [15/255, 102/255, 105/255])
cmd.set_color('rc', [184/255, 96/255, 146/255])
cmd.set_color('rd', [132/255, 58/255, 101/255])
cmd.set_color('var', [189/255, 49/255, 6/255])
cmd.set_color('lig', [38/255, 45/255, 66/255])
cmd.set_color('nb', [0.20, 0.42, 0.86])
cmd.set_color('or', [0.86, 0.20, 0.16])
cmd.set_color('po', [0.96, 0.56, 0.12])
cmd.set_color('sy', [0.88, 0.72, 0.12])

# Show local Motif-A beta4-alpha3 CoA-binding loop in both ESCO2 and Hat1
seg_q = 'esco2 and resi 533-556'
seg_r = 'hat and resi 215-238'
cmd.show('cartoon', seg_q + ' or ' + seg_r)
cmd.cartoon('loop', seg_q + ' or ' + seg_r)
cmd.set('cartoon_loop_radius', 0.24)
cmd.set('cartoon_smooth_loops', 1)
cmd.set('cartoon_sampling', 20)
cmd.color('qc', 'esco2')
cmd.color('rc', 'hat')
cmd.set('cartoon_transparency', 0.30, 'esco2')
cmd.set('cartoon_transparency', 0.65, 'hat')

# Sticks: ESCO2 Trp539 (pathogenic, bold red), Hat1 Leu221 (aligned CoA-binding position, translucent plum), Acetyl-CoA (navy)
cmd.select('w539', 'esco2 and resi 539 and (sidechain or name CA)')
cmd.select('l221', 'hat and resi 221 and (sidechain or name CA)')
cmd.show('sticks', 'w539 or l221 or accoa')
cmd.set('stick_radius', 0.30)
cmd.set('stick_radius', 0.19, 'l221')
cmd.set('stick_transparency', 0.40, 'l221')
cmd.color('var', 'w539')
cmd.color('nb', 'w539 and elem N')
cmd.color('rd', 'l221')
cmd.color('lig', 'accoa')
cmd.color('nb', 'accoa and elem N')
cmd.color('or', 'accoa and elem O')
cmd.color('po', 'accoa and elem P')
cmd.color('sy', 'accoa and elem S')

# Distance dash: Trp539 CD1 to Acetyl-CoA C6P (4.2 A)
cmd.distance('d_w539', 'esco2 and resi 539 and name CD1', 'accoa and name C6P')
cmd.hide('labels')
cmd.set('dash_color', [0.15, 0.15, 0.15])
cmd.set('dash_radius', 0.06)
cmd.set('dash_gap', 0.35)
cmd.set('dash_length', 0.25)

cmd.bg_color('white')
cmd.set('ray_opaque_background', 0)
cmd.set('ray_trace_mode', 1)
cmd.set('ray_trace_gain', 0.6)
cmd.set('ray_trace_color', [0.2, 0.2, 0.2])
cmd.set('antialias', 4)
cmd.set('specular', 0.15)
cmd.set('ambient', 0.45)
cmd.set('direct', 0.6)
cmd.set('ray_shadows', 0)
cmd.set('orthoscopic', 1)

cmd.orient('w539 or accoa')
cmd.turn('x', 20)
cmd.turn('y', -20)
cmd.zoom('w539 or l221 or accoa or (' + seg_q + ')', 1.5)
cmd.png(O + 'esco2_zoom.png', width=1300, height=1100, dpi=300, ray=1)

# Record 3D coordinates and camera view for exact pixel projection
out = {{
    'w539': cmd.get_coords('esco2 and resi 539 and sidechain').mean(0).tolist(),
    'l221': cmd.get_coords('hat and resi 221 and sidechain').mean(0).tolist(),
    'accoa': cmd.get_coords('accoa').mean(0).tolist(),
    'dash_mid': (0.5 * (cmd.get_coords('esco2 and resi 539 and name CD1')[0] + cmd.get_coords('accoa and name C6P')[0])).tolist(),
}}
json.dump({{'view': list(cmd.get_view()), 'ca': out, 'raw_size': [1300, 1100]}}, open(O + 'esco2_zoom_coords.json', 'w'))
cmd.quit()
python end
"""


def project_ortho(pt: np.ndarray, view: list[float], w: int, h: int) -> tuple[float, float]:
    """Exact PyMOL orthoscopic world->pixel projection from get_view()."""
    R = np.array(view[:9], dtype=float).reshape(3, 3)  # PyMOL stores columns of camera basis in row-major
    t = np.array(view[9:12], dtype=float)
    origin = np.array(view[12:15], dtype=float)
    # Transform point to camera coordinates: p_cam = R.T @ (pt - origin) + t
    p_cam = R.T @ (pt - origin) + t
    # Orthoscopic half-height in world units = |t[2]| * tan(fov/2), default PyMOL fov = 20 deg
    half_h = abs(t[2]) * np.tan(np.radians(10.0))
    half_w = half_h * (w / h)
    px = (p_cam[0] / half_w + 1.0) * 0.5 * w
    py = (1.0 - p_cam[1] / half_h) * 0.5 * h
    return float(px), float(py)


def main() -> None:
    (OUT / "render_esco2_full.pml").write_text(FULL_PML)
    (OUT / "render_esco2_zoom.pml").write_text(ZOOM_PML)
    subprocess.run([PYMOL, "-cq", str(OUT / "render_esco2_full.pml")], check=True)
    subprocess.run([PYMOL, "-cq", str(OUT / "render_esco2_zoom.pml")], check=True)

    # Crop tight on full, padded by 25 px on zoom
    im_f = Image.open(OUT / "esco2_full.png")
    bbf = im_f.getchannel("A").getbbox()
    im_f.crop(bbf).save(OUT / "esco2_full_crop.png")
    print("esco2_full_crop:", im_f.crop(bbf).size, "bbox:", bbf)

    im_z = Image.open(OUT / "esco2_zoom.png")
    x0, y0, x1, y1 = im_z.getchannel("A").getbbox()
    pad = 25
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(im_z.width, x1 + pad), min(im_z.height, y1 + pad)
    cz = im_z.crop((x0, y0, x1, y1))
    cz.save(OUT / "esco2_zoom_crop.png")
    print("esco2_zoom_crop:", cz.size, "bbox:", (x0, y0, x1, y1))

    meta = json.loads((OUT / "esco2_zoom_coords.json").read_text())
    px_map = {}
    for k, xyz in meta["ca"].items():
        px, py = project_ortho(np.array(xyz), meta["view"], meta["raw_size"][0], meta["raw_size"][1])
        px_map[k] = [px - x0, py - y0]
    json.dump({"size": [cz.width, cz.height], "px": px_map}, open(OUT / "esco2_zoom_px.json", "w"), indent=1)
    print("px anchors:", px_map)


if __name__ == "__main__":
    main()
