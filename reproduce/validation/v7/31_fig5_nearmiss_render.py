"""Fig. 5b near-miss thumbnail: the typical near-miss domain (30_fig5_outcomes.py) superposed on its nearest CATH S95 domain.

The neighbour comes from the production kNN annotations on Robin (ted_v6/assignments/s95_knn1_d0.26948_len0.60): AF-A0A482X872-F1-model_v4_TED01 ->
4qmhA00, cosine distance 0.289. TM-align superposes the query on the reference using the aligned core (pairs within 5 A); the style follows Fig. 3e
(aligned core opaque, the rest pale and transparent; reference residues more than 8 A from the query hidden). Writes outputs/natcomms_v8/gallery/nearmiss.png and nearmiss_crop.png.

    uv run --frozen --no-sync python analysis/natcomms_v7/31_fig5_nearmiss_render.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/natcomms_v2"))
from fig3_core_renders import aligned_core, sel  # noqa: E402

G = ROOT / "outputs/natcomms_v8/gallery"
QUERY = G / "AF-A0A482X872-F1-model_v4_TED01.pdb"
REF = ROOT / "data/structure-data/pdb_combined_s100_s40nr/4qmhA00.pdb"
NEAR, NEAR_PALE = "#5F6399", "#C9CBE3"  # near-miss colour of Fig. 5a, darkened for the core
GOLD, GOLD_PALE = "#E69F00", "#F5D99A"


def rgb(h: str) -> list[float]:
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def main() -> None:
    q_core, r_core = aligned_core(QUERY, REF)
    print(f"core {len(q_core)} pairs")
    png = G / "nearmiss.png"
    pml = f"""python
from pymol import cmd
cmd.load({str(QUERY)!r}, 'query')
cmd.load({str(REF)!r}, 'ref')
cmd.remove('solvent or hetatm or hydro')
cmd.select('qcore', {sel('query', q_core)!r})
cmd.select('rcore', {sel('ref', r_core)!r})
cmd.pair_fit('qcore and name CA', 'rcore and name CA')
cmd.hide('everything', 'all')
cmd.show('cartoon', 'query or ref')
cmd.set_color('qc', {rgb(NEAR)}); cmd.set_color('qp', {rgb(NEAR_PALE)})
cmd.set_color('rc', {rgb(GOLD)}); cmd.set_color('rp', {rgb(GOLD_PALE)})
cmd.color('qp', 'query'); cmd.color('rp', 'ref')
cmd.color('qc', 'qcore'); cmd.color('rc', 'rcore')
cmd.set('cartoon_transparency', 0.7, 'ref and not rcore')
cmd.set('cartoon_transparency', 0.35, 'rcore')
for k, v in (('cartoon_fancy_helices', 1), ('cartoon_smooth_loops', 1), ('cartoon_sampling', 14), ('cartoon_loop_radius', 0.2),
             ('ray_opaque_background', 0), ('ray_trace_mode', 1), ('antialias', 4), ('specular', 0), ('ambient', 0.5), ('ray_trace_fog', 0),
             ('orthoscopic', 1)):
    cmd.set(k, v)
cmd.set('ray_trace_color', [0.25, 0.25, 0.25])
cmd.bg_color('white')
cmd.orient('qcore')
cmd.hide('cartoon', 'ref and not (byres (ref within 8 of query))')
cmd.zoom('query', 3.0)
cmd.png({str(png)!r}, width=900, height=900, dpi=300, ray=1)
cmd.quit()
python end
"""
    script = G / "nearmiss.pml"
    script.write_text(pml)
    subprocess.run(["pymol", "-cq", str(script)], check=True)
    im = Image.open(png).convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    pad = 6
    im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), xs.max() + pad, ys.max() + pad)).save(G / "nearmiss_crop.png")


if __name__ == "__main__":
    main()
