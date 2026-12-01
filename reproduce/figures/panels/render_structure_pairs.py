"""Render structure pairs for the ContrasTED manuscript figures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduce.figures.panels import render_aligned_cores as R  # noqa: E402

QUERY = (14, 140, 140)  # teal: TED query
REF = (168, 50, 122)  # plum: CATH reference
SUFFIX = "_core_alt"


def main() -> None:
    assets = pd.read_csv(R.EX / "examples_assets.tsv", sep="\t").sort_values("rank")
    for r in assets.itertuples(index=False):
        stem = r.png.removesuffix(".png")
        q = R.EX / f"{stem}_query_superposed.pdb"
        ref = R.EX / "ref_pdb" / f"{r.ref}.pdb"
        q_core, r_core = R.aligned_core(q, ref)
        print(f"{stem}: core {len(q_core)} pairs")
        pml = f"""python
from pymol import cmd
cmd.load({str(q)!r}, 'query')
cmd.load({str(ref)!r}, 'ref')
cmd.remove('solvent or hetatm or hydro')
cmd.hide('everything', 'all')
cmd.show('cartoon', 'query or ref')
cmd.set_color('qc', {R.rgb(QUERY)})
cmd.set_color('rc', {R.rgb(REF)})
cmd.select('qcore', {R.sel('query', q_core)!r})
cmd.select('rcore', {R.sel('ref', r_core)!r})
cmd.color('qc', 'query'); cmd.color('rc', 'ref')
cmd.set('cartoon_transparency', 0.0, 'query')
cmd.set('cartoon_transparency', 0.35, 'ref')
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
cmd.orient('qcore or rcore')
cmd.zoom('query or ref', 1.0)
cmd.png({str(R.EX / (stem + SUFFIX + '.png'))!r}, width=1600, height=1280, dpi=300, ray=1)
cmd.quit()
python end
"""
        path = R.EX / f"{stem}{SUFFIX}.pml"
        path.write_text(pml)
        subprocess.run([R.PYMOL, "-cq", str(path)], check=True)


if __name__ == "__main__":
    main()
