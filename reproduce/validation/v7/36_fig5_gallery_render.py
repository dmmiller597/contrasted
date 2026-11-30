"""Fig. 5b gallery, second pass: renders for the tiles changed after review (examples from 30_fig5_outcomes.py and 35_fig5_gallery_candidates.py).

  nonglob    AF-A0A0F6QVC8-F1-model_v4_TED01, the 30_fig5_outcomes.py pick for the low-confidence/non-globular outcome (bucket 10, fails globularity)
  lowconf    AF-A0A6A6MFA9-F1-model_v4_TED02, rank 0 of `lowconf` in candidates.tsv (bucket 11, mean pLDDT 62.6); residues with pLDDT < 70 drawn in a lighter tint
  foldonly   AF-A0A3P8W8R3-F1-model_v4_TED02 superposed on 1r29A00 (CATH 3.30.710.10, BCL6 BTB domain), the best CATH S40 hit by query TM-score in an
             exhaustive Foldseek search with TM-align alignment
  match      AF-A0A120JVT5-F1-model_v4_TED01, rank 0 of `match_pdb` (its own pass-2 representative), superposed on its best PDB hit (3c5i chain C, Plasmodium knowlesi choline kinase; drawn grey, not gold, because it is not a CATH domain)
The near miss is rendered by 31_fig5_nearmiss_render.py; short and novel keep the render.py images. Superpositions follow Fig. 3e (aligned core opaque,
the rest pale; reference residues more than 8 A from the query hidden). Writes <key>.png, <key>_crop.png and gallery_meta.json (TM-scores) in
outputs/natcomms_v8/gallery.

    uv run --frozen --no-sync python analysis/natcomms_v7/36_fig5_gallery_render.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/natcomms_v2"))
from fig3_core_renders import aligned_core, sel  # noqa: E402

G = ROOT / "outputs/natcomms_v8/gallery"
GOLD, GOLD_PALE = "#E69F00", "#F5D99A"
STYLE = """for k, v in (('cartoon_fancy_helices', 1), ('cartoon_smooth_loops', 1), ('cartoon_sampling', 14), ('cartoon_loop_radius', 0.2),
             ('ray_opaque_background', 0), ('ray_trace_mode', 1), ('antialias', 4), ('specular', 0), ('ambient', 0.5), ('ray_trace_fog', 0),
             ('orthoscopic', 1)):
    cmd.set(k, v)
cmd.set('ray_trace_color', [0.25, 0.25, 0.25])
cmd.bg_color('white')"""


def rgb(h: str) -> list[float]:
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def tint(h: str, f: float) -> str:
    c = np.array(rgb(h))
    return "#" + "".join(f"{int(round(255 * v)):02X}" for v in c + (1 - c) * f)


def run_pml(name: str, body: str) -> None:
    script = G / f"{name}.pml"
    script.write_text(f"python\nfrom pymol import cmd\n{body}\ncmd.quit()\npython end\n")
    subprocess.run(["pymol", "-cq", str(script)], check=True)
    im = Image.open(G / f"{name}.png").convert("RGBA")
    ys, xs = np.nonzero(np.asarray(im)[..., 3] > 8)
    pad = 6
    im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), xs.max() + pad, ys.max() + pad)).save(G / f"{name}_crop.png")


def tmalign(q: Path, r: Path) -> tuple[float, float]:
    txt = subprocess.run(["TMalign", str(q), str(r)], capture_output=True, text=True, check=True).stdout
    tms = [float(x) for x in re.findall(r"TM-score= ([0-9.]+)", txt)]
    return tms[0], tms[1]


def single(name: str, pid: str, col: str, pale_below: float | None = None) -> None:
    pale = tint(col, 0.5)
    extra = ""
    if pale_below is not None:
        extra = f"cmd.set_color('cp', {rgb(pale)}); cmd.color('cp', 'm and b < {pale_below}'); cmd.set('cartoon_transparency', 0.15, 'm and b < {pale_below}')"
    run_pml(name, f"""cmd.load({str(G / (pid + '.pdb'))!r}, 'm')
cmd.remove('hydro or solvent or hetatm')
cmd.hide('everything'); cmd.dss('m'); cmd.show('cartoon')
cmd.set_color('c1', {rgb(col)}); cmd.color('c1', 'm')
{extra}
{STYLE}
cmd.orient('m'); cmd.zoom('m', 1.0)
cmd.png({str(G / (name + '.png'))!r}, width=900, height=900, dpi=300, ray=1)""")


def pair(name: str, query: Path, ref: Path, col: str, ref_col: str = GOLD) -> dict:
    q_core, r_core = aligned_core(query, ref)
    tq, tr = tmalign(query, ref)
    run_pml(name, f"""cmd.load({str(query)!r}, 'query')
cmd.load({str(ref)!r}, 'ref')
cmd.remove('solvent or hetatm or hydro')
cmd.select('qcore', {sel('query', q_core)!r})
cmd.select('rcore', {sel('ref', r_core)!r})
cmd.pair_fit('qcore and name CA', 'rcore and name CA')
cmd.hide('everything', 'all')
cmd.dss('query or ref')
cmd.show('cartoon', 'query or ref')
cmd.set_color('qc', {rgb(col)}); cmd.set_color('qp', {rgb(tint(col, 0.7))})
cmd.set_color('rc', {rgb(ref_col)}); cmd.set_color('rp', {rgb(tint(ref_col, 0.6))})
cmd.color('qp', 'query'); cmd.color('rp', 'ref')
cmd.color('qc', 'qcore'); cmd.color('rc', 'rcore')
cmd.set('cartoon_transparency', 0.7, 'ref and not rcore')
cmd.set('cartoon_transparency', 0.35, 'rcore')
cmd.hide('cartoon', 'ref and not (byres (ref within 8 of query))')
{STYLE}
cmd.orient('qcore')
cmd.zoom('query', 3.0)
cmd.png({str(G / (name + '.png'))!r}, width=900, height=900, dpi=300, ray=1)""")
    return {"query": query.stem, "ref": ref.stem, "core_pairs": len(q_core), "tm_query": round(tq, 3), "tm_ref": round(tr, 3)}


def pdb_chain(cif: Path, chain: str) -> Path:
    out = G / f"{cif.stem}{chain}.pdb"
    script = G / f"{cif.stem}{chain}_extract.pml"
    script.write_text(f"python\nfrom pymol import cmd\ncmd.load({str(cif)!r}, 'ent')\ncmd.remove('not (polymer.protein and chain {chain})')\n"
                      f"cmd.remove(\"not alt ''+A\")\ncmd.alter('all', \"alt=''\")\ncmd.save({str(out)!r}, 'ent')\npython end\n")
    subprocess.run(["pymol", "-cq", str(script)], check=True)
    return out


def main() -> None:
    meta = {}
    single("nonglob", "AF-A0A0F6QVC8-F1-model_v4_TED01", "#6B6F76")
    single("lowconf", "AF-A0A6A6MFA9-F1-model_v4_TED02", "#6B6F76", pale_below=70)
    meta["foldonly"] = pair("foldonly", G / "AF-A0A3P8W8R3-F1-model_v4_TED02.pdb", G / "1r29A00.pdb", "#5E8098")
    meta["match"] = pair("match", G / "AF-A0A120JVT5-F1-model_v4_TED01.pdb", pdb_chain(G / "pdb/3c5i.cif", "C"), "#8C7350", ref_col="#7A7E86")
    tq, tr = tmalign(G / "AF-A0A482X872-F1-model_v4_TED01.pdb", ROOT / "data/structure-data/pdb_combined_s100_s40nr/4qmhA00.pdb")
    meta["nearmiss"] = {"query": "AF-A0A482X872-F1-model_v4_TED01", "ref": "4qmhA00", "tm_query": round(tq, 3), "tm_ref": round(tr, 3)}
    (G / "gallery_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
