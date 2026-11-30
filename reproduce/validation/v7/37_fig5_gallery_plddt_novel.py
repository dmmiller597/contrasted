"""Fig. 5b gallery, third pass: two tiles re-rendered after review (2026-11-16).

  lowconf  AF-A0A6A6MFA9-F1-model_v4_TED02 (rank 0 of `lowconf` in candidates.tsv; mean pLDDT 62.6, 61% of residues below 70), now coloured by
           per-residue pLDDT with the AlphaFold DB scheme (very high > 90, confident 70-90, low 50-70, very low < 50)
  novel    AF-A0A7W4TPF5-F1-model_v4_TED02, rank 5 of `novel` in candidates.tsv (180 aa, mean pLDDT 91.4), in the candidate-novel-fold colour of
           Fig. 5a (NOVEL in nc8_fig5.py). Chosen after review as the most compact, clearly folded of the eight members closest to the class medians;
           the earlier pick (AF-A0A4S4GVE8-F1-model_v4_TED06) had few packed secondary-structure elements. Model fetched from the TED API.
  nonglob  AF-A0A2W1NQV2-F1-model_v4_TED02, rank 3 of `nonglob` in candidates.tsv (118 aa, 7 SSEs, mean pLDDT 89.2). Chosen after review: of the eight
           members closest to the class medians it combines a high normalised radius of gyration (3.19) and elongation (3.49) with the fewest
           long-range CA contacts (0.85 per residue), i.e. no packed core; the earlier pick (AF-A0A0F6QVC8-F1-model_v4_TED01) was extended but packed.
  nearmiss, foldonly  re-rendered with the CATH reference in plum, the CATH-reference colour of Figs. 3e and 4f (was gold, which Fig. 5a uses for
           ContrasTED superfamilies); same queries, references, superpositions and views as 31_fig5_nearmiss_render.py and 36_fig5_gallery_render.py

Same cartoon style, orientation and crop as 36_fig5_gallery_render.py. Overwrites <key>.png and <key>_crop.png in outputs/natcomms_v8/gallery.

Also re-runs the saved PyMOL script of the group 35 ensemble (analysis/natcomms_v4/fig5_group_overlays.py; Supplementary Fig. 24d) with the novel-fold
colour for Fig. 5g, writing overlay_teal.png and overlay_teal_cropped.png beside the red originals, which are left untouched.

    uv run --frozen --no-sync python analysis/natcomms_v7/37_fig5_gallery_plddt_novel.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gallery36", HERE / "36_fig5_gallery_render.py")
G36 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G36)

G = G36.G
NOVEL = "#00897B"  # keep in step with NOVEL in nc8_fig5.py
PLUM = "#A8327A"  # CATH reference, as REF in analysis/natcomms_v3/nc3_fig3e_renders.py
NOVEL_ID = "AF-A0A7W4TPF5-F1-model_v4_TED02"
NONGLOB_ID = "AF-A0A2W1NQV2-F1-model_v4_TED02"
PLDDT_BANDS = (  # AlphaFold DB colours: (lower bound, upper bound, hex)
    (90, 101, "#0053D6"),
    (70, 90, "#65CBF3"),
    (50, 70, "#FFDB13"),
    (0, 50, "#FF7D45"),
)


def plddt_tile(name: str, pid: str) -> None:
    colours = "\n".join(
        f"cmd.set_color('p{i}', {G36.rgb(h)}); cmd.color('p{i}', 'm and b > {lo - 0.001:.3f} and b < {hi}')" for i, (lo, hi, h) in enumerate(PLDDT_BANDS)
    )
    G36.run_pml(name, f"""cmd.load({str(G / (pid + '.pdb'))!r}, 'm')
cmd.remove('hydro or solvent or hetatm')
cmd.hide('everything'); cmd.dss('m'); cmd.show('cartoon')
{colours}
{G36.STYLE}
cmd.orient('m'); cmd.zoom('m', 1.0)
cmd.png({str(G / (name + '.png'))!r}, width=900, height=900, dpi=300, ray=1)""")


def group_overlay(group: int) -> None:
    """Same view, transparencies and samples as the Supplementary Fig. 24d render; only the colour and output name change."""
    import re
    import subprocess

    from PIL import Image

    folder = G36.ROOT / f"outputs/natcomms_v4/fig5_overlays/group_{group}"
    pml = (folder / "render.pml").read_text()
    pml = re.sub(r"cmd\.set_color\('(c\d+)', \[[^\]]+\]\)", lambda m: f"cmd.set_color('{m.group(1)}', {G36.rgb(NOVEL)})", pml)
    pml = re.sub(r"cmd\.save\([^\n]*\n", "", pml)  # keep the original session file
    pml = pml.replace("overlay.png", "overlay_teal.png")
    script = folder / "render_teal.pml"
    script.write_text(pml)
    subprocess.run(["pymol", "-cq", str(script)], check=True, capture_output=True)
    im = Image.open(folder / "overlay_teal.png").convert("RGBA")
    im.crop(im.getchannel("A").getbbox()).save(folder / "overlay_teal_cropped.png")


def fetch_ted(tid: str) -> None:
    import subprocess

    out = G / f"{tid}.pdb"
    if not out.exists():
        subprocess.run(["curl", "-sf", "-m", "60", "-o", str(out), f"https://ted.cathdb.info/api/v1/files/{tid}.pdb"], check=True)


def main() -> None:
    import json

    plddt_tile("lowconf", "AF-A0A6A6MFA9-F1-model_v4_TED02")
    fetch_ted(NOVEL_ID)
    G36.single("novel", NOVEL_ID, NOVEL)
    fetch_ted(NONGLOB_ID)
    G36.single("nonglob", NONGLOB_ID, "#6B6F76")
    group_overlay(35)
    # CATH references in plum
    _s31 = importlib.util.spec_from_file_location("nearmiss31", HERE / "31_fig5_nearmiss_render.py")
    N31 = importlib.util.module_from_spec(_s31)
    _s31.loader.exec_module(N31)
    N31.GOLD, N31.GOLD_PALE = PLUM, G36.tint(PLUM, 0.6)
    N31.main()
    meta_path = G / "gallery_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["foldonly"] = G36.pair("foldonly", G / "AF-A0A3P8W8R3-F1-model_v4_TED02.pdb", G / "1r29A00.pdb", "#5E8098", ref_col=PLUM)
    meta["novel"] = {"query": NOVEL_ID, "candidates_rank": 5}
    meta["nonglob"] = {"query": NONGLOB_ID, "candidates_rank": 3}
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
