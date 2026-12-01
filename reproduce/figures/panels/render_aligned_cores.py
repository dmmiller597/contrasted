"""Render aligned cores for the ContrasTED manuscript figures."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "outputs/analysis/sequence_structure/midnight_zone/examples"
TMALIGN = "/opt/homebrew/bin/TMalign"
PYMOL = "/opt/homebrew/bin/pymol"
NAVY, NAVY_PALE = (69, 75, 135), (196, 199, 224)
GOLD, GOLD_PALE = (233, 160, 14), (246, 222, 170)


def ca_residues(pdb: Path) -> list[tuple[str, str]]:
    """(chain, resi with insertion code) for each CA in file order, as TM-align reads them."""
    out, seen = [], set()
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[16] in " A":
            key = (line[21], line[22:27].strip())
            if key not in seen:
                seen.add(key)
                out.append(key)
        if line.startswith("ENDMDL"):
            break
    return out


def aligned_core(query: Path, ref: Path) -> tuple[list, list]:
    txt = subprocess.run([TMALIGN, str(query), str(ref)], capture_output=True, text=True, check=True).stdout
    lines = txt.rstrip("\n").splitlines()
    i = max(k for k, ln in enumerate(lines) if ln.startswith('(":" denotes'))
    s1, mk, s2 = lines[i + 1], lines[i + 2], lines[i + 3]
    q_res, r_res = ca_residues(query), ca_residues(ref)
    qi = ri = 0
    q_core, r_core = [], []
    for a, m, b in zip(s1, mk, s2, strict=False):
        if a != "-" and b != "-" and m == ":":
            q_core.append(q_res[qi])
            r_core.append(r_res[ri])
        qi += a != "-"
        ri += b != "-"
    assert qi == len(q_res) and ri == len(r_res), (query.name, qi, len(q_res), ri, len(r_res))
    return q_core, r_core


def sel(obj: str, residues: list[tuple[str, str]]) -> str:
    by_chain: dict[str, list[str]] = {}
    for ch, r in residues:
        by_chain.setdefault(ch, []).append(r.replace("-", "\\-"))
    parts = [f"({obj} and chain {ch} and resi {'+'.join(rs)})" if ch.strip() else f"({obj} and resi {'+'.join(rs)})"
             for ch, rs in by_chain.items()]
    return " or ".join(parts) if parts else "none"


def rgb(c):
    return [v / 255 for v in c]


def main() -> None:
    assets = pd.read_csv(EX / "examples_assets.tsv", sep="\t").sort_values("rank")
    for r in assets.itertuples(index=False):
        stem = r.png.removesuffix(".png")
        q = EX / f"{stem}_query_superposed.pdb"
        ref = EX / "ref_pdb" / f"{r.ref}.pdb"
        q_core, r_core = aligned_core(q, ref)
        print(f"{stem}: core {len(q_core)} pairs within 5 A (query {len(ca_residues(q))}, ref {len(ca_residues(ref))})")
        pml = f"""python
from pymol import cmd
cmd.load({str(q)!r}, 'query')
cmd.load({str(ref)!r}, 'ref')
cmd.remove('solvent or hetatm or hydro')
cmd.hide('everything', 'all')
cmd.show('cartoon', 'query or ref')
cmd.set_color('qc', {rgb(NAVY)}); cmd.set_color('qp', {rgb(NAVY_PALE)})
cmd.set_color('rc', {rgb(GOLD)}); cmd.set_color('rp', {rgb(GOLD_PALE)})
cmd.select('qcore', {sel('query', q_core)!r})
cmd.select('rcore', {sel('ref', r_core)!r})
cmd.color('qp', 'query'); cmd.color('rp', 'ref')
cmd.color('qc', 'qcore'); cmd.color('rc', 'rcore')
cmd.set('cartoon_transparency', 0.55, 'ref and not rcore')
cmd.set('cartoon_transparency', 0.15, 'rcore')
cmd.set('cartoon_fancy_helices', 1)
cmd.set('cartoon_smooth_loops', 1)
cmd.set('cartoon_sampling', 14)
cmd.set('cartoon_loop_radius', 0.18)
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
cmd.png({str(EX / (stem + '_core.png'))!r}, width=1600, height=1280, dpi=300, ray=1)
cmd.quit()
python end
"""
        path = EX / f"{stem}_core.pml"
        path.write_text(pml)
        subprocess.run([PYMOL, "-cq", str(path)], check=True)


if __name__ == "__main__":
    main()
