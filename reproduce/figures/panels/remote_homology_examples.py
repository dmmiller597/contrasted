"""Remote homology examples for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reproduce.figures.panels import alignment_metrics as ml  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "outputs/analysis/sequence_structure/midnight_zone"
E = M / "examples"
TMALIGN = "/opt/homebrew/bin/TMalign"
PYMOL = "/opt/homebrew/bin/pymol"
RED = (189, 49, 6)
GREY = (201, 204, 209)


def read_fasta(path: Path, wanted: set[str]) -> dict[str, str]:
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0].removesuffix(".pdb")
            name = name if name in wanted else None
            if name:
                out[name] = ""
        elif name:
            out[name] += line.strip()
    return out


def cut_domain(model: Path, chopping: str, out: Path) -> None:
    """Keep ATOM records whose residue number lies in the TED chopping segments (e.g. '2-30_83-379')."""
    segs = [tuple(int(x) for x in s.split("-")) for s in chopping.split("_")]
    keep = [
        line
        for line in model.read_text().splitlines()
        if line.startswith("ATOM") and any(a <= int(line[22:26]) <= b for a, b in segs)
    ]
    out.write_text("\n".join(keep + ["TER", "END"]) + "\n")


def read_matrix(path: Path) -> tuple[list[float], list[list[float]]]:
    """Translation t and rotation U from TM-align -m output (rows 'm t[m] U[m][0] U[m][1] U[m][2]')."""
    t, u = [], []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) == 5 and f[0] in {"0", "1", "2"}:
            t.append(float(f[1]))
            u.append([float(x) for x in f[2:]])
    if len(t) != 3:
        raise RuntimeError(f"could not read the rotation matrix in {path}")
    return t, u


def transform_pdb(text: str, tu: tuple[list[float], list[list[float]]]) -> str:
    t, u = tu
    out = []
    for line in text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            nx, ny, nz = (t[m] + u[m][0] * x + u[m][1] * y + u[m][2] * z for m in range(3))
            line = f"{line[:30]}{nx:8.3f}{ny:8.3f}{nz:8.3f}{line[54:]}"
        out.append(line)
    return "\n".join(out) + "\n"


def gapped_states(aln: str, states: str, index_map: list[int]) -> str:
    """Replace each residue of a TM-align alignment line by its mapped per-residue state."""
    out, k = [], 0
    for c in aln:
        if c == "-":
            out.append("-")
        else:
            out.append(states[index_map[k]])
            k += 1
    return "".join(out)


def pymol_script(query_pdb: Path, ref_pdb: Path, png: Path, pse: Path) -> str:
    return f"""python
from pymol import cmd
cmd.load({str(query_pdb)!r}, 'query')
cmd.load({str(ref_pdb)!r}, 'ref')
cmd.remove('solvent or hetatm')
cmd.hide('everything', 'all')
cmd.show('cartoon', 'query or ref')
cmd.set_color('q_red', [{RED[0]}/255.0, {RED[1]}/255.0, {RED[2]}/255.0])
cmd.set_color('r_grey', [{GREY[0]}/255.0, {GREY[1]}/255.0, {GREY[2]}/255.0])
cmd.color('r_grey', 'ref')
cmd.color('q_red', 'query')
cmd.set('cartoon_transparency', 0.25, 'ref')
cmd.set('cartoon_fancy_helices', 1)
cmd.set('cartoon_smooth_loops', 1)
cmd.set('cartoon_sampling', 14)
cmd.bg_color('white')
cmd.set('ray_opaque_background', 0)
cmd.set('ray_trace_mode', 1)
cmd.set('ray_trace_color', [0.25, 0.25, 0.25])
cmd.set('antialias', 4)
cmd.set('specular', 0)
cmd.set('ambient', 0.5)
cmd.set('ray_trace_fog', 0)
cmd.set('orthoscopic', 1)
cmd.orient('query or ref')
cmd.zoom('query or ref', 2.0)
cmd.save({str(pse)!r})
cmd.png({str(png)!r}, width=1600, height=1280, dpi=300, ray=1)
cmd.quit()
python end
"""


def main() -> None:
    ex = pd.read_csv(M / "examples.tsv", sep="\t", dtype=str, keep_default_na=False)
    wanted = set(ex["domain"]) | set(ex["contrasted_neighbor"])
    ted_aa = read_fasta(E / "seq/ted_aa.fasta", wanted)
    ted_3di = read_fasta(E / "seq/ted_3di.fasta", wanted)
    cath_aa = read_fasta(E / "seq/cath_aa.fasta", wanted)
    cath_3di = read_fasta(E / "seq/cath_3di.fasta", wanted)
    rows = []
    for rank, r in enumerate(ex.itertuples(index=False), start=1):
        dom, ref = r.domain, r.contrasted_neighbor
        acc = dom.split("-F1-")[0]
        stem = E / f"{rank:02d}_{dom.removeprefix('AF-').replace('-F1-model_v4_', '_')}__{ref}"
        qpdb = stem.with_name(stem.name + "_query.pdb")
        cut_domain(E / f"afdb_v4/{acc}-F1-model_v4.pdb", r.chopping, qpdb)
        refpdb = E / f"ref_pdb/{ref}.pdb"
        matrix = stem.with_name(stem.name + "_matrix.txt")
        out = subprocess.run([TMALIGN, str(qpdb), str(refpdb), "-m", str(matrix)],
                             capture_output=True, text=True, check=True).stdout
        t = ml.parse_tmalign(out)
        s1, s2 = ml.ungapped(t.aln1), ml.ungapped(t.aln2)
        qmap = ml.subsequence_map(s1, ted_aa[dom])
        tmap = ml.subsequence_map(s2, cath_aa[ref])
        if qmap is None or tmap is None:
            raise RuntimeError(f"residue map failed for {dom} / {ref}")
        q3 = gapped_states(t.aln1, ted_3di[dom], qmap)
        t3 = gapped_states(t.aln2, cath_3di[ref], tmap)
        pairs = ml.aligned_pairs(t.aln1, t.aln2)
        di3, n3 = ml.state_identity(q3.replace("-", ""), t3.replace("-", ""), pairs)
        aa_tm = sum(s1[i] == s2[j] for i, j in pairs) / min(t.len1, t.len2)
        aa_sw = ml.aa_identity_over_shorter(s1, s2)
        # superposed query: apply TM-align's rotation (x' = t + U x) to every query atom
        sup_query = stem.with_name(stem.name + "_query_superposed.pdb")
        sup_query.write_text(transform_pdb(qpdb.read_text(), read_matrix(matrix)))
        png, pse, pml = (stem.with_suffix(s) for s in (".png", ".pse", ".pml"))
        pml.write_text(pymol_script(sup_query, refpdb, png, pse))
        subprocess.run([PYMOL, "-cq", str(pml)], check=True, capture_output=True)
        source = {
            "query": dom,
            "target": ref,
            "cath_h": r.contrasted_h,
            "stratum": r._asdict().get("class", ""),
            "ted_v1_state": r.v1_state,
            "ted_v11_state": r.v11_state,
            "contrasted_cosine_distance": float(r.distance),
            "foldseek_h_level_pass": False,
            "foldseek_neighbor": r.foldseek_neighbor,
            "foldseek_evalue": r.evalue,
            "mean_plddt": float(r.plddt),
            "gene3d_status": r.g3d_status,
            "tmalign": {"tm_query": t.tm1, "tm_target": t.tm2, "aligned_residues": t.lali, "rmsd_angstrom": t.rmsd,
                        "query_length": t.len1, "target_length": t.len2},
            "alignment": {"qaln": t.aln1, "taln": t.aln2, "q_3di_aln": q3, "t_3di_aln": t3},
            "sequence_identity_over_shorter": aa_sw,
            "tmalign_identity_over_shorter": aa_tm,
            "three_di_identity": di3,
            "three_di_paired_columns": n3,
            "selection": r.example_source,
            "definitions": {
                "sequence_identity_over_shorter": "Smith-Waterman BLOSUM62 (-11/-1) identities / shorter domain length.",
                "three_di_identity": "Identical Foldseek 3Di states over residue pairs aligned by TM-align.",
                "alignment": "TM-align (default) structural alignment; 3Di strings placed on it residue by residue.",
            },
            "render_png": str(png.relative_to(ROOT)),
            "superposed_query_pdb": str(sup_query.relative_to(ROOT)),
            "reference_pdb": str(refpdb.relative_to(ROOT)),
        }
        stem.with_name(stem.name + "_source.json").write_text(json.dumps(source, indent=1))
        rows.append({"rank": rank, "domain": dom, "ref": ref, "cath_h": r.contrasted_h, "d": float(r.distance),
                     "qtm": t.tm1, "ttm": t.tm2, "lali": t.lali, "rmsd": t.rmsd, "aa_sw_shorter": aa_sw,
                     "aa_tmalign_shorter": aa_tm, "di3_id": di3, "plddt": float(r.plddt), "png": png.name})
    res = pd.DataFrame(rows)
    res.to_csv(E / "examples_assets.tsv", sep="\t", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
