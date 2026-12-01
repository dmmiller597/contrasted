"""E6: Figure 3e candidates with no HomCheck Foldseek call (explicitly POST HOC, illustrative).

Question: among the existing random `co_tonly` sample (ContrasTED-only superfamily call on a TED domain left
at topology level), are there domains for which HomCheck's Foldseek arm made no call at all, sequence identity to
the CATH neighbour is < 20%, exact TM-align supports the relationship, and Gene3D confirms the superfamily?

Stages (run in order):
  select  : eligibility cascade, declared rule, eligible.tsv, candidates.tsv  (pure pandas on pairs_annotated.tsv)
  verify  : fetch TED/CATH structures, recompute TM-align / Smith-Waterman / pairwise Foldseek, write examples.tsv
  render  : PyMOL cartoon superpositions in the style of reproduce/figures/panels/render_structure_pairs.py

uv run --frozen --no-sync python reproduce/validation/assignment_quality/select_structure_examples.py select
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

MID = ROOT / "outputs/analysis/sequence_structure/midnight_zone"
OUT = ROOT / "outputs/analysis/assignment_quality/structure_example_candidates"
CLASS_NAME = {1: "mainly alpha", 2: "mainly beta", 3: "alpha beta"}
FS_COLS = ["foldseek_h", "foldseek_code", "foldseek_neighbor", "evalue", "qtmscore", "ttmscore", "qcov", "tcov"]

# declared selection rule (post hoc)
PICK_TM, PICK_ID, PICK_TM_RELAXED = 0.55, 0.15, 0.50
SINGLE_HELIX_TOPOLOGY = "1.20.5."
PYMOL = "/opt/homebrew/bin/pymol"


def load() -> pd.DataFrame:
    d = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    return d[d["class"].eq("co_tonly")].copy()


def cascade(c: pd.DataFrame) -> pd.DataFrame:
    """Cumulative eligibility counts by CATH class (rows of the table, columns 1/2/3/all)."""
    steps = [
        ("co_tonly sampled", pd.Series(True, index=c.index)),
        ("no HomCheck Foldseek hit (all 8 Foldseek fields empty)", c[FS_COLS].isna().all(axis=1)),
        ("Gene3D evaluable (g3d_status == covered)", c.g3d_status.eq("covered")),
        ("Gene3D confirms ContrasTED superfamily (g3d_agree)", c.g3d_agree.eq(1)),
        ("SW identity / shorter < 0.20", c.aa_id_shorter < 0.20),
        ("pLDDT >= 90", c.plddt >= 90),
        ("query length >= 80", c.qlen >= 80),
        ("exact min TM >= 0.50", c.min_tm >= 0.50),
        ("not topology 1.20.5 (single helices)", ~c.contrasted_h.str.startswith(SINGLE_HELIX_TOPOLOGY)),
    ]
    mask = pd.Series(True, index=c.index)
    rows = []
    for name, m in steps:
        mask &= m
        rows.append((name, mask.copy()))
    base = mask.copy()
    for dmax in (0.25, 0.20, 0.15):
        rows.append((f"... and distance <= {dmax:.2f}", base & (c.distance <= dmax)))
    out = []
    for name, m in rows:
        sub = c[m]
        out.append({"criterion": name, "class1": int((sub.cath_class == 1).sum()), "class2": int((sub.cath_class == 2).sum()),
                    "class3": int((sub.cath_class == 3).sum()), "all": int(len(sub))})
    return pd.DataFrame(out)


def eligible_mask(c: pd.DataFrame) -> pd.Series:
    return (c[FS_COLS].isna().all(axis=1) & c.g3d_agree.eq(1) & (c.aa_id_shorter < 0.20) & (c.plddt >= 90)
            & (c.qlen >= 80) & (c.min_tm >= 0.50) & ~c.contrasted_h.str.startswith(SINGLE_HELIX_TOPOLOGY)
            & (c.distance <= 0.25))


def rank(sub: pd.DataFrame) -> pd.DataFrame:
    return sub.sort_values(["distance", "aa_id_shorter", "domain"], kind="mergesort")


def select() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = load()
    tab = cascade(c)
    tab.to_csv(OUT / "eligibility_cascade.tsv", sep="\t", index=False)
    print(tab.to_string(index=False))

    ev = c[c.g3d_status.eq("covered")]
    typical = {
        "n_co_tonly": len(c), "n_gene3d_evaluable": len(ev), "n_gene3d_confirmed": int(ev.g3d_agree.eq(1).sum()),
        "share_evaluable_min_tm_ge_0.5": float((ev.min_tm >= 0.5).mean()),
        "share_evaluable_aa_lt_0.20": float((ev.aa_id_shorter < 0.20).mean()),
        "share_evaluable_aa_lt_0.20_and_min_tm_ge_0.5": float(((ev.aa_id_shorter < 0.20) & (ev.min_tm >= 0.5)).mean()),
        "share_confirmed_min_tm_ge_0.5": float((ev[ev.g3d_agree.eq(1)].min_tm >= 0.5).mean()),
        "share_confirmed_aa_lt_0.20": float((ev[ev.g3d_agree.eq(1)].aa_id_shorter < 0.20).mean()),
        "share_all_min_tm_ge_0.5": float((c.min_tm >= 0.5).mean()),
        "share_all_aa_lt_0.20": float((c.aa_id_shorter < 0.20).mean()),
        "share_agree_given_evaluable": float(ev.g3d_agree.eq(1).mean()),
    }
    pd.Series(typical).to_csv(OUT / "typicality.tsv", sep="\t", header=["value"], index_label="measure")
    print(pd.Series(typical).to_string())

    el = eligible_mask(c)
    elig = rank(c[el]).copy()
    elig["meets_pick_rule"] = (elig.min_tm >= PICK_TM) & (elig.aa_id_shorter < PICK_ID)
    elig.to_csv(OUT / "eligible.tsv", sep="\t", index=False)

    picks = []
    for k in (1, 2, 3):
        grp = elig[elig.cath_class == k]
        pool, rule = grp[grp.meets_pick_rule], f"min_tm>={PICK_TM}, identity<{PICK_ID}"
        if pool.empty:
            pool, rule = grp[grp.aa_id_shorter < PICK_ID], f"RELAXED min_tm>={PICK_TM_RELAXED}, identity<{PICK_ID}"
        top = rank(pool).head(3).copy()
        top["cath_class"] = k
        top["rank_in_class"] = range(1, len(top) + 1)
        top["rule_applied"] = rule
        top["n_pool"] = len(pool)
        picks.append(top)
    cand = pd.concat(picks)
    cand.to_csv(OUT / "candidates.tsv", sep="\t", index=False)
    cols = ["cath_class", "rank_in_class", "domain", "contrasted_neighbor", "contrasted_h", "distance", "min_tm", "qtm", "ttm",
            "aa_id_shorter", "plddt", "qlen", "tlen", "n_pool", "rule_applied"]
    print(cand[cols].to_string(index=False))


# --------------------------------------------------------------------------------------------------------------
# verify: primary-data recomputation
# --------------------------------------------------------------------------------------------------------------
CATH_PDB = ROOT / "data/structure-data/cath_v4_4_0.dompdb_s100/pdb"
CATH_FASTA = ROOT / "data/cath-domain-seqs-S100-v4_4.fasta"
TED_FILES = "https://ted.cathdb.info/api/v1/files/{domain}.pdb"
TED_SUMMARY = "https://ted.cathdb.info/api/v1/uniprot/summary/{acc}"
STRUCT = OUT / "structures"
EX = OUT / "examples"  # old nc3 layout: ref_pdb/, <stem>_query*.pdb, <stem>_matrix.txt, <stem>_core_alt.png
FS_DIR = EX / "foldseek"
TM_TOL, ID_TOL = 0.01, 0.01
FS_FIELDS = ("query,target,fident,evalue,qlen,tlen,qtmscore,ttmscore,qcov,tcov,bits,alntmscore,lddt,prob,"
             "qstart,qend,tstart,tend,alnlen")
FS_NAMES = FS_FIELDS.split(",")
# deployed search flags (exhaustive mode) plus HomCheck's -c
FS_MODES = {
    "deployed": ["--cov-mode", "5", "--alignment-type", "2", "--exhaustive-search", "1", "-e", "10", "-s", "10", "-a",
                 "-c", "0.459063"],
    "default": [],
    "tmalign": ["--alignment-type", "1", "--tmalign-fast", "0", "--exhaustive-search", "1", "-e", "inf"],
}


def candidate_stem(r) -> str:
    acc, ted = r.domain.removeprefix("AF-").split("-F1-model_v4_")
    return f"c{int(r.cath_class)}r{int(r.rank_in_class)}_{acc}_{ted}__{r.contrasted_neighbor}"


def curl(url: str, dest: Path) -> int:
    """GET with plain curl (the TED API answers it); returns the HTTP status."""
    p = subprocess.run(["curl", "-sS", "-m", "60", "-o", str(dest), "-w", "%{http_code}", url],
                       capture_output=True, text=True, check=False)
    return int(p.stdout.strip() or 0)


def read_fasta_exact(path: Path, wanted: set[str]) -> dict[str, str]:
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            name = name if name in wanted else None
            if name:
                out[name] = ""
        elif name:
            out[name] += line.strip()
    return out


def ca_sequence(pdb: Path) -> str:
    from Bio.SeqUtils import seq1

    seen, seq = set(), []
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[16] in " A":
            key = (line[21], line[22:27])
            if key not in seen:
                seen.add(key)
                seq.append(seq1(line[17:20], custom_map={"MSE": "M"}, undef_code="X"))
    return "".join(seq)


def run_foldseek(q: Path, t: Path, stem: str, mode: str) -> dict:
    FS_DIR.mkdir(parents=True, exist_ok=True)
    m8, tmp = FS_DIR / f"{stem}_{mode}.m8", FS_DIR / f"tmp_{stem}_{mode}"
    cmd = ["foldseek", "easy-search", str(q), str(t), str(m8), str(tmp), *FS_MODES[mode],
           "--format-output", FS_FIELDS, "-v", "1"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    (FS_DIR / f"{stem}_{mode}.log").write_text(" ".join(cmd) + "\n" + p.stdout + p.stderr)
    shutil.rmtree(tmp, ignore_errors=True)
    lines = [ln for ln in m8.read_text().splitlines() if ln.strip()] if m8.exists() else []
    if p.returncode or not lines:
        return {"hit": 0}
    row = dict(zip(FS_NAMES, lines[0].split("\t"), strict=True))
    return {"hit": 1, **{k: float(v) for k, v in row.items() if k not in ("query", "target")}}


def pymol_ss(query: Path, ref: Path) -> dict:
    """PyMOL DSS secondary structure (H/S/L) per CA of both chains."""
    script = OUT / "examples" / "_ss_tmp.py"
    res = OUT / "examples" / "_ss_tmp.json"
    script.write_text(f"""
import json
from pymol import cmd
out = {{}}
for name, path in (('qry', {str(query)!r}), ('rf', {str(ref)!r})):
    cmd.load(path, name)
    cmd.dss(name)
    m = {{}}
    cmd.iterate(name + ' and name CA', 'm[(chain, resi)] = ss', space={{'m': m}})
    out[name] = [[k[0], k[1], v] for k, v in m.items()]
json.dump(out, open({str(res)!r}, 'w'))
cmd.quit()
""")
    subprocess.run([PYMOL, "-cq", str(script)], check=True, capture_output=True)
    d = json.loads(res.read_text())
    script.unlink()
    res.unlink()
    return {"q": {(c, r): (s if s in ("H", "S") else "L") for c, r, s in d["qry"]},
            "r": {(c, r): (s if s in ("H", "S") else "L") for c, r, s in d["rf"]}}


def verify() -> None:
    from reproduce.figures.panels import remote_homology_examples as B
    from reproduce.figures.panels import alignment_metrics as ml
    from reproduce.figures.panels import render_aligned_cores as R_

    R = R_
    cand = pd.read_csv(OUT / "candidates.tsv", sep="\t", low_memory=False)
    for sub in ("ted", "cath", "ted_api_summary"):
        (STRUCT / sub).mkdir(parents=True, exist_ok=True)
    (EX / "ref_pdb").mkdir(parents=True, exist_ok=True)
    cath_aa = read_fasta_exact(CATH_FASTA, set(cand.contrasted_neighbor))
    rows = []
    for r in cand.itertuples(index=False):
        stem = candidate_stem(r)
        v: dict = {"domain": r.domain, "stem": stem}
        # --- TED domain model from the TED API (cut to the chopping by the API) -------------------------------
        ted = STRUCT / "ted" / f"{r.domain}.pdb"
        if not ted.exists() or ted.stat().st_size < 1000:
            v["ted_http"] = curl(TED_FILES.format(domain=r.domain), ted)
            time.sleep(1)
        else:
            v["ted_http"] = 200
        summ = STRUCT / "ted_api_summary" / f"{r.accession}.json"
        if not summ.exists():
            v["ted_summary_http"] = curl(TED_SUMMARY.format(acc=r.accession), summ)
            time.sleep(1)
        else:
            v["ted_summary_http"] = 200
        info = {x["ted_id"]: x for x in json.loads(summ.read_text())["data"]}.get(r.domain, {}) if v["ted_summary_http"] == 200 else {}
        v["ted_api_chopping"] = info.get("chopping", "")
        v["ted_api_plddt"] = info.get("plddt", np.nan)
        v["ted_api_nres_domain"] = info.get("nres_domain", np.nan)
        v["ted_api_cath_label"] = info.get("cath_label", "")
        v["ted_api_assignment_level"] = info.get("cath_assignment_level", "")
        v["ted_api_assignment_method"] = info.get("cath_assignment_method", "")
        v["ted_sha256"] = hashlib.sha256(ted.read_bytes()).hexdigest()[:16]
        v["chopping_matches_pairs_table"] = v["ted_api_chopping"] == r.chopping
        # --- CATH reference ---------------------------------------------------------------------------------
        ref_src = CATH_PDB / f"{r.contrasted_neighbor}.pdb"
        ref = STRUCT / "cath" / f"{r.contrasted_neighbor}.pdb"
        shutil.copy2(ref_src, ref)
        shutil.copy2(ref_src, EX / "ref_pdb" / ref.name)
        ref_seq = ca_sequence(ref)
        v["ref_n_ca"] = len(ref_seq)
        v["ref_length_matches_tlen"] = len(ref_seq) == int(r.tlen)
        v["ref_seq_matches_s100_fasta"] = ref_seq == cath_aa[r.contrasted_neighbor]
        v["ref_fasta_case_twins"] = int(sum(k.lower() == r.contrasted_neighbor.lower() for k in cath_aa))
        ted_seq = ca_sequence(ted)
        v["ted_n_ca"] = len(ted_seq)
        v["ted_length_matches_qlen"] = len(ted_seq) == int(r.qlen)
        # --- TM-align, both normalisations -------------------------------------------------------------------
        q = EX / f"{stem}_query.pdb"
        shutil.copy2(ted, q)
        matrix = EX / f"{stem}_matrix.txt"
        out = subprocess.run([B.TMALIGN, str(q), str(ref), "-m", str(matrix)], capture_output=True, text=True,
                             check=True).stdout
        (EX / f"{stem}_tmalign.txt").write_text(out)
        t = ml.parse_tmalign(out)
        s1, s2 = ml.ungapped(t.aln1), ml.ungapped(t.aln2)
        sup = EX / f"{stem}_query_superposed.pdb"
        sup.write_text(B.transform_pdb(q.read_text(), B.read_matrix(matrix)))
        # reverse order: TM-align of ref onto query must give the same two scores swapped
        rev = ml.parse_tmalign(subprocess.run([B.TMALIGN, str(ref), str(q)], capture_output=True, text=True,
                                              check=True).stdout)
        v.update(v_qlen=t.len1, v_tlen=t.len2, v_lali=t.lali, v_rmsd=t.rmsd, v_qtm=t.tm1, v_ttm=t.tm2,
                 v_min_tm=min(t.tm1, t.tm2), v_max_tm=max(t.tm1, t.tm2), v_rev_qtm=rev.tm2, v_rev_ttm=rev.tm1,
                 v_tmalign_seqid_ali=t.seqid_ali,
                 v_aa_sw_shorter=ml.aa_identity_over_shorter(s1, s2),
                 v_aa_sw_shorter_fasta=ml.aa_identity_over_shorter(ted_seq, cath_aa[r.contrasted_neighbor]),
                 v_aa_tmalign_shorter=sum(s1[i] == s2[j] for i, j in ml.aligned_pairs(t.aln1, t.aln2)) / min(t.len1, t.len2))
        for key, stored in (("v_qtm", r.qtm), ("v_ttm", r.ttm), ("v_min_tm", r.min_tm)):
            v[f"d_{key[2:]}"] = v[key] - stored
        v["d_aa_id"] = v["v_aa_sw_shorter"] - r.aa_id_shorter
        v["d_lali"] = t.lali - int(r.lali)
        v["d_rmsd"] = t.rmsd - float(r.rmsd)
        v["matches_stored"] = bool(abs(v["d_qtm"]) <= TM_TOL and abs(v["d_ttm"]) <= TM_TOL and abs(v["d_min_tm"]) <= TM_TOL
                                   and abs(v["d_aa_id"]) <= ID_TOL)
        # --- aligned core and secondary structure ------------------------------------------------------------
        q_core, r_core = R.aligned_core(sup, ref)
        ss = pymol_ss(sup, ref)
        pair_ss = [(ss["q"][a], ss["r"][b]) for a, b in zip(q_core, r_core, strict=True)]
        n = max(len(pair_ss), 1)
        v.update(core_pairs_5A=len(q_core), core_frac_of_query=len(q_core) / t.len1, core_frac_of_ref=len(q_core) / t.len2,
                 core_ss_same=sum(a == b for a, b in pair_ss) / n,
                 core_ss_HH=sum(a == b == "H" for a, b in pair_ss) / n,
                 core_ss_SS=sum(a == b == "S" for a, b in pair_ss) / n,
                 core_ss_HS_mixed=sum({a, b} == {"H", "S"} for a, b in pair_ss) / n,
                 core_ss_with_loop=sum(("L" in (a, b)) for a, b in pair_ss) / n,
                 query_frac_H=sum(x == "H" for x in ss["q"].values()) / len(ss["q"]),
                 query_frac_S=sum(x == "S" for x in ss["q"].values()) / len(ss["q"]),
                 ref_frac_H=sum(x == "H" for x in ss["r"].values()) / len(ss["r"]),
                 ref_frac_S=sum(x == "S" for x in ss["r"].values()) / len(ss["r"]))
        # --- pairwise Foldseek -------------------------------------------------------------------------------
        for mode in FS_MODES:
            res = run_foldseek(q, ref, stem, mode)
            for k, val in res.items():
                if k in ("hit", "evalue", "bits", "qtmscore", "ttmscore", "qcov", "tcov", "alntmscore", "fident", "alnlen", "lddt", "prob"):
                    v[f"fs_{mode}_{k}"] = val
        rows.append(v)
        print(stem, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()
                     if k in ("v_qtm", "v_ttm", "v_aa_sw_shorter", "matches_stored", "fs_deployed_evalue", "fs_deployed_bits")},
              flush=True)
    ver = pd.DataFrame(rows)
    ver.to_csv(OUT / "verification.tsv", sep="\t", index=False)
    merged = cand.merge(ver, on="domain", validate="1:1")
    merged["example_source"] = ("POST HOC: Foldseek (HomCheck) no call, Gene3D confirmed, identity <0.15, min-TM >=0.55 "
                                "(0.50 if none), lowest ContrasTED distance per CATH class")
    merged.to_csv(OUT / "candidates_verified.tsv", sep="\t", index=False)
    old_cols = pd.read_csv(ROOT / "outputs/analysis/annotation_gains/structure_pair_candidates/examples.tsv", sep="\t", nrows=0).columns
    ex = merged[merged.rank_in_class == 1].sort_values("cath_class")
    extra = [c for c in merged.columns if c not in old_cols]
    ex[list(old_cols) + extra].to_csv(OUT / "examples.tsv", sep="\t", index=False)
    assets = pd.DataFrame({
        "rank": range(1, len(merged) + 1), "domain": merged.domain, "ref": merged.contrasted_neighbor,
        "cath_h": merged.contrasted_h, "d": merged.distance, "qtm": merged.v_qtm, "ttm": merged.v_ttm,
        "lali": merged.v_lali, "rmsd": merged.v_rmsd, "aa_sw_shorter": merged.v_aa_sw_shorter,
        "aa_tmalign_shorter": merged.v_aa_tmalign_shorter, "di3_id": merged.di3_id, "plddt": merged.plddt,
        "png": merged.stem + ".png", "g3d_call": merged.g3d_call, "cath_class": merged.cath_class,
        "rank_in_class": merged.rank_in_class})
    assets.to_csv(EX / "examples_assets.tsv", sep="\t", index=False)


# --------------------------------------------------------------------------------------------------------------
# render: render_structure_pairs (teal TED query, plum CATH reference), then copy PNGs to renders/
# --------------------------------------------------------------------------------------------------------------
def render() -> None:
    from reproduce.figures.panels import render_aligned_cores as R_
    from reproduce.figures.panels import render_structure_pairs as C

    R_.EX = EX
    C.main()
    (OUT / "renders").mkdir(exist_ok=True)
    for png in sorted(EX.glob("*_core_alt.png")):
        shutil.copy2(png, OUT / "renders" / png.name.replace("_core_alt", ""))
    print(sorted(p.name for p in (OUT / "renders").glob("*.png")))


if __name__ == "__main__":
    {"select": select, "verify": verify, "render": render}[sys.argv[1]]()
