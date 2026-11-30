"""Generated text for Fig. 4: number macros for the Results and the body of Supplementary Table 33 (ligand transfer to the Leishmania 2H domain).

Writes _contrasted-manuscript/resources/generated/{natcomms_v7_fig4_stats.tex, natcomms_v7_table_ligands_body.tex}. Inputs are the Fig. 4 analysis outputs
(outputs/natcomms_v7/{e1b, e1b_act, e11, e5, e5_burial_full, e6, e12_case}) and the coverage tables of outputs/natcomms_v6.

    uv run --frozen --no-sync python analysis/natcomms_v7/29_fig4_generated.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V6, V7 = ROOT / "outputs/natcomms_v6", ROOT / "outputs/natcomms_v7"
GEN = ROOT / "_contrasted-manuscript/resources/generated"
MAC: dict[str, str] = {}


def put(name: str, value) -> None:
    assert re.fullmatch(r"Fq[A-Za-z]+", name), name
    MAC[name] = str(value)


def f2(x: float) -> str:
    return f"{x:.2f}"


def f1(x: float) -> str:
    return f"{x:.1f}"


def pc(x: float) -> str:
    return f"{100 * x:.0f}"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


# functional sites
for tag, path in (("Cat", V7 / "e1b_act/e1b_summary.tsv"), ("Site", V7 / "e1b/e1b_summary.tsv")):
    t = pd.read_csv(path, sep="\t").set_index("group")
    for grp, g in (("gain_co_ct", "Co"), ("agreed_control", "Ag")):
        r = t.loc[grp]
        put(f"Fq{tag}{g}Hom", f2(r.excess_homologue))
        put(f"Fq{tag}{g}Ana", f2(r.excess_analogue))
        put(f"Fq{tag}{g}Diff", f2(r.difference))
        put(f"Fq{tag}{g}Lo", f2(r.lo))
        put(f"Fq{tag}{g}Hi", f2(r.hi))

# distance bands and EC agreement
e = pd.read_csv(V7 / "e11/e11_summary.tsv", sep="\t")
r = e[(e.analysis == "site_excess_by_band") & (e.sites == "catalytic_binding") & (e.query_set == "ContrasTED additions") & (e.band == "0.20-0.25")].iloc[0]
put("FqSiteFarDiff", f2(r["diff"])), put("FqSiteFarLo", f2(r.lo)), put("FqSiteFarHi", f2(r.hi))
for lvl, L in (("ec3_agreement", "Three"), ("ec4_agreement", "Four")):
    for qs, g in (("ContrasTED additions", "Co"), ("TED superfamily, agreed", "Ag")):
        r = e[(e.analysis == lvl) & (e.query_set == qs) & (e.band == "all")].iloc[0]
        put(f"FqEc{L}{g}Hom", pc(r.hom)), put(f"FqEc{L}{g}Ana", pc(r.ana))
        put(f"FqEc{L}{g}Diff", f2(r["diff"])), put(f"FqEc{L}{g}Lo", f2(r.lo)), put(f"FqEc{L}{g}Hi", f2(r.hi))
r = e[(e.analysis == "ec3_agreement") & (e.query_set == "ContrasTED additions") & (e.band == "0.20-0.25")].iloc[0]
put("FqEcFarDiff", f2(r["diff"])), put("FqEcFarLo", f2(r.lo)), put("FqEcFarHi", f2(r.hi))

# variants
v = pd.read_csv(V7 / "e5/e5_summary.tsv", sep="\t")
b = pd.read_csv(V7 / "e5_burial_full/e5_summary.tsv", sep="\t")
b = b[b["set"] == "burial_subset_domain_x_burial_tertile"]
for tab, cls, g in ((v, "known_v11H", "Known"), (v, "contrasted_called_any", "Any"), (b, "known_v11H", "Bur"), (v, "gain", "Gain")):
    for kind, k in (("homologue", "Hom"), ("analogue", "Ana")):
        r = tab[(tab["class"] == cls) & (tab["kind"] == kind)].iloc[0]
        put(f"FqVar{g}{k}", f1(r.OR_MH)), put(f"FqVar{g}{k}Lo", f1(r.lo)), put(f"FqVar{g}{k}Hi", f1(r.hi))
    put(f"FqVar{g}N", thousands(int(tab[(tab["class"] == cls) & (tab["kind"] == "homologue")]["domains"].iloc[0])))

# coverage and first superfamilies
g = pd.read_csv(V6 / "groups_bucket_counts.tsv", sep="\t", index_col=0)
sp = pd.read_csv(V6 / "species_coverage_v11.tsv", sep="\t")


def cov(row: str) -> tuple[float, float]:
    c = g.loc[row]
    n = c.sum()
    return 100 * c["b0"] / n, 100 * (c["b0"] + c["b1"]) / n


put("FqSpeciesN", thousands(len(sp)))
put("FqSpeciesBefore", f1((100 * sp["b0"] / sp["n"]).median())), put("FqSpeciesAfter", f1((100 * (sp["b0"] + sp["b1"]) / sp["n"]).median()))
for row, k in (("Human, reviewed proteins", "Human"), ("NTD pathogens (42 species)", "Ntd")):
    a0, a1 = cov(row)
    put(f"Fq{k}Before", f1(a0)), put(f"Fq{k}After", f1(a1))
e6 = pd.read_csv(V7 / "e6/summary.tsv", sep="\t")
for grp, k in (("human_reviewed", "Human"), ("ntd", "Ntd")):
    s = e6[e6.group == grp]
    put(f"Fq{k}First", thousands(int(s.first_sf.sum()))), put(f"Fq{k}NoSf", thousands(int(s.no_hit_proteins.sum())))
ld = e6[(e6.group == "ntd") & (e6.species.astype(str) == "2559")]
put("FqLdonFirst", thousands(int(ld.first_sf.sum()))), put("FqLdonNoSf", thousands(int(ld.no_hit_proteins.sum())))

# Leishmania case
tm = (V7 / "e12_case/tm_ld.txt").read_text()
tms = [float(x) for x in re.findall(r"TM-score= ([0-9.]+)", tm)]
ident = float(re.search(r"Seq_ID=n_identical/n_aligned= ([0-9.]+)", tm).group(1))
put("FqCaseTm", f2(min(tms))), put("FqCaseId", f"{100 * ident:.0f}")

# Supplementary Table 33: ligands transferred from 2H-family structures
FAM = {}
for pf, fam in (("PF09749", "USB1"), ("PF05881", "CNPase-like"), ("PF13563", "2$'$--5$'$ RNA ligase-like"), ("PF10469", "AKAP central domain")):
    for pid in {"PF09749": "5V1M 6D2Z 6D30 6D31", "PF05881": "1WOJ 2XMI 2Y1P 2Y3X 2YDB 2YDC 2YDD 2YOZ 2YP0 2YPC 2YPE 2YPH 2YQ9 3ZBR 3ZBS 3ZBZ 4WBL 4WCA 4WCB "
                "4WCC 4WDA 4WDB 4WDD 4WDE 4WDF 4WDG 4WDH 4WEX 4WFR 5AE0 7QZK 7QZS 9ERT 9ETJ", "PF13563": "4QAK 5LDI 5LDJ 5LDK 5LDM 5LDO 5LDP 5LDQ",
                "PF10469": "2VFK 2VFL 5JJ2"}[pf].split():
        FAM[pid] = fam
rows = []
pat = re.compile(r"^(\w{4}) (\w+) atoms (\d+) TM ([0-9.]+) clashing atoms (\d+) min d to catalytic ([0-9.]+)")
for line in (V7 / "e12_case/ligand_transfer/ligand_fit.txt").read_text().splitlines():
    m = pat.match(line)
    if m and float(m.group(6)) <= 4.0:  # ligands bound at the catalytic site
        rows.append((FAM.get(m.group(1), "?"), m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), int(m.group(5)), float(m.group(6))))
rows.sort(key=lambda r: (r[5], -r[4]))
body = "".join(f"{fam} & {pid} & {lig} & {n} & {tmv:.2f} & {cl} & {d:.1f} \\\\\n" for fam, pid, lig, n, tmv, cl, d in rows)
(GEN / "natcomms_v7_table_ligands_body.tex").write_text(body)
clean = [r for r in rows if r[5] <= 3]
put("FqLigN", len(rows)), put("FqLigClean", len(clean)), put("FqLigEntries", len({r[1] for r in rows}))
put("FqLigCleanFams", len({r[0] for r in clean}))

out = "% generated by analysis/natcomms_v7/29_fig4_generated.py; do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MAC.items()))
(GEN / "natcomms_v7_fig4_stats.tex").write_text(out)
print(f"{len(MAC)} macros; {len(rows)} ligand rows ({len(clean)} with <= 3 clashing atoms)")
print("\n".join(f"{r}" for r in rows[:8]))
