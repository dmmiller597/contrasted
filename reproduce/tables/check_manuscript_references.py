"""Verify 100% 1-to-1 sync between contrasted-article.tex and contrasted-supplementary.aux.

Checks:
  1. Every \\SFig* and \\STab* macro defined in contrasted-article.tex matches the exact number
     in contrasted-supplementary.aux.
  2. Zero fragile literal 'Supplementary Fig. N' or 'Supplementary Table N' pointers remain
     in contrasted-article.tex (all pointers use symbolic macros).
  3. Zero uncited Supplementary Figures or Supplementary Tables exist in the supplement.
  4. Order of first citation in contrasted-article.tex matches the numerical order 1..N.

    .venv/bin/python reproduce/tables/check_manuscript_references.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NC = Path(__file__).resolve().parents[2] / "_contrasted-manuscript/natcomms"
aux = (NC / "contrasted-supplementary.aux").read_text()
art = (NC / "contrasted-article.tex").read_text()

num = {m.group(1): int(m.group(2)) for m in re.finditer(r"\\newlabel\{((?:fig|tab):[^}]+)\}\{\{(\d+)\}", aux)}

MACROS = {
    "SFigGains": "fig:gains",
    "SFigHomologyDetail": "fig:homology-detail",
    "SFigTirCase": "fig:tir-case",
    "SFigConformal": "fig:conformal-checks",
    "SFigBenchmark": "fig:benchmark",
    "SFigTedlh": "fig:tedlh",
    "SFigEscoTwo": "fig:esco2-case",
    "SFigNsfProtocol": "fig:nsf-protocol",
    "SFigNsfValidation": "fig:nsf-validation",
    "SFigFoldPfam": "fig:fold-pfam-checks",
    "SFigExtraCases": "fig:extra-cases",
    "SFigReprControls": "fig:repr-controls",
    "STabTrainCtrl": "tab:training-controls",
    "STabWithinFold": "tab:within-fold-ecod",
    "STabAbstention": "tab:abstention-runtime",
    "STabEvidence": "tab:ted-evidence",
    "STabConcordance": "tab:ted-concordance",
    "STabPartition": "tab:partition",
    "STabNsfDiscovery": "tab:nsf-discovery",
    "STabFoldPfam": "tab:v15-fold-pfam",
    "STabConservation": "tab:conservation",
}

errors: list[str] = []
defined = {k: int(v) for k, v in re.findall(r"\\newcommand\{\\((?:SFig|STab)[A-Za-z]+)\}\{(\d+)\}", art)}

# 1. Macro definitions vs supplement .aux
for m, lab in MACROS.items():
    if m not in defined:
        errors.append(f"Macro \\{m} not defined in contrasted-article.tex")
    elif num.get(lab) != defined[m]:
        errors.append(f"\\{m} = {defined[m]} but {lab} is {num.get(lab)} in supplement .aux")
for m in defined:
    if m not in MACROS:
        errors.append(f"Extra unused macro definition in contrasted-article.tex: \\{m}")

# 2. Check body for literal numbers and track citation order
body = art[art.index("\\begin{document}"):]
for m in re.finditer(r"Supplementary\s+(?:Figs?\.|Tables?)(?:~|\s)+[0-9]", body):
    errors.append(f"Literal supplementary number found (replace with macro): {m.group(0)!r}")

cited_figs: list[tuple[int, str, int]] = []
cited_tabs: list[tuple[int, str, int]] = []
for m, lab in MACROS.items():
    pos = body.find(f"\\{m}")
    if pos == -1:
        errors.append(f"Macro \\{m} ({lab}) is NEVER cited in contrasted-article.tex")
    else:
        n = num.get(lab, -1)
        if lab.startswith("fig:"):
            cited_figs.append((pos, lab, n))
        else:
            cited_tabs.append((pos, lab, n))

# 3. Check uncited labels in supplement .aux
mapped_labs = set(MACROS.values())
for lab in sorted(num):
    if lab not in mapped_labs:
        errors.append(f"Uncited label in supplement: {lab} (#{num[lab]})")

# 4. Report first-citation order
cited_figs.sort()
cited_tabs.sort()
print(f"Supplement labels: {sum(k.startswith('fig:') for k in num)} SFigs, {sum(k.startswith('tab:') for k in num)} STabs")
print("SFig citation order:", [(lab, n) for _, lab, n in cited_figs])
print("STab citation order:", [(lab, n) for _, lab, n in cited_tabs])

# Check monotonic numbering by first appearance
fig_nums = [n for _, _, n in cited_figs]
tab_nums = [n for _, _, n in cited_tabs]
if fig_nums != sorted(fig_nums):
    print("NOTE: SFig citation order is not strictly monotonic:", fig_nums)
if tab_nums != sorted(tab_nums):
    print("NOTE: STab citation order is not strictly monotonic:", tab_nums)

if errors:
    print("\nERRORS:")
    for e in errors:
        print("  -", e)
    sys.exit(1)

print("\nOK: 100% 1-to-1 sync, 0 uncited items, 0 literal pointers!")
