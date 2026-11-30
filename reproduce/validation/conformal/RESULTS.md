# Conformal threshold: results (2026-11-13)

Prespecified in PRESPEC.md (alpha_1 = 2% known wrong assignment, alpha_2 = 5% absent-superfamily assignment, superfamily-weighted). Scripts c1-c4; outputs in outputs/natcomms_v6/conformal/; figures nc6_conformal_threshold and nc6_figS_conformal (draft, not in the manuscript).

Populations: 1,542 known S20 queries (514 val + 1,028 test) against 68,962 training-split S95 c1-3 references; 1,401 H50-withheld domains in 50 superfamilies against 68,527 references. Reproduces the manuscript rule at 0.25 (1,137/1,542 assigned = 73.7%, precision 98.4%).

| | value |
|---|---|
| lambda_1 (known, pooled / test only / val only) | 0.310 / 0.332 / 0.307 (pooled allows 29 wrong of 1,542) |
| lambda_2 (absent, H50 head -> production by matched acceptance) | 0.196 -> 0.198 |
| deployed lambda (prespecified rule) | **0.198**, absent risk binds |
| known at 0.198 | 979 assigned (63.5%), recall 62.6%, precision 98.6%, wrong 0.9% |
| H50 at matched 0.196 | 19/1,401 domains, 3 superfamilies, superfamily-weighted 3.0% |
| at 0.25 | recall 72.6%, precision 98.4%; known bound 1.2% (< 2%); H50 observed 4.9%, conformal bound 6.8% (> 5%) |
| re-splits (1,000, 2:1) | mean held-out wrong 1.94% (<= 2%); lambda_1 5-95% 0.273-0.337 |
| H50 5-fold CV (200x) | mean held-out rate 3.5% (<= 5%); lambda_2 5-95% 0.159-0.269 |
| exchangeability | val vs test distance KS p = 0.18; production vs H50 known distances KS p = 0.59 (medians 0.154 / 0.151) |
| seeds 40/41/42 | lambda 0.198 / 0.165 / 0.156; all accept 979/1,542; precision 98.6-99.2% |
| TED gains (v1.1 baseline) | 0.198: 6,800,941 (3,186,014 globular-like) vs 0.25: 12,379,247 (5,949,345) |

Fragility: the absent risk comes from 3 superfamilies at 0.198 (2.30.31.40 10/12, 3.10.450.360 6/15, 3.40.50.12240 4/12) and 5 at 0.25.

Post hoc (not prespecified, c3): nearly all H50 assignments go to CATH superfamilies in the same ECOD homology group (at 0.25, 29 of 32). Counting only cross-homology assignments, lambda_2 = 0.351, the known risk binds and lambda = 0.332 (test-only rule; 0.310 pooled), recall 81.5%, precision 97.3%. Above the stored TED cutoff 0.2695, so TED would need a new search.

Note on the prespecified sensitivity rule: pooled and test-only lambda_1 differ by 0.022 (> 0.02), so the rule selects the test-only value, which is the looser one. It does not affect the deployed lambda, because the absent risk binds.

## Amendment 1: domain-weighted absent risk (DM decision, 2026-11-13)
- lambda_2 = 0.308 (H50) -> 0.325 (production); lambda_1 pooled = 0.310 -> deployed lambda = **0.310**, known risk binds.
- At 0.310: known recall 79.2%, precision 97.7%, wrong 1.9% (bound 2.0%); H50 46/1,401 domains assigned (3.3%, bound 3.35%), in 7 superfamilies.
- Checks: random domain re-splits held-out rate 4.84% (<= 5%); whole-superfamily 5-fold CV 7.65% (> 5%), the caveat to state.
- Above the stored TED cutoff (0.2695): TED gains need a new search on Robin.

## Amendment 2: alpha = 2.5% for both errors (final; c6_final.py, nc6_fig2, nc6_figS_conformal)
- Conformal cutoffs: known 0.339 (37 errors allowed of 1,542); absent 0.253 (H50) -> 0.255 (production; 34 of 1,401 allowed). Deployed d <= 0.25.
- At 0.25: assigned 73.7%, precision 98.4% [97.7, 99.1], recall 72.6% [70.4, 74.7], wrong 1.2% (18; bound 1.2%), unassigned 26.3%. H50: 32/1,401 assigned (2.3%; bound 2.4%; superfamily-bootstrap CI 0.2-5.6%), 5 of 50 superfamilies, 29 to an ECOD same-H superfamily.
- Checks: re-splits 2.45% (known), 2.48% (absent); whole-superfamily CV 3.4% (fixed 0.25: 2.7%). Seeds 41/42 cutoffs 0.210/0.211 at the same acceptance (1,153/1,542).
- Manuscript: Fig. 2 = nc6_fig2 (e/f conformal; F50 dropped), Results subsection "A conformal cutoff controls assignment errors", Methods "Conformal choice of the cutoff", Supplementary Fig. 27, macros conformal_stats.tex, citation conformal_boger_2025.
