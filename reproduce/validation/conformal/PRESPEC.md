# Conformal choice of the ContrasTED assignment threshold (PRESPEC)

Written 2026-11-13, before any threshold, risk or coverage in this analysis was computed. Follows Boger et al., Nat. Commun. 2025 (conformal risk control, CRC).

## Decision rule
A query is assigned the superfamily of its nearest reference if cosine distance d <= lambda and length ratio >= 0.60 (the length gate is fixed, not calibrated).
Deployed threshold lambda = min(lambda_1, lambda_2 mapped to the production head). Both risks are non-decreasing in lambda, so the minimum satisfies both targets.

## Risk 1: known superfamily, wrong assignment (alpha_1 = 0.02)
- Head: production seed 40 (`checkpoints/production/aa3di_s20_seed40_head.pt`).
- Calibration set: all S20 validation + test queries (514 + 1,028 = 1,542; one domain per superfamily per split, < 20% identity to every training domain).
- Reference: CATH S95 classes 1-3 domains in the S20 training split.
- Loss per query: 1 if assigned (d <= lambda, ratio >= 0.6) and the nearest reference's superfamily differs from the query's; else 0. Unassigned = 0.
- CRC (B = 1): lambda_1 = sup{lambda : (sum_i L_i(lambda) + 1) / (n + 1) <= alpha_1}.
- Sensitivity (prespecified): calibrate on test only (n = 1,028). If lambda_1 differs between pooled and test-only by more than 0.02, deploy the test-only value (validation chose the checkpoint).

## Risk 2: absent superfamily, any assignment (alpha_2 = 0.05)
- Head: H50 (`checkpoints/held_out_superfamilies/aa3di_s20_seed40_head.pt`); 50 single-family superfamilies withheld from training and reference.
- Calibration set: all CATH S100 domains of the 50 withheld superfamilies (`data/cath_s20_split/holdout_ids.txt`), against S95 c1-3 training-split references outside the withheld superfamilies.
- Unit = superfamily: per-superfamily loss = share of its domains assigned (any superfamily is wrong); n = 50.
- CRC: lambda_2(H50) = sup{lambda : (sum_s L_s(lambda) + 1) / 51 <= alpha_2}.
- Mapping to production: the share of the 1,542 known queries the H50 head accepts (d <= lambda_2, ratio >= 0.6) is matched to the production-head distance accepting the same share (assumption: equal absent-superfamily risk at equal known-query acceptance; stated as such).

## Evaluation (the guarantee is a theorem; these show it in practice)
1. 1,000 random 2:1 calibration/evaluation splits of the 1,542 known queries (seed 0): lambda_1 spread; realised evaluation wrong-assignment rate (mean should be <= alpha_1), coverage, precision.
2. 200 repeats of 5-fold cross-validation over the 50 withheld superfamilies (calibrate on 40, evaluate on 10): realised superfamily-weighted rate (mean should be <= alpha_2).
3. At the deployed lambda and at 0.25: known coverage (correct / all), precision (correct / assigned), wrong-assignment rate; H50 absent rate (superfamily-weighted and per domain) at the mapped point; 95% intervals from 2,000 bootstrap resamples (queries for known = superfamilies; superfamilies for H50).
4. Exchangeability: validation vs test distributions of nearest distance and loss (two-sample KS); production vs H50 known-query distance distributions.
5. Robustness: lambda_1 and the mapped lambda_2 for production seeds 41 and 42.
6. Consequence only: number of TED v1.1 unclassified domains assigned at the deployed lambda vs 0.25 (no figures or macros changed).

Case-colliding identifiers are kept (embedding analysis); a sensitivity drop of the colliding ids is reported.

## Amendment 1 (2026-11-13, after the prespecified run; decided by DM)
Risk 2 is weighted by domain, not by superfamily: loss per withheld domain = 1 if assigned; n = 1,401; lambda_2 = sup{lambda : (#assigned + 1) / 1,402 <= 0.05}.
Known risk calibrated on pooled validation + test (the test-only sensitivity is reported, not used to pick lambda).
Stated caveat: domain weighting treats withheld domains as exchangeable draws; when whole superfamilies are held out (5-fold CV) the realised rate averages 7.65%.

## Amendment 2 (2026-11-13; decided by DM after viewing the curves)
One target, alpha = 2.5%, for both errors (absent risk domain-weighted, known risk pooled val + test). Conformal cutoff 0.255 (absent binds); deployed d <= 0.25.
The target was chosen after the distance curves had been seen; the manuscript text states target -> cutoff -> observed rates and does not claim the target was fixed in advance.
