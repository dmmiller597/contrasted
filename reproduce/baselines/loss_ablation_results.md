# CATH S40 objective benchmark — succinct verified results

Mean ± sample SD across matched seeds 40, 41, and 42. Raw AA+3Di has no
training seed. These are the corrected post-audit results; the provisional run
was superseded after fixing SoftTriple normalization, SORL weighting/scaling,
cross-view BatchNorm updates, and matched randomness.

## Natural final-H50 evaluation

| Objective | Known-H 1NN | Unseen Macro 1NN | Unseen ARI | Unseen AMI | Unseen Macro Family F1 |
|---|---:|---:|---:|---:|---:|
| Raw AA+3Di | 0.8541 ± 0.0000 | 0.9984 ± 0.0000 | 0.7033 ± 0.0000 | 0.8809 ± 0.0000 | 0.7418 ± 0.0000 |
| CCL | 0.8846 ± 0.0087 | 0.9975 ± 0.0007 | 0.8312 ± 0.0115 | 0.9267 ± 0.0040 | 0.8211 ± 0.0020 |
| ProxyAnchor | 0.8811 ± 0.0063 | 0.9979 ± 0.0004 | 0.8413 ± 0.0416 | 0.9341 ± 0.0103 | 0.8471 ± 0.0146 |
| SoftTriple | 0.8643 ± 0.0063 | 0.9971 ± 0.0011 | 0.8400 ± 0.0171 | 0.9284 ± 0.0043 | 0.8229 ± 0.0046 |
| CCL + view SSL | 0.8895 ± 0.0110 | 0.9972 ± 0.0017 | 0.7978 ± 0.0420 | 0.9180 ± 0.0135 | 0.8223 ± 0.0267 |
| CCL + BIA | 0.8767 ± 0.0035 | 0.9970 ± 0.0009 | 0.8004 ± 0.0319 | 0.9185 ± 0.0049 | 0.8144 ± 0.0172 |
| CCL + view SSL + BIA | 0.8820 ± 0.0087 | 0.9955 ± 0.0014 | 0.7722 ± 0.0344 | 0.9070 ± 0.0151 | 0.8011 ± 0.0320 |
| SORL | 0.6715 ± 0.0236 | 0.9874 ± 0.0023 | 0.8176 ± 0.0382 | 0.9157 ± 0.0048 | 0.8181 ± 0.0040 |

## Family-balanced sensitivity

| Objective | Balanced Macro 1NN | Balanced ARI | Balanced AMI | Balanced Macro Family F1 |
|---|---:|---:|---:|---:|
| Raw AA+3Di | 0.9971 ± 0.0000 | 0.7613 ± 0.0000 | 0.9011 ± 0.0000 | 0.8145 ± 0.0000 |
| CCL | 0.9973 ± 0.0006 | 0.8441 ± 0.0101 | 0.9340 ± 0.0027 | 0.8650 ± 0.0067 |
| ProxyAnchor | 0.9978 ± 0.0004 | 0.8258 ± 0.0051 | 0.9336 ± 0.0019 | 0.8628 ± 0.0055 |
| SoftTriple | 0.9971 ± 0.0012 | 0.8424 ± 0.0189 | 0.9353 ± 0.0056 | 0.8721 ± 0.0109 |
| CCL + view SSL | 0.9967 ± 0.0019 | 0.8320 ± 0.0074 | 0.9289 ± 0.0019 | 0.8537 ± 0.0088 |
| CCL + BIA | 0.9970 ± 0.0009 | 0.8379 ± 0.0116 | 0.9274 ± 0.0040 | 0.8564 ± 0.0071 |
| CCL + view SSL + BIA | 0.9954 ± 0.0015 | 0.8430 ± 0.0081 | 0.9281 ± 0.0068 | 0.8650 ± 0.0122 |
| SORL | 0.9860 ± 0.0016 | 0.7519 ± 0.0053 | 0.8977 ± 0.0008 | 0.7959 ± 0.0045 |

## Conclusion

- **Most reliable default:** CCL.
- **Best natural-distribution challenger:** ProxyAnchor. It improves natural
  Macro Family F1 over CCL by 0.0260 on average in all three paired seeds, with
  a 0.0035 mean known-H accuracy cost. Its advantage does not persist in
  balanced Family F1, so it is not yet an unconditional replacement.
- **Best known-H mean:** CCL + view SSL, without a consistent discovery gain.
- **Best balanced Family F1:** SoftTriple, with a roughly 0.0203 known-H cost.
- BIA, view+BIA, and SORL are not competitive replacements under this protocol.

Three seeds and one final-H50 panel support benchmark-level conclusions, not a
high-confidence general biological claim.
