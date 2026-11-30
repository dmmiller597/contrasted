# Novel-superfamily protocol: what was run

Run folder (robin): `/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19/`
Driver: `code/run_pipeline.sh code/config.json`. Every step writes a marker in `done/` and a log in `logs/`. All parameters are in `code/config.json`.

**Tools**
- Foldseek commit 463739e
- HH-suite from the TEDLH build (`hhblits_omp`, `hhmake`, `hhfilter`, `cstranslate`)
- MAFFT
- `gavg`, a C++ average-linkage program written for this pipeline

**Compute:** robin, 176 CPU threads, GPU 6 (ContrasTED distances only), `/dev/shm/dmiller-nsf` for temporary databases.

**Main settings**
- Merge threshold 0.35; 0.30 and 0.40 for sensitivity.
- Fold match: TM ≥ 0.5 with ≥ 70% coverage.
- Profile hit: probability ≥ 95 with ≥ 70% coverage.
- A cluster gets an HMM if it has ≥ 2 S50 clusters.
- Report tiers: ≥ 2, 5, 10 and 20 S50 clusters.

---

## 0. Inputs (built before this pipeline)

| Input | What it is | Size |
|---|---|---|
| Pool | TED domains that HomCheck could not assign: neither Foldseek nor ContrasTED matches a CATH superfamily. Mean pLDDT > 70, globular, high chopping consensus (`high_consensus_globular_plddt_gt70.ids.gz`) | 32.5 M domains |
| S50 clusters | MMseqs2, 50% identity, 90% coverage (`mm_rep_pos.npy`) | 10.3 M |
| Units | Foldseek clusters of the S50 representatives: 90% coverage, E < 10⁻⁴ (`bh_cluster_pos.npy`) | 7,021,343 |
| Unit vectors | Sum of the ContrasTED embeddings of each unit's domains, from the projected S20 seed-40 model (`unit_sums_prod.npy`) | 7.02 M × d |
| CATH references | CATH S95 Foldseek database (structure); TEDLH HMMs for classes 1–3: 212,345 + 254,974 + 466,867 = 934,186 (profile); CATH v4.4 domain-to-superfamily list | |

---

## Step 1: fold-matched pairs (`s1_search`, `s1_pairs`)

**Search**
- One Foldseek all-against-all search of the 7,021,343 unit representatives, in 8 query chunks.
- Settings: `-s 7.5 -e 10 -c 0.7 --cov-mode 0 --max-seqs 1000 -a`.
- A pair is kept when max(qTM, tTM) ≥ 0.5 and the alignment covers ≥ 70% of both domains (merge-mode fold match).

**Pairs:** unordered pairs are deduplicated, keeping the best TM, which leaves 906,485,056 fold-matched pairs. For each pair, the ContrasTED cosine distance between the two units' mean embeddings is computed on the GPU.

| Distance cut-off | Pairs |
|---|---|
| ≤ 0.30 | 566,340,452 |
| ≤ 0.35 | 624,217,170 |
| ≤ 0.40 | 673,094,727 |

The search finished at 11:23 on 20 Nov; pair building took 21 min.

**Known limitation:** `--max-seqs 1000` caps the hits per query. Step 5 therefore re-checks fold matches directly on representatives when step 1 has no pair for two linked clusters.

## Step 2: average-linkage merge (`s2_merge`)

**Merge rule**
- Clusters merge, closest first, while the mean ContrasTED distance over all member domains of the two clusters is ≤ t.
- A fold-matched unit pair with distance ≤ t must also exist between them; only those pairs are passed to the merge as links.
- The mean distance is computed exactly from the unit sum vectors: 1 − S_A·S_B / (n_A n_B).
- The three thresholds run in parallel, one core each.

**At t = 0.35:** 5,270,032 merges in 58 min.

| Threshold | Clusters | ≥ 2 S50 | ≥ 5 | ≥ 10 | ≥ 20 | Largest cluster |
|---|---|---|---|---|---|---|
| 0.30 | 2,251,260 | 685,135 | 187,317 | 83,738 | 42,263 | 269,106 domains |
| **0.35** | **1,751,311** | **585,215** | **176,192** | **83,274** | **43,126** | **297,880 domains (0.9% of pool)** |
| 0.40 | 1,349,900 | 483,699 | 160,928 | 79,828 | 42,415 | 309,692 domains |

The 585,215 clusters with ≥ 2 S50 clusters hold 30.8 M of the 32.5 M domains. These are the putative superfamilies taken forward.

## Step 3: structure against CATH (`s3_fold`)

**Representatives**
- Up to 3 diverse representative units per cluster: first the unit with the most domains, then farthest-point picks in ContrasTED space among the cluster's 20 largest units.
- This gives 1,341,536 representatives.

**Search:** Foldseek against CATH S95, `-s 9.5 -e 10 --max-seqs 2000 -a`, with no coverage prefilter.

**Fold match (containment rule):** (qcov ≥ 0.7 and qTM ≥ 0.5) or (tcov ≥ 0.7 and tTM ≥ 0.5). That is, ≥ 70% of either domain aligned, with TM normalised by that domain. A `symmetric` flag records whether the merge-mode rule also passes.

**Results**

| Measure | Count |
|---|---|
| Passing hits | 20,671,337 |
| (cluster, superfamily) fold matches | 2,890,439 |
| Clusters with a CATH fold match | 399,528 |
| … with a symmetric fold match | 307,829 |
| Clusters with no CATH fold match ("novel fold") | 185,687 |

Runtime: 61 min.

## Step 4a: one HMM per cluster (`s4_build`, TEDLH recipe)

**Members**
- Up to 1,000 S50 representative sequences per cluster, largest S50 clusters first, with the cluster's representative domain first.
- Sequences are read in one pass over the TED sequence store.

**When there are more than 300 members**
1. MAFFT FFT-NS-1 pre-alignment.
2. `hhfilter -id 70`.
3. Keep the first 300.

**Then:** MAFFT `--auto`, a query-anchored A3M (`hhfilter -M first -id 100`), then `hhmake`.

**Database:** the HMMs are packed into an ffindex database with A3M, HHM and CS219 parts.

**Result:** 585,213 of 585,215 HMMs were built. Two MAFFT runs failed (C380159 and C547445); those clusters are `no_hmm` and are never called novel. Runtime: 2 h 22 min.

## Step 4b: profile against TEDLH (`s4_tedlh`)

- All 585,213 cluster HMMs searched against the 934,186 TEDLH HMMs.
- `hhblits_omp -n 1 -p 90 -E 100 -z 1 -Z 10000 -B 0 -b 0`.
- 88 shards; 22 processes × 8 threads.
- 25,146,351 hits at probability ≥ 90. Runtime: 4 h 03 min.

## Step 4c: classify each cluster (`s4_classify`)

**Profile hit:** probability ≥ 95 over ≥ 70% of either HMM (containment). The best hit per (cluster, superfamily) is chosen by probability, then E-value, then score, then symmetric coverage.

**Status**

| Status | Rule | Clusters |
|---|---|---|
| Known | a profile hit and a step-3 fold match to the **same** superfamily; assigned to the best such hit | 102,089 (17.4%) |
| Related | a profile hit, but no fold match to any profile-hit superfamily | 16,732 (2.9%) |
| Unassigned | no profile hit | 466,392 (79.7%) |
| no_hmm | MSA failed | 2 |

- **Known, split by how the deciding hit covers the two domains:**
  - symmetric (≥ 70% of both HMMs): 55,989;
  - cluster within a known domain (chopping difference): 39,399;
  - known domain within the cluster (multi-domain): 6,701.
- **Related:** 4,665 symmetric; 8,937 also have no CATH fold match at all.
- **Deciding hits:** median 90 aligned columns at median probability 99.5. No hub targets: no TEDLH HMM decides more than 59 clusters.
- **Unassigned share by tier:** 79.7% at ≥ 2, 70.1% at ≥ 5, 62.3% at ≥ 10, 55.1% at ≥ 20.

## Step 4d: unassigned against all clusters (`s4_clusters`)

- The 466,392 unassigned cluster HMMs searched against all 585,213 cluster HMMs, with the same `hhblits_omp` settings.
- 2,673,146 hits at probability ≥ 90. Runtime: 3 h 38 min.

## Step 5: merge by profile homology (`s4_merge`)

**Merge link** (between two unassigned clusters):
- probability ≥ 95 over ≥ 70% of **both** HMMs;
- in **both** directions;
- **and** a shared fold.

**Known link** (unassigned cluster to a known or related cluster):
- probability ≥ 95 over ≥ 70% of **either** HMM;
- in one direction;
- and a shared fold under the containment rule.

**Shared fold:** a step-1 fold-matched unit pair between the two clusters. Where step 1 has none (because of the hit cap), the rule is checked directly between the clusters' step-3 representatives with Foldseek `-s 9.5 --max-seqs 4000`.

**Groups:** connected components over merge links. A group with any known link is **related**; otherwise it is **novel**. A group is a **novel fold** only if none of its clusters matched a CATH fold in step 3.

**Results**

| Measure | Count |
|---|---|
| Links before fold check | 682,021 reciprocal, 804,146 one-way, 67,869 to known/related |
| Linked cluster pairs with a step-1 fold pair | 799,904 of 872,015 |
| Rescued on representatives | 55,658 merge links, 65,628 known links |
| Merge links after fold check | 678,624 reciprocal (797,726 one-way, for comparison) |
| Unassigned clusters with a known link | 32,939 |
| Groups | 272,453: 251,860 novel and 20,593 related |
| Largest group | 461 clusters (one-way merging: 612) |

Runtime: 9.5 min.

## Step 5b: report (`s5_report`)

| ≥ S50 | Clusters | Known | Related (profile) | Related (via link) | Novel SFs | Known fold | Novel fold | Domains in novel SFs | Novel, one-way merging |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 585,215 | 102,089 | 16,732 | 20,593 | 251,860 | 171,720 | 80,140 | 17.5 M | 238,016 |
| 5 | 176,192 | 47,371 | 5,268 | 8,457 | 85,233 | 61,803 | 23,430 | 16.8 M | 81,780 |
| 10 | 83,274 | 28,686 | 2,746 | 4,892 | 44,444 | 33,366 | 11,078 | 16.1 M | 43,101 |
| 20 | 43,126 | 17,776 | 1,574 | 2,925 | 24,298 | 18,705 | 5,593 | 15.4 M | 23,816 |

Tiers apply to the summed S50 count of the cluster (known, related) or of the group (novel, related via link).

## Step 6: annotations (`s6_annotate`; no status changes)

**Scope**
- S50 representative domains of every cluster with ≥ 2 S50 clusters: 9,150,966 domains.
- 39.4% of these are still in UniProtKB (UniProt idmapping).

**Quality:** median length, pLDDT and secondary-structure elements, from the TED domain summary (100% found).

**Membrane**
- Kyte–Doolittle hydropathy over a 19-residue window; a mean ≥ 1.6 is a membrane-like segment.
- A group is `tm_like` if ≥ 50% of its S50 representatives have ≥ 1 segment.
- TMbed was not used (you confirmed the hydropathy flag is enough).

**Pfam and Gene3D**
- Source: InterPro `protein2ipr`.
- A match counts for a domain if ≥ 50% of the match lies inside the domain's chopping.
- `dominant` means the top entry covers ≥ 50% of the group's in-UniProt representatives, with at least 2 such representatives.
- Check: when Gene3D is dominant in a known cluster, it agrees with the assigned superfamily 94.6% of the time.

**Taxa:** superkingdoms, phyla and genera over all member domains, from NCBI taxids.

**Structure searches**
- Queries: the step-3 representatives of clusters in novel groups with ≥ 2 S50, 933,115 units.
- Settings: Foldseek `-e 10 --max-seqs 1000 -a`.

| Reference | Entries | Sensitivity |
|---|---|---|
| TED novel folds | | `-s 9.5` |
| CATH class 4 (from SSG5) | 386 | `-s 9.5` |
| ECOD F40, v295.2 | 456,394 | `-s 7.5` |
| PDB | 324,204 | `-s 7.5` |

- `match`: containment either way.
- `covered`: qcov ≥ 0.7 and qTM ≥ 0.5, i.e. the novel domain itself lies in the reference. This stops a small reference domain inside a larger novel domain from counting.
- ECOD labels: the F40 file number is the ECOD uid; checked against the domain list (> 99% map).
- Runtime: 1 h 32 min.

**Results for novel groups**

| Novel groups covered by | ≥ 2 | ≥ 5 | ≥ 10 | ≥ 20 |
|---|---|---|---|---|
| ECOD | 61.9% | 65.3% | 68.6% | 72.6% |
| … TM ≥ 0.7 | 29.3% | 34.6% | 39.3% | 45.5% |
| PDB | 46.3% | 49.5% | 52.1% | 54.9% |
| TED novel folds | 16.4% | 18.7% | 20.5% | 22.7% |
| CATH class 4 | 2.7% | 2.8% | 2.9% | 3.0% |
| Gene3D dominant | 0.3% | 0.4% | 0.4% | 0.4% |
| Membrane-like | 7.9% | 7.6% | 8.5% | 9.6% |
| **No structural precedent** (none of ECOD, PDB, CATH class 4, Gene3D; not membrane-like) | **84,438** | **26,195** | **12,227** | **5,739** |

At ≥ 5, novel-fold groups are covered by ECOD 30.5% of the time and by PDB 11.9%. For known-fold groups the figures are 78.5% and 63.7%.

---

## Differences from the protocol figure (v9)

- **CATH class 6** was not searched; the structures were never downloaded. ECOD F40 and PDB were added.
- **The transmembrane flag** is Kyte–Doolittle hydropathy, not a predictor.
- **"Clusters per superfamily from benchmarks"** was not produced by the pipeline. It is being measured now, on the known clusters (purity check, below).
- **"No structural precedent"** is a reporting layer computed from the annotations. It is not yet a protocol rule; it needs your approval as the headline.

## Checks running now (`code/run_qc.sh`, started 21 Nov 10:32)

1. **Merge purity:**
   - search the 102,089 known-cluster HMMs against all cluster HMMs;
   - apply the step-5 merge rule unchanged among known clusters;
   - measure how often links join the same superfamily, group purity, and how much known superfamilies are split.
2. **Threshold sensitivity**, all at ≥ 5 S50:
   - a control at 0.35 (main-run classification restricted to clusters with ≥ 5 S50, then merge, report and annotation rerun);
   - full reruns of steps 3–6 at 0.30 and 0.40;
   - output: `sensitivity/compare.tsv`.

## Post-processing (21 Nov 2026, after the purity and sensitivity checks)

- **Structural precedent is purely structural.** A novel group has a precedent if a representative is covered (>= 70% of the novel domain aligned, TM >= 0.5 normalised by it) by an ECOD F40, PDB or CATH class 4 entry. Gene3D and Pfam dominance are reported but not used. no_precedent = no structural precedent and not membrane-like. Code: `s6_tiers.py`, used by `s6_annotate.py`; re-aggregated without a rerun. Removing Gene3D added 66 groups at >= 5 S50 and 12 at >= 20 S50.
  - >= 5 S50: 85,233 novel; 57,252 precedent; 1,720 membrane-only; **26,261 no precedent** (14,594 also novel fold).
  - >= 20 S50: 24,298 novel; 18,076 precedent; 471 membrane-only; **5,751 no precedent** (2,797 also novel fold).
- **Threshold sensitivity** (`sensitivity/compare.tsv`). Both runs build profiles for clusters >= 5 S50 only, so compare against the 0.35 control, not the main run. The 0.40 run was cancelled.
  - At 0.30 vs 0.35: novel -11 to -12%, novel fold -8 to -9%, no precedent -14 to -16%, known +7 to +22%.
- **Superfamily-equivalents** (`sf_equivalents.py` -> `qc_purity/sf_equivalents.tsv`). Calibrated on known clusters merged with the same rule. SFs per known group is flat across group size (0.16-0.17 at >= 20 S50), so size-matching changes little.
  - >= 20 S50, no precedent: 5,751 groups ≈ **961 SF-equivalents (95% CI 814-1,127)**. The all-SF ratio gives 1,072. Assuming novel SFs resemble the smaller 75% of known SFs gives an upper bound of 3,469.
  - >= 5 S50: 26,261 ≈ 2,337 (1,963-2,842).
- **Chopping audit** (`s6_chopping_audit.py` -> `s6_chopping_audit/`). Greedy TEDLH tiling with prob >= 95, >= 30 columns and < 20% overlap; flags in priority order; no new searches; 141 s.
  - Cluster flags across all step-4 clusters:
    - clean 398,809
    - fold_only_asymmetric 71,164
    - symmetric_known 55,989
    - overchop 50,179
    - underchop_extension 7,191
    - straddling 1,086
    - underchop_tandem 426
    - underchop_hetero 371
  - No-precedent groups at >= 20 S50 (5,751): straddling 12; near-miss (prob >= 90, >= 60% coverage) 544; CATH fold inside a larger TED domain 2,267. The fold-inside groups are all known-fold groups, and 4,498 of their 4,548 flagged clusters are fold_underchop.
  - Free of S and N: 5,203. Also free of F: **3,207**, of which 2,596 are novel folds.
