# What was run: TED classification, census and novel-superfamily discovery

Compiled 2026-11-23 from the code that actually ran (robin copies under `nsf_pipeline_2026-11-19/code/`, `bh_merge/code/`,
`pool_graph_2026-11-18/`, `analysis/pipelines/`), the run logs and the output summaries. It is not compiled from the Methods.
Each stage gives the tool and version, the exact parameters, the rule applied afterwards, and whether the Methods
(`natcomms/contrasted-article.tex`) state it. Paths are relative to `/SAN/orengolab/cath_plm/contrasted/ted_v6/` unless shown in full.

---

## 1. Data

| Data | What it is | Source / file | Size |
|---|---|---|---|
| TED v6 domains | TED domains with medium or high segmentation consensus (keep list) | `data/ted/v6_assignments_keep_to_contrasted.list.gz` | 296,093,143 |
| TED domain summary | per-domain consensus, chopping, nres, mean pLDDT, helices, strands, SSEs (col 11 = helices + strands), packing density, normalised Rg, taxonomy | `novel_sf_v4/00_inputs/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz` | 365 M rows |
| TED structures, AA and 3Di | AA and **structure-derived** 3Di from TED's own Foldseek databases (ted100 + ted_redundant), never the combined SAN `teddb` | `keep/aa.fasta`, `keep/3di.fasta` (`analysis/pipelines/extract_ted_aa_3di_from_foldseek_dbs.py`) | 296.1 M each |
| TED v1.1 labels | TED's own CATH labels: superfamily, Foldseek topology, Foldclass topology, none | `natcomms_v3_2026-11-08/partition_v11/domain_bucket.npy` | 174.2 M SF / 121.9 M not |
| Embeddings | ProstT5 AA and 3Di (1024-d each), concatenated, projected by the production head `aa3di_s20_seed40_head.pt` (sha256 d3018916...) to 128-d, fp16, **unit norm** (sample norms 0.9999-1.0002) | `projected_s20_seed40/` (2026-09-08) | 296.1 M x 128 |
| CATH references (structure) | CATH v4.4 S95, classes 1-3 | `ref/s95_foldseek/db` (Foldseek DB built 2026-09-16, MMseqs createdb 941cd33) | 71,831 domains |
| CATH references (ContrasTED) | the same S95 set, embedded | (HomCheck index) | 71,806 (Methods); 25 fewer than the Foldseek DB, unexplained here |
| CATH superfamily list | v4.4, classes 1-3 | `sf_grouping_2026-11-16/cath-domain-sf-list-c123-v4_4.txt` | 120,799 domains |
| TEDLH | profile HMMs of CATH classes 1-3 (TEDLH build) | `functional-families/contrasted/.cache/tedlh/dbs/tedlh-full` | 212,345 + 254,974 + 466,867 = 934,186 |
| Structural libraries (step 6) | ECOD F40 v295.2; PDB chains; CATH class 4 (prefix `4.` of the SSG5 Foldseek library); TED novel folds | `data/external_2026-10/foldseek_dbs/...` | 456,394; 324,204; 386; TED set |
| InterPro, UniProt | `protein2ipr.dat.gz`, `idmapping_selected.tab.gz` (Oct 2026) | `data/external_2026-10/` | |

## 2. Order of runs

| # | Date | Stage | Output |
|---|---|---|---|
| A | 2025-11-12 (colleague, nbordin) | Foldseek search, all TED vs CATH S95 classes 1-3 | `afdb_domain_ext/results/foldseek_vs_S95_coverage/*.m8.gz` |
| B | 2026-08 to 09-08 | ProstT5 encoding and projection of 296.1 M domains | `projected_s20_seed40/` |
| C | 2026-09 | HomCheck arms: Foldseek rank-1 filter (from A); ContrasTED 1-NN against S95 | `assignments/s95_foldseek_rank1_e0.05_tm0.50_cov0.60/`, ContrasTED neighbours |
| D | 2026-09-21 | HomCheck join | `assignments/homcheck_c_fs/` (agreed 143.7 M; held 33.1 M; T-seeds 2.36 M; neither 116.9 M) |
| E | 2026-10-13 | HomCheck-unassigned row list (neither + T-seeds = 119.25 M) and T-seed flag | `unassigned_hdbscan_v1/rows.npy, is_tseed.npy` (the HDBSCAN labels in this folder are not used downstream) |
| F | 2026-10-14 | Quality arrays for the 119.25 M (consensus, pLDDT, packing density, Rg) | `unassigned_protocol_v1/step1/` |
| G | 2026-10-15 | Discovery pool selection | `high_consensus_globular_plddt_gt70.ids.gz` (32,494,520) |
| H | 2026-10-16 | MMseqs2 S50 clustering of the pool | `s50_cov90/` (10,317,062 clusters) |
| I | 2026-10-16 | Foldseek clustering of S50 representatives into units | `bh_merge/full/bh_cluster_pos.npy` (7,021,343 units) |
| J | 2026-11-09 | TED v1.1 partition (census buckets) | `natcomms_v3_2026-11-08/partition_v11/` |
| K | 2026-11-18 | Unit structure DB (from ted100 / ted_redundant) and unit sum vectors | `pool_graph_2026-11-18/units*`, `unit_sums_prod.npy` |
| L | 2026-11-18 to 11-20 | Step 1 search: units all-against-all (8 chunks; paused 13:06-19:12 on 11-19) | `pool_graph_2026-11-18/edges/` |
| M | 2026-11-20 to 11-21 | Steps 1b-6 (`run_pipeline.sh`) | `nsf_pipeline_2026-11-19/s1_pairs ... s6_annotate` |
| N | 2026-11-21 | QC: merge purity, threshold sensitivity (`run_qc.sh`) | `qc_purity/`, `sensitivity/` |
| O | 2026-11-21 to 11-23 | Post-processing: precedent rule, superfamily-equivalents, chopping audit, census (`paper_data.py`), exemplars, failure breakdown, T-seed check | `paper/`, `qc_purity/sf_equivalents.tsv`, `s6_chopping_audit/` |

---

## 3. Stages in detail

### A. TED vs CATH S95 Foldseek search (used by HomCheck)
- Run by a colleague, not by our code. Script: `afdb_domain_ext/results/launch_all_batches_fs*.sh` (four variants, identical flags).
- Binary `/SAN/orengolab/af_esm/tools/foldseek/bin/foldseek` (version not readable by us).
- Target `cath_S95_v4.4.0_class123_fs_db`; queries `ted_<i>_100` (structure DBs).
- **`foldseek search --alignment-type 2 -s 10 -e 0.476641 -c 0.459063 --cov-mode 5 -a`**; `--max-seqs` not set (Foldseek default).
- Output columns: query, target, fident, evalue, qlen, tlen, qtmscore, ttmscore, qcov, tcov.
- **Methods: not stated.** The same flags appear in the Supplement only for the midnight-zone "deployed-depth rerun".

### C/D. HomCheck
- **Foldseek arm** (`analysis/pipelines/filter_ted_s95_foldseek_rank1.py`): the **first hit in Foldseek's output order** (not the best passing hit, not TM-reranked), then gates **E <= 0.05, min(qTM, tTM) >= 0.50, min(qcov, tcov) >= 0.60**. Coverage is Foldseek's qcov/tcov. Superfamily (H) if also E <= 0.01; topology (T) if 0.01 < E <= 0.05. Result: 278.2 M rank-1 hits, 201.1 M accepted.
- **ContrasTED arm**: nearest S95 neighbour by cosine distance; H if **d <= 0.25 and min(Lq, Lt) / max(Lq, Lt) >= 0.60**. The folder name `s95_knn1_d0.26948_len0.60` reflects an older cutoff; the join used 0.25 (`homcheck_c_fs/summary.json`).
- **Join** (`homcheck_c_fs_join.py`): agreed H = both give the same H; held = disagree, one H only, or ContrasTED H with Foldseek T; **T-seed = Foldseek T and no ContrasTED H**; neither = no H from either and no Foldseek T.
- Methods: Foldseek gates, ContrasTED gate (Methods "Assignment rule and conformal cutoff") and counts are stated. Search settings (A) and "first hit in output order" are not.

### F/G. Discovery pool
- Code: `analysis/pipelines/unassigned/quality_filter.py`, then `gather_subset.py`.
- Universe: the 119.25 M HomCheck-unassigned domains (neither + T-seeds).
- Pool = **not a T-seed** AND consensus **high** AND **mean pLDDT >= 70** AND packing density **> 10.333** AND normalised Rg **< 0.356** -> 32,494,520.
- Methods say "mean pLDDT above 70" and the census code uses > 70. **No domain has exactly 70**: rebuilding the pool with > 70 gives exactly 32,494,520 (`paper/checks.json`), so the two are equivalent for this data.
- Of the pool, 3,303,139 have a TED v1.1 superfamily (the control set); 11.5 M carry only a TED v1.1 fold label.
- Left out by the T-seed rule: 1,264,418 quality-passing T-seeds (`paper/tseed_precedent.json`).

### H. S50 clustering (MMseqs2 commit 8ef870f)
- `mmseqs` easy-cluster: **--min-seq-id 0.5, -c 0.9, --cov-mode 0 (both sequences), --cluster-mode 2 (greedy incremental), --cluster-reassign, --alignment-mode 3, -s 7.5**.
- Three domains listed twice after reassignment were deduplicated (the self-representative row was kept).
- Methods: "50% identity and 90% coverage". Coverage mode, cluster mode and sensitivity are not stated.

### I. Units (Foldseek commit 463739e, avx2 build)
- DB built with `mmseqs createdb` from **AA + 3Di FASTA of the S50 representatives** (no Calpha coordinates, so no TM-score in this step).
- **`foldseek cluster --alignment-type 2 -c 0.9 --cov-mode 0 --cluster-mode 0 (set cover) -e 1e-4 --min-seq-id 0`**, default sensitivity. E is fixed, not scaled with DB size.
- 10,317,062 representatives -> 7,021,343 units. A unit's representative is its Foldseek cluster representative.
- (`bh_merge` also ran a ContrasTED merge of these units at tau 0.20-0.35; **it is not used** by the discovery pipeline.)
- Methods: "Foldseek at 90% coverage and E < 1e-4". Set-cover mode, sequence-only (AA+3Di) input and alignment type are not stated.

### K. Unit structures and unit vectors
- Unit structure DB: 7,021,343 representative structures copied from TED's ted100 / ted_redundant Foldseek DBs (`subdb.out`; 0 missing).
- Unit sum vector = **sum of the members' 128-d embeddings** (production head). Unit-pair distance in step 1 = cosine distance between the normalised sums (= the unit mean directions).

### L. Step 1: fold-matched unit pairs (Foldseek 463739e)
- `pool_search.sh` (identical commands to `code/s1_search.sh`): units all-against-all in 8 query chunks.
- **`foldseek search -s 7.5 -e 10 -c 0.7 --cov-mode 0 --max-seqs 1000 -a`**, default alignment type (3Di+AA).
- **Pair rule: max(qTM, tTM) >= 0.5 AND qcov >= 0.7 AND tcov >= 0.7.** Coverage = (end - start + 1) / length, from the alignment.
- Unordered pairs deduplicated (best TM kept): 906,485,056. ContrasTED unit-pair distance computed on GPU (fp32, no TF32).
- Methods: stated correctly.

### M2. Step 2: average-linkage merge (`gavg`, C++)
- Links = step-1 pairs with unit-pair distance <= t. Clusters merge closest first while the **mean pairwise domain distance <= t**, computed exactly as 1 - S_A.S_B/(n_A n_B). This is exact because embeddings have unit norm.
- t = **0.35** (main); 0.30 and 0.40 run in parallel. At 0.35: 1,751,311 clusters, 585,215 with >= 2 S50 clusters.
- Methods: stated correctly. "A fold-matched unit pair within that distance" means the distance between the two units' mean embeddings; this could be said explicitly.

### M3. Step 3: structure against CATH (Foldseek 463739e)
- Clusters with >= 2 S50. Up to 3 representatives: the unit with the most domains, then farthest-point picks in ContrasTED space among the 20 largest units -> 1,341,536.
- **`foldseek search -s 9.5 -e 10 --max-seqs 2000 -a`** against `ref/s95_foldseek/db`. No coverage prefilter (`-c` not set).
- **Fold match (containment): (qcov >= 0.7 AND qTM >= 0.5) OR (tcov >= 0.7 AND tTM >= 0.5)**; a `symmetric` flag records the step-1 rule.
- A cluster has a CATH fold match if any representative matches. A novel fold = no match.
- Methods: stated correctly.

### M4a. One HMM per cluster (TEDLH recipe)
- Members: the cluster representative first, then up to 1,000 S50 representative sequences, largest S50 clusters first.
- If > 300 sequences: `mafft --retree 1 --maxiterate 0` (FFT-NS-1), then `hhfilter -M first -id 70`, keep the first 300, degapped.
- `mafft --auto`, then `hhfilter -M first -id 100` (query-anchored A3M), then `hhmake` (defaults). DB: ffindex a3m / hhm, plus `cstranslate -f -x 0.3 -c 4` for cs219.
- 585,213 of 585,215 built (2 MAFFT failures).
- Methods: stated. (A comment in `s4_msa_hmm_one.sh` says "MMseqs E-value order"; the actual order is S50 cluster size. This is a code comment only.)

### M4b. Profile search against TEDLH
- **`hhblits_omp -n 1 -p 90 -E 100 -z 1 -Z 10000 -B 0 -b 0`**, 8 CPU per shard; targets tedlh_class1-3.
- Coverage comes from the summary table: query span / query match columns; template span / template length (HMM columns).
- Methods: "HHblits (one iteration)". Other flags are not stated.

### M4c. Classification
- **Profile hit: prob >= 95 AND max(qcov, tcov) >= 0.7** (containment).
- Best hit per (cluster, SF): probability, then E-value, then score, then symmetric coverage.
- **known** = a profile hit AND a step-3 fold match to the **same superfamily** (assigned to the best such hit).
- **related** = a profile hit but no fold match to any profile-hit superfamily.
- **unassigned** = no profile hit. **no_hmm** = MSA failed (never novel).
- Result: 102,089 / 16,732 / 466,392 / 2.
- Methods: stated correctly.

### M4d + M5. Merging by profile homology
- Search: unassigned cluster HMMs against all cluster HMMs, with the **same hhblits flags**.
- **Merge link**: both clusters unassigned, prob >= 95, **min(qcov, tcov) >= 0.7**, reciprocal (both directions), **and a shared fold**.
- **Known link**: unassigned to known/related, prob >= 95, **max(qcov, tcov) >= 0.7**, one direction, **and a shared fold**.
- **Shared fold**:
  1. a step-1 pair between the two clusters (step-1 rule: both >= 70%, max TM >= 0.5; this is used for both link types and implies containment);
  2. otherwise a direct check between their step-3 representatives: **`foldseek search -s 9.5 -e 10 --max-seqs 4000 -a`** among the representatives of the clusters involved. The step-1 rule applies for merge links and the containment rule for known links.
- Groups = connected components of merge links. A group is related if any cluster has a known link, otherwise novel. A novel fold = no cluster in the group matched CATH in step 3.
- Methods: stated correctly.

### M6. Annotation and structural precedent
- Queries: step-3 representatives of clusters in novel groups with >= 2 S50 (933,115 units).
- **`foldseek search -s <9.5 TED novel folds, 9.5 CATH class 4, 7.5 ECOD F40, 7.5 PDB> -e 10 --max-seqs 1000 -a`**.
- `match` = containment either way. **`covered` = qcov >= 0.7 AND qTM >= 0.5** (TM normalised by the novel domain).
- **Structural precedent** (`s6_tiers.py`, post hoc) = any representative of the group is covered by an ECOD F40, PDB or CATH class 4 entry. Gene3D/Pfam and TED novel folds are reported, not used.
- **Membrane-like**: Kyte-Doolittle 19-residue window mean >= 1.6; group if >= 50% of S50 representatives have >= 1 segment.
- **no_precedent** = novel AND no precedent AND not membrane-like.
- Pfam / Gene3D: InterPro match counted if >= 50% of the match lies inside the TED chopping. Dominant = top entry covers >= 50% of in-UniProt representatives, with >= 2 of them.
- Superkingdom spread (Fig. 6c, exemplars): superkingdoms with >= 5% of the group's classified domains (`kingdom_shares.py`).
- Methods: stated correctly.

### N. QC
- **Merge purity** (`qc_purity.py`): known-cluster HMMs against all cluster HMMs (same hhblits flags); the merge rule applied unchanged among known clusters.
- **Sensitivity** (`sens_setup.py`): steps 3-6 rerun from the 0.30 clustering, and a **0.35 control, all restricted to clusters with >= 5 S50** (HMMs, merging, report, annotation). The 0.40 run was cancelled.
- Methods/Supplement: purity stated. Threshold comparison stated correctly (>= 5 S50 against the 0.35 control).

### O. Post-processing (no new searches unless stated)
- **Superfamily-equivalents** (`sf_equivalents.py`): calibrated on known clusters merged by the same rule. Estimators: global, size-matched (bins of group S50 size), no-giants (largest quarter of superfamilies by S50 excluded). 500 bootstrap resamples of superfamilies.
- **Chopping audit** (`s6_chopping_audit.py`):
  - greedy TEDLH tiling with prob >= 95, >= 30 columns and < 20% overlap;
  - near miss = prob >= 90 with max coverage >= 0.60;
  - flags taken in priority order.
- **Census** (`paper_data.py`, reordered 2026-11-23), first outcome that applies:
  1. ContrasTED SF;
  2. Foldseek-only SF;
  3. pool (with the pool outcome);
  4. short (< 6 SSEs, TED summary);
  5. failed quality;
  6. fold label only (TED v1.1 topology or HomCheck T-seed);
  7. other = 0.
- **Exemplars** (`exemplar_select.py`):
  - criteria: no precedent, >= 20 S50, novel fold, no chopping flag, >= 2 clusters, >= 2 superkingdoms at >= 5%, median pLDDT >= 85, no ECOD/PDB match in either direction;
  - counted with second cluster >= 5 S50 (39);
  - the third exemplar was chosen after rendering.
- **T-seed check** (`tseed_precedent.py`, 2026-11-23): the HomCheck rank-1 hit of each quality-passing T-seed, scored under the step-6 `covered` rule. 97.6% pass.

---

## 4. Every Foldseek step side by side

| Step | Purpose | Queries -> targets | Binary | Search flags | Rule applied afterwards |
|---|---|---|---|---|---|
| A / HomCheck | assign TED domains | 296 M TED -> CATH S95 c1-3 | af_esm build (version unknown) | `--alignment-type 2 -s 10 -e 0.476641 -c 0.459063 --cov-mode 5`, default max-seqs | **rank-1 only**; E <= 0.05, **min(qTM, tTM) >= 0.5, min(qcov, tcov) >= 0.6**; H if E <= 0.01 |
| I | units | 10.3 M S50 reps (AA+3Di only) | 463739e | `cluster --alignment-type 2 -c 0.9 --cov-mode 0 --cluster-mode 0 -e 1e-4`, default -s | set-cover membership (no TM) |
| L / step 1 | same fold within the pool | 7.02 M units <-> units | 463739e | `-s 7.5 -e 10 -c 0.7 --cov-mode 0 --max-seqs 1000` | **max(qTM, tTM) >= 0.5 AND both cov >= 0.7** |
| M3 / step 3 | fold match to CATH | 1.34 M reps -> CATH S95 c1-3 | 463739e | `-s 9.5 -e 10 --max-seqs 2000`, no -c | **containment**: (qcov >= 0.7 & qTM >= 0.5) or (tcov >= 0.7 & tTM >= 0.5) |
| M5 / rescue | shared fold where step 1 hit its cap | reps of linked clusters <-> each other | 463739e | `-s 9.5 -e 10 --max-seqs 4000`, no -c | step-1 rule for merge links; containment for known links |
| M6 | structural precedent | 933 k reps -> ECOD F40 / PDB / CATH c4 / TED NF | 463739e | `-s 7.5` (ECOD, PDB) or `-s 9.5` (CATH c4, TED NF), `-e 10 --max-seqs 1000`, no -c | **covered**: qcov >= 0.7 & qTM >= 0.5 (precedent); match = containment |
| Supp. support test | independent support for ContrasTED-only gains | 1,000 domains -> CATH S95 | (exhaustive) | exhaustive search | same-SF hit with TM >= 0.5, cov >= 0.6 |

**Answer to "was the fold search the same each time?" No.** There are four different "fold" rules, and the search settings differ:
1. HomCheck **topology**: rank-1 hit only, **min** of the two TM-scores >= 0.5 and **min** coverage >= 0.6, with E <= 0.05. This is the strictest on TM, the loosest on coverage, and depends on hit order.
2. **Same fold within the pool** (step 1, step-5 merges): **max** TM >= 0.5 with **both** coverages >= 0.7.
3. **Fold match to a reference** (step 3, known links, step-6 `match`): **containment**, >= 70% of either domain with TM normalised by that domain >= 0.5. This is deliberately the loosest, so any sign of a known relative excludes novelty.
4. **Covered** (structural precedent): >= 70% of the *novel* domain with TM normalised by it >= 0.5.

Sensitivity rises from 7.5 (pool all-against-all, ECOD, PDB) to 9.5 (CATH, CATH class 4, rescue) and 10 (HomCheck). Hit caps: 1,000 / 2,000 / 4,000 / default.

---

## 5. Points to fix or state (manuscript vs what ran)

1. **HomCheck Foldseek search settings are missing from the Methods.** It was a colleague's run (`-s 10 -e 0.476641 -c 0.459063 --cov-mode 5 --alignment-type 2`, default max-seqs, binary version unknown), and the rank-1 hit is taken in Foldseek output order before the gates. Add one sentence, and name the source of the search (and credit, if appropriate).
2. **Pool pLDDT: code >= 70, text > 70.** Equivalent here (verified: no domain at exactly 70). Either say ">= 70" or leave it, since the counts are identical. The pool ids file is named `..._plddt_gt70`.
3. **S50 and unit clustering details** are not stated: MMseqs2 cov-mode 0, cluster-mode 2, cluster-reassign, -s 7.5; Foldseek cluster in set-cover mode, AA+3Di (structure-derived 3Di), alignment type 2, default sensitivity, fixed E.
4. **HHblits flags** beyond "one iteration" are not stated (-p 90 -E 100 -z 1 -Z 10000; coverage from the summary table against HMM match columns).
5. **Different fold rules** (section 4) are each stated where used, but nowhere side by side. A reader may assume "fold match" means the same thing in HomCheck, step 1, step 3 and step 6. A short Supplementary table (section 4) would make this explicit.
6. **ContrasTED reference count**: 71,806 S95 domains (Methods) vs 71,831 in the Foldseek DB. 25 domains differ; check and state why (e.g. no embedding).
7. **Sensitivity analysis**: correctly described (Methods and Supplementary Table 20a: >= 5 S50, 0.35 control). The cancelled 0.40 run is not mentioned. That is acceptable, but the protocol figure lists 0.40 as a sensitivity threshold.
   Related: Supplementary Methods "Thresholds" speak of one "fold-match rule (TM >= 0.5 over >= 70% coverage)", which in practice is the step-1 rule in one place and the containment rule in another (point 5).
8. **Unit-pair distance** in the merge links is between unit mean embeddings; the Methods could say so.
9. Code comment in `s4_msa_hmm_one.sh` (member order) is wrong; no effect on results.
