# TEDLH HH-suite3 baseline (isolated)

Search the Table 1 S20/S40 test domains against **TEDLH** profile HMMs with
HH-suite3, and transfer the CATH superfamily of the best hit.

TEDLH profiles are keyed `<CATH_SEED_DOMAIN>_<TED_ID>`, so gallery membership
is auditable — which matters, because **the published library contains most of
the test set**. Three galleries are scored; only one is reportable.

| Gallery | What it is | Reportable? |
|---|---|---|
| `trainonly` | profiles seeded by training-split domains only | **yes — main-text Table 1** |
| `full` | published class1+2+3, ~934k profiles | no — contains test domains |
| `lite` | published ~50k profiles, same CATH seeds as `full` | no — contains test domains |
| `full --exclude-self` | `full` minus the query's own profile | diagnostic only |

Cite: Alvarez-Carreño et al., *Bioinformatics* (2026) btag470;
figshare [10.6084/m9.figshare.28531754](https://doi.org/10.6084/m9.figshare.28531754).

## Results (2026-08-10, Prob ≥ 50, full roster)

| Gallery | Split | n | Answered | Acc_C | Acc_A | Acc_T | Acc_H (95% CI) |
|---|---|--:|--:|--:|--:|--:|---|
| **train-only** | S20 | 712 | 711 | 84.6 | 78.1 | 73.2 | **70.6** [67.3–73.9] |
| **train-only** | S40 | 769 | 768 | 87.9 | 81.4 | 76.3 | **74.6** [71.5–77.5] |
| full (leaky) | S20 | 712 | 712 | 94.1 | 91.3 | 89.9 | 89.0 [86.7–91.4] |
| full (leaky) | S40 | 769 | 768 | 93.4 | 91.4 | 88.8 | 87.9 [85.7–90.1] |
| full, self-excl | S20 | 712 | 711 | 90.6 | 86.7 | 83.7 | 81.5 [78.7–84.3] |
| full, self-excl | S40 | 769 | 768 | 90.5 | 86.7 | 83.2 | 81.8 [79.1–84.4] |
| lite (leaky) | S20 | 712 | 642 | 84.8 | 81.7 | 79.5 | 77.1 [73.9–80.2] |
| lite (leaky) | S40 | 769 | 715 | 87.6 | 83.6 | 80.4 | 78.3 [75.4–81.3] |

**Why the leaky numbers are so much higher.** `full` and `lite` cover the *same*
~50k CATH seed domains (`full` just carries ~18.6 TED-member profiles per seed
instead of one), and 64.7% / 68.0% of test domains are among those seeds. The
winning hit is the query's own profile for 40.9% / 43.0% of queries. Removing
the query's own profile recovers only about half the gap, because the splits
withheld 10,363 (S20) / 6,449 (S40) further domains from training for ≥20% /
≥40% identity to test — and those stay in the gallery. After self-exclusion,
44.0% / 29.6% of winning hits are still seeded by non-training domains.

**Coverage ceiling.** TEDLH spans 4,272 / 4,353 of the 5,223 / 5,324 training
superfamilies, so the correct answer is unreachable for 12.5% / 13.3% of
queries at any sensitivity. Supplementary Table S10 restricts every Table 1
method to the reachable subset (n=623 / 667):

| Method | S20 | S40 |
|---|--:|--:|
| TEDLH train-only | 80.7 | 86.1 |
| Foldseek | 85.7 | 86.7 |
| ContrasTED-AA∥3Di 1-NN | **94.5** | **94.9** |

## Isolation

- Lives only under `analysis/baselines/tedlh/` — no edits to `src/contrasted/`, no Hydra
  configs, no `pyproject.toml` deps.
- HH-suite binary + DBs staged on **SAN** (`.cache/tedlh/`).
- Reads split FASTAs read-only from the SAN repo.
- Writes `.hhr` / prediction TSVs under robin scratch `outputs/`.
- `/scratch0` is **node-local** (cs ≠ robin). Stage tools/DB on **SAN**; write
  `.hhr` on robin scratch.

## Workflow

```bash
# 1. Stage (internet) -- on cs
ssh cs && cd /SAN/orengolab/functional-families/contrasted
bash analysis/baselines/tedlh/stage_on_cs.sh        # HH-suite + lite
bash analysis/baselines/tedlh/stage_full_on_cs.sh   # class1/2/3 (~7.5 GB)

# 2. Build the train-only galleries (ffindex subset; .ffdata symlinked)
.venv/bin/python analysis/baselines/tedlh/build_trainonly_gallery.py --split S20
.venv/bin/python analysis/baselines/tedlh/build_trainonly_gallery.py --split S40

# 3. Search -- on robin, ~10 min per split at 32 workers
RUN_TAG=trainonly FULL_DIR=$PWD/.cache/tedlh/dbs/tedlh-trainonly-s20 \
  bash analysis/baselines/tedlh/run_parallel_full_robin.sh S20 32
RUN_TAG=trainonly FULL_DIR=$PWD/.cache/tedlh/dbs/tedlh-trainonly-s40 \
  bash analysis/baselines/tedlh/run_parallel_full_robin.sh S40 32

# 4. Score
.venv/bin/python analysis/baselines/tedlh/parse_hhr.py --split S20 --variant trainonly
.venv/bin/python analysis/baselines/tedlh/evaluate.py --split S20 --variant trainonly
.venv/bin/python analysis/baselines/tedlh/gallery_reachability.py --split S20

# 5. Manuscript tables (locally, once TSVs are pulled)
python analysis/tables/tedlh_comparison_tables.py
```

`RUN_TAG` keeps galleries from colliding — the resume guard trusts any existing
`.hhr`, so a train-only run must not land in the leaky run's directory.

Diagnostics reuse the existing `_full` searches, no re-search needed:

```bash
.venv/bin/python analysis/baselines/tedlh/parse_hhr.py --split S20 --variant full --exclude-self
.venv/bin/python analysis/baselines/tedlh/evaluate.py --split S20 --variant full --exclude-self
```

## Decision rule

- Tool: `hhblits -n 1` (single-sequence query).
- Top hit by **Probability** across class1/2/3; if Prob < `--min-prob`
  (default 50) → `no_hit`.
- Transfer CATH H from the hit name (`N.N.N.N|...`).
- Full-roster Acc_C/A/T/H; unanswered = wrong.

## Residual caveats on the train-only row

1. Profiles carry TED (AFDB) members that were never identity-filtered against
   the test sets. This is *gallery-level* fairness, not leakage-free.
2. Profile HMMs carry MSA depth the single-sequence retrieval rows lack. That is
   the method's design, not a defect — but it is not information parity.

See `PROVENANCE_TRAINONLY.txt` (Table 1), `PROVENANCE_FULL.txt` and
`PROVENANCE.txt` (superseded, Supplementary Table S11 only).
