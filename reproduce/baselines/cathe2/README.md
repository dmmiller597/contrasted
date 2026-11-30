# CATHe2-style supervised ANN baseline

Isolated PyTorch reimplementation of the CATHe2 feed-forward CATH superfamily
classifier ([Mouret & Abbass 2025](https://doi.org/10.1093/biomethods/bpaf080)),
retrained on ContrasTED S20/S40 splits for Table 1.

**Decision rule:** softmax over training-set superfamilies (not 1-NN/centroid
retrieval). Table group: Supervised ANN; Mode: softmax.

## Files

| File | Role |
|------|------|
| `model.py` | 2× Dense(2048)+LeakyReLU+BN+Dropout ANN |
| `data_io.py` | Slice concat store by split ids / modality |
| `train.py` | Train + checkpoint |
| `predict.py` | Table-1 TSV |
| `evaluate.py` | Full-roster C/A/T/H + bootstrap |
| `run_one.sh` | One split×modality job (defaults = tuned HPs) |

## Tuned hyperparameters (S20 concat val sweep)

`lr=3e-4`, `dropout=0.5`, `weight_decay=1e-4` (AdamW). Architecture matches
CATHe2 (2 blocks, hidden 2048); batch 4096; early-stop patience 30.

## Robin

```bash
STORE=/scratch0/dmiller/contrasted/embeddings/cath-s100-aa3di-concat-s20s40
OUT_ROOT=/scratch0/dmiller/contrasted/outputs/classification_accuracy
bash analysis/baselines/cathe2/run_one.sh S20 concat 0
```

Override HPs via `LR`, `DROPOUT`, `WEIGHT_DECAY` if needed.
