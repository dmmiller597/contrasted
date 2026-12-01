"""A1 step 2: does embedding distance separate homologues from analogues?

PRESPEC A1. Logistic models are fitted on validation queries (each query has equal total
weight) and scored on test queries by the pooled within-query AUC (homologous against
analogous references of the same topology). Primary statistic: AUC(structure + trained
distance) - AUC(structure) on test, with a bootstrap over test topologies. Secondary:
the frozen-ProstT5 distance in place of the trained one, and AUCs within bins of
max(qTM, tTM).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reproduce/validation/homology"))
import statistics_by_stratum as st  # noqa: E402  (pooled within-stratum AUC terms)

HEAD = ROOT / "checkpoints/production/aa3di_s20_seed40_head.pt"  # trained (seed 40) distances
FROZEN = ROOT / "data/embeddings/cath-s100-aa3di-concat-s20"
STRUCTURE = ["qtm", "ttm", "cov_min", "log_bits"]
TM_BINS = [0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
BOOTSTRAP = 2000
SEED = 0


def load_embeddings(
    directory, ids_name="ids.txt", matrix="embeddings.npy", normalise=False
):
    ids = [line.split()[0] for line in open(directory / ids_name) if line.strip()]
    data = np.load(directory / matrix, mmap_mode="r")
    if normalise:
        data = np.asarray(data, dtype=np.float32)
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
    return {d: i for i, d in enumerate(ids)}, data


def trained_embeddings():
    """Seed-40 ContrasTED embeddings of the frozen AA||3Di S100 store."""
    sys.path.insert(0, str(ROOT / "src"))
    from contrasted.projection import ProjectionHead, project

    index, data = load_embeddings(FROZEN)
    return index, project(ProjectionHead.load(HEAD), data, desc=None).numpy()


def cosine_distance(index, data, a, b):
    ia = np.array([index[x] for x in a])
    ib = np.array([index[x] for x in b])
    return 1.0 - np.einsum("ij,ij->i", np.asarray(data[ia]), np.asarray(data[ib]))


def query_weights(frame):
    return 1.0 / frame.groupby("query")["query"].transform("size").to_numpy()


def fit_score(train, test, features):
    scaler = StandardScaler().fit(train[features])
    model = LogisticRegression(max_iter=1000)
    model.fit(
        scaler.transform(train[features]),
        train["homologous"],
        sample_weight=query_weights(train),
    )
    return model.decision_function(scaler.transform(test[features])), model


def auc_terms(frame, score):
    ids, u, w = st.stratified_auc_terms(
        score, frame["homologous"].to_numpy().astype(bool), frame["query"].to_numpy()
    )
    return ids, u, w


def topology_bootstrap(frame, terms, statistic, n=BOOTSTRAP, seed=SEED):
    """Percentile interval of statistic(per-query terms) resampling query topologies."""
    topo_of = frame.drop_duplicates("query").set_index("query")["topology"]
    ids = terms[0]
    topo = topo_of.loc[ids].to_numpy()
    unique = np.unique(topo)
    members = {t: np.flatnonzero(topo == t) for t in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        pick = np.concatenate([members[t] for t in rng.choice(unique, len(unique))])
        values.append(statistic(pick))
    return np.percentile(values, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    pairs = pd.read_csv(args.pairs, sep="\t")
    t_index, t_data = trained_embeddings()
    f_index, f_data = load_embeddings(FROZEN, normalise=True)
    have = pairs["query"].isin(t_index) & pairs["reference"].isin(t_index)
    have &= pairs["query"].isin(f_index) & pairs["reference"].isin(f_index)
    print(f"{len(pairs)} pairs; {int((~have).sum())} dropped for a missing embedding")
    pairs = pairs[have].copy()
    pairs["cov_min"] = pairs[["qcov", "tcov"]].min(axis=1)
    pairs["log_bits"] = np.log1p(pairs["bits"].clip(lower=0))
    pairs["max_tm"] = pairs[["qtm", "ttm"]].max(axis=1)
    pairs["d_trained"] = cosine_distance(
        t_index, t_data, pairs["query"], pairs["reference"]
    )
    pairs["d_frozen"] = cosine_distance(
        f_index, f_data, pairs["query"], pairs["reference"]
    )
    # keep queries with both classes after the drop
    both = pairs.groupby("query")["homologous"].agg(lambda s: 0 < s.sum() < len(s))
    pairs = pairs[pairs["query"].map(both)].copy()
    val, test = pairs[pairs.split == "val"], pairs[pairs.split == "test"]
    print(
        f"queries: val {val['query'].nunique()}, test {test['query'].nunique()}; "
        f"test pairs {len(test)} ({int(test.homologous.sum())} homologous)"
    )

    models = {
        "structure": STRUCTURE,
        "structure + trained distance": [*STRUCTURE, "d_trained"],
        "structure + frozen distance": [*STRUCTURE, "d_frozen"],
    }
    results, coefficients = {}, {}
    terms = {}
    for name, features in models.items():
        for split_name, (fit_on, score_on) in (
            ("test", (val, test)),
            ("val (in-fit)", (val, val)),
        ):
            score, model = fit_score(fit_on, score_on, features)
            ids, u, w = auc_terms(score_on, score)
            results[(name, split_name)] = float(u.sum() / w.sum())
            if split_name == "test":
                terms[name] = (ids, u, w)
                coefficients[name] = dict(
                    zip(features, model.coef_[0].round(3).tolist(), strict=True)
                )
    for name in ("trained distance alone", "frozen distance alone", "max TM alone"):
        column = {
            "trained distance alone": "d_trained",
            "frozen distance alone": "d_frozen",
            "max TM alone": "max_tm",
        }[name]
        sign = 1.0 if column == "max_tm" else -1.0
        ids, u, w = auc_terms(test, sign * test[column].to_numpy())
        results[(name, "test")] = float(u.sum() / w.sum())
        terms[name] = (ids, u, w)

    base = terms["structure"]
    summary = {
        "auc_test": {k[0]: v for k, v in results.items() if k[1] == "test"},
        "auc_val_in_fit": {k[0]: v for k, v in results.items() if k[1] != "test"},
        "coefficients_standardised": coefficients,
        "n_test_queries": int(test["query"].nunique()),
        "n_test_topologies": int(test["topology"].nunique()),
        "n_test_pairs": len(test),
    }
    for name in ("structure + trained distance", "structure + frozen distance"):
        ids, u, w = terms[name]
        assert list(ids) == list(base[0])
        diff = float(u.sum() / w.sum() - base[1].sum() / base[2].sum())
        lo, hi = topology_bootstrap(
            test,
            terms[name],
            lambda k, u=u, w=w: (
                u[k].sum() / w[k].sum() - base[1][k].sum() / base[2][k].sum()
            ),
        )
        summary[f"delta_auc: {name} - structure"] = {
            "value": diff,
            "ci95": [float(lo), float(hi)],
        }

    # secondary: within bins of max(qTM, tTM)
    bins = []
    test = test.assign(tm_bin=pd.cut(test["max_tm"], TM_BINS, right=False))
    for interval, frame in test.groupby("tm_bin", observed=True):
        ok = frame.groupby("query")["homologous"].agg(lambda s: 0 < s.sum() < len(s))
        frame = frame[frame["query"].map(ok)]
        if frame.empty:
            continue
        row = {
            "bin": str(interval),
            "queries": int(frame["query"].nunique()),
            "pairs": len(frame),
            "homologous": int(frame.homologous.sum()),
        }
        for column, sign in (("d_trained", -1.0), ("d_frozen", -1.0), ("max_tm", 1.0)):
            t = auc_terms(frame, sign * frame[column].to_numpy())
            lo, hi = topology_bootstrap(
                frame, t, lambda k, t=t: t[1][k].sum() / t[2][k].sum()
            )
            row[f"auc_{column}"] = float(t[1].sum() / t[2].sum())
            row[f"auc_{column}_ci"] = [float(lo), float(hi)]
        bins.append(row)
    summary["tm_bins_test"] = bins
    (out / "a1_summary.json").write_text(json.dumps(summary, indent=2))
    pairs.to_csv(out / "a1_pairs_with_distances.tsv.gz", sep="\t", index=False)
    print(
        json.dumps({k: v for k, v in summary.items() if k != "tm_bins_test"}, indent=1)
    )
    for row in bins:
        print(
            f"{row['bin']:12s} q={row['queries']:4d} pairs={row['pairs']:6d}  "
            f"AUC trained {row['auc_d_trained']:.3f} {row['auc_d_trained_ci']}  "
            f"frozen {row['auc_d_frozen']:.3f}  maxTM {row['auc_max_tm']:.3f}"
        )


if __name__ == "__main__":
    main()
