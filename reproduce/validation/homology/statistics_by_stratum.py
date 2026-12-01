"""Stratified statistics for residue-level enrichment (numpy/scipy only).

Residues are grouped into strata (domain, or domain x burial bin). `label` marks the
residues of interest (e.g. pathogenic positions) and `flag` a binary property (conserved
column).
  * cmh: Cochran-Mantel-Haenszel odds ratio and test of flag in label vs other residues;
  * hypergeometric_p: permutation p-value for a within-stratum label shuffle;
  * stratified_auc: pooled within-stratum Mann-Whitney AUC of a score, label vs other;
  * bootstrap_units: resample independent units (proteins/clusters) with replacement.
"""

import numpy as np
from scipy import stats


def stratum_tables(labels, flags, strata):
    """Per-stratum 2x2 counts -> (stratum ids, array (S, 4) of a, b, c, d).

    a = label & flag, b = label & not flag, c = other & flag, d = other & not flag.
    """
    labels, flags = np.asarray(labels, bool), np.asarray(flags, bool)
    ids, inverse = np.unique(np.asarray(strata), return_inverse=True)
    table = np.zeros((len(ids), 4))
    for column, mask in enumerate(
        (labels & flags, labels & ~flags, ~labels & flags, ~labels & ~flags)
    ):
        table[:, column] = np.bincount(inverse, weights=mask, minlength=len(ids))
    return ids, table


def mh_terms(table):
    """Per-stratum Mantel-Haenszel numerator and denominator (a*d/n, b*c/n)."""
    n = table.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = np.where(n > 0, table[:, 0] * table[:, 3] / n, 0.0)
        den = np.where(n > 0, table[:, 1] * table[:, 2] / n, 0.0)
    return num, den


def cmh(table):
    """CMH odds ratio, continuity-corrected chi-square p, observed and expected a."""
    a, b, c, d = table.T
    n = table.sum(axis=1)
    informative = n > 1
    expected = np.where(informative, (a + b) * (a + c) / np.where(n > 0, n, 1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = np.where(
            informative,
            (a + b) * (c + d) * (a + c) * (b + d) / (n**2 * np.where(n > 1, n - 1, 1)),
            0.0,
        )
    num, den = mh_terms(table)
    odds = num.sum() / den.sum() if den.sum() > 0 else np.inf
    if variance.sum() > 0:
        chi2 = (abs((a - expected).sum()) - 0.5) ** 2 / variance.sum()
        p = float(stats.chi2.sf(max(chi2, 0.0), 1))
    else:
        p = float("nan")
    return float(odds), p, float(a.sum()), float(expected.sum())


def hypergeometric_p(table, n_perm=100_000, seed=0):
    """One-sided p that label residues carry at least as many flags as chance.

    Shuffling labels within a stratum with fixed flags makes a ~ Hypergeometric, so the
    pooled null is a sum of independent draws.
    """
    rng = np.random.default_rng(seed)
    a, b, c, d = table.T.astype(int)
    flagged, unflagged, drawn = a + c, b + d, a + b
    keep = drawn > 0
    null = np.zeros(n_perm)
    for fl, un, dr in zip(flagged[keep], unflagged[keep], drawn[keep], strict=True):
        null += rng.hypergeometric(fl, un, dr, size=n_perm)
    observed = a.sum()
    return float((1 + (null >= observed).sum()) / (1 + n_perm)), float(null.mean())


def stratified_auc_terms(scores, labels, strata):
    """Per-stratum (U, n_label * n_other, stratum ids) for the pooled AUC."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    ids, inverse = np.unique(np.asarray(strata), return_inverse=True)
    u = np.zeros(len(ids))
    w = np.zeros(len(ids))
    for s in range(len(ids)):
        mask = inverse == s
        m = int(labels[mask].sum())
        k = int(mask.sum()) - m
        if m == 0 or k == 0:
            continue
        ranks = stats.rankdata(scores[mask])
        u[s] = ranks[labels[mask]].sum() - m * (m + 1) / 2
        w[s] = m * k
    return ids, u, w


def stratified_auc(scores, labels, strata):
    _, u, w = stratified_auc_terms(scores, labels, strata)
    return float(u.sum() / w.sum()) if w.sum() > 0 else float("nan")


def bootstrap_units(unit_of_stratum, per_stratum, statistic, n_boot=2000, seed=0):
    """Percentile CI of statistic(sums) with whole units resampled.

    unit_of_stratum: unit id per stratum; per_stratum: (S, k) additive terms;
    statistic: maps the k summed terms to a number.
    Returns (point estimate, low, high).
    """
    per_stratum = np.asarray(per_stratum, float)
    units, inverse = np.unique(np.asarray(unit_of_stratum), return_inverse=True)
    if len(units) == 0:
        return float("nan"), float("nan"), float("nan")
    per_unit = np.zeros((len(units), per_stratum.shape[1]))
    np.add.at(per_unit, inverse, per_stratum)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        len(units), np.full(len(units), 1 / len(units)), size=n_boot
    )
    sums = draws @ per_unit
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.array([statistic(row) for row in sums])
    boot = boot[np.isfinite(boot)]
    low, high = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
    return float(statistic(per_unit.sum(axis=0))), float(low), float(high)


def quantile_bins(values, n_bins=5):
    """Equal-count bin index (0..n_bins-1) by rank, ties broken by order."""
    values = np.asarray(values, float)
    ranks = stats.rankdata(values, method="ordinal") - 1
    return np.minimum((ranks * n_bins // len(values)).astype(int), n_bins - 1)


def connected_units(pairs):
    """Union-find over indices: pairs (i, j) that must share a unit -> unit id."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    return {x: find(x) for x in list(parent)}
