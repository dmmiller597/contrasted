"""Weighted ratios with unit-level (protein / superfamily) bootstrap intervals."""
import numpy as np
import pandas as pd


def wratio_ci(df, num, den, weight="weight", unit="acc", n_boot=1000, seed=20261112, level=0.95):
    """sum(w*num)/sum(w*den) with a percentile bootstrap that resamples whole units."""
    w = df[weight].to_numpy(float)
    n = df[num].to_numpy(float) * w
    d = df[den].to_numpy(float) * w
    if d.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    g = pd.DataFrame({"u": df[unit].to_numpy(), "n": n, "d": d}).groupby("u").sum()
    gn, gd = g["n"].to_numpy(), g["d"].to_numpy()
    est = gn.sum() / gd.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    bn, bd = gn[idx].sum(1), gd[idx].sum(1)
    ok = bd > 0
    r = bn[ok] / bd[ok]
    a = (1 - level) / 2
    return est, np.quantile(r, a), np.quantile(r, 1 - a), int(df[den].sum())


def summarise(df, by, num, den, **kw):
    rows = []
    for key, sub in df.groupby(by, observed=True):
        est, lo, hi, n = wratio_ci(sub, num, den, **kw)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key, strict=True)), "n": n, "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)
