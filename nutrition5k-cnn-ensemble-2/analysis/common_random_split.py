"""Helper functions for the random dish-level split, used by random_split_tests.py.

On the random split each seed has its own test set, so compare() resamples dishes within each seed
(paired bootstrap, stratified by seed) and applies the Wilcoxon test to the per-dish normalized errors.
Input: long-format predictions with the columns seed, dish_id, model, target, y_true, y_pred.
"""
import numpy as np
from scipy import stats

TARGETS = ["cal", "mass", "fat", "carb", "protein"]
N_BOOT = 10000
RNG = np.random.default_rng(2026)   # random_split_tests.py resets this before testing


def pmae(y_true, y_pred):
    return 100 * np.mean(np.abs(y_pred - y_true)) / np.mean(y_true)


def wide(df):
    """Per (seed, model): arrays of shape (n_dishes, 5) aligned by dish_id."""
    out = {}
    for (s, m), g in df.groupby(["seed", "model"]):
        t = g.pivot(index="dish_id", columns="target", values="y_true")[TARGETS].sort_index()
        p = g.pivot(index="dish_id", columns="target", values="y_pred")[TARGETS].sort_index()
        out[(s, m)] = (t.index.values, t.values, p.values)
    return out


def mean_pmae(yt, yp):
    return np.mean([pmae(yt[:, j], yp[:, j]) for j in range(5)])


def compare(W, seeds, a, b):
    """Paired bootstrap over dishes (stratified by seed) + Wilcoxon on per-dish error."""
    diffs_obs, boot, ea_all, eb_all = [], np.zeros(N_BOOT), [], []
    for s in seeds:
        ida, yt, pa = W[(s, a)]
        idb, ytb, pb = W[(s, b)]
        assert np.array_equal(ida, idb), f"dish mismatch seed {s}"
        n = len(ida)
        diffs_obs.append(mean_pmae(yt, pa) - mean_pmae(yt, pb))
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        for k in range(N_BOOT):
            i = idx[k]
            boot[k] += mean_pmae(yt[i], pa[i]) - mean_pmae(yt[i], pb[i])
        # per-dish normalized absolute error, averaged over the 5 targets
        mu = yt.mean(axis=0)
        ea_all.append((np.abs(pa - yt) / mu).mean(axis=1))
        eb_all.append((np.abs(pb - yt) / mu).mean(axis=1))
    boot /= len(seeds)
    d = np.mean(diffs_obs)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = min(1.0, 2 * min((boot >= 0).mean(), (boot <= 0).mean()))
    p_boot = max(p_boot, 1 / N_BOOT)
    w = stats.wilcoxon(np.concatenate(ea_all), np.concatenate(eb_all))
    return d, lo, hi, p_boot, w.pvalue
