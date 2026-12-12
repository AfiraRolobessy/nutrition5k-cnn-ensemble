"""Cluster-bootstrap tests on the official split (Hypotheses 1, 2, 4; Table S1 rows for H1, H2, H4;
homogeneous ensembles). These are the tests reported in the article.

Test dishes are grouped into recording groups (dishes ordered by the timestamp in their identifier,
new group after a gap of more than 90 s; 167 groups). The bootstrap resamples groups 10,000 times and
recomputes PMAE with the target means in the denominator. The Wilcoxon test uses group means of the
per-dish normalized errors. Hypothesis 3 (RGB-D vs RGB-only) is in rgbonly_official_tests.py.

Run this script before rgbonly_official_tests.py, which reads its outputs.
Usage (from the analysis folder): python cluster_tests.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TARGETS = ["cal", "mass", "fat", "carb", "protein"]
SEEDS = [0, 42, 123]
N_BOOT = 10000


def path(*parts):
    return os.path.join(ROOT, *parts)


def recording_groups(dish_ids, gap_s=90):
    """Group index per dish: dishes sorted by timestamp, new group when the gap exceeds gap_s."""
    ts = np.array([int(d.split("_")[1]) for d in dish_ids])
    order = np.argsort(ts)
    groups = np.empty(len(dish_ids), int)
    groups[order] = np.cumsum(np.r_[0, np.diff(ts[order]) > gap_s])
    return groups


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1, running)
    return adjusted


# ---- data: one (y_true, y_pred) array pair of shape (dishes, 5) per seed and model
preds = pd.concat([pd.read_csv(path("predictions", "official", f"predictions_official_rgbd_seed{s}.csv"))
                   for s in SEEDS])
dish_ids = sorted(preds.dish_id.unique())
group_of = pd.Series(recording_groups(dish_ids), index=dish_ids)
group_of.rename("group").rename_axis("dish_id").to_csv(path("results", "test_groups.csv"))

arrays = {}
for (seed, model), g in preds.groupby(["seed", "model"]):
    w = g.pivot(index="dish_id", columns="target", values=["y_true", "y_pred"]).sort_index()
    arrays[(seed, model)] = (w["y_true"][TARGETS].values, w["y_pred"][TARGETS].values)

y_true = arrays[(0, "resnet50")][0]          # identical for all seeds on the official split
target_mean = y_true.mean(0)

# ---- bootstrap design: membership matrix (groups x dishes) and resampled group counts (N_BOOT x groups)
group = group_of.loc[dish_ids].values
n_groups = group.max() + 1
member = np.zeros((n_groups, len(dish_ids)))
member[group, np.arange(len(dish_ids))] = 1
rng = np.random.default_rng(20261123)
counts = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(N_BOOT)])
boot_ysum = counts @ (member @ y_true)       # N_BOOT x 5, denominator of PMAE in each resample


def abs_errors(model):
    """Absolute errors, shape (seeds, dishes, 5). 'homog_<model>' averages the three seed predictions first."""
    if model.startswith("homog_"):
        base = model[len("homog_"):]
        return np.abs(np.mean([arrays[(s, base)][1] for s in SEEDS], 0) - y_true)[None]
    return np.stack([np.abs(arrays[(s, model)][1] - y_true) for s in SEEDS])


def boot_pmae(errors):
    """PMAE per target in each bootstrap resample, averaged over seeds; shape (N_BOOT, 5)."""
    out = np.zeros((N_BOOT, 5))
    for e in errors:
        out += 100 * (counts @ (member @ e)) / boot_ysum
    return out / errors.shape[0]


def pmae(errors):
    """PMAE per target on the full test set, averaged over seeds; shape (5,)."""
    return (100 * errors.mean(1) / target_mean).mean(0)


def compare(a, b):
    """Difference a - b (percentage points) with 95% CI, bootstrap p and Wilcoxon p, per target and for the mean."""
    err_a, err_b = abs_errors(a), abs_errors(b)
    boot_diff = boot_pmae(err_a) - boot_pmae(err_b)
    diff = pmae(err_a) - pmae(err_b)
    out = {}
    for j, t in list(enumerate(TARGETS)) + [(None, "mean")]:
        d = diff.mean() if j is None else diff[j]
        bs = boot_diff.mean(1) if j is None else boot_diff[:, j]
        p_boot = max(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), 1 / N_BOOT)
        # Wilcoxon on recording-group means of the per-dish (normalized) error, averaged over seeds
        if j is None:
            dish_a, dish_b = (err_a / target_mean).mean(-1).mean(0), (err_b / target_mean).mean(-1).mean(0)
        else:
            dish_a, dish_b = err_a[:, :, j].mean(0), err_b[:, :, j].mean(0)
        group_a = (member @ dish_a) / member.sum(1)
        group_b = (member @ dish_b) / member.sum(1)
        out[t] = (d, *np.percentile(bs, [2.5, 97.5]), p_boot, stats.wilcoxon(group_a, group_b).pvalue)
    return out


# ---- Hypotheses 1, 2, 4 (mean PMAE) and the per-target rows of Table S1
COMPARISONS = [("ens3_shared", "resnet50", "H1"), ("ens3_shared", "pair_rn_eff_shared", "H2"),
               ("ens3_shared", "ens3_uniform", "H4a"), ("ens3_shared", "ens3_tw", "H4b"),
               ("ens3_tw", "ens3_uniform", "H4c")]
results = {h: compare(a, b) for a, b, h in COMPARISONS}

main = pd.DataFrame([[h, *results[h]["mean"]] for _, _, h in COMPARISONS],
                    columns=["h", "d", "lo", "hi", "pb", "pw"])
main["pbh"], main["pwh"] = holm(main.pb), holm(main.pw)
print(main.round(4).to_string())

s1 = pd.DataFrame([[h, t, *results[h][t]] for _, _, h in COMPARISONS for t in TARGETS],
                  columns=["h", "t", "d", "lo", "hi", "pb", "pw"])
s1["pbh"], s1["pwh"] = holm(s1.pb), holm(s1.pw)
print(s1.round(4).to_string())
main.to_csv(path("results", "cluster_main.csv"), index=False)
s1.to_csv(path("results", "cluster_S1.csv"), index=False)

# ---- homogeneous ensembles (one backbone, three seeds); exploratory, not Holm-corrected
print("--- homogeneous ensembles (mean PMAE, per target)")
for m in ["resnet50", "homog_resnet50", "homog_effnetb0", "homog_densenet121", "ens3_uniform", "ens3_shared"]:
    f = pmae(abs_errors(m))
    print(f"{m:20s} {f.mean():.2f}", " ".join(f"{x:.2f}" for x in f))

HOMOG = [("ens3_uniform", "homog_resnet50", "het-uniform vs RNx3"),
         ("ens3_shared", "homog_resnet50", "het-shared vs RNx3"),
         ("homog_resnet50", "resnet50", "RNx3 vs single RN")]
homog = pd.DataFrame([[name, *compare(a, b)["mean"]] for a, b, name in HOMOG],
                     columns=["c", "d", "lo", "hi", "pb", "pw"])
print(homog.round(4).to_string())
homog.to_csv(path("results", "homogeneous_ensembles.csv"), index=False)
print("groups", n_groups, "max", int(member.sum(1).max()))
