"""Hypothesis 3 (RGB-D vs RGB-only) on the official split, Table 7, the six-comparison Holm family
(H1, H2, H3, H4a-c), and the 30 per-target tests of Table S1 (Online Resource 1).

Uses the same recording groups and cluster bootstrap as cluster_tests.py, which must be run first
(this script reads results/test_groups.csv, cluster_main.csv, and cluster_S1.csv).
Usage (from the analysis folder): python rgbonly_official_tests.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TARGETS = ["cal", "mass", "fat", "carb", "protein"]
SEEDS = [0, 42, 123]
N_BOOT = 10000
MODELS = ["resnet50", "effnetb0", "densenet121", "ens3_uniform", "ens3_shared", "ens3_tw",
          "pair_rn_eff_shared", "pair_rn_dn_tw"]


def path(*parts):
    return os.path.join(ROOT, *parts)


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


# ---- data: RGB-D models keep their names, RGB-only models get the prefix 'rgb_'
rgbd = pd.concat([pd.read_csv(path("predictions", "official", f"predictions_official_rgbd_seed{s}.csv"))
                  for s in SEEDS])
rgb = pd.concat([pd.read_csv(path("predictions", "official", f"predictions_official_rgbonly_seed{s}.csv"))
                 for s in SEEDS])
rgb["model"] = "rgb_" + rgb.model
preds = pd.concat([rgbd, rgb])
group_of = pd.read_csv(path("results", "test_groups.csv")).set_index("dish_id").group

arrays = {}
for (seed, model), g in preds.groupby(["seed", "model"]):
    w = g.pivot(index="dish_id", columns="target", values=["y_true", "y_pred"]).sort_index()
    arrays[(seed, model)] = (w["y_true"][TARGETS].values, w["y_pred"][TARGETS].values)

dish_ids = sorted(rgbd.dish_id.unique())
y_true = arrays[(0, "resnet50")][0]
assert all(np.allclose(arrays[(s, "rgb_resnet50")][0], y_true) for s in SEEDS), "RGB-only test dishes differ"
target_mean = y_true.mean(0)

# ---- bootstrap design, identical to cluster_tests.py (same groups and random seed)
group = group_of.loc[dish_ids].values
n_groups = group.max() + 1
member = np.zeros((n_groups, len(dish_ids)))
member[group, np.arange(len(dish_ids))] = 1
rng = np.random.default_rng(20261123)
counts = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(N_BOOT)])
boot_ysum = counts @ (member @ y_true)


def abs_errors(model):
    """Absolute errors, shape (seeds, dishes, 5)."""
    return np.stack([np.abs(arrays[(s, model)][1] - y_true) for s in SEEDS])


def boot_pmae(errors):
    """PMAE per target in each bootstrap resample, averaged over seeds; shape (N_BOOT, 5)."""
    out = np.zeros((N_BOOT, 5))
    for e in errors:
        out += 100 * (counts @ (member @ e)) / boot_ysum
    return out / errors.shape[0]


def pmae_per_seed(errors):
    """PMAE per seed and target on the full test set; shape (seeds, 5)."""
    return 100 * errors.mean(1) / target_mean


def compare(a, b):
    """a - b with 95% CI, bootstrap p, Wilcoxon p (group means), and seed-level paired t-test p."""
    err_a, err_b = abs_errors(a), abs_errors(b)
    boot_diff = boot_pmae(err_a) - boot_pmae(err_b)
    seed_a, seed_b = pmae_per_seed(err_a), pmae_per_seed(err_b)
    diff = seed_a.mean(0) - seed_b.mean(0)
    out = {}
    for j, t in list(enumerate(TARGETS)) + [(None, "mean")]:
        d = diff.mean() if j is None else diff[j]
        bs = boot_diff.mean(1) if j is None else boot_diff[:, j]
        p_boot = max(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), 1 / N_BOOT)
        if j is None:
            dish_a, dish_b = (err_a / target_mean).mean(-1).mean(0), (err_b / target_mean).mean(-1).mean(0)
            sa, sb = seed_a.mean(1), seed_b.mean(1)
        else:
            dish_a, dish_b = err_a[:, :, j].mean(0), err_b[:, :, j].mean(0)
            sa, sb = seed_a[:, j], seed_b[:, j]
        group_a = (member @ dish_a) / member.sum(1)
        group_b = (member @ dish_b) / member.sum(1)
        out[t] = (d, *np.percentile(bs, [2.5, 97.5]), p_boot,
                  stats.wilcoxon(group_a, group_b).pvalue, stats.ttest_rel(sa, sb).pvalue)
    return out


# ---- Table 7: PMAE per target, mean ± SD over seeds
rows = []
for m in MODELS:
    for label, key in [("RGB-D", m), ("RGB-only", "rgb_" + m)]:
        f = pmae_per_seed(abs_errors(key))
        rows.append([m, label] + [f"{f[:, j].mean():.2f} ± {f[:, j].std(ddof=1):.2f}" for j in range(5)]
                    + [f"{f.mean(1).mean():.2f} ± {f.mean(1).std(ddof=1):.2f}"])
table7 = pd.DataFrame(rows, columns=["model", "input"] + TARGETS + ["mean"])
print(table7.to_string())
table7.to_csv(path("results", "official_rgbonly", "table7_official.csv"), index=False)

print("per-seed mean PMAE")
for m in MODELS:
    print(m, [round(pmae_per_seed(abs_errors(m))[i].mean(), 2) for i in range(3)],
          [round(pmae_per_seed(abs_errors("rgb_" + m))[i].mean(), 2) for i in range(3)])

# ---- RGB-D vs RGB-only for every configuration (H3 is the ens3_shared row)
results = {m: compare(m, "rgb_" + m) for m in MODELS}
h3_main = pd.DataFrame([[m, *results[m]["mean"]] for m in MODELS],
                       columns=["model", "d", "lo", "hi", "pb", "pw", "pt"])
h3_main["pbh_8"] = holm(h3_main.pb)
print(h3_main.round(4).to_string())
h3_main.to_csv(path("results", "official_rgbonly", "h3_main.csv"), index=False)

h3_targets = pd.DataFrame([["ens3_shared", t, *results["ens3_shared"][t]] for t in TARGETS],
                          columns=["model", "t", "d", "lo", "hi", "pb", "pw", "pt"])
h3_targets["pbh"], h3_targets["pwh"] = holm(h3_targets.pb), holm(h3_targets.pw)
print(h3_targets.round(4).to_string())
h3_targets.to_csv(path("results", "official_rgbonly", "h3_targets.csv"), index=False)

# ---- Holm family of the six pre-specified comparisons (H1, H2, H4a-c from cluster_tests.py, plus H3)
family = pd.read_csv(path("results", "cluster_main.csv"))[["h", "d", "lo", "hi", "pb", "pw"]]
h3 = h3_main[h3_main.model == "ens3_shared"].iloc[0]
family.loc[len(family)] = ["H3", h3.d, h3.lo, h3.hi, h3.pb, h3.pw]
family["pbh"], family["pwh"] = holm(family.pb), holm(family.pw)
print(family.round(4).to_string())
family.to_csv(path("results", "official_rgbonly", "family6.csv"), index=False)

# ---- recording groups in which depth lowers the error, and per-seed differences (ens3_shared)
err_d, err_r = abs_errors("ens3_shared"), abs_errors("rgb_ens3_shared")
group_d = (member @ (err_d / target_mean).mean(-1).mean(0)) / member.sum(1)
group_r = (member @ (err_r / target_mean).mean(-1).mean(0)) / member.sum(1)
print("groups depth better", (group_d < group_r).sum(), "/", n_groups)
print("per-seed diff ens3_shared",
      (pmae_per_seed(err_d).mean(1) - pmae_per_seed(err_r).mean(1)).round(2))

# ---- Table S1: 30 per-target tests (25 from cluster_tests.py + 5 for H3), Holm over all 30
s1_25 = pd.read_csv(path("results", "cluster_S1.csv"))[["h", "t", "d", "lo", "hi", "pb", "pw"]]
s1_h3 = h3_targets.rename(columns={"model": "h"})[["h", "t", "d", "lo", "hi", "pb", "pw"]]
s1_h3["h"] = "H3"
s1_30 = pd.concat([s1_25, s1_h3], ignore_index=True)
s1_30["pbh"], s1_30["pwh"] = holm(s1_30.pb), holm(s1_30.pw)
print(s1_30.round(4).to_string())
s1_30.to_csv(path("results", "official_rgbonly", "S1_30.csv"), index=False)

# check: adding the five H3 tests should not change which of the 25 earlier tests are significant
s1_old = pd.read_csv(path("results", "cluster_S1.csv"))
print("sig changes bootstrap:", ((s1_old.pbh < .05) != (s1_30.pbh[:25] < .05)).sum(),
      "wilcoxon:", ((s1_old.pwh < .05) != (s1_30.pwh[:25] < .05)).sum())
