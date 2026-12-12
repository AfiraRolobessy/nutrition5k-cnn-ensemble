"""Descriptive tables (Tables 3, 4, 6) and seed-level paired t-tests on the official split.

NOTE: the bootstrap and Wilcoxon tests in this script resample individual dishes. The article
reports cluster-bootstrap tests over recording groups, which are computed by cluster_tests.py
(Hypotheses 1, 2, 4) and rgbonly_official_tests.py (Hypothesis 3). The dish-level results are
kept for comparison in results/*_dishlevel.csv.

All seeds share the same 503 test dishes. Errors of each dish are averaged over seeds.
Paired bootstrap (10,000 resamples of dishes), Wilcoxon signed-rank test on per-dish
normalized errors, seed-level paired t-test, Holm correction.

Usage: python official_split_tests.py ../predictions/official
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
T = ["cal", "mass", "fat", "carb", "protein"]
SEEDS = [0, 42, 123]
B = 10000
COMP = [("ens3_shared", "resnet50", "H1"), ("ens3_shared", "pair_rn_eff_shared", "H2"),
        ("ens3_shared", "ens3_uniform", "H4a"), ("ens3_shared", "ens3_tw", "H4b"),
        ("ens3_tw", "ens3_uniform", "H4c")]


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); out[i] = min(1, run)
    return out


def load(folder):
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "*_rgbd_seed*.csv")))])
    W = {}
    for (s, m), g in D.groupby(["seed", "model"]):
        w = g.pivot(index="dish_id", columns="target", values=["y_true", "y_pred"]).sort_index()
        W[(s, m)] = (w.index.values, w["y_true"][T].values, w["y_pred"][T].values)
    ids = W[(SEEDS[0], "resnet50")][0]
    assert all((v[0] == ids).all() for v in W.values()), "test sets differ between seeds"
    return D, W, W[(SEEDS[0], "resnet50")][1]


def main(folder):
    D, W, yt = load(folder); n = len(yt); rng = np.random.default_rng(2026)
    ae = lambda m: np.stack([np.abs(W[(s, m)][2] - yt) for s in SEEDS])          # seeds x n x 5
    pm = lambda A, ix: (100 * A[:, ix].mean(1) / yt[ix].mean(0)).mean(-1).mean(0)  # mean PMAE

    # Table of mean +- SD over seeds
    tab = {}
    for m in sorted(D.model.unique()):
        per = np.array([[100 * np.abs(W[(s, m)][2][:, j] - yt[:, j]).mean() / yt[:, j].mean() for j in range(5)] for s in SEEDS])
        per = np.c_[per, per.mean(1)]
        tab[m] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(per.mean(0), per.std(0, ddof=1))]
    print(pd.DataFrame(tab, index=T + ["mean"]).T.to_string(), "\n")

    rows = []
    for a, b, h in COMP:
        A, Bm = ae(a), ae(b); full = np.arange(n)
        bs = np.array([pm(A, ix) - pm(Bm, ix) for ix in (rng.integers(0, n, n) for _ in range(B))])
        pb = max(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), 1 / B)
        mu = yt.mean(0)
        pw = stats.wilcoxon((A / mu).mean(-1).mean(0), (Bm / mu).mean(-1).mean(0)).pvalue
        pt = stats.ttest_rel([pm(A[[k]], full) for k in range(3)], [pm(Bm[[k]], full) for k in range(3)]).pvalue
        rows.append([h, a, b, pm(A, full) - pm(Bm, full), *np.percentile(bs, [2.5, 97.5]), pb, pw, pt])
    R = pd.DataFrame(rows, columns=["hyp", "A", "B", "diff_pp", "ci_lo", "ci_hi", "p_boot", "p_wilcoxon", "p_seed_t"])
    R["p_boot_holm"], R["p_wilcoxon_holm"] = holm(R.p_boot), holm(R.p_wilcoxon)
    print(R.round(4).to_string(), "\n"); R.to_csv(os.path.join(HERE, "..", "results", "official_split_tests_dishlevel.csv"), index=False)

    # Table S1: per-target tests, Holm over 25
    rows = []
    for a, b, h in COMP:
        A, Bm = ae(a), ae(b)
        for j, t in enumerate(T):
            f = lambda X, ix: 100 * X[:, ix, j].mean(1).mean() / yt[ix, j].mean()
            bs = np.array([f(A, ix) - f(Bm, ix) for ix in (rng.integers(0, n, n) for _ in range(B))])
            pb = max(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), 1 / B)
            pw = stats.wilcoxon(A[:, :, j].mean(0), Bm[:, :, j].mean(0)).pvalue
            rows.append([h, t, f(A, np.arange(n)) - f(Bm, np.arange(n)), *np.percentile(bs, [2.5, 97.5]), pb, pw])
    S = pd.DataFrame(rows, columns=["hyp", "target", "diff_pp", "ci_lo", "ci_hi", "p_boot", "p_wilcoxon"])
    S["p_boot_holm"], S["p_wilcoxon_holm"] = holm(S.p_boot), holm(S.p_wilcoxon)
    print(S.round(4).to_string()); S.to_csv(os.path.join(HERE, "..", "results", "table_S1_dishlevel.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "predictions", "official"))
