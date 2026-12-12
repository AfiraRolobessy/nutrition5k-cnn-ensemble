"""Compare models trained on the random dish-level split and on the official split
on the test dishes that belong to both test sets (Section 4.6, Table 8).
Confidence intervals use a cluster bootstrap over recording groups formed on the common dishes
(new group after a gap of more than 90 s).

Usage: python split_comparison.py ../predictions/random ../predictions/official
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
T = ["cal", "mass", "fat", "carb", "protein"]


def recording_groups(dish_ids, gap_s=90):
    """Order the dishes by the timestamp in their identifier; a new group starts after a gap > gap_s."""
    ts = pd.Series(sorted(set(dish_ids))).str.extract(r"(\d+)")[0].astype(np.int64)
    order = ts.sort_values()
    gid = np.cumsum(np.r_[0, np.diff(order.values) > gap_s])
    lut = dict(zip("dish_" + order.astype(str), gid))
    return np.array([lut[d] for d in dish_ids])


def read(folder, pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, pattern)))])


def main(rand_dir, off_dir):
    old, new = read(rand_dir, "*_rgbd_seed*.csv"), read(off_dir, "*_rgbd_seed*.csv")
    official_test = set(new.dish_id)
    rng = np.random.default_rng(20261123)

    for model in ["ens3_shared", "resnet50"]:
        rows = []
        for s in [0, 42, 123]:
            o = old[(old.seed == s) & (old.model == model)]
            n = new[(new.seed == s) & (new.model == model)]
            common = sorted(set(o.dish_id) & official_test)
            po = o[o.dish_id.isin(common)].pivot(index="dish_id", columns="target", values=["y_true", "y_pred"])
            pn = n[n.dish_id.isin(common)].pivot(index="dish_id", columns="target", values=["y_true", "y_pred"]).loc[po.index]
            yt = po["y_true"][T]
            assert np.allclose(yt.values, pn["y_true"][T].values)
            rows.append(pd.concat([(po["y_pred"][T] - yt).abs().add_prefix("o_"),
                                   (pn["y_pred"][T] - yt).abs().add_prefix("n_"), yt.add_prefix("y_")], axis=1))
        g = pd.concat(rows)
        pm = lambda h, p: np.mean([100 * h[f"{p}_{t}"].mean() / h[f"y_{t}"].mean() for t in T])
        # cluster bootstrap over recording groups (all dish-seed observations of a group are drawn together)
        gid = recording_groups(g.index); ug = np.unique(gid); rows_of = {k: np.where(gid == k)[0] for k in ug}
        bs = [pm(h, "o") - pm(h, "n") for h in (g.iloc[np.concatenate([rows_of[k] for k in ug[rng.integers(0, len(ug), len(ug))]])] for _ in range(10000))]
        mu = np.array([g[f"y_{t}"].mean() for t in T])
        p = stats.wilcoxon((g[[f"o_{t}" for t in T]].values / mu).mean(1), (g[[f"n_{t}" for t in T]].values / mu).mean(1)).pvalue
        print(f"{model}: {len(g)} dish-seed pairs ({g.index.nunique()} dishes, {len(ug)} groups) | random-split model {pm(g,'o'):.2f}% "
              f"| official-split model {pm(g,'n'):.2f}% | diff {pm(g,'o')-pm(g,'n'):.2f} "
              f"[{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}] | Wilcoxon p = {p:.2g}")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else [os.path.join(HERE, "..", "predictions", "random"),
                                                          os.path.join(HERE, "..", "predictions", "official")]))
