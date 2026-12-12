# Leakage check for the random dish-level split of Nutrition5k (Section 4.6).
# For each random-split test dish, finds the time gap to the nearest training or validation dish.
# Kaggle inputs: the Nutrition5k dataset and predictions/random/predictions_random_rgbd_seed{0,42,123}.csv
import glob, os, re
import numpy as np
import pandas as pd

TARGETS = ["cal", "mass", "fat", "carb", "protein"]
MODEL = "ens3_shared"
GAPS = [60, 300, 900]  # seconds


def find(pattern):
    out = []
    for base in ["/kaggle/input", "."]:
        out += glob.glob(os.path.join(base, "**", pattern), recursive=True)
    return sorted(set(out))


# 1) All dishes with an overhead RGB and depth image
all_ids = set()
for rgb in find("rgb.png"):
    d = os.path.dirname(rgb)
    if os.path.exists(os.path.join(d, "depth_color.png")):
        m = re.search(r"(dish_\d+)", d)
        if m:
            all_ids.add(m.group(1))
print("Dishes with overhead RGB-D:", len(all_ids))
if not all_ids:
    raise FileNotFoundError("Nutrition5k imagery folder not found. Add the dataset as an input.")

# 2) RGB-D prediction files (recognized by their columns, not by file name)
need = {"seed", "dish_id", "model", "target", "y_true", "y_pred"}
files = []
for f in find("*.csv"):
    if "rgbonly" in os.path.basename(f).lower():
        continue
    try:
        cols = set(pd.read_csv(f, nrows=1).columns)
    except Exception:
        continue
    if need <= cols:
        files.append(f)
print("Prediction files used:", files)
if not files:
    print("\nAll CSV files in the input:")
    for f in find("*.csv"):
        print("  ", f)
    raise FileNotFoundError("RGB-D prediction files not found. Add predictions_random_rgbd_seed{0,42,123}.csv as input.")
P = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["seed", "dish_id", "model", "target"])
P = P[P.model == MODEL]
print("Seeds:", sorted(P.seed.unique()), "| test dishes per seed:", P.groupby("seed").dish_id.nunique().to_dict())


def ts(d):
    return int(d.split("_")[1])


# 3) Time gap from each test dish to the nearest training or validation dish
rows = []
for s, g in P.groupby("seed"):
    test = set(g.dish_id)
    missing = test - all_ids
    if missing:
        print(f"Seed {s}: WARNING, {len(missing)} test dishes have no imagery folder")
    trainval = np.sort(np.array([ts(d) for d in all_ids - test]))
    for d in test:
        t = ts(d)
        i = np.searchsorted(trainval, t)
        rows.append({"seed": s, "dish_id": d,
                     "gap_s": min(abs(t - trainval[j]) for j in (i - 1, i) if 0 <= j < len(trainval))})
G = pd.DataFrame(rows).set_index(["seed", "dish_id"])

w = P.pivot_table(index=["seed", "dish_id"], columns="target", values=["y_true", "y_pred"])
yt, yp = w["y_true"][TARGETS], w["y_pred"][TARGETS]


def mean_pmae(idx):
    # mean PMAE per seed, then averaged over seeds, as in the article (19.50% for all test dishes)
    idx = pd.MultiIndex.from_tuples(list(idx), names=["seed", "dish_id"])
    vals = []
    for s in sorted(set(idx.get_level_values(0))):
        ix = idx[idx.get_level_values(0) == s]
        vals.append(np.mean([100 * (yp.loc[ix, t] - yt.loc[ix, t]).abs().mean() / yt.loc[ix, t].mean() for t in TARGETS]))
    return np.mean(vals)


print("\nTime gap from test dish to nearest training/validation dish (s):")
print(G.gap_s.describe().round(1))
print(f"\nMean PMAE {MODEL}, all test dishes: {mean_pmae(G.index):.2f}%")
for g_ in GAPS:
    near, far = G.index[G.gap_s < g_], G.index[G.gap_s >= g_]
    line = f"gap < {g_:>4}s: {len(near):>4} near dishes, {len(far):>4} far dishes"
    if len(near) >= 10 and len(far) >= 10:
        line += f" | PMAE near {mean_pmae(near):.2f}% | PMAE far (near dishes excluded) {mean_pmae(far):.2f}%"
    print(line)

G.reset_index().to_csv("/kaggle/working/leakage_check.csv" if os.path.isdir("/kaggle/working") else "leakage_check.csv", index=False)
print("\nSaved leakage_check.csv")
