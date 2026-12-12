"""Supplementary test on the random dish-level split: RGB-D vs RGB-only for each configuration
(reported in Section 4.5 as the random-split comparison; Hypothesis 3 itself is tested on the official
split in rgbonly_official_tests.py). Each seed has its own test set; the bootstrap resamples dishes
within each seed.

Usage: python random_split_tests.py ../predictions/random
"""
import glob, os, sys
import numpy as np, pandas as pd
import common_random_split as S

HERE = os.path.dirname(os.path.abspath(__file__))


def main(folder):
    rgbd = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "*_rgbd_seed*.csv")))])
    rgb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "*_rgbonly_seed*.csv")))])
    rgb["model"] = "rgbonly_" + rgb.model
    W = S.wide(pd.concat([rgbd, rgb])); seeds = [0, 42, 123]
    S.RNG = np.random.default_rng(2026)
    rows = []
    for m in ["resnet50", "effnetb0", "densenet121", "ens3_uniform", "ens3_shared", "ens3_tw"]:
        d, lo, hi, pb, pw = S.compare(W, seeds, m, "rgbonly_" + m)
        rows.append([m, d, lo, hi, pb, pw])
    R = pd.DataFrame(rows, columns=["model", "diff_rgbd_minus_rgb", "ci_lo", "ci_hi", "p_boot", "p_wilcoxon"])
    print(R.round(4).to_string()); R.to_csv(os.path.join(HERE, "..", "results", "random_split_depth_tests.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "predictions", "random"))
