# Late-fusion ensembles of dual-branch RGB-D CNNs on Nutrition5k

Code, per-dish test predictions, and analysis scripts for the article
"Late-Fusion Ensembles of Dual-Branch CNNs for RGB-D Nutrient Estimation on the Official Nutrition5k Split".

## Contents

| Folder | Content |
|---|---|
| `notebooks/official_split.ipynb` | Training notebook (Kaggle, Tesla T4). Trains ResNet-50, EfficientNet-B0, and DenseNet-121 dual-branch RGB-D regressors, fits the late-fusion ensembles on the validation set, and saves test predictions. `SEED`, `USE_DEPTH`, and `SPLIT_MODE` are set in the configuration cell. |
| `notebooks/random_split_rgbonly.ipynb` | Notebook for the RGB-only models on the random dish-level split (supplementary comparison in Section 4.5). |
| `predictions/official/` | Test predictions on the official Nutrition5k split (503 dishes, seeds 0, 42, 123). |
| `predictions/random/` | Test predictions on the random dish-level split (325 dishes per seed), RGB-D and RGB-only. |
| `analysis/` | Statistical analysis and figures. |
| `results/` | Outputs of the analysis scripts. |
| `figures/` | Fig. 3, Fig. 4, and Fig. 5 of the article. |

Prediction files have the columns `seed, dish_id, model, target, y_true, y_pred`.
Models: `resnet50`, `effnetb0`, `densenet121`, `ens3_uniform`, `ens3_shared`, `ens3_tw`,
`pair_rn_eff_shared`, `pair_rn_dn_tw`. Targets: `cal`, `mass`, `fat`, `carb`, `protein`.
In the random-split RGB-D files, `pair_rn_eff_shared` was computed after training from the
member predictions with the shared weights selected on the validation set of each seed.

## Data split

The main experiments use the official Nutrition5k split (`depth_train_ids.txt`, `depth_test_ids.txt`),
which keeps all incremental scans of a plate in one subset. The validation set is drawn from the
official training set by recording group (dishes ordered by the timestamp in their identifier; a new
group starts after a gap of more than 90 s). The random dish-level split, which does not group
incremental scans, is used only to measure the effect of the split.

## Reproducing the analysis

```bash
pip install numpy pandas scipy matplotlib
cd analysis
# run cluster_tests.py first: rgbonly_official_tests.py reads its outputs
python cluster_tests.py              # Hypotheses 1, 2, 4, homogeneous ensembles, Table S1 rows (cluster bootstrap, 167 groups)
python rgbonly_official_tests.py     # Hypothesis 3, Table 7, six-comparison Holm family, Table S1 (30 tests)
python official_split_tests.py ../predictions/official     # Tables 3, 4, 6 and seed-level paired t-tests
python split_comparison.py ../predictions/random ../predictions/official   # Table 8, common test dishes (101 groups)
python make_figures.py ../predictions/official             # Fig. 3, 4, 5
python random_split_tests.py ../predictions/random         # RGB-D vs RGB-only on the random split (supplementary)
```

All p-values and confidence intervals reported in the article come from `cluster_tests.py`,
`rgbonly_official_tests.py`, and `split_comparison.py`, which resample recording groups.
`official_split_tests.py` also prints dish-level bootstrap results; these are kept for comparison
in `results/*_dishlevel.csv` and are not the values reported in the article.

`common_random_split.py` contains the helper functions used by `random_split_tests.py`.
The scripts can also be run from the repository root (paths are resolved relative to each script).

`leakage_check.py` runs on Kaggle with the Nutrition5k dataset attached and reports, for each
random-split test dish, the time gap to the nearest training or validation dish.

## Training

Open `notebooks/official_split.ipynb` on Kaggle with the Nutrition5k dataset as input, a GPU, and
Internet enabled (the official split files are downloaded from the Nutrition5k bucket). Set `SEED`
(0, 42, 123), `USE_DEPTH` (True for RGB-D, False for RGB-only), and `SPLIT_MODE` ("official"), then run all cells.

## Data

Nutrition5k: https://github.com/google-research-datasets/Nutrition5k

## RGB-only ablation on the official split (Hypothesis 3)

- `predictions/official/predictions_official_rgbonly_seed{0,42,123}.csv`: RGB-only models trained on the official split with the same seeds and settings as the RGB-D models (`notebooks/official_split.ipynb` with `USE_DEPTH = False`).
- `results/official_rgbonly/`: validation leaderboards per seed, Table 7 (`table7_official.csv`), RGB-D vs RGB-only tests (`h3_main.csv`), the six-comparison Holm family (`family6.csv`) and the 30 per-target tests of Table S1 (`S1_30.csv`).
- `splits/depth_{train,test}_ids.txt`: official Nutrition5k split files. Four official test dishes (dish_1558722125, dish_1558722171, dish_1558722207, dish_1558722247) did not pass the notebook filter (metadata entry plus overhead RGB and depth image required) in the dataset copy used and were excluded, leaving 503 test dishes.
- Reproduce: `cd analysis && python rgbonly_official_tests.py`.

## Ensemble weight selection (official split, RGB-D)

`results/official_rgbd/late_fusion_leaderboard_seed{0,42,123}.csv` list every late-fusion candidate evaluated on the validation set of each seed, sorted by validation mean PMAE. The shared weights reported in the paper are the top three-model `shared_weight` rows: (ResNet-50, EfficientNet-B0, DenseNet-121) = (0.4, 0.5, 0.1) for seed 0, (0.5, 0.3, 0.2) for seed 42, and (0.6, 0.3, 0.1) for seed 123. Note that the order of the `members` column differs between files. `results/homogeneous_ensembles.csv` contains the comparison with seed-averaged single-backbone ensembles.
