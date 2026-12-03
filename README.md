# f1-pit-stop-shap

CS7052 Machine Learning, Group 10 — explainable F1 pit-stop prediction. Submission README for tag `v1.0-final`.

## 1. Project summary

We built a dataset with one row per driver per lap from the free OpenF1 API (2023–2025 for training, 22 races of 2026 as a held-out test season) and predict whether a driver pits at the end of the current lap (`pit_this_lap`). Logistic Regression is the baseline and LightGBM the main model; models are compared with five-fold cross-validation grouped by race, and the final model was chosen on green-flag cross-validation PR-AUC before the 2026 season was scored once. We then explain the final model with Tree SHAP and check those explanations against permutation importance, a logistic-regression baseline and a label audit.

## 2. Setup

- Python **3.14** (tested with 3.14.7 on macOS).
- Install the dependencies from the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, run `brew install libomp` if LightGBM reports a missing `libomp.dylib` ([LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#macos)). Run every command below from the repository root with the environment active.

## 3. How to reproduce

The built dataset (`data/laps_dataset.csv`) and all results are committed, so you can start at any step. Run them in this order:

| Step | Command | Writes to |
| --- | --- | --- |
| 1. Build the dataset | `python build_dataset.py` | `data/` (dataset + `build_report.txt`), `cache/` (raw OpenF1 responses) |
| 2. Baseline models (v1, strict, safety-car ablation) | `python src/train_models.py` | `results/` (metrics, predictions, figures, `lightgbm_model.txt`) |
| 3a. Data checks | `python src/data_check.py` | `results/data_check.csv`, `results/dropped_laps.csv` |
| 3b. Label-rule checks | `python src/label_rule_agreement.py`, `python src/label_rule_robustness.py` | `results/label_rule_*.csv` |
| 3c. Tyre-imputation sensitivity | `python src/imputation_sensitivity.py` | `results/imputation_sensitivity.csv` |
| 3d. 2026 uncertainty for v1 / ablation | `python src/bootstrap_2026.py`, `python src/subset_scores.py` | `results/bootstrap_2026.csv`, `results/subset_scores.csv` |
| 3e. Exploration charts | `python src/eda.py` | `results/eda/` |
| 3f. Rival features (CV only) | `python src/rival_features_cv.py` | `results/rival_features_cv.csv` |
| 3g. Tyre-life feature (CV only, not adopted) | `python src/tyre_life_cv.py` | `results/tyre_life_cv.csv` |
| 3h. Hyperparameter tuning (CV only, ~1 h) | `python src/tune.py` | `results/best_params.json`, `results/optuna_trials.csv` |
| 4. Final 2026 test (run once) | `python src/final_test.py`, then `python src/final_paired.py` | `results/final/` |
| 5. Explain the final model | `python src/explain_shap_final.py`, then `python src/explain_xai_depth.py` | `results/shap_final/`, `results/xai_depth/` |
| 6. Tests | `python tests/test_features.py` | — |

Notes:

- **Step 1** needs internet on the first run (~20–30 minutes because of OpenF1 rate limits); after that it reads from `cache/`. `RACE_CUTOFF = "2026-12-01"` freezes the data at 22 races for 2026.
- **Step 3h** and **step 4** use only the 2023–25 training split until step 4 scores 2026. `final_test.py` refuses to overwrite `results/final/` because the final test has already been run; pass `--force` only to reproduce it deliberately.
- `python src/train_models.py --ablation-only` updates just the safety-car ablation. The earlier v1 explanation script, `python src/explain_shap.py`, writes `results/shap/`; those committed figures record the run before the dataset rebuild.
- `explain_shap_final.py` reproduces the final model's 2026 green-flag average precision and explains 5,000 green-flag training laps (seed 42) and every green-flag 2026 lap. Plots are in pit-stop log-odds; positive rank changes in the CSV mean a higher rank in 2026.

## 4. File guide

| File | Purpose |
| --- | --- |
| `build_dataset.py` | Fetches OpenF1 data and builds the lap dataset, pit labels and build report |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `.gitignore` | Ignored files (cache, virtual environments) |
| `src/train_models.py` | v1 Logistic Regression and LightGBM, grouped CV, 2026 test, safety-car ablation |
| `src/strict_experiment.py` | Strict lap-start features with balanced class weights |
| `src/data_check.py` | Checks the ablation feature list, parses the build report, counts dropped laps |
| `src/label_rule_agreement.py` | Agreement between the stationary and tyre-set labelling rules |
| `src/label_rule_robustness.py` | Re-scores v1 2026 predictions against tyre-set labels |
| `src/imputation_sensitivity.py` | 2026 scores with and without imputed tyre data / Kuala Lumpur |
| `src/bootstrap_2026.py` | Race-level bootstrap CIs and per-fold CV for v1 and the ablation |
| `src/subset_scores.py` | PR-AUC on all, green-flag and SC/VSC laps |
| `src/eda.py` | Exploration charts |
| `src/features.py` | Rival features and tyre-life feature |
| `src/rival_features_cv.py` | CV comparison: ablation vs ablation + rival |
| `src/tyre_life_cv.py` | CV comparison: + tyre_life_used (fold-level medians) |
| `src/tune.py` | Optuna tuning of LightGBM on green-flag CV PR-AUC |
| `src/final_test.py` | Model selection on CV, then the single 2026 test |
| `src/final_paired.py` | Paired race-level bootstrap of final-model differences |
| `src/explain_shap.py` | Tree SHAP explanations of the v1 LightGBM |
| `src/explain_shap_final.py` | Tree SHAP explanations of the final model |
| `src/explain_xai_depth.py` | Permutation importance vs SHAP, LogReg vs SHAP, dependence and audit plots |
| `tests/test_features.py` | Unit tests: rival features use the previous lap only; tyre-life medians use training folds only |

## 5. Borrowed code and libraries

Libraries (versions tested in brackets):

- [OpenF1 API](https://openf1.org) — source of all data (`laps`, `stints`, `pit`, `race_control`, `intervals`, `position`, `weather`, `drivers`, `sessions`); used in `build_dataset.py` (`fetch`, `load_frames`).
- [LightGBM](https://lightgbm.readthedocs.io) (4.7.0) — `LGBMClassifier` in `src/train_models.py` (`make_lgbm`), `src/tune.py`, `src/final_test.py`; saved boosters loaded with `Booster` in the explanation scripts.
- [scikit-learn](https://scikit-learn.org) (1.9.1) — `LogisticRegression`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `GroupKFold` and the metrics (`average_precision_score`, `precision_recall_curve`, …) throughout `src/`.
- [SHAP](https://shap.readthedocs.io) (0.54.1) — `TreeExplainer`, `Explanation`, `plots.beeswarm`, `plots.waterfall` in the three `explain_*` scripts.
- [Optuna](https://optuna.org) (5.1.0) — `create_study`, `TPESampler` in `src/tune.py`.
- [pandas](https://pandas.pydata.org) (3.1.1) and [NumPy](https://numpy.org) (2.5.5) — data handling everywhere.
- [matplotlib](https://matplotlib.org) (3.11.2) — all figures.
- [requests](https://requests.readthedocs.io) (2.34.2) — HTTP calls in `build_dataset.py` (`fetch`).
- [SciPy](https://scipy.org) (1.18.1, installed with scikit-learn) — `expit`, `logit`, `spearmanr` in `src/explain_xai_depth.py`.

Code patterns adapted from documentation:

- **SHAP TreeExplainer, beeswarm and waterfall examples** ([TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [beeswarm](https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/plots/beeswarm.html), [waterfall](https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/plots/waterfall.html)) — `src/explain_shap.py` (`main`, `explain`, `plot_beeswarm`, `plot_waterfalls`), `src/explain_shap_final.py` (`main`, `plot_waterfalls`), `src/explain_xai_depth.py` (`main`).
- **Optuna objective / study pattern** ([Optuna tutorial](https://optuna.readthedocs.io/en/stable/tutorial/index.html)) — `src/tune.py` (`main`, `objective`).
- **Permutation importance method** ([scikit-learn user guide](https://scikit-learn.org/stable/modules/permutation_importance.html)) — the method is implemented by hand in `src/explain_xai_depth.py` (`permutation_table`).
- **scikit-learn `Pipeline` / `ColumnTransformer` preprocessing** ([user guide](https://scikit-learn.org/stable/modules/compose.html)) — `src/train_models.py` (`make_logreg`), `src/strict_experiment.py`.

## 6. Original work

The following are our own work:

- **Dataset builder and cleaning rules** (`build_dataset.py`): one row per driver-lap with lap-start features; the leakage rule; the pit-stop label (stationary in the pit box, with a tyre-set fallback and gap-fill for missing stop times); the fixes for OpenF1 stint quirks (in-lap shift, merged same-tyre splits, imputed tyre sets for stops missing from stint data); and the rules for skipped races and dropped rows (lap 1, final laps, red flags, incomplete races, `RACE_CUTOFF`).
- **Rival features** (`src/features.py`): car ahead / behind / teammate pitted on the previous lap and number of cars that pitted, using only lap `n − 1`, with unit tests; and the fold-safe tyre-life feature.
- **Evaluation protocol**: grouped CV by race, the 2026 hold-out, pre-registered selection on green-flag CV PR-AUC, a single 2026 test after selection, race-level and paired bootstrap CIs, and separate all-laps / green-flag / SC-VSC scoring.
- **Analysis scripts**: the data and label checks, sensitivity analyses, exploration charts, model comparisons and explanation comparisons listed in the file guide.

## Results

### Baseline models — all laps

Five-fold cross-validation grouped by `race_id` on 2023–2025 races; each model is then refit on all training races and evaluated on the 2026 holdout.

- **v1** uses the original features, preprocessing, and model parameters, including `sc_during_lap` and `vsc_during_lap` so that the models can reflect same-lap safety-car decisions. Each model uses equal class weights and carries its best-F1 threshold from pooled out-of-fold predictions into the holdout.
- **strict lap-start features + balanced weights** reproduces the earlier model settings with balanced weights and a fixed 0.50 threshold. Its inputs omit both in-lap safety-car flags.
- **v1 without during-lap safety car** removes only `sc_during_lap` and `vsc_during_lap`. It refits each v1 model on the same race folds and chooses a new threshold with the v1 best-F1 method.

**2026 holdout, all laps:**

| Experiment | Model | 2026 threshold | Average precision | ROC AUC | Precision | Recall | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | Logistic Regression | 0.0968 | 0.2247 | 0.7516 | 0.1792 | 0.3741 | 0.2423 | 0.9243 |
| v1 | LightGBM | 0.1686 | 0.2053 | 0.8146 | 0.1778 | 0.3554 | 0.2370 | 0.9260 |
| Strict | Logistic Regression | 0.5000 | 0.0930 | 0.7032 | 0.0560 | 0.6160 | 0.1026 | 0.6516 |
| Strict | LightGBM | 0.5000 | 0.1012 | 0.7383 | 0.0869 | 0.5549 | 0.1503 | 0.7971 |
| v1 ablation | Logistic Regression | 0.0736 | 0.0829 | 0.6854 | 0.0840 | 0.2918 | 0.1304 | 0.8741 |
| v1 ablation | LightGBM | 0.1369 | 0.0943 | 0.7416 | 0.1096 | 0.2818 | 0.1578 | 0.9027 |

These results use the rebuilt dataset and all laps in each split. The comparison CSV includes pooled out-of-fold and holdout scores. `pr_auc` is average precision. The 2026 holdout has 24,796 laps across 22 races and 802 pit laps (3.23%). [metrics_comparison.csv](results/metrics_comparison.csv)

### Final model — green-flag laps

The tuned LightGBM with rival features reproduced a 2026 green-flag average precision of **0.148003** on 22,506 laps, including 512 stops. The green-flag mask requires both during-lap safety-car flags to be zero. The final model uses a CV-selected threshold of 0.398522. [Final results and thresholds](results/final/final_results.csv)

The score is 2.006× the untuned LightGBM ablation's 0.073785, 1.573× Logistic Regression with rival features at 0.094082, and 6.506× the 0.022749 pit-lap prevalence. [Paired LightGBM and Logistic Regression comparisons](results/final/paired_differences.csv) · [Final SHAP plots and feature ranks](results/shap_final)
