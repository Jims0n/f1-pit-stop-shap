# f1-pit-stop-shap

CS7052 group coursework on explainable F1 pit-stop prediction using OpenF1 lap data.

## How to run

From the repository root, use the included `data/laps_dataset.csv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train_models.py --data data/laps_dataset.csv --out results
```

On macOS, run `brew install libomp` if LightGBM reports a missing `libomp.dylib`. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#macos)

The command runs v1, the strict-feature experiment, and the safety-car ablation. It writes [metrics_comparison.csv](results/metrics_comparison.csv) and saves v1's metrics, figures, LightGBM booster, feature list, and predictions in `results/`.

Use `python src/train_models.py --ablation-only` to update the ablation in an existing comparison CSV. Run `python src/explain_shap_final.py` to reproduce the saved final model's 2026 green-flag average precision and generate its explanations. It explains 5,000 green-flag training laps sampled with seed 42 and every green-flag holdout lap. Both beeswarms use the training feature order. The plots are in pit-stop log-odds, and positive rank changes in the CSV indicate a higher rank in 2026. [Final SHAP plots and feature ranks](results/shap_final) · [TreeExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

The earlier v1 explanation script is `python src/explain_shap.py`. The committed v1 SHAP figures record the run before the dataset rebuild. [Historical v1 SHAP plots](results/shap)

## Results so far

Each experiment uses five-fold cross-validation grouped by `race_id` on 2023–2025 races. The script refits each model on all training races and evaluates it on the 2026 holdout.

- **v1** uses the original features, preprocessing, and model parameters, including `sc_during_lap` and `vsc_during_lap` so that the models can reflect same-lap safety-car decisions. Each model uses equal class weights and carries its best-F1 threshold from pooled out-of-fold predictions into the holdout.
- **strict lap-start features + balanced weights** reproduces the earlier model settings with balanced weights and a fixed 0.50 threshold. Its inputs omit both in-lap safety-car flags.
- **v1 without during-lap safety car** removes only `sc_during_lap` and `vsc_during_lap`. It refits each v1 model on the same race folds and chooses a new threshold with the v1 best-F1 method.

| Experiment | Model | 2026 threshold | Average precision | ROC AUC | Precision | Recall | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | Logistic Regression | 0.0968 | 0.2247 | 0.7516 | 0.1792 | 0.3741 | 0.2423 | 0.9243 |
| v1 | LightGBM | 0.1686 | 0.2053 | 0.8146 | 0.1778 | 0.3554 | 0.2370 | 0.9260 |
| Strict | Logistic Regression | 0.5000 | 0.0930 | 0.7032 | 0.0560 | 0.6160 | 0.1026 | 0.6516 |
| Strict | LightGBM | 0.5000 | 0.1012 | 0.7383 | 0.0869 | 0.5549 | 0.1503 | 0.7971 |
| v1 ablation | Logistic Regression | 0.0736 | 0.0829 | 0.6854 | 0.0840 | 0.2918 | 0.1304 | 0.8741 |
| v1 ablation | LightGBM | 0.1369 | 0.0943 | 0.7416 | 0.1096 | 0.2818 | 0.1578 | 0.9027 |

These results use the rebuilt dataset and all laps in each split. The comparison CSV includes pooled out-of-fold and holdout scores. `pr_auc` is average precision. The 2026 holdout has 24,796 laps across 22 races and 802 pit laps (3.23%).

## Final model on green-flag laps

The tuned LightGBM with rival features reproduced a 2026 green-flag average precision of **0.148003** on 22,506 laps, including 512 stops. Jimson's green-flag mask requires both during-lap safety-car flags to be zero. The final model uses a CV-selected threshold of 0.398522. [Final results and thresholds](results/final/final_results.csv)

The score is 2.006× the untuned LightGBM ablation's 0.073785, 1.573× Logistic Regression with rival features at 0.094082, and 6.506× the 0.022749 pit-lap prevalence. [Paired LightGBM and Logistic Regression comparisons](results/final/paired_differences.csv)
