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

Use `python src/train_models.py --ablation-only` to update the ablation in an existing comparison CSV. Run `python src/explain_shap.py` to explain the saved v1 LightGBM model. It uses 5,000 training laps sampled with seed 42 and all 2026 laps, and writes plots and [feature rankings](results/shap/top_features.csv) to `results/shap/`. The SHAP values describe contributions to the model's pit-stop log-odds. [TreeExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

## Results so far

Each experiment uses five-fold cross-validation grouped by `race_id` on 2023–2025 races. The script refits each model on all training races and evaluates it on the 2026 holdout.

- **v1** uses the original features, preprocessing, and model parameters, including `sc_during_lap` and `vsc_during_lap` so that the models can reflect same-lap safety-car decisions. Each model uses equal class weights and carries its best-F1 threshold from pooled out-of-fold predictions into the holdout.
- **strict lap-start features + balanced weights** reproduces the earlier model settings with balanced weights and a fixed 0.50 threshold. Its inputs omit both in-lap safety-car flags.
- **v1 without during-lap safety car** removes only `sc_during_lap` and `vsc_during_lap`. It refits each v1 model on the same race folds and chooses a new threshold with the v1 best-F1 method.

| Experiment | Model | 2026 threshold | Average precision | ROC AUC | Precision | Recall | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | Logistic Regression | 0.0922 | 0.1942 | 0.7434 | 0.1489 | 0.3835 | 0.2146 | 0.9090 |
| v1 | LightGBM | 0.1682 | 0.1888 | 0.8065 | 0.1763 | 0.3469 | 0.2338 | 0.9263 |
| Strict | Logistic Regression | 0.5000 | 0.0826 | 0.6934 | 0.0550 | 0.6003 | 0.1008 | 0.6528 |
| Strict | LightGBM | 0.5000 | 0.0894 | 0.7270 | 0.0828 | 0.4946 | 0.1419 | 0.8060 |
| v1 ablation | Logistic Regression | 0.0738 | 0.0737 | 0.6772 | 0.0827 | 0.3008 | 0.1298 | 0.8692 |
| v1 ablation | LightGBM | 0.1356 | 0.0918 | 0.7323 | 0.1125 | 0.2995 | 0.1636 | 0.9007 |

The comparison CSV reports pooled out-of-fold and holdout scores for all three experiments. `pr_auc` is average precision. The 2026 holdout has 22,759 laps across 20 races and 738 pit laps (3.24%).
