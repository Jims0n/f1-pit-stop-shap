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

The command writes metrics, confusion matrices, precision–recall curves, the LightGBM booster, and both models' test predictions to `results/`.

## Results so far

Both models used five-fold cross-validation grouped by `race_id` on 2023–2025 races, then were refit on those races and evaluated on the 2026 holdout. Both used balanced class weights and a fixed 0.50 classification threshold. Features use lap-start and prior-lap information. The in-lap safety-car flags, finished-race length and its derivatives, and the gap-behind estimate from another driver's lap timestamp were excluded.

| Model | Evaluation | Average precision | ROC AUC | Precision | Recall | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Grouped CV | 0.0776 ± 0.0103 | 0.7265 ± 0.0372 | 0.0583 ± 0.0038 | 0.6719 ± 0.0936 | 0.1071 ± 0.0057 | 0.6748 ± 0.0549 |
| Logistic Regression | 2026 test | 0.0826 | 0.6934 | 0.0550 | 0.6003 | 0.1008 | 0.6528 |
| LightGBM | Grouped CV | 0.1259 ± 0.0137 | 0.7979 ± 0.0144 | 0.1061 ± 0.0177 | 0.5516 ± 0.0759 | 0.1760 ± 0.0219 | 0.8487 ± 0.0282 |
| LightGBM | 2026 test | 0.0894 | 0.7270 | 0.0828 | 0.4946 | 0.1419 | 0.8060 |

CV values are fold means ± one standard deviation. The 2026 holdout has 22,759 laps across 20 races, of which 738 laps (3.24%) are pit laps. Full values are in [results/metrics.csv](results/metrics.csv).
