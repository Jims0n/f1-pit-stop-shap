"""
CS7052 - F1 pit-stop prediction: are the 2026 scores driven by imputed tyre data?

Re-scores the saved v1 2026 predictions (results/predictions_test_2026.csv) with
the thresholds in results/metrics.csv, on three subsets (no retraining):
    (a) all laps
    (b) excluding laps with tyre_info_imputed = 1
    (c) excluding the whole 2026 Kuala Lumpur race

Run from the project root:   python src/imputation_sensitivity.py
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = {"LightGBM": "p_lgbm", "Logistic Regression": "p_logreg"}
KEY = ["race_id", "driver_number", "lap_number"]


def score(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"laps": len(y), "pit_laps": int(y.sum()), "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def main():
    preds = pd.read_csv(RESULTS / "predictions_test_2026.csv")
    flags = pd.read_csv(ROOT / "data" / "laps_dataset.csv", usecols=KEY + ["tyre_info_imputed"])
    preds = preds.merge(flags, on=KEY, how="left", validate="one_to_one")
    assert preds.tyre_info_imputed.notna().all(), "predictions do not match laps_dataset.csv"
    test = pd.read_csv(RESULTS / "metrics.csv").query("data == 'Test 2026'").set_index("model")

    subsets = {
        "(a) all laps": preds,
        "(b) excl. tyre_info_imputed = 1": preds[preds.tyre_info_imputed == 0],
        "(c) excl. 2026 Kuala Lumpur": preds[preds.race_id != "2026_Kuala_Lumpur"],
    }
    rows = []
    for model, col in MODELS.items():
        thr = float(test.loc[model, "threshold"])
        for name, d in subsets.items():
            rows.append({"model": model, "subset": name, "threshold": thr,
                         **score(d.pit_this_lap.values, d[col].values, thr)})
    res = pd.DataFrame(rows)

    # subset (a) must reproduce metrics.csv
    a = res[res.subset.str.startswith("(a)")].set_index("model")
    cols = ["pr_auc", "precision", "recall", "f1"]
    ok = all((a.loc[m, cols] - test.loc[m, cols]).abs().max() < 1e-9 for m in MODELS)

    res.to_csv(RESULTS / "imputation_sensitivity.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.drop(columns="threshold").to_string(index=False, float_format="{:.4f}".format))
    print(f"\n(a) reproduces results/metrics.csv: {'yes' if ok else 'NO'}")
    print("Saved results/imputation_sensitivity.csv")


if __name__ == "__main__":
    main()
