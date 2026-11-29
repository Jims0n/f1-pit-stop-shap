"""
CS7052 - F1 pit-stop prediction: are the 2026 test scores robust to the label rule?

Re-scores the saved v1 2026 predictions (results/predictions_test_2026.csv)
against two label sets, with NO retraining and the thresholds from
results/metrics.csv:
    built      : pit_this_lap as built (stationary rule where available)
    tyre-set   : pit-lane entry AND a new tyre set, from label_rule_agreement.py
2026 races that were built with the tyre-set rule keep their pit_this_lap
labels in both columns (the two rules are identical there).

Run from the project root:   python src/label_rule_robustness.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import build_dataset as bd  # noqa: E402
from data_check import parse_report  # noqa: E402
from label_rule_agreement import rule_labels  # noqa: E402

RESULTS = ROOT / "results"
MODELS = {"LightGBM": "p_lgbm", "Logistic Regression": "p_logreg"}


def tyre_set_labels(preds):
    keys = pd.read_csv(ROOT / "data" / "laps_dataset.csv",
                       usecols=["race_id", "year", "circuit", "session_key"]).drop_duplicates()
    report = parse_report()
    stationary = set(zip(report.year[report.rule == "stationary"], report.race[report.rule == "stationary"]))
    labels = preds["pit_this_lap"].copy()
    for _, k in keys[keys.race_id.isin(preds.race_id)].iterrows():
        if (k.year, k.circuit) not in stationary:
            continue
        _, tyre = rule_labels(bd.load_frames(int(k.session_key)))
        rows = preds.race_id == k.race_id
        labels[rows] = [int(x in tyre) for x in zip(preds.driver_number[rows], preds.lap_number[rows])]
    return labels


def score(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"positives": int(y.sum()), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def main():
    preds = pd.read_csv(RESULTS / "predictions_test_2026.csv")
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    test = metrics[metrics.data == "Test 2026"].set_index("model")
    labels = {"built (pit_this_lap)": preds["pit_this_lap"], "tyre-set": tyre_set_labels(preds)}

    rows = []
    for model, col in MODELS.items():
        thr = float(test.loc[model, "threshold"])
        for rule, y in labels.items():
            rows.append({"model": model, "label_rule": rule, "threshold": thr,
                         **score(y.values, preds[col].values, thr)})
    res = pd.DataFrame(rows)

    # the built-label rows must reproduce metrics.csv exactly
    built = res[res.label_rule.str.startswith("built")].set_index("model")
    cols = ["pr_auc", "precision", "recall", "f1"]
    ok = all((built.loc[m, cols] - test.loc[m, cols]).abs().max() < 1e-9 for m in MODELS)

    res.to_csv(RESULTS / "label_rule_robustness.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[["model", "label_rule", "positives", "pr_auc", "precision", "recall", "f1"]]
          .to_string(index=False, float_format="{:.3f}".format))
    print(f"\nLabels changed: {int((labels['built (pit_this_lap)'] != labels['tyre-set']).sum())} "
          f"of {len(preds):,} rows")
    print(f"Built-label scores reproduce results/metrics.csv: {'yes' if ok else 'NO'}")
    print("Saved results/label_rule_robustness.csv")


if __name__ == "__main__":
    main()
