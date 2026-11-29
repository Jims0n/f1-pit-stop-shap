#!/usr/bin/env python3
"""Train and evaluate two classifiers for F1 pit-stop prediction."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET = "pit_this_lap"
LAP_ID = ["race_id", "driver_number", "lap_number"]
CATEGORICAL = ["circuit", "compound"]
NUMERIC = [
    "lap_number",
    "tyre_age",
    "stint_number",
    "laps_in_stint",
    "n_dry_compounds_used",
    "needs_second_compound",
    "is_pit_out_lap",
    "position",
    "is_leader",
    "gap_to_leader",
    "gap_ahead",
    "lapped",
    "sc_at_lap_start",
    "vsc_at_lap_start",
    "prev_lap_time",
    "prev_lap_delta",
    "track_temperature",
    "air_temperature",
    "rainfall",
]
FEATURES = CATEGORICAL + NUMERIC
N_SPLITS = 5
THRESHOLD = 0.5


def lightgbm_input(features):
    # LightGBM saves training categories with the booster and aligns them on prediction.
    return features.astype({column: "category" for column in CATEGORICAL})


def classifiers():
    logistic_features = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return {
        "logistic_regression": ("Logistic Regression", make_pipeline(
            logistic_features,
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )),
        "lightgbm": ("LightGBM", Pipeline([
            ("features", FunctionTransformer(lightgbm_input)),
            ("classifier", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=42,
                deterministic=True,
                force_col_wise=True,
                n_jobs=4,
                verbosity=-1,
            )),
        ])),
    }


def load_splits(path):
    laps = pd.read_csv(path)
    required = set(FEATURES + LAP_ID + ["year", "split", TARGET])
    missing = required.difference(laps.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing))}")

    train = laps.loc[laps["split"].eq("train")]
    test = laps.loc[laps["split"].eq("test_2026")]
    if len(train) + len(test) != len(laps):
        raise ValueError("Expected split values 'train' and 'test_2026'.")
    if not train["year"].between(2023, 2025).all() or not test["year"].eq(2026).all():
        raise ValueError("Expected training laps from 2023–2025 and test laps from 2026.")
    if laps[LAP_ID].isna().any().any() or set(train["race_id"]) & set(test["race_id"]):
        raise ValueError("Lap identifiers must be present and test races must be held out.")
    if train["race_id"].nunique() < N_SPLITS:
        raise ValueError(f"Grouped cross-validation needs at least {N_SPLITS} training races.")
    for split in (train, test):
        if set(split[TARGET].unique()) != {0, 1}:
            raise ValueError("Each split must contain both target labels, 0 and 1.")
    return train, test


def scores(truth, probability):
    predicted = probability >= THRESHOLD
    return {
        "average_precision": average_precision_score(truth, probability),
        "roc_auc": roc_auc_score(truth, probability),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "accuracy": accuracy_score(truth, predicted),
    }


def evaluate_model(estimator, train, test, folds):
    x_train = train[FEATURES]
    y_train = train[TARGET]
    fold_scores = []
    for fit_rows, validation_rows in folds:
        fold_model = clone(estimator).fit(x_train.iloc[fit_rows], y_train.iloc[fit_rows])
        probability = fold_model.predict_proba(x_train.iloc[validation_rows])[:, 1]
        fold_scores.append(scores(y_train.iloc[validation_rows], probability))

    estimator.fit(x_train, y_train)
    test_probability = estimator.predict_proba(test[FEATURES])[:, 1]
    cv = pd.DataFrame(fold_scores)
    return cv.mean().to_dict(), cv.std(ddof=0).to_dict(), test_probability


def write_figures(test, predictions, out):
    truth = test[TARGET]
    confusion, axes = plt.subplots(1, len(predictions), figsize=(9, 4), layout="constrained")
    pr, pr_axis = plt.subplots(figsize=(7, 5), layout="constrained")
    for axis, (name, probability) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            truth,
            probability >= THRESHOLD,
            display_labels=["Stay out", "Pit"],
            cmap="Blues",
            colorbar=False,
            ax=axis,
        )
        axis.set_title(name)

        precision, recall, _ = precision_recall_curve(truth, probability)
        ap = average_precision_score(truth, probability)
        pr_axis.step(recall, precision, where="post", label=f"{name} (AP {ap:.3f})")

    confusion.suptitle("2026 test confusion matrices")
    confusion.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(confusion)

    pr_axis.axhline(truth.mean(), color="0.5", linestyle="--", label="Pit-lap prevalence")
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="2026 test precision–recall curves",
                xlim=(0, 1), ylim=(0, 1.02))
    pr_axis.legend()
    pr.savefig(out / "precision_recall_curves.png", dpi=160)
    plt.close(pr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Lap dataset CSV")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    train, test = load_splits(args.data)
    folds = list(GroupKFold(n_splits=N_SPLITS).split(train, groups=train["race_id"]))
    metrics = []
    predictions = {}
    models = classifiers()
    for name, model in models.values():
        print(f"Training {name} with {N_SPLITS} race-grouped folds", flush=True)
        mean, std, probability = evaluate_model(model, train, test, folds)
        metrics.extend([
            {"model": name, "evaluation": "CV mean", **mean},
            {"model": name, "evaluation": "CV SD", **std},
            {"model": name, "evaluation": "2026 test", **scores(test[TARGET], probability)},
        ])
        predictions[name] = probability

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(metrics)
    table.to_csv(args.out / "metrics.csv", index=False)
    for filename, (name, _) in models.items():
        rows = test[LAP_ID + [TARGET]].copy()
        rows["pit_probability"] = predictions[name]
        rows["prediction"] = (predictions[name] >= THRESHOLD).astype(int)
        rows.to_csv(args.out / f"{filename}_predictions.csv", index=False)
    booster = models["lightgbm"][1].named_steps["classifier"].booster_
    booster.save_model(str(args.out / "lightgbm_model.txt"))
    write_figures(test, predictions, args.out)
    print(table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
