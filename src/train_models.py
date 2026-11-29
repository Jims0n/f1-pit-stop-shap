"""
CS7052 - F1 pit-stop prediction: first models.

Trains a Logistic Regression baseline and a LightGBM model to predict
`pit_this_lap`, evaluates them with 5-fold cross-validation grouped by race
(no race is ever split between training and testing), then tests both on the
held-out 2026 season.

Run:   python src/train_models.py --data data/laps_dataset.csv --out results
Needs: pip install pandas scikit-learn lightgbm matplotlib
"""

import argparse
import json
from functools import partial
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from . import strict_experiment
else:
    import strict_experiment

TARGET, GROUP = "pit_this_lap", "race_id"
LAP_ID = [GROUP, "driver_number", "lap_number"]
CATEGORICAL = ["compound"]
NUMERIC = [
    # tyres
    "tyre_age", "laps_in_stint", "stint_number", "n_dry_compounds_used",
    "needs_second_compound", "is_pit_out_lap",
    # race situation
    "laps_remaining", "race_progress", "position", "is_leader",
    "gap_to_leader", "gap_ahead", "gap_behind", "lapped",
    # safety car
    "sc_at_lap_start", "vsc_at_lap_start", "sc_during_lap", "vsc_during_lap",
    # pace and conditions
    "prev_lap_delta", "track_temperature", "air_temperature", "rainfall",
]
# Deliberately left out:
#   race_id, circuit, year, session_key, driver_number -> identity, not strategy
#   lap_number, total_laps -> already covered by laps_remaining / race_progress
#   prev_lap_time -> raw lap time mostly says *which track* it is, and 2026 cars
#                    are a different speed; prev_lap_delta keeps the useful part
FEATURES = CATEGORICAL + NUMERIC
ABLATION = "v1 without during-lap safety car"
DURING_LAP_FLAGS = {"sc_during_lap", "vsc_during_lap"}
DISPLAY_COLUMNS = ["experiment", "model", "data", "threshold", "pr_auc", "roc_auc",
                   "precision", "recall", "f1", "accuracy"]


def make_logreg(numeric=NUMERIC):
    """Baseline: needs missing values filled and numbers on the same scale."""
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric),
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000))])


def make_lgbm():
    """Main model: handles missing values and the tyre-type category natively."""
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=42, verbose=-1)


def prepare(df):
    X = df[FEATURES].copy()
    X["compound"] = pd.Categorical(X["compound"].astype(str),
                                   categories=sorted(df["compound"].astype(str).unique()))
    return X


def best_f1_threshold(y, p):
    """Pick the probability cut-off with the best F1 (chosen on training folds only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "threshold": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": accuracy_score(y, pred)}


def result_rows(name, y_tr, oof, folds, y_te, p_te, thr):
    cv_res = scores(y_tr, oof, thr)
    fold_pr = [average_precision_score(y_tr[rows], oof[rows]) for _, rows in folds]
    cv_res["pr_auc_fold_std"] = float(np.std(fold_pr))
    return [{"model": name, "data": "CV 2023-25", **cv_res},
            {"model": name, "data": "Test 2026", **scores(y_te, p_te, thr)}]


def fit_v1_models(X_tr, y_tr, X_te, folds, experiment):
    numeric = [feature for feature in NUMERIC if feature in X_tr.columns]
    models = {"Logistic Regression": partial(make_logreg, numeric), "LightGBM": make_lgbm}
    for name, make in models.items():
        print(f"Training {experiment} / {name}", flush=True)
        oof = np.zeros(len(X_tr))
        for tr_idx, va_idx in folds:
            fitted = make().fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
            oof[va_idx] = fitted.predict_proba(X_tr.iloc[va_idx])[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        final = make().fit(X_tr, y_tr)
        yield name, oof, thr, final, final.predict_proba(X_te)[:, 1]


def safety_car_ablation(X_tr, y_tr, X_te, y_te, folds, save=None):
    # Both inputs have already been prepared with the original v1 category handling.
    # save = (out_dir, train lap ids, test lap ids): also write the ablation predictions.
    features = [feature for feature in FEATURES if feature not in DURING_LAP_FLAGS]
    rows = []
    if save:
        out, cv_preds, test_preds = save[0], save[1].copy(), save[2].copy()
    for name, oof, thr, _, p_te in fit_v1_models(X_tr[features], y_tr, X_te[features], folds, ABLATION):
        rows.extend(result_rows(name, y_tr, oof, folds, y_te, p_te, thr))
        if save:
            key = "lgbm" if name == "LightGBM" else "logreg"
            cv_preds[f"p_{key}"], test_preds[f"p_{key}"] = oof, p_te
    if save:
        cv_preds.to_csv(out / "predictions_cv_2023_25_ablation.csv", index=False)
        test_preds.to_csv(out / "predictions_test_2026_ablation.csv", index=False)
    return pd.DataFrame(rows).assign(experiment=ABLATION)


def main(data_path, out_dir, *, ablation_only=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test_2026"].reset_index(drop=True)
    X_tr, y_tr, groups = prepare(train), train[TARGET].values, train[GROUP].values
    X_te, y_te = prepare(test), test[TARGET].values
    print(f"Train: {len(train)} laps, {train[GROUP].nunique()} races, pit rate {y_tr.mean():.1%}")
    print(f"Test 2026: {len(test)} laps, {test[GROUP].nunique()} races, pit rate {y_te.mean():.1%}\n")

    folds = list(GroupKFold(n_splits=5).split(X_tr, y_tr, groups))
    comparison_path = out / "metrics_comparison.csv"
    if ablation_only:
        existing = pd.read_csv(comparison_path, dtype=str, keep_default_na=False)
        ablated = safety_car_ablation(X_tr, y_tr, X_te, y_te, folds,
                                      save=(out, train[LAP_ID + [TARGET]], test[LAP_ID + [TARGET]]))
        comparison = pd.concat([existing[existing.experiment.ne(ABLATION)], ablated], ignore_index=True)
        comparison.to_csv(comparison_path, index=False)
        print(ablated[DISPLAY_COLUMNS].round(4).to_string(index=False))
        return

    rows, curves, preds = [], {}, train[LAP_ID + [TARGET]].copy()
    test_preds = test[LAP_ID + [TARGET]].copy()
    per_model_predictions = {}

    for name, oof, thr, final, p_te in fit_v1_models(X_tr, y_tr, X_te, folds, "v1"):
        rows.extend(result_rows(name, y_tr, oof, folds, y_te, p_te, thr))
        curves[name] = {"CV 2023-25": (y_tr, oof), "Test 2026": (y_te, p_te)}
        key = "lgbm" if name == "LightGBM" else "logreg"
        preds[f"p_{key}"], test_preds[f"p_{key}"] = oof, p_te
        filename = f"{name.lower().replace(' ', '_')}_predictions.csv"
        per_model_predictions[filename] = test[LAP_ID + [TARGET]].assign(
            pit_probability=p_te, prediction=(p_te >= thr).astype(int),
        )
        if name == "LightGBM":
            booster = final.booster_

    strict_rows = []
    for name, oof, p_te in strict_experiment.predict(train, test, TARGET, folds):
        strict_rows.extend(result_rows(name, y_tr, oof, folds, y_te, p_te, strict_experiment.THRESHOLD))

    # Save numbers and predictions (the SHAP and Clef work start from these)
    res = pd.DataFrame(rows)
    res["accuracy"] = res.pop("accuracy")
    comparison = pd.concat([
        res.assign(experiment="v1"),
        pd.DataFrame(strict_rows).assign(experiment=strict_experiment.NAME),
        safety_car_ablation(X_tr, y_tr, X_te, y_te, folds,
                            save=(out, train[LAP_ID + [TARGET]], test[LAP_ID + [TARGET]])),
    ], ignore_index=True)[["experiment", *res.columns]]
    res.to_csv(out / "metrics.csv", index=False)
    comparison.to_csv(comparison_path, index=False)
    preds.to_csv(out / "predictions_cv_2023_25.csv", index=False)
    test_preds.to_csv(out / "predictions_test_2026.csv", index=False)
    for filename, predictions in per_model_predictions.items():
        predictions.to_csv(out / filename, index=False)
    with (out / "features.json").open("w", encoding="utf-8") as feature_file:
        json.dump({"features": FEATURES, "categorical": CATEGORICAL}, feature_file, indent=2)
        feature_file.write("\n")
    booster.save_model(str(out / "lightgbm_model.txt"))

    # Confusion matrices: rows = model, columns = CV / 2026
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for i, r in res.iterrows():
        ax = axes[i // 2, i % 2]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.LogNorm())
        for (a, b), v in np.ndenumerate(cm):
            ax.text(b, a, f"{v:,}", ha="center", va="center", fontsize=12,
                    color="white" if v > cm.max() / 10 else "black")
        ax.set_xticks([0, 1], ["No pit", "Pit"]); ax.set_yticks([0, 1], ["No pit", "Pit"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{r.model}\n{r.data} (F1 = {r.f1:.2f})", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Precision-recall curves (better than ROC when pit laps are this rare)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, split in zip(axes, ["CV 2023-25", "Test 2026"]):
        for name in curves:
            y, p = curves[name][split]
            pr, rc, _ = precision_recall_curve(y, p)
            ax.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
        ax.axhline(curves["LightGBM"][split][0].mean(), ls="--", c="grey", label="Random guess")
        ax.set_title(split); ax.set_xlabel("Recall"); ax.legend(fontsize=8)
    axes[0].set_ylabel("Precision")
    fig.tight_layout(); fig.savefig(out / "precision_recall_curves.png", dpi=150)
    plt.close(fig)

    print(comparison[DISPLAY_COLUMNS].round(3).to_string(index=False))
    print(f"\nSaved results to {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/laps_dataset.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ablation-only", action="store_true",
                    help="Update the safety-car ablation in an existing comparison CSV.")
    args = ap.parse_args()
    main(args.data, args.out, ablation_only=args.ablation_only)
