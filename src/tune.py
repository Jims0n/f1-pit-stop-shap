"""
CS7052 - F1 pit-stop prediction: tune LightGBM on "ablation + rival" (CV 2023-25 only).

Feature set : v1 features without sc_during_lap / vsc_during_lap, plus the
              previous-lap rival features (same as rival_features_cv.py)
Folds       : the same 5 GroupKFold(race_id) folds as train_models.py
Objective   : pooled out-of-fold PR-AUC on green-flag laps (no SC/VSC during the
              lap) - the pre-registered selection metric. All-laps PR-AUC is
              recorded for every trial but not optimised.
Search      : Optuna, 50 trials, TPE sampler (seed 42)

The 2026 test season is never loaded or scored here: only rows with
split == "train" are kept while reading the CSV.

Outputs: results/best_params.json, results/optuna_trials.csv
Run from the project root:   python src/tune.py
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import train_models as tm  # noqa: E402
from features import RIVAL_FEATURES, add_rival_features  # noqa: E402

RESULTS = ROOT / "results"
N_TRIALS, SEED = 50, 42
FIXED = {"subsample_freq": 1, "random_state": 42, "verbose": -1}
FOLD_COLS = [f"fold{i}" for i in range(1, 6)]


def load_train():
    """Read laps_dataset.csv keeping only split == 'train' rows (2026 is never held)."""
    parts = [c[c.split == "train"] for c in pd.read_csv(ROOT / "data" / "laps_dataset.csv",
                                                        chunksize=20_000)]
    train = pd.concat(parts, ignore_index=True)
    assert set(train.split) == {"train"} and train.year.max() <= 2025
    return train


def evaluate(make, X, y, folds, green):
    oof = np.zeros(len(y))
    for tr, va in folds:
        oof[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    out = {}
    for name, m in [("green", green), ("all", np.ones(len(y), bool))]:
        out[f"{name}_pooled"] = average_precision_score(y[m], oof[m])
        out[f"{name}_folds"] = [average_precision_score(y[va][m[va]], oof[va][m[va]]) for _, va in folds]
    return out


def main():
    train = add_rival_features(load_train())
    y, groups = train[tm.TARGET].values, train[tm.GROUP].values
    green = ((train.sc_during_lap == 0) & (train.vsc_during_lap == 0)).values
    feats = [f for f in tm.FEATURES if f not in tm.DURING_LAP_FLAGS] + RIVAL_FEATURES
    X = tm.prepare(train)
    for c in RIVAL_FEATURES:
        X[c] = train[c]
    X = X[feats]
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    print(f"Train only: {len(X):,} laps, {train.race_id.nunique()} races, {len(feats)} features\n")

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 35),
        }
        r = evaluate(lambda: lgb.LGBMClassifier(**params, **FIXED), X, y, folds, green)
        trial.set_user_attr("all_laps_pr_auc", r["all_pooled"])
        for i, (g, a) in enumerate(zip(r["green_folds"], r["all_folds"]), 1):
            trial.set_user_attr(f"green_fold{i}", g)
            trial.set_user_attr(f"all_fold{i}", a)
        return r["green_pooled"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS,
                   callbacks=[lambda s, t: print(f"trial {t.number:2d}: green {t.value:.4f} "
                                                 f"all {t.user_attrs['all_laps_pr_auc']:.4f} "
                                                 f"(best {s.best_value:.4f})", flush=True)])

    trials = study.trials_dataframe().rename(columns={"value": "green_flag_pr_auc"})
    trials.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in trials.columns]
    trials.to_csv(RESULTS / "optuna_trials.csv", index=False)
    best = study.best_trial
    (RESULTS / "best_params.json").write_text(json.dumps({
        "feature_set": "ablation + rival", "features": feats,
        "objective": "pooled out-of-fold PR-AUC on green-flag laps, CV 2023-25",
        "best_trial": best.number, "green_flag_pr_auc": best.value,
        "all_laps_pr_auc": best.user_attrs["all_laps_pr_auc"],
        "params": {**best.params, **FIXED}}, indent=2) + "\n")

    # untuned baseline = train_models.make_lgbm on the same features and folds
    b = evaluate(tm.make_lgbm, X, y, folds, green)
    ua = best.user_attrs
    rows = []
    for subset, key in [("green-flag laps", "green"), ("all laps", "all")]:
        tuned_folds = [ua[f"{key}_fold{i}"] for i in range(1, 6)]
        tuned_pooled = best.value if key == "green" else ua["all_laps_pr_auc"]
        for name, pooled, fl in [("untuned baseline", b[f"{key}_pooled"], b[f"{key}_folds"]),
                                 (f"tuned (trial {best.number})", tuned_pooled, tuned_folds)]:
            rows.append({"subset": subset, "model": name, "pooled": pooled,
                         **dict(zip(FOLD_COLS, fl)), "fold_mean": np.mean(fl)})
        rows.append({"subset": subset, "model": "gain", "pooled": tuned_pooled - b[f"{key}_pooled"],
                     **{c: t - u for c, t, u in zip(FOLD_COLS, tuned_folds, b[f"{key}_folds"])},
                     "fold_mean": np.mean(tuned_folds) - np.mean(b[f"{key}_folds"]),
                     "folds_improved": int(sum(t > u for t, u in zip(tuned_folds, b[f"{key}_folds"])))})
    comp = pd.DataFrame(rows)

    ref = pd.read_csv(RESULTS / "rival_features_cv.csv")
    ref = ref[(ref.feature_set == "ablation + rival") & (ref.model == "LightGBM")].set_index("subset")
    ok = all(abs(ref.loc[s, "pr_auc_pooled"] - b[f"{k}_pooled"]) < 1e-12
             for s, k in [("green-flag laps", "green"), ("all laps", "all")])

    pd.set_option("display.width", 200)
    print(f"\nBest trial {best.number}: " + ", ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in best.params.items()))
    print("\nLightGBM, ablation + rival, CV 2023-25 PR-AUC")
    print(comp.to_string(index=False, float_format="{:.4f}".format, na_rep=""))
    print(f"\nUntuned baseline reproduces rival_features_cv.csv: {'yes' if ok else 'NO'}")
    print("Saved results/best_params.json and results/optuna_trials.csv")


if __name__ == "__main__":
    main()
