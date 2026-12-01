"""
CS7052 - F1 pit-stop prediction: does tyre_life_used help? (CV 2023-25 only)

Compares, with the same models and 5-fold GroupKFold by race as src/train_models.py:
    ablation + rival                   (baseline, as in rival_features_cv.py)
    ablation + rival + tyre_life_used
tyre_life_used = tyre_age / median completed stint length for (circuit, compound).
The medians are fitted on the TRAINING folds of each split only and applied to
the validation fold (features.tyre_life_for_split). The 2026 season is NOT used.

Run from the project root:   python src/tyre_life_cv.py
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import train_models as tm  # noqa: E402
from features import RIVAL_FEATURES, add_rival_features, tyre_life_for_split  # noqa: E402

OUT = ROOT / "results" / "tyre_life_cv.csv"
FOLD_COLS = [f"fold{i}" for i in range(1, 6)]


def main():
    df = pd.read_csv(ROOT / "data" / "laps_dataset.csv")
    train = add_rival_features(df[df.split == "train"].reset_index(drop=True))
    y, groups = train[tm.TARGET].values, train[tm.GROUP].values
    green = ((train.sc_during_lap == 0) & (train.vsc_during_lap == 0)).values

    X = tm.prepare(train)
    for c in RIVAL_FEATURES:
        X[c] = train[c]
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))

    base = [f for f in tm.FEATURES if f not in tm.DURING_LAP_FLAGS] + RIVAL_FEATURES
    sets = {"ablation + rival": base, "ablation + rival + tyre_life_used": base + ["tyre_life_used"]}
    rows, coverage = [], []
    for set_name, feats in sets.items():
        numeric = [f for f in feats if f not in tm.CATEGORICAL]
        models = {"LightGBM": tm.make_lgbm, "Logistic Regression": partial(tm.make_logreg, numeric)}
        for model, make in models.items():
            print(f"Training {set_name} / {model}", flush=True)
            oof = np.zeros(len(X))
            for k, (tr, va) in enumerate(folds):
                Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
                if "tyre_life_used" in feats:
                    # medians from the training folds only
                    fit, val = tyre_life_for_split(train.iloc[tr], train.iloc[va])
                    Xtr["tyre_life_used"], Xva["tyre_life_used"] = fit.tyre_life_used, val.tyre_life_used
                    if model == "LightGBM":
                        coverage.append({"fold": k + 1, "val_rows": len(va),
                                         "val_missing": int(val.tyre_life_used.isna().sum()),
                                         "val_circuits_unseen_in_train": len(set(val.circuit) - set(fit.circuit))})
                oof[va] = make().fit(Xtr[feats], y[tr]).predict_proba(Xva[feats])[:, 1]
            for subset, m in [("all laps", np.ones(len(y), bool)), ("green-flag laps", green)]:
                per_fold = [average_precision_score(y[va][m[va]], oof[va][m[va]]) for _, va in folds]
                rows.append({"feature_set": set_name, "model": model, "subset": subset,
                             "pr_auc_pooled": average_precision_score(y[m], oof[m]),
                             **dict(zip(FOLD_COLS, per_fold)), "fold_mean": np.mean(per_fold)})
    res = pd.DataFrame(rows)

    key = ["model", "subset"]
    a = res[res.feature_set == "ablation + rival"].set_index(key)
    b = res[res.feature_set == "ablation + rival + tyre_life_used"].set_index(key)
    cols = ["pr_auc_pooled", *FOLD_COLS, "fold_mean"]
    gain = (b[cols] - a[cols]).reset_index().assign(feature_set="gain (+ tyre_life_used)")
    gain["folds_improved"] = (b[FOLD_COLS] > a[FOLD_COLS]).sum(axis=1).values
    res = pd.concat([res, gain], ignore_index=True)
    res.to_csv(OUT, index=False)

    # the baseline must reproduce rival_features_cv.csv
    ref = pd.read_csv(ROOT / "results" / "rival_features_cv.csv")
    ref = ref[ref.feature_set == "ablation + rival"].set_index(key)
    ok = (a[cols] - ref.loc[a.index, cols]).abs().max().max() < 1e-12

    pd.set_option("display.width", 220)
    print("\nPer-fold tyre_life_used coverage on the validation fold:")
    print(pd.DataFrame(coverage).to_string(index=False))
    for subset in ["all laps", "green-flag laps"]:
        print(f"\nCV 2023-25 PR-AUC, {subset}")
        print(res[res.subset == subset].sort_values(["model", "feature_set"])
              [["feature_set", "model", *cols, "folds_improved"]]
              .to_string(index=False, float_format="{:.4f}".format, na_rep=""))
    print(f"\nBaseline reproduces results/rival_features_cv.csv: {'yes' if ok else 'NO'}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
