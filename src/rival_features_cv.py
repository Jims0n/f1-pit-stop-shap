"""
CS7052 - F1 pit-stop prediction: do rival features help? (CV 2023-25 only)

Compares, with the same models and the same 5-fold GroupKFold by race as
src/train_models.py:
    ablation           v1 features without sc_during_lap / vsc_during_lap
    ablation + rival   the same plus the previous-lap rival features (src/features.py)
PR-AUC is reported on all laps and on green-flag laps (no SC/VSC during the
lap), pooled over the out-of-fold predictions and per fold.
The 2026 test season is NOT used.

Run from the project root:   python src/rival_features_cv.py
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
from features import RIVAL_FEATURES, add_rival_features  # noqa: E402

OUT = ROOT / "results" / "rival_features_cv.csv"


def main():
    df = pd.read_csv(ROOT / "data" / "laps_dataset.csv")
    train = df[df.split == "train"].reset_index(drop=True)   # same rows/order as train_models.py
    train = add_rival_features(train)
    y, groups = train[tm.TARGET].values, train[tm.GROUP].values
    green = ((train.sc_during_lap == 0) & (train.vsc_during_lap == 0)).values

    base = [f for f in tm.FEATURES if f not in tm.DURING_LAP_FLAGS]
    X = tm.prepare(train)
    for c in RIVAL_FEATURES:
        X[c] = train[c]
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))

    sets = {"ablation": base, "ablation + rival": base + RIVAL_FEATURES}
    rows = []
    for set_name, feats in sets.items():
        numeric = [f for f in feats if f not in tm.CATEGORICAL]
        models = {"LightGBM": tm.make_lgbm, "Logistic Regression": partial(tm.make_logreg, numeric)}
        for model, make in models.items():
            print(f"Training {set_name} / {model}", flush=True)
            oof = np.zeros(len(X))
            for tr, va in folds:
                oof[va] = make().fit(X.iloc[tr][feats], y[tr]).predict_proba(X.iloc[va][feats])[:, 1]
            for subset, m in [("all laps", np.ones(len(y), bool)), ("green-flag laps", green)]:
                per_fold = [average_precision_score(y[va][m[va]], oof[va][m[va]]) for _, va in folds]
                rows.append({"feature_set": set_name, "model": model, "subset": subset,
                             "pr_auc_pooled": average_precision_score(y[m], oof[m]),
                             **{f"fold{i + 1}": v for i, v in enumerate(per_fold)},
                             "fold_mean": np.mean(per_fold), "fold_sd": np.std(per_fold)})
    res = pd.DataFrame(rows)

    # gain from the rival features, per fold
    key = ["model", "subset"]
    a = res[res.feature_set == "ablation"].set_index(key)
    b = res[res.feature_set == "ablation + rival"].set_index(key)
    cols = ["pr_auc_pooled", *[f"fold{i}" for i in range(1, 6)], "fold_mean"]
    gain = (b[cols] - a[cols]).reset_index().assign(feature_set="gain (rival - ablation)")
    gain["folds_improved"] = (b[[f"fold{i}" for i in range(1, 6)]] > a[[f"fold{i}" for i in range(1, 6)]]).sum(axis=1).values
    res = pd.concat([res, gain], ignore_index=True)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)

    # check the ablation baseline against results/metrics_comparison.csv (all laps, pooled)
    mc = pd.read_csv(ROOT / "results" / "metrics_comparison.csv")
    mc = mc[(mc.experiment == tm.ABLATION) & (mc.data == "CV 2023-25")].set_index("model").pr_auc
    abl = a.xs("all laps", level="subset").pr_auc_pooled
    ok = all(abs(abl[m] - mc[m]) < 1e-9 for m in mc.index)

    print("\nRival features in train (share of laps = 1 / mean):",
          {c: round(float(train[c].mean()), 4) for c in RIVAL_FEATURES})
    pd.set_option("display.width", 220)
    show = ["feature_set", "model", "subset", *cols, "folds_improved"]
    for subset in ["all laps", "green-flag laps"]:
        print(f"\nCV 2023-25 PR-AUC, {subset}")
        print(res[res.subset == subset].sort_values(["model", "feature_set"])[show]
              .to_string(index=False, float_format="{:.4f}".format, na_rep=""))
    print(f"\nAblation baseline reproduces metrics_comparison.csv CV PR-AUC: {'yes' if ok else 'NO'}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
