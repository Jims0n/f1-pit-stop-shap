"""
CS7052 - F1 pit-stop prediction: how certain are the 2026 PR-AUC numbers?

Race-level bootstrap on the 2026 test season: resample the 2026 races with
replacement (2,000 times, seed 42), pool their laps and compute PR-AUC for each
model on the same resampled races, giving paired differences. No retraining.

Inputs (from src/train_models.py):
    results/predictions_test_2026.csv            v1 test predictions
    results/predictions_test_2026_ablation.csv   v1 without during-lap safety car
    results/predictions_cv_2023_25*.csv           out-of-fold CV predictions
Also prints each model's 5 per-fold CV PR-AUC values (same GroupKFold by race as
train_models.py) and the 2026 PR-AUC without 2026 Las Vegas.

Run from the project root:   python src/bootstrap_2026.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N_BOOT, SEED = 2000, 42
EXPERIMENTS = {"v1": "", "ablation": "_ablation"}
MODELS = {"LightGBM": "p_lgbm", "LogReg": "p_logreg"}
KEY = ["race_id", "driver_number", "lap_number", "pit_this_lap"]


def load(kind):
    """One frame with lap ids, the label and one probability column per model/experiment."""
    frames = []
    for exp, suffix in EXPERIMENTS.items():
        d = pd.read_csv(RESULTS / f"predictions_{kind}{suffix}.csv")
        frames.append(d[KEY].assign(**{f"{exp} {m}": d[c] for m, c in MODELS.items()}))
    base = frames[0]
    for f in frames[1:]:
        assert (base[KEY].values == f[KEY].values).all(), "prediction files are not aligned"
        base = base.join(f.drop(columns=KEY))
    return base


def bootstrap(test, cols):
    races = test.race_id.unique()
    by_race = {r: test.index[test.race_id == r].values for r in races}
    y, P = test.pit_this_lap.values, test[cols].values
    rng = np.random.default_rng(SEED)
    out = np.empty((N_BOOT, len(cols)))
    for b in range(N_BOOT):
        idx = np.concatenate([by_race[r] for r in rng.choice(races, size=len(races), replace=True)])
        out[b] = [average_precision_score(y[idx], P[idx, j]) for j in range(len(cols))]
    return pd.DataFrame(out, columns=cols)


def main():
    test, cv = load("test_2026"), load("cv_2023_25")
    cols = [f"{e} {m}" for e in EXPERIMENTS for m in MODELS]
    y = test.pit_this_lap.values
    point = {c: average_precision_score(y, test[c]) for c in cols}
    no_lv = test[test.race_id != "2026_Las_Vegas"]
    point_no_lv = {c: average_precision_score(no_lv.pit_this_lap, no_lv[c]) for c in cols}

    boot = bootstrap(test, cols)
    for e in EXPERIMENTS:
        name = f"{e} LogReg - LightGBM"
        boot[name] = boot[f"{e} LogReg"] - boot[f"{e} LightGBM"]
        point[name] = point[f"{e} LogReg"] - point[f"{e} LightGBM"]
        point_no_lv[name] = point_no_lv[f"{e} LogReg"] - point_no_lv[f"{e} LightGBM"]

    # Per-fold CV PR-AUC, same folds as train_models.py
    folds = list(GroupKFold(n_splits=5).split(cv, cv.pit_this_lap, cv.race_id))
    fold_pr = {c: [average_precision_score(cv.pit_this_lap.values[va], cv[c].values[va])
                   for _, va in folds] for c in cols}

    rows = []
    for c in boot.columns:
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        row = {"quantity": c, "pr_auc_2026": point[c], "ci95_low": lo, "ci95_high": hi,
               "boot_mean": boot[c].mean(), "boot_sd": boot[c].std(),
               "pr_auc_2026_excl_las_vegas": point_no_lv[c]}
        if c in fold_pr:
            row.update({f"cv_fold{i + 1}": v for i, v in enumerate(fold_pr[c])})
            row["cv_mean"] = np.mean(fold_pr[c])
        else:
            row["share_boot_gt_0"] = (boot[c] > 0).mean()
        rows.append(row)
    res = pd.DataFrame(rows)
    res.insert(1, "n_races_2026", test.race_id.nunique())
    res.to_csv(RESULTS / "bootstrap_2026.csv", index=False)

    pd.set_option("display.width", 220)
    f4 = "{:.4f}".format
    print(f"Race-level bootstrap: {test.race_id.nunique()} races x {N_BOOT} resamples, seed {SEED}\n")
    print(res[["quantity", "pr_auc_2026", "ci95_low", "ci95_high", "pr_auc_2026_excl_las_vegas"]]
          .to_string(index=False, float_format=f4))
    print("\nP(LogReg - LightGBM > 0) across resamples:",
          {q: f"{s:.1%}" for q, s in zip(res.quantity, res.get("share_boot_gt_0")) if pd.notna(s)})
    print("\nPer-fold CV PR-AUC (2023-25):")
    print(res.dropna(subset=["cv_mean"])[["quantity", *[f"cv_fold{i}" for i in range(1, 6)], "cv_mean"]]
          .to_string(index=False, float_format=f4))
    print("\nSaved results/bootstrap_2026.csv")


if __name__ == "__main__":
    main()
