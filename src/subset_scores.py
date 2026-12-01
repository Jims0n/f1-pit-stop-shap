"""
CS7052 - F1 pit-stop prediction: how well do the models do with and without a safety car?

Scores the saved v1 and ablation predictions (no retraining) on three subsets:
    all laps
    green-flag laps  (sc_during_lap == 0 and vsc_during_lap == 0)
    SC/VSC laps      (sc_during_lap == 1 or vsc_during_lap == 1)
CV 2023-25: pooled PR-AUC plus the 5 per-fold values (same GroupKFold as train_models.py).
2026: PR-AUC plus a 95% race-level bootstrap CI (same method as bootstrap_2026.py:
resample the 2026 races with replacement, 2,000 times, seed 42, then keep the
subset's laps from the resampled races).

Run from the project root:   python src/subset_scores.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bootstrap_2026 import EXPERIMENTS, MODELS, N_BOOT, SEED, load  # noqa: E402

RESULTS = ROOT / "results"
KEY = ["race_id", "driver_number", "lap_number"]
SC_COLS = ["sc_during_lap", "vsc_during_lap"]
SUBSETS = {
    "all laps": lambda d: np.ones(len(d), dtype=bool),
    "green-flag laps": lambda d: ((d.sc_during_lap == 0) & (d.vsc_during_lap == 0)).values,
    "SC/VSC laps": lambda d: ((d.sc_during_lap == 1) | (d.vsc_during_lap == 1)).values,
}


def with_sc(preds, laps):
    out = preds.merge(laps, on=KEY, how="left", validate="one_to_one")
    assert out[SC_COLS].notna().all().all(), "some prediction rows are missing from laps_dataset.csv"
    return out


def pr_auc(y, p):
    return average_precision_score(y, p) if y.sum() > 0 else np.nan


def bootstrap(test, cols, masks):
    """Same race draws as bootstrap_2026.py; each subset is cut from the resampled races."""
    races = test.race_id.unique()
    by_race = {r: test.index[test.race_id == r].values for r in races}
    y, P = test.pit_this_lap.values, test[cols].values
    rng = np.random.default_rng(SEED)
    out = {s: np.full((N_BOOT, len(cols)), np.nan) for s in masks}
    for b in range(N_BOOT):
        idx = np.concatenate([by_race[r] for r in rng.choice(races, size=len(races), replace=True)])
        for s, m in masks.items():
            i = idx[m[idx]]
            if y[i].sum() > 0:
                out[s][b] = [average_precision_score(y[i], P[i, j]) for j in range(len(cols))]
    return out


def main():
    laps = pd.read_csv(ROOT / "data" / "laps_dataset.csv", usecols=KEY + SC_COLS)
    test, cv = with_sc(load("test_2026"), laps), with_sc(load("cv_2023_25"), laps)
    cols = [f"{e} {m}" for e in EXPERIMENTS for m in MODELS]
    folds = list(GroupKFold(n_splits=5).split(cv, cv.pit_this_lap, cv.race_id))

    test_masks = {s: f(test) for s, f in SUBSETS.items()}
    boot = bootstrap(test, cols, test_masks)

    rows, base = [], []
    for s, f in SUBSETS.items():
        cm, tm = f(cv), test_masks[s]
        yc, yt = cv.pit_this_lap.values, test.pit_this_lap.values
        for data, y, m in [("CV 2023-25", yc, cm), ("Test 2026", yt, tm)]:
            base.append({"subset": s, "data": data, "laps": int(m.sum()), "pit_laps": int(y[m].sum()),
                         "pit_rate": y[m].mean()})
        for j, c in enumerate(cols):
            exp, model = c.split(" ", 1)
            fold_vals = [pr_auc(yc[va][cm[va]], cv[c].values[va][cm[va]]) for _, va in folds]
            b = boot[s][:, j]
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            rows.append({
                "experiment": exp, "model": model, "subset": s,
                "cv_laps": int(cm.sum()), "cv_pit_laps": int(yc[cm].sum()), "cv_pit_rate": yc[cm].mean(),
                "cv_pr_auc": pr_auc(yc[cm], cv[c].values[cm]),
                **{f"cv_fold{i + 1}": v for i, v in enumerate(fold_vals)},
                "test_laps": int(tm.sum()), "test_pit_laps": int(yt[tm].sum()),
                "test_pit_rate": yt[tm].mean(),
                "test_pr_auc": pr_auc(yt[tm], test[c].values[tm]),
                "test_ci95_low": lo, "test_ci95_high": hi,
                "boot_resamples_used": int(np.isfinite(b).sum()),
            })
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "subset_scores.csv", index=False)

    pd.set_option("display.width", 220)
    f4 = "{:.4f}".format
    print("Subsets (pit rate = random-guess PR-AUC):")
    b = pd.DataFrame(base)
    print(b.assign(pit_rate=(100 * b.pit_rate).round(2).astype(str) + "%").to_string(index=False))
    print("\nPR-AUC: CV 2023-25 pooled and 2026 with 95% race-level bootstrap CI")
    show = res.assign(test_ci95=res.apply(lambda r: f"{r.test_ci95_low:.3f}-{r.test_ci95_high:.3f}", axis=1))
    print(show[["subset", "experiment", "model", "cv_pr_auc", "test_pr_auc", "test_ci95"]]
          .to_string(index=False, float_format=f4))
    print("\nPer-fold CV PR-AUC")
    print(res[["subset", "experiment", "model", *[f"cv_fold{i}" for i in range(1, 6)]]]
          .to_string(index=False, float_format=f4))
    if (res.boot_resamples_used < N_BOOT).any():
        print("\nSome resamples had no pit laps in the subset and were skipped:",
              res[res.boot_resamples_used < N_BOOT][["subset", "boot_resamples_used"]]
              .drop_duplicates().to_dict("records"))

    # "all laps" must reproduce bootstrap_2026.csv
    ref = RESULTS / "bootstrap_2026.csv"
    if ref.exists():
        r = pd.read_csv(ref).set_index("quantity")
        a = res[res.subset == "all laps"]
        ok = all(abs(r.loc[f"{x.experiment} {x.model}", k1] - x[k2]) < 1e-12
                 for _, x in a.iterrows()
                 for k1, k2 in [("pr_auc_2026", "test_pr_auc"), ("ci95_low", "test_ci95_low"),
                                ("ci95_high", "test_ci95_high")])
        print(f"\n'all laps' reproduces results/bootstrap_2026.csv: {'yes' if ok else 'NO'}")
    print("Saved results/subset_scores.csv")


if __name__ == "__main__":
    main()
