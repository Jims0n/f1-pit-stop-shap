"""
CS7052 - F1 pit-stop prediction: paired 2026 differences for the final models.

Uses only the saved predictions in results/final/predictions_test_2026.csv
(no retraining, no new predictions). Paired race-level bootstrap: each of the
2,000 resamples (seed 42) draws the 2026 races with replacement ONCE and scores
every model on the same draw (same method as bootstrap_2026.py / subset_scores.py).

Differences (PR-AUC, all laps and green-flag laps):
    LightGBM ablation + rival tuned  -  LogReg ablation + rival
    LightGBM ablation + rival tuned  -  LightGBM ablation

Run from the project root:   python src/final_paired.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bootstrap_2026 import N_BOOT, SEED  # noqa: E402
from subset_scores import bootstrap  # noqa: E402

FINAL = ROOT / "results" / "final"
KEY = ["race_id", "driver_number", "lap_number"]
SELECTED = "LightGBM ablation + rival tuned"
PAIRS = [(SELECTED, "LogReg ablation + rival"), (SELECTED, "LightGBM ablation")]


def main():
    preds = pd.read_csv(FINAL / "predictions_test_2026.csv")
    sc = pd.read_csv(ROOT / "data" / "laps_dataset.csv",
                     usecols=KEY + ["sc_during_lap", "vsc_during_lap"])
    test = preds.merge(sc, on=KEY, how="left", validate="one_to_one")
    assert test[["sc_during_lap", "vsc_during_lap"]].notna().all().all()

    models = sorted({m for pair in PAIRS for m in pair})
    green = ((test.sc_during_lap == 0) & (test.vsc_during_lap == 0)).values
    masks = {"all laps": np.ones(len(test), bool), "green-flag laps": green}
    boot = bootstrap(test, models, masks)            # same race draws for every model
    y = test.pit_this_lap.values

    rows = []
    for subset, m in masks.items():
        point = {mod: average_precision_score(y[m], test[mod].values[m]) for mod in models}
        for a, b in PAIRS:
            d = boot[subset][:, models.index(a)] - boot[subset][:, models.index(b)]
            d = d[np.isfinite(d)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"comparison": f"{a} - {b}", "subset": subset,
                         "pr_auc_a": point[a], "pr_auc_b": point[b], "difference": point[a] - point[b],
                         "ci95_low": lo, "ci95_high": hi, "share_resamples_gt_0": (d > 0).mean(),
                         "n_resamples": len(d), "n_races": test.race_id.nunique()})
    res = pd.DataFrame(rows)
    res.to_csv(FINAL / "paired_differences.csv", index=False)

    # sanity check: point PR-AUCs match final_results.csv
    fr = pd.read_csv(FINAL / "final_results.csv").set_index("candidate")
    col = {"all laps": "test_all_pr_auc", "green-flag laps": "test_green_pr_auc"}
    ok = all(abs(fr.loc[a, col[r.subset]] - r.pr_auc_a) < 1e-12 and abs(fr.loc[b, col[r.subset]] - r.pr_auc_b) < 1e-12
             for r in res.itertuples() for a, b in [r.comparison.split(" - ")])

    pd.set_option("display.width", 220)
    print(f"Paired race-level bootstrap: {test.race_id.nunique()} races x {N_BOOT}, seed {SEED}\n")
    print(res[["comparison", "subset", "pr_auc_a", "pr_auc_b", "difference", "ci95_low", "ci95_high",
               "share_resamples_gt_0"]].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nPoint PR-AUCs match results/final/final_results.csv: {'yes' if ok else 'NO'}")
    print("Saved results/final/paired_differences.csv")


if __name__ == "__main__":
    main()
