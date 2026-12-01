"""
CS7052 - F1 pit-stop prediction: FINAL test of the improvement round.

This is the ONLY script that scores the improvement-round candidates on the
held-out 2026 season. Run it once; it refuses to overwrite results/final/
unless --force is given.

Candidates (lap-start features only: no sc_during_lap / vsc_during_lap)
    LightGBM            ablation
    LightGBM            ablation + rival
    LightGBM            ablation + rival, tuned (results/best_params.json)
    Logistic Regression ablation
    Logistic Regression ablation + rival

Procedure
    1. 5-fold GroupKFold(race_id) out-of-fold predictions on 2023-25 (same folds,
       prepare(), make_lgbm / make_logreg as train_models.py and tune.py).
       Green-flag and all-laps CV PR-AUC (pooled + per fold); best-F1 threshold
       chosen on the out-of-fold predictions.
    2. Select the candidate with the highest green-flag CV PR-AUC. The choice is
       printed and fixed BEFORE any 2026 row is scored.
    3. Refit every candidate on all of 2023-25 and score each once on 2026:
       PR-AUC on all / green-flag / SC-VSC laps with 95% race-level bootstrap CIs
       (2,000 resamples, seed 42, same method as bootstrap_2026.py), and
       precision / recall / F1 / confusion matrix at the CV threshold.

Outputs in results/final/
    final_results.csv, lightgbm_final.txt (selected model), features_final.json,
    predictions_cv_2023_25.csv, predictions_test_2026.csv,
    confusion_matrices.png, precision_recall_curves.png

Run from the project root:   python src/final_test.py
"""
import argparse
import json
import pickle
import sys
from functools import partial
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import train_models as tm  # noqa: E402
from bootstrap_2026 import N_BOOT, SEED  # noqa: E402
from features import RIVAL_FEATURES, add_rival_features  # noqa: E402
from subset_scores import bootstrap  # noqa: E402

OUT = ROOT / "results" / "final"
FOLD_COLS = [f"fold{i}" for i in range(1, 6)]
BASE = [f for f in tm.FEATURES if f not in tm.DURING_LAP_FLAGS]
RIVAL = BASE + RIVAL_FEATURES
BASELINE = "LogReg ablation + rival"


def candidates():
    best = json.loads((ROOT / "results" / "best_params.json").read_text())
    assert best["features"] == RIVAL, "best_params.json was tuned on a different feature set"
    numeric = lambda feats: [f for f in feats if f not in tm.CATEGORICAL]
    return {
        "LightGBM ablation": ("LightGBM", BASE, tm.make_lgbm, None),
        "LightGBM ablation + rival": ("LightGBM", RIVAL, tm.make_lgbm, None),
        "LightGBM ablation + rival tuned": ("LightGBM", RIVAL,
                                            partial(lgb.LGBMClassifier, **best["params"]), best["params"]),
        "LogReg ablation": ("Logistic Regression", BASE, partial(tm.make_logreg, numeric(BASE)), None),
        BASELINE: ("Logistic Regression", RIVAL, partial(tm.make_logreg, numeric(RIVAL)), None),
    }


def design(df):
    X = tm.prepare(df)
    for c in RIVAL_FEATURES:
        X[c] = df[c]
    return X


def green_mask(df):
    return ((df.sc_during_lap == 0) & (df.vsc_during_lap == 0)).values


def main(force=False):
    if (OUT / "final_results.csv").exists() and not force:
        sys.exit("results/final/final_results.csv already exists: the final test has been run. "
                 "Use --force only if you really mean to re-run it.")
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data" / "laps_dataset.csv")
    train = add_rival_features(df[df.split == "train"].reset_index(drop=True))
    y_tr, g_tr = train[tm.TARGET].values, green_mask(train)
    X_tr = design(train)
    folds = list(GroupKFold(n_splits=5).split(X_tr, y_tr, train[tm.GROUP].values))
    cands = candidates()

    # ---------------- 1. cross-validation (2023-25 only) ----------------------
    rows, cv_preds = {}, train[tm.LAP_ID + [tm.TARGET]].copy()
    for name, (model, feats, make, _) in cands.items():
        print(f"CV: {name}", flush=True)
        oof = np.zeros(len(y_tr))
        for tr, va in folds:
            oof[va] = make().fit(X_tr.iloc[tr][feats], y_tr[tr]).predict_proba(X_tr.iloc[va][feats])[:, 1]
        cv_preds[name] = oof
        r = {"candidate": name, "model": model, "n_features": len(feats),
             "threshold": tm.best_f1_threshold(y_tr, oof)}
        for key, m in [("cv_green", g_tr), ("cv_all", np.ones(len(y_tr), bool))]:
            r[f"{key}_pr_auc"] = average_precision_score(y_tr[m], oof[m])
            for c, (_, va) in zip(FOLD_COLS, folds):
                r[f"{key}_{c}"] = average_precision_score(y_tr[va][m[va]], oof[va][m[va]])
        rows[name] = r
    cv_preds.to_csv(OUT / "predictions_cv_2023_25.csv", index=False)

    # ---------------- 2. selection, fixed before any 2026 scoring -------------
    cv_table = pd.DataFrame(rows.values())
    selected = cv_table.sort_values("cv_green_pr_auc", ascending=False).candidate.iloc[0]
    pd.set_option("display.width", 220)
    print("\nCV 2023-25 (selection metric: green-flag PR-AUC, pooled)")
    print(cv_table[["candidate", "cv_green_pr_auc", *[f"cv_green_{c}" for c in FOLD_COLS],
                    "cv_all_pr_auc", "threshold"]].to_string(index=False, float_format="{:.4f}".format))
    print(f"\n>>> SELECTED (before any 2026 scoring): {selected} "
          f"(green-flag CV PR-AUC {rows[selected]['cv_green_pr_auc']:.4f}, "
          f"threshold {rows[selected]['threshold']:.4f})\n", flush=True)
    (OUT / "selection.json").write_text(json.dumps(
        {"selected": selected, "metric": "green-flag CV PR-AUC (pooled out-of-fold)",
         "cv_green_pr_auc": rows[selected]["cv_green_pr_auc"]}, indent=2) + "\n")

    # ---------------- 3. refit on all 2023-25, score once on 2026 ------------
    test = add_rival_features(df[df.split == "test_2026"].reset_index(drop=True))
    X_te, y_te = design(test), test[tm.TARGET].values
    test_preds = test[tm.LAP_ID + [tm.TARGET]].copy()
    finals = {}
    for name, (model, feats, make, _) in cands.items():
        print(f"Refit + 2026: {name}", flush=True)
        finals[name] = make().fit(X_tr[feats], y_tr)
        test_preds[name] = finals[name].predict_proba(X_te[feats])[:, 1]
    test_preds.to_csv(OUT / "predictions_test_2026.csv", index=False)

    boot_df = test_preds.join(test[["sc_during_lap", "vsc_during_lap"]])
    masks = {"all": np.ones(len(test), bool), "green": green_mask(test), "scvsc": ~green_mask(test)}
    names = list(cands)
    print(f"Bootstrapping {test.race_id.nunique()} races x {N_BOOT} (seed {SEED})", flush=True)
    boot = bootstrap(boot_df, names, masks)
    for j, name in enumerate(names):
        r, p = rows[name], test_preds[name].values
        for key, m in masks.items():
            r[f"test_{key}_laps"], r[f"test_{key}_pit_laps"] = int(m.sum()), int(y_te[m].sum())
            r[f"test_{key}_pr_auc"] = average_precision_score(y_te[m], p[m])
            r[f"test_{key}_ci95_low"], r[f"test_{key}_ci95_high"] = np.nanpercentile(boot[key][:, j], [2.5, 97.5])
        s = tm.scores(y_te, p, r["threshold"])
        r.update({f"test_{k}": s[k] for k in ["precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn"]})
        r["selected"] = name == selected
    res = pd.DataFrame(rows.values())
    res.to_csv(OUT / "final_results.csv", index=False)

    # ---------------- 4. save the selected model and figures ------------------
    model, feats, _, params = cands[selected]
    if model == "LightGBM":
        finals[selected].booster_.save_model(str(OUT / "lightgbm_final.txt"))
        model_file = "lightgbm_final.txt"
    else:
        model_file = "logreg_final.pkl"
        (OUT / model_file).write_bytes(pickle.dumps(finals[selected]))
    (OUT / "features_final.json").write_text(json.dumps({
        "selected": selected, "model": model, "model_file": model_file, "features": feats,
        "categorical": tm.CATEGORICAL, "rival_features": [f for f in RIVAL_FEATURES if f in feats],
        "params": params if params else "train_models.make_lgbm / make_logreg defaults",
        "threshold": rows[selected]["threshold"], "trained_on": "all 2023-25 races (split == train)",
    }, indent=2) + "\n")

    compare = [selected] + ([BASELINE] if BASELINE != selected else [])
    fig, axes = plt.subplots(1, len(compare), figsize=(4.8 * len(compare), 4.4), squeeze=False)
    for ax, name in zip(axes[0], compare):
        r = rows[name]
        cm = np.array([[r["test_tn"], r["test_fp"]], [r["test_fn"], r["test_tp"]]])
        ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm())
        for (a, b), v in np.ndenumerate(cm):
            ax.text(b, a, f"{v:,}", ha="center", va="center", fontsize=12,
                    color="white" if v > cm.max() / 10 else "black")
        ax.set_xticks([0, 1], ["No pit", "Pit"]); ax.set_yticks([0, 1], ["No pit", "Pit"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{name}{' (selected)' if name == selected else ''}\n2026, threshold "
                     f"{r['threshold']:.3f}, F1 = {r['test_f1']:.3f}", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, key, title in [(axes[0], "all", "All laps"), (axes[1], "green", "Green-flag laps")]:
        m = masks[key]
        for name in compare:
            pr, rc, _ = precision_recall_curve(y_te[m], test_preds[name].values[m])
            ax.plot(rc, pr, lw=2, label=f"{name} (PR-AUC {rows[name][f'test_{key}_pr_auc']:.3f})")
        ax.axhline(y_te[m].mean(), ls="--", c="grey", label=f"Random guess ({y_te[m].mean():.3f})")
        ax.set_title(f"2026 test, {title.lower()}"); ax.set_xlabel("Recall"); ax.legend(fontsize=8)
    axes[0].set_ylabel("Precision")
    fig.tight_layout(); fig.savefig(OUT / "precision_recall_curves.png", dpi=160, facecolor="white")
    plt.close(fig)

    # ---------------- 5. summary ----------------------------------------------
    ci = lambda r, k: f"{r[f'test_{k}_pr_auc']:.3f} ({r[f'test_{k}_ci95_low']:.3f}-{r[f'test_{k}_ci95_high']:.3f})"
    summary = pd.DataFrame({
        "candidate": [n + (" *" if n == selected else "") for n in res.candidate],
        "green-flag CV": res.cv_green_pr_auc.map("{:.4f}".format),
        "2026 green-flag (95% CI)": [ci(r, "green") for r in rows.values()],
        "2026 all laps (95% CI)": [ci(r, "all") for r in rows.values()],
        "2026 SC/VSC (95% CI)": [ci(r, "scvsc") for r in rows.values()],
        "threshold": res.threshold.map("{:.3f}".format),
        "2026 F1": res.test_f1.map("{:.3f}".format),
        "2026 P / R": [f"{p:.3f} / {r:.3f}" for p, r in zip(res.test_precision, res.test_recall)],
    })
    print("\nFINAL (* = selected on green-flag CV before scoring 2026)")
    print(summary.to_string(index=False))
    print(f"\nSaved to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run even if results/final exists")
    main(ap.parse_args().force)
