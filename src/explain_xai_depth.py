"""Compare explanations of the saved final models without refitting them."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import Booster
from matplotlib.ticker import PercentFormatter
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

if __package__:
    from .explain_shap import COMPOUND_COLORS, SEED, TRAIN_SAMPLE, explain, save_figure
    from .explain_shap_final import FEATURE_LABELS
    from .features import add_rival_features
    from .final_test import BASELINE, RIVAL, design, green_mask
else:
    from explain_shap import COMPOUND_COLORS, SEED, TRAIN_SAMPLE, explain, save_figure
    from explain_shap_final import FEATURE_LABELS
    from features import add_rival_features
    from final_test import BASELINE, RIVAL, design, green_mask


REPEATS = 10
THREADS = 4
KEYS = ["race_id", "driver_number", "lap_number"]
TARGET = "pit_this_lap"
ERAS = ("2023–25", "2026")


def permutation_table(booster, inputs, truth, baseline, shap_values):
    # Reuse the ten seeded shuffles across columns within each cohort.
    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(len(inputs)) for _ in range(REPEATS)]
    shuffled = inputs.copy()
    rows = []
    for column, feature in enumerate(inputs.columns):
        print(f"  Permuting {FEATURE_LABELS[feature]} ({column + 1}/{inputs.shape[1]})", flush=True)
        original = inputs[feature].array
        drops = []
        for permutation in permutations:
            shuffled[feature] = original.take(permutation)
            scores = booster.predict(shuffled, validate_features=True, num_threads=THREADS)
            drops.append(baseline - average_precision_score(truth, scores))
        shuffled[feature] = original
        rows.append({"feature": feature, "label": FEATURE_LABELS[feature], "baseline_pr_auc": baseline,
                     "mean_pr_auc_drop": np.mean(drops), "repeat_sd": np.std(drops, ddof=1),
                     "mean_abs_shap": np.abs(shap_values[:, column]).mean()})
    comparison = pd.DataFrame(rows)
    for score, rank in [("mean_pr_auc_drop", "permutation_rank"), ("mean_abs_shap", "shap_rank")]:
        comparison[rank] = comparison[score].rank(method="average", ascending=False)
    correlation = spearmanr(comparison["permutation_rank"], comparison["shap_rank"]).statistic
    return comparison.sort_values("permutation_rank", kind="stable"), correlation


def recover_logreg(train, test, probabilities, categorical):
    # Recreate make_logreg's column transforms. Training labels are never read here.
    numeric = [name for name in train.columns if name not in categorical]
    train_values, test_values = (frame[numeric].to_numpy(dtype=float) for frame in (train, test))
    missing_train, missing_test = np.isnan(train_values), np.isnan(test_values)
    indicators = missing_train.any(axis=0)
    medians = np.nanmedian(train_values, axis=0)
    if np.isnan(medians).any():
        raise ValueError("Cannot reconstruct preprocessing with an entirely missing training column.")
    train_filled = np.column_stack([np.where(missing_train, medians, train_values), missing_train[:, indicators]])
    test_filled = np.column_stack([np.where(missing_test, medians, test_values), missing_test[:, indicators]])
    sd = train_filled.std(axis=0)
    standardized = (test_filled - train_filled.mean(axis=0)) / np.where(sd == 0, 1, sd)
    labels = [FEATURE_LABELS[name] for name in numeric]
    labels.extend(f"Missing {FEATURE_LABELS[name].lower()}" for name, flag in zip(numeric, indicators) if flag)

    compound_levels = sorted(train["compound"].dropna().unique())
    one_hot = np.column_stack([test["compound"].eq(level).to_numpy() for level in compound_levels])
    matrix = np.column_stack([np.ones(len(test)), one_hot, standardized])
    if not np.all((probabilities > 0) & (probabilities < 1)):
        raise ValueError("Saved Logistic Regression probabilities must be strictly between 0 and 1.")

    # Invert the saved binary logit equations, then check identifiability in the null space.
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(matrix.shape) * np.finfo(float).eps))
    weights = right[:rank].T @ ((left[:, :rank].T @ logit(probabilities)) / singular[:rank])
    residual = float(np.max(np.abs(expit(matrix @ weights) - probabilities)))
    if residual > 1e-8:
        raise ValueError(f"Reconstructed logits do not reproduce the saved probabilities (error {residual:.3g}).")
    width = 1 + len(compound_levels)
    if np.any(np.linalg.norm(right[rank:, width:], axis=0) > 1e-8):
        raise ValueError("At least one standardized numeric coefficient is underidentified.")

    coefficients = pd.DataFrame({"label": labels, "coefficient": weights[width:]})
    coefficients = coefficients.sort_values("coefficient", key=abs, ascending=False, kind="stable")
    absent = [level.title() for level, present in zip(compound_levels, one_hot.any(axis=0)) if not present]
    return coefficients, residual, rank, matrix.shape[1], absent


def compare_top_ten(coefficients, rankings):
    result = pd.DataFrame({"rank": np.arange(1, 11),
                           "logreg_term": coefficients["label"].head(10).to_numpy(),
                           "logreg_standardized_coefficient": coefficients["coefficient"].head(10).to_numpy()})
    for era, suffix in zip(ERAS, ("2023_25", "2026")):
        top = rankings[era].sort_values(["shap_rank", "feature"], kind="stable").head(10)
        result[f"shap_term_{suffix}"] = top["label"].to_numpy()
        result[f"mean_abs_shap_{suffix}"] = top["mean_abs_shap"].to_numpy()
    return result


def dependence_plot(cohorts, attributions, features, path):
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12.5, 5.5), layout="constrained")
    column = features.index("laps_in_stint")
    legend = {}
    for ax, (era, (rows, _)) in zip(axes, cohorts.items()):
        points = rows[["laps_in_stint", "compound"]].assign(effect=attributions[era][:, column])
        for compound, group in points.dropna(subset=["laps_in_stint"]).groupby("compound", sort=True, dropna=False):
            name = str(compound).upper() if pd.notna(compound) else "UNKNOWN"
            artist = ax.scatter(group["laps_in_stint"], group["effect"], label=name.title(), s=12,
                                alpha=0.36, linewidths=0, color=COMPOUND_COLORS.get(name, "#777777"))
            legend[name.title()] = artist
        ax.axhline(0, color="#747c83", linewidth=0.8)
        ax.set_title(f"{era} · {len(rows):,} green-flag laps")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("SHAP value (pit-stop log-odds)")
    axes[1].legend(legend.values(), legend.keys(), title="Tyre compound", loc="upper left",
                   bbox_to_anchor=(1.02, 1))
    figure.supxlabel(FEATURE_LABELS["laps_in_stint"])
    figure.suptitle("Contribution of laps in the current stint")
    save_figure(figure, path)


def audited_stop_plot(laps, path):
    # Audit A removes labelled stops followed by UNKNOWN or the end of retained rows.
    ordered = laps.sort_values(KEYS)
    group = ordered.groupby(KEYS[:2], sort=False)
    next_lap = group["lap_number"].shift(-1)
    next_compound = group["compound"].shift(-1)
    flagged = ordered[TARGET].eq(1) & (next_lap.isna() | next_compound.eq("UNKNOWN"))
    counts = ordered.assign(audited=ordered[TARGET].where(~flagged, 0))
    totals = counts.groupby(["split", *KEYS[:2]])[[TARGET, "audited"]].sum().clip(upper=3)
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.7), layout="constrained")
    summaries = []
    for ax, era, split in zip(axes, ERAS, ("train", "test_2026")):
        rows = totals.loc[split]
        before, after = [rows[name].value_counts().reindex(range(4), fill_value=0) for name in (TARGET, "audited")]
        for values, move, label, color in [(before, -0.19, "As recorded", "#697c93"),
                                           (after, 0.19, "After removing flagged stops", "#137768")]:
            bars = ax.bar(np.arange(4) + move, values / len(rows), width=0.37, color=color, label=label)
            ax.bar_label(bars, labels=[f"{count / len(rows):.1%}" for count in values], padding=3, fontsize=8)
        ax.set_xticks(range(4), ["0", "1", "2", "3+"])
        ax.set_title(f"{era} · {len(rows):,} driver-races")
        ax.set_ylim(0, 0.60)
        ax.spines[["top", "right"]].set_visible(False)
        summaries.append((era, len(rows), before.iloc[3], after.iloc[3]))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Share of driver-races")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.supxlabel("Recorded stops per driver-race")
    figure.suptitle("Stops per driver-race before and after the label audit")
    save_figure(figure, path)
    return summaries


def markdown_table(rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def main(data_path, results):
    final = results / "final"
    meta = json.loads((final / "features_final.json").read_text(encoding="utf-8"))
    features = meta["features"]
    booster = Booster(model_file=str(final / meta["model_file"]))
    if features != RIVAL or booster.feature_name() != features or meta["categorical"] != ["compound"]:
        raise ValueError("Saved final features do not match the frozen rival model inputs.")

    laps = pd.read_csv(data_path)
    splits = [laps.loc[laps["split"].eq(split)].reset_index(drop=True) for split in ("train", "test_2026")]
    designs = [design(add_rival_features(rows))[features] for rows in splits]
    train, test = splits
    train_inputs, test_inputs = designs
    saved = pd.read_csv(final / "predictions_test_2026.csv")
    pd.testing.assert_frame_equal(test[KEYS + [TARGET]], saved[KEYS + [TARGET]])
    coefficients, error, rank, width, absent = recover_logreg(train_inputs, test_inputs, saved[BASELINE].to_numpy(),
                                                               meta["categorical"])
    print(f"Recovered identifiable Logistic Regression coefficients (max probability error {error:.3g})", flush=True)

    sampled = train.loc[green_mask(train)].sample(n=TRAIN_SAMPLE, random_state=SEED)
    eligible = green_mask(test)
    cohorts = {ERAS[0]: (sampled, train_inputs.loc[sampled.index]),
               ERAS[1]: (test.loc[eligible], test_inputs.loc[eligible])}
    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent", model_output="raw")
    published = pd.read_csv(results / "shap_final" / "mean_abs_shap_comparison.csv").set_index("feature").loc[features]
    rankings, attributions, metrics = {}, {}, []
    for era, (rows, inputs) in cohorts.items():
        print(f"{era}: {len(rows):,} green-flag laps", flush=True)
        truth = rows[TARGET].to_numpy()
        probability = booster.predict(inputs, validate_features=True, num_threads=THREADS)
        if era == "2026":
            np.testing.assert_allclose(probability, saved.loc[eligible, meta["selected"]], atol=1e-14, rtol=0)
        baseline = average_precision_score(truth, probability)
        predicted = probability >= meta["threshold"]
        values = explain(explainer, booster, inputs, feature_labels=FEATURE_LABELS).values
        column = "mean_abs_shap_2023_25" if era == "2023–25" else "mean_abs_shap_2026"
        np.testing.assert_allclose(np.abs(values).mean(axis=0), published[column], atol=1e-12, rtol=0)
        table, rho = permutation_table(booster, inputs, truth, baseline, values)
        rankings[era] = table.assign(era=era)
        attributions[era] = values
        metrics.append([era, f"{len(rows):,}", f"{truth.sum():,}", f"{baseline:.6f}",
                        f"{precision_score(truth, predicted):.6f}", f"{recall_score(truth, predicted):.6f}",
                        f"{f1_score(truth, predicted):.6f}", f"{rho:.6f}"])
        print(f"  Spearman rho {rho:.6f}", flush=True)

    out = results / "xai_depth"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rankings.values(), ignore_index=True).to_csv(out / "permutation_vs_shap.csv", index=False)
    compare_top_ten(coefficients, rankings).to_csv(out / "logreg_vs_shap_top10.csv", index=False)
    dependence_plot(cohorts, attributions, features, out / "shap_dependence_laps_in_stint.png")

    eda = results / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    audit_totals = audited_stop_plot(laps, eda / "stops_per_driver_audited.png")
    stops = [[era, f"{before}/{n} ({before/n:.2%})", f"{after}/{n} ({after/n:.2%})"]
             for era, n, before, after in audit_totals]

    summary = ["# Frozen-model explanation comparisons", "",
               f"Green-flag cohorts use {TRAIN_SAMPLE:,} sampled 2023–25 laps (seed {SEED}) and all 2026 green-flag laps. "
               f"The frozen classification threshold is `{meta['threshold']}`. The training sample uses in-sample model scores.",
               "", markdown_table([["Era", "Laps", "Pit laps", "PR-AUC", "Precision", "Recall", "F1", "Spearman ρ"],
                                     ["---"] * 8, *metrics]), "",
               "## Permutation and SHAP", "",
               f"For each feature, shuffle that column {REPEATS} times within the cohort and record the drop in average precision. "
               "The CSV includes the mean drop and sample standard deviation. Tree SHAP values are on the pit-stop log-odds scale. "
               "Both rankings use average ranks for ties. Spearman ρ compares them over all 25 features. "
               "[Permutation importance method](https://scikit-learn.org/stable/modules/permutation_importance.html)", "",
               "## Logistic Regression coefficients and SHAP", "",
               "The saved final evaluation includes the rival Logistic Regression probabilities. Reconstruct the original "
               "numeric preprocessing from training medians, means, and scales. Solve the saved logit equations across all 2026 rows without "
               f"using target labels. The system has rank {rank} of {width} and reproduces saved probabilities within {error:.2g}. "
               "All standardized numeric and missing-value terms are individually identifiable. One-hot compound terms are "
               f"unscaled and share an intercept offset, so the coefficient ranking omits them. The holdout has no {', '.join(absent)} rows.", "",
               "Signed Logistic Regression coefficients are log-odds changes per training standard deviation. The tables compare "
               "ranks because LightGBM SHAP magnitudes describe an average contribution rather than a unit change.", "",
               "## Exploration charts", "",
               "The frozen repo has the tyre-age, safety-car, and raw era charts. The new chart removes labelled stops followed by an "
               "unknown compound or no later retained lap, while keeping each driver-race in the denominator. B flags identify unlabelled boundaries.", "",
               markdown_table([["Era", "3+ stops as recorded", "3+ after removing A labels"], ["---"] * 3, *stops]), ""]
    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/laps_dataset.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.data, args.results)
