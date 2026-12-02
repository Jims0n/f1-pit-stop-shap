"""Reproduce the final LightGBM score and explain green-flag laps with Tree SHAP."""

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
from sklearn.metrics import average_precision_score

if __package__:
    from . import explain_shap as plots
    from .features import add_rival_features
    from .final_test import design, green_mask
else:
    import explain_shap as plots
    from features import add_rival_features
    from final_test import design, green_mask


FEATURE_LABELS = {
    **plots.FEATURE_LABELS,
    "car_ahead_pitted_prev": "Car ahead pitted on previous lap",
    "car_behind_pitted_prev": "Car behind pitted on previous lap",
    "teammate_pitted_prev": "Teammate pitted on previous lap",
    "n_pitted_prev": "Cars that pitted on previous lap",
}


def green_inputs(rows, metadata):
    # Our explanation reuses Jimson's training inputs and applies the evaluation mask last.
    with_rivals = add_rival_features(rows.reset_index(drop=True))
    inputs = design(with_rivals)[metadata["features"]]
    if inputs.select_dtypes(include="category").columns.tolist() != metadata["categorical"]:
        raise ValueError("Prepared categories do not match features_final.json.")
    mask = green_mask(with_rivals)
    return with_rivals.loc[mask].reset_index(drop=True), inputs.loc[mask].reset_index(drop=True)


def reproduce(booster, inputs, test, final, metadata):
    probability = booster.predict(inputs, validate_features=True)
    score = average_precision_score(test["pit_this_lap"], probability)
    recorded = pd.read_csv(final / "final_results.csv").set_index("candidate")
    expected = recorded.at[metadata["selected"], "test_green_pr_auc"]
    print(f"2026 green-flag PR-AUC {score:.12f} (recorded {expected:.12f}; {len(test):,} laps)", flush=True)
    if not np.isclose(score, expected, atol=1e-8, rtol=0):
        raise SystemExit("The saved model did not reproduce the recorded green-flag PR-AUC.")
    return probability


def select_examples(test, probability, threshold, values, rival_columns):
    correct = (test["pit_this_lap"].to_numpy() == 1) & (probability >= threshold)
    candidates = np.flatnonzero(correct)
    magnitude = np.abs(values[candidates])
    top_three = np.argsort(-magnitude, axis=1, kind="stable")[:, :3]
    qualifies = np.isin(top_three, rival_columns).any(axis=1)
    if not qualifies.any():
        raise ValueError("No correctly predicted green-flag stop has a rival feature in its SHAP top three.")

    # Highlight the strongest qualifying rival contribution, then show two other races.
    strongest = magnitude[qualifies][:, rival_columns].max(axis=1).argmax()
    featured = candidates[qualifies][strongest]
    others = test.iloc[candidates].assign(probability=probability[candidates])
    others = others.loc[others["race_id"].ne(test.at[featured, "race_id"])]
    others = others.sort_values("probability", ascending=False, kind="stable").drop_duplicates("race_id").head(2)
    if others.empty:
        raise ValueError("Expected another correctly predicted green-flag stop from a different race.")
    return [featured, *others.index]


def plot_waterfalls(indices, test, explanation, features, probability, threshold, out):
    for number, index in enumerate(indices, start=1):
        lap = test.loc[index]
        values = lap[features].to_numpy(copy=True)
        compound = features.index("compound")
        values[compound] = str(values[compound]).title()
        case = shap.Explanation(
            values=explanation.values[index], base_values=explanation.base_values[index],
            data=values, feature_names=explanation.feature_names,
        )
        figure, ax = plt.subplots()
        shap.plots.waterfall(case, max_display=12, show=False)
        race = lap["race_id"].removeprefix("2026_").replace("_", " ")
        figure.set_size_inches(11.5, 8)
        figure.subplots_adjust(left=0.39, right=0.95, top=0.79, bottom=0.18)
        figure.suptitle(f"2026 {race} · Driver {lap['driver_number']} · Lap {lap['lap_number']}\n"
                        f"Green flag · Pit probability {probability[index]:.1%} · Threshold {threshold:.1%}",
                        fontsize=15, y=0.97)
        ax.set_xlabel("Model output", labelpad=23)
        figure.text(0.67, 0.028, "SHAP contributions and model output are in pit-stop log-odds.",
                    ha="center", fontsize=10)
        plots.save_figure(figure, out / f"waterfall_{number:02d}.png")
        top_three = np.argsort(-np.abs(case.values), kind="stable")[:3]
        terms = ", ".join(f"{case.feature_names[j]} {case.values[j]:+.3f}" for j in top_three)
        print(f"Waterfall {number}: {lap['race_id']}, driver {lap['driver_number']}, lap {lap['lap_number']}, "
              f"p={probability[index]:.4f}; top three (log-odds): {terms}", flush=True)


def main(data_path, results):
    final = results / "final"
    metadata = json.loads((final / "features_final.json").read_text(encoding="utf-8"))
    features = metadata["features"]
    booster = Booster(model_file=str(final / metadata["model_file"]))
    if booster.feature_name() != features:
        raise ValueError("The saved LightGBM feature order does not match features_final.json.")

    laps = pd.read_csv(data_path)
    test, test_inputs = green_inputs(laps.loc[laps["split"].eq("test_2026")], metadata)
    probability = reproduce(booster, test_inputs, test, final, metadata)
    _, train_inputs = green_inputs(laps.loc[laps["split"].eq("train")], metadata)
    train_inputs = train_inputs.sample(n=plots.TRAIN_SAMPLE, random_state=plots.SEED)

    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent", model_output="raw")
    print(f"Explaining {len(train_inputs):,} sampled green-flag training laps (seed {plots.SEED})", flush=True)
    train_shap = plots.explain(explainer, booster, train_inputs, feature_labels=FEATURE_LABELS)
    print(f"Explaining all {len(test_inputs):,} green-flag holdout laps", flush=True)
    test_shap = plots.explain(explainer, booster, test_inputs, feature_labels=FEATURE_LABELS)

    rankings = plots.feature_rankings(features, train_shap, test_shap)
    rankings["rank_change"] = rankings["rank_2023_25"] - rankings["rank_2026"]
    order = rankings.index.to_numpy()
    threshold = metadata["threshold"]
    rival_columns = [features.index(feature) for feature in metadata["rival_features"]]
    indices = select_examples(test, probability, threshold, test_shap.values, rival_columns)

    out = results / "shap_final"
    out.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(out / "mean_abs_shap_comparison.csv", index=False)
    plots.plot_beeswarm(train_shap, out / "beeswarm_2023_25.png",
                       f"2023–25 green-flag laps · {len(train_inputs):,} sampled", order=order)
    plots.plot_beeswarm(test_shap, out / "beeswarm_2026.png",
                       f"2026 green-flag laps · all {len(test_inputs):,}", order=order)
    plots.plot_comparison(rankings, len(train_inputs), len(test_inputs), out,
                          title="Feature importance by period · Green-flag laps")
    plot_waterfalls(indices, test, test_shap, features, probability, threshold, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/laps_dataset.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.data, args.results)
