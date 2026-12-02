"""Explain the saved v1 LightGBM pit-stop model with Tree SHAP."""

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


SEED = 42
TRAIN_SAMPLE = 5_000
FEATURE_LABELS = {
    "compound": "Tyre compound",
    "tyre_age": "Laps on current tyres",
    "laps_in_stint": "Laps in current stint",
    "stint_number": "Stint number",
    "n_dry_compounds_used": "Dry tyre compounds used",
    "needs_second_compound": "Second dry compound still required",
    "is_pit_out_lap": "Pit exit lap",
    "laps_remaining": "Laps remaining",
    "race_progress": "Race progress",
    "position": "Race position",
    "is_leader": "Leading the race",
    "gap_to_leader": "Gap to race leader",
    "gap_ahead": "Gap to car ahead",
    "gap_behind": "Gap to car behind",
    "lapped": "Lapped by the leader",
    "sc_at_lap_start": "Safety car at lap start",
    "vsc_at_lap_start": "Virtual safety car at lap start",
    "sc_during_lap": "Safety car during lap",
    "vsc_during_lap": "Virtual safety car during lap",
    "prev_lap_delta": "Previous lap time versus stint best",
    "track_temperature": "Track temperature",
    "air_temperature": "Air temperature",
    "rainfall": "Rainfall",
}
COMPOUND_COLORS = {
    "SOFT": "#bd382f",
    "MEDIUM": "#a77c00",
    "HARD": "#485876",
    "INTERMEDIATE": "#188056",
    "WET": "#2068b1",
    "UNKNOWN": "#7b657c",
}
SAFETY_FLAGS = ["sc_at_lap_start", "vsc_at_lap_start", "sc_during_lap", "vsc_during_lap"]


def model_inputs(rows, features, categorical, booster):
    inputs = rows[features].copy()
    for feature, categories in zip(categorical, booster.pandas_categorical, strict=True):
        values = inputs[feature].astype(str)
        inputs[feature] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
    return inputs


def explain(explainer, booster, inputs, *, feature_labels=FEATURE_LABELS):
    explanation = explainer(inputs)
    if explanation.values.shape != inputs.shape:
        raise ValueError("Expected one pit-stop log-odds contribution per lap and feature.")
    raw_scores = booster.predict(inputs, raw_score=True, validate_features=True)
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1), raw_scores, rtol=1e-6, atol=1e-7,
        err_msg="SHAP values and base values must add up to the model's pit-stop log-odds.",
    )
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=inputs,
        feature_names=[feature_labels[name] for name in inputs.columns],
    )


def feature_rankings(features, train, test):
    rankings = pd.DataFrame({"feature": features, "label": train.feature_names})
    for period, explanation in (("2023_25", train), ("2026", test)):
        magnitudes = np.abs(explanation.values).mean(axis=0)
        rankings[f"mean_abs_shap_{period}"] = magnitudes
        rankings[f"rank_{period}"] = pd.Series(magnitudes).rank(method="first", ascending=False).astype(int)
    return rankings.sort_values("rank_2023_25")


def save_figure(figure, path):
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_beeswarm(explanation, path, title, *, order=shap.Explanation.abs.mean(0)):
    np.random.seed(SEED)
    figure, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    shap.plots.beeswarm(
        explanation, order=order, max_display=len(explanation.feature_names), ax=ax, plot_size=None,
        s=9, alpha=0.65, show=False,
    )
    ax.set(title=title, xlabel="SHAP value (pit-stop log-odds)")
    save_figure(figure, path)


def plot_comparison(rankings, train_count, test_count, out, *, title="Feature importance by period"):
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 8), layout="constrained")
    positions = np.arange(len(rankings))
    for ax, period, panel_title, color in (
        (axes[0], "2023_25", f"2023–25 · {train_count:,} sampled laps", "#305f91"),
        (axes[1], "2026", f"2026 · {test_count:,} laps", "#167a70"),
    ):
        ax.barh(positions, rankings[f"mean_abs_shap_{period}"], color=color)
        ax.set_title(panel_title, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, rankings["label"])
    axes[0].invert_yaxis()
    figure.suptitle(title, fontsize=15)
    figure.supxlabel("Mean absolute SHAP value (pit-stop log-odds)")
    save_figure(figure, out / "mean_abs_shap_comparison.png")


def plot_dependence(test_rows, explanation, features, out):
    points = test_rows[["tyre_age", "compound"]].assign(
        shap_value=explanation.values[:, features.index("tyre_age")],
    ).dropna(subset=["tyre_age"])
    figure, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for compound, group in points.groupby("compound", sort=True, dropna=False):
        label = str(compound).upper() if pd.notna(compound) else "UNKNOWN"
        ax.scatter(group["tyre_age"], group["shap_value"], color=COMPOUND_COLORS.get(label, "#777777"),
                   label=label.title(), s=13, alpha=0.33, linewidths=0)
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set(title="Contribution of tyre age · 2026", xlabel=FEATURE_LABELS["tyre_age"],
           ylabel="SHAP value for tyre age (pit-stop log-odds)")
    ax.legend(title=FEATURE_LABELS["compound"], loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(figure, out / "tyre_age_dependence.png")


def select_examples(test, probability, threshold):
    correct = (test["pit_this_lap"] == 1) & (probability >= threshold)
    pits = test.loc[correct].assign(probability=probability[correct])
    pits = pits.sort_values("probability", ascending=False, kind="stable")
    safety_car = pits.loc[pits["sc_during_lap"].eq(1)].head(1)
    green = pits.loc[pits[SAFETY_FLAGS].eq(0).all(axis=1) & ~pits["race_id"].isin(safety_car["race_id"])]
    green = green.drop_duplicates("race_id").head(2)
    if len(safety_car) != 1 or len(green) != 2:
        raise ValueError("Expected a correctly predicted safety-car pit lap and two green-flag pit laps in different races.")
    return pd.concat([safety_car, green])


def plot_waterfalls(examples, explanation, features, out):
    for number, (index, lap) in enumerate(examples.iterrows(), start=1):
        under_safety_car = lap["sc_during_lap"] == 1
        scenario = "Safety car during lap" if under_safety_car else "Green flag"
        suffix = "safety_car" if under_safety_car else "green_flag"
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
        figure.subplots_adjust(left=0.39, right=0.96, top=0.79, bottom=0.11)
        figure.suptitle(f"{race} · Driver {lap['driver_number']} · Lap {lap['lap_number']}\n"
                        f"{scenario} · Predicted pit probability {lap['probability']:.1%}", fontsize=15, y=0.97)
        ax.set_xlabel("Model output (pit-stop log-odds)")
        save_figure(figure, out / f"waterfall_{number:02d}_{suffix}.png")
        print(f"Example {number}: {lap['race_id']}, driver {lap['driver_number']}, lap {lap['lap_number']}, "
              f"{scenario.lower()}, probability {lap['probability']:.4f}", flush=True)


def main(data_path, results):
    metadata = json.loads((results / "features.json").read_text(encoding="utf-8"))
    features, categorical = metadata["features"], metadata["categorical"]
    booster = Booster(model_file=str(results / "lightgbm_model.txt"))
    if booster.feature_name() != features:
        raise ValueError("features.json must match the saved LightGBM model's input order.")

    laps = pd.read_csv(data_path)
    train = laps.loc[laps["split"].eq("train")].sample(n=TRAIN_SAMPLE, random_state=SEED)
    test = laps.loc[laps["split"].eq("test_2026")].reset_index(drop=True)
    metrics = pd.read_csv(results / "metrics.csv")
    v1_cv = metrics["model"].eq("LightGBM") & metrics["data"].eq("CV 2023-25")
    threshold = metrics.loc[v1_cv, "threshold"].item()
    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent", model_output="raw")

    print(f"Explaining {len(train):,} sampled training laps (seed {SEED})", flush=True)
    train_shap = explain(explainer, booster, model_inputs(train, features, categorical, booster))
    print(f"Explaining all {len(test):,} holdout laps", flush=True)
    test_inputs = model_inputs(test, features, categorical, booster)
    test_shap = explain(explainer, booster, test_inputs)
    probability = booster.predict(test_inputs, validate_features=True)
    examples = select_examples(test, probability, threshold)

    out = results / "shap"
    out.mkdir(parents=True, exist_ok=True)
    rankings = feature_rankings(features, train_shap, test_shap)
    rankings.to_csv(out / "top_features.csv", index=False)
    plot_beeswarm(train_shap, out / "beeswarm_2023_25.png",
                  f"Global feature effects · 2023–25 ({len(train):,} sampled laps)")
    plot_comparison(rankings, len(train), len(test), out)
    plot_dependence(test, test_shap, features, out)
    plot_waterfalls(examples, test_shap, features, out)
    print(f"Saved SHAP explanations to {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/laps_dataset.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.data, args.results)
