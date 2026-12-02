# CS7052 group handover

Our CS7052 project studies how to explain machine-learning predictions of F1 pit stops. Using OpenF1 driver-lap data, we predict whether a driver pits at the end of the current lap (`pit_this_lap`). We train on 2023–2025 races with cross-validation grouped by `race_id` and use the 2026 races as a holdout. Logistic Regression is the baseline and LightGBM is the main model for the explanation work.

## Current status

- **Data complete.** [The lap dataset](../data/laps_dataset.csv) contains the training and holdout splits. [The build report](../data/build_report.txt) records coverage and labelling decisions by race.
- **V1 models complete.** The comparison includes v1, the strict-feature experiment, and the clean ablation that removes both during-lap safety-car flags. V1 includes the during-lap flags. The ablation is the starting point for improvements that use information available before the lap.
- **Final model and SHAP plots available.** The tuned LightGBM with rival features scores 0.1480 average precision on the green-flag holdout. Its explanations use the rebuilt dataset. [Final results](../results/final/final_results.csv) · [Final SHAP outputs](../results/shap_final)

| Version | CV PR-AUC | CV F1 | 2026 PR-AUC | 2026 F1 |
| --- | ---: | ---: | ---: | ---: |
| v1 · Logistic Regression | 0.1415 | 0.2014 | 0.2247 | 0.2423 |
| v1 · LightGBM | 0.1858 | 0.2359 | 0.2053 | 0.2370 |
| strict lap-start features + balanced weights · Logistic Regression | 0.0686 | 0.1064 | 0.0930 | 0.1026 |
| strict lap-start features + balanced weights · LightGBM | 0.1250 | 0.1706 | 0.1012 | 0.1503 |
| v1 without during-lap safety car · Logistic Regression | 0.0757 | 0.1491 | 0.0829 | 0.1304 |
| v1 without during-lap safety car · LightGBM | 0.1182 | 0.1981 | 0.0943 | 0.1578 |

The table uses all laps from the rebuilt dataset. Scores are rounded to four decimal places. PR-AUC is reported as average precision. [Full metrics](../results/metrics_comparison.csv)

## Rules for model changes

1. Only information known before the lap is used (no leakage).
2. GroupKFold by `race_id` is used for all tuning.
3. Nothing is tuned or chosen on the 2026 test set.

## Ownership

| Owner | Work |
| --- | --- |
| @Jims0n | Improvement round and exploration charts |
| Mate 2 | SHAP and background research |
| Mouad | Clef comparison, Abu Dhabi showcase, project management, and results section |

## Key dates

- **Submission** Friday 11 December 2026, 3pm
- **Viva** Wednesday 16 December 2026

Use the pull request template to record results, decisions, reproduction commands, and the next handover. [Pull request template](../.github/pull_request_template.md)
