# Frozen-model explanation comparisons

Green-flag cohorts use 5,000 sampled 2023–25 laps (seed 42) and all 2026 green-flag laps. The frozen classification threshold is `0.3985217865410377`. The training sample uses in-sample model scores.

| Era | Laps | Pit laps | PR-AUC | Precision | Recall | F1 | Spearman ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023–25 | 5,000 | 149 | 0.280215 | 0.297872 | 0.375839 | 0.332344 | 0.910389 |
| 2026 | 22,506 | 512 | 0.148003 | 0.167451 | 0.347656 | 0.226032 | 0.709964 |

## Permutation and SHAP

For each feature, shuffle that column 10 times within the cohort and record the drop in average precision. The CSV includes the mean drop and sample standard deviation. Tree SHAP values are on the pit-stop log-odds scale. Both rankings use average ranks for ties. Spearman ρ compares them over all 25 features. [Permutation importance method](https://scikit-learn.org/stable/modules/permutation_importance.html)

## Logistic Regression coefficients and SHAP

The saved final evaluation includes the rival Logistic Regression probabilities. Reconstruct the original numeric preprocessing from training medians, means, and scales. Solve the saved logit equations across all 2026 rows without using target labels. The system has rank 33 of 35 and reproduces saved probabilities within 3.1e-10. All standardized numeric and missing-value terms are individually identifiable. One-hot compound terms are unscaled and share an intercept offset, so the coefficient ranking omits them. The holdout has no Wet rows.

Signed Logistic Regression coefficients are log-odds changes per training standard deviation. The tables compare ranks because LightGBM SHAP magnitudes describe an average contribution rather than a unit change.

## Exploration charts

The frozen repo has the tyre-age, safety-car, and raw era charts. The new chart removes labelled stops followed by an unknown compound or no later retained lap, while keeping each driver-race in the denominator. B flags identify unlabelled boundaries.

| Era | 3+ stops as recorded | 3+ after removing A labels |
| --- | --- | --- |
| 2023–25 | 128/1336 (9.58%) | 124/1336 (9.28%) |
| 2026 | 90/471 (19.11%) | 70/471 (14.86%) |
