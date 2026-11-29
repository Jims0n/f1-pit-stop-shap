# Improvement round

Improvement round and exploration charts are owned by @Jims0n. [Tracking issue #1](https://github.com/Jims0n/f1-pit-stop-shap/issues/1)

## Task list

- [ ] 0. Clean ablation. Run v1 minus only `sc_during_lap` and `vsc_during_lap`. Start by checking the existing ablation in `results/metrics_comparison.csv`.
- [ ] 1. Rival features. Add whether the car ahead pitted on the previous lap, whether the teammate pitted on the previous lap, and the number of cars that pitted on the previous lap.
- [ ] 2. Expected stint length. Estimate it per circuit and tyre compound from earlier seasons only. Add `tyre_age` divided by the expected stint length.
- [ ] 3. Tuning. Try `scale_pos_weight` and approximately 50 Optuna trials. Use GroupKFold by `race_id` and optimise PR-AUC.
- [ ] 4. Comparison. Put the CV results for all versions in `results/improvements.csv`. Test the best version once on 2026.
- [ ] 5. Exploration charts. Save pit rate versus tyre age by compound, the safety-car effect, and a 2023–25 versus 2026 comparison in `results/eda/`.
- [ ] 6. Data check. Check whether the same pit-stop rule was used for every race, whether red-flag tyre changes were dropped on purpose, and which approximately two laps per driver are dropped.

## Rules

1. Only information known before the lap is used (no leakage).
2. GroupKFold by `race_id` is used for all tuning.
3. Nothing is tuned or chosen on the 2026 test set.
