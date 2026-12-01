"""
CS7052 - F1 pit-stop prediction: rival features.

add_rival_features(df) adds four features that use ONLY the previous lap
(lap_number - 1) of the same race, so nothing from the current lap leaks in:

    car_ahead_pitted_prev   car one position ahead (position at the start of
                            this lap) pitted on the previous lap
    car_behind_pitted_prev  same for the car one position behind
    teammate_pitted_prev    the teammate (same team_name) pitted on the previous lap
    n_pitted_prev           number of cars that pitted on the previous lap

`position` is already the position at the START of the lap (as-of join in
build_dataset.py), and a stop on lap L-1 is known before lap L starts.
If the other car, or the previous lap, is not in the dataset (no car ahead
for the leader, retired teammate, lap 2 because lap-1 rows are dropped,
laps after a red flag) the value is 0.
"""
import numpy as np
import pandas as pd

RIVAL_FEATURES = ["car_ahead_pitted_prev", "car_behind_pitted_prev",
                  "teammate_pitted_prev", "n_pitted_prev"]


def add_rival_features(df):
    out = df.copy()
    race, drv, lap = out["race_id"].values, out["driver_number"].values, out["lap_number"].values

    # pit_this_lap of every (race, driver) on the PREVIOUS lap
    pitted = {(r, d, l): p for r, d, l, p in zip(race, drv, lap, out["pit_this_lap"])}
    prev = lambda r, d, l: int(pitted.get((r, d, l - 1), 0)) if d is not None else 0

    # who held each position at the start of each lap (first row wins on a tie)
    pos = out.dropna(subset=["position"])
    by_pos = {}
    for r, l, p, d in zip(pos.race_id, pos.lap_number, pos.position.astype(int), pos.driver_number):
        by_pos.setdefault((r, l, p), d)

    teams = out.groupby(["race_id", "team_name"])["driver_number"].unique()
    mate = {}
    for (r, _), ds in teams.items():
        for d in ds:
            others = [x for x in ds if x != d]
            mate[(r, d)] = others[0] if others else None

    n_prev = out.groupby(["race_id", "lap_number"])["pit_this_lap"].sum().to_dict()

    ahead, behind = [], []
    for r, d, l, p in zip(race, drv, lap, out["position"]):
        if pd.isna(p):
            ahead.append(0); behind.append(0); continue
        p = int(p)
        ahead.append(prev(r, by_pos.get((r, l, p - 1)), l))
        behind.append(prev(r, by_pos.get((r, l, p + 1)), l))
    out["car_ahead_pitted_prev"] = ahead
    out["car_behind_pitted_prev"] = behind
    out["teammate_pitted_prev"] = [prev(r, mate.get((r, d)), l) for r, d, l in zip(race, drv, lap)]
    out["n_pitted_prev"] = [int(n_prev.get((r, l - 1), 0)) for r, l in zip(race, lap)]
    return out


# --------------------------------------------------------------------------- #
# Expected stint length / tyre life used
# --------------------------------------------------------------------------- #
# A "completed stint" is a set of tyres that ended with a pit stop; its length is
# the tyre age on the in-lap (pit_this_lap == 1). These medians use pit labels,
# so they must be FITTED ON TRAINING DATA ONLY:
#   - cross-validation: fit on the training folds, apply to the validation fold
#     (tyre_life_for_split(train_rows, val_rows))
#   - final 2026 model: fit on all 2023-25 races, apply to 2026
#     (tyre_life_for_split(train_2023_25, test_2026))
# Never fit on the full dataset before splitting.
KNOWN_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def expected_stint_length(train_df):
    """Median completed stint length per (circuit, compound), plus a compound-only
    fallback. Returns {"pair": Series[(circuit, compound)], "compound": Series[compound]}."""
    stops = train_df[(train_df["pit_this_lap"] == 1) & train_df["compound"].isin(KNOWN_COMPOUNDS)
                     & train_df["tyre_age"].notna()]
    return {"pair": stops.groupby(["circuit", "compound"])["tyre_age"].median(),
            "compound": stops.groupby("compound")["tyre_age"].median()}


def add_tyre_life_used(df, expected):
    """tyre_life_used = tyre_age / expected stint length (circuit+compound, else compound).
    NaN when the compound is unknown or has no completed stints in the fitted data."""
    out = df.copy()
    pair, comp = expected["pair"].to_dict(), expected["compound"].to_dict()
    exp = [pair.get((c, k), comp.get(k, np.nan)) for c, k in zip(out["circuit"], out["compound"])]
    exp = pd.Series(exp, index=out.index, dtype=float).where(lambda s: s > 0)
    out["expected_stint_length"] = exp
    out["tyre_life_used"] = out["tyre_age"] / exp
    return out


def tyre_life_for_split(fit_df, *apply_dfs):
    """Fit the medians on fit_df only, then add tyre_life_used to fit_df and each apply_df."""
    expected = expected_stint_length(fit_df)
    return tuple(add_tyre_life_used(d, expected) for d in (fit_df, *apply_dfs))
