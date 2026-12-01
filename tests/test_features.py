"""Unit test for src/features.py: rival features must come from the previous lap only.

Run:  python tests/test_features.py      (or: python -m pytest tests)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import (RIVAL_FEATURES, add_rival_features, expected_stint_length,  # noqa: E402
                      tyre_life_for_split)


def tiny_race():
    # One race, 4 cars, laps 2-4. Teams: A = cars 1 & 2, B = cars 3 & 4.
    # position = position at the START of the lap.
    rows = [
        # lap 2: car 2 (P2) and car 4 (P4) pit
        ("R", 1, "A", 2, 1, 0), ("R", 2, "A", 2, 2, 1), ("R", 3, "B", 2, 3, 0), ("R", 4, "B", 2, 4, 1),
        # lap 3: order changed after the stops; car 3 pits
        ("R", 1, "A", 3, 1, 0), ("R", 3, "B", 3, 2, 1), ("R", 2, "A", 3, 3, 0), ("R", 4, "B", 3, 4, 0),
        # lap 4: nobody pits
        ("R", 1, "A", 4, 1, 0), ("R", 2, "A", 4, 2, 0), ("R", 3, "B", 4, 3, 0), ("R", 4, "B", 4, 4, 0),
    ]
    return pd.DataFrame(rows, columns=["race_id", "driver_number", "team_name", "lap_number",
                                       "position", "pit_this_lap"])


def feats(df, driver, lap):
    r = df[(df.driver_number == driver) & (df.lap_number == lap)].iloc[0]
    return tuple(int(r[c]) for c in RIVAL_FEATURES)


def test_values_come_from_previous_lap():
    out = add_rival_features(tiny_race())
    # (ahead, behind, teammate, n_pitted_prev)
    # lap 2: lap 1 is not in the table -> all 0, even though cars 2 and 4 pit on lap 2
    for d in (1, 2, 3, 4):
        assert feats(out, d, 2) == (0, 0, 0, 0)
    # lap 3: cars 2 and 4 pitted on lap 2
    assert feats(out, 1, 3) == (0, 0, 1, 2)   # leader; behind is car 3 (did not pit lap 2); mate 2 pitted
    assert feats(out, 3, 3) == (0, 1, 1, 2)   # ahead car 1 no; behind car 2 yes; mate 4 yes
    assert feats(out, 2, 3) == (0, 1, 0, 2)   # ahead car 3 no; behind car 4 yes; mate 1 no
    assert feats(out, 4, 3) == (1, 0, 0, 2)   # ahead car 2 yes; last car; mate 3 no
    # lap 4: only car 3 pitted on lap 3
    assert feats(out, 2, 4) == (0, 1, 0, 1)   # behind is car 3
    assert feats(out, 4, 4) == (1, 0, 1, 1)   # ahead is car 3, mate is car 3


def test_current_lap_does_not_change_features():
    base = add_rival_features(tiny_race())
    flipped = tiny_race()
    lap3 = flipped.lap_number == 3
    flipped.loc[lap3, "pit_this_lap"] = 1 - flipped.loc[lap3, "pit_this_lap"]   # change lap 3 only
    out = add_rival_features(flipped)
    same = base.lap_number <= 3
    # lap 2 and lap 3 features are untouched; only lap 4 (whose previous lap is 3) changes
    pd.testing.assert_frame_equal(base.loc[same, RIVAL_FEATURES], out.loc[same, RIVAL_FEATURES])
    assert not base.loc[~same, RIVAL_FEATURES].equals(out.loc[~same, RIVAL_FEATURES])


def stint_table():
    # (race, circuit, compound, tyre_age, pit_this_lap); only pit rows matter for the medians.
    rows = [
        ("A1", "Monza", "SOFT", 10, 1), ("A2", "Monza", "SOFT", 20, 1),     # train: Monza SOFT median 15
        ("A1", "Monza", "HARD", 30, 1),                                      # train: HARD median 30
        ("A2", "Monza", "SOFT", 5, 0),                                       # not a stop: ignored
        ("V", "Monza", "SOFT", 100, 1), ("V", "Monza", "SOFT", 6, 0),        # validation race (extreme)
        ("V", "Suzuka", "HARD", 12, 0),                                      # pair unseen -> HARD fallback
        ("V", "Monza", "UNKNOWN", 4, 0),                                     # unknown -> NaN
    ]
    return pd.DataFrame(rows, columns=["race_id", "circuit", "compound", "tyre_age", "pit_this_lap"])


def test_tyre_life_medians_come_from_training_fold_only():
    df = stint_table()
    tr, va = df[df.race_id != "V"], df[df.race_id == "V"]
    _, va_out = tyre_life_for_split(tr, va)

    # validation rows use the TRAINING medians (Monza SOFT 15, HARD 30), not the
    # full-data median (Monza SOFT = median(10, 20, 100) = 20)
    assert expected_stint_length(df)["pair"][("Monza", "SOFT")] == 20
    assert list(va_out.expected_stint_length.iloc[:3]) == [15, 15, 30]
    assert list(va_out.tyre_life_used.iloc[:3]) == [100 / 15, 6 / 15, 12 / 30]
    assert pd.isna(va_out.tyre_life_used.iloc[3])

    # changing the validation fold's labels/tyre ages cannot change its own feature scale
    va2 = va.copy()
    va2["pit_this_lap"] = 1
    va2["tyre_age"] = [1, 1, 1, 1]
    _, va2_out = tyre_life_for_split(tr, va2)
    assert list(va2_out.expected_stint_length.iloc[:3]) == [15, 15, 30]


if __name__ == "__main__":
    test_values_come_from_previous_lap()
    test_current_lap_does_not_change_features()
    test_tyre_life_medians_come_from_training_fold_only()
    print("all tests passed")
