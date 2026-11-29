"""
CS7052 - F1 pit-stop prediction: how much do the two labelling rules agree?

For every race built with the "stationary in pit box" rule (see
data/build_report.txt), rebuild from ./cache the stops each rule would label,
using the same logic as build_dataset.build_session():
    stationary rule : stop_duration > 0, plus the gap fill (no stop_duration,
                      slow lane time AND a new tyre set) - i.e. the labels used
    tyre-set rule   : pit-lane entry AND a new tyre set (/stints, aligned)

Counts are given for all labelled stops ("all_stops", what the build report's
stops= / disagrees on refer to) and for the rows kept in laps_dataset.csv
("dataset_rows", after dropping lap 1, final laps and red-flag laps).
Agreement = stops both rules label / stops either rule labels.

Run from the project root:   python src/label_rule_agreement.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import build_dataset as bd  # noqa: E402
from data_check import parse_report  # noqa: E402

DATA = ROOT / "data" / "laps_dataset.csv"
OUT = ROOT / "results" / "label_rule_agreement.csv"


def rule_labels(f):
    """Return (stationary_rule, tyre_set_rule) as sets of (driver, lap).
    Mirrors the pit / stints / target block of build_dataset.build_session()."""
    laps = f["laps"].copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    laps["is_pit_out_lap"] = laps.get("is_pit_out_lap", False)
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    total = int(laps["lap_number"].max())

    pit = f["pit"]
    entries, stationary, slow_no_sd = set(), None, set()
    if not pit.empty and "lap_number" in pit:
        pit = pit.dropna(subset=["lap_number", "driver_number"])
        pairs = list(zip(pit["driver_number"].astype(int), pit["lap_number"].astype(int)))
        out_laps = set(zip(laps.loc[laps.is_pit_out_lap, "driver_number"],
                           laps.loc[laps.is_pit_out_lap, "lap_number"]))
        m_next = sum((d, n + 1) in out_laps for d, n in pairs)
        m_same = sum((d, n) in out_laps for d, n in pairs)
        shift = 0 if m_next >= m_same else -1
        entries = {(d, n + shift) for d, n in pairs}
        if "stop_duration" in pit:
            sd = pd.to_numeric(pit["stop_duration"], errors="coerce")
            if sd.notna().any():
                stationary = {(d, n + shift) for (d, n), s in zip(pairs, sd) if pd.notna(s) and s > 0}
                lane = pd.to_numeric(pit.get("lane_duration"), errors="coerce")
                drive_through = (lane - sd)[sd > 0].median()
                slow_no_sd = {(d, n + shift) for (d, n), s, l in zip(pairs, sd, lane)
                              if pd.isna(s) and pd.notna(l) and l > drive_through + 1.0}
    if stationary is None:
        return None, None
    sets, _ = bd.align_stints(f["stints"], entries, total)
    changes = set()
    if sets is not None:
        new = sets[sets.set_number > 1]
        changes = set(zip(new.driver_number, new.lap_start - 1))
    return stationary | (slow_no_sd & changes), changes & entries


def counts(a, b):
    return {"stationary_rule": len(a), "tyre_set_rule": len(b), "both": len(a & b),
            "stationary_only": len(a - b), "tyre_set_only": len(b - a), "either": len(a | b)}


def main():
    report = parse_report()
    races = report[report.rule == "stationary"]
    data = pd.read_csv(DATA, usecols=["race_id", "year", "circuit", "session_key",
                                      "driver_number", "lap_number", "pit_this_lap"])

    per_race, problems = [], []
    for (year, circuit, sk), grp in data.groupby(["year", "circuit", "session_key"]):
        rep = races[(races.year == year) & (races.race == circuit)]
        if rep.empty:
            continue
        stat, tyre = rule_labels(bd.load_frames(int(sk)))
        kept = set(zip(grp.driver_number, grp.lap_number))
        labelled = set(zip(grp.driver_number[grp.pit_this_lap == 1], grp.lap_number[grp.pit_this_lap == 1]))
        rep = rep.iloc[0]
        # cross-checks against the build report and the dataset
        if (len(stat) != rep.stops or len(stat ^ tyre) != rep.disagreements
                or (stat & kept) != labelled):
            problems.append(f"{year} {circuit}")
        for scope, a, b in [("all_stops", stat, tyre), ("dataset_rows", stat & kept, tyre & kept)]:
            per_race.append({"year": year, "race": circuit, "scope": scope, **counts(a, b)})

    pr = pd.DataFrame(per_race)
    num = ["stationary_rule", "tyre_set_rule", "both", "stationary_only", "tyre_set_only", "either"]
    by_year = pr.groupby(["scope", "year"])[num].sum()
    by_year.insert(0, "races", pr.groupby(["scope", "year"]).size())
    total = pr.groupby("scope")[num].sum()
    total.insert(0, "races", pr.groupby("scope").size())
    total["year"] = "all"
    by_year = pd.concat([by_year.reset_index(), total.reset_index()], ignore_index=True)
    by_year["agreement_pct"] = (100 * by_year.both / by_year.either).round(1)
    by_year = by_year.sort_values(["scope", "year"], key=lambda s: s.astype(str), kind="stable")

    OUT.parent.mkdir(exist_ok=True)
    by_year.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    for scope, t in by_year.groupby("scope", sort=False):
        print(f"\n{scope}  (agreement = both / either)")
        print(t.drop(columns="scope").to_string(index=False))
    print(f"\nChecked {len(pr) // 2} stationary-rule races against build_report.txt "
          f"(stops, disagreements) and laps_dataset.csv labels: "
          f"{'all match' if not problems else 'MISMATCH in ' + ', '.join(problems)}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
