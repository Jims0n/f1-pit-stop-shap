"""
CS7052 - F1 pit-stop prediction: data checks.

1. Prints the feature list used by train_models.safety_car_ablation() and checks
   it is FEATURES minus only sc_during_lap / vsc_during_lap.
2. Parses data/build_report.txt into results/data_check.csv (one row per race).
3. Rebuilds the row-dropping step of build_dataset.py from the raw ./cache and
   counts dropped laps per driver per race by reason -> results/dropped_laps.csv.

Run from the project root:   python src/data_check.py
"""
import ast
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_dataset as bd  # noqa: E402

TRAIN_MODELS = ROOT / "src" / "train_models.py"

REPORT = ROOT / "data" / "build_report.txt"
DATA = ROOT / "data" / "laps_dataset.csv"
OUT = ROOT / "results"
REASONS = ["missing_date_start", "lap_1", "final_lap", "red_flag"]


# --------------------------------------------------------------------------- #
# 1. Safety-car ablation features
# --------------------------------------------------------------------------- #
def ablation_features(path=TRAIN_MODELS):
    """Read train_models.py statically (no lightgbm import needed): evaluate its
    literal feature constants, then the exact `features = ...` expression inside
    safety_car_ablation()."""
    tree = ast.parse(path.read_text())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("CATEGORICAL", "NUMERIC", "DURING_LAP_FLAGS"):
                ns[name] = ast.literal_eval(node.value)
            elif name == "FEATURES":
                ns[name] = eval(compile(ast.Expression(node.value), str(path), "eval"), {}, dict(ns))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "safety_car_ablation")
    expr = next(n.value for n in ast.walk(func) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "features")
    features = eval(compile(ast.Expression(expr), str(path), "eval"), dict(ns))
    removed = [f for f in ns["FEATURES"] if f not in features]
    ok = features == [f for f in ns["FEATURES"] if f not in ("sc_during_lap", "vsc_during_lap")]
    return features, removed, ok, ns["FEATURES"]


# --------------------------------------------------------------------------- #
# 2. Build report -> one row per race
# --------------------------------------------------------------------------- #
RACE_RE = re.compile(r"^\s+(\d{4}) (.+?): rows=(\d+) \(dropped (\d+)\), pit laps=(\d+)")
SKIP_RE = re.compile(r"^\s+SKIP (\d{4}) (.+?): (.+)$")


def _int(pattern, text):
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def parse_report(path=REPORT):
    rows = []
    for line in path.read_text().splitlines():
        if m := SKIP_RE.match(line):
            rows.append({"year": int(m[1]), "race": m[2], "skip_reason": m[3]})
            continue
        if not (m := RACE_RE.match(line)):
            continue
        rule_text = re.search(r"rule: ([^|]*)", line)
        rule_text = rule_text.group(1).strip() if rule_text else ""
        if rule_text.startswith("stationary in pit box"):
            rule = "stationary"
        elif rule_text.startswith("pit entry + new tyre set"):
            rule = "pit entry + tyre set"
        elif rule_text.startswith("pit entries only"):
            rule = "pit entries only"
        else:
            rule = rule_text or None
        rows.append({
            "year": int(m[1]), "race": m[2], "rows": int(m[3]), "rows_dropped": int(m[4]),
            "pit_laps": int(m[5]),
            "under_sc_vsc": _int(r"under SC/VSC=(\d+)", line),
            "rule": rule,
            "no_pit_records": "no pit records" in line,
            # these two only exist for the stationary rule; 0 otherwise
            "filled_stop_times": _int(r"(\d+) missing stop times filled", line) or 0,
            "disagreements": _int(r"disagrees on (\d+)", line) or 0,
            "stops": _int(r"stops=(\d+)", line),
            "pit_lane_passes_ignored": _int(r"pit-lane passes ignored=(\d+)", line),
            "skip_reason": None,
        })
    cols = ["year", "race", "rows", "rows_dropped", "pit_laps", "under_sc_vsc", "rule",
            "no_pit_records", "filled_stop_times", "disagreements", "stops",
            "pit_lane_passes_ignored", "skip_reason"]
    df = pd.DataFrame(rows, columns=cols)
    ints = ["rows", "rows_dropped", "pit_laps", "under_sc_vsc", "filled_stop_times",
            "disagreements", "stops", "pit_lane_passes_ignored"]
    df[ints] = df[ints].astype("Int64")
    return df


# --------------------------------------------------------------------------- #
# 3. Dropped laps per driver per race (mirrors build_dataset.build_session)
# --------------------------------------------------------------------------- #
def dropped_for_session(session_key):
    laps = bd.load_frames(session_key)["laps"].copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    laps["date_start"] = bd.to_dt(laps["date_start"])
    laps["lap_duration"] = pd.to_numeric(laps.get("lap_duration"), errors="coerce")
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    g = laps.groupby("driver_number")
    fallback = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(90), unit="s")
    laps["date_end"] = g["date_start"].shift(-1).fillna(fallback)
    laps["final_lap"] = laps["lap_number"] == g["lap_number"].transform("max")
    laps["missing_date_start"] = laps["date_start"].isna()

    # red flag state is only computed for laps that have a start time (as in the build)
    laps["red_flag"] = False
    has_date = ~laps["missing_date_start"]
    tl = bd.status_timeline(bd.load_frames(session_key)["race_control"])
    st = bd.flag_states(tl, laps.loc[has_date, "date_start"], laps.loc[has_date, "date_end"])
    laps.loc[has_date, "red_flag"] = st["red_at_lap_start"] | st["red_during_lap"]
    laps["lap_1"] = laps["lap_number"] == 1

    # One reason per lap, in the order the build removes them
    laps["reason"] = None
    for r in REASONS:
        laps.loc[laps["reason"].isna() & laps[r].astype(bool), "reason"] = r
    return laps


def dropped_laps(data_path=DATA):
    kept = pd.read_csv(data_path, usecols=["race_id", "session_key", "driver_number"])
    kept_counts = kept.groupby(["race_id", "driver_number"]).size()
    out = []
    for (race_id, sk), _ in kept.groupby(["race_id", "session_key"]):
        laps = dropped_for_session(int(sk))
        for d, grp in laps.groupby("driver_number"):
            row = {"race_id": race_id, "session_key": int(sk), "driver_number": int(d),
                   "raw_laps": len(grp)}
            for r in REASONS:
                row[r] = int((grp["reason"] == r).sum())
            row["total_dropped"] = int(grp["reason"].notna().sum())
            row["red_flag_laps"] = " ".join(map(str, grp.loc[grp.reason == "red_flag", "lap_number"]))
            row["kept_in_dataset"] = int(kept_counts.get((race_id, int(d)), 0))
            row["check_ok"] = row["raw_laps"] - row["total_dropped"] == row["kept_in_dataset"]
            out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
def main():
    OUT.mkdir(exist_ok=True)

    features, removed, ok, all_features = ablation_features()
    print("1. safety_car_ablation() features "
          f"({len(features)} of {len(all_features)}):\n   {features}")
    print(f"   removed: {removed} -> {'OK' if ok else 'MISMATCH'}\n")

    rc = parse_report()
    rc.to_csv(OUT / "data_check.csv", index=False)
    built = rc[rc.skip_reason.isna()]
    print(f"2. results/data_check.csv: {len(rc)} races ({len(built)} built, "
          f"{rc.skip_reason.notna().sum()} skipped), {built.rows.sum():,} rows, "
          f"{built.pit_laps.sum():,} pit laps")
    print("   rules:", built.rule.value_counts().to_dict())
    print(f"   filled stop times: {built.filled_stop_times.sum()} in "
          f"{(built.filled_stop_times > 0).sum()} races; disagreements: "
          f"{built.disagreements.sum()} in {(built.disagreements > 0).sum()} races; "
          f"pit-lane passes ignored: {built.pit_lane_passes_ignored.sum()}")
    for _, r in rc[rc.skip_reason.notna()].iterrows():
        print(f"   SKIP {r.year} {r.race}: {r.skip_reason}")
    print()

    dl = dropped_laps()
    dl.to_csv(OUT / "dropped_laps.csv", index=False)
    print(f"3. results/dropped_laps.csv: {len(dl)} driver-races, "
          f"{dl.total_dropped.sum():,} laps dropped")
    print("   by reason:", {r: int(dl[r].sum()) for r in REASONS})
    bad = dl[~dl.check_ok]
    print(f"   raw - dropped == dataset rows: "
          f"{'OK for all' if bad.empty else f'MISMATCH for {len(bad)} driver-races'}")
    red = dl.groupby("race_id")["red_flag"].sum()
    red = red[red > 0].sort_values(ascending=False)
    if not red.empty:
        print("   red-flag laps by race:", red.to_dict())


if __name__ == "__main__":
    main()
