#!/usr/bin/env python3
"""
build_dataset.py  -  CS7052 Machine Learning, Group 10
Explainable F1 pit-stop prediction: dataset builder (original work by Group 10).

Fetches every Grand Prix (not sprints) for the chosen seasons from the free
OpenF1 API (https://api.openf1.org/v1) and builds ONE ROW PER DRIVER PER LAP.

Target
    pit_this_lap = 1 if the driver entered the pit lane at the end of this lap.

Leakage rule
    Every feature describes the race state at the START of the lap, or the
    previous completed lap. Nothing from the current lap's timing is used,
    because an in-lap is slower and would give the answer away.
    Exception (deliberate, documented): sc_during_lap / vsc_during_lap say
    whether a safety car was active at any point during the lap. Teams react
    to a safety car within the lap, so this is realistic decision information,
    but mention it in the report. Models can be run with and without it.

Races skipped
    - races starting after RACE_CUTOFF (2026-12-01, UTC date), so the dataset
      stays frozen at 22 races for 2026 (last one: Lusail, 29 Nov 2026)
    - races where OpenF1's lap data is under 60% complete (e.g. Miami 2025)

Pit stops
    A lap counts as a stop if the car was stationary in the pit box (OpenF1's
    stop_duration). Drive-throughs and the field following the safety car
    through the pit lane (Montreal, Melbourne 2025) have no stationary time and
    are ignored. When OpenF1 leaves stop_duration empty for a single stop, it
    still counts if the lane time is >1 s slower than a drive-through AND a new
    tyre set was fitted. Races without stop_duration fall back to: pit-lane entry AND a
    new tyre set in /stints. Stops on lap 1 (usually damage repairs) are dropped
    along with all lap-1 rows.

OpenF1 stint quirks fixed (see align_stints)
    - stints are listed as starting on the in-lap, one lap early; left unfixed
      this leaks the answer (the pit lap would show the NEW tyres)
    - a pit-lane pass splits a stint on the same tyres; these are merged back
    - a stop with a stationary time but no new stint (e.g. Kuala Lumpur 2026)
      gets a new tyre set from the out-lap: compound UNKNOWN, tyre age 0,
      tyre_info_imputed = 1. The pit lap keeps the old tyres; UNKNOWN does not
      count towards n_dry_compounds_used.

Rows removed
    - lap 1 (standing start, no previous lap)
    - each driver's final lap (not a pit decision; retirements are ambiguous)
    - laps under a red flag (tyre changes there are free and not strategic)
    - laps with no start timestamp

Usage
    pip install -r requirements.txt
    python build_dataset.py --years 2025 --limit 1          # quick test: 1 race
    python build_dataset.py --years 2023 2024 2025 2026     # full build

    First full run takes roughly 20-30 minutes (OpenF1 rate limits).
    Raw responses are cached in ./cache, so re-runs take seconds.

Outputs
    data/laps_dataset.csv   the dataset
    data/build_report.txt   per-race checks (pit counts, safety-car stops)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"
CACHE = Path("cache")
OUT = Path("data")
MIN_INTERVAL = 2.1   # seconds between live API calls, safely under free-tier limits
MIN_COVERAGE = 0.6   # skip a race if under 60% of its expected driver-laps exist
RACE_CUTOFF = "2026-12-01"   # freeze the dataset: races starting after this date (UTC) are skipped
DRY = {"SOFT", "MEDIUM", "HARD"}
WET = {"INTERMEDIATE", "WET"}
_last_call = 0.0


# --------------------------------------------------------------------------- #
# API access (cached, rate limited, retried)
# --------------------------------------------------------------------------- #
def fetch(endpoint, **params):
    key = endpoint + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())

    global _last_call
    data = None
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=90)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            data = r.json()
            break
        if r.status_code == 404:          # OpenF1 uses 404 for "no results"
            data = []
            break
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
    if data is None:
        raise RuntimeError(f"OpenF1 request kept failing: /{endpoint} {params}")
    if isinstance(data, dict):            # error body such as {"detail": ...}
        data = []
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def to_dt(s):
    return pd.to_datetime(s, utc=True, format="ISO8601", errors="coerce")


def race_sessions(year):
    df = pd.DataFrame(fetch("sessions", year=year, session_name="Race"))
    if df.empty:
        return df
    df["date_start"] = to_dt(df["date_start"])
    finished = df["date_start"] < pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=6)
    frozen = df["date_start"].dt.date <= pd.Timestamp(RACE_CUTOFF).date()
    return df[finished & frozen].sort_values("date_start").reset_index(drop=True)


ENDPOINTS = ["laps", "stints", "pit", "race_control", "intervals", "position", "weather", "drivers"]


def load_frames(session_key):
    return {e: pd.DataFrame(fetch(e, session_key=session_key)) for e in ENDPOINTS}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def status_timeline(rc):
    """Turn race-control messages into a timeline of safety car / VSC / red flag state."""
    if rc.empty or "date" not in rc:
        return pd.DataFrame(columns=["date", "sc", "vsc", "red"])
    rc = rc.copy()
    rc["date"] = to_dt(rc["date"])
    rc = rc.dropna(subset=["date"]).sort_values("date")
    sc = vsc = red = False
    rows = []
    for _, m in rc.iterrows():
        msg = str(m.get("message") or "").upper()
        flag = str(m.get("flag") or "").upper()
        scope = str(m.get("scope") or "").upper()
        if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
            vsc = True
        elif "VIRTUAL SAFETY CAR ENDING" in msg or "VSC ENDING" in msg:
            vsc = False
        elif "SAFETY CAR DEPLOYED" in msg:
            sc = True
        if flag == "RED":
            red = True
        if "TRACK CLEAR" in msg or (flag == "GREEN" and scope == "TRACK") or flag == "CHEQUERED":
            sc = vsc = red = False
        rows.append((m["date"], sc, vsc, red))
    return pd.DataFrame(rows, columns=["date", "sc", "vsc", "red"])


def flag_states(tl, starts, ends):
    """For each lap: was SC/VSC/red active at lap start, and at any point during the lap?"""
    n = len(starts)
    out = {f"{c}_{w}": np.zeros(n, dtype=bool)
           for c in ("sc", "vsc", "red") for w in ("at_lap_start", "during_lap")}
    if tl.empty:
        return out
    dates = tl["date"].values
    arrays = {c: tl[c].values.astype(bool) for c in ("sc", "vsc", "red")}
    for i, (a, b) in enumerate(zip(starts.values, ends.values)):
        i0 = np.searchsorted(dates, a, side="right")
        i1 = np.searchsorted(dates, b, side="right")
        for c, arr in arrays.items():
            at_start = bool(arr[i0 - 1]) if i0 > 0 else False
            out[f"{c}_at_lap_start"][i] = at_start
            out[f"{c}_during_lap"][i] = at_start or bool(arr[i0:i1].any())
    return out


def asof_join(left, right, cols, by="driver_number"):
    """Attach the latest value of `cols` recorded at or before each lap's start."""
    if right.empty or "date" not in right or any(c not in right for c in cols):
        for c in cols:
            left[c] = np.nan
        return left
    r = right.copy()
    r["date"] = to_dt(r["date"])
    r = r.dropna(subset=["date"]).sort_values("date")
    keep = ([by] if by else []) + ["date"] + cols
    r = r[keep].rename(columns={"date": "_asof_date"})
    l = left.sort_values("date_start")
    kw = dict(left_on="date_start", right_on="_asof_date", direction="backward")
    if by:
        r[by] = r[by].astype(int)
        kw["by"] = by
    return pd.merge_asof(l, r, **kw).drop(columns="_asof_date")


def align_stints(st, entries, total):
    """Return one row per tyre set actually used, fixing two OpenF1 quirks:
    1. A new stint is listed as starting on the IN-lap, one lap early (checked
       per race against the pit-lane entries, so it adapts if OpenF1 changes).
    2. Driving through the pit lane without stopping (behind the safety car, or
       a drive-through penalty) starts a new 'stint' on the same tyres. Those are
       merged back: same compound and the tyre age simply carries on."""
    need = {"driver_number", "stint_number", "lap_start", "compound", "tyre_age_at_start"}
    if st.empty or not need <= set(st):
        return None, "no stint data"
    st = st.dropna(subset=["driver_number", "stint_number", "lap_start"]).copy()
    st["driver_number"] = st["driver_number"].astype(int)
    st["lap_start"] = st["lap_start"].astype(int)
    st["compound"] = st["compound"].astype(str).str.upper()
    st["tyre_age_at_start"] = pd.to_numeric(st["tyre_age_at_start"], errors="coerce").fillna(0)
    st = st.sort_values(["driver_number", "stint_number"]).reset_index(drop=True)
    later = st.groupby("driver_number").cumcount() > 0

    if entries:
        ds, ss = st.loc[later, "driver_number"], st.loc[later, "lap_start"]
        on_in_lap = sum((d, s) in entries for d, s in zip(ds, ss))
        on_out_lap = sum((d, s - 1) in entries for d, s in zip(ds, ss))
        off = 1 if on_in_lap > on_out_lap else 0
    else:
        off = 1   # OpenF1's behaviour in 2025
    st.loc[later, "lap_start"] += off
    st["lap_end"] = (st.groupby("driver_number")["lap_start"].shift(-1) - 1).fillna(total).astype(int)
    st["n_laps"] = st["lap_end"] - st["lap_start"] + 1

    g = st.groupby("driver_number")
    expected_age = g["tyre_age_at_start"].shift(1) + g["n_laps"].shift(1)
    same_tyres = (later & (st["compound"] == g["compound"].shift(1)) &
                  ((st["tyre_age_at_start"] - expected_age).abs() <= 1))
    st["set_number"] = (~same_tyres).groupby(st["driver_number"]).cumsum()
    sets = (st.groupby(["driver_number", "set_number"])
              .agg(lap_start=("lap_start", "min"), lap_end=("lap_end", "max"),
                   compound=("compound", "first"), tyre_age_at_start=("tyre_age_at_start", "first"))
              .reset_index())
    note = (f"stints listed {'on the in-lap, shifted +1' if off else 'on the out-lap'}, "
            f"{int(same_tyres.sum())} same-tyre splits merged")
    return sets, note


def impute_missing_sets(sets, stops):
    """Start a new tyre set on the out-lap after each (driver, pit lap) in `stops`
    that /stints has no new stint for. What was fitted is unknown, so the set gets
    compound UNKNOWN and age 0. The pit lap itself keeps the old set."""
    rows = sets.assign(imputed=False).to_dict("records")
    n = 0
    for d, lap in sorted(stops):
        start = lap + 1
        for r in rows:
            if r["driver_number"] == d and r["lap_start"] < start <= r["lap_end"]:
                rows.append({**r, "lap_start": start, "compound": "UNKNOWN",
                             "tyre_age_at_start": 0, "imputed": True})
                r["lap_end"] = start - 1
                n += 1
                break
    out = pd.DataFrame(rows).sort_values(["driver_number", "lap_start"]).reset_index(drop=True)
    out["set_number"] = out.groupby("driver_number").cumcount() + 1
    return out, n


def to_num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------- #
# Build one race
# --------------------------------------------------------------------------- #
def build_session(sess, f, log):
    label = f"{sess['year']} {sess.get('circuit_short_name', sess['session_key'])}"
    laps = f["laps"].copy()
    if laps.empty or "lap_number" not in laps:
        log.append(f"  SKIP {label}: no lap data")
        return None

    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    laps["date_start"] = to_dt(laps["date_start"])
    laps["lap_duration"] = pd.to_numeric(laps.get("lap_duration"), errors="coerce")
    laps["is_pit_out_lap"] = laps.get("is_pit_out_lap", False)
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    g = laps.groupby("driver_number")
    laps["date_end"] = g["date_start"].shift(-1)
    fallback = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(90), unit="s")
    laps["date_end"] = laps["date_end"].fillna(fallback)
    laps["is_last_lap_for_driver"] = laps["lap_number"] == g["lap_number"].transform("max")

    total = int(laps["lap_number"].max())

    # ---- data-quality gate: skip races where OpenF1's lap data is incomplete ----
    coverage = len(laps) / (laps["driver_number"].nunique() * total)
    if coverage < MIN_COVERAGE:
        log.append(f"  SKIP {label}: lap data only {coverage:.0%} complete "
                   f"({len(laps)} rows for {laps['driver_number'].nunique()} drivers x {total} laps)")
        return None

    laps["total_laps"] = total
    laps["laps_remaining"] = total - laps["lap_number"]
    laps["race_progress"] = laps["lap_number"] / total

    # ---- pit-lane entries from /pit (lap convention checked against out-laps) ----
    pit = f["pit"]
    entries, pit_note, stationary, slow_no_sd = set(), "no pit records", None, set()
    if not pit.empty and "lap_number" in pit:
        pit = pit.dropna(subset=["lap_number", "driver_number"])
        pairs = list(zip(pit["driver_number"].astype(int), pit["lap_number"].astype(int)))
        out_laps = set(zip(laps.loc[laps.is_pit_out_lap, "driver_number"],
                           laps.loc[laps.is_pit_out_lap, "lap_number"]))
        m_next = sum((d, n + 1) in out_laps for d, n in pairs)
        m_same = sum((d, n) in out_laps for d, n in pairs)
        shift = 0 if m_next >= m_same else -1
        entries = {(d, n + shift) for d, n in pairs}
        pit_note = f"pit-lane entries={len(entries)} (out-lap check next={m_next} same={m_same})"
        # stop_duration = seconds stationary in the pit box; empty for drive-throughs
        # and for the field following the safety car through the pit lane
        if "stop_duration" in pit:
            sd = pd.to_numeric(pit["stop_duration"], errors="coerce")
            if sd.notna().any():
                stationary = {(d, n + shift) for (d, n), s in zip(pairs, sd) if pd.notna(s) and s > 0}
                # OpenF1 sometimes leaves stop_duration empty for a real stop. Keep those
                # entries as candidates if the lane time is clearly slower than driving
                # straight through (lane minus stop time of the recorded stops).
                lane = pd.to_numeric(pit.get("lane_duration"), errors="coerce")
                drive_through = (lane - sd)[sd > 0].median()
                slow_no_sd = {(d, n + shift) for (d, n), s, l in zip(pairs, sd, lane)
                              if pd.isna(s) and pd.notna(l) and l > drive_through + 1.0}

    # ---- tyre sets from /stints (fixed for OpenF1's quirks) -----------------
    if not entries:   # no /pit data (early 2023): the lap before each out-lap is a pit entry
        entries = {(d, n - 1) for d, n in zip(laps.loc[laps.is_pit_out_lap, "driver_number"],
                                               laps.loc[laps.is_pit_out_lap, "lap_number"]) if n > 1}
        pit_note = f"no pit records; {len(entries)} pit entries taken from out-laps"
    sets, stint_note = align_stints(f["stints"], entries, total)
    changes = set()
    if sets is not None:
        new = sets[sets.set_number > 1]
        changes = set(zip(new.driver_number, new.lap_start - 1))

    # ---- target: a real stop -------------------------------------------------
    # Main rule: the car was stationary in the pit box (stop_duration recorded).
    # Fallback (races without stop_duration): pit-lane entry AND a new tyre set.
    # Gap fill: no stop_duration, but a slow lane time AND a new tyre set.
    if stationary is not None:
        filled = slow_no_sd & changes
        target = stationary | filled
        disagree = len(target ^ (changes & entries)) if changes else 0
        rule = (f"stationary in pit box, {len(filled)} missing stop times filled, "
                f"tyre-change check disagrees on {disagree}")
    elif changes:
        target, rule = (changes & entries if entries else changes), "pit entry + new tyre set"
    else:
        target, rule = entries, "pit entries only"
    laps["pit_this_lap"] = [int(k in target) for k in zip(laps.driver_number, laps.lap_number)]
    pit_note += (f" | {stint_note} | rule: {rule} | stops={len(target)}, "
                 f"pit-lane passes ignored={len(entries - target)}")

    # ---- tyre sets for stationary stops missing from /stints ----------------
    if sets is not None and stationary is not None:
        sets, n_imputed = impute_missing_sets(sets, stationary - changes)
        pit_note += f" | imputed {n_imputed} tyre sets for stops missing from stint data"

    # ---- tyre features (state at the start of the lap) ---------------------
    for c in ["stint_number", "compound", "tyre_age", "laps_in_stint",
              "n_dry_compounds_used", "wet_tyres_used"]:
        laps[c] = np.nan
    laps["tyre_info_imputed"] = 0
    if sets is not None:
        m = (laps[["driver_number", "lap_number"]].reset_index()
             .merge(sets, on="driver_number"))
        m = m[(m.lap_number >= m.lap_start) & (m.lap_number <= m.lap_end)]
        m = m.sort_values("set_number").drop_duplicates("index", keep="last").set_index("index")
        laps["stint_number"] = m["set_number"]
        laps["compound"] = m["compound"]
        laps["laps_in_stint"] = laps["lap_number"] - m["lap_start"]
        laps["tyre_age"] = m["tyre_age_at_start"] + laps["laps_in_stint"]
        if "imputed" in m:
            laps["tyre_info_imputed"] = m["imputed"].reindex(laps.index).fillna(False).astype(int)

        dry_used, wet_used = {}, {}
        for d, grp in sets.sort_values("set_number").groupby("driver_number"):
            dry, wet = set(), False
            for _, r in grp.iterrows():
                if r.compound in DRY:
                    dry.add(r.compound)
                wet = wet or r.compound in WET
                dry_used[(d, r.set_number)] = len(dry)
                wet_used[(d, r.set_number)] = wet
        keys = list(zip(laps.driver_number, laps.stint_number))
        laps["n_dry_compounds_used"] = [dry_used.get(k, np.nan) for k in keys]
        laps["wet_tyres_used"] = [wet_used.get(k, np.nan) for k in keys]
    # still owes a second dry compound (the mandatory two-compound rule)
    laps["needs_second_compound"] = ((laps["n_dry_compounds_used"] == 1) &
                                     (laps["wet_tyres_used"] != True)).astype(int)

    # ---- drop rows we can't feature leak-free before time-based joins -------
    laps = laps.dropna(subset=["date_start"]).copy()

    # ---- safety car / VSC / red flag ---------------------------------------
    tl = status_timeline(f["race_control"])
    states = flag_states(tl, laps["date_start"], laps["date_end"])
    for k, v in states.items():
        laps[k] = v.astype(int)

    # ---- position, gaps, weather (latest value before the lap starts) -------
    laps = asof_join(laps, f["position"], ["position"])
    iv = f["intervals"].copy()
    if not iv.empty and "interval" in iv:
        iv["lapped"] = iv["gap_to_leader"].astype(str).str.contains("LAP").astype(int)
        iv["gap_to_leader"] = iv["gap_to_leader"].map(to_num)
        iv["gap_ahead"] = iv["interval"].map(to_num)
    laps = asof_join(laps, iv, ["gap_to_leader", "gap_ahead", "lapped"])
    w = f["weather"].copy()
    if not w.empty and "rainfall" in w:
        w["rainfall"] = pd.to_numeric(w["rainfall"], errors="coerce")
    laps = asof_join(laps, w, ["track_temperature", "air_temperature", "rainfall"], by=None)

    # gap to the car behind = that car's gap_ahead on the same lap (approximation)
    tmp = laps.dropna(subset=["position"]).drop_duplicates(["lap_number", "position"])
    behind = dict(zip(zip(tmp.lap_number, tmp.position.astype(int)), tmp.gap_ahead))
    laps["gap_behind"] = [behind.get((l, int(p) + 1), np.nan) if pd.notna(p) else np.nan
                          for l, p in zip(laps.lap_number, laps.position)]

    # ---- pace from previous laps only ---------------------------------------
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    laps["prev_lap_time"] = laps.groupby("driver_number")["lap_duration"].shift(1)
    clean = ~laps.is_pit_out_lap & (laps.sc_during_lap == 0) & (laps.vsc_during_lap == 0)
    laps["_clean_time"] = laps["lap_duration"].where(clean)
    laps["stint_best_before"] = (laps.groupby(["driver_number", "stint_number"])["_clean_time"]
                                 .transform(lambda s: s.cummin().ffill().shift(1)))
    laps["prev_lap_delta"] = laps["prev_lap_time"] - laps["stint_best_before"]

    # ---- clean-up ------------------------------------------------------------
    n_before = len(laps)
    drop = ((laps.lap_number == 1) | laps.is_last_lap_for_driver |
            (laps.red_at_lap_start == 1) | (laps.red_during_lap == 1))
    laps = laps[~drop].copy()

    year = int(sess["year"])
    circuit = str(sess.get("circuit_short_name", "unknown"))
    laps = laps.drop(columns=["session_key", "meeting_key"], errors="ignore")  # OpenF1 already sends these
    laps.insert(0, "race_id", f"{year}_{circuit.replace(' ', '_')}")
    laps.insert(1, "year", year)
    laps.insert(2, "circuit", circuit)
    laps.insert(3, "session_key", int(sess["session_key"]))
    laps["is_leader"] = (laps["position"] == 1).astype(int)

    # ---- team per driver for this session (from /drivers) --------------------
    drv = f.get("drivers", pd.DataFrame())
    if not drv.empty and {"driver_number", "team_name"} <= set(drv):
        drv = drv.dropna(subset=["driver_number"]).assign(driver_number=lambda d: d.driver_number.astype(int))
        teams = drv.drop_duplicates("driver_number", keep="last").set_index("driver_number")["team_name"]
        laps["team_name"] = laps["driver_number"].map(teams)
    else:
        laps["team_name"] = np.nan

    cols = ["race_id", "year", "circuit", "session_key", "driver_number", "team_name", "lap_number",
            # tyres
            "compound", "tyre_age", "stint_number", "laps_in_stint",
            "n_dry_compounds_used", "needs_second_compound", "is_pit_out_lap",
            "tyre_info_imputed",
            # race situation
            "total_laps", "laps_remaining", "race_progress", "position", "is_leader",
            "gap_to_leader", "gap_ahead", "gap_behind", "lapped",
            "sc_at_lap_start", "vsc_at_lap_start", "sc_during_lap", "vsc_during_lap",
            # pace
            "prev_lap_time", "prev_lap_delta",
            # weather
            "track_temperature", "air_temperature", "rainfall",
            # target
            "pit_this_lap"]
    laps = laps[cols]
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].astype(int)

    pits = int(laps.pit_this_lap.sum())
    sc_pits = int(laps.loc[(laps.sc_during_lap == 1) | (laps.vsc_during_lap == 1), "pit_this_lap"].sum())
    log.append(f"  {label}: rows={len(laps)} (dropped {n_before - len(laps)}), "
               f"pit laps={pits}, under SC/VSC={sc_pits}, missing compound="
               f"{int(laps.compound.isna().sum())} | {pit_note}")
    return laps


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Build the Group 10 pit-stop dataset from OpenF1")
    ap.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    ap.add_argument("--limit", type=int, default=0, help="max races per year (0 = all)")
    args = ap.parse_args()

    log, parts = [], []
    for year in args.years:
        sessions = race_sessions(year)
        if args.limit:
            sessions = sessions.head(args.limit)
        log.append(f"{year}: {len(sessions)} completed races")
        for _, s in sessions.iterrows():
            print(f"[{year}] {s.get('circuit_short_name')} ...", flush=True)
            df = build_session(s, load_frames(int(s["session_key"])), log)
            if df is not None:
                parts.append(df)

    if not parts:
        print("No data built - check your internet connection and the years chosen.")
        return
    data = pd.concat(parts, ignore_index=True)
    data["split"] = np.where(data["year"] <= 2025, "train", "test_2026")

    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "laps_dataset.csv", index=False)

    summary = data.groupby("split").agg(races=("race_id", "nunique"), rows=("pit_this_lap", "size"),
                                        pit_laps=("pit_this_lap", "sum"),
                                        pit_rate=("pit_this_lap", "mean"))
    report = "\n".join(log) + "\n\nSUMMARY\n" + summary.to_string() + "\n"
    (OUT / "build_report.txt").write_text(report)
    print(report)
    print(f"Saved {len(data):,} rows to {OUT / 'laps_dataset.csv'}")


if __name__ == "__main__":
    main()
