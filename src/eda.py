"""
CS7052 - F1 pit-stop prediction: exploratory charts.

Reads data/laps_dataset.csv and saves to results/eda/:
    pit_rate_vs_tyre_age.png       pit rate by tyre age (3-lap bins), per dry compound, train only
    safety_car_effect.png          pit rate by safety-car state, train vs 2026
    era_comparison.png             2023-25 vs 2026: tyre age at stops, stops per driver, SC/VSC share
    pit_rate_vs_race_progress.png  pit rate by race progress (10% bins), train vs 2026
    eda_numbers.csv                the numbers behind every chart

Run from the project root:   python src/eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "laps_dataset.csv"
OUT = ROOT / "results" / "eda"
DPI = 160
DRY = ["SOFT", "MEDIUM", "HARD"]
COMPOUND_COLOURS = {"SOFT": "#DA291C", "MEDIUM": "#FFD12E", "HARD": "#9B9B9B"}
SPLITS = {"train": "2023-25 (train)", "test_2026": "2026 (test)"}
SPLIT_COLOURS = {"train": "#1f77b4", "test_2026": "#ff7f0e"}
MIN_LAPS = 100

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3})


def rate_table(df, by):
    g = df.groupby(by, observed=True)["pit_this_lap"]
    return pd.DataFrame({"laps": g.size(), "pit_laps": g.sum(), "pit_rate": g.mean()}).reset_index()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print(f"  saved results/eda/{name}")


# --------------------------------------------------------------------------- #
def tyre_age_chart(df, numbers):
    train = df[df.split == "train"]
    dry = train[train.compound.isin(DRY)]
    excluded = train[~train.compound.isin(DRY)]
    print(f"1. Pit rate vs tyre age (train). Excluded {len(excluded):,} laps that are not dry "
          f"compounds: {excluded.compound.fillna('missing').value_counts().to_dict()}")

    edges = np.arange(0, 48, 3)  # 0-2, 3-5, ..., 42-44
    dry = dry[(dry.tyre_age >= 0) & (dry.tyre_age < 45)].copy()
    dry["bin"] = pd.cut(dry.tyre_age, edges, right=False)
    t = rate_table(dry, ["compound", "bin"])
    t["bin_start"] = t["bin"].map(lambda b: int(b.left)).astype(int)
    t["bin_label"] = t["bin"].map(lambda b: f"{int(b.left)}-{int(b.right) - 1}").astype(str)
    t["shown"] = t.laps >= MIN_LAPS
    print(f"   bins with < {MIN_LAPS} laps skipped: {int((~t.shown).sum())}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for c in DRY:
        s = t[(t.compound == c) & t.shown]
        ax.plot(s.bin_start + 1, 100 * s.pit_rate, marker="o", lw=2.2, color=COMPOUND_COLOURS[c],
                label=c.title(), markeredgecolor="black", markeredgewidth=0.5)
    ax.set_xticks(edges[:-1] + 1, [f"{e}-{e + 2}" for e in edges[:-1]], rotation=45)
    ax.set_xlabel("Tyre age at start of lap (laps, 3-lap bins)")
    ax.set_ylabel("Pit rate (% of laps that end in a stop)")
    ax.set_title("Pit rate rises with tyre age; hards are pitted far less often\n"
                 f"2023-25 train laps, dry compounds only; bins with < {MIN_LAPS} laps hidden")
    ax.legend(title="Compound")
    save(fig, "pit_rate_vs_tyre_age.png")

    print(t.pivot(index="bin_label", columns="compound", values="pit_rate")
          .reindex(columns=DRY).reindex([f"{e}-{e + 2}" for e in edges[:-1]])
          .map(lambda v: f"{100 * v:.1f}%" if pd.notna(v) else "-").to_string())
    for _, r in t.iterrows():
        numbers.append({"chart": "pit_rate_vs_tyre_age", "split": "train", "group": r.compound,
                        "x": r.bin_label, "laps": r.laps, "pit_laps": r.pit_laps,
                        "value": r.pit_rate, "metric": "pit_rate",
                        "note": "shown" if r.shown else f"hidden (< {MIN_LAPS} laps)"})
    numbers.append({"chart": "pit_rate_vs_tyre_age", "split": "train", "group": "excluded",
                    "x": "UNKNOWN / wet / missing", "laps": len(excluded),
                    "pit_laps": int(excluded.pit_this_lap.sum()), "value": np.nan,
                    "metric": "excluded_laps", "note": "not a dry compound"})


# --------------------------------------------------------------------------- #
SC_STATES = {
    "No SC / VSC": lambda d: (d.sc_during_lap == 0) & (d.vsc_during_lap == 0),
    "SC at lap start": lambda d: d.sc_at_lap_start == 1,
    "VSC at lap start": lambda d: d.vsc_at_lap_start == 1,
    "SC during lap": lambda d: d.sc_during_lap == 1,
    "VSC during lap": lambda d: d.vsc_during_lap == 1,
}


def safety_car_chart(df, numbers):
    print("\n2. Pit rate by safety-car state (states overlap: 'during lap' includes 'at lap start')")
    rows = []
    for split in SPLITS:
        d = df[df.split == split]
        for state, mask in SC_STATES.items():
            s = d[mask(d)]
            rows.append({"split": split, "state": state, "laps": len(s),
                         "pit_laps": int(s.pit_this_lap.sum()), "pit_rate": s.pit_this_lap.mean()})
        rows.append({"split": split, "state": "All laps (base rate)", "laps": len(d),
                     "pit_laps": int(d.pit_this_lap.sum()), "pit_rate": d.pit_this_lap.mean()})
    t = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(SC_STATES))
    w = 0.38
    for i, split in enumerate(SPLITS):
        s = t[(t.split == split) & t.state.isin(SC_STATES)].set_index("state").loc[list(SC_STATES)]
        bars = ax.bar(x + (i - 0.5) * w, 100 * s.pit_rate, w, color=SPLIT_COLOURS[split],
                      label=SPLITS[split])
        for b, (rate, n) in zip(bars, zip(s.pit_rate, s.laps)):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{100 * rate:.1f}%\nn={n:,}",
                    ha="center", va="bottom", fontsize=7.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        base = t[(t.split == split) & (t.state == "All laps (base rate)")].pit_rate.iloc[0]
        ax.axhline(100 * base, ls="--", lw=1.3, color=SPLIT_COLOURS[split],
                   label=f"Base pit rate {SPLITS[split]}: {100 * base:.1f}%")
    ax.set_xticks(x, list(SC_STATES))
    ax.set_ylabel("Pit rate (% of laps that end in a stop)")
    ax.set_xlabel("Safety-car state on the lap")
    ax.set_title("Drivers pit far more often under a safety car or VSC")
    ax.set_ylim(0, 100 * t.pit_rate.max() * 1.22)
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "safety_car_effect.png")

    print(t.assign(pit_rate=lambda d: (100 * d.pit_rate).round(2).astype(str) + "%")
          .pivot(index="state", columns="split", values=["pit_rate", "laps"])
          .reindex(list(SC_STATES) + ["All laps (base rate)"]).to_string())
    for _, r in t.iterrows():
        numbers.append({"chart": "safety_car_effect", "split": r.split, "group": r.state, "x": "",
                        "laps": r.laps, "pit_laps": r.pit_laps, "value": r.pit_rate,
                        "metric": "pit_rate", "note": ""})


# --------------------------------------------------------------------------- #
def era_chart(df, numbers):
    print("\n3. Era comparison: 2023-25 vs 2026")
    stops = df[df.pit_this_lap == 1]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.5, 1.2, 0.8]})

    # a. tyre age at stops
    ax = axes[0]
    data, pos, cols, labels = [], [], [], []
    for i, c in enumerate(DRY):
        for j, split in enumerate(SPLITS):
            a = stops[(stops.compound == c) & (stops.split == split)].tyre_age.dropna()
            data.append(a)
            pos.append(i * 3 + j)
            cols.append(COMPOUND_COLOURS[c])
            q = a.quantile([0.25, 0.5, 0.75])
            numbers.append({"chart": "era_tyre_age_at_stop", "split": split, "group": c, "x": "",
                            "laps": len(a), "pit_laps": len(a), "value": q[0.5],
                            "metric": "median_tyre_age",
                            "note": f"IQR {q[0.25]:.0f}-{q[0.75]:.0f}, mean {a.mean():.1f}"})
            print(f"   a. {c:6s} {SPLITS[split]:16s} stops={len(a):4d} median tyre age={q[0.5]:.0f} "
                  f"(IQR {q[0.25]:.0f}-{q[0.75]:.0f})")
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True,
                    flierprops={"markersize": 2.5, "alpha": 0.4}, medianprops={"color": "black"})
    for patch, c, p in zip(bp["boxes"], cols, pos):
        patch.set_facecolor(c)
        patch.set_hatch("" if p % 3 == 0 else "//")
    ax.set_xticks([i * 3 + 0.5 for i in range(len(DRY))], [c.title() for c in DRY])
    ax.set_xlabel("Compound being removed (plain = 2023-25, hatched = 2026)")
    ax.set_ylabel("Tyre age at the pit stop (laps)")
    ax.set_title("a. Tyre age when drivers pit")

    # b. stops per driver per race
    ax = axes[1]
    per = df.groupby(["split", "race_id", "driver_number"]).pit_this_lap.sum().reset_index()
    per["stops"] = per.pit_this_lap.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    cats = ["0", "1", "2", "3+"]
    w = 0.38
    for i, split in enumerate(SPLITS):
        counts = per[per.split == split].stops.value_counts().reindex(cats, fill_value=0)
        share = counts / counts.sum()
        bars = ax.bar(np.arange(4) + (i - 0.5) * w, 100 * share, w, color=SPLIT_COLOURS[split],
                      label=f"{SPLITS[split]} (n={counts.sum():,} driver-races)")
        for b, n in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n}", ha="center",
                    va="bottom", fontsize=8)
        print(f"   b. {SPLITS[split]:16s} " + ", ".join(
            f"{k} stops: {n} ({100 * s:.1f}%)" for k, n, s in zip(cats, counts, share)))
        for k, n, s in zip(cats, counts, share):
            numbers.append({"chart": "era_stops_per_driver", "split": split, "group": "", "x": k,
                            "laps": np.nan, "pit_laps": n, "value": s,
                            "metric": "share_of_driver_races", "note": "pit_laps = driver-races"})
    ax.set_xticks(np.arange(4), cats)
    ax.set_xlabel("Stops in the race (lap 1 and final lap not counted)")
    ax.set_ylabel("% of drivers in a race (count on bar)")
    ax.set_title("b. Stops per driver per race")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(fontsize=8, loc="upper right")

    # c. share of stops under SC or VSC
    ax = axes[2]
    shares = []
    for split in SPLITS:
        s = stops[stops.split == split]
        under = int(((s.sc_during_lap == 1) | (s.vsc_during_lap == 1)).sum())
        shares.append(under / len(s))
        print(f"   c. {SPLITS[split]:16s} {under} of {len(s)} stops under SC/VSC "
              f"({100 * under / len(s):.1f}%)")
        numbers.append({"chart": "era_share_stops_under_sc_vsc", "split": split, "group": "",
                        "x": "", "laps": np.nan, "pit_laps": len(s), "value": under / len(s),
                        "metric": "share_of_stops", "note": f"{under} under SC/VSC (during lap)"})
    bars = ax.bar([SPLITS[s] for s in SPLITS], [100 * v for v in shares],
                  color=[SPLIT_COLOURS[s] for s in SPLITS], width=0.6)
    for b, v in zip(bars, shares):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{100 * v:.1f}%", ha="center",
                va="bottom")
    ax.set_ylabel("% of pit stops")
    ax.set_xlabel("Era")
    ax.set_title("c. Stops made under SC or VSC\n(at any point during the in-lap)")
    ax.set_ylim(0, 100 * max(shares) * 1.2)

    fig.suptitle("Pit-stop behaviour: 2023-25 vs 2026", fontsize=14, fontweight="bold")
    save(fig, "era_comparison.png")


# --------------------------------------------------------------------------- #
def progress_chart(df, numbers):
    print("\n4. Pit rate vs race progress (10% bins)")
    d = df.copy()
    d["bin"] = np.minimum((d.race_progress * 10).astype(int), 9)
    t = rate_table(d, ["split", "bin"])
    t["label"] = t["bin"].map(lambda b: f"{b * 10}-{b * 10 + 10}%")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for split in SPLITS:
        s = t[t.split == split]
        ax.plot(s.bin * 10 + 5, 100 * s.pit_rate, marker="o", lw=2.2, color=SPLIT_COLOURS[split],
                label=SPLITS[split])
    ax.set_xticks(np.arange(10) * 10 + 5, t.label.unique(), rotation=30)
    ax.set_xlabel("Race progress (lap number / race laps)")
    ax.set_ylabel("Pit rate (% of laps that end in a stop)")
    ax.set_title("When in the race drivers pit")
    ax.legend()
    save(fig, "pit_rate_vs_race_progress.png")

    print(t.assign(pit_rate=lambda d: (100 * d.pit_rate).round(2).astype(str) + "%")
          .pivot(index="label", columns="split", values=["pit_rate", "laps"]).to_string())
    for _, r in t.iterrows():
        numbers.append({"chart": "pit_rate_vs_race_progress", "split": r.split, "group": "",
                        "x": r.label, "laps": r.laps, "pit_laps": r.pit_laps, "value": r.pit_rate,
                        "metric": "pit_rate", "note": ""})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    print(f"{len(df):,} laps: " + ", ".join(f"{SPLITS[s]} {n:,}" for s, n in df.split.value_counts()
                                           .reindex(list(SPLITS)).items()) + "\n")
    numbers = []
    tyre_age_chart(df, numbers)
    safety_car_chart(df, numbers)
    era_chart(df, numbers)
    progress_chart(df, numbers)
    pd.DataFrame(numbers).to_csv(OUT / "eda_numbers.csv", index=False)
    print(f"\nSaved results/eda/eda_numbers.csv ({len(numbers)} rows)")


if __name__ == "__main__":
    main()
