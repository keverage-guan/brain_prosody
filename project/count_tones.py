"""
count_tones.py: Analysis of tone distribution across story TRs.
"""

import numpy as np
import pandas as pd
from collections import Counter
from constants import STORIES, CV_STORIES, FEATURES, FEATURE_DIR, TRIM_CONFIG

tone_features = FEATURES['intonation']


def load_tone_data():
    """Load and return tone counts and presence dicts across all CV stories."""
    all_tone_counts = []
    tone_presence = {tone: [] for tone in tone_features}

    for story in CV_STORIES:
        df = pd.read_csv(f"{FEATURE_DIR}/{story}_features.csv")
        cfg = TRIM_CONFIG[story]
        s, e = cfg["start"], cfg["end"]

        # Only select columns that exist in the features dictionary.
        tone_data = df[[t for t in tone_features if t in df.columns]]
        # Apply trimming to remove non-narrative buffers at the start and end.
        tone_data = tone_data.iloc[s: len(tone_data) - e if e > 0 else None]

        n_tones_per_tr = (tone_data > 0).sum(axis=1)
        all_tone_counts.extend(n_tones_per_tr.values)

        for tone in tone_features:
            if tone in tone_data.columns:
                tone_presence[tone].extend((tone_data[tone] > 0).values)

    return all_tone_counts, tone_presence


def tone_presence_df(tone_presence, total_trs):
    """Return a DataFrame of per-tone TR counts, excluding tones with 0 presence."""
    df = (
        pd.DataFrame({
            tone: vals
            for tone, vals in tone_presence.items()
            if sum(vals) > 0
        })
        .sum()
        .rename("TRs Present")
        .to_frame()
        .assign(Percentage=lambda df: (100 * df["TRs Present"] / total_trs).round(1))
        .sort_values("TRs Present", ascending=False)
    )
    return df


def exclusive_tone_counts(tone_presence):
    """Calculate counts for TRs where only a single specific tone is present."""
    tones = list(tone_presence.keys())
    n_trs = len(next(iter(tone_presence.values())))

    # Convert the presence dictionary into a matrix for efficient Boolean indexing.
    presence_matrix = np.array([tone_presence[t] for t in tones], dtype=bool).T

    # Identify rows where only one tone is active.
    row_sums = presence_matrix.sum(axis=1)
    exclusive_counts = {
        tone: int(((presence_matrix[:, i]) & (row_sums == 1)).sum())
        for i, tone in enumerate(tones)
    }

    df = (
        pd.Series({t: c for t, c in exclusive_counts.items() if c > 0}, name="Exclusive TRs")
        .to_frame()
        .assign(Percentage=lambda df: (100 * df["Exclusive TRs"] / n_trs).round(1))
        .sort_values("Exclusive TRs", ascending=False)
    )
    return df


if __name__ == "__main__":
    all_tone_counts, tone_presence = load_tone_data()
    total_trs = len(all_tone_counts)

    print("TONE COUNT DISTRIBUTION")
    tone_count_dist = Counter(all_tone_counts)
    total_trs = len(all_tone_counts)

    for n in sorted(tone_count_dist.keys()):
        count = tone_count_dist[n]
        pct = 100 * count / total_trs
        print(f"  {n} tone(s):  {count:5d} TRs  ({pct:5.1f}%)")
        print(f"  {'Total':12} {total_trs:5d} TRs")

        print("\nPER-TONE PRESENCE COUNTS")
        print(f"{'Tone':<20} {'Present':>10} {'% of TRs':>10}")
        for tone in tone_features:
            n_present = sum(tone_presence[tone])
            pct = 100 * n_present / len(tone_presence[tone])
            print(f"{tone:<20} {n_present:>10} {pct:>9.1f}%")

        print("\nSUMMARY STATS")
        print(f"  Total TRs (across CV stories):        {total_trs}")
        print(f"  TRs with NO tone:                     {tone_count_dist[0]} ({100*tone_count_dist[0]/total_trs:.1f}%)")
        print(f"  TRs with exactly 1 tone:              {tone_count_dist[1]} ({100*tone_count_dist[1]/total_trs:.1f}%)")
        print(f"  TRs with >1 tone:                     {sum([v for k,v in tone_count_dist.items() if k>1])} ({100*sum([v for k,v in tone_count_dist.items() if k>1])/total_trs:.1f}%)")
        print(f"  Avg tones per TR:                     {np.mean(all_tone_counts):.2f}")