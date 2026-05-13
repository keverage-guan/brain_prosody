# build_tr_features_csv.py
# For each story, reads outputs/{story}/{story}_tr_features.json and writes
# tr_features/{story}_features.csv.
#
# All output CSVs share the same column set: features that appear in ANY story
# are present in ALL stories (with 0 where absent).

import json
import os
import glob
import pandas as pd
from collections import defaultdict


# Discover all story JSON files

json_paths = sorted(glob.glob("outputs/*/*.json"))
story_names = []
for path in json_paths:
    parts = path.split(os.sep)
    story = parts[1]
    if path.endswith(f"{story}_tr_features.json"):
        story_names.append(story)

if not story_names:
    raise FileNotFoundError(
        "No files matching outputs/{story}/{story}_tr_features.json were found. "
        "Run this script from the project root."
    )

print(f"Found {len(story_names)} story/stories: {story_names}")


def extract_tr_features(tr: dict) -> dict:
    """Return a flat dict of ML features for one TR."""
    row = {}
    row["tr"] = tr["tr"]
    row["t_start"] = tr["t_start"]
    row["t_end"] = tr["t_end"]

    # Acoustics
    ac = tr.get("acoustics", {})
    row["f0_mean_hz"] = ac.get("f0_mean_hz")
    row["f0_var_hz2"] = ac.get("f0_var_hz2")
    row["f0_max_hz"] = ac.get("f0_max_hz")
    row["f0_min_hz"] = ac.get("f0_min_hz")
    row["f0_slope"] = ac.get("f0_slope")
    row["f0_slope_start_to_max"] = ac.get("f0_slope_start_to_max")
    row["f0_slope_max_to_end"] = ac.get("f0_slope_max_to_end")
    row["f0_slope_start_to_min"] = ac.get("f0_slope_start_to_min")
    row["f0_slope_min_to_end"] = ac.get("f0_slope_min_to_end")
    row["voiced_fraction"] = ac.get("voiced_fraction")
    row["amp_mean_rms"] = ac.get("amp_mean_rms")
    row["amp_var_rms"] = ac.get("amp_var_rms")
    row["amp_max_rms"] = ac.get("amp_max_rms")
    row["amp_min_rms"] = ac.get("amp_min_rms")
    row["amp_slope"] = ac.get("amp_slope")
    row["amp_slope_start_to_max"] = ac.get("amp_slope_start_to_max")
    row["amp_slope_max_to_end"] = ac.get("amp_slope_max_to_end")
    row["amp_slope_start_to_min"] = ac.get("amp_slope_start_to_min")
    row["amp_slope_min_to_end"] = ac.get("amp_slope_min_to_end")

    # Syllable and stress
    row["n_syllables"] = tr.get("n_syllables", 0)
    row["avg_syllable_duration_s"] = tr.get("avg_syllable_duration_s", 0)
    row["n_primary_stress_syllables"] = tr.get("n_primary_stress_syllables", 0)
    row["n_secondary_stress_syllables"] = tr.get("n_secondary_stress_syllables", 0)
    row["n_sentence_stressed_words"] = len(tr.get("sentence_stressed_words", []))

    # Phones
    row["n_phones"] = tr.get("n_phones", 0)

    pf = tr.get("phonetic_features", {})

    # Each phonetic sub-count becomes its own column, e.g. manner_stop, place_bilabial.
    for label, cnt in pf.get("manner_counts", {}).items():
        row[f"manner_{label}"] = cnt
    for label, cnt in pf.get("place_counts", {}).items():
        row[f"place_{label}"] = cnt
    for label, cnt in pf.get("vowel_height_counts", {}).items():
        row[f"vowel_height_{label}"] = cnt
    for label, cnt in pf.get("vowel_backness_counts", {}).items():
        row[f"vowel_backness_{label}"] = cnt

    row["n_voiced_consonants"] = pf.get("n_voiced_consonants", 0)
    row["n_voiceless_consonants"] = pf.get("n_voiceless_consonants", 0)

    # Tones: count occurrences of each tone label within this TR.
    for tone in tr.get("tones", []):
        label = tone.get("label", "unknown")
        col = f"tone_{label}"
        row[col] = row.get(col, 0) + 1

    row["speech_proportion"] = tr.get("speech_proportion", 0)

    return row


# First pass: collect all rows and discover every column across all stories.
# Two passes are needed because dynamic column names (manner, place, tone, etc.)
# are not known until all JSON files have been read.

story_rows: dict[str, list[dict]] = {}
all_columns: set[str] = set()

for story in story_names:
    path = os.path.join("outputs", story, f"{story}_tr_features.json")
    with open(path) as f:
        trs = json.load(f)

    rows = [extract_tr_features(tr) for tr in trs]
    story_rows[story] = rows
    for row in rows:
        all_columns.update(row.keys())


# Determine stable column order

# Fixed-order prefix columns
PREFIX_COLS = [
    "tr", "t_start", "t_end",
    "f0_mean_hz", "f0_var_hz2", "f0_max_hz", "f0_min_hz",
    "f0_slope", "f0_slope_start_to_max", "f0_slope_max_to_end",
    "f0_slope_start_to_min", "f0_slope_min_to_end",
    "voiced_fraction",
    "amp_mean_rms", "amp_var_rms", "amp_max_rms", "amp_min_rms",
    "amp_slope", "amp_slope_start_to_max", "amp_slope_max_to_end",
    "amp_slope_start_to_min", "amp_slope_min_to_end",
    "n_syllables", "avg_syllable_duration_s",
    "n_primary_stress_syllables", "n_secondary_stress_syllables",
    "n_sentence_stressed_words",
    "n_phones", "n_voiced_consonants", "n_voiceless_consonants",
    "speech_proportion",
]

# Dynamic columns are grouped by their kind prefix (manner_, place_, tone_, etc.)
# and sorted alphabetically within each group for deterministic output.
dynamic_cols = sorted(
    [c for c in all_columns if c not in PREFIX_COLS],
    key=lambda c: (c.split("_")[0], c)
)

final_columns = PREFIX_COLS + dynamic_cols


# Second pass: build DataFrames and write CSVs

os.makedirs("tr_features", exist_ok=True)

for story, rows in story_rows.items():
    df = pd.DataFrame(rows, columns=final_columns)

    # Count columns default to 0 when a story has no instances of a given feature.
    # Acoustic NaNs are left as NaN to distinguish missing data from zero.
    count_cols = [c for c in dynamic_cols]
    df[count_cols] = df[count_cols].fillna(0).astype(int)

    out_path = os.path.join("tr_features", f"{story}_features.csv")
    df.to_csv(out_path, index=False)
    print(f"  Wrote {out_path}  ({len(df)} TRs x {len(df.columns)} features)")

print("\nDone. All CSVs share the same column schema.")
print(f"Total features: {len(final_columns)}")
print(f"Dynamic features discovered: {dynamic_cols}")