# word_stress_annotation.py
# Annotates Gentle forced-alignment output with CMU lexical stress values,
# interpolating timestamps for words that could not be located in the audio.

import os
import sys
import json
import copy
import re
import pronouncing
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from featurize.arpabet_to_ipa import is_arpa_vowel
import argparse


# CMU lexical stress helpers

def gentle_to_base(phone: str) -> str:
    """Strip Gentle syllable-position suffix and return the uppercase ARPABET base."""
    return re.sub(r'_[SBIE]$', '', phone, flags=re.IGNORECASE).upper()


def cmu_base_and_stress(cmu_phone: str) -> tuple[str, int]:
    """Split a CMU phone token into its base symbol and numeric stress digit."""
    m = re.match(r'^([A-Z]+)([012])$', cmu_phone)
    if m:
        return m.group(1), int(m.group(2))
    return cmu_phone, 0


def get_stress_for_phones(word: str, gentle_phones: list[str]) -> list[int]:
    """Return a CMU stress value (0, 1, 2, or -1) for each Gentle phone of a word."""
    cmu_candidates = pronouncing.phones_for_word(word.lower())
    if not cmu_candidates:
        return [-1] * len(gentle_phones)

    gentle_bases = [gentle_to_base(p) for p in gentle_phones]

    def score(cmu_str):
        """Score a CMU pronunciation by how well it aligns with the Gentle phone sequence."""
        cmu_phones = cmu_str.split()
        cmu_bases = [cmu_base_and_stress(p)[0] for p in cmu_phones]
        matches = sum(g == c for g, c in zip(gentle_bases, cmu_bases))
        # Penalize pronunciations whose length differs from the Gentle sequence.
        length_penalty = abs(len(gentle_bases) - len(cmu_bases))
        return matches - length_penalty

    best_cmu_str = max(cmu_candidates, key=score)
    cmu_phones = best_cmu_str.split()

    stresses = []
    for i, gp in enumerate(gentle_phones):
        base = gentle_to_base(gp)
        if not is_arpa_vowel(base):
            # Stress is only defined on vowels; mark consonants as undefined.
            stresses.append(-1)
        elif i < len(cmu_phones):
            _, stress = cmu_base_and_stress(cmu_phones[i])
            stresses.append(stress)
        else:
            stresses.append(-1)
    return stresses


# Annotation pipeline

def interpolate_missing_times(gentle_words: list[dict]) -> None:
    """Interpolate start/end timestamps for words that Gentle could not locate in audio.

    Words flagged as 'not-found-in-audio' lack timing information. This function
    distributes time evenly across each contiguous run of such words using the
    nearest surrounding anchors. Entries are mutated in place.
    """
    n = len(gentle_words)

    i = 0
    while i < n:
        entry = gentle_words[i]
        if "start" in entry and "end" in entry:
            i += 1
            continue

        # Identify the full contiguous run of words missing timing.
        run_start_idx = i
        while i < n and ("start" not in gentle_words[i] or "end" not in gentle_words[i]):
            i += 1
        run_end_idx = i - 1

        # Walk backward to find the latest end time before this run.
        prev_end = None
        for j in range(run_start_idx - 1, -1, -1):
            if "end" in gentle_words[j]:
                prev_end = gentle_words[j]["end"]
                break

        # Walk forward to find the earliest start time after this run.
        next_start = None
        for j in range(run_end_idx + 1, n):
            if "start" in gentle_words[j]:
                next_start = gentle_words[j]["start"]
                break

        run_len = run_end_idx - run_start_idx + 1

        if prev_end is not None and next_start is not None:
            window_start = prev_end
            window_end = next_start
        elif prev_end is not None:
            # No following anchor: estimate 0.3 s per word.
            window_start = prev_end
            window_end = prev_end + run_len * 0.3
        elif next_start is not None:
            # No preceding anchor: estimate 0.3 s per word.
            window_end = next_start
            window_start = max(0.0, next_start - run_len * 0.3)
        else:
            # No anchors on either side; nothing to interpolate from.
            continue

        slot = (window_end - window_start) / run_len
        for k, idx in enumerate(range(run_start_idx, run_end_idx + 1)):
            word_start = window_start + k * slot
            word_end = window_start + (k + 1) * slot
            gentle_words[idx]["start"] = round(word_start, 4)
            gentle_words[idx]["end"] = round(word_end, 4)

            # Distribute time evenly across phones within the word when durations are absent.
            phones = gentle_words[idx].get("phones", [])
            if phones:
                total_duration = word_end - word_start
                phone_slot = total_duration / len(phones)
                for p, phone in enumerate(phones):
                    if "duration" not in phone:
                        phone["duration"] = round(phone_slot, 4)


def annotate_alignment(aligned: dict) -> dict:
    """Deep-copy aligned, fill missing timestamps, then tag each phone with its CMU stress value."""
    result = copy.deepcopy(aligned)
    gentle_words = result.get("words", [])

    n_missing = sum(
        1 for e in gentle_words
        if "word" in e and ("start" not in e or "end" not in e)
    )
    if n_missing:
        print(f"Interpolating timestamps for {n_missing} word(s) missing start/end…")
        interpolate_missing_times(gentle_words)

    print("Annotating CMU lexical stress…")
    n_success, n_fail = 0, 0

    for entry in gentle_words:
        if entry.get("case") != "success":
            # Words not successfully aligned have no reliable phone sequence to look up.
            for ph in entry.get("phones", []):
                ph["stress"] = -1
            continue

        word = entry.get("alignedWord", entry.get("word", ""))
        phones = [ph["phone"] for ph in entry.get("phones", [])]
        stresses = get_stress_for_phones(word, phones)

        for ph, stress in zip(entry["phones"], stresses):
            ph["stress"] = stress

        if any(s != -1 for s in stresses):
            n_success += 1
        else:
            n_fail += 1

    print(f"  {n_success} words annotated, {n_fail} with unknown stress.")
    return result


# Entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--story', default='pieman')
    args = parser.parse_args()
    story = args.story

    bids_dir = "/home/NEU480/datasets/narratives"

    align_path  = os.path.join(bids_dir, "stimuli", "gentle", story, "align.json")
    output_path = f"outputs/{story}/{story}_word_stress.json"
    os.makedirs(f"outputs/{story}", exist_ok=True)

    with open(align_path, "r") as f:
        aligned = json.load(f)

    annotated = annotate_alignment(aligned)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotated, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to: {output_path}")