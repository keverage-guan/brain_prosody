# Filename: make_textgrid.py
# Description: Builds Praat TextGrid files from Gentle alignment data with word and phone tiers.

import os
import json
import argparse
import librosa


def build_intervals(raw_intervals, duration):
    """Normalize and fill gaps in interval sequences to cover full duration."""
    raw_intervals.sort(key=lambda x: x[0])

    SNAP_THRESH = 1e-4
    filled = []
    cursor = 0.0

    for start, end, label in raw_intervals:
        if abs(start - cursor) < SNAP_THRESH:
            start = cursor
        elif start < cursor:
            start = cursor

        # Ensure interval end is never degenerate or inverted
        end = max(end, start + 1e-6)

        if start > cursor + SNAP_THRESH:
            filled.append((round(cursor, 6), round(start, 6), ''))

        filled.append((round(start, 6), round(end, 6), label))
        cursor = round(end, 6)

    if cursor < duration - SNAP_THRESH:
        filled.append((round(cursor, 6), round(duration, 6), ''))
    elif filled:
        s, e, lbl = filled[-1]
        filled[-1] = (s, round(duration, 6), lbl)

    return filled


def validate_intervals(intervals, tier_name):
    """Validate that intervals are strictly increasing and gap-free."""
    for i, (s, e, lbl) in enumerate(intervals):
        if e <= s:
            raise ValueError(
                f"Tier '{tier_name}' interval {i}: xmin={s} >= xmax={e} — "
                f"label='{lbl}'"
            )
        if i > 0 and abs(s - intervals[i - 1][1]) > 1e-4:
            raise ValueError(
                f"Tier '{tier_name}' gap between interval {i - 1} and {i}: "
                f"{intervals[i - 1][1]} -> {s}"
            )


def make_textgrid(words, duration):
    """Build a two-tier Praat TextGrid (words + phones) from Gentle alignment data."""

    word_raw = []
    phone_raw = []

    for w in words:
        start = w.get('start')
        end = w.get('end')
        label = w.get('word', '')
        phones = w.get('phones', [])

        # Recover timing from phone-level alignment when word timing is missing
        if (start is None or end is None) and phones:
            offsets = [p.get('offset') for p in phones]
            durs = [p.get('duration') for p in phones]
            if all(x is not None for x in offsets + durs):
                start = offsets[0]
                end = offsets[-1] + durs[-1]
            else:
                continue

        if start is None or end is None:
            continue

        word_raw.append((start, end, label))

        cursor = start
        phones_valid = [p for p in phones if p.get('duration') is not None]

        for i, p in enumerate(phones_valid):
            p_dur = p.get('duration')
            p_label = p.get('phone', '')
            p_start = round(cursor, 6)

            if i == len(phones_valid) - 1:
                p_end = end
            else:
                p_end = round(cursor + p_dur, 6)
                p_end = min(p_end, end)

            # Skip invalid phone segments that would break Praat constraints
            if p_end <= p_start:
                cursor += p_dur
                continue

            phone_raw.append((p_start, p_end, p_label))
            cursor += p_dur

    words_filled = build_intervals(word_raw, duration)
    phones_filled = build_intervals(phone_raw, duration)
    validate_intervals(words_filled, 'words')
    validate_intervals(phones_filled, 'phones')

    def tier_lines(tier_num, tier_name, intervals):
        """Serialize a single IntervalTier into Praat TextGrid format."""
        lines = []
        lines.append(f'    item [{tier_num}]:')
        lines.append('        class = "IntervalTier"')
        lines.append(f'        name = "{tier_name}"')
        lines.append('        xmin = 0')
        lines.append(f'        xmax = {duration}')
        lines.append(f'        intervals: size = {len(intervals)}')
        for idx, (s, e, lbl) in enumerate(intervals, 1):
            lines.append(f'        intervals [{idx}]:')
            lines.append(f'            xmin = {s}')
            lines.append(f'            xmax = {e}')
            lines.append(f'            text = "{lbl}"')
        return lines

    out = []
    out.append('File type = "ooTextFile"')
    out.append('Object class = "TextGrid"')
    out.append('')
    out.append('xmin = 0')
    out.append(f'xmax = {duration}')
    out.append('tiers? <exists>')
    out.append('size = 2')
    out.append('item []:')
    out.extend(tier_lines(1, 'words', words_filled))
    out.extend(tier_lines(2, 'phones', phones_filled))

    return '\n'.join(out)


def main():
    """Entry point for generating a TextGrid from Gentle alignment output."""
    parser = argparse.ArgumentParser(
        description='Generate a two-tier Praat TextGrid (words + phones) from Gentle alignment.'
    )
    parser.add_argument('story', help='Story name (e.g. pieman)')
    parser.add_argument('--bids-dir', default='/home/NEU480/datasets/narratives',
                        help='Path to BIDS dataset root (default: /home/NEU480/datasets/narratives)')
    parser.add_argument('--out-dir', default='inputs',
                        help='Output directory for the TextGrid (default: inputs)')
    args = parser.parse_args()

    story = args.story
    bids_dir = args.bids_dir
    out_dir = args.out_dir

    audio_path = os.path.join(bids_dir, 'stimuli', f'{story}_audio.wav')
    aligned_path = os.path.join(bids_dir, 'stimuli', 'gentle', story, 'align.json')

    audio_arr, sr = librosa.load(audio_path, sr=None)
    duration = round(librosa.get_duration(y=audio_arr, sr=sr), 3)

    with open(aligned_path, 'r') as f:
        aligned = json.load(f)

    words = aligned['words']
    textgrid_str = make_textgrid(words, duration)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{story}.TextGrid')

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(textgrid_str)

    print(f'Saved TextGrid to: {out_path}')
    print(f'Duration: {duration:.3f}s')

    aligned_count = sum(1 for w in words if w.get('start') is not None)
    failed_count = sum(1 for w in words if w.get('case') == 'not-found-in-audio')
    phone_count = sum(len(w.get('phones', [])) for w in words)
    print(f'Words — aligned: {aligned_count}, failed/recovered: {failed_count}')
    print(f'Phones — total: {phone_count}')


if __name__ == '__main__':
    main()