# tr_features.py
# Combines acoustic stats, word alignments, phone alignments, sentence stress,
# word stress, tonal annotations, and IPA phonetic features into a per-TR JSON.
#
# Inputs (all in ./inputs/):
#   pieman_acoustics.json       - acoustic stats per 1.5s TR
#   pieman_result.TextGrid      - Praat TextGrid with tones tier
#   pieman_sentence_stress.json - sentence-stress labels per word
#   pieman_word_stress.json     - word-level alignment with phone-level stress
#
# Output:
#   pieman_tr_features.json

import json
import re
import sys
from pathlib import Path
from typing import Optional
import argparse

try:
    from panphon.featuretable import FeatureTable
    _ft = FeatureTable()
    _PANPHON_OK = True
except ImportError:
    _ft = None
    _PANPHON_OK = False

ARPABET_TO_IPA_MAP = {
    'AA': 'ɑ', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔ', 'AW': 'aʊ', 'AY': 'aɪ',
    'EH': 'ɛ', 'ER': 'ɝ', 'EY': 'eɪ', 'IH': 'ɪ', 'IY': 'i', 'OW': 'oʊ',
    'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'u',
    'B': 'b', 'CH': 'tʃ', 'D': 'd', 'DH': 'ð', 'F': 'f', 'G': 'g',
    'HH': 'h', 'JH': 'dʒ', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n',
    'NG': 'ŋ', 'P': 'p', 'R': 'ɹ', 'S': 's', 'SH': 'ʃ', 'T': 't',
    'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʒ',
}

ARPABET_VOWELS = {
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY',
    'EH', 'ER', 'EY', 'IH', 'IY',
    'OW', 'OY', 'UH', 'UW',
}

# Panphon's backness assignments are inconsistent, so these manual overrides
# are used for all vowel backness lookups instead.
VOWEL_BACKNESS: dict[str, str] = {
    'i':  'front',    # IY  - close front unrounded
    'ɪ':  'front',    # IH  - near-close front unrounded
    'e':  'front',    # (component of EY)
    'eɪ': 'front',    # EY  - close-mid front
    'ɛ':  'front',    # EH  - open-mid front
    'æ':  'front',    # AE  - near-open front
    'u':  'back',     # UW  - close back rounded
    'ʊ':  'back',     # UH  - near-close back rounded
    'o':  'back',     # (component of OW)
    'oʊ': 'back',     # OW  - close-mid back rounded
    'ɔ':  'back',     # AO  - open-mid back rounded
    'ɑ':  'back',     # AA  - open back unrounded
    'ʌ':  'central',  # AH  - open-mid central unrounded
    'ɝ':  'central',  # ER  - mid central r-coloured
    'a':  'central',  # (component of AW, AY, OY)
    'aʊ': 'back',     # AW  - nucleus starts central/front, glide to back
    'aɪ': 'front',    # AY  - nucleus starts central, glide to front
    'ɔɪ': 'back',     # OY  - nucleus back, glide to front
}

COMPLEX_SEGMENTS = {
    'aʊ': ['a', 'ʊ'], 'aɪ': ['a', 'ɪ'], 'eɪ': ['e', 'ɪ'],
    'oʊ': ['o', 'ʊ'], 'ɔɪ': ['ɔ', 'ɪ'], 'tʃ': ['t', 'ʃ'], 'dʒ': ['d', 'ʒ'],
}


def _get_feature(seg, name):
    """Safely retrieve a single feature value from a panphon segment object."""
    try:
        return seg.data.get(name) if hasattr(seg, 'data') else None
    except Exception:
        return None


def _phone_features(ipa_phone: str) -> Optional[dict]:
    """Return a minimal feature dict for one IPA segment, or None."""
    if not _PANPHON_OK:
        return None
    seg = _ft.seg_dict.get(ipa_phone)
    if seg is None:
        return None

    cons = _get_feature(seg, 'cons')
    syl = _get_feature(seg, 'syl')

    if cons == 1:
        nas    = _get_feature(seg, 'nas')
        lat    = _get_feature(seg, 'lat')
        cont   = _get_feature(seg, 'cont')
        son    = _get_feature(seg, 'son')
        delrel = _get_feature(seg, 'delrel')

        if nas == 1:                        manner = 'nasal'
        elif lat == 1:                      manner = 'lateral-approximant'
        elif son == 1:                      manner = 'approximant'
        elif cont == 1 and delrel != 1:     manner = 'fricative'
        elif delrel == 1:                   manner = 'affricate'
        elif cont == -1:                    manner = 'stop'
        else:                               manner = None

        lab   = _get_feature(seg, 'lab')
        cor   = _get_feature(seg, 'cor')
        ant   = _get_feature(seg, 'ant')
        distr = _get_feature(seg, 'distr')
        back  = _get_feature(seg, 'back')
        hi    = _get_feature(seg, 'hi')

        if lab == 1:
            if cor == 1:                        place = 'labiodental'
            elif back == 1 or ipa_phone == 'w': place = 'labial-velar'
            else:                               place = 'bilabial'
        elif cor == 1:
            if ant == 1 and distr == -1:        place = 'alveolar'
            elif ant == 1 and distr == 1:       place = 'dental'
            elif ant == -1 and back != 1:       place = 'postalveolar'
            else:                               place = 'alveolar'
        elif back == 1 or hi == 1:
            place = 'palatal' if (hi == 1 and cor != 1) else 'velar'
        elif ipa_phone in ('h', 'ʔ'):           place = 'glottal'
        else:                                   place = None

        voi = _get_feature(seg, 'voi')
        return {
            'type': 'consonant',
            'manner': manner,
            'place': place,
            'voicing': 'voiced' if voi == 1 else ('voiceless' if voi == -1 else None),
        }

    elif syl == 1:
        hi = _get_feature(seg, 'hi')
        lo = _get_feature(seg, 'lo')

        if hi == 1 and lo == -1:    height = 'close'
        elif lo == 1:               height = 'open'
        elif hi == -1 and lo == -1: height = 'mid'
        else:                       height = 'mid'

        backness = VOWEL_BACKNESS.get(ipa_phone)
        rnd = _get_feature(seg, 'round')
        tns = _get_feature(seg, 'tense')
        return {
            'type': 'vowel',
            'height': height,
            'backness': backness,
            'roundedness': 'rounded' if rnd == 1 else ('unrounded' if rnd == -1 else None),
            'tenseness': 'tense' if tns == 1 else ('lax' if tns == -1 else None),
        }

    return None


def arpa_to_ipa_phones(arpa: str) -> list[str]:
    """Return a list of IPA segment strings for an ARPAbet code."""
    ipa = ARPABET_TO_IPA_MAP.get(arpa.upper())
    if ipa is None:
        return []
    return COMPLEX_SEGMENTS.get(ipa, [ipa])


def parse_textgrid_tones(path: Path) -> list[dict]:
    """Parse a Praat TextGrid and return all points from the 'tones' TextTier."""
    text = path.read_text(encoding='utf-8', errors='replace')

    # Split on item blocks so each tier can be inspected independently.
    tier_blocks = re.split(r'item\s*\[\d+\]\s*:', text)
    points = []
    for block in tier_blocks:
        if 'TextTier' not in block:
            continue
        name_match = re.search(r'name\s*=\s*"([^"]*)"', block)
        if not name_match or name_match.group(1).lower() != 'tones':
            continue
        for m in re.finditer(
            r'number\s*=\s*([\d.eE+\-]+)\s+mark\s*=\s*"([^"]*)"', block
        ):
            t = float(m.group(1))
            label = m.group(2).strip()
            if label:
                points.append({'time': t, 'label': label})

    return sorted(points, key=lambda p: p['time'])


def build_phone_stream(words: list[dict]) -> list[dict]:
    """Flatten word-level phone entries into a time-stamped phone stream."""
    stream = []
    for w in words:
        try:
            w_start = w['start']
            w_end   = w['end']
            w_dur   = w_end - w_start
            phones  = w.get('phones', [])
        except KeyError:
            print(f"Warning: skipping malformed word entry {w}")
            continue
        if not phones:
            continue

        # Accumulate absolute phone start times from per-phone durations.
        cursor = w_start
        for ph in phones:
            raw   = ph['phone']
            dur   = ph.get('duration', 0)
            parts = raw.split('_')
            arpa  = parts[0].upper()
            stress = ph.get('stress', -1)  # 1=primary, 2=secondary, 0=unstressed, -1=N/A
            stream.append({
                'arpa':       arpa,
                'raw':        raw,
                'start':      round(cursor, 6),
                'end':        round(cursor + dur, 6),
                'stress':     stress,
                'word':       w['word'],
                'word_start': w_start,
                'word_end':   w_end,
                'word_dur':   round(w_dur, 6),
            })
            cursor += dur

    return stream


def count_syllables_in_word_phones(phones: list[dict]) -> int:
    """Count vowel nuclei (syllables) among a word's phones."""
    return sum(1 for ph in phones if ph['arpa'] in ARPABET_VOWELS)


def overlaps(a_start, a_end, b_start, b_end) -> bool:
    """Return True if interval [a_start, a_end) overlaps [b_start, b_end)."""
    return a_start < b_end and a_end > b_start


def build_tr_features(
    acoustics_path:       Path,
    textgrid_path:        Path,
    sentence_stress_path: Path,
    word_stress_path:     Path,
) -> list[dict]:
    """Build a list of per-TR feature dicts by combining all input sources."""

    acoustics       = json.loads(acoustics_path.read_text())
    tone_points     = parse_textgrid_tones(textgrid_path)
    sent_stress_raw = json.loads(sentence_stress_path.read_text())
    word_stress_raw = json.loads(word_stress_path.read_text())

    if isinstance(word_stress_raw, dict):
        ws_words = word_stress_raw.get('words', [])
    else:
        ws_words = word_stress_raw

    phone_stream = build_phone_stream(ws_words)

    # Index sentence-stress entries by word start time for O(1) lookup below.
    try:
        ss_by_word_start = {}
        for w in sent_stress_raw:
            w_start = round(w['start'], 3)
            ss_by_word_start[w_start] = w
    except KeyError:
        print(w)
        exit()

    tr_features = []

    for ac in acoustics:
        tr      = ac['tr']
        t_start = ac['t_start']
        t_end   = ac['t_end']

        # Collect all phones whose intervals touch this TR window.
        tr_phones = [
            ph for ph in phone_stream
            if overlaps(ph['start'], ph['end'], t_start, t_end)
        ]

        # Deduplicate words; a word may span multiple phones.
        word_set = {}
        for ph in tr_phones:
            key = (ph['word'], ph['word_start'])
            if key not in word_set:
                word_set[key] = ph
        n_words = len(word_set)

        # Each vowel phone corresponds to one syllable nucleus.
        vowel_phones = [ph for ph in tr_phones if ph['arpa'] in ARPABET_VOWELS]
        n_syllables  = len(vowel_phones)

        # Estimate average syllable duration by dividing each word's duration
        # by the number of syllables in that word.
        syl_durations = []
        for (wrd, w_start), ph_rep in word_set.items():
            word_phones = [
                p for p in phone_stream
                if p['word'] == wrd and p['word_start'] == w_start
            ]
            n_syl_in_word = count_syllables_in_word_phones(word_phones)
            if n_syl_in_word > 0:
                syl_durations.append(ph_rep['word_dur'] / n_syl_in_word)
        avg_syl_dur = (
            round(sum(syl_durations) / len(syl_durations), 6)
            if syl_durations else None
        )

        # Stress counts are derived from vowel phones because stress is a
        # property of the syllable nucleus, not of consonants.
        n_primary_stress   = sum(1 for ph in vowel_phones if ph['stress'] == 1)
        n_secondary_stress = sum(1 for ph in vowel_phones if ph['stress'] == 2)
        n_unstressed       = sum(1 for ph in vowel_phones if ph['stress'] == 0)

        n_sentence_stressed = sum(
            1 for (_, w_start), _ in word_set.items()
            if ss_by_word_start.get(round(w_start, 3), {}).get('sentence_stress', False)
        )

        sentence_indices = sorted({
            ss_by_word_start[round(w_s, 3)]['sentence_idx']
            for (_, w_s) in word_set
            if round(w_s, 3) in ss_by_word_start
        })

        phone_list = [
            {
                'arpa':   ph['arpa'],
                'start':  ph['start'],
                'end':    ph['end'],
                'stress': ph['stress'],
                'word':   ph['word'],
            }
            for ph in tr_phones
        ]

        manner_counts: dict[str, int] = {}
        place_counts:  dict[str, int] = {}
        vowel_height_counts: dict[str, int] = {}
        vowel_backness_counts: dict[str, int] = {}
        n_voiced_consonants    = 0
        n_voiceless_consonants = 0

        for ph in tr_phones:
            for ipa_seg in arpa_to_ipa_phones(ph['arpa']):
                feat = _phone_features(ipa_seg)
                if feat is None:
                    continue
                if feat['type'] == 'consonant':
                    m = feat.get('manner')
                    p = feat.get('place')
                    v = feat.get('voicing')
                    if m: manner_counts[m] = manner_counts.get(m, 0) + 1
                    if p: place_counts[p]  = place_counts.get(p, 0) + 1
                    if v == 'voiced':    n_voiced_consonants    += 1
                    if v == 'voiceless': n_voiceless_consonants += 1
                elif feat['type'] == 'vowel':
                    h = feat.get('height')
                    b = feat.get('backness')
                    if h: vowel_height_counts[h]   = vowel_height_counts.get(h, 0) + 1
                    if b: vowel_backness_counts[b]  = vowel_backness_counts.get(b, 0) + 1

        # Merge overlapping word intervals before computing speech coverage so
        # words that span TR boundaries are not double-counted.
        raw_intervals = sorted(
            {(ph['word_start'], ph['word_end']) for ph in tr_phones}
        )
        merged = []
        for iv_start, iv_end in raw_intervals:
            clipped_s = max(iv_start, t_start)
            clipped_e = min(iv_end, t_end)
            if clipped_e <= clipped_s:
                continue
            if merged and clipped_s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], clipped_e))
            else:
                merged.append((clipped_s, clipped_e))
        speech_duration = sum(e - s for s, e in merged)
        tr_dur = t_end - t_start
        speech_proportion = round(speech_duration / tr_dur, 6) if tr_dur > 0 else None

        tr_tones = [
            {'time': pt['time'], 'label': pt['label']}
            for pt in tone_points
            if t_start <= pt['time'] < t_end
        ]

        tr_features.append({
            'tr':      tr,
            't_start': t_start,
            't_end':   t_end,

            'acoustics': {k: v for k, v in ac.items() if k not in ('tr', 't_start', 't_end')},

            'words':                   [ph['word'] for ph in word_set.values()],
            'sentence_stressed_words': [
                ph['word'] for (_, w_s), ph in word_set.items()
                if ss_by_word_start.get(round(w_s, 3), {}).get('sentence_stress', False)
            ],
            'sentence_indices': sentence_indices,

            'speech_proportion': speech_proportion,

            'n_syllables':                  n_syllables,
            'avg_syllable_duration_s':      avg_syl_dur,
            'n_primary_stress_syllables':   n_primary_stress,
            'n_secondary_stress_syllables': n_secondary_stress,
            'n_unstressed_syllables':       n_unstressed,

            'phones':   phone_list,
            'n_phones': len(phone_list),

            'phonetic_features': {
                'available':              _PANPHON_OK,
                'manner_counts':          manner_counts,
                'place_counts':           place_counts,
                'vowel_height_counts':    vowel_height_counts,
                'vowel_backness_counts':  vowel_backness_counts,
                'n_voiced_consonants':    n_voiced_consonants,
                'n_voiceless_consonants': n_voiceless_consonants,
            },

            'tones':   tr_tones,
            'n_tones': len(tr_tones),
        })

    return tr_features


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--story', default='pieman')
    args = parser.parse_args()
    story = args.story

    out = Path(f'outputs/{story}/{story}_tr_features.json')
    features = build_tr_features(
        acoustics_path       = Path(f'outputs/{story}/{story}_acoustics.json'),
        textgrid_path        = Path('inputs') / f'{story}_result.TextGrid',
        sentence_stress_path = Path(f'outputs/{story}/{story}_sentence_stress.json'),
        word_stress_path     = Path(f'outputs/{story}/{story}_word_stress.json'),
    )
    out.write_text(json.dumps(features, indent=2, ensure_ascii=False))
    print(f'Wrote {len(features)} TR records to {out}')