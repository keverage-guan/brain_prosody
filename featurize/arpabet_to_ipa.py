# arpabet_to_ipa.py
# ARPAbet to IPA converter with accurate linguistic features.
# Uses panphon's full feature set to extract:
#   - For vowels: tenseness, length, height, backness, roundedness
#   - For consonants: place of articulation, manner of articulation, voicing

from typing import List, Dict, Optional

from panphon.featuretable import FeatureTable


ft = FeatureTable()

# ARPAbet to IPA mapping based on SoapBox Labs documentation
ARPABET_TO_IPA_MAP = {
    # Vowels and diphthongs
    'AA': 'ɑ',     # balm, bot (open back unrounded)
    'AE': 'æ',     # bat (near-open front unrounded)
    'AH': 'ʌ',     # butt (open-mid back unrounded)
    'AO': 'ɔ',     # story (open-mid back rounded)
    'AW': 'aʊ',    # bout (diphthong)
    'AY': 'aɪ',    # bite (diphthong)
    'EH': 'ɛ',     # bet (open-mid front unrounded)
    'ER': 'ɝ',     # bird (mid central rhotacized)
    'EY': 'eɪ',    # bait (diphthong)
    'IH': 'ɪ',     # bit (near-close front unrounded)
    'IY': 'i',     # beat (close front unrounded)
    'OW': 'oʊ',    # boat (diphthong)
    'OY': 'ɔɪ',    # boy (diphthong)
    'UH': 'ʊ',     # book (near-close back rounded)
    'UW': 'u',     # boot (close back rounded)

    # Consonants
    'B': 'b',      # buy (voiced bilabial stop)
    'CH': 'tʃ',    # china (voiceless postalveolar affricate)
    'D': 'd',      # die (voiced alveolar stop)
    'DH': 'ð',     # thy (voiced dental fricative)
    'F': 'f',      # fight (voiceless labiodental fricative)
    'G': 'g',      # guy (voiced velar stop)
    'HH': 'h',     # high (voiceless glottal fricative)
    'JH': 'dʒ',    # jive (voiced postalveolar affricate)
    'K': 'k',      # kite (voiceless velar stop)
    'L': 'l',      # lie (alveolar lateral-approximant)
    'M': 'm',      # my (voiced bilabial nasal)
    'N': 'n',      # nigh (voiced alveolar nasal)
    'NG': 'ŋ',     # sing (voiced velar nasal)
    'P': 'p',      # pie (voiceless bilabial stop)
    'R': 'ɹ',      # rye (voiced alveolar approximant)
    'S': 's',      # sigh (voiceless alveolar fricative)
    'SH': 'ʃ',     # shy (voiceless postalveolar fricative)
    'T': 't',      # tie (voiceless alveolar stop)
    'TH': 'θ',     # thigh (voiceless dental fricative)
    'V': 'v',      # vie (voiced labiodental fricative)
    'W': 'w',      # wise (voiced labial-velar approximant)
    'Y': 'j',      # yacht (voiced palatal approximant)
    'Z': 'z',      # zoo (voiced alveolar fricative)
    'ZH': 'ʒ',     # pleasure (voiced postalveolar fricative)
}

# ARPAbet phones that are vowels (including diphthongs)
ARPABET_VOWELS = {
    'AA', 'AE', 'AH', 'AO', 'AW', 'AY',
    'EH', 'ER', 'EY', 'IH', 'IY',
    'OW', 'OY', 'UH', 'UW'
}

# Complex segments: diphthongs and affricates mapped to component phones
COMPLEX_SEGMENTS = {
    'aʊ': ['a', 'ʊ'],      # AW - diphthong
    'aɪ': ['a', 'ɪ'],      # AY - diphthong
    'eɪ': ['e', 'ɪ'],      # EY - diphthong
    'oʊ': ['o', 'ʊ'],      # OW - diphthong
    'ɔɪ': ['ɔ', 'ɪ'],      # OY - diphthong
    'tʃ': ['t', 'ʃ'],      # CH - affricate
    'dʒ': ['d', 'ʒ'],      # JH - affricate
}


def is_arpa_vowel(arpa_phone: str) -> bool:
    """Check whether an ARPAbet phone is a vowel (including diphthongs)."""
    return arpa_phone.upper().strip() in ARPABET_VOWELS


def _get_feature(seg, feature_name: str) -> Optional[int]:
    """Safely extract a feature value from a panphon segment."""
    try:
        if hasattr(seg, 'data') and isinstance(seg.data, dict):
            return seg.data.get(feature_name)
        return None
    except:
        return None


def get_vowel_features(ipa_phone: str) -> Optional[Dict]:
    """Extract vowel-specific features: tenseness, length, height, backness, roundedness."""
    try:
        seg = ft.seg_dict.get(ipa_phone)
        if not seg or _get_feature(seg, 'syl') != 1:
            return None

        # panphon encodes height via two binary features:
        #   hi=1, lo=-1 → close;  hi=-1, lo=-1 → mid;  lo=1 → open
        hi = _get_feature(seg, 'hi')
        lo = _get_feature(seg, 'lo')

        if hi == 1 and lo == -1:
            height = 'close'
        elif hi == 1 and lo == 1:
            height = 'open'
        elif hi == -1 and lo == 1:
            height = 'open'
        elif hi == -1 and lo == -1:
            height = 'mid'
        elif hi == 1:
            height = 'close'
        elif lo == 1:
            height = 'open'
        else:
            height = 'mid'

        # ant=1 signals front; back=1 signals back; neither means central
        ant = _get_feature(seg, 'ant')
        back = _get_feature(seg, 'back')

        if back == 1:
            backness = 'back'
        elif ant == 1 and back != 1:
            backness = 'front'
        else:
            backness = 'central'

        round_val = _get_feature(seg, 'round')
        if round_val == 1:
            roundedness = 'rounded'
        elif round_val == -1:
            roundedness = 'unrounded'
        else:
            roundedness = None

        tense = _get_feature(seg, 'tense')
        if tense == 1:
            tenseness = 'tense'
        elif tense == -1:
            tenseness = 'lax'
        else:
            tenseness = None

        long = _get_feature(seg, 'long')
        if long == 1:
            length = 'long'
        elif long == -1:
            length = 'short'
        else:
            length = None

        return {
            'ipa': ipa_phone,
            'type': 'vowel',
            'height': height,
            'backness': backness,
            'roundedness': roundedness,
            'tenseness': tenseness,
            'length': length,
        }
    except Exception as e:
        return None


def get_consonant_features(ipa_phone: str) -> Optional[Dict]:
    """Extract consonant-specific features: place, manner, voicing."""
    try:
        seg = ft.seg_dict.get(ipa_phone)
        if not seg or _get_feature(seg, 'cons') != 1:
            return None

        # Manner is resolved in priority order so that shared features
        # (e.g. nasals are also sonorants) map to the most specific label.
        # Priority: nasal > lateral > approximant > fricative > affricate > stop
        nas = _get_feature(seg, 'nas')
        lat = _get_feature(seg, 'lat')
        cont = _get_feature(seg, 'cont')
        son = _get_feature(seg, 'son')
        delrel = _get_feature(seg, 'delrel')

        if nas == 1:
            manner = 'nasal'
        elif lat == 1:
            manner = 'lateral-approximant'
        elif son == 1 and nas != 1:
            manner = 'approximant'
        elif cont == 1 and delrel != 1:
            manner = 'fricative'
        elif delrel == 1:
            # Delayed release distinguishes affricates from plain stops.
            manner = 'affricate'
        elif cont == -1:
            manner = 'stop'
        else:
            manner = None

        lab = _get_feature(seg, 'lab')
        cor = _get_feature(seg, 'cor')
        ant = _get_feature(seg, 'ant')
        distr = _get_feature(seg, 'distr')
        back = _get_feature(seg, 'back')
        hi = _get_feature(seg, 'hi')

        place = None

        # Panphon does not reliably distinguish labiodental from bilabial via
        # features alone, so labiodental phones are identified by symbol first.
        LABIODENTALS = {'f', 'v'}

        if lab == 1:
            if ipa_phone in LABIODENTALS:
                place = 'labiodental'
            elif back == 1 or (hi == 1 and ipa_phone in ['w']):
                place = 'labial-velar'
            else:
                place = 'bilabial'
        elif cor == 1:
            # Within coronals, anterior + distributed together distinguish
            # dental from alveolar; non-anterior coronals are postalveolar.
            if ant == 1 and distr == -1:
                place = 'alveolar'
            elif ant == 1 and distr == 1:
                place = 'dental'
            elif ant == -1 and back != 1:
                place = 'postalveolar'
            elif back == 1:
                place = 'palatal'
            else:
                place = 'alveolar'
        elif back == 1 or hi == 1:
            if hi == 1 and cor != 1:
                place = 'palatal'
            elif back == 1:
                place = 'velar'
            else:
                place = 'velar'
        elif ipa_phone in ['h', 'ʔ']:
            place = 'glottal'

        voi = _get_feature(seg, 'voi')
        if voi == 1:
            voicing = 'voiced'
        elif voi == -1:
            voicing = 'voiceless'
        else:
            voicing = None

        return {
            'ipa': ipa_phone,
            'type': 'consonant',
            'place': place,
            'manner': manner,
            'voicing': voicing,
        }
    except Exception as e:
        return None


def get_phone_features(ipa_phone: str) -> Optional[Dict]:
    """Extract linguistic features for a single IPA phone, dispatching to vowel or consonant extraction."""
    # Consonant check comes first because some IPA symbols are ambiguous and
    # the consonant detector is the more restrictive of the two.
    features = get_consonant_features(ipa_phone)
    if features:
        return features

    features = get_vowel_features(ipa_phone)
    if features:
        return features

    return None


def arpabet_to_ipa_with_features(arpabet_phone: str) -> List[Dict]:
    """
    Convert an ARPAbet phone to IPA with linguistic features.

    Handles diphthongs and affricates by returning a list of individual phones.

    Args:
        arpabet_phone: ARPAbet phone code (e.g., 'AA', 'CH', 'AW')

    Returns:
        List of dictionaries, each containing type-specific features

    Raises:
        ValueError: If ARPAbet phone is not recognized
    """
    arpabet_phone = arpabet_phone.upper().strip()

    if arpabet_phone not in ARPABET_TO_IPA_MAP:
        raise ValueError(f"Unknown ARPAbet phone: {arpabet_phone}")

    ipa_string = ARPABET_TO_IPA_MAP[arpabet_phone]

    # Diphthongs and affricates map to two component phones rather than one.
    if ipa_string in COMPLEX_SEGMENTS:
        component_phones = COMPLEX_SEGMENTS[ipa_string]
    else:
        component_phones = [ipa_string]

    result = []
    for phone in component_phones:
        features = get_phone_features(phone)
        if features:
            result.append(features)

    return result


def batch_arpabet_to_ipa(arpabet_phones: List[str]) -> List[List[Dict]]:
    """Convert a list of ARPAbet phones to IPA with features."""
    return [arpabet_to_ipa_with_features(phone) for phone in arpabet_phones]


def print_features(arpabet_phone: str) -> None:
    """Pretty-print the features for an ARPAbet phone."""
    try:
        result = arpabet_to_ipa_with_features(arpabet_phone)
        print(f"\nARPAbet: {arpabet_phone}")
        print(f"IPA String: {ARPABET_TO_IPA_MAP[arpabet_phone.upper()]}")
        print(f"Components: {len(result)} phone(s)")

        for i, phone_dict in enumerate(result, 1):
            print(f"\n  Phone {i}:")
            print(f"    IPA:       {phone_dict['ipa']}")
            print(f"    Type:      {phone_dict['type']}")

            if phone_dict['type'] == 'vowel':
                print(f"    Height:        {phone_dict.get('height', 'N/A')}")
                print(f"    Backness:      {phone_dict.get('backness', 'N/A')}")
                print(f"    Roundedness:   {phone_dict.get('roundedness', 'N/A')}")
                print(f"    Tenseness:     {phone_dict.get('tenseness', 'N/A')}")
                print(f"    Length:        {phone_dict.get('length', 'N/A')}")
            else:
                print(f"    Place:         {phone_dict.get('place', 'N/A')}")
                print(f"    Manner:        {phone_dict.get('manner', 'N/A')}")
                print(f"    Voicing:       {phone_dict.get('voicing', 'N/A')}")
    except ValueError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    test_phones = [
        'AA',    # vowel - open back unrounded
        'AE',    # vowel - near-open front unrounded
        'IY',    # vowel - close front unrounded
        'UW',    # vowel - close back rounded
        'AW',    # diphthong
        'AY',    # diphthong
        'B',     # consonant - voiced bilabial stop
        'CH',    # affricate
        'D',     # consonant - voiced alveolar stop
        'JH',    # affricate
        'NG',    # consonant - voiced velar nasal
        'TH',    # consonant - voiceless dental fricative
        'OY',    # diphthong
    ]

    for phone in test_phones:
        print_features(phone)

    batch_result = batch_arpabet_to_ipa(['B', 'AE', 'T'])
    print("\nARPAbet sequence: ['B', 'AE', 'T']")
    print("Converted to:")
    for arpabet, ipa_list in zip(['B', 'AE', 'T'], batch_result):
        ipa_phones = [p['ipa'] for p in ipa_list]
        features = [p['type'] for p in ipa_list]
        print(f"  {arpabet} → {ipa_phones} ({', '.join(features)})")