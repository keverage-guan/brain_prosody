"""
constants.py: Global configuration constants for the Narratives dataset analysis.
"""

import os

# Define absolute and relative paths for dataset access and result storage
BIDS_DIR = '/home/NEU480/datasets/narratives'
ATLAS_PATH = '../SPM/LanA_n806.nii'
FEATURE_DIR = '../featurize/tr_features'
COMMON_SUBJECTS_FILE = "../common_subjects.txt"
RESULTS_DIR = './results'

# Define neuroimaging parameters for preprocessing and ROI selection
TR = 1.5
ATLAS_THRESHOLD = 0.2

# Define story identifiers for cross-validation and final testing
STORIES = ['piemanpni', 'black', 'forgot', 'bronx']
CV_STORIES = ['piemanpni', 'black', 'forgot']
TEST_STORY = 'bronx'

# Define TR trimming indices to align neural data with story onset/offset
TRIM_CONFIG = {
    "piemanpni": {"start": 6, "end": 4},
    "black": {"start": 1, "end": 0},
    "forgot": {"start": 1, "end": 0},
    "bronx": {"start": 10, "end": 6},
}

# Group linguistic and acoustic features into categories for modular analysis
FEATURES = {
    "acoustic": [
        "f0_mean_hz", "f0_var_hz2", "f0_max_hz", "f0_min_hz",
        "f0_slope", "f0_slope_start_to_max", "f0_slope_max_to_end",
        "f0_slope_start_to_min", "f0_slope_min_to_end",
        "voiced_fraction", "amp_mean_rms", "amp_var_rms", "amp_max_rms", "amp_min_rms",
        "amp_slope", "amp_slope_start_to_max", "amp_slope_max_to_end",
        "amp_slope_start_to_min", "amp_slope_min_to_end",
        "speech_proportion", "avg_syllable_duration_s", "n_syllables", "n_phones"
    ],
    "segments": [
        "manner_approximant", "manner_fricative", "manner_lateral-approximant",
        "n_voiced_consonants", "n_voiceless_consonants", "manner_nasal", "manner_stop",
        "place_alveolar", "place_bilabial", "place_dental", "place_palatal",
        "place_postalveolar", "place_velar", "vowel_backness_back",
        "vowel_backness_central", "vowel_backness_front", "vowel_height_close",
        "vowel_height_mid", "vowel_height_open",
    ],
    "intonation": [
        "tone_!H*", "tone_H*", "tone_H*+L", "tone_H-L%", "tone_HL-",
        "tone_L*", "tone_L*+H", "tone_L+H*", "tone_L-H%", "tone_L-L%",
        "tone_LH-", "tone_LL-",
    ],
    "word_stress": [
        "n_primary_stress_syllables",
        "n_secondary_stress_syllables",
    ],
    "sentence_stress": [
        "n_sentence_stressed_words",
    ],
}