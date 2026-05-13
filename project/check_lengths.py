# check_lengths.py
# This script extracts metadata from BIDS-formatted fMRI datasets and associated audio files.

import os
import nibabel as nib
import soundfile as sf
import pandas as pd
from constants import BIDS_DIR, FEATURE_DIR, TRIM_CONFIG


def get_subjects(n_subjects=10):
    """Retrieve a list of subject IDs from the project's common subjects file."""
    with open("../common_subjects.txt") as f:
        # We split by hyphen to extract the specific ID suffix from standard BIDS prefixes.
        subjects = [line.strip().split("-")[1] for line in f if line.strip()]

    return subjects[:n_subjects]


def get_tr_and_audio_info():
    """Get the number of TRs from fMRI scans and the duration of audio files for each story."""
    stories_info = {}

    for story in TRIM_CONFIG.keys():
        info = {}

        # We use a single subject as a reference because TR counts are consistent across the cohort for a task.
        subj = f"sub-{get_subjects(1)[0]}"
        func_dir = os.path.join(BIDS_DIR, 'derivatives', 'afni-nosmooth', subj, 'func')
        bold_path = os.path.join(func_dir, f'{subj}_task-{story}_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz')

        if os.path.exists(bold_path):
            bold_img = nib.load(bold_path)
            # The final dimension of the NIfTI data array corresponds to the total number of volumes (TRs).
            n_trs = bold_img.shape[-1]
            info['n_trs'] = n_trs
        else:
            info['n_trs'] = None

        audio_path = os.path.join(BIDS_DIR, 'stimuli', f'{story}_audio.wav')
        # These sequential checks account for varying file naming conventions in the stimuli directory.
        if not os.path.exists(audio_path):
            audio_path = os.path.join(BIDS_DIR, 'stimuli', f'{story}.wav')
        if not os.path.exists(audio_path):
            audio_path = os.path.join(BIDS_DIR, f'{story}_audio.wav')

        if os.path.exists(audio_path):
            data, samplerate = sf.read(audio_path)
            # Dividing total samples by the sample rate provides the exact duration in seconds.
            audio_length = len(data) / samplerate
            info['audio_length_seconds'] = audio_length
        else:
            info['audio_length_seconds'] = None

        stories_info[story] = info

    return stories_info


def get_tr_and_audio_from_features():
    """Extract TR and audio metadata directly from pre-processed feature CSV files."""
    stories_info = {}

    for story in TRIM_CONFIG.keys():
        info = {}
        feature_path = os.path.join(FEATURE_DIR, f'{story}_features.csv')

        if os.path.exists(feature_path):
            df = pd.read_csv(feature_path)
            # Each row in the feature dataframe represents one TR.
            info['n_trs'] = len(df)

            if 't_end' in df.columns:
                info['audio_length_seconds'] = df['t_end'].max()
            elif 'tr' in df.columns:
                # We use a constant 1.5s multiplier as a fallback when explicit timing is missing.
                info['audio_length_seconds'] = len(df) * 1.5
            else:
                info['audio_length_seconds'] = None
        else:
            info['n_trs'] = None
            info['audio_length_seconds'] = None

        stories_info[story] = info

    return stories_info


if __name__ == "__main__":
    info = get_tr_and_audio_info()

    for story, details in info.items():
        print(f"{story}: {details['n_trs']} TRs, {details['audio_length_seconds']:.1f} seconds")

    df = pd.DataFrame(info).T
    print(df)