"""
utils.py: Utilities for loading and preprocessing brain imaging data,
feature matrices, and prosodic labels for fMRI decoding analysis.
"""

import os
import numpy as np
import nibabel as nib
import pandas as pd
from scipy.stats import zscore
from nilearn.image import resample_to_img
from constants import BIDS_DIR, ATLAS_PATH, ATLAS_THRESHOLD, TRIM_CONFIG, FEATURE_DIR


_TONE_BLACKLIST = {'tone_!H*', 'tone_H*', 'tone_H*+L', 'tone_L*', 'tone_L*+H', 'tone_L+H*'}


def get_subjects(n_subjects=10):
    """Retrieve a list of subject IDs from the common subjects reference file."""
    with open("../common_subjects.txt") as f:
        # Extracts the subject number from strings formatted as 'sub-01'
        subjects = [line.strip().split("-")[1] for line in f if line.strip()]
    return subjects[:n_subjects]


def get_lang_mask():
    """Generate a language-responsive brain mask resampled to native functional space."""
    subj = f"sub-{get_subjects(1)[0]}"
    func_dir = os.path.join(BIDS_DIR, 'derivatives', 'afni-nosmooth', subj, 'func')
    ref_path = os.path.join(func_dir,
        f'{subj}_task-piemanpni_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz')
    ref_img = nib.load(ref_path)

    # Resample the atlas to match the dimensions and affine of the functional reference image
    atlas_res = resample_to_img(nib.load(ATLAS_PATH), ref_img, interpolation='continuous')

    return (atlas_res.get_fdata() >= ATLAS_THRESHOLD)


def load_features(story):
    """Load and trim the linguistic feature matrix for a specific story."""
    df = pd.read_csv(os.path.join(FEATURE_DIR, f'{story}_features.csv'))
    cols = [c for c in df.columns if c not in ('tr', 't_start', 't_end')]
    data = df[cols].fillna(0).values.astype(np.float32)

    cfg = TRIM_CONFIG[story]
    s, e = cfg["start"], cfg["end"]

    # Apply story-specific trimming to remove periods without auditory stimuli
    return data[s: len(data) - e if e > 0 else None, :], cols


def load_brain_data(subj_id, story, lang_mask):
    """Load fMRI BOLD data, mask for language regions, and normalize via z-scoring."""
    subj = f'sub-{subj_id}'
    func_dir = os.path.join(BIDS_DIR, 'derivatives', 'afni-nosmooth', subj, 'func')
    path = os.path.join(func_dir,
        f'{subj}_task-{story}_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz')

    data = nib.load(path).get_fdata()
    # Flatten spatial dimensions and apply mask to extract relevant voxels
    data = data.reshape(-1, data.shape[-1])[lang_mask.reshape(-1), :]

    num_expected_trs = len(pd.read_csv(os.path.join(FEATURE_DIR, f'{story}_features.csv')))
    actual_trs = data.shape[1]

    if actual_trs < num_expected_trs:
        raise ValueError(
            f"Story '{story}': brain data has {actual_trs} TRs "
            f"but features have {num_expected_trs}. Cannot align."
        )

    # Truncate extra TRs if the scan lasted longer than the feature annotations
    data = data[:, :num_expected_trs]

    cfg = TRIM_CONFIG[story]
    s, e = cfg["start"], cfg["end"]
    trimmed = data[:, s: data.shape[1] - e if e > 0 else None]

    # Z-score voxels over time to normalize signal intensity
    return np.nan_to_num(zscore(trimmed, axis=1))


def load_tone_labels(story):
    """
    Load binarized tone labels (count > 0 => 1) for a story.

    Applies the same TRIM_CONFIG trimming as brain/feature data.
    Excludes tones with only 2 corpus-wide TRs (the _TONE_BLACKLIST).

    Returns
    -------
    labels : np.ndarray, shape (n_trs, n_valid_tones), dtype float32
        Binary presence matrix.
    tone_names : list[str]
        Column names corresponding to the retained tones.
    """
    df = pd.read_csv(os.path.join(FEATURE_DIR, f'{story}_features.csv'))
    tone_cols = [c for c in df.columns
                 if c.startswith('tone_') and c not in _TONE_BLACKLIST]

    tone_data = (df[tone_cols].fillna(0) > 0).astype(np.float32)

    cfg = TRIM_CONFIG[story]
    s, e = cfg["start"], cfg["end"]
    tone_data = tone_data.iloc[s: len(tone_data) - e if e > 0 else None]

    return tone_data.values, tone_cols


def lag_stack(X, lags=[2, 3, 4, 5, 6]):
    """Shift data by multiple TR lags to account for hemodynamic response delay."""
    lagged = []
    for lag in lags:
        shifted = np.zeros_like(X)
        # Shift the feature matrix forward in time
        shifted[lag:] = X[:-lag]
        lagged.append(shifted)

    return np.concatenate(lagged, axis=1)


def get_ref_img():
    """Load a representative NIfTI image to use as a spatial reference template."""
    subj = f"sub-{get_subjects(1)[0]}"
    return nib.load(os.path.join(
        BIDS_DIR, 'derivatives', 'afni-nosmooth', subj, 'func',
        f'{subj}_task-piemanpni_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz'
    ))


CONTOUR_PAIRS = [
    ('tone_LH-',  'tone_L-H%'),
    ('tone_LL-',  'tone_L-L%'),
    ('tone_HL-',  'tone_H-L%'),
]


def load_prosodic_contrast_labels(story, contour_pairs=None):
    """
    For each matched-contour pair, identify single-tone TRs and return
    binary labels (0 = phrase accent, 1 = boundary tone).

    Only TRs with *exactly one* tone present are included, ensuring the
    contour identity is unambiguous and that the contrast is not confounded
    by co-occurring tones.

    Parameters
    ----------
    story : str
    contour_pairs : list of (str, str), optional
        Defaults to CONTOUR_PAIRS.

    Returns
    -------
    contrasts : list of dict, one per pair, with keys:
        'name'   : str, e.g. 'LH-_vs_L-H%'
        'mask'   : np.ndarray, bool, shape (n_trimmed_trs,)
        'labels' : np.ndarray, float32, shape (n_selected_trs,)
                   0 = phrase accent, 1 = boundary tone.
        'counts' : dict with 'accent' and 'boundary' TR counts.
    """
    if contour_pairs is None:
        contour_pairs = CONTOUR_PAIRS

    df = pd.read_csv(os.path.join(FEATURE_DIR, f'{story}_features.csv'))
    tone_cols = [c for c in df.columns if c.startswith('tone_')]

    cfg = TRIM_CONFIG[story]
    s, e = cfg["start"], cfg["end"]
    df = df.iloc[s: len(df) - e if e > 0 else None].reset_index(drop=True)

    tone_df = (df[tone_cols].fillna(0) > 0)
    # Filter to TRs where exactly one tone category is active
    single_tone_mask = tone_df.sum(axis=1) == 1

    contrasts = []
    for accent_col, boundary_col in contour_pairs:
        if accent_col not in tone_df.columns or boundary_col not in tone_df.columns:
            continue

        is_accent = single_tone_mask & tone_df[accent_col]
        is_boundary = single_tone_mask & tone_df[boundary_col]
        combined = is_accent | is_boundary

        labels = is_boundary[combined].values.astype(np.float32)

        name = (
            f"{accent_col.replace('tone_', '')}_vs_"
            f"{boundary_col.replace('tone_', '')}"
        )

        contrasts.append({
            'name': name,
            'mask': combined.values,
            'labels': labels,
            'counts': {
                'accent': int(is_accent.sum()),
                'boundary': int(is_boundary.sum()),
            },
        })

    return contrasts