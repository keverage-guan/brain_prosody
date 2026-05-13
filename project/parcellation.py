"""
parcellation.py

Parcellation-level analysis for encoding models and variance partitioning.
Handles atlas loading, voxel-to-parcel aggregation, and statistical testing
using block permutations (encoding) and spin permutations (unique variance).
"""
import os
import glob
import numpy as np
import pandas as pd
import nibabel as nib
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from statsmodels.stats.multitest import multipletests
from netneurotools import stats as nnstats
from nilearn import datasets as nilearn_datasets
from nilearn.image import resample_to_img

from models import run_ridge_encoding, pearsonr_matrix


def fetch_schaefer(n_rois=100, data_dir=None):
    """
    Load Schaefer parcellation atlas and compute parcel centroids.
    """
    if data_dir is not None:
        pattern = os.path.join(
            data_dir, "**",
            f"*Schaefer2018_{n_rois}Parcels*order_FSLMNI152_2mm.nii.gz"
        )
        matches = glob.glob(pattern, recursive=True)
        if matches:
            nii_path = matches[0]
            print(f"  Using cached Schaefer-{n_rois} atlas: {nii_path}")
        else:
            raise FileNotFoundError(
                f"No cached Schaefer-{n_rois} NIfTI found under {data_dir}."
            )
    else:
        print(f"  Fetching Schaefer-{n_rois} atlas via nilearn...")
        atlas = nilearn_datasets.fetch_atlas_schaefer_2018(
            n_rois=n_rois, resolution_mm=2, data_dir=data_dir
        )
        nii_path = atlas.maps

    img = nib.load(nii_path)
    vol = np.asarray(img.get_fdata(), dtype=int)
    affine = img.affine

    rows = []
    for pid in range(1, n_rois + 1):
        vox_coords = np.argwhere(vol == pid)
        if len(vox_coords) == 0:
            continue
        centroid_vox = vox_coords.mean(axis=0)
        centroid_mni = nib.affines.apply_affine(affine, centroid_vox)
        hemi = 'L' if pid <= n_rois // 2 else 'R'
        rows.append({
            'parcel_id': pid,
            'x': centroid_mni[0],
            'y': centroid_mni[1],
            'z': centroid_mni[2],
            'hemisphere': hemi,
        })

    return nii_path, pd.DataFrame(rows)


def load_parcel_labels(parcel_nii_path, mask, ref_img=None):
    """
    Load parcel labels from NIfTI and extract only voxels within the mask.
    """
    img = nib.load(parcel_nii_path)

    if ref_img is not None:
        img = resample_to_img(img, ref_img, interpolation='nearest')

    parcel_vol = np.asarray(img.get_fdata(), dtype=int)

    if parcel_vol.shape != mask.shape:
        raise ValueError(
            f"Parcellation shape {parcel_vol.shape} does not match "
            f"mask shape {mask.shape}. Ensure both are in the same MNI space."
        )

    return parcel_vol[mask]


def average_within_parcels(voxel_vals, parcel_labels):
    """
    Average voxel-level values within each parcel.

    Parameters
    ----------
    voxel_vals : np.ndarray, shape (n_voxels,)
        Per-voxel scalar values (e.g., Pearson R or unique R).
    parcel_labels : np.ndarray, shape (n_voxels,), dtype int
        Parcel ID for each voxel; 0 indicates unassigned voxels.

    Returns
    -------
    parcel_means : dict
        Mapping {parcel_id (int): mean_value (float)} for all parcel_ids > 0
        that contain at least one voxel.
    """
    parcel_means = {}
    unique_ids = np.unique(parcel_labels)
    for pid in unique_ids:
        if pid == 0:
            continue
        parcel_means[pid] = float(np.mean(voxel_vals[parcel_labels == pid]))
    return parcel_means


def _single_block_perm(Y_te, Y_pred, parcel_labels, parcel_ids, shift):
    """
    Execute one circular-shift permutation for block permutation test.

    Parameters
    ----------
    Y_te : np.ndarray, shape (n_te_time, n_voxels)
    Y_pred : np.ndarray, shape (n_te_time, n_voxels)
    parcel_labels : np.ndarray, shape (n_voxels,), dtype int
    parcel_ids : list of int
        Sorted list of parcel IDs defining the output column order.
    shift : int
        Number of TRs to circularly shift Y_te.

    Returns
    -------
    perm_row : list of float, length len(parcel_ids)
        Parcel-mean R values under this permutation.
    """
    Y_shifted = np.roll(Y_te, shift, axis=0)
    voxel_r = pearsonr_matrix(Y_shifted, Y_pred)
    parcel_r = average_within_parcels(voxel_r, parcel_labels)
    return [parcel_r.get(pid, 0.0) for pid in parcel_ids]


def block_permutation_test(X_tr, X_te, Y_tr, Y_te, parcel_labels, n_perms=1000, n_jobs=-1):
    """
    Test encoding model significance at parcel level using circular-shift permutation.

    Uses circular shifts of the test set to build a null distribution while keeping
    the ridge model fixed. Corrects for multiple comparisons across parcels using
    Benjamini-Hochberg FDR. Null shifts are at least 50 TRs to ensure independence.

    Parameters
    ----------
    X_tr : np.ndarray, shape (n_tr_time, n_features)
    X_te : np.ndarray, shape (n_te_time, n_features)
    Y_tr : np.ndarray, shape (n_tr_time, n_voxels)
    Y_te : np.ndarray, shape (n_te_time, n_voxels)
    parcel_labels : np.ndarray, shape (n_voxels,), dtype int
        Parcel ID per voxel; 0 indicates unassigned voxels.
    n_perms : int
        Number of permutations (default: 1000).
    n_jobs : int
        Number of parallel workers; -1 uses all available CPUs (default: -1).

    Returns
    -------
    obs_parcel_r : dict
        {parcel_id: observed_mean_r (float)}
    fdr_p : dict
        {parcel_id: FDR-corrected p-value (float)}
    null_parcel_r : np.ndarray, shape (n_perms, n_parcels)
        Null distribution for each parcel across all permutations.
    parcel_ids : list of int
        Sorted list of parcel IDs (column order of null_parcel_r).
    """
    n_te_time = Y_te.shape[0]
    min_shift = 50

    obs_voxel_r, Y_pred = run_ridge_encoding(X_tr, X_te, Y_tr, Y_te)
    obs_parcel_r = average_within_parcels(obs_voxel_r, parcel_labels)
    parcel_ids = sorted(obs_parcel_r.keys())

    rng = np.random.default_rng(seed=42)
    shifts = rng.integers(min_shift, n_te_time - min_shift, size=n_perms)

    null_parcel_r = Parallel(n_jobs=n_jobs)(
        delayed(_single_block_perm)(Y_te, Y_pred, parcel_labels, parcel_ids, int(s))
        for s in shifts
    )
    null_parcel_r = np.array(null_parcel_r)

    obs_arr = np.array([obs_parcel_r[pid] for pid in parcel_ids])
    raw_p = np.mean(null_parcel_r >= obs_arr[np.newaxis, :], axis=0)

    _, fdr_corrected, _, _ = multipletests(raw_p, method='fdr_bh')
    fdr_p = {pid: float(fdr_corrected[i]) for i, pid in enumerate(parcel_ids)}

    return obs_parcel_r, fdr_p, null_parcel_r, parcel_ids


def _compute_baseline_stats(null_parcel_r, parcel_ids):
    """
    Compute summary statistics from the null distribution.

    Parameters
    ----------
    null_parcel_r : np.ndarray, shape (n_perms, n_parcels)
    parcel_ids : list of int

    Returns
    -------
    baseline_stats : dict
        {parcel_id: {'mean': float, 'std': float, 'p25': float, 'p50': float, 'p95': float}}
    """
    baseline_stats = {}
    for i, pid in enumerate(parcel_ids):
        baseline_stats[pid] = {
            'mean': float(null_parcel_r[:, i].mean()),
            'std': float(null_parcel_r[:, i].std()),
            'p25': float(np.percentile(null_parcel_r[:, i], 25)),
            'p50': float(np.percentile(null_parcel_r[:, i], 50)),
            'p95': float(np.percentile(null_parcel_r[:, i], 95)),
        }
    return baseline_stats


def _single_spin_perm(obs_full, spin_col, spin_rows):
    """
    Extract parcel values from a spin-permuted arrangement.
    """
    return obs_full[spin_col][spin_rows]


def spin_permutation_test(obs_unique_parcel_r, parcel_coords,
                          n_spins=1000, n_jobs=-1):
    """
    Test unique-R significance at parcel level using spin permutations.

    Uses surface-based spin permutations to generate a null distribution of
    variance partitioning values. Corrects for multiple comparisons within each
    feature group using Benjamini-Hochberg FDR. Out-of-mask parcels are
    represented as NaN in the null distribution to exclude them from statistics.

    Parameters
    ----------
    obs_unique_parcel_r : dict
        {group_name: {parcel_id: unique_r (float)}}
    parcel_coords : pd.DataFrame
        Columns: parcel_id (int), x, y, z (float), hemisphere ('L' or 'R').
    n_spins : int
        Number of spin permutations (default: 1000).
    n_jobs : int
        Number of parallel workers; -1 uses all available CPUs (default: -1).

    Returns
    -------
    obs_dict : dict
        Same as obs_unique_parcel_r (passed through for convenience).
    fdr_p_dict : dict
        {group_name: {parcel_id: FDR-corrected p-value (float)}}
    null_unique_r_dict : dict
        {group_name: np.ndarray shape (n_spins, n_parcels_in_group)}
    group_parcel_ids : dict
        {group_name: list of parcel_ids (column order of null arrays)}
    """
    coords_all, hemiid = _prepare_spin_coords(parcel_coords)

    spin_indices = nnstats.gen_spinsamples(
        coords_all, hemiid, n_rotate=n_spins, seed=42, method='vasa'
    )

    sorted_all_pids = sorted(parcel_coords['parcel_id'].values)
    n_parcels_total = len(sorted_all_pids)
    pid_to_full_row = {pid: i for i, pid in enumerate(sorted_all_pids)}

    fdr_p_dict = {}
    null_unique_r_dict = {}
    group_parcel_ids = {}

    for group, parcel_r_obs in obs_unique_parcel_r.items():
        parcel_ids = sorted(parcel_r_obs.keys())
        obs_arr = np.array([parcel_r_obs[pid] for pid in parcel_ids])

        obs_full = np.zeros(n_parcels_total)
        for i, pid in enumerate(parcel_ids):
            obs_full[pid_to_full_row[pid]] = obs_arr[i]

        valid_mask = np.zeros(n_parcels_total, dtype=bool)
        for pid in parcel_ids:
            valid_mask[pid_to_full_row[pid]] = True

        spin_rows = np.array([pid_to_full_row[pid] for pid in parcel_ids])

        null_rows = Parallel(n_jobs=n_jobs)(
            delayed(_single_spin_perm)(obs_full, spin_indices[:, s], spin_rows)
            for s in range(n_spins)
        )
        null_arr = np.array(null_rows)
        null_unique_r_dict[group] = null_arr

        raw_p = np.mean(null_arr >= obs_arr[np.newaxis, :], axis=0)

        _, fdr_corrected, _, _ = multipletests(raw_p, method='fdr_bh')
        fdr_p_dict[group] = {pid: float(fdr_corrected[i]) for i, pid in enumerate(parcel_ids)}
        group_parcel_ids[group] = parcel_ids

    return obs_unique_parcel_r, fdr_p_dict, null_unique_r_dict, group_parcel_ids


def _compute_unique_r_baseline_stats(null_unique_r_dict, group_parcel_ids):
    """
    Compute summary statistics from spin-permutation null distributions.

    Parameters
    ----------
    null_unique_r_dict : dict
        {group_name: np.ndarray shape (n_spins, n_parcels)}
    group_parcel_ids : dict
        {group_name: list of parcel_ids}

    Returns
    -------
    unique_baseline_stats : dict
        {group_name: {parcel_id: {'mean': float, 'std': float, 'p25': float, 'p50': float, 'p95': float}}}
    """
    unique_baseline_stats = {}
    for group, null_arr in null_unique_r_dict.items():
        parcel_ids = group_parcel_ids[group]
        baseline_stats = {}
        for i, pid in enumerate(parcel_ids):
            baseline_stats[pid] = {
                'mean': float(null_arr[:, i].mean()),
                'std': float(null_arr[:, i].std()),
                'p25': float(np.percentile(null_arr[:, i], 25)),
                'p50': float(np.percentile(null_arr[:, i], 50)),
                'p95': float(np.percentile(null_arr[:, i], 95)),
            }
        unique_baseline_stats[group] = baseline_stats
    return unique_baseline_stats


def run_parcel_analysis(X_tr, X_te, Y_tr, Y_te, parcel_labels, group_unique_rs, parcel_coords):
    """
    Orchestrate full parcellation-level analysis pipeline.

    Runs block permutation testing for encoding model significance, computes
    parcel-level unique variance via spin permutations, and generates null
    distribution statistics for both test types.

    Parameters
    ----------
    X_tr : np.ndarray, shape (n_tr_time, n_features)
    X_te : np.ndarray, shape (n_te_time, n_features)
    Y_tr : np.ndarray, shape (n_tr_time, n_voxels)
    Y_te : np.ndarray, shape (n_te_time, n_voxels)
    parcel_labels : np.ndarray, shape (n_voxels,), dtype int
    group_unique_rs : dict
        {group_name: np.ndarray shape (n_voxels,)}
    parcel_coords : pd.DataFrame
        Columns: parcel_id, x, y, z, hemisphere.

    Returns
    -------
    results : dict with keys:
        'parcel_encoding_r': {parcel_id: float}
        'parcel_encoding_pvals': {parcel_id: float}
        'parcel_encoding_baseline': {parcel_id: {'mean': float, 'std': float, 'p25': float, 'p50': float, 'p95': float}}
        'parcel_unique_r': {group: {parcel_id: float}}
        'parcel_unique_pvals': {group: {parcel_id: float}}
        'parcel_unique_r_baseline': {group: {parcel_id: {'mean': float, 'std': float, 'p25': float, 'p50': float, 'p95': float}}}
    """
    print("  Running block permutation test for encoding R...")
    obs_encoding_r, encoding_fdr_p, null_encoding_r, parcel_ids = block_permutation_test(
        X_tr, X_te, Y_tr, Y_te, parcel_labels
    )
    encoding_baseline = _compute_baseline_stats(null_encoding_r, parcel_ids)

    print("  Averaging unique R to parcels...")
    obs_unique_parcel_r = {}
    for group, voxel_r in group_unique_rs.items():
        obs_unique_parcel_r[group] = average_within_parcels(voxel_r, parcel_labels)

    print("  Running spin permutation test for unique R...")
    obs_unique_r, unique_fdr_p, null_unique_r_dict, group_parcel_ids = spin_permutation_test(
        obs_unique_parcel_r, parcel_coords
    )
    unique_baseline = _compute_unique_r_baseline_stats(null_unique_r_dict, group_parcel_ids)

    return {
        'parcel_encoding_r': obs_encoding_r,
        'parcel_encoding_pvals': encoding_fdr_p,
        'parcel_encoding_baseline': encoding_baseline,
        'parcel_unique_r': obs_unique_r,
        'parcel_unique_pvals': unique_fdr_p,
        'parcel_unique_r_baseline': unique_baseline,
    }


def _prepare_spin_coords(parcel_coords):
    """
    Convert parcel coordinate DataFrame to format expected by netneurotools.

    Produces coordinate and hemisphere arrays sorted by parcel ID for use in
    surface-based spin permutation testing.

    Parameters
    ----------
    parcel_coords : pd.DataFrame
        Columns: parcel_id (int), x, y, z (float), hemisphere ('L' or 'R').

    Returns
    -------
    coords_all : np.ndarray, shape (n_parcels, 3)
    hemiid : np.ndarray, shape (n_parcels,), dtype int
        0 for left hemisphere parcels, 1 for right hemisphere parcels.
    """
    df = parcel_coords.sort_values('parcel_id').reset_index(drop=True)
    coords_all = df[['x', 'y', 'z']].values.astype(float)
    hemiid = (df['hemisphere'] == 'R').astype(int).values
    return coords_all, hemiid