"""
models.py
Encoding and decoding models for neuroimaging analysis, including SRM-based
dimension characterization, Ridge encoding, variance partitioning, and tone decoding.
"""

import numpy as np
from brainiak.funcalign.srm import SRM
from brainiak.isc import isc
from sklearn.linear_model import RidgeCV, LinearRegression, LogisticRegressionCV
from sklearn.decomposition import PCA
from sklearn.metrics import (roc_auc_score, average_precision_score, 
                             precision_score, recall_score)
from scipy.stats import zscore
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm


def pearsonr_matrix(A, B):
    """Vectorized Pearson R between paired columns of A and B."""
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    num = (A * B).sum(axis=0)
    denom = np.sqrt((A ** 2).sum(axis=0) * (B ** 2).sum(axis=0))
    return np.divide(num, denom, out=np.zeros_like(num), where=denom != 0)


def fit_srm_cv(train_data, val_data, k):
    """Fits SRM on training data and computes ISC on projected validation data."""
    srm = SRM(n_iter=10, features=k)
    srm.fit(train_data)
    projected = srm.transform(val_data)

    arr = np.stack(projected, axis=-1).transpose(1, 0, 2)
    isc_vals = isc(arr)
    return float(np.nanmean(isc_vals))


def run_ridge_encoding(X_tr, X_te, Y_tr, Y_te):
    """Fits Ridge regression and returns Pearson R and predictions for each voxel."""
    model = RidgeCV(alphas=[0.1, 1, 10, 100, 1000])
    model.fit(X_tr, Y_tr)
    Y_pred = model.predict(X_te)
    return pearsonr_matrix(Y_te, Y_pred), Y_pred


def run_variance_partitioning(X_train, X_test, Y_train, Y_test, lagged_indices):
    """Calculates unique R contribution by comparing full model vs reduced models."""
    full_r, _ = run_ridge_encoding(X_train, X_test, Y_train, Y_test)
    group_unique_r = {}

    for group, indices in lagged_indices.items():
        other_indices = [i for g, idxs in lagged_indices.items() if g != group for i in idxs]
        r_without, _ = run_ridge_encoding(
            X_train[:, other_indices], X_test[:, other_indices], Y_train, Y_test
        )
        # Unique contribution is the difference, clipped to non-negative values.
        unique_r = np.clip(full_r - r_without, 0, None)
        group_unique_r[group] = unique_r

    return group_unique_r


def get_pca_features(feat_dict, cv_stories, feature_groups, group_cols):
    """Performs grouped PCA and returns transformed data + fitted models."""
    pca_models = {}
    transformed = {}

    col_to_idx = {name: i for i, name in enumerate(group_cols)}

    for group, f_names in feature_groups.items():
        indices = [col_to_idx[f] for f in f_names if f in col_to_idx]

        # Pool data across cross-validation stories for fitting PCA on full variance.
        scaled_parts = []
        for s in cv_stories:
            data = feat_dict[s][:, indices]
            scaled_parts.append(np.nan_to_num(zscore(data, axis=0)))

        pooled = np.concatenate(scaled_parts, axis=0)

        pca = PCA(n_components=0.9, svd_solver='full')
        pca.fit(pooled)
        pca_models[group] = (pca, indices)

    # Transform all stories using the fitted PCA models.
    for story, data in feat_dict.items():
        parts = []
        for group, (pca, idx) in pca_models.items():
            z_data = np.nan_to_num(zscore(data[:, idx], axis=0))
            parts.append(pca.transform(z_data))
        transformed[story] = np.concatenate(parts, axis=1)

    return transformed, pca_models


def residualize_brain_data(Y_train, X_ac_train, Y_test, X_ac_test):
    """Regresses acoustic features out of brain data to remove acoustic variance."""
    model = LinearRegression().fit(X_ac_train, Y_train)
    Y_train_resid = Y_train - model.predict(X_ac_train)
    Y_test_resid = Y_test - model.predict(X_ac_test)
    return Y_train_resid, Y_test_resid


def run_srm_dim_encoding(
    X_train, X_test,
    Y_train_srm_list, Y_test_srm_list,
    lagged_group_indices,
    n_perm: int = 1000,
    random_state: int = 42,
):
    """
    Characterize which SRM shared dimensions each feature group predicts.
    Encoding is fit and evaluated per subject; R and permutation nulls are averaged
    across subjects before computing p-values, consistent with the encoding task.
    """
    rng = np.random.default_rng(random_state)
    groups = list(lagged_group_indices.keys())
    n_groups = len(groups)
    k = Y_train_srm_list[0].shape[1]
    n_te = X_test.shape[0]
    n_subjects = len(Y_train_srm_list)

    min_shift = 50
    shifts = rng.integers(min_shift, n_te - min_shift, size=n_perm)

    r_matrix_all  = np.zeros((n_subjects, n_groups, k))
    perm_r_all    = np.zeros((n_subjects, n_groups, n_perm, k))

    for si in tqdm(range(n_subjects), desc="SRM dim encoding subjects"):
        Y_train_srm = Y_train_srm_list[si]
        Y_test_srm  = Y_test_srm_list[si]

        for gi, group in enumerate(tqdm(groups, desc="  Groups", leave=False)):
            idxs = lagged_group_indices[group]
            Xtr = X_train[:, idxs]
            Xte = X_test[:, idxs]

            model = RidgeCV(alphas=[0.1, 1, 10, 100, 1000])
            model.fit(Xtr, Y_train_srm)
            Y_pred = model.predict(Xte)

            r_matrix_all[si, gi] = pearsonr_matrix(Y_test_srm, Y_pred)

            # Permutation testing using circular shifts to break temporal correlation.
            for pi, shift in enumerate(tqdm(shifts, desc=f"  Permutations ({group})", leave=False)):
                Xte_perm = np.roll(Xte, shift, axis=0)
                perm_r_all[si, gi, pi] = pearsonr_matrix(Y_test_srm, model.predict(Xte_perm))

    # Average across subjects before computing p-values.
    r_matrix = r_matrix_all.mean(axis=0)
    perm_r   = perm_r_all.mean(axis=0)

    p_matrix = (perm_r >= r_matrix[:, None, :]).mean(axis=1)

    _, flat_p_fdr, _, _ = multipletests(p_matrix.ravel(), method='fdr_bh')
    p_fdr = flat_p_fdr.reshape(n_groups, k)

    r_baseline = perm_r.mean(axis=1)

    return r_matrix, p_matrix, p_fdr, r_baseline, groups


def run_tone_decoding(
    X_train, X_test,
    Y_train, Y_test,
    tone_names,
    n_perm: int = 1000,
    random_state: int = 42,
):
    """Decodes tone presence from features using logistic regression with permutation testing."""
    rng = np.random.default_rng(random_state)
    n_tones = len(tone_names)
    n_te = X_test.shape[0]

    auroc = np.zeros(n_tones)
    avg_precision = np.zeros(n_tones)
    precision = np.zeros(n_tones)
    recall = np.zeros(n_tones)
    prevalence = np.zeros(n_tones)
    perm_auroc = np.zeros((n_tones, n_perm))

    min_shift = max(1, min(20, n_te // 4))
    shifts = rng.integers(min_shift, n_te - min_shift, size=n_perm)

    for ti, tone in enumerate(tqdm(tone_names, desc="Tone decoding")):
        y_train = Y_train[:, ti]
        y_test  = Y_test[:, ti]
        prevalence[ti] = y_test.mean()

        model = LogisticRegressionCV(
            Cs=[0.001, 0.01, 0.1, 1, 10],
            class_weight='balanced',
            cv=5,
            max_iter=1000,
            scoring='roc_auc',
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        # Get probabilities for AUROC and AUPRC metrics.
        y_prob = model.predict_proba(X_test)[:, 1]
        auroc[ti] = roc_auc_score(y_test, y_prob)
        avg_precision[ti] = average_precision_score(y_test, y_prob)

        # Get discrete predictions at 0.5 threshold for precision and recall.
        y_pred = model.predict(X_test)
        precision[ti] = precision_score(y_test, y_pred, zero_division=0)
        recall[ti] = recall_score(y_test, y_pred, zero_division=0)

        # Permutation testing using circular shifts to establish null distribution.
        for pi, shift in enumerate(tqdm(
            shifts, desc=f"  Permutations ({tone})", leave=False
        )):
            X_perm = np.roll(X_test, shift, axis=0)
            y_prob_perm = model.predict_proba(X_perm)[:, 1]
            perm_auroc[ti, pi] = roc_auc_score(y_test, y_prob_perm)

    p_vals = (perm_auroc >= auroc[:, None]).mean(axis=1)
    _, p_fdr, _, _ = multipletests(p_vals, method='fdr_bh')

    return {
        'auroc': auroc,
        'avg_precision': avg_precision,
        'precision': precision,
        'recall': recall,
        'baseline_auroc': perm_auroc.mean(axis=1),
        'prevalence': prevalence,
        'p_vals': p_vals,
        'p_fdr': p_fdr,
        'perm_auroc': perm_auroc,
    }