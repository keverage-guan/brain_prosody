"""
main.py

Main entry point for neuroimaging analysis pipeline. Orchestrates multiple analysis
tasks including SRM denoising, encoding models, parcellation-based analysis, and
tone/prosodic contrast decoding across fMRI stories.
"""
import argparse
import json
import numpy as np
import os
import pickle
import pandas as pd
from sklearn.linear_model import LinearRegression
from brainiak.funcalign.srm import SRM
from tqdm import tqdm

from constants import STORIES, CV_STORIES, TEST_STORY, FEATURES, RESULTS_DIR
from utils import (get_subjects, get_lang_mask, load_brain_data, load_features,
                   lag_stack, get_ref_img, load_tone_labels,
                   load_prosodic_contrast_labels, CONTOUR_PAIRS)
from models import (
    fit_srm_cv,
    get_pca_features,
    run_ridge_encoding,
    run_variance_partitioning,
    residualize_brain_data,
    run_srm_dim_encoding,
    run_tone_decoding,
)
from parcellation import fetch_schaefer, load_parcel_labels, run_parcel_analysis


def save_json(path, data):
    """Save a dict to JSON, casting any integer keys to strings."""
    def _stringify_keys(d):
        if isinstance(d, dict):
            return {str(k): _stringify_keys(v) for k, v in d.items()}
        return d

    with open(path, "w") as f:
        json.dump(_stringify_keys(data), f)


def main():
    """Run the neuroimaging analysis pipeline for specified task."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str,
                        choices=['srm', 'encoding', 'parcellation', 'srm_encoding', 'tone_decoding', 'prosodic_contrast'],
                        required=True)
    parser.add_argument('--k', type=int, default=None,
                    help="Number of SRM components. "
                         "For srm/srm_encoding: defaults to 10 if not set. "
                         "For tone_decoding: 0 or omit for voxel space; "
                         "positive value projects through SRM first.")
    parser.add_argument('--n_sub', type=int, default=10, help="Number of subjects")
    parser.add_argument('--residualize', action='store_true',
                        help="Regress acoustic features out of the BRAIN data (train-fit only)")
    parser.add_argument('--schaefer_data_dir', type=str, default=None,
                        help="Directory to cache the Schaefer-400 atlas download "
                             "(default: nilearn's default cache)")
    parser.add_argument('--n_rois', type=int, default=100,
                        choices=[100, 200, 300, 400, 500, 600, 800, 1000],
                        help="Schaefer parcellation resolution (default: 100)")
    parser.add_argument('--pooled', action='store_true',
                    help="Pool all matched-contour pairs into one accent-vs-boundary "
                         "contrast (default: three separate per-contour contrasts)")
    args = parser.parse_args()

    res_suffix = "_resid" if args.residualize else ""

    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR, exist_ok=True)

    subjects = get_subjects(args.n_sub)
    mask = get_lang_mask()

    print(f"Loading data for {len(subjects)} subjects...")
    ref_img = get_ref_img()
    data_dict = {s: [load_brain_data(sub, s, mask) for sub in subjects] for s in STORIES}
    feat_dict = {s: load_features(s)[0] for s in STORIES}
    feat_cols = load_features(STORIES[0])[1]

    col_to_idx = {name: i for i, name in enumerate(feat_cols)}
    ac_idxs = [col_to_idx[f] for f in FEATURES['acoustic'] if f in col_to_idx]

    # Load and optionally denoise brain data via SRM reconstruction.
    if args.k is not None and args.k > 0:
        print(f"Denoising brain data via SRM reconstruction (k={args.k})...")
        train_data_srm = [
            np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1)
            for i in range(len(subjects))
        ]
        srm_denoise = SRM(n_iter=10, features=args.k)
        srm_denoise.fit(train_data_srm)

        for s in STORIES:
            for i in range(len(subjects)):
                W = srm_denoise.w_[i]
                data_dict[s][i] = W @ (W.T @ data_dict[s][i])

        space_tag = f"_srm_k{args.k}"
        print(f"  Denoising complete. Downstream tasks run in voxel space on reconstructed data.")
    else:
        space_tag = "_voxel"

    task_dir = os.path.join(RESULTS_DIR, args.task)
    os.makedirs(task_dir, exist_ok=True)

    if args.task == 'srm':
        k = args.k if args.k is not None else 10
        print(f"Running SRM cross-validation (k={k})...")
        train_stories = CV_STORIES[:2]
        val_story = CV_STORIES[2]

        train_data = [np.concatenate([data_dict[s][i] for s in train_stories], axis=1)
                      for i in range(len(subjects))]
        val_data = [data_dict[val_story][i] for i in range(len(subjects))]

        if args.residualize:
            print("Residualizing brain data per subject (Acoustic -> Brain)...")
            X_ac_train = np.concatenate([feat_dict[s][:, ac_idxs] for s in train_stories], axis=0)
            X_ac_val = feat_dict[val_story][:, ac_idxs]

            for i in tqdm(range(len(subjects)), desc="Residualizing subjects"):
                train_data[i], val_data[i] = residualize_brain_data(
                    train_data[i].T, X_ac_train, val_data[i].T, X_ac_val
                )
                train_data[i] = train_data[i].T
                val_data[i] = val_data[i].T

        score = fit_srm_cv(train_data, val_data, k)
        print(f"SRM Result (k={k}){res_suffix}: Mean ISC = {score:.4f}")
        np.save(f"{task_dir}/results_srm_k{k}{res_suffix}.npy", score)

    elif args.task == 'encoding':
        print("Generating PCA features...")
        feat_pca, pca_models = get_pca_features(feat_dict, CV_STORIES, FEATURES, feat_cols)

        lags = [2, 3, 4, 5, 6, 7, 8, 9, 10]
        lagged_group_indices = {}
        curr_idx = 0

        for group, (pca_obj, _) in pca_models.items():
            n_comp = pca_obj.n_components_
            indices = list(range(curr_idx * len(lags), (curr_idx + n_comp) * len(lags)))
            lagged_group_indices[group] = indices
            curr_idx += n_comp

        X_train = np.concatenate([lag_stack(feat_pca[s], lags=lags) for s in CV_STORIES], axis=0)
        X_test = lag_stack(feat_pca[TEST_STORY], lags=lags)

        # Residualize individual subject data FIRST, before aggregating or encoding
        if args.residualize:
            print("Residualizing brain data per subject (Acoustic -> Brain)...")
            ac_group_indices = lagged_group_indices['acoustic']
            X_ac_train = X_train[:, ac_group_indices]
            X_ac_test = X_test[:, ac_group_indices]
            
            for i in tqdm(range(len(subjects)), desc="Residualizing subjects"):
                for s in CV_STORIES:
                    # Get acoustic features for this story, lagged to match X_train
                    story_ac = feat_dict[s][:, ac_idxs]
                    story_ac_lag = lag_stack(story_ac, lags=lags)
                    
                    # Residualize this subject's data for this story
                    data_dict[s][i], _ = residualize_brain_data(
                        data_dict[s][i].T, story_ac_lag,
                        data_dict[s][i].T, story_ac_lag
                    )
                    data_dict[s][i] = data_dict[s][i].T
                
                # Also residualize test story
                test_ac = feat_dict[TEST_STORY][:, ac_idxs]
                test_ac_lag = lag_stack(test_ac, lags=lags)
                data_dict[TEST_STORY][i], _ = residualize_brain_data(
                    data_dict[TEST_STORY][i].T, test_ac_lag,
                    data_dict[TEST_STORY][i].T, test_ac_lag
                )
                data_dict[TEST_STORY][i] = data_dict[TEST_STORY][i].T

        Y_train = np.concatenate([np.stack(data_dict[s]).mean(axis=0) for s in CV_STORIES], axis=1).T
        Y_test = np.stack(data_dict[TEST_STORY]).mean(axis=0).T

        print(f"Running ridge encoding on individual subjects ({Y_train.shape[1]} voxels)...")
        subject_r_vals = {}
        for i, subject in tqdm(enumerate(subjects), total=len(subjects), desc="Ridge encoding subjects"):
            Y_train_sub = np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1).T
            Y_test_sub = data_dict[TEST_STORY][i].T
            r_vals_sub, _ = run_ridge_encoding(X_train, X_test, Y_train_sub, Y_test_sub)
            subject_r_vals[i] = r_vals_sub

        r_vals = np.mean([subject_r_vals[i] for i in range(len(subjects))], axis=0)
        np.save(f"{task_dir}/results_encoding{space_tag}{res_suffix}.npy", r_vals)

        print("Running variance partitioning in voxel space...")
        group_unique_rs = run_variance_partitioning(X_train, X_test, Y_train, Y_test, lagged_group_indices)
        np.save(f"{task_dir}/group_unique{space_tag}{res_suffix}.npy", group_unique_rs)

        with open(f"{task_dir}/pca_models{res_suffix}.pkl", "wb") as f:
            pickle.dump(pca_models, f)

        print(f"Encoding task complete. Results saved in {task_dir}")

    elif args.task == 'parcellation':
        nii_path, parcel_coords = fetch_schaefer(
            n_rois=args.n_rois,
            data_dir=args.schaefer_data_dir
        )

        print("Loading parcellation labels...")
        parcel_labels = load_parcel_labels(nii_path, mask, ref_img=ref_img)

        print("Reconstructing PCA features and lag-stacked feature matrices...")
        feat_pca, pca_models = get_pca_features(feat_dict, CV_STORIES, FEATURES, feat_cols)

        lags = [2, 3, 4, 5, 6, 7]
        lagged_group_indices = {}
        curr_idx = 0
        for group, (pca_obj, _) in pca_models.items():
            n_comp = pca_obj.n_components_
            indices = list(range(curr_idx * len(lags), (curr_idx + n_comp) * len(lags)))
            lagged_group_indices[group] = indices
            curr_idx += n_comp

        X_train = np.concatenate([lag_stack(feat_pca[s], lags=lags) for s in CV_STORIES], axis=0)
        X_test = lag_stack(feat_pca[TEST_STORY], lags=lags)

        Y_train = np.concatenate([np.stack(data_dict[s]).mean(axis=0) for s in CV_STORIES], axis=1).T
        Y_test = np.stack(data_dict[TEST_STORY]).mean(axis=0).T

        if args.residualize:
            print("Residualizing brain data (Acoustic -> Brain)...")
            ac_group_indices = lagged_group_indices['acoustic']
            X_ac_train = X_train[:, ac_group_indices]
            X_ac_test  = X_test[:, ac_group_indices]
            Y_train, Y_test = residualize_brain_data(Y_train, X_ac_train, Y_test, X_ac_test)

        print("Running ridge encoding on individual subjects...")
        subject_r_vals = {}
        for i, subject in tqdm(enumerate(subjects), total=len(subjects), desc="Ridge encoding subjects"):
            Y_train_sub = np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1).T
            Y_test_sub = data_dict[TEST_STORY][i].T
            r_vals_sub, _ = run_ridge_encoding(X_train, X_test, Y_train_sub, Y_test_sub)
            subject_r_vals[i] = r_vals_sub

        r_vals = np.mean([subject_r_vals[i] for i in range(len(subjects))], axis=0)

        unique_r_path = f"{RESULTS_DIR}/encoding/group_unique{space_tag}{res_suffix}.npy"
        print(f"Loading voxel unique R from {unique_r_path}...")
        if not os.path.exists(unique_r_path):
            raise FileNotFoundError(
                f"{unique_r_path} not found — run --task encoding first "
                f"with {'--k ' + str(args.k) if args.k else 'no --k flag'}."
            )
        group_unique_rs = np.load(unique_r_path, allow_pickle=True).item()

        print("Running parcellation analysis...")
        results = run_parcel_analysis(
            X_train, X_test, Y_train, Y_test,
            parcel_labels, group_unique_rs, parcel_coords
        )

        res_tag = f"_s{args.n_rois}{space_tag}{res_suffix}"

        save_json(f"{task_dir}/parcel_encoding_r{res_tag}.json",           results['parcel_encoding_r'])
        save_json(f"{task_dir}/parcel_encoding_pvals{res_tag}.json",       results['parcel_encoding_pvals'])
        save_json(f"{task_dir}/parcel_encoding_baseline{res_tag}.json",    results['parcel_encoding_baseline'])
        save_json(f"{task_dir}/parcel_unique_r{res_tag}.json",             results['parcel_unique_r'])
        save_json(f"{task_dir}/parcel_unique_pvals{res_tag}.json",         results['parcel_unique_pvals'])
        save_json(f"{task_dir}/parcel_unique_r_baseline{res_tag}.json",    results['parcel_unique_r_baseline'])
        print(f"Parcellation task complete. Results saved in {task_dir}")

    elif args.task == 'srm_encoding':
        print(f"Fitting SRM (k={args.k}) on all CV stories for dimension characterization...")

        train_data = [
            np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1)
            for i in range(len(subjects))
        ]
        srm = SRM(n_iter=10, features=args.k)
        srm.fit(train_data)

        # Project each subject's data to SRM shared response space.
        Y_train_srm_list = [
            (srm.w_[i].T @ train_data[i]).T
            for i in range(len(subjects))
        ]
        test_data = [data_dict[TEST_STORY][i] for i in range(len(subjects))]
        projected_test = srm.transform(test_data)
        Y_test_srm_list = [projected_test[i].T for i in range(len(subjects))]

        print("Generating PCA features...")
        feat_pca, pca_models = get_pca_features(feat_dict, CV_STORIES, FEATURES, feat_cols)

        lags = [2, 3, 4, 5, 6, 7, 8, 9, 10]
        lagged_group_indices = {}
        curr_idx = 0
        for group, (pca_obj, _) in pca_models.items():
            n_comp = pca_obj.n_components_
            indices = list(range(curr_idx * len(lags), (curr_idx + n_comp) * len(lags)))
            lagged_group_indices[group] = indices
            curr_idx += n_comp

        X_train = np.concatenate([lag_stack(feat_pca[s], lags=lags) for s in CV_STORIES], axis=0)
        X_test  = lag_stack(feat_pca[TEST_STORY], lags=lags)

        if args.residualize:
            print("Residualizing acoustic features from SRM shared responses...")
            ac_idxs_lag = lagged_group_indices['acoustic']
            Y_train_srm_list, Y_test_srm_list = zip(*[
                residualize_brain_data(
                    Y_train_srm_list[i], X_train[:, ac_idxs_lag],
                    Y_test_srm_list[i],  X_test[:, ac_idxs_lag],
                )
                for i in range(len(subjects))
            ])

        print(f"Running SRM dimension encoding (k={args.k})...")
        r_matrix, p_matrix, p_fdr, r_baseline, groups = run_srm_dim_encoding(
            X_train, X_test,
            list(Y_train_srm_list), list(Y_test_srm_list),
            lagged_group_indices,
        )

        tag = f"_k{args.k}{res_suffix}"
        np.save(f"{task_dir}/srm_dim_r{tag}.npy",          r_matrix)
        np.save(f"{task_dir}/srm_dim_r_baseline{tag}.npy", r_baseline)
        np.save(f"{task_dir}/srm_dim_p{tag}.npy",          p_matrix)
        np.save(f"{task_dir}/srm_dim_pfdr{tag}.npy",       p_fdr)
        save_json(f"{task_dir}/srm_dim_groups{tag}.json", {i: g for i, g in enumerate(groups)})

        print(f"\nSRM dimension characterization (k={args.k}):")
        for dim in range(args.k):
            sig_groups = [groups[gi] for gi in range(len(groups)) if p_fdr[gi, dim] < 0.05]
            best = int(np.argmax(r_matrix[:, dim]))
            print(f"Dim {dim:>2}  best={groups[best]} (R={r_matrix[best, dim]:.3f})  significant: {sig_groups if sig_groups else 'none'}")

        print(f"\nSRM encoding task complete. Results saved in {task_dir}")

    elif args.task == 'tone_decoding':
        use_srm = args.k is not None and args.k > 0
        space_tag = f"_srm_k{args.k}" if use_srm else "_voxel"
        tag = f"{space_tag}{res_suffix}"

        print("Loading tone labels...")
        Y_train_tone = np.concatenate(
            [load_tone_labels(s)[0] for s in CV_STORIES], axis=0
        )
        Y_test_tone, tone_names = load_tone_labels(TEST_STORY)
        print(f"  Tones: {tone_names}")
        print(f"  Train TRs: {Y_train_tone.shape[0]}  |  Test TRs: {Y_test_tone.shape[0]}")

        # Build brain feature matrix, either in SRM space or voxel space.
        if use_srm:
            k = args.k
            print(f"Fitting SRM (k={k}) on CV stories for projection...")
            train_data = [
                np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1)
                for i in range(len(subjects))
            ]
            srm = SRM(n_iter=10, features=k)
            srm.fit(train_data)

            X_train = srm.s_.T

            test_data = [data_dict[TEST_STORY][i] for i in range(len(subjects))]
            projected_test = srm.transform(test_data)
            X_test = np.stack(projected_test).mean(axis=0).T

            print(f"  SRM space — X_train: {X_train.shape}  X_test: {X_test.shape}")
        else:
            X_train = np.concatenate(
                [np.stack(data_dict[s]).mean(axis=0).T for s in CV_STORIES], axis=0
            )
            X_test = np.stack(data_dict[TEST_STORY]).mean(axis=0).T

            print(f"  Voxel space — X_train: {X_train.shape}  X_test: {X_test.shape}")

        if args.residualize:
            print("Residualizing acoustic features from brain data...")
            feat_pca, _ = get_pca_features(feat_dict, CV_STORIES, FEATURES, feat_cols)
            lags = [2, 3, 4, 5, 6, 7, 8, 9, 10]
            col_to_idx_feat = {name: i for i, name in enumerate(feat_cols)}
            ac_feat_idxs = [col_to_idx_feat[f] for f in FEATURES['acoustic'] if f in col_to_idx_feat]
            X_ac_train = np.concatenate(
                [lag_stack(feat_dict[s][:, ac_feat_idxs], lags=lags) for s in CV_STORIES], axis=0
            )
            X_ac_test = lag_stack(feat_dict[TEST_STORY][:, ac_feat_idxs], lags=lags)
            X_train, X_test = residualize_brain_data(X_train, X_ac_train, X_test, X_ac_test)

        print(f"\nRunning tone decoding ({len(tone_names)} tones)...")
        results = run_tone_decoding(
            X_train, X_test,
            Y_train_tone, Y_test_tone,
            tone_names,
        )

        np.save(f"{task_dir}/tone_auroc{tag}.npy",          results['auroc'])
        np.save(f"{task_dir}/tone_avg_precision{tag}.npy", results['avg_precision'])
        np.save(f"{task_dir}/tone_baseline{tag}.npy",       results['baseline_auroc'])
        np.save(f"{task_dir}/tone_prevalence{tag}.npy",     results['prevalence'])
        np.save(f"{task_dir}/tone_pvals{tag}.npy",          results['p_vals'])
        np.save(f"{task_dir}/tone_pfdr{tag}.npy",           results['p_fdr'])
        np.save(f"{task_dir}/tone_perm_auroc{tag}.npy",     results['perm_auroc'])
        save_json(f"{task_dir}/tone_names{tag}.json",
                  {i: n for i, n in enumerate(tone_names)})

        print(f"{'Tone':<18} {'AUROC':>6} {'AUPRC':>6} {'Baseline':>8} {'Prev':>6} {'p_fdr':>8} {'sig':>4}")
        print("-" * 82)
        for ti, tone in enumerate(tone_names):
            sig = "*" if results['p_fdr'][ti] < 0.05 else ""
            print(
                f"{tone:<18} "
                f"{results['auroc'][ti]:>6.3f} "
                f"{results['avg_precision'][ti]:>6.3f} "
                f"{results['baseline_auroc'][ti]:>8.3f} "
                f"{results['prevalence'][ti]:>6.3f} "
                f"{results['p_fdr'][ti]:>8.4f} "
                f"{sig:>4}"
            )

        print(f"\nTone decoding complete. Results saved in {task_dir}")

    elif args.task == 'prosodic_contrast':
        use_srm = args.k is not None and args.k > 0
        space_tag = f"_srm_k{args.k}" if use_srm else "_voxel"
        pool_tag  = "_pooled" if args.pooled else ""
        tag = f"{pool_tag}{space_tag}{res_suffix}"

        # Build full brain matrices before selecting TRs for contrasts.
        if use_srm:
            k = args.k
            print(f"Fitting SRM (k={k}) on CV stories...")
            train_data_concat = [
                np.concatenate([data_dict[s][i] for s in CV_STORIES], axis=1)
                for i in range(len(subjects))
            ]
            srm = SRM(n_iter=10, features=k)
            srm.fit(train_data_concat)

            story_lengths = [data_dict[s][0].shape[1] for s in CV_STORIES]
            splits = np.cumsum([0] + story_lengths)
            brain_train_by_story = {
                s: srm.s_[:, splits[i]:splits[i + 1]].T
                for i, s in enumerate(CV_STORIES)
            }

            projected_test = srm.transform([data_dict[TEST_STORY][i]
                                            for i in range(len(subjects))])
            brain_test_full = np.stack(projected_test).mean(axis=0).T
            print(f"  SRM space: {brain_test_full.shape[1]} dimensions")
        else:
            brain_train_by_story = {
                s: np.stack(data_dict[s]).mean(axis=0).T
                for s in CV_STORIES
            }
            brain_test_full = np.stack(data_dict[TEST_STORY]).mean(axis=0).T
            print(f"  Voxel space: {brain_test_full.shape[1]} voxels")

        print("Loading prosodic contrast labels...")
        contrasts_by_story = {s: load_prosodic_contrast_labels(s) for s in STORIES}

        test_contrasts = contrasts_by_story[TEST_STORY]
        contrast_names = [c['name'] for c in test_contrasts]
        print(f"Contrasts: {contrast_names}")

        for s in CV_STORIES:
            assert [c['name'] for c in contrasts_by_story[s]] == contrast_names, \
                f"Contrast mismatch for story {s}"

        # Helper function to build acoustic features for residualization.
        def build_ac_features(story_list):
            lags = [2, 3, 4, 5, 6, 7, 8, 9, 10]
            return (
                np.concatenate(
                    [lag_stack(feat_dict[s][:, ac_idxs], lags=lags) for s in story_list],
                    axis=0,
                ),
                lag_stack(feat_dict[TEST_STORY][:, ac_idxs], lags=lags),
            )

        if args.pooled:
            print("\nPooling all contour pairs into a single accent-vs-boundary contrast...")

            X_tr_parts, y_tr_parts = [], []
            train_story_lengths = [data_dict[s][0].shape[1] for s in CV_STORIES]
            splits = np.cumsum([0] + train_story_lengths)

            for s in CV_STORIES:
                pooled_mask   = np.zeros(brain_train_by_story[s].shape[0], dtype=bool)
                pooled_labels = []
                for c in contrasts_by_story[s]:
                    pooled_mask |= c['mask']
                    pooled_labels.append(c['labels'])
                X_tr_parts.append(brain_train_by_story[s][pooled_mask])
                y_tr_parts.append(np.concatenate(pooled_labels))

            X_train_c = np.concatenate(X_tr_parts, axis=0)
            y_train_c = np.concatenate(y_tr_parts, axis=0)

            pooled_test_mask  = np.zeros(brain_test_full.shape[0], dtype=bool)
            pooled_test_labels = []
            for c in test_contrasts:
                pooled_test_mask |= c['mask']
                pooled_test_labels.append(c['labels'])
            X_test_c = brain_test_full[pooled_test_mask]
            y_test_c = np.concatenate(pooled_test_labels)

            print(f"  Train TRs: {X_train_c.shape[0]}  "
                  f"(accent={int((y_train_c==0).sum())}  "
                  f"boundary={int((y_train_c==1).sum())})")
            print(f"  Test  TRs: {X_test_c.shape[0]}  "
                  f"(accent={int((y_test_c==0).sum())}  "
                  f"boundary={int((y_test_c==1).sum())})")

            if args.residualize:
                X_ac_full_train, X_ac_full_test = build_ac_features(CV_STORIES)
                ac_tr_parts = []
                for i, s in enumerate(CV_STORIES):
                    story_pooled = np.zeros(train_story_lengths[i], dtype=bool)
                    for c in contrasts_by_story[s]:
                        story_pooled |= c['mask']
                    ac_tr_parts.append(
                        X_ac_full_train[splits[i]:splits[i + 1]][story_pooled]
                    )
                X_train_c, X_test_c = residualize_brain_data(
                    X_train_c, np.concatenate(ac_tr_parts, axis=0),
                    X_test_c,  X_ac_full_test[pooled_test_mask],
                )

            results = run_tone_decoding(
                X_train_c, X_test_c,
                y_train_c[:, None], y_test_c[:, None],
                ['accent_vs_boundary_pooled'],
            )

            contrast_names_out = ['accent_vs_boundary_pooled']
            all_auroc      = [results['auroc'][0]]
            all_precision  = [results['avg_precision'][0]]
            all_recall = [results['recall'][0]]
            all_baseline   = [results['baseline_auroc'][0]]
            all_prevalence = [results['prevalence'][0]]
            all_pvals      = [results['p_vals'][0]]
            all_pfdr       = [results['p_fdr'][0]]
            all_perm_auroc = [results['perm_auroc'][0]]
            all_counts     = [{'name': 'accent_vs_boundary_pooled',
                               'train': {'accent': int((y_train_c==0).sum()),
                                         'boundary': int((y_train_c==1).sum())},
                               'test':  {'accent': int((y_test_c==0).sum()),
                                         'boundary': int((y_test_c==1).sum())}}]

        else:
            # Run contrasts separately instead of pooled.
            contrast_names_out = []
            all_auroc, all_precision, all_recall = [], [], []
            all_baseline, all_prevalence         = [], []
            all_pvals, all_pfdr, all_perm_auroc  = [], [], []
            all_counts = []

            train_story_lengths = [data_dict[s][0].shape[1] for s in CV_STORIES]
            splits = np.cumsum([0] + train_story_lengths)

            for ci, contrast_name in enumerate(contrast_names):
                print(f"\n--- Contrast: {contrast_name} ---")

                X_tr_parts, y_tr_parts = [], []
                for s in CV_STORIES:
                    c = contrasts_by_story[s][ci]
                    if c['mask'].sum() == 0:
                        continue
                    X_tr_parts.append(brain_train_by_story[s][c['mask']])
                    y_tr_parts.append(c['labels'])

                if not X_tr_parts:
                    print(f"  WARNING: no training TRs for {contrast_name}, skipping.")
                    continue

                X_train_c = np.concatenate(X_tr_parts, axis=0)
                y_train_c = np.concatenate(y_tr_parts, axis=0)

                c_test   = test_contrasts[ci]
                X_test_c = brain_test_full[c_test['mask']]
                y_test_c = c_test['labels']

                train_counts = {'accent':   int((y_train_c == 0).sum()),
                                'boundary': int((y_train_c == 1).sum())}
                test_counts  = {'accent':   int((y_test_c == 0).sum()),
                                'boundary': int((y_test_c == 1).sum())}
                print(f"  Train — accent: {train_counts['accent']}  "
                      f"boundary: {train_counts['boundary']}")
                print(f"  Test  — accent: {test_counts['accent']}  "
                      f"boundary: {test_counts['boundary']}")
                all_counts.append({'name': contrast_name,
                                   'train': train_counts, 'test': test_counts})

                if X_test_c.shape[0] < 10:
                    print(f"  WARNING: only {X_test_c.shape[0]} test TRs — results unreliable.")

                if args.residualize:
                    X_ac_full_train, X_ac_full_test = build_ac_features(CV_STORIES)
                    ac_tr_parts = []
                    for i, s in enumerate(CV_STORIES):
                        ac_tr_parts.append(
                            X_ac_full_train[splits[i]:splits[i + 1]][contrasts_by_story[s][ci]['mask']]
                        )
                    X_train_c, X_test_c = residualize_brain_data(
                        X_train_c, np.concatenate(ac_tr_parts, axis=0),
                        X_test_c,  X_ac_full_test[c_test['mask']],
                    )

                results = run_tone_decoding(
                    X_train_c, X_test_c,
                    y_train_c[:, None], y_test_c[:, None],
                    [contrast_name],
                )

                contrast_names_out.append(contrast_name)
                all_auroc.append(results['auroc'][0])
                all_precision.append(results['avg_precision'][0])
                all_recall.append(results['recall'][0])
                all_baseline.append(results['baseline_auroc'][0])
                all_prevalence.append(results['prevalence'][0])
                all_pvals.append(results['p_vals'][0])
                all_pfdr.append(results['p_fdr'][0])
                all_perm_auroc.append(results['perm_auroc'][0])

        np.save(f"{task_dir}/prosodic_contrast_auroc{tag}.npy",      np.array(all_auroc))
        np.save(f"{task_dir}/prosodic_contrast_precision{tag}.npy",  np.array(all_precision))
        np.save(f"{task_dir}/prosodic_contrast_recall{tag}.npy",     np.array(all_recall))
        np.save(f"{task_dir}/prosodic_contrast_baseline{tag}.npy",   np.array(all_baseline))
        np.save(f"{task_dir}/prosodic_contrast_prevalence{tag}.npy", np.array(all_prevalence))
        np.save(f"{task_dir}/prosodic_contrast_pvals{tag}.npy",      np.array(all_pvals))
        np.save(f"{task_dir}/prosodic_contrast_pfdr{tag}.npy",       np.array(all_pfdr))
        np.save(f"{task_dir}/prosodic_contrast_perm{tag}.npy",       np.array(all_perm_auroc))
        save_json(f"{task_dir}/prosodic_contrast_names{tag}.json",
                  {i: n for i, n in enumerate(contrast_names_out)})
        save_json(f"{task_dir}/prosodic_contrast_counts{tag}.json",  all_counts)

        print(f"\n{'Contrast':<28} {'AUROC':>6} {'Base':>6} {'Prec':>6} "
              f"{'Rec':>6} {'p_raw':>8} {'p_fdr':>8} {'sig':>4}")
        print("-" * 78)
        for i, name in enumerate(contrast_names_out):
            sig = "*" if all_pfdr[i] < 0.05 else ""
            print(f"{name:<28} {all_auroc[i]:>6.3f} {all_baseline[i]:>6.3f} "
                  f"{all_precision[i]:>6.3f} {all_recall[i]:>6.3f} "
                  f"{all_pvals[i]:>8.4f} {all_pfdr[i]:>8.4f} {sig:>4}")

        print(f"\nProsodic contrast decoding complete. Results saved in {task_dir}")


if __name__ == "__main__":
    main()