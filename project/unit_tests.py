# unit_tests.py
# Unit tests for models.py, parcellation.py, and utils.py.
# All tests use synthetic data with known properties.
#
# Run with: pytest unit_tests.py -v

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

import models
from models import (
    pearsonr_matrix,
    fit_srm_cv,
    run_ridge_encoding,
    run_variance_partitioning,
    get_pca_features,
    residualize_brain_data,
    run_srm_dim_encoding,
    run_tone_decoding,
)
from parcellation import (
    average_within_parcels,
    _prepare_spin_coords,
    _compute_baseline_stats,
    _compute_unique_r_baseline_stats,
    block_permutation_test,
)
from utils import lag_stack


RNG = np.random.default_rng(0)


def make_correlated_subjects(n_time, n_voxels, n_subjects, noise_sd=0.2, seed=0):
    """Generate subjects that share a common signal with additive noise."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((n_voxels, n_time))
    return [shared + noise_sd * rng.standard_normal((n_voxels, n_time))
            for _ in range(n_subjects)]


def make_independent_subjects(n_time, n_voxels, n_subjects, seed=0):
    """Generate subjects whose brain data are statistically independent."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n_voxels, n_time)) for _ in range(n_subjects)]


class TestPearsonrMatrix:
    """Tests for pearsonr_matrix."""

    def test_values_match_scipy(self):
        """Cross-check random matrices against scipy.stats.pearsonr."""
        from scipy.stats import pearsonr as scipy_pearsonr
        A = RNG.standard_normal((80, 5))
        B = RNG.standard_normal((80, 5))
        expected = np.array([scipy_pearsonr(A[:, i], B[:, i])[0]
                              for i in range(A.shape[1])])
        np.testing.assert_allclose(pearsonr_matrix(A, B), expected, atol=1e-10)

    def test_constant_column_returns_zero(self):
        """A constant column has zero std; result should be 0, not NaN."""
        A = np.ones((50, 3))
        B = RNG.standard_normal((50, 3))
        r = pearsonr_matrix(A, B)
        assert not np.any(np.isnan(r))
        np.testing.assert_array_equal(r, 0.0)


class TestFitSrmCv:
    """Tests for fit_srm_cv."""

    def test_high_isc_correlated_subjects(self):
        """Strongly correlated subjects should give ISC well above zero."""
        train = make_correlated_subjects(200, 40, 5, noise_sd=0.1)
        val   = make_correlated_subjects(80,  40, 5, noise_sd=0.1)
        assert fit_srm_cv(train, val, k=5) > 0.5

    def test_low_isc_independent_subjects(self):
        """Independently drawn subjects should give ISC near zero."""
        train = make_independent_subjects(200, 40, 5)
        val   = make_independent_subjects(80,  40, 5)
        assert fit_srm_cv(train, val, k=5) < 0.3


class TestRunRidgeEncoding:
    """Tests for run_ridge_encoding."""

    def test_perfect_linear_relationship(self):
        """Y = X @ w should be recovered almost perfectly (r ≈ 1)."""
        rng = np.random.default_rng(1)
        n_tr, n_te, n_feat, n_vox = 300, 100, 10, 20
        X_tr = rng.standard_normal((n_tr, n_feat))
        X_te = rng.standard_normal((n_te, n_feat))
        w    = rng.standard_normal((n_feat, n_vox))
        r, Y_pred = run_ridge_encoding(X_tr, X_te, X_tr @ w, X_te @ w)
        assert np.all(r > 0.98), f"min r = {r.min():.3f}"

    def test_output_shapes(self):
        """Outputs should be (n_vox,) and (n_te, n_vox)."""
        rng = np.random.default_rng(3)
        n_tr, n_te, n_feat, n_vox = 150, 50, 8, 25
        r, Y_pred = run_ridge_encoding(
            rng.standard_normal((n_tr, n_feat)), rng.standard_normal((n_te, n_feat)),
            rng.standard_normal((n_tr, n_vox)),  rng.standard_normal((n_te, n_vox)),
        )
        assert r.shape == (n_vox,)
        assert Y_pred.shape == (n_te, n_vox)


class TestResidualizeBrainData:
    """Tests for residualize_brain_data."""

    def test_residuals_uncorrelated_with_regressor(self):
        """Train residuals should be orthogonal to the regressor."""
        rng = np.random.default_rng(5)
        n_tr, n_te, n_ac, n_vox = 300, 100, 5, 20
        X_ac_tr = rng.standard_normal((n_tr, n_ac))
        X_ac_te = rng.standard_normal((n_te, n_ac))
        w = rng.standard_normal((n_ac, n_vox))
        Y_tr_r, _ = residualize_brain_data(
            X_ac_tr @ w + 0.1 * rng.standard_normal((n_tr, n_vox)), X_ac_tr,
            X_ac_te @ w + 0.1 * rng.standard_normal((n_te, n_vox)), X_ac_te,
        )

        # Each acoustic regressor column should have near-zero correlation with residuals.
        for i in range(n_ac):
            r = pearsonr_matrix(X_ac_tr[:, i:i+1].repeat(n_vox, axis=1), Y_tr_r)
            assert np.all(np.abs(r) < 1e-8), "Train residuals still correlated with regressor"

    def test_output_shapes(self):
        """Output shapes should match input shapes."""
        rng = np.random.default_rng(7)
        n_tr, n_te, n_ac, n_vox = 150, 60, 3, 8
        Y_tr_r, Y_te_r = residualize_brain_data(
            rng.standard_normal((n_tr, n_vox)), rng.standard_normal((n_tr, n_ac)),
            rng.standard_normal((n_te, n_vox)), rng.standard_normal((n_te, n_ac)),
        )
        assert Y_tr_r.shape == (n_tr, n_vox)
        assert Y_te_r.shape == (n_te, n_vox)


class TestRunVariancePartitioning:
    """Tests for run_variance_partitioning."""

    def _make_data(self, seed=8):
        """Build a dataset where group A carries signal and group B is pure noise."""
        rng = np.random.default_rng(seed)
        n_tr, n_te, n_vox = 300, 100, 15
        X_tr = rng.standard_normal((n_tr, 10))
        X_te = rng.standard_normal((n_te, 10))
        w = rng.standard_normal((5, n_vox))

        # Y is driven only by group A (dims 0-4); group B (dims 5-9) is pure noise.
        return (X_tr, X_te,
                X_tr[:, :5] @ w, X_te[:, :5] @ w,
                {'A': list(range(5)), 'B': list(range(5, 10))})

    def test_signal_group_dominates(self):
        """Group A (signal) should have substantially higher unique R than group B (noise)."""
        result = run_variance_partitioning(*self._make_data())
        assert np.mean(result['A']) > 0.5,  f"Group A: {np.mean(result['A']):.3f}"
        assert np.mean(result['B']) < 0.15, f"Group B: {np.mean(result['B']):.3f}"

    def test_unique_r_non_negative_and_correct_keys(self):
        """Unique R must be >= 0 and keys must match the input groups."""
        result = run_variance_partitioning(*self._make_data())
        assert set(result.keys()) == {'A', 'B'}
        for arr in result.values():
            assert np.all(arr >= 0)


class TestGetPcaFeatures:
    """Tests for get_pca_features."""

    def _make_feat_dict(self, seed=10):
        """Construct low-rank feature matrices to verify dimensionality reduction."""
        rng = np.random.default_rng(seed)
        fg   = {'acoustic': ['a1', 'a2', 'a3'], 'linguistic': ['l1', 'l2', 'l3', 'l4']}
        fcols = ['a1', 'a2', 'a3', 'l1', 'l2', 'l3', 'l4']

        def low_rank(n, k):
            """Return an (n, k) matrix with approximate rank 1."""
            s = rng.standard_normal((n, 1))
            return (s @ rng.standard_normal((1, k))
                    + 0.01 * rng.standard_normal((n, k))).astype(np.float32)

        feat_dict = {
            's1': np.concatenate([low_rank(120, 3), low_rank(120, 4)], axis=1),
            's2': np.concatenate([low_rank(100, 3), low_rank(100, 4)], axis=1),
            's3': np.concatenate([low_rank(90,  3), low_rank(90,  4)], axis=1),
        }
        return feat_dict, fg, fcols

    def test_feature_dimension_reduced_and_held_out_story_present(self):
        """PCA should reduce features; held-out story s3 must still be transformed."""
        feat_dict, fg, fc = self._make_feat_dict()
        transformed, _ = get_pca_features(feat_dict, ['s1', 's2'], fg, fc)
        assert 's3' in transformed
        for data in transformed.values():
            assert data.shape[1] < len(fc)

    def test_no_nan_in_output(self):
        """NaN injected into raw features should not propagate to transformed output."""
        feat_dict, fg, fc = self._make_feat_dict()
        feat_dict['s1'][5, 0] = np.nan
        transformed, _ = get_pca_features(feat_dict, ['s1', 's2'], fg, fc)
        for arr in transformed.values():
            assert not np.any(np.isnan(arr))


class TestRunToneDecoding:
    """Tests for run_tone_decoding."""

    @pytest.fixture(autouse=True)
    def single_job(self, monkeypatch):
        """Force single-threaded LogisticRegressionCV to keep tests deterministic."""
        from sklearn.linear_model import LogisticRegressionCV as _LRC
        monkeypatch.setattr(models, 'LogisticRegressionCV',
                            lambda **kw: _LRC(**{**kw, 'n_jobs': 1,
                                                 'use_legacy_attributes': False}))

    def _separable(self, seed=11):
        """Create two well-separated Gaussian classes for each split."""
        rng = np.random.default_rng(seed)
        X_tr = np.vstack([rng.standard_normal((100, 20)) - 2,
                           rng.standard_normal((100, 20)) + 2])
        X_te = np.vstack([rng.standard_normal((50, 20)) - 2,
                           rng.standard_normal((50, 20)) + 2])
        y_tr = np.array([0]*100 + [1]*100, dtype=np.float32)[:, None]
        y_te = np.array([0]*50  + [1]*50,  dtype=np.float32)[:, None]
        return X_tr, X_te, y_tr, y_te

    def test_separable_data_high_auroc_and_significant(self):
        """Perfectly separable data should yield AUROC > 0.95 and p < 0.05."""
        res = run_tone_decoding(*self._separable(), ['tone'], n_perm=100)
        assert res['auroc'][0] > 0.95, f"AUROC = {res['auroc'][0]:.3f}"
        assert res['p_vals'][0] < 0.05, f"p = {res['p_vals'][0]:.3f}"

    def test_output_keys_and_shapes(self):
        """All expected keys present; shapes correct for multiple tones."""
        rng = np.random.default_rng(13)
        n_tones, n_perm = 3, 10
        res = run_tone_decoding(
            rng.standard_normal((200, 10)), rng.standard_normal((80, 10)),
            rng.integers(0, 2, (200, n_tones)).astype(np.float32),
            rng.integers(0, 2, (80,  n_tones)).astype(np.float32),
            [f't{i}' for i in range(n_tones)], n_perm=n_perm,
        )
        for key in ('auroc', 'precision', 'recall', 'baseline_auroc',
                    'prevalence', 'p_vals', 'p_fdr', 'perm_auroc'):
            assert key in res
        assert res['auroc'].shape      == (n_tones,)
        assert res['perm_auroc'].shape == (n_tones, n_perm)


class TestRunSrmDimEncoding:
    """Tests for run_srm_dim_encoding."""

    def _make_data(self, n_tr=200, n_te=160, n_feat=10, k=4, n_sub=3, seed=17):
        """Build multi-subject data where signal lives in the first feature group."""
        rng = np.random.default_rng(seed)
        X_tr = rng.standard_normal((n_tr, n_feat))
        X_te = rng.standard_normal((n_te, n_feat))

        Y_tr_list = [(X_tr[:, :5] @ rng.standard_normal((5, k))
                      + 0.5 * rng.standard_normal((n_tr, k)))
                     for _ in range(n_sub)]

        # Dimension 0 of each subject's response is a direct copy of feature 0,
        # making it predictable and distinguishable from the noise group.
        for Y in Y_tr_list:
            Y[:, 0] = X_tr[:, 0] + 0.1 * rng.standard_normal(n_tr)
        Y_te_list = [rng.standard_normal((n_te, k)) for _ in range(n_sub)]
        for Y in Y_te_list:
            Y[:, 0] = X_te[:, 0] + 0.1 * rng.standard_normal(n_te)

        idx = {'sig': list(range(5)), 'noise': list(range(5, 10))}
        return X_tr, X_te, Y_tr_list, Y_te_list, k, idx

    def test_output_shapes(self):
        """All output arrays should be (n_groups, k)."""
        X_tr, X_te, Y_tr_l, Y_te_l, k, idx = self._make_data()
        r_mat, p_mat, p_fdr, r_base, groups = run_srm_dim_encoding(
            X_tr, X_te, Y_tr_l, Y_te_l, idx, n_perm=20)
        for arr in (r_mat, p_mat, p_fdr, r_base):
            assert arr.shape == (len(idx), k)

    def test_signal_group_outperforms_noise_on_dim0(self):
        """Signal group should achieve higher R than noise group on dimension 0."""
        X_tr, X_te, Y_tr_l, Y_te_l, k, idx = self._make_data()
        r_mat, _, _, _, groups = run_srm_dim_encoding(
            X_tr, X_te, Y_tr_l, Y_te_l, idx, n_perm=20)
        sig_r   = r_mat[groups.index('sig'),   0]
        noise_r = r_mat[groups.index('noise'), 0]
        assert sig_r > noise_r, f"sig={sig_r:.3f}, noise={noise_r:.3f}"


class TestAverageWithinParcels:
    """Tests for average_within_parcels."""

    def test_known_means_and_zero_excluded(self):
        """Parcels return correct means; label 0 is excluded from output."""
        vals   = np.array([99.0, 1.0, 2.0, 3.0, 5.0])
        labels = np.array([0,    1,   1,   2,   2  ])
        result = average_within_parcels(vals, labels)
        assert 0 not in result
        assert result[1] == pytest.approx(1.5)
        assert result[2] == pytest.approx(4.0)


class TestPrepareSpinCoords:
    """Tests for _prepare_spin_coords."""

    def test_hemisphere_encoding_and_sort_order(self):
        """L maps to 0, R maps to 1; rows are sorted by ascending parcel_id."""
        df = pd.DataFrame({
            'parcel_id':  [2, 1, 4, 3],
            'x': [-10.0, 10.0, -20.0, 20.0],
            'y': [5.0,    5.0,  -5.0, -5.0],
            'z': [0.0,    0.0,   0.0,  0.0],
            'hemisphere': ['L', 'L', 'R', 'R'],
        })
        coords, hemi = _prepare_spin_coords(df)
        np.testing.assert_array_equal(hemi, [0, 0, 1, 1])
        np.testing.assert_array_equal(coords[:, 0], [10.0, -10.0, 20.0, -20.0])


class TestBlockPermutationTest:
    """Tests for block_permutation_test."""

    def _make_data(self, seed=22):
        """Construct a perfectly linear brain response for significance testing."""
        rng = np.random.default_rng(seed)
        n_tr, n_te, n_feat, n_vox = 250, 160, 8, 30
        X_tr = rng.standard_normal((n_tr, n_feat))
        X_te = rng.standard_normal((n_te, n_feat))
        w    = rng.standard_normal((n_feat, n_vox))
        return X_tr, X_te, X_tr @ w, X_te @ w, np.array([1]*15 + [2]*15)

    def test_signal_is_significant_and_parcel_zero_excluded(self):
        """Strong signal should yield p < 0.05 per parcel; label 0 never appears in output."""
        rng = np.random.default_rng(23)
        pl = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 2])

        # Verify that parcel label 0 is excluded regardless of data.
        obs_r, fdr_p, _, _ = block_permutation_test(
            rng.standard_normal((150, 5)), rng.standard_normal((160, 5)),
            rng.standard_normal((150, 10)), rng.standard_normal((160, 10)),
            pl, n_perms=20, n_jobs=1)
        assert 0 not in obs_r and 0 not in fdr_p

        obs_r, fdr_p, null_r, pids = block_permutation_test(
            *self._make_data(), n_perms=100, n_jobs=1)
        for pid, p in fdr_p.items():
            assert p < 0.05, f"Parcel {pid}: p={p:.3f}"
        assert null_r.shape == (100, len(pids))


class TestLagStack:
    """Tests for lag_stack."""

    def test_single_lag_values(self):
        """With lag=1, row i of output should equal row i-1 of input (zero-padded)."""
        X = np.arange(12, dtype=float).reshape(6, 2)
        out = lag_stack(X, lags=[1])
        np.testing.assert_array_equal(out[0], np.zeros(2))
        np.testing.assert_array_equal(out[1], X[0])
        np.testing.assert_array_equal(out[5], X[4])

    def test_output_shape_and_zero_padding(self):
        """Shape should be (n_time, n_feat * n_lags); first lag rows zero-padded."""
        X = np.ones((20, 3))
        out = lag_stack(X, lags=[4])
        assert out.shape == (20, 3)
        np.testing.assert_array_equal(out[:4], 0.0)

    def test_multiple_lags(self):
        """With lag=2, out[i] == X[i-2] for i >= 2; correct column count for multiple lags."""
        X = np.arange(30, dtype=float).reshape(10, 3)
        out = lag_stack(X, lags=[2])
        for i in range(2, 10):
            np.testing.assert_array_equal(out[i], X[i - 2])
        assert lag_stack(np.ones((30, 5)), lags=[2, 3, 4, 5]).shape == (30, 20)