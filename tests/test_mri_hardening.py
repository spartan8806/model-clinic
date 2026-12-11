"""Hardening tests for MRI layer analysis on degenerate inputs.

Covers 1-D / 0-dim / empty / NaN / Inf tensors, SVD-failure placeholders
(must be labelled, not plausible numbers), zero-matrix rank math, and
summary aggregation excluding failed layers.
"""

import math
import warnings

import pytest
import torch

import model_clinic._mri as mri
from model_clinic._mri import analyze_layer, mri_summary, model_mri

NAN = float("nan")

RANK_FLOAT_FIELDS = (
    "effective_rank",
    "rank_utilization",
    "top_sv_ratio",
    "entropy",
    "stable_rank",
)


def _analyze(name, tensor):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = analyze_layer(name, tensor)
    return result, caught


def _assert_no_std_warning(caught):
    assert not any("degrees of freedom" in str(w.message) for w in caught)


class TestLowDimTensors:
    def test_1d_tensor_analyzed_as_row_vector(self):
        torch.manual_seed(0)
        result, caught = _analyze("w", torch.randn(8))
        _assert_no_std_warning(caught)
        assert result.shape == (8,)
        assert result.svd_failed is False
        # A row vector has exactly one singular value.
        assert result.effective_rank == pytest.approx(1.0)
        assert result.numerical_rank == 1
        assert result.rank_utilization == pytest.approx(1.0)
        assert result.stable_rank == pytest.approx(1.0)
        assert math.isfinite(result.kurtosis)
        assert math.isfinite(result.sparsity)

    def test_single_element_1d_no_std_warning(self):
        result, caught = _analyze("w", torch.tensor([3.0]))
        _assert_no_std_warning(caught)
        assert result.effective_rank == pytest.approx(1.0)
        assert result.kurtosis == 0.0
        assert result.skewness == 0.0

    def test_0dim_scalar_nonzero(self):
        result, caught = _analyze("w", torch.tensor(3.0))
        _assert_no_std_warning(caught)
        assert result.shape == ()
        assert result.svd_failed is False
        assert result.effective_rank == pytest.approx(1.0)
        assert result.numerical_rank == 1
        assert result.rank_utilization == pytest.approx(1.0)
        assert result.stable_rank == pytest.approx(1.0)
        assert result.sparsity == 0.0

    def test_0dim_scalar_zero(self):
        result, _ = _analyze("w", torch.tensor(0.0))
        assert result.shape == ()
        assert result.svd_failed is False
        assert result.effective_rank == 0.0
        assert result.numerical_rank == 0
        assert result.top_sv_ratio == 0.0
        assert result.is_degenerate is True


class TestEmptyTensors:
    @pytest.mark.parametrize(
        "shape",
        [(0,), (0, 4), (4, 0), (0, 0), (0, 3, 4), (2, 0, 4)],
    )
    def test_empty_tensor_is_labelled_placeholder(self, shape):
        result, caught = _analyze("w", torch.empty(shape))
        _assert_no_std_warning(caught)
        assert result.shape == shape
        # Rank metrics are undefined for an empty tensor: labelled, flagged,
        # and health flags suppressed rather than read as degenerate.
        assert result.svd_failed is True
        assert result.is_low_rank is False
        assert result.is_degenerate is False
        assert result.is_heavy_tailed is False
        assert result.is_sparse is False
        assert result.numerical_rank == 0
        for field in RANK_FLOAT_FIELDS:
            assert math.isnan(getattr(result, field)), field
        # Distribution stats are likewise undefined (no elements).
        assert math.isnan(result.kurtosis)
        assert math.isnan(result.skewness)
        assert math.isnan(result.sparsity)
        assert any("placeholder" in str(w.message) for w in caught)


class TestNonFiniteTensors:
    @pytest.mark.parametrize(
        "tensor",
        [
            torch.full((4, 4), NAN),
            torch.tensor([[NAN, 1.0], [0.0, 1.0]]),
            torch.full((4, 4), float("inf")),
            torch.tensor([[float("inf"), 1.0], [0.0, 1.0]]),
            torch.tensor([[float("-inf"), 1.0], [0.0, 1.0]]),
        ],
    )
    def test_nonfinite_tensor_is_labelled_placeholder(self, tensor):
        result, caught = _analyze("w", tensor)
        _assert_no_std_warning(caught)
        assert result.svd_failed is True
        assert result.is_low_rank is False
        assert result.is_degenerate is False
        assert result.is_heavy_tailed is False
        assert result.is_sparse is False
        assert result.numerical_rank == 0
        for field in RANK_FLOAT_FIELDS:
            assert math.isnan(getattr(result, field)), field
        assert math.isnan(result.kurtosis)
        assert math.isnan(result.skewness)
        assert math.isnan(result.sparsity)
        assert any("placeholder" in str(w.message) for w in caught)


class TestZeroMatrix:
    def test_zero_matrix_rank_math(self):
        result, _ = _analyze("w", torch.zeros(4, 4))
        assert result.svd_failed is False
        assert result.effective_rank == 0.0
        assert result.numerical_rank == 0
        assert result.rank_utilization == 0.0
        assert result.stable_rank == 0.0
        assert result.entropy == 0.0
        # 0/0 must not masquerade as an infinitely dominant singular vector.
        assert result.top_sv_ratio == 0.0
        assert not math.isinf(result.top_sv_ratio)
        assert result.is_degenerate is True
        assert result.is_low_rank is True
        assert result.is_sparse is True

    def test_rank1_matrix_top_sv_ratio_is_inf(self):
        # Exactly rank-1 spectrum: s = [2, 0, 0].
        t = torch.diag(torch.tensor([2.0, 0.0, 0.0]))
        result, _ = _analyze("w", t)
        assert result.svd_failed is False
        assert result.effective_rank == pytest.approx(1.0, abs=1e-4)
        assert math.isinf(result.top_sv_ratio)

    def test_single_element_matrix_no_std_warning(self):
        result, caught = _analyze("w", torch.tensor([[2.0]]))
        _assert_no_std_warning(caught)
        assert result.kurtosis == 0.0
        assert result.skewness == 0.0
        assert result.sparsity == 0.0


class TestSvdFailurePlaceholders:
    def test_svd_exception_yields_nan_rank_metrics_not_plausible_zeros(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("no SVD today")

        monkeypatch.setattr(mri.torch.linalg, "svdvals", boom)
        torch.manual_seed(0)
        result, caught = _analyze("w", torch.randn(8, 8))
        assert result.svd_failed is True
        assert result.is_degenerate is False
        assert result.is_low_rank is False
        assert result.numerical_rank == 0
        for field in RANK_FLOAT_FIELDS:
            value = getattr(result, field)
            assert math.isnan(value), f"{field}={value} looks like a real measurement"
        assert any("SVD failed" in str(w.message) for w in caught)
        # Distribution stats do not depend on SVD and remain real measurements.
        assert math.isfinite(result.kurtosis)
        assert math.isfinite(result.skewness)
        assert math.isfinite(result.sparsity)

    def test_nonfinite_singular_values_treated_as_failure(self, monkeypatch):
        monkeypatch.setattr(
            mri.torch.linalg, "svdvals",
            lambda *_a, **_k: torch.full((4,), NAN),
        )
        result, caught = _analyze("w", torch.randn(4, 4))
        assert result.svd_failed is True
        assert result.is_degenerate is False
        assert result.is_low_rank is False
        for field in RANK_FLOAT_FIELDS:
            assert math.isnan(getattr(result, field)), field
        assert any("SVD failed" in str(w.message) for w in caught)


class TestModelMriWithDegenerateTensors:
    def test_model_mri_skips_low_dim_but_keeps_empty_2d_labelled(self):
        torch.manual_seed(0)
        sd = {
            "good.weight": torch.randn(4, 4),
            "empty.weight": torch.empty(0, 4),
            "bias": torch.randn(4),
            "scalar": torch.tensor(1.0),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = model_mri(sd)
        by_name = {r.name: r for r in results}
        assert set(by_name) == {"good.weight", "empty.weight"}
        assert by_name["empty.weight"].svd_failed is True
        assert by_name["empty.weight"].is_degenerate is False
        assert by_name["good.weight"].svd_failed is False


class TestSummaryExcludesFailures:
    def _failed_layer(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("no SVD today")

        monkeypatch.setattr(mri.torch.linalg, "svdvals", boom)
        torch.manual_seed(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return analyze_layer("bad.weight", torch.randn(8, 8))

    def test_failed_layers_excluded_from_aggregates(self, monkeypatch):
        bad = self._failed_layer(monkeypatch)
        monkeypatch.undo()
        good = analyze_layer("good.weight", torch.eye(8))

        summary = mri_summary([bad, good])
        good_only = mri_summary([good])

        assert summary["total_layers"] == 2
        assert summary["analyzed_layers"] == 1
        assert summary["n_svd_failed"] == 1
        # Placeholder zeros must not drag the aggregates down.
        assert summary["mean_rank_utilization"] == good_only["mean_rank_utilization"]
        assert summary["median_rank_utilization"] == good_only["median_rank_utilization"]
        assert summary["information_score"] == good_only["information_score"]
        assert sum(summary["role_distribution"].values()) == summary["analyzed_layers"]

    def test_all_failed_summary_reports_no_analyzed_layers(self, monkeypatch):
        bad = self._failed_layer(monkeypatch)
        summary = mri_summary([bad])
        assert summary["total_layers"] == 1
        assert summary["analyzed_layers"] == 0
        assert summary["n_svd_failed"] == 1
        assert summary["mean_rank_utilization"] == 0.0
        assert summary["information_score"] == 0
        assert summary["role_distribution"] == {}

    def test_empty_summary_includes_svd_failed_count(self):
        summary = mri_summary([])
        assert summary["total_layers"] == 0
        assert summary["analyzed_layers"] == 0
        assert summary["n_svd_failed"] == 0


class TestLayerToDict:
    def test_svd_failed_layer_serializes_honestly(self):
        import json

        from model_clinic._tools.mri import _layer_to_dict

        layer = analyze_layer("w", torch.tensor([[float("nan"), 1.0], [0.0, 1.0]]))
        assert layer.svd_failed
        d = _layer_to_dict(layer)
        assert d["svd_failed"] is True
        assert d["rank_utilization"] is None
        assert d["effective_rank"] is None
        json.dumps(d, allow_nan=False)  # must not raise / emit NaN tokens
