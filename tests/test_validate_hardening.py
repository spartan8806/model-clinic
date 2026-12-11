"""Hardening tests: empty/non-tensor/metadata-only checkpoints, NaN/Inf
verdicts, and scalar (0-dim) tensor finiteness handling."""

import io
import json
import math
import warnings

import pytest
import torch

from model_clinic import HealthScore, ValidationReport
from model_clinic._tools import validate as validate_mod
from model_clinic._tools.validate import _check_integrity, _check_shapes, validate
from model_clinic._validation import print_validation_report


def _save(tmp_path, name, sd):
    path = tmp_path / name
    torch.save(sd, path)
    return str(path)


def _by_check(results):
    return {r["check"]: r for r in results}


# ── empty / non-tensor / metadata-only checkpoints ──────────────────────────

class TestNoWeightsCheckpointsFail:
    def test_empty_dict_file(self, tmp_path):
        results = validate(_save(tmp_path, "empty.pt", {}))
        assert results[0]["status"] == "FAIL"
        assert len(results) == 1  # stops after load

    def test_non_tensor_only_file(self, tmp_path):
        path = _save(tmp_path, "meta.pt", {"a": 5, "b": "hi", "c": [1, 2]})
        results = validate(path)
        assert results[0]["status"] == "FAIL"
        assert len(results) == 1

    def test_metadata_only_scalars_file(self, tmp_path):
        sd = {
            "epoch": torch.tensor(3),
            "step": torch.tensor(10),
            "loss": torch.tensor(0.1),
        }
        results = validate(_save(tmp_path, "onlymeta.pt", sd))
        assert results[0]["status"] == "FAIL"
        assert "no model weights" in results[0]["message"]

    def test_only_empty_tensors_file(self, tmp_path):
        results = validate(_save(tmp_path, "allempty.pt", {"w": torch.zeros(0, 4)}))
        assert results[0]["status"] == "FAIL"

    def test_weight_plus_metadata_still_passes(self, tmp_path):
        sd = {"epoch": torch.tensor(3), "w": torch.randn(2, 2)}
        results = validate(_save(tmp_path, "mixed.pt", sd))
        assert all(r["status"] != "FAIL" for r in results)

    # The load gate must hold even when a loader path bypasses
    # require_model_weights (TensorRT) — exercise _check_load directly
    # via a stubbed loader.
    @pytest.mark.parametrize("sd,meta", [
        ({}, {}),
        ({"a": 5, "b": "hi"}, {}),
        ({"epoch": torch.tensor(3), "step": torch.tensor(1)}, {}),
        ({"w": torch.zeros(0, 4)}, {}),
        ({"binding/w/shape": torch.tensor([2, 2])},
         {"source": "tensorrt", "note": "metadata only"}),
    ])
    def test_load_gate_with_stubbed_loader(self, monkeypatch, sd, meta):
        monkeypatch.setattr(
            validate_mod, "load_state_dict", lambda p, hf=False: (sd, meta))
        results = validate("ignored.pt")
        assert results[0]["status"] == "FAIL"
        assert len(results) == 1


# ── scalar (0-dim) finiteness ───────────────────────────────────────────────

class TestScalarIntegrity:
    def test_scalar_nan_fails(self):
        r = _check_integrity({"gate": torch.tensor(float("nan"))})
        assert r["status"] == "FAIL"
        assert r["details"]["bad_tensors"] == [{"name": "gate", "nan_count": 1}]

    def test_scalar_inf_fails(self):
        r = _check_integrity({"gate": torch.tensor(float("inf"))})
        assert r["status"] == "FAIL"
        assert r["details"]["bad_tensors"][0]["inf_count"] == 1

    def test_scalar_finite_passes(self):
        assert _check_integrity({"gate": torch.tensor(0.5)})["status"] == "PASS"

    def test_scalar_int_passes(self):
        assert _check_integrity({"n": torch.tensor(3)})["status"] == "PASS"

    def test_scalar_nan_in_file_fails_validation(self, tmp_path):
        path = _save(tmp_path, "scalarnan.pt", {"gate": torch.tensor(float("nan"))})
        results = validate(path)
        assert _by_check(results)["integrity"]["status"] == "FAIL"
        assert _by_check(results)["shapes"]["status"] == "PASS"

    def test_scalar_shape_is_valid(self):
        assert _check_shapes({"gate": torch.tensor(0.5)})["status"] == "PASS"


# ── non-float / exotic tensors must not crash integrity ─────────────────────

class TestIntegrityRobustness:
    @pytest.mark.parametrize("tensor", [
        torch.tensor([1, 2, 3], dtype=torch.int64),
        torch.tensor([1, 2], dtype=torch.uint8),
        torch.tensor([True, False]),
        torch.tensor([1 + 2j], dtype=torch.complex64),
    ])
    def test_non_float_tensors_pass_without_crash(self, tensor):
        assert _check_integrity({"x": tensor})["status"] == "PASS"

    def test_meta_tensor_is_unchecked_not_crash(self):
        r = _check_integrity({"x": torch.empty(2, 2, device="meta")})
        assert r["status"] == "FAIL"
        assert r["details"]["unchecked_tensors"] == ["x"]
        assert "could not be checked" in r["message"]

    def test_quantized_tensor_does_not_crash(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = torch.quantize_per_tensor(
                torch.randn(2, 2), 0.1, 0, torch.qint8)
        assert _check_integrity({"x": q})["status"] == "PASS"
        # ... including through the full file-based validate() path.
        results = validate(_save(tmp_path, "q.pt", {"w": q}))
        assert all(r["status"] != "FAIL" for r in results)

    def test_int_only_checkpoint_validates(self, tmp_path):
        sd = {"w": torch.tensor([1, 2, 3]), "mask": torch.tensor([True, False])}
        results = validate(_save(tmp_path, "ints.pt", sd))
        assert all(r["status"] != "FAIL" for r in results)

    def test_nested_tensor_shapes_do_not_crash(self):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nt = torch.nested.nested_tensor(
                    [torch.randn(2), torch.randn(3)])
        except Exception:
            pytest.skip("nested tensors unavailable")
        r = _check_shapes({"x": nt})
        assert r["status"] == "FAIL"
        assert r["details"]["bad_shapes"][0]["issue"] == "unreadable shape"

    def test_complex_size_accounting(self, monkeypatch):
        sd = {"w": torch.zeros(3, dtype=torch.complex128)}
        monkeypatch.setattr(
            validate_mod, "load_state_dict", lambda p, hf=False: (sd, {}))
        load = _by_check(validate("ignored.pt"))["load"]
        assert load["details"]["size_bytes"] == 3 * 16


# ── ValidationReport: NaN/Inf PPL and health verdicts ───────────────────────

NAN = float("nan")
INF = float("inf")


def _ph(before, after):
    return ValidationReport(
        health_before=HealthScore(60), health_after=HealthScore(60),
        ppl_before=before, ppl_after=after)


class TestPplNonFiniteVerdicts:
    def test_ppl_after_nan_regresses_despite_health_gain(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(80),
            ppl_before=50.0, ppl_after=NAN)
        assert r.verdict() == "REGRESSED"

    def test_ppl_before_nan_to_finite_improves(self):
        assert _ph(NAN, 50.0).verdict() == "IMPROVED"

    def test_both_ppl_nan_falls_through_to_health(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(80),
            ppl_before=NAN, ppl_after=NAN)
        assert r.verdict() == "IMPROVED"

    def test_ppl_before_inf_to_finite_improves(self):
        assert _ph(INF, 50.0).verdict() == "IMPROVED"

    def test_ppl_after_inf_regresses(self):
        assert _ph(50.0, INF).verdict() == "REGRESSED"

    def test_both_ppl_inf_is_no_ppl_evidence(self):
        up = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(80),
            ppl_before=INF, ppl_after=INF)
        assert up.verdict() == "IMPROVED"  # health decides; PPL unchanged

    def test_ppl_factor_none_for_nonfinite(self):
        assert _ph(50.0, NAN).ppl_factor is None
        assert _ph(NAN, 50.0).ppl_factor is None
        assert _ph(INF, 50.0).ppl_factor is None
        assert _ph(50.0, INF).ppl_factor is None
        assert _ph(INF, INF).ppl_factor is None

    def test_nonpositive_ppl_is_no_evidence(self):
        # exp(NLL) PPL cannot be <= 0; such sentinels must not convict.
        assert _ph(50.0, 0.0).ppl_factor is None
        assert ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(80),
            ppl_before=0.0, ppl_after=50.0).verdict() == "IMPROVED"
        assert _ph(50.0, -1.0).ppl_factor is None

    def test_finite_ppl_semantics_unchanged(self):
        assert _ph(100.0, 25.0).ppl_factor == 4.0
        assert _ph(100.0, 25.0).verdict() == "IMPROVED"
        assert _ph(25.0, 100.0).verdict() == "REGRESSED"


class TestOtherNonFiniteVerdicts:
    def test_nan_health_delta_is_inconclusive_not_neutral(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(NAN))
        assert r.health_delta is None
        assert r.verdict() == "INCONCLUSIVE"

    def test_inf_health_delta_is_none(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(INF))
        assert r.health_delta is None

    def test_nan_coherence_ratio_is_none_and_falls_through(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(80),
            coherence_before=(NAN, 5), coherence_after=(5, 5))
        assert r.coherence_ratio_before is None
        assert r.verdict() == "IMPROVED"  # health decides

    def test_inf_coherence_ratio_is_none(self):
        r = ValidationReport(coherence_before=(5, 5), coherence_after=(INF, 5))
        assert r.coherence_ratio_after is None


class TestSerializationAndRendering:
    def test_to_dict_is_strict_json_safe_with_nonfinite_ppl(self):
        r = _ph(NAN, INF)
        d = r.to_dict()
        assert d["ppl_before"] is None
        assert d["ppl_after"] is None
        assert d["ppl_factor"] is None
        json.dumps(d, allow_nan=False)  # must not raise

    def test_to_dict_sanitizes_nan_health(self):
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(NAN))
        d = r.to_dict()
        assert d["health_after"]["overall"] is None
        json.dumps(d, allow_nan=False)

    @pytest.mark.parametrize("before,after,verdict", [
        (50.0, NAN, "REGRESSED"),
        (NAN, 50.0, "IMPROVED"),
        (INF, 50.0, "IMPROVED"),
        (50.0, INF, "REGRESSED"),
    ])
    def test_print_with_nonfinite_ppl(self, before, after, verdict):
        buf = io.StringIO()
        print_validation_report(_ph(before, after), file=buf)
        text = buf.getvalue()
        assert "TREATMENT VALIDATION" in text
        assert f"VERDICT: {verdict}" in text
        assert "nanx" not in text and "infx" not in text

    def test_print_with_nan_health_does_not_crash(self):
        buf = io.StringIO()
        r = ValidationReport(
            health_before=HealthScore(60), health_after=HealthScore(NAN))
        print_validation_report(r, file=buf)
        assert "VERDICT: INCONCLUSIVE" in buf.getvalue()


def test_no_nan_leaks_into_factor():
    assert not math.isnan(_ph(100.0, 25.0).ppl_factor)
