"""Sparse tensors: diagnose analyzes them dense; treatment refuses them."""

import torch

from model_clinic._types import Finding, Prescription
from model_clinic.clinic import diagnose, apply_treatment


def test_diagnose_sparse_tensor_does_not_crash():
    dense = torch.randn(64, 64)
    dense[0, 0] = float("nan")
    sd = {"w": dense.to_sparse()}
    findings = diagnose(sd, plugins=False)
    assert isinstance(findings, list)
    assert any(f.condition == "nan_inf" for f in findings)
    # Caller's tensor was not densified in place.
    assert sd["w"].is_sparse


def test_apply_treatment_refuses_sparse():
    sd = {"w": torch.ones(4, 4).to_sparse()}
    finding = Finding("norm_drift", "WARN", "w", {"mean": 1.0})
    rx = Prescription("reset_norm", "Reset norm", "low", finding, "reset_norm_weights")
    result = apply_treatment(sd, rx)
    assert not result.success and not result.changed
    assert "Sparse tensors are not treatable" in result.description
