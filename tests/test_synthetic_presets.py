"""Preset -> detector-condition mapping tests for SYNTHETIC_MODELS.

Each synthetic preset is a demo/test fixture whose name and docstring claim
a specific detector condition. These tests run ``diagnose()`` on every
preset and assert the claimed condition(s) actually fire, so a preset whose
damage is too weak (or applied to a tensor no detector examines) fails
loudly instead of silently demonstrating nothing.

Mapping notes (where a preset's claim needed interpretation):

- ``collapsed`` claims token collapse of ``lm_head``; mapped to
  ``token_collapse`` (the lm_head-specific detector) plus ``identical_rows``
  (the generic detector sees the same damage).
- ``corrupted`` claims weight corruption; its all-zero layer also yields
  ``dead_neurons``, so both are required.
- ``everything-broken`` claims, per its inline comments: dead neurons,
  NaN/Inf, exploding norm, norm drift, saturated weights, identical rows,
  stuck gates (both), token collapse, and all-zero weight corruption.
  "Every detector" in its docstring is not read literally -- detectors for
  conditions with no synthetic fixture (dtype mismatch, attention
  imbalance, MoE routing, LoRA artifacts, ...) are out of scope.
- Incidental extra conditions (e.g. ``exploding_norm`` alongside
  ``norm_drift``, ``gradient_noise`` alongside ``dead_neurons``) are not
  asserted either way; only the claimed conditions are required.
"""

import torch
import pytest

from model_clinic._synthetic import SYNTHETIC_MODELS
from model_clinic.clinic import KURTOSIS_THRESHOLD, detect_heavy_tails, diagnose

# preset name -> conditions its name/docstring claims diagnose() must find
EXPECTED_CONDITIONS = {
    "healthy": set(),
    "dead-neurons": {"dead_neurons"},
    "nan": {"nan_inf"},
    "exploding": {"exploding_norm"},
    "norm-drift": {"norm_drift"},
    "collapsed": {"token_collapse", "identical_rows"},
    "heavy-tails": {"heavy_tails"},
    "duplicate-rows": {"identical_rows"},
    "stuck-gates": {"stuck_gate_closed", "stuck_gate_open"},
    "corrupted": {"weight_corruption", "dead_neurons"},
    "everything-broken": {
        "dead_neurons",
        "nan_inf",
        "exploding_norm",
        "norm_drift",
        "saturated_weights",
        "identical_rows",
        "stuck_gate_closed",
        "stuck_gate_open",
        "token_collapse",
        "weight_corruption",
    },
}


def _diagnosed_conditions(factory, seed=0):
    torch.manual_seed(seed)
    return {f.condition for f in diagnose(factory())}


class TestPresetTriggersClaimedCondition:
    def test_mapping_covers_every_preset(self):
        assert set(EXPECTED_CONDITIONS) == set(SYNTHETIC_MODELS)

    @pytest.mark.parametrize("preset", sorted(EXPECTED_CONDITIONS))
    def test_preset_triggers_claimed_conditions(self, preset):
        conditions = _diagnosed_conditions(SYNTHETIC_MODELS[preset])
        expected = EXPECTED_CONDITIONS[preset]
        assert expected <= conditions, (
            f"{preset!r} claims {sorted(expected)} but diagnose() found "
            f"{sorted(conditions)}"
        )

    def test_healthy_preset_is_clean(self):
        conditions = _diagnosed_conditions(SYNTHETIC_MODELS["healthy"])
        assert conditions == set()


class TestHeavyTailsReliability:
    """Regression: at 1% outlier density the kurtosis asymptoted at ~300,
    exactly the detector threshold, so the preset fired only intermittently
    (some seeds produced no heavy_tails finding at all)."""

    @pytest.mark.parametrize("seed", range(5))
    def test_every_layer_exceeds_kurtosis_threshold(self, seed):
        torch.manual_seed(seed)
        sd = SYNTHETIC_MODELS["heavy-tails"]()
        for i in range(4):
            name = f"layers.{i}.linear.weight"
            findings = detect_heavy_tails(name, sd[name], {})
            assert findings, (
                f"seed={seed} {name} kurtosis at/below threshold "
                f"{KURTOSIS_THRESHOLD}"
            )

    @pytest.mark.parametrize("seed", range(3))
    def test_full_diagnose_fires_across_seeds(self, seed):
        conditions = _diagnosed_conditions(
            SYNTHETIC_MODELS["heavy-tails"], seed=seed
        )
        assert "heavy_tails" in conditions


class TestEverythingBrokenCorruptionIsReal:
    """Regression: the all-zero corruption zeroed ``layers.3.linear.bias``,
    which is already all-zero in a healthy model and is excluded from the
    weight-corruption/dead-neuron detectors -- a no-op. It must zero a
    weight matrix instead."""

    def test_zeroed_tensor_is_a_weight_matrix(self):
        torch.manual_seed(0)
        sd = SYNTHETIC_MODELS["everything-broken"]()
        corrupted = [
            name
            for name, tensor in sd.items()
            if tensor.dim() >= 2 and bool((tensor == 0).all())
        ]
        assert corrupted, "everything-broken has no all-zero weight matrix"

    def test_weight_corruption_fires_on_zeroed_matrix(self):
        torch.manual_seed(0)
        findings = diagnose(SYNTHETIC_MODELS["everything-broken"]())
        zeroed = {
            f.param_name
            for f in findings
            if f.condition == "weight_corruption"
            and f.details.get("reason") == "all_zeros"
        }
        assert zeroed, "no weight_corruption/all_zeros finding"


class TestNoByteIdenticalDuplicates:
    """No two presets may produce byte-identical state dicts (same seed
    before each factory, so the shared healthy base cancels out)."""

    def test_no_pair_of_presets_is_byte_identical(self):
        state_dicts = {}
        for name, factory in SYNTHETIC_MODELS.items():
            torch.manual_seed(42)
            state_dicts[name] = factory()

        names = sorted(state_dicts)
        for i, name_a in enumerate(names):
            for name_b in names[i + 1:]:
                a, b = state_dicts[name_a], state_dicts[name_b]
                identical = set(a) == set(b) and all(
                    a[k].shape == b[k].shape
                    and a[k].dtype == b[k].dtype
                    and torch.allclose(a[k], b[k], equal_nan=True)
                    for k in a
                )
                assert not identical, (
                    f"presets {name_a!r} and {name_b!r} are byte-identical"
                )

    def test_no_two_presets_share_a_factory(self):
        factories = list(SYNTHETIC_MODELS.values())
        assert len({id(f) for f in factories}) == len(factories)
