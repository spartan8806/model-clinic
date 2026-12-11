"""Hardening tests for _profiles/_references unknown & malformed inputs.

Covers: unknown/non-string/path-like profile names, malformed profile
definitions (as from a JSON file), case/whitespace sensitivity, registry
mutation isolation, and get_references/format_references on unknown
conditions (empty result, never KeyError/TypeError).
"""

import math

import pytest
import torch

from model_clinic import _references as references_mod
from model_clinic._profiles import (
    ArchProfile,
    auto_detect_profile,
    get_profile,
    list_profiles,
)
from model_clinic._references import format_references, get_references


def _profile(**overrides):
    kwargs = {"name": "custom", "description": "custom profile"}
    kwargs.update(overrides)
    return ArchProfile(**kwargs)


# ---------------------------------------------------------------------------
# get_profile: case, whitespace, unknown, non-string, path-like names
# ---------------------------------------------------------------------------

class TestGetProfileNormalization:
    @pytest.mark.parametrize("name", ["LLM", "Llm", "lLm", " llm ", "\tLLM\n"])
    def test_case_and_whitespace_insensitive(self, name):
        assert get_profile(name).name == "llm"

    @pytest.mark.parametrize(
        "name,expected",
        [("ViT", "vit"), (" VIT ", "vit"),
         ("DIFFUSION", "diffusion"), (" Diffusion ", "diffusion")],
    )
    def test_other_profiles_normalized(self, name, expected):
        assert get_profile(name).name == expected


class TestGetProfileUnknown:
    @pytest.mark.parametrize(
        "name",
        [
            "nonexistent_arch", "cnn", "gpt", "", "   ", "\t\n",
            # path-like names are registry keys only, never file paths
            "../llm", "..\\llm", "/etc/passwd", "llm/../../secret",
            "llm.json", "llm.yaml", ".", "..", "llm\x00",
            "llm\nvit", "l l m", "x" * 5000,
        ],
    )
    def test_unknown_string_raises_valueerror(self, name):
        with pytest.raises(ValueError, match="Unknown profile") as exc:
            get_profile(name)
        for available in ("diffusion", "llm", "vit"):
            assert available in str(exc.value)

    @pytest.mark.parametrize(
        "name",
        [None, 123, 1.5, True, b"llm", ["llm"], {"llm": 1}, {"llm"},
         ("llm",), object()],
    )
    def test_non_string_raises_valueerror_not_typeerror(self, name):
        # Previously hashable non-strings raised ValueError while
        # unhashable ones (list/dict/set) leaked a bare TypeError.
        with pytest.raises(ValueError, match="Unknown profile"):
            get_profile(name)  # noqa: B018 - call is the assertion


class TestProfileRegistryIsolation:
    def test_returned_profile_is_a_copy(self):
        p1 = get_profile("llm")
        p2 = get_profile("llm")
        assert p1 == p2
        assert p1 is not p2
        assert p1.detectors is not p2.detectors
        assert p1.baselines is not p2.baselines

    def test_mutating_returned_profile_does_not_pollute_registry(self):
        p = get_profile("llm")
        p.detectors.append("bogus_detector_xyz")
        p.key_layers.clear()
        p.warnings.clear()
        p.baselines["per_element_norm"]["min"] = 999
        p.baselines["injected"] = {"max": 1}

        fresh = get_profile("llm")
        assert "bogus_detector_xyz" not in fresh.detectors
        assert fresh.key_layers
        assert "quantization_degradation" in fresh.warnings
        assert fresh.baselines["per_element_norm"]["min"] == 0.01
        assert "injected" not in fresh.baselines

    def test_healthy_baselines_returns_deep_copy(self):
        p = get_profile("llm")
        b = p.healthy_baselines()
        b["per_element_norm"]["min"] = 999
        b["kurtosis"]["max"] = -1
        assert p.healthy_baselines()["per_element_norm"]["min"] == 0.01
        assert get_profile("llm").healthy_baselines()["kurtosis"]["max"] == 300

    def test_list_profiles_returns_fresh_list(self):
        names = list_profiles()
        names.append("bogus")
        names.clear()
        assert list_profiles() == ["diffusion", "llm", "vit"]


# ---------------------------------------------------------------------------
# ArchProfile construction: malformed (e.g. JSON-decoded) definitions
# ---------------------------------------------------------------------------

class TestArchProfileValidation:
    @pytest.mark.parametrize("bad_name", [None, 123, "", "   ", b"llm", ["llm"]])
    def test_bad_name_raises_valueerror(self, bad_name):
        with pytest.raises(ValueError):
            _profile(name=bad_name)

    def test_name_is_stripped(self):
        assert _profile(name=" custom ").name == "custom"

    def test_description_none_becomes_empty(self):
        assert _profile(description=None).description == ""

    def test_description_non_string_raises_typeerror(self):
        with pytest.raises(TypeError):
            _profile(description=123)

    def test_bare_string_list_field_raises_typeerror(self):
        # detectors="dead_neurons" previously exploded into characters.
        with pytest.raises(TypeError):
            _profile(detectors="dead_neurons")

    @pytest.mark.parametrize(
        "field,bad",
        [("key_layers", 123), ("detectors", {"a": 1}),
         ("warnings", [123]), ("notes", [None]), ("key_layers", [b"x"])],
    )
    def test_malformed_list_fields_raise_typeerror(self, field, bad):
        with pytest.raises(TypeError):
            _profile(**{field: bad})

    def test_none_list_fields_become_empty(self):
        p = _profile(key_layers=None, detectors=None, warnings=None, notes=None)
        assert p.key_layers == []
        assert p.detectors == []
        assert p.warnings == []
        assert p.notes == []

    def test_tuple_and_set_list_fields_coerced_to_list(self):
        p = _profile(detectors=("a", "b"), warnings={"w2", "w1"})
        assert p.detectors == ["a", "b"]
        assert p.warnings == ["w1", "w2"]  # sets are sorted for determinism

    def test_inputs_are_copied_not_aliased(self):
        detectors = ["dead_neurons"]
        baselines = {"per_element_norm": {"min": 0.1, "max": 2.0}}
        p = _profile(detectors=detectors, baselines=baselines)
        detectors.append("nan_inf")
        baselines["per_element_norm"]["min"] = 999
        assert p.detectors == ["dead_neurons"]
        assert p.baselines["per_element_norm"]["min"] == 0.1

    def test_baselines_none_becomes_empty_dict(self):
        assert _profile(baselines=None).baselines == {}

    @pytest.mark.parametrize(
        "bad",
        [
            [("per_element_norm", {"max": 1})],          # not a dict
            {1: {"max": 1}},                              # non-str metric
            {"per_element_norm": 5.0},                    # scalar range
            {"per_element_norm": [0.0, 1.0]},             # list range
            {"per_element_norm": "range"},                # str range
            {"per_element_norm": {"min": "a"}},           # non-numeric bound
            {"per_element_norm": {"max": True}},          # bool bound
        ],
    )
    def test_malformed_baselines_raise_typeerror(self, bad):
        with pytest.raises(TypeError):
            _profile(baselines=bad)

    def test_nan_baseline_bound_raises_valueerror(self):
        with pytest.raises(ValueError):
            _profile(baselines={"per_element_norm": {"min": math.nan}})

    def test_baseline_none_range_and_none_bounds_allowed(self):
        p = _profile(baselines={"m": None, "n": {"min": None, "max": 1}})
        assert p.baselines["m"] == {}
        assert p.baselines["n"] == {"min": None, "max": 1}


# ---------------------------------------------------------------------------
# Runtime robustness after post-construction mutation
# ---------------------------------------------------------------------------

class TestMalformedProfileRuntime:
    def test_describe_tolerates_mutated_fields(self):
        p = _profile(key_layers=["patch_embed"], detectors=["dead_neurons"],
                     warnings=[], notes=["x"])
        # Post-construction mutation bypasses __post_init__ validation.
        p.key_layers = "patch_embed"
        p.detectors = None
        p.warnings = [123, "nan_inf"]
        p.notes = None
        desc = p.describe()
        assert "patch_embed" in desc          # bare string kept whole
        assert "p, a, t, c, h" not in desc     # not exploded into chars
        assert "nan_inf" in desc
        assert "123" not in desc

    def test_healthy_baselines_tolerates_non_dict(self):
        p = _profile()
        p.baselines = None
        assert p.healthy_baselines() == {}

    def test_check_baselines_skips_malformed_ranges(self):
        p = _profile(baselines={"per_element_norm": {"min": 0.0, "max": 10.0}})
        # Post-construction mutation bypasses __post_init__ validation.
        p.baselines = {
            "per_element_norm": {"min": 0.0, "max": 10.0},
            "kurtosis": 5.0,                                   # scalar range
            "dead_neuron_fraction": {"min": "a", "max": math.nan},
            "norm_weight_mean": None,                          # None range
        }
        results = p.check_baselines({"w": torch.ones(4, 4)})
        metrics = {r["metric"] for r in results}
        assert metrics == {"per_element_norm", "dead_neuron_fraction"}
        dead = next(r for r in results if r["metric"] == "dead_neuron_fraction")
        assert dead["min"] is None and dead["max"] is None  # invalid bounds dropped
        assert dead["within"] is True

    def test_diagnose_tolerates_mutated_detectors_and_warnings(self):
        p = _profile(detectors=None, warnings=None)
        assert p.diagnose({"w": torch.ones(4, 4)}) == []


# ---------------------------------------------------------------------------
# auto_detect_profile / diagnose / check_baselines malformed state dicts
# ---------------------------------------------------------------------------

class TestMalformedStateDicts:
    @pytest.mark.parametrize(
        "bad", [None, {}, [], ["q_proj.weight", "k_proj.weight"],
                "q_proj k_proj", 123, 1.5]
    )
    def test_auto_detect_returns_none(self, bad):
        assert auto_detect_profile(bad) is None

    def test_auto_detect_ignores_non_string_keys(self):
        assert auto_detect_profile({1: torch.ones(2), 2.5: torch.ones(2)}) is None
        sd = {
            1: torch.ones(2),
            "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 2),
            "model.layers.0.self_attn.k_proj.weight": torch.ones(2, 2),
        }
        assert auto_detect_profile(sd).name == "llm"

    def test_auto_detect_returned_profile_is_a_copy(self):
        sd = {
            "a.self_attn.q_proj.weight": torch.ones(2, 2),
            "a.self_attn.k_proj.weight": torch.ones(2, 2),
        }
        p = auto_detect_profile(sd)
        p.detectors.append("bogus")
        assert "bogus" not in get_profile("llm").detectors

    def test_diagnose_none_and_empty_return_empty(self):
        p = get_profile("llm")
        assert p.diagnose(None) == []
        assert p.diagnose({}) == []

    @pytest.mark.parametrize("bad", [[], ["w"], "w", 123])
    def test_diagnose_non_mapping_raises_typeerror(self, bad):
        with pytest.raises(TypeError, match="mapping"):
            get_profile("llm").diagnose(bad)

    def test_diagnose_skips_non_string_keys(self):
        findings = get_profile("llm").diagnose({1: torch.ones(32, 32)})
        assert findings == []

    def test_diagnose_still_rejects_weightless_checkpoint(self):
        # Existing fail-fast behaviour from require_model_weights is kept.
        with pytest.raises(ValueError, match="no model weights"):
            get_profile("llm").diagnose({"a": 123})

    @pytest.mark.parametrize("bad", [None, [], "w", 123])
    def test_check_baselines_non_mapping_returns_empty(self, bad):
        assert get_profile("llm").check_baselines(bad) == []

    def test_check_baselines_tolerates_non_string_keys(self):
        results = get_profile("llm").check_baselines(
            {"norm.weight": torch.ones(4), 7: torch.ones(4)})
        assert {r["metric"] for r in results} >= {"per_element_norm", "norm_weight_mean"}


# ---------------------------------------------------------------------------
# get_references / format_references
# ---------------------------------------------------------------------------

class TestGetReferencesHardening:
    @pytest.mark.parametrize(
        "name", ["Dead_Neurons", "DEAD_NEURONS", " dead_neurons ", "\tDead_Neurons\n"])
    def test_case_and_whitespace_insensitive(self, name):
        assert get_references(name) == get_references("dead_neurons")
        assert len(get_references(name)) >= 1

    @pytest.mark.parametrize(
        "bad",
        ["nonexistent_condition_xyz", "", "   ", "../dead_neurons",
         "dead_neurons.json", "dead neurons", "dead-neurons"],
    )
    def test_unknown_condition_returns_empty_list(self, bad):
        assert get_references(bad) == []

    @pytest.mark.parametrize(
        "bad", [None, 123, 1.5, True, b"dead_neurons",
                ["dead_neurons"], {"dead_neurons": 1}, {"dead_neurons"}]
    )
    def test_non_string_returns_empty_list_not_typeerror(self, bad):
        assert get_references(bad) == []

    def test_returned_refs_are_copies(self):
        refs = get_references("dead_neurons")
        refs.append({"title": "injected", "url": "https://example.com"})
        refs[0]["title"] = "tampered"

        fresh = get_references("dead_neurons")
        assert len(fresh) == len(get_references("dead_neurons"))
        assert all(r["title"] != "injected" for r in fresh)
        assert all(r["title"] != "tampered" for r in fresh)
        assert fresh[0] is not references_mod.CONDITION_REFERENCES["dead_neurons"][0]


class TestFormatReferencesHardening:
    def test_case_variant_formats_with_canonical_name(self):
        out = format_references(" DEAD_NEURONS ")
        assert "References for dead_neurons:" in out
        assert format_references("dead_neurons") in out or "arxiv" in out.lower()

    @pytest.mark.parametrize("bad", ["nonexistent_xyz", "", None, 123, ["dead_neurons"]])
    def test_unknown_or_non_string_returns_empty_string(self, bad):
        assert format_references(bad) == ""

    def test_malformed_entries_are_skipped_not_keyerror(self, monkeypatch):
        monkeypatch.setitem(references_mod.CONDITION_REFERENCES, "dead_neurons", [
            {"url": "https://example.com/no-title"},
            "not-a-dict",
            None,
            {"title": "  ", "url": "https://example.com/blank"},
            {"title": "Real Title", "url": "https://example.com/real", "note": "n"},
            {"title": 123, "url": None, "note": 5},
        ])
        out = format_references("dead_neurons")
        assert "Real Title" in out
        assert "https://example.com/real" in out
        assert "123" in out  # non-string scalars are rendered, not fatal
        assert "no-title" not in out
        assert "blank" not in out

    def test_all_malformed_entries_return_empty_string(self, monkeypatch):
        monkeypatch.setitem(references_mod.CONDITION_REFERENCES, "dead_neurons",
                            [{"url": "https://example.com"}, "junk", None])
        assert format_references("dead_neurons") == ""

    def test_non_list_registry_entry_returns_empty(self, monkeypatch):
        monkeypatch.setitem(references_mod.CONDITION_REFERENCES, "dead_neurons", "junk")
        assert get_references("dead_neurons") == []
        assert format_references("dead_neurons") == ""
