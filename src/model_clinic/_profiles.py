"""Architecture profiles for model-clinic.

Curated diagnostic bundles per model family with known-healthy baselines.
Each profile selects the relevant detectors, defines expected metric ranges,
and lists false-positive suppressions so that findings are architecture-aware.

Usage:
    from model_clinic._profiles import get_profile, auto_detect_profile

    profile = get_profile("llm")
    findings = profile.diagnose(state_dict)
    print(profile.describe())
    baselines = profile.healthy_baselines()

    # Or auto-detect from tensor names:
    profile = auto_detect_profile(state_dict)
"""

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import torch

from model_clinic._types import Finding
from model_clinic._utils import require_model_weights


def _coerce_str_list(value, field_name):
    """Strictly coerce a profile list field (e.g. from a JSON profile file).

    ``None`` becomes ``[]``; list/tuple/set/frozenset are copied to a list.
    A bare string is rejected (it would silently explode into characters),
    as are non-string items and other types.
    """
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (list, tuple, set, frozenset)
    ):
        raise TypeError(
            f"ArchProfile {field_name} must be a list of strings, "
            f"got {type(value).__name__}"
        )
    items = list(value)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(
                f"ArchProfile {field_name} must contain only strings, "
                f"got {type(item).__name__}"
            )
    if isinstance(value, (set, frozenset)):
        items.sort()
    return items


def _validate_baselines(value):
    """Strictly validate/coerce a baselines dict at construction time."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(
            f"ArchProfile baselines must be a dict, got {type(value).__name__}"
        )
    validated = {}
    for metric, rng in value.items():
        if not isinstance(metric, str):
            raise TypeError(
                f"ArchProfile baseline metric names must be strings, "
                f"got {type(metric).__name__}"
            )
        if rng is None:
            validated[metric] = {}
            continue
        if not isinstance(rng, dict):
            raise TypeError(
                f"ArchProfile baseline for {metric!r} must be a dict with "
                f"'min'/'max' bounds, got {type(rng).__name__}"
            )
        rng_copy = {}
        for bound_name, bound in rng.items():
            if bound_name in ("min", "max") and bound is not None:
                if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                    raise TypeError(
                        f"ArchProfile baseline {metric!r} bound {bound_name!r} "
                        f"must be a number, got {type(bound).__name__}"
                    )
                if isinstance(bound, float) and math.isnan(bound):
                    raise ValueError(
                        f"ArchProfile baseline {metric!r} bound {bound_name!r} "
                        "must not be NaN"
                    )
            rng_copy[bound_name] = bound
        validated[metric] = rng_copy
    return validated


def _safe_str_list(value):
    """Lenient list-of-strings view for runtime use (describe/diagnose).

    Tolerates fields mutated after construction: ``None`` -> ``[]``, a bare
    string -> single-item list, collections keep only their string items.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [item for item in value if isinstance(item, str)]
    return []


def _valid_bound(value):
    """Return a usable numeric baseline bound, or ``None`` if invalid/NaN."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@dataclass
class ArchProfile:
    """Architecture-specific diagnostic profile."""
    name: str
    description: str
    key_layers: list = field(default_factory=list)       # layer name patterns to focus on
    detectors: list = field(default_factory=list)         # which conditions to run
    baselines: dict = field(default_factory=dict)         # expected healthy ranges per metric
    warnings: list = field(default_factory=list)          # things normal for this arch (suppress)
    notes: list = field(default_factory=list)             # additional context / reference info

    def __post_init__(self):
        # Fail fast on malformed profile definitions (e.g. decoded JSON)
        # instead of crashing obscurely later in describe()/diagnose().
        # Inputs are copied so later mutation of the caller's containers
        # cannot alias into this profile.
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                f"ArchProfile name must be a non-empty string, got {self.name!r}"
            )
        self.name = self.name.strip()
        if self.description is None:
            self.description = ""
        elif not isinstance(self.description, str):
            raise TypeError(
                f"ArchProfile description must be a string, "
                f"got {type(self.description).__name__}"
            )
        self.key_layers = _coerce_str_list(self.key_layers, "key_layers")
        self.detectors = _coerce_str_list(self.detectors, "detectors")
        self.warnings = _coerce_str_list(self.warnings, "warnings")
        self.notes = _coerce_str_list(self.notes, "notes")
        self.baselines = _validate_baselines(self.baselines)

    def diagnose(self, state_dict, meta=None, verbose=False):
        """Run profile-specific diagnosis on a state dict.

        Only runs the detectors listed in self.detectors, then filters out
        any findings whose conditions appear in self.warnings (false positives).
        """
        from model_clinic.clinic import REGISTRY, post_detect_dtype_mismatch, \
            post_detect_attention_imbalance, post_detect_head_redundancy, \
            post_detect_representation_drift, post_detect_model_aging, \
            _is_metadata_tensor

        if state_dict is None:
            state_dict = {}
        if not isinstance(state_dict, Mapping):
            raise TypeError(
                f"state_dict must be a mapping of tensor names to tensors, "
                f"got {type(state_dict).__name__}"
            )
        if state_dict:
            require_model_weights(state_dict)
        context = {"meta": meta or {}}
        context.setdefault(
            "_all_tensor_names",
            {n for n in state_dict.keys() if isinstance(n, str)},
        )

        allowed = set(_safe_str_list(self.detectors))
        findings = []

        # Run per-tensor detectors that match our allowed set
        seen_detectors = set()
        for condition, detector in REGISTRY._detectors.items():
            if condition.startswith("_"):
                # Always run collector detectors (e.g. _collect_layer_norms)
                pass
            elif condition not in allowed:
                continue
            detector_id = id(detector)
            if detector_id in seen_detectors:
                continue
            seen_detectors.add(detector_id)
            if verbose:
                print(f"  [{self.name}] Checking {condition}...")
            for name, tensor in state_dict.items():
                if not isinstance(name, str):
                    continue
                if not isinstance(tensor, torch.Tensor):
                    continue
                if _is_metadata_tensor(name, tensor):
                    continue
                results = detector(name, tensor, context)
                if results:
                    findings.extend(results)

        # Post-scan detectors (only if relevant conditions are in our set)
        _post_detectors = {
            "dtype_mismatch": post_detect_dtype_mismatch,
            "attention_imbalance": post_detect_attention_imbalance,
            "head_redundancy": post_detect_head_redundancy,
            "representation_drift": post_detect_representation_drift,
            "model_aging": post_detect_model_aging,
        }
        for cond, post_fn in _post_detectors.items():
            if cond in allowed:
                if verbose:
                    print(f"  [{self.name}] Post-check {cond}...")
                findings.extend(post_fn(context))

        # Filter out suppressed conditions (false positives for this arch)
        suppressed = set(_safe_str_list(self.warnings))
        findings = [f for f in findings if f.condition not in suppressed]

        return findings

    def describe(self) -> str:
        """Return a human-readable description of this profile."""
        key_layers = _safe_str_list(self.key_layers)
        detectors = _safe_str_list(self.detectors)
        warnings = _safe_str_list(self.warnings)
        notes = _safe_str_list(self.notes)
        lines = [
            f"Architecture Profile: {self.name}",
            f"  {self.description}",
            "",
            f"  Key layers: {', '.join(key_layers)}",
            f"  Detectors ({len(detectors)}): {', '.join(detectors)}",
        ]
        if warnings:
            lines.append(f"  Suppressed (normal for {self.name}): {', '.join(warnings)}")
        if notes:
            lines.append("")
            for note in notes:
                lines.append(f"  Note: {note}")
        return "\n".join(lines)

    def healthy_baselines(self) -> dict:
        """Return expected healthy metric ranges for this architecture.

        Returns a deep copy so callers mutating nested ranges cannot
        corrupt this profile (or the shared registry entry).
        """
        if not isinstance(self.baselines, dict):
            return {}
        return copy.deepcopy(self.baselines)

    def check_baselines(self, state_dict) -> list:
        """Evaluate this profile's baselines against a state dict.

        Returns one dict per *computable* baseline metric found in
        ``self.baselines``: ``{metric, actual, min, max, within}``.
        Computable metrics: ``per_element_norm`` (global RMS over all float
        tensors), ``norm_weight_mean`` (mean of 1-D *norm* tensor values),
        ``kurtosis`` (max excess kurtosis over tensors with >= 289 elements),
        and ``dead_neuron_fraction`` (zero rows over 2-D rows). Baseline keys
        outside that set are skipped here (they need runtime context this
        static check does not have). Metrics that cannot be computed from
        the given tensors are omitted rather than guessed. A missing or
        non-mapping ``state_dict`` likewise yields ``[]``.
        """
        if not isinstance(state_dict, Mapping):
            return []
        if not isinstance(self.baselines, dict):
            return []
        tensors = [(n, t) for n, t in state_dict.items()
                   if isinstance(t, torch.Tensor) and t.is_floating_point()]
        if not tensors or not self.baselines:
            return []
        computed = {}
        # per_element_norm: global RMS
        total_sq = 0.0
        total_n = 0
        for _n, t in tensors:
            flat = t.detach().float().reshape(-1)
            finite = flat[torch.isfinite(flat)]
            total_sq += float((finite * finite).sum().item())
            total_n += int(finite.numel())
        if total_n:
            computed["per_element_norm"] = (total_sq / total_n) ** 0.5
        # norm_weight_mean
        norm_means = [float(t.detach().float().mean().item())
                      for n, t in tensors if isinstance(n, str)
                      and t.dim() == 1 and "norm" in n.lower() and t.numel()]
        if norm_means:
            computed["norm_weight_mean"] = sum(norm_means) / len(norm_means)
        # kurtosis + dead rows in one pass
        max_kurtosis = None
        dead = 0
        rows = 0
        for _n, t in tensors:
            flat = t.detach().float().reshape(-1)
            finite = flat[torch.isfinite(flat)]
            if finite.numel() >= 289:
                std = finite.std()
                if std.item() > 1e-12:
                    kurt = float(((finite - finite.mean()) ** 4).mean().item() / std.item() ** 4) - 3.0
                    max_kurtosis = kurt if max_kurtosis is None else max(max_kurtosis, kurt)
            if t.dim() == 2:
                rows += t.shape[0]
                dead += int((t.detach().float().norm(dim=1) == 0).sum().item())
        if max_kurtosis is not None:
            computed["kurtosis"] = max_kurtosis
        if rows:
            computed["dead_neuron_fraction"] = dead / rows

        results = []
        for metric, rng in self.baselines.items():
            if metric not in computed:
                continue
            if not isinstance(rng, Mapping):
                # Malformed range (mutated after construction): omit the
                # metric rather than crash or guess a bound.
                continue
            actual = computed[metric]
            lo = _valid_bound(rng.get("min"))
            hi = _valid_bound(rng.get("max"))
            within = (lo is None or actual >= lo) and (hi is None or actual <= hi)
            results.append({"metric": metric, "actual": actual, "min": lo, "max": hi, "within": within})
        return results


# ---- Profile Definitions -----------------------------------------------

_LLM_PROFILE = ArchProfile(
    name="llm",
    description="Large Language Model profile (GPT, LLaMA, Qwen, Mistral, etc.)",
    key_layers=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "layernorm", "rmsnorm", "input_layernorm", "post_attention_layernorm",
    ],
    detectors=[
        "dead_neurons",
        "exploding_norm",
        "vanishing_norm",
        "norm_drift",
        "head_redundancy",
        "identical_rows",
        "heavy_tails",
        "gradient_noise",
        "nan_inf",
        "stuck_gate_closed",
        "stuck_gate_open",
    ],
    baselines={
        "per_element_norm": {"min": 0.01, "max": 5.0},
        "norm_weight_mean": {"min": 0.8, "max": 11.0},
        "kurtosis": {"max": 300},
        "dead_neuron_fraction": {"max": 0.05},
        "head_cosine_similarity": {"max": 0.95},
    },
    warnings=[
        "quantization_degradation",  # bf16 is standard in LLMs, not a defect
    ],
    notes=[
        "Qwen2.5-0.5B-Instruct baseline: ~90/A after threshold calibration",
        "bf16 is the standard dtype for modern LLMs -- quantization_degradation is suppressed",
    ],
)

_VIT_PROFILE = ArchProfile(
    name="vit",
    description="Vision Transformer profile (ViT, DeiT, BEiT, etc.)",
    key_layers=[
        "patch_embed", "cls_token", "pos_embed",
        "attn", "qkv", "proj",
        "mlp", "fc1", "fc2",
        "norm", "layernorm",
    ],
    detectors=[
        "dead_neurons",
        "exploding_norm",
        "attention_imbalance",
        "head_redundancy",
        "saturated_weights",
        "nan_inf",
        "identical_rows",
    ],
    baselines={
        "per_element_norm": {"min": 0.01, "max": 8.0},  # ViT norms run larger
        "norm_weight_mean": {"min": 0.5, "max": 2.0},
        "patch_embed_norm_cv": {"max": 0.5},  # patch embedding norms should be tight
        "head_cosine_similarity": {"max": 0.90},  # heads should be diverse
    },
    warnings=[],
    notes=[
        "ViT norms are typically larger than LLM norms",
        "Patch embedding norms should be tightly distributed",
        "Attention heads should show diverse patterns across spatial positions",
    ],
)

_DIFFUSION_PROFILE = ArchProfile(
    name="diffusion",
    description="Diffusion model profile (Stable Diffusion, SDXL, etc.)",
    key_layers=[
        "conv", "conv_in", "conv_out",
        "time_embed", "time_emb", "timestep_embedding",
        "attn", "attention", "to_q", "to_k", "to_v",
        "norm", "group_norm", "groupnorm",
    ],
    detectors=[
        "dead_neurons",
        "exploding_norm",
        "vanishing_norm",
        "nan_inf",
        "norm_drift",
        "identical_rows",
    ],
    baselines={
        "per_element_norm": {"min": 0.001, "max": 10.0},  # conv weights vary more
        "norm_weight_mean": {"min": 0.5, "max": 2.0},
        "time_embed_diversity": {"min": 0.1},  # time embeddings should be diverse
    },
    warnings=[
        "quantization_degradation",  # many diffusion models are fp16
    ],
    notes=[
        "Conv weight norms vary more than linear layers",
        "Time embedding should have diverse representations across timesteps",
        "fp16 is standard for diffusion inference -- quantization findings suppressed",
    ],
)

# ---- Registry -----------------------------------------------------------

_PROFILES = {
    "llm": _LLM_PROFILE,
    "vit": _VIT_PROFILE,
    "diffusion": _DIFFUSION_PROFILE,
}


def get_profile(name: str) -> ArchProfile:
    """Get a named architecture profile.

    Args:
        name: One of "llm", "vit", "diffusion". Matching is
            case-insensitive and ignores surrounding whitespace.

    Returns:
        A copy of the ArchProfile for the requested architecture, so
        caller-side mutation cannot corrupt the shared registry entry.

    Raises:
        ValueError: If the profile name is not recognized. This includes
            empty/whitespace-only names, non-string values (``None``,
            numbers, unhashable containers), and path-like strings such
            as ``"../llm"`` — names are registry keys only and are never
            interpreted as filesystem paths.
    """
    available = ", ".join(sorted(_PROFILES.keys()))
    if not isinstance(name, str):
        raise ValueError(f"Unknown profile: {name!r}. Available: {available}")
    profile = _PROFILES.get(name.strip().casefold())
    if profile is None:
        raise ValueError(f"Unknown profile: {name!r}. Available: {available}")
    return copy.deepcopy(profile)


def auto_detect_profile(state_dict) -> Optional[ArchProfile]:
    """Heuristically detect the architecture profile from tensor names.

    Checks tensor names for architecture-specific patterns:
    - LLM: self_attn, q_proj, k_proj, gate_proj, lm_head
    - ViT: patch_embed, cls_token, pos_embed
    - Diffusion: time_embed, unet, conv_in, timestep

    Returns:
        Matching ArchProfile (a copy, as in :func:`get_profile`), or None
        if no match — including when ``state_dict`` is None, not a
        mapping, or has no string keys.
    """
    if not isinstance(state_dict, Mapping):
        return None
    names_lower = {n.casefold() for n in state_dict.keys() if isinstance(n, str)}
    joined = " ".join(names_lower)

    # Score each profile by keyword matches
    _KEYWORDS = {
        "vit": ["patch_embed", "cls_token", "pos_embed"],
        "diffusion": ["time_embed", "time_emb", "unet", "conv_in", "timestep"],
        "llm": ["self_attn", "q_proj", "k_proj", "gate_proj", "lm_head",
                 "o_proj", "up_proj", "down_proj"],
    }

    scores = {}
    for profile_name, keywords in _KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in joined)
        scores[profile_name] = score

    # Return the highest-scoring profile if it matched at least 2 keywords
    best = max(scores, key=scores.get)
    if scores[best] >= 2:
        return get_profile(best)

    return None


def list_profiles() -> list:
    """Return list of available profile names."""
    return sorted(_PROFILES.keys())
