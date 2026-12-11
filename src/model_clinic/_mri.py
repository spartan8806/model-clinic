"""Model MRI -- deep per-layer analysis using weight matrix decomposition.

Answers "What is each layer actually doing?" using static weight analysis only.
No forward pass required. Uses SVD to compute effective rank, entropy,
stable rank, and other information-theoretic metrics per weight matrix.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import math
import statistics
import warnings

import torch


@dataclass
class LayerMRI:
    """Per-layer MRI analysis result."""
    name: str
    shape: tuple
    dtype: str

    # Rank analysis (via SVD on 2D projection)
    effective_rank: float        # sum(s)/max(s) normalized
    numerical_rank: int          # rank at 1e-6 tolerance
    rank_utilization: float      # numerical_rank / min(shape)
    top_sv_ratio: float          # s[0]/s[1]; inf for rank-1, 0.0 for a zero matrix

    # Information content
    entropy: float               # normalized entropy of singular values
    stable_rank: float           # (||W||_F / ||W||_2)^2

    # Weight distribution
    kurtosis: float
    skewness: float
    sparsity: float              # fraction of near-zero values (< 1e-4)

    # Health flags
    is_low_rank: bool            # rank_utilization < 0.1
    is_degenerate: bool          # numerical_rank < 2
    is_heavy_tailed: bool        # kurtosis > threshold
    is_sparse: bool              # sparsity > 0.5

    # Role inference (heuristic)
    inferred_role: str           # "attention", "mlp_gate", "embedding", "norm", "projection", "unknown"

    # True when rank metrics are unavailable -- SVD raised or returned
    # non-finite values, or the input was empty / contained non-finite
    # values. The float rank metrics are then NaN placeholders (not a real
    # zero spectrum), numerical_rank is 0, and the low-rank/degenerate
    # flags stay False so a failed computation is not misread as a
    # degenerate layer. mri_summary excludes such layers from aggregates.
    svd_failed: bool = False


# Thresholds
_LOW_RANK_THRESHOLD = 0.1
_HEAVY_TAIL_KURTOSIS = 10.0
_SPARSE_THRESHOLD = 0.5
_NEAR_ZERO = 1e-4
_SVD_RANK_TOL = 1e-6
_LARGE_MATRIX_THRESHOLD = 1000


def _infer_role(name: str) -> str:
    """Heuristic role inference from parameter name."""
    nl = name.lower()
    if any(k in nl for k in ("q_proj", "k_proj", "v_proj", "o_proj",
                              "self_attn", "attention")):
        return "attention"
    if any(k in nl for k in ("gate_proj", "gate_up", "mlp.gate")):
        return "mlp_gate"
    if any(k in nl for k in ("embed", "wte", "wpe", "token")):
        return "embedding"
    if any(k in nl for k in ("norm", "layernorm", "rmsnorm", "ln_")):
        return "norm"
    if any(k in nl for k in ("down_proj", "up_proj", "fc1", "fc2",
                              "mlp", "dense", "lm_head", "head")):
        return "projection"
    return "unknown"


def _to_2d(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape tensor to 2D for SVD. Merges leading dims if needed.

    0-dim tensors become 1x1 and 1-D tensors become 1xn row vectors.
    Empty tensors keep a zero leading dim: reshape(-1, 0) is ambiguous
    for a 0-element 1-D tensor, so the zero size is pinned explicitly.
    """
    if tensor.dim() == 0:
        return tensor.reshape(1, 1)
    if tensor.numel() == 0:
        return tensor.reshape(0, tensor.shape[-1])
    if tensor.dim() == 2:
        return tensor
    # Merge all but last dim
    return tensor.reshape(-1, tensor.shape[-1])


def _invalid_layer(name: str, shape: tuple, dtype: str, message: str) -> LayerMRI:
    """LayerMRI for inputs with no definable metrics (empty / non-finite).

    Float metrics are NaN placeholders -- deliberately not 0.0, which
    would be indistinguishable from a real zero-matrix measurement --
    and every health flag is False. ``svd_failed`` labels the result.
    """
    warnings.warn(message, stacklevel=3)
    nan = float("nan")
    return LayerMRI(
        name=name,
        shape=shape,
        dtype=dtype,
        effective_rank=nan,
        numerical_rank=0,
        rank_utilization=nan,
        top_sv_ratio=nan,
        entropy=nan,
        stable_rank=nan,
        kurtosis=nan,
        skewness=nan,
        sparsity=nan,
        is_low_rank=False,
        is_degenerate=False,
        is_heavy_tailed=False,
        is_sparse=False,
        inferred_role=_infer_role(name),
        svd_failed=True,
    )


def _compute_svd(mat: torch.Tensor, use_lowrank: bool = False):
    """Compute singular values of a 2D matrix.

    Uses torch.svd_lowrank for large matrices for speed.
    Returns ``(singular_values, failed)`` where ``failed`` is True only when
    every attempt raised; the values are then zeros and callers must not
    interpret them as a real (degenerate) spectrum.
    """
    m, n = mat.shape
    k = min(m, n)

    if use_lowrank and k > _LARGE_MATRIX_THRESHOLD:
        # Use randomized SVD -- compute top-k singular values
        # q must be <= min(m, n); use at most 300 for speed
        q = min(k, 300)
        try:
            _, s, _ = torch.svd_lowrank(mat, q=q)
            return s, False
        except Exception:
            # Fallback to full SVD
            pass

    # Full SVD
    try:
        s = torch.linalg.svdvals(mat)
        return s, False
    except Exception:
        # Last resort: zeros, but flagged so callers do not read them as real.
        return torch.zeros(k), True


def analyze_layer(name: str, tensor: torch.Tensor) -> LayerMRI:
    """Analyze a single weight tensor and return LayerMRI.

    Args:
        name: parameter name
        tensor: weight tensor. 0-dim tensors are treated as 1x1 and
            1-D tensors as 1xn row vectors; higher dims are merged
            into 2D. Empty tensors and tensors containing NaN/Inf
            values have no definable metrics: they return a LayerMRI
            with ``svd_failed=True``, NaN float metrics, all health
            flags False, and a warning -- never a crash and never
            plausible-looking placeholder numbers.

    Returns:
        LayerMRI with all computed metrics.
    """
    shape = tuple(tensor.shape)
    dtype = str(tensor.dtype)
    t = tensor.detach().float()

    if t.numel() == 0:
        return _invalid_layer(
            name, shape, dtype,
            f"MRI: empty tensor {name} {shape}; rank metrics are placeholders",
        )
    if not torch.isfinite(t).all().item():
        # SVD on NaN raises and on Inf silently returns NaN singular
        # values (with LAPACK noise on stderr); either way no spectrum
        # exists, and the distribution moments are likewise undefined.
        return _invalid_layer(
            name, shape, dtype,
            f"MRI: non-finite values in {name} {shape}; rank metrics are placeholders",
        )

    mat = _to_2d(t)
    m, n = mat.shape
    k = min(m, n)

    # Determine if we should use low-rank SVD
    use_lowrank = max(m, n) > _LARGE_MATRIX_THRESHOLD

    # SVD
    s, svd_failed = _compute_svd(mat, use_lowrank=use_lowrank)
    if not svd_failed and len(s) > 0 and not torch.isfinite(s).all().item():
        # A backend can return garbage singular values instead of raising
        # (e.g. NaN spectrum for Inf input); that is a failure, not data.
        svd_failed = True
    if svd_failed:
        warnings.warn(f"MRI: SVD failed for {name} {tuple(mat.shape)}; rank metrics are placeholders", stacklevel=2)

    if svd_failed:
        # Labelled placeholders: NaN distinguishes "not measured" from a
        # real zero spectrum, which reads effective_rank=0 etc.
        nan = float("nan")
        effective_rank = nan
        numerical_rank = 0
        rank_utilization = nan
        top_sv_ratio = nan
        entropy = nan
        stable_rank = nan
    else:
        s_max = s[0].item() if len(s) > 0 else 0.0

        # Effective rank: sum(s) / max(s). A zero matrix has no spectrum;
        # by convention here its ranks are 0 (see is_degenerate).
        if s_max > 0:
            effective_rank = (s.sum() / s_max).item()
        else:
            effective_rank = 0.0

        # Numerical rank: count of singular values above tolerance
        if s_max > 0:
            tol = _SVD_RANK_TOL * s_max
            numerical_rank = int((s > tol).sum().item())
        else:
            numerical_rank = 0

        # Rank utilization
        rank_utilization = numerical_rank / k if k > 0 else 0.0

        # Top SV ratio: s[0]/s[1]. inf only when a nonzero spectrum has
        # no second singular value (rank-1); a zero matrix is 0/0 and
        # must not read as infinitely dominant, hence 0.0.
        if s_max <= 0:
            top_sv_ratio = 0.0
        elif len(s) >= 2 and s[1].item() > 1e-12:
            top_sv_ratio = (s[0] / s[1]).item()
        else:
            top_sv_ratio = float("inf")

        # Entropy of singular values (normalized)
        if s_max > 0:
            # Normalize to probability distribution
            s_pos = s[s > 0]
            if len(s_pos) > 1:
                p = s_pos / s_pos.sum()
                raw_entropy = -(p * p.log()).sum().item()
                max_entropy = math.log(len(s_pos))
                entropy = raw_entropy / max_entropy if max_entropy > 0 else 0.0
            else:
                entropy = 0.0
        else:
            entropy = 0.0

        # Stable rank: (||W||_F / ||W||_2)^2
        fro_norm = mat.norm("fro").item()
        spectral_norm = s_max
        if spectral_norm > 0:
            stable_rank = (fro_norm / spectral_norm) ** 2
        else:
            stable_rank = 0.0

    # Weight distribution stats. These do not depend on the SVD, so they
    # stay real measurements even when svd_failed. Empty/non-finite inputs
    # never reach here (see _invalid_layer above).
    flat = t.reshape(-1)

    if flat.numel() <= 1:
        # std() with ddof=1 is undefined for a single element (and warns);
        # a lone value has no spread, so both moments are 0 by convention.
        kurtosis = 0.0
        skewness = 0.0
    else:
        # Kurtosis: E[(x-mu)^4] / std^4 - 3
        mu = flat.mean()
        std = flat.std()
        if std.item() > 1e-12:
            centered = flat - mu
            kurtosis = (centered.pow(4).mean() / std.pow(4)).item() - 3.0
            # Skewness: E[(x-mu)^3] / std^3
            skewness = (centered.pow(3).mean() / std.pow(3)).item()
        else:
            kurtosis = 0.0
            skewness = 0.0

    # Sparsity
    sparsity = (flat.abs() < _NEAR_ZERO).float().mean().item()

    # Health flags (rank flags suppressed when SVD failed: placeholders
    # are not evidence; kurtosis/sparsity comparisons are False for NaN)
    is_low_rank = rank_utilization < _LOW_RANK_THRESHOLD and not svd_failed
    is_degenerate = numerical_rank < 2 and not svd_failed
    is_heavy_tailed = kurtosis > _HEAVY_TAIL_KURTOSIS
    is_sparse = sparsity > _SPARSE_THRESHOLD

    # Role
    inferred_role = _infer_role(name)

    return LayerMRI(
        name=name,
        shape=shape,
        dtype=dtype,
        effective_rank=effective_rank,
        numerical_rank=numerical_rank,
        rank_utilization=rank_utilization,
        top_sv_ratio=top_sv_ratio,
        entropy=entropy,
        stable_rank=stable_rank,
        kurtosis=kurtosis,
        skewness=skewness,
        sparsity=sparsity,
        is_low_rank=is_low_rank,
        is_degenerate=is_degenerate,
        is_heavy_tailed=is_heavy_tailed,
        is_sparse=is_sparse,
        inferred_role=inferred_role,
        svd_failed=svd_failed,
    )


def model_mri(
    state_dict: dict,
    max_layers: int = None,
    verbose: bool = False,
) -> List[LayerMRI]:
    """Deep per-layer analysis using SVD decomposition.

    Returns list of LayerMRI, one per tensor with >= 2 dimensions.
    Sorted by name.

    Uses torch.svd_lowrank for large matrices (> 1000x1000) for speed.

    Args:
        state_dict: dict mapping parameter names to tensors.
        max_layers: if set, analyze at most this many layers.
        verbose: if True, print progress during analysis.

    Returns:
        List of LayerMRI objects, sorted by parameter name.
    """
    results = []
    candidates = sorted(
        [(k, v) for k, v in state_dict.items()
         if isinstance(v, torch.Tensor) and v.dim() >= 2],
        key=lambda x: x[0],
    )

    if max_layers is not None:
        candidates = candidates[:max_layers]

    total = len(candidates)
    for i, (name, tensor) in enumerate(candidates):
        if verbose:
            print(f"  [{i+1}/{total}] {name} {list(tensor.shape)}")
        results.append(analyze_layer(name, tensor))

    return results


def mri_summary(mri_results: List[LayerMRI]) -> dict:
    """Summarize MRI results across the model.

    Layers with ``svd_failed`` hold NaN rank placeholders, not
    measurements: they count toward ``total_layers``/``n_svd_failed``
    but are excluded from every aggregate (means, counts, roles,
    information score), and ``analyzed_layers`` counts only layers
    with real measurements.

    Returns dict with:
    - total_layers, analyzed_layers, n_svd_failed
    - mean_rank_utilization, median_rank_utilization
    - n_low_rank, n_degenerate, n_heavy_tailed, n_sparse
    - role_distribution: {"attention": 12, "mlp_gate": 24, ...}
    - information_score: 0-100 (overall information utilization)
    """
    total = len(mri_results)
    valid = [r for r in mri_results if not getattr(r, "svd_failed", False)]
    n_failed = total - len(valid)

    if not valid:
        return {
            "total_layers": total,
            "analyzed_layers": 0,
            "n_svd_failed": n_failed,
            "mean_rank_utilization": 0.0,
            "median_rank_utilization": 0.0,
            "n_low_rank": 0,
            "n_degenerate": 0,
            "n_heavy_tailed": 0,
            "n_sparse": 0,
            "role_distribution": {},
            "information_score": 0,
        }

    n = len(valid)
    rank_utils = [r.rank_utilization for r in valid]

    role_dist = {}
    for r in valid:
        role_dist[r.inferred_role] = role_dist.get(r.inferred_role, 0) + 1

    # Information score: weighted combination of rank utilization and entropy
    # 0-100 scale
    mean_rank_util = statistics.mean(rank_utils)
    mean_entropy = statistics.mean([r.entropy for r in valid])
    # Penalize for degenerate and low-rank layers
    n_degenerate = sum(1 for r in valid if r.is_degenerate)
    n_low_rank = sum(1 for r in valid if r.is_low_rank)
    degen_penalty = (n_degenerate / n) * 30  # up to 30 pts off
    low_rank_penalty = (n_low_rank / n) * 20  # up to 20 pts off

    raw_score = (mean_rank_util * 50 + mean_entropy * 50)
    info_score = max(0, min(100, int(raw_score - degen_penalty - low_rank_penalty)))

    return {
        "total_layers": total,
        "analyzed_layers": n,
        "n_svd_failed": n_failed,
        "mean_rank_utilization": round(mean_rank_util, 4),
        "median_rank_utilization": round(statistics.median(rank_utils), 4),
        "n_low_rank": n_low_rank,
        "n_degenerate": n_degenerate,
        "n_heavy_tailed": sum(1 for r in valid if r.is_heavy_tailed),
        "n_sparse": sum(1 for r in valid if r.is_sparse),
        "role_distribution": role_dist,
        "information_score": info_score,
    }
