"""Unified model/state_dict loader for model-clinic.

Handles:
- HuggingFace models (by name or local path)
- PyTorch .pt/.pth checkpoints (various formats)
- Safetensors files
- Composite checkpoints (multiple nested state dicts)
- ONNX models (requires: pip install model-clinic[onnx])
- TensorRT engine files (requires: tensorrt; weight extraction limited)
"""

import os
import sys
import tempfile
from pathlib import Path

import torch

from model_clinic._types import ModelMeta
from model_clinic._utils import device_auto, infer_model_shape, require_model_weights

# File extensions for format detection
_PYTORCH_EXTS = {".pt", ".pth", ".bin"}
_SAFETENSORS_EXTS = {".safetensors"}
_ONNX_EXTS = {".onnx"}
_TENSORRT_EXTS = {".engine", ".trt"}
_GGUF_EXTS = {".gguf"}


def _is_hf_model(path):
    """Auto-detect if path is a HuggingFace model (directory or hub name)."""
    p = Path(path)
    if p.is_dir():
        # HF local dir has config.json
        return (p / "config.json").exists()
    # Hub name: contains "/" but isn't a file path
    if "/" in str(path) and not p.exists():
        return True
    return False


def _is_safetensors(path):
    """Check if path is a safetensors file."""
    return Path(path).suffix.lower() == ".safetensors"


def _load_safetensors(path):
    """Load safetensors file."""
    try:
        from safetensors.torch import load_file
        return load_file(path), {}
    except ImportError:
        raise ImportError("Install safetensors: pip install safetensors")


def load_onnx(path: str) -> dict:
    """Load an ONNX model and extract initializers as a state dict.

    ONNX initializers are the trained weights. We extract them as
    numpy arrays converted to torch tensors.

    Returns dict of {name: torch.Tensor} compatible with diagnose().

    Requires: onnx (optional dep). Raises ImportError with helpful message if
    not installed.
    """
    try:
        import onnx
        import numpy as np
        from onnx import numpy_helper
    except (ImportError, AttributeError):
        raise ImportError(
            "ONNX support requires onnx: pip install model-clinic[onnx]"
        )

    model = onnx.load(path)
    state_dict = {}
    for initializer in model.graph.initializer:
        arr = numpy_helper.to_array(initializer)
        state_dict[initializer.name] = torch.from_numpy(arr.copy())
    return state_dict


def load_tensorrt(path: str) -> dict:
    """Attempt to extract weights from a TensorRT engine file.

    TensorRT engines are compiled binaries. Weight extraction is limited —
    the serialized engine does not expose raw weight tensors directly.
    This function provides basic metadata inspection only.

    Returns a minimal dict with metadata tensors for health checking.

    Raises ImportError if tensorrt is not installed.
    Raises NotImplementedError with explanation when weight data cannot be
    extracted (which is the case for standard serialized engines).
    """
    try:
        import tensorrt as trt
    except ImportError:
        raise ImportError(
            "TensorRT support requires the tensorrt package.\n"
            "Install it from NVIDIA: https://developer.nvidia.com/tensorrt\n"
            "Or via pip (if your platform supports it): pip install tensorrt"
        )

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(path, "rb") as f:
        engine_data = f.read()

    engine = runtime.deserialize_cuda_engine(engine_data)
    if engine is None:
        raise RuntimeError(
            f"TensorRT failed to deserialize engine from {path}. "
            "The file may be corrupt or built for a different TensorRT/CUDA version."
        )

    # Collect layer metadata as tensors where possible.
    # TensorRT engines do not expose raw weight arrays via the Python API;
    # weights are fused, optimized, and stored in an opaque binary format.
    # We record binding shapes as 1-D int64 tensors so that basic metadata
    # checks (num_tensors, shape info) are still useful.
    meta = {}
    if hasattr(engine, "num_io_tensors"):
        # TensorRT 10+ API (the binding API was removed in TRT 10).
        names = [engine.get_io_tensor_name(i) for i in range(engine.num_io_tensors)]
        shapes = [tuple(engine.get_tensor_shape(name)) for name in names]
    else:
        # TensorRT 8/9 legacy binding API.
        names = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
        shapes = [tuple(engine.get_binding_shape(i)) for i in range(engine.num_bindings)]
    for name, shape in zip(names, shapes):
        # Store shape as a tensor for compatibility with build_meta
        meta[f"binding/{name}/shape"] = torch.tensor(list(shape), dtype=torch.int64)

    if not meta:
        raise NotImplementedError(
            "No binding information could be extracted from this TensorRT engine.\n"
            "TensorRT engines store weights in an opaque compiled format; direct\n"
            "weight extraction is not supported. To analyze weights, export the\n"
            "original model to ONNX and use: model-clinic exam model.onnx"
        )

    # Surface a clear warning that these are only binding metadata, not weights.
    meta["__tensorrt_note__/weights_not_extractable"] = torch.tensor([1], dtype=torch.int8)
    return meta


def _extract_composite_params(checkpoint):
    """Extract params from composite checkpoint with multiple state dicts."""
    params = {}
    for section in ["memory_state_dict", "bridge_state_dict", "act_state_dict",
                    "drives_state_dict", "state_injection_state_dict",
                    "qwen_lora_state_dict"]:
        if section in checkpoint:
            for k, v in checkpoint[section].items():
                if isinstance(v, torch.Tensor):
                    params[f"{section}/{k}"] = v

    if "wrapper_state_dict" in checkpoint:
        ws = checkpoint["wrapper_state_dict"]
        for sub in ["layers", "norm"]:
            if sub in ws and isinstance(ws[sub], dict):
                for k, v in ws[sub].items():
                    if isinstance(v, torch.Tensor):
                        params[f"wrapper/{sub}/{k}"] = v
        for k in ["gate", "pre_memory_gate", "state_gate"]:
            if k in ws and isinstance(ws[k], torch.Tensor):
                params[f"wrapper/{k}"] = ws[k]

    if "persistent_state" in checkpoint:
        params["persistent_state"] = checkpoint["persistent_state"]

    return params, checkpoint.get("extra", {})


def _extract_generic_params(checkpoint):
    """Extract params from generic checkpoint dict."""
    # Try known section keys
    for key in ["model_state_dict", "state_dict"]:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key], {}

    # Flatten: top-level tensors + one level of nested dicts
    sd = {}
    for k, v in checkpoint.items():
        if isinstance(v, torch.Tensor):
            sd[k] = v
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if isinstance(v2, torch.Tensor):
                    sd[f"{k}/{k2}"] = v2
    return sd, {}


def _torch_load_safe(path):
    """torch.load with ``weights_only=True``.

    A failed safe load used to fall back to ``weights_only=False``, which is
    pickle code execution on an untrusted checkpoint. That fallback now
    requires the explicit opt-in env var ``MODEL_CLINIC_ALLOW_UNSAFE_PICKLE=1``
    (only for checkpoints from a source you fully trust).
    """
    if os.environ.get("MODEL_CLINIC_ALLOW_UNSAFE_PICKLE") == "1":
        return torch.load(path, map_location="cpu", weights_only=False)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError(
            f"Could not safely load {path} with weights_only=True ({error}). "
            "The checkpoint may contain pickled Python objects beyond tensors. "
            "Re-save it from a trusted source with torch.save(tensor_dict) or "
            "safetensors, or — only if you fully trust this file — set "
            "MODEL_CLINIC_ALLOW_UNSAFE_PICKLE=1 to allow pickle loading."
        ) from error


def load_state_dict(path, hf=False):
    """Load parameters from any supported format.

    Supported formats (auto-detected by extension):
    - .pt / .pth / .bin  — PyTorch checkpoint
    - .safetensors        — Safetensors
    - .onnx               — ONNX model (requires: pip install model-clinic[onnx])
    - .engine / .trt      — TensorRT engine (requires: tensorrt; metadata only)
    - .gguf               — Not supported; see 'model-clinic convert' for guidance

    Returns:
        (state_dict, meta_dict): Flat dict of name->Tensor, plus metadata.
    """
    state_dict, meta = _read_state_dict(path, hf)
    if meta.get("source") != "tensorrt":
        require_model_weights(state_dict)
    return state_dict, meta


def _read_state_dict(path, hf):
    # Auto-detect HF
    if hf or _is_hf_model(path):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32
        )
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        del model
        return sd, {"source": "huggingface"}

    # Safetensors
    if _is_safetensors(path):
        sd, meta = _load_safetensors(path)
        return sd, {"source": "safetensors", **meta}

    # Determine extension for format routing
    ext = Path(path).suffix.lower()

    # GGUF — not supported, provide helpful message
    if ext in _GGUF_EXTS:
        raise NotImplementedError(
            "model-clinic does not directly analyze GGUF files.\n"
            "To analyze, convert first:\n"
            "  pip install llama-cpp-python\n"
            "  python -c \"from llama_cpp import Llama; m = Llama('model.gguf'); m.save_state()\"\n\n"
            "Supported formats: .pt .pth .bin .safetensors .onnx\n"
            "For a full conversion guide run: model-clinic convert model.gguf"
        )

    # ONNX
    if ext in _ONNX_EXTS:
        sd = load_onnx(path)
        return sd, {"source": "onnx"}

    # TensorRT
    if ext in _TENSORRT_EXTS:
        sd = load_tensorrt(path)
        return sd, {"source": "tensorrt", "note": "metadata only — weights not extractable"}

    # Check file exists before trying PyTorch load
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    # PyTorch checkpoint — try weights_only=True first (safer, avoids segfaults on Python 3.14+)
    checkpoint = _torch_load_safe(path)

    # Composite format (multiple named state dicts)
    if isinstance(checkpoint, dict) and checkpoint.get("model_type") in ("ATLESQwen", "composite"):
        params, extra = _extract_composite_params(checkpoint)
        return params, {"source": "composite", **extra}

    # Generic checkpoint
    if isinstance(checkpoint, dict):
        params, extra = _extract_generic_params(checkpoint)
        return params, {"source": "checkpoint", **extra}

    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def load_model(path, hf=False, device=None, trust_remote_code=False):
    """Load a full model + tokenizer for generation testing.

    ``trust_remote_code`` defaults to False: only pass True for a model repo
    whose custom code you have reviewed, since it executes that code.

    Returns:
        (model, tokenizer, device_str)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or device_auto()

    if hf or _is_hf_model(path):
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, trust_remote_code=trust_remote_code
        ).to(device)
        model.eval()
        return model, tokenizer, device

    raise RuntimeError(
        f"Cannot load {path} as a runnable model. "
        f"Use --hf for HuggingFace models, or ensure the model architecture is available."
    )


def build_meta(state_dict, source="unknown", extra=None):
    """Build ModelMeta from a state dict."""
    extra = extra or {}
    hidden, layers, vocab = infer_model_shape(state_dict)
    num_params = sum(t.numel() for t in state_dict.values() if isinstance(t, torch.Tensor))
    num_tensors = sum(1 for t in state_dict.values() if isinstance(t, torch.Tensor))

    return ModelMeta(
        source=source,
        num_params=num_params,
        num_tensors=num_tensors,
        hidden_size=hidden,
        num_layers=layers,
        vocab_size=vocab,
        extra=extra,
    )


def _tensor_differs(new, old) -> bool:
    """True when *new* is not exactly *old* (NaN-aware for float tensors)."""
    if not (isinstance(new, torch.Tensor) and isinstance(old, torch.Tensor)):
        return new is not old and new != old
    if new.shape != old.shape or new.dtype != old.dtype:
        return True
    if new.is_floating_point() or new.is_complex():
        return not torch.allclose(new, old, rtol=0, atol=0, equal_nan=True)
    return not torch.equal(new, old)


def save_state_dict(state_dict, original_path, output_path, *, hf=False):
    """Save modified state dict back into the original checkpoint format.

    Returns the number of tensors actually changed relative to the original
    checkpoint. A ``.safetensors`` output saves named weights, preserving
    file metadata from a Safetensors original. A PyTorch-to-PyTorch save
    also preserves the checkpoint wrapper. For a HuggingFace original, a
    suffix-less output path saves a full HF folder via ``save_pretrained``,
    and any other output (e.g. ``.pt``) saves the bare state dict —
    reloading that needs the model class, as before.

    Raises ValueError when *output_path* is the same file/folder as the
    original: saves never overwrite their source in place.
    """
    try:
        same = Path(original_path).resolve() == Path(output_path).resolve()
    except OSError:
        same = str(original_path) == str(output_path)
    if same:
        raise ValueError(
            "Output path must differ from the source checkpoint; "
            "refusing to overwrite it in place.")

    patched = 0
    metadata = None
    if _is_safetensors(original_path):
        from safetensors import safe_open

        state_dict = dict(state_dict)
        with safe_open(str(original_path), framework="pt") as original:
            metadata = original.metadata()
            for key in original.keys():
                if key not in state_dict:
                    state_dict[key] = original.get_tensor(key)
                elif _tensor_differs(state_dict[key], original.get_tensor(key)):
                    patched += 1

    if _is_safetensors(output_path):
        from safetensors.torch import save_file

        weights = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
        # The format stores each named tensor independently, including tied weights.
        storage_seen = set()
        for key, weight in weights.items():
            value = weight.detach().cpu().contiguous()
            storage = value.untyped_storage().data_ptr()
            weights[key] = value.clone() if storage in storage_seen else value
            storage_seen.add(storage)
        # Build the entire file before replacing a possibly memory-mapped input.
        with tempfile.NamedTemporaryFile(dir=Path(output_path).parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            save_file(weights, str(temp_path), metadata=metadata)
            os.replace(temp_path, output_path)
        finally:
            temp_path.unlink(missing_ok=True)
        return patched

    if _is_safetensors(original_path):
        torch.save(state_dict, output_path)
        return patched

    if hf or _is_hf_model(original_path):
        if Path(output_path).suffix == "":
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(original_path, torch_dtype=torch.float32)
            orig_sd = model.state_dict()
            patched = sum(
                1 for k, v in state_dict.items()
                if k not in orig_sd or _tensor_differs(v, orig_sd[k]))
            model.load_state_dict(state_dict, strict=False)
            model.save_pretrained(str(output_path))
            del model
        else:
            orig_sd, _meta = load_state_dict(original_path, hf=hf)
            patched = sum(
                1 for k, v in state_dict.items()
                if k not in orig_sd or _tensor_differs(v, orig_sd[k]))
            torch.save(state_dict, output_path)
        return patched

    checkpoint = _torch_load_safe(original_path)
    patched = 0

    for name, tensor in state_dict.items():
        # Direct top-level tensor
        if name in checkpoint and isinstance(checkpoint[name], torch.Tensor):
            if _tensor_differs(tensor, checkpoint[name]):
                patched += 1
            checkpoint[name] = tensor
            continue

        # Inside known dict sections
        patched_here = False
        for section_key in ["model_state_dict", "state_dict"]:
            if section_key in checkpoint and isinstance(checkpoint[section_key], dict):
                if name in checkpoint[section_key]:
                    if _tensor_differs(tensor, checkpoint[section_key][name]):
                        patched += 1
                    checkpoint[section_key][name] = tensor
                    patched_here = True
                    break
        if patched_here:
            continue  # already patched above; do not recount via composite path

        # Composite "section/key" format
        parts = name.split("/", 1)
        if len(parts) == 2 and parts[0] in checkpoint:
            section = checkpoint[parts[0]]
            if isinstance(section, dict):
                subparts = parts[1].split("/", 1)
                if len(subparts) == 2 and subparts[0] in section:
                    if isinstance(section[subparts[0]], dict):
                        if subparts[1] not in section[subparts[0]] or _tensor_differs(
                                tensor, section[subparts[0]][subparts[1]]):
                            patched += 1
                        section[subparts[0]][subparts[1]] = tensor
                    else:
                        if parts[1] not in section or _tensor_differs(tensor, section[parts[1]]):
                            patched += 1
                        section[parts[1]] = tensor
                else:
                    if parts[1] not in section or _tensor_differs(tensor, section[parts[1]]):
                        patched += 1
                    section[parts[1]] = tensor

    torch.save(checkpoint, output_path)
    return patched
