"""Report: Generate an HTML diagnostic report.

Usage:
    model-clinic report checkpoint.pt
    model-clinic report checkpoint.pt --output report.html
    model-clinic report model_name --hf
    model-clinic report checkpoint.pt --runtime
    model-clinic report checkpoint.pt --debug
"""

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from model_clinic._loader import load_state_dict, load_model, build_meta
from model_clinic.clinic import diagnose, prescribe, diagnose_runtime
from model_clinic._health_score import compute_health_score
from model_clinic._report import generate_report

# Errors a user can hit with a bad/missing/corrupt checkpoint or an
# unwritable output path. main() turns these into a clean exit instead
# of a traceback (mirrors the other _tools CLIs and cli.main's ValueError
# handling, extended to the OSError/RuntimeError/ImportError cases the
# loader actually raises).
_ERRORS = (ImportError, OSError, RuntimeError, ValueError)


def _auto_filename(model_path):
    """Generate report filename from model name + datetime."""
    # Extract a clean name from the model path
    base = os.path.basename(str(model_path))
    # Remove extensions
    name = re.sub(r'\.(pt|pth|safetensors|bin|ckpt)$', '', base)
    # Clean up characters that are bad in filenames
    name = re.sub(r'[^\w\-.]', '_', name)
    # Truncate long names
    if len(name) > 60:
        name = name[:60]
    # A bare extension (".pt"), "..", or empty basename would otherwise
    # produce a leading-dot filename like "._2026-....html".
    name = name.strip(".") or "report"
    now = datetime.now().strftime("%Y-%m-%d_%H%M")
    return f"{name}_{now}.html"


def _validate_output_path(model_path, output_path):
    """Refuse outputs that would clobber the input or cannot be written.

    Raises ValueError with a user-facing message, checked *before* the
    expensive load/diagnose so a bad --output fails fast (and never
    destroys the checkpoint being reported on).
    """
    out = Path(output_path)
    if out.is_dir():
        raise ValueError(f"Output path is a directory: {output_path}")
    parent = out.parent
    if not parent.exists():
        raise ValueError(f"Output directory does not exist: {parent}")
    if not parent.is_dir():
        raise ValueError(f"Output directory is not a directory: {parent}")
    source = Path(model_path)
    if source.is_file():
        try:
            same = out.resolve() == source.resolve()
        except OSError:
            same = str(out) == str(source)
        if same:
            raise ValueError(
                "Output path is the same file as the checkpoint; "
                f"refusing to overwrite it: {output_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate an HTML model-clinic report"
    )
    parser.add_argument("model", help="Path to .pt checkpoint or HF model name")
    parser.add_argument("--output", "-o", default=None,
                        help="Output HTML path (default: auto-generated from model name + timestamp)")
    parser.add_argument("--hf", action="store_true",
                        help="Load as HuggingFace model")
    parser.add_argument("--runtime", action="store_true",
                        help="Include runtime diagnostics (requires transformers)")
    parser.add_argument("--debug", action="store_true",
                        help="Include debug section with raw detector data for verification")
    args = parser.parse_args(argv)
    if not str(args.model).strip():
        parser.error("model path must not be empty")

    # Auto-generate filename if not specified
    output_path = args.output or _auto_filename(args.model)

    try:
        _validate_output_path(args.model, output_path)

        print(f"Loading: {args.model}")
        state_dict, raw_meta = load_state_dict(args.model, hf=args.hf)
        raw_meta = raw_meta or {}
        if not state_dict:
            raise ValueError(
                f"Cannot assess {args.model}: checkpoint contains no tensors.")
        meta = build_meta(state_dict, source=raw_meta.get("source") or "unknown",
                          extra=raw_meta)

        print("Diagnosing...")
        findings = diagnose(state_dict, meta=raw_meta)

        if args.runtime:
            print("Running runtime diagnostics...")
            model = None
            try:
                model, tokenizer, device = load_model(args.model, hf=args.hf)
                findings.extend(diagnose_runtime(model, tokenizer, device))
            finally:
                del model

        prescriptions = prescribe(findings)
        health = compute_health_score(findings)

        print(f"Generating report -> {output_path}")
        generate_report(state_dict, findings, prescriptions, health, meta,
                        output_path, debug=args.debug)
    except _ERRORS as error:
        print(f"model-clinic: error: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"Done. Open {output_path} in a browser.")


if __name__ == "__main__":
    main()
