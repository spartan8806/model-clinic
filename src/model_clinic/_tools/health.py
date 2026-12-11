"""Health: quick model health check.

Delegates to the core clinic (``diagnose`` + ``compute_health_score``) so
thresholds and conditions never drift from ``model-clinic exam``. This
tool keeps its compact output shape and adds the core health score.

Usage:
    model-health checkpoint.pt
    model-health checkpoint.pt --verbose
    model-health Qwen/Qwen2.5-0.5B-Instruct --hf
"""

import argparse
import json

import torch

from model_clinic._health_score import compute_health_score
from model_clinic._loader import build_meta, load_state_dict
from model_clinic.clinic import diagnose


class HealthReport:
    """Issues collected for display, derived from core clinic findings."""

    def __init__(self):
        self.issues = []
        self.stats = {}

    def warn(self, name, msg):
        self.issues.append(("WARN", name, msg))

    def error(self, name, msg):
        self.issues.append(("ERROR", name, msg))

    def info(self, name, msg):
        self.issues.append(("INFO", name, msg))


def _report_from_findings(findings):
    report = HealthReport()
    for f in findings:
        message = f"{f.condition} on {f.param_name}"
        if f.details:
            detail_text = ", ".join(f"{k}={v}" for k, v in list(f.details.items())[:3])
            message += f": {detail_text}"
        if f.severity == "ERROR":
            report.error(f.param_name, message)
        elif f.severity == "INFO":
            report.info(f.param_name, message)
        else:
            report.warn(f.param_name, message)
    return report


def _gate_infos(params):
    """Verbose-only INFO lines for scalar gates (display values, not checks)."""
    lines = []
    for name, tensor in params.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 0:
            continue
        if "gate" not in name.lower():
            continue
        val = tensor.float().item()
        sig = torch.sigmoid(tensor.float()).item()
        lines.append(("INFO", name, f"raw={val:+.4f}, sigmoid={sig:.6f}"))
    return lines


def main():
    parser = argparse.ArgumentParser(description="Model health check")
    parser.add_argument("model", help="Path to .pt checkpoint or HF model name")
    parser.add_argument("--hf", action="store_true", help="Load as HuggingFace model")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show all checks")
    parser.add_argument("--export", type=str, default=None, help="Export report to JSON")
    args = parser.parse_args()

    print(f"Loading: {args.model}")
    params, meta = load_state_dict(args.model, hf=args.hf)

    if meta:
        print(f"Phase: {meta.get('phase', '?')}, Step: {meta.get('step', '?')}")

    model_meta = build_meta(params, source=meta.get("source", "checkpoint"), extra=meta)
    findings = diagnose(params, model_meta)
    health = compute_health_score(findings)
    report = _report_from_findings(findings)
    report.issues.extend(_gate_infos(params))

    total_params = sum(t.numel() for t in params.values() if isinstance(t, torch.Tensor))
    total_tensors = sum(1 for t in params.values() if isinstance(t, torch.Tensor))

    print(f"\n{'='*80}")
    print(f"HEALTH REPORT")
    print(f"{'='*80}")
    print(f"Tensors: {total_tensors:,}  |  Parameters: {total_params:,}")
    print(f"Health score: {health.overall}/100 ({health.grade})")

    errors = [i for i in report.issues if i[0] == "ERROR"]
    warns = [i for i in report.issues if i[0] == "WARN"]
    infos = [i for i in report.issues if i[0] == "INFO"]

    if errors:
        print(f"\n[ERRORS] ({len(errors)})")
        for sev, name, msg in errors:
            print(f"  {name}")
            print(f"    {msg}")

    if warns:
        print(f"\n[WARNINGS] ({len(warns)})")
        for sev, name, msg in warns:
            print(f"  {name}")
            print(f"    {msg}")

    if args.verbose and infos:
        print(f"\n[INFO] ({len(infos)})")
        for sev, name, msg in infos:
            print(f"  {name}: {msg}")

    if not errors and not warns:
        print(f"\nAll clear. No issues detected.")

    print(f"\n{'='*80}")
    if errors:
        print(f"VERDICT: UNHEALTHY ({len(errors)} errors, {len(warns)} warnings)")
    elif warns:
        print(f"VERDICT: OK with {len(warns)} warnings")
    else:
        print(f"VERDICT: HEALTHY")
    print(f"{'='*80}")

    if args.export:
        export = {
            "model": args.model,
            "meta": meta,
            "total_tensors": total_tensors,
            "total_params": total_params,
            "health_score": health.overall,
            "grade": health.grade,
            "errors": len(errors),
            "warnings": len(warns),
            "issues": [{"severity": s, "name": n, "message": m} for s, n, m in report.issues],
        }
        with open(args.export, "w") as f:
            json.dump(export, f, indent=2, default=str)
        print(f"Exported to {args.export}")


if __name__ == "__main__":
    main()
