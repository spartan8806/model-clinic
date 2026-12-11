"""Run the composite action's exam once and publish its score."""

import argparse
import math
import os
import shlex
import shutil
import sys
from contextlib import redirect_stdout

from model_clinic.clinic import build_parser, run_exam


def _required_env(parser, name):
    value = os.environ.get(name)
    if not value:
        parser.error(f"{name} environment variable is required")
    return value


def main():
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers(required=True))
    output_format = _required_env(parser, "HEALTH_FORMAT")
    if output_format not in {"text", "json"}:
        parser.error("format must be text or json")
    try:
        threshold = int(_required_env(parser, "HEALTH_THRESHOLD"))
    except ValueError:
        parser.error("threshold must be a whole number")
    if not 0 <= threshold <= 100:
        parser.error("threshold must be between 0 and 100")
    # Validate the rest up front: fail fast before running the exam rather
    # than KeyErroring (or publishing nothing) after it.
    model_path = _required_env(parser, "MODEL_PATH")
    github_output = _required_env(parser, "GITHUB_OUTPUT")

    extra = shlex.split(os.environ.get("EXAM_ARGS", ""))
    args = parser.parse_args(["exam", *extra, "--", model_path])
    if output_format == "json":
        args.json = True
        with open("health-report.json", "w+", encoding="utf-8") as report:
            with redirect_stdout(report):
                raw_score = run_exam(args).overall
            report.seek(0)
            shutil.copyfileobj(report, sys.stdout)
    else:
        raw_score = run_exam(args).overall

    # Sanitize before publishing or gating. NaN comparisons are always
    # False, so a naive `score < threshold` gate would silently PASS a
    # NaN (or crash on a non-numeric score). Fail closed instead.
    try:
        numeric_score = float(raw_score)
    except (TypeError, ValueError, OverflowError):
        numeric_score = math.nan
    is_valid = math.isfinite(numeric_score)
    score = max(0, min(100, round(numeric_score))) if is_valid else 0

    with open(github_output, "a", encoding="utf-8") as output:
        print(f"health_score={score}", file=output)
    if not is_valid:
        print(
            f"::error::Model health score {raw_score!r} is not a finite "
            f"number; treating as 0, below threshold {threshold}"
        )
        return 1
    if numeric_score < threshold or score < threshold:
        print(f"::error::Model health score {raw_score} is below threshold {threshold}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
