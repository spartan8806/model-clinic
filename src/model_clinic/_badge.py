"""HuggingFace Hub health badge generation for model-clinic."""

import math
from urllib.parse import quote
from xml.sax.saxutils import escape as _xml_escape

from model_clinic._types import HealthScore

# ── Color mapping ────────────────────────────────────────────────────────────

GRADE_COLORS = {
    "A": "#4c1",       # bright green
    "B": "#44cc11",    # green
    "C": "#dfb317",    # yellow
    "D": "#fe7d37",    # orange
    "F": "#e05d44",    # red
}

# shields.io color name for URL badges
GRADE_COLOR_NAMES = {
    "A": "brightgreen",
    "B": "green",
    "C": "yellow",
    "D": "orange",
    "F": "red",
}


# ── Sanitizers ───────────────────────────────────────────────────────────────

def _safe_score(value) -> int:
    """Coerce a score to an int in [0, 100]; invalid/non-finite -> 0 (fail-safe)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(v):
        return 0
    return max(0, min(100, round(v)))


def _safe_grade(grade) -> str:
    return grade if isinstance(grade, str) and grade in GRADE_COLORS else "F"


def _md_text(value) -> str:
    """Single-line markdown-safe text: no newlines, escape inline breakers.

    Checkpoint-derived strings (param names, model names) must not be able
    to inject new markdown lines, headings, or table cells into a model card.
    """
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = text.replace("\\", "\\\\")
    for ch in "`|[]*":
        text = text.replace(ch, "\\" + ch)
    return text


# ── SVG generation ───────────────────────────────────────────────────────────

def _text_width(text: str) -> int:
    """Estimate pixel width of text at ~7px/char (Verdana 11px approx)."""
    return len(text) * 7


def generate_badge_svg(health: HealthScore) -> str:
    """Generate a shields.io-compatible flat-style SVG badge.

    Returns an inline SVG string. The badge reads:
        [ model-clinic | 76/100 C ]
    Color on the right side reflects grade.
    """
    label = "model-clinic"
    grade = _safe_grade(health.grade)
    message = f"{_safe_score(health.overall)}/100 {grade}"
    color = GRADE_COLORS.get(grade, "#e05d44")
    # Defense in depth: escape all interpolated text for XML context.
    label = _xml_escape(label)
    message = _xml_escape(message)
    color = _xml_escape(color, {'"': "&quot;"})

    label_w = _text_width(label) + 10   # padding
    message_w = _text_width(message) + 10
    total_w = label_w + message_w

    # Text x-centers for each half
    label_x = label_w // 2 + 1
    message_x = label_w + message_w // 2 - 1

    svg = f"""\
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{total_w}" height="20">
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r">
    <rect width="{total_w}" height="20" rx="3" fill="#fff"/>
  </clipPath>
  <g clip-path="url(#r)">
    <rect width="{label_w}" height="20" fill="#555"/>
    <rect x="{label_w}" width="{message_w}" height="20" fill="{color}"/>
    <rect width="{total_w}" height="20" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="DejaVu Sans,Verdana,Geneva,sans-serif" font-size="110">
    <text x="{label_x * 10}" y="150" fill="#010101" fill-opacity=".3" transform="scale(.1)" textLength="{(label_w - 10) * 10}" lengthAdjust="spacing">{label}</text>
    <text x="{label_x * 10}" y="140" transform="scale(.1)" textLength="{(label_w - 10) * 10}" lengthAdjust="spacing">{label}</text>
    <text x="{message_x * 10}" y="150" fill="#010101" fill-opacity=".3" transform="scale(.1)" textLength="{(message_w - 10) * 10}" lengthAdjust="spacing">{message}</text>
    <text x="{message_x * 10}" y="140" transform="scale(.1)" textLength="{(message_w - 10) * 10}" lengthAdjust="spacing">{message}</text>
  </g>
</svg>"""
    return svg


# ── URL generation ────────────────────────────────────────────────────────────

def generate_badge_url(health: HealthScore) -> str:
    """Generate a shields.io URL for a dynamic badge.

    Returns a URL of the form:
        https://img.shields.io/badge/model--clinic-76%2F100%20C-green
    """
    grade = _safe_grade(health.grade)
    color_name = GRADE_COLOR_NAMES.get(grade, "red")
    label = "model--clinic"  # shields.io uses double-dash for literal hyphen
    message = f"{_safe_score(health.overall)}/100 {grade}"
    encoded_message = quote(message, safe="")
    return f"https://img.shields.io/badge/{label}-{encoded_message}-{color_name}"


# ── Model card markdown ───────────────────────────────────────────────────────

def generate_model_card_snippet(
    health: HealthScore,
    findings: list,
    model_name: str = "",
) -> str:
    """Generate markdown suitable for pasting into a HuggingFace model card.

    Includes:
    - Shields.io badge
    - Category score table
    - Top-5 findings summary (by severity)
    - Link to model-clinic on PyPI
    """
    badge_url = generate_badge_url(health)
    overall = _safe_score(health.overall)
    grade = _safe_grade(health.grade)
    alt_text = f"model-clinic score: {overall}/100 {grade}"

    lines = []
    lines.append("## Model Health")
    lines.append("")

    if model_name:
        lines.append(f"**Model:** {_md_text(model_name)}")
        lines.append("")

    lines.append(f"![model-clinic]({badge_url})")
    lines.append("")
    lines.append(f"**Overall:** {overall}/100 &nbsp; **Grade:** {grade}")
    lines.append("")
    lines.append(f"*{_md_text(health.summary)}*")
    lines.append("")

    # Category table
    lines.append("| Category | Score |")
    lines.append("|----------|-------|")
    categories = health.categories if isinstance(health.categories, dict) else {}
    for cat in ["weights", "stability", "output", "activations"]:
        val = _safe_score(categories.get(cat, 100))
        lines.append(f"| {cat} | {val}/100 |")
    lines.append("")

    # Top findings
    if findings:
        severity_order = {"ERROR": 0, "WARN": 1, "INFO": 2}

        def _finding_key(f):
            sev = getattr(f, "severity", None)
            rank = (
                severity_order.get(sev.strip().upper(), 3)
                if isinstance(sev, str)
                else 3
            )
            cond = getattr(f, "condition", "")
            return (rank, cond if isinstance(cond, str) else str(cond))

        sorted_findings = sorted(findings, key=_finding_key)
        top = sorted_findings[:5]

        lines.append("**Top findings:**")
        lines.append("")
        for f in top:
            lines.append(
                f"- `{_md_text(getattr(f, 'severity', ''))}` "
                f"{_md_text(getattr(f, 'condition', ''))} — "
                f"`{_md_text(getattr(f, 'param_name', ''))}`"
            )
        lines.append("")

    from model_clinic import __version__ as _mc_version  # single source of truth
    lines.append(
        f"*Analyzed with [model-clinic](https://pypi.org/project/model-clinic/) v{_mc_version}*"
    )
    lines.append("")

    return "\n".join(lines)


# ── File I/O ─────────────────────────────────────────────────────────────────

def save_badge_svg(health: HealthScore, path: str) -> None:
    """Save badge SVG to a file."""
    svg = generate_badge_svg(health)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
