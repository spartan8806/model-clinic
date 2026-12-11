"""README accuracy: documented commands/flags/pages must exist in the code.

Sources of truth, in order:
- ``pyproject.toml`` ``[project.scripts]`` for console scripts,
- ``src/model_clinic/cli.py`` routing (``_TOOL_MAP`` plus the commands handled
  directly in ``_dispatch``) and ``clinic.py`` subparsers for subcommands,
- ``clinic.py`` ``add_argument`` flags for ``exam``/``treat``,
- ``src/model_clinic/_tools/graph_workspace.py`` routes for workspace pages.

Parsing is static (AST/regex over the sources) so these tests stay fast and
need no torch import.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
PYPROJECT_PATH = ROOT / "pyproject.toml"
CLI_PATH = ROOT / "src" / "model_clinic" / "cli.py"
CLINIC_PATH = ROOT / "src" / "model_clinic" / "clinic.py"
WORKSPACE_PATH = ROOT / "src" / "model_clinic" / "_tools" / "graph_workspace.py"

# Console scripts that are deliberately not user-facing. Empty today: every
# script in [project.scripts] is documented in the README. Add a name here
# only together with a README note calling it internal.
INTERNAL_SCRIPTS = frozenset()


def _readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def _console_scripts() -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 has no tomllib
        tomllib = None
    if tomllib is not None:
        data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        return dict(data["project"]["scripts"])
    scripts = {}
    in_scripts = False
    for line in PYPROJECT_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_scripts = stripped == "[project.scripts]"
        elif in_scripts and "=" in stripped:
            name, _, target = stripped.partition("=")
            scripts[name.strip()] = target.strip().strip('"')
    return scripts


def _contains_name(text: str, name: str) -> bool:
    # Hyphen-aware boundaries: \b would let "model-clinic" match inside
    # "model-clinic-mcp", because "-" is a non-word character.
    return re.search(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])", text) is not None


def _routed_subcommands() -> set:
    """Subcommand names accepted by model-clinic's CLI routing."""
    routed = set()

    cli_tree = ast.parse(CLI_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(cli_tree):
        # _TOOL_MAP = {"xray": ..., ...}
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_TOOL_MAP" for t in node.targets
        ):
            if isinstance(node.value, ast.Dict):
                routed.update(
                    key.value for key in node.value.keys
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)
                )
        # command == "convert" / command in ("exam", "treat") / ...
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) \
                and node.left.id == "command":
            for comparator in node.comparators:
                if isinstance(comparator, ast.Constant) and isinstance(comparator.value, str):
                    routed.add(comparator.value)
                elif isinstance(comparator, (ast.Tuple, ast.List)):
                    routed.update(
                        elt.value for elt in comparator.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    )

    # clinic.py build_parser(): subparsers.add_parser("exam" / "treat", ...)
    clinic_tree = ast.parse(CLINIC_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(clinic_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "add_parser" and node.args \
                and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            routed.add(node.args[0].value)

    return routed


def _documented_subcommands(readme: str) -> set:
    """`model-clinic <name>` occurrences (same line only)."""
    found = set()
    for line in readme.splitlines():
        found.update(
            m.group(1)
            for m in re.finditer(r"model-clinic[ \t]+([a-z][a-z0-9-]*)", line)
        )
    return found


def _clinic_flags() -> set:
    """Every --flag defined by an add_argument call in clinic.py."""
    tree = ast.parse(CLINIC_PATH.read_text(encoding="utf-8"))
    flags = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def test_every_console_script_is_documented_or_internal():
    readme = _readme()
    scripts = _console_scripts()
    assert scripts, "no [project.scripts] entries parsed from pyproject.toml"
    assert INTERNAL_SCRIPTS <= set(scripts), (
        f"stale internal exemptions: {sorted(INTERNAL_SCRIPTS - set(scripts))}"
    )
    missing = [
        name for name in scripts
        if name not in INTERNAL_SCRIPTS and not _contains_name(readme, name)
    ]
    assert not missing, (
        "console scripts in pyproject.toml but not documented in README.md "
        f"(add them to the README or mark them internal in this test): {sorted(missing)}"
    )


def test_documented_subcommands_exist_in_routing():
    documented = _documented_subcommands(_readme())
    assert documented, "no `model-clinic <subcommand>` mentions parsed from README.md"
    routed = _routed_subcommands()
    unknown = sorted(documented - routed)
    assert not unknown, (
        f"README.md documents subcommands that CLI routing does not accept: {unknown} "
        f"(routed: {sorted(routed)})"
    )


def test_documented_exam_treat_flags_exist():
    flags = _clinic_flags()
    documented = set()
    for line in _readme().splitlines():
        if re.search(r"model-clinic[ \t]+(?:exam|treat)\b", line):
            documented.update(re.findall(r"--[a-z][a-z-]*", line))
    assert documented, "no exam/treat flags parsed from README.md"
    unknown = sorted(documented - flags)
    assert not unknown, f"README.md uses exam/treat flags clinic.py does not define: {unknown}"


def test_documented_workspace_pages_exist():
    workspace_source = WORKSPACE_PATH.read_text(encoding="utf-8")
    routes = set(re.findall(r'"(/[a-z0-9_-]+)":', workspace_source))
    for page in ("/trace", "/step"):
        assert page in _readme(), f"{page} is not documented in README.md"
        assert page in routes, f"README.md documents {page} but graph_workspace.py serves no such route"
