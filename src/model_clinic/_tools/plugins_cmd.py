"""CLI command to list installed model-clinic plugins.

Usage:
    model-clinic plugins
"""

import argparse
import sys

from model_clinic._plugins import list_plugins, load_plugins, plugins_loaded
from model_clinic.clinic import REGISTRY


def main():
    parser = argparse.ArgumentParser(
        prog="model-clinic plugins",
        description="List installed model-clinic plugins",
    )
    parser.parse_args()

    plugins = list_plugins()

    print("Installed plugins:")
    if not plugins:
        print("  (none installed)")
        print()
        print("To create a plugin: model-clinic new-plugin <name>")
        return

    for p in plugins:
        # Coerce defensively: malformed entries must not crash the listing.
        name = str(p.get("name") or "<unnamed>")
        version = p.get("version")
        version_str = f"v{version}" if version else "v?.?.?"
        line = f"  {name:<24s} {version_str:<10s}"
        module = p.get("module")
        if module:
            line += f" ({module})"
        print(line)

    # Load plugins (once) to show which detectors they contribute.
    # Listing above already succeeded, so a load failure here is a warning,
    # not a reason to lose the listing.
    def _detector_names():
        detectors = getattr(REGISTRY, "_detectors", None)
        return set(detectors) if isinstance(detectors, dict) else set()

    before_detectors = _detector_names()
    if not plugins_loaded():
        try:
            load_plugins(REGISTRY)
        except Exception as e:
            print(f"Warning: failed to load plugins: {e}", file=sys.stderr)
    new_detectors = _detector_names() - before_detectors
    if new_detectors:
        print()
        print(f"Plugin detectors: {', '.join(sorted(map(str, new_detectors)))}")
    print()


if __name__ == "__main__":
    main()
