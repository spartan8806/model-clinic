"""Plugin discovery and loading for model-clinic.

Plugins are Python packages that register via setuptools entry points:

    # In plugin's pyproject.toml:
    [project.entry-points."model_clinic.plugins"]
    my_plugin = "my_package.clinic_plugin:register"

The register(registry) function receives the ConditionRegistry and can call
registry.register(...) to add custom detectors and prescribers.

Robustness contract: a malformed or broken plugin must not crash the host
(diagnose(), the plugins CLI). Discovery failures, entry points whose
attributes raise, non-callable register functions, plugins that raise (or
even call sys.exit()) part-way through, and duplicate plugin names are all
reported via warnings and skipped. A plugin that fails after registering
some conditions is rolled back, so it cannot leave half-registered or
overwritten detectors behind.
"""

import importlib.metadata
import warnings


_PLUGIN_GROUP = "model_clinic.plugins"
_plugins_loaded = False


def _display_name(ep):
    """Best-effort plugin name; never raises, falls back to '<unnamed>'."""
    try:
        name = ep.name
    except Exception:
        return "<unnamed>"
    if name is None:
        return "<unnamed>"
    text = str(name).strip()
    return text or "<unnamed>"


def _discover():
    """Return the raw entry points, or [] (with a warning) if discovery fails."""
    try:
        return list(importlib.metadata.entry_points(group=_PLUGIN_GROUP))
    except Exception as e:
        warnings.warn(
            f"Failed to discover model-clinic plugins: {type(e).__name__}: {e}"
        )
        return []


def _snapshot_registry(registry):
    """Copy the registry's detector/prescriber tables for rollback, if present."""
    detectors = getattr(registry, "_detectors", None)
    prescribers = getattr(registry, "_prescribers", None)
    if isinstance(detectors, dict) and isinstance(prescribers, dict):
        return detectors, dict(detectors), prescribers, dict(prescribers)
    return None


def _restore_registry(snapshot):
    detectors, detectors_copy, prescribers, prescribers_copy = snapshot
    detectors.clear()
    detectors.update(detectors_copy)
    prescribers.clear()
    prescribers.update(prescribers_copy)


def load_plugins(registry=None):
    """Discover and load all installed model-clinic plugins.

    Parameters
    ----------
    registry : ConditionRegistry, optional
        Registry to pass to each plugin's register() function.
        If None, uses the global REGISTRY from model_clinic.clinic.

    Returns
    -------
    list[str]
        Names of successfully loaded plugins.
    """
    global _plugins_loaded
    if registry is None:
        from model_clinic.clinic import REGISTRY
        registry = REGISTRY

    loaded = []
    loaded_names = set()
    for ep in _discover():
        name = _display_name(ep)
        if name in loaded_names:
            warnings.warn(
                f"Skipping duplicate model-clinic plugin '{name}': "
                "a plugin with this name was already loaded."
            )
            continue
        snapshot = _snapshot_registry(registry)
        try:
            fn = ep.load()
            if not callable(fn):
                raise TypeError(
                    f"entry point for plugin '{name}' is not callable: {fn!r}"
                )
            fn(registry)
        except (Exception, SystemExit) as e:
            # Roll back any partial registrations so a failed plugin leaves
            # no detectors (or overwritten detectors) behind.
            if snapshot is not None:
                _restore_registry(snapshot)
            warnings.warn(
                f"Failed to load model-clinic plugin '{name}': "
                f"{type(e).__name__}: {e}"
            )
            continue
        loaded_names.add(name)
        loaded.append(name)
    _plugins_loaded = True
    return loaded


def plugins_loaded():
    """Return True if load_plugins() has already been called."""
    return _plugins_loaded


def reset_plugins_loaded():
    """Reset the loaded flag (for testing)."""
    global _plugins_loaded
    _plugins_loaded = False


def list_plugins():
    """List all installed model-clinic plugins with metadata.

    Returns
    -------
    list[dict]
        Each dict has keys: name, module, distribution, version.
        Malformed entry points yield fallback values instead of raising.
    """
    plugins = []
    for ep in _discover():
        info = {
            "name": _display_name(ep),
            "module": None,
            "distribution": None,
            "version": None,
        }
        try:
            value = ep.value
        except Exception:
            value = None
        if value:
            info["module"] = str(value)
        # Try to get distribution info
        try:
            dist = getattr(ep, "dist", None)
            if dist is not None:
                dist_name = getattr(dist, "name", None)
                if isinstance(dist_name, str) and dist_name:
                    info["distribution"] = dist_name
                metadata = getattr(dist, "metadata", None)
                if metadata is not None:
                    version = metadata["Version"]
                    if isinstance(version, str) and version:
                        info["version"] = version
        except Exception:
            pass
        plugins.append(info)
    return plugins
