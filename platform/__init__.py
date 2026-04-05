# Multi-Agent Ollama Platform

# ---------------------------------------------------------------------------
# Stdlib compatibility shim
# ---------------------------------------------------------------------------
# This package shadows Python's stdlib ``platform`` module.  Libraries such as
# pytest, hypothesis, and others call ``platform.python_version()`` etc.
# We import all public names from the stdlib module into this package's
# namespace so both use-cases work:
#   - ``import platform; platform.python_version()``  (stdlib usage)
#   - ``from platform.models import PlatformConfig``   (local package usage)

import importlib as _importlib
import importlib.util as _importlib_util
import os as _os
import sys as _sys


def _load_stdlib_platform():
    """Load the *real* stdlib ``platform`` module by spec lookup."""
    # Use importlib.util.find_spec with the package search path excluding
    # our own directory so we find the stdlib module, not ourselves.
    _pkg_dir = _os.path.dirname(_os.path.abspath(__file__))
    _workspace = _os.path.dirname(_pkg_dir)

    # Save and temporarily modify sys.path
    _original_path = _sys.path[:]
    _sys.path = [
        p for p in _sys.path
        if _os.path.normcase(_os.path.abspath(p)) != _os.path.normcase(_workspace)
    ]

    # Also temporarily remove ourselves from sys.modules
    _saved = _sys.modules.pop("platform", None)

    try:
        spec = _importlib_util.find_spec("platform")
        if spec is None:
            return None
        mod = _importlib_util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        # Restore sys.path and sys.modules
        _sys.path = _original_path
        if _saved is not None:
            _sys.modules["platform"] = _saved


_stdlib_platform = _load_stdlib_platform()

if _stdlib_platform is not None:
    # Re-export every public attribute from the stdlib module
    for _attr_name in dir(_stdlib_platform):
        if not _attr_name.startswith("_"):
            globals()[_attr_name] = getattr(_stdlib_platform, _attr_name)
    del _attr_name

# Clean up helper names
del _importlib, _importlib_util, _os, _sys, _load_stdlib_platform
