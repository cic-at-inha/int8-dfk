"""INT8-DFK: Native INT8-only density-fitted Coulomb (J) and Hartree-Fock exchange (K).

The three-center density-fitting tensor B is converted once during setup into a
5-digit base-256 INT8 representation (K5), avoiding persistent FP64 B storage in
the SCF loop.

Public API (lazily imported via PEP 562 to keep cold import overhead minimal):
- ``Int8DFK``: session lifecycle wrapper for DF setup, J/K evaluation, and RHF SCF
- ``RunParams``: typed configuration surface
- ``NativeContext``: low-level ctypes wrapper around ``libint8dfk_core.so``
- ``config``: environment/knob resolution helpers
"""
from __future__ import annotations

import importlib

__all__ = ["config", "RunParams", "Int8DFK", "NativeContext"]

_LAZY = {
    "RunParams": (".params", "RunParams"),
    "Int8DFK": (".session", "Int8DFK"),
    "NativeContext": (".native", "NativeContext"),
}


def __getattr__(name: str):
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod, __name__), attr)
    if name == "config":
        return importlib.import_module(".config", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
