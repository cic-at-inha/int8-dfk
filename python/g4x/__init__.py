#
#
__version__ = "0.1.0"
__version_upstream__ = "1.6.0"

import os as _os

if not _os.environ.get("INT8_G4X_LIBDIR"):
    try:
        from importlib.metadata import version as _ver
        _found = _ver("gpu4pyscf-cuda13x")
    except Exception:                                   # noqa: BLE001
        _found = None
    if _found is not None and _found != __version_upstream__:
        raise ImportError(
            f"g4x is derived from gpu4pyscf-cuda13x=={__version_upstream__}, found "
            f"{_found} -- shared-library ABI may differ. Set INT8_G4X_LIBDIR "
            f"to a matching libgint.so (see UPSTREAM.md).")

import pyscf as _pyscf

if tuple(int(x) for x in _pyscf.__version__.split(".")[:2]) < (2, 12):
    raise ImportError(f"g4x requires pyscf>=2.12 (found {_pyscf.__version__})")

from . import lib  # noqa: E402

lib.cupy_helper.set_conditional_mempool_malloc()
