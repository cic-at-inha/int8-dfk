"""Backend-neutral asynchronous preparation for the shared GPU SCF driver.

The native and legacy JK implementations replace only ``mf.get_jk``.  Keeping
driver construction, one-electron matrices, and the initial guess here gives an
``auto`` session one preparation object that remains valid if native setup is
reported as unsupported and the session falls back to legacy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any


@dataclass
class SCFPreparation:
    """One asynchronously prepared mean-field driver and its immutable inputs."""

    thread: threading.Thread | None = field(default=None, repr=False)
    mf: Any = None
    h1e: Any = None
    s1e: Any = None
    dm0: Any = None
    error: BaseException | None = field(default=None, repr=False)

    def wait(self) -> "SCFPreparation":
        if self.thread is not None:
            self.thread.join()
        return self

    @property
    def ready(self) -> bool:
        return self.error is None and self.mf is not None


def _driver_type(mol):
    from .kernel_cache import activate_native_assets
    activate_native_assets()
    if int(getattr(mol, "spin", 0)):
        try:
            from gpu4pyscf.scf import UHF
        except ImportError as exc:
            raise ImportError(
                "open-shell SCF requires gpu4pyscf; install int8-dfk[openshell]") from exc
        return UHF
    from .g4x_compat import RHF
    return RHF


def _new_mf(mol, auxbasis, conv_tol: float, *, driver=None):
    driver = driver or _driver_type(mol)
    mf = driver(mol).density_fit(auxbasis=auxbasis)
    mf.verbose = 0
    mf.conv_tol = conv_tol
    mf.max_cycle = 60
    return mf


def prepare_scf(mol, auxbasis, conv_tol: float = 1e-8) -> SCFPreparation:
    """Prepare the same driver/input objects used by both JK backends."""
    import cupy as cp

    prep = SCFPreparation()
    mf = _new_mf(mol, auxbasis, conv_tol)
    prep.h1e = cp.asarray(mf.get_hcore())
    prep.s1e = cp.asarray(mf.get_ovlp())
    prep.dm0 = mf.get_init_guess(mol, mf.init_guess)
    mf.get_hcore = lambda *_args, **_kwargs: prep.h1e
    mf.get_ovlp = lambda *_args, **_kwargs: prep.s1e
    mf.get_init_guess = lambda *_args, **_kwargs: prep.dm0
    prep.mf = mf
    return prep


def prepare_scf_async(mol, auxbasis, conv_tol: float = 1e-8) -> SCFPreparation:
    """Start backend-neutral preparation on a non-blocking CUDA stream."""
    # Import the selected driver in the caller thread.  Importing g4x while the
    # setup thread imports adjacent modules can expose a partially initialized
    # extension module through CPython's module lock.
    driver = _driver_type(mol)
    prep = SCFPreparation()

    def work():
        try:
            import cupy as cp

            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                mf = _new_mf(mol, auxbasis, conv_tol, driver=driver)
                prep.h1e = cp.asarray(mf.get_hcore())
                prep.s1e = cp.asarray(mf.get_ovlp())
                prep.dm0 = mf.get_init_guess(mol, mf.init_guess)
                mf.get_hcore = lambda *_args, **_kwargs: prep.h1e
                mf.get_ovlp = lambda *_args, **_kwargs: prep.s1e
                mf.get_init_guess = lambda *_args, **_kwargs: prep.dm0
                prep.mf = mf
            stream.synchronize()
        except BaseException as exc:  # optional overlap must preserve fallback
            prep.error = exc

    thread = threading.Thread(target=work, daemon=True)
    prep.thread = thread
    thread.start()
    return prep


def resolve_scf_prep_async(params, backend: str) -> tuple[str, bool]:
    """Return the requested tri-state value and its effective policy.

    ``auto`` is intentionally narrower than a global default: the clean E2E
    gate passed for native devcomp and stream, while resident exceeded the
    host-RSS ceiling. Legacy was not promoted. Explicit 0/1 always wins.
    """
    from .params import knob

    value = knob("INT8_SCF_PREP_ASYNC")
    if value == "auto":
        effective = (backend in ("native", "auto")
                     and getattr(params, "tier", None) in ("devcomp", "stream", "disk"))
    else:
        effective = value == "1"
    return value, effective


def scf_prep_async_enabled(params, backend: str) -> bool:
    """Resolve only the effective policy (compatibility wrapper)."""
    return resolve_scf_prep_async(params, backend)[1]


def consume_scf_prep(prep: SCFPreparation | dict | None):
    """Return ``(mf, dm0, error)`` while accepting the historical dict handle."""
    if prep is None:
        return None, None, None
    if isinstance(prep, SCFPreparation):
        prep.wait()
        return (prep.mf, prep.dm0, prep.error) if prep.ready else (None, None, prep.error)

    # Transitional compatibility for callers that produced the old private
    # dictionary handle directly.
    prep["_thread"].join()
    error = prep.get("err")
    if error is None and prep.get("mf") is not None:
        mf = prep["mf"]
        h1e, s1e = prep["h1e"], prep["s1e"]
        mf.get_hcore = lambda *_args, **_kwargs: h1e
        mf.get_ovlp = lambda *_args, **_kwargs: s1e
        mf.get_init_guess = lambda *_args, **_kwargs: prep["dm0"]
        return mf, prep["dm0"], None
    return None, None, error


def scf_prep_outcome(
        prep: SCFPreparation | dict | None,
        effective: bool) -> tuple[bool, str | None]:
    """Return whether the requested overlap completed and any fallback reason."""
    if not effective:
        return False, None
    if prep is None:
        return False, "async-preparation-not-started"
    if isinstance(prep, SCFPreparation):
        prep.wait()
        error = prep.error
        ready = prep.ready
    else:
        prep["_thread"].join()
        error = prep.get("err")
        ready = error is None and prep.get("mf") is not None
    if error is not None:
        return False, f"{type(error).__name__}: {error}"[:500]
    if not ready:
        return False, "async-preparation-incomplete"
    return True, None


__all__ = ["SCFPreparation", "consume_scf_prep", "prepare_scf",
           "prepare_scf_async", "resolve_scf_prep_async",
           "scf_prep_async_enabled", "scf_prep_outcome"]
