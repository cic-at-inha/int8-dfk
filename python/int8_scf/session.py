from __future__ import annotations

import contextlib
import dataclasses
import json
from typing import Any

from . import params as params_mod
from .params import RunParams, knob_b


class Int8DFK:

    def __init__(self, mol, auxmol=None, *, params: RunParams | None = None,
                 budget_gb: float | None = None, auxbasis: str = "def2-universal-jkfit",
                 mode: str = "fused64", backend: str = "native",
                 native_df_tensor=None, verbose: bool = True, trace: bool = True):
        self.mol = mol
        self.auxbasis = auxbasis
        self._auxmol = auxmol
        self.mode = mode
        if backend not in ("auto", "native"):
            raise ValueError(
                "The legacy backend is not supported; use backend='native' or backend='auto'.")
        self.backend_requested = backend
        self.backend_effective = None
        self.backend_fallback_reason: str | None = None
        self.backend_fallback_status: int | None = None
        self.scf_prep_async_requested: str | None = None
        self.scf_prep_async_effective: bool | None = None
        self.scf_prep_async_completed: bool | None = None
        self.scf_prep_async_fallback_reason: str | None = None
        self._native_df_tensor = native_df_tensor
        self.verbose = verbose
        self.tracing = trace
        self._stack: contextlib.ExitStack | None = None
        self.st: dict | None = None
        self._eng = None

        if params is not None and budget_gb is not None:
            raise ValueError("params and budget_gb are mutually exclusive; "
                             "pass either budget_gb or params.")
        self.params = params if params is not None else RunParams()
        self._budget_gb = budget_gb

    def __enter__(self) -> "Int8DFK":
        self._stack = contextlib.ExitStack()
        if self._budget_gb is not None:
            self.params = self._resolve_budget(self._budget_gb)
        self.params = self._openshell_policy(self.params)
        self._stack.enter_context(self.params.apply(verbose=self.verbose))
        if self.tracing:
            self._stack.enter_context(params_mod.trace())
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def _openshell_policy(self, params: RunParams) -> RunParams:
        return params_mod.openshell_policy(
            params, int(getattr(self.mol, "spin", 0)))

    def close(self):
        if self.tracing and self._stack is not None and self.verbose:
            self._warn_unread()
        eng, self._eng = self._eng, None
        native_st = self.st if self.backend_effective == "native" else None
        if eng is not None and hasattr(eng, "close"):
            try:
                eng.close()
            except Exception:
                pass
        if native_st is not None and native_st is not eng:
            try:
                native_st.close()
            except Exception:
                pass
        self.st = None
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:                           # noqa: BLE001
            pass

    @property
    def auxmol(self):
        if self._auxmol is None:
            from pyscf import df
            self._auxmol = df.addons.make_auxmol(self.mol, self.auxbasis)
        return self._auxmol

    _ARCH_WARNED = False

    @classmethod
    def _check_arch(cls):
        if cls._ARCH_WARNED:
            return
        try:
            import cupy as cp
            cc = cp.cuda.Device().compute_capability
        except Exception:
            return
        if str(cc) != "100":
            raise RuntimeError(
                f"This build targets sm_100, but the active GPU is sm_{cc}.")
        cls._ARCH_WARNED = True

    def build(self):
        """Run DF setup once and return the native engine context (idempotent)."""
        if self.st is None:
            self._need_ctx()
            self._check_arch()
            self.st = self._build_native()
            self.backend_effective = "native"
        return self.st

    def _build_native(self):
        """Build native transactionally; an exception never leaves a live context."""
        from .native import NativeContext
        from .native_setup import GintDFPlan, RawDFStream, RawDFTensors

        context = None
        try:
            context = NativeContext(params=self.params, production=True)
            context._session_owned = True
            if self._native_df_tensor is None:
                context.build_gint(self.mol, self.auxmol)
            else:
                tensor = (self._native_df_tensor(self.mol, self.auxmol)
                          if callable(self._native_df_tensor)
                          else self._native_df_tensor)
                if isinstance(tensor, GintDFPlan):
                    context.build_gint(self.mol, self.auxmol, tensor)
                elif isinstance(tensor, RawDFStream):
                    context.build_raw_stream(self.mol, self.auxmol, tensor)
                elif isinstance(tensor, RawDFTensors):
                    context.build_raw(self.mol, self.auxmol,
                                      tensor.int3c, tensor.metric)
                else:
                    context.build_dense(self.mol, self.auxmol, tensor)
            return context
        except BaseException:
            if context is not None:
                context.close()
            raise


    def engine(self):
        if self._eng is None:
            self._eng = self.build()
        return self._eng

    def scf(self, *, full_jk: bool = True, conv_tol: float = 1e-8,
            diis_space: int | None = None, max_cycle: int | None = None,
            level_shift: float | None = None,
            capture_orbitals: bool = False) -> dict[str, Any]:
        self._need_ctx()
        from .scf_prep import prepare_scf_async, resolve_scf_prep_async
        # Preparation is backend-neutral, so an auto fallback can reuse it.
        (self.scf_prep_async_requested,
         self.scf_prep_async_effective) = resolve_scf_prep_async(
             self.params, self.backend_effective or self.backend_requested)
        if self.scf_prep_async_effective:
            prep = prepare_scf_async(self.mol, self.auxbasis, conv_tol=conv_tol)
        else:
            prep = None
        try:
            engine = self.engine()
        except BaseException:
            if prep is not None:
                prep.wait()
            self._record_scf_prep_outcome(prep)
            raise
        from .native_scf import run_scf
        try:
            result = run_scf(self.mol, self.auxbasis, engine=engine,
                             conv_tol=conv_tol, full_jk=full_jk, prep=prep,
                             diis_space=diis_space, max_cycle=max_cycle,
                             level_shift=level_shift,
                             capture_orbitals=capture_orbitals)
        finally:
            self._record_scf_prep_outcome(prep)
        result.update(backend_requested=self.backend_requested,
                      backend_effective=self.backend_effective,
                      backend_fallback_reason=self.backend_fallback_reason,
                      backend_fallback_status=self.backend_fallback_status,
                      scf_prep_async_requested=self.scf_prep_async_requested,
                      scf_prep_async_effective=self.scf_prep_async_effective,
                      scf_prep_async_completed=self.scf_prep_async_completed,
                      scf_prep_async_fallback_reason=
                          self.scf_prep_async_fallback_reason)
        return result

    def report(self) -> str:
        if self.backend_effective == "native" and self.st is not None:
            payload = self.st.report()
        else:
            payload = {"backend": self.backend_effective or "unresolved",
                       "knob_report": params_mod.report(self.params),
                       "coverage": params_mod.coverage(self.params),
                       "config_digest": self.params.digest()}
        payload.update(backend_requested=self.backend_requested,
                       backend_effective=self.backend_effective,
                       backend_fallback_reason=self.backend_fallback_reason,
                       backend_fallback_status=self.backend_fallback_status,
                       scf_prep_async_requested=self.scf_prep_async_requested,
                       scf_prep_async_effective=self.scf_prep_async_effective,
                       scf_prep_async_completed=self.scf_prep_async_completed,
                       scf_prep_async_fallback_reason=
                           self.scf_prep_async_fallback_reason)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def coverage(self) -> dict[str, list]:
        if self.backend_effective == "native" and self.st is not None:
            report = self.st.report()
            return {"unread_explicit": list(report.get("unread_explicit", [])),
                    "unread": [], "unmanaged": [], "conflict": []}
        return params_mod.coverage(self.params)

    def _warn_unread(self):
        try:
            miss = self.coverage()["unread_explicit"]
        except Exception:
            return
        if miss:
            print(f"    [warn] configured knobs that were never read: {', '.join(miss)} — "
                  f"check `dfk.report()` for the full knob ledger.", flush=True)

    def _record_scf_prep_outcome(self, prep) -> None:
        from .scf_prep import scf_prep_outcome

        completed, reason = scf_prep_outcome(
            prep, bool(self.scf_prep_async_effective))
        self.scf_prep_async_completed = completed
        self.scf_prep_async_fallback_reason = reason

    def _need_ctx(self):
        if self._stack is None:
            raise RuntimeError(
                "Int8DFK must be used inside a `with` context manager to scope runtime configuration.")

    def _resolve_budget(self, gb: float) -> RunParams:
        from . import config, vram_plan
        nocc = int(getattr(self.mol, "nelectron", 0)) // 2
        meta = vram_plan.estimate_meta(int(self.mol.nao), int(self.auxmol.nao),
                                       self.params.kdig, nocc=nocc)
        return config.resolve(gb, meta=meta, verbose=self.verbose, base=self.params)

    def __repr__(self):
        return (f"Int8DFK(nao={getattr(self.mol, 'nao', '?')}, "
                f"backend={self.backend_requested}/{self.backend_effective or 'unresolved'}, "
                f"{self.params.summary()}, built={self.st is not None})")

    @property
    def backend(self) -> str:
        """Effective backend after build, requested backend before resolution."""
        return self.backend_effective or self.backend_requested
