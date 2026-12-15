"""Thin ctypes glue for the versioned native INT8 DF-J/K C ABI.

This module deliberately owns no setup policy, spin loop, kernel selection, or
CUDA synchronization.  It allocates CuPy output arrays, turns PySCF/CuPy objects
into descriptors, and makes exactly one C call per :meth:`get_jk`.
"""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
from typing import Any, Mapping

from knobs import SCHEMA, validate_value

from . import _native_abi as abi


class NativeError(RuntimeError):
    """A status returned by libint8dfk, with the original integer status."""

    def __init__(self, status: int, message: str):
        super().__init__(f"libint8dfk status {status}: {message}")
        self.status = int(status)


class NativeUnavailableError(ImportError):
    """No loadable native library exists at any configured candidate path."""


class NativeCompatibilityError(ImportError):
    """A native library exists but its ABI/schema is incompatible."""


def _library_candidates() -> list[Path]:
    package = Path(__file__).resolve().parent
    repo_root = package.parent.parent
    candidates: list[Path] = []
    env_lib = os.environ.get("INT8DFK_NATIVE_LIB", "").strip()
    if env_lib:
        candidates.append(Path(env_lib))
    env_dir = os.environ.get("INT8DFK_NATIVE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / "libint8dfk_core.so")
    candidates.extend([
        package / "_libs" / "libint8dfk_core.so",
        repo_root / "csrc" / "build" / "fusion" / "libint8dfk_core.so",
        repo_root / "csrc" / "build" / "nonfusion" / "libint8dfk_core.so",
        repo_root / "csrc" / "build" / "sm100" / "libint8dfk_core.so",
    ])
    return candidates


def load_library(path: str | Path | None = None) -> C.CDLL:
    """Load an AOT library.  This function never compiles or invokes a fallback."""
    candidates = [Path(path)] if path is not None else _library_candidates()
    errors: list[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            errors.append(f"{candidate}: missing")
            continue
        try:
            lib = abi.bind(C.CDLL(str(candidate), mode=C.RTLD_LOCAL))
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        if lib.int8dfk_abi_version() != abi.ABI_VERSION:
            raise NativeCompatibilityError(
                f"libint8dfk ABI {lib.int8dfk_abi_version()} != Python ABI {abi.ABI_VERSION}")
        native_digest = (lib.int8dfk_schema_sha256() or b"").decode()
        if native_digest != abi.SCHEMA_SHA256:
            raise NativeCompatibilityError(
                f"libint8dfk config schema {native_digest} != Python {abi.SCHEMA_SHA256}; "
                "regenerate and rebuild the native library")
        return lib
    raise NativeUnavailableError(
        "AOT libint8dfk_core.so could not be loaded; no runtime build is attempted:\n  "
        + "\n  ".join(errors))


def available(path: str | Path | None = None) -> bool:
    try:
        load_library(path)
    except ImportError:
        return False
    return True


def _check(lib: C.CDLL, status: int) -> None:
    if status == abi.STATUS_OK:
        return
    message = (lib.int8dfk_last_error() or b"unknown native error").decode(errors="replace")
    raise NativeError(status, message)


def _config(values: Mapping[str, Any], *, device: int, production: bool,
            sources: Mapping[str, str] | None = None):
    unknown = sorted(set(values) - set(SCHEMA))
    if unknown:
        raise ValueError(f"Unregistered knob {unknown}")
    encoded: list[bytes] = []
    entries = (abi.ConfigEntry * len(values))()
    for i, (name, raw_value) in enumerate(values.items()):
        value = validate_value(name, raw_value, production=production)
        source = (sources or {}).get(name, "python")
        n, v, s = name.encode(), value.encode(), source.encode()
        encoded.extend((n, v, s))
        entry = entries[i]
        entry.struct_size = C.sizeof(abi.ConfigEntry)
        entry.name, entry.value, entry.source = n, v, s
    cfg = abi.Config(abi_version=abi.ABI_VERSION,
                     struct_size=C.sizeof(abi.Config),
                     flags=abi.CONFIG_PRODUCTION if production else 0,
                     device_ordinal=int(device), entry_count=len(values),
                     entries=entries if values else None)
    return cfg, entries, encoded


def _tensor(array, *, readonly: bool = False) -> abi.Tensor:
    import cupy as cp

    if array is None:
        return abi.Tensor()
    value = cp.asarray(array)
    dtype = {cp.dtype("float32"): abi.DTYPE_F32,
             cp.dtype("float64"): abi.DTYPE_F64,
             cp.dtype("int8"): abi.DTYPE_I8,
             cp.dtype("int32"): abi.DTYPE_I32,
             cp.dtype("int64"): abi.DTYPE_I64,
             cp.dtype("uint8"): abi.DTYPE_U8}.get(value.dtype)
    if dtype is None:
        raise TypeError(f"native descriptor does not support dtype {value.dtype}")
    if value.ndim > 4:
        raise ValueError("native descriptor supports at most four dimensions")
    desc = abi.Tensor(abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.Tensor),
                      flags=1 | (2 if readonly else 0), dtype=dtype,
                      device_ordinal=int(value.device.id), ndim=value.ndim,
                      data=int(value.data.ptr))
    for i, n in enumerate(value.shape):
        desc.shape[i] = int(n)
    for i, n in enumerate(value.strides):
        desc.strides[i] = int(n)
    return desc


def _host_array_tensor(array, dtype, *, require_contiguous: bool = True):
    """Describe a typed NumPy array for a synchronous native build."""
    import numpy as np

    np_dtype = np.dtype(dtype)
    dtype_code = {np.dtype("float64"): abi.DTYPE_F64,
                  np.dtype("int32"): abi.DTYPE_I32}.get(np_dtype)
    if dtype_code is None:
        raise TypeError(f"native host descriptor does not support dtype {np_dtype}")
    value = np.asarray(array, dtype=np_dtype)
    if require_contiguous:
        value = np.ascontiguousarray(value)
    if value.ndim > 4:
        raise ValueError("native descriptor supports at most four dimensions")
    desc = abi.Tensor(abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.Tensor),
                      flags=abi.TENSOR_HOST | 2, dtype=dtype_code,
                      device_ordinal=-1, ndim=value.ndim, data=int(value.ctypes.data))
    for i, n in enumerate(value.shape):
        desc.shape[i] = int(n)
    for i, n in enumerate(value.strides):
        desc.strides[i] = int(n)
    return desc, value


def _host_tensor(array, *, require_contiguous: bool = True) -> abi.Tensor:
    """Describe a NumPy f64 array for a synchronous native build.

    Raw PySCF int3c input may be a positive-stride transpose view; the C++ raw
    builder validates that one layout and performs the transpose in bounded GPU
    staging.  Every other host descriptor remains C-contiguous.
    """
    import numpy as np

    return _host_array_tensor(array, np.float64,
                              require_contiguous=require_contiguous)


def _device_f64_contiguous(value):
    """Copy host inputs with cudaMemcpy; only device striding may need a kernel."""
    import cupy as cp

    if hasattr(value, "__cuda_array_interface__"):
        return cp.ascontiguousarray(cp.asarray(value, dtype=cp.float64))
    import numpy as np
    return cp.asarray(np.ascontiguousarray(value, dtype=np.float64))


def _molecule(mol):
    import numpy as np

    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)
    nelectron = getattr(mol, "nelectron", None)
    flags = abi.MOL_HAS_NELECTRON if nelectron is not None else 0
    desc = abi.Molecule(
        abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.Molecule),
        flags=flags, charge=int(getattr(mol, "charge", 0)),
        spin=int(getattr(mol, "spin", 0)), cart=int(bool(getattr(mol, "cart", False))),
        atm=int(atm.ctypes.data), atm_rows=atm.shape[0], atm_cols=atm.shape[1],
        bas=int(bas.ctypes.data), bas_rows=bas.shape[0], bas_cols=bas.shape[1],
        env=int(env.ctypes.data), env_count=env.size)
    if nelectron is not None:
        value = int(nelectron)
        if value < 0:
            raise ValueError("molecule.nelectron must be non-negative")
        desc.reserved[0] = value
    return desc, (atm, bas, env)


_NATIVE_DIGIT_GRADES = (5, 6, 7)


def _config_value_equals_default(name: str, value: Any) -> bool:
    """Compare a typed config value with its raw schema default.

    Schema defaults deliberately retain their human-authored spelling while
    ``RunParams.to_env()`` serialises typed fields (for example, ``1`` versus
    ``1.0`` for ``INT8_SCALE_SLACK``).  Comparing those strings made a default
    value look explicit, sent it to C++, and then made the native consumption
    ledger report an ``unread_explicit`` setting that the caller never changed.
    Keep strings/enums exact, but compare numeric types by their schema type.
    """
    spec = SCHEMA[name]
    actual = validate_value(name, value)
    default = validate_value(name, spec.default)
    if actual == default:
        return True
    if actual == "" or default == "":
        return False
    if spec.value_type == "int":
        return int(actual) == int(default)
    if spec.value_type == "float":
        return float(actual) == float(default)
    return False


class NativeContext:
    """RAII wrapper around one native context and its private CUDA resources."""

    def __init__(self, *, params=None, config: Mapping[str, Any] | None = None,
                 device: int | None = None, production: bool = False,
                 library: str | Path | None = None):
        import cupy as cp

        if params is not None and config is not None:
            raise ValueError("params and config are mutually exclusive")
        self._lib = load_library(library)
        self._ctx = C.c_void_p()
        self._production = bool(production)
        self.device = int(cp.cuda.Device().id if device is None else device)
        values: dict[str, str] = {}
        sources: dict[str, str] = {}
        if params is not None:
            if int(params.kdig) not in _NATIVE_DIGIT_GRADES:
                raise ValueError(
                    f"native backend supports precision grades "
                    f"{_NATIVE_DIGIT_GRADES} (got {params.kdig})")
            for name, value in params.to_env().items():
                # Defaults already live in C++; only transmit the RunParams snapshot
                # where it differs, including tier-derived values.  Defaults are
                # typed: the schema spelling ``1`` and RunParams spelling ``1.0``
                # are the same float and must not become a fake explicit setting.
                if name in SCHEMA and (not _config_value_equals_default(name, value)
                                       or name in params.explicit()):
                    values[name] = str(value)
                    sources[name] = "RunParams"
        elif config is not None:
            values = {name: str(value) for name, value in config.items()}
            sources = {name: "explicit" for name in values}
        cfg, entries, encoded = _config(values, device=self.device,
                                        production=self._production, sources=sources)
        # Keep local references until the synchronous create call has snapshotted strings.
        _check(self._lib, self._lib.int8dfk_context_create(C.byref(cfg), C.byref(self._ctx)))
        self._closed = False
        self._df_tensor_owner = None
        self._inflight_owners = []
        # A completed CUDA event is reusable.  Creating and destroying one for
        # every JK call showed up in the native-only API trace even though the
        # usual SCF/timing boundary has already completed the preceding call.
        # Keep as many events as the caller's maximum in-flight depth instead.
        self._inflight_event_pool = []

    def _need_open(self) -> None:
        if self._closed or not self._ctx:
            raise RuntimeError("native context is closed")

    def _reap_inflight(self) -> None:
        """Retain caller-owned CUDA arrays until their stream completion event."""
        if not self._inflight_owners:
            return
        pending = []
        for item in self._inflight_owners:
            if item[0].done:
                self._inflight_event_pool.append(item[0])
            else:
                pending.append(item)
        self._inflight_owners = pending

    def configure(self, values: Mapping[str, Any]) -> None:
        """Reconfigure idle-only knobs; C++ rejects create/setup-time changes."""
        self._need_open()
        cfg, entries, encoded = _config(values, device=self.device,
                                        production=self._production)
        _check(self._lib, self._lib.int8dfk_context_configure(self._ctx, C.byref(cfg)))

    def build_dense(self, mol, auxmol, df_tensor) -> "NativeContext":
        """Build the native stage-2 validation slice from B[P,mu,nu]."""
        self._need_open()
        if hasattr(df_tensor, "__cuda_array_interface__"):
            import cupy as cp
            b = cp.ascontiguousarray(df_tensor, dtype=cp.float64)
            b_desc = _tensor(b, readonly=True)
        else:
            b_desc, b = _host_tensor(df_tensor)
        if b.ndim != 3 or b.shape[1] != b.shape[2]:
            raise ValueError("df_tensor must have shape [naux, nao, nao]")
        molecule, mol_keep = _molecule(mol)
        aux_molecule, aux_keep = _molecule(auxmol)
        request = abi.Build(abi_version=abi.ABI_VERSION,
                            struct_size=C.sizeof(abi.Build), flags=abi.BUILD_DENSE_DF,
                            df_tensor=b_desc)
        _check(self._lib, self._lib.int8dfk_context_build(
            self._ctx, C.byref(molecule), C.byref(aux_molecule), C.byref(request)))
        # context_build is synchronous and snapshots B into context-owned VRAM.
        self._df_tensor_owner = None
        return self

    def build_raw(self, mol, auxmol, int3c, metric) -> "NativeContext":
        """Build from raw (P|mu nu) and (P|Q); factorization runs in C++/CUDA."""
        self._need_open()
        if hasattr(int3c, "__cuda_array_interface__"):
            import cupy as cp
            raw = cp.ascontiguousarray(int3c, dtype=cp.float64)
            raw_desc = _tensor(raw, readonly=True)
        else:
            raw_desc, raw = _host_tensor(int3c, require_contiguous=False)
        if hasattr(metric, "__cuda_array_interface__"):
            import cupy as cp
            j2c = cp.ascontiguousarray(metric, dtype=cp.float64)
            metric_desc = _tensor(j2c, readonly=True)
        else:
            metric_desc, j2c = _host_tensor(metric)
        if raw.ndim != 3 or raw.shape[1] != raw.shape[2]:
            raise ValueError("int3c must have shape [naux, nao, nao]")
        if j2c.ndim != 2 or j2c.shape != (raw.shape[0], raw.shape[0]):
            raise ValueError("metric must have shape [naux, naux]")
        molecule, mol_keep = _molecule(mol)
        aux_molecule, aux_keep = _molecule(auxmol)
        request = abi.RawBuild(
            abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.RawBuild),
            flags=abi.BUILD_RAW_DF, int3c=raw_desc, metric=metric_desc)
        _check(self._lib, self._lib.int8dfk_context_build_raw(
            self._ctx, C.byref(molecule), C.byref(aux_molecule), C.byref(request)))
        # build_raw is synchronous; both caller arrays may be released now.
        self._df_tensor_owner = None
        return self

    def build_raw_stream(self, mol, auxmol, stream) -> "NativeContext":
        """Consume a bounded CPU raw-integral provider in one synchronous C call."""
        self._need_open()
        metric_desc, metric = _host_tensor(stream.metric)
        if metric.ndim != 2 or metric.shape != (stream.naux, stream.naux):
            raise ValueError("stream metric must have shape [naux,naux]")
        molecule, mol_keep = _molecule(mol)
        aux_molecule, aux_keep = _molecule(auxmol)
        iterator = iter(stream.chunks(stream.max_chunk_aux))
        state: dict[str, Any] = {"owner": None, "error": None, "offset": 0}

        @abi.RawChunkProvider
        def provider(_user_data, aux_offset, max_aux, out_chunk):
            try:
                if int(aux_offset) != state["offset"]:
                    raise RuntimeError("native raw provider requested a non-sequential offset")
                value = next(iterator)
                desc, owner = _host_tensor(value, require_contiguous=False)
                if owner.ndim != 3 or owner.shape[1:] != (stream.nao, stream.nao):
                    raise ValueError("raw provider chunk must be [count,nao,nao]")
                if not 0 < owner.shape[0] <= int(max_aux):
                    raise ValueError("raw provider exceeded the requested auxiliary chunk")
                state["owner"] = owner
                state["offset"] += int(owner.shape[0])
                C.memmove(out_chunk, C.byref(desc), C.sizeof(desc))
                return 0
            except BaseException as exc:  # ctypes callbacks must not leak exceptions
                state["error"] = exc
                return -1

        request = abi.RawStreamBuild(
            abi_version=abi.ABI_VERSION,
            struct_size=C.sizeof(abi.RawStreamBuild),
            flags=abi.BUILD_RAW_DF,
            naux=int(stream.naux), nao=int(stream.nao),
            max_chunk_aux=int(stream.max_chunk_aux), metric=metric_desc,
            provider=provider, user_data=None)
        status = self._lib.int8dfk_context_build_raw_stream(
            self._ctx, C.byref(molecule), C.byref(aux_molecule), C.byref(request))
        state["owner"] = None
        if state["error"] is not None:
            raise state["error"]
        _check(self._lib, status)
        return self

    def build_gint(self, mol, auxmol, plan=None, *,
                   screening_cutoff: float = 1e-14) -> "NativeContext":
        """Build DF integrals natively; an old host plan remains A/B-only."""
        self._need_open()
        import numpy as np

        if plan is not None and (int(plan.nao) != int(mol.nao) or
                                 int(plan.naux) != int(auxmol.nao)):
            raise ValueError("libgint plan dimensions do not match molecule descriptors")

        descriptors = {}
        owners = []
        if plan is not None:
            specs = {
                "total_atm": (plan.total_atm, np.int32),
                "total_bas": (plan.total_bas, np.int32),
                "total_env": (plan.total_env, np.float64),
                "ao_loc": (plan.ao_loc, np.int32),
                "group_shell_offsets": (plan.group_shell_offsets, np.int32),
                "ao_order": (plan.ao_order, np.int32),
                "ao_transform": (plan.ao_transform, np.float64),
                "aux_transform": (plan.aux_transform, np.float64),
            }
            for name, (value, dtype) in specs.items():
                descriptor, owner = _host_array_tensor(value, dtype)
                descriptors[name] = descriptor
                owners.append(owner)
        molecule, mol_keep = _molecule(mol)
        aux_molecule, aux_keep = _molecule(auxmol)
        request = abi.GintBuild(
            abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.GintBuild),
            flags=abi.BUILD_GINT_DF,
            screening_cutoff=float(
                screening_cutoff if plan is None else plan.screening_cutoff),
            nao=int(mol.nao), naux=int(auxmol.nao),
            nao_cart=0 if plan is None else int(plan.nao_cart),
            naux_cart=0 if plan is None else int(plan.naux_cart),
            ao_pair_types=0 if plan is None else int(plan.ao_pair_types),
            aux_types=0 if plan is None else int(plan.aux_types),
            **descriptors)
        _check(self._lib, self._lib.int8dfk_context_build_gint(
            self._ctx, C.byref(molecule), C.byref(aux_molecule),
            C.byref(request)))
        return self

    def wait_ready(self) -> "NativeContext":
        """Block until setup-side native disk work cannot cross this boundary.

        This preserves the built context and is a no-op for built tiers that do
        not have asynchronous disk finalization or setup prefetch reads.
        """
        self._need_open()
        _check(self._lib, self._lib.int8dfk_context_wait_ready(self._ctx))
        return self

    def get_jk(self, mol=None, dm=None, hermi: int = 1, with_j: bool = True,
               with_k: bool = True, omega: float | None = None, *, mo_coeff=None,
               mo_occ=None, standard_occupations: bool | None = None,
               stream=None, **_kw):
        """Allocate outputs and issue one asynchronous native C call.

        ``None`` delegates tagged-occupation classification to native code.
        ``True`` retains the explicit canonical compatibility contract;
        ``False`` selects native noncanonical handling (or the UHF density
        factorization fallback).
        """
        import cupy as cp

        self._need_open()
        self._reap_inflight()
        if dm is None:
            raise ValueError("dm is required")
        # `hermi != 1` and nonzero `omega` are rejected by C++ with an explicit
        # status (`tests/test_native_contract.py:199-204`), so there is no
        # Python-side gate here on purpose -- adding one only moves the error
        # type and hides which layer owns the contract.
        density = _device_f64_contiguous(dm)
        vj = cp.empty_like(density) if with_j else None
        vk = cp.empty_like(density) if with_k else None
        if stream is None:
            stream = cp.cuda.get_current_stream()
        # PySCF tagged arrays are accepted without Python-side factorization.
        if mo_coeff is None:
            mo_coeff = getattr(dm, "mo_coeff", None)
        if mo_occ is None:
            mo_occ = getattr(dm, "mo_occ", None)
        coeff = (_device_f64_contiguous(mo_coeff)
                 if mo_coeff is not None else None)
        occ = (_device_f64_contiguous(mo_occ)
               if mo_occ is not None else None)
        flags = ((abi.JK_WITH_J if with_j else 0) |
                 (abi.JK_WITH_K if with_k else 0) |
                 (abi.JK_HERMITIAN if hermi else 0) |
                 (abi.JK_TAGGED_MO if coeff is not None else 0) |
                 (abi.JK_STANDARD_OCCUPATIONS if standard_occupations is True else 0) |
                 (abi.JK_AUTO_OCCUPATIONS
                  if standard_occupations is None and coeff is not None else 0))
        request = abi.JKRequest(
            abi_version=abi.ABI_VERSION, struct_size=C.sizeof(abi.JKRequest),
            flags=flags, stream=int(stream.ptr), omega=float(omega or 0.0),
            dm=_tensor(density, readonly=True), mo_coeff=_tensor(coeff, readonly=True),
            mo_occ=_tensor(occ, readonly=True), vj=_tensor(vj), vk=_tensor(vk))
        _check(self._lib, self._lib.int8dfk_get_jk(self._ctx, C.byref(request)))
        # The C ABI is asynchronous.  Record after its compute->caller wait and
        # retain every descriptor owner so CuPy's pool cannot reuse an address
        # while native work is still queued.
        lifetime = (self._inflight_event_pool.pop()
                    if self._inflight_event_pool else
                    cp.cuda.Event(disable_timing=True))
        lifetime.record(stream)
        self._inflight_owners.append(
            (lifetime, (density, coeff, occ, vj, vk)))
        return vj, vk

    def reset(self, *, wait: bool = False) -> None:
        self._need_open()
        _check(self._lib, self._lib.int8dfk_context_reset(
            self._ctx, abi.RESET_WAIT if wait else 0))
        self._df_tensor_owner = None
        # A successful native reset proves there is no in-flight context work:
        # without RESET_WAIT the C ABI returns BUSY instead.  The Python-side
        # events only retain caller arrays for that work, so keeping their
        # owners after a successful non-waiting reset leaks an entire call's
        # tensors until a later get_jk/close.  Their event objects are safe to
        # reuse because the protected work has completed.
        self._inflight_event_pool.extend(
            event for event, _owners in self._inflight_owners)
        self._inflight_owners.clear()

    def metrics(self) -> dict[str, int]:
        self._need_open()
        value = abi.Metrics(abi_version=abi.ABI_VERSION,
                            struct_size=C.sizeof(abi.Metrics))
        _check(self._lib, self._lib.int8dfk_context_metrics(self._ctx, C.byref(value)))
        result = {name: int(getattr(value, name)) for name in (
            "state", "build_count", "jk_calls", "reconfigure_count", "failure_count",
            "kernel_launches", "scratch_high_water_bytes", "pending_events")}
        result.update(tagged_mo_calls=int(value.reserved[0]),
                      tagged_fast_k_calls=int(value.reserved[1]),
                      direct_dm_k_calls=int(value.reserved[2]),
                      transient_scratch_calls=int(value.reserved[3]),
                      transient_scratch_high_water_bytes=int(value.reserved[4]))
        return result

    def report_json(self) -> str:
        self._need_open()
        size = C.c_size_t()
        _check(self._lib, self._lib.int8dfk_context_report_json(
            self._ctx, None, C.byref(size)))
        # Async disk-tail counters can gain a digit between the size query and
        # the copy.  The C ABI reports the new required size in that case, so
        # retry instead of turning a valid live receipt into a spurious
        # ``unknown native error``.
        for _ in range(4):
            capacity = size.value
            buffer = C.create_string_buffer(capacity)
            status = self._lib.int8dfk_context_report_json(
                self._ctx, buffer, C.byref(size))
            if status == abi.STATUS_OK:
                return buffer.value.decode()
            if status != abi.STATUS_INVALID_ARGUMENT or size.value <= capacity:
                _check(self._lib, status)
        raise NativeError(
            abi.STATUS_INVALID_ARGUMENT,
            "native report kept growing while it was copied")

    def report(self) -> dict[str, Any]:
        return json.loads(self.report_json())

    def enable_storage_ablation(self, tile_budget_bytes: int) -> None:
        """Enable GPU-resident FP64 ZC32 accounting before build."""
        self._need_open()
        if not hasattr(self._lib, "int8dfk_context_enable_storage_ablation"):
            raise NativeUnavailableError(
                "loaded native library has no storage-ablation extension")
        tile_budget_bytes = int(tile_budget_bytes)
        if tile_budget_bytes < 1 << 20:
            raise ValueError("tile_budget_bytes must be at least 1 MiB")
        _check(self._lib,
               self._lib.int8dfk_context_enable_storage_ablation(
                   self._ctx, tile_budget_bytes))

    def debug_lblock(self, block: int, *, pair_begin: int = 0,
                     pair_count: int = -1, stream=None):
        """Return a byte-exact pair slice of one production digit L-block."""
        import cupy as cp

        self._need_open()
        if not hasattr(self._lib, "int8dfk_context_debug_lblock"):
            raise NativeUnavailableError(
                "loaded native library has no L-block debug extension")
        if stream is None:
            stream = cp.cuda.get_current_stream()
        size = C.c_uint64()
        _check(self._lib, self._lib.int8dfk_context_debug_lblock(
            self._ctx, int(block), int(pair_begin), int(pair_count), 0,
            C.byref(size), int(stream.ptr)))
        value = cp.empty(int(size.value), dtype=cp.uint8)
        _check(self._lib, self._lib.int8dfk_context_debug_lblock(
            self._ctx, int(block), int(pair_begin), int(pair_count),
            int(value.data.ptr), C.byref(size), int(stream.ptr)))
        stream.synchronize()
        return value

    def debug_storage(self, kind: str, *, stream=None):
        """Return a byte-exact copy of a resident setup artifact.

        This is a parity/debugging surface, not part of the J/K hot path.  Only
        uncompressed device-resident storage is available; the C ABI reports
        ``UNSUPPORTED`` for host, disk, compressed, or dense-fallback layouts.
        """
        import cupy as cp

        self._need_open()
        kinds = {
            "digits": abi.DEBUG_STORAGE_DIGITS,
            "scales": abi.DEBUG_STORAGE_SCALES,
            "symw": abi.DEBUG_STORAGE_SYMSCALE_W,
            "cprov": abi.DEBUG_STORAGE_CPROV,
            "solved": abi.DEBUG_STORAGE_SOLVED,
            "slot_ranks": abi.DEBUG_STORAGE_SLOT_RANKS,
            "rhs": abi.DEBUG_STORAGE_RHS,
            "last_ao_cart": abi.DEBUG_STORAGE_LAST_AO_CART,
            "last_ao_j": abi.DEBUG_STORAGE_LAST_AO_J,
            "provisional_digits": abi.DEBUG_STORAGE_PROVISIONAL_DIGITS,
            "g1_coefficient": abi.DEBUG_STORAGE_G1_COEFFICIENT,
            "g1_b_codes": abi.DEBUG_STORAGE_G1_B_CODES,
            "g1_b_scales": abi.DEBUG_STORAGE_G1_B_SCALES,
            "g1_output_codes": abi.DEBUG_STORAGE_G1_OUTPUT_CODES,
            "g1_output_base": abi.DEBUG_STORAGE_G1_OUTPUT_BASE,
            "g1_gamma": abi.DEBUG_STORAGE_G1_GAMMA,
            "g1_pair_ids": abi.DEBUG_STORAGE_G1_PAIR_IDS,
            "g1_coefficient_indices":
                abi.DEBUG_STORAGE_G1_COEFFICIENT_INDICES,
            "g1_rowmax": abi.DEBUG_STORAGE_G1_ROWMAX,
        }
        try:
            code = kinds[kind]
        except KeyError as exc:
            raise ValueError(f"unknown native debug storage {kind!r}") from exc
        if stream is None:
            stream = cp.cuda.get_current_stream()
        size = C.c_uint64()
        _check(self._lib, self._lib.int8dfk_context_debug_storage(
            self._ctx, code, 0, C.byref(size), int(stream.ptr)))
        value = cp.empty(int(size.value), dtype=cp.uint8)
        _check(self._lib, self._lib.int8dfk_context_debug_storage(
            self._ctx, code, int(value.data.ptr), C.byref(size), int(stream.ptr)))
        # The method is explicitly diagnostic and callers commonly compare on
        # the host immediately.  Make that contract deterministic instead of
        # exposing an undocumented context/source lifetime dependency.
        stream.synchronize()
        return value

    def enable_debug_capture(self, *, cprov: bool = False,
                             solved: bool = False,
                             runtime_g1: bool = False,
                             setup_phases: bool = False,
                             g1_first_block: bool = False) -> None:
        self._need_open()
        flags = ((abi.DEBUG_CAPTURE_CPROV if cprov else 0) |
                 (abi.DEBUG_CAPTURE_SOLVED if solved else 0) |
                 (abi.DEBUG_CAPTURE_RUNTIME_G1 if runtime_g1 else 0) |
                 (abi.DEBUG_CAPTURE_SETUP_PHASES if setup_phases else 0) |
                 (abi.DEBUG_CAPTURE_G1_FIRST_BLOCK if g1_first_block else 0))
        _check(self._lib, self._lib.int8dfk_context_debug_capture(
            self._ctx, flags))

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._lib.int8dfk_context_destroy(self._ctx)
            self._ctx = C.c_void_p()
            self._df_tensor_owner = None
            self._inflight_owners.clear()
            self._inflight_event_pool.clear()
            self._closed = True

    def __enter__(self) -> "NativeContext":
        self._need_open()
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["NativeCompatibilityError", "NativeContext", "NativeError",
           "NativeUnavailableError", "available", "load_library"]
