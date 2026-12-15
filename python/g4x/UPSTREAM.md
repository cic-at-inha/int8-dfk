# `g4x` — Minimal RHF + Density-Fitting Excerpt of GPU4PySCF v1.6.0

## Provenance

- **Upstream project:** [GPU4PySCF](https://github.com/pyscf/gpu4pyscf) `v1.6.0`
  (`gpu4pyscf-cuda13x==1.6.0`, commit `812a7a5a07b455ad89fd703c97a24d86c50c1ac7`)
- **License:** Apache License 2.0 (see [`LICENSE`](LICENSE))
- **Scope:** Restricted Hartree-Fock (RHF) + density fitting (DF) helpers only.
  Shared CUDA libraries (`.so`) are **not** bundled here; `g4x/lib/utils.py::load_library`
  loads either an SM120-rebuilt `libgint.so` (via `INT8_G4X_LIBDIR`,
  `third_party/gpu4pyscf_sm120/`, or `csrc/build/fusion/`) or the installed
  `gpu4pyscf` wheel's libraries via `importlib.util.find_spec`.

## Rationale

Importing full `gpu4pyscf` initializes direct-SCF Rys/J-engine kernels at module
import time, adding multi-second startup overhead that is unused by the INT8-DFK
density-fitted pipeline. `g4x` extracts only the RHF/DF infrastructure required
for one-electron integrals, SCF iteration drivers, DIIS, and AOT metric code
generation (`g4x/gto/int1e_own.py` and `g4x/gto/int2c2e_own.py`), keeping import
overhead minimal while preserving numerical compatibility with GPU4PySCF v1.6.0.

## Summary of Functional Changes Relative to Upstream

All files are namespace-renamed copies (`gpu4pyscf` -> `g4x`) with only the
following targeted changes:

| `g4x` module | Upstream source | Functional change |
|---|---|---|
| `__init__.py` | *(new)* | Checks installed `gpu4pyscf` version compatibility and configures the CuPy memory pool (`set_conditional_mempool_malloc`). |
| `__config__.py` | `__config__.py` | None. |
| `lib/*` | `lib/*` | `lib/utils.py::load_library` checks `INT8_G4X_LIBDIR`, `third_party/gpu4pyscf_sm120/`, `csrc/build/fusion/`, and installed `gpu4pyscf/lib`. |
| `gto/mole.py` | `gto/mole.py` | Redirects lazy `pbc.gto.int1e` import to `g4x.gto.int1e`. |
| `gto/ecp.py` | `gto/ecp.py` | None. |
| `gto/int1e.py` | `pbc/gto/int1e.py` | Imports `_rys_common` instead of `scf.jk`; loads `libpbc` directly; removes unused `fill_triu_bvk` import. |
| `gto/int1e_own.py`, `gto/int2c2e_own.py` | *(local codegen)* | Pure-Python McMurchie-Davidson code generation helpers also reused by `csrc/core/generate_metric_aot.py`. |
| `scf/_rys_common.py` | `scf/jk.py` *(excerpt)* | Retains `_nearest_power2` and `_create_q_cond` while omitting module-level `RYS_build_k_init` / `RYS_build_jk_init`. |
| `scf/hf.py` | `scf/hf.py` | Removes direct-SCF `jk`/`j_engine` top-level imports; redirects `get_hcore`/`get_ovlp` to `g4x.gto.int1e`. |
| `scf/{diis,dispersion,smearing,int4c2e}.py` | *(same)* | None. |
| `scf/__init__.py` | *(new)* | Exports `hf` / `RHF` only. |
| `df/df.py`, `df/df_jk.py` | `df/df.py`, `df/df_jk.py` | Defers `df_jk` import to `DF.get_jk`; restricts `get_veff` to RHF. |
| `df/int3c2e.py` | `df/int3c2e.py` | Adds optional `G4X_INT3C_SLICE_SYNC` control and reusable staging buffer parameter `buf=None` in `get_int3c2e_slice`. |
| `df/int3c2e_bdiv.py`, `df/int2c2e.py` | `df/int3c2e_bdiv.py`, `pbc/df/int2c2e.py` | Imports `_rys_common`; inlines minimal `kpts=None` helper functions without importing full `pbc`. |
