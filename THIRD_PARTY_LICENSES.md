# Third-Party Licenses and Attributions

This repository distributes and depends on third-party open-source components
listed below.

## 1. GPU4PySCF (`python/g4x/`, `third_party/gpu4pyscf_sm120/`, and `third_party/gpu4pyscf_sm100/`)

- **Upstream project:** GPU4PySCF (<https://github.com/pyscf/gpu4pyscf>)
- **Version / commit:** `v1.6.0` (`812a7a5a07b455ad89fd703c97a24d86c50c1ac7`)
- **License:** Apache License 2.0 (full license text in [`python/g4x/LICENSE`](python/g4x/LICENSE), [`third_party/gpu4pyscf_sm120/LICENSE`](third_party/gpu4pyscf_sm120/LICENSE), and [`third_party/gpu4pyscf_sm100/LICENSE`](third_party/gpu4pyscf_sm100/LICENSE))
- **Usage and modifications:**
  - `python/g4x/` contains a minimal RHF + density-fitting subset renamed from `gpu4pyscf` to `g4x` to avoid direct-SCF module initialization overhead. All modifications are itemized in [`python/g4x/UPSTREAM.md`](python/g4x/UPSTREAM.md).
  - `third_party/gpu4pyscf_sm120/gpu4pyscf-v1.6.0-sm120.diff` provides a source patch to compile `libgint.so` cleanly for native `sm_120`.
  - `third_party/gpu4pyscf_sm100/` provides source patches (`patch_int3c2e_smem_cache_fix_20260817.diff` and `patch_bpcache_pointer_reuse_fix_20260820.diff`) for compiling `libgint.so` cleanly on native `sm_100` (B200).

## 2. NVIDIA CUTLASS (`third_party/cutlass/`)

- **Upstream project:** NVIDIA CUTLASS (<https://github.com/NVIDIA/cutlass>)
- **Pinned commit:** `becfce08cdb571497ed2c0813a0838e9ab472f47` (referenced via `.gitmodules`, not vendored in this archive)
- **License:** BSD 3-Clause License (copyright NVIDIA Corporation & Affiliates)
- **Usage:** Header-only CuTe / CUTLASS templates included during NVCC compilation of `csrc/kernels_sm120/`.

## 3. PySCF (runtime dependency)

- **Upstream project:** PySCF (<https://github.com/pyscf/pyscf>)
- **License:** Apache License 2.0
- **Usage:** External Python dependency for molecular basis-set parsing, auxiliary basis construction, and reference DF-RHF verification.
