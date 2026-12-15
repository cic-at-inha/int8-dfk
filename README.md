# INT8-DFK

**Accelerating Density-Fitted Exchange with Fused INT8 Contractions and Lossless Compression on a Workstation GPU**

Yoonsung Lee, Hyungjun Kim, and Sunghwan Choi

---

## Overview

INT8-DFK is a native CUDA/C++17 and Python implementation of INT8-only density-fitted Coulomb ($\mathbf{J}$) and Hartree–Fock exact-exchange ($\mathbf{K}$) evaluation for restricted Hartree–Fock (DF-RHF) on **NVIDIA SM120 Blackwell workstation GPUs** (evaluated on NVIDIA RTX PRO 6000 Blackwell).

- **5-digit base-256 INT8 representation (K5):** The three-center density-fitting tensor $\mathbf{B}$ is quantized once during setup and reused across all SCF cycles without keeping a persistent FP64 copy of $\mathbf{B}$.
- **Fused G1–G2 integer pipeline (`K5 (fusion)`):** The first exchange contraction (G1) requantizes the half-transformed intermediate $\mathbf{M}$ in its epilogue directly into the INT8 inputs of the second contraction (G2). A matched non-fusion control (`K5 (non-fusion)`) that exchanges $\mathbf{M}$ in FP64 is provided in the same build system.
- **Lossless ZC32 compression and tiered delivery:** Zero-coded 32-byte block compression (ZC32) strips all-zero 32-byte blocks losslessly and restores blocks on the GPU on demand across GPU VRAM (`resident`), host RAM (`stream`), and local NVMe (`disk_zc32`).
- **Curated manuscript data and scripts:** All source CSV/JSON tables and plotting scripts for Figures 1–5 and Supporting Information Figure S1 are bundled in [`paper_data/`](paper_data/).

---

## Repository Layout

```text
int8-dfk/
├── csrc/
│   ├── Makefile                  # SM120 build: fusion, nonfusion, cublas_ref, host-test
│   ├── include/                  # C ABI, config schema, radix/schedule/resource-guard headers
│   ├── core/                     # Native host orchestrator (core.cpp), OOC metric, setup, AOT generator
│   ├── kernels_sm120/
│   │   ├── common/               # Shared SM120 epilogue, liveness, and split-K reduction headers
│   │   ├── fusion/               # K5 (fusion) SM120 G1 kernel and integer epilogue headers
│   │   ├── nonfusion/            # K5 (non-fusion) FP64-boundary control G1 kernel
│   │   └── g2/                   # Deterministic SM120 G2 kernels (4-warp, 8-warp) and dispatch
│   ├── kernels_sm100/            # Optional SM100 (B200) multi-digit accuracy kernels & AOT generator (Figure 2)
│   ├── reference_cublas/         # Optional standalone cuBLAS FP64 emulation reference (libcbemu_dfk.so)
│   └── tests/                    # Pure-C++17 host contract tests (no GPU needed)
├── python/
│   ├── int8_scf/                 # Python API (Int8DFK, RunParams, NativeContext, ZC32, config)
│   ├── g4x/                      # Minimal Apache-2.0 GPU4PySCF v1.6.0 RHF+DF excerpt
│   ├── knobs.py                  # Runtime configuration schema and validation
│   ├── gpu_array.py              # GPU array helpers
│   └── xyz_io.py                 # .xyz loader for PySCF
├── third_party/
│   ├── cutlass/                  # NVIDIA CUTLASS 4.x git submodule
│   ├── gpu4pyscf_sm120/          # GPU4PySCF v1.6.0 SM120 libgint.so patch and rebuild guide
│   └── gpu4pyscf_sm100/          # GPU4PySCF v1.6.0 SM100 (B200) libgint.so patches and rebuild guide
├── benchmarks/
│   ├── run_purek.py              # Steady-state pure-K latency benchmark CLI
│   ├── run_scf.py                # End-to-end DF-RHF SCF benchmark CLI
│   ├── molecules/                # 45 manuscript .xyz geometries (test_set/, larger_systems/, limit_study/)
│   └── generators/               # Linear alkane geometry generator
├── paper_data/
│   ├── b200_accuracy/            # Accuracy and SCF convergence tables (Figure 2, Tables S1–S2)
│   ├── sm120_main/               # 30-system SM120 timing, SCF iterations, memory traffic (Figures 3–4)
│   ├── sm120_larger/             # Larger-system and ZC32 disk-backed benchmarks (Figure 5, Tables S4–S6)
│   ├── sm120_limit/              # Single-GPU size-limit measurements and wall model (Figure S1, Tables S7–S8)
│   └── scripts/                  # Scripts reproducing Figures 1–5 and Figure S1
├── tests/                        # CPU contract tests and GPU smoke tests
├── pyproject.toml
├── LICENSE
├── THIRD_PARTY_LICENSES.md
└── CITATION.cff
```

---

## Requirements

- **GPU execution:** NVIDIA SM120 Blackwell GPU (e.g., RTX PRO 6000 Blackwell), Linux x86-64, CUDA Toolkit 13.0+ (`nvcc`, `libcudart`, `libcublas`, `libcusolver`), GCC 11+ (`g++ -std=c++17`), NVIDIA CUTLASS 4.x (`becfce08cdb571497ed2c0813a0838e9ab472f47`), Python 3.11/3.12 with `numpy`, `scipy`, `h5py`, `pyscf>=2.7`, `cupy-cuda13x`, `gpu4pyscf-cuda13x==1.6.0`.
- **CPU tests and figure generation:** Python 3.11+ with `numpy`, `pandas`, `matplotlib`, `seaborn`, `pillow`, `pytest`, and `g++`.

---

## Build and Installation

### 1. Clone repository and NVIDIA CUTLASS submodule

```bash
git clone --recursive https://github.com/cic-at-inha/int8-dfk.git
cd int8-dfk
```

If cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

From a release tarball (without `.git`):

```bash
git clone https://github.com/NVIDIA/cutlass.git third_party/cutlass
git -C third_party/cutlass checkout becfce08cdb571497ed2c0813a0838e9ab472f47
```

### 2. Rebuild GPU4PySCF `libgint.so` for SM120 (recommended)

See [`third_party/gpu4pyscf_sm120/BUILD.md`](third_party/gpu4pyscf_sm120/BUILD.md) for patching and compiling a PTX-free `sm_120` `libgint.so` from GPU4PySCF `v1.6.0`.

### 3. Compile native SM120 libraries

```bash
make -C csrc \
  CUDA_HOME=/usr/local/cuda \
  CUTLASS_ROOT=$(pwd)/third_party/cutlass \
  GINT_LIB=/path/to/rebuilt/libgint.so \
  -j "$(nproc)"
```

This creates:
- `csrc/build/fusion/{libint8dfk_sm120_kernel.so,libint8dfk_core.so}` (`K5 (fusion)`)
- `csrc/build/nonfusion/{libint8dfk_sm120_kernel.so,libint8dfk_core.so}` (`K5 (non-fusion)`)

Optional standalone cuBLAS FP64 emulated reference backend (requires CUDA 13.1+ cuBLAS headers):

```bash
make -C csrc cublas_ref CUDA_HOME=/usr/local/cuda CUBLAS_REF_INC="-I/path/to/cu13/include"
```

Optional **SM100 (NVIDIA B200)** multi-digit accuracy build (Section 3.1 / Figure 2; generates the `sm_100a` AOT G1 instantiation set at build time and compiles `csrc/build/sm100/{libint8dfk_sm100.so,libint8dfk_core.so}` with power-of-two digit scales `SM100_POW2_SCALES=1`):

```bash
make -C csrc sm100 \
  CUDA_HOME=/usr/local/cuda \
  CUTLASS_ROOT=$(pwd)/third_party/cutlass \
  GINT_LIB=/path/to/rebuilt-sm100/libgint.so \
  -j "$(nproc)"
export INT8DFK_NATIVE_DIR=$(pwd)/csrc/build/sm100
```

### 4. Install Python package

```bash
pip install -e ".[gpu]"
```

For CPU-only testing and figure generation:

```bash
pip install -e ".[figures,dev]"
```

---

## Quickstart

### Python API

```python
from pyscf import df, gto
from int8_scf import Int8DFK, RunParams

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
    basis="def2-svp",
    verbose=0,
)
auxbasis = df.make_auxbasis(mol, mp2fit=False)  # def2-universal-jkfit
params = RunParams(kdig=5, tier="resident")  # "resident", "stream", or "disk"

with Int8DFK(mol, auxbasis=auxbasis, params=params) as dfk:
    res = dfk.scf(conv_tol=1e-8)
    print(res["converged"], res["cycles"], f"{res['e_tot']:.10f}")
```

Override which compiled library directory is loaded via `INT8DFK_NATIVE_DIR`:

```bash
export INT8DFK_NATIVE_DIR=$(pwd)/csrc/build/fusion
```

### Benchmark CLIs

```bash
# Pure-K steady-state benchmark (30-system test set)
python3 benchmarks/run_purek.py \
  --xyz benchmarks/molecules/test_set/water150.xyz \
  --basis def2-svp --mode resident --arm fusion

# Disk-backed ZC32 DF-RHF SCF benchmark (larger systems)
python3 benchmarks/run_scf.py \
  --xyz benchmarks/molecules/larger_systems/water300.xyz \
  --basis def2-svp --mode disk_zc32 --disk-dir /tmp/int8dfk_disk --arm fusion
```

---

## Reproducing Manuscript Figures

Regenerate Figures 1–5 and Supporting Information Figure S1 from [`paper_data/`](paper_data/) on any CPU machine:

```bash
python3 paper_data/scripts/make_all_figures.py --out-dir paper_data/figures
```

---

## Verification and Tests

```bash
# Pure-CPU C++17 and Python contract tests
make -C csrc host-test
pytest tests/

# SM120 GPU smoke tests (requires built libraries and GPU)
pytest -m gpu tests/test_sm120_gpu_smoke.py
```

---

## License and Citation

- Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
- Third-party software notices are listed in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
