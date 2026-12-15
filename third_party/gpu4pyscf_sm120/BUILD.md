# GPU4PySCF `libgint.so` Rebuild for SM120 (RTX PRO 6000 Blackwell)

INT8-DFK uses GPU4PySCF's `libgint.so` for 3-center 2-electron `(pq|P)` integral evaluation.
Prebuilt `gpu4pyscf-cuda13x==1.6.0` wheels may ship PTX or non-SM120 cubins; to achieve native
`sm_120` performance without JIT overhead, rebuild `libgint.so` from GPU4PySCF `v1.6.0`
using the patch in this directory.

## Tested Upstream Baseline

- **Package:** `gpu4pyscf-cuda13x==1.6.0`
- **Upstream commit:** `812a7a5a07b455ad89fd703c97a24d86c50c1ac7` (`v1.6.0`)
- **CUDA toolkit:** CUDA `13.0.88` (or CUDA 13.0+)
- **Target architecture:** `-DCUDA_ARCHITECTURES=120-real`
- **ABI guard:** `GINTbpcache_guard_version() == 2`

## Build Instructions

```bash
git clone --branch v1.6.0 --depth 1 https://github.com/pyscf/gpu4pyscf.git /tmp/gpu4pyscf-v1.6.0
cd /tmp/gpu4pyscf-v1.6.0
git apply /path/to/int8-dfk/third_party/gpu4pyscf_sm120/gpu4pyscf-v1.6.0-sm120.diff

cmake -S gpu4pyscf/lib -B build-sm120 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ARCHITECTURES=120-real
cmake --build build-sm120 --target gint -j "$(nproc)"
```

Verify that the resulting `libgint.so` contains a native `sm_120` cubin and no PTX:

```bash
cuobjdump --list-elf build-sm120/gint/libgint.so
cuobjdump --list-ptx build-sm120/gint/libgint.so
```

Then pass the rebuilt library to the INT8-DFK build:

```bash
make -C csrc GINT_LIB=/tmp/gpu4pyscf-v1.6.0/build-sm120/gint/libgint.so -j "$(nproc)"
```

## License

GPU4PySCF is licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)).
