# GPU4PySCF `libgint.so` Rebuild for SM100 (NVIDIA B200)

The multi-digit accuracy evaluation in Section 3.1 / Figure 2 was carried out on
an NVIDIA B200 (`sm_100` / `sm_100a`) GPU. Prebuilt `gpu4pyscf-cuda13x==1.6.0`
wheels ship `sm_80` and `sm_120` cubins without native `sm_100` SASS, which adds
multi-second device-link startup overhead on B200.

## Tested Upstream Baseline

- **Package:** `gpu4pyscf-cuda13x==1.6.0`
- **Upstream commit:** `812a7a5a07b455ad89fd703c97a24d86c50c1ac7` (`v1.6.0`)
- **CUDA toolkit:** CUDA `13.0+`
- **Target architecture:** `-DCUDA_ARCHITECTURES=100-real`

## Build Instructions

```bash
git clone --branch v1.6.0 --depth 1 https://github.com/pyscf/gpu4pyscf.git /tmp/gpu4pyscf-v1.6.0
cd /tmp/gpu4pyscf-v1.6.0
git apply /path/to/int8-dfk/third_party/gpu4pyscf_sm100/patch_int3c2e_smem_cache_fix.diff
git apply /path/to/int8-dfk/third_party/gpu4pyscf_sm100/patch_bpcache_pointer_reuse_fix.diff

cmake -S gpu4pyscf/lib -B build-sm100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ARCHITECTURES=100-real
cmake --build build-sm100 --target gint cupy_helper -j "$(nproc)"
```

Then pass the rebuilt `libgint.so` to the optional SM100 build:

```bash
make -C csrc sm100 GINT_LIB=/tmp/gpu4pyscf-v1.6.0/build-sm100/gint/libgint.so -j "$(nproc)"
```

## License

GPU4PySCF is distributed under the Apache License 2.0 (see [`LICENSE`](LICENSE)).
