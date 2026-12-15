from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path
from typing import Any, NamedTuple

_DECLARATIONS: dict[str, tuple[str, str, str]] = {
    # Stored BASE-256 precision grade.  This is a create-time layout contract:
    # it sizes every persistent digit tensor and selects matching J/G1/G2 AOT
    # consumers.  k5 remains the byte-identical production default; k6/k7 are
    # accuracy-first FP64-master grades and must never silently fall back to k5.
    "INT8_KDIG":              ("setup", "5", "Number of base-256 INT8 digits for B and J/K contractions (5, 6, or 7)"),
    "INT8_TRIL_NVCOMP":       ("setup", "0", "Enable compressed triangular B storage (managed by storage tier)"),
    "INT8_TRIL_DEVCOMP":      ("setup", "0", "Keep compressed B resident in GPU memory (managed by storage tier)"),
    "G1_LBLK_HOST":           ("setup", "0", "Stream compressed B from pinned host memory (managed by storage tier)"),
    "INT8_PB_BLOCKPACK":      ("setup", "1", "Repack pair-group fragments into one encoded block per L-block"),
    # Native basis preprocessing used to allocate two dense host transforms
    # (nao_cart*nao and naux_cart*naux) even though the AO matrix is never
    # consumed and the metric transform is block-sparse.  Keep the old path as
    # an explicit A/B oracle; production stores only AO order plus exact sparse
    # metric entries.  The resulting device arithmetic and stored digits are
    # unchanged.
    "INT8_PB_COMPACT_TRANSFORMS": (
        "setup", "1", "Use sparse basis-transform metadata during native setup"),
    "INT8_FLUSH_BUF_REUSE":   ("setup", "1", "Reuse staging buffers across setup flush and block-pack calls"),
    "G1_LBLK":                ("setup", "384", "Auxiliary L-block width for G1 exchange contraction"),
    # These choices are read again by get_jk, but setup has already baked their
    # storage layout and persistent G1 artifacts. Calling them engine/idle-only
    # used to let context.configure() switch to a layout that was never built.
    # Here `phase=setup` means "must be fixed by setup", not "read exactly once".
    "G1_TRI_DIRECT":          ("setup", "0", "Gather A directly from triangular storage without materializing full buffer"),
    "G1_B_DIRECT":            ("setup", "0", "Gather B directly in G1 without persistent expanded buffer"),
    "G1_SCREEN":              ("setup", "1", "Enable per-AO screened pair compaction in native G1"),
    #   kc 0.35 c40h82 0.835× · 0.43 c30h62 0.908× · 0.46 c45h92 0.893× ·
    "G1_SCREEN_MAX_KC":       ("setup", "0.70",
                               "G1 half-transformation option (screen max kc)"),
    #      `tests/test_native_contract.py::test_native_g1_screen_is_exact_and_reduces_trips`
    "G1_KP_COMPACT":          ("setup", "1",
                               "G1 half-transformation option (kp compact)"),
    "INT8_TRSM_COMPACT":      ("setup", "1",
                               "INT8-DFK runtime option (trsm compact)"),
    "INT8_TRSM_COMPACT_MAX_RHO": ("setup", "0.95",
                               "INT8-DFK runtime option (trsm compact max rho)"),
    "INT8_TRIL_NVCOMP_ALGO":  ("setup", "ZC32", "INT8-DFK runtime option (tril nvcomp algo)"),
    "INT8_SCF_PREP_ASYNC":    ("engine", "auto",
                               "INT8-DFK runtime option (scf prep async)"),
    "INT8_HOSTMEM_GUARD":     ("setup", "1",
                               "Enable host memory cgroup headroom check before pinned allocation"),
    "INT8_HOSTMEM_RESERVE_GB": ("setup", "24",
                                 "Host memory headroom reserve in GB for the memory guard"),
    "INT8_ZC32_KERNEL":       ("engine", "v1",
                               "ZC32 decode kernel variant (v1 | v4 | v4z)"),
    "INT8_TRIL_NVCOMP_OPTS":  ("setup", "", "INT8-DFK runtime option (tril nvcomp opts)"),
    "INT8_ZC32_DECODE_CTAS":  ("engine", "0", "INT8-DFK runtime option (zc32 decode ctas)"),
    "INT8_NATIVE_LBLOCK_PREFETCH_GB": ("setup", "0", "INT8-DFK runtime option (native lblock prefetch gb)"),
    "INT8_NATIVE_COMPUTE_PRIORITY": ("setup", "0", "INT8-DFK runtime option (native compute priority)"),
    # The ring is allocated lazily on the first K call, then retained. An
    # idle-only reconfigure after that point was accepted but silently ignored.
    "INT8_TRIL_NVCOMP_NBUF":  ("setup", "3", "INT8-DFK runtime option (tril nvcomp nbuf)"),
    "INT8_VRAM_GB":           ("setup", "", "Target GPU memory budget in GB for automatic tier selection"),
    "INT8_TRIL_VRAM_GB":      ("setup", "", "INT8-DFK runtime option (tril vram gb)"),
    # ⭐⭐ disk-tier (3-tier VRAM↔pinned↔disk) — `int8_scf/tri_disk.py`.
    "INT8_TRIL_HOST_GB":      ("setup", "", "INT8-DFK runtime option (tril host gb)"),
    "INT8_TRIL_DISK_DIR":     ("setup", "/tmp", "INT8-DFK runtime option (tril disk dir)"),
    "INT8_TRIL_DISK_NBUF":    ("setup", "4", "INT8-DFK runtime option (tril disk nbuf)"),
    "INT8_TRIL_DISK_THREADS": ("setup", "16", "INT8-DFK runtime option (tril disk threads)"),
    "INT8_TRIL_DISK_CHUNK_MB": ("setup", "64", "INT8-DFK runtime option (tril disk chunk mb)"),
    "INT8_TRIL_DISK_ODIRECT": ("setup", "1", "INT8-DFK runtime option (tril disk odirect)"),
    "INT8_TRIL_DISK_KEEP":    ("setup", "0", "INT8-DFK runtime option (tril disk keep)"),
    "INT8_TRIL_DISK_CRC":     ("setup", "0", "INT8-DFK runtime option (tril disk crc)"),
    "INT8_TRIL_DISK_WOVERLAP": (
        "setup", "1",
        "INT8-DFK runtime option (tril disk woverlap)"),
    "INT8_PB_SLICE_BUF":      ("setup", "1", "INT8-DFK runtime option (pb slice buf)"),
    "INT8_TRIL_PIN_RATIO":    ("setup", "0.45", "INT8-DFK runtime option (tril pin ratio)"),
    "INT8_TRIL_PIN_CHUNK_MB": ("setup", "256", "INT8-DFK runtime option (tril pin chunk mb)"),
    "G1_JIT":                 ("core", "1", "G1 half-transformation option (jit)"),
    "G1_WS":                  ("engine", "3", "G1 half-transformation option (ws)"),
    "G1_WS_NST":              ("engine", "2", "G1 half-transformation option (ws nst)"),
    "INT8_SCALE_SLACK":       ("setup", "1", "INT8-DFK runtime option (scale slack)"),
    "G1_MUELL":               ("core", "1", "G1 half-transformation option (muell)"),
    "INT8_SYMSCALE":          ("core", "1", "INT8-DFK runtime option (symscale)"),
    "INT8_TRIL":              ("core", "1", "INT8-DFK runtime option (tril)"),
    "INT8_ARTIFACT":          ("core", "0", "Deprecated artifact flag (must remain 0)"),
    "G1_JIT_CACHE_DIR":       ("env", "", "G1 half-transformation option (jit cache dir)"),
    "G1_JIT_CUTLASS_INC":     ("env", "", "G1 half-transformation option (jit cutlass inc)"),
    "CUPY_CACHE_DIR":         ("env", "", "Configuration option (cupy cache dir)"),
    "INT8_SHIPPED_KERNELS":   ("env", "1", "INT8-DFK runtime option (shipped kernels)"),
    "INT8_COMPILE_TRAP":      ("env", "", "INT8-DFK runtime option (compile trap)"),
    "INT8_COMPILE_TRAP_OUT":  ("env", "", "INT8-DFK runtime option (compile trap out)"),
    "G1_DIAG":                ("engine", "", "G1 half-transformation option (diag)"),
    "G1_EXTRA_FLAGS":         ("engine", "", "G1 half-transformation option (extra flags)"),
    "G1_JIT_AUTOTUNE":        ("engine", "0", "G1 half-transformation option (jit autotune)"),
    "G1_JIT_AOT_ONLY":        ("engine", "0", "G1 half-transformation option (jit aot only)"),
    # AOT selection builds (or omits) persistent A/maps during setup; changing
    # it only at dispatch time can request artifacts that do not exist.
    "G1_AOT":                 ("setup", "auto",
                               "G1 half-transformation option (aot)"),
    "G1_JIT_BUCKET":          ("engine", "0", "G1 half-transformation option (jit bucket)"),
    "G1_JIT_BUCKET_MAX_PAD":  ("engine", "0.25", "G1 half-transformation option (jit bucket max pad)"),
    "G1_JIT_BUCKET_NJP":      ("engine", "", "G1 half-transformation option (jit bucket njp)"),
    "G1_JIT_BUCKET_W":        ("engine", "", "G1 half-transformation option (jit bucket w)"),
    "G1_JIT_MANIFEST":        ("engine", "", "G1 half-transformation option (jit manifest)"),
    "INT8_SCF_INIT_PROF":     ("engine", "0", "INT8-DFK runtime option (scf init prof)"),
    "INT8_SCF_CYCLE_PROF":    ("engine", "0", "INT8-DFK runtime option (scf cycle prof)"),
    "G1_JIT_NVCC":            ("engine", "/usr/local/cuda-13.0/bin/nvcc", "G1 half-transformation option (jit nvcc)"),
    "G1_JIT_STRICT":          ("engine", "0", "G1 half-transformation option (jit strict)"),
    "G1_JIT_VERBOSE":         ("engine", "0", "G1 half-transformation option (jit verbose)"),
    "G1_PERSIST":             ("engine", "0", "G1 half-transformation option (persist)"),
    "G1_SKIP_B0":             ("engine", "", "G1 half-transformation option (skip b0)"),
    "G1_UNPACK_WS":           ("engine", "3", "G1 half-transformation option (unpack ws)"),
    "G1_WS_NJP":              ("engine", "auto", "G1 half-transformation option (ws njp)"),
    "G2_2PASS":               ("engine", "0", "G2 Gram contraction option (2pass)"),
    "G2_FLAGS_OVERRIDE":      ("engine", "", "G2 Gram contraction option (flags override)"),
    "G2_INCR_NST":            ("engine", "", "G2 Gram contraction option (incr nst)"),
    "G2_INCR_TLO":            ("engine", "", "G2 Gram contraction option (incr tlo)"),
    "G2_NZSKIP":              ("engine", "", "G2 Gram contraction option (nzskip)"),
    "G2_NZ_TMA":              ("engine", "1", "G2 Gram contraction option (nz tma)"),
    "G2_SPLIT_K":             ("engine", "", "G2 Gram contraction option (split k)"),
    "G2_TLO_OVERRIDE":        ("engine", "", "G2 Gram contraction option (tlo override)"),
    "G2_WS":                  ("engine", "1", "G2 Gram contraction option (ws)"),
    "INCR_2ACC_DBUF":         ("engine", "1", "Configuration option (incr 2acc dbuf)"),
    "INCR_2ACC_NJP":          ("engine", "auto", "Configuration option (incr 2acc njp)"),
    "CONTRACT_ENGINE":        ("g4x", "", "Tensor contraction backend selection (default or cupy)"),
    "G4X_INT1E":              ("g4x", "own", "Configuration option (g4x int1e)"),
    "G4X_INT1E_BUDGET_GB":    ("g4x", "0.1", "Configuration option (g4x int1e budget gb)"),
    "G4X_INT1E_CACHE":        ("g4x", "1", "Configuration option (g4x int1e cache)"),
    "G4X_INT1E_FUSED":        ("g4x", "1", "Configuration option (g4x int1e fused)"),
    "G4X_INT1E_SP":           ("g4x", "1", "Configuration option (g4x int1e sp)"),
    "G4X_INT2C2E":            ("g4x", "own", "Configuration option (g4x int2c2e)"),
    "G4X_INT2C2E_MIN_NAUX":   ("g4x", "4000", "Configuration option (g4x int2c2e min naux)"),
    "G4X_INT3C_SLICE_SYNC":   ("g4x", "0", "Configuration option (g4x int3c slice sync)"),
    "INT8_G4X_LIBDIR":        ("g4x", "", "Override directory for GPU4PySCF libgint.so"),
    "INT8_G4X_SM100":         ("g4x", "1", "INT8-DFK runtime option (g4x sm100)"),
    "INT8_G4P_AOT":           ("mixed", "0", "gpu4pyscf AOT"),
    "G1_ELL":                 ("setup", "0", "G1 half-transformation option (ell)"),
    "G1_ELL_COLPAD":          ("setup", "128", "G1 half-transformation option (ell colpad)"),
    "G1_INCR_OCC2":           ("mixed", "", "G1 half-transformation option (incr occ2)"),
    "INCR_2ACC":              ("setup", "", "Configuration option (incr 2acc)"),
    "INCR_DELTA":             ("setup", "0", "Configuration option (incr delta)"),
    "INCR_FUSED_G1":          ("setup", "", "Configuration option (incr fused g1)"),
    "INCR_PREWARM":           ("setup", "1", "Configuration option (incr prewarm)"),
    "INT8_G4X":               ("setup", "1", "INT8-DFK runtime option (g4x)"),
    "INT8_PB_BACKEND":        ("setup", "legacy", "INT8-DFK runtime option (pb backend)"),
    "INT8_PB_BDIV_BATCH_GB":  ("setup", "", "INT8-DFK runtime option (pb bdiv batch gb)"),
    "INT8_PB_GROUP_SIZE":     ("setup", "128", "INT8-DFK runtime option (pb group size)"),
    "INT8_PB_GROUP_SIZE_AUX": ("setup", "1024", "INT8-DFK runtime option (pb group size aux)"),
    "INT8_PB_PAIR_CHUNK":     ("setup", "0", "INT8-DFK runtime option (pb pair chunk)"),
    "INT8_PB_PIECE_MERGE":    ("setup", "1", "INT8-DFK runtime option (pb piece merge)"),
    "INT8_PB_TRSM_COLS":      ("setup", "8192", "INT8-DFK runtime option (pb trsm cols)"),
    "INT8_GINT_ISSUE_THREADS": ("setup", "1", "INT8-DFK runtime option (gint issue threads)"),
    "INT8_GINT_BATCH": ("setup", "0", "INT8-DFK runtime option (gint batch)"),
    "INT8_NATIVE_LBLOCK_STREAM": ("setup", "1", "INT8-DFK runtime option (native lblock stream)"),
    # Final L-block placement used to stop the setup thread after every pack:
    # stream waited for page-lock+D2H, and disk waited for D2H before it could
    # assemble the next block.  Two encoded-output slots let a worker retire
    # block i while the GPU assembles i+1.  This changes scheduling only; the
    # encoded bytes, block order and persistent layout are unchanged.
    "INT8_NATIVE_LBLOCK_STORE_ASYNC": (
        "setup", "1", "INT8-DFK runtime option (native lblock store async)"),
    # Keep setup placement depth independent from the much larger runtime
    # decode ring.  Extra slots cost one maximum encoded frame each in setup
    # VRAM, but can keep the GPU producer moving while GPFS drains prior frames.
    "INT8_NATIVE_LBLOCK_STORE_NBUF": (
        "setup", "2", "INT8-DFK runtime option (native lblock store nbuf)"),
    "INT8_NATIVE_LBLOCK_BATCH_CONSUMERS": (
        "engine", "0", "INT8-DFK runtime option (native lblock batch consumers)"),
    # Remaining setup A/B controls.  These keep the newly exposed concurrency
    # and residency choices reversible until the quiet-GPU campaign selects a
    # production policy; the defaults retain the optimized implementation.
    "INT8_NATIVE_HOST_PLAN_ASYNC": (
        "setup", "1", "INT8-DFK runtime option (native host plan async)"),
    "INT8_NATIVE_RESOURCES_EAGER": (
        "setup", "1", "INT8-DFK runtime option (native resources eager)"),
    "INT8_NATIVE_PGROUP_ASYNC": (
        "setup", "1", "INT8-DFK runtime option (native pgroup async)"),
    "INT8_NATIVE_SETUP_TRIM": (
        "setup", "1", "INT8-DFK runtime option (native setup trim)"),
    "INT8_NATIVE_PGROUP_SETUP": ("setup", "1", "INT8-DFK runtime option (native pgroup setup)"),
    "INT8_NATIVE_PGROUP_GB":  (
        "setup", "80",
        "INT8-DFK runtime option (native pgroup gb)"),
    # Pair-group provisional compressed pieces are now placed adaptively:
    # device first, then bounded host, then the temporary disk tier.  `auto`
    # derives a safe budget from the live CUDA/cgroup headroom; numeric values
    # are useful for controlled A/B gates (0 disables that tier).
    "INT8_NATIVE_PGROUP_DEVICE_GB": (
        "setup", "auto",
        "INT8-DFK runtime option (native pgroup device gb)"),
    "INT8_NATIVE_PGROUP_HOST_GB": (
        "setup", "auto",
        "INT8-DFK runtime option (native pgroup host gb)"),
    "INT8_NATIVE_LBLOCK_NBUF": ("setup", "2", "INT8-DFK runtime option (native lblock nbuf)"),
    # Opt-in only: the explicit NBUF remains the lower bound and the default
    # effective depth.  The allocator promotes one fully constructed slot at a
    # time only while CUDA reports reserve headroom; an allocation failure is a
    # normal stop condition rather than an OOM that poisons the context.
    "INT8_NATIVE_LBLOCK_NBUF_AUTO": (
        "setup", "0", "INT8-DFK runtime option (native lblock nbuf auto)"),
    "INT8_NATIVE_LBLOCK_NBUF_MAX": (
        "setup", "4", "INT8-DFK runtime option (native lblock nbuf max)"),
    "INT8_NATIVE_LBLOCK_NBUF_RESERVE_GB": (
        "setup", "1", "INT8-DFK runtime option (native lblock nbuf reserve gb)"),
    "INT8_NATIVE_H2D_CAP_GBPS": (
        "engine", "0", "INT8-DFK runtime option (native h2d cap gbps)"),
    "INT8_NATIVE_LBLOCK_TRACE": (
        "engine", "0", "INT8-DFK runtime option (native lblock trace)"),
    "INT8_NATIVE_DISK_STRIPE_MB": (
        "setup", "16", "INT8-DFK runtime option (native disk stripe mb)"),
    # Read and write have separate controls.  The writer stripe also defines
    # the bounded shared bounce slot size.  Quiet-GPU paired receipts on
    # pool 4 by 14.6% (gly40) and 10.8% (gly70).  Eight 32 MiB slots cap the
    # setup writer pool at 256 MiB without changing setup VRAM.
    "INT8_NATIVE_DISK_WRITE_STRIPE_MB": (
        "setup", "32", "INT8-DFK runtime option (native disk write stripe mb)"),
    "INT8_NATIVE_DISK_WRITE_POOL_NBUF": (
        "setup", "8", "INT8-DFK runtime option (native disk write pool nbuf)"),
    # GPFS can schedule independent files separately.  Shards are file/offset
    # namespaces only: setup writes use the shared bounded stripe-bounce pool
    # below, rather than allocating one maximum-frame bounce per shard.
    # KEEP=1 deliberately retains the historical single-file contract.
    # The default remains conservative pending the normal quiet-GPU accuracy,
    # contamination, and paired-timing gate for a different shard count.
    "INT8_NATIVE_DISK_SHARDS": (
        "setup", "2", "INT8-DFK runtime option (native disk shards)"),
    "INT8_NATIVE_PGROUP_PINNED": ("setup", "1", "INT8-DFK runtime option (native pgroup pinned)"),
    # Legacy Python pair-block A/B knob. Native setup already allocates the
    # corresponding solve/gather temporaries from the context CUDA mempool
    # unconditionally, so recreating this toggle in C++ would only add a
    # synchronous regression arm. Keep it solely to reproduce legacy studies.
    "INT8_PB_POOL_F":         ("setup", "0", "INT8-DFK runtime option (pb pool f)"),
    "INT8_PB_METRIC_INV":     ("setup", "0", "INT8-DFK runtime option (pb metric inv)"),
    #     `storage.factorization = cusolver-potrf+trtri+int8-digit-gemm`.
    "INT8_PB_METRIC_INT8":    ("setup", "0", "INT8-DFK runtime option (pb metric int8)"),
    "INT8_PB_METRIC_NDIG":    ("setup", "6", "INT8-DFK runtime option (pb metric ndig)"),
    "INT8_PB_METRIC_MTS":     ("setup", "6", "INT8-DFK runtime option (pb metric mts)"),
    "INT8_TRIL_EXPAND_V":     ("setup", "2", "INT8-DFK runtime option (tril expand v)"),
    "INT8_TRIL_LPAD":         ("setup", "1", "INT8-DFK runtime option (tril lpad)"),
    "INT8_TRIL_PIN_ARENA":    ("setup", "0", "INT8-DFK runtime option (tril pin arena)"),
    "INT8_TRIL_PIN_KEEP":     ("setup", "0", "INT8-DFK runtime option (tril pin keep)"),
    "INT8_TRIL_PIN_ALLOC":    ("setup", "registered-huge",
                                "INT8-DFK runtime option (tril pin alloc)"),
    "INT8_TRIL_THP":          ("setup", "1", "INT8-DFK runtime option (tril thp)"),
    "INT8_TRIL_POP_THREADS":  ("setup", "4", "INT8-DFK runtime option (tril pop threads)"),
    "INT8_TRIL_TRANSIENT_GB": ("setup", "0", "INT8-DFK runtime option (tril transient gb)"),
    "INT8_TRIL_TRANSIENT_AUTO": ("setup", "1",
                                 "Auto-size transient arena to available VRAM in disk tier"),
    "INT8_PB_TAIL_FUSION":   ("setup", "1",
                                "INT8-DFK runtime option (pb tail fusion)"),
    "INT8_TRIL_BP_PIN_RECYCLE": ("setup", "1",
                                "INT8-DFK runtime option (tril bp pin recycle)"),
    "INT8_TRIL_PIECE_PAGEABLE": ("setup", "0",
                                 "INT8-DFK runtime option (tril piece pageable)"),
    "INT8_TRIL_BP_ARENA":     ("setup", "1",
                               "INT8-DFK runtime option (tril bp arena)"),
    "INT8_TRIL_VRAM_DEFER":   ("setup", "0", "INT8-DFK runtime option (tril vram defer)"),
    "J2_MUELL_LPER":          ("setup", "256", "Configuration option (j2 muell lper)"),
    "J2_MUELL_NOTRIL":        ("setup", "0", "Configuration option (j2 muell notril)"),
    "J_GAMMA_VEC":            ("engine", "4", "Configuration option (j gamma vec)"),
    "J_GAMMA_FROM_TRI":       ("engine", "0", "Configuration option (j gamma from tri)"),
    "INT8_SCF_FULL_TRAJ":     ("engine", "0", "INT8-DFK runtime option (scf full traj)"),
    "INT8_TRIL_PIN_DEFER":    ("setup", "0", "INT8-DFK runtime option (tril pin defer)"),
}


#
class KnobSpec(NamedTuple):
    name: str
    value_type: str               # bool | int | float | string | enum | tombstone
    default: str
    allowed: str
    owner: str
    phase: str
    reconfigure: str              # create-only | idle-only | process-only
    affects_digest: bool
    availability: str             # production | development
    safe_test_value: str
    native_consumer: str
    description: str


_ENUM_VALUES: dict[str, tuple[str, ...]] = {
    "INT8_SCF_PREP_ASYNC": ("auto", "0", "1"),
    "INT8_SCF_CYCLE_PROF": ("0", "event", "sync"),
    "INT8_TRIL_NVCOMP_ALGO": ("ZC32", "Bitcomp", "ANS", "Zstd", "LZ4"),
    "INT8_ZC32_KERNEL": ("v1", "v4", "v4z"),
    "INT8_COMPILE_TRAP": ("", "1", "strict"),
    "G1_WS": ("0", "1", "3", "4"),
    "G1_UNPACK_WS": ("0", "1", "3", "4"),
    "G1_WS_NJP": ("auto", "48", "64", "80", "96", "128", "160"),
    "G1_AOT": ("auto", "0", "1"),
    "G1_PERSIST": ("0", "1", "2"),
    "G1_SKIP_B0": ("", "1", "2"),
    "G1_DIAG": ("", "noepi", "not2r"),
    "G2_NZSKIP": ("", "0", "1"),
    "G2_WS": ("0", "1"),
    "INCR_2ACC_NJP": ("auto", "48", "64", "80", "96", "128", "160"),
    "G1_INCR_OCC2": ("", "0", "1"),
    "INCR_2ACC": ("", "0", "1"),
    "INCR_FUSED_G1": ("", "0", "1"),
    "INT8_PB_METRIC_INT8": ("0", "1", "2"),
    "J_GAMMA_VEC": ("0", "1", "2", "3", "4"),
    "CONTRACT_ENGINE": ("", "cutensor", "cupy"),
    "G4X_INT1E": ("own", "libpbc", "cpu"),
    "G4X_INT2C2E": ("auto", "own", "cpu"),
    "INT8_PB_BACKEND": ("legacy", "bdiv", "auto"),
    "INT8_TRIL_PIN_ALLOC": ("cuda-host-alloc", "registered", "registered-huge",
                             "write-combined"),
}

_INT_NAMES = {
    "G1_WS_NST", "INT8_ZC32_DECODE_CTAS", "INT8_NATIVE_COMPUTE_PRIORITY",
    "INT8_NATIVE_DISK_SHARDS",
    "INT8_TRIL_NVCOMP_PRIO", "INT8_PB_PAIR_CHUNK", "INT8_PB_POOL_F",
    "INT8_PB_METRIC_INV", "INT8_TRIL_PIN_ARENA", "G2_TLO_OVERRIDE",
    "G2_SPLIT_K",
}
_BOOL_NAMES = {"INT8_PB_POOL_F", "INT8_PB_METRIC_INV", "INT8_TRIL_PIN_ARENA"}
_STRING_NAMES = {
    "G1_JIT_BUCKET_NJP", "G1_JIT_BUCKET_W",
    "INT8_NATIVE_PGROUP_DEVICE_GB", "INT8_NATIVE_PGROUP_HOST_GB",
}
_FLOAT_NAMES = {
    "INT8_SCALE_SLACK", "G1_PSCREEN_TAU", "G1_KSUP_TAU", "G1_SCREEN_MAX_KC",
    "G2_VMASK_MARGIN",
    "G2_VMASK_TAU", "INT8_TRIL_TRANSIENT_GB", "INT8_NATIVE_H2D_CAP_GBPS",
}
_NUMERIC_SUFFIXES = (
    "_NBUF", "_THREADS", "_CHUNK_MB", "_CHUNK", "_NST", "_NJP", "_NAUX",
    "_COLPAD", "_LGROUPS", "_LGROUPS_MAX", "_TRSM_COLS", "_NDIG", "_MTS",
    "_AUX_BLK", "_EXPAND_V", "_POP_THREADS", "_LPER", "_TMP_N", "_PRIO",
)
_FLOAT_SUFFIXES = ("_GB", "_RATIO", "_TAU", "_MARGIN", "_SLACK", "_MAX_PAD")

_DIGEST_NEUTRAL = {
    "INT8_SETUP_PROF", "G1_JIT_VERBOSE", "G1_JIT_MANIFEST", "G1_JIT_CACHE_DIR",
    "CUPY_CACHE_DIR", "INT8_SHIPPED_KERNELS", "G1_JIT_NVCC", "G1_CODES_DEBUG",
    "INT8_PREWARM", "INCR_PREWARM", "G1_JIT_AUTOTUNE", "INT8_RUNTIME_PROF",
    "INT8_SCF_INIT_PROF", "INT8_SCF_CYCLE_PROF", "INT8_COMPILE_TRAP", "INT8_COMPILE_TRAP_OUT",
    "INT8_NATIVE_H2D_CAP_GBPS", "INT8_NATIVE_LBLOCK_TRACE",
    "INT8_ZC32_DECODE_CTAS", "INT8_NATIVE_COMPUTE_PRIORITY", "INT8_NATIVE_LBLOCK_PREFETCH_GB",
}

_DEVELOPMENT_MARKERS = (
    "DEBUG", "DIAG", "PROF", "OVERRIDE", "EXTRA", "SKIP", "GATE", "TRITON",
    "COMPILE_TRAP", "AUTOTUNE", "JIT",
)

_PRODUCTION_NAMES = {"G2_NZSKIP", "G1_JIT_AOT_ONLY", "G1_AOT"}

_SAFE_VALUES = {
    "INT8_TRIL_NVCOMP_OPTS": "algorithm_type=1",
    "INT8_TRIL_DISK_NBUF": "2", "INT8_TRIL_DISK_THREADS": "8",
    "INT8_TRIL_DISK_CHUNK_MB": "8", "INT8_TRIL_PIN_CHUNK_MB": "128",
    "INT8_NATIVE_DISK_WRITE_POOL_NBUF": "4",
    "G1_WS_NST": "1", "G1_JIT_BUCKET_NJP": "64,128",
    "G1_JIT_BUCKET_W": "256,512", "G1_EXTRA_FLAGS": "-lineinfo",
    "G2_INCR_NST": "2", "G2_INCR_TLO": "1", "G2_TLO_OVERRIDE": "2",
    "G2_SPLIT_K": "8", "G2_FLAGS_OVERRIDE": "-DG2_NST=2",
    "G1_ELL_COLPAD": "256", "INT8_PB_GROUP_SIZE": "256",
    "INT8_PB_GROUP_SIZE_AUX": "2048", "INT8_PB_LGROUPS_MAX": "2",
    "INT8_PB_TRSM_COLS": "16384", "INT8_PB_METRIC_NDIG": "6",
    "INT8_PB_METRIC_MTS": "5", "INT8_TRIL_EXPAND_V": "1",
    "INT8_TRIL_POP_THREADS": "2", "J2_MUELL_LPER": "128",
}


def _schema_type(name: str, default: str) -> str:
    if name == "INT8_ARTIFACT":
        return "tombstone"
    if name in _ENUM_VALUES:
        return "enum"
    if name in _STRING_NAMES:
        return "string"
    if name in _BOOL_NAMES:
        return "bool"
    if name in _FLOAT_NAMES or name.endswith(_FLOAT_SUFFIXES):
        return "float"
    if name in _INT_NAMES or name.endswith(_NUMERIC_SUFFIXES):
        return "int"
    if default in ("0", "1"):
        return "bool"
    try:
        int(default)
    except ValueError:
        try:
            float(default)
        except ValueError:
            return "string"
        return "float"
    return "int"


def _allowed(name: str, typ: str, default: str) -> str:
    if typ == "tombstone":
        return "0"
    if typ == "enum":
        return "|".join("<empty>" if x == "" else x for x in _ENUM_VALUES[name])
    if typ == "bool":
        return "0|1"
    if typ == "int":
        return ("<empty>|integer" if default == "" else "integer")
    if typ == "float":
        return ("<empty>|finite-float" if default == "" else "finite-float")
    return "string"


def _safe_value(name: str, typ: str, default: str) -> str:
    if name in _SAFE_VALUES:
        return _SAFE_VALUES[name]
    if typ == "tombstone":
        return "0"
    if typ == "enum":
        return next(x for x in _ENUM_VALUES[name] if x != default)
    if typ == "bool":
        return "0" if default == "1" else "1"
    if typ == "int":
        if name == "G1_LBLK":
            return "256" if default != "256" else "384"
        if default == "":
            return "1"
        return str(int(default) + (1 if int(default) >= 0 else -1))
    if typ == "float":
        if default == "":
            return "1"
        value = float(default)
        return repr(value * 0.5 if value else 1.0)
    if name.endswith(("_DIR", "_OUT", "_MANIFEST")):
        return "/tmp/int8dfk-test"
    return default or "test"


def _owner_phase(owner: str) -> tuple[str, str, str]:
    normalized = {"mixed": "engine", "env": "process"}.get(owner, owner)
    if normalized == "process":
        return normalized, "process", "process-only"
    if normalized == "engine":
        return normalized, "get_jk", "idle-only"
    return normalized, normalized, "create-only"


def _make_schema() -> dict[str, KnobSpec]:
    out: dict[str, KnobSpec] = {}
    consumers: set[str] = set()
    for name, (legacy_owner, default, description) in _DECLARATIONS.items():
        typ = _schema_type(name, default)
        owner, phase, change = _owner_phase(legacy_owner)
        consumer = "NativeConfig::" + name.lower()
        if consumer in consumers:
            raise RuntimeError(f"Duplicate native consumer: {consumer}")
        consumers.add(consumer)
        availability = ("development" if (name not in _PRODUCTION_NAMES
                                           and any(x in name for x in _DEVELOPMENT_MARKERS))
                        else "production")
        out[name] = KnobSpec(
            name=name, value_type=typ, default=default,
            allowed=_allowed(name, typ, default), owner=owner, phase=phase,
            reconfigure=change, affects_digest=name not in _DIGEST_NEUTRAL,
            availability=availability, safe_test_value=_safe_value(name, typ, default),
            native_consumer=consumer, description=description)
    return out


SCHEMA: dict[str, KnobSpec] = _make_schema()

REGISTRY: dict[str, tuple[str, str, str]] = {
    name: (_DECLARATIONS[name][0], spec.default, spec.description)
    for name, spec in SCHEMA.items()
}


def validate_value(name: str, value: Any, *, production: bool = False) -> str:
    if name not in SCHEMA:
        raise KeyError(f"Unregistered knob {name!r}")
    spec = SCHEMA[name]
    text = str(value).strip()
    if production and spec.availability != "production" and text != spec.default:
        raise ValueError(f"{name} is a development knob and cannot be used in production context")
    if spec.value_type == "tombstone":
        if text != "0":
            raise ValueError("INT8_ARTIFACT is removed; only tombstone value 0 is accepted")
    elif spec.value_type == "enum":
        if text not in _ENUM_VALUES[name]:
            raise ValueError(f"{name}={text!r}: allowed values are {spec.allowed}")
    elif spec.value_type == "bool":
        if text not in ("0", "1"):
            raise ValueError(f"{name}={text!r}: bool must be 0 or 1")
    elif spec.value_type == "int":
        if text == "" and spec.default == "":
            return text
        try:
            int(text)
        except ValueError as exc:
            raise ValueError(f"{name}={text!r}: must be an integer") from exc
    elif spec.value_type == "float":
        if text == "" and spec.default == "":
            return text
        import math
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"{name}={text!r}: must be a float") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name}={text!r}: must be a finite float")
    return text


def validate_config(values: dict[str, Any], *, production: bool = False) -> dict[str, str]:
    unknown = sorted(set(values) - set(SCHEMA))
    if unknown:
        raise ValueError(f"Unregistered knob {unknown}")
    return {name: validate_value(name, values.get(name, spec.default),
                                 production=production)
            for name, spec in SCHEMA.items()}

#
#

_UNSET: Any = object()

_LEDGER: dict[str, dict[str, Any]] = {}
_IN_KNOB = False


def _record(name: str, value: str | None, source: str) -> None:
    e = _LEDGER.get(name)
    if e is None:
        e = _LEDGER[name] = {"values": {}, "sources": set(), "miss": 0}
    if value is None:
        e["miss"] += 1
    else:
        e["values"][value] = e["values"].get(value, 0) + 1
    e["sources"].add(source)


def knob(name: str, default: Any = _UNSET) -> str:
    global _IN_KNOB
    if name not in REGISTRY:
        raise KeyError(f"Unregistered knob {name!r} -- register it in REGISTRY")
    _IN_KNOB = True
    try:
        v = os.environ.get(name)
    finally:
        _IN_KNOB = False
    if v is None or v.strip() == "":
        v = REGISTRY[name][1] if default is _UNSET else str(default)
        _record(name, v, "default")
    else:
        _record(name, v, "env")
    return v


def knob_b(name: str, default: Any = _UNSET) -> bool:
    return knob(name, default) == "1"


def knob_i(name: str, default: Any = _UNSET) -> int:
    v = knob(name, default)
    return int(v) if str(v).strip() else 0


def knob_f(name: str, default: Any = _UNSET) -> float:
    v = knob(name, default)
    return float(v) if str(v).strip() else 0.0


def ledger() -> dict[str, dict[str, Any]]:
    return {k: {"values": dict(v["values"]), "sources": set(v["sources"]),
                "miss": v["miss"]} for k, v in _LEDGER.items()}


def reset_ledger() -> None:
    _LEDGER.clear()


@contextlib.contextmanager
def trace(*, hook_environ: bool = True, reset: bool = True):
    if reset:
        reset_ledger()
    if not hook_environ:
        yield _LEDGER
        return
    cls = type(os.environ)
    orig = cls.__getitem__

    def patched(self, key):
        try:
            v = orig(self, key)
        except KeyError:
            if not _IN_KNOB and type(key) is str and key in REGISTRY:
                _record(key, None, "unset")
            raise
        if not _IN_KNOB and type(key) is str and key in REGISTRY:
            _record(key, v, "env")
        return v

    cls.__getitem__ = patched
    try:
        yield _LEDGER
    finally:
        cls.__getitem__ = orig


def coverage(p=None) -> dict[str, list]:
    env = (p.to_env() if p is not None else {})
    want = (p.explicit() if p is not None else {})
    read = set(_LEDGER)
    return {
        "unread_explicit": sorted(k for k in want if k not in read),
        "unread": sorted(k for k in env if k not in read),
        "unmanaged": sorted(k for k in read if k not in env),
        "conflict": sorted(k for k, v in _LEDGER.items() if len(v["values"]) > 1),
    }


def report(p=None) -> str:
    env = (p.to_env() if p is not None else {})
    want = (p.explicit() if p is not None else {})
    out = [f"knobs read: {len(_LEDGER)}"
           + (f" | injected: {len(env)} (explicit: {len(want)})" if env else "")]
    for k in sorted(_LEDGER):
        v = _LEDGER[k]
        vals = " | ".join(f"{val!r}×{n}" for val, n in sorted(v["values"].items()))
        if v["miss"]:
            vals = (vals + " | " if vals else "") + f"unset x{v['miss']}"
        mark = "*" if k in want else (" " if k in env else "!")
        out.append(f"  {mark} {k:26s} {vals}   ({'·'.join(sorted(v['sources']))})")
    cov = coverage(p)
    for tag, why in (("unread_explicit", "explicitly set but never read"),
                     ("conflict", "value changed during execution")):
        if cov[tag]:
            out.append(f"  [!] {tag}: {cov[tag]}  ({why})")
    if cov["unread"] and not cov["unread_explicit"]:
        out.append(f"  ({len(cov['unread'])} default knobs unused on this path)")
    return "\n".join(out)


_SCAN_DIRS = ("int8_scf", "g4x")
_SCAN_FILES = ()
_NATIVE_SCAN_DIRS = ("native/src", "native/generated")
#   (`config_value`/`config_text`/`config_enabled`/`config_group_size`/
_NATIVE_READ_RE = re.compile(
    r'config_[a-z_]*\(\s*(?:context\s*,\s*)?"([A-Z][A-Z0-9_]{2,})"')
_READ_RE = re.compile(
    r'(?:os\.environ\.get|knob_[bif]|knob)\(\s*'
    r'["\']([A-Z][A-Z0-9_]{2,})["\']\s*(?:,\s*([^)#]*?)\s*)?\)')
_IDX_RE = re.compile(r'os\.environ\[\s*["\']([A-Z][A-Z0-9_]{2,})["\']\s*\](?!\s*=[^=])')
_FOREIGN = {"CUDA_VISIBLE_DEVICES", "PATH", "HOME", "TRITON_CACHE_DIR", "OMP_NUM_THREADS",
            "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_HOME", "TMPDIR"}

_DEFAULT_EXEMPT: dict[tuple[str, str], str] = {
    ("INT8_SETUP_PAIRBLOCK", "int8_scf/gpu_setup.py"):
        "Conditional default based on triangular layout support",
    ("INT8_TRIL_NVCOMP_ALGO", "int8_scf/setup_tri.py"):
        "Legacy non-pair-block default; production injects codec from caller",
    ("INT8_TRIL_NVCOMP_OPTS", "int8_scf/setup_layout.py"):
        "Default depends on selected compression codec",
    ("INT8_PB_GROUP_SIZE", "int8_scf/pairblock_gen.py"):
        "0 sentinel; effective default comes from vendored GROUP_SIZE (128)",
    ("CONTRACT_ENGINE", "g4x/lib/cutensor.py"):
        "Default depends on cuTENSOR availability (None | 'cupy')",
}


def _norm_default(x: str) -> str:
    x = str(x).strip().strip('"\'')
    if x in ("None", ""):
        return ""
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else repr(f)
    except ValueError:
        return x


_KNOB_FNS = {"knob", "knob_b", "knob_i", "knob_f"}


def _is_environ(node, aliases: set[str]) -> bool:
    import ast
    return (isinstance(node, ast.Attribute) and node.attr == "environ"
            and isinstance(node.value, ast.Name) and node.value.id in aliases)


def _scan_ast(txt: str) -> list[tuple[str, str]] | None:
    import ast
    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return None
    out: list[tuple[str, str]] = []
    aliases = {"os"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "os" and a.asname:
                    aliases.add(a.asname)

    def const_str(n):
        return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = None
            if isinstance(f, ast.Attribute) and f.attr == "get" and _is_environ(f.value, aliases):
                name = const_str(n.args[0]) if n.args else None
            elif isinstance(f, ast.Name) and f.id in _KNOB_FNS:
                name = const_str(n.args[0]) if n.args else None
            if name:
                dflt = ast.unparse(n.args[1]) if len(n.args) > 1 else ""
                out.append((name, dflt))
        elif isinstance(n, ast.Subscript) and _is_environ(n.value, aliases):
            if isinstance(n.ctx, ast.Load):
                s = const_str(n.slice)
                if s:
                    out.append((s, ""))
    return out


def _scan(root: Path) -> dict[str, list[tuple[str, str]]]:
    found: dict[str, list[tuple[str, str]]] = {}
    files = []
    for d in _SCAN_DIRS:
        files += sorted((root / d).rglob("*.py"))
    files += [root / f for f in _SCAN_FILES]
    for d in _NATIVE_SCAN_DIRS:
        directory = root / d
        if not directory.is_dir():
            continue
        for p in sorted(directory.iterdir()):
            if p.suffix not in (".cpp", ".cu", ".hpp", ".h"):
                continue
            try:
                text = p.read_text()
            except OSError:
                continue
            for name in _NATIVE_READ_RE.findall(text):
                found.setdefault(name, []).append(
                    (str(p.relative_to(root)), ""))
    for p in files:
        if p.name in ("params.py", "knobs.py"):
            continue
        try:
            txt = p.read_text()
        except OSError:
            continue
        rel = str(p.relative_to(root))
        hits = _scan_ast(txt)
        if hits is None:
            hits = []
            for line in txt.splitlines():
                code = line.split("#")[0]
                hits += [(m.group(1), m.group(2) or "") for m in _READ_RE.finditer(code)]
                hits += [(m.group(1), "") for m in _IDX_RE.finditer(code)]
        for k, d in hits:
            if re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", k):
                found.setdefault(k, []).append((rel, d))
    return found


def selftest(root: str | Path | None = None, verbose: bool = True) -> bool:
    root = Path(root or Path(__file__).resolve().parent)
    found = _scan(root)
    unreg = sorted(set(found) - set(REGISTRY) - _FOREIGN)
    dead = sorted(set(REGISTRY) - set(found) - {k for k, v in REGISTRY.items()
                                                if v[0] in ("core", "env")})
    drift = []
    for k, sites in sorted(found.items()):
        if k not in REGISTRY:
            continue
        reg = _norm_default(REGISTRY[k][1])
        for f, d in sites:
            if not d or (k, f) in _DEFAULT_EXEMPT:
                continue
            if _norm_default(d) != reg:
                drift.append((k, f, _norm_default(d), reg))
    ok = not unreg and not dead and not drift
    if verbose:
        n_inline = sum(1 for k, ss in found.items() for _, d in ss if d)
        print(f"  registry={len(REGISTRY)} | referenced={len(found)} | "
              f"inline_defaults={n_inline}")
        if unreg:
            print("  [x] unregistered (in source only -- add to REGISTRY):")
            for k in unreg:
                print(f"      {k:30s} {found[k][0][0]}")
        if dead:
            print("  [x] unused (in REGISTRY only):")
            for k in dead:
                print(f"      {k}")
        if drift:
            print("  [x] default drift:")
            for k, f, got, reg in drift:
                print(f"      {k:26s} {f}  source={got!r} REGISTRY={reg!r}")
        print("  " + ("OK" if ok else "MISMATCH"))
    return ok


if __name__ == "__main__":                      # python knobs.py
    import sys
    sys.exit(0 if selftest() else 1)
