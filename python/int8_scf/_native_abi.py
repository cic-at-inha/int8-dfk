# Auto-generated schema contract; do not edit by hand.
from __future__ import annotations

import ctypes as C

ABI_VERSION = 3
SCHEMA_SHA256 = 'd5db0be797c28cbae8a45f52084a94c7632b6914b327446fe5bdb5ab586a6aa2'

STATUS_OK = 0
STATUS_INVALID_ARGUMENT = 1
STATUS_INVALID_STATE = 2
STATUS_UNSUPPORTED = 3
STATUS_CUDA_ERROR = 4
STATUS_OUT_OF_MEMORY = 5
STATUS_BUSY = 6
STATUS_INTERNAL = 7

DTYPE_F32 = 1
DTYPE_F64 = 2
DTYPE_I8 = 3
DTYPE_I32 = 4
DTYPE_I64 = 5
DTYPE_U8 = 6

CONFIG_PRODUCTION = 1 << 0
BUILD_DENSE_DF = 1 << 0
BUILD_RAW_DF = 1 << 1
BUILD_GINT_DF = 1 << 2
MOL_HAS_NELECTRON = 1 << 1
JK_WITH_J = 1 << 0
JK_WITH_K = 1 << 1
JK_HERMITIAN = 1 << 2
JK_TAGGED_MO = 1 << 3
JK_STANDARD_OCCUPATIONS = 1 << 4
JK_FACTORED_COEFFICIENTS = 1 << 5
JK_AUTO_OCCUPATIONS = 1 << 6
RESET_WAIT = 1 << 0
TENSOR_HOST = 1 << 2
DEBUG_STORAGE_DIGITS = 1
DEBUG_STORAGE_SCALES = 2
DEBUG_STORAGE_SYMSCALE_W = 3
DEBUG_STORAGE_CPROV = 6
DEBUG_STORAGE_SOLVED = 7
DEBUG_STORAGE_SLOT_RANKS = 8
DEBUG_STORAGE_RHS = 9
DEBUG_STORAGE_LAST_AO_CART = 10
DEBUG_STORAGE_LAST_AO_J = 11
DEBUG_STORAGE_PROVISIONAL_DIGITS = 12
DEBUG_STORAGE_G1_COEFFICIENT = 13
DEBUG_STORAGE_G1_B_CODES = 14
DEBUG_STORAGE_G1_B_SCALES = 15
DEBUG_STORAGE_G1_OUTPUT_CODES = 16
DEBUG_STORAGE_G1_OUTPUT_BASE = 17
DEBUG_STORAGE_G1_GAMMA = 18
DEBUG_STORAGE_G1_PAIR_IDS = 19
DEBUG_STORAGE_G1_COEFFICIENT_INDICES = 20
DEBUG_STORAGE_G1_ROWMAX = 21
DEBUG_CAPTURE_CPROV = 1 << 1
DEBUG_CAPTURE_SOLVED = 1 << 2
DEBUG_CAPTURE_RUNTIME_G1 = 1 << 3
DEBUG_CAPTURE_SETUP_PHASES = 1 << 4
DEBUG_CAPTURE_G1_FIRST_BLOCK = 1 << 5


class ConfigEntry(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("flags", C.c_uint32),
                ("name", C.c_char_p), ("value", C.c_char_p),
                ("source", C.c_char_p), ("reserved", C.c_uint64 * 2)]


class Config(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("device_ordinal", C.c_int32),
                ("entry_count", C.c_uint64), ("entries", C.POINTER(ConfigEntry)),
                ("reserved", C.c_uint64 * 4)]


class Molecule(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("charge", C.c_int32),
                ("spin", C.c_int32), ("cart", C.c_int32),
                ("atm", C.c_void_p), ("atm_rows", C.c_uint64),
                ("atm_cols", C.c_uint32), ("reserved0", C.c_uint32),
                ("bas", C.c_void_p), ("bas_rows", C.c_uint64),
                ("bas_cols", C.c_uint32), ("reserved1", C.c_uint32),
                ("env", C.c_void_p), ("env_count", C.c_uint64),
                ("reserved", C.c_uint64 * 4)]


class Tensor(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("dtype", C.c_uint32),
                ("device_ordinal", C.c_int32), ("ndim", C.c_uint32),
                ("data", C.c_uint64), ("shape", C.c_int64 * 4),
                ("strides", C.c_int64 * 4), ("reserved", C.c_uint64 * 4)]


class Build(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("reserved0", C.c_uint32),
                ("df_tensor", Tensor), ("permutation", Tensor),
                ("sym_scale", Tensor), ("reserved", C.c_uint64 * 4)]


class RawBuild(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("reserved0", C.c_uint32),
                ("int3c", Tensor), ("metric", Tensor),
                ("reserved", C.c_uint64 * 4)]


RawChunkProvider = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_int64, C.c_int64,
                              C.POINTER(Tensor))


class RawStreamBuild(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("reserved0", C.c_uint32),
                ("naux", C.c_int64), ("nao", C.c_int64),
                ("max_chunk_aux", C.c_int64), ("reserved1", C.c_int64),
                ("metric", Tensor), ("provider", RawChunkProvider),
                ("user_data", C.c_void_p), ("reserved", C.c_uint64 * 4)]


class GintBuild(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("reserved0", C.c_uint32),
                ("screening_cutoff", C.c_double),
                ("nao", C.c_int64), ("naux", C.c_int64),
                ("nao_cart", C.c_int64), ("naux_cart", C.c_int64),
                ("ao_pair_types", C.c_int64), ("aux_types", C.c_int64),
                ("group_shell_offsets", Tensor), ("total_atm", Tensor),
                ("total_bas", Tensor), ("total_env", Tensor),
                ("ao_loc", Tensor), ("bas_pair2shls", Tensor),
                ("bas_pairs_locs", Tensor), ("ao_i_offsets", Tensor),
                ("ao_j_offsets", Tensor), ("ao_i_sizes", Tensor),
                ("ao_j_sizes", Tensor), ("ao_i_sph_offsets", Tensor),
                ("ao_j_sph_offsets", Tensor), ("ao_i_sph_sizes", Tensor),
                ("ao_j_sph_sizes", Tensor), ("ao_order", Tensor),
                ("aux_offsets", Tensor),
                ("ao_transform", Tensor), ("aux_transform", Tensor),
                ("reserved", C.c_uint64 * 4)]


class JKRequest(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("flags", C.c_uint32), ("reserved0", C.c_uint32),
                ("stream", C.c_uint64), ("omega", C.c_double),
                ("dm", Tensor), ("mo_coeff", Tensor), ("mo_occ", Tensor),
                ("vj", Tensor), ("vk", Tensor), ("reserved", C.c_uint64 * 4)]


class Metrics(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("state", C.c_uint32), ("reserved0", C.c_uint32),
                ("build_count", C.c_uint64), ("jk_calls", C.c_uint64),
                ("reconfigure_count", C.c_uint64), ("failure_count", C.c_uint64),
                ("kernel_launches", C.c_uint64),
                ("scratch_high_water_bytes", C.c_uint64),
                ("pending_events", C.c_uint64), ("reserved", C.c_uint64 * 5)]


def bind(lib: C.CDLL) -> C.CDLL:
    ctxp = C.c_void_p
    lib.int8dfk_abi_version.argtypes = []
    lib.int8dfk_abi_version.restype = C.c_uint32
    lib.int8dfk_schema_sha256.argtypes = []
    lib.int8dfk_schema_sha256.restype = C.c_char_p
    lib.int8dfk_last_error.argtypes = []
    lib.int8dfk_last_error.restype = C.c_char_p
    lib.int8dfk_context_create.argtypes = [C.POINTER(Config), C.POINTER(ctxp)]
    lib.int8dfk_context_create.restype = C.c_int32
    lib.int8dfk_context_configure.argtypes = [ctxp, C.POINTER(Config)]
    lib.int8dfk_context_configure.restype = C.c_int32
    lib.int8dfk_context_build.argtypes = [ctxp, C.POINTER(Molecule),
                                          C.POINTER(Molecule), C.POINTER(Build)]
    lib.int8dfk_context_build.restype = C.c_int32
    lib.int8dfk_context_build_raw.argtypes = [ctxp, C.POINTER(Molecule),
                                              C.POINTER(Molecule), C.POINTER(RawBuild)]
    lib.int8dfk_context_build_raw.restype = C.c_int32
    lib.int8dfk_context_build_raw_stream.argtypes = [
        ctxp, C.POINTER(Molecule), C.POINTER(Molecule), C.POINTER(RawStreamBuild)]
    lib.int8dfk_context_build_raw_stream.restype = C.c_int32
    lib.int8dfk_context_build_gint.argtypes = [
        ctxp, C.POINTER(Molecule), C.POINTER(Molecule), C.POINTER(GintBuild)]
    lib.int8dfk_context_build_gint.restype = C.c_int32
    lib.int8dfk_context_wait_ready.argtypes = [ctxp]
    lib.int8dfk_context_wait_ready.restype = C.c_int32
    lib.int8dfk_context_reset.argtypes = [ctxp, C.c_uint32]
    lib.int8dfk_context_reset.restype = C.c_int32
    lib.int8dfk_context_destroy.argtypes = [ctxp]
    lib.int8dfk_context_destroy.restype = None
    lib.int8dfk_get_jk.argtypes = [ctxp, C.POINTER(JKRequest)]
    lib.int8dfk_get_jk.restype = C.c_int32
    lib.int8dfk_context_metrics.argtypes = [ctxp, C.POINTER(Metrics)]
    lib.int8dfk_context_metrics.restype = C.c_int32
    lib.int8dfk_context_report_json.argtypes = [ctxp, C.c_char_p,
                                                C.POINTER(C.c_size_t)]
    lib.int8dfk_context_report_json.restype = C.c_int32
    if hasattr(lib, "int8dfk_context_enable_storage_ablation"):
        lib.int8dfk_context_enable_storage_ablation.argtypes = [ctxp, C.c_uint64]
        lib.int8dfk_context_enable_storage_ablation.restype = C.c_int32
    if hasattr(lib, "int8dfk_context_debug_lblock"):
        lib.int8dfk_context_debug_lblock.argtypes = [
            ctxp, C.c_int64, C.c_int64, C.c_int64, C.c_uint64,
            C.POINTER(C.c_uint64), C.c_uint64]
        lib.int8dfk_context_debug_lblock.restype = C.c_int32
    lib.int8dfk_context_debug_capture.argtypes = [ctxp, C.c_uint32]
    lib.int8dfk_context_debug_capture.restype = C.c_int32
    lib.int8dfk_context_debug_storage.argtypes = [
        ctxp, C.c_uint32, C.c_uint64, C.POINTER(C.c_uint64), C.c_uint64]
    lib.int8dfk_context_debug_storage.restype = C.c_int32
    return lib
