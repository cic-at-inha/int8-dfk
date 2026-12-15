#ifndef INT8DFK_H
#define INT8DFK_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define INT8DFK_API __declspec(dllexport)
#else
#  define INT8DFK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define INT8DFK_ABI_VERSION 3u
#define INT8DFK_MAX_NDIM 4u

typedef struct int8dfk_context int8dfk_context;

typedef enum int8dfk_status {
    INT8DFK_STATUS_OK = 0,
    INT8DFK_STATUS_INVALID_ARGUMENT = 1,
    INT8DFK_STATUS_INVALID_STATE = 2,
    INT8DFK_STATUS_UNSUPPORTED = 3,
    INT8DFK_STATUS_CUDA_ERROR = 4,
    INT8DFK_STATUS_OUT_OF_MEMORY = 5,
    INT8DFK_STATUS_BUSY = 6,
    INT8DFK_STATUS_INTERNAL = 7
} int8dfk_status;

typedef enum int8dfk_dtype {
    INT8DFK_DTYPE_F32 = 1,
    INT8DFK_DTYPE_F64 = 2,
    INT8DFK_DTYPE_I8 = 3,
    INT8DFK_DTYPE_I32 = 4,
    INT8DFK_DTYPE_I64 = 5,
    INT8DFK_DTYPE_U8 = 6
} int8dfk_dtype;

/* Read-only parity diagnostics.  These expose the canonical uncompressed
 * resident bytes only; compressed/host/disk tiers report UNSUPPORTED. */
typedef enum int8dfk_debug_storage_kind {
    INT8DFK_DEBUG_STORAGE_DIGITS = 1,
    INT8DFK_DEBUG_STORAGE_SCALES = 2,
    INT8DFK_DEBUG_STORAGE_SYMSCALE_W = 3,
    INT8DFK_DEBUG_STORAGE_CPROV = 6,
    INT8DFK_DEBUG_STORAGE_SOLVED = 7,
    INT8DFK_DEBUG_STORAGE_SLOT_RANKS = 8,
    INT8DFK_DEBUG_STORAGE_RHS = 9,
    INT8DFK_DEBUG_STORAGE_LAST_AO_CART = 10,
    INT8DFK_DEBUG_STORAGE_LAST_AO_J = 11,
    INT8DFK_DEBUG_STORAGE_PROVISIONAL_DIGITS = 12,
    INT8DFK_DEBUG_STORAGE_G1_COEFFICIENT = 13,
    INT8DFK_DEBUG_STORAGE_G1_B_CODES = 14,
    INT8DFK_DEBUG_STORAGE_G1_B_SCALES = 15,
    INT8DFK_DEBUG_STORAGE_G1_OUTPUT_CODES = 16,
    INT8DFK_DEBUG_STORAGE_G1_OUTPUT_BASE = 17,
    INT8DFK_DEBUG_STORAGE_G1_GAMMA = 18,
    INT8DFK_DEBUG_STORAGE_G1_PAIR_IDS = 19,
    INT8DFK_DEBUG_STORAGE_G1_COEFFICIENT_INDICES = 20,
    INT8DFK_DEBUG_STORAGE_G1_ROWMAX = 21
} int8dfk_debug_storage_kind;

typedef enum int8dfk_debug_capture_flag {
    INT8DFK_DEBUG_CAPTURE_CPROV = 1u << 1,
    INT8DFK_DEBUG_CAPTURE_SOLVED = 1u << 2,
    INT8DFK_DEBUG_CAPTURE_RUNTIME_G1 = 1u << 3,


    INT8DFK_DEBUG_CAPTURE_SETUP_PHASES = 1u << 4,
    INT8DFK_DEBUG_CAPTURE_G1_FIRST_BLOCK = 1u << 5,


} int8dfk_debug_capture_flag;

enum {
    INT8DFK_CONFIG_PRODUCTION = 1u << 0,
    INT8DFK_BUILD_DENSE_DF = 1u << 0,
    INT8DFK_BUILD_RAW_DF = 1u << 1,
    INT8DFK_BUILD_GINT_DF = 1u << 2,
    INT8DFK_MOL_ROHF = 1u << 0,
    INT8DFK_MOL_HAS_NELECTRON = 1u << 1,
    INT8DFK_TENSOR_DEVICE = 1u << 0,
    INT8DFK_TENSOR_READONLY = 1u << 1,
    INT8DFK_TENSOR_HOST = 1u << 2,
    INT8DFK_JK_WITH_J = 1u << 0,
    INT8DFK_JK_WITH_K = 1u << 1,
    INT8DFK_JK_HERMITIAN = 1u << 2,
    INT8DFK_JK_TAGGED_MO = 1u << 3,
    INT8DFK_JK_STANDARD_OCCUPATIONS = 1u << 4,
    /* `mo_coeff` IS the density factor.  It may be compact
     * [nao,mo_occ.shape[0]] or a [nao,nao] matrix zero-padded past those
     * live columns.  The caller already factorized D and both backends must
     * consume the *same* factor.  int8 quantisation is not invariant under
     * the choice of factor, so a backend that factorizes on its own cannot
     * be bit-identical on SCF cycle 0. */
    INT8DFK_JK_FACTORED_COEFFICIENTS = 1u << 5,
    /* Native descriptor classification.  Full-square RHF/UHF tags take the
     * canonical molecule-count path; compact RHF tags are weighted on device.
     * This remains distinct from the legacy pre-packed-factor flag above. */
    INT8DFK_JK_AUTO_OCCUPATIONS = 1u << 6,
    INT8DFK_RESET_WAIT = 1u << 0
};

typedef struct int8dfk_config_entry_v1 {
    uint32_t struct_size;
    uint32_t flags;
    const char* name;
    const char* value;
    const char* source;
    uint64_t reserved[2];
} int8dfk_config_entry_v1;

typedef struct int8dfk_config_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    int32_t device_ordinal;
    uint64_t entry_count;
    const int8dfk_config_entry_v1* entries;
    uint64_t reserved[4];
} int8dfk_config_v1;

/* PySCF host descriptors.  The context snapshots dimensions and scalar fields;
 * callers may release the arrays after build returns in the dense vertical slice. */
typedef struct int8dfk_molecule_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    int32_t charge;
    int32_t spin;
    int32_t cart;
    const int32_t* atm;
    uint64_t atm_rows;
    uint32_t atm_cols;
    uint32_t reserved0;
    const int32_t* bas;
    uint64_t bas_rows;
    uint32_t bas_cols;
    uint32_t reserved1;
    const double* env;
    uint64_t env_count;
    /* reserved[0] carries nelectron when MOL_HAS_NELECTRON is set. */
    uint64_t reserved[4];
} int8dfk_molecule_v1;

/* Host/CUDA array descriptor. `strides` are bytes and a zero stride vector means
 * canonical C order.  Exactly one of TENSOR_DEVICE/TENSOR_HOST is required for
 * build inputs; JK descriptors are device-only.  v1 generally requires
 * C-contiguous f64.  Raw int3c build inputs additionally accept the documented
 * [P,mu,nu] positive-stride transpose layouts used by PySCF providers. */
typedef struct int8dfk_tensor_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t dtype;
    int32_t device_ordinal;
    uint32_t ndim;
    uint64_t data;
    int64_t shape[INT8DFK_MAX_NDIM];
    int64_t strides[INT8DFK_MAX_NDIM];
    uint64_t reserved[4];
} int8dfk_tensor_v1;

/* Stage-2 vertical slice: an AO-symmetric orthonormal dense DF tensor
 * B[P,mu,nu] is supplied
 * by the transition setup harness.  Build snapshots host or device input into
 * context-owned storage.  Native integral setup will replace the source without
 * changing context/get_jk ABI entry points. */
typedef struct int8dfk_build_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t reserved0;
    int8dfk_tensor_v1 df_tensor;
    int8dfk_tensor_v1 permutation;
    int8dfk_tensor_v1 sym_scale;
    uint64_t reserved[4];
} int8dfk_build_v1;

/* Transition setup input before metric orthogonalization.  int3c contains
 * (P|mu nu) logically as [P,mu,nu] and metric contains (P|Q) in C order [P,Q].
 * Native build performs deterministic FP64 POTRF/TRSM and snapshots the
 * resulting B[P,mu,nu] into context-owned storage. */
typedef struct int8dfk_raw_build_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t reserved0;
    int8dfk_tensor_v1 int3c;
    int8dfk_tensor_v1 metric;
    uint64_t reserved[4];
} int8dfk_raw_build_v1;

/* Explicit CPU integral providers may stream bounded host chunks into one
 * synchronous native build call.  The provider must return the next logical
 * [count,nao,nao] f64 chunk beginning at aux_offset; C++ completes its copy
 * before requesting another chunk.  A nonzero provider status aborts the
 * transactional build. */
typedef int32_t (*int8dfk_raw_chunk_provider_v1)(
    void* user_data, int64_t aux_offset, int64_t max_aux,
    int8dfk_tensor_v1* out_chunk);

typedef struct int8dfk_raw_stream_build_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t reserved0;
    int64_t naux;
    int64_t nao;
    int64_t max_chunk_aux;
    int64_t reserved1;
    int8dfk_tensor_v1 metric;
    int8dfk_raw_chunk_provider_v1 provider;
    void* user_data;
    uint64_t reserved[4];
} int8dfk_raw_stream_build_v1;

/* Direct vendored-libgint build descriptor.  If group_shell_offsets is empty,
 * C++ derives segmentation, sorting, transforms, screening, and all product
 * metadata from the two molecule descriptors.  Nonempty plan tensors retain a
 * transition-only A/B path.  C++ owns integral launches, metric factorization,
 * and resident storage after this one synchronous call. */
typedef struct int8dfk_gint_build_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t reserved0;                    /* must be zero */
    /* Positive; host plan/call snapshot.  This is `double` because legacy
     * compares against the fp64 `1e-14` it was given; narrowing to `float`
     * moved the threshold by ~1e-22 and made the two arms' screening contracts
     * formally different even though no pair ever changed side. */
    double screening_cutoff;
    int64_t nao;
    int64_t naux;
    int64_t nao_cart;
    int64_t naux_cart;
    int64_t ao_pair_types;
    int64_t aux_types;
    /* Empty selects full native preprocessing.  Otherwise i32
     * [ao_group_count+1 + aux_types+1]: AO offsets are relative to the sorted
     * AO shell list; auxiliary offsets are absolute total_bas indices. */
    int8dfk_tensor_v1 group_shell_offsets;
    int8dfk_tensor_v1 total_atm;          /* i32 [natm,6] */
    int8dfk_tensor_v1 total_bas;          /* i32 [nbas,8] */
    int8dfk_tensor_v1 total_env;          /* f64 [nenv] */
    int8dfk_tensor_v1 ao_loc;             /* i32 [nbas+1] */
    int8dfk_tensor_v1 bas_pair2shls;      /* reserved; must be empty */
    int8dfk_tensor_v1 bas_pairs_locs;     /* reserved; must be empty */
    int8dfk_tensor_v1 ao_i_offsets;       /* reserved; must be empty */
    int8dfk_tensor_v1 ao_j_offsets;       /* reserved; must be empty */
    int8dfk_tensor_v1 ao_i_sizes;         /* reserved; must be empty */
    int8dfk_tensor_v1 ao_j_sizes;         /* reserved; must be empty */
    int8dfk_tensor_v1 ao_i_sph_offsets;   /* reserved; must be empty */
    int8dfk_tensor_v1 ao_j_sph_offsets;   /* reserved; must be empty */
    int8dfk_tensor_v1 ao_i_sph_sizes;     /* reserved; must be empty */
    int8dfk_tensor_v1 ao_j_sph_sizes;     /* reserved; must be empty */
    int8dfk_tensor_v1 ao_order;            /* i32 [nao], sorted -> original */
    int8dfk_tensor_v1 aux_offsets;        /* reserved; must be empty */
    int8dfk_tensor_v1 ao_transform;       /* f64 [nao_cart,nao], sorted */
    int8dfk_tensor_v1 aux_transform;      /* f64 [naux_cart,naux] */
    uint64_t reserved[4];
} int8dfk_gint_build_v1;

typedef struct int8dfk_jk_request_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t stream;                 /* cudaStream_t cast to uint64_t */
    double omega;                    /* v1 supports exactly 0.0 */
    int8dfk_tensor_v1 dm;            /* [nao,nao] or [spin,nao,nao] */
    int8dfk_tensor_v1 mo_coeff;      /* optional occupied-first canonical MOs */
    int8dfk_tensor_v1 mo_occ;        /* optional tag/shape contract; see below */
    int8dfk_tensor_v1 vj;            /* same rank/shape as dm when requested */
    int8dfk_tensor_v1 vk;            /* same rank/shape as dm when requested */
    uint64_t reserved[4];
} int8dfk_jk_request_v1;

/* JK_STANDARD_OCCUPATIONS retains the explicit canonical compatibility path.
 * JK_AUTO_OCCUPATIONS is native descriptor classification: full-square tags
 * derive counts from molecule nelectron/spin, while compact RHF tags are
 * occupation-weighted on device.  Omit both for native noncanonical RHF
 * selection or the existing UHF/untagged density-factorization fallback. */

typedef struct int8dfk_metrics_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t state;
    uint32_t reserved0;
    uint64_t build_count;
    uint64_t jk_calls;
    uint64_t reconfigure_count;
    uint64_t failure_count;
    uint64_t kernel_launches;
    uint64_t scratch_high_water_bytes;
    uint64_t pending_events;
    /* v1 diagnostics: tagged descriptors, factorized K, direct-density K. */
    uint64_t reserved[5];
} int8dfk_metrics_v1;

INT8DFK_API uint32_t int8dfk_abi_version(void);
INT8DFK_API const char* int8dfk_schema_sha256(void);
INT8DFK_API const char* int8dfk_last_error(void);

INT8DFK_API int32_t int8dfk_context_create(
    const int8dfk_config_v1* config, int8dfk_context** out_context);
INT8DFK_API int32_t int8dfk_context_configure(
    int8dfk_context* context, const int8dfk_config_v1* config);
INT8DFK_API int32_t int8dfk_context_build(
    int8dfk_context* context, const int8dfk_molecule_v1* molecule,
    const int8dfk_molecule_v1* aux_molecule, const int8dfk_build_v1* build);
INT8DFK_API int32_t int8dfk_context_build_raw(
    int8dfk_context* context, const int8dfk_molecule_v1* molecule,
    const int8dfk_molecule_v1* aux_molecule,
    const int8dfk_raw_build_v1* build);
INT8DFK_API int32_t int8dfk_context_build_raw_stream(
    int8dfk_context* context, const int8dfk_molecule_v1* molecule,
    const int8dfk_molecule_v1* aux_molecule,
    const int8dfk_raw_stream_build_v1* build);
INT8DFK_API int32_t int8dfk_context_build_gint(
    int8dfk_context* context, const int8dfk_molecule_v1* molecule,
    const int8dfk_molecule_v1* aux_molecule,
    const int8dfk_gint_build_v1* build);
/* Block until setup-side asynchronous disk finalization and prefetch reads
 * are complete.  This preserves the built store for subsequent get_jk calls. */
INT8DFK_API int32_t int8dfk_context_wait_ready(int8dfk_context* context);
INT8DFK_API int32_t int8dfk_context_reset(int8dfk_context* context, uint32_t flags);
INT8DFK_API void int8dfk_context_destroy(int8dfk_context* context);

INT8DFK_API int32_t int8dfk_get_jk(
    int8dfk_context* context, const int8dfk_jk_request_v1* request);
INT8DFK_API int32_t int8dfk_context_metrics(
    int8dfk_context* context, int8dfk_metrics_v1* metrics);
/* Size-query convention: set *inout_size=0 and buffer=NULL.  Required bytes,
 * including the final NUL, are returned in *inout_size. */
INT8DFK_API int32_t int8dfk_context_report_json(
    int8dfk_context* context, char* buffer, size_t* inout_size);
/* Opt-in GPU-resident storage ablation.  Must be called before build.  FP64
 * setup blocks are ZC32 encoded/decoded and byte-compared in device memory;
 * only aggregate counters appear in the context report. */
INT8DFK_API int32_t int8dfk_context_enable_storage_ablation(
    int8dfk_context* context, uint64_t tile_budget_bytes);
/* Decode one production digit L-block into a caller-owned device buffer.
 * destination=0 queries the exact raw byte count. */
INT8DFK_API int32_t int8dfk_context_debug_lblock(
    int8dfk_context* context, int64_t block, int64_t pair_begin,
    int64_t pair_count, uint64_t destination, uint64_t* inout_bytes,
    uint64_t stream);
/* Device-buffer size query/copy: destination=0 returns required bytes in
 * *inout_bytes.  Otherwise destination is a device pointer and stream is a
 * cudaStream_t cast to uint64_t. */
INT8DFK_API int32_t int8dfk_context_debug_storage(
    int8dfk_context* context, uint32_t kind, uint64_t destination,
    uint64_t* inout_bytes, uint64_t stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* INT8DFK_H */
