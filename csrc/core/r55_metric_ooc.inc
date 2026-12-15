
//
// Why: the in-core metric phase holds the Cartesian metric (naux_cart^2), the dense transform (naux x naux_cart),
// its product scratch and the spherical metric (naux^2) at once -- about 4.5 naux^2 doubles -- and keeps the factor
// (naux^2) on the GPU through the whole three-centre loop.  For the SSD-filling disk-tier molecules (naux 59k-111k)
// that is 125-550 GB.  Here the spherical metric is built tile by tile, factorised panel by panel and kept on the
// host (lower triangle only); each pair-block flush applies L^-1 panel by panel.
//
// Tiles follow the auxiliary shell order of the compact transform (native setup plan): shell s owns the Cartesian
// rows [cart0, cart0 + ncart) and the sorted spherical columns [sph0, sph0 + nsph) of the transform T (offset of
// entry = cart * naux + sph), which is block diagonal.  A tile (row shells A, column shells B, A >= B) is
//     Msph[A, B] = T_A Mcart[A, B] T_B^T
// with Mcart[A, B] from the unchanged AOT kernel int8dfk_sm100_metric_2c_exact (bra = A shells, ket = B shells; its
// output offsets come from ao_loc, so a tile-local ao_loc copy places the tile in a small buffer).  The Cartesian
// values are therefore bit-identical to the in-core metric; the transform and the factorisation use different
// summation orders (rounding-level differences, the accuracy gates of the harness apply).
//
// Storage: panel p covers the spherical columns [col0[p], col0[p+1]) and holds rows [col0[p], naux), column-major,
// ld = naux - col0[p].  The panels end on shell boundaries.
//
// Entry points: r55_metric_ooc_build (metric + Cholesky; L replaces the metric in the panels), r55_metric_ooc_solve
// (F <- L^-1 F for a column-major (naux, used) block, ld = naux).

struct R55MetricOOC {
    int64_t n = 0;                               // naux (spherical)
    std::vector<int64_t> col0;                   // panel boundaries (P + 1)
    std::vector<std::vector<double>> panel;      // host panels, column-major
    // device cache: the first `cached` panels stay resident (budget R55_METRIC_DEVICE_GB)
    std::vector<double*> device;
    double* work = nullptr;                      // device panel buffer for streamed panels
    int64_t work_elements = 0;
    double build_ms = 0, potrf_ms = 0, solve_ms = 0;
    int64_t solves = 0, uploads_bytes = 0;

    cublasHandle_t emu = nullptr;
    int emu_bits = 0;
    void* emu_workspace = nullptr;
    size_t emu_workspace_bytes = 0;
    bool emu_timed = false;
    double emu_flops = 0, emu_seconds = 0, emu_min_tflops = 0;

    double emu_floor_tflops = 0, emu_guard_flops = 4e12;
    double emu_window_flops[4] = {0, 0, 0, 0}, emu_window_seconds[4] = {0, 0, 0, 0};
    int64_t emu_guard_seen = 0, emu_guard_solves = 0, emu_max_used = 0;

    std::vector<void*> pinned;
    double pinned_bytes = 0;

    bool pace = false;
    int pace_low = -99, pace_high = -99, pace_margin_min = 0;
    int64_t pace_waits = 0;
    double pace_wait_s = 0;
    void* nvml_lib = nullptr;
    void* nvml_device = nullptr;
    int (*nvml_margin)(void*, void*) = nullptr;
    int (*nvml_shutdown)() = nullptr;
    ~R55MetricOOC() {
        for (void* ptr : pinned) (void)cudaHostUnregister(ptr);
    }
    int64_t ld(size_t p) const { return n - col0[p]; }
    int64_t width(size_t p) const { return col0[p + 1] - col0[p]; }
};

struct R55AuxShell {
    int shell;      // index into the combined shell table (bra/ket list entry)
    int type;       // auxiliary type index (angular class) of the metric launch
    int angular;
    int64_t cart0, ncart, sph0, nsph;
};

static double r55_env_double(const char* name, double fallback) {
    const char* text = std::getenv(name);
    if (!text || !*text) return fallback;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (*end != '\0' || !(value >= 0)) invalid_state(std::string(name) + " is not a non-negative number");
    return value;
}


static int r55_metric_emu_bits_env() {
    const char* text = std::getenv("R55_METRIC_EMU_BITS");
    if (!text || !*text) return 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (*end != '\0') return -1;
    if (value == 0) return 0;
    return (value >= 54 && value <= 79) ? static_cast<int>(value) : -1;
}

// The solve handle.  `max_used` = widest right-hand side block (pair-block flush cap).
static void r55_metric_emu_init(int8dfk_context* context, R55MetricOOC* m, int64_t max_used) {
    const int bits = r55_metric_emu_bits_env();
    if (bits < 0) invalid("R55_METRIC_EMU_BITS must be 0 or an integer between 54 and 79");
    if (bits == 0) {
        if (r55_env_double("R55_METRIC_EMU_MIN_TFLOPS", 0.0) > 0.0) {
            invalid("R55_METRIC_EMU_MIN_TFLOPS needs R55_METRIC_EMU_BITS");
        }
        return;
    }
    using SetInt = cublasStatus_t (*)(cublasHandle_t, int);   // the enum arguments are ints
    const auto strategy = reinterpret_cast<SetInt>(dlsym(RTLD_DEFAULT, "cublasSetEmulationStrategy"));
    const auto control = reinterpret_cast<SetInt>(
        dlsym(RTLD_DEFAULT, "cublasSetFixedPointEmulationMantissaControl"));
    const auto max_bits = reinterpret_cast<SetInt>(
        dlsym(RTLD_DEFAULT, "cublasSetFixedPointEmulationMaxMantissaBitCount"));
    if (!strategy || !control || !max_bits) {
        invalid("R55_METRIC_EMU_BITS needs cuBLAS 13.1 or newer (fixed-point emulation controls not found)");
    }
    cudaStream_t stream = context->compute_stream;
    cublas_check(cublasCreate(&m->emu), "cublasCreate(r55 metric emulation)");
    cublas_check(cublasSetStream(m->emu, stream), "cublasSetStream(r55 metric emulation)");
    cublas_check(cublasSetAtomicsMode(m->emu, CUBLAS_ATOMICS_NOT_ALLOWED), "cublasSetAtomicsMode(r55 metric emulation)");
    // 8 = CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 2 = CUBLAS_EMULATION_STRATEGY_EAGER, 1 = ..._MANTISSA_CONTROL_FIXED
    cublas_check(cublasSetMathMode(m->emu, static_cast<cublasMath_t>(8)), "cublasSetMathMode(r55 metric emulation)");
    cublas_check(strategy(m->emu, 2), "cublasSetEmulationStrategy(r55 metric emulation)");
    cublas_check(control(m->emu, 1), "cublasSetFixedPointEmulationMantissaControl(r55 metric emulation)");
    cublas_check(max_bits(m->emu, bits), "cublasSetFixedPointEmulationMaxMantissaBitCount(r55 metric emulation)");
    m->emu_bits = bits;
    m->emu_timed = std::getenv("R55_METRIC_STATS") != nullptr;

    m->emu_floor_tflops = r55_env_double("R55_METRIC_EMU_MIN_TFLOPS", 0.0);
    m->emu_guard_flops = r55_env_double("R55_METRIC_EMU_GUARD_FLOPS", 4e12);
    m->emu_max_used = max_used;
    if (m->emu_floor_tflops > 0.0) m->emu_timed = true;
    // Workspace: cuBLAS needs about (slices x operand elements) bytes per call (P0 report 11-11); without one it
    // allocates from the default pool on every call and takes the native path when that fails.
    int64_t max_w = 0;
    for (size_t p = 0; p + 1 < m->col0.size(); ++p) max_w = std::max(max_w, m->width(p));
    const double slices = std::ceil(bits / 6.0);
    const double automatic = 1.25 * slices * (static_cast<double>(m->n) * max_w +
                                              static_cast<double>(max_w) * std::max<int64_t>(max_used, 1));
    const char* ws_text = std::getenv("R55_METRIC_EMU_WS_GB");
    const double ws_bytes = (ws_text && *ws_text) ? r55_env_double("R55_METRIC_EMU_WS_GB", 0.0) * 1073741824.0
                                                  : automatic;
    if (ws_bytes >= 1048576.0) {
        m->emu_workspace_bytes = (static_cast<size_t>(ws_bytes) + 4095) & ~static_cast<size_t>(4095);
        cuda_check(cudaMallocFromPoolAsync(&m->emu_workspace, m->emu_workspace_bytes, context->memory_pool, stream),
                   "cudaMallocFromPoolAsync(r55 metric emulation workspace)");
        cublas_check(cublasSetWorkspace(m->emu, m->emu_workspace, m->emu_workspace_bytes),
                     "cublasSetWorkspace(r55 metric emulation)");
    }
    if (std::getenv("R55_METRIC_STATS")) {
        std::fprintf(stderr, "R55_METRIC emulation bits=%d workspace_GB=%.2f (automatic %.2f) max_w=%lld max_used=%lld\n",
                     bits, m->emu_workspace_bytes / 1e9, automatic / 1e9, static_cast<long long>(max_w),
                     static_cast<long long>(max_used));
    }
}

// Whether the out-of-core metric is used: R55_METRIC_OOC=1 forces it (tests on small molecules), 0 forbids it;
// unset = automatic when the in-core metric phase would not fit in `budget_bytes` of free device memory.
static bool r55_metric_ooc_wanted(int64_t naux, int64_t naux_cart, uint64_t free_bytes) {
    const char* text = std::getenv("R55_METRIC_OOC");
    if (text && *text) {
        if (std::string(text) == "1") return true;
        if (std::string(text) == "0") return false;
        invalid_state("R55_METRIC_OOC must be 0 or 1");
    }
    const double in_core = 8.0 * (static_cast<double>(naux_cart) * naux_cart +
                                  2.0 * static_cast<double>(naux) * naux_cart +
                                  static_cast<double>(naux) * naux);
    return in_core > 0.6 * static_cast<double>(free_bytes);
}

// Builds the metric tiles and factorises them.  `shells` in transform order; `type_lp[t]` = angular momentum of
// auxiliary type t.  Device inputs: atm/bas/env of the combined basis (as the in-core metric phase uploads them).
static void r55_metric_ooc_build(
        int8dfk_context* context, R55MetricOOC* m, int64_t naux, int64_t naux_cart,
        const std::vector<R55AuxShell>& shells, int types, const std::vector<int>& type_lp,
        const std::vector<int>& host_ao_loc, int /*aux_cart_base*/,
        const std::vector<uint64_t>& t_index, const std::vector<double>& t_value,
        const int* atm_d, const int* bas_d, const double* env_d) {
    const auto begin = std::chrono::steady_clock::now();
    cudaStream_t stream = context->compute_stream;
    m->n = naux;
    // ---- per-shell dense c2s blocks (nsph x ncart, row-major) from the sparse transform ----
    std::vector<int64_t> shell_of_cart(static_cast<size_t>(naux_cart), -1);
    for (size_t s = 0; s < shells.size(); ++s) {
        const auto& sh = shells[s];
        if (sh.cart0 + sh.ncart > naux_cart || sh.sph0 + sh.nsph > naux) invalid_state("r55 metric: shell out of range");
        if (s && (sh.cart0 != shells[s - 1].cart0 + shells[s - 1].ncart || sh.sph0 != shells[s - 1].sph0 + shells[s - 1].nsph)) {
            invalid_state("r55 metric: auxiliary shells are not contiguous in the transform order");
        }
        for (int64_t c = 0; c < sh.ncart; ++c) shell_of_cart[static_cast<size_t>(sh.cart0 + c)] = static_cast<int64_t>(s);
    }
    if (shells.empty() || shells.back().cart0 + shells.back().ncart != naux_cart ||
            shells.back().sph0 + shells.back().nsph != naux) {
        invalid_state("r55 metric: auxiliary shells do not cover the metric");
    }
    std::vector<std::vector<double>> block(shells.size());
    for (size_t s = 0; s < shells.size(); ++s) {
        block[s].assign(static_cast<size_t>(shells[s].nsph * shells[s].ncart), 0.0);
    }
    for (size_t e = 0; e < t_index.size(); ++e) {
        const int64_t cart = static_cast<int64_t>(t_index[e] / static_cast<uint64_t>(naux));
        const int64_t sph = static_cast<int64_t>(t_index[e] % static_cast<uint64_t>(naux));
        const int64_t s = shell_of_cart[static_cast<size_t>(cart)];
        if (s < 0) invalid_state("r55 metric: transform entry outside the auxiliary shells");
        const auto& sh = shells[static_cast<size_t>(s)];
        if (sph < sh.sph0 || sph >= sh.sph0 + sh.nsph) invalid_state("r55 metric: transform is not block diagonal");
        block[static_cast<size_t>(s)][static_cast<size_t>((sph - sh.sph0) * sh.ncart + (cart - sh.cart0))] = t_value[e];
    }
    // ---- panels: shell ranges of about R55_METRIC_PANEL spherical columns ----
    const int64_t target = static_cast<int64_t>(r55_env_double("R55_METRIC_PANEL", 4096));
    std::vector<size_t> shell0{0};
    m->col0 = {0};
    for (size_t s = 0; s < shells.size(); ++s) {
        if (shells[s].sph0 + shells[s].nsph - m->col0.back() >= target || s + 1 == shells.size()) {
            m->col0.push_back(shells[s].sph0 + shells[s].nsph);
            shell0.push_back(s + 1);
        }
    }
    const size_t P = m->col0.size() - 1;
    m->panel.resize(P);
    for (size_t p = 0; p < P; ++p) {
        m->panel[p].assign(static_cast<size_t>(m->ld(p) * m->width(p)), 0.0);
    }
    // ---- device scratch for one tile ----
    int64_t max_cart = 0, max_sph = 0;
    for (size_t p = 0; p < P; ++p) {
        const auto& a = shells[shell0[p]];
        const auto& z = shells[shell0[p + 1] - 1];
        max_cart = std::max(max_cart, z.cart0 + z.ncart - a.cart0);
        max_sph = std::max(max_sph, z.sph0 + z.nsph - a.sph0);
    }
    double *cart_d = nullptr, *ta_d = nullptr, *tb_d = nullptr, *q_d = nullptr, *r_d = nullptr, *rt_d = nullptr;
    int *ao_loc_d = nullptr, *bra_d = nullptr, *ket_d = nullptr;
    auto alloc = [&](auto** ptr, size_t bytes, const char* what) {
        cuda_check(cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, stream), what);
    };
    alloc(&cart_d, sizeof(double) * max_cart * max_cart, "cudaMallocAsync(r55 metric cart tile)");
    alloc(&ta_d, sizeof(double) * max_sph * max_cart, "cudaMallocAsync(r55 metric T_A)");
    alloc(&tb_d, sizeof(double) * max_sph * max_cart, "cudaMallocAsync(r55 metric T_B)");
    alloc(&q_d, sizeof(double) * max_sph * max_cart, "cudaMallocAsync(r55 metric Q)");
    alloc(&r_d, sizeof(double) * max_sph * max_sph, "cudaMallocAsync(r55 metric R)");
    alloc(&rt_d, sizeof(double) * max_sph * max_sph, "cudaMallocAsync(r55 metric R^T)");
    alloc(&ao_loc_d, sizeof(int) * host_ao_loc.size(), "cudaMallocAsync(r55 tile ao_loc)");
    alloc(&bra_d, sizeof(int) * shells.size(), "cudaMallocAsync(r55 tile bra shells)");
    alloc(&ket_d, sizeof(int) * shells.size(), "cudaMallocAsync(r55 tile ket shells)");
    std::vector<int> tile_ao_loc(host_ao_loc);
    std::vector<double> ta, tb;
    auto dense_t = [&](size_t s0, size_t s1, std::vector<double>* t, int64_t* rows, int64_t* cols) {
        const int64_t c0 = shells[s0].cart0, p0 = shells[s0].sph0;
        *cols = shells[s1 - 1].cart0 + shells[s1 - 1].ncart - c0;
        *rows = shells[s1 - 1].sph0 + shells[s1 - 1].nsph - p0;
        t->assign(static_cast<size_t>(*rows * *cols), 0.0);
        for (size_t s = s0; s < s1; ++s) {
            const auto& sh = shells[s];
            for (int64_t i = 0; i < sh.nsph; ++i) {
                for (int64_t c = 0; c < sh.ncart; ++c) {
                    (*t)[static_cast<size_t>((sh.sph0 - p0 + i) * *cols + (sh.cart0 - c0 + c))] =
                        block[s][static_cast<size_t>(i * sh.ncart + c)];
                }
            }
        }
    };
    const double one = 1.0, zero = 0.0;
    for (size_t pb = 0; pb < P; ++pb) {          // column panel (B shells)
        int64_t b_s = 0, b_c = 0;
        dense_t(shell0[pb], shell0[pb + 1], &tb, &b_s, &b_c);
        cuda_check(cudaMemcpyAsync(tb_d, tb.data(), tb.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(r55 T_B)");
        for (size_t pa = pb; pa < P; ++pa) {     // row block (A shells), A >= B
            int64_t a_s = 0, a_c = 0;
            dense_t(shell0[pa], shell0[pa + 1], &ta, &a_s, &a_c);
            cuda_check(cudaMemcpyAsync(ta_d, ta.data(), ta.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
                       "cudaMemcpyAsync(r55 T_A)");
            // tile-local ao_loc: A shells -> local rows, B shells -> local columns (disjoint unless pa == pb, where
            // both mappings coincide)
            const int64_t ac0 = shells[shell0[pa]].cart0, bc0 = shells[shell0[pb]].cart0;
            for (size_t s = shell0[pa]; s < shell0[pa + 1]; ++s)
                tile_ao_loc[static_cast<size_t>(shells[s].shell)] = static_cast<int>(shells[s].cart0 - ac0);
            for (size_t s = shell0[pb]; s < shell0[pb + 1]; ++s)
                tile_ao_loc[static_cast<size_t>(shells[s].shell)] = static_cast<int>(shells[s].cart0 - bc0);
            cuda_check(cudaMemcpyAsync(ao_loc_d, tile_ao_loc.data(), tile_ao_loc.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync(r55 tile ao_loc)");
            cuda_check(cudaMemsetAsync(cart_d, 0, sizeof(double) * a_c * b_c, stream), "cudaMemsetAsync(r55 cart tile)");
            // one launch per (bra type, ket type), shells of the tile only (same kernels as the in-core phase)
            for (int k = 0; k < types; ++k) {
                std::vector<int> bra;
                for (size_t s = shell0[pa]; s < shell0[pa + 1]; ++s) if (shells[s].type == k) bra.push_back(shells[s].shell);
                if (bra.empty()) continue;
                for (int l = 0; l < types; ++l) {
                    std::vector<int> ket;
                    for (size_t s = shell0[pb]; s < shell0[pb + 1]; ++s) if (shells[s].type == l) ket.push_back(shells[s].shell);
                    if (ket.empty()) continue;
                    cuda_check(cudaMemcpyAsync(bra_d, bra.data(), bra.size() * sizeof(int), cudaMemcpyHostToDevice, stream),
                               "cudaMemcpyAsync(r55 bra shells)");
                    cuda_check(cudaMemcpyAsync(ket_d, ket.data(), ket.size() * sizeof(int), cudaMemcpyHostToDevice, stream),
                               "cudaMemcpyAsync(r55 ket shells)");
                    const int status = int8dfk_sm100_metric_2c_exact(
                        reinterpret_cast<uint64_t>(stream), type_lp[static_cast<size_t>(k)], type_lp[static_cast<size_t>(l)],
                        bra_d, static_cast<int>(bra.size()), ket_d, static_cast<int>(ket.size()),
                        atm_d, bas_d, env_d, ao_loc_d, 0, static_cast<int>(b_c), cart_d, 0, 0);
                    if (status != 0) invalid_state("r55 metric: AOT metric kernel failed");
                    // the host vectors die at the end of this scope: finish the uploads first
                    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 metric launch)");
                }
            }
            for (size_t s = shell0[pa]; s < shell0[pa + 1]; ++s)
                tile_ao_loc[static_cast<size_t>(shells[s].shell)] = host_ao_loc[static_cast<size_t>(shells[s].shell)];
            for (size_t s = shell0[pb]; s < shell0[pb + 1]; ++s)
                tile_ao_loc[static_cast<size_t>(shells[s].shell)] = host_ao_loc[static_cast<size_t>(shells[s].shell)];
            // R (a_s x b_s, row-major) = T_A Mcart T_B^T.  Column-major views: M' = Mcart^T (b_c x a_c),
            // TBc = T_B^T (b_c x b_s), TAc = T_A^T (a_c x a_s).  Q = TBc^T M' (b_s x a_c); R' = Q TAc (b_s x a_s) = R^T.
            cublas_check(cublasSetStream(context->cublas, stream), "cublasSetStream(r55 metric)");
            cublas_check(cublasDgemm(context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     static_cast<int>(b_s), static_cast<int>(a_c), static_cast<int>(b_c),
                                     &one, tb_d, static_cast<int>(b_c), cart_d, static_cast<int>(b_c),
                                     &zero, q_d, static_cast<int>(b_s)), "cublasDgemm(r55 metric right transform)");
            cublas_check(cublasDgemm(context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                     static_cast<int>(b_s), static_cast<int>(a_s), static_cast<int>(a_c),
                                     &one, q_d, static_cast<int>(b_s), ta_d, static_cast<int>(a_c),
                                     &zero, r_d, static_cast<int>(b_s)), "cublasDgemm(r55 metric left transform)");
            // R' (b_s x a_s col-major) -> R'' = R'^T (a_s x b_s col-major): element (row r of A, column c of B)
            cublas_check(cublasDgeam(context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     static_cast<int>(a_s), static_cast<int>(b_s),
                                     &one, r_d, static_cast<int>(b_s), &zero, rt_d, static_cast<int>(a_s),
                                     rt_d, static_cast<int>(a_s)), "cublasDgeam(r55 metric tile transpose)");
            // into panel pb: rows [col0[pa], ...) relative to the panel's first row col0[pb]
            const int64_t ldp = m->ld(pb);
            double* dst = m->panel[pb].data() + (m->col0[pa] - m->col0[pb]);
            cuda_check(cudaMemcpy2DAsync(dst, sizeof(double) * ldp, rt_d, sizeof(double) * a_s,
                                         sizeof(double) * a_s, static_cast<size_t>(b_s),
                                         cudaMemcpyDeviceToHost, stream), "cudaMemcpy2DAsync(r55 metric tile)");
            cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 metric tile)");
        }
    }
    for (void* ptr : {static_cast<void*>(cart_d), static_cast<void*>(ta_d), static_cast<void*>(tb_d),
                      static_cast<void*>(q_d), static_cast<void*>(r_d), static_cast<void*>(rt_d),
                      static_cast<void*>(ao_loc_d), static_cast<void*>(bra_d), static_cast<void*>(ket_d)}) {
        cuda_check(cudaFreeAsync(ptr, stream), "cudaFreeAsync(r55 metric scratch)");
    }
    const auto factor_begin = std::chrono::steady_clock::now();
    m->build_ms = std::chrono::duration<double, std::milli>(factor_begin - begin).count();
    // ---- left-looking panel Cholesky (lower): A = L L^T ----
    int64_t max_w = 0;
    for (size_t p = 0; p < P; ++p) max_w = std::max(max_w, m->width(p));
    double *pd = nullptr, *dd = nullptr, *workspace = nullptr;
    int* info_d = nullptr;
    alloc(&pd, sizeof(double) * naux * max_w, "cudaMallocAsync(r55 potrf panel)");
    alloc(&dd, sizeof(double) * naux * max_w, "cudaMallocAsync(r55 potrf update panel)");
    int lwork = 0;
    cusolver_check(cusolverDnSetStream(context->cusolver, stream), "cusolverDnSetStream(r55)");
    cusolver_check(cusolverDnDpotrf_bufferSize(context->cusolver, CUBLAS_FILL_MODE_LOWER, static_cast<int>(max_w),
                                               pd, static_cast<int>(naux), &lwork), "cusolverDnDpotrf_bufferSize(r55)");
    alloc(&workspace, sizeof(double) * std::max(lwork, 1), "cudaMallocAsync(r55 potrf workspace)");
    alloc(&info_d, sizeof(int), "cudaMallocAsync(r55 potrf info)");
    const double minus = -1.0;
    for (size_t p = 0; p < P; ++p) {
        const int64_t mrows = m->ld(p), w = m->width(p);
        cuda_check(cudaMemcpyAsync(pd, m->panel[p].data(), sizeof(double) * mrows * w, cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(r55 potrf panel)");
        for (size_t q = 0; q < p; ++q) {
            const int64_t wq = m->width(q);
            // rows [col0[p], naux) of panel q
            cuda_check(cudaMemcpy2DAsync(dd, sizeof(double) * mrows,
                                         m->panel[q].data() + (m->col0[p] - m->col0[q]), sizeof(double) * m->ld(q),
                                         sizeof(double) * mrows, static_cast<size_t>(wq), cudaMemcpyHostToDevice, stream),
                       "cudaMemcpy2DAsync(r55 potrf update panel)");
            cublas_check(cublasDgemm(context->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                     static_cast<int>(mrows), static_cast<int>(w), static_cast<int>(wq),
                                     &minus, dd, static_cast<int>(mrows), dd, static_cast<int>(mrows),
                                     &one, pd, static_cast<int>(mrows)), "cublasDgemm(r55 potrf update)");
        }
        cusolver_check(cusolverDnDpotrf(context->cusolver, CUBLAS_FILL_MODE_LOWER, static_cast<int>(w), pd,
                                        static_cast<int>(mrows), workspace, lwork, info_d), "cusolverDnDpotrf(r55 panel)");
        int info = 0;
        cuda_check(cudaMemcpyAsync(&info, info_d, sizeof(int), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(r55 info)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 potrf)");
        if (info != 0) {
            std::ostringstream out;
            out << "r55 metric: panel " << p << " POTRF info=" << info << " (metric not positive definite)";
            invalid(out.str());
        }
        if (mrows > w) {
            cublas_check(cublasDtrsm(context->cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                                     CUBLAS_DIAG_NON_UNIT, static_cast<int>(mrows - w), static_cast<int>(w), &one,
                                     pd, static_cast<int>(mrows), pd + w, static_cast<int>(mrows)),
                         "cublasDtrsm(r55 potrf panel)");
        }
        cuda_check(cudaMemcpyAsync(m->panel[p].data(), pd, sizeof(double) * mrows * w, cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync(r55 L panel)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 L panel)");
    }
    for (void* ptr : {static_cast<void*>(dd), static_cast<void*>(workspace), static_cast<void*>(info_d)}) {
        cuda_check(cudaFreeAsync(ptr, stream), "cudaFreeAsync(r55 potrf scratch)");
    }
    // ---- device cache for the per-flush solves ----
    m->device.assign(P, nullptr);
    m->work = pd;   // reused as the streaming panel buffer
    m->work_elements = naux * max_w;
    double budget = r55_env_double("R55_METRIC_DEVICE_GB", 16.0) * 1073741824.0;
    for (size_t p = 0; p < P; ++p) {
        const double bytes = sizeof(double) * static_cast<double>(m->ld(p) * m->width(p));
        if (bytes > budget) break;
        cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&m->device[p]), static_cast<size_t>(bytes), stream),
                   "cudaMallocAsync(r55 L cache)");
        cuda_check(cudaMemcpyAsync(m->device[p], m->panel[p].data(), static_cast<size_t>(bytes), cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(r55 L cache)");
        budget -= bytes;
    }
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 L cache)");

    {
        const char* pin_text = std::getenv("R55_METRIC_PIN");
        const std::string pin = (pin_text && *pin_text) ? pin_text : "0";
        if (pin != "0" && pin != "1") invalid("R55_METRIC_PIN must be 0 or 1");
        if (pin == "1") {
            for (size_t p = 0; p < P; ++p) {
                if (m->device[p] || m->panel[p].empty()) continue;
                const size_t bytes = sizeof(double) * m->panel[p].size();
                if (cudaHostRegister(m->panel[p].data(), bytes, cudaHostRegisterDefault) != cudaSuccess) {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "R55_METRIC pin: cudaHostRegister failed at panel %zu; the remaining "
                                 "panels stay pageable\n", p);
                    break;
                }
                m->pinned.push_back(m->panel[p].data());
                m->pinned_bytes += static_cast<double>(bytes);
            }
            if (std::getenv("R55_METRIC_STATS")) {
                std::fprintf(stderr, "R55_METRIC pin panels=%zu GB=%.2f\n", m->pinned.size(), m->pinned_bytes / 1e9);
            }
        }
    }
    m->potrf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - factor_begin).count();
    if (std::getenv("R55_METRIC_STATS")) {
        size_t cached = 0;
        for (double* ptr : m->device) cached += ptr != nullptr;
        std::fprintf(stderr, "R55_METRIC build naux=%lld naux_cart=%lld panels=%zu cached=%zu build_ms=%.0f potrf_ms=%.0f "
                     "host_GB=%.2f\n", static_cast<long long>(naux), static_cast<long long>(naux_cart), P, cached,
                     m->build_ms, m->potrf_ms,
                     [&] { double b = 0; for (auto& v : m->panel) b += 8.0 * v.size(); return b / 1e9; }());
    }
}


static int r55_metric_margin(R55MetricOOC* m) {
    struct {
        unsigned int version;
        int marginTemperature;
    } info{};
    info.version = static_cast<unsigned int>(sizeof(info)) | (1U << 24);   // nvmlMarginTemperature_v1
    const int status = m->nvml_margin(m->nvml_device, &info);
    if (status != 0) {
        invalid_state("nvmlDeviceGetMarginTemperature failed with status " + std::to_string(status));
    }
    return info.marginTemperature;
}

// Called before every panel of an emulated solve.  Returns the seconds spent waiting.
static double r55_metric_pace(int8dfk_context* context, R55MetricOOC* m) {
    cuda_check(cudaStreamSynchronize(context->compute_stream), "cudaStreamSynchronize(r55 thermal pacing)");
    int margin = r55_metric_margin(m);
    m->pace_margin_min = std::min(m->pace_margin_min, margin);
    if (margin >= m->pace_low) return 0.0;
    const auto begin = std::chrono::steady_clock::now();
    ++m->pace_waits;
    double waited = 0.0;
    while (margin < m->pace_high) {
        if (waited > 180.0) {
            invalid_state("R55_METRIC_EMU_MARGIN_C: the thermal margin stayed at " + std::to_string(margin) +
                          " C for 180 s with the GPU idle");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        margin = r55_metric_margin(m);
        m->pace_margin_min = std::min(m->pace_margin_min, margin);
        waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
    m->pace_wait_s += waited;
    return waited;
}

static void r55_metric_pace_init(int8dfk_context* context, R55MetricOOC* m) {
    (void)context;
    const char* text = std::getenv("R55_METRIC_EMU_MARGIN_C");
    if (!text || !*text) return;
    char* end = nullptr;
    const long low = std::strtol(text, &end, 10);
    if (*end != '\0' || low < -1 || low > 40) invalid("R55_METRIC_EMU_MARGIN_C must be an integer between -1 and 40");
    const double band = r55_env_double("R55_METRIC_EMU_MARGIN_BAND_C", 3.0);
    if (band < 1.0 || band > 20.0 || band != std::floor(band)) {
        invalid("R55_METRIC_EMU_MARGIN_BAND_C must be an integer between 1 and 20");
    }
    if (!m->emu) invalid("R55_METRIC_EMU_MARGIN_C needs R55_METRIC_EMU_BITS");
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) invalid("R55_METRIC_EMU_MARGIN_C: libnvidia-ml.so.1 could not be loaded");
    using Plain = int (*)();
    using ByBus = int (*)(const char*, void**);
    using Margin = int (*)(void*, void*);
    const auto init = reinterpret_cast<Plain>(dlsym(lib, "nvmlInit_v2"));
    const auto by_bus = reinterpret_cast<ByBus>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    const auto margin = reinterpret_cast<Margin>(dlsym(lib, "nvmlDeviceGetMarginTemperature"));
    const auto shutdown = reinterpret_cast<Plain>(dlsym(lib, "nvmlShutdown"));
    if (!init || !by_bus || !margin || !shutdown) {
        dlclose(lib);
        invalid("R55_METRIC_EMU_MARGIN_C: this libnvidia-ml has no nvmlDeviceGetMarginTemperature");
    }
    int status = init();
    if (status != 0) {
        dlclose(lib);
        invalid("R55_METRIC_EMU_MARGIN_C: nvmlInit_v2 failed with status " + std::to_string(status));
    }
    int device = 0;
    cudaDeviceProp prop{};
    cuda_check(cudaGetDevice(&device), "cudaGetDevice(r55 thermal pacing)");
    cuda_check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties(r55 thermal pacing)");
    char bus[40];
    std::snprintf(bus, sizeof(bus), "%08x:%02x:%02x.0", static_cast<unsigned>(prop.pciDomainID),
                  static_cast<unsigned>(prop.pciBusID), static_cast<unsigned>(prop.pciDeviceID));
    void* handle = nullptr;
    status = by_bus(bus, &handle);
    if (status != 0 || !handle) {
        (void)shutdown();
        dlclose(lib);
        invalid(std::string("R55_METRIC_EMU_MARGIN_C: no NVML device at ") + bus + " (status " + std::to_string(status) + ")");
    }
    m->nvml_lib = lib;
    m->nvml_device = handle;
    m->nvml_margin = margin;
    m->nvml_shutdown = shutdown;
    m->pace_low = static_cast<int>(low);
    m->pace_high = static_cast<int>(low) + static_cast<int>(band);
    const int now = r55_metric_margin(m);   // also proves that the query works on this card
    m->pace_margin_min = now;
    m->pace = true;
    if (std::getenv("R55_METRIC_STATS")) {
        std::fprintf(stderr, "R55_METRIC pacing: wait below %d C, resume at %d C, margin now %d C, device %s\n",
                     m->pace_low, m->pace_high, now, bus);
    }
}

// F <- L^-1 F, F column-major (naux x used), ld = naux.  Column panel p: X_p = L_pp^-1 F_p; F_below -= L_below,p X_p.
static void r55_metric_ooc_solve(int8dfk_context* context, R55MetricOOC* m, double* f, int64_t used) {
    const auto begin = std::chrono::steady_clock::now();
    cudaStream_t stream = context->compute_stream;
    cublas_check(cublasSetStream(context->cublas, stream), "cublasSetStream(r55 solve)");

    cublasHandle_t blas = m->emu ? m->emu : context->cublas;
    const double one = 1.0, minus = -1.0;
    const int64_t n = m->n;
    double r55_waited = 0.0;
    for (size_t p = 0; p + 1 < m->col0.size(); ++p) {
        if (m->pace) r55_waited += r55_metric_pace(context, m);
        const int64_t mrows = m->ld(p), w = m->width(p), p0 = m->col0[p];
        const double* l = m->device[p];
        if (!l) {
            cuda_check(cudaMemcpyAsync(m->work, m->panel[p].data(), sizeof(double) * mrows * w, cudaMemcpyHostToDevice, stream),
                       "cudaMemcpyAsync(r55 solve panel)");
            m->uploads_bytes += static_cast<int64_t>(sizeof(double)) * mrows * w;
            l = m->work;
        }
        cublas_check(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, static_cast<int>(w), static_cast<int>(used), &one,
                                 l, static_cast<int>(mrows), f + p0, static_cast<int>(n)), "cublasDtrsm(r55 solve panel)");
        if (mrows > w) {
            cublas_check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                     static_cast<int>(mrows - w), static_cast<int>(used), static_cast<int>(w),
                                     &minus, l + w, static_cast<int>(mrows), f + p0, static_cast<int>(n),
                                     &one, f + p0 + w, static_cast<int>(n)), "cublasDgemm(r55 solve update)");
        }
        if (!m->device[p]) {
            // the streaming buffer is reused by the next panel: keep the order on the stream
            cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 solve panel)");
        }
    }
    ++m->solves;
    if (m->emu && m->emu_timed) {

        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(r55 emulated solve)");
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() -
            r55_waited;
        const double flops = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(used);
        m->emu_flops += flops;
        m->emu_seconds += seconds;
        const double rate = seconds > 0 ? flops / seconds / 1e12 : 0.0;
        if (m->emu_min_tflops == 0 || rate < m->emu_min_tflops) m->emu_min_tflops = rate;

        // path runs at about 1.5 TFLOPS).  The first large solve (cuBLAS warm-up) is not counted.
        if (flops >= m->emu_guard_flops && 2 * used >= m->emu_max_used && m->emu_guard_seen++ > 0) {
            const int slot = static_cast<int>(m->emu_guard_solves % 4);
            m->emu_window_flops[slot] = flops;
            m->emu_window_seconds[slot] = seconds;
            ++m->emu_guard_solves;
            double window_flops = 0, window_seconds = 0;
            for (int i = 0; i < 4; ++i) {
                window_flops += m->emu_window_flops[i];
                window_seconds += m->emu_window_seconds[i];
            }
            const double window = window_seconds > 0 ? window_flops / window_seconds / 1e12 : 0.0;
            const int64_t count = m->emu_guard_solves;
            if (std::getenv("R55_METRIC_STATS") && ((count & (count - 1)) == 0 || count % 256 == 0)) {
                std::fprintf(stderr, "R55_METRIC emulated solve %lld (large %lld) used=%lld seconds=%.3f tflops=%.2f "
                             "last4_tflops=%.2f\n", static_cast<long long>(m->solves),
                             static_cast<long long>(count), static_cast<long long>(used), seconds, rate, window);
            }
            if (m->emu_floor_tflops > 0.0 && count >= 4 && window < m->emu_floor_tflops) {
                invalid_state("R55_METRIC_EMU_MIN_TFLOPS: the last four large emulated solves ran at " +
                              std::to_string(window) + " TFLOPS, below the floor " +
                              std::to_string(m->emu_floor_tflops) +
                              " (native FP64 path inside cuBLAS: workspace or device memory?)");
            }
        }
    }
    m->solve_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}

static void r55_metric_ooc_release(int8dfk_context* context, R55MetricOOC* m) {
    for (double*& ptr : m->device) {
        if (ptr) (void)cudaFreeAsync(ptr, context->compute_stream);
        ptr = nullptr;
    }
    if (m->work) (void)cudaFreeAsync(m->work, context->compute_stream);
    m->work = nullptr;
    if (m->emu) {
        context->r55_metric_emu_bits = m->emu_bits;
        context->r55_metric_emu_min_tflops = m->emu_min_tflops;
        context->r55_metric_emu_mean_tflops = m->emu_seconds > 0 ? m->emu_flops / m->emu_seconds / 1e12 : 0.0;
        context->r55_metric_emu_floor_tflops = m->emu_floor_tflops;
        context->r55_metric_emu_margin_low = m->pace ? m->pace_low : -99;
        context->r55_metric_emu_margin_min = m->pace ? m->pace_margin_min : 0;
        context->r55_metric_emu_pace_waits = static_cast<long long>(m->pace_waits);
        context->r55_metric_emu_pace_wait_s = m->pace_wait_s;
        if (m->pace && std::getenv("R55_METRIC_STATS")) {
            std::fprintf(stderr, "R55_METRIC pacing: margin_min=%d waits=%lld wait_s=%.1f\n", m->pace_margin_min,
                         static_cast<long long>(m->pace_waits), m->pace_wait_s);
        }
        if (m->nvml_lib) {
            if (m->nvml_shutdown) (void)m->nvml_shutdown();
            dlclose(m->nvml_lib);
            m->nvml_lib = nullptr;
            m->nvml_device = nullptr;
            m->pace = false;
        }
        context->r55_metric_emu_guard_solves = static_cast<long long>(m->emu_guard_solves);
        (void)cudaStreamSynchronize(context->compute_stream);
        (void)cublasDestroy(m->emu);
        m->emu = nullptr;
        if (m->emu_workspace) (void)cudaFreeAsync(m->emu_workspace, context->compute_stream);
        m->emu_workspace = nullptr;
        if (std::getenv("R55_METRIC_STATS")) {
            std::fprintf(stderr, "R55_METRIC emulation bits=%d tflops_min=%.2f tflops_mean=%.2f\n", m->emu_bits,
                         context->r55_metric_emu_min_tflops, context->r55_metric_emu_mean_tflops);
        }
    }
    if (std::getenv("R55_METRIC_STATS")) {
        std::fprintf(stderr, "R55_METRIC solves=%lld solve_ms=%.0f uploads_GB=%.2f\n", static_cast<long long>(m->solves),
                     m->solve_ms, m->uploads_bytes / 1e9);
    }
    for (void* ptr : m->pinned) (void)cudaHostUnregister(ptr);
    m->pinned.clear();
    m->panel.clear();
    m->panel.shrink_to_fit();
}
