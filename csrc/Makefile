# Copyright 2026 INT8-DFK Authors
# SPDX-License-Identifier: Apache-2.0
#
# Native SM120 (RTX PRO 6000 Blackwell) build for INT8-DFK (K5).
#
# Targets:
#   make              Build both SM120 K5 (fusion) and K5 (non-fusion) shared libraries
#                     into build/fusion/ and build/nonfusion/.
#   make fusion       Build build/fusion/{libint8dfk_sm120_kernel.so,libint8dfk_core.so}
#   make nonfusion    Build build/nonfusion/{libint8dfk_sm120_kernel.so,libint8dfk_core.so}
#   make sm100        Build optional SM100 (B200) multi-digit accuracy library
#                     (build/sm100/{libint8dfk_sm100.so,libint8dfk_core.so}; Figure 2).
#   make cublas_ref   Build optional cuBLAS FP64 emulated reference backend
#                     (build/cublas_ref/libcbemu_dfk.so; requires CUDA 13.1+ cuBLAS headers).
#   make host-test    Compile and run pure-C++17 host contract unit tests (no GPU needed).
#   make clean        Remove build artifacts under $(BUILD_DIR).
#
# Required environment variables (with defaults):
#   CUDA_HOME         CUDA 13.0+ toolkit root (default: /usr/local/cuda)
#   CUTLASS_ROOT      NVIDIA CUTLASS 4.x checkout (default: ../third_party/cutlass)
#   GINT_LIB          Optional path to rebuilt GPU4PySCF libgint.so (copied alongside
#                     the built libraries if present; see ../third_party/gpu4pyscf_sm120/BUILD.md)
#   SM100_POW2_SCALES Power-of-two digit scales for sm100 build (default: 1, matching Figure 2)

CUDA_HOME    ?= /usr/local/cuda
NVCC         ?= $(CUDA_HOME)/bin/nvcc
CUOBJDUMP    ?= $(CUDA_HOME)/bin/cuobjdump
CXX          ?= g++
PYTHON       ?= python3
CUTLASS_ROOT ?= ../third_party/cutlass
BUILD_DIR    ?= build
GINT_LIB     ?=

CUDA_INC     := -I$(CUDA_HOME)/include -I$(CUDA_HOME)/targets/x86_64-linux/include
CUDA_LIBDIR  := $(shell if [ -d "$(CUDA_HOME)/lib64" ]; then echo "$(CUDA_HOME)/lib64"; else echo "$(CUDA_HOME)/lib"; fi)
CUDA_LIBS    := -L$(CUDA_LIBDIR) -lcudart -lcublas -lcusolver
RPATH        := -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(CUDA_LIBDIR)

COMMON_INC   := -Iinclude -Icore $(CUDA_INC)
CUTLASS_INC  := -I$(CUTLASS_ROOT)/include

CXXFLAGS     := -std=c++17 -O3 -fPIC -fvisibility=hidden -Wall -Wextra -Wpedantic \
                -DINT8DFK_TARGET_ARCH=120

NVCC_BASE    := -std=c++17 -O3 --cudart shared --expt-relaxed-constexpr \
                -DNDEBUG -DCCCL_DISABLE_NVTX -Xcompiler=-fPIC -DINT8DFK_TARGET_ARCH=120

NVCC_SM120   := $(NVCC_BASE) --generate-code=arch=compute_120,code=sm_120
NVCC_SM120A  := $(NVCC_BASE) --generate-code=arch=compute_120a,code=sm_120a

# Exact SM120 K5 optimization defines (matching the manuscript builds)
SM100_P2_FLAGS := $(NVCC_SM120) -DINT8DFK_SM120_G1_OPT_VARIANT=40 \
                  -DINT8DFK_SM120_G2_OPT_VARIANT=41 -DINT8DFK_SM120_ARCH_NAME=\"sm_120\" \
                  -DINT8DFK_SM120_G2_DETERMINISTIC -DR39_POW2_SCALES=1

G1_COMMON_FLAGS := $(NVCC_SM120A) -DINT8DFK_SM120_G1_OPT_VARIANT=42 \
                   -DINT8DFK_SM120_G2_OPT_VARIANT=41 -DINT8DFK_SM120_ARCH_NAME=\"sm_120\" \
                   -DINT8DFK_SM120_G2_DETERMINISTIC \
                   -DEXP_PAIR_STORE=1 -DEXP_PADDING_ONLY=1 -DEXP_BIAS_SPLIT=1 \
                   -DEXP_SMART_PADDING=1 -DEXP_TILE_NFAST=1 -DEXP_SKIP_DEAD=1 \
                   -DEXP_LDSM=1 -DEXP_LDSM_SCHED=3 -DEXP_LDSM_MINB3=1 -DEXP_LDSM_BORDER=1 \
                   -DEXP_BTMA=1 -DEXP_R24_HOIST=1 -DEXP_R44_LIVE=1 -DEXP_R49_FIX=1 \
                   -DEXP_R48_RED=1 -DEXP_R21_KA=0 -DEXP_R20_AMN=1 -DEXP_R20_AASYNC=1 \
                   -DEXP_R20_ASWIZZLE=1

G1_FUSION_FLAGS := $(G1_COMMON_FLAGS) \
                   -DEXP_SMEM_EPI=1 -DEXP_SMEM_CALL=1 -DEXP_R24_CLEAN=1 \
                   -DEXP_R27_MODE=1 -DEXP_R25_MODE=1 -DEXP_R28_Q=0 -DEXP_R28_NR=1 \
                   -DEXP_R28_CACHE=1 -DEXP_R28_INLINE=1 -DEXP_R31_DIRECT=1 \
                   -DEXP_R33_QUEUE=0 -DEXP_R35_LEAN=1 -DEXP_R35_ROUND=1 \
                   -DEXP_R35_EXACT_HIGH=0 -DEXP_R36_MODE=0 -DEXP_R36_HOIST=0 \
                   -DEXP_R36_COMPACT=0 -DEXP_R37_FULL=0 -DEXP_R40_SHIFT=1 \
                   -DEXP_R41_X8=1 -DEXP_R43_BYTE=1

G1_NONFUSION_FLAGS := $(G1_COMMON_FLAGS) \
                      -DEXP_PACK_VECTOR=4 -DEXP_FP64_PAIR_STORE=1 \
                      -DINT8DFK_SM120_G1_FP64_BOUNDARY=1 -DEXP_DIAGONAL_REUSE=0 \
                      -DEXP_QUAD_STORE=0 -DEXP_R43_CPS=1

G2_COMMON_FLAGS := $(NVCC_SM120) -DINT8DFK_SM120_G1_OPT_VARIANT=42 \
                   -DINT8DFK_SM120_G2_OPT_VARIANT=45 -DINT8DFK_SM120_ARCH_NAME=\"sm_120\" \
                   -DINT8DFK_SM120_G2_DETERMINISTIC \
                   -DINT8DFK_R44_LIVE=1 -DINT8DFK_R49_FIX=1 -DINT8DFK_R48_ACC=1

G2_WARP4_FLAGS  := $(G2_COMMON_FLAGS) \
                   -DINT8DFK_SM120_G2_EXPERIMENT_WARPS=4 \
                   -DINT8DFK_SM120_G2_FUSED64_SYMBOL=int8dfk_exp_g2_warp4 \
                   -DINT8DFK_SM120_G2_NAMESPACE=int8dfk_exp_g2_warp4_ns

G2_WARP8_FLAGS  := $(G2_COMMON_FLAGS) \
                   -DINT8DFK_SM120_G2_EXPERIMENT_WARPS=8 \
                   -DINT8DFK_SM120_G2_FUSED64_SYMBOL=int8dfk_exp_g2_warp8 \
                   -DINT8DFK_SM120_G2_NAMESPACE=int8dfk_exp_g2_warp8_ns \
                   -DINT8DFK_SM120_G2_MASK_SYMBOL=int8dfk_exp_g2_mask_warp8

METRIC_AOT_DIR  := $(BUILD_DIR)/metric_aot
OBJ_DIR         := $(BUILD_DIR)/obj
FUSION_DIR      := $(BUILD_DIR)/fusion
NONFUSION_DIR   := $(BUILD_DIR)/nonfusion
CUBLAS_REF_DIR  := $(BUILD_DIR)/cublas_ref
HOST_TEST_DIR   := $(BUILD_DIR)/host_tests

ANGULARS        := 0 1 2 3 4 5 6
METRIC_PAIRS    := $(foreach lp,$(ANGULARS),$(foreach lq,$(ANGULARS),lp$(lp)_lq$(lq)))
METRIC_STEMS    := $(foreach pair,$(METRIC_PAIRS),aot_metric_$(pair)) aot_metric_dispatch
METRIC_OBJS     := $(foreach stem,$(METRIC_STEMS),$(OBJ_DIR)/$(stem).o)

HOST_OBJS       := $(OBJ_DIR)/core.o $(OBJ_DIR)/setup.o $(OBJ_DIR)/qcond.o $(OBJ_DIR)/screen.o
SHARED_GPU_OBJS := $(OBJ_DIR)/sm100_p2.o $(OBJ_DIR)/c2s.o $(OBJ_DIR)/b_ell_tiles.o \
                   $(OBJ_DIR)/g2_warp4.o $(OBJ_DIR)/g2_warp8.o $(OBJ_DIR)/g2_shape_dispatch.o \
                   $(METRIC_OBJS)

.PHONY: all fusion nonfusion cublas_ref check-toolchain host-test clean

all: fusion nonfusion

fusion: check-toolchain $(FUSION_DIR)/libint8dfk_sm120_kernel.so $(FUSION_DIR)/libint8dfk_core.so
	@if [ -n "$(GINT_LIB)" ] && [ -f "$(GINT_LIB)" ]; then cp -f "$(GINT_LIB)" "$(FUSION_DIR)/libgint.so"; fi

nonfusion: check-toolchain $(NONFUSION_DIR)/libint8dfk_sm120_kernel.so $(NONFUSION_DIR)/libint8dfk_core.so
	@if [ -n "$(GINT_LIB)" ] && [ -f "$(GINT_LIB)" ]; then cp -f "$(GINT_LIB)" "$(NONFUSION_DIR)/libgint.so"; fi

cublas_ref: check-toolchain $(CUBLAS_REF_DIR)/libcbemu_dfk.so

check-toolchain:
	@command -v $(NVCC) >/dev/null 2>&1 || { echo "ERROR: nvcc not found at $(NVCC); set CUDA_HOME" >&2; exit 1; }
	@test -f "$(CUTLASS_ROOT)/include/cutlass/version.h" || { echo "ERROR: CUTLASS headers not found under $(CUTLASS_ROOT); initialize git submodule or set CUTLASS_ROOT" >&2; exit 1; }

$(OBJ_DIR) $(METRIC_AOT_DIR) $(FUSION_DIR) $(NONFUSION_DIR) $(CUBLAS_REF_DIR) $(HOST_TEST_DIR):
	mkdir -p $@

# Generate the 49 exact McMurchie-Davidson metric kernels + dispatch at build time
$(METRIC_AOT_DIR)/.generated: core/generate_metric_aot.py | $(METRIC_AOT_DIR)
	$(PYTHON) core/generate_metric_aot.py --out-dir $(METRIC_AOT_DIR)
	@touch $@

$(OBJ_DIR)/aot_metric_%.o: $(METRIC_AOT_DIR)/.generated | $(OBJ_DIR)
	$(NVCC) $(NVCC_SM120) $(COMMON_INC) -c $(METRIC_AOT_DIR)/aot_metric_$*.cu -o $@

$(OBJ_DIR)/sm100_p2.o: core/sm100_p2.cu include/int8dfk_radix.hpp | $(OBJ_DIR)
	$(NVCC) $(SM100_P2_FLAGS) $(COMMON_INC) -c $< -o $@

$(OBJ_DIR)/c2s.o: core/c2s.cu | $(OBJ_DIR)
	$(NVCC) $(NVCC_SM120) $(COMMON_INC) -c $< -o $@

$(OBJ_DIR)/b_ell_tiles.o: core/b_ell_tiles.cu | $(OBJ_DIR)
	$(NVCC) $(NVCC_SM120) $(COMMON_INC) -c $< -o $@

$(OBJ_DIR)/g1_fusion.o: kernels_sm120/fusion/g1_fused64_sm120.cu | $(OBJ_DIR)
	$(NVCC) $(G1_FUSION_FLAGS) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm120/fusion -Ikernels_sm120/common -c $< -o $@

$(OBJ_DIR)/g1_nonfusion.o: kernels_sm120/nonfusion/g1_fused64_sm120.cu | $(OBJ_DIR)
	$(NVCC) $(G1_NONFUSION_FLAGS) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm120/nonfusion -Ikernels_sm120/common -c $< -o $@

$(OBJ_DIR)/g2_warp4.o: kernels_sm120/g2/g2_fused64_sm120.cu | $(OBJ_DIR)
	$(NVCC) $(G2_WARP4_FLAGS) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm120/g2 -Ikernels_sm120/common -c $< -o $@

$(OBJ_DIR)/g2_warp8.o: kernels_sm120/g2/g2_fused64_sm120.cu | $(OBJ_DIR)
	$(NVCC) $(G2_WARP8_FLAGS) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm120/g2 -Ikernels_sm120/common -c $< -o $@

$(OBJ_DIR)/g2_shape_dispatch.o: kernels_sm120/g2/g2_shape_dispatch.cpp | $(OBJ_DIR)
	$(CXX) -std=c++17 -O3 -fPIC -c $< -o $@

$(FUSION_DIR)/libint8dfk_sm120_kernel.so: $(SHARED_GPU_OBJS) $(OBJ_DIR)/g1_fusion.o | $(FUSION_DIR)
	$(NVCC) -std=c++17 -O3 --generate-code=arch=compute_120,code=sm_120 --cudart shared \
		--expt-relaxed-constexpr --shared $^ -L$(CUDA_LIBDIR) -lcuda \
		-Xlinker=-soname -Xlinker=libint8dfk_sm120_kernel.so -o $@

$(NONFUSION_DIR)/libint8dfk_sm120_kernel.so: $(SHARED_GPU_OBJS) $(OBJ_DIR)/g1_nonfusion.o | $(NONFUSION_DIR)
	$(NVCC) -std=c++17 -O3 --generate-code=arch=compute_120,code=sm_120 --cudart shared \
		--expt-relaxed-constexpr --shared $^ -L$(CUDA_LIBDIR) -lcuda \
		-Xlinker=-soname -Xlinker=libint8dfk_sm120_kernel.so -o $@

$(OBJ_DIR)/core.o: core/core.cpp core/r55_metric_ooc.inc include/int8dfk.h \
                   include/int8dfk_config.hpp include/int8dfk_issue_pool.hpp \
                   include/int8dfk_lblock_batch.hpp include/int8dfk_radix.hpp \
                   include/int8dfk_resource_guard.hpp include/int8dfk_setup.hpp | $(OBJ_DIR)
	$(CXX) $(COMMON_INC) $(CXXFLAGS) -c core/core.cpp -o $@

$(OBJ_DIR)/setup.o: core/setup.cpp include/int8dfk_setup.hpp include/c2s_exact.hpp | $(OBJ_DIR)
	$(CXX) $(COMMON_INC) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/qcond.o: core/qcond.cpp include/int8dfk_setup.hpp | $(OBJ_DIR)
	$(CXX) $(COMMON_INC) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/screen.o: core/screen.cpp include/int8dfk_setup.hpp | $(OBJ_DIR)
	$(CXX) $(COMMON_INC) $(CXXFLAGS) -c $< -o $@

$(FUSION_DIR)/libint8dfk_core.so: $(HOST_OBJS) $(FUSION_DIR)/libint8dfk_sm120_kernel.so | $(FUSION_DIR)
	$(CXX) -shared $(HOST_OBJS) -L$(FUSION_DIR) -l:libint8dfk_sm120_kernel.so \
		$(CUDA_LIBS) -ldl -pthread $(RPATH) -Wl,-z,defs -Wl,-soname,libint8dfk_core.so -o $@

$(NONFUSION_DIR)/libint8dfk_core.so: $(HOST_OBJS) $(NONFUSION_DIR)/libint8dfk_sm120_kernel.so | $(NONFUSION_DIR)
	$(CXX) -shared $(HOST_OBJS) -L$(NONFUSION_DIR) -l:libint8dfk_sm120_kernel.so \
		$(CUDA_LIBS) -ldl -pthread $(RPATH) -Wl,-z,defs -Wl,-soname,libint8dfk_core.so -o $@

# Optional standalone cuBLAS FP64 emulated reference backend (requires CUDA 13.1+ cuBLAS headers)
CUBLAS_REF_INC ?= $(CUDA_INC)
$(CUBLAS_REF_DIR)/libcbemu_dfk.so: reference_cublas/cbemu_dfk.cu reference_cublas/cbemu_abi.h reference_cublas/cbemu.map | $(CUBLAS_REF_DIR)
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 -cudart shared \
		-Xcompiler -fPIC,-fvisibility=hidden -shared \
		$(CUBLAS_REF_INC) -Ireference_cublas reference_cublas/cbemu_dfk.cu -o $@ \
		-L$(CUDA_LIBDIR) -lcublas -ldl \
		-Xlinker --no-undefined -Xlinker --version-script=reference_cublas/cbemu.map \
		-Xlinker -rpath='$$ORIGIN:$(CUDA_LIBDIR)' -Xlinker -soname=libcbemu_dfk.so

# ---------------------------------------------------------------------------
# Optional SM100 (B200) multi-digit accuracy build (Figure 2, K5/K6/K7)
# ---------------------------------------------------------------------------
SM100_POW2_SCALES ?= 1
SM100_DIR         := $(BUILD_DIR)/sm100
SM100_AOT_DIR     := $(BUILD_DIR)/sm100_aot
SM100_OBJ_DIR     := $(BUILD_DIR)/obj_sm100
NVCC_SM100A       := -std=c++17 -O3 --generate-code=arch=compute_100a,code=sm_100a \
                     --cudart shared --expt-relaxed-constexpr -DNDEBUG -DCCCL_DISABLE_NVTX \
                     -Xcompiler=-fPIC -DR39_POW2_SCALES=$(SM100_POW2_SCALES)
CXXFLAGS_SM100    := -std=c++17 -O3 -fPIC -fvisibility=hidden -Wall -Wextra -Wpedantic

-include $(SM100_AOT_DIR)/aot_g1_sources.mk
SM100_AOT_OBJS    := $(patsubst %.cu,$(SM100_OBJ_DIR)/%.o,$(AOT_G1_SOURCES))
SM100_METRIC_OBJS := $(foreach stem,$(METRIC_STEMS),$(SM100_OBJ_DIR)/$(stem).o)
SM100_GPU_OBJS    := $(SM100_OBJ_DIR)/sm100.o $(SM100_OBJ_DIR)/c2s.o \
                     $(SM100_OBJ_DIR)/g1_fused64.o $(SM100_OBJ_DIR)/g2_fused64.o \
                     $(SM100_AOT_OBJS) $(SM100_METRIC_OBJS)
SM100_HOST_OBJS   := $(SM100_OBJ_DIR)/core_sm100.o $(OBJ_DIR)/setup.o \
                     $(OBJ_DIR)/qcond.o $(OBJ_DIR)/screen.o

.PHONY: sm100 sm100-build

$(SM100_DIR) $(SM100_AOT_DIR) $(SM100_OBJ_DIR):
	mkdir -p $@

# Two-phase invocation so AOT G1 sources are generated once, then compiled in parallel with -j
sm100: check-toolchain | $(SM100_AOT_DIR) $(METRIC_AOT_DIR)
	$(PYTHON) kernels_sm100/generate_aot_instantiations.py --out-dir $(SM100_AOT_DIR)
	$(PYTHON) core/generate_metric_aot.py --out-dir $(METRIC_AOT_DIR)
	@$(MAKE) --no-print-directory sm100-build

sm100-build: $(SM100_DIR)/libint8dfk_sm100.so $(SM100_DIR)/libint8dfk_core.so
	@if [ -n "$(GINT_LIB)" ] && [ -f "$(GINT_LIB)" ]; then cp -f "$(GINT_LIB)" "$(SM100_DIR)/libgint.so"; fi

$(SM100_OBJ_DIR)/sm100.o: kernels_sm100/sm100.cu include/int8dfk_kernel_shape.hpp include/int8dfk_radix.hpp | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) -c $< -o $@

$(SM100_OBJ_DIR)/c2s.o: core/c2s.cu | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) -c $< -o $@

$(SM100_OBJ_DIR)/g1_fused64.o: kernels_sm100/g1_fused64.cu kernels_sm100/tcgen05_g1_fused.cuh | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm100 -c $< -o $@

$(SM100_OBJ_DIR)/g2_fused64.o: kernels_sm100/g2_fused64.cu kernels_sm100/tcgen05_g2_fused.cuh | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm100 -c $< -o $@

$(SM100_OBJ_DIR)/aot_g1_%.o: $(SM100_AOT_DIR)/aot_g1_%.cu kernels_sm100/tcgen05_g1_fused.cuh | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) $(CUTLASS_INC) -Ikernels_sm100 -c $< -o $@

$(SM100_OBJ_DIR)/aot_metric_%.o: $(METRIC_AOT_DIR)/aot_metric_%.cu | $(SM100_OBJ_DIR)
	$(NVCC) $(NVCC_SM100A) $(COMMON_INC) -c $< -o $@

$(SM100_DIR)/libint8dfk_sm100.so: $(SM100_GPU_OBJS) | $(SM100_DIR)
	$(NVCC) $(NVCC_SM100A) --shared $^ -L$(CUDA_LIBDIR) -lcuda \
		-Xlinker=-soname -Xlinker=libint8dfk_sm100.so -o $@

$(SM100_OBJ_DIR)/core_sm100.o: kernels_sm100/core_sm100.cpp include/int8dfk.h \
                               include/int8dfk_config.hpp include/int8dfk_issue_pool.hpp \
                               include/int8dfk_kernel_shape.hpp include/int8dfk_lblock_batch.hpp \
                               include/int8dfk_precision.hpp include/int8dfk_radix.hpp \
                               include/int8dfk_setup.hpp | $(SM100_OBJ_DIR)
	$(CXX) $(COMMON_INC) $(CXXFLAGS_SM100) -c $< -o $@

$(SM100_DIR)/libint8dfk_core.so: $(SM100_HOST_OBJS) $(SM100_DIR)/libint8dfk_sm100.so | $(SM100_DIR)
	$(CXX) -shared $(SM100_HOST_OBJS) -L$(SM100_DIR) -l:libint8dfk_sm100.so \
		$(CUDA_LIBS) -ldl -pthread $(RPATH) -Wl,-soname,libint8dfk_core.so -o $@

# Pure-C++17 host contract tests (no CUDA toolkit or GPU required)
host-test: $(HOST_TEST_DIR)/resource_guard_test \
           $(HOST_TEST_DIR)/kernel_shape_plan_test \
           $(HOST_TEST_DIR)/lblock_batch_plan_test \
           $(HOST_TEST_DIR)/lblock_schedule_test \
           $(OBJ_DIR)/g2_shape_dispatch.o
	$(HOST_TEST_DIR)/resource_guard_test
	$(HOST_TEST_DIR)/kernel_shape_plan_test
	$(HOST_TEST_DIR)/lblock_batch_plan_test
	$(HOST_TEST_DIR)/lblock_schedule_test

$(HOST_TEST_DIR)/resource_guard_test: tests/resource_guard_test.cpp include/int8dfk_resource_guard.hpp | $(HOST_TEST_DIR)
	$(CXX) -Iinclude -std=c++17 -O2 -Wall -Wextra -Wpedantic $< -o $@

$(HOST_TEST_DIR)/kernel_shape_plan_test: tests/kernel_shape_plan.cpp include/int8dfk_kernel_shape.hpp | $(HOST_TEST_DIR)
	$(CXX) -Iinclude -std=c++17 -O2 -Wall -Wextra -Wpedantic $< -o $@

$(HOST_TEST_DIR)/lblock_batch_plan_test: tests/lblock_batch_plan.cpp include/int8dfk_kernel_shape.hpp include/int8dfk_lblock_batch.hpp | $(HOST_TEST_DIR)
	$(CXX) -Iinclude -std=c++17 -O2 -Wall -Wextra -Wpedantic $< -o $@

$(HOST_TEST_DIR)/lblock_schedule_test: tests/lblock_schedule.cpp include/int8dfk_lblock_schedule.hpp | $(HOST_TEST_DIR)
	$(CXX) -Iinclude -std=c++17 -O2 -Wall -Wextra -Wpedantic $< -o $@

clean:
	rm -rf $(BUILD_DIR)
