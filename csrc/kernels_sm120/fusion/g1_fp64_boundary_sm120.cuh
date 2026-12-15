// Non-fusion FP64-boundary G1/G2 control for the SM120 K5 kernel pack.
//
// Included by g1_fused64_sm120.cu only when INT8DFK_SM120_G1_FP64_BOUNDARY=1.
// OURS converts the G1 epilogue's FP64 value to five signed base-256 INT8
// planes in registers.  In this build G1 stores that unrounded FP64 value in
// VRAM instead, and the separate kernel below reads it back and produces the
// identical INT8 planes for the unchanged J gamma, G2 mask and G2 consumers.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace int8dfk_sm120_g1_fp64_boundary {
// Internal linkage: only the extern "C" API below is exported.
namespace {

constexpr int kOutputDigits = 5;
static_assert(kOutputDigits == int8dfk_sm120_g1::kOutputDigits,
              "the G2 input preparation must emit OURS' digit planes");
constexpr int kPackThreads = 256;
constexpr int kMaxGridY = 65535;

// Element (mu, segment, column) of one output plane is at
// mu * output_kp + segment * padded_nocc + column, where the segment is the
// L-block auxiliary index (TRIDIR) or the dense row's auxiliary index.  G1
// writes exactly the elements with column < nocc and segment <
// segment_limit(mu); every other byte of the INT8 planes is zero.
struct Layout {
  int kind;         // 0: TRIDIR, 1: dense full-row
  int naop;
  int output_kp;
  int nocc;
  int padded_nocc;
  int extent;       // TRIDIR: nao.  Dense: n_i_real (rows are aux * naop + mu).
  int segments;     // TRIDIR: l_valid.  Dense: unused.

  static Layout tridir(int nao, int l_valid, int naop, int nocc,
                       int output_kp) {
    return Layout{0, naop, output_kp, nocc, (nocc + 3) & ~3, nao, l_valid};
  }
  static Layout dense(int n_i_real, int naop, int nocc, int output_kp) {
    return Layout{1, naop, output_kp, nocc, (nocc + 3) & ~3, n_i_real, 0};
  }
  __host__ __device__ int segment_limit(int mu) const {
    if (kind == 0) return mu < extent ? segments : 0;
    return mu < extent ? (extent - mu + naop - 1) / naop : 0;
  }
  int max_segments() const {
    return kind == 0 ? segments : (extent + naop - 1) / naop;
  }
  __host__ __device__ int64_t plane() const {
    return static_cast<int64_t>(naop) * output_kp;
  }
  int64_t valid_elements() const {
    return kind == 0
        ? static_cast<int64_t>(extent) * segments * nocc
        : static_cast<int64_t>(extent) * nocc;
  }
  // Rows of different mu must not overlap, or the element map is ambiguous.
  bool fits() const {
    return static_cast<int64_t>(max_segments()) * padded_nocc <= output_kp;
  }
};

// G2 input preparation: FP64 VRAM -> five INT8 planes, OURS rounding/split.
__global__ __launch_bounds__(kPackThreads)
void g2_input_from_fp64(const double* __restrict__ values,
                        int8_t* __restrict__ codes, Layout layout) {
  const int64_t plane = layout.plane();
  for (int mu = blockIdx.y; mu < layout.naop; mu += gridDim.y) {
    const int segments = layout.segment_limit(mu);
    const int64_t row = static_cast<int64_t>(mu) * layout.output_kp;
    for (int position = blockIdx.x * blockDim.x + threadIdx.x;
         position < layout.output_kp; position += gridDim.x * blockDim.x) {
      const int segment = position / layout.padded_nocc;
      const int column = position - segment * layout.padded_nocc;
      if (segment >= segments || column >= layout.nocc) continue;
      long long quantized = __double2ll_rn(values[row + position]);
#pragma unroll
      for (int digit = 0; digit < kOutputDigits; ++digit) {
        const int value_digit =
            static_cast<int>(((quantized + 128) & 255) - 128);
        codes[digit * plane + row + position] =
            static_cast<int8_t>(value_digit);
        quantized = (quantized - value_digit) >> 8;
      }
    }
  }
}

struct State {
  std::mutex mutex;
  double* buffer = nullptr;
  size_t capacity = 0;
  cudaEvent_t retired = nullptr;  // recorded after the last pack read `buffer`
  uint64_t tridir_calls = 0;
  uint64_t dense_calls = 0;
  uint64_t pack_launches = 0;
  uint64_t allocations = 0;
  uint64_t peak_request_bytes = 0;
  uint64_t fp64_store_bytes = 0;
  uint64_t fp64_load_bytes = 0;
  uint64_t code_store_bytes = 0;
  std::string report;
};

inline State& state() {
  // Never destroyed: teardown order against the CUDA runtime is undefined.
  static State* instance = new State();
  return *instance;
}

// One G1 call: owns the FP64 buffer from begin() until the pack is queued.
class Call {
 public:
  Call(cudaStream_t stream, const Layout& layout)
      : stream_(stream), layout_(layout), lock_(state().mutex) {}
  Call(const Call&) = delete;
  Call& operator=(const Call&) = delete;
  ~Call() {
    // A failure after begin() must still order the next resize after the
    // work this call already queued on its stream.
    if (begun_ && !finished_) {
      (void)cudaEventRecord(state().retired, stream_);
    }
  }

  // The buffer holds exactly the current G1 output shape and grows only when
  // a larger shape appears: retire the last reader, free, then allocate.
  // There is no second buffer.  An allocation failure is returned to the
  // native caller after clearing it, as an out-of-memory status.
  cudaError_t begin() {
    State& s = state();
    cudaError_t status = cudaSuccess;
    if (!s.retired) {
      status = cudaEventCreateWithFlags(&s.retired, cudaEventDisableTiming);
      if (status != cudaSuccess) return status;
    }
    const size_t bytes = static_cast<size_t>(layout_.plane()) * sizeof(double);
    s.peak_request_bytes = std::max<uint64_t>(s.peak_request_bytes, bytes);
    if (bytes > s.capacity) {
      status = cudaEventSynchronize(s.retired);
      if (status == cudaSuccess && s.buffer) {
        status = cudaFree(s.buffer);
        s.buffer = nullptr;
        s.capacity = 0;
      }
      if (status == cudaSuccess) {
        status = cudaMalloc(reinterpret_cast<void**>(&s.buffer), bytes);
      }
      if (status != cudaSuccess) {
        (void)cudaGetLastError();
        s.buffer = nullptr;
        s.capacity = 0;
        return status;
      }
      s.capacity = bytes;
      ++s.allocations;
    }
    status = cudaStreamWaitEvent(stream_, s.retired, 0);
    if (status != cudaSuccess) return status;
    begun_ = true;
    return cudaSuccess;
  }

  // G1 writes FP64 through its INT8 output pointer in this build.
  int8_t* g1_output() const {
    return reinterpret_cast<int8_t*>(state().buffer);
  }

  // Queue the separate G2 input preparation after G1 on the same stream.
  cudaError_t finish(int8_t* codes) {
    State& s = state();
    const int grid_x = (layout_.output_kp + kPackThreads - 1) / kPackThreads;
    const int grid_y = std::min(layout_.naop, kMaxGridY);
    g2_input_from_fp64<<<dim3(grid_x, grid_y), kPackThreads, 0, stream_>>>(
        s.buffer, codes, layout_);
    cudaError_t status = cudaPeekAtLastError();
    const cudaError_t record = cudaEventRecord(s.retired, stream_);
    finished_ = true;
    if (status == cudaSuccess) status = record;
    if (status != cudaSuccess) return status;
    ++s.pack_launches;
    if (layout_.kind == 0) {
      ++s.tridir_calls;
    } else {
      ++s.dense_calls;
    }
    const uint64_t fp64_bytes =
        static_cast<uint64_t>(layout_.valid_elements()) * sizeof(double);
    s.fp64_store_bytes += fp64_bytes;
    s.fp64_load_bytes += fp64_bytes;
    s.code_store_bytes +=
        static_cast<uint64_t>(kOutputDigits) * layout_.plane();
    return cudaSuccess;
  }

 private:
  cudaStream_t stream_;
  Layout layout_;
  std::lock_guard<std::mutex> lock_;
  bool begun_ = false;
  bool finished_ = false;
};

}  // namespace
}  // namespace int8dfk_sm120_g1_fp64_boundary

extern "C" __attribute__((visibility("default")))
int int8dfk_sm120_g1_fp64_boundary_enabled() {
  return 1;
}

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm120_g1_fp64_boundary_report() {
  using namespace int8dfk_sm120_g1_fp64_boundary;
  State& s = state();
  std::lock_guard<std::mutex> guard(s.mutex);
  char text[768];
  std::snprintf(
      text, sizeof(text),
      "{\"mode\":\"fp64-boundary-nonfusion\",\"tridir_calls\":%llu,"
      "\"dense_calls\":%llu,\"pack_launches\":%llu,\"allocations\":%llu,"
      "\"allocated_fp64_bytes\":%llu,\"peak_fp64_request_bytes\":%llu,"
      "\"fp64_store_bytes\":%llu,\"fp64_load_bytes\":%llu,"
      "\"code_store_bytes\":%llu}",
      static_cast<unsigned long long>(s.tridir_calls),
      static_cast<unsigned long long>(s.dense_calls),
      static_cast<unsigned long long>(s.pack_launches),
      static_cast<unsigned long long>(s.allocations),
      static_cast<unsigned long long>(s.capacity),
      static_cast<unsigned long long>(s.peak_request_bytes),
      static_cast<unsigned long long>(s.fp64_store_bytes),
      static_cast<unsigned long long>(s.fp64_load_bytes),
      static_cast<unsigned long long>(s.code_store_bytes));
  s.report = text;
  return s.report.c_str();
}

// Diagnostic: device address and size of the current FP64 buffer.  Valid
// until the next G1 call; callers synchronise before reading it.
extern "C" __attribute__((visibility("default")))
int int8dfk_sm120_g1_fp64_boundary_buffer(uint64_t* pointer,
                                          uint64_t* bytes) {
  using namespace int8dfk_sm120_g1_fp64_boundary;
  if (!pointer || !bytes) return -8;
  State& s = state();
  std::lock_guard<std::mutex> guard(s.mutex);
  *pointer = reinterpret_cast<uint64_t>(s.buffer);
  *bytes = s.capacity;
  return 0;
}

// Frees the FP64 buffer after its last reader; counters are kept.
extern "C" __attribute__((visibility("default")))
int int8dfk_sm120_g1_fp64_boundary_release() {
  using namespace int8dfk_sm120_g1_fp64_boundary;
  State& s = state();
  std::lock_guard<std::mutex> guard(s.mutex);
  cudaError_t status = cudaSuccess;
  if (s.retired) status = cudaEventSynchronize(s.retired);
  if (s.buffer) {
    const cudaError_t freed = cudaFree(s.buffer);
    if (status == cudaSuccess) status = freed;
    s.buffer = nullptr;
  }
  s.capacity = 0;
  return static_cast<int>(status);
}
