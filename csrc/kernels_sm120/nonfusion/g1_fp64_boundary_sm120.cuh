// Non-fusion FP64-boundary G1/G2 control for the SM120 K5 kernel pack.
//
// Included by g1_fused64_sm120.cu only when INT8DFK_SM120_G1_FP64_BOUNDARY=1.
// OURS converts the G1 epilogue's FP64 value to five signed base-256 INT8
// planes in registers.  In this build G1 stores that unrounded FP64 value in
// VRAM instead, and the separate kernel below reads it back and produces the
// identical INT8 planes for the unchanged J gamma, G2 mask and G2 consumers.

#include <algorithm>
#include <type_traits>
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

template<int D, int V>
__device__ __forceinline__ auto packed_digit(int8_t* codes,int64_t plane,
                                            int64_t offset,const long long (&q)[V]) {
  using Word=std::conditional_t<V==1,uint8_t,
             std::conditional_t<V==2,uint16_t,
             std::conditional_t<V==4,uint32_t,uint64_t>>>;
  Word word=0;
#pragma unroll
  for(int v=0;v<V;++v)
    word |= static_cast<Word>(int8dfk_exp::independent_digit<D>(q[v])) << (8*v);
  *reinterpret_cast<Word*>(codes+D*plane+offset)=word;
  return word;
}

__global__ __launch_bounds__(kPackThreads)
void g2_input_from_fp64(const double* __restrict__ values,
                       int8_t* __restrict__ codes,Layout layout
#if EXP_R44_LIVE
                       ,unsigned char* __restrict__ r44_live
#endif
                       ) {
  constexpr int V=EXP_PACK_VECTOR;
  const int64_t plane=layout.plane();
  for(int mu=blockIdx.y;mu<layout.naop;mu+=gridDim.y) {
    const int live_end=layout.segment_limit(mu)*layout.padded_nocc;
    const int64_t row=static_cast<int64_t>(mu)*layout.output_kp;
    for(int position=(blockIdx.x*blockDim.x+threadIdx.x)*V;
        position<live_end;position+=gridDim.x*blockDim.x*V) {
      const int column=position%layout.padded_nocc;
      const bool full=position+V<=live_end &&
          (layout.nocc==layout.padded_nocc || column+V<=layout.nocc);
      if(full) {
        long long q[V];
        if constexpr(V>=4) {
#pragma unroll
          for(int b=0;b<V;b+=4) {
            const double4 x=*reinterpret_cast<const double4*>(values+row+position+b);
            q[b]=int8dfk_exp::rne_ll(x.x);q[b+1]=int8dfk_exp::rne_ll(x.y);
            q[b+2]=int8dfk_exp::rne_ll(x.z);q[b+3]=int8dfk_exp::rne_ll(x.w);
          }
        } else if constexpr(V==2) {
          const double2 x=*reinterpret_cast<const double2*>(values+row+position);
          q[0]=int8dfk_exp::rne_ll(x.x);q[1]=int8dfk_exp::rne_ll(x.y);
        } else q[0]=int8dfk_exp::rne_ll(values[row+position]);
        // r44: the thread holds the V bytes of every plane it stores; report which planes are non-zero.
        unsigned r44_bits=0;
        r44_bits|=(packed_digit<0>(codes,plane,row+position,q)!=0?1u:0u)<<0;
        r44_bits|=(packed_digit<1>(codes,plane,row+position,q)!=0?1u:0u)<<1;
        r44_bits|=(packed_digit<2>(codes,plane,row+position,q)!=0?1u:0u)<<2;
        r44_bits|=(packed_digit<3>(codes,plane,row+position,q)!=0?1u:0u)<<3;
        r44_bits|=(packed_digit<4>(codes,plane,row+position,q)!=0?1u:0u)<<4;
#if EXP_R44_LIVE
        if(r44_live) r44_live[static_cast<int64_t>(mu)*(layout.output_kp/V)+position/V]=static_cast<unsigned char>(r44_bits);
#else
        (void)r44_bits;
#endif
      } else {
        unsigned r44_bits=0;
#pragma unroll
        for(int v=0;v<V;++v) {
          const int p=position+v;
          if(p<live_end && p%layout.padded_nocc<layout.nocc) {
            const long long r44_q=int8dfk_exp::rne_ll(values[row+p]);
            int8dfk_exp::single5(codes,plane,row+p,r44_q);
#if EXP_R44_LIVE
            r44_bits|=(int8dfk_exp::independent_digit<0>(r44_q)!=0?1u:0u)<<0;
            r44_bits|=(int8dfk_exp::independent_digit<1>(r44_q)!=0?1u:0u)<<1;
            r44_bits|=(int8dfk_exp::independent_digit<2>(r44_q)!=0?1u:0u)<<2;
            r44_bits|=(int8dfk_exp::independent_digit<3>(r44_q)!=0?1u:0u)<<3;
            r44_bits|=(int8dfk_exp::independent_digit<4>(r44_q)!=0?1u:0u)<<4;
#endif
          }
        }
#if EXP_R44_LIVE
#if EXP_R49_FIX
        // r49: the detail array is not cleared; every piece below live_end gets its byte.
        if(r44_live) r44_live[static_cast<int64_t>(mu)*(layout.output_kp/V)+position/V]=static_cast<unsigned char>(r44_bits);
#else
        if(r44_live && r44_bits) r44_live[static_cast<int64_t>(mu)*(layout.output_kp/V)+position/V]=static_cast<unsigned char>(r44_bits);
#endif
#else
        (void)r44_bits;
#endif
      }
    }
  }
}

struct State {
  std::mutex mutex;
  double* buffer = nullptr;
  size_t capacity = 0;
  cudaStream_t last_stream = nullptr;
  bool have_last_stream = false;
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
    // Stream order already retires the previous pack on the same stream.
    // Keep event ordering for a different stream and the resize path above.
    // The per-thread default stream has the same handle value in different
    // host threads, so pointer equality alone cannot prove stream ordering.
    if(!s.have_last_stream || s.last_stream!=stream_ || stream_==cudaStreamPerThread) {
      status = cudaStreamWaitEvent(stream_, s.retired, 0);
      if (status != cudaSuccess) return status;
    }
    s.last_stream=stream_;s.have_last_stream=true;
    begun_ = true;
    return cudaSuccess;
  }

  // G1 writes FP64 through its INT8 output pointer in this build.
  int8_t* g1_output() const {
    return reinterpret_cast<int8_t*>(state().buffer);
  }

  // Queue the separate G2 input preparation after G1 on the same stream.
#if EXP_R49_FIX
  // r49: the TRIDIR entry registered liveness before G1 (r49_registered) and passes the detail array.
  cudaError_t finish(int8_t* codes, unsigned char* r49_live = nullptr, bool r49_registered = false) {
#else
  cudaError_t finish(int8_t* codes) {
#endif
    State& s = state();
    const int live=layout_.max_segments()*layout_.padded_nocc;
    const int work=kPackThreads*EXP_PACK_VECTOR;
    const int grid_x=std::max(1,(live+work-1)/work);
    const int rows=std::min(layout_.naop,layout_.extent);
    const int grid_y=std::max(1,std::min(rows,kMaxGridY));
#if EXP_R44_LIVE
    // r44 (fairness twin of the OURS copy-out): the pack reports plane liveness per EXP_PACK_VECTOR columns.
    unsigned char* r44_live = nullptr;
#if EXP_R49_FIX
    if (r49_registered) r44_live = r49_live;
    else int8dfk_r44::invalidate(codes);   // dense entry: it cleared every invalid byte
#else
    if (layout_.kind == 0 && layout_.output_kp % EXP_PACK_VECTOR == 0 && 64 % EXP_PACK_VECTOR == 0 &&
        layout_.padded_nocc % EXP_PACK_VECTOR == 0 && std::getenv("R44_LIVE_OFF") == nullptr)
      r44_live = int8dfk_r44::begin(stream_, codes, layout_.naop, layout_.output_kp, EXP_PACK_VECTOR);
    else
      int8dfk_r44::invalidate(codes);
#endif
    g2_input_from_fp64<<<dim3(grid_x, grid_y), kPackThreads, 0, stream_>>>(
        s.buffer, codes, layout_, r44_live);
    cudaError_t status = cudaPeekAtLastError();
    if (r44_live && status == cudaSuccess) int8dfk_r44::end(stream_, codes);
#else
    g2_input_from_fp64<<<dim3(grid_x, grid_y), kPackThreads, 0, stream_>>>(
        s.buffer, codes, layout_);
    cudaError_t status = cudaPeekAtLastError();
#endif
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
        static_cast<uint64_t>(kOutputDigits) * layout_.valid_elements();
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
