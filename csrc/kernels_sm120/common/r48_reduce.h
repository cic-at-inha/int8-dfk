// R48: one split-K reduction per K call instead of one per L block.
//
// Before: every G2 launch writes its split-K contributions into a fresh workspace (split_k slots of one packed
// matrix each) and a reduction kernel adds the slots, in fixed order, into the output: once per L block.
// R48: the workspace lives for the whole K call.  The first L block stores into the slots, later L blocks add
// to them (each slot element is owned by exactly one CTA of a launch, launches are ordered on the stream, so
// the result is deterministic), and the reduction runs once, after the block that completes the auxiliary
// range.  Per element the sum becomes  sum_split( sum_L v[L][split] )  instead of  sum_L( sum_split v[L][split] ):
// the same terms in a different, still fixed, order (rounding-level difference, no change of precision).
//
// The G2 entry cannot see which L block it is given, so the TRIDIR G1 entry of the same kernel pack announces
// (l_begin, l_valid, naux) for the plane buffer it fills.  Without an announcement (dense G1, any other
// producer, R48_OFF) the G2 entry behaves exactly as before.
// "Last block" = the announced ranges of the open run cover naux (order independent).  A block that overlaps
// an already covered range means the earlier K call was abandoned: its workspace is dropped and a new run
// starts.  A call that cannot join an open run (no announcement, other shape/base/stream) first reduces what
// the run holds, so nothing is lost.
//
// Process-wide, header-only (one instance per shared object, shared by the G1 and G2 translation units).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>
namespace int8dfk_r48 {
struct Note {
  const void* codes = nullptr;
  int l_begin = 0, l_valid = 0, naux = 0;
  int chunk = 0, nchunks = 1;   // occupied-column chunk of the announcement
  bool valid = false;
};
struct Run {
  bool open = false;
  double* output = nullptr;
  const double* base = nullptr;
  double* workspace = nullptr;
  double* shadow = nullptr;          // R48_VERIFY: the per-block reductions of the old scheme (nao x nao)
  size_t bytes = 0;
  int nao = 0, split_k = 0, triangle = 0, naux = 0, covered_total = 0, blocks = 0;
  int nchunks = 1;   // the run is complete after naux * nchunks rows
  cudaStream_t stream = nullptr;
  std::vector<std::pair<int, int>> covered;   // chunk * naux added to both ends
};
struct Registry {
  std::mutex mutex;
  Note notes[32];
  Run runs[8];
  int chunk = 0, nchunks = 1;   // set by int8dfk_r48_set_chunk
  long long announced = 0, opened = 0, added = 0, flushed = 0, legacy = 0, restarted = 0, early = 0;
  double verify_worst = 0.0;
  long long verified = 0;
  ~Registry() {
    if (std::getenv("R48_STATS"))
      std::fprintf(stderr, "R48_REDUCE announced=%lld opened=%lld added=%lld flushed=%lld legacy=%lld restarted=%lld "
                   "early_flush=%lld verified=%lld worst_rel=%.3e\n",
                   announced, opened, added, flushed, legacy, restarted, early, verified, verify_worst);
  }
};
inline Registry& registry() {
  static Registry value;
  return value;
}
// TRIDIR G1 entry: the planes at `codes` are about to hold auxiliary rows [l_begin, l_begin + l_valid) of naux.
inline void announce(const void* codes, int l_begin, int l_valid, int naux) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Note* slot = nullptr;
  for (Note& n : r.notes) if (n.codes == codes) { slot = &n; break; }
  if (!slot) for (Note& n : r.notes) if (!n.codes) { slot = &n; break; }
  if (!slot) for (Note& n : r.notes) if (!n.valid) { slot = &n; break; }   // consumed notes are reusable
  if (!slot) return;
  slot->codes = codes; slot->l_begin = l_begin; slot->l_valid = l_valid; slot->naux = naux;
  slot->chunk = r.chunk; slot->nchunks = r.nchunks;
  slot->valid = l_valid > 0 && naux > 0 && l_begin >= 0;
  ++r.announced;
}
// Any other producer of the planes.
inline void forget(const void* codes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  for (Note& n : r.notes) if (n.codes == codes) n.valid = false;
}
struct Plan {
  Run* run = nullptr;        // accumulate into run->workspace
  int accumulate = 0;        // 0: store (first block of the run), 1: add
  bool flush = false;        // reduce after this launch
  Run* reduce_first = nullptr;  // an open run that this call cannot join: reduce it before anything else
  bool verify = false;
};
inline void drop(Run& run) {   // caller holds the mutex
  if (run.workspace) cudaFreeAsync(run.workspace, run.stream);
  if (run.shadow) cudaFreeAsync(run.shadow, run.stream);
  run = Run();
}
// G2 entry, before its launch.  Never fails: on any problem the plan is the old per-block scheme.
inline Plan plan(cudaStream_t stream, const void* codes, const double* base, double* output, int nao,
                 int split_k, int triangle, int zero_output, size_t workspace_bytes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Plan p;
  Note note;
  for (Note& n : r.notes)
    if (n.codes == codes && n.valid) { note = n; n.valid = false; break; }   // one shot
  Run* run = nullptr;
  for (Run& x : r.runs) if (x.open && x.output == output) { run = &x; break; }
  if (run && zero_output) {   // the caller restarts this matrix: what the run holds is void
    drop(*run); run = nullptr; ++r.restarted;
  }
  const char* const verify = std::getenv("R48_VERIFY");
  p.verify = verify && verify[0] == '1';
  const bool usable = note.valid && std::getenv("R48_OFF") == nullptr;
  // ranges of different chunks live in disjoint bands of width naux
  const int band = note.chunk * note.naux;
  if (run && usable) {
    bool overlap = false;
    for (const auto& c : run->covered)
      if (band + note.l_begin < c.second && c.first < band + note.l_begin + note.l_valid) overlap = true;
    if (overlap) {            // the earlier K call never completed its range
      drop(*run); run = nullptr; ++r.restarted;
    } else if (run->base != base || run->nao != nao || run->split_k != split_k || run->triangle != triangle ||
               run->naux != note.naux || run->stream != stream || run->bytes != workspace_bytes ||
               run->nchunks != note.nchunks) {
      p.reduce_first = run; run = nullptr; ++r.early;
    }
  } else if (run) {
    p.reduce_first = run; run = nullptr; ++r.early;
  }
  if (!usable) { ++r.legacy; return p; }
  if (!run) {
    for (Run& x : r.runs) if (!x.open && &x != p.reduce_first) { run = &x; break; }
    if (!run) { ++r.legacy; return p; }
    double* workspace = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&workspace), workspace_bytes, stream) != cudaSuccess) {
      cudaGetLastError(); ++r.legacy; return p;
    }
    double* shadow = nullptr;
    if (p.verify) {
      const size_t shadow_bytes = static_cast<size_t>(nao) * nao * sizeof(double);
      if (cudaMallocAsync(reinterpret_cast<void**>(&shadow), shadow_bytes, stream) != cudaSuccess ||
          cudaMemsetAsync(shadow, 0, shadow_bytes, stream) != cudaSuccess) {
        cudaGetLastError();
        if (shadow) cudaFreeAsync(shadow, stream);
        cudaFreeAsync(workspace, stream); ++r.legacy; return p;
      }
    }
    *run = Run();
    run->open = true; run->output = output; run->base = base; run->workspace = workspace; run->shadow = shadow;
    run->bytes = workspace_bytes; run->nao = nao; run->split_k = split_k; run->triangle = triangle;
    run->naux = note.naux; run->stream = stream; run->nchunks = note.nchunks;
    ++r.opened;
  } else {
    p.accumulate = 1; ++r.added;
  }
  run->covered.emplace_back(band + note.l_begin, band + note.l_begin + note.l_valid);
  run->covered_total += note.l_valid;
  ++run->blocks;
  p.run = run;
  p.flush = run->covered_total >= run->naux * run->nchunks;
  return p;
}
// G2 entry: the run was reduced (or its launch failed): release the workspace.
inline cudaError_t close(Run* run) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  cudaError_t status = run->workspace ? cudaFreeAsync(run->workspace, run->stream) : cudaSuccess;
  if (run->shadow) {
    const cudaError_t s = cudaFreeAsync(run->shadow, run->stream);
    if (status == cudaSuccess) status = s;
  }
  *run = Run();
  ++r.flushed;
  return status;
}
inline void verified(double rel) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  ++r.verified;
  if (rel > r.verify_worst) r.verify_worst = rel;
}
}  // namespace int8dfk_r48

namespace int8dfk_r48 {
// the occupied-column chunk that the next announcements belong to (core, before each chunk's G1).
inline int set_chunk(int chunk, int nchunks) {
  if (nchunks < 1 || chunk < 0 || chunk >= nchunks) return -8;
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  r.chunk = chunk;
  r.nchunks = nchunks;
  return 0;
}
}  // namespace int8dfk_r48
