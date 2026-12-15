// R49 version of the r44 liveness registry (same file name, so the r44 include sites keep working in the
// r49 sources; the r44 header itself is untouched in research_r44/ and the r44 source directories).
//
// Differences from r44:
//  * begin() does NOT clear the detail array.  The producer writes one detail byte for every piece with
//    row < rows and column position < live_end; the mask reduction reads only those, so stale bytes are
//    never used (no per-L-block memset of naop * kp / gran bytes).
//  * A slot stays valid until the next begin()/invalidate() of the same planes (a mask entry may be called
//    more than once).
//  * minimal: the producer zeroed only the invalid bytes that can share a live 64x64 mask cell with a valid
//    byte ("minimal clear").  Every other invalid byte keeps stale data and lies in cells the liveness mask
//    marks dead.  A consumer that would read the planes without that mask (plane scan, G2 without a mask)
//    must fail instead: see minimal().
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
namespace int8dfk_r44 {
struct Slot {
  const void* codes = nullptr;
  unsigned char* detail = nullptr;
  size_t capacity = 0;
  int naop = 0, kp = 0, gran = 0;
  int rows = 0, live_end = 0;  // pieces with row < rows and position < live_end are written by the producer
  bool valid = false;          // detail describes what the last producer wrote into codes
  bool minimal = false;        // the planes hold stale bytes outside the cells that liveness marks live
  cudaEvent_t last = nullptr;
  bool recorded = false;
};
struct Registry {
  std::mutex mutex;
  Slot slots[32];
  long long begins = 0, hits = 0, misses = 0, minimal_clears = 0;
  ~Registry() {
    if (std::getenv("R44_STATS"))
      std::fprintf(stderr, "R49_LIVE begins=%lld hits=%lld misses=%lld minimal_clears=%lld\n", begins, hits, misses,
                   minimal_clears);
    for (Slot& s : slots) {
      if (s.detail) cudaFree(s.detail);
      if (s.last) cudaEventDestroy(s.last);
    }
  }
};
inline Registry& registry() {
  static Registry value;
  return value;
}
inline Slot* find(Registry& r, const void* codes, bool create) {
  for (Slot& s : r.slots)
    if (s.codes == codes) return &s;
  if (create)
    for (Slot& s : r.slots)
      if (!s.codes) { s.codes = codes; return &s; }
  return nullptr;
}
// Producer, before its kernels are launched on `stream`: the detail array (naop rows of kp / gran bytes, NOT
// cleared), or nullptr when liveness cannot be handed over (the caller must then clear every invalid byte).
inline unsigned char* begin(cudaStream_t stream, const void* codes, int naop, int kp, int gran, int rows,
                            int live_end) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, true);
  if (!s) return nullptr;
  s->valid = false;
  s->minimal = false;
  if (naop <= 0 || kp <= 0 || gran <= 0 || kp % gran || 64 % gran || rows < 0 || rows > naop ||
      live_end < 0 || live_end > kp || live_end % gran)
    return nullptr;
  if (!s->last && cudaEventCreateWithFlags(&s->last, cudaEventDisableTiming) != cudaSuccess) {
    s->last = nullptr;
    return nullptr;
  }
  // The previous user of this slot (a producer or the mask reduction, possibly on another stream) must be done
  // before the array is resized or rewritten.
  if (s->recorded && cudaStreamWaitEvent(stream, s->last, 0) != cudaSuccess) return nullptr;
  const size_t need = static_cast<size_t>(naop) * static_cast<size_t>(kp / gran);
  if (need > s->capacity) {
    unsigned char* next = nullptr;
    if (cudaMallocAsync(&next, need, stream) != cudaSuccess) return nullptr;
    if (s->detail) cudaFreeAsync(s->detail, stream);
    s->detail = next;
    s->capacity = need;
  }
  s->naop = naop; s->kp = kp; s->gran = gran; s->rows = rows; s->live_end = live_end;
  ++r.begins;
  return s->detail;
}
// Producer: it left stale bytes outside the live cells (only after a successful begin()).
inline void set_minimal(const void* codes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, false);
  if (s) { s->minimal = true; ++r.minimal_clears; }
}
// Producer, after its kernel was launched: in stream order the detail array now matches the planes.
inline void end(cudaStream_t stream, const void* codes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, false);
  if (!s || !s->last) return;
  if (cudaEventRecord(s->last, stream) == cudaSuccess) { s->recorded = true; s->valid = true; }
}
// Any other writer of the planes (dense G1, a producer that cannot report liveness); it clears every
// invalid byte itself.
inline void invalidate(const void* codes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, false);
  if (s) { s->valid = false; s->minimal = false; }
}
// Mask entry: lookup (not one-shot).  On success the caller launches the reduction and then calls consumed().
inline Slot* consume(const void* codes, int naop, int kp) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, false);
  if (!s || !s->valid || s->naop != naop || s->kp != kp) { ++r.misses; return nullptr; }
  ++r.hits;
  return s;
}
// True when these planes may hold stale bytes that only the liveness mask hides.
inline bool minimal(const void* codes) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  Slot* s = find(r, codes, false);
  return s && s->minimal;
}
inline void consumed(cudaStream_t stream, Slot* s) {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  if (cudaEventRecord(s->last, stream) == cudaSuccess) s->recorded = true;
}
}  // namespace int8dfk_r44
