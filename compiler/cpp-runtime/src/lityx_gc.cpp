#include "lityx_gc.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static_assert(sizeof(LxObjHeader) % 16 == 0,
              "LxObjHeader must remain a multiple of 16 bytes for payload alignment");

namespace {

struct GcState {
  LxObjHeader* head = nullptr;
  std::vector<void**> root_stack;
  std::vector<void**> global_roots;
  std::vector<LxObjHeader*> mark_stack; // Iterative gray worklist (no call-stack overflow)
  size_t live_objects = 0;
  size_t bytes_allocated = 0;
  size_t peak_objects = 0;
  size_t peak_bytes = 0;
  size_t total_allocated = 0;
  size_t next_gc_threshold = LX_GC_DEFAULT_THRESHOLD;
  size_t user_min_threshold = LX_GC_DEFAULT_THRESHOLD;
  size_t total_collections = 0;
  size_t total_freed = 0;
  size_t last_freed = 0;
  uint64_t last_pause_us = 0;
  bool paused = false;
  bool initialized = false;
  bool collecting = false;
  bool finalizing = false;
};

GcState& gc() {
  static GcState state;
  return state;
}

inline bool is_aligned_payload(const void* payload) {
  return (reinterpret_cast<uintptr_t>(payload) % alignof(LxObjHeader)) == 0;
}

inline LxObjHeader* header_from_payload(void* payload) {
  if (!payload || !is_aligned_payload(payload)) return nullptr;
  auto* hdr = reinterpret_cast<LxObjHeader*>(
      reinterpret_cast<uint8_t*>(payload) - sizeof(LxObjHeader));
  if (hdr->magic != LX_GC_MAGIC) return nullptr;
  return hdr;
}

inline void* payload_from_header(LxObjHeader* hdr) {
  return reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(hdr) +
                                  sizeof(LxObjHeader));
}

inline size_t clamp_threshold(size_t bytes) {
  return bytes < LX_GC_MIN_THRESHOLD ? LX_GC_MIN_THRESHOLD : bytes;
}

void drain_mark_stack(GcState& state) {
  while (!state.mark_stack.empty()) {
    LxObjHeader* hdr = state.mark_stack.back();
    state.mark_stack.pop_back();
    if (hdr && hdr->magic == LX_GC_MAGIC && hdr->trace_fn) {
      hdr->trace_fn(payload_from_header(hdr));
    }
  }
}

void run_finalizers_and_free(GcState& state, LxObjHeader* garbage) {
  if (!garbage) return;
  const bool prev_finalizing = state.finalizing;
  state.finalizing = true;

  LxObjHeader* cur = garbage;
  while (cur != nullptr) {
    LxObjHeader* next = cur->next;
    cur->next = nullptr;
    if (cur->finalizer_fn) {
      cur->finalizer_fn(payload_from_header(cur));
    }
    // Poison header tag before free so accidental stale marks are ignored.
    cur->magic = 0;
    std::free(cur);
    cur = next;
  }

  state.finalizing = prev_finalizing;
}

LxObjHeader* unlink_unreachable(GcState& state, size_t& freed_now) {
  LxObjHeader* garbage = nullptr;
  LxObjHeader** cursor = &state.head;
  freed_now = 0;

  while (*cursor != nullptr) {
    LxObjHeader* obj = *cursor;
    if (!obj->marked) {
      *cursor = obj->next;
      obj->next = garbage;
      garbage = obj;

      const size_t total_size = sizeof(LxObjHeader) + obj->payload_size;
      state.bytes_allocated =
          state.bytes_allocated >= total_size ? (state.bytes_allocated - total_size) : 0;
      if (state.live_objects > 0) state.live_objects--;
      state.total_freed++;
      freed_now++;
    } else {
      obj->marked = 0;
      cursor = &obj->next;
    }
  }

  return garbage;
}

void reset_counters(GcState& state) {
  state.head = nullptr;
  state.live_objects = 0;
  state.bytes_allocated = 0;
  state.peak_objects = 0;
  state.peak_bytes = 0;
  state.total_allocated = 0;
  state.user_min_threshold = LX_GC_DEFAULT_THRESHOLD;
  state.next_gc_threshold = LX_GC_DEFAULT_THRESHOLD;
  state.total_collections = 0;
  state.total_freed = 0;
  state.last_freed = 0;
  state.last_pause_us = 0;
  state.paused = false;
  state.collecting = false;
  state.finalizing = false;
}

} // namespace

extern "C" {

void lx_gc_init(void) {
  GcState& state = gc();
  if (state.initialized) return;
  reset_counters(state);
  state.root_stack.reserve(256);
  state.global_roots.reserve(64);
  state.mark_stack.reserve(256);
  state.initialized = true;
}

void lx_gc_shutdown(void) {
  GcState& state = gc();
  LxObjHeader* all_objs = state.head;
  state.head = nullptr;
  state.live_objects = 0;
  state.bytes_allocated = 0;
  state.root_stack.clear();
  state.global_roots.clear();
  state.mark_stack.clear();

  run_finalizers_and_free(state, all_objs);

  reset_counters(state);
  state.root_stack.shrink_to_fit();
  state.global_roots.shrink_to_fit();
  state.mark_stack.shrink_to_fit();
  state.initialized = false;
}

void lx_gc_push_root(void** slot) {
  if (!gc().initialized) lx_gc_init();
  gc().root_stack.push_back(slot);
}

void lx_gc_pop_roots(size_t count) {
  auto& stack = gc().root_stack;
  if (count >= stack.size()) {
    stack.clear();
  } else {
    stack.resize(stack.size() - count);
  }
}

void lx_gc_register_global_root(void** slot) {
  if (!slot) return;
  GcState& state = gc();
  if (!state.initialized) lx_gc_init();
  if (std::find(state.global_roots.begin(), state.global_roots.end(), slot) !=
      state.global_roots.end()) {
    return;
  }
  state.global_roots.push_back(slot);
}

void lx_gc_clear_roots(void) {
  GcState& state = gc();
  state.root_stack.clear();
  state.global_roots.clear();
}

void lx_gc_mark(void* payload) {
  LxObjHeader* hdr = header_from_payload(payload);
  if (!hdr || hdr->marked) return;
  hdr->marked = 1;

  GcState& state = gc();
  if (state.collecting) {
    state.mark_stack.push_back(hdr);
    return;
  }

  // Fallback for direct lx_gc_mark() calls outside lx_gc_collect()
  state.mark_stack.push_back(hdr);
  drain_mark_stack(state);
}

void lx_gc_collect(void) {
  GcState& state = gc();
  if (!state.initialized || state.collecting || state.finalizing) return;

  const auto t0 = std::chrono::steady_clock::now();
  state.collecting = true;
  state.mark_stack.clear();

  // 1. Seed iterative mark worklist from shadow-stack roots
  for (void** slot : state.root_stack) {
    if (slot && *slot) {
      lx_gc_mark(*slot);
    }
  }

  // 2. Seed iterative mark worklist from global roots
  for (void** slot : state.global_roots) {
    if (slot && *slot) {
      lx_gc_mark(*slot);
    }
  }

  // 3. Iteratively trace reachable graph (safe for arbitrarily deep structures)
  drain_mark_stack(state);

  // 4. Unlink unreachable objects and update accounting BEFORE running finalizers
  size_t freed_now = 0;
  LxObjHeader* garbage = unlink_unreachable(state, freed_now);

  state.total_collections++;
  state.last_freed = freed_now;

  // Adaptive threshold with overflow protection, honoring user minimum
  const size_t max_sz = std::numeric_limits<size_t>::max();
  const size_t doubled = state.bytes_allocated > (max_sz / 2)
                             ? max_sz
                             : (state.bytes_allocated * 2);
  state.next_gc_threshold =
      doubled > state.user_min_threshold ? doubled : state.user_min_threshold;

  state.collecting = false;

  // 5. Run finalizers & free memory (safe if finalizers inspect stats or allocate)
  run_finalizers_and_free(state, garbage);

  const auto t1 = std::chrono::steady_clock::now();
  state.last_pause_us = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

void lx_gc_pause(void) {
  GcState& state = gc();
  if (!state.initialized) lx_gc_init();
  state.paused = true;
}

void lx_gc_resume(void) {
  GcState& state = gc();
  if (!state.initialized) return;
  state.paused = false;
  if (!state.collecting && !state.finalizing &&
      state.bytes_allocated >= state.next_gc_threshold) {
    lx_gc_collect();
  }
}

uint8_t lx_gc_is_paused(void) {
  return gc().paused ? 1 : 0;
}

void lx_gc_set_threshold(size_t bytes) {
  GcState& state = gc();
  if (!state.initialized) lx_gc_init();
  const size_t clamped = clamp_threshold(bytes);
  state.user_min_threshold = clamped;
  state.next_gc_threshold = clamped;
}

void* lx_gc_alloc(size_t payload_size, uint8_t kind, uint16_t field_count,
                  LxTraceFn trace_fn, LxFinalizerFn finalizer_fn) {
  GcState& state = gc();
  if (!state.initialized) lx_gc_init();

  const size_t max_sz = std::numeric_limits<size_t>::max();
  if (payload_size > max_sz - sizeof(LxObjHeader)) {
    std::fprintf(stderr, "[Lityx GC] Allocation size overflow (%zu bytes)\n",
                 payload_size);
    std::exit(1);
  }

  const size_t total_size = sizeof(LxObjHeader) + payload_size;
  if (!state.paused && !state.collecting && !state.finalizing) {
    if (total_size > state.next_gc_threshold ||
        state.bytes_allocated > state.next_gc_threshold - total_size) {
      lx_gc_collect();
    }
  }

  LxObjHeader* hdr = static_cast<LxObjHeader*>(std::calloc(1, total_size));
  if (!hdr) {
    if (!state.collecting && !state.finalizing) {
      lx_gc_collect();
    }
    hdr = static_cast<LxObjHeader*>(std::calloc(1, total_size));
    if (!hdr) {
      std::fprintf(stderr, "[Lityx GC] Out of memory allocating %zu bytes\n",
                   total_size);
      std::exit(1);
    }
  }

  hdr->magic = LX_GC_MAGIC;
  hdr->marked = 0;
  hdr->kind = kind;
  hdr->field_count = field_count;
  hdr->payload_size = payload_size;
  hdr->trace_fn = trace_fn;
  hdr->finalizer_fn = finalizer_fn;
  hdr->next = state.head;
  state.head = hdr;

  state.live_objects++;
  state.total_allocated++;
  state.bytes_allocated += total_size;
  if (state.live_objects > state.peak_objects) state.peak_objects = state.live_objects;
  if (state.bytes_allocated > state.peak_bytes) state.peak_bytes = state.bytes_allocated;

  return payload_from_header(hdr);
}

LxGcStats lx_gc_get_stats(void) {
  GcState& state = gc();
  LxGcStats stats{};
  stats.live_objects = state.live_objects;
  stats.bytes_allocated = state.bytes_allocated;
  stats.next_gc_threshold = state.next_gc_threshold;
  stats.total_collections = state.total_collections;
  stats.total_freed = state.total_freed;
  stats.peak_objects = state.peak_objects;
  stats.peak_bytes = state.peak_bytes;
  stats.total_allocated = state.total_allocated;
  stats.last_freed = state.last_freed;
  stats.last_pause_us = state.last_pause_us;
  stats.paused = state.paused ? 1 : 0;
  return stats;
}

size_t lx_gc_format_stats(char* buf, size_t buf_size) {
  LxGcStats s = lx_gc_get_stats();
  int written = std::snprintf(
      buf, buf_size,
      "[Lityx GC] live=%zu bytes=%zu peak=%zu threshold=%zu collections=%zu freed=%zu pause_us=%llu paused=%s",
      s.live_objects, s.bytes_allocated, s.peak_bytes, s.next_gc_threshold,
      s.total_collections, s.total_freed,
      static_cast<unsigned long long>(s.last_pause_us),
      s.paused ? "true" : "false");
  return written > 0 ? static_cast<size_t>(written) : 0;
}

void lx_gc_print_stats(void) {
  char buf[256];
  lx_gc_format_stats(buf, sizeof(buf));
  std::printf("%s\n", buf);
}

} // extern "C"
