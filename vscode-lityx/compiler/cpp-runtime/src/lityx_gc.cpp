#include "lityx_gc.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct GcState {
  LxObjHeader* head = nullptr;
  std::vector<void**> root_stack;
  std::vector<void**> global_roots;
  size_t live_objects = 0;
  size_t bytes_allocated = 0;
  size_t next_gc_threshold = 4 * 1024 * 1024; // 4 MB initial threshold (safe for 60 FPS loops)
  size_t total_collections = 0;
  size_t total_freed = 0;
  bool initialized = false;
  bool collecting = false;
};

GcState& gc() {
  static GcState state;
  return state;
}

inline LxObjHeader* header_from_payload(void* payload) {
  if (!payload) return nullptr;
  return reinterpret_cast<LxObjHeader*>(
      reinterpret_cast<uint8_t*>(payload) - sizeof(LxObjHeader));
}

inline void* payload_from_header(LxObjHeader* hdr) {
  return reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(hdr) +
                                  sizeof(LxObjHeader));
}

void sweep_objects() {
  GcState& state = gc();
  LxObjHeader** cursor = &state.head;
  while (*cursor != nullptr) {
    LxObjHeader* obj = *cursor;
    if (!obj->marked) {
      *cursor = obj->next;
      void* payload = payload_from_header(obj);
      if (obj->finalizer_fn) {
        obj->finalizer_fn(payload);
      }
      state.bytes_allocated -= (sizeof(LxObjHeader) + obj->payload_size);
      state.live_objects--;
      state.total_freed++;
      std::free(obj);
    } else {
      obj->marked = 0;
      cursor = &obj->next;
    }
  }
}

} // namespace

extern "C" {

void lx_gc_init(void) {
  GcState& state = gc();
  if (state.initialized) return;
  state.head = nullptr;
  state.root_stack.reserve(256);
  state.global_roots.reserve(64);
  state.live_objects = 0;
  state.bytes_allocated = 0;
  state.next_gc_threshold = 4 * 1024 * 1024;
  state.total_collections = 0;
  state.total_freed = 0;
  state.initialized = true;
}

void lx_gc_shutdown(void) {
  GcState& state = gc();
  LxObjHeader* cur = state.head;
  while (cur != nullptr) {
    LxObjHeader* next = cur->next;
    if (cur->finalizer_fn) {
      cur->finalizer_fn(payload_from_header(cur));
    }
    std::free(cur);
    cur = next;
  }
  state.head = nullptr;
  state.root_stack.clear();
  state.global_roots.clear();
  state.live_objects = 0;
  state.bytes_allocated = 0;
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
  if (!gc().initialized) lx_gc_init();
  gc().global_roots.push_back(slot);
}

void lx_gc_mark(void* payload) {
  if (!payload) return;
  LxObjHeader* hdr = header_from_payload(payload);
  if (hdr->marked) return;
  hdr->marked = 1;
  if (hdr->trace_fn) {
    hdr->trace_fn(payload);
  }
}

void lx_gc_collect(void) {
  GcState& state = gc();
  if (!state.initialized || state.collecting) return;
  state.collecting = true;

  // Mark stack shadow roots
  for (void** slot : state.root_stack) {
    if (slot && *slot) {
      lx_gc_mark(*slot);
    }
  }

  // Mark global roots
  for (void** slot : state.global_roots) {
    if (slot && *slot) {
      lx_gc_mark(*slot);
    }
  }

  sweep_objects();

  state.total_collections++;
  const size_t min_threshold = 4 * 1024 * 1024;
  size_t doubled = state.bytes_allocated * 2;
  state.next_gc_threshold = doubled > min_threshold ? doubled : min_threshold;
  state.collecting = false;
}

void* lx_gc_alloc(size_t payload_size, uint8_t kind, uint16_t field_count,
                  LxTraceFn trace_fn, LxFinalizerFn finalizer_fn) {
  GcState& state = gc();
  if (!state.initialized) lx_gc_init();

  size_t total_size = sizeof(LxObjHeader) + payload_size;
  if (state.bytes_allocated + total_size > state.next_gc_threshold) {
    lx_gc_collect();
  }

  LxObjHeader* hdr = static_cast<LxObjHeader*>(std::calloc(1, total_size));
  if (!hdr) {
    lx_gc_collect();
    hdr = static_cast<LxObjHeader*>(std::calloc(1, total_size));
    if (!hdr) {
      std::fprintf(stderr, "[Lityx GC] Out of memory allocating %zu bytes\n",
                   total_size);
      std::exit(1);
    }
  }

  hdr->marked = 0;
  hdr->kind = kind;
  hdr->field_count = field_count;
  hdr->payload_size = payload_size;
  hdr->trace_fn = trace_fn;
  hdr->finalizer_fn = finalizer_fn;
  hdr->next = state.head;
  state.head = hdr;

  state.live_objects++;
  state.bytes_allocated += total_size;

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
  return stats;
}

void lx_gc_print_stats(void) {
  LxGcStats s = lx_gc_get_stats();
  std::printf("[Lityx GC] live=%zu bytes=%zu threshold=%zu collections=%zu freed=%zu\n",
              s.live_objects, s.bytes_allocated, s.next_gc_threshold,
              s.total_collections, s.total_freed);
}

} // extern "C"
