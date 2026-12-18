#ifndef LITYX_GC_HPP
#define LITYX_GC_HPP

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum : uint8_t {
  LX_OBJ_STRING = 1,
  LX_OBJ_ARRAY = 2,
  LX_OBJ_INSTANCE = 3,
  LX_OBJ_MAP = 4,
  LX_OBJ_DYN = 5
} LxObjKind;

typedef void (*LxTraceFn)(void* payload);
typedef void (*LxFinalizerFn)(void* payload);

typedef struct LxObjHeader {
  uint8_t marked;
  uint8_t kind;
  uint16_t field_count;
  size_t payload_size;
  struct LxObjHeader* next;
  LxTraceFn trace_fn;
  LxFinalizerFn finalizer_fn;
} LxObjHeader;

typedef struct LxGcStats {
  size_t live_objects;
  size_t bytes_allocated;
  size_t next_gc_threshold;
  size_t total_collections;
  size_t total_freed;
} LxGcStats;

// Initialize / shutdown GC state
void lx_gc_init(void);
void lx_gc_shutdown(void);

// Shadow-stack root management for LLVM-emitted stack frames
void lx_gc_push_root(void** slot);
void lx_gc_pop_roots(size_t count);

// Static global root registration (e.g., module constants)
void lx_gc_register_global_root(void** slot);

// Allocate a GC-managed object; returns pointer to zero-initialized payload
void* lx_gc_alloc(size_t payload_size, uint8_t kind, uint16_t field_count,
                  LxTraceFn trace_fn, LxFinalizerFn finalizer_fn);

// Mark a payload pointer during tracing
void lx_gc_mark(void* payload);

// Trigger an immediate mark-and-sweep cycle
void lx_gc_collect(void);

// Inspect current GC telemetry
LxGcStats lx_gc_get_stats(void);

// Print a short GC summary (callable from Lityx `gc.stats()`)
void lx_gc_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif // LITYX_GC_HPP
