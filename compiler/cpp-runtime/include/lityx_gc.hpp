#ifndef LITYX_GC_HPP
#define LITYX_GC_HPP

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Magic tag stored in every valid GC object header ("LXGC")
#define LX_GC_MAGIC 0x4C584743u
// Minimum configurable auto-collection threshold (64 KB)
#define LX_GC_MIN_THRESHOLD (64u * 1024u)
// Default initial auto-collection threshold (4 MB, friendly for 60 FPS loops)
#define LX_GC_DEFAULT_THRESHOLD (4u * 1024u * 1024u)

typedef enum : uint8_t {
  LX_OBJ_STRING = 1,
  LX_OBJ_ARRAY = 2,
  LX_OBJ_INSTANCE = 3,
  LX_OBJ_MAP = 4,
  LX_OBJ_DYN = 5
} LxObjKind;

typedef void (*LxTraceFn)(void* payload);
typedef void (*LxFinalizerFn)(void* payload);

typedef struct alignas(16) LxObjHeader {
  uint32_t magic;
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
  size_t peak_objects;
  size_t peak_bytes;
  size_t total_allocated;
  size_t last_freed;
  uint64_t last_pause_us;
  uint8_t paused;
} LxGcStats;

// Initialize / shutdown GC state
void lx_gc_init(void);
void lx_gc_shutdown(void);

// Shadow-stack root management for LLVM-emitted stack frames
void lx_gc_push_root(void** slot);
void lx_gc_pop_roots(size_t count);

// Static global root registration (deduplicated; e.g., module constants)
void lx_gc_register_global_root(void** slot);
void lx_gc_clear_roots(void);

// Allocate a GC-managed object; returns pointer to zero-initialized, 16-byte-aligned payload
void* lx_gc_alloc(size_t payload_size, uint8_t kind, uint16_t field_count,
                  LxTraceFn trace_fn, LxFinalizerFn finalizer_fn);

// Mark a payload pointer during tracing (iterative worklist, safe for deep graphs)
void lx_gc_mark(void* payload);

// Trigger an immediate mark-and-sweep cycle (works even while auto-GC is paused)
void lx_gc_collect(void);

// Pause / resume automatic threshold-based collections (e.g., during a game frame)
void lx_gc_pause(void);
void lx_gc_resume(void);
uint8_t lx_gc_is_paused(void);

// Configure minimum auto-collection threshold (clamped to LX_GC_MIN_THRESHOLD)
void lx_gc_set_threshold(size_t bytes);

// Inspect current GC telemetry
LxGcStats lx_gc_get_stats(void);

// Format a concise one-line GC summary into buf (returns required length excluding NUL)
size_t lx_gc_format_stats(char* buf, size_t buf_size);

// Print a short GC summary (callable from Lityx `gc.stats()`)
void lx_gc_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif // LITYX_GC_HPP
