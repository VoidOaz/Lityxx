/*
 * Lityx C ABI Interoperability Header (lityx_c_api.h)
 *
 * Cross-platform stable C ABI for embedding Lityx libraries in:
 *   C, C++, Rust, C# (P/Invoke), Python (ctypes/cffi), Go (cgo), Zig, etc.
 *
 * ABI Version: 1.2.0
 */
#ifndef LITYX_C_API_H
#define LITYX_C_API_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(LITYX_BUILD_SHARED) || defined(LITYX_EXPORTS)
    #define LX_API __declspec(dllexport)
  #elif defined(LITYX_USE_SHARED)
    #define LX_API __declspec(dllimport)
  #else
    #define LX_API
  #endif
  #define LX_CALL __cdecl
#else
  #if defined(__GNUC__) && __GNUC__ >= 4
    #define LX_API __attribute__((visibility("default")))
  #else
    #define LX_API
  #endif
  #define LX_CALL
#endif

#define LX_ABI_VERSION_MAJOR 1
#define LX_ABI_VERSION_MINOR 2
#define LX_ABI_VERSION_PATCH 0
#define LX_ABI_VERSION ((LX_ABI_VERSION_MAJOR << 16) | (LX_ABI_VERSION_MINOR << 8) | LX_ABI_VERSION_PATCH)

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque GC-managed object handles */
typedef struct LxString LxString;
typedef struct LxArray  LxArray;
typedef struct LxMap    LxMap;
typedef struct LxDyn    LxDyn;

typedef enum LxCApiTypeTag {
  LX_C_TYPE_NULL  = 0,
  LX_C_TYPE_INT   = 1,
  LX_C_TYPE_FLOAT = 2,
  LX_C_TYPE_BOOL  = 3,
  LX_C_TYPE_STR   = 4,
  LX_C_TYPE_ARRAY = 5,
  LX_C_TYPE_MAP   = 6
} LxCApiTypeTag;

/* ---- Runtime lifecycle & ABI metadata ---- */
LX_API uint32_t    LX_CALL lx_c_abi_version(void);
LX_API const char* LX_CALL lx_c_version_str(void);
LX_API int32_t     LX_CALL lx_c_init(void);
LX_API void        LX_CALL lx_c_shutdown(void);
LX_API int32_t     LX_CALL lx_c_is_initialized(void);

/* ---- GC & memory diagnostics ---- */
LX_API int64_t LX_CALL lx_c_gc_live_count(void);
LX_API int64_t LX_CALL lx_c_gc_bytes(void);
LX_API void    LX_CALL lx_c_gc_collect(void);

/* ---- Error handling (thread-local) ---- */
LX_API const char* LX_CALL lx_c_last_error(void);
LX_API void        LX_CALL lx_c_clear_error(void);
LX_API void        LX_CALL lx_c_set_error(const char* msg);

/* ---- String conversion helpers ---- */
LX_API LxString*   LX_CALL lx_c_str_new(const char* utf8);
LX_API const char* LX_CALL lx_c_str_data(const LxString* s);
LX_API int64_t     LX_CALL lx_c_str_len(const LxString* s);
LX_API char*       LX_CALL lx_c_str_dup(const LxString* s);
LX_API void        LX_CALL lx_c_free_buf(void* ptr);

/* ---- Dynamic value boxing / unboxing ---- */
LX_API LxDyn*      LX_CALL lx_c_dyn_null(void);
LX_API LxDyn*      LX_CALL lx_c_dyn_int(int64_t v);
LX_API LxDyn*      LX_CALL lx_c_dyn_float(double v);
LX_API LxDyn*      LX_CALL lx_c_dyn_bool(uint8_t v);
LX_API LxDyn*      LX_CALL lx_c_dyn_str(const char* utf8);
LX_API uint8_t     LX_CALL lx_c_dyn_tag(const LxDyn* d);
LX_API int64_t     LX_CALL lx_c_dyn_as_int(const LxDyn* d);
LX_API double      LX_CALL lx_c_dyn_as_float(const LxDyn* d);
LX_API uint8_t     LX_CALL lx_c_dyn_as_bool(const LxDyn* d);
LX_API const char* LX_CALL lx_c_dyn_as_cstr(const LxDyn* d);

/* ---- GC-managed Array interop ---- */
LX_API LxArray* LX_CALL lx_c_array_new(int64_t cap, uint8_t elem_is_ptr);
LX_API int64_t  LX_CALL lx_c_array_len(const LxArray* arr);
LX_API void     LX_CALL lx_c_array_push_i64(LxArray* arr, int64_t v);
LX_API int64_t  LX_CALL lx_c_array_get_i64(const LxArray* arr, int64_t idx);
LX_API void     LX_CALL lx_c_array_set_i64(LxArray* arr, int64_t idx, int64_t v);
LX_API void     LX_CALL lx_c_array_push_f64(LxArray* arr, double v);
LX_API double   LX_CALL lx_c_array_get_f64(const LxArray* arr, int64_t idx);

/* ---- GC-managed Map interop ---- */
LX_API LxMap*      LX_CALL lx_c_map_new(int64_t cap);
LX_API int64_t     LX_CALL lx_c_map_len(const LxMap* m);
LX_API void        LX_CALL lx_c_map_set_i64(LxMap* m, const char* key, int64_t v);
LX_API void        LX_CALL lx_c_map_set_f64(LxMap* m, const char* key, double v);
LX_API void        LX_CALL lx_c_map_set_str(LxMap* m, const char* key, const char* v);
LX_API LxDyn*      LX_CALL lx_c_map_get(const LxMap* m, const char* key);
LX_API uint8_t     LX_CALL lx_c_map_has(const LxMap* m, const char* key);

/* ---- Built-in C ABI compute & JSON helpers ---- */
LX_API const char* LX_CALL lx_c_json_validate_and_format(const char* json_utf8);
LX_API const char* LX_CALL lx_c_sha256_hex(const char* utf8);

#ifdef __cplusplus
}
#endif

#endif /* LITYX_C_API_H */
