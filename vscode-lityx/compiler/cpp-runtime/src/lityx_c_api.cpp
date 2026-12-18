#ifndef LITYX_BUILD_SHARED
#define LITYX_BUILD_SHARED
#endif

#include "lityx_c_api.h"
#include "lityx_runtime.hpp"
#include "lityx_gc.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
std::atomic<int> g_c_init_count{0};
thread_local std::string g_last_err;
thread_local std::string g_scratch_str;

inline const char* store_scratch(const LxString* s) {
  if (!s || s->length <= 0) {
    g_scratch_str.clear();
    return "";
  }
  g_scratch_str.assign(s->data, static_cast<size_t>(s->length));
  return g_scratch_str.c_str();
}

inline int64_t f64_to_bits(double v) {
  int64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v), "double must be 64-bit");
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline double bits_to_f64(int64_t bits) {
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}
} // namespace

extern "C" {

LX_API uint32_t LX_CALL lx_c_abi_version(void) {
  return static_cast<uint32_t>(LX_ABI_VERSION);
}

LX_API const char* LX_CALL lx_c_version_str(void) {
  return "1.2.0-ligame3d-ultra";
}

LX_API int32_t LX_CALL lx_c_init(void) {
  if (g_c_init_count.fetch_add(1) == 0) {
    lx_rt_init();
  }
  g_last_err.clear();
  return 0;
}

LX_API void LX_CALL lx_c_shutdown(void) {
  int prev = g_c_init_count.load();
  while (prev > 0 && !g_c_init_count.compare_exchange_weak(prev, prev - 1)) {}
  if (prev == 1) {
    lx_rt_shutdown();
  }
}

LX_API int32_t LX_CALL lx_c_is_initialized(void) {
  return g_c_init_count.load() > 0 ? 1 : 0;
}

LX_API int64_t LX_CALL lx_c_gc_live_count(void) {
  return lx_gc_live_count();
}

LX_API int64_t LX_CALL lx_c_gc_bytes(void) {
  return lx_gc_bytes();
}

LX_API void LX_CALL lx_c_gc_collect(void) {
  lx_gc_collect();
}

LX_API const char* LX_CALL lx_c_last_error(void) {
  return g_last_err.c_str();
}

LX_API void LX_CALL lx_c_clear_error(void) {
  g_last_err.clear();
}

LX_API void LX_CALL lx_c_set_error(const char* msg) {
  g_last_err = msg ? msg : "";
}

LX_API LxString* LX_CALL lx_c_str_new(const char* utf8) {
  return lx_str_from_cstr(utf8 ? utf8 : "");
}

LX_API const char* LX_CALL lx_c_str_data(const LxString* s) {
  return store_scratch(s);
}

LX_API int64_t LX_CALL lx_c_str_len(const LxString* s) {
  return lx_str_len(s);
}

LX_API char* LX_CALL lx_c_str_dup(const LxString* s) {
  int64_t n = (s && s->length > 0) ? s->length : 0;
  char* buf = static_cast<char*>(std::malloc(static_cast<size_t>(n) + 1));
  if (!buf) return nullptr;
  if (n > 0) std::memcpy(buf, s->data, static_cast<size_t>(n));
  buf[n] = '\0';
  return buf;
}

LX_API void LX_CALL lx_c_free_buf(void* ptr) {
  std::free(ptr);
}

LX_API LxDyn* LX_CALL lx_c_dyn_null(void) { return lx_dyn_null(); }
LX_API LxDyn* LX_CALL lx_c_dyn_int(int64_t v) { return lx_dyn_int(v); }
LX_API LxDyn* LX_CALL lx_c_dyn_float(double v) { return lx_dyn_float(v); }
LX_API LxDyn* LX_CALL lx_c_dyn_bool(uint8_t v) { return lx_dyn_bool(v ? 1 : 0); }
LX_API LxDyn* LX_CALL lx_c_dyn_str(const char* utf8) {
  return lx_dyn_ptr(lx_str_from_cstr(utf8 ? utf8 : ""));
}

LX_API uint8_t LX_CALL lx_c_dyn_tag(const LxDyn* d) {
  return d ? d->tag : static_cast<uint8_t>(LX_C_TYPE_NULL);
}

LX_API int64_t LX_CALL lx_c_dyn_as_int(const LxDyn* d) {
  return lx_dyn_to_i64(d);
}

LX_API double LX_CALL lx_c_dyn_as_float(const LxDyn* d) {
  return lx_dyn_to_double(d);
}

LX_API uint8_t LX_CALL lx_c_dyn_as_bool(const LxDyn* d) {
  return lx_dyn_to_bool(d);
}

LX_API const char* LX_CALL lx_c_dyn_as_cstr(const LxDyn* d) {
  return store_scratch(lx_dyn_to_str(d));
}

LX_API LxArray* LX_CALL lx_c_array_new(int64_t cap, uint8_t elem_is_ptr) {
  return lx_array_new(cap > 0 ? cap : 8, elem_is_ptr ? 1 : 0);
}

LX_API int64_t LX_CALL lx_c_array_len(const LxArray* arr) {
  return lx_array_len(arr);
}

LX_API void LX_CALL lx_c_array_push_i64(LxArray* arr, int64_t v) {
  if (!arr) { g_last_err = "lx_c_array_push_i64: null array"; return; }
  lx_array_push(arr, v);
}

LX_API int64_t LX_CALL lx_c_array_get_i64(const LxArray* arr, int64_t idx) {
  if (!arr || idx < 0 || idx >= arr->length) { g_last_err = "lx_c_array_get_i64: index out of bounds"; return 0; }
  return lx_array_get(arr, idx);
}

LX_API void LX_CALL lx_c_array_set_i64(LxArray* arr, int64_t idx, int64_t v) {
  if (!arr || idx < 0 || idx >= arr->length) { g_last_err = "lx_c_array_set_i64: index out of bounds"; return; }
  lx_array_set(arr, idx, v);
}

LX_API void LX_CALL lx_c_array_push_f64(LxArray* arr, double v) {
  if (!arr) { g_last_err = "lx_c_array_push_f64: null array"; return; }
  lx_array_push(arr, f64_to_bits(v));
}

LX_API double LX_CALL lx_c_array_get_f64(const LxArray* arr, int64_t idx) {
  if (!arr || idx < 0 || idx >= arr->length) { g_last_err = "lx_c_array_get_f64: index out of bounds"; return 0.0; }
  return bits_to_f64(lx_array_get(arr, idx));
}

LX_API LxMap* LX_CALL lx_c_map_new(int64_t cap) {
  return lx_map_new(cap > 0 ? cap : 8);
}

LX_API int64_t LX_CALL lx_c_map_len(const LxMap* m) {
  return lx_map_len(m);
}

LX_API void LX_CALL lx_c_map_set_i64(LxMap* m, const char* key, int64_t v) {
  if (!m || !key) { g_last_err = "lx_c_map_set_i64: null argument"; return; }
  lx_map_set(m, lx_str_from_cstr(key), lx_dyn_int(v));
}

LX_API void LX_CALL lx_c_map_set_f64(LxMap* m, const char* key, double v) {
  if (!m || !key) { g_last_err = "lx_c_map_set_f64: null argument"; return; }
  lx_map_set(m, lx_str_from_cstr(key), lx_dyn_float(v));
}

LX_API void LX_CALL lx_c_map_set_str(LxMap* m, const char* key, const char* v) {
  if (!m || !key) { g_last_err = "lx_c_map_set_str: null argument"; return; }
  lx_map_set(m, lx_str_from_cstr(key), lx_dyn_ptr(lx_str_from_cstr(v ? v : "")));
}

LX_API LxDyn* LX_CALL lx_c_map_get(const LxMap* m, const char* key) {
  if (!m || !key) return lx_dyn_null();
  return lx_map_get(m, lx_str_from_cstr(key));
}

LX_API uint8_t LX_CALL lx_c_map_has(const LxMap* m, const char* key) {
  if (!m || !key) return 0;
  return lx_map_has(m, lx_str_from_cstr(key));
}

LX_API const char* LX_CALL lx_c_json_validate_and_format(const char* json_utf8) {
  if (!json_utf8) { g_last_err = "null json input"; return ""; }
  LxString* in = lx_str_from_cstr(json_utf8);
  if (!lx_json_valid(in)) {
    g_last_err = "invalid JSON syntax";
    return "";
  }
  LxDyn* val = lx_json_parse(in);
  return store_scratch(lx_json_pretty_dyn(val));
}

LX_API const char* LX_CALL lx_c_sha256_hex(const char* utf8) {
  LxString* in = lx_str_from_cstr(utf8 ? utf8 : "");
  return store_scratch(lx_crypto_sha256(in));
}

} // extern "C"
