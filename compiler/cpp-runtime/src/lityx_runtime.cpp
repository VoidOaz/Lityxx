#include "lityx_runtime.hpp"
#include "lityx_gc.hpp"
#include "lityx_utf8.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::mt19937_64& rng() {
  static std::mt19937_64 gen(
      static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  return gen;
}

void trace_array(void* payload) {
  auto* arr = static_cast<LxArray*>(payload);
  if (!arr->elem_is_ptr || !arr->items) return;
  for (int64_t i = 0; i < arr->length; ++i) {
    void* elem = reinterpret_cast<void*>(static_cast<intptr_t>(arr->items[i]));
    if (elem) {
      lx_gc_mark(elem);
    }
  }
}

void finalize_array(void* payload) {
  auto* arr = static_cast<LxArray*>(payload);
  if (arr->items) {
    std::free(arr->items);
    arr->items = nullptr;
  }
}

void trace_map(void* payload) {
  auto* m = static_cast<LxMap*>(payload);
  if (!m->entries) return;
  for (int64_t i = 0; i < m->length; ++i) {
    if (m->entries[i].key) lx_gc_mark(m->entries[i].key);
    if (m->entries[i].val) lx_gc_mark(m->entries[i].val);
  }
}

void finalize_map(void* payload) {
  auto* m = static_cast<LxMap*>(payload);
  if (m->entries) {
    std::free(m->entries);
    m->entries = nullptr;
  }
}

void trace_dyn(void* payload) {
  auto* d = static_cast<LxDyn*>(payload);
  if (d->tag >= LX_DYN_STR && d->raw != 0) {
    void* ptr = reinterpret_cast<void*>(static_cast<intptr_t>(d->raw));
    if (ptr) lx_gc_mark(ptr);
  }
}

void trace_instance(void* payload) {
  auto* inst = static_cast<LxInstance*>(payload);
  for (uint16_t i = 0; i < inst->field_count && i < 64; ++i) {
    if ((inst->ptr_mask >> i) & 1ULL) {
      void* child =
          reinterpret_cast<void*>(static_cast<intptr_t>(inst->fields[i]));
      if (child) {
        lx_gc_mark(child);
      }
    }
  }
}

} // namespace

extern "C" {

void lx_rt_init(void) {
  lx_utf8::enable_utf8_console();
  lx_gc_init();
}

void lx_rt_shutdown(void) { lx_gc_shutdown(); }

void lx_print_str(const LxString* s) {
  if (!s) {
    std::printf("null\n");
    return;
  }
  std::fwrite(s->data, 1, static_cast<size_t>(s->length), stdout);
  std::putchar('\n');
}

void lx_print_cstr(const char* s) {
  if (!s) {
    std::printf("null\n");
    return;
  }
  std::printf("%s\n", s);
}

void lx_print_int(int64_t v) { std::printf("%lld\n", static_cast<long long>(v)); }

void lx_print_float(double v) { std::printf("%g\n", v); }

void lx_print_bool(uint8_t v) { std::printf("%s\n", v ? "true" : "false"); }

void lx_print_dyn(const LxDyn* d) {
  LxString* s = lx_dyn_to_str(d);
  lx_print_str(s);
}

void lx_println_empty(void) { std::putchar('\n'); }

LxString* lx_input_line(void) {
  char buf[4096];
  if (!std::fgets(buf, sizeof(buf), stdin)) {
    return lx_str_from_cstr("");
  }
  size_t len = std::strlen(buf);
  while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
    buf[--len] = '\0';
  }
  return lx_str_from_cstr(buf);
}

LxString* lx_io_input_prompt(const LxString* prompt) {
  if (prompt && prompt->length > 0) {
    std::fwrite(prompt->data, 1, static_cast<size_t>(prompt->length), stdout);
    std::fflush(stdout);
  }
  return lx_input_line();
}

LxString* lx_io_read_file(const LxString* path) {
  if (!path) return lx_str_from_cstr("");
  std::string p(path->data, static_cast<size_t>(path->length));
#ifdef _WIN32
  std::ifstream ifs(lx_utf8::utf8_to_wide(p), std::ios::binary);
#else
  std::ifstream ifs(p, std::ios::binary);
#endif
  if (!ifs) return lx_str_from_cstr("");
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string content = oss.str();
  return lx_str_from_bytes(content.data(), static_cast<int64_t>(content.size()));
}

uint8_t lx_io_write_file(const LxString* path, const LxString* content) {
  if (!path) return 0;
  std::string p(path->data, static_cast<size_t>(path->length));
#ifdef _WIN32
  std::ofstream ofs(lx_utf8::utf8_to_wide(p), std::ios::binary);
#else
  std::ofstream ofs(p, std::ios::binary);
#endif
  if (!ofs) return 0;
  if (content && content->length > 0) {
    ofs.write(content->data, content->length);
  }
  return ofs.good() ? 1 : 0;
}

uint8_t lx_io_exists(const LxString* path) {
  if (!path) return 0;
  std::string p(path->data, static_cast<size_t>(path->length));
#ifdef _WIN32
  std::ifstream ifs(lx_utf8::utf8_to_wide(p));
#else
  std::ifstream ifs(p);
#endif
  return ifs.good() ? 1 : 0;
}

// ---- Dynamic boxed values ----
LxDyn* lx_dyn_null(void) {
  auto* d = static_cast<LxDyn*>(
      lx_gc_alloc(sizeof(LxDyn), LX_OBJ_DYN, 0, trace_dyn, nullptr));
  d->tag = LX_DYN_NULL;
  d->raw = 0;
  return d;
}

LxDyn* lx_dyn_int(int64_t v) {
  auto* d = static_cast<LxDyn*>(
      lx_gc_alloc(sizeof(LxDyn), LX_OBJ_DYN, 0, trace_dyn, nullptr));
  d->tag = LX_DYN_INT;
  d->raw = v;
  return d;
}

LxDyn* lx_dyn_float(double v) {
  auto* d = static_cast<LxDyn*>(
      lx_gc_alloc(sizeof(LxDyn), LX_OBJ_DYN, 0, trace_dyn, nullptr));
  d->tag = LX_DYN_FLOAT;
  int64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(double));
  d->raw = bits;
  return d;
}

LxDyn* lx_dyn_bool(uint8_t v) {
  auto* d = static_cast<LxDyn*>(
      lx_gc_alloc(sizeof(LxDyn), LX_OBJ_DYN, 0, trace_dyn, nullptr));
  d->tag = LX_DYN_BOOL;
  d->raw = v ? 1 : 0;
  return d;
}

LxDyn* lx_dyn_ptr(void* p) {
  if (!p) return lx_dyn_null();
  auto* hdr = reinterpret_cast<LxObjHeader*>(p) - 1;
  auto* d = static_cast<LxDyn*>(
      lx_gc_alloc(sizeof(LxDyn), LX_OBJ_DYN, 0, trace_dyn, nullptr));
  if (hdr->kind == LX_OBJ_STRING) d->tag = LX_DYN_STR;
  else if (hdr->kind == LX_OBJ_ARRAY) d->tag = LX_DYN_ARRAY;
  else if (hdr->kind == LX_OBJ_MAP) d->tag = LX_DYN_MAP;
  else if (hdr->kind == LX_OBJ_DYN) {
    const auto* other = static_cast<const LxDyn*>(p);
    d->tag = other->tag;
    d->raw = other->raw;
    return d;
  } else {
    d->tag = LX_DYN_STR;
  }
  d->raw = static_cast<int64_t>(reinterpret_cast<intptr_t>(p));
  return d;
}

int64_t lx_dyn_to_i64(const LxDyn* d) {
  if (!d) return 0;
  switch (d->tag) {
    case LX_DYN_INT:
    case LX_DYN_BOOL:
      return d->raw;
    case LX_DYN_FLOAT: {
      double fv = 0.0;
      std::memcpy(&fv, &d->raw, sizeof(double));
      return static_cast<int64_t>(fv);
    }
    case LX_DYN_STR: {
      auto* s = reinterpret_cast<const LxString*>(static_cast<intptr_t>(d->raw));
      return lx_str_to_int(s);
    }
    default:
      return 0;
  }
}

double lx_dyn_to_double(const LxDyn* d) {
  if (!d) return 0.0;
  switch (d->tag) {
    case LX_DYN_FLOAT: {
      double fv = 0.0;
      std::memcpy(&fv, &d->raw, sizeof(double));
      return fv;
    }
    case LX_DYN_INT:
    case LX_DYN_BOOL:
      return static_cast<double>(d->raw);
    case LX_DYN_STR: {
      auto* s = reinterpret_cast<const LxString*>(static_cast<intptr_t>(d->raw));
      return lx_str_to_float(s);
    }
    default:
      return 0.0;
  }
}

uint8_t lx_dyn_to_bool(const LxDyn* d) {
  if (!d) return 0;
  switch (d->tag) {
    case LX_DYN_NULL:
      return 0;
    case LX_DYN_INT:
    case LX_DYN_BOOL:
      return d->raw != 0 ? 1 : 0;
    case LX_DYN_FLOAT: {
      double fv = 0.0;
      std::memcpy(&fv, &d->raw, sizeof(double));
      return fv != 0.0 ? 1 : 0;
    }
    case LX_DYN_STR: {
      auto* s = reinterpret_cast<const LxString*>(static_cast<intptr_t>(d->raw));
      return (s && s->length > 0) ? 1 : 0;
    }
    default:
      return d->raw != 0 ? 1 : 0;
  }
}

LxString* lx_dyn_to_str(const LxDyn* d) {
  if (!d) return lx_str_from_cstr("null");
  switch (d->tag) {
    case LX_DYN_NULL:
      return lx_str_from_cstr("null");
    case LX_DYN_INT:
      return lx_int_to_str(d->raw);
    case LX_DYN_FLOAT: {
      double fv = 0.0;
      std::memcpy(&fv, &d->raw, sizeof(double));
      return lx_float_to_str(fv);
    }
    case LX_DYN_BOOL:
      return lx_bool_to_str(d->raw ? 1 : 0);
    case LX_DYN_STR:
      return reinterpret_cast<LxString*>(static_cast<intptr_t>(d->raw));
    case LX_DYN_ARRAY: {
      auto* arr = reinterpret_cast<const LxArray*>(static_cast<intptr_t>(d->raw));
      return lx_array_join(arr, lx_str_from_cstr(", "));
    }
    case LX_DYN_MAP:
      return lx_json_stringify_dyn(d);
    default:
      return lx_str_from_cstr("null");
  }
}

LxDyn* lx_dyn_index_str(const LxDyn* d, const LxString* key) {
  if (!d) return lx_dyn_null();
  if (d->tag == LX_DYN_MAP) {
    auto* m = reinterpret_cast<const LxMap*>(static_cast<intptr_t>(d->raw));
    return lx_map_get(m, key);
  }
  if (d->tag == LX_DYN_ARRAY && key) {
    int64_t idx = lx_str_to_int(key);
    return lx_dyn_index_int(d, idx);
  }
  return lx_dyn_null();
}

LxDyn* lx_dyn_index_int(const LxDyn* d, int64_t idx) {
  if (!d) return lx_dyn_null();
  if (d->tag == LX_DYN_ARRAY) {
    auto* arr = reinterpret_cast<const LxArray*>(static_cast<intptr_t>(d->raw));
    if (!arr || idx < 0 || idx >= arr->length) return lx_dyn_null();
    if (arr->elem_is_ptr) {
      return lx_dyn_ptr(reinterpret_cast<void*>(static_cast<intptr_t>(arr->items[idx])));
    }
    return lx_dyn_int(arr->items[idx]);
  }
  if (d->tag == LX_DYN_MAP) {
    return lx_dyn_index_str(d, lx_int_to_str(idx));
  }
  return lx_dyn_null();
}

int64_t lx_dyn_len(const LxDyn* d) {
  if (!d) return 0;
  if (d->tag == LX_DYN_STR) return lx_str_len(reinterpret_cast<const LxString*>(static_cast<intptr_t>(d->raw)));
  if (d->tag == LX_DYN_ARRAY) return lx_array_len(reinterpret_cast<const LxArray*>(static_cast<intptr_t>(d->raw)));
  if (d->tag == LX_DYN_MAP) return lx_map_len(reinterpret_cast<const LxMap*>(static_cast<intptr_t>(d->raw)));
  return 0;
}

uint8_t lx_dyn_eq(const LxDyn* a, const LxDyn* b) {
  if (a == b) return 1;
  if (!a || !b) return 0;
  if (a->tag == LX_DYN_STR && b->tag == LX_DYN_STR) {
    return lx_str_eq(reinterpret_cast<const LxString*>(static_cast<intptr_t>(a->raw)),
                     reinterpret_cast<const LxString*>(static_cast<intptr_t>(b->raw)));
  }
  if (a->tag != b->tag) return 0;
  return a->raw == b->raw ? 1 : 0;
}

// ---- Strings (UTF-8 & Turkish-aware) ----
LxString* lx_str_from_bytes(const char* data, int64_t len) {
  size_t n = (data && len > 0) ? static_cast<size_t>(len) : 0;
  auto* s = static_cast<LxString*>(
      lx_gc_alloc(sizeof(LxString) + n, LX_OBJ_STRING, 0, nullptr, nullptr));
  s->length = static_cast<int64_t>(n);
  if (n > 0) std::memcpy(s->data, data, n);
  s->data[n] = '\0';
  return s;
}

LxString* lx_str_from_cstr(const char* cstr) {
  if (!cstr) cstr = "";
  return lx_str_from_bytes(cstr, static_cast<int64_t>(std::strlen(cstr)));
}

LxString* lx_str_concat(const LxString* a, const LxString* b) {
  const char* sa = a ? a->data : "";
  const char* sb = b ? b->data : "";
  size_t la = a ? static_cast<size_t>(a->length) : 0;
  size_t lb = b ? static_cast<size_t>(b->length) : 0;
  auto* res = static_cast<LxString*>(lx_gc_alloc(
      sizeof(LxString) + la + lb, LX_OBJ_STRING, 0, nullptr, nullptr));
  res->length = static_cast<int64_t>(la + lb);
  if (la > 0) std::memcpy(res->data, sa, la);
  if (lb > 0) std::memcpy(res->data + la, sb, lb);
  res->data[la + lb] = '\0';
  return res;
}

int64_t lx_str_len(const LxString* s) { return s ? s->length : 0; }

int64_t lx_str_byte_len(const LxString* s) { return s ? s->length : 0; }

int64_t lx_str_char_len(const LxString* s) {
  if (!s || s->length <= 0) return 0;
  return lx_utf8::char_count(s->data, static_cast<size_t>(s->length));
}

uint8_t lx_str_is_empty(const LxString* s) { return (!s || s->length == 0) ? 1 : 0; }

uint8_t lx_str_eq(const LxString* a, const LxString* b) {
  if (a == b) return 1;
  if (!a || !b) return 0;
  if (a->length != b->length) return 0;
  return std::memcmp(a->data, b->data, static_cast<size_t>(a->length)) == 0 ? 1 : 0;
}

LxString* lx_str_upper(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::upper_tr(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_lower(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::lower_tr(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_title(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::title_tr(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_capitalize(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::capitalize_tr(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_reverse(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::reverse_utf8(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_slugify(const LxString* s) {
  if (!s) return lx_str_from_cstr("");
  std::string out = lx_utf8::slug_tr(std::string(s->data, static_cast<size_t>(s->length)));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_pad_left(const LxString* s, int64_t width, const LxString* fill) {
  std::string base = s ? std::string(s->data, static_cast<size_t>(s->length)) : "";
  std::string f = fill ? std::string(fill->data, static_cast<size_t>(fill->length)) : " ";
  std::string out = lx_utf8::pad_left_utf8(base, width, f);
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_pad_right(const LxString* s, int64_t width, const LxString* fill) {
  std::string base = s ? std::string(s->data, static_cast<size_t>(s->length)) : "";
  std::string f = fill ? std::string(fill->data, static_cast<size_t>(fill->length)) : " ";
  std::string out = lx_utf8::pad_right_utf8(base, width, f);
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_trim(const LxString* s) {
  if (!s || s->length == 0) return lx_str_from_cstr("");
  size_t start = 0;
  size_t end = static_cast<size_t>(s->length);
  while (start < end && std::isspace(static_cast<unsigned char>(s->data[start]))) start++;
  while (end > start && std::isspace(static_cast<unsigned char>(s->data[end - 1]))) end--;
  return lx_str_from_bytes(s->data + start, static_cast<int64_t>(end - start));
}

uint8_t lx_str_contains(const LxString* haystack, const LxString* needle) {
  if (!haystack || !needle) return 0;
  std::string hs(haystack->data, static_cast<size_t>(haystack->length));
  std::string nd(needle->data, static_cast<size_t>(needle->length));
  return hs.find(nd) != std::string::npos ? 1 : 0;
}

uint8_t lx_str_starts_with(const LxString* s, const LxString* prefix) {
  if (!s || !prefix) return 0;
  if (prefix->length > s->length) return 0;
  return std::memcmp(s->data, prefix->data, static_cast<size_t>(prefix->length)) == 0 ? 1 : 0;
}

uint8_t lx_str_ends_with(const LxString* s, const LxString* suffix) {
  if (!s || !suffix) return 0;
  if (suffix->length > s->length) return 0;
  return std::memcmp(s->data + (s->length - suffix->length), suffix->data,
                     static_cast<size_t>(suffix->length)) == 0 ? 1 : 0;
}

int64_t lx_str_index_of(const LxString* s, const LxString* needle) {
  if (!s || !needle) return -1;
  std::string hs(s->data, static_cast<size_t>(s->length));
  std::string nd(needle->data, static_cast<size_t>(needle->length));
  size_t pos = hs.find(nd);
  return pos == std::string::npos ? -1 : static_cast<int64_t>(pos);
}

LxString* lx_str_replace(const LxString* s, const LxString* from, const LxString* to) {
  if (!s) return lx_str_from_cstr("");
  std::string res(s->data, static_cast<size_t>(s->length));
  std::string f = from ? std::string(from->data, static_cast<size_t>(from->length)) : "";
  std::string t = to ? std::string(to->data, static_cast<size_t>(to->length)) : "";
  if (!f.empty()) {
    size_t pos = 0;
    while ((pos = res.find(f, pos)) != std::string::npos) {
      res.replace(pos, f.size(), t);
      pos += t.size();
    }
  }
  return lx_str_from_cstr(res.c_str());
}

LxArray* lx_str_split(const LxString* s, const LxString* sep) {
  LxArray* arr = lx_array_new(4, 1);
  if (!s) return arr;
  std::string src(s->data, static_cast<size_t>(s->length));
  std::string sp = sep ? std::string(sep->data, static_cast<size_t>(sep->length)) : "";
  if (sp.empty()) {
    size_t pos = 0;
    while (pos < src.size()) {
      size_t start = pos;
      lx_utf8::decode_next(src.data(), src.size(), pos);
      LxString* ch = lx_str_from_bytes(src.data() + start, static_cast<int64_t>(pos - start));
      lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(ch)));
    }
    return arr;
  }
  size_t start = 0, pos = 0;
  while ((pos = src.find(sp, start)) != std::string::npos) {
    LxString* part = lx_str_from_bytes(src.data() + start, static_cast<int64_t>(pos - start));
    lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(part)));
    start = pos + sp.size();
  }
  LxString* tail = lx_str_from_bytes(src.data() + start, static_cast<int64_t>(src.size() - start));
  lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(tail)));
  return arr;
}

LxString* lx_str_substr(const LxString* s, int64_t start, int64_t len) {
  if (!s || start < 0 || len <= 0 || s->length <= 0) {
    return lx_str_from_cstr("");
  }
  std::string out = lx_utf8::substr_utf8(std::string(s->data, static_cast<size_t>(s->length)), start, len);
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_repeat(const LxString* s, int64_t count) {
  if (!s || count <= 0) return lx_str_from_cstr("");
  std::string unit(s->data, static_cast<size_t>(s->length));
  std::string out;
  out.reserve(unit.size() * static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) out += unit;
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_str_char_at(const LxString* s, int64_t idx) {
  if (!s || idx < 0 || s->length <= 0) return lx_str_from_cstr("");
  std::string ch = lx_utf8::char_at_utf8(std::string(s->data, static_cast<size_t>(s->length)), idx);
  return lx_str_from_bytes(ch.data(), static_cast<int64_t>(ch.size()));
}

int64_t lx_str_to_int(const LxString* s) {
  if (!s) return 0;
  return std::strtoll(s->data, nullptr, 10);
}

double lx_str_to_float(const LxString* s) {
  if (!s) return 0.0;
  return lx_locale::parse_double_c(s->data, nullptr);
}

LxString* lx_int_to_str(int64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
  return lx_str_from_cstr(buf);
}

LxString* lx_float_to_str(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%g", v);
  return lx_str_from_cstr(buf);
}

LxString* lx_bool_to_str(uint8_t v) {
  return lx_str_from_cstr(v ? "true" : "false");
}

// ---- Arrays ----
LxArray* lx_array_new(int64_t initial_cap, uint8_t elem_is_ptr) {
  int64_t cap = initial_cap > 4 ? initial_cap : 4;
  auto* arr = static_cast<LxArray*>(lx_gc_alloc(
      sizeof(LxArray), LX_OBJ_ARRAY, 0, trace_array, finalize_array));
  arr->length = 0;
  arr->capacity = cap;
  arr->elem_is_ptr = elem_is_ptr;
  arr->items = static_cast<int64_t*>(
      std::calloc(static_cast<size_t>(cap), sizeof(int64_t)));
  return arr;
}

void lx_array_push(LxArray* arr, int64_t value) {
  if (!arr) return;
  if (arr->length >= arr->capacity) {
    int64_t new_cap = arr->capacity * 2;
    auto* next_items = static_cast<int64_t*>(std::realloc(
        arr->items, static_cast<size_t>(new_cap) * sizeof(int64_t)));
    if (!next_items) {
      std::fprintf(stderr, "[Lityx Runtime] Array resize out of memory\n");
      std::exit(1);
    }
    arr->items = next_items;
    arr->capacity = new_cap;
  }
  arr->items[arr->length++] = value;
}

int64_t lx_array_pop(LxArray* arr) {
  if (!arr || arr->length == 0) return 0;
  return arr->items[--arr->length];
}

int64_t lx_array_get(const LxArray* arr, int64_t index) {
  if (!arr || index < 0 || index >= arr->length) {
    std::fprintf(stderr, "[Lityx Runtime] Array index out of bounds: %lld\n",
                 static_cast<long long>(index));
    std::exit(1);
  }
  return arr->items[index];
}

void lx_array_set(LxArray* arr, int64_t index, int64_t value) {
  if (!arr || index < 0 || index >= arr->length) {
    std::fprintf(stderr, "[Lityx Runtime] Array index out of bounds: %lld\n",
                 static_cast<long long>(index));
    std::exit(1);
  }
  arr->items[index] = value;
}

int64_t lx_array_len(const LxArray* arr) { return arr ? arr->length : 0; }

void lx_array_reverse(LxArray* arr) {
  if (!arr || arr->length < 2) return;
  std::reverse(arr->items, arr->items + arr->length);
}

uint8_t lx_array_contains(const LxArray* arr, int64_t value) {
  return lx_array_index_of(arr, value) >= 0 ? 1 : 0;
}

int64_t lx_array_index_of(const LxArray* arr, int64_t value) {
  if (!arr) return -1;
  for (int64_t i = 0; i < arr->length; ++i) {
    if (arr->elem_is_ptr) {
      auto* a = reinterpret_cast<const LxString*>(static_cast<intptr_t>(arr->items[i]));
      auto* b = reinterpret_cast<const LxString*>(static_cast<intptr_t>(value));
      if (a && b && (reinterpret_cast<const LxObjHeader*>(a) - 1)->kind == LX_OBJ_STRING &&
          (reinterpret_cast<const LxObjHeader*>(b) - 1)->kind == LX_OBJ_STRING) {
        if (lx_str_eq(a, b)) return i;
        continue;
      }
    }
    if (arr->items[i] == value) return i;
  }
  return -1;
}

LxString* lx_array_join(const LxArray* arr, const LxString* sep) {
  if (!arr || arr->length == 0) return lx_str_from_cstr("");
  std::string sp = sep ? std::string(sep->data, static_cast<size_t>(sep->length)) : "";
  std::string out;
  for (int64_t i = 0; i < arr->length; ++i) {
    if (i > 0) out += sp;
    if (arr->elem_is_ptr) {
      void* p = reinterpret_cast<void*>(static_cast<intptr_t>(arr->items[i]));
      if (!p) {
        out += "null";
      } else {
        auto* hdr = reinterpret_cast<const LxObjHeader*>(p) - 1;
        if (hdr->kind == LX_OBJ_STRING) {
          auto* s = static_cast<const LxString*>(p);
          out.append(s->data, static_cast<size_t>(s->length));
        } else if (hdr->kind == LX_OBJ_DYN) {
          auto* s = lx_dyn_to_str(static_cast<const LxDyn*>(p));
          out.append(s->data, static_cast<size_t>(s->length));
        } else {
          out += "<obj>";
        }
      }
    } else {
      out += std::to_string(arr->items[i]);
    }
  }
  return lx_str_from_cstr(out.c_str());
}

LxArray* lx_array_slice(const LxArray* arr, int64_t start, int64_t end) {
  if (!arr) return lx_array_new(4, 0);
  int64_t s = start < 0 ? 0 : start;
  int64_t e = end > arr->length ? arr->length : end;
  if (s >= e) return lx_array_new(4, arr->elem_is_ptr);
  LxArray* out = lx_array_new(e - s, arr->elem_is_ptr);
  for (int64_t i = s; i < e; ++i) lx_array_push(out, arr->items[i]);
  return out;
}

void lx_array_clear(LxArray* arr) {
  if (arr) arr->length = 0;
}

// ---- Maps / Dictionaries ----
LxMap* lx_map_new(int64_t initial_cap) {
  int64_t cap = initial_cap > 4 ? initial_cap : 8;
  auto* m = static_cast<LxMap*>(
      lx_gc_alloc(sizeof(LxMap), LX_OBJ_MAP, 0, trace_map, finalize_map));
  m->length = 0;
  m->capacity = cap;
  m->entries = static_cast<LxMapEntry*>(
      std::calloc(static_cast<size_t>(cap), sizeof(LxMapEntry)));
  return m;
}

static int64_t map_find_idx(const LxMap* m, const LxString* key) {
  if (!m || !key) return -1;
  for (int64_t i = 0; i < m->length; ++i) {
    if (lx_str_eq(m->entries[i].key, key)) return i;
  }
  return -1;
}

void lx_map_set(LxMap* m, const LxString* key, LxDyn* val) {
  if (!m || !key) return;
  int64_t idx = map_find_idx(m, key);
  if (idx >= 0) {
    m->entries[idx].val = val ? val : lx_dyn_null();
    return;
  }
  if (m->length >= m->capacity) {
    int64_t next_cap = m->capacity * 2;
    auto* next = static_cast<LxMapEntry*>(
        std::realloc(m->entries, static_cast<size_t>(next_cap) * sizeof(LxMapEntry)));
    if (!next) {
      std::fprintf(stderr, "[Lityx Runtime] Map resize out of memory\n");
      std::exit(1);
    }
    m->entries = next;
    m->capacity = next_cap;
  }
  m->entries[m->length].key = const_cast<LxString*>(key);
  m->entries[m->length].val = val ? val : lx_dyn_null();
  m->length++;
}

LxDyn* lx_map_get(const LxMap* m, const LxString* key) {
  int64_t idx = map_find_idx(m, key);
  if (idx < 0) return lx_dyn_null();
  return m->entries[idx].val ? m->entries[idx].val : lx_dyn_null();
}

uint8_t lx_map_has(const LxMap* m, const LxString* key) {
  return map_find_idx(m, key) >= 0 ? 1 : 0;
}

uint8_t lx_map_remove(LxMap* m, const LxString* key) {
  int64_t idx = map_find_idx(m, key);
  if (idx < 0) return 0;
  for (int64_t i = idx; i + 1 < m->length; ++i) {
    m->entries[i] = m->entries[i + 1];
  }
  m->length--;
  return 1;
}

int64_t lx_map_len(const LxMap* m) { return m ? m->length : 0; }

LxArray* lx_map_keys(const LxMap* m) {
  LxArray* arr = lx_array_new(m ? m->length : 4, 1);
  if (!m) return arr;
  for (int64_t i = 0; i < m->length; ++i) {
    lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(m->entries[i].key)));
  }
  return arr;
}

LxArray* lx_map_values(const LxMap* m) {
  LxArray* arr = lx_array_new(m ? m->length : 4, 1);
  if (!m) return arr;
  for (int64_t i = 0; i < m->length; ++i) {
    lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(m->entries[i].val)));
  }
  return arr;
}

void lx_map_clear(LxMap* m) {
  if (m) m->length = 0;
}

// ---- Instances ----
LxInstance* lx_instance_new(int64_t class_id, uint16_t field_count, uint64_t ptr_mask) {
  size_t extra_fields = field_count > 1 ? static_cast<size_t>(field_count - 1) : 0;
  size_t payload_size = sizeof(LxInstance) + extra_fields * sizeof(int64_t);
  auto* inst = static_cast<LxInstance*>(lx_gc_alloc(
      payload_size, LX_OBJ_INSTANCE, field_count, trace_instance, nullptr));
  inst->class_id = class_id;
  inst->field_count = field_count;
  inst->ptr_mask = ptr_mask;
  return inst;
}

int64_t lx_instance_get(const LxInstance* inst, uint16_t field_idx) {
  if (!inst || field_idx >= inst->field_count) {
    std::fprintf(stderr, "[Lityx Runtime] Invalid field access %u\n", field_idx);
    std::exit(1);
  }
  return inst->fields[field_idx];
}

void lx_instance_set(LxInstance* inst, uint16_t field_idx, int64_t value) {
  if (!inst || field_idx >= inst->field_count) {
    std::fprintf(stderr, "[Lityx Runtime] Invalid field write %u\n", field_idx);
    std::exit(1);
  }
  inst->fields[field_idx] = value;
}

// ---- Math ----
int64_t lx_math_add(int64_t a, int64_t b) { return a + b; }
int64_t lx_math_sub(int64_t a, int64_t b) { return a - b; }
int64_t lx_math_mul(int64_t a, int64_t b) { return a * b; }
int64_t lx_math_div(int64_t a, int64_t b) {
  if (b == 0) {
    std::fprintf(stderr, "[Lityx Runtime] Division by zero\n");
    std::exit(1);
  }
  return a / b;
}
int64_t lx_math_mod(int64_t a, int64_t b) {
  if (b == 0) {
    std::fprintf(stderr, "[Lityx Runtime] Modulo by zero\n");
    std::exit(1);
  }
  return a % b;
}
double lx_math_fadd(double a, double b) { return a + b; }
double lx_math_fsub(double a, double b) { return a - b; }
double lx_math_fmul(double a, double b) { return a * b; }
double lx_math_fdiv(double a, double b) { return a / b; }
double lx_math_pow(double base, double exp) { return std::pow(base, exp); }
double lx_math_sqrt(double x) { return std::sqrt(x); }
double lx_math_hypot(double a, double b) { return std::hypot(a, b); }
double lx_math_fabs(double x) { return std::fabs(x); }
int64_t lx_math_abs(int64_t x) { return x < 0 ? -x : x; }
int64_t lx_math_min(int64_t a, int64_t b) { return a < b ? a : b; }
int64_t lx_math_max(int64_t a, int64_t b) { return a > b ? a : b; }
int64_t lx_math_clamp(int64_t x, int64_t lo, int64_t hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}
double lx_math_sin(double x) { return std::sin(x); }
double lx_math_cos(double x) { return std::cos(x); }
double lx_math_tan(double x) { return std::tan(x); }
double lx_math_log(double x) { return std::log(x); }
double lx_math_exp(double x) { return std::exp(x); }
double lx_math_floor(double x) { return std::floor(x); }
double lx_math_ceil(double x) { return std::ceil(x); }
double lx_math_round(double x) { return std::round(x); }
double lx_math_rand(void) {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  return dist(rng());
}
int64_t lx_math_rand_int(int64_t lo, int64_t hi) {
  if (hi < lo) return lo;
  std::uniform_int_distribution<int64_t> dist(lo, hi);
  return dist(rng());
}
double lx_math_pi(void) { return 3.14159265358979323846; }
double lx_math_e(void) { return 2.71828182845904523536; }

int64_t lx_clock_ms(void) {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void lx_sys_sleep(int64_t ms) {
  if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

void lx_exit(int64_t code) {
  lx_rt_shutdown();
  std::exit(static_cast<int>(code));
}

void lx_assert(uint8_t cond, const LxString* msg) {
  if (!cond) {
    std::fprintf(stderr, "[Lityx Assert Failed] %s\n",
                 msg ? msg->data : "assertion failed");
    std::exit(1);
  }
}

int64_t lx_gc_live_count(void) {
  return static_cast<int64_t>(lx_gc_get_stats().live_objects);
}

int64_t lx_gc_bytes(void) {
  return static_cast<int64_t>(lx_gc_get_stats().bytes_allocated);
}

int64_t lx_gc_peak_bytes(void) {
  return static_cast<int64_t>(lx_gc_get_stats().peak_bytes);
}

int64_t lx_gc_total_freed(void) {
  return static_cast<int64_t>(lx_gc_get_stats().total_freed);
}

int64_t lx_gc_collections(void) {
  return static_cast<int64_t>(lx_gc_get_stats().total_collections);
}

void lx_gc_set_threshold_i64(int64_t bytes) {
  const size_t clamped = bytes > 0 ? static_cast<size_t>(bytes) : 0u;
  lx_gc_set_threshold(clamped);
}

LxString* lx_gc_report(void) {
  char buf[256];
  lx_gc_format_stats(buf, sizeof(buf));
  return lx_str_from_cstr(buf);
}

} // extern "C"
