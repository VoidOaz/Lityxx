#include "lityx_runtime.hpp"
#include "lityx_gc.hpp"
#include "lityx_gl_backend.hpp"
#include "lityx_utf8.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <process.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#ifndef LITYX_SEPARATE_GL_BACKEND
#include "lityx_gl_backend.cpp"
#endif

namespace fs = std::filesystem;

namespace {

std::mt19937_64& stdlib_rng() {
  static std::mt19937_64 gen(
      static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count()) ^
      0x9E3779B97F4A7C15ULL);
  return gen;
}

std::string to_std_str(const LxString* s) {
  if (!s) return "";
  return std::string(s->data, static_cast<size_t>(s->length));
}

std::string format_utc_ms(int64_t unix_ms, bool iso) {
  std::time_t secs = static_cast<std::time_t>(unix_ms / 1000);
  std::tm tm_buf{};
#ifdef _WIN32
  gmtime_s(&tm_buf, &secs);
#else
  gmtime_r(&secs, &tm_buf);
#endif
  char buf[48];
  std::snprintf(buf, sizeof(buf),
                iso ? "%04d-%02d-%02dT%02d:%02d:%02dZ"
                    : "%04d-%02d-%02d %02d:%02d:%02d",
                tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
  return std::string(buf);
}

// ---- Recursive-Descent RFC-8259 JSON Parser & Serializer ----
struct JsonParser {
  const std::string& src;
  size_t pos = 0;

  void skip_ws() {
    while (pos < src.size() &&
           (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' ||
            src[pos] == '\r')) {
      pos++;
    }
  }

  bool parse_str_raw(std::string& out) {
    if (pos >= src.size() || src[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < src.size()) {
      char c = src[pos++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos >= src.size()) return false;
        char e = src[pos++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos + 4 > src.size()) return false;
            unsigned int cp = 0;
            for (int k = 0; k < 4; ++k) {
              char h = src[pos++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
              else return false;
            }
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  LxDyn* parse_value(bool& ok) {
    skip_ws();
    if (pos >= src.size()) { ok = false; return lx_dyn_null(); }
    char c = src[pos];
    if (c == 'n' && src.compare(pos, 4, "null") == 0) {
      pos += 4;
      return lx_dyn_null();
    }
    if (c == 't' && src.compare(pos, 4, "true") == 0) {
      pos += 4;
      return lx_dyn_bool(1);
    }
    if (c == 'f' && src.compare(pos, 5, "false") == 0) {
      pos += 5;
      return lx_dyn_bool(0);
    }
    if (c == '"') {
      std::string s;
      if (!parse_str_raw(s)) { ok = false; return lx_dyn_null(); }
      return lx_dyn_ptr(lx_str_from_cstr(s.c_str()));
    }
    if (c == '[') {
      pos++;
      LxArray* arr = lx_array_new(4, 1);
      skip_ws();
      if (pos < src.size() && src[pos] == ']') {
        pos++;
        return lx_dyn_ptr(arr);
      }
      while (pos < src.size()) {
        LxDyn* item = parse_value(ok);
        if (!ok) return lx_dyn_null();
        lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(item)));
        skip_ws();
        if (pos < src.size() && src[pos] == ',') {
          pos++;
          continue;
        }
        if (pos < src.size() && src[pos] == ']') {
          pos++;
          return lx_dyn_ptr(arr);
        }
        ok = false;
        return lx_dyn_null();
      }
      ok = false;
      return lx_dyn_null();
    }
    if (c == '{') {
      pos++;
      LxMap* mp = lx_map_new(8);
      skip_ws();
      if (pos < src.size() && src[pos] == '}') {
        pos++;
        return lx_dyn_ptr(mp);
      }
      while (pos < src.size()) {
        skip_ws();
        std::string key;
        if (!parse_str_raw(key)) { ok = false; return lx_dyn_null(); }
        skip_ws();
        if (pos >= src.size() || src[pos] != ':') { ok = false; return lx_dyn_null(); }
        pos++;
        LxDyn* val = parse_value(ok);
        if (!ok) return lx_dyn_null();
        lx_map_set(mp, lx_str_from_cstr(key.c_str()), val);
        skip_ws();
        if (pos < src.size() && src[pos] == ',') {
          pos++;
          continue;
        }
        if (pos < src.size() && src[pos] == '}') {
          pos++;
          return lx_dyn_ptr(mp);
        }
        ok = false;
        return lx_dyn_null();
      }
      ok = false;
      return lx_dyn_null();
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      size_t start = pos;
      bool is_float = false;
      if (src[pos] == '-') pos++;
      if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos]))) {
        ok = false;
        return lx_dyn_null();
      }
      while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
      if (pos < src.size() && src[pos] == '.') {
        is_float = true;
        pos++;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
      }
      if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
        is_float = true;
        pos++;
        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) pos++;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
      }
      std::string num_str = src.substr(start, pos - start);
      if (is_float) {
        return lx_dyn_float(lx_locale::parse_double_c(num_str.c_str(), nullptr));
      }
      return lx_dyn_int(std::strtoll(num_str.c_str(), nullptr, 10));
    }
    ok = false;
    return lx_dyn_null();
  }
};

void json_escape_into(const std::string& s, std::string& out) {
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          out += b;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

void json_serialize_dyn(const LxDyn* d, std::string& out, int indent, int depth) {
  if (!d) { out += "null"; return; }
  switch (d->tag) {
    case LX_DYN_NULL: out += "null"; break;
    case LX_DYN_INT: out += std::to_string(d->raw); break;
    case LX_DYN_FLOAT: {
      double fv = 0.0;
      std::memcpy(&fv, &d->raw, sizeof(double));
      std::ostringstream oss;
      oss << fv;
      out += oss.str();
      break;
    }
    case LX_DYN_BOOL: out += (d->raw ? "true" : "false"); break;
    case LX_DYN_STR: {
      auto* s = reinterpret_cast<const LxString*>(static_cast<intptr_t>(d->raw));
      json_escape_into(to_std_str(s), out);
      break;
    }
    case LX_DYN_ARRAY: {
      auto* arr = reinterpret_cast<const LxArray*>(static_cast<intptr_t>(d->raw));
      if (!arr || arr->length == 0) { out += "[]"; break; }
      out.push_back('[');
      for (int64_t i = 0; i < arr->length; ++i) {
        if (i > 0) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        if (arr->elem_is_ptr) {
          void* p = reinterpret_cast<void*>(static_cast<intptr_t>(arr->items[i]));
          LxDyn* sub = lx_dyn_ptr(p);
          json_serialize_dyn(sub, out, indent, depth + 1);
        } else {
          out += std::to_string(arr->items[i]);
        }
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back(']');
      break;
    }
    case LX_DYN_MAP: {
      auto* m = reinterpret_cast<const LxMap*>(static_cast<intptr_t>(d->raw));
      if (!m || m->length == 0) { out += "{}"; break; }
      out.push_back('{');
      for (int64_t i = 0; i < m->length; ++i) {
        if (i > 0) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        json_escape_into(to_std_str(m->entries[i].key), out);
        out += (indent > 0 ? ": " : ":");
        json_serialize_dyn(m->entries[i].val, out, indent, depth + 1);
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back('}');
      break;
    }
    default: out += "null"; break;
  }
}

// ---- HTTP Helpers (POSIX Sockets + Winsock2) ----
void ensure_net_init() {
#ifdef _WIN32
  static bool initialized = false;
  if (!initialized) {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    initialized = true;
  }
#endif
}

struct ParsedUrl {
  std::string scheme = "http";
  std::string host;
  std::string port = "80";
  std::string path = "/";
  bool ok = false;
};

ParsedUrl parse_url(const std::string& url) {
  ParsedUrl u;
  size_t scheme_pos = url.find("://");
  size_t rest_start = 0;
  if (scheme_pos != std::string::npos) {
    u.scheme = url.substr(0, scheme_pos);
    rest_start = scheme_pos + 3;
  }
  size_t slash_pos = url.find('/', rest_start);
  std::string hostport = (slash_pos == std::string::npos)
                             ? url.substr(rest_start)
                             : url.substr(rest_start, slash_pos - rest_start);
  u.path = (slash_pos == std::string::npos) ? "/" : url.substr(slash_pos);
  size_t colon_pos = hostport.rfind(':');
  if (colon_pos != std::string::npos) {
    u.host = hostport.substr(0, colon_pos);
    u.port = hostport.substr(colon_pos + 1);
  } else {
    u.host = hostport;
    u.port = (u.scheme == "https") ? "443" : "80";
  }
  u.ok = !u.host.empty();
  return u;
}

LxMap* parse_http_raw_response(const std::string& raw) {
  LxMap* res = lx_map_new(6);
  size_t hdr_end = raw.find("\r\n\r\n");
  size_t sep_len = 4;
  if (hdr_end == std::string::npos) {
    hdr_end = raw.find("\n\n");
    sep_len = 2;
  }
  std::string head = (hdr_end == std::string::npos) ? raw : raw.substr(0, hdr_end);
  std::string body = (hdr_end == std::string::npos) ? "" : raw.substr(hdr_end + sep_len);

  int status_code = 0;
  std::istringstream iss(head);
  std::string line;
  if (std::getline(iss, line)) {
    size_t sp = line.find(' ');
    if (sp != std::string::npos) {
      status_code = std::atoi(line.c_str() + sp + 1);
    }
  }
  LxMap* hdrs = lx_map_new(8);
  bool is_chunked = false;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t col = line.find(':');
    if (col != std::string::npos) {
      std::string k = line.substr(0, col);
      std::string v = line.substr(col + 1);
      while (!v.empty() && v.front() == ' ') v.erase(v.begin());
      for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (k == "transfer-encoding") {
        std::string vl = v;
        for (char& ch : vl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (vl.find("chunked") != std::string::npos) is_chunked = true;
      }
      lx_map_set(hdrs, lx_str_from_cstr(k.c_str()), lx_dyn_ptr(lx_str_from_cstr(v.c_str())));
    }
  }
  if (is_chunked) {
    std::string decoded;
    size_t p = 0;
    while (p < body.size()) {
      size_t eol = body.find("\r\n", p);
      size_t eol_len = 2;
      if (eol == std::string::npos) { eol = body.find('\n', p); eol_len = 1; }
      if (eol == std::string::npos) break;
      std::string sz_str = body.substr(p, eol - p);
      size_t semi = sz_str.find(';');
      if (semi != std::string::npos) sz_str = sz_str.substr(0, semi);
      unsigned long chunk_sz = std::strtoul(sz_str.c_str(), nullptr, 16);
      p = eol + eol_len;
      if (chunk_sz == 0) break;
      size_t avail = std::min<size_t>(chunk_sz, body.size() - p);
      decoded.append(body, p, avail);
      p += avail;
      if (p + 1 < body.size() && body[p] == '\r' && body[p + 1] == '\n') p += 2;
      else if (p < body.size() && body[p] == '\n') p += 1;
    }
    body = std::move(decoded);
  }
  lx_map_set(res, lx_str_from_cstr("status"), lx_dyn_int(status_code));
  lx_map_set(res, lx_str_from_cstr("ok"), lx_dyn_bool(status_code >= 200 && status_code < 400 ? 1 : 0));
  lx_map_set(res, lx_str_from_cstr("body"), lx_dyn_ptr(lx_str_from_cstr(body.c_str())));
  lx_map_set(res, lx_str_from_cstr("headers"), lx_dyn_ptr(hdrs));
  return res;
}

// ---- ligame 2D & 3D Ultra Engine State ----
struct LxTexture {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgba; // RGBA8
  bool alive = false;
  uint64_t version = 1;
  uint64_t gpu_uploaded_ver = 0;
};

struct LxVec3 { double x, y, z; };

struct LxFrameTri {
  LxVec3 p[3];
  LxVec3 n[3];
  double u[3];
  double v[3];
  double r, g, b; // 0..255 sRGB base tint
  int64_t tex_id;
  double roughness;
  double metallic;
  double emissive;
  bool allow_cull;
  bool unlit;
  bool cast_shadow;
};

struct LxFrameLine {
  LxVec3 p0, p1;
  double r, g, b;
};

struct LigameState {
  int width = 640;
  int height = 480;
  std::string title = "Lityx Game";
  std::vector<uint8_t> rgb;       // Final 24-bit sRGB output buffer (width * height * 3)
  std::vector<float> hdr_rgb;     // Internal linear HDR buffer (rw * rh * 3)
  std::vector<float> inv_depth;   // Reciprocal depth 1/z (rw * rh)
  std::vector<float> bloom_a;     // Bloom ping buffer (bw * bh * 3)
  std::vector<float> bloom_b;     // Bloom pong buffer (bw * bh * 3)
  std::vector<float> shadow_map;  // Directional orthographic shadow map (sres * sres)
  std::vector<uint8_t> aa_tmp;    // FXAA scratch buffer (width * height * 3)
  int render_w = 640;
  int render_h = 480;
  double camera_x = 0.0;
  double camera_y = 1.8;
  double camera_z = 6.0;
  double camera_yaw = 0.0;
  double camera_pitch = 0.0;
  double camera_roll = 0.0;
  double camera_fov = 70.0;
  double near_clip = 0.1;
  double far_clip = 250.0;
  bool backface_cull = true;
  bool wireframe = false;
  // LiGame 3D Ultra quality & post-processing
  bool in_3d_pass = false;
  bool sky_drawn_in_pass = false;
  int aa_mode = 1;                // 0 = off, 1 = FXAA (default), 2 = 2x SSAA
  bool shadows_enabled = true;
  int shadow_res = 512;
  bool bloom_enabled = true;
  double bloom_threshold = 0.88;
  double bloom_intensity = 0.42;
  bool tonemap_enabled = true;
  // Current material state
  int64_t bound_tex = 0;          // 0 = built-in subtle procedural surface detail
  double mat_roughness = 0.55;
  double mat_metallic = 0.08;
  double mat_emissive = 0.0;
  std::vector<LxTexture> textures; // 1-based IDs (index 0 unused)
  // Deferred 3D frame queues
  std::vector<LxFrameTri> frame_tris;
  std::vector<LxFrameLine> frame_lines;
  // Lighting
  double ambient_intensity = 0.30;
  double ambient_r = 0.82, ambient_g = 0.90, ambient_b = 1.0;
  double light_dx = -0.35, light_dy = 0.82, light_dz = 0.44;
  double light_r = 1.0, light_g = 0.96, light_b = 0.88;
  double light_intensity = 1.05;
  struct PointLight {
    double x, y, z;
    double radius;
    double r, g, b;
    double intensity;
  };
  std::vector<PointLight> point_lights;
  // Fog
  bool fog_enabled = false;
  double fog_start = 18.0;
  double fog_end = 55.0;
  double fog_r = 14.0, fog_g = 18.0, fog_b = 34.0;
  // Sky gradient
  int64_t sky_top_r = 12, sky_top_g = 18, sky_top_b = 42;
  int64_t sky_bot_r = 34, sky_bot_g = 52, sky_bot_b = 88;
  // Mesh storage (with UVs and optional smooth normals)
  struct MeshTri {
    double x1, y1, z1, u1, v1;
    double x2, y2, z2, u2, v2;
    double x3, y3, z3, u3, v3;
    LxVec3 n1, n2, n3;
    bool has_normals = false;
    int64_t r, g, b;
  };
  std::vector<std::vector<MeshTri>> meshes;
  std::vector<uint64_t> mesh_versions;
  std::vector<uint64_t> mesh_gpu_vers;
  // OpenGL 3.3 GPU backend queues & dirty-band 2D HUD overlay
  bool frame_3d_rendered = false;
  float clear_r = 0.0f, clear_g = 0.0f, clear_b = 0.0f;
  std::vector<lityx_gl::GpuMeshDraw> gpu_mesh_draws;
  std::vector<lityx_gl::GpuTri> gpu_tris_scratch;
  std::vector<lityx_gl::GpuLine> gpu_lines_scratch;
  std::vector<lityx_gl::GpuPointLight> gpu_pts_scratch;
  std::vector<uint8_t> hud_rgba;
  bool hud_dirty = false;
  bool hud_has_pixels = false;
  int hud_dirty_y0 = 0;
  int hud_dirty_y1 = -1;
  // Window & loop state
  bool initialized = false;
  bool open = false;
  bool headless = false;
  bool cursor_visible = true;
  int target_fps = 0;
  int64_t frame_count = 0;
  int64_t tri_count = 0;
  int64_t mouse_x = 0;
  int64_t mouse_y = 0;
  int64_t prev_mouse_x = 0;
  int64_t prev_mouse_y = 0;
  int64_t mouse_dx = 0;
  int64_t mouse_dy = 0;
  int64_t mouse_wheel_accum = 0;
  int64_t mouse_wheel_frame = 0;
  bool mouse_left = false;
  bool mouse_right = false;
  bool mouse_middle = false;
  double last_delta = 0.016;
  double current_fps = 60.0;
  std::chrono::steady_clock::time_point start_tp;
  std::chrono::steady_clock::time_point last_frame_tp;
  std::map<std::string, bool> mock_keys;
  std::array<bool, 256> key_state{};
  std::array<bool, 256> prev_key_state{};
  std::map<std::string, bool> prev_mock_keys;
  bool first_mouse_move = true;
#ifdef _WIN32
  HWND hwnd = nullptr;
  std::vector<uint8_t> bgra;
#endif
};

LigameState& g_game() {
  static LigameState s;
  return s;
}

constexpr double LX_PI = 3.14159265358979323846;
constexpr double LX_DEG2RAD = LX_PI / 180.0;
constexpr double LX_RAD2DEG = 180.0 / LX_PI;

inline LxVec3 lx_v3_add(LxVec3 a, LxVec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline LxVec3 lx_v3_sub(LxVec3 a, LxVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline LxVec3 lx_v3_scale(LxVec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline LxVec3 lx_v3_lerp(LxVec3 a, LxVec3 b, double t) {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
inline LxVec3 lx_v3_cross(LxVec3 a, LxVec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double lx_v3_dot(LxVec3 a, LxVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline LxVec3 lx_v3_normalize(LxVec3 v) {
  double n = std::sqrt(lx_v3_dot(v, v));
  return n > 1e-12 ? LxVec3{v.x / n, v.y / n, v.z / n} : LxVec3{0.0, 1.0, 0.0};
}

inline LxVec3 lx_rotate_xyz(LxVec3 p, double rx, double ry, double rz) {
  const double x = rx * LX_DEG2RAD;
  const double y = ry * LX_DEG2RAD;
  const double z = rz * LX_DEG2RAD;
  double c = std::cos(x), q = std::sin(x);
  p = {p.x, p.y * c - p.z * q, p.y * q + p.z * c};
  c = std::cos(y); q = std::sin(y);
  p = {p.x * c + p.z * q, p.y, -p.x * q + p.z * c};
  c = std::cos(z); q = std::sin(z);
  return {p.x * c - p.y * q, p.x * q + p.y * c, p.z};
}

// Color space conversion helpers (fast sRGB <-> linear)
inline float lx_srgb_to_lin(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return c * c; // fast gamma ~2.0 approximation for real-time software HDR
}
inline float lx_lin_to_srgb(float c) {
  c = std::max(0.0f, c);
  return std::clamp(std::sqrt(c), 0.0f, 1.0f);
}
inline float lx_aces_tonemap(float x) {
  x = std::max(0.0f, x);
  constexpr float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
  return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

// Deterministic hash & FBM value noise for procedural textures & micro-detail
inline double lx_hash2(int ix, int iy, int seed = 0) {
  uint32_t h = static_cast<uint32_t>(ix) * 374761393u +
               static_cast<uint32_t>(iy) * 668265263u +
               static_cast<uint32_t>(seed) * 2147483647u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h = h ^ (h >> 16);
  return static_cast<double>(h & 0xFFFFFFu) / static_cast<double>(0xFFFFFFu);
}

inline double lx_smooth_noise(double x, double y, int period = 0, int seed = 0) {
  int ix = static_cast<int>(std::floor(x));
  int iy = static_cast<int>(std::floor(y));
  double fx = x - ix, fy = y - iy;
  fx = fx * fx * (3.0 - 2.0 * fx);
  fy = fy * fy * (3.0 - 2.0 * fy);
  int x0 = ix, x1 = ix + 1, y0 = iy, y1 = iy + 1;
  if (period > 0) {
    x0 = ((x0 % period) + period) % period;
    x1 = ((x1 % period) + period) % period;
    y0 = ((y0 % period) + period) % period;
    y1 = ((y1 % period) + period) % period;
  }
  double v00 = lx_hash2(x0, y0, seed);
  double v10 = lx_hash2(x1, y0, seed);
  double v01 = lx_hash2(x0, y1, seed);
  double v11 = lx_hash2(x1, y1, seed);
  double a = v00 + (v10 - v00) * fx;
  double b = v01 + (v11 - v01) * fx;
  return a + (b - a) * fy;
}

inline double lx_fbm_tile(double u, double v, int base_freq, int octaves, int seed = 0) {
  double sum = 0.0, amp = 0.5, norm = 0.0;
  int freq = std::max(1, base_freq);
  for (int i = 0; i < octaves; ++i) {
    sum += amp * lx_smooth_noise(u * freq, v * freq, freq, seed + i * 17);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return norm > 0.0 ? sum / norm : 0.5;
}

// Bilinear wrap sampling in linear space
inline void lx_sample_texture_lin(int64_t tex_id, double u, double v,
                                  float& out_r, float& out_g, float& out_b) {
  auto& g = g_game();
  if (tex_id <= 0 || static_cast<size_t>(tex_id) >= g.textures.size()) {
    out_r = 1.0f; out_g = 1.0f; out_b = 1.0f;
    return;
  }
  const LxTexture& tex = g.textures[static_cast<size_t>(tex_id)];
  if (!tex.alive || tex.width <= 0 || tex.height <= 0 || tex.rgba.empty()) {
    out_r = 1.0f; out_g = 1.0f; out_b = 1.0f;
    return;
  }
  double fu = u - std::floor(u);
  double fv = v - std::floor(v);
  double px = fu * tex.width - 0.5;
  double py = fv * tex.height - 0.5;
  int x0 = static_cast<int>(std::floor(px));
  int y0 = static_cast<int>(std::floor(py));
  float tx = static_cast<float>(px - x0);
  float ty = static_cast<float>(py - y0);
  int w = tex.width, h = tex.height;
  auto wrap = [](int i, int n) { int r = i % n; return r < 0 ? r + n : r; };
  int ix0 = wrap(x0, w), ix1 = wrap(x0 + 1, w);
  int iy0 = wrap(y0, h), iy1 = wrap(y0 + 1, h);
  const uint8_t* p00 = &tex.rgba[(static_cast<size_t>(iy0) * w + ix0) * 4];
  const uint8_t* p10 = &tex.rgba[(static_cast<size_t>(iy0) * w + ix1) * 4];
  const uint8_t* p01 = &tex.rgba[(static_cast<size_t>(iy1) * w + ix0) * 4];
  const uint8_t* p11 = &tex.rgba[(static_cast<size_t>(iy1) * w + ix1) * 4];
  constexpr float inv255 = 1.0f / 255.0f;
  float r0 = (p00[0] * (1.0f - tx) + p10[0] * tx) * inv255;
  float r1 = (p01[0] * (1.0f - tx) + p11[0] * tx) * inv255;
  float g0 = (p00[1] * (1.0f - tx) + p10[1] * tx) * inv255;
  float g1 = (p01[1] * (1.0f - tx) + p11[1] * tx) * inv255;
  float b0 = (p00[2] * (1.0f - tx) + p10[2] * tx) * inv255;
  float b1 = (p01[2] * (1.0f - tx) + p11[2] * tx) * inv255;
  out_r = lx_srgb_to_lin(r0 * (1.0f - ty) + r1 * ty);
  out_g = lx_srgb_to_lin(g0 * (1.0f - ty) + g1 * ty);
  out_b = lx_srgb_to_lin(b0 * (1.0f - ty) + b1 * ty);
}

// Right-handed world space (+X right, +Y up, -Z forward at yaw=0, pitch=0).
// Returns camera-space (x right, y up, z positive forward depth).
inline LxVec3 lx_world_to_camera(LxVec3 p) {
  auto& g = g_game();
  LxVec3 d{p.x - g.camera_x, p.y - g.camera_y, p.z - g.camera_z};
  const double yaw = g.camera_yaw * LX_DEG2RAD;
  const double pitch = g.camera_pitch * LX_DEG2RAD;
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double vx = d.x * cy + d.z * sy;
  const double vz = -d.x * sy + d.z * cy;
  const double vy = d.y * cp + vz * sp;
  const double vz2 = -d.y * sp + vz * cp;
  if (std::abs(g.camera_roll) > 1e-6) {
    const double roll = g.camera_roll * LX_DEG2RAD;
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double rvx = vx * cr + vy * sr;
    const double rvy = -vx * sr + vy * cr;
    return {rvx, rvy, -vz2};
  }
  return {vx, vy, -vz2};
}

inline void lx_camera_basis(LxVec3& forward, LxVec3& right, LxVec3& up) {
  auto& g = g_game();
  const double yaw = g.camera_yaw * LX_DEG2RAD;
  const double pitch = g.camera_pitch * LX_DEG2RAD;
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  forward = {sy * cp, sp, -cy * cp};
  right = {cy, 0.0, sy};
  up = lx_v3_normalize(lx_v3_cross(right, forward));
}

struct LxScreenPoint { double x, y, z, inv_z; };

inline bool lx_project_cam_dim(LxVec3 p, int vw, int vh, LxScreenPoint& out) {
  auto& g = g_game();
  if (p.z < g.near_clip * 0.5) return false;
  const double fov = std::clamp(g.camera_fov, 20.0, 130.0);
  const double focal = (static_cast<double>(vh) * 0.5) / std::tan(fov * 0.5 * LX_DEG2RAD);
  const double inv_z = 1.0 / p.z;
  out.x = static_cast<double>(vw) * 0.5 + (p.x * focal * inv_z);
  out.y = static_cast<double>(vh) * 0.5 - (p.y * focal * inv_z);
  out.z = p.z;
  out.inv_z = inv_z;
  return std::isfinite(out.x) && std::isfinite(out.y) &&
         std::abs(out.x) <= 10000000.0 && std::abs(out.y) <= 10000000.0;
}

inline bool lx_project_cam(LxVec3 p, LxScreenPoint& out) {
  auto& g = g_game();
  return lx_project_cam_dim(p, g.width, g.height, out);
}

// Forward declaration so 2D draw calls auto-flush pending 3D frame before HUD overlay
void lx_flush_3d_pipeline();
inline void lx_ensure_3d_flushed() {
  if (g_game().in_3d_pass) lx_flush_3d_pipeline();
}

inline void lx_mark_hud_dirty(int y) {
  auto& gm = g_game();
  gm.hud_dirty = true;
  if (y < gm.hud_dirty_y0) gm.hud_dirty_y0 = y;
  if (y > gm.hud_dirty_y1) gm.hud_dirty_y1 = y;
}

inline void lx_blend_pixel(int64_t x, int64_t y, int64_t r, int64_t g, int64_t b, int64_t a) {
  auto& gm = g_game();
  if (!gm.initialized || x < 0 || y < 0 || x >= gm.width || y >= gm.height) return;
  if (a <= 0) return;
  int64_t cr = std::clamp<int64_t>(r, 0, 255);
  int64_t cg = std::clamp<int64_t>(g, 0, 255);
  int64_t cb = std::clamp<int64_t>(b, 0, 255);
  int64_t alpha = std::clamp<int64_t>(a, 0, 255);
  if (lityx_gl::is_active()) {
    size_t hi = (static_cast<size_t>(y) * static_cast<size_t>(gm.width) + static_cast<size_t>(x)) * 4;
    if (alpha >= 255 || gm.hud_rgba[hi + 3] == 0) {
      gm.hud_rgba[hi]     = static_cast<uint8_t>(cr);
      gm.hud_rgba[hi + 1] = static_cast<uint8_t>(cg);
      gm.hud_rgba[hi + 2] = static_cast<uint8_t>(cb);
      gm.hud_rgba[hi + 3] = static_cast<uint8_t>(alpha);
    } else {
      float sa = alpha / 255.0f;
      float da = gm.hud_rgba[hi + 3] / 255.0f;
      float oa = sa + da * (1.0f - sa);
      if (oa > 1e-4f) {
        gm.hud_rgba[hi]     = static_cast<uint8_t>(std::clamp((cr * sa + gm.hud_rgba[hi]     * da * (1.0f - sa)) / oa, 0.0f, 255.0f));
        gm.hud_rgba[hi + 1] = static_cast<uint8_t>(std::clamp((cg * sa + gm.hud_rgba[hi + 1] * da * (1.0f - sa)) / oa, 0.0f, 255.0f));
        gm.hud_rgba[hi + 2] = static_cast<uint8_t>(std::clamp((cb * sa + gm.hud_rgba[hi + 2] * da * (1.0f - sa)) / oa, 0.0f, 255.0f));
        gm.hud_rgba[hi + 3] = static_cast<uint8_t>(std::clamp(oa * 255.0f, 0.0f, 255.0f));
      }
    }
    gm.hud_has_pixels = true;
    lx_mark_hud_dirty(static_cast<int>(y));
    return;
  }
  size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(gm.width) + static_cast<size_t>(x)) * 3;
  if (alpha >= 255) {
    gm.rgb[idx] = static_cast<uint8_t>(cr);
    gm.rgb[idx + 1] = static_cast<uint8_t>(cg);
    gm.rgb[idx + 2] = static_cast<uint8_t>(cb);
    return;
  }
  int64_t inv = 255 - alpha;
  gm.rgb[idx] = static_cast<uint8_t>((cr * alpha + gm.rgb[idx] * inv) / 255);
  gm.rgb[idx + 1] = static_cast<uint8_t>((cg * alpha + gm.rgb[idx + 1] * inv) / 255);
  gm.rgb[idx + 2] = static_cast<uint8_t>((cb * alpha + gm.rgb[idx + 2] * inv) / 255);
}

inline void lx_put_hdr_depth_pixel(int x, int y, float inv_z, float hr, float hg, float hb) {
  auto& gm = g_game();
  if (x < 0 || y < 0 || x >= gm.render_w || y >= gm.render_h) return;
  const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(gm.render_w) + static_cast<size_t>(x);
  if (inv_z <= gm.inv_depth[idx]) return;
  gm.inv_depth[idx] = inv_z;
  const size_t ci = idx * 3;
  gm.hdr_rgb[ci] = hr;
  gm.hdr_rgb[ci + 1] = hg;
  gm.hdr_rgb[ci + 2] = hb;
}

inline void lx_draw_line_hdr_depth(const LxScreenPoint& a, const LxScreenPoint& b,
                                   float hr, float hg, float hb) {
  auto& gm = g_game();
  double dx = b.x - a.x;
  double dy = b.y - a.y;
  double steps_f = std::max(std::abs(dx), std::abs(dy));
  if (steps_f < 1.0) {
    lx_put_hdr_depth_pixel(static_cast<int>(a.x), static_cast<int>(a.y), static_cast<float>(a.inv_z), hr, hg, hb);
    return;
  }
  const int steps = std::min<int>(static_cast<int>(std::ceil(steps_f)), std::max(gm.render_w, gm.render_h) * 2);
  const double inv_s = 1.0 / static_cast<double>(steps);
  for (int i = 0; i <= steps; ++i) {
    const double t = static_cast<double>(i) * inv_s;
    const int px = static_cast<int>(std::lround(a.x + dx * t));
    const int py = static_cast<int>(std::lround(a.y + dy * t));
    const float iz = static_cast<float>(a.inv_z + (b.inv_z - a.inv_z) * t + 2e-4);
    lx_put_hdr_depth_pixel(px, py, iz, hr, hg, hb);
  }
}

struct LxClipVert {
  LxVec3 cam;
  LxVec3 world;
  LxVec3 normal;
  double u, v;
};

inline LxClipVert lx_lerp_clip_vert(const LxClipVert& a, const LxClipVert& b, double t) {
  return {
      lx_v3_lerp(a.cam, b.cam, t),
      lx_v3_lerp(a.world, b.world, t),
      lx_v3_lerp(a.normal, b.normal, t),
      a.u + (b.u - a.u) * t,
      a.v + (b.v - a.v) * t
  };
}

// Sutherland-Hodgman near-plane clipping preserving full vertex attributes
inline int lx_clip_poly_near_full(const LxClipVert* in_pts, int in_count, double near_z, LxClipVert* out_pts) {
  int out_count = 0;
  for (int i = 0; i < in_count; ++i) {
    const LxClipVert& curr = in_pts[i];
    const LxClipVert& prev = in_pts[(i + in_count - 1) % in_count];
    const bool curr_in = curr.cam.z >= near_z;
    const bool prev_in = prev.cam.z >= near_z;
    if (curr_in) {
      if (!prev_in) {
        const double denom = curr.cam.z - prev.cam.z;
        const double t = std::abs(denom) > 1e-9 ? (near_z - prev.cam.z) / denom : 0.0;
        out_pts[out_count++] = lx_lerp_clip_vert(prev, curr, t);
      }
      out_pts[out_count++] = curr;
    } else if (prev_in) {
      const double denom = curr.cam.z - prev.cam.z;
      const double t = std::abs(denom) > 1e-9 ? (near_z - prev.cam.z) / denom : 0.0;
      out_pts[out_count++] = lx_lerp_clip_vert(prev, curr, t);
    }
  }
  return out_count;
}

// Shadow-map orthographic light frame
struct LxShadowFrame {
  bool active = false;
  int res = 512;
  LxVec3 center{0, 0, 0};
  LxVec3 right{1, 0, 0};
  LxVec3 up{0, 1, 0};
  LxVec3 ldir{0, 1, 0}; // points toward light
  double half_extent = 24.0;
  double depth_min = -40.0;
  double depth_max = 40.0;

  void project(LxVec3 wp, double& sx, double& sy, double& sz) const {
    LxVec3 d{wp.x - center.x, wp.y - center.y, wp.z - center.z};
    double lx = lx_v3_dot(d, right);
    double ly = lx_v3_dot(d, up);
    double lz = lx_v3_dot(d, ldir); // larger = closer to light
    sx = (lx / half_extent * 0.5 + 0.5) * res;
    sy = (ly / half_extent * 0.5 + 0.5) * res;
    sz = (depth_max - lz) / (depth_max - depth_min); // 0 = closest to light, 1 = farthest
  }

  float sample_pcf(const std::vector<float>& smap, LxVec3 wp, double ndl) const {
    if (!active || smap.empty()) return 1.0f;
    double sx, sy, sz;
    project(wp, sx, sy, sz);
    if (sz < 0.0 || sz > 1.0) return 1.0f;
    int ix = static_cast<int>(std::floor(sx));
    int iy = static_cast<int>(std::floor(sy));
    if (ix < 1 || iy < 1 || ix >= res - 1 || iy >= res - 1) return 1.0f;
    // Slope-scaled bias prevents shadow acne while keeping contact shadows tight
    float bias = static_cast<float>(0.0045 + 0.009 * (1.0 - std::clamp(ndl, 0.0, 1.0)));
    float cur = static_cast<float>(sz) - bias;
    int lit = 0;
    for (int dy = -1; dy <= 1; ++dy) {
      int row = (iy + dy) * res;
      for (int dx = -1; dx <= 1; ++dx) {
        if (cur <= smap[row + ix + dx]) lit++;
      }
    }
    return static_cast<float>(lit) / 9.0f;
  }
};

inline void lx_raster_shadow_tri(std::vector<float>& smap, const LxShadowFrame& sf,
                                 LxVec3 w0, LxVec3 w1, LxVec3 w2) {
  double x0, y0, z0, x1, y1, z1, x2, y2, z2;
  sf.project(w0, x0, y0, z0);
  sf.project(w1, x1, y1, z1);
  sf.project(w2, x2, y2, z2);
  double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  if (std::abs(area) < 1e-4) return;
  int minx = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
  int maxx = std::min(sf.res - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
  int miny = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
  int maxy = std::min(sf.res - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
  if (minx > maxx || miny > maxy) return;
  double inv_area = 1.0 / area;
  double dx_w0 = (y1 - y2) * inv_area;
  double dy_w0 = (x2 - x1) * inv_area;
  double dx_w1 = (y2 - y0) * inv_area;
  double dy_w1 = (x0 - x2) * inv_area;
  double sx = minx + 0.5, sy = miny + 0.5;
  double rw0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * inv_area;
  double rw1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * inv_area;
  for (int y = miny; y <= maxy; ++y) {
    double bw0 = rw0, bw1 = rw1;
    size_t row = static_cast<size_t>(y) * static_cast<size_t>(sf.res);
    for (int x = minx; x <= maxx; ++x) {
      double bw2 = 1.0 - bw0 - bw1;
      if (bw0 >= -1e-5 && bw1 >= -1e-5 && bw2 >= -1e-5) {
        float dz = static_cast<float>(bw0 * z0 + bw1 * z1 + bw2 * z2);
        if (dz >= 0.0f && dz < smap[row + x]) smap[row + x] = dz;
      }
      bw0 += dx_w0;
      bw1 += dx_w1;
    }
    rw0 += dy_w0;
    rw1 += dy_w1;
  }
}

// Per-pixel PBR-inspired lighting + perspective-correct UV + PCF shadow + fog
inline void lx_raster_tri_hdr(const LxClipVert& v0, const LxClipVert& v1, const LxClipVert& v2,
                              const LxScreenPoint& a, const LxScreenPoint& b, const LxScreenPoint& c,
                              const LxFrameTri& tri, const LxShadowFrame& sf) {
  auto& g = g_game();
  if (g.wireframe) {
    float avg_z = static_cast<float>((a.z + b.z + c.z) / 3.0);
    float hr = lx_srgb_to_lin(static_cast<float>(tri.r / 255.0));
    float hg = lx_srgb_to_lin(static_cast<float>(tri.g / 255.0));
    float hb = lx_srgb_to_lin(static_cast<float>(tri.b / 255.0));
    if (g.fog_enabled && g.fog_end - g.fog_start > 1e-5) {
      float f = static_cast<float>(std::clamp((avg_z - g.fog_start) / (g.fog_end - g.fog_start), 0.0, 1.0));
      hr += (lx_srgb_to_lin(static_cast<float>(g.fog_r / 255.0)) - hr) * f;
      hg += (lx_srgb_to_lin(static_cast<float>(g.fog_g / 255.0)) - hg) * f;
      hb += (lx_srgb_to_lin(static_cast<float>(g.fog_b / 255.0)) - hb) * f;
    }
    lx_draw_line_hdr_depth(a, b, hr, hg, hb);
    lx_draw_line_hdr_depth(b, c, hr, hg, hb);
    lx_draw_line_hdr_depth(c, a, hr, hg, hb);
    g.tri_count++;
    return;
  }

  const double area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  if (std::abs(area) < 1e-6) return;

  int minx = std::max(0, static_cast<int>(std::floor(std::min({a.x, b.x, c.x}))));
  int maxx = std::min(g.render_w - 1, static_cast<int>(std::ceil(std::max({a.x, b.x, c.x}))));
  int miny = std::max(0, static_cast<int>(std::floor(std::min({a.y, b.y, c.y}))));
  int maxy = std::min(g.render_h - 1, static_cast<int>(std::ceil(std::max({a.y, b.y, c.y}))));
  if (minx > maxx || miny > maxy) return;

  const double inv_area = 1.0 / area;
  const double dx_w0 = (b.y - c.y) * inv_area;
  const double dy_w0 = (c.x - b.x) * inv_area;
  const double dx_w1 = (c.y - a.y) * inv_area;
  const double dy_w1 = (a.x - c.x) * inv_area;

  const double start_x = minx + 0.5;
  const double start_y = miny + 0.5;
  double row_w0 = ((b.x - start_x) * (c.y - start_y) - (b.y - start_y) * (c.x - start_x)) * inv_area;
  double row_w1 = ((c.x - start_x) * (a.y - start_y) - (c.y - start_y) * (a.x - start_x)) * inv_area;

  const double iz0 = a.inv_z, iz1 = b.inv_z, iz2 = c.inv_z;
  const double min_inv_z = g.far_clip > 0.0 ? (1.0 / g.far_clip) : 0.0;

  // Perspective-correct pre-multiplied attributes
  const double u0z = v0.u * iz0, u1z = v1.u * iz1, u2z = v2.u * iz2;
  const double v0z = v0.v * iz0, v1z = v1.v * iz1, v2z = v2.v * iz2;
  const double wx0z = v0.world.x * iz0, wx1z = v1.world.x * iz1, wx2z = v2.world.x * iz2;
  const double wy0z = v0.world.y * iz0, wy1z = v1.world.y * iz1, wy2z = v2.world.y * iz2;
  const double wz0z = v0.world.z * iz0, wz1z = v1.world.z * iz1, wz2z = v2.world.z * iz2;
  const double nx0z = v0.normal.x * iz0, nx1z = v1.normal.x * iz1, nx2z = v2.normal.x * iz2;
  const double ny0z = v0.normal.y * iz0, ny1z = v1.normal.y * iz1, ny2z = v2.normal.y * iz2;
  const double nz0z = v0.normal.z * iz0, nz1z = v1.normal.z * iz1, nz2z = v2.normal.z * iz2;

  const float base_r = lx_srgb_to_lin(static_cast<float>(tri.r / 255.0));
  const float base_g = lx_srgb_to_lin(static_cast<float>(tri.g / 255.0));
  const float base_b = lx_srgb_to_lin(static_cast<float>(tri.b / 255.0));

  const float fog_lr = lx_srgb_to_lin(static_cast<float>(g.fog_r / 255.0));
  const float fog_lg = lx_srgb_to_lin(static_cast<float>(g.fog_g / 255.0));
  const float fog_lb = lx_srgb_to_lin(static_cast<float>(g.fog_b / 255.0));
  const bool use_fog = g.fog_enabled && (g.fog_end - g.fog_start > 1e-5);
  const double fog_inv_span = use_fog ? 1.0 / (g.fog_end - g.fog_start) : 0.0;

  const float sky_amb_r = static_cast<float>(g.ambient_intensity * g.ambient_r);
  const float sky_amb_g = static_cast<float>(g.ambient_intensity * g.ambient_g);
  const float sky_amb_b = static_cast<float>(g.ambient_intensity * g.ambient_b);
  const float gnd_amb_r = sky_amb_r * 0.38f + 0.02f;
  const float gnd_amb_g = sky_amb_g * 0.34f + 0.02f;
  const float gnd_amb_b = sky_amb_b * 0.30f + 0.03f;

  const LxVec3 ldir = lx_v3_normalize({g.light_dx, g.light_dy, g.light_dz});
  const float sun_lr = static_cast<float>(g.light_r * g.light_intensity);
  const float sun_lg = static_cast<float>(g.light_g * g.light_intensity);
  const float sun_lb = static_cast<float>(g.light_b * g.light_intensity);

  const float rough = static_cast<float>(std::clamp(tri.roughness, 0.05, 1.0));
  const float metal = static_cast<float>(std::clamp(tri.metallic, 0.0, 1.0));
  const float emiss = static_cast<float>(std::max(0.0, tri.emissive));
  const float spec_pow = static_cast<float>(8.0 + (1.0 - rough) * (1.0 - rough) * 120.0);
  const float spec_strength = (0.14f + 0.72f * (1.0f - rough)) * (0.45f + 0.95f * metal);
  const bool has_tex = (tri.tex_id > 0 && static_cast<size_t>(tri.tex_id) < g.textures.size() &&
                        g.textures[static_cast<size_t>(tri.tex_id)].alive);

  for (int y = miny; y <= maxy; ++y) {
    double w0 = row_w0;
    double w1 = row_w1;
    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(g.render_w);
    for (int x = minx; x <= maxx; ++x) {
      const double w2 = 1.0 - w0 - w1;
      if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) {
        const float inv_z = static_cast<float>(w0 * iz0 + w1 * iz1 + w2 * iz2);
        if (inv_z > 1e-6f && inv_z >= min_inv_z) {
          const size_t idx = row_off + static_cast<size_t>(x);
          if (inv_z > g.inv_depth[idx]) {
            g.inv_depth[idx] = inv_z;
            const double z = 1.0 / static_cast<double>(inv_z);
            const double u = (w0 * u0z + w1 * u1z + w2 * u2z) * z;
            const double v = (w0 * v0z + w1 * v1z + w2 * v2z) * z;

            float alb_r = base_r, alb_g = base_g, alb_b = base_b;
            float micro_rough = rough;
            if (has_tex) {
              float tr, tg, tb;
              lx_sample_texture_lin(tri.tex_id, u, v, tr, tg, tb);
              alb_r *= tr;
              alb_g *= tg;
              alb_b *= tb;
            } else if (!tri.unlit) {
              // Subtle built-in procedural micro-surface detail so untextured geometry never looks like flat plastic
              double lu = u - std::floor(u);
              double lv = v - std::floor(v);
              double edge_dist = std::min({lu, 1.0 - lu, lv, 1.0 - lv});
              double bevel = edge_dist < 0.045 ? (0.88 + 0.12 * (edge_dist / 0.045)) : 1.0;
              double grain = 0.94 + 0.11 * std::sin(u * 25.1327 + v * 12.566) * std::cos(v * 31.4159 - u * 6.283);
              float detail = static_cast<float>(bevel * grain);
              alb_r *= detail;
              alb_g *= detail;
              alb_b *= detail;
              micro_rough = std::clamp(rough + static_cast<float>((1.0 - grain) * 0.15), 0.05f, 1.0f);
            }

            float out_r, out_g, out_b;
            if (tri.unlit) {
              float boost = 1.0f + emiss * 2.2f;
              out_r = alb_r * boost;
              out_g = alb_g * boost;
              out_b = alb_b * boost;
            } else {
              LxVec3 wp{
                  (w0 * wx0z + w1 * wx1z + w2 * wx2z) * z,
                  (w0 * wy0z + w1 * wy1z + w2 * wy2z) * z,
                  (w0 * wz0z + w1 * wz1z + w2 * wz2z) * z
              };
              LxVec3 n = lx_v3_normalize({
                  (w0 * nx0z + w1 * nx1z + w2 * nx2z) * z,
                  (w0 * ny0z + w1 * ny1z + w2 * ny2z) * z,
                  (w0 * nz0z + w1 * nz1z + w2 * nz2z) * z
              });
              LxVec3 view_dir = lx_v3_normalize({g.camera_x - wp.x, g.camera_y - wp.y, g.camera_z - wp.z});

              // Hemisphere ambient bounce (sky zenith vs ground bounce)
              float hemi = static_cast<float>(0.5 + 0.5 * n.y);
              float ar = gnd_amb_r + (sky_amb_r - gnd_amb_r) * hemi;
              float ag = gnd_amb_g + (sky_amb_g - gnd_amb_g) * hemi;
              float ab = gnd_amb_b + (sky_amb_b - gnd_amb_b) * hemi;
              float diff_scale = 1.0f - 0.58f * metal;

              out_r = alb_r * ar * diff_scale;
              out_g = alb_g * ag * diff_scale;
              out_b = alb_b * ab * diff_scale;

              // Shadowed directional sun + Blinn-Phong specular
              double ndl = std::max(0.0, lx_v3_dot(n, ldir));
              if (ndl > 0.0) {
                float shadow = sf.sample_pcf(g.shadow_map, wp, ndl);
                float df = static_cast<float>(ndl) * shadow * diff_scale;
                out_r += alb_r * df * sun_lr;
                out_g += alb_g * df * sun_lg;
                out_b += alb_b * df * sun_lb;

                LxVec3 hv = lx_v3_normalize(lx_v3_add(ldir, view_dir));
                float ndh = static_cast<float>(std::max(0.0, lx_v3_dot(n, hv)));
                float sp = std::pow(ndh, spec_pow * (1.0f - 0.25f * micro_rough)) * spec_strength * shadow;
                // Metallic surfaces tint specular highlights with their albedo
                float sr = (1.0f - metal) + metal * alb_r;
                float sg = (1.0f - metal) + metal * alb_g;
                float sb = (1.0f - metal) + metal * alb_b;
                out_r += sp * sr * sun_lr;
                out_g += sp * sg * sun_lg;
                out_b += sp * sb * sun_lb;
              }

              // Dynamic point lights (diffuse + subtle specular)
              for (const auto& pl : g.point_lights) {
                if (pl.radius <= 0.001) continue;
                LxVec3 to_l{pl.x - wp.x, pl.y - wp.y, pl.z - wp.z};
                double d2 = lx_v3_dot(to_l, to_l);
                double r2 = pl.radius * pl.radius;
                if (d2 >= r2) continue;
                double dist = std::sqrt(d2);
                float att = static_cast<float>(1.0 - (dist / pl.radius));
                att = att * att * static_cast<float>(pl.intensity);
                LxVec3 l = dist > 1e-6 ? lx_v3_scale(to_l, 1.0 / dist) : LxVec3{0.0, 1.0, 0.0};
                float pndl = static_cast<float>(std::max(0.0, lx_v3_dot(n, l)));
                float pcontrib = (0.12f + 0.88f * pndl) * att * diff_scale;
                out_r += alb_r * pcontrib * static_cast<float>(pl.r);
                out_g += alb_g * pcontrib * static_cast<float>(pl.g);
                out_b += alb_b * pcontrib * static_cast<float>(pl.b);
                if (pndl > 0.0f) {
                  LxVec3 phv = lx_v3_normalize(lx_v3_add(l, view_dir));
                  float psp = std::pow(static_cast<float>(std::max(0.0, lx_v3_dot(n, phv))), 28.0f) * att * spec_strength * 0.6f;
                  out_r += psp * static_cast<float>(pl.r);
                  out_g += psp * static_cast<float>(pl.g);
                  out_b += psp * static_cast<float>(pl.b);
                }
              }

              // Fresnel rim highlight for crisp 3D silhouette separation
              float ndv = static_cast<float>(std::max(0.0, lx_v3_dot(n, view_dir)));
              float fresnel = std::pow(1.0f - ndv, 3.0f) * (0.12f + 0.25f * metal + 0.14f * (1.0f - rough));
              out_r += fresnel * sky_amb_r * 0.85f;
              out_g += fresnel * sky_amb_g * 0.95f;
              out_b += fresnel * sky_amb_b * 1.15f;

              // Emissive HDR glow (triggers real bloom when > bloom_threshold!)
              if (emiss > 0.001f) {
                float eb = emiss * 2.4f;
                out_r += alb_r * eb;
                out_g += alb_g * eb;
                out_b += alb_b * eb;
              }
            }

            // Atmospheric perspective fog in linear HDR space
            if (use_fog) {
              float f = static_cast<float>(std::clamp((z - g.fog_start) * fog_inv_span, 0.0, 1.0));
              f = f * f * (3.0f - 2.0f * f); // smoothstep fog falloff
              out_r += (fog_lr - out_r) * f;
              out_g += (fog_lg - out_g) * f;
              out_b += (fog_lb - out_b) * f;
            }

            const size_t ci = idx * 3;
            g.hdr_rgb[ci] = out_r;
            g.hdr_rgb[ci + 1] = out_g;
            g.hdr_rgb[ci + 2] = out_b;
          }
        }
      }
      w0 += dx_w0;
      w1 += dx_w1;
    }
    row_w0 += dy_w0;
    row_w1 += dy_w1;
  }
  g.tri_count++;
}

inline void lx_apply_bloom_hdr() {
  auto& g = g_game();
  if (!g.bloom_enabled || g.bloom_intensity <= 0.001) return;
  const int rw = g.render_w, rh = g.render_h;
  const int bw = std::max(1, rw / 4);
  const int bh = std::max(1, rh / 4);
  const size_t bpx = static_cast<size_t>(bw) * static_cast<size_t>(bh);
  if (g.bloom_a.size() != bpx * 3) g.bloom_a.assign(bpx * 3, 0.0f);
  if (g.bloom_b.size() != bpx * 3) g.bloom_b.assign(bpx * 3, 0.0f);

  const float thresh = static_cast<float>(std::max(0.05, g.bloom_threshold));
  const float soft_knee = thresh * 0.45f;

  // 1) Downsample + soft bright-pass extract
  for (int y = 0; y < bh; ++y) {
    int sy0 = y * 4, sy1 = std::min(rh, sy0 + 4);
    for (int x = 0; x < bw; ++x) {
      int sx0 = x * 4, sx1 = std::min(rw, sx0 + 4);
      float sr = 0.0f, sg = 0.0f, sb = 0.0f;
      int cnt = 0;
      for (int sy = sy0; sy < sy1; sy += 2) {
        size_t roff = static_cast<size_t>(sy) * rw * 3;
        for (int sx = sx0; sx < sx1; sx += 2) {
          size_t ci = roff + sx * 3;
          float rr = g.hdr_rgb[ci], gg = g.hdr_rgb[ci + 1], bb = g.hdr_rgb[ci + 2];
          if (std::isfinite(rr) && std::isfinite(gg) && std::isfinite(bb)) {
            sr += std::max(0.0f, rr);
            sg += std::max(0.0f, gg);
            sb += std::max(0.0f, bb);
            cnt++;
          }
        }
      }
      if (cnt > 0) { float inv = 1.0f / cnt; sr *= inv; sg *= inv; sb *= inv; }
      float luma = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
      float weight = 0.0f;
      if (luma > thresh + soft_knee) {
        weight = (luma - thresh) / std::max(luma, 1e-4f);
      } else if (luma > thresh - soft_knee) {
        float d = luma - (thresh - soft_knee);
        float s = (d * d) / std::max(4.0f * soft_knee, 1e-4f);
        weight = s / std::max(luma, 1e-4f);
      }
      weight = std::min(weight, 1.5f);
      size_t bi = (static_cast<size_t>(y) * bw + x) * 3;
      g.bloom_a[bi] = sr * weight;
      g.bloom_a[bi + 1] = sg * weight;
      g.bloom_a[bi + 2] = sb * weight;
    }
  }

  // 2) Two passes of separable 7-tap Gaussian blur (H + V)
  constexpr float kW[4] = {0.266f, 0.215f, 0.114f, 0.038f};
  for (int pass = 0; pass < 2; ++pass) {
    // Horizontal
    for (int y = 0; y < bh; ++y) {
      size_t row = static_cast<size_t>(y) * bw;
      for (int x = 0; x < bw; ++x) {
        size_t ci = (row + x) * 3;
        float ar = g.bloom_a[ci] * kW[0];
        float ag = g.bloom_a[ci + 1] * kW[0];
        float ab = g.bloom_a[ci + 2] * kW[0];
        for (int k = 1; k <= 3; ++k) {
          int x0 = std::max(0, x - k);
          int x1 = std::min(bw - 1, x + k);
          size_t i0 = (row + x0) * 3;
          size_t i1 = (row + x1) * 3;
          ar += (g.bloom_a[i0] + g.bloom_a[i1]) * kW[k];
          ag += (g.bloom_a[i0 + 1] + g.bloom_a[i1 + 1]) * kW[k];
          ab += (g.bloom_a[i0 + 2] + g.bloom_a[i1 + 2]) * kW[k];
        }
        g.bloom_b[ci] = ar;
        g.bloom_b[ci + 1] = ag;
        g.bloom_b[ci + 2] = ab;
      }
    }
    // Vertical
    for (int y = 0; y < bh; ++y) {
      size_t row = static_cast<size_t>(y) * bw;
      for (int x = 0; x < bw; ++x) {
        size_t ci = (row + x) * 3;
        float ar = g.bloom_b[ci] * kW[0];
        float ag = g.bloom_b[ci + 1] * kW[0];
        float ab = g.bloom_b[ci + 2] * kW[0];
        for (int k = 1; k <= 3; ++k) {
          int y0 = std::max(0, y - k);
          int y1 = std::min(bh - 1, y + k);
          size_t i0 = (static_cast<size_t>(y0) * bw + x) * 3;
          size_t i1 = (static_cast<size_t>(y1) * bw + x) * 3;
          ar += (g.bloom_b[i0] + g.bloom_b[i1]) * kW[k];
          ag += (g.bloom_b[i0 + 1] + g.bloom_b[i1 + 1]) * kW[k];
          ab += (g.bloom_b[i0 + 2] + g.bloom_b[i1 + 2]) * kW[k];
        }
        g.bloom_a[ci] = ar;
        g.bloom_a[ci + 1] = ag;
        g.bloom_a[ci + 2] = ab;
      }
    }
  }

  // 3) Bilinear upsample + additive blend into HDR buffer
  const float intensity = static_cast<float>(g.bloom_intensity);
  const float sx_scale = static_cast<float>(bw) / static_cast<float>(rw);
  const float sy_scale = static_cast<float>(bh) / static_cast<float>(rh);
  for (int y = 0; y < rh; ++y) {
    float fy = std::clamp((y + 0.5f) * sy_scale - 0.5f, 0.0f, static_cast<float>(bh - 1));
    int y0 = static_cast<int>(fy), y1 = std::min(bh - 1, y0 + 1);
    float ty = fy - y0;
    size_t dst_row = static_cast<size_t>(y) * rw * 3;
    size_t br0 = static_cast<size_t>(y0) * bw * 3;
    size_t br1 = static_cast<size_t>(y1) * bw * 3;
    for (int x = 0; x < rw; ++x) {
      float fx = std::clamp((x + 0.5f) * sx_scale - 0.5f, 0.0f, static_cast<float>(bw - 1));
      int x0 = static_cast<int>(fx), x1 = std::min(bw - 1, x0 + 1);
      float tx = fx - x0;
      size_t i00 = br0 + x0 * 3, i10 = br0 + x1 * 3;
      size_t i01 = br1 + x0 * 3, i11 = br1 + x1 * 3;
      float r0 = g.bloom_a[i00] + (g.bloom_a[i10] - g.bloom_a[i00]) * tx;
      float r1 = g.bloom_a[i01] + (g.bloom_a[i11] - g.bloom_a[i01]) * tx;
      float g0 = g.bloom_a[i00 + 1] + (g.bloom_a[i10 + 1] - g.bloom_a[i00 + 1]) * tx;
      float g1 = g.bloom_a[i01 + 1] + (g.bloom_a[i11 + 1] - g.bloom_a[i01 + 1]) * tx;
      float b0 = g.bloom_a[i00 + 2] + (g.bloom_a[i10 + 2] - g.bloom_a[i00 + 2]) * tx;
      float b1 = g.bloom_a[i01 + 2] + (g.bloom_a[i11 + 2] - g.bloom_a[i01 + 2]) * tx;
      size_t di = dst_row + x * 3;
      g.hdr_rgb[di] += (r0 + (r1 - r0) * ty) * intensity;
      g.hdr_rgb[di + 1] += (g0 + (g1 - g0) * ty) * intensity;
      g.hdr_rgb[di + 2] += (b0 + (b1 - b0) * ty) * intensity;
    }
  }
}

// Fast luma-based FXAA edge smoothing on final RGB framebuffer
inline void lx_apply_fxaa() {
  auto& g = g_game();
  const int w = g.width, h = g.height;
  if (w < 4 || h < 4) return;
  const size_t sz = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
  if (g.aa_tmp.size() != sz) g.aa_tmp.resize(sz);
  std::memcpy(g.aa_tmp.data(), g.rgb.data(), sz);

  auto luma_at = [&](int x, int y) -> float {
    size_t i = (static_cast<size_t>(y) * w + x) * 3;
    return 0.299f * g.aa_tmp[i] + 0.587f * g.aa_tmp[i + 1] + 0.114f * g.aa_tmp[i + 2];
  };

  constexpr float edge_thresh_min = 10.0f;
  constexpr float edge_thresh_rel = 0.08f;

  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      float lM = luma_at(x, y);
      float lN = luma_at(x, y - 1);
      float lS = luma_at(x, y + 1);
      float lW = luma_at(x - 1, y);
      float lE = luma_at(x + 1, y);
      float lMin = std::min({lM, lN, lS, lW, lE});
      float lMax = std::max({lM, lN, lS, lW, lE});
      float range = lMax - lMin;
      if (range < std::max(edge_thresh_min, lMax * edge_thresh_rel)) continue;

      float lNW = luma_at(x - 1, y - 1);
      float lNE = luma_at(x + 1, y - 1);
      float lSW = luma_at(x - 1, y + 1);
      float lSE = luma_at(x + 1, y + 1);

      // Detect horizontal vs vertical edge orientation
      float edgeH = std::abs(-2.0f * lW + lNW + lSW) + 2.0f * std::abs(-2.0f * lM + lN + lS) + std::abs(-2.0f * lE + lNE + lSE);
      float edgeV = std::abs(-2.0f * lN + lNW + lNE) + 2.0f * std::abs(-2.0f * lM + lW + lE) + std::abs(-2.0f * lS + lSW + lSE);
      bool is_horz = (edgeH >= edgeV);

      float subpix = std::clamp(std::abs((lN + lS + lW + lE) * 0.25f - lM) / std::max(range, 1.0f), 0.0f, 1.0f);
      float blend = subpix * subpix * (3.0f - 2.0f * subpix) * 0.65f;

      int nx0 = is_horz ? x : x - 1;
      int ny0 = is_horz ? y - 1 : y;
      int nx1 = is_horz ? x : x + 1;
      int ny1 = is_horz ? y + 1 : y;

      float l0 = is_horz ? lN : lW;
      float l1 = is_horz ? lS : lE;
      bool pick0 = std::abs(l0 - lM) >= std::abs(l1 - lM);
      int px = pick0 ? nx0 : nx1;
      int py = pick0 ? ny0 : ny1;

      size_t iM = (static_cast<size_t>(y) * w + x) * 3;
      size_t iP = (static_cast<size_t>(py) * w + px) * 3;
      float inv = 1.0f - blend;
      g.rgb[iM]     = static_cast<uint8_t>(std::clamp(g.aa_tmp[iM]     * inv + g.aa_tmp[iP]     * blend, 0.0f, 255.0f));
      g.rgb[iM + 1] = static_cast<uint8_t>(std::clamp(g.aa_tmp[iM + 1] * inv + g.aa_tmp[iP + 1] * blend, 0.0f, 255.0f));
      g.rgb[iM + 2] = static_cast<uint8_t>(std::clamp(g.aa_tmp[iM + 2] * inv + g.aa_tmp[iP + 2] * blend, 0.0f, 255.0f));
    }
  }
}

void lx_flush_3d_pipeline() {
  auto& g = g_game();
  if (!g.initialized || !g.in_3d_pass) return;
  g.in_3d_pass = false;

  // ---- Fast Path: Hardware-Accelerated OpenGL 3.3 Core GPU Pipeline ----
  if (lityx_gl::is_active()) {
    // Sync only modified textures to GPU VRAM
    for (size_t i = 1; i < g.textures.size(); ++i) {
      auto& tex = g.textures[i];
      if (tex.alive && !tex.rgba.empty() && tex.gpu_uploaded_ver != tex.version) {
        if (lityx_gl::upload_texture(static_cast<int64_t>(i), tex.width, tex.height,
                                     tex.rgba.data(), tex.version)) {
          tex.gpu_uploaded_ver = tex.version;
        }
      }
    }

    g.gpu_tris_scratch.clear();
    g.gpu_tris_scratch.reserve(g.frame_tris.size());
    for (const auto& t : g.frame_tris) {
      lityx_gl::GpuTri gt{};
      float cr = static_cast<float>(t.r / 255.0);
      float cg = static_cast<float>(t.g / 255.0);
      float cb = static_cast<float>(t.b / 255.0);
      for (int k = 0; k < 3; ++k) {
        gt.v[k] = {
            static_cast<float>(t.p[k].x), static_cast<float>(t.p[k].y), static_cast<float>(t.p[k].z),
            static_cast<float>(t.n[k].x), static_cast<float>(t.n[k].y), static_cast<float>(t.n[k].z),
            static_cast<float>(t.u[k]),   static_cast<float>(t.v[k]),
            cr, cg, cb
        };
      }
      gt.mat.tex_id = t.tex_id;
      gt.mat.roughness = static_cast<float>(t.roughness);
      gt.mat.metallic = static_cast<float>(t.metallic);
      gt.mat.emissive = static_cast<float>(t.emissive);
      gt.mat.allow_cull = t.allow_cull;
      gt.mat.unlit = t.unlit;
      gt.mat.cast_shadow = t.cast_shadow;
      g.gpu_tris_scratch.push_back(gt);
    }

    g.gpu_lines_scratch.clear();
    g.gpu_lines_scratch.reserve(g.frame_lines.size());
    for (const auto& ln : g.frame_lines) {
      g.gpu_lines_scratch.push_back({
          static_cast<float>(ln.p0.x), static_cast<float>(ln.p0.y), static_cast<float>(ln.p0.z),
          static_cast<float>(ln.p1.x), static_cast<float>(ln.p1.y), static_cast<float>(ln.p1.z),
          static_cast<float>(ln.r / 255.0), static_cast<float>(ln.g / 255.0), static_cast<float>(ln.b / 255.0)
      });
    }

    g.gpu_pts_scratch.clear();
    g.gpu_pts_scratch.reserve(g.point_lights.size());
    for (const auto& pl : g.point_lights) {
      g.gpu_pts_scratch.push_back({
          static_cast<float>(pl.x), static_cast<float>(pl.y), static_cast<float>(pl.z),
          static_cast<float>(pl.radius),
          static_cast<float>(pl.r), static_cast<float>(pl.g), static_cast<float>(pl.b),
          static_cast<float>(pl.intensity)
      });
    }

    lityx_gl::GpuFrameParams p{};
    p.width = g.width;
    p.height = g.height;
    p.clear_r = g.clear_r; p.clear_g = g.clear_g; p.clear_b = g.clear_b;
    p.sky_drawn = g.sky_drawn_in_pass;
    p.sky_top_r = static_cast<float>(g.sky_top_r / 255.0);
    p.sky_top_g = static_cast<float>(g.sky_top_g / 255.0);
    p.sky_top_b = static_cast<float>(g.sky_top_b / 255.0);
    p.sky_bot_r = static_cast<float>(g.sky_bot_r / 255.0);
    p.sky_bot_g = static_cast<float>(g.sky_bot_g / 255.0);
    p.sky_bot_b = static_cast<float>(g.sky_bot_b / 255.0);
    p.cam_x = g.camera_x; p.cam_y = g.camera_y; p.cam_z = g.camera_z;
    p.cam_yaw = g.camera_yaw; p.cam_pitch = g.camera_pitch; p.cam_roll = g.camera_roll;
    p.cam_fov = g.camera_fov;
    p.near_clip = g.near_clip; p.far_clip = g.far_clip;
    p.backface_cull = g.backface_cull;
    p.wireframe = g.wireframe;
    p.aa_mode = g.aa_mode;
    p.shadows_enabled = g.shadows_enabled;
    p.shadow_res = g.shadow_res;
    p.bloom_enabled = g.bloom_enabled;
    p.bloom_threshold = static_cast<float>(g.bloom_threshold);
    p.bloom_intensity = static_cast<float>(g.bloom_intensity);
    p.tonemap_enabled = g.tonemap_enabled;
    p.ambient_intensity = static_cast<float>(g.ambient_intensity);
    p.ambient_r = static_cast<float>(g.ambient_r);
    p.ambient_g = static_cast<float>(g.ambient_g);
    p.ambient_b = static_cast<float>(g.ambient_b);
    p.light_dx = static_cast<float>(g.light_dx);
    p.light_dy = static_cast<float>(g.light_dy);
    p.light_dz = static_cast<float>(g.light_dz);
    p.light_r = static_cast<float>(g.light_r);
    p.light_g = static_cast<float>(g.light_g);
    p.light_b = static_cast<float>(g.light_b);
    p.light_intensity = static_cast<float>(g.light_intensity);
    p.point_lights = g.gpu_pts_scratch.empty() ? nullptr : g.gpu_pts_scratch.data();
    p.point_light_count = static_cast<int>(g.gpu_pts_scratch.size());
    p.fog_enabled = g.fog_enabled;
    p.fog_start = static_cast<float>(g.fog_start);
    p.fog_end = static_cast<float>(g.fog_end);
    p.fog_r = static_cast<float>(g.fog_r / 255.0);
    p.fog_g = static_cast<float>(g.fog_g / 255.0);
    p.fog_b = static_cast<float>(g.fog_b / 255.0);
    p.target_fps = g.target_fps;

    int64_t total_tris = static_cast<int64_t>(g.gpu_tris_scratch.size());
    for (const auto& md : g.gpu_mesh_draws) {
      if (md.mesh_id >= 0 && static_cast<size_t>(md.mesh_id) < g.meshes.size()) {
        total_tris += static_cast<int64_t>(g.meshes[static_cast<size_t>(md.mesh_id)].size());
      }
    }
    g.tri_count = total_tris;

    lityx_gl::render_3d_frame(
        p,
        g.gpu_tris_scratch.empty() ? nullptr : g.gpu_tris_scratch.data(),
        g.gpu_tris_scratch.size(),
        g.gpu_mesh_draws.empty() ? nullptr : g.gpu_mesh_draws.data(),
        g.gpu_mesh_draws.size(),
        g.gpu_lines_scratch.empty() ? nullptr : g.gpu_lines_scratch.data(),
        g.gpu_lines_scratch.size());

    g.frame_tris.clear();
    g.frame_lines.clear();
    g.gpu_mesh_draws.clear();
    g.sky_drawn_in_pass = false;
    g.frame_3d_rendered = true;
    return;
  }

  const int ss = (g.aa_mode == 2) ? 2 : 1;
  g.render_w = g.width * ss;
  g.render_h = g.height * ss;
  const size_t rpx = static_cast<size_t>(g.render_w) * static_cast<size_t>(g.render_h);
  if (g.hdr_rgb.size() != rpx * 3) g.hdr_rgb.resize(rpx * 3);
  if (g.inv_depth.size() != rpx) g.inv_depth.resize(rpx);
  std::fill(g.inv_depth.begin(), g.inv_depth.end(), 0.0f);

  // Seed HDR buffer from background rgb (sky / clear) converted to linear space
  for (int y = 0; y < g.height; ++y) {
    for (int x = 0; x < g.width; ++x) {
      size_t si = (static_cast<size_t>(y) * g.width + x) * 3;
      float lr = lx_srgb_to_lin(g.rgb[si] / 255.0f);
      float lg = lx_srgb_to_lin(g.rgb[si + 1] / 255.0f);
      float lb = lx_srgb_to_lin(g.rgb[si + 2] / 255.0f);
      if (ss == 1) {
        g.hdr_rgb[si] = lr;
        g.hdr_rgb[si + 1] = lg;
        g.hdr_rgb[si + 2] = lb;
      } else {
        for (int sy = 0; sy < ss; ++sy) {
          size_t roff = (static_cast<size_t>(y * ss + sy) * g.render_w + x * ss) * 3;
          for (int sx = 0; sx < ss; ++sx) {
            size_t di = roff + sx * 3;
            g.hdr_rgb[di] = lr;
            g.hdr_rgb[di + 1] = lg;
            g.hdr_rgb[di + 2] = lb;
          }
        }
      }
    }
  }

  // Add sun disc & atmospheric corona halo in HDR when sky was drawn
  if (g.sky_drawn_in_pass && g.light_intensity > 0.05) {
    LxVec3 ldir = lx_v3_normalize({g.light_dx, g.light_dy, g.light_dz});
    LxVec3 sun_world{g.camera_x + ldir.x * 120.0, g.camera_y + ldir.y * 120.0, g.camera_z + ldir.z * 120.0};
    LxVec3 sun_cam = lx_world_to_camera(sun_world);
    LxScreenPoint sp{};
    if (sun_cam.z > 1.0 && lx_project_cam_dim(sun_cam, g.render_w, g.render_h, sp)) {
      float rad = static_cast<float>(g.render_h) * 0.16f;
      if (rad >= 1.0f) {
      int minx = std::max(0, static_cast<int>(sp.x - rad));
      int maxx = std::min(g.render_w - 1, static_cast<int>(sp.x + rad));
      int miny = std::max(0, static_cast<int>(sp.y - rad));
      int maxy = std::min(g.render_h - 1, static_cast<int>(sp.y + rad));
      float inv_r2 = 1.0f / (rad * rad);
      for (int y = miny; y <= maxy; ++y) {
        float dy = static_cast<float>(y - sp.y);
        for (int x = minx; x <= maxx; ++x) {
          float dx = static_cast<float>(x - sp.x);
          float d2 = (dx * dx + dy * dy) * inv_r2;
          if (d2 >= 1.0f) continue;
          float halo = std::pow(1.0f - d2, 4.0f) * 0.85f;
          float core = d2 < 0.022f ? (1.0f - d2 / 0.022f) * 2.4f : 0.0f;
          float add = halo + core;
          size_t di = (static_cast<size_t>(y) * g.render_w + x) * 3;
          g.hdr_rgb[di] += add * static_cast<float>(g.light_r);
          g.hdr_rgb[di + 1] += add * static_cast<float>(g.light_g);
          g.hdr_rgb[di + 2] += add * static_cast<float>(g.light_b);
        }
      }
      }
    }
  }
  g.sky_drawn_in_pass = false;

  // PASS 1: Directional Orthographic Shadow Map
  LxShadowFrame sf{};
  if (g.shadows_enabled && !g.wireframe && !g.frame_tris.empty()) {
    sf.res = std::clamp(g.shadow_res, 128, 1024);
    sf.ldir = lx_v3_normalize({g.light_dx, g.light_dy, g.light_dz});
    if (std::abs(sf.ldir.y) < 0.99) {
      sf.right = lx_v3_normalize(lx_v3_cross({0, 1, 0}, sf.ldir));
    } else {
      sf.right = lx_v3_normalize(lx_v3_cross({0, 0, 1}, sf.ldir));
    }
    sf.up = lx_v3_normalize(lx_v3_cross(sf.ldir, sf.right));

    LxVec3 cam_fwd, cam_right, cam_up;
    lx_camera_basis(cam_fwd, cam_right, cam_up);
    sf.center = {g.camera_x + cam_fwd.x * 14.0, g.camera_y * 0.25, g.camera_z + cam_fwd.z * 14.0};
    sf.half_extent = 28.0;
    sf.depth_min = -48.0;
    sf.depth_max = 48.0;
    sf.active = true;

    const size_t spx = static_cast<size_t>(sf.res) * static_cast<size_t>(sf.res);
    if (g.shadow_map.size() != spx) g.shadow_map.assign(spx, 1.0f);
    else std::fill(g.shadow_map.begin(), g.shadow_map.end(), 1.0f);

    for (const auto& t : g.frame_tris) {
      if (!t.cast_shadow || t.unlit) continue;
      lx_raster_shadow_tri(g.shadow_map, sf, t.p[0], t.p[1], t.p[2]);
    }
  }

  // PASS 2: Perspective-correct HDR 3D rasterization
  g.tri_count = 0;
  for (const auto& t : g.frame_tris) {
    LxVec3 face_n = lx_v3_normalize(lx_v3_cross(lx_v3_sub(t.p[1], t.p[0]), lx_v3_sub(t.p[2], t.p[0])));
    LxVec3 view_vec{g.camera_x - t.p[0].x, g.camera_y - t.p[0].y, g.camera_z - t.p[0].z};
    double facing = lx_v3_dot(face_n, view_vec);
    if (t.allow_cull && g.backface_cull && !g.wireframe && facing <= 0.0) continue;

    LxVec3 n0 = t.n[0], n1 = t.n[1], n2 = t.n[2];
    if (!t.allow_cull && facing < 0.0) {
      n0 = lx_v3_scale(n0, -1.0);
      n1 = lx_v3_scale(n1, -1.0);
      n2 = lx_v3_scale(n2, -1.0);
    }

    LxClipVert vin[3] = {
        {lx_world_to_camera(t.p[0]), t.p[0], n0, t.u[0], t.v[0]},
        {lx_world_to_camera(t.p[1]), t.p[1], n1, t.u[1], t.v[1]},
        {lx_world_to_camera(t.p[2]), t.p[2], n2, t.u[2], t.v[2]}
    };
    if (vin[0].cam.z < g.near_clip && vin[1].cam.z < g.near_clip && vin[2].cam.z < g.near_clip) continue;
    if (vin[0].cam.z > g.far_clip && vin[1].cam.z > g.far_clip && vin[2].cam.z > g.far_clip) continue;

    LxClipVert clipped[6];
    int n = lx_clip_poly_near_full(vin, 3, g.near_clip, clipped);
    if (n < 3) continue;

    LxScreenPoint sp[6];
    bool ok = true;
    for (int i = 0; i < n; ++i) {
      if (!lx_project_cam_dim(clipped[i].cam, g.render_w, g.render_h, sp[i])) { ok = false; break; }
    }
    if (!ok) continue;

    for (int i = 1; i + 1 < n; ++i) {
      lx_raster_tri_hdr(clipped[0], clipped[i], clipped[i + 1], sp[0], sp[i], sp[i + 1], t, sf);
    }
  }

  // Depth-tested 3D lines (wireframes, lasers, grids)
  for (const auto& ln : g.frame_lines) {
    LxVec3 ca = lx_world_to_camera(ln.p0);
    LxVec3 cb = lx_world_to_camera(ln.p1);
    if (ca.z < g.near_clip && cb.z < g.near_clip) continue;
    if (ca.z > g.far_clip && cb.z > g.far_clip) continue;
    if (ca.z < g.near_clip) {
      double tt = (g.near_clip - ca.z) / (cb.z - ca.z);
      ca = lx_v3_lerp(ca, cb, tt);
    } else if (cb.z < g.near_clip) {
      double tt = (g.near_clip - cb.z) / (ca.z - cb.z);
      cb = lx_v3_lerp(cb, ca, tt);
    }
    LxScreenPoint pa{}, pb{};
    if (!lx_project_cam_dim(ca, g.render_w, g.render_h, pa) ||
        !lx_project_cam_dim(cb, g.render_w, g.render_h, pb)) continue;
    float hr = lx_srgb_to_lin(static_cast<float>(ln.r / 255.0)) * 1.15f;
    float hg = lx_srgb_to_lin(static_cast<float>(ln.g / 255.0)) * 1.15f;
    float hb = lx_srgb_to_lin(static_cast<float>(ln.b / 255.0)) * 1.15f;
    if (g.fog_enabled && g.fog_end - g.fog_start > 1e-5) {
      float f = static_cast<float>(std::clamp(((ca.z + cb.z) * 0.5 - g.fog_start) / (g.fog_end - g.fog_start), 0.0, 1.0));
      hr += (lx_srgb_to_lin(static_cast<float>(g.fog_r / 255.0)) - hr) * f;
      hg += (lx_srgb_to_lin(static_cast<float>(g.fog_g / 255.0)) - hg) * f;
      hb += (lx_srgb_to_lin(static_cast<float>(g.fog_b / 255.0)) - hb) * f;
    }
    lx_draw_line_hdr_depth(pa, pb, hr, hg, hb);
  }

  // PASS 3: HDR Bloom + ACES Filmic Tone Mapping + Vignette + Downsample/FXAA
  lx_apply_bloom_hdr();

  const float inv_w = g.width > 1 ? 1.0f / static_cast<float>(g.width) : 0.0f;
  const float inv_h = g.height > 1 ? 1.0f / static_cast<float>(g.height) : 0.0f;
  for (int y = 0; y < g.height; ++y) {
    float vy = (y + 0.5f) * inv_h * 2.0f - 1.0f;
    for (int x = 0; x < g.width; ++x) {
      float lr = 0.0f, lg = 0.0f, lb = 0.0f;
      if (ss == 1) {
        size_t si = (static_cast<size_t>(y) * g.width + x) * 3;
        lr = g.hdr_rgb[si];
        lg = g.hdr_rgb[si + 1];
        lb = g.hdr_rgb[si + 2];
      } else {
        // 2x2 SSAA box filter downsample
        size_t r0 = (static_cast<size_t>(y * 2) * g.render_w + x * 2) * 3;
        size_t r1 = (static_cast<size_t>(y * 2 + 1) * g.render_w + x * 2) * 3;
        lr = (g.hdr_rgb[r0]     + g.hdr_rgb[r0 + 3] + g.hdr_rgb[r1]     + g.hdr_rgb[r1 + 3]) * 0.25f;
        lg = (g.hdr_rgb[r0 + 1] + g.hdr_rgb[r0 + 4] + g.hdr_rgb[r1 + 1] + g.hdr_rgb[r1 + 4]) * 0.25f;
        lb = (g.hdr_rgb[r0 + 2] + g.hdr_rgb[r0 + 5] + g.hdr_rgb[r1 + 2] + g.hdr_rgb[r1 + 5]) * 0.25f;
      }

      if (!std::isfinite(lr)) lr = 0.0f;
      if (!std::isfinite(lg)) lg = 0.0f;
      if (!std::isfinite(lb)) lb = 0.0f;
      if (g.tonemap_enabled) {
        float vx = (x + 0.5f) * inv_w * 2.0f - 1.0f;
        float vig = 1.0f - 0.13f * std::clamp(vx * vx + vy * vy, 0.0f, 1.5f);
        lr = lx_aces_tonemap(lr * 1.12f) * vig;
        lg = lx_aces_tonemap(lg * 1.12f) * vig;
        lb = lx_aces_tonemap(lb * 1.12f) * vig;
      }

      size_t di = (static_cast<size_t>(y) * g.width + x) * 3;
      g.rgb[di]     = static_cast<uint8_t>(std::clamp(lx_lin_to_srgb(lr) * 255.0f + 0.5f, 0.0f, 255.0f));
      g.rgb[di + 1] = static_cast<uint8_t>(std::clamp(lx_lin_to_srgb(lg) * 255.0f + 0.5f, 0.0f, 255.0f));
      g.rgb[di + 2] = static_cast<uint8_t>(std::clamp(lx_lin_to_srgb(lb) * 255.0f + 0.5f, 0.0f, 255.0f));
    }
  }

  if (g.aa_mode == 1) {
    lx_apply_fxaa();
  }

  g.frame_tris.clear();
  g.frame_lines.clear();
}

// Triangle & line submission helpers (queue when inside begin_3d..end_3d, else flush immediately)
inline void lx_submit_tri_full(LxVec3 a, LxVec3 b, LxVec3 c,
                               LxVec3 na, LxVec3 nb, LxVec3 nc,
                               double ua, double va, double ub, double vb, double uc, double vc,
                               int64_t r, int64_t g_col, int64_t bl,
                               bool allow_cull, bool unlit = false, bool cast_shadow = true) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  LxFrameTri t{};
  t.p[0] = a; t.p[1] = b; t.p[2] = c;
  t.n[0] = na; t.n[1] = nb; t.n[2] = nc;
  t.u[0] = ua; t.v[0] = va;
  t.u[1] = ub; t.v[1] = vb;
  t.u[2] = uc; t.v[2] = vc;
  t.r = static_cast<double>(std::clamp<int64_t>(r, 0, 255));
  t.g = static_cast<double>(std::clamp<int64_t>(g_col, 0, 255));
  t.b = static_cast<double>(std::clamp<int64_t>(bl, 0, 255));
  t.tex_id = gm.bound_tex;
  t.roughness = gm.mat_roughness;
  t.metallic = gm.mat_metallic;
  t.emissive = gm.mat_emissive;
  t.allow_cull = allow_cull;
  t.unlit = unlit;
  t.cast_shadow = cast_shadow;
  if (!gm.in_3d_pass) {
    gm.in_3d_pass = true;
    gm.frame_tris.push_back(t);
    lx_flush_3d_pipeline();
  } else {
    gm.frame_tris.push_back(t);
  }
}

inline void lx_draw_triangle3d_ex(LxVec3 a, LxVec3 b, LxVec3 c,
                                  int64_t r, int64_t g_col, int64_t bl,
                                  bool allow_cull, bool unlit = false) {
  LxVec3 n = lx_v3_normalize(lx_v3_cross(lx_v3_sub(b, a), lx_v3_sub(c, a)));
  lx_submit_tri_full(a, b, c, n, n, n, 0.0, 0.0, 1.0, 0.0, 0.5, 1.0,
                     r, g_col, bl, allow_cull, unlit, true);
}

inline void lx_draw_quad3d_uv_n(LxVec3 a, LxVec3 b, LxVec3 c, LxVec3 d,
                                LxVec3 na, LxVec3 nb, LxVec3 nc, LxVec3 nd,
                                double ua, double va, double ub, double vb,
                                double uc, double vc, double ud, double vd,
                                int64_t r, int64_t g, int64_t bl, bool allow_cull,
                                bool unlit = false, bool cast_shadow = true) {
  lx_submit_tri_full(a, b, c, na, nb, nc, ua, va, ub, vb, uc, vc, r, g, bl, allow_cull, unlit, cast_shadow);
  lx_submit_tri_full(a, c, d, na, nc, nd, ua, va, uc, vc, ud, vd, r, g, bl, allow_cull, unlit, cast_shadow);
}

inline void lx_draw_quad3d_ex(LxVec3 a, LxVec3 b, LxVec3 c, LxVec3 d,
                              int64_t r, int64_t g, int64_t bl, bool allow_cull,
                              double u_scale = 1.0, double v_scale = 1.0, bool cast_shadow = true) {
  LxVec3 n = lx_v3_normalize(lx_v3_cross(lx_v3_sub(b, a), lx_v3_sub(c, a)));
  lx_draw_quad3d_uv_n(a, b, c, d, n, n, n, n,
                      0.0, 0.0, u_scale, 0.0, u_scale, v_scale, 0.0, v_scale,
                      r, g, bl, allow_cull, false, cast_shadow);
}

inline void lx_draw_quad3d(LxVec3 a, LxVec3 b, LxVec3 c, LxVec3 d, int64_t r, int64_t g, int64_t bl) {
  lx_draw_quad3d_ex(a, b, c, d, r, g, bl, true);
}

inline void lx_draw_line3d_internal(LxVec3 a, LxVec3 b, int64_t r, int64_t g_col, int64_t bl) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  LxFrameLine ln{a, b,
                 static_cast<double>(std::clamp<int64_t>(r, 0, 255)),
                 static_cast<double>(std::clamp<int64_t>(g_col, 0, 255)),
                 static_cast<double>(std::clamp<int64_t>(bl, 0, 255))};
  if (!gm.in_3d_pass) {
    gm.in_3d_pass = true;
    gm.frame_lines.push_back(ln);
    lx_flush_3d_pipeline();
  } else {
    gm.frame_lines.push_back(ln);
  }
}


inline int lx_key_name_to_vk(const std::string& k) {
  if (k.size() == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= '0' && k[0] <= '9'))) {
    return static_cast<unsigned char>(k[0]);
  }
  if (k == "SPACE") return 0x20;
  if (k == "LEFT") return 0x25;
  if (k == "UP") return 0x26;
  if (k == "RIGHT") return 0x27;
  if (k == "DOWN") return 0x28;
  if (k == "ESC" || k == "ESCAPE") return 0x1B;
  if (k == "ENTER" || k == "RETURN") return 0x0D;
  if (k == "SHIFT") return 0x10;
  if (k == "LSHIFT") return 0xA0;
  if (k == "RSHIFT") return 0xA1;
  if (k == "CTRL" || k == "CONTROL") return 0x11;
  if (k == "ALT") return 0x12;
  if (k == "TAB") return 0x09;
  if (k == "BACKSPACE") return 0x08;
  if (k == "DELETE" || k == "DEL") return 0x2E;
  if (k == "HOME") return 0x24;
  if (k == "END") return 0x23;
  if (k == "PGUP" || k == "PAGEUP") return 0x21;
  if (k == "PGDN" || k == "PAGEDOWN") return 0x22;
  if (k.size() >= 2 && k[0] == 'F') {
    int n = std::atoi(k.c_str() + 1);
    if (n >= 1 && n <= 12) return 0x70 + (n - 1);
  }
  return 0;
}

inline std::string lx_upper_key(const LxString* key) {
  std::string k = to_std_str(key);
  for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return k;
}

#ifdef _WIN32
inline void lx_enable_dpi_aware() {
  static bool done = false;
  if (done) return;
  done = true;
  HMODULE user32 = GetModuleHandleA("user32.dll");
  if (!user32) return;
  using SetDpiFn = BOOL(WINAPI*)();
  auto fn = reinterpret_cast<SetDpiFn>(GetProcAddress(user32, "SetProcessDPIAware"));
  if (fn) fn();
}

inline void lx_blit_bgra_to_dc(HWND hwnd, HDC hdc) {
  auto& gm = g_game();
  if (!gm.initialized || gm.bgra.size() != static_cast<size_t>(gm.width) * static_cast<size_t>(gm.height) * 4) return;
  RECT cr{};
  int cw = gm.width;
  int ch = gm.height;
  if (GetClientRect(hwnd, &cr)) {
    cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
    ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
  }
  BITMAPINFO bmi{};
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = gm.width;
  bmi.bmiHeader.biHeight = -gm.height;
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;
  SetStretchBltMode(hdc, COLORONCOLOR);
  StretchDIBits(hdc, 0, 0, cw, ch, 0, 0, gm.width, gm.height,
                gm.bgra.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
}

inline void lx_sync_rgb_to_bgra() {
  auto& gm = g_game();
  const size_t px_count = static_cast<size_t>(gm.width) * static_cast<size_t>(gm.height);
  if (gm.bgra.size() != px_count * 4) gm.bgra.assign(px_count * 4, 255);
  const uint8_t* src = gm.rgb.data();
  uint8_t* dst = gm.bgra.data();
  for (size_t i = 0; i < px_count; ++i) {
    dst[0] = src[2];
    dst[1] = src[1];
    dst[2] = src[0];
    dst[3] = 255;
    src += 3;
    dst += 4;
  }
}

LRESULT CALLBACK lx_win_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  auto& gm = g_game();
  switch (msg) {
    case WM_CLOSE:
      lityx_gl::shutdown();
      gm.open = false;
      gm.hwnd = nullptr;
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      lityx_gl::shutdown();
      gm.open = false;
      gm.hwnd = nullptr;
      PostQuitMessage(0);
      return 0;
    case WM_SIZE:
      lityx_gl::on_resize(LOWORD(lParam), HIWORD(lParam));
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_PAINT: {
      PAINTSTRUCT ps{};
      HDC hdc = BeginPaint(hwnd, &ps);
      if (hdc && !lityx_gl::is_active()) lx_blit_bgra_to_dc(hwnd, hdc);
      EndPaint(hwnd, &ps);
      return 0;
    }
    case WM_GETMINMAXINFO: {
      MINMAXINFO* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
      if (mmi) {
        mmi->ptMinTrackSize.x = 320;
        mmi->ptMinTrackSize.y = 240;
      }
      return 0;
    }
    case WM_SETCURSOR:
      if (LOWORD(lParam) == HTCLIENT) {
        SetCursor(gm.cursor_visible ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
        return TRUE;
      }
      break;
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN: {
      if (wParam < 256) gm.key_state[wParam] = true;
      if (wParam == VK_SHIFT) {
        if (GetAsyncKeyState(VK_LSHIFT) & 0x8000) gm.key_state[VK_LSHIFT] = true;
        if (GetAsyncKeyState(VK_RSHIFT) & 0x8000) gm.key_state[VK_RSHIFT] = true;
      }
      return 0;
    }
    case WM_KEYUP:
    case WM_SYSKEYUP: {
      if (wParam < 256) gm.key_state[wParam] = false;
      if (wParam == VK_SHIFT) {
        gm.key_state[VK_LSHIFT] = false;
        gm.key_state[VK_RSHIFT] = false;
      }
      return 0;
    }
    case WM_MOUSEMOVE: {
      RECT cr{};
      int cw = gm.width > 0 ? gm.width : 1;
      int ch = gm.height > 0 ? gm.height : 1;
      if (GetClientRect(hwnd, &cr)) {
        cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
        ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
      }
      if (gm.width <= 0 || gm.height <= 0) return 0;
      int cx = static_cast<int>(static_cast<int16_t>(LOWORD(lParam)));
      int cy = static_cast<int>(static_cast<int16_t>(HIWORD(lParam)));
      int64_t nx = std::clamp<int64_t>((static_cast<int64_t>(cx) * gm.width) / cw, 0, gm.width - 1);
      int64_t ny = std::clamp<int64_t>((static_cast<int64_t>(cy) * gm.height) / ch, 0, gm.height - 1);
      if (gm.first_mouse_move) {
        gm.prev_mouse_x = nx;
        gm.prev_mouse_y = ny;
        gm.first_mouse_move = false;
      }
      gm.mouse_x = nx;
      gm.mouse_y = ny;
      return 0;
    }
    case WM_MOUSEWHEEL: {
      gm.mouse_wheel_accum += GET_WHEEL_DELTA_WPARAM(wParam) / WHEEL_DELTA;
      return 0;
    }
    case WM_LBUTTONDOWN:
      gm.mouse_left = true;
      SetFocus(hwnd);
      return 0;
    case WM_LBUTTONUP:
      gm.mouse_left = false;
      return 0;
    case WM_RBUTTONDOWN:
      gm.mouse_right = true;
      return 0;
    case WM_RBUTTONUP:
      gm.mouse_right = false;
      return 0;
    case WM_MBUTTONDOWN:
      gm.mouse_middle = true;
      return 0;
    case WM_MBUTTONUP:
      gm.mouse_middle = false;
      return 0;
    case WM_KILLFOCUS:
      gm.mouse_left = false;
      gm.mouse_right = false;
      gm.mouse_middle = false;
      gm.key_state.fill(false);
      return 0;
    default:
      break;
  }
  return DefWindowProcA(hwnd, msg, wParam, lParam);
}
#endif

// 5x7 Unicode/Turkish bitmap glyphs live in lityx_utf8.hpp (lx_utf8::glyph_5x7_cp).

// ---- Pure C++17 SHA-256 ----
inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

std::string sha256_hex(const std::string& input) {
  static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<uint8_t> data(input.begin(), input.end());
  uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8;
  data.push_back(0x80);
  while ((data.size() % 64) != 56) data.push_back(0x00);
  for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));

  for (size_t off = 0; off < data.size(); off += 64) {
    uint32_t w[64]{};
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(data[off + i * 4]) << 24) |
             (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
             static_cast<uint32_t>(data[off + i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      hh = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (uint32_t v : h) oss << std::setw(8) << v;
  return oss.str();
}

} // namespace

extern "C" {

// ---- random ----
void lx_random_seed(int64_t seed) { stdlib_rng().seed(static_cast<uint64_t>(seed)); }

int64_t lx_random_int(int64_t lo, int64_t hi) {
  if (hi < lo) std::swap(lo, hi);
  std::uniform_int_distribution<int64_t> d(lo, hi);
  return d(stdlib_rng());
}

double lx_random_float(void) {
  std::uniform_real_distribution<double> d(0.0, 1.0);
  return d(stdlib_rng());
}

double lx_random_range(double lo, double hi) {
  if (hi < lo) std::swap(lo, hi);
  std::uniform_real_distribution<double> d(lo, hi);
  return d(stdlib_rng());
}

uint8_t lx_random_bool(void) { return (stdlib_rng()() & 1ULL) ? 1 : 0; }

uint8_t lx_random_chance(double prob) { return lx_random_float() < prob ? 1 : 0; }

LxString* lx_random_uuid(void) {
  uint64_t a = stdlib_rng()();
  uint64_t b = stdlib_rng()();
  a = (a & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
  b = (b & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx",
                static_cast<unsigned int>((a >> 32) & 0xFFFFFFFF),
                static_cast<unsigned int>((a >> 16) & 0xFFFF),
                static_cast<unsigned int>(a & 0xFFFF),
                static_cast<unsigned int>((b >> 48) & 0xFFFF),
                static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFULL));
  return lx_str_from_cstr(buf);
}

int64_t lx_random_choice(const LxArray* arr) {
  if (!arr || arr->length <= 0) return 0;
  int64_t idx = lx_random_int(0, arr->length - 1);
  return arr->items[idx];
}

LxArray* lx_random_shuffle(LxArray* arr) {
  if (!arr || arr->length <= 1) return arr;
  for (int64_t i = arr->length - 1; i > 0; --i) {
    int64_t j = lx_random_int(0, i);
    std::swap(arr->items[i], arr->items[j]);
  }
  return arr;
}

// ---- time ----
int64_t lx_time_now(void) {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

int64_t lx_time_unix(void) {
  using namespace std::chrono;
  return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

int64_t lx_time_mono_ns(void) {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

int64_t lx_time_mono_ms(void) {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void lx_time_sleep(int64_t ms) {
  if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

LxString* lx_time_iso(void) {
  std::string s = format_utc_ms(lx_time_now(), true);
  return lx_str_from_cstr(s.c_str());
}

LxString* lx_time_format(int64_t unix_ms) {
  std::string s = format_utc_ms(unix_ms, false);
  return lx_str_from_cstr(s.c_str());
}

// ---- os (hardware info, env, filesystem, process) ----
LxString* lx_os_name(void) {
#ifdef _WIN32
  return lx_str_from_cstr("windows");
#elif defined(__APPLE__)
  return lx_str_from_cstr("macos");
#else
  return lx_str_from_cstr("linux");
#endif
}

LxString* lx_os_arch(void) {
#if defined(__x86_64__) || defined(_M_X64)
  return lx_str_from_cstr("x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
  return lx_str_from_cstr("arm64");
#elif defined(__i386__) || defined(_M_IX86)
  return lx_str_from_cstr("x86");
#else
  return lx_str_from_cstr("unknown");
#endif
}

int64_t lx_os_cpu_count(void) {
  unsigned int n = std::thread::hardware_concurrency();
  return n > 0 ? static_cast<int64_t>(n) : 1;
}

int64_t lx_os_memory_mb(void) {
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    return static_cast<int64_t>(st.ullTotalPhys / (1024ULL * 1024ULL));
  }
  return 0;
#else
  std::ifstream ifs("/proc/meminfo");
  std::string key;
  uint64_t kb = 0;
  std::string unit;
  while (ifs >> key >> kb >> unit) {
    if (key == "MemTotal:") return static_cast<int64_t>(kb / 1024ULL);
  }
  return 0;
#endif
}

LxString* lx_os_hostname(void) {
#ifdef _WIN32
  char buf[256]{};
  DWORD sz = sizeof(buf);
  if (GetComputerNameA(buf, &sz)) return lx_str_from_cstr(buf);
  return lx_str_from_cstr("localhost");
#else
  char buf[256]{};
  if (gethostname(buf, sizeof(buf)) == 0) return lx_str_from_cstr(buf);
  return lx_str_from_cstr("localhost");
#endif
}

LxString* lx_os_user(void) {
  const char* u = std::getenv("USER");
  if (!u) u = std::getenv("USERNAME");
  return lx_str_from_cstr(u ? u : "user");
}

LxString* lx_os_cwd(void) {
  std::error_code ec;
  auto p = fs::current_path(ec);
  return lx_str_from_cstr(ec ? "." : p.string().c_str());
}

LxString* lx_os_env(const LxString* key) {
  if (!key) return lx_str_from_cstr("");
  const char* v = std::getenv(key->data);
  return lx_str_from_cstr(v ? v : "");
}

uint8_t lx_os_set_env(const LxString* key, const LxString* val) {
  if (!key) return 0;
#ifdef _WIN32
  return _putenv_s(key->data, val ? val->data : "") == 0 ? 1 : 0;
#else
  return setenv(key->data, val ? val->data : "", 1) == 0 ? 1 : 0;
#endif
}

int64_t lx_os_pid(void) {
#ifdef _WIN32
  return static_cast<int64_t>(_getpid());
#else
  return static_cast<int64_t>(getpid());
#endif
}

uint8_t lx_os_append_file(const LxString* path, const LxString* content) {
  if (!path) return 0;
  std::ofstream ofs(path->data, std::ios::binary | std::ios::app);
  if (!ofs) return 0;
  if (content && content->length > 0) ofs.write(content->data, content->length);
  return ofs.good() ? 1 : 0;
}

uint8_t lx_os_is_dir(const LxString* path) {
  if (!path) return 0;
  std::error_code ec;
  return fs::is_directory(path->data, ec) ? 1 : 0;
}

uint8_t lx_os_is_file(const LxString* path) {
  if (!path) return 0;
  std::error_code ec;
  return fs::is_regular_file(path->data, ec) ? 1 : 0;
}

int64_t lx_os_file_size(const LxString* path) {
  if (!path) return -1;
  std::error_code ec;
  auto sz = fs::file_size(path->data, ec);
  return ec ? -1 : static_cast<int64_t>(sz);
}

uint8_t lx_os_mkdir(const LxString* path) {
  if (!path) return 0;
  std::error_code ec;
  fs::create_directories(path->data, ec);
  return ec ? 0 : 1;
}

uint8_t lx_os_remove(const LxString* path) {
  if (!path) return 0;
  std::error_code ec;
  return fs::remove_all(path->data, ec) > 0 ? 1 : 0;
}

LxArray* lx_os_list_dir(const LxString* path) {
  LxArray* arr = lx_array_new(8, 1);
  if (!path) return arr;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(path->data, ec)) {
    std::string name = entry.path().filename().string();
    LxString* s = lx_str_from_cstr(name.c_str());
    lx_array_push(arr, static_cast<int64_t>(reinterpret_cast<intptr_t>(s)));
  }
  return arr;
}

LxString* lx_os_exec(const LxString* cmd) {
  if (!cmd) return lx_str_from_cstr("");
#ifdef _WIN32
  FILE* pipe = _popen(cmd->data, "r");
#else
  FILE* pipe = popen(cmd->data, "r");
#endif
  if (!pipe) return lx_str_from_cstr("");
  std::string out;
  char buf[512];
  while (std::fgets(buf, sizeof(buf), pipe) != nullptr) out += buf;
#ifdef _WIN32
  _pclose(pipe);
#else
  pclose(pipe);
#endif
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return lx_str_from_cstr(out.c_str());
}

int64_t lx_os_exec_code(const LxString* cmd) {
  if (!cmd) return -1;
  return static_cast<int64_t>(std::system(cmd->data));
}

// ---- json ----
LxDyn* lx_json_parse(const LxString* text) {
  if (!text) return lx_dyn_null();
  std::string src = to_std_str(text);
  JsonParser jp{src, 0};
  bool ok = true;
  LxDyn* val = jp.parse_value(ok);
  jp.skip_ws();
  if (!ok || jp.pos != src.size()) {
    std::fprintf(stderr, "JSONError: invalid JSON input near byte %zu\n", jp.pos);
    std::exit(1);
  }
  return val;
}

LxString* lx_json_stringify_dyn(const LxDyn* val) {
  std::string out;
  json_serialize_dyn(val, out, 0, 0);
  return lx_str_from_cstr(out.c_str());
}

LxString* lx_json_pretty_dyn(const LxDyn* val) {
  std::string out;
  json_serialize_dyn(val, out, 2, 0);
  return lx_str_from_cstr(out.c_str());
}

uint8_t lx_json_valid(const LxString* text) {
  if (!text) return 0;
  std::string src = to_std_str(text);
  JsonParser jp{src, 0};
  bool ok = true;
  (void)jp.parse_value(ok);
  jp.skip_ws();
  return (ok && jp.pos == src.size()) ? 1 : 0;
}

// ---- http ----
LxMap* lx_http_request(const LxString* method, const LxString* url,
                       const LxString* body, const LxMap* headers) {
  ensure_net_init();
  std::string m = method ? to_std_str(method) : "GET";
  std::string u_str = to_std_str(url);
  std::string b_str = body ? to_std_str(body) : "";
  ParsedUrl u = parse_url(u_str);
  if (!u.ok) {
    LxMap* err = lx_map_new(4);
    lx_map_set(err, lx_str_from_cstr("status"), lx_dyn_int(0));
    lx_map_set(err, lx_str_from_cstr("ok"), lx_dyn_bool(0));
    lx_map_set(err, lx_str_from_cstr("body"), lx_dyn_ptr(lx_str_from_cstr("Invalid URL")));
    return err;
  }

  if (u.scheme == "https") {
    std::string cmd = "curl -sS -i -X " + m + " \"" + u_str + "\"";
    if (!b_str.empty()) cmd += " -d '" + b_str + "'";
    LxString* cmd_s = lx_str_from_cstr(cmd.c_str());
    return parse_http_raw_response(to_std_str(lx_os_exec(cmd_s)));
  }

  struct addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(u.host.c_str(), u.port.c_str(), &hints, &res) != 0 || !res) {
    LxMap* err = lx_map_new(4);
    lx_map_set(err, lx_str_from_cstr("status"), lx_dyn_int(0));
    lx_map_set(err, lx_str_from_cstr("ok"), lx_dyn_bool(0));
    lx_map_set(err, lx_str_from_cstr("body"), lx_dyn_ptr(lx_str_from_cstr("DNS resolution failed")));
    return err;
  }

#ifdef _WIN32
  SOCKET sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  bool invalid = (sock == INVALID_SOCKET);
#else
  int sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  bool invalid = (sock < 0);
#endif
  if (invalid) {
    freeaddrinfo(res);
    LxMap* err = lx_map_new(4);
    lx_map_set(err, lx_str_from_cstr("status"), lx_dyn_int(0));
    lx_map_set(err, lx_str_from_cstr("ok"), lx_dyn_bool(0));
    lx_map_set(err, lx_str_from_cstr("body"), lx_dyn_ptr(lx_str_from_cstr("Socket error")));
    return err;
  }

  if (connect(sock, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif
    freeaddrinfo(res);
    LxMap* err = lx_map_new(4);
    lx_map_set(err, lx_str_from_cstr("status"), lx_dyn_int(0));
    lx_map_set(err, lx_str_from_cstr("ok"), lx_dyn_bool(0));
    lx_map_set(err, lx_str_from_cstr("body"), lx_dyn_ptr(lx_str_from_cstr("Connection refused")));
    return err;
  }
  freeaddrinfo(res);

  std::ostringstream req;
  req << m << " " << u.path << " HTTP/1.1\r\n"
      << "Host: " << u.host << ":" << u.port << "\r\n"
      << "User-Agent: Lityx/1.0\r\n"
      << "Connection: close\r\n";
  bool has_ct = false;
  if (headers) {
    for (int64_t i = 0; i < headers->length; ++i) {
      std::string hk = to_std_str(headers->entries[i].key);
      std::string hv = to_std_str(lx_dyn_to_str(headers->entries[i].val));
      if (hk == "Content-Type" || hk == "content-type") has_ct = true;
      req << hk << ": " << hv << "\r\n";
    }
  }
  if (!b_str.empty()) {
    if (!has_ct) req << "Content-Type: application/json\r\n";
    req << "Content-Length: " << b_str.size() << "\r\n";
  }
  req << "\r\n" << b_str;

  std::string payload = req.str();
  send(sock, payload.data(), static_cast<int>(payload.size()), 0);

  std::string raw;
  char buf[4096];
  for (;;) {
    int n = recv(sock, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
#ifdef _WIN32
  closesocket(sock);
#else
  close(sock);
#endif
  return parse_http_raw_response(raw);
}

LxMap* lx_http_get(const LxString* url) {
  return lx_http_request(lx_str_from_cstr("GET"), url, lx_str_from_cstr(""), nullptr);
}

LxMap* lx_http_post(const LxString* url, const LxString* body, const LxString* content_type) {
  LxMap* hdrs = lx_map_new(2);
  if (content_type && content_type->length > 0) {
    lx_map_set(hdrs, lx_str_from_cstr("Content-Type"), lx_dyn_ptr(const_cast<LxString*>(content_type)));
  }
  return lx_http_request(lx_str_from_cstr("POST"), url, body, hdrs);
}

uint8_t lx_http_download(const LxString* url, const LxString* dest_path) {
  LxMap* res = lx_http_get(url);
  LxDyn* ok_v = lx_map_get(res, lx_str_from_cstr("ok"));
  if (!lx_dyn_to_bool(ok_v)) return 0;
  LxString* body = lx_dyn_to_str(lx_map_get(res, lx_str_from_cstr("body")));
  return lx_io_write_file(dest_path, body);
}

uint8_t lx_http_serve_once(int64_t port, int64_t status, const LxString* body,
                           const LxString* content_type) {
  ensure_net_init();
#ifdef _WIN32
  SOCKET srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv == INVALID_SOCKET) return 0;
#else
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv < 0) return 0;
#endif
  int opt = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 4) != 0) {
#ifdef _WIN32
    closesocket(srv);
#else
    close(srv);
#endif
    return 0;
  }
#ifdef _WIN32
  SOCKET cli = accept(srv, nullptr, nullptr);
  if (cli != INVALID_SOCKET) {
#else
  int cli = accept(srv, nullptr, nullptr);
  if (cli >= 0) {
#endif
    char rbuf[2048];
    (void)recv(cli, rbuf, sizeof(rbuf), 0);
    std::string b = to_std_str(body);
    std::string ct = content_type && content_type->length > 0 ? to_std_str(content_type) : "text/plain";
    std::ostringstream resp;
    resp << "HTTP/1.1 " << status << " OK\r\n"
         << "Content-Type: " << ct << "\r\n"
         << "Content-Length: " << b.size() << "\r\n"
         << "Connection: close\r\n\r\n"
         << b;
    std::string rstr = resp.str();
    send(cli, rstr.data(), static_cast<int>(rstr.size()), 0);
#ifdef _WIN32
    closesocket(cli);
#else
    close(cli);
#endif
  }
#ifdef _WIN32
  closesocket(srv);
#else
  close(srv);
#endif
  return 1;
}

LxString* lx_http_url_encode(const LxString* s) {
  std::string in = to_std_str(s);
  std::ostringstream out;
  out << std::hex << std::uppercase;
  for (unsigned char c : in) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out << static_cast<char>(c);
    } else {
      out << '%' << std::setw(2) << std::setfill('0') << static_cast<int>(c);
    }
  }
  return lx_str_from_cstr(out.str().c_str());
}

LxString* lx_http_url_decode(const LxString* s) {
  std::string in = to_std_str(s);
  std::string out;
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] == '%' && i + 2 < in.size()) {
      unsigned int v = 0;
      std::sscanf(in.substr(i + 1, 2).c_str(), "%x", &v);
      out.push_back(static_cast<char>(v));
      i += 2;
    } else if (in[i] == '+') {
      out.push_back(' ');
    } else {
      out.push_back(in[i]);
    }
  }
  return lx_str_from_cstr(out.c_str());
}

// ---- ligame 2D & 3D Game Engine ----
uint8_t lx_ligame_init(const LxString* title, int64_t width, int64_t height) {
  auto& g = g_game();
  g.width = width > 0 ? static_cast<int>(std::min<int64_t>(width, 4096)) : 640;
  g.height = height > 0 ? static_cast<int>(std::min<int64_t>(height, 4096)) : 480;
  g.title = to_std_str(title);
  if (g.title.empty()) g.title = "Lityx Game";
  const size_t pixel_count = static_cast<size_t>(g.width) * static_cast<size_t>(g.height);
  g.rgb.assign(pixel_count * 3, 0);
  g.inv_depth.assign(pixel_count, 0.0f);
  g.hud_rgba.assign(pixel_count * 4, 0);
  g.hud_dirty = false;
  g.hud_has_pixels = false;
  g.hud_dirty_y0 = g.height;
  g.hud_dirty_y1 = -1;
  g.frame_3d_rendered = false;
  g.in_3d_pass = false;
  g.sky_drawn_in_pass = false;
  g.frame_tris.clear();
  g.frame_lines.clear();
  g.gpu_mesh_draws.clear();
  g.initialized = true;
  g.open = true;
  g.frame_count = 0;
  g.tri_count = 0;
  g.key_state.fill(false);
  g.prev_key_state.fill(false);
  g.mock_keys.clear();
  g.prev_mock_keys.clear();
  g.mouse_left = g.mouse_right = g.mouse_middle = false;
  g.mouse_x = g.mouse_y = g.prev_mouse_x = g.prev_mouse_y = 0;
  g.mouse_dx = 0;
  g.mouse_dy = 0;
  g.mouse_wheel_accum = 0;
  g.mouse_wheel_frame = 0;
  g.first_mouse_move = true;
  g.start_tp = std::chrono::steady_clock::now();
  g.last_frame_tp = g.start_tp;
#ifdef _WIN32
  g.bgra.assign(pixel_count * 4, 0);
  for (size_t i = 0; i < pixel_count; ++i) g.bgra[i * 4 + 3] = 255;

  if (!g.headless && g.hwnd == nullptr) {
    lx_enable_dpi_aware();
    // Drain any stale WM_QUIT from a previous close() in the same process
    MSG stale{};
    while (PeekMessageA(&stale, nullptr, WM_QUIT, WM_QUIT, PM_REMOVE)) {}

    HINSTANCE hi = GetModuleHandleA(nullptr);
    static bool cls_registered = false;
    if (!cls_registered) {
      WNDCLASSEXA wc{};
      wc.cbSize = sizeof(WNDCLASSEXA);
      wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
      wc.lpfnWndProc = lx_win_proc;
      wc.hInstance = hi;
      wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
      wc.hIcon = LoadIconA(nullptr, IDI_APPLICATION);
      wc.hIconSm = LoadIconA(nullptr, IDI_APPLICATION);
      wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
      wc.lpszClassName = "LityxGameWindow";
      if (!RegisterClassExA(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        std::fprintf(stderr, "[LiGame] RegisterClassExA failed (err=%lu)\n", GetLastError());
        OutputDebugStringA("[LiGame] RegisterClassExA failed\n");
        g.open = false;
        return 0;
      }
      cls_registered = true;
    }

    RECT rc{0, 0, g.width, g.height};
    DWORD style = WS_OVERLAPPEDWINDOW;
    AdjustWindowRect(&rc, style, FALSE);
    int win_w = rc.right - rc.left;
    int win_h = rc.bottom - rc.top;
    RECT wa{};
    int pos_x = CW_USEDEFAULT, pos_y = CW_USEDEFAULT;
    if (SystemParametersInfoA(SPI_GETWORKAREA, 0, &wa, 0)) {
      int wa_w = wa.right - wa.left;
      int wa_h = wa.bottom - wa.top;
      pos_x = wa.left + std::max(0, (wa_w - win_w) / 2);
      pos_y = wa.top + std::max(0, (wa_h - win_h) / 2);
    } else {
      int scr_w = GetSystemMetrics(SM_CXSCREEN);
      int scr_h = GetSystemMetrics(SM_CYSCREEN);
      pos_x = scr_w > win_w ? (scr_w - win_w) / 2 : 0;
      pos_y = scr_h > win_h ? (scr_h - win_h) / 2 : 0;
    }

    g.hwnd = CreateWindowExA(WS_EX_APPWINDOW, "LityxGameWindow", g.title.c_str(),
                             style | WS_VISIBLE,
                             pos_x, pos_y, win_w, win_h,
                             nullptr, nullptr, hi, nullptr);
    if (!g.hwnd) {
      DWORD err = GetLastError();
      std::fprintf(stderr, "[LiGame] CreateWindowExA failed (err=%lu)\n", err);
      OutputDebugStringA("[LiGame] CreateWindowExA failed\n");
      g.open = false;
      return 0;
    }
    // Force show/activate even if parent process passed SW_HIDE in STARTUPINFO
    ShowWindow(g.hwnd, SW_SHOWNORMAL);
    ShowWindow(g.hwnd, SW_SHOW);
    SetWindowPos(g.hwnd, HWND_TOP, pos_x, pos_y, win_w, win_h, SWP_SHOWWINDOW);
    BringWindowToTop(g.hwnd);
    UpdateWindow(g.hwnd);
    SetForegroundWindow(g.hwnd);
    SetFocus(g.hwnd);
    if (lityx_gl::init(g.hwnd, g.width, g.height)) {
      std::string gl_msg = "[LiGame GPU] " + std::string(lityx_gl::renderer_info());
      std::fprintf(stderr, "%s\n", gl_msg.c_str());
      OutputDebugStringA((gl_msg + "\n").c_str());
    } else {
      std::fprintf(stderr, "[LiGame] OpenGL 3.3 unavailable, using software rasterizer.\n");
    }
    MSG msg{};
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) {
        g.open = false;
        break;
      }
      TranslateMessage(&msg);
      DispatchMessageA(&msg);
    }
  }
#endif
  return g.open ? 1 : 0;
}

void lx_ligame_set_headless(uint8_t headless) { g_game().headless = (headless != 0); }

void lx_ligame_set_title(const LxString* title) {
  auto& gm = g_game();
  gm.title = to_std_str(title);
#ifdef _WIN32
  if (gm.hwnd && !gm.headless) SetWindowTextA(gm.hwnd, gm.title.c_str());
#endif
}

void lx_ligame_set_cursor(uint8_t visible) {
  auto& gm = g_game();
  gm.cursor_visible = (visible != 0);
#ifdef _WIN32
  if (gm.hwnd && !gm.headless) {
    POINT pt{};
    GetCursorPos(&pt);
    ScreenToClient(gm.hwnd, &pt);
    RECT cr{};
    if (GetClientRect(gm.hwnd, &cr) && PtInRect(&cr, pt)) {
      SetCursor(gm.cursor_visible ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
    }
  }
#endif
}

void lx_ligame_limit_fps(int64_t target_fps) {
  g_game().target_fps = target_fps > 0 ? static_cast<int>(std::min<int64_t>(target_fps, 240)) : 0;
}

uint8_t lx_ligame_is_open(void) { return g_game().open ? 1 : 0; }

void lx_ligame_pixel(int64_t x, int64_t y, int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  if (gm.in_3d_pass) lx_flush_3d_pipeline();
  if (x < 0 || y < 0 || x >= gm.width || y >= gm.height) return;
  uint8_t cr = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  uint8_t cg = static_cast<uint8_t>(std::clamp<int64_t>(g, 0, 255));
  uint8_t cb = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
  if (lityx_gl::is_active()) {
    size_t hi = (static_cast<size_t>(y) * static_cast<size_t>(gm.width) + static_cast<size_t>(x)) * 4;
    gm.hud_rgba[hi] = cr;
    gm.hud_rgba[hi + 1] = cg;
    gm.hud_rgba[hi + 2] = cb;
    gm.hud_rgba[hi + 3] = 255;
    gm.hud_has_pixels = true;
    lx_mark_hud_dirty(static_cast<int>(y));
    return;
  }
  size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(gm.width) + static_cast<size_t>(x)) * 3;
  gm.rgb[idx] = cr;
  gm.rgb[idx + 1] = cg;
  gm.rgb[idx + 2] = cb;
}

void lx_ligame_clear(int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  gm.frame_tris.clear();
  gm.frame_lines.clear();
  gm.gpu_mesh_draws.clear();
  gm.sky_drawn_in_pass = false;
  gm.frame_3d_rendered = false;
  uint8_t cr = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  uint8_t cg = static_cast<uint8_t>(std::clamp<int64_t>(g, 0, 255));
  uint8_t cb = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
  gm.clear_r = cr / 255.0f;
  gm.clear_g = cg / 255.0f;
  gm.clear_b = cb / 255.0f;
  if (lityx_gl::is_active()) {
    if (gm.hud_has_pixels) {
      std::memset(gm.hud_rgba.data(), 0, gm.hud_rgba.size());
      gm.hud_has_pixels = false;
      gm.hud_dirty = true;
      gm.hud_dirty_y0 = 0;
      gm.hud_dirty_y1 = gm.height - 1;
    }
    return;
  }
  uint8_t* p = gm.rgb.data();
  const size_t total = static_cast<size_t>(gm.width) * static_cast<size_t>(gm.height);
  for (size_t i = 0; i < total; ++i) {
    p[0] = cr; p[1] = cg; p[2] = cb;
    p += 3;
  }
}

void lx_ligame_rect(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized || w <= 0 || h <= 0) return;
  if (gm.in_3d_pass) lx_flush_3d_pipeline();
  int64_t x0 = std::max<int64_t>(0, x), y0 = std::max<int64_t>(0, y);
  int64_t x1 = std::min<int64_t>(gm.width, x + w), y1 = std::min<int64_t>(gm.height, y + h);
  if (x0 >= x1 || y0 >= y1) return;
  uint8_t cr = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  uint8_t cg = static_cast<uint8_t>(std::clamp<int64_t>(g, 0, 255));
  uint8_t cb = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
  if (lityx_gl::is_active()) {
    for (int64_t py = y0; py < y1; ++py) {
      size_t hi = (static_cast<size_t>(py) * static_cast<size_t>(gm.width) + static_cast<size_t>(x0)) * 4;
      for (int64_t px = x0; px < x1; ++px) {
        gm.hud_rgba[hi] = cr; gm.hud_rgba[hi + 1] = cg; gm.hud_rgba[hi + 2] = cb; gm.hud_rgba[hi + 3] = 255;
        hi += 4;
      }
    }
    gm.hud_has_pixels = true;
    lx_mark_hud_dirty(static_cast<int>(y0));
    lx_mark_hud_dirty(static_cast<int>(y1 - 1));
    return;
  }
  for (int64_t py = y0; py < y1; ++py) {
    size_t idx = (static_cast<size_t>(py) * static_cast<size_t>(gm.width) + static_cast<size_t>(x0)) * 3;
    for (int64_t px = x0; px < x1; ++px) {
      gm.rgb[idx] = cr; gm.rgb[idx + 1] = cg; gm.rgb[idx + 2] = cb;
      idx += 3;
    }
  }
}

void lx_ligame_rect_alpha(int64_t x, int64_t y, int64_t w, int64_t h,
                          int64_t r, int64_t g, int64_t b, int64_t a) {
  auto& gm = g_game();
  if (!gm.initialized || w <= 0 || h <= 0 || a <= 0) return;
  if (gm.in_3d_pass) lx_flush_3d_pipeline();
  int64_t x0 = std::max<int64_t>(0, x), y0 = std::max<int64_t>(0, y);
  int64_t x1 = std::min<int64_t>(gm.width, x + w), y1 = std::min<int64_t>(gm.height, y + h);
  for (int64_t py = y0; py < y1; ++py) {
    for (int64_t px = x0; px < x1; ++px) lx_blend_pixel(px, py, r, g, b, a);
  }
}

void lx_ligame_rect_outline(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b) {
  if (w <= 0 || h <= 0) return;
  lx_ligame_rect(x, y, w, 1, r, g, b);
  if (h > 1) lx_ligame_rect(x, y + h - 1, w, 1, r, g, b);
  if (h > 2) {
    lx_ligame_rect(x, y + 1, 1, h - 2, r, g, b);
    if (w > 1) lx_ligame_rect(x + w - 1, y + 1, 1, h - 2, r, g, b);
  }
}

void lx_ligame_rounded_rect(int64_t x, int64_t y, int64_t w, int64_t h,
                            int64_t radius, int64_t r, int64_t g, int64_t b) {
  if (w <= 0 || h <= 0) return;
  int64_t rad = std::clamp<int64_t>(radius, 0, std::min(w, h) / 2);
  if (rad <= 0) { lx_ligame_rect(x, y, w, h, r, g, b); return; }
  lx_ligame_rect(x + rad, y, w - 2 * rad, h, r, g, b);
  lx_ligame_rect(x, y + rad, rad, h - 2 * rad, r, g, b);
  lx_ligame_rect(x + w - rad, y + rad, rad, h - 2 * rad, r, g, b);
  const int64_t r2 = rad * rad;
  for (int64_t dy = -rad; dy <= rad; ++dy) {
    for (int64_t dx = -rad; dx <= rad; ++dx) {
      if (dx * dx + dy * dy <= r2) {
        if (dx <= 0 && dy <= 0) lx_ligame_pixel(x + rad + dx, y + rad + dy, r, g, b);
        if (dx >= 0 && dy <= 0) lx_ligame_pixel(x + w - rad - 1 + dx, y + rad + dy, r, g, b);
        if (dx <= 0 && dy >= 0) lx_ligame_pixel(x + rad + dx, y + h - rad - 1 + dy, r, g, b);
        if (dx >= 0 && dy >= 0) lx_ligame_pixel(x + w - rad - 1 + dx, y + h - rad - 1 + dy, r, g, b);
      }
    }
  }
}

void lx_ligame_gradient_rect(int64_t x, int64_t y, int64_t w, int64_t h,
                             int64_t r1, int64_t g1, int64_t b1,
                             int64_t r2, int64_t g2, int64_t b2, uint8_t vertical) {
  auto& gm = g_game();
  if (!gm.initialized || w <= 0 || h <= 0) return;
  if (vertical) {
    for (int64_t py = 0; py < h; ++py) {
      double t = h > 1 ? static_cast<double>(py) / static_cast<double>(h - 1) : 0.0;
      int64_t rr = static_cast<int64_t>(r1 + (r2 - r1) * t);
      int64_t gg = static_cast<int64_t>(g1 + (g2 - g1) * t);
      int64_t bb = static_cast<int64_t>(b1 + (b2 - b1) * t);
      lx_ligame_rect(x, y + py, w, 1, rr, gg, bb);
    }
  } else {
    for (int64_t px = 0; px < w; ++px) {
      double t = w > 1 ? static_cast<double>(px) / static_cast<double>(w - 1) : 0.0;
      int64_t rr = static_cast<int64_t>(r1 + (r2 - r1) * t);
      int64_t gg = static_cast<int64_t>(g1 + (g2 - g1) * t);
      int64_t bb = static_cast<int64_t>(b1 + (b2 - b1) * t);
      lx_ligame_rect(x + px, y, 1, h, rr, gg, bb);
    }
  }
}

void lx_ligame_circle(int64_t cx, int64_t cy, int64_t radius, int64_t r, int64_t g, int64_t b) {
  if (radius < 0) return;
  int64_t r2 = radius * radius;
  for (int64_t dy = -radius; dy <= radius; ++dy) {
    for (int64_t dx = -radius; dx <= radius; ++dx) {
      if (dx * dx + dy * dy <= r2) lx_ligame_pixel(cx + dx, cy + dy, r, g, b);
    }
  }
}

void lx_ligame_circle_outline(int64_t cx, int64_t cy, int64_t radius, int64_t r, int64_t g, int64_t b) {
  if (radius <= 0) { lx_ligame_pixel(cx, cy, r, g, b); return; }
  int64_t x = radius, y = 0, err = 1 - radius;
  while (x >= y) {
    lx_ligame_pixel(cx + x, cy + y, r, g, b);
    lx_ligame_pixel(cx + y, cy + x, r, g, b);
    lx_ligame_pixel(cx - y, cy + x, r, g, b);
    lx_ligame_pixel(cx - x, cy + y, r, g, b);
    lx_ligame_pixel(cx - x, cy - y, r, g, b);
    lx_ligame_pixel(cx - y, cy - x, r, g, b);
    lx_ligame_pixel(cx + y, cy - x, r, g, b);
    lx_ligame_pixel(cx + x, cy - y, r, g, b);
    y++;
    if (err < 0) err += 2 * y + 1;
    else { x--; err += 2 * (y - x) + 1; }
  }
}

void lx_ligame_ellipse(int64_t cx, int64_t cy, int64_t rx, int64_t ry, int64_t r, int64_t g, int64_t b) {
  if (rx <= 0 || ry <= 0) return;
  const double inv_rx2 = 1.0 / (static_cast<double>(rx) * static_cast<double>(rx));
  const double inv_ry2 = 1.0 / (static_cast<double>(ry) * static_cast<double>(ry));
  for (int64_t dy = -ry; dy <= ry; ++dy) {
    for (int64_t dx = -rx; dx <= rx; ++dx) {
      if (dx * dx * inv_rx2 + dy * dy * inv_ry2 <= 1.0) lx_ligame_pixel(cx + dx, cy + dy, r, g, b);
    }
  }
}

void lx_ligame_triangle(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t x3, int64_t y3,
                        int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  int64_t minx = std::max<int64_t>(0, std::min({x1, x2, x3}));
  int64_t maxx = std::min<int64_t>(gm.width - 1, std::max({x1, x2, x3}));
  int64_t miny = std::max<int64_t>(0, std::min({y1, y2, y3}));
  int64_t maxy = std::min<int64_t>(gm.height - 1, std::max({y1, y2, y3}));
  double area = static_cast<double>((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
  if (std::abs(area) < 1e-6) return;
  double inv = 1.0 / area;
  for (int64_t py = miny; py <= maxy; ++py) {
    for (int64_t px = minx; px <= maxx; ++px) {
      double w0 = ((x2 - px) * (y3 - py) - (y2 - py) * (x3 - px)) * inv;
      double w1 = ((x3 - px) * (y1 - py) - (y3 - py) * (x1 - px)) * inv;
      double w2 = 1.0 - w0 - w1;
      if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) lx_ligame_pixel(px, py, r, g, b);
    }
  }
}

static bool lx_clip_segment_2d(double& x1, double& y1, double& x2, double& y2,
                               double minx, double miny, double maxx, double maxy) {
  double dx = x2 - x1, dy = y2 - y1;
  double t0 = 0.0, t1 = 1.0;
  auto clip_edge = [&](double p, double q) -> bool {
    if (std::fabs(p) < 1e-12) return q >= 0.0;
    double r = q / p;
    if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
    else         { if (r < t0) return false; if (r < t1) t1 = r; }
    return true;
  };
  if (!clip_edge(-dx, x1 - minx) || !clip_edge(dx, maxx - x1) ||
      !clip_edge(-dy, y1 - miny) || !clip_edge(dy, maxy - y1)) {
    return false;
  }
  double nx1 = x1 + t0 * dx, ny1 = y1 + t0 * dy;
  double nx2 = x1 + t1 * dx, ny2 = y1 + t1 * dy;
  x1 = nx1; y1 = ny1; x2 = nx2; y2 = ny2;
  return true;
}

void lx_ligame_line(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized || gm.width <= 0 || gm.height <= 0) return;
  double fx1 = static_cast<double>(x1), fy1 = static_cast<double>(y1);
  double fx2 = static_cast<double>(x2), fy2 = static_cast<double>(y2);
  if (!lx_clip_segment_2d(fx1, fy1, fx2, fy2, 0.0, 0.0,
                          static_cast<double>(gm.width - 1),
                          static_cast<double>(gm.height - 1))) {
    return;
  }
  x1 = static_cast<int64_t>(std::llround(fx1));
  y1 = static_cast<int64_t>(std::llround(fy1));
  x2 = static_cast<int64_t>(std::llround(fx2));
  y2 = static_cast<int64_t>(std::llround(fy2));
  int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
  int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
  int64_t err = dx + dy;
  int64_t steps = 0, max_steps = dx - dy + 2;
  for (; steps < max_steps; ++steps) {
    lx_ligame_pixel(x1, y1, r, g, b);
    if (x1 == x2 && y1 == y2) break;
    int64_t e2 = 2 * err;
    if (e2 >= dy) { err += dy; x1 += sx; }
    if (e2 <= dx) { err += dx; y1 += sy; }
  }
}

void lx_ligame_line_thick(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t thickness,
                          int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized || gm.width <= 0 || gm.height <= 0) return;
  int64_t max_rad = std::min<int64_t>(256, std::max<int64_t>(gm.width, gm.height));
  int64_t rad = std::clamp<int64_t>((thickness - 1) / 2, 0, max_rad);
  if (rad == 0) { lx_ligame_line(x1, y1, x2, y2, r, g, b); return; }
  double fx1 = static_cast<double>(x1), fy1 = static_cast<double>(y1);
  double fx2 = static_cast<double>(x2), fy2 = static_cast<double>(y2);
  if (!lx_clip_segment_2d(fx1, fy1, fx2, fy2,
                          static_cast<double>(-rad), static_cast<double>(-rad),
                          static_cast<double>(gm.width - 1 + rad),
                          static_cast<double>(gm.height - 1 + rad))) {
    return;
  }
  x1 = static_cast<int64_t>(std::llround(fx1));
  y1 = static_cast<int64_t>(std::llround(fy1));
  x2 = static_cast<int64_t>(std::llround(fx2));
  y2 = static_cast<int64_t>(std::llround(fy2));
  int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
  int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
  int64_t err = dx + dy;
  int64_t steps = 0, max_steps = dx - dy + 2;
  // Use a single clean Bresenham step for endpoints, and for wide radii only re-stamp every
  // step when moving far enough (keeps thick lines crisp and avoids O(L * rad^2) stalls).
  const int64_t stride = rad > 16 ? std::max<int64_t>(1, rad / 6) : 1;
  int64_t last_sx = x1, last_sy = y1;
  lx_ligame_circle(x1, y1, rad, r, g, b);
  for (; steps < max_steps; ++steps) {
    if ((x1 == x2 && y1 == y2) ||
        std::llabs(x1 - last_sx) >= stride || std::llabs(y1 - last_sy) >= stride) {
      lx_ligame_circle(x1, y1, rad, r, g, b);
      last_sx = x1;
      last_sy = y1;
    }
    if (x1 == x2 && y1 == y2) break;
    int64_t e2 = 2 * err;
    if (e2 >= dy) { err += dy; x1 += sx; }
    if (e2 <= dx) { err += dx; y1 += sy; }
  }
}

void lx_ligame_bar(int64_t x, int64_t y, int64_t w, int64_t h, double ratio,
                   int64_t fgr, int64_t fgg, int64_t fgb,
                   int64_t bgr, int64_t bgg, int64_t bgb) {
  if (w <= 0 || h <= 0) return;
  double t = std::isfinite(ratio) ? std::clamp(ratio, 0.0, 1.0) : 0.0;
  lx_ligame_rect(x, y, w, h, bgr, bgg, bgb);
  int64_t fw = static_cast<int64_t>(std::lround(static_cast<double>(w - 2) * t));
  if (fw > 0 && h > 2) lx_ligame_rect(x + 1, y + 1, fw, h - 2, fgr, fgg, fgb);
  lx_ligame_rect_outline(x, y, w, h, std::min<int64_t>(255, bgr + 60),
                         std::min<int64_t>(255, bgg + 60), std::min<int64_t>(255, bgb + 60));
}

void lx_ligame_panel(int64_t x, int64_t y, int64_t w, int64_t h,
                     int64_t bgr, int64_t bgg, int64_t bgb,
                     int64_t br, int64_t bg, int64_t bb, int64_t alpha) {
  lx_ligame_rect_alpha(x, y, w, h, bgr, bgg, bgb, alpha);
  lx_ligame_rect_outline(x, y, w, h, br, bg, bb);
}

void lx_ligame_text(int64_t x, int64_t y, const LxString* msg, int64_t r, int64_t g, int64_t b) {
  if (!msg || msg->length <= 0) return;
  int64_t cx = x;
  size_t pos = 0;
  size_t len = static_cast<size_t>(msg->length);
  while (pos < len) {
    uint32_t cp = lx_utf8::decode_next(msg->data, len, pos);
    const uint8_t* cols = lx_utf8::glyph_5x7_cp(cp);
    for (int c = 0; c < 5; ++c) {
      for (int row = 0; row < 7; ++row) {
        if ((cols[c] >> row) & 1) lx_ligame_pixel(cx + c, y + row, r, g, b);
      }
    }
    cx += 6;
  }
}

void lx_ligame_text_scaled(int64_t x, int64_t y, const LxString* msg, int64_t scale, int64_t r, int64_t g, int64_t b) {
  if (!msg || msg->length <= 0) return;
  int64_t sc = std::max<int64_t>(1, std::min<int64_t>(scale, 12));
  int64_t cx = x;
  size_t pos = 0;
  size_t len = static_cast<size_t>(msg->length);
  while (pos < len) {
    uint32_t cp = lx_utf8::decode_next(msg->data, len, pos);
    const uint8_t* cols = lx_utf8::glyph_5x7_cp(cp);
    for (int c = 0; c < 5; ++c) {
      for (int row = 0; row < 7; ++row) {
        if ((cols[c] >> row) & 1) lx_ligame_rect(cx + c * sc, y + row * sc, sc, sc, r, g, b);
      }
    }
    cx += 6 * sc;
  }
}

void lx_ligame_text_center(int64_t cx, int64_t y, const LxString* msg, int64_t scale, int64_t r, int64_t g, int64_t b) {
  if (!msg || msg->length <= 0) return;
  int64_t sc = std::max<int64_t>(1, std::min<int64_t>(scale, 12));
  int64_t nchars = lx_utf8::char_count(msg->data, static_cast<size_t>(msg->length));
  int64_t total_w = nchars * 6 * sc - sc;
  lx_ligame_text_scaled(cx - total_w / 2, y, msg, sc, r, g, b);
}

// ---- LiGame 3D Pipeline & Lighting ----
void lx_ligame_begin_3d(void) {
  auto& g = g_game();
  if (!g.initialized) return;
  g.frame_tris.clear();
  g.frame_lines.clear();
  g.gpu_mesh_draws.clear();
  g.in_3d_pass = true;
  g.sky_drawn_in_pass = false;
  g.tri_count = 0;
}

void lx_ligame_end_3d(void) {
  lx_ensure_3d_flushed();
}

void lx_ligame_set_camera3d(double x, double y, double z, double yaw, double pitch, double fov) {
  auto& g = g_game();
  g.camera_x = x; g.camera_y = y; g.camera_z = z;
  g.camera_yaw = yaw; g.camera_pitch = std::clamp(pitch, -89.0, 89.0);
  g.camera_roll = 0.0;
  g.camera_fov = std::clamp(fov, 20.0, 130.0);
}

void lx_ligame_set_camera3d_roll(double x, double y, double z, double yaw, double pitch, double roll, double fov) {
  auto& g = g_game();
  g.camera_x = x; g.camera_y = y; g.camera_z = z;
  g.camera_yaw = yaw; g.camera_pitch = std::clamp(pitch, -89.0, 89.0);
  g.camera_roll = roll;
  g.camera_fov = std::clamp(fov, 20.0, 130.0);
}

void lx_ligame_look_at3d(double tx, double ty, double tz) {
  auto& g = g_game();
  double dx = tx - g.camera_x;
  double dy = ty - g.camera_y;
  double dz = tz - g.camera_z;
  if (dx * dx + dy * dy + dz * dz < 1e-12) return;
  double horiz = std::sqrt(dx * dx + dz * dz);
  g.camera_yaw = std::atan2(dx, -dz) * LX_RAD2DEG;
  g.camera_pitch = std::clamp(std::atan2(dy, horiz) * LX_RAD2DEG, -89.0, 89.0);
}

void lx_ligame_camera_move(double forward, double right, double up) {
  auto& g = g_game();
  const double yaw = g.camera_yaw * LX_DEG2RAD;
  const double sy = std::sin(yaw), cy = std::cos(yaw);
  g.camera_x += sy * forward + cy * right;
  g.camera_z += -cy * forward + sy * right;
  g.camera_y += up;
}

void lx_ligame_camera_rotate(double dyaw, double dpitch) {
  auto& g = g_game();
  g.camera_yaw += dyaw;
  g.camera_pitch = std::clamp(g.camera_pitch + dpitch, -89.0, 89.0);
}

double lx_ligame_camera_x(void) { return g_game().camera_x; }
double lx_ligame_camera_y(void) { return g_game().camera_y; }
double lx_ligame_camera_z(void) { return g_game().camera_z; }
double lx_ligame_camera_yaw(void) { return g_game().camera_yaw; }
double lx_ligame_camera_pitch(void) { return g_game().camera_pitch; }

void lx_ligame_set_fov(double fov) { g_game().camera_fov = std::clamp(fov, 20.0, 130.0); }

void lx_ligame_set_clip_planes(double near_z, double far_z) {
  auto& g = g_game();
  g.near_clip = std::clamp(near_z, 0.02, 50.0);
  g.far_clip = std::max(g.near_clip + 1.0, far_z);
}

void lx_ligame_set_backface_cull(uint8_t enabled) { g_game().backface_cull = (enabled != 0); }
void lx_ligame_set_wireframe(uint8_t enabled) { g_game().wireframe = (enabled != 0); }

void lx_ligame_set_ambient_light(double intensity, int64_t r, int64_t g_col, int64_t b) {
  auto& g = g_game();
  g.ambient_intensity = std::clamp(intensity, 0.0, 2.0);
  g.ambient_r = std::clamp<double>(r / 255.0, 0.0, 1.0);
  g.ambient_g = std::clamp<double>(g_col / 255.0, 0.0, 1.0);
  g.ambient_b = std::clamp<double>(b / 255.0, 0.0, 1.0);
}

void lx_ligame_set_light_dir(double dx, double dy, double dz, int64_t r, int64_t g_col, int64_t b, double intensity) {
  auto& g = g_game();
  g.light_dx = dx; g.light_dy = dy; g.light_dz = dz;
  g.light_r = std::clamp<double>(r / 255.0, 0.0, 1.0);
  g.light_g = std::clamp<double>(g_col / 255.0, 0.0, 1.0);
  g.light_b = std::clamp<double>(b / 255.0, 0.0, 1.0);
  g.light_intensity = std::clamp(intensity, 0.0, 3.0);
}

void lx_ligame_add_point_light(double x, double y, double z, double radius,
                               int64_t r, int64_t g_col, int64_t b, double intensity) {
  auto& g = g_game();
  if (g.point_lights.size() >= 16) g.point_lights.erase(g.point_lights.begin());
  g.point_lights.push_back({
      x, y, z, std::max(0.1, radius),
      std::clamp<double>(r / 255.0, 0.0, 1.0),
      std::clamp<double>(g_col / 255.0, 0.0, 1.0),
      std::clamp<double>(b / 255.0, 0.0, 1.0),
      std::clamp(intensity, 0.0, 5.0)});
}

void lx_ligame_clear_lights(void) { g_game().point_lights.clear(); }

void lx_ligame_set_fog(uint8_t enabled, double start_dist, double end_dist, int64_t r, int64_t g_col, int64_t b) {
  auto& g = g_game();
  g.fog_enabled = (enabled != 0);
  g.fog_start = std::max(0.0, start_dist);
  g.fog_end = std::max(g.fog_start + 0.1, end_dist);
  g.fog_r = std::clamp<double>(r, 0.0, 255.0);
  g.fog_g = std::clamp<double>(g_col, 0.0, 255.0);
  g.fog_b = std::clamp<double>(b, 0.0, 255.0);
}

void lx_ligame_set_sky_gradient(int64_t top_r, int64_t top_g, int64_t top_b,
                                int64_t bot_r, int64_t bot_g, int64_t bot_b) {
  auto& g = g_game();
  g.sky_top_r = std::clamp<int64_t>(top_r, 0, 255);
  g.sky_top_g = std::clamp<int64_t>(top_g, 0, 255);
  g.sky_top_b = std::clamp<int64_t>(top_b, 0, 255);
  g.sky_bot_r = std::clamp<int64_t>(bot_r, 0, 255);
  g.sky_bot_g = std::clamp<int64_t>(bot_g, 0, 255);
  g.sky_bot_b = std::clamp<int64_t>(bot_b, 0, 255);
}

void lx_ligame_draw_sky(void) {
  auto& g = g_game();
  if (!g.initialized) return;
  if (lityx_gl::is_active()) {
    g.sky_drawn_in_pass = true;
    return;
  }
  // Exact perspective horizon aligned with 3D camera pitch & FOV
  const double fov = std::clamp(g.camera_fov, 20.0, 130.0);
  const double focal = (static_cast<double>(g.height) * 0.5) / std::tan(fov * 0.5 * LX_DEG2RAD);
  const int horizon = std::clamp<int>(
      static_cast<int>(std::lround(static_cast<double>(g.height) * 0.5 +
                                   focal * std::tan(g.camera_pitch * LX_DEG2RAD))),
      0, g.height);
  for (int y = 0; y < g.height; ++y) {
    double t = y < horizon
                   ? (horizon > 0 ? static_cast<double>(y) / static_cast<double>(horizon) : 1.0)
                   : 1.0;
    // Slight horizon atmospheric glow curve
    double sky_curve = std::pow(t, 0.85);
    double cr = g.sky_top_r + (g.sky_bot_r - g.sky_top_r) * sky_curve;
    double cg = g.sky_top_g + (g.sky_bot_g - g.sky_top_g) * sky_curve;
    double cb = g.sky_top_b + (g.sky_bot_b - g.sky_top_b) * sky_curve;
    if (y >= horizon) {
      double ground_t = (g.height - horizon > 1)
                            ? static_cast<double>(y - horizon) / static_cast<double>(g.height - horizon)
                            : 0.0;
      double fade = std::pow(ground_t, 0.7);
      cr *= (1.0 - 0.58 * fade);
      cg *= (1.0 - 0.56 * fade);
      cb *= (1.0 - 0.48 * fade);
    } else if (horizon - y < g.height / 14) {
      // Soft horizon atmospheric scatter band
      double haze = 1.0 - static_cast<double>(horizon - y) / static_cast<double>(std::max(1, g.height / 14));
      haze = haze * haze * 0.25;
      cr = cr + (g.sky_bot_r + 32 - cr) * haze;
      cg = cg + (g.sky_bot_g + 26 - cg) * haze;
      cb = cb + (g.sky_bot_b + 38 - cb) * haze;
    }
    uint8_t ur = static_cast<uint8_t>(std::clamp(cr, 0.0, 255.0));
    uint8_t ug = static_cast<uint8_t>(std::clamp(cg, 0.0, 255.0));
    uint8_t ub = static_cast<uint8_t>(std::clamp(cb, 0.0, 255.0));
    size_t idx = static_cast<size_t>(y) * static_cast<size_t>(g.width) * 3;
    for (int x = 0; x < g.width; ++x) {
      g.rgb[idx] = ur; g.rgb[idx + 1] = ug; g.rgb[idx + 2] = ub;
      idx += 3;
    }
  }
  g.sky_drawn_in_pass = true;
}

// ---- LiGame 3D Primitives & Meshes ----
void lx_ligame_box3d(double x, double y, double z, double w, double h, double d,
                     double rx, double ry, double rz, int64_t r, int64_t green, int64_t blue) {
  if (w <= 0.0 || h <= 0.0 || d <= 0.0 || w > 10000.0 || h > 10000.0 || d > 10000.0) return;
  const double hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
  LxVec3 v[8] = {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
                 {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz}};
  for (auto& p : v) { p = lx_rotate_xyz(p, rx, ry, rz); p.x += x; p.y += y; p.z += z; }
  const int faces[6][4] = {{3, 2, 1, 0}, {4, 5, 6, 7}, {0, 4, 7, 3}, {5, 1, 2, 6}, {3, 7, 6, 2}, {0, 1, 5, 4}};
  const double fu[6] = {w, w, d, d, w, w};
  const double fv[6] = {h, h, h, h, d, d};
  for (int i = 0; i < 6; ++i) {
    const auto& f = faces[i];
    double us = std::max(0.5, fu[i] * 0.5);
    double vs = std::max(0.5, fv[i] * 0.5);
    lx_draw_quad3d_ex(v[f[0]], v[f[1]], v[f[2]], v[f[3]], r, green, blue, true, us, vs, true);
  }
}

void lx_ligame_cube3d(double x, double y, double z, double size, double rx, double ry, double rz,
                      int64_t r, int64_t green, int64_t blue) {
  lx_ligame_box3d(x, y, z, size, size, size, rx, ry, rz, r, green, blue);
}

void lx_ligame_plane3d(double x, double y, double z, double width, double depth,
                       int64_t r, int64_t green, int64_t blue) {
  if (width <= 0.0 || depth <= 0.0 || width > 100000.0 || depth > 100000.0) return;
  const double hx = width * 0.5, hz = depth * 0.5;
  double us = std::max(1.0, width * 0.25);
  double vs = std::max(1.0, depth * 0.25);
  lx_draw_quad3d_ex({x - hx, y, z - hz}, {x - hx, y, z + hz},
                    {x + hx, y, z + hz}, {x + hx, y, z - hz}, r, green, blue, false, us, vs, false);
}

void lx_ligame_floor_checker3d(double x, double y, double z, double size, int64_t tiles,
                               int64_t r1, int64_t g1, int64_t b1,
                               int64_t r2, int64_t g2, int64_t b2) {
  if (size <= 0.0 || tiles <= 0) return;
  const int64_t n = std::clamp<int64_t>(tiles, 1, 40);
  const double step = size / static_cast<double>(n);
  const double start_x = x - size * 0.5;
  const double start_z = z - size * 0.5;
  for (int64_t iz = 0; iz < n; ++iz) {
    const double z0 = start_z + iz * step;
    const double z1 = z0 + step;
    for (int64_t ix = 0; ix < n; ++ix) {
      const double x0 = start_x + ix * step;
      const double x1 = x0 + step;
      const bool alt = ((ix + iz) & 1) != 0;
      lx_draw_quad3d_ex({x0, y, z0}, {x0, y, z1}, {x1, y, z1}, {x1, y, z0},
                        alt ? r2 : r1, alt ? g2 : g1, alt ? b2 : b1, false, 1.0, 1.0, false);
    }
  }
}

void lx_ligame_sphere3d(double x, double y, double z, double radius, int64_t segments,
                        int64_t r, int64_t green, int64_t blue) {
  if (radius <= 0.0 || radius > 10000.0) return;
  const int slices = static_cast<int>(std::clamp<int64_t>(segments, 6, 36));
  const int rings = std::max(4, slices / 2);
  for (int iy = 0; iy < rings; ++iy) {
    const double p0 = -LX_PI * 0.5 + LX_PI * iy / rings;
    const double p1 = -LX_PI * 0.5 + LX_PI * (iy + 1) / rings;
    const double v0 = static_cast<double>(iy) / rings;
    const double v1 = static_cast<double>(iy + 1) / rings;
    for (int ix = 0; ix < slices; ++ix) {
      const double t0 = 2.0 * LX_PI * ix / slices;
      const double t1 = 2.0 * LX_PI * (ix + 1) / slices;
      const double u0 = static_cast<double>(ix) / slices * 2.0;
      const double u1 = static_cast<double>(ix + 1) / slices * 2.0;
      auto nrm = [&](double p, double t) {
        return LxVec3{std::cos(p) * std::cos(t), std::sin(p), std::cos(p) * std::sin(t)};
      };
      const LxVec3 na = nrm(p0, t0), nb = nrm(p0, t1), nc = nrm(p1, t1), nd = nrm(p1, t0);
      const LxVec3 a{x + na.x * radius, y + na.y * radius, z + na.z * radius};
      const LxVec3 b{x + nb.x * radius, y + nb.y * radius, z + nb.z * radius};
      const LxVec3 c{x + nc.x * radius, y + nc.y * radius, z + nc.z * radius};
      const LxVec3 d{x + nd.x * radius, y + nd.y * radius, z + nd.z * radius};
      // Smooth vertex normals + spherical UVs
      lx_draw_quad3d_uv_n(a, d, c, b, na, nd, nc, nb,
                          u0, v0, u0, v1, u1, v1, u1, v0, r, green, blue, true, false, true);
    }
  }
}

void lx_ligame_cylinder3d(double x, double y, double z, double radius, double height, int64_t segments,
                          int64_t r, int64_t green, int64_t blue) {
  if (radius <= 0.0 || height <= 0.0) return;
  const int segs = static_cast<int>(std::clamp<int64_t>(segments, 6, 40));
  const double hy = height * 0.5;
  const LxVec3 top_c{x, y + hy, z};
  const LxVec3 bot_c{x, y - hy, z};
  const LxVec3 n_top{0, 1, 0}, n_bot{0, -1, 0};
  const double v_scale = std::max(1.0, height * 0.5);
  for (int i = 0; i < segs; ++i) {
    const double t0 = 2.0 * LX_PI * i / segs;
    const double t1 = 2.0 * LX_PI * (i + 1) / segs;
    const double u0 = static_cast<double>(i) / segs * 2.0;
    const double u1 = static_cast<double>(i + 1) / segs * 2.0;
    const LxVec3 n0{std::cos(t0), 0.0, std::sin(t0)};
    const LxVec3 n1{std::cos(t1), 0.0, std::sin(t1)};
    const double x0 = x + radius * n0.x, z0 = z + radius * n0.z;
    const double x1 = x + radius * n1.x, z1 = z + radius * n1.z;
    const LxVec3 b0{x0, y - hy, z0}, b1{x1, y - hy, z1};
    const LxVec3 u0p{x0, y + hy, z0}, u1p{x1, y + hy, z1};
    lx_draw_quad3d_uv_n(b0, u0p, u1p, b1, n0, n0, n1, n1,
                        u0, 0.0, u0, v_scale, u1, v_scale, u1, 0.0,
                        r, green, blue, true, false, true);
    lx_submit_tri_full(top_c, u1p, u0p, n_top, n_top, n_top,
                       0.5, 0.5, 0.5 + 0.5 * n1.x, 0.5 + 0.5 * n1.z, 0.5 + 0.5 * n0.x, 0.5 + 0.5 * n0.z,
                       r, green, blue, true, false, true);
    lx_submit_tri_full(bot_c, b0, b1, n_bot, n_bot, n_bot,
                       0.5, 0.5, 0.5 + 0.5 * n0.x, 0.5 + 0.5 * n0.z, 0.5 + 0.5 * n1.x, 0.5 + 0.5 * n1.z,
                       r, green, blue, true, false, true);
  }
}

void lx_ligame_cone3d(double x, double y, double z, double radius, double height, int64_t segments,
                      int64_t r, int64_t green, int64_t blue) {
  if (radius <= 0.0 || height <= 0.0) return;
  const int segs = static_cast<int>(std::clamp<int64_t>(segments, 6, 40));
  const double hy = height * 0.5;
  const LxVec3 apex{x, y + hy, z};
  const LxVec3 bot_c{x, y - hy, z};
  const LxVec3 n_bot{0, -1, 0};
  const double ny = radius / std::sqrt(radius * radius + height * height);
  const double nr = height / std::sqrt(radius * radius + height * height);
  for (int i = 0; i < segs; ++i) {
    const double t0 = 2.0 * LX_PI * i / segs;
    const double t1 = 2.0 * LX_PI * (i + 1) / segs;
    const double u0 = static_cast<double>(i) / segs * 2.0;
    const double u1 = static_cast<double>(i + 1) / segs * 2.0;
    const double c0 = std::cos(t0), s0 = std::sin(t0);
    const double c1 = std::cos(t1), s1 = std::sin(t1);
    const LxVec3 b0{x + radius * c0, y - hy, z + radius * s0};
    const LxVec3 b1{x + radius * c1, y - hy, z + radius * s1};
    const LxVec3 n0{nr * c0, ny, nr * s0};
    const LxVec3 n1{nr * c1, ny, nr * s1};
    const LxVec3 na = lx_v3_normalize(lx_v3_add(n0, n1));
    lx_submit_tri_full(b0, apex, b1, n0, na, n1, u0, 0.0, (u0 + u1) * 0.5, 1.0, u1, 0.0,
                       r, green, blue, true, false, true);
    lx_submit_tri_full(bot_c, b0, b1, n_bot, n_bot, n_bot,
                       0.5, 0.5, 0.5 + 0.5 * c0, 0.5 + 0.5 * s0, 0.5 + 0.5 * c1, 0.5 + 0.5 * s1,
                       r, green, blue, true, false, true);
  }
}

void lx_ligame_pyramid3d(double x, double y, double z, double base_size, double height, double rot_y,
                         int64_t r, int64_t green, int64_t blue) {
  if (base_size <= 0.0 || height <= 0.0) return;
  const double h = base_size * 0.5;
  const double hy = height * 0.5;
  LxVec3 base[4] = {{-h, -hy, -h}, {h, -hy, -h}, {h, -hy, h}, {-h, -hy, h}};
  for (auto& p : base) { p = lx_rotate_xyz(p, 0.0, rot_y, 0.0); p.x += x; p.y += y; p.z += z; }
  const LxVec3 apex{x, y + hy, z};
  lx_draw_triangle3d_ex(base[0], apex, base[1], r, green, blue, true, false);
  lx_draw_triangle3d_ex(base[1], apex, base[2], r, green, blue, true, false);
  lx_draw_triangle3d_ex(base[2], apex, base[3], r, green, blue, true, false);
  lx_draw_triangle3d_ex(base[3], apex, base[0], r, green, blue, true, false);
  lx_draw_quad3d(base[0], base[1], base[2], base[3], r, green, blue);
}

void lx_ligame_torus3d(double x, double y, double z, double major_r, double minor_r,
                       int64_t seg_u, int64_t seg_v, double rx, double ry, double rz,
                       int64_t r, int64_t green, int64_t blue) {
  if (major_r <= 0.0 || minor_r <= 0.0) return;
  const int su = static_cast<int>(std::clamp<int64_t>(seg_u, 6, 36));
  const int sv = static_cast<int>(std::clamp<int64_t>(seg_v, 6, 24));
  auto pt_n = [&](double u, double v, LxVec3& p_out, LxVec3& n_out) {
    double cu = std::cos(u), su_s = std::sin(u), cv = std::cos(v), sv_s = std::sin(v);
    LxVec3 p{(major_r + minor_r * cv) * cu, minor_r * sv_s, (major_r + minor_r * cv) * su_s};
    LxVec3 n{cv * cu, sv_s, cv * su_s};
    p = lx_rotate_xyz(p, rx, ry, rz);
    n = lx_v3_normalize(lx_rotate_xyz(n, rx, ry, rz));
    p_out = {p.x + x, p.y + y, p.z + z};
    n_out = n;
  };
  for (int iu = 0; iu < su; ++iu) {
    const double u0 = 2.0 * LX_PI * iu / su;
    const double u1 = 2.0 * LX_PI * (iu + 1) / su;
    const double uv0 = static_cast<double>(iu) / su * 4.0;
    const double uv1 = static_cast<double>(iu + 1) / su * 4.0;
    for (int iv = 0; iv < sv; ++iv) {
      const double v0 = 2.0 * LX_PI * iv / sv;
      const double v1 = 2.0 * LX_PI * (iv + 1) / sv;
      const double vv0 = static_cast<double>(iv) / sv * 2.0;
      const double vv1 = static_cast<double>(iv + 1) / sv * 2.0;
      LxVec3 pa, pb, pc, pd, na, nb, nc, nd;
      pt_n(u0, v0, pa, na); pt_n(u1, v0, pb, nb);
      pt_n(u1, v1, pc, nc); pt_n(u0, v1, pd, nd);
      lx_draw_quad3d_uv_n(pa, pb, pc, pd, na, nb, nc, nd,
                          uv0, vv0, uv1, vv0, uv1, vv1, uv0, vv1,
                          r, green, blue, false, false, true);
    }
  }
}

void lx_ligame_terrain3d(double x, double y, double z, double width, double depth, int64_t segs,
                         double height_scale, int64_t r, int64_t green, int64_t blue) {
  if (width <= 0.0 || depth <= 0.0) return;
  const int n = static_cast<int>(std::clamp<int64_t>(segs, 2, 36));
  const double dx = width / n, dz = depth / n;
  const double sx = x - width * 0.5, sz = z - depth * 0.5;
  auto hfn = [&](double wx, double wz) {
    return y + height_scale * (std::sin(wx * 0.35) * std::cos(wz * 0.35) * 0.65 +
                               std::sin(wx * 0.8 + wz * 0.5) * 0.35);
  };
  auto nfn = [&](double wx, double wz) {
    const double eps = 0.25;
    double hl = hfn(wx - eps, wz), hr = hfn(wx + eps, wz);
    double hd = hfn(wx, wz - eps), hu = hfn(wx, wz + eps);
    return lx_v3_normalize({hl - hr, 2.0 * eps, hd - hu});
  };
  for (int iz = 0; iz < n; ++iz) {
    double z0 = sz + iz * dz, z1 = z0 + dz;
    double v0 = static_cast<double>(iz) / n * 4.0;
    double v1 = static_cast<double>(iz + 1) / n * 4.0;
    for (int ix = 0; ix < n; ++ix) {
      double x0 = sx + ix * dx, x1 = x0 + dx;
      double u0 = static_cast<double>(ix) / n * 4.0;
      double u1 = static_cast<double>(ix + 1) / n * 4.0;
      LxVec3 a{x0, hfn(x0, z0), z0}, b{x0, hfn(x0, z1), z1};
      LxVec3 c{x1, hfn(x1, z1), z1}, d{x1, hfn(x1, z0), z0};
      LxVec3 na = nfn(x0, z0), nb = nfn(x0, z1), nc = nfn(x1, z1), nd = nfn(x1, z0);
      double avg_h = (a.y + b.y + c.y + d.y) * 0.25 - y;
      double shade = std::clamp(1.0 + avg_h * 0.12, 0.55, 1.35);
      lx_draw_quad3d_uv_n(a, b, c, d, na, nb, nc, nd,
                          u0, v0, u0, v1, u1, v1, u1, v0,
                          static_cast<int64_t>(r * shade),
                          static_cast<int64_t>(green * shade),
                          static_cast<int64_t>(blue * shade), false, false, false);
    }
  }
}

void lx_ligame_grid3d(double x, double y, double z, double size, int64_t divisions,
                      int64_t r, int64_t green, int64_t blue) {
  if (size <= 0.0 || divisions <= 0) return;
  const int64_t n = std::clamp<int64_t>(divisions, 1, 80);
  const double half = size * 0.5;
  const double step = size / static_cast<double>(n);
  for (int64_t i = 0; i <= n; ++i) {
    double off = -half + i * step;
    lx_draw_line3d_internal({x + off, y, z - half}, {x + off, y, z + half}, r, green, blue);
    lx_draw_line3d_internal({x - half, y, z + off}, {x + half, y, z + off}, r, green, blue);
  }
}

void lx_ligame_line3d(double x1, double y1, double z1, double x2, double y2, double z2,
                      int64_t r, int64_t green, int64_t blue) {
  lx_draw_line3d_internal({x1, y1, z1}, {x2, y2, z2}, r, green, blue);
}

void lx_ligame_triangle3d(double x1, double y1, double z1, double x2, double y2, double z2,
                          double x3, double y3, double z3, int64_t r, int64_t green, int64_t blue) {
  lx_draw_triangle3d_ex({x1, y1, z1}, {x2, y2, z2}, {x3, y3, z3}, r, green, blue, false, false);
}

void lx_ligame_quad3d(double x1, double y1, double z1, double x2, double y2, double z2,
                      double x3, double y3, double z3, double x4, double y4, double z4,
                      int64_t r, int64_t green, int64_t blue) {
  lx_draw_quad3d_ex({x1, y1, z1}, {x2, y2, z2}, {x3, y3, z3}, {x4, y4, z4}, r, green, blue, false);
}

void lx_ligame_cube_wire3d(double x, double y, double z, double size, double rx, double ry, double rz,
                           int64_t r, int64_t green, int64_t blue) {
  if (size <= 0.0) return;
  const double h = size * 0.5;
  LxVec3 v[8] = {{-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h},
                 {-h, -h, h},  {h, -h, h},  {h, h, h},  {-h, h, h}};
  for (auto& p : v) { p = lx_rotate_xyz(p, rx, ry, rz); p.x += x; p.y += y; p.z += z; }
  const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
  for (const auto& e : edges) lx_draw_line3d_internal(v[e[0]], v[e[1]], r, green, blue);
}

void lx_ligame_axes3d(double x, double y, double z, double length) {
  if (length <= 0.0) return;
  lx_draw_line3d_internal({x, y, z}, {x + length, y, z}, 255, 70, 70);
  lx_draw_line3d_internal({x, y, z}, {x, y + length, z}, 70, 255, 100);
  lx_draw_line3d_internal({x, y, z}, {x, y, z + length}, 70, 140, 255);
}

void lx_ligame_billboard3d(double x, double y, double z, double size,
                           int64_t r, int64_t green, int64_t blue) {
  if (size <= 0.0) return;
  LxVec3 fwd, right, up;
  lx_camera_basis(fwd, right, up);
  const double h = size * 0.5;
  LxVec3 center{x, y, z};
  LxVec3 rx = lx_v3_scale(right, h), uy = lx_v3_scale(up, h);
  LxVec3 a = lx_v3_sub(lx_v3_sub(center, rx), uy);
  LxVec3 b = lx_v3_sub(lx_v3_add(center, rx), uy);
  LxVec3 c = lx_v3_add(lx_v3_add(center, rx), uy);
  LxVec3 d = lx_v3_add(lx_v3_sub(center, rx), uy);
  lx_draw_triangle3d_ex(a, b, c, r, green, blue, false, true);
  lx_draw_triangle3d_ex(a, c, d, r, green, blue, false, true);
}

void lx_ligame_particle3d(double x, double y, double z, double size,
                          int64_t r, int64_t green, int64_t blue) {
  lx_ligame_billboard3d(x, y, z, size, r, green, blue);
}

int64_t lx_ligame_mesh_new(void) {
  auto& g = g_game();
  g.meshes.emplace_back();
  g.mesh_versions.push_back(1);
  g.mesh_gpu_vers.push_back(0);
  return static_cast<int64_t>(g.meshes.size() - 1);
}

void lx_ligame_mesh_clear(int64_t id) {
  auto& g = g_game();
  if (id < 0 || static_cast<size_t>(id) >= g.meshes.size()) return;
  g.meshes[static_cast<size_t>(id)].clear();
  if (static_cast<size_t>(id) < g.mesh_versions.size()) g.mesh_versions[static_cast<size_t>(id)]++;
  lityx_gl::delete_mesh(id);
}

void lx_ligame_mesh_add_tri(int64_t id,
                            double x1, double y1, double z1,
                            double x2, double y2, double z2,
                            double x3, double y3, double z3,
                            int64_t r, int64_t green, int64_t blue) {
  auto& g = g_game();
  if (id < 0 || static_cast<size_t>(id) >= g.meshes.size()) return;
  LxVec3 n = lx_v3_normalize(lx_v3_cross(lx_v3_sub({x2, y2, z2}, {x1, y1, z1}),
                                         lx_v3_sub({x3, y3, z3}, {x1, y1, z1})));
  g.meshes[static_cast<size_t>(id)].push_back(
      {x1, y1, z1, 0.0, 0.0, x2, y2, z2, 1.0, 0.0, x3, y3, z3, 0.5, 1.0, n, n, n, false, r, green, blue});
  if (static_cast<size_t>(id) < g.mesh_versions.size()) g.mesh_versions[static_cast<size_t>(id)]++;
}

void lx_ligame_mesh_add_tri_uv(int64_t id,
                               double x1, double y1, double z1, double u1, double v1,
                               double x2, double y2, double z2, double u2, double v2,
                               double x3, double y3, double z3, double u3, double v3,
                               int64_t r, int64_t green, int64_t blue) {
  auto& g = g_game();
  if (id < 0 || static_cast<size_t>(id) >= g.meshes.size()) return;
  LxVec3 n = lx_v3_normalize(lx_v3_cross(lx_v3_sub({x2, y2, z2}, {x1, y1, z1}),
                                         lx_v3_sub({x3, y3, z3}, {x1, y1, z1})));
  g.meshes[static_cast<size_t>(id)].push_back(
      {x1, y1, z1, u1, v1, x2, y2, z2, u2, v2, x3, y3, z3, u3, v3, n, n, n, false, r, green, blue});
  if (static_cast<size_t>(id) < g.mesh_versions.size()) g.mesh_versions[static_cast<size_t>(id)]++;
}

void lx_ligame_mesh_recompute_normals(int64_t id) {
  auto& g = g_game();
  if (id < 0 || static_cast<size_t>(id) >= g.meshes.size()) return;
  auto& tris = g.meshes[static_cast<size_t>(id)];
  auto key = [](double x, double y, double z) -> std::tuple<int64_t, int64_t, int64_t> {
    return {static_cast<int64_t>(std::llround(x * 1000.0)),
            static_cast<int64_t>(std::llround(y * 1000.0)),
            static_cast<int64_t>(std::llround(z * 1000.0))};
  };
  std::map<std::tuple<int64_t, int64_t, int64_t>, LxVec3> acc;
  for (const auto& t : tris) {
    LxVec3 fn = lx_v3_cross(lx_v3_sub({t.x2, t.y2, t.z2}, {t.x1, t.y1, t.z1}),
                            lx_v3_sub({t.x3, t.y3, t.z3}, {t.x1, t.y1, t.z1}));
    auto k1 = key(t.x1, t.y1, t.z1), k2 = key(t.x2, t.y2, t.z2), k3 = key(t.x3, t.y3, t.z3);
    acc[k1] = lx_v3_add(acc[k1], fn);
    acc[k2] = lx_v3_add(acc[k2], fn);
    acc[k3] = lx_v3_add(acc[k3], fn);
  }
  for (auto& t : tris) {
    t.n1 = lx_v3_normalize(acc[key(t.x1, t.y1, t.z1)]);
    t.n2 = lx_v3_normalize(acc[key(t.x2, t.y2, t.z2)]);
    t.n3 = lx_v3_normalize(acc[key(t.x3, t.y3, t.z3)]);
    t.has_normals = true;
  }
  if (static_cast<size_t>(id) < g.mesh_versions.size()) g.mesh_versions[static_cast<size_t>(id)]++;
}

void lx_ligame_mesh_draw(int64_t id, double tx, double ty, double tz,
                         double rx, double ry, double rz, double sx, double sy, double sz) {
  auto& g = g_game();
  if (id < 0 || static_cast<size_t>(id) >= g.meshes.size()) return;
  const auto& tris = g.meshes[static_cast<size_t>(id)];
  if (tris.empty()) return;

  // Fast Path: upload mesh once into GPU VRAM (VAO/VBO), then submit only a 4x4 transform!
  if (lityx_gl::is_active()) {
    size_t idx = static_cast<size_t>(id);
    if (g.mesh_gpu_vers[idx] != g.mesh_versions[idx]) {
      std::vector<lityx_gl::GpuVertex> verts;
      verts.reserve(tris.size() * 3);
      for (const auto& t : tris) {
        float cr = static_cast<float>(std::clamp<int64_t>(t.r, 0, 255) / 255.0);
        float cg = static_cast<float>(std::clamp<int64_t>(t.g, 0, 255) / 255.0);
        float cb = static_cast<float>(std::clamp<int64_t>(t.b, 0, 255) / 255.0);
        LxVec3 n1 = t.has_normals ? t.n1 : lx_v3_normalize(lx_v3_cross(lx_v3_sub({t.x2, t.y2, t.z2}, {t.x1, t.y1, t.z1}), lx_v3_sub({t.x3, t.y3, t.z3}, {t.x1, t.y1, t.z1})));
        LxVec3 n2 = t.has_normals ? t.n2 : n1;
        LxVec3 n3 = t.has_normals ? t.n3 : n1;
        verts.push_back({static_cast<float>(t.x1), static_cast<float>(t.y1), static_cast<float>(t.z1),
                         static_cast<float>(n1.x), static_cast<float>(n1.y), static_cast<float>(n1.z),
                         static_cast<float>(t.u1), static_cast<float>(t.v1), cr, cg, cb});
        verts.push_back({static_cast<float>(t.x2), static_cast<float>(t.y2), static_cast<float>(t.z2),
                         static_cast<float>(n2.x), static_cast<float>(n2.y), static_cast<float>(n2.z),
                         static_cast<float>(t.u2), static_cast<float>(t.v2), cr, cg, cb});
        verts.push_back({static_cast<float>(t.x3), static_cast<float>(t.y3), static_cast<float>(t.z3),
                         static_cast<float>(n3.x), static_cast<float>(n3.y), static_cast<float>(n3.z),
                         static_cast<float>(t.u3), static_cast<float>(t.v3), cr, cg, cb});
      }
      if (lityx_gl::upload_mesh(id, verts.data(), verts.size(), g.mesh_versions[idx])) {
        g.mesh_gpu_vers[idx] = g.mesh_versions[idx];
      }
    }
    lityx_gl::GpuMeshDraw md{};
    md.mesh_id = id;
    md.tx = static_cast<float>(tx); md.ty = static_cast<float>(ty); md.tz = static_cast<float>(tz);
    md.rx = static_cast<float>(rx); md.ry = static_cast<float>(ry); md.rz = static_cast<float>(rz);
    md.sx = static_cast<float>(sx); md.sy = static_cast<float>(sy); md.sz = static_cast<float>(sz);
    md.mat.tex_id = g.bound_tex;
    md.mat.roughness = static_cast<float>(g.mat_roughness);
    md.mat.metallic = static_cast<float>(g.mat_metallic);
    md.mat.emissive = static_cast<float>(g.mat_emissive);
    md.mat.allow_cull = false;
    md.mat.unlit = false;
    md.mat.cast_shadow = true;
    if (!g.in_3d_pass) {
      g.in_3d_pass = true;
      g.gpu_mesh_draws.push_back(md);
      lx_flush_3d_pipeline();
    } else {
      g.gpu_mesh_draws.push_back(md);
    }
    return;
  }

  for (const auto& t : tris) {
    LxVec3 a = lx_rotate_xyz({t.x1 * sx, t.y1 * sy, t.z1 * sz}, rx, ry, rz);
    LxVec3 b = lx_rotate_xyz({t.x2 * sx, t.y2 * sy, t.z2 * sz}, rx, ry, rz);
    LxVec3 c = lx_rotate_xyz({t.x3 * sx, t.y3 * sy, t.z3 * sz}, rx, ry, rz);
    a.x += tx; a.y += ty; a.z += tz;
    b.x += tx; b.y += ty; b.z += tz;
    c.x += tx; c.y += ty; c.z += tz;
    LxVec3 na, nb, nc;
    if (t.has_normals) {
      double isx = std::abs(sx) > 1e-8 ? 1.0 / sx : 0.0;
      double isy = std::abs(sy) > 1e-8 ? 1.0 / sy : 0.0;
      double isz = std::abs(sz) > 1e-8 ? 1.0 / sz : 0.0;
      na = lx_v3_normalize(lx_rotate_xyz({t.n1.x * isx, t.n1.y * isy, t.n1.z * isz}, rx, ry, rz));
      nb = lx_v3_normalize(lx_rotate_xyz({t.n2.x * isx, t.n2.y * isy, t.n2.z * isz}, rx, ry, rz));
      nc = lx_v3_normalize(lx_rotate_xyz({t.n3.x * isx, t.n3.y * isy, t.n3.z * isz}, rx, ry, rz));
    } else {
      na = nb = nc = lx_v3_normalize(lx_v3_cross(lx_v3_sub(b, a), lx_v3_sub(c, a)));
    }
    lx_submit_tri_full(a, b, c, na, nb, nc, t.u1, t.v1, t.u2, t.v2, t.u3, t.v3,
                       t.r, t.g, t.b, false, false, true);
  }
}

// ---- LiGame 3D Ultra: Quality, Post-Processing, Materials & Textures ----
void lx_ligame_set_aa(int64_t mode) {
  g_game().aa_mode = static_cast<int>(std::clamp<int64_t>(mode, 0, 2));
}

void lx_ligame_set_shadows(uint8_t enabled) {
  g_game().shadows_enabled = (enabled != 0);
}

void lx_ligame_set_shadow_res(int64_t res) {
  g_game().shadow_res = static_cast<int>(std::clamp<int64_t>(res, 128, 1024));
}

void lx_ligame_set_bloom(uint8_t enabled, double threshold, double intensity) {
  auto& g = g_game();
  g.bloom_enabled = (enabled != 0);
  g.bloom_threshold = std::clamp(threshold, 0.05, 4.0);
  g.bloom_intensity = std::clamp(intensity, 0.0, 2.5);
}

void lx_ligame_set_tonemap(uint8_t enabled) {
  g_game().tonemap_enabled = (enabled != 0);
}

void lx_ligame_set_material(double roughness, double metallic, double emissive) {
  auto& g = g_game();
  g.mat_roughness = std::clamp(roughness, 0.05, 1.0);
  g.mat_metallic = std::clamp(metallic, 0.0, 1.0);
  g.mat_emissive = std::clamp(emissive, 0.0, 5.0);
}

int64_t lx_ligame_tex_new(int64_t width, int64_t height) {
  auto& g = g_game();
  if (width <= 0 || height <= 0 || width > 2048 || height > 2048) return 0;
  if (g.textures.empty()) g.textures.emplace_back(); // reserve slot 0
  LxTexture tex;
  tex.width = static_cast<int>(width);
  tex.height = static_cast<int>(height);
  tex.rgba.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 4, 255);
  tex.alive = true;
  g.textures.push_back(std::move(tex));
  return static_cast<int64_t>(g.textures.size() - 1);
}

void lx_ligame_tex_free(int64_t id) {
  auto& g = g_game();
  if (id <= 0 || static_cast<size_t>(id) >= g.textures.size()) return;
  g.textures[static_cast<size_t>(id)].alive = false;
  g.textures[static_cast<size_t>(id)].rgba.clear();
  g.textures[static_cast<size_t>(id)].width = 0;
  g.textures[static_cast<size_t>(id)].height = 0;
  g.textures[static_cast<size_t>(id)].gpu_uploaded_ver = 0;
  lityx_gl::delete_texture(id);
  if (g.bound_tex == id) g.bound_tex = 0;
}

void lx_ligame_tex_set_pixel(int64_t id, int64_t x, int64_t y,
                             int64_t r, int64_t g_col, int64_t b, int64_t a) {
  auto& g = g_game();
  if (id <= 0 || static_cast<size_t>(id) >= g.textures.size()) return;
  auto& tex = g.textures[static_cast<size_t>(id)];
  if (!tex.alive || x < 0 || y < 0 || x >= tex.width || y >= tex.height) return;
  size_t i = (static_cast<size_t>(y) * tex.width + x) * 4;
  tex.rgba[i]     = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  tex.rgba[i + 1] = static_cast<uint8_t>(std::clamp<int64_t>(g_col, 0, 255));
  tex.rgba[i + 2] = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
  tex.rgba[i + 3] = static_cast<uint8_t>(std::clamp<int64_t>(a, 0, 255));
  tex.version++;
}

int64_t lx_ligame_tex_load_bmp(const LxString* path) {
  if (!path || path->length <= 0) return 0;
  std::ifstream ifs(to_std_str(path), std::ios::binary);
  if (!ifs) return 0;
  uint8_t hdr[54]{};
  ifs.read(reinterpret_cast<char*>(hdr), 54);
  if (ifs.gcount() != 54 || hdr[0] != 'B' || hdr[1] != 'M') return 0;
  uint32_t data_off = 0, dib_size = 0;
  int32_t w = 0, h = 0;
  uint16_t bpp = 0;
  uint32_t comp = 0;
  std::memcpy(&data_off, hdr + 10, 4);
  std::memcpy(&dib_size, hdr + 14, 4);
  std::memcpy(&w, hdr + 18, 4);
  std::memcpy(&h, hdr + 22, 4);
  std::memcpy(&bpp, hdr + 28, 2);
  std::memcpy(&comp, hdr + 30, 4);
  if (dib_size < 40 || w <= 0 || w > 2048 || h == 0 || h < -2048 || h > 2048) return 0;
  if ((bpp != 24 && bpp != 32) || comp != 0 || data_off < 54) return 0;
  bool top_down = (h < 0);
  int ah = top_down ? -h : h;
  int64_t tid = lx_ligame_tex_new(w, ah);
  if (tid <= 0) return 0;
  auto& tex = g_game().textures[static_cast<size_t>(tid)];
  uint32_t bytes_pp = bpp / 8;
  uint32_t row_bytes = ((static_cast<uint32_t>(w) * bytes_pp) + 3u) & ~3u;
  std::vector<uint8_t> row(row_bytes);
  ifs.seekg(data_off, std::ios::beg);
  for (int sy = 0; sy < ah; ++sy) {
    ifs.read(reinterpret_cast<char*>(row.data()), row_bytes);
    if (!ifs) { lx_ligame_tex_free(tid); return 0; }
    int dy = top_down ? sy : (ah - 1 - sy);
    for (int x = 0; x < w; ++x) {
      size_t di = (static_cast<size_t>(dy) * w + x) * 4;
      tex.rgba[di + 0] = row[x * bytes_pp + 2];
      tex.rgba[di + 1] = row[x * bytes_pp + 1];
      tex.rgba[di + 2] = row[x * bytes_pp + 0];
      tex.rgba[di + 3] = bytes_pp == 4 ? row[x * bytes_pp + 3] : 255;
    }
  }
  return tid;
}

int64_t lx_ligame_tex_procedural(int64_t kind, int64_t size,
                                 int64_t r1, int64_t g1, int64_t b1,
                                 int64_t r2, int64_t g2, int64_t b2) {
  int sz = static_cast<int>(std::clamp<int64_t>(size, 16, 512));
  int64_t tid = lx_ligame_tex_new(sz, sz);
  if (tid <= 0) return 0;
  auto& tex = g_game().textures[static_cast<size_t>(tid)];
  int k = static_cast<int>(kind) & 7;
  auto mix_col = [&](double t, int64_t& ro, int64_t& go, int64_t& bo, double shade = 1.0) {
    t = std::clamp(t, 0.0, 1.0);
    ro = std::clamp<int64_t>(static_cast<int64_t>((r1 + (r2 - r1) * t) * shade), 0, 255);
    go = std::clamp<int64_t>(static_cast<int64_t>((g1 + (g2 - g1) * t) * shade), 0, 255);
    bo = std::clamp<int64_t>(static_cast<int64_t>((b1 + (b2 - b1) * t) * shade), 0, 255);
  };
  for (int y = 0; y < sz; ++y) {
    double v = static_cast<double>(y) / sz;
    for (int x = 0; x < sz; ++x) {
      double u = static_cast<double>(x) / sz;
      double t = 0.5, shade = 1.0;
      if (k == 0) {
        // 0: Beveled architectural tile / deck panel
        double tu = u * 2.0 - std::floor(u * 2.0);
        double tv = v * 2.0 - std::floor(v * 2.0);
        int checker = ((static_cast<int>(std::floor(u * 2.0)) + static_cast<int>(std::floor(v * 2.0))) & 1);
        double edge = std::min({tu, 1.0 - tu, tv, 1.0 - tv});
        double n = lx_fbm_tile(u, v, 8, 3, 11);
        t = checker ? 0.85 : 0.12;
        if (edge < 0.05) { t = 0.0; shade = 0.42; }
        else if (edge < 0.10) { shade = 1.12; }
        else shade = 0.88 + 0.24 * n;
      } else if (k == 1) {
        // 1: Brushed sci-fi metal plating with rivets
        double brush = lx_fbm_tile(u * 0.25, v * 2.0, 16, 3, 23);
        double panel = (u < 0.035 || u > 0.965 || v < 0.035 || v > 0.965 || std::abs(v - 0.5) < 0.02) ? 0.45 : 1.0;
        double rivet = 0.0;
        double rx = std::min(std::abs(u - 0.09), std::abs(u - 0.91));
        double ry = std::min({std::abs(v - 0.09), std::abs(v - 0.42), std::abs(v - 0.58), std::abs(v - 0.91)});
        if (rx * rx + ry * ry < 0.00055) rivet = 0.35;
        t = std::clamp(0.35 + 0.45 * brush + rivet, 0.0, 1.0);
        shade = panel * (0.86 + 0.28 * brush);
      } else if (k == 2) {
        // 2: Stone / brick masonry with FBM grain
        int row = static_cast<int>(std::floor(v * 4.0));
        double bv = v * 4.0 - row;
        double bu = u * 2.0 + (row & 1) * 0.5;
        bu = bu - std::floor(bu);
        double n = lx_fbm_tile(u, v, 8, 4, 37);
        bool mortar = (bv < 0.08 || bu < 0.05);
        t = mortar ? 0.95 : (0.15 + 0.45 * n);
        shade = mortar ? 0.62 : (0.78 + 0.40 * n);
      } else if (k == 3) {
        // 3: Wood grain planks
        double plank = std::floor(v * 4.0);
        double pv = v * 4.0 - plank;
        double n = lx_fbm_tile(u, v, 6, 3, 53);
        double rings = 0.5 + 0.5 * std::sin((u * 3.0 + plank * 0.7 + n * 1.4) * LX_PI * 6.0);
        t = rings * 0.75 + n * 0.25;
        shade = (pv < 0.05 ? 0.50 : 0.85 + 0.25 * n);
      } else if (k == 4) {
        // 4: Organic grass / moss FBM
        double n1 = lx_fbm_tile(u, v, 8, 4, 71);
        double n2 = lx_fbm_tile(u + 0.3, v + 0.7, 16, 2, 89);
        t = std::clamp(n1 * 0.7 + n2 * 0.3, 0.0, 1.0);
        shade = 0.72 + 0.52 * n2;
      } else if (k == 5) {
        // 5: Crystal / Hexagonal glowing energy grid
        double hx = u * 6.0, hy = v * 6.0;
        double gx = std::abs(std::fmod(hx, 1.0) - 0.5) * 2.0;
        double gy = std::abs(std::fmod(hy + ((static_cast<int>(std::floor(hx)) & 1) ? 0.5 : 0.0), 1.0) - 0.5) * 2.0;
        double d = std::max(gx * 0.866 + gy * 0.5, gy);
        double facet = lx_fbm_tile(u, v, 8, 2, 97);
        if (d > 0.82) { t = 0.96; shade = 1.28; }
        else { t = 0.12 + 0.38 * facet; shade = 0.72 + 0.45 * (1.0 - d); }
      } else if (k == 6) {
        // 6: Water / Plasma caustic ripples
        double a = std::sin(u * LX_PI * 4.0 + std::cos(v * LX_PI * 4.0) * 1.4);
        double b = std::cos(v * LX_PI * 6.0 - std::sin(u * LX_PI * 4.0) * 1.2);
        double c = lx_fbm_tile(u, v, 6, 3, 113);
        double crest = std::pow(std::clamp(0.5 + 0.25 * a + 0.25 * b, 0.0, 1.0), 2.2);
        t = std::clamp(crest * 0.75 + c * 0.35, 0.0, 1.0);
        shade = 0.80 + 0.45 * crest;
      } else {
        // 7: Veined Marble / Mineral
        double n = lx_fbm_tile(u, v, 4, 4, 131);
        double vein = std::pow(std::abs(std::sin((u * 2.0 + v * 1.5 + n * 2.6) * LX_PI)), 0.35);
        t = 1.0 - vein;
        shade = 0.85 + 0.25 * vein;
      }
      int64_t ro, go, bo;
      mix_col(t, ro, go, bo, shade);
      size_t i = (static_cast<size_t>(y) * sz + x) * 4;
      tex.rgba[i]     = static_cast<uint8_t>(ro);
      tex.rgba[i + 1] = static_cast<uint8_t>(go);
      tex.rgba[i + 2] = static_cast<uint8_t>(bo);
      tex.rgba[i + 3] = 255;
    }
  }
  return tid;
}

void lx_ligame_bind_texture(int64_t id) {
  auto& g = g_game();
  if (id <= 0 || static_cast<size_t>(id) >= g.textures.size() || !g.textures[static_cast<size_t>(id)].alive) {
    g.bound_tex = 0;
  } else {
    g.bound_tex = id;
  }
}

// ---- LiGame 3D Math, Collision, Raycast & Projection ----
double lx_ligame_dist3d(double x1, double y1, double z1, double x2, double y2, double z2) {
  double dx = x2 - x1, dy = y2 - y1, dz = z2 - z1;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

uint8_t lx_ligame_collide_aabb3d(double x1, double y1, double z1, double w1, double h1, double d1,
                                 double x2, double y2, double z2, double w2, double h2, double d2) {
  if (w1 <= 0.0 || h1 <= 0.0 || d1 <= 0.0 || w2 <= 0.0 || h2 <= 0.0 || d2 <= 0.0) return 0;
  return (std::abs(x1 - x2) * 2.0 < (w1 + w2) &&
          std::abs(y1 - y2) * 2.0 < (h1 + h2) &&
          std::abs(z1 - z2) * 2.0 < (d1 + d2)) ? 1 : 0;
}

uint8_t lx_ligame_collide_sphere3d(double x1, double y1, double z1, double r1,
                                   double x2, double y2, double z2, double r2) {
  if (r1 < 0.0 || r2 < 0.0) return 0;
  double dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
  double rr = r1 + r2;
  return (dx * dx + dy * dy + dz * dz) <= rr * rr ? 1 : 0;
}

double lx_ligame_ray_sphere_hit(double ox, double oy, double oz, double dx, double dy, double dz,
                                double cx, double cy, double cz, double r) {
  if (r < 0.0) return -1.0;
  double len2 = dx * dx + dy * dy + dz * dz;
  if (!std::isfinite(len2) || len2 < 1e-18) return -1.0;
  double inv_len = 1.0 / std::sqrt(len2);
  LxVec3 dir{dx * inv_len, dy * inv_len, dz * inv_len};
  LxVec3 oc{ox - cx, oy - cy, oz - cz};
  double b = lx_v3_dot(oc, dir);
  double c = lx_v3_dot(oc, oc) - r * r;
  double disc = b * b - c;
  if (disc < 0.0) return -1.0;
  double s = std::sqrt(disc);
  double t0 = -b - s;
  if (t0 >= 0.0) return t0;
  double t1 = -b + s;
  return t1 >= 0.0 ? t1 : -1.0;
}

int64_t lx_ligame_project_x3d(double x, double y, double z) {
  LxScreenPoint sp{};
  if (!lx_project_cam(lx_world_to_camera({x, y, z}), sp)) return -1;
  return static_cast<int64_t>(std::lround(sp.x));
}

int64_t lx_ligame_project_y3d(double x, double y, double z) {
  LxScreenPoint sp{};
  if (!lx_project_cam(lx_world_to_camera({x, y, z}), sp)) return -1;
  return static_cast<int64_t>(std::lround(sp.y));
}

int64_t lx_ligame_triangle_count(void) { return g_game().tri_count; }

// ---- LiGame Present, Lifecycle, Input & Timing ----
void lx_ligame_present(void) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  if (gm.in_3d_pass) lx_flush_3d_pipeline();

  gm.prev_key_state = gm.key_state;
  gm.prev_mock_keys = gm.mock_keys;
  gm.mouse_wheel_frame = gm.mouse_wheel_accum;
  gm.mouse_wheel_accum = 0;

#ifdef _WIN32
  if (gm.hwnd && !gm.headless) {
    MSG msg{};
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) {
        gm.open = false;
        break;
      }
      TranslateMessage(&msg);
      DispatchMessageA(&msg);
    }
    if (gm.hwnd && gm.open && !IsIconic(gm.hwnd)) {
      if (lityx_gl::is_active()) {
        if (!gm.frame_3d_rendered) {
          lityx_gl::clear_backbuffer(gm.clear_r, gm.clear_g, gm.clear_b);
        }
        if (gm.hud_has_pixels || gm.hud_dirty) {
          lityx_gl::draw_hud_overlay(gm.width, gm.height, gm.hud_rgba.data(),
                                     gm.hud_dirty, gm.hud_dirty_y0, gm.hud_dirty_y1);
          gm.hud_dirty = false;
          gm.hud_dirty_y0 = gm.height;
          gm.hud_dirty_y1 = -1;
        }
        lityx_gl::present(gm.hwnd, gm.target_fps);
        gm.frame_3d_rendered = false;
      } else {
        lx_sync_rgb_to_bgra();
        HDC hdc = GetDC(gm.hwnd);
        if (hdc) {
          lx_blit_bgra_to_dc(gm.hwnd, hdc);
          ReleaseDC(gm.hwnd, hdc);
        }
      }
    }
  }
#endif

  gm.mouse_dx = gm.mouse_x - gm.prev_mouse_x;
  gm.mouse_dy = gm.mouse_y - gm.prev_mouse_y;
  gm.prev_mouse_x = gm.mouse_x;
  gm.prev_mouse_y = gm.mouse_y;

  auto now = std::chrono::steady_clock::now();
  if (gm.target_fps > 0 && !gm.headless) {
    auto next_tp = gm.last_frame_tp + std::chrono::microseconds(1000000 / gm.target_fps);
    if (now < next_tp) {
      std::this_thread::sleep_until(next_tp);
      now = std::chrono::steady_clock::now();
    }
  }
  double dt = std::chrono::duration<double>(now - gm.last_frame_tp).count();
  gm.last_delta = dt > 0.0 ? std::min(dt, 0.25) : 0.001;
  gm.current_fps = dt > 0.0001 ? 1.0 / dt : 60.0;
  gm.last_frame_tp = now;
  gm.frame_count++;
}

void lx_ligame_close(void) {
  auto& gm = g_game();
  gm.open = false;
#ifdef _WIN32
  lityx_gl::shutdown();
  if (gm.hwnd) {
    HWND h = gm.hwnd;
    gm.hwnd = nullptr;
    DestroyWindow(h);
    MSG msg{};
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {}
  }
#endif
}

uint8_t lx_ligame_save_frame(const LxString* path) {
  auto& gm = g_game();
  if (!gm.initialized || !path) return 0;
  if (lityx_gl::is_active()) {
    lityx_gl::readback_rgb(gm.width, gm.height, gm.rgb.data());
  }
  std::string p = to_std_str(path);
  std::string low = p;
  for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) return 0;
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".bmp") {
    uint32_t row_bytes = static_cast<uint32_t>((gm.width * 3 + 3) & ~3);
    uint32_t img_size = row_bytes * static_cast<uint32_t>(gm.height);
    uint32_t file_size = 54 + img_size;
    uint8_t hdr[54]{};
    hdr[0] = 'B'; hdr[1] = 'M';
    std::memcpy(hdr + 2, &file_size, 4);
    uint32_t off = 54; std::memcpy(hdr + 10, &off, 4);
    uint32_t dib = 40; std::memcpy(hdr + 14, &dib, 4);
    int32_t w = gm.width, h = gm.height;
    std::memcpy(hdr + 18, &w, 4); std::memcpy(hdr + 22, &h, 4);
    uint16_t planes = 1, bpp = 24;
    std::memcpy(hdr + 26, &planes, 2); std::memcpy(hdr + 28, &bpp, 2);
    std::memcpy(hdr + 34, &img_size, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), 54);
    std::vector<uint8_t> row(row_bytes, 0);
    for (int y = gm.height - 1; y >= 0; --y) {
      for (int x = 0; x < gm.width; ++x) {
        size_t idx = (static_cast<size_t>(y) * gm.width + x) * 3;
        row[x * 3 + 0] = gm.rgb[idx + 2];
        row[x * 3 + 1] = gm.rgb[idx + 1];
        row[x * 3 + 2] = gm.rgb[idx + 0];
      }
      ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
    }
    return ofs.good() ? 1 : 0;
  }
  ofs << "P6\n" << gm.width << " " << gm.height << "\n255\n";
  ofs.write(reinterpret_cast<const char*>(gm.rgb.data()), static_cast<std::streamsize>(gm.rgb.size()));
  return ofs.good() ? 1 : 0;
}

static inline bool lx_mock_key_is_down(const std::map<std::string, bool>& m, const std::string& k) {
  auto it = m.find(k);
  return it != m.end() && it->second;
}

uint8_t lx_ligame_key_down(const LxString* key) {
  std::string k = lx_upper_key(key);
  auto& gm = g_game();
  if (lx_mock_key_is_down(gm.mock_keys, k)) return 1;
  int vk = lx_key_name_to_vk(k);
  if (vk > 0 && vk < 256 && gm.key_state[vk]) return 1;
#ifdef _WIN32
  if (gm.hwnd == nullptr || gm.headless || GetForegroundWindow() == gm.hwnd) {
    if (vk != 0 && (GetAsyncKeyState(vk) & 0x8000)) return 1;
  }
#endif
  return 0;
}

uint8_t lx_ligame_key_pressed(const LxString* key) {
  std::string k = lx_upper_key(key);
  auto& gm = g_game();
  if (lx_mock_key_is_down(gm.mock_keys, k) && !lx_mock_key_is_down(gm.prev_mock_keys, k)) return 1;
  int vk = lx_key_name_to_vk(k);
  if (vk > 0 && vk < 256 && gm.key_state[vk] && !gm.prev_key_state[vk]) return 1;
  return 0;
}

uint8_t lx_ligame_key_released(const LxString* key) {
  std::string k = lx_upper_key(key);
  auto& gm = g_game();
  if (!lx_mock_key_is_down(gm.mock_keys, k) && lx_mock_key_is_down(gm.prev_mock_keys, k)) return 1;
  int vk = lx_key_name_to_vk(k);
  if (vk > 0 && vk < 256 && !gm.key_state[vk] && gm.prev_key_state[vk]) return 1;
  return 0;
}

void lx_ligame_mock_key(const LxString* key, uint8_t down) {
  g_game().mock_keys[lx_upper_key(key)] = (down != 0);
}

int64_t lx_ligame_mouse_x(void) { return g_game().mouse_x; }
int64_t lx_ligame_mouse_y(void) { return g_game().mouse_y; }
int64_t lx_ligame_mouse_dx(void) { return g_game().mouse_dx; }
int64_t lx_ligame_mouse_dy(void) { return g_game().mouse_dy; }
int64_t lx_ligame_mouse_wheel(void) { return g_game().mouse_wheel_frame; }

uint8_t lx_ligame_mouse_down(const LxString* btn) {
  std::string b = lx_upper_key(btn);
  if (b == "RIGHT") return g_game().mouse_right ? 1 : 0;
  if (b == "MIDDLE") return g_game().mouse_middle ? 1 : 0;
  return g_game().mouse_left ? 1 : 0;
}

uint8_t lx_ligame_collide_rect(int64_t x1, int64_t y1, int64_t w1, int64_t h1,
                               int64_t x2, int64_t y2, int64_t w2, int64_t h2) {
  if (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0) return 0;
  return (x1 < x2 + w2 && x1 + w1 > x2 && y1 < y2 + h2 && y1 + h1 > y2) ? 1 : 0;
}

uint8_t lx_ligame_collide_point_rect(int64_t px, int64_t py, int64_t x, int64_t y, int64_t w, int64_t h) {
  if (w <= 0 || h <= 0) return 0;
  return (px >= x && px < x + w && py >= y && py < y + h) ? 1 : 0;
}

uint8_t lx_ligame_collide_circle(double x1, double y1, double r1, double x2, double y2, double r2) {
  if (r1 < 0.0 || r2 < 0.0) return 0;
  double dx = x1 - x2, dy = y1 - y2;
  return (dx * dx + dy * dy) <= (r1 + r2) * (r1 + r2) ? 1 : 0;
}

double lx_ligame_fps(void) { return g_game().current_fps; }
double lx_ligame_delta(void) { return g_game().last_delta; }
double lx_ligame_time_elapsed(void) {
  auto& g = g_game();
  if (!g.initialized) return 0.0;
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - g.start_tp).count();
}
int64_t lx_ligame_frame_count(void) { return g_game().frame_count; }
int64_t lx_ligame_width(void) { return g_game().width; }
int64_t lx_ligame_height(void) { return g_game().height; }

// ---- crypto & path ----
LxString* lx_crypto_sha256(const LxString* s) {
  return lx_str_from_cstr(sha256_hex(to_std_str(s)).c_str());
}

LxString* lx_crypto_b64_encode(const LxString* s) {
  static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string in = to_std_str(s);
  std::string out;
  int val = 0, valb = -6;
  for (unsigned char c : in) {
    val = (val << 8) + c;
    valb += 8;
    while (valb >= 0) {
      out.push_back(tbl[(val >> valb) & 0x3F]);
      valb -= 6;
    }
  }
  if (valb > -6) out.push_back(tbl[((val << 8) >> (valb + 8)) & 0x3F]);
  while (out.size() % 4) out.push_back('=');
  return lx_str_from_cstr(out.c_str());
}

LxString* lx_crypto_b64_decode(const LxString* s) {
  static const int T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  std::string in = to_std_str(s);
  std::string out;
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (T[c] == -1) break;
    val = (val << 6) + T[c];
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return lx_str_from_cstr(out.c_str());
}

LxString* lx_crypto_hex_encode(const LxString* s) {
  std::string in = to_std_str(s);
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (unsigned char c : in) oss << std::setw(2) << static_cast<int>(c);
  return lx_str_from_cstr(oss.str().c_str());
}

LxString* lx_path_join(const LxString* a, const LxString* b) {
  fs::path p = fs::path(to_std_str(a)) / fs::path(to_std_str(b));
  return lx_str_from_cstr(p.lexically_normal().string().c_str());
}

LxString* lx_path_basename(const LxString* p) {
  return lx_str_from_cstr(fs::path(to_std_str(p)).filename().string().c_str());
}

LxString* lx_path_dirname(const LxString* p) {
  return lx_str_from_cstr(fs::path(to_std_str(p)).parent_path().string().c_str());
}

LxString* lx_path_ext(const LxString* p) {
  return lx_str_from_cstr(fs::path(to_std_str(p)).extension().string().c_str());
}

// ---- ffi (Foreign Function Interface — Load C/C++/Rust/C# shared libraries) ----
static std::vector<void*>& lx_ffi_handles() {
  static std::vector<void*> handles(1, nullptr); // 1-based handles
  return handles;
}

static void* lx_ffi_sym(int64_t handle, const LxString* symbol) {
  auto& hs = lx_ffi_handles();
  if (handle <= 0 || static_cast<size_t>(handle) >= hs.size() || !hs[static_cast<size_t>(handle)] || !symbol) {
    return nullptr;
  }
  std::string name = to_std_str(symbol);
  if (name.empty()) return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(hs[static_cast<size_t>(handle)]), name.c_str()));
#else
  return dlsym(hs[static_cast<size_t>(handle)], name.c_str());
#endif
}

int64_t lx_ffi_load(const LxString* path) {
  if (!path || path->length <= 0) return 0;
  std::string p = to_std_str(path);
#ifdef _WIN32
  void* lib = reinterpret_cast<void*>(LoadLibraryA(p.c_str()));
#else
  void* lib = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!lib) return 0;
  auto& hs = lx_ffi_handles();
  hs.push_back(lib);
  return static_cast<int64_t>(hs.size() - 1);
}

uint8_t lx_ffi_close(int64_t handle) {
  auto& hs = lx_ffi_handles();
  if (handle <= 0 || static_cast<size_t>(handle) >= hs.size() || !hs[static_cast<size_t>(handle)]) {
    return 0;
  }
#ifdef _WIN32
  BOOL ok = FreeLibrary(reinterpret_cast<HMODULE>(hs[static_cast<size_t>(handle)]));
  hs[static_cast<size_t>(handle)] = nullptr;
  return ok ? 1 : 0;
#else
  int rc = dlclose(hs[static_cast<size_t>(handle)]);
  hs[static_cast<size_t>(handle)] = nullptr;
  return rc == 0 ? 1 : 0;
#endif
}

uint8_t lx_ffi_has(int64_t handle, const LxString* symbol) {
  return lx_ffi_sym(handle, symbol) != nullptr ? 1 : 0;
}

int64_t lx_ffi_call_i64_0(int64_t handle, const LxString* symbol) {
  using Fn = int64_t(*)();
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn() : 0;
}
int64_t lx_ffi_call_i64_1(int64_t handle, const LxString* symbol, int64_t a) {
  using Fn = int64_t(*)(int64_t);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a) : 0;
}
int64_t lx_ffi_call_i64_2(int64_t handle, const LxString* symbol, int64_t a, int64_t b) {
  using Fn = int64_t(*)(int64_t, int64_t);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a, b) : 0;
}
int64_t lx_ffi_call_i64_3(int64_t handle, const LxString* symbol, int64_t a, int64_t b, int64_t c) {
  using Fn = int64_t(*)(int64_t, int64_t, int64_t);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a, b, c) : 0;
}

double lx_ffi_call_f64_0(int64_t handle, const LxString* symbol) {
  using Fn = double(*)();
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn() : 0.0;
}
double lx_ffi_call_f64_1(int64_t handle, const LxString* symbol, double a) {
  using Fn = double(*)(double);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a) : 0.0;
}
double lx_ffi_call_f64_2(int64_t handle, const LxString* symbol, double a, double b) {
  using Fn = double(*)(double, double);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a, b) : 0.0;
}
double lx_ffi_call_f64_3(int64_t handle, const LxString* symbol, double a, double b, double c) {
  using Fn = double(*)(double, double, double);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  return fn ? fn(a, b, c) : 0.0;
}

LxString* lx_ffi_call_str_0(int64_t handle, const LxString* symbol) {
  using Fn = const char*(*)();
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  if (!fn) return lx_str_from_cstr("");
  const char* res = fn();
  return lx_str_from_cstr(res ? res : "");
}
LxString* lx_ffi_call_str_1(int64_t handle, const LxString* symbol, const LxString* a) {
  using Fn = const char*(*)(const char*);
  auto fn = reinterpret_cast<Fn>(lx_ffi_sym(handle, symbol));
  if (!fn) return lx_str_from_cstr("");
  std::string in = to_std_str(a);
  const char* res = fn(in.c_str());
  return lx_str_from_cstr(res ? res : "");
}

// ============================================================
// Lityx 20.0.0 Native Standard Modules: tr, vec, color, timer
// ============================================================

LxString* lx_tr_upper(const LxString* s) { return lx_str_upper(s); }
LxString* lx_tr_lower(const LxString* s) { return lx_str_lower(s); }
LxString* lx_tr_title(const LxString* s) { return lx_str_title(s); }

LxString* lx_tr_fold(const LxString* s) {
  std::string out = lx_utf8::fold_ascii_tr(to_std_str(s));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

LxString* lx_tr_slug(const LxString* s) {
  std::string out = lx_utf8::slug_tr(to_std_str(s));
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

int64_t lx_tr_compare(const LxString* a, const LxString* b) {
  return lx_utf8::tr_compare(to_std_str(a), to_std_str(b));
}

uint8_t lx_tr_is_vowel(const LxString* ch) {
  std::string s = to_std_str(ch);
  if (s.empty()) return 0;
  size_t pos = 0;
  return lx_utf8::tr_is_vowel_cp(lx_utf8::decode_next(s.data(), s.size(), pos)) ? 1 : 0;
}

int64_t lx_tr_count_vowels(const LxString* s) {
  return lx_utf8::tr_count_vowels(to_std_str(s));
}

int64_t lx_tr_word_count(const LxString* s) {
  return lx_utf8::tr_word_count(to_std_str(s));
}

LxString* lx_tr_number_to_words(int64_t n) {
  std::string out = lx_utf8::tr_number_to_words(n);
  return lx_str_from_bytes(out.data(), static_cast<int64_t>(out.size()));
}

// ---- vec ----
double lx_vec_len3(double x, double y, double z) {
  return std::sqrt(x * x + y * y + z * z);
}
double lx_vec_dist3(double x1, double y1, double z1, double x2, double y2, double z2) {
  double dx = x2 - x1, dy = y2 - y1, dz = z2 - z1;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}
double lx_vec_dot3(double x1, double y1, double z1, double x2, double y2, double z2) {
  return x1 * x2 + y1 * y2 + z1 * z2;
}
double lx_vec_lerp(double a, double b, double t) { return a + (b - a) * t; }
double lx_vec_clamp(double x, double lo, double hi) { return std::max(lo, std::min(hi, x)); }
double lx_vec_smoothstep(double e0, double e1, double x) {
  double denom = (e1 - e0);
  double t = std::abs(denom) > 1e-12 ? lx_vec_clamp((x - e0) / denom, 0.0, 1.0) : 0.0;
  return t * t * (3.0 - 2.0 * t);
}
double lx_vec_remap(double v, double a, double b, double c, double d) {
  double denom = (b - a);
  double t = std::abs(denom) > 1e-12 ? (v - a) / denom : 0.0;
  return c + (d - c) * t;
}
double lx_vec_deg(double rad) { return rad * (180.0 / 3.14159265358979323846); }
double lx_vec_rad(double deg) { return deg * (3.14159265358979323846 / 180.0); }
double lx_vec_angle2d(double x1, double y1, double x2, double y2) {
  return std::atan2(y2 - y1, x2 - x1) * (180.0 / 3.14159265358979323846);
}

// ---- color ----
static int64_t lx_parse_hex_rgb(const LxString* hex) {
  std::string s = to_std_str(hex);
  if (!s.empty() && s[0] == '#') s = s.substr(1);
  if (s.size() == 3) {
    s = std::string() + s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
  }
  if (s.size() < 6) return 0;
  return std::strtoll(s.substr(0, 6).c_str(), nullptr, 16);
}

static void lx_hsl_to_rgb(double h, double s, double l, int64_t& r, int64_t& g, int64_t& b) {
  h = std::fmod(h, 360.0);
  if (h < 0.0) h += 360.0;
  s = std::max(0.0, std::min(1.0, s));
  l = std::max(0.0, std::min(1.0, l));
  double c = (1.0 - std::abs(2.0 * l - 1.0)) * s;
  double x = c * (1.0 - std::abs(std::fmod(h / 60.0, 2.0) - 1.0));
  double m = l - c * 0.5;
  double rf = 0, gf = 0, bf = 0;
  if (h < 60) { rf = c; gf = x; }
  else if (h < 120) { rf = x; gf = c; }
  else if (h < 180) { gf = c; bf = x; }
  else if (h < 240) { gf = x; bf = c; }
  else if (h < 300) { rf = x; bf = c; }
  else { rf = c; bf = x; }
  r = std::clamp<int64_t>(std::llround((rf + m) * 255.0), 0, 255);
  g = std::clamp<int64_t>(std::llround((gf + m) * 255.0), 0, 255);
  b = std::clamp<int64_t>(std::llround((bf + m) * 255.0), 0, 255);
}

LxString* lx_color_rgb_hex(int64_t r, int64_t g, int64_t b) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "#%02X%02X%02X",
                static_cast<unsigned>(std::clamp<int64_t>(r, 0, 255)),
                static_cast<unsigned>(std::clamp<int64_t>(g, 0, 255)),
                static_cast<unsigned>(std::clamp<int64_t>(b, 0, 255)));
  return lx_str_from_cstr(buf);
}
int64_t lx_color_hex_r(const LxString* hex) { return (lx_parse_hex_rgb(hex) >> 16) & 0xFF; }
int64_t lx_color_hex_g(const LxString* hex) { return (lx_parse_hex_rgb(hex) >> 8) & 0xFF; }
int64_t lx_color_hex_b(const LxString* hex) { return lx_parse_hex_rgb(hex) & 0xFF; }
int64_t lx_color_lerp_r(int64_t r1, int64_t r2, double t) { return std::clamp<int64_t>(std::llround(r1 + (r2 - r1) * t), 0, 255); }
int64_t lx_color_lerp_g(int64_t g1, int64_t g2, double t) { return std::clamp<int64_t>(std::llround(g1 + (g2 - g1) * t), 0, 255); }
int64_t lx_color_lerp_b(int64_t b1, int64_t b2, double t) { return std::clamp<int64_t>(std::llround(b1 + (b2 - b1) * t), 0, 255); }
int64_t lx_color_hsl_r(double h, double s, double l) { int64_t r, g, b; lx_hsl_to_rgb(h, s, l, r, g, b); return r; }
int64_t lx_color_hsl_g(double h, double s, double l) { int64_t r, g, b; lx_hsl_to_rgb(h, s, l, r, g, b); return g; }
int64_t lx_color_hsl_b(double h, double s, double l) { int64_t r, g, b; lx_hsl_to_rgb(h, s, l, r, g, b); return b; }
double lx_color_luma(int64_t r, int64_t g, int64_t b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

// ---- timer ----
int64_t lx_timer_now_ms(void) {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}
int64_t lx_timer_now_us(void) {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
int64_t lx_timer_since_ms(int64_t start_ms) {
  return lx_timer_now_ms() - start_ms;
}
LxString* lx_timer_format_ms(int64_t ms) {
  if (ms < 0) ms = 0;
  char buf[64];
  if (ms < 1000) {
    std::snprintf(buf, sizeof(buf), "%lld ms", static_cast<long long>(ms));
  } else if (ms < 60000) {
    std::snprintf(buf, sizeof(buf), "%.2f sn", static_cast<double>(ms) / 1000.0);
  } else {
    int64_t mins = ms / 60000;
    double secs = static_cast<double>(ms % 60000) / 1000.0;
    std::snprintf(buf, sizeof(buf), "%lld dk %.2f sn", static_cast<long long>(mins), secs);
  }
  return lx_str_from_cstr(buf);
}
double lx_timer_fps_from_ms(double frame_ms) {
  return frame_ms > 1e-6 ? 1000.0 / frame_ms : 0.0;
}

} // extern "C"
