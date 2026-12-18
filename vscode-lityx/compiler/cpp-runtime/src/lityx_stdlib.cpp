#include "lityx_runtime.hpp"
#include "lityx_gc.hpp"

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
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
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
        return lx_dyn_float(std::strtod(num_str.c_str(), nullptr));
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

// ---- ligame 2D Engine State ----
struct LigameState {
  int width = 640;
  int height = 480;
  std::string title = "Lityx 2D";
  std::vector<uint8_t> rgb; // 3 bytes per pixel (R, G, B)
  std::vector<double> depth;
  double camera_x = 0.0;
  double camera_y = 1.8;
  double camera_z = 6.0;
  double camera_yaw = 0.0;
  double camera_pitch = 0.0;
  double camera_fov = 70.0;
  bool initialized = false;
  bool open = false;
  bool headless = false;
  bool cursor_visible = true;
  int target_fps = 0;
  int64_t frame_count = 0;
  int64_t mouse_x = 0;
  int64_t mouse_y = 0;
  bool mouse_left = false;
  bool mouse_right = false;
  double last_delta = 0.016;
  double current_fps = 60.0;
  std::chrono::steady_clock::time_point last_frame_tp;
  std::map<std::string, bool> mock_keys;
#ifdef _WIN32
  HWND hwnd = nullptr;
  std::vector<uint8_t> bgra;
#endif
};

LigameState& g_game() {
  static LigameState s;
  return s;
}

struct LxVec3 { double x, y, z; };

LxVec3 lx_v3_sub(LxVec3 a, LxVec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
LxVec3 lx_v3_cross(LxVec3 a, LxVec3 b) {
  return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
double lx_v3_dot(LxVec3 a, LxVec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
LxVec3 lx_v3_normalize(LxVec3 v) {
  double n = std::sqrt(lx_v3_dot(v,v));
  return n > 1e-12 ? LxVec3{v.x/n,v.y/n,v.z/n} : LxVec3{0,1,0};
}
LxVec3 lx_rotate_xyz(LxVec3 p, double rx, double ry, double rz) {
  const double x = rx * 0.017453292519943295;
  const double y = ry * 0.017453292519943295;
  const double z = rz * 0.017453292519943295;
  double c=std::cos(x), q=std::sin(x);
  p = {p.x, p.y*c-p.z*q, p.y*q+p.z*c};
  c=std::cos(y); q=std::sin(y);
  p = {p.x*c+p.z*q, p.y, -p.x*q+p.z*c};
  c=std::cos(z); q=std::sin(z);
  return {p.x*c-p.y*q, p.x*q+p.y*c, p.z};
}
LxVec3 lx_world_to_camera(LxVec3 p) {
  auto& g = g_game();
  LxVec3 d{p.x-g.camera_x, p.y-g.camera_y, p.z-g.camera_z};
  const double yaw=g.camera_yaw*0.017453292519943295;
  const double pitch=g.camera_pitch*0.017453292519943295;
  const double cy=std::cos(yaw), sy=std::sin(yaw);
  const double cp=std::cos(pitch), sp=std::sin(pitch);
  const double vx=d.x*cy-d.z*sy;
  const double vz=d.x*sy+d.z*cy;
  const double vy=d.y*cp-vz*sp;
  const double vz2=d.y*sp+vz*cp;
  return {vx,vy,-vz2};
}
struct LxScreenPoint { double x,y,z; };
bool lx_project3d(LxVec3 p, LxScreenPoint& out) {
  auto& g=g_game();
  if (p.z < 0.08) return false;
  const double fov=std::clamp(g.camera_fov, 25.0, 120.0);
  const double focal=(static_cast<double>(g.height)*0.5)/std::tan(fov*0.008726646259971648);
  out.x=static_cast<double>(g.width)*0.5+(p.x*focal/p.z);
  out.y=static_cast<double>(g.height)*0.5-(p.y*focal/p.z);
  out.z=p.z;
  return std::isfinite(out.x)&&std::isfinite(out.y)&&
         std::abs(out.x)<=10000000.0&&std::abs(out.y)<=10000000.0;
}
void lx_raster_triangle(const LxScreenPoint& a,const LxScreenPoint& b,const LxScreenPoint& c,
                        int64_t red,int64_t green,int64_t blue,double light) {
  auto& g=g_game();
  if (!g.initialized || g.depth.size()!=static_cast<size_t>(g.width)*static_cast<size_t>(g.height)) return;
  const double area=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
  if (std::abs(area)<1e-8) return;
  int minx=std::max(0,static_cast<int>(std::floor(std::min({a.x,b.x,c.x}))));
  int maxx=std::min(g.width-1,static_cast<int>(std::ceil(std::max({a.x,b.x,c.x}))));
  int miny=std::max(0,static_cast<int>(std::floor(std::min({a.y,b.y,c.y}))));
  int maxy=std::min(g.height-1,static_cast<int>(std::ceil(std::max({a.y,b.y,c.y}))));
  const double inv_area=1.0/area;
  const double lr=std::clamp(light,0.0,1.0);
  const uint8_t cr=static_cast<uint8_t>(std::clamp(red*lr,0.0,255.0));
  const uint8_t cg=static_cast<uint8_t>(std::clamp(green*lr,0.0,255.0));
  const uint8_t cb=static_cast<uint8_t>(std::clamp(blue*lr,0.0,255.0));
  for(int y=miny;y<=maxy;++y) for(int x=minx;x<=maxx;++x) {
    const double px=x+0.5, py=y+0.5;
    const double w0=((b.x-px)*(c.y-py)-(b.y-py)*(c.x-px))*inv_area;
    const double w1=((c.x-px)*(a.y-py)-(c.y-py)*(a.x-px))*inv_area;
    const double w2=1.0-w0-w1;
    if(w0 < -1e-7 || w1 < -1e-7 || w2 < -1e-7) continue;
    const double z=1.0/(w0/a.z+w1/b.z+w2/c.z);
    const size_t idx=static_cast<size_t>(y)*static_cast<size_t>(g.width)+static_cast<size_t>(x);
    if(z>=g.depth[idx]) continue;
    g.depth[idx]=z;
    const size_t ci=idx*3;
    g.rgb[ci]=cr; g.rgb[ci+1]=cg; g.rgb[ci+2]=cb;
  }
}
void lx_draw_triangle3d(LxVec3 a,LxVec3 b,LxVec3 c,int64_t r,int64_t g,int64_t bl) {
  const LxVec3 normal=lx_v3_normalize(lx_v3_cross(lx_v3_sub(b,a),lx_v3_sub(c,a)));
  const LxVec3 light=lx_v3_normalize({-0.35,0.82,-0.44});
  const double diffuse=std::max(0.0,lx_v3_dot(normal,light));
  const double intensity=0.24+0.76*diffuse;
  LxScreenPoint pa{},pb{},pc{};
  if(!lx_project3d(lx_world_to_camera(a),pa) || !lx_project3d(lx_world_to_camera(b),pb) || !lx_project3d(lx_world_to_camera(c),pc)) return;
  lx_raster_triangle(pa,pb,pc,r,g,bl,intensity);
}
void lx_draw_quad3d(LxVec3 a,LxVec3 b,LxVec3 c,LxVec3 d,int64_t r,int64_t g,int64_t bl) {
  lx_draw_triangle3d(a,b,c,r,g,bl);
  lx_draw_triangle3d(a,c,d,r,g,bl);
}

#ifdef _WIN32
LRESULT CALLBACK lx_win_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  auto& gm = g_game();
  switch (msg) {
    case WM_CLOSE:
      gm.open = false;
      gm.hwnd = nullptr;
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      gm.open = false;
      gm.hwnd = nullptr;
      PostQuitMessage(0);
      return 0;
    case WM_ERASEBKGND:
      return 1;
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
    case WM_MOUSEMOVE: {
      RECT cr{};
      int cw = gm.width > 0 ? gm.width : 1;
      int ch = gm.height > 0 ? gm.height : 1;
      if (GetClientRect(hwnd, &cr)) {
        cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
        ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
      }
      int cx = static_cast<int>(static_cast<int16_t>(LOWORD(lParam)));
      int cy = static_cast<int>(static_cast<int16_t>(HIWORD(lParam)));
      gm.mouse_x = std::clamp<int64_t>((static_cast<int64_t>(cx) * gm.width) / cw, 0, gm.width - 1);
      gm.mouse_y = std::clamp<int64_t>((static_cast<int64_t>(cy) * gm.height) / ch, 0, gm.height - 1);
      return 0;
    }
    case WM_LBUTTONDOWN:
      gm.mouse_left = true;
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
    case WM_KILLFOCUS:
      gm.mouse_left = false;
      gm.mouse_right = false;
      return 0;
    default:
      break;
  }
  return DefWindowProcA(hwnd, msg, wParam, lParam);
}
#endif

// Crisp 5x7 ASCII bitmap glyphs for basic characters
static const uint8_t* glyph_5x7(char ch) {
  static const uint8_t empty[5] = {0, 0, 0, 0, 0};
  static const uint8_t digits[10][5] = {
      {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00},
      {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31},
      {0x18, 0x14, 0x12, 0x7F, 0x10}, {0x27, 0x45, 0x45, 0x45, 0x39},
      {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03},
      {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E}};
  static const uint8_t upper[26][5] = {
      {0x7E, 0x11, 0x11, 0x11, 0x7E}, {0x7F, 0x49, 0x49, 0x49, 0x36},
      {0x3E, 0x41, 0x41, 0x41, 0x22}, {0x7F, 0x41, 0x41, 0x22, 0x1C},
      {0x7F, 0x49, 0x49, 0x49, 0x41}, {0x7F, 0x09, 0x09, 0x09, 0x01},
      {0x3E, 0x41, 0x49, 0x49, 0x7A}, {0x7F, 0x08, 0x08, 0x08, 0x7F},
      {0x00, 0x41, 0x7F, 0x41, 0x00}, {0x20, 0x40, 0x41, 0x3F, 0x01},
      {0x7F, 0x08, 0x14, 0x22, 0x41}, {0x7F, 0x40, 0x40, 0x40, 0x40},
      {0x7F, 0x02, 0x0C, 0x02, 0x7F}, {0x7F, 0x04, 0x08, 0x10, 0x7F},
      {0x3E, 0x41, 0x41, 0x41, 0x3E}, {0x7F, 0x09, 0x09, 0x09, 0x06},
      {0x3E, 0x41, 0x51, 0x21, 0x5E}, {0x7F, 0x09, 0x19, 0x29, 0x46},
      {0x46, 0x49, 0x49, 0x49, 0x31}, {0x01, 0x01, 0x7F, 0x01, 0x01},
      {0x3F, 0x40, 0x40, 0x40, 0x3F}, {0x1F, 0x20, 0x40, 0x20, 0x1F},
      {0x3F, 0x40, 0x38, 0x40, 0x3F}, {0x63, 0x14, 0x08, 0x14, 0x63},
      {0x07, 0x08, 0x70, 0x08, 0x07}, {0x61, 0x51, 0x49, 0x45, 0x43}};
  if (ch >= '0' && ch <= '9') return digits[ch - '0'];
  char u = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (u >= 'A' && u <= 'Z') return upper[u - 'A'];
  if (ch == ':') { static const uint8_t c[5] = {0x00, 0x36, 0x36, 0x00, 0x00}; return c; }
  if (ch == '-') { static const uint8_t c[5] = {0x08, 0x08, 0x08, 0x08, 0x08}; return c; }
  if (ch == '+') { static const uint8_t c[5] = {0x08, 0x08, 0x3E, 0x08, 0x08}; return c; }
  if (ch == '!') { static const uint8_t c[5] = {0x00, 0x00, 0x5F, 0x00, 0x00}; return c; }
  if (ch == '.') { static const uint8_t c[5] = {0x00, 0x60, 0x60, 0x00, 0x00}; return c; }
  if (ch == ',') { static const uint8_t c[5] = {0x00, 0x50, 0x30, 0x00, 0x00}; return c; }
  if (ch == '/') { static const uint8_t c[5] = {0x20, 0x10, 0x08, 0x04, 0x02}; return c; }
  if (ch == '|') { static const uint8_t c[5] = {0x00, 0x00, 0x7F, 0x00, 0x00}; return c; }
  if (ch == '[') { static const uint8_t c[5] = {0x00, 0x7F, 0x41, 0x41, 0x00}; return c; }
  if (ch == ']') { static const uint8_t c[5] = {0x00, 0x41, 0x41, 0x7F, 0x00}; return c; }
  if (ch == '(') { static const uint8_t c[5] = {0x00, 0x1C, 0x22, 0x41, 0x00}; return c; }
  if (ch == ')') { static const uint8_t c[5] = {0x00, 0x41, 0x22, 0x1C, 0x00}; return c; }
  if (ch == '%') { static const uint8_t c[5] = {0x23, 0x13, 0x08, 0x64, 0x62}; return c; }
  if (ch == '?') { static const uint8_t c[5] = {0x02, 0x01, 0x51, 0x09, 0x06}; return c; }
  if (ch == '_') { static const uint8_t c[5] = {0x40, 0x40, 0x40, 0x40, 0x40}; return c; }
  if (ch == '*') { static const uint8_t c[5] = {0x14, 0x08, 0x3E, 0x08, 0x14}; return c; }
  return empty;
}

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

// ---- ligame 2D Engine ----
uint8_t lx_ligame_init(const LxString* title, int64_t width, int64_t height) {
  auto& g = g_game();
  g.width = width > 0 ? static_cast<int>(width) : 640;
  g.height = height > 0 ? static_cast<int>(height) : 480;
  g.title = to_std_str(title);
  const size_t pixel_count = static_cast<size_t>(g.width) * static_cast<size_t>(g.height);
  g.rgb.assign(pixel_count * 3, 0);
  g.depth.assign(pixel_count, std::numeric_limits<double>::infinity());
  g.initialized = true;
  g.open = true;
  g.frame_count = 0;
  g.last_frame_tp = std::chrono::steady_clock::now();
#ifdef _WIN32
  g.bgra.assign(static_cast<size_t>(g.width) * static_cast<size_t>(g.height) * 4, 0);
  if (!g.headless && g.hwnd == nullptr) {
    HINSTANCE hi = GetModuleHandleA(nullptr);
    static bool cls_registered = false;
    if (!cls_registered) {
      WNDCLASSA wc{};
      wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
      wc.lpfnWndProc = lx_win_proc;
      wc.hInstance = hi;
      wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
      wc.hIcon = LoadIconA(nullptr, IDI_APPLICATION);
      wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
      wc.lpszClassName = "LityxGameWindow";
      RegisterClassA(&wc);
      cls_registered = true;
    }
    RECT rc{0, 0, g.width, g.height};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
    int win_w = rc.right - rc.left;
    int win_h = rc.bottom - rc.top;
    int scr_w = GetSystemMetrics(SM_CXSCREEN);
    int scr_h = GetSystemMetrics(SM_CYSCREEN);
    int pos_x = scr_w > win_w ? (scr_w - win_w) / 2 : CW_USEDEFAULT;
    int pos_y = scr_h > win_h ? (scr_h - win_h) / 2 : CW_USEDEFAULT;
    g.hwnd = CreateWindowExA(0, "LityxGameWindow", g.title.c_str(),
                             WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                             pos_x, pos_y, win_w, win_h,
                             nullptr, nullptr, hi, nullptr);
    if (g.hwnd) {
      ShowWindow(g.hwnd, SW_SHOW);
      UpdateWindow(g.hwnd);
    }
  }
#endif
  return 1;
}

void lx_ligame_set_headless(uint8_t headless) { g_game().headless = (headless != 0); }

void lx_ligame_set_title(const LxString* title) {
  auto& gm = g_game();
  gm.title = to_std_str(title);
#ifdef _WIN32
  if (gm.hwnd && !gm.headless) {
    SetWindowTextA(gm.hwnd, gm.title.c_str());
  }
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
  if (!gm.initialized || x < 0 || y < 0 || x >= gm.width || y >= gm.height) return;
  size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(gm.width) + static_cast<size_t>(x)) * 3;
  gm.rgb[idx] = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  gm.rgb[idx + 1] = static_cast<uint8_t>(std::clamp<int64_t>(g, 0, 255));
  gm.rgb[idx + 2] = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
}

void lx_ligame_clear(int64_t r, int64_t g, int64_t b) {
  auto& gm = g_game();
  if (!gm.initialized) return;
  uint8_t cr = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
  uint8_t cg = static_cast<uint8_t>(std::clamp<int64_t>(g, 0, 255));
  uint8_t cb = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
  for (size_t i = 0; i < gm.rgb.size(); i += 3) {
    gm.rgb[i] = cr;
    gm.rgb[i + 1] = cg;
    gm.rgb[i + 2] = cb;
  }
}

void lx_ligame_rect(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b) {
  for (int64_t py = y; py < y + h; ++py) {
    for (int64_t px = x; px < x + w; ++px) lx_ligame_pixel(px, py, r, g, b);
  }
}

void lx_ligame_rect_outline(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b) {
  for (int64_t px = x; px < x + w; ++px) {
    lx_ligame_pixel(px, y, r, g, b);
    lx_ligame_pixel(px, y + h - 1, r, g, b);
  }
  for (int64_t py = y; py < y + h; ++py) {
    lx_ligame_pixel(x, py, r, g, b);
    lx_ligame_pixel(x + w - 1, py, r, g, b);
  }
}

void lx_ligame_circle(int64_t cx, int64_t cy, int64_t radius, int64_t r, int64_t g, int64_t b) {
  int64_t r2 = radius * radius;
  for (int64_t dy = -radius; dy <= radius; ++dy) {
    for (int64_t dx = -radius; dx <= radius; ++dx) {
      if (dx * dx + dy * dy <= r2) lx_ligame_pixel(cx + dx, cy + dy, r, g, b);
    }
  }
}

void lx_ligame_line(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t r, int64_t g, int64_t b) {
  int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
  int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
  int64_t err = dx + dy;
  for (;;) {
    lx_ligame_pixel(x1, y1, r, g, b);
    if (x1 == x2 && y1 == y2) break;
    int64_t e2 = 2 * err;
    if (e2 >= dy) { err += dy; x1 += sx; }
    if (e2 <= dx) { err += dx; y1 += sy; }
  }
}

void lx_ligame_text(int64_t x, int64_t y, const LxString* msg, int64_t r, int64_t g, int64_t b) {
  if (!msg) return;
  int64_t cx = x;
  for (int64_t i = 0; i < msg->length; ++i) {
    const uint8_t* cols = glyph_5x7(msg->data[i]);
    for (int c = 0; c < 5; ++c) {
      for (int row = 0; row < 7; ++row) {
        if ((cols[c] >> row) & 1) lx_ligame_pixel(cx + c, y + row, r, g, b);
      }
    }
    cx += 6;
  }
}

void lx_ligame_text_scaled(int64_t x, int64_t y, const LxString* msg, int64_t scale, int64_t r, int64_t g, int64_t b) {
  if (!msg) return;
  int64_t sc = std::max<int64_t>(1, std::min<int64_t>(scale, 12));
  int64_t cx = x;
  for (int64_t i = 0; i < msg->length; ++i) {
    const uint8_t* cols = glyph_5x7(msg->data[i]);
    for (int c = 0; c < 5; ++c) {
      for (int row = 0; row < 7; ++row) {
        if ((cols[c] >> row) & 1) {
          lx_ligame_rect(cx + c * sc, y + row * sc, sc, sc, r, g, b);
        }
      }
    }
    cx += 6 * sc;
  }
}


void lx_ligame_begin_3d(void) {
  auto& g=g_game();
  if(!g.initialized) return;
  if(g.depth.size()!=static_cast<size_t>(g.width)*static_cast<size_t>(g.height))
    g.depth.assign(static_cast<size_t>(g.width)*static_cast<size_t>(g.height),std::numeric_limits<double>::infinity());
  else std::fill(g.depth.begin(),g.depth.end(),std::numeric_limits<double>::infinity());
}

void lx_ligame_set_camera3d(double x,double y,double z,double yaw,double pitch,double fov) {
  auto& g=g_game();
  g.camera_x=x; g.camera_y=y; g.camera_z=z;
  g.camera_yaw=yaw; g.camera_pitch=std::clamp(pitch,-89.0,89.0);
  g.camera_fov=std::clamp(fov,25.0,120.0);
}

void lx_ligame_cube3d(double x,double y,double z,double size,double rx,double ry,double rz,
                      int64_t r,int64_t green,int64_t blue) {
  if(size<=0.0 || size>10000.0) return;
  const double h=size*0.5;
  LxVec3 v[8]={{-h,-h,-h},{h,-h,-h},{h,h,-h},{-h,h,-h},
               {-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}};
  for(auto& p:v) { p=lx_rotate_xyz(p,rx,ry,rz); p.x+=x; p.y+=y; p.z+=z; }
  const int faces[6][4]={{3,2,1,0},{4,5,6,7},{0,4,7,3},{5,1,2,6},{3,7,6,2},{0,1,5,4}};
  for(const auto& f:faces) lx_draw_quad3d(v[f[0]],v[f[1]],v[f[2]],v[f[3]],r,green,blue);
}

void lx_ligame_plane3d(double x,double y,double z,double width,double depth,
                       int64_t r,int64_t green,int64_t blue) {
  if(width<=0.0 || depth<=0.0 || width>100000.0 || depth>100000.0) return;
  const double hx=width*0.5, hz=depth*0.5;
  lx_draw_quad3d({x-hx,y,z-hz},{x-hx,y,z+hz},{x+hx,y,z+hz},{x+hx,y,z-hz},r,green,blue);
}

void lx_ligame_sphere3d(double x,double y,double z,double radius,int64_t segments,
                        int64_t r,int64_t green,int64_t blue) {
  if(radius<=0.0 || radius>10000.0) return;
  const int slices=static_cast<int>(std::clamp<int64_t>(segments,6,32));
  const int rings=std::max(4,slices/2);
  for(int iy=0;iy<rings;++iy) {
    const double p0=-1.5707963267948966+3.141592653589793*iy/rings;
    const double p1=-1.5707963267948966+3.141592653589793*(iy+1)/rings;
    for(int ix=0;ix<slices;++ix) {
      const double t0=6.283185307179586*ix/slices;
      const double t1=6.283185307179586*(ix+1)/slices;
      auto point=[&](double p,double t){ return LxVec3{x+radius*std::cos(p)*std::cos(t),y+radius*std::sin(p),z+radius*std::cos(p)*std::sin(t)}; };
      const LxVec3 a=point(p0,t0), b=point(p0,t1), c=point(p1,t1), d=point(p1,t0);
      lx_draw_quad3d(a,b,c,d,r,green,blue);
    }
  }
}

void lx_ligame_present(void) {
  auto& gm = g_game();
  if (!gm.initialized) return;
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
      size_t px_count = static_cast<size_t>(gm.width) * static_cast<size_t>(gm.height);
      for (size_t i = 0; i < px_count; ++i) {
        gm.bgra[i * 4 + 0] = gm.rgb[i * 3 + 2];
        gm.bgra[i * 4 + 1] = gm.rgb[i * 3 + 1];
        gm.bgra[i * 4 + 2] = gm.rgb[i * 3 + 0];
        gm.bgra[i * 4 + 3] = 255;
      }
      RECT cr{};
      int cw = gm.width;
      int ch = gm.height;
      if (GetClientRect(gm.hwnd, &cr)) {
        cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
        ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
      }
      HDC hdc = GetDC(gm.hwnd);
      if (hdc) {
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
        ReleaseDC(gm.hwnd, hdc);
      }
    }
  }
#endif
  auto now = std::chrono::steady_clock::now();
  if (gm.target_fps > 0 && !gm.headless) {
    auto next_tp = gm.last_frame_tp + std::chrono::microseconds(1000000 / gm.target_fps);
    if (now < next_tp) {
      std::this_thread::sleep_until(next_tp);
      now = std::chrono::steady_clock::now();
    }
  }
  double dt = std::chrono::duration<double>(now - gm.last_frame_tp).count();
  gm.last_delta = dt > 0.0 ? dt : 0.001;
  gm.current_fps = dt > 0.0001 ? 1.0 / dt : 60.0;
  gm.last_frame_tp = now;
  gm.frame_count++;
}

void lx_ligame_close(void) {
  auto& gm = g_game();
  gm.open = false;
#ifdef _WIN32
  if (gm.hwnd) {
    HWND h = gm.hwnd;
    gm.hwnd = nullptr;
    DestroyWindow(h);
  }
#endif
}

uint8_t lx_ligame_save_frame(const LxString* path) {
  auto& gm = g_game();
  if (!gm.initialized || !path) return 0;
  std::string p = to_std_str(path);
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) return 0;
  if (p.size() >= 4 && p.substr(p.size() - 4) == ".bmp") {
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

uint8_t lx_ligame_key_down(const LxString* key) {
  std::string k = to_std_str(key);
  for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  auto& gm = g_game();
  if (gm.mock_keys[k]) return 1;
#ifdef _WIN32
  if (gm.hwnd == nullptr || gm.headless || GetForegroundWindow() == gm.hwnd) {
    int vk = 0;
    if (k.size() == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= '0' && k[0] <= '9'))) vk = k[0];
    else if (k == "SPACE") vk = VK_SPACE;
    else if (k == "LEFT") vk = VK_LEFT;
    else if (k == "RIGHT") vk = VK_RIGHT;
    else if (k == "UP") vk = VK_UP;
    else if (k == "DOWN") vk = VK_DOWN;
    else if (k == "ESC" || k == "ESCAPE") vk = VK_ESCAPE;
    else if (k == "ENTER" || k == "RETURN") vk = VK_RETURN;
    else if (k == "SHIFT") vk = VK_SHIFT;
    else if (k == "CTRL" || k == "CONTROL") vk = VK_CONTROL;
    else if (k == "TAB") vk = VK_TAB;
    if (vk != 0 && (GetAsyncKeyState(vk) & 0x8000)) return 1;
  }
#endif
  return 0;
}

void lx_ligame_mock_key(const LxString* key, uint8_t down) {
  std::string k = to_std_str(key);
  for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  g_game().mock_keys[k] = (down != 0);
}

int64_t lx_ligame_mouse_x(void) { return g_game().mouse_x; }
int64_t lx_ligame_mouse_y(void) { return g_game().mouse_y; }
uint8_t lx_ligame_mouse_down(const LxString* btn) {
  std::string b = to_std_str(btn);
  for (char& ch : b) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (b == "RIGHT") return g_game().mouse_right ? 1 : 0;
  return g_game().mouse_left ? 1 : 0;
}

uint8_t lx_ligame_collide_rect(int64_t x1, int64_t y1, int64_t w1, int64_t h1,
                               int64_t x2, int64_t y2, int64_t w2, int64_t h2) {
  return (x1 < x2 + w2 && x1 + w1 > x2 && y1 < y2 + h2 && y1 + h1 > y2) ? 1 : 0;
}

uint8_t lx_ligame_collide_circle(double x1, double y1, double r1, double x2, double y2, double r2) {
  double dx = x1 - x2, dy = y1 - y2;
  return (dx * dx + dy * dy) <= (r1 + r2) * (r1 + r2) ? 1 : 0;
}

double lx_ligame_fps(void) { return g_game().current_fps; }
double lx_ligame_delta(void) { return g_game().last_delta; }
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

} // extern "C"
