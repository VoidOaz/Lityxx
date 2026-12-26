#include "lityx_lai.hpp"
#include "lityx_ai.hpp"
#include "lityx_knowledge_packs.hpp"
#include "lityx_utf8.hpp"

// Unity-include the full LAI1 neural engine so both Fast-VM unity builds
// and standalone lityx_lai.o builds link automatically with zero extra flags.
#ifndef LITYX_EXTERNAL_AI_TU
#include "lityx_ai.cpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef _CRT_SECURE_NO_WARNINGS
    #define _CRT_SECURE_NO_WARNINGS
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef VOID
    #define VOID void
  #endif
  #ifndef CONST
    #define CONST const
  #endif
  #ifndef _WINSOCKAPI_
    #include <winsock2.h>
    #include <ws2tcpip.h>
  #endif
  #include <windows.h>
  #include <psapi.h>
  #include <shellapi.h>
  #include <wincrypt.h>
  #pragma comment(lib, "ws2_32.lib")
  #pragma comment(lib, "shell32.lib")
  #pragma comment(lib, "advapi32.lib")
  using LaiSocket = SOCKET;
  static constexpr LaiSocket kInvalidSock = INVALID_SOCKET;
  static void lai_close_sock(LaiSocket s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <dlfcn.h>
  #include <fcntl.h>
  #include <netinet/in.h>
  #include <poll.h>
  #include <spawn.h>
  #include <sys/resource.h>
  #include <sys/select.h>
  #include <sys/socket.h>
  #include <sys/types.h>
  #include <sys/wait.h>
  #include <unistd.h>
  #if defined(__linux__)
    #include <sys/epoll.h>
  #endif
  #if defined(__APPLE__)
    #include <mach/mach.h>
  #endif
  extern char** environ;
  using LaiSocket = int;
  static constexpr LaiSocket kInvalidSock = -1;
  static void lai_close_sock(LaiSocket s) { close(s); }
#endif

namespace lityx_lai {
namespace {

// ============================================================================
// Small JSON & String Helpers
// ============================================================================

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '\"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char hex[8];
          std::snprintf(hex, sizeof(hex), "\\u%04x", c);
          out += hex;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

static std::string ascii_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

static std::string trim_copy(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

static std::vector<std::string> split_csv(const std::string& csv) {
  std::vector<std::string> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    std::string t = trim_copy(item);
    if (!t.empty()) out.push_back(t);
  }
  return out;
}

static std::string fmt_bytes(uint64_t b) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(1);
  if (b >= (1ULL << 30)) oss << (static_cast<double>(b) / (1ULL << 30)) << " GB";
  else if (b >= (1ULL << 20)) oss << (static_cast<double>(b) / (1ULL << 20)) << " MB";
  else if (b >= (1ULL << 10)) oss << (static_cast<double>(b) / (1ULL << 10)) << " KB";
  else oss << b << " B";
  return oss.str();
}

static std::string fmt_params(uint64_t p) {
  std::ostringstream oss;
  if (p >= 1000000ULL) oss << std::fixed << std::setprecision(2) << (p / 1e6) << "M";
  else if (p >= 1000ULL) oss << std::fixed << std::setprecision(1) << (p / 1e3) << "K";
  else oss << p;
  return oss.str();
}

static uint64_t file_size_bytes_safe(const std::string& p) {
  std::error_code ec;
  auto sz = std::filesystem::file_size(std::filesystem::path(p), ec);
  return ec ? 0ULL : static_cast<uint64_t>(sz);
}

static int64_t file_mtime_ns_safe(const std::string& p) {
  std::error_code ec;
  auto mt = std::filesystem::last_write_time(std::filesystem::path(p), ec);
  if (ec) return 0;
  return static_cast<int64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(mt.time_since_epoch()).count());
}

static bool is_legacy_pre_transformer_header(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  char sig[8] = {};
  if (!ifs.read(sig, 8)) return false;
  return sig[0] == 'L' && sig[1] == 'A' && sig[2] == 'I' && sig[3] == '1' &&
         sig[4] == '\0' && sig[5] == '\0' && sig[6] == '\0' && sig[7] == '\0';
}

static std::string precision_str(lityx::ai::ModelPrecision p) {
  switch (p) {
    case lityx::ai::ModelPrecision::F16: return "f16";
    case lityx::ai::ModelPrecision::Q8_0: return "q8_0";
    default: return "f32";
  }
}

static lityx::ai::ModelPrecision parse_precision(const std::string& raw) {
  std::string s = ascii_lower(trim_copy(raw));
  if (s == "q8" || s == "q8_0" || s == "int8") return lityx::ai::ModelPrecision::Q8_0;
  if (s == "f16" || s == "fp16" || s == "half") return lityx::ai::ModelPrecision::F16;
  return lityx::ai::ModelPrecision::F32;
}

static std::string backend_summary_from_hw(const lityx::ai::HardwareProfile& hw) {
  std::ostringstream oss;
  if (hw.gpu_count > 0) {
    oss << hw.gpu_backend << " (" << hw.gpu_count << " GPU, "
        << hw.total_gpu_vram_mb << " MB VRAM) + "
        << hw.cpu_threads << "T " << hw.blas_backend;
  } else {
    oss << "CPU " << hw.cpu_brand << " (" << hw.cpu_threads << "T, "
        << hw.blas_backend;
    if (hw.avx2_supported) oss << ", AVX2";
    if (hw.fma_supported) oss << ", FMA";
    if (hw.neon_supported) oss << ", NEON";
    oss << ")";
  }
  return oss.str();
}

// ============================================================================
// Live Process Telemetry (CPU %, RAM MB, VRAM MB)
// ============================================================================

struct LiveMetricsSampler {
  std::mutex mu;
  bool initialized = false;
  std::chrono::steady_clock::time_point last_wall{};
  double last_cpu_sec = 0.0;

  std::atomic<double> cached_vram_mb{0.0};
  std::atomic<bool> stop_vram{false};
  std::mutex cv_mu;
  std::condition_variable cv;
  std::thread vram_thread;
  bool vram_started = false;

  LiveMetricsSampler() = default;
  ~LiveMetricsSampler() { stop(); }
  LiveMetricsSampler(const LiveMetricsSampler&) = delete;
  LiveMetricsSampler& operator=(const LiveMetricsSampler&) = delete;

  void start_vram_poller(bool gpu_present) {
    if (!gpu_present) return;
    std::lock_guard<std::mutex> lk(mu);
    if (vram_started) return;
    vram_started = true;
    stop_vram.store(false, std::memory_order_release);
    vram_thread = std::thread([this]() {
      while (!stop_vram.load(std::memory_order_acquire)) {
        double mb = poll_process_vram_mb();
        cached_vram_mb.store(mb, std::memory_order_relaxed);
        std::unique_lock<std::mutex> clk(cv_mu);
        cv.wait_for(clk, std::chrono::seconds(5), [this]() {
          return stop_vram.load(std::memory_order_acquire);
        });
      }
    });
  }

  void stop() {
    bool join_it = false;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (vram_started) {
        stop_vram.store(true, std::memory_order_release);
        vram_started = false;
        join_it = true;
      }
    }
    if (join_it) {
      cv.notify_all();
      if (vram_thread.joinable()) vram_thread.join();
    }
  }

  static double read_process_cpu_sec() {
#ifdef _WIN32
    FILETIME ft_create{}, ft_exit{}, ft_kernel{}, ft_user{};
    if (!GetProcessTimes(GetCurrentProcess(), &ft_create, &ft_exit, &ft_kernel, &ft_user)) {
      return 0.0;
    }
    ULARGE_INTEGER k{}, u{};
    k.LowPart = ft_kernel.dwLowDateTime;
    k.HighPart = ft_kernel.dwHighDateTime;
    u.LowPart = ft_user.dwLowDateTime;
    u.HighPart = ft_user.dwHighDateTime;
    return static_cast<double>(k.QuadPart + u.QuadPart) * 1e-7;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    double u = static_cast<double>(ru.ru_utime.tv_sec) + static_cast<double>(ru.ru_utime.tv_usec) * 1e-6;
    double s = static_cast<double>(ru.ru_stime.tv_sec) + static_cast<double>(ru.ru_stime.tv_usec) * 1e-6;
    return u + s;
#endif
  }

  static double read_process_ram_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
      return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__linux__)
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.rfind("VmRSS:", 0) == 0) {
        std::istringstream iss(line.substr(6));
        double kb = 0.0;
        if (iss >> kb) return kb / 1024.0;
      }
    }
    return 0.0;
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
      return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
  }

  static double poll_process_vram_mb() {
#ifdef _WIN32
    const unsigned long self_pid = static_cast<unsigned long>(GetCurrentProcessId());
    FILE* pipe = _popen(
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>nul", "r");
#else
    const unsigned long self_pid = static_cast<unsigned long>(getpid());
    FILE* pipe = popen(
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null", "r");
#endif
    double mb = 0.0;
    if (pipe) {
      char buf[256] = {};
      while (std::fgets(buf, sizeof(buf), pipe)) {
        char* end1 = nullptr;
        unsigned long pid = std::strtoul(buf, &end1, 10);
        if (end1 == buf || pid != self_pid) continue;
        while (*end1 == ' ' || *end1 == '\t' || *end1 == ',') ++end1;
        const char* end2 = nullptr;
        double used = lx_locale::parse_double_c(end1, &end2);
        if (end2 && end2 != end1 && std::isfinite(used) && used > 0.0) {
          mb += used;
        }
      }
#ifdef _WIN32
      _pclose(pipe);
#else
      pclose(pipe);
#endif
    }
    return mb;
  }

  std::string sample_json(bool gpu_present) {
    start_vram_poller(gpu_present);
    std::lock_guard<std::mutex> lk(mu);
    auto now = std::chrono::steady_clock::now();
    double cpu_now = read_process_cpu_sec();
    double cpu_pct = 0.0;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    if (!initialized) {
      initialized = true;
      last_wall = now;
      last_cpu_sec = cpu_now;
    } else {
      double wall_dt = std::chrono::duration<double>(now - last_wall).count();
      if (wall_dt >= 0.05) {
        double cpu_dt = std::max(0.0, cpu_now - last_cpu_sec);
        cpu_pct = (cpu_dt / (wall_dt * static_cast<double>(threads))) * 100.0;
        if (cpu_pct < 0.0) cpu_pct = 0.0;
        if (cpu_pct > 100.0) cpu_pct = 100.0;
        last_wall = now;
        last_cpu_sec = cpu_now;
      }
    }
    double ram_mb = read_process_ram_mb();
    double vram_mb = gpu_present ? cached_vram_mb.load(std::memory_order_relaxed) : 0.0;
    std::ostringstream oss;
    oss << std::fixed
        << "{\"cpu_pct\":" << std::setprecision(1) << cpu_pct
        << ",\"ram_mb\":" << std::setprecision(1) << ram_mb
        << ",\"vram_mb\":" << std::setprecision(0) << vram_mb << "}";
    return oss.str();
  }
};

// ============================================================================
// Minimal JSON Parser (for /api/chat HTTP requests)
// ============================================================================

struct JsonVal {
  enum Kind { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } kind = J_NULL;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JsonVal> arr;
  std::vector<std::pair<std::string, JsonVal>> obj;

  const JsonVal* get(const std::string& k) const {
    if (kind != J_OBJ) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == k) return &kv.second;
    }
    return nullptr;
  }
};

struct JsonParser {
  const std::string& s;
  size_t i = 0;
  int depth = 0;
  explicit JsonParser(const std::string& src) : s(src) {}

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xEF));
      out.push_back(static_cast<char>(0xBF));
      out.push_back(static_cast<char>(0xBD));
    }
  }

  bool parse_hex4(uint32_t& val) {
    if (i + 4 > s.size()) return false;
    val = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s[i++];
      val <<= 4;
      if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    return true;
  }

  bool parse_str(std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\') {
        if (i >= s.size()) return false;
        char e = s[i++];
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
            uint32_t cp = 0;
            if (!parse_hex4(cp)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              bool paired = false;
              if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                size_t saved_i = i;
                i += 2;
                uint32_t lo = 0;
                if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                  paired = true;
                } else {
                  i = saved_i;
                }
              }
              if (!paired) cp = 0xFFFD;
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
              cp = 0xFFFD;
            }
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse(JsonVal& out) {
    if (++depth > 64) return false;
    skip_ws();
    if (i >= s.size()) { --depth; return false; }
    char c = s[i];
    bool ok = false;
    if (c == '{') {
      out.kind = JsonVal::J_OBJ;
      out.obj.clear();
      ++i;
      skip_ws();
      if (i < s.size() && s[i] == '}') { ++i; --depth; return true; }
      while (i < s.size()) {
        skip_ws();
        std::string key;
        if (!parse_str(key)) break;
        skip_ws();
        if (i >= s.size() || s[i] != ':') break;
        ++i;
        JsonVal val;
        if (!parse(val)) break;
        out.obj.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; ok = true; break; }
        break;
      }
    } else if (c == '[') {
      out.kind = JsonVal::J_ARR;
      out.arr.clear();
      ++i;
      skip_ws();
      if (i < s.size() && s[i] == ']') { ++i; --depth; return true; }
      while (i < s.size()) {
        JsonVal val;
        if (!parse(val)) break;
        out.arr.push_back(std::move(val));
        skip_ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; ok = true; break; }
        break;
      }
    } else if (c == '"') {
      out.kind = JsonVal::J_STR;
      ok = parse_str(out.str);
    } else if (c == 't' && s.compare(i, 4, "true") == 0) {
      out.kind = JsonVal::J_BOOL; out.b = true; i += 4; ok = true;
    } else if (c == 'f' && s.compare(i, 5, "false") == 0) {
      out.kind = JsonVal::J_BOOL; out.b = false; i += 5; ok = true;
    } else if (c == 'n' && s.compare(i, 4, "null") == 0) {
      out.kind = JsonVal::J_NULL; i += 4; ok = true;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      size_t start = i;
      if (s[i] == '-') ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      }
      if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      }
      out.kind = JsonVal::J_NUM;
      out.num = lx_locale::parse_double_c(s.substr(start, i - start).c_str(), nullptr);
      ok = (i > start);
    }
    --depth;
    return ok;
  }
};

// ============================================================================
// Thread-Safe Cached Engine Loader (model loaded once, kept in memory)
// ============================================================================

struct CachedModel {
  std::mutex mu;
  std::string path;
  uint64_t size = 0;
  int64_t mtime = 0;
  std::shared_ptr<lityx::ai::LityxNeuralEngine> engine;
};

static CachedModel& model_cache() {
  static CachedModel c;
  return c;
}

static void unload_cached_engine() {
  auto& cache = model_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  cache.engine.reset();
  cache.path.clear();
  cache.size = 0;
  cache.mtime = 0;
}

static std::shared_ptr<lityx::ai::LityxNeuralEngine> load_cached_engine(
    const std::string& lai_path, std::string& out_err) {
  out_err.clear();
  if (lai_path.empty()) {
    out_err = "Model file path is empty.";
    return nullptr;
  }
  if (!std::filesystem::exists(lai_path)) {
    out_err = "Model file not found: " + lai_path;
    return nullptr;
  }
  if (is_legacy_pre_transformer_header(lai_path)) {
    out_err = "This file uses the legacy pre-Transformer format. Retrain it as LAI1: "
              "lai.train(\"data.json\", \"" + lai_path + "\");";
    return nullptr;
  }
  uint64_t sz = file_size_bytes_safe(lai_path);
  int64_t mt = file_mtime_ns_safe(lai_path);
  auto& cache = model_cache();
  {
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.engine && cache.path == lai_path && cache.size == sz && cache.mtime == mt) {
      return cache.engine;
    }
  }
  std::shared_ptr<lityx::ai::LityxNeuralEngine> eng;
  try {
    eng = std::make_shared<lityx::ai::LityxNeuralEngine>("loaded", "auto");
    std::string load_err;
    if (!eng->load_lai(lai_path, &load_err)) {
      out_err = load_err.empty() ? "Invalid or corrupted .lai file." : load_err;
      return nullptr;
    }
  } catch (const std::exception& ex) {
    out_err = std::string("Failed to load model: ") + ex.what();
    return nullptr;
  } catch (...) {
    out_err = "Failed to load model due to an unexpected error.";
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.path = lai_path;
    cache.size = sz;
    cache.mtime = mt;
    cache.engine = eng;
  }
  return eng;
}

// ============================================================================
// Pure-Black English HTML + CSS LAI Test Environment
// ============================================================================

static const char* kLaiTestCss = R"CSS(* { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg: #000000;
  --panel: #08080a;
  --surface: #111114;
  --surface-2: #18181d;
  --border: #1f1f26;
  --text: #f4f4f5;
  --muted: #71717a;
  --blue: #2563eb;
  --blue-hover: #1d4ed8;
}
html, body {
  height: 100%;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.shell {
  display: grid;
  grid-template-columns: 260px 1fr;
  height: 100vh;
  overflow: hidden;
  background: var(--bg);
}
.sidebar {
  background: var(--panel);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 20px 16px;
  gap: 16px;
  overflow-y: auto;
}
.brand-text {
  font-size: 15px;
  font-weight: 700;
  color: #ffffff;
  letter-spacing: -0.01em;
  padding: 2px 2px 4px;
}
.new-chat-btn {
  width: 100%;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 9px;
  padding: 9px 12px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
.new-chat-btn:hover {
  background: var(--surface-2);
  border-color: #2e2e38;
}
.side-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 13px 12px;
}
.side-label {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-bottom: 10px;
}
.spec-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 5px 0;
  font-size: 12px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}
.spec-row:last-child { border-bottom: none; }
.spec-k { color: var(--muted); }
.spec-v { color: #f4f4f5; font-weight: 600; text-align: right; }
.side-footer {
  margin-top: auto;
}
.stop-btn {
  width: 100%;
  background: transparent;
  color: #a1a1aa;
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 8px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}
.stop-btn:hover {
  color: #fecaca;
  border-color: rgba(239, 68, 68, 0.4);
  background: rgba(239, 68, 68, 0.08);
}

.main {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: var(--bg);
  position: relative;
}
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 14px 24px;
  border-bottom: 1px solid var(--border);
  background: var(--panel);
}
.model-heading {
  font-size: 14px;
  font-weight: 700;
  color: #ffffff;
}
.model-meta {
  font-size: 11px;
  color: var(--muted);
  margin-top: 2px;
}
.controls {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--muted);
}
.controls select {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
  outline: none;
}
.controls select:focus { border-color: var(--blue); }

.chat-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 24px;
}
.chat-inner {
  max-width: 820px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-height: 100%;
}
.welcome {
  margin: auto 0;
  text-align: center;
  padding: 24px 16px;
}
.welcome h1 {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #f4f4f5;
}
.msg {
  max-width: 80%;
  padding: 12px 15px;
  border-radius: 14px;
  font-size: 14px;
  line-height: 1.6;
  white-space: pre-wrap;
  word-wrap: break-word;
}
.msg.user {
  align-self: flex-end;
  background: var(--blue);
  color: #ffffff;
  border-bottom-right-radius: 4px;
}
.msg.ai {
  align-self: flex-start;
  background: var(--surface);
  color: #f4f4f5;
  border: 1px solid var(--border);
  border-bottom-left-radius: 4px;
}
details.think {
  margin-bottom: 9px;
  background: #09090b;
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 6px 10px;
  font-size: 12px;
  color: var(--muted);
}
details.think summary {
  cursor: pointer;
  color: #93c5fd;
  font-weight: 600;
  user-select: none;
}
.think-body {
  margin-top: 6px;
  line-height: 1.5;
  white-space: pre-wrap;
}
.stats-line {
  margin-top: 7px;
  font-size: 11px;
  color: #52525b;
}
.typing-dots {
  display: inline-flex;
  gap: 5px;
  align-items: center;
  padding: 4px 2px;
}
.typing-dots span {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #a1a1aa;
  animation: pulse 1.1s infinite ease-in-out;
}
.typing-dots span:nth-child(2) { animation-delay: 0.16s; }
.typing-dots span:nth-child(3) { animation-delay: 0.32s; }
@keyframes pulse {
  0%, 80%, 100% { transform: scale(0.7); opacity: 0.35; }
  40% { transform: scale(1); opacity: 1; }
}

.composer-wrap {
  padding: 14px 24px 24px;
  border-top: 1px solid var(--border);
  background: var(--panel);
  position: relative;
}
.composer {
  max-width: 820px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  gap: 10px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 6px 6px 6px 14px;
  transition: border-color 0.15s ease;
}
.composer:focus-within {
  border-color: var(--blue);
}
.composer input {
  flex: 1;
  background: transparent;
  color: var(--text);
  border: none;
  font-size: 14px;
  padding: 8px 0;
  outline: none;
}
.composer input::placeholder { color: #52525b; }
.send-btn {
  background: var(--blue);
  color: #ffffff;
  border: none;
  border-radius: 8px;
  padding: 9px 20px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease;
  flex-shrink: 0;
}
.send-btn:hover { background: var(--blue-hover); }
.send-btn:disabled { opacity: 0.55; cursor: not-allowed; }

.live-metrics {
  position: fixed;
  right: 14px;
  bottom: 6px;
  font-size: 10px;
  color: #52525b;
  letter-spacing: 0.02em;
  font-variant-numeric: tabular-nums;
  pointer-events: none;
  user-select: none;
}

@media (max-width: 800px) {
  .shell { grid-template-columns: 1fr; }
  .sidebar { display: none; }
  .msg { max-width: 92%; }
}
)CSS";

static const char* kLaiTestHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="lai-token" content="__LAI_TOKEN__">
<title>LAI Test Environment</title>
<link rel="stylesheet" href="/style.css">
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand-text">LAI Test Environment</div>

    <button type="button" class="new-chat-btn" id="clearBtn">+ New Chat</button>

    <div class="side-card">
      <div class="side-label">Model Summary</div>
      <div class="spec-row"><span class="spec-k">File</span><span class="spec-v" id="spFile">-</span></div>
      <div class="spec-row"><span class="spec-k">Format</span><span class="spec-v" id="spFmt">-</span></div>
      <div class="spec-row"><span class="spec-k">Parameters</span><span class="spec-v" id="spParams">-</span></div>
      <div class="spec-row"><span class="spec-k">Architecture</span><span class="spec-v" id="spArch">-</span></div>
      <div class="spec-row"><span class="spec-k">Loss</span><span class="spec-v" id="spLoss">-</span></div>
      <div class="spec-row"><span class="spec-k">Size</span><span class="spec-v" id="spSize">-</span></div>
    </div>

    <div class="side-footer">
      <button type="button" class="stop-btn" id="stopBtn">Close</button>
    </div>
  </aside>

  <section class="main">
    <header class="topbar">
      <div>
        <div class="model-heading" id="modelName">LAI1</div>
        <div class="model-meta" id="modelMeta"></div>
      </div>
      <div class="controls">
        <label style="display:inline-flex;align-items:center;gap:6px;margin-right:10px;cursor:pointer;" title="Send recent conversation turns to model">
          <input type="checkbox" id="useHistory"> Context
        </label>
        <label for="tempSel" style="margin-right:6px;">Temp:</label>
        <select id="tempSel" style="margin-right:10px;" title="Sampling temperature (0.0 Greedy is deterministic)">
          <option value="">Model</option>
          <option value="0">0.0 Greedy</option>
          <option value="0.08">0.08</option>
          <option value="0.2">0.20</option>
          <option value="0.5">0.50</option>
        </select>
        <label for="depth">Thinking:</label>
        <select id="depth">
          <option value="2">Fast</option>
          <option value="4" selected>Normal</option>
          <option value="8">Deep</option>
          <option value="12">Extended</option>
        </select>
      </div>
    </header>

    <main class="chat-scroll" id="chatScroll">
      <div class="chat-inner" id="chat">
        <div class="welcome" id="welcome">
          <h1>Start a conversation</h1>
        </div>
      </div>
    </main>

    <div class="composer-wrap">
      <form class="composer" id="form">
        <input type="text" id="input" placeholder="Type a message..." autocomplete="off">
        <button type="submit" class="send-btn" id="sendBtn">Send</button>
      </form>
    </div>
  </section>
</div>
<div class="live-metrics" id="liveMetrics"></div>
<script>
const LAI_TOKEN = (document.querySelector('meta[name="lai-token"]') || {}).content || '';
const AUTH_HEADERS = LAI_TOKEN ? { 'X-LAI-Token': LAI_TOKEN } : {};
const chat = document.getElementById('chat');
const chatScroll = document.getElementById('chatScroll');
const form = document.getElementById('form');
const input = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const depthSel = document.getElementById('depth');
const tempSel = document.getElementById('tempSel');
const useHistoryEl = document.getElementById('useHistory');
const clearBtn = document.getElementById('clearBtn');
const stopBtn = document.getElementById('stopBtn');
const liveMetrics = document.getElementById('liveMetrics');
let history = [];
let shuttingDown = false;

fetch('/api/info', { headers: AUTH_HEADERS }).then(r => r.json()).then(info => {
  if (!info || info.ok === false) return;
  const prec = (info.precision || 'f32').toUpperCase();
  const fmt = info.format || 'LAI1';
  const lossLbl = info.has_heldout_val ? 'gen_loss' : 'fit_loss';
  document.getElementById('modelName').textContent = `${info.name || info.file || 'Model'} (${fmt} · ${prec})`;
  document.getElementById('modelMeta').textContent = info.backend || '';
  document.getElementById('spFile').textContent = info.file || '-';
  document.getElementById('spFmt').textContent = `${fmt} / ${prec}`;
  document.getElementById('spParams').textContent = info.params_fmt || String(info.param_count || '-');
  document.getElementById('spArch').textContent = `${info.n_layers || '?'}L · ${info.d_model || '?'}D · ${info.n_heads || '?'}H`;
  document.getElementById('spLoss').textContent = `${lossLbl} ${Number(info.val_loss || 0).toFixed(3)}`;
  document.getElementById('spSize').textContent = info.size_fmt || '-';
}).catch(() => {});

function pollStats() {
  if (shuttingDown) return;
  fetch('/api/stats', { cache: 'no-store', headers: AUTH_HEADERS })
    .then(r => (r.ok ? r.json() : null))
    .then(s => {
      if (!s) return;
      liveMetrics.textContent = `CPU ${Number(s.cpu_pct || 0).toFixed(1)}% · RAM ${Number(s.ram_mb || 0).toFixed(1)} MB · VRAM ${Number(s.vram_mb || 0).toFixed(0)} MB`;
    })
    .catch(() => {});
}
pollStats();
const statsTimer = setInterval(pollStats, 1500);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) pollStats();
});

window.addEventListener('pagehide', () => {
  if (shuttingDown) return;
  try {
    if (navigator.sendBeacon) {
      const payload = new Blob([JSON.stringify({ token: LAI_TOKEN })], { type: 'application/json' });
      navigator.sendBeacon('/api/bye', payload);
    }
  } catch (_) {}
});

function removeWelcome() {
  const w = document.getElementById('welcome');
  if (w) w.remove();
}

function scrollBottom() {
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function addUser(text) {
  removeWelcome();
  const el = document.createElement('div');
  el.className = 'msg user';
  el.textContent = text;
  chat.appendChild(el);
  scrollBottom();
}

function addThinkingPlaceholder() {
  removeWelcome();
  const el = document.createElement('div');
  el.className = 'msg ai';
  el.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
  chat.appendChild(el);
  scrollBottom();
  return el;
}

function renderAI(el, data) {
  el.innerHTML = '';
  if (data.thinking) {
    const det = document.createElement('details');
    det.className = 'think';
    const sum = document.createElement('summary');
    sum.textContent = `Decoding Notes (template-based, ${data.steps_count || 0} steps)`;
    const body = document.createElement('div');
    body.className = 'think-body';
    body.textContent = data.thinking;
    det.appendChild(sum);
    det.appendChild(body);
    el.appendChild(det);
  }
  const ans = document.createElement('div');
  ans.textContent = data.answer || data.error || '...';
  el.appendChild(ans);
  const st = document.createElement('div');
  st.className = 'stats-line';
  st.textContent = `${data.tokens || 0} tokens · ${data.latency_ms || 0} ms`;
  el.appendChild(st);
  scrollBottom();
}

async function sendPrompt(text) {
  if (!text || sendBtn.disabled) return;
  addUser(text);
  history.push({ role: 'user', content: text });
  if (history.length > 16) history = history.slice(history.length - 16);
  sendBtn.disabled = true;
  const holder = addThinkingPlaceholder();
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...AUTH_HEADERS },
      body: JSON.stringify((() => {
        const p = {
          message: text,
          history,
          use_history: Boolean(useHistoryEl && useHistoryEl.checked),
          think_steps: Number(depthSel.value) || 4
        };
        if (tempSel && tempSel.value !== '') p.temperature = Number(tempSel.value);
        return p;
      })())
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      history.pop();
      renderAI(holder, { answer: data.error || 'Request failed.', thinking: '', steps_count: 0, tokens: 0, latency_ms: data.latency_ms || 0 });
    } else {
      renderAI(holder, data);
      if (data.answer) history.push({ role: 'assistant', content: data.answer });
    }
  } catch (err) {
    history.pop();
    renderAI(holder, { answer: 'Connection error: unable to reach local server.', thinking: String(err), steps_count: 0 });
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

clearBtn.addEventListener('click', () => {
  history = [];
  chat.innerHTML = '<div class="welcome" id="welcome"><h1>Start a conversation</h1></div>';
  input.focus();
});

stopBtn.addEventListener('click', async () => {
  shuttingDown = true;
  clearInterval(statsTimer);
  stopBtn.disabled = true;
  try { await fetch('/api/shutdown', { method: 'POST', headers: AUTH_HEADERS }); } catch (_) {}
  window.close();
});

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  sendPrompt(text);
});

input.focus();
</script>
</body>
</html>)HTML";

static bool is_safe_local_url(const std::string& url) {
  const bool ok_prefix = (url.rfind("http://127.0.0.1:", 0) == 0) ||
                         (url.rfind("http://localhost:", 0) == 0);
  if (!ok_prefix || url.size() > 128) return false;
  for (unsigned char c : url) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == ':' || c == '/' ||
                    c == '.' || c == '-' || c == '_';
    if (!ok) return false;
  }
  return true;
}

static void open_url_in_browser(const std::string& url) {
  if (!is_safe_local_url(url)) return;
#ifdef _WIN32
  auto try_launch_app_window = [&](const std::string& exe) -> bool {
    DWORD attrs = GetFileAttributesA(exe.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) return false;
    std::string cmd = "\"" + exe + "\" --app=\"" + url + "\" --window-size=1120,760";
    std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back('\0');
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                       DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
      CloseHandle(pi.hThread);
      CloseHandle(pi.hProcess);
      return true;
    }
    return false;
  };

  std::vector<std::string> candidates;
  const char* pf = std::getenv("PROGRAMFILES");
  const char* pf86 = std::getenv("PROGRAMFILES(X86)");
  const char* lad = std::getenv("LOCALAPPDATA");
  if (pf) {
    candidates.push_back(std::string(pf) + "\\Microsoft\\Edge\\Application\\msedge.exe");
    candidates.push_back(std::string(pf) + "\\Google\\Chrome\\Application\\chrome.exe");
  }
  if (pf86) {
    candidates.push_back(std::string(pf86) + "\\Microsoft\\Edge\\Application\\msedge.exe");
    candidates.push_back(std::string(pf86) + "\\Google\\Chrome\\Application\\chrome.exe");
  }
  if (lad) {
    candidates.push_back(std::string(lad) + "\\Microsoft\\Edge\\Application\\msedge.exe");
    candidates.push_back(std::string(lad) + "\\Google\\Chrome\\Application\\chrome.exe");
  }
  for (const auto& c : candidates) {
    if (try_launch_app_window(c)) return;
  }
  ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
  #if defined(__APPLE__)
  const char* opener = "open";
  #else
  const char* opener = "xdg-open";
  #endif
  posix_spawn_file_actions_t fa;
  if (posix_spawn_file_actions_init(&fa) == 0) {
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    std::string url_copy = url;
    char* argv[] = {const_cast<char*>(opener), url_copy.data(), nullptr};
    pid_t pid = -1;
    int rc = posix_spawnp(&pid, opener, &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc == 0 && pid > 0) {
      std::thread([pid]() {
        int status = 0;
        (void)waitpid(pid, &status, 0);
      }).detach();
    }
  }
#endif
}

static std::string generate_session_token() {
  unsigned char bytes[16] = {};
  bool got = false;
#ifdef _WIN32
  HCRYPTPROV prov = 0;
  if (CryptAcquireContextA(&prov, nullptr, nullptr, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) {
    got = (CryptGenRandom(prov, static_cast<DWORD>(sizeof(bytes)), bytes) != FALSE);
    CryptReleaseContext(prov, 0);
  }
#else
  int fd = open("/dev/urandom", O_RDONLY);
  if (fd >= 0) {
    size_t pos = 0;
    while (pos < sizeof(bytes)) {
      ssize_t n = read(fd, bytes + pos, sizeof(bytes) - pos);
      if (n <= 0) break;
      pos += static_cast<size_t>(n);
    }
    close(fd);
    got = (pos == sizeof(bytes));
  }
#endif
  if (!got) {
    std::random_device rd;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
      bytes[i] = static_cast<unsigned char>(rd() & 0xFFu);
    }
  }
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32);
  for (unsigned char b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0F]);
    out.push_back(kHex[b & 0x0F]);
  }
  return out;
}

static bool constant_time_eq(const std::string& a, const std::string& b) {
  if (a.size() != b.size() || a.empty()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}

static void configure_client_socket(LaiSocket s, int timeout_ms) {
#ifdef _WIN32
  DWORD tv = static_cast<DWORD>(std::max(100, timeout_ms));
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
  struct timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  #if defined(SO_NOSIGPIPE)
  int yes = 1;
  setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
  #endif
#endif
}

static bool send_all(LaiSocket s, const char* data, size_t len) {
  size_t sent_total = 0;
#ifdef MSG_NOSIGNAL
  const int flags = MSG_NOSIGNAL;
#else
  const int flags = 0;
#endif
  while (sent_total < len) {
    size_t chunk = std::min<size_t>(len - sent_total, 65536);
#ifdef _WIN32
    int sent = send(s, data + sent_total, static_cast<int>(chunk), flags);
#else
    ssize_t sent = send(s, data + sent_total, chunk, flags);
#endif
    if (sent <= 0) return false;
    sent_total += static_cast<size_t>(sent);
  }
  return true;
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query_key;
  std::string cookie_sid;
  std::string body;
  std::string host;
  std::string origin;
  std::string token;
  std::string content_type;
};

static bool is_json_content_type(const std::string& ct) {
  std::string t = ascii_lower(trim_copy(ct));
  if (t.empty()) return false;
  size_t semi = t.find(';');
  if (semi != std::string::npos) t = trim_copy(t.substr(0, semi));
  return t == "application/json";
}

static bool parse_strict_content_length(const std::string& val, size_t max_bytes, size_t& out_len) {
  std::string t = trim_copy(val);
  if (t.empty()) return false;
  size_t acc = 0;
  for (unsigned char c : t) {
    if (c < '0' || c > '9') return false;
    size_t d = static_cast<size_t>(c - '0');
    if (acc > (max_bytes - d) / 10) return false;
    acc = acc * 10 + d;
  }
  out_len = acc;
  return true;
}

static bool recv_http_request(LaiSocket client, HttpRequest& out, int* out_http_err = nullptr) {
  static constexpr size_t kMaxHeaderBytes = 16 * 1024;
  static constexpr size_t kMaxBodyBytes = 256 * 1024;
  out = HttpRequest{};
  if (out_http_err) *out_http_err = 0;

  configure_client_socket(client, 5000);

  std::string raw;
  char buf[4096];
  size_t header_end = std::string::npos;
  size_t content_len = 0;
  bool has_content_len = false;

  while (true) {
    int n = static_cast<int>(recv(client, buf, sizeof(buf), 0));
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (header_end == std::string::npos) {
      header_end = raw.find("\r\n\r\n");
      if (header_end == std::string::npos) {
        if (raw.size() > kMaxHeaderBytes) {
          if (out_http_err) *out_http_err = 431;
          return false;
        }
        continue;
      }
      if (header_end > kMaxHeaderBytes) {
        if (out_http_err) *out_http_err = 431;
        return false;
      }
      std::string hdrs = raw.substr(0, header_end);
      size_t line_end = hdrs.find("\r\n");
      if (line_end == std::string::npos) {
        if (out_http_err) *out_http_err = 400;
        return false;
      }
      std::istringstream rl(hdrs.substr(0, line_end));
      rl >> out.method >> out.path;
      if (out.method.empty() || out.path.empty()) {
        if (out_http_err) *out_http_err = 400;
        return false;
      }
      size_t q = out.path.find('?');
      if (q != std::string::npos) {
        std::string qs = out.path.substr(q + 1);
        out.path = out.path.substr(0, q);
        size_t qp = 0;
        while (qp < qs.size()) {
          size_t amp = qs.find('&', qp);
          if (amp == std::string::npos) amp = qs.size();
          std::string kv = qs.substr(qp, amp - qp);
          qp = (amp < qs.size()) ? (amp + 1) : qs.size();
          size_t eq = kv.find('=');
          if (eq != std::string::npos && kv.substr(0, eq) == "key") {
            out.query_key = kv.substr(eq + 1);
          }
        }
      }

      size_t pos = line_end + 2;
      while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        if (next == std::string::npos) next = hdrs.size();
        std::string line = hdrs.substr(pos, next - pos);
        pos = (next < hdrs.size()) ? (next + 2) : hdrs.size();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string hname = ascii_lower(trim_copy(line.substr(0, colon)));
        std::string hval = trim_copy(line.substr(colon + 1));
        if (hname == "host") {
          out.host = hval;
        } else if (hname == "origin") {
          out.origin = hval;
        } else if (hname == "content-type") {
          out.content_type = hval;
        } else if (hname == "x-lai-token") {
          out.token = hval;
        } else if (hname == "cookie") {
          size_t cp = 0;
          while (cp < hval.size()) {
            size_t semi = hval.find(';', cp);
            if (semi == std::string::npos) semi = hval.size();
            std::string ck = trim_copy(hval.substr(cp, semi - cp));
            cp = (semi < hval.size()) ? (semi + 1) : hval.size();
            if (ck.rfind("lai_sid=", 0) == 0) {
              out.cookie_sid = ck.substr(8);
            }
          }
        } else if (hname == "transfer-encoding") {
          if (ascii_lower(hval) != "identity") {
            if (out_http_err) *out_http_err = 501;
            return false;
          }
        } else if (hname == "content-length") {
          size_t parsed = 0;
          if (!parse_strict_content_length(hval, kMaxBodyBytes, parsed)) {
            if (out_http_err) *out_http_err = 413;
            return false;
          }
          if (has_content_len && parsed != content_len) {
            if (out_http_err) *out_http_err = 400;
            return false;
          }
          content_len = parsed;
          has_content_len = true;
        }
      }
    }
    if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
      break;
    }
    if (raw.size() > header_end + 4 + kMaxBodyBytes) {
      if (out_http_err) *out_http_err = 413;
      return false;
    }
  }
  if (header_end == std::string::npos) {
    if (!raw.empty() && out_http_err) *out_http_err = 400;
    return false;
  }
  // Reject truncated request body (EOF/timeout before full Content-Length received).
  if (raw.size() < header_end + 4 + content_len) {
    if (out_http_err) *out_http_err = 400;
    return false;
  }
  if (content_len > 0) {
    out.body = raw.substr(header_end + 4, content_len);
  }
  return true;
}

static void send_http_response(LaiSocket client, int code, const char* status,
                               const char* ctype, const std::string& body,
                               const std::string& extra_headers = "") {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << status << "\r\n"
      << "Content-Type: " << ctype << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n"
      << "Cache-Control: no-store\r\n"
      << "X-Content-Type-Options: nosniff\r\n"
      << "Referrer-Policy: no-referrer\r\n"
      << "X-Frame-Options: DENY\r\n"
      << extra_headers
      << "\r\n";
  std::string hdr = oss.str();
  if (!send_all(client, hdr.data(), hdr.size())) return;
  if (!body.empty()) {
    (void)send_all(client, body.data(), body.size());
  }
}

static bool append_pack_csv(lityx::ai::LityxNeuralEngine& engine,
                            const std::string& csv_or_name, bool deep,
                            std::string& out_unknown) {
  out_unknown.clear();
  for (const auto& name : split_csv(csv_or_name)) {
    if (!engine.enable_knowledge_pack(name, deep)) {
      out_unknown = name;
      return false;
    }
  }
  return true;
}

} // namespace

// ============================================================================
// Public API Implementations (LAI1 Bridge)
// ============================================================================

std::vector<DeviceInfo> detect_devices() {
  auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(".");
  std::vector<DeviceInfo> devs;
  for (const auto& g : hw.gpus) {
    DeviceInfo di;
    di.api = g.backend;
    di.name = g.name;
    di.memory_bytes = g.vram_total_mb * 1024ULL * 1024ULL;
    di.compute_units = static_cast<int>(g.compute_units > 0 ? g.compute_units : 1);
    di.is_gpu = true;
    devs.push_back(std::move(di));
  }
  DeviceInfo cpu;
  cpu.api = "CPU";
  cpu.name = hw.cpu_brand;
  cpu.memory_bytes = hw.ram_total_mb * 1024ULL * 1024ULL;
  cpu.compute_units = static_cast<int>(hw.cpu_threads > 0 ? hw.cpu_threads : 1);
  cpu.is_gpu = false;
  devs.push_back(std::move(cpu));
  return devs;
}

std::string devices_report_json() {
  auto devs = detect_devices();
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < devs.size(); ++i) {
    if (i) oss << ",";
    oss << "{\"api\":\"" << json_escape(devs[i].api)
        << "\",\"name\":\"" << json_escape(devs[i].name)
        << "\",\"memory_bytes\":" << devs[i].memory_bytes
        << ",\"compute_units\":" << devs[i].compute_units
        << ",\"is_gpu\":" << (devs[i].is_gpu ? "true" : "false") << "}";
  }
  oss << "]";
  return oss.str();
}

std::string hardware_report_json() {
  auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(".");
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2)
      << "{"
      << "\"cpu_brand\":\"" << json_escape(hw.cpu_brand) << "\","
      << "\"cpu_physical_cores\":" << hw.cpu_physical_cores << ","
      << "\"cpu_threads\":" << hw.cpu_threads << ","
      << "\"cpu_ghz\":" << hw.cpu_ghz << ","
      << "\"blas_backend\":\"" << json_escape(hw.blas_backend) << "\","
      << "\"avx2\":" << (hw.avx2_supported ? "true" : "false") << ","
      << "\"fma\":" << (hw.fma_supported ? "true" : "false") << ","
      << "\"neon\":" << (hw.neon_supported ? "true" : "false") << ","
      << "\"ram_total_mb\":" << hw.ram_total_mb << ","
      << "\"ram_free_mb\":" << hw.ram_free_mb << ","
      << "\"storage_type\":\"" << json_escape(hw.storage_type) << "\","
      << "\"storage_free_gb\":" << hw.storage_free_gb << ","
      << "\"cuda_driver\":" << (hw.cuda_lib_detected ? "true" : "false") << ","
      << "\"hip_driver\":" << (hw.hip_lib_detected ? "true" : "false") << ","
      << "\"opencl_driver\":" << (hw.opencl_lib_detected ? "true" : "false") << ","
      << "\"gpu_count\":" << hw.gpu_count << ","
      << "\"gpu_backend\":\"" << json_escape(hw.gpu_backend) << "\","
      << "\"total_gpu_vram_mb\":" << hw.total_gpu_vram_mb << ","
      << "\"gpus\":[";
  for (size_t i = 0; i < hw.gpus.size(); ++i) {
    if (i) oss << ",";
    const auto& g = hw.gpus[i];
    oss << "{\"index\":" << g.global_index
        << ",\"backend\":\"" << json_escape(g.backend) << "\""
        << ",\"name\":\"" << json_escape(g.name) << "\""
        << ",\"vendor\":\"" << json_escape(g.vendor) << "\""
        << ",\"compute_units\":" << g.compute_units
        << ",\"vram_free_mb\":" << g.vram_free_mb
        << ",\"vram_total_mb\":" << g.vram_total_mb
        << ",\"score\":" << g.perf_score << "}";
  }
  oss << "]}";
  return oss.str();
}

std::string list_packs_json() {
  auto packs = lityx::ai::list_knowledge_packs();
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < packs.size(); ++i) {
    if (i) oss << ",";
    const auto& p = packs[i];
    oss << "{\"name\":\"" << json_escape(p.name ? p.name : "") << "\""
        << ",\"title\":\"" << json_escape(p.title ? p.title : "") << "\""
        << ",\"description\":\"" << json_escape(p.description ? p.description : "") << "\""
        << ",\"std_count\":" << p.std_count
        << ",\"deep_count\":" << (p.std_count + p.deep_count) << "}";
  }
  oss << "]";
  return oss.str();
}

bool load_dataset_any_json(const std::string& path,
                           std::vector<TrainSample>& out_samples,
                           std::string& out_error) {
  out_samples.clear();
  std::string err;
  auto examples = lityx::ai::LityxNeuralEngine::load_dataset(path, err);
  if (!err.empty()) {
    out_error = err;
    return false;
  }
  if (examples.empty()) {
    out_error = "No valid training examples found in dataset.";
    return false;
  }
  out_samples.reserve(examples.size());
  for (const auto& ex : examples) {
    if (!ex.prompt.empty() || !ex.response.empty()) {
      out_samples.push_back(TrainSample{ex.prompt, ex.response});
    } else if (ex.turns.size() >= 2) {
      int last_a = -1;
      for (int k = static_cast<int>(ex.turns.size()) - 1; k >= 0; --k) {
        std::string r = ascii_lower(trim_copy(ex.turns[static_cast<size_t>(k)].role));
        if (r == "assistant" || r == "bot" || r == "model" || r == "ai") {
          last_a = k;
          break;
        }
      }
      int prev_u = -1;
      if (last_a > 0) {
        for (int k = last_a - 1; k >= 0; --k) {
          std::string r = ascii_lower(trim_copy(ex.turns[static_cast<size_t>(k)].role));
          if (r == "user" || r == "human" || r == "prompt") {
            prev_u = k;
            break;
          }
        }
      }
      if (last_a >= 0 && prev_u >= 0) {
        out_samples.push_back(TrainSample{
            ex.turns[static_cast<size_t>(prev_u)].content,
            ex.turns[static_cast<size_t>(last_a)].content});
      }
    }
  }
  return !out_samples.empty();
}

TrainResult train_with_options(const std::string& data_path,
                               const std::string& out_lai_path,
                               const TrainOptions& opts) {
  TrainResult res;
  res.model_path = out_lai_path.empty() ? "model.lai" : out_lai_path;
  res.preset = opts.preset.empty() ? "auto" : opts.preset;
  auto mprec = parse_precision(opts.precision);
  res.precision = precision_str(mprec);
  res.format = "LAI1";

  if (data_path.empty() && opts.std_packs.empty() && opts.deep_packs.empty()) {
    res.error = "Provide a dataset file (.json/.jsonl) or at least one knowledge pack.";
    return res;
  }

  auto t0 = std::chrono::steady_clock::now();
  try {
    auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(res.model_path);
    res.backend_summary = backend_summary_from_hw(hw);

    std::string mname = opts.model_name;
    if (mname.empty()) {
      std::filesystem::path op(res.model_path);
      mname = op.stem().string();
      if (mname.empty()) mname = "lityx-model";
    }

    lityx::ai::LityxNeuralEngine engine(mname, res.preset);
    if (opts.epochs > 0) engine.set_epochs(opts.epochs);
    engine.set_precision(mprec);
    if (!opts.system_prompt.empty()) engine.set_system_prompt(opts.system_prompt);

    std::string bad_pack;
    for (const auto& p : opts.std_packs) {
      if (!append_pack_csv(engine, p, false, bad_pack)) {
        res.ok = false;
        res.error = "Unknown knowledge pack: " + bad_pack;
        return res;
      }
    }
    for (const auto& p : opts.deep_packs) {
      if (!append_pack_csv(engine, p, true, bad_pack)) {
        res.ok = false;
        res.error = "Unknown knowledge pack: " + bad_pack;
        return res;
      }
    }

    bool ok = engine.train_on_dataset(data_path, res.model_path);
    auto t1 = std::chrono::steady_clock::now();
    res.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    if (!ok) {
      res.error = "LAI1 training failed. Check dataset file and available memory.";
      return res;
    }

    const auto& cfg = engine.config();
    const auto& met = engine.metrics();
    res.ok = true;
    res.format = "LAI1";
    res.precision = precision_str(engine.precision());
    res.preset = engine.preset();
    res.file_size_bytes = file_size_bytes_safe(res.model_path);
    res.param_count = met.total_params;
    res.dataset_samples = static_cast<int>(met.dataset_rows);
    res.train_samples = static_cast<int>(met.train_samples > 0 ? met.train_samples : met.dataset_rows);
    res.val_samples = static_cast<int>(met.val_samples);
    res.vocab_size = static_cast<int>(cfg.vocab_size);
    res.epochs_run = static_cast<int>(met.epochs_trained);
    res.best_epoch = static_cast<int>(met.best_epoch > 0 ? met.best_epoch : met.epochs_trained);
    res.has_heldout_val = met.has_heldout_val;
    res.early_stopped = met.early_stopped;
    res.train_loss = static_cast<float>(met.fit_loss > 0.0 ? met.fit_loss : met.final_loss);
    res.val_loss = static_cast<float>(met.has_heldout_val && met.gen_loss > 0.0 ? met.gen_loss : met.final_loss);
    double ppl = std::exp(std::min(20.0, static_cast<double>(res.val_loss)));
    res.val_perplexity = static_cast<float>(ppl);

    res.config.vocab_size = static_cast<int>(cfg.vocab_size);
    res.config.d_model = static_cast<int>(cfg.d_model);
    res.config.hidden_dim = static_cast<int>(cfg.d_ff);
    res.config.n_layers = static_cast<int>(cfg.n_layers);
    res.config.n_heads = static_cast<int>(cfg.n_heads);
    res.config.ctx_window = static_cast<int>(cfg.max_seq_len);
    res.config.epochs = static_cast<int>(met.epochs_trained);
    res.config.num_threads = static_cast<int>(hw.cpu_threads);

    {
      auto& cache = model_cache();
      std::lock_guard<std::mutex> lk(cache.mu);
      if (cache.path == res.model_path) cache.engine.reset();
    }

    if (opts.verbose) {
      std::cout << "[LAI1] Saved: " << res.model_path
                << " (" << fmt_bytes(res.file_size_bytes)
                << ", " << fmt_params(res.param_count) << " param"
                << ", LAI1/" << res.precision
                << ", " << (res.has_heldout_val ? "gen_loss=" : "fit_loss=")
                << std::fixed << std::setprecision(4) << res.val_loss
                << ", ppl=" << std::setprecision(2) << res.val_perplexity
                << ", " << res.duration_ms << " ms)\n";
    }
  } catch (const std::exception& ex) {
    res.error = ex.what();
  }
  return res;
}

TrainResult train_and_save(const std::string& data_path,
                           const std::string& out_lai_path,
                           bool verbose) {
  TrainOptions opts;
  opts.verbose = verbose;
  opts.preset = "auto";
  opts.precision = "f32";
  std::filesystem::path op(out_lai_path.empty() ? "model.lai" : out_lai_path);
  opts.model_name = op.stem().string().empty() ? "lityx-model" : op.stem().string();
  return train_with_options(data_path, out_lai_path.empty() ? "model.lai" : out_lai_path, opts);
}

TrainResult fine_tune_with_options(const std::string& base_lai_path,
                                   const std::string& data_path,
                                   const std::string& out_lai_path,
                                   const FineTuneOptions& opts) {
  TrainResult res;
  res.is_fine_tune = true;
  res.base_model_path = base_lai_path;
  res.model_path = out_lai_path.empty() ? "model_ft.lai" : out_lai_path;
  res.format = "LAI1";

  if (base_lai_path.empty()) {
    res.error = "Provide a base .lai model path for fine-tuning.";
    return res;
  }
  if (data_path.empty()) {
    res.error = "Provide a dataset file (.json/.jsonl) for fine-tuning.";
    return res;
  }
  std::error_code ec;
  if (!std::filesystem::exists(base_lai_path, ec) || ec) {
    res.error = "Base model file not found: " + base_lai_path;
    return res;
  }

  auto t0 = std::chrono::steady_clock::now();
  try {
    auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(res.model_path);
    res.backend_summary = backend_summary_from_hw(hw);

    std::filesystem::path bp(base_lai_path);
    std::string mname = bp.stem().string().empty() ? "lityx-model" : bp.stem().string();
    lityx::ai::LityxNeuralEngine engine(mname, "auto");

    lityx::ai::FineTuneOptions eopts;
    eopts.epochs = opts.epochs;
    eopts.learning_rate = opts.learning_rate;
    eopts.freeze_layers = static_cast<uint32_t>(std::max(0, opts.freeze_layers));
    eopts.freeze_emb = opts.freeze_emb;
    eopts.replay_data_path = opts.replay_data_path;
    eopts.replay_ratio = std::max(0.0f, std::min(1.0f, opts.replay_ratio));
    eopts.system_prompt = opts.system_prompt;
    eopts.anchor_wd = std::max(0.0f, opts.anchor_wd);
    eopts.wise_ft_alpha = opts.wise_ft_alpha;
    if (!opts.precision.empty()) {
      eopts.has_precision_override = true;
      eopts.precision_override = parse_precision(opts.precision);
    }

    bool ok = engine.fine_tune_on_dataset(base_lai_path, data_path, res.model_path, eopts);
    auto t1 = std::chrono::steady_clock::now();
    res.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    if (!ok) {
      res.error = "LAI1 fine-tuning failed. Check base model, dataset file, and available memory.";
      return res;
    }

    const auto& cfg = engine.config();
    const auto& met = engine.metrics();
    res.ok = true;
    res.format = "LAI1";
    res.precision = precision_str(engine.precision());
    res.preset = engine.preset();
    res.file_size_bytes = file_size_bytes_safe(res.model_path);
    res.param_count = met.total_params;
    res.dataset_samples = static_cast<int>(met.dataset_rows);
    res.train_samples = static_cast<int>(met.train_samples > 0 ? met.train_samples : met.dataset_rows);
    res.val_samples = static_cast<int>(met.val_samples);
    res.vocab_size = static_cast<int>(cfg.vocab_size);
    res.epochs_run = static_cast<int>(met.epochs_trained);
    res.best_epoch = static_cast<int>(met.best_epoch);
    res.has_heldout_val = met.has_heldout_val;
    res.early_stopped = met.early_stopped;
    res.train_loss = static_cast<float>(met.fit_loss > 0.0 ? met.fit_loss : met.final_loss);
    res.val_loss = static_cast<float>(met.gen_loss > 0.0 ? met.gen_loss : met.final_loss);
    res.val_perplexity = static_cast<float>(std::exp(std::min(20.0, static_cast<double>(res.val_loss))));
    res.is_fine_tune = true;
    res.base_val_loss = static_cast<float>(met.base_val_loss);
    res.wise_ft_alpha = met.wise_ft_alpha;
    res.replay_rows = static_cast<int>(met.replay_rows);

    res.config.vocab_size = static_cast<int>(cfg.vocab_size);
    res.config.d_model = static_cast<int>(cfg.d_model);
    res.config.hidden_dim = static_cast<int>(cfg.d_ff);
    res.config.n_layers = static_cast<int>(cfg.n_layers);
    res.config.n_heads = static_cast<int>(cfg.n_heads);
    res.config.ctx_window = static_cast<int>(cfg.max_seq_len);
    res.config.epochs = static_cast<int>(met.epochs_trained);
    res.config.num_threads = static_cast<int>(hw.cpu_threads);

    {
      auto& cache = model_cache();
      std::lock_guard<std::mutex> lk(cache.mu);
      if (cache.path == res.model_path) cache.engine.reset();
    }

    if (opts.verbose) {
      std::cout << "[LAI1-FT] Saved: " << res.model_path
                << " (" << fmt_bytes(res.file_size_bytes)
                << ", " << fmt_params(res.param_count) << " param"
                << ", base_val=" << std::fixed << std::setprecision(4) << res.base_val_loss
                << " -> val=" << res.val_loss
                << ", alpha=" << std::setprecision(2) << res.wise_ft_alpha
                << ", " << res.duration_ms << " ms)\n";
    }
  } catch (const std::exception& ex) {
    res.error = ex.what();
  }
  return res;
}

TrainResult fine_tune_and_save(const std::string& base_lai_path,
                               const std::string& data_path,
                               const std::string& out_lai_path,
                               bool verbose) {
  FineTuneOptions opts;
  opts.verbose = verbose;
  return fine_tune_with_options(
      base_lai_path,
      data_path,
      out_lai_path.empty() ? "model_ft.lai" : out_lai_path,
      opts);
}

std::string train_result_json(const TrainResult& r) {
  auto fin = [](double v) -> double { return std::isfinite(v) ? v : 0.0; };
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "{\"ok\":" << (r.ok ? "true" : "false")
      << ",\"model_path\":\"" << json_escape(r.model_path) << "\""
      << ",\"format\":\"LAI1\""
      << ",\"precision\":\"" << json_escape(r.precision) << "\""
      << ",\"preset\":\"" << json_escape(r.preset) << "\""
      << ",\"backend\":\"" << json_escape(r.backend_summary) << "\""
      << ",\"file_size_bytes\":" << r.file_size_bytes
      << ",\"size_fmt\":\"" << json_escape(fmt_bytes(r.file_size_bytes)) << "\""
      << ",\"param_count\":" << r.param_count
      << ",\"params_fmt\":\"" << json_escape(fmt_params(r.param_count)) << "\""
      << ",\"dataset_samples\":" << r.dataset_samples
      << ",\"train_samples\":" << r.train_samples
      << ",\"val_samples\":" << r.val_samples
      << ",\"vocab_size\":" << r.vocab_size
      << ",\"n_layers\":" << r.config.n_layers
      << ",\"d_model\":" << r.config.d_model
      << ",\"n_heads\":" << r.config.n_heads
      << ",\"d_ff\":" << r.config.hidden_dim
      << ",\"max_seq_len\":" << r.config.ctx_window
      << ",\"epochs_run\":" << r.epochs_run
      << ",\"best_epoch\":" << r.best_epoch
      << ",\"has_heldout_val\":" << (r.has_heldout_val ? "true" : "false")
      << ",\"early_stopped\":" << (r.early_stopped ? "true" : "false")
      << ",\"train_loss\":" << fin(r.train_loss)
      << ",\"val_loss\":" << fin(r.val_loss)
      << ",\"val_perplexity\":" << fin(r.val_perplexity)
      << ",\"duration_ms\":" << r.duration_ms;
  if (r.is_fine_tune) {
    oss << ",\"is_fine_tune\":true"
        << ",\"base_model_path\":\"" << json_escape(r.base_model_path) << "\""
        << ",\"base_val_loss\":" << fin(r.base_val_loss)
        << ",\"wise_ft_alpha\":" << fin(r.wise_ft_alpha)
        << ",\"replay_rows\":" << r.replay_rows;
  }
  if (!r.ok && !r.error.empty()) {
    oss << ",\"error\":\"" << json_escape(r.error) << "\"";
  }
  oss << "}";
  return oss.str();
}

std::string inspect_model_json(const std::string& lai_path) {
  std::string err;
  auto eng = load_cached_engine(lai_path, err);
  if (!eng) {
    return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
  }
  uint64_t fsz = file_size_bytes_safe(lai_path);
  const auto& cfg = eng->config();
  const auto& met = eng->metrics();
  auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(lai_path);
  double val_loss = (met.has_heldout_val && met.gen_loss > 0.0) ? met.gen_loss : met.final_loss;
  double ppl = std::exp(std::min(20.0, val_loss));
  std::filesystem::path p(lai_path);

  double tr_loss = (met.fit_loss > 0.0 ? met.fit_loss : met.final_loss);
  if (!std::isfinite(tr_loss)) tr_loss = 0.0;
  if (!std::isfinite(val_loss)) val_loss = 0.0;
  if (!std::isfinite(ppl)) ppl = 0.0;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "{"
      << "\"ok\":true,"
      << "\"crc_ok\":true,"
      << "\"file\":\"" << json_escape(p.filename().string()) << "\","
      << "\"name\":\"" << json_escape(eng->name()) << "\","
      << "\"preset\":\"" << json_escape(eng->preset()) << "\","
      << "\"format\":\"LAI1\","
      << "\"precision\":\"" << json_escape(precision_str(eng->precision())) << "\","
      << "\"backend\":\"" << json_escape(backend_summary_from_hw(hw)) << "\","
      << "\"gpu_present\":" << (hw.gpu_count > 0 ? "true" : "false") << ","
      << "\"file_size_bytes\":" << fsz << ","
      << "\"size_fmt\":\"" << json_escape(fmt_bytes(fsz)) << "\","
      << "\"param_count\":" << met.total_params << ","
      << "\"params_fmt\":\"" << json_escape(fmt_params(met.total_params)) << "\","
      << "\"vocab_size\":" << cfg.vocab_size << ","
      << "\"n_layers\":" << cfg.n_layers << ","
      << "\"d_model\":" << cfg.d_model << ","
      << "\"n_heads\":" << cfg.n_heads << ","
      << "\"d_ff\":" << cfg.d_ff << ","
      << "\"max_seq_len\":" << cfg.max_seq_len << ","
      << "\"dataset_rows\":" << met.dataset_rows << ","
      << "\"epochs_trained\":" << met.epochs_trained << ","
      << "\"has_heldout_val\":" << (met.has_heldout_val ? "true" : "false") << ","
      << "\"early_stopped\":" << (met.early_stopped ? "true" : "false") << ","
      << "\"train_loss\":" << tr_loss << ","
      << "\"val_loss\":" << val_loss << ","
      << "\"val_perplexity\":" << ppl << ","
      << "\"description\":\"" << json_escape(eng->describe()) << "\""
      << "}";
  return oss.str();
}

namespace {

static uint32_t rollouts_from_think_steps(int think_steps) {
  if (think_steps <= 4) return 1; // Fast single rollout by default (matches Kaggle lai.ask() default)
  if (think_steps <= 8) return 2; // Two deterministic prompt perspectives
  return 4;                       // Full multi-view decoding when explicitly requested
}

static ThinkResult run_ask_impl(const std::string& lai_path,
                                const std::string& prompt,
                                const std::vector<ChatMessage>* history,
                                int think_steps,
                                float temperature,
                                int max_tokens) {
  ThinkResult res;
  auto t0 = std::chrono::steady_clock::now();
  if (!history && trim_copy(prompt).empty()) {
    res.ok = false;
    res.error = "Prompt is empty.";
    return res;
  }
  if (history && history->empty()) {
    res.ok = false;
    res.error = "Prompt is empty.";
    return res;
  }
  std::string err;
  auto eng = load_cached_engine(lai_path, err);
  if (!eng) {
    res.ok = false;
    res.error = err.empty() ? "Failed to load model." : err;
    return res;
  }
  const auto& dc = eng->default_decode();
  // Respect explicit greedy temperature == 0.0f; negative values mean "use model default".
  float eff_temp = (temperature >= 0.0f && std::isfinite(temperature)) ? temperature : dc.temperature;
  uint32_t eff_max = static_cast<uint32_t>(std::max(16, std::min(512, max_tokens > 0 ? max_tokens : 128)));
  if (think_steps >= 12) eff_max = std::max<uint32_t>(eff_max, 224);
  else if (think_steps >= 8) eff_max = std::max<uint32_t>(eff_max, 160);
  eff_max = std::min<uint32_t>(eff_max, 512);
  const uint32_t max_rollouts = rollouts_from_think_steps(think_steps);

  std::string answer;
  try {
    auto note_cb = [&](const std::string& note) { res.thinking_steps.push_back(note); };
    if (history && history->size() > 1) {
      std::vector<lityx::ai::ChatTurn> turns;
      turns.reserve(history->size());
      for (const auto& m : *history) {
        turns.push_back(lityx::ai::ChatTurn{m.role.empty() ? "user" : m.role, m.content});
      }
      answer = eng->generate_chat_planned(
          turns, eff_max, eff_temp, dc.top_k, dc.top_p, dc.repeat_penalty,
          note_cb, nullptr, nullptr, max_rollouts);
    } else {
      const std::string& p = (history && history->size() == 1) ? (*history)[0].content : prompt;
      if (trim_copy(p).empty()) {
        res.ok = false;
        res.error = "Prompt is empty.";
        return res;
      }
      answer = eng->generate_planned(
          p, eff_max, eff_temp, dc.top_k, dc.top_p, dc.repeat_penalty,
          note_cb, nullptr, nullptr, max_rollouts);
    }
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = std::string("Generation error: ") + ex.what();
    return res;
  } catch (...) {
    res.ok = false;
    res.error = "Generation failed due to an unexpected error.";
    return res;
  }

  if (answer.empty()) {
    answer = "Insufficient learned weights for this prompt.";
  }
  res.ok = true;
  res.answer = answer;
  res.tokens_generated = static_cast<int>(eng->last_generated_tokens());
  float conf = eng->last_confidence();
  res.confidence = std::isfinite(conf) ? std::clamp(conf, 0.0f, 1.0f) : 0.0f;

  std::ostringstream tss;
  for (size_t i = 0; i < res.thinking_steps.size(); ++i) {
    if (i) tss << "\n";
    tss << (i + 1) << ". " << res.thinking_steps[i];
  }
  res.thinking_summary = tss.str();
  res.latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t0).count();
  return res;
}

static bool is_allowed_host(const std::string& host, int port) {
  if (host.empty()) return true;
  std::string low = ascii_lower(host);
  std::string ps = std::to_string(port);
  return low == ("127.0.0.1:" + ps) || low == ("localhost:" + ps);
}

static bool is_allowed_origin(const std::string& origin, int port) {
  if (origin.empty()) return true;
  std::string low = ascii_lower(origin);
  std::string ps = std::to_string(port);
  return low == ("http://127.0.0.1:" + ps) || low == ("http://localhost:" + ps);
}

static std::string replace_token_placeholder(const char* html_tmpl, const std::string& token) {
  std::string out(html_tmpl ? html_tmpl : "");
  const std::string key = "__LAI_TOKEN__";
  size_t pos = out.find(key);
  if (pos != std::string::npos) {
    out.replace(pos, key.size(), token);
  }
  return out;
}

} // namespace

ThinkResult ask_model(const std::string& lai_path,
                      const std::string& prompt,
                      int think_steps,
                      float temperature,
                      int max_tokens) {
  return run_ask_impl(lai_path, prompt, nullptr, think_steps, temperature, max_tokens);
}

ThinkResult ask_chat(const std::string& lai_path,
                     const std::vector<ChatMessage>& history,
                     int think_steps,
                     float temperature,
                     int max_tokens) {
  return run_ask_impl(lai_path, "", &history, think_steps, temperature, max_tokens);
}

int run_interactive_chat(const std::string& lai_path, const std::string& single_prompt) {
  if (is_legacy_pre_transformer_header(lai_path)) {
    std::cerr << "[LAI1] This file uses the legacy pre-Transformer format. Retrain as LAI1.\n";
    return 1;
  }
  return lityx::ai::run_interactive_chat(lai_path, single_prompt);
}

int run_test_server(const std::string& lai_path, int preferred_port, bool open_browser) {
  // Load model ONCE up front and keep it resident while the UI window stays open.
  std::string load_err;
  auto loaded_engine = load_cached_engine(lai_path, load_err);
  if (!loaded_engine) {
    std::cerr << "[LAI1 Test] Failed to load model: " << load_err << "\n";
    return 1;
  }
  std::string info_json = inspect_model_json(lai_path);
  auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(lai_path);
  const bool gpu_present = hw.gpu_count > 0;
  LiveMetricsSampler metrics;
  metrics.sample_json(gpu_present); // prime CPU baseline & start async VRAM thread

#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    std::cerr << "[LAI1 Test] Failed to initialize WinSock.\n";
    metrics.stop();
    unload_cached_engine();
    return 1;
  }
#endif

  LaiSocket srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv == kInvalidSock) {
    std::cerr << "[LAI1 Test] Failed to create socket.\n";
#ifdef _WIN32
    WSACleanup();
#endif
    metrics.stop();
    unload_cached_engine();
    return 1;
  }
  int yes = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(preferred_port));
  if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    addr.sin_port = 0;
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      lai_close_sock(srv);
      std::cerr << "[LAI1 Test] Failed to bind port.\n";
#ifdef _WIN32
      WSACleanup();
#endif
      metrics.stop();
      unload_cached_engine();
      return 1;
    }
  }
  socklen_t alen = sizeof(addr);
  getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen);
  const int port = ntohs(addr.sin_port);
  if (listen(srv, 16) != 0) {
    lai_close_sock(srv);
    std::cerr << "[LAI1 Test] Failed to listen on port.\n";
#ifdef _WIN32
    WSACleanup();
#endif
    metrics.stop();
    unload_cached_engine();
    return 1;
  }

  const std::string session_token = generate_session_token();
  const std::string launch_nonce = generate_session_token();
  const std::string html_page = replace_token_placeholder(kLaiTestHtml, session_token);
  const std::string url = "http://127.0.0.1:" + std::to_string(port) + "/?key=" + launch_nonce;
  std::cout << "[LAI Test Environment] Model loaded: " << lai_path << "\n";
  std::cout << "[LAI Test Environment] Running at: " << url << " (closes automatically with window)\n" << std::flush;
  if (open_browser) open_url_in_browser(url);

  struct ServerState {
    std::atomic<bool> running{true};
    std::mutex infer_mu;
    std::mutex state_mu;
    bool client_seen = false;
    bool bye_pending = false;
    std::chrono::steady_clock::time_point last_ping = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point bye_time = std::chrono::steady_clock::now();
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::deque<LaiSocket> req_queue;
    std::string lai_path;
    std::string session_token;
    std::string launch_nonce;
    std::string html_page;
    std::string info_json;
    int port = 0;
    bool gpu_present = false;
    LiveMetricsSampler metrics;
  };
  static constexpr size_t kWorkerThreads = 8;
  static constexpr size_t kMaxQueue = 32;
  auto st = std::make_shared<ServerState>();
  st->lai_path = lai_path;
  st->session_token = session_token;
  st->launch_nonce = launch_nonce;
  st->html_page = html_page;
  st->info_json = info_json;
  st->port = port;
  st->gpu_present = gpu_present;
  st->metrics.sample_json(gpu_present);
  metrics.stop(); // ServerState owns its self-contained LiveMetricsSampler

  auto touch_heartbeat = [](const std::shared_ptr<ServerState>& s) {
    std::lock_guard<std::mutex> lk(s->state_mu);
    s->client_seen = true;
    s->bye_pending = false;
    s->last_ping = std::chrono::steady_clock::now();
  };

  auto handle_client = [touch_heartbeat](const std::shared_ptr<ServerState>& s, LaiSocket client) {
    struct SocketGuard {
      LaiSocket sock;
      ~SocketGuard() { lai_close_sock(sock); }
    } sock_guard{client};

    HttpRequest req;
    int parse_err = 0;
    if (!recv_http_request(client, req, &parse_err)) {
      if (parse_err == 413) {
        send_http_response(client, 413, "Payload Too Large", "application/json",
                           "{\"ok\":false,\"error\":\"payload_too_large\"}");
      } else if (parse_err == 431) {
        send_http_response(client, 431, "Request Header Fields Too Large", "application/json",
                           "{\"ok\":false,\"error\":\"headers_too_large\"}");
      } else if (parse_err == 501) {
        send_http_response(client, 501, "Not Implemented", "application/json",
                           "{\"ok\":false,\"error\":\"unsupported_transfer_encoding\"}");
      } else if (parse_err == 400) {
        send_http_response(client, 400, "Bad Request", "application/json",
                           "{\"ok\":false,\"error\":\"bad_request\"}");
      }
      return;
    }

    if (!is_allowed_host(req.host, s->port) || !is_allowed_origin(req.origin, s->port)) {
      send_http_response(client, 403, "Forbidden", "application/json",
                         "{\"ok\":false,\"error\":\"forbidden\"}");
      return;
    }

    if (req.path == "/" || req.path == "/index.html") {
      if (req.method != "GET" && req.method != "HEAD") {
        send_http_response(client, 405, "Method Not Allowed", "application/json",
                           "{\"ok\":false,\"error\":\"method_not_allowed\"}");
        return;
      }
      const bool valid_key = constant_time_eq(req.query_key, s->launch_nonce);
      const bool valid_cookie = constant_time_eq(req.cookie_sid, s->session_token);
      if (!valid_key && !valid_cookie) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"missing_or_invalid_launch_key\"}");
        return;
      }
      touch_heartbeat(s);
      const std::string cookie_hdr = valid_key
          ? ("Set-Cookie: lai_sid=" + s->session_token + "; HttpOnly; SameSite=Strict; Path=/\r\n")
          : "";
      send_http_response(client, 200, "OK", "text/html; charset=utf-8", s->html_page, cookie_hdr);
    } else if (req.path == "/style.css") {
      if (req.method != "GET" && req.method != "HEAD") {
        send_http_response(client, 405, "Method Not Allowed", "application/json",
                           "{\"ok\":false,\"error\":\"method_not_allowed\"}");
        return;
      }
      send_http_response(client, 200, "OK", "text/css; charset=utf-8", kLaiTestCss);
    } else if (req.path == "/api/info") {
      if (!constant_time_eq(req.token, s->session_token)) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"forbidden\"}");
        return;
      }
      touch_heartbeat(s);
      send_http_response(client, 200, "OK", "application/json; charset=utf-8", s->info_json);
    } else if (req.path == "/api/stats") {
      if (!constant_time_eq(req.token, s->session_token)) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"forbidden\"}");
        return;
      }
      touch_heartbeat(s);
      send_http_response(client, 200, "OK", "application/json; charset=utf-8",
                         s->metrics.sample_json(s->gpu_present));
    } else if (req.path == "/api/chat" && req.method == "POST") {
      if (!constant_time_eq(req.token, s->session_token)) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"forbidden\"}");
        return;
      }
      if (!is_json_content_type(req.content_type)) {
        send_http_response(client, 415, "Unsupported Media Type", "application/json; charset=utf-8",
                           "{\"ok\":false,\"error\":\"unsupported_media_type\",\"expected\":\"application/json\"}");
        return;
      }
      touch_heartbeat(s);
      JsonVal jreq;
      std::string msg;
      std::vector<ChatMessage> history;
      int steps = 4;
      float temp = -1.0f; // negative => respect calibrated default_decode_.temperature saved in .lai
      bool use_history = false;
      if (JsonParser(req.body).parse(jreq) && jreq.kind == JsonVal::J_OBJ) {
        if (const auto* mv = jreq.get("message"); mv && mv->kind == JsonVal::J_STR) msg = mv->str;
        if (const auto* sv = jreq.get("think_steps"); sv && sv->kind == JsonVal::J_NUM && std::isfinite(sv->num)) {
          steps = std::clamp(static_cast<int>(sv->num), 1, 16);
        }
        if (const auto* tv = jreq.get("temperature"); tv && tv->kind == JsonVal::J_NUM && std::isfinite(tv->num) && tv->num >= 0.0) {
          temp = std::clamp(static_cast<float>(tv->num), 0.0f, 2.0f);
        }
        if (const auto* uh = jreq.get("use_history"); uh && uh->kind == JsonVal::J_BOOL) {
          use_history = uh->b;
        }
        if (const auto* hv = jreq.get("history"); hv && hv->kind == JsonVal::J_ARR) {
          for (const auto& item : hv->arr) {
            if (item.kind != JsonVal::J_OBJ) continue;
            const auto* rv = item.get("role");
            const auto* cv = item.get("content");
            if (rv && rv->kind == JsonVal::J_STR && cv && cv->kind == JsonVal::J_STR && !cv->str.empty()) {
              history.push_back(ChatMessage{rv->str, cv->str});
            }
          }
        }
      } else {
        send_http_response(client, 400, "Bad Request", "application/json; charset=utf-8",
                           "{\"ok\":false,\"error\":\"invalid_json\"}");
        return;
      }
      if (msg.empty() && !history.empty()) {
        for (size_t hi = history.size(); hi-- > 0;) {
          std::string rl = ascii_lower(history[hi].role);
          if (rl == "user" || rl == "human" || rl == "kullanici") {
            msg = history[hi].content;
            break;
          }
        }
        if (msg.empty()) msg = history.back().content;
      }
      ThinkResult tr;
      {
        std::lock_guard<std::mutex> ilk(s->infer_mu);
        tr = (use_history && history.size() > 1)
            ? ask_chat(s->lai_path, history, steps, temp)
            : ask_model(s->lai_path, msg, steps, temp);
      }
      touch_heartbeat(s);
      std::ostringstream resp;
      resp << "{"
           << "\"ok\":" << (tr.ok ? "true" : "false") << ","
           << "\"error\":\"" << json_escape(tr.error) << "\","
           << "\"answer\":\"" << json_escape(tr.answer) << "\","
           << "\"thinking\":\"" << json_escape(tr.thinking_summary) << "\","
           << "\"steps_count\":" << tr.thinking_steps.size() << ","
           << "\"confidence\":" << std::fixed << std::setprecision(4)
           << (std::isfinite(tr.confidence) ? tr.confidence : 0.0f) << ","
           << "\"tokens\":" << tr.tokens_generated << ","
           << "\"latency_ms\":" << tr.latency_ms
           << "}";
      int code = tr.ok ? 200 : (tr.error == "Prompt is empty." ? 400 : 500);
      const char* status = tr.ok ? "OK" : (code == 400 ? "Bad Request" : "Internal Server Error");
      send_http_response(client, code, status, "application/json; charset=utf-8", resp.str());
    } else if (req.path == "/api/bye" && req.method == "POST") {
      if (!req.body.empty() && !is_json_content_type(req.content_type)) {
        send_http_response(client, 415, "Unsupported Media Type", "application/json; charset=utf-8",
                           "{\"ok\":false,\"error\":\"unsupported_media_type\",\"expected\":\"application/json\"}");
        return;
      }
      std::string tok = req.token;
      if (tok.empty() && !req.body.empty()) {
        JsonVal jreq;
        if (JsonParser(req.body).parse(jreq) && jreq.kind == JsonVal::J_OBJ) {
          if (const auto* tv = jreq.get("token"); tv && tv->kind == JsonVal::J_STR) {
            tok = tv->str;
          }
        }
      }
      if (!constant_time_eq(tok, s->session_token)) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"forbidden\"}");
        return;
      }
      {
        std::lock_guard<std::mutex> lk(s->state_mu);
        s->bye_pending = true;
        s->bye_time = std::chrono::steady_clock::now();
      }
      send_http_response(client, 200, "OK", "application/json", "{\"ok\":true}");
    } else if (req.path == "/api/shutdown" && req.method == "POST") {
      if (!constant_time_eq(req.token, s->session_token)) {
        send_http_response(client, 403, "Forbidden", "application/json",
                           "{\"ok\":false,\"error\":\"forbidden\"}");
        return;
      }
      send_http_response(client, 200, "OK", "application/json", "{\"ok\":true}");
      s->running.store(false, std::memory_order_release);
      s->queue_cv.notify_all();
    } else {
      send_http_response(client, 404, "Not Found", "application/json",
                         "{\"ok\":false,\"error\":\"not_found\"}");
    }
  };

  // Bounded fixed-size worker pool consuming accepted sockets from a FIFO queue.
  std::vector<std::thread> worker_pool;
  worker_pool.reserve(kWorkerThreads);
  for (size_t wi = 0; wi < kWorkerThreads; ++wi) {
    worker_pool.emplace_back([st, &handle_client]() {
      while (true) {
        LaiSocket client = kInvalidSock;
        {
          std::unique_lock<std::mutex> qlk(st->queue_mu);
          st->queue_cv.wait(qlk, [&]() {
            return !st->req_queue.empty() || !st->running.load(std::memory_order_acquire);
          });
          if (st->req_queue.empty()) {
            if (!st->running.load(std::memory_order_acquire)) break;
            continue;
          }
          client = st->req_queue.front();
          st->req_queue.pop_front();
        }
        handle_client(st, client);
      }
    });
  }

  auto enqueue_client = [&](LaiSocket client) {
    bool queued = false;
    {
      std::lock_guard<std::mutex> qlk(st->queue_mu);
      if (st->req_queue.size() < kMaxQueue && st->running.load(std::memory_order_acquire)) {
        st->req_queue.push_back(client);
        queued = true;
      }
    }
    if (queued) {
      st->queue_cv.notify_one();
    } else {
      configure_client_socket(client, 1000);
      send_http_response(client, 503, "Service Unavailable", "application/json",
                         "{\"ok\":false,\"error\":\"server_busy\"}");
      lai_close_sock(client);
    }
  };

#if defined(__linux__)
  int epfd = epoll_create1(EPOLL_CLOEXEC);
  if (epfd >= 0) {
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = srv;
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, srv, &ev) != 0) {
      close(epfd);
      epfd = -1;
    }
  }
#endif

  while (st->running.load(std::memory_order_acquire)) {
    bool ready = false;
#if defined(__linux__)
    if (epfd >= 0) {
      epoll_event ev{};
      int n = epoll_wait(epfd, &ev, 1, 250);
      ready = (n > 0 && (ev.events & EPOLLIN));
    } else {
      pollfd pfd{};
      pfd.fd = srv;
      pfd.events = POLLIN;
      int n = poll(&pfd, 1, 250);
      ready = (n > 0 && (pfd.revents & POLLIN));
    }
#elif !defined(_WIN32)
    pollfd pfd{};
    pfd.fd = srv;
    pfd.events = POLLIN;
    int n = poll(&pfd, 1, 250);
    ready = (n > 0 && (pfd.revents & POLLIN));
#else
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(srv, &rfds);
    timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 250000;
    int sel = select(static_cast<int>(srv + 1), &rfds, nullptr, nullptr, &tv);
    ready = (sel > 0 && FD_ISSET(srv, &rfds));
#endif
    auto now = std::chrono::steady_clock::now();

    if (ready) {
      sockaddr_in cli{};
      socklen_t clen = sizeof(cli);
      LaiSocket client = accept(srv, reinterpret_cast<sockaddr*>(&cli), &clen);
      if (client != kInvalidSock) {
        enqueue_client(client);
      }
    }

    // Auto-stop and unload model when window closes (2.5s grace allows F5 reload).
    bool should_stop = false;
    {
      std::lock_guard<std::mutex> lk(st->state_mu);
      if (st->bye_pending &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - st->bye_time).count() >= 2500) {
        should_stop = true;
      }
      if (open_browser && st->client_seen &&
          std::chrono::duration_cast<std::chrono::seconds>(now - st->last_ping).count() >= 120) {
        should_stop = true;
      }
    }
    if (should_stop) {
      st->running.store(false, std::memory_order_release);
      st->queue_cv.notify_all();
    }
  }

#if defined(__linux__)
  if (epfd >= 0) close(epfd);
#endif
  lai_close_sock(srv);
  // Wake and join ALL worker pool threads cleanly before unloading model/metrics (no use-after-free).
  st->running.store(false, std::memory_order_release);
  st->queue_cv.notify_all();
  for (auto& wt : worker_pool) {
    if (wt.joinable()) wt.join();
  }
  worker_pool.clear();
  st->metrics.stop();
#ifdef _WIN32
  WSACleanup();
#endif
  loaded_engine.reset();
  unload_cached_engine();
  std::cout << "[LAI Test Environment] Closed and model unloaded.\n" << std::flush;
  return 0;
}

} // namespace lityx_lai

// ============================================================================
// C ABI Wrappers for Lityx LLVM IR / Runtime Integration
// ============================================================================

extern "C" {

static LityxStrSlice lai_alloc_slice(const std::string& value) {
  const size_t n = value.size();
  uint8_t* buf = new (std::nothrow) uint8_t[n + 1];
  if (!buf) return LityxStrSlice{nullptr, 0};
  if (n > 0) std::memcpy(buf, value.data(), n);
  buf[n] = '\0'; // NUL-terminated for convenient C callers; caller frees via lx_lai_free_slice
  return LityxStrSlice{buf, n};
}

void lx_lai_free_slice(LityxStrSlice slice) {
  delete[] const_cast<uint8_t*>(slice.ptr);
}

void lx_lai_free_cstr(char* ptr) {
  delete[] ptr;
}

static const char* lai_stash_cstr(std::string value) {
  // Legacy compatibility shim (deprecated); prefer lx_lai_*_slice + lx_lai_free_slice.
  static constexpr size_t kRingSize = 64u;
  static thread_local std::array<std::string, kRingSize> ring;
  static thread_local size_t idx = 0;
  std::string& slot = ring[idx];
  idx = (idx + 1u) & (kRingSize - 1u);
  slot = std::move(value);
  return slot.c_str();
}

LityxStrSlice lx_lai_devices_slice(void) {
  try {
    return lai_alloc_slice(lityx_lai::devices_report_json());
  } catch (...) {
    return lai_alloc_slice("[]");
  }
}

LityxStrSlice lx_lai_hw_slice(void) {
  try {
    return lai_alloc_slice(lityx_lai::hardware_report_json());
  } catch (...) {
    return lai_alloc_slice("{}");
  }
}

LityxStrSlice lx_lai_packs_slice(void) {
  try {
    return lai_alloc_slice(lityx_lai::list_packs_json());
  } catch (...) {
    return lai_alloc_slice("[]");
  }
}

LityxStrSlice lx_lai_train_slice(const char* data_path, const char* out_path) {
  try {
    std::string dp = data_path ? data_path : "";
    std::string op = (out_path && out_path[0]) ? out_path : "model.lai";
    auto r = lityx_lai::train_and_save(dp, op, true);
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (const std::exception& ex) {
    lityx_lai::TrainResult r;
    r.ok = false;
    r.error = ex.what();
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (...) {
    return lai_alloc_slice("{\"ok\":false,\"error\":\"unexpected_error\"}");
  }
}

LityxStrSlice lx_lai_train_pro_slice(const char* data_path,
                                     const char* out_path,
                                     const char* preset,
                                     const char* precision,
                                     const char* std_packs_csv,
                                     const char* deep_packs_csv,
                                     int32_t epochs,
                                     const char* system_prompt) {
  try {
    lityx_lai::TrainOptions opts;
    opts.preset = (preset && preset[0]) ? preset : "auto";
    opts.precision = (precision && precision[0]) ? precision : "f32";
    opts.epochs = epochs > 0 ? epochs : 0;
    opts.system_prompt = system_prompt ? system_prompt : "";
    if (std_packs_csv && std_packs_csv[0]) opts.std_packs.push_back(std_packs_csv);
    if (deep_packs_csv && deep_packs_csv[0]) opts.deep_packs.push_back(deep_packs_csv);
    opts.verbose = true;
    std::string dp = data_path ? data_path : "";
    std::string op = (out_path && out_path[0]) ? out_path : "model.lai";
    auto r = lityx_lai::train_with_options(dp, op, opts);
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (const std::exception& ex) {
    lityx_lai::TrainResult r;
    r.ok = false;
    r.error = ex.what();
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (...) {
    return lai_alloc_slice("{\"ok\":false,\"error\":\"unexpected_error\"}");
  }
}

LityxStrSlice lx_lai_finetune_slice(const char* base_lai_path,
                                    const char* data_path,
                                    const char* out_path) {
  try {
    std::string bp = base_lai_path ? base_lai_path : "";
    std::string dp = data_path ? data_path : "";
    std::string op = (out_path && out_path[0]) ? out_path : "model_ft.lai";
    auto r = lityx_lai::fine_tune_and_save(bp, dp, op, true);
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (const std::exception& ex) {
    lityx_lai::TrainResult r;
    r.ok = false;
    r.is_fine_tune = true;
    r.error = ex.what();
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (...) {
    return lai_alloc_slice("{\"ok\":false,\"is_fine_tune\":true,\"error\":\"unexpected_error\"}");
  }
}

LityxStrSlice lx_lai_finetune_pro_slice(const char* base_lai_path,
                                        const char* data_path,
                                        const char* out_path,
                                        int32_t epochs,
                                        double learning_rate,
                                        int32_t freeze_layers,
                                        int32_t freeze_emb,
                                        const char* replay_data_path,
                                        const char* system_prompt,
                                        const char* precision,
                                        double anchor_wd,
                                        double wise_ft_alpha) {
  try {
    lityx_lai::FineTuneOptions opts;
    opts.epochs = epochs > 0 ? epochs : 0;
    opts.learning_rate = static_cast<float>(learning_rate);
    opts.freeze_layers = freeze_layers > 0 ? freeze_layers : 0;
    opts.freeze_emb = (freeze_emb != 0);
    opts.replay_data_path = replay_data_path ? replay_data_path : "";
    opts.system_prompt = system_prompt ? system_prompt : "";
    opts.precision = precision ? precision : "";
    opts.anchor_wd = static_cast<float>(anchor_wd >= 0.0 ? anchor_wd : 0.02);
    opts.wise_ft_alpha = static_cast<float>(wise_ft_alpha);
    opts.verbose = true;
    std::string bp = base_lai_path ? base_lai_path : "";
    std::string dp = data_path ? data_path : "";
    std::string op = (out_path && out_path[0]) ? out_path : "model_ft.lai";
    auto r = lityx_lai::fine_tune_with_options(bp, dp, op, opts);
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (const std::exception& ex) {
    lityx_lai::TrainResult r;
    r.ok = false;
    r.is_fine_tune = true;
    r.error = ex.what();
    return lai_alloc_slice(lityx_lai::train_result_json(r));
  } catch (...) {
    return lai_alloc_slice("{\"ok\":false,\"is_fine_tune\":true,\"error\":\"unexpected_error\"}");
  }
}

LityxStrSlice lx_lai_inspect_slice(const char* lai_path) {
  try {
    return lai_alloc_slice(lityx_lai::inspect_model_json(lai_path ? lai_path : ""));
  } catch (const std::exception& ex) {
    return lai_alloc_slice("{\"ok\":false,\"error\":\"" + lityx_lai::json_escape(ex.what()) + "\"}");
  } catch (...) {
    return lai_alloc_slice("{\"ok\":false,\"error\":\"unexpected_error\"}");
  }
}

LityxStrSlice lx_lai_ask_slice(const char* lai_path, const char* prompt, int32_t think_steps) {
  try {
    auto r = lityx_lai::ask_model(lai_path ? lai_path : "", prompt ? prompt : "", think_steps);
    if (!r.ok) {
      return lai_alloc_slice(r.error.empty() ? "Error: unable to generate response." : ("Error: " + r.error));
    }
    if (!r.thinking_summary.empty()) {
      return lai_alloc_slice("[Thinking]\n" + r.thinking_summary + "\n\n[Response]\n" + r.answer);
    }
    return lai_alloc_slice(r.answer);
  } catch (const std::exception& ex) {
    return lai_alloc_slice(std::string("Error: ") + ex.what());
  } catch (...) {
    return lai_alloc_slice("Error: unexpected exception.");
  }
}

static const char* lai_slice_to_legacy_cstr(LityxStrSlice s) {
  std::string out(s.ptr ? reinterpret_cast<const char*>(s.ptr) : "", s.len);
  lx_lai_free_slice(s);
  return lai_stash_cstr(std::move(out));
}

const char* lx_lai_devices_cstr(void) {
  return lai_slice_to_legacy_cstr(lx_lai_devices_slice());
}

const char* lx_lai_hw_cstr(void) {
  return lai_slice_to_legacy_cstr(lx_lai_hw_slice());
}

const char* lx_lai_packs_cstr(void) {
  return lai_slice_to_legacy_cstr(lx_lai_packs_slice());
}

const char* lx_lai_train_cstr(const char* data_path, const char* out_path) {
  return lai_slice_to_legacy_cstr(lx_lai_train_slice(data_path, out_path));
}

const char* lx_lai_train_pro_cstr(const char* data_path,
                                  const char* out_path,
                                  const char* preset,
                                  const char* precision,
                                  const char* std_packs_csv,
                                  const char* deep_packs_csv,
                                  int32_t epochs,
                                  const char* system_prompt) {
  return lai_slice_to_legacy_cstr(lx_lai_train_pro_slice(
      data_path, out_path, preset, precision, std_packs_csv, deep_packs_csv, epochs, system_prompt));
}

const char* lx_lai_finetune_cstr(const char* base_lai_path, const char* data_path, const char* out_path) {
  return lai_slice_to_legacy_cstr(lx_lai_finetune_slice(base_lai_path, data_path, out_path));
}

const char* lx_lai_finetune_pro_cstr(const char* base_lai_path,
                                     const char* data_path,
                                     const char* out_path,
                                     int32_t epochs,
                                     double learning_rate,
                                     int32_t freeze_layers,
                                     int32_t freeze_emb,
                                     const char* replay_data_path,
                                     const char* system_prompt,
                                     const char* precision,
                                     double anchor_wd,
                                     double wise_ft_alpha) {
  return lai_slice_to_legacy_cstr(lx_lai_finetune_pro_slice(
      base_lai_path, data_path, out_path, epochs, learning_rate, freeze_layers, freeze_emb,
      replay_data_path, system_prompt, precision, anchor_wd, wise_ft_alpha));
}

const char* lx_lai_inspect_cstr(const char* lai_path) {
  return lai_slice_to_legacy_cstr(lx_lai_inspect_slice(lai_path));
}

const char* lx_lai_ask_cstr(const char* lai_path, const char* prompt, int32_t think_steps) {
  return lai_slice_to_legacy_cstr(lx_lai_ask_slice(lai_path, prompt, think_steps));
}

int32_t lx_lai_test_ui(const char* lai_path) {
  try {
    return lityx_lai::run_test_server(lai_path ? lai_path : "model.lai", 18420, true);
  } catch (...) {
    return 1;
  }
}

int32_t lx_lai_runai(const char* lai_path) {
  try {
    return lityx_lai::run_interactive_chat(lai_path ? lai_path : "model.lai");
  } catch (...) {
    return 1;
  }
}

int32_t lx_lai_runai_once(const char* lai_path, const char* prompt) {
  try {
    return lityx_lai::run_interactive_chat(lai_path ? lai_path : "model.lai", prompt ? prompt : "");
  } catch (...) {
    return 1;
  }
}

} // extern "C"
