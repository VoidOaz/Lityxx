// Lityx Native Fast-VM (C++17) — Sub-10ms cold start execution for `lx run`
// Implements Lityx's own Lexer, Parser, Package Validator, Python-style Diagnostics,
// Mark-and-Sweep GC tracking, and Direct AST Evaluator.

#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <variant>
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
#include <winioctl.h>
#include <shellapi.h>
#include <io.h>
#include <process.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#ifndef LITYX_SEPARATE_LAI
#include "../cpp-runtime/src/lityx_lai.cpp"
#else
#include "../cpp-runtime/include/lityx_lai.hpp"
#include "../cpp-runtime/include/lityx_utf8.hpp"
#endif

#ifdef _WIN32
#ifdef IN
#undef IN
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef CONST
#undef CONST
#endif
#ifdef ERROR
#undef ERROR
#endif
#ifdef DELETE
#undef DELETE
#endif
#ifdef VOID
#undef VOID
#endif
#ifdef NEAR
#undef NEAR
#endif
#ifdef FAR
#undef FAR
#endif
#endif

namespace fs = std::filesystem;

namespace lx {

namespace utf8 {

inline void enable_utf8_console() {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  auto enable_vt = [](DWORD std_handle) {
    HANDLE h = GetStdHandle(std_handle);
    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
      DWORD mode = 0;
      if (GetConsoleMode(h, &mode)) {
        SetConsoleMode(h, mode | 0x0004);
      }
    }
  };
  enable_vt(STD_OUTPUT_HANDLE);
  enable_vt(STD_ERROR_HANDLE);
#endif
}

inline uint32_t decode_next(const char* s, size_t len, size_t& pos) {
  if (!s || pos >= len) return 0;
  uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80) { pos += 1; return b0; }
  if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0) == 0x80) { pos += 2; return ((static_cast<uint32_t>(b0 & 0x1F) << 6) | (b1 & 0x3F)); }
  }
  if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      pos += 3;
      return ((static_cast<uint32_t>(b0 & 0x0F) << 12) | (static_cast<uint32_t>(b1 & 0x3F) << 6) | (b2 & 0x3F));
    }
  }
  if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      pos += 4;
      return ((static_cast<uint32_t>(b0 & 0x07) << 18) | (static_cast<uint32_t>(b1 & 0x3F) << 12) |
              (static_cast<uint32_t>(b2 & 0x3F) << 6) | (b3 & 0x3F));
    }
  }
  pos += 1;
  return b0;
}

inline void append_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
  else if (cp <= 0x7FF) {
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
  }
}

inline int64_t char_count(const std::string& s) {
  int64_t count = 0;
  size_t pos = 0;
  while (pos < s.size()) { decode_next(s.data(), s.size(), pos); count++; }
  return count;
}

inline std::vector<uint32_t> to_cps(const std::string& s) {
  std::vector<uint32_t> cps;
  size_t pos = 0;
  while (pos < s.size()) cps.push_back(decode_next(s.data(), s.size(), pos));
  return cps;
}

inline uint32_t cp_to_upper_tr(uint32_t cp) {
  if (cp == 'i') return 0x0130;
  if (cp == 0x0131) return 'I';
  if (cp == 0x00E7) return 0x00C7;
  if (cp == 0x011F) return 0x011E;
  if (cp == 0x00F6) return 0x00D6;
  if (cp == 0x015F) return 0x015E;
  if (cp == 0x00FC) return 0x00DC;
  if (cp == 0x00E2) return 0x00C2;
  if (cp == 0x00EE) return 0x00CE;
  if (cp == 0x00FB) return 0x00DB;
  if (cp >= 'a' && cp <= 'z') return cp - 32;
  if (cp >= 0x00E0 && cp <= 0x00FE && cp != 0x00F7) return cp - 32;
  return cp;
}

inline uint32_t cp_to_lower_tr(uint32_t cp) {
  if (cp == 'I') return 0x0131;
  if (cp == 0x0130) return 'i';
  if (cp == 0x00C7) return 0x00E7;
  if (cp == 0x011E) return 0x011F;
  if (cp == 0x00D6) return 0x00F6;
  if (cp == 0x015E) return 0x015F;
  if (cp == 0x00DC) return 0x00FC;
  if (cp == 0x00C2) return 0x00E2;
  if (cp == 0x00CE) return 0x00EE;
  if (cp == 0x00DB) return 0x00FB;
  if (cp >= 'A' && cp <= 'Z') return cp + 32;
  if (cp >= 0x00C0 && cp <= 0x00DE && cp != 0x00D7) return cp + 32;
  return cp;
}

inline bool cp_is_space(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x00A0;
}

inline bool cp_is_alnum_tr(uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9')) return true;
  switch (cp) {
    case 0x00C7: case 0x00E7: case 0x011E: case 0x011F:
    case 0x0130: case 0x0131: case 0x00D6: case 0x00F6:
    case 0x015E: case 0x015F: case 0x00DC: case 0x00FC:
    case 0x00C2: case 0x00E2: case 0x00CE: case 0x00EE:
    case 0x00DB: case 0x00FB: return true;
    default: return cp >= 0x00C0 && cp <= 0x024F;
  }
}

inline std::string upper_tr(const std::string& s) {
  std::string out; out.reserve(s.size() + 8);
  size_t pos = 0;
  while (pos < s.size()) append_cp(out, cp_to_upper_tr(decode_next(s.data(), s.size(), pos)));
  return out;
}

inline std::string lower_tr(const std::string& s) {
  std::string out; out.reserve(s.size() + 8);
  size_t pos = 0;
  while (pos < s.size()) append_cp(out, cp_to_lower_tr(decode_next(s.data(), s.size(), pos)));
  return out;
}

inline std::string title_tr(const std::string& s) {
  std::string out; out.reserve(s.size() + 8);
  bool new_word = true;
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = decode_next(s.data(), s.size(), pos);
    if (cp_is_alnum_tr(cp)) {
      append_cp(out, new_word ? cp_to_upper_tr(cp) : cp_to_lower_tr(cp));
      new_word = false;
    } else {
      append_cp(out, cp);
      new_word = true;
    }
  }
  return out;
}

inline std::string capitalize_tr(const std::string& s) {
  std::string out; out.reserve(s.size() + 8);
  bool first = true;
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = decode_next(s.data(), s.size(), pos);
    if (first && cp_is_alnum_tr(cp)) {
      append_cp(out, cp_to_upper_tr(cp));
      first = false;
    } else {
      append_cp(out, first ? cp : cp_to_lower_tr(cp));
      if (cp_is_alnum_tr(cp)) first = false;
    }
  }
  return out;
}

inline std::string fold_ascii_tr(const std::string& s) {
  std::string out; out.reserve(s.size());
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = decode_next(s.data(), s.size(), pos);
    switch (cp) {
      case 0x00C7: case 0x00E7: out.push_back('c'); break;
      case 0x011E: case 0x011F: out.push_back('g'); break;
      case 0x0130: case 0x0131: case 'I': case 'i': out.push_back('i'); break;
      case 0x00D6: case 0x00F6: out.push_back('o'); break;
      case 0x015E: case 0x015F: out.push_back('s'); break;
      case 0x00DC: case 0x00FC: out.push_back('u'); break;
      case 0x00C2: case 0x00E2: out.push_back('a'); break;
      case 0x00CE: case 0x00EE: out.push_back('i'); break;
      case 0x00DB: case 0x00FB: out.push_back('u'); break;
      default:
        if (cp >= 'A' && cp <= 'Z') out.push_back(static_cast<char>(cp + 32));
        else append_cp(out, cp);
        break;
    }
  }
  return out;
}

inline std::string slug_tr(const std::string& s) {
  std::string folded = fold_ascii_tr(s);
  std::string out;
  bool dash = true;
  for (char c : folded) {
    unsigned char uc = static_cast<unsigned char>(c);
    if ((uc >= 'a' && uc <= 'z') || (uc >= '0' && uc <= '9')) {
      out.push_back(static_cast<char>(uc));
      dash = false;
    } else if (!dash) {
      out.push_back('-');
      dash = true;
    }
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  return out;
}

inline std::string reverse_utf8(const std::string& s) {
  auto cps = to_cps(s);
  std::string out; out.reserve(s.size());
  for (auto it = cps.rbegin(); it != cps.rend(); ++it) append_cp(out, *it);
  return out;
}

inline std::string char_at_utf8(const std::string& s, int64_t idx) {
  if (idx < 0) return "";
  size_t pos = 0; int64_t cur = 0;
  while (pos < s.size()) {
    size_t start = pos;
    decode_next(s.data(), s.size(), pos);
    if (cur == idx) return s.substr(start, pos - start);
    cur++;
  }
  return "";
}

inline std::string substr_utf8(const std::string& s, int64_t start_cp, int64_t count_cp) {
  if (start_cp < 0 || count_cp <= 0) return "";
  size_t pos = 0; int64_t cur = 0;
  size_t byte_start = s.size(), byte_end = s.size();
  while (pos < s.size()) {
    if (cur == start_cp) byte_start = pos;
    if (cur == start_cp + count_cp) { byte_end = pos; break; }
    decode_next(s.data(), s.size(), pos);
    cur++;
  }
  if (byte_start >= s.size()) return "";
  return s.substr(byte_start, byte_end - byte_start);
}

inline std::string pad_left_utf8(const std::string& s, int64_t width, const std::string& fill) {
  int64_t len = char_count(s);
  if (len >= width) return s;
  std::string unit = fill.empty() ? " " : char_at_utf8(fill, 0);
  std::string out;
  for (int64_t i = 0; i < width - len; ++i) out += unit;
  out += s;
  return out;
}

inline std::string pad_right_utf8(const std::string& s, int64_t width, const std::string& fill) {
  int64_t len = char_count(s);
  if (len >= width) return s;
  std::string unit = fill.empty() ? " " : char_at_utf8(fill, 0);
  std::string out = s;
  for (int64_t i = 0; i < width - len; ++i) out += unit;
  return out;
}

inline int tr_collation_rank(uint32_t cp) {
  uint32_t lc = cp_to_lower_tr(cp);
  switch (lc) {
    case 'a': return 10; case 0x00E2: return 11;
    case 'b': return 20;
    case 'c': return 30; case 0x00E7: return 31;
    case 'd': return 40;
    case 'e': return 50;
    case 'f': return 60;
    case 'g': return 70; case 0x011F: return 71;
    case 'h': return 80;
    case 0x0131: return 90; case 'i': return 91; case 0x00EE: return 92;
    case 'j': return 100;
    case 'k': return 110;
    case 'l': return 120;
    case 'm': return 130;
    case 'n': return 140;
    case 'o': return 150; case 0x00F6: return 151;
    case 'p': return 160;
    case 'q': return 165;
    case 'r': return 170;
    case 's': return 180; case 0x015F: return 181;
    case 't': return 190;
    case 'u': return 200; case 0x00FC: return 201; case 0x00FB: return 202;
    case 'v': return 210;
    case 'w': return 215;
    case 'x': return 220;
    case 'y': return 230;
    case 'z': return 240;
    default: return 1000 + static_cast<int>(lc & 0xFFFF);
  }
}

inline int64_t tr_compare(const std::string& a, const std::string& b) {
  size_t pa = 0, pb = 0;
  while (pa < a.size() && pb < b.size()) {
    int ra = tr_collation_rank(decode_next(a.data(), a.size(), pa));
    int rb = tr_collation_rank(decode_next(b.data(), b.size(), pb));
    if (ra != rb) return ra < rb ? -1 : 1;
  }
  if (pa < a.size()) return 1;
  if (pb < b.size()) return -1;
  return 0;
}

inline bool tr_is_vowel_cp(uint32_t cp) {
  switch (cp_to_lower_tr(cp)) {
    case 'a': case 'e': case 0x0131: case 'i':
    case 'o': case 0x00F6: case 'u': case 0x00FC: return true;
    default: return false;
  }
}

inline int64_t tr_count_vowels(const std::string& s) {
  int64_t n = 0; size_t pos = 0;
  while (pos < s.size()) if (tr_is_vowel_cp(decode_next(s.data(), s.size(), pos))) n++;
  return n;
}

inline int64_t tr_word_count(const std::string& s) {
  int64_t n = 0; bool in_word = false; size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = decode_next(s.data(), s.size(), pos);
    if (!cp_is_space(cp)) { if (!in_word) { n++; in_word = true; } }
    else in_word = false;
  }
  return n;
}

inline std::string tr_number_to_words(int64_t n) {
  if (n == 0) return "sıfır";
  static const char* ones[10] = {"", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"};
  static const char* tens[10] = {"", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"};
  static const char* scales[6] = {"", "bin", "milyon", "milyar", "trilyon", "katrilyon"};
  std::string sign; uint64_t val = 0;
  if (n < 0) { sign = "eksi "; val = static_cast<uint64_t>(-(n + 1)) + 1ULL; }
  else val = static_cast<uint64_t>(n);
  std::vector<std::string> parts;
  int scale_idx = 0;
  while (val > 0 && scale_idx < 6) {
    int group = static_cast<int>(val % 1000ULL);
    val /= 1000ULL;
    if (group > 0) {
      std::vector<std::string> gp;
      int h = group / 100, t = (group / 10) % 10, o = group % 10;
      if (h == 1) gp.push_back("yüz");
      else if (h > 1) { gp.push_back(ones[h]); gp.push_back("yüz"); }
      if (t > 0) gp.push_back(tens[t]);
      if (o > 0 && !(scale_idx == 1 && group == 1)) gp.push_back(ones[o]);
      if (scale_idx > 0) gp.push_back(scales[scale_idx]);
      for (auto it = gp.rbegin(); it != gp.rend(); ++it) parts.push_back(*it);
    }
    scale_idx++;
  }
  std::string out = sign;
  for (size_t i = parts.size(); i > 0; --i) {
    if (i < parts.size()) out.push_back(' ');
    out += parts[i - 1];
  }
  return out;
}

inline const uint8_t* glyph_5x7_cp(uint32_t cp) {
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
  switch (cp) {
    case 0x00C7: case 0x00E7: { static const uint8_t g[5] = {0x1C, 0x22, 0x62, 0x22, 0x14}; return g; }
    case 0x011E: case 0x011F: { static const uint8_t g[5] = {0x38, 0x45, 0x56, 0x55, 0x78}; return g; }
    case 0x0130: { static const uint8_t g[5] = {0x00, 0x44, 0x7D, 0x44, 0x00}; return g; }
    case 0x0131: { static const uint8_t g[5] = {0x00, 0x44, 0x7C, 0x40, 0x00}; return g; }
    case 0x00D6: case 0x00F6: { static const uint8_t g[5] = {0x38, 0x45, 0x44, 0x45, 0x38}; return g; }
    case 0x015E: case 0x015F: { static const uint8_t g[5] = {0x24, 0x6A, 0x2A, 0x2A, 0x12}; return g; }
    case 0x00DC: case 0x00FC: { static const uint8_t g[5] = {0x3C, 0x41, 0x40, 0x41, 0x3C}; return g; }
    case 0x00B0: { static const uint8_t g[5] = {0x00, 0x06, 0x09, 0x06, 0x00}; return g; }
    case 0x2022: { static const uint8_t g[5] = {0x00, 0x1C, 0x1C, 0x1C, 0x00}; return g; }
    case 0x2192: { static const uint8_t g[5] = {0x08, 0x08, 0x2A, 0x1C, 0x08}; return g; }
    case 0x2190: { static const uint8_t g[5] = {0x08, 0x1C, 0x2A, 0x08, 0x08}; return g; }
    case 0x2191: { static const uint8_t g[5] = {0x04, 0x02, 0x7F, 0x02, 0x04}; return g; }
    case 0x2193: { static const uint8_t g[5] = {0x10, 0x20, 0x7F, 0x20, 0x10}; return g; }
    default: break;
  }
  if (cp >= '0' && cp <= '9') return digits[cp - '0'];
  uint32_t u = (cp >= 'a' && cp <= 'z') ? (cp - 32) : cp;
  if (u >= 'A' && u <= 'Z') return upper[u - 'A'];
  switch (cp) {
    case ':': { static const uint8_t c[5] = {0x00, 0x36, 0x36, 0x00, 0x00}; return c; }
    case ';': { static const uint8_t c[5] = {0x00, 0x56, 0x36, 0x00, 0x00}; return c; }
    case '-': { static const uint8_t c[5] = {0x08, 0x08, 0x08, 0x08, 0x08}; return c; }
    case '+': { static const uint8_t c[5] = {0x08, 0x08, 0x3E, 0x08, 0x08}; return c; }
    case '=': { static const uint8_t c[5] = {0x14, 0x14, 0x14, 0x14, 0x14}; return c; }
    case '!': { static const uint8_t c[5] = {0x00, 0x00, 0x5F, 0x00, 0x00}; return c; }
    case '.': { static const uint8_t c[5] = {0x00, 0x60, 0x60, 0x00, 0x00}; return c; }
    case ',': { static const uint8_t c[5] = {0x00, 0x50, 0x30, 0x00, 0x00}; return c; }
    case '/': { static const uint8_t c[5] = {0x20, 0x10, 0x08, 0x04, 0x02}; return c; }
    case '\\': { static const uint8_t c[5] = {0x02, 0x04, 0x08, 0x10, 0x20}; return c; }
    case '|': { static const uint8_t c[5] = {0x00, 0x00, 0x7F, 0x00, 0x00}; return c; }
    case '[': { static const uint8_t c[5] = {0x00, 0x7F, 0x41, 0x41, 0x00}; return c; }
    case ']': { static const uint8_t c[5] = {0x00, 0x41, 0x41, 0x7F, 0x00}; return c; }
    case '(': { static const uint8_t c[5] = {0x00, 0x1C, 0x22, 0x41, 0x00}; return c; }
    case ')': { static const uint8_t c[5] = {0x00, 0x41, 0x22, 0x1C, 0x00}; return c; }
    case '{': { static const uint8_t c[5] = {0x00, 0x08, 0x36, 0x41, 0x00}; return c; }
    case '}': { static const uint8_t c[5] = {0x00, 0x41, 0x36, 0x08, 0x00}; return c; }
    case '<': { static const uint8_t c[5] = {0x08, 0x14, 0x22, 0x41, 0x00}; return c; }
    case '>': { static const uint8_t c[5] = {0x00, 0x41, 0x22, 0x14, 0x08}; return c; }
    case '%': { static const uint8_t c[5] = {0x23, 0x13, 0x08, 0x64, 0x62}; return c; }
    case '?': { static const uint8_t c[5] = {0x02, 0x01, 0x51, 0x09, 0x06}; return c; }
    case '_': { static const uint8_t c[5] = {0x40, 0x40, 0x40, 0x40, 0x40}; return c; }
    case '*': { static const uint8_t c[5] = {0x14, 0x08, 0x3E, 0x08, 0x14}; return c; }
    case '#': { static const uint8_t c[5] = {0x14, 0x7F, 0x14, 0x7F, 0x14}; return c; }
    case '$': { static const uint8_t c[5] = {0x24, 0x2A, 0x7F, 0x2A, 0x12}; return c; }
    case '&': { static const uint8_t c[5] = {0x36, 0x49, 0x55, 0x22, 0x50}; return c; }
    case '@': { static const uint8_t c[5] = {0x32, 0x49, 0x79, 0x41, 0x3E}; return c; }
    case '"': { static const uint8_t c[5] = {0x00, 0x07, 0x00, 0x07, 0x00}; return c; }
    case '\'': { static const uint8_t c[5] = {0x00, 0x00, 0x07, 0x00, 0x00}; return c; }
    case '~': { static const uint8_t c[5] = {0x08, 0x04, 0x08, 0x10, 0x08}; return c; }
    case '^': { static const uint8_t c[5] = {0x04, 0x02, 0x01, 0x02, 0x04}; return c; }
    default: return empty;
  }
}

} // namespace utf8

struct LxDiagnostic : public std::runtime_error {
  std::string kind;
  std::string file;
  int line;
  int col;
  int span_len;
  std::string hint;
  LxDiagnostic(std::string k, std::string msg, std::string f, int l, int c,
               int slen = 1, std::string h = "")
      : std::runtime_error(std::move(msg)),
        kind(std::move(k)),
        file(std::move(f)),
        line(l),
        col(c),
        span_len(std::max(1, slen)),
        hint(std::move(h)) {}
};

static std::string get_line_text(const std::string& src, int target_line) {
  int cur = 1;
  size_t start = 0;
  for (size_t i = 0; i <= src.size(); ++i) {
    if (i == src.size() || src[i] == '\n') {
      if (cur == target_line) {
        std::string s = src.substr(start, i - start);
        if (!s.empty() && s.back() == '\r') s.pop_back();
        return s;
      }
      cur++;
      start = i + 1;
    }
  }
  return "";
}

static void print_diagnostic(const LxDiagnostic& err, const std::string& src) {
  std::cerr << "  File \"" << err.file << "\", line " << err.line << "\n";
  if (err.line > 0 && !src.empty()) {
    std::string line_txt = get_line_text(src, err.line);
    if (!line_txt.empty()) {
      std::cerr << "    " << line_txt << "\n";
      std::cerr << "    " << std::string(std::max(0, err.col - 1), ' ')
                << std::string(err.span_len, '^') << "\n";
    }
  }
  std::cerr << err.kind << ": " << err.what() << "\n";
  if (!err.hint.empty()) {
    std::cerr << "Hint: " << err.hint << "\n";
  }
}

static int edit_distance(const std::string& a, const std::string& b) {
  std::vector<std::vector<int>> dp(a.size() + 1, std::vector<int>(b.size() + 1));
  for (size_t i = 0; i <= a.size(); ++i) dp[i][0] = static_cast<int>(i);
  for (size_t j = 0; j <= b.size(); ++j) dp[0][j] = static_cast<int>(j);
  for (size_t i = 1; i <= a.size(); ++i) {
    for (size_t j = 1; j <= b.size(); ++j) {
      int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
    }
  }
  return dp[a.size()][b.size()];
}

struct LxfVec3 { double x, y, z; };
struct LxfScreenPt { double x, y, z, inv_z; };

struct LxfTexture {
  int width = 0, height = 0;
  std::vector<uint8_t> rgba;
  bool alive = false;
};

struct LxfFrameTri {
  LxfVec3 p[3];
  LxfVec3 n[3];
  double u[3], v[3];
  double r, g, b;
  int64_t tex_id;
  double roughness, metallic, emissive;
  bool allow_cull, unlit, cast_shadow;
};

struct LxfFrameLine {
  LxfVec3 p0, p1;
  double r, g, b;
};

struct FastGameFB {
  int width = 640, height = 480;
  int render_w = 640, render_h = 480;
  std::string title = "Lityx Game";
  std::vector<uint8_t> rgb;
  std::vector<float> hdr_rgb;
  std::vector<float> inv_depth;
  std::vector<float> bloom_a;
  std::vector<float> bloom_b;
  std::vector<float> shadow_map;
  std::vector<uint8_t> aa_tmp;
  double camera_x = 0.0, camera_y = 1.8, camera_z = 6.0;
  double camera_yaw = 0.0, camera_pitch = 0.0, camera_roll = 0.0;
  double camera_fov = 70.0;
  double near_clip = 0.1, far_clip = 250.0;
  bool backface_cull = true, wireframe = false;
  // LiGame 3D Ultra state
  bool in_3d_pass = false;
  bool sky_drawn_in_pass = false;
  int aa_mode = 1; // 0=off, 1=FXAA, 2=2x SSAA
  bool shadows_enabled = true;
  int shadow_res = 512;
  bool bloom_enabled = true;
  double bloom_threshold = 0.88;
  double bloom_intensity = 0.42;
  bool tonemap_enabled = true;
  int64_t bound_tex = 0;
  double mat_roughness = 0.55;
  double mat_metallic = 0.08;
  double mat_emissive = 0.0;
  std::vector<LxfTexture> textures;
  std::vector<LxfFrameTri> frame_tris;
  std::vector<LxfFrameLine> frame_lines;
  // Lighting
  double ambient_intensity = 0.30;
  double ambient_r = 0.82, ambient_g = 0.90, ambient_b = 1.0;
  double light_dx = -0.35, light_dy = 0.82, light_dz = 0.44;
  double light_r = 1.0, light_g = 0.96, light_b = 0.88;
  double light_intensity = 1.05;
  struct PointLight {
    double x, y, z, radius;
    double r, g, b, intensity;
  };
  std::vector<PointLight> point_lights;
  bool fog_enabled = false;
  double fog_start = 18.0, fog_end = 55.0;
  double fog_r = 14.0, fog_g = 18.0, fog_b = 34.0;
  int64_t sky_top_r = 12, sky_top_g = 18, sky_top_b = 42;
  int64_t sky_bot_r = 34, sky_bot_g = 52, sky_bot_b = 88;
  struct MeshTri {
    double x1, y1, z1, u1, v1;
    double x2, y2, z2, u2, v2;
    double x3, y3, z3, u3, v3;
    LxfVec3 n1, n2, n3;
    bool has_normals = false;
    int64_t r, g, b;
  };
  std::vector<std::vector<MeshTri>> meshes;
  bool initialized = false, open = false, headless = false, cursor_visible = true;
  int target_fps = 0;
  int64_t frame_count = 0, tri_count = 0;
  int64_t mouse_x = 0, mouse_y = 0;
  int64_t prev_mouse_x = 0, prev_mouse_y = 0;
  int64_t mouse_dx = 0, mouse_dy = 0;
  int64_t mouse_wheel_accum = 0, mouse_wheel_frame = 0;
  bool mouse_left = false, mouse_right = false, mouse_middle = false;
  double last_delta = 0.016, current_fps = 60.0;
  std::chrono::steady_clock::time_point start_tp, last_tp;
  std::map<std::string, bool> mock_keys, prev_mock_keys;
  std::array<bool, 256> key_state{}, prev_key_state{};
  bool first_mouse_move = true;
#ifdef _WIN32
  HWND hwnd = nullptr;
  std::vector<uint8_t> bgra;
#endif
};

static constexpr double LXF_PI = 3.14159265358979323846;
static constexpr double LXF_DEG2RAD = LXF_PI / 180.0;
static constexpr double LXF_RAD2DEG = 180.0 / LXF_PI;

static inline LxfVec3 lxf_add(LxfVec3 a, LxfVec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline LxfVec3 lxf_sub(LxfVec3 a, LxfVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline LxfVec3 lxf_scale(LxfVec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static inline LxfVec3 lxf_lerp(LxfVec3 a, LxfVec3 b, double t) {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
static inline LxfVec3 lxf_cross(LxfVec3 a, LxfVec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double lxf_dot(LxfVec3 a, LxfVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline LxfVec3 lxf_norm(LxfVec3 v) {
  double n = std::sqrt(lxf_dot(v, v));
  return n > 1e-12 ? LxfVec3{v.x / n, v.y / n, v.z / n} : LxfVec3{0.0, 1.0, 0.0};
}
static inline LxfVec3 lxf_rot(LxfVec3 p, double rx, double ry, double rz) {
  double x = rx * LXF_DEG2RAD, y = ry * LXF_DEG2RAD, z = rz * LXF_DEG2RAD;
  double c = std::cos(x), s = std::sin(x);
  p = {p.x, p.y * c - p.z * s, p.y * s + p.z * c};
  c = std::cos(y); s = std::sin(y);
  p = {p.x * c + p.z * s, p.y, -p.x * s + p.z * c};
  c = std::cos(z); s = std::sin(z);
  return {p.x * c - p.y * s, p.x * s + p.y * c, p.z};
}
static inline float lxf_srgb_to_lin(float c) { c = std::clamp(c, 0.0f, 1.0f); return c * c; }
static inline float lxf_lin_to_srgb(float c) { return std::clamp(std::sqrt(std::max(0.0f, c)), 0.0f, 1.0f); }
static inline float lxf_aces(float x) {
  x = std::max(0.0f, x);
  return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}
static inline double lxf_hash2(int ix, int iy, int seed = 0) {
  uint32_t h = static_cast<uint32_t>(ix) * 374761393u +
               static_cast<uint32_t>(iy) * 668265263u +
               static_cast<uint32_t>(seed) * 2147483647u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h = h ^ (h >> 16);
  return static_cast<double>(h & 0xFFFFFFu) / static_cast<double>(0xFFFFFFu);
}
static inline double lxf_smooth_noise(double x, double y, int period = 0, int seed = 0) {
  int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
  double fx = x - ix, fy = y - iy;
  fx = fx * fx * (3.0 - 2.0 * fx); fy = fy * fy * (3.0 - 2.0 * fy);
  int x0 = ix, x1 = ix + 1, y0 = iy, y1 = iy + 1;
  if (period > 0) {
    x0 = ((x0 % period) + period) % period; x1 = ((x1 % period) + period) % period;
    y0 = ((y0 % period) + period) % period; y1 = ((y1 % period) + period) % period;
  }
  double a = lxf_hash2(x0, y0, seed) + (lxf_hash2(x1, y0, seed) - lxf_hash2(x0, y0, seed)) * fx;
  double b = lxf_hash2(x0, y1, seed) + (lxf_hash2(x1, y1, seed) - lxf_hash2(x0, y1, seed)) * fx;
  return a + (b - a) * fy;
}
static inline double lxf_fbm_tile(double u, double v, int freq, int octs, int seed = 0) {
  double sum = 0.0, amp = 0.5, norm = 0.0;
  for (int i = 0; i < octs; ++i) {
    sum += amp * lxf_smooth_noise(u * freq, v * freq, freq, seed + i * 17);
    norm += amp; amp *= 0.5; freq *= 2;
  }
  return norm > 0.0 ? sum / norm : 0.5;
}
static inline void lxf_sample_tex_lin(const FastGameFB& g, int64_t tid, double u, double v,
                                      float& out_r, float& out_g, float& out_b) {
  if (tid <= 0 || static_cast<size_t>(tid) >= g.textures.size()) { out_r = out_g = out_b = 1.0f; return; }
  const auto& tex = g.textures[static_cast<size_t>(tid)];
  if (!tex.alive || tex.width <= 0 || tex.height <= 0 || tex.rgba.empty()) { out_r = out_g = out_b = 1.0f; return; }
  double fu = u - std::floor(u), fv = v - std::floor(v);
  double px = fu * tex.width - 0.5, py = fv * tex.height - 0.5;
  int x0 = static_cast<int>(std::floor(px)), y0 = static_cast<int>(std::floor(py));
  float tx = static_cast<float>(px - x0), ty = static_cast<float>(py - y0);
  auto wrap = [](int i, int n) { int r = i % n; return r < 0 ? r + n : r; };
  int ix0 = wrap(x0, tex.width), ix1 = wrap(x0 + 1, tex.width);
  int iy0 = wrap(y0, tex.height), iy1 = wrap(y0 + 1, tex.height);
  const uint8_t* p00 = &tex.rgba[(static_cast<size_t>(iy0) * tex.width + ix0) * 4];
  const uint8_t* p10 = &tex.rgba[(static_cast<size_t>(iy0) * tex.width + ix1) * 4];
  const uint8_t* p01 = &tex.rgba[(static_cast<size_t>(iy1) * tex.width + ix0) * 4];
  const uint8_t* p11 = &tex.rgba[(static_cast<size_t>(iy1) * tex.width + ix1) * 4];
  constexpr float inv = 1.0f / 255.0f;
  float r0 = (p00[0] * (1.0f - tx) + p10[0] * tx) * inv, r1 = (p01[0] * (1.0f - tx) + p11[0] * tx) * inv;
  float g0 = (p00[1] * (1.0f - tx) + p10[1] * tx) * inv, g1 = (p01[1] * (1.0f - tx) + p11[1] * tx) * inv;
  float b0 = (p00[2] * (1.0f - tx) + p10[2] * tx) * inv, b1 = (p01[2] * (1.0f - tx) + p11[2] * tx) * inv;
  out_r = lxf_srgb_to_lin(r0 * (1.0f - ty) + r1 * ty);
  out_g = lxf_srgb_to_lin(g0 * (1.0f - ty) + g1 * ty);
  out_b = lxf_srgb_to_lin(b0 * (1.0f - ty) + b1 * ty);
}
static inline LxfVec3 lxf_world_to_cam(const FastGameFB& g, LxfVec3 p) {
  LxfVec3 d{p.x - g.camera_x, p.y - g.camera_y, p.z - g.camera_z};
  double yaw = g.camera_yaw * LXF_DEG2RAD, pitch = g.camera_pitch * LXF_DEG2RAD;
  double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
  double vx = d.x * cy + d.z * sy, vz = -d.x * sy + d.z * cy;
  double vy = d.y * cp + vz * sp, vz2 = -d.y * sp + vz * cp;
  if (std::abs(g.camera_roll) > 1e-6) {
    double roll = g.camera_roll * LXF_DEG2RAD, cr = std::cos(roll), sr = std::sin(roll);
    return {vx * cr + vy * sr, -vx * sr + vy * cr, -vz2};
  }
  return {vx, vy, -vz2};
}
static inline void lxf_cam_basis(const FastGameFB& g, LxfVec3& fwd, LxfVec3& right, LxfVec3& up) {
  double yaw = g.camera_yaw * LXF_DEG2RAD, pitch = g.camera_pitch * LXF_DEG2RAD;
  double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
  fwd = {sy * cp, sp, -cy * cp};
  right = {cy, 0.0, sy};
  up = lxf_norm(lxf_cross(right, fwd));
}
static inline bool lxf_proj_dim(const FastGameFB& g, LxfVec3 p, int vw, int vh, LxfScreenPt& out) {
  if (p.z < g.near_clip * 0.5) return false;
  double fov = std::clamp(g.camera_fov, 20.0, 130.0);
  double focal = (static_cast<double>(vh) * 0.5) / std::tan(fov * 0.5 * LXF_DEG2RAD);
  double iz = 1.0 / p.z;
  out.x = static_cast<double>(vw) * 0.5 + (p.x * focal * iz);
  out.y = static_cast<double>(vh) * 0.5 - (p.y * focal * iz);
  out.z = p.z; out.inv_z = iz;
  return std::isfinite(out.x) && std::isfinite(out.y) &&
         std::abs(out.x) <= 10000000.0 && std::abs(out.y) <= 10000000.0;
}
static inline bool lxf_proj(const FastGameFB& g, LxfVec3 p, LxfScreenPt& out) {
  return lxf_proj_dim(g, p, g.width, g.height, out);
}
static inline void lxf_put_hdr_depth_px(FastGameFB& g, int x, int y, float iz, float hr, float hg, float hb) {
  if (x < 0 || y < 0 || x >= g.render_w || y >= g.render_h) return;
  size_t idx = static_cast<size_t>(y) * g.render_w + x;
  if (iz <= g.inv_depth[idx]) return;
  g.inv_depth[idx] = iz;
  size_t ci = idx * 3;
  g.hdr_rgb[ci] = hr; g.hdr_rgb[ci + 1] = hg; g.hdr_rgb[ci + 2] = hb;
}
static inline void lxf_draw_line_hdr_depth(FastGameFB& g, const LxfScreenPt& a, const LxfScreenPt& b,
                                           float hr, float hg, float hb) {
  double dx = b.x - a.x, dy = b.y - a.y, sf = std::max(std::abs(dx), std::abs(dy));
  if (sf < 1.0) { lxf_put_hdr_depth_px(g, int(a.x), int(a.y), float(a.inv_z), hr, hg, hb); return; }
  int steps = std::min<int>(int(std::ceil(sf)), std::max(g.render_w, g.render_h) * 2);
  double inv_s = 1.0 / double(steps);
  for (int i = 0; i <= steps; ++i) {
    double t = i * inv_s;
    lxf_put_hdr_depth_px(g, int(std::lround(a.x + dx * t)), int(std::lround(a.y + dy * t)),
                         float(a.inv_z + (b.inv_z - a.inv_z) * t + 2e-4), hr, hg, hb);
  }
}
struct LxfClipVert { LxfVec3 cam, world, normal; double u, v; };
static inline int lxf_clip_near_full(const LxfClipVert* in_pts, int in_n, double near_z, LxfClipVert* out_pts) {
  auto lv = [](const LxfClipVert& a, const LxfClipVert& b, double t) -> LxfClipVert {
    return {lxf_lerp(a.cam, b.cam, t), lxf_lerp(a.world, b.world, t), lxf_lerp(a.normal, b.normal, t),
            a.u + (b.u - a.u) * t, a.v + (b.v - a.v) * t};
  };
  int out_n = 0;
  for (int i = 0; i < in_n; ++i) {
    const auto& cur = in_pts[i]; const auto& prv = in_pts[(i + in_n - 1) % in_n];
    bool ci = cur.cam.z >= near_z, pi = prv.cam.z >= near_z;
    if (ci) {
      if (!pi) { double den = cur.cam.z - prv.cam.z; out_pts[out_n++] = lv(prv, cur, std::abs(den) > 1e-9 ? (near_z - prv.cam.z) / den : 0.0); }
      out_pts[out_n++] = cur;
    } else if (pi) {
      double den = cur.cam.z - prv.cam.z; out_pts[out_n++] = lv(prv, cur, std::abs(den) > 1e-9 ? (near_z - prv.cam.z) / den : 0.0);
    }
  }
  return out_n;
}
struct LxfShadowFrame {
  bool active = false;
  int res = 512;
  LxfVec3 center{0, 0, 0}, right{1, 0, 0}, up{0, 1, 0}, ldir{0, 1, 0};
  double half_extent = 28.0, depth_min = -48.0, depth_max = 48.0;
  void project(LxfVec3 wp, double& sx, double& sy, double& sz) const {
    LxfVec3 d{wp.x - center.x, wp.y - center.y, wp.z - center.z};
    sx = (lxf_dot(d, right) / half_extent * 0.5 + 0.5) * res;
    sy = (lxf_dot(d, up) / half_extent * 0.5 + 0.5) * res;
    sz = (depth_max - lxf_dot(d, ldir)) / (depth_max - depth_min);
  }
  float sample_pcf(const std::vector<float>& smap, LxfVec3 wp, double ndl) const {
    if (!active || smap.empty()) return 1.0f;
    double sx, sy, sz; project(wp, sx, sy, sz);
    if (sz < 0.0 || sz > 1.0) return 1.0f;
    int ix = int(std::floor(sx)), iy = int(std::floor(sy));
    if (ix < 1 || iy < 1 || ix >= res - 1 || iy >= res - 1) return 1.0f;
    float bias = float(0.0045 + 0.009 * (1.0 - std::clamp(ndl, 0.0, 1.0)));
    float cur = float(sz) - bias;
    int lit = 0;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
        if (cur <= smap[(iy + dy) * res + ix + dx]) lit++;
    return float(lit) / 9.0f;
  }
};
static inline void lxf_raster_shadow_tri(std::vector<float>& smap, const LxfShadowFrame& sf,
                                         LxfVec3 w0, LxfVec3 w1, LxfVec3 w2) {
  double x0, y0, z0, x1, y1, z1, x2, y2, z2;
  sf.project(w0, x0, y0, z0); sf.project(w1, x1, y1, z1); sf.project(w2, x2, y2, z2);
  double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
  if (std::abs(area) < 1e-4) return;
  int minx = std::max(0, int(std::floor(std::min({x0, x1, x2}))));
  int maxx = std::min(sf.res - 1, int(std::ceil(std::max({x0, x1, x2}))));
  int miny = std::max(0, int(std::floor(std::min({y0, y1, y2}))));
  int maxy = std::min(sf.res - 1, int(std::ceil(std::max({y0, y1, y2}))));
  if (minx > maxx || miny > maxy) return;
  double ia = 1.0 / area, dx0 = (y1 - y2) * ia, dy0 = (x2 - x1) * ia, dx1 = (y2 - y0) * ia, dy1 = (x0 - x2) * ia;
  double sx = minx + 0.5, sy = miny + 0.5;
  double rw0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * ia;
  double rw1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * ia;
  for (int y = miny; y <= maxy; ++y) {
    double bw0 = rw0, bw1 = rw1; size_t ro = size_t(y) * sf.res;
    for (int x = minx; x <= maxx; ++x) {
      double bw2 = 1.0 - bw0 - bw1;
      if (bw0 >= -1e-5 && bw1 >= -1e-5 && bw2 >= -1e-5) {
        float dz = float(bw0 * z0 + bw1 * z1 + bw2 * z2);
        if (dz >= 0.0f && dz < smap[ro + x]) smap[ro + x] = dz;
      }
      bw0 += dx0; bw1 += dx1;
    }
    rw0 += dy0; rw1 += dy1;
  }
}
static inline void lxf_raster_tri_hdr(FastGameFB& g, const LxfClipVert& v0, const LxfClipVert& v1, const LxfClipVert& v2,
                                      const LxfScreenPt& a, const LxfScreenPt& b, const LxfScreenPt& c,
                                      const LxfFrameTri& tri, const LxfShadowFrame& sf) {
  if (g.wireframe) {
    float hr = lxf_srgb_to_lin(float(tri.r / 255.0)), hg = lxf_srgb_to_lin(float(tri.g / 255.0)), hb = lxf_srgb_to_lin(float(tri.b / 255.0));
    lxf_draw_line_hdr_depth(g, a, b, hr, hg, hb);
    lxf_draw_line_hdr_depth(g, b, c, hr, hg, hb);
    lxf_draw_line_hdr_depth(g, c, a, hr, hg, hb);
    g.tri_count++; return;
  }
  double area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  if (std::abs(area) < 1e-6) return;
  int minx = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
  int maxx = std::min(g.render_w - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
  int miny = std::max(0, int(std::floor(std::min({a.y, b.y, c.y}))));
  int maxy = std::min(g.render_h - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
  if (minx > maxx || miny > maxy) return;
  double ia = 1.0 / area, dx0 = (b.y - c.y) * ia, dy0 = (c.x - b.x) * ia, dx1 = (c.y - a.y) * ia, dy1 = (a.x - c.x) * ia;
  double sx = minx + 0.5, sy = miny + 0.5;
  double rw0 = ((b.x - sx) * (c.y - sy) - (b.y - sy) * (c.x - sx)) * ia;
  double rw1 = ((c.x - sx) * (a.y - sy) - (c.y - sy) * (a.x - sx)) * ia;
  double iz0 = a.inv_z, iz1 = b.inv_z, iz2 = c.inv_z;
  double min_iz = g.far_clip > 0.0 ? (1.0 / g.far_clip) : 0.0;
  double u0z = v0.u * iz0, u1z = v1.u * iz1, u2z = v2.u * iz2;
  double v0z = v0.v * iz0, v1z = v1.v * iz1, v2z = v2.v * iz2;
  double wx0z = v0.world.x * iz0, wx1z = v1.world.x * iz1, wx2z = v2.world.x * iz2;
  double wy0z = v0.world.y * iz0, wy1z = v1.world.y * iz1, wy2z = v2.world.y * iz2;
  double wz0z = v0.world.z * iz0, wz1z = v1.world.z * iz1, wz2z = v2.world.z * iz2;
  double nx0z = v0.normal.x * iz0, nx1z = v1.normal.x * iz1, nx2z = v2.normal.x * iz2;
  double ny0z = v0.normal.y * iz0, ny1z = v1.normal.y * iz1, ny2z = v2.normal.y * iz2;
  double nz0z = v0.normal.z * iz0, nz1z = v1.normal.z * iz1, nz2z = v2.normal.z * iz2;
  float br = lxf_srgb_to_lin(float(tri.r / 255.0)), bg = lxf_srgb_to_lin(float(tri.g / 255.0)), bb = lxf_srgb_to_lin(float(tri.b / 255.0));
  float flr = lxf_srgb_to_lin(float(g.fog_r / 255.0)), flg = lxf_srgb_to_lin(float(g.fog_g / 255.0)), flb = lxf_srgb_to_lin(float(g.fog_b / 255.0));
  bool use_fog = g.fog_enabled && (g.fog_end - g.fog_start > 1e-5);
  double fog_inv = use_fog ? 1.0 / (g.fog_end - g.fog_start) : 0.0;
  float sar = float(g.ambient_intensity * g.ambient_r), sag = float(g.ambient_intensity * g.ambient_g), sab = float(g.ambient_intensity * g.ambient_b);
  float gar = sar * 0.38f + 0.02f, gag = sag * 0.34f + 0.02f, gab = sab * 0.30f + 0.03f;
  LxfVec3 ldir = lxf_norm({g.light_dx, g.light_dy, g.light_dz});
  float slr = float(g.light_r * g.light_intensity), slg = float(g.light_g * g.light_intensity), slb = float(g.light_b * g.light_intensity);
  float rough = float(std::clamp(tri.roughness, 0.05, 1.0)), metal = float(std::clamp(tri.metallic, 0.0, 1.0)), emiss = float(std::max(0.0, tri.emissive));
  float sp_pow = 8.0f + (1.0f - rough) * (1.0f - rough) * 120.0f;
  float sp_str = (0.14f + 0.72f * (1.0f - rough)) * (0.45f + 0.95f * metal);
  bool has_tex = (tri.tex_id > 0 && size_t(tri.tex_id) < g.textures.size() && g.textures[size_t(tri.tex_id)].alive);

  for (int y = miny; y <= maxy; ++y) {
    double w0 = rw0, w1 = rw1; size_t ro = size_t(y) * g.render_w;
    for (int x = minx; x <= maxx; ++x) {
      double w2 = 1.0 - w0 - w1;
      if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) {
        float iz = float(w0 * iz0 + w1 * iz1 + w2 * iz2);
        if (iz > 1e-6f && iz >= min_iz) {
          size_t idx = ro + x;
          if (iz > g.inv_depth[idx]) {
            g.inv_depth[idx] = iz;
            double z = 1.0 / double(iz);
            double u = (w0 * u0z + w1 * u1z + w2 * u2z) * z;
            double v = (w0 * v0z + w1 * v1z + w2 * v2z) * z;
            float ar_c = br, ag_c = bg, ab_c = bb, mr = rough;
            if (has_tex) {
              float tr, tg, tb; lxf_sample_tex_lin(g, tri.tex_id, u, v, tr, tg, tb);
              ar_c *= tr; ag_c *= tg; ab_c *= tb;
            } else if (!tri.unlit) {
              double lu = u - std::floor(u), lv = v - std::floor(v);
              double ed = std::min({lu, 1.0 - lu, lv, 1.0 - lv});
              double bev = ed < 0.045 ? (0.88 + 0.12 * (ed / 0.045)) : 1.0;
              double grn = 0.94 + 0.11 * std::sin(u * 25.1327 + v * 12.566) * std::cos(v * 31.4159 - u * 6.283);
              float d = float(bev * grn);
              ar_c *= d; ag_c *= d; ab_c *= d;
              mr = std::clamp(rough + float((1.0 - grn) * 0.15), 0.05f, 1.0f);
            }
            float out_r, out_g, out_b;
            if (tri.unlit) {
              float bst = 1.0f + emiss * 2.2f;
              out_r = ar_c * bst; out_g = ag_c * bst; out_b = ab_c * bst;
            } else {
              LxfVec3 wp{(w0 * wx0z + w1 * wx1z + w2 * wx2z) * z, (w0 * wy0z + w1 * wy1z + w2 * wy2z) * z, (w0 * wz0z + w1 * wz1z + w2 * wz2z) * z};
              LxfVec3 n = lxf_norm({(w0 * nx0z + w1 * nx1z + w2 * nx2z) * z, (w0 * ny0z + w1 * ny1z + w2 * ny2z) * z, (w0 * nz0z + w1 * nz1z + w2 * nz2z) * z});
              LxfVec3 vd = lxf_norm({g.camera_x - wp.x, g.camera_y - wp.y, g.camera_z - wp.z});
              float hemi = float(0.5 + 0.5 * n.y);
              float ds = 1.0f - 0.58f * metal;
              out_r = ar_c * (gar + (sar - gar) * hemi) * ds;
              out_g = ag_c * (gag + (sag - gag) * hemi) * ds;
              out_b = ab_c * (gab + (sab - gab) * hemi) * ds;
              double ndl = std::max(0.0, lxf_dot(n, ldir));
              if (ndl > 0.0) {
                float sh = sf.sample_pcf(g.shadow_map, wp, ndl);
                float df = float(ndl) * sh * ds;
                out_r += ar_c * df * slr; out_g += ag_c * df * slg; out_b += ab_c * df * slb;
                LxfVec3 hv = lxf_norm(lxf_add(ldir, vd));
                float sp = std::pow(float(std::max(0.0, lxf_dot(n, hv))), sp_pow * (1.0f - 0.25f * mr)) * sp_str * sh;
                out_r += sp * ((1.0f - metal) + metal * ar_c) * slr;
                out_g += sp * ((1.0f - metal) + metal * ag_c) * slg;
                out_b += sp * ((1.0f - metal) + metal * ab_c) * slb;
              }
              for (const auto& pl : g.point_lights) {
                if (pl.radius <= 0.001) continue;
                LxfVec3 tol{pl.x - wp.x, pl.y - wp.y, pl.z - wp.z};
                double d2 = lxf_dot(tol, tol);
                if (d2 >= pl.radius * pl.radius) continue;
                double dist = std::sqrt(d2);
                float att = float(1.0 - dist / pl.radius); att = att * att * float(pl.intensity);
                LxfVec3 l = dist > 1e-6 ? lxf_scale(tol, 1.0 / dist) : LxfVec3{0, 1, 0};
                float pndl = float(std::max(0.0, lxf_dot(n, l)));
                float pc = (0.12f + 0.88f * pndl) * att * ds;
                out_r += ar_c * pc * float(pl.r); out_g += ag_c * pc * float(pl.g); out_b += ab_c * pc * float(pl.b);
                if (pndl > 0.0f) {
                  LxfVec3 phv = lxf_norm(lxf_add(l, vd));
                  float psp = std::pow(float(std::max(0.0, lxf_dot(n, phv))), 28.0f) * att * sp_str * 0.6f;
                  out_r += psp * float(pl.r); out_g += psp * float(pl.g); out_b += psp * float(pl.b);
                }
              }
              float ndv = float(std::max(0.0, lxf_dot(n, vd)));
              float fres = std::pow(1.0f - ndv, 3.0f) * (0.12f + 0.25f * metal + 0.14f * (1.0f - rough));
              out_r += fres * sar * 0.85f; out_g += fres * sag * 0.95f; out_b += fres * sab * 1.15f;
              if (emiss > 0.001f) { float eb = emiss * 2.4f; out_r += ar_c * eb; out_g += ag_c * eb; out_b += ab_c * eb; }
            }
            if (use_fog) {
              float f = float(std::clamp((z - g.fog_start) * fog_inv, 0.0, 1.0));
              f = f * f * (3.0f - 2.0f * f);
              out_r += (flr - out_r) * f; out_g += (flg - out_g) * f; out_b += (flb - out_b) * f;
            }
            size_t ci = idx * 3;
            g.hdr_rgb[ci] = out_r; g.hdr_rgb[ci + 1] = out_g; g.hdr_rgb[ci + 2] = out_b;
          }
        }
      }
      w0 += dx0; w1 += dx1;
    }
    rw0 += dy0; rw1 += dy1;
  }
  g.tri_count++;
}
static inline void lxf_apply_bloom(FastGameFB& g) {
  if (!g.bloom_enabled || g.bloom_intensity <= 0.001) return;
  int rw = g.render_w, rh = g.render_h, bw = std::max(1, rw / 4), bh = std::max(1, rh / 4);
  size_t bpx = size_t(bw) * bh;
  if (g.bloom_a.size() != bpx * 3) g.bloom_a.assign(bpx * 3, 0.0f);
  if (g.bloom_b.size() != bpx * 3) g.bloom_b.assign(bpx * 3, 0.0f);
  float thr = float(std::max(0.05, g.bloom_threshold)), knee = thr * 0.45f;
  for (int y = 0; y < bh; ++y) {
    int sy0 = y * 4, sy1 = std::min(rh, sy0 + 4);
    for (int x = 0; x < bw; ++x) {
      int sx0 = x * 4, sx1 = std::min(rw, sx0 + 4), cnt = 0;
      float sr = 0, sg = 0, sb = 0;
      for (int sy = sy0; sy < sy1; sy += 2) {
        size_t ro = size_t(sy) * rw * 3;
        for (int sx = sx0; sx < sx1; sx += 2) {
          size_t ci = ro + sx * 3;
          float rr = g.hdr_rgb[ci], gg = g.hdr_rgb[ci + 1], bb = g.hdr_rgb[ci + 2];
          if (std::isfinite(rr) && std::isfinite(gg) && std::isfinite(bb)) {
            sr += std::max(0.0f, rr); sg += std::max(0.0f, gg); sb += std::max(0.0f, bb); cnt++;
          }
        }
      }
      if (cnt > 0) { float iv = 1.0f / cnt; sr *= iv; sg *= iv; sb *= iv; }
      float lum = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb, wt = 0.0f;
      if (lum > thr + knee) wt = (lum - thr) / std::max(lum, 1e-4f);
      else if (lum > thr - knee) { float d = lum - (thr - knee); wt = (d * d) / std::max(4.0f * knee, 1e-4f) / std::max(lum, 1e-4f); }
      wt = std::min(wt, 1.5f);
      size_t bi = (size_t(y) * bw + x) * 3;
      g.bloom_a[bi] = sr * wt; g.bloom_a[bi + 1] = sg * wt; g.bloom_a[bi + 2] = sb * wt;
    }
  }
  constexpr float kW[4] = {0.266f, 0.215f, 0.114f, 0.038f};
  for (int pass = 0; pass < 2; ++pass) {
    for (int y = 0; y < bh; ++y) {
      size_t row = size_t(y) * bw;
      for (int x = 0; x < bw; ++x) {
        size_t ci = (row + x) * 3;
        float ar = g.bloom_a[ci] * kW[0], ag = g.bloom_a[ci + 1] * kW[0], ab = g.bloom_a[ci + 2] * kW[0];
        for (int k = 1; k <= 3; ++k) {
          size_t i0 = (row + std::max(0, x - k)) * 3, i1 = (row + std::min(bw - 1, x + k)) * 3;
          ar += (g.bloom_a[i0] + g.bloom_a[i1]) * kW[k]; ag += (g.bloom_a[i0 + 1] + g.bloom_a[i1 + 1]) * kW[k]; ab += (g.bloom_a[i0 + 2] + g.bloom_a[i1 + 2]) * kW[k];
        }
        g.bloom_b[ci] = ar; g.bloom_b[ci + 1] = ag; g.bloom_b[ci + 2] = ab;
      }
    }
    for (int y = 0; y < bh; ++y) {
      size_t row = size_t(y) * bw;
      for (int x = 0; x < bw; ++x) {
        size_t ci = (row + x) * 3;
        float ar = g.bloom_b[ci] * kW[0], ag = g.bloom_b[ci + 1] * kW[0], ab = g.bloom_b[ci + 2] * kW[0];
        for (int k = 1; k <= 3; ++k) {
          size_t i0 = (size_t(std::max(0, y - k)) * bw + x) * 3, i1 = (size_t(std::min(bh - 1, y + k)) * bw + x) * 3;
          ar += (g.bloom_b[i0] + g.bloom_b[i1]) * kW[k]; ag += (g.bloom_b[i0 + 1] + g.bloom_b[i1 + 1]) * kW[k]; ab += (g.bloom_b[i0 + 2] + g.bloom_b[i1 + 2]) * kW[k];
        }
        g.bloom_a[ci] = ar; g.bloom_a[ci + 1] = ag; g.bloom_a[ci + 2] = ab;
      }
    }
  }
  float inten = float(g.bloom_intensity), sx_s = float(bw) / rw, sy_s = float(bh) / rh;
  for (int y = 0; y < rh; ++y) {
    float fy = std::clamp((y + 0.5f) * sy_s - 0.5f, 0.0f, float(bh - 1));
    int y0 = int(fy), y1 = std::min(bh - 1, y0 + 1); float ty = fy - y0;
    size_t dr = size_t(y) * rw * 3, br0 = size_t(y0) * bw * 3, br1 = size_t(y1) * bw * 3;
    for (int x = 0; x < rw; ++x) {
      float fx = std::clamp((x + 0.5f) * sx_s - 0.5f, 0.0f, float(bw - 1));
      int x0 = int(fx), x1 = std::min(bw - 1, x0 + 1); float tx = fx - x0;
      size_t i00 = br0 + x0 * 3, i10 = br0 + x1 * 3, i01 = br1 + x0 * 3, i11 = br1 + x1 * 3, di = dr + x * 3;
      for (int c = 0; c < 3; ++c) {
        float v0 = g.bloom_a[i00 + c] + (g.bloom_a[i10 + c] - g.bloom_a[i00 + c]) * tx;
        float v1 = g.bloom_a[i01 + c] + (g.bloom_a[i11 + c] - g.bloom_a[i01 + c]) * tx;
        g.hdr_rgb[di + c] += (v0 + (v1 - v0) * ty) * inten;
      }
    }
  }
}
static inline void lxf_apply_fxaa(FastGameFB& g) {
  int w = g.width, h = g.height;
  if (w < 4 || h < 4) return;
  size_t sz = size_t(w) * h * 3;
  if (g.aa_tmp.size() != sz) g.aa_tmp.resize(sz);
  std::memcpy(g.aa_tmp.data(), g.rgb.data(), sz);
  auto lum = [&](int x, int y) { size_t i = (size_t(y) * w + x) * 3; return 0.299f * g.aa_tmp[i] + 0.587f * g.aa_tmp[i + 1] + 0.114f * g.aa_tmp[i + 2]; };
  for (int y = 1; y < h - 1; ++y) {
    for (int x = 1; x < w - 1; ++x) {
      float lM = lum(x, y), lN = lum(x, y - 1), lS = lum(x, y + 1), lW = lum(x - 1, y), lE = lum(x + 1, y);
      float lMin = std::min({lM, lN, lS, lW, lE}), lMax = std::max({lM, lN, lS, lW, lE}), rng = lMax - lMin;
      if (rng < std::max(10.0f, lMax * 0.08f)) continue;
      float lNW = lum(x - 1, y - 1), lNE = lum(x + 1, y - 1), lSW = lum(x - 1, y + 1), lSE = lum(x + 1, y + 1);
      float eH = std::abs(-2 * lW + lNW + lSW) + 2 * std::abs(-2 * lM + lN + lS) + std::abs(-2 * lE + lNE + lSE);
      float eV = std::abs(-2 * lN + lNW + lNE) + 2 * std::abs(-2 * lM + lW + lE) + std::abs(-2 * lS + lSW + lSE);
      bool horz = eH >= eV;
      float sp = std::clamp(std::abs((lN + lS + lW + lE) * 0.25f - lM) / std::max(rng, 1.0f), 0.0f, 1.0f);
      float bl = sp * sp * (3.0f - 2.0f * sp) * 0.65f, inv = 1.0f - bl;
      bool pick0 = horz ? (std::abs(lN - lM) >= std::abs(lS - lM)) : (std::abs(lW - lM) >= std::abs(lE - lM));
      int px = horz ? x : (pick0 ? x - 1 : x + 1), py = horz ? (pick0 ? y - 1 : y + 1) : y;
      size_t iM = (size_t(y) * w + x) * 3, iP = (size_t(py) * w + px) * 3;
      for (int c = 0; c < 3; ++c) g.rgb[iM + c] = uint8_t(std::clamp(g.aa_tmp[iM + c] * inv + g.aa_tmp[iP + c] * bl, 0.0f, 255.0f));
    }
  }
}
static inline void lxf_flush_3d(FastGameFB& g) {
  if (!g.initialized || !g.in_3d_pass) return;
  g.in_3d_pass = false;
  int ss = (g.aa_mode == 2) ? 2 : 1;
  g.render_w = g.width * ss; g.render_h = g.height * ss;
  size_t rpx = size_t(g.render_w) * g.render_h;
  if (g.hdr_rgb.size() != rpx * 3) g.hdr_rgb.resize(rpx * 3);
  if (g.inv_depth.size() != rpx) g.inv_depth.resize(rpx);
  std::fill(g.inv_depth.begin(), g.inv_depth.end(), 0.0f);
  for (int y = 0; y < g.height; ++y) {
    for (int x = 0; x < g.width; ++x) {
      size_t si = (size_t(y) * g.width + x) * 3;
      float lr = lxf_srgb_to_lin(g.rgb[si] / 255.0f), lg = lxf_srgb_to_lin(g.rgb[si + 1] / 255.0f), lb = lxf_srgb_to_lin(g.rgb[si + 2] / 255.0f);
      if (ss == 1) { g.hdr_rgb[si] = lr; g.hdr_rgb[si + 1] = lg; g.hdr_rgb[si + 2] = lb; }
      else {
        for (int sy = 0; sy < ss; ++sy) for (int sx = 0; sx < ss; ++sx) {
          size_t di = (size_t(y * ss + sy) * g.render_w + x * ss + sx) * 3;
          g.hdr_rgb[di] = lr; g.hdr_rgb[di + 1] = lg; g.hdr_rgb[di + 2] = lb;
        }
      }
    }
  }
  if (g.sky_drawn_in_pass && g.light_intensity > 0.05) {
    LxfVec3 ldir = lxf_norm({g.light_dx, g.light_dy, g.light_dz});
    LxfVec3 sc = lxf_world_to_cam(g, {g.camera_x + ldir.x * 120, g.camera_y + ldir.y * 120, g.camera_z + ldir.z * 120});
    LxfScreenPt sp{};
    if (sc.z > 1.0 && lxf_proj_dim(g, sc, g.render_w, g.render_h, sp)) {
      float rad = float(g.render_h) * 0.16f;
      if (rad >= 1.0f) {
      float ir2 = 1.0f / (rad * rad);
      for (int y = std::max(0, int(sp.y - rad)); y <= std::min(g.render_h - 1, int(sp.y + rad)); ++y)
        for (int x = std::max(0, int(sp.x - rad)); x <= std::min(g.render_w - 1, int(sp.x + rad)); ++x) {
          float dx = float(x - sp.x), dy = float(y - sp.y), d2 = (dx * dx + dy * dy) * ir2;
          if (d2 >= 1.0f) continue;
          float add = std::pow(1.0f - d2, 4.0f) * 0.85f + (d2 < 0.022f ? (1.0f - d2 / 0.022f) * 2.4f : 0.0f);
          size_t di = (size_t(y) * g.render_w + x) * 3;
          g.hdr_rgb[di] += add * float(g.light_r); g.hdr_rgb[di + 1] += add * float(g.light_g); g.hdr_rgb[di + 2] += add * float(g.light_b);
        }
      }
    }
  }
  g.sky_drawn_in_pass = false;
  LxfShadowFrame sf{};
  if (g.shadows_enabled && !g.wireframe && !g.frame_tris.empty()) {
    sf.res = std::clamp(g.shadow_res, 128, 1024);
    sf.ldir = lxf_norm({g.light_dx, g.light_dy, g.light_dz});
    sf.right = std::abs(sf.ldir.y) < 0.99 ? lxf_norm(lxf_cross({0, 1, 0}, sf.ldir)) : lxf_norm(lxf_cross({0, 0, 1}, sf.ldir));
    sf.up = lxf_norm(lxf_cross(sf.ldir, sf.right));
    LxfVec3 fwd, rgt, up; lxf_cam_basis(g, fwd, rgt, up);
    sf.center = {g.camera_x + fwd.x * 14.0, g.camera_y * 0.25, g.camera_z + fwd.z * 14.0};
    sf.half_extent = 28.0; sf.depth_min = -48.0; sf.depth_max = 48.0; sf.active = true;
    size_t spx = size_t(sf.res) * sf.res;
    if (g.shadow_map.size() != spx) g.shadow_map.assign(spx, 1.0f);
    else std::fill(g.shadow_map.begin(), g.shadow_map.end(), 1.0f);
    for (const auto& t : g.frame_tris) if (t.cast_shadow && !t.unlit) lxf_raster_shadow_tri(g.shadow_map, sf, t.p[0], t.p[1], t.p[2]);
  }
  g.tri_count = 0;
  for (const auto& t : g.frame_tris) {
    LxfVec3 fn = lxf_norm(lxf_cross(lxf_sub(t.p[1], t.p[0]), lxf_sub(t.p[2], t.p[0])));
    double facing = lxf_dot(fn, {g.camera_x - t.p[0].x, g.camera_y - t.p[0].y, g.camera_z - t.p[0].z});
    if (t.allow_cull && g.backface_cull && !g.wireframe && facing <= 0.0) continue;
    LxfVec3 n0 = t.n[0], n1 = t.n[1], n2 = t.n[2];
    if (!t.allow_cull && facing < 0.0) { n0 = lxf_scale(n0, -1); n1 = lxf_scale(n1, -1); n2 = lxf_scale(n2, -1); }
    LxfClipVert vin[3] = {{lxf_world_to_cam(g, t.p[0]), t.p[0], n0, t.u[0], t.v[0]},
                          {lxf_world_to_cam(g, t.p[1]), t.p[1], n1, t.u[1], t.v[1]},
                          {lxf_world_to_cam(g, t.p[2]), t.p[2], n2, t.u[2], t.v[2]}};
    if (vin[0].cam.z < g.near_clip && vin[1].cam.z < g.near_clip && vin[2].cam.z < g.near_clip) continue;
    if (vin[0].cam.z > g.far_clip && vin[1].cam.z > g.far_clip && vin[2].cam.z > g.far_clip) continue;
    LxfClipVert clp[6]; int n = lxf_clip_near_full(vin, 3, g.near_clip, clp);
    if (n < 3) continue;
    LxfScreenPt sp[6]; bool ok = true;
    for (int i = 0; i < n; ++i) if (!lxf_proj_dim(g, clp[i].cam, g.render_w, g.render_h, sp[i])) { ok = false; break; }
    if (!ok) continue;
    for (int i = 1; i + 1 < n; ++i) lxf_raster_tri_hdr(g, clp[0], clp[i], clp[i + 1], sp[0], sp[i], sp[i + 1], t, sf);
  }
  for (const auto& ln : g.frame_lines) {
    LxfVec3 ca = lxf_world_to_cam(g, ln.p0), cb = lxf_world_to_cam(g, ln.p1);
    if (ca.z < g.near_clip && cb.z < g.near_clip) continue;
    if (ca.z > g.far_clip && cb.z > g.far_clip) continue;
    if (ca.z < g.near_clip) ca = lxf_lerp(ca, cb, (g.near_clip - ca.z) / (cb.z - ca.z));
    else if (cb.z < g.near_clip) cb = lxf_lerp(cb, ca, (g.near_clip - cb.z) / (ca.z - cb.z));
    LxfScreenPt pa{}, pb{};
    if (!lxf_proj_dim(g, ca, g.render_w, g.render_h, pa) || !lxf_proj_dim(g, cb, g.render_w, g.render_h, pb)) continue;
    float hr = lxf_srgb_to_lin(float(ln.r / 255.0)) * 1.15f, hg = lxf_srgb_to_lin(float(ln.g / 255.0)) * 1.15f, hb = lxf_srgb_to_lin(float(ln.b / 255.0)) * 1.15f;
    if (g.fog_enabled && g.fog_end - g.fog_start > 1e-5) {
      float f = float(std::clamp(((ca.z + cb.z) * 0.5 - g.fog_start) / (g.fog_end - g.fog_start), 0.0, 1.0));
      hr += (lxf_srgb_to_lin(float(g.fog_r / 255.0)) - hr) * f;
      hg += (lxf_srgb_to_lin(float(g.fog_g / 255.0)) - hg) * f;
      hb += (lxf_srgb_to_lin(float(g.fog_b / 255.0)) - hb) * f;
    }
    lxf_draw_line_hdr_depth(g, pa, pb, hr, hg, hb);
  }
  lxf_apply_bloom(g);
  float iw = g.width > 1 ? 1.0f / g.width : 0.0f, ih = g.height > 1 ? 1.0f / g.height : 0.0f;
  for (int y = 0; y < g.height; ++y) {
    float vy = (y + 0.5f) * ih * 2.0f - 1.0f;
    for (int x = 0; x < g.width; ++x) {
      float lr, lg, lb;
      if (ss == 1) {
        size_t si = (size_t(y) * g.width + x) * 3;
        lr = g.hdr_rgb[si]; lg = g.hdr_rgb[si + 1]; lb = g.hdr_rgb[si + 2];
      } else {
        size_t r0 = (size_t(y * 2) * g.render_w + x * 2) * 3, r1 = (size_t(y * 2 + 1) * g.render_w + x * 2) * 3;
        lr = (g.hdr_rgb[r0] + g.hdr_rgb[r0 + 3] + g.hdr_rgb[r1] + g.hdr_rgb[r1 + 3]) * 0.25f;
        lg = (g.hdr_rgb[r0 + 1] + g.hdr_rgb[r0 + 4] + g.hdr_rgb[r1 + 1] + g.hdr_rgb[r1 + 4]) * 0.25f;
        lb = (g.hdr_rgb[r0 + 2] + g.hdr_rgb[r0 + 5] + g.hdr_rgb[r1 + 2] + g.hdr_rgb[r1 + 5]) * 0.25f;
      }
      if (!std::isfinite(lr)) lr = 0.0f;
      if (!std::isfinite(lg)) lg = 0.0f;
      if (!std::isfinite(lb)) lb = 0.0f;
      if (g.tonemap_enabled) {
        float vx = (x + 0.5f) * iw * 2.0f - 1.0f;
        float vig = 1.0f - 0.13f * std::clamp(vx * vx + vy * vy, 0.0f, 1.5f);
        lr = lxf_aces(lr * 1.12f) * vig; lg = lxf_aces(lg * 1.12f) * vig; lb = lxf_aces(lb * 1.12f) * vig;
      }
      size_t di = (size_t(y) * g.width + x) * 3;
      g.rgb[di] = uint8_t(std::clamp(lxf_lin_to_srgb(lr) * 255.0f + 0.5f, 0.0f, 255.0f));
      g.rgb[di + 1] = uint8_t(std::clamp(lxf_lin_to_srgb(lg) * 255.0f + 0.5f, 0.0f, 255.0f));
      g.rgb[di + 2] = uint8_t(std::clamp(lxf_lin_to_srgb(lb) * 255.0f + 0.5f, 0.0f, 255.0f));
    }
  }
  if (g.aa_mode == 1) lxf_apply_fxaa(g);
  g.frame_tris.clear(); g.frame_lines.clear();
}
static inline void lxf_blend_px(FastGameFB& g, int64_t x, int64_t y, int64_t r, int64_t gr, int64_t b, int64_t a) {
  if (!g.initialized || x < 0 || y < 0 || x >= g.width || y >= g.height || a <= 0) return;
  size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(g.width) + static_cast<size_t>(x)) * 3;
  int64_t cr = std::clamp<int64_t>(r, 0, 255), cg = std::clamp<int64_t>(gr, 0, 255), cb = std::clamp<int64_t>(b, 0, 255);
  if (a >= 255) { g.rgb[idx] = uint8_t(cr); g.rgb[idx + 1] = uint8_t(cg); g.rgb[idx + 2] = uint8_t(cb); return; }
  int64_t al = std::clamp<int64_t>(a, 0, 255), inv = 255 - al;
  g.rgb[idx] = uint8_t((cr * al + g.rgb[idx] * inv) / 255);
  g.rgb[idx + 1] = uint8_t((cg * al + g.rgb[idx + 1] * inv) / 255);
  g.rgb[idx + 2] = uint8_t((cb * al + g.rgb[idx + 2] * inv) / 255);
}
static inline void lxf_submit_tri_full(FastGameFB& g, LxfVec3 a, LxfVec3 b, LxfVec3 c,
                                       LxfVec3 na, LxfVec3 nb, LxfVec3 nc,
                                       double ua, double va, double ub, double vb, double uc, double vc,
                                       int64_t r, int64_t gr, int64_t bl,
                                       bool allow_cull, bool unlit = false, bool cast_shadow = true) {
  if (!g.initialized) return;
  LxfFrameTri t{};
  t.p[0] = a; t.p[1] = b; t.p[2] = c; t.n[0] = na; t.n[1] = nb; t.n[2] = nc;
  t.u[0] = ua; t.v[0] = va; t.u[1] = ub; t.v[1] = vb; t.u[2] = uc; t.v[2] = vc;
  t.r = double(std::clamp<int64_t>(r, 0, 255)); t.g = double(std::clamp<int64_t>(gr, 0, 255)); t.b = double(std::clamp<int64_t>(bl, 0, 255));
  t.tex_id = g.bound_tex; t.roughness = g.mat_roughness; t.metallic = g.mat_metallic; t.emissive = g.mat_emissive;
  t.allow_cull = allow_cull; t.unlit = unlit; t.cast_shadow = cast_shadow;
  if (!g.in_3d_pass) { g.in_3d_pass = true; g.frame_tris.push_back(t); lxf_flush_3d(g); }
  else g.frame_tris.push_back(t);
}
static inline void lxf_draw_tri3d(FastGameFB& g, LxfVec3 a, LxfVec3 b, LxfVec3 c,
                                  int64_t r, int64_t gr, int64_t bl,
                                  bool allow_cull, bool unlit = false) {
  LxfVec3 n = lxf_norm(lxf_cross(lxf_sub(b, a), lxf_sub(c, a)));
  lxf_submit_tri_full(g, a, b, c, n, n, n, 0, 0, 1, 0, 0.5, 1, r, gr, bl, allow_cull, unlit, true);
}
static inline void lxf_draw_quad3d_uv_n(FastGameFB& g, LxfVec3 a, LxfVec3 b, LxfVec3 c, LxfVec3 d,
                                        LxfVec3 na, LxfVec3 nb, LxfVec3 nc, LxfVec3 nd,
                                        double ua, double va, double ub, double vb, double uc, double vc, double ud, double vd,
                                        int64_t r, int64_t gr, int64_t bl, bool allow_cull = true,
                                        bool unlit = false, bool cast_shadow = true) {
  lxf_submit_tri_full(g, a, b, c, na, nb, nc, ua, va, ub, vb, uc, vc, r, gr, bl, allow_cull, unlit, cast_shadow);
  lxf_submit_tri_full(g, a, c, d, na, nc, nd, ua, va, uc, vc, ud, vd, r, gr, bl, allow_cull, unlit, cast_shadow);
}
static inline void lxf_draw_quad3d(FastGameFB& g, LxfVec3 a, LxfVec3 b, LxfVec3 c, LxfVec3 d,
                                   int64_t r, int64_t gr, int64_t bl, bool allow_cull = true,
                                   double us = 1.0, double vs = 1.0, bool cast_shadow = true) {
  LxfVec3 n = lxf_norm(lxf_cross(lxf_sub(b, a), lxf_sub(c, a)));
  lxf_draw_quad3d_uv_n(g, a, b, c, d, n, n, n, n, 0, 0, us, 0, us, vs, 0, vs, r, gr, bl, allow_cull, false, cast_shadow);
}
static inline void lxf_draw_line3d(FastGameFB& g, LxfVec3 a, LxfVec3 b, int64_t r, int64_t gr, int64_t bl) {
  if (!g.initialized) return;
  LxfFrameLine ln{a, b, double(std::clamp<int64_t>(r, 0, 255)), double(std::clamp<int64_t>(gr, 0, 255)), double(std::clamp<int64_t>(bl, 0, 255))};
  if (!g.in_3d_pass) { g.in_3d_pass = true; g.frame_lines.push_back(ln); lxf_flush_3d(g); }
  else g.frame_lines.push_back(ln);
}
static inline int lxf_key_to_vk(const std::string& k) {
  if (k.size() == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= '0' && k[0] <= '9'))) return static_cast<unsigned char>(k[0]);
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

#ifdef _WIN32
static inline void lxf_enable_dpi() {
  static bool done = false;
  if (done) return;
  done = true;
  HMODULE u32 = GetModuleHandleA("user32.dll");
  if (!u32) return;
  using SetDpiFn = BOOL(WINAPI*)();
  auto fn = reinterpret_cast<SetDpiFn>(GetProcAddress(u32, "SetProcessDPIAware"));
  if (fn) fn();
}
static inline void lxf_blit_bgra(FastGameFB* g, HWND hwnd, HDC hdc) {
  if (!g || !g->initialized || g->bgra.size() != static_cast<size_t>(g->width) * static_cast<size_t>(g->height) * 4) return;
  RECT cr{};
  int cw = g->width, ch = g->height;
  if (GetClientRect(hwnd, &cr)) {
    cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
    ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
  }
  BITMAPINFO bmi{};
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = g->width;
  bmi.bmiHeader.biHeight = -g->height;
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;
  SetStretchBltMode(hdc, COLORONCOLOR);
  StretchDIBits(hdc, 0, 0, cw, ch, 0, 0, g->width, g->height, g->bgra.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
}
static LRESULT CALLBACK lx_fast_win_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_NCCREATE) {
    auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
    if (cs) SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
    return DefWindowProcA(hwnd, msg, wp, lp);
  }
  auto* g = reinterpret_cast<FastGameFB*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
  switch (msg) {
    case WM_CLOSE:
      if (g) { g->open = false; g->hwnd = nullptr; }
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      if (g) { g->open = false; g->hwnd = nullptr; }
      PostQuitMessage(0);
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_PAINT: {
      PAINTSTRUCT ps{};
      HDC hdc = BeginPaint(hwnd, &ps);
      if (hdc) lxf_blit_bgra(g, hwnd, hdc);
      EndPaint(hwnd, &ps);
      return 0;
    }
    case WM_GETMINMAXINFO: {
      auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
      if (mmi) { mmi->ptMinTrackSize.x = 320; mmi->ptMinTrackSize.y = 240; }
      return 0;
    }
    case WM_SETCURSOR:
      if (LOWORD(lp) == HTCLIENT) {
        SetCursor((!g || g->cursor_visible) ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
        return TRUE;
      }
      break;
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN:
      if (g && wp < 256) {
        g->key_state[wp] = true;
        if (wp == VK_SHIFT) {
          if (GetAsyncKeyState(VK_LSHIFT) & 0x8000) g->key_state[VK_LSHIFT] = true;
          if (GetAsyncKeyState(VK_RSHIFT) & 0x8000) g->key_state[VK_RSHIFT] = true;
        }
      }
      return 0;
    case WM_KEYUP:
    case WM_SYSKEYUP:
      if (g && wp < 256) {
        g->key_state[wp] = false;
        if (wp == VK_SHIFT) { g->key_state[VK_LSHIFT] = false; g->key_state[VK_RSHIFT] = false; }
      }
      return 0;
    case WM_MOUSEMOVE:
      if (g) {
        RECT cr{};
        int cw = g->width > 0 ? g->width : 1, ch = g->height > 0 ? g->height : 1;
        if (GetClientRect(hwnd, &cr)) {
          cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
          ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
        }
        int cx = static_cast<int>(static_cast<int16_t>(LOWORD(lp)));
        int cy = static_cast<int>(static_cast<int16_t>(HIWORD(lp)));
        int64_t nx = std::clamp<int64_t>((static_cast<int64_t>(cx) * g->width) / cw, 0, g->width - 1);
        int64_t ny = std::clamp<int64_t>((static_cast<int64_t>(cy) * g->height) / ch, 0, g->height - 1);
        if (g->first_mouse_move) { g->prev_mouse_x = nx; g->prev_mouse_y = ny; g->first_mouse_move = false; }
        g->mouse_x = nx; g->mouse_y = ny;
      }
      return 0;
    case WM_MOUSEWHEEL:
      if (g) g->mouse_wheel_accum += GET_WHEEL_DELTA_WPARAM(wp) / WHEEL_DELTA;
      return 0;
    case WM_LBUTTONDOWN:
      if (g) g->mouse_left = true;
      SetFocus(hwnd);
      return 0;
    case WM_LBUTTONUP:
      if (g) g->mouse_left = false;
      return 0;
    case WM_RBUTTONDOWN:
      if (g) g->mouse_right = true;
      return 0;
    case WM_RBUTTONUP:
      if (g) g->mouse_right = false;
      return 0;
    case WM_MBUTTONDOWN:
      if (g) g->mouse_middle = true;
      return 0;
    case WM_MBUTTONUP:
      if (g) g->mouse_middle = false;
      return 0;
    case WM_KILLFOCUS:
      if (g) {
        g->mouse_left = false; g->mouse_right = false; g->mouse_middle = false;
        g->key_state.fill(false);
      }
      return 0;
    default:
      break;
  }
  return DefWindowProcA(hwnd, msg, wp, lp);
}
#endif

// ---- Lexer ----
enum class Tok {
  K_PACKAGE, K_IMPORT, K_EXPORT, K_FN, K_CLASS, K_ENUM, K_MATCH, K_CASE, K_DEFAULT,
  K_TRY, K_CATCH, K_THROW, K_RETURN, K_IF, K_ELSE, K_WHILE, K_FOR, K_IN, K_BREAK, K_CONTINUE,
  K_NEW, K_THIS, K_TRUE, K_FALSE, K_NULL_KW, K_VAR, K_CONST,
  K_TY_INT, K_TY_FLOAT, K_TY_STR, K_TY_BOOL, K_TY_VOID,
  K_IDENT, K_INT, K_FLOAT, K_STR,
  K_PLUS, K_MINUS, K_STAR, K_SLASH, K_PERCENT, K_POW,
  K_ASSIGN, K_PLUS_EQ, K_MINUS_EQ, K_STAR_EQ, K_SLASH_EQ, K_MOD_EQ, K_INC, K_DEC,
  K_EQ, K_NEQ, K_LT, K_LTE, K_GT, K_GTE, K_AND, K_OR, K_BANG, K_ARROW, K_DOTDOT, K_QUESTION,
  K_LPAREN, K_RPAREN, K_LBRACE, K_RBRACE, K_LBRACK, K_RBRACK, K_COMMA, K_DOT, K_SEMI, K_COLON,
  K_END
};

struct Token {
  Tok type;
  std::string text;
  int64_t ival = 0;
  double fval = 0.0;
  int line = 1;
  int col = 1;
};

static std::vector<Token> tokenize(const std::string& src, const std::string& file) {
  std::vector<Token> out;
  size_t i = 0;
  int line = 1, col = 1;
  auto peek = [&](size_t off = 0) -> char {
    return (i + off < src.size()) ? src[i + off] : '\0';
  };
  auto adv = [&]() -> char {
    char c = src[i++];
    if (c == '\n') { line++; col = 1; } else { col++; }
    return c;
  };

  while (i < src.size()) {
    char c = peek();
    if (std::isspace(static_cast<unsigned char>(c))) { adv(); continue; }
    if (c == '/' && peek(1) == '/') {
      while (i < src.size() && peek() != '\n') adv();
      continue;
    }
    if (c == '/' && peek(1) == '*') {
      int sl = line, sc = col;
      adv(); adv();
      bool closed = false;
      while (i < src.size()) {
        if (peek() == '*' && peek(1) == '/') { adv(); adv(); closed = true; break; }
        adv();
      }
      if (!closed) throw LxDiagnostic("SyntaxError", "unterminated block comment", file, sl, sc, 2, "Add '*/' to close the comment.");
      continue;
    }
    int sl = line, sc = col;
    if (c == '"') {
      adv();
      std::string s;
      bool closed = false;
      while (i < src.size()) {
        char ch = adv();
        if (ch == '"') { closed = true; break; }
        if (ch == '\\') {
          if (i >= src.size()) throw LxDiagnostic("SyntaxError", "unterminated string escape", file, sl, sc, 1, "Close the string with '\"'.");
          char esc = adv();
          if (esc == 'n') s.push_back('\n');
          else if (esc == 'r') s.push_back('\r');
          else if (esc == 't') s.push_back('\t');
          else if (esc == 'b') s.push_back('\b');
          else if (esc == 'f') s.push_back('\f');
          else if (esc == '\\') s.push_back('\\');
          else if (esc == '"') s.push_back('"');
          else if (esc == '\'') s.push_back('\'');
          else if (esc == '0') s.push_back('\0');
          else if (esc == 'x') {
            std::string hx;
            for (int k = 0; k < 2 && i < src.size() && std::isxdigit(static_cast<unsigned char>(peek())); ++k) hx.push_back(adv());
            if (hx.size() != 2) throw LxDiagnostic("SyntaxError", "invalid \\xHH hex escape", file, line, col - 1, 2);
            s.push_back(static_cast<char>(std::stoul(hx, nullptr, 16)));
          } else if (esc == 'u') {
            if (peek() != '{') throw LxDiagnostic("SyntaxError", "expected '{' after \\u", file, line, col - 1, 2);
            adv();
            std::string hx;
            while (i < src.size() && peek() != '}') {
              char hc = adv();
              if (!std::isxdigit(static_cast<unsigned char>(hc)))
                throw LxDiagnostic("SyntaxError", "invalid digit in \\u{...} escape", file, line, col - 1, 1);
              hx.push_back(hc);
            }
            if (peek() != '}') throw LxDiagnostic("SyntaxError", "unterminated \\u{...} escape", file, line, col - 1, 1);
            adv();
            if (hx.empty() || hx.size() > 6) throw LxDiagnostic("SyntaxError", "invalid \\u{...} codepoint", file, line, col - 1, 2);
            uint32_t cp = static_cast<uint32_t>(std::stoul(hx, nullptr, 16));
            if (cp > 0x10FFFF) throw LxDiagnostic("SyntaxError", "Unicode codepoint out of range", file, line, col - 1, 2);
            utf8::append_cp(s, cp);
          } else throw LxDiagnostic("SyntaxError", std::string("unknown escape sequence '\\") + esc + "'", file, line, col - 1, 2);
        } else if (ch == '\n') {
          throw LxDiagnostic("SyntaxError", "unterminated string literal", file, sl, sc, 1, "You might have forgotten a closing '\"' quote.");
        } else {
          s.push_back(ch);
        }
      }
      if (!closed) throw LxDiagnostic("SyntaxError", "unterminated string literal", file, sl, sc, 1, "You might have forgotten a closing '\"' quote.");
      Token t{Tok::K_STR, s, 0, 0.0, sl, sc};
      out.push_back(std::move(t));
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      if (c == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
        adv(); adv();
        std::string hx;
        while (std::isxdigit(static_cast<unsigned char>(peek())) || peek() == '_') {
          char nc = adv();
          if (nc != '_') hx.push_back(nc);
        }
        if (hx.empty()) throw LxDiagnostic("SyntaxError", "invalid hex literal", file, sl, sc, 2);
        out.push_back(Token{Tok::K_INT, "0x" + hx, std::stoll(hx, nullptr, 16), 0.0, sl, sc});
        continue;
      }
      if (c == '0' && (peek(1) == 'b' || peek(1) == 'B')) {
        adv(); adv();
        std::string bn;
        while (peek() == '0' || peek() == '1' || peek() == '_') {
          char nc = adv();
          if (nc != '_') bn.push_back(nc);
        }
        if (bn.empty()) throw LxDiagnostic("SyntaxError", "invalid binary literal", file, sl, sc, 2);
        out.push_back(Token{Tok::K_INT, "0b" + bn, std::stoll(bn, nullptr, 2), 0.0, sl, sc});
        continue;
      }
      if (c == '0' && (peek(1) == 'o' || peek(1) == 'O')) {
        adv(); adv();
        std::string oc;
        while ((peek() >= '0' && peek() <= '7') || peek() == '_') {
          char nc = adv();
          if (nc != '_') oc.push_back(nc);
        }
        if (oc.empty()) throw LxDiagnostic("SyntaxError", "invalid octal literal", file, sl, sc, 2);
        out.push_back(Token{Tok::K_INT, "0o" + oc, std::stoll(oc, nullptr, 8), 0.0, sl, sc});
        continue;
      }
      std::string num;
      bool is_f = false;
      while (i < src.size()) {
        if (std::isdigit(static_cast<unsigned char>(peek()))) num.push_back(adv());
        else if (peek() == '_') adv();
        else if (peek() == '.' && !is_f && std::isdigit(static_cast<unsigned char>(peek(1)))) {
          is_f = true;
          num.push_back(adv());
        } else break;
      }
      if (is_f) out.push_back(Token{Tok::K_FLOAT, num, 0, std::stod(num), sl, sc});
      else out.push_back(Token{Tok::K_INT, num, std::stoll(num), 0.0, sl, sc});
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_' || static_cast<unsigned char>(c) >= 0xC2) {
      std::string w;
      while (i < src.size() && (std::isalnum(static_cast<unsigned char>(peek())) || peek() == '_' || static_cast<unsigned char>(peek()) >= 0x80)) w.push_back(adv());
      Tok k = Tok::K_IDENT;
      if (w == "package") k = Tok::K_PACKAGE;
      else if (w == "import") k = Tok::K_IMPORT;
      else if (w == "export") k = Tok::K_EXPORT;
      else if (w == "fn") k = Tok::K_FN;
      else if (w == "class") k = Tok::K_CLASS;
      else if (w == "enum") k = Tok::K_ENUM;
      else if (w == "match") k = Tok::K_MATCH;
      else if (w == "case") k = Tok::K_CASE;
      else if (w == "default") k = Tok::K_DEFAULT;
      else if (w == "try") k = Tok::K_TRY;
      else if (w == "catch") k = Tok::K_CATCH;
      else if (w == "throw") k = Tok::K_THROW;
      else if (w == "return") k = Tok::K_RETURN;
      else if (w == "if") k = Tok::K_IF;
      else if (w == "else") k = Tok::K_ELSE;
      else if (w == "while") k = Tok::K_WHILE;
      else if (w == "for") k = Tok::K_FOR;
      else if (w == "in") k = Tok::K_IN;
      else if (w == "break") k = Tok::K_BREAK;
      else if (w == "continue") k = Tok::K_CONTINUE;
      else if (w == "new") k = Tok::K_NEW;
      else if (w == "this") k = Tok::K_THIS;
      else if (w == "true") k = Tok::K_TRUE;
      else if (w == "false") k = Tok::K_FALSE;
      else if (w == "null") k = Tok::K_NULL_KW;
      else if (w == "var") k = Tok::K_VAR;
      else if (w == "const") k = Tok::K_CONST;
      else if (w == "int") k = Tok::K_TY_INT;
      else if (w == "float") k = Tok::K_TY_FLOAT;
      else if (w == "str") k = Tok::K_TY_STR;
      else if (w == "bool") k = Tok::K_TY_BOOL;
      else if (w == "void") k = Tok::K_TY_VOID;
      out.push_back(Token{k, w, 0, 0.0, sl, sc});
      continue;
    }

    char n = peek(1);
    std::string two{c, n};
    if (two == "**") { adv(); adv(); out.push_back({Tok::K_POW, two, 0, 0, sl, sc}); continue; }
    if (two == "+=") { adv(); adv(); out.push_back({Tok::K_PLUS_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "-=") { adv(); adv(); out.push_back({Tok::K_MINUS_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "*=") { adv(); adv(); out.push_back({Tok::K_STAR_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "/=") { adv(); adv(); out.push_back({Tok::K_SLASH_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "%=") { adv(); adv(); out.push_back({Tok::K_MOD_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "++") { adv(); adv(); out.push_back({Tok::K_INC, two, 0, 0, sl, sc}); continue; }
    if (two == "--") { adv(); adv(); out.push_back({Tok::K_DEC, two, 0, 0, sl, sc}); continue; }
    if (two == "==") { adv(); adv(); out.push_back({Tok::K_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "!=") { adv(); adv(); out.push_back({Tok::K_NEQ, two, 0, 0, sl, sc}); continue; }
    if (two == "<=") { adv(); adv(); out.push_back({Tok::K_LTE, two, 0, 0, sl, sc}); continue; }
    if (two == ">=") { adv(); adv(); out.push_back({Tok::K_GTE, two, 0, 0, sl, sc}); continue; }
    if (two == "&&") { adv(); adv(); out.push_back({Tok::K_AND, two, 0, 0, sl, sc}); continue; }
    if (two == "||") { adv(); adv(); out.push_back({Tok::K_OR, two, 0, 0, sl, sc}); continue; }
    if (two == "->") { adv(); adv(); out.push_back({Tok::K_ARROW, two, 0, 0, sl, sc}); continue; }
    if (two == "..") { adv(); adv(); out.push_back({Tok::K_DOTDOT, two, 0, 0, sl, sc}); continue; }

    adv();
    Tok single = Tok::K_END;
    switch (c) {
      case '+': single = Tok::K_PLUS; break;
      case '-': single = Tok::K_MINUS; break;
      case '*': single = Tok::K_STAR; break;
      case '/': single = Tok::K_SLASH; break;
      case '%': single = Tok::K_PERCENT; break;
      case '=': single = Tok::K_ASSIGN; break;
      case '<': single = Tok::K_LT; break;
      case '>': single = Tok::K_GT; break;
      case '!': single = Tok::K_BANG; break;
      case '?': single = Tok::K_QUESTION; break;
      case '(': single = Tok::K_LPAREN; break;
      case ')': single = Tok::K_RPAREN; break;
      case '{': single = Tok::K_LBRACE; break;
      case '}': single = Tok::K_RBRACE; break;
      case '[': single = Tok::K_LBRACK; break;
      case ']': single = Tok::K_RBRACK; break;
      case ',': single = Tok::K_COMMA; break;
      case '.': single = Tok::K_DOT; break;
      case ';': single = Tok::K_SEMI; break;
      case ':': single = Tok::K_COLON; break;
      default:
        throw LxDiagnostic("SyntaxError", std::string("unexpected character '") + c + "'", file, sl, sc, 1);
    }
    out.push_back(Token{single, std::string(1, c), 0, 0.0, sl, sc});
  }
  out.push_back(Token{Tok::K_END, "", 0, 0.0, line, col});
  return out;
}

// ---- AST ----
struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct Expr {
  enum Kind { LIT_INT, LIT_FLOAT, LIT_STR, LIT_BOOL, LIT_NULL, IDENT, THIS, ARRAY, MAP, INDEX, MEMBER, CALL, NEW, UNARY, BIN, TERNARY };
  Kind kind;
  int line = 1, col = 1;
  int64_t ival = 0;
  double fval = 0.0;
  std::string sval;
  bool bval = false;
  Tok op = Tok::K_END;
  ExprPtr a, b, c;
  std::vector<ExprPtr> list;
  std::vector<std::pair<ExprPtr, ExprPtr>> entries;
};

struct MatchCase { ExprPtr pat; std::vector<StmtPtr> body; };

struct Stmt {
  enum Kind { VAR_DECL, ASSIGN, RETURN, IF, MATCH, WHILE, FOR, FOR_RANGE, FOR_IN, TRY, THROW, BREAK, CONTINUE, EXPR_STMT };
  Kind kind;
  int line = 1, col = 1;
  std::string name;
  std::string type_name;
  bool is_const = false;
  Tok op = Tok::K_ASSIGN;
  ExprPtr expr, expr2, expr3;
  StmtPtr init_stmt, step_stmt;
  std::vector<StmtPtr> body, else_body;
  std::vector<MatchCase> cases;
};

struct FnDecl { std::string name; std::vector<std::string> params; std::vector<StmtPtr> body; };
struct ClassDecl { std::string name; std::vector<std::string> fields; std::map<std::string, FnDecl> methods; };
struct EnumDecl { std::string name; std::vector<std::string> variants; };

struct Program {
  std::vector<std::string> package_path;
  int pkg_line = 1, pkg_col = 1;
  std::vector<std::vector<std::string>> imports;
  std::vector<EnumDecl> enums;
  std::vector<FnDecl> functions;
  std::vector<ClassDecl> classes;
  std::vector<StmtPtr> top_stmts;
};

class Parser {
  const std::vector<Token>& toks;
  const std::string& file;
  size_t pos = 0;

  const Token& peek(size_t off = 0) const {
    return toks[std::min(pos + off, toks.size() - 1)];
  }
  const Token& adv() {
    const Token& t = peek();
    if (t.type != Tok::K_END) pos++;
    return t;
  }
  bool check(Tok k) const { return peek().type == k; }

  const Token& expect(Tok k, const std::string& msg, const std::string& hint = "") {
    if (check(k)) return adv();
    const Token& t = peek();
    std::string h = hint;
    if (h.empty() && k == Tok::K_SEMI) {
      int prev_line = pos > 0 ? toks[pos - 1].line : t.line;
      h = "You might have forgotten a semicolon ';' on line " + std::to_string(prev_line) + ".";
    }
    throw LxDiagnostic("SyntaxError", "expected " + msg + ", found '" + (t.text.empty() ? "EOF" : t.text) + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()), h);
  }

  std::string expect_ident(const std::string& what) {
    const Token& t = adv();
    if (t.type == Tok::K_IDENT) return t.text;
    throw LxDiagnostic("SyntaxError", "expected " + what + ", found '" + t.text + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()));
  }

  std::string expect_member_name() {
    const Token& t = adv();
    if (t.type == Tok::K_IDENT) return t.text;
    if (!t.text.empty() && (std::isalpha(static_cast<unsigned char>(t.text[0])) || t.text[0] == '_' || static_cast<unsigned char>(t.text[0]) >= 0xC2)) {
      return t.text;
    }
    throw LxDiagnostic("SyntaxError", "expected member name, found '" + t.text + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()));
  }

  std::vector<std::string> parse_dotted(int& end_col) {
    std::vector<std::string> parts;
    parts.push_back(expect_ident("identifier"));
    end_col = toks[pos - 1].col + static_cast<int>(toks[pos - 1].text.size());
    while (check(Tok::K_DOT)) {
      adv();
      parts.push_back(expect_ident("segment"));
      end_col = toks[pos - 1].col + static_cast<int>(toks[pos - 1].text.size());
    }
    return parts;
  }

  bool starts_type() const {
    Tok k = peek().type;
    if (k == Tok::K_TY_INT || k == Tok::K_TY_FLOAT || k == Tok::K_TY_STR || k == Tok::K_TY_BOOL || k == Tok::K_TY_VOID || k == Tok::K_VAR)
      return true;
    if (k == Tok::K_IDENT) {
      Tok n = peek(1).type;
      return n == Tok::K_IDENT || (n == Tok::K_LBRACK && peek(2).type == Tok::K_RBRACK);
    }
    return false;
  }

  std::string parse_type() {
    std::string ty = adv().text;
    while (check(Tok::K_LBRACK) && peek(1).type == Tok::K_RBRACK) {
      adv(); adv();
      ty += "[]";
    }
    return ty;
  }

public:
  Parser(const std::vector<Token>& t, const std::string& f) : toks(t), file(f) {}

  Program parse_program() {
    Program p;
    if (check(Tok::K_PACKAGE)) {
      p.pkg_line = peek().line;
      adv();
      p.pkg_col = peek().col;
      int end_c = p.pkg_col;
      p.package_path = parse_dotted(end_c);
      expect(Tok::K_SEMI, "';' after package name");
    }
    while (check(Tok::K_IMPORT)) {
      adv();
      int ec = 0;
      p.imports.push_back(parse_dotted(ec));
      expect(Tok::K_SEMI, "';' after import");
    }
    while (!check(Tok::K_END)) {
      if (check(Tok::K_EXPORT)) { adv(); p.functions.push_back(parse_fn()); }
      else if (check(Tok::K_ENUM)) p.enums.push_back(parse_enum());
      else if (check(Tok::K_FN)) p.functions.push_back(parse_fn());
      else if (check(Tok::K_CLASS)) p.classes.push_back(parse_class());
      else p.top_stmts.push_back(parse_stmt());
    }
    return p;
  }

  EnumDecl parse_enum() {
    expect(Tok::K_ENUM, "'enum'");
    EnumDecl e;
    e.name = expect_ident("enum name");
    expect(Tok::K_LBRACE, "'{'");
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
      e.variants.push_back(expect_ident("enum variant"));
      if (check(Tok::K_COMMA)) adv(); else break;
    }
    expect(Tok::K_RBRACE, "'}'");
    return e;
  }

  FnDecl parse_fn() {
    expect(Tok::K_FN, "'fn'");
    FnDecl f;
    f.name = expect_ident("function name");
    expect(Tok::K_LPAREN, "'('");
    if (!check(Tok::K_RPAREN)) {
      do {
        parse_type();
        f.params.push_back(expect_ident("parameter name"));
        if (check(Tok::K_COMMA)) adv(); else break;
      } while (true);
    }
    expect(Tok::K_RPAREN, "')'");
    if (check(Tok::K_ARROW)) { adv(); parse_type(); }
    f.body = parse_block();
    return f;
  }

  ClassDecl parse_class() {
    expect(Tok::K_CLASS, "'class'");
    ClassDecl c;
    c.name = expect_ident("class name");
    expect(Tok::K_LBRACE, "'{'");
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
      if (check(Tok::K_FN)) {
        FnDecl m = parse_fn();
        c.methods[m.name] = std::move(m);
      } else {
        parse_type();
        c.fields.push_back(expect_ident("field name"));
        expect(Tok::K_SEMI, "';'");
      }
    }
    expect(Tok::K_RBRACE, "'}'");
    return c;
  }

  std::vector<StmtPtr> parse_block() {
    expect(Tok::K_LBRACE, "'{'");
    std::vector<StmtPtr> stmts;
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) stmts.push_back(parse_stmt());
    expect(Tok::K_RBRACE, "'}'", "You might have an unclosed '{' block.");
    return stmts;
  }

  StmtPtr parse_stmt() {
    int l = peek().line, c = peek().col;
    if (check(Tok::K_CONST)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::VAR_DECL; s->line = l; s->col = c; s->is_const = true;
      s->type_name = starts_type() ? parse_type() : "var";
      s->name = expect_ident("constant name");
      expect(Tok::K_ASSIGN, "'='");
      s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (starts_type()) {
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::VAR_DECL; s->line = l; s->col = c;
      s->type_name = parse_type();
      s->name = expect_ident("variable name");
      if (check(Tok::K_ASSIGN)) { adv(); s->expr = parse_expr(); }
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_RETURN)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::RETURN; s->line = l; s->col = c;
      if (!check(Tok::K_SEMI)) s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_THROW)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::THROW; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_TRY)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::TRY; s->line = l; s->col = c;
      s->body = parse_block();
      expect(Tok::K_CATCH, "'catch'");
      expect(Tok::K_LPAREN, "'('");
      s->name = expect_ident("catch variable");
      expect(Tok::K_RPAREN, "')'");
      s->else_body = parse_block();
      return s;
    }
    if (check(Tok::K_IF)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::IF; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      if (check(Tok::K_ELSE)) {
        adv();
        if (check(Tok::K_IF)) s->else_body = {parse_stmt()};
        else s->else_body = parse_block();
      }
      return s;
    }
    if (check(Tok::K_MATCH)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::MATCH; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      expect(Tok::K_LBRACE, "'{'");
      while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
        if (check(Tok::K_CASE)) {
          adv();
          ExprPtr pat = parse_expr();
          expect(Tok::K_COLON, "':'");
          s->cases.push_back({pat, parse_block()});
        } else if (check(Tok::K_DEFAULT)) {
          adv();
          expect(Tok::K_COLON, "':'");
          s->else_body = parse_block();
        } else {
          throw LxDiagnostic("SyntaxError", "expected 'case' or 'default' inside match", file, peek().line, peek().col);
        }
      }
      expect(Tok::K_RBRACE, "'}'");
      return s;
    }
    if (check(Tok::K_WHILE)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::WHILE; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      return s;
    }
    if (check(Tok::K_FOR)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      if (check(Tok::K_IDENT) && peek(1).type == Tok::K_IN) {
        std::string vname = expect_ident("loop variable");
        expect(Tok::K_IN, "'in'");
        ExprPtr first = parse_expr();
        if (check(Tok::K_DOTDOT)) {
          adv();
          auto s = std::make_shared<Stmt>();
          s->kind = Stmt::FOR_RANGE; s->line = l; s->col = c;
          s->name = vname; s->expr = first; s->expr2 = parse_expr();
          expect(Tok::K_RPAREN, "')'");
          s->body = parse_block();
          return s;
        }
        auto s = std::make_shared<Stmt>();
        s->kind = Stmt::FOR_IN; s->line = l; s->col = c;
        s->name = vname; s->expr = first;
        expect(Tok::K_RPAREN, "')'");
        s->body = parse_block();
        return s;
      }
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::FOR; s->line = l; s->col = c;
      if (check(Tok::K_SEMI)) adv(); else s->init_stmt = parse_stmt();
      if (!check(Tok::K_SEMI)) s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      if (!check(Tok::K_RPAREN)) s->step_stmt = parse_assign_or_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      return s;
    }
    if (check(Tok::K_BREAK)) { adv(); expect(Tok::K_SEMI, "';'"); auto s = std::make_shared<Stmt>(); s->kind = Stmt::BREAK; return s; }
    if (check(Tok::K_CONTINUE)) { adv(); expect(Tok::K_SEMI, "';'"); auto s = std::make_shared<Stmt>(); s->kind = Stmt::CONTINUE; return s; }
    auto s = parse_assign_or_expr();
    expect(Tok::K_SEMI, "';'");
    return s;
  }

  StmtPtr parse_assign_or_expr() {
    int l = peek().line, c = peek().col;
    ExprPtr lhs = parse_expr();
    Tok k = peek().type;
    if (k == Tok::K_ASSIGN || k == Tok::K_PLUS_EQ || k == Tok::K_MINUS_EQ || k == Tok::K_STAR_EQ || k == Tok::K_SLASH_EQ || k == Tok::K_MOD_EQ) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::ASSIGN; s->line = l; s->col = c; s->op = k;
      s->expr = lhs; s->expr2 = parse_expr();
      return s;
    }
    if (k == Tok::K_INC || k == Tok::K_DEC) {
      adv();
      auto one = std::make_shared<Expr>(); one->kind = Expr::LIT_INT; one->ival = 1;
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::ASSIGN; s->line = l; s->col = c;
      s->op = (k == Tok::K_INC) ? Tok::K_PLUS_EQ : Tok::K_MINUS_EQ;
      s->expr = lhs; s->expr2 = one;
      return s;
    }
    auto s = std::make_shared<Stmt>();
    s->kind = Stmt::EXPR_STMT; s->line = l; s->col = c; s->expr = lhs;
    return s;
  }

  ExprPtr parse_expr() { return parse_ternary(); }
  ExprPtr parse_ternary() {
    ExprPtr cond = parse_or();
    if (check(Tok::K_QUESTION)) {
      int l = peek().line, c = peek().col;
      adv();
      ExprPtr t = parse_expr();
      expect(Tok::K_COLON, "':'");
      ExprPtr e = parse_ternary();
      auto x = std::make_shared<Expr>();
      x->kind = Expr::TERNARY; x->line = l; x->col = c; x->a = cond; x->b = t; x->c = e;
      return x;
    }
    return cond;
  }
  ExprPtr parse_or() {
    ExprPtr e = parse_and();
    while (check(Tok::K_OR)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_and(); e = x; }
    return e;
  }
  ExprPtr parse_and() {
    ExprPtr e = parse_eq();
    while (check(Tok::K_AND)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_eq(); e = x; }
    return e;
  }
  ExprPtr parse_eq() {
    ExprPtr e = parse_cmp();
    while (check(Tok::K_EQ) || check(Tok::K_NEQ)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_cmp(); e = x; }
    return e;
  }
  ExprPtr parse_cmp() {
    ExprPtr e = parse_term();
    while (check(Tok::K_LT) || check(Tok::K_LTE) || check(Tok::K_GT) || check(Tok::K_GTE)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_term(); e = x; }
    return e;
  }
  ExprPtr parse_term() {
    ExprPtr e = parse_factor();
    while (check(Tok::K_PLUS) || check(Tok::K_MINUS)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_factor(); e = x; }
    return e;
  }
  ExprPtr parse_factor() {
    ExprPtr e = parse_power();
    while (check(Tok::K_STAR) || check(Tok::K_SLASH) || check(Tok::K_PERCENT)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_power(); e = x; }
    return e;
  }
  ExprPtr parse_power() {
    ExprPtr e = parse_unary();
    if (check(Tok::K_POW)) {
      Tok op = adv().type;
      auto x = std::make_shared<Expr>();
      x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_power();
      return x;
    }
    return e;
  }
  ExprPtr parse_unary() {
    if (check(Tok::K_MINUS) || check(Tok::K_BANG)) {
      int l = peek().line, c = peek().col;
      Tok op = adv().type;
      auto x = std::make_shared<Expr>(); x->kind = Expr::UNARY; x->line = l; x->col = c; x->op = op; x->a = parse_unary();
      return x;
    }
    return parse_postfix();
  }
  ExprPtr parse_postfix() {
    ExprPtr e = parse_primary();
    while (true) {
      if (check(Tok::K_LPAREN)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::CALL; x->line = l; x->col = c; x->a = e;
        if (!check(Tok::K_RPAREN)) {
          do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
        }
        expect(Tok::K_RPAREN, "')'");
        e = x;
      } else if (check(Tok::K_DOT)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::MEMBER; x->line = l; x->col = c; x->a = e;
        x->sval = expect_member_name();
        e = x;
      } else if (check(Tok::K_LBRACK)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::INDEX; x->line = l; x->col = c; x->a = e;
        x->b = parse_expr();
        expect(Tok::K_RBRACK, "']'");
        e = x;
      } else break;
    }
    return e;
  }
  ExprPtr parse_primary() {
    const Token& t = adv();
    auto x = std::make_shared<Expr>(); x->line = t.line; x->col = t.col;
    if (t.type == Tok::K_INT) { x->kind = Expr::LIT_INT; x->ival = t.ival; return x; }
    if (t.type == Tok::K_FLOAT) { x->kind = Expr::LIT_FLOAT; x->fval = t.fval; return x; }
    if (t.type == Tok::K_STR) { x->kind = Expr::LIT_STR; x->sval = t.text; return x; }
    if (t.type == Tok::K_TRUE) { x->kind = Expr::LIT_BOOL; x->bval = true; return x; }
    if (t.type == Tok::K_FALSE) { x->kind = Expr::LIT_BOOL; x->bval = false; return x; }
    if (t.type == Tok::K_NULL_KW) { x->kind = Expr::LIT_NULL; return x; }
    if (t.type == Tok::K_THIS) { x->kind = Expr::THIS; return x; }
    if (t.type == Tok::K_IDENT) { x->kind = Expr::IDENT; x->sval = t.text; return x; }
    if (t.type == Tok::K_NEW) {
      x->kind = Expr::NEW;
      x->sval = expect_ident("class name");
      expect(Tok::K_LPAREN, "'('");
      if (!check(Tok::K_RPAREN)) {
        do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
      }
      expect(Tok::K_RPAREN, "')'");
      return x;
    }
    if (t.type == Tok::K_LBRACK) {
      x->kind = Expr::ARRAY;
      if (!check(Tok::K_RBRACK)) {
        do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
      }
      expect(Tok::K_RBRACK, "']'");
      return x;
    }
    if (t.type == Tok::K_LBRACE) {
      x->kind = Expr::MAP;
      if (!check(Tok::K_RBRACE)) {
        do {
          ExprPtr k = parse_expr();
          expect(Tok::K_COLON, "':'");
          ExprPtr v = parse_expr();
          x->entries.emplace_back(k, v);
          if (check(Tok::K_COMMA)) adv(); else break;
        } while (true);
      }
      expect(Tok::K_RBRACE, "'}'");
      return x;
    }
    if (t.type == Tok::K_LPAREN) {
      ExprPtr inner = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      return inner;
    }
    throw LxDiagnostic("SyntaxError", "unexpected token '" + t.text + "'", file, t.line, t.col, static_cast<int>(t.text.size()));
  }
};

// ---- Runtime Value & GC Tracker ----
struct Value;
struct LxArray { std::vector<Value> items; };
struct LxMap {
  std::map<std::string, Value> entries;
  bool is_module = false;
};
struct LxInstance { std::string cls_name; std::map<std::string, Value> fields; };
struct LxCallable { std::function<Value(const std::vector<Value>&)> fn; };

struct Value {
  using Var = std::variant<std::monostate, int64_t, double, bool, std::string,
                           std::shared_ptr<LxArray>, std::shared_ptr<LxMap>,
                           std::shared_ptr<LxInstance>, std::shared_ptr<LxCallable>>;
  Var v;
  Value() : v(std::monostate{}) {}
  Value(int64_t x) : v(x) {}
  Value(double x) : v(x) {}
  Value(bool x) : v(x) {}
  Value(std::string x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxArray> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxMap> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxInstance> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxCallable> x) : v(std::move(x)) {}

  bool is_null() const { return std::holds_alternative<std::monostate>(v); }
  bool is_int() const { return std::holds_alternative<int64_t>(v); }
  bool is_float() const { return std::holds_alternative<double>(v); }
  bool is_num() const { return is_int() || is_float(); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }
  double as_double() const { return is_int() ? static_cast<double>(std::get<int64_t>(v)) : (is_float() ? std::get<double>(v) : 0.0); }
  int64_t as_int() const { return is_int() ? std::get<int64_t>(v) : (is_float() ? static_cast<int64_t>(std::get<double>(v)) : (is_bool() ? (std::get<bool>(v) ? 1 : 0) : 0)); }
  bool truthy() const {
    if (is_null()) return false;
    if (is_bool()) return std::get<bool>(v);
    if (is_int()) return std::get<int64_t>(v) != 0;
    if (is_float()) return std::get<double>(v) != 0.0;
    if (is_str()) return !std::get<std::string>(v).empty();
    return true;
  }
  std::string to_str() const {
    if (is_null()) return "null";
    if (is_bool()) return std::get<bool>(v) ? "true" : "false";
    if (is_int()) return std::to_string(std::get<int64_t>(v));
    if (is_float()) {
      std::ostringstream oss; oss << std::get<double>(v); return oss.str();
    }
    if (is_str()) return std::get<std::string>(v);
    if (std::holds_alternative<std::shared_ptr<LxArray>>(v)) {
      const auto& items = std::get<std::shared_ptr<LxArray>>(v)->items;
      std::string out = "[";
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        out += items[i].to_str();
      }
      return out + "]";
    }
    if (std::holds_alternative<std::shared_ptr<LxMap>>(v)) {
      const auto& entries = std::get<std::shared_ptr<LxMap>>(v)->entries;
      std::string out = "{";
      size_t idx = 0;
      for (const auto& [k, val] : entries) {
        if (idx++) out += ", ";
        out += k + ": " + val.to_str();
      }
      return out + "}";
    }
    if (std::holds_alternative<std::shared_ptr<LxInstance>>(v)) {
      return "<" + std::get<std::shared_ptr<LxInstance>>(v)->cls_name + ">";
    }
    return "<fn>";
  }
};

struct ReturnSig { Value val; };
struct BreakSig {};
struct ContinueSig {};
struct ThrowSig { std::string msg; };

struct Env : public std::enable_shared_from_this<Env> {
  std::map<std::string, Value> vars;
  std::set<std::string> consts;
  std::shared_ptr<Env> parent;
  explicit Env(std::shared_ptr<Env> p = nullptr) : parent(std::move(p)) {}
  std::shared_ptr<Env> find(const std::string& name) {
    if (vars.count(name)) return shared_from_this();
    return parent ? parent->find(name) : nullptr;
  }
  std::vector<std::string> all_names() const {
    std::vector<std::string> res;
    for (const auto& [k, _] : vars) res.push_back(k);
    if (parent) {
      auto p = parent->all_names();
      res.insert(res.end(), p.begin(), p.end());
    }
    return res;
  }
};

static std::string file_stem(const std::string& path_str) {
  size_t slash = path_str.find_last_of("/\\");
  std::string base = (slash == std::string::npos) ? path_str : path_str.substr(slash + 1);
  size_t dot = base.rfind('.');
  return (dot == std::string::npos) ? base : base.substr(0, dot);
}

static std::string parent_dir(const std::string& path_str) {
  size_t slash = path_str.find_last_of("/\\");
  return (slash == std::string::npos) ? "." : path_str.substr(0, slash);
}

class VM {
  std::map<std::string, FnDecl> functions;
  std::map<std::string, ClassDecl> classes;
  std::set<std::string> visited;
  std::vector<std::weak_ptr<LxArray>> tracked_arrays;
  std::vector<std::weak_ptr<LxMap>> tracked_maps;
  std::vector<std::weak_ptr<LxInstance>> tracked_insts;
  size_t gc_runs = 0;
  size_t gc_freed = 0;
  size_t gc_peak_bytes = 0;
  size_t gc_threshold = 4u * 1024u * 1024u;
  bool gc_paused = false;
  uint64_t gc_last_pause_us = 0;
  std::string current_file;
  std::string entry_file;
  std::map<std::string, Value> stdlib_registry;

  static std::mt19937_64& rng() {
    static std::mt19937_64 gen(static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return gen;
  }

  size_t live_count() {
    size_t c = 0;
    size_t pruned = 0;
    for (auto it = tracked_arrays.begin(); it != tracked_arrays.end();) {
      if (it->expired()) { it = tracked_arrays.erase(it); ++pruned; } else { ++c; ++it; }
    }
    for (auto it = tracked_maps.begin(); it != tracked_maps.end();) {
      if (it->expired()) { it = tracked_maps.erase(it); ++pruned; } else { ++c; ++it; }
    }
    for (auto it = tracked_insts.begin(); it != tracked_insts.end();) {
      if (it->expired()) { it = tracked_insts.erase(it); ++pruned; } else { ++c; ++it; }
    }
    gc_freed += pruned;
    size_t est_bytes = c * 64;
    if (est_bytes > gc_peak_bytes) gc_peak_bytes = est_bytes;
    return c;
  }

  size_t gc_collect_now() {
    auto t0 = std::chrono::steady_clock::now();
    size_t live = live_count();
    gc_runs++;
    auto t1 = std::chrono::steady_clock::now();
    gc_last_pause_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    return live;
  }

  std::string gc_report() {
    size_t live = live_count();
    size_t bytes = live * 64;
    return "[Lityx GC] live=" + std::to_string(live) +
           " bytes=" + std::to_string(bytes) +
           " peak=" + std::to_string(gc_peak_bytes) +
           " threshold=" + std::to_string(gc_threshold) +
           " collections=" + std::to_string(gc_runs) +
           " freed=" + std::to_string(gc_freed) +
           " pause_us=" + std::to_string(gc_last_pause_us) +
           " paused=" + (gc_paused ? "true" : "false");
  }

  void validate_package(const Program& prog, const std::string& fpath) {
    std::string stem = file_stem(fpath);
    if (prog.package_path.empty()) {
      throw LxDiagnostic(
          "PackageError",
          "missing package declaration in '" + stem + ".lx'",
          fpath, 1, 1, 1,
          "Every .lx class must start with 'package " + stem + ";' (or 'package ... ." + stem + ";').");
    }
    const std::string& last = prog.package_path.back();
    if (last != stem) {
      throw LxDiagnostic(
          "PackageError",
          "package name '" + last + "' does not match file name '" + stem + ".lx'",
          fpath, prog.pkg_line, prog.pkg_col, static_cast<int>(last.size()),
          "Change the package declaration to 'package " + stem + ";' to match '" + stem + ".lx'.");
    }
  }

  std::shared_ptr<LxCallable> fn_val(std::function<Value(const std::vector<Value>&)> f) {
    return std::make_shared<LxCallable>(LxCallable{std::move(f)});
  }

  static std::shared_ptr<LxMap> make_module() {
    auto m = std::make_shared<LxMap>();
    m->is_module = true;
    return m;
  }

  static bool values_equal(const Value& l, const Value& r) {
    if (l.is_int() && r.is_int()) return std::get<int64_t>(l.v) == std::get<int64_t>(r.v);
    if (l.is_num() && r.is_num()) return l.as_double() == r.as_double();
    if (l.v.index() != r.v.index()) return false;
    if (l.is_null()) return true;
    if (l.is_bool()) return std::get<bool>(l.v) == std::get<bool>(r.v);
    if (l.is_str()) return std::get<std::string>(l.v) == std::get<std::string>(r.v);
    return l.to_str() == r.to_str();
  }

  static void json_escape_str(const std::string& s, std::string& out) {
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

  static void json_dump_val(const Value& val, std::string& out, int indent, int depth) {
    if (val.is_null()) { out += "null"; return; }
    if (val.is_bool()) { out += (std::get<bool>(val.v) ? "true" : "false"); return; }
    if (val.is_int()) { out += std::to_string(std::get<int64_t>(val.v)); return; }
    if (val.is_float()) {
      std::ostringstream oss; oss << std::get<double>(val.v); out += oss.str(); return;
    }
    if (val.is_str()) { json_escape_str(std::get<std::string>(val.v), out); return; }
    if (std::holds_alternative<std::shared_ptr<LxArray>>(val.v)) {
      const auto& items = std::get<std::shared_ptr<LxArray>>(val.v)->items;
      if (items.empty()) { out += "[]"; return; }
      out.push_back('[');
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        json_dump_val(items[i], out, indent, depth + 1);
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back(']');
      return;
    }
    if (std::holds_alternative<std::shared_ptr<LxMap>>(val.v)) {
      const auto& entries = std::get<std::shared_ptr<LxMap>>(val.v)->entries;
      if (entries.empty()) { out += "{}"; return; }
      out.push_back('{');
      size_t i = 0;
      for (const auto& [k, v] : entries) {
        if (i++) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        json_escape_str(k, out);
        out += (indent > 0 ? ": " : ":");
        json_dump_val(v, out, indent, depth + 1);
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back('}');
      return;
    }
    json_escape_str(val.to_str(), out);
  }

  Value parse_json_str(const std::string& src, bool& ok_out) {
    size_t pos = 0;
    auto skip_ws = [&]() {
      while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) pos++;
    };
    auto parse_str_raw = [&](std::string& out) -> bool {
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
              if (cp < 0x80) out.push_back(static_cast<char>(cp));
              else if (cp < 0x800) {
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
    };
    std::function<Value()> parse_val = [&]() -> Value {
      skip_ws();
      if (pos >= src.size()) { ok_out = false; return Value(); }
      char c = src[pos];
      if (c == 'n' && src.compare(pos, 4, "null") == 0) { pos += 4; return Value(); }
      if (c == 't' && src.compare(pos, 4, "true") == 0) { pos += 4; return true; }
      if (c == 'f' && src.compare(pos, 5, "false") == 0) { pos += 5; return false; }
      if (c == '"') {
        std::string s;
        if (!parse_str_raw(s)) { ok_out = false; return Value(); }
        return s;
      }
      if (c == '[') {
        pos++;
        auto arr = std::make_shared<LxArray>();
        skip_ws();
        if (pos < src.size() && src[pos] == ']') { pos++; tracked_arrays.push_back(arr); return arr; }
        while (pos < src.size()) {
          arr->items.push_back(parse_val());
          if (!ok_out) return Value();
          skip_ws();
          if (pos < src.size() && src[pos] == ',') { pos++; continue; }
          if (pos < src.size() && src[pos] == ']') { pos++; tracked_arrays.push_back(arr); return arr; }
          ok_out = false; return Value();
        }
        ok_out = false; return Value();
      }
      if (c == '{') {
        pos++;
        auto mp = std::make_shared<LxMap>();
        skip_ws();
        if (pos < src.size() && src[pos] == '}') { pos++; tracked_maps.push_back(mp); return mp; }
        while (pos < src.size()) {
          skip_ws();
          std::string key;
          if (!parse_str_raw(key)) { ok_out = false; return Value(); }
          skip_ws();
          if (pos >= src.size() || src[pos] != ':') { ok_out = false; return Value(); }
          pos++;
          Value val = parse_val();
          if (!ok_out) return Value();
          mp->entries[key] = std::move(val);
          skip_ws();
          if (pos < src.size() && src[pos] == ',') { pos++; continue; }
          if (pos < src.size() && src[pos] == '}') { pos++; tracked_maps.push_back(mp); return mp; }
          ok_out = false; return Value();
        }
        ok_out = false; return Value();
      }
      if (c == '-' || (c >= '0' && c <= '9')) {
        size_t start = pos;
        bool is_f = false;
        if (src[pos] == '-') pos++;
        if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos]))) { ok_out = false; return Value(); }
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        if (pos < src.size() && src[pos] == '.') {
          is_f = true; pos++;
          while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
          is_f = true; pos++;
          if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) pos++;
          while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        }
        std::string ns = src.substr(start, pos - start);
        if (is_f) return lx_locale::parse_double_c(ns.c_str(), nullptr);
        return static_cast<int64_t>(std::strtoll(ns.c_str(), nullptr, 10));
      }
      ok_out = false;
      return Value();
    };
    ok_out = true;
    Value v = parse_val();
    skip_ws();
    if (pos != src.size()) ok_out = false;
    return v;
  }

  void install_stdlib(const std::shared_ptr<Env>& root) {
    root->vars["print"] = fn_val([](const std::vector<Value>& a) {
      for (const auto& x : a) std::cout << x.to_str() << "\n";
      return Value();
    });
    root->vars["println"] = fn_val([](const std::vector<Value>& a) {
      if (a.empty()) std::cout << "\n";
      else for (const auto& x : a) std::cout << x.to_str() << "\n";
      return Value();
    });
    root->vars["len"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return int64_t(0);
      if (a[0].is_str()) return utf8::char_count(std::get<std::string>(a[0].v));
      if (std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v))
        return int64_t(std::get<std::shared_ptr<LxArray>>(a[0].v)->items.size());
      if (std::holds_alternative<std::shared_ptr<LxMap>>(a[0].v))
        return int64_t(std::get<std::shared_ptr<LxMap>>(a[0].v)->entries.size());
      return int64_t(0);
    });
    root->vars["to_str"] = fn_val([](const std::vector<Value>& a) -> Value {
      return a.empty() ? Value(std::string("")) : Value(a[0].to_str());
    });
    root->vars["to_int"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return int64_t(0);
      if (a[0].is_str()) return int64_t(std::strtoll(std::get<std::string>(a[0].v).c_str(), nullptr, 10));
      return a[0].as_int();
    });
    root->vars["to_float"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return 0.0;
      if (a[0].is_str()) return lx_locale::parse_double_c(std::get<std::string>(a[0].v).c_str(), nullptr);
      return a[0].as_double();
    });
    root->vars["assert"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty() || !a[0].truthy()) {
        std::string msg = a.size() > 1 ? a[1].to_str() : "assertion failed";
        throw ThrowSig{msg};
      }
      return Value();
    });

    auto int_gcd = [](int64_t a, int64_t b) -> int64_t {
      uint64_t x = a < 0 ? (0ULL - static_cast<uint64_t>(a)) : static_cast<uint64_t>(a);
      uint64_t y = b < 0 ? (0ULL - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
      while (y != 0) {
        uint64_t t = x % y;
        x = y;
        y = t;
      }
      return static_cast<int64_t>(x);
    };
    auto int_lcm = [int_gcd](int64_t a, int64_t b) -> int64_t {
      if (a == 0 || b == 0) return 0;
      int64_t g = int_gcd(a, b);
      int64_t ax = a < 0 ? -a : a;
      int64_t by = b < 0 ? -b : b;
      return (ax / g) * by;
    };
    auto make_frac_obj = [int_gcd](int64_t n, int64_t d) -> Value {
      if (d == 0) throw ThrowSig{"Division by zero"};
      if (d < 0) { n = -n; d = -d; }
      auto mp = std::make_shared<LxMap>();
      if (n == 0) {
        mp->entries["num"] = int64_t(0);
        mp->entries["den"] = int64_t(1);
        mp->entries["str"] = std::string("0");
        mp->entries["value"] = 0.0;
        return mp;
      }
      int64_t g = int_gcd(n, d);
      n /= g;
      d /= g;
      mp->entries["num"] = n;
      mp->entries["den"] = d;
      mp->entries["str"] = (d == 1) ? std::to_string(n) : (std::to_string(n) + "/" + std::to_string(d));
      mp->entries["value"] = static_cast<double>(n) / static_cast<double>(d);
      return mp;
    };
    auto parse_int_strict = [](const std::string& raw, int64_t& out) -> bool {
      size_t s = 0, e = raw.size();
      while (s < e && std::isspace(static_cast<unsigned char>(raw[s]))) s++;
      while (e > s && std::isspace(static_cast<unsigned char>(raw[e - 1]))) e--;
      if (s >= e) return false;
      std::string sub = raw.substr(s, e - s);
      size_t i = (sub[0] == '+' || sub[0] == '-') ? 1 : 0;
      if (i >= sub.size()) return false;
      for (; i < sub.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(sub[i]))) return false;
      }
      char* endp = nullptr;
      errno = 0;
      long long v = std::strtoll(sub.c_str(), &endp, 10);
      if (errno != 0 || endp == nullptr || *endp != '\0') return false;
      out = static_cast<int64_t>(v);
      return true;
    };
    auto parse_frac_pair = [parse_int_strict](const std::vector<Value>& a, size_t idx, int64_t& out_n, int64_t& out_d, bool allow_two_args) -> void {
      if (idx >= a.size()) throw ThrowSig{"ValueError: missing fraction argument"};
      if (allow_two_args && a.size() >= idx + 2) {
        out_n = a[idx].as_int();
        out_d = a[idx + 1].as_int();
        if (out_d == 0) throw ThrowSig{"Division by zero"};
        return;
      }
      const Value& v = a[idx];
      if (std::holds_alternative<std::shared_ptr<LxMap>>(v.v)) {
        const auto& m = std::get<std::shared_ptr<LxMap>>(v.v)->entries;
        auto itn = m.find("num");
        auto itd = m.find("den");
        if (itn != m.end() && itd != m.end()) {
          out_n = itn->second.as_int();
          out_d = itd->second.as_int();
          if (out_d == 0) throw ThrowSig{"Division by zero"};
          return;
        }
      }
      if (v.is_str()) {
        std::string txt = std::get<std::string>(v.v);
        size_t sl = txt.find('/');
        if (sl == std::string::npos) {
          if (!parse_int_strict(txt, out_n)) throw ThrowSig{"ValueError: invalid fraction '" + txt + "'"};
          out_d = 1;
          return;
        }
        if (txt.find('/', sl + 1) != std::string::npos) throw ThrowSig{"ValueError: invalid fraction '" + txt + "'"};
        if (!parse_int_strict(txt.substr(0, sl), out_n) || !parse_int_strict(txt.substr(sl + 1), out_d)) {
          throw ThrowSig{"ValueError: invalid fraction '" + txt + "'"};
        }
        if (out_d == 0) throw ThrowSig{"Division by zero"};
        return;
      }
      if (v.is_int()) {
        out_n = v.as_int();
        out_d = 1;
        return;
      }
      if (v.is_float()) {
        double dv = v.as_double();
        if (!std::isfinite(dv)) throw ThrowSig{"ValueError: invalid fraction operand"};
        if (std::floor(dv) == dv) {
          out_n = static_cast<int64_t>(dv);
          out_d = 1;
          return;
        }
        throw ThrowSig{"ValueError: use math.frac_from_float() for floating-point numbers"};
      }
      throw ThrowSig{"ValueError: invalid fraction input"};
    };
    auto read_num_list = [](const std::vector<Value>& a, const char* fn_name) -> std::vector<double> {
      if (a.empty() || !std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v)) {
        throw ThrowSig{std::string("TypeError: math.") + fn_name + "() expects a list"};
      }
      const auto& items = std::get<std::shared_ptr<LxArray>>(a[0].v)->items;
      std::vector<double> vals;
      vals.reserve(items.size());
      for (const auto& it : items) vals.push_back(it.as_double());
      return vals;
    };

    auto math_mod = make_module();
    math_mod->entries["PI"] = 3.14159265358979323846;
    math_mod->entries["E"] = 2.71828182845904523536;
    math_mod->entries["add"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() + a[1].as_double()) : Value(a[0].as_int() + a[1].as_int()); });
    math_mod->entries["sub"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() - a[1].as_double()) : Value(a[0].as_int() - a[1].as_int()); });
    math_mod->entries["mul"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() * a[1].as_double()) : Value(a[0].as_int() * a[1].as_int()); });
    math_mod->entries["div"] = fn_val([](const auto& a) -> Value {
      if (a[1].as_double() == 0.0) throw ThrowSig{"Division by zero"};
      return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() / a[1].as_double()) : Value(a[0].as_int() / a[1].as_int());
    });
    math_mod->entries["mod"] = fn_val([](const auto& a) -> Value {
      if (a[1].as_int() == 0) throw ThrowSig{"Modulo by zero"};
      return a[0].as_int() % a[1].as_int();
    });
    math_mod->entries["fadd"] = fn_val([](const auto& a) -> Value { return a[0].as_double() + a[1].as_double(); });
    math_mod->entries["fsub"] = fn_val([](const auto& a) -> Value { return a[0].as_double() - a[1].as_double(); });
    math_mod->entries["fmul"] = fn_val([](const auto& a) -> Value { return a[0].as_double() * a[1].as_double(); });
    math_mod->entries["fdiv"] = fn_val([](const auto& a) -> Value { return a[0].as_double() / a[1].as_double(); });
    math_mod->entries["pow"] = fn_val([](const auto& a) -> Value { return std::pow(a[0].as_double(), a[1].as_double()); });
    math_mod->entries["sqrt"] = fn_val([](const auto& a) -> Value { return std::sqrt(a[0].as_double()); });
    math_mod->entries["cbrt"] = fn_val([](const auto& a) -> Value { return std::cbrt(a[0].as_double()); });
    math_mod->entries["abs"] = fn_val([](const auto& a) -> Value { return a[0].is_float() ? Value(std::fabs(a[0].as_double())) : Value(static_cast<int64_t>(std::llabs(a[0].as_int()))); });
    math_mod->entries["fabs"] = fn_val([](const auto& a) -> Value { return std::fabs(a[0].as_double()); });
    math_mod->entries["sign"] = fn_val([](const auto& a) -> Value {
      double x = a[0].as_double();
      return int64_t(x > 0.0 ? 1 : (x < 0.0 ? -1 : 0));
    });
    math_mod->entries["min"] = fn_val([](const auto& a) -> Value {
      return (a[0].is_float() || a[1].is_float()) ? Value(std::min(a[0].as_double(), a[1].as_double())) : Value(std::min(a[0].as_int(), a[1].as_int()));
    });
    math_mod->entries["max"] = fn_val([](const auto& a) -> Value {
      return (a[0].is_float() || a[1].is_float()) ? Value(std::max(a[0].as_double(), a[1].as_double())) : Value(std::max(a[0].as_int(), a[1].as_int()));
    });
    math_mod->entries["clamp"] = fn_val([](const auto& a) -> Value {
      return (a[0].is_float() || a[1].is_float() || a[2].is_float())
          ? Value(std::clamp(a[0].as_double(), a[1].as_double(), a[2].as_double()))
          : Value(std::clamp(a[0].as_int(), a[1].as_int(), a[2].as_int()));
    });
    math_mod->entries["sin"] = fn_val([](const auto& a) -> Value { return std::sin(a[0].as_double()); });
    math_mod->entries["cos"] = fn_val([](const auto& a) -> Value { return std::cos(a[0].as_double()); });
    math_mod->entries["tan"] = fn_val([](const auto& a) -> Value { return std::tan(a[0].as_double()); });
    math_mod->entries["log"] = fn_val([](const auto& a) -> Value { return std::log(a[0].as_double()); });
    math_mod->entries["log10"] = fn_val([](const auto& a) -> Value { return std::log10(a[0].as_double()); });
    math_mod->entries["log2"] = fn_val([](const auto& a) -> Value { return std::log2(a[0].as_double()); });
    math_mod->entries["exp"] = fn_val([](const auto& a) -> Value { return std::exp(a[0].as_double()); });
    math_mod->entries["deg"] = fn_val([](const auto& a) -> Value { return a[0].as_double() * (180.0 / 3.14159265358979323846); });
    math_mod->entries["rad"] = fn_val([](const auto& a) -> Value { return a[0].as_double() * (3.14159265358979323846 / 180.0); });
    math_mod->entries["floor"] = fn_val([](const auto& a) -> Value { return std::floor(a[0].as_double()); });
    math_mod->entries["ceil"] = fn_val([](const auto& a) -> Value { return std::ceil(a[0].as_double()); });
    math_mod->entries["round"] = fn_val([](const auto& a) -> Value { return std::round(a[0].as_double()); });
    math_mod->entries["hypot"] = fn_val([](const auto& a) -> Value { return std::hypot(a[0].as_double(), a[1].as_double()); });
    math_mod->entries["gcd"] = fn_val([int_gcd](const auto& a) -> Value { return int_gcd(a[0].as_int(), a[1].as_int()); });
    math_mod->entries["lcm"] = fn_val([int_lcm](const auto& a) -> Value { return int_lcm(a[0].as_int(), a[1].as_int()); });
    math_mod->entries["factorial"] = fn_val([](const auto& a) -> Value {
      int64_t n = a[0].as_int();
      if (n < 0 || n > 20) throw ThrowSig{"ValueError: factorial argument must be between 0 and 20"};
      int64_t r = 1;
      for (int64_t i = 2; i <= n; ++i) r *= i;
      return r;
    });
    math_mod->entries["perm"] = fn_val([](const auto& a) -> Value {
      int64_t n = a[0].as_int(), k = a[1].as_int();
      if (n < 0) throw ThrowSig{"ValueError: perm argument n must be >= 0"};
      if (k < 0 || k > n) return int64_t(0);
      int64_t r = 1;
      for (int64_t i = 0; i < k; ++i) r *= (n - i);
      return r;
    });
    math_mod->entries["comb"] = fn_val([int_gcd](const auto& a) -> Value {
      int64_t n = a[0].as_int(), k = a[1].as_int();
      if (n < 0) throw ThrowSig{"ValueError: comb argument n must be >= 0"};
      if (k < 0 || k > n) return int64_t(0);
      if (k > n - k) k = n - k;
      int64_t num = 1, den = 1;
      for (int64_t i = 1; i <= k; ++i) {
        num *= (n - k + i);
        den *= i;
        int64_t g = int_gcd(num, den);
        num /= g;
        den /= g;
      }
      return num / den;
    });
    math_mod->entries["is_prime"] = fn_val([](const auto& a) -> Value {
      int64_t n = a[0].as_int();
      if (n < 2) return false;
      if (n == 2 || n == 3) return true;
      if (n % 2 == 0 || n % 3 == 0) return false;
      for (int64_t i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
      }
      return true;
    });
    math_mod->entries["sum"] = fn_val([read_num_list](const auto& a) -> Value {
      auto vals = read_num_list(a, "sum");
      double s = 0.0;
      bool any_float = false;
      const auto& items = std::get<std::shared_ptr<LxArray>>(a[0].v)->items;
      for (const auto& it : items) if (it.is_float()) any_float = true;
      for (double v : vals) s += v;
      return any_float ? Value(s) : Value(static_cast<int64_t>(std::llround(s)));
    });
    math_mod->entries["mean"] = fn_val([read_num_list](const auto& a) -> Value {
      auto vals = read_num_list(a, "mean");
      if (vals.empty()) throw ThrowSig{"ValueError: mean() of empty list"};
      double s = 0.0;
      for (double v : vals) s += v;
      return s / static_cast<double>(vals.size());
    });
    math_mod->entries["median"] = fn_val([read_num_list](const auto& a) -> Value {
      auto vals = read_num_list(a, "median");
      if (vals.empty()) throw ThrowSig{"ValueError: median() of empty list"};
      std::sort(vals.begin(), vals.end());
      size_t mid = vals.size() / 2;
      return (vals.size() % 2 == 1) ? vals[mid] : (vals[mid - 1] + vals[mid]) * 0.5;
    });
    math_mod->entries["frac"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n = 0, d = 1;
      parse_frac_pair(a, 0, n, d, true);
      return make_frac_obj(n, d);
    });
    math_mod->entries["frac_simplify"] = math_mod->entries["frac"];
    math_mod->entries["frac_add"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      return make_frac_obj(n1 * d2 + n2 * d1, d1 * d2);
    });
    math_mod->entries["frac_sub"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      return make_frac_obj(n1 * d2 - n2 * d1, d1 * d2);
    });
    math_mod->entries["frac_mul"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      return make_frac_obj(n1 * n2, d1 * d2);
    });
    math_mod->entries["frac_div"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      if (n2 == 0) throw ThrowSig{"Division by zero"};
      return make_frac_obj(n1 * d2, d1 * n2);
    });
    math_mod->entries["frac_eq"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      auto f1 = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n1, d1).v);
      auto f2 = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n2, d2).v);
      return f1->entries["num"].as_int() == f2->entries["num"].as_int() &&
             f1->entries["den"].as_int() == f2->entries["den"].as_int();
    });
    math_mod->entries["frac_cmp"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n1 = 0, d1 = 1, n2 = 0, d2 = 1;
      parse_frac_pair(a, 0, n1, d1, false);
      parse_frac_pair(a, 1, n2, d2, false);
      auto f1 = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n1, d1).v);
      auto f2 = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n2, d2).v);
      __int128 lhs = static_cast<__int128>(f1->entries["num"].as_int()) * static_cast<__int128>(f2->entries["den"].as_int());
      __int128 rhs = static_cast<__int128>(f2->entries["num"].as_int()) * static_cast<__int128>(f1->entries["den"].as_int());
      return int64_t(lhs < rhs ? -1 : (lhs > rhs ? 1 : 0));
    });
    math_mod->entries["frac_to_float"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n = 0, d = 1;
      parse_frac_pair(a, 0, n, d, false);
      auto f = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n, d).v);
      return f->entries["value"];
    });
    math_mod->entries["frac_to_str"] = fn_val([parse_frac_pair, make_frac_obj](const auto& a) -> Value {
      int64_t n = 0, d = 1;
      parse_frac_pair(a, 0, n, d, false);
      auto f = std::get<std::shared_ptr<LxMap>>(make_frac_obj(n, d).v);
      return f->entries["str"];
    });
    math_mod->entries["frac_from_float"] = fn_val([make_frac_obj](const auto& a) -> Value {
      double val = a[0].as_double();
      int64_t max_den = a.size() > 1 ? std::max<int64_t>(1, a[1].as_int()) : 10000;
      if (!std::isfinite(val)) throw ThrowSig{"ValueError: cannot convert non-finite float to fraction"};
      bool neg = val < 0.0;
      val = std::fabs(val);
      int64_t h1 = 1, h2 = 0, k1 = 0, k2 = 1;
      double b = val;
      for (int i = 0; i < 64; ++i) {
        double a_fl = std::floor(b);
        int64_t ai = static_cast<int64_t>(a_fl);
        int64_t h = ai * h1 + h2;
        int64_t k = ai * k1 + k2;
        if (k > max_den) break;
        h2 = h1; h1 = h;
        k2 = k1; k1 = k;
        double rem = b - a_fl;
        if (rem < 1e-12) break;
        b = 1.0 / rem;
      }
      return make_frac_obj(neg ? -h1 : h1, k1);
    });
    math_mod->entries["rand"] = fn_val([](const auto&) -> Value {
      std::uniform_real_distribution<double> d(0.0, 1.0); return d(rng());
    });
    math_mod->entries["rand_int"] = fn_val([](const auto& a) -> Value {
      std::uniform_int_distribution<int64_t> d(a[0].as_int(), a[1].as_int()); return d(rng());
    });
    root->vars["math"] = math_mod;

    auto resolve_lx_path = [this](const std::string& raw) -> std::string {
      if (raw.empty()) return raw;
      std::error_code ec;
      fs::path p(raw);
      if (p.is_absolute()) return raw;
      std::vector<fs::path> dirs;
      if (!entry_file.empty()) {
        fs::path ed = fs::absolute(fs::path(entry_file), ec).parent_path();
        if (!ec && !ed.empty()) dirs.push_back(ed);
      }
      if (!current_file.empty()) {
        ec.clear();
        fs::path cd = fs::absolute(fs::path(current_file), ec).parent_path();
        if (!ec && !cd.empty()) {
          bool dup = false;
          for (const auto& d : dirs) if (d == cd) dup = true;
          if (!dup) dirs.push_back(cd);
        }
      }
      for (const auto& d : dirs) {
        fs::path cand = d / p;
        ec.clear();
        if (fs::exists(cand, ec) && !ec) return cand.string();
      }
      return raw;
    };
    auto split_file_lines = [](const std::string& text) -> std::vector<std::string> {
      std::vector<std::string> out;
      if (text.empty()) return out;
      size_t start = 0;
      while (start <= text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
          if (start < text.size()) {
            std::string line = text.substr(start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            out.push_back(std::move(line));
          }
          break;
        }
        std::string line = text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(std::move(line));
        start = nl + 1;
      }
      return out;
    };
    auto count_non_overlapping = [](const std::string& hay, const std::string& needle) -> int64_t {
      if (needle.empty()) return 0;
      int64_t count = 0;
      size_t pos = 0;
      while (true) {
        size_t idx = hay.find(needle, pos);
        if (idx == std::string::npos) break;
        ++count;
        pos = idx + needle.size();
      }
      return count;
    };
    auto run_file_search = [resolve_lx_path, split_file_lines, count_non_overlapping](const std::vector<Value>& a) -> std::shared_ptr<LxMap> {
      std::string req = a.empty() ? "" : a[0].to_str();
      std::string resolved = resolve_lx_path(req);
      bool case_sensitive = (a.size() >= 3) ? a[2].truthy() : true;
      std::vector<std::string> terms;
      if (a.size() >= 2) {
        if (std::holds_alternative<std::shared_ptr<LxArray>>(a[1].v)) {
          for (const auto& it : std::get<std::shared_ptr<LxArray>>(a[1].v)->items) {
            terms.push_back(it.to_str());
          }
        } else if (!std::holds_alternative<std::monostate>(a[1].v)) {
          terms.push_back(a[1].to_str());
        }
      }
      auto out = std::make_shared<LxMap>();
      out->entries["path"] = req;
      out->entries["resolved_path"] = resolved;
      std::ifstream ifs(resolved, std::ios::binary);
      if (!ifs) {
        out->entries["found"] = false;
        out->entries["total_lines"] = int64_t(0);
        out->entries["total_matches"] = int64_t(0);
        out->entries["results"] = std::make_shared<LxArray>();
        return out;
      }
      std::ostringstream oss;
      oss << ifs.rdbuf();
      auto lines = split_file_lines(oss.str());
      std::vector<std::string> norm_lines;
      if (!case_sensitive) {
        norm_lines.reserve(lines.size());
        for (const auto& l : lines) norm_lines.push_back(utf8::lower_tr(l));
      }
      const auto& scan_lines = case_sensitive ? lines : norm_lines;
      int64_t total_matches = 0;
      auto results = std::make_shared<LxArray>();
      for (const auto& term : terms) {
        std::string needle = case_sensitive ? term : utf8::lower_tr(term);
        int64_t term_count = 0;
        auto matched_lines = std::make_shared<LxArray>();
        auto line_counts = std::make_shared<LxMap>();
        if (!needle.empty()) {
          for (size_t i = 0; i < scan_lines.size(); ++i) {
            int64_t c = count_non_overlapping(scan_lines[i], needle);
            if (c > 0) {
              int64_t ln = static_cast<int64_t>(i + 1);
              term_count += c;
              matched_lines->items.push_back(ln);
              line_counts->entries[std::to_string(ln)] = c;
            }
          }
        }
        total_matches += term_count;
        auto item = std::make_shared<LxMap>();
        item->entries["term"] = term;
        item->entries["count"] = term_count;
        item->entries["lines"] = matched_lines;
        item->entries["line_counts"] = line_counts;
        results->items.push_back(item);
      }
      out->entries["found"] = true;
      out->entries["total_lines"] = static_cast<int64_t>(lines.size());
      out->entries["total_matches"] = total_matches;
      out->entries["results"] = results;
      return out;
    };

    auto io_mod = make_module();
    io_mod->entries["read_file"] = fn_val([resolve_lx_path](const auto& a) -> Value {
      std::string rp = resolve_lx_path(a[0].to_str());
      std::ifstream ifs(rp, std::ios::binary);
      if (!ifs) return std::string("");
      std::ostringstream oss; oss << ifs.rdbuf(); return oss.str();
    });
    io_mod->entries["read_lines"] = fn_val([resolve_lx_path, split_file_lines](const auto& a) -> Value {
      auto arr = std::make_shared<LxArray>();
      std::string rp = resolve_lx_path(a[0].to_str());
      std::ifstream ifs(rp, std::ios::binary);
      if (!ifs) return arr;
      std::ostringstream oss; oss << ifs.rdbuf();
      for (auto& ln : split_file_lines(oss.str())) arr->items.push_back(std::move(ln));
      return arr;
    });
    io_mod->entries["write_file"] = fn_val([](const auto& a) -> Value {
      std::ofstream ofs(a[0].to_str(), std::ios::binary);
      if (!ofs) return false;
      ofs << a[1].to_str();
      return ofs.good();
    });
    io_mod->entries["exists"] = fn_val([resolve_lx_path](const auto& a) -> Value {
      std::string rp = resolve_lx_path(a[0].to_str());
      std::ifstream ifs(rp); return ifs.good();
    });
    io_mod->entries["search"] = fn_val([run_file_search](const auto& a) -> Value {
      return run_file_search(a);
    });
    io_mod->entries["search_report"] = fn_val([run_file_search](const auto& a) -> Value {
      auto res = run_file_search(a);
      if (!res->entries["found"].truthy()) {
        std::cout << "Dosya bulunamadı: " << res->entries["path"].to_str() << "\n";
        return res;
      }
      std::cout << "=== Dosya Tarama Raporu: " << res->entries["path"].to_str()
                << " (" << res->entries["total_lines"].as_int() << " satır) ===\n";
      const auto& items = std::get<std::shared_ptr<LxArray>>(res->entries["results"].v)->items;
      for (const auto& it : items) {
        const auto& m = std::get<std::shared_ptr<LxMap>>(it.v)->entries;
        std::string term = m.at("term").to_str();
        int64_t count = m.at("count").as_int();
        if (count > 0) {
          std::cout << "'" << term << "': " << count << " adet | Satırlar: ";
          const auto& lines = std::get<std::shared_ptr<LxArray>>(m.at("lines").v)->items;
          for (size_t i = 0; i < lines.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << lines[i].as_int();
          }
          std::cout << "\n";
        } else {
          std::cout << "'" << term << "': 0 adet | Bulunamadı\n";
        }
      }
      std::cout << "Toplam eşleşme: " << res->entries["total_matches"].as_int() << "\n";
      return res;
    });
    io_mod->entries["input"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) std::cout << a[0].to_str() << std::flush;
      std::string line; std::getline(std::cin, line); return line;
    });
    root->vars["io"] = io_mod;
    root->vars["input"] = io_mod->entries["input"];

    auto gc_mod = make_module();
    gc_mod->entries["collect"] = fn_val([this](const auto&) -> Value { gc_collect_now(); return Value(); });
    gc_mod->entries["stats"] = fn_val([this](const auto&) -> Value {
      std::cout << gc_report() << "\n";
      return Value();
    });
    gc_mod->entries["report"] = fn_val([this](const auto&) -> Value { return gc_report(); });
    gc_mod->entries["live_count"] = fn_val([this](const auto&) -> Value { return static_cast<int64_t>(live_count()); });
    gc_mod->entries["bytes"] = fn_val([this](const auto&) -> Value { return static_cast<int64_t>(live_count() * 64); });
    gc_mod->entries["peak_bytes"] = fn_val([this](const auto&) -> Value { live_count(); return static_cast<int64_t>(gc_peak_bytes); });
    gc_mod->entries["total_freed"] = fn_val([this](const auto&) -> Value { live_count(); return static_cast<int64_t>(gc_freed); });
    gc_mod->entries["collections"] = fn_val([this](const auto&) -> Value { return static_cast<int64_t>(gc_runs); });
    gc_mod->entries["pause"] = fn_val([this](const auto&) -> Value { gc_paused = true; return Value(); });
    gc_mod->entries["resume"] = fn_val([this](const auto&) -> Value {
      gc_paused = false;
      if (live_count() * 64 >= gc_threshold) gc_collect_now();
      return Value();
    });
    gc_mod->entries["is_paused"] = fn_val([this](const auto&) -> Value { return gc_paused; });
    gc_mod->entries["set_threshold"] = fn_val([this](const auto& a) -> Value {
      int64_t v = a.empty() ? 0 : a[0].as_int();
      constexpr size_t min_t = 64u * 1024u;
      gc_threshold = (v > 0 && static_cast<size_t>(v) > min_t) ? static_cast<size_t>(v) : min_t;
      return Value();
    });
    root->vars["gc"] = gc_mod;

    auto sys_mod = make_module();
    sys_mod->entries["clock"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
    });
    sys_mod->entries["sleep"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(a[0].as_int()));
      return Value();
    });
    sys_mod->entries["exit"] = fn_val([](const auto& a) -> Value {
      std::exit(a.empty() ? 0 : static_cast<int>(a[0].as_int()));
      return Value();
    });
    root->vars["sys"] = sys_mod;

    // ---- random ----
    auto random_mod = make_module();
    random_mod->entries["seed"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) rng().seed(static_cast<uint64_t>(a[0].as_int()));
      return Value();
    });
    random_mod->entries["int"] = fn_val([](const auto& a) -> Value {
      int64_t lo = a.size() > 0 ? a[0].as_int() : 0;
      int64_t hi = a.size() > 1 ? a[1].as_int() : 100;
      if (hi < lo) std::swap(lo, hi);
      std::uniform_int_distribution<int64_t> d(lo, hi);
      return d(rng());
    });
    random_mod->entries["float"] = fn_val([](const auto&) -> Value {
      std::uniform_real_distribution<double> d(0.0, 1.0);
      return d(rng());
    });
    random_mod->entries["range"] = fn_val([](const auto& a) -> Value {
      double lo = a.size() > 0 ? a[0].as_double() : 0.0;
      double hi = a.size() > 1 ? a[1].as_double() : 1.0;
      if (hi < lo) std::swap(lo, hi);
      std::uniform_real_distribution<double> d(lo, hi);
      return d(rng());
    });
    random_mod->entries["bool"] = fn_val([](const auto&) -> Value {
      return (rng()() & 1ULL) != 0;
    });
    random_mod->entries["chance"] = fn_val([](const auto& a) -> Value {
      double p = a.empty() ? 0.5 : a[0].as_double();
      std::uniform_real_distribution<double> d(0.0, 1.0);
      return d(rng()) < p;
    });
    random_mod->entries["uuid"] = fn_val([](const auto&) -> Value {
      uint64_t a_u = (rng()() & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
      uint64_t b_u = (rng()() & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx",
                    static_cast<unsigned int>((a_u >> 32) & 0xFFFFFFFF),
                    static_cast<unsigned int>((a_u >> 16) & 0xFFFF),
                    static_cast<unsigned int>(a_u & 0xFFFF),
                    static_cast<unsigned int>((b_u >> 48) & 0xFFFF),
                    static_cast<unsigned long long>(b_u & 0xFFFFFFFFFFFFULL));
      return std::string(buf);
    });
    random_mod->entries["choice"] = fn_val([](const auto& a) -> Value {
      if (a.empty() || !std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v)) return Value();
      auto arr = std::get<std::shared_ptr<LxArray>>(a[0].v);
      if (arr->items.empty()) return Value();
      std::uniform_int_distribution<size_t> d(0, arr->items.size() - 1);
      return arr->items[d(rng())];
    });
    random_mod->entries["shuffle"] = fn_val([](const auto& a) -> Value {
      if (a.empty() || !std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v)) return Value();
      auto arr = std::get<std::shared_ptr<LxArray>>(a[0].v);
      for (size_t i = arr->items.size(); i > 1; --i) {
        std::uniform_int_distribution<size_t> d(0, i - 1);
        std::swap(arr->items[i - 1], arr->items[d(rng())]);
      }
      return arr;
    });
    root->vars["random"] = random_mod;

    // ---- time ----
    auto format_utc = [](int64_t unix_ms, bool iso) -> std::string {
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
    };
    auto time_mod = make_module();
    time_mod->entries["now"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["unix"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<seconds>(system_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["mono_ns"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["mono_ms"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["sleep"] = fn_val([](const auto& a) -> Value {
      if (!a.empty() && a[0].as_int() > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(a[0].as_int()));
      return Value();
    });
    time_mod->entries["iso"] = fn_val([format_utc](const auto&) -> Value {
      using namespace std::chrono;
      int64_t ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
      return format_utc(ms, true);
    });
    time_mod->entries["format"] = fn_val([format_utc](const auto& a) -> Value {
      int64_t ms = a.empty() ? 0 : a[0].as_int();
      return format_utc(ms, false);
    });
    root->vars["time"] = time_mod;

    // ---- os ----
    auto run_exec = [](const std::string& cmd) -> std::string {
#ifdef _WIN32
      FILE* pipe = _popen(cmd.c_str(), "r");
#else
      FILE* pipe = popen(cmd.c_str(), "r");
#endif
      if (!pipe) return "";
      std::string out;
      char buf[512];
      while (std::fgets(buf, sizeof(buf), pipe) != nullptr) out += buf;
#ifdef _WIN32
      _pclose(pipe);
#else
      pclose(pipe);
#endif
      while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
      return out;
    };

    auto os_mod = make_module();
    os_mod->entries["name"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      return std::string("windows");
#elif defined(__APPLE__)
      return std::string("macos");
#else
      return std::string("linux");
#endif
    });
    os_mod->entries["arch"] = fn_val([](const auto&) -> Value {
#if defined(__x86_64__) || defined(_M_X64)
      return std::string("x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
      return std::string("arm64");
#elif defined(__i386__) || defined(_M_IX86)
      return std::string("x86");
#else
      return std::string("unknown");
#endif
    });
    os_mod->entries["cpu_count"] = fn_val([](const auto&) -> Value {
      unsigned int n = std::thread::hardware_concurrency();
      return static_cast<int64_t>(n > 0 ? n : 1);
    });
    os_mod->entries["memory_mb"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      MEMORYSTATUSEX st{};
      st.dwLength = sizeof(st);
      if (GlobalMemoryStatusEx(&st)) return static_cast<int64_t>(st.ullTotalPhys / (1024ULL * 1024ULL));
      return int64_t(0);
#else
      std::ifstream ifs("/proc/meminfo");
      std::string k, u;
      uint64_t kb = 0;
      while (ifs >> k >> kb >> u) {
        if (k == "MemTotal:") return static_cast<int64_t>(kb / 1024ULL);
      }
      return int64_t(0);
#endif
    });
    os_mod->entries["hostname"] = fn_val([](const auto&) -> Value {
      char buf[256]{};
#ifdef _WIN32
      DWORD sz = sizeof(buf);
      if (GetComputerNameA(buf, &sz)) return std::string(buf);
#else
      if (gethostname(buf, sizeof(buf)) == 0) return std::string(buf);
#endif
      return std::string("localhost");
    });
    os_mod->entries["user"] = fn_val([](const auto&) -> Value {
      const char* u = std::getenv("USER");
      if (!u) u = std::getenv("USERNAME");
      return std::string(u ? u : "user");
    });
    os_mod->entries["cwd"] = fn_val([](const auto&) -> Value {
      std::error_code ec;
      auto p = fs::current_path(ec);
      return ec ? std::string(".") : p.string();
    });
    os_mod->entries["env"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      const char* v = std::getenv(a[0].to_str().c_str());
      return std::string(v ? v : "");
    });
    os_mod->entries["set_env"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return false;
#ifdef _WIN32
      return _putenv_s(a[0].to_str().c_str(), a[1].to_str().c_str()) == 0;
#else
      return setenv(a[0].to_str().c_str(), a[1].to_str().c_str(), 1) == 0;
#endif
    });
    os_mod->entries["pid"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      return static_cast<int64_t>(_getpid());
#else
      return static_cast<int64_t>(getpid());
#endif
    });
    os_mod->entries["read_file"] = io_mod->entries["read_file"];
    os_mod->entries["read_lines"] = io_mod->entries["read_lines"];
    os_mod->entries["write_file"] = io_mod->entries["write_file"];
    os_mod->entries["exists"] = io_mod->entries["exists"];
    os_mod->entries["search"] = io_mod->entries["search"];
    os_mod->entries["search_report"] = io_mod->entries["search_report"];
    os_mod->entries["append_file"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return false;
      std::ofstream ofs(a[0].to_str(), std::ios::binary | std::ios::app);
      if (!ofs) return false;
      ofs << a[1].to_str();
      return ofs.good();
    });
    os_mod->entries["is_dir"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::is_directory(a[0].to_str(), ec);
    });
    os_mod->entries["is_file"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::is_regular_file(a[0].to_str(), ec);
    });
    os_mod->entries["file_size"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return int64_t(-1);
      std::error_code ec;
      auto sz = fs::file_size(a[0].to_str(), ec);
      return ec ? int64_t(-1) : static_cast<int64_t>(sz);
    });
    os_mod->entries["mkdir"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      fs::create_directories(a[0].to_str(), ec);
      return !ec;
    });
    os_mod->entries["remove"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::remove_all(a[0].to_str(), ec) > 0;
    });
    os_mod->entries["list_dir"] = fn_val([this](const auto& a) -> Value {
      auto arr = std::make_shared<LxArray>();
      if (!a.empty()) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(a[0].to_str(), ec)) {
          arr->items.push_back(entry.path().filename().string());
        }
      }
      tracked_arrays.push_back(arr);
      return arr;
    });
    os_mod->entries["exec"] = fn_val([run_exec](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      return run_exec(a[0].to_str());
    });
    os_mod->entries["exec_code"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return int64_t(-1);
      return static_cast<int64_t>(std::system(a[0].to_str().c_str()));
    });
    root->vars["os"] = os_mod;

    // ---- json ----
    auto json_mod = make_module();
    json_mod->entries["parse"] = fn_val([this](const auto& a) -> Value {
      if (a.empty()) return Value();
      bool ok = true;
      Value v = parse_json_str(a[0].to_str(), ok);
      if (!ok) throw ThrowSig{"JSONError: invalid JSON input"};
      return v;
    });
    json_mod->entries["stringify"] = fn_val([](const auto& a) -> Value {
      std::string out;
      if (!a.empty()) json_dump_val(a[0], out, 0, 0);
      else out = "null";
      return out;
    });
    json_mod->entries["pretty"] = fn_val([](const auto& a) -> Value {
      std::string out;
      if (!a.empty()) json_dump_val(a[0], out, 2, 0);
      else out = "null";
      return out;
    });
    json_mod->entries["valid"] = fn_val([this](const auto& a) -> Value {
      if (a.empty()) return false;
      bool ok = true;
      (void)parse_json_str(a[0].to_str(), ok);
      return ok;
    });
    root->vars["json"] = json_mod;

    // ---- http ----
    auto ensure_wsa = []() {
#ifdef _WIN32
      static bool inited = false;
      if (!inited) { WSADATA w{}; WSAStartup(MAKEWORD(2, 2), &w); inited = true; }
#endif
    };
    auto parse_http_raw = [this](const std::string& raw) -> Value {
      auto mp = std::make_shared<LxMap>();
      tracked_maps.push_back(mp);
      size_t hdr_end = raw.find("\r\n\r\n");
      size_t sep = 4;
      if (hdr_end == std::string::npos) { hdr_end = raw.find("\n\n"); sep = 2; }
      std::string head = (hdr_end == std::string::npos) ? raw : raw.substr(0, hdr_end);
      std::string body = (hdr_end == std::string::npos) ? "" : raw.substr(hdr_end + sep);
      int64_t status = 0;
      std::istringstream iss(head);
      std::string line;
      if (std::getline(iss, line)) {
        size_t sp = line.find(' ');
        if (sp != std::string::npos) status = std::atoi(line.c_str() + sp + 1);
      }
      auto hdrs = std::make_shared<LxMap>();
      tracked_maps.push_back(hdrs);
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
          hdrs->entries[k] = v;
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
      mp->entries["status"] = status;
      mp->entries["ok"] = (status >= 200 && status < 400);
      mp->entries["body"] = body;
      mp->entries["headers"] = hdrs;
      return mp;
    };
    auto do_http_req = [this, ensure_wsa, run_exec, parse_http_raw](
                           const std::string& method, const std::string& u_str,
                           const std::string& b_str, const std::shared_ptr<LxMap>& hdrs) -> Value {
      ensure_wsa();
      auto make_err = [&](const std::string& msg) -> Value {
        auto mp = std::make_shared<LxMap>();
        tracked_maps.push_back(mp);
        mp->entries["status"] = int64_t(0);
        mp->entries["ok"] = false;
        mp->entries["body"] = msg;
        mp->entries["headers"] = std::make_shared<LxMap>();
        return mp;
      };
      std::string scheme = "http", host, port = "80", path = "/";
      size_t sp = u_str.find("://");
      size_t rs = 0;
      if (sp != std::string::npos) { scheme = u_str.substr(0, sp); rs = sp + 3; }
      size_t sl = u_str.find('/', rs);
      std::string hp = (sl == std::string::npos) ? u_str.substr(rs) : u_str.substr(rs, sl - rs);
      path = (sl == std::string::npos) ? "/" : u_str.substr(sl);
      size_t cp = hp.rfind(':');
      if (cp != std::string::npos) { host = hp.substr(0, cp); port = hp.substr(cp + 1); }
      else { host = hp; port = (scheme == "https") ? "443" : "80"; }
      if (host.empty()) return make_err("Invalid URL");
      if (scheme == "https") {
        std::string cmd = "curl -sS -i -X " + method + " \"" + u_str + "\"";
        if (!b_str.empty()) cmd += " -d '" + b_str + "'";
        return parse_http_raw(run_exec(cmd));
      }
      struct addrinfo hints{}, *res = nullptr;
      hints.ai_family = AF_UNSPEC;
      hints.ai_socktype = SOCK_STREAM;
      if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        return make_err("DNS resolution failed");
      }
#ifdef _WIN32
      SOCKET sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
      bool invalid = (sock == INVALID_SOCKET);
#else
      int sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
      bool invalid = (sock < 0);
#endif
      if (invalid) { freeaddrinfo(res); return make_err("Socket error"); }
      if (connect(sock, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        freeaddrinfo(res);
        return make_err("Connection refused");
      }
      freeaddrinfo(res);
      std::ostringstream req;
      req << method << " " << path << " HTTP/1.1\r\n"
          << "Host: " << host << ":" << port << "\r\n"
          << "User-Agent: Lityx/1.0\r\n"
          << "Connection: close\r\n";
      bool has_ct = false;
      if (hdrs) {
        for (const auto& [hk, hv] : hdrs->entries) {
          if (hk == "Content-Type" || hk == "content-type") has_ct = true;
          req << hk << ": " << hv.to_str() << "\r\n";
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
      return parse_http_raw(raw);
    };

    auto http_mod = make_module();
    http_mod->entries["request"] = fn_val([do_http_req](const auto& a) -> Value {
      std::string m = a.size() > 0 ? a[0].to_str() : "GET";
      std::string u = a.size() > 1 ? a[1].to_str() : "";
      std::string b = a.size() > 2 ? a[2].to_str() : "";
      std::shared_ptr<LxMap> h = (a.size() > 3 && std::holds_alternative<std::shared_ptr<LxMap>>(a[3].v))
                                     ? std::get<std::shared_ptr<LxMap>>(a[3].v)
                                     : nullptr;
      return do_http_req(m, u, b, h);
    });
    http_mod->entries["get"] = fn_val([do_http_req](const auto& a) -> Value {
      return do_http_req("GET", a.empty() ? "" : a[0].to_str(), "", nullptr);
    });
    http_mod->entries["post"] = fn_val([do_http_req](const auto& a) -> Value {
      auto h = std::make_shared<LxMap>();
      if (a.size() > 2 && !a[2].to_str().empty()) h->entries["Content-Type"] = a[2].to_str();
      return do_http_req("POST", a.size() > 0 ? a[0].to_str() : "", a.size() > 1 ? a[1].to_str() : "", h);
    });
    http_mod->entries["download"] = fn_val([do_http_req](const auto& a) -> Value {
      if (a.size() < 2) return false;
      Value res = do_http_req("GET", a[0].to_str(), "", nullptr);
      if (!std::holds_alternative<std::shared_ptr<LxMap>>(res.v)) return false;
      auto mp = std::get<std::shared_ptr<LxMap>>(res.v);
      if (!mp->entries["ok"].truthy()) return false;
      std::ofstream ofs(a[1].to_str(), std::ios::binary);
      if (!ofs) return false;
      ofs << mp->entries["body"].to_str();
      return ofs.good();
    });
    http_mod->entries["serve_once"] = fn_val([ensure_wsa](const auto& a) -> Value {
      if (a.size() < 3) return false;
      ensure_wsa();
      int64_t port = a[0].as_int();
      int64_t status = a[1].as_int();
      std::string body = a[2].to_str();
      std::string ct = (a.size() > 3 && !a[3].to_str().empty()) ? a[3].to_str() : "text/plain";
#ifdef _WIN32
      SOCKET srv = socket(AF_INET, SOCK_STREAM, 0);
      if (srv == INVALID_SOCKET) return false;
#else
      int srv = socket(AF_INET, SOCK_STREAM, 0);
      if (srv < 0) return false;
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
        return false;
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
        std::ostringstream resp;
        resp << "HTTP/1.1 " << status << " OK\r\n"
             << "Content-Type: " << ct << "\r\n"
             << "Content-Length: " << body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << body;
        std::string rs = resp.str();
        send(cli, rs.data(), static_cast<int>(rs.size()), 0);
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
      return true;
    });
    http_mod->entries["url_encode"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      std::string in = a[0].to_str();
      std::ostringstream out;
      out << std::hex << std::uppercase;
      for (unsigned char c : in) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') out << static_cast<char>(c);
        else out << '%' << std::setw(2) << std::setfill('0') << static_cast<int>(c);
      }
      return out.str();
    });
    http_mod->entries["url_decode"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      std::string in = a[0].to_str(), out;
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
      return out;
    });
    root->vars["http"] = http_mod;

    // ---- ligame (2D Game Engine) ----
    auto g = std::make_shared<FastGameFB>();
    auto put_px = [g](int64_t x, int64_t y, int64_t r, int64_t gr, int64_t b) {
      if (!g->initialized) return;
      if (g->in_3d_pass) lxf_flush_3d(*g);
      if (x < 0 || y < 0 || x >= g->width || y >= g->height) return;
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(g->width) + static_cast<size_t>(x)) * 3;
      g->rgb[idx] = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
      g->rgb[idx + 1] = static_cast<uint8_t>(std::clamp<int64_t>(gr, 0, 255));
      g->rgb[idx + 2] = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
    };

    auto ligame_mod = make_module();
    auto upper_str = [](std::string k) {
      for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      return k;
    };
    ligame_mod->entries["set_headless"] = fn_val([g](const auto& a) -> Value {
      g->headless = !a.empty() && a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_title"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) g->title = a[0].to_str();
#ifdef _WIN32
      if (g->hwnd && !g->headless) SetWindowTextA(g->hwnd, g->title.c_str());
#endif
      return Value();
    });
    ligame_mod->entries["set_cursor"] = fn_val([g](const auto& a) -> Value {
      g->cursor_visible = a.empty() ? true : a[0].truthy();
#ifdef _WIN32
      if (g->hwnd && !g->headless) {
        POINT pt{};
        GetCursorPos(&pt);
        ScreenToClient(g->hwnd, &pt);
        RECT cr{};
        if (GetClientRect(g->hwnd, &cr) && PtInRect(&cr, pt)) {
          SetCursor(g->cursor_visible ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
        }
      }
#endif
      return Value();
    });
    ligame_mod->entries["limit_fps"] = fn_val([g](const auto& a) -> Value {
      int64_t f = a.empty() ? 0 : a[0].as_int();
      g->target_fps = f > 0 ? static_cast<int>(std::min<int64_t>(f, 240)) : 0;
      return Value();
    });
    ligame_mod->entries["init"] = fn_val([g](const auto& a) -> Value {
      g->title = a.size() > 0 ? a[0].to_str() : "Lityx Game";
      if (g->title.empty()) g->title = "Lityx Game";
      g->width = (a.size() > 1 && a[1].as_int() > 0) ? static_cast<int>(std::min<int64_t>(a[1].as_int(), 4096)) : 640;
      g->height = (a.size() > 2 && a[2].as_int() > 0) ? static_cast<int>(std::min<int64_t>(a[2].as_int(), 4096)) : 480;
      size_t px_count = static_cast<size_t>(g->width) * static_cast<size_t>(g->height);
      g->rgb.assign(px_count * 3, 0);
      g->inv_depth.assign(px_count, 0.0f);
      g->initialized = true;
      g->open = true;
      g->frame_count = 0;
      g->tri_count = 0;
      g->key_state.fill(false);
      g->prev_key_state.fill(false);
      g->prev_mock_keys.clear();
      g->mouse_dx = 0; g->mouse_dy = 0;
      g->mouse_wheel_accum = 0; g->mouse_wheel_frame = 0;
      g->first_mouse_move = true;
      g->start_tp = std::chrono::steady_clock::now();
      g->last_tp = g->start_tp;
#ifdef _WIN32
      g->bgra.assign(px_count * 4, 0);
      for (size_t i = 0; i < px_count; ++i) g->bgra[i * 4 + 3] = 255;
      if (!g->headless && g->hwnd == nullptr) {
        lxf_enable_dpi();
        MSG stale{};
        while (PeekMessageA(&stale, nullptr, WM_QUIT, WM_QUIT, PM_REMOVE)) {}
        HINSTANCE hi = GetModuleHandleA(nullptr);
        static bool cls_reg = false;
        if (!cls_reg) {
          WNDCLASSEXA wc{};
          wc.cbSize = sizeof(WNDCLASSEXA);
          wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
          wc.lpfnWndProc = lx_fast_win_proc;
          wc.hInstance = hi;
          wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
          wc.hIcon = LoadIconA(nullptr, IDI_APPLICATION);
          wc.hIconSm = LoadIconA(nullptr, IDI_APPLICATION);
          wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
          wc.lpszClassName = "LityxFastGameWin";
          if (!RegisterClassExA(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
            std::fprintf(stderr, "[LiGame] RegisterClassExA failed (err=%lu)\n", GetLastError());
            OutputDebugStringA("[LiGame] RegisterClassExA failed\n");
            g->open = false;
            return false;
          }
          cls_reg = true;
        }
        RECT rc{0, 0, g->width, g->height};
        DWORD style = WS_OVERLAPPEDWINDOW;
        AdjustWindowRect(&rc, style, FALSE);
        int win_w = rc.right - rc.left;
        int win_h = rc.bottom - rc.top;
        RECT wa{};
        int pos_x = CW_USEDEFAULT, pos_y = CW_USEDEFAULT;
        if (SystemParametersInfoA(SPI_GETWORKAREA, 0, &wa, 0)) {
          pos_x = wa.left + std::max(0, static_cast<int>(wa.right - wa.left) - win_w) / 2;
          pos_y = wa.top + std::max(0, static_cast<int>(wa.bottom - wa.top) - win_h) / 2;
        } else {
          int scr_w = GetSystemMetrics(SM_CXSCREEN), scr_h = GetSystemMetrics(SM_CYSCREEN);
          pos_x = scr_w > win_w ? (scr_w - win_w) / 2 : 0;
          pos_y = scr_h > win_h ? (scr_h - win_h) / 2 : 0;
        }
        g->hwnd = CreateWindowExA(WS_EX_APPWINDOW, "LityxFastGameWin", g->title.c_str(),
                                  style | WS_VISIBLE,
                                  pos_x, pos_y, win_w, win_h,
                                  nullptr, nullptr, hi, g.get());
        if (!g->hwnd) {
          std::fprintf(stderr, "[LiGame] CreateWindowExA failed (err=%lu)\n", GetLastError());
          OutputDebugStringA("[LiGame] CreateWindowExA failed\n");
          g->open = false;
          return false;
        }
        ShowWindow(g->hwnd, SW_SHOWNORMAL);
        ShowWindow(g->hwnd, SW_SHOW);
        SetWindowPos(g->hwnd, HWND_TOP, pos_x, pos_y, win_w, win_h, SWP_SHOWWINDOW);
        BringWindowToTop(g->hwnd);
        UpdateWindow(g->hwnd);
        SetForegroundWindow(g->hwnd);
        SetFocus(g->hwnd);
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
          if (msg.message == WM_QUIT) { g->open = false; break; }
          TranslateMessage(&msg);
          DispatchMessageA(&msg);
        }
      }
#endif
      return g->open;
    });
    ligame_mod->entries["is_open"] = fn_val([g](const auto&) -> Value { return g->open; });
    ligame_mod->entries["pixel"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() >= 5) put_px(a[0].as_int(), a[1].as_int(), a[2].as_int(), a[3].as_int(), a[4].as_int());
      return Value();
    });
    ligame_mod->entries["clear"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized) return Value();
      g->frame_tris.clear();
      g->frame_lines.clear();
      g->in_3d_pass = false;
      g->sky_drawn_in_pass = false;
      uint8_t cr = a.size() > 0 ? static_cast<uint8_t>(std::clamp<int64_t>(a[0].as_int(), 0, 255)) : 0;
      uint8_t cg = a.size() > 1 ? static_cast<uint8_t>(std::clamp<int64_t>(a[1].as_int(), 0, 255)) : 0;
      uint8_t cb = a.size() > 2 ? static_cast<uint8_t>(std::clamp<int64_t>(a[2].as_int(), 0, 255)) : 0;
      for (size_t i = 0; i < g->rgb.size(); i += 3) {
        g->rgb[i] = cr; g->rgb[i + 1] = cg; g->rgb[i + 2] = cb;
      }
      return Value();
    });
    ligame_mod->entries["rect"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized || a.size() < 7) return Value();
      if (g->in_3d_pass) lxf_flush_3d(*g);
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      if (w <= 0 || h <= 0) return Value();
      int64_t x0 = std::max<int64_t>(0, x), y0 = std::max<int64_t>(0, y);
      int64_t x1 = std::min<int64_t>(g->width, x + w), y1 = std::min<int64_t>(g->height, y + h);
      uint8_t r = static_cast<uint8_t>(std::clamp<int64_t>(a[4].as_int(), 0, 255));
      uint8_t gr = static_cast<uint8_t>(std::clamp<int64_t>(a[5].as_int(), 0, 255));
      uint8_t b = static_cast<uint8_t>(std::clamp<int64_t>(a[6].as_int(), 0, 255));
      for (int64_t py = y0; py < y1; ++py) {
        size_t idx = (static_cast<size_t>(py) * static_cast<size_t>(g->width) + static_cast<size_t>(x0)) * 3;
        for (int64_t px = x0; px < x1; ++px) { g->rgb[idx] = r; g->rgb[idx + 1] = gr; g->rgb[idx + 2] = b; idx += 3; }
      }
      return Value();
    });
    ligame_mod->entries["rect_alpha"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized || a.size() < 8) return Value();
      if (g->in_3d_pass) lxf_flush_3d(*g);
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t x0 = std::max<int64_t>(0, x), y0 = std::max<int64_t>(0, y);
      int64_t x1 = std::min<int64_t>(g->width, x + w), y1 = std::min<int64_t>(g->height, y + h);
      for (int64_t py = y0; py < y1; ++py)
        for (int64_t px = x0; px < x1; ++px)
          lxf_blend_px(*g, px, py, a[4].as_int(), a[5].as_int(), a[6].as_int(), a[7].as_int());
      return Value();
    });
    ligame_mod->entries["rect_outline"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      for (int64_t px = x; px < x + w; ++px) { put_px(px, y, r, gr, b); put_px(px, y + h - 1, r, gr, b); }
      for (int64_t py = y; py < y + h; ++py) { put_px(x, py, r, gr, b); put_px(x + w - 1, py, r, gr, b); }
      return Value();
    });
    ligame_mod->entries["rounded_rect"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 8) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t rad = std::clamp<int64_t>(a[4].as_int(), 0, std::min(w, h) / 2);
      int64_t r = a[5].as_int(), gr = a[6].as_int(), b = a[7].as_int();
      if (w <= 0 || h <= 0) return Value();
      for (int64_t py = y; py < y + h; ++py) {
        for (int64_t px = x; px < x + w; ++px) {
          bool inside = true;
          if (rad > 0) {
            int64_t cx = (px < x + rad) ? (x + rad) : (px >= x + w - rad ? x + w - rad - 1 : px);
            int64_t cy = (py < y + rad) ? (y + rad) : (py >= y + h - rad ? y + h - rad - 1 : py);
            if (cx != px && cy != py) {
              int64_t dx = px - cx, dy = py - cy;
              inside = (dx * dx + dy * dy <= rad * rad);
            }
          }
          if (inside) put_px(px, py, r, gr, b);
        }
      }
      return Value();
    });
    ligame_mod->entries["gradient_rect"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 11) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t r1 = a[4].as_int(), g1 = a[5].as_int(), b1 = a[6].as_int();
      int64_t r2 = a[7].as_int(), g2 = a[8].as_int(), b2 = a[9].as_int();
      bool vert = a[10].truthy();
      if (w <= 0 || h <= 0) return Value();
      for (int64_t py = 0; py < h; ++py) {
        for (int64_t px = 0; px < w; ++px) {
          double t = vert ? (h > 1 ? double(py) / double(h - 1) : 0.0)
                          : (w > 1 ? double(px) / double(w - 1) : 0.0);
          put_px(x + px, y + py,
                 static_cast<int64_t>(r1 + (r2 - r1) * t),
                 static_cast<int64_t>(g1 + (g2 - g1) * t),
                 static_cast<int64_t>(b1 + (b2 - b1) * t));
        }
      }
      return Value();
    });
    ligame_mod->entries["circle"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 6) return Value();
      int64_t cx = a[0].as_int(), cy = a[1].as_int(), rad = a[2].as_int();
      int64_t r = a[3].as_int(), gr = a[4].as_int(), b = a[5].as_int();
      int64_t r2 = rad * rad;
      for (int64_t dy = -rad; dy <= rad; ++dy)
        for (int64_t dx = -rad; dx <= rad; ++dx)
          if (dx * dx + dy * dy <= r2) put_px(cx + dx, cy + dy, r, gr, b);
      return Value();
    });
    ligame_mod->entries["circle_outline"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 6) return Value();
      int64_t cx = a[0].as_int(), cy = a[1].as_int(), rad = a[2].as_int();
      int64_t r = a[3].as_int(), gr = a[4].as_int(), b = a[5].as_int();
      if (rad <= 0) { put_px(cx, cy, r, gr, b); return Value(); }
      int64_t x = rad, y = 0, err = 1 - rad;
      while (x >= y) {
        put_px(cx + x, cy + y, r, gr, b); put_px(cx + y, cy + x, r, gr, b);
        put_px(cx - y, cy + x, r, gr, b); put_px(cx - x, cy + y, r, gr, b);
        put_px(cx - x, cy - y, r, gr, b); put_px(cx - y, cy - x, r, gr, b);
        put_px(cx + y, cy - x, r, gr, b); put_px(cx + x, cy - y, r, gr, b);
        y++;
        if (err < 0) err += 2 * y + 1;
        else { x--; err += 2 * (y - x) + 1; }
      }
      return Value();
    });
    ligame_mod->entries["ellipse"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t cx = a[0].as_int(), cy = a[1].as_int(), rx = a[2].as_int(), ry = a[3].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      if (rx <= 0 || ry <= 0) return Value();
      double irx2 = 1.0 / (double(rx) * double(rx)), iry2 = 1.0 / (double(ry) * double(ry));
      for (int64_t dy = -ry; dy <= ry; ++dy)
        for (int64_t dx = -rx; dx <= rx; ++dx)
          if (dx * dx * irx2 + dy * dy * iry2 <= 1.0) put_px(cx + dx, cy + dy, r, gr, b);
      return Value();
    });
    ligame_mod->entries["triangle"] = fn_val([g, put_px](const auto& a) -> Value {
      if (!g->initialized || a.size() < 9) return Value();
      int64_t x1 = a[0].as_int(), y1 = a[1].as_int(), x2 = a[2].as_int(), y2 = a[3].as_int();
      int64_t x3 = a[4].as_int(), y3 = a[5].as_int();
      int64_t r = a[6].as_int(), gr = a[7].as_int(), b = a[8].as_int();
      int64_t minx = std::max<int64_t>(0, std::min({x1, x2, x3}));
      int64_t maxx = std::min<int64_t>(g->width - 1, std::max({x1, x2, x3}));
      int64_t miny = std::max<int64_t>(0, std::min({y1, y2, y3}));
      int64_t maxy = std::min<int64_t>(g->height - 1, std::max({y1, y2, y3}));
      double area = static_cast<double>((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
      if (std::abs(area) < 1e-6) return Value();
      double inv = 1.0 / area;
      for (int64_t py = miny; py <= maxy; ++py) {
        for (int64_t px = minx; px <= maxx; ++px) {
          double w0 = ((x2 - px) * (y3 - py) - (y2 - py) * (x3 - px)) * inv;
          double w1 = ((x3 - px) * (y1 - py) - (y3 - py) * (x1 - px)) * inv;
          double w2 = 1.0 - w0 - w1;
          if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) put_px(px, py, r, gr, b);
        }
      }
      return Value();
    });
    auto clip_seg_2d = [](double& x1, double& y1, double& x2, double& y2,
                          double minx, double miny, double maxx, double maxy) -> bool {
      double dx = x2 - x1, dy = y2 - y1;
      double t0 = 0.0, t1 = 1.0;
      auto ce = [&](double p, double q) -> bool {
        if (std::fabs(p) < 1e-12) return q >= 0.0;
        double r = q / p;
        if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
        else         { if (r < t0) return false; if (r < t1) t1 = r; }
        return true;
      };
      if (!ce(-dx, x1 - minx) || !ce(dx, maxx - x1) || !ce(-dy, y1 - miny) || !ce(dy, maxy - y1))
        return false;
      double nx1 = x1 + t0 * dx, ny1 = y1 + t0 * dy;
      double nx2 = x1 + t1 * dx, ny2 = y1 + t1 * dy;
      x1 = nx1; y1 = ny1; x2 = nx2; y2 = ny2;
      return true;
    };
    ligame_mod->entries["line"] = fn_val([g, put_px, clip_seg_2d](const auto& a) -> Value {
      if (!g->initialized || g->width <= 0 || g->height <= 0 || a.size() < 7) return Value();
      double fx1 = static_cast<double>(a[0].as_int()), fy1 = static_cast<double>(a[1].as_int());
      double fx2 = static_cast<double>(a[2].as_int()), fy2 = static_cast<double>(a[3].as_int());
      if (!clip_seg_2d(fx1, fy1, fx2, fy2, 0.0, 0.0,
                       static_cast<double>(g->width - 1), static_cast<double>(g->height - 1)))
        return Value();
      int64_t x1 = static_cast<int64_t>(std::llround(fx1)), y1 = static_cast<int64_t>(std::llround(fy1));
      int64_t x2 = static_cast<int64_t>(std::llround(fx2)), y2 = static_cast<int64_t>(std::llround(fy2));
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
      int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
      int64_t err = dx + dy, max_steps = dx - dy + 2;
      for (int64_t steps = 0; steps < max_steps; ++steps) {
        put_px(x1, y1, r, gr, b);
        if (x1 == x2 && y1 == y2) break;
        int64_t e2 = 2 * err;
        if (e2 >= dy) { err += dy; x1 += sx; }
        if (e2 <= dx) { err += dx; y1 += sy; }
      }
      return Value();
    });
    ligame_mod->entries["line_thick"] = fn_val([g, put_px, clip_seg_2d](const auto& a) -> Value {
      if (!g->initialized || g->width <= 0 || g->height <= 0 || a.size() < 8) return Value();
      int64_t max_rad = std::min<int64_t>(256, std::max<int64_t>(g->width, g->height));
      int64_t rad = std::clamp<int64_t>((a[4].as_int() - 1) / 2, 0, max_rad);
      double fx1 = static_cast<double>(a[0].as_int()), fy1 = static_cast<double>(a[1].as_int());
      double fx2 = static_cast<double>(a[2].as_int()), fy2 = static_cast<double>(a[3].as_int());
      if (!clip_seg_2d(fx1, fy1, fx2, fy2, static_cast<double>(-rad), static_cast<double>(-rad),
                       static_cast<double>(g->width - 1 + rad), static_cast<double>(g->height - 1 + rad)))
        return Value();
      int64_t x1 = static_cast<int64_t>(std::llround(fx1)), y1 = static_cast<int64_t>(std::llround(fy1));
      int64_t x2 = static_cast<int64_t>(std::llround(fx2)), y2 = static_cast<int64_t>(std::llround(fy2));
      int64_t r = a[5].as_int(), gr = a[6].as_int(), b = a[7].as_int();
      int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
      int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
      int64_t err = dx + dy, r2 = rad * rad, max_steps = dx - dy + 2;
      auto stamp = [&](int64_t cx, int64_t cy) {
        int64_t oy0 = std::max<int64_t>(-rad, -cy), oy1 = std::min<int64_t>(rad, g->height - 1 - cy);
        int64_t ox0 = std::max<int64_t>(-rad, -cx), ox1 = std::min<int64_t>(rad, g->width - 1 - cx);
        for (int64_t oy = oy0; oy <= oy1; ++oy)
          for (int64_t ox = ox0; ox <= ox1; ++ox)
            if (ox * ox + oy * oy <= r2) put_px(cx + ox, cy + oy, r, gr, b);
      };
      const int64_t stride = rad > 16 ? std::max<int64_t>(1, rad / 6) : 1;
      int64_t last_sx = x1, last_sy = y1;
      stamp(x1, y1);
      for (int64_t steps = 0; steps < max_steps; ++steps) {
        if ((x1 == x2 && y1 == y2) ||
            std::llabs(x1 - last_sx) >= stride || std::llabs(y1 - last_sy) >= stride) {
          stamp(x1, y1);
          last_sx = x1;
          last_sy = y1;
        }
        if (x1 == x2 && y1 == y2) break;
        int64_t e2 = 2 * err;
        if (e2 >= dy) { err += dy; x1 += sx; }
        if (e2 <= dx) { err += dx; y1 += sy; }
      }
      return Value();
    });
    ligame_mod->entries["bar"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 11) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      if (w <= 0 || h <= 0) return Value();
      double raw_t = a[4].as_double();
      double t = std::isfinite(raw_t) ? std::clamp(raw_t, 0.0, 1.0) : 0.0;
      int64_t fgr = a[5].as_int(), fgg = a[6].as_int(), fgb = a[7].as_int();
      int64_t bgr = a[8].as_int(), bgg = a[9].as_int(), bgb = a[10].as_int();
      for (int64_t py = y; py < y + h; ++py)
        for (int64_t px = x; px < x + w; ++px) put_px(px, py, bgr, bgg, bgb);
      int64_t fw = static_cast<int64_t>(std::lround(double(w - 2) * t));
      if (fw > 0 && h > 2)
        for (int64_t py = y + 1; py < y + h - 1; ++py)
          for (int64_t px = x + 1; px < x + 1 + fw; ++px) put_px(px, py, fgr, fgg, fgb);
      int64_t br = std::min<int64_t>(255, bgr + 60), bg = std::min<int64_t>(255, bgg + 60), bb = std::min<int64_t>(255, bgb + 60);
      for (int64_t px = x; px < x + w; ++px) { put_px(px, y, br, bg, bb); put_px(px, y + h - 1, br, bg, bb); }
      for (int64_t py = y; py < y + h; ++py) { put_px(x, py, br, bg, bb); put_px(x + w - 1, py, br, bg, bb); }
      return Value();
    });
    ligame_mod->entries["panel"] = fn_val([g, put_px](const auto& a) -> Value {
      if (!g->initialized || a.size() < 11) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t bgr = a[4].as_int(), bgg = a[5].as_int(), bgb = a[6].as_int();
      int64_t br = a[7].as_int(), bg = a[8].as_int(), bb = a[9].as_int(), al = a[10].as_int();
      int64_t x0 = std::max<int64_t>(0, x), y0 = std::max<int64_t>(0, y);
      int64_t x1 = std::min<int64_t>(g->width, x + w), y1 = std::min<int64_t>(g->height, y + h);
      for (int64_t py = y0; py < y1; ++py)
        for (int64_t px = x0; px < x1; ++px) lxf_blend_px(*g, px, py, bgr, bgg, bgb, al);
      for (int64_t px = x; px < x + w; ++px) { put_px(px, y, br, bg, bb); put_px(px, y + h - 1, br, bg, bb); }
      for (int64_t py = y; py < y + h; ++py) { put_px(x, py, br, bg, bb); put_px(x + w - 1, py, br, bg, bb); }
      return Value();
    });
    ligame_mod->entries["text"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 6) return Value();
      int64_t cx = a[0].as_int(), y = a[1].as_int();
      std::string msg = a[2].to_str();
      int64_t r = a[3].as_int(), gr = a[4].as_int(), b = a[5].as_int();
      size_t pos = 0;
      while (pos < msg.size()) {
        uint32_t cp = utf8::decode_next(msg.data(), msg.size(), pos);
        const uint8_t* cols = utf8::glyph_5x7_cp(cp);
        for (int c = 0; c < 5; ++c)
          for (int row = 0; row < 7; ++row)
            if ((cols[c] >> row) & 1) put_px(cx + c, y + row, r, gr, b);
        cx += 6;
      }
      return Value();
    });
    ligame_mod->entries["text_scaled"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t cx = a[0].as_int(), y = a[1].as_int();
      std::string msg = a[2].to_str();
      int64_t sc = std::max<int64_t>(1, std::min<int64_t>(a[3].as_int(), 12));
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      size_t pos = 0;
      while (pos < msg.size()) {
        uint32_t cp = utf8::decode_next(msg.data(), msg.size(), pos);
        const uint8_t* cols = utf8::glyph_5x7_cp(cp);
        for (int c = 0; c < 5; ++c)
          for (int row = 0; row < 7; ++row)
            if ((cols[c] >> row) & 1)
              for (int64_t sy = 0; sy < sc; ++sy)
                for (int64_t sx = 0; sx < sc; ++sx)
                  put_px(cx + c * sc + sx, y + row * sc + sy, r, gr, b);
        cx += 6 * sc;
      }
      return Value();
    });
    ligame_mod->entries["text_center"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      std::string msg = a[2].to_str();
      int64_t sc = std::max<int64_t>(1, std::min<int64_t>(a[3].as_int(), 12));
      int64_t total_w = utf8::char_count(msg) * 6 * sc - sc;
      int64_t cx = a[0].as_int() - total_w / 2, y = a[1].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      size_t pos = 0;
      while (pos < msg.size()) {
        uint32_t cp = utf8::decode_next(msg.data(), msg.size(), pos);
        const uint8_t* cols = utf8::glyph_5x7_cp(cp);
        for (int c = 0; c < 5; ++c)
          for (int row = 0; row < 7; ++row)
            if ((cols[c] >> row) & 1)
              for (int64_t sy = 0; sy < sc; ++sy)
                for (int64_t sx = 0; sx < sc; ++sx)
                  put_px(cx + c * sc + sx, y + row * sc + sy, r, gr, b);
        cx += 6 * sc;
      }
      return Value();
    });

    // ---- 3D Pipeline, Camera, Lighting, Fog, Sky ----
    ligame_mod->entries["begin_3d"] = fn_val([g](const auto&) -> Value {
      if (!g->initialized) return Value();
      g->frame_tris.clear(); g->frame_lines.clear();
      g->in_3d_pass = true; g->sky_drawn_in_pass = false;
      g->tri_count = 0;
      return Value();
    });
    ligame_mod->entries["end_3d"] = fn_val([g](const auto&) -> Value {
      if (g->in_3d_pass) lxf_flush_3d(*g);
      return Value();
    });
    ligame_mod->entries["set_camera3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 6) {
        g->camera_x = a[0].as_double(); g->camera_y = a[1].as_double(); g->camera_z = a[2].as_double();
        g->camera_yaw = a[3].as_double(); g->camera_pitch = std::clamp(a[4].as_double(), -89.0, 89.0);
        g->camera_roll = 0.0; g->camera_fov = std::clamp(a[5].as_double(), 20.0, 130.0);
      }
      return Value();
    });
    ligame_mod->entries["set_camera3d_roll"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 7) {
        g->camera_x = a[0].as_double(); g->camera_y = a[1].as_double(); g->camera_z = a[2].as_double();
        g->camera_yaw = a[3].as_double(); g->camera_pitch = std::clamp(a[4].as_double(), -89.0, 89.0);
        g->camera_roll = a[5].as_double(); g->camera_fov = std::clamp(a[6].as_double(), 20.0, 130.0);
      }
      return Value();
    });
    ligame_mod->entries["look_at3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 3) {
        double dx = a[0].as_double() - g->camera_x;
        double dy = a[1].as_double() - g->camera_y;
        double dz = a[2].as_double() - g->camera_z;
        if (dx * dx + dy * dy + dz * dz < 1e-12) return Value();
        double horiz = std::sqrt(dx * dx + dz * dz);
        g->camera_yaw = std::atan2(dx, -dz) * LXF_RAD2DEG;
        g->camera_pitch = std::clamp(std::atan2(dy, horiz) * LXF_RAD2DEG, -89.0, 89.0);
      }
      return Value();
    });
    ligame_mod->entries["camera_move"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 3) {
        double fwd = a[0].as_double(), rgt = a[1].as_double(), up = a[2].as_double();
        double yaw = g->camera_yaw * LXF_DEG2RAD;
        double sy = std::sin(yaw), cy = std::cos(yaw);
        g->camera_x += sy * fwd + cy * rgt;
        g->camera_z += -cy * fwd + sy * rgt;
        g->camera_y += up;
      }
      return Value();
    });
    ligame_mod->entries["camera_rotate"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 2) {
        g->camera_yaw += a[0].as_double();
        g->camera_pitch = std::clamp(g->camera_pitch + a[1].as_double(), -89.0, 89.0);
      }
      return Value();
    });
    ligame_mod->entries["camera_x"] = fn_val([g](const auto&) -> Value { return g->camera_x; });
    ligame_mod->entries["camera_y"] = fn_val([g](const auto&) -> Value { return g->camera_y; });
    ligame_mod->entries["camera_z"] = fn_val([g](const auto&) -> Value { return g->camera_z; });
    ligame_mod->entries["camera_yaw"] = fn_val([g](const auto&) -> Value { return g->camera_yaw; });
    ligame_mod->entries["camera_pitch"] = fn_val([g](const auto&) -> Value { return g->camera_pitch; });
    ligame_mod->entries["set_fov"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) g->camera_fov = std::clamp(a[0].as_double(), 20.0, 130.0);
      return Value();
    });
    ligame_mod->entries["set_clip_planes"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 2) {
        g->near_clip = std::clamp(a[0].as_double(), 0.02, 50.0);
        g->far_clip = std::max(g->near_clip + 1.0, a[1].as_double());
      }
      return Value();
    });
    ligame_mod->entries["set_backface_cull"] = fn_val([g](const auto& a) -> Value {
      g->backface_cull = a.empty() ? true : a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_wireframe"] = fn_val([g](const auto& a) -> Value {
      g->wireframe = !a.empty() && a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_ambient_light"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 4) {
        g->ambient_intensity = std::clamp(a[0].as_double(), 0.0, 2.0);
        g->ambient_r = std::clamp(a[1].as_double() / 255.0, 0.0, 1.0);
        g->ambient_g = std::clamp(a[2].as_double() / 255.0, 0.0, 1.0);
        g->ambient_b = std::clamp(a[3].as_double() / 255.0, 0.0, 1.0);
      }
      return Value();
    });
    ligame_mod->entries["set_light_dir"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 7) {
        g->light_dx = a[0].as_double(); g->light_dy = a[1].as_double(); g->light_dz = a[2].as_double();
        g->light_r = std::clamp(a[3].as_double() / 255.0, 0.0, 1.0);
        g->light_g = std::clamp(a[4].as_double() / 255.0, 0.0, 1.0);
        g->light_b = std::clamp(a[5].as_double() / 255.0, 0.0, 1.0);
        g->light_intensity = std::clamp(a[6].as_double(), 0.0, 3.0);
      }
      return Value();
    });
    ligame_mod->entries["add_point_light"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 8) {
        if (g->point_lights.size() >= 16) g->point_lights.erase(g->point_lights.begin());
        g->point_lights.push_back({
            a[0].as_double(), a[1].as_double(), a[2].as_double(), std::max(0.1, a[3].as_double()),
            std::clamp(a[4].as_double() / 255.0, 0.0, 1.0),
            std::clamp(a[5].as_double() / 255.0, 0.0, 1.0),
            std::clamp(a[6].as_double() / 255.0, 0.0, 1.0),
            std::clamp(a[7].as_double(), 0.0, 5.0)});
      }
      return Value();
    });
    ligame_mod->entries["clear_lights"] = fn_val([g](const auto&) -> Value {
      g->point_lights.clear();
      return Value();
    });
    ligame_mod->entries["set_fog"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 6) {
        g->fog_enabled = a[0].truthy();
        g->fog_start = std::max(0.0, a[1].as_double());
        g->fog_end = std::max(g->fog_start + 0.1, a[2].as_double());
        g->fog_r = std::clamp(a[3].as_double(), 0.0, 255.0);
        g->fog_g = std::clamp(a[4].as_double(), 0.0, 255.0);
        g->fog_b = std::clamp(a[5].as_double(), 0.0, 255.0);
      }
      return Value();
    });
    ligame_mod->entries["set_sky_gradient"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 6) {
        g->sky_top_r = std::clamp<int64_t>(a[0].as_int(), 0, 255);
        g->sky_top_g = std::clamp<int64_t>(a[1].as_int(), 0, 255);
        g->sky_top_b = std::clamp<int64_t>(a[2].as_int(), 0, 255);
        g->sky_bot_r = std::clamp<int64_t>(a[3].as_int(), 0, 255);
        g->sky_bot_g = std::clamp<int64_t>(a[4].as_int(), 0, 255);
        g->sky_bot_b = std::clamp<int64_t>(a[5].as_int(), 0, 255);
      }
      return Value();
    });
    ligame_mod->entries["draw_sky"] = fn_val([g](const auto&) -> Value {
      if (!g->initialized) return Value();
      double fov = std::clamp(g->camera_fov, 20.0, 130.0);
      double focal = (double(g->height) * 0.5) / std::tan(fov * 0.5 * LXF_DEG2RAD);
      int horizon = std::clamp<int>(int(std::lround(double(g->height) * 0.5 + focal * std::tan(g->camera_pitch * LXF_DEG2RAD))), 0, g->height);
      for (int y = 0; y < g->height; ++y) {
        double t = y < horizon ? (horizon > 0 ? double(y) / horizon : 1.0) : 1.0;
        double sc = std::pow(t, 0.85);
        double cr = g->sky_top_r + (g->sky_bot_r - g->sky_top_r) * sc;
        double cg = g->sky_top_g + (g->sky_bot_g - g->sky_top_g) * sc;
        double cb = g->sky_top_b + (g->sky_bot_b - g->sky_top_b) * sc;
        if (y >= horizon) {
          double gt = (g->height - horizon > 1) ? double(y - horizon) / (g->height - horizon) : 0.0;
          double fade = std::pow(gt, 0.7);
          cr *= (1.0 - 0.58 * fade); cg *= (1.0 - 0.56 * fade); cb *= (1.0 - 0.48 * fade);
        } else if (horizon - y < g->height / 14) {
          double haze = 1.0 - double(horizon - y) / std::max(1, g->height / 14);
          haze = haze * haze * 0.25;
          cr += (g->sky_bot_r + 32 - cr) * haze; cg += (g->sky_bot_g + 26 - cg) * haze; cb += (g->sky_bot_b + 38 - cb) * haze;
        }
        uint8_t ur = uint8_t(std::clamp(cr, 0.0, 255.0)), ug = uint8_t(std::clamp(cg, 0.0, 255.0)), ub = uint8_t(std::clamp(cb, 0.0, 255.0));
        size_t idx = size_t(y) * g->width * 3;
        for (int x = 0; x < g->width; ++x) { g->rgb[idx] = ur; g->rgb[idx + 1] = ug; g->rgb[idx + 2] = ub; idx += 3; }
      }
      g->sky_drawn_in_pass = true;
      return Value();
    });

    // ---- 3D Primitives & Meshes ----
    auto draw_box = [g](double x, double y, double z, double w, double h, double d,
                        double rx, double ry, double rz, int64_t r, int64_t gr, int64_t bl) {
      if (w <= 0.0 || h <= 0.0 || d <= 0.0 || w > 10000.0 || h > 10000.0 || d > 10000.0) return;
      double hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
      LxfVec3 v[8] = {{-hx,-hy,-hz},{hx,-hy,-hz},{hx,hy,-hz},{-hx,hy,-hz},
                      {-hx,-hy,hz},{hx,-hy,hz},{hx,hy,hz},{-hx,hy,hz}};
      for (auto& p : v) { p = lxf_rot(p, rx, ry, rz); p.x += x; p.y += y; p.z += z; }
      const int faces[6][4] = {{3,2,1,0},{4,5,6,7},{0,4,7,3},{5,1,2,6},{3,7,6,2},{0,1,5,4}};
      const double fu[6] = {w, w, d, d, w, w}, fv[6] = {h, h, h, h, d, d};
      for (int i = 0; i < 6; ++i) {
        const auto& f = faces[i];
        lxf_draw_quad3d(*g, v[f[0]], v[f[1]], v[f[2]], v[f[3]], r, gr, bl, true,
                        std::max(0.5, fu[i] * 0.5), std::max(0.5, fv[i] * 0.5), true);
      }
    };
    ligame_mod->entries["box3d"] = fn_val([draw_box](const auto& a) -> Value {
      if (a.size() >= 12) draw_box(a[0].as_double(), a[1].as_double(), a[2].as_double(),
                                   a[3].as_double(), a[4].as_double(), a[5].as_double(),
                                   a[6].as_double(), a[7].as_double(), a[8].as_double(),
                                   a[9].as_int(), a[10].as_int(), a[11].as_int());
      return Value();
    });
    ligame_mod->entries["cube3d"] = fn_val([draw_box](const auto& a) -> Value {
      if (a.size() >= 10) {
        double sz = a[3].as_double();
        draw_box(a[0].as_double(), a[1].as_double(), a[2].as_double(), sz, sz, sz,
                 a[4].as_double(), a[5].as_double(), a[6].as_double(),
                 a[7].as_int(), a[8].as_int(), a[9].as_int());
      }
      return Value();
    });
    ligame_mod->entries["plane3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 8) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), w = a[3].as_double(), d = a[4].as_double();
        if (w <= 0.0 || d <= 0.0 || w > 100000.0 || d > 100000.0) return Value();
        double hx = w * 0.5, hz = d * 0.5;
        lxf_draw_quad3d(*g, {x-hx,y,z-hz}, {x-hx,y,z+hz}, {x+hx,y,z+hz}, {x+hx,y,z-hz},
                        a[5].as_int(), a[6].as_int(), a[7].as_int(), false, std::max(1.0, w * 0.25), std::max(1.0, d * 0.25), false);
      }
      return Value();
    });
    ligame_mod->entries["floor_checker3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 11) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), sz = a[3].as_double();
        int64_t n = std::clamp<int64_t>(a[4].as_int(), 1, 40);
        if (sz <= 0.0) return Value();
        double step = sz / double(n), sx = x - sz * 0.5, sz0 = z - sz * 0.5;
        for (int64_t iz = 0; iz < n; ++iz) {
          double z0 = sz0 + iz * step, z1 = z0 + step;
          for (int64_t ix = 0; ix < n; ++ix) {
            double x0 = sx + ix * step, x1 = x0 + step;
            bool alt = ((ix + iz) & 1) != 0;
            lxf_draw_quad3d(*g, {x0,y,z0}, {x0,y,z1}, {x1,y,z1}, {x1,y,z0},
                            alt ? a[8].as_int() : a[5].as_int(),
                            alt ? a[9].as_int() : a[6].as_int(),
                            alt ? a[10].as_int() : a[7].as_int(), false, 1.0, 1.0, false);
          }
        }
      }
      return Value();
    });
    ligame_mod->entries["sphere3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 8) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), rad = a[3].as_double();
        if (rad <= 0.0 || rad > 10000.0) return Value();
        int slices = int(std::clamp<int64_t>(a[4].as_int(), 6, 36)), rings = std::max(4, slices / 2);
        int64_t r = a[5].as_int(), gr = a[6].as_int(), bl = a[7].as_int();
        for (int iy = 0; iy < rings; ++iy) {
          double p0 = -LXF_PI * 0.5 + LXF_PI * iy / rings, p1 = -LXF_PI * 0.5 + LXF_PI * (iy + 1) / rings;
          double v0 = double(iy) / rings, v1 = double(iy + 1) / rings;
          for (int ix = 0; ix < slices; ++ix) {
            double t0 = 2.0 * LXF_PI * ix / slices, t1 = 2.0 * LXF_PI * (ix + 1) / slices;
            double u0 = double(ix) / slices * 2.0, u1 = double(ix + 1) / slices * 2.0;
            auto nrm = [](double p, double t) { return LxfVec3{std::cos(p) * std::cos(t), std::sin(p), std::cos(p) * std::sin(t)}; };
            LxfVec3 na = nrm(p0, t0), nb = nrm(p0, t1), nc = nrm(p1, t1), nd = nrm(p1, t0);
            lxf_draw_quad3d_uv_n(*g, {x + na.x*rad, y + na.y*rad, z + na.z*rad},
                                 {x + nd.x*rad, y + nd.y*rad, z + nd.z*rad},
                                 {x + nc.x*rad, y + nc.y*rad, z + nc.z*rad},
                                 {x + nb.x*rad, y + nb.y*rad, z + nb.z*rad},
                                 na, nd, nc, nb, u0, v0, u0, v1, u1, v1, u1, v0, r, gr, bl, true, false, true);
          }
        }
      }
      return Value();
    });
    ligame_mod->entries["cylinder3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 9) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), rad = a[3].as_double(), h = a[4].as_double();
        if (rad <= 0.0 || h <= 0.0) return Value();
        int segs = int(std::clamp<int64_t>(a[5].as_int(), 6, 40));
        int64_t r = a[6].as_int(), gr = a[7].as_int(), bl = a[8].as_int();
        double hy = h * 0.5, vs = std::max(1.0, h * 0.5);
        LxfVec3 tc{x, y + hy, z}, bc{x, y - hy, z}, nt{0, 1, 0}, nb{0, -1, 0};
        for (int i = 0; i < segs; ++i) {
          double t0 = 2.0 * LXF_PI * i / segs, t1 = 2.0 * LXF_PI * (i + 1) / segs;
          double u0 = double(i) / segs * 2.0, u1 = double(i + 1) / segs * 2.0;
          LxfVec3 n0{std::cos(t0), 0, std::sin(t0)}, n1{std::cos(t1), 0, std::sin(t1)};
          LxfVec3 b0{x + rad*n0.x, y - hy, z + rad*n0.z}, b1{x + rad*n1.x, y - hy, z + rad*n1.z};
          LxfVec3 u0p{x + rad*n0.x, y + hy, z + rad*n0.z}, u1p{x + rad*n1.x, y + hy, z + rad*n1.z};
          lxf_draw_quad3d_uv_n(*g, b0, u0p, u1p, b1, n0, n0, n1, n1, u0, 0, u0, vs, u1, vs, u1, 0, r, gr, bl, true, false, true);
          lxf_submit_tri_full(*g, tc, u1p, u0p, nt, nt, nt, 0.5, 0.5, 0.5 + 0.5*n1.x, 0.5 + 0.5*n1.z, 0.5 + 0.5*n0.x, 0.5 + 0.5*n0.z, r, gr, bl, true, false, true);
          lxf_submit_tri_full(*g, bc, b0, b1, nb, nb, nb, 0.5, 0.5, 0.5 + 0.5*n0.x, 0.5 + 0.5*n0.z, 0.5 + 0.5*n1.x, 0.5 + 0.5*n1.z, r, gr, bl, true, false, true);
        }
      }
      return Value();
    });
    ligame_mod->entries["cone3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 9) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), rad = a[3].as_double(), h = a[4].as_double();
        if (rad <= 0.0 || h <= 0.0) return Value();
        int segs = int(std::clamp<int64_t>(a[5].as_int(), 6, 40));
        int64_t r = a[6].as_int(), gr = a[7].as_int(), bl = a[8].as_int();
        double hy = h * 0.5, len = std::sqrt(rad * rad + h * h), ny = rad / len, nr = h / len;
        LxfVec3 apex{x, y + hy, z}, bc{x, y - hy, z}, nb{0, -1, 0};
        for (int i = 0; i < segs; ++i) {
          double t0 = 2.0 * LXF_PI * i / segs, t1 = 2.0 * LXF_PI * (i + 1) / segs;
          double u0 = double(i) / segs * 2.0, u1 = double(i + 1) / segs * 2.0;
          double c0 = std::cos(t0), s0 = std::sin(t0), c1 = std::cos(t1), s1 = std::sin(t1);
          LxfVec3 b0{x + rad*c0, y - hy, z + rad*s0}, b1{x + rad*c1, y - hy, z + rad*s1};
          LxfVec3 n0{nr*c0, ny, nr*s0}, n1{nr*c1, ny, nr*s1}, na = lxf_norm(lxf_add(n0, n1));
          lxf_submit_tri_full(*g, b0, apex, b1, n0, na, n1, u0, 0, (u0 + u1) * 0.5, 1, u1, 0, r, gr, bl, true, false, true);
          lxf_submit_tri_full(*g, bc, b0, b1, nb, nb, nb, 0.5, 0.5, 0.5 + 0.5*c0, 0.5 + 0.5*s0, 0.5 + 0.5*c1, 0.5 + 0.5*s1, r, gr, bl, true, false, true);
        }
      }
      return Value();
    });
    ligame_mod->entries["pyramid3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 9) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), bs = a[3].as_double(), h = a[4].as_double(), ry = a[5].as_double();
        if (bs <= 0.0 || h <= 0.0) return Value();
        int64_t r = a[6].as_int(), gr = a[7].as_int(), bl = a[8].as_int();
        double hb = bs * 0.5, hy = h * 0.5;
        LxfVec3 base[4] = {{-hb,-hy,-hb},{hb,-hy,-hb},{hb,-hy,hb},{-hb,-hy,hb}};
        for (auto& p : base) { p = lxf_rot(p, 0.0, ry, 0.0); p.x += x; p.y += y; p.z += z; }
        LxfVec3 apex{x, y + hy, z};
        lxf_draw_tri3d(*g, base[0], apex, base[1], r, gr, bl, true);
        lxf_draw_tri3d(*g, base[1], apex, base[2], r, gr, bl, true);
        lxf_draw_tri3d(*g, base[2], apex, base[3], r, gr, bl, true);
        lxf_draw_tri3d(*g, base[3], apex, base[0], r, gr, bl, true);
        lxf_draw_quad3d(*g, base[0], base[1], base[2], base[3], r, gr, bl, true);
      }
      return Value();
    });
    ligame_mod->entries["torus3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 13) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), maj = a[3].as_double(), minr = a[4].as_double();
        if (maj <= 0.0 || minr <= 0.0) return Value();
        int su = int(std::clamp<int64_t>(a[5].as_int(), 6, 36)), sv = int(std::clamp<int64_t>(a[6].as_int(), 6, 24));
        double rx = a[7].as_double(), ry = a[8].as_double(), rz = a[9].as_double();
        int64_t r = a[10].as_int(), gr = a[11].as_int(), bl = a[12].as_int();
        auto pn = [&](double u, double v, LxfVec3& po, LxfVec3& no) {
          double cu = std::cos(u), s_u = std::sin(u), cv = std::cos(v), s_v = std::sin(v);
          LxfVec3 p = lxf_rot({(maj + minr * cv) * cu, minr * s_v, (maj + minr * cv) * s_u}, rx, ry, rz);
          po = {p.x + x, p.y + y, p.z + z};
          no = lxf_norm(lxf_rot({cv * cu, s_v, cv * s_u}, rx, ry, rz));
        };
        for (int iu = 0; iu < su; ++iu) {
          double u0 = 2.0 * LXF_PI * iu / su, u1 = 2.0 * LXF_PI * (iu + 1) / su;
          double uv0 = double(iu) / su * 4.0, uv1 = double(iu + 1) / su * 4.0;
          for (int iv = 0; iv < sv; ++iv) {
            double v0 = 2.0 * LXF_PI * iv / sv, v1 = 2.0 * LXF_PI * (iv + 1) / sv;
            double vv0 = double(iv) / sv * 2.0, vv1 = double(iv + 1) / sv * 2.0;
            LxfVec3 pa, pb, pc, pd, na, nb, nc, nd;
            pn(u0, v0, pa, na); pn(u1, v0, pb, nb); pn(u1, v1, pc, nc); pn(u0, v1, pd, nd);
            lxf_draw_quad3d_uv_n(*g, pa, pb, pc, pd, na, nb, nc, nd, uv0, vv0, uv1, vv0, uv1, vv1, uv0, vv1, r, gr, bl, false, false, true);
          }
        }
      }
      return Value();
    });
    ligame_mod->entries["terrain3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 10) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), w = a[3].as_double(), d = a[4].as_double(), hs = a[6].as_double();
        if (w <= 0.0 || d <= 0.0) return Value();
        int n = int(std::clamp<int64_t>(a[5].as_int(), 2, 36));
        int64_t r = a[7].as_int(), gr = a[8].as_int(), bl = a[9].as_int();
        double dx = w / n, dz = d / n, sx = x - w * 0.5, sz = z - d * 0.5;
        auto hfn = [&](double wx, double wz) { return y + hs * (std::sin(wx * 0.35) * std::cos(wz * 0.35) * 0.65 + std::sin(wx * 0.8 + wz * 0.5) * 0.35); };
        auto nfn = [&](double wx, double wz) { return lxf_norm({hfn(wx - 0.25, wz) - hfn(wx + 0.25, wz), 0.5, hfn(wx, wz - 0.25) - hfn(wx, wz + 0.25)}); };
        for (int iz = 0; iz < n; ++iz) {
          double z0 = sz + iz * dz, z1 = z0 + dz, v0 = double(iz) / n * 4.0, v1 = double(iz + 1) / n * 4.0;
          for (int ix = 0; ix < n; ++ix) {
            double x0 = sx + ix * dx, x1 = x0 + dx, u0 = double(ix) / n * 4.0, u1 = double(ix + 1) / n * 4.0;
            LxfVec3 qa{x0, hfn(x0, z0), z0}, qb{x0, hfn(x0, z1), z1}, qc{x1, hfn(x1, z1), z1}, qd{x1, hfn(x1, z0), z0};
            double shade = std::clamp(1.0 + ((qa.y + qb.y + qc.y + qd.y) * 0.25 - y) * 0.12, 0.55, 1.35);
            lxf_draw_quad3d_uv_n(*g, qa, qb, qc, qd, nfn(x0, z0), nfn(x0, z1), nfn(x1, z1), nfn(x1, z0),
                                 u0, v0, u0, v1, u1, v1, u1, v0, int64_t(r * shade), int64_t(gr * shade), int64_t(bl * shade), false, false, false);
          }
        }
      }
      return Value();
    });
    ligame_mod->entries["grid3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 8) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), sz = a[3].as_double();
        int64_t n = std::clamp<int64_t>(a[4].as_int(), 1, 80);
        if (sz <= 0.0) return Value();
        double half = sz * 0.5, step = sz / double(n);
        for (int64_t i = 0; i <= n; ++i) {
          double off = -half + i * step;
          lxf_draw_line3d(*g, {x + off, y, z - half}, {x + off, y, z + half}, a[5].as_int(), a[6].as_int(), a[7].as_int());
          lxf_draw_line3d(*g, {x - half, y, z + off}, {x + half, y, z + off}, a[5].as_int(), a[6].as_int(), a[7].as_int());
        }
      }
      return Value();
    });
    ligame_mod->entries["line3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 9)
        lxf_draw_line3d(*g, {a[0].as_double(), a[1].as_double(), a[2].as_double()},
                        {a[3].as_double(), a[4].as_double(), a[5].as_double()},
                        a[6].as_int(), a[7].as_int(), a[8].as_int());
      return Value();
    });
    ligame_mod->entries["triangle3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 12)
        lxf_draw_tri3d(*g, {a[0].as_double(), a[1].as_double(), a[2].as_double()},
                       {a[3].as_double(), a[4].as_double(), a[5].as_double()},
                       {a[6].as_double(), a[7].as_double(), a[8].as_double()},
                       a[9].as_int(), a[10].as_int(), a[11].as_int(), false, false);
      return Value();
    });
    ligame_mod->entries["quad3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 15)
        lxf_draw_quad3d(*g, {a[0].as_double(), a[1].as_double(), a[2].as_double()},
                        {a[3].as_double(), a[4].as_double(), a[5].as_double()},
                        {a[6].as_double(), a[7].as_double(), a[8].as_double()},
                        {a[9].as_double(), a[10].as_double(), a[11].as_double()},
                        a[12].as_int(), a[13].as_int(), a[14].as_int(), false);
      return Value();
    });
    ligame_mod->entries["cube_wire3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 10 && a[3].as_double() > 0.0) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), h = a[3].as_double() * 0.5;
        LxfVec3 v[8] = {{-h,-h,-h},{h,-h,-h},{h,h,-h},{-h,h,-h},{-h,-h,h},{h,-h,h},{h,h,h},{-h,h,h}};
        for (auto& p : v) { p = lxf_rot(p, a[4].as_double(), a[5].as_double(), a[6].as_double()); p.x += x; p.y += y; p.z += z; }
        const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
        for (const auto& e : edges) lxf_draw_line3d(*g, v[e[0]], v[e[1]], a[7].as_int(), a[8].as_int(), a[9].as_int());
      }
      return Value();
    });
    ligame_mod->entries["axes3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 4 && a[3].as_double() > 0.0) {
        double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double(), len = a[3].as_double();
        lxf_draw_line3d(*g, {x, y, z}, {x + len, y, z}, 255, 70, 70);
        lxf_draw_line3d(*g, {x, y, z}, {x, y + len, z}, 70, 255, 100);
        lxf_draw_line3d(*g, {x, y, z}, {x, y, z + len}, 70, 140, 255);
      }
      return Value();
    });
    auto draw_bb = [g](double x, double y, double z, double sz, int64_t r, int64_t gr, int64_t bl) {
      if (sz <= 0.0) return;
      LxfVec3 fwd, right, up; lxf_cam_basis(*g, fwd, right, up);
      double h = sz * 0.5;
      LxfVec3 ctr{x, y, z}, rx = lxf_scale(right, h), uy = lxf_scale(up, h);
      LxfVec3 qa = lxf_sub(lxf_sub(ctr, rx), uy), qb = lxf_sub(lxf_add(ctr, rx), uy);
      LxfVec3 qc = lxf_add(lxf_add(ctr, rx), uy), qd = lxf_add(lxf_sub(ctr, rx), uy);
      lxf_draw_tri3d(*g, qa, qb, qc, r, gr, bl, false, true);
      lxf_draw_tri3d(*g, qa, qc, qd, r, gr, bl, false, true);
    };
    ligame_mod->entries["billboard3d"] = fn_val([draw_bb](const auto& a) -> Value {
      if (a.size() >= 7) draw_bb(a[0].as_double(), a[1].as_double(), a[2].as_double(), a[3].as_double(), a[4].as_int(), a[5].as_int(), a[6].as_int());
      return Value();
    });
    ligame_mod->entries["particle3d"] = fn_val([draw_bb](const auto& a) -> Value {
      if (a.size() >= 7) draw_bb(a[0].as_double(), a[1].as_double(), a[2].as_double(), a[3].as_double(), a[4].as_int(), a[5].as_int(), a[6].as_int());
      return Value();
    });
    ligame_mod->entries["mesh_new"] = fn_val([g](const auto&) -> Value {
      g->meshes.emplace_back(); return static_cast<int64_t>(g->meshes.size() - 1);
    });
    ligame_mod->entries["mesh_clear"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) { int64_t id = a[0].as_int(); if (id >= 0 && size_t(id) < g->meshes.size()) g->meshes[size_t(id)].clear(); }
      return Value();
    });
    ligame_mod->entries["mesh_add_tri"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 13) {
        int64_t id = a[0].as_int();
        if (id >= 0 && size_t(id) < g->meshes.size()) {
          LxfVec3 p1{a[1].as_double(), a[2].as_double(), a[3].as_double()};
          LxfVec3 p2{a[4].as_double(), a[5].as_double(), a[6].as_double()};
          LxfVec3 p3{a[7].as_double(), a[8].as_double(), a[9].as_double()};
          LxfVec3 n = lxf_norm(lxf_cross(lxf_sub(p2, p1), lxf_sub(p3, p1)));
          g->meshes[size_t(id)].push_back({p1.x, p1.y, p1.z, 0, 0, p2.x, p2.y, p2.z, 1, 0, p3.x, p3.y, p3.z, 0.5, 1, n, n, n, false, a[10].as_int(), a[11].as_int(), a[12].as_int()});
        }
      }
      return Value();
    });
    ligame_mod->entries["mesh_add_tri_uv"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 19) {
        int64_t id = a[0].as_int();
        if (id >= 0 && size_t(id) < g->meshes.size()) {
          LxfVec3 p1{a[1].as_double(), a[2].as_double(), a[3].as_double()};
          LxfVec3 p2{a[6].as_double(), a[7].as_double(), a[8].as_double()};
          LxfVec3 p3{a[11].as_double(), a[12].as_double(), a[13].as_double()};
          LxfVec3 n = lxf_norm(lxf_cross(lxf_sub(p2, p1), lxf_sub(p3, p1)));
          g->meshes[size_t(id)].push_back({p1.x, p1.y, p1.z, a[4].as_double(), a[5].as_double(),
                                           p2.x, p2.y, p2.z, a[9].as_double(), a[10].as_double(),
                                           p3.x, p3.y, p3.z, a[14].as_double(), a[15].as_double(),
                                           n, n, n, false, a[16].as_int(), a[17].as_int(), a[18].as_int()});
        }
      }
      return Value();
    });
    ligame_mod->entries["mesh_recompute_normals"] = fn_val([g](const auto& a) -> Value {
      if (a.empty()) return Value();
      int64_t id = a[0].as_int();
      if (id < 0 || size_t(id) >= g->meshes.size()) return Value();
      auto& tris = g->meshes[size_t(id)];
      auto key = [](double x, double y, double z) -> std::tuple<int64_t, int64_t, int64_t> {
        return {int64_t(std::llround(x * 1000.0)), int64_t(std::llround(y * 1000.0)), int64_t(std::llround(z * 1000.0))};
      };
      std::map<std::tuple<int64_t, int64_t, int64_t>, LxfVec3> acc;
      for (const auto& t : tris) {
        LxfVec3 fn = lxf_cross(lxf_sub({t.x2, t.y2, t.z2}, {t.x1, t.y1, t.z1}), lxf_sub({t.x3, t.y3, t.z3}, {t.x1, t.y1, t.z1}));
        acc[key(t.x1, t.y1, t.z1)] = lxf_add(acc[key(t.x1, t.y1, t.z1)], fn);
        acc[key(t.x2, t.y2, t.z2)] = lxf_add(acc[key(t.x2, t.y2, t.z2)], fn);
        acc[key(t.x3, t.y3, t.z3)] = lxf_add(acc[key(t.x3, t.y3, t.z3)], fn);
      }
      for (auto& t : tris) {
        t.n1 = lxf_norm(acc[key(t.x1, t.y1, t.z1)]);
        t.n2 = lxf_norm(acc[key(t.x2, t.y2, t.z2)]);
        t.n3 = lxf_norm(acc[key(t.x3, t.y3, t.z3)]);
        t.has_normals = true;
      }
      return Value();
    });
    ligame_mod->entries["mesh_draw"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 10) {
        int64_t id = a[0].as_int();
        if (id < 0 || size_t(id) >= g->meshes.size()) return Value();
        double tx = a[1].as_double(), ty = a[2].as_double(), tz = a[3].as_double();
        double rx = a[4].as_double(), ry = a[5].as_double(), rz = a[6].as_double();
        double sx = a[7].as_double(), sy = a[8].as_double(), sz = a[9].as_double();
        for (const auto& t : g->meshes[size_t(id)]) {
          LxfVec3 pa = lxf_rot({t.x1 * sx, t.y1 * sy, t.z1 * sz}, rx, ry, rz);
          LxfVec3 pb = lxf_rot({t.x2 * sx, t.y2 * sy, t.z2 * sz}, rx, ry, rz);
          LxfVec3 pc = lxf_rot({t.x3 * sx, t.y3 * sy, t.z3 * sz}, rx, ry, rz);
          pa.x += tx; pa.y += ty; pa.z += tz; pb.x += tx; pb.y += ty; pb.z += tz; pc.x += tx; pc.y += ty; pc.z += tz;
          double isx = std::abs(sx) > 1e-8 ? 1.0 / sx : 0.0;
          double isy = std::abs(sy) > 1e-8 ? 1.0 / sy : 0.0;
          double isz = std::abs(sz) > 1e-8 ? 1.0 / sz : 0.0;
          LxfVec3 na = t.has_normals ? lxf_norm(lxf_rot({t.n1.x * isx, t.n1.y * isy, t.n1.z * isz}, rx, ry, rz)) : lxf_norm(lxf_cross(lxf_sub(pb, pa), lxf_sub(pc, pa)));
          LxfVec3 nb = t.has_normals ? lxf_norm(lxf_rot({t.n2.x * isx, t.n2.y * isy, t.n2.z * isz}, rx, ry, rz)) : na;
          LxfVec3 nc = t.has_normals ? lxf_norm(lxf_rot({t.n3.x * isx, t.n3.y * isy, t.n3.z * isz}, rx, ry, rz)) : na;
          lxf_submit_tri_full(*g, pa, pb, pc, na, nb, nc, t.u1, t.v1, t.u2, t.v2, t.u3, t.v3, t.r, t.g, t.b, false, false, true);
        }
      }
      return Value();
    });
    // ---- LiGame 3D Ultra: Post-processing, AA, Shadows, Materials, Textures ----
    ligame_mod->entries["set_aa"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) g->aa_mode = int(std::clamp<int64_t>(a[0].as_int(), 0, 2));
      return Value();
    });
    ligame_mod->entries["set_shadows"] = fn_val([g](const auto& a) -> Value {
      g->shadows_enabled = a.empty() ? true : a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_shadow_res"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) g->shadow_res = int(std::clamp<int64_t>(a[0].as_int(), 128, 1024));
      return Value();
    });
    ligame_mod->entries["set_bloom"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 1) g->bloom_enabled = a[0].truthy();
      if (a.size() >= 2) g->bloom_threshold = std::clamp(a[1].as_double(), 0.05, 4.0);
      if (a.size() >= 3) g->bloom_intensity = std::clamp(a[2].as_double(), 0.0, 2.5);
      return Value();
    });
    ligame_mod->entries["set_tonemap"] = fn_val([g](const auto& a) -> Value {
      g->tonemap_enabled = a.empty() ? true : a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_material"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 3) {
        g->mat_roughness = std::clamp(a[0].as_double(), 0.05, 1.0);
        g->mat_metallic = std::clamp(a[1].as_double(), 0.0, 1.0);
        g->mat_emissive = std::clamp(a[2].as_double(), 0.0, 5.0);
      }
      return Value();
    });
    ligame_mod->entries["tex_new"] = fn_val([g](const auto& a) -> Value {
      if (a.size() < 2) return int64_t(0);
      int64_t w = a[0].as_int(), h = a[1].as_int();
      if (w <= 0 || h <= 0 || w > 2048 || h > 2048) return int64_t(0);
      if (g->textures.empty()) g->textures.emplace_back();
      LxfTexture tex; tex.width = int(w); tex.height = int(h); tex.rgba.assign(size_t(w) * h * 4, 255); tex.alive = true;
      g->textures.push_back(std::move(tex));
      return int64_t(g->textures.size() - 1);
    });
    ligame_mod->entries["tex_free"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) {
        int64_t id = a[0].as_int();
        if (id > 0 && size_t(id) < g->textures.size()) {
          g->textures[size_t(id)].alive = false; g->textures[size_t(id)].rgba.clear();
          if (g->bound_tex == id) g->bound_tex = 0;
        }
      }
      return Value();
    });
    ligame_mod->entries["tex_set_pixel"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 7) {
        int64_t id = a[0].as_int(), x = a[1].as_int(), y = a[2].as_int();
        if (id > 0 && size_t(id) < g->textures.size() && g->textures[size_t(id)].alive) {
          auto& tex = g->textures[size_t(id)];
          if (x >= 0 && y >= 0 && x < tex.width && y < tex.height) {
            size_t i = (size_t(y) * tex.width + x) * 4;
            tex.rgba[i] = uint8_t(std::clamp<int64_t>(a[3].as_int(), 0, 255));
            tex.rgba[i + 1] = uint8_t(std::clamp<int64_t>(a[4].as_int(), 0, 255));
            tex.rgba[i + 2] = uint8_t(std::clamp<int64_t>(a[5].as_int(), 0, 255));
            tex.rgba[i + 3] = uint8_t(std::clamp<int64_t>(a[6].as_int(), 0, 255));
          }
        }
      }
      return Value();
    });
    ligame_mod->entries["tex_load_bmp"] = fn_val([g](const auto& a) -> Value {
      if (a.empty()) return int64_t(0);
      std::ifstream ifs(a[0].to_str(), std::ios::binary);
      if (!ifs) return int64_t(0);
      uint8_t hdr[54]{}; ifs.read(reinterpret_cast<char*>(hdr), 54);
      if (ifs.gcount() != 54 || hdr[0] != 'B' || hdr[1] != 'M') return int64_t(0);
      uint32_t off = 0, dib = 0, comp = 0; int32_t w = 0, h = 0; uint16_t bpp = 0;
      std::memcpy(&off, hdr + 10, 4); std::memcpy(&dib, hdr + 14, 4);
      std::memcpy(&w, hdr + 18, 4); std::memcpy(&h, hdr + 22, 4);
      std::memcpy(&bpp, hdr + 28, 2); std::memcpy(&comp, hdr + 30, 4);
      if (dib < 40 || w <= 0 || w > 2048 || h == 0 || h < -2048 || h > 2048 || (bpp != 24 && bpp != 32) || comp != 0 || off < 54) return int64_t(0);
      bool td = h < 0; int ah = td ? -h : h;
      if (g->textures.empty()) g->textures.emplace_back();
      LxfTexture tex; tex.width = w; tex.height = ah; tex.rgba.assign(size_t(w) * ah * 4, 255); tex.alive = true;
      uint32_t bp = bpp / 8, rb = ((uint32_t(w) * bp) + 3u) & ~3u;
      std::vector<uint8_t> row(rb); ifs.seekg(off, std::ios::beg);
      for (int sy = 0; sy < ah; ++sy) {
        ifs.read(reinterpret_cast<char*>(row.data()), rb);
        if (!ifs) return int64_t(0);
        int dy = td ? sy : (ah - 1 - sy);
        for (int x = 0; x < w; ++x) {
          size_t di = (size_t(dy) * w + x) * 4;
          tex.rgba[di] = row[x * bp + 2]; tex.rgba[di + 1] = row[x * bp + 1]; tex.rgba[di + 2] = row[x * bp];
          tex.rgba[di + 3] = bp == 4 ? row[x * bp + 3] : 255;
        }
      }
      g->textures.push_back(std::move(tex));
      return int64_t(g->textures.size() - 1);
    });
    ligame_mod->entries["tex_procedural"] = fn_val([g](const auto& a) -> Value {
      if (a.size() < 8) return int64_t(0);
      int k = int(a[0].as_int()) & 7, sz = int(std::clamp<int64_t>(a[1].as_int(), 16, 512));
      int64_t r1 = a[2].as_int(), g1 = a[3].as_int(), b1 = a[4].as_int();
      int64_t r2 = a[5].as_int(), g2 = a[6].as_int(), b2 = a[7].as_int();
      if (g->textures.empty()) g->textures.emplace_back();
      LxfTexture tex; tex.width = sz; tex.height = sz; tex.rgba.assign(size_t(sz) * sz * 4, 255); tex.alive = true;
      for (int y = 0; y < sz; ++y) {
        double v = double(y) / sz;
        for (int x = 0; x < sz; ++x) {
          double u = double(x) / sz, t = 0.5, shade = 1.0;
          if (k == 0) {
            double tu = u * 2 - std::floor(u * 2), tv = v * 2 - std::floor(v * 2);
            int chk = (int(std::floor(u * 2)) + int(std::floor(v * 2))) & 1;
            double ed = std::min({tu, 1 - tu, tv, 1 - tv}), n = lxf_fbm_tile(u, v, 8, 3, 11);
            t = chk ? 0.85 : 0.12;
            if (ed < 0.05) { t = 0.0; shade = 0.42; } else if (ed < 0.10) shade = 1.12; else shade = 0.88 + 0.24 * n;
          } else if (k == 1) {
            double br = lxf_fbm_tile(u * 0.25, v * 2.0, 16, 3, 23);
            double pan = (u < 0.035 || u > 0.965 || v < 0.035 || v > 0.965 || std::abs(v - 0.5) < 0.02) ? 0.45 : 1.0;
            double rx = std::min(std::abs(u - 0.09), std::abs(u - 0.91));
            double ry = std::min({std::abs(v - 0.09), std::abs(v - 0.42), std::abs(v - 0.58), std::abs(v - 0.91)});
            t = std::clamp(0.35 + 0.45 * br + (rx * rx + ry * ry < 0.00055 ? 0.35 : 0.0), 0.0, 1.0);
            shade = pan * (0.86 + 0.28 * br);
          } else if (k == 2) {
            int row = int(std::floor(v * 4)); double bv = v * 4 - row, bu = u * 2 + (row & 1) * 0.5; bu -= std::floor(bu);
            double n = lxf_fbm_tile(u, v, 8, 4, 37); bool m = (bv < 0.08 || bu < 0.05);
            t = m ? 0.95 : (0.15 + 0.45 * n); shade = m ? 0.62 : (0.78 + 0.40 * n);
          } else if (k == 3) {
            double pl = std::floor(v * 4), pv = v * 4 - pl, n = lxf_fbm_tile(u, v, 6, 3, 53);
            t = (0.5 + 0.5 * std::sin((u * 3 + pl * 0.7 + n * 1.4) * LXF_PI * 6)) * 0.75 + n * 0.25;
            shade = pv < 0.05 ? 0.50 : 0.85 + 0.25 * n;
          } else if (k == 4) {
            double n1 = lxf_fbm_tile(u, v, 8, 4, 71), n2 = lxf_fbm_tile(u + 0.3, v + 0.7, 16, 2, 89);
            t = std::clamp(n1 * 0.7 + n2 * 0.3, 0.0, 1.0); shade = 0.72 + 0.52 * n2;
          } else if (k == 5) {
            double hx = u * 6, hy = v * 6, gx = std::abs(std::fmod(hx, 1.0) - 0.5) * 2;
            double gy = std::abs(std::fmod(hy + ((int(std::floor(hx)) & 1) ? 0.5 : 0.0), 1.0) - 0.5) * 2;
            double d = std::max(gx * 0.866 + gy * 0.5, gy), fac = lxf_fbm_tile(u, v, 8, 2, 97);
            if (d > 0.82) { t = 0.96; shade = 1.28; } else { t = 0.12 + 0.38 * fac; shade = 0.72 + 0.45 * (1 - d); }
          } else if (k == 6) {
            double a0 = std::sin(u * LXF_PI * 4 + std::cos(v * LXF_PI * 4) * 1.4), b0 = std::cos(v * LXF_PI * 6 - std::sin(u * LXF_PI * 4) * 1.2);
            double c0 = lxf_fbm_tile(u, v, 6, 3, 113), cr = std::pow(std::clamp(0.5 + 0.25 * a0 + 0.25 * b0, 0.0, 1.0), 2.2);
            t = std::clamp(cr * 0.75 + c0 * 0.35, 0.0, 1.0); shade = 0.80 + 0.45 * cr;
          } else {
            double n = lxf_fbm_tile(u, v, 4, 4, 131), vn = std::pow(std::abs(std::sin((u * 2 + v * 1.5 + n * 2.6) * LXF_PI)), 0.35);
            t = 1 - vn; shade = 0.85 + 0.25 * vn;
          }
          t = std::clamp(t, 0.0, 1.0);
          size_t i = (size_t(y) * sz + x) * 4;
          tex.rgba[i]     = uint8_t(std::clamp<int64_t>(int64_t((r1 + (r2 - r1) * t) * shade), 0, 255));
          tex.rgba[i + 1] = uint8_t(std::clamp<int64_t>(int64_t((g1 + (g2 - g1) * t) * shade), 0, 255));
          tex.rgba[i + 2] = uint8_t(std::clamp<int64_t>(int64_t((b1 + (b2 - b1) * t) * shade), 0, 255));
          tex.rgba[i + 3] = 255;
        }
      }
      g->textures.push_back(std::move(tex));
      return int64_t(g->textures.size() - 1);
    });
    ligame_mod->entries["bind_texture"] = fn_val([g](const auto& a) -> Value {
      int64_t id = a.empty() ? 0 : a[0].as_int();
      g->bound_tex = (id > 0 && size_t(id) < g->textures.size() && g->textures[size_t(id)].alive) ? id : 0;
      return Value();
    });
    ligame_mod->entries["dist3d"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return 0.0;
      double dx = a[3].as_double() - a[0].as_double(), dy = a[4].as_double() - a[1].as_double(), dz = a[5].as_double() - a[2].as_double();
      return std::sqrt(dx * dx + dy * dy + dz * dz);
    });
    ligame_mod->entries["collide_aabb3d"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 12) return false;
      double w1 = a[3].as_double(), h1 = a[4].as_double(), d1 = a[5].as_double();
      double w2 = a[9].as_double(), h2 = a[10].as_double(), d2 = a[11].as_double();
      if (w1 <= 0.0 || h1 <= 0.0 || d1 <= 0.0 || w2 <= 0.0 || h2 <= 0.0 || d2 <= 0.0) return false;
      return (std::abs(a[0].as_double() - a[6].as_double()) * 2.0 < (w1 + w2) &&
              std::abs(a[1].as_double() - a[7].as_double()) * 2.0 < (h1 + h2) &&
              std::abs(a[2].as_double() - a[8].as_double()) * 2.0 < (d1 + d2));
    });
    ligame_mod->entries["collide_sphere3d"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 8) return false;
      double r1 = a[3].as_double(), r2 = a[7].as_double();
      if (r1 < 0.0 || r2 < 0.0) return false;
      double dx = a[0].as_double() - a[4].as_double(), dy = a[1].as_double() - a[5].as_double(), dz = a[2].as_double() - a[6].as_double();
      double rr = r1 + r2;
      return (dx * dx + dy * dy + dz * dz) <= rr * rr;
    });
    ligame_mod->entries["ray_sphere_hit"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 10) return -1.0;
      double r = a[9].as_double();
      if (r < 0.0) return -1.0;
      double rx = a[3].as_double(), ry = a[4].as_double(), rz = a[5].as_double();
      double len2 = rx * rx + ry * ry + rz * rz;
      if (!std::isfinite(len2) || len2 < 1e-18) return -1.0;
      double inv_len = 1.0 / std::sqrt(len2);
      LxfVec3 dir{rx * inv_len, ry * inv_len, rz * inv_len};
      LxfVec3 oc{a[0].as_double() - a[6].as_double(), a[1].as_double() - a[7].as_double(), a[2].as_double() - a[8].as_double()};
      double b = lxf_dot(oc, dir), c = lxf_dot(oc, oc) - r * r;
      double disc = b * b - c;
      if (disc < 0.0) return -1.0;
      double s = std::sqrt(disc), t0 = -b - s;
      if (t0 >= 0.0) return t0;
      double t1 = -b + s;
      return t1 >= 0.0 ? t1 : -1.0;
    });
    ligame_mod->entries["project_x3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() < 3) return static_cast<int64_t>(-1);
      LxfScreenPt sp{};
      if (!lxf_proj(*g, lxf_world_to_cam(*g, {a[0].as_double(), a[1].as_double(), a[2].as_double()}), sp))
        return static_cast<int64_t>(-1);
      return static_cast<int64_t>(std::lround(sp.x));
    });
    ligame_mod->entries["project_y3d"] = fn_val([g](const auto& a) -> Value {
      if (a.size() < 3) return static_cast<int64_t>(-1);
      LxfScreenPt sp{};
      if (!lxf_proj(*g, lxf_world_to_cam(*g, {a[0].as_double(), a[1].as_double(), a[2].as_double()}), sp))
        return static_cast<int64_t>(-1);
      return static_cast<int64_t>(std::lround(sp.y));
    });
    ligame_mod->entries["triangle_count"] = fn_val([g](const auto&) -> Value { return g->tri_count; });

    ligame_mod->entries["present"] = fn_val([g](const auto&) -> Value {
      if (!g->initialized) return Value();
      if (g->in_3d_pass) lxf_flush_3d(*g);
      g->prev_key_state = g->key_state;
      g->prev_mock_keys = g->mock_keys;
      g->mouse_wheel_frame = g->mouse_wheel_accum;
      g->mouse_wheel_accum = 0;
#ifdef _WIN32
      if (g->hwnd && !g->headless) {
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
          if (msg.message == WM_QUIT) { g->open = false; break; }
          TranslateMessage(&msg);
          DispatchMessageA(&msg);
        }
        if (g->hwnd && g->open && !IsIconic(g->hwnd)) {
          size_t px_count = static_cast<size_t>(g->width) * static_cast<size_t>(g->height);
          const uint8_t* src = g->rgb.data();
          uint8_t* dst = g->bgra.data();
          for (size_t i = 0; i < px_count; ++i) {
            dst[0] = src[2]; dst[1] = src[1]; dst[2] = src[0]; dst[3] = 255;
            src += 3; dst += 4;
          }
          HDC hdc = GetDC(g->hwnd);
          if (hdc) {
            lxf_blit_bgra(g.get(), g->hwnd, hdc);
            ReleaseDC(g->hwnd, hdc);
          }
        }
      }
#endif
      g->mouse_dx = g->mouse_x - g->prev_mouse_x;
      g->mouse_dy = g->mouse_y - g->prev_mouse_y;
      g->prev_mouse_x = g->mouse_x;
      g->prev_mouse_y = g->mouse_y;
      auto now = std::chrono::steady_clock::now();
      if (g->target_fps > 0 && !g->headless) {
        auto next_tp = g->last_tp + std::chrono::microseconds(1000000 / g->target_fps);
        if (now < next_tp) {
          std::this_thread::sleep_until(next_tp);
          now = std::chrono::steady_clock::now();
        }
      }
      double dt = std::chrono::duration<double>(now - g->last_tp).count();
      g->last_delta = dt > 0.0 ? std::min(dt, 0.25) : 0.001;
      g->current_fps = dt > 0.0001 ? 1.0 / dt : 60.0;
      g->last_tp = now;
      g->frame_count++;
      return Value();
    });
    ligame_mod->entries["close"] = fn_val([g](const auto&) -> Value {
      g->open = false;
#ifdef _WIN32
      if (g->hwnd) {
        HWND h = g->hwnd;
        g->hwnd = nullptr;
        DestroyWindow(h);
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {}
      }
#endif
      return Value();
    });
    ligame_mod->entries["save_frame"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized || a.empty()) return false;
      std::string p = a[0].to_str();
      std::string low = p;
      for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      std::ofstream ofs(p, std::ios::binary);
      if (!ofs) return false;
      if (low.size() >= 4 && low.substr(low.size() - 4) == ".bmp") {
        uint32_t row_bytes = static_cast<uint32_t>((g->width * 3 + 3) & ~3);
        uint32_t img_size = row_bytes * static_cast<uint32_t>(g->height);
        uint32_t file_size = 54 + img_size;
        uint8_t hdr[54]{};
        hdr[0] = 'B'; hdr[1] = 'M';
        std::memcpy(hdr + 2, &file_size, 4);
        uint32_t off = 54; std::memcpy(hdr + 10, &off, 4);
        uint32_t dib = 40; std::memcpy(hdr + 14, &dib, 4);
        int32_t w = g->width, h = g->height;
        std::memcpy(hdr + 18, &w, 4); std::memcpy(hdr + 22, &h, 4);
        uint16_t planes = 1, bpp = 24;
        std::memcpy(hdr + 26, &planes, 2); std::memcpy(hdr + 28, &bpp, 2);
        std::memcpy(hdr + 34, &img_size, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 54);
        std::vector<uint8_t> row(row_bytes, 0);
        for (int y = g->height - 1; y >= 0; --y) {
          for (int x = 0; x < g->width; ++x) {
            size_t idx = (static_cast<size_t>(y) * g->width + x) * 3;
            row[x * 3 + 0] = g->rgb[idx + 2];
            row[x * 3 + 1] = g->rgb[idx + 1];
            row[x * 3 + 2] = g->rgb[idx + 0];
          }
          ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
        }
        return ofs.good();
      }
      ofs << "P6\n" << g->width << " " << g->height << "\n255\n";
      ofs.write(reinterpret_cast<const char*>(g->rgb.data()), static_cast<std::streamsize>(g->rgb.size()));
      return ofs.good();
    });
    auto mock_down = [](const std::map<std::string, bool>& m, const std::string& k) -> bool {
      auto it = m.find(k);
      return it != m.end() && it->second;
    };
    ligame_mod->entries["key_down"] = fn_val([g, upper_str, mock_down](const auto& a) -> Value {
      if (a.empty()) return false;
      std::string k = upper_str(a[0].to_str());
      if (mock_down(g->mock_keys, k)) return true;
      int vk = lxf_key_to_vk(k);
      if (vk > 0 && vk < 256 && g->key_state[vk]) return true;
#ifdef _WIN32
      if (g->hwnd == nullptr || g->headless || GetForegroundWindow() == g->hwnd) {
        if (vk != 0 && (GetAsyncKeyState(vk) & 0x8000)) return true;
      }
#endif
      return false;
    });
    ligame_mod->entries["key_pressed"] = fn_val([g, upper_str, mock_down](const auto& a) -> Value {
      if (a.empty()) return false;
      std::string k = upper_str(a[0].to_str());
      if (mock_down(g->mock_keys, k) && !mock_down(g->prev_mock_keys, k)) return true;
      int vk = lxf_key_to_vk(k);
      return (vk > 0 && vk < 256 && g->key_state[vk] && !g->prev_key_state[vk]);
    });
    ligame_mod->entries["key_released"] = fn_val([g, upper_str, mock_down](const auto& a) -> Value {
      if (a.empty()) return false;
      std::string k = upper_str(a[0].to_str());
      if (!mock_down(g->mock_keys, k) && mock_down(g->prev_mock_keys, k)) return true;
      int vk = lxf_key_to_vk(k);
      return (vk > 0 && vk < 256 && !g->key_state[vk] && g->prev_key_state[vk]);
    });
    ligame_mod->entries["mock_key"] = fn_val([g, upper_str](const auto& a) -> Value {
      if (a.size() >= 2) g->mock_keys[upper_str(a[0].to_str())] = a[1].truthy();
      return Value();
    });
    ligame_mod->entries["mouse_x"] = fn_val([g](const auto&) -> Value { return g->mouse_x; });
    ligame_mod->entries["mouse_y"] = fn_val([g](const auto&) -> Value { return g->mouse_y; });
    ligame_mod->entries["mouse_dx"] = fn_val([g](const auto&) -> Value { return g->mouse_dx; });
    ligame_mod->entries["mouse_dy"] = fn_val([g](const auto&) -> Value { return g->mouse_dy; });
    ligame_mod->entries["mouse_wheel"] = fn_val([g](const auto&) -> Value { return g->mouse_wheel_frame; });
    ligame_mod->entries["mouse_down"] = fn_val([g, upper_str](const auto& a) -> Value {
      std::string b = a.empty() ? "LEFT" : upper_str(a[0].to_str());
      if (b == "RIGHT") return g->mouse_right;
      if (b == "MIDDLE") return g->mouse_middle;
      return g->mouse_left;
    });
    ligame_mod->entries["collide_rect"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 8) return false;
      int64_t x1 = a[0].as_int(), y1 = a[1].as_int(), w1 = a[2].as_int(), h1 = a[3].as_int();
      int64_t x2 = a[4].as_int(), y2 = a[5].as_int(), w2 = a[6].as_int(), h2 = a[7].as_int();
      if (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0) return false;
      return (x1 < x2 + w2 && x1 + w1 > x2 && y1 < y2 + h2 && y1 + h1 > y2);
    });
    ligame_mod->entries["collide_point_rect"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return false;
      int64_t px = a[0].as_int(), py = a[1].as_int();
      int64_t x = a[2].as_int(), y = a[3].as_int(), w = a[4].as_int(), h = a[5].as_int();
      if (w <= 0 || h <= 0) return false;
      return (px >= x && px < x + w && py >= y && py < y + h);
    });
    ligame_mod->entries["collide_circle"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return false;
      double r1 = a[2].as_double(), r2 = a[5].as_double();
      if (r1 < 0.0 || r2 < 0.0) return false;
      double dx = a[0].as_double() - a[3].as_double(), dy = a[1].as_double() - a[4].as_double();
      double sr = r1 + r2;
      return (dx * dx + dy * dy) <= sr * sr;
    });
    ligame_mod->entries["fps"] = fn_val([g](const auto&) -> Value { return g->current_fps; });
    ligame_mod->entries["delta"] = fn_val([g](const auto&) -> Value { return g->last_delta; });
    ligame_mod->entries["time_elapsed"] = fn_val([g](const auto&) -> Value {
      if (!g->initialized) return 0.0;
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - g->start_tp).count();
    });
    ligame_mod->entries["frame_count"] = fn_val([g](const auto&) -> Value { return g->frame_count; });
    ligame_mod->entries["width"] = fn_val([g](const auto&) -> Value { return static_cast<int64_t>(g->width); });
    ligame_mod->entries["height"] = fn_val([g](const auto&) -> Value { return static_cast<int64_t>(g->height); });
    root->vars["ligame"] = ligame_mod;

    // ---- ffi (Foreign Function Interface — C/C++/Rust/C# shared libraries) ----
    auto ffi_handles = std::make_shared<std::vector<void*>>(1, nullptr);
    auto ffi_sym = [ffi_handles](int64_t h, const std::string& sym) -> void* {
      if (h <= 0 || size_t(h) >= ffi_handles->size() || !(*ffi_handles)[size_t(h)] || sym.empty()) return nullptr;
#ifdef _WIN32
      return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>((*ffi_handles)[size_t(h)]), sym.c_str()));
#else
      return dlsym((*ffi_handles)[size_t(h)], sym.c_str());
#endif
    };
    auto ffi_mod = make_module();
    ffi_mod->entries["load"] = fn_val([ffi_handles](const auto& a) -> Value {
      if (a.empty()) return int64_t(0);
      std::string p = a[0].to_str();
      if (p.empty()) return int64_t(0);
#ifdef _WIN32
      void* lib = reinterpret_cast<void*>(LoadLibraryA(p.c_str()));
#else
      void* lib = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
#endif
      if (!lib) return int64_t(0);
      ffi_handles->push_back(lib);
      return int64_t(ffi_handles->size() - 1);
    });
    ffi_mod->entries["close"] = fn_val([ffi_handles](const auto& a) -> Value {
      if (a.empty()) return false;
      int64_t h = a[0].as_int();
      if (h <= 0 || size_t(h) >= ffi_handles->size() || !(*ffi_handles)[size_t(h)]) return false;
#ifdef _WIN32
      BOOL ok = FreeLibrary(reinterpret_cast<HMODULE>((*ffi_handles)[size_t(h)]));
      (*ffi_handles)[size_t(h)] = nullptr;
      return bool(ok);
#else
      int rc = dlclose((*ffi_handles)[size_t(h)]);
      (*ffi_handles)[size_t(h)] = nullptr;
      return rc == 0;
#endif
    });
    ffi_mod->entries["has"] = fn_val([ffi_sym](const auto& a) -> Value {
      return (a.size() >= 2 && ffi_sym(a[0].as_int(), a[1].to_str()) != nullptr);
    });
    ffi_mod->entries["call_i64_0"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 2) return int64_t(0);
      auto fn = reinterpret_cast<int64_t(*)()>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn() : int64_t(0);
    });
    ffi_mod->entries["call_i64_1"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 3) return int64_t(0);
      auto fn = reinterpret_cast<int64_t(*)(int64_t)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_int()) : int64_t(0);
    });
    ffi_mod->entries["call_i64_2"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 4) return int64_t(0);
      auto fn = reinterpret_cast<int64_t(*)(int64_t, int64_t)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_int(), a[3].as_int()) : int64_t(0);
    });
    ffi_mod->entries["call_i64_3"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 5) return int64_t(0);
      auto fn = reinterpret_cast<int64_t(*)(int64_t, int64_t, int64_t)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_int(), a[3].as_int(), a[4].as_int()) : int64_t(0);
    });
    ffi_mod->entries["call_f64_0"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 2) return 0.0;
      auto fn = reinterpret_cast<double(*)()>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn() : 0.0;
    });
    ffi_mod->entries["call_f64_1"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 3) return 0.0;
      auto fn = reinterpret_cast<double(*)(double)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_double()) : 0.0;
    });
    ffi_mod->entries["call_f64_2"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 4) return 0.0;
      auto fn = reinterpret_cast<double(*)(double, double)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_double(), a[3].as_double()) : 0.0;
    });
    ffi_mod->entries["call_f64_3"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 5) return 0.0;
      auto fn = reinterpret_cast<double(*)(double, double, double)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      return fn ? fn(a[2].as_double(), a[3].as_double(), a[4].as_double()) : 0.0;
    });
    ffi_mod->entries["call_str_0"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 2) return std::string("");
      auto fn = reinterpret_cast<const char*(*)()>(ffi_sym(a[0].as_int(), a[1].to_str()));
      const char* r = fn ? fn() : nullptr;
      return std::string(r ? r : "");
    });
    ffi_mod->entries["call_str_1"] = fn_val([ffi_sym](const auto& a) -> Value {
      if (a.size() < 3) return std::string("");
      auto fn = reinterpret_cast<const char*(*)(const char*)>(ffi_sym(a[0].as_int(), a[1].to_str()));
      std::string in = a[2].to_str();
      const char* r = fn ? fn(in.c_str()) : nullptr;
      return std::string(r ? r : "");
    });
    root->vars["ffi"] = ffi_mod;

    // ---- crypto ----
    auto crypto_mod = make_module();
    crypto_mod->entries["sha256"] = fn_val([](const auto& a) -> Value {
      static const uint32_t k[64] = {
          0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
          0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
          0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
          0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
          0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
          0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
          0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
          0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
      auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
      uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
      std::string in = a.empty() ? "" : a[0].to_str();
      std::vector<uint8_t> data(in.begin(), in.end());
      uint64_t bl = static_cast<uint64_t>(data.size()) * 8;
      data.push_back(0x80);
      while ((data.size() % 64) != 56) data.push_back(0);
      for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bl >> (i * 8)) & 0xFF));
      for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i)
          w[i] = (static_cast<uint32_t>(data[off + i * 4]) << 24) |
                 (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
                 (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
                 static_cast<uint32_t>(data[off + i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
          uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
          uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
          w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t A = h[0], B = h[1], C = h[2], D = h[3], E = h[4], F = h[5], G = h[6], H = h[7];
        for (int i = 0; i < 64; ++i) {
          uint32_t S1 = rotr(E, 6) ^ rotr(E, 11) ^ rotr(E, 25);
          uint32_t ch = (E & F) ^ ((~E) & G);
          uint32_t t1 = H + S1 + ch + k[i] + w[i];
          uint32_t S0 = rotr(A, 2) ^ rotr(A, 13) ^ rotr(A, 22);
          uint32_t maj = (A & B) ^ (A & C) ^ (B & C);
          uint32_t t2 = S0 + maj;
          H = G; G = F; F = E; E = D + t1; D = C; C = B; B = A; A = t1 + t2;
        }
        h[0] += A; h[1] += B; h[2] += C; h[3] += D;
        h[4] += E; h[5] += F; h[6] += G; h[7] += H;
      }
      std::ostringstream oss;
      oss << std::hex << std::setfill('0');
      for (uint32_t v : h) oss << std::setw(8) << v;
      return oss.str();
    });
    crypto_mod->entries["b64_encode"] = fn_val([](const auto& a) -> Value {
      static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      std::string in = a.empty() ? "" : a[0].to_str(), out;
      int val = 0, valb = -6;
      for (unsigned char c : in) {
        val = (val << 8) + c; valb += 8;
        while (valb >= 0) { out.push_back(tbl[(val >> valb) & 0x3F]); valb -= 6; }
      }
      if (valb > -6) out.push_back(tbl[((val << 8) >> (valb + 8)) & 0x3F]);
      while (out.size() % 4) out.push_back('=');
      return out;
    });
    crypto_mod->entries["b64_decode"] = fn_val([](const auto& a) -> Value {
      static const int T[256] = {
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
          -1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
          -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
      std::string in = a.empty() ? "" : a[0].to_str(), out;
      int val = 0, valb = -8;
      for (unsigned char c : in) {
        if (T[c] == -1) break;
        val = (val << 6) + T[c]; valb += 6;
        if (valb >= 0) { out.push_back(static_cast<char>((val >> valb) & 0xFF)); valb -= 8; }
      }
      return out;
    });
    crypto_mod->entries["hex_encode"] = fn_val([](const auto& a) -> Value {
      std::string in = a.empty() ? "" : a[0].to_str();
      std::ostringstream oss;
      oss << std::hex << std::setfill('0');
      for (unsigned char c : in) oss << std::setw(2) << static_cast<int>(c);
      return oss.str();
    });
    root->vars["crypto"] = crypto_mod;

    // ---- path ----
    auto path_mod = make_module();
    path_mod->entries["join"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return a.empty() ? std::string("") : a[0].to_str();
      return (fs::path(a[0].to_str()) / fs::path(a[1].to_str())).lexically_normal().string();
    });
    path_mod->entries["basename"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).filename().string();
    });
    path_mod->entries["dirname"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).parent_path().string();
    });
    path_mod->entries["ext"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).extension().string();
    });
    root->vars["path"] = path_mod;

    // ---- tr (Turkish UTF-8 locale module) ----
    auto tr_mod = make_module();
    tr_mod->entries["upper"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("") : utf8::upper_tr(a[0].to_str()); });
    tr_mod->entries["lower"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("") : utf8::lower_tr(a[0].to_str()); });
    tr_mod->entries["title"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("") : utf8::title_tr(a[0].to_str()); });
    tr_mod->entries["fold"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("") : utf8::fold_ascii_tr(a[0].to_str()); });
    tr_mod->entries["slug"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("") : utf8::slug_tr(a[0].to_str()); });
    tr_mod->entries["compare"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return int64_t(0);
      return utf8::tr_compare(a[0].to_str(), a[1].to_str());
    });
    tr_mod->entries["is_vowel"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::string s = a[0].to_str();
      if (s.empty()) return false;
      size_t pos = 0;
      return utf8::tr_is_vowel_cp(utf8::decode_next(s.data(), s.size(), pos));
    });
    tr_mod->entries["count_vowels"] = fn_val([](const auto& a) -> Value { return a.empty() ? int64_t(0) : utf8::tr_count_vowels(a[0].to_str()); });
    tr_mod->entries["word_count"] = fn_val([](const auto& a) -> Value { return a.empty() ? int64_t(0) : utf8::tr_word_count(a[0].to_str()); });
    tr_mod->entries["number_to_words"] = fn_val([](const auto& a) -> Value { return a.empty() ? std::string("sıfır") : utf8::tr_number_to_words(a[0].as_int()); });
    root->vars["tr"] = tr_mod;

    // ---- vec (2D/3D vector & game math utilities) ----
    auto vec_mod = make_module();
    vec_mod->entries["len3"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) return 0.0;
      double x = a[0].as_double(), y = a[1].as_double(), z = a[2].as_double();
      return std::sqrt(x * x + y * y + z * z);
    });
    vec_mod->entries["dist3"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return 0.0;
      double dx = a[3].as_double() - a[0].as_double(), dy = a[4].as_double() - a[1].as_double(), dz = a[5].as_double() - a[2].as_double();
      return std::sqrt(dx * dx + dy * dy + dz * dz);
    });
    vec_mod->entries["dot3"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return 0.0;
      return a[0].as_double() * a[3].as_double() + a[1].as_double() * a[4].as_double() + a[2].as_double() * a[5].as_double();
    });
    vec_mod->entries["lerp"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) return 0.0;
      return a[0].as_double() + (a[1].as_double() - a[0].as_double()) * a[2].as_double();
    });
    vec_mod->entries["clamp"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) return 0.0;
      return std::max(a[1].as_double(), std::min(a[2].as_double(), a[0].as_double()));
    });
    vec_mod->entries["smoothstep"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) return 0.0;
      double e0 = a[0].as_double(), e1 = a[1].as_double(), x = a[2].as_double();
      double d = e1 - e0;
      double t = std::abs(d) > 1e-12 ? std::max(0.0, std::min(1.0, (x - e0) / d)) : 0.0;
      return t * t * (3.0 - 2.0 * t);
    });
    vec_mod->entries["remap"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 5) return 0.0;
      double v = a[0].as_double(), lo1 = a[1].as_double(), hi1 = a[2].as_double(), lo2 = a[3].as_double(), hi2 = a[4].as_double();
      double d = hi1 - lo1;
      double t = std::abs(d) > 1e-12 ? (v - lo1) / d : 0.0;
      return lo2 + (hi2 - lo2) * t;
    });
    vec_mod->entries["deg"] = fn_val([](const auto& a) -> Value { return a.empty() ? 0.0 : a[0].as_double() * (180.0 / 3.14159265358979323846); });
    vec_mod->entries["rad"] = fn_val([](const auto& a) -> Value { return a.empty() ? 0.0 : a[0].as_double() * (3.14159265358979323846 / 180.0); });
    vec_mod->entries["angle2d"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 4) return 0.0;
      return std::atan2(a[3].as_double() - a[1].as_double(), a[2].as_double() - a[0].as_double()) * (180.0 / 3.14159265358979323846);
    });
    root->vars["vec"] = vec_mod;

    // ---- color (Hex/RGB/HSL/Luminance utilities) ----
    auto parse_hex_rgb = [](std::string s) -> int64_t {
      if (!s.empty() && s[0] == '#') s = s.substr(1);
      if (s.size() == 3) s = std::string() + s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
      if (s.size() < 6) return 0;
      return std::strtoll(s.substr(0, 6).c_str(), nullptr, 16);
    };
    auto hsl_to_rgb = [](double h, double s, double l, int64_t& r, int64_t& g, int64_t& b) {
      h = std::fmod(h, 360.0); if (h < 0.0) h += 360.0;
      s = std::max(0.0, std::min(1.0, s)); l = std::max(0.0, std::min(1.0, l));
      double c = (1.0 - std::abs(2.0 * l - 1.0)) * s;
      double x = c * (1.0 - std::abs(std::fmod(h / 60.0, 2.0) - 1.0));
      double m = l - c * 0.5, rf = 0, gf = 0, bf = 0;
      if (h < 60) { rf = c; gf = x; }
      else if (h < 120) { rf = x; gf = c; }
      else if (h < 180) { gf = c; bf = x; }
      else if (h < 240) { gf = x; bf = c; }
      else if (h < 300) { rf = x; bf = c; }
      else { rf = c; bf = x; }
      r = std::clamp<int64_t>(std::llround((rf + m) * 255.0), 0, 255);
      g = std::clamp<int64_t>(std::llround((gf + m) * 255.0), 0, 255);
      b = std::clamp<int64_t>(std::llround((bf + m) * 255.0), 0, 255);
    };
    auto color_mod = make_module();
    color_mod->entries["rgb_hex"] = fn_val([](const auto& a) -> Value {
      int64_t r = a.size() > 0 ? std::clamp<int64_t>(a[0].as_int(), 0, 255) : 0;
      int64_t g = a.size() > 1 ? std::clamp<int64_t>(a[1].as_int(), 0, 255) : 0;
      int64_t b = a.size() > 2 ? std::clamp<int64_t>(a[2].as_int(), 0, 255) : 0;
      char buf[16];
      std::snprintf(buf, sizeof(buf), "#%02X%02X%02X", static_cast<unsigned>(r), static_cast<unsigned>(g), static_cast<unsigned>(b));
      return std::string(buf);
    });
    color_mod->entries["hex_r"] = fn_val([parse_hex_rgb](const auto& a) -> Value { return a.empty() ? int64_t(0) : ((parse_hex_rgb(a[0].to_str()) >> 16) & 0xFF); });
    color_mod->entries["hex_g"] = fn_val([parse_hex_rgb](const auto& a) -> Value { return a.empty() ? int64_t(0) : ((parse_hex_rgb(a[0].to_str()) >> 8) & 0xFF); });
    color_mod->entries["hex_b"] = fn_val([parse_hex_rgb](const auto& a) -> Value { return a.empty() ? int64_t(0) : (parse_hex_rgb(a[0].to_str()) & 0xFF); });
    color_mod->entries["lerp_r"] = fn_val([](const auto& a) -> Value { return a.size() < 3 ? int64_t(0) : std::clamp<int64_t>(std::llround(a[0].as_int() + (a[1].as_int() - a[0].as_int()) * a[2].as_double()), 0, 255); });
    color_mod->entries["lerp_g"] = fn_val([](const auto& a) -> Value { return a.size() < 3 ? int64_t(0) : std::clamp<int64_t>(std::llround(a[0].as_int() + (a[1].as_int() - a[0].as_int()) * a[2].as_double()), 0, 255); });
    color_mod->entries["lerp_b"] = fn_val([](const auto& a) -> Value { return a.size() < 3 ? int64_t(0) : std::clamp<int64_t>(std::llround(a[0].as_int() + (a[1].as_int() - a[0].as_int()) * a[2].as_double()), 0, 255); });
    color_mod->entries["hsl_r"] = fn_val([hsl_to_rgb](const auto& a) -> Value { int64_t r=0,g=0,b=0; if (a.size()>=3) hsl_to_rgb(a[0].as_double(),a[1].as_double(),a[2].as_double(),r,g,b); return r; });
    color_mod->entries["hsl_g"] = fn_val([hsl_to_rgb](const auto& a) -> Value { int64_t r=0,g=0,b=0; if (a.size()>=3) hsl_to_rgb(a[0].as_double(),a[1].as_double(),a[2].as_double(),r,g,b); return g; });
    color_mod->entries["hsl_b"] = fn_val([hsl_to_rgb](const auto& a) -> Value { int64_t r=0,g=0,b=0; if (a.size()>=3) hsl_to_rgb(a[0].as_double(),a[1].as_double(),a[2].as_double(),r,g,b); return b; });
    color_mod->entries["luma"] = fn_val([](const auto& a) -> Value { return a.size() < 3 ? 0.0 : (0.2126 * a[0].as_int() + 0.7152 * a[1].as_int() + 0.0722 * a[2].as_int()); });
    root->vars["color"] = color_mod;

    // ---- timer (high-resolution profiling & Turkish duration formatting) ----
    auto timer_mod = make_module();
    timer_mod->entries["now_ms"] = fn_val([](const auto&) -> Value {
      return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    });
    timer_mod->entries["now_us"] = fn_val([](const auto&) -> Value {
      return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    });
    timer_mod->entries["since_ms"] = fn_val([](const auto& a) -> Value {
      int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
      return a.empty() ? int64_t(0) : (now - a[0].as_int());
    });
    timer_mod->entries["format_ms"] = fn_val([](const auto& a) -> Value {
      int64_t ms = a.empty() ? 0 : std::max<int64_t>(0, a[0].as_int());
      char buf[64];
      if (ms < 1000) std::snprintf(buf, sizeof(buf), "%lld ms", static_cast<long long>(ms));
      else if (ms < 60000) std::snprintf(buf, sizeof(buf), "%.2f sn", static_cast<double>(ms) / 1000.0);
      else std::snprintf(buf, sizeof(buf), "%lld dk %.2f sn", static_cast<long long>(ms / 60000), static_cast<double>(ms % 60000) / 1000.0);
      return std::string(buf);
    });
    timer_mod->entries["fps_from_ms"] = fn_val([](const auto& a) -> Value {
      double fms = a.empty() ? 0.0 : a[0].as_double();
      return fms > 1e-6 ? 1000.0 / fms : 0.0;
    });
    root->vars["timer"] = timer_mod;

    auto lai_mod = make_module();
    lai_mod->entries["devices"] = fn_val([](const auto&) -> Value {
      return lityx_lai::devices_report_json();
    });
    lai_mod->entries["hw"] = fn_val([](const auto&) -> Value {
      return lityx_lai::hardware_report_json();
    });
    lai_mod->entries["packs"] = fn_val([](const auto&) -> Value {
      return lityx_lai::list_packs_json();
    });
    lai_mod->entries["train"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) throw ThrowSig{"lai.train(data_path, out_lai_path) requires 2 arguments"};
      std::string dp = a[0].to_str();
      std::string op = a[1].to_str();
      auto r = lityx_lai::train_and_save(dp, op, true);
      if (!r.ok) throw ThrowSig{"LAI training failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    lai_mod->entries["train_auto"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) throw ThrowSig{"lai.train_auto(data_path) requires a dataset path"};
      auto r = lityx_lai::train_and_save(a[0].to_str(), "model.lai", true);
      if (!r.ok) throw ThrowSig{"LAI training failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    // lai.train_pro(data_path, out_path, preset="auto", precision="f32", epochs=0, system_prompt="", std_packs="", deep_packs="")
    lai_mod->entries["train_pro"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) throw ThrowSig{"lai.train_pro(data_path, out_lai_path, [preset, precision, epochs, system_prompt, std_packs, deep_packs]) requires at least 2 arguments"};
      lityx_lai::TrainOptions opts;
      std::string dp = a[0].to_str();
      std::string op = a[1].to_str();
      if (a.size() >= 3 && !a[2].to_str().empty()) opts.preset = a[2].to_str();
      if (a.size() >= 4 && !a[3].to_str().empty()) opts.precision = a[3].to_str();
      if (a.size() >= 5) opts.epochs = static_cast<int64_t>(a[4].as_int());
      if (a.size() >= 6) opts.system_prompt = a[5].to_str();
      if (a.size() >= 7 && !a[6].to_str().empty()) opts.std_packs.push_back(a[6].to_str());
      if (a.size() >= 8 && !a[7].to_str().empty()) opts.deep_packs.push_back(a[7].to_str());
      opts.verbose = true;
      auto r = lityx_lai::train_with_options(dp, op, opts);
      if (!r.ok) throw ThrowSig{"LAI training failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    // lai.train_pack(packs_csv, out_path="model.lai", deep=false, precision="f32", preset="auto")
    lai_mod->entries["train_pack"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) throw ThrowSig{"lai.train_pack(packs_csv, [out_path, deep, precision, preset]) requires packs_csv"};
      lityx_lai::TrainOptions opts;
      std::string packs_csv = a[0].to_str();
      std::string op = a.size() >= 2 && !a[1].to_str().empty() ? a[1].to_str() : "model.lai";
      bool deep = a.size() >= 3 ? a[2].truthy() : false;
      if (a.size() >= 4 && !a[3].to_str().empty()) opts.precision = a[3].to_str();
      if (a.size() >= 5 && !a[4].to_str().empty()) opts.preset = a[4].to_str();
      if (deep) opts.deep_packs.push_back(packs_csv);
      else opts.std_packs.push_back(packs_csv);
      opts.verbose = true;
      auto r = lityx_lai::train_with_options("", op, opts);
      if (!r.ok) throw ThrowSig{"LAI pack training failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    // lai.finetune(base_lai_path, data_path, out_lai_path)
    lai_mod->entries["finetune"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) throw ThrowSig{"lai.finetune(base_lai_path, data_path, out_lai_path) requires 3 arguments"};
      auto r = lityx_lai::fine_tune_and_save(a[0].to_str(), a[1].to_str(), a[2].to_str(), true);
      if (!r.ok) throw ThrowSig{"LAI fine-tuning failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    // lai.finetune_pro(base_lai_path, data_path, out_lai_path, epochs=0, lr=0.0, freeze_layers=0, freeze_emb=false, replay_data_path="", system_prompt="", precision="", anchor_wd=0.02, wise_ft_alpha=-1.0)
    lai_mod->entries["finetune_pro"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) throw ThrowSig{"lai.finetune_pro(base_lai_path, data_path, out_lai_path, [epochs, lr, freeze_layers, freeze_emb, replay_data_path, system_prompt, precision, anchor_wd, wise_ft_alpha]) requires at least 3 arguments"};
      lityx_lai::FineTuneOptions opts;
      std::string bp = a[0].to_str();
      std::string dp = a[1].to_str();
      std::string op = a[2].to_str();
      if (a.size() >= 4) opts.epochs = static_cast<int64_t>(a[3].as_int());
      if (a.size() >= 5) opts.learning_rate = static_cast<float>(a[4].as_double());
      if (a.size() >= 6) opts.freeze_layers = static_cast<int>(a[5].as_int());
      if (a.size() >= 7) opts.freeze_emb = a[6].truthy();
      if (a.size() >= 8) opts.replay_data_path = a[7].to_str();
      if (a.size() >= 9) opts.system_prompt = a[8].to_str();
      if (a.size() >= 10) opts.precision = a[9].to_str();
      if (a.size() >= 11) opts.anchor_wd = static_cast<float>(a[10].as_double());
      if (a.size() >= 12) opts.wise_ft_alpha = static_cast<float>(a[11].as_double());
      opts.verbose = true;
      auto r = lityx_lai::fine_tune_with_options(bp, dp, op, opts);
      if (!r.ok) throw ThrowSig{"LAI fine-tuning failed: " + r.error};
      return lityx_lai::train_result_json(r);
    });
    lai_mod->entries["inspect"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("{\"ok\":false,\"error\":\"missing path\"}");
      return lityx_lai::inspect_model_json(a[0].to_str());
    });
    lai_mod->entries["ask"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) throw ThrowSig{"lai.ask(model_path, prompt) requires 2 arguments"};
      auto r = lityx_lai::ask_model(a[0].to_str(), a[1].to_str(), 0);
      return r.thinking_summary.empty()
          ? r.answer
          : ("[Thinking]\n" + r.thinking_summary + "\n\n[Response]\n" + r.answer);
    });
    lai_mod->entries["ask_deep"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 3) throw ThrowSig{"lai.ask_deep(model_path, prompt, steps) requires 3 arguments"};
      auto r = lityx_lai::ask_model(a[0].to_str(), a[1].to_str(), static_cast<int>(a[2].as_int()));
      return r.thinking_summary.empty()
          ? r.answer
          : ("[Thinking]\n" + r.thinking_summary + "\n\n[Response]\n" + r.answer);
    });
    lai_mod->entries["test_ui"] = fn_val([](const auto& a) -> Value {
      std::string mp = a.empty() ? "model.lai" : a[0].to_str();
      lityx_lai::run_test_server(mp, 18420, true);
      return Value();
    });
    lai_mod->entries["runai"] = fn_val([](const auto& a) -> Value {
      std::string mp = a.empty() ? "model.lai" : a[0].to_str();
      lityx_lai::run_interactive_chat(mp);
      return Value();
    });
    root->vars["lai"] = lai_mod;

    // Move stdlib modules into registry so explicit `import <module>;` is mandatory.
    static const char* kStdMods[] = {
        "math", "io", "gc", "str", "sys", "random", "time", "os", "json", "http",
        "ligame", "crypto", "path", "ffi", "tr", "vec", "color", "timer", "lai"
    };
    stdlib_registry.clear();
    for (const char* mname : kStdMods) {
      auto it = root->vars.find(mname);
      if (it != root->vars.end()) {
        stdlib_registry[mname] = it->second;
        root->vars.erase(it);
      }
    }
  }

  Program load_file(const std::string& fpath, const std::shared_ptr<Env>& root, std::string& out_src) {
    std::ifstream ifs(fpath, std::ios::binary);
    if (!ifs) {
      throw LxDiagnostic("FileNotFoundError", "cannot open file '" + fpath + "'", fpath, 1, 1, 1,
                         "Check that the file path is spelled correctly.");
    }
    std::ostringstream oss; oss << ifs.rdbuf();
    out_src = oss.str();
    current_file = fpath;
    auto tokens = tokenize(out_src, fpath);
    Program prog = Parser(tokens, fpath).parse_program();
    validate_package(prog, fpath);

    std::string bdir = parent_dir(fpath);
    for (const auto& imp : prog.imports) {
      std::string joined;
      for (size_t i = 0; i < imp.size(); ++i) { if (i) joined += "."; joined += imp[i]; }
      auto std_it = stdlib_registry.find(joined);
      if (std_it != stdlib_registry.end()) {
        root->vars[joined] = std_it->second;
        continue;
      }
      std::string rel;
      for (size_t i = 0; i < imp.size(); ++i) { if (i) rel += "/"; rel += imp[i]; }
      rel += ".lx";
      for (const std::string& cand : {bdir + "/" + rel, parent_dir(bdir) + "/" + rel, rel}) {
        std::ifstream test_if(cand);
        if (test_if.good()) {
          if (visited.insert(cand).second) {
            std::string sub_src;
            Program sub = load_file(cand, root, sub_src);
            exec_block(sub.top_stmts, root);
          }
          break;
        }
      }
    }

    for (const auto& e : prog.enums) {
      auto m = std::make_shared<LxMap>();
      for (size_t i = 0; i < e.variants.size(); ++i) m->entries[e.variants[i]] = static_cast<int64_t>(i);
      root->vars[e.name] = m;
    }
    for (const auto& c : prog.classes) classes[c.name] = c;
    for (const auto& f : prog.functions) functions[f.name] = f;
    return prog;
  }

  void exec_block(const std::vector<StmtPtr>& stmts, const std::shared_ptr<Env>& env) {
    for (const auto& s : stmts) exec_stmt(s, env);
  }

  void exec_stmt(const StmtPtr& s, const std::shared_ptr<Env>& env) {
    switch (s->kind) {
      case Stmt::VAR_DECL: {
        env->vars[s->name] = s->expr ? eval(s->expr, env) : Value();
        if (s->is_const) env->consts.insert(s->name);
        else env->consts.erase(s->name);
        break;
      }
      case Stmt::ASSIGN: {
        Value rhs = eval(s->expr2, env);
        auto apply = [&](const Value& cur) -> Value {
          if (s->op == Tok::K_ASSIGN) return rhs;
          if (s->op == Tok::K_PLUS_EQ) {
            if (cur.is_str() || rhs.is_str()) return Value(cur.to_str() + rhs.to_str());
            return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() + rhs.as_double()) : Value(cur.as_int() + rhs.as_int());
          }
          if (s->op == Tok::K_MINUS_EQ) return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() - rhs.as_double()) : Value(cur.as_int() - rhs.as_int());
          if (s->op == Tok::K_STAR_EQ) return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() * rhs.as_double()) : Value(cur.as_int() * rhs.as_int());
          if (s->op == Tok::K_SLASH_EQ) {
            if (rhs.as_double() == 0.0) throw ThrowSig{"Division by zero"};
            return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() / rhs.as_double()) : Value(cur.as_int() / rhs.as_int());
          }
          return Value(cur.as_int() % rhs.as_int());
        };
        if (s->expr->kind == Expr::IDENT) {
          auto owner = env->find(s->expr->sval);
          if (!owner) throw LxDiagnostic("NameError", "name '" + s->expr->sval + "' is not defined", current_file, s->line, s->col, static_cast<int>(s->expr->sval.size()));
          if (owner->consts.count(s->expr->sval))
            throw LxDiagnostic("ConstError", "cannot reassign constant '" + s->expr->sval + "'", current_file, s->line, s->col, static_cast<int>(s->expr->sval.size()));
          owner->vars[s->expr->sval] = apply(owner->vars[s->expr->sval]);
        } else if (s->expr->kind == Expr::MEMBER) {
          Value obj = eval(s->expr->a, env);
          if (std::holds_alternative<std::shared_ptr<LxInstance>>(obj.v)) {
            auto inst = std::get<std::shared_ptr<LxInstance>>(obj.v);
            inst->fields[s->expr->sval] = apply(inst->fields[s->expr->sval]);
          } else if (std::holds_alternative<std::shared_ptr<LxMap>>(obj.v)) {
            auto mp = std::get<std::shared_ptr<LxMap>>(obj.v);
            mp->entries[s->expr->sval] = apply(mp->entries[s->expr->sval]);
          }
        } else if (s->expr->kind == Expr::INDEX) {
          Value cont = eval(s->expr->a, env);
          Value idx = eval(s->expr->b, env);
          if (std::holds_alternative<std::shared_ptr<LxArray>>(cont.v)) {
            auto arr = std::get<std::shared_ptr<LxArray>>(cont.v);
            int64_t ii = idx.as_int();
            if (ii < 0 || ii >= static_cast<int64_t>(arr->items.size())) throw ThrowSig{"Array index out of bounds"};
            arr->items[ii] = apply(arr->items[ii]);
          } else if (std::holds_alternative<std::shared_ptr<LxMap>>(cont.v)) {
            auto mp = std::get<std::shared_ptr<LxMap>>(cont.v);
            std::string k = idx.to_str();
            mp->entries[k] = apply(mp->entries[k]);
          }
        }
        break;
      }
      case Stmt::RETURN: throw ReturnSig{s->expr ? eval(s->expr, env) : Value()};
      case Stmt::THROW: throw ThrowSig{eval(s->expr, env).to_str()};
      case Stmt::BREAK: throw BreakSig{};
      case Stmt::CONTINUE: throw ContinueSig{};
      case Stmt::TRY: {
        try {
          exec_block(s->body, std::make_shared<Env>(env));
        } catch (const ThrowSig& t) {
          auto cenv = std::make_shared<Env>(env);
          cenv->vars[s->name] = Value(t.msg);
          exec_block(s->else_body, cenv);
        }
        break;
      }
      case Stmt::IF: {
        if (eval(s->expr, env).truthy()) exec_block(s->body, std::make_shared<Env>(env));
        else if (!s->else_body.empty()) exec_block(s->else_body, std::make_shared<Env>(env));
        break;
      }
      case Stmt::MATCH: {
        Value subj = eval(s->expr, env);
        bool done = false;
        for (const auto& c : s->cases) {
          Value pat = eval(c.pat, env);
          if (subj.to_str() == pat.to_str() && subj.v.index() == pat.v.index()) {
            exec_block(c.body, std::make_shared<Env>(env));
            done = true;
            break;
          }
        }
        if (!done && !s->else_body.empty()) exec_block(s->else_body, std::make_shared<Env>(env));
        break;
      }
      case Stmt::WHILE: {
        while (eval(s->expr, env).truthy()) {
          try { exec_block(s->body, std::make_shared<Env>(env)); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { continue; }
        }
        break;
      }
      case Stmt::FOR: {
        auto lenv = std::make_shared<Env>(env);
        if (s->init_stmt) exec_stmt(s->init_stmt, lenv);
        while (!s->expr || eval(s->expr, lenv).truthy()) {
          try { exec_block(s->body, std::make_shared<Env>(lenv)); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { if (s->step_stmt) exec_stmt(s->step_stmt, lenv); continue; }
          if (s->step_stmt) exec_stmt(s->step_stmt, lenv);
        }
        break;
      }
      case Stmt::FOR_RANGE: {
        int64_t start = eval(s->expr, env).as_int();
        int64_t end = eval(s->expr2, env).as_int();
        for (int64_t v = start; v < end; ++v) {
          auto lenv = std::make_shared<Env>(env);
          lenv->vars[s->name] = v;
          try { exec_block(s->body, lenv); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { continue; }
        }
        break;
      }
      case Stmt::FOR_IN: {
        Value col = eval(s->expr, env);
        if (std::holds_alternative<std::shared_ptr<LxArray>>(col.v)) {
          for (const auto& item : std::get<std::shared_ptr<LxArray>>(col.v)->items) {
            auto lenv = std::make_shared<Env>(env);
            lenv->vars[s->name] = item;
            try { exec_block(s->body, lenv); }
            catch (const BreakSig&) { break; }
            catch (const ContinueSig&) { continue; }
          }
        } else if (std::holds_alternative<std::shared_ptr<LxMap>>(col.v)) {
          for (const auto& [k, _] : std::get<std::shared_ptr<LxMap>>(col.v)->entries) {
            auto lenv = std::make_shared<Env>(env);
            lenv->vars[s->name] = Value(k);
            try { exec_block(s->body, lenv); }
            catch (const BreakSig&) { break; }
            catch (const ContinueSig&) { continue; }
          }
        }
        break;
      }
      case Stmt::EXPR_STMT: eval(s->expr, env); break;
    }
  }

  Value call_fn(const FnDecl& fn, const std::vector<Value>& args, const std::shared_ptr<Env>& root_env,
                const std::shared_ptr<LxInstance>& self) {
    auto fenv = std::make_shared<Env>(root_env);
    if (self) fenv->vars["this"] = self;
    for (size_t i = 0; i < fn.params.size(); ++i) {
      fenv->vars[fn.params[i]] = (i < args.size()) ? args[i] : Value();
    }
    try { exec_block(fn.body, fenv); }
    catch (const ReturnSig& r) { return r.val; }
    return Value();
  }

  std::shared_ptr<Env> root_of(std::shared_ptr<Env> e) {
    while (e->parent) e = e->parent;
    return e;
  }

  Value eval(const ExprPtr& e, const std::shared_ptr<Env>& env) {
    switch (e->kind) {
      case Expr::LIT_INT: return e->ival;
      case Expr::LIT_FLOAT: return e->fval;
      case Expr::LIT_STR: return e->sval;
      case Expr::LIT_BOOL: return e->bval;
      case Expr::LIT_NULL: return Value();
      case Expr::THIS: {
        auto own = env->find("this");
        if (!own) throw LxDiagnostic("NameError", "'this' used outside of a class method", current_file, e->line, e->col, 4);
        return own->vars["this"];
      }
      case Expr::IDENT: {
        if (auto own = env->find(e->sval)) return own->vars[e->sval];
        if (functions.count(e->sval)) {
          auto r = root_of(env);
          FnDecl fn = functions[e->sval];
          return fn_val([this, fn, r](const std::vector<Value>& args) { return call_fn(fn, args, r, nullptr); });
        }
        if (stdlib_registry.count(e->sval)) {
          throw LxDiagnostic("ImportError",
                             "module '" + e->sval + "' is used without 'import " + e->sval + ";'",
                             current_file, e->line, e->col, static_cast<int>(e->sval.size()),
                             "Add 'import " + e->sval + ";' at the top of this file.");
        }
        std::string best;
        int best_d = 3;
        for (const auto& cand : env->all_names()) {
          int d = edit_distance(e->sval, cand);
          if (d < best_d) { best_d = d; best = cand; }
        }
        std::string hint = best.empty() ? "Declare the variable before using it." : "Did you mean '" + best + "'?";
        throw LxDiagnostic("NameError", "name '" + e->sval + "' is not defined", current_file, e->line, e->col, static_cast<int>(e->sval.size()), hint);
      }
      case Expr::ARRAY: {
        auto arr = std::make_shared<LxArray>();
        for (const auto& it : e->list) arr->items.push_back(eval(it, env));
        tracked_arrays.push_back(arr);
        return arr;
      }
      case Expr::MAP: {
        auto mp = std::make_shared<LxMap>();
        for (const auto& [k, v] : e->entries) mp->entries[eval(k, env).to_str()] = eval(v, env);
        tracked_maps.push_back(mp);
        return mp;
      }
      case Expr::INDEX: {
        Value c = eval(e->a, env);
        Value k = eval(e->b, env);
        if (std::holds_alternative<std::shared_ptr<LxArray>>(c.v)) {
          auto arr = std::get<std::shared_ptr<LxArray>>(c.v);
          int64_t idx = k.as_int();
          if (idx < 0 || idx >= static_cast<int64_t>(arr->items.size())) throw ThrowSig{"Array index out of bounds"};
          return arr->items[idx];
        }
        if (std::holds_alternative<std::shared_ptr<LxMap>>(c.v)) {
          auto mp = std::get<std::shared_ptr<LxMap>>(c.v);
          auto it = mp->entries.find(k.to_str());
          return it != mp->entries.end() ? it->second : Value();
        }
        if (c.is_str()) {
          const std::string& s = std::get<std::string>(c.v);
          return utf8::char_at_utf8(s, k.as_int());
        }
        throw LxDiagnostic("TypeError", "object is not indexable", current_file, e->line, e->col);
      }
      case Expr::MEMBER: {
        Value obj = eval(e->a, env);
        if (obj.is_str()) {
          std::string s = std::get<std::string>(obj.v);
          if (e->sval == "len") return fn_val([s](const auto&) -> Value { return utf8::char_count(s); });
          if (e->sval == "char_len") return fn_val([s](const auto&) -> Value { return utf8::char_count(s); });
          if (e->sval == "byte_len") return fn_val([s](const auto&) -> Value { return static_cast<int64_t>(s.size()); });
          if (e->sval == "is_empty") return fn_val([s](const auto&) -> Value { return s.empty(); });
          if (e->sval == "upper") return fn_val([s](const auto&) -> Value { return utf8::upper_tr(s); });
          if (e->sval == "lower") return fn_val([s](const auto&) -> Value { return utf8::lower_tr(s); });
          if (e->sval == "title") return fn_val([s](const auto&) -> Value { return utf8::title_tr(s); });
          if (e->sval == "capitalize") return fn_val([s](const auto&) -> Value { return utf8::capitalize_tr(s); });
          if (e->sval == "reverse") return fn_val([s](const auto&) -> Value { return utf8::reverse_utf8(s); });
          if (e->sval == "slugify") return fn_val([s](const auto&) -> Value { return utf8::slug_tr(s); });
          if (e->sval == "pad_left") return fn_val([s](const auto& args) -> Value {
            int64_t w = args.empty() ? 0 : args[0].as_int();
            std::string fill = args.size() > 1 ? args[1].to_str() : " ";
            return utf8::pad_left_utf8(s, w, fill);
          });
          if (e->sval == "pad_right") return fn_val([s](const auto& args) -> Value {
            int64_t w = args.empty() ? 0 : args[0].as_int();
            std::string fill = args.size() > 1 ? args[1].to_str() : " ";
            return utf8::pad_right_utf8(s, w, fill);
          });
          if (e->sval == "trim") return fn_val([s](const auto&) -> Value {
            size_t a = 0, b = s.size();
            while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) a++;
            while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
            return s.substr(a, b - a);
          });
          if (e->sval == "contains") return fn_val([s](const auto& args) -> Value { return s.find(args[0].to_str()) != std::string::npos; });
          if (e->sval == "starts_with") return fn_val([s](const auto& args) -> Value {
            std::string p = args[0].to_str(); return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
          });
          if (e->sval == "ends_with") return fn_val([s](const auto& args) -> Value {
            std::string p = args[0].to_str(); return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
          });
          if (e->sval == "replace") return fn_val([s](const auto& args) -> Value {
            std::string from = args[0].to_str(), to = args[1].to_str(), res = s;
            if (!from.empty()) {
              size_t p = 0;
              while ((p = res.find(from, p)) != std::string::npos) { res.replace(p, from.size(), to); p += to.size(); }
            }
            return res;
          });
          if (e->sval == "substr") return fn_val([s](const auto& args) -> Value {
            if (args.size() < 2) return std::string("");
            return utf8::substr_utf8(s, args[0].as_int(), args[1].as_int());
          });
          if (e->sval == "index_of") return fn_val([s](const auto& args) -> Value {
            size_t p = s.find(args.empty() ? "" : args[0].to_str());
            return p == std::string::npos ? int64_t(-1) : static_cast<int64_t>(p);
          });
          if (e->sval == "repeat") return fn_val([s](const auto& args) -> Value {
            int64_t n = args.empty() ? 0 : args[0].as_int();
            std::string r;
            for (int64_t i = 0; i < n; ++i) r += s;
            return r;
          });
          if (e->sval == "char_at") return fn_val([s](const auto& args) -> Value {
            return utf8::char_at_utf8(s, args.empty() ? 0 : args[0].as_int());
          });
          if (e->sval == "split") return fn_val([this, s](const auto& args) -> Value {
            std::string sep = args[0].to_str();
            auto arr = std::make_shared<LxArray>();
            if (sep.empty()) {
              size_t pos = 0;
              while (pos < s.size()) {
                size_t start = pos;
                utf8::decode_next(s.data(), s.size(), pos);
                arr->items.push_back(s.substr(start, pos - start));
              }
            } else {
              size_t start = 0, pos;
              while ((pos = s.find(sep, start)) != std::string::npos) {
                arr->items.push_back(s.substr(start, pos - start));
                start = pos + sep.size();
              }
              arr->items.push_back(s.substr(start));
            }
            tracked_arrays.push_back(arr);
            return arr;
          });
        }
        if (std::holds_alternative<std::shared_ptr<LxArray>>(obj.v)) {
          auto arr = std::get<std::shared_ptr<LxArray>>(obj.v);
          if (e->sval == "len") return fn_val([arr](const auto&) -> Value { return static_cast<int64_t>(arr->items.size()); });
          if (e->sval == "push") return fn_val([arr](const auto& args) -> Value { arr->items.push_back(args[0]); return Value(); });
          if (e->sval == "pop") return fn_val([arr](const auto&) -> Value {
            if (arr->items.empty()) return Value();
            Value back = arr->items.back(); arr->items.pop_back(); return back;
          });
          if (e->sval == "reverse") return fn_val([arr](const auto&) -> Value { std::reverse(arr->items.begin(), arr->items.end()); return Value(); });
          if (e->sval == "clear") return fn_val([arr](const auto&) -> Value { arr->items.clear(); return Value(); });
          if (e->sval == "index_of") return fn_val([arr](const auto& args) -> Value {
            std::string target = args.empty() ? "" : args[0].to_str();
            for (size_t i = 0; i < arr->items.size(); ++i) if (arr->items[i].to_str() == target) return static_cast<int64_t>(i);
            return int64_t(-1);
          });
          if (e->sval == "slice") return fn_val([this, arr](const auto& args) -> Value {
            int64_t sz = static_cast<int64_t>(arr->items.size());
            int64_t st = args.size() > 0 ? std::clamp<int64_t>(args[0].as_int(), 0, sz) : 0;
            int64_t en = args.size() > 1 ? std::clamp<int64_t>(args[1].as_int(), st, sz) : sz;
            auto out = std::make_shared<LxArray>();
            for (int64_t i = st; i < en; ++i) out->items.push_back(arr->items[static_cast<size_t>(i)]);
            tracked_arrays.push_back(out);
            return out;
          });
          if (e->sval == "contains") return fn_val([arr](const auto& args) -> Value {
            std::string target = args[0].to_str();
            for (const auto& x : arr->items) if (x.to_str() == target) return true;
            return false;
          });
          if (e->sval == "join") return fn_val([arr](const auto& args) -> Value {
            std::string sep = args.empty() ? "" : args[0].to_str();
            std::string out;
            for (size_t i = 0; i < arr->items.size(); ++i) { if (i) out += sep; out += arr->items[i].to_str(); }
            return out;
          });
        }
        if (std::holds_alternative<std::shared_ptr<LxMap>>(obj.v)) {
          auto mp = std::get<std::shared_ptr<LxMap>>(obj.v);
          if (!mp->is_module) {
            if (e->sval == "len") return fn_val([mp](const auto&) -> Value { return static_cast<int64_t>(mp->entries.size()); });
            if (e->sval == "has") return fn_val([mp](const auto& args) -> Value { return mp->entries.count(args[0].to_str()) > 0; });
            if (e->sval == "remove") return fn_val([mp](const auto& args) -> Value { mp->entries.erase(args[0].to_str()); return Value(); });
            if (e->sval == "clear") return fn_val([mp](const auto&) -> Value { mp->entries.clear(); return Value(); });
            if (e->sval == "get") return fn_val([mp](const auto& args) -> Value {
              if (args.empty()) return Value();
              auto it = mp->entries.find(args[0].to_str());
              if (it != mp->entries.end()) return it->second;
              return args.size() > 1 ? args[1] : Value();
            });
            if (e->sval == "keys") return fn_val([this, mp](const auto&) -> Value {
              auto arr = std::make_shared<LxArray>();
              for (const auto& [k, _] : mp->entries) arr->items.push_back(k);
              tracked_arrays.push_back(arr);
              return arr;
            });
            if (e->sval == "values") return fn_val([this, mp](const auto&) -> Value {
              auto arr = std::make_shared<LxArray>();
              for (const auto& [_, v] : mp->entries) arr->items.push_back(v);
              tracked_arrays.push_back(arr);
              return arr;
            });
          }
          auto it = mp->entries.find(e->sval);
          if (it != mp->entries.end()) return it->second;
          throw LxDiagnostic("AttributeError", "module/map has no member '" + e->sval + "'", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        }
        if (std::holds_alternative<std::shared_ptr<LxInstance>>(obj.v)) {
          auto inst = std::get<std::shared_ptr<LxInstance>>(obj.v);
          auto cit = classes.find(inst->cls_name);
          if (cit != classes.end()) {
            auto mit = cit->second.methods.find(e->sval);
            if (mit != cit->second.methods.end()) {
              FnDecl m = mit->second;
              auto r = root_of(env);
              return fn_val([this, m, r, inst](const std::vector<Value>& args) { return call_fn(m, args, r, inst); });
            }
          }
          if (inst->fields.count(e->sval)) return inst->fields[e->sval];
          throw LxDiagnostic("AttributeError", "'" + inst->cls_name + "' has no attribute '" + e->sval + "'", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        }
        throw LxDiagnostic("AttributeError", "cannot access member '" + e->sval + "'", current_file, e->line, e->col);
      }
      case Expr::NEW: {
        if (!classes.count(e->sval)) throw LxDiagnostic("NameError", "class '" + e->sval + "' is not defined", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        const auto& cls = classes[e->sval];
        auto inst = std::make_shared<LxInstance>();
        inst->cls_name = cls.name;
        for (const auto& f : cls.fields) inst->fields[f] = Value();
        tracked_insts.push_back(inst);
        std::vector<Value> args;
        for (const auto& a : e->list) args.push_back(eval(a, env));
        if (cls.methods.count("init")) call_fn(cls.methods.at("init"), args, root_of(env), inst);
        return inst;
      }
      case Expr::CALL: {
        std::vector<Value> args;
        for (const auto& a : e->list) args.push_back(eval(a, env));
        Value callee = eval(e->a, env);
        if (!std::holds_alternative<std::shared_ptr<LxCallable>>(callee.v)) {
          throw LxDiagnostic("TypeError", "'" + callee.to_str() + "' is not callable", current_file, e->line, e->col);
        }
        return std::get<std::shared_ptr<LxCallable>>(callee.v)->fn(args);
      }
      case Expr::UNARY: {
        Value v = eval(e->a, env);
        if (e->op == Tok::K_MINUS) return v.is_float() ? Value(-v.as_double()) : Value(-v.as_int());
        return Value(!v.truthy());
      }
      case Expr::TERNARY:
        return eval(e->a, env).truthy() ? eval(e->b, env) : eval(e->c, env);
      case Expr::BIN: {
        if (e->op == Tok::K_AND) return Value(eval(e->a, env).truthy() && eval(e->b, env).truthy());
        if (e->op == Tok::K_OR) return Value(eval(e->a, env).truthy() || eval(e->b, env).truthy());
        Value l = eval(e->a, env), r = eval(e->b, env);
        switch (e->op) {
          case Tok::K_PLUS:
            if (l.is_str() || r.is_str()) return Value(l.to_str() + r.to_str());
            return (l.is_float() || r.is_float()) ? Value(l.as_double() + r.as_double()) : Value(l.as_int() + r.as_int());
          case Tok::K_MINUS: return (l.is_float() || r.is_float()) ? Value(l.as_double() - r.as_double()) : Value(l.as_int() - r.as_int());
          case Tok::K_STAR: return (l.is_float() || r.is_float()) ? Value(l.as_double() * r.as_double()) : Value(l.as_int() * r.as_int());
          case Tok::K_SLASH:
            if (r.as_double() == 0.0) throw ThrowSig{"Division by zero"};
            return (l.is_float() || r.is_float()) ? Value(l.as_double() / r.as_double()) : Value(l.as_int() / r.as_int());
          case Tok::K_PERCENT: return Value(l.as_int() % r.as_int());
          case Tok::K_POW:
            return (l.is_float() || r.is_float()) ? Value(std::pow(l.as_double(), r.as_double())) : Value(static_cast<int64_t>(std::llround(std::pow(l.as_double(), r.as_double()))));
          case Tok::K_EQ: return Value(values_equal(l, r));
          case Tok::K_NEQ: return Value(!values_equal(l, r));
          case Tok::K_LT: return Value(l.as_double() < r.as_double());
          case Tok::K_LTE: return Value(l.as_double() <= r.as_double());
          case Tok::K_GT: return Value(l.as_double() > r.as_double());
          case Tok::K_GTE: return Value(l.as_double() >= r.as_double());
          default: return Value();
        }
      }
    }
    return Value();
  }

public:
  int run(const std::string& fpath) {
    std::string src;
    try {
      auto root = std::make_shared<Env>();
      install_stdlib(root);
      entry_file = fpath;
      visited.insert(fpath);
      Program prog = load_file(fpath, root, src);
      exec_block(prog.top_stmts, root);
      if (functions.count("main")) {
        call_fn(functions["main"], {}, root, nullptr);
      }
      return 0;
    } catch (const LxDiagnostic& err) {
      std::string err_src = src;
      if (err.file != fpath) {
        std::ifstream ifs(err.file, std::ios::binary);
        if (ifs) { std::ostringstream oss; oss << ifs.rdbuf(); err_src = oss.str(); }
      }
      print_diagnostic(err, err_src);
      return 1;
    } catch (const ThrowSig& t) {
      std::cerr << "  File \"" << current_file << "\"\nRuntimeError: " << t.msg << "\n";
      return 1;
    }
  }
};

} // namespace lx

static bool lxf_needs_opengl_native(const std::string& fpath) {
  std::ifstream ifs(fpath, std::ios::binary);
  if (!ifs) return false;
  std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (buf.find("ffi.load") != std::string::npos) return true;
  if (buf.find("ligame.") == std::string::npos) return false;
  static const char* kTriggers[] = {
      "ligame.begin_3d", "ligame.end_3d", "ligame.set_camera3d", "ligame.look_at3d",
      "ligame.cube3d", "ligame.box3d", "ligame.plane3d", "ligame.floor_checker3d",
      "ligame.sphere3d", "ligame.cylinder3d", "ligame.cone3d", "ligame.pyramid3d",
      "ligame.torus3d", "ligame.terrain3d", "ligame.grid3d", "ligame.mesh_new",
      "ligame.mesh_draw", "ligame.tex_procedural", "ligame.tex_load_bmp", "ligame.draw_sky"
  };
  for (const char* t : kTriggers) {
    if (buf.find(t) != std::string::npos) return true;
  }
  return false;
}

#ifdef _WIN32
static int lxf_try_handoff_native_win32(const char* self_exe, const std::string& fpath) {
  const char* force_vm = std::getenv("LITYX_FORCE_VM");
  if (force_vm && force_vm[0] == '1') return -1;

  std::vector<std::string> candidates;
  if (self_exe && self_exe[0]) {
    std::string dir(self_exe);
    size_t slash = dir.find_last_of("\\/");
    if (slash != std::string::npos) {
      candidates.push_back(dir.substr(0, slash + 1) + "lx-native.exe");
    }
  }
  if (const char* ext = std::getenv("LITYX_EXT_ROOT")) {
    candidates.push_back(std::string(ext) + "\\bin\\lx-native.exe");
  }
  if (const char* home = std::getenv("USERPROFILE")) {
    candidates.push_back(std::string(home) + "\\.lityx\\bin\\lx-native.exe");
  }

  std::string native_bin;
  for (const auto& c : candidates) {
    DWORD attr = GetFileAttributesA(c.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
      native_bin = c;
      break;
    }
  }
  if (native_bin.empty()) return -1;

  std::string cmdline = "\"" + native_bin + "\" run \"" + fpath + "\"";
  std::vector<char> mut_cmd(cmdline.begin(), cmdline.end());
  mut_cmd.push_back('\0');
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessA(native_bin.c_str(), mut_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
    return -1;
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
}
#endif

int main(int argc, char** argv) {
  lx::utf8::enable_utf8_console();
  if (argc < 2) {
    std::cerr << "Usage: lx-fast run <class.lx>\n";
    return 1;
  }
  std::string cmd = argv[1];
  if (cmd == "version" || cmd == "--version" || cmd == "-v") {
    std::cout << "lityx (lx-fast) 20.0.0\n";
    return 0;
  }
  if (cmd == "run" && argc >= 3 && std::string(argv[2]) == "test") {
    std::string model_path = (argc >= 4) ? argv[3] : "model.lai";
    return lityx_lai::run_test_server(model_path, 18420, true);
  }
  if (cmd == "runai" || cmd == "chat") {
    std::string model_path = "model.lai";
    std::string single_prompt;
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if ((arg == "--ask" || arg == "-p") && i + 1 < argc) {
        single_prompt = argv[++i];
      } else if (arg.rfind("--ask=", 0) == 0) {
        single_prompt = arg.substr(6);
      } else if (!arg.empty() && arg[0] != '-') {
        model_path = arg;
      }
    }
    return lityx_lai::run_interactive_chat(model_path, single_prompt);
  }
  if ((cmd == "run" || cmd == "check") && argc >= 3) {
    std::string fpath = argv[2];
    std::ifstream probe(fpath);
    if (!probe.good() && fpath.find('.') == std::string::npos) {
      std::string alt = fpath + ".lx";
      if (std::ifstream(alt).good()) fpath = alt;
    }
    if (cmd == "check") {
      std::ifstream ifs(fpath, std::ios::binary);
      if (!ifs) { std::cerr << "FileNotFoundError: cannot open '" << fpath << "'\n"; return 1; }
      std::ostringstream oss; oss << ifs.rdbuf();
      std::string src = oss.str();
      try {
        auto toks = lx::tokenize(src, fpath);
        auto prog = lx::Parser(toks, fpath).parse_program();
        std::string stem = lx::file_stem(fpath);
        if (prog.package_path.empty() || prog.package_path.back() != stem) {
          throw lx::LxDiagnostic("PackageError", "package name does not match file '" + stem + ".lx'", fpath, prog.pkg_line, prog.pkg_col, 1, "Add 'package " + stem + ";' at the top.");
        }
        std::cout << "OK: " << fpath << "\n";
        return 0;
      } catch (const lx::LxDiagnostic& err) {
        lx::print_diagnostic(err, src);
        return 1;
      }
    }
#ifdef _WIN32
    if (lxf_needs_opengl_native(fpath)) {
      int rc = lxf_try_handoff_native_win32(argv[0], fpath);
      if (rc >= 0) return rc;
    }
#else
    (void)lxf_needs_opengl_native;
#endif
    lx::VM vm;
    return vm.run(fpath);
  }
  std::cerr << "Unknown command: " << cmd << "\n";
  return 1;
}
