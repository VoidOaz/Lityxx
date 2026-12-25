#ifndef LITYX_UTF8_HPP
#define LITYX_UTF8_HPP

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace lx_utf8 {

inline void enable_utf8_console() {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  auto enable_vt = [](DWORD std_handle) {
    HANDLE h = GetStdHandle(std_handle);
    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
      DWORD mode = 0;
      if (GetConsoleMode(h, &mode)) {
        SetConsoleMode(h, mode | 0x0004 /* ENABLE_VIRTUAL_TERMINAL_PROCESSING */);
      }
    }
  };
  enable_vt(STD_OUTPUT_HANDLE);
  enable_vt(STD_ERROR_HANDLE);
#endif
}

#ifdef _WIN32
inline std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return std::wstring();
  int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (needed <= 0) return std::wstring();
  std::wstring out(static_cast<size_t>(needed), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
  return out;
}
#endif

// Decodes next UTF-8 codepoint starting at `pos` and advances `pos`.
inline uint32_t decode_next(const char* s, size_t len, size_t& pos) {
  if (!s || pos >= len) return 0;
  uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80) {
    pos += 1;
    return b0;
  }
  if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0) == 0x80) {
      pos += 2;
      return ((static_cast<uint32_t>(b0 & 0x1F) << 6) | (b1 & 0x3F));
    }
  }
  if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      pos += 3;
      return ((static_cast<uint32_t>(b0 & 0x0F) << 12) |
              (static_cast<uint32_t>(b1 & 0x3F) << 6) |
              (b2 & 0x3F));
    }
  }
  if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      pos += 4;
      return ((static_cast<uint32_t>(b0 & 0x07) << 18) |
              (static_cast<uint32_t>(b1 & 0x3F) << 12) |
              (static_cast<uint32_t>(b2 & 0x3F) << 6) |
              (b3 & 0x3F));
    }
  }
  pos += 1;
  return b0; // pass through raw byte on invalid sequence
}

inline void append_cp(std::string& out, uint32_t cp) {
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
  }
}

inline int64_t char_count(const char* s, size_t len) {
  if (!s || len == 0) return 0;
  int64_t count = 0;
  size_t pos = 0;
  while (pos < len) {
    decode_next(s, len, pos);
    count++;
  }
  return count;
}

inline int64_t char_count(const std::string& s) {
  return char_count(s.data(), s.size());
}

inline std::vector<uint32_t> to_cps(const std::string& s) {
  std::vector<uint32_t> cps;
  size_t pos = 0;
  while (pos < s.size()) cps.push_back(decode_next(s.data(), s.size(), pos));
  return cps;
}

// Turkish-aware Unicode case conversion (i <-> İ, ı <-> I, ç <-> Ç, ğ <-> Ğ, ö <-> Ö, ş <-> Ş, ü <-> Ü)
inline uint32_t cp_to_upper_tr(uint32_t cp) {
  if (cp == 'i') return 0x0130; // İ
  if (cp == 0x0131) return 'I'; // ı -> I
  if (cp == 0x00E7) return 0x00C7; // ç -> Ç
  if (cp == 0x011F) return 0x011E; // ğ -> Ğ
  if (cp == 0x00F6) return 0x00D6; // ö -> Ö
  if (cp == 0x015F) return 0x015E; // ş -> Ş
  if (cp == 0x00FC) return 0x00DC; // ü -> Ü
  if (cp == 0x00E2) return 0x00C2; // â -> Â
  if (cp == 0x00EE) return 0x00CE; // î -> Î
  if (cp == 0x00FB) return 0x00DB; // û -> Û
  if (cp >= 'a' && cp <= 'z') return cp - 32;
  if (cp >= 0x00E0 && cp <= 0x00FE && cp != 0x00F7) return cp - 32;
  return cp;
}

inline uint32_t cp_to_lower_tr(uint32_t cp) {
  if (cp == 'I') return 0x0131; // I -> ı
  if (cp == 0x0130) return 'i'; // İ -> i
  if (cp == 0x00C7) return 0x00E7; // Ç -> ç
  if (cp == 0x011E) return 0x011F; // Ğ -> ğ
  if (cp == 0x00D6) return 0x00F6; // Ö -> ö
  if (cp == 0x015E) return 0x015F; // Ş -> ş
  if (cp == 0x00DC) return 0x00FC; // Ü -> ü
  if (cp == 0x00C2) return 0x00E2; // Â -> â
  if (cp == 0x00CE) return 0x00EE; // Î -> î
  if (cp == 0x00DB) return 0x00FB; // Û -> û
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
    case 0x00DB: case 0x00FB:
      return true;
    default:
      return cp >= 0x00C0 && cp <= 0x024F;
  }
}

inline std::string upper_tr(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  size_t pos = 0;
  while (pos < s.size()) append_cp(out, cp_to_upper_tr(decode_next(s.data(), s.size(), pos)));
  return out;
}

inline std::string lower_tr(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  size_t pos = 0;
  while (pos < s.size()) append_cp(out, cp_to_lower_tr(decode_next(s.data(), s.size(), pos)));
  return out;
}

inline std::string title_tr(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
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
  std::string out;
  out.reserve(s.size() + 8);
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
  std::string out;
  out.reserve(s.size());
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
  std::string out;
  out.reserve(s.size());
  for (auto it = cps.rbegin(); it != cps.rend(); ++it) append_cp(out, *it);
  return out;
}

inline std::string char_at_utf8(const std::string& s, int64_t idx) {
  if (idx < 0) return "";
  size_t pos = 0;
  int64_t cur = 0;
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
  size_t pos = 0;
  int64_t cur = 0;
  size_t byte_start = s.size();
  size_t byte_end = s.size();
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

// Turkish alphabetical collation order: a b c ç d e f g ğ h ı i j k l m n o ö p r s ş t u ü v y z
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
    uint32_t ca = decode_next(a.data(), a.size(), pa);
    uint32_t cb = decode_next(b.data(), b.size(), pb);
    int ra = tr_collation_rank(ca);
    int rb = tr_collation_rank(cb);
    if (ra != rb) return ra < rb ? -1 : 1;
  }
  if (pa < a.size()) return 1;
  if (pb < b.size()) return -1;
  return 0;
}

inline bool tr_is_vowel_cp(uint32_t cp) {
  switch (cp_to_lower_tr(cp)) {
    case 'a': case 'e': case 0x0131: case 'i':
    case 'o': case 0x00F6: case 'u': case 0x00FC:
      return true;
    default:
      return false;
  }
}

inline int64_t tr_count_vowels(const std::string& s) {
  int64_t n = 0;
  size_t pos = 0;
  while (pos < s.size()) if (tr_is_vowel_cp(decode_next(s.data(), s.size(), pos))) n++;
  return n;
}

inline int64_t tr_word_count(const std::string& s) {
  int64_t n = 0;
  bool in_word = false;
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = decode_next(s.data(), s.size(), pos);
    if (!cp_is_space(cp)) {
      if (!in_word) { n++; in_word = true; }
    } else {
      in_word = false;
    }
  }
  return n;
}

// Original signature Turkish feature: spell any 64-bit integer in natural Turkish words
inline std::string tr_number_to_words(int64_t n) {
  if (n == 0) return "sıfır";
  static const char* ones[10] = {"", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"};
  static const char* tens[10] = {"", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"};
  static const char* scales[6] = {"", "bin", "milyon", "milyar", "trilyon", "katrilyon"};

  std::string sign;
  uint64_t val = 0;
  if (n < 0) {
    sign = "eksi ";
    val = static_cast<uint64_t>(-(n + 1)) + 1ULL;
  } else {
    val = static_cast<uint64_t>(n);
  }

  std::vector<std::string> parts;
  int scale_idx = 0;
  while (val > 0 && scale_idx < 6) {
    int group = static_cast<int>(val % 1000ULL);
    val /= 1000ULL;
    if (group > 0) {
      std::vector<std::string> gp;
      int h = group / 100;
      int t = (group / 10) % 10;
      int o = group % 10;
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

// Crisp 5x7 Unicode/Turkish bitmap glyph table for LiGame 2D/3D HUD rendering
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

  // Turkish uppercase & lowercase mapped cleanly onto crisp 5x7 glyphs
  switch (cp) {
    case 0x00C7: case 0x00E7: { // Ç ç
      static const uint8_t g[5] = {0x1C, 0x22, 0x62, 0x22, 0x14};
      return g;
    }
    case 0x011E: case 0x011F: { // Ğ ğ
      static const uint8_t g[5] = {0x38, 0x45, 0x56, 0x55, 0x78};
      return g;
    }
    case 0x0130: { // İ
      static const uint8_t g[5] = {0x00, 0x44, 0x7D, 0x44, 0x00};
      return g;
    }
    case 0x0131: { // ı (dotless i)
      static const uint8_t g[5] = {0x00, 0x44, 0x7C, 0x40, 0x00};
      return g;
    }
    case 0x00D6: case 0x00F6: { // Ö ö
      static const uint8_t g[5] = {0x38, 0x45, 0x44, 0x45, 0x38};
      return g;
    }
    case 0x015E: case 0x015F: { // Ş ş
      static const uint8_t g[5] = {0x24, 0x6A, 0x2A, 0x2A, 0x12};
      return g;
    }
    case 0x00DC: case 0x00FC: { // Ü ü
      static const uint8_t g[5] = {0x3C, 0x41, 0x40, 0x41, 0x3C};
      return g;
    }
    case 0x00B0: { static const uint8_t g[5] = {0x00, 0x06, 0x09, 0x06, 0x00}; return g; } // °
    case 0x2022: { static const uint8_t g[5] = {0x00, 0x1C, 0x1C, 0x1C, 0x00}; return g; } // •
    case 0x2192: { static const uint8_t g[5] = {0x08, 0x08, 0x2A, 0x1C, 0x08}; return g; } // →
    case 0x2190: { static const uint8_t g[5] = {0x08, 0x1C, 0x2A, 0x08, 0x08}; return g; } // ←
    case 0x2191: { static const uint8_t g[5] = {0x04, 0x02, 0x7F, 0x02, 0x04}; return g; } // ↑
    case 0x2193: { static const uint8_t g[5] = {0x10, 0x20, 0x7F, 0x20, 0x10}; return g; } // ↓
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

} // namespace lx_utf8

#include <cmath>
#include <cstdlib>
#include <sstream>
#include <locale>

namespace lx_locale {

// Locale-independent ASCII floating-point parser (immune to tr_TR.UTF-8 comma decimal separator).
inline double parse_double_c(const char* s, const char** end_out = nullptr) {
  if (!s) {
    if (end_out) *end_out = s;
    return 0.0;
  }
  const char* p = s;
  while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '\f' || *p == '\v') ++p;
  const char* start = p;
  bool neg = false;
  if (*p == '-') { neg = true; ++p; }
  else if (*p == '+') { ++p; }

  const char* digits_start = p;
  double int_part = 0.0;
  bool has_digit = false;
  while (*p >= '0' && *p <= '9') {
    has_digit = true;
    int_part = int_part * 10.0 + static_cast<double>(*p - '0');
    ++p;
  }
  double frac_part = 0.0;
  double frac_scale = 0.1;
  if (*p == '.') {
    ++p;
    while (*p >= '0' && *p <= '9') {
      has_digit = true;
      frac_part += static_cast<double>(*p - '0') * frac_scale;
      frac_scale *= 0.1;
      ++p;
    }
  }
  if (!has_digit) {
    if (end_out) *end_out = s;
    return 0.0;
  }
  double val = int_part + frac_part;
  const char* before_exp = p;
  if (*p == 'e' || *p == 'E') {
    ++p;
    bool eneg = false;
    if (*p == '-') { eneg = true; ++p; }
    else if (*p == '+') { ++p; }
    int exp_val = 0;
    bool has_exp = false;
    while (*p >= '0' && *p <= '9') {
      has_exp = true;
      if (exp_val < 1000) exp_val = exp_val * 10 + (*p - '0');
      ++p;
    }
    if (!has_exp) {
      p = before_exp;
    } else {
      // For extreme exponents or long mantissas, fall back to classic-C-locale stream parser for exact rounding
      if (exp_val > 300 || (before_exp - digits_start) > 15) {
        std::string tok(start, static_cast<size_t>(p - start));
        std::istringstream iss(tok);
        iss.imbue(std::locale::classic());
        double exact = 0.0;
        if (iss >> exact) {
          if (end_out) *end_out = p;
          return exact;
        }
      }
      val *= std::pow(10.0, eneg ? -exp_val : exp_val);
    }
  }
  if ((before_exp - digits_start) > 15 && std::isfinite(val)) {
    std::string tok(start, static_cast<size_t>(p - start));
    std::istringstream iss(tok);
    iss.imbue(std::locale::classic());
    double exact = 0.0;
    if (iss >> exact) {
      if (end_out) *end_out = p;
      return exact;
    }
  }
  if (end_out) *end_out = p;
  return neg ? -val : val;
}

inline double parse_double_c(const std::string& s, bool* ok_out = nullptr) {
  const char* endp = nullptr;
  double v = parse_double_c(s.c_str(), &endp);
  if (ok_out) *ok_out = (endp != s.c_str());
  return v;
}

inline float parse_float_c(const char* s, const char** end_out = nullptr) {
  return static_cast<float>(parse_double_c(s, end_out));
}

} // namespace lx_locale

#endif // LITYX_UTF8_HPP

