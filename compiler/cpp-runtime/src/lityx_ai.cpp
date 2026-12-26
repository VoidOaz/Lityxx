#ifndef LITYX_AI_CPP_INCLUDED
#define LITYX_AI_CPP_INCLUDED

#include "lityx_ai.hpp"
#include "lityx_knowledge_packs.hpp"
#include "lityx_utf8.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
#define NOMINMAX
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
#include <io.h>
#include <windows.h>
#include <winioctl.h>
#pragma comment(lib, "advapi32.lib")
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <mach/mach.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define LITYX_HAS_X86_TARGET_ATTR 1
#define LITYX_TARGET_AVX2 __attribute__((target("avx2")))
#define LITYX_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#else
#define LITYX_HAS_X86_TARGET_ATTR 0
#define LITYX_TARGET_AVX2
#define LITYX_TARGET_AVX2_FMA
#endif

namespace lityx::ai {

namespace {

// ============================================================================
// Runtime SIMD Capability Detection (x86_64 GCC / Clang / MSVC + ARM64)
// ============================================================================
struct RuntimeSimdCaps {
    bool avx2 = false;
    bool fma = false;
    bool neon = false;
};

RuntimeSimdCaps detect_runtime_simd() {
    RuntimeSimdCaps caps;
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    int max_leaf = info[0];
    if (max_leaf >= 1) {
        int l1[4] = {0, 0, 0, 0};
        __cpuid(l1, 1);
        const bool has_osxsave = (l1[2] & (1 << 27)) != 0;
        const bool has_avx = (l1[2] & (1 << 28)) != 0;
        const bool has_fma = (l1[2] & (1 << 12)) != 0;
        if (has_osxsave && has_avx) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6ULL) == 0x6ULL) {
                if (max_leaf >= 7) {
                    int l7[4] = {0, 0, 0, 0};
                    __cpuidex(l7, 7, 0);
                    caps.avx2 = (l7[1] & (1 << 5)) != 0;
                }
                caps.fma = caps.avx2 && has_fma;
            }
        }
    }
#elif defined(__GNUC__) || defined(__clang__)
    caps.avx2 = __builtin_cpu_supports("avx2") != 0;
    caps.fma = __builtin_cpu_supports("fma") != 0;
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    caps.neon = true;
#endif
    return caps;
}

const RuntimeSimdCaps& runtime_simd_caps() {
    static const RuntimeSimdCaps cached = detect_runtime_simd();
    return cached;
}

// ============================================================================
// Float16 IEEE-754 Conversion, Q8_0 Quantization, FNV-1a & CRC32 Checksums
// ============================================================================
uint16_t float_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    const uint32_t abs_x = x & 0x7FFFFFFFU;

    // Preserve NaN as quiet NaN (never convert NaN to Inf)
    if (abs_x > 0x7F800000U) {
        uint16_t payload = static_cast<uint16_t>((x >> 13) & 0x03FFU);
        if (payload == 0) payload = 1U;
        return static_cast<uint16_t>(sign | 0x7E00U | payload);
    }
    // Preserve true +/-Inf
    if (abs_x == 0x7F800000U) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    // Clamp finite out-of-range values to max finite IEEE float16 (+/- 65504.0f)
    if (value > 65504.0f) return 0x7BFFU;
    if (value < -65504.0f) return 0xFBFFU;

    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    uint32_t rounded = mant + 0x1000U;
    if (rounded & 0x800000U) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float f16_to_float(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFU;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

uint64_t fnv1a_update(uint64_t hash, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

const std::array<uint32_t, 256>& crc32_table() {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return tbl;
}

uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
    const auto& tbl = crc32_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

struct CoutStateGuard {
    explicit CoutStateGuard(std::ostream& os = std::cout)
        : flags_(os.flags()), prec_(os.precision()), fill_(os.fill()), os_(os) {}
    ~CoutStateGuard() {
        os_.flags(flags_);
        os_.precision(prec_);
        os_.fill(fill_);
    }
    CoutStateGuard(const CoutStateGuard&) = delete;
    CoutStateGuard& operator=(const CoutStateGuard&) = delete;

private:
    std::ios::fmtflags flags_;
    std::streamsize prec_;
    char fill_;
    std::ostream& os_;
};

std::string format_duration(double secs) {
    if (secs < 0.0) secs = 0.0;
    uint64_t total = static_cast<uint64_t>(std::llround(secs));
    uint64_t h = total / 3600;
    uint64_t m = (total % 3600) / 60;
    uint64_t s = total % 60;
    std::ostringstream oss;
    if (h > 0) oss << h << "h " << m << "m " << s << "s";
    else if (m > 0) oss << m << "m " << s << "s";
    else if (secs < 10.0) oss << std::fixed << std::setprecision(1) << secs << "s";
    else oss << s << "s";
    return oss.str();
}

std::string format_bytes(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= (1ULL << 30)) oss << (static_cast<double>(bytes) / (1ULL << 30)) << " GB";
    else if (bytes >= (1ULL << 20)) oss << (static_cast<double>(bytes) / (1ULL << 20)) << " MB";
    else if (bytes >= (1ULL << 10)) oss << (static_cast<double>(bytes) / (1ULL << 10)) << " KB";
    else oss << bytes << " B";
    return oss.str();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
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
                if (c < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string to_lower_utf8(const std::string& s) {
    bool is_turkish = false;
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b0 == 0xC4U && (b1 == 0xB0U || b1 == 0xB1U || b1 == 0x9EU || b1 == 0x9FU)) ||
            (b0 == 0xC5U && (b1 == 0x9EU || b1 == 0x9FU)) ||
            (b0 == 0xC3U && (b1 == 0x9CU || b1 == 0xBCU || b1 == 0x96U || b1 == 0xB6U || b1 == 0x87U || b1 == 0xA7U))) {
            is_turkish = true;
            break;
        }
    }
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (c0 < 0x80U) {
            if (c0 == 'I' && is_turkish) {
                // Turkish dotless lowercase I -> ı (UTF-8 0xC4 0xB1)
                out.push_back(static_cast<char>(0xC4U));
                out.push_back(static_cast<char>(0xB1U));
            } else {
                out.push_back(static_cast<char>(std::tolower(c0)));
            }
            ++i;
            continue;
        }
        if (i + 1 < s.size()) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if (c0 == 0xC4U && c1 == 0xB0U) { out.push_back('i'); i += 2; continue; } // İ -> i
            if (c0 == 0xC5U && c1 == 0x9EU) { out.push_back(static_cast<char>(0xC5U)); out.push_back(static_cast<char>(0x9FU)); i += 2; continue; } // Ş -> ş
            if (c0 == 0xC4U && c1 == 0x9EU) { out.push_back(static_cast<char>(0xC4U)); out.push_back(static_cast<char>(0x9FU)); i += 2; continue; } // Ğ -> ğ
            if (c0 == 0xC3U && c1 == 0x9CU) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xBCU)); i += 2; continue; } // Ü -> ü
            if (c0 == 0xC3U && c1 == 0x96U) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xB6U)); i += 2; continue; } // Ö -> ö
            if (c0 == 0xC3U && c1 == 0x87U) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xA7U)); i += 2; continue; } // Ç -> ç
            if (c0 == 0xC3U && c1 == 0x82U) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xA2U)); i += 2; continue; } // Â -> â
            if (c0 == 0xC3U && c1 == 0x8EU) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xAEU)); i += 2; continue; } // Î -> î
            if (c0 == 0xC3U && c1 == 0x9BU) { out.push_back(static_cast<char>(0xC3U)); out.push_back(static_cast<char>(0xBBU)); i += 2; continue; } // Û -> û
        }
        out.push_back(s[i++]);
    }
    return out;
}

static std::string truncate_utf8(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0U) == 0x80U) --n;
    return s.substr(0, n) + "...";
}

std::string fold_turkish_ascii(const std::string& s) {
    std::string low = to_lower_utf8(s);
    std::string out;
    out.reserve(low.size());
    for (size_t i = 0; i < low.size();) {
        unsigned char c0 = static_cast<unsigned char>(low[i]);
        if (c0 < 0x80U) {
            out.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        if (i + 1 < low.size()) {
            unsigned char c1 = static_cast<unsigned char>(low[i + 1]);
            if (c0 == 0xC4U && c1 == 0xB1U) { out.push_back('i'); i += 2; continue; } // ı -> i
            if (c0 == 0xC5U && c1 == 0x9FU) { out.push_back('s'); i += 2; continue; } // ş -> s
            if (c0 == 0xC4U && c1 == 0x9FU) { out.push_back('g'); i += 2; continue; } // ğ -> g
            if (c0 == 0xC3U && c1 == 0xBCU) { out.push_back('u'); i += 2; continue; } // ü -> u
            if (c0 == 0xC3U && c1 == 0xB6U) { out.push_back('o'); i += 2; continue; } // ö -> o
            if (c0 == 0xC3U && c1 == 0xA7U) { out.push_back('c'); i += 2; continue; } // ç -> c
            if (c0 == 0xC3U && c1 == 0xA2U) { out.push_back('a'); i += 2; continue; } // â -> a
            if (c0 == 0xC3U && c1 == 0xAEU) { out.push_back('i'); i += 2; continue; } // î -> i
            if (c0 == 0xC3U && c1 == 0xBBU) { out.push_back('u'); i += 2; continue; } // û -> u
        }
        out.push_back(low[i++]);
    }
    return out;
}

// Strict RFC 3629 UTF-8 8-state DFA:
//  0 = ground (codepoint boundary)
//  1 = expect 1 cont byte (0x80..0xBF)
//  2 = expect 2 cont bytes, next in 0x80..0xBF
//  3 = expect 2 cont bytes, next in 0xA0..0xBF (from lead 0xE0)
//  4 = expect 2 cont bytes, next in 0x80..0x9F (from lead 0xED)
//  5 = expect 3 cont bytes, next in 0x80..0xBF (from lead 0xF1..0xF3)
//  6 = expect 3 cont bytes, next in 0x90..0xBF (from lead 0xF0)
//  7 = expect 3 cont bytes, next in 0x80..0x8F (from lead 0xF4)
// -1 = invalid byte sequence
int utf8_dfa_step(int state, uint8_t b) {
    switch (state) {
        case 0:
            if (b < 0x80U) return 0;
            if (b >= 0xC2U && b <= 0xDFU) return 1;
            if (b == 0xE0U) return 3;
            if ((b >= 0xE1U && b <= 0xECU) || (b >= 0xEEU && b <= 0xEFU)) return 2;
            if (b == 0xEDU) return 4;
            if (b == 0xF0U) return 6;
            if (b >= 0xF1U && b <= 0xF3U) return 5;
            if (b == 0xF4U) return 7;
            return -1;
        case 1:
            return (b >= 0x80U && b <= 0xBFU) ? 0 : -1;
        case 2:
            return (b >= 0x80U && b <= 0xBFU) ? 1 : -1;
        case 3:
            return (b >= 0xA0U && b <= 0xBFU) ? 1 : -1;
        case 4:
            return (b >= 0x80U && b <= 0x9FU) ? 1 : -1;
        case 5:
            return (b >= 0x80U && b <= 0xBFU) ? 2 : -1;
        case 6:
            return (b >= 0x90U && b <= 0xBFU) ? 2 : -1;
        case 7:
            return (b >= 0x80U && b <= 0x8FU) ? 2 : -1;
        default:
            return -1;
    }
}

size_t utf8_cp_len_at(const std::string& s, size_t pos) {
    if (pos >= s.size()) return 0;
    int st = utf8_dfa_step(0, static_cast<uint8_t>(s[pos]));
    if (st < 0) return 0;
    if (st == 0) return 1;
    size_t len = 1;
    while (st > 0) {
        if (pos + len >= s.size()) return 0;
        st = utf8_dfa_step(st, static_cast<uint8_t>(s[pos + len]));
        if (st < 0) return 0;
        ++len;
    }
    return len;
}

bool is_valid_utf8_bytes(const std::string& s) {
    int st = 0;
    for (unsigned char b : s) {
        st = utf8_dfa_step(st, b);
        if (st < 0) return false;
    }
    return st == 0;
}

std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t len = utf8_cp_len_at(s, i);
        if (len > 0) {
            out.append(s, i, len);
            i += len;
        } else {
            ++i;
        }
    }
    return out;
}

bool read_utf8_console_line(std::string& out) {
#if defined(_WIN32)
    if (_isatty(_fileno(stdin))) {
        HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
        if (hIn != INVALID_HANDLE_VALUE && hIn != nullptr) {
            std::wstring wbuf(4096, L'\0');
            DWORD nread = 0;
            if (ReadConsoleW(hIn, wbuf.data(), static_cast<DWORD>(wbuf.size()), &nread, nullptr)) {
                if (nread == 0) return false;
                while (nread > 0 && (wbuf[nread - 1] == L'\n' || wbuf[nread - 1] == L'\r')) {
                    --nread;
                }
                if (nread == 0) {
                    out.clear();
                    return true;
                }
                int need = WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(nread), nullptr, 0, nullptr, nullptr);
                if (need > 0) {
                    out.resize(static_cast<size_t>(need));
                    WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(nread), out.data(), need, nullptr, nullptr);
                    return true;
                }
            }
        }
    }
#endif
    if (!std::getline(std::cin, out)) return false;
    if (!out.empty() && out.back() == '\r') out.pop_back();
    return true;
}

std::string trim_str(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string base64_encode(const std::string& input) {
    static constexpr char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((input.size() + 2) / 3) * 4);
    for (size_t j = 0; j < input.size(); j += 3) {
        uint32_t b0 = static_cast<unsigned char>(input[j]);
        uint32_t b1 = (j + 1 < input.size()) ? static_cast<unsigned char>(input[j + 1]) : 0U;
        uint32_t b2 = (j + 2 < input.size()) ? static_cast<unsigned char>(input[j + 2]) : 0U;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(tbl[(triple >> 18) & 0x3FU]);
        out.push_back(tbl[(triple >> 12) & 0x3FU]);
        out.push_back((j + 1 < input.size()) ? tbl[(triple >> 6) & 0x3FU] : '=');
        out.push_back((j + 2 < input.size()) ? tbl[triple & 0x3FU] : '=');
    }
    return out;
}

std::string base64_decode(const std::string& in) {
    static const std::array<int, 256> T = []() {
        std::array<int, 256> tbl{};
        tbl.fill(-1);
        const char* chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) tbl[static_cast<unsigned char>(chars[i])] = i;
        return tbl;
    }();
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// ============================================================================
// Private Per-User Cache Directory & Hygiene
// ============================================================================
std::filesystem::path get_private_cache_dir() {
    std::error_code ec;
#if defined(_WIN32)
    std::filesystem::path base;
    if (const char* local_app = std::getenv("LOCALAPPDATA")) {
        if (*local_app) base = std::filesystem::path(local_app) / "Lityx" / "cache";
    }
    if (base.empty()) {
        if (const char* up = std::getenv("USERPROFILE")) {
            if (*up) base = std::filesystem::path(up) / ".cache" / "lityx";
        }
    }
    if (base.empty()) {
        base = std::filesystem::temp_directory_path(ec) / "lityx_private_cache";
    }
    std::filesystem::create_directories(base, ec);
    return base;
#else
    std::filesystem::path base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
        std::filesystem::path xp(xdg);
        if (!xp.empty() && xp.is_absolute()) {
            base = xp / "lityx";
        }
    }
    if (base.empty()) {
        if (const char* home = std::getenv("HOME")) {
            if (*home) base = std::filesystem::path(home) / ".cache" / "lityx";
        }
    }
    if (base.empty()) {
        base = std::filesystem::temp_directory_path(ec) / ("lityx_cache_" + std::to_string(static_cast<unsigned long>(::geteuid())));
    }

    auto st_sym = std::filesystem::symlink_status(base, ec);
    if (!ec && std::filesystem::is_symlink(st_sym)) {
        // Refuse to follow symlinked cache directory
        return {};
    }
    std::filesystem::create_directories(base, ec);
    struct stat st{};
    if (::lstat(base.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
        return {};
    }
    if (st.st_uid != ::geteuid()) {
        return {};
    }
    ::chmod(base.c_str(), 0700);
    if (::lstat(base.c_str(), &st) != 0 || (st.st_mode & 0077) != 0) {
        return {};
    }
    return base;
#endif
}

void prune_old_bpe_caches(const std::filesystem::path& cache_dir) {
    if (cache_dir.empty()) return;
    std::error_code ec;
    struct CacheFile {
        std::filesystem::path p;
        std::filesystem::file_time_type mtime;
    };
    std::vector<CacheFile> files;
    auto now_ft = std::filesystem::file_time_type::clock::now();
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (fname.rfind("bpe_", 0) != 0 || fname.rfind(".bin") != fname.size() - 4) continue;
        auto mt = entry.last_write_time(ec);
        if (ec) continue;
        auto age = now_ft - mt;
        if (age > std::chrono::hours(24 * 14)) {
            std::filesystem::remove(entry.path(), ec);
        } else {
            files.push_back({entry.path(), mt});
        }
    }
    if (files.size() > 24) {
        std::sort(files.begin(), files.end(), [](const CacheFile& a, const CacheFile& b) {
            return a.mtime > b.mtime;
        });
        for (size_t i = 24; i < files.size(); ++i) {
            std::filesystem::remove(files[i].p, ec);
        }
    }
}

// ============================================================================
// Minimal Spec-Compliant JSON Value Parser (Depth-Guarded)
// ============================================================================
struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonVal> arr_val;
    std::vector<std::pair<std::string, JsonVal>> obj_val;

    const JsonVal* get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string get_str(const std::string& key) const {
        const JsonVal* v = get(key);
        if (!v) return {};
        if (v->kind == Kind::String) return v->str_val;
        return {};
    }
};

class JsonParser {
public:
    static constexpr size_t MAX_JSON_DEPTH = 256;
    explicit JsonParser(const std::string& src) : src_(src) {}

    bool parse(JsonVal& out, std::string& err) {
        depth_ = 0;
        if (src_.size() >= 3 &&
            static_cast<unsigned char>(src_[0]) == 0xEF &&
            static_cast<unsigned char>(src_[1]) == 0xBB &&
            static_cast<unsigned char>(src_[2]) == 0xBF) {
            pos_ = 3;
        }
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (pos_ != src_.size()) {
            err = "Unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& src_;
    size_t pos_ = 0;
    size_t depth_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& val) {
        if (pos_ + 4 > src_.size()) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "Expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    err = "Unterminated escape in JSON string";
                    return false;
                }
                char esc = src_[pos_++];
                switch (esc) {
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
                        if (!parse_hex4(cp)) {
                            err = "Invalid \\uXXXX escape in JSON string";
                            return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            size_t save = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                pos_ = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    struct DepthGuard {
        size_t& d;
        bool overflow = false;
        explicit DepthGuard(size_t& depth_ref) : d(depth_ref) {
            ++d;
            overflow = (d > MAX_JSON_DEPTH);
        }
        ~DepthGuard() { --d; }
    };

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "Unexpected end of JSON";
            return false;
        }
        char c = src_[pos_];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.str_val, err);
        }
        if (c == '{') {
            DepthGuard dg(depth_);
            if (dg.overflow) {
                err = "JSON maximum nesting depth exceeded (limit 256)";
                return false;
            }
            out.kind = JsonVal::Kind::Object;
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') {
                    err = "Expected ':' in JSON object";
                    return false;
                }
                ++pos_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj_val.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                err = "Expected ',' or '}' in JSON object";
                return false;
            }
            err = "Unterminated JSON object";
            return false;
        }
        if (c == '[') {
            DepthGuard dg(depth_);
            if (dg.overflow) {
                err = "JSON maximum nesting depth exceeded (limit 256)";
                return false;
            }
            out.kind = JsonVal::Kind::Array;
            ++pos_;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr_val.push_back(std::move(v));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                err = "Expected ',' or ']' in JSON array";
                return false;
            }
            err = "Unterminated JSON array";
            return false;
        }
        if (src_.compare(pos_, 4, "true") == 0) {
            out.kind = JsonVal::Kind::Bool;
            out.bool_val = true;
            pos_ += 4;
            return true;
        }
        if (src_.compare(pos_, 5, "false") == 0) {
            out.kind = JsonVal::Kind::Bool;
            out.bool_val = false;
            pos_ += 5;
            return true;
        }
        if (src_.compare(pos_, 4, "null") == 0) {
            out.kind = JsonVal::Kind::Null;
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src_.c_str() + pos_;
            const char* end = nullptr;
            double num = lx_locale::parse_double_c(start, &end);
            if (!end || end == start) {
                err = "Invalid number in JSON";
                return false;
            }
            pos_ = static_cast<size_t>(end - src_.c_str());
            out.kind = JsonVal::Kind::Number;
            out.num_val = num;
            return true;
        }
        err = std::string("Unexpected character '") + c + "' in JSON";
        return false;
    }
};

void extract_examples_from_json(const JsonVal& v, std::vector<TrainingExample>& out, size_t depth = 0) {
    if (depth > 32) return;
    if (v.kind == JsonVal::Kind::Array) {
        for (const auto& item : v.arr_val) {
            extract_examples_from_json(item, out, depth + 1);
        }
        return;
    }
    if (v.kind != JsonVal::Kind::Object) return;

    // Nested wrappers like {"data": [...]} or {"examples": [...]} or {"items": [...]}
    for (const char* wrap_key : {"data", "examples", "items", "dataset", "records"}) {
        if (const JsonVal* sub = v.get(wrap_key)) {
            if (sub->kind == JsonVal::Kind::Array) {
                extract_examples_from_json(*sub, out, depth + 1);
                return;
            }
        }
    }

    std::string doc_sys = trim_str(v.get_str("system"));
    if (doc_sys.empty()) doc_sys = trim_str(v.get_str("system_prompt"));

    // Multi-turn & single-turn chat formats: {"messages": [...]} or {"conversations": [...]}
    for (const char* chat_key : {"messages", "conversations"}) {
        if (const JsonVal* arr = v.get(chat_key)) {
            if (arr->kind == JsonVal::Kind::Array) {
                std::vector<ChatTurn> turns;
                turns.reserve(arr->arr_val.size() + 1);
                bool has_explicit_sys = false;
                bool has_assistant = false;
                std::string first_user;
                std::string last_assistant;

                for (const auto& msg : arr->arr_val) {
                    if (msg.kind != JsonVal::Kind::Object) continue;
                    std::string role = to_lower_ascii(trim_str(msg.get_str("role")));
                    if (role.empty()) role = to_lower_ascii(trim_str(msg.get_str("from")));
                    std::string content = msg.get_str("content");
                    if (content.empty()) content = msg.get_str("value");
                    if (content.empty()) content = msg.get_str("text");
                    content = trim_str(content);
                    if (content.empty()) continue;

                    if (role == "system" || role == "sistem") {
                        has_explicit_sys = true;
                        turns.push_back({"system", content});
                    } else if (role == "assistant" || role == "gpt" || role == "bot" || role == "model" || role == "asistan") {
                        has_assistant = true;
                        last_assistant = content;
                        turns.push_back({"assistant", content});
                    } else {
                        if (first_user.empty()) first_user = content;
                        turns.push_back({"user", content});
                    }
                }

                if (has_assistant && !last_assistant.empty()) {
                    // Pair ex.prompt with the user turn immediately preceding the last assistant turn
                    std::string paired_user = first_user;
                    bool saw_last_asst = false;
                    for (size_t ti = turns.size(); ti-- > 0;) {
                        if (!saw_last_asst && turns[ti].role == "assistant") {
                            saw_last_asst = true;
                        } else if (saw_last_asst && turns[ti].role == "user") {
                            paired_user = turns[ti].content;
                            break;
                        }
                    }
                    TrainingExample ex;
                    ex.prompt = std::move(paired_user);
                    ex.response = last_assistant;
                    ex.system_prompt = has_explicit_sys ? "" : doc_sys;
                    ex.turns = std::move(turns);
                    out.push_back(std::move(ex));
                }
                return;
            }
        }
    }

    // Alpaca schema priority: merge "instruction" + optional "input" FIRST
    std::string inst = trim_str(v.get_str("instruction"));
    std::string inp = trim_str(v.get_str("input"));
    std::string prompt;
    if (!inst.empty()) {
        prompt = inp.empty() ? inst : (inst + "\n" + inp);
    } else {
        for (const char* pk : {"prompt", "question", "input", "soru", "user", "q", "query"}) {
            std::string s = v.get_str(pk);
            if (!s.empty()) {
                prompt = trim_str(s);
                break;
            }
        }
    }

    std::string response;
    for (const char* rk : {"response", "completion", "answer", "output", "cevap", "assistant", "a", "reply", "target"}) {
        std::string s = v.get_str(rk);
        if (!s.empty()) {
            response = trim_str(s);
            break;
        }
    }

    if (!prompt.empty() && !response.empty()) {
        TrainingExample ex;
        ex.prompt = std::move(prompt);
        ex.response = std::move(response);
        ex.system_prompt = std::move(doc_sys);
        out.push_back(std::move(ex));
        return;
    }

    // Single {"text": "..."} fallback: ONLY split on newline; skip non-splittable examples (never echo text->text)
    std::string txt = trim_str(v.get_str("text"));
    if (!txt.empty()) {
        auto nl = txt.find('\n');
        if (nl != std::string::npos) {
            std::string p = trim_str(txt.substr(0, nl));
            std::string r = trim_str(txt.substr(nl + 1));
            if (!p.empty() && !r.empty()) {
                TrainingExample ex;
                ex.prompt = std::move(p);
                ex.response = std::move(r);
                ex.system_prompt = std::move(doc_sys);
                out.push_back(std::move(ex));
            }
        }
    }
}

// ============================================================================
// Binary .lai v1 Container Layout + Backward Compatible v1/v2 Stream Helpers
// ============================================================================
constexpr uint32_t LAI1_ENDIAN_MAGIC = 0x01020304U;
constexpr uint32_t LAI1_ALIGNMENT = 64U;
constexpr uint32_t LAI1_FLAG_HAS_HELDOUT = 1U << 2;
constexpr uint32_t LAI1_FLAG_EARLY_STOPPED = 1U << 3;
constexpr uint32_t LAI1_FLAG_HAS_SYSTEM = 1U << 4;
constexpr uint32_t LAI1_FLAG_ALIGNED_64 = 1U << 5;
constexpr size_t Q8_0_BLOCK_SIZE = 32;
constexpr size_t Q8_0_BLOCK_BYTES = 2 + 32; // uint16_t f16_scale + 32 x int8_t

struct Lai1FileHeader {
    char magic[4] = {'L', 'A', 'I', '1'};
    uint32_t version = 1;
    uint32_t header_size = 64;
    uint32_t endian_magic = LAI1_ENDIAN_MAGIC;
    uint32_t flags = 0;
    uint32_t tensor_count = 0;
    uint32_t alignment = LAI1_ALIGNMENT;
    uint32_t reserved0 = 0;
    uint64_t meta_json_len = 0;
    uint64_t toc_count = 0;
    uint64_t feature_bits = 1; // bit 0: pre-checksum + per-tensor TOC + CRC32 footer
    uint64_t reserved1 = 0;
};
static_assert(sizeof(Lai1FileHeader) == 64, "Lai1FileHeader must be exactly 64 bytes");

struct Lai1TocRecord {
    std::string name;
    uint8_t ndim = 1;
    uint8_t dtype = 0; // 0=F32, 1=F16, 2=Q8_0
    uint64_t shape0 = 0;
    uint64_t shape1 = 0;
    uint64_t elem_count = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
    uint64_t tensor_fnv1a64 = 0;
};

class BinWriter {
public:
    explicit BinWriter(const std::string& path) : ofs_(path, std::ios::binary) {}
    bool ok() const { return ofs_.is_open() && ofs_.good(); }
    uint64_t bytes_written() const { return bytes_written_; }
    uint64_t current_hash() const { return hash_; }
    uint32_t current_crc32() const { return crc32_; }

    void write_raw(const void* data, size_t len) {
        if (!len) return;
        ofs_.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
        hash_ = fnv1a_update(hash_, data, len);
        crc32_ = crc32_update(crc32_, data, len);
        bytes_written_ += len;
    }

    template <typename T>
    void write_pod(const T& val) {
        write_raw(&val, sizeof(T));
    }

    void write_str(const std::string& s) {
        uint32_t len = static_cast<uint32_t>(s.size());
        write_pod(len);
        write_raw(s.data(), len);
    }

    void write_align_pad(size_t alignment) {
        if (alignment <= 1) return;
        size_t rem = static_cast<size_t>(bytes_written_ % alignment);
        if (rem == 0) return;
        size_t pad = alignment - rem;
        uint8_t zeros[64] = {};
        while (pad > 0) {
            size_t chunk = std::min(pad, sizeof(zeros));
            write_raw(zeros, chunk);
            pad -= chunk;
        }
    }

    uint64_t write_tensor_aligned(const std::vector<float>& t, ModelPrecision prec, uint64_t& out_byte_size) {
        write_align_pad(LAI1_ALIGNMENT);
        uint64_t thash = 14695981039346656037ULL;
        const size_t n = t.size();

        if (prec == ModelPrecision::F32) {
            out_byte_size = static_cast<uint64_t>(n) * sizeof(float);
            constexpr size_t CHUNK = 65536;
            for (size_t i = 0; i < n; i += CHUNK) {
                size_t cnt = std::min(CHUNK, n - i);
                thash = fnv1a_update(thash, t.data() + i, cnt * sizeof(float));
                write_raw(t.data() + i, cnt * sizeof(float));
            }
        } else if (prec == ModelPrecision::F16) {
            out_byte_size = static_cast<uint64_t>(n) * sizeof(uint16_t);
            std::vector<uint16_t> buf(std::min<size_t>(65536, std::max<size_t>(1, n)));
            for (size_t i = 0; i < n; i += buf.size()) {
                size_t cnt = std::min(buf.size(), n - i);
                for (size_t j = 0; j < cnt; ++j) {
                    buf[j] = float_to_f16(t[i + j]);
                }
                thash = fnv1a_update(thash, buf.data(), cnt * sizeof(uint16_t));
                write_raw(buf.data(), cnt * sizeof(uint16_t));
            }
        } else {
            // Q8_0 symmetric block quantization (32 floats per block: f16 scale + 32 int8)
            const size_t nblocks = (n + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
            out_byte_size = static_cast<uint64_t>(nblocks) * Q8_0_BLOCK_BYTES;
            constexpr size_t BLOCK_CHUNK = 4096;
            std::vector<uint8_t> buf(std::min(BLOCK_CHUNK, std::max<size_t>(1, nblocks)) * Q8_0_BLOCK_BYTES);
            for (size_t b0 = 0; b0 < nblocks; b0 += BLOCK_CHUNK) {
                size_t bcnt = std::min(BLOCK_CHUNK, nblocks - b0);
                for (size_t bi = 0; bi < bcnt; ++bi) {
                    const size_t base = (b0 + bi) * Q8_0_BLOCK_SIZE;
                    const size_t rem = std::min(Q8_0_BLOCK_SIZE, n - base);
                    float amax = 0.0f;
                    for (size_t k = 0; k < rem; ++k) {
                        float av = std::fabs(t[base + k]);
                        if (av > amax) amax = av;
                    }
                    float scale = amax / 127.0f;
                    uint16_t sc16 = (scale > 0.0f) ? float_to_f16(scale) : 0U;
                    float eff_scale = f16_to_float(sc16);
                    float inv_scale = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;
                    uint8_t* dst = buf.data() + bi * Q8_0_BLOCK_BYTES;
                    std::memcpy(dst, &sc16, sizeof(sc16));
                    for (size_t k = 0; k < rem; ++k) {
                        long q = std::lround(t[base + k] * inv_scale);
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                        dst[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                    for (size_t k = rem; k < Q8_0_BLOCK_SIZE; ++k) {
                        dst[2 + k] = 0U;
                    }
                }
                const size_t chunk_bytes = bcnt * Q8_0_BLOCK_BYTES;
                thash = fnv1a_update(thash, buf.data(), chunk_bytes);
                write_raw(buf.data(), chunk_bytes);
            }
        }
        return thash;
    }

    void write_lai1_footer(uint64_t toc_offset) {
        write_pod(toc_offset);
        uint64_t final_fnv = hash_;
        uint32_t final_crc = crc32_;
        uint32_t zero_pad = 0;
        const char eof_magic[4] = {'L', 'E', 'N', 'D'};
        ofs_.write(reinterpret_cast<const char*>(&final_fnv), sizeof(final_fnv));
        ofs_.write(reinterpret_cast<const char*>(&final_crc), sizeof(final_crc));
        ofs_.write(reinterpret_cast<const char*>(&zero_pad), sizeof(zero_pad));
        ofs_.write(eof_magic, 4);
        ofs_.flush();
    }

private:
    std::ofstream ofs_;
    uint64_t hash_ = 14695981039346656037ULL;
    uint32_t crc32_ = 0U;
    uint64_t bytes_written_ = 0;
};

class BinReader {
public:
    explicit BinReader(const std::string& path) : ifs_(path, std::ios::binary) {
        if (ifs_) {
            ifs_.seekg(0, std::ios::end);
            auto pos = ifs_.tellg();
            if (pos >= 0) file_size_ = static_cast<uint64_t>(pos);
            ifs_.seekg(0, std::ios::beg);
        }
    }
    bool ok() const { return ifs_.is_open() && ifs_.good(); }
    uint64_t file_size() const { return file_size_; }
    uint64_t bytes_read() const { return bytes_read_; }
    uint64_t current_hash() const { return hash_; }
    uint32_t current_crc32() const { return crc32_; }

    bool read_raw(void* dst, size_t len) {
        if (!len) return true;
        ifs_.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
        if (!ifs_.good()) return false;
        hash_ = fnv1a_update(hash_, dst, len);
        crc32_ = crc32_update(crc32_, dst, len);
        bytes_read_ += len;
        return true;
    }

    bool read_raw_nohash(void* dst, size_t len) {
        if (!len) return true;
        ifs_.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
        return ifs_.good();
    }

    template <typename T>
    bool read_pod(T& val) {
        return read_raw(&val, sizeof(T));
    }

    bool read_str(std::string& out, uint32_t max_len = 1U << 24) {
        uint32_t len = 0;
        if (!read_pod(len) || len > max_len) return false;
        out.resize(len);
        return read_raw(out.data(), len);
    }

    bool skip_align_pad(size_t alignment) {
        if (alignment <= 1) return true;
        size_t rem = static_cast<size_t>(bytes_read_ % alignment);
        if (rem == 0) return true;
        size_t pad = alignment - rem;
        uint8_t discard[64];
        while (pad > 0) {
            size_t chunk = std::min(pad, sizeof(discard));
            if (!read_raw(discard, chunk)) return false;
            pad -= chunk;
        }
        return true;
    }

    bool read_tensor_lai1(std::vector<float>& t, size_t expected_count, uint8_t dtype,
                          uint64_t& out_offset, uint64_t& out_byte_size, uint64_t& out_thash) {
        if (!skip_align_pad(LAI1_ALIGNMENT)) return false;
        out_offset = bytes_read_;
        out_thash = 14695981039346656037ULL;
        const uint64_t remaining = (bytes_read_ <= file_size_) ? (file_size_ - bytes_read_) : 0ULL;

        if (dtype == 0) {
            if (static_cast<uint64_t>(expected_count) > remaining / sizeof(float)) return false;
            out_byte_size = static_cast<uint64_t>(expected_count) * sizeof(float);
            t.resize(expected_count);
            constexpr size_t CHUNK = 65536;
            for (size_t i = 0; i < expected_count; i += CHUNK) {
                size_t n = std::min(CHUNK, expected_count - i);
                if (!read_raw(t.data() + i, n * sizeof(float))) return false;
                out_thash = fnv1a_update(out_thash, t.data() + i, n * sizeof(float));
                for (size_t j = 0; j < n; ++j) {
                    if (!std::isfinite(t[i + j])) return false;
                }
            }
            return true;
        }
        if (dtype == 1) {
            if (static_cast<uint64_t>(expected_count) > remaining / sizeof(uint16_t)) return false;
            out_byte_size = static_cast<uint64_t>(expected_count) * sizeof(uint16_t);
            t.resize(expected_count);
            std::vector<uint16_t> buf(std::min<size_t>(65536, std::max<size_t>(1, expected_count)));
            for (size_t i = 0; i < expected_count; i += buf.size()) {
                size_t n = std::min(buf.size(), expected_count - i);
                if (!read_raw(buf.data(), n * sizeof(uint16_t))) return false;
                out_thash = fnv1a_update(out_thash, buf.data(), n * sizeof(uint16_t));
                for (size_t j = 0; j < n; ++j) {
                    float v = f16_to_float(buf[j]);
                    if (!std::isfinite(v)) return false;
                    t[i + j] = v;
                }
            }
            return true;
        }
        if (dtype == 2) {
            const uint64_t nblocks64 = (static_cast<uint64_t>(expected_count) + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE;
            if (nblocks64 > remaining / Q8_0_BLOCK_BYTES) return false;
            const size_t nblocks = static_cast<size_t>(nblocks64);
            out_byte_size = nblocks64 * Q8_0_BLOCK_BYTES;
            t.resize(expected_count);
            constexpr size_t BLOCK_CHUNK = 4096;
            std::vector<uint8_t> buf(std::min(BLOCK_CHUNK, std::max<size_t>(1, nblocks)) * Q8_0_BLOCK_BYTES);
            for (size_t b0 = 0; b0 < nblocks; b0 += BLOCK_CHUNK) {
                size_t bcnt = std::min(BLOCK_CHUNK, nblocks - b0);
                size_t chunk_bytes = bcnt * Q8_0_BLOCK_BYTES;
                if (!read_raw(buf.data(), chunk_bytes)) return false;
                out_thash = fnv1a_update(out_thash, buf.data(), chunk_bytes);
                for (size_t bi = 0; bi < bcnt; ++bi) {
                    const uint8_t* src = buf.data() + bi * Q8_0_BLOCK_BYTES;
                    uint16_t sc16 = 0;
                    std::memcpy(&sc16, src, sizeof(sc16));
                    float scale = f16_to_float(sc16);
                    if (!std::isfinite(scale)) return false;
                    const size_t base = (b0 + bi) * Q8_0_BLOCK_SIZE;
                    const size_t rem = std::min(Q8_0_BLOCK_SIZE, expected_count - base);
                    for (size_t k = 0; k < rem; ++k) {
                        int8_t q = static_cast<int8_t>(src[2 + k]);
                        t[base + k] = static_cast<float>(q) * scale;
                    }
                }
            }
            return true;
        }
        return false;
    }

    bool verify_lai1_footer(uint64_t expected_toc_offset) {
        uint64_t stored_toc_offset = 0;
        if (!read_pod(stored_toc_offset) || stored_toc_offset != expected_toc_offset) return false;
        const uint64_t expected_fnv = hash_;
        const uint32_t expected_crc = crc32_;
        uint64_t stored_fnv = 0;
        uint32_t stored_crc = 0;
        uint32_t reserved = 0;
        char eof_magic[4] = {};
        if (!read_raw_nohash(&stored_fnv, sizeof(stored_fnv)) ||
            !read_raw_nohash(&stored_crc, sizeof(stored_crc)) ||
            !read_raw_nohash(&reserved, sizeof(reserved)) ||
            !read_raw_nohash(eof_magic, 4)) {
            return false;
        }
        if (std::memcmp(eof_magic, "LEND", 4) != 0) return false;
        return stored_fnv == expected_fnv && stored_crc == expected_crc;
    }

private:
    std::ifstream ifs_;
    uint64_t file_size_ = 0;
    uint64_t bytes_read_ = 0;
    uint64_t hash_ = 14695981039346656037ULL;
    uint32_t crc32_ = 0U;
};

// ============================================================================
// Optional Dynamic Runtime CBLAS Loader (OpenBLAS / MKL / Accelerate)
// ============================================================================
using CblasSgemmFn = void (*)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    float alpha, const float* A, int lda,
    const float* B, int ldb,
    float beta, float* C, int ldc
);
using BlasSetNumThreadsFn = void (*)(int);
static CblasSgemmFn g_cblas_sgemm = nullptr;
static BlasSetNumThreadsFn g_blas_set_threads = nullptr;
static int (*g_blas_get_threads)() = nullptr;
static std::string g_cblas_name = "None";
static std::once_flag g_cblas_init_once;

void init_dynamic_cblas() {
    std::call_once(g_cblas_init_once, []() {
#if defined(__linux__)
        const std::pair<const char*, const char*> libs[] = {
            {"libopenblas.so.0", "OpenBLAS"},
            {"libopenblas.so", "OpenBLAS"},
            {"libmkl_rt.so", "Intel MKL"},
        };
        for (const auto& entry : libs) {
            if (void* h = dlopen(entry.first, RTLD_LAZY | RTLD_LOCAL)) {
                auto fn = reinterpret_cast<CblasSgemmFn>(dlsym(h, "cblas_sgemm"));
                if (fn) {
                    g_cblas_sgemm = fn;
                    g_cblas_name = entry.second;
                    g_blas_set_threads = reinterpret_cast<BlasSetNumThreadsFn>(dlsym(h, "openblas_set_num_threads"));
                    g_blas_get_threads = reinterpret_cast<int (*)()>(dlsym(h, "openblas_get_num_threads"));
                    if (!g_blas_set_threads) {
                        g_blas_set_threads = reinterpret_cast<BlasSetNumThreadsFn>(dlsym(h, "MKL_Set_Num_Threads"));
                    }
                    return;
                }
                dlclose(h);
            }
        }
#elif defined(_WIN32)
        const std::pair<const char*, const char*> libs[] = {
            {"libopenblas.dll", "OpenBLAS"},
            {"openblas.dll", "OpenBLAS"},
            {"mkl_rt.dll", "Intel MKL"},
        };
        for (const auto& entry : libs) {
            if (HMODULE h = LoadLibraryA(entry.first)) {
                auto fn = reinterpret_cast<CblasSgemmFn>(GetProcAddress(h, "cblas_sgemm"));
                if (fn) {
                    g_cblas_sgemm = fn;
                    g_cblas_name = entry.second;
                    g_blas_set_threads = reinterpret_cast<BlasSetNumThreadsFn>(GetProcAddress(h, "openblas_set_num_threads"));
                    g_blas_get_threads = reinterpret_cast<int (*)()>(GetProcAddress(h, "openblas_get_num_threads"));
                    if (!g_blas_set_threads) {
                        g_blas_set_threads = reinterpret_cast<BlasSetNumThreadsFn>(GetProcAddress(h, "MKL_Set_Num_Threads"));
                    }
                    return;
                }
                FreeLibrary(h);
            }
        }
#elif defined(__APPLE__)
        if (void* h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL)) {
            auto fn = reinterpret_cast<CblasSgemmFn>(dlsym(h, "cblas_sgemm"));
            if (fn) {
                g_cblas_sgemm = fn;
                g_cblas_name = "Apple Accelerate";
                return;
            }
            dlclose(h);
        }
#endif
    });
}

struct BlasSingleThreadGuard {
    int prev = 0;
    bool active = false;
    explicit BlasSingleThreadGuard(bool enable) {
        if (enable && g_blas_set_threads) {
            if (g_blas_get_threads) prev = g_blas_get_threads();
            g_blas_set_threads(1);
            active = true;
        }
    }
    ~BlasSingleThreadGuard() {
        if (active && g_blas_set_threads && prev > 0) {
            g_blas_set_threads(prev);
        }
    }
    BlasSingleThreadGuard(const BlasSingleThreadGuard&) = delete;
    BlasSingleThreadGuard& operator=(const BlasSingleThreadGuard&) = delete;
};

// ============================================================================
// Universal Zero-SDK Dynamic Multi-GPU Cluster (CUDA/cuBLAS, ROCm/HIP, OpenCL)
// ============================================================================
#if defined(_WIN32) && !defined(_WIN64)
#define LITYX_GPU_CALL __stdcall
#else
#define LITYX_GPU_CALL
#endif

static std::string normalize_gpu_name_key(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return out;
}

template <typename FnPtr>
static FnPtr load_dyn_sym(void* lib, const char* name) {
    if (!lib || !name) return nullptr;
#if defined(_WIN32)
    FARPROC p = GetProcAddress(reinterpret_cast<HMODULE>(lib), name);
    FnPtr fn = nullptr;
    std::memcpy(&fn, &p, sizeof(fn));
    return fn;
#else
    void* p = dlsym(lib, name);
    FnPtr fn = nullptr;
    std::memcpy(&fn, &p, sizeof(fn));
    return fn;
#endif
}

static void* open_dyn_lib(const char* name) {
    if (!name || !*name) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(LoadLibraryA(name));
#else
    return dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

static uint64_t parse_env_u64(const char* name, uint64_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* endp = nullptr;
    unsigned long long parsed = std::strtoull(v, &endp, 10);
    return (endp != v && parsed > 0) ? static_cast<uint64_t>(parsed) : fallback;
}

class GpuCluster {
public:
    enum class BackendKind : uint8_t {
        Cuda = 0,
        Hip = 1,
        OpenCL = 2,
        Metal = 3,
        Sycl = 4,
    };

    struct CachedVramBuf {
        uint64_t engine_uid = 0;
        uintptr_t host_ptr = 0;
        size_t bytes = 0;
        uint64_t version = 0;
        uint64_t cu_ptr = 0;
        void* raw_ptr = nullptr;
    };

    struct GpuDevice {
        int global_index = 0;
        int backend_index = 0;
        BackendKind kind = BackendKind::OpenCL;
        std::string backend_label;
        std::string name;
        std::string vendor;
        uint32_t compute_units = 0;
        uint64_t vram_total_mb = 0;
        uint64_t vram_free_mb = 0;
        double perf_score = 1.0;

        // CUDA handles
        int cu_dev = 0;
        void* cu_ctx = nullptr;
        void* cublas_handle = nullptr;

        // OpenCL handles
        void* cl_dev = nullptr;
        void* cl_ctx = nullptr;
        void* cl_queue = nullptr;
        void* cl_prog = nullptr;
        void* cl_ker_nn = nullptr;
        void* cl_ker_nt = nullptr;
        void* cl_ker_tn = nullptr;
        size_t cl_tile = 16;

        // Reusable scratch device buffers
        uint64_t cu_scratch_a = 0, cu_scratch_b = 0, cu_scratch_c = 0;
        void* raw_scratch_a = nullptr;
        void* raw_scratch_b = nullptr;
        void* raw_scratch_c = nullptr;
        size_t cap_a = 0, cap_b = 0, cap_c = 0;

        std::vector<CachedVramBuf> weight_cache;
        size_t cached_vram_bytes = 0;
        std::mutex mu;
    };

    struct CudaApi {
        void* lib_cuda = nullptr;
        void* lib_cublas = nullptr;
        bool ok = false;

        int (LITYX_GPU_CALL *cuInit)(unsigned int) = nullptr;
        int (LITYX_GPU_CALL *cuDeviceGetCount)(int*) = nullptr;
        int (LITYX_GPU_CALL *cuDeviceGet)(int*, int) = nullptr;
        int (LITYX_GPU_CALL *cuDeviceGetName)(char*, int, int) = nullptr;
        int (LITYX_GPU_CALL *cuDeviceTotalMem)(size_t*, int) = nullptr;
        int (LITYX_GPU_CALL *cuDeviceGetAttribute)(int*, int, int) = nullptr;
        int (LITYX_GPU_CALL *cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
        int (LITYX_GPU_CALL *cuCtxSetCurrent)(void*) = nullptr;
        int (LITYX_GPU_CALL *cuMemGetInfo)(size_t*, size_t*) = nullptr;
        int (LITYX_GPU_CALL *cuMemAlloc)(uint64_t*, size_t) = nullptr;
        int (LITYX_GPU_CALL *cuMemFree)(uint64_t) = nullptr;
        int (LITYX_GPU_CALL *cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
        int (LITYX_GPU_CALL *cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
        int (LITYX_GPU_CALL *cuCtxSynchronize)() = nullptr;

        int (LITYX_GPU_CALL *cublasCreate)(void**) = nullptr;
        int (LITYX_GPU_CALL *cublasSetMathMode)(void*, int) = nullptr;
        int (LITYX_GPU_CALL *cublasSgemm)(void*, int, int, int, int, int,
                                          const float*, const float*, int,
                                          const float*, int,
                                          const float*, float*, int) = nullptr;
    };

    struct HipApi {
        void* lib_hip = nullptr;
        void* lib_rocblas = nullptr;
        bool ok = false;

        int (*hipGetDeviceCount)(int*) = nullptr;
        int (*hipSetDevice)(int) = nullptr;
        int (*hipDeviceGetName)(char*, int, int) = nullptr;
        int (*hipDeviceGetAttribute)(int*, int, int) = nullptr;
        int (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
        int (*hipMalloc)(void**, size_t) = nullptr;
        int (*hipFree)(void*) = nullptr;
        int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
        int (*hipDeviceSynchronize)() = nullptr;

        int (*rocblas_create_handle)(void**) = nullptr;
        int (*rocblas_sgemm)(void*, int, int, int, int, int,
                             const float*, const float*, int,
                             const float*, int,
                             const float*, float*, int) = nullptr;
    };

    struct ClApi {
        void* lib_cl = nullptr;
        bool ok = false;

        int (LITYX_GPU_CALL *clGetPlatformIDs)(uint32_t, void**, uint32_t*) = nullptr;
        int (LITYX_GPU_CALL *clGetDeviceIDs)(void*, uint64_t, uint32_t, void**, uint32_t*) = nullptr;
        int (LITYX_GPU_CALL *clGetDeviceInfo)(void*, uint32_t, size_t, void*, size_t*) = nullptr;
        void* (LITYX_GPU_CALL *clCreateContext)(const intptr_t*, uint32_t, void* const*,
                                                void (LITYX_GPU_CALL *)(const char*, const void*, size_t, void*),
                                                void*, int*) = nullptr;
        void* (LITYX_GPU_CALL *clCreateCommandQueue)(void*, void*, uint64_t, int*) = nullptr;
        void* (LITYX_GPU_CALL *clCreateBuffer)(void*, uint64_t, size_t, void*, int*) = nullptr;
        int (LITYX_GPU_CALL *clReleaseMemObject)(void*) = nullptr;
        int (LITYX_GPU_CALL *clEnqueueWriteBuffer)(void*, void*, uint32_t, size_t, size_t, const void*,
                                                   uint32_t, void* const*, void**) = nullptr;
        int (LITYX_GPU_CALL *clEnqueueReadBuffer)(void*, void*, uint32_t, size_t, size_t, void*,
                                                  uint32_t, void* const*, void**) = nullptr;
        void* (LITYX_GPU_CALL *clCreateProgramWithSource)(void*, uint32_t, const char**, const size_t*, int*) = nullptr;
        int (LITYX_GPU_CALL *clBuildProgram)(void*, uint32_t, void* const*, const char*,
                                             void (LITYX_GPU_CALL *)(void*, void*), void*) = nullptr;
        void* (LITYX_GPU_CALL *clCreateKernel)(void*, const char*, int*) = nullptr;
        int (LITYX_GPU_CALL *clSetKernelArg)(void*, uint32_t, size_t, const void*) = nullptr;
        int (LITYX_GPU_CALL *clEnqueueNDRangeKernel)(void*, void*, uint32_t, const size_t*,
                                                     const size_t*, const size_t*,
                                                     uint32_t, void* const*, void**) = nullptr;
        int (LITYX_GPU_CALL *clFinish)(void*) = nullptr;
        int (LITYX_GPU_CALL *clReleaseContext)(void*) = nullptr;
        int (LITYX_GPU_CALL *clReleaseCommandQueue)(void*) = nullptr;
        int (LITYX_GPU_CALL *clReleaseProgram)(void*) = nullptr;
        int (LITYX_GPU_CALL *clReleaseKernel)(void*) = nullptr;
    };

    static GpuCluster& instance() {
        static GpuCluster* inst = []() {
            auto* c = new GpuCluster();
            c->init();
            return c;
        }();
        return *inst;
    }

    size_t device_count() const { return devices_.size(); }
    bool cuda_lib_detected() const { return cuda_lib_detected_; }
    bool hip_lib_detected() const { return hip_lib_detected_; }
    bool metal_lib_detected() const { return metal_lib_detected_; }
    bool sycl_lib_detected() const { return sycl_lib_detected_; }
    bool opencl_lib_detected() const { return opencl_lib_detected_; }
    const std::string& summary_backend() const { return summary_backend_; }

    GpuDevice* device_at(size_t idx) {
        return idx < devices_.size() ? devices_[idx].get() : nullptr;
    }

    std::vector<GpuDeviceSummary> summaries() const {
        std::vector<GpuDeviceSummary> out;
        out.reserve(devices_.size());
        for (const auto& d : devices_) {
            GpuDeviceSummary s;
            s.global_index = d->global_index;
            s.backend_index = d->backend_index;
            s.backend = d->backend_label;
            s.name = d->name;
            s.vendor = d->vendor;
            s.compute_units = d->compute_units;
            s.vram_total_mb = d->vram_total_mb;
            s.vram_free_mb = d->vram_free_mb;
            s.perf_score = d->perf_score;
            out.push_back(std::move(s));
        }
        return out;
    }

    void release_engine_cache(uint64_t engine_uid) {
        if (engine_uid == 0) return;
        for (auto& dptr : devices_) {
            if (!dptr) continue;
            GpuDevice& dev = *dptr;
            std::lock_guard<std::mutex> lock(dev.mu);
            if (dev.weight_cache.empty()) continue;
            if (dev.kind == BackendKind::Cuda && cuda_.ok && dev.cu_ctx) {
                cuda_.cuCtxSetCurrent(dev.cu_ctx);
            } else if (dev.kind == BackendKind::Hip && hip_.ok) {
                hip_.hipSetDevice(dev.backend_index);
            }
            size_t write_idx = 0;
            for (size_t i = 0; i < dev.weight_cache.size(); ++i) {
                auto& entry = dev.weight_cache[i];
                if (entry.engine_uid == engine_uid) {
                    free_cached_entry(dev, entry);
                } else {
                    if (write_idx != i) dev.weight_cache[write_idx] = entry;
                    ++write_idx;
                }
            }
            dev.weight_cache.resize(write_idx);
        }
    }

    bool gemm(
        GpuDevice& dev,
        int op, // 0=nn, 1=nt, 2=tn
        const float* A,
        const float* B,
        float* C,
        size_t M,
        size_t N,
        size_t K,
        bool accumulate,
        uint64_t engine_uid,
        uint64_t weights_version,
        bool cache_b
    ) {
        if (M == 0 || N == 0 || K == 0 || !A || !B || !C) return false;
        const size_t rows_b = (op == 1) ? N : K;
        const size_t cols_b = (op == 1) ? K : N;
        const size_t bytes_a = M * K * sizeof(float);
        const size_t bytes_b = rows_b * cols_b * sizeof(float);
        const size_t bytes_c = M * N * sizeof(float);

        std::lock_guard<std::mutex> lock(dev.mu);
        if (dev.kind == BackendKind::Cuda) {
            return gemm_cuda(dev, op, A, B, C, M, N, K, bytes_a, bytes_b, bytes_c,
                             accumulate, engine_uid, weights_version, cache_b);
        }
        if (dev.kind == BackendKind::Hip) {
            return gemm_hip(dev, op, A, B, C, M, N, K, bytes_a, bytes_b, bytes_c,
                            accumulate, engine_uid, weights_version, cache_b);
        }
        return gemm_opencl(dev, op, A, B, C, M, N, K, bytes_a, bytes_b, bytes_c,
                           accumulate, engine_uid, weights_version, cache_b);
    }

private:
    CudaApi cuda_;
    HipApi hip_;
    ClApi cl_;
    bool cuda_lib_detected_ = false;
    bool hip_lib_detected_ = false;
    bool metal_lib_detected_ = false;
    bool sycl_lib_detected_ = false;
    bool opencl_lib_detected_ = false;
    std::string summary_backend_ = "None";
    std::vector<std::unique_ptr<GpuDevice>> devices_;

    static constexpr uint64_t CL_MEM_READ_WRITE_V = (1ULL << 0);
    static constexpr uint32_t CL_TRUE_V = 1U;

    void free_cached_entry(GpuDevice& dev, CachedVramBuf& entry) {
        if (dev.kind == BackendKind::Cuda && cuda_.cuMemFree && entry.cu_ptr) {
            cuda_.cuMemFree(entry.cu_ptr);
        } else if (dev.kind == BackendKind::Hip && hip_.hipFree && entry.raw_ptr) {
            hip_.hipFree(entry.raw_ptr);
        } else if (dev.kind == BackendKind::OpenCL && cl_.clReleaseMemObject && entry.raw_ptr) {
            cl_.clReleaseMemObject(entry.raw_ptr);
        }
        if (dev.cached_vram_bytes >= entry.bytes) dev.cached_vram_bytes -= entry.bytes;
        else dev.cached_vram_bytes = 0;
        entry.cu_ptr = 0;
        entry.raw_ptr = nullptr;
    }

    bool ensure_cuda_scratch(GpuDevice& dev, size_t bytes_a, size_t bytes_b, size_t bytes_c, bool need_b_scratch) {
        if (dev.cap_a < bytes_a) {
            if (dev.cu_scratch_a) { cuda_.cuMemFree(dev.cu_scratch_a); dev.cu_scratch_a = 0; dev.cap_a = 0; }
            size_t alloc_b = std::max<size_t>(bytes_a, 1024ULL * 1024ULL);
            if (cuda_.cuMemAlloc(&dev.cu_scratch_a, alloc_b) != 0) return false;
            dev.cap_a = alloc_b;
        }
        if (need_b_scratch && dev.cap_b < bytes_b) {
            if (dev.cu_scratch_b) { cuda_.cuMemFree(dev.cu_scratch_b); dev.cu_scratch_b = 0; dev.cap_b = 0; }
            size_t alloc_b = std::max<size_t>(bytes_b, 1024ULL * 1024ULL);
            if (cuda_.cuMemAlloc(&dev.cu_scratch_b, alloc_b) != 0) return false;
            dev.cap_b = alloc_b;
        }
        if (dev.cap_c < bytes_c) {
            if (dev.cu_scratch_c) { cuda_.cuMemFree(dev.cu_scratch_c); dev.cu_scratch_c = 0; dev.cap_c = 0; }
            size_t alloc_b = std::max<size_t>(bytes_c, 1024ULL * 1024ULL);
            if (cuda_.cuMemAlloc(&dev.cu_scratch_c, alloc_b) != 0) return false;
            dev.cap_c = alloc_b;
        }
        return true;
    }

    bool ensure_hip_scratch(GpuDevice& dev, size_t bytes_a, size_t bytes_b, size_t bytes_c, bool need_b_scratch) {
        if (dev.cap_a < bytes_a) {
            if (dev.raw_scratch_a) { hip_.hipFree(dev.raw_scratch_a); dev.raw_scratch_a = nullptr; dev.cap_a = 0; }
            size_t alloc_b = std::max<size_t>(bytes_a, 1024ULL * 1024ULL);
            if (hip_.hipMalloc(&dev.raw_scratch_a, alloc_b) != 0) return false;
            dev.cap_a = alloc_b;
        }
        if (need_b_scratch && dev.cap_b < bytes_b) {
            if (dev.raw_scratch_b) { hip_.hipFree(dev.raw_scratch_b); dev.raw_scratch_b = nullptr; dev.cap_b = 0; }
            size_t alloc_b = std::max<size_t>(bytes_b, 1024ULL * 1024ULL);
            if (hip_.hipMalloc(&dev.raw_scratch_b, alloc_b) != 0) return false;
            dev.cap_b = alloc_b;
        }
        if (dev.cap_c < bytes_c) {
            if (dev.raw_scratch_c) { hip_.hipFree(dev.raw_scratch_c); dev.raw_scratch_c = nullptr; dev.cap_c = 0; }
            size_t alloc_b = std::max<size_t>(bytes_c, 1024ULL * 1024ULL);
            if (hip_.hipMalloc(&dev.raw_scratch_c, alloc_b) != 0) return false;
            dev.cap_c = alloc_b;
        }
        return true;
    }

    bool ensure_cl_scratch(GpuDevice& dev, size_t bytes_a, size_t bytes_b, size_t bytes_c, bool need_b_scratch) {
        int err = 0;
        if (dev.cap_a < bytes_a) {
            if (dev.raw_scratch_a) { cl_.clReleaseMemObject(dev.raw_scratch_a); dev.raw_scratch_a = nullptr; dev.cap_a = 0; }
            size_t alloc_b = std::max<size_t>(bytes_a, 1024ULL * 1024ULL);
            dev.raw_scratch_a = cl_.clCreateBuffer(dev.cl_ctx, CL_MEM_READ_WRITE_V, alloc_b, nullptr, &err);
            if (!dev.raw_scratch_a || err != 0) return false;
            dev.cap_a = alloc_b;
        }
        if (need_b_scratch && dev.cap_b < bytes_b) {
            if (dev.raw_scratch_b) { cl_.clReleaseMemObject(dev.raw_scratch_b); dev.raw_scratch_b = nullptr; dev.cap_b = 0; }
            size_t alloc_b = std::max<size_t>(bytes_b, 1024ULL * 1024ULL);
            dev.raw_scratch_b = cl_.clCreateBuffer(dev.cl_ctx, CL_MEM_READ_WRITE_V, alloc_b, nullptr, &err);
            if (!dev.raw_scratch_b || err != 0) return false;
            dev.cap_b = alloc_b;
        }
        if (dev.cap_c < bytes_c) {
            if (dev.raw_scratch_c) { cl_.clReleaseMemObject(dev.raw_scratch_c); dev.raw_scratch_c = nullptr; dev.cap_c = 0; }
            size_t alloc_b = std::max<size_t>(bytes_c, 1024ULL * 1024ULL);
            dev.raw_scratch_c = cl_.clCreateBuffer(dev.cl_ctx, CL_MEM_READ_WRITE_V, alloc_b, nullptr, &err);
            if (!dev.raw_scratch_c || err != 0) return false;
            dev.cap_c = alloc_b;
        }
        return true;
    }

    CachedVramBuf* find_or_prepare_weight_slot(
        GpuDevice& dev,
        uint64_t engine_uid,
        const float* B,
        size_t bytes_b,
        uint64_t weights_version,
        bool& needs_upload
    ) {
        needs_upload = true;
        if (engine_uid == 0 || bytes_b == 0) return nullptr;
        uintptr_t hptr = reinterpret_cast<uintptr_t>(B);
        for (size_t i = 0; i < dev.weight_cache.size(); ++i) {
            auto& entry = dev.weight_cache[i];
            if (entry.engine_uid == engine_uid && entry.host_ptr == hptr) {
                if (entry.bytes == bytes_b) {
                    needs_upload = (entry.version != weights_version);
                    return &entry;
                }
                // Same host pointer was reallocated with a different size: evict stale VRAM entry
                free_cached_entry(dev, entry);
                dev.weight_cache.erase(dev.weight_cache.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        const size_t max_cache_bytes = dev.vram_total_mb > 0
            ? static_cast<size_t>(dev.vram_total_mb * 1024ULL * 1024ULL / 2ULL)
            : (512ULL * 1024ULL * 1024ULL);
        if (dev.weight_cache.size() >= 512 || (dev.cached_vram_bytes + bytes_b) > max_cache_bytes) {
            return nullptr;
        }
        CachedVramBuf slot;
        slot.engine_uid = engine_uid;
        slot.host_ptr = hptr;
        slot.bytes = bytes_b;
        slot.version = 0;
        if (dev.kind == BackendKind::Cuda) {
            if (cuda_.cuMemAlloc(&slot.cu_ptr, bytes_b) != 0) return nullptr;
        } else if (dev.kind == BackendKind::Hip) {
            if (hip_.hipMalloc(&slot.raw_ptr, bytes_b) != 0) return nullptr;
        } else {
            int err = 0;
            slot.raw_ptr = cl_.clCreateBuffer(dev.cl_ctx, CL_MEM_READ_WRITE_V, bytes_b, nullptr, &err);
            if (!slot.raw_ptr || err != 0) return nullptr;
        }
        dev.cached_vram_bytes += bytes_b;
        dev.weight_cache.push_back(slot);
        return &dev.weight_cache.back();
    }

    bool gemm_cuda(
        GpuDevice& dev, int op, const float* A, const float* B, float* C,
        size_t M, size_t N, size_t K, size_t bytes_a, size_t bytes_b, size_t bytes_c,
        bool accumulate, uint64_t engine_uid, uint64_t weights_version, bool cache_b
    ) {
        if (!cuda_.ok || !dev.cu_ctx || !dev.cublas_handle) return false;
        if (cuda_.cuCtxSetCurrent(dev.cu_ctx) != 0) return false;

        CachedVramBuf* cached = nullptr;
        bool need_upload_b = true;
        if (cache_b) {
            cached = find_or_prepare_weight_slot(dev, engine_uid, B, bytes_b, weights_version, need_upload_b);
        }
        if (!ensure_cuda_scratch(dev, bytes_a, bytes_b, bytes_c, cached == nullptr)) return false;

        uint64_t dB = cached ? cached->cu_ptr : dev.cu_scratch_b;
        if (cuda_.cuMemcpyHtoD(dev.cu_scratch_a, A, bytes_a) != 0) return false;
        if (need_upload_b) {
            if (cuda_.cuMemcpyHtoD(dB, B, bytes_b) != 0) return false;
            if (cached) cached->version = weights_version;
        }
        if (accumulate && cuda_.cuMemcpyHtoD(dev.cu_scratch_c, C, bytes_c) != 0) return false;

        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        const int m_i = static_cast<int>(N);
        const int n_i = static_cast<int>(M);
        const int k_i = static_cast<int>(K);
        const int transa = (op == 1) ? 1 : 0; // cuBLAS OP_N=0, OP_T=1
        const int transb = (op == 2) ? 1 : 0;
        const int lda = (op == 1) ? static_cast<int>(K) : static_cast<int>(N);
        const int ldb = (op == 2) ? static_cast<int>(M) : static_cast<int>(K);
        const int ldc = static_cast<int>(N);

        int rc = cuda_.cublasSgemm(
            dev.cublas_handle, transa, transb, m_i, n_i, k_i, &alpha,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(dB)), lda,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(dev.cu_scratch_a)), ldb,
            &beta,
            reinterpret_cast<float*>(static_cast<uintptr_t>(dev.cu_scratch_c)), ldc);
        if (rc != 0) return false;
        return cuda_.cuMemcpyDtoH(C, dev.cu_scratch_c, bytes_c) == 0;
    }

    bool gemm_hip(
        GpuDevice& dev, int op, const float* A, const float* B, float* C,
        size_t M, size_t N, size_t K, size_t bytes_a, size_t bytes_b, size_t bytes_c,
        bool accumulate, uint64_t engine_uid, uint64_t weights_version, bool cache_b
    ) {
        if (!hip_.ok || !dev.cublas_handle) return false;
        if (hip_.hipSetDevice(dev.backend_index) != 0) return false;

        CachedVramBuf* cached = nullptr;
        bool need_upload_b = true;
        if (cache_b) {
            cached = find_or_prepare_weight_slot(dev, engine_uid, B, bytes_b, weights_version, need_upload_b);
        }
        if (!ensure_hip_scratch(dev, bytes_a, bytes_b, bytes_c, cached == nullptr)) return false;

        void* dB = cached ? cached->raw_ptr : dev.raw_scratch_b;
        // hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2
        if (hip_.hipMemcpy(dev.raw_scratch_a, A, bytes_a, 1) != 0) return false;
        if (need_upload_b) {
            if (hip_.hipMemcpy(dB, B, bytes_b, 1) != 0) return false;
            if (cached) cached->version = weights_version;
        }
        if (accumulate && hip_.hipMemcpy(dev.raw_scratch_c, C, bytes_c, 1) != 0) return false;

        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        const int transa = (op == 1) ? 112 : 111; // rocblas_operation_none=111, transpose=112
        const int transb = (op == 2) ? 112 : 111;
        const int lda = (op == 1) ? static_cast<int>(K) : static_cast<int>(N);
        const int ldb = (op == 2) ? static_cast<int>(M) : static_cast<int>(K);
        const int ldc = static_cast<int>(N);

        int rc = hip_.rocblas_sgemm(
            dev.cublas_handle, transa, transb,
            static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
            &alpha, reinterpret_cast<const float*>(dB), lda,
            reinterpret_cast<const float*>(dev.raw_scratch_a), ldb,
            &beta, reinterpret_cast<float*>(dev.raw_scratch_c), ldc);
        if (rc != 0) return false;
        return hip_.hipMemcpy(C, dev.raw_scratch_c, bytes_c, 2) == 0;
    }

    bool gemm_opencl(
        GpuDevice& dev, int op, const float* A, const float* B, float* C,
        size_t M, size_t N, size_t K, size_t bytes_a, size_t bytes_b, size_t bytes_c,
        bool accumulate, uint64_t engine_uid, uint64_t weights_version, bool cache_b
    ) {
        if (!cl_.ok || !dev.cl_ctx || !dev.cl_queue) return false;
        void* ker = (op == 0) ? dev.cl_ker_nn : ((op == 1) ? dev.cl_ker_nt : dev.cl_ker_tn);
        if (!ker) return false;

        CachedVramBuf* cached = nullptr;
        bool need_upload_b = true;
        if (cache_b) {
            cached = find_or_prepare_weight_slot(dev, engine_uid, B, bytes_b, weights_version, need_upload_b);
        }
        if (!ensure_cl_scratch(dev, bytes_a, bytes_b, bytes_c, cached == nullptr)) return false;

        void* dB = cached ? cached->raw_ptr : dev.raw_scratch_b;
        if (cl_.clEnqueueWriteBuffer(dev.cl_queue, dev.raw_scratch_a, CL_TRUE_V, 0, bytes_a, A, 0, nullptr, nullptr) != 0) {
            return false;
        }
        if (need_upload_b) {
            if (cl_.clEnqueueWriteBuffer(dev.cl_queue, dB, CL_TRUE_V, 0, bytes_b, B, 0, nullptr, nullptr) != 0) {
                return false;
            }
            if (cached) cached->version = weights_version;
        }
        if (accumulate) {
            if (cl_.clEnqueueWriteBuffer(dev.cl_queue, dev.raw_scratch_c, CL_TRUE_V, 0, bytes_c, C, 0, nullptr, nullptr) != 0) {
                return false;
            }
        }

        const uint32_t m_u = static_cast<uint32_t>(M);
        const uint32_t n_u = static_cast<uint32_t>(N);
        const uint32_t k_u = static_cast<uint32_t>(K);
        const float beta = accumulate ? 1.0f : 0.0f;

        if (cl_.clSetKernelArg(ker, 0, sizeof(void*), &dev.raw_scratch_a) != 0 ||
            cl_.clSetKernelArg(ker, 1, sizeof(void*), &dB) != 0 ||
            cl_.clSetKernelArg(ker, 2, sizeof(void*), &dev.raw_scratch_c) != 0 ||
            cl_.clSetKernelArg(ker, 3, sizeof(uint32_t), &m_u) != 0 ||
            cl_.clSetKernelArg(ker, 4, sizeof(uint32_t), &n_u) != 0 ||
            cl_.clSetKernelArg(ker, 5, sizeof(uint32_t), &k_u) != 0 ||
            cl_.clSetKernelArg(ker, 6, sizeof(float), &beta) != 0) {
            return false;
        }

        const size_t ts = dev.cl_tile > 0 ? dev.cl_tile : 16;
        const size_t local[2] = {ts, ts};
        const size_t global[2] = {
            ((N + ts - 1) / ts) * ts,
            ((M + ts - 1) / ts) * ts
        };
        if (cl_.clEnqueueNDRangeKernel(dev.cl_queue, ker, 2, nullptr, global, local, 0, nullptr, nullptr) != 0) {
            return false;
        }
        return cl_.clEnqueueReadBuffer(dev.cl_queue, dev.raw_scratch_c, CL_TRUE_V, 0, bytes_c, C, 0, nullptr, nullptr) == 0;
    }

    static std::vector<std::string> candidate_cuda_libs() {
#if defined(_WIN32)
        return {"nvcuda.dll"};
#elif defined(__APPLE__)
        return {};
#else
        return {
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
            "/usr/local/nvidia/lib/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        };
#endif
    }

    static std::vector<std::string> candidate_cublas_libs() {
        std::vector<std::string> libs;
        const char* cuda_path = std::getenv("CUDA_PATH");
        const char* cuda_home = std::getenv("CUDA_HOME");
#if defined(_WIN32)
        if (cuda_path && *cuda_path) {
            libs.push_back(std::string(cuda_path) + "\\bin\\cublas64_12.dll");
            libs.push_back(std::string(cuda_path) + "\\bin\\cublas64_11.dll");
        }
        libs.push_back("cublas64_12.dll");
        libs.push_back("cublas64_11.dll");
        libs.push_back("cublas64_10.dll");
        libs.push_back("cublas.dll");
#else
        auto push_cuda_dir = [&](const std::string& base) {
            if (base.empty()) return;
            libs.push_back(base + "/lib64/libcublas.so.12");
            libs.push_back(base + "/lib64/libcublas.so.11");
            libs.push_back(base + "/lib64/libcublas.so");
            libs.push_back(base + "/lib/libcublas.so.12");
            libs.push_back(base + "/lib/libcublas.so.11");
            libs.push_back(base + "/lib/libcublas.so");
        };
        if (cuda_path && *cuda_path) push_cuda_dir(cuda_path);
        if (cuda_home && *cuda_home) push_cuda_dir(cuda_home);
        push_cuda_dir("/usr/local/cuda");
        // Scan versioned /usr/local/cuda-* toolkits numerically newest first (cuda-12.4 > cuda-9.2)
        {
            std::error_code ec;
            auto parse_cuda_ver = [](const std::string& path_str) -> std::pair<int, int> {
                std::string fn = std::filesystem::path(path_str).filename().string();
                if (fn.rfind("cuda-", 0) != 0) return {0, 0};
                int maj = 0, min = 0;
                std::sscanf(fn.c_str() + 5, "%d.%d", &maj, &min);
                return {maj, min};
            };
            std::vector<std::string> cuda_dirs;
            for (const auto& entry : std::filesystem::directory_iterator("/usr/local", ec)) {
                std::string fn = entry.path().filename().string();
                if (fn.rfind("cuda-", 0) == 0 && entry.is_directory(ec)) {
                    cuda_dirs.push_back(entry.path().string());
                }
            }
            std::sort(cuda_dirs.begin(), cuda_dirs.end(), [&](const std::string& a, const std::string& b) {
                auto va = parse_cuda_ver(a);
                auto vb = parse_cuda_ver(b);
                if (va != vb) return va > vb;
                return a > b;
            });
            for (const auto& d : cuda_dirs) push_cuda_dir(d);
        }
        libs.push_back("libcublas.so.12");
        libs.push_back("libcublas.so.11");
        libs.push_back("libcublas.so");
        libs.push_back("/usr/lib/x86_64-linux-gnu/libcublas.so.12");
        libs.push_back("/usr/lib/x86_64-linux-gnu/libcublas.so.11");
        libs.push_back("/usr/lib/x86_64-linux-gnu/libcublas.so");
        libs.push_back("/usr/lib64/libcublas.so.12");
        libs.push_back("/usr/lib64/libcublas.so.11");
        libs.push_back("/usr/lib64/libcublas.so");
#endif
        return libs;
    }

    static std::vector<std::string> candidate_hip_libs() {
        std::vector<std::string> libs;
#if defined(_WIN32)
        libs.push_back("amdhip64_6.dll");
        libs.push_back("amdhip64.dll");
#elif defined(__linux__)
        const char* rocm = std::getenv("ROCM_PATH");
        if (rocm && *rocm) {
            libs.push_back(std::string(rocm) + "/lib/libamdhip64.so");
        }
        libs.push_back("libamdhip64.so.6");
        libs.push_back("libamdhip64.so.5");
        libs.push_back("libamdhip64.so");
        libs.push_back("/opt/rocm/lib/libamdhip64.so");
#endif
        return libs;
    }

    static std::vector<std::string> candidate_rocblas_libs() {
        std::vector<std::string> libs;
#if defined(_WIN32)
        libs.push_back("rocblas.dll");
#elif defined(__linux__)
        const char* rocm = std::getenv("ROCM_PATH");
        if (rocm && *rocm) {
            libs.push_back(std::string(rocm) + "/lib/librocblas.so");
        }
        libs.push_back("librocblas.so.4");
        libs.push_back("librocblas.so");
        libs.push_back("/opt/rocm/lib/librocblas.so");
#endif
        return libs;
    }

    static std::vector<std::string> candidate_opencl_libs() {
#if defined(_WIN32)
        return {"OpenCL.dll"};
#elif defined(__APPLE__)
        return {"/System/Library/Frameworks/OpenCL.framework/OpenCL", "libOpenCL.dylib"};
#else
        return {"libOpenCL.so.1", "libOpenCL.so"};
#endif
    }

    void init_cuda(std::unordered_map<std::string, int>& seen_budget) {
        for (const auto& name : candidate_cuda_libs()) {
            if ((cuda_.lib_cuda = open_dyn_lib(name.c_str())) != nullptr) break;
        }
        if (!cuda_.lib_cuda) return;
        cuda_lib_detected_ = true;

        for (const auto& name : candidate_cublas_libs()) {
            if ((cuda_.lib_cublas = open_dyn_lib(name.c_str())) != nullptr) break;
        }
        if (!cuda_.lib_cublas) return;

        cuda_.cuInit = load_dyn_sym<decltype(cuda_.cuInit)>(cuda_.lib_cuda, "cuInit");
        cuda_.cuDeviceGetCount = load_dyn_sym<decltype(cuda_.cuDeviceGetCount)>(cuda_.lib_cuda, "cuDeviceGetCount");
        cuda_.cuDeviceGet = load_dyn_sym<decltype(cuda_.cuDeviceGet)>(cuda_.lib_cuda, "cuDeviceGet");
        cuda_.cuDeviceGetName = load_dyn_sym<decltype(cuda_.cuDeviceGetName)>(cuda_.lib_cuda, "cuDeviceGetName");
        cuda_.cuDeviceTotalMem = load_dyn_sym<decltype(cuda_.cuDeviceTotalMem)>(cuda_.lib_cuda, "cuDeviceTotalMem_v2");
        if (!cuda_.cuDeviceTotalMem) {
            cuda_.cuDeviceTotalMem = load_dyn_sym<decltype(cuda_.cuDeviceTotalMem)>(cuda_.lib_cuda, "cuDeviceTotalMem");
        }
        cuda_.cuDeviceGetAttribute = load_dyn_sym<decltype(cuda_.cuDeviceGetAttribute)>(cuda_.lib_cuda, "cuDeviceGetAttribute");
        cuda_.cuDevicePrimaryCtxRetain = load_dyn_sym<decltype(cuda_.cuDevicePrimaryCtxRetain)>(cuda_.lib_cuda, "cuDevicePrimaryCtxRetain");
        cuda_.cuCtxSetCurrent = load_dyn_sym<decltype(cuda_.cuCtxSetCurrent)>(cuda_.lib_cuda, "cuCtxSetCurrent");
        cuda_.cuMemGetInfo = load_dyn_sym<decltype(cuda_.cuMemGetInfo)>(cuda_.lib_cuda, "cuMemGetInfo_v2");
        if (!cuda_.cuMemGetInfo) {
            cuda_.cuMemGetInfo = load_dyn_sym<decltype(cuda_.cuMemGetInfo)>(cuda_.lib_cuda, "cuMemGetInfo");
        }
        cuda_.cuMemAlloc = load_dyn_sym<decltype(cuda_.cuMemAlloc)>(cuda_.lib_cuda, "cuMemAlloc_v2");
        if (!cuda_.cuMemAlloc) cuda_.cuMemAlloc = load_dyn_sym<decltype(cuda_.cuMemAlloc)>(cuda_.lib_cuda, "cuMemAlloc");
        cuda_.cuMemFree = load_dyn_sym<decltype(cuda_.cuMemFree)>(cuda_.lib_cuda, "cuMemFree_v2");
        if (!cuda_.cuMemFree) cuda_.cuMemFree = load_dyn_sym<decltype(cuda_.cuMemFree)>(cuda_.lib_cuda, "cuMemFree");
        cuda_.cuMemcpyHtoD = load_dyn_sym<decltype(cuda_.cuMemcpyHtoD)>(cuda_.lib_cuda, "cuMemcpyHtoD_v2");
        if (!cuda_.cuMemcpyHtoD) cuda_.cuMemcpyHtoD = load_dyn_sym<decltype(cuda_.cuMemcpyHtoD)>(cuda_.lib_cuda, "cuMemcpyHtoD");
        cuda_.cuMemcpyDtoH = load_dyn_sym<decltype(cuda_.cuMemcpyDtoH)>(cuda_.lib_cuda, "cuMemcpyDtoH_v2");
        if (!cuda_.cuMemcpyDtoH) cuda_.cuMemcpyDtoH = load_dyn_sym<decltype(cuda_.cuMemcpyDtoH)>(cuda_.lib_cuda, "cuMemcpyDtoH");
        cuda_.cuCtxSynchronize = load_dyn_sym<decltype(cuda_.cuCtxSynchronize)>(cuda_.lib_cuda, "cuCtxSynchronize");

        cuda_.cublasCreate = load_dyn_sym<decltype(cuda_.cublasCreate)>(cuda_.lib_cublas, "cublasCreate_v2");
        cuda_.cublasSetMathMode = load_dyn_sym<decltype(cuda_.cublasSetMathMode)>(cuda_.lib_cublas, "cublasSetMathMode");
        cuda_.cublasSgemm = load_dyn_sym<decltype(cuda_.cublasSgemm)>(cuda_.lib_cublas, "cublasSgemm_v2");

        if (!cuda_.cuInit || !cuda_.cuDeviceGetCount || !cuda_.cuDeviceGet ||
            !cuda_.cuDevicePrimaryCtxRetain || !cuda_.cuCtxSetCurrent ||
            !cuda_.cuMemAlloc || !cuda_.cuMemFree || !cuda_.cuMemcpyHtoD || !cuda_.cuMemcpyDtoH ||
            !cuda_.cublasCreate || !cuda_.cublasSgemm) {
            return;
        }
        if (cuda_.cuInit(0) != 0) return;
        int count = 0;
        if (cuda_.cuDeviceGetCount(&count) != 0 || count <= 0) return;

        cuda_.ok = true;
        for (int i = 0; i < count; ++i) {
            int cu_dev = 0;
            if (cuda_.cuDeviceGet(&cu_dev, i) != 0) continue;
            void* ctx = nullptr;
            if (cuda_.cuDevicePrimaryCtxRetain(&ctx, cu_dev) != 0 || !ctx) continue;
            if (cuda_.cuCtxSetCurrent(ctx) != 0) continue;
            void* bh = nullptr;
            if (cuda_.cublasCreate(&bh) != 0 || !bh) continue;

            int sm_major = 0, sm_minor = 0, mp_count = 0;
            if (cuda_.cuDeviceGetAttribute) {
                cuda_.cuDeviceGetAttribute(&mp_count, 16, cu_dev); // MULTIPROCESSOR_COUNT
                cuda_.cuDeviceGetAttribute(&sm_major, 75, cu_dev); // COMPUTE_CAPABILITY_MAJOR
                cuda_.cuDeviceGetAttribute(&sm_minor, 76, cu_dev); // COMPUTE_CAPABILITY_MINOR
            }
            if (cuda_.cublasSetMathMode) {
                if (sm_major >= 8) {
                    (void)cuda_.cublasSetMathMode(bh, 3); // CUBLAS_TF32_TENSOR_OP_MATH
                } else {
                    (void)cuda_.cublasSetMathMode(bh, 0); // CUBLAS_DEFAULT_MATH (exact FP32 on T4/sm_75)
                }
            }

            char nbuf[256] = {};
            if (cuda_.cuDeviceGetName) cuda_.cuDeviceGetName(nbuf, sizeof(nbuf) - 1, cu_dev);
            size_t total_bytes = 0, free_bytes = 0;
            if (cuda_.cuDeviceTotalMem) cuda_.cuDeviceTotalMem(&total_bytes, cu_dev);
            if (cuda_.cuMemGetInfo) cuda_.cuMemGetInfo(&free_bytes, &total_bytes);

            auto dev = std::make_unique<GpuDevice>();
            dev->global_index = static_cast<int>(devices_.size());
            dev->backend_index = i;
            dev->kind = BackendKind::Cuda;
            dev->backend_label = "CUDA/cuBLAS";
            dev->name = trim_str(nbuf);
            if (dev->name.empty()) dev->name = "NVIDIA CUDA GPU #" + std::to_string(i);
            dev->vendor = "NVIDIA";
            dev->compute_units = mp_count > 0 ? static_cast<uint32_t>(mp_count) : 16U;
            dev->vram_total_mb = total_bytes / (1024ULL * 1024ULL);
            dev->vram_free_mb = free_bytes / (1024ULL * 1024ULL);
            dev->perf_score = std::max(8.0, static_cast<double>(dev->compute_units) * (sm_major >= 8 ? 2.0 : 1.5));
            dev->cu_dev = cu_dev;
            dev->cu_ctx = ctx;
            dev->cublas_handle = bh;

            std::string dedup_k = normalize_gpu_name_key(dev->name) + "|" + std::to_string(dev->vram_total_mb / 64ULL);
            seen_budget[dedup_k] += 1;
            devices_.push_back(std::move(dev));
        }
    }

    void init_hip(std::unordered_map<std::string, int>& seen_budget) {
        for (const auto& name : candidate_hip_libs()) {
            if ((hip_.lib_hip = open_dyn_lib(name.c_str())) != nullptr) break;
        }
        if (!hip_.lib_hip) return;
        hip_lib_detected_ = true;

        for (const auto& name : candidate_rocblas_libs()) {
            if ((hip_.lib_rocblas = open_dyn_lib(name.c_str())) != nullptr) break;
        }
        if (!hip_.lib_rocblas) return;

        hip_.hipGetDeviceCount = load_dyn_sym<decltype(hip_.hipGetDeviceCount)>(hip_.lib_hip, "hipGetDeviceCount");
        hip_.hipSetDevice = load_dyn_sym<decltype(hip_.hipSetDevice)>(hip_.lib_hip, "hipSetDevice");
        hip_.hipDeviceGetName = load_dyn_sym<decltype(hip_.hipDeviceGetName)>(hip_.lib_hip, "hipDeviceGetName");
        hip_.hipDeviceGetAttribute = load_dyn_sym<decltype(hip_.hipDeviceGetAttribute)>(hip_.lib_hip, "hipDeviceGetAttribute");
        hip_.hipMemGetInfo = load_dyn_sym<decltype(hip_.hipMemGetInfo)>(hip_.lib_hip, "hipMemGetInfo");
        hip_.hipMalloc = load_dyn_sym<decltype(hip_.hipMalloc)>(hip_.lib_hip, "hipMalloc");
        hip_.hipFree = load_dyn_sym<decltype(hip_.hipFree)>(hip_.lib_hip, "hipFree");
        hip_.hipMemcpy = load_dyn_sym<decltype(hip_.hipMemcpy)>(hip_.lib_hip, "hipMemcpy");
        hip_.hipDeviceSynchronize = load_dyn_sym<decltype(hip_.hipDeviceSynchronize)>(hip_.lib_hip, "hipDeviceSynchronize");
        hip_.rocblas_create_handle = load_dyn_sym<decltype(hip_.rocblas_create_handle)>(hip_.lib_rocblas, "rocblas_create_handle");
        hip_.rocblas_sgemm = load_dyn_sym<decltype(hip_.rocblas_sgemm)>(hip_.lib_rocblas, "rocblas_sgemm");

        if (!hip_.hipGetDeviceCount || !hip_.hipSetDevice || !hip_.hipMalloc ||
            !hip_.hipFree || !hip_.hipMemcpy || !hip_.rocblas_create_handle || !hip_.rocblas_sgemm) {
            return;
        }
        int count = 0;
        if (hip_.hipGetDeviceCount(&count) != 0 || count <= 0) return;

        hip_.ok = true;
        for (int i = 0; i < count; ++i) {
            if (hip_.hipSetDevice(i) != 0) continue;
            void* bh = nullptr;
            if (hip_.rocblas_create_handle(&bh) != 0 || !bh) continue;

            char nbuf[256] = {};
            if (hip_.hipDeviceGetName) hip_.hipDeviceGetName(nbuf, sizeof(nbuf) - 1, i);
            int cu = 0;
            if (hip_.hipDeviceGetAttribute) hip_.hipDeviceGetAttribute(&cu, 16, i);
            size_t free_bytes = 0, total_bytes = 0;
            if (hip_.hipMemGetInfo) hip_.hipMemGetInfo(&free_bytes, &total_bytes);

            std::string gname = trim_str(nbuf);
            if (gname.empty()) gname = "AMD Radeon HIP GPU #" + std::to_string(i);
            uint64_t tot_mb = total_bytes / (1024ULL * 1024ULL);
            std::string dedup_k = normalize_gpu_name_key(gname) + "|" + std::to_string(tot_mb / 64ULL);
            auto it = seen_budget.find(dedup_k);
            if (it != seen_budget.end() && it->second > 0) {
                it->second -= 1;
                continue;
            }

            auto dev = std::make_unique<GpuDevice>();
            dev->global_index = static_cast<int>(devices_.size());
            dev->backend_index = i;
            dev->kind = BackendKind::Hip;
            dev->backend_label = "ROCm/HIP";
            dev->name = std::move(gname);
            dev->vendor = "AMD";
            dev->compute_units = cu > 0 ? static_cast<uint32_t>(cu) : 16U;
            dev->vram_total_mb = tot_mb;
            dev->vram_free_mb = free_bytes / (1024ULL * 1024ULL);
            dev->perf_score = std::max(6.0, static_cast<double>(dev->compute_units) * 1.4);
            dev->cublas_handle = bh;
            seen_budget[dedup_k] += 1;
            devices_.push_back(std::move(dev));
        }
    }

    static std::string build_opencl_sgemm_src(size_t ts) {
        std::ostringstream ss;
        ss << "#define TS " << ts << "\n"
           << R"CL(
__kernel void lityx_sgemm_nn(
    __global const float* A, __global const float* B, __global float* C,
    const uint M, const uint N, const uint K, const float beta)
{
    __local float Asub[TS][TS + 1];
    __local float Bsub[TS][TS + 1];
    const uint col = get_group_id(0) * TS + get_local_id(0);
    const uint row = get_group_id(1) * TS + get_local_id(1);
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    float acc = 0.0f;
    const uint num_tiles = (K + TS - 1U) / TS;
    for (uint t = 0; t < num_tiles; ++t) {
        const uint ak = t * TS + lx;
        const uint bk = t * TS + ly;
        Asub[ly][lx] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bsub[ly][lx] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TS; ++k) {
            acc = fma(Asub[ly][k], Bsub[k][lx], acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        const uint idx = row * N + col;
        C[idx] = (beta != 0.0f) ? (acc + beta * C[idx]) : acc;
    }
}

__kernel void lityx_sgemm_nt(
    __global const float* A, __global const float* B, __global float* C,
    const uint M, const uint N, const uint K, const float beta)
{
    __local float Asub[TS][TS + 1];
    __local float Bsub[TS][TS + 1];
    const uint col = get_group_id(0) * TS + get_local_id(0);
    const uint row = get_group_id(1) * TS + get_local_id(1);
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    float acc = 0.0f;
    const uint num_tiles = (K + TS - 1U) / TS;
    for (uint t = 0; t < num_tiles; ++t) {
        const uint k_base = t * TS;
        const uint ak = k_base + lx;
        Asub[ly][lx] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        // Load coalesced along B[col_tile, k_base + lx] stored transposed in Bsub
        const uint b_row_col = get_group_id(0) * TS + ly;
        const uint b_col_k = k_base + lx;
        Bsub[lx][ly] = (b_row_col < N && b_col_k < K) ? B[b_row_col * K + b_col_k] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TS; ++k) {
            acc = fma(Asub[ly][k], Bsub[k][lx], acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        const uint idx = row * N + col;
        C[idx] = (beta != 0.0f) ? (acc + beta * C[idx]) : acc;
    }
}

__kernel void lityx_sgemm_tn(
    __global const float* A, __global const float* B, __global float* C,
    const uint M, const uint N, const uint K, const float beta)
{
    __local float Asub[TS][TS + 1];
    __local float Bsub[TS][TS + 1];
    const uint col = get_group_id(0) * TS + get_local_id(0);
    const uint row = get_group_id(1) * TS + get_local_id(1);
    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    float acc = 0.0f;
    const uint num_tiles = (K + TS - 1U) / TS;
    for (uint t = 0; t < num_tiles; ++t) {
        const uint k_base = t * TS;
        const uint a_row_k = k_base + ly;
        const uint a_col_m = get_group_id(1) * TS + lx;
        Asub[lx][ly] = (a_row_k < K && a_col_m < M) ? A[a_row_k * M + a_col_m] : 0.0f;
        const uint bk = k_base + ly;
        Bsub[ly][lx] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < TS; ++k) {
            acc = fma(Asub[ly][k], Bsub[k][lx], acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        const uint idx = row * N + col;
        C[idx] = (beta != 0.0f) ? (acc + beta * C[idx]) : acc;
    }
}
)CL";
        return ss.str();
    }

    void init_opencl(std::unordered_map<std::string, int> seen_budget) {
        for (const auto& name : candidate_opencl_libs()) {
            if ((cl_.lib_cl = open_dyn_lib(name.c_str())) != nullptr) break;
        }
        if (!cl_.lib_cl) return;
        opencl_lib_detected_ = true;

        cl_.clGetPlatformIDs = load_dyn_sym<decltype(cl_.clGetPlatformIDs)>(cl_.lib_cl, "clGetPlatformIDs");
        cl_.clGetDeviceIDs = load_dyn_sym<decltype(cl_.clGetDeviceIDs)>(cl_.lib_cl, "clGetDeviceIDs");
        cl_.clGetDeviceInfo = load_dyn_sym<decltype(cl_.clGetDeviceInfo)>(cl_.lib_cl, "clGetDeviceInfo");
        cl_.clCreateContext = load_dyn_sym<decltype(cl_.clCreateContext)>(cl_.lib_cl, "clCreateContext");
        cl_.clCreateCommandQueue = load_dyn_sym<decltype(cl_.clCreateCommandQueue)>(cl_.lib_cl, "clCreateCommandQueue");
        cl_.clCreateBuffer = load_dyn_sym<decltype(cl_.clCreateBuffer)>(cl_.lib_cl, "clCreateBuffer");
        cl_.clReleaseMemObject = load_dyn_sym<decltype(cl_.clReleaseMemObject)>(cl_.lib_cl, "clReleaseMemObject");
        cl_.clEnqueueWriteBuffer = load_dyn_sym<decltype(cl_.clEnqueueWriteBuffer)>(cl_.lib_cl, "clEnqueueWriteBuffer");
        cl_.clEnqueueReadBuffer = load_dyn_sym<decltype(cl_.clEnqueueReadBuffer)>(cl_.lib_cl, "clEnqueueReadBuffer");
        cl_.clCreateProgramWithSource = load_dyn_sym<decltype(cl_.clCreateProgramWithSource)>(cl_.lib_cl, "clCreateProgramWithSource");
        cl_.clBuildProgram = load_dyn_sym<decltype(cl_.clBuildProgram)>(cl_.lib_cl, "clBuildProgram");
        cl_.clCreateKernel = load_dyn_sym<decltype(cl_.clCreateKernel)>(cl_.lib_cl, "clCreateKernel");
        cl_.clSetKernelArg = load_dyn_sym<decltype(cl_.clSetKernelArg)>(cl_.lib_cl, "clSetKernelArg");
        cl_.clEnqueueNDRangeKernel = load_dyn_sym<decltype(cl_.clEnqueueNDRangeKernel)>(cl_.lib_cl, "clEnqueueNDRangeKernel");
        cl_.clFinish = load_dyn_sym<decltype(cl_.clFinish)>(cl_.lib_cl, "clFinish");
        cl_.clReleaseContext = load_dyn_sym<decltype(cl_.clReleaseContext)>(cl_.lib_cl, "clReleaseContext");
        cl_.clReleaseCommandQueue = load_dyn_sym<decltype(cl_.clReleaseCommandQueue)>(cl_.lib_cl, "clReleaseCommandQueue");
        cl_.clReleaseProgram = load_dyn_sym<decltype(cl_.clReleaseProgram)>(cl_.lib_cl, "clReleaseProgram");
        cl_.clReleaseKernel = load_dyn_sym<decltype(cl_.clReleaseKernel)>(cl_.lib_cl, "clReleaseKernel");

        if (!cl_.clGetPlatformIDs || !cl_.clGetDeviceIDs || !cl_.clGetDeviceInfo ||
            !cl_.clCreateContext || !cl_.clCreateCommandQueue || !cl_.clCreateBuffer ||
            !cl_.clReleaseMemObject || !cl_.clEnqueueWriteBuffer || !cl_.clEnqueueReadBuffer ||
            !cl_.clCreateProgramWithSource || !cl_.clBuildProgram || !cl_.clCreateKernel ||
            !cl_.clSetKernelArg || !cl_.clEnqueueNDRangeKernel) {
            return;
        }

        uint32_t num_platforms = 0;
        if (cl_.clGetPlatformIDs(0, nullptr, &num_platforms) != 0 || num_platforms == 0) return;
        std::vector<void*> platforms(num_platforms);
        if (cl_.clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != 0) return;

        int cl_idx = 0;
        cl_.ok = true;
        for (void* plat : platforms) {
            uint32_t num_devs = 0;
            // CL_DEVICE_TYPE_GPU = 4
            if (cl_.clGetDeviceIDs(plat, 4ULL, 0, nullptr, &num_devs) != 0 || num_devs == 0) continue;
            std::vector<void*> devs(num_devs);
            if (cl_.clGetDeviceIDs(plat, 4ULL, num_devs, devs.data(), nullptr) != 0) continue;

            for (void* cld : devs) {
                char nbuf[256] = {};
                char vbuf[128] = {};
                uint32_t cus = 0;
                uint64_t gmem = 0;
                size_t max_wg = 256;
                cl_.clGetDeviceInfo(cld, 0x102B, sizeof(nbuf) - 1, nbuf, nullptr); // CL_DEVICE_NAME
                cl_.clGetDeviceInfo(cld, 0x102C, sizeof(vbuf) - 1, vbuf, nullptr); // CL_DEVICE_VENDOR
                cl_.clGetDeviceInfo(cld, 0x1002, sizeof(cus), &cus, nullptr);      // CL_DEVICE_MAX_COMPUTE_UNITS
                cl_.clGetDeviceInfo(cld, 0x101F, sizeof(gmem), &gmem, nullptr);    // CL_DEVICE_GLOBAL_MEM_SIZE
                cl_.clGetDeviceInfo(cld, 0x1004, sizeof(max_wg), &max_wg, nullptr);// CL_DEVICE_MAX_WORK_GROUP_SIZE

                std::string gname = trim_str(nbuf);
                if (gname.empty()) gname = "OpenCL GPU #" + std::to_string(cl_idx);
                uint64_t tot_mb = gmem / (1024ULL * 1024ULL);
                std::string dedup_k = normalize_gpu_name_key(gname) + "|" + std::to_string(tot_mb / 64ULL);
                auto it = seen_budget.find(dedup_k);
                if (it != seen_budget.end() && it->second > 0) {
                    it->second -= 1;
                    ++cl_idx;
                    continue;
                }

                auto release_cl = [&](void* k1, void* k2, void* k3, void* pr, void* qu, void* cx) {
                    if (k1 && cl_.clReleaseKernel) cl_.clReleaseKernel(k1);
                    if (k2 && cl_.clReleaseKernel) cl_.clReleaseKernel(k2);
                    if (k3 && cl_.clReleaseKernel) cl_.clReleaseKernel(k3);
                    if (pr && cl_.clReleaseProgram) cl_.clReleaseProgram(pr);
                    if (qu && cl_.clReleaseCommandQueue) cl_.clReleaseCommandQueue(qu);
                    if (cx && cl_.clReleaseContext) cl_.clReleaseContext(cx);
                };

                int err = 0;
                void* ctx = cl_.clCreateContext(nullptr, 1, &cld, nullptr, nullptr, &err);
                if (!ctx || err != 0) {
                    release_cl(nullptr, nullptr, nullptr, nullptr, nullptr, ctx);
                    ++cl_idx;
                    continue;
                }
                void* q = cl_.clCreateCommandQueue(ctx, cld, 0, &err);
                if (!q || err != 0) {
                    release_cl(nullptr, nullptr, nullptr, nullptr, q, ctx);
                    ++cl_idx;
                    continue;
                }

                const size_t ts = (max_wg >= 256) ? 16 : ((max_wg >= 64) ? 8 : 4);
                std::string src = build_opencl_sgemm_src(ts);
                const char* src_ptr = src.c_str();
                const size_t src_len = src.size();
                void* prog = cl_.clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
                if (!prog || err != 0) {
                    release_cl(nullptr, nullptr, nullptr, prog, q, ctx);
                    ++cl_idx;
                    continue;
                }
                if (cl_.clBuildProgram(prog, 1, &cld, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr) != 0) {
                    if (cl_.clBuildProgram(prog, 1, &cld, "", nullptr, nullptr) != 0) {
                        release_cl(nullptr, nullptr, nullptr, prog, q, ctx);
                        ++cl_idx;
                        continue;
                    }
                }
                void* k_nn = cl_.clCreateKernel(prog, "lityx_sgemm_nn", &err);
                void* k_nt = cl_.clCreateKernel(prog, "lityx_sgemm_nt", &err);
                void* k_tn = cl_.clCreateKernel(prog, "lityx_sgemm_tn", &err);
                if (!k_nn || !k_nt || !k_tn) {
                    release_cl(k_nn, k_nt, k_tn, prog, q, ctx);
                    ++cl_idx;
                    continue;
                }

                auto dev = std::make_unique<GpuDevice>();
                dev->global_index = static_cast<int>(devices_.size());
                dev->backend_index = cl_idx++;
                dev->kind = BackendKind::OpenCL;
                dev->backend_label = "OpenCL";
                dev->name = std::move(gname);
                std::string vstr = trim_str(vbuf);
                if (vstr.find("Advanced Micro Devices") != std::string::npos || vstr.find("AMD") != std::string::npos) vstr = "AMD";
                else if (vstr.find("NVIDIA") != std::string::npos) vstr = "NVIDIA";
                else if (vstr.find("Intel") != std::string::npos) vstr = "Intel";
                else if (vstr.find("Apple") != std::string::npos) vstr = "Apple";
                dev->vendor = vstr.empty() ? "GPU" : vstr;
                dev->compute_units = cus > 0 ? cus : 8U;
                dev->vram_total_mb = tot_mb;
                dev->vram_free_mb = tot_mb;
                dev->perf_score = std::max(3.5, static_cast<double>(dev->compute_units) * 0.75);
                dev->cl_dev = cld;
                dev->cl_ctx = ctx;
                dev->cl_queue = q;
                dev->cl_prog = prog;
                dev->cl_ker_nn = k_nn;
                dev->cl_ker_nt = k_nt;
                dev->cl_ker_tn = k_tn;
                dev->cl_tile = ts;
                devices_.push_back(std::move(dev));
            }
        }
    }

    void init_resident_probe_backends(std::unordered_map<std::string, int>& seen_budget) {
#if !defined(_WIN32)
        auto is_safe_abs = [](const std::string& p) -> bool {
            return !p.empty() && p[0] == '/' && p.find("..") == std::string::npos;
        };
        auto find_lib = [&](const char* fname) -> void* {
            std::vector<std::string> cands;
            if (const char* er = std::getenv("LITYX_EXT_ROOT")) {
                if (*er) {
                    std::string p = std::string(er) + "/" + fname;
                    if (is_safe_abs(p)) cands.push_back(std::move(p));
                }
            }
            cands.push_back(std::string("/opt/lityx/") + fname);
            if (const char* hm = std::getenv("HOME")) {
                if (*hm) {
                    std::string p = std::string(hm) + "/.lityx/bin/" + fname;
                    if (is_safe_abs(p)) cands.push_back(std::move(p));
                }
            }
            for (const auto& p : cands) {
                void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
            return nullptr;
        };
        using ProbeFn = int (*)(char*, size_t, uint64_t*);
#if defined(__APPLE__)
        if (void* mh = find_lib("liblityx_metal.dylib")) {
            metal_lib_detected_ = true;
            auto count_fn = reinterpret_cast<int (*)()>(dlsym(mh, "lx_gpu_device_count"));
            auto info_fn = reinterpret_cast<ProbeFn>(dlsym(mh, "lx_gpu_device_name_vram"));
            int cnt = count_fn ? count_fn() : 1;
            if (cnt > 0) {
                for (int i = 0; i < cnt; ++i) {
                    char nbuf[128] = "Apple Silicon GPU";
                    uint64_t vram_mb = 0;
                    if (info_fn) info_fn(nbuf, sizeof(nbuf), &vram_mb);
                    std::string gname = trim_str(nbuf);
                    if (gname.empty()) gname = "Apple Silicon GPU";
                    if (seen_budget[gname] > 0) continue;
                    seen_budget[gname]++;
                    auto dev = std::make_unique<GpuDevice>();
                    dev->global_index = static_cast<int>(devices_.size());
                    dev->backend_index = i;
                    dev->kind = BackendKind::Metal;
                    dev->backend_label = "Metal/MPS";
                    dev->name = std::move(gname);
                    dev->vendor = "Apple";
                    dev->compute_units = 16;
                    dev->vram_total_mb = vram_mb;
                    dev->vram_free_mb = vram_mb;
                    dev->perf_score = std::max(8.0, static_cast<double>(vram_mb) / 1024.0);
                    devices_.push_back(std::move(dev));
                }
            }
            dlclose(mh);
        }
#endif
        if (void* sh = find_lib("liblityx_sycl.so")) {
            sycl_lib_detected_ = true;
            auto count_fn = reinterpret_cast<int (*)()>(dlsym(sh, "lx_gpu_device_count"));
            auto info_fn = reinterpret_cast<ProbeFn>(dlsym(sh, "lx_gpu_device_name_vram"));
            int cnt = count_fn ? count_fn() : 0;
            if (cnt > 0) {
                for (int i = 0; i < cnt; ++i) {
                    char nbuf[128] = "Intel oneAPI GPU";
                    uint64_t vram_mb = 0;
                    if (info_fn) info_fn(nbuf, sizeof(nbuf), &vram_mb);
                    std::string gname = trim_str(nbuf);
                    if (gname.empty()) gname = "Intel oneAPI GPU";
                    if (seen_budget[gname] > 0) continue;
                    seen_budget[gname]++;
                    auto dev = std::make_unique<GpuDevice>();
                    dev->global_index = static_cast<int>(devices_.size());
                    dev->backend_index = i;
                    dev->kind = BackendKind::Sycl;
                    dev->backend_label = "SYCL/oneMKL";
                    dev->name = std::move(gname);
                    dev->vendor = (dev->name.find("AMD") != std::string::npos) ? "AMD" :
                                  (dev->name.find("NVIDIA") != std::string::npos) ? "NVIDIA" : "Intel";
                    dev->compute_units = 16;
                    dev->vram_total_mb = vram_mb;
                    dev->vram_free_mb = vram_mb;
                    dev->perf_score = std::max(7.0, static_cast<double>(vram_mb) / 1024.0);
                    devices_.push_back(std::move(dev));
                }
            }
            dlclose(sh);
        }
#else
        (void)seen_budget;
#endif
    }

    void init() {
        std::unordered_map<std::string, int> seen_budget;
        init_cuda(seen_budget);
        init_hip(seen_budget);
        init_resident_probe_backends(seen_budget);
        init_opencl(seen_budget);

        if (devices_.empty()) {
            summary_backend_ = "None";
            return;
        }
        std::set<std::string> bset;
        for (const auto& d : devices_) bset.insert(d->backend_label);
        summary_backend_.clear();
        for (const auto& b : bset) {
            if (!summary_backend_.empty()) summary_backend_ += " + ";
            summary_backend_ += b;
        }
    }
};

struct ActiveEngineGpuContext {
    uint64_t engine_uid = 0;
    const std::atomic<uint64_t>* weights_version = nullptr;
    GpuCluster::GpuDevice* device = nullptr;
};

static thread_local ActiveEngineGpuContext g_tls_gpu_ctx{};

static std::atomic<uint64_t> g_next_engine_uid{1};

// ============================================================================
// Optional Resident Multi-Vendor GPU Trainer (CUDA, ROCm/HIP, Metal/MPS, SYCL)
// Loaded dynamically via dlopen:
//   - NVIDIA CUDA/cuBLAS  : liblityx_cuda.so
//   - AMD ROCm/HIP/rocBLAS: liblityx_rocm.so
//   - Apple Silicon Metal : liblityx_metal.dylib
//   - Intel oneAPI/SYCL   : liblityx_sycl.so
// Keeps weights, activations, attention, norms, CE+Z-loss, and AdamW+EMA in VRAM.
// ============================================================================
struct CudaResidentApi {
    void* (*create)(int n_gpus, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
                    float norm_eps, int use_ema, const float* rope_cos, const float* rope_sin) = nullptr;
    void (*destroy)(void* handle) = nullptr;
    int (*upload_tensor)(void* handle, int idx, const float* src, size_t n) = nullptr;
    int (*download_tensor)(void* handle, int idx, float* dst, size_t n, int from_ema) = nullptr;
    int (*train_step)(void* handle, int cur_bs, int T_stride,
                      const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
                      float label_smoothing, float dropout, uint64_t drop_seed,
                      float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
                      float lr, float wd, float eps, int use_ema, float ema_decay,
                      double* out_loss, float* out_grad_norm) = nullptr;
    int (*eval_loss)(void* handle, int n_seqs, int T_stride,
                     const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
                     float label_smoothing, int use_ema_weights, double* out_loss) = nullptr;
    int (*is_amp)(void* handle) = nullptr;
    const char* backend_name = "CUDA";
    void* lib = nullptr;
    bool ok = false;
};

static const CudaResidentApi* load_gpu_resident_api_for(const std::string& gpu_backend) {
#if defined(_WIN32)
    (void)gpu_backend;
    return nullptr;
#else
    auto load_one = [](const char* lib_name, const char* sym_prefix, const char* bname) -> CudaResidentApi {
        CudaResidentApi api;
        api.backend_name = bname;
        auto is_safe_abs_path = [](const std::string& p) -> bool {
            if (p.empty() || p[0] != '/') return false;
            if (p.find("..") != std::string::npos) return false;
            return true;
        };
        std::vector<std::string> candidates;
        if (const char* er = std::getenv("LITYX_EXT_ROOT")) {
            if (*er) {
                std::string p = std::string(er) + "/" + lib_name;
                if (is_safe_abs_path(p)) candidates.push_back(std::move(p));
            }
        }
        candidates.push_back(std::string("/opt/lityx/") + lib_name);
        if (const char* hm = std::getenv("HOME")) {
            if (*hm) {
                std::string p = std::string(hm) + "/.lityx/bin/" + lib_name;
                if (is_safe_abs_path(p)) candidates.push_back(std::move(p));
            }
        }
        auto resolve_sym = [&](void* h, const char* suffix) -> void* {
            std::string u_name = std::string("lx_gpu_") + suffix;
            if (void* p = dlsym(h, u_name.c_str())) return p;
            std::string legacy_name = std::string(sym_prefix) + suffix;
            return dlsym(h, legacy_name.c_str());
        };
        for (const auto& path : candidates) {
            void* h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            api.create = reinterpret_cast<decltype(api.create)>(resolve_sym(h, "create"));
            api.destroy = reinterpret_cast<decltype(api.destroy)>(resolve_sym(h, "destroy"));
            api.upload_tensor = reinterpret_cast<decltype(api.upload_tensor)>(resolve_sym(h, "upload_tensor"));
            api.download_tensor = reinterpret_cast<decltype(api.download_tensor)>(resolve_sym(h, "download_tensor"));
            api.train_step = reinterpret_cast<decltype(api.train_step)>(resolve_sym(h, "train_step"));
            api.eval_loss = reinterpret_cast<decltype(api.eval_loss)>(resolve_sym(h, "eval_loss"));
            api.is_amp = reinterpret_cast<decltype(api.is_amp)>(resolve_sym(h, "is_amp"));
            if (api.create && api.destroy && api.upload_tensor && api.download_tensor && api.train_step && api.eval_loss) {
                api.lib = h;
                api.ok = true;
                break;
            }
            dlclose(h);
        }
        return api;
    };

    static CudaResidentApi s_cuda, s_rocm, s_metal, s_sycl;
    static std::once_flag f_cuda, f_rocm, f_metal, f_sycl;
    if (gpu_backend.find("CUDA") != std::string::npos) {
        std::call_once(f_cuda, [&]() { s_cuda = load_one("liblityx_cuda.so", "lx_cuda_", "CUDA"); });
        if (s_cuda.ok) return &s_cuda;
    }
    if (gpu_backend.find("ROCm") != std::string::npos || gpu_backend.find("HIP") != std::string::npos) {
        std::call_once(f_rocm, [&]() { s_rocm = load_one("liblityx_rocm.so", "lx_rocm_", "ROCm/HIP"); });
        if (s_rocm.ok) return &s_rocm;
    }
#if defined(__APPLE__)
    if (gpu_backend.find("Metal") != std::string::npos || gpu_backend.find("Apple") != std::string::npos) {
        std::call_once(f_metal, [&]() { s_metal = load_one("liblityx_metal.dylib", "lx_metal_", "Metal/MPS"); });
        if (s_metal.ok) return &s_metal;
    }
#endif
    if (gpu_backend.find("SYCL") != std::string::npos || gpu_backend.find("oneMKL") != std::string::npos ||
        gpu_backend.find("OpenCL") != std::string::npos) {
        std::call_once(f_sycl, [&]() { s_sycl = load_one("liblityx_sycl.so", "lx_sycl_", "SYCL/oneMKL"); });
        if (s_sycl.ok) return &s_sycl;
    }
    return nullptr;
#endif
}

static int choose_cuda_micro_bs(const HardwareProfile& hw, uint64_t params, uint32_t max_T, uint32_t V, uint32_t D, uint32_t F, uint32_t L, uint32_t H = 4) {
    uint64_t min_free_mb = 0;
    for (const auto& g : hw.gpus) {
        uint64_t f = g.vram_free_mb > 0 ? g.vram_free_mb : g.vram_total_mb;
        if (f > 0 && (min_free_mb == 0 || f < min_free_mb)) min_free_mb = f;
    }
    if (min_free_mb == 0) min_free_mb = 4096ULL;
    const uint64_t budget_bytes = (min_free_mb * 1024ULL * 1024ULL * 60ULL) / 100ULL;
    const uint64_t max_dim = std::max<uint64_t>(D, std::max<uint64_t>(F, V));
    // W+G+M+V+EMA+peer (f32) + cached d_W_half (f16) + AMP weight scratch + rms partials
    const uint64_t model_bytes = params * (4ULL * 6ULL + 2ULL)
                               + max_dim * static_cast<uint64_t>(D) * 2ULL
                               + 32ULL * static_cast<uint64_t>(D) * 4ULL;
    if (budget_bytes <= model_bytes) return 1;
    const uint64_t rem = budget_bytes - model_bytes;
    // Account for all per-token activations including 15*D scratch tensors + 2*H attention lse/rdot
    const uint64_t per_tok_bytes = (static_cast<uint64_t>(L) * (9ULL * D + 5ULL * F) + 2ULL * V + 15ULL * D + 3ULL * F + 2ULL * H) * 4ULL
                                 + (max_dim + std::max<uint64_t>(D, F)) * 2ULL; // AMP FP16 activation scratch
    const uint64_t per_seq_bytes = std::max<uint64_t>(1ULL, static_cast<uint64_t>(max_T) * per_tok_bytes);
    uint64_t fit = rem / per_seq_bytes;
    if (fit < 1) fit = 1;
    const uint64_t cap = (params <= 4000000ULL && min_free_mb >= 10000ULL) ? 128ULL : 64ULL;
    if (fit > cap) fit = cap;
    return static_cast<int>(fit);
}

// ============================================================================
// Runtime Handle Registry (shared_ptr + Exception-Safe Helpers for extern "C")
// ============================================================================
using EnginePtr = std::shared_ptr<LityxNeuralEngine>;
struct ManagedEngine {
    std::mutex mu;
    EnginePtr engine;
    explicit ManagedEngine(EnginePtr e) : engine(std::move(e)) {}
};
using ManagedEnginePtr = std::shared_ptr<ManagedEngine>;
std::mutex g_ai_registry_mu;
uint64_t g_next_ai_id = 1;
std::unordered_map<uint64_t, ManagedEnginePtr> g_ai_models;

ManagedEnginePtr find_managed_engine(uint64_t id) {
    std::lock_guard<std::mutex> lock(g_ai_registry_mu);
    auto it = g_ai_models.find(id);
    return (it == g_ai_models.end()) ? nullptr : it->second;
}

std::mutex g_default_trainer_mu;
ManagedEnginePtr g_default_trainer;

ManagedEnginePtr get_default_trainer_managed() {
    std::lock_guard<std::mutex> lock(g_default_trainer_mu);
    if (!g_default_trainer) {
        g_default_trainer = std::make_shared<ManagedEngine>(
            std::make_shared<LityxNeuralEngine>("lityx-trainer", "auto"));
    }
    return g_default_trainer;
}

LityxStrSlice make_c_slice(const std::string& s) {
    if (s.empty()) return {nullptr, 0};
    auto* buf = static_cast<uint8_t*>(std::malloc(s.size() + 1));
    if (!buf) return {nullptr, 0};
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    return {buf, s.size()};
}

std::string c_bytes_to_str(const uint8_t* ptr, size_t len) {
    if (!ptr || len == 0) return {};
    return std::string(reinterpret_cast<const char*>(ptr), len);
}

} // namespace

// ============================================================================
// ThreadPool
// ============================================================================
static thread_local ThreadPool* g_current_thread_pool = nullptr;

ThreadPool::ThreadPool(uint32_t num_threads) {
    uint32_t n = num_threads > 1 ? (num_threads - 1) : 0;
    workers_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const size_t worker_id = static_cast<size_t>(i) + 1;
        workers_.emplace_back([this, worker_id]() {
            uint64_t local_gen = 0;
            g_current_thread_pool = this;
            while (true) {
                const std::function<void(size_t, size_t, size_t)>* fn = nullptr;
                const std::function<void(size_t, size_t)>* tfn = nullptr;
                size_t total = 0;
                bool per_thread = false;
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    cv_work_.wait(lock, [&]() { return stop_ || generation_ != local_gen; });
                    if (stop_) return;
                    local_gen = generation_;
                    per_thread = per_thread_mode_;
                    fn = active_fn_;
                    tfn = active_thread_fn_;
                    total = total_items_;
                }

                std::exception_ptr local_exc;
                try {
                    const size_t nthreads = workers_.size() + 1;
                    if (per_thread) {
                        if (tfn) (*tfn)(worker_id, nthreads);
                    } else {
                        const size_t chunk = std::max<size_t>(1, (total + nthreads * 3 - 1) / (nthreads * 3));
                        while (true) {
                            size_t begin = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
                            if (begin >= total) break;
                            size_t end = std::min(total, begin + chunk);
                            (*fn)(worker_id, begin, end);
                        }
                    }
                } catch (...) {
                    local_exc = std::current_exception();
                }

                {
                    std::lock_guard<std::mutex> lock(mu_);
                    if (local_exc && !worker_exc_) worker_exc_ = local_exc;
                    if (--active_workers_ == 0) {
                        cv_done_.notify_one();
                    }
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::parallel_for_indexed(size_t total, const std::function<void(size_t, size_t, size_t)>& fn) {
    if (total == 0) return;
    // Run inline when single-threaded or called nested from within this pool (avoids deadlock)
    if (workers_.empty() || total <= 1 || g_current_thread_pool == this) {
        fn(0, 0, total);
        return;
    }
    std::lock_guard<std::mutex> submit_lock(submit_mu_);
    {
        std::lock_guard<std::mutex> lock(mu_);
        per_thread_mode_ = false;
        active_thread_fn_ = nullptr;
        active_fn_ = &fn;
        total_items_ = total;
        worker_exc_ = nullptr;
        next_idx_.store(0, std::memory_order_relaxed);
        active_workers_ = workers_.size();
        ++generation_;
    }
    cv_work_.notify_all();

    std::exception_ptr main_exc;
    try {
        struct ScopedCurrentPool {
            ThreadPool* prev;
            explicit ScopedCurrentPool(ThreadPool* p) : prev(g_current_thread_pool) {
                g_current_thread_pool = p;
            }
            ~ScopedCurrentPool() { g_current_thread_pool = prev; }
        } scope(this);
        const size_t nthreads = workers_.size() + 1;
        const size_t chunk = std::max<size_t>(1, (total + nthreads * 3 - 1) / (nthreads * 3));
        while (true) {
            size_t begin = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= total) break;
            size_t end = std::min(total, begin + chunk);
            fn(0, begin, end);
        }
    } catch (...) {
        main_exc = std::current_exception();
    }

    std::exception_ptr rethrow_exc;
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
        rethrow_exc = main_exc ? main_exc : worker_exc_;
        worker_exc_ = nullptr;
        active_fn_ = nullptr;
    }
    if (rethrow_exc) std::rethrow_exception(rethrow_exc);
}

void ThreadPool::parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn) {
    if (total == 0) return;
    if (workers_.empty() || total <= 1 || g_current_thread_pool == this) {
        fn(0, total);
        return;
    }
    parallel_for_indexed(total, [&](size_t /*worker_id*/, size_t b, size_t e) {
        fn(b, e);
    });
}

void ThreadPool::run_per_thread(const std::function<void(size_t, size_t)>& fn) {
    if (workers_.empty() || g_current_thread_pool == this) {
        fn(0, 1);
        return;
    }
    std::lock_guard<std::mutex> submit_lock(submit_mu_);
    {
        std::lock_guard<std::mutex> lock(mu_);
        per_thread_mode_ = true;
        active_fn_ = nullptr;
        active_thread_fn_ = &fn;
        total_items_ = 0;
        worker_exc_ = nullptr;
        active_workers_ = workers_.size();
        ++generation_;
    }
    cv_work_.notify_all();

    std::exception_ptr main_exc;
    try {
        struct ScopedCurrentPool {
            ThreadPool* prev;
            explicit ScopedCurrentPool(ThreadPool* p) : prev(g_current_thread_pool) {
                g_current_thread_pool = p;
            }
            ~ScopedCurrentPool() { g_current_thread_pool = prev; }
        } scope(this);
        fn(0, workers_.size() + 1);
    } catch (...) {
        main_exc = std::current_exception();
    }

    std::exception_ptr rethrow_exc;
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
        rethrow_exc = main_exc ? main_exc : worker_exc_;
        worker_exc_ = nullptr;
        active_thread_fn_ = nullptr;
    }
    if (rethrow_exc) std::rethrow_exception(rethrow_exc);
}

// ============================================================================
// BpeTokenizer
// ============================================================================
BpeTokenizer::BpeTokenizer() {
    id_to_bytes_.resize(BASE_VOCAB);
    id_to_bytes_[TOK_PAD] = "";
    id_to_bytes_[TOK_BOS] = "";
    id_to_bytes_[TOK_EOS] = "";
    id_to_bytes_[TOK_USER] = "";
    id_to_bytes_[TOK_BOT] = "";
    id_to_bytes_[TOK_SEP] = "";
    for (uint32_t b = 0; b < 256; ++b) {
        id_to_bytes_[BYTE_OFFSET + b] = std::string(1, static_cast<char>(b));
    }
    rebuild_merge_lookup();
}

void BpeTokenizer::rebuild_merge_lookup() {
    merge_lookup_.clear();
    merge_lookup_.reserve(merges_.size());
    for (const auto& m : merges_) {
        uint64_t key = (static_cast<uint64_t>(m.left) << 32) | static_cast<uint64_t>(m.right);
        merge_lookup_.emplace_back(key, m.merged_id);
    }
    std::sort(merge_lookup_.begin(), merge_lookup_.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const size_t vsz = id_to_bytes_.size();
    tok_boundary_ok_.assign(vsz, 0);
    tok_next_pending_.assign(vsz, -1);
    tok_skip_repeat_pen_.assign(vsz, 1);
    tok_is_word_start_.assign(vsz, 0);
    for (size_t id = 0; id < vsz; ++id) {
        if (id < NUM_SPECIAL) {
            tok_boundary_ok_[id] = (id == TOK_EOS) ? 1 : 0;
            tok_next_pending_[id] = (id == TOK_EOS) ? 0 : -1;
            continue;
        }
        const std::string& bytes = id_to_bytes_[id];
        if (bytes.empty()) continue;
        int st = 0;
        bool ok = true;
        for (unsigned char b : bytes) {
            st = utf8_dfa_step(st, static_cast<uint8_t>(b));
            if (st < 0) {
                ok = false;
                break;
            }
        }
        tok_boundary_ok_[id] = ok ? 1 : 0;
        tok_next_pending_[id] = ok ? static_cast<int8_t>(st) : -1;

        const bool is_ws_start = (bytes[0] == ' ' || bytes[0] == '\n');
        tok_is_word_start_[id] = is_ws_start ? 1 : 0;

        // Allow repeat penalty on 2+ letter word-start Turkish/English words ("de", "da", "sen", "çok", "iyi"),
        // while keeping raw non-ASCII continuation bytes, digits, punctuation, and mid-word suffixes exempt.
        bool skip_pen = (id >= (BYTE_OFFSET + 0x80U) && id < BASE_VOCAB);
        if (!skip_pen && !is_ws_start) {
            skip_pen = true;
        }
        if (!skip_pen) {
            size_t alpha_cps = 0;
            bool has_digit = false;
            for (size_t bi = 0; bi < bytes.size();) {
                unsigned char c = static_cast<unsigned char>(bytes[bi]);
                if (c < 0x80U) {
                    if (std::isdigit(c)) has_digit = true;
                    else if (std::isalpha(c)) ++alpha_cps;
                    ++bi;
                } else {
                    size_t step = 1;
                    if (c >= 0xC2U && c <= 0xDFU) step = 2;
                    else if (c >= 0xE0U && c <= 0xEFU) step = 3;
                    else if (c >= 0xF0U && c <= 0xF4U) step = 4;
                    if (bi + step <= bytes.size()) ++alpha_cps;
                    bi += step;
                }
            }
            if (has_digit || alpha_cps < 2) {
                skip_pen = true;
            }
        }
        tok_skip_repeat_pen_[id] = skip_pen ? 1 : 0;
    }
}

bool BpeTokenizer::token_allowed_at_boundary(uint32_t id) const {
    if (id >= tok_boundary_ok_.size()) return false;
    return tok_boundary_ok_[id] != 0;
}

bool BpeTokenizer::token_valid_with_pending(uint32_t id, int utf8_state, int& next_state) const {
    if (id >= id_to_bytes_.size()) return false;
    if (utf8_state <= 0) {
        if (id < tok_boundary_ok_.size() && tok_boundary_ok_[id] != 0) {
            next_state = static_cast<int>(tok_next_pending_[id]);
            return next_state >= 0;
        }
        return false;
    }
    if (utf8_state > 7) return false;
    if (id < NUM_SPECIAL) return false;
    const std::string& bytes = id_to_bytes_[id];
    if (bytes.empty()) return false;
    int st = utf8_state;
    for (unsigned char b : bytes) {
        st = utf8_dfa_step(st, static_cast<uint8_t>(b));
        if (st < 0) return false;
    }
    next_state = st;
    return true;
}

int64_t BpeTokenizer::find_merge(uint32_t a, uint32_t b) const {
    uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    auto it = std::lower_bound(
        merge_lookup_.begin(), merge_lookup_.end(), key,
        [](const auto& entry, uint64_t target) { return entry.first < target; });
    if (it != merge_lookup_.end() && it->first == key) {
        return static_cast<int64_t>(it->second);
    }
    return -1;
}

void BpeTokenizer::train(const std::vector<std::string>& corpus, uint32_t max_vocab_size) {
    id_to_bytes_.resize(BASE_VOCAB);
    merges_.clear();
    if (max_vocab_size <= BASE_VOCAB) {
        rebuild_merge_lookup();
        return;
    }

    // Step 1: Collect all valid multi-byte UTF-8 codepoints (Turkish letters, Unicode symbols, etc.)
    // Pre-merging them as atomic tokens ensures Turkish chars (ı, İ, ö, Ö, ü, Ü, ğ, Ğ, ş, Ş, ç, Ç)
    // are never broken across BPE subword boundaries or suppressed by byte-level penalties.
    std::unordered_map<std::string, uint32_t> mb_freq;
    mb_freq.reserve(512);
    for (const auto& text : corpus) {
        for (size_t i = 0; i < text.size();) {
            unsigned char b0 = static_cast<unsigned char>(text[i]);
            if (b0 < 0x80U) {
                ++i;
                continue;
            }
            size_t need = 0;
            if (b0 >= 0xC2U && b0 <= 0xDFU) need = 2;
            else if (b0 >= 0xE0U && b0 <= 0xEFU) need = 3;
            else if (b0 >= 0xF0U && b0 <= 0xF4U) need = 4;
            if (need > 0 && i + need <= text.size()) {
                bool ok = true;
                for (size_t k = 1; k < need; ++k) {
                    if ((static_cast<unsigned char>(text[i + k]) & 0xC0U) != 0x80U) { ok = false; break; }
                }
                if (ok) {
                    mb_freq[text.substr(i, need)] += 1;
                    i += need;
                    continue;
                }
            }
            ++i;
        }
    }

    static const char* kTurkishUtf8[] = {
        "\xC3\xA7", "\xC3\x87", // ç Ç
        "\xC4\x9F", "\xC4\x9E", // ğ Ğ
        "\xC4\xB1", "\xC4\xB0", // ı İ
        "\xC3\xB6", "\xC3\x96", // ö Ö
        "\xC5\x9F", "\xC5\x9E", // ş Ş
        "\xC3\xBC", "\xC3\x9C", // ü Ü
    };
    const uint32_t total_budget = max_vocab_size - BASE_VOCAB;
    if (total_budget >= 48) {
        for (const char* tr_ch : kTurkishUtf8) {
            auto it = mb_freq.find(tr_ch);
            if (it == mb_freq.end()) mb_freq.emplace(tr_ch, 1U);
            else it->second += 1000U;
        }
    }

    std::vector<std::pair<uint32_t, std::string>> mb_ranked;
    mb_ranked.reserve(mb_freq.size());
    for (const auto& kv : mb_freq) {
        mb_ranked.emplace_back(kv.second, kv.first);
    }
    std::sort(mb_ranked.begin(), mb_ranked.end(),
              [](const auto& a, const auto& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
              });

    const uint32_t utf8_merge_cap = std::min<uint32_t>(
        total_budget,
        max_vocab_size <= 1024U
            ? std::max<uint32_t>(16U, std::min<uint32_t>(24U, (total_budget * 14U) / 100U))
            : std::max<uint32_t>(24U, std::min<uint32_t>(40U, (total_budget * 18U) / 100U)));
    std::unordered_map<uint64_t, uint32_t> pre_pair_to_id;
    std::unordered_map<std::string, uint32_t> utf8_cp_to_id;
    pre_pair_to_id.reserve(256);
    utf8_cp_to_id.reserve(256);

    for (const auto& item : mb_ranked) {
        if (merges_.size() >= utf8_merge_cap || id_to_bytes_.size() >= max_vocab_size) break;
        const std::string& cp_bytes = item.second;
        if (cp_bytes.size() < 2) continue;
        // Skip ultra-rare non-Turkish codepoints so merge budget stays focused on real words/stems
        if (item.first < 3U) {
            bool is_tr = false;
            for (const char* tr_ch : kTurkishUtf8) {
                if (cp_bytes == tr_ch) { is_tr = true; break; }
            }
            if (!is_tr) continue;
        }
        if (merges_.size() + (cp_bytes.size() - 1) > utf8_merge_cap ||
            id_to_bytes_.size() + (cp_bytes.size() - 1) > max_vocab_size) {
            continue;
        }
        uint32_t cur = BYTE_OFFSET + static_cast<uint32_t>(static_cast<unsigned char>(cp_bytes[0]));
        for (size_t k = 1; k < cp_bytes.size(); ++k) {
            uint32_t rhs = BYTE_OFFSET + static_cast<uint32_t>(static_cast<unsigned char>(cp_bytes[k]));
            uint64_t key = (static_cast<uint64_t>(cur) << 32) | static_cast<uint64_t>(rhs);
            auto it = pre_pair_to_id.find(key);
            if (it != pre_pair_to_id.end()) {
                cur = it->second;
            } else {
                uint32_t nid = static_cast<uint32_t>(id_to_bytes_.size());
                id_to_bytes_.push_back(id_to_bytes_[cur] + id_to_bytes_[rhs]);
                merges_.push_back({cur, rhs, nid});
                pre_pair_to_id.emplace(key, nid);
                cur = nid;
            }
        }
        utf8_cp_to_id.emplace(cp_bytes, cur);
    }

    // Step 2: Split corpus into lossless punctuation-aware word chunks (leading space kept with word)
    // Splitting ASCII punctuation ensures "deliği?", "deliği," and "deliği" share the exact same stem token.
    auto is_split_punct = [](unsigned char c) -> bool {
        return c == '?' || c == '!' || c == '.' || c == ',' || c == ';' || c == ':' ||
               c == '(' || c == ')' || c == '[' || c == ']' || c == '"' || c == '\'';
    };
    std::unordered_map<std::string, uint32_t> chunk_freq;
    chunk_freq.reserve(std::min<size_t>(131072, corpus.size() * 4 + 256));
    for (const auto& text : corpus) {
        size_t i = 0;
        while (i < text.size()) {
            size_t start = i;
            unsigned char ch = static_cast<unsigned char>(text[i]);
            if (ch == '\n' || is_split_punct(ch)) {
                ++i;
            } else if (ch == ' ') {
                ++i;
                while (i < text.size()) {
                    unsigned char nc = static_cast<unsigned char>(text[i]);
                    if (nc == ' ' || nc == '\n' || is_split_punct(nc)) break;
                    ++i;
                }
            } else {
                while (i < text.size()) {
                    unsigned char nc = static_cast<unsigned char>(text[i]);
                    if (nc == ' ' || nc == '\n' || is_split_punct(nc)) break;
                    ++i;
                }
            }
            if (i - start >= 2 && i - start <= 64) {
                chunk_freq[text.substr(start, i - start)] += 1;
            }
        }
    }

    std::vector<std::pair<uint32_t, std::string>> ranked;
    ranked.reserve(chunk_freq.size());
    for (auto& kv : chunk_freq) {
        ranked.emplace_back(kv.second, kv.first);
    }
    constexpr size_t MAX_BPE_CHUNKS = 32768;
    if (ranked.size() > MAX_BPE_CHUNKS) {
        std::nth_element(
            ranked.begin(),
            ranked.begin() + static_cast<std::ptrdiff_t>(MAX_BPE_CHUNKS),
            ranked.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        ranked.resize(MAX_BPE_CHUNKS);
    }

    struct WordSeq {
        std::vector<uint32_t> ids;
        uint32_t freq = 1;
    };
    std::vector<WordSeq> seqs;
    seqs.reserve(ranked.size());
    for (const auto& item : ranked) {
        WordSeq ws;
        ws.freq = item.first;
        const std::string& s = item.second;
        ws.ids.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            unsigned char b0 = static_cast<unsigned char>(s[i]);
            if (b0 >= 0x80U) {
                size_t need = (b0 >= 0xC2U && b0 <= 0xDFU) ? 2 :
                              (b0 >= 0xE0U && b0 <= 0xEFU) ? 3 :
                              (b0 >= 0xF0U && b0 <= 0xF4U) ? 4 : 0;
                if (need > 0 && i + need <= s.size()) {
                    auto it = utf8_cp_to_id.find(s.substr(i, need));
                    if (it != utf8_cp_to_id.end()) {
                        ws.ids.push_back(it->second);
                        i += need;
                        continue;
                    }
                }
            }
            ws.ids.push_back(BYTE_OFFSET + static_cast<uint32_t>(b0));
            ++i;
        }
        if (ws.ids.size() >= 2) {
            seqs.push_back(std::move(ws));
        }
    }

    std::unordered_map<uint64_t, uint64_t> pair_counts;
    pair_counts.reserve(16384);
    auto make_pair_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (static_cast<uint64_t>(a) << 32) | b;
    };
    auto add_pair_delta = [&](uint32_t a, uint32_t b, int64_t delta) {
        uint64_t k = make_pair_key(a, b);
        auto it = pair_counts.find(k);
        if (delta > 0) {
            if (it == pair_counts.end()) pair_counts.emplace(k, static_cast<uint64_t>(delta));
            else it->second += static_cast<uint64_t>(delta);
        } else if (it != pair_counts.end()) {
            uint64_t dec = static_cast<uint64_t>(-delta);
            if (it->second <= dec) pair_counts.erase(it);
            else it->second -= dec;
        }
    };

    // Build initial pair counts once; maintain incrementally per merge for speed & determinism
    for (const auto& ws : seqs) {
        if (ws.ids.size() < 2) continue;
        for (size_t i = 0; i + 1 < ws.ids.size(); ++i) {
            add_pair_delta(ws.ids[i], ws.ids[i + 1], static_cast<int64_t>(ws.freq));
        }
    }

    struct PairHeapItem {
        uint64_t cnt;
        uint64_t key;
        bool operator<(const PairHeapItem& o) const {
            if (cnt != o.cnt) return cnt < o.cnt;
            return key > o.key; // lower key wins tie deterministically
        }
    };
    std::priority_queue<PairHeapItem> heap;
    auto push_heap = [&](uint64_t k, uint64_t c) {
        if (c >= 2) heap.push({c, k});
    };
    for (const auto& kv : pair_counts) {
        push_heap(kv.first, kv.second);
    }

    // Track which word sequences contain each pair to avoid full-corpus rescans
    std::unordered_map<uint64_t, std::vector<uint32_t>> pair_to_seqs;
    pair_to_seqs.reserve(16384);
    for (uint32_t si = 0; si < static_cast<uint32_t>(seqs.size()); ++si) {
        const auto& ids = seqs[si].ids;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto& vec = pair_to_seqs[make_pair_key(ids[i], ids[i + 1])];
            if (vec.empty() || vec.back() != si) vec.push_back(si);
        }
    }

    std::unordered_set<uint64_t> invalid_pairs;
    while (id_to_bytes_.size() < max_vocab_size) {
        uint64_t best_key = 0;
        uint64_t best_cnt = 0;
        while (!heap.empty()) {
            PairHeapItem top = heap.top();
            heap.pop();
            if (top.cnt < 2) break;
            if (invalid_pairs.count(top.key) > 0) continue;
            auto cit = pair_counts.find(top.key);
            if (cit == pair_counts.end() || cit->second != top.cnt) continue; // stale lazy entry
            uint32_t l = static_cast<uint32_t>(top.key >> 32);
            uint32_t r = static_cast<uint32_t>(top.key & 0xFFFFFFFFU);
            if (l < id_to_bytes_.size() && r < id_to_bytes_.size() &&
                id_to_bytes_[l].size() + id_to_bytes_[r].size() <= 24 &&
                is_valid_utf8_bytes(id_to_bytes_[l] + id_to_bytes_[r])) {
                best_cnt = top.cnt;
                best_key = top.key;
                break;
            }
            invalid_pairs.insert(top.key);
        }
        if (best_cnt < 2) break;

        uint32_t left = static_cast<uint32_t>(best_key >> 32);
        uint32_t right = static_cast<uint32_t>(best_key & 0xFFFFFFFFU);
        uint32_t new_id = static_cast<uint32_t>(id_to_bytes_.size());
        std::string merged_bytes = id_to_bytes_[left] + id_to_bytes_[right];

        id_to_bytes_.push_back(std::move(merged_bytes));
        merges_.push_back({left, right, new_id});

        auto seq_it = pair_to_seqs.find(best_key);
        std::vector<uint32_t> affected;
        if (seq_it != pair_to_seqs.end()) {
            affected = std::move(seq_it->second);
            pair_to_seqs.erase(seq_it);
        }
        pair_counts.erase(best_key);

        std::vector<uint64_t> dirty_keys;
        for (uint32_t si : affected) {
            auto& ws = seqs[si];
            if (ws.ids.size() < 2) continue;
            bool has_pair = false;
            for (size_t i = 0; i + 1 < ws.ids.size(); ++i) {
                if (ws.ids[i] == left && ws.ids[i + 1] == right) {
                    has_pair = true;
                    break;
                }
            }
            if (!has_pair) continue;

            // Remove old pair counts contributed by this word sequence
            for (size_t i = 0; i + 1 < ws.ids.size(); ++i) {
                uint64_t ok = make_pair_key(ws.ids[i], ws.ids[i + 1]);
                add_pair_delta(ws.ids[i], ws.ids[i + 1], -static_cast<int64_t>(ws.freq));
                dirty_keys.push_back(ok);
            }
            size_t w = 0;
            size_t i = 0;
            while (i < ws.ids.size()) {
                if (i + 1 < ws.ids.size() && ws.ids[i] == left && ws.ids[i + 1] == right) {
                    ws.ids[w++] = new_id;
                    i += 2;
                } else {
                    ws.ids[w++] = ws.ids[i++];
                }
            }
            ws.ids.resize(w);
            // Add updated pair counts and register newly formed adjacent pairs
            for (size_t j = 0; j + 1 < ws.ids.size(); ++j) {
                uint64_t nk = make_pair_key(ws.ids[j], ws.ids[j + 1]);
                add_pair_delta(ws.ids[j], ws.ids[j + 1], static_cast<int64_t>(ws.freq));
                dirty_keys.push_back(nk);
                if (ws.ids[j] == new_id || ws.ids[j + 1] == new_id) {
                    auto& vec = pair_to_seqs[nk];
                    if (vec.empty() || vec.back() != si) vec.push_back(si);
                }
            }
        }
        std::sort(dirty_keys.begin(), dirty_keys.end());
        dirty_keys.erase(std::unique(dirty_keys.begin(), dirty_keys.end()), dirty_keys.end());
        for (uint64_t dk : dirty_keys) {
            auto cit = pair_counts.find(dk);
            if (cit != pair_counts.end() && cit->second >= 2 && invalid_pairs.count(dk) == 0) {
                push_heap(dk, cit->second);
            }
        }
    }

    rebuild_merge_lookup();
}

std::vector<uint32_t> BpeTokenizer::encode(const std::string& text) const {
    return encode_cached(text, nullptr);
}

std::vector<uint32_t> BpeTokenizer::encode_cached(const std::string& text, void* chunk_cache_ptr) const {
    std::vector<uint32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 2 + 4);

    auto* cache = static_cast<std::unordered_map<std::string, std::vector<uint32_t>>*>(chunk_cache_ptr);
    std::vector<uint32_t> chunk;
    std::string key_buf;

    auto is_split_punct = [](unsigned char c) -> bool {
        return c == '?' || c == '!' || c == '.' || c == ',' || c == ';' || c == ':' ||
               c == '(' || c == ')' || c == '[' || c == ']' || c == '"' || c == '\'';
    };
    constexpr size_t MAX_ENCODE_CHUNK = 128; // Bounds O(n^2) merge loop on long unspaced strings
    size_t pos = 0;
    while (pos < text.size()) {
        size_t start = pos;
        unsigned char ch = static_cast<unsigned char>(text[pos]);
        if (ch == '\n' || is_split_punct(ch)) {
            ++pos;
        } else {
            if (ch == ' ') ++pos;
            while (pos < text.size() && (pos - start) < MAX_ENCODE_CHUNK) {
                unsigned char nc = static_cast<unsigned char>(text[pos]);
                if (nc == ' ' || nc == '\n' || is_split_punct(nc)) break;
                size_t step = 1;
                if (nc >= 0xC2U && nc <= 0xDFU) step = 2;
                else if (nc >= 0xE0U && nc <= 0xEFU) step = 3;
                else if (nc >= 0xF0U && nc <= 0xF4U) step = 4;
                if (pos - start > 0 && (pos - start) + step > MAX_ENCODE_CHUNK) break;
                pos = std::min(text.size(), pos + step);
            }
            if (pos == start) ++pos;
        }

        const size_t clen = pos - start;
        if (cache && clen <= 64) {
            key_buf.assign(text, start, clen);
            auto it = cache->find(key_buf);
            if (it != cache->end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                continue;
            }
        }

        chunk.resize(clen);
        for (size_t k = 0; k < clen; ++k) {
            chunk[k] = BYTE_OFFSET + static_cast<uint32_t>(static_cast<unsigned char>(text[start + k]));
        }

        while (chunk.size() >= 2 && !merge_lookup_.empty()) {
            uint32_t best_merged = std::numeric_limits<uint32_t>::max();
            size_t best_idx = std::numeric_limits<size_t>::max();
            for (size_t i = 0; i + 1 < chunk.size(); ++i) {
                int64_t m = find_merge(chunk[i], chunk[i + 1]);
                if (m >= 0 && static_cast<uint32_t>(m) < best_merged) {
                    best_merged = static_cast<uint32_t>(m);
                    best_idx = i;
                }
            }
            if (best_idx == std::numeric_limits<size_t>::max()) break;
            chunk[best_idx] = best_merged;
            chunk.erase(chunk.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        if (cache && clen <= 64 && cache->size() < 65536) {
            cache->emplace(key_buf, chunk);
        }
        out.insert(out.end(), chunk.begin(), chunk.end());
    }
    return out;
}

std::vector<uint32_t> BpeTokenizer::encode_chat_sample(
    const std::string& prompt,
    const std::string& response,
    size_t& prompt_len_out,
    void* chunk_cache_ptr,
    const std::string& system_prompt
) const {
    auto p_toks = encode_cached(prompt, chunk_cache_ptr);
    auto r_toks = encode_cached(response, chunk_cache_ptr);
    std::vector<uint32_t> s_toks;
    if (!system_prompt.empty()) {
        s_toks = encode_cached(system_prompt, chunk_cache_ptr);
    }
    std::vector<uint32_t> seq;
    seq.reserve(p_toks.size() + r_toks.size() + s_toks.size() + 6);
    seq.push_back(TOK_BOS);
    if (!s_toks.empty()) {
        seq.push_back(TOK_SEP);
        seq.insert(seq.end(), s_toks.begin(), s_toks.end());
        seq.push_back(TOK_SEP);
    }
    seq.push_back(TOK_USER);
    seq.insert(seq.end(), p_toks.begin(), p_toks.end());
    seq.push_back(TOK_BOT);
    prompt_len_out = seq.size();
    seq.insert(seq.end(), r_toks.begin(), r_toks.end());
    seq.push_back(TOK_EOS);
    return seq;
}

std::vector<uint32_t> BpeTokenizer::encode_multiturn_sample(
    const std::vector<ChatTurn>& turns,
    std::vector<uint8_t>& loss_mask_out,
    size_t& prompt_len_out,
    void* chunk_cache_ptr,
    const std::string& fallback_system_prompt
) const {
    loss_mask_out.clear();
    prompt_len_out = 0;

    std::vector<ChatTurn> cleaned;
    cleaned.reserve(turns.size());
    bool has_explicit_system = false;
    bool has_assistant = false;
    for (const auto& t : turns) {
        std::string c = trim_str(t.content);
        if (c.empty()) continue;
        std::string rl = to_lower_ascii(t.role);
        if (rl == "system") has_explicit_system = true;
        if (rl == "assistant" || rl == "bot" || rl == "model") has_assistant = true;
        cleaned.push_back({std::move(rl), std::move(c)});
    }
    if (cleaned.empty() || !has_assistant) return {};

    std::vector<uint32_t> seq;
    seq.reserve(cleaned.size() * 24 + 8);
    auto append_tok = [&](uint32_t tid, uint8_t mask) {
        seq.push_back(tid);
        loss_mask_out.push_back(mask);
    };

    append_tok(TOK_BOS, 0);
    if (!has_explicit_system && !fallback_system_prompt.empty()) {
        auto s_toks = encode_cached(fallback_system_prompt, chunk_cache_ptr);
        if (!s_toks.empty()) {
            append_tok(TOK_SEP, 0);
            for (uint32_t tid : s_toks) append_tok(tid, 0);
            append_tok(TOK_SEP, 0);
        }
    }

    for (size_t i = 0; i < cleaned.size(); ++i) {
        const auto& t = cleaned[i];
        auto toks = encode_cached(t.content, chunk_cache_ptr);
        if (t.role == "system") {
            append_tok(TOK_SEP, 0);
            for (uint32_t tid : toks) append_tok(tid, 0);
            append_tok(TOK_SEP, 0);
        } else if (t.role == "assistant" || t.role == "bot" || t.role == "model") {
            append_tok(TOK_BOT, 0);
            if (prompt_len_out == 0) {
                prompt_len_out = seq.size();
            }
            for (uint32_t tid : toks) append_tok(tid, 1);
            const bool is_last = (i + 1 == cleaned.size());
            append_tok(is_last ? TOK_EOS : TOK_SEP, 1);
        } else {
            append_tok(TOK_USER, 0);
            for (uint32_t tid : toks) append_tok(tid, 0);
        }
    }

    if (prompt_len_out == 0) prompt_len_out = seq.size();
    return seq;
}

std::vector<uint32_t> BpeTokenizer::encode_chat_prompt(
    const std::string& prompt,
    const std::string& system_prompt
) const {
    auto p_toks = encode(prompt);
    std::vector<uint32_t> s_toks;
    if (!system_prompt.empty()) {
        s_toks = encode(system_prompt);
    }
    std::vector<uint32_t> seq;
    seq.reserve(p_toks.size() + s_toks.size() + 5);
    seq.push_back(TOK_BOS);
    if (!s_toks.empty()) {
        seq.push_back(TOK_SEP);
        seq.insert(seq.end(), s_toks.begin(), s_toks.end());
        seq.push_back(TOK_SEP);
    }
    seq.push_back(TOK_USER);
    seq.insert(seq.end(), p_toks.begin(), p_toks.end());
    seq.push_back(TOK_BOT);
    return seq;
}

std::vector<uint32_t> BpeTokenizer::encode_conversation_prompt(
    const std::vector<ChatTurn>& history,
    uint32_t max_ctx_tokens,
    const std::string& system_prompt
) const {
    std::vector<ChatTurn> cleaned;
    cleaned.reserve(history.size() + 1);
    bool has_explicit_system = false;
    for (const auto& t : history) {
        std::string c = trim_str(t.content);
        if (!c.empty()) {
            std::string rl = to_lower_ascii(t.role);
            if (rl == "system") has_explicit_system = true;
            cleaned.push_back({std::move(rl), std::move(c)});
        }
    }
    if (cleaned.empty()) {
        return encode_chat_prompt("", system_prompt);
    }

    std::vector<uint32_t> sys_prefix;
    if (!has_explicit_system && !system_prompt.empty()) {
        auto s_toks = encode(system_prompt);
        if (!s_toks.empty()) {
            sys_prefix.reserve(s_toks.size() + 2);
            sys_prefix.push_back(TOK_SEP);
            sys_prefix.insert(sys_prefix.end(), s_toks.begin(), s_toks.end());
            sys_prefix.push_back(TOK_SEP);
        }
    }

    // Encode each turn into its token block and pack from newest backwards within budget
    std::vector<std::vector<uint32_t>> turn_blocks;
    turn_blocks.reserve(cleaned.size());
    for (size_t i = 0; i < cleaned.size(); ++i) {
        const auto& t = cleaned[i];
        auto toks = encode(t.content);
        std::vector<uint32_t> blk;
        blk.reserve(toks.size() + 3);
        if (t.role == "assistant" || t.role == "bot" || t.role == "model") {
            blk.push_back(TOK_BOT);
            blk.insert(blk.end(), toks.begin(), toks.end());
            if (i + 1 < cleaned.size()) blk.push_back(TOK_SEP);
        } else if (t.role == "system") {
            blk.push_back(TOK_SEP);
            blk.insert(blk.end(), toks.begin(), toks.end());
            blk.push_back(TOK_SEP);
        } else {
            blk.push_back(TOK_USER);
            blk.insert(blk.end(), toks.begin(), toks.end());
        }
        turn_blocks.push_back(std::move(blk));
    }

    const size_t budget = std::max<size_t>(16, max_ctx_tokens);
    // Preserve system prompt gracefully by truncating to at most 35% of budget instead of dropping silently
    if (!sys_prefix.empty()) {
        const size_t max_sys = std::max<size_t>(4, (budget * 35) / 100);
        if (sys_prefix.size() > max_sys) {
            std::vector<uint32_t> clipped;
            clipped.reserve(max_sys);
            size_t end_i = max_sys - 1;
            while (end_i > 1 && is_raw_nonascii_byte(sys_prefix[end_i]) &&
                   !token_allowed_at_boundary(sys_prefix[end_i])) {
                --end_i;
            }
            clipped.insert(clipped.end(), sys_prefix.begin(), sys_prefix.begin() + static_cast<std::ptrdiff_t>(end_i));
            if (clipped.empty() || clipped.back() != TOK_SEP) clipped.push_back(TOK_SEP);
            sys_prefix.swap(clipped);
        }
    }

    std::vector<size_t> selected_rev;
    size_t used = 2 + sys_prefix.size(); // BOS + sys_prefix + trailing BOT
    for (size_t i = turn_blocks.size(); i-- > 0;) {
        size_t sz = turn_blocks[i].size();
        if (used + sz <= budget || selected_rev.empty()) {
            selected_rev.push_back(i);
            used += sz;
        } else {
            break;
        }
    }

    std::vector<uint32_t> seq;
    seq.reserve(std::min(budget + 4, used + 2));
    seq.push_back(TOK_BOS);
    if (!sys_prefix.empty() && sys_prefix.size() + 4 < budget) {
        seq.insert(seq.end(), sys_prefix.begin(), sys_prefix.end());
    }
    for (size_t ri = selected_rev.size(); ri-- > 0;) {
        const auto& blk = turn_blocks[selected_rev[ri]];
        seq.insert(seq.end(), blk.begin(), blk.end());
    }
    if (seq.back() != TOK_BOT) {
        seq.push_back(TOK_BOT);
    }
    if (seq.size() > budget) {
        // Keep BOS + leading system prefix (if present) + UTF-8-aligned tail of latest user turn ending in TOK_BOT
        size_t prefix_keep = 1;
        if (!sys_prefix.empty() && 1 + sys_prefix.size() + 4 < budget) {
            prefix_keep = 1 + sys_prefix.size();
        }
        size_t tail_keep = budget - prefix_keep;
        size_t tail_start = seq.size() - tail_keep;
        // Advance past mid-codepoint non-ASCII raw continuation bytes so UTF-8 characters are never cut
        while (tail_start + 1 < seq.size() &&
               is_raw_nonascii_byte(seq[tail_start]) &&
               !token_allowed_at_boundary(seq[tail_start])) {
            ++tail_start;
        }
        std::vector<uint32_t> trimmed;
        trimmed.reserve(budget);
        trimmed.insert(trimmed.end(), seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(prefix_keep));
        trimmed.insert(trimmed.end(), seq.begin() + static_cast<std::ptrdiff_t>(tail_start), seq.end());
        seq.swap(trimmed);
    }
    return seq;
}

std::string BpeTokenizer::decode_token(uint32_t id) const {
    if (id < NUM_SPECIAL || id >= id_to_bytes_.size()) return {};
    return id_to_bytes_[id];
}

std::string BpeTokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) {
        if (id >= NUM_SPECIAL && id < id_to_bytes_.size()) {
            out += id_to_bytes_[id];
        }
    }
    return sanitize_utf8(out);
}

bool BpeTokenizer::load_raw(std::vector<std::string> id_to_bytes, std::vector<MergePair> merges) {
    if (id_to_bytes.size() < BASE_VOCAB || id_to_bytes.size() > (1U << 20)) {
        return false;
    }
    for (uint32_t s = 0; s < NUM_SPECIAL; ++s) {
        if (!id_to_bytes[s].empty()) return false;
    }
    for (uint32_t b = 0; b < 256; ++b) {
        const std::string& entry = id_to_bytes[BYTE_OFFSET + b];
        if (entry.size() != 1 || static_cast<unsigned char>(entry[0]) != static_cast<unsigned char>(b)) {
            return false;
        }
    }
    if (merges.size() > id_to_bytes.size()) {
        return false;
    }
    for (const auto& m : merges) {
        if (m.merged_id < BASE_VOCAB || m.merged_id >= id_to_bytes.size()) return false;
        if (m.left >= m.merged_id || m.right >= m.merged_id) return false;
        if (id_to_bytes[m.merged_id].size() != id_to_bytes[m.left].size() + id_to_bytes[m.right].size()) {
            return false;
        }
        if (id_to_bytes[m.merged_id] != id_to_bytes[m.left] + id_to_bytes[m.right]) {
            return false;
        }
    }
    id_to_bytes_ = std::move(id_to_bytes);
    merges_ = std::move(merges);
    rebuild_merge_lookup();
    return true;
}

// ============================================================================
// Hardware Probing (Multi-core CPU + SIMD + Dynamic CUDA/OpenCL GPU Detection)
// ============================================================================
HardwareProfile LityxNeuralEngine::probe_hardware(const std::string& storage_probe_path) {
    // Cache expensive static hardware discovery (nvidia-smi / dlopen / GPU init) once per process
    static std::mutex hw_cache_mu;
    static bool hw_cache_init = false;
    static HardwareProfile cached_hp;

    auto refresh_dynamic = [&](HardwareProfile& hp) {
        std::error_code sp_ec;
        std::filesystem::path probe_p(storage_probe_path.empty() ? "." : storage_probe_path);
        if (!std::filesystem::exists(probe_p, sp_ec) && probe_p.has_parent_path()) {
            probe_p = probe_p.parent_path();
        }
        auto sp = std::filesystem::space(probe_p, sp_ec);
        if (!sp_ec && sp.available > 0) {
            hp.storage_free_gb = static_cast<double>(sp.available) / static_cast<double>(1ULL << 30);
        }
#if defined(__linux__)
        struct sysinfo si {};
        if (sysinfo(&si) == 0) {
            hp.ram_total_mb = (static_cast<uint64_t>(si.totalram) * si.mem_unit) / (1024ULL * 1024ULL);
            hp.ram_free_mb = (static_cast<uint64_t>(si.freeram) * si.mem_unit) / (1024ULL * 1024ULL);
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            hp.ram_total_mb = ms.ullTotalPhys / (1024ULL * 1024ULL);
            hp.ram_free_mb = ms.ullAvailPhys / (1024ULL * 1024ULL);
        }
#endif
    };

    {
        std::lock_guard<std::mutex> lock(hw_cache_mu);
        if (hw_cache_init) {
            HardwareProfile out = cached_hp;
            refresh_dynamic(out);
            return out;
        }
    }

    HardwareProfile hp;
    unsigned tc = std::thread::hardware_concurrency();
    hp.cpu_threads = tc > 0 ? static_cast<uint32_t>(tc) : 1;
    hp.cpu_physical_cores = std::max<uint32_t>(1, hp.cpu_threads / 2);

    const auto& sc = runtime_simd_caps();
    hp.avx2_supported = sc.avx2;
    hp.fma_supported = sc.fma;
    hp.neon_supported = sc.neon;

    std::error_code sp_ec;
    std::filesystem::path probe_p(storage_probe_path.empty() ? "." : storage_probe_path);
    if (!std::filesystem::exists(probe_p, sp_ec) && probe_p.has_parent_path()) {
        probe_p = probe_p.parent_path();
    }
    auto sp = std::filesystem::space(probe_p, sp_ec);
    if (!sp_ec && sp.available > 0) {
        hp.storage_free_gb = static_cast<double>(sp.available) / static_cast<double>(1ULL << 30);
    }

#if defined(__linux__)
    {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        std::set<std::pair<int, int>> phys_cores;
        int cur_phys = 0;
        int cur_core = -1;
        double sum_mhz = 0.0;
        int mhz_cnt = 0;
        while (std::getline(cpuinfo, line)) {
            auto colon = line.find(':');
            if (colon == std::string::npos) {
                if (cur_core >= 0) {
                    phys_cores.emplace(cur_phys, cur_core);
                    cur_core = -1;
                }
                continue;
            }
            std::string k = trim_str(line.substr(0, colon));
            std::string v = trim_str(line.substr(colon + 1));
            if (k == "model name" && hp.cpu_brand == "Generic CPU" && !v.empty() && v != "unknown" && v != "Unknown") {
                hp.cpu_brand = v;
            } else if (k == "vendor_id" && hp.cpu_brand == "Generic CPU" && !v.empty()) {
                hp.cpu_brand = v + " CPU";
            } else if (k == "physical id") {
                cur_phys = std::atoi(v.c_str());
            } else if (k == "core id") {
                cur_core = std::atoi(v.c_str());
            } else if (k == "cpu MHz") {
                double m = lx_locale::parse_double_c(v.c_str(), nullptr);
                if (m > 0.0) { sum_mhz += m; ++mhz_cnt; }
            }
        }
        if (cur_core >= 0) phys_cores.emplace(cur_phys, cur_core);
        if (!phys_cores.empty()) {
            hp.cpu_physical_cores = static_cast<uint32_t>(phys_cores.size());
        }
        double max_ghz = 0.0;
        for (const char* fpath : {
                 "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
                 "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"}) {
            std::ifstream ff(fpath);
            uint64_t khz = 0;
            if (ff && (ff >> khz) && khz > 0) {
                max_ghz = static_cast<double>(khz) / 1e6;
                break;
            }
        }
        if (max_ghz > 0.0) {
            hp.cpu_ghz = max_ghz;
        } else if (mhz_cnt > 0) {
            hp.cpu_ghz = (sum_mhz / mhz_cnt) / 1000.0;
        }
    }

    {
        std::error_code bec;
        bool found_nvme = false, found_ssd = false;
        for (const auto& entry : std::filesystem::directory_iterator("/sys/block", bec)) {
            std::string dev = entry.path().filename().string();
            if (dev.rfind("loop", 0) == 0 || dev.rfind("ram", 0) == 0) continue;
            std::ifstream rf(entry.path().string() + "/queue/rotational");
            int rot = 1;
            if (rf && (rf >> rot) && rot == 0) {
                if (dev.rfind("nvme", 0) == 0) found_nvme = true;
                else found_ssd = true;
            }
        }
        if (found_nvme) hp.storage_type = "NVMe SSD";
        else if (found_ssd) hp.storage_type = "SSD";
    }

    struct sysinfo si {};
    if (sysinfo(&si) == 0) {
        hp.ram_total_mb = (static_cast<uint64_t>(si.totalram) * si.mem_unit) / (1024ULL * 1024ULL);
        hp.ram_free_mb = (static_cast<uint64_t>(si.freeram) * si.mem_unit) / (1024ULL * 1024ULL);
    }

    if (void* cuda = dlopen("libcuda.so.1", RTLD_LAZY)) {
        hp.cuda_lib_detected = true;
        hp.gpu_detected = true;
        dlclose(cuda);
    } else if (void* cudart = dlopen("libcudart.so", RTLD_LAZY)) {
        hp.cuda_lib_detected = true;
        hp.gpu_detected = true;
        dlclose(cudart);
    }

    if (void* ocl = dlopen("libOpenCL.so.1", RTLD_LAZY)) {
        hp.opencl_lib_detected = true;
        dlclose(ocl);
    }

    if (FILE* pipe = popen("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null", "r")) {
        char buf[256] = {};
        if (std::fgets(buf, sizeof(buf), pipe)) {
            std::string line = trim_str(buf);
            if (!line.empty()) {
                auto comma = line.find(',');
                if (comma != std::string::npos) {
                    hp.gpu_name = trim_str(line.substr(0, comma));
                    hp.gpu_vram_mb = static_cast<uint64_t>(std::strtoull(line.substr(comma + 1).c_str(), nullptr, 10));
                } else {
                    hp.gpu_name = line;
                }
                hp.gpu_detected = true;
            }
        }
        pclose(pipe);
    }

    if (hp.gpu_name == "None") {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
            std::ifstream vf(entry.path().string() + "/device/vendor");
            std::ifstream df(entry.path().string() + "/device/device");
            std::string v, d;
            if (vf && df && std::getline(vf, v) && std::getline(df, d)) {
                hp.gpu_name = "PCI GPU (" + trim_str(v) + ":" + trim_str(d) + ")";
                hp.gpu_detected = true;
                break;
            }
        }
    }
#elif defined(_WIN32)
    HKEY hKey = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE,
                        "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                        0, KEY_READ, &hKey) == ERROR_SUCCESS) {
        char brand[256] = {};
        DWORD bsz = sizeof(brand);
        if (RegQueryValueExA(hKey, "ProcessorNameString", nullptr, nullptr,
                             reinterpret_cast<LPBYTE>(brand), &bsz) == ERROR_SUCCESS) {
            std::string b = trim_str(brand);
            if (!b.empty()) hp.cpu_brand = b;
        }
        DWORD mhz = 0;
        DWORD msz = sizeof(mhz);
        if (RegQueryValueExA(hKey, "~MHz", nullptr, nullptr,
                             reinterpret_cast<LPBYTE>(&mhz), &msz) == ERROR_SUCCESS && mhz > 0) {
            hp.cpu_ghz = static_cast<double>(mhz) / 1000.0;
        }
        RegCloseKey(hKey);
    }

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            uint32_t cores = 0;
            size_t off = 0;
            while (off < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore) ++cores;
                if (info->Size == 0) break;
                off += info->Size;
            }
            if (cores > 0) hp.cpu_physical_cores = cores;
        }
    }

    // Check SSD via Storage Device Seek Penalty on current/output drive
    {
        std::error_code absec;
        auto abs_p = std::filesystem::absolute(probe_p, absec).string();
        char root_drive[8] = "\\\\.\\C:";
        if (abs_p.size() >= 2 && abs_p[1] == ':') root_drive[4] = abs_p[0];
        HANDLE hDev = CreateFileA(root_drive, 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  nullptr, OPEN_EXISTING, 0, nullptr);
        if (hDev != INVALID_HANDLE_VALUE) {
            STORAGE_PROPERTY_QUERY q{};
            q.PropertyId = StorageDeviceSeekPenaltyProperty;
            q.QueryType = PropertyStandardQuery;
            DEVICE_SEEK_PENALTY_DESCRIPTOR desc{};
            DWORD ret = 0;
            if (DeviceIoControl(hDev, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
                                &desc, sizeof(desc), &ret, nullptr)) {
                hp.storage_type = desc.IncursSeekPenalty ? "HDD/Disk" : "SSD/NVMe";
            }
            CloseHandle(hDev);
        }
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hp.ram_total_mb = ms.ullTotalPhys / (1024ULL * 1024ULL);
        hp.ram_free_mb = ms.ullAvailPhys / (1024ULL * 1024ULL);
    }
    if (HMODULE h = LoadLibraryA("nvcuda.dll")) {
        hp.cuda_lib_detected = true;
        hp.gpu_detected = true;
        FreeLibrary(h);
    }
    if (HMODULE h = LoadLibraryA("OpenCL.dll")) {
        hp.opencl_lib_detected = true;
        FreeLibrary(h);
    }
#elif defined(__APPLE__)
    {
        char brand[256] = {};
        size_t sz = sizeof(brand);
        if (sysctlbyname("machdep.cpu.brand_string", brand, &sz, nullptr, 0) == 0) {
            std::string b = trim_str(brand);
            if (!b.empty()) hp.cpu_brand = b;
        }
        int pcores = 0;
        size_t psz = sizeof(pcores);
        if (sysctlbyname("hw.physicalcpu", &pcores, &psz, nullptr, 0) == 0 && pcores > 0) {
            hp.cpu_physical_cores = static_cast<uint32_t>(pcores);
        }
        uint64_t freq = 0;
        size_t fsz = sizeof(freq);
        if (sysctlbyname("hw.cpufrequency_max", &freq, &fsz, nullptr, 0) == 0 && freq > 0) {
            hp.cpu_ghz = static_cast<double>(freq) / 1e9;
        }
        uint64_t mem_bytes = 0;
        size_t msz = sizeof(mem_bytes);
        if (sysctlbyname("hw.memsize", &mem_bytes, &msz, nullptr, 0) == 0 && mem_bytes > 0) {
            hp.ram_total_mb = mem_bytes / (1024ULL * 1024ULL);
            hp.ram_free_mb = hp.ram_total_mb / 2ULL;
            mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
            vm_statistics64_data_t vm{};
            vm_size_t page_sz = 4096;
            host_page_size(mach_host_self(), &page_sz);
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
                uint64_t avail_pages = static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count);
                uint64_t free_mb = (avail_pages * static_cast<uint64_t>(page_sz)) / (1024ULL * 1024ULL);
                if (free_mb > 0 && free_mb <= hp.ram_total_mb) hp.ram_free_mb = free_mb;
            }
        }
        hp.storage_type = "SSD";
    }
#endif
    const auto& gpu_cluster = GpuCluster::instance();
    if (gpu_cluster.cuda_lib_detected()) hp.cuda_lib_detected = true;
    if (gpu_cluster.hip_lib_detected()) hp.hip_lib_detected = true;
    if (gpu_cluster.metal_lib_detected()) hp.metal_lib_detected = true;
    if (gpu_cluster.sycl_lib_detected()) hp.sycl_lib_detected = true;
    if (gpu_cluster.opencl_lib_detected()) hp.opencl_lib_detected = true;
    hp.gpus = gpu_cluster.summaries();
    hp.gpu_count = static_cast<uint32_t>(hp.gpus.size());
    hp.total_gpu_vram_mb = 0;
    if (!hp.gpus.empty()) {
        hp.gpu_detected = true;
        hp.gpu_backend = gpu_cluster.summary_backend();
        bool all_same_name = true;
        for (const auto& g : hp.gpus) {
            hp.total_gpu_vram_mb += g.vram_total_mb;
            if (g.name != hp.gpus[0].name) all_same_name = false;
        }
        hp.gpu_vram_mb = hp.total_gpu_vram_mb;
        if (hp.gpus.size() == 1) {
            hp.gpu_name = hp.gpus[0].name;
        } else if (all_same_name) {
            hp.gpu_name = std::to_string(hp.gpus.size()) + "x " + hp.gpus[0].name;
        } else {
            std::string joined;
            for (size_t gi = 0; gi < hp.gpus.size(); ++gi) {
                if (gi > 0) joined += " + ";
                joined += hp.gpus[gi].name;
            }
            hp.gpu_name = std::move(joined);
        }
    }

    init_dynamic_cblas();
    if (g_cblas_sgemm) {
        hp.blas_backend = g_cblas_name + (hp.avx2_supported ? (hp.fma_supported ? " + AVX2+FMA" : " + AVX2") : "");
    } else if (hp.avx2_supported) {
        hp.blas_backend = hp.fma_supported ? "Lityx-GEMM 4x16 AVX2+FMA" : "Lityx-GEMM 4x16 AVX2";
    } else if (hp.neon_supported) {
        hp.blas_backend = "Lityx-GEMM NEON";
    } else {
        hp.blas_backend = "Lityx-GEMM Scalar";
    }
    {
        std::lock_guard<std::mutex> lock(hw_cache_mu);
        if (!hw_cache_init) {
            cached_hp = hp;
            hw_cache_init = true;
        }
    }
    return hp;
}

// ============================================================================
// High-Speed Buffered Dataset Loader (.json / .jsonl) for 100K+ Rows
// ============================================================================
std::vector<TrainingExample> LityxNeuralEngine::load_dataset(const std::string& path, std::string& err_out) {
    std::vector<TrainingExample> examples;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        err_out = "Dataset file not found: " + path;
        return examples;
    }

    std::string ext = to_lower_ascii(std::filesystem::path(path).extension().string());
    if (ext != ".json" && ext != ".jsonl") {
        err_out = "Unsupported dataset format '" + ext + "'. Only .json and .jsonl are supported.";
        return examples;
    }

    std::vector<char> io_buf(4ULL << 20);
    std::ifstream ifs;
    ifs.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
    ifs.open(path, std::ios::binary);
    if (!ifs) {
        err_out = "Failed to open dataset file: " + path;
        return examples;
    }

    if (ext == ".jsonl") {
        uint64_t fsz = std::filesystem::file_size(path, ec);
        if (!ec && fsz > 0) {
            examples.reserve(std::min<size_t>(2000000, static_cast<size_t>(fsz / 96 + 16)));
        }
        std::string line;
        size_t line_no = 0;
        size_t skipped_bad_lines = 0;
        while (std::getline(ifs, line)) {
            ++line_no;
            size_t b = 0;
            while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
            size_t e = line.size();
            while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
            if (b >= e) continue;
            if (b > 0 || e < line.size()) {
                line = line.substr(b, e - b);
            }
            JsonVal val;
            std::string jerr;
            JsonParser parser(line);
            if (!parser.parse(val, jerr)) {
                ++skipped_bad_lines;
                if (skipped_bad_lines <= 3) {
                    std::cerr << "[Lityx AI] Warning: skipping malformed JSONL line " << line_no << ": " << jerr << "\n";
                }
                continue;
            }
            extract_examples_from_json(val, examples);
        }
        if (skipped_bad_lines > 0) {
            std::cerr << "[Lityx AI] Warning: skipped " << skipped_bad_lines << " malformed JSONL line(s) in '" << path << "'.\n";
        }
    } else {
        uint64_t fsz = std::filesystem::file_size(path, ec);
        std::string content;
        if (!ec && fsz > 0) content.reserve(static_cast<size_t>(fsz));
        content.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        JsonVal root;
        std::string jerr;
        JsonParser parser(content);
        if (!parser.parse(root, jerr)) {
            err_out = "JSON parse error in '" + path + "': " + jerr;
            return examples;
        }
        extract_examples_from_json(root, examples);
    }

    if (examples.empty()) {
        err_out = "Dataset '" + path + "' contained 0 valid conversational training samples.";
    }
    return examples;
}

// ============================================================================
// LityxNeuralEngine Construction & Architecture Management
// ============================================================================
LityxNeuralEngine::LityxNeuralEngine(std::string name, std::string preset)
    : LityxNeuralEngine(std::move(name), std::move(preset), true) {}

LityxNeuralEngine::LityxNeuralEngine(std::string name, std::string preset, bool init_pool)
    : name_(std::move(name)),
      preset_(to_lower_ascii(std::move(preset))),
      engine_uid_(g_next_engine_uid.fetch_add(1, std::memory_order_relaxed)) {
    if (name_.empty()) name_ = "lityx-ai";
    if (preset_.empty()) preset_ = "auto";
    if (init_pool) {
        hw_ = probe_hardware();
        uint32_t pool_threads = std::max(hw_.cpu_threads, hw_.gpu_count);
        pool_ = std::make_unique<ThreadPool>(pool_threads);
    }
}

LityxNeuralEngine::~LityxNeuralEngine() {
    if (engine_uid_ != 0) {
        GpuCluster::instance().release_engine_cache(engine_uid_);
    }
}

void LityxNeuralEngine::set_preset(const std::string& preset) {
    preset_ = to_lower_ascii(trim_str(preset));
    if (preset_.empty()) preset_ = "auto";
}

bool LityxNeuralEngine::validate_hyperparams(const TransformerConfig& c, std::string* err_out) {
    auto fail_v = [&](const std::string& msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    constexpr uint32_t MAX_VOCAB = 1U << 20;
    constexpr uint32_t MAX_D = 16384U;
    constexpr uint32_t MAX_L = 256U;
    constexpr uint32_t MAX_FF = 65536U;
    constexpr uint32_t MAX_SEQ = 1U << 16;

    if (c.vocab_size < BpeTokenizer::BASE_VOCAB || c.vocab_size > MAX_VOCAB) {
        return fail_v("Corrupt Transformer vocab_size in .lai");
    }
    if (c.d_model == 0 || c.d_model > MAX_D) {
        return fail_v("Corrupt Transformer d_model in .lai");
    }
    if (c.n_layers == 0 || c.n_layers > MAX_L) {
        return fail_v("Corrupt Transformer n_layers in .lai");
    }
    if (c.n_heads == 0 || (c.d_model % c.n_heads) != 0) {
        return fail_v("Corrupt Transformer n_heads/d_model divisibility in .lai");
    }
    const uint32_t hd = c.d_model / c.n_heads;
    if (hd == 0 || (hd & 1U) != 0) {
        return fail_v("Corrupt Transformer head_dim (must be positive even number for RoPE) in .lai");
    }
    if (c.d_ff == 0 || c.d_ff > MAX_FF) {
        return fail_v("Corrupt Transformer d_ff in .lai");
    }
    if (c.max_seq_len == 0 || c.max_seq_len > MAX_SEQ) {
        return fail_v("Corrupt Transformer max_seq_len in .lai");
    }
    if (!std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f ||
        !std::isfinite(c.norm_eps) || c.norm_eps <= 0.0f) {
        return fail_v("Corrupt Transformer RoPE/RMSNorm parameters in .lai");
    }
    // Check overflow-safe total parameter count ceiling (512M params) to prevent runaway allocations
    constexpr uint64_t MAX_TOTAL_PARAMS = 512ULL * 1000ULL * 1000ULL;
    const uint64_t V = c.vocab_size;
    const uint64_t D = c.d_model;
    const uint64_t F = c.d_ff;
    const uint64_t L = c.n_layers;
    if (V > MAX_TOTAL_PARAMS / D) return fail_v("Transformer embedding size overflows limit in .lai");
    const uint64_t emb = V * D;
    const uint64_t per_layer_attn = 2ULL * D + 4ULL * D * D;
    const uint64_t per_layer_ffn = 3ULL * D * F;
    if (D > MAX_TOTAL_PARAMS / (4ULL * D) || F > MAX_TOTAL_PARAMS / (3ULL * D)) {
        return fail_v("Transformer layer matrix size overflows limit in .lai");
    }
    const uint64_t per_layer = per_layer_attn + per_layer_ffn;
    if (L > MAX_TOTAL_PARAMS / std::max<uint64_t>(1, per_layer)) {
        return fail_v("Transformer total parameter count exceeds safe limit in .lai");
    }
    const uint64_t total_params = emb + D + L * per_layer;
    if (total_params == 0 || total_params > MAX_TOTAL_PARAMS) {
        return fail_v("Transformer total parameter count exceeds safe limit in .lai");
    }
    return true;
}

uint64_t LityxNeuralEngine::compute_param_count_for(const TransformerConfig& c) {
    uint64_t emb = static_cast<uint64_t>(c.vocab_size) * c.d_model;
    uint64_t d = c.d_model;
    uint64_t f = c.d_ff;
    uint64_t per_layer = (2 * d) + (4 * d * d) + (3 * d * f);
    return emb + static_cast<uint64_t>(c.n_layers) * per_layer + d;
}

uint64_t LityxNeuralEngine::compute_param_count() const {
    return compute_param_count_for(cfg_);
}

void LityxNeuralEngine::allocate_weights() {
    if (engine_uid_ != 0) {
        GpuCluster::instance().release_engine_cache(engine_uid_);
    }
    tok_emb_.assign(static_cast<size_t>(cfg_.vocab_size) * cfg_.d_model, 0.0f);
    rms_final_.assign(cfg_.d_model, 1.0f);
    layers_.resize(cfg_.n_layers);
    for (auto& lw : layers_) {
        lw.rms_att.assign(cfg_.d_model, 1.0f);
        lw.wq.assign(static_cast<size_t>(cfg_.d_model) * cfg_.d_model, 0.0f);
        lw.wk.assign(static_cast<size_t>(cfg_.d_model) * cfg_.d_model, 0.0f);
        lw.wv.assign(static_cast<size_t>(cfg_.d_model) * cfg_.d_model, 0.0f);
        lw.wo.assign(static_cast<size_t>(cfg_.d_model) * cfg_.d_model, 0.0f);
        lw.rms_ffn.assign(cfg_.d_model, 1.0f);
        lw.w_gate.assign(static_cast<size_t>(cfg_.d_ff) * cfg_.d_model, 0.0f);
        lw.w_up.assign(static_cast<size_t>(cfg_.d_ff) * cfg_.d_model, 0.0f);
        lw.w_down.assign(static_cast<size_t>(cfg_.d_model) * cfg_.d_ff, 0.0f);
    }
    build_rope_tables();
}

void LityxNeuralEngine::init_weights_xavier(uint64_t seed, float init_scale) {
    allocate_weights();
    std::mt19937_64 rng(seed);
    const float sc = std::max(0.25f, std::min(2.5f, init_scale));

    auto fill_normal = [&](std::vector<float>& w, float std_dev) {
        std::normal_distribution<float> dist(0.0f, std_dev);
        for (float& x : w) x = dist(rng);
    };

    float emb_std = 0.04f * sc;
    fill_normal(tok_emb_, emb_std);

    float attn_std = (1.0f / std::sqrt(static_cast<float>(cfg_.d_model))) * sc;
    float res_std = attn_std / std::sqrt(2.0f * static_cast<float>(cfg_.n_layers));
    float ffn_in_std = (1.0f / std::sqrt(static_cast<float>(cfg_.d_model))) * sc;
    float ffn_out_std = ((1.0f / std::sqrt(static_cast<float>(cfg_.d_ff))) /
                         std::sqrt(2.0f * static_cast<float>(cfg_.n_layers))) * sc;

    for (auto& lw : layers_) {
        std::fill(lw.rms_att.begin(), lw.rms_att.end(), 1.0f);
        std::fill(lw.rms_ffn.begin(), lw.rms_ffn.end(), 1.0f);
        fill_normal(lw.wq, attn_std);
        fill_normal(lw.wk, attn_std);
        fill_normal(lw.wv, attn_std);
        fill_normal(lw.wo, res_std);
        fill_normal(lw.w_gate, ffn_in_std);
        fill_normal(lw.w_up, ffn_in_std);
        fill_normal(lw.w_down, ffn_out_std);
    }
    std::fill(rms_final_.begin(), rms_final_.end(), 1.0f);
    weights_initialized_ = true;
    bump_weights_version();
}

void LityxNeuralEngine::build_rope_tables() {
    uint32_t hd = cfg_.d_model / cfg_.n_heads;
    uint32_t half = hd / 2;
    rope_cos_.resize(static_cast<size_t>(cfg_.max_seq_len) * half);
    rope_sin_.resize(static_cast<size_t>(cfg_.max_seq_len) * half);
    for (uint32_t p = 0; p < cfg_.max_seq_len; ++p) {
        for (uint32_t i = 0; i < half; ++i) {
            double freq = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                         static_cast<double>(2 * i) / static_cast<double>(hd));
            double angle = static_cast<double>(p) * freq;
            rope_cos_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(angle));
            rope_sin_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(angle));
        }
    }
}

// ============================================================================
// Portable Runtime-Dispatched AVX2+FMA Intrinsics + SeqWorkspace Allocation
// ============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
static inline LITYX_TARGET_AVX2_FMA float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline LITYX_TARGET_AVX2_FMA __m256 exp256_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-87.3365447504f);
    x = _mm256_min_ps(x, max_x);
    x = _mm256_max_ps(x, min_x);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, ln2_hi, x);
    x = _mm256_fnmadd_ps(fx, ln2_lo, x);

    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}
#endif

static inline uint64_t xorshift64(uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
}

void SeqWorkspace::ensure(size_t T, size_t D, size_t H, size_t F, size_t V, size_t L) {
    (void)H;
    x.resize(T * D);
    emb_drop_mask.resize(T * D);
    if (acts.size() != L) acts.resize(L);
    for (auto& ac : acts) {
        ac.x_in.resize(T * D);
        ac.x_norm1.resize(T * D);
        ac.inv_rms1.resize(T);
        ac.q.resize(T * D);
        ac.k.resize(T * D);
        ac.v.resize(T * D);
        ac.attn_ctx.resize(T * D);
        ac.x_mid.resize(T * D);
        ac.x_norm2.resize(T * D);
        ac.inv_rms2.resize(T);
        ac.gate.resize(T * F);
        ac.up.resize(T * F);
        ac.silu_gate.resize(T * F);
        ac.ffn_act.resize(T * F);
        ac.drop_att.resize(T * D);
        ac.drop_ffn.resize(T * D);
    }
    attn_row_probs.resize(T);
    attn_proj.resize(T * D);
    ffn_out.resize(T * D);
    x_before_final.resize(T * D);
    x_final.resize(T * D);
    inv_rms_final.resize(T);
    const size_t Tm1 = T > 1 ? (T - 1) : 1;
    logits.resize(Tm1 * V);
    pos_weights.resize(Tm1);
    d_logits.resize(Tm1 * V);
    dx_final.resize(T * D);
    dx.resize(T * D);
    d_ffn_act.resize(T * F);
    d_gate.resize(T * F);
    d_up.resize(T * F);
    d_x_norm2.resize(T * D);
    d_x_mid.resize(T * D);
    d_ctx.resize(T * D);
    d_q.resize(T * D);
    d_k.resize(T * D);
    d_v.resize(T * D);
    d_x_norm1.resize(T * D);
    d_probs.resize(T);
}

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
static LITYX_TARGET_AVX2_FMA void matmul_nn_worker_avx2(
    const float* A, const float* B, float* C, size_t N, size_t K, size_t m_begin, size_t m_end
) {
    constexpr size_t KC = 128;
    for (size_t k0 = 0; k0 < K; k0 += KC) {
        const size_t kend = std::min(K, k0 + KC);
        size_t m = m_begin;
        for (; m + 3 < m_end; m += 4) {
            const float* a0 = A + m * K;
            const float* a1 = A + (m + 1) * K;
            const float* a2 = A + (m + 2) * K;
            const float* a3 = A + (m + 3) * K;
            float* c0 = C + m * N;
            float* c1 = C + (m + 1) * N;
            float* c2 = C + (m + 2) * N;
            float* c3 = C + (m + 3) * N;
            size_t n = 0;
            for (; n + 15 < N; n += 16) {
                __m256 r00 = _mm256_loadu_ps(c0 + n), r01 = _mm256_loadu_ps(c0 + n + 8);
                __m256 r10 = _mm256_loadu_ps(c1 + n), r11 = _mm256_loadu_ps(c1 + n + 8);
                __m256 r20 = _mm256_loadu_ps(c2 + n), r21 = _mm256_loadu_ps(c2 + n + 8);
                __m256 r30 = _mm256_loadu_ps(c3 + n), r31 = _mm256_loadu_ps(c3 + n + 8);
                for (size_t k = k0; k < kend; ++k) {
                    const float* br = B + k * N + n;
                    __m256 vb0 = _mm256_loadu_ps(br);
                    __m256 vb1 = _mm256_loadu_ps(br + 8);
                    __m256 va0 = _mm256_set1_ps(a0[k]);
                    __m256 va1 = _mm256_set1_ps(a1[k]);
                    __m256 va2 = _mm256_set1_ps(a2[k]);
                    __m256 va3 = _mm256_set1_ps(a3[k]);
                    r00 = _mm256_fmadd_ps(va0, vb0, r00); r01 = _mm256_fmadd_ps(va0, vb1, r01);
                    r10 = _mm256_fmadd_ps(va1, vb0, r10); r11 = _mm256_fmadd_ps(va1, vb1, r11);
                    r20 = _mm256_fmadd_ps(va2, vb0, r20); r21 = _mm256_fmadd_ps(va2, vb1, r21);
                    r30 = _mm256_fmadd_ps(va3, vb0, r30); r31 = _mm256_fmadd_ps(va3, vb1, r31);
                }
                _mm256_storeu_ps(c0 + n, r00); _mm256_storeu_ps(c0 + n + 8, r01);
                _mm256_storeu_ps(c1 + n, r10); _mm256_storeu_ps(c1 + n + 8, r11);
                _mm256_storeu_ps(c2 + n, r20); _mm256_storeu_ps(c2 + n + 8, r21);
                _mm256_storeu_ps(c3 + n, r30); _mm256_storeu_ps(c3 + n + 8, r31);
            }
            for (; n + 7 < N; n += 8) {
                __m256 r0 = _mm256_loadu_ps(c0 + n), r1 = _mm256_loadu_ps(c1 + n);
                __m256 r2 = _mm256_loadu_ps(c2 + n), r3 = _mm256_loadu_ps(c3 + n);
                for (size_t k = k0; k < kend; ++k) {
                    __m256 vb = _mm256_loadu_ps(B + k * N + n);
                    r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), vb, r0);
                    r1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), vb, r1);
                    r2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), vb, r2);
                    r3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), vb, r3);
                }
                _mm256_storeu_ps(c0 + n, r0); _mm256_storeu_ps(c1 + n, r1);
                _mm256_storeu_ps(c2 + n, r2); _mm256_storeu_ps(c3 + n, r3);
            }
            for (; n < N; ++n) {
                float s0 = c0[n], s1 = c1[n], s2 = c2[n], s3 = c3[n];
                for (size_t k = k0; k < kend; ++k) {
                    float bn = B[k * N + n];
                    s0 += a0[k] * bn; s1 += a1[k] * bn; s2 += a2[k] * bn; s3 += a3[k] * bn;
                }
                c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
            }
        }
        for (; m < m_end; ++m) {
            const float* a_row = A + m * K;
            float* c_row = C + m * N;
            size_t n = 0;
            for (; n + 15 < N; n += 16) {
                __m256 r0 = _mm256_loadu_ps(c_row + n), r1 = _mm256_loadu_ps(c_row + n + 8);
                for (size_t k = k0; k < kend; ++k) {
                    __m256 va = _mm256_set1_ps(a_row[k]);
                    const float* br = B + k * N + n;
                    r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(br), r0);
                    r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(br + 8), r1);
                }
                _mm256_storeu_ps(c_row + n, r0);
                _mm256_storeu_ps(c_row + n + 8, r1);
            }
            for (; n + 7 < N; n += 8) {
                __m256 r0 = _mm256_loadu_ps(c_row + n);
                for (size_t k = k0; k < kend; ++k) {
                    r0 = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k]), _mm256_loadu_ps(B + k * N + n), r0);
                }
                _mm256_storeu_ps(c_row + n, r0);
            }
            for (; n < N; ++n) {
                float acc = c_row[n];
                for (size_t k = k0; k < kend; ++k) acc += a_row[k] * B[k * N + n];
                c_row[n] = acc;
            }
        }
    }
}

static LITYX_TARGET_AVX2_FMA void matmul_nt_worker_avx2(
    const float* A, const float* B, float* C, size_t N, size_t K, bool accumulate, size_t m_begin, size_t m_end
) {
    size_t m = m_begin;
    // 4x4 register-blocked microkernel: reuses each B vector across 4 A rows (16 YMM accumulators)
    for (; m + 3 < m_end; m += 4) {
        const float* a0 = A + m * K;
        const float* a1 = A + (m + 1) * K;
        const float* a2 = A + (m + 2) * K;
        const float* a3 = A + (m + 3) * K;
        float* c0 = C + m * N;
        float* c1 = C + (m + 1) * N;
        float* c2 = C + (m + 2) * N;
        float* c3 = C + (m + 3) * N;
        size_t n = 0;
        for (; n + 3 < N; n += 4) {
            const float* b0 = B + n * K;
            const float* b1 = B + (n + 1) * K;
            const float* b2 = B + (n + 2) * K;
            const float* b3 = B + (n + 3) * K;
            __m256 v00 = _mm256_setzero_ps(), v01 = _mm256_setzero_ps(),
                   v02 = _mm256_setzero_ps(), v03 = _mm256_setzero_ps();
            __m256 v10 = _mm256_setzero_ps(), v11 = _mm256_setzero_ps(),
                   v12 = _mm256_setzero_ps(), v13 = _mm256_setzero_ps();
            __m256 v20 = _mm256_setzero_ps(), v21 = _mm256_setzero_ps(),
                   v22 = _mm256_setzero_ps(), v23 = _mm256_setzero_ps();
            __m256 v30 = _mm256_setzero_ps(), v31 = _mm256_setzero_ps(),
                   v32 = _mm256_setzero_ps(), v33 = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 va0 = _mm256_loadu_ps(a0 + k);
                __m256 va1 = _mm256_loadu_ps(a1 + k);
                __m256 va2 = _mm256_loadu_ps(a2 + k);
                __m256 va3 = _mm256_loadu_ps(a3 + k);

                __m256 vb0 = _mm256_loadu_ps(b0 + k);
                v00 = _mm256_fmadd_ps(va0, vb0, v00);
                v10 = _mm256_fmadd_ps(va1, vb0, v10);
                v20 = _mm256_fmadd_ps(va2, vb0, v20);
                v30 = _mm256_fmadd_ps(va3, vb0, v30);

                __m256 vb1 = _mm256_loadu_ps(b1 + k);
                v01 = _mm256_fmadd_ps(va0, vb1, v01);
                v11 = _mm256_fmadd_ps(va1, vb1, v11);
                v21 = _mm256_fmadd_ps(va2, vb1, v21);
                v31 = _mm256_fmadd_ps(va3, vb1, v31);

                __m256 vb2 = _mm256_loadu_ps(b2 + k);
                v02 = _mm256_fmadd_ps(va0, vb2, v02);
                v12 = _mm256_fmadd_ps(va1, vb2, v12);
                v22 = _mm256_fmadd_ps(va2, vb2, v22);
                v32 = _mm256_fmadd_ps(va3, vb2, v32);

                __m256 vb3 = _mm256_loadu_ps(b3 + k);
                v03 = _mm256_fmadd_ps(va0, vb3, v03);
                v13 = _mm256_fmadd_ps(va1, vb3, v13);
                v23 = _mm256_fmadd_ps(va2, vb3, v23);
                v33 = _mm256_fmadd_ps(va3, vb3, v33);
            }
            float s00 = (accumulate ? c0[n] : 0.0f) + hsum256_ps(v00);
            float s01 = (accumulate ? c0[n + 1] : 0.0f) + hsum256_ps(v01);
            float s02 = (accumulate ? c0[n + 2] : 0.0f) + hsum256_ps(v02);
            float s03 = (accumulate ? c0[n + 3] : 0.0f) + hsum256_ps(v03);
            float s10 = (accumulate ? c1[n] : 0.0f) + hsum256_ps(v10);
            float s11 = (accumulate ? c1[n + 1] : 0.0f) + hsum256_ps(v11);
            float s12 = (accumulate ? c1[n + 2] : 0.0f) + hsum256_ps(v12);
            float s13 = (accumulate ? c1[n + 3] : 0.0f) + hsum256_ps(v13);
            float s20 = (accumulate ? c2[n] : 0.0f) + hsum256_ps(v20);
            float s21 = (accumulate ? c2[n + 1] : 0.0f) + hsum256_ps(v21);
            float s22 = (accumulate ? c2[n + 2] : 0.0f) + hsum256_ps(v22);
            float s23 = (accumulate ? c2[n + 3] : 0.0f) + hsum256_ps(v23);
            float s30 = (accumulate ? c3[n] : 0.0f) + hsum256_ps(v30);
            float s31 = (accumulate ? c3[n + 1] : 0.0f) + hsum256_ps(v31);
            float s32 = (accumulate ? c3[n + 2] : 0.0f) + hsum256_ps(v32);
            float s33 = (accumulate ? c3[n + 3] : 0.0f) + hsum256_ps(v33);
            for (; k < K; ++k) {
                const float ak0 = a0[k], ak1 = a1[k], ak2 = a2[k], ak3 = a3[k];
                const float bk0 = b0[k], bk1 = b1[k], bk2 = b2[k], bk3 = b3[k];
                s00 += ak0 * bk0; s01 += ak0 * bk1; s02 += ak0 * bk2; s03 += ak0 * bk3;
                s10 += ak1 * bk0; s11 += ak1 * bk1; s12 += ak1 * bk2; s13 += ak1 * bk3;
                s20 += ak2 * bk0; s21 += ak2 * bk1; s22 += ak2 * bk2; s23 += ak2 * bk3;
                s30 += ak3 * bk0; s31 += ak3 * bk1; s32 += ak3 * bk2; s33 += ak3 * bk3;
            }
            c0[n] = s00; c0[n + 1] = s01; c0[n + 2] = s02; c0[n + 3] = s03;
            c1[n] = s10; c1[n + 1] = s11; c1[n + 2] = s12; c1[n + 3] = s13;
            c2[n] = s20; c2[n + 1] = s21; c2[n + 2] = s22; c2[n + 3] = s23;
            c3[n] = s30; c3[n + 1] = s31; c3[n + 2] = s32; c3[n + 3] = s33;
        }
        for (; n < N; ++n) {
            const float* b_row = B + n * K;
            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps(),
                   v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vb = _mm256_loadu_ps(b_row + k);
                v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, v0);
                v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, v1);
                v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, v2);
                v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, v3);
            }
            float s0 = (accumulate ? c0[n] : 0.0f) + hsum256_ps(v0);
            float s1 = (accumulate ? c1[n] : 0.0f) + hsum256_ps(v1);
            float s2 = (accumulate ? c2[n] : 0.0f) + hsum256_ps(v2);
            float s3 = (accumulate ? c3[n] : 0.0f) + hsum256_ps(v3);
            for (; k < K; ++k) {
                const float bk = b_row[k];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
        }
    }
    for (; m + 1 < m_end; m += 2) {
        const float* a0 = A + m * K;
        const float* a1 = A + (m + 1) * K;
        float* c0 = C + m * N;
        float* c1 = C + (m + 1) * N;
        size_t n = 0;
        for (; n + 3 < N; n += 4) {
            const float* b0 = B + n * K;
            const float* b1 = B + (n + 1) * K;
            const float* b2 = B + (n + 2) * K;
            const float* b3 = B + (n + 3) * K;
            __m256 v00 = _mm256_setzero_ps(), v01 = _mm256_setzero_ps(),
                   v02 = _mm256_setzero_ps(), v03 = _mm256_setzero_ps();
            __m256 v10 = _mm256_setzero_ps(), v11 = _mm256_setzero_ps(),
                   v12 = _mm256_setzero_ps(), v13 = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 va0 = _mm256_loadu_ps(a0 + k);
                __m256 va1 = _mm256_loadu_ps(a1 + k);
                __m256 vb0 = _mm256_loadu_ps(b0 + k);
                v00 = _mm256_fmadd_ps(va0, vb0, v00); v10 = _mm256_fmadd_ps(va1, vb0, v10);
                __m256 vb1 = _mm256_loadu_ps(b1 + k);
                v01 = _mm256_fmadd_ps(va0, vb1, v01); v11 = _mm256_fmadd_ps(va1, vb1, v11);
                __m256 vb2 = _mm256_loadu_ps(b2 + k);
                v02 = _mm256_fmadd_ps(va0, vb2, v02); v12 = _mm256_fmadd_ps(va1, vb2, v12);
                __m256 vb3 = _mm256_loadu_ps(b3 + k);
                v03 = _mm256_fmadd_ps(va0, vb3, v03); v13 = _mm256_fmadd_ps(va1, vb3, v13);
            }
            float s00 = (accumulate ? c0[n] : 0.0f) + hsum256_ps(v00);
            float s01 = (accumulate ? c0[n + 1] : 0.0f) + hsum256_ps(v01);
            float s02 = (accumulate ? c0[n + 2] : 0.0f) + hsum256_ps(v02);
            float s03 = (accumulate ? c0[n + 3] : 0.0f) + hsum256_ps(v03);
            float s10 = (accumulate ? c1[n] : 0.0f) + hsum256_ps(v10);
            float s11 = (accumulate ? c1[n + 1] : 0.0f) + hsum256_ps(v11);
            float s12 = (accumulate ? c1[n + 2] : 0.0f) + hsum256_ps(v12);
            float s13 = (accumulate ? c1[n + 3] : 0.0f) + hsum256_ps(v13);
            for (; k < K; ++k) {
                const float ak0 = a0[k], ak1 = a1[k];
                const float bk0 = b0[k], bk1 = b1[k], bk2 = b2[k], bk3 = b3[k];
                s00 += ak0 * bk0; s01 += ak0 * bk1; s02 += ak0 * bk2; s03 += ak0 * bk3;
                s10 += ak1 * bk0; s11 += ak1 * bk1; s12 += ak1 * bk2; s13 += ak1 * bk3;
            }
            c0[n] = s00; c0[n + 1] = s01; c0[n + 2] = s02; c0[n + 3] = s03;
            c1[n] = s10; c1[n + 1] = s11; c1[n + 2] = s12; c1[n + 3] = s13;
        }
        for (; n < N; ++n) {
            const float* b_row = B + n * K;
            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vb = _mm256_loadu_ps(b_row + k);
                v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, v0);
                v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, v1);
            }
            float s0 = (accumulate ? c0[n] : 0.0f) + hsum256_ps(v0);
            float s1 = (accumulate ? c1[n] : 0.0f) + hsum256_ps(v1);
            for (; k < K; ++k) { s0 += a0[k] * b_row[k]; s1 += a1[k] * b_row[k]; }
            c0[n] = s0; c1[n] = s1;
        }
    }
    for (; m < m_end; ++m) {
        const float* a_row = A + m * K;
        float* c_row = C + m * N;
        size_t n = 0;
        // 1x4 kernel with 2-way K unroll (8 YMM accumulators) for fast M=1 KV-cache decoding
        for (; n + 3 < N; n += 4) {
            const float* b0 = B + n * K;
            const float* b1 = B + (n + 1) * K;
            const float* b2 = B + (n + 2) * K;
            const float* b3 = B + (n + 3) * K;
            __m256 v0a = _mm256_setzero_ps(), v0b = _mm256_setzero_ps();
            __m256 v1a = _mm256_setzero_ps(), v1b = _mm256_setzero_ps();
            __m256 v2a = _mm256_setzero_ps(), v2b = _mm256_setzero_ps();
            __m256 v3a = _mm256_setzero_ps(), v3b = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 15 < K; k += 16) {
                __m256 aa = _mm256_loadu_ps(a_row + k);
                __m256 ab = _mm256_loadu_ps(a_row + k + 8);
                v0a = _mm256_fmadd_ps(aa, _mm256_loadu_ps(b0 + k), v0a);
                v0b = _mm256_fmadd_ps(ab, _mm256_loadu_ps(b0 + k + 8), v0b);
                v1a = _mm256_fmadd_ps(aa, _mm256_loadu_ps(b1 + k), v1a);
                v1b = _mm256_fmadd_ps(ab, _mm256_loadu_ps(b1 + k + 8), v1b);
                v2a = _mm256_fmadd_ps(aa, _mm256_loadu_ps(b2 + k), v2a);
                v2b = _mm256_fmadd_ps(ab, _mm256_loadu_ps(b2 + k + 8), v2b);
                v3a = _mm256_fmadd_ps(aa, _mm256_loadu_ps(b3 + k), v3a);
                v3b = _mm256_fmadd_ps(ab, _mm256_loadu_ps(b3 + k + 8), v3b);
            }
            for (; k + 7 < K; k += 8) {
                __m256 va = _mm256_loadu_ps(a_row + k);
                v0a = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + k), v0a);
                v1a = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + k), v1a);
                v2a = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + k), v2a);
                v3a = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + k), v3a);
            }
            float s0 = (accumulate ? c_row[n] : 0.0f) + hsum256_ps(_mm256_add_ps(v0a, v0b));
            float s1 = (accumulate ? c_row[n + 1] : 0.0f) + hsum256_ps(_mm256_add_ps(v1a, v1b));
            float s2 = (accumulate ? c_row[n + 2] : 0.0f) + hsum256_ps(_mm256_add_ps(v2a, v2b));
            float s3 = (accumulate ? c_row[n + 3] : 0.0f) + hsum256_ps(_mm256_add_ps(v3a, v3b));
            for (; k < K; ++k) {
                const float ak = a_row[k];
                s0 += ak * b0[k]; s1 += ak * b1[k]; s2 += ak * b2[k]; s3 += ak * b3[k];
            }
            c_row[n] = s0; c_row[n + 1] = s1; c_row[n + 2] = s2; c_row[n + 3] = s3;
        }
        for (; n < N; ++n) {
            const float* b_row = B + n * K;
            __m256 vacc = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 7 < K; k += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(b_row + k), vacc);
            }
            float acc = (accumulate ? c_row[n] : 0.0f) + hsum256_ps(vacc);
            for (; k < K; ++k) acc += a_row[k] * b_row[k];
            c_row[n] = acc;
        }
    }
}

static LITYX_TARGET_AVX2_FMA void matmul_tn_worker_avx2(
    const float* A, const float* B, float* C, size_t M, size_t N, size_t K, size_t m_begin, size_t m_end
) {
    constexpr size_t KC = 128;
    for (size_t k0 = 0; k0 < K; k0 += KC) {
        const size_t kend = std::min(K, k0 + KC);
        size_t m = m_begin;
        for (; m + 3 < m_end; m += 4) {
            float* c0 = C + m * N;
            float* c1 = C + (m + 1) * N;
            float* c2 = C + (m + 2) * N;
            float* c3 = C + (m + 3) * N;
            size_t n = 0;
            for (; n + 15 < N; n += 16) {
                __m256 r00 = _mm256_loadu_ps(c0 + n), r01 = _mm256_loadu_ps(c0 + n + 8);
                __m256 r10 = _mm256_loadu_ps(c1 + n), r11 = _mm256_loadu_ps(c1 + n + 8);
                __m256 r20 = _mm256_loadu_ps(c2 + n), r21 = _mm256_loadu_ps(c2 + n + 8);
                __m256 r30 = _mm256_loadu_ps(c3 + n), r31 = _mm256_loadu_ps(c3 + n + 8);
                for (size_t k = k0; k < kend; ++k) {
                    const float* ar = A + k * M + m;
                    const float* br = B + k * N + n;
                    __m256 vb0 = _mm256_loadu_ps(br);
                    __m256 vb1 = _mm256_loadu_ps(br + 8);
                    __m256 va0 = _mm256_set1_ps(ar[0]);
                    __m256 va1 = _mm256_set1_ps(ar[1]);
                    __m256 va2 = _mm256_set1_ps(ar[2]);
                    __m256 va3 = _mm256_set1_ps(ar[3]);
                    r00 = _mm256_fmadd_ps(va0, vb0, r00); r01 = _mm256_fmadd_ps(va0, vb1, r01);
                    r10 = _mm256_fmadd_ps(va1, vb0, r10); r11 = _mm256_fmadd_ps(va1, vb1, r11);
                    r20 = _mm256_fmadd_ps(va2, vb0, r20); r21 = _mm256_fmadd_ps(va2, vb1, r21);
                    r30 = _mm256_fmadd_ps(va3, vb0, r30); r31 = _mm256_fmadd_ps(va3, vb1, r31);
                }
                _mm256_storeu_ps(c0 + n, r00); _mm256_storeu_ps(c0 + n + 8, r01);
                _mm256_storeu_ps(c1 + n, r10); _mm256_storeu_ps(c1 + n + 8, r11);
                _mm256_storeu_ps(c2 + n, r20); _mm256_storeu_ps(c2 + n + 8, r21);
                _mm256_storeu_ps(c3 + n, r30); _mm256_storeu_ps(c3 + n + 8, r31);
            }
            for (; n + 7 < N; n += 8) {
                __m256 r0 = _mm256_loadu_ps(c0 + n), r1 = _mm256_loadu_ps(c1 + n);
                __m256 r2 = _mm256_loadu_ps(c2 + n), r3 = _mm256_loadu_ps(c3 + n);
                for (size_t k = k0; k < kend; ++k) {
                    const float* ar = A + k * M + m;
                    __m256 vb = _mm256_loadu_ps(B + k * N + n);
                    r0 = _mm256_fmadd_ps(_mm256_set1_ps(ar[0]), vb, r0);
                    r1 = _mm256_fmadd_ps(_mm256_set1_ps(ar[1]), vb, r1);
                    r2 = _mm256_fmadd_ps(_mm256_set1_ps(ar[2]), vb, r2);
                    r3 = _mm256_fmadd_ps(_mm256_set1_ps(ar[3]), vb, r3);
                }
                _mm256_storeu_ps(c0 + n, r0); _mm256_storeu_ps(c1 + n, r1);
                _mm256_storeu_ps(c2 + n, r2); _mm256_storeu_ps(c3 + n, r3);
            }
            for (; n < N; ++n) {
                float s0 = c0[n], s1 = c1[n], s2 = c2[n], s3 = c3[n];
                for (size_t k = k0; k < kend; ++k) {
                    const float* ar = A + k * M + m;
                    float bn = B[k * N + n];
                    s0 += ar[0] * bn; s1 += ar[1] * bn; s2 += ar[2] * bn; s3 += ar[3] * bn;
                }
                c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
            }
        }
        for (; m < m_end; ++m) {
            float* c_row = C + m * N;
            size_t n = 0;
            for (; n + 15 < N; n += 16) {
                __m256 r0 = _mm256_loadu_ps(c_row + n), r1 = _mm256_loadu_ps(c_row + n + 8);
                for (size_t k = k0; k < kend; ++k) {
                    __m256 va = _mm256_set1_ps(A[k * M + m]);
                    const float* br = B + k * N + n;
                    r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(br), r0);
                    r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(br + 8), r1);
                }
                _mm256_storeu_ps(c_row + n, r0);
                _mm256_storeu_ps(c_row + n + 8, r1);
            }
            for (; n + 7 < N; n += 8) {
                __m256 r0 = _mm256_loadu_ps(c_row + n);
                for (size_t k = k0; k < kend; ++k) {
                    r0 = _mm256_fmadd_ps(_mm256_set1_ps(A[k * M + m]), _mm256_loadu_ps(B + k * N + n), r0);
                }
                _mm256_storeu_ps(c_row + n, r0);
            }
            for (; n < N; ++n) {
                float acc = c_row[n];
                for (size_t k = k0; k < kend; ++k) acc += A[k * M + m] * B[k * N + n];
                c_row[n] = acc;
            }
        }
    }
}
#endif

static bool try_gpu_gemm_dispatch(
    int op, const float* A, const float* B, float* C,
    size_t M, size_t N, size_t K, bool accumulate, bool use_pool,
    uint64_t engine_uid, uint64_t weights_version, bool cache_b
) {
    auto& cluster = GpuCluster::instance();
    if (cluster.device_count() == 0) return false;
    GpuCluster::GpuDevice* dev = g_tls_gpu_ctx.device;
    bool via_tls = (dev != nullptr && g_tls_gpu_ctx.engine_uid == engine_uid);
    if (!via_tls) {
        if (!use_pool || M < 16) return false;
        dev = cluster.device_at(0);
    }
    if (!dev || M < 8 || N < 16 || K < 16) return false;
    static const uint64_t env_min_ops = parse_env_u64("LITYX_GPU_MIN_OPS", 0ULL);
    const uint64_t default_min = (dev->kind == GpuCluster::BackendKind::OpenCL) ? 2097152ULL : 1048576ULL;
    const uint64_t min_ops = (env_min_ops > 0) ? env_min_ops : (via_tls ? default_min : default_min * 4ULL);
    const uint64_t ops = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    if (ops < min_ops) return false;
    return cluster.gemm(*dev, op, A, B, C, M, N, K, accumulate, engine_uid, weights_version, cache_b);
}

void LityxNeuralEngine::matmul_nn(const float* A, const float* B, float* C,
                                  size_t M, size_t N, size_t K, bool accumulate, bool use_pool, bool use_blas, bool cache_b) {
    if (try_gpu_gemm_dispatch(0, A, B, C, M, N, K, accumulate, use_pool,
                              engine_uid_, weights_version_.load(std::memory_order_relaxed), cache_b)) {
        return;
    }
    if (use_blas && g_cblas_sgemm && (M * N * K >= 262144ULL)) {
        g_cblas_sgemm(101, 111, 111,
                      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                      1.0f, A, static_cast<int>(K), B, static_cast<int>(N),
                      accumulate ? 1.0f : 0.0f, C, static_cast<int>(N));
        return;
    }
    if (!accumulate) {
        std::fill(C, C + M * N, 0.0f);
    }
    const auto& sc = runtime_simd_caps();
    const bool use_avx2 = sc.avx2 && sc.fma;
    constexpr size_t KC = 128;
    auto worker = [&](size_t m_begin, size_t m_end) {
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
        if (use_avx2) {
            matmul_nn_worker_avx2(A, B, C, N, K, m_begin, m_end);
            return;
        }
#else
        (void)use_avx2;
#endif
        for (size_t k0 = 0; k0 < K; k0 += KC) {
            const size_t kend = std::min(K, k0 + KC);
            for (size_t m = m_begin; m < m_end; ++m) {
                const float* a_row = A + m * K;
                float* c_row = C + m * N;
                for (size_t k = k0; k < kend; ++k) {
                    const float ak = a_row[k];
                    const float* b_row = B + k * N;
                    for (size_t n = 0; n < N; ++n) c_row[n] += ak * b_row[n];
                }
            }
        }
    };
    if (use_pool && pool_ && M * N * K >= 131072 && M >= 2) {
        pool_->parallel_for(M, worker);
    } else {
        worker(0, M);
    }
}

void LityxNeuralEngine::matmul_nt(const float* A, const float* B, float* C,
                                  size_t M, size_t N, size_t K, bool accumulate, bool use_pool, bool use_blas, bool cache_b) {
    if (try_gpu_gemm_dispatch(1, A, B, C, M, N, K, accumulate, use_pool,
                              engine_uid_, weights_version_.load(std::memory_order_relaxed), cache_b)) {
        return;
    }
    if (use_blas && g_cblas_sgemm && (M * N * K >= 262144ULL)) {
        g_cblas_sgemm(101, 111, 112,
                      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                      1.0f, A, static_cast<int>(K), B, static_cast<int>(K),
                      accumulate ? 1.0f : 0.0f, C, static_cast<int>(N));
        return;
    }
    const auto& sc = runtime_simd_caps();
    const bool use_avx2 = sc.avx2 && sc.fma;
    auto worker = [&](size_t m_begin, size_t m_end) {
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
        if (use_avx2) {
            matmul_nt_worker_avx2(A, B, C, N, K, accumulate, m_begin, m_end);
            return;
        }
#else
        (void)use_avx2;
#endif
        for (size_t m = m_begin; m < m_end; ++m) {
            const float* a_row = A + m * K;
            float* c_row = C + m * N;
            for (size_t n = 0; n < N; ++n) {
                const float* b_row = B + n * K;
                float acc = accumulate ? c_row[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) acc += a_row[k] * b_row[k];
                c_row[n] = acc;
            }
        }
    };
    if (use_pool && pool_ && M * N * K >= 131072 && M >= 2) {
        pool_->parallel_for(M, worker);
    } else if (use_pool && pool_ && M == 1 && N >= 256 && N * K >= 131072) {
        pool_->parallel_for(N, [&](size_t n_begin, size_t n_end) {
            const size_t n_cnt = n_end - n_begin;
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
            if (use_avx2) {
                matmul_nt_worker_avx2(A, B + n_begin * K, C + n_begin, n_cnt, K, accumulate, 0, 1);
                return;
            }
#endif
            for (size_t n = n_begin; n < n_end; ++n) {
                const float* b_row = B + n * K;
                float acc = accumulate ? C[n] : 0.0f;
                for (size_t k = 0; k < K; ++k) acc += A[k] * b_row[k];
                C[n] = acc;
            }
        });
    } else {
        worker(0, M);
    }
}

void LityxNeuralEngine::matmul_tn(const float* A, const float* B, float* C,
                                  size_t M, size_t N, size_t K, bool accumulate, bool use_pool, bool use_blas, bool cache_b) {
    if (try_gpu_gemm_dispatch(2, A, B, C, M, N, K, accumulate, use_pool,
                              engine_uid_, weights_version_.load(std::memory_order_relaxed), cache_b)) {
        return;
    }
    if (use_blas && g_cblas_sgemm && (M * N * K >= 262144ULL)) {
        g_cblas_sgemm(101, 112, 111,
                      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                      1.0f, A, static_cast<int>(M), B, static_cast<int>(N),
                      accumulate ? 1.0f : 0.0f, C, static_cast<int>(N));
        return;
    }
    if (!accumulate) {
        std::fill(C, C + M * N, 0.0f);
    }
    const auto& sc = runtime_simd_caps();
    const bool use_avx2 = sc.avx2 && sc.fma;
    constexpr size_t KC = 128;
    auto worker = [&](size_t m_begin, size_t m_end) {
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
        if (use_avx2) {
            matmul_tn_worker_avx2(A, B, C, M, N, K, m_begin, m_end);
            return;
        }
#else
        (void)use_avx2;
#endif
        for (size_t k0 = 0; k0 < K; k0 += KC) {
            const size_t kend = std::min(K, k0 + KC);
            for (size_t m = m_begin; m < m_end; ++m) {
                float* c_row = C + m * N;
                for (size_t k = k0; k < kend; ++k) {
                    const float ak = A[k * M + m];
                    const float* b_row = B + k * N;
                    for (size_t n = 0; n < N; ++n) c_row[n] += ak * b_row[n];
                }
            }
        }
    };
    if (use_pool && pool_ && M * N * K >= 131072 && M >= 2) {
        pool_->parallel_for(M, worker);
    } else {
        worker(0, M);
    }
}

// ============================================================================
// Runtime-Dispatched SIMD Vector & Optimizer Helpers (AVX2+FMA / Scalar)
// ============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (LITYX_HAS_X86_TARGET_ATTR || defined(_MSC_VER) || (defined(__AVX2__) && defined(__FMA__)))
#define LITYX_ENABLE_AVX2_FMA_KERNELS 1
#else
#define LITYX_ENABLE_AVX2_FMA_KERNELS 0
#endif

#if LITYX_ENABLE_AVX2_FMA_KERNELS
static LITYX_TARGET_AVX2_FMA void rmsnorm_fwd_row_avx2(
    const float* xr, const float* w, float* nr, size_t D, float eps, float& inv_out
) {
    __m256 vsq = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 vx = _mm256_loadu_ps(xr + d);
        vsq = _mm256_fmadd_ps(vx, vx, vsq);
    }
    float sq = hsum256_ps(vsq);
    for (; d < D; ++d) sq += xr[d] * xr[d];
    float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
    inv_out = inv;
    __m256 vinv = _mm256_set1_ps(inv);
    d = 0;
    for (; d + 7 < D; d += 8) {
        _mm256_storeu_ps(nr + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + d), vinv), _mm256_loadu_ps(w + d)));
    }
    for (; d < D; ++d) nr[d] = xr[d] * inv * w[d];
}

static LITYX_TARGET_AVX2_FMA void rmsnorm_bwd_row_avx2(
    const float* xr, const float* dy, const float* w,
    float* dw, float* dxr, size_t D, float inv, bool accum_dx
) {
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vdot = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 vx = _mm256_loadu_ps(xr + d);
        __m256 vdy = _mm256_loadu_ps(dy + d);
        __m256 vw = _mm256_loadu_ps(w + d);
        __m256 vdw = _mm256_loadu_ps(dw + d);
        vdw = _mm256_fmadd_ps(_mm256_mul_ps(vdy, vx), vinv, vdw);
        _mm256_storeu_ps(dw + d, vdw);
        vdot = _mm256_fmadd_ps(_mm256_mul_ps(vdy, vw), vx, vdot);
    }
    float dot = hsum256_ps(vdot);
    for (; d < D; ++d) {
        dw[d] += dy[d] * xr[d] * inv;
        dot += (dy[d] * w[d]) * xr[d];
    }
    float coeff = dot * inv * inv / static_cast<float>(D);
    __m256 vcoeff = _mm256_set1_ps(coeff);
    d = 0;
    if (accum_dx) {
        for (; d + 7 < D; d += 8) {
            __m256 vdx = _mm256_loadu_ps(dxr + d);
            __m256 term = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(dy + d), _mm256_loadu_ps(w + d)),
                                        _mm256_mul_ps(_mm256_loadu_ps(xr + d), vcoeff));
            _mm256_storeu_ps(dxr + d, _mm256_fmadd_ps(vinv, term, vdx));
        }
        for (; d < D; ++d) dxr[d] += inv * (dy[d] * w[d] - xr[d] * coeff);
    } else {
        for (; d + 7 < D; d += 8) {
            __m256 term = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(dy + d), _mm256_loadu_ps(w + d)),
                                        _mm256_mul_ps(_mm256_loadu_ps(xr + d), vcoeff));
            _mm256_storeu_ps(dxr + d, _mm256_mul_ps(vinv, term));
        }
        for (; d < D; ++d) dxr[d] = inv * (dy[d] * w[d] - xr[d] * coeff);
    }
}

static LITYX_TARGET_AVX2_FMA float vec_dot_avx2(const float* a, const float* b, size_t len) {
    __m256 v = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 7 < len; d += 8) {
        v = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), v);
    }
    float dot = hsum256_ps(v);
    for (; d < len; ++d) dot += a[d] * b[d];
    return dot;
}

static LITYX_TARGET_AVX2_FMA void vec_fmadd_scalar_avx2(float* dst, const float* src, float alpha, size_t len) {
    __m256 va = _mm256_set1_ps(alpha);
    size_t d = 0;
    for (; d + 7 < len; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + d), _mm256_loadu_ps(dst + d)));
    }
    for (; d < len; ++d) dst[d] += alpha * src[d];
}

static LITYX_TARGET_AVX2_FMA void vec_add_avx2(float* dst, const float* a, const float* b, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

static LITYX_TARGET_AVX2_FMA void vec_accum_avx2(float* dst, const float* src, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

static LITYX_TARGET_AVX2_FMA void vec_accum_scaled_avx2(float* dst, const float* src, const float* scale_arr, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(scale_arr + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += src[i] * scale_arr[i];
}

static LITYX_TARGET_AVX2_FMA double vec_scale_norm_sq_avx2(float* dst, float scale, size_t n) {
    __m256 vsc = _mm256_set1_ps(scale);
    __m256d vacc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vd = _mm256_mul_ps(_mm256_loadu_ps(dst + i), vsc);
        _mm256_storeu_ps(dst + i, vd);
        __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vd));
        __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vd, 1));
        vacc = _mm256_fmadd_pd(lo, lo, vacc);
        vacc = _mm256_fmadd_pd(hi, hi, vacc);
    }
    alignas(32) double tmp[4];
    _mm256_storeu_pd(tmp, vacc);
    double sum_sq = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; ++i) {
        float v = dst[i] * scale;
        dst[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    return sum_sq;
}

static LITYX_TARGET_AVX2_FMA double vec_norm_sq_avx2(const float* src, size_t n) {
    __m256d vacc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        vacc = _mm256_fmadd_pd(lo, lo, vacc);
        vacc = _mm256_fmadd_pd(hi, hi, vacc);
    }
    alignas(32) double tmp[4];
    _mm256_storeu_pd(tmp, vacc);
    double sum_sq = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; ++i) {
        double v = static_cast<double>(src[i]);
        sum_sq += v * v;
    }
    return sum_sq;
}

static LITYX_TARGET_AVX2_FMA void softmax_probs_row_avx2(float* pr, size_t n) {
    float max_s = pr[0];
    size_t i = 1;
    if (n >= 8) {
        __m256 vmax = _mm256_loadu_ps(pr);
        for (i = 8; i + 7 < n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(pr + i));
        alignas(32) float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        max_s = tmp[0];
        for (int j = 1; j < 8; ++j) if (tmp[j] > max_s) max_s = tmp[j];
    }
    for (; i < n; ++i) if (pr[i] > max_s) max_s = pr[i];

    __m256 vmax_s = _mm256_set1_ps(max_s);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 ve = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(pr + i), vmax_s));
        _mm256_storeu_ps(pr + i, ve);
        vsum = _mm256_add_ps(vsum, ve);
    }
    float sum_e = hsum256_ps(vsum);
    for (; i < n; ++i) {
        float e = std::exp(pr[i] - max_s);
        pr[i] = e;
        sum_e += e;
    }
    float inv_sum = 1.0f / (sum_e + 1e-12f);
    __m256 vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(pr + i, _mm256_mul_ps(_mm256_loadu_ps(pr + i), vinv));
    }
    for (; i < n; ++i) pr[i] *= inv_sum;
}

static LITYX_TARGET_AVX2_FMA void swiglu_fwd_avx2(
    const float* gate, const float* up, float* silu_gate_out, float* ffn_act_out, size_t n
) {
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vneg = _mm256_set1_ps(-30.0f);
    const __m256 vpos = _mm256_set1_ps(30.0f);
    const __m256 vzero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vc = _mm256_max_ps(vneg, _mm256_min_ps(vpos, vg));
        __m256 vsig = _mm256_div_ps(vone, _mm256_add_ps(vone, exp256_ps(_mm256_sub_ps(vzero, vc))));
        __m256 vsg = _mm256_mul_ps(vg, vsig);
        if (silu_gate_out) _mm256_storeu_ps(silu_gate_out + i, vsg);
        _mm256_storeu_ps(ffn_act_out + i, _mm256_mul_ps(vsg, _mm256_loadu_ps(up + i)));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-std::max(-30.0f, std::min(30.0f, g))));
        float sg = g * sig;
        if (silu_gate_out) silu_gate_out[i] = sg;
        ffn_act_out[i] = sg * up[i];
    }
}

static LITYX_TARGET_AVX2_FMA void swiglu_bwd_avx2(
    const float* gate, const float* up, const float* silu_gate,
    const float* d_ffn_act, float* d_gate, float* d_up, size_t n
) {
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vneg = _mm256_set1_ps(-30.0f);
    const __m256 vpos = _mm256_set1_ps(30.0f);
    const __m256 vzero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vc = _mm256_max_ps(vneg, _mm256_min_ps(vpos, vg));
        __m256 vsig = _mm256_div_ps(vone, _mm256_add_ps(vone, exp256_ps(_mm256_sub_ps(vzero, vc))));
        __m256 vdsilu = _mm256_mul_ps(vsig, _mm256_fmadd_ps(vc, _mm256_sub_ps(vone, vsig), vone));
        __m256 vdf = _mm256_loadu_ps(d_ffn_act + i);
        _mm256_storeu_ps(d_up + i, _mm256_mul_ps(vdf, _mm256_loadu_ps(silu_gate + i)));
        _mm256_storeu_ps(d_gate + i, _mm256_mul_ps(_mm256_mul_ps(vdf, _mm256_loadu_ps(up + i)), vdsilu));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        float gc = std::max(-30.0f, std::min(30.0f, g));
        float sig = 1.0f / (1.0f + std::exp(-gc));
        float dsilu_dg = sig * (1.0f + gc * (1.0f - sig));
        float df = d_ffn_act[i];
        d_up[i] = df * silu_gate[i];
        d_gate[i] = (df * up[i]) * dsilu_dg;
    }
}

static LITYX_TARGET_AVX2_FMA void cross_entropy_row_stats_avx2(
    const float* lr, size_t V, float& out_max_l, float& out_sum_e, float& out_sum_sh, float* out_dlr
) {
    float max_l = lr[0];
    size_t v = 1;
    if (V >= 8) {
        __m256 vmax = _mm256_loadu_ps(lr);
        for (v = 8; v + 7 < V; v += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(lr + v));
        alignas(32) float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        max_l = tmp[0];
        for (int j = 1; j < 8; ++j) if (tmp[j] > max_l) max_l = tmp[j];
    }
    for (; v < V; ++v) if (lr[v] > max_l) max_l = lr[v];

    __m256 vmaxl = _mm256_set1_ps(max_l);
    __m256 vsum_e = _mm256_setzero_ps();
    __m256 vsum_sh = _mm256_setzero_ps();
    v = 0;
    for (; v + 7 < V; v += 8) {
        __m256 vsh = _mm256_sub_ps(_mm256_loadu_ps(lr + v), vmaxl);
        __m256 ve = exp256_ps(vsh);
        if (out_dlr) _mm256_storeu_ps(out_dlr + v, ve);
        vsum_sh = _mm256_add_ps(vsum_sh, vsh);
        vsum_e = _mm256_add_ps(vsum_e, ve);
    }
    float sum_e = hsum256_ps(vsum_e);
    float sum_sh = hsum256_ps(vsum_sh);
    for (; v < V; ++v) {
        float sh = lr[v] - max_l;
        sum_sh += sh;
        float e = std::exp(sh);
        if (out_dlr) out_dlr[v] = e;
        sum_e += e;
    }
    out_max_l = max_l;
    out_sum_e = sum_e;
    out_sum_sh = sum_sh;
}

static LITYX_TARGET_AVX2_FMA void scale_bias_row_avx2(float* dlr, size_t V, float scale, float neg_bias) {
    __m256 vsc = _mm256_set1_ps(scale);
    __m256 vbneg = _mm256_set1_ps(neg_bias);
    size_t v = 0;
    for (; v + 7 < V; v += 8) {
        _mm256_storeu_ps(dlr + v, _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(dlr + v), vsc), vbneg));
    }
    for (; v < V; ++v) dlr[v] = dlr[v] * scale - neg_bias;
}

static LITYX_TARGET_AVX2_FMA void adamw_ema_update_avx2(
    float* w, const float* g, float* m, float* v, float* ema_w, size_t n,
    float clip_scale, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, float ema_decay
) {
    const __m256 vclip = _mm256_set1_ps(clip_scale);
    const __m256 vb1 = _mm256_set1_ps(beta1);
    const __m256 vb1c = _mm256_set1_ps(1.0f - beta1);
    const __m256 vb2 = _mm256_set1_ps(beta2);
    const __m256 vb2c = _mm256_set1_ps(1.0f - beta2);
    const __m256 vibc1 = _mm256_set1_ps(inv_bc1);
    const __m256 vibc2 = _mm256_set1_ps(inv_bc2);
    const __m256 vlr = _mm256_set1_ps(lr);
    const __m256 vwd_f = _mm256_set1_ps(1.0f - lr * wd);
    const __m256 veps = _mm256_set1_ps(eps);
    const __m256 vema = _mm256_set1_ps(ema_decay);
    const __m256 vemac = _mm256_set1_ps(1.0f - ema_decay);
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 gk = _mm256_mul_ps(_mm256_loadu_ps(g + i), vclip);
        __m256 mk = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + i), _mm256_mul_ps(vb1c, gk));
        __m256 vk = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + i), _mm256_mul_ps(vb2c, _mm256_mul_ps(gk, gk)));
        _mm256_storeu_ps(m + i, mk);
        _mm256_storeu_ps(v + i, vk);
        __m256 m_hat = _mm256_mul_ps(mk, vibc1);
        __m256 v_hat = _mm256_mul_ps(vk, vibc2);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(v_hat), veps);
        __m256 wk = _mm256_fnmadd_ps(vlr, _mm256_div_ps(m_hat, denom), _mm256_mul_ps(_mm256_loadu_ps(w + i), vwd_f));
        _mm256_storeu_ps(w + i, wk);
        if (ema_w) {
            __m256 ek = _mm256_fmadd_ps(vema, _mm256_loadu_ps(ema_w + i), _mm256_mul_ps(vemac, wk));
            _mm256_storeu_ps(ema_w + i, ek);
        }
    }
    const float one_b1 = 1.0f - beta1;
    const float one_b2 = 1.0f - beta2;
    const float wd_f = 1.0f - lr * wd;
    const float ema_c = 1.0f - ema_decay;
    for (; i < n; ++i) {
        float gk = g[i] * clip_scale;
        float mk = beta1 * m[i] + one_b1 * gk;
        float vk = beta2 * v[i] + one_b2 * gk * gk;
        m[i] = mk;
        v[i] = vk;
        float m_hat = mk * inv_bc1;
        float v_hat = vk * inv_bc2;
        float wk = w[i] * wd_f - lr * (m_hat / (std::sqrt(v_hat) + eps));
        w[i] = wk;
        if (ema_w) ema_w[i] = ema_decay * ema_w[i] + ema_c * wk;
    }
}
#endif

static inline bool use_avx2_fma_runtime() {
    const auto& c = runtime_simd_caps();
    return c.avx2 && c.fma;
}

static inline void rmsnorm_fwd_row(const float* xr, const float* w, float* nr, size_t D, float eps, float& inv_out) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) {
        rmsnorm_fwd_row_avx2(xr, w, nr, D, eps, inv_out);
        return;
    }
#endif
    float sq = 0.0f;
    for (size_t d = 0; d < D; ++d) sq += xr[d] * xr[d];
    float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
    inv_out = inv;
    for (size_t d = 0; d < D; ++d) nr[d] = xr[d] * inv * w[d];
}

static inline void rmsnorm_bwd_row(const float* xr, const float* dy, const float* w,
                                   float* dw, float* dxr, size_t D, float inv, bool accum_dx) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) {
        rmsnorm_bwd_row_avx2(xr, dy, w, dw, dxr, D, inv, accum_dx);
        return;
    }
#endif
    float dot = 0.0f;
    for (size_t d = 0; d < D; ++d) {
        dw[d] += dy[d] * xr[d] * inv;
        dot += (dy[d] * w[d]) * xr[d];
    }
    float coeff = dot * inv * inv / static_cast<float>(D);
    if (accum_dx) {
        for (size_t d = 0; d < D; ++d) dxr[d] += inv * (dy[d] * w[d] - xr[d] * coeff);
    } else {
        for (size_t d = 0; d < D; ++d) dxr[d] = inv * (dy[d] * w[d] - xr[d] * coeff);
    }
}

static inline float vec_dot_ps(const float* a, const float* b, size_t len) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) return vec_dot_avx2(a, b, len);
#endif
    float dot = 0.0f;
    for (size_t d = 0; d < len; ++d) dot += a[d] * b[d];
    return dot;
}

static inline void vec_fmadd_scalar_ps(float* dst, const float* src, float alpha, size_t len) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { vec_fmadd_scalar_avx2(dst, src, alpha, len); return; }
#endif
    for (size_t d = 0; d < len; ++d) dst[d] += alpha * src[d];
}

static inline void vec_add_ps(float* dst, const float* a, const float* b, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { vec_add_avx2(dst, a, b, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
}

static inline void vec_accum_ps(float* dst, const float* src, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { vec_accum_avx2(dst, src, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

static inline void vec_accum_scaled_ps(float* dst, const float* src, const float* scale_arr, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { vec_accum_scaled_avx2(dst, src, scale_arr, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += src[i] * scale_arr[i];
}

static inline double vec_scale_norm_sq_ps(float* dst, float scale, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) return vec_scale_norm_sq_avx2(dst, scale, n);
#endif
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float v = dst[i] * scale;
        dst[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    return sum_sq;
}

static inline double vec_norm_sq_ps(const float* src, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) return vec_norm_sq_avx2(src, n);
#endif
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(src[i]);
        sum_sq += v * v;
    }
    return sum_sq;
}

static inline void softmax_probs_row(float* pr, size_t n) {
    if (n == 0) return;
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { softmax_probs_row_avx2(pr, n); return; }
#endif
    float max_s = pr[0];
    for (size_t i = 1; i < n; ++i) if (pr[i] > max_s) max_s = pr[i];
    float sum_e = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float e = std::exp(pr[i] - max_s);
        pr[i] = e;
        sum_e += e;
    }
    float inv_sum = 1.0f / (sum_e + 1e-12f);
    for (size_t i = 0; i < n; ++i) pr[i] *= inv_sum;
}

static inline void swiglu_fwd_vec(const float* gate, const float* up, float* silu_gate_out, float* ffn_act_out, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { swiglu_fwd_avx2(gate, up, silu_gate_out, ffn_act_out, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-std::max(-30.0f, std::min(30.0f, g))));
        float sg = g * sig;
        if (silu_gate_out) silu_gate_out[i] = sg;
        ffn_act_out[i] = sg * up[i];
    }
}

static inline void swiglu_bwd_vec(const float* gate, const float* up, const float* silu_gate,
                                  const float* d_ffn_act, float* d_gate, float* d_up, size_t n) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { swiglu_bwd_avx2(gate, up, silu_gate, d_ffn_act, d_gate, d_up, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float gc = std::max(-30.0f, std::min(30.0f, g));
        float sig = 1.0f / (1.0f + std::exp(-gc));
        float dsilu_dg = sig * (1.0f + gc * (1.0f - sig));
        float df = d_ffn_act[i];
        d_up[i] = df * silu_gate[i];
        d_gate[i] = (df * up[i]) * dsilu_dg;
    }
}

static inline void cross_entropy_row_stats(const float* lr, size_t V,
                                           float& out_max_l, float& out_sum_e, float& out_sum_sh, float* out_dlr) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { cross_entropy_row_stats_avx2(lr, V, out_max_l, out_sum_e, out_sum_sh, out_dlr); return; }
#endif
    float max_l = lr[0];
    for (size_t v = 1; v < V; ++v) if (lr[v] > max_l) max_l = lr[v];
    float sum_e = 0.0f, sum_sh = 0.0f;
    for (size_t v = 0; v < V; ++v) {
        float sh = lr[v] - max_l;
        sum_sh += sh;
        float e = std::exp(sh);
        if (out_dlr) out_dlr[v] = e;
        sum_e += e;
    }
    out_max_l = max_l;
    out_sum_e = sum_e;
    out_sum_sh = sum_sh;
}

static inline void scale_bias_row_ps(float* dlr, size_t V, float scale, float neg_bias) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if (use_avx2_fma_runtime()) { scale_bias_row_avx2(dlr, V, scale, neg_bias); return; }
#endif
    for (size_t v = 0; v < V; ++v) dlr[v] = dlr[v] * scale - neg_bias;
}

static inline void adamw_ema_update_array(
    float* w, const float* g, float* m, float* v, float* ema_w, size_t n,
    float clip_scale, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, float ema_decay,
    const float* anchor_w = nullptr, float anchor_wd = 0.0f
) {
#if LITYX_ENABLE_AVX2_FMA_KERNELS
    if ((!anchor_w || anchor_wd <= 0.0f) && use_avx2_fma_runtime()) {
        adamw_ema_update_avx2(w, g, m, v, ema_w, n, clip_scale, beta1, beta2, inv_bc1, inv_bc2, lr, wd, eps, ema_decay);
        return;
    }
#endif
    const float one_b1 = 1.0f - beta1;
    const float one_b2 = 1.0f - beta2;
    const float wd_f = 1.0f - lr * wd;
    const float awd_f = lr * anchor_wd;
    const bool use_anchor = (anchor_w != nullptr && anchor_wd > 0.0f);
    const float ema_c = 1.0f - ema_decay;
    for (size_t i = 0; i < n; ++i) {
        float gk = g[i] * clip_scale;
        float mk = beta1 * m[i] + one_b1 * gk;
        float vk = beta2 * v[i] + one_b2 * gk * gk;
        m[i] = mk;
        v[i] = vk;
        float m_hat = mk * inv_bc1;
        float v_hat = vk * inv_bc2;
        float step_val = lr * (m_hat / (std::sqrt(v_hat) + eps));
        float wk = use_anchor
            ? (w[i] - awd_f * (w[i] - anchor_w[i]) - step_val)
            : (w[i] * wd_f - step_val);
        w[i] = wk;
        if (ema_w) ema_w[i] = ema_decay * ema_w[i] + ema_c * wk;
    }
}

double LityxNeuralEngine::forward_backward_seq(
    const std::vector<uint32_t>& tokens,
    size_t prompt_len,
    SeqWorkspace& ws,
    std::vector<float>& d_tok_emb,
    std::vector<LayerGrads>& d_layers,
    std::vector<float>& d_rms_final,
    float label_smoothing,
    float dropout_rate,
    uint64_t drop_seed,
    bool use_pool,
    const std::vector<uint8_t>* loss_mask
) {
    const size_t T = std::min<size_t>(tokens.size(), cfg_.max_seq_len);
    if (T < 2) return 0.0;
    const size_t D = cfg_.d_model;
    const size_t H = cfg_.n_heads;
    const size_t HD = D / H;
    const size_t HALF = HD / 2;
    const size_t F = cfg_.d_ff;
    const size_t V = cfg_.vocab_size;
    const size_t L = cfg_.n_layers;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool has_loss_mask = (loss_mask != nullptr && !loss_mask->empty());

    ws.ensure(T, D, H, F, V, L);
    const bool use_drop = (dropout_rate > 0.001f);
    const float keep_p = 1.0f - std::min(0.45f, dropout_rate);
    const float inv_keep = 1.0f / keep_p;
    const uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(0xFFFFFFFFU));
    uint64_t rng_st = drop_seed ^ 0x9E3779B97F4A7C15ULL;

    // 1. Embedding lookup + optional inverted dropout
    for (size_t t = 0; t < T; ++t) {
        uint32_t tid = tokens[t] < V ? tokens[t] : 0;
        const float* src = tok_emb_.data() + static_cast<size_t>(tid) * D;
        float* dst = ws.x.data() + t * D;
        if (use_drop) {
            float* dm = ws.emb_drop_mask.data() + t * D;
            for (size_t d = 0; d < D; ++d) {
                float m = ((xorshift64(rng_st) & 0xFFFFFFFFU) < drop_thresh) ? inv_keep : 0.0f;
                dm[d] = m;
                dst[d] = src[d] * m;
            }
        } else {
            std::memcpy(dst, src, D * sizeof(float));
        }
    }

    // 2. Transformer layers forward
    for (size_t l = 0; l < L; ++l) {
        const auto& lw = layers_[l];
        auto& ac = ws.acts[l];
        std::memcpy(ac.x_in.data(), ws.x.data(), T * D * sizeof(float));

        for (size_t t = 0; t < T; ++t) {
            rmsnorm_fwd_row(ac.x_in.data() + t * D, lw.rms_att.data(),
                            ac.x_norm1.data() + t * D, D, cfg_.norm_eps, ac.inv_rms1[t]);
        }

        matmul_nt(ac.x_norm1.data(), lw.wq.data(), ac.q.data(), T, D, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm1.data(), lw.wk.data(), ac.k.data(), T, D, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm1.data(), lw.wv.data(), ac.v.data(), T, D, D, false, use_pool, true, true);

        // RoPE on Q & K
        for (size_t t = 0; t < T; ++t) {
            const float* cs = rope_cos_.data() + t * HALF;
            const float* sn = rope_sin_.data() + t * HALF;
            for (size_t h = 0; h < H; ++h) {
                float* qh = ac.q.data() + t * D + h * HD;
                float* kh = ac.k.data() + t * D + h * HD;
                for (size_t i = 0; i < HALF; ++i) {
                    float c = cs[i], s = sn[i];
                    float q0 = qh[2 * i], q1 = qh[2 * i + 1];
                    qh[2 * i] = q0 * c - q1 * s;
                    qh[2 * i + 1] = q0 * s + q1 * c;
                    float k0 = kh[2 * i], k1 = kh[2 * i + 1];
                    kh[2 * i] = k0 * c - k1 * s;
                    kh[2 * i + 1] = k0 * s + k1 * c;
                }
            }
        }

        // Vectorized Causal Multi-Head Self-Attention (O(T) row buffer, hoisted head pointers)
        std::memset(ac.attn_ctx.data(), 0, T * D * sizeof(float));
        for (size_t h = 0; h < H; ++h) {
            const size_t h_off = h * HD;
            const float* q_hbase = ac.q.data() + h_off;
            const float* k_hbase = ac.k.data() + h_off;
            const float* v_hbase = ac.v.data() + h_off;
            float* out_hbase = ac.attn_ctx.data() + h_off;
            for (size_t t = 0; t < T; ++t) {
                const float* qh = q_hbase + t * D;
                float* pr = ws.attn_row_probs.data();
                const float* ks = k_hbase;
                for (size_t s = 0; s <= t; ++s, ks += D) {
                    pr[s] = vec_dot_ps(qh, ks, HD) * attn_scale;
                }
                softmax_probs_row(pr, t + 1);
                float* out_h = out_hbase + t * D;
                const float* vs = v_hbase;
                for (size_t sp = 0; sp <= t; ++sp, vs += D) {
                    vec_fmadd_scalar_ps(out_h, vs, pr[sp], HD);
                }
            }
        }

        // Output projection + Residual Dropout
        matmul_nt(ac.attn_ctx.data(), lw.wo.data(), ws.attn_proj.data(), T, D, D, false, use_pool, true, true);
        if (use_drop) {
            for (size_t i = 0; i < T * D; ++i) {
                float m = ((xorshift64(rng_st) & 0xFFFFFFFFU) < drop_thresh) ? inv_keep : 0.0f;
                ac.drop_att[i] = m;
                ac.x_mid[i] = ac.x_in[i] + ws.attn_proj[i] * m;
            }
        } else {
            vec_add_ps(ac.x_mid.data(), ac.x_in.data(), ws.attn_proj.data(), T * D);
        }

        // Pre-FFN RMSNorm
        for (size_t t = 0; t < T; ++t) {
            rmsnorm_fwd_row(ac.x_mid.data() + t * D, lw.rms_ffn.data(),
                            ac.x_norm2.data() + t * D, D, cfg_.norm_eps, ac.inv_rms2[t]);
        }

        // Runtime-SIMD SwiGLU FFN
        matmul_nt(ac.x_norm2.data(), lw.w_gate.data(), ac.gate.data(), T, F, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm2.data(), lw.w_up.data(), ac.up.data(), T, F, D, false, use_pool, true, true);
        swiglu_fwd_vec(ac.gate.data(), ac.up.data(), ac.silu_gate.data(), ac.ffn_act.data(), T * F);
        matmul_nt(ac.ffn_act.data(), lw.w_down.data(), ws.ffn_out.data(), T, D, F, false, use_pool, true, true);

        if (use_drop) {
            for (size_t i = 0; i < T * D; ++i) {
                float m = ((xorshift64(rng_st) & 0xFFFFFFFFU) < drop_thresh) ? inv_keep : 0.0f;
                ac.drop_ffn[i] = m;
                ws.x[i] = ac.x_mid[i] + ws.ffn_out[i] * m;
            }
        } else {
            vec_add_ps(ws.x.data(), ac.x_mid.data(), ws.ffn_out.data(), T * D);
        }
    }

    // 3. Final RMSNorm
    std::memcpy(ws.x_before_final.data(), ws.x.data(), T * D * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        rmsnorm_fwd_row(ws.x_before_final.data() + t * D, rms_final_.data(),
                        ws.x_final.data() + t * D, D, cfg_.norm_eps, ws.inv_rms_final[t]);
    }

    // 4. Tied LM Head Logits & Exact Vectorized 1-log Weighted Cross-Entropy Loss
    // Compute pos_weights first so we skip leading/trailing zero-weight prompt tokens in LM-head GEMMs
    // (mathematically identical, ~30-50% faster on the largest T*V*D matmul).
    const size_t Tm1 = T - 1;
    float total_w = 0.0f;
    size_t active_beg = Tm1;
    size_t active_end = 0;
    for (size_t t = 0; t < Tm1; ++t) {
        uint32_t target = tokens[t + 1];
        float pw = 0.0f;
        if (target == BpeTokenizer::TOK_PAD) {
            pw = 0.0f;
        } else if (has_loss_mask && (t + 1) < loss_mask->size()) {
            pw = ((*loss_mask)[t + 1] != 0) ? 1.0f : 0.0f;
        } else if (t + 1 < prompt_len) {
            pw = 0.0f; // Match eval_loss_seq (0.0) so train and val losses are directly comparable
        } else {
            pw = 1.0f;
        }
        ws.pos_weights[t] = pw;
        if (pw > 0.0f) {
            total_w += pw;
            if (t < active_beg) active_beg = t;
            active_end = t + 1;
        }
    }
    if (total_w <= 0.0f || active_beg >= active_end) return 0.0;
    const size_t M_active = active_end - active_beg;

    matmul_nt(ws.x_final.data() + active_beg * D, tok_emb_.data(),
              ws.logits.data() + active_beg * V, M_active, V, D, false, use_pool, true, true);

    double seq_loss = 0.0;
    const float ls_other = label_smoothing / static_cast<float>(V);
    const float ls_target = 1.0f - label_smoothing + ls_other;

    // Match CUDA sqrt-damped length balancing for gradients while keeping reported seq_loss unweighted
    const float len_scale = std::min(1.80f, std::max(0.45f, std::sqrt(total_w / 32.0f)));
    for (size_t t = active_beg; t < active_end; ++t) {
        float w_loss = ws.pos_weights[t] / total_w;
        float w = w_loss * len_scale;
        float* dlr = ws.d_logits.data() + t * V;
        if (w_loss <= 0.0f) {
            std::memset(dlr, 0, V * sizeof(float));
            continue;
        }
        const float* lr = ws.logits.data() + t * V;
        float max_l = 0.0f, sum_e = 0.0f, sum_shifted = 0.0f;
        cross_entropy_row_stats(lr, V, max_l, sum_e, sum_shifted, dlr);

        float inv_s = 1.0f / (sum_e + 1e-12f);
        uint32_t target = tokens[t + 1] < V ? tokens[t + 1] : 0;

        float log_z = std::log(sum_e + 1e-12f);
        float log_z_full = max_l + log_z;
        float tgt_sh = lr[target] - max_l;
        float mean_sh = sum_shifted / static_cast<float>(V);
        double nll = static_cast<double>(log_z) -
                     (1.0 - static_cast<double>(label_smoothing)) * static_cast<double>(tgt_sh) -
                     static_cast<double>(label_smoothing) * static_cast<double>(mean_sh);
        if (nll < 0.0) nll = 0.0;

        // Logit Z-loss regularization (1e-4 * (log Z)^2) prevents logit drift & improves f16 stability
        constexpr float Z_LOSS_COEFF = 1.0e-4f;
        const float z_clamp = std::max(-15.0f, std::min(15.0f, log_z_full));
        const float z_grad_factor = 1.0f + 2.0f * Z_LOSS_COEFF * z_clamp;
        const float base_neg = w * ls_other;
        const float w_inv_s = w * inv_s * z_grad_factor;
        scale_bias_row_ps(dlr, V, w_inv_s, base_neg);
        dlr[target] -= w * (ls_target - ls_other);
        const double z_loss = static_cast<double>(Z_LOSS_COEFF) * static_cast<double>(z_clamp) * static_cast<double>(z_clamp);
        seq_loss += static_cast<double>(w_loss) * (nll + z_loss);
    }

    // 5. LM Head Backward (active span only; zero-weight rows stay identically 0)
    std::memset(ws.dx_final.data(), 0, T * D * sizeof(float));
    matmul_nn(ws.d_logits.data() + active_beg * V, tok_emb_.data(),
              ws.dx_final.data() + active_beg * D, M_active, D, V, false, use_pool, true, true);
    matmul_tn(ws.d_logits.data() + active_beg * V, ws.x_final.data() + active_beg * D,
              d_tok_emb.data(), V, D, M_active, true, use_pool, true, false);

    // 6. Final RMSNorm Backward
    for (size_t t = 0; t < T; ++t) {
        rmsnorm_bwd_row(ws.x_before_final.data() + t * D, ws.dx_final.data() + t * D,
                        rms_final_.data(), d_rms_final.data(), ws.dx.data() + t * D,
                        D, ws.inv_rms_final[t], false);
    }

    // 7. Reverse Transformer Layers Backward
    for (size_t li = L; li-- > 0;) {
        const auto& lw = layers_[li];
        auto& gl = d_layers[li];
        const auto& ac = ws.acts[li];

        std::memcpy(ws.d_x_mid.data(), ws.dx.data(), T * D * sizeof(float));
        if (use_drop) {
            for (size_t i = 0; i < T * D; ++i) ws.dx[i] *= ac.drop_ffn[i];
        }

        // FFN down backward
        matmul_nn(ws.dx.data(), lw.w_down.data(), ws.d_ffn_act.data(), T, F, D, false, use_pool, true, true);
        matmul_tn(ws.dx.data(), ac.ffn_act.data(), gl.w_down.data(), D, F, T, true, use_pool, true, false);

        // Runtime-SIMD SwiGLU backward
        swiglu_bwd_vec(ac.gate.data(), ac.up.data(), ac.silu_gate.data(),
                       ws.d_ffn_act.data(), ws.d_gate.data(), ws.d_up.data(), T * F);

        matmul_tn(ws.d_gate.data(), ac.x_norm2.data(), gl.w_gate.data(), F, D, T, true, use_pool, true, false);
        matmul_tn(ws.d_up.data(), ac.x_norm2.data(), gl.w_up.data(), F, D, T, true, use_pool, true, false);
        matmul_nn(ws.d_gate.data(), lw.w_gate.data(), ws.d_x_norm2.data(), T, D, F, false, use_pool, true, true);
        matmul_nn(ws.d_up.data(), lw.w_up.data(), ws.d_x_norm2.data(), T, D, F, true, use_pool, true, true);

        for (size_t t = 0; t < T; ++t) {
            rmsnorm_bwd_row(ac.x_mid.data() + t * D, ws.d_x_norm2.data() + t * D,
                            lw.rms_ffn.data(), gl.rms_ffn.data(), ws.d_x_mid.data() + t * D,
                            D, ac.inv_rms2[t], true);
        }

        // Residual around Attn
        std::memcpy(ws.dx.data(), ws.d_x_mid.data(), T * D * sizeof(float));
        if (use_drop) {
            for (size_t i = 0; i < T * D; ++i) ws.d_x_mid[i] *= ac.drop_att[i];
        }

        matmul_nn(ws.d_x_mid.data(), lw.wo.data(), ws.d_ctx.data(), T, D, D, false, use_pool, true, true);
        matmul_tn(ws.d_x_mid.data(), ac.attn_ctx.data(), gl.wo.data(), D, D, T, true, use_pool, true, false);

        std::memset(ws.d_q.data(), 0, T * D * sizeof(float));
        std::memset(ws.d_k.data(), 0, T * D * sizeof(float));
        std::memset(ws.d_v.data(), 0, T * D * sizeof(float));

        // Recompute attention probabilities on the fly per (h, t) row (O(T) scratch memory, hoisted pointers)
        for (size_t h = 0; h < H; ++h) {
            const size_t h_off = h * HD;
            const float* q_hbase = ac.q.data() + h_off;
            const float* k_hbase = ac.k.data() + h_off;
            const float* v_hbase = ac.v.data() + h_off;
            const float* dout_hbase = ws.d_ctx.data() + h_off;
            float* dq_hbase = ws.d_q.data() + h_off;
            float* dk_hbase = ws.d_k.data() + h_off;
            float* dv_hbase = ws.d_v.data() + h_off;
            for (size_t t = 0; t < T; ++t) {
                const float* d_outh = dout_hbase + t * D;
                const float* qh = q_hbase + t * D;
                float* dqh = dq_hbase + t * D;
                float* pr = ws.attn_row_probs.data();

                const float* ks = k_hbase;
                for (size_t s = 0; s <= t; ++s, ks += D) {
                    pr[s] = vec_dot_ps(qh, ks, HD) * attn_scale;
                }
                softmax_probs_row(pr, t + 1);

                float row_dot = 0.0f;
                const float* vs = v_hbase;
                float* dvs = dv_hbase;
                for (size_t s = 0; s <= t; ++s, vs += D, dvs += D) {
                    float p = pr[s];
                    float dp = vec_dot_ps(d_outh, vs, HD);
                    vec_fmadd_scalar_ps(dvs, d_outh, p, HD);
                    ws.d_probs[s] = dp;
                    row_dot += p * dp;
                }

                ks = k_hbase;
                float* dks = dk_hbase;
                for (size_t s = 0; s <= t; ++s, ks += D, dks += D) {
                    float dscore = pr[s] * (ws.d_probs[s] - row_dot) * attn_scale;
                    vec_fmadd_scalar_ps(dqh, ks, dscore, HD);
                    vec_fmadd_scalar_ps(dks, qh, dscore, HD);
                }
            }
        }

        // RoPE inverse rotation backward
        for (size_t t = 0; t < T; ++t) {
            const float* cs = rope_cos_.data() + t * HALF;
            const float* sn = rope_sin_.data() + t * HALF;
            for (size_t h = 0; h < H; ++h) {
                float* dqh = ws.d_q.data() + t * D + h * HD;
                float* dkh = ws.d_k.data() + t * D + h * HD;
                for (size_t i = 0; i < HALF; ++i) {
                    float c = cs[i], s = sn[i];
                    float dq0p = dqh[2 * i], dq1p = dqh[2 * i + 1];
                    dqh[2 * i] = dq0p * c + dq1p * s;
                    dqh[2 * i + 1] = -dq0p * s + dq1p * c;
                    float dk0p = dkh[2 * i], dk1p = dkh[2 * i + 1];
                    dkh[2 * i] = dk0p * c + dk1p * s;
                    dkh[2 * i + 1] = -dk0p * s + dk1p * c;
                }
            }
        }

        matmul_tn(ws.d_q.data(), ac.x_norm1.data(), gl.wq.data(), D, D, T, true, use_pool, true, false);
        matmul_tn(ws.d_k.data(), ac.x_norm1.data(), gl.wk.data(), D, D, T, true, use_pool, true, false);
        matmul_tn(ws.d_v.data(), ac.x_norm1.data(), gl.wv.data(), D, D, T, true, use_pool, true, false);

        matmul_nn(ws.d_q.data(), lw.wq.data(), ws.d_x_norm1.data(), T, D, D, false, use_pool, true, true);
        matmul_nn(ws.d_k.data(), lw.wk.data(), ws.d_x_norm1.data(), T, D, D, true, use_pool, true, true);
        matmul_nn(ws.d_v.data(), lw.wv.data(), ws.d_x_norm1.data(), T, D, D, true, use_pool, true, true);

        for (size_t t = 0; t < T; ++t) {
            rmsnorm_bwd_row(ac.x_in.data() + t * D, ws.d_x_norm1.data() + t * D,
                            lw.rms_att.data(), gl.rms_att.data(), ws.dx.data() + t * D,
                            D, ac.inv_rms1[t], true);
        }
    }

    // 8. Embedding gradient accumulation
    for (size_t t = 0; t < T; ++t) {
        uint32_t tid = tokens[t] < V ? tokens[t] : 0;
        float* dst = d_tok_emb.data() + static_cast<size_t>(tid) * D;
        const float* src = ws.dx.data() + t * D;
        if (use_drop) {
            vec_accum_scaled_ps(dst, src, ws.emb_drop_mask.data() + t * D, D);
        } else {
            vec_accum_ps(dst, src, D);
        }
    }

    return seq_loss;
}

double LityxNeuralEngine::eval_loss_seq(
    const std::vector<uint32_t>& tokens,
    size_t prompt_len,
    SeqWorkspace& ws,
    float label_smoothing,
    bool use_pool,
    const std::vector<uint8_t>* loss_mask
) {
    const size_t T = std::min<size_t>(tokens.size(), cfg_.max_seq_len);
    if (T < 2) return 0.0;
    const size_t D = cfg_.d_model;
    const size_t H = cfg_.n_heads;
    const size_t HD = D / H;
    const size_t HALF = HD / 2;
    const size_t F = cfg_.d_ff;
    const size_t V = cfg_.vocab_size;
    const size_t L = cfg_.n_layers;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool has_loss_mask = (loss_mask != nullptr && !loss_mask->empty());

    ws.ensure(T, D, H, F, V, L);
    for (size_t t = 0; t < T; ++t) {
        uint32_t tid = tokens[t] < V ? tokens[t] : 0;
        std::memcpy(ws.x.data() + t * D, tok_emb_.data() + static_cast<size_t>(tid) * D, D * sizeof(float));
    }

    for (size_t l = 0; l < L; ++l) {
        const auto& lw = layers_[l];
        auto& ac = ws.acts[l];
        for (size_t t = 0; t < T; ++t) {
            float dummy_inv = 0.0f;
            rmsnorm_fwd_row(ws.x.data() + t * D, lw.rms_att.data(), ac.x_norm1.data() + t * D, D, cfg_.norm_eps, dummy_inv);
        }
        matmul_nt(ac.x_norm1.data(), lw.wq.data(), ac.q.data(), T, D, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm1.data(), lw.wk.data(), ac.k.data(), T, D, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm1.data(), lw.wv.data(), ac.v.data(), T, D, D, false, use_pool, true, true);

        for (size_t t = 0; t < T; ++t) {
            const float* cs = rope_cos_.data() + t * HALF;
            const float* sn = rope_sin_.data() + t * HALF;
            for (size_t h = 0; h < H; ++h) {
                float* qh = ac.q.data() + t * D + h * HD;
                float* kh = ac.k.data() + t * D + h * HD;
                for (size_t i = 0; i < HALF; ++i) {
                    float c = cs[i], s = sn[i];
                    float q0 = qh[2 * i], q1 = qh[2 * i + 1];
                    qh[2 * i] = q0 * c - q1 * s; qh[2 * i + 1] = q0 * s + q1 * c;
                    float k0 = kh[2 * i], k1 = kh[2 * i + 1];
                    kh[2 * i] = k0 * c - k1 * s; kh[2 * i + 1] = k0 * s + k1 * c;
                }
            }
        }
        std::memset(ac.attn_ctx.data(), 0, T * D * sizeof(float));
        for (size_t h = 0; h < H; ++h) {
            for (size_t t = 0; t < T; ++t) {
                const float* qh = ac.q.data() + t * D + h * HD;
                float* pr = ws.attn_row_probs.data();
                for (size_t s = 0; s <= t; ++s) {
                    pr[s] = vec_dot_ps(qh, ac.k.data() + s * D + h * HD, HD) * attn_scale;
                }
                softmax_probs_row(pr, t + 1);
                float* out_h = ac.attn_ctx.data() + t * D + h * HD;
                for (size_t sp = 0; sp <= t; ++sp) {
                    vec_fmadd_scalar_ps(out_h, ac.v.data() + sp * D + h * HD, pr[sp], HD);
                }
            }
        }
        matmul_nt(ac.attn_ctx.data(), lw.wo.data(), ws.attn_proj.data(), T, D, D, false, use_pool, true, true);
        vec_add_ps(ac.x_mid.data(), ws.x.data(), ws.attn_proj.data(), T * D);

        for (size_t t = 0; t < T; ++t) {
            float dummy_inv = 0.0f;
            rmsnorm_fwd_row(ac.x_mid.data() + t * D, lw.rms_ffn.data(), ac.x_norm2.data() + t * D, D, cfg_.norm_eps, dummy_inv);
        }
        matmul_nt(ac.x_norm2.data(), lw.w_gate.data(), ac.gate.data(), T, F, D, false, use_pool, true, true);
        matmul_nt(ac.x_norm2.data(), lw.w_up.data(), ac.up.data(), T, F, D, false, use_pool, true, true);
        swiglu_fwd_vec(ac.gate.data(), ac.up.data(), nullptr, ac.ffn_act.data(), T * F);
        matmul_nt(ac.ffn_act.data(), lw.w_down.data(), ws.ffn_out.data(), T, D, F, false, use_pool, true, true);
        vec_add_ps(ws.x.data(), ac.x_mid.data(), ws.ffn_out.data(), T * D);
    }

    for (size_t t = 0; t < T; ++t) {
        float dummy_inv = 0.0f;
        rmsnorm_fwd_row(ws.x.data() + t * D, rms_final_.data(), ws.x_final.data() + t * D, D, cfg_.norm_eps, dummy_inv);
    }
    const size_t Tm1 = T - 1;
    float total_w = 0.0f;
    size_t active_beg = Tm1;
    size_t active_end = 0;
    for (size_t t = 0; t < Tm1; ++t) {
        uint32_t target = tokens[t + 1];
        float pw = 0.0f;
        if (target == BpeTokenizer::TOK_PAD) {
            pw = 0.0f;
        } else if (has_loss_mask && (t + 1) < loss_mask->size()) {
            pw = ((*loss_mask)[t + 1] != 0) ? 1.0f : 0.0f;
        } else if (t + 1 < prompt_len) {
            pw = 0.0f;
        } else {
            pw = 1.0f;
        }
        ws.pos_weights[t] = pw;
        if (pw > 0.0f) {
            total_w += pw;
            if (t < active_beg) active_beg = t;
            active_end = t + 1;
        }
    }
    if (total_w <= 0.0f || active_beg >= active_end) return 0.0;
    const size_t M_active = active_end - active_beg;

    matmul_nt(ws.x_final.data() + active_beg * D, tok_emb_.data(),
              ws.logits.data() + active_beg * V, M_active, V, D, false, use_pool, true, true);

    double seq_loss = 0.0;
    for (size_t t = active_beg; t < active_end; ++t) {
        float w = ws.pos_weights[t] / total_w;
        if (w <= 0.0f) continue;
        const float* lr = ws.logits.data() + t * V;
        float max_l = 0.0f, sum_e = 0.0f, sum_sh = 0.0f;
        cross_entropy_row_stats(lr, V, max_l, sum_e, sum_sh, nullptr);
        uint32_t target = tokens[t + 1] < V ? tokens[t + 1] : 0;
        double nll = static_cast<double>(std::log(sum_e + 1e-12f)) -
                     (1.0 - static_cast<double>(label_smoothing)) * static_cast<double>(lr[target] - max_l) -
                     static_cast<double>(label_smoothing) * static_cast<double>(sum_sh / static_cast<float>(V));
        if (nll < 0.0) nll = 0.0;
        seq_loss += static_cast<double>(w) * nll;
    }
    return seq_loss;
}

// ============================================================================
// Multi-Candidate Auto-Search & Zero-Memorization Training Pipeline
// ============================================================================
std::vector<AutoHyperParams> LityxNeuralEngine::build_search_candidates(const DatasetStats& stats) const {
    const size_t rows = std::max<size_t>(1, stats.rows);
    const size_t est_tokens = std::max<size_t>(rows * 32, stats.est_tokens);
    const bool is_auto = (preset_ != "nano" && preset_ != "micro" && preset_ != "small" &&
                          preset_ != "medium" && preset_ != "large" && preset_ != "xl");

    struct ArchSpec { uint32_t L, D, H, FF_mult_num, FF_mult_den, seq_cap, v_cap; const char* name; };
    std::vector<ArchSpec> archs;
    archs.reserve(16);
    if (!is_auto) {
        ArchSpec a{3, 128, 4, 5, 2, 192, 640, "custom"};
        if (preset_ == "nano")        a = {2, 96,   4, 8,  3, 192,  640,  "nano"};
        else if (preset_ == "micro")  a = {3, 144,  4, 8,  3, 256,  896,  "micro"};
        else if (preset_ == "small")  a = {4, 256,  8, 5,  2, 384,  1536, "small"};
        else if (preset_ == "medium") a = {8, 512,  8, 5,  2, 512,  3072, "medium"};
        else if (preset_ == "large")  a = {12, 768, 12, 8, 3, 768,  4096, "large"};
        else if (preset_ == "xl")     a = {16, 1024, 16, 11, 4, 1024, 6144, "xl"};
        archs.push_back(a);
        // Add distinct FFN-ratio variants (2x, 2.5x, 2.67x, 3x) around the requested preset
        ArchSpec f2 = a; f2.FF_mult_num = 2; f2.FF_mult_den = 1; f2.name = "ff2x";
        ArchSpec f25 = a; f25.FF_mult_num = 5; f25.FF_mult_den = 2; f25.name = "ff2.5x";
        ArchSpec f267 = a; f267.FF_mult_num = 8; f267.FF_mult_den = 3; f267.name = "ff2.7x";
        ArchSpec f3 = a; f3.FF_mult_num = 3; f3.FF_mult_den = 1; f3.name = "ff3x";
        archs.push_back(f2);
        archs.push_back(f25);
        archs.push_back(f267);
        archs.push_back(f3);
    } else if (rows <= 1500) {
        archs = {
            {2, 96,  4, 8, 3, 192,  640,  "tiny-2L"},
            {2, 128, 4, 5, 2, 224,  768,  "fast-2L"},
            {3, 128, 4, 5, 2, 256,  896,  "bal-3L"},
            {3, 160, 4, 5, 2, 256,  1024, "mid-3L"},
            {3, 192, 6, 8, 3, 288,  1280, "swift-3L"},
            {4, 160, 4, 13, 5, 288, 1152, "rich-4L"},
            {4, 192, 6, 8, 3, 320,  1280, "pro-4L"},
            {4, 256, 8, 5, 2, 384,  1792, "deep-4L"},
            {5, 192, 6, 5, 2, 384,  1536, "tall-5L"},
            {6, 256, 8, 8, 3, 448,  2048, "narrow-6L"},
            {6, 320, 8, 14, 5, 512, 2560, "large-6L"},
            {8, 384, 8, 8, 3, 576,  3072, "ultra-8L"},
        };
    } else if (rows <= 4000) {
        archs = {
            {3, 128, 4, 5, 2, 256,  1536, "nano-3L"},
            {3, 160, 4, 5, 2, 288,  2048, "eco-3L"},
            {4, 160, 4, 5, 2, 320,  2048, "compact-4L"},
            {3, 192, 6, 8, 3, 320,  2560, "swift-3L"},
            {4, 192, 6, 8, 3, 352,  2560, "lean-4L"},
            {3, 256, 8, 5, 2, 352,  2560, "compact-3L"},
            {4, 256, 8, 5, 2, 384,  3072, "fast-4L"},
            {4, 256, 8, 3, 1, 384,  3072, "ff3-4L"},
            {5, 256, 8, 5, 2, 416,  3584, "mid-5L"},
            {4, 320, 8, 5, 2, 416,  3584, "wide-4L"},
            {6, 256, 8, 5, 2, 448,  3584, "pro-6L"},
        };
        if (hw_.gpu_count > 0 && (rows >= 3200 || est_tokens >= 600000)) {
            archs.push_back({6, 320, 8, 5, 2, 448, 3584, "gpu-6L"});
            archs.push_back({8, 320, 8, 8, 3, 512, 4096, "gpu-8L"});
        }
    } else {
        archs = {
            {3, 192, 6, 8, 3, 320, 2048, "eco-3L"},
            {4, 256, 8, 5, 2, 384, 2560, "fast-4L"},
            {4, 320, 8, 8, 3, 448, 3072, "wide-4L"},
            {5, 320, 8, 5, 2, 480, 3584, "tall-5L"},
            {6, 320, 8, 14, 5, 512, 3584, "pro-6L"},
            {6, 384, 8, 8, 3, 512, 4096, "rich-6L"},
            {8, 384, 8, 8, 3, 640, 4096, "deep-8L"},
            {8, 512, 8, 5, 2, 640, 6144, "scale-8L"},
            {10, 512, 8, 8, 3, 768, 6144, "mega-10L"},
        };
        if (hw_.gpu_count > 0 && hw_.total_gpu_vram_mb >= 8192ULL && (rows >= 20000 || est_tokens >= 3500000)) {
            archs.push_back({12, 640, 10, 8, 3, 896, 8192, "gpu-12L"});
            if (rows >= 40000 || est_tokens >= 6000000) {
                archs.push_back({12, 768, 12, 8, 3, 1024, 8192, "xl-12L"});
            }
        }
    }

    struct RegSpec {
        float drop, pdrop, wd, ls, lr_mul, ep_mul, clip, init_s, warmup;
        const char* rname;
    };
    const std::vector<RegSpec> regs = {
        {0.05f, 0.01f, 0.020f, 0.010f, 1.08f, 0.88f, 1.10f, 1.02f, 0.08f, "light"},
        {0.09f, 0.02f, 0.035f, 0.025f, 1.03f, 0.92f, 1.05f, 1.00f, 0.10f, "crisp"},
        {0.14f, 0.03f, 0.055f, 0.045f, 0.98f, 0.96f, 1.00f, 0.98f, 0.11f, "balanced"},
        {0.20f, 0.04f, 0.080f, 0.070f, 0.92f, 1.00f, 0.95f, 0.96f, 0.12f, "anti-mem"},
        {0.25f, 0.05f, 0.100f, 0.090f, 0.85f, 1.04f, 0.90f, 0.94f, 0.13f, "strong-reg"},
        {0.29f, 0.06f, 0.125f, 0.105f, 0.78f, 1.08f, 0.86f, 0.92f, 0.14f, "strict-gen"},
        {0.34f, 0.07f, 0.155f, 0.120f, 0.72f, 1.12f, 0.82f, 0.90f, 0.15f, "ultra-reg"},
    };

    uint32_t base_epochs = 60;
    if (rows <= 25) base_epochs = 96;
    else if (rows <= 80) base_epochs = 80;
    else if (rows <= 200) base_epochs = 62;
    else if (rows <= 400) base_epochs = 48;
    else if (rows <= 750) base_epochs = 40;
    else if (rows <= 1500) base_epochs = 30;
    else if (rows <= 2200) base_epochs = 26;
    else if (rows <= 3200) base_epochs = 22;
    else if (rows <= 4000) base_epochs = 18;
    else if (rows <= 10000) base_epochs = 12;
    else if (rows <= 50000) base_epochs = 9;
    else base_epochs = 4;

    double complexity_boost = std::min(1.30, std::max(0.88,
        0.84 + 0.36 * stats.lexical_diversity + 0.04 * stats.char_entropy + 0.12 * stats.multiturn_ratio));

    double cpu_speed = static_cast<double>(hw_.cpu_threads) *
                       (hw_.cpu_ghz > 0.5 ? hw_.cpu_ghz : 2.5) *
                       (hw_.avx2_supported ? 2.0 : 1.0);
    double gpu_speed = 0.0;
    uint64_t min_single_gpu_vram_mb = 0;
    for (const auto& g : hw_.gpus) {
        gpu_speed += std::max(4.0, g.perf_score * 4.5);
        if (g.vram_total_mb > 0) {
            min_single_gpu_vram_mb = (min_single_gpu_vram_mb == 0)
                ? g.vram_total_mb
                : std::min(min_single_gpu_vram_mb, g.vram_total_mb);
        }
    }
    const double speed_factor = std::max(1.0, cpu_speed + gpu_speed);

    const uint32_t gpu_floor_bs = hw_.gpu_count >= 2 ? (hw_.gpu_count * 4U) : (hw_.gpu_count == 1 ? 4U : 2U);
    uint32_t default_bs = 4;
    if (rows <= 300) {
        default_bs = static_cast<uint32_t>(std::min<size_t>(
            std::max<size_t>(2, rows),
            std::max<uint32_t>(gpu_floor_bs, 4U)));
    } else if (rows <= 1500) {
        default_bs = static_cast<uint32_t>(std::min<size_t>(
            rows,
            hw_.gpu_count >= 2 ? 16U : std::max<uint32_t>(gpu_floor_bs, std::min<uint32_t>(8U, std::max<uint32_t>(4U, hw_.cpu_threads)))));
    } else if (rows <= 4000) {
        default_bs = static_cast<uint32_t>(std::min<size_t>(
            rows,
            hw_.gpu_count >= 2 ? 32U : (hw_.gpu_count == 1 ? 16U : std::min<uint32_t>(16U, std::max<uint32_t>(8U, hw_.cpu_threads)))));
    } else if (rows <= 10000) {
        default_bs = static_cast<uint32_t>(std::min<size_t>(
            rows,
            hw_.gpu_count >= 2 ? 64U : (hw_.gpu_count == 1 ? 32U : std::min<uint32_t>(16U, std::max<uint32_t>(8U, hw_.cpu_threads)))));
    } else {
        default_bs = static_cast<uint32_t>(std::min<size_t>(
            rows,
            std::min<uint32_t>(128, std::max<uint32_t>(gpu_floor_bs * 4U, std::max<uint32_t>(32, hw_.cpu_threads * 4)))));
    }

    // Realistic Turkish BPE compression ratio (prevents underestimating lengths & truncating long replies mid-sentence)
    const double chars_per_tok = (stats.non_ascii_ratio > 0.10) ? 2.70 : 3.50;
    const uint32_t est_p95_tok = static_cast<uint32_t>(std::ceil(
        std::max(48.0, stats.p95_seq_chars) / chars_per_tok)) + 32U;
    const uint32_t p95_aligned = std::max<uint32_t>(96U, ((est_p95_tok + 31U) / 32U) * 32U);

    const size_t vocab_ceiling = (hw_.gpu_count == 0 && rows >= 1500 && rows <= 4000) ? 3584U
                               : (rows <= 25000) ? 6144U : 8192U;
    // Scale BPE vocab by sqrt(tokens) so Turkish agglutinative word counts never inflate dead/sparse embeddings.
    const double tok_sqrt_vocab = std::sqrt(static_cast<double>(est_tokens)) *
                                  (stats.non_ascii_ratio > 0.10 ? (rows <= 4000 ? 3.10 : 3.35)
                                                                : (rows <= 4000 ? 2.80 : 3.00));
    const uint32_t vocab_est_words = (rows <= 25000)
        ? static_cast<uint32_t>(std::max(rows <= 4000 ? 512.0 : 1536.0,
            std::min(static_cast<double>(rows <= 4000 ? std::min<size_t>(vocab_ceiling, 3072U) : vocab_ceiling), tok_sqrt_vocab)))
        : static_cast<uint32_t>(std::max<size_t>(1536, std::min<size_t>(vocab_ceiling,
            1280 + stats.unique_words / 2 + rows / 5)));

    static constexpr float kLrMults[5] = {0.68f, 0.84f, 1.00f, 1.20f, 1.42f};
    static constexpr const char* kLrTags[5] = {"-xsLR", "-loLR", "", "-hiLR", "-xlLR"};

    std::vector<AutoHyperParams> cands;
    cands.reserve(2400);
    std::unordered_set<std::string> seen_cfg_keys;
    seen_cfg_keys.reserve(3072);

    auto make_cfg_key = [](const AutoHyperParams& hp) -> std::string {
        std::ostringstream ks;
        ks << hp.cfg.n_layers << ':' << hp.cfg.d_model << ':' << hp.cfg.n_heads << ':'
           << hp.cfg.d_ff << ':' << hp.cfg.max_seq_len << ':' << static_cast<int>(hp.cfg.rope_theta) << ':'
           << hp.target_vocab << ':' << hp.batch_size << ':'
           << std::lround(hp.peak_lr * 1e6f) << ':'
           << std::lround(hp.dropout * 1000.0f) << ':'
           << std::lround(hp.weight_decay * 1000.0f) << ':'
           << std::lround(hp.label_smoothing * 1000.0f) << ':'
           << std::lround(hp.grad_clip * 100.0f) << ':'
           << std::lround(hp.init_scale * 100.0f) << ':'
           << std::lround(hp.warmup_ratio * 1000.0f);
        return ks.str();
    };

    for (const auto& a : archs) {
        const uint32_t ffn_raw = (a.D * a.FF_mult_num) / a.FF_mult_den;
        const uint32_t ffn_dim = std::max<uint32_t>(64U, ((ffn_raw + 31U) / 32U) * 32U);

        std::vector<uint32_t> vocab_opts = {
            std::max<uint32_t>(512U, std::min<uint32_t>(a.v_cap, (vocab_est_words * 3U) / 4U)),
            std::max<uint32_t>(512U, std::min<uint32_t>(a.v_cap, vocab_est_words)),
            std::max<uint32_t>(640U, std::min<uint32_t>(a.v_cap, (vocab_est_words * 5U) / 4U)),
        };
        std::sort(vocab_opts.begin(), vocab_opts.end());
        vocab_opts.erase(std::unique(vocab_opts.begin(), vocab_opts.end()), vocab_opts.end());

        std::vector<uint32_t> seq_opts = {
            std::min<uint32_t>(a.seq_cap, p95_aligned),
            std::min<uint32_t>(a.seq_cap, p95_aligned + 32U),
        };
        std::sort(seq_opts.begin(), seq_opts.end());
        seq_opts.erase(std::unique(seq_opts.begin(), seq_opts.end()), seq_opts.end());

        const std::vector<float> rope_opts = (a.seq_cap >= 256U)
            ? std::vector<float>{10000.0f, 50000.0f}
            : std::vector<float>{10000.0f};

        for (uint32_t vopt : vocab_opts) {
            for (uint32_t sopt : seq_opts) {
                for (float rope_theta : rope_opts) {
                    // Use alternate RoPE theta selectively on balanced/longer seqs to keep candidate pool rich & focused
                    if (rope_theta > 10000.0f && sopt < 192U) continue;
                    for (const auto& r : regs) {
                        // On small/medium corpora (<= 3500 rows), skip near-zero dropout 'light' tier
                        // so short/medium probes cannot pick memorizing configs with drop=0.05/wd=0.02.
                        if (is_auto && rows <= 3500 && r.drop < 0.08f) continue;
                        for (int lri = 0; lri < 5; ++lri) {
                            AutoHyperParams hp;
                            hp.cfg.n_layers = a.L;
                            hp.cfg.d_model = a.D;
                            hp.cfg.n_heads = a.H;
                            hp.cfg.d_ff = ffn_dim;
                            hp.cfg.max_seq_len = sopt;
                            hp.cfg.rope_theta = rope_theta;
                            hp.cfg.norm_eps = 1e-5f;
                            hp.target_vocab = vopt;
                            hp.cfg.vocab_size = vopt;

                            if (!validate_hyperparams(hp.cfg)) continue;

                            uint32_t ep = static_cast<uint32_t>(std::llround(
                                static_cast<double>(base_epochs) * r.ep_mul * complexity_boost));
                            if (requested_epochs_ > 0) {
                                hp.epochs = std::max<uint32_t>(1, static_cast<uint32_t>(requested_epochs_));
                            } else if (rows > 3000) {
                                hp.epochs = std::max<uint32_t>(3, ep);
                            } else {
                                hp.epochs = std::max<uint32_t>(18, ep);
                            }

                            uint32_t bs = default_bs;
                            if (lri >= 3 && rows >= 8) {
                                bs = std::min<uint32_t>(static_cast<uint32_t>(rows), std::min<uint32_t>(64U, bs + (lri == 4 ? 4U : 2U)));
                            } else if (lri <= 1 && bs > std::max<uint32_t>(4U, gpu_floor_bs)) {
                                bs = std::max<uint32_t>(gpu_floor_bs, bs - 2U);
                            }
                            hp.batch_size = std::max<uint32_t>(2U, std::min<uint32_t>(static_cast<uint32_t>(rows), bs));

                            float base_lr = std::max(7.5e-4f, std::min(5.5e-3f,
                                2.6e-3f * std::sqrt(256.0f / static_cast<float>(std::max<uint32_t>(64U, a.D)))));
                            float bs_scale = (hp.batch_size > 16U)
                                ? std::min(1.60f, std::sqrt(static_cast<float>(hp.batch_size) / 16.0f))
                                : 1.0f;
                            float raw_lr = base_lr * r.lr_mul * kLrMults[lri] * bs_scale;
                            const float lr_cap = (is_auto && rows <= 3500) ? 3.5e-3f : 5.5e-3f;
                            hp.peak_lr = std::min(lr_cap, raw_lr);
                            hp.dropout = r.drop;
                            hp.prompt_drop = r.pdrop;
                            hp.weight_decay = r.wd;
                            hp.label_smoothing = r.ls;
                            hp.grad_clip = r.clip;
                            hp.init_scale = r.init_s;
                            hp.warmup_ratio = (rows <= 300) ? std::max(r.warmup, 0.12f) : r.warmup;
                            hp.min_lr_ratio = 0.01f;

                            if (!seen_cfg_keys.insert(make_cfg_key(hp)).second) continue;

                            std::ostringstream tss;
                            tss << a.name << "/v" << vopt << "/s" << sopt;
                            if (rope_theta > 10000.0f) tss << "/r50k";
                            tss << "/" << r.rname << kLrTags[lri];
                            hp.tag = tss.str();

                            const uint64_t params = compute_param_count_for(hp.cfg);
                            const double param_per_tok = static_cast<double>(params) / static_cast<double>(std::max<size_t>(100, est_tokens));
                            // Realistic anti-memorization capacity curve:
                            // keeps 1,000-2,800 row from-scratch models compact (~0.8M-1.5M) instead of 2.3M-5M.
                            double target_ppt = (rows <= 150) ? 10.0
                                              : (rows <= 500) ? 7.0
                                              : (rows <= 1200) ? 5.0
                                              : (rows <= 2800) ? 4.0
                                              : (rows <= 6000) ? 5.5
                                              : 8.0;
                            if (hw_.gpu_count > 0 && rows > 6000) target_ppt *= 1.15;

                            double cap_err = std::abs(std::log2(std::max(0.20, param_per_tok) / target_ppt));
                            if (is_auto && rows >= 60 && hp.cfg.d_model <= 96) cap_err += 0.55;
                            if (is_auto && rows >= 250 && stats.unique_words >= 350 && hp.cfg.d_model < 128) cap_err += 0.42;
                            const double mem_thresh = target_ppt * 1.6;
                            double mem_risk = (param_per_tok > mem_thresh)
                                ? (param_per_tok - mem_thresh) * (rows <= 3500 ? 0.085 : 0.025)
                                : 0.0;

                            double trunc_pen = (sopt < est_p95_tok)
                                ? (static_cast<double>(est_p95_tok - sopt) / static_cast<double>(std::max<uint32_t>(1U, est_p95_tok))) * 1.25
                                : 0.0;

                            double ideal_vocab = (rows <= 25000)
                                ? std::max(rows <= 4000 ? 512.0 : 1536.0,
                                    std::min(static_cast<double>(rows <= 4000 ? std::min<size_t>(vocab_ceiling, 3072U) : vocab_ceiling), tok_sqrt_vocab))
                                : std::max(1536.0, std::min(static_cast<double>(vocab_ceiling),
                                    static_cast<double>(stats.unique_words) * 1.35 + 320.0));
                            double vocab_err = std::abs(std::log2(std::max(256.0, static_cast<double>(vopt)) / ideal_vocab)) * 0.22;

                            double flops_est = static_cast<double>(params) * static_cast<double>(est_tokens) * static_cast<double>(hp.epochs) / 1e9;
                            double time_pen = (flops_est / speed_factor) * (rows > 2000 ? 0.009 : 0.012);

                            double ram_need_mb = (static_cast<double>(params) * 20.0) / (1024.0 * 1024.0);
                            double ram_pen = (hw_.ram_free_mb > 0 && ram_need_mb > static_cast<double>(hw_.ram_free_mb) * 0.70)
                                ? ((ram_need_mb / std::max<double>(256.0, static_cast<double>(hw_.ram_free_mb))) - 0.70) * 2.5
                                : 0.0;
                            double vram_need_mb = (static_cast<double>(params) * 4.0) / (1024.0 * 1024.0);
                            double vram_pen = (min_single_gpu_vram_mb > 0 && vram_need_mb > static_cast<double>(min_single_gpu_vram_mb) * 0.45)
                                ? 1.5
                                : 0.0;

                            double reg_bonus = 0.0;
                            if (rows >= 500 && rows <= 3500) {
                                if (r.drop >= 0.18f && r.drop <= 0.32f) reg_bonus = -0.24;
                                else if (r.drop >= 0.14f) reg_bonus = -0.08;
                                else reg_bonus = 0.28;
                                if (r.wd >= 0.08f && r.wd <= 0.16f) reg_bonus -= 0.07;
                                if (r.ls >= 0.06f && r.ls <= 0.11f) reg_bonus -= 0.05;
                            } else if (rows > 3500) {
                                if (r.drop >= 0.12f && r.drop <= 0.25f) reg_bonus = -0.14;
                                if (r.wd >= 0.05f && r.wd <= 0.12f) reg_bonus -= 0.04;
                            } else if (r.drop >= 0.16f && r.drop <= 0.32f) {
                                reg_bonus = -0.18;
                            }
                            double lr_reg_pen = std::abs(1.0 - static_cast<double>(kLrMults[lri])) * 0.035;
                            double rope_pen = (rope_theta > 10000.0f && sopt < 320U) ? 0.04 : 0.0;
                            double gpu_sat_bonus = (hw_.gpu_count >= 2 && hp.batch_size >= hw_.gpu_count * 4U) ? -0.06 : 0.0;

                            hp.analytic_score = cap_err + mem_risk + trunc_pen + vocab_err + time_pen +
                                                ram_pen + vram_pen + reg_bonus + lr_reg_pen + rope_pen + gpu_sat_bonus;
                            cands.push_back(std::move(hp));
                        }
                    }
                }
            }
        }
    }

    // Ensure 1,000+ genuine distinct configs even on compact/constrained datasets via clip/init/warmup grid
    if (cands.size() < 1080 && !cands.empty()) {
        std::vector<AutoHyperParams> seed_copy = cands;
        struct OptVar { float clip, init_s, warmup; const char* tag; };
        static constexpr OptVar kOptVars[4] = {
            {0.72f, 0.85f, 0.16f, "-tight"},
            {0.88f, 1.06f, 0.08f, "-fast"},
            {1.25f, 0.90f, 0.14f, "-smooth"},
            {1.40f, 1.15f, 0.06f, "-boost"},
        };
        for (size_t bi = 0; bi < seed_copy.size() && cands.size() < 1200; ++bi) {
            for (int k = 0; k < 4 && cands.size() < 1200; ++k) {
                AutoHyperParams copy = seed_copy[bi];
                copy.grad_clip = kOptVars[k].clip;
                copy.init_scale = kOptVars[k].init_s;
                copy.warmup_ratio = kOptVars[k].warmup;
                if (!seen_cfg_keys.insert(make_cfg_key(copy)).second) continue;
                copy.analytic_score += 0.025 + 0.005 * k;
                copy.tag += kOptVars[k].tag;
                cands.push_back(std::move(copy));
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const AutoHyperParams& a, const AutoHyperParams& b) {
        return a.analytic_score < b.analytic_score;
    });
    return cands;
}

AutoHyperParams LityxNeuralEngine::select_optimal_hyperparams(
    const std::vector<TrainingExample>& dataset,
    const std::string& /*dataset_path*/,
    const std::string& /*ssd_cache_dir*/,
    size_t& out_candidates_evaluated,
    size_t& out_round1_probed,
    size_t& out_finalists_probed,
    BpeTokenizer* out_reused_tok
) {
    DatasetStats stats;
    stats.rows = dataset.size();
    size_t sampled_chars = 0;
    size_t sampled_rows = 0;
    size_t non_ascii_bytes = 0;
    size_t multiturn_rows = 0;
    std::unordered_map<std::string, uint32_t> words;
    std::array<uint64_t, 256> byte_freq{};
    uint64_t total_words = 0;
    std::vector<size_t> row_char_lens;
    const size_t stat_step = (dataset.size() <= 5000) ? 1 : std::max<size_t>(1, dataset.size() / 2000);
    row_char_lens.reserve(std::min<size_t>(5000, dataset.size()));

    auto accum_text_stats = [&](const std::string& txt) -> size_t {
        sampled_chars += txt.size();
        std::string cur;
        for (unsigned char c : txt) {
            ++byte_freq[c];
            if (c >= 0x80U) ++non_ascii_bytes;
            if (std::isalnum(c) || c >= 0x80U) cur.push_back(static_cast<char>(c));
            else if (!cur.empty()) { words[cur]++; ++total_words; cur.clear(); }
        }
        if (!cur.empty()) { words[cur]++; ++total_words; }
        return txt.size();
    };

    for (size_t di = 0; di < dataset.size(); di += stat_step) {
        const auto& ex = dataset[di];
        ++sampled_rows;
        size_t rchars = 0;
        if (!ex.turns.empty()) {
            ++multiturn_rows;
            for (const auto& t : ex.turns) rchars += accum_text_stats(t.content) + 4;
        } else {
            rchars += accum_text_stats(ex.prompt) + accum_text_stats(ex.response) + 8;
        }
        const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
        if (!eff_sys.empty()) rchars += accum_text_stats(eff_sys) + 4;
        row_char_lens.push_back(rchars);
    }

    stats.est_total_chars = sampled_rows > 0
        ? static_cast<size_t>(static_cast<double>(sampled_chars) * (static_cast<double>(dataset.size()) / static_cast<double>(sampled_rows)))
        : 0;
    stats.unique_words = words.size();
    stats.lexical_diversity = total_words > 0 ? (static_cast<double>(words.size()) / static_cast<double>(total_words)) : 0.5;
    stats.non_ascii_ratio = sampled_chars > 0 ? (static_cast<double>(non_ascii_bytes) / static_cast<double>(sampled_chars)) : 0.0;
    const double est_cpt = (stats.non_ascii_ratio > 0.10) ? 2.70 : 3.50;
    stats.est_tokens = std::max<size_t>(stats.rows * 24,
        static_cast<size_t>(static_cast<double>(stats.est_total_chars) / est_cpt));
    stats.multiturn_ratio = sampled_rows > 0 ? (static_cast<double>(multiturn_rows) / static_cast<double>(sampled_rows)) : 0.0;
    if (!row_char_lens.empty()) {
        std::sort(row_char_lens.begin(), row_char_lens.end());
        double sum_l = 0.0;
        for (size_t rl : row_char_lens) sum_l += static_cast<double>(rl);
        stats.avg_seq_chars = sum_l / static_cast<double>(row_char_lens.size());
        size_t p95_idx = std::min<size_t>(row_char_lens.size() - 1, (row_char_lens.size() * 95ULL) / 100ULL);
        stats.p95_seq_chars = static_cast<double>(row_char_lens[p95_idx]);
        stats.max_seq_chars = static_cast<double>(row_char_lens.back());
    }
    double entropy = 0.0;
    if (sampled_chars > 0) {
        for (uint64_t c : byte_freq) {
            if (c > 0) {
                double p = static_cast<double>(c) / static_cast<double>(sampled_chars);
                entropy -= p * std::log2(p);
            }
        }
    }
    stats.char_entropy = entropy;

    auto cands = build_search_candidates(stats);
    out_candidates_evaluated = cands.size();

    std::cout << "[AutoML] Dataset profile: rows=" << stats.rows
              << " | est_tokens=" << stats.est_tokens
              << " | unique_words=" << stats.unique_words
              << " | lex_div=" << std::fixed << std::setprecision(2) << stats.lexical_diversity
              << " | non_ascii=" << std::setprecision(1) << (stats.non_ascii_ratio * 100.0) << "%"
              << " | multiturn=" << (stats.multiturn_ratio * 100.0) << "%"
              << " | p95_chars=" << std::setprecision(0) << stats.p95_seq_chars
              << " | entropy=" << std::setprecision(2) << stats.char_entropy << "\n";
    std::cout.flush();

    const auto automl_t0 = std::chrono::steady_clock::now();

    // Stage 2 Pool: Stratified diversity across DISTINCT architectures, reg buckets, and LR buckets
    const size_t r1_cap = (hw_.gpu_count == 0) ? 8U : 12U;
    std::vector<AutoHyperParams> round1;
    round1.reserve(r1_cap);
    auto reg_bucket = [](float drop) -> int {
        if (drop < 0.16f) return 0; // crisp/balanced
        if (drop < 0.24f) return 1; // anti-mem
        return 2;                   // strong/strict/ultra
    };
    auto lr_bucket = [](float lr) -> int {
        if (lr < 1.8e-3f) return 0;
        if (lr < 3.0e-3f) return 1;
        return 2;
    };
    std::vector<uint8_t> used_cand(cands.size(), 0);
    // Pass 1: rotate desired reg_bucket (0/1/2) across unique (n_layers, d_model) so Stage-2 never collapses to one reg tier
    std::vector<std::pair<uint32_t, uint32_t>> seen_archs;
    for (size_t ci = 0; ci < cands.size() && round1.size() < r1_cap; ++ci) {
        const auto& c = cands[ci];
        auto arch_key = std::make_pair(c.cfg.n_layers, c.cfg.d_model);
        if (std::find(seen_archs.begin(), seen_archs.end(), arch_key) != seen_archs.end()) continue;
        const int want_rb = static_cast<int>(seen_archs.size() % 3U);
        size_t pick_ci = ci;
        bool found_rb = (reg_bucket(c.dropout) == want_rb);
        if (!found_rb) {
            for (size_t cj = ci + 1; cj < cands.size(); ++cj) {
                const auto& cand_j = cands[cj];
                if (cand_j.cfg.n_layers == c.cfg.n_layers && cand_j.cfg.d_model == c.cfg.d_model &&
                    reg_bucket(cand_j.dropout) == want_rb) {
                    pick_ci = cj;
                    found_rb = true;
                    break;
                }
            }
        }
        seen_archs.push_back(arch_key);
        round1.push_back(cands[pick_ci]);
        used_cand[pick_ci] = 1;
    }
    // Pass 2: guarantee underrepresented (reg_bucket, lr_bucket) pairs are sampled across top architectures
    for (int want_rb = 0; want_rb < 3 && round1.size() < r1_cap; ++want_rb) {
        for (size_t ci = 0; ci < cands.size() && round1.size() < r1_cap; ++ci) {
            if (used_cand[ci]) continue;
            const auto& c = cands[ci];
            if (reg_bucket(c.dropout) != want_rb) continue;
            int lb = lr_bucket(c.peak_lr);
            bool dup = false;
            for (const auto& f : round1) {
                if (f.cfg.d_model == c.cfg.d_model && f.cfg.n_layers == c.cfg.n_layers &&
                    reg_bucket(f.dropout) == want_rb && lr_bucket(f.peak_lr) == lb) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                round1.push_back(c);
                used_cand[ci] = 1;
                break;
            }
        }
    }
    // Pass 2b: distinct (arch, reg_bucket, lr_bucket) strata for real diversity
    for (size_t ci = 0; ci < cands.size() && round1.size() < r1_cap; ++ci) {
        if (used_cand[ci]) continue;
        const auto& c = cands[ci];
        int rb = reg_bucket(c.dropout);
        int lb = lr_bucket(c.peak_lr);
        bool dup = false;
        for (const auto& f : round1) {
            if (f.cfg.d_model == c.cfg.d_model && f.cfg.n_layers == c.cfg.n_layers &&
                reg_bucket(f.dropout) == rb && lr_bucket(f.peak_lr) == lb) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            round1.push_back(c);
            used_cand[ci] = 1;
        }
    }
    // Pass 3: fill any leftover slots by analytic score with distinct lr/dropout/rope
    for (size_t ci = 0; ci < cands.size() && round1.size() < r1_cap; ++ci) {
        if (used_cand[ci]) continue;
        const auto& c = cands[ci];
        bool dup = false;
        for (const auto& f : round1) {
            if (f.cfg.d_model == c.cfg.d_model && f.cfg.n_layers == c.cfg.n_layers &&
                std::abs(f.dropout - c.dropout) < 0.04f && std::abs(f.peak_lr - c.peak_lr) < 3e-4f &&
                f.cfg.rope_theta == c.cfg.rope_theta) {
                dup = true;
                break;
            }
        }
        if (!dup) round1.push_back(c);
    }
    out_round1_probed = round1.size();
    const size_t planned_halving = std::max<size_t>(std::min<size_t>(4U, round1.size()), round1.size() / 2U);
    out_finalists_probed = std::min<size_t>(hw_.gpu_count == 0 ? 4U : 6U, planned_halving);
    if (round1.size() <= 1 || dataset.size() < 6) {
        return round1.front();
    }

    // Detect resident GPU trainer API (CUDA/ROCm/Metal/SYCL) so AutoML probes run at full VRAM speed
    const CudaResidentApi* probe_gpu_api = nullptr;
    if (hw_.gpu_count > 0 &&
        (hw_.gpu_backend.find("CUDA") != std::string::npos ||
         hw_.gpu_backend.find("ROCm") != std::string::npos ||
         hw_.gpu_backend.find("HIP") != std::string::npos ||
         hw_.gpu_backend.find("Metal") != std::string::npos ||
         hw_.gpu_backend.find("SYCL") != std::string::npos ||
         hw_.gpu_backend.find("oneMKL") != std::string::npos)) {
        probe_gpu_api = load_gpu_resident_api_for(hw_.gpu_backend);
    }

    // Build representative BPE corpus once, then train up to 4 real distinct BPE tokenizers
    // so every candidate is genuinely probed with its OWN vocab size (scored fairly via bits-per-byte).
    const size_t tok_step = std::max<size_t>(1, dataset.size() / 8000);
    std::vector<std::string> corpus;
    corpus.reserve(std::min<size_t>(16000, dataset.size() * 2));
    for (size_t di = 0; di < dataset.size(); di += tok_step) {
        const auto& ex = dataset[di];
        if (!ex.turns.empty()) {
            for (const auto& t : ex.turns) corpus.push_back(t.content);
        } else {
            corpus.push_back(ex.prompt);
            corpus.push_back(ex.response);
        }
        if (!ex.system_prompt.empty()) corpus.push_back(ex.system_prompt);
    }
    if (!system_prompt_.empty()) {
        const size_t sys_reps = std::min<size_t>(12, std::max<size_t>(2, (corpus.size() + 199) / 200));
        for (size_t sr = 0; sr < sys_reps; ++sr) corpus.push_back(system_prompt_);
    }

    std::vector<uint32_t> unique_vocabs;
    for (const auto& c : round1) unique_vocabs.push_back(c.target_vocab);
    std::sort(unique_vocabs.begin(), unique_vocabs.end());
    unique_vocabs.erase(std::unique(unique_vocabs.begin(), unique_vocabs.end()), unique_vocabs.end());
    if (unique_vocabs.size() > 4U) {
        std::vector<uint32_t> picked;
        picked.reserve(4U);
        for (size_t k = 0; k < 4U; ++k) {
            size_t idx = (k * (unique_vocabs.size() - 1U)) / 3U;
            picked.push_back(unique_vocabs[idx]);
        }
        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
        unique_vocabs.swap(picked);
    }
    auto nearest_vocab = [&](uint32_t v) -> uint32_t {
        uint32_t best = unique_vocabs.front();
        uint32_t best_d = (best > v) ? (best - v) : (v - best);
        for (uint32_t uv : unique_vocabs) {
            uint32_t d = (uv > v) ? (uv - v) : (v - uv);
            if (d < best_d) { best = uv; best_d = d; }
        }
        return best;
    };
    for (auto& c : round1) {
        c.target_vocab = nearest_vocab(c.target_vocab);
        c.cfg.vocab_size = c.target_vocab;
    }
    uint32_t ref_vocab = round1.front().target_vocab;

    std::cout << "[AutoML] Searching " << out_candidates_evaluated
              << " configs (Stage-2: " << round1.size()
              << ", Stage-3: " << out_finalists_probed << ") on "
              << (probe_gpu_api ? (std::to_string(hw_.gpu_count) + " GPU(s) resident [" + probe_gpu_api->backend_name + "]")
                                : (hw_.gpu_count > 0 ? (std::to_string(hw_.gpu_count) + " GPU(s) dedicated")
                                                     : (std::to_string(hw_.cpu_threads) + " CPU thread(s)")))
              << "...\n";
    std::cout << "[AutoML] Building " << unique_vocabs.size() << " probe BPE tokenizer(s) [";
    for (size_t vi = 0; vi < unique_vocabs.size(); ++vi) {
        if (vi > 0) std::cout << ", ";
        std::cout << unique_vocabs[vi];
    }
    std::cout << "] (corpus=" << corpus.size() << " texts)...\n";
    std::cout.flush();

    auto bpe_t0 = std::chrono::steady_clock::now();
    std::unordered_map<uint32_t, BpeTokenizer> tok_by_vocab;
    for (uint32_t uv : unique_vocabs) {
        BpeTokenizer tk;
        tk.train(corpus, uv);
        tok_by_vocab.emplace(uv, std::move(tk));
    }
    double bpe_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bpe_t0).count();
    std::cout << "[AutoML] Probe BPE ready in " << std::fixed << std::setprecision(1) << bpe_sec << "s.\n";
    std::cout.flush();

    // Deterministic representative split for uncontaminated tournament scoring
    const size_t pool_limit = std::min<size_t>(dataset.size(), 2000);
    const size_t pool_stride = std::max<size_t>(1, dataset.size() / pool_limit);
    std::vector<size_t> idxs;
    idxs.reserve(pool_limit + 1);
    for (size_t di = 0; di < dataset.size(); di += pool_stride) idxs.push_back(di);
    std::mt19937_64 sp_rng(777123ULL);
    std::shuffle(idxs.begin(), idxs.end(), sp_rng);

    const bool fast_gpu = (probe_gpu_api != nullptr);
    const size_t val_n = std::max<size_t>(4, std::min<size_t>(fast_gpu ? 64U : (hw_.gpu_count == 0 ? 24U : 48U), idxs.size() / 5));
    const size_t tr_n_s2 = std::min<size_t>(fast_gpu ? 256U : (hw_.gpu_count == 0 ? 96U : 192U), idxs.size() - val_n);
    const size_t tr_n_s3 = std::min<size_t>(fast_gpu ? 480U : (hw_.gpu_count == 0 ? 128U : 320U), idxs.size() - val_n);

    struct ProbeSeq {
        std::vector<uint32_t> tok;
        std::vector<uint8_t> loss_mask;
        size_t plen = 0;
        size_t tgt_toks = 0;
        size_t tgt_bytes = 0;
    };
    struct ProbeSplit {
        std::vector<ProbeSeq> tr;
        std::vector<ProbeSeq> val;
        double val_tok_per_byte = 0.28;
    };

    auto fill_tgt_stats = [](const BpeTokenizer& tk, ProbeSeq& ps) {
        const auto& vb = tk.vocab_bytes();
        const size_t T = ps.tok.size();
        const bool has_m = !ps.loss_mask.empty();
        size_t nt = 0, nb = 0;
        for (size_t t = 0; t + 1 < T; ++t) {
            uint32_t tgt = ps.tok[t + 1];
            if (tgt == BpeTokenizer::TOK_PAD) continue;
            bool active = has_m ? ((t + 1) < ps.loss_mask.size() && ps.loss_mask[t + 1] != 0)
                                : ((t + 1) >= ps.plen);
            if (!active) continue;
            ++nt;
            size_t b = (tgt < vb.size()) ? vb[tgt].size() : 1;
            nb += (b > 0) ? b : 1;
        }
        ps.tgt_toks = nt;
        ps.tgt_bytes = nb;
    };

    auto build_splits_for_stage = [&](uint64_t split_seed, size_t tr_limit)
        -> std::unordered_map<uint32_t, ProbeSplit> {
        std::vector<size_t> local_idxs = idxs;
        std::mt19937_64 sr(split_seed);
        std::shuffle(local_idxs.begin(), local_idxs.end(), sr);
        std::unordered_map<uint32_t, ProbeSplit> out;
        for (const auto& kv : tok_by_vocab) {
            uint32_t uv = kv.first;
            const BpeTokenizer& tk = kv.second;
            ProbeSplit ps_pair;
            ps_pair.val.reserve(val_n);
            ps_pair.tr.reserve(tr_limit);
            size_t sum_t = 0, sum_b = 0;
            auto enc_one = [&](const TrainingExample& ex) -> ProbeSeq {
                ProbeSeq ps;
                const std::string& sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
                if (!ex.turns.empty()) {
                    ps.tok = tk.encode_multiturn_sample(ex.turns, ps.loss_mask, ps.plen, nullptr, sys);
                } else {
                    ps.tok = tk.encode_chat_sample(ex.prompt, ex.response, ps.plen, nullptr, sys);
                }
                if (ps.tok.size() >= 3) fill_tgt_stats(tk, ps);
                return ps;
            };
            for (size_t i = 0; i < val_n && i < local_idxs.size(); ++i) {
                ProbeSeq ps = enc_one(dataset[local_idxs[i]]);
                if (ps.tok.size() >= 3 && ps.tgt_toks > 0 && ps.tgt_bytes > 0) {
                    sum_t += ps.tgt_toks;
                    sum_b += ps.tgt_bytes;
                    ps_pair.val.push_back(std::move(ps));
                }
            }
            for (size_t i = val_n; i < val_n + tr_limit && i < local_idxs.size(); ++i) {
                ProbeSeq ps = enc_one(dataset[local_idxs[i]]);
                if (ps.tok.size() >= 3 && ps.tgt_toks > 0) {
                    ps_pair.tr.push_back(std::move(ps));
                }
            }
            ps_pair.val_tok_per_byte = (sum_b > 0)
                ? (static_cast<double>(sum_t) / static_cast<double>(sum_b))
                : 0.28;
            out.emplace(uv, std::move(ps_pair));
        }
        return out;
    };

    auto splits_s2 = build_splits_for_stage(777123ULL, tr_n_s2);
    auto ref_it_s2 = splits_s2.find(ref_vocab);
    if (ref_it_s2 == splits_s2.end() || ref_it_s2->second.tr.empty() || ref_it_s2->second.val.empty()) {
        return round1.front();
    }
    constexpr double kLn2 = 0.69314718055994530942;
    const double ref_bytes_per_tok = (ref_it_s2->second.val_tok_per_byte > 1e-4)
        ? (1.0 / ref_it_s2->second.val_tok_per_byte)
        : 3.60;

    struct ProbeGroupResult {
        std::vector<double> scores;
        std::vector<double> val_losses;
        std::vector<double> val_bpbs;
    };

    auto pack_seqs_flat = [](const std::vector<ProbeSeq>& seqs,
                             const std::vector<size_t>& ord,
                             size_t beg, size_t end,
                             uint32_t max_seq_len,
                             int& out_stride,
                             bool& out_any_mask,
                             std::vector<int>& out_tok,
                             std::vector<int>& out_lens,
                             std::vector<int>& out_plens,
                             std::vector<uint8_t>& out_mask) {
        const size_t n = end - beg;
        out_lens.assign(n, 0);
        out_plens.assign(n, 0);
        int max_l = 2;
        out_any_mask = false;
        for (size_t i = 0; i < n; ++i) {
            const auto& ps = seqs[ord[beg + i]];
            int lb = static_cast<int>(std::min<size_t>(ps.tok.size(), max_seq_len));
            out_lens[i] = lb;
            out_plens[i] = static_cast<int>(std::min<size_t>(ps.plen, static_cast<size_t>(lb)));
            if (lb > max_l) max_l = lb;
            if (!ps.loss_mask.empty()) out_any_mask = true;
        }
        out_stride = max_l;
        out_tok.assign(n * static_cast<size_t>(max_l), 0);
        if (out_any_mask) out_mask.assign(n * static_cast<size_t>(max_l), 0);
        else out_mask.clear();
        for (size_t i = 0; i < n; ++i) {
            const auto& ps = seqs[ord[beg + i]];
            int lb = out_lens[i];
            for (int t = 0; t < lb; ++t) out_tok[i * max_l + t] = static_cast<int>(ps.tok[t]);
            if (out_any_mask) {
                if (!ps.loss_mask.empty()) {
                    size_t ml = std::min<size_t>(ps.loss_mask.size(), static_cast<size_t>(lb));
                    std::memcpy(out_mask.data() + i * max_l, ps.loss_mask.data(), ml);
                } else {
                    for (int t = out_plens[i]; t < lb; ++t) out_mask[i * max_l + t] = 1U;
                }
            }
        }
    };

    auto evaluate_probe_group = [&](std::vector<AutoHyperParams>& group,
                                    const std::unordered_map<uint32_t, ProbeSplit>& splits,
                                    int probe_epochs,
                                    uint64_t max_steps,
                                    uint64_t seed_salt,
                                    bool check_mid_slope,
                                    const char* stage_label)
        -> ProbeGroupResult {
        ProbeGroupResult res;
        res.scores.assign(group.size(), std::numeric_limits<double>::max());
        res.val_losses.assign(group.size(), std::numeric_limits<double>::max());
        res.val_bpbs.assign(group.size(), std::numeric_limits<double>::max());
        auto& ref_split = splits.find(ref_vocab)->second;
        std::cout << "[AutoML] " << stage_label << ": probing " << group.size()
                  << " candidate(s) (<= " << max_steps << " steps, "
                  << ref_split.tr.size() << " train / " << ref_split.val.size() << " val seqs)...\n";
        std::cout.flush();

        // Fast resident multi-GPU path: zero per-GEMM PCIe bounce, ~10x-20x faster than single-seq probing
        if (probe_gpu_api) {
            for (size_t fi = 0; fi < group.size(); ++fi) {
                auto cand_t0 = std::chrono::steady_clock::now();
                auto& f = group[fi];
                auto sit = splits.find(f.target_vocab);
                if (sit == splits.end()) sit = splits.find(ref_vocab);
                const auto& sp = sit->second;
                const auto& tk = tok_by_vocab.find(sit->first)->second;
                if (sp.tr.empty() || sp.val.empty()) continue;

                LityxNeuralEngine probe_eng("probe", "fast", false);
                probe_eng.hw_ = hw_;
                probe_eng.tokenizer_.load_raw(tk.vocab_bytes(), tk.merges());
                probe_eng.cfg_ = f.cfg;
                probe_eng.cfg_.vocab_size = tk.vocab_size();
                probe_eng.init_weights_xavier(seed_salt + fi * 131ULL, f.init_scale);

                const uint64_t p_params = probe_eng.compute_param_count();
                const int n_gpus = static_cast<int>(hw_.gpu_count);
                const int micro_bs = choose_cuda_micro_bs(
                    hw_, p_params, probe_eng.cfg_.max_seq_len, probe_eng.cfg_.vocab_size,
                    probe_eng.cfg_.d_model, probe_eng.cfg_.d_ff, probe_eng.cfg_.n_layers, probe_eng.cfg_.n_heads);
                void* p_handle = probe_gpu_api->create(
                    n_gpus,
                    static_cast<int>(probe_eng.cfg_.n_layers),
                    static_cast<int>(probe_eng.cfg_.d_model),
                    static_cast<int>(probe_eng.cfg_.n_heads),
                    static_cast<int>(probe_eng.cfg_.d_ff),
                    static_cast<int>(probe_eng.cfg_.vocab_size),
                    static_cast<int>(probe_eng.cfg_.max_seq_len),
                    micro_bs,
                    probe_eng.cfg_.norm_eps,
                    0, // EMA not needed during short/medium architecture probes
                    probe_eng.rope_cos_.data(),
                    probe_eng.rope_sin_.data());
                if (!p_handle) {
                    std::cerr << "[AutoML] Warning: resident GPU probe init failed for " << f.tag << "; skipping.\n";
                    continue;
                }
                struct ProbeGpuGuard {
                    const CudaResidentApi* api;
                    void* h;
                    ~ProbeGpuGuard() { if (api && h) api->destroy(h); }
                } pguard{probe_gpu_api, p_handle};

                std::vector<const std::vector<float>*> pw;
                pw.reserve(2 + probe_eng.cfg_.n_layers * 9);
                pw.push_back(&probe_eng.tok_emb_);
                pw.push_back(&probe_eng.rms_final_);
                for (size_t l = 0; l < probe_eng.cfg_.n_layers; ++l) {
                    const auto& lw = probe_eng.layers_[l];
                    pw.push_back(&lw.rms_att); pw.push_back(&lw.wq); pw.push_back(&lw.wk);
                    pw.push_back(&lw.wv); pw.push_back(&lw.wo); pw.push_back(&lw.rms_ffn);
                    pw.push_back(&lw.w_gate); pw.push_back(&lw.w_up); pw.push_back(&lw.w_down);
                }
                bool up_ok = true;
                for (size_t ti = 0; ti < pw.size(); ++ti) {
                    if (!probe_gpu_api->upload_tensor(p_handle, static_cast<int>(ti), pw[ti]->data(), pw[ti]->size())) {
                        up_ok = false;
                        break;
                    }
                }
                if (!up_ok) continue;

                // Pre-sort validation and train-eval slices by length for minimal padding
                std::vector<size_t> val_ord(sp.val.size());
                std::iota(val_ord.begin(), val_ord.end(), 0);
                std::sort(val_ord.begin(), val_ord.end(), [&](size_t a, size_t b) {
                    return sp.val[a].tok.size() < sp.val[b].tok.size();
                });
                int v_stride = 2; bool v_any_m = false;
                std::vector<int> v_tok, v_lens, v_plens; std::vector<uint8_t> v_mask;
                pack_seqs_flat(sp.val, val_ord, 0, val_ord.size(), probe_eng.cfg_.max_seq_len,
                               v_stride, v_any_m, v_tok, v_lens, v_plens, v_mask);

                const size_t tr_eval_n = std::min<size_t>(sp.val.size(), sp.tr.size());
                std::vector<size_t> te_ord(tr_eval_n);
                std::iota(te_ord.begin(), te_ord.end(), 0);
                std::sort(te_ord.begin(), te_ord.end(), [&](size_t a, size_t b) {
                    return sp.tr[a].tok.size() < sp.tr[b].tok.size();
                });
                int te_stride = 2; bool te_any_m = false;
                std::vector<int> te_tok, te_lens, te_plens; std::vector<uint8_t> te_mask;
                pack_seqs_flat(sp.tr, te_ord, 0, te_ord.size(), probe_eng.cfg_.max_seq_len,
                               te_stride, te_any_m, te_tok, te_lens, te_plens, te_mask);

                auto eval_val_gpu = [&]() -> double {
                    double vl = 0.0;
                    if (!probe_gpu_api->eval_loss(
                            p_handle, static_cast<int>(val_ord.size()), v_stride,
                            v_tok.data(), v_lens.data(), v_plens.data(),
                            v_any_m ? v_mask.data() : nullptr, 0.0f, 0, &vl)) {
                        return 10.0;
                    }
                    return vl / static_cast<double>(val_ord.size());
                };
                auto eval_tr_gpu = [&]() -> double {
                    double tl = 0.0;
                    if (!probe_gpu_api->eval_loss(
                            p_handle, static_cast<int>(te_ord.size()), te_stride,
                            te_tok.data(), te_lens.data(), te_plens.data(),
                            te_any_m ? te_mask.data() : nullptr, 0.0f, 0, &tl)) {
                        return 10.0;
                    }
                    return tl / static_cast<double>(te_ord.size());
                };

                const size_t probe_bs = std::max<size_t>(2, std::min<size_t>(32, std::min<size_t>(f.batch_size, sp.tr.size())));
                const uint64_t est_ep_steps = (sp.tr.size() + probe_bs - 1) / probe_bs;
                const uint64_t plan_steps = std::max<uint64_t>(1, std::min<uint64_t>(max_steps, static_cast<uint64_t>(probe_epochs) * est_ep_steps));
                const uint64_t p_warm = std::max<uint64_t>(2ULL, plan_steps / 8ULL);
                const float probe_beta2 = (sp.tr.size() <= 1500) ? 0.95f : 0.98f;
                const uint64_t mid_step = check_mid_slope ? (plan_steps / 2ULL) : 0ULL;
                double val_mid = -1.0;

                std::vector<size_t> tr_ord(sp.tr.size());
                std::iota(tr_ord.begin(), tr_ord.end(), 0);
                std::mt19937_64 prng(seed_salt ^ (fi * 2654435761ULL));
                int b_stride = 2; bool b_any_m = false;
                std::vector<int> b_tok, b_lens, b_plens; std::vector<uint8_t> b_mask;

                uint64_t step = 0;
                bool gpu_failed = false;
                for (int pe = 0; pe < probe_epochs && step < max_steps && !gpu_failed; ++pe) {
                    std::shuffle(tr_ord.begin(), tr_ord.end(), prng);
                    if (tr_ord.size() > probe_bs * 2) {
                        const size_t mega = probe_bs * 4;
                        for (size_t ms = 0; ms < tr_ord.size(); ms += mega) {
                            size_t me = std::min(tr_ord.size(), ms + mega);
                            std::sort(tr_ord.begin() + static_cast<std::ptrdiff_t>(ms),
                                      tr_ord.begin() + static_cast<std::ptrdiff_t>(me),
                                      [&](size_t a, size_t b) { return sp.tr[a].tok.size() < sp.tr[b].tok.size(); });
                        }
                    }
                    for (size_t b = 0; b < tr_ord.size() && step < max_steps; b += probe_bs) {
                        size_t bend = std::min(tr_ord.size(), b + probe_bs);
                        pack_seqs_flat(sp.tr, tr_ord, b, bend, probe_eng.cfg_.max_seq_len,
                                       b_stride, b_any_m, b_tok, b_lens, b_plens, b_mask);
                        ++step;
                        float inv_bc1 = 1.0f / std::max(1e-7f, 1.0f - std::pow(0.9f, static_cast<float>(step)));
                        float inv_bc2 = 1.0f / std::max(1e-7f, 1.0f - std::pow(probe_beta2, static_cast<float>(step)));
                        float lr = f.peak_lr;
                        if (step <= p_warm) {
                            lr = f.peak_lr * (static_cast<float>(step) / static_cast<float>(p_warm));
                        } else {
                            float prog = std::min(1.0f, static_cast<float>(step - p_warm) / static_cast<float>(std::max<uint64_t>(1ULL, plan_steps - p_warm)));
                            lr = f.peak_lr * (0.10f + 0.90f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
                        }
                        double step_loss = 0.0; float gnorm = 0.0f;
                        uint64_t sseed = seed_salt + 1000ULL + step * 97ULL + fi * 131ULL;
                        int rc = probe_gpu_api->train_step(
                            p_handle, static_cast<int>(bend - b), b_stride,
                            b_tok.data(), b_lens.data(), b_plens.data(), b_any_m ? b_mask.data() : nullptr,
                            f.label_smoothing, f.dropout, sseed,
                            std::max(0.25f, f.grad_clip), 0.9f, probe_beta2, inv_bc1, inv_bc2,
                            lr, f.weight_decay, 1e-8f, 0, 0.995f, &step_loss, &gnorm);
                        if (rc == 0) { gpu_failed = true; break; }
                        if (check_mid_slope && mid_step > 0 && step == mid_step) {
                            val_mid = eval_val_gpu();
                        }
                    }
                }
                if (gpu_failed) {
                    std::cerr << "[AutoML]   [" << (fi + 1) << "/" << group.size() << "] " << f.tag
                              << " skipped (GPU probe error at step " << step << ").\n";
                    continue;
                }

                // Apples-to-apples evaluation: BOTH train and val evaluated with dropout=0, label_smoothing=0
                const double tr_eval = eval_tr_gpu();
                const double val_loss = eval_val_gpu();
                if (!std::isfinite(tr_eval) || !std::isfinite(val_loss)) {
                    std::cerr << "[AutoML]   [" << (fi + 1) << "/" << group.size() << "] " << f.tag
                              << " skipped (non-finite probe loss).\n";
                    continue;
                }
                const double val_bpb = (val_loss * sp.val_tok_per_byte) / kLn2;
                const double ref_equiv_loss = val_bpb * kLn2 * ref_bytes_per_tok;
                const double signed_gap = val_loss - tr_eval;
                const double slope_div = (val_mid > 0.0 && std::isfinite(val_mid) && val_loss > val_mid) ? (val_loss - val_mid) : 0.0;

                f.probe_val_loss = val_loss;
                f.probe_gap = std::max(0.0, signed_gap);
                const double gap_pen = (f.probe_gap > 0.10) ? (0.45 * (f.probe_gap - 0.10)) : 0.0;
                const double slope_pen = 0.85 * slope_div;
                res.val_losses[fi] = val_loss;
                res.val_bpbs[fi] = val_bpb;
                res.scores[fi] = ref_equiv_loss + gap_pen + slope_pen + (0.015 * f.analytic_score);

                double cand_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - cand_t0).count();
                std::cout << "[AutoML]   [" << (fi + 1) << "/" << group.size() << "] " << f.tag
                          << " | tr=" << std::fixed << std::setprecision(3) << tr_eval
                          << " val=" << val_loss
                          << " bpb=" << val_bpb
                          << " gap=" << std::showpos << signed_gap << std::noshowpos;
                if (val_mid > 0.0) std::cout << " mid=" << val_mid;
                std::cout << " steps=" << step
                          << " (" << std::setprecision(1) << cand_sec << "s) [" << n_gpus << "x" << probe_gpu_api->backend_name << "]\n";
                std::cout.flush();
            }
            return res;
        }

        // CPU / OpenCL thread-pool fallback probe path
        std::atomic<size_t> next_cand{0};
        std::atomic<size_t> done_cand{0};
        std::mutex log_mtx;
        auto& cluster_ref = GpuCluster::instance();
        const size_t active_gpu_cnt = cluster_ref.device_count();
        auto worker_fn = [&](size_t wid, size_t /*nthreads*/) {
            auto& cluster = GpuCluster::instance();
            const size_t gcnt = cluster.device_count();
            if (gcnt > 0 && wid >= gcnt) return;
            GpuCluster::GpuDevice* dev = (wid < gcnt) ? cluster.device_at(wid) : nullptr;
            struct TlsClear {
                ~TlsClear() { g_tls_gpu_ctx = {}; }
            } tls_clear;

            while (true) {
                size_t fi = next_cand.fetch_add(1, std::memory_order_relaxed);
                if (fi >= group.size()) break;
                auto cand_t0 = std::chrono::steady_clock::now();

                auto& f = group[fi];
                auto sit = splits.find(f.target_vocab);
                if (sit == splits.end()) sit = splits.find(ref_vocab);
                const auto& sp = sit->second;
                const auto& tk = tok_by_vocab.find(sit->first)->second;
                if (sp.tr.empty() || sp.val.empty()) continue;

                LityxNeuralEngine probe_eng("probe", "fast", false);
                probe_eng.hw_ = hw_;
                probe_eng.tokenizer_.load_raw(tk.vocab_bytes(), tk.merges());
                probe_eng.cfg_ = f.cfg;
                probe_eng.cfg_.vocab_size = tk.vocab_size();
                probe_eng.init_weights_xavier(seed_salt + fi * 131ULL, f.init_scale);

                g_tls_gpu_ctx.engine_uid = probe_eng.engine_uid_;
                g_tls_gpu_ctx.weights_version = &probe_eng.weights_version_;
                g_tls_gpu_ctx.device = dev;

                SeqWorkspace ws;
                std::vector<float> d_tok(probe_eng.tok_emb_.size(), 0.0f);
                std::vector<float> d_rms_f(probe_eng.rms_final_.size(), 0.0f);
                std::vector<LayerGrads> d_l(probe_eng.cfg_.n_layers);
                std::vector<float> m_tok(probe_eng.tok_emb_.size(), 0.0f), v_tok(probe_eng.tok_emb_.size(), 0.0f);
                std::vector<float> m_rf(probe_eng.rms_final_.size(), 0.0f), v_rf(probe_eng.rms_final_.size(), 0.0f);
                std::vector<LayerWeights> m_l(probe_eng.cfg_.n_layers), v_l(probe_eng.cfg_.n_layers);
                for (size_t l = 0; l < probe_eng.cfg_.n_layers; ++l) {
                    const auto& lw = probe_eng.layers_[l];
                    auto alloc_g = [&](LayerGrads& g) {
                        g.rms_att.assign(lw.rms_att.size(), 0.0f); g.wq.assign(lw.wq.size(), 0.0f);
                        g.wk.assign(lw.wk.size(), 0.0f); g.wv.assign(lw.wv.size(), 0.0f);
                        g.wo.assign(lw.wo.size(), 0.0f); g.rms_ffn.assign(lw.rms_ffn.size(), 0.0f);
                        g.w_gate.assign(lw.w_gate.size(), 0.0f); g.w_up.assign(lw.w_up.size(), 0.0f);
                        g.w_down.assign(lw.w_down.size(), 0.0f);
                    };
                    auto alloc_m = [&](LayerWeights& mw) {
                        mw.rms_att.assign(lw.rms_att.size(), 0.0f); mw.wq.assign(lw.wq.size(), 0.0f);
                        mw.wk.assign(lw.wk.size(), 0.0f); mw.wv.assign(lw.wv.size(), 0.0f);
                        mw.wo.assign(lw.wo.size(), 0.0f); mw.rms_ffn.assign(lw.rms_ffn.size(), 0.0f);
                        mw.w_gate.assign(lw.w_gate.size(), 0.0f); mw.w_up.assign(lw.w_up.size(), 0.0f);
                        mw.w_down.assign(lw.w_down.size(), 0.0f);
                    };
                    alloc_g(d_l[l]); alloc_m(m_l[l]); alloc_m(v_l[l]);
                }

                uint64_t step = 0;
                const size_t probe_bs = std::max<size_t>(2, std::min<size_t>(16, std::min<size_t>(f.batch_size, sp.tr.size())));
                for (int pe = 0; pe < probe_epochs && step < max_steps; ++pe) {
                    for (size_t b = 0; b < sp.tr.size() && step < max_steps; b += probe_bs) {
                        size_t bend = std::min(sp.tr.size(), b + probe_bs);
                        std::memset(d_tok.data(), 0, d_tok.size() * sizeof(float));
                        std::memset(d_rms_f.data(), 0, d_rms_f.size() * sizeof(float));
                        for (auto& gl : d_l) {
                            std::memset(gl.rms_att.data(), 0, gl.rms_att.size() * sizeof(float));
                            std::memset(gl.wq.data(), 0, gl.wq.size() * sizeof(float));
                            std::memset(gl.wk.data(), 0, gl.wk.size() * sizeof(float));
                            std::memset(gl.wv.data(), 0, gl.wv.size() * sizeof(float));
                            std::memset(gl.wo.data(), 0, gl.wo.size() * sizeof(float));
                            std::memset(gl.rms_ffn.data(), 0, gl.rms_ffn.size() * sizeof(float));
                            std::memset(gl.w_gate.data(), 0, gl.w_gate.size() * sizeof(float));
                            std::memset(gl.w_up.data(), 0, gl.w_up.size() * sizeof(float));
                            std::memset(gl.w_down.data(), 0, gl.w_down.size() * sizeof(float));
                        }
                        double batch_loss = 0.0;
                        for (size_t i = b; i < bend; ++i) {
                            const std::vector<uint8_t>* mptr = sp.tr[i].loss_mask.empty() ? nullptr : &sp.tr[i].loss_mask;
                            batch_loss += probe_eng.forward_backward_seq(
                                sp.tr[i].tok, sp.tr[i].plen, ws, d_tok, d_l, d_rms_f,
                                f.label_smoothing, f.dropout, seed_salt + 1000ULL + i + pe * 97ULL, false, mptr);
                        }
                        float inv_bs = 1.0f / static_cast<float>(bend - b);
                        ++step;
                        const float probe_beta2 = (sp.tr.size() <= 1500) ? 0.95f : 0.98f;
                        float inv_bc1 = 1.0f / std::max(1e-7f, 1.0f - std::pow(0.9f, static_cast<float>(step)));
                        float inv_bc2 = 1.0f / std::max(1e-7f, 1.0f - std::pow(probe_beta2, static_cast<float>(step)));
                        const uint64_t p_warm = std::max<uint64_t>(2ULL, max_steps / 8ULL);
                        float lr = f.peak_lr;
                        if (step <= p_warm) {
                            lr = f.peak_lr * (static_cast<float>(step) / static_cast<float>(p_warm));
                        } else {
                            float prog = std::min(1.0f, static_cast<float>(step - p_warm) / static_cast<float>(std::max<uint64_t>(1ULL, max_steps - p_warm)));
                            lr = f.peak_lr * (0.10f + 0.90f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
                        }
                        auto sq_sum = [](const std::vector<float>& g) -> double {
                            return vec_norm_sq_ps(g.data(), g.size());
                        };
                        double g_sq = sq_sum(d_tok) + sq_sum(d_rms_f);
                        for (size_t l = 0; l < probe_eng.cfg_.n_layers; ++l) {
                            g_sq += sq_sum(d_l[l].rms_att) + sq_sum(d_l[l].wq) + sq_sum(d_l[l].wk) +
                                    sq_sum(d_l[l].wv) + sq_sum(d_l[l].wo) + sq_sum(d_l[l].rms_ffn) +
                                    sq_sum(d_l[l].w_gate) + sq_sum(d_l[l].w_up) + sq_sum(d_l[l].w_down);
                        }
                        float g_norm = static_cast<float>(std::sqrt(g_sq)) * inv_bs;
                        float clip_lim = std::max(0.25f, f.grad_clip);
                        float g_scale = inv_bs * ((g_norm > clip_lim && std::isfinite(g_norm)) ? (clip_lim / g_norm) : 1.0f);
                        if (!std::isfinite(batch_loss) || !std::isfinite(g_sq) || !std::isfinite(g_norm)) continue;
                        auto p_upd = [&](std::vector<float>& w, const std::vector<float>& g,
                                         std::vector<float>& m, std::vector<float>& v, float wd) {
                            adamw_ema_update_array(w.data(), g.data(), m.data(), v.data(), nullptr,
                                                   w.size(), g_scale, 0.9f, probe_beta2, inv_bc1, inv_bc2,
                                                   lr, wd, 1e-8f, 0.995f);
                        };
                        p_upd(probe_eng.tok_emb_, d_tok, m_tok, v_tok, 0.0f);
                        p_upd(probe_eng.rms_final_, d_rms_f, m_rf, v_rf, 0.0f);
                        for (size_t l = 0; l < probe_eng.cfg_.n_layers; ++l) {
                            p_upd(probe_eng.layers_[l].rms_att, d_l[l].rms_att, m_l[l].rms_att, v_l[l].rms_att, 0.0f);
                            p_upd(probe_eng.layers_[l].wq, d_l[l].wq, m_l[l].wq, v_l[l].wq, f.weight_decay);
                            p_upd(probe_eng.layers_[l].wk, d_l[l].wk, m_l[l].wk, v_l[l].wk, f.weight_decay);
                            p_upd(probe_eng.layers_[l].wv, d_l[l].wv, m_l[l].wv, v_l[l].wv, f.weight_decay);
                            p_upd(probe_eng.layers_[l].wo, d_l[l].wo, m_l[l].wo, v_l[l].wo, f.weight_decay);
                            p_upd(probe_eng.layers_[l].rms_ffn, d_l[l].rms_ffn, m_l[l].rms_ffn, v_l[l].rms_ffn, 0.0f);
                            p_upd(probe_eng.layers_[l].w_gate, d_l[l].w_gate, m_l[l].w_gate, v_l[l].w_gate, f.weight_decay);
                            p_upd(probe_eng.layers_[l].w_up, d_l[l].w_up, m_l[l].w_up, v_l[l].w_up, f.weight_decay);
                            p_upd(probe_eng.layers_[l].w_down, d_l[l].w_down, m_l[l].w_down, v_l[l].w_down, f.weight_decay);
                        }
                        probe_eng.bump_weights_version();
                    }
                }

                // Apples-to-apples train eval vs val eval (both unsmoothed, dropout=0)
                double tr_eval = 0.0;
                const size_t te_n = std::min<size_t>(sp.val.size(), sp.tr.size());
                for (size_t i = 0; i < te_n; ++i) {
                    const std::vector<uint8_t>* mptr = sp.tr[i].loss_mask.empty() ? nullptr : &sp.tr[i].loss_mask;
                    tr_eval += probe_eng.eval_loss_seq(sp.tr[i].tok, sp.tr[i].plen, ws, 0.0f, false, mptr);
                }
                tr_eval = (te_n > 0) ? (tr_eval / static_cast<double>(te_n)) : 10.0;

                double val_loss = 0.0;
                for (const auto& vs : sp.val) {
                    const std::vector<uint8_t>* mptr = vs.loss_mask.empty() ? nullptr : &vs.loss_mask;
                    val_loss += probe_eng.eval_loss_seq(vs.tok, vs.plen, ws, 0.0f, false, mptr);
                }
                val_loss /= static_cast<double>(sp.val.size());
                const double val_bpb = (val_loss * sp.val_tok_per_byte) / kLn2;
                const double ref_equiv_loss = val_bpb * kLn2 * ref_bytes_per_tok;
                const double signed_gap = val_loss - tr_eval;
                f.probe_val_loss = val_loss;
                f.probe_gap = std::max(0.0, signed_gap);
                const double gap_pen = (f.probe_gap > 0.10) ? (0.45 * (f.probe_gap - 0.10)) : 0.0;
                res.val_losses[fi] = val_loss;
                res.val_bpbs[fi] = val_bpb;
                res.scores[fi] = ref_equiv_loss + gap_pen + (0.015 * f.analytic_score);
                double cand_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - cand_t0).count();
                size_t finished = done_cand.fetch_add(1, std::memory_order_relaxed) + 1;
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    std::cout << "[AutoML]   [" << finished << "/" << group.size() << "] " << f.tag
                              << " | tr=" << std::fixed << std::setprecision(3) << tr_eval
                              << " val=" << val_loss
                              << " bpb=" << val_bpb
                              << " gap=" << std::showpos << signed_gap << std::noshowpos
                              << " steps=" << step
                              << " (" << std::setprecision(1) << cand_sec << "s)"
                              << (dev ? (" [GPU" + std::to_string(dev->global_index) + "]") : " [CPU]")
                              << "\n";
                    std::cout.flush();
                }
            }
        };

        if (pool_ && group.size() > 1 && active_gpu_cnt != 1) {
            BlasSingleThreadGuard blas_guard(pool_->thread_count() > 1);
            pool_->run_per_thread(worker_fn);
        } else {
            worker_fn(0, 1);
        }
        return res;
    };

    // Stage 2: Deeper probe across diverse candidates (fast on resident GPU)
    const int stage2_ep = fast_gpu ? 6 : 2;
    const uint64_t stage2_max_steps = fast_gpu ? 48ULL : ((hw_.gpu_count > 0) ? 36ULL : 24ULL);
    ProbeGroupResult r1 = evaluate_probe_group(round1, splits_s2, stage2_ep, stage2_max_steps, 0xABCDEF1234ULL, false, "Stage-2");
    std::vector<size_t> order_r1(round1.size());
    std::iota(order_r1.begin(), order_r1.end(), 0);
    std::sort(order_r1.begin(), order_r1.end(), [&](size_t a, size_t b) {
        return r1.scores[a] < r1.scores[b];
    });

    // Stage 3: Successive Halving (top 50%, capped 4 CPU / 6 GPU) + fresh-slice seed-2 repeat + mid-probe divergence check
    std::vector<AutoHyperParams> finalists;
    std::vector<double> s2_finalist_scores;
    std::vector<double> s2_finalist_vals;
    std::vector<double> s2_finalist_bpbs;
    const size_t half_k = std::max<size_t>(std::min<size_t>(4U, order_r1.size()), order_r1.size() / 2U);
    const size_t finalist_k = std::min<size_t>(hw_.gpu_count == 0 ? 4U : 6U, half_k);
    finalists.reserve(finalist_k);
    s2_finalist_scores.reserve(finalist_k);
    s2_finalist_vals.reserve(finalist_k);
    s2_finalist_bpbs.reserve(finalist_k);
    for (size_t i = 0; i < finalist_k; ++i) {
        finalists.push_back(round1[order_r1[i]]);
        s2_finalist_scores.push_back(r1.scores[order_r1[i]]);
        s2_finalist_vals.push_back(r1.val_losses[order_r1[i]]);
        s2_finalist_bpbs.push_back(r1.val_bpbs[order_r1[i]]);
    }
    out_finalists_probed = finalists.size();

    auto splits_s3 = build_splits_for_stage(0x5EED3399ULL, tr_n_s3);
    auto ref_it_s3 = splits_s3.find(ref_vocab);
    if (ref_it_s3 == splits_s3.end() || ref_it_s3->second.tr.empty() || ref_it_s3->second.val.empty()) {
        if (out_reused_tok) {
            auto tit = tok_by_vocab.find(finalists.front().target_vocab);
            if (tit != tok_by_vocab.end()) out_reused_tok->load_raw(tit->second.vocab_bytes(), tit->second.merges());
        }
        return finalists.front();
    }
    const int stage3_ep = fast_gpu ? 8 : 3;
    const uint64_t stage3_max_steps = fast_gpu ? 100ULL : ((hw_.gpu_count > 0) ? 72ULL : 44ULL);
    ProbeGroupResult r2 = evaluate_probe_group(finalists, splits_s3, stage3_ep, stage3_max_steps, 0xF1EA571234ULL, fast_gpu, "Stage-3 (seed-2 repeat)");
    struct LeaderRow {
        size_t fi;
        double combined;
        double s2_val;
        double s3_val;
        double s3_bpb;
    };
    std::vector<LeaderRow> board;
    board.reserve(finalists.size());
    for (size_t fi = 0; fi < finalists.size(); ++fi) {
        const double bpb_delta_pen = 0.50 * std::max(0.0, (r2.val_bpbs[fi] - s2_finalist_bpbs[fi]) * kLn2 * ref_bytes_per_tok);
        // Weight Stage-3 (longer horizon, bigger split) higher than short Stage-2 screening
        const double combined = 0.30 * s2_finalist_scores[fi] + 0.70 * r2.scores[fi] + bpb_delta_pen;
        finalists[fi].probe_val_loss = 0.30 * s2_finalist_vals[fi] + 0.70 * r2.val_losses[fi];
        board.push_back({fi, combined, s2_finalist_vals[fi], r2.val_losses[fi], r2.val_bpbs[fi]});
    }
    std::sort(board.begin(), board.end(), [](const LeaderRow& a, const LeaderRow& b) {
        return a.combined < b.combined;
    });
    const double automl_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - automl_t0).count();
    std::cout << "[AutoML] Top Leaderboard (searched " << out_candidates_evaluated
              << " distinct configs in " << std::fixed << std::setprecision(1) << automl_sec << "s):\n";
    const size_t show_top = std::min<size_t>(5U, board.size());
    for (size_t r = 0; r < show_top; ++r) {
        const auto& row = board[r];
        const auto& cand = finalists[row.fi];
        std::cout << "[AutoML]   #" << (r + 1) << (r == 0 ? " * " : "   ")
                  << cand.tag
                  << " | score=" << std::fixed << std::setprecision(3) << row.combined
                  << " s2_val=" << row.s2_val
                  << " s3_val=" << row.s3_val
                  << " bpb=" << row.s3_bpb
                  << " drop=" << std::setprecision(2) << cand.dropout
                  << " lr=" << std::scientific << std::setprecision(2) << cand.peak_lr
                  << std::defaultfloat << "\n";
    }
    std::cout.flush();
    const size_t best_idx = board.front().fi;
    if (out_reused_tok) {
        auto tit = tok_by_vocab.find(finalists[best_idx].target_vocab);
        if (tit != tok_by_vocab.end()) {
            out_reused_tok->load_raw(tit->second.vocab_bytes(), tit->second.merges());
        }
    }
    return finalists[best_idx];
}

bool LityxNeuralEngine::enable_knowledge_pack(const std::string& pack_name, bool deep) {
    std::string norm = normalize_pack_name(pack_name);
    if (!is_valid_knowledge_pack(norm)) {
        std::cerr << "[Lityx AI] Error: Unknown knowledge pack '" << pack_name
                  << "'. Available: aimath, ailang, aiscience, aicode, ailogic, aiturkce, aihistory, aigeo, aicompute, aihealth, aiecon, aichat, aiall.\n";
        return false;
    }
    if (norm == "aiall") {
        for (const auto& m : list_knowledge_packs()) {
            if (normalize_pack_name(m.name) == "aiall") continue;
            enable_knowledge_pack(m.name, deep);
        }
        return true;
    }
    for (auto& existing : enabled_packs_) {
        if (existing.name == norm) {
            if (deep) existing.deep = true;
            return true;
        }
    }
    enabled_packs_.push_back({norm, deep});
    return true;
}

bool LityxNeuralEngine::train_on_dataset(const std::string& dataset_path, const std::string& out_lai_path) {
    return train_impl(dataset_path, out_lai_path, nullptr, "");
}

bool LityxNeuralEngine::fine_tune_on_dataset(const std::string& base_lai_path,
                                             const std::string& dataset_path,
                                             const std::string& out_lai_path,
                                             const FineTuneOptions& opts) {
    if (base_lai_path.empty()) {
        std::cerr << "[Lityx AI] Error: Base .lai model path is required for fine-tuning.\n";
        return false;
    }
    if (dataset_path.empty()) {
        std::cerr << "[Lityx AI] Error: Fine-tuning dataset path is required.\n";
        return false;
    }
    std::string load_err;
    if (!load_lai(base_lai_path, &load_err)) {
        std::cerr << "[Lityx AI] Error: Failed to load base model '" << base_lai_path
                  << "' for fine-tuning: " << load_err << "\n";
        return false;
    }
    if (!opts.system_prompt.empty()) {
        system_prompt_ = opts.system_prompt;
    }
    if (opts.has_precision_override) {
        precision_ = opts.precision_override;
    }
    return train_impl(dataset_path, out_lai_path, &opts, base_lai_path);
}

bool LityxNeuralEngine::train_impl(const std::string& dataset_path,
                                   const std::string& out_lai_path,
                                   const FineTuneOptions* ft_opts,
                                   const std::string& base_lai_path) {
    CoutStateGuard cout_guard(std::cout);
    const bool is_ft = (ft_opts != nullptr);
    const uint32_t ft_freeze_layers = is_ft ? std::min<uint32_t>(ft_opts->freeze_layers, cfg_.n_layers) : 0U;
    const bool ft_freeze_emb = is_ft && ft_opts->freeze_emb;
    const float ft_anchor_wd = is_ft ? std::max(0.0f, ft_opts->anchor_wd) : 0.0f;

    std::string resolved_out = out_lai_path;
    if (resolved_out.empty()) {
        if (is_ft) {
            std::filesystem::path bp(base_lai_path);
            resolved_out = (bp.parent_path() / (bp.stem().string() + "_ft.lai")).string();
        } else if (!dataset_path.empty()) {
            std::filesystem::path dp(dataset_path);
            resolved_out = (dp.parent_path() / (dp.stem().string() + ".lai")).string();
        }
        if (resolved_out.empty()) resolved_out = is_ft ? "model_ft.lai" : "model.lai";
    }

    hw_ = probe_hardware(resolved_out);
    if (!pool_) {
        uint32_t pool_threads = std::max(hw_.cpu_threads, hw_.gpu_count);
        pool_ = std::make_unique<ThreadPool>(pool_threads);
    }

    std::cout << "[Lityx AI] Hardware probed: " << hw_.cpu_threads << " CPU thread(s), "
              << hw_.gpu_count << " GPU(s)"
              << (hw_.gpu_count > 0 ? (" [" + hw_.gpu_backend + "]") : "")
              << (is_ft ? ". Loading fine-tune dataset...\n" : ". Loading dataset...\n");
    std::cout.flush();

    std::string err;
    std::vector<TrainingExample> user_dataset;
    if (!dataset_path.empty()) {
        user_dataset = load_dataset(dataset_path, err);
        if (user_dataset.empty()) {
            std::cerr << "[Lityx AI] Error: " << err << "\n";
            return false;
        }
    } else if (is_ft || enabled_packs_.empty()) {
        std::cerr << "[Lityx AI] Error: No dataset path or knowledge pack specified.\n";
        return false;
    }

    std::vector<TrainingExample> dataset;
    size_t user_pair_count = user_dataset.size();
    size_t pack_pair_count = 0;
    std::set<std::string> seen_prompts;
    std::set<std::string> seen_prompt_only;
    std::unordered_map<std::string, std::string> prompt_first_resp;
    size_t conflicting_user_prompts = 0;

    // Normalize prompt/response keys (case-, Turkish-, punctuation-, & whitespace-insensitive)
    // so merged heterogeneous datasets cannot flood duplicate/conflicting answers or leak across val.
    auto normalize_loose_key = [&](const std::string& raw) -> std::string {
        std::string f = fold_turkish_ascii(trim_str(raw));
        std::string out;
        out.reserve(f.size());
        bool prev_sp = true;
        for (unsigned char c : f) {
            if (std::isalnum(c)) {
                out.push_back(static_cast<char>(c));
                prev_sp = false;
            } else if (!prev_sp) {
                out.push_back(' ');
                prev_sp = true;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    };
    auto is_junk_text = [&](const std::string& raw) -> bool {
        std::string t = trim_str(raw);
        if (t.size() < 2) return true;
        size_t alnum_cnt = 0;
        for (unsigned char c : t) {
            if (c < 0x20U && c != '\n' && c != '\r' && c != '\t') return true;
            if (std::isalnum(c) || c >= 0x80U) ++alnum_cnt;
        }
        if (alnum_cnt == 0) return true;
        std::string low = fold_turkish_ascii(t);
        if (low == "null" || low == "none" || low == "nan" || low == "n/a" || low == "na" || low == "undefined") return true;
        return false;
    };
    auto response_quality_score = [&](const std::string& resp) -> int {
        int s = 0;
        std::string t = trim_str(resp);
        if (t.size() >= 12 && t.size() <= 600) s += 4;
        else if (t.size() >= 6) s += 2;
        if (!t.empty()) {
            char bk = t.back();
            if (bk == '.' || bk == '!' || bk == '?' || bk == ')' || bk == '}' || bk == '`') s += 3;
        }
        if (t.find('\n') != std::string::npos && t.size() <= 1200) s += 1;
        return s;
    };

    auto dedup_key_of = [&](const TrainingExample& ex) {
        const std::string& sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
        std::string k = "sys:" + normalize_loose_key(sys) + "\x1E";
        if (!ex.turns.empty()) {
            for (const auto& t : ex.turns) {
                k += t.role;
                k.push_back(':');
                k += normalize_loose_key(t.content);
                k.push_back('\x1E');
            }
            return k;
        }
        k += normalize_loose_key(ex.prompt);
        k.push_back('\x1F');
        k += normalize_loose_key(ex.response);
        return k;
    };

    size_t user_dup_prompts = 0;
    size_t dropped_junk = 0;
    size_t dropped_echo = 0;
    size_t dropped_boilerplate = 0;
    size_t dropped_conflicts = 0;
    const size_t boilerplate_trigger = std::max<size_t>(20, user_dataset.size() / 250);
    constexpr size_t MAX_BOILERPLATE_RESP_USES = 12;
    constexpr size_t MAX_CONFLICTS_PER_PROMPT = 3;

    // Pass 1: sanitize, exact+loose dedup, junk/echo filter
    std::vector<TrainingExample> pass1_user;
    pass1_user.reserve(user_dataset.size());
    std::unordered_map<std::string, size_t> resp_freq;
    std::unordered_map<std::string, std::vector<size_t>> prompt_to_indices;
    for (const auto& ex : user_dataset) {
        if (ex.turns.empty()) {
            if (is_junk_text(ex.prompt) || is_junk_text(ex.response)) {
                ++dropped_junk;
                continue;
            }
            std::string p_norm = normalize_loose_key(ex.prompt);
            std::string r_norm = normalize_loose_key(ex.response);
            if (p_norm.empty() || r_norm.empty()) {
                ++dropped_junk;
                continue;
            }
            if (p_norm == r_norm) {
                ++dropped_echo;
                continue;
            }
            std::string key = dedup_key_of(ex);
            if (!key.empty() && !seen_prompts.insert(key).second) {
                ++user_dup_prompts;
                continue;
            }
            seen_prompt_only.insert(p_norm);
            auto it = prompt_first_resp.find(p_norm);
            if (it == prompt_first_resp.end()) {
                prompt_first_resp.emplace(p_norm, r_norm);
            } else if (it->second != r_norm) {
                ++conflicting_user_prompts;
            }
            if (r_norm.size() >= 28) ++resp_freq[r_norm];
            prompt_to_indices[p_norm].push_back(pass1_user.size());
            pass1_user.push_back(ex);
        } else {
            bool has_valid_turn = false;
            for (const auto& t : ex.turns) {
                if ((t.role == "assistant" || t.role == "bot" || t.role == "model") && !is_junk_text(t.content)) {
                    has_valid_turn = true;
                    break;
                }
            }
            if (!has_valid_turn) {
                ++dropped_junk;
                continue;
            }
            std::string key = dedup_key_of(ex);
            if (!key.empty() && !seen_prompts.insert(key).second) {
                ++user_dup_prompts;
                continue;
            }
            pass1_user.push_back(ex);
        }
    }

    // Pass 2: cap extreme conflicting answers per identical normalized prompt & boilerplate response spam
    std::vector<uint8_t> keep_mask(pass1_user.size(), 1U);
    for (auto& kv : prompt_to_indices) {
        auto& lst = kv.second;
        if (lst.size() > MAX_CONFLICTS_PER_PROMPT) {
            std::stable_sort(lst.begin(), lst.end(), [&](size_t a, size_t b) {
                return response_quality_score(pass1_user[a].response) > response_quality_score(pass1_user[b].response);
            });
            for (size_t k = MAX_CONFLICTS_PER_PROMPT; k < lst.size(); ++k) {
                keep_mask[lst[k]] = 0U;
                ++dropped_conflicts;
            }
        }
    }
    std::unordered_map<std::string, size_t> resp_kept;
    std::vector<TrainingExample> dedup_user;
    dedup_user.reserve(pass1_user.size());
    for (size_t i = 0; i < pass1_user.size(); ++i) {
        if (!keep_mask[i]) continue;
        const auto& ex = pass1_user[i];
        if (ex.turns.empty()) {
            std::string r_norm = normalize_loose_key(ex.response);
            if (r_norm.size() >= 28 && resp_freq[r_norm] > boilerplate_trigger) {
                size_t& used = resp_kept[r_norm];
                if (used >= MAX_BOILERPLATE_RESP_USES) {
                    ++dropped_boilerplate;
                    continue;
                }
                ++used;
            }
        }
        dedup_user.push_back(ex);
    }
    if (user_dup_prompts > 0 || dropped_junk > 0 || dropped_echo > 0 || dropped_boilerplate > 0 || dropped_conflicts > 0) {
        std::cout << "[Data Guard] Filtered: dups=" << user_dup_prompts
                  << " junk=" << dropped_junk
                  << " echo=" << dropped_echo
                  << " boilerplate=" << dropped_boilerplate
                  << " conflicts_capped=" << dropped_conflicts
                  << " -> kept=" << dedup_user.size() << "/" << user_dataset.size() << "\n";
    }
    if (conflicting_user_prompts > 0) {
        std::cout << "[Lityx AI] Data Warning : " << conflicting_user_prompts
                  << " prompt(s) had conflicting responses (capped at " << MAX_CONFLICTS_PER_PROMPT
                  << " per normalized prompt to prevent word-blending).\n";
    }
    user_pair_count = dedup_user.size();

    // Split deduplicated user rows BEFORE any knowledge-pack mixing or upsampling
    // so the exact same user row can never appear in both train and val!
    for (const auto& ex : dedup_user) dataset.push_back(ex);

    std::vector<TrainingExample> pack_examples;
    if (!is_ft && !enabled_packs_.empty()) {
        std::vector<std::pair<std::string, std::string>> pack_pairs;
        for (const auto& spec : enabled_packs_) {
            append_knowledge_pack_examples(spec.name, spec.deep, pack_pairs);
        }
        for (auto& kv : pack_pairs) {
            std::string p_only = normalize_loose_key(kv.first);
            if (!p_only.empty() && seen_prompt_only.count(p_only) > 0) continue;
            if (!p_only.empty()) seen_prompt_only.insert(p_only);
            pack_examples.push_back(TrainingExample{std::move(kv.first), std::move(kv.second), {}, ""});
        }
        pack_pair_count = pack_examples.size();
        for (const auto& ex : pack_examples) dataset.push_back(ex);
    }

    if (dataset.empty()) {
        std::cerr << "[Lityx AI] Error: Combined training dataset is empty.\n";
        return false;
    }

    // Split held-out validation rows strictly on prompt-groups BEFORE any upsampling
    // so two conflicting answers for the same normalized prompt never leak across train & val.
    // For fine-tuning, enable held-out validation starting at 64 rows for honest base-vs-FT checks & WiSE-FT.
    const bool has_heldout_val = is_ft ? (dataset.size() >= 64) : (dataset.size() >= 200);
    std::vector<size_t> all_indices(dataset.size());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    std::vector<size_t> train_indices;
    std::vector<size_t> val_indices;
    if (has_heldout_val) {
        auto rough_char_len = [&](size_t idx) -> size_t {
            const auto& ex = dataset[idx];
            if (!ex.turns.empty()) {
                size_t total = 0;
                for (const auto& t : ex.turns) total += t.content.size();
                return total;
            }
            return ex.prompt.size() + ex.response.size();
        };
        auto group_key_of = [&](size_t idx) -> std::string {
            const auto& ex = dataset[idx];
            if (!ex.turns.empty()) {
                for (const auto& t : ex.turns) {
                    if (t.role == "user" || t.role == "human") return "u:" + normalize_loose_key(t.content);
                }
                return "m:" + std::to_string(idx);
            }
            return "p:" + normalize_loose_key(ex.prompt);
        };
        std::unordered_map<std::string, std::vector<size_t>> groups_map;
        groups_map.reserve(dataset.size());
        for (size_t idx : all_indices) {
            groups_map[group_key_of(idx)].push_back(idx);
        }
        struct SplitGroup { std::vector<size_t> members; size_t rep_len = 0; };
        std::vector<SplitGroup> groups;
        groups.reserve(groups_map.size());
        for (auto& kv : groups_map) {
            const size_t cnt = kv.second.size();
            if (cnt == 0) continue;
            size_t sum_l = 0;
            for (size_t idx : kv.second) sum_l += rough_char_len(idx);
            groups.push_back({std::move(kv.second), sum_l / cnt});
        }
        std::sort(groups.begin(), groups.end(), [](const SplitGroup& a, const SplitGroup& b) {
            return a.rep_len < b.rep_len;
        });
        const size_t val_cap = (dataset.size() >= 10000) ? 800U : 600U;
        const size_t min_val = is_ft ? 16U : 32U;
        size_t val_count = std::max<size_t>(min_val, std::min<size_t>(val_cap, (dataset.size() * 12U) / 100U));
        if (val_count >= dataset.size() / 2) val_count = std::max<size_t>(is_ft ? 8U : 16U, dataset.size() / 4);
        size_t target_groups = std::min<size_t>(groups.size() > 1 ? groups.size() - 1 : 0, val_count);
        std::vector<uint8_t> g_is_val(groups.size(), 0);
        for (size_t k = 0; k < target_groups; ++k) {
            size_t pos = ((k * 2ULL + 1ULL) * groups.size()) / (target_groups * 2ULL);
            if (pos >= groups.size()) pos = groups.size() - 1;
            while (g_is_val[pos] && pos + 1 < groups.size()) ++pos;
            while (g_is_val[pos] && pos > 0) --pos;
            g_is_val[pos] = 1;
        }
        val_indices.reserve(val_count + 32);
        train_indices.reserve(dataset.size());
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            for (size_t idx : groups[gi].members) {
                if (g_is_val[gi] && val_indices.size() < val_cap + 16) val_indices.push_back(idx);
                else train_indices.push_back(idx);
            }
        }
        std::mt19937_64 split_rng(0x56414C53504C4954ULL ^ static_cast<uint64_t>(dataset.size()));
        std::shuffle(train_indices.begin(), train_indices.end(), split_rng);
        std::shuffle(val_indices.begin(), val_indices.end(), split_rng);
    } else {
        train_indices = std::move(all_indices);
    }

    // Upsample ONLY user rows inside train_indices (never touch val_indices!)
    if (!is_ft && user_pair_count > 0 && pack_pair_count > 0 && user_pair_count * 4 < pack_pair_count) {
        std::vector<size_t> user_train_dup;
        for (size_t idx : train_indices) {
            if (idx < user_pair_count) user_train_dup.push_back(idx);
        }
        train_indices.insert(train_indices.end(), user_train_dup.begin(), user_train_dup.end());
    }

    // Optional replay dataset mixing for Fine-Tuning (mixed strictly into train_indices ONLY so
    // held-out val_indices honestly measures adaptation to the new dataset!).
    size_t replay_rows_added = 0;
    if (is_ft && !ft_opts->replay_data_path.empty()) {
        std::string r_err;
        auto replay_raw = load_dataset(ft_opts->replay_data_path, r_err);
        if (replay_raw.empty()) {
            std::cerr << "[Lityx AI] Warning: Replay dataset '" << ft_opts->replay_data_path
                      << "' could not be loaded (" << r_err << "); continuing without replay.\n";
        } else {
            std::vector<TrainingExample> replay_clean;
            replay_clean.reserve(replay_raw.size());
            std::set<std::string> replay_seen = seen_prompt_only;
            for (const auto& ex : replay_raw) {
                if (ex.turns.empty()) {
                    if (is_junk_text(ex.prompt) || is_junk_text(ex.response)) continue;
                    std::string pn = normalize_loose_key(ex.prompt);
                    std::string rn = normalize_loose_key(ex.response);
                    if (pn.empty() || rn.empty() || pn == rn) continue;
                    if (!replay_seen.insert(pn).second) continue;
                    replay_clean.push_back(ex);
                } else {
                    bool ok_turn = false;
                    for (const auto& t : ex.turns) {
                        if ((t.role == "assistant" || t.role == "bot" || t.role == "model") && !is_junk_text(t.content)) {
                            ok_turn = true;
                            break;
                        }
                    }
                    if (!ok_turn) continue;
                    std::string key = dedup_key_of(ex);
                    if (!key.empty() && !seen_prompts.insert(key).second) continue;
                    replay_clean.push_back(ex);
                }
            }
            std::mt19937_64 rrng(0x5245504C4159ULL ^ static_cast<uint64_t>(replay_clean.size()));
            std::shuffle(replay_clean.begin(), replay_clean.end(), rrng);
            const float eff_ratio = std::max(0.0f, std::min(1.0f, ft_opts->replay_ratio));
            const size_t replay_cap = std::max<size_t>(1, static_cast<size_t>(std::llround(
                static_cast<double>(train_indices.size()) * static_cast<double>(eff_ratio))));
            const size_t take = std::min(replay_clean.size(), replay_cap);
            dataset.reserve(dataset.size() + take);
            train_indices.reserve(train_indices.size() + take);
            for (size_t ri = 0; ri < take; ++ri) {
                size_t new_idx = dataset.size();
                dataset.push_back(std::move(replay_clean[ri]));
                train_indices.push_back(new_idx);
            }
            std::shuffle(train_indices.begin(), train_indices.end(), rrng);
            replay_rows_added = take;
            std::cout << "[FT Replay] Mixed " << replay_rows_added << " replay row(s) from '"
                      << ft_opts->replay_data_path << "' into TRAIN split only.\n";
        }
    }

    std::error_code tec;
    std::error_code fsec;
    size_t candidates_eval = 0, round1_probed = 0, finalists_probed = 0;
    bool loaded_bpe_from_ssd = false;
    bool reused_automl_bpe = false;
    AutoHyperParams hp;

    if (is_ft) {
        // Fine-Tuning: NEVER retrain BPE or alter model architecture! Keep loaded cfg_ & tokenizer_ exact.
        hp.cfg = cfg_;
        hp.target_vocab = cfg_.vocab_size;
        hp.tag = "finetune-keep-arch";
        const size_t n_tr = train_indices.size();
        if (ft_opts->epochs > 0) {
            hp.epochs = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(100, ft_opts->epochs)));
        } else {
            hp.epochs = (n_tr >= 10000) ? 2U
                      : (n_tr >= 4000)  ? 3U
                      : (n_tr >= 1000)  ? 4U
                      : (n_tr >= 300)   ? 6U
                                        : 8U;
        }
        if (hw_.gpu_count > 0) {
            hp.batch_size = (n_tr >= 4000) ? 32U : (n_tr >= 800) ? 16U : 8U;
        } else {
            hp.batch_size = (n_tr >= 4000) ? 16U : (n_tr >= 400) ? 8U : 4U;
        }
        if (hp.batch_size > n_tr && n_tr > 0) {
            hp.batch_size = static_cast<uint32_t>(std::max<size_t>(1, n_tr));
        }
        if (ft_opts->learning_rate > 0.0f) {
            hp.peak_lr = std::max(1.0e-6f, std::min(5.0e-3f, ft_opts->learning_rate));
        } else {
            // Conservative ~10-20x lower LR than scratch training, scaled by width
            float d_scale = std::sqrt(std::max(1.0f, static_cast<float>(cfg_.d_model) / 128.0f));
            float auto_lr = std::max(8.0e-5f, std::min(4.0e-4f, 4.0e-4f / d_scale));
            if (n_tr < 300) auto_lr *= 0.75f;
            hp.peak_lr = auto_lr;
        }
        hp.dropout = (n_tr < 400) ? 0.10f : 0.06f;
        hp.prompt_drop = 0.0f;
        hp.weight_decay = 0.01f;
        hp.label_smoothing = (n_tr < 400) ? 0.05f : 0.03f;
        hp.warmup_ratio = 0.12f;
        hp.min_lr_ratio = 0.08f;
        hp.grad_clip = 1.0f;
        hp.init_scale = 1.0f;
        std::cout << "[Lityx AI] Fine-Tune mode: preserving base architecture ("
                  << cfg_.n_layers << "L/d=" << cfg_.d_model << "/h=" << cfg_.n_heads
                  << "/ff=" << cfg_.d_ff << "/vocab=" << cfg_.vocab_size
                  << "/seq=" << cfg_.max_seq_len << ") and BPE tokenizer.\n";
        std::cout.flush();
    } else {
        std::filesystem::path ssd_ws_dir = get_private_cache_dir();
        prune_old_bpe_caches(ssd_ws_dir);

        // Build train-only view for hyperparameter search so val rows are never seen during tuning
        std::vector<TrainingExample> hp_train_view;
        hp_train_view.reserve(train_indices.size());
        for (size_t idx : train_indices) hp_train_view.push_back(dataset[idx]);

        BpeTokenizer automl_reused_tok;
        hp = select_optimal_hyperparams(
            hp_train_view, dataset_path, ssd_ws_dir.string(), candidates_eval, round1_probed, finalists_probed, &automl_reused_tok);

        // Private SSD-backed BPE cache keyed by full content hash of train split + config + packs
        uint64_t ds_hash = 14695981039346656037ULL;
        ds_hash = fnv1a_update(ds_hash, dataset_path.data(), dataset_path.size());
        uint64_t ds_size = dataset_path.empty() ? 0ULL : std::filesystem::file_size(dataset_path, fsec);
        uint64_t ds_rows = static_cast<uint64_t>(train_indices.size());
        ds_hash = fnv1a_update(ds_hash, &ds_size, sizeof(ds_size));
        ds_hash = fnv1a_update(ds_hash, &ds_rows, sizeof(ds_rows));
        ds_hash = fnv1a_update(ds_hash, &hp.target_vocab, sizeof(hp.target_vocab));
        ds_hash = fnv1a_update(ds_hash, system_prompt_.data(), system_prompt_.size());
        for (const auto& sp : enabled_packs_) {
            ds_hash = fnv1a_update(ds_hash, sp.name.data(), sp.name.size());
            uint8_t dflag = sp.deep ? 1U : 0U;
            ds_hash = fnv1a_update(ds_hash, &dflag, 1);
        }
        for (size_t idx : train_indices) {
            const auto& ex = dataset[idx];
            if (!ex.turns.empty()) {
                for (const auto& t : ex.turns) {
                    ds_hash = fnv1a_update(ds_hash, t.role.data(), t.role.size());
                    ds_hash = fnv1a_update(ds_hash, t.content.data(), t.content.size());
                }
            } else {
                ds_hash = fnv1a_update(ds_hash, ex.prompt.data(), ex.prompt.size());
                ds_hash = fnv1a_update(ds_hash, ex.response.data(), ex.response.size());
            }
            if (!ex.system_prompt.empty()) {
                ds_hash = fnv1a_update(ds_hash, ex.system_prompt.data(), ex.system_prompt.size());
            }
        }

        std::string bpe_cache_path;
        if (!ssd_ws_dir.empty()) {
            bpe_cache_path = (ssd_ws_dir / ("bpe_" + std::to_string(ds_hash) + ".bin")).string();
            std::ifstream bfs(bpe_cache_path, std::ios::binary);
            uint32_t magic = 0, vsz = 0, msz = 0;
            if (bfs && bfs.read(reinterpret_cast<char*>(&magic), 4) && magic == 0x42504535U &&
                bfs.read(reinterpret_cast<char*>(&vsz), 4) && bfs.read(reinterpret_cast<char*>(&msz), 4) &&
                vsz >= BpeTokenizer::BASE_VOCAB && vsz <= 32768 && msz <= vsz) {
                std::vector<std::string> vb(vsz);
                bool ok = true;
                for (uint32_t i = 0; i < vsz && ok; ++i) {
                    uint16_t tl = 0;
                    if (!bfs.read(reinterpret_cast<char*>(&tl), 2)) { ok = false; break; }
                    vb[i].resize(tl);
                    if (tl > 0 && !bfs.read(vb[i].data(), tl)) ok = false;
                }
                std::vector<BpeTokenizer::MergePair> mp(msz);
                for (uint32_t i = 0; i < msz && ok; ++i) {
                    if (!bfs.read(reinterpret_cast<char*>(&mp[i].left), 4) ||
                        !bfs.read(reinterpret_cast<char*>(&mp[i].right), 4) ||
                        !bfs.read(reinterpret_cast<char*>(&mp[i].merged_id), 4)) ok = false;
                }
                if (ok && tokenizer_.load_raw(std::move(vb), std::move(mp))) {
                    loaded_bpe_from_ssd = true;
                }
            }
        }
        if (!loaded_bpe_from_ssd && automl_reused_tok.vocab_size() > BpeTokenizer::BASE_VOCAB &&
            !automl_reused_tok.merges().empty()) {
            std::cout << "[Lityx AI] Selected [" << hp.tag << "] — reusing AutoML BPE tokenizer (vocab="
                      << automl_reused_tok.vocab_size() << ", merges=" << automl_reused_tok.merges().size() << ").\n";
            std::cout.flush();
            tokenizer_.load_raw(automl_reused_tok.vocab_bytes(), automl_reused_tok.merges());
            loaded_bpe_from_ssd = true;
            reused_automl_bpe = true;
        }
        if (!loaded_bpe_from_ssd) {
            const size_t bpe_step = std::max<size_t>(1, train_indices.size() / 16000);
            std::vector<std::string> corpus;
            corpus.reserve(std::min<size_t>(32000, train_indices.size() * 2));
            for (size_t i = 0; i < train_indices.size(); i += bpe_step) {
                const auto& ex = dataset[train_indices[i]];
                if (!ex.turns.empty()) {
                    for (const auto& t : ex.turns) corpus.push_back(t.content);
                } else {
                    corpus.push_back(ex.prompt);
                    corpus.push_back(ex.response);
                }
                if (!ex.system_prompt.empty()) corpus.push_back(ex.system_prompt);
            }
            if (!system_prompt_.empty()) {
                // Ensure model-level system_prompt_ merges cleanly into BPE instead of fragmenting into raw bytes
                const size_t sys_reps = std::min<size_t>(12, std::max<size_t>(2, (train_indices.size() + 199) / 200));
                for (size_t sr = 0; sr < sys_reps; ++sr) corpus.push_back(system_prompt_);
            }
            std::cout << "[Lityx AI] Selected [" << hp.tag << "] — training BPE tokenizer (vocab="
                      << hp.target_vocab << ", corpus=" << corpus.size() << " texts)...\n";
            std::cout.flush();
            tokenizer_.train(corpus, hp.target_vocab);
            if (!bpe_cache_path.empty()) {
                static std::atomic<uint64_t> bpe_tmp_seq{0};
                const uint64_t tmp_nonce = static_cast<uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count()) ^
                    (static_cast<uint64_t>(++bpe_tmp_seq) << 32) ^
                    static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
                const std::string tmp_bpe = bpe_cache_path + "." + std::to_string(tmp_nonce) + ".tmp";
                bool wrote_ok = false;
                {
                    std::ofstream bfs(tmp_bpe, std::ios::binary);
                    if (bfs) {
                        uint32_t magic = 0x42504535U;
                        uint32_t vsz = static_cast<uint32_t>(tokenizer_.vocab_bytes().size());
                        uint32_t msz = static_cast<uint32_t>(tokenizer_.merges().size());
                        bfs.write(reinterpret_cast<const char*>(&magic), 4);
                        bfs.write(reinterpret_cast<const char*>(&vsz), 4);
                        bfs.write(reinterpret_cast<const char*>(&msz), 4);
                        for (const auto& tok : tokenizer_.vocab_bytes()) {
                            uint16_t tl = static_cast<uint16_t>(tok.size());
                            bfs.write(reinterpret_cast<const char*>(&tl), 2);
                            if (tl > 0) bfs.write(tok.data(), tl);
                        }
                        for (const auto& mp : tokenizer_.merges()) {
                            bfs.write(reinterpret_cast<const char*>(&mp.left), 4);
                            bfs.write(reinterpret_cast<const char*>(&mp.right), 4);
                            bfs.write(reinterpret_cast<const char*>(&mp.merged_id), 4);
                        }
                        bfs.flush();
                        wrote_ok = bfs.good();
                    }
                }
                if (wrote_ok) {
                    std::error_code rec;
                    std::filesystem::rename(tmp_bpe, bpe_cache_path, rec);
                    if (rec) std::filesystem::remove(tmp_bpe, rec);
                } else {
                    std::error_code rec;
                    std::filesystem::remove(tmp_bpe, rec);
                }
            }
        }

        cfg_ = hp.cfg;
        cfg_.vocab_size = tokenizer_.vocab_size();
        init_weights_xavier(0x4C495459584149ULL ^ (static_cast<uint64_t>(dataset.size()) * 1315423911ULL), hp.init_scale);
    }

    struct EncodedVariant {
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> loss_mask;
        size_t prompt_len = 0;
    };
    struct SampleGroup {
        std::vector<EncodedVariant> variants;
    };

    auto strip_punct = [](std::string s) {
        while (!s.empty() && (s.back() == '?' || s.back() == '!' || s.back() == '.')) s.pop_back();
        return trim_str(s);
    };

    const bool compact_mode = (train_indices.size() > 6000);
    const size_t num_workers = std::max<size_t>(1, pool_ ? pool_->thread_count() : 1);

    std::vector<SampleGroup> samples;
    std::vector<uint32_t> csr_tokens;
    std::vector<uint64_t> csr_offsets;
    std::vector<uint32_t> csr_plens;
    std::vector<uint8_t> csr_loss_masks;
    std::vector<uint64_t> csr_loss_offsets;
    std::vector<EncodedVariant> val_probes;

    size_t num_sequences = 0;
    size_t tokens_per_epoch = 0;
    std::atomic<size_t> truncated_rows{0};
    std::atomic<size_t> max_tok_seen{0};
    auto record_tok_len = [&](size_t raw_len) {
        size_t prev = max_tok_seen.load(std::memory_order_relaxed);
        while (raw_len > prev && !max_tok_seen.compare_exchange_weak(prev, raw_len, std::memory_order_relaxed)) {}
    };

    std::cout << "[Lityx AI] Tokenizing " << train_indices.size() << " training rows"
              << (compact_mode ? " (compact CSR)" : "") << "...\n";
    std::cout.flush();

    if (!compact_mode) {
        std::vector<SampleGroup> raw_samples(train_indices.size());
        const bool add_lower_var = (train_indices.size() <= 1200);
        pool_->parallel_for_indexed(train_indices.size(), [&](size_t /*wid*/, size_t b, size_t e) {
            std::unordered_map<std::string, std::vector<uint32_t>> chunk_cache;
            chunk_cache.reserve(train_indices.size() > 1500 ? 8192 : 2048);
            for (size_t i = b; i < e; ++i) {
                const auto& ex = dataset[train_indices[i]];
                const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
                SampleGroup sg;
                bool row_truncated = false;
                auto finalize_ev = [&](EncodedVariant& ev) -> bool {
                    record_tok_len(ev.tokens.size());
                    if (ev.tokens.size() > cfg_.max_seq_len) {
                        row_truncated = true;
                        const size_t raw_resp = (ev.tokens.size() > ev.prompt_len) ? (ev.tokens.size() - ev.prompt_len) : 0;
                        // Do NOT inject a synthetic TOK_EOS at the truncation boundary (teaches mid-sentence stopping).
                        ev.tokens.resize(cfg_.max_seq_len);
                        if (!ev.loss_mask.empty()) {
                            ev.loss_mask.resize(cfg_.max_seq_len);
                        }
                        const size_t kept_resp = (ev.tokens.size() > ev.prompt_len) ? (ev.tokens.size() - ev.prompt_len) : 0;
                        // Drop severely over-truncated rows whose prompt ate nearly the entire response
                        if (raw_resp > 0 && kept_resp < std::min<size_t>(12, (raw_resp * 35U) / 100U)) {
                            return false;
                        }
                    }
                    return ev.tokens.size() >= 3 && (ev.prompt_len + 1 < ev.tokens.size());
                };
                if (!ex.turns.empty()) {
                    EncodedVariant ev;
                    ev.tokens = tokenizer_.encode_multiturn_sample(
                        ex.turns, ev.loss_mask, ev.prompt_len, &chunk_cache, eff_sys);
                    if (finalize_ev(ev)) sg.variants.push_back(std::move(ev));
                } else {
                    auto push_variant = [&](const std::string& p_text) {
                        if (p_text.empty()) return;
                        EncodedVariant ev;
                        ev.tokens = tokenizer_.encode_chat_sample(p_text, ex.response, ev.prompt_len, &chunk_cache, eff_sys);
                        if (finalize_ev(ev)) sg.variants.push_back(std::move(ev));
                    };
                    push_variant(ex.prompt);
                    // Preserve authentic Turkish characters and question structure:
                    // only add UTF-8 lowercase variant on small datasets (no keyword-stripping or ASCII-folding).
                    if (add_lower_var) {
                        std::string low_p = strip_punct(to_lower_utf8(ex.prompt));
                        if (!low_p.empty() && low_p != ex.prompt) push_variant(low_p);
                    }
                }
                if (row_truncated) truncated_rows.fetch_add(1, std::memory_order_relaxed);
                raw_samples[i] = std::move(sg);
            }
        });
        samples.reserve(train_indices.size());
        for (auto& sg : raw_samples) {
            if (!sg.variants.empty()) {
                tokens_per_epoch += sg.variants.front().tokens.size();
                samples.push_back(std::move(sg));
            }
        }
        num_sequences = samples.size();
    } else {
        // Tokenize into indexed slots so final CSR order is 100% deterministic across thread schedules
        struct CompactRow {
            std::vector<uint32_t> toks;
            std::vector<uint8_t> lmask;
            uint32_t plen = 0;
            bool valid = false;
        };
        std::vector<CompactRow> rows_out(train_indices.size());
        pool_->parallel_for_indexed(train_indices.size(), [&](size_t /*wid*/, size_t b, size_t e) {
            std::unordered_map<std::string, std::vector<uint32_t>> chunk_cache;
            chunk_cache.reserve(8192);
            for (size_t i = b; i < e; ++i) {
                const auto& ex = dataset[train_indices[i]];
                const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
                size_t plen = 0;
                std::vector<uint32_t> toks;
                std::vector<uint8_t> lmask;
                if (!ex.turns.empty()) {
                    toks = tokenizer_.encode_multiturn_sample(ex.turns, lmask, plen, &chunk_cache, eff_sys);
                } else {
                    toks = tokenizer_.encode_chat_sample(ex.prompt, ex.response, plen, &chunk_cache, eff_sys);
                }
                record_tok_len(toks.size());
                if (toks.size() > cfg_.max_seq_len) {
                    truncated_rows.fetch_add(1, std::memory_order_relaxed);
                    const size_t raw_resp = (toks.size() > plen) ? (toks.size() - plen) : 0;
                    // Do NOT inject a synthetic TOK_EOS at truncation boundary.
                    toks.resize(cfg_.max_seq_len);
                    if (!lmask.empty()) {
                        lmask.resize(cfg_.max_seq_len);
                    }
                    const size_t kept_resp = (toks.size() > plen) ? (toks.size() - plen) : 0;
                    if (raw_resp > 0 && kept_resp < std::min<size_t>(12, (raw_resp * 35U) / 100U)) {
                        continue;
                    }
                }
                // Skip samples whose prompt fills the entire context window (otherwise zero response tokens remain)
                if (toks.size() < 3 || plen + 1 >= toks.size()) continue;
                rows_out[i].toks = std::move(toks);
                rows_out[i].lmask = std::move(lmask);
                rows_out[i].plen = static_cast<uint32_t>(plen);
                rows_out[i].valid = true;
            }
        });

        size_t total_toks = 0;
        size_t total_masks = 0;
        size_t total_seqs = 0;
        for (const auto& rr : rows_out) {
            if (!rr.valid) continue;
            total_toks += rr.toks.size();
            total_masks += rr.lmask.size();
            ++total_seqs;
        }
        csr_tokens.reserve(total_toks);
        csr_offsets.reserve(total_seqs + 1);
        csr_plens.reserve(total_seqs);
        csr_loss_masks.reserve(total_masks);
        csr_loss_offsets.reserve(total_seqs + 1);
        csr_offsets.push_back(0ULL);
        csr_loss_offsets.push_back(0ULL);
        for (auto& rr : rows_out) {
            if (!rr.valid) continue;
            csr_tokens.insert(csr_tokens.end(), rr.toks.begin(), rr.toks.end());
            csr_offsets.push_back(csr_offsets.back() + static_cast<uint64_t>(rr.toks.size()));
            csr_plens.push_back(rr.plen);
            if (!rr.lmask.empty()) {
                csr_loss_masks.insert(csr_loss_masks.end(), rr.lmask.begin(), rr.lmask.end());
                csr_loss_offsets.push_back(csr_loss_offsets.back() + static_cast<uint64_t>(rr.lmask.size()));
            } else {
                csr_loss_offsets.push_back(csr_loss_offsets.back());
            }
            std::vector<uint32_t>().swap(rr.toks);
            std::vector<uint8_t>().swap(rr.lmask);
        }
        num_sequences = csr_plens.size();
        tokens_per_epoch = total_toks;
    }

    // Populate held-out validation probes (unseen rows when >= 200 pairs; perturbed fit probes otherwise)
    if (has_heldout_val) {
        val_probes.reserve(val_indices.size());
        for (size_t vi : val_indices) {
            const auto& ex = dataset[vi];
            const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
            EncodedVariant vp;
            if (!ex.turns.empty()) {
                vp.tokens = tokenizer_.encode_multiturn_sample(ex.turns, vp.loss_mask, vp.prompt_len, nullptr, eff_sys);
            } else {
                vp.tokens = tokenizer_.encode_chat_sample(ex.prompt, ex.response, vp.prompt_len, nullptr, eff_sys);
            }
            if (vp.tokens.size() > cfg_.max_seq_len) {
                vp.tokens.resize(cfg_.max_seq_len);
                if (!vp.loss_mask.empty()) {
                    vp.loss_mask.resize(cfg_.max_seq_len);
                }
            }
            if (vp.tokens.size() >= 3 && (vp.prompt_len + 1 < vp.tokens.size())) {
                val_probes.push_back(std::move(vp));
            }
        }
    } else {
        const size_t max_val = 12;
        val_probes.reserve(max_val);
        const size_t val_stride = std::max<size_t>(1, train_indices.size() / max_val);
        for (size_t i = 0; i < train_indices.size() && val_probes.size() < max_val; i += val_stride) {
            const auto& ex = dataset[train_indices[i]];
            const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
            EncodedVariant vp;
            if (!ex.turns.empty()) {
                vp.tokens = tokenizer_.encode_multiturn_sample(ex.turns, vp.loss_mask, vp.prompt_len, nullptr, eff_sys);
            } else {
                // Keep validation probes in-distribution with authentic UTF-8 Turkish prompts (no ASCII-folding or keyword stripping)
                std::string probe_p = (val_probes.size() % 2 == 0) ? ex.prompt : strip_punct(to_lower_utf8(ex.prompt));
                if (probe_p.empty()) probe_p = ex.prompt;
                vp.tokens = tokenizer_.encode_chat_sample(probe_p, ex.response, vp.prompt_len, nullptr, eff_sys);
            }
            if (vp.tokens.size() > cfg_.max_seq_len) {
                vp.tokens.resize(cfg_.max_seq_len);
                if (!vp.loss_mask.empty()) vp.loss_mask.resize(cfg_.max_seq_len);
            }
            if (vp.tokens.size() >= 3 && (vp.prompt_len + 1 < vp.tokens.size())) {
                val_probes.push_back(std::move(vp));
            }
        }
    }

    if (num_sequences == 0) {
        std::cerr << "[Lityx AI] Error: Failed to tokenize any training samples.\n";
        return false;
    }

    const uint32_t epochs = hp.epochs;
    const uint32_t batch_size = hp.batch_size;
    const float peak_lr = hp.peak_lr;
    const uint64_t params = compute_param_count();
    uint64_t est_bytes = 16384ULL;
    if (precision_ == ModelPrecision::F16) est_bytes += params * 2ULL;
    else if (precision_ == ModelPrecision::Q8_0) est_bytes += ((params + Q8_0_BLOCK_SIZE - 1) / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
    else est_bytes += params * 4ULL;

    created_unix_sec_ = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    format_version_ = 1;

    const std::string& effective_out_lai = resolved_out;
    const uint64_t f32_param_bytes = params * 4ULL;
    const size_t gpu_workers = std::min<size_t>(num_workers, hw_.gpu_count);
    // Avoid letting slow single-core CPU workers stall multi-GPU barriers on heavy models (>= 2.5M params)
    const bool pure_multi_gpu = (gpu_workers > 0 && params >= 2500000ULL);
    const size_t eff_train_workers = pure_multi_gpu ? gpu_workers : num_workers;
    size_t num_grad_workers = std::max<size_t>(1, std::min<size_t>(eff_train_workers, std::max<size_t>(1, batch_size)));
    const uint64_t ram_budget_bytes = (hw_.ram_free_mb > 0 ? hw_.ram_free_mb : 2048ULL) * 1024ULL * 1024ULL;
    const uint64_t initial_worker_grad_bytes = static_cast<uint64_t>(num_grad_workers) * f32_param_bytes;
    const uint64_t optimizer_ram_bytes = f32_param_bytes * 5ULL + initial_worker_grad_bytes; // w + g + m + v + ema + worker grads
    const bool use_ssd_ckpt_spill = (params > 15000000ULL) || (optimizer_ram_bytes > ram_budget_bytes);
    if (use_ssd_ckpt_spill && gpu_workers == 0 && f32_param_bytes > 0) {
        // Bound per-worker full gradient copies to fit comfortably inside RAM budget
        const uint64_t grad_ram_cap = (ram_budget_bytes > f32_param_bytes * 4ULL)
            ? (ram_budget_bytes - f32_param_bytes * 4ULL)
            : f32_param_bytes;
        const size_t max_grad_workers = std::max<size_t>(1, static_cast<size_t>(grad_ram_cap / f32_param_bytes));
        if (num_grad_workers > max_grad_workers) num_grad_workers = max_grad_workers;
    }
    static std::atomic<uint64_t> ckpt_tmp_seq{0};
    const uint64_t ckpt_nonce = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()) ^
        (static_cast<uint64_t>(++ckpt_tmp_seq) << 32);
    const std::string ssd_ckpt_path = effective_out_lai + ".ckpt." + std::to_string(ckpt_nonce) + ".tmp";
    struct CkptCleanupGuard {
        std::string path;
        ~CkptCleanupGuard() {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } ckpt_guard{use_ssd_ckpt_spill ? ssd_ckpt_path : std::string{}};
    const char* prec_label = (precision_ == ModelPrecision::F16) ? "f16"
                           : ((precision_ == ModelPrecision::Q8_0) ? "q8" : "f32");

    std::cout << "=================================================================\n";
    if (is_ft) {
        std::cout << " Lityx Neural AI Engine v1.0 — Professional Fine-Tuner (Anti-Forget)\n";
        std::cout << "=================================================================\n";
        std::cout << " Base Model   : " << base_lai_path << "\n";
    } else {
        std::cout << " Lityx Neural AI Engine v1.0 — High-Speed Generalized Trainer\n";
        std::cout << "=================================================================\n";
    }
    std::cout << " Model Name   : " << name_ << " (preset: " << preset_
              << ", format: .lai v1, precision: " << prec_label << ")\n";
    std::cout << " Dataset      : " << (dataset_path.empty() ? "(built-in knowledge packs)" : dataset_path)
              << " (" << dataset.size() << " pairs";
    if (replay_rows_added > 0) {
        std::cout << ": " << (dataset.size() - replay_rows_added) << " new + " << replay_rows_added << " replay";
    } else if (pack_pair_count > 0) {
        std::cout << ": " << user_pair_count << " user + " << pack_pair_count << " pack";
    }
    if (has_heldout_val) {
        std::cout << " | train=" << num_sequences << (compact_mode ? " compact-CSR seqs, val=" : " seqs, val=")
                  << val_indices.size() << " seqs, " << tokens_per_epoch << " tok/epoch)\n";
    } else {
        std::cout << ", " << num_sequences << (compact_mode ? " compact-CSR seqs, " : " sequences, ")
                  << tokens_per_epoch << " tok/epoch)\n";
    }
    if (!enabled_packs_.empty()) {
        std::cout << " Knowledge    : ";
        for (size_t pi = 0; pi < enabled_packs_.size(); ++pi) {
            if (pi > 0) std::cout << ", ";
            std::cout << "std:" << enabled_packs_[pi].name << (enabled_packs_[pi].deep ? "[deep]" : "");
        }
        std::cout << "\n";
    }
    // Compute compact dataset & BPE efficiency diagnostics for transparent reporting
    size_t ds_total_chars = 0;
    size_t ds_non_ascii_bytes = 0;
    std::unordered_map<std::string, uint8_t> ds_uniq_words;
    ds_uniq_words.reserve(std::min<size_t>(65536, dataset.size() * 8 + 128));
    const size_t diag_step = (dataset.size() <= 5000) ? 1 : std::max<size_t>(1, dataset.size() / 1500);
    size_t diag_rows = 0;
    auto diag_scan = [&](const std::string& txt) {
        ds_total_chars += txt.size();
        std::string cur;
        for (unsigned char c : txt) {
            if (c >= 0x80U) ++ds_non_ascii_bytes;
            if (std::isalnum(c) || c >= 0x80U) cur.push_back(static_cast<char>(c));
            else if (!cur.empty()) { ds_uniq_words.emplace(cur, 1U); cur.clear(); }
        }
        if (!cur.empty()) ds_uniq_words.emplace(cur, 1U);
    };
    for (size_t di = 0; di < dataset.size(); di += diag_step) {
        ++diag_rows;
        const auto& ex = dataset[di];
        if (!ex.turns.empty()) {
            for (const auto& t : ex.turns) diag_scan(t.content);
        } else {
            diag_scan(ex.prompt);
            diag_scan(ex.response);
        }
        const std::string& eff_sys = !ex.system_prompt.empty() ? ex.system_prompt : system_prompt_;
        if (!eff_sys.empty()) diag_scan(eff_sys);
    }
    double avg_tok_per_seq = num_sequences > 0 ? (static_cast<double>(tokens_per_epoch) / static_cast<double>(num_sequences)) : 0.0;
    double est_chars_per_tok = (diag_rows > 0 && avg_tok_per_seq > 1.0)
        ? ((static_cast<double>(ds_total_chars) / static_cast<double>(diag_rows)) / avg_tok_per_seq)
        : 0.0;
    double non_ascii_pct = ds_total_chars > 0 ? (100.0 * static_cast<double>(ds_non_ascii_bytes) / static_cast<double>(ds_total_chars)) : 0.0;

    const CudaResidentApi* cuda_api = nullptr;
    void* cuda_handle = nullptr;
    int cuda_micro_bs = 0;
    int cuda_n_gpus = 0;
    const bool use_ema = !use_ssd_ckpt_spill;
    const bool skip_cuda_for_freeze = is_ft && (ft_freeze_emb || ft_freeze_layers > 0);
    if (skip_cuda_for_freeze && hw_.gpu_count > 0) {
        std::cout << " Freeze Plan  : freeze_emb=" << (ft_freeze_emb ? "true" : "false")
                  << ", freeze_layers=" << ft_freeze_layers
                  << " (running exact per-step CPU optimizer so frozen layers never drift)\n";
    }
    if (!skip_cuda_for_freeze && hw_.gpu_count > 0 &&
        (hw_.gpu_backend.find("CUDA") != std::string::npos ||
         hw_.gpu_backend.find("ROCm") != std::string::npos ||
         hw_.gpu_backend.find("HIP") != std::string::npos ||
         hw_.gpu_backend.find("Metal") != std::string::npos ||
         hw_.gpu_backend.find("SYCL") != std::string::npos ||
         hw_.gpu_backend.find("oneMKL") != std::string::npos) &&
        cfg_.n_heads > 0 && (cfg_.d_model % cfg_.n_heads == 0) && (((cfg_.d_model / cfg_.n_heads) % 2) == 0)) {
        cuda_api = load_gpu_resident_api_for(hw_.gpu_backend);
        if (cuda_api) {
            cuda_n_gpus = static_cast<int>(hw_.gpu_count);
            cuda_micro_bs = choose_cuda_micro_bs(hw_, params, cfg_.max_seq_len, cfg_.vocab_size, cfg_.d_model, cfg_.d_ff, cfg_.n_layers, cfg_.n_heads);
            cuda_handle = cuda_api->create(
                cuda_n_gpus,
                static_cast<int>(cfg_.n_layers),
                static_cast<int>(cfg_.d_model),
                static_cast<int>(cfg_.n_heads),
                static_cast<int>(cfg_.d_ff),
                static_cast<int>(cfg_.vocab_size),
                static_cast<int>(cfg_.max_seq_len),
                cuda_micro_bs,
                cfg_.norm_eps,
                use_ema ? 1 : 0,
                rope_cos_.data(),
                rope_sin_.data());
            if (!cuda_handle) {
                cuda_api = nullptr;
                cuda_n_gpus = 0;
                cuda_micro_bs = 0;
            }
        }
    }
    struct CudaResidentGuard {
        const CudaResidentApi* api;
        void* handle;
        ~CudaResidentGuard() { if (api && handle) api->destroy(handle); }
    } cuda_guard{cuda_api, cuda_handle};
    const bool cuda_res_active = (cuda_api != nullptr && cuda_handle != nullptr);

    const size_t trunc_cnt = truncated_rows.load(std::memory_order_relaxed);
    const double trunc_pct = num_sequences > 0 ? (100.0 * static_cast<double>(trunc_cnt) / static_cast<double>(num_sequences)) : 0.0;
    const size_t max_tok_val = max_tok_seen.load(std::memory_order_relaxed);
    const bool cuda_amp_active = (cuda_res_active && cuda_api->is_amp && cuda_api->is_amp(cuda_handle) != 0);

    std::cout << " Output File  : " << effective_out_lai << " (est. ~" << format_bytes(est_bytes) << ")\n";
    std::cout << " Data Profile : uniq_words=" << ds_uniq_words.size()
              << " | avg_tok=" << std::fixed << std::setprecision(1) << avg_tok_per_seq
              << " | max_tok=" << max_tok_val
              << " | truncated=" << trunc_pct << "%"
              << " | utf8_nonascii=" << non_ascii_pct << "%";
    if (user_dup_prompts > 0) std::cout << " | dup_prompts=" << user_dup_prompts;
    std::cout << "\n";
    if (trunc_pct > 5.0) {
        std::cout << " Data Warning : " << std::fixed << std::setprecision(1) << trunc_pct
                  << "% of training sequences exceeded seq=" << cfg_.max_seq_len
                  << " (consider raising max_seq_len=320).\n";
    }
    std::cout << " Tokenizer    : BPE vocab=" << cfg_.vocab_size
              << " | merges=" << tokenizer_.merges().size()
              << (est_chars_per_tok > 0.1 ? ([&]() { std::ostringstream cs; cs << " | " << std::fixed << std::setprecision(2) << est_chars_per_tok << " chars/tok"; return cs.str(); }()) : "")
              << (is_ft ? " [kept-base]" : (reused_automl_bpe ? " [automl-reuse]" : (loaded_bpe_from_ssd ? " [cache-hit]" : " [fresh]"))) << "\n";
    std::cout << " Architecture : " << cfg_.n_layers << "L | d=" << cfg_.d_model
              << " | heads=" << cfg_.n_heads << " | ff=" << cfg_.d_ff
              << " | vocab=" << cfg_.vocab_size << " | params=" << params << "\n";
    std::cout << " CPU / Cores  : " << hw_.cpu_brand << " (" << hw_.cpu_physical_cores << "C / "
              << hw_.cpu_threads << "T"
              << (hw_.cpu_ghz > 0.1 ? ([&]() { std::ostringstream gs; gs << " @ " << std::fixed << std::setprecision(2) << hw_.cpu_ghz << " GHz"; return gs.str(); }()) : "")
              << ")" << (hw_.avx2_supported ? (hw_.fma_supported ? " [AVX2+FMA]" : " [AVX2]") : (hw_.neon_supported ? " [NEON]" : "")) << "\n";
    if (hw_.gpu_count > 0) {
        const char* cluster_mode = cuda_res_active
            ? (hw_.gpu_count >= 2 ? "Multi-GPU Data-Parallel (Resident VRAM)" : "GPU Resident VRAM")
            : (pure_multi_gpu
                ? (hw_.gpu_count >= 2 ? "Multi-GPU Dedicated" : "GPU Dedicated")
                : (hw_.gpu_count >= 2 ? "Multi-GPU + CPU Hybrid" : "GPU + CPU Hybrid"));
        std::cout << " GPU Cluster  : " << hw_.gpu_count << " device(s) active [" << hw_.gpu_backend
                  << (cuda_res_active ? " Resident" : "")
                  << "] | Total VRAM " << std::fixed << std::setprecision(1)
                  << (static_cast<double>(hw_.total_gpu_vram_mb) / 1024.0) << " GB | Mode: "
                  << cluster_mode << "\n";
        for (const auto& g : hw_.gpus) {
            std::cout << "   [GPU " << g.global_index << "]   : " << g.name
                      << " (" << g.backend << ", " << g.compute_units << " CUs, "
                      << std::fixed << std::setprecision(1) << (static_cast<double>(g.vram_total_mb) / 1024.0) << " GB VRAM)\n";
        }
    } else if (hw_.gpu_detected) {
        std::cout << " GPU Cluster  : Detected " << hw_.gpu_name
                  << " (no active CUDA/ROCm/OpenCL kernel driver; running CPU AVX2/BLAS)\n";
    } else {
        std::cout << " GPU Cluster  : None (running Multi-Core CPU AVX2/BLAS Hybrid)\n";
    }
    const size_t cpu_grad_workers = (num_grad_workers > gpu_workers) ? (num_grad_workers - gpu_workers) : 0ULL;
    if (cuda_res_active) {
        const int eff_per_gpu = std::max(1, std::min(cuda_micro_bs,
            static_cast<int>((batch_size + static_cast<size_t>(cuda_n_gpus) - 1) / static_cast<size_t>(cuda_n_gpus))));
        std::cout << " Engine Math  : CUDA/cuBLAS Resident (" << cuda_n_gpus << " GPU, micro_bs=" << eff_per_gpu;
        if (cuda_micro_bs > eff_per_gpu) std::cout << "/cap=" << cuda_micro_bs;
        std::cout << (cuda_amp_active ? ", AMP FP16 Tensor Core + FP32 Master" : ", FP32 Exact") << ")\n";
    } else {
        std::cout << " Engine Math  : " << hw_.blas_backend
                  << (gpu_workers > 0
                      ? (" + " + hw_.gpu_backend + " (" + std::to_string(gpu_workers) + " GPU"
                         + (pure_multi_gpu ? " dedicated" : (" + " + std::to_string(cpu_grad_workers) + " CPU"))
                         + " workers)")
                      : "") << "\n";
    }
    std::cout << " RAM & SSD    : RAM " << std::fixed << std::setprecision(1)
              << (static_cast<double>(hw_.ram_free_mb) / 1024.0) << "/" << (static_cast<double>(hw_.ram_total_mb) / 1024.0) << " GB | "
              << hw_.storage_type << " " << hw_.storage_free_gb << " GB free"
              << (is_ft ? " [Base-BPE]" : (reused_automl_bpe ? " [AutoML-BPE]" : (loaded_bpe_from_ssd ? " [SSD-Cache Hit]" : " [SSD-Cache Active]")))
              << (use_ssd_ckpt_spill ? " [SSD-Ckpt]" : " [RAM-Fast]") << "\n";
    if (is_ft) {
        std::cout << " FT Plan      : " << epochs << " max epochs | batch=" << batch_size
                  << " | lr=" << std::scientific << std::setprecision(2) << peak_lr << std::defaultfloat
                  << " | drop=" << std::fixed << std::setprecision(2) << hp.dropout
                  << " | ls=" << hp.label_smoothing
                  << " | anchor_wd=" << (cuda_res_active ? 0.0f : ft_anchor_wd)
                  << " | wise_ft=" << (ft_opts->wise_ft_alpha < 0.0f ? "auto" : std::to_string(ft_opts->wise_ft_alpha))
                  << " | freeze_emb=" << (ft_freeze_emb ? "1" : "0")
                  << " | freeze_L=" << ft_freeze_layers << "\n";
    } else {
        std::cout << " AutoML Search: " << candidates_eval << " configs -> Stage-2 (" << round1_probed
                  << " probed) -> Stage-3 (" << finalists_probed << " probed) -> Selected [" << hp.tag << "]\n";
        std::cout << " Anti-Mem Plan: " << epochs << " max epochs | batch=" << batch_size
                  << " | lr=" << std::scientific << std::setprecision(2) << peak_lr << std::defaultfloat
                  << " | drop=" << std::fixed << std::setprecision(2) << hp.dropout
                  << " | wd=" << hp.weight_decay << " | ls=" << hp.label_smoothing
                  << " | clip=" << hp.grad_clip << " | seq=" << cfg_.max_seq_len << "\n";
    }
    std::cout << "-----------------------------------------------------------------\n";
    std::cout.flush();

    // Skip allocating multi-copy CPU gradient & AdamW moment buffers when CUDA resident trainer runs on GPU.
    struct WorkerTrainState {
        std::vector<float> d_tok;
        std::vector<float> d_rms_f;
        std::vector<LayerGrads> d_l;
        SeqWorkspace ws;
        std::vector<uint32_t> scratch_tokens;
        std::vector<uint8_t> scratch_loss_mask;
        double loss = 0.0;
        size_t count = 0;
        uint64_t tokens_done = 0;
    };
    std::vector<float> d_tok_emb, d_rms_final, m_tok, v_tok, m_rms_f, v_rms_f;
    std::vector<LayerGrads> d_layers(cfg_.n_layers);
    std::vector<LayerWeights> m_layers(cfg_.n_layers), v_layers(cfg_.n_layers);
    std::vector<WorkerTrainState> wstates(num_grad_workers);
    auto init_cpu_train_buffers = [&]() {
        if (!d_tok_emb.empty()) return;
        d_tok_emb.assign(tok_emb_.size(), 0.0f);
        d_rms_final.assign(rms_final_.size(), 0.0f);
        m_tok.assign(tok_emb_.size(), 0.0f);
        v_tok.assign(tok_emb_.size(), 0.0f);
        m_rms_f.assign(rms_final_.size(), 0.0f);
        v_rms_f.assign(rms_final_.size(), 0.0f);
        for (size_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[l];
            auto init_grad = [&](LayerGrads& g) {
                g.rms_att.assign(lw.rms_att.size(), 0.0f); g.wq.assign(lw.wq.size(), 0.0f);
                g.wk.assign(lw.wk.size(), 0.0f); g.wv.assign(lw.wv.size(), 0.0f);
                g.wo.assign(lw.wo.size(), 0.0f); g.rms_ffn.assign(lw.rms_ffn.size(), 0.0f);
                g.w_gate.assign(lw.w_gate.size(), 0.0f); g.w_up.assign(lw.w_up.size(), 0.0f);
                g.w_down.assign(lw.w_down.size(), 0.0f);
            };
            init_grad(d_layers[l]);
            auto init_moment = [&](LayerWeights& mw) {
                mw.rms_att.assign(lw.rms_att.size(), 0.0f); mw.wq.assign(lw.wq.size(), 0.0f);
                mw.wk.assign(lw.wk.size(), 0.0f); mw.wv.assign(lw.wv.size(), 0.0f);
                mw.wo.assign(lw.wo.size(), 0.0f); mw.rms_ffn.assign(lw.rms_ffn.size(), 0.0f);
                mw.w_gate.assign(lw.w_gate.size(), 0.0f); mw.w_up.assign(lw.w_up.size(), 0.0f);
                mw.w_down.assign(lw.w_down.size(), 0.0f);
            };
            init_moment(m_layers[l]);
            init_moment(v_layers[l]);
        }
        for (auto& ws_state : wstates) {
            ws_state.d_tok.assign(tok_emb_.size(), 0.0f);
            ws_state.d_rms_f.assign(rms_final_.size(), 0.0f);
            ws_state.d_l.resize(cfg_.n_layers);
            for (size_t l = 0; l < cfg_.n_layers; ++l) {
                const auto& lw = layers_[l];
                ws_state.d_l[l].rms_att.assign(lw.rms_att.size(), 0.0f);
                ws_state.d_l[l].wq.assign(lw.wq.size(), 0.0f);
                ws_state.d_l[l].wk.assign(lw.wk.size(), 0.0f);
                ws_state.d_l[l].wv.assign(lw.wv.size(), 0.0f);
                ws_state.d_l[l].wo.assign(lw.wo.size(), 0.0f);
                ws_state.d_l[l].rms_ffn.assign(lw.rms_ffn.size(), 0.0f);
                ws_state.d_l[l].w_gate.assign(lw.w_gate.size(), 0.0f);
                ws_state.d_l[l].w_up.assign(lw.w_up.size(), 0.0f);
                ws_state.d_l[l].w_down.assign(lw.w_down.size(), 0.0f);
            }
        }
    };
    if (!cuda_res_active) {
        init_cpu_train_buffers();
    }
    std::vector<uint8_t> ws_touched(num_grad_workers, 0);

    // Snapshot base weights in RAM for Fine-Tuning (L2-SP anchor regularization, exact freezing, WiSE-FT merge)
    const bool have_base_snapshot = is_ft && (f32_param_bytes <= (ram_budget_bytes / 3ULL + 64ULL * 1024ULL * 1024ULL));
    std::vector<float> base_tok_emb;
    std::vector<float> base_rms_final;
    std::vector<LayerWeights> base_layers;
    if (have_base_snapshot) {
        base_tok_emb = tok_emb_;
        base_rms_final = rms_final_;
        base_layers = layers_;
    }

    struct TensorRef {
        std::vector<float>* w;
        std::vector<float>* g;
        std::vector<float>* m;
        std::vector<float>* v;
        float wd;
        bool frozen;
        const std::vector<float>* anchor_w;
        float anchor_wd;
    };
    const bool use_l2sp = (is_ft && have_base_snapshot && !cuda_res_active && ft_anchor_wd > 0.0f);
    std::vector<TensorRef> trefs;
    trefs.reserve(2 + cfg_.n_layers * 9);
    trefs.push_back({&tok_emb_, &d_tok_emb, &m_tok, &v_tok, 0.0f, ft_freeze_emb,
                     use_l2sp ? &base_tok_emb : nullptr, use_l2sp ? (ft_anchor_wd * 0.5f) : 0.0f});
    trefs.push_back({&rms_final_, &d_rms_final, &m_rms_f, &v_rms_f, 0.0f, false,
                     use_l2sp ? &base_rms_final : nullptr, use_l2sp ? (ft_anchor_wd * 0.25f) : 0.0f});
    for (size_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l]; auto& gl = d_layers[l];
        auto& ml = m_layers[l]; auto& vl = v_layers[l];
        const bool l_frozen = (l < ft_freeze_layers);
        const float mat_wd = use_l2sp ? 0.0f : hp.weight_decay;
        const float mat_awd = use_l2sp ? ft_anchor_wd : 0.0f;
        const LayerWeights* bl = use_l2sp ? &base_layers[l] : nullptr;
        trefs.push_back({&lw.rms_att, &gl.rms_att, &ml.rms_att, &vl.rms_att, 0.0f, l_frozen, bl ? &bl->rms_att : nullptr, use_l2sp ? (ft_anchor_wd * 0.25f) : 0.0f});
        trefs.push_back({&lw.wq, &gl.wq, &ml.wq, &vl.wq, mat_wd, l_frozen, bl ? &bl->wq : nullptr, mat_awd});
        trefs.push_back({&lw.wk, &gl.wk, &ml.wk, &vl.wk, mat_wd, l_frozen, bl ? &bl->wk : nullptr, mat_awd});
        trefs.push_back({&lw.wv, &gl.wv, &ml.wv, &vl.wv, mat_wd, l_frozen, bl ? &bl->wv : nullptr, mat_awd});
        trefs.push_back({&lw.wo, &gl.wo, &ml.wo, &vl.wo, mat_wd, l_frozen, bl ? &bl->wo : nullptr, mat_awd});
        trefs.push_back({&lw.rms_ffn, &gl.rms_ffn, &ml.rms_ffn, &vl.rms_ffn, 0.0f, l_frozen, bl ? &bl->rms_ffn : nullptr, use_l2sp ? (ft_anchor_wd * 0.25f) : 0.0f});
        trefs.push_back({&lw.w_gate, &gl.w_gate, &ml.w_gate, &vl.w_gate, mat_wd, l_frozen, bl ? &bl->w_gate : nullptr, mat_awd});
        trefs.push_back({&lw.w_up, &gl.w_up, &ml.w_up, &vl.w_up, mat_wd, l_frozen, bl ? &bl->w_up : nullptr, mat_awd});
        trefs.push_back({&lw.w_down, &gl.w_down, &ml.w_down, &vl.w_down, mat_wd, l_frozen, bl ? &bl->w_down : nullptr, mat_awd});
    }

    auto get_worker_grad_ptr = [&](size_t wid, size_t tidx) -> const std::vector<float>& {
        auto& ws_st = wstates[wid];
        if (tidx == 0) return ws_st.d_tok;
        if (tidx == 1) return ws_st.d_rms_f;
        size_t rem = tidx - 2;
        size_t l = rem / 9;
        size_t k = rem % 9;
        const auto& gl = ws_st.d_l[l];
        switch (k) {
            case 0: return gl.rms_att; case 1: return gl.wq; case 2: return gl.wk;
            case 3: return gl.wv; case 4: return gl.wo; case 5: return gl.rms_ffn;
            case 6: return gl.w_gate; case 7: return gl.w_up; default: return gl.w_down;
        }
    };

    const size_t steps_per_epoch = (num_sequences + batch_size - 1) / batch_size;
    const uint64_t total_steps = std::max<uint64_t>(1, static_cast<uint64_t>(epochs) * steps_per_epoch);
    const uint64_t warmup_steps = std::max<uint64_t>(2, static_cast<uint64_t>(std::llround(
        static_cast<double>(total_steps) * std::max(0.02f, std::min(0.25f, hp.warmup_ratio)))));
    const float min_lr = peak_lr * std::max(0.005f, std::min(0.25f, hp.min_lr_ratio));
    const float beta1 = 0.9f;
    const float beta2 = (num_sequences <= 1500) ? 0.95f : 0.98f;
    const float eps = 1e-8f;

    double best_gen_loss = std::numeric_limits<double>::max();
    double best_train_loss = std::numeric_limits<double>::max();
    uint64_t best_epoch = 0;
    uint64_t best_eval_step = 0;
    bool best_was_ema = false;
    bool best_ckpt_stored = false;
    std::vector<float> best_tok_emb;
    std::vector<float> best_rms_final;
    std::vector<LayerWeights> best_layers;
    bool has_ssd_ckpt = false;

    bool cuda_weights_uploaded = false;
    if (cuda_res_active) {
        cuda_weights_uploaded = true;
        for (size_t ti = 0; ti < trefs.size(); ++ti) {
            if (!cuda_api->upload_tensor(cuda_handle, static_cast<int>(ti), trefs[ti].w->data(), trefs[ti].w->size())) {
                cuda_weights_uploaded = false;
                break;
            }
        }
        if (!cuda_weights_uploaded) {
            std::cerr << "[Lityx AI] Warning: CUDA resident weight upload failed; falling back to CPU/GEMM path.\n";
            init_cpu_train_buffers();
        }
    }
    const bool use_cuda_res = (cuda_res_active && cuda_weights_uploaded);
    auto cuda_download_all_weights = [&](int from_ema) -> bool {
        if (!use_cuda_res) return false;
        for (size_t ti = 0; ti < trefs.size(); ++ti) {
            if (!cuda_api->download_tensor(cuda_handle, static_cast<int>(ti), trefs[ti].w->data(), trefs[ti].w->size(), from_ema)) {
                return false;
            }
        }
        bump_weights_version();
        return true;
    };
    auto cuda_download_to_best = [&](int from_ema) -> bool {
        if (!use_cuda_res) return false;
        best_tok_emb.resize(tok_emb_.size());
        best_rms_final.resize(rms_final_.size());
        best_layers.resize(cfg_.n_layers);
        if (!cuda_api->download_tensor(cuda_handle, 0, best_tok_emb.data(), best_tok_emb.size(), from_ema)) return false;
        if (!cuda_api->download_tensor(cuda_handle, 1, best_rms_final.data(), best_rms_final.size(), from_ema)) return false;
        for (size_t l = 0; l < cfg_.n_layers; ++l) {
            auto& bl = best_layers[l];
            const auto& lw = layers_[l];
            size_t base = 2 + l * 9;
            bl.rms_att.resize(lw.rms_att.size()); bl.wq.resize(lw.wq.size()); bl.wk.resize(lw.wk.size());
            bl.wv.resize(lw.wv.size()); bl.wo.resize(lw.wo.size()); bl.rms_ffn.resize(lw.rms_ffn.size());
            bl.w_gate.resize(lw.w_gate.size()); bl.w_up.resize(lw.w_up.size()); bl.w_down.resize(lw.w_down.size());
            if (!cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 0), bl.rms_att.data(), bl.rms_att.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 1), bl.wq.data(), bl.wq.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 2), bl.wk.data(), bl.wk.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 3), bl.wv.data(), bl.wv.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 4), bl.wo.data(), bl.wo.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 5), bl.rms_ffn.data(), bl.rms_ffn.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 6), bl.w_gate.data(), bl.w_gate.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 7), bl.w_up.data(), bl.w_up.size(), from_ema) ||
                !cuda_api->download_tensor(cuda_handle, static_cast<int>(base + 8), bl.w_down.data(), bl.w_down.size(), from_ema)) {
                return false;
            }
        }
        return true;
    };

    std::vector<float> ema_tok_emb;
    std::vector<float> ema_rms_final;
    std::vector<LayerWeights> ema_layers;
    std::vector<std::vector<float>*> ema_ptrs;
    if (use_ema && !use_cuda_res) {
        ema_tok_emb = tok_emb_;
        ema_rms_final = rms_final_;
        ema_layers = layers_;
        ema_ptrs.reserve(trefs.size());
        ema_ptrs.push_back(&ema_tok_emb);
        ema_ptrs.push_back(&ema_rms_final);
        for (size_t l = 0; l < cfg_.n_layers; ++l) {
            auto& el = ema_layers[l];
            ema_ptrs.push_back(&el.rms_att);
            ema_ptrs.push_back(&el.wq);
            ema_ptrs.push_back(&el.wk);
            ema_ptrs.push_back(&el.wv);
            ema_ptrs.push_back(&el.wo);
            ema_ptrs.push_back(&el.rms_ffn);
            ema_ptrs.push_back(&el.w_gate);
            ema_ptrs.push_back(&el.w_up);
            ema_ptrs.push_back(&el.w_down);
        }
    }

    std::vector<size_t> order(num_sequences);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuffle_rng(20261208ULL);

    auto t_start = std::chrono::steady_clock::now();
    auto last_print = t_start;
    auto ep1_done_time = t_start;
    bool have_ep1_done = false;
    uint64_t step_at_ep1 = 0;
    uint64_t step = 0;
    uint64_t total_tokens_trained = 0;
    double last_epoch_loss = 0.0;
    double last_gen_loss = 0.0;
    float last_lr = peak_lr;
    float last_grad_norm = 0.0f;
    uint32_t actual_epochs = 0;
    uint32_t eval_interval = is_ft ? 1U : ((epochs <= 32U || use_cuda_res) ? 1U : std::max<uint32_t>(2U, epochs / 12U));
    uint32_t no_improve_evals = 0;
    float plateau_lr_mult = 1.0f;
    uint32_t plateau_cooldown_hits = 0;
    bool early_stopped = false;
    const char* val_tag = has_heldout_val ? "Val" : "Fit";

    auto eval_validation = [&]() -> double {
        if (val_probes.empty()) return last_epoch_loss;
        std::vector<double> worker_vloss(num_grad_workers, 0.0);
        BlasSingleThreadGuard blas_guard(pool_ && pool_->thread_count() > 1);
        std::atomic<size_t> val_cursor{0};
        pool_->run_per_thread([&](size_t wid, size_t /*nthreads*/) {
            if (wid >= num_grad_workers) return;
            auto& ws_st = wstates[wid];
            GpuCluster::GpuDevice* dev = (wid < gpu_workers) ? GpuCluster::instance().device_at(wid) : nullptr;
            struct TlsClear {
                ~TlsClear() { g_tls_gpu_ctx = {}; }
            } tls_clear;
            g_tls_gpu_ctx.engine_uid = engine_uid_;
            g_tls_gpu_ctx.weights_version = &weights_version_;
            g_tls_gpu_ctx.device = dev;

            while (true) {
                size_t vi = val_cursor.fetch_add(1, std::memory_order_relaxed);
                if (vi >= val_probes.size()) break;
                const auto& vp = val_probes[vi];
                const std::vector<uint8_t>* mptr = vp.loss_mask.empty() ? nullptr : &vp.loss_mask;
                // Held-out validation reports true unsmoothed NLL & PPL
                worker_vloss[wid] += eval_loss_seq(
                    vp.tokens, vp.prompt_len,
                    ws_st.ws, 0.0f, false, mptr);
            }
        });
        double vsum = 0.0;
        for (double vl : worker_vloss) vsum += vl;
        return vsum / static_cast<double>(val_probes.size());
    };

    auto cuda_eval_val = [&](int from_ema) -> double {
        if (!use_cuda_res || val_probes.empty()) return last_epoch_loss;
        int n_vp = static_cast<int>(val_probes.size());
        int max_l = 2;
        bool any_mask = false;
        for (const auto& vp : val_probes) {
            int lb = static_cast<int>(std::min<size_t>(vp.tokens.size(), cfg_.max_seq_len));
            if (lb > max_l) max_l = lb;
            if (!vp.loss_mask.empty()) any_mask = true;
        }
        std::vector<int> order(n_vp);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return val_probes[a].tokens.size() < val_probes[b].tokens.size();
        });
        std::vector<int> v_tok(static_cast<size_t>(n_vp) * max_l, 0);
        std::vector<int> v_lens(n_vp, 0), v_plens(n_vp, 0);
        std::vector<uint8_t> v_mask;
        if (any_mask) v_mask.assign(static_cast<size_t>(n_vp) * max_l, 0);
        for (int i = 0; i < n_vp; ++i) {
            const auto& vp = val_probes[order[i]];
            int lb = static_cast<int>(std::min<size_t>(vp.tokens.size(), cfg_.max_seq_len));
            v_lens[i] = lb;
            v_plens[i] = static_cast<int>(std::min<size_t>(vp.prompt_len, static_cast<size_t>(lb)));
            for (int t = 0; t < lb; ++t) v_tok[static_cast<size_t>(i) * max_l + t] = static_cast<int>(vp.tokens[t]);
            if (any_mask) {
                if (!vp.loss_mask.empty()) {
                    size_t ml = std::min<size_t>(vp.loss_mask.size(), static_cast<size_t>(lb));
                    std::memcpy(v_mask.data() + static_cast<size_t>(i) * max_l, vp.loss_mask.data(), ml);
                } else {
                    for (int t = v_plens[i]; t < lb; ++t) v_mask[static_cast<size_t>(i) * max_l + t] = 1U;
                }
            }
        }
        double vloss = 0.0;
        // Held-out validation reports true unsmoothed NLL & PPL
        if (!cuda_api->eval_loss(cuda_handle, n_vp, max_l, v_tok.data(), v_lens.data(), v_plens.data(),
                                 any_mask ? v_mask.data() : nullptr, 0.0f, from_ema, &vloss)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return vloss / static_cast<double>(n_vp);
    };

    auto eval_raw_and_ema_checkpoint = [&](bool count_patience) {
        if (use_cuda_res) {
            double raw_val = cuda_eval_val(0);
            double chosen_val = raw_val;
            bool ema_won = false;
            if (use_ema) {
                double ema_val = cuda_eval_val(1);
                if (std::isfinite(ema_val) && (!std::isfinite(raw_val) || ema_val <= raw_val)) {
                    chosen_val = ema_val;
                    ema_won = true;
                }
            }
            if (std::isfinite(chosen_val) && chosen_val + 0.001 < best_gen_loss) {
                bool ckpt_ok = false;
                if (use_ssd_ckpt_spill) {
                    if (cuda_download_all_weights(ema_won ? 1 : 0)) {
                        has_ssd_ckpt = save_lai_with_precision(ssd_ckpt_path, ModelPrecision::F32);
                        ckpt_ok = has_ssd_ckpt;
                    }
                } else {
                    ckpt_ok = cuda_download_to_best(ema_won ? 1 : 0);
                }
                if (ckpt_ok) {
                    best_gen_loss = chosen_val;
                    best_train_loss = last_epoch_loss;
                    best_epoch = actual_epochs;
                    best_eval_step = step;
                    best_was_ema = ema_won;
                    best_ckpt_stored = true;
                    if (count_patience) no_improve_evals = 0;
                }
            } else if (count_patience && (is_ft || actual_epochs >= 2U)) {
                ++no_improve_evals;
            }
            last_gen_loss = chosen_val;
            return;
        }
        double raw_val = eval_validation();
        double chosen_val = raw_val;
        bool ema_won = false;
        if (use_ema) {
            std::swap(tok_emb_, ema_tok_emb);
            std::swap(rms_final_, ema_rms_final);
            std::swap(layers_, ema_layers);
            bump_weights_version();
            double ema_val = eval_validation();
            if (std::isfinite(ema_val) && (!std::isfinite(raw_val) || ema_val <= raw_val)) {
                chosen_val = ema_val;
                ema_won = true;
            }
            if (std::isfinite(chosen_val) && chosen_val + 0.001 < best_gen_loss) {
                best_gen_loss = chosen_val;
                best_train_loss = last_epoch_loss;
                best_epoch = actual_epochs;
                best_eval_step = step;
                best_was_ema = ema_won;
                best_ckpt_stored = true;
                if (count_patience) no_improve_evals = 0;
                if (ema_won) {
                    best_tok_emb = tok_emb_;
                    best_rms_final = rms_final_;
                    best_layers = layers_;
                } else {
                    best_tok_emb = ema_tok_emb;
                    best_rms_final = ema_rms_final;
                    best_layers = ema_layers;
                }
            } else if (count_patience && (is_ft || actual_epochs >= 2U)) {
                ++no_improve_evals;
            }
            std::swap(tok_emb_, ema_tok_emb);
            std::swap(rms_final_, ema_rms_final);
            std::swap(layers_, ema_layers);
            bump_weights_version();
        } else {
            if (std::isfinite(raw_val) && raw_val + 0.001 < best_gen_loss) {
                bool ckpt_ok = false;
                if (use_ssd_ckpt_spill) {
                    // Always save intermediate checkpoints in lossless F32 even for F16/Q8 final models
                    has_ssd_ckpt = save_lai_with_precision(ssd_ckpt_path, ModelPrecision::F32);
                    ckpt_ok = has_ssd_ckpt;
                } else {
                    best_tok_emb = tok_emb_;
                    best_rms_final = rms_final_;
                    best_layers = layers_;
                    ckpt_ok = true;
                }
                if (ckpt_ok) {
                    best_gen_loss = raw_val;
                    best_train_loss = last_epoch_loss;
                    best_epoch = actual_epochs;
                    best_eval_step = step;
                    best_was_ema = false;
                    best_ckpt_stored = true;
                    if (count_patience) no_improve_evals = 0;
                }
            } else if (count_patience && (is_ft || actual_epochs >= 2U)) {
                ++no_improve_evals;
            }
        }
        last_gen_loss = chosen_val;
    };

    // Baseline validation & greedy sample snapshot BEFORE fine-tuning updates any weights
    double base_val_loss = 0.0;
    std::vector<std::tuple<std::string, std::string, std::string>> ft_check_prompts; // (split, prompt, base_pred)
    if (is_ft) {
        base_val_loss = use_cuda_res ? cuda_eval_val(0) : eval_validation();
        if (std::isfinite(base_val_loss)) {
            best_gen_loss = base_val_loss;
            best_epoch = 0;
            std::cout << "  [BASE] " << val_tag << ": " << std::fixed << std::setprecision(4) << base_val_loss
                      << " | PPL: " << std::setprecision(2) << std::exp(std::min(20.0, base_val_loss)) << "\n";
            std::cout.flush();
        }
        if (!dataset.empty()) {
            std::vector<std::pair<size_t, std::string>> chk_pick;
            if (!train_indices.empty()) chk_pick.emplace_back(train_indices.front(), "train");
            if (has_heldout_val && !val_indices.empty()) chk_pick.emplace_back(val_indices[val_indices.size() / 2], "val");
            else if (train_indices.size() >= 4) chk_pick.emplace_back(train_indices[train_indices.size() / 2], "train");
            for (const auto& it : chk_pick) {
                const auto& ex = dataset[it.first];
                std::string qp = !ex.turns.empty() ? ex.turns.front().content : ex.prompt;
                if (qp.empty() || qp.size() > 140) continue;
                std::string bpred = generate_planned(qp, std::min<uint32_t>(96U, cfg_.max_seq_len / 2),
                                                     0.0f, default_decode_.top_k,
                                                     default_decode_.top_p, default_decode_.repeat_penalty);
                if (bpred.size() > 150) bpred = truncate_utf8(bpred, 147);
                ft_check_prompts.emplace_back(it.second, qp, std::move(bpred));
            }
        }
    }

    for (uint32_t ep = 1; ep <= epochs; ++ep) {
        actual_epochs = ep;
        std::shuffle(order.begin(), order.end(), shuffle_rng);
        // Mega-batch length bucketing for resident GPU batches cuts PAD waste dramatically
        // while keeping mini-batch order randomized each epoch.
        if (use_cuda_res && order.size() > batch_size * 2) {
            auto seq_len_of = [&](size_t ridx) -> size_t {
                if (!compact_mode) {
                    const auto& sg = samples[ridx];
                    return sg.variants.empty() ? 0 : sg.variants[0].tokens.size();
                }
                return static_cast<size_t>(csr_offsets[ridx + 1] - csr_offsets[ridx]);
            };
            const size_t mega = (order.size() >= 8000) ? (batch_size * 4) : (batch_size * 8);
            for (size_t ms = 0; ms < order.size(); ms += mega) {
                size_t me = std::min(order.size(), ms + mega);
                std::sort(order.begin() + static_cast<std::ptrdiff_t>(ms),
                          order.begin() + static_cast<std::ptrdiff_t>(me),
                          [&](size_t a, size_t b) { return seq_len_of(a) < seq_len_of(b); });
            }
            const size_t n_full = order.size() / batch_size;
            if (n_full > 1) {
                std::vector<size_t> b_ids(n_full);
                std::iota(b_ids.begin(), b_ids.end(), 0);
                std::shuffle(b_ids.begin(), b_ids.end(), shuffle_rng);
                std::vector<size_t> reordered;
                reordered.reserve(order.size());
                for (size_t bi : b_ids) {
                    reordered.insert(reordered.end(),
                                     order.begin() + static_cast<std::ptrdiff_t>(bi * batch_size),
                                     order.begin() + static_cast<std::ptrdiff_t>((bi + 1) * batch_size));
                }
                if (n_full * batch_size < order.size()) {
                    reordered.insert(reordered.end(),
                                     order.begin() + static_cast<std::ptrdiff_t>(n_full * batch_size),
                                     order.end());
                }
                order.swap(reordered);
            }
        }
        double epoch_loss = 0.0;
        size_t epoch_count = 0;

        for (size_t b_start = 0; b_start < order.size(); b_start += batch_size) {
            size_t b_end = std::min(order.size(), b_start + batch_size);
            size_t cur_bs = b_end - b_start;

            if (use_cuda_res) {
                // Resident Multi-GPU CUDA + cuBLAS path: pack integer tokens only, zero per-GEMM PCIe bounce!
                std::vector<int> b_lens(cur_bs, 0), b_plens(cur_bs, 0);
                std::vector<std::vector<uint32_t>> b_toks(cur_bs);
                std::vector<std::vector<uint8_t>> b_masks(cur_bs);
                int max_len = 2;
                bool any_mask = false;
                uint64_t step_tokens = 0;
                for (size_t local_i = 0; local_i < cur_bs; ++local_i) {
                    const size_t row_idx = order[b_start + local_i];
                    uint64_t seed = (static_cast<uint64_t>(ep) * 1000003ULL) ^
                                    (static_cast<uint64_t>(b_start + local_i) * 911382323ULL);
                    size_t plen = 0;
                    if (!compact_mode) {
                        const auto& sg = samples[row_idx];
                        size_t v_idx = 0;
                        if (sg.variants.size() > 1) {
                            uint64_t v_rng = seed ^ 0x9E3779B97F4A7C15ULL;
                            uint64_t vr = xorshift64(v_rng);
                            if ((vr % 100ULL) >= 60ULL) {
                                v_idx = 1 + (static_cast<size_t>(vr >> 8) % (sg.variants.size() - 1));
                            }
                        }
                        const auto& samp = sg.variants[v_idx];
                        plen = samp.prompt_len;
                        b_toks[local_i] = samp.tokens;
                        if (!samp.loss_mask.empty()) { b_masks[local_i] = samp.loss_mask; any_mask = true; }
                    } else {
                        const uint64_t off_b = csr_offsets[row_idx];
                        const uint64_t off_e = csr_offsets[row_idx + 1];
                        b_toks[local_i].assign(
                            csr_tokens.begin() + static_cast<std::ptrdiff_t>(off_b),
                            csr_tokens.begin() + static_cast<std::ptrdiff_t>(off_e));
                        plen = csr_plens[row_idx];
                        const uint64_t m_b = csr_loss_offsets[row_idx];
                        const uint64_t m_e = csr_loss_offsets[row_idx + 1];
                        if (m_e > m_b) {
                            b_masks[local_i].assign(
                                csr_loss_masks.begin() + static_cast<std::ptrdiff_t>(m_b),
                                csr_loss_masks.begin() + static_cast<std::ptrdiff_t>(m_e));
                            any_mask = true;
                        }
                    }
                    // Intentionally do NOT inject TOK_SEP inside prompts: TOK_SEP is a structural
                    // system/turn boundary token banned at inference time. Regularization is handled
                    // by dropout, weight decay, label smoothing, and Z-loss.
                    int lb = static_cast<int>(std::min<size_t>(b_toks[local_i].size(), cfg_.max_seq_len));
                    b_lens[local_i] = lb;
                    b_plens[local_i] = static_cast<int>(std::min<size_t>(plen, static_cast<size_t>(lb)));
                    if (lb > max_len) max_len = lb;
                    step_tokens += static_cast<uint64_t>(lb);
                }

                std::vector<int> flat_tok(cur_bs * static_cast<size_t>(max_len), 0);
                std::vector<uint8_t> flat_mask;
                if (any_mask) flat_mask.assign(cur_bs * static_cast<size_t>(max_len), 0);
                for (size_t local_i = 0; local_i < cur_bs; ++local_i) {
                    int lb = b_lens[local_i];
                    for (int t = 0; t < lb; ++t) flat_tok[local_i * max_len + t] = static_cast<int>(b_toks[local_i][t]);
                    if (any_mask) {
                        if (!b_masks[local_i].empty()) {
                            size_t ml = std::min<size_t>(b_masks[local_i].size(), static_cast<size_t>(lb));
                            std::memcpy(flat_mask.data() + local_i * max_len, b_masks[local_i].data(), ml);
                        } else {
                            for (int t = b_plens[local_i]; t < lb; ++t) flat_mask[local_i * max_len + t] = 1U;
                        }
                    }
                }

                ++step;
                float lr = peak_lr;
                if (step < warmup_steps) {
                    lr = peak_lr * (static_cast<float>(step) / static_cast<float>(warmup_steps));
                } else {
                    double prog = static_cast<double>(step - warmup_steps) /
                                  static_cast<double>(std::max<uint64_t>(1, total_steps - warmup_steps));
                    prog = std::min(1.0, std::max(0.0, prog));
                    lr = min_lr + 0.5f * (peak_lr - min_lr) * static_cast<float>(1.0 + std::cos(3.14159265358979323846 * prog));
                    lr = std::max(min_lr, lr * plateau_lr_mult);
                }
                const float grad_clip_limit = std::max(0.25f, hp.grad_clip);
                const float inv_bc1 = 1.0f / std::max(1e-7f, 1.0f - std::pow(beta1, static_cast<float>(step)));
                const float inv_bc2 = 1.0f / std::max(1e-7f, 1.0f - std::pow(beta2, static_cast<float>(step)));
                const float ema_decay = std::min(0.995f, (1.0f + static_cast<float>(step)) / (10.0f + static_cast<float>(step)));
                double step_loss = 0.0;
                float grad_norm = 0.0f;
                uint64_t step_seed = (static_cast<uint64_t>(ep) * 1000003ULL) ^ (static_cast<uint64_t>(b_start) * 911382323ULL);
                int cuda_rc = cuda_api->train_step(
                        cuda_handle, static_cast<int>(cur_bs), max_len,
                        flat_tok.data(), b_lens.data(), b_plens.data(), any_mask ? flat_mask.data() : nullptr,
                        hp.label_smoothing, hp.dropout, step_seed,
                        grad_clip_limit, beta1, beta2, inv_bc1, inv_bc2,
                        lr, hp.weight_decay, eps, use_ema ? 1 : 0, ema_decay,
                        &step_loss, &grad_norm);
                if (cuda_rc == 0) {
                    std::cerr << "[Lityx AI] Error: CUDA resident train_step failed.\n";
                    return false;
                }
                if (cuda_rc == 1 && std::isfinite(step_loss) && std::isfinite(grad_norm)) {
                    epoch_loss += step_loss;
                    epoch_count += cur_bs;
                    total_tokens_trained += step_tokens;
                    last_lr = lr;
                    last_grad_norm = grad_norm;
                } else {
                    std::cerr << "[Lityx AI] Warning: Skipped non-finite CUDA step " << step
                              << " (loss=" << step_loss << ", grad_norm=" << grad_norm << ").\n";
                    std::cerr.flush();
                }
            } else {

            for (size_t wid = 0; wid < num_grad_workers; ++wid) {
                auto& ws_st = wstates[wid];
                ws_st.loss = 0.0;
                ws_st.count = 0;
                ws_st.tokens_done = 0;
            }

            {
                BlasSingleThreadGuard blas_guard(pool_ && pool_->thread_count() > 1);
                std::atomic<size_t> batch_cursor{0};
                // Only reserve 1 tail item per GPU when the batch is larger than gpu_workers so
                // CPU workers actively contribute on small batches too.
                const size_t reserve_tail = (cur_bs > gpu_workers) ? gpu_workers : 0ULL;

                pool_->run_per_thread([&](size_t wid, size_t /*nthreads*/) {
                    if (wid >= num_grad_workers) return;
                    auto& ws_st = wstates[wid];
                    GpuCluster::GpuDevice* dev = (wid < gpu_workers) ? GpuCluster::instance().device_at(wid) : nullptr;
                    struct TlsClear {
                        ~TlsClear() { g_tls_gpu_ctx = {}; }
                    } tls_clear;
                    g_tls_gpu_ctx.engine_uid = engine_uid_;
                    g_tls_gpu_ctx.weights_version = &weights_version_;
                    g_tls_gpu_ctx.device = dev;

                    while (true) {
                        size_t local_i = 0;
                        if (dev == nullptr && reserve_tail > 0) {
                            size_t cur = batch_cursor.load(std::memory_order_relaxed);
                            if (cur >= cur_bs || (cur_bs - cur) <= reserve_tail) break;
                            if (!batch_cursor.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed)) continue;
                            local_i = cur;
                        } else {
                            local_i = batch_cursor.fetch_add(1, std::memory_order_relaxed);
                            if (local_i >= cur_bs) break;
                        }
                        // Lazily zero this worker's gradient buffer in parallel on its own core (L2 cache warm!)
                        if (ws_touched[wid] && ws_st.count == 0) {
                            std::memset(ws_st.d_tok.data(), 0, ws_st.d_tok.size() * sizeof(float));
                            std::memset(ws_st.d_rms_f.data(), 0, ws_st.d_rms_f.size() * sizeof(float));
                            for (auto& g : ws_st.d_l) {
                                std::memset(g.rms_att.data(), 0, g.rms_att.size() * sizeof(float));
                                std::memset(g.wq.data(), 0, g.wq.size() * sizeof(float));
                                std::memset(g.wk.data(), 0, g.wk.size() * sizeof(float));
                                std::memset(g.wv.data(), 0, g.wv.size() * sizeof(float));
                                std::memset(g.wo.data(), 0, g.wo.size() * sizeof(float));
                                std::memset(g.rms_ffn.data(), 0, g.rms_ffn.size() * sizeof(float));
                                std::memset(g.w_gate.data(), 0, g.w_gate.size() * sizeof(float));
                                std::memset(g.w_up.data(), 0, g.w_up.size() * sizeof(float));
                                std::memset(g.w_down.data(), 0, g.w_down.size() * sizeof(float));
                            }
                            ws_touched[wid] = 0;
                        }
                        ws_touched[wid] = 1;

                        const size_t row_idx = order[b_start + local_i];
                        uint64_t seed = (static_cast<uint64_t>(ep) * 1000003ULL) ^
                                        (static_cast<uint64_t>(b_start + local_i) * 911382323ULL);
                        const std::vector<uint32_t>* tok_ptr = nullptr;
                        const std::vector<uint8_t>* mask_ptr = nullptr;
                        size_t plen = 0;
                        if (!compact_mode) {
                            const auto& sg = samples[row_idx];
                            size_t v_idx = 0;
                            if (sg.variants.size() > 1) {
                                uint64_t v_rng = seed ^ 0x9E3779B97F4A7C15ULL;
                                uint64_t vr = xorshift64(v_rng);
                                // Favor original prompt (60%) while retaining lowercase/ASCII/keyword invariance (40%)
                                if ((vr % 100ULL) >= 60ULL) {
                                    v_idx = 1 + (static_cast<size_t>(vr >> 8) % (sg.variants.size() - 1));
                                }
                            }
                            const auto& samp = sg.variants[v_idx];
                            plen = samp.prompt_len;
                            tok_ptr = &samp.tokens;
                            if (!samp.loss_mask.empty()) mask_ptr = &samp.loss_mask;
                        } else {
                            const uint64_t off_b = csr_offsets[row_idx];
                            const uint64_t off_e = csr_offsets[row_idx + 1];
                            ws_st.scratch_tokens.assign(
                                csr_tokens.begin() + static_cast<std::ptrdiff_t>(off_b),
                                csr_tokens.begin() + static_cast<std::ptrdiff_t>(off_e));
                            plen = csr_plens[row_idx];
                            tok_ptr = &ws_st.scratch_tokens;
                            const uint64_t m_b = csr_loss_offsets[row_idx];
                            const uint64_t m_e = csr_loss_offsets[row_idx + 1];
                            if (m_e > m_b) {
                                ws_st.scratch_loss_mask.assign(
                                    csr_loss_masks.begin() + static_cast<std::ptrdiff_t>(m_b),
                                    csr_loss_masks.begin() + static_cast<std::ptrdiff_t>(m_e));
                                mask_ptr = &ws_st.scratch_loss_mask;
                            } else {
                                ws_st.scratch_loss_mask.clear();
                            }
                        }

                        // Intentionally do NOT inject TOK_SEP inside prompts (structural system/turn separator).
                        ws_st.tokens_done += std::min<size_t>(tok_ptr->size(), cfg_.max_seq_len);
                        ws_st.loss += forward_backward_seq(
                            *tok_ptr, plen, ws_st.ws,
                            ws_st.d_tok, ws_st.d_l, ws_st.d_rms_f,
                            hp.label_smoothing, hp.dropout, seed, false, mask_ptr);
                        ++ws_st.count;
                    }
                });
            }

            double step_loss_sum = 0.0;
            size_t step_count_sum = 0;
            uint64_t step_tokens_sum = 0;
            bool step_loss_finite = true;
            for (const auto& ws_st : wstates) {
                if (!std::isfinite(ws_st.loss)) step_loss_finite = false;
                step_loss_sum += ws_st.loss;
                step_count_sum += ws_st.count;
                step_tokens_sum += ws_st.tokens_done;
            }

            // Multi-threaded runtime-SIMD gradient reduction + scaling + norm_sq
            const float inv_bs = 1.0f / static_cast<float>(cur_bs);
            std::vector<double> t_norms(trefs.size(), 0.0);
            pool_->parallel_for(trefs.size(), [&](size_t ti_b, size_t ti_e) {
                for (size_t ti = ti_b; ti < ti_e; ++ti) {
                    if (trefs[ti].frozen) continue;
                    auto& dst = *trefs[ti].g;
                    const size_t n = dst.size();
                    float* dptr = dst.data();
                    std::memset(dptr, 0, n * sizeof(float));
                    for (size_t wid = 0; wid < num_grad_workers; ++wid) {
                        if (wstates[wid].count == 0) continue;
                        const float* src = get_worker_grad_ptr(wid, ti).data();
                        vec_accum_ps(dptr, src, n);
                    }
                    t_norms[ti] = vec_scale_norm_sq_ps(dptr, inv_bs, n);
                }
            });

            double total_norm_sq = 0.0;
            for (double ns : t_norms) total_norm_sq += ns;
            float grad_norm = static_cast<float>(std::sqrt(total_norm_sq));
            if (!step_loss_finite || !std::isfinite(step_loss_sum) || !std::isfinite(total_norm_sq) || !std::isfinite(grad_norm)) {
                std::cerr << "[CPU Guard] Skipped non-finite step (loss=" << step_loss_sum
                          << ", grad_norm=" << grad_norm << ") to protect weights/EMA.\n";
                std::cerr.flush();
            } else {
                epoch_loss += step_loss_sum;
                epoch_count += step_count_sum;
                total_tokens_trained += step_tokens_sum;

                const float grad_clip_limit = std::max(0.25f, hp.grad_clip);
                float clip_scale = grad_norm > grad_clip_limit ? (grad_clip_limit / grad_norm) : 1.0f;

                ++step;
                float lr = peak_lr;
                if (step < warmup_steps) {
                    lr = peak_lr * (static_cast<float>(step) / static_cast<float>(warmup_steps));
                } else {
                    double prog = static_cast<double>(step - warmup_steps) /
                                  static_cast<double>(std::max<uint64_t>(1, total_steps - warmup_steps));
                    prog = std::min(1.0, std::max(0.0, prog));
                    lr = min_lr + 0.5f * (peak_lr - min_lr) * static_cast<float>(1.0 + std::cos(3.14159265358979323846 * prog));
                    lr = std::max(min_lr, lr * plateau_lr_mult);
                }
                last_lr = lr;
                last_grad_norm = grad_norm;
                float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
                float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
                const float inv_bc1 = 1.0f / std::max(1e-7f, bc1);
                const float inv_bc2 = 1.0f / std::max(1e-7f, bc2);

                const float ema_decay = std::min(0.995f, (1.0f + static_cast<float>(step)) / (10.0f + static_cast<float>(step)));
                pool_->parallel_for(trefs.size(), [&](size_t ti_b, size_t ti_e) {
                    for (size_t ti = ti_b; ti < ti_e; ++ti) {
                        if (trefs[ti].frozen) continue;
                        adamw_ema_update_array(
                            trefs[ti].w->data(), trefs[ti].g->data(),
                            trefs[ti].m->data(), trefs[ti].v->data(),
                            use_ema ? ema_ptrs[ti]->data() : nullptr,
                            trefs[ti].w->size(), clip_scale, beta1, beta2,
                            inv_bc1, inv_bc2, lr, trefs[ti].wd, eps, ema_decay,
                            trefs[ti].anchor_w ? trefs[ti].anchor_w->data() : nullptr,
                            trefs[ti].anchor_wd);
                    }
                });
                bump_weights_version();
            }

            } // end else (CPU/GEMM path)

            const size_t step_in_ep = (b_start / batch_size) + 1;
            if (steps_per_epoch >= 16) {
                auto now = std::chrono::steady_clock::now();
                double since_print = std::chrono::duration<double>(now - last_print).count();
                bool mid_eval = (steps_per_epoch >= (compact_mode ? 150U : 400U) && step_in_ep == steps_per_epoch / 2);
                if (mid_eval) {
                    last_epoch_loss = epoch_loss / static_cast<double>(std::max<size_t>(1, epoch_count));
                    eval_raw_and_ema_checkpoint(false);
                }
                if (since_print >= 0.55 || mid_eval) {
                    double cur_tr = epoch_loss / static_cast<double>(std::max<size_t>(1, epoch_count));
                    double elapsed = std::chrono::duration<double>(now - t_start).count();
                    double progress = static_cast<double>(step) / static_cast<double>(total_steps);
                    std::string eta_str = "(warming up...)";
                    if (have_ep1_done && step > step_at_ep1) {
                        double ss_elapsed = std::chrono::duration<double>(now - ep1_done_time).count();
                        double ss_done = static_cast<double>(step - step_at_ep1);
                        double ss_rem = static_cast<double>(total_steps - step);
                        double eta = (ss_done > 0.0) ? (ss_elapsed / ss_done) * ss_rem : 0.0;
                        eta_str = "~" + format_duration(eta);
                    }
                    double tok_per_sec = (elapsed > 1e-4) ? (static_cast<double>(total_tokens_trained) / elapsed) : 0.0;
                    int pct = static_cast<int>(std::llround(progress * 100.0));
                    std::cout << "  [" << std::setw(3) << pct << "%] Epoch " << std::setw(2) << ep << "/" << epochs
                              << " Step " << step_in_ep << "/" << steps_per_epoch
                              << " | Train: " << std::fixed << std::setprecision(4) << cur_tr;
                    if (mid_eval && last_gen_loss > 0.0) {
                        std::cout << " | " << val_tag << ": " << last_gen_loss
                                  << " | PPL: " << std::setprecision(2) << std::exp(std::min(20.0, last_gen_loss));
                    } else {
                        std::cout << " | " << val_tag << ": (ep-end) | PPL: (ep-end)";
                    }
                    std::cout << " | " << std::setprecision(0) << tok_per_sec << " tok/s"
                              << " | Elapsed: " << format_duration(elapsed)
                              << " | ETA: " << eta_str << "\n";
                    std::cout.flush();
                    last_print = now;
                }
            }
        }

        last_epoch_loss = epoch_loss / static_cast<double>(std::max<size_t>(1, epoch_count));

        bool do_eval = (ep == 1) || (ep == epochs) || (ep % eval_interval == 0);
        if (do_eval) {
            const uint32_t prev_no_improve = no_improve_evals;
            eval_raw_and_ema_checkpoint(true);

            // Reduce-on-plateau LR cooldown so training settles cleanly before early stopping
            if (has_heldout_val && ep >= 3U && ep < epochs &&
                no_improve_evals > prev_no_improve &&
                plateau_cooldown_hits < 2U && plateau_lr_mult > 0.20f) {
                plateau_lr_mult *= 0.5f;
                ++plateau_cooldown_hits;
                std::cout << "  [LR-Cooldown] " << val_tag << " plateau (no_improve=" << no_improve_evals
                          << ") -> next LR mult x" << std::fixed << std::setprecision(2) << plateau_lr_mult << "\n";
                std::cout.flush();
            }

            // Unconditional validation-driven early stopping to prevent wasting epochs after overfitting starts
            const uint32_t min_es_ep = is_ft ? 2U : std::max<uint32_t>(compact_mode ? 3U : 4U, epochs / 5U);
            const uint32_t es_patience = is_ft ? 2U : ((has_heldout_val && plateau_cooldown_hits > 0 && last_gen_loss <= best_gen_loss + 0.35) ? 4U : 3U);
            const bool val_overfit_diverged = (has_heldout_val && std::isfinite(best_gen_loss) && (is_ft || best_epoch >= 2) &&
                ((no_improve_evals >= es_patience) ||
                 (last_gen_loss > best_gen_loss + 0.50 && no_improve_evals >= 2)));
            const bool val_plateau = (!has_heldout_val && no_improve_evals >= 4 && last_gen_loss < 0.55) ||
                                     (!has_heldout_val && no_improve_evals >= 5);
            if (ep >= min_es_ep &&
                (val_overfit_diverged || val_plateau || (last_gen_loss < 0.14 && last_epoch_loss < 0.16))) {
                early_stopped = true;
            }
        }

        auto now = std::chrono::steady_clock::now();
        if (ep == 1) {
            ep1_done_time = now;
            step_at_ep1 = step;
            have_ep1_done = true;
        }
        double since_print = std::chrono::duration<double>(now - last_print).count();
        bool should_print = (ep == 1) || (ep == epochs) || early_stopped || do_eval || (since_print >= 0.45);
        if (should_print) {
            double elapsed = std::chrono::duration<double>(now - t_start).count();
            double progress = static_cast<double>(step) / static_cast<double>(total_steps);
            std::string eta_str = early_stopped ? "stopped" : "(warming up...)";
            if (!early_stopped && have_ep1_done && ep >= 2 && step > step_at_ep1) {
                double ss_elapsed = std::chrono::duration<double>(now - ep1_done_time).count();
                double ss_done = static_cast<double>(step - step_at_ep1);
                double ss_rem = static_cast<double>(total_steps - step);
                double eta = (ss_done > 0.0) ? (ss_elapsed / ss_done) * ss_rem : 0.0;
                eta_str = "~" + format_duration(eta);
            }
            double ppl = std::exp(std::min(20.0, last_gen_loss > 0.0 ? last_gen_loss : last_epoch_loss));
            double tok_per_sec = (elapsed > 1e-4) ? (static_cast<double>(total_tokens_trained) / elapsed) : 0.0;
            int pct = static_cast<int>(std::llround(progress * 100.0));
            std::cout << "  [" << std::setw(3) << pct << "%] Epoch " << std::setw(3) << ep << "/" << epochs
                      << " | Train: " << std::fixed << std::setprecision(4) << last_epoch_loss
                      << " | " << val_tag << ": " << last_gen_loss
                      << " | PPL: " << std::setprecision(2) << ppl
                      << " | LR: " << std::scientific << std::setprecision(1) << last_lr
                      << " | GNorm: " << std::fixed << std::setprecision(2) << last_grad_norm
                      << " | " << std::setprecision(0) << tok_per_sec << " tok/s"
                      << " | Elapsed: " << format_duration(elapsed)
                      << " | ETA: " << eta_str
                      << (early_stopped ? " [EARLY-STOP]" : "") << "\n";
            std::cout.flush();
            last_print = now;
        }
        if (early_stopped) break;
    }

    bool cuda_final_dl_ok = true;
    if (use_cuda_res) {
        // Sync latest trained weights from GPU 0 back to CPU before checkpoint restore & saving .lai
        cuda_final_dl_ok = cuda_download_all_weights(0);
        if (!cuda_final_dl_ok) {
            std::cerr << "[Lityx AI] Error: Failed to download final trained weights from GPU.\n";
        }
    }

    // Always restore the strictly best held-out validation checkpoint — including when the winner
    // came from EMA weights on the final epoch or a mid-epoch evaluation within the final epoch.
    bool restored_best_ckpt = false;
    bool skipped_underfit_rollback = false;
    const bool best_is_different_weights = best_ckpt_stored &&
        (best_eval_step < step || best_was_ema || best_epoch < actual_epochs);
    const bool have_best_candidate = (best_epoch > 0 && best_is_different_weights && std::isfinite(best_gen_loss));
    bool should_restore_ckpt = false;
    if (have_best_candidate) {
        if (best_epoch == actual_epochs && (best_was_ema || best_eval_step < step)) {
            // Winning weights differ from current raw end-of-epoch weights even though epoch number matches.
            should_restore_ckpt = true;
        } else if (!std::isfinite(last_gen_loss) || best_gen_loss + 0.001 < last_gen_loss) {
            if (!has_heldout_val) {
                should_restore_ckpt = true;
            } else {
                const bool trivial_untrained_ep1 = (best_epoch <= 1 && best_train_loss > 4.0 &&
                                                    std::isfinite(last_gen_loss) && last_gen_loss < best_gen_loss + 0.50);
                if (trivial_untrained_ep1) {
                    skipped_underfit_rollback = true;
                } else {
                    should_restore_ckpt = true;
                }
            }
        }
    }

    if (use_ssd_ckpt_spill && has_ssd_ckpt) {
        if (should_restore_ckpt) {
            std::string load_err;
            const ModelPrecision target_prec = precision_;
            if (load_lai(ssd_ckpt_path, &load_err)) {
                precision_ = target_prec; // Restore final requested precision after loading lossless F32 checkpoint
                restored_best_ckpt = true;
            } else {
                std::cerr << "[Lityx AI] Warning: Failed to restore checkpoint '" << ssd_ckpt_path
                          << "': " << load_err << " (keeping latest weights)\n";
            }
        }
        std::filesystem::remove(ssd_ckpt_path, tec);
        ckpt_guard.path.clear();
    } else if (!use_ssd_ckpt_spill && !best_tok_emb.empty() && should_restore_ckpt) {
        tok_emb_ = std::move(best_tok_emb);
        rms_final_ = std::move(best_rms_final);
        layers_ = std::move(best_layers);
        bump_weights_version();
        restored_best_ckpt = true;
    }

    if (use_cuda_res && !cuda_final_dl_ok && !restored_best_ckpt) {
        std::cerr << "[Lityx AI] Error: Refusing to save stale/incomplete weights after failed GPU download.\n";
        return false;
    }

    // Always rebind trefs weight pointers after any checkpoint restore (std::move/load_lai reallocates layers_)
    if (trefs.size() == 2 + cfg_.n_layers * 9) {
        trefs[0].w = &tok_emb_;
        trefs[1].w = &rms_final_;
        for (size_t l = 0; l < cfg_.n_layers; ++l) {
            auto& lw = layers_[l];
            size_t base = 2 + l * 9;
            trefs[base + 0].w = &lw.rms_att;
            trefs[base + 1].w = &lw.wq;
            trefs[base + 2].w = &lw.wk;
            trefs[base + 3].w = &lw.wv;
            trefs[base + 4].w = &lw.wo;
            trefs[base + 5].w = &lw.rms_ffn;
            trefs[base + 6].w = &lw.w_gate;
            trefs[base + 7].w = &lw.w_up;
            trefs[base + 8].w = &lw.w_down;
        }
    }

    // WiSE-FT weight-space merge sweep (anti-forgetting):
    // W_merged = (1 - alpha) * W_base + alpha * W_ft evaluated honestly on held-out val_probes.
    // Works identically on CPU and Multi-GPU CUDA Resident VRAM (zero kernel rewrite).
    float chosen_wise_alpha = 1.0f;
    double wise_ft_val_loss = restored_best_ckpt ? best_gen_loss : (last_gen_loss > 0.0 ? last_gen_loss : last_epoch_loss);
    if (is_ft && have_base_snapshot && !(use_cuda_res && !cuda_final_dl_ok && !restored_best_ckpt)) {
        const float req_alpha = ft_opts->wise_ft_alpha;
        const bool do_auto_sweep = (req_alpha < 0.0f && has_heldout_val && !val_probes.empty());
        const bool do_explicit = (req_alpha >= 0.0f);
        if (do_auto_sweep || do_explicit) {
            std::vector<float> ft_tok_emb = tok_emb_;
            std::vector<float> ft_rms_final = rms_final_;
            std::vector<LayerWeights> ft_layers = layers_;

            auto apply_merge = [&](float alpha) {
                const float beta = 1.0f - alpha;
                auto blend_vec = [&](std::vector<float>& dst, const std::vector<float>& b, const std::vector<float>& f) {
                    const size_t n = dst.size();
                    for (size_t i = 0; i < n; ++i) dst[i] = beta * b[i] + alpha * f[i];
                };
                blend_vec(tok_emb_, base_tok_emb, ft_tok_emb);
                blend_vec(rms_final_, base_rms_final, ft_rms_final);
                for (size_t l = 0; l < cfg_.n_layers; ++l) {
                    blend_vec(layers_[l].rms_att, base_layers[l].rms_att, ft_layers[l].rms_att);
                    blend_vec(layers_[l].wq, base_layers[l].wq, ft_layers[l].wq);
                    blend_vec(layers_[l].wk, base_layers[l].wk, ft_layers[l].wk);
                    blend_vec(layers_[l].wv, base_layers[l].wv, ft_layers[l].wv);
                    blend_vec(layers_[l].wo, base_layers[l].wo, ft_layers[l].wo);
                    blend_vec(layers_[l].rms_ffn, base_layers[l].rms_ffn, ft_layers[l].rms_ffn);
                    blend_vec(layers_[l].w_gate, base_layers[l].w_gate, ft_layers[l].w_gate);
                    blend_vec(layers_[l].w_up, base_layers[l].w_up, ft_layers[l].w_up);
                    blend_vec(layers_[l].w_down, base_layers[l].w_down, ft_layers[l].w_down);
                }
                bump_weights_version();
            };

            auto eval_current_val = [&]() -> double {
                if (use_cuda_res) {
                    for (size_t ti = 0; ti < trefs.size(); ++ti) {
                        if (!cuda_api->upload_tensor(cuda_handle, static_cast<int>(ti), trefs[ti].w->data(), trefs[ti].w->size())) {
                            return std::numeric_limits<double>::quiet_NaN();
                        }
                    }
                    return cuda_eval_val(0);
                }
                return eval_validation();
            };

            if (do_explicit) {
                chosen_wise_alpha = std::max(0.0f, std::min(1.0f, req_alpha));
                apply_merge(chosen_wise_alpha);
                if (!val_probes.empty()) {
                    double mv = eval_current_val();
                    if (std::isfinite(mv)) wise_ft_val_loss = mv;
                }
                std::cout << " WiSE-FT      : Applied explicit merge alpha=" << std::fixed << std::setprecision(2)
                          << chosen_wise_alpha << " -> " << val_tag << "=" << std::setprecision(4) << wise_ft_val_loss << "\n";
            } else {
                const float alphas[] = {1.0f, 0.85f, 0.70f, 0.55f, 0.40f, 0.25f, 0.0f};
                double best_a_val = std::numeric_limits<double>::max();
                float best_a = 1.0f;
                for (float a : alphas) {
                    apply_merge(a);
                    double v = eval_current_val();
                    if (!std::isfinite(v)) continue;
                    // Small tie preference toward higher alpha (already sorted descending) so we don't shrink needlessly
                    if (v + 0.0005 < best_a_val) {
                        best_a_val = v;
                        best_a = a;
                    }
                }
                chosen_wise_alpha = best_a;
                apply_merge(chosen_wise_alpha);
                if (std::isfinite(best_a_val)) wise_ft_val_loss = best_a_val;
                std::cout << " WiSE-FT      : Auto-selected alpha=" << std::fixed << std::setprecision(2)
                          << chosen_wise_alpha << " (" << val_tag << "=" << std::setprecision(4) << wise_ft_val_loss
                          << " vs base=" << base_val_loss << ")\n";
            }
            if (chosen_wise_alpha <= 0.0f) {
                best_epoch = 0;
                restored_best_ckpt = true;
            }
        }
    }

    // Report honest metrics belonging strictly to the actual saved .lai weights.
    const double saved_train_loss = restored_best_ckpt && std::isfinite(best_train_loss) ? best_train_loss : last_epoch_loss;
    const double saved_gen_loss = is_ft
        ? (std::isfinite(wise_ft_val_loss) ? wise_ft_val_loss : (last_gen_loss > 0.0 ? last_gen_loss : last_epoch_loss))
        : (restored_best_ckpt ? best_gen_loss : (last_gen_loss > 0.0 ? last_gen_loss : last_epoch_loss));
    const uint64_t saved_epoch = is_ft
        ? (chosen_wise_alpha <= 0.0f ? 0ULL : (restored_best_ckpt ? best_epoch : actual_epochs))
        : (restored_best_ckpt ? best_epoch : actual_epochs);

    auto t_end = std::chrono::steady_clock::now();
    metrics_.epochs_trained = actual_epochs;
    metrics_.steps_trained = step;
    metrics_.dataset_rows = dataset.size();
    metrics_.train_samples = train_indices.size();
    metrics_.val_samples = val_indices.size();
    metrics_.best_epoch = saved_epoch;
    metrics_.total_params = params;
    metrics_.fit_loss = saved_train_loss;
    metrics_.gen_loss = saved_gen_loss;
    metrics_.final_loss = metrics_.gen_loss;
    metrics_.has_heldout_val = has_heldout_val;
    metrics_.early_stopped = early_stopped;
    metrics_.is_fine_tune = is_ft;
    metrics_.base_val_loss = is_ft ? base_val_loss : 0.0;
    metrics_.wise_ft_alpha = is_ft ? chosen_wise_alpha : 1.0f;
    metrics_.replay_rows = static_cast<uint64_t>(replay_rows_added);
    metrics_.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

    // Auto-calibrate DecodeConfig from actual saved checkpoint validation loss (tighter on higher-entropy 15k models
    // so off-topic cross-document tokens don't derail generation mid-sentence, and gentler repeat penalty
    // so natural Turkish morphology isn't distorted).
    if (metrics_.final_loss < 1.2) {
        default_decode_ = {0.08f, 6U, 0.75f, 1.10f, 0.15f};
    } else if (metrics_.final_loss < 2.2) {
        default_decode_ = {0.06f, 4U, 0.72f, 1.12f, 0.18f};
    } else {
        default_decode_ = {0.0f, 1U, 0.70f, 1.16f, 0.20f};
    }

    if (!save_lai(effective_out_lai)) {
        std::cerr << "[Lityx AI] Error: Failed to save trained model to '" << effective_out_lai << "'.\n";
        return false;
    }

    uint64_t final_bytes = std::filesystem::file_size(effective_out_lai, fsec);
    const double q_loss = saved_train_loss;
    const double final_gap = last_gen_loss - last_epoch_loss;
    const double saved_gap = saved_gen_loss - saved_train_loss;
    const bool over_converged = has_heldout_val &&
        ((saved_gap > 1.20 && saved_gen_loss > 2.50) ||
         (final_gap > 1.50 && restored_best_ckpt && std::isfinite(best_gen_loss) && last_gen_loss > best_gen_loss + 0.08) ||
         (early_stopped && final_gap > 1.00 && std::isfinite(best_gen_loss) && last_gen_loss > best_gen_loss + 0.08));
    const char* q_grade = over_converged
                        ? "OVER-CONVERGED / OVERFITTING (val diverged — increase dropout/weight_decay, use smaller model, or add more data)"
                        : (q_loss < 0.45) ? "EXCELLENT (sharp convergence)"
                        : (q_loss < 0.95) ? "GOOD (coherent responses)"
                        : (q_loss < 1.65) ? "MODERATE (add more examples per topic, increase epochs, or try preset 'small')"
                                          : "UNDER-CONVERGED (val still high — add data, tune LR, increase epochs, or attach std_packs)";
    std::cout << "-----------------------------------------------------------------\n";
    if (is_ft) {
        const double delta_v = saved_gen_loss - base_val_loss;
        std::cout << " Fine-Tune Δ  : Base" << val_tag << "=" << std::fixed << std::setprecision(4) << base_val_loss
                  << " -> Final" << val_tag << "=" << saved_gen_loss
                  << " (Δ=" << std::showpos << delta_v << std::noshowpos << ")"
                  << " | PPL " << std::setprecision(2) << std::exp(std::min(20.0, base_val_loss))
                  << " -> " << std::exp(std::min(20.0, saved_gen_loss))
                  << " | WiSE-FT alpha=" << chosen_wise_alpha << "\n";
    }
    std::cout << " Checkpoint   : "
              << (restored_best_ckpt ? ("Restored Epoch " + std::to_string(saved_epoch))
                                     : ("Kept Final Epoch " + std::to_string(saved_epoch)))
              << " (Train=" << std::fixed << std::setprecision(4) << saved_train_loss
              << ", " << val_tag << "=" << saved_gen_loss << ")";
    if (skipped_underfit_rollback) {
        std::cout << " [skipped underfit rollback to Epoch " << best_epoch
                  << ", Train=" << best_train_loss << "]";
    }
    std::cout << "\n";
    std::cout << (is_ft ? " Fine-Tuning complete in " : " Training complete in ")
              << format_duration(metrics_.elapsed_sec)
              << (early_stopped ? " [Early-Stopped: Optimal Generalization]" : "")
              << " | TrainLoss: " << std::fixed << std::setprecision(4) << saved_train_loss
              << " | " << (has_heldout_val ? "GenLoss: " : "FitLoss: ") << metrics_.final_loss
              << " (PPL: " << std::setprecision(2) << std::exp(std::min(20.0, metrics_.final_loss)) << ")\n";
    std::cout << " Model Quality: " << q_grade << "\n";
    if (!is_ft && has_heldout_val && saved_gen_loss > 3.5 && dataset.size() < 5000) {
        std::cout << " Data Hint    : Training from scratch on " << dataset.size()
                  << " rows is data-sparse for open-domain replies (add more examples or attach std_packs like 'aiturkce,aichat').\n";
    }

    // Genuine deterministic greedy (temp=0.0) neural post-training sanity check
    if (is_ft && !ft_check_prompts.empty()) {
        std::cout << " Sample Check ([BASE] vs [FT], greedy temp=0.0):\n";
        for (const auto& tup : ft_check_prompts) {
            const auto& split_lbl = std::get<0>(tup);
            const auto& qp = std::get<1>(tup);
            const auto& base_pred = std::get<2>(tup);
            std::string pred = generate_planned(qp, std::min<uint32_t>(96U, cfg_.max_seq_len / 2),
                                                0.0f, default_decode_.top_k,
                                                default_decode_.top_p, default_decode_.repeat_penalty);
            if (pred.size() > 150) pred = truncate_utf8(pred, 147);
            std::cout << "   [" << split_lbl << "] Q: " << qp
                      << "\n     [BASE]: " << base_pred
                      << "\n     [FT]  : " << pred << "\n";
        }
    } else if (!dataset.empty() && q_loss < 2.2) {
        std::vector<std::pair<size_t, const char*>> chk_items;
        if (!train_indices.empty()) {
            chk_items.emplace_back(train_indices.front(), "train");
        } else {
            chk_items.emplace_back(0, "train");
        }
        if (has_heldout_val && !val_indices.empty()) {
            chk_items.emplace_back(val_indices[val_indices.size() / 2], "val");
        } else if (train_indices.size() >= 4) {
            chk_items.emplace_back(train_indices[train_indices.size() / 2], "train");
        } else if (dataset.size() >= 4) {
            chk_items.emplace_back(dataset.size() / 2, "train");
        }
        std::cout << " Sample Check (pure neural greedy temp=0.0):\n";
        for (const auto& item : chk_items) {
            const auto& ex = dataset[item.first];
            std::string qp = !ex.turns.empty() ? ex.turns.front().content : ex.prompt;
            if (qp.empty() || qp.size() > 140) continue;
            std::string pred = generate_planned(qp, std::min<uint32_t>(96U, cfg_.max_seq_len / 2),
                                                0.0f, default_decode_.top_k,
                                                default_decode_.top_p, default_decode_.repeat_penalty);
            if (pred.size() > 150) pred = truncate_utf8(pred, 147);
            std::cout << "   [" << item.second << "] Q: " << qp << "\n   A: " << pred << "\n";
        }
    }

    std::cout << " Saved native neural model -> " << effective_out_lai
              << " (" << format_bytes(final_bytes) << ", .lai v1, " << prec_label << ")\n";
    std::cout << " Chat locally via: lx runai " << effective_out_lai << "\n";
    std::cout << " Test UI locally : lx run test " << effective_out_lai << "\n";
    std::cout << "=================================================================\n";
    std::cout.flush();
    return true;
}

// ============================================================================
// Binary .lai Serialization (LAI1 & Transactional I/O)
// ============================================================================
bool LityxNeuralEngine::save_lai(const std::string& out_lai_path) const {
    return save_lai_with_precision(out_lai_path, precision_);
}

bool LityxNeuralEngine::save_lai_with_precision(const std::string& out_lai_path, ModelPrecision save_prec) const {
    if (!weights_initialized_) return false;
    if (!validate_hyperparams(cfg_)) return false;

    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    if (!all_finite(tok_emb_) || !all_finite(rms_final_)) {
        std::cerr << "[Lityx AI] Error: Refusing to save '" << out_lai_path << "' because embedding/final weights contain NaN/Inf.\n";
        return false;
    }
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (!all_finite(lw.rms_att) || !all_finite(lw.wq) || !all_finite(lw.wk) || !all_finite(lw.wv) ||
            !all_finite(lw.wo) || !all_finite(lw.rms_ffn) || !all_finite(lw.w_gate) ||
            !all_finite(lw.w_up) || !all_finite(lw.w_down)) {
            std::cerr << "[Lityx AI] Error: Refusing to save '" << out_lai_path << "' because layer " << l << " weights contain NaN/Inf.\n";
            return false;
        }
    }

    std::error_code ec;
    auto target_path = std::filesystem::path(out_lai_path);
    auto parent = target_path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    static std::atomic<uint64_t> save_tmp_seq{0};
    const uint64_t tmp_nonce = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()) ^
        (static_cast<uint64_t>(++save_tmp_seq) << 32);
    std::string tmp_path = out_lai_path + "." + std::to_string(tmp_nonce) + ".tmp";

    auto prec_name = [](ModelPrecision p) -> const char* {
        if (p == ModelPrecision::F16) return "f16";
        if (p == ModelPrecision::Q8_0) return "q8";
        return "f32";
    };

    // Quantize 2D weight matrices in selected precision; keep 1D RMSNorm weights in F32 when Q8_0
    auto dtype_1d = static_cast<uint8_t>(save_prec == ModelPrecision::F16 ? ModelPrecision::F16 : ModelPrecision::F32);
    auto dtype_2d = static_cast<uint8_t>(save_prec);
    auto prec_from_u8 = [](uint8_t d) -> ModelPrecision {
        if (d == 1) return ModelPrecision::F16;
        if (d == 2) return ModelPrecision::Q8_0;
        return ModelPrecision::F32;
    };

    {
        BinWriter w(tmp_path);
        if (!w.ok()) return false;

        const uint32_t tensor_count = 2U + cfg_.n_layers * 9U;
        uint32_t flags = static_cast<uint32_t>(save_prec) & 3U;
        if (metrics_.has_heldout_val) flags |= LAI1_FLAG_HAS_HELDOUT;
        if (metrics_.early_stopped) flags |= LAI1_FLAG_EARLY_STOPPED;
        if (!system_prompt_.empty()) flags |= LAI1_FLAG_HAS_SYSTEM;
        flags |= LAI1_FLAG_ALIGNED_64;

        std::ostringstream mj;
        mj << "{"
           << "\"format\":\"LAI1\","
           << "\"name\":\"" << json_escape(name_) << "\","
           << "\"preset\":\"" << json_escape(preset_) << "\","
           << "\"precision\":\"" << prec_name(save_prec) << "\","
           << "\"system_prompt\":\"" << json_escape(system_prompt_) << "\","
           << "\"created_unix_sec\":" << created_unix_sec_ << ","
           << "\"has_heldout_val\":" << (metrics_.has_heldout_val ? "true" : "false") << ","
           << "\"early_stopped\":" << (metrics_.early_stopped ? "true" : "false") << ","
           << std::fixed << std::setprecision(6)
           << "\"fit_loss\":" << metrics_.fit_loss << ","
           << "\"gen_loss\":" << metrics_.gen_loss << ","
           << "\"final_loss\":" << metrics_.final_loss << ","
           << "\"epochs_trained\":" << metrics_.epochs_trained << ","
           << "\"steps_trained\":" << metrics_.steps_trained << ","
           << "\"dataset_rows\":" << metrics_.dataset_rows << ","
           << "\"total_params\":" << metrics_.total_params << ","
           << "\"arch\":{"
           << "\"vocab_size\":" << cfg_.vocab_size << ","
           << "\"d_model\":" << cfg_.d_model << ","
           << "\"n_layers\":" << cfg_.n_layers << ","
           << "\"n_heads\":" << cfg_.n_heads << ","
           << "\"d_ff\":" << cfg_.d_ff << ","
           << "\"max_seq_len\":" << cfg_.max_seq_len
           << "},"
           << "\"decode\":{"
           << "\"temperature\":" << default_decode_.temperature << ","
           << "\"top_k\":" << default_decode_.top_k << ","
           << "\"top_p\":" << default_decode_.top_p << ","
           << "\"repeat_penalty\":" << default_decode_.repeat_penalty << ","
           << "\"min_p\":" << default_decode_.min_p
           << "}"
           << "}";
        const std::string meta_json = mj.str();

        Lai1FileHeader hdr;
        hdr.flags = flags;
        hdr.tensor_count = tensor_count;
        hdr.alignment = LAI1_ALIGNMENT;
        hdr.meta_json_len = static_cast<uint64_t>(meta_json.size());
        hdr.toc_count = tensor_count;
        hdr.feature_bits = 1ULL;
        w.write_pod(hdr);

        // TransformerConfig (fixed 32 bytes)
        w.write_pod(cfg_.vocab_size);
        w.write_pod(cfg_.d_model);
        w.write_pod(cfg_.n_layers);
        w.write_pod(cfg_.n_heads);
        w.write_pod(cfg_.d_ff);
        w.write_pod(cfg_.max_seq_len);
        w.write_pod(cfg_.rope_theta);
        w.write_pod(cfg_.norm_eps);

        // Metrics + DecodeConfig + Creation Time + Knowledge Packs
        w.write_pod(metrics_.epochs_trained);
        w.write_pod(metrics_.steps_trained);
        w.write_pod(metrics_.dataset_rows);
        w.write_pod(metrics_.total_params);
        w.write_pod(metrics_.final_loss);
        w.write_pod(metrics_.fit_loss);
        w.write_pod(metrics_.gen_loss);
        w.write_pod(metrics_.elapsed_sec);

        w.write_pod(default_decode_.temperature);
        w.write_pod(default_decode_.top_k);
        w.write_pod(default_decode_.top_p);
        w.write_pod(default_decode_.repeat_penalty);
        w.write_pod(default_decode_.min_p);
        w.write_pod(created_unix_sec_);

        const uint32_t pack_cnt = static_cast<uint32_t>(std::min<size_t>(256, enabled_packs_.size()));
        w.write_pod(pack_cnt);
        for (uint32_t i = 0; i < pack_cnt; ++i) {
            w.write_str(enabled_packs_[i].name);
            uint8_t deep_flag = enabled_packs_[i].deep ? 1U : 0U;
            w.write_pod(deep_flag);
        }

        // Identity strings + JSON metadata
        w.write_str(name_);
        w.write_str(preset_);
        w.write_str(system_prompt_);
        w.write_raw(meta_json.data(), meta_json.size());

        // Pre-checksum protecting header/config/metadata before tokenizer allocation
        const uint64_t hdr_fnv1a = w.current_hash();
        w.write_pod(hdr_fnv1a);

        // Tokenizer vocabulary & merges + tokenizer checksum
        const auto& vbytes = tokenizer_.vocab_bytes();
        const auto& merges = tokenizer_.merges();
        uint32_t vsz = static_cast<uint32_t>(vbytes.size());
        uint32_t msz = static_cast<uint32_t>(merges.size());
        w.write_pod(vsz);
        w.write_pod(msz);
        for (const auto& tok : vbytes) {
            uint16_t tlen = static_cast<uint16_t>(tok.size());
            w.write_pod(tlen);
            w.write_raw(tok.data(), tlen);
        }
        for (const auto& mp : merges) {
            w.write_pod(mp.left);
            w.write_pod(mp.right);
            w.write_pod(mp.merged_id);
        }
        const uint64_t tok_fnv1a = w.current_hash();
        w.write_pod(tok_fnv1a);

        // Aligned Weight Tensors + Per-Tensor TOC metadata
        std::vector<Lai1TocRecord> toc;
        toc.reserve(tensor_count);
        auto emit_tensor = [&](const std::string& tname, const std::vector<float>& vec,
                               uint8_t ndim, uint8_t dtype, uint64_t s0, uint64_t s1) {
            w.write_align_pad(LAI1_ALIGNMENT);
            uint64_t off = w.bytes_written();
            uint64_t bsize = 0;
            uint64_t thash = w.write_tensor_aligned(vec, prec_from_u8(dtype), bsize);
            Lai1TocRecord rec;
            rec.name = tname;
            rec.ndim = ndim;
            rec.dtype = dtype;
            rec.shape0 = s0;
            rec.shape1 = s1;
            rec.elem_count = static_cast<uint64_t>(vec.size());
            rec.byte_offset = off;
            rec.byte_size = bsize;
            rec.tensor_fnv1a64 = thash;
            toc.push_back(std::move(rec));
        };

        emit_tensor("tok_emb", tok_emb_, 2, dtype_2d, cfg_.vocab_size, cfg_.d_model);
        emit_tensor("rms_final", rms_final_, 1, dtype_1d, cfg_.d_model, 1);
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[l];
            std::string lp = "layers." + std::to_string(l) + ".";
            emit_tensor(lp + "rms_att", lw.rms_att, 1, dtype_1d, cfg_.d_model, 1);
            emit_tensor(lp + "wq", lw.wq, 2, dtype_2d, cfg_.d_model, cfg_.d_model);
            emit_tensor(lp + "wk", lw.wk, 2, dtype_2d, cfg_.d_model, cfg_.d_model);
            emit_tensor(lp + "wv", lw.wv, 2, dtype_2d, cfg_.d_model, cfg_.d_model);
            emit_tensor(lp + "wo", lw.wo, 2, dtype_2d, cfg_.d_model, cfg_.d_model);
            emit_tensor(lp + "rms_ffn", lw.rms_ffn, 1, dtype_1d, cfg_.d_model, 1);
            emit_tensor(lp + "w_gate", lw.w_gate, 2, dtype_2d, cfg_.d_ff, cfg_.d_model);
            emit_tensor(lp + "w_up", lw.w_up, 2, dtype_2d, cfg_.d_ff, cfg_.d_model);
            emit_tensor(lp + "w_down", lw.w_down, 2, dtype_2d, cfg_.d_model, cfg_.d_ff);
        }

        // Tensor TOC Table + Dual Checksum Footer
        const uint64_t toc_offset = w.bytes_written();
        const uint64_t toc_cnt = static_cast<uint64_t>(toc.size());
        w.write_pod(toc_cnt);
        for (const auto& rec : toc) {
            w.write_str(rec.name);
            w.write_pod(rec.ndim);
            w.write_pod(rec.dtype);
            uint16_t pad16 = 0;
            w.write_pod(pad16);
            w.write_pod(rec.shape0);
            w.write_pod(rec.shape1);
            w.write_pod(rec.elem_count);
            w.write_pod(rec.byte_offset);
            w.write_pod(rec.byte_size);
            w.write_pod(rec.tensor_fnv1a64);
        }

        w.write_lai1_footer(toc_offset);
        if (!w.ok()) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }

    // Safe transactional replace: never delete existing target unless safely backed up first
    ec.clear();
    std::filesystem::rename(tmp_path, target_path, ec);
    if (ec) {
        std::error_code bec;
        const bool had_target = std::filesystem::exists(target_path, bec) && !bec;
        std::string bak_path = out_lai_path + ".bak." + std::to_string(tmp_nonce);
        if (had_target) {
            ec.clear();
            std::filesystem::rename(target_path, bak_path, ec);
            if (ec) {
                std::error_code rec;
                std::filesystem::remove(tmp_path, rec);
                return false;
            }
        }
        ec.clear();
        std::filesystem::rename(tmp_path, target_path, ec);
        if (ec) {
            std::error_code rec;
            if (had_target) std::filesystem::rename(bak_path, target_path, rec);
            std::filesystem::remove(tmp_path, rec);
            return false;
        }
        if (had_target) {
            std::error_code rec;
            std::filesystem::remove(bak_path, rec);
        }
    }
    return true;
}

bool LityxNeuralEngine::load_lai(const std::string& lai_path, std::string* err_out) {
    auto fail = [&](const std::string& msg) {
        if (err_out) *err_out = msg;
        return false;
    };

    BinReader r(lai_path);
    if (!r.ok()) return fail("Cannot open file");

    char magic[4] = {};
    if (!r.read_raw(magic, 4)) return fail("Failed to read .lai header");

    const bool is_v1_magic = (std::memcmp(magic, "LAI1", 4) == 0);
    if (!is_v1_magic) {
        return fail("Invalid .lai magic header (expected LAI1)");
    }

    // Read transactionally into local temporaries; commit to *this ONLY at the very end
    std::string local_name;
    std::string local_preset;
    std::string local_sys;
    ModelPrecision local_prec = ModelPrecision::F32;
    DecodeConfig local_dec;
    uint32_t local_fmt = 1;
    uint64_t local_created = 0;
    std::vector<KnowledgePackSpec> local_packs;
    TransformerConfig local_cfg{};
    TrainMetrics local_metrics{};
    BpeTokenizer local_tok;
    std::vector<float> local_tok_emb;
    std::vector<float> local_rms_final;
    std::vector<LayerWeights> local_layers;

    auto allocate_local = [&]() -> bool {
        const size_t V = local_cfg.vocab_size;
        const size_t D = local_cfg.d_model;
        const size_t F = local_cfg.d_ff;
        const size_t L = local_cfg.n_layers;
        local_tok_emb.assign(V * D, 0.0f);
        local_rms_final.assign(D, 1.0f);
        local_layers.resize(L);
        for (auto& lw : local_layers) {
            lw.rms_att.assign(D, 1.0f);
            lw.wq.assign(D * D, 0.0f);
            lw.wk.assign(D * D, 0.0f);
            lw.wv.assign(D * D, 0.0f);
            lw.wo.assign(D * D, 0.0f);
            lw.rms_ffn.assign(D, 1.0f);
            lw.w_gate.assign(F * D, 0.0f);
            lw.w_up.assign(F * D, 0.0f);
            lw.w_down.assign(D * F, 0.0f);
        }
        return true;
    };

    {
        // LAI1 aligned container reader
        Lai1FileHeader hdr{};
        std::memcpy(hdr.magic, magic, 4);
        if (!r.read_raw(reinterpret_cast<uint8_t*>(&hdr) + 4, sizeof(Lai1FileHeader) - 4)) {
            return fail("Failed to read LAI1 header");
        }
        if (hdr.version != 1 || hdr.header_size != sizeof(Lai1FileHeader) ||
            hdr.endian_magic != LAI1_ENDIAN_MAGIC || hdr.alignment != LAI1_ALIGNMENT) {
            return fail("Incompatible or corrupt LAI1 header");
        }
        if (hdr.meta_json_len > (16ULL << 20)) {
            return fail("Corrupt LAI1 metadata size");
        }
        local_fmt = 1;
        const uint32_t prec_bits = hdr.flags & 3U;
        if (prec_bits > 2U) return fail("Unsupported LAI1 precision encoding");
        local_prec = (prec_bits == 1U) ? ModelPrecision::F16 :
                     ((prec_bits == 2U) ? ModelPrecision::Q8_0 : ModelPrecision::F32);
        local_metrics.has_heldout_val = (hdr.flags & LAI1_FLAG_HAS_HELDOUT) != 0;
        local_metrics.early_stopped = (hdr.flags & LAI1_FLAG_EARLY_STOPPED) != 0;

        if (!r.read_pod(local_cfg.vocab_size) || !r.read_pod(local_cfg.d_model) ||
            !r.read_pod(local_cfg.n_layers) || !r.read_pod(local_cfg.n_heads) ||
            !r.read_pod(local_cfg.d_ff) || !r.read_pod(local_cfg.max_seq_len) ||
            !r.read_pod(local_cfg.rope_theta) || !r.read_pod(local_cfg.norm_eps)) {
            return fail("Failed to read LAI1 Transformer config");
        }

        std::string verr;
        if (!validate_hyperparams(local_cfg, &verr)) {
            return fail(verr);
        }
        const uint64_t expected_tensors = 2ULL + static_cast<uint64_t>(local_cfg.n_layers) * 9ULL;
        if (hdr.tensor_count != expected_tensors || hdr.toc_count != expected_tensors) {
            return fail("Corrupt LAI1 tensor count");
        }

        if (!r.read_pod(local_metrics.epochs_trained) || !r.read_pod(local_metrics.steps_trained) ||
            !r.read_pod(local_metrics.dataset_rows) || !r.read_pod(local_metrics.total_params) ||
            !r.read_pod(local_metrics.final_loss) || !r.read_pod(local_metrics.fit_loss) ||
            !r.read_pod(local_metrics.gen_loss) || !r.read_pod(local_metrics.elapsed_sec)) {
            return fail("Failed to read LAI1 training metrics");
        }

        if (!r.read_pod(local_dec.temperature) || !r.read_pod(local_dec.top_k) ||
            !r.read_pod(local_dec.top_p) || !r.read_pod(local_dec.repeat_penalty) ||
            !r.read_pod(local_dec.min_p) || !r.read_pod(local_created)) {
            return fail("Failed to read LAI1 decode parameters");
        }

        uint32_t pack_cnt = 0;
        if (!r.read_pod(pack_cnt) || pack_cnt > 256U) {
            return fail("Corrupt LAI1 knowledge pack count");
        }
        local_packs.reserve(pack_cnt);
        for (uint32_t i = 0; i < pack_cnt; ++i) {
            std::string pname;
            uint8_t dflag = 0;
            if (!r.read_str(pname, 1024) || !r.read_pod(dflag)) {
                return fail("Corrupt LAI1 knowledge pack entry");
            }
            local_packs.push_back({std::move(pname), dflag != 0});
        }

        if (!r.read_str(local_name, 16384) || !r.read_str(local_preset, 4096) ||
            !r.read_str(local_sys, 1U << 20)) {
            return fail("Corrupt LAI1 model identity strings");
        }

        if (r.bytes_read() + hdr.meta_json_len + 16ULL > r.file_size()) {
            return fail("Truncated LAI1 metadata block");
        }
        std::string meta_json(static_cast<size_t>(hdr.meta_json_len), '\0');
        if (hdr.meta_json_len > 0 && !r.read_raw(meta_json.data(), static_cast<size_t>(hdr.meta_json_len))) {
            return fail("Failed to read LAI1 JSON metadata");
        }

        // Verify pre-checksum BEFORE allocating tokenizer or weight buffers
        const uint64_t expected_hdr_hash = r.current_hash();
        uint64_t stored_hdr_hash = 0;
        if (!r.read_pod(stored_hdr_hash) || stored_hdr_hash != expected_hdr_hash) {
            return fail("LAI1 header pre-checksum mismatch (corrupt header or metadata)");
        }

        uint32_t vsz = 0, msz = 0;
        if (!r.read_pod(vsz) || !r.read_pod(msz) || vsz != local_cfg.vocab_size || msz > vsz) {
            return fail("Corrupt LAI1 tokenizer table size");
        }
        if (r.bytes_read() + static_cast<uint64_t>(vsz) * 2ULL > r.file_size()) {
            return fail("Truncated LAI1 tokenizer section");
        }
        std::vector<std::string> vbytes(vsz);
        for (uint32_t i = 0; i < vsz; ++i) {
            uint16_t tlen = 0;
            if (!r.read_pod(tlen)) return fail("Corrupt LAI1 tokenizer entry length");
            vbytes[i].resize(tlen);
            if (!r.read_raw(vbytes[i].data(), tlen)) return fail("Corrupt LAI1 tokenizer bytes");
        }
        std::vector<BpeTokenizer::MergePair> merges(msz);
        for (uint32_t i = 0; i < msz; ++i) {
            if (!r.read_pod(merges[i].left) || !r.read_pod(merges[i].right) || !r.read_pod(merges[i].merged_id)) {
                return fail("Corrupt LAI1 BPE merge entry");
            }
        }
        const uint64_t expected_tok_hash = r.current_hash();
        uint64_t stored_tok_hash = 0;
        if (!r.read_pod(stored_tok_hash) || stored_tok_hash != expected_tok_hash) {
            return fail("LAI1 tokenizer checksum mismatch");
        }
        if (!local_tok.load_raw(std::move(vbytes), std::move(merges))) {
            return fail("Invalid BPE merge graph in LAI1");
        }

        const uint8_t dtype_1d = static_cast<uint8_t>(local_prec == ModelPrecision::F16 ? 1 : 0);
        const uint8_t dtype_2d = static_cast<uint8_t>(local_prec);

        // Strictly verify expected tensor payload size against remaining file bytes BEFORE allocating
        {
            const uint64_t V = local_cfg.vocab_size;
            const uint64_t D = local_cfg.d_model;
            const uint64_t F = local_cfg.d_ff;
            const uint64_t L = local_cfg.n_layers;
            const uint64_t elems_1d = D + L * (2ULL * D);
            const uint64_t elems_2d = V * D + L * (4ULL * D * D + 3ULL * D * F);
            const uint64_t b1d = (dtype_1d == 1) ? 2ULL : 4ULL;
            const uint64_t min_2d_bytes = (dtype_2d == 2)
                ? ((elems_2d / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES)
                : (elems_2d * ((dtype_2d == 1) ? 2ULL : 4ULL));
            const uint64_t min_1d_bytes = elems_1d * b1d;
            const uint64_t rem = (r.bytes_read() <= r.file_size()) ? (r.file_size() - r.bytes_read()) : 0ULL;
            if (min_1d_bytes > rem || min_2d_bytes > (rem - min_1d_bytes)) {
                return fail("Truncated LAI1 tensor payload (file smaller than declared model dimensions)");
            }
        }

        allocate_local();
        struct VerifiedTensorMeta {
            std::string name;
            uint8_t ndim;
            uint8_t dtype;
            uint64_t elem_count;
            uint64_t byte_offset;
            uint64_t byte_size;
            uint64_t tensor_fnv1a64;
        };
        std::vector<VerifiedTensorMeta> read_meta;
        read_meta.reserve(static_cast<size_t>(expected_tensors));

        auto read_checked = [&](const std::string& tname, std::vector<float>& dst,
                                size_t cnt, uint8_t ndim, uint8_t dtype) -> bool {
            uint64_t off = 0, bsize = 0, thash = 0;
            if (!r.read_tensor_lai1(dst, cnt, dtype, off, bsize, thash)) return false;
            read_meta.push_back({tname, ndim, dtype, static_cast<uint64_t>(cnt), off, bsize, thash});
            return true;
        };

        if (!read_checked("tok_emb", local_tok_emb, static_cast<size_t>(local_cfg.vocab_size) * local_cfg.d_model, 2, dtype_2d) ||
            !read_checked("rms_final", local_rms_final, local_cfg.d_model, 1, dtype_1d)) {
            return fail("Corrupt LAI1 embedding or final norm tensor");
        }
        for (uint32_t l = 0; l < local_cfg.n_layers; ++l) {
            auto& lw = local_layers[l];
            std::string lp = "layers." + std::to_string(l) + ".";
            if (!read_checked(lp + "rms_att", lw.rms_att, local_cfg.d_model, 1, dtype_1d) ||
                !read_checked(lp + "wq", lw.wq, static_cast<size_t>(local_cfg.d_model) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "wk", lw.wk, static_cast<size_t>(local_cfg.d_model) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "wv", lw.wv, static_cast<size_t>(local_cfg.d_model) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "wo", lw.wo, static_cast<size_t>(local_cfg.d_model) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "rms_ffn", lw.rms_ffn, local_cfg.d_model, 1, dtype_1d) ||
                !read_checked(lp + "w_gate", lw.w_gate, static_cast<size_t>(local_cfg.d_ff) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "w_up", lw.w_up, static_cast<size_t>(local_cfg.d_ff) * local_cfg.d_model, 2, dtype_2d) ||
                !read_checked(lp + "w_down", lw.w_down, static_cast<size_t>(local_cfg.d_model) * local_cfg.d_ff, 2, dtype_2d)) {
                return fail("Corrupt LAI1 layer weight tensor");
            }
        }

        // Verify Tensor TOC matches streamed tensor metadata
        const uint64_t actual_toc_offset = r.bytes_read();
        uint64_t stored_toc_cnt = 0;
        if (!r.read_pod(stored_toc_cnt) || stored_toc_cnt != read_meta.size()) {
            return fail("Corrupt LAI1 tensor TOC count");
        }
        for (size_t ti = 0; ti < read_meta.size(); ++ti) {
            std::string tname;
            uint8_t ndim = 0, dtype = 0;
            uint16_t pad16 = 0;
            uint64_t s0 = 0, s1 = 0, ec = 0, off = 0, bs = 0, th = 0;
            if (!r.read_str(tname, 256) || !r.read_pod(ndim) || !r.read_pod(dtype) || !r.read_pod(pad16) ||
                !r.read_pod(s0) || !r.read_pod(s1) || !r.read_pod(ec) ||
                !r.read_pod(off) || !r.read_pod(bs) || !r.read_pod(th)) {
                return fail("Failed to read LAI1 TOC record");
            }
            const auto& exp = read_meta[ti];
            if (tname != exp.name || ndim != exp.ndim || dtype != exp.dtype ||
                ec != exp.elem_count || off != exp.byte_offset ||
                bs != exp.byte_size || th != exp.tensor_fnv1a64) {
                return fail("LAI1 tensor TOC verification mismatch at '" + exp.name + "'");
            }
        }

        if (!r.verify_lai1_footer(actual_toc_offset)) {
            return fail("LAI1 dual checksum footer mismatch (file corrupted)");
        }
    }

    // Sanitize decode hyperparameters from .lai against NaN/Inf/out-of-range values
    if (!std::isfinite(local_dec.temperature) || local_dec.temperature < 0.0f) local_dec.temperature = 0.0f;
    else if (local_dec.temperature > 2.0f) local_dec.temperature = 2.0f;
    if (!std::isfinite(local_dec.top_p) || local_dec.top_p <= 0.0f || local_dec.top_p > 1.0f) local_dec.top_p = 0.90f;
    if (!std::isfinite(local_dec.min_p) || local_dec.min_p < 0.0f || local_dec.min_p > 0.5f) local_dec.min_p = 0.05f;
    if (!std::isfinite(local_dec.repeat_penalty) || local_dec.repeat_penalty < 1.0f || local_dec.repeat_penalty > 2.5f) local_dec.repeat_penalty = 1.14f;

    // All validation & checksums passed — release stale GPU cache and commit transactionally
    if (engine_uid_ != 0) {
        GpuCluster::instance().release_engine_cache(engine_uid_);
    }
    name_ = std::move(local_name);
    preset_ = std::move(local_preset);
    system_prompt_ = std::move(local_sys);
    precision_ = local_prec;
    default_decode_ = local_dec;
    format_version_ = local_fmt;
    created_unix_sec_ = local_created;
    enabled_packs_ = std::move(local_packs);
    cfg_ = local_cfg;
    metrics_ = local_metrics;
    tokenizer_ = std::move(local_tok);
    tok_emb_ = std::move(local_tok_emb);
    rms_final_ = std::move(local_rms_final);
    layers_ = std::move(local_layers);
    build_rope_tables();
    weights_initialized_ = true;
    bump_weights_version();
    return true;
}

// ============================================================================
// Autoregressive KV-Cache Inference (Runtime SIMD + Prefix Cache + UTF-8 DFA)
// ============================================================================
static size_t compute_prompt_budget(uint32_t max_seq_len, uint32_t max_new_tokens) {
    if (max_seq_len <= 2) return 1;
    const size_t min_gen = std::min<size_t>(32, std::max<size_t>(16, max_seq_len / 4));
    const size_t hard_cap = std::max<size_t>(1, max_seq_len - min_gen);
    // Avoid slicing prompts down to 50% when caller passes a generous max_new_tokens cap
    const size_t desired_gen = std::min<size_t>(std::max<size_t>(max_new_tokens, min_gen), max_seq_len / 2);
    const size_t soft_budget = std::max<size_t>(1, max_seq_len - desired_gen);
    return std::max(soft_budget, hard_cap);
}

// Structured prompt truncation: preserves the entire system prompt + role tokens cleanly whenever it
// fits (up to 65% of max_len), otherwise drops the system block at its TOK_SEP/TOK_USER boundary rather
// than slicing a system sentence in half and corrupting the training prefix distribution.
static void clamp_prompt_structured(std::vector<uint32_t>& ids, size_t max_len) {
    if (max_len == 0 || ids.size() <= max_len) return;
    if (max_len == 1) {
        ids = {ids.back()};
        return;
    }
    size_t first_user = ids.size();
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == BpeTokenizer::TOK_USER) {
            first_user = i;
            break;
        }
    }
    const size_t max_prefix = std::max<size_t>(1, (max_len * 13) / 20); // up to 65%
    if (first_user < ids.size() && (first_user + 1) <= max_prefix && (first_user + 1) < max_len) {
        const size_t prefix_keep = first_user + 1;
        const size_t tail_keep = max_len - prefix_keep;
        std::vector<uint32_t> out;
        out.reserve(max_len);
        out.insert(out.end(), ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(prefix_keep));
        out.insert(out.end(), ids.end() - static_cast<std::ptrdiff_t>(tail_keep), ids.end());
        ids.swap(out);
        return;
    }
    // System prompt alone exceeds budget: drop it cleanly at TOK_USER rather than slicing it mid-sentence
    if (first_user < ids.size() && first_user > 1) {
        const size_t user_span = ids.size() - first_user;
        if (user_span + 1 <= max_len) {
            std::vector<uint32_t> out;
            out.reserve(user_span + 1);
            out.push_back(ids.front()); // TOK_BOS
            out.insert(out.end(), ids.begin() + static_cast<std::ptrdiff_t>(first_user), ids.end());
            ids.swap(out);
            return;
        }
        // Keep TOK_BOS + TOK_USER + tail of user prompt
        std::vector<uint32_t> out;
        out.reserve(max_len);
        out.push_back(ids.front());
        if (max_len >= 2) out.push_back(BpeTokenizer::TOK_USER);
        const size_t tail_keep = max_len - out.size();
        if (tail_keep > 0) {
            out.insert(out.end(), ids.end() - static_cast<std::ptrdiff_t>(tail_keep), ids.end());
        }
        ids.swap(out);
        return;
    }
    std::vector<uint32_t> out;
    out.reserve(max_len);
    out.push_back(ids.front());
    const size_t tail_keep = max_len - 1;
    out.insert(out.end(), ids.end() - static_cast<std::ptrdiff_t>(tail_keep), ids.end());
    ids.swap(out);
}

template <typename Callback>
static void stream_text_utf8_pieces(const std::string& text, Callback&& on_piece) {
    if (text.empty()) return;
    if constexpr (std::is_constructible_v<bool, const Callback&>) {
        if (!on_piece) return;
    }
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        size_t start = i;
        while (i < n) {
            size_t clen = utf8_cp_len_at(text, i);
            size_t step = clen > 0 ? clen : 1;
            char ch = text[i];
            i += step;
            if ((ch == ' ' || ch == '\n') && (i - start) >= 4) break;
            if ((i - start) >= 12) break;
        }
        on_piece(text.substr(start, i - start));
    }
}

void LityxNeuralEngine::init_kv_cache(KVCache& cache, uint32_t max_len_override) const {
    const uint32_t cap = (max_len_override > 0)
        ? std::max<uint32_t>(1, std::min<uint32_t>(cfg_.max_seq_len, max_len_override))
        : cfg_.max_seq_len;
    const bool need_alloc = (cache.k.size() != cfg_.n_layers || cache.d_model != cfg_.d_model || cache.max_len < cap);
    if (need_alloc) {
        cache.max_len = cap;
        cache.d_model = cfg_.d_model;
        cache.k.assign(cfg_.n_layers, std::vector<float>(static_cast<size_t>(cap) * cfg_.d_model, 0.0f));
        cache.v.assign(cfg_.n_layers, std::vector<float>(static_cast<size_t>(cap) * cfg_.d_model, 0.0f));
        cache.scores.resize(cap);
    }
    cache.cur_len = 0;
    cache.x.resize(cfg_.d_model);
    cache.xb.resize(cfg_.d_model);
    cache.q.resize(cfg_.d_model);
    cache.k_buf.resize(cfg_.d_model);
    cache.v_buf.resize(cfg_.d_model);
    cache.ctx.resize(cfg_.d_model);
    cache.attn_out.resize(cfg_.d_model);
    cache.gate.resize(cfg_.d_ff);
    cache.up.resize(cfg_.d_ff);
    cache.ffn_in.resize(cfg_.d_ff);
    cache.ffn_out.resize(cfg_.d_model);
}

void LityxNeuralEngine::clone_kv_prefix(const KVCache& src, uint32_t prefix_len, KVCache& dst) const {
    if (dst.max_len != src.max_len || dst.d_model != src.d_model || dst.k.size() != src.k.size()) {
        init_kv_cache(dst);
    }
    const uint32_t copy_len = std::min(prefix_len, src.max_len);
    const size_t copy_elems = static_cast<size_t>(copy_len) * src.d_model;
    for (size_t l = 0; l < src.k.size(); ++l) {
        if (copy_elems > 0) {
            std::memcpy(dst.k[l].data(), src.k[l].data(), copy_elems * sizeof(float));
            std::memcpy(dst.v[l].data(), src.v[l].data(), copy_elems * sizeof(float));
        }
    }
    dst.cur_len = copy_len;
}

void LityxNeuralEngine::forward_step_kv(uint32_t token_id, uint32_t pos, KVCache& cache, std::vector<float>& logits_out) {
    const size_t D = cfg_.d_model;
    const size_t H = cfg_.n_heads;
    const size_t HD = D / H;
    const size_t HALF = HD / 2;
    const size_t F = cfg_.d_ff;
    const size_t V = cfg_.vocab_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    if (pos >= cache.max_len) return;
    uint32_t tid = token_id < V ? token_id : 0;

    auto& x = cache.x;
    auto& xb = cache.xb;
    auto& q = cache.q;
    auto& k = cache.k_buf;
    auto& v = cache.v_buf;
    auto& ctx = cache.ctx;
    auto& attn_out = cache.attn_out;
    auto& gate = cache.gate;
    auto& up = cache.up;
    auto& ffn_in = cache.ffn_in;
    auto& ffn_out = cache.ffn_out;
    auto& scores = cache.scores;

    std::memcpy(x.data(), tok_emb_.data() + static_cast<size_t>(tid) * D, D * sizeof(float));

    const float* cs = rope_cos_.data() + static_cast<size_t>(pos) * HALF;
    const float* sn = rope_sin_.data() + static_cast<size_t>(pos) * HALF;

    for (size_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        float inv1 = 1.0f;
        rmsnorm_fwd_row(x.data(), lw.rms_att.data(), xb.data(), D, cfg_.norm_eps, inv1);

        matmul_nt(xb.data(), lw.wq.data(), q.data(), 1, D, D, false, true, true, true);
        matmul_nt(xb.data(), lw.wk.data(), k.data(), 1, D, D, false, true, true, true);
        matmul_nt(xb.data(), lw.wv.data(), v.data(), 1, D, D, false, true, true, true);

        for (size_t h = 0; h < H; ++h) {
            float* qh = q.data() + h * HD;
            float* kh = k.data() + h * HD;
            for (size_t i = 0; i < HALF; ++i) {
                float c = cs[i], s = sn[i];
                float q0 = qh[2 * i], q1 = qh[2 * i + 1];
                qh[2 * i] = q0 * c - q1 * s;
                qh[2 * i + 1] = q0 * s + q1 * c;
                float k0 = kh[2 * i], k1 = kh[2 * i + 1];
                kh[2 * i] = k0 * c - k1 * s;
                kh[2 * i + 1] = k0 * s + k1 * c;
            }
        }

        std::memcpy(cache.k[l].data() + static_cast<size_t>(pos) * D, k.data(), D * sizeof(float));
        std::memcpy(cache.v[l].data() + static_cast<size_t>(pos) * D, v.data(), D * sizeof(float));

        std::memset(ctx.data(), 0, D * sizeof(float));
        for (size_t h = 0; h < H; ++h) {
            const float* qh = q.data() + h * HD;
            const float* kh_base = cache.k[l].data() + h * HD;
            const float* vh_base = cache.v[l].data() + h * HD;
            for (uint32_t s = 0; s <= pos; ++s) {
                scores[s] = vec_dot_ps(qh, kh_base + static_cast<size_t>(s) * D, HD) * attn_scale;
            }
            softmax_probs_row(scores.data(), static_cast<size_t>(pos) + 1U);
            float* out_h = ctx.data() + h * HD;
            for (uint32_t s = 0; s <= pos; ++s) {
                vec_fmadd_scalar_ps(out_h, vh_base + static_cast<size_t>(s) * D, scores[s], HD);
            }
        }

        matmul_nt(ctx.data(), lw.wo.data(), attn_out.data(), 1, D, D, false, true, true, true);
        vec_fmadd_scalar_ps(x.data(), attn_out.data(), 1.0f, D);

        float inv2 = 1.0f;
        rmsnorm_fwd_row(x.data(), lw.rms_ffn.data(), xb.data(), D, cfg_.norm_eps, inv2);

        matmul_nt(xb.data(), lw.w_gate.data(), gate.data(), 1, F, D, false, true, true, true);
        matmul_nt(xb.data(), lw.w_up.data(), up.data(), 1, F, D, false, true, true, true);
        swiglu_fwd_vec(gate.data(), up.data(), nullptr, ffn_in.data(), F);
        matmul_nt(ffn_in.data(), lw.w_down.data(), ffn_out.data(), 1, D, F, false, true, true, true);
        vec_fmadd_scalar_ps(x.data(), ffn_out.data(), 1.0f, D);
    }

    float invf = 1.0f;
    rmsnorm_fwd_row(x.data(), rms_final_.data(), xb.data(), D, cfg_.norm_eps, invf);

    logits_out.resize(V);
    matmul_nt(xb.data(), tok_emb_.data(), logits_out.data(), 1, V, D, false, true, true, true);
    cache.cur_len = pos + 1;
}

void LityxNeuralEngine::forward_prefill_kv(
    const std::vector<uint32_t>& prompt_ids, KVCache& cache, std::vector<float>& logits_out
) {
    const size_t P = std::min<size_t>(prompt_ids.size(), cache.max_len);
    if (P == 0) return;
    if (P == 1) {
        forward_step_kv(prompt_ids[0], 0, cache, logits_out);
        return;
    }
    const size_t D = cfg_.d_model;
    const size_t H = cfg_.n_heads;
    const size_t HD = D / H;
    const size_t HALF = HD / 2;
    const size_t F = cfg_.d_ff;
    const size_t V = cfg_.vocab_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> x(P * D), xb(P * D), q(P * D), ctx(P * D), attn_out(P * D);
    std::vector<float> gate(P * F), up(P * F), ffn_in(P * F), ffn_out(P * D), probs(P);

    for (size_t t = 0; t < P; ++t) {
        uint32_t tid = prompt_ids[t] < V ? prompt_ids[t] : 0;
        std::memcpy(x.data() + t * D, tok_emb_.data() + static_cast<size_t>(tid) * D, D * sizeof(float));
    }

    for (size_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        float* k_dst = cache.k[l].data();
        float* v_dst = cache.v[l].data();

        for (size_t t = 0; t < P; ++t) {
            float dummy_inv = 1.0f;
            rmsnorm_fwd_row(x.data() + t * D, lw.rms_att.data(), xb.data() + t * D, D, cfg_.norm_eps, dummy_inv);
        }
        matmul_nt(xb.data(), lw.wq.data(), q.data(), P, D, D, false, true, true, true);
        matmul_nt(xb.data(), lw.wk.data(), k_dst, P, D, D, false, true, true, true);
        matmul_nt(xb.data(), lw.wv.data(), v_dst, P, D, D, false, true, true, true);

        for (size_t t = 0; t < P; ++t) {
            const float* cs = rope_cos_.data() + t * HALF;
            const float* sn = rope_sin_.data() + t * HALF;
            for (size_t h = 0; h < H; ++h) {
                float* qh = q.data() + t * D + h * HD;
                float* kh = k_dst + t * D + h * HD;
                for (size_t i = 0; i < HALF; ++i) {
                    float c = cs[i], s = sn[i];
                    float q0 = qh[2 * i], q1 = qh[2 * i + 1];
                    qh[2 * i] = q0 * c - q1 * s; qh[2 * i + 1] = q0 * s + q1 * c;
                    float k0 = kh[2 * i], k1 = kh[2 * i + 1];
                    kh[2 * i] = k0 * c - k1 * s; kh[2 * i + 1] = k0 * s + k1 * c;
                }
            }
        }

        std::memset(ctx.data(), 0, P * D * sizeof(float));
        for (size_t h = 0; h < H; ++h) {
            const size_t h_off = h * HD;
            const float* q_hbase = q.data() + h_off;
            const float* k_hbase = k_dst + h_off;
            const float* v_hbase = v_dst + h_off;
            float* out_hbase = ctx.data() + h_off;
            for (size_t t = 0; t < P; ++t) {
                const float* qh = q_hbase + t * D;
                const float* ks = k_hbase;
                for (size_t s = 0; s <= t; ++s, ks += D) {
                    probs[s] = vec_dot_ps(qh, ks, HD) * attn_scale;
                }
                softmax_probs_row(probs.data(), t + 1);
                float* out_h = out_hbase + t * D;
                const float* vs = v_hbase;
                for (size_t s = 0; s <= t; ++s, vs += D) {
                    vec_fmadd_scalar_ps(out_h, vs, probs[s], HD);
                }
            }
        }

        matmul_nt(ctx.data(), lw.wo.data(), attn_out.data(), P, D, D, false, true, true, true);
        vec_add_ps(x.data(), x.data(), attn_out.data(), P * D);

        for (size_t t = 0; t < P; ++t) {
            float dummy_inv = 1.0f;
            rmsnorm_fwd_row(x.data() + t * D, lw.rms_ffn.data(), xb.data() + t * D, D, cfg_.norm_eps, dummy_inv);
        }
        matmul_nt(xb.data(), lw.w_gate.data(), gate.data(), P, F, D, false, true, true, true);
        matmul_nt(xb.data(), lw.w_up.data(), up.data(), P, F, D, false, true, true, true);
        swiglu_fwd_vec(gate.data(), up.data(), nullptr, ffn_in.data(), P * F);
        matmul_nt(ffn_in.data(), lw.w_down.data(), ffn_out.data(), P, D, F, false, true, true, true);
        vec_add_ps(x.data(), x.data(), ffn_out.data(), P * D);
    }

    float invf = 1.0f;
    rmsnorm_fwd_row(x.data() + (P - 1) * D, rms_final_.data(), xb.data(), D, cfg_.norm_eps, invf);
    logits_out.resize(V);
    matmul_nt(xb.data(), tok_emb_.data(), logits_out.data(), 1, V, D, false, true, true, true);
    cache.cur_len = static_cast<uint32_t>(P);
}

uint32_t LityxNeuralEngine::sample_next_token_utf8(
    std::vector<float>& logits,
    const std::vector<uint32_t>& generated,
    int utf8_state,
    float temperature,
    uint32_t top_k,
    float top_p,
    float min_p,
    float repeat_penalty,
    uint64_t& rng_state,
    double* out_token_logp,
    std::vector<std::pair<float, uint32_t>>* cand_buf,
    std::vector<uint32_t>* seen_buf,
    std::vector<std::pair<uint32_t, float>>* saved_logits_buf
) const {
    const size_t V = logits.size();
    if (V == 0) return BpeTokenizer::TOK_EOS;

    // Sanitize inputs & logits up front so std::partial_sort & softmax never invoke UB
    if (!std::isfinite(temperature)) temperature = 0.0f;
    temperature = std::max(0.0f, std::min(2.0f, temperature));
    if (!std::isfinite(top_p)) top_p = 0.9f;
    top_p = std::max(0.01f, std::min(1.0f, top_p));
    if (!std::isfinite(min_p)) min_p = 0.0f;
    if (!std::isfinite(repeat_penalty)) repeat_penalty = 1.0f;
    repeat_penalty = std::max(1.0f, std::min(2.0f, repeat_penalty));

    for (float& lv : logits) {
        if (!std::isfinite(lv)) lv = -1e9f;
    }

    // 1. Suppress control tokens; block EOS/USER mid-UTF-8 character or on the very first token
    if (BpeTokenizer::TOK_PAD < V) logits[BpeTokenizer::TOK_PAD] = -1e9f;
    if (BpeTokenizer::TOK_BOS < V) logits[BpeTokenizer::TOK_BOS] = -1e9f;
    if (BpeTokenizer::TOK_BOT < V) logits[BpeTokenizer::TOK_BOT] = -1e9f;
    if (BpeTokenizer::TOK_SEP < V) logits[BpeTokenizer::TOK_SEP] = -1e9f;
    if (utf8_state > 0 || generated.empty()) {
        if (BpeTokenizer::TOK_EOS < V) logits[BpeTokenizer::TOK_EOS] = -1e9f;
        if (BpeTokenizer::TOK_USER < V) logits[BpeTokenizer::TOK_USER] = -1e9f;
    }

    // 2. Enforce strict RFC 3629 UTF-8 DFA validity
    int any_valid_count = 0;
    if (utf8_state == 0) {
        // Fast path at UTF-8 boundary uses precomputed tok_boundary_ok_ array
        for (size_t v = 0; v < V; ++v) {
            uint32_t vid = static_cast<uint32_t>(v);
            if (vid == BpeTokenizer::TOK_EOS || vid == BpeTokenizer::TOK_USER) {
                if (!generated.empty()) ++any_valid_count;
                continue;
            }
            if (vid < BpeTokenizer::NUM_SPECIAL) continue;
            if (!tokenizer_.token_allowed_at_boundary(vid)) {
                logits[v] = -1e9f;
            } else {
                ++any_valid_count;
            }
        }
    } else {
        for (size_t v = BpeTokenizer::NUM_SPECIAL; v < V; ++v) {
            int np = 0;
            if (!tokenizer_.token_valid_with_pending(static_cast<uint32_t>(v), utf8_state, np)) {
                logits[v] = -1e9f;
            } else {
                ++any_valid_count;
            }
        }
        if (any_valid_count == 0) {
            for (uint32_t b = 0x80U; b <= 0xBFU; ++b) {
                uint32_t vid = BpeTokenizer::BYTE_OFFSET + b;
                int np = -1;
                if (vid < V && tokenizer_.token_valid_with_pending(vid, utf8_state, np)) {
                    logits[vid] = std::max(logits[vid], -50.0f);
                }
            }
        }
    }

    // Compute clean pre-penalty log-partition so rollout confidence is not distorted by repeat penalty,
    // recording only modified (id, orig_logit) entries to avoid a V-sized heap allocation per token.
    float max_clean = *std::max_element(logits.begin(), logits.end());
    double clean_log_z = static_cast<double>(max_clean);
    std::vector<std::pair<uint32_t, float>> local_saved;
    auto& saved = saved_logits_buf ? *saved_logits_buf : local_saved;
    saved.clear();
    if (out_token_logp != nullptr) {
        double sum_exp_clean = 0.0;
        for (float lv : logits) {
            if (lv > -1e8f) sum_exp_clean += std::exp(static_cast<double>(lv - max_clean));
        }
        clean_log_z = static_cast<double>(max_clean) + std::log(sum_exp_clean + 1e-12);
    }
    auto save_before_edit = [&](uint32_t tid) {
        if (out_token_logp == nullptr) return;
        for (const auto& kv : saved) {
            if (kv.first == tid) return; // Keep first (cleanest) pre-penalty value
        }
        saved.emplace_back(tid, logits[tid]);
    };

    // 3. Frequency-aware repetition penalty: gently discourage first reuse of common words,
    //    and strongly penalize immediate repeats or repeated words (including 2+ char Turkish words).
    if (repeat_penalty > 1.0f && !generated.empty()) {
        std::vector<uint32_t> local_seen;
        auto& win = seen_buf ? *seen_buf : local_seen;
        const size_t win_start = generated.size() > 64 ? generated.size() - 64 : 0;
        const uint32_t last_tok = generated.back();
        win.assign(generated.begin() + static_cast<std::ptrdiff_t>(win_start), generated.end());
        std::sort(win.begin(), win.end());
        size_t idx = 0;
        while (idx < win.size()) {
            uint32_t prev_id = win[idx];
            size_t count = 1;
            while (idx + count < win.size() && win[idx + count] == prev_id) ++count;
            idx += count;
            if (prev_id >= V || tokenizer_.should_skip_repeat_penalty(prev_id)) continue;
            if (logits[prev_id] <= -1e8f) continue;
            const bool is_raw_byte = (prev_id >= BpeTokenizer::BYTE_OFFSET && prev_id < BpeTokenizer::BYTE_OFFSET + 256U);
            if (is_raw_byte && count == 1 && prev_id != last_tok) continue;
            float eff_pen = 1.0f;
            if (prev_id == last_tok || count >= 2) {
                eff_pen = std::min(1.85f, repeat_penalty + 0.14f * static_cast<float>(count > 1 ? count - 1 : 0));
            } else {
                eff_pen = 1.0f + (repeat_penalty - 1.0f) * 0.45f;
            }
            if (eff_pen > 1.0f) {
                save_before_edit(prev_id);
                if (logits[prev_id] > 0.0f) logits[prev_id] /= eff_pen;
                else logits[prev_id] *= eff_pen;
            }
        }
    }

    // 4. Word-boundary-safe ping-pong (A B A -> !B), 3-gram soft penalty, & 5-gram hard block
    if (generated.size() >= 3 && utf8_state == 0) {
        const size_t gn = generated.size();
        if (generated[gn - 3] == generated[gn - 1]) {
            uint32_t banned = generated[gn - 2];
            if (banned < V && banned >= BpeTokenizer::NUM_SPECIAL && tokenizer_.is_word_start(banned) && logits[banned] > -1e8f) {
                save_before_edit(banned);
                logits[banned] -= 1.8f;
            }
        }
    }
    if (generated.size() >= 2 && utf8_state == 0) {
        const uint32_t p1 = generated[generated.size() - 2];
        const uint32_t p2 = generated[generated.size() - 1];
        for (size_t i = 0; i + 2 < generated.size(); ++i) {
            if (generated[i] == p1 && generated[i + 1] == p2) {
                uint32_t banned = generated[i + 2];
                if (banned < V && banned >= BpeTokenizer::NUM_SPECIAL && tokenizer_.is_word_start(banned) && logits[banned] > -1e8f) {
                    save_before_edit(banned);
                    logits[banned] -= 1.5f;
                }
            }
        }
    }
    if (generated.size() >= 4 && utf8_state == 0) {
        const uint32_t a = generated[generated.size() - 4];
        const uint32_t b = generated[generated.size() - 3];
        const uint32_t c = generated[generated.size() - 2];
        const uint32_t d = generated[generated.size() - 1];
        for (size_t i = 0; i + 4 < generated.size(); ++i) {
            if (generated[i] == a && generated[i + 1] == b &&
                generated[i + 2] == c && generated[i + 3] == d) {
                uint32_t banned = generated[i + 4];
                if (banned < V && banned >= BpeTokenizer::NUM_SPECIAL && logits[banned] > -1e8f) {
                    save_before_edit(banned);
                    logits[banned] = -1e9f;
                }
            }
        }
    }

    uint32_t next_id = BpeTokenizer::TOK_EOS;
    if (temperature <= 0.01f) {
        next_id = static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    } else {
        std::vector<std::pair<float, uint32_t>> local_cand;
        auto& cand = cand_buf ? *cand_buf : local_cand;
        cand.clear();
        if (cand.capacity() < V) cand.reserve(V);
        const float inv_t = 1.0f / temperature;
        for (size_t v = 0; v < V; ++v) {
            if (logits[v] > -1e8f) {
                cand.emplace_back(logits[v] * inv_t, static_cast<uint32_t>(v));
            }
        }
        if (cand.empty()) return BpeTokenizer::TOK_EOS;
        size_t k = std::min<size_t>(top_k > 0 ? top_k : cand.size(), cand.size());
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);

        float max_l = cand[0].first;
        float sum_e = 0.0f;
        for (auto& c : cand) {
            c.first = std::exp(c.first - max_l);
            sum_e += c.first;
        }
        for (auto& c : cand) c.first /= (sum_e + 1e-12f);

        const float p_max = cand[0].first;
        const float min_thresh = p_max * std::max(0.0f, std::min(0.5f, min_p));

        float cum = 0.0f;
        size_t cut = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            if (i > 0 && cand[i].first < min_thresh) break;
            cum += cand[i].first;
            cut = i + 1;
            if (cum >= top_p) break;
        }
        cand.resize(std::max<size_t>(1, cut));

        float renorm = 0.0f;
        for (const auto& c : cand) renorm += c.first;
        double u01 = static_cast<double>(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
        float r = static_cast<float>(u01) * renorm;
        float acc = 0.0f;
        next_id = cand.back().second;
        for (const auto& c : cand) {
            acc += c.first;
            if (r <= acc) {
                next_id = c.second;
                break;
            }
        }
    }

    if (out_token_logp != nullptr) {
        float clean_lv = logits[next_id];
        for (const auto& kv : saved) {
            if (kv.first == next_id) { clean_lv = kv.second; break; }
        }
        *out_token_logp = static_cast<double>(clean_lv) - clean_log_z;
    }
    return next_id;
}

std::string LityxNeuralEngine::run_rollout_from_prefix(
    const KVCache& prefix_cache,
    const std::vector<float>& prefix_logits,
    uint32_t prefix_pos,
    KVCache& scratch_cache,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    float repeat_penalty,
    uint64_t seed_val,
    double& out_avg_logp,
    bool& out_clean_eos,
    const std::function<void(const std::string&)>& piece_cb,
    uint32_t* out_token_count
) {
    clone_kv_prefix(prefix_cache, prefix_pos, scratch_cache);
    std::vector<float> logits = prefix_logits;
    uint32_t pos = prefix_pos;

    std::vector<uint32_t> generated;
    generated.reserve(std::min<uint32_t>(max_new_tokens, 512));
    uint64_t rng_state = seed_val ? seed_val : 0x9E3779B97F4A7C15ULL;
    std::string response;
    std::string utf8_buf;
    int utf8_state = 0;
    double sum_logp = 0.0;
    out_clean_eos = false;
    const uint32_t limit = (pos < cfg_.max_seq_len) ? std::min<uint32_t>(max_new_tokens, cfg_.max_seq_len - pos) : 0U;

    for (uint32_t step = 0; step < limit; ++step) {
        double tok_lp = 0.0;
        uint32_t next_id = sample_next_token_utf8(
            logits, generated, utf8_state,
            temperature, top_k, top_p, default_decode_.min_p, repeat_penalty,
            rng_state, &tok_lp, &scratch_cache.sample_cand_buf, &scratch_cache.sample_seen_buf,
            &scratch_cache.sample_saved_logits_buf);

        if (next_id == BpeTokenizer::TOK_EOS || next_id == BpeTokenizer::TOK_USER) {
            out_clean_eos = true;
            break;
        }
        int next_state = 0;
        if (!tokenizer_.token_valid_with_pending(next_id, utf8_state, next_state)) {
            next_state = 0;
        }
        utf8_state = next_state;

        sum_logp += tok_lp;
        generated.push_back(next_id);

        std::string piece = tokenizer_.decode_token(next_id);
        response += piece;
        if (piece_cb && !piece.empty()) {
            utf8_buf += piece;
            if (utf8_state == 0) {
                std::string clean_piece = sanitize_utf8(utf8_buf);
                if (!clean_piece.empty()) piece_cb(clean_piece);
                utf8_buf.clear();
            }
        }
        if (step + 1 >= limit || pos >= cfg_.max_seq_len) break;
        forward_step_kv(next_id, pos++, scratch_cache, logits);
    }

    if (piece_cb && !utf8_buf.empty()) {
        std::string clean_tail = sanitize_utf8(utf8_buf);
        if (!clean_tail.empty()) piece_cb(clean_tail);
    }
    if (out_token_count) *out_token_count = static_cast<uint32_t>(generated.size());
    out_avg_logp = generated.empty() ? -10.0 : (sum_logp / static_cast<double>(generated.size()));
    return trim_str(sanitize_utf8(response));
}

std::string LityxNeuralEngine::generate(
    const std::string& prompt,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    float repeat_penalty,
    const std::function<void(const std::string&)>& on_piece
) {
    if (!weights_initialized_) return {};

    const size_t prompt_budget = compute_prompt_budget(cfg_.max_seq_len, max_new_tokens);
    auto prompt_ids = tokenizer_.encode_chat_prompt(prompt, system_prompt_);
    clamp_prompt_structured(prompt_ids, prompt_budget);

    const uint32_t kv_cap = std::min<uint32_t>(
        cfg_.max_seq_len,
        static_cast<uint32_t>(prompt_ids.size()) + max_new_tokens + 2U);

    KVCache cache;
    init_kv_cache(cache, kv_cap);
    std::vector<float> logits;
    forward_prefill_kv(prompt_ids, cache, logits);
    uint32_t pos = cache.cur_len;

    KVCache scratch;
    init_kv_cache(scratch, kv_cap);
    double avg_lp = -10.0;
    bool dummy_eos = false;
    uint32_t gen_cnt = 0;
    uint64_t seed = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::string out = run_rollout_from_prefix(
        cache, logits, pos, scratch,
        max_new_tokens, temperature, top_k, top_p, repeat_penalty,
        seed, avg_lp, dummy_eos, on_piece, &gen_cnt);
    last_generated_tokens_ = gen_cnt;
    last_confidence_ = (gen_cnt > 0 && std::isfinite(avg_lp))
        ? static_cast<float>(std::clamp(std::exp(std::max(-20.0, avg_lp)), 0.0, 1.0))
        : 0.0f;
    return out;
}

// Shared planned generation helper used by both generate_planned and generate_chat_planned
std::string LityxNeuralEngine::run_planned_generation(
    const std::vector<PlannedCandidate>& cand_prompts,
    const std::string& focus_text,
    const std::string& context_text,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    float repeat_penalty,
    const std::function<void(const std::string&)>& on_think,
    const std::function<void()>& on_stream_start,
    const std::function<void(const std::string&)>& on_piece,
    uint32_t max_rollouts
) {
    if (!weights_initialized_ || cand_prompts.empty()) return {};

    auto extract_words = [](const std::string& s) {
        std::vector<std::string> out;
        std::string low = fold_turkish_ascii(s);
        std::string cur;
        for (unsigned char c : low) {
            if (std::isalnum(c)) cur.push_back(static_cast<char>(c));
            else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        }
        if (!cur.empty()) out.push_back(cur);
        return out;
    };
    auto is_filler_tr = [](const std::string& w) {
        return w == "nedir" || w == "nasil" || w == "neden" || w == "ne" || w == "ise" ||
               w == "yarar" || w == "midir" || w == "mi" || w == "mu" || w == "bir" ||
               w == "tur" || w == "hangi" || w == "onemlidir" || w == "onemi" || w == "soyle" ||
               w == "hakkinda" || w == "kisaca" || w == "bana" || w == "lutfen" || w == "ve" ||
               w == "ile" || w == "bu" || w == "su" || w == "o" || w == "kadar" || w == "nelerdir";
    };

    const uint64_t base_seed = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const size_t prompt_budget = compute_prompt_budget(cfg_.max_seq_len, max_new_tokens);

    // Default to a single fast rollout with true token streaming; callers may explicitly request 2..4 rollouts.
    const uint32_t rollout_limit = (max_rollouts > 0) ? std::min<uint32_t>(max_rollouts, 4U) : 1U;
    std::vector<float> rollout_temps = {0.00f};
    if (rollout_limit > 1 && temperature > 0.03f) {
        rollout_temps.push_back(std::min(0.28f, std::max(0.08f, temperature)));
        if (rollout_limit >= 4) {
            rollout_temps.push_back(std::min(0.45f, std::max(0.20f, temperature * 1.35f)));
        }
    }

    // True streaming fast path whenever only 1 rollout is requested (zero multi-rollout buffering latency)
    const bool true_stream = (rollout_limit == 1 || (on_piece != nullptr && cand_prompts.size() == 1 && temperature <= 0.05f));
    if (true_stream) {
        std::vector<uint32_t> p_ids = cand_prompts[0].prompt_ids;
        clamp_prompt_structured(p_ids, prompt_budget);
        const uint32_t kv_cap = std::min<uint32_t>(
            cfg_.max_seq_len, static_cast<uint32_t>(p_ids.size()) + max_new_tokens + 2U);
        KVCache prefix_cache, scratch;
        init_kv_cache(prefix_cache, kv_cap);
        init_kv_cache(scratch, kv_cap);
        std::vector<float> p_logits;
        forward_prefill_kv(p_ids, prefix_cache, p_logits);
        uint32_t ppos = prefix_cache.cur_len;
        if (on_stream_start) on_stream_start();
        double avg_lp = -10.0;
        bool clean_eos = false;
        uint32_t gen_cnt = 0;
        std::string res = run_rollout_from_prefix(
            prefix_cache, p_logits, ppos, scratch,
            max_new_tokens, temperature, top_k, top_p, repeat_penalty,
            base_seed, avg_lp, clean_eos, on_piece, &gen_cnt);
        last_generated_tokens_ = gen_cnt;
        last_confidence_ = (gen_cnt > 0 && std::isfinite(avg_lp))
            ? static_cast<float>(std::clamp(std::exp(std::max(-20.0, avg_lp)), 0.0, 1.0))
            : 0.0f;
        return res;
    }

    if (on_think) on_think("Preparing prompt views (template-based decoding)...");

    const auto focus_words = extract_words(focus_text);
    const auto ctx_words = context_text.empty() ? std::vector<std::string>{} : extract_words(context_text);

    // Precompute maximum needed KV capacity and cache each prompt perspective's prefix KV ONCE.
    uint32_t max_kv_cap = 16;
    std::vector<std::vector<uint32_t>> clamped_prompts;
    clamped_prompts.reserve(cand_prompts.size());
    for (const auto& cp : cand_prompts) {
        std::vector<uint32_t> ids = cp.prompt_ids;
        clamp_prompt_structured(ids, prompt_budget);
        uint32_t need = std::min<uint32_t>(cfg_.max_seq_len, static_cast<uint32_t>(ids.size()) + max_new_tokens + 2U);
        if (need > max_kv_cap) max_kv_cap = need;
        clamped_prompts.push_back(std::move(ids));
    }

    std::vector<KVCache> cached_prefixes(clamped_prompts.size());
    std::vector<std::vector<float>> cached_logits(clamped_prompts.size());
    std::vector<uint32_t> cached_ppos(clamped_prompts.size(), 0);
    std::vector<uint8_t> cached_ready(clamped_prompts.size(), 0);
    KVCache rollout_scratch;
    init_kv_cache(rollout_scratch, max_kv_cap);
    SeqWorkspace ver_ws;

    auto ensure_prefix_cached = [&](size_t pi) {
        if (cached_ready[pi]) return;
        const auto& p_ids = clamped_prompts[pi];
        init_kv_cache(cached_prefixes[pi], max_kv_cap);
        forward_prefill_kv(p_ids, cached_prefixes[pi], cached_logits[pi]);
        cached_ppos[pi] = cached_prefixes[pi].cur_len;
        cached_ready[pi] = 1;
    };

    struct ScoredPlan {
        std::string text;
        double score = -1e9;
        uint32_t token_count = 0;
        double avg_logp = -10.0;
    };
    std::vector<ScoredPlan> plans;
    plans.reserve(rollout_limit);

    // Evaluate greedy (t=0) across ALL prompt candidates BEFORE spending budget on higher-temperature rollouts,
    // reusing cached prefix KV states across temperatures instead of recomputing prompt prefill every rollout.
    uint32_t rollouts_done = 0;
    for (size_t ti = 0; ti < rollout_temps.size() && rollouts_done < rollout_limit; ++ti) {
        for (size_t pi = 0; pi < clamped_prompts.size() && rollouts_done < rollout_limit; ++pi) {
            if (on_think && ti == 0 && pi == 1) on_think("Scoring candidate prompt rollouts...");
            ensure_prefix_cached(pi);
            const auto& p_ids = clamped_prompts[pi];
            ++rollouts_done;
            uint64_t seed_v = base_seed ^ (static_cast<uint64_t>(pi + 1) * 1315423911ULL) ^
                              (static_cast<uint64_t>(ti + 1) * 2654435761ULL);
            double avg_lp = -10.0;
            bool clean_eos = false;
            uint32_t gen_cnt = 0;
            std::string cand_text = run_rollout_from_prefix(
                cached_prefixes[pi], cached_logits[pi], cached_ppos[pi], rollout_scratch,
                max_new_tokens, rollout_temps[ti], top_k, top_p, repeat_penalty,
                seed_v, avg_lp, clean_eos, nullptr, &gen_cnt);
            if (cand_text.empty()) continue;

            auto r_toks = tokenizer_.encode(cand_text);
            std::vector<uint32_t> ver_seq = p_ids;
            size_t plen = ver_seq.size();
            ver_seq.insert(ver_seq.end(), r_toks.begin(), r_toks.end());
            ver_seq.push_back(BpeTokenizer::TOK_EOS);
            if (ver_seq.size() > cfg_.max_seq_len) ver_seq.resize(cfg_.max_seq_len);
            double ver_nll = (ver_seq.size() >= 3 && plen < ver_seq.size())
                ? eval_loss_seq(ver_seq, plen, ver_ws, 0.0f, false)
                : 5.0;

            auto resp_words = extract_words(cand_text);
            int topic_hits = 0;
            for (const auto& pw : focus_words) {
                if (pw.size() < 3 || is_filler_tr(pw)) continue;
                for (const auto& rw : resp_words) {
                    if (rw == pw || (rw.size() >= 4 && pw.size() >= 4 && (rw.rfind(pw, 0) == 0 || pw.rfind(rw, 0) == 0))) {
                        ++topic_hits;
                        break;
                    }
                }
            }
            int ctx_hits = 0;
            if (!ctx_words.empty()) {
                for (const auto& cw : ctx_words) {
                    if (cw.size() < 4 || is_filler_tr(cw)) continue;
                    for (const auto& rw : resp_words) {
                        if (rw == cw) { ++ctx_hits; break; }
                    }
                }
                ctx_hits = std::min(ctx_hits, 3);
            }

            // Anti-parrot & novelty scoring
            int overlap_cnt = 0;
            int novel_cnt = 0;
            std::vector<std::string> uniq_resp = resp_words;
            std::sort(uniq_resp.begin(), uniq_resp.end());
            uniq_resp.erase(std::unique(uniq_resp.begin(), uniq_resp.end()), uniq_resp.end());
            for (const auto& rw : resp_words) {
                bool in_prompt = std::find(focus_words.begin(), focus_words.end(), rw) != focus_words.end();
                if (in_prompt) ++overlap_cnt;
                else if (rw.size() >= 3) ++novel_cnt;
            }
            double overlap_ratio = resp_words.empty() ? 1.0 : (static_cast<double>(overlap_cnt) / static_cast<double>(resp_words.size()));
            double parrot_pen = (overlap_ratio > 0.65) ? ((overlap_ratio - 0.65) * 3.0) : 0.0;
            double diversity = resp_words.empty() ? 0.0 : (static_cast<double>(uniq_resp.size()) / static_cast<double>(resp_words.size()));
            double novel_bonus = std::min(0.24, static_cast<double>(novel_cnt) * 0.04);

            int rep_count = 0;
            for (size_t wi = 1; wi < resp_words.size(); ++wi) {
                if (resp_words[wi] == resp_words[wi - 1]) ++rep_count;
            }

            // Ending check accepts sentence punctuation AND valid code/numeric endings
            unsigned char last_ch = cand_text.empty() ? 0 : static_cast<unsigned char>(cand_text.back());
            const bool valid_ending = (last_ch == '.' || last_ch == '!' || last_ch == '?' ||
                                       std::isdigit(last_ch) || last_ch == ')' || last_ch == '}' ||
                                       last_ch == ']' || last_ch == ';' || last_ch == '`' || last_ch == '%');
            double punct_bonus = valid_ending ? 0.16 : -0.06;

            // Fluency sanity check (penalizes broken word-salad outputs)
            int vowel_cnt = 0, letter_cnt = 0, max_cons_run = 0, cur_cons_run = 0;
            std::string folded_c = fold_turkish_ascii(cand_text);
            for (unsigned char ch : folded_c) {
                if (std::isalpha(ch)) {
                    ++letter_cnt;
                    bool is_v = (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u');
                    if (is_v) { ++vowel_cnt; cur_cons_run = 0; }
                    else { ++cur_cons_run; if (cur_cons_run > max_cons_run) max_cons_run = cur_cons_run; }
                } else {
                    cur_cons_run = 0;
                }
            }
            double v_ratio = letter_cnt > 0 ? (static_cast<double>(vowel_cnt) / static_cast<double>(letter_cnt)) : 0.0;
            double gib_pen = 0.0;
            if (letter_cnt >= 10 && (v_ratio < 0.18 || v_ratio > 0.72)) gib_pen += 0.65;
            if (max_cons_run >= 6) gib_pen += 0.45;

            double clen = static_cast<double>(cand_text.size());
            double len_score = (clen < 6.0) ? -0.35 : (clen <= 320.0 ? std::min(0.40, clen / 90.0) : std::max(-0.25, 0.40 - (clen - 320.0) / 500.0));
            double mt_bonus = (cand_prompts[pi].is_multiturn && topic_hits > 0) ? 0.14 : 0.0;
            // Mildly penalize long rambling off-topic answers when the prompt has content words
            int content_prompt_words = 0;
            for (const auto& pw : focus_words) {
                if (pw.size() >= 3 && !is_filler_tr(pw)) ++content_prompt_words;
            }
            double offtopic_pen = (content_prompt_words > 0 && topic_hits == 0 && clen > 80.0) ? 0.18 : 0.0;

            double score = (avg_lp * 1.25) - (ver_nll * 0.75) + (clean_eos ? 0.55 : -0.40) +
                           (std::min(topic_hits, 4) * 0.40) + (ctx_hits * 0.12) + novel_bonus +
                           (diversity * 0.30) + len_score + punct_bonus + mt_bonus -
                           gib_pen - parrot_pen - offtopic_pen - (rep_count * 0.70) -
                           (pi == 0 ? 0.0 : 0.05 * static_cast<double>(pi));
            plans.push_back({std::move(cand_text), score, gen_cnt, avg_lp});
        }
    }

    if (on_think) on_think("Selecting highest-scoring candidate rollout...");
    std::string chosen;
    uint32_t chosen_toks = 0;
    double chosen_lp = -10.0;
    if (!plans.empty()) {
        auto best_it = std::max_element(plans.begin(), plans.end(), [](const ScoredPlan& a, const ScoredPlan& b) {
            return a.score < b.score;
        });
        chosen = best_it->text;
        chosen_toks = best_it->token_count;
        chosen_lp = best_it->avg_logp;
    } else {
        // Fallback single rollout reusing cached primary prompt prefix
        ensure_prefix_cached(0);
        bool dummy_eos = false;
        chosen = run_rollout_from_prefix(
            cached_prefixes[0], cached_logits[0], cached_ppos[0], rollout_scratch,
            max_new_tokens, rollout_temps.front(), top_k, top_p, repeat_penalty,
            base_seed, chosen_lp, dummy_eos, nullptr, &chosen_toks);
    }

    last_generated_tokens_ = chosen_toks;
    last_confidence_ = (chosen_toks > 0 && std::isfinite(chosen_lp))
        ? static_cast<float>(std::clamp(std::exp(std::max(-20.0, chosen_lp)), 0.0, 1.0))
        : 0.0f;

    if (on_stream_start) on_stream_start();
    stream_text_utf8_pieces(chosen, on_piece);
    return chosen;
}

std::string LityxNeuralEngine::generate_planned(
    const std::string& prompt,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    float repeat_penalty,
    const std::function<void(const std::string&)>& on_think,
    const std::function<void()>& on_stream_start,
    const std::function<void(const std::string&)>& on_piece,
    uint32_t max_rollouts
) {
    if (!weights_initialized_) return {};

    auto strip_p = [](std::string s) {
        s = trim_str(s);
        while (!s.empty() && (s.back() == '?' || s.back() == '!' || s.back() == '.')) s.pop_back();
        return trim_str(s);
    };

    // Preserve authentic Turkish characters and question semantics:
    // never ASCII-fold or strip question words at inference time.
    std::vector<PlannedCandidate> cands;
    const size_t max_cands = (max_rollouts >= 4) ? 4U : 2U;
    auto add_persp = [&](const std::string& text) {
        if (cands.size() >= max_cands) return;
        std::string c = trim_str(text);
        if (c.empty()) return;
        auto ids = tokenizer_.encode_chat_prompt(c, system_prompt_);
        if (ids.empty()) return;
        for (const auto& ex : cands) if (ex.prompt_ids == ids) return;
        cands.push_back({std::move(ids), false});
    };
    add_persp(prompt);
    std::string trimmed_low = strip_p(to_lower_utf8(prompt));
    if (!trimmed_low.empty() && trimmed_low != prompt) add_persp(trimmed_low);
    if (cands.empty()) {
        cands.push_back({tokenizer_.encode_chat_prompt(prompt, system_prompt_), false});
    }

    return run_planned_generation(
        cands, prompt, "", max_new_tokens, temperature, top_k, top_p, repeat_penalty,
        on_think, on_stream_start, on_piece, max_rollouts);
}

std::string LityxNeuralEngine::generate_chat_planned(
    const std::vector<ChatTurn>& history,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    float repeat_penalty,
    const std::function<void(const std::string&)>& on_think,
    const std::function<void()>& on_stream_start,
    const std::function<void(const std::string&)>& on_piece,
    uint32_t max_rollouts
) {
    if (!weights_initialized_ || history.empty()) return {};

    // Respect actual message roles: never misclassify a trailing assistant/system turn as user input.
    std::string last_user;
    for (size_t i = history.size(); i-- > 0;) {
        std::string r = to_lower_ascii(history[i].role);
        if (r == "user" || r == "human" || r == "kullanici") {
            last_user = trim_str(history[i].content);
            if (!last_user.empty()) break;
        }
    }
    if (last_user.empty()) {
        std::string back_role = to_lower_ascii(history.back().role);
        if (back_role != "assistant" && back_role != "bot" && back_role != "ai" && back_role != "system") {
            last_user = trim_str(history.back().content);
        }
    }
    if (last_user.empty()) return {};
    if (history.size() <= 1) {
        return generate_planned(last_user, max_new_tokens, temperature, top_k, top_p, repeat_penalty,
                                on_think, on_stream_start, on_piece, max_rollouts);
    }

    const uint32_t ctx_budget = static_cast<uint32_t>(compute_prompt_budget(cfg_.max_seq_len, max_new_tokens));
    std::vector<PlannedCandidate> cand_prompts;
    auto add_prompt_ids = [&](std::vector<uint32_t> ids, bool is_mt) {
        if (ids.empty() || cand_prompts.size() >= 2) return;
        for (const auto& ex : cand_prompts) {
            if (ex.prompt_ids == ids) return;
        }
        cand_prompts.push_back({std::move(ids), is_mt});
    };

    add_prompt_ids(tokenizer_.encode_conversation_prompt(history, ctx_budget, system_prompt_), true);
    add_prompt_ids(tokenizer_.encode_chat_prompt(last_user, system_prompt_), false);

    std::string ctx_text;
    for (const auto& t : history) {
        if (!ctx_text.empty()) ctx_text.push_back(' ');
        ctx_text += t.content;
    }

    return run_planned_generation(
        cand_prompts, last_user, ctx_text, max_new_tokens, temperature, top_k, top_p, repeat_penalty,
        on_think, on_stream_start, on_piece, max_rollouts);
}

std::string LityxNeuralEngine::describe() const {
    const char* pstr = (precision_ == ModelPrecision::F16) ? "f16" :
                       ((precision_ == ModelPrecision::Q8_0) ? "q8_0" : "f32");
    std::ostringstream oss;
    oss << "LityxModel{name=\"" << name_ << "\", preset=\"" << preset_
        << "\", format=\"lai-v" << format_version_
        << "\", precision=\"" << pstr
        << "\", layers=" << cfg_.n_layers << ", d_model=" << cfg_.d_model
        << ", heads=" << cfg_.n_heads << ", vocab=" << cfg_.vocab_size
        << ", params=" << compute_param_count()
        << ", epochs=" << metrics_.epochs_trained
        << ", " << (metrics_.has_heldout_val ? "gen_loss=" : "fit_loss=")
        << std::fixed << std::setprecision(4) << metrics_.final_loss << "}";
    return oss.str();
}

// ============================================================================
// Interactive Terminal Chat REPL (`lx runai model.lai`) & Worker Mode
// ============================================================================
int run_interactive_chat(const std::string& lai_path, const std::string& single_prompt) {
    CoutStateGuard cout_guard(std::cout);
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    std::error_code ec;
    if (!std::filesystem::exists(lai_path, ec)) {
        std::cerr << "error: model file not found: " << lai_path << "\n";
        return 1;
    }

    LityxNeuralEngine engine("local", "auto");
    std::string load_err;
    if (!engine.load_lai(lai_path, &load_err)) {
        std::cerr << "error: failed to load valid .lai model from '" << lai_path << "': " << load_err << "\n";
        return 1;
    }

    float temp = engine.default_decode().temperature;
    uint32_t top_k = engine.default_decode().top_k;
    float top_p = engine.default_decode().top_p;
    float repeat_pen = engine.default_decode().repeat_penalty;
    uint32_t max_tok = 128U;

    // One-shot mode (`lx runai model.lai --ask "soru"`): load once, answer, exit cleanly
    if (!trim_str(single_prompt).empty()) {
        std::string reply = engine.generate_planned(
            trim_str(single_prompt), max_tok, temp, top_k, top_p, repeat_pen,
            nullptr, nullptr,
            [](const std::string& piece) {
                std::cout << piece << std::flush;
            });
        if (reply.empty()) std::cout << "(empty response)";
        std::cout << "\n" << std::flush;
        return 0;
    }

    uint64_t fsize = std::filesystem::file_size(lai_path, ec);
    HardwareProfile hp = LityxNeuralEngine::probe_hardware(lai_path);
    std::string mode = "auto"; // auto | single | multi (auto avoids OOD turn-bleeding on Q/A models)
    std::vector<std::pair<std::string, std::string>> history;
    std::vector<ChatTurn> chat_turns;

    std::cout << "=================================================================\n";
    std::cout << " Lityx Local AI Chat (`lx runai` / `lx chat`)\n";
    std::cout << "=================================================================\n";
    std::cout << " Model   : " << engine.name() << " (" << lai_path << ", " << format_bytes(fsize) << ")\n";
    std::cout << " Spec    : " << engine.config().n_layers << "L | d=" << engine.config().d_model
              << " | heads=" << engine.config().n_heads << " | vocab=" << engine.config().vocab_size
              << " | params=" << engine.metrics().total_params << "\n";
    std::cout << " Device  : " << hp.cpu_brand << " (" << hp.cpu_physical_cores << "C / "
              << hp.cpu_threads << "T"
              << (hp.cpu_ghz > 0.1 ? ([&]() { std::ostringstream gs; gs << " @ " << std::fixed << std::setprecision(2) << hp.cpu_ghz << " GHz"; return gs.str(); }()) : "")
              << ") | " << hp.storage_type << (hp.gpu_detected ? (" | GPU: " + hp.gpu_name) : "") << "\n";
    std::cout << " Mode    : " << mode << " (single-turn safe default; switch with /mode multi)\n";
    std::cout << " Commands: /info, /history, /clear, /mode <auto|single|multi>, /temp <v>,\n";
    std::cout << "           /topk <v>, /repeat <v>, /maxtok <v>, /help, exit\n";
    std::cout << "-----------------------------------------------------------------\n" << std::flush;

    std::string line;
    while (true) {
        std::cout << "\nYou> " << std::flush;
        if (!read_utf8_console_line(line)) {
            if (std::cin.eof()) {
                std::cout << "\n" << std::flush;
                break;
            }
            std::cin.clear();
            continue;
        }
        std::string prompt = trim_str(line);
        if (prompt.empty()) continue;

        std::string lower = to_lower_ascii(prompt);
        if (lower == "exit" || lower == "quit" || lower == "/exit" || lower == "/quit") {
            std::cout << "Lityx AI session ended.\n" << std::flush;
            break;
        }
        if (lower == "/help") {
            std::cout << "  /info                       Show loaded .lai architecture & training metrics\n"
                      << "  /history                    Show conversation history from this session\n"
                      << "  /clear                      Clear session history & model context\n"
                      << "  /mode <auto|single|multi>   Turn context mode (current: " << mode << ")\n"
                      << "  /temp <val>                 Set sampling temperature (current: " << temp << ")\n"
                      << "  /topk <val>                 Set top-k sampling limit (current: " << top_k << ")\n"
                      << "  /repeat <val>               Set repeat penalty (current: " << repeat_pen << ")\n"
                      << "  /maxtok <val>               Set max output tokens (current: " << max_tok << ")\n"
                      << "  exit                        Exit local chat\n" << std::flush;
            continue;
        }
        if (lower == "/info") {
            std::cout << "  " << engine.describe() << "\n" << std::flush;
            continue;
        }
        if (lower == "/clear") {
            history.clear();
            chat_turns.clear();
            std::cout << "  Session history and model context cleared.\n" << std::flush;
            continue;
        }
        if (lower == "/history") {
            if (history.empty()) {
                std::cout << "  (no messages yet)\n";
            } else {
                for (size_t i = 0; i < history.size(); ++i) {
                    std::cout << "  [" << (i + 1) << "] You: " << history[i].first << "\n";
                    std::cout << "      AI : " << history[i].second << "\n";
                }
            }
            std::cout.flush();
            continue;
        }
        if (lower.rfind("/mode ", 0) == 0) {
            std::string mval = to_lower_ascii(trim_str(prompt.substr(6)));
            if (mval == "auto" || mval == "single" || mval == "multi") {
                mode = mval;
                std::cout << "  mode = " << mode << "\n" << std::flush;
            } else {
                std::cout << "  usage: /mode auto|single|multi\n" << std::flush;
            }
            continue;
        }
        if (lower.rfind("/temp ", 0) == 0) {
            const char* endp = nullptr;
            float parsed = lx_locale::parse_float_c(prompt.substr(6).c_str(), &endp);
            if (endp != prompt.substr(6).c_str() && std::isfinite(parsed)) {
                temp = std::max(0.0f, std::min(2.0f, parsed));
            }
            std::cout << "  temperature = " << temp << "\n" << std::flush;
            continue;
        }
        if (lower.rfind("/repeat ", 0) == 0) {
            const char* endp = nullptr;
            float parsed = lx_locale::parse_float_c(prompt.substr(8).c_str(), &endp);
            if (endp != prompt.substr(8).c_str() && std::isfinite(parsed)) {
                repeat_pen = std::max(1.0f, std::min(2.0f, parsed));
            }
            std::cout << "  repeat_penalty = " << repeat_pen << "\n" << std::flush;
            continue;
        }
        if (lower.rfind("/maxtok ", 0) == 0) {
            long mt = std::strtol(prompt.substr(8).c_str(), nullptr, 10);
            if (mt > 0) {
                max_tok = static_cast<uint32_t>(std::max<long>(8, std::min<long>(mt, engine.config().max_seq_len)));
            }
            std::cout << "  max_tokens = " << max_tok << "\n" << std::flush;
            continue;
        }
        if (lower.rfind("/topk ", 0) == 0) {
            long tk = std::strtol(prompt.substr(6).c_str(), nullptr, 10);
            top_k = static_cast<uint32_t>(std::max<long>(1, std::min<long>(tk, engine.config().vocab_size)));
            std::cout << "  top_k = " << top_k << "\n" << std::flush;
            continue;
        }

        const bool use_multi = (mode == "multi") && !chat_turns.empty();
        std::cout << "AI> " << std::flush;
        std::string reply;
        if (use_multi) {
            chat_turns.push_back({"user", prompt});
            reply = engine.generate_chat_planned(
                chat_turns, max_tok, temp, top_k, top_p, repeat_pen,
                nullptr, nullptr,
                [](const std::string& piece) {
                    std::cout << piece << std::flush;
                });
            chat_turns.push_back({"assistant", reply});
        } else {
            reply = engine.generate_planned(
                prompt, max_tok, temp, top_k, top_p, repeat_pen,
                nullptr, nullptr,
                [](const std::string& piece) {
                    std::cout << piece << std::flush;
                });
            chat_turns.clear();
            chat_turns.push_back({"user", prompt});
            chat_turns.push_back({"assistant", reply});
        }
        std::cout << "\n" << std::flush;
        history.emplace_back(prompt, reply);
    }

    return 0;
}

struct WorkerDecodeArgs {
    std::string payload_b64;
    float temp = 0.05f;
    uint32_t top_k = 16;
    uint32_t max_tok = 128;
    float top_p = 0.90f;
    float repeat_penalty = 1.12f;
};

static WorkerDecodeArgs parse_worker_args(const std::string& line, size_t prefix_len,
                                          const DecodeConfig& defaults, uint32_t max_seq_len) {
    WorkerDecodeArgs args;
    args.temp = std::isfinite(defaults.temperature) ? std::max(0.0f, std::min(2.0f, defaults.temperature)) : 0.05f;
    args.top_k = std::max<uint32_t>(1, defaults.top_k);
    args.max_tok = std::max<uint32_t>(1, std::min<uint32_t>(128, max_seq_len));
    args.top_p = std::isfinite(defaults.top_p) ? std::max(0.05f, std::min(1.0f, defaults.top_p)) : 0.90f;
    args.repeat_penalty = std::isfinite(defaults.repeat_penalty) ? std::max(1.0f, std::min(2.0f, defaults.repeat_penalty)) : 1.12f;

    std::vector<std::string> fields;
    size_t pos = prefix_len;
    while (pos <= line.size()) {
        size_t tab = line.find('\t', pos);
        if (tab == std::string::npos) {
            fields.push_back(line.substr(pos));
            break;
        }
        fields.push_back(line.substr(pos, tab - pos));
        pos = tab + 1;
    }
    if (!fields.empty()) args.payload_b64 = std::move(fields[0]);
    if (fields.size() >= 2 && !fields[1].empty()) {
        float t = lx_locale::parse_float_c(fields[1].c_str(), nullptr);
        if (std::isfinite(t)) args.temp = std::max(0.0f, std::min(2.0f, t));
    }
    if (fields.size() >= 3 && !fields[2].empty()) {
        long tk = std::strtol(fields[2].c_str(), nullptr, 10);
        args.top_k = static_cast<uint32_t>(std::max<long>(1, std::min<long>(tk, 65536)));
    }
    if (fields.size() >= 4 && !fields[3].empty()) {
        long mt = std::strtol(fields[3].c_str(), nullptr, 10);
        args.max_tok = static_cast<uint32_t>(std::max<long>(1, std::min<long>(mt, max_seq_len)));
    }
    if (fields.size() >= 5 && !fields[4].empty()) {
        float tp = lx_locale::parse_float_c(fields[4].c_str(), nullptr);
        if (std::isfinite(tp)) args.top_p = std::max(0.05f, std::min(1.0f, tp));
    }
    if (fields.size() >= 6 && !fields[5].empty()) {
        float rp = lx_locale::parse_float_c(fields[5].c_str(), nullptr);
        if (std::isfinite(rp)) args.repeat_penalty = std::max(1.0f, std::min(2.0f, rp));
    }
    return args;
}

int run_worker_loop(const std::string& lai_path) {
    CoutStateGuard cout_guard(std::cout);
    LityxNeuralEngine engine("local", "auto");
    std::string load_err;
    if (!engine.load_lai(lai_path, &load_err)) {
        std::cout << "ERR\t" << base64_encode(load_err.empty() ? "failed to load .lai" : load_err) << "\n" << std::flush;
        return 1;
    }

    const char* pstr = (engine.precision() == ModelPrecision::F16) ? "f16" :
                       ((engine.precision() == ModelPrecision::Q8_0) ? "q8" : "f32");
    std::cout << "READY\t" << engine.name()
              << "\t" << engine.config().n_layers
              << "\t" << engine.config().d_model
              << "\t" << engine.config().n_heads
              << "\t" << engine.config().vocab_size
              << "\t" << engine.metrics().total_params
              << "\t" << engine.file_format_version()
              << "\t" << pstr
              << "\t" << std::fixed << std::setprecision(4) << engine.metrics().final_loss
              << "\t" << engine.metrics().epochs_trained
              << "\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT") break;
        try {
            if (line == "INFO") {
                std::cout << "OK\t" << base64_encode(engine.describe()) << "\n" << std::flush;
                continue;
            }
            if (line.rfind("ASK\t", 0) == 0) {
                auto a = parse_worker_args(line, 4, engine.default_decode(), engine.config().max_seq_len);
                std::string prompt = base64_decode(a.payload_b64);
                std::string reply = engine.generate(prompt, a.max_tok, a.temp, a.top_k, a.top_p, a.repeat_penalty);
                std::cout << "OK\t" << base64_encode(reply) << "\n" << std::flush;
                continue;
            }
            if (line.rfind("STREAM_PLAN\t", 0) == 0) {
                auto a = parse_worker_args(line, 12, engine.default_decode(), engine.config().max_seq_len);
                std::string prompt = base64_decode(a.payload_b64);
                auto t0 = std::chrono::steady_clock::now();
                engine.generate_planned(
                    prompt, a.max_tok, a.temp, a.top_k, a.top_p, a.repeat_penalty,
                    [](const std::string& phase) {
                        std::cout << "THINK\t" << base64_encode(phase) << "\n" << std::flush;
                    },
                    []() {
                        std::cout << "STREAM_START\n" << std::flush;
                    },
                    [](const std::string& piece) {
                        std::cout << "TOK\t" << base64_encode(piece) << "\n" << std::flush;
                    }
                );
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                std::cout << "DONE\t" << ms << "\n" << std::flush;
                continue;
            }
            if (line.rfind("STREAM_CHAT\t", 0) == 0) {
                auto a = parse_worker_args(line, 12, engine.default_decode(), engine.config().max_seq_len);
                std::string json_raw = base64_decode(a.payload_b64);
                std::vector<ChatTurn> turns;
                std::string latest_prompt;
                JsonVal root;
                std::string jerr;
                JsonParser parser(json_raw);
                if (parser.parse(root, jerr) && root.kind == JsonVal::Kind::Object) {
                    latest_prompt = trim_str(root.get_str("prompt"));
                    if (const JsonVal* arr = root.get("history")) {
                        if (arr->kind == JsonVal::Kind::Array) {
                            for (const auto& item : arr->arr_val) {
                                if (item.kind != JsonVal::Kind::Object) continue;
                                std::string role = item.get_str("role");
                                std::string content = trim_str(item.get_str("content"));
                                if (!content.empty()) turns.push_back({role.empty() ? "user" : role, std::move(content)});
                            }
                        }
                    }
                } else {
                    latest_prompt = trim_str(json_raw);
                }
                if (!latest_prompt.empty()) {
                    if (turns.empty() || to_lower_ascii(turns.back().role) != "user" || turns.back().content != latest_prompt) {
                        turns.push_back({"user", latest_prompt});
                    }
                }
                auto t0 = std::chrono::steady_clock::now();
                engine.generate_chat_planned(
                    turns, a.max_tok, a.temp, a.top_k, a.top_p, a.repeat_penalty,
                    [](const std::string& phase) {
                        std::cout << "THINK\t" << base64_encode(phase) << "\n" << std::flush;
                    },
                    []() {
                        std::cout << "STREAM_START\n" << std::flush;
                    },
                    [](const std::string& piece) {
                        std::cout << "TOK\t" << base64_encode(piece) << "\n" << std::flush;
                    }
                );
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                std::cout << "DONE\t" << ms << "\n" << std::flush;
                continue;
            }
            std::cout << "ERR\t" << base64_encode("unknown worker command") << "\n" << std::flush;
        } catch (const std::exception& e) {
            std::cout << "ERR\t" << base64_encode(std::string("worker error: ") + e.what()) << "\n" << std::flush;
        }
    }
    return 0;
}

} // namespace lityx::ai

// ============================================================================
// C ABI Exports for LLVM Compiled Lityx Programs (`std.ai`)
// ============================================================================
extern "C" {

static lityx::ai::ModelPrecision parse_precision_str(const std::string& p) {
    if (p == "f16" || p == "fp16") return lityx::ai::ModelPrecision::F16;
    if (p == "q8" || p == "q8_0" || p == "int8") return lityx::ai::ModelPrecision::Q8_0;
    return lityx::ai::ModelPrecision::F32;
}

uint64_t lityx_rt_ai_create(const uint8_t* name_ptr, size_t name_len) {
    return lityx_rt_ai_create_sized(name_ptr, name_len, nullptr, 0);
}

uint64_t lityx_rt_ai_create_sized(
    const uint8_t* name_ptr,
    size_t name_len,
    const uint8_t* preset_ptr,
    size_t preset_len
) {
    try {
        std::string name = lityx::ai::c_bytes_to_str(name_ptr, name_len);
        std::string preset = lityx::ai::c_bytes_to_str(preset_ptr, preset_len);
        auto eng = std::make_shared<lityx::ai::ManagedEngine>(
            std::make_shared<lityx::ai::LityxNeuralEngine>(std::move(name), std::move(preset)));
        std::lock_guard<std::mutex> lock(lityx::ai::g_ai_registry_mu);
        uint64_t id = lityx::ai::g_next_ai_id++;
        lityx::ai::g_ai_models[id] = std::move(eng);
        return id;
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return 0;
    } catch (...) {
        return 0;
    }
}

void lityx_rt_ai_set_epochs(uint64_t id, int64_t epochs) {
    try {
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return;
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_epochs(epochs);
    } catch (...) {}
}

void lityx_rt_ai_set_precision(uint64_t id, const uint8_t* prec_ptr, size_t prec_len) {
    try {
        std::string p = lityx::ai::to_lower_ascii(lityx::ai::c_bytes_to_str(prec_ptr, prec_len));
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return;
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_precision(parse_precision_str(p));
    } catch (...) {}
}

void lityx_rt_ai_set_system(uint64_t id, const uint8_t* sys_ptr, size_t sys_len) {
    try {
        std::string sys = lityx::ai::c_bytes_to_str(sys_ptr, sys_len);
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return;
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_system_prompt(sys);
    } catch (...) {}
}

bool lityx_rt_ai_train(
    uint64_t id,
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
) {
    try {
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return false;
        std::string ds = lityx::ai::c_bytes_to_str(dataset_ptr, dataset_len);
        std::string out = lityx::ai::c_bytes_to_str(out_lai_ptr, out_lai_len);
        std::lock_guard<std::mutex> lk(m->mu);
        return m->engine->train_on_dataset(ds, out);
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return false;
    } catch (...) {
        return false;
    }
}

bool lityx_rt_ai_train_file(
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
) {
    try {
        std::string ds = lityx::ai::c_bytes_to_str(dataset_ptr, dataset_len);
        std::string out = lityx::ai::c_bytes_to_str(out_lai_ptr, out_lai_len);
        lityx::ai::LityxNeuralEngine engine("lityx-auto", "auto");
        return engine.train_on_dataset(ds, out);
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return false;
    } catch (...) {
        return false;
    }
}

uint64_t lityx_rt_ai_load(const uint8_t* lai_ptr, size_t lai_len) {
    try {
        std::string path = lityx::ai::c_bytes_to_str(lai_ptr, lai_len);
        auto engine = std::make_shared<lityx::ai::LityxNeuralEngine>("loaded", "auto");
        if (!engine->load_lai(path)) {
            return 0;
        }
        auto managed = std::make_shared<lityx::ai::ManagedEngine>(std::move(engine));
        std::lock_guard<std::mutex> lock(lityx::ai::g_ai_registry_mu);
        uint64_t id = lityx::ai::g_next_ai_id++;
        lityx::ai::g_ai_models[id] = std::move(managed);
        return id;
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return 0;
    } catch (...) {
        return 0;
    }
}

LityxStrSlice lityx_rt_ai_ask(uint64_t id, const uint8_t* prompt_ptr, size_t prompt_len) {
    return lityx_rt_ai_ask_opts(id, prompt_ptr, prompt_len, 128, -1.0);
}

LityxStrSlice lityx_rt_ai_ask_opts(
    uint64_t id,
    const uint8_t* prompt_ptr,
    size_t prompt_len,
    int64_t max_tokens,
    double temperature
) {
    try {
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return lityx::ai::make_c_slice("");
        std::string prompt = lityx::ai::c_bytes_to_str(prompt_ptr, prompt_len);
        uint32_t mt = (max_tokens > 0) ? static_cast<uint32_t>(std::min<int64_t>(max_tokens, 65536)) : 128U;
        std::lock_guard<std::mutex> lk(m->mu);
        const auto& dc = m->engine->default_decode();
        float temp = (std::isfinite(temperature) && temperature >= 0.0)
            ? static_cast<float>(std::min(2.0, temperature))
            : dc.temperature;
        return lityx::ai::make_c_slice(m->engine->generate(prompt, mt, temp, dc.top_k, dc.top_p, dc.repeat_penalty));
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return lityx::ai::make_c_slice("");
    } catch (...) {
        return lityx::ai::make_c_slice("");
    }
}

LityxStrSlice lityx_rt_ai_info(uint64_t id) {
    try {
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return lityx::ai::make_c_slice("");
        std::lock_guard<std::mutex> lk(m->mu);
        return lityx::ai::make_c_slice(m->engine->describe());
    } catch (...) {
        return lityx::ai::make_c_slice("");
    }
}

void lityx_rt_ai_destroy(uint64_t id) {
    try {
        lityx::ai::ManagedEnginePtr victim;
        {
            std::lock_guard<std::mutex> lock(lityx::ai::g_ai_registry_mu);
            auto it = lityx::ai::g_ai_models.find(id);
            if (it != lityx::ai::g_ai_models.end()) {
                victim = std::move(it->second);
                lityx::ai::g_ai_models.erase(it);
            }
        }
        // Destruction happens outside the registry lock
    } catch (...) {}
}

int32_t lityx_rt_ai_runai_repl(const uint8_t* lai_ptr, size_t lai_len) {
    try {
        return lityx::ai::run_interactive_chat(lityx::ai::c_bytes_to_str(lai_ptr, lai_len));
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return 1;
    } catch (...) {
        return 1;
    }
}

bool lityx_rt_ai_enable_pack(uint64_t id, const uint8_t* pack_ptr, size_t pack_len, bool deep) {
    try {
        auto m = lityx::ai::find_managed_engine(id);
        if (!m) return false;
        std::string pack = lityx::ai::c_bytes_to_str(pack_ptr, pack_len);
        std::lock_guard<std::mutex> lk(m->mu);
        return m->engine->enable_knowledge_pack(pack, deep);
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return false;
    } catch (...) {
        return false;
    }
}

void lityx_rt_ai_trainer_reset() {
    try {
        std::lock_guard<std::mutex> lock(lityx::ai::g_default_trainer_mu);
        lityx::ai::g_default_trainer = std::make_shared<lityx::ai::ManagedEngine>(
            std::make_shared<lityx::ai::LityxNeuralEngine>("lityx-trainer", "auto"));
    } catch (...) {}
}

bool lityx_rt_ai_trainer_enable(const uint8_t* pack_ptr, size_t pack_len, bool deep) {
    try {
        std::string pack = lityx::ai::c_bytes_to_str(pack_ptr, pack_len);
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        return m->engine->enable_knowledge_pack(pack, deep);
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return false;
    } catch (...) {
        return false;
    }
}

void lityx_rt_ai_trainer_set_name(const uint8_t* name_ptr, size_t name_len) {
    try {
        std::string n = lityx::ai::c_bytes_to_str(name_ptr, name_len);
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        auto cur = m->engine;
        auto prev_packs = cur->enabled_packs();
        auto prev_prec = cur->precision();
        auto prev_sys = cur->system_prompt();
        auto prev_preset = cur->preset();
        auto prev_epochs = cur->epochs();
        auto next = std::make_shared<lityx::ai::LityxNeuralEngine>(n, prev_preset);
        next->set_precision(prev_prec);
        next->set_epochs(prev_epochs);
        if (!prev_sys.empty()) next->set_system_prompt(prev_sys);
        for (const auto& p : prev_packs) next->enable_knowledge_pack(p.name, p.deep);
        std::lock_guard<std::mutex> gl(lityx::ai::g_default_trainer_mu);
        lityx::ai::g_default_trainer = std::make_shared<lityx::ai::ManagedEngine>(std::move(next));
    } catch (...) {}
}

void lityx_rt_ai_trainer_set_preset(const uint8_t* preset_ptr, size_t preset_len) {
    try {
        std::string pr = lityx::ai::c_bytes_to_str(preset_ptr, preset_len);
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_preset(pr);
    } catch (...) {}
}

void lityx_rt_ai_trainer_set_epochs(int64_t epochs) {
    try {
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_epochs(epochs);
    } catch (...) {}
}

void lityx_rt_ai_trainer_set_precision(const uint8_t* prec_ptr, size_t prec_len) {
    try {
        std::string p = lityx::ai::to_lower_ascii(lityx::ai::c_bytes_to_str(prec_ptr, prec_len));
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_precision(parse_precision_str(p));
    } catch (...) {}
}

void lityx_rt_ai_trainer_set_system(const uint8_t* sys_ptr, size_t sys_len) {
    try {
        std::string s = lityx::ai::c_bytes_to_str(sys_ptr, sys_len);
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        m->engine->set_system_prompt(s);
    } catch (...) {}
}

bool lityx_rt_ai_trainer_train(
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
) {
    try {
        std::string ds = lityx::ai::c_bytes_to_str(dataset_ptr, dataset_len);
        std::string out = lityx::ai::c_bytes_to_str(out_lai_ptr, out_lai_len);
        // Release global registry lock before running long training; lock only this trainer instance
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        return m->engine->train_on_dataset(ds, out);
    } catch (const std::exception& ex) {
        std::cerr << "[Lityx AI] Error: " << ex.what() << "\n";
        return false;
    } catch (...) {
        return false;
    }
}

LityxStrSlice lityx_rt_ai_trainer_ask(const uint8_t* prompt_ptr, size_t prompt_len) {
    try {
        std::string p = lityx::ai::c_bytes_to_str(prompt_ptr, prompt_len);
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        const auto& dc = m->engine->default_decode();
        return lityx::ai::make_c_slice(
            m->engine->generate(p, 128, dc.temperature, dc.top_k, dc.top_p, dc.repeat_penalty));
    } catch (...) {
        return lityx::ai::make_c_slice("");
    }
}

LityxStrSlice lityx_rt_ai_trainer_info() {
    try {
        auto m = lityx::ai::get_default_trainer_managed();
        std::lock_guard<std::mutex> lk(m->mu);
        return lityx::ai::make_c_slice(m->engine->describe());
    } catch (...) {
        return lityx::ai::make_c_slice("");
    }
}

void lityx_rt_ai_free_str(LityxStrSlice s) {
    std::free(const_cast<uint8_t*>(s.ptr));
}

} // extern "C"

#endif // LITYX_AI_CPP_INCLUDED
