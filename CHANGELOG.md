# Changelog

All notable changes to the **Lityx** programming language and **`LAI1`** neural engine are documented in this file.

## [20.2.19-lai1] - 2026-12-25
### Added
- **Expanded AutoML (`1,000+` distinct configs)**: broadened architecture, FFN ratio (`2x`, `2.5x`, `2.67x`, `3x`), RoPE theta (`10000` / `50000`), vocab/context, regularization (`drop 0.05..0.34`, `wd 0.02..0.155`, `ls 0.01..0.12`), warmup/clip/init, and 5-tier LR multiplier search space with deduplication, dataset profile summary, stratified Stage-2 probing, Successive Halving Stage-3 fresh-split verification, and a Top-5 leaderboard.
- **Single-load terminal chat for Kaggle/SSH**: added `lx chat <model.lai>` alias for `lx runai`, plus one-shot `--ask "<prompt>"` / `-p "<prompt>"`, `/mode auto|single|multi` (safe single-turn default), `/repeat`, `/maxtok`, and immediate stdout/stdin flushing.
- **Explicit-ownership C ABI (`LityxStrSlice`)**: added `lx_lai_*_slice`, `lx_lai_free_slice`, `lx_lai_free_cstr`, and `lx_lai_runai_once` (legacy `*_cstr` retained as deprecated wrappers).
- **Build & CI scaffolding**: added `compiler/cpp-runtime/CMakeLists.txt` (supports `LITYX_EXTERNAL_AI_TU` separate compilation), `.github/workflows/ci.yml`, and `CHANGELOG.md`.

### Fixed
- **Conversation coherence ("word salad" mixing)**: removed keyword-stripping augmentation and ASCII-folding prompt perspective corruption on Turkish inputs; switched repetition penalty to frequency-aware window scoring; fixed `run_ask_impl` so explicit greedy `temperature == 0.0` is respected instead of overridden; replaced hardcoded `1.12` repeat penalty in C runtime calls with model `default_decode()`.
- **HTTP Test Server scalability & validation**: replaced `select()` + thread-per-connection with Linux `epoll` (POSIX `poll()` fallback, Windows `select()`) and a bounded fixed-size worker pool (`8` workers, `32`-slot FIFO queue, `503` when full, clean join on shutdown). Added `Content-Type: application/json` validation returning `415 Unsupported Media Type` on `POST /api/chat` and non-empty `POST /api/bye`.
- **Locale-independent numeric parsing**: added `lx_locale::parse_double_c` / `parse_float_c` and replaced `std::strtod` / `std::strtof` across JSON parsers, hardware probing, interactive chat, worker args, runtime, stdlib, and Fast-VM so Turkish comma locales never corrupt `.` decimals.
- **Template hot paths**: converted `stream_text_utf8_pieces` to a template callable and added `ThreadPool::parallel_for_t` / `parallel_for_indexed_t` fast paths.

## [20.2.18-lai1] - 2026-12-24
- Added exact rational fraction math (`frac`, `frac_add`, `frac_sub`, `frac_mul`, `frac_div`, `frac_simplify`, `frac_cmp`, `frac_eq`, `frac_to_float`, `frac_to_str`, `frac_from_float`), number theory/stats helpers (`gcd`, `lcm`, `factorial`, `perm`, `comb`, `is_prime`, `cbrt`, `log10`, `log2`, `deg`, `rad`, `sign`, `sum`, `mean`, `median`), and script-relative UTF-8 file search/line reporting (`read_lines`, `search`, `search_report`) identically in both JS and C++ VMs.

## [20.2.17-lai1] - 2026-12-24
- Resolved all Medium (`O1-O10`) and Light (`H1-H7`) `LAI1` runtime/CUDA audit items and re-verified `K2`, `Y4`, `Y5`.

## [20.2.16-lai1] - 2026-12-23
- Resolved all Critical (`K1-K3`) and High (`Y1-Y5`) `LAI1` audit items (winner weight checkpointing, server worker shutdown join, safe CUDA loader path, etc.).
