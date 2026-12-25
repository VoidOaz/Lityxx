# Changelog

All notable changes to the **Lityx** programming language and **`LAI1`** neural engine are documented in this file.

## [20.2.22-lai1] - 2026-12-25
### Fixed
- **Test Studio `/api/chat` history poisoning**: defaulted `/api/chat` to clean single-turn `ask_model` (matching `lx runai` safe mode) unless the client explicitly sends `"use_history": true`, stopping previous garbled assistant replies from contaminating subsequent prompts on single-turn Q/A models.

## [20.2.21-lai1] - 2026-12-25
### Fixed
- **CUDA (`nvcc`) build error**: wrapped `cuda_verb` declaration inside a scoped block in `lx_cuda_create` (`lityx_cuda_trainer.cu`) so `goto fail;` jumps never bypass variable initialization (`63` errors fixed).
- **GCC 13 warning**: pre-reserved `archs` in `build_search_candidates` (`lityx_ai.cpp`) to silence the `-Wnonnull` diagnostic on `std::vector::_M_assign_aux`.

## [20.2.20-lai1] - 2026-12-25
### Fixed
- **AutoML Stage-2 diversity collapse**: rotated Pass 1 across all 3 regularization buckets (`light/crisp`, `balanced/anti-mem`, `strict/ultra`) and guaranteed underrepresented `(reg, lr)` strata so Stage-2 no longer selects almost all `anti-mem` configs.
- **AutoML LR cliff & parameter sizing**: replaced the discontinuous 2× LR jump at `d_model=256` with smooth `sqrt(256 / d_model)` scaling; tightened `target_ppt` on `1500–3500` rows (`22 -> 13`) and fixed `est_tokens` Turkish BPE divisor (`3.0 -> 3.85/4.20`) so 2.5k-row datasets target compact generalizers instead of memorizing monsters.
- **Unsmoothed validation & probe NLL**: fixed `eval_loss_seq` / `cuda_eval_loss` calls during AutoML probing and held-out validation to use `label_smoothing = 0.0f`, eliminating the artificial `+0.4..0.7` loss / ~2× PPL inflation and stopping AutoML from penalizing strong regularization.
- **AutoML scoring & Stage-3 budget**: lowered analytic tie-breaker weight (`0.05 -> 0.008`), softened early-warmup gap penalty, printed signed `gap` (`+/-`), trimmed redundant Stage-2 probing (`12` GPU / `8` CPU, `192/96` seqs), and raised Stage-3 to `3` epochs / `54` steps (`320` seqs) so finalists separate past warmup instead of hitting a dead `32`-step cap.
- **Exact dataset word count**: scanned all rows when `dataset.size() <= 5000` in both AutoML and Trainer so `unique_words` matches identically.
- **Validation plateau LR cooldown**: added automatic `0.5x` reduce-on-plateau LR cooldown (up to 2 times) on both CUDA and CPU training loops before early stopping so models converge past high mid-schedule LR.
- **Reporting & banner accuracy**: stopped early-stop progress from jumping to `[100%]` (now prints actual `%` + `ETA: stopped [EARLY-STOP]`), clarified `train/val seqs`, `micro_bs/cap`, `Stage-2/3 (N probed)`, `[automl-reuse]` / `[AutoML-BPE]`, and gated the raw mid-banner `[CUDA]` init printf behind `LITYX_CUDA_VERBOSE=1`.
- **Default `lai.ask()` temperature**: aligned `lityx_rt_ai_ask`, `ask_model`, and `ask_chat` defaults with model `DecodeConfig` (`0.05f`) instead of overriding to `0.25f`.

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
