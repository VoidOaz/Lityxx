# Lityx Language Extension (`.lx`)

Lityx is a compiled programming language built with a **Rust** compiler frontend (custom Lexer, Parser, Semantic Analyzer, and SSA LLVM IR generator) and a **C++** runtime with a lightweight **Mark-and-Sweep Garbage Collector**.

## Commands

- `lx run <class>.lx` — Compile `.lx` via LLVM IR + C++ GC runtime and execute
- `lx build <class>.lx` — Compile to a native executable
- `lx build <class>.lx --emit-llvm` — Emit SSA LLVM IR (`.ll`)
- `lx check <class>.lx` — Lex, parse, and type-check
- `lx setup` — Build the native Rust + C++ toolchain


## Bundled Windows compiler

The Windows VSIX ships with a prebuilt `bin/lx-native.exe`. The `lx.cmd` launcher prefers this bundled compiler and does not ask end users to install Rust/Cargo to run the Rust frontend.

To produce a release VSIX, a maintainer builds the compiler on Windows with `scripts/build-vsix-windows.ps1`. The packaging script refuses to create a VSIX if the binary is missing, preventing accidental publication of a source-only extension. Native `lx build` still requires the LLVM tools and C++ toolchain described by the compiler diagnostics unless those toolchains are separately bundled.


## LiGame 3D (initial native renderer)

The native compiler/runtime sources include an initial CPU-rasterized 3D API. See the repository's `docs/LIGAME_3D.md` and `examples/src/main/game.lx` for the API and a playable prototype. Rebuild the bundled compiler with `scripts/rebuild-embedded-compiler.ps1` before using the new calls. The 3D API currently requires `lx build`; the Fast VM path does not yet implement these calls.

## LiGame 3D execution

LiGame 3D programs are automatically routed through the bundled native compiler when launched from the extension. The Fast VM currently provides the 2D API; it does not implement the 3D renderer. Native 3D execution requires a working C++ compiler and LLVM toolchain (`clang++` and `llc`) in PATH. Use `lx run game.lx` or the Run command; the launcher detects the 3D API and selects the native runtime.
