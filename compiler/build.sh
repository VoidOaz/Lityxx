#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPP_DIR="$ROOT_DIR/compiler/cpp-runtime"
RUST_DIR="$ROOT_DIR/compiler/rust-frontend"
OUT_BIN_DIR="$ROOT_DIR/vscode-lityx/bin"

echo "[Lityx] Building C++ Mark-and-Sweep GC, Runtime & C ABI..."
mkdir -p "$CPP_DIR/build"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -I"$CPP_DIR/include" -c "$CPP_DIR/src/lityx_gc.cpp" -o "$CPP_DIR/build/lityx_gc.o"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -I"$CPP_DIR/include" -c "$CPP_DIR/src/lityx_runtime.cpp" -o "$CPP_DIR/build/lityx_runtime.o"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -I"$CPP_DIR/include" -c "$CPP_DIR/src/lityx_stdlib.cpp" -o "$CPP_DIR/build/lityx_stdlib.o"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -DLITYX_BUILD_SHARED -I"$CPP_DIR/include" -c "$CPP_DIR/src/lityx_c_api.cpp" -o "$CPP_DIR/build/lityx_c_api.o"
ar rcs "$CPP_DIR/build/liblityx_rt.a" "$CPP_DIR/build/lityx_gc.o" "$CPP_DIR/build/lityx_runtime.o" "$CPP_DIR/build/lityx_stdlib.o" "$CPP_DIR/build/lityx_c_api.o"
g++ -shared -o "$CPP_DIR/build/liblityx_rt.so" "$CPP_DIR/build/lityx_gc.o" "$CPP_DIR/build/lityx_runtime.o" "$CPP_DIR/build/lityx_stdlib.o" "$CPP_DIR/build/lityx_c_api.o" -ldl

echo "[Lityx] Building Rust Compiler Frontend (Lexer + Parser + Sema + LLVM IR)..."
cargo build --release --manifest-path "$RUST_DIR/Cargo.toml"

mkdir -p "$OUT_BIN_DIR" "$ROOT_DIR/vscode-lityx/lib"
cp "$RUST_DIR/target/release/lx" "$OUT_BIN_DIR/lx-native"
cp "$CPP_DIR/build/liblityx_rt.a" "$ROOT_DIR/vscode-lityx/lib/liblityx_rt.a"
cp "$CPP_DIR/build/liblityx_rt.so" "$ROOT_DIR/vscode-lityx/lib/liblityx_rt.so"

echo "[Lityx] Toolchain build complete: $OUT_BIN_DIR/lx-native"
