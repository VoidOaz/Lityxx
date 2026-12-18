# Lityx Programming Language

Lityx is a standalone programming language with its own English-keyword syntax, lexer, parser, semantic analyzer, Mark-and-Sweep GC runtime, native C++ Fast-VM (`lx-fast`), and Rust + LLVM native compiler backend (`lx-native`).

- **LiGame 2D & 3D Engine**: See [`docs/LIGAME_3D.md`](docs/LIGAME_3D.md) and [`examples/src/main/game_3d_showcase.lx`](examples/src/main/game_3d_showcase.lx).
- **VS Code Extension**: Located in [`vscode-lityx/`](vscode-lityx/).
- **Compiler & Runtime**: Located in [`compiler/`](compiler/) (mirrored to `vscode-lityx/compiler/`).
- **Rebuild Windows `lx-native.exe`**: Run `scripts\rebuild-embedded-compiler.ps1` on Windows with Rust (`cargo`) and C++ (`clang++`/`g++`).
