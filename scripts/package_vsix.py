#!/usr/bin/env python3
"""
Generates the 128x128 Lityx PNG extension icon, stages the compiler sources and
C++ runtime archive inside vscode-lityx/, and packages /lityx-lang-1.0.3.vsix
using the official @vscode/vsce packager so VS Code on Windows/macOS/Linux
extracts and validates every file cleanly.
"""

import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "vscode-lityx"
COMPILER_DIR = ROOT / "compiler"
OUT_VSIX = ROOT / "lityx-lang-1.0.3.vsix"
BUNDLED_WINDOWS_COMPILER = EXT_DIR / "bin" / "lx-native.exe"


def point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def lerp_color(c1: tuple[int, int, int, int], c2: tuple[int, int, int, int], t: float):
    t = max(0.0, min(1.0, t))
    return tuple(c1[i] + (c2[i] - c1[i]) * t for i in range(4))


def blend(dst: tuple[float, float, float, float], src: tuple[float, float, float, float]):
    sa = src[3] / 255.0
    da = dst[3] / 255.0
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-9:
        return (0.0, 0.0, 0.0, 0.0)
    r = (src[0] * sa + dst[0] * da * (1.0 - sa)) / out_a
    g = (src[1] * sa + dst[1] * da * (1.0 - sa)) / out_a
    b = (src[2] * sa + dst[2] * da * (1.0 - sa)) / out_a
    return (r, g, b, out_a * 255.0)


def generate_lityx_png(out_path: Path, size: int = 128) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oct_outer = [(18, 4), (46, 4), (60, 18), (60, 46), (46, 60), (18, 60), (4, 46), (4, 18)]
    oct_inner = [(20, 6.5), (44, 6.5), (57.5, 20), (57.5, 44), (44, 57.5), (20, 57.5), (6.5, 44), (6.5, 20)]
    l_poly = [(16, 15), (23, 15), (23, 41), (37, 41), (33, 48), (16, 48)]
    x1_poly = [(29, 19), (36, 19), (49, 45), (42, 45)]
    x2_poly = [(42, 19), (49, 19), (36, 45), (29, 45)]
    ridge_poly = [(36.5, 29), (41.5, 29), (39, 34.5)]

    ss = 2
    raw_rows = bytearray()
    for py in range(size):
        raw_rows.append(0)
        for px in range(size):
            acc = [0.0, 0.0, 0.0, 0.0]
            for sy in range(ss):
                for sx in range(ss):
                    gx = ((px + (sx + 0.5) / ss) / size) * 64.0
                    gy = ((py + (sy + 0.5) / ss) / size) * 64.0
                    c = (0.0, 0.0, 0.0, 0.0)
                    if point_in_poly(gx, gy, oct_outer):
                        c = (40.0, 53.0, 72.0, 255.0)
                        if point_in_poly(gx, gy, oct_inner):
                            t = ((gx - 6.0) + (gy - 6.0)) / 104.0
                            c = lerp_color((20, 25, 35, 255), (11, 14, 20, 255), t)
                    if point_in_poly(gx, gy, l_poly):
                        t = (gx - 16.0 + gy - 15.0) / 52.0
                        c = blend(c, lerp_color((241, 245, 249, 255), (148, 163, 184, 255), t))
                    if point_in_poly(gx, gy, x1_poly):
                        t = (gx - 29.0 + gy - 19.0) / 44.0
                        c = blend(c, lerp_color((125, 211, 252, 255), (2, 132, 199, 255), t))
                    if point_in_poly(gx, gy, x2_poly):
                        c = blend(c, (56.0, 189.0, 248.0, 224.0))
                    if point_in_poly(gx, gy, ridge_poly):
                        c = blend(c, (224.0, 242.0, 254.0, 255.0))
                    for i in range(4):
                        acc[i] += c[i]
            n = ss * ss
            raw_rows.extend([int(round(acc[i] / n)) for i in range(4)])

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), 9)
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")
    out_path.write_bytes(png)


def main() -> None:
    if not BUNDLED_WINDOWS_COMPILER.is_file():
        raise SystemExit(
            "Missing bundled Windows compiler: "
            f"{BUNDLED_WINDOWS_COMPILER}. Build it first with "
            "scripts\\build-vsix-windows.ps1; refusing to package an incomplete VSIX."
        )

    generate_lityx_png(EXT_DIR / "images" / "lityx-icon.png", 128)

    lib_dir = EXT_DIR / "lib"
    if lib_dir.exists():
        shutil.rmtree(lib_dir)

    staged_compiler = EXT_DIR / "compiler"
    if staged_compiler.exists():
        shutil.rmtree(staged_compiler)
    for sub in ("rust-frontend", "cpp-runtime", "cpp-vm"):
        shutil.copytree(
            COMPILER_DIR / sub,
            staged_compiler / sub,
            ignore=shutil.ignore_patterns("target", "build"),
        )

    try:
        if os.name == "nt":
            command = (
                'npx.cmd --yes @vscode/vsce package '
                '--allow-missing-repository --no-dependencies '
                f'-o "{OUT_VSIX}"'
            )
            subprocess.run(command, cwd=str(EXT_DIR), check=True, shell=True)
        else:
            subprocess.run(
                [
                    "npx", "--yes", "@vscode/vsce", "package",
                    "--allow-missing-repository", "--no-dependencies",
                    "-o", str(OUT_VSIX),
                ],
                cwd=str(EXT_DIR),
                check=True,
            )
    finally:
        if staged_compiler.exists():
            shutil.rmtree(staged_compiler)

    print(f"Packaged with vsce: {OUT_VSIX} ({OUT_VSIX.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
