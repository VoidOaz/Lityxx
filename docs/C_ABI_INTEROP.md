# Lityx C ABI Interoperability Guide

Lityx (`1.2.0-ligame3d-ultra`) supports full **bidirectional C ABI interoperability** with **C, C++, Rust, C#/.NET, Python, Go, Zig**, and any other language capable of calling or exporting C functions.

---

## Direction 1: Call Lityx from Other Languages

Mark Lityx functions with `export fn`:

```lityx
export fn dot_heavy(int n, float scale) -> float {
    float acc = 0.0;
    int i = 0;
    while (i < n) {
        acc += (i * 0.5) * scale;
        i += 1;
    }
    return acc;
}
```

Compile as a native C-ABI shared library (`.dll` on Windows, `.so` on Linux, `.dylib` on macOS):

```bash
lx build math_engine.lx --shared -o libmath_engine.so   # Linux
lx build math_engine.lx --shared -o math_engine.dll     # Windows
```

The compiler automatically:
1. Skips emitting a conflicting `main()` entry point.
2. Emits `dllexport` C-ABI wrapper symbols for every `export fn` (auto-initializing the Lityx runtime if not already started, converting `const char*` ↔ `LxString*` and `uint8_t` ↔ `bool`).
3. Links `lityx_c_api.cpp` (lifecycle, GC control, strings, dynamic values, arrays, maps, JSON, SHA-256).
4. Generates a matching `<output>.h` C header file next to the shared library.

### Type Mapping

| Lityx Type | C ABI Type | Python `ctypes` | C# P/Invoke | Rust `extern "C"` |
|---|---|---|---|---|
| `int` | `int64_t` | `ctypes.c_int64` | `long` | `i64` |
| `float` | `double` | `ctypes.c_double` | `double` | `f64` |
| `bool` | `uint8_t` | `ctypes.c_uint8` | `byte` | `u8` |
| `str` | `const char*` | `ctypes.c_char_p` | `IntPtr` / `LPStr` | `*const c_char` |
| `void` | `void` | `None` | `void` | `()` |

> **String Lifetime**: Returned `const char*` strings from `export fn` and `lx_c_str_data()` live in a thread-local scratch buffer. Copy the string in your host language before calling another string-returning Lityx function on the same thread. For caller-owned heap strings, use `lx_c_str_dup()` + `lx_c_free_buf()`.

### Host Runtime C API (`lityx_c_api.h`)

- **Lifecycle**: `lx_c_init()`, `lx_c_shutdown()`, `lx_c_is_initialized()`, `lx_c_abi_version()`, `lx_c_version_str()`
- **GC**: `lx_c_gc_live_count()`, `lx_c_gc_bytes()`, `lx_c_gc_collect()`
- **Errors**: `lx_c_last_error()`, `lx_c_clear_error()`, `lx_c_set_error(msg)`
- **Strings**: `lx_c_str_new`, `lx_c_str_data`, `lx_c_str_len`, `lx_c_str_dup`, `lx_c_free_buf`
- **Dynamic Values**: `lx_c_dyn_null/int/float/bool/str`, `lx_c_dyn_tag`, `lx_c_dyn_as_int/float/bool/cstr`
- **Arrays & Maps**: `lx_c_array_new(cap, elem_is_ptr)`, `lx_c_array_len`, `lx_c_array_push_i64/get_i64/set_i64`, `lx_c_array_push_f64/get_f64`, `lx_c_map_new(cap)`, `lx_c_map_len`, `lx_c_map_set_i64/f64/str`, `lx_c_map_get`, `lx_c_map_has`
- **Built-ins**: `lx_c_json_validate_and_format(utf8)`, `lx_c_sha256_hex(utf8)`

---

## Direction 2: Call C, C++, Rust, C# Libraries from Lityx (`import ffi;`)

Lityx includes a built-in dynamic FFI loader (`LoadLibraryA`/`GetProcAddress` on Windows, `dlopen`/`dlsym` on Linux/macOS):

```lityx
import ffi;

int lib = ffi.load("./libhostmath.so");
if (lib != 0 && ffi.has(lib, "fast_mul")) {
    int r = ffi.call_i64_2(lib, "fast_mul", 12, 34);
    float f = ffi.call_f64_2(lib, "fast_hypot", 3.0, 4.0);
    str s = ffi.call_str_1(lib, "greet", "Lityx");
    print(to_str(r) + " " + to_str(f) + " " + s);
    ffi.close(lib);
}
```

Available `ffi.*` functions:
- `ffi.load(path) -> int` (handle, `0` on failure)
- `ffi.close(handle) -> bool`
- `ffi.has(handle, symbol) -> bool`
- `ffi.call_i64_0..3(handle, symbol, ...)` -> `int`
- `ffi.call_f64_0..3(handle, symbol, ...)` -> `float`
- `ffi.call_str_0..1(handle, symbol, ...)` -> `str`

---

## Runnable Examples

See [`examples/interop/`](../examples/interop/):
- `math_engine.lx` — Lityx compute library with `export fn`
- `call_from_python.py` — Python `ctypes` host
- `call_from_c.c` — C host
- `call_from_cpp.cpp` — C++ host
- `call_from_rust.rs` — Rust FFI host
- `call_from_csharp.cs` — C# P/Invoke host
