"""Call a Lityx shared library (or liblityx_rt.so/.dll) from Python via ctypes."""
import ctypes
import sys

LIB_PATH = sys.argv[1] if len(sys.argv) > 1 else "./libmath_engine.so"

lib = ctypes.CDLL(LIB_PATH)

# Lifecycle from lityx_c_api.h
lib.lx_c_init.restype = ctypes.c_int32
lib.lx_c_shutdown.restype = None
lib.lx_c_version_str.restype = ctypes.c_char_p
lib.lx_c_sha256_hex.argtypes = [ctypes.c_char_p]
lib.lx_c_sha256_hex.restype = ctypes.c_char_p

lib.lx_c_init()
print("Lityx Runtime:", lib.lx_c_version_str().decode("utf-8"))
print("SHA-256('lityx'):", lib.lx_c_sha256_hex(b"lityx").decode("utf-8"))

# Optional: call user `export fn` symbols when loading a compiled math_engine library
if hasattr(lib, "fast_add"):
    lib.fast_add.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.fast_add.restype = ctypes.c_int64
    lib.compute_series.argtypes = [ctypes.c_int64, ctypes.c_double]
    lib.compute_series.restype = ctypes.c_double
    lib.is_prime.argtypes = [ctypes.c_int64]
    lib.is_prime.restype = ctypes.c_uint8
    lib.hash_label.argtypes = [ctypes.c_char_p]
    lib.hash_label.restype = ctypes.c_char_p

    print("fast_add(19, 23) =", lib.fast_add(19, 23))
    print("compute_series(10000, 2.5) =", lib.compute_series(10000, 2.5))
    print("is_prime(97) =", bool(lib.is_prime(97)))
    print("hash_label('hello') =", lib.hash_label(b"hello").decode("utf-8"))

lib.lx_c_shutdown()
