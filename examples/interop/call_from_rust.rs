// Link against liblityx_rt.so / lityx_rt.dll or math_engine.dll:
//   rustc call_from_rust.rs -L . -l math_engine
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int};

extern "C" {
    fn lx_c_init() -> c_int;
    fn lx_c_shutdown();
    fn lx_c_version_str() -> *const c_char;
    fn lx_c_sha256_hex(utf8: *const c_char) -> *const c_char;
    fn fast_add(a: i64, b: i64) -> i64;
    fn compute_series(n: i64, scale: c_double) -> c_double;
}

fn main() {
    unsafe {
        lx_c_init();
        let ver = CStr::from_ptr(lx_c_version_str()).to_string_lossy();
        let input = CString::new("lityx-rust").unwrap();
        let hash = CStr::from_ptr(lx_c_sha256_hex(input.as_ptr())).to_string_lossy();
        println!("Lityx {} | sha256={}", ver, hash);
        println!("fast_add(40, 2) = {}", fast_add(40, 2));
        println!("compute_series(10000, 1.5) = {}", compute_series(10000, 1.5));
        lx_c_shutdown();
    }
}
