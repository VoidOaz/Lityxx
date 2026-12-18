/* Build against liblityx_rt.so (or math_engine.dll):
 *   gcc call_from_c.c -I../../compiler/cpp-runtime/include -L. -llityx_rt -Wl,-rpath,. -o call_from_c
 */
#include <stdio.h>
#include <stdint.h>
#include "lityx_c_api.h"

int main(void) {
    if (lx_c_init() != 0) {
        fprintf(stderr, "Failed to initialize Lityx runtime\n");
        return 1;
    }

    printf("Lityx ABI v0x%x (%s)\n", lx_c_abi_version(), lx_c_version_str());

    LxArray* arr = lx_c_array_new(4, 0);
    lx_c_array_push_i64(arr, 10);
    lx_c_array_push_i64(arr, 42);
    printf("Array len=%lld, item[0]=%lld, item[1]=%lld\n",
           (long long)lx_c_array_len(arr),
           (long long)lx_c_array_get_i64(arr, 0),
           (long long)lx_c_array_get_i64(arr, 1));

    LxArray* farr = lx_c_array_new(2, 0);
    lx_c_array_push_f64(farr, 3.14159);
    printf("Float array[0]=%.5f\n", lx_c_array_get_f64(farr, 0));

    printf("SHA-256('lityx') = %s\n", lx_c_sha256_hex("lityx"));
    printf("JSON = %s\n", lx_c_json_validate_and_format("{\"interop\":\"C\"}"));

    lx_c_gc_collect();
    printf("GC live objects=%lld, bytes=%lld\n",
           (long long)lx_c_gc_live_count(),
           (long long)lx_c_gc_bytes());

    lx_c_shutdown();
    return 0;
}
