// Build against liblityx_rt.so (or math_engine.dll):
//   g++ -std=c++17 call_from_cpp.cpp -I../../compiler/cpp-runtime/include -L. -llityx_rt -Wl,-rpath,. -o call_from_cpp
#include <iostream>
#include "lityx_c_api.h"

int main() {
    lx_c_init();
    std::cout << "Lityx C++ host ready: " << lx_c_version_str() << "\n";

    LxMap* m = lx_c_map_new(8);
    lx_c_map_set_str(m, "engine", "LiGame 3D Ultra");
    lx_c_map_set_i64(m, "fps", 60);
    lx_c_map_set_f64(m, "bloom", 0.68);
    std::cout << "engine=" << lx_c_dyn_as_cstr(lx_c_map_get(m, "engine"))
              << " fps=" << lx_c_dyn_as_int(lx_c_map_get(m, "fps"))
              << " bloom=" << lx_c_dyn_as_float(lx_c_map_get(m, "bloom"))
              << " has_fps=" << static_cast<int>(lx_c_map_has(m, "fps")) << "\n";

    std::cout << "sha256=" << lx_c_sha256_hex("lityx-cpp") << "\n";
    lx_c_shutdown();
    return 0;
}
