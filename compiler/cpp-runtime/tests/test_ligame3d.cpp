#include "lityx_runtime.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdint>

int main() {
    const auto frame = std::filesystem::temp_directory_path() / "lityx_ligame3d_smoke.ppm";

    lx_ligame_set_headless(1);
    if (!lx_ligame_init(lx_str_from_cstr("LiGame 3D smoke test"), 320, 240)) {
        std::cerr << "LiGame initialization failed\n";
        return 1;
    }

    lx_ligame_clear(5, 8, 19);
    lx_ligame_set_camera3d(0.0, 1.6, 6.0, 0.0, 0.0, 70.0);
    lx_ligame_begin_3d();
    lx_ligame_plane3d(0.0, 0.0, -8.0, 20.0, 20.0, 25, 40, 60);
    lx_ligame_cube3d(0.0, 1.0, -8.0, 2.0, 0.0, 25.0, 0.0, 60, 180, 240);
    lx_ligame_sphere3d(3.0, 1.0, -10.0, 0.8, 12, 240, 90, 130);

    if (!lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()))) {
        std::cerr << "LiGame framebuffer export failed\n";
        lx_ligame_close();
        return 2;
    }

    lx_ligame_close();
    std::ifstream input(frame, std::ios::binary);
    std::string magic;
    int width = 0;
    int height = 0;
    int max_value = 0;
    input >> magic >> width >> height >> max_value;
    input.get();

    std::vector<uint8_t> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    if (!input || magic != "P6" || width != 320 || height != 240 || max_value != 255) {
        std::cerr << "LiGame 3D framebuffer header is invalid\n";
        return 3;
    }
    input.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    const bool complete = input.gcount() == static_cast<std::streamsize>(pixels.size());
    const uint8_t background[3] = {5, 8, 19};
    size_t rendered_pixels = 0;
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
        if (pixels[i] != background[0] || pixels[i + 1] != background[1] || pixels[i + 2] != background[2]) {
            ++rendered_pixels;
        }
    }
    input.close();
    std::error_code ec;
    std::filesystem::remove(frame, ec);

    if (!complete || rendered_pixels < 500) {
        std::cerr << "LiGame 3D rendered too few pixels: " << rendered_pixels << "\n";
        return 4;
    }

    std::cout << "LiGame 3D smoke test passed (" << rendered_pixels << " rendered pixels)\n";
    return 0;
}
