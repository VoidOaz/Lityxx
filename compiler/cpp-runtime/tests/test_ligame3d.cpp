#include "lityx_runtime.hpp"
#include "lityx_c_api.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static size_t count_non_bg(const std::vector<uint8_t>& px, uint8_t br, uint8_t bg, uint8_t bb) {
    size_t n = 0;
    for (size_t i = 0; i + 2 < px.size(); i += 3) {
        if (px[i] != br || px[i + 1] != bg || px[i + 2] != bb) ++n;
    }
    return n;
}

static bool load_ppm(const std::filesystem::path& p, int& w, int& h, std::vector<uint8_t>& px) {
    std::ifstream in(p, std::ios::binary);
    std::string magic;
    int maxv = 0;
    in >> magic >> w >> h >> maxv;
    in.get();
    if (!in || magic != "P6" || w <= 0 || h <= 0 || maxv != 255) return false;
    px.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    in.read(reinterpret_cast<char*>(px.data()), static_cast<std::streamsize>(px.size()));
    return in.gcount() == static_cast<std::streamsize>(px.size());
}

static double avg_luma(const std::vector<uint8_t>& px, int w, int x0, int y0, int x1, int y1) {
    double sum = 0.0;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3;
            sum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
            ++n;
        }
    }
    return n > 0 ? sum / n : 0.0;
}

static double luma_variance(const std::vector<uint8_t>& px, int w, int x0, int y0, int x1, int y1) {
    double mean = avg_luma(px, w, x0, y0, x1, y1);
    double acc = 0.0;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3;
            double l = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
            acc += (l - mean) * (l - mean);
            ++n;
        }
    }
    return n > 0 ? acc / n : 0.0;
}

int main() {
    const auto frame = std::filesystem::temp_directory_path() / "lityx_ligame3d_smoke.ppm";
    const auto bmp_frame = std::filesystem::temp_directory_path() / "lityx_ligame3d_smoke.BMP";
    std::error_code ec;

    lx_ligame_set_headless(1);
    if (!lx_ligame_init(lx_str_from_cstr("LiGame 3D Ultra test"), 320, 240)) {
        std::cerr << "LiGame initialization failed\n";
        return 1;
    }

    lx_ligame_set_aa(1);
    lx_ligame_set_shadows(1);
    lx_ligame_set_shadow_res(512);
    lx_ligame_set_bloom(1, 0.72, 0.65);
    lx_ligame_set_tonemap(1);

    // 1. Verify near-plane clipping on a floor plane extending behind the camera
    lx_ligame_clear(5, 8, 19);
    lx_ligame_set_camera3d(0.0, 2.0, 5.0, 0.0, -8.0, 70.0);
    lx_ligame_begin_3d();
    lx_ligame_plane3d(0.0, 0.0, 0.0, 30.0, 30.0, 40, 120, 60);
    lx_ligame_end_3d();
    if (!lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()))) {
        std::cerr << "Floor export failed\n";
        return 2;
    }
    int w = 0, h = 0;
    std::vector<uint8_t> px;
    if (!load_ppm(frame, w, h, px)) return 3;
    const size_t floor_px = count_non_bg(px, 5, 8, 19);
    if (floor_px < 10000) {
        std::cerr << "Near-plane clipped floor rendered too few pixels: " << floor_px << "\n";
        return 4;
    }

    // 2. Verify camera yaw sign (+90 deg looks toward +X)
    lx_ligame_clear(0, 0, 0);
    lx_ligame_set_camera3d(0.0, 0.0, 0.0, 90.0, 0.0, 70.0);
    const int64_t proj_x = lx_ligame_project_x3d(10.0, 0.0, 0.0);
    if (proj_x < 150 || proj_x > 170) {
        std::cerr << "Yaw +90 should project +X to center (~160), got " << proj_x << "\n";
        return 5;
    }

    // 3. Verify procedural texture mapping produces rich surface variance
    const int64_t tex_metal = lx_ligame_tex_procedural(1, 64, 60, 80, 115, 190, 210, 235);
    const int64_t tex_brick = lx_ligame_tex_procedural(2, 64, 150, 90, 65, 220, 195, 165);
    const int64_t tex_crystal = lx_ligame_tex_procedural(5, 64, 60, 190, 255, 220, 255, 255);
    if (tex_metal <= 0 || tex_brick <= 0 || tex_crystal <= 0) {
        std::cerr << "Procedural texture creation failed\n";
        return 20;
    }

    // 4. Verify full 3D Ultra scene: sky, shadows, textures, materials, bloom, ACES, FXAA, HUD
    lx_ligame_set_camera3d(0.0, 2.4, 8.5, 0.0, -10.0, 68.0);
    lx_ligame_look_at3d(0.0, 0.8, -4.0);
    lx_ligame_set_sky_gradient(12, 24, 62, 48, 82, 130);
    lx_ligame_set_ambient_light(0.28, 220, 232, 255);
    lx_ligame_set_light_dir(-0.4, 0.85, 0.45, 255, 248, 230, 1.0);
    lx_ligame_clear_lights();
    lx_ligame_add_point_light(0.0, 2.5, -2.0, 12.0, 255, 190, 90, 1.4);
    lx_ligame_set_fog(1, 14.0, 42.0, 32, 52, 92);

    lx_ligame_begin_3d();
    lx_ligame_draw_sky();
    lx_ligame_bind_texture(tex_brick);
    lx_ligame_set_material(0.75, 0.05, 0.0);
    lx_ligame_floor_checker3d(0.0, 0.0, -4.0, 26.0, 12, 210, 220, 235, 140, 155, 175);
    lx_ligame_bind_texture(0);
    lx_ligame_grid3d(0.0, 0.01, -4.0, 20.0, 10, 70, 110, 150);
    lx_ligame_bind_texture(tex_metal);
    lx_ligame_set_material(0.25, 0.78, 0.0);
    lx_ligame_cube3d(0.0, 1.0, -4.0, 1.8, 0.0, 30.0, 0.0, 210, 230, 255);
    lx_ligame_box3d(-3.2, 0.9, -5.0, 1.2, 1.8, 1.2, 0.0, -20.0, 0.0, 240, 170, 110);
    lx_ligame_sphere3d(3.0, 1.0, -4.5, 0.9, 14, 240, 120, 165);
    lx_ligame_cylinder3d(-1.8, 1.0, -7.5, 0.6, 2.0, 12, 115, 225, 150);
    lx_ligame_cone3d(1.8, 1.1, -7.5, 0.7, 2.2, 12, 235, 215, 95);
    lx_ligame_pyramid3d(0.0, 1.0, -10.0, 1.8, 2.0, 15.0, 190, 140, 250);
    lx_ligame_bind_texture(tex_crystal);
    lx_ligame_set_material(0.18, 0.25, 1.5);
    lx_ligame_torus3d(0.0, 2.8, -5.0, 1.0, 0.28, 16, 10, 35.0, 20.0, 0.0, 90, 245, 230);
    lx_ligame_bind_texture(0);
    lx_ligame_set_material(0.85, 0.0, 0.0);
    lx_ligame_terrain3d(0.0, -0.1, -16.0, 16.0, 8.0, 8, 1.2, 70, 135, 90);
    lx_ligame_axes3d(-4.5, 0.2, -2.0, 1.5);
    lx_ligame_cube_wire3d(4.2, 1.0, -2.0, 1.0, 10.0, 25.0, 0.0, 120, 255, 255);
    lx_ligame_billboard3d(0.0, 2.5, -2.0, 0.45, 255, 240, 160);
    lx_ligame_particle3d(-1.5, 2.2, -2.5, 0.2, 255, 120, 180);

    const int64_t mid = lx_ligame_mesh_new();
    lx_ligame_mesh_add_tri_uv(mid, -0.6, 0.0, 0.0, 0.0, 1.0, 0.6, 0.0, 0.0, 1.0, 1.0, 0.0, 1.1, 0.0, 0.5, 0.0, 255, 220, 110);
    lx_ligame_mesh_recompute_normals(mid);
    lx_ligame_mesh_draw(mid, 0.0, 2.6, -4.0, 0.0, 25.0, 0.0, 1.0, 1.0, 1.0);
    lx_ligame_end_3d();

    const int64_t tris = lx_ligame_triangle_count();
    if (tris < 100) {
        std::cerr << "Expected >= 100 rendered triangles, got " << tris << "\n";
        return 6;
    }

    // 2D HUD additions
    lx_ligame_panel(8, 8, 140, 38, 12, 18, 32, 90, 170, 255, 180);
    lx_ligame_bar(14, 28, 128, 10, 0.72, 60, 225, 140, 25, 35, 50);
    lx_ligame_text_center(160, 12, lx_str_from_cstr("LIGAME 3D ULTRA"), 1, 240, 248, 255);

    if (!lx_ligame_save_frame(lx_str_from_cstr(bmp_frame.string().c_str()))) {
        std::cerr << "Uppercase .BMP export failed\n";
        return 7;
    }
    std::ifstream bfs(bmp_frame, std::ios::binary);
    char bm[2]{};
    bfs.read(bm, 2);
    bfs.close();
    if (bm[0] != 'B' || bm[1] != 'M') {
        std::cerr << "Invalid BMP signature\n";
        return 8;
    }

    // 5. Verify Shadow Map darkens floor under floating caster
    lx_ligame_set_fog(0, 10.0, 50.0, 0, 0, 0);
    lx_ligame_set_bloom(0, 1.0, 0.0);
    lx_ligame_set_tonemap(0);
    lx_ligame_set_aa(0);
    lx_ligame_set_camera3d(0.0, 4.8, 7.2, 0.0, -30.0, 60.0);
    lx_ligame_look_at3d(0.0, 0.0, 0.0);
    lx_ligame_set_light_dir(0.0, 0.65, -0.76, 255, 255, 255, 1.0);
    lx_ligame_set_ambient_light(0.18, 255, 255, 255);
    lx_ligame_clear_lights();
    lx_ligame_set_material(0.9, 0.0, 0.0);

    lx_ligame_set_shadows(0);
    lx_ligame_clear(0, 0, 0);
    lx_ligame_begin_3d();
    lx_ligame_plane3d(0.0, 0.0, 0.0, 14.0, 14.0, 210, 210, 210);
    lx_ligame_box3d(0.0, 1.6, -2.0, 2.4, 0.8, 2.4, 0.0, 0.0, 0.0, 180, 180, 180);
    lx_ligame_end_3d();
    lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()));
    std::vector<uint8_t> no_sh_px;
    if (!load_ppm(frame, w, h, no_sh_px)) return 21;

    lx_ligame_set_shadows(1);
    lx_ligame_clear(0, 0, 0);
    lx_ligame_begin_3d();
    lx_ligame_plane3d(0.0, 0.0, 0.0, 14.0, 14.0, 210, 210, 210);
    lx_ligame_box3d(0.0, 1.6, -2.0, 2.4, 0.8, 2.4, 0.0, 0.0, 0.0, 180, 180, 180);
    lx_ligame_end_3d();
    lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()));
    std::vector<uint8_t> sh_px;
    if (!load_ppm(frame, w, h, sh_px)) return 22;

    const double lit_luma = avg_luma(no_sh_px, w, 130, 108, 190, 140);
    const double sh_luma = avg_luma(sh_px, w, 130, 108, 190, 140);
    size_t darkened = 0;
    for (size_t i = 0; i + 2 < sh_px.size(); i += 3) {
        int l0 = no_sh_px[i] + no_sh_px[i + 1] + no_sh_px[i + 2];
        int l1 = sh_px[i] + sh_px[i + 1] + sh_px[i + 2];
        if (l1 + 15 < l0) ++darkened;
    }
    if (darkened < 400 || sh_luma >= lit_luma - 5.0) {
        std::cerr << "Expected cast shadow to darken floor (darkened=" << darkened << " px, lit=" << lit_luma << ", sh=" << sh_luma << ")\n";
        return 23;
    }

    // 6. Verify HDR Bloom adds bright halo around emissive object
    lx_ligame_set_shadows(0);
    lx_ligame_set_camera3d(0.0, 0.0, 4.0, 0.0, 0.0, 65.0);
    lx_ligame_set_bloom(0, 0.6, 1.0);
    lx_ligame_clear(0, 0, 0);
    lx_ligame_begin_3d();
    lx_ligame_set_material(0.2, 0.0, 2.8);
    lx_ligame_sphere3d(0.0, 0.0, 0.0, 0.7, 14, 140, 230, 255);
    lx_ligame_end_3d();
    lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()));
    std::vector<uint8_t> no_bloom;
    if (!load_ppm(frame, w, h, no_bloom)) return 24;

    lx_ligame_set_bloom(1, 0.6, 1.0);
    lx_ligame_clear(0, 0, 0);
    lx_ligame_begin_3d();
    lx_ligame_set_material(0.2, 0.0, 2.8);
    lx_ligame_sphere3d(0.0, 0.0, 0.0, 0.7, 14, 140, 230, 255);
    lx_ligame_end_3d();
    lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()));
    std::vector<uint8_t> with_bloom;
    if (!load_ppm(frame, w, h, with_bloom)) return 25;

    const size_t lit_no_bloom = count_non_bg(no_bloom, 0, 0, 0);
    const size_t lit_with_bloom = count_non_bg(with_bloom, 0, 0, 0);
    if (lit_with_bloom <= lit_no_bloom + 500) {
        std::cerr << "Expected HDR bloom to expand glowing halo (off=" << lit_no_bloom << ", on=" << lit_with_bloom << ")\n";
        return 26;
    }

    // 7. Verify textured box has strong luma variance & 2x SSAA runs cleanly
    lx_ligame_set_bloom(0, 0.8, 0.0);
    lx_ligame_set_tonemap(1);
    lx_ligame_set_light_dir(0.32, 0.62, 0.72, 255, 248, 235, 1.0);
    lx_ligame_set_ambient_light(0.32, 220, 230, 255);
    lx_ligame_set_material(0.55, 0.1, 0.0);
    lx_ligame_set_aa(2); // 2x SSAA
    lx_ligame_clear(0, 0, 0);
    lx_ligame_begin_3d();
    lx_ligame_bind_texture(tex_brick);
    lx_ligame_box3d(0.0, 0.0, 0.0, 2.2, 2.2, 2.2, 0.0, 18.0, 0.0, 255, 255, 255);
    lx_ligame_end_3d();
    lx_ligame_save_frame(lx_str_from_cstr(frame.string().c_str()));
    std::vector<uint8_t> tex_px;
    if (!load_ppm(frame, w, h, tex_px)) return 27;
    const double tex_var = luma_variance(tex_px, w, 120, 80, 200, 160);
    if (tex_var < 50.0) {
        std::cerr << "Expected textured surface to exhibit detail variance, got " << tex_var << "\n";
        return 28;
    }

    // 8. Verify C ABI runtime API
    lx_c_init();
    if (!lx_c_is_initialized() || std::strcmp(lx_c_version_str(), "1.2.0-ligame3d-ultra") != 0) {
        std::cerr << "C ABI init/version check failed\n";
        return 29;
    }
    const char* sha = lx_c_sha256_hex("lityx");
    if (!sha || std::strlen(sha) != 64) {
        std::cerr << "C ABI sha256 failed\n";
        return 30;
    }
    const char* pretty = lx_c_json_validate_and_format("{\"lang\":\"Lityx\",\"ultra\":true}");
    if (!pretty || std::strstr(pretty, "Lityx") == nullptr) {
        std::cerr << "C ABI json check failed\n";
        return 31;
    }
    lx_c_shutdown();

    // 9. Verify 3D math, collisions, raycast & input edges
    if (std::abs(lx_ligame_dist3d(0, 0, 0, 3, 4, 0) - 5.0) > 1e-6) return 9;
    if (!lx_ligame_collide_aabb3d(0, 0, 0, 2, 2, 2, 1, 0, 0, 2, 2, 2)) return 10;
    if (lx_ligame_collide_aabb3d(0, 0, 0, 1, 1, 1, 5, 0, 0, 1, 1, 1)) return 11;
    if (!lx_ligame_collide_sphere3d(0, 0, 0, 1.5, 2.0, 0, 0, 1.0)) return 12;
    const double hit = lx_ligame_ray_sphere_hit(0, 0, 5, 0, 0, -1, 0, 0, 0, 1.0);
    if (std::abs(hit - 4.0) > 1e-6) return 13;
    if (!lx_ligame_collide_point_rect(5, 5, 0, 0, 10, 10)) return 14;

    lx_ligame_mock_key(lx_str_from_cstr("SPACE"), 1);
    if (!lx_ligame_key_pressed(lx_str_from_cstr("SPACE"))) return 15;
    lx_ligame_present();
    if (lx_ligame_key_pressed(lx_str_from_cstr("SPACE"))) return 16;
    lx_ligame_mock_key(lx_str_from_cstr("SPACE"), 0);
    if (!lx_ligame_key_released(lx_str_from_cstr("SPACE"))) return 17;

    lx_ligame_tex_free(tex_metal);
    lx_ligame_tex_free(tex_brick);
    lx_ligame_tex_free(tex_crystal);
    lx_ligame_close();
    std::filesystem::remove(frame, ec);
    std::filesystem::remove(bmp_frame, ec);

    std::cout << "LiGame 3D Ultra + C ABI test passed (floor=" << floor_px
              << " px, lit=" << lit_luma << " sh=" << sh_luma
              << ", bloom_px=" << lit_no_bloom << "->" << lit_with_bloom
              << ", tex_var=" << tex_var
              << ", scene_tris=" << tris << ")\n";
    return 0;
}
