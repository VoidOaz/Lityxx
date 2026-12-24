#pragma once

#include <cstdint>
#include <cstddef>

namespace lityx_gl {

// Interleaved vertex format uploaded to GPU VRAM (VBO) — 11 floats (44 bytes)
struct GpuVertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
  float r, g, b; // 0..1 sRGB base tint
};

// Material & batch state shared by a group of dynamic triangles or a VRAM mesh
struct GpuMaterial {
  int64_t tex_id = 0;      // 0 = built-in subtle detail texture
  float roughness = 0.55f;
  float metallic = 0.08f;
  float emissive = 0.0f;
  bool allow_cull = true;
  bool unlit = false;
  bool cast_shadow = true;
};

// Dynamic triangle submitted inside a 3D frame (non-mesh primitives)
struct GpuTri {
  GpuVertex v[3];
  GpuMaterial mat;
};

// Dynamic 3D line submitted inside a 3D frame (depth-tested, fogged)
struct GpuLine {
  float x0, y0, z0;
  float x1, y1, z1;
  float r, g, b; // 0..1 sRGB
};

// Point light descriptor (up to 16 active lights per frame)
struct GpuPointLight {
  float x, y, z;
  float radius;
  float r, g, b; // 0..1 sRGB
  float intensity;
};

// Camera, lighting, atmosphere & post-processing snapshot for one 3D frame
struct GpuFrameParams {
  int width = 640;
  int height = 480;
  float clear_r = 0.0f, clear_g = 0.0f, clear_b = 0.0f;
  bool sky_drawn = false;
  float sky_top_r = 0.05f, sky_top_g = 0.07f, sky_top_b = 0.16f;
  float sky_bot_r = 0.13f, sky_bot_g = 0.20f, sky_bot_b = 0.35f;

  // Camera
  double cam_x = 0.0, cam_y = 1.8, cam_z = 6.0;
  double cam_yaw = 0.0, cam_pitch = 0.0, cam_roll = 0.0;
  double cam_fov = 70.0;
  double near_clip = 0.1, far_clip = 250.0;

  // Modes
  bool backface_cull = true;
  bool wireframe = false;
  int aa_mode = 1;            // 0 = off, 1 = 4x MSAA, 2 = 4x MSAA (max hw samples)
  bool shadows_enabled = true;
  int shadow_res = 512;
  bool bloom_enabled = true;
  float bloom_threshold = 0.88f;
  float bloom_intensity = 0.42f;
  bool tonemap_enabled = true;

  // Lighting
  float ambient_intensity = 0.30f;
  float ambient_r = 0.82f, ambient_g = 0.90f, ambient_b = 1.0f;
  float light_dx = -0.35f, light_dy = 0.82f, light_dz = 0.44f;
  float light_r = 1.0f, light_g = 0.96f, light_b = 0.88f;
  float light_intensity = 1.05f;
  const GpuPointLight* point_lights = nullptr;
  int point_light_count = 0;

  // Fog
  bool fog_enabled = false;
  float fog_start = 18.0f;
  float fog_end = 55.0f;
  float fog_r = 0.05f, fog_g = 0.07f, fog_b = 0.13f;

  // Swap / vsync control (0 = unlocked FPS, >0 = let caller pace frames)
  int target_fps = 0;
};

// VRAM-cached mesh draw command (sends only a 4x4 transform matrix uniform per draw)
struct GpuMeshDraw {
  int64_t mesh_id = -1;
  float tx = 0.0f, ty = 0.0f, tz = 0.0f;
  float rx = 0.0f, ry = 0.0f, rz = 0.0f;
  float sx = 1.0f, sy = 1.0f, sz = 1.0f;
  GpuMaterial mat;
};

// Initialize hardware-accelerated OpenGL 3.3 Core context on a Win32 HWND.
// Requests 4x MSAA (with automatic 2x/0x fallback). Returns false on Linux,
// headless mode, or drivers without OpenGL 3.3 Core (triggering SW fallback).
bool init(void* native_hwnd, int width, int height);

// Shut down and release all OpenGL VAOs, VBOs, FBOs, shaders, textures & WGL context.
void shutdown();

// Returns true when the OpenGL 3.3 Core GPU backend is active and ready.
bool is_active();

// Returns a short human-readable renderer info string (e.g. "OpenGL 3.3 | RTX 4060 | 4x MSAA").
const char* renderer_info();

// Upload or update a texture in GPU VRAM (RGBA8). Returns true on success.
bool upload_texture(int64_t tex_id, int width, int height, const uint8_t* rgba, uint64_t version);

// Delete a texture from GPU VRAM.
void delete_texture(int64_t tex_id);

// Upload or update a static mesh in GPU VRAM (VAO + VBO).
// After calling this, render_3d_frame() draws the mesh with only a 4x4 model matrix uniform!
bool upload_mesh(int64_t mesh_id, const GpuVertex* verts, size_t vert_count, uint64_t version);

// Clear/delete a mesh VBO from GPU VRAM.
void delete_mesh(int64_t mesh_id);

// Render an entire 3D frame on the GPU:
//   Pass 0: Directional shadow map (GL_DEPTH_COMPONENT24 + 3x3 PCF)
//   Pass 1: 4x MSAA HDR scene (sky, sun halo, PBR-lite dynamic tris + VRAM meshes + lines + fog)
//   Pass 2: Quarter-res separable HDR bloom (bright extract + ping-pong Gaussian blur)
//   Pass 3: ACES Filmic tone mapping + vignette + gamma -> default backbuffer
void render_3d_frame(const GpuFrameParams& params,
                     const GpuTri* tris, size_t tri_count,
                     const GpuMeshDraw* mesh_draws, size_t mesh_draw_count,
                     const GpuLine* lines, size_t line_count);

// If no 3D frame was rendered this cycle, clear the default backbuffer to RGB (0..1).
void clear_backbuffer(float r, float g, float b);

// Upload the dirty horizontal band [dirty_y0, dirty_y1] of the RGBA8 2D HUD overlay
// texture and composite it over the GPU backbuffer with alpha blending.
void draw_hud_overlay(int width, int height, const uint8_t* rgba,
                      bool upload, int dirty_y0, int dirty_y1);

// Swap front/back GPU buffers (respecting viewport size).
void present(void* native_hwnd, int target_fps);

// Read back the final sRGB backbuffer into out_rgb (width * height * 3) for save_frame().
bool readback_rgb(int width, int height, uint8_t* out_rgb);

// Handle window resize (updates internal viewport tracking).
void on_resize(int width, int height);

} // namespace lityx_gl
