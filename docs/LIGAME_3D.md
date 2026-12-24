# LiGame 2D & 3D Ultra Engine (Lityx)

`ligame` is Lityx's standalone native C++17 2D & 3D game engine — compiled directly into Lityx native executables via the Rust/LLVM backend and powered by a **zero-dependency OpenGL 3.3 Core GPU renderer** (`1.3.0-ligame3d-opengl`).

## What's New in OpenGL 3.3 GPU (`1.3.0-ligame3d-opengl`)

1. **Hardware-Accelerated GPU Pipeline (Zero External SDKs)**:
   - Dynamically loads built-in Windows `opengl32.dll` + `gdi32.dll` (no GLAD/GLEW/Raylib/SDL install required) and requests an **OpenGL 3.3 Core Profile** context.
   - Automatically falls back to the CPU software rasterizer when headless, on Linux, or on systems without OpenGL 3.3.
2. **Real VRAM Caching (VAO / VBO / Mipmapped Textures)**:
   - `ligame.mesh_draw()` uploads mesh geometry once into GPU VRAM (`GL_STATIC_DRAW`) and sends only a `4x4` model matrix + `3x3` normal matrix uniform per draw.
   - Procedural and BMP textures live in GPU VRAM with hardware trilinear mipmaps (`GL_LINEAR_MIPMAP_LINEAR`) and anisotropic filtering (up to 8×).
   - Dynamic primitives (`cube3d`, `sphere3d`, `box3d`, etc.) are material-batched into a single streaming VBO with buffer orphaning.
3. **Hardware 4× MSAA**:
   - Requests `WGL_SAMPLES_ARB = 4` (with automatic `2×` / `0×` fallback) and renders the 3D scene into a `4× MSAA` `RGBA16F` HDR renderbuffer resolved via `glBlitFramebuffer`.
4. **GPU Shaders & Dirty-Band 2D HUD Overlay**:
   - Full GLSL 330 Core passes: directional shadow map (`3×3` PCF), exact perspective sky + HDR sun corona, PBR-lite lighting + 16 point lights + fog, quarter-res separable HDR bloom, ACES filmic tone mapping + vignette.
   - Existing `.lx` 2D HUD calls (`text`, `panel`, `bar`, `rect`, etc.) composite cleanly via a dirty-band `glTexSubImage2D` alpha overlay with zero changes to `.lx` game code.

## 3D Ultra Rendering Stages (`1.2.0`+)

1. **Deferred HDR Rendering Pipeline (`begin_3d()` / `end_3d()`)**:
   - Calling `ligame.end_3d()` (or any 2D draw call / `present()`) executes the full multi-pass HDR pipeline before crisp 2D HUD overlays are drawn.
2. **Real Shadows (Pass 1 — Directional PCF Shadow Map)**:
   - Orthographic directional shadow map (`512x512` default, configurable via `set_shadow_res(res)`).
   - Slope-scaled depth bias prevents shadow acne; `3x3` PCF sampling produces soft realistic shadow edges.
3. **Perspective-Correct Textures & PBR-like Materials (Pass 2)**:
   - Perspective-correct UV mapping (`u/z, v/z, 1/z`) with bilinear filtering.
   - Smooth interpolated vertex normals on spheres, cylinders, cones, tori, terrain, and `mesh_recompute_normals()`.
   - Built-in subtle surface grain and edge beveling even when `tex_id == 0` so objects never look like flat solid plastic.
   - Hemisphere sky/ground ambient bounce, shadowed directional Blinn-Phong + metallic specular tint, dynamic point lights, Fresnel rim highlight, HDR emissive glow, smoothstep atmospheric fog, and sun disc + corona halo.
4. **HDR Bloom, ACES Tone Mapping & Anti-Aliasing (Pass 3)**:
   - **Bloom (`set_bloom`)**: Quarter-resolution soft bright-pass extract → 2× separable 7-tap H+V Gaussian blur → bilinear additive upsample.
   - **ACES Filmic Tone Mapping (`set_tonemap`)**: Natural highlight roll-off, vignette, and fast linear↔sRGB gamma.
   - **Anti-Aliasing (`set_aa`)**: `0` = Off, `1` = FXAA edge smoothing (default), `2` = 2× SSAA supersampling.
5. **Exact Perspective Horizon Fix**:
   - Replaced the old approximate sky formula with exact perspective projection (`height * 0.5 + focal * tan(pitch)`) + horizon scatter band so camera pitch and 3D ground geometry always align truthfully.

## 3D Ultra API Reference

### Quality, Post-Processing & Materials
- `ligame.end_3d()` — Flush queued 3D scene through shadows → HDR lighting → bloom → ACES → AA
- `ligame.set_aa(mode)` — `0` = Off, `1` = FXAA (default), `2` = 2× SSAA
- `ligame.set_shadows(enabled)` — Enable/disable directional PCF shadow mapping
- `ligame.set_shadow_res(res)` — Shadow map resolution (`128`..`2048`, default `512`)
- `ligame.set_bloom(enabled, threshold, intensity)` — HDR bloom glow controls
- `ligame.set_tonemap(enabled)` — Toggle ACES filmic tone mapping
- `ligame.set_material(roughness, metallic, emissive)` — Active PBR-like surface material

### Textures & UV Meshes
- `ligame.tex_new(width, height)` -> `int` texture ID
- `ligame.tex_free(tex_id)`
- `ligame.tex_set_pixel(tex_id, x, y, r, g, b, a)`
- `ligame.tex_load_bmp(path)` -> `int` texture ID (24/32-bit uncompressed BMP)
- `ligame.tex_procedural(kind, size, r1, g1, b1, r2, g2, b2)` -> `int` texture ID
  - `0` = Beveled architectural deck tile
  - `1` = Brushed sci-fi metal plating with rivets
  - `2` = Stone / brick masonry with FBM grain
  - `3` = Wood grain planks
  - `4` = Organic grass / moss FBM
  - `5` = Crystal / hexagonal energy grid
  - `6` = Water / plasma caustic ripples
  - `7` = Hazard stripes / carbon diagonal weave
- `ligame.bind_texture(tex_id)` — Bind texture (`0` disables texture sampling)
- `ligame.mesh_add_tri_uv(id, x1,y1,z1,u1,v1, x2,y2,z2,u2,v2, x3,y3,z3,u3,v3, r,g,b)`
- `ligame.mesh_recompute_normals(id)` — Compute smooth area-weighted vertex normals

### Camera, Lighting, Primitives & Collision
- Camera: `begin_3d`, `set_camera3d`, `set_camera3d_roll`, `look_at3d`, `camera_move`, `camera_rotate`, `camera_x/y/z/yaw/pitch`, `set_fov`, `set_clip_planes`, `set_backface_cull`, `set_wireframe`
- Atmosphere: `set_ambient_light`, `set_light_dir`, `add_point_light`, `clear_lights`, `set_fog`, `set_sky_gradient`, `draw_sky`
- Primitives: `cube3d`, `box3d`, `plane3d`, `floor_checker3d`, `sphere3d`, `cylinder3d`, `cone3d`, `pyramid3d`, `torus3d`, `terrain3d`, `grid3d`, `line3d`, `triangle3d`, `quad3d`, `cube_wire3d`, `axes3d`, `billboard3d`, `particle3d`
- Meshes: `mesh_new`, `mesh_clear`, `mesh_add_tri`, `mesh_add_tri_uv`, `mesh_recompute_normals`, `mesh_draw`
- Math/Physics: `dist3d`, `collide_aabb3d`, `collide_sphere3d`, `ray_sphere_hit`, `project_x3d`, `project_y3d`, `triangle_count`

## Interactive Demo

See [`examples/src/main/sky_runner_3d.lx`](../examples/src/main/sky_runner_3d.lx) for a full 3D Ultra game with procedural textures, metallic hover craft, emissive bloom crystals, soft PCF shadows, FXAA/SSAA switching (`X`), shadow toggle (`G`), bloom toggle (`B`), and wireframe toggle (`F`).

## Windows Rebuild Note

To rebuild the bundled `vscode-lityx\bin\lx-native.exe` on Windows with Rust + LLVM:

```powershell
scripts\build-vsix-windows.ps1
```
