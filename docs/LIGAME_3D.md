## LiGame 3D API (initial renderer)

LiGame's initial 3D implementation is a CPU software rasterizer over the existing framebuffer. It provides a perspective camera, depth buffer, transformed cube meshes, flat directional lighting, planes, and UV-style latitude/longitude sphere tessellation. This is a foundational renderer, not yet a GPU renderer or a full production engine.

```lx
import ligame;

ligame.init("3D Test", 1280, 720);
ligame.set_camera3d(0.0, 1.7, 6.0, 0.0, 0.0, 70.0);

while (ligame.is_open()) {
    ligame.clear(8, 12, 24);
    ligame.begin_3d();
    ligame.plane3d(0.0, 0.0, -8.0, 20.0, 20.0, 30, 45, 65);
    ligame.cube3d(0.0, 1.0, -8.0, 2.0, 0.0, 25.0, 0.0, 60, 180, 240);
    ligame.sphere3d(3.0, 1.0, -10.0, 0.8, 12, 240, 90, 130);
    ligame.present();
}

ligame.close();
```

Available 3D calls:

- `ligame.set_camera3d(x, y, z, yaw_degrees, pitch_degrees, fov_degrees)`
- `ligame.begin_3d()` — clears the depth buffer for the new 3D pass.
- `ligame.cube3d(x, y, z, size, rot_x, rot_y, rot_z, r, g, b)`
- `ligame.plane3d(x, y, z, width, depth, r, g, b)` — horizontal plane.
- `ligame.sphere3d(x, y, z, radius, segments, r, g, b)`

Coordinates use Y as the up axis. Camera yaw and pitch are in degrees. FOV is clamped to 25–120 degrees. `begin_3d()` should be called once per frame before drawing 3D geometry. The 2D drawing functions can then be used for HUD overlays before `present()`.


## Runtime selection

The native C++ runtime contains the CPU 3D rasterizer. The Fast VM currently implements the 2D LiGame surface only. The VS Code extension and Windows launcher therefore detect `begin_3d`, `set_camera3d`, `cube3d`, `plane3d`, and `sphere3d` calls and route those files to the embedded native compiler (`lx-native.exe run <file>`). Native execution requires `clang++` and `llc` to be available in `PATH`, because the compiler builds the C++ runtime and links the generated LLVM IR at run time.

The LiGame 3D smoke test checks actual framebuffer pixels against the configured clear color; it does not treat a correctly sized but empty framebuffer as a passing render.
