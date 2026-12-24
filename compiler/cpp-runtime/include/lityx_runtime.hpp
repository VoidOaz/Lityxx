#ifndef LITYX_RUNTIME_HPP
#define LITYX_RUNTIME_HPP

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LxString {
  int64_t length;
  char data[1];
} LxString;

typedef struct LxArray {
  int64_t length;
  int64_t capacity;
  uint8_t elem_is_ptr;
  int64_t* items;
} LxArray;

typedef struct LxInstance {
  int64_t class_id;
  uint16_t field_count;
  uint64_t ptr_mask;
  int64_t fields[1];
} LxInstance;

typedef enum : uint8_t {
  LX_DYN_NULL = 0,
  LX_DYN_INT = 1,
  LX_DYN_FLOAT = 2,
  LX_DYN_BOOL = 3,
  LX_DYN_STR = 4,
  LX_DYN_ARRAY = 5,
  LX_DYN_MAP = 6
} LxDynTag;

typedef struct LxDyn {
  uint8_t tag;
  int64_t raw;
} LxDyn;

typedef struct LxMapEntry {
  LxString* key;
  LxDyn* val;
} LxMapEntry;

typedef struct LxMap {
  int64_t length;
  int64_t capacity;
  LxMapEntry* entries;
} LxMap;

// Runtime lifecycle
void lx_rt_init(void);
void lx_rt_shutdown(void);

// I/O (print / println / io.*)
void lx_print_str(const LxString* s);
void lx_print_cstr(const char* s);
void lx_print_int(int64_t v);
void lx_print_float(double v);
void lx_print_bool(uint8_t v);
void lx_print_dyn(const LxDyn* d);
void lx_println_empty(void);
LxString* lx_input_line(void);
LxString* lx_io_input_prompt(const LxString* prompt);
LxString* lx_io_read_file(const LxString* path);
uint8_t lx_io_write_file(const LxString* path, const LxString* content);
uint8_t lx_io_exists(const LxString* path);

// Dynamic boxed values (used by Map / JSON / HTTP)
LxDyn* lx_dyn_null(void);
LxDyn* lx_dyn_int(int64_t v);
LxDyn* lx_dyn_float(double v);
LxDyn* lx_dyn_bool(uint8_t v);
LxDyn* lx_dyn_ptr(void* p);
int64_t lx_dyn_to_i64(const LxDyn* d);
double lx_dyn_to_double(const LxDyn* d);
uint8_t lx_dyn_to_bool(const LxDyn* d);
LxString* lx_dyn_to_str(const LxDyn* d);
LxDyn* lx_dyn_index_str(const LxDyn* d, const LxString* key);
LxDyn* lx_dyn_index_int(const LxDyn* d, int64_t idx);
int64_t lx_dyn_len(const LxDyn* d);
uint8_t lx_dyn_eq(const LxDyn* a, const LxDyn* b);

// Strings (GC-managed, UTF-8 & Turkish-aware)
LxString* lx_str_from_cstr(const char* cstr);
LxString* lx_str_from_bytes(const char* data, int64_t len);
LxString* lx_str_concat(const LxString* a, const LxString* b);
int64_t lx_str_len(const LxString* s);
int64_t lx_str_char_len(const LxString* s);
int64_t lx_str_byte_len(const LxString* s);
uint8_t lx_str_is_empty(const LxString* s);
uint8_t lx_str_eq(const LxString* a, const LxString* b);
LxString* lx_str_upper(const LxString* s);
LxString* lx_str_lower(const LxString* s);
LxString* lx_str_title(const LxString* s);
LxString* lx_str_capitalize(const LxString* s);
LxString* lx_str_reverse(const LxString* s);
LxString* lx_str_slugify(const LxString* s);
LxString* lx_str_pad_left(const LxString* s, int64_t width, const LxString* fill);
LxString* lx_str_pad_right(const LxString* s, int64_t width, const LxString* fill);
LxString* lx_str_trim(const LxString* s);
uint8_t lx_str_contains(const LxString* haystack, const LxString* needle);
uint8_t lx_str_starts_with(const LxString* s, const LxString* prefix);
uint8_t lx_str_ends_with(const LxString* s, const LxString* suffix);
int64_t lx_str_index_of(const LxString* s, const LxString* needle);
LxString* lx_str_replace(const LxString* s, const LxString* from, const LxString* to);
LxArray* lx_str_split(const LxString* s, const LxString* sep);
LxString* lx_str_substr(const LxString* s, int64_t start, int64_t len);
LxString* lx_str_repeat(const LxString* s, int64_t count);
LxString* lx_str_char_at(const LxString* s, int64_t idx);
int64_t lx_str_to_int(const LxString* s);
double lx_str_to_float(const LxString* s);
LxString* lx_int_to_str(int64_t v);
LxString* lx_float_to_str(double v);
LxString* lx_bool_to_str(uint8_t v);

// Arrays (GC-managed)
LxArray* lx_array_new(int64_t initial_cap, uint8_t elem_is_ptr);
void lx_array_push(LxArray* arr, int64_t value);
int64_t lx_array_pop(LxArray* arr);
int64_t lx_array_get(const LxArray* arr, int64_t index);
void lx_array_set(LxArray* arr, int64_t index, int64_t value);
int64_t lx_array_len(const LxArray* arr);
void lx_array_reverse(LxArray* arr);
uint8_t lx_array_contains(const LxArray* arr, int64_t value);
int64_t lx_array_index_of(const LxArray* arr, int64_t value);
LxString* lx_array_join(const LxArray* arr, const LxString* sep);
LxArray* lx_array_slice(const LxArray* arr, int64_t start, int64_t end);
void lx_array_clear(LxArray* arr);

// Maps / Dictionaries (GC-managed)
LxMap* lx_map_new(int64_t initial_cap);
void lx_map_set(LxMap* m, const LxString* key, LxDyn* val);
LxDyn* lx_map_get(const LxMap* m, const LxString* key);
uint8_t lx_map_has(const LxMap* m, const LxString* key);
uint8_t lx_map_remove(LxMap* m, const LxString* key);
int64_t lx_map_len(const LxMap* m);
LxArray* lx_map_keys(const LxMap* m);
LxArray* lx_map_values(const LxMap* m);
void lx_map_clear(LxMap* m);

// Class / Struct instances (GC-managed)
LxInstance* lx_instance_new(int64_t class_id, uint16_t field_count, uint64_t ptr_mask);
int64_t lx_instance_get(const LxInstance* inst, uint16_t field_idx);
void lx_instance_set(LxInstance* inst, uint16_t field_idx, int64_t value);

// Standard library: math
int64_t lx_math_add(int64_t a, int64_t b);
int64_t lx_math_sub(int64_t a, int64_t b);
int64_t lx_math_mul(int64_t a, int64_t b);
int64_t lx_math_div(int64_t a, int64_t b);
int64_t lx_math_mod(int64_t a, int64_t b);
double lx_math_fadd(double a, double b);
double lx_math_fsub(double a, double b);
double lx_math_fmul(double a, double b);
double lx_math_fdiv(double a, double b);
double lx_math_pow(double base, double exp);
double lx_math_sqrt(double x);
double lx_math_hypot(double a, double b);
double lx_math_fabs(double x);
int64_t lx_math_abs(int64_t x);
int64_t lx_math_min(int64_t a, int64_t b);
int64_t lx_math_max(int64_t a, int64_t b);
int64_t lx_math_clamp(int64_t x, int64_t lo, int64_t hi);
double lx_math_sin(double x);
double lx_math_cos(double x);
double lx_math_tan(double x);
double lx_math_log(double x);
double lx_math_exp(double x);
double lx_math_floor(double x);
double lx_math_ceil(double x);
double lx_math_round(double x);
double lx_math_rand(void);
int64_t lx_math_rand_int(int64_t lo, int64_t hi);
double lx_math_pi(void);
double lx_math_e(void);

// Standard library: random
void lx_random_seed(int64_t seed);
int64_t lx_random_int(int64_t lo, int64_t hi);
double lx_random_float(void);
double lx_random_range(double lo, double hi);
uint8_t lx_random_bool(void);
uint8_t lx_random_chance(double prob);
LxString* lx_random_uuid(void);
int64_t lx_random_choice(const LxArray* arr);
LxArray* lx_random_shuffle(LxArray* arr);

// Standard library: time
int64_t lx_time_now(void);
int64_t lx_time_unix(void);
int64_t lx_time_mono_ns(void);
int64_t lx_time_mono_ms(void);
void lx_time_sleep(int64_t ms);
LxString* lx_time_iso(void);
LxString* lx_time_format(int64_t unix_ms);

// Standard library: os (hardware info, env, filesystem, process)
LxString* lx_os_name(void);
LxString* lx_os_arch(void);
int64_t lx_os_cpu_count(void);
int64_t lx_os_memory_mb(void);
LxString* lx_os_hostname(void);
LxString* lx_os_user(void);
LxString* lx_os_cwd(void);
LxString* lx_os_env(const LxString* key);
uint8_t lx_os_set_env(const LxString* key, const LxString* val);
int64_t lx_os_pid(void);
uint8_t lx_os_append_file(const LxString* path, const LxString* content);
uint8_t lx_os_is_dir(const LxString* path);
uint8_t lx_os_is_file(const LxString* path);
int64_t lx_os_file_size(const LxString* path);
uint8_t lx_os_mkdir(const LxString* path);
uint8_t lx_os_remove(const LxString* path);
LxArray* lx_os_list_dir(const LxString* path);
LxString* lx_os_exec(const LxString* cmd);
int64_t lx_os_exec_code(const LxString* cmd);

// Standard library: json
LxDyn* lx_json_parse(const LxString* text);
LxString* lx_json_stringify_dyn(const LxDyn* val);
LxString* lx_json_pretty_dyn(const LxDyn* val);
uint8_t lx_json_valid(const LxString* text);

// Standard library: http
LxMap* lx_http_get(const LxString* url);
LxMap* lx_http_post(const LxString* url, const LxString* body, const LxString* content_type);
LxMap* lx_http_request(const LxString* method, const LxString* url, const LxString* body, const LxMap* headers);
uint8_t lx_http_download(const LxString* url, const LxString* dest_path);
uint8_t lx_http_serve_once(int64_t port, int64_t status, const LxString* body, const LxString* content_type);
LxString* lx_http_url_encode(const LxString* s);
LxString* lx_http_url_decode(const LxString* s);

// Standard library: ligame (2D & 3D Game Engine — Win32 GDI native window + cross-platform framebuffer)
uint8_t lx_ligame_init(const LxString* title, int64_t width, int64_t height);
void lx_ligame_set_headless(uint8_t headless);
void lx_ligame_set_title(const LxString* title);
void lx_ligame_set_cursor(uint8_t visible);
void lx_ligame_limit_fps(int64_t target_fps);
uint8_t lx_ligame_is_open(void);
void lx_ligame_clear(int64_t r, int64_t g, int64_t b);
void lx_ligame_pixel(int64_t x, int64_t y, int64_t r, int64_t g, int64_t b);
void lx_ligame_rect(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b);
void lx_ligame_rect_alpha(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b, int64_t a);
void lx_ligame_rect_outline(int64_t x, int64_t y, int64_t w, int64_t h, int64_t r, int64_t g, int64_t b);
void lx_ligame_rounded_rect(int64_t x, int64_t y, int64_t w, int64_t h, int64_t radius, int64_t r, int64_t g, int64_t b);
void lx_ligame_gradient_rect(int64_t x, int64_t y, int64_t w, int64_t h,
                             int64_t r1, int64_t g1, int64_t b1,
                             int64_t r2, int64_t g2, int64_t b2, uint8_t vertical);
void lx_ligame_circle(int64_t cx, int64_t cy, int64_t radius, int64_t r, int64_t g, int64_t b);
void lx_ligame_circle_outline(int64_t cx, int64_t cy, int64_t radius, int64_t r, int64_t g, int64_t b);
void lx_ligame_ellipse(int64_t cx, int64_t cy, int64_t rx, int64_t ry, int64_t r, int64_t g, int64_t b);
void lx_ligame_triangle(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t x3, int64_t y3,
                        int64_t r, int64_t g, int64_t b);
void lx_ligame_line(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t r, int64_t g, int64_t b);
void lx_ligame_line_thick(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t thickness,
                          int64_t r, int64_t g, int64_t b);
void lx_ligame_bar(int64_t x, int64_t y, int64_t w, int64_t h, double ratio,
                   int64_t fgr, int64_t fgg, int64_t fgb,
                   int64_t bgr, int64_t bgg, int64_t bgb);
void lx_ligame_panel(int64_t x, int64_t y, int64_t w, int64_t h,
                     int64_t bgr, int64_t bgg, int64_t bgb,
                     int64_t br, int64_t bg, int64_t bb, int64_t alpha);
void lx_ligame_text(int64_t x, int64_t y, const LxString* msg, int64_t r, int64_t g, int64_t b);
void lx_ligame_text_scaled(int64_t x, int64_t y, const LxString* msg, int64_t scale, int64_t r, int64_t g, int64_t b);
void lx_ligame_text_center(int64_t cx, int64_t y, const LxString* msg, int64_t scale, int64_t r, int64_t g, int64_t b);

// LiGame 3D pipeline & lighting
void lx_ligame_begin_3d(void);
void lx_ligame_set_camera3d(double x, double y, double z, double yaw, double pitch, double fov);
void lx_ligame_set_camera3d_roll(double x, double y, double z, double yaw, double pitch, double roll, double fov);
void lx_ligame_look_at3d(double tx, double ty, double tz);
void lx_ligame_camera_move(double forward, double right, double up);
void lx_ligame_camera_rotate(double dyaw, double dpitch);
double lx_ligame_camera_x(void);
double lx_ligame_camera_y(void);
double lx_ligame_camera_z(void);
double lx_ligame_camera_yaw(void);
double lx_ligame_camera_pitch(void);
void lx_ligame_set_fov(double fov);
void lx_ligame_set_clip_planes(double near_z, double far_z);
void lx_ligame_set_backface_cull(uint8_t enabled);
void lx_ligame_set_wireframe(uint8_t enabled);
void lx_ligame_set_ambient_light(double intensity, int64_t r, int64_t g, int64_t b);
void lx_ligame_set_light_dir(double dx, double dy, double dz, int64_t r, int64_t g, int64_t b, double intensity);
void lx_ligame_add_point_light(double x, double y, double z, double radius, int64_t r, int64_t g, int64_t b, double intensity);
void lx_ligame_clear_lights(void);
void lx_ligame_set_fog(uint8_t enabled, double start_dist, double end_dist, int64_t r, int64_t g, int64_t b);
void lx_ligame_set_sky_gradient(int64_t top_r, int64_t top_g, int64_t top_b, int64_t bot_r, int64_t bot_g, int64_t bot_b);
void lx_ligame_draw_sky(void);

// LiGame 3D primitives & meshes
void lx_ligame_cube3d(double x, double y, double z, double size, double rx, double ry, double rz, int64_t r, int64_t g, int64_t b);
void lx_ligame_box3d(double x, double y, double z, double w, double h, double d, double rx, double ry, double rz, int64_t r, int64_t g, int64_t b);
void lx_ligame_plane3d(double x, double y, double z, double width, double depth, int64_t r, int64_t g, int64_t b);
void lx_ligame_floor_checker3d(double x, double y, double z, double size, int64_t tiles,
                               int64_t r1, int64_t g1, int64_t b1, int64_t r2, int64_t g2, int64_t b2);
void lx_ligame_sphere3d(double x, double y, double z, double radius, int64_t segments, int64_t r, int64_t g, int64_t b);
void lx_ligame_cylinder3d(double x, double y, double z, double radius, double height, int64_t segments, int64_t r, int64_t g, int64_t b);
void lx_ligame_cone3d(double x, double y, double z, double radius, double height, int64_t segments, int64_t r, int64_t g, int64_t b);
void lx_ligame_pyramid3d(double x, double y, double z, double base_size, double height, double rot_y, int64_t r, int64_t g, int64_t b);
void lx_ligame_torus3d(double x, double y, double z, double major_r, double minor_r, int64_t seg_u, int64_t seg_v,
                       double rx, double ry, double rz, int64_t r, int64_t g, int64_t b);
void lx_ligame_terrain3d(double x, double y, double z, double width, double depth, int64_t segs,
                         double height_scale, int64_t r, int64_t g, int64_t b);
void lx_ligame_grid3d(double x, double y, double z, double size, int64_t divisions, int64_t r, int64_t g, int64_t b);
void lx_ligame_line3d(double x1, double y1, double z1, double x2, double y2, double z2, int64_t r, int64_t g, int64_t b);
void lx_ligame_triangle3d(double x1, double y1, double z1, double x2, double y2, double z2, double x3, double y3, double z3,
                          int64_t r, int64_t g, int64_t b);
void lx_ligame_quad3d(double x1, double y1, double z1, double x2, double y2, double z2,
                      double x3, double y3, double z3, double x4, double y4, double z4,
                      int64_t r, int64_t g, int64_t b);
void lx_ligame_cube_wire3d(double x, double y, double z, double size, double rx, double ry, double rz, int64_t r, int64_t g, int64_t b);
void lx_ligame_axes3d(double x, double y, double z, double length);
void lx_ligame_billboard3d(double x, double y, double z, double size, int64_t r, int64_t g, int64_t b);
void lx_ligame_particle3d(double x, double y, double z, double size, int64_t r, int64_t g, int64_t b);

int64_t lx_ligame_mesh_new(void);
void lx_ligame_mesh_clear(int64_t id);
void lx_ligame_mesh_add_tri(int64_t id,
                            double x1, double y1, double z1,
                            double x2, double y2, double z2,
                            double x3, double y3, double z3,
                            int64_t r, int64_t g, int64_t b);
void lx_ligame_mesh_draw(int64_t id, double tx, double ty, double tz,
                         double rx, double ry, double rz, double sx, double sy, double sz);

// LiGame 3D math, collision, raycast & projection
double lx_ligame_dist3d(double x1, double y1, double z1, double x2, double y2, double z2);
uint8_t lx_ligame_collide_aabb3d(double x1, double y1, double z1, double w1, double h1, double d1,
                                 double x2, double y2, double z2, double w2, double h2, double d2);
uint8_t lx_ligame_collide_sphere3d(double x1, double y1, double z1, double r1,
                                   double x2, double y2, double z2, double r2);
double lx_ligame_ray_sphere_hit(double ox, double oy, double oz, double dx, double dy, double dz,
                                double cx, double cy, double cz, double r);
int64_t lx_ligame_project_x3d(double x, double y, double z);
int64_t lx_ligame_project_y3d(double x, double y, double z);
int64_t lx_ligame_triangle_count(void);

// LiGame 3D Ultra: Textures, Materials, Shadows, Bloom, Tone Mapping & Anti-Aliasing
void lx_ligame_end_3d(void);
void lx_ligame_set_aa(int64_t mode);
void lx_ligame_set_shadows(uint8_t enabled);
void lx_ligame_set_shadow_res(int64_t res);
void lx_ligame_set_bloom(uint8_t enabled, double threshold, double intensity);
void lx_ligame_set_tonemap(uint8_t enabled);
void lx_ligame_set_material(double roughness, double metallic, double emissive);
int64_t lx_ligame_tex_new(int64_t width, int64_t height);
void lx_ligame_tex_free(int64_t id);
void lx_ligame_tex_set_pixel(int64_t id, int64_t x, int64_t y, int64_t r, int64_t g, int64_t b, int64_t a);
int64_t lx_ligame_tex_load_bmp(const LxString* path);
int64_t lx_ligame_tex_procedural(int64_t kind, int64_t size,
                                 int64_t r1, int64_t g1, int64_t b1,
                                 int64_t r2, int64_t g2, int64_t b2);
void lx_ligame_bind_texture(int64_t id);
void lx_ligame_mesh_add_tri_uv(int64_t id,
                               double x1, double y1, double z1, double u1, double v1,
                               double x2, double y2, double z2, double u2, double v2,
                               double x3, double y3, double z3, double u3, double v3,
                               int64_t r, int64_t g, int64_t b);
void lx_ligame_mesh_recompute_normals(int64_t id);

// LiGame lifecycle, input & frame stats
void lx_ligame_present(void);
void lx_ligame_close(void);
uint8_t lx_ligame_save_frame(const LxString* path);
uint8_t lx_ligame_key_down(const LxString* key);
uint8_t lx_ligame_key_pressed(const LxString* key);
uint8_t lx_ligame_key_released(const LxString* key);
void lx_ligame_mock_key(const LxString* key, uint8_t down);
int64_t lx_ligame_mouse_x(void);
int64_t lx_ligame_mouse_y(void);
int64_t lx_ligame_mouse_dx(void);
int64_t lx_ligame_mouse_dy(void);
int64_t lx_ligame_mouse_wheel(void);
uint8_t lx_ligame_mouse_down(const LxString* btn);
uint8_t lx_ligame_collide_rect(int64_t x1, int64_t y1, int64_t w1, int64_t h1,
                               int64_t x2, int64_t y2, int64_t w2, int64_t h2);
uint8_t lx_ligame_collide_point_rect(int64_t px, int64_t py, int64_t x, int64_t y, int64_t w, int64_t h);
uint8_t lx_ligame_collide_circle(double x1, double y1, double r1, double x2, double y2, double r2);
double lx_ligame_fps(void);
double lx_ligame_delta(void);
double lx_ligame_time_elapsed(void);
int64_t lx_ligame_frame_count(void);
int64_t lx_ligame_width(void);
int64_t lx_ligame_height(void);

// Standard library: crypto & path
LxString* lx_crypto_sha256(const LxString* s);
LxString* lx_crypto_b64_encode(const LxString* s);
LxString* lx_crypto_b64_decode(const LxString* s);
LxString* lx_crypto_hex_encode(const LxString* s);
LxString* lx_path_join(const LxString* a, const LxString* b);
LxString* lx_path_basename(const LxString* p);
LxString* lx_path_dirname(const LxString* p);
LxString* lx_path_ext(const LxString* p);

// Standard library: sys & gc helpers
int64_t lx_clock_ms(void);
void lx_sys_sleep(int64_t ms);
void lx_exit(int64_t code);
void lx_assert(uint8_t cond, const LxString* msg);
int64_t lx_gc_live_count(void);
int64_t lx_gc_bytes(void);
int64_t lx_gc_peak_bytes(void);
int64_t lx_gc_total_freed(void);
int64_t lx_gc_collections(void);
void lx_gc_pause(void);
void lx_gc_resume(void);
uint8_t lx_gc_is_paused(void);
void lx_gc_set_threshold_i64(int64_t bytes);
LxString* lx_gc_report(void);

// Standard library: lai (Lityx AI — neural training, GPU/CPU backends, .lai format, test UI)
const char* lx_lai_devices_cstr(void);
const char* lx_lai_train_cstr(const char* data_path, const char* out_path);
const char* lx_lai_inspect_cstr(const char* lai_path);
const char* lx_lai_ask_cstr(const char* lai_path, const char* prompt, int32_t think_steps);
int32_t lx_lai_test_ui(const char* lai_path);

// Standard library: ffi (Foreign Function Interface — load C/C++/Rust/C# shared libraries)
int64_t lx_ffi_load(const LxString* path);
uint8_t lx_ffi_close(int64_t handle);
uint8_t lx_ffi_has(int64_t handle, const LxString* symbol);
int64_t lx_ffi_call_i64_0(int64_t handle, const LxString* symbol);
int64_t lx_ffi_call_i64_1(int64_t handle, const LxString* symbol, int64_t a);
int64_t lx_ffi_call_i64_2(int64_t handle, const LxString* symbol, int64_t a, int64_t b);
int64_t lx_ffi_call_i64_3(int64_t handle, const LxString* symbol, int64_t a, int64_t b, int64_t c);
double lx_ffi_call_f64_0(int64_t handle, const LxString* symbol);
double lx_ffi_call_f64_1(int64_t handle, const LxString* symbol, double a);
double lx_ffi_call_f64_2(int64_t handle, const LxString* symbol, double a, double b);
double lx_ffi_call_f64_3(int64_t handle, const LxString* symbol, double a, double b, double c);
LxString* lx_ffi_call_str_0(int64_t handle, const LxString* symbol);
LxString* lx_ffi_call_str_1(int64_t handle, const LxString* symbol, const LxString* a);

// Standard library: tr (Turkish UTF-8 language, collation & number-to-words)
LxString* lx_tr_upper(const LxString* s);
LxString* lx_tr_lower(const LxString* s);
LxString* lx_tr_title(const LxString* s);
LxString* lx_tr_fold(const LxString* s);
LxString* lx_tr_slug(const LxString* s);
int64_t lx_tr_compare(const LxString* a, const LxString* b);
uint8_t lx_tr_is_vowel(const LxString* ch);
int64_t lx_tr_count_vowels(const LxString* s);
int64_t lx_tr_word_count(const LxString* s);
LxString* lx_tr_number_to_words(int64_t n);

// Standard library: vec (2D/3D vector math helpers)
double lx_vec_len3(double x, double y, double z);
double lx_vec_dist3(double x1, double y1, double z1, double x2, double y2, double z2);
double lx_vec_dot3(double x1, double y1, double z1, double x2, double y2, double z2);
double lx_vec_lerp(double a, double b, double t);
double lx_vec_clamp(double x, double lo, double hi);
double lx_vec_smoothstep(double e0, double e1, double x);
double lx_vec_remap(double v, double a, double b, double c, double d);
double lx_vec_deg(double rad);
double lx_vec_rad(double deg);
double lx_vec_angle2d(double x1, double y1, double x2, double y2);

// Standard library: color (RGB/HEX/HSL/luminance helpers)
LxString* lx_color_rgb_hex(int64_t r, int64_t g, int64_t b);
int64_t lx_color_hex_r(const LxString* hex);
int64_t lx_color_hex_g(const LxString* hex);
int64_t lx_color_hex_b(const LxString* hex);
int64_t lx_color_lerp_r(int64_t r1, int64_t r2, double t);
int64_t lx_color_lerp_g(int64_t g1, int64_t g2, double t);
int64_t lx_color_lerp_b(int64_t b1, int64_t b2, double t);
int64_t lx_color_hsl_r(double h, double s, double l);
int64_t lx_color_hsl_g(double h, double s, double l);
int64_t lx_color_hsl_b(double h, double s, double l);
double lx_color_luma(int64_t r, int64_t g, int64_t b);

// Standard library: timer (high-resolution timing & formatting)
int64_t lx_timer_now_ms(void);
int64_t lx_timer_now_us(void);
int64_t lx_timer_since_ms(int64_t start_ms);
LxString* lx_timer_format_ms(int64_t ms);
double lx_timer_fps_from_ms(double frame_ms);

#ifdef __cplusplus
}
#endif

#endif // LITYX_RUNTIME_HPP
