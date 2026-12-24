use crate::ast::*;
use crate::sema::SemanticContext;
use std::collections::HashMap;
use std::fmt::Write as _;

pub struct LlvmEmitter<'a> {
    sema: &'a SemanticContext,
    out: String,
    globals: String,
    str_counter: usize,
    reg_counter: usize,
    label_counter: usize,
    block_terminated: bool,
    str_pool: HashMap<String, (String, usize)>,
    current_label: String,
    emit_shared: bool,
}

#[derive(Clone)]
struct VarSlot {
    ptr_reg: String,
    ty: TypeExpr,
}

impl<'a> LlvmEmitter<'a> {
    pub fn new(sema: &'a SemanticContext) -> Self {
        Self {
            sema,
            out: String::new(),
            globals: String::new(),
            str_counter: 0,
            reg_counter: 0,
            label_counter: 0,
            block_terminated: false,
            str_pool: HashMap::new(),
            current_label: "entry".to_string(),
            emit_shared: false,
        }
    }

    pub fn with_shared(mut self, shared: bool) -> Self {
        self.emit_shared = shared;
        self
    }

    fn next_reg(&mut self) -> String {
        self.reg_counter += 1;
        format!("%r{}", self.reg_counter)
    }

    fn next_label(&mut self, prefix: &str) -> String {
        self.label_counter += 1;
        format!("{}_{}", prefix, self.label_counter)
    }

    fn emit_label(&mut self, lbl: &str) {
        writeln!(self.out, "{}:", lbl).unwrap();
        self.current_label = lbl.to_string();
        self.block_terminated = false;
    }

    fn intern_cstr(&mut self, text: &str) -> (String, usize) {
        if let Some(existing) = self.str_pool.get(text) {
            return existing.clone();
        }
        self.str_counter += 1;
        let sym = format!("@.str.{}", self.str_counter);
        let mut escaped = String::new();
        let bytes = text.as_bytes();
        for &b in bytes {
            if b.is_ascii_graphic() && b != b'\\' && b != b'"' {
                escaped.push(b as char);
            } else if b == b' ' {
                escaped.push(' ');
            } else {
                let _ = write!(escaped, "\\{:02X}", b);
            }
        }
        let len = bytes.len() + 1;
        let _ = writeln!(
            self.globals,
            "{} = private unnamed_addr constant [{} x i8] c\"{}\\00\", align 1",
            sym, len, escaped
        );
        self.str_pool.insert(text.to_string(), (sym.clone(), len));
        (sym, len)
    }

    fn llvm_ty(ty: &TypeExpr) -> &'static str {
        match ty {
            TypeExpr::Float => "double",
            TypeExpr::Bool => "i1",
            TypeExpr::Void => "void",
            TypeExpr::Named(n) if n.starts_with("__enum_") || n.starts_with("__mod_") => "i64",
            TypeExpr::Str | TypeExpr::Array(_) | TypeExpr::Map | TypeExpr::Dyn | TypeExpr::Named(_) => "ptr",
            _ => "i64",
        }
    }

    pub fn emit_program(mut self, prog: &Program) -> String {
        let mut body = String::new();
        writeln!(body, "; Lityx Native LLVM IR Module").unwrap();
        writeln!(body, "declare void @lx_rt_init()").unwrap();
        writeln!(body, "declare void @lx_rt_shutdown()").unwrap();
        writeln!(body, "declare void @lx_gc_push_root(ptr)").unwrap();
        writeln!(body, "declare void @lx_gc_pop_roots(i64)").unwrap();
        writeln!(body, "declare void @lx_gc_collect()").unwrap();
        writeln!(body, "declare void @lx_gc_print_stats()").unwrap();
        writeln!(body, "declare i64 @lx_gc_live_count()").unwrap();
        writeln!(body, "declare i64 @lx_gc_bytes()").unwrap();
        writeln!(body, "declare i64 @lx_gc_peak_bytes()").unwrap();
        writeln!(body, "declare i64 @lx_gc_total_freed()").unwrap();
        writeln!(body, "declare i64 @lx_gc_collections()").unwrap();
        writeln!(body, "declare void @lx_gc_pause()").unwrap();
        writeln!(body, "declare void @lx_gc_resume()").unwrap();
        writeln!(body, "declare i8 @lx_gc_is_paused()").unwrap();
        writeln!(body, "declare void @lx_gc_set_threshold_i64(i64)").unwrap();
        writeln!(body, "declare ptr @lx_gc_report()").unwrap();
        writeln!(body, "declare ptr @lx_lai_devices_cstr()").unwrap();
        writeln!(body, "declare ptr @lx_lai_train_cstr(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_lai_inspect_cstr(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_lai_ask_cstr(ptr, ptr, i32)").unwrap();
        writeln!(body, "declare i32 @lx_lai_test_ui(ptr)").unwrap();
        writeln!(body, "declare void @lx_print_str(ptr)").unwrap();
        writeln!(body, "declare void @lx_print_int(i64)").unwrap();
        writeln!(body, "declare void @lx_print_float(double)").unwrap();
        writeln!(body, "declare void @lx_print_bool(i8)").unwrap();
        writeln!(body, "declare void @lx_print_dyn(ptr)").unwrap();
        writeln!(body, "declare void @lx_println_empty()").unwrap();
        writeln!(body, "declare ptr @lx_input_line()").unwrap();
        writeln!(body, "declare ptr @lx_io_input_prompt(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_io_read_file(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_io_write_file(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_io_exists(ptr)").unwrap();
        // Dynamic & Map
        writeln!(body, "declare ptr @lx_dyn_null()").unwrap();
        writeln!(body, "declare ptr @lx_dyn_int(i64)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_float(double)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_bool(i8)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_ptr(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_dyn_to_i64(ptr)").unwrap();
        writeln!(body, "declare double @lx_dyn_to_double(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_dyn_to_bool(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_to_str(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_index_str(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_dyn_index_int(ptr, i64)").unwrap();
        writeln!(body, "declare i64 @lx_dyn_len(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_dyn_eq(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_map_new(i64)").unwrap();
        writeln!(body, "declare void @lx_map_set(ptr, ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_map_get(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_map_has(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_map_remove(ptr, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_map_len(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_map_keys(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_map_values(ptr)").unwrap();
        writeln!(body, "declare void @lx_map_clear(ptr)").unwrap();
        // Strings & Arrays
        writeln!(body, "declare ptr @lx_str_from_cstr(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_concat(ptr, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_str_len(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_str_char_len(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_str_byte_len(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_str_is_empty(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_str_eq(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_upper(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_lower(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_title(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_capitalize(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_reverse(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_slugify(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_pad_left(ptr, i64, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_pad_right(ptr, i64, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_trim(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_str_contains(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_str_starts_with(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_str_ends_with(ptr, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_str_index_of(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_replace(ptr, ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_split(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_substr(ptr, i64, i64)").unwrap();
        writeln!(body, "declare ptr @lx_str_repeat(ptr, i64)").unwrap();
        writeln!(body, "declare ptr @lx_str_char_at(ptr, i64)").unwrap();
        writeln!(body, "declare i64 @lx_str_to_int(ptr)").unwrap();
        writeln!(body, "declare double @lx_str_to_float(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_int_to_str(i64)").unwrap();
        writeln!(body, "declare ptr @lx_float_to_str(double)").unwrap();
        writeln!(body, "declare ptr @lx_bool_to_str(i8)").unwrap();
        writeln!(body, "declare ptr @lx_array_new(i64, i8)").unwrap();
        writeln!(body, "declare void @lx_array_push(ptr, i64)").unwrap();
        writeln!(body, "declare i64 @lx_array_pop(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_array_get(ptr, i64)").unwrap();
        writeln!(body, "declare void @lx_array_set(ptr, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_array_len(ptr)").unwrap();
        writeln!(body, "declare void @lx_array_reverse(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_array_contains(ptr, i64)").unwrap();
        writeln!(body, "declare i64 @lx_array_index_of(ptr, i64)").unwrap();
        writeln!(body, "declare ptr @lx_array_join(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_array_slice(ptr, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_array_clear(ptr)").unwrap();
        // Instances & math
        writeln!(body, "declare ptr @lx_instance_new(i64, i16, i64)").unwrap();
        writeln!(body, "declare i64 @lx_instance_get(ptr, i16)").unwrap();
        writeln!(body, "declare void @lx_instance_set(ptr, i16, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_add(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_sub(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_mul(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_div(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_mod(i64, i64)").unwrap();
        writeln!(body, "declare double @lx_math_pow(double, double)").unwrap();
        writeln!(body, "declare double @lx_math_sqrt(double)").unwrap();
        writeln!(body, "declare double @lx_math_hypot(double, double)").unwrap();
        writeln!(body, "declare i64 @lx_math_abs(i64)").unwrap();
        writeln!(body, "declare double @lx_math_fabs(double)").unwrap();
        writeln!(body, "declare i64 @lx_math_min(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_max(i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_math_clamp(i64, i64, i64)").unwrap();
        writeln!(body, "declare double @lx_math_sin(double)").unwrap();
        writeln!(body, "declare double @lx_math_cos(double)").unwrap();
        writeln!(body, "declare double @lx_math_tan(double)").unwrap();
        writeln!(body, "declare double @lx_math_log(double)").unwrap();
        writeln!(body, "declare double @lx_math_exp(double)").unwrap();
        writeln!(body, "declare double @lx_math_floor(double)").unwrap();
        writeln!(body, "declare double @lx_math_ceil(double)").unwrap();
        writeln!(body, "declare double @lx_math_round(double)").unwrap();
        writeln!(body, "declare double @lx_math_rand()").unwrap();
        writeln!(body, "declare i64 @lx_math_rand_int(i64, i64)").unwrap();
        writeln!(body, "declare double @lx_math_pi()").unwrap();
        writeln!(body, "declare double @lx_math_e()").unwrap();
        // random
        writeln!(body, "declare void @lx_random_seed(i64)").unwrap();
        writeln!(body, "declare i64 @lx_random_int(i64, i64)").unwrap();
        writeln!(body, "declare double @lx_random_float()").unwrap();
        writeln!(body, "declare double @lx_random_range(double, double)").unwrap();
        writeln!(body, "declare i8 @lx_random_bool()").unwrap();
        writeln!(body, "declare i8 @lx_random_chance(double)").unwrap();
        writeln!(body, "declare ptr @lx_random_uuid()").unwrap();
        writeln!(body, "declare i64 @lx_random_choice(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_random_shuffle(ptr)").unwrap();
        // time
        writeln!(body, "declare i64 @lx_time_now()").unwrap();
        writeln!(body, "declare i64 @lx_time_unix()").unwrap();
        writeln!(body, "declare i64 @lx_time_mono_ns()").unwrap();
        writeln!(body, "declare i64 @lx_time_mono_ms()").unwrap();
        writeln!(body, "declare void @lx_time_sleep(i64)").unwrap();
        writeln!(body, "declare ptr @lx_time_iso()").unwrap();
        writeln!(body, "declare ptr @lx_time_format(i64)").unwrap();
        // os
        writeln!(body, "declare ptr @lx_os_name()").unwrap();
        writeln!(body, "declare ptr @lx_os_arch()").unwrap();
        writeln!(body, "declare i64 @lx_os_cpu_count()").unwrap();
        writeln!(body, "declare i64 @lx_os_memory_mb()").unwrap();
        writeln!(body, "declare ptr @lx_os_hostname()").unwrap();
        writeln!(body, "declare ptr @lx_os_user()").unwrap();
        writeln!(body, "declare ptr @lx_os_cwd()").unwrap();
        writeln!(body, "declare ptr @lx_os_env(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_os_set_env(ptr, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_os_pid()").unwrap();
        writeln!(body, "declare i8 @lx_os_append_file(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_os_is_dir(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_os_is_file(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_os_file_size(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_os_mkdir(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_os_remove(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_os_list_dir(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_os_exec(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_os_exec_code(ptr)").unwrap();
        // json
        writeln!(body, "declare ptr @lx_json_parse(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_json_stringify_dyn(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_json_pretty_dyn(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_json_valid(ptr)").unwrap();
        // http
        writeln!(body, "declare ptr @lx_http_get(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_http_post(ptr, ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_http_request(ptr, ptr, ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_http_download(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_http_serve_once(i64, i64, ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_http_url_encode(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_http_url_decode(ptr)").unwrap();
        // ligame 2D & 3D game engine
        writeln!(body, "declare i8 @lx_ligame_init(ptr, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_headless(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_title(ptr)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_cursor(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_limit_fps(i64)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_is_open()").unwrap();
        writeln!(body, "declare void @lx_ligame_clear(i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_pixel(i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rect(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rect_alpha(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rect_outline(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rounded_rect(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_gradient_rect(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_circle(i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_circle_outline(i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_ellipse(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_triangle(i64, i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_line(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_line_thick(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_bar(i64, i64, i64, i64, double, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_panel(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_text(i64, i64, ptr, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_text_scaled(i64, i64, ptr, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_text_center(i64, i64, ptr, i64, i64, i64, i64)").unwrap();
        // ligame 3D pipeline & lighting
        writeln!(body, "declare void @lx_ligame_begin_3d()").unwrap();
        writeln!(body, "declare void @lx_ligame_set_camera3d(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_camera3d_roll(double, double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_look_at3d(double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_camera_move(double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_camera_rotate(double, double)").unwrap();
        writeln!(body, "declare double @lx_ligame_camera_x()").unwrap();
        writeln!(body, "declare double @lx_ligame_camera_y()").unwrap();
        writeln!(body, "declare double @lx_ligame_camera_z()").unwrap();
        writeln!(body, "declare double @lx_ligame_camera_yaw()").unwrap();
        writeln!(body, "declare double @lx_ligame_camera_pitch()").unwrap();
        writeln!(body, "declare void @lx_ligame_set_fov(double)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_clip_planes(double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_backface_cull(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_wireframe(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_ambient_light(double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_light_dir(double, double, double, i64, i64, i64, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_add_point_light(double, double, double, double, i64, i64, i64, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_clear_lights()").unwrap();
        writeln!(body, "declare void @lx_ligame_set_fog(i8, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_sky_gradient(i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_draw_sky()").unwrap();
        // ligame 3D primitives & meshes
        writeln!(body, "declare void @lx_ligame_cube3d(double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_box3d(double, double, double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_plane3d(double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_floor_checker3d(double, double, double, double, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_sphere3d(double, double, double, double, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_cylinder3d(double, double, double, double, double, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_cone3d(double, double, double, double, double, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_pyramid3d(double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_torus3d(double, double, double, double, double, i64, i64, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_terrain3d(double, double, double, double, double, i64, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_grid3d(double, double, double, double, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_line3d(double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_triangle3d(double, double, double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_quad3d(double, double, double, double, double, double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_cube_wire3d(double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_axes3d(double, double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_billboard3d(double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_particle3d(double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mesh_new()").unwrap();
        writeln!(body, "declare void @lx_ligame_mesh_clear(i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_mesh_add_tri(i64, double, double, double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_mesh_draw(i64, double, double, double, double, double, double, double, double, double)").unwrap();
        // ligame 3D Ultra (AA, shadows, bloom, tonemap, materials, textures)
        writeln!(body, "declare void @lx_ligame_end_3d()").unwrap();
        writeln!(body, "declare void @lx_ligame_set_aa(i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_shadows(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_shadow_res(i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_bloom(i8, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_tonemap(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_material(double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_tex_new(i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_tex_free(i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_tex_set_pixel(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_tex_load_bmp(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_tex_procedural(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_bind_texture(i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_mesh_add_tri_uv(i64, double, double, double, double, double, double, double, double, double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_mesh_recompute_normals(i64)").unwrap();
        // ligame 3D math, collision, raycast & projection
        writeln!(body, "declare double @lx_ligame_dist3d(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_aabb3d(double, double, double, double, double, double, double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_sphere3d(double, double, double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_ligame_ray_sphere_hit(double, double, double, double, double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_project_x3d(double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_project_y3d(double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_triangle_count()").unwrap();
        // ligame lifecycle, input & stats
        writeln!(body, "declare void @lx_ligame_present()").unwrap();
        writeln!(body, "declare void @lx_ligame_close()").unwrap();
        writeln!(body, "declare i8 @lx_ligame_save_frame(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_key_down(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_key_pressed(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_key_released(ptr)").unwrap();
        writeln!(body, "declare void @lx_ligame_mock_key(ptr, i8)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_x()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_y()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_dx()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_dy()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_wheel()").unwrap();
        writeln!(body, "declare i8 @lx_ligame_mouse_down(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_rect(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_point_rect(i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_circle(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_ligame_fps()").unwrap();
        writeln!(body, "declare double @lx_ligame_delta()").unwrap();
        writeln!(body, "declare double @lx_ligame_time_elapsed()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_frame_count()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_width()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_height()").unwrap();
        // crypto & path
        writeln!(body, "declare ptr @lx_crypto_sha256(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_crypto_b64_encode(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_crypto_b64_decode(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_crypto_hex_encode(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_path_join(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_path_basename(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_path_dirname(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_path_ext(ptr)").unwrap();
        // C ABI interop & dynamic FFI
        writeln!(body, "declare i32 @lx_c_init()").unwrap();
        writeln!(body, "declare i32 @lx_c_is_initialized()").unwrap();
        writeln!(body, "declare ptr @lx_c_str_new(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_c_str_data(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_ffi_load(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ffi_close(i64)").unwrap();
        writeln!(body, "declare i8 @lx_ffi_has(i64, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_ffi_call_i64_0(i64, ptr)").unwrap();
        writeln!(body, "declare i64 @lx_ffi_call_i64_1(i64, ptr, i64)").unwrap();
        writeln!(body, "declare i64 @lx_ffi_call_i64_2(i64, ptr, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_ffi_call_i64_3(i64, ptr, i64, i64, i64)").unwrap();
        writeln!(body, "declare double @lx_ffi_call_f64_0(i64, ptr)").unwrap();
        writeln!(body, "declare double @lx_ffi_call_f64_1(i64, ptr, double)").unwrap();
        writeln!(body, "declare double @lx_ffi_call_f64_2(i64, ptr, double, double)").unwrap();
        writeln!(body, "declare double @lx_ffi_call_f64_3(i64, ptr, double, double, double)").unwrap();
        writeln!(body, "declare ptr @lx_ffi_call_str_0(i64, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_ffi_call_str_1(i64, ptr, ptr)").unwrap();
        // Lityx 20.0.0: tr, vec, color, timer
        writeln!(body, "declare ptr @lx_tr_upper(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_tr_lower(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_tr_title(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_tr_fold(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_tr_slug(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_tr_compare(ptr, ptr)").unwrap();
        writeln!(body, "declare i8 @lx_tr_is_vowel(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_tr_count_vowels(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_tr_word_count(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_tr_number_to_words(i64)").unwrap();
        writeln!(body, "declare double @lx_vec_len3(double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_dist3(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_dot3(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_lerp(double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_clamp(double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_smoothstep(double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_remap(double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_vec_deg(double)").unwrap();
        writeln!(body, "declare double @lx_vec_rad(double)").unwrap();
        writeln!(body, "declare double @lx_vec_angle2d(double, double, double, double)").unwrap();
        writeln!(body, "declare ptr @lx_color_rgb_hex(i64, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_color_hex_r(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_color_hex_g(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_color_hex_b(ptr)").unwrap();
        writeln!(body, "declare i64 @lx_color_lerp_r(i64, i64, double)").unwrap();
        writeln!(body, "declare i64 @lx_color_lerp_g(i64, i64, double)").unwrap();
        writeln!(body, "declare i64 @lx_color_lerp_b(i64, i64, double)").unwrap();
        writeln!(body, "declare i64 @lx_color_hsl_r(double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_color_hsl_g(double, double, double)").unwrap();
        writeln!(body, "declare i64 @lx_color_hsl_b(double, double, double)").unwrap();
        writeln!(body, "declare double @lx_color_luma(i64, i64, i64)").unwrap();
        writeln!(body, "declare i64 @lx_timer_now_ms()").unwrap();
        writeln!(body, "declare i64 @lx_timer_now_us()").unwrap();
        writeln!(body, "declare i64 @lx_timer_since_ms(i64)").unwrap();
        writeln!(body, "declare ptr @lx_timer_format_ms(i64)").unwrap();
        writeln!(body, "declare double @lx_timer_fps_from_ms(double)").unwrap();
        // sys
        writeln!(body, "declare i64 @lx_clock_ms()").unwrap();
        writeln!(body, "declare void @lx_sys_sleep(i64)").unwrap();
        writeln!(body, "declare void @lx_exit(i64)").unwrap();
        writeln!(body, "declare void @lx_assert(i8, ptr)").unwrap();
        writeln!(body).unwrap();

        for imp in &self.sema.imported_programs {
            for f in &imp.functions {
                self.emit_function(f, None);
                if f.exported {
                    self.emit_c_export_wrapper(f);
                }
            }
            for c in &imp.classes {
                for m in &c.methods {
                    self.emit_function(m, Some(&c.name));
                }
            }
        }
        for f in &prog.functions {
            self.emit_function(f, None);
            if f.exported {
                self.emit_c_export_wrapper(f);
            }
        }
        for c in &prog.classes {
            for m in &c.methods {
                self.emit_function(m, Some(&c.name));
            }
        }

        if !self.emit_shared {
            self.emit_entrypoint(prog);
        }
        format!("{}\n{}\n{}", body, self.globals, self.out)
    }

    fn emit_c_export_wrapper(&mut self, func: &FnDecl) {
        self.reg_counter = 0;
        let c_ret = match func.ret_ty {
            TypeExpr::Float => "double",
            TypeExpr::Bool => "i8",
            TypeExpr::Void => "void",
            TypeExpr::Str => "ptr",
            _ => "i64",
        };
        let mut c_params = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            let pty = match p.ty {
                TypeExpr::Float => "double",
                TypeExpr::Bool => "i8",
                TypeExpr::Str => "ptr",
                _ => "i64",
            };
            c_params.push(format!("{} %carg_{}", pty, i));
        }
        writeln!(
            self.out,
            "define dllexport {} @{}({}) {{",
            c_ret,
            func.name,
            c_params.join(", ")
        )
        .unwrap();
        writeln!(self.out, "entry:").unwrap();
        let init_flag = self.next_reg();
        let is_init = self.next_reg();
        let lbl_init = self.next_label("cabi_init");
        let lbl_run = self.next_label("cabi_run");
        writeln!(self.out, "  {} = call i32 @lx_c_is_initialized()", init_flag).unwrap();
        writeln!(self.out, "  {} = icmp eq i32 {}, 0", is_init, init_flag).unwrap();
        writeln!(self.out, "  br i1 {}, label %{}, label %{}", is_init, lbl_init, lbl_run).unwrap();
        writeln!(self.out, "{}:", lbl_init).unwrap();
        let _init_res = self.next_reg();
        writeln!(self.out, "  {} = call i32 @lx_c_init()", _init_res).unwrap();
        writeln!(self.out, "  br label %{}", lbl_run).unwrap();
        writeln!(self.out, "{}:", lbl_run).unwrap();

        let mut call_args = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            match p.ty {
                TypeExpr::Float => call_args.push(format!("double %carg_{}", i)),
                TypeExpr::Bool => {
                    let b1 = self.next_reg();
                    writeln!(self.out, "  {} = icmp ne i8 %carg_{}, 0", b1, i).unwrap();
                    call_args.push(format!("i1 {}", b1));
                }
                TypeExpr::Str => {
                    let ls = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_c_str_new(ptr %carg_{})", ls, i).unwrap();
                    call_args.push(format!("ptr {}", ls));
                }
                _ => call_args.push(format!("{} %carg_{}", Self::llvm_ty(&p.ty), i)),
            }
        }
        let lx_ret = Self::llvm_ty(&func.ret_ty);
        if lx_ret == "void" {
            writeln!(self.out, "  call void @lx_fn_{}({})", func.name, call_args.join(", ")).unwrap();
            writeln!(self.out, "  ret void").unwrap();
        } else {
            let res = self.next_reg();
            writeln!(self.out, "  {} = call {} @lx_fn_{}({})", res, lx_ret, func.name, call_args.join(", ")).unwrap();
            match func.ret_ty {
                TypeExpr::Bool => {
                    let b8 = self.next_reg();
                    writeln!(self.out, "  {} = zext i1 {} to i8", b8, res).unwrap();
                    writeln!(self.out, "  ret i8 {}", b8).unwrap();
                }
                TypeExpr::Str => {
                    let cs = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_c_str_data(ptr {})", cs, res).unwrap();
                    writeln!(self.out, "  ret ptr {}", cs).unwrap();
                }
                TypeExpr::Float => writeln!(self.out, "  ret double {}", res).unwrap(),
                _ => writeln!(self.out, "  ret {} {}", lx_ret, res).unwrap(),
            }
        }
        writeln!(self.out, "}}\n").unwrap();
    }

    fn emit_entrypoint(&mut self, prog: &Program) {
        self.reg_counter = 0;
        self.block_terminated = false;
        self.current_label = "entry".to_string();
        writeln!(self.out, "define i32 @main() {{").unwrap();
        writeln!(self.out, "entry:").unwrap();
        writeln!(self.out, "  call void @lx_rt_init()").unwrap();

        let mut env: Vec<HashMap<String, VarSlot>> = vec![HashMap::new()];
        let mut root_count = 0usize;

        for imp in &self.sema.imported_programs {
            for s in &imp.top_stmts {
                if !self.block_terminated {
                    self.emit_stmt(s, &mut env, &mut root_count, None, None, None);
                }
            }
        }
        for s in &prog.top_stmts {
            if !self.block_terminated {
                self.emit_stmt(s, &mut env, &mut root_count, None, None, None);
            }
        }

        if !self.block_terminated {
            if let Some(main_fn) = prog.functions.iter().find(|f| f.name == "main") {
                let ret = Self::llvm_ty(&main_fn.ret_ty);
                if ret == "void" {
                    writeln!(self.out, "  call void @lx_fn_main()").unwrap();
                } else {
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call {} @lx_fn_main()", r, ret).unwrap();
                }
            }
            if root_count > 0 {
                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", root_count).unwrap();
            }
            writeln!(self.out, "  call void @lx_rt_shutdown()").unwrap();
            writeln!(self.out, "  ret i32 0").unwrap();
        }
        writeln!(self.out, "}}\n").unwrap();
    }

    fn emit_function(&mut self, func: &FnDecl, class_name: Option<&str>) {
        self.reg_counter = 0;
        self.block_terminated = false;
        self.current_label = "entry".to_string();
        let llvm_name = match class_name {
            Some(c) => format!("@lx_cls_{}_{}", c, func.name),
            None => format!("@lx_fn_{}", func.name),
        };
        let ret = Self::llvm_ty(&func.ret_ty);
        let mut sig_params = Vec::new();
        if class_name.is_some() {
            sig_params.push("ptr %this_arg".to_string());
        }
        for (i, p) in func.params.iter().enumerate() {
            sig_params.push(format!("{} %arg_{}", Self::llvm_ty(&p.ty), i));
        }
        writeln!(
            self.out,
            "define {} {}({}) {{",
            ret,
            llvm_name,
            sig_params.join(", ")
        )
        .unwrap();
        writeln!(self.out, "entry:").unwrap();

        let mut env: Vec<HashMap<String, VarSlot>> = vec![HashMap::new()];
        let mut root_count = 0usize;

        if let Some(cname) = class_name {
            let slot = self.next_reg();
            writeln!(self.out, "  {} = alloca ptr", slot).unwrap();
            writeln!(self.out, "  store ptr %this_arg, ptr {}", slot).unwrap();
            writeln!(self.out, "  call void @lx_gc_push_root(ptr {})", slot).unwrap();
            root_count += 1;
            env[0].insert(
                "this".to_string(),
                VarSlot {
                    ptr_reg: slot,
                    ty: TypeExpr::Named(cname.to_string()),
                },
            );
        }

        for (i, p) in func.params.iter().enumerate() {
            let slot = self.next_reg();
            let lty = Self::llvm_ty(&p.ty);
            writeln!(self.out, "  {} = alloca {}", slot, lty).unwrap();
            writeln!(self.out, "  store {} %arg_{}, ptr {}", lty, i, slot).unwrap();
            if p.ty.is_gc_ptr() {
                writeln!(self.out, "  call void @lx_gc_push_root(ptr {})", slot).unwrap();
                root_count += 1;
            }
            env[0].insert(
                p.name.clone(),
                VarSlot {
                    ptr_reg: slot,
                    ty: p.ty.clone(),
                },
            );
        }

        for s in &func.body {
            if self.block_terminated {
                break;
            }
            self.emit_stmt(s, &mut env, &mut root_count, class_name, None, Some(&func.ret_ty));
        }

        if !self.block_terminated {
            if root_count > 0 {
                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", root_count).unwrap();
            }
            match func.ret_ty {
                TypeExpr::Void => writeln!(self.out, "  ret void").unwrap(),
                TypeExpr::Float => writeln!(self.out, "  ret double 0.0").unwrap(),
                TypeExpr::Bool => writeln!(self.out, "  ret i1 0").unwrap(),
                _ if func.ret_ty.is_gc_ptr() => writeln!(self.out, "  ret ptr null").unwrap(),
                _ => writeln!(self.out, "  ret i64 0").unwrap(),
            }
        }
        writeln!(self.out, "}}\n").unwrap();
    }

    fn emit_block_stmts(
        &mut self,
        stmts: &[Stmt],
        env: &mut Vec<HashMap<String, VarSlot>>,
        root_count: &mut usize,
        class_name: Option<&str>,
        loop_labels: Option<(&str, &str)>,
        ret_ty: Option<&TypeExpr>,
    ) {
        env.push(HashMap::new());
        for s in stmts {
            if self.block_terminated {
                break;
            }
            self.emit_stmt(s, env, root_count, class_name, loop_labels, ret_ty);
        }
        env.pop();
    }

    fn emit_stmt(
        &mut self,
        stmt: &Stmt,
        env: &mut Vec<HashMap<String, VarSlot>>,
        root_count: &mut usize,
        class_name: Option<&str>,
        loop_labels: Option<(&str, &str)>,
        ret_ty: Option<&TypeExpr>,
    ) {
        if self.block_terminated {
            return;
        }
        match stmt {
            Stmt::VarDecl { ty, name, init, .. } => {
                let (val_reg, val_ty) = if let Some(expr) = init {
                    self.emit_expr(expr, env, class_name)
                } else {
                    let def = match ty {
                        TypeExpr::Float => "0.0".to_string(),
                        _ if ty.is_gc_ptr() => "null".to_string(),
                        _ => "0".to_string(),
                    };
                    (def, ty.clone())
                };
                let mut effective_ty = if *ty == TypeExpr::Auto { val_ty.clone() } else { ty.clone() };
                let (val_reg, val_ty) = if effective_ty == TypeExpr::Void {
                    effective_ty = TypeExpr::Dyn;
                    let nr = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_dyn_null()", nr).unwrap();
                    (nr, TypeExpr::Dyn)
                } else {
                    (val_reg, val_ty)
                };
                let coerced_val = self.coerce_value(&val_reg, &val_ty, &effective_ty);
                let lty = Self::llvm_ty(&effective_ty);
                let slot = self.next_reg();
                writeln!(self.out, "  {} = alloca {}", slot, lty).unwrap();
                writeln!(self.out, "  store {} {}, ptr {}", lty, coerced_val, slot).unwrap();
                if effective_ty.is_gc_ptr() {
                    writeln!(self.out, "  call void @lx_gc_push_root(ptr {})", slot).unwrap();
                    *root_count += 1;
                }
                env.last_mut().unwrap().insert(
                    name.clone(),
                    VarSlot {
                        ptr_reg: slot,
                        ty: effective_ty,
                    },
                );
            }
            Stmt::Assign { target, op, value, .. } => {
                let (rhs_reg, rhs_ty) = self.emit_expr(value, env, class_name);
                match target {
                    Expr::Ident(name, _) => {
                        if let Some(slot) = Self::lookup_var(env, name).cloned() {
                            let lty = Self::llvm_ty(&slot.ty);
                            let final_reg = if *op == AssignOp::Set {
                                self.coerce_value(&rhs_reg, &rhs_ty, &slot.ty)
                            } else {
                                let cur = self.next_reg();
                                writeln!(self.out, "  {} = load {}, ptr {}", cur, lty, slot.ptr_reg)
                                    .unwrap();
                                self.emit_compound_op(*op, &cur, &slot.ty, &rhs_reg, &rhs_ty)
                            };
                            writeln!(
                                self.out,
                                "  store {} {}, ptr {}",
                                lty, final_reg, slot.ptr_reg
                            )
                            .unwrap();
                        }
                    }
                    Expr::FieldAccess { object, field, .. } => {
                        let (obj_reg, obj_ty) = self.emit_expr(object, env, class_name);
                        if obj_ty == TypeExpr::Map {
                            let (sym, len) = self.intern_cstr(field);
                            let gep = self.next_reg();
                            writeln!(
                                self.out,
                                "  {} = getelementptr [{} x i8], ptr {}, i64 0, i64 0",
                                gep, len, sym
                            )
                            .unwrap();
                            let kstr = self.next_reg();
                            writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", kstr, gep).unwrap();
                            let dval = self.coerce_to_dyn(&rhs_reg, &rhs_ty);
                            writeln!(self.out, "  call void @lx_map_set(ptr {}, ptr {}, ptr {})", obj_reg, kstr, dval).unwrap();
                        } else if let TypeExpr::Named(cname) = obj_ty {
                            if let Some(cls) = self.sema.classes.get(&cname) {
                                if let Some((idx, (_, fty))) =
                                    cls.fields.iter().enumerate().find(|(_, (n, _))| n == field)
                                {
                                    let val_to_store = if *op == AssignOp::Set {
                                        self.coerce_value(&rhs_reg, &rhs_ty, fty)
                                    } else {
                                        let raw = self.next_reg();
                                        writeln!(
                                            self.out,
                                            "  {} = call i64 @lx_instance_get(ptr {}, i16 {})",
                                            raw, obj_reg, idx
                                        )
                                        .unwrap();
                                        let cur = self.coerce_from_i64(&raw, fty);
                                        self.emit_compound_op(*op, &cur, fty, &rhs_reg, &rhs_ty)
                                    };
                                    let as_i64 = self.coerce_to_i64(&val_to_store, fty);
                                    writeln!(
                                        self.out,
                                        "  call void @lx_instance_set(ptr {}, i16 {}, i64 {})",
                                        obj_reg, idx, as_i64
                                    )
                                    .unwrap();
                                }
                            }
                        }
                    }
                    Expr::Index { object, index, .. } => {
                        let (arr_reg, arr_ty) = self.emit_expr(object, env, class_name);
                        let (idx_reg, idx_ty) = self.emit_expr(index, env, class_name);
                        if arr_ty == TypeExpr::Map {
                            let kstr = self.coerce_to_str(&idx_reg, &idx_ty);
                            let dval = self.coerce_to_dyn(&rhs_reg, &rhs_ty);
                            writeln!(
                                self.out,
                                "  call void @lx_map_set(ptr {}, ptr {}, ptr {})",
                                arr_reg, kstr, dval
                            )
                            .unwrap();
                        } else {
                            let elem_ty = match arr_ty {
                                TypeExpr::Array(inner) => *inner,
                                _ => TypeExpr::Int,
                            };
                            let idx_i64 = self.coerce_to_int(&idx_reg, &idx_ty);
                            let val_to_store = if *op == AssignOp::Set {
                                self.coerce_value(&rhs_reg, &rhs_ty, &elem_ty)
                            } else {
                                let raw = self.next_reg();
                                writeln!(
                                    self.out,
                                    "  {} = call i64 @lx_array_get(ptr {}, i64 {})",
                                    raw, arr_reg, idx_i64
                                )
                                .unwrap();
                                let cur = self.coerce_from_i64(&raw, &elem_ty);
                                self.emit_compound_op(*op, &cur, &elem_ty, &rhs_reg, &rhs_ty)
                            };
                            let as_i64 = self.coerce_to_i64(&val_to_store, &elem_ty);
                            writeln!(
                                self.out,
                                "  call void @lx_array_set(ptr {}, i64 {}, i64 {})",
                                arr_reg, idx_i64, as_i64
                            )
                            .unwrap();
                        }
                    }
                    _ => {}
                }
            }
            Stmt::Return { value, .. } => {
                match ret_ty {
                    Some(TypeExpr::Void) => {
                        if let Some(expr) = value {
                            let _ = self.emit_expr(expr, env, class_name);
                        }
                        if *root_count > 0 {
                            writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                                .unwrap();
                        }
                        writeln!(self.out, "  ret void").unwrap();
                    }
                    Some(target_ty) => {
                        if let Some(expr) = value {
                            let (vreg, vty) = self.emit_expr(expr, env, class_name);
                            let creg = self.coerce_value(&vreg, &vty, target_ty);
                            if *root_count > 0 {
                                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                                    .unwrap();
                            }
                            writeln!(self.out, "  ret {} {}", Self::llvm_ty(target_ty), creg)
                                .unwrap();
                        } else {
                            if *root_count > 0 {
                                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                                    .unwrap();
                            }
                            match target_ty {
                                TypeExpr::Float => writeln!(self.out, "  ret double 0.0").unwrap(),
                                TypeExpr::Bool => writeln!(self.out, "  ret i1 0").unwrap(),
                                _ if target_ty.is_gc_ptr() => {
                                    writeln!(self.out, "  ret ptr null").unwrap()
                                }
                                _ => writeln!(self.out, "  ret i64 0").unwrap(),
                            }
                        }
                    }
                    None => {
                        if let Some(expr) = value {
                            let (vreg, vty) = self.emit_expr(expr, env, class_name);
                            let ci = self.coerce_to_int(&vreg, &vty);
                            let c32 = self.next_reg();
                            writeln!(self.out, "  {} = trunc i64 {} to i32", c32, ci).unwrap();
                            if *root_count > 0 {
                                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                                    .unwrap();
                            }
                            writeln!(self.out, "  call void @lx_rt_shutdown()").unwrap();
                            writeln!(self.out, "  ret i32 {}", c32).unwrap();
                        } else {
                            if *root_count > 0 {
                                writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                                    .unwrap();
                            }
                            writeln!(self.out, "  call void @lx_rt_shutdown()").unwrap();
                            writeln!(self.out, "  ret i32 0").unwrap();
                        }
                    }
                }
                self.block_terminated = true;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let (cond_reg, cond_ty) = self.emit_expr(cond, env, class_name);
                let cond_i1 = self.coerce_to_i1(&cond_reg, &cond_ty);
                let then_lbl = self.next_label("if_then");
                let else_lbl = self.next_label("if_else");
                let end_lbl = self.next_label("if_end");
                if else_branch.is_some() {
                    writeln!(
                        self.out,
                        "  br i1 {}, label %{}, label %{}",
                        cond_i1, then_lbl, else_lbl
                    )
                    .unwrap();
                } else {
                    writeln!(
                        self.out,
                        "  br i1 {}, label %{}, label %{}",
                        cond_i1, then_lbl, end_lbl
                    )
                    .unwrap();
                }

                self.emit_label(&then_lbl);
                self.emit_block_stmts(then_branch, env, root_count, class_name, loop_labels, ret_ty);
                let then_terminated = self.block_terminated;
                if !then_terminated {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                }

                let mut else_terminated = false;
                if let Some(eb) = else_branch {
                    self.emit_label(&else_lbl);
                    self.emit_block_stmts(eb, env, root_count, class_name, loop_labels, ret_ty);
                    else_terminated = self.block_terminated;
                    if !else_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    }
                }

                if !(else_branch.is_some() && then_terminated && else_terminated) {
                    self.emit_label(&end_lbl);
                } else {
                    self.block_terminated = true;
                }
            }
            Stmt::Match {
                subject,
                cases,
                default_body,
                ..
            } => {
                let (subj_reg, subj_ty) = self.emit_expr(subject, env, class_name);
                let end_lbl = self.next_label("match_end");
                let mut any_falls_through = false;

                for c in cases {
                    let (pat_reg, pat_ty) = self.emit_expr(&c.pattern, env, class_name);
                    let case_lbl = self.next_label("match_case");
                    let next_lbl = self.next_label("match_next");
                    let cmp = self.next_reg();
                    if subj_ty == TypeExpr::Str || pat_ty == TypeExpr::Str {
                        let ls = self.coerce_to_str(&subj_reg, &subj_ty);
                        let rs = self.coerce_to_str(&pat_reg, &pat_ty);
                        let eq = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call i8 @lx_str_eq(ptr {}, ptr {})",
                            eq, ls, rs
                        )
                        .unwrap();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", cmp, eq).unwrap();
                    } else if subj_ty == TypeExpr::Dyn || pat_ty == TypeExpr::Dyn {
                        let ld = self.coerce_to_dyn(&subj_reg, &subj_ty);
                        let rd = self.coerce_to_dyn(&pat_reg, &pat_ty);
                        let eq = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call i8 @lx_dyn_eq(ptr {}, ptr {})",
                            eq, ld, rd
                        )
                        .unwrap();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", cmp, eq).unwrap();
                    } else if subj_ty == TypeExpr::Float || pat_ty == TypeExpr::Float {
                        let lf = self.coerce_to_float(&subj_reg, &subj_ty);
                        let rf = self.coerce_to_float(&pat_reg, &pat_ty);
                        writeln!(self.out, "  {} = fcmp oeq double {}, {}", cmp, lf, rf).unwrap();
                    } else if subj_ty.is_gc_ptr() || pat_ty.is_gc_ptr() {
                        let lp = if subj_ty.is_gc_ptr() && subj_reg != "0" {
                            subj_reg.clone()
                        } else {
                            "null".to_string()
                        };
                        let rp = if pat_ty.is_gc_ptr() && pat_reg != "0" {
                            pat_reg
                        } else {
                            "null".to_string()
                        };
                        writeln!(self.out, "  {} = icmp eq ptr {}, {}", cmp, lp, rp).unwrap();
                    } else {
                        let li = self.coerce_to_int(&subj_reg, &subj_ty);
                        let ri = self.coerce_to_int(&pat_reg, &pat_ty);
                        writeln!(self.out, "  {} = icmp eq i64 {}, {}", cmp, li, ri).unwrap();
                    }
                    writeln!(
                        self.out,
                        "  br i1 {}, label %{}, label %{}",
                        cmp, case_lbl, next_lbl
                    )
                    .unwrap();

                    self.emit_label(&case_lbl);
                    self.emit_block_stmts(&c.body, env, root_count, class_name, loop_labels, ret_ty);
                    if !self.block_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                        any_falls_through = true;
                    }

                    self.emit_label(&next_lbl);
                }

                if let Some(db) = default_body {
                    self.emit_block_stmts(db, env, root_count, class_name, loop_labels, ret_ty);
                    if !self.block_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                        any_falls_through = true;
                    }
                } else {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    any_falls_through = true;
                }

                if any_falls_through {
                    self.emit_label(&end_lbl);
                } else {
                    self.block_terminated = true;
                }
            }
            Stmt::While { cond, body, .. } => {
                let cond_lbl = self.next_label("while_cond");
                let body_lbl = self.next_label("while_body");
                let end_lbl = self.next_label("while_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                self.emit_label(&cond_lbl);
                let (creg, cty) = self.emit_expr(cond, env, class_name);
                let ci1 = self.coerce_to_i1(&creg, &cty);
                writeln!(
                    self.out,
                    "  br i1 {}, label %{}, label %{}",
                    ci1, body_lbl, end_lbl
                )
                .unwrap();
                self.emit_label(&body_lbl);
                self.emit_block_stmts(body, env, root_count, class_name, Some((&cond_lbl, &end_lbl)), ret_ty);
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                }
                self.emit_label(&end_lbl);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                env.push(HashMap::new());
                if let Some(i) = init {
                    self.emit_stmt(i, env, root_count, class_name, loop_labels, ret_ty);
                }
                let cond_lbl = self.next_label("for_cond");
                let body_lbl = self.next_label("for_body");
                let step_lbl = self.next_label("for_step");
                let end_lbl = self.next_label("for_end");
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                }
                self.emit_label(&cond_lbl);
                if let Some(c) = cond {
                    let (creg, cty) = self.emit_expr(c, env, class_name);
                    let ci1 = self.coerce_to_i1(&creg, &cty);
                    writeln!(
                        self.out,
                        "  br i1 {}, label %{}, label %{}",
                        ci1, body_lbl, end_lbl
                    )
                    .unwrap();
                } else {
                    writeln!(self.out, "  br label %{}", body_lbl).unwrap();
                }
                self.emit_label(&body_lbl);
                for s in body {
                    if self.block_terminated {
                        break;
                    }
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)), ret_ty);
                }
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                self.emit_label(&step_lbl);
                if let Some(st) = step {
                    self.emit_stmt(st, env, root_count, class_name, loop_labels, ret_ty);
                }
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                }
                self.emit_label(&end_lbl);
                env.pop();
            }
            Stmt::ForRange {
                var_name,
                start,
                end,
                body,
                ..
            } => {
                let (raw_start, start_ty) = self.emit_expr(start, env, class_name);
                let (raw_end, end_ty) = self.emit_expr(end, env, class_name);
                let start_reg = self.coerce_to_int(&raw_start, &start_ty);
                let end_reg = self.coerce_to_int(&raw_end, &end_ty);
                let var_slot = self.next_reg();
                writeln!(self.out, "  {} = alloca i64", var_slot).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", start_reg, var_slot).unwrap();
                let cond_lbl = self.next_label("range_cond");
                let body_lbl = self.next_label("range_body");
                let step_lbl = self.next_label("range_step");
                let end_lbl = self.next_label("range_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                self.emit_label(&cond_lbl);
                let cur_val = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur_val, var_slot).unwrap();
                let cmp = self.next_reg();
                writeln!(self.out, "  {} = icmp slt i64 {}, {}", cmp, cur_val, end_reg).unwrap();
                writeln!(
                    self.out,
                    "  br i1 {}, label %{}, label %{}",
                    cmp, body_lbl, end_lbl
                )
                .unwrap();
                self.emit_label(&body_lbl);
                env.push(HashMap::new());
                env.last_mut().unwrap().insert(
                    var_name.clone(),
                    VarSlot {
                        ptr_reg: var_slot.clone(),
                        ty: TypeExpr::Int,
                    },
                );
                for s in body {
                    if self.block_terminated {
                        break;
                    }
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)), ret_ty);
                }
                env.pop();
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                self.emit_label(&step_lbl);
                let cur2 = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur2, var_slot).unwrap();
                let next_v = self.next_reg();
                writeln!(self.out, "  {} = add i64 {}, 1", next_v, cur2).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", next_v, var_slot).unwrap();
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                self.emit_label(&end_lbl);
            }
            Stmt::ForIn {
                var_name,
                iterable,
                body,
                ..
            } => {
                let (raw_col, col_ty) = self.emit_expr(iterable, env, class_name);
                // iter_kind: 0 = array, 1 = dyn, 2 = str, 3 = non-iterable (len 0)
                let (arr_reg, elem_ty, iter_kind) = match col_ty {
                    TypeExpr::Array(inner) => (raw_col, *inner, 0u8),
                    TypeExpr::Map => {
                        let keys = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_map_keys(ptr {})", keys, raw_col).unwrap();
                        (keys, TypeExpr::Str, 0u8)
                    }
                    TypeExpr::Dyn => (raw_col, TypeExpr::Dyn, 1u8),
                    TypeExpr::Str => (raw_col, TypeExpr::Str, 2u8),
                    _ => ("null".to_string(), TypeExpr::Int, 3u8),
                };
                let len_reg = match iter_kind {
                    0 => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_array_len(ptr {})", r, arr_reg).unwrap();
                        r
                    }
                    1 => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_dyn_len(ptr {})", r, arr_reg).unwrap();
                        r
                    }
                    2 => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_str_len(ptr {})", r, arr_reg).unwrap();
                        r
                    }
                    _ => "0".to_string(),
                };
                let idx_slot = self.next_reg();
                writeln!(self.out, "  {} = alloca i64", idx_slot).unwrap();
                writeln!(self.out, "  store i64 0, ptr {}", idx_slot).unwrap();
                let cond_lbl = self.next_label("forin_cond");
                let body_lbl = self.next_label("forin_body");
                let step_lbl = self.next_label("forin_step");
                let end_lbl = self.next_label("forin_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                self.emit_label(&cond_lbl);
                let cur_idx = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur_idx, idx_slot).unwrap();
                let cmp = self.next_reg();
                writeln!(self.out, "  {} = icmp slt i64 {}, {}", cmp, cur_idx, len_reg).unwrap();
                writeln!(
                    self.out,
                    "  br i1 {}, label %{}, label %{}",
                    cmp, body_lbl, end_lbl
                )
                .unwrap();
                self.emit_label(&body_lbl);
                let var_slot = self.next_reg();
                let elty = Self::llvm_ty(&elem_ty);
                writeln!(self.out, "  {} = alloca {}", var_slot, elty).unwrap();
                if iter_kind == 1 {
                    let elem_dyn = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call ptr @lx_dyn_index_int(ptr {}, i64 {})",
                        elem_dyn, arr_reg, cur_idx
                    )
                    .unwrap();
                    writeln!(self.out, "  store ptr {}, ptr {}", elem_dyn, var_slot).unwrap();
                } else if iter_kind == 2 {
                    let ch = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call ptr @lx_str_char_at(ptr {}, i64 {})",
                        ch, arr_reg, cur_idx
                    )
                    .unwrap();
                    writeln!(self.out, "  store ptr {}, ptr {}", ch, var_slot).unwrap();
                } else if iter_kind == 0 {
                    let raw_elem = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call i64 @lx_array_get(ptr {}, i64 {})",
                        raw_elem, arr_reg, cur_idx
                    )
                    .unwrap();
                    let converted = self.coerce_from_i64(&raw_elem, &elem_ty);
                    writeln!(self.out, "  store {} {}, ptr {}", elty, converted, var_slot).unwrap();
                } else {
                    writeln!(self.out, "  store i64 0, ptr {}", var_slot).unwrap();
                }
                env.push(HashMap::new());
                env.last_mut().unwrap().insert(
                    var_name.clone(),
                    VarSlot {
                        ptr_reg: var_slot,
                        ty: elem_ty,
                    },
                );
                for s in body {
                    if self.block_terminated {
                        break;
                    }
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)), ret_ty);
                }
                env.pop();
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                self.emit_label(&step_lbl);
                let cur_step_idx = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur_step_idx, idx_slot).unwrap();
                let next_i = self.next_reg();
                writeln!(self.out, "  {} = add i64 {}, 1", next_i, cur_step_idx).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", next_i, idx_slot).unwrap();
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                self.emit_label(&end_lbl);
            }
            Stmt::Break { .. } => {
                if let Some((_, end_lbl)) = loop_labels {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    self.block_terminated = true;
                }
            }
            Stmt::Continue { .. } => {
                if let Some((cont_lbl, _)) = loop_labels {
                    writeln!(self.out, "  br label %{}", cont_lbl).unwrap();
                    self.block_terminated = true;
                }
            }
            Stmt::TryCatch { try_body, .. } => {
                self.emit_block_stmts(try_body, env, root_count, class_name, loop_labels, ret_ty);
            }
            Stmt::Throw { value, .. } => {
                let (vr, vt) = self.emit_expr(value, env, class_name);
                let msg = self.coerce_to_str(&vr, &vt);
                writeln!(self.out, "  call void @lx_assert(i8 0, ptr {})", msg).unwrap();
                writeln!(self.out, "  unreachable").unwrap();
                self.block_terminated = true;
            }
            Stmt::ExprStmt { expr, .. } => {
                self.emit_expr(expr, env, class_name);
            }
        }
    }

    fn emit_compound_op(
        &mut self,
        op: AssignOp,
        cur: &str,
        cur_ty: &TypeExpr,
        rhs: &str,
        rhs_ty: &TypeExpr,
    ) -> String {
        if *cur_ty == TypeExpr::Str && op == AssignOp::Add {
            let rs = self.coerce_to_str(rhs, rhs_ty);
            let r = self.next_reg();
            writeln!(
                self.out,
                "  {} = call ptr @lx_str_concat(ptr {}, ptr {})",
                r, cur, rs
            )
            .unwrap();
            return r;
        }
        let r = self.next_reg();
        if *cur_ty == TypeExpr::Float {
            let rf = self.coerce_to_float(rhs, rhs_ty);
            let ins = match op {
                AssignOp::Add => "fadd double",
                AssignOp::Sub => "fsub double",
                AssignOp::Mul => "fmul double",
                AssignOp::Div => "fdiv double",
                AssignOp::Mod => "frem double",
                AssignOp::Set => unreachable!(),
            };
            writeln!(self.out, "  {} = {} {}, {}", r, ins, cur, rf).unwrap();
        } else {
            let cur_i = self.coerce_to_int(cur, cur_ty);
            let rhs_i = self.coerce_to_int(rhs, rhs_ty);
            let ins = match op {
                AssignOp::Add => "add i64",
                AssignOp::Sub => "sub i64",
                AssignOp::Mul => "mul i64",
                AssignOp::Div => "sdiv i64",
                AssignOp::Mod => "srem i64",
                AssignOp::Set => unreachable!(),
            };
            writeln!(self.out, "  {} = {} {}, {}", r, ins, cur_i, rhs_i).unwrap();
        }
        r
    }

    fn lookup_var<'b>(
        env: &'b [HashMap<String, VarSlot>],
        name: &str,
    ) -> Option<&'b VarSlot> {
        env.iter().rev().find_map(|scope| scope.get(name))
    }

    fn coerce_to_i64(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = bitcast double {} to i64", r, reg).unwrap();
                r
            }
            TypeExpr::Bool => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i64", r, reg).unwrap();
                r
            }
            TypeExpr::Void => "0".to_string(),
            _ if ty.is_gc_ptr() => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = ptrtoint ptr {} to i64", r, reg).unwrap();
                r
            }
            _ => reg.to_string(),
        }
    }

    fn coerce_from_i64(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = bitcast i64 {} to double", r, reg).unwrap();
                r
            }
            TypeExpr::Bool => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = trunc i64 {} to i1", r, reg).unwrap();
                r
            }
            _ if ty.is_gc_ptr() => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = inttoptr i64 {} to ptr", r, reg).unwrap();
                r
            }
            _ => reg.to_string(),
        }
    }

    fn coerce_to_i1(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Bool => reg.to_string(),
            TypeExpr::Int => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i64 {}, 0", r, reg).unwrap();
                r
            }
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = fcmp une double {}, 0.0", r, reg).unwrap();
                r
            }
            TypeExpr::Dyn => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_dyn_to_bool(ptr {})", b8, reg).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", r, b8).unwrap();
                r
            }
            TypeExpr::Void => "0".to_string(),
            _ if ty.is_gc_ptr() => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne ptr {}, null", r, reg).unwrap();
                r
            }
            _ => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i64 {}, 0", r, reg).unwrap();
                r
            }
        }
    }

    fn coerce_to_int(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Int => reg.to_string(),
            TypeExpr::Dyn => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_dyn_to_i64(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = fptosi double {} to i64", r, reg).unwrap();
                r
            }
            TypeExpr::Bool => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i64", r, reg).unwrap();
                r
            }
            TypeExpr::Str => {
                if reg == "0" || reg == "null" {
                    return "0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_str_to_int(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Named(_) if !ty.is_gc_ptr() => reg.to_string(),
            _ => "0".to_string(),
        }
    }

    fn coerce_to_float(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Float => reg.to_string(),
            TypeExpr::Dyn => {
                if reg == "0" || reg == "null" {
                    return "0.0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_dyn_to_double(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Str => {
                if reg == "0" || reg == "null" {
                    return "0.0".to_string();
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_str_to_float(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Bool => {
                let i = self.coerce_to_int(reg, ty);
                let r = self.next_reg();
                writeln!(self.out, "  {} = sitofp i64 {} to double", r, i).unwrap();
                r
            }
            TypeExpr::Int => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = sitofp i64 {} to double", r, reg).unwrap();
                r
            }
            TypeExpr::Named(_) if !ty.is_gc_ptr() => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = sitofp i64 {} to double", r, reg).unwrap();
                r
            }
            _ => "0.0".to_string(),
        }
    }

    fn coerce_to_dyn(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Dyn => {
                if reg == "0" || reg == "null" {
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_dyn_null()", r).unwrap();
                    return r;
                }
                reg.to_string()
            }
            TypeExpr::Int => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_int(i64 {})", r, reg).unwrap();
                r
            }
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_float(double {})", r, reg).unwrap();
                r
            }
            TypeExpr::Bool => {
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, reg).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_bool(i8 {})", r, b8).unwrap();
                r
            }
            _ if ty.is_gc_ptr() => {
                if reg == "0" || reg == "null" {
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_dyn_null()", r).unwrap();
                    return r;
                }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_ptr(ptr {})", r, reg).unwrap();
                r
            }
            _ => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_null()", r).unwrap();
                r
            }
        }
    }

    fn coerce_value(&mut self, reg: &str, from_ty: &TypeExpr, to_ty: &TypeExpr) -> String {
        if from_ty == to_ty {
            if to_ty.is_gc_ptr() && reg == "0" {
                return "null".to_string();
            }
            return reg.to_string();
        }
        match to_ty {
            TypeExpr::Void => "0".to_string(),
            TypeExpr::Dyn => self.coerce_to_dyn(reg, from_ty),
            TypeExpr::Str => {
                if *from_ty == TypeExpr::Void && reg == "null" {
                    "null".to_string()
                } else {
                    self.coerce_to_str(reg, from_ty)
                }
            }
            TypeExpr::Int => self.coerce_to_int(reg, from_ty),
            TypeExpr::Float => self.coerce_to_float(reg, from_ty),
            TypeExpr::Bool => self.coerce_to_i1(reg, from_ty),
            _ if to_ty.is_gc_ptr() && !from_ty.is_gc_ptr() => "null".to_string(),
            _ if to_ty.is_gc_ptr() && reg == "0" => "null".to_string(),
            _ => reg.to_string(),
        }
    }

    fn emit_expr(
        &mut self,
        expr: &Expr,
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        match expr {
            Expr::IntLit(v, _) => (v.to_string(), TypeExpr::Int),
            Expr::FloatLit(v, _) => (format!("{:?}", v), TypeExpr::Float),
            Expr::BoolLit(b, _) => ((if *b { "1" } else { "0" }).to_string(), TypeExpr::Bool),
            Expr::NullLit(_) => ("null".to_string(), TypeExpr::Void),
            Expr::StrLit(s, _) => {
                let (sym, len) = self.intern_cstr(s);
                let gep = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = getelementptr [{} x i8], ptr {}, i64 0, i64 0",
                    gep, len, sym
                )
                .unwrap();
                let res = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call ptr @lx_str_from_cstr(ptr {})",
                    res, gep
                )
                .unwrap();
                (res, TypeExpr::Str)
            }
            Expr::This(_) => {
                if let Some(slot) = Self::lookup_var(env, "this") {
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = load ptr, ptr {}", r, slot.ptr_reg).unwrap();
                    (r, slot.ty.clone())
                } else {
                    ("null".to_string(), TypeExpr::Void)
                }
            }
            Expr::Ident(name, _) => {
                if let Some(slot) = Self::lookup_var(env, name) {
                    let lty = Self::llvm_ty(&slot.ty);
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = load {}, ptr {}", r, lty, slot.ptr_reg).unwrap();
                    (r, slot.ty.clone())
                } else if self.sema.enums.contains_key(name) {
                    ("0".to_string(), TypeExpr::Named(format!("__enum_{}", name)))
                } else {
                    ("0".to_string(), TypeExpr::Named(format!("__mod_{}", name)))
                }
            }
            Expr::ArrayLit(items, _) => {
                let elem_ty = items
                    .first()
                    .and_then(|_| Some(TypeExpr::Int))
                    .unwrap_or(TypeExpr::Int);
                let mut is_ptr = 0u8;
                let mut evaluated = Vec::new();
                for it in items {
                    let (r, t) = self.emit_expr(it, env, class_name);
                    if t.is_gc_ptr() {
                        is_ptr = 1;
                    }
                    evaluated.push((r, t));
                }
                let arr_reg = self.next_reg();
                let cap = evaluated.len().max(4);
                writeln!(
                    self.out,
                    "  {} = call ptr @lx_array_new(i64 {}, i8 {})",
                    arr_reg, cap, is_ptr
                )
                .unwrap();
                let mut final_elem_ty = elem_ty;
                for (r, t) in evaluated {
                    final_elem_ty = t.clone();
                    let as_i64 = self.coerce_to_i64(&r, &t);
                    writeln!(
                        self.out,
                        "  call void @lx_array_push(ptr {}, i64 {})",
                        arr_reg, as_i64
                    )
                    .unwrap();
                }
                (arr_reg, TypeExpr::Array(Box::new(final_elem_ty)))
            }
            Expr::MapLit(entries, _) => {
                let mp_reg = self.next_reg();
                let cap = entries.len().max(8);
                writeln!(
                    self.out,
                    "  {} = call ptr @lx_map_new(i64 {})",
                    mp_reg, cap
                )
                .unwrap();
                for (k, v) in entries {
                    let (kr, kt) = self.emit_expr(k, env, class_name);
                    let kstr = self.coerce_to_str(&kr, &kt);
                    let (vr, vt) = self.emit_expr(v, env, class_name);
                    let vd = self.coerce_to_dyn(&vr, &vt);
                    writeln!(
                        self.out,
                        "  call void @lx_map_set(ptr {}, ptr {}, ptr {})",
                        mp_reg, kstr, vd
                    )
                    .unwrap();
                }
                (mp_reg, TypeExpr::Map)
            }
            Expr::Index { object, index, .. } => {
                let (arr_reg, arr_ty) = self.emit_expr(object, env, class_name);
                let (idx_reg, idx_ty) = self.emit_expr(index, env, class_name);
                match arr_ty {
                    TypeExpr::Map => {
                        let kstr = self.coerce_to_str(&idx_reg, &idx_ty);
                        let r = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call ptr @lx_map_get(ptr {}, ptr {})",
                            r, arr_reg, kstr
                        )
                        .unwrap();
                        (r, TypeExpr::Dyn)
                    }
                    TypeExpr::Dyn => {
                        let r = self.next_reg();
                        if idx_ty == TypeExpr::Str {
                            writeln!(
                                self.out,
                                "  {} = call ptr @lx_dyn_index_str(ptr {}, ptr {})",
                                r, arr_reg, idx_reg
                            )
                            .unwrap();
                        } else {
                            let ii = self.coerce_to_int(&idx_reg, &idx_ty);
                            writeln!(
                                self.out,
                                "  {} = call ptr @lx_dyn_index_int(ptr {}, i64 {})",
                                r, arr_reg, ii
                            )
                            .unwrap();
                        }
                        (r, TypeExpr::Dyn)
                    }
                    TypeExpr::Str => {
                        let ii = self.coerce_to_int(&idx_reg, &idx_ty);
                        let r = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call ptr @lx_str_char_at(ptr {}, i64 {})",
                            r, arr_reg, ii
                        )
                        .unwrap();
                        (r, TypeExpr::Str)
                    }
                    TypeExpr::Array(inner) => {
                        let ii = self.coerce_to_int(&idx_reg, &idx_ty);
                        let raw = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call i64 @lx_array_get(ptr {}, i64 {})",
                            raw, arr_reg, ii
                        )
                        .unwrap();
                        let conv = self.coerce_from_i64(&raw, &inner);
                        (conv, *inner)
                    }
                    _ => {
                        let ii = self.coerce_to_int(&idx_reg, &idx_ty);
                        let raw = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call i64 @lx_array_get(ptr {}, i64 {})",
                            raw, arr_reg, ii
                        )
                        .unwrap();
                        (raw, TypeExpr::Int)
                    }
                }
            }
            Expr::FieldAccess { object, field, .. } => {
                if let Expr::Ident(mod_name, _) = object.as_ref() {
                    if let Some(variants) = self.sema.enums.get(mod_name) {
                        if let Some(&val) = variants.get(field) {
                            return (val.to_string(), TypeExpr::Int);
                        }
                    }
                    if mod_name == "math" && field == "PI" {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call double @lx_math_pi()", r).unwrap();
                        return (r, TypeExpr::Float);
                    }
                    if mod_name == "math" && field == "E" {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call double @lx_math_e()", r).unwrap();
                        return (r, TypeExpr::Float);
                    }
                }
                let (obj_reg, obj_ty) = self.emit_expr(object, env, class_name);
                if obj_ty == TypeExpr::Map {
                    let (sym, len) = self.intern_cstr(field);
                    let gep = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = getelementptr [{} x i8], ptr {}, i64 0, i64 0",
                        gep, len, sym
                    )
                    .unwrap();
                    let kstr = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", kstr, gep).unwrap();
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_map_get(ptr {}, ptr {})", r, obj_reg, kstr).unwrap();
                    return (r, TypeExpr::Dyn);
                }
                if obj_ty == TypeExpr::Dyn {
                    let (sym, len) = self.intern_cstr(field);
                    let gep = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = getelementptr [{} x i8], ptr {}, i64 0, i64 0",
                        gep, len, sym
                    )
                    .unwrap();
                    let kstr = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", kstr, gep).unwrap();
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_dyn_index_str(ptr {}, ptr {})", r, obj_reg, kstr).unwrap();
                    return (r, TypeExpr::Dyn);
                }
                if let TypeExpr::Named(cname) = obj_ty {
                    if let Some(cls) = self.sema.classes.get(&cname) {
                        if let Some((idx, (_, fty))) =
                            cls.fields.iter().enumerate().find(|(_, (n, _))| n == field)
                        {
                            let raw = self.next_reg();
                            writeln!(
                                self.out,
                                "  {} = call i64 @lx_instance_get(ptr {}, i16 {})",
                                raw, obj_reg, idx
                            )
                            .unwrap();
                            let conv = self.coerce_from_i64(&raw, fty);
                            return (conv, fty.clone());
                        }
                    }
                }
                ("0".to_string(), TypeExpr::Int)
            }
            Expr::New {
                class_name: cname,
                args,
                ..
            } => {
                let info = self.sema.classes.get(cname).cloned();
                let (cid, fcount, mask) = if let Some(ref c) = info {
                    let mut m = 0u64;
                    for (i, (_, fty)) in c.fields.iter().enumerate() {
                        if fty.is_gc_ptr() && i < 64 {
                            m |= 1u64 << i;
                        }
                    }
                    (c.id, c.fields.len() as u16, m)
                } else {
                    (1, 0, 0)
                };
                let inst = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call ptr @lx_instance_new(i64 {}, i16 {}, i64 {})",
                    inst, cid, fcount, mask
                )
                .unwrap();
                if let Some(ref c) = info {
                    if let Some(init_sig) = c.methods.get("init") {
                        let mut arg_regs = vec![format!("ptr {}", inst)];
                        for (idx, a) in args.iter().enumerate() {
                            let (ar, at) = self.emit_expr(a, env, class_name);
                            let tty = init_sig.params.get(idx).cloned().unwrap_or(at.clone());
                            let cr = self.coerce_value(&ar, &at, &tty);
                            arg_regs.push(format!("{} {}", Self::llvm_ty(&tty), cr));
                        }
                        writeln!(
                            self.out,
                            "  call void @lx_cls_{}_init({})",
                            cname,
                            arg_regs.join(", ")
                        )
                        .unwrap();
                    }
                }
                (inst, TypeExpr::Named(cname.clone()))
            }
            Expr::Call { callee, args, .. } => self.emit_call(callee, args, env, class_name),
            Expr::Unary { op, expr, .. } => {
                let (v, ty) = self.emit_expr(expr, env, class_name);
                match op {
                    UnOp::Neg => {
                        let r = self.next_reg();
                        if ty == TypeExpr::Float {
                            writeln!(self.out, "  {} = fneg double {}", r, v).unwrap();
                            (r, TypeExpr::Float)
                        } else {
                            let vi = self.coerce_to_int(&v, &ty);
                            writeln!(self.out, "  {} = sub i64 0, {}", r, vi).unwrap();
                            (r, TypeExpr::Int)
                        }
                    }
                    UnOp::Not => {
                        let b = self.coerce_to_i1(&v, &ty);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = xor i1 {}, true", r, b).unwrap();
                        (r, TypeExpr::Bool)
                    }
                }
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                let (creg, cty) = self.emit_expr(cond, env, class_name);
                let ci1 = self.coerce_to_i1(&creg, &cty);
                let then_lbl = self.next_label("tern_then");
                let else_lbl = self.next_label("tern_else");
                let end_lbl = self.next_label("tern_end");
                writeln!(
                    self.out,
                    "  br i1 {}, label %{}, label %{}",
                    ci1, then_lbl, else_lbl
                )
                .unwrap();
                self.emit_label(&then_lbl);
                let (tr, tt) = self.emit_expr(then_expr, env, class_name);
                let then_end_lbl = self.current_label.clone();
                writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                self.emit_label(&else_lbl);
                let (er, et) = self.emit_expr(else_expr, env, class_name);
                if tt == TypeExpr::Void && et == TypeExpr::Void {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    self.emit_label(&end_lbl);
                    return ("0".to_string(), TypeExpr::Void);
                }
                let final_ty = if tt == TypeExpr::Void { et.clone() } else { tt.clone() };
                let tr_final = if tt == TypeExpr::Void {
                    match final_ty {
                        TypeExpr::Float => "0.0".to_string(),
                        TypeExpr::Int | TypeExpr::Bool => "0".to_string(),
                        _ if final_ty.is_gc_ptr() => "null".to_string(),
                        _ => "0".to_string(),
                    }
                } else {
                    tr
                };
                let er_final = self.coerce_value(&er, &et, &final_ty);
                let else_end_lbl = self.current_label.clone();
                writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                self.emit_label(&end_lbl);
                let lty = Self::llvm_ty(&final_ty);
                let res = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = phi {} [ {}, %{} ], [ {}, %{} ]",
                    res, lty, tr_final, then_end_lbl, er_final, else_end_lbl
                )
                .unwrap();
                (res, final_ty)
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let (lr, lt) = self.emit_expr(lhs, env, class_name);
                let (rr, rt) = self.emit_expr(rhs, env, class_name);
                if *op == BinOp::Add && (lt == TypeExpr::Str || rt == TypeExpr::Str) {
                    let ls = self.coerce_to_str(&lr, &lt);
                    let rs = self.coerce_to_str(&rr, &rt);
                    let r = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call ptr @lx_str_concat(ptr {}, ptr {})",
                        r, ls, rs
                    )
                    .unwrap();
                    return (r, TypeExpr::Str);
                }
                if (*op == BinOp::Eq || *op == BinOp::Neq)
                    && (lt == TypeExpr::Dyn || rt == TypeExpr::Dyn)
                {
                    let ld = self.coerce_to_dyn(&lr, &lt);
                    let rd = self.coerce_to_dyn(&rr, &rt);
                    let eq = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call i8 @lx_dyn_eq(ptr {}, ptr {})",
                        eq, ld, rd
                    )
                    .unwrap();
                    let r = self.next_reg();
                    if *op == BinOp::Eq {
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", r, eq).unwrap();
                    } else {
                        writeln!(self.out, "  {} = icmp eq i8 {}, 0", r, eq).unwrap();
                    }
                    return (r, TypeExpr::Bool);
                }
                if (*op == BinOp::Eq || *op == BinOp::Neq)
                    && (lt == TypeExpr::Str || rt == TypeExpr::Str)
                {
                    if lt == TypeExpr::Void || rt == TypeExpr::Void {
                        let sp = if lt == TypeExpr::Str && lr != "0" { lr.clone() } else if rt == TypeExpr::Str && rr != "0" { rr.clone() } else { "null".to_string() };
                        let r = self.next_reg();
                        let pred = if *op == BinOp::Eq { "eq" } else { "ne" };
                        writeln!(self.out, "  {} = icmp {} ptr {}, null", r, pred, sp).unwrap();
                        return (r, TypeExpr::Bool);
                    }
                    let ls = self.coerce_to_str(&lr, &lt);
                    let rs = self.coerce_to_str(&rr, &rt);
                    let eq = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call i8 @lx_str_eq(ptr {}, ptr {})",
                        eq, ls, rs
                    )
                    .unwrap();
                    let r = self.next_reg();
                    if *op == BinOp::Eq {
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", r, eq).unwrap();
                    } else {
                        writeln!(self.out, "  {} = icmp eq i8 {}, 0", r, eq).unwrap();
                    }
                    return (r, TypeExpr::Bool);
                }
                if (*op == BinOp::Eq || *op == BinOp::Neq)
                    && (lt.is_gc_ptr() || rt.is_gc_ptr())
                {
                    let lp = if lt.is_gc_ptr() && lr != "0" { lr.clone() } else { "null".to_string() };
                    let rp = if rt.is_gc_ptr() && rr != "0" { rr.clone() } else { "null".to_string() };
                    let r = self.next_reg();
                    let pred = if *op == BinOp::Eq { "eq" } else { "ne" };
                    writeln!(self.out, "  {} = icmp {} ptr {}, {}", r, pred, lp, rp).unwrap();
                    return (r, TypeExpr::Bool);
                }
                if (*op == BinOp::Eq || *op == BinOp::Neq)
                    && ((lt == TypeExpr::Void) != (rt == TypeExpr::Void))
                {
                    return ((if *op == BinOp::Neq { "1" } else { "0" }).to_string(), TypeExpr::Bool);
                }
                if *op == BinOp::And || *op == BinOp::Or {
                    let l1 = self.coerce_to_i1(&lr, &lt);
                    let r1 = self.coerce_to_i1(&rr, &rt);
                    let r = self.next_reg();
                    let ins = if *op == BinOp::And { "and" } else { "or" };
                    writeln!(self.out, "  {} = {} i1 {}, {}", r, ins, l1, r1).unwrap();
                    return (r, TypeExpr::Bool);
                }
                if *op == BinOp::Pow {
                    let lf = self.coerce_to_float(&lr, &lt);
                    let rf = self.coerce_to_float(&rr, &rt);
                    let r = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call double @lx_math_pow(double {}, double {})",
                        r, lf, rf
                    )
                    .unwrap();
                    if lt == TypeExpr::Float || rt == TypeExpr::Float {
                        return (r, TypeExpr::Float);
                    }
                    let ri = self.next_reg();
                    writeln!(self.out, "  {} = fptosi double {} to i64", ri, r).unwrap();
                    return (ri, TypeExpr::Int);
                }
                let is_float = lt == TypeExpr::Float || rt == TypeExpr::Float;
                if is_float {
                    let lf = self.coerce_to_float(&lr, &lt);
                    let rf = self.coerce_to_float(&rr, &rt);
                    let r = self.next_reg();
                    let (ins, res_ty) = match op {
                        BinOp::Add => ("fadd double", TypeExpr::Float),
                        BinOp::Sub => ("fsub double", TypeExpr::Float),
                        BinOp::Mul => ("fmul double", TypeExpr::Float),
                        BinOp::Div => ("fdiv double", TypeExpr::Float),
                        BinOp::Mod => ("frem double", TypeExpr::Float),
                        BinOp::Eq => ("fcmp oeq double", TypeExpr::Bool),
                        BinOp::Neq => ("fcmp one double", TypeExpr::Bool),
                        BinOp::Lt => ("fcmp olt double", TypeExpr::Bool),
                        BinOp::Lte => ("fcmp ole double", TypeExpr::Bool),
                        BinOp::Gt => ("fcmp ogt double", TypeExpr::Bool),
                        BinOp::Gte => ("fcmp oge double", TypeExpr::Bool),
                        _ => unreachable!(),
                    };
                    writeln!(self.out, "  {} = {} {}, {}", r, ins, lf, rf).unwrap();
                    (r, res_ty)
                } else {
                    let li = self.coerce_to_int(&lr, &lt);
                    let ri = self.coerce_to_int(&rr, &rt);
                    let r = self.next_reg();
                    let (ins, res_ty) = match op {
                        BinOp::Add => ("add i64", TypeExpr::Int),
                        BinOp::Sub => ("sub i64", TypeExpr::Int),
                        BinOp::Mul => ("mul i64", TypeExpr::Int),
                        BinOp::Div => ("sdiv i64", TypeExpr::Int),
                        BinOp::Mod => ("srem i64", TypeExpr::Int),
                        BinOp::Eq => ("icmp eq i64", TypeExpr::Bool),
                        BinOp::Neq => ("icmp ne i64", TypeExpr::Bool),
                        BinOp::Lt => ("icmp slt i64", TypeExpr::Bool),
                        BinOp::Lte => ("icmp sle i64", TypeExpr::Bool),
                        BinOp::Gt => ("icmp sgt i64", TypeExpr::Bool),
                        BinOp::Gte => ("icmp sge i64", TypeExpr::Bool),
                        _ => unreachable!(),
                    };
                    writeln!(self.out, "  {} = {} {}, {}", r, ins, li, ri).unwrap();
                    (r, res_ty)
                }
            }
        }
    }

    fn coerce_to_str(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Str => reg.to_string(),
            TypeExpr::Int => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_int_to_str(i64 {})", r, reg).unwrap();
                r
            }
            TypeExpr::Float => {
                let r = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call ptr @lx_float_to_str(double {})",
                    r, reg
                )
                .unwrap();
                r
            }
            TypeExpr::Bool => {
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, reg).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_bool_to_str(i8 {})", r, b8).unwrap();
                r
            }
            TypeExpr::Dyn => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_to_str(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Map | TypeExpr::Array(_) => {
                let d = self.coerce_to_dyn(reg, ty);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_dyn_to_str(ptr {})", r, d).unwrap();
                r
            }
            _ => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_int_to_str(i64 0)", r).unwrap();
                r
            }
        }
    }

    fn emit_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        match callee {
            Expr::Ident(name, _) if name == "print" || name == "println" => {
                if args.is_empty() {
                    writeln!(self.out, "  call void @lx_println_empty()").unwrap();
                } else {
                    for a in args {
                        let (r, ty) = self.emit_expr(a, env, class_name);
                        match ty {
                            TypeExpr::Str => {
                                writeln!(self.out, "  call void @lx_print_str(ptr {})", r).unwrap();
                            }
                            TypeExpr::Float => {
                                writeln!(self.out, "  call void @lx_print_float(double {})", r).unwrap();
                            }
                            TypeExpr::Bool => {
                                let b8 = self.next_reg();
                                writeln!(self.out, "  {} = zext i1 {} to i8", b8, r).unwrap();
                                writeln!(self.out, "  call void @lx_print_bool(i8 {})", b8).unwrap();
                            }
                            TypeExpr::Dyn => {
                                writeln!(self.out, "  call void @lx_print_dyn(ptr {})", r).unwrap();
                            }
                            TypeExpr::Map | TypeExpr::Array(_) => {
                                let d = self.coerce_to_dyn(&r, &ty);
                                writeln!(self.out, "  call void @lx_print_dyn(ptr {})", d).unwrap();
                            }
                            _ => {
                                let i = self.coerce_to_int(&r, &ty);
                                writeln!(self.out, "  call void @lx_print_int(i64 {})", i).unwrap();
                            }
                        }
                    }
                }
                ("0".to_string(), TypeExpr::Void)
            }
            Expr::Ident(name, _) if name == "len" => {
                if let Some(a) = args.first() {
                    let (r, ty) = self.emit_expr(a, env, class_name);
                    let out = self.next_reg();
                    match ty {
                        TypeExpr::Str => writeln!(self.out, "  {} = call i64 @lx_str_len(ptr {})", out, r).unwrap(),
                        TypeExpr::Array(_) => writeln!(self.out, "  {} = call i64 @lx_array_len(ptr {})", out, r).unwrap(),
                        TypeExpr::Map => writeln!(self.out, "  {} = call i64 @lx_map_len(ptr {})", out, r).unwrap(),
                        TypeExpr::Dyn => writeln!(self.out, "  {} = call i64 @lx_dyn_len(ptr {})", out, r).unwrap(),
                        _ => return ("0".to_string(), TypeExpr::Int),
                    }
                    return (out, TypeExpr::Int);
                }
                ("0".to_string(), TypeExpr::Int)
            }
            Expr::Ident(name, _) if name == "input" => {
                if let Some(a) = args.first() {
                    let (pr, pt) = self.emit_expr(a, env, class_name);
                    let ps = self.coerce_to_str(&pr, &pt);
                    let r = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call ptr @lx_io_input_prompt(ptr {})",
                        r, ps
                    )
                    .unwrap();
                    (r, TypeExpr::Str)
                } else {
                    let r = self.next_reg();
                    writeln!(self.out, "  {} = call ptr @lx_input_line()", r).unwrap();
                    (r, TypeExpr::Str)
                }
            }
            Expr::Ident(name, _) if name == "to_str" => {
                if let Some(a) = args.first() {
                    let (r, t) = self.emit_expr(a, env, class_name);
                    return (self.coerce_to_str(&r, &t), TypeExpr::Str);
                }
                ("null".to_string(), TypeExpr::Str)
            }
            Expr::Ident(name, _) if name == "to_int" => {
                if let Some(a) = args.first() {
                    let (r, t) = self.emit_expr(a, env, class_name);
                    return (self.coerce_to_int(&r, &t), TypeExpr::Int);
                }
                ("0".to_string(), TypeExpr::Int)
            }
            Expr::Ident(name, _) if name == "to_float" => {
                if let Some(a) = args.first() {
                    let (r, t) = self.emit_expr(a, env, class_name);
                    return (self.coerce_to_float(&r, &t), TypeExpr::Float);
                }
                ("0.0".to_string(), TypeExpr::Float)
            }
            Expr::Ident(name, _) if name == "assert" => {
                if !args.is_empty() {
                    let (cr, ct) = self.emit_expr(&args[0], env, class_name);
                    let ci1 = self.coerce_to_i1(&cr, &ct);
                    let c8 = self.next_reg();
                    writeln!(self.out, "  {} = zext i1 {} to i8", c8, ci1).unwrap();
                    let msg_reg = if args.len() > 1 {
                        let (mr, mt) = self.emit_expr(&args[1], env, class_name);
                        self.coerce_to_str(&mr, &mt)
                    } else {
                        self.emit_expr(&Expr::StrLit("assertion failed".into(), args[0].span()), env, class_name).0
                    };
                    writeln!(
                        self.out,
                        "  call void @lx_assert(i8 {}, ptr {})",
                        c8, msg_reg
                    )
                    .unwrap();
                }
                ("0".to_string(), TypeExpr::Void)
            }
            Expr::Ident(name, _) => {
                let sig_params = self.sema.functions.get(name).map(|f| f.params.clone()).unwrap_or_default();
                let mut evaluated = Vec::new();
                for (idx, a) in args.iter().enumerate() {
                    let (r, t) = self.emit_expr(a, env, class_name);
                    let target_ty = sig_params.get(idx).cloned().unwrap_or(t.clone());
                    let cr = self.coerce_value(&r, &t, &target_ty);
                    evaluated.push(format!("{} {}", Self::llvm_ty(&target_ty), cr));
                }
                let ret_ty = self
                    .sema
                    .functions
                    .get(name)
                    .map(|f| f.ret_ty.clone())
                    .unwrap_or(TypeExpr::Void);
                let lret = Self::llvm_ty(&ret_ty);
                if lret == "void" {
                    writeln!(
                        self.out,
                        "  call void @lx_fn_{}({})",
                        name,
                        evaluated.join(", ")
                    )
                    .unwrap();
                    ("0".to_string(), TypeExpr::Void)
                } else {
                    let r = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call {} @lx_fn_{}({})",
                        r,
                        lret,
                        name,
                        evaluated.join(", ")
                    )
                    .unwrap();
                    (r, ret_ty)
                }
            }
            Expr::FieldAccess { object, field, .. } => {
                if let Expr::Ident(mod_name, _) = object.as_ref() {
                    match mod_name.as_str() {
                        "math" => return self.emit_math_call(field, args, env, class_name),
                        "io" => return self.emit_io_call(field, args, env, class_name),
                        "random" => return self.emit_random_call(field, args, env, class_name),
                        "time" => return self.emit_time_call(field, args, env, class_name),
                        "os" => return self.emit_os_call(field, args, env, class_name),
                        "json" => return self.emit_json_call(field, args, env, class_name),
                        "http" => return self.emit_http_call(field, args, env, class_name),
                        "ligame" => return self.emit_ligame_call(field, args, env, class_name),
                        "crypto" => return self.emit_crypto_call(field, args, env, class_name),
                        "path" => return self.emit_path_call(field, args, env, class_name),
                        "ffi" => return self.emit_ffi_call(field, args, env, class_name),
                        "tr" => return self.emit_tr_call(field, args, env, class_name),
                        "vec" => return self.emit_vec_call(field, args, env, class_name),
                        "color" => return self.emit_color_call(field, args, env, class_name),
                        "timer" => return self.emit_timer_call(field, args, env, class_name),
                        "lai" => return self.emit_lai_call(field, args, env, class_name),
                        "gc" => {
                            match field.as_str() {
                                "collect" => writeln!(self.out, "  call void @lx_gc_collect()").unwrap(),
                                "stats" => writeln!(self.out, "  call void @lx_gc_print_stats()").unwrap(),
                                "report" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call ptr @lx_gc_report()", r).unwrap();
                                    return (r, TypeExpr::Str);
                                }
                                "live_count" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_gc_live_count()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "bytes" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_gc_bytes()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "peak_bytes" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_gc_peak_bytes()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "total_freed" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_gc_total_freed()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "collections" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_gc_collections()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "pause" => writeln!(self.out, "  call void @lx_gc_pause()").unwrap(),
                                "resume" => writeln!(self.out, "  call void @lx_gc_resume()").unwrap(),
                                "is_paused" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i8 @lx_gc_is_paused()", r).unwrap();
                                    return (r, TypeExpr::Bool);
                                }
                                "set_threshold" if !args.is_empty() => {
                                    let (v, _) = self.emit_expr(&args[0], env, class_name);
                                    writeln!(self.out, "  call void @lx_gc_set_threshold_i64(i64 {})", v).unwrap();
                                }
                                _ => {}
                            }
                            return ("0".to_string(), TypeExpr::Void);
                        }
                        "sys" => {
                            match field.as_str() {
                                "clock" => {
                                    let r = self.next_reg();
                                    writeln!(self.out, "  {} = call i64 @lx_clock_ms()", r).unwrap();
                                    return (r, TypeExpr::Int);
                                }
                                "sleep" if !args.is_empty() => {
                                    let (ms, mt) = self.emit_expr(&args[0], env, class_name);
                                    let mi = self.coerce_to_int(&ms, &mt);
                                    writeln!(self.out, "  call void @lx_sys_sleep(i64 {})", mi).unwrap();
                                }
                                "exit" if !args.is_empty() => {
                                    let (code, ct) = self.emit_expr(&args[0], env, class_name);
                                    let ci = self.coerce_to_int(&code, &ct);
                                    writeln!(self.out, "  call void @lx_exit(i64 {})", ci).unwrap();
                                }
                                _ => {}
                            }
                            return ("0".to_string(), TypeExpr::Void);
                        }
                        _ => {}
                    }
                }
                let (obj_reg, obj_ty) = self.emit_expr(object, env, class_name);
                match (&obj_ty, field.as_str()) {
                    (TypeExpr::Array(inner), "push") => {
                        if let Some(a) = args.first() {
                            let (vr, vt) = self.emit_expr(a, env, class_name);
                            let as_i64 = self.coerce_to_i64(&vr, &vt);
                            writeln!(self.out, "  call void @lx_array_push(ptr {}, i64 {})", obj_reg, as_i64).unwrap();
                        }
                        let _ = inner;
                        ("0".to_string(), TypeExpr::Void)
                    }
                    (TypeExpr::Array(inner), "pop") => {
                        let raw = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_array_pop(ptr {})", raw, obj_reg).unwrap();
                        let conv = self.coerce_from_i64(&raw, inner);
                        (conv, (**inner).clone())
                    }
                    (TypeExpr::Array(_), "len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_array_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Array(_), "reverse") => {
                        writeln!(self.out, "  call void @lx_array_reverse(ptr {})", obj_reg).unwrap();
                        ("0".to_string(), TypeExpr::Void)
                    }
                    (TypeExpr::Array(_), "clear") => {
                        writeln!(self.out, "  call void @lx_array_clear(ptr {})", obj_reg).unwrap();
                        ("0".to_string(), TypeExpr::Void)
                    }
                    (TypeExpr::Array(_), "contains") if !args.is_empty() => {
                        let (vr, vt) = self.emit_expr(&args[0], env, class_name);
                        let as_i64 = self.coerce_to_i64(&vr, &vt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_array_contains(ptr {}, i64 {})", b8, obj_reg, as_i64).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Array(_), "index_of") if !args.is_empty() => {
                        let (vr, vt) = self.emit_expr(&args[0], env, class_name);
                        let as_i64 = self.coerce_to_i64(&vr, &vt);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_array_index_of(ptr {}, i64 {})", r, obj_reg, as_i64).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Array(_), "join") => {
                        let sep = if let Some(a) = args.first() {
                            let (sr, st) = self.emit_expr(a, env, class_name);
                            self.coerce_to_str(&sr, &st)
                        } else {
                            self.emit_expr(&Expr::StrLit("".into(), object.span()), env, class_name).0
                        };
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_array_join(ptr {}, ptr {})", r, obj_reg, sep).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Array(inner), "slice") if args.len() >= 2 => {
                        let (sr, st) = self.emit_expr(&args[0], env, class_name);
                        let (er, et) = self.emit_expr(&args[1], env, class_name);
                        let si = self.coerce_to_int(&sr, &st);
                        let ei = self.coerce_to_int(&er, &et);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_array_slice(ptr {}, i64 {}, i64 {})", r, obj_reg, si, ei).unwrap();
                        (r, TypeExpr::Array(inner.clone()))
                    }
                    (TypeExpr::Map, "len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_map_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Map, "has") if !args.is_empty() => {
                        let (kr, kt) = self.emit_expr(&args[0], env, class_name);
                        let ks = self.coerce_to_str(&kr, &kt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_map_has(ptr {}, ptr {})", b8, obj_reg, ks).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Map, "remove") if !args.is_empty() => {
                        let (kr, kt) = self.emit_expr(&args[0], env, class_name);
                        let ks = self.coerce_to_str(&kr, &kt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_map_remove(ptr {}, ptr {})", b8, obj_reg, ks).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Map, "keys") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_map_keys(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Array(Box::new(TypeExpr::Str)))
                    }
                    (TypeExpr::Map, "values") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_map_values(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Array(Box::new(TypeExpr::Dyn)))
                    }
                    (TypeExpr::Map, "get") if !args.is_empty() => {
                        let (kr, kt) = self.emit_expr(&args[0], env, class_name);
                        let ks = self.coerce_to_str(&kr, &kt);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_map_get(ptr {}, ptr {})", r, obj_reg, ks).unwrap();
                        (r, TypeExpr::Dyn)
                    }
                    (TypeExpr::Map, "clear") => {
                        writeln!(self.out, "  call void @lx_map_clear(ptr {})", obj_reg).unwrap();
                        ("0".to_string(), TypeExpr::Void)
                    }
                    (TypeExpr::Dyn, "len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_dyn_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Str, "len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_str_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Str, "char_len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_str_char_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Str, "byte_len") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_str_byte_len(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Str, "is_empty") => {
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_str_is_empty(ptr {})", b8, obj_reg).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Str, "upper") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_upper(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "lower") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_lower(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "title") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_title(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "capitalize") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_capitalize(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "reverse") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_reverse(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "slugify") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_slugify(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "pad_left") if args.len() >= 1 => {
                        let (wr, wt) = self.emit_expr(&args[0], env, class_name);
                        let wi = self.coerce_to_int(&wr, &wt);
                        let fs = if args.len() >= 2 {
                            let (fr, ft) = self.emit_expr(&args[1], env, class_name);
                            self.coerce_to_str(&fr, &ft)
                        } else {
                            let (sym, len) = self.intern_cstr(" ");
                            let g = self.next_reg();
                            writeln!(self.out, "  {} = getelementptr inbounds [{} x i8], ptr {}, i64 0, i64 0", g, len, sym).unwrap();
                            let s = self.next_reg();
                            writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", s, g).unwrap();
                            s
                        };
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_pad_left(ptr {}, i64 {}, ptr {})", r, obj_reg, wi, fs).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "pad_right") if args.len() >= 1 => {
                        let (wr, wt) = self.emit_expr(&args[0], env, class_name);
                        let wi = self.coerce_to_int(&wr, &wt);
                        let fs = if args.len() >= 2 {
                            let (fr, ft) = self.emit_expr(&args[1], env, class_name);
                            self.coerce_to_str(&fr, &ft)
                        } else {
                            let (sym, len) = self.intern_cstr(" ");
                            let g = self.next_reg();
                            writeln!(self.out, "  {} = getelementptr inbounds [{} x i8], ptr {}, i64 0, i64 0", g, len, sym).unwrap();
                            let s = self.next_reg();
                            writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", s, g).unwrap();
                            s
                        };
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_pad_right(ptr {}, i64 {}, ptr {})", r, obj_reg, wi, fs).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "trim") => {
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_trim(ptr {})", r, obj_reg).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "contains") if !args.is_empty() => {
                        let (nr, nt) = self.emit_expr(&args[0], env, class_name);
                        let ns = self.coerce_to_str(&nr, &nt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_str_contains(ptr {}, ptr {})", b8, obj_reg, ns).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Str, "starts_with") if !args.is_empty() => {
                        let (nr, nt) = self.emit_expr(&args[0], env, class_name);
                        let ns = self.coerce_to_str(&nr, &nt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_str_starts_with(ptr {}, ptr {})", b8, obj_reg, ns).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Str, "ends_with") if !args.is_empty() => {
                        let (nr, nt) = self.emit_expr(&args[0], env, class_name);
                        let ns = self.coerce_to_str(&nr, &nt);
                        let b8 = self.next_reg();
                        writeln!(self.out, "  {} = call i8 @lx_str_ends_with(ptr {}, ptr {})", b8, obj_reg, ns).unwrap();
                        let b1 = self.next_reg();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                        (b1, TypeExpr::Bool)
                    }
                    (TypeExpr::Str, "index_of") if !args.is_empty() => {
                        let (nr, nt) = self.emit_expr(&args[0], env, class_name);
                        let ns = self.coerce_to_str(&nr, &nt);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call i64 @lx_str_index_of(ptr {}, ptr {})", r, obj_reg, ns).unwrap();
                        (r, TypeExpr::Int)
                    }
                    (TypeExpr::Str, "replace") if args.len() >= 2 => {
                        let (fr, ft) = self.emit_expr(&args[0], env, class_name);
                        let (tr, tt) = self.emit_expr(&args[1], env, class_name);
                        let fs = self.coerce_to_str(&fr, &ft);
                        let ts = self.coerce_to_str(&tr, &tt);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_replace(ptr {}, ptr {}, ptr {})", r, obj_reg, fs, ts).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "split") if !args.is_empty() => {
                        let (sr, st) = self.emit_expr(&args[0], env, class_name);
                        let ss = self.coerce_to_str(&sr, &st);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_split(ptr {}, ptr {})", r, obj_reg, ss).unwrap();
                        (r, TypeExpr::Array(Box::new(TypeExpr::Str)))
                    }
                    (TypeExpr::Str, "substr") if args.len() >= 2 => {
                        let (sr, st) = self.emit_expr(&args[0], env, class_name);
                        let (lr, lt) = self.emit_expr(&args[1], env, class_name);
                        let si = self.coerce_to_int(&sr, &st);
                        let li = self.coerce_to_int(&lr, &lt);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_substr(ptr {}, i64 {}, i64 {})", r, obj_reg, si, li).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "repeat") if !args.is_empty() => {
                        let (cr, ct) = self.emit_expr(&args[0], env, class_name);
                        let ci = self.coerce_to_int(&cr, &ct);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_repeat(ptr {}, i64 {})", r, obj_reg, ci).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Str, "char_at") if !args.is_empty() => {
                        let (ir, it) = self.emit_expr(&args[0], env, class_name);
                        let ii = self.coerce_to_int(&ir, &it);
                        let r = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_str_char_at(ptr {}, i64 {})", r, obj_reg, ii).unwrap();
                        (r, TypeExpr::Str)
                    }
                    (TypeExpr::Named(cname), _) => {
                        let sig_params = self.sema.classes.get(cname).and_then(|c| c.methods.get(field)).map(|m| m.params.clone()).unwrap_or_default();
                        let mut arg_list = vec![format!("ptr {}", obj_reg)];
                        for (idx, a) in args.iter().enumerate() {
                            let (ar, at) = self.emit_expr(a, env, class_name);
                            let tty = sig_params.get(idx).cloned().unwrap_or(at.clone());
                            let cr = self.coerce_value(&ar, &at, &tty);
                            arg_list.push(format!("{} {}", Self::llvm_ty(&tty), cr));
                        }
                        let ret_ty = self
                            .sema
                            .classes
                            .get(cname)
                            .and_then(|c| c.methods.get(field))
                            .map(|m| m.ret_ty.clone())
                            .unwrap_or(TypeExpr::Void);
                        let lret = Self::llvm_ty(&ret_ty);
                        if lret == "void" {
                            writeln!(
                                self.out,
                                "  call void @lx_cls_{}_{}({})",
                                cname,
                                field,
                                arg_list.join(", ")
                            )
                            .unwrap();
                            ("0".to_string(), TypeExpr::Void)
                        } else {
                            let r = self.next_reg();
                            writeln!(
                                self.out,
                                "  {} = call {} @lx_cls_{}_{}({})",
                                r,
                                lret,
                                cname,
                                field,
                                arg_list.join(", ")
                            )
                            .unwrap();
                            (r, ret_ty)
                        }
                    }
                    _ => ("0".to_string(), TypeExpr::Void),
                }
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_io_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "read_file" if !evals.is_empty() => {
                let ps = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_io_read_file(ptr {})", r, ps).unwrap();
                (r, TypeExpr::Str)
            }
            "write_file" if evals.len() >= 2 => {
                let ps = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let cs = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_io_write_file(ptr {}, ptr {})", b8, ps, cs).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "exists" if !evals.is_empty() => {
                let ps = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_io_exists(ptr {})", b8, ps).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "input" => {
                let r = self.next_reg();
                if let Some((pr, pt)) = evals.first() {
                    let ps = self.coerce_to_str(pr, pt);
                    writeln!(self.out, "  {} = call ptr @lx_io_input_prompt(ptr {})", r, ps).unwrap();
                } else {
                    writeln!(self.out, "  {} = call ptr @lx_input_line()", r).unwrap();
                }
                (r, TypeExpr::Str)
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_math_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        let r = self.next_reg();
        match func {
            "add" | "sub" | "mul" | "div" | "mod" | "min" | "max" | "rand_int"
                if evals.len() >= 2 =>
            {
                let a = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_int(&evals[1].0, &evals[1].1);
                writeln!(self.out, "  {} = call i64 @lx_math_{}(i64 {}, i64 {})", r, func, a, b).unwrap();
                (r, TypeExpr::Int)
            }
            "clamp" if evals.len() >= 3 => {
                let a = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let c = self.coerce_to_int(&evals[2].0, &evals[2].1);
                writeln!(self.out, "  {} = call i64 @lx_math_clamp(i64 {}, i64 {}, i64 {})", r, a, b, c).unwrap();
                (r, TypeExpr::Int)
            }
            "abs" if !evals.is_empty() => {
                let a = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  {} = call i64 @lx_math_abs(i64 {})", r, a).unwrap();
                (r, TypeExpr::Int)
            }
            "rand" => {
                writeln!(self.out, "  {} = call double @lx_math_rand()", r).unwrap();
                (r, TypeExpr::Float)
            }
            "pow" | "hypot" if evals.len() >= 2 => {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_float(&evals[1].0, &evals[1].1);
                writeln!(self.out, "  {} = call double @lx_math_{}(double {}, double {})", r, func, a, b).unwrap();
                (r, TypeExpr::Float)
            }
            "sqrt" | "sin" | "cos" | "tan" | "log" | "exp" | "floor" | "ceil" | "round" | "fabs"
                if !evals.is_empty() =>
            {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  {} = call double @lx_math_{}(double {})", r, func, a).unwrap();
                (r, TypeExpr::Float)
            }
            _ => ("0".to_string(), TypeExpr::Int),
        }
    }

    fn emit_random_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "seed" if !evals.is_empty() => {
                let s = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_random_seed(i64 {})", s).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "int" if evals.len() >= 2 => {
                let lo = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let hi = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_random_int(i64 {}, i64 {})", r, lo, hi).unwrap();
                (r, TypeExpr::Int)
            }
            "float" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_random_float()", r).unwrap();
                (r, TypeExpr::Float)
            }
            "range" if evals.len() >= 2 => {
                let lo = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let hi = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_random_range(double {}, double {})", r, lo, hi).unwrap();
                (r, TypeExpr::Float)
            }
            "bool" => {
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_random_bool()", b8).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "chance" if !evals.is_empty() => {
                let p = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_random_chance(double {})", b8, p).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "uuid" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_random_uuid()", r).unwrap();
                (r, TypeExpr::Str)
            }
            "choice" if !evals.is_empty() && evals[0].1.is_gc_ptr() => {
                let elem_ty = match &evals[0].1 {
                    TypeExpr::Array(inner) => (**inner).clone(),
                    _ => TypeExpr::Int,
                };
                let raw = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_random_choice(ptr {})", raw, evals[0].0).unwrap();
                (self.coerce_from_i64(&raw, &elem_ty), elem_ty)
            }
            "shuffle" if !evals.is_empty() && evals[0].1.is_gc_ptr() => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_random_shuffle(ptr {})", r, evals[0].0).unwrap();
                (r, evals[0].1.clone())
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_time_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "now" | "unix" | "mono_ns" | "mono_ms" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_time_{}()", r, func).unwrap();
                (r, TypeExpr::Int)
            }
            "sleep" if !evals.is_empty() => {
                let ms = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_time_sleep(i64 {})", ms).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "iso" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_time_iso()", r).unwrap();
                (r, TypeExpr::Str)
            }
            "format" if !evals.is_empty() => {
                let ms = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_time_format(i64 {})", r, ms).unwrap();
                (r, TypeExpr::Str)
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_os_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "name" | "arch" | "hostname" | "user" | "cwd" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_os_{}()", r, func).unwrap();
                (r, TypeExpr::Str)
            }
            "cpu_count" | "memory_mb" | "pid" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_os_{}()", r, func).unwrap();
                (r, TypeExpr::Int)
            }
            "env" | "exec" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_os_{}(ptr {})", r, func, s).unwrap();
                (r, TypeExpr::Str)
            }
            "read_file" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_io_read_file(ptr {})", r, p).unwrap();
                (r, TypeExpr::Str)
            }
            "write_file" if evals.len() >= 2 => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let c = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_io_write_file(ptr {}, ptr {})", b8, p, c).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "exists" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_io_exists(ptr {})", b8, p).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "set_env" | "append_file" if evals.len() >= 2 => {
                let a = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_os_{}(ptr {}, ptr {})", b8, func, a, b).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "is_dir" | "is_file" | "mkdir" | "remove" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_os_{}(ptr {})", b8, func, p).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "file_size" | "exec_code" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_os_{}(ptr {})", r, func, p).unwrap();
                (r, TypeExpr::Int)
            }
            "list_dir" => {
                let p = if let Some((pr, pt)) = evals.first() {
                    self.coerce_to_str(pr, pt)
                } else {
                    self.emit_expr(&Expr::StrLit(".".into(), crate::token::Span::new(1, 1)), env, class_name).0
                };
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_os_list_dir(ptr {})", r, p).unwrap();
                (r, TypeExpr::Array(Box::new(TypeExpr::Str)))
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_json_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "parse" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_json_parse(ptr {})", r, s).unwrap();
                (r, TypeExpr::Dyn)
            }
            "stringify" if !evals.is_empty() => {
                let d = self.coerce_to_dyn(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_json_stringify_dyn(ptr {})", r, d).unwrap();
                (r, TypeExpr::Str)
            }
            "pretty" if !evals.is_empty() => {
                let d = self.coerce_to_dyn(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_json_pretty_dyn(ptr {})", r, d).unwrap();
                (r, TypeExpr::Str)
            }
            "valid" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_json_valid(ptr {})", b8, s).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_http_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "get" if !evals.is_empty() => {
                let u = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_http_get(ptr {})", r, u).unwrap();
                (r, TypeExpr::Map)
            }
            "post" if evals.len() >= 2 => {
                let u = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let ct = if evals.len() >= 3 {
                    self.coerce_to_str(&evals[2].0, &evals[2].1)
                } else {
                    self.emit_expr(&Expr::StrLit("application/json".into(), crate::token::Span::new(1, 1)), env, class_name).0
                };
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_http_post(ptr {}, ptr {}, ptr {})", r, u, b, ct).unwrap();
                (r, TypeExpr::Map)
            }
            "request" if evals.len() >= 2 => {
                let m = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let u = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b = if evals.len() >= 3 {
                    self.coerce_to_str(&evals[2].0, &evals[2].1)
                } else {
                    self.emit_expr(&Expr::StrLit("".into(), crate::token::Span::new(1, 1)), env, class_name).0
                };
                let hdrs = if evals.len() >= 4 && evals[3].1 == TypeExpr::Map {
                    evals[3].0.clone()
                } else {
                    "null".to_string()
                };
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_http_request(ptr {}, ptr {}, ptr {}, ptr {})", r, m, u, b, hdrs).unwrap();
                (r, TypeExpr::Map)
            }
            "download" if evals.len() >= 2 => {
                let u = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let dest = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_http_download(ptr {}, ptr {})", b8, u, dest).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "serve_once" if evals.len() >= 3 => {
                let port = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let status = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let body = self.coerce_to_str(&evals[2].0, &evals[2].1);
                let ct = if evals.len() >= 4 {
                    self.coerce_to_str(&evals[3].0, &evals[3].1)
                } else {
                    self.emit_expr(&Expr::StrLit("text/plain".into(), crate::token::Span::new(1, 1)), env, class_name).0
                };
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_http_serve_once(i64 {}, i64 {}, ptr {}, ptr {})", b8, port, status, body, ct).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "url_encode" | "url_decode" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_http_{}(ptr {})", r, func, s).unwrap();
                (r, TypeExpr::Str)
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_ligame_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "init" if evals.len() >= 3 => {
                let title = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let w = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let h = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_init(ptr {}, i64 {}, i64 {})", b8, title, w, h).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "set_headless" if !evals.is_empty() => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(self.out, "  call void @lx_ligame_set_headless(i8 {})", b8).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_title" if !evals.is_empty() => {
                let title = self.coerce_to_str(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_ligame_set_title(ptr {})", title).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_cursor" if !evals.is_empty() => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(self.out, "  call void @lx_ligame_set_cursor(i8 {})", b8).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "limit_fps" if !evals.is_empty() => {
                let fps = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_ligame_limit_fps(i64 {})", fps).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "is_open" => {
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_is_open()", b8).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "clear" if evals.len() >= 3 => {
                let r = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let g = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let b = self.coerce_to_int(&evals[2].0, &evals[2].1);
                writeln!(self.out, "  call void @lx_ligame_clear(i64 {}, i64 {}, i64 {})", r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "pixel" if evals.len() >= 5 => {
                let x = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let r = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let g = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let b = self.coerce_to_int(&evals[4].0, &evals[4].1);
                writeln!(self.out, "  call void @lx_ligame_pixel(i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", x, y, r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "rect" | "rect_outline" | "line" | "ellipse" if evals.len() >= 7 => {
                let mut iv = Vec::with_capacity(7);
                for i in 0..7 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_{}(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    func, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "rect_alpha" | "rounded_rect" | "line_thick" if evals.len() >= 8 => {
                let mut iv = Vec::with_capacity(8);
                for i in 0..8 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_{}(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    func, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "gradient_rect" if evals.len() >= 11 => {
                let mut iv = Vec::with_capacity(10);
                for i in 0..10 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                let b1 = self.coerce_to_i1(&evals[10].0, &evals[10].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(
                    self.out,
                    "  call void @lx_ligame_gradient_rect(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i8 {})",
                    iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7], iv[8], iv[9], b8
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "circle" | "circle_outline" if evals.len() >= 6 => {
                let mut iv = Vec::with_capacity(6);
                for i in 0..6 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_{}(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    func, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "triangle" if evals.len() >= 9 => {
                let mut iv = Vec::with_capacity(9);
                for i in 0..9 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_triangle(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7], iv[8]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "bar" if evals.len() >= 11 => {
                let x = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let w = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let h = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let ratio = self.coerce_to_float(&evals[4].0, &evals[4].1);
                let mut c = Vec::with_capacity(6);
                for i in 5..11 {
                    c.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_bar(i64 {}, i64 {}, i64 {}, i64 {}, double {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    x, y, w, h, ratio, c[0], c[1], c[2], c[3], c[4], c[5]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "panel" if evals.len() >= 11 => {
                let mut iv = Vec::with_capacity(11);
                for i in 0..11 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_panel(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7], iv[8], iv[9], iv[10]
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "text" if evals.len() >= 6 => {
                let x = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let msg = self.coerce_to_str(&evals[2].0, &evals[2].1);
                let r = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let g = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let b = self.coerce_to_int(&evals[5].0, &evals[5].1);
                writeln!(
                    self.out,
                    "  call void @lx_ligame_text(i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {})",
                    x, y, msg, r, g, b
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "text_scaled" | "text_center" if evals.len() >= 7 => {
                let x = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let msg = self.coerce_to_str(&evals[2].0, &evals[2].1);
                let sc = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let r = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let g = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let b = self.coerce_to_int(&evals[6].0, &evals[6].1);
                writeln!(
                    self.out,
                    "  call void @lx_ligame_{}(i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    func, x, y, msg, sc, r, g, b
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "begin_3d" | "end_3d" | "clear_lights" | "draw_sky" | "present" | "close" => {
                writeln!(self.out, "  call void @lx_ligame_{}()", func).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_aa" | "set_shadow_res" | "tex_free" | "bind_texture" | "mesh_recompute_normals" if !evals.is_empty() => {
                let v = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_ligame_{}(i64 {})", func, v).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_shadows" | "set_tonemap" if !evals.is_empty() => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(self.out, "  call void @lx_ligame_{}(i8 {})", func, b8).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_bloom" if evals.len() >= 3 => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                let th = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let it = self.coerce_to_float(&evals[2].0, &evals[2].1);
                writeln!(self.out, "  call void @lx_ligame_set_bloom(i8 {}, double {}, double {})", b8, th, it).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_material" if evals.len() >= 3 => {
                let r = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let m = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let e = self.coerce_to_float(&evals[2].0, &evals[2].1);
                writeln!(self.out, "  call void @lx_ligame_set_material(double {}, double {}, double {})", r, m, e).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "tex_new" if evals.len() >= 2 => {
                let w = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let h = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_tex_new(i64 {}, i64 {})", r, w, h).unwrap();
                (r, TypeExpr::Int)
            }
            "tex_set_pixel" if evals.len() >= 7 => {
                let mut iv = Vec::with_capacity(7);
                for i in 0..7 { iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_tex_set_pixel(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "tex_load_bmp" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_tex_load_bmp(ptr {})", r, s).unwrap();
                (r, TypeExpr::Int)
            }
            "tex_procedural" if evals.len() >= 8 => {
                let mut iv = Vec::with_capacity(8);
                for i in 0..8 { iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_tex_procedural(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", r, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7]).unwrap();
                (r, TypeExpr::Int)
            }
            "mesh_add_tri_uv" if evals.len() >= 19 => {
                let id = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let mut f = Vec::with_capacity(15);
                for i in 1..16 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[16].0, &evals[16].1);
                let g = self.coerce_to_int(&evals[17].0, &evals[17].1);
                let b = self.coerce_to_int(&evals[18].0, &evals[18].1);
                writeln!(self.out, "  call void @lx_ligame_mesh_add_tri_uv(i64 {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", id, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_camera3d" if evals.len() >= 6 => {
                let mut v = Vec::with_capacity(6);
                for i in 0..6 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_set_camera3d(double {}, double {}, double {}, double {}, double {}, double {})", v[0], v[1], v[2], v[3], v[4], v[5]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_camera3d_roll" if evals.len() >= 7 => {
                let mut v = Vec::with_capacity(7);
                for i in 0..7 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_set_camera3d_roll(double {}, double {}, double {}, double {}, double {}, double {}, double {})", v[0], v[1], v[2], v[3], v[4], v[5], v[6]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "look_at3d" | "camera_move" if evals.len() >= 3 => {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let c = self.coerce_to_float(&evals[2].0, &evals[2].1);
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {}, double {})", func, a, b, c).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "camera_rotate" | "set_clip_planes" if evals.len() >= 2 => {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_float(&evals[1].0, &evals[1].1);
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {})", func, a, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_fov" if !evals.is_empty() => {
                let f = self.coerce_to_float(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_ligame_set_fov(double {})", f).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_backface_cull" | "set_wireframe" if !evals.is_empty() => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(self.out, "  call void @lx_ligame_{}(i8 {})", func, b8).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_ambient_light" if evals.len() >= 4 => {
                let intensity = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let r = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let g = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let b = self.coerce_to_int(&evals[3].0, &evals[3].1);
                writeln!(self.out, "  call void @lx_ligame_set_ambient_light(double {}, i64 {}, i64 {}, i64 {})", intensity, r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_light_dir" if evals.len() >= 7 => {
                let dx = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let dy = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let dz = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let g = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let b = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let intensity = self.coerce_to_float(&evals[6].0, &evals[6].1);
                writeln!(self.out, "  call void @lx_ligame_set_light_dir(double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, double {})", dx, dy, dz, r, g, b, intensity).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "add_point_light" if evals.len() >= 8 => {
                let x = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let z = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let rad = self.coerce_to_float(&evals[3].0, &evals[3].1);
                let r = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let g = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let b = self.coerce_to_int(&evals[6].0, &evals[6].1);
                let intensity = self.coerce_to_float(&evals[7].0, &evals[7].1);
                writeln!(self.out, "  call void @lx_ligame_add_point_light(double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, double {})", x, y, z, rad, r, g, b, intensity).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_fog" if evals.len() >= 6 => {
                let b1 = self.coerce_to_i1(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                let s = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let e = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let g = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let b = self.coerce_to_int(&evals[5].0, &evals[5].1);
                writeln!(self.out, "  call void @lx_ligame_set_fog(i8 {}, double {}, double {}, i64 {}, i64 {}, i64 {})", b8, s, e, r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_sky_gradient" if evals.len() >= 6 => {
                let mut iv = Vec::with_capacity(6);
                for i in 0..6 { iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_set_sky_gradient(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", iv[0], iv[1], iv[2], iv[3], iv[4], iv[5]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "cube3d" | "cube_wire3d" if evals.len() >= 10 => {
                let mut v = Vec::with_capacity(10);
                for i in 0..7 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 7..10 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", func, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "box3d" if evals.len() >= 12 => {
                let mut v = Vec::with_capacity(12);
                for i in 0..9 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 9..12 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_box3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "plane3d" if evals.len() >= 8 => {
                let mut v = Vec::with_capacity(8);
                for i in 0..5 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 5..8 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_plane3d(double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "floor_checker3d" if evals.len() >= 11 => {
                let mut f = Vec::with_capacity(4);
                for i in 0..4 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let mut iv = Vec::with_capacity(7);
                for i in 4..11 { iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_floor_checker3d(double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})", f[0], f[1], f[2], f[3], iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "sphere3d" | "grid3d" if evals.len() >= 8 => {
                let mut v = Vec::with_capacity(8);
                for i in 0..4 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 4..8 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, i64 {})", func, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "cylinder3d" | "cone3d" if evals.len() >= 9 => {
                let mut v = Vec::with_capacity(9);
                for i in 0..5 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 5..9 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, i64 {})", func, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "pyramid3d" if evals.len() >= 9 => {
                let mut v = Vec::with_capacity(9);
                for i in 0..6 { v.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                for i in 6..9 { v.push(self.coerce_to_int(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_pyramid3d(double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "torus3d" if evals.len() >= 13 => {
                let mut f1 = Vec::with_capacity(5);
                for i in 0..5 { f1.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let su = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let sv = self.coerce_to_int(&evals[6].0, &evals[6].1);
                let rx = self.coerce_to_float(&evals[7].0, &evals[7].1);
                let ry = self.coerce_to_float(&evals[8].0, &evals[8].1);
                let rz = self.coerce_to_float(&evals[9].0, &evals[9].1);
                let r = self.coerce_to_int(&evals[10].0, &evals[10].1);
                let g = self.coerce_to_int(&evals[11].0, &evals[11].1);
                let b = self.coerce_to_int(&evals[12].0, &evals[12].1);
                writeln!(self.out, "  call void @lx_ligame_torus3d(double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", f1[0], f1[1], f1[2], f1[3], f1[4], su, sv, rx, ry, rz, r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "terrain3d" if evals.len() >= 10 => {
                let mut f1 = Vec::with_capacity(5);
                for i in 0..5 { f1.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let segs = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let hs = self.coerce_to_float(&evals[6].0, &evals[6].1);
                let r = self.coerce_to_int(&evals[7].0, &evals[7].1);
                let g = self.coerce_to_int(&evals[8].0, &evals[8].1);
                let b = self.coerce_to_int(&evals[9].0, &evals[9].1);
                writeln!(self.out, "  call void @lx_ligame_terrain3d(double {}, double {}, double {}, double {}, double {}, i64 {}, double {}, i64 {}, i64 {}, i64 {})", f1[0], f1[1], f1[2], f1[3], f1[4], segs, hs, r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "line3d" if evals.len() >= 9 => {
                let mut f = Vec::with_capacity(6);
                for i in 0..6 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[6].0, &evals[6].1);
                let g = self.coerce_to_int(&evals[7].0, &evals[7].1);
                let b = self.coerce_to_int(&evals[8].0, &evals[8].1);
                writeln!(self.out, "  call void @lx_ligame_line3d(double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", f[0], f[1], f[2], f[3], f[4], f[5], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "triangle3d" if evals.len() >= 12 => {
                let mut f = Vec::with_capacity(9);
                for i in 0..9 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[9].0, &evals[9].1);
                let g = self.coerce_to_int(&evals[10].0, &evals[10].1);
                let b = self.coerce_to_int(&evals[11].0, &evals[11].1);
                writeln!(self.out, "  call void @lx_ligame_triangle3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "quad3d" if evals.len() >= 15 => {
                let mut f = Vec::with_capacity(12);
                for i in 0..12 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[12].0, &evals[12].1);
                let g = self.coerce_to_int(&evals[13].0, &evals[13].1);
                let b = self.coerce_to_int(&evals[14].0, &evals[14].1);
                writeln!(self.out, "  call void @lx_ligame_quad3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "axes3d" if evals.len() >= 4 => {
                let mut f = Vec::with_capacity(4);
                for i in 0..4 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_axes3d(double {}, double {}, double {}, double {})", f[0], f[1], f[2], f[3]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "billboard3d" | "particle3d" if evals.len() >= 7 => {
                let mut f = Vec::with_capacity(4);
                for i in 0..4 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let g = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let b = self.coerce_to_int(&evals[6].0, &evals[6].1);
                writeln!(self.out, "  call void @lx_ligame_{}(double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", func, f[0], f[1], f[2], f[3], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "mesh_new" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_mesh_new()", r).unwrap();
                (r, TypeExpr::Int)
            }
            "mesh_clear" if !evals.is_empty() => {
                let id = self.coerce_to_int(&evals[0].0, &evals[0].1);
                writeln!(self.out, "  call void @lx_ligame_mesh_clear(i64 {})", id).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "mesh_add_tri" if evals.len() >= 13 => {
                let id = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let mut f = Vec::with_capacity(9);
                for i in 1..10 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.coerce_to_int(&evals[10].0, &evals[10].1);
                let g = self.coerce_to_int(&evals[11].0, &evals[11].1);
                let b = self.coerce_to_int(&evals[12].0, &evals[12].1);
                writeln!(self.out, "  call void @lx_ligame_mesh_add_tri(i64 {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})", id, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], r, g, b).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "mesh_draw" if evals.len() >= 10 => {
                let id = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let mut f = Vec::with_capacity(9);
                for i in 1..10 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_mesh_draw(i64 {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {})", id, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "dist3d" if evals.len() >= 6 => {
                let mut f = Vec::with_capacity(6);
                for i in 0..6 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ligame_dist3d(double {}, double {}, double {}, double {}, double {}, double {})", r, f[0], f[1], f[2], f[3], f[4], f[5]).unwrap();
                (r, TypeExpr::Float)
            }
            "collide_aabb3d" if evals.len() >= 12 => {
                let mut f = Vec::with_capacity(12);
                for i in 0..12 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_collide_aabb3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {})", b8, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11]).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "collide_sphere3d" if evals.len() >= 8 => {
                let mut f = Vec::with_capacity(8);
                for i in 0..8 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_collide_sphere3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {})", b8, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "ray_sphere_hit" if evals.len() >= 10 => {
                let mut f = Vec::with_capacity(10);
                for i in 0..10 { f.push(self.coerce_to_float(&evals[i].0, &evals[i].1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ligame_ray_sphere_hit(double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {}, double {})", r, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9]).unwrap();
                (r, TypeExpr::Float)
            }
            "project_x3d" | "project_y3d" if evals.len() >= 3 => {
                let x = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let z = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_{}(double {}, double {}, double {})", r, func, x, y, z).unwrap();
                (r, TypeExpr::Int)
            }
            "save_frame" | "key_down" | "key_pressed" | "key_released" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_{}(ptr {})", b8, func, s).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "mouse_down" => {
                let btn = if let Some((br, bt)) = evals.first() {
                    self.coerce_to_str(br, bt)
                } else {
                    self.emit_expr(&Expr::StrLit("LEFT".into(), crate::token::Span::new(1, 1)), env, class_name).0
                };
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ligame_mouse_down(ptr {})", b8, btn).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "mock_key" if evals.len() >= 2 => {
                let k = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b1 = self.coerce_to_i1(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = zext i1 {} to i8", b8, b1).unwrap();
                writeln!(self.out, "  call void @lx_ligame_mock_key(ptr {}, i8 {})", k, b8).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "collide_rect" if evals.len() >= 8 => {
                let mut iv = Vec::with_capacity(8);
                for i in 0..8 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                let b8 = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call i8 @lx_ligame_collide_rect(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    b8, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7]
                )
                .unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "collide_point_rect" if evals.len() >= 6 => {
                let mut iv = Vec::with_capacity(6);
                for i in 0..6 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                let b8 = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call i8 @lx_ligame_collide_point_rect(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    b8, iv[0], iv[1], iv[2], iv[3], iv[4], iv[5]
                )
                .unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "collide_circle" if evals.len() >= 6 => {
                let mut fv = Vec::with_capacity(6);
                for i in 0..6 {
                    fv.push(self.coerce_to_float(&evals[i].0, &evals[i].1));
                }
                let b8 = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = call i8 @lx_ligame_collide_circle(double {}, double {}, double {}, double {}, double {}, double {})",
                    b8, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5]
                )
                .unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "fps" | "delta" | "time_elapsed" | "camera_x" | "camera_y" | "camera_z"
            | "camera_yaw" | "camera_pitch" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ligame_{}()", r, func).unwrap();
                (r, TypeExpr::Float)
            }
            "frame_count" | "width" | "height" | "mouse_x" | "mouse_y"
            | "mouse_dx" | "mouse_dy" | "mouse_wheel" | "triangle_count" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ligame_{}()", r, func).unwrap();
                (r, TypeExpr::Int)
            }
            _ => ("0".to_string(), TypeExpr::Void),
        }
    }

    fn emit_crypto_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        if let Some(a) = args.first() {
            let (sr, st) = self.emit_expr(a, env, class_name);
            let s = self.coerce_to_str(&sr, &st);
            let r = self.next_reg();
            match func {
                "sha256" | "b64_encode" | "b64_decode" | "hex_encode" => {
                    writeln!(self.out, "  {} = call ptr @lx_crypto_{}(ptr {})", r, func, s).unwrap();
                    return (r, TypeExpr::Str);
                }
                _ => {}
            }
        }
        ("null".to_string(), TypeExpr::Str)
    }

    fn emit_path_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "join" if evals.len() >= 2 => {
                let a = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_path_join(ptr {}, ptr {})", r, a, b).unwrap();
                (r, TypeExpr::Str)
            }
            "basename" | "dirname" | "ext" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_path_{}(ptr {})", r, func, p).unwrap();
                (r, TypeExpr::Str)
            }
            _ => ("null".to_string(), TypeExpr::Str),
        }
    }

    fn emit_tr_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "upper" | "lower" | "title" | "fold" | "slug" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_tr_{}(ptr {})", r, func, s).unwrap();
                (r, TypeExpr::Str)
            }
            "compare" if evals.len() >= 2 => {
                let a = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_tr_compare(ptr {}, ptr {})", r, a, b).unwrap();
                (r, TypeExpr::Int)
            }
            "is_vowel" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_tr_is_vowel(ptr {})", b8, s).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "count_vowels" | "word_count" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_tr_{}(ptr {})", r, func, s).unwrap();
                (r, TypeExpr::Int)
            }
            "number_to_words" if !evals.is_empty() => {
                let n = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_tr_number_to_words(i64 {})", r, n).unwrap();
                (r, TypeExpr::Str)
            }
            _ => ("null".to_string(), TypeExpr::Str),
        }
    }

    fn emit_vec_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "len3" | "lerp" | "clamp" | "smoothstep" if evals.len() >= 3 => {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let c = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_vec_{}(double {}, double {}, double {})", r, func, a, b, c).unwrap();
                (r, TypeExpr::Float)
            }
            "dist3" | "dot3" if evals.len() >= 6 => {
                let mut f = Vec::new();
                for e in evals.iter().take(6) { f.push(self.coerce_to_float(&e.0, &e.1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_vec_{}(double {}, double {}, double {}, double {}, double {}, double {})", r, func, f[0], f[1], f[2], f[3], f[4], f[5]).unwrap();
                (r, TypeExpr::Float)
            }
            "remap" if evals.len() >= 5 => {
                let mut f = Vec::new();
                for e in evals.iter().take(5) { f.push(self.coerce_to_float(&e.0, &e.1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_vec_remap(double {}, double {}, double {}, double {}, double {})", r, f[0], f[1], f[2], f[3], f[4]).unwrap();
                (r, TypeExpr::Float)
            }
            "deg" | "rad" if !evals.is_empty() => {
                let a = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_vec_{}(double {})", r, func, a).unwrap();
                (r, TypeExpr::Float)
            }
            "angle2d" if evals.len() >= 4 => {
                let mut f = Vec::new();
                for e in evals.iter().take(4) { f.push(self.coerce_to_float(&e.0, &e.1)); }
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_vec_angle2d(double {}, double {}, double {}, double {})", r, f[0], f[1], f[2], f[3]).unwrap();
                (r, TypeExpr::Float)
            }
            _ => ("0.0".to_string(), TypeExpr::Float),
        }
    }

    fn emit_color_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "rgb_hex" if evals.len() >= 3 => {
                let r0 = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let g0 = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let b0 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_color_rgb_hex(i64 {}, i64 {}, i64 {})", r, r0, g0, b0).unwrap();
                (r, TypeExpr::Str)
            }
            "hex_r" | "hex_g" | "hex_b" if !evals.is_empty() => {
                let s = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_color_{}(ptr {})", r, func, s).unwrap();
                (r, TypeExpr::Int)
            }
            "lerp_r" | "lerp_g" | "lerp_b" if evals.len() >= 3 => {
                let a = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let b = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let t = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_color_{}(i64 {}, i64 {}, double {})", r, func, a, b, t).unwrap();
                (r, TypeExpr::Int)
            }
            "hsl_r" | "hsl_g" | "hsl_b" if evals.len() >= 3 => {
                let h = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_float(&evals[1].0, &evals[1].1);
                let l = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_color_{}(double {}, double {}, double {})", r, func, h, s, l).unwrap();
                (r, TypeExpr::Int)
            }
            "luma" if evals.len() >= 3 => {
                let r0 = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let g0 = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let b0 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_color_luma(i64 {}, i64 {}, i64 {})", r, r0, g0, b0).unwrap();
                (r, TypeExpr::Float)
            }
            _ => ("0".to_string(), TypeExpr::Int),
        }
    }

    fn emit_timer_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "now_ms" | "now_us" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_timer_{}()", r, func).unwrap();
                (r, TypeExpr::Int)
            }
            "since_ms" if !evals.is_empty() => {
                let s = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_timer_since_ms(i64 {})", r, s).unwrap();
                (r, TypeExpr::Int)
            }
            "format_ms" if !evals.is_empty() => {
                let ms = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_timer_format_ms(i64 {})", r, ms).unwrap();
                (r, TypeExpr::Str)
            }
            "fps_from_ms" if !evals.is_empty() => {
                let ms = self.coerce_to_float(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_timer_fps_from_ms(double {})", r, ms).unwrap();
                (r, TypeExpr::Float)
            }
            _ => ("0".to_string(), TypeExpr::Int),
        }
    }

    fn emit_ffi_call(
        &mut self,
        func: &str,
        args: &[Expr],
        env: &[HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::new();
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        match func {
            "load" if !evals.is_empty() => {
                let p = self.coerce_to_str(&evals[0].0, &evals[0].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ffi_load(ptr {})", r, p).unwrap();
                (r, TypeExpr::Int)
            }
            "close" if !evals.is_empty() => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ffi_close(i64 {})", b8, h).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "has" if evals.len() >= 2 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_ffi_has(i64 {}, ptr {})", b8, h, s).unwrap();
                let b1 = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", b1, b8).unwrap();
                (b1, TypeExpr::Bool)
            }
            "call_i64_0" if evals.len() >= 2 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ffi_call_i64_0(i64 {}, ptr {})", r, h, s).unwrap();
                (r, TypeExpr::Int)
            }
            "call_i64_1" if evals.len() >= 3 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ffi_call_i64_1(i64 {}, ptr {}, i64 {})", r, h, s, a0).unwrap();
                (r, TypeExpr::Int)
            }
            "call_i64_2" if evals.len() >= 4 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let a1 = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ffi_call_i64_2(i64 {}, ptr {}, i64 {}, i64 {})", r, h, s, a0, a1).unwrap();
                (r, TypeExpr::Int)
            }
            "call_i64_3" if evals.len() >= 5 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let a1 = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let a2 = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_ffi_call_i64_3(i64 {}, ptr {}, i64 {}, i64 {}, i64 {})", r, h, s, a0, a1, a2).unwrap();
                (r, TypeExpr::Int)
            }
            "call_f64_0" if evals.len() >= 2 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ffi_call_f64_0(i64 {}, ptr {})", r, h, s).unwrap();
                (r, TypeExpr::Float)
            }
            "call_f64_1" if evals.len() >= 3 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ffi_call_f64_1(i64 {}, ptr {}, double {})", r, h, s, a0).unwrap();
                (r, TypeExpr::Float)
            }
            "call_f64_2" if evals.len() >= 4 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let a1 = self.coerce_to_float(&evals[3].0, &evals[3].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ffi_call_f64_2(i64 {}, ptr {}, double {}, double {})", r, h, s, a0, a1).unwrap();
                (r, TypeExpr::Float)
            }
            "call_f64_3" if evals.len() >= 5 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_float(&evals[2].0, &evals[2].1);
                let a1 = self.coerce_to_float(&evals[3].0, &evals[3].1);
                let a2 = self.coerce_to_float(&evals[4].0, &evals[4].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ffi_call_f64_3(i64 {}, ptr {}, double {}, double {}, double {})", r, h, s, a0, a1, a2).unwrap();
                (r, TypeExpr::Float)
            }
            "call_str_0" if evals.len() >= 2 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_ffi_call_str_0(i64 {}, ptr {})", r, h, s).unwrap();
                (r, TypeExpr::Str)
            }
            "call_str_1" if evals.len() >= 3 => {
                let h = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let s = self.coerce_to_str(&evals[1].0, &evals[1].1);
                let a0 = self.coerce_to_str(&evals[2].0, &evals[2].1);
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_ffi_call_str_1(i64 {}, ptr {}, ptr {})", r, h, s, a0).unwrap();
                (r, TypeExpr::Str)
            }
            _ => ("0".to_string(), TypeExpr::Int),
        }
    }

    fn emit_lai_call(
        &mut self,
        field: &str,
        args: &[Expr],
        env: &mut [HashMap<String, VarSlot>],
        class_name: Option<&str>,
    ) -> (String, TypeExpr) {
        let mut evals = Vec::with_capacity(args.len());
        for a in args {
            evals.push(self.emit_expr(a, env, class_name));
        }
        let cstr_of = |this: &mut Self, idx: usize| -> String {
            let s = this.coerce_to_str(&evals[idx].0, &evals[idx].1);
            let ptr = this.next_reg();
            writeln!(this.out, "  {} = call ptr @lx_c_str_data(ptr {})", ptr, s).unwrap();
            ptr
        };
        match field {
            "devices" => {
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_devices_cstr()", c).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "train" if evals.len() >= 2 => {
                let dp = cstr_of(self, 0);
                let op = cstr_of(self, 1);
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_train_cstr(ptr {}, ptr {})", c, dp, op).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "train_auto" if !evals.is_empty() => {
                let dp = cstr_of(self, 0);
                let def = self.emit_str_lit("model.lai");
                let def_c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_c_str_data(ptr {})", def_c, def).unwrap();
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_train_cstr(ptr {}, ptr {})", c, dp, def_c).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "inspect" if !evals.is_empty() => {
                let mp = cstr_of(self, 0);
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_inspect_cstr(ptr {})", c, mp).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "ask" if evals.len() >= 2 => {
                let mp = cstr_of(self, 0);
                let pr = cstr_of(self, 1);
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_ask_cstr(ptr {}, ptr {}, i32 0)", c, mp, pr).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "ask_deep" if evals.len() >= 3 => {
                let mp = cstr_of(self, 0);
                let pr = cstr_of(self, 1);
                let st64 = self.coerce_to_int(&evals[2].0, &evals[2].1);
                let st32 = self.next_reg();
                writeln!(self.out, "  {} = trunc i64 {} to i32", st32, st64).unwrap();
                let c = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_lai_ask_cstr(ptr {}, ptr {}, i32 {})", c, mp, pr, st32).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = call ptr @lx_str_from_cstr(ptr {})", r, c).unwrap();
                (r, TypeExpr::Str)
            }
            "test_ui" if !evals.is_empty() => {
                let mp = cstr_of(self, 0);
                writeln!(self.out, "  call i32 @lx_lai_test_ui(ptr {})", mp).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            _ => {
                let r = self.emit_str_lit("");
                (r, TypeExpr::Str)
            }
        }
    }
}
