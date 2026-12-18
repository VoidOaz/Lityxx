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
        }
    }

    fn next_reg(&mut self) -> String {
        self.reg_counter += 1;
        format!("%r{}", self.reg_counter)
    }

    fn next_label(&mut self, prefix: &str) -> String {
        self.label_counter += 1;
        format!("{}_{}", prefix, self.label_counter)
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
        writeln!(body, "declare i8 @lx_str_eq(ptr, ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_upper(ptr)").unwrap();
        writeln!(body, "declare ptr @lx_str_lower(ptr)").unwrap();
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
        // ligame 2D engine
        writeln!(body, "declare i8 @lx_ligame_init(ptr, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_headless(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_title(ptr)").unwrap();
        writeln!(body, "declare void @lx_ligame_set_cursor(i8)").unwrap();
        writeln!(body, "declare void @lx_ligame_limit_fps(i64)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_is_open()").unwrap();
        writeln!(body, "declare void @lx_ligame_clear(i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_pixel(i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rect(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_rect_outline(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_circle(i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_line(i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_text(i64, i64, ptr, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_text_scaled(i64, i64, ptr, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_begin_3d()").unwrap();
        writeln!(body, "declare void @lx_ligame_set_camera3d(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare void @lx_ligame_cube3d(double, double, double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_plane3d(double, double, double, double, double, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_sphere3d(double, double, double, double, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare void @lx_ligame_present()").unwrap();
        writeln!(body, "declare void @lx_ligame_close()").unwrap();
        writeln!(body, "declare i8 @lx_ligame_save_frame(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_key_down(ptr)").unwrap();
        writeln!(body, "declare void @lx_ligame_mock_key(ptr, i8)").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_x()").unwrap();
        writeln!(body, "declare i64 @lx_ligame_mouse_y()").unwrap();
        writeln!(body, "declare i8 @lx_ligame_mouse_down(ptr)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_rect(i64, i64, i64, i64, i64, i64, i64, i64)").unwrap();
        writeln!(body, "declare i8 @lx_ligame_collide_circle(double, double, double, double, double, double)").unwrap();
        writeln!(body, "declare double @lx_ligame_fps()").unwrap();
        writeln!(body, "declare double @lx_ligame_delta()").unwrap();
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
        // sys
        writeln!(body, "declare i64 @lx_clock_ms()").unwrap();
        writeln!(body, "declare void @lx_sys_sleep(i64)").unwrap();
        writeln!(body, "declare void @lx_exit(i64)").unwrap();
        writeln!(body, "declare void @lx_assert(i8, ptr)").unwrap();
        writeln!(body).unwrap();

        for imp in &self.sema.imported_programs {
            for f in &imp.functions {
                self.emit_function(f, None);
            }
            for c in &imp.classes {
                for m in &c.methods {
                    self.emit_function(m, Some(&c.name));
                }
            }
        }
        for f in &prog.functions {
            self.emit_function(f, None);
        }
        for c in &prog.classes {
            for m in &c.methods {
                self.emit_function(m, Some(&c.name));
            }
        }

        self.emit_entrypoint(prog);
        format!("{}\n{}\n{}", body, self.globals, self.out)
    }

    fn emit_entrypoint(&mut self, prog: &Program) {
        self.reg_counter = 0;
        self.block_terminated = false;
        writeln!(self.out, "define i32 @main() {{").unwrap();
        writeln!(self.out, "entry:").unwrap();
        writeln!(self.out, "  call void @lx_rt_init()").unwrap();

        let mut env: Vec<HashMap<String, VarSlot>> = vec![HashMap::new()];
        let mut root_count = 0usize;

        for imp in &self.sema.imported_programs {
            for s in &imp.top_stmts {
                if !self.block_terminated {
                    self.emit_stmt(s, &mut env, &mut root_count, None, None);
                }
            }
        }
        for s in &prog.top_stmts {
            if !self.block_terminated {
                self.emit_stmt(s, &mut env, &mut root_count, None, None);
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
            self.emit_stmt(s, &mut env, &mut root_count, class_name, None);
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
    ) {
        env.push(HashMap::new());
        for s in stmts {
            if self.block_terminated {
                break;
            }
            self.emit_stmt(s, env, root_count, class_name, loop_labels);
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
                let effective_ty = if *ty == TypeExpr::Auto { val_ty.clone() } else { ty.clone() };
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
                if let Some(expr) = value {
                    let (vreg, vty) = self.emit_expr(expr, env, class_name);
                    if *root_count > 0 {
                        writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                            .unwrap();
                    }
                    writeln!(self.out, "  ret {} {}", Self::llvm_ty(&vty), vreg).unwrap();
                } else {
                    if *root_count > 0 {
                        writeln!(self.out, "  call void @lx_gc_pop_roots(i64 {})", *root_count)
                            .unwrap();
                    }
                    writeln!(self.out, "  ret void").unwrap();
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

                writeln!(self.out, "{}:", then_lbl).unwrap();
                self.block_terminated = false;
                self.emit_block_stmts(then_branch, env, root_count, class_name, loop_labels);
                let then_terminated = self.block_terminated;
                if !then_terminated {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                }

                let mut else_terminated = false;
                if let Some(eb) = else_branch {
                    writeln!(self.out, "{}:", else_lbl).unwrap();
                    self.block_terminated = false;
                    self.emit_block_stmts(eb, env, root_count, class_name, loop_labels);
                    else_terminated = self.block_terminated;
                    if !else_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    }
                }

                if !(else_branch.is_some() && then_terminated && else_terminated) {
                    writeln!(self.out, "{}:", end_lbl).unwrap();
                    self.block_terminated = false;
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
                    let (pat_reg, _) = self.emit_expr(&c.pattern, env, class_name);
                    let case_lbl = self.next_label("match_case");
                    let next_lbl = self.next_label("match_next");
                    let cmp = self.next_reg();
                    if subj_ty == TypeExpr::Str {
                        let eq = self.next_reg();
                        writeln!(
                            self.out,
                            "  {} = call i8 @lx_str_eq(ptr {}, ptr {})",
                            eq, subj_reg, pat_reg
                        )
                        .unwrap();
                        writeln!(self.out, "  {} = icmp ne i8 {}, 0", cmp, eq).unwrap();
                    } else {
                        writeln!(
                            self.out,
                            "  {} = icmp eq {} {}, {}",
                            cmp,
                            Self::llvm_ty(&subj_ty),
                            subj_reg,
                            pat_reg
                        )
                        .unwrap();
                    }
                    writeln!(
                        self.out,
                        "  br i1 {}, label %{}, label %{}",
                        cmp, case_lbl, next_lbl
                    )
                    .unwrap();

                    writeln!(self.out, "{}:", case_lbl).unwrap();
                    self.block_terminated = false;
                    self.emit_block_stmts(&c.body, env, root_count, class_name, loop_labels);
                    if !self.block_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                        any_falls_through = true;
                    }

                    writeln!(self.out, "{}:", next_lbl).unwrap();
                    self.block_terminated = false;
                }

                if let Some(db) = default_body {
                    self.emit_block_stmts(db, env, root_count, class_name, loop_labels);
                    if !self.block_terminated {
                        writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                        any_falls_through = true;
                    }
                } else {
                    writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                    any_falls_through = true;
                }

                if any_falls_through {
                    writeln!(self.out, "{}:", end_lbl).unwrap();
                    self.block_terminated = false;
                } else {
                    self.block_terminated = true;
                }
            }
            Stmt::While { cond, body, .. } => {
                let cond_lbl = self.next_label("while_cond");
                let body_lbl = self.next_label("while_body");
                let end_lbl = self.next_label("while_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", cond_lbl).unwrap();
                self.block_terminated = false;
                let (creg, cty) = self.emit_expr(cond, env, class_name);
                let ci1 = self.coerce_to_i1(&creg, &cty);
                writeln!(
                    self.out,
                    "  br i1 {}, label %{}, label %{}",
                    ci1, body_lbl, end_lbl
                )
                .unwrap();
                writeln!(self.out, "{}:", body_lbl).unwrap();
                self.block_terminated = false;
                self.emit_block_stmts(body, env, root_count, class_name, Some((&cond_lbl, &end_lbl)));
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                }
                writeln!(self.out, "{}:", end_lbl).unwrap();
                self.block_terminated = false;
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
                    self.emit_stmt(i, env, root_count, class_name, loop_labels);
                }
                let cond_lbl = self.next_label("for_cond");
                let body_lbl = self.next_label("for_body");
                let step_lbl = self.next_label("for_step");
                let end_lbl = self.next_label("for_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", cond_lbl).unwrap();
                self.block_terminated = false;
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
                writeln!(self.out, "{}:", body_lbl).unwrap();
                self.block_terminated = false;
                for s in body {
                    if self.block_terminated {
                        break;
                    }
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)));
                }
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                writeln!(self.out, "{}:", step_lbl).unwrap();
                self.block_terminated = false;
                if let Some(st) = step {
                    self.emit_stmt(st, env, root_count, class_name, loop_labels);
                }
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                }
                writeln!(self.out, "{}:", end_lbl).unwrap();
                self.block_terminated = false;
                env.pop();
            }
            Stmt::ForRange {
                var_name,
                start,
                end,
                body,
                ..
            } => {
                let (start_reg, _) = self.emit_expr(start, env, class_name);
                let (end_reg, _) = self.emit_expr(end, env, class_name);
                let var_slot = self.next_reg();
                writeln!(self.out, "  {} = alloca i64", var_slot).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", start_reg, var_slot).unwrap();
                let cond_lbl = self.next_label("range_cond");
                let body_lbl = self.next_label("range_body");
                let step_lbl = self.next_label("range_step");
                let end_lbl = self.next_label("range_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", cond_lbl).unwrap();
                self.block_terminated = false;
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
                writeln!(self.out, "{}:", body_lbl).unwrap();
                self.block_terminated = false;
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
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)));
                }
                env.pop();
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                writeln!(self.out, "{}:", step_lbl).unwrap();
                self.block_terminated = false;
                let cur2 = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur2, var_slot).unwrap();
                let next_v = self.next_reg();
                writeln!(self.out, "  {} = add i64 {}, 1", next_v, cur2).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", next_v, var_slot).unwrap();
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", end_lbl).unwrap();
                self.block_terminated = false;
            }
            Stmt::ForIn {
                var_name,
                iterable,
                body,
                ..
            } => {
                let (raw_col, col_ty) = self.emit_expr(iterable, env, class_name);
                let (arr_reg, elem_ty, is_dyn_iter) = match col_ty {
                    TypeExpr::Array(inner) => (raw_col, *inner, false),
                    TypeExpr::Map => {
                        let keys = self.next_reg();
                        writeln!(self.out, "  {} = call ptr @lx_map_keys(ptr {})", keys, raw_col).unwrap();
                        (keys, TypeExpr::Str, false)
                    }
                    TypeExpr::Dyn => (raw_col, TypeExpr::Dyn, true),
                    _ => (raw_col, TypeExpr::Int, false),
                };
                let len_reg = self.next_reg();
                if is_dyn_iter {
                    writeln!(self.out, "  {} = call i64 @lx_dyn_len(ptr {})", len_reg, arr_reg).unwrap();
                } else {
                    writeln!(self.out, "  {} = call i64 @lx_array_len(ptr {})", len_reg, arr_reg).unwrap();
                }
                let idx_slot = self.next_reg();
                writeln!(self.out, "  {} = alloca i64", idx_slot).unwrap();
                writeln!(self.out, "  store i64 0, ptr {}", idx_slot).unwrap();
                let cond_lbl = self.next_label("forin_cond");
                let body_lbl = self.next_label("forin_body");
                let step_lbl = self.next_label("forin_step");
                let end_lbl = self.next_label("forin_end");
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", cond_lbl).unwrap();
                self.block_terminated = false;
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
                writeln!(self.out, "{}:", body_lbl).unwrap();
                self.block_terminated = false;
                let var_slot = self.next_reg();
                let elty = Self::llvm_ty(&elem_ty);
                writeln!(self.out, "  {} = alloca {}", var_slot, elty).unwrap();
                if is_dyn_iter {
                    let elem_dyn = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call ptr @lx_dyn_index_int(ptr {}, i64 {})",
                        elem_dyn, arr_reg, cur_idx
                    )
                    .unwrap();
                    writeln!(self.out, "  store ptr {}, ptr {}", elem_dyn, var_slot).unwrap();
                } else {
                    let raw_elem = self.next_reg();
                    writeln!(
                        self.out,
                        "  {} = call i64 @lx_array_get(ptr {}, i64 {})",
                        raw_elem, arr_reg, cur_idx
                    )
                    .unwrap();
                    let converted = self.coerce_from_i64(&raw_elem, &elem_ty);
                    writeln!(self.out, "  store {} {}, ptr {}", elty, converted, var_slot).unwrap();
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
                    self.emit_stmt(s, env, root_count, class_name, Some((&step_lbl, &end_lbl)));
                }
                env.pop();
                if !self.block_terminated {
                    writeln!(self.out, "  br label %{}", step_lbl).unwrap();
                }
                writeln!(self.out, "{}:", step_lbl).unwrap();
                self.block_terminated = false;
                let cur_step_idx = self.next_reg();
                writeln!(self.out, "  {} = load i64, ptr {}", cur_step_idx, idx_slot).unwrap();
                let next_i = self.next_reg();
                writeln!(self.out, "  {} = add i64 {}, 1", next_i, cur_step_idx).unwrap();
                writeln!(self.out, "  store i64 {}, ptr {}", next_i, idx_slot).unwrap();
                writeln!(self.out, "  br label %{}", cond_lbl).unwrap();
                writeln!(self.out, "{}:", end_lbl).unwrap();
                self.block_terminated = false;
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
                self.emit_block_stmts(try_body, env, root_count, class_name, loop_labels);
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
            let r = self.next_reg();
            writeln!(
                self.out,
                "  {} = call ptr @lx_str_concat(ptr {}, ptr {})",
                r, cur, rhs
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
            let ins = match op {
                AssignOp::Add => "add i64",
                AssignOp::Sub => "sub i64",
                AssignOp::Mul => "mul i64",
                AssignOp::Div => "sdiv i64",
                AssignOp::Mod => "srem i64",
                AssignOp::Set => unreachable!(),
            };
            writeln!(self.out, "  {} = {} {}, {}", r, ins, cur, rhs).unwrap();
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
            _ if ty.is_gc_ptr() => {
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
                let b8 = self.next_reg();
                writeln!(self.out, "  {} = call i8 @lx_dyn_to_bool(ptr {})", b8, reg).unwrap();
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne i8 {}, 0", r, b8).unwrap();
                r
            }
            _ => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = icmp ne ptr {}, null", r, reg).unwrap();
                r
            }
        }
    }

    fn coerce_to_int(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Int => reg.to_string(),
            TypeExpr::Dyn => {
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
                let r = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_str_to_int(ptr {})", r, reg).unwrap();
                r
            }
            _ => "0".to_string(),
        }
    }

    fn coerce_to_float(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Float => reg.to_string(),
            TypeExpr::Dyn => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_dyn_to_double(ptr {})", r, reg).unwrap();
                r
            }
            TypeExpr::Str => {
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
            _ => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = sitofp i64 {} to double", r, reg).unwrap();
                r
            }
        }
    }

    fn coerce_to_dyn(&mut self, reg: &str, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Dyn => reg.to_string(),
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
            TypeExpr::Str | TypeExpr::Array(_) | TypeExpr::Map | TypeExpr::Named(_) => {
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
            return reg.to_string();
        }
        match to_ty {
            TypeExpr::Dyn => self.coerce_to_dyn(reg, from_ty),
            TypeExpr::Str => self.coerce_to_str(reg, from_ty),
            TypeExpr::Int => self.coerce_to_int(reg, from_ty),
            TypeExpr::Float => self.coerce_to_float(reg, from_ty),
            TypeExpr::Bool => self.coerce_to_i1(reg, from_ty),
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
                    if c.methods.contains_key("init") {
                        let mut arg_regs = vec![format!("ptr {}", inst)];
                        for a in args {
                            let (ar, at) = self.emit_expr(a, env, class_name);
                            arg_regs.push(format!("{} {}", Self::llvm_ty(&at), ar));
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
                            writeln!(self.out, "  {} = sub i64 0, {}", r, v).unwrap();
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
                writeln!(self.out, "{}:", then_lbl).unwrap();
                let (tr, tt) = self.emit_expr(then_expr, env, class_name);
                writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                writeln!(self.out, "{}:", else_lbl).unwrap();
                let (er, _) = self.emit_expr(else_expr, env, class_name);
                writeln!(self.out, "  br label %{}", end_lbl).unwrap();
                writeln!(self.out, "{}:", end_lbl).unwrap();
                let lty = Self::llvm_ty(&tt);
                let res = self.next_reg();
                writeln!(
                    self.out,
                    "  {} = phi {} [ {}, %{} ], [ {}, %{} ]",
                    res, lty, tr, then_lbl, er, else_lbl
                )
                .unwrap();
                (res, tt)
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
                if (*op == BinOp::Eq || *op == BinOp::Neq) && (lt == TypeExpr::Str || rt == TypeExpr::Str) {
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
                        "gc" => {
                            match field.as_str() {
                                "collect" => writeln!(self.out, "  call void @lx_gc_collect()").unwrap(),
                                "stats" => writeln!(self.out, "  call void @lx_gc_print_stats()").unwrap(),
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
            "choice" if !evals.is_empty() => {
                let elem_ty = match &evals[0].1 {
                    TypeExpr::Array(inner) => (**inner).clone(),
                    _ => TypeExpr::Int,
                };
                let raw = self.next_reg();
                writeln!(self.out, "  {} = call i64 @lx_random_choice(ptr {})", raw, evals[0].0).unwrap();
                (self.coerce_from_i64(&raw, &elem_ty), elem_ty)
            }
            "shuffle" if !evals.is_empty() => {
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
            "rect" | "rect_outline" | "line" if evals.len() >= 7 => {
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
            "circle" if evals.len() >= 6 => {
                let mut iv = Vec::with_capacity(6);
                for i in 0..6 {
                    iv.push(self.coerce_to_int(&evals[i].0, &evals[i].1));
                }
                writeln!(
                    self.out,
                    "  call void @lx_ligame_circle(i64 {}, i64 {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    iv[0], iv[1], iv[2], iv[3], iv[4], iv[5]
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
            "text_scaled" if evals.len() >= 7 => {
                let x = self.coerce_to_int(&evals[0].0, &evals[0].1);
                let y = self.coerce_to_int(&evals[1].0, &evals[1].1);
                let msg = self.coerce_to_str(&evals[2].0, &evals[2].1);
                let sc = self.coerce_to_int(&evals[3].0, &evals[3].1);
                let r = self.coerce_to_int(&evals[4].0, &evals[4].1);
                let g = self.coerce_to_int(&evals[5].0, &evals[5].1);
                let b = self.coerce_to_int(&evals[6].0, &evals[6].1);
                writeln!(
                    self.out,
                    "  call void @lx_ligame_text_scaled(i64 {}, i64 {}, ptr {}, i64 {}, i64 {}, i64 {}, i64 {})",
                    x, y, msg, sc, r, g, b
                )
                .unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "begin_3d" => {
                writeln!(self.out, "  call void @lx_ligame_begin_3d()").unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "set_camera3d" if evals.len() >= 6 => {
                let mut v=Vec::with_capacity(6);
                for i in 0..6 { v.push(self.coerce_to_float(&evals[i].0,&evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_set_camera3d(double {}, double {}, double {}, double {}, double {}, double {})", v[0],v[1],v[2],v[3],v[4],v[5]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "cube3d" if evals.len() >= 10 => {
                let mut v=Vec::with_capacity(10);
                for i in 0..7 { v.push(self.coerce_to_float(&evals[i].0,&evals[i].1)); }
                for i in 7..10 { v.push(self.coerce_to_int(&evals[i].0,&evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_cube3d(double {}, double {}, double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})",v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "plane3d" if evals.len() >= 8 => {
                let mut v=Vec::with_capacity(8);
                for i in 0..5 { v.push(self.coerce_to_float(&evals[i].0,&evals[i].1)); }
                for i in 5..8 { v.push(self.coerce_to_int(&evals[i].0,&evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_plane3d(double {}, double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {})",v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "sphere3d" if evals.len() >= 8 => {
                let mut v=Vec::with_capacity(8);
                for i in 0..4 { v.push(self.coerce_to_float(&evals[i].0,&evals[i].1)); }
                for i in 4..8 { v.push(self.coerce_to_int(&evals[i].0,&evals[i].1)); }
                writeln!(self.out, "  call void @lx_ligame_sphere3d(double {}, double {}, double {}, double {}, i64 {}, i64 {}, i64 {}, i64 {})",v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "present" | "close" => {
                writeln!(self.out, "  call void @lx_ligame_{}()", func).unwrap();
                ("0".to_string(), TypeExpr::Void)
            }
            "save_frame" | "key_down" if !evals.is_empty() => {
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
            "fps" | "delta" => {
                let r = self.next_reg();
                writeln!(self.out, "  {} = call double @lx_ligame_{}()", r, func).unwrap();
                (r, TypeExpr::Float)
            }
            "frame_count" | "width" | "height" | "mouse_x" | "mouse_y" => {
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
        ("0".to_string(), TypeExpr::Str)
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
            _ => ("0".to_string(), TypeExpr::Str),
        }
    }
}
