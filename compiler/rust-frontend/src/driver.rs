use crate::ast::{Program, TypeExpr};
use crate::lexer::Lexer;
use crate::llvm_ir::LlvmEmitter;
use crate::parser::Parser;
use crate::sema::SemanticContext;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const RUNTIME_REV: &str = "20.1.0-lai";

fn compile_with_options(
    input_path: &Path,
    emit_shared: bool,
) -> Result<(String, bool, Program), String> {
    let file_label = input_path.to_string_lossy().to_string();
    let source = std::fs::read_to_string(input_path).map_err(|e| {
        format!(
            "  File \"{}\", line 0\nFileNotFoundError: could not read '{}': {}\nHint: Verify the file path and extension (.lx).",
            file_label,
            input_path.display(),
            e
        )
    })?;
    let tokens = Lexer::new(&source)
        .tokenize()
        .map_err(|err| err.with_file(&file_label).format(&source))?;
    let program = Parser::new(tokens)
        .parse_program()
        .map_err(|err| err.with_file(&file_label).format(&source))?;
    let sema = SemanticContext::analyze(&program, input_path)
        .map_err(|(err, err_src)| {
            let text = if err_src.is_empty() { &source } else { &err_src };
            err.format(text)
        })?;
    let is_gui = !emit_shared && sema.imported_modules.contains("ligame");
    let emitter = LlvmEmitter::new(&sema).with_shared(emit_shared);
    Ok((emitter.emit_program(&program), is_gui, program))
}

pub fn compile_to_llvm_ir(input_path: &Path) -> Result<(String, bool), String> {
    let (ir, is_gui, _) = compile_with_options(input_path, false)?;
    Ok((ir, is_gui))
}

fn c_abi_type(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Float => "double",
        TypeExpr::Bool => "uint8_t",
        TypeExpr::Void => "void",
        TypeExpr::Str => "const char*",
        _ => "int64_t",
    }
}

fn generate_c_header(prog: &Program, output_lib: &Path) -> Result<(), String> {
    let header_path = output_lib.with_extension("h");
    let stem = output_lib
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("LITYX_LIB")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect::<String>();
    let guard = format!("LITYX_EXPORT_{}_H", stem);

    let mut hdr = String::new();
    writeln!(hdr, "/* Auto-generated C ABI header by Lityx Compiler (lx) {} */", RUNTIME_REV).unwrap();
    writeln!(hdr, "#ifndef {}", guard).unwrap();
    writeln!(hdr, "#define {}", guard).unwrap();
    writeln!(hdr, "\n#include <stdint.h>\n").unwrap();
    writeln!(hdr, "#if defined(_WIN32) || defined(_WIN64)").unwrap();
    writeln!(hdr, "  #define LX_EXPORT_API __declspec(dllimport)").unwrap();
    writeln!(hdr, "  #define LX_EXPORT_CALL __cdecl").unwrap();
    writeln!(hdr, "#else").unwrap();
    writeln!(hdr, "  #define LX_EXPORT_API").unwrap();
    writeln!(hdr, "  #define LX_EXPORT_CALL").unwrap();
    writeln!(hdr, "#endif\n").unwrap();
    writeln!(hdr, "#ifdef __cplusplus\nextern \"C\" {{\n#endif\n").unwrap();
    writeln!(hdr, "/* Runtime lifecycle (from lityx_c_api.h) */").unwrap();
    writeln!(hdr, "LX_EXPORT_API int32_t     LX_EXPORT_CALL lx_c_init(void);").unwrap();
    writeln!(hdr, "LX_EXPORT_API void        LX_EXPORT_CALL lx_c_shutdown(void);").unwrap();
    writeln!(hdr, "LX_EXPORT_API const char* LX_EXPORT_CALL lx_c_version_str(void);\n").unwrap();
    for f in prog.functions.iter().filter(|f| f.exported) {
        let mut params = Vec::new();
        for p in &f.params {
            params.push(format!("{} {}", c_abi_type(&p.ty), p.name));
        }
        let plist = if params.is_empty() { "void".to_string() } else { params.join(", ") };
        writeln!(
            hdr,
            "LX_EXPORT_API {} LX_EXPORT_CALL {}({});",
            c_abi_type(&f.ret_ty),
            f.name,
            plist
        )
        .unwrap();
    }
    writeln!(hdr, "\n#ifdef __cplusplus\n}}\n#endif").unwrap();
    writeln!(hdr, "#endif /* {} */", guard).unwrap();
    std::fs::write(&header_path, hdr)
        .map_err(|e| format!("Failed writing C ABI header '{}': {}", header_path.display(), e))?;
    Ok(())
}

fn lityx_home_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        return PathBuf::from(home).join(".lityx");
    }
    std::env::temp_dir().join("lityx_home")
}

fn find_cpp_runtime_sources() -> Option<PathBuf> {
    let candidates = [
        std::env::var("LITYX_EXT_ROOT")
            .ok()
            .map(|r| PathBuf::from(r).join("compiler/cpp-runtime")),
        Some(PathBuf::from("compiler/cpp-runtime")),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("../compiler/cpp-runtime"))),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.join("src/lityx_gc.cpp").exists())
}

fn ensure_host_cpp_runtime() -> Result<Vec<PathBuf>, String> {
    if let Ok(explicit) = std::env::var("LITYX_RUNTIME_LIB") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Ok(vec![p]);
        }
    }

    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let cache_dir = lityx_home_dir().join("lib");
    let rev_file = cache_dir.join(".runtime_rev");
    let rev_ok = std::fs::read_to_string(&rev_file)
        .map(|s| s.trim() == RUNTIME_REV)
        .unwrap_or(false);
    let gc_obj = cache_dir.join(format!("lityx_gc.{}", obj_ext));
    let rt_obj = cache_dir.join(format!("lityx_runtime.{}", obj_ext));
    let std_obj = cache_dir.join(format!("lityx_stdlib.{}", obj_ext));
    let gl_obj = cache_dir.join(format!("lityx_gl_backend.{}", obj_ext));
    let capi_obj = cache_dir.join(format!("lityx_c_api.{}", obj_ext));
    let lai_obj = cache_dir.join(format!("lityx_lai.{}", obj_ext));
    if rev_ok && gc_obj.exists() && rt_obj.exists() && std_obj.exists() && gl_obj.exists() && capi_obj.exists() && lai_obj.exists() {
        return Ok(vec![gc_obj, rt_obj, std_obj, gl_obj, capi_obj, lai_obj]);
    }

    let cpp_dir = find_cpp_runtime_sources().ok_or_else(|| {
        "Lityx C++ runtime sources not found. Set LITYX_EXT_ROOT or LITYX_RUNTIME_LIB.".to_string()
    })?;
    let _ = std::fs::create_dir_all(&cache_dir);

    let compiler = ["clang++", "g++"]
        .into_iter()
        .find(|c| {
            Command::new(c)
                .arg("--version")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok()
        })
        .ok_or_else(|| "No C++ compiler (clang++ or g++) found in PATH.".to_string())?;

    let inc = cpp_dir.join("include");
    for (src_name, out_obj) in [
        ("src/lityx_gc.cpp", &gc_obj),
        ("src/lityx_runtime.cpp", &rt_obj),
        ("src/lityx_stdlib.cpp", &std_obj),
        ("src/lityx_gl_backend.cpp", &gl_obj),
        ("src/lityx_c_api.cpp", &capi_obj),
        ("src/lityx_lai.cpp", &lai_obj),
    ] {
        let mut cmd = Command::new(compiler);
        cmd.args(["-std=c++17", "-O3", "-funroll-loops", "-DNOMINMAX", "-DLITYX_BUILD_SHARED", "-DLITYX_SEPARATE_GL_BACKEND"]);
        if !cfg!(windows) {
            cmd.arg("-fPIC");
        }
        let out = cmd
            .arg("-c")
            .arg("-I")
            .arg(&inc)
            .arg(cpp_dir.join(src_name))
            .arg("-o")
            .arg(out_obj)
            .output()
            .map_err(|e| format!("Failed invoking {}: {}", compiler, e))?;
        if !out.status.success() {
            return Err(format!(
                "Failed compiling C++ GC runtime ({}): {}",
                src_name,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }
    let _ = std::fs::write(&rev_file, RUNTIME_REV);

    Ok(vec![gc_obj, rt_obj, std_obj, gl_obj, capi_obj, lai_obj])
}

fn append_platform_link_flags(cmd: &mut Command, linker: &str, is_gui: bool, emit_shared: bool) {
    if emit_shared {
        cmd.arg("-shared");
        if !cfg!(windows) {
            cmd.arg("-fPIC");
        }
    }
    if cfg!(windows) {
        let target = Command::new(linker)
            .arg("-dumpmachine")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).to_lowercase())
            .unwrap_or_default();
        if !target.contains("msvc") {
            cmd.args(["-static-libgcc", "-static-libstdc++"]);
        }
        cmd.args(["-lopengl32", "-lgdi32", "-luser32", "-lws2_32", "-lshell32", "-ladvapi32"]);
        if is_gui && !emit_shared {
            if target.contains("msvc") {
                cmd.arg("-Wl,/SUBSYSTEM:WINDOWS,/ENTRY:mainCRTStartup");
            } else {
                cmd.arg("-mwindows");
            }
        }
    } else {
        cmd.args(["-lm", "-ldl"]);
    }
}

pub fn build_native(
    input_path: &Path,
    output_bin: &Path,
    emit_llvm_only: bool,
    gui_override: Option<bool>,
) -> Result<(), String> {
    build_native_ex(input_path, output_bin, emit_llvm_only, false, gui_override)
}

pub fn build_native_ex(
    input_path: &Path,
    output_bin: &Path,
    emit_llvm_only: bool,
    emit_shared: bool,
    gui_override: Option<bool>,
) -> Result<(), String> {
    let (ir, auto_gui, program) = compile_with_options(input_path, emit_shared)?;
    let is_gui = if emit_shared { false } else { gui_override.unwrap_or(auto_gui) };
    if let Some(parent) = output_bin.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create output directory '{}': {}", parent.display(), e))?;
        }
    }
    let ll_path = if emit_llvm_only {
        output_bin.to_path_buf()
    } else {
        std::env::temp_dir().join(format!(
            "lityx_{}_{}.ll",
            input_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("out"),
            std::process::id()
        ))
    };

    std::fs::write(&ll_path, &ir)
        .map_err(|e| format!("Failed writing LLVM IR '{}': {}", ll_path.display(), e))?;

    if emit_llvm_only {
        return Ok(());
    }

    let rt_objs = ensure_host_cpp_runtime()?;
    let obj_path = ll_path.with_extension(if cfg!(windows) { "obj" } else { "o" });

    let mut llc_cmd = Command::new("llc");
    llc_cmd.args(["-filetype=obj", "-O2"]);
    if emit_shared && !cfg!(windows) {
        llc_cmd.arg("-relocation-model=pic");
    }
    let llc_res = llc_cmd
        .arg("-o")
        .arg(&obj_path)
        .arg(&ll_path)
        .output();

    let link_out = match llc_res {
        Ok(o) if o.status.success() => {
            let linker = ["clang++", "g++"]
                .into_iter()
                .find(|c| {
                    Command::new(c)
                        .arg("--version")
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status()
                        .is_ok()
                })
                .unwrap_or("clang++");
            let mut cmd = Command::new(linker);
            cmd.arg(&obj_path);
            for rt in &rt_objs {
                cmd.arg(rt);
            }
            append_platform_link_flags(&mut cmd, linker, is_gui, emit_shared);
            cmd.arg("-o").arg(output_bin);
            cmd.output()
        }
        _ => {
            let mut cmd = Command::new("clang++");
            cmd.args(["-O2", "-Wno-override-module"]);
            if emit_shared && !cfg!(windows) {
                cmd.arg("-fPIC");
            }
            cmd.args(["-x", "ir"])
                .arg(&ll_path)
                .args(["-x", "none"]);
            for rt in &rt_objs {
                cmd.arg(rt);
            }
            append_platform_link_flags(&mut cmd, "clang++", is_gui, emit_shared);
            cmd.arg("-o").arg(output_bin);
            cmd.output()
        }
    };

    let _ = std::fs::remove_file(&ll_path);
    let _ = std::fs::remove_file(&obj_path);

    let out = link_out.map_err(|e| {
        format!(
            "Failed to invoke LLVM (clang++/llc): {}. Install LLVM (clang++/llc) for 'lx build', or use 'lx run' for instant native execution.",
            e
        )
    })?;
    if !out.status.success() {
        return Err(format!(
            "LLVM link failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if emit_shared {
        generate_c_header(&program, output_bin)?;
    }
    Ok(())
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3u64);
    }
    h
}

fn compute_run_cache_key(input_path: &Path) -> Option<u64> {
    let source = std::fs::read(input_path).ok()?;
    let mut h: u64 = 0xcbf29ce484222325u64;
    h = fnv1a_update(h, RUNTIME_REV.as_bytes());
    h = fnv1a_update(h, b"|");
    let canon = std::fs::canonicalize(input_path).unwrap_or_else(|_| input_path.to_path_buf());
    h = fnv1a_update(h, canon.to_string_lossy().as_bytes());
    h = fnv1a_update(h, b"|");
    h = fnv1a_update(h, &source);
    // Include timestamps & sizes of sibling .lx files in the same directory so multi-file edits invalidate cache
    if let Some(parent) = canon.parent() {
        if let Ok(rd) = std::fs::read_dir(parent) {
            let mut entries: Vec<(String, u64, u128)> = Vec::new();
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("lx") {
                    if let Ok(meta) = ent.metadata() {
                        let mtime = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map(|d| d.as_nanos())
                            .unwrap_or(0);
                        entries.push((p.file_name().unwrap_or_default().to_string_lossy().to_string(), meta.len(), mtime));
                    }
                }
            }
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            for (name, len, mtime) in entries {
                h = fnv1a_update(h, name.as_bytes());
                h = fnv1a_update(h, &len.to_le_bytes());
                h = fnv1a_update(h, &mtime.to_le_bytes());
            }
        }
    }
    Some(h)
}

pub fn run_file(input_path: &Path) -> Result<i32, String> {
    let ext = if cfg!(windows) { "exe" } else { "bin" };
    let no_cache = std::env::var("LITYX_NO_CACHE").map(|v| v == "1").unwrap_or(false);
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("app");

    let (bin_path, is_cached) = if !no_cache {
        if let Some(hash) = compute_run_cache_key(input_path) {
            let cache_dir = lityx_home_dir().join("cache");
            let _ = std::fs::create_dir_all(&cache_dir);
            (cache_dir.join(format!("{}_{:016x}.{}", stem, hash, ext)), true)
        } else {
            (std::env::temp_dir().join(format!("lityx_run_{}_{}.{}", stem, std::process::id(), ext)), false)
        }
    } else {
        (std::env::temp_dir().join(format!("lityx_run_{}_{}.{}", stem, std::process::id(), ext)), false)
    };

    if !(is_cached && bin_path.exists()) {
        build_native(input_path, &bin_path, false, None)?;
    }

    let status = Command::new(&bin_path)
        .status()
        .map_err(|e| format!("Failed executing compiled binary: {}", e))?;
    if !is_cached {
        let _ = std::fs::remove_file(&bin_path);
    }
    Ok(status.code().unwrap_or(1))
}
