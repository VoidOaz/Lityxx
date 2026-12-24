mod ast;
mod driver;
mod lexer;
mod llvm_ir;
mod parser;
mod sema;
mod token;

use lexer::Lexer;
use parser::Parser;
use std::path::PathBuf;
use std::process;

#[cfg(windows)]
extern "system" {
    fn SetConsoleOutputCP(wCodePageID: u32) -> i32;
    fn SetConsoleCP(wCodePageID: u32) -> i32;
}

#[cfg(windows)]
fn enable_utf8_console() {
    unsafe {
        let _ = SetConsoleOutputCP(65001);
        let _ = SetConsoleCP(65001);
    }
}

#[cfg(not(windows))]
fn enable_utf8_console() {}

fn print_usage() {
    eprintln!("Lityx Compiler (lx) v20.0.0 — Rust Frontend + C++ GC/OpenGL 3.3 Runtime + Turkish UTF-8 + LLVM Backend");
    eprintln!("Usage:");
    eprintln!("  lx run <file.lx>                       Compile with LLVM & run native binary");
    eprintln!("  lx run test <model.lai>                Launch lightweight HTML/CSS LAI model test UI");
    eprintln!("  lx build <file.lx> [-o out]            Compile to native executable");
    eprintln!("  lx build <file.lx> --shared [-o lib]   Compile C-ABI shared library (.dll/.so/.dylib) + .h");
    eprintln!("  lx build <file.lx> --emit-llvm         Emit SSA LLVM IR (.ll)");
    eprintln!("  lx check <file.lx>                     Lex, parse, and type-check only");
    eprintln!("  lx tokens <file.lx>                    Dump lexer token stream");
    eprintln!("  lx ast <file.lx>                       Dump parsed AST");
    eprintln!("  lx version                             Print version info");
}

fn main() {
    enable_utf8_console();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "version" | "--version" | "-v" => {
            println!("lityx (lx) 20.0.0 [Rust Frontend + C++ Mark-Sweep GC + Turkish UTF-8 + LiGame 3D OpenGL 3.3 + C ABI]");
        }
        "run" => {
            let Some(file) = args.get(2) else {
                eprintln!("Error: missing <file.lx> argument for 'lx run'");
                process::exit(1);
            };
            if file == "test" {
                let Some(model_path) = args.get(3) else {
                    eprintln!("Error: missing <model.lai> argument for 'lx run test <model.lai>'");
                    process::exit(1);
                };
                let fast_name = if cfg!(windows) { "lx-fast.exe" } else { "lx-fast" };
                let mut candidates: Vec<PathBuf> = Vec::new();
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        candidates.push(dir.join(fast_name));
                    }
                }
                if let Ok(ext) = std::env::var("LITYX_EXT_ROOT") {
                    candidates.push(PathBuf::from(ext).join("bin").join(fast_name));
                }
                if let Some(bin) = candidates.into_iter().find(|p| p.exists()) {
                    let status = std::process::Command::new(bin)
                        .args(["run", "test", model_path])
                        .status();
                    match status {
                        Ok(s) => process::exit(s.code().unwrap_or(0)),
                        Err(e) => {
                            eprintln!("Lityx Error: failed launching LAI test server: {}", e);
                            process::exit(1);
                        }
                    }
                }
                eprintln!("Lityx Error: '{}' not found to launch LAI test UI for '{}'", fast_name, model_path);
                process::exit(1);
            }
            let mut target = PathBuf::from(file);
            if !target.exists() && target.extension().is_none() {
                let with_ext = target.with_extension("lx");
                if with_ext.exists() {
                    target = with_ext;
                }
            }
            match driver::run_file(&target) {
                Ok(code) => process::exit(code),
                Err(err) => {
                    eprintln!("Lityx Error: {}", err);
                    process::exit(1);
                }
            }
        }
        "build" => {
            let Some(file) = args.get(2) else {
                eprintln!("Error: missing <file.lx> argument for 'lx build'");
                process::exit(1);
            };
            let input = PathBuf::from(file);
            let emit_llvm = args.iter().any(|a| a == "--emit-llvm");
            let emit_shared = args.iter().any(|a| a == "--shared");
            let gui_override = if args.iter().any(|a| a == "--gui") {
                Some(true)
            } else if args.iter().any(|a| a == "--console") {
                Some(false)
            } else {
                None
            };
            let out_arg = args
                .windows(2)
                .find(|w| w[0] == "-o")
                .map(|w| PathBuf::from(&w[1]));
            let mut output = out_arg.unwrap_or_else(|| {
                if emit_llvm {
                    input.with_extension("ll")
                } else if emit_shared {
                    if cfg!(windows) {
                        input.with_extension("dll")
                    } else if cfg!(target_os = "macos") {
                        input.with_extension("dylib")
                    } else {
                        input.with_extension("so")
                    }
                } else if cfg!(windows) {
                    input.with_extension("exe")
                } else {
                    input.with_extension("")
                }
            });
            if cfg!(windows) && !emit_llvm && !emit_shared {
                let has_exe = output.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("exe")).unwrap_or(false);
                if !has_exe {
                    output.set_extension("exe");
                }
            }
            if let Err(err) = driver::build_native_ex(&input, &output, emit_llvm, emit_shared, gui_override) {
                eprintln!("Lityx Error: {}", err);
                process::exit(1);
            }
            if emit_shared {
                println!("Built {} (and {})", output.display(), output.with_extension("h").display());
            } else {
                println!("Built {}", output.display());
            }
        }
        "check" => {
            let Some(file) = args.get(2) else {
                eprintln!("Error: missing <file.lx> argument for 'lx check'");
                process::exit(1);
            };
            if let Err(err) = driver::compile_to_llvm_ir(&PathBuf::from(file)) {
                eprintln!("Lityx Error: {}", err);
                process::exit(1);
            }
            println!("OK: {}", file);
        }
        "tokens" => {
            let Some(file) = args.get(2) else {
                process::exit(1);
            };
            let src = std::fs::read_to_string(file).expect("read file");
            match Lexer::new(&src).tokenize() {
                Ok(toks) => {
                    for t in toks {
                        println!("{:?}", t);
                    }
                }
                Err(e) => {
                    eprintln!("{}", e.with_file(file).format(&src));
                    process::exit(1);
                }
            }
        }
        "ast" => {
            let Some(file) = args.get(2) else {
                process::exit(1);
            };
            let src = std::fs::read_to_string(file).expect("read file");
            let toks = match Lexer::new(&src).tokenize() {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{}", e.with_file(file).format(&src));
                    process::exit(1);
                }
            };
            match Parser::new(toks).parse_program() {
                Ok(prog) => println!("{:#?}", prog),
                Err(e) => {
                    eprintln!("{}", e.with_file(file).format(&src));
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown command '{}'", other);
            print_usage();
            process::exit(1);
        }
    }
}
