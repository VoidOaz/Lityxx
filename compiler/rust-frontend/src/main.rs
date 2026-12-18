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

fn print_usage() {
    eprintln!("Lityx Compiler (lx) v1.2.0-ligame3d-ultra — Rust Frontend + C++ GC Runtime + LLVM Backend");
    eprintln!("Usage:");
    eprintln!("  lx run <file.lx>                       Compile with LLVM & run native binary");
    eprintln!("  lx build <file.lx> [-o out]            Compile to native executable");
    eprintln!("  lx build <file.lx> --shared [-o lib]   Compile C-ABI shared library (.dll/.so/.dylib) + .h");
    eprintln!("  lx build <file.lx> --emit-llvm         Emit SSA LLVM IR (.ll)");
    eprintln!("  lx check <file.lx>                     Lex, parse, and type-check only");
    eprintln!("  lx tokens <file.lx>                    Dump lexer token stream");
    eprintln!("  lx ast <file.lx>                       Dump parsed AST");
    eprintln!("  lx version                             Print version info");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "version" | "--version" | "-v" => {
            println!("lityx (lx) 1.2.0-ligame3d-ultra [Rust Frontend + C++ Mark-Sweep GC + LiGame 3D Ultra + C ABI]");
        }
        "run" => {
            let Some(file) = args.get(2) else {
                eprintln!("Error: missing <file.lx> argument for 'lx run'");
                process::exit(1);
            };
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
