use crate::ast::*;
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::token::{find_closest_match, LxError, Span};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const STDLIB_MODULES: &[&str] = &[
    "math", "io", "gc", "str", "sys", "random", "time", "os", "json", "http", "ligame", "crypto",
    "path", "ffi", "tr", "vec", "color", "timer", "lai",
];

#[derive(Debug, Clone)]
pub struct ClassInfo {
    pub id: i64,
    pub fields: Vec<(String, TypeExpr)>,
    pub methods: HashMap<String, FnSig>,
}

#[derive(Debug, Clone)]
pub struct FnSig {
    pub params: Vec<TypeExpr>,
    pub ret_ty: TypeExpr,
}

pub struct SemanticContext {
    pub functions: HashMap<String, FnSig>,
    pub classes: HashMap<String, ClassInfo>,
    pub enums: HashMap<String, HashMap<String, i64>>,
    pub imported_modules: HashSet<String>,
    pub imported_programs: Vec<Program>,
}

pub fn validate_package_rule(prog: &Program, entry_path: &Path) -> Result<(), LxError> {
    let Some(stem) = entry_path.file_stem().and_then(|s| s.to_str()) else {
        return Ok(());
    };
    let file_label = entry_path.to_string_lossy().to_string();

    let Some(parts) = &prog.package else {
        return Err(LxError::new(
            "PackageError",
            format!(
                "missing required 'package {};' declaration at the top of '{}.lx'",
                stem, stem
            ),
            Span::new(1, 1),
            1,
            format!("Add 'package {};' at line 1 of this file.", stem),
        )
        .with_file(file_label));
    };

    let last = parts.last().map(|s| s.as_str()).unwrap_or("");
    if last != stem {
        let span = prog
            .package_last_span
            .or(prog.package_span)
            .unwrap_or_else(|| Span::new(1, 1));
        return Err(LxError::new(
            "PackageError",
            format!(
                "package '{}' does not match class file name '{}' (expected 'package {};' or 'package ...{};')",
                parts.join("."),
                stem,
                stem,
                stem
            ),
            span,
            last.chars().count().max(1),
            format!(
                "Change it to 'package {};' (or rename the file to '{}.lx').",
                stem, last
            ),
        )
        .with_file(file_label));
    }

    Ok(())
}

impl SemanticContext {
    pub fn analyze(prog: &Program, entry_path: &Path) -> Result<Self, (LxError, String)> {
        let entry_src = std::fs::read_to_string(entry_path).unwrap_or_default();
        if let Err(err) = validate_package_rule(prog, entry_path) {
            return Err((err, entry_src));
        }

        let mut ctx = Self {
            functions: HashMap::new(),
            classes: HashMap::new(),
            enums: HashMap::new(),
            imported_modules: HashSet::new(),
            imported_programs: Vec::new(),
        };

        let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
        let mut visited_files = HashSet::new();
        if let Ok(canon) = std::fs::canonicalize(entry_path) {
            visited_files.insert(canon.to_string_lossy().to_string());
        } else {
            visited_files.insert(entry_path.to_string_lossy().to_string());
        }
        ctx.load_imports(prog, base_dir, &mut visited_files)?;

        let mut next_class_id = 1_i64;
        let imported_programs = ctx.imported_programs.clone();
        for imported in &imported_programs {
            for e in &imported.enums {
                ctx.register_enum(e);
            }
            for cls in &imported.classes {
                ctx.register_class(cls, &mut next_class_id);
            }
            for func in &imported.functions {
                ctx.register_fn(func);
            }
        }
        for e in &prog.enums {
            ctx.register_enum(e);
        }
        for cls in &prog.classes {
            ctx.register_class(cls, &mut next_class_id);
        }
        for func in &prog.functions {
            ctx.register_fn(func);
        }

        let file_label = entry_path.to_string_lossy().to_string();
        let mut scopes: Vec<HashMap<String, TypeExpr>> = vec![HashMap::new()];
        let mut const_scopes: Vec<HashSet<String>> = vec![HashSet::new()];
        for imported in &imported_programs {
            for s in &imported.top_stmts {
                ctx.check_stmt(s, &mut scopes, &mut const_scopes, &TypeExpr::Void, None)
                    .map_err(|e| (e.with_file(&file_label), entry_src.clone()))?;
            }
        }
        for s in &prog.top_stmts {
            ctx.check_stmt(s, &mut scopes, &mut const_scopes, &TypeExpr::Void, None)
                .map_err(|e| (e.with_file(&file_label), entry_src.clone()))?;
        }
        for f in &prog.functions {
            ctx.check_fn(f, None)
                .map_err(|e| (e.with_file(&file_label), entry_src.clone()))?;
        }
        for c in &prog.classes {
            for m in &c.methods {
                ctx.check_fn(m, Some(&c.name))
                    .map_err(|e| (e.with_file(&file_label), entry_src.clone()))?;
            }
        }

        Ok(ctx)
    }

    fn load_imports(
        &mut self,
        prog: &Program,
        base_dir: &Path,
        visited: &mut HashSet<String>,
    ) -> Result<(), (LxError, String)> {
        for imp in &prog.imports {
            let joined = imp.path.join(".");
            if STDLIB_MODULES.contains(&joined.as_str()) {
                self.imported_modules.insert(joined);
                continue;
            }
            let rel_path = imp.path.join("/") + ".lx";
            let candidates = [
                base_dir.join(&rel_path),
                base_dir.parent().unwrap_or(base_dir).join(&rel_path),
                Path::new(&rel_path).to_path_buf(),
            ];
            if let Some(found) = candidates.iter().find(|p| p.exists()) {
                let key = std::fs::canonicalize(found)
                    .unwrap_or_else(|_| found.to_path_buf())
                    .to_string_lossy()
                    .to_string();
                if visited.insert(key) {
                    let src = std::fs::read_to_string(found).map_err(|e| {
                        (
                            LxError::new(
                                "ImportError",
                                format!("failed reading imported module '{}': {}", rel_path, e),
                                imp.span,
                                6,
                                "",
                            ),
                            String::new(),
                        )
                    })?;
                    let found_label = found.to_string_lossy().to_string();
                    let tokens = Lexer::new(&src)
                        .tokenize()
                        .map_err(|e| (e.with_file(&found_label), src.clone()))?;
                    let sub_prog = Parser::new(tokens)
                        .parse_program()
                        .map_err(|e| (e.with_file(&found_label), src.clone()))?;
                    validate_package_rule(&sub_prog, found)
                        .map_err(|e| (e.with_file(&found_label), src.clone()))?;
                    self.load_imports(&sub_prog, found.parent().unwrap_or(base_dir), visited)?;
                    self.imported_programs.push(sub_prog);
                }
            } else {
                self.imported_modules.insert(joined);
            }
        }
        Ok(())
    }

    fn register_enum(&mut self, e: &EnumDecl) {
        let mut map = HashMap::new();
        for (i, v) in e.variants.iter().enumerate() {
            map.insert(v.clone(), i as i64);
        }
        self.enums.insert(e.name.clone(), map);
    }

    fn register_class(&mut self, cls: &ClassDecl, next_id: &mut i64) {
        let mut methods = HashMap::new();
        for m in &cls.methods {
            methods.insert(
                m.name.clone(),
                FnSig {
                    params: m.params.iter().map(|p| p.ty.clone()).collect(),
                    ret_ty: m.ret_ty.clone(),
                },
            );
        }
        self.classes.insert(
            cls.name.clone(),
            ClassInfo {
                id: *next_id,
                fields: cls
                    .fields
                    .iter()
                    .map(|f| (f.name.clone(), f.ty.clone()))
                    .collect(),
                methods,
            },
        );
        *next_id += 1;
    }

    fn register_fn(&mut self, func: &FnDecl) {
        self.functions.insert(
            func.name.clone(),
            FnSig {
                params: func.params.iter().map(|p| p.ty.clone()).collect(),
                ret_ty: func.ret_ty.clone(),
            },
        );
    }

    fn check_fn(&self, func: &FnDecl, current_class: Option<&str>) -> Result<(), LxError> {
        let mut scopes = vec![HashMap::new()];
        let mut const_scopes = vec![HashSet::new()];
        for p in &func.params {
            scopes[0].insert(p.name.clone(), p.ty.clone());
        }
        for s in &func.body {
            self.check_stmt(s, &mut scopes, &mut const_scopes, &func.ret_ty, current_class)?;
        }
        Ok(())
    }

    fn is_const_var(name: &str, const_scopes: &[HashSet<String>]) -> bool {
        const_scopes.iter().rev().any(|s| s.contains(name))
    }

    fn check_stmt(
        &self,
        stmt: &Stmt,
        scopes: &mut Vec<HashMap<String, TypeExpr>>,
        const_scopes: &mut Vec<HashSet<String>>,
        ret_ty: &TypeExpr,
        current_class: Option<&str>,
    ) -> Result<(), LxError> {
        match stmt {
            Stmt::VarDecl { ty, name, is_const, init, .. } => {
                let resolved = if let Some(expr) = init {
                    let inferred = self.infer_expr(expr, scopes, current_class)?;
                    if *ty == TypeExpr::Auto {
                        inferred
                    } else {
                        ty.clone()
                    }
                } else {
                    ty.clone()
                };
                scopes.last_mut().unwrap().insert(name.clone(), resolved);
                if *is_const {
                    const_scopes.last_mut().unwrap().insert(name.clone());
                } else {
                    const_scopes.last_mut().unwrap().remove(name);
                }
            }
            Stmt::Assign { target, value, span, .. } => {
                if let Expr::Ident(name, _) = target {
                    if Self::is_const_var(name, const_scopes) {
                        return Err(LxError::new(
                            "ConstError",
                            format!("cannot reassign immutable constant '{}'", name),
                            *span,
                            name.chars().count().max(1),
                            format!("Declare '{}' with 'var' or a mutable type instead of 'const'.", name),
                        ));
                    }
                }
                self.infer_expr(target, scopes, current_class)?;
                self.infer_expr(value, scopes, current_class)?;
            }
            Stmt::Return { value, span } => {
                if let Some(expr) = value {
                    let _ = self.infer_expr(expr, scopes, current_class)?;
                } else if *ret_ty != TypeExpr::Void {
                    return Err(LxError::new(
                        "TypeError",
                        "non-void function must return a value",
                        *span,
                        6,
                        "Provide a return value matching the function signature.",
                    ));
                }
            }
            Stmt::TryCatch {
                try_body,
                err_name,
                catch_body,
                ..
            } => {
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                for s in try_body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                scopes.last_mut().unwrap().insert(err_name.clone(), TypeExpr::Str);
                for s in catch_body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
            }
            Stmt::Throw { value, .. } => {
                self.infer_expr(value, scopes, current_class)?;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.infer_expr(cond, scopes, current_class)?;
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                for s in then_branch {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
                if let Some(eb) = else_branch {
                    scopes.push(HashMap::new());
                    const_scopes.push(HashSet::new());
                    for s in eb {
                        self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                    }
                    scopes.pop();
                    const_scopes.pop();
                }
            }
            Stmt::Match {
                subject,
                cases,
                default_body,
                ..
            } => {
                self.infer_expr(subject, scopes, current_class)?;
                for c in cases {
                    self.infer_expr(&c.pattern, scopes, current_class)?;
                    scopes.push(HashMap::new());
                    const_scopes.push(HashSet::new());
                    for s in &c.body {
                        self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                    }
                    scopes.pop();
                    const_scopes.pop();
                }
                if let Some(db) = default_body {
                    scopes.push(HashMap::new());
                    const_scopes.push(HashSet::new());
                    for s in db {
                        self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                    }
                    scopes.pop();
                    const_scopes.pop();
                }
            }
            Stmt::While { cond, body, .. } => {
                self.infer_expr(cond, scopes, current_class)?;
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                for s in body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
                ..
            } => {
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                if let Some(i) = init {
                    self.check_stmt(i, scopes, const_scopes, ret_ty, current_class)?;
                }
                if let Some(c) = cond {
                    self.infer_expr(c, scopes, current_class)?;
                }
                if let Some(st) = step {
                    self.check_stmt(st, scopes, const_scopes, ret_ty, current_class)?;
                }
                for s in body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
            }
            Stmt::ForRange {
                var_name,
                start,
                end,
                body,
                ..
            } => {
                self.infer_expr(start, scopes, current_class)?;
                self.infer_expr(end, scopes, current_class)?;
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                scopes.last_mut().unwrap().insert(var_name.clone(), TypeExpr::Int);
                for s in body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
            }
            Stmt::ForIn {
                var_name,
                iterable,
                body,
                ..
            } => {
                let iter_ty = self.infer_expr(iterable, scopes, current_class)?;
                let elem_ty = match iter_ty {
                    TypeExpr::Array(inner) => *inner,
                    TypeExpr::Map => TypeExpr::Str,
                    TypeExpr::Dyn => TypeExpr::Dyn,
                    _ => TypeExpr::Int,
                };
                scopes.push(HashMap::new());
                const_scopes.push(HashSet::new());
                scopes.last_mut().unwrap().insert(var_name.clone(), elem_ty);
                for s in body {
                    self.check_stmt(s, scopes, const_scopes, ret_ty, current_class)?;
                }
                scopes.pop();
                const_scopes.pop();
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
            Stmt::ExprStmt { expr, .. } => {
                self.infer_expr(expr, scopes, current_class)?;
            }
        }
        Ok(())
    }

    pub fn infer_expr(
        &self,
        expr: &Expr,
        scopes: &[HashMap<String, TypeExpr>],
        current_class: Option<&str>,
    ) -> Result<TypeExpr, LxError> {
        match expr {
            Expr::IntLit(_, _) => Ok(TypeExpr::Int),
            Expr::FloatLit(_, _) => Ok(TypeExpr::Float),
            Expr::StrLit(_, _) => Ok(TypeExpr::Str),
            Expr::BoolLit(_, _) => Ok(TypeExpr::Bool),
            Expr::NullLit(_) => Ok(TypeExpr::Void),
            Expr::This(span) => match current_class {
                Some(name) => Ok(TypeExpr::Named(name.to_string())),
                None => Err(LxError::new(
                    "NameError",
                    "'this' can only be used inside a class method",
                    *span,
                    4,
                    "Move this code into a class method.",
                )),
            },
            Expr::Ident(name, span) => {
                for scope in scopes.iter().rev() {
                    if let Some(ty) = scope.get(name) {
                        return Ok(ty.clone());
                    }
                }
                if self.functions.contains_key(name) {
                    return Ok(TypeExpr::Void);
                }
                if self.enums.contains_key(name) {
                    return Ok(TypeExpr::Named(format!("__enum_{}", name)));
                }
                if STDLIB_MODULES.contains(&name.as_str()) {
                    if !self.imported_modules.contains(name) {
                        return Err(LxError::new(
                            "ImportError",
                            format!(
                                "module '{}' is used without 'import {};'",
                                name, name
                            ),
                            *span,
                            name.len().max(1),
                            format!("Add 'import {};' at the top of this file.", name),
                        ));
                    }
                    return Ok(TypeExpr::Named(format!("__mod_{}", name)));
                }
                let mut candidates: Vec<&str> = vec![
                    "print", "println", "len", "to_str", "to_int", "to_float", "assert",
                    "input",
                ];
                candidates.extend_from_slice(STDLIB_MODULES);
                for s in scopes {
                    for k in s.keys() {
                        candidates.push(k.as_str());
                    }
                }
                for k in self.functions.keys() {
                    candidates.push(k.as_str());
                }
                for k in self.enums.keys() {
                    candidates.push(k.as_str());
                }
                let hint = if let Some(closest) = find_closest_match(name, candidates) {
                    format!("Did you mean '{}'?", closest)
                } else {
                    format!("Make sure '{}' is declared before it is used.", name)
                };
                Err(LxError::new(
                    "NameError",
                    format!("name '{}' is not defined", name),
                    *span,
                    name.chars().count().max(1),
                    hint,
                ))
            }
            Expr::ArrayLit(items, _) => {
                if let Some(first) = items.first() {
                    let t = self.infer_expr(first, scopes, current_class)?;
                    Ok(TypeExpr::Array(Box::new(t)))
                } else {
                    Ok(TypeExpr::Array(Box::new(TypeExpr::Int)))
                }
            }
            Expr::MapLit(entries, _) => {
                for (k, v) in entries {
                    self.infer_expr(k, scopes, current_class)?;
                    self.infer_expr(v, scopes, current_class)?;
                }
                Ok(TypeExpr::Map)
            }
            Expr::Index { object, index, .. } => {
                let obj_ty = self.infer_expr(object, scopes, current_class)?;
                let _ = self.infer_expr(index, scopes, current_class)?;
                match obj_ty {
                    TypeExpr::Array(inner) => Ok(*inner),
                    TypeExpr::Map | TypeExpr::Dyn => Ok(TypeExpr::Dyn),
                    TypeExpr::Str => Ok(TypeExpr::Str),
                    _ => Ok(TypeExpr::Int),
                }
            }
            Expr::FieldAccess { object, field, .. } => {
                let obj_ty = self.infer_expr(object, scopes, current_class)?;
                match obj_ty {
                    TypeExpr::Named(ref e) if e.starts_with("__enum_") => Ok(TypeExpr::Int),
                    TypeExpr::Named(ref mod_name) if mod_name == "__mod_math" => {
                        match field.as_str() {
                            "PI" | "E" => Ok(TypeExpr::Float),
                            _ => Ok(TypeExpr::Void),
                        }
                    }
                    TypeExpr::Named(ref cname) => {
                        if let Some(cls) = self.classes.get(cname) {
                            if let Some((_, fty)) = cls.fields.iter().find(|(n, _)| n == field) {
                                return Ok(fty.clone());
                            }
                        }
                        Ok(TypeExpr::Int)
                    }
                    _ => Ok(TypeExpr::Int),
                }
            }
            Expr::New {
                class_name,
                args,
                span,
            } => {
                for a in args {
                    self.infer_expr(a, scopes, current_class)?;
                }
                if !self.classes.contains_key(class_name) {
                    let hint = if let Some(closest) = find_closest_match(
                        class_name,
                        self.classes.keys().map(|k| k.as_str()),
                    ) {
                        format!("Did you mean class '{}'?", closest)
                    } else {
                        "Ensure the class is defined before calling 'new'.".to_string()
                    };
                    return Err(LxError::new(
                        "TypeError",
                        format!("unknown class '{}'", class_name),
                        *span,
                        class_name.chars().count().max(1),
                        hint,
                    ));
                }
                Ok(TypeExpr::Named(class_name.clone()))
            }
            Expr::Call { callee, args, .. } => {
                for a in args {
                    self.infer_expr(a, scopes, current_class)?;
                }
                match callee.as_ref() {
                    Expr::Ident(name, span) => match name.as_str() {
                        "print" | "println" | "assert" => Ok(TypeExpr::Void),
                        "len" | "to_int" => Ok(TypeExpr::Int),
                        "to_float" => Ok(TypeExpr::Float),
                        "input" | "to_str" => Ok(TypeExpr::Str),
                        _ => {
                            if let Some(sig) = self.functions.get(name) {
                                Ok(sig.ret_ty.clone())
                            } else {
                                let mut cands: Vec<&str> = vec![
                                    "print", "println", "len", "to_str", "to_int", "to_float",
                                    "assert", "input",
                                ];
                                for k in self.functions.keys() {
                                    cands.push(k.as_str());
                                }
                                let hint = find_closest_match(name, cands)
                                    .map(|c| format!("Did you mean '{}'?", c))
                                    .unwrap_or_default();
                                Err(LxError::new(
                                    "NameError",
                                    format!("function '{}' is not defined", name),
                                    *span,
                                    name.chars().count().max(1),
                                    hint,
                                ))
                            }
                        }
                    },
                    Expr::FieldAccess { object, field, .. } => {
                        let obj_ty = self.infer_expr(object, scopes, current_class)?;
                        match obj_ty {
                            TypeExpr::Named(ref m) if m == "__mod_math" => match field.as_str() {
                                "pow" | "sqrt" | "hypot" | "sin" | "cos" | "tan" | "log"
                                | "exp" | "floor" | "ceil" | "round" | "rand" | "fabs"
                                | "fadd" | "fsub" | "fmul" | "fdiv" => Ok(TypeExpr::Float),
                                _ => Ok(TypeExpr::Int),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_random" => match field.as_str() {
                                "float" | "range" => Ok(TypeExpr::Float),
                                "bool" | "chance" => Ok(TypeExpr::Bool),
                                "uuid" => Ok(TypeExpr::Str),
                                "shuffle" => Ok(TypeExpr::Array(Box::new(TypeExpr::Int))),
                                "seed" => Ok(TypeExpr::Void),
                                _ => Ok(TypeExpr::Int),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_time" => match field.as_str() {
                                "iso" | "format" => Ok(TypeExpr::Str),
                                "sleep" => Ok(TypeExpr::Void),
                                _ => Ok(TypeExpr::Int),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_os" => match field.as_str() {
                                "name" | "arch" | "hostname" | "user" | "cwd" | "env"
                                | "read_file" | "exec" => Ok(TypeExpr::Str),
                                "cpu_count" | "memory_mb" | "pid" | "file_size"
                                | "exec_code" => Ok(TypeExpr::Int),
                                "set_env" | "write_file" | "append_file" | "exists"
                                | "is_dir" | "is_file" | "mkdir" | "remove" => Ok(TypeExpr::Bool),
                                "list_dir" => Ok(TypeExpr::Array(Box::new(TypeExpr::Str))),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_json" => match field.as_str() {
                                "parse" => Ok(TypeExpr::Dyn),
                                "stringify" | "pretty" => Ok(TypeExpr::Str),
                                "valid" => Ok(TypeExpr::Bool),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_http" => match field.as_str() {
                                "get" | "post" | "request" => Ok(TypeExpr::Map),
                                "download" | "serve_once" => Ok(TypeExpr::Bool),
                                "url_encode" | "url_decode" => Ok(TypeExpr::Str),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_ligame" => match field.as_str() {
                                "init" | "is_open" | "save_frame" | "key_down" | "key_pressed"
                                | "key_released" | "mouse_down" | "collide_rect"
                                | "collide_point_rect" | "collide_circle"
                                | "collide_aabb3d" | "collide_sphere3d" => Ok(TypeExpr::Bool),
                                "fps" | "delta" | "time_elapsed" | "camera_x" | "camera_y"
                                | "camera_z" | "camera_yaw" | "camera_pitch" | "dist3d"
                                | "ray_sphere_hit" => Ok(TypeExpr::Float),
                                "frame_count" | "width" | "height" | "mouse_x" | "mouse_y"
                                | "mouse_dx" | "mouse_dy" | "mouse_wheel" | "mesh_new"
                                | "project_x3d" | "project_y3d" | "triangle_count"
                                | "tex_new" | "tex_load_bmp" | "tex_procedural" => {
                                    Ok(TypeExpr::Int)
                                }
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_ffi" => match field.as_str() {
                                "load" | "call_i64_0" | "call_i64_1" | "call_i64_2"
                                | "call_i64_3" => Ok(TypeExpr::Int),
                                "call_f64_0" | "call_f64_1" | "call_f64_2"
                                | "call_f64_3" => Ok(TypeExpr::Float),
                                "close" | "has" => Ok(TypeExpr::Bool),
                                "call_str_0" | "call_str_1" => Ok(TypeExpr::Str),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_crypto" => Ok(TypeExpr::Str),
                            TypeExpr::Named(ref m) if m == "__mod_path" => Ok(TypeExpr::Str),
                            TypeExpr::Named(ref m) if m == "__mod_tr" => match field.as_str() {
                                "compare" | "count_vowels" | "word_count" => Ok(TypeExpr::Int),
                                "is_vowel" => Ok(TypeExpr::Bool),
                                _ => Ok(TypeExpr::Str),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_vec" => Ok(TypeExpr::Float),
                            TypeExpr::Named(ref m) if m == "__mod_color" => match field.as_str() {
                                "rgb_hex" => Ok(TypeExpr::Str),
                                "luma" => Ok(TypeExpr::Float),
                                _ => Ok(TypeExpr::Int),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_timer" => match field.as_str() {
                                "format_ms" => Ok(TypeExpr::Str),
                                "fps_from_ms" => Ok(TypeExpr::Float),
                                _ => Ok(TypeExpr::Int),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_io" => match field.as_str() {
                                "read_file" | "input" => Ok(TypeExpr::Str),
                                "write_file" | "exists" => Ok(TypeExpr::Bool),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_gc" => match field.as_str() {
                                "live_count" | "bytes" | "peak_bytes" | "total_freed"
                                | "collections" => Ok(TypeExpr::Int),
                                "is_paused" => Ok(TypeExpr::Bool),
                                "report" => Ok(TypeExpr::Str),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_lai" => match field.as_str() {
                                "test_ui" => Ok(TypeExpr::Void),
                                _ => Ok(TypeExpr::Str),
                            },
                            TypeExpr::Named(ref m) if m == "__mod_sys" => match field.as_str() {
                                "clock" => Ok(TypeExpr::Int),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Named(ref cname) => Ok(self
                                .classes
                                .get(cname)
                                .and_then(|c| c.methods.get(field))
                                .map(|m| m.ret_ty.clone())
                                .unwrap_or(TypeExpr::Void)),
                            TypeExpr::Array(inner) => match field.as_str() {
                                "len" | "index_of" => Ok(TypeExpr::Int),
                                "pop" => Ok(*inner),
                                "contains" => Ok(TypeExpr::Bool),
                                "join" => Ok(TypeExpr::Str),
                                "slice" => Ok(TypeExpr::Array(inner)),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Map => match field.as_str() {
                                "len" => Ok(TypeExpr::Int),
                                "has" | "remove" => Ok(TypeExpr::Bool),
                                "keys" => Ok(TypeExpr::Array(Box::new(TypeExpr::Str))),
                                "values" => Ok(TypeExpr::Array(Box::new(TypeExpr::Dyn))),
                                "get" => Ok(TypeExpr::Dyn),
                                _ => Ok(TypeExpr::Void),
                            },
                            TypeExpr::Dyn => match field.as_str() {
                                "len" => Ok(TypeExpr::Int),
                                _ => Ok(TypeExpr::Dyn),
                            },
                            TypeExpr::Str => match field.as_str() {
                                "len" | "char_len" | "byte_len" | "index_of" => Ok(TypeExpr::Int),
                                "contains" | "starts_with" | "ends_with" | "is_empty" => Ok(TypeExpr::Bool),
                                "split" => Ok(TypeExpr::Array(Box::new(TypeExpr::Str))),
                                "upper" | "lower" | "title" | "capitalize" | "reverse"
                                | "slugify" | "pad_left" | "pad_right" | "trim" | "substr"
                                | "replace" | "repeat" | "char_at" => Ok(TypeExpr::Str),
                                _ => Ok(TypeExpr::Void),
                            },
                            _ => Ok(TypeExpr::Void),
                        }
                    }
                    _ => Ok(TypeExpr::Void),
                }
            }
            Expr::Unary { expr, .. } => self.infer_expr(expr, scopes, current_class),
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                self.infer_expr(cond, scopes, current_class)?;
                let tt = self.infer_expr(then_expr, scopes, current_class)?;
                let _ = self.infer_expr(else_expr, scopes, current_class)?;
                Ok(tt)
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let lt = self.infer_expr(lhs, scopes, current_class)?;
                let rt = self.infer_expr(rhs, scopes, current_class)?;
                match op {
                    BinOp::Eq
                    | BinOp::Neq
                    | BinOp::Lt
                    | BinOp::Lte
                    | BinOp::Gt
                    | BinOp::Gte
                    | BinOp::And
                    | BinOp::Or => Ok(TypeExpr::Bool),
                    BinOp::Add if lt == TypeExpr::Str || rt == TypeExpr::Str => Ok(TypeExpr::Str),
                    _ if lt == TypeExpr::Float || rt == TypeExpr::Float => Ok(TypeExpr::Float),
                    _ => Ok(TypeExpr::Int),
                }
            }
        }
    }
}
