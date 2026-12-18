use crate::ast::*;
use crate::token::{LxError, Span, Token, TokenKind};

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_next(&self) -> &Token {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)]
    }

    fn prev_span(&self) -> Span {
        if self.pos > 0 {
            self.tokens[self.pos - 1].span
        } else {
            self.peek().span
        }
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind)
    }

    fn token_label(kind: &TokenKind) -> String {
        match kind {
            TokenKind::Ident(s) => format!("'{}'", s),
            TokenKind::IntLit(v) => v.to_string(),
            TokenKind::FloatLit(v) => v.to_string(),
            TokenKind::StrLit(_) => "string literal".to_string(),
            TokenKind::Eof => "end of file".to_string(),
            TokenKind::Semi => "';'".to_string(),
            TokenKind::LBrace => "'{'".to_string(),
            TokenKind::RBrace => "'}'".to_string(),
            TokenKind::LParen => "'('".to_string(),
            TokenKind::RParen => "')'".to_string(),
            other => format!("{:?}", other),
        }
    }

    fn expect(&mut self, expected: TokenKind, msg: &str) -> Result<Token, LxError> {
        if std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(&expected) {
            Ok(self.advance())
        } else {
            let t = self.peek();
            let (err_span, hint) = if matches!(expected, TokenKind::Semi) {
                (
                    self.prev_span(),
                    "You might have forgotten a ';' semicolon at the end of this statement.",
                )
            } else if matches!(expected, TokenKind::RBrace) {
                (t.span, "Check for a missing '}' closing brace.")
            } else if matches!(expected, TokenKind::RParen) {
                (t.span, "Check for a missing ')' closing parenthesis.")
            } else {
                (t.span, "")
            };
            Err(LxError::new(
                "SyntaxError",
                format!("expected {}, found {}", msg, Self::token_label(&t.kind)),
                err_span,
                1,
                hint,
            ))
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Result<(String, Span), LxError> {
        let t = self.advance();
        match t.kind {
            TokenKind::Ident(name) => Ok((name, t.span)),
            other => Err(LxError::new(
                "SyntaxError",
                format!("expected {}, found {}", msg, Self::token_label(&other)),
                t.span,
                1,
                "",
            )),
        }
    }

    fn expect_member_name(&mut self) -> Result<(String, Span), LxError> {
        let t = self.advance();
        let span = t.span;
        let name = match t.kind {
            TokenKind::Ident(name) => return Ok((name, span)),
            TokenKind::TyInt => "int",
            TokenKind::TyFloat => "float",
            TokenKind::TyStr => "str",
            TokenKind::TyBool => "bool",
            TokenKind::TyVoid => "void",
            TokenKind::Default => "default",
            TokenKind::In => "in",
            TokenKind::New => "new",
            TokenKind::True => "true",
            TokenKind::False => "false",
            TokenKind::Null => "null",
            other => {
                return Err(LxError::new(
                    "SyntaxError",
                    format!("expected member or method name, found {}", Self::token_label(&other)),
                    span,
                    1,
                    "",
                ));
            }
        };
        Ok((name.to_string(), span))
    }

    fn parse_dotted_path(&mut self) -> Result<(Vec<String>, Span), LxError> {
        let mut parts = Vec::new();
        let (first, first_span) = self.expect_ident("module path identifier")?;
        let mut last_span = first_span;
        parts.push(first);
        while self.check(&TokenKind::Dot) {
            self.advance();
            let (seg, seg_span) = self.expect_ident("module segment")?;
            last_span = seg_span;
            parts.push(seg);
        }
        Ok((parts, last_span))
    }

    fn starts_type(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::TyInt
                | TokenKind::TyFloat
                | TokenKind::TyStr
                | TokenKind::TyBool
                | TokenKind::TyVoid
                | TokenKind::Var
        ) || (matches!(self.peek().kind, TokenKind::Ident(_))
            && (matches!(self.peek_next().kind, TokenKind::Ident(_))
                || (matches!(self.peek_next().kind, TokenKind::LBracket)
                    && matches!(
                        self.tokens[(self.pos + 2).min(self.tokens.len() - 1)].kind,
                        TokenKind::RBracket
                    ))))
    }

    fn parse_type(&mut self) -> Result<TypeExpr, LxError> {
        let tok = self.advance();
        let mut ty = match tok.kind {
            TokenKind::TyInt => TypeExpr::Int,
            TokenKind::TyFloat => TypeExpr::Float,
            TokenKind::TyStr => TypeExpr::Str,
            TokenKind::TyBool => TypeExpr::Bool,
            TokenKind::TyVoid => TypeExpr::Void,
            TokenKind::Var => TypeExpr::Auto,
            TokenKind::Ident(name) => {
                if name == "dyn" {
                    TypeExpr::Dyn
                } else if name == "map" {
                    TypeExpr::Map
                } else {
                    TypeExpr::Named(name)
                }
            }
            other => {
                return Err(LxError::new(
                    "SyntaxError",
                    format!("expected type annotation, found {}", Self::token_label(&other)),
                    tok.span,
                    1,
                    "Use int, float, str, bool, void, var, or a class name.",
                ));
            }
        };
        while self.check(&TokenKind::LBracket)
            && matches!(self.peek_next().kind, TokenKind::RBracket)
        {
            self.advance();
            self.advance();
            ty = TypeExpr::Array(Box::new(ty));
        }
        Ok(ty)
    }

    pub fn parse_program(&mut self) -> Result<Program, LxError> {
        let mut package = None;
        let mut package_span = None;
        let mut package_last_span = None;
        let mut imports = Vec::new();
        let mut enums = Vec::new();
        let mut functions = Vec::new();
        let mut classes = Vec::new();
        let mut top_stmts = Vec::new();

        if self.check(&TokenKind::Package) {
            let pspan = self.advance().span;
            let (path, last_span) = self.parse_dotted_path()?;
            self.expect(TokenKind::Semi, "';' after package declaration")?;
            package = Some(path);
            package_span = Some(pspan);
            package_last_span = Some(last_span);
        }

        while self.check(&TokenKind::Import) {
            let span = self.advance().span;
            let (path, _) = self.parse_dotted_path()?;
            self.expect(TokenKind::Semi, "';' after import")?;
            imports.push(ImportDecl { path, span });
        }

        while !self.check(&TokenKind::Eof) {
            match &self.peek().kind {
                TokenKind::Enum => enums.push(self.parse_enum()?),
                TokenKind::Export => {
                    self.advance();
                    functions.push(self.parse_function(true)?);
                }
                TokenKind::Fn => functions.push(self.parse_function(false)?),
                TokenKind::Class => classes.push(self.parse_class()?),
                _ => top_stmts.push(self.parse_stmt()?),
            }
        }

        Ok(Program {
            package,
            package_span,
            package_last_span,
            imports,
            enums,
            functions,
            classes,
            top_stmts,
        })
    }

    fn parse_enum(&mut self) -> Result<EnumDecl, LxError> {
        let span = self.expect(TokenKind::Enum, "'enum'")?.span;
        let (name, _) = self.expect_ident("enum name")?;
        self.expect(TokenKind::LBrace, "'{'")?;
        let mut variants = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (v, _) = self.expect_ident("enum variant")?;
            variants.push(v);
            if self.check(&TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(TokenKind::RBrace, "'}'")?;
        Ok(EnumDecl {
            name,
            variants,
            span,
        })
    }

    fn parse_function(&mut self, exported: bool) -> Result<FnDecl, LxError> {
        let span = self.expect(TokenKind::Fn, "'fn'")?.span;
        let (name, _) = self.expect_ident("function name")?;
        self.expect(TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let pspan = self.peek().span;
                let ty = self.parse_type()?;
                let (pname, _) = self.expect_ident("parameter name")?;
                params.push(Param {
                    ty,
                    name: pname,
                    span: pspan,
                });
                if self.check(&TokenKind::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen, "')'")?;
        let ret_ty = if self.check(&TokenKind::Arrow) {
            self.advance();
            self.parse_type()?
        } else {
            TypeExpr::Void
        };
        let body = self.parse_block()?;
        Ok(FnDecl {
            name,
            params,
            ret_ty,
            body,
            exported,
            span,
        })
    }

    fn parse_class(&mut self) -> Result<ClassDecl, LxError> {
        let span = self.expect(TokenKind::Class, "'class'")?.span;
        let (name, _) = self.expect_ident("class name")?;
        self.expect(TokenKind::LBrace, "'{'")?;
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Fn) {
                methods.push(self.parse_function(false)?);
            } else {
                let fspan = self.peek().span;
                let ty = self.parse_type()?;
                let (fname, _) = self.expect_ident("field name")?;
                self.expect(TokenKind::Semi, "';' after field")?;
                fields.push(FieldDecl {
                    ty,
                    name: fname,
                    span: fspan,
                });
            }
        }
        self.expect(TokenKind::RBrace, "'}'")?;
        Ok(ClassDecl {
            name,
            fields,
            methods,
            span,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, LxError> {
        self.expect(TokenKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(TokenKind::RBrace, "'}'")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, LxError> {
        let span = self.peek().span;
        match &self.peek().kind {
            TokenKind::Package => {
                self.advance();
                Err(LxError::new(
                    "PackageError",
                    "'package' declaration must be placed at the very top of the file",
                    span,
                    7,
                    "Move 'package <filename>;' to line 1 before any imports or statements.",
                ))
            }
            TokenKind::Const => {
                self.advance();
                let ty = if self.starts_type() {
                    self.parse_type()?
                } else {
                    TypeExpr::Auto
                };
                let (name, _) = self.expect_ident("constant name")?;
                self.expect(TokenKind::Assign, "'='")?;
                let init = self.parse_expr()?;
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::VarDecl {
                    ty,
                    name,
                    is_const: true,
                    init: Some(init),
                    span,
                })
            }
            _ if self.starts_type() => {
                let ty = self.parse_type()?;
                let (name, _) = self.expect_ident("variable name")?;
                let init = if self.check(&TokenKind::Assign) {
                    self.advance();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::VarDecl {
                    ty,
                    name,
                    is_const: false,
                    init,
                    span,
                })
            }
            TokenKind::Try => {
                self.advance();
                let try_body = self.parse_block()?;
                self.expect(TokenKind::Catch, "'catch' after try block")?;
                let err_name = if self.check(&TokenKind::LParen) {
                    self.advance();
                    let (n, _) = self.expect_ident("error variable name")?;
                    self.expect(TokenKind::RParen, "')'")?;
                    n
                } else {
                    "err".to_string()
                };
                let catch_body = self.parse_block()?;
                Ok(Stmt::TryCatch {
                    try_body,
                    err_name,
                    catch_body,
                    span,
                })
            }
            TokenKind::Throw => {
                self.advance();
                let value = self.parse_expr()?;
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::Throw { value, span })
            }
            TokenKind::Return => {
                self.advance();
                let value = if self.check(&TokenKind::Semi) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::Return { value, span })
            }
            TokenKind::If => {
                self.advance();
                self.expect(TokenKind::LParen, "'('")?;
                let cond = self.parse_expr()?;
                self.expect(TokenKind::RParen, "')'")?;
                let then_branch = self.parse_block()?;
                let else_branch = if self.check(&TokenKind::Else) {
                    self.advance();
                    if self.check(&TokenKind::If) {
                        Some(vec![self.parse_stmt()?])
                    } else {
                        Some(self.parse_block()?)
                    }
                } else {
                    None
                };
                Ok(Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                    span,
                })
            }
            TokenKind::Match => {
                self.advance();
                self.expect(TokenKind::LParen, "'('")?;
                let subject = self.parse_expr()?;
                self.expect(TokenKind::RParen, "')'")?;
                self.expect(TokenKind::LBrace, "'{'")?;
                let mut cases = Vec::new();
                let mut default_body = None;
                while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                    if self.check(&TokenKind::Case) {
                        self.advance();
                        let pat = self.parse_expr()?;
                        self.expect(TokenKind::Colon, "':' after case pattern")?;
                        let body = self.parse_block()?;
                        cases.push(MatchCase { pattern: pat, body });
                    } else if self.check(&TokenKind::Default) {
                        self.advance();
                        self.expect(TokenKind::Colon, "':' after default")?;
                        default_body = Some(self.parse_block()?);
                    } else {
                        let t = self.peek();
                        return Err(LxError::new(
                            "SyntaxError",
                            "expected 'case' or 'default' inside match block",
                            t.span,
                            1,
                            "Use 'case <value>: { ... }' or 'default: { ... }'.",
                        ));
                    }
                }
                self.expect(TokenKind::RBrace, "'}'")?;
                Ok(Stmt::Match {
                    subject,
                    cases,
                    default_body,
                    span,
                })
            }
            TokenKind::While => {
                self.advance();
                self.expect(TokenKind::LParen, "'('")?;
                let cond = self.parse_expr()?;
                self.expect(TokenKind::RParen, "')'")?;
                let body = self.parse_block()?;
                Ok(Stmt::While { cond, body, span })
            }
            TokenKind::For => {
                self.advance();
                self.expect(TokenKind::LParen, "'('")?;
                if matches!(self.peek().kind, TokenKind::Ident(_))
                    && matches!(self.peek_next().kind, TokenKind::In)
                {
                    let (var_name, _) = self.expect_ident("loop variable")?;
                    self.expect(TokenKind::In, "'in'")?;
                    let first = self.parse_expr()?;
                    if self.check(&TokenKind::DotDot) {
                        self.advance();
                        let end = self.parse_expr()?;
                        self.expect(TokenKind::RParen, "')'")?;
                        let body = self.parse_block()?;
                        return Ok(Stmt::ForRange {
                            var_name,
                            start: first,
                            end,
                            body,
                            span,
                        });
                    }
                    self.expect(TokenKind::RParen, "')'")?;
                    let body = self.parse_block()?;
                    return Ok(Stmt::ForIn {
                        var_name,
                        iterable: first,
                        body,
                        span,
                    });
                }

                let init = if self.check(&TokenKind::Semi) {
                    self.advance();
                    None
                } else {
                    Some(Box::new(self.parse_stmt()?))
                };
                let cond = if self.check(&TokenKind::Semi) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(TokenKind::Semi, "';' in for condition")?;
                let step = if self.check(&TokenKind::RParen) {
                    None
                } else {
                    Some(Box::new(self.parse_assign_or_expr_no_semi()?))
                };
                self.expect(TokenKind::RParen, "')'")?;
                let body = self.parse_block()?;
                Ok(Stmt::For {
                    init,
                    cond,
                    step,
                    body,
                    span,
                })
            }
            TokenKind::Break => {
                self.advance();
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::Break { span })
            }
            TokenKind::Continue => {
                self.advance();
                self.expect(TokenKind::Semi, "';'")?;
                Ok(Stmt::Continue { span })
            }
            _ => {
                let s = self.parse_assign_or_expr_no_semi()?;
                self.expect(TokenKind::Semi, "';'")?;
                Ok(s)
            }
        }
    }

    fn parse_assign_or_expr_no_semi(&mut self) -> Result<Stmt, LxError> {
        let span = self.peek().span;
        let lhs = self.parse_expr()?;
        let op = match self.peek().kind {
            TokenKind::Assign => Some(AssignOp::Set),
            TokenKind::PlusAssign => Some(AssignOp::Add),
            TokenKind::MinusAssign => Some(AssignOp::Sub),
            TokenKind::StarAssign => Some(AssignOp::Mul),
            TokenKind::SlashAssign => Some(AssignOp::Div),
            TokenKind::PercentAssign => Some(AssignOp::Mod),
            _ => None,
        };
        if let Some(assign_op) = op {
            self.advance();
            let value = self.parse_expr()?;
            return Ok(Stmt::Assign {
                target: lhs,
                op: assign_op,
                value,
                span,
            });
        }
        if self.check(&TokenKind::PlusPlus) {
            self.advance();
            return Ok(Stmt::Assign {
                target: lhs,
                op: AssignOp::Add,
                value: Expr::IntLit(1, span),
                span,
            });
        }
        if self.check(&TokenKind::MinusMinus) {
            self.advance();
            return Ok(Stmt::Assign {
                target: lhs,
                op: AssignOp::Sub,
                value: Expr::IntLit(1, span),
                span,
            });
        }
        Ok(Stmt::ExprStmt { expr: lhs, span })
    }

    fn parse_expr(&mut self) -> Result<Expr, LxError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, LxError> {
        let cond = self.parse_or()?;
        if self.check(&TokenKind::Question) {
            let span = self.advance().span;
            let then_expr = self.parse_expr()?;
            self.expect(TokenKind::Colon, "':' in ternary expression")?;
            let else_expr = self.parse_ternary()?;
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
                span,
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_and()?;
        while self.check(&TokenKind::OrOr) {
            let span = self.advance().span;
            let rhs = self.parse_and()?;
            expr = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_equality()?;
        while self.check(&TokenKind::AndAnd) {
            let span = self.advance().span;
            let rhs = self.parse_equality()?;
            expr = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_equality(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_comparison()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::NotEq => BinOp::Neq,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_comparison()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_comparison(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_term()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Lt => BinOp::Lt,
                TokenKind::LtEq => BinOp::Lte,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::GtEq => BinOp::Gte,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_term()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_term(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_factor()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_factor()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_factor(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_power()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::Percent => BinOp::Mod,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_power()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_power(&mut self) -> Result<Expr, LxError> {
        let expr = self.parse_unary()?;
        if self.check(&TokenKind::StarStar) {
            let span = self.advance().span;
            let rhs = self.parse_power()?;
            return Ok(Expr::Binary {
                op: BinOp::Pow,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span,
            });
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> Result<Expr, LxError> {
        let span = self.peek().span;
        match self.peek().kind {
            TokenKind::Minus => {
                self.advance();
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnOp::Neg,
                    expr: Box::new(inner),
                    span,
                })
            }
            TokenKind::Bang => {
                self.advance();
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnOp::Not,
                    expr: Box::new(inner),
                    span,
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, LxError> {
        let mut expr = self.parse_primary()?;
        loop {
            let span = self.peek().span;
            if self.check(&TokenKind::LParen) {
                self.advance();
                let mut args = Vec::new();
                if !self.check(&TokenKind::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.check(&TokenKind::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(TokenKind::RParen, "')'")?;
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                    span,
                };
            } else if self.check(&TokenKind::Dot) {
                self.advance();
                let (field, _) = self.expect_member_name()?;
                expr = Expr::FieldAccess {
                    object: Box::new(expr),
                    field,
                    span,
                };
            } else if self.check(&TokenKind::LBracket) {
                self.advance();
                let index = self.parse_expr()?;
                self.expect(TokenKind::RBracket, "']'")?;
                expr = Expr::Index {
                    object: Box::new(expr),
                    index: Box::new(index),
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, LxError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit(v) => Ok(Expr::IntLit(v, tok.span)),
            TokenKind::FloatLit(v) => Ok(Expr::FloatLit(v, tok.span)),
            TokenKind::StrLit(s) => Ok(Expr::StrLit(s, tok.span)),
            TokenKind::True => Ok(Expr::BoolLit(true, tok.span)),
            TokenKind::False => Ok(Expr::BoolLit(false, tok.span)),
            TokenKind::Null => Ok(Expr::NullLit(tok.span)),
            TokenKind::This => Ok(Expr::This(tok.span)),
            TokenKind::Ident(name) => Ok(Expr::Ident(name, tok.span)),
            TokenKind::New => {
                let (class_name, _) = self.expect_ident("class name after 'new'")?;
                self.expect(TokenKind::LParen, "'('")?;
                let mut args = Vec::new();
                if !self.check(&TokenKind::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.check(&TokenKind::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(TokenKind::RParen, "')'")?;
                Ok(Expr::New {
                    class_name,
                    args,
                    span: tok.span,
                })
            }
            TokenKind::LBracket => {
                let mut items = Vec::new();
                if !self.check(&TokenKind::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if self.check(&TokenKind::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(TokenKind::RBracket, "']'")?;
                Ok(Expr::ArrayLit(items, tok.span))
            }
            TokenKind::LBrace => {
                let mut entries = Vec::new();
                if !self.check(&TokenKind::RBrace) {
                    loop {
                        let k = self.parse_expr()?;
                        self.expect(TokenKind::Colon, "':' after map key")?;
                        let v = self.parse_expr()?;
                        entries.push((k, v));
                        if self.check(&TokenKind::Comma) {
                            self.advance();
                            if self.check(&TokenKind::RBrace) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(TokenKind::RBrace, "'}'")?;
                Ok(Expr::MapLit(entries, tok.span))
            }
            TokenKind::LParen => {
                let expr = self.parse_expr()?;
                self.expect(TokenKind::RParen, "')'")?;
                Ok(expr)
            }
            other => Err(LxError::new(
                "SyntaxError",
                format!("unexpected token {}", Self::token_label(&other)),
                tok.span,
                1,
                "Check syntax around this expression.",
            )),
        }
    }
}
