use crate::token::{LxError, Span, Token, TokenKind};

pub struct Lexer {
    chars: Vec<char>,
    pos: usize,
    line: usize,
    col: usize,
}

impl Lexer {
    pub fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<char> {
        self.chars.get(self.pos + 1).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), LxError> {
        loop {
            while let Some(ch) = self.peek() {
                if ch.is_whitespace() {
                    self.advance();
                } else {
                    break;
                }
            }

            if self.peek() == Some('/') && self.peek_next() == Some('/') {
                while let Some(ch) = self.advance() {
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }

            if self.peek() == Some('/') && self.peek_next() == Some('*') {
                let start_span = Span::new(self.line, self.col);
                self.advance();
                self.advance();
                let mut closed = false;
                while let Some(ch) = self.advance() {
                    if ch == '*' && self.peek() == Some('/') {
                        self.advance();
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(LxError::new(
                        "SyntaxError",
                        "unterminated block comment",
                        start_span,
                        2,
                        "Add '*/' to close the block comment.",
                    ));
                }
                continue;
            }

            break;
        }
        Ok(())
    }

    fn lex_string(&mut self, span: Span) -> Result<Token, LxError> {
        self.advance();
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            match ch {
                '"' => {
                    return Ok(Token {
                        kind: TokenKind::StrLit(out),
                        span,
                    });
                }
                '\\' => match self.advance() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('0') => out.push('\0'),
                    Some(other) => {
                        return Err(LxError::new(
                            "SyntaxError",
                            format!("unknown escape sequence '\\{}'", other),
                            Span::new(self.line, self.col.saturating_sub(1)),
                            2,
                            "Supported escapes are \\n, \\r, \\t, \\\\, \\\", and \\0.",
                        ));
                    }
                    None => {
                        return Err(LxError::new(
                            "SyntaxError",
                            "unterminated escape sequence in string literal",
                            span,
                            1,
                            "You might have forgotten a closing '\"' quote.",
                        ));
                    }
                },
                '\n' => {
                    return Err(LxError::new(
                        "SyntaxError",
                        "EOL while scanning string literal",
                        span,
                        1,
                        "You might have forgotten a closing '\"' quote on this line.",
                    ));
                }
                c => out.push(c),
            }
        }
        Err(LxError::new(
            "SyntaxError",
            "unterminated string literal",
            span,
            1,
            "You might have forgotten a closing '\"' quote.",
        ))
    }

    fn lex_number(&mut self, span: Span) -> Result<Token, LxError> {
        let mut raw = String::new();
        let mut is_float = false;

        if self.peek() == Some('0') && matches!(self.peek_next(), Some('x') | Some('X')) {
            self.advance();
            self.advance();
            let mut hex = String::new();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_hexdigit() {
                    hex.push(ch);
                    self.advance();
                } else {
                    break;
                }
            }
            if hex.is_empty() {
                return Err(LxError::new(
                    "SyntaxError",
                    "invalid hexadecimal literal",
                    span,
                    2,
                    "Provide hex digits after '0x', e.g. 0xFF.",
                ));
            }
            let val = i64::from_str_radix(&hex, 16).map_err(|_| {
                LxError::new(
                    "SyntaxError",
                    "hexadecimal literal overflow",
                    span,
                    hex.len() + 2,
                    "Value must fit in a 64-bit signed integer.",
                )
            })?;
            return Ok(Token {
                kind: TokenKind::IntLit(val),
                span,
            });
        }

        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                raw.push(ch);
                self.advance();
            } else if ch == '.' && !is_float && self.peek_next().is_some_and(|n| n.is_ascii_digit())
            {
                is_float = true;
                raw.push(ch);
                self.advance();
            } else {
                break;
            }
        }

        if is_float {
            let val = raw.parse::<f64>().map_err(|_| {
                LxError::new(
                    "SyntaxError",
                    format!("invalid float literal '{}'", raw),
                    span,
                    raw.len(),
                    "",
                )
            })?;
            Ok(Token {
                kind: TokenKind::FloatLit(val),
                span,
            })
        } else {
            let val = raw.parse::<i64>().map_err(|_| {
                LxError::new(
                    "SyntaxError",
                    format!("invalid integer literal '{}'", raw),
                    span,
                    raw.len(),
                    "",
                )
            })?;
            Ok(Token {
                kind: TokenKind::IntLit(val),
                span,
            })
        }
    }

    fn lex_ident_or_keyword(&mut self, span: Span) -> Token {
        let mut word = String::new();
        while let Some(ch) = self.peek() {
            if ch.is_alphanumeric() || ch == '_' {
                word.push(ch);
                self.advance();
            } else {
                break;
            }
        }

        let kind = match word.as_str() {
            "package" => TokenKind::Package,
            "import" => TokenKind::Import,
            "export" => TokenKind::Export,
            "fn" => TokenKind::Fn,
            "class" => TokenKind::Class,
            "enum" => TokenKind::Enum,
            "match" => TokenKind::Match,
            "case" => TokenKind::Case,
            "default" => TokenKind::Default,
            "try" => TokenKind::Try,
            "catch" => TokenKind::Catch,
            "throw" => TokenKind::Throw,
            "return" => TokenKind::Return,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "new" => TokenKind::New,
            "this" => TokenKind::This,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "null" => TokenKind::Null,
            "var" => TokenKind::Var,
            "const" => TokenKind::Const,
            "int" => TokenKind::TyInt,
            "float" => TokenKind::TyFloat,
            "str" => TokenKind::TyStr,
            "bool" => TokenKind::TyBool,
            "void" => TokenKind::TyVoid,
            _ => TokenKind::Ident(word),
        };
        Token { kind, span }
    }

    pub fn tokenize(&mut self) -> Result<Vec<Token>, LxError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments()?;
            let span = Span::new(self.line, self.col);
            let Some(ch) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span,
                });
                break;
            };

            if ch == '"' {
                tokens.push(self.lex_string(span)?);
                continue;
            }
            if ch.is_ascii_digit() {
                tokens.push(self.lex_number(span)?);
                continue;
            }
            if ch.is_alphabetic() || ch == '_' {
                tokens.push(self.lex_ident_or_keyword(span));
                continue;
            }

            self.advance();
            let kind = match ch {
                '+' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::PlusAssign
                    } else if self.peek() == Some('+') {
                        self.advance();
                        TokenKind::PlusPlus
                    } else {
                        TokenKind::Plus
                    }
                }
                '-' => {
                    if self.peek() == Some('>') {
                        self.advance();
                        TokenKind::Arrow
                    } else if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::MinusAssign
                    } else if self.peek() == Some('-') {
                        self.advance();
                        TokenKind::MinusMinus
                    } else {
                        TokenKind::Minus
                    }
                }
                '*' => {
                    if self.peek() == Some('*') {
                        self.advance();
                        TokenKind::StarStar
                    } else if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::StarAssign
                    } else {
                        TokenKind::Star
                    }
                }
                '/' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::SlashAssign
                    } else {
                        TokenKind::Slash
                    }
                }
                '%' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::PercentAssign
                    } else {
                        TokenKind::Percent
                    }
                }
                '=' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::EqEq
                    } else {
                        TokenKind::Assign
                    }
                }
                '!' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::NotEq
                    } else {
                        TokenKind::Bang
                    }
                }
                '<' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::LtEq
                    } else {
                        TokenKind::Lt
                    }
                }
                '>' => {
                    if self.peek() == Some('=') {
                        self.advance();
                        TokenKind::GtEq
                    } else {
                        TokenKind::Gt
                    }
                }
                '&' if self.peek() == Some('&') => {
                    self.advance();
                    TokenKind::AndAnd
                }
                '|' if self.peek() == Some('|') => {
                    self.advance();
                    TokenKind::OrOr
                }
                '.' => {
                    if self.peek() == Some('.') {
                        self.advance();
                        TokenKind::DotDot
                    } else {
                        TokenKind::Dot
                    }
                }
                '?' => TokenKind::Question,
                '(' => TokenKind::LParen,
                ')' => TokenKind::RParen,
                '{' => TokenKind::LBrace,
                '}' => TokenKind::RBrace,
                '[' => TokenKind::LBracket,
                ']' => TokenKind::RBracket,
                ',' => TokenKind::Comma,
                ';' => TokenKind::Semi,
                ':' => TokenKind::Colon,
                other => {
                    return Err(LxError::new(
                        "SyntaxError",
                        format!("unexpected character '{}'", other),
                        span,
                        1,
                        "Remove or escape this invalid character.",
                    ));
                }
            };
            tokens.push(Token { kind, span });
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_expanded_features() {
        let src = r#"
            enum Mode { Fast, Safe }
            for (i in 0..5) { x += i; x++; }
            try { throw "err"; } catch (e) { print(2 ** 3); }
        "#;
        let tokens = Lexer::new(src).tokenize().expect("tokenize");
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Enum)));
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Try)));
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Catch)));
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Throw)));
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::StarStar)));
    }
}
