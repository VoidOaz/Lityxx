#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub fn new(line: usize, col: usize) -> Self {
        Self { line, col }
    }
}

#[derive(Debug, Clone)]
pub struct LxError {
    pub kind: String,
    pub message: String,
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub span_len: usize,
    pub hint: String,
}

impl LxError {
    pub fn new(
        kind: impl Into<String>,
        message: impl Into<String>,
        span: Span,
        span_len: usize,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            kind: kind.into(),
            message: message.into(),
            file: "<input>".to_string(),
            line: span.line,
            col: span.col,
            span_len: span_len.max(1),
            hint: hint.into(),
        }
    }

    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.file = file.into();
        self
    }

    pub fn format(&self, source_text: &str) -> String {
        let mut lines = Vec::new();
        lines.push(format!("  File \"{}\", line {}", self.file, self.line));
        if self.line > 0 && !source_text.is_empty() {
            if let Some(off_line) = source_text.lines().nth(self.line - 1) {
                let cleaned = off_line.trim_end_matches('\r');
                lines.push(format!("    {}", cleaned));
                let spaces = " ".repeat(self.col.saturating_sub(1));
                let carets = "^".repeat(self.span_len.max(1));
                lines.push(format!("    {}{}", spaces, carets));
            }
        }
        lines.push(format!("{}: {}", self.kind, self.message));
        if !self.hint.is_empty() {
            lines.push(format!("Hint: {}", self.hint));
        }
        lines.join("\n")
    }
}

pub fn edit_distance(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let mut dp = vec![vec![0usize; bv.len() + 1]; av.len() + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=bv.len() {
        dp[0][j] = j;
    }
    for i in 1..=av.len() {
        for j in 1..=bv.len() {
            let cost = if av[i - 1] == bv[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[av.len()][bv.len()]
}

pub fn find_closest_match<'a>(target: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    let max_dist = (target.chars().count() / 2).max(2);
    for cand in candidates {
        let d = edit_distance(target, cand);
        if d <= max_dist && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, cand.to_string()));
        }
    }
    best.map(|(_, s)| s)
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Package,
    Import,
    Export,
    Fn,
    Class,
    Enum,
    Match,
    Case,
    Default,
    Try,
    Catch,
    Throw,
    Return,
    If,
    Else,
    While,
    For,
    In,
    Break,
    Continue,
    New,
    This,
    True,
    False,
    Null,
    Var,
    Const,

    // Built-in type keywords
    TyInt,
    TyFloat,
    TyStr,
    TyBool,
    TyVoid,

    // Literals & identifiers
    Ident(String),
    IntLit(i64),
    FloatLit(f64),
    StrLit(String),

    // Operators
    Plus,
    Minus,
    Star,
    StarStar, // **
    Slash,
    Percent,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    PlusPlus,
    MinusMinus,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Bang,
    Arrow,  // ->
    DotDot, // ..
    Question,

    // Delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Dot,
    Semi,
    Colon,

    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}
