//! Hand-written lexer for Asem source.
//!
//! The token vocabulary is deliberately small: identifiers, signed integer and version
//! literals, quoted mnemonic strings, and the handful of punctuators the opmask
//! surface needs (`< > ( ) { } : ; , = <-`). Line (`//`) and block (`/* */`)
//! comments are skipped. Every token retains a byte [`Span`] for diagnostics.

use crate::diag::{Diagnostic, Span};

/// A lexical token kind. Keywords are lexed as [`TokenKind::Ident`] and
/// classified by the parser, keeping the lexer free of language policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Ident(String),
    /// A signed decimal integer literal.
    Int(i64),
    /// A dotted version literal such as `1.0`.
    Version(String),
    /// A double-quoted string literal (mnemonic routes), with escapes resolved.
    Str(String),
    LAngle,
    RAngle,
    /// The `>=` comparison operator (static-if predicates).
    Ge,
    LParen,
    RParen,
    LBrace,
    RBrace,
    /// `[` / `]` — a register-bank element selector (`ZA[i]`).
    LBracket,
    RBracket,
    Colon,
    Semi,
    Comma,
    Eq,
    /// The `<-` write arrow.
    Arrow,
    /// The `->` output arrow (fragment outputs).
    RArrow,
    Dot,
    /// The `..` range operator (`static for`).
    DotDot,
    /// The `~` bitwise-complement operator in meta-expressions (`~0x3f`).
    Tilde,
    /// The `@` sigil (`@revision(n)`).
    At,
    Eof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    #[must_use]
    pub fn describe(&self) -> String {
        match &self.kind {
            TokenKind::Ident(name) => format!("identifier `{name}`"),
            TokenKind::Int(value) => format!("integer `{value}`"),
            TokenKind::Version(text) => format!("version `{text}`"),
            TokenKind::Str(text) => format!("string {text:?}"),
            TokenKind::LAngle => "`<`".to_string(),
            TokenKind::RAngle => "`>`".to_string(),
            TokenKind::Ge => "`>=`".to_string(),
            TokenKind::LParen => "`(`".to_string(),
            TokenKind::RParen => "`)`".to_string(),
            TokenKind::LBrace => "`{`".to_string(),
            TokenKind::RBrace => "`}`".to_string(),
            TokenKind::LBracket => "`[`".to_string(),
            TokenKind::RBracket => "`]`".to_string(),
            TokenKind::Colon => "`:`".to_string(),
            TokenKind::Semi => "`;`".to_string(),
            TokenKind::Comma => "`,`".to_string(),
            TokenKind::Eq => "`=`".to_string(),
            TokenKind::Arrow => "`<-`".to_string(),
            TokenKind::RArrow => "`->`".to_string(),
            TokenKind::Dot => "`.`".to_string(),
            TokenKind::DotDot => "`..`".to_string(),
            TokenKind::Tilde => "`~`".to_string(),
            TokenKind::At => "`@`".to_string(),
            TokenKind::Eof => "end of input".to_string(),
        }
    }
}

/// Tokenize `source`, returning the token stream (always ending in `Eof`) or the
/// first lexical error encountered.
pub fn lex(source: &str) -> Result<Vec<Token>, Diagnostic> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        // Whitespace.
        if byte.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        // Comments.
        if byte == b'/' && index + 1 < bytes.len() {
            match bytes[index + 1] {
                b'/' => {
                    index += 2;
                    while index < bytes.len() && bytes[index] != b'\n' {
                        index += 1;
                    }
                    continue;
                }
                b'*' => {
                    let start = index;
                    index += 2;
                    let mut closed = false;
                    while index + 1 < bytes.len() {
                        if bytes[index] == b'*' && bytes[index + 1] == b'/' {
                            index += 2;
                            closed = true;
                            break;
                        }
                        index += 1;
                    }
                    if !closed {
                        return Err(Diagnostic::error(
                            Span::new(start, bytes.len()),
                            "unterminated block comment",
                        ));
                    }
                    continue;
                }
                _ => {}
            }
        }
        let start = index;
        // Identifiers / keywords: [A-Za-z_][A-Za-z0-9_:.]* — but `.` and `:` are
        // punctuators, so identifiers stop at them. Namespace paths (`x86::ADD`)
        // are parsed as separate idents joined by `::`; we treat `::` inside an
        // ident by allowing a single `:` only when doubled. Template-style
        // `${var}` segments are also permitted inside identifiers for top-level
        // `static for` expansion.
        if byte.is_ascii_alphabetic()
            || byte == b'_'
            || (byte == b'$' && index + 1 < bytes.len() && bytes[index + 1] == b'{')
        {
            while index < bytes.len() {
                let next = bytes[index];
                if next.is_ascii_alphanumeric() || next == b'_' {
                    index += 1;
                } else if next == b':' && index + 1 < bytes.len() && bytes[index + 1] == b':' {
                    index += 2;
                } else if next == b'$' && index + 1 < bytes.len() && bytes[index + 1] == b'{' {
                    let interp_start = index;
                    index += 2;
                    let var_start = index;
                    while index < bytes.len()
                        && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
                    {
                        index += 1;
                    }
                    if index == var_start || index >= bytes.len() || bytes[index] != b'}' {
                        return Err(Diagnostic::error(
                            Span::new(interp_start, index.min(bytes.len())),
                            "malformed `${...}` identifier interpolation",
                        ));
                    }
                    index += 1;
                } else {
                    break;
                }
            }
            let text = &source[start..index];
            tokens.push(Token {
                kind: TokenKind::Ident(text.to_string()),
                span: Span::new(start, index),
            });
            continue;
        }
        // Numeric literals: signed decimal integers, `0x` hexadecimal integers,
        // `0b` binary integers (optionally negated; a hex/binary literal up to
        // 64 bits is taken as its two's-complement `i64`), or unsigned dotted
        // version literals.
        // Keep the sign in the token so negative constants remain literal
        // `ImmExpr::Lit` values throughout parsing and lowering.
        if byte.is_ascii_digit()
            || (byte == b'-' && index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit())
        {
            let digits_at = if byte == b'-' { index + 1 } else { index };
            if bytes[digits_at] == b'0'
                && digits_at + 2 < bytes.len()
                && matches!(bytes[digits_at + 1], b'x' | b'X')
                && bytes[digits_at + 2].is_ascii_hexdigit()
            {
                index = digits_at + 2;
                while index < bytes.len()
                    && (bytes[index].is_ascii_hexdigit() || bytes[index] == b'_')
                {
                    index += 1;
                }
                let text = &source[start..index];
                let hex: String = source[digits_at + 2..index]
                    .chars()
                    .filter(|c| *c != '_')
                    .collect();
                let magnitude = u64::from_str_radix(&hex, 16).map_err(|_| {
                    Diagnostic::error(
                        Span::new(start, index),
                        format!("hexadecimal literal `{text}` does not fit in 64 bits"),
                    )
                })?;
                let value = if byte == b'-' {
                    i64::try_from(magnitude)
                        .map(i64::wrapping_neg)
                        .map_err(|_| {
                            Diagnostic::error(
                                Span::new(start, index),
                                format!(
                                    "negative hexadecimal literal `{text}` does not fit in i64"
                                ),
                            )
                        })?
                } else {
                    magnitude as i64
                };
                tokens.push(Token {
                    kind: TokenKind::Int(value),
                    span: Span::new(start, index),
                });
                continue;
            }
            if bytes[digits_at] == b'0'
                && digits_at + 2 < bytes.len()
                && matches!(bytes[digits_at + 1], b'b' | b'B')
                && matches!(bytes[digits_at + 2], b'0' | b'1')
            {
                index = digits_at + 2;
                while index < bytes.len() && matches!(bytes[index], b'0' | b'1' | b'_') {
                    index += 1;
                }
                let text = &source[start..index];
                let bin: String = source[digits_at + 2..index]
                    .chars()
                    .filter(|c| *c != '_')
                    .collect();
                let magnitude = u64::from_str_radix(&bin, 2).map_err(|_| {
                    Diagnostic::error(
                        Span::new(start, index),
                        format!("binary literal `{text}` does not fit in 64 bits"),
                    )
                })?;
                let value = if byte == b'-' {
                    i64::try_from(magnitude)
                        .map(i64::wrapping_neg)
                        .map_err(|_| {
                            Diagnostic::error(
                                Span::new(start, index),
                                format!("negative binary literal `{text}` does not fit in i64"),
                            )
                        })?
                } else {
                    magnitude as i64
                };
                tokens.push(Token {
                    kind: TokenKind::Int(value),
                    span: Span::new(start, index),
                });
                continue;
            }
            index += 1;
            let mut has_underscore = false;
            while index < bytes.len() && (bytes[index].is_ascii_digit() || bytes[index] == b'_') {
                if bytes[index] == b'_' {
                    has_underscore = true;
                }
                index += 1;
            }
            if !has_underscore
                && byte.is_ascii_digit()
                && index < bytes.len()
                && bytes[index] == b'.'
            {
                // Version literal: digits '.' digits.
                let lookahead = index + 1;
                if lookahead < bytes.len() && bytes[lookahead].is_ascii_digit() {
                    index += 1;
                    while index < bytes.len() && bytes[index].is_ascii_digit() {
                        index += 1;
                    }
                    let text = &source[start..index];
                    tokens.push(Token {
                        kind: TokenKind::Version(text.to_string()),
                        span: Span::new(start, index),
                    });
                    continue;
                }
            }
            let text = &source[start..index];
            let cleaned: String = text.chars().filter(|c| *c != '_').collect();
            let value = cleaned.parse::<i64>().map_err(|_| {
                Diagnostic::error(
                    Span::new(start, index),
                    format!("integer literal `{text}` does not fit in i64"),
                )
            })?;
            tokens.push(Token {
                kind: TokenKind::Int(value),
                span: Span::new(start, index),
            });
            continue;
        }
        // String literals.
        if byte == b'"' {
            index += 1;
            let mut value = String::new();
            let mut closed = false;
            while index < bytes.len() {
                let ch = bytes[index];
                if ch == b'"' {
                    index += 1;
                    closed = true;
                    break;
                }
                if ch == b'\\' && index + 1 < bytes.len() {
                    let escaped = bytes[index + 1];
                    let resolved = match escaped {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'n' => '\n',
                        b't' => '\t',
                        other => {
                            return Err(Diagnostic::error(
                                Span::new(index, index + 2),
                                format!("unsupported string escape `\\{}`", other as char),
                            ));
                        }
                    };
                    value.push(resolved);
                    index += 2;
                    continue;
                }
                value.push(ch as char);
                index += 1;
            }
            if !closed {
                return Err(Diagnostic::error(
                    Span::new(start, bytes.len()),
                    "unterminated string literal",
                ));
            }
            tokens.push(Token {
                kind: TokenKind::Str(value),
                span: Span::new(start, index),
            });
            continue;
        }
        // Punctuators.
        let (kind, len) = match byte {
            b'<' if index + 1 < bytes.len() && bytes[index + 1] == b'-' => (TokenKind::Arrow, 2),
            b'<' => (TokenKind::LAngle, 1),
            b'>' if index + 1 < bytes.len() && bytes[index + 1] == b'=' => (TokenKind::Ge, 2),
            b'>' => (TokenKind::RAngle, 1),
            b'-' if index + 1 < bytes.len() && bytes[index + 1] == b'>' => (TokenKind::RArrow, 2),
            b'(' => (TokenKind::LParen, 1),
            b')' => (TokenKind::RParen, 1),
            b'{' => (TokenKind::LBrace, 1),
            b'}' => (TokenKind::RBrace, 1),
            b'[' => (TokenKind::LBracket, 1),
            b']' => (TokenKind::RBracket, 1),
            b':' => (TokenKind::Colon, 1),
            b';' => (TokenKind::Semi, 1),
            b',' => (TokenKind::Comma, 1),
            b'=' => (TokenKind::Eq, 1),
            b'@' => (TokenKind::At, 1),
            b'~' => (TokenKind::Tilde, 1),
            b'.' if index + 1 < bytes.len() && bytes[index + 1] == b'.' => (TokenKind::DotDot, 2),
            b'.' => (TokenKind::Dot, 1),
            other => {
                return Err(Diagnostic::error(
                    Span::new(start, start + 1),
                    format!("unexpected character `{}`", other as char),
                ));
            }
        };
        index += len;
        tokens.push(Token {
            kind,
            span: Span::new(start, index),
        });
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::point(bytes.len()),
    });
    Ok(tokens)
}
