//! A lossless, never-failing re-scan of Asem source.
//!
//! [`architectura_lang::lexer`] is the normative tokenizer, but it discards comments
//! and stops at the first lexical error — neither is acceptable for an editor,
//! which must classify a half-typed buffer. This scanner mirrors the lexer's
//! rules exactly for the tokens they share, adds comment tokens, and recovers
//! from unterminated constructs instead of erroring.

/// The lexical class of a scanned token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawKind {
    LineComment,
    BlockComment,
    Ident,
    Int,
    Version,
    Str,
    Punct,
    /// A character the normative lexer rejects; kept so scanning never fails.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawTok {
    pub kind: RawKind,
    pub start: usize,
    pub end: usize,
}

impl RawTok {
    #[must_use]
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        &source[self.start..self.end]
    }

    #[must_use]
    pub const fn is_trivia(&self) -> bool {
        matches!(self.kind, RawKind::LineComment | RawKind::BlockComment)
    }

    #[must_use]
    pub const fn contains(&self, offset: usize) -> bool {
        self.start <= offset && offset < self.end
    }
}

/// Tokenize `source` completely. Whitespace is dropped; everything else is
/// covered by exactly one token.
#[must_use]
pub fn scan(source: &str) -> Vec<RawTok> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        let start = index;
        if byte == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'/' {
            index += 2;
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
            tokens.push(RawTok {
                kind: RawKind::LineComment,
                start,
                end: index,
            });
            continue;
        }
        if byte == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'*' {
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
                index = bytes.len();
            }
            tokens.push(RawTok {
                kind: RawKind::BlockComment,
                start,
                end: index,
            });
            continue;
        }
        if byte.is_ascii_alphabetic()
            || byte == b'_'
            || (byte == b'$' && index + 1 < bytes.len() && bytes[index + 1] == b'{')
        {
            if byte == b'$' {
                index += 2;
                while index < bytes.len() && bytes[index] != b'}' && bytes[index] != b'\n' {
                    index += 1;
                }
                if index < bytes.len() && bytes[index] == b'}' {
                    index += 1;
                }
            } else {
                index += 1;
            }
            while index < bytes.len() {
                let next = bytes[index];
                if next.is_ascii_alphanumeric() || next == b'_' {
                    index += 1;
                } else if next == b':' && index + 1 < bytes.len() && bytes[index + 1] == b':' {
                    index += 2;
                } else if next == b'$' && index + 1 < bytes.len() && bytes[index + 1] == b'{' {
                    index += 2;
                    while index < bytes.len() && bytes[index] != b'}' && bytes[index] != b'\n' {
                        index += 1;
                    }
                    if index < bytes.len() && bytes[index] == b'}' {
                        index += 1;
                    }
                } else {
                    break;
                }
            }
            tokens.push(RawTok {
                kind: RawKind::Ident,
                start,
                end: index,
            });
            continue;
        }
        if byte.is_ascii_digit()
            || (byte == b'-' && index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit())
        {
            let radix_start = if byte == b'-' { index + 1 } else { index };
            if bytes[radix_start] == b'0'
                && radix_start + 1 < bytes.len()
                && matches!(bytes[radix_start + 1], b'x' | b'X' | b'b' | b'B')
            {
                let hex = matches!(bytes[radix_start + 1], b'x' | b'X');
                index = radix_start + 2;
                while index < bytes.len()
                    && (bytes[index] == b'_'
                        || if hex {
                            bytes[index].is_ascii_hexdigit()
                        } else {
                            matches!(bytes[index], b'0' | b'1')
                        })
                {
                    index += 1;
                }
                tokens.push(RawTok {
                    kind: RawKind::Int,
                    start,
                    end: index,
                });
                continue;
            }
            index += 1;
            let mut saw_underscore = false;
            while index < bytes.len() && (bytes[index].is_ascii_digit() || bytes[index] == b'_') {
                if bytes[index] == b'_' {
                    saw_underscore = true;
                }
                index += 1;
            }
            let mut kind = RawKind::Int;
            if byte.is_ascii_digit()
                && !saw_underscore
                && index + 1 < bytes.len()
                && bytes[index] == b'.'
                && bytes[index + 1].is_ascii_digit()
            {
                index += 1;
                while index < bytes.len() && bytes[index].is_ascii_digit() {
                    index += 1;
                }
                kind = RawKind::Version;
            }
            tokens.push(RawTok {
                kind,
                start,
                end: index,
            });
            continue;
        }
        if byte == b'"' {
            index += 1;
            while index < bytes.len() {
                if bytes[index] == b'"' {
                    index += 1;
                    break;
                }
                if bytes[index] == b'\\' && index + 1 < bytes.len() {
                    index += 2;
                    continue;
                }
                if bytes[index] == b'\n' {
                    break;
                }
                index += 1;
            }
            tokens.push(RawTok {
                kind: RawKind::Str,
                start,
                end: index,
            });
            continue;
        }
        let len = match byte {
            b'<' if index + 1 < bytes.len() && bytes[index + 1] == b'-' => 2,
            b'-' if index + 1 < bytes.len() && bytes[index + 1] == b'>' => 2,
            b'>' if index + 1 < bytes.len() && bytes[index + 1] == b'=' => 2,
            b'.' if index + 1 < bytes.len() && bytes[index + 1] == b'.' => 2,
            b'<' | b'>' | b'(' | b')' | b'{' | b'}' | b'[' | b']' | b':' | b';' | b',' | b'='
            | b'@' | b'.' | b'~' => 1,
            _ => {
                // Advance a whole character so a multi-byte codepoint yields one
                // token and the scanner cannot split a UTF-8 sequence.
                let mut end = index + 1;
                while end < bytes.len() && !source.is_char_boundary(end) {
                    end += 1;
                }
                tokens.push(RawTok {
                    kind: RawKind::Unknown,
                    start,
                    end,
                });
                index = end;
                continue;
            }
        };
        index += len;
        tokens.push(RawTok {
            kind: RawKind::Punct,
            start,
            end: index,
        });
    }
    tokens
}

/// The index of the token containing `offset`, or the token immediately before
/// it when `offset` falls in whitespace.
#[must_use]
pub fn token_at(tokens: &[RawTok], offset: usize) -> Option<usize> {
    if tokens.is_empty() {
        return None;
    }
    match tokens.binary_search_by(|token| {
        if token.end <= offset {
            core::cmp::Ordering::Less
        } else if token.start > offset {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    }) {
        Ok(index) => Some(index),
        Err(0) => None,
        Err(next) => Some(next - 1),
    }
}

/// The index of the token whose extent strictly covers `offset` — the token the
/// cursor is *on*, not merely after.
#[must_use]
pub fn token_covering(tokens: &[RawTok], offset: usize) -> Option<usize> {
    let index = token_at(tokens, offset)?;
    tokens[index].contains(offset).then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_comments_strings_and_punctuation() {
        let source = "// head\nlet x = binop and(a, b) : bits<8>; /* tail */";
        let tokens = scan(source);
        assert_eq!(tokens[0].kind, RawKind::LineComment);
        assert_eq!(tokens[1].text(source), "let");
        assert_eq!(tokens.last().expect("tokens").kind, RawKind::BlockComment);
    }

    #[test]
    fn recovers_from_unterminated_constructs() {
        assert_eq!(scan("\"open").len(), 1);
        assert_eq!(scan("/* open").len(), 1);
    }

    #[test]
    fn version_literals_stay_one_token() {
        let source = "language asem 1.0;";
        let tokens = scan(source);
        assert_eq!(tokens[2].kind, RawKind::Version);
        assert_eq!(tokens[2].text(source), "1.0");
    }

    #[test]
    fn finds_the_token_under_the_cursor() {
        let source = "let value = 1;";
        let tokens = scan(source);
        let index = token_covering(&tokens, 5).expect("inside `value`");
        assert_eq!(tokens[index].text(source), "value");
        assert!(token_covering(&tokens, 3).is_none());
    }
}
