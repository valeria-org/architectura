//! Position mapping between LSP `(line, character)` positions and byte offsets.
//!
//! LSP positions count *UTF-16 code units* within a line, while every span the
//! Asem compiler produces is a byte offset into the source. Asem sources are
//! predominantly ASCII, but comments are free text, so the conversion is done
//! properly rather than assuming one byte per character.

use lsp_types::Position;

/// Byte offsets of the first character of each line, in order.
#[derive(Clone, Debug)]
pub struct LineIndex {
    starts: Vec<usize>,
    len: usize,
}

impl LineIndex {
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut starts = vec![0usize];
        for (index, byte) in text.as_bytes().iter().enumerate() {
            if *byte == b'\n' {
                starts.push(index + 1);
            }
        }
        Self {
            starts,
            len: text.len(),
        }
    }

    /// Resolve an LSP position to a byte offset, clamping out-of-range input.
    #[must_use]
    pub fn offset(&self, text: &str, position: Position) -> usize {
        let line = position.line as usize;
        let Some(&start) = self.starts.get(line) else {
            return self.len;
        };
        let end = self.line_end(text, line);
        let mut utf16 = 0u32;
        for (relative, ch) in text[start..end].char_indices() {
            if utf16 >= position.character {
                return start + relative;
            }
            utf16 += ch.len_utf16() as u32;
        }
        end
    }

    /// Resolve a byte offset to an LSP position, clamping out-of-range input.
    #[must_use]
    pub fn position(&self, text: &str, offset: usize) -> Position {
        let offset = offset.min(self.len);
        let line = match self.starts.binary_search(&offset) {
            Ok(exact) => exact,
            Err(next) => next - 1,
        };
        let start = self.starts[line];
        let character = text[start..offset]
            .chars()
            .map(char::len_utf16)
            .sum::<usize>();
        Position {
            line: line as u32,
            character: character as u32,
        }
    }

    /// Convert a compiler byte span into an LSP range.
    #[must_use]
    pub fn range(&self, text: &str, span: architectura_lang::Span) -> lsp_types::Range {
        // A zero-length span (`Span::point`) renders as an empty range, which
        // some clients drop; widen it to one character so the squiggle shows.
        let end = if span.end > span.start {
            span.end
        } else {
            next_char_boundary(text, span.start)
        };
        lsp_types::Range {
            start: self.position(text, span.start),
            end: self.position(text, end),
        }
    }

    fn line_end(&self, text: &str, line: usize) -> usize {
        let next = self.starts.get(line + 1).copied().unwrap_or(self.len);
        let mut end = next.min(self.len);
        if end > 0 && text.as_bytes()[end - 1] == b'\n' {
            end -= 1;
            if end > 0 && text.as_bytes()[end - 1] == b'\r' {
                end -= 1;
            }
        }
        end
    }
}

fn next_char_boundary(text: &str, offset: usize) -> usize {
    let mut end = (offset + 1).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_offsets_and_positions_round_trip() {
        let text = "language asem 1.0;\nmodule x86.test;\n";
        let index = LineIndex::new(text);
        let position = index.position(text, 19);
        assert_eq!(
            position,
            Position {
                line: 1,
                character: 0
            }
        );
        assert_eq!(index.offset(text, position), 19);
    }

    #[test]
    fn counts_utf16_code_units_in_comments() {
        // `𝔸` is one char but two UTF-16 code units.
        let text = "// 𝔸x\nmodule m;\n";
        let index = LineIndex::new(text);
        let offset = text.find('x').expect("x is present");
        let position = index.position(text, offset);
        assert_eq!(
            position,
            Position {
                line: 0,
                character: 5
            }
        );
        assert_eq!(index.offset(text, position), offset);
    }
}
