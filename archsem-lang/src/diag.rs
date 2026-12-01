//! Source spans and structured, source-located diagnostics.
//!
//! Every stage of the Asem compiler reports failures as [`Diagnostic`]s carrying
//! a byte [`Span`] into the original source. The verifier stage in
//! [`crate::lower`] wraps the canonical `archsem-core` verification errors with a
//! span and a semantic path, so a source author never sees a raw slot index
//! without the `let` or statement that produced it.

use core::fmt;

/// A half-open byte range `[start, end)` into a single source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// A zero-length span at `offset`, used when a token is expected but the
    /// input ended first.
    #[must_use]
    pub const fn point(offset: usize) -> Self {
        Self {
            start: offset,
            end: offset,
        }
    }

    /// The smallest span covering both `self` and `other`.
    #[must_use]
    pub fn to(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

/// One human-oriented compiler error, anchored at a source span.
///
/// `notes` mirror the multi-line `= ...` explanation lines the plan shows for
/// verifier-backed diagnostics (obligation, semantic path, and the underlying
/// reason a guard failed to discharge it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
    pub notes: Vec<String>,
}

impl Diagnostic {
    #[must_use]
    pub fn error(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            notes: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }
}

/// A resolved `(line, column)` position, both 1-based, plus the offending line
/// text for caret rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Location {
    pub line: usize,
    pub column: usize,
    pub line_text: String,
    pub caret_len: usize,
}

/// The source of a compilation, retained so diagnostics can render `file:line:col`
/// with a caret underline in the exact style the plan specifies.
///
/// A unit that `import`s other files carries them in `imported`: every
/// imported file is lexed at its own `base` offset past the end of the
/// preceding one, so one [`Span`] space covers the whole compilation and a
/// diagnostic in an imported fragment renders against that file.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub name: String,
    pub text: String,
    pub imported: Vec<ImportedSource>,
}

/// One imported file of a compilation, occupying the spans
/// `base ..= base + text.len()`.
#[derive(Clone, Debug)]
pub struct ImportedSource {
    pub base: usize,
    pub name: String,
    pub text: String,
}

impl SourceFile {
    #[must_use]
    pub fn new(name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            text: text.into(),
            imported: Vec::new(),
        }
    }

    /// The file containing global offset `offset`: its name, text, and the
    /// offset relative to that file. `None` for the importing file itself.
    #[must_use]
    pub fn imported_at(&self, offset: usize) -> Option<(&str, &str, usize)> {
        self.imported
            .iter()
            .rev()
            .find(|imported| offset >= imported.base)
            .map(|imported| {
                (
                    imported.name.as_str(),
                    imported.text.as_str(),
                    offset - imported.base,
                )
            })
    }

    /// Resolve a byte offset into a 1-based line/column and the containing line.
    #[must_use]
    pub fn locate(&self, offset: usize) -> Location {
        match self.imported_at(offset) {
            Some((_, text, local)) => locate_in(text, local),
            None => locate_in(&self.text, offset),
        }
    }

    /// Render one diagnostic in the `file:line:col: message` + caret + notes form.
    #[must_use]
    pub fn render(&self, diagnostic: &Diagnostic) -> String {
        let location = self.locate(diagnostic.span.start);
        let name = self
            .imported_at(diagnostic.span.start)
            .map_or(self.name.as_str(), |(name, _, _)| name);
        let width = diagnostic
            .span
            .end
            .saturating_sub(diagnostic.span.start)
            .max(1);
        let gutter = location.line.to_string();
        let pad = " ".repeat(gutter.len());
        let mut out = String::new();
        out.push_str(&format!(
            "{}:{}:{}: {}\n",
            name, location.line, location.column, diagnostic.message
        ));
        out.push_str(&format!("{pad} |\n"));
        out.push_str(&format!("{gutter}| {}\n", location.line_text));
        let lead = " ".repeat(location.column.saturating_sub(1));
        out.push_str(&format!("{pad} | {lead}{}\n", "^".repeat(width)));
        for note in &diagnostic.notes {
            out.push_str(&format!("{pad} = {note}\n"));
        }
        out
    }
}

fn locate_in(text: &str, offset: usize) -> Location {
    let clamped = offset.min(text.len());
    let mut line_start = 0usize;
    let mut line = 1usize;
    for (index, byte) in text.as_bytes().iter().enumerate() {
        if index >= clamped {
            break;
        }
        if *byte == b'\n' {
            line += 1;
            line_start = index + 1;
        }
    }
    let line_end = text[line_start..]
        .find('\n')
        .map_or(text.len(), |relative| line_start + relative);
    let column = text[line_start..clamped].chars().count() + 1;
    Location {
        line,
        column,
        line_text: text[line_start..line_end].to_string(),
        caret_len: 1,
    }
}

/// A non-empty collection of diagnostics returned by a failed compile.
#[derive(Clone, Debug)]
pub struct Diagnostics {
    pub source: SourceFile,
    pub items: Vec<Diagnostic>,
}

impl Diagnostics {
    #[must_use]
    pub fn new(source: SourceFile, items: Vec<Diagnostic>) -> Self {
        Self { source, items }
    }

    #[must_use]
    pub fn render(&self) -> String {
        self.items
            .iter()
            .map(|diagnostic| self.source.render(diagnostic))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl fmt::Display for Diagnostics {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.render())
    }
}

impl std::error::Error for Diagnostics {}
