//! The per-document symbol index, derived from the compiler's own AST.
//!
//! Everything here is computed from [`architectura_lang::parser::parse`], so the
//! server never maintains a second grammar. Only two things are re-derived: the
//! *source text* of a construct (sliced out of the buffer with the AST's spans,
//! which reads better in a hover than a `Debug` rendering) and the sequential
//! slot number of each binding (§8 of the spec), which the compiler computes
//! internally but does not expose per-`let`.

use std::collections::HashMap;

use architectura_lang::ast::{File, ForSource, Item, Stmt};
use architectura_lang::Span;

use crate::scan::{RawKind, RawTok};

/// What kind of construct a symbol is. This is a superset of the item kinds,
/// because bindings are symbols too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolKind {
    Template,
    Fragment,
    Pattern,
    Program,
    Subprogram,
    Form,
    Register,
    Choice,
    Fault,
    AtomicEvent,
    OpaqueIntrinsic,
}

impl SymbolKind {
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Template => "template",
            Self::Fragment => "fragment",
            Self::Pattern => "pattern",
            Self::Program => "program",
            Self::Subprogram => "subprogram",
            Self::Form => "form",
            Self::Register => "register",
            Self::Choice => "choice",
            Self::Fault => "fault",
            Self::AtomicEvent => "atomic event",
            Self::OpaqueIntrinsic => "opaque intrinsic",
        }
    }

    #[must_use]
    pub const fn lsp(self) -> lsp_types::SymbolKind {
        match self {
            Self::Template | Self::Fragment => lsp_types::SymbolKind::FUNCTION,
            Self::Pattern | Self::Program | Self::Subprogram | Self::Choice => {
                lsp_types::SymbolKind::CONSTANT
            }
            Self::Form => lsp_types::SymbolKind::STRUCT,
            Self::Register => lsp_types::SymbolKind::VARIABLE,
            Self::Fault => lsp_types::SymbolKind::EVENT,
            Self::AtomicEvent => lsp_types::SymbolKind::EVENT,
            Self::OpaqueIntrinsic => lsp_types::SymbolKind::INTERFACE,
        }
    }
}

/// One top-level declaration.
#[derive(Clone, Debug)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKind,
    /// The span of the declared name, for goto-definition and rename.
    pub name_span: Span,
    /// The span of the whole item, used to scope a body-local search.
    pub span: Span,
    /// A one-line signature sliced out of the source.
    pub detail: String,
    /// The `//` comment block written directly above the item, if any.
    pub doc: String,
    /// For a `program`, the template it instantiates.
    pub instantiates: Option<(String, Span)>,
    /// For a `form`, the routed program or pattern it realizes.
    pub realizes: Option<(String, Span)>,
    /// A template's parameters, as `(name, span, is_type_parameter)`.
    pub params: Vec<(String, Span, bool)>,
    /// Bindings in this item's body, in source order. Empty for items without
    /// a body.
    pub bindings: Vec<Binding>,
    /// Slots this item's body allocates under the sequential model, or `None`
    /// for an item without a body.
    pub computed_slots: Option<usize>,
    /// An explicit `@slots(n)` capacity.
    pub declared_slots: Option<i64>,
}

/// One `let`-bound (or destructured) value inside a body.
#[derive(Clone, Debug)]
pub struct Binding {
    pub name: String,
    /// The span of the name at its *first* binding site.
    pub span: Span,
    /// The sequentially allocated slot, per §8 of the spec.
    pub slot: usize,
    /// The source text of the right-hand side, whitespace-collapsed.
    pub detail: String,
    /// Whether this binding site re-binds an already-allocated name, which
    /// updates the value in place instead of reserving a new slot.
    pub rebinds: bool,
}

/// Everything the server knows about one buffer's structure.
///
/// The lookups are indexed rather than scanned. Semantic tokens classify every
/// identifier in the buffer, and the largest checked-in source
/// (`architectura/semantics/wasm/core.asem`) holds 2,600 items and 330,000 tokens, so a
/// linear scan per token is the difference between a highlight pass that takes
/// a fifth of a second and one that takes several.
#[derive(Clone, Debug, Default)]
pub struct Index {
    pub module: String,
    pub dialect: String,
    pub version: String,
    /// Items in source order, which is also ascending span order.
    pub symbols: Vec<Symbol>,
    /// True when the buffer parsed. False means this index came from
    /// [`skeleton`] — good enough to navigate and complete with, not good
    /// enough for anything that must be exact.
    pub parsed: bool,
    /// Item name to its position in `symbols`.
    by_name: HashMap<String, usize>,
    /// Start offset of a declared name to its position in `symbols`.
    by_declaration: HashMap<usize, usize>,
}

impl Index {
    #[must_use]
    pub fn symbol(&self, name: &str) -> Option<&Symbol> {
        self.by_name.get(name).map(|index| &self.symbols[*index])
    }

    /// The item whose declared name starts exactly at `offset` — that is, the
    /// item this token *is* the name of.
    #[must_use]
    pub fn declaration_at(&self, offset: usize) -> Option<&Symbol> {
        self.by_declaration
            .get(&offset)
            .map(|index| &self.symbols[*index])
    }

    /// The item whose span contains `offset`. Items are top-level and do not
    /// nest, so the last one starting at or before `offset` is the only
    /// candidate.
    #[must_use]
    pub fn symbol_at(&self, offset: usize) -> Option<&Symbol> {
        let after = self
            .symbols
            .partition_point(|symbol| symbol.span.start <= offset);
        let symbol = self.symbols.get(after.checked_sub(1)?)?;
        (offset <= symbol.span.end).then_some(symbol)
    }

    /// Finalize an index: order the items by position and build the lookups.
    fn finish(mut self, symbols: Vec<Symbol>, parsed: bool) -> Self {
        self.symbols = symbols;
        self.symbols.sort_by_key(|symbol| symbol.span.start);
        self.parsed = parsed;
        for (position, symbol) in self.symbols.iter().enumerate() {
            // A duplicate name is a compile error the checker reports; here the
            // first declaration simply wins, as it does elsewhere.
            self.by_name.entry(symbol.name.clone()).or_insert(position);
            self.by_declaration.insert(symbol.name_span.start, position);
        }
        self
    }
}

/// Build the index for a parsed file.
#[must_use]
pub fn build(file: &File, source: &str, tokens: &[RawTok]) -> Index {
    let mut symbols = Vec::new();
    for item in &file.items {
        symbols.push(match item {
            Item::Template(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Template,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = signature(source, decl.span);
                symbol.params = decl
                    .type_params
                    .iter()
                    .map(|param| (param.name.node.clone(), param.name.span, true))
                    .chain(
                        decl.value_params
                            .iter()
                            .map(|param| (param.name.node.clone(), param.name.span, false)),
                    )
                    .collect();
                fill_body(&mut symbol, &decl.body, source);
                symbol
            }
            Item::Fragment(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Fragment,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = signature(source, decl.span);
                if let Some(params) = &decl.params {
                    symbol.params = params
                        .iter()
                        .map(|param| (param.name.node.clone(), param.name.span, false))
                        .collect();
                }
                fill_body(&mut symbol, &decl.body, source);
                symbol
            }
            Item::Pattern(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Pattern,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = signature(source, decl.span);
                symbol.declared_slots = decl.slots.as_ref().map(|slots| slots.node);
                fill_body(&mut symbol, &decl.body, source);
                symbol
            }
            Item::Subprogram(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Subprogram,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = signature(source, decl.span);
                symbol.declared_slots = decl.slots.as_ref().map(|slots| slots.node);
                fill_body(&mut symbol, &decl.body, source);
                symbol
            }
            Item::Program(decl) => {
                let mut symbol = shell(
                    decl.symbol.node.clone(),
                    SymbolKind::Program,
                    decl.symbol.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = collapse(slice(source, decl.span));
                symbol.declared_slots = decl.slots.as_ref().map(|slots| slots.node);
                symbol.instantiates = Some((decl.template.node.clone(), decl.template.span));
                symbol
            }
            Item::Form(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Form,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = format!(
                    "form {} for {} — decoder \"{}\"",
                    decl.name.node, decl.semantic.node, decl.decoder.node
                );
                symbol.realizes = Some((decl.semantic.node.clone(), decl.semantic.span));
                symbol
            }
            Item::Register(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Register,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = collapse(slice(source, decl.span));
                symbol
            }
            Item::Choice(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Choice,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = collapse(slice(source, decl.span));
                symbol
            }
            Item::Fault(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::Fault,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = collapse(slice(source, decl.span));
                symbol
            }
            Item::AtomicEvent(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::AtomicEvent,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = format!("atomic event {}", decl.name.node);
                symbol
            }
            Item::OpaqueIntrinsic(decl) => {
                let mut symbol = shell(
                    decl.name.node.clone(),
                    SymbolKind::OpaqueIntrinsic,
                    decl.name.span,
                    decl.span,
                    source,
                    tokens,
                );
                symbol.detail = format!("opaque intrinsic {}", decl.name.node);
                symbol
            }
            // Source tables are data, and write hooks dispatch-time
            // transformers; neither is a navigable symbol kind yet.
            Item::Table(_) | Item::WriteHook(_) => continue,
        });
    }

    Index {
        module: file.module.node.clone(),
        dialect: file.language.dialect.node.clone(),
        version: file.language.version.node.clone(),
        ..Index::default()
    }
    .finish(symbols, true)
}

/// Build a best-effort index for a buffer the parser rejects.
///
/// A parser is all-or-nothing, and a buffer being edited is *usually* rejected —
/// the moment an author types `read reg ` the file no longer parses. Dropping
/// every name at that point would withdraw completion exactly when it is most
/// wanted, so this recovers what a token walk can see: the declared items and
/// the `let` bindings, in source order.
///
/// It is deliberately not a second parser. Nothing here is trusted for anything
/// that must be exact: [`Index::parsed`] stays false, and the features that
/// would mislead if wrong (inlay hints, verified facts) check it.
#[must_use]
pub fn skeleton(source: &str, tokens: &[RawTok]) -> Index {
    let word = |token: &RawTok| token.text(source);
    let mut index = Index::default();
    let mut symbols = Vec::new();
    let mut position = 0usize;
    let mut depth = 0i32;

    while position < tokens.len() {
        let token = &tokens[position];
        if token.kind == RawKind::Punct {
            match word(token) {
                "{" => depth += 1,
                "}" => depth = (depth - 1).max(0),
                _ => {}
            }
            position += 1;
            continue;
        }
        if token.kind != RawKind::Ident || depth > 0 {
            position += 1;
            continue;
        }
        if word(token) == "module" {
            let mut path = String::new();
            let mut cursor = position + 1;
            while let Some(next) = tokens.get(cursor) {
                match next.kind {
                    RawKind::Ident => path.push_str(word(next)),
                    RawKind::Punct if word(next) == "." => path.push('.'),
                    _ => break,
                }
                cursor += 1;
            }
            index.module = path;
            position = cursor;
            continue;
        }
        let (kind, name_offset) = match word(token) {
            "template" => (SymbolKind::Template, 1),
            "fragment" => (SymbolKind::Fragment, 1),
            "pattern" => (SymbolKind::Pattern, 1),
            "program" => (SymbolKind::Program, 1),
            "form" => (SymbolKind::Form, 1),
            "subprogram" => (SymbolKind::Subprogram, 1),
            "register" => (SymbolKind::Register, 1),
            "choice" => (SymbolKind::Choice, 1),
            "fault" => (SymbolKind::Fault, 1),
            "atomic"
                if tokens
                    .get(position + 1)
                    .is_some_and(|next| word(next) == "event") =>
            {
                (SymbolKind::AtomicEvent, 2)
            }
            "opaque"
                if tokens
                    .get(position + 1)
                    .is_some_and(|next| word(next) == "intrinsic") =>
            {
                (SymbolKind::OpaqueIntrinsic, 2)
            }
            _ => {
                position += 1;
                continue;
            }
        };
        let Some(name) = tokens
            .get(position + name_offset)
            .filter(|next| next.kind == RawKind::Ident)
        else {
            position += 1;
            continue;
        };
        let (end_token, end_offset) = item_end(tokens, source, position + name_offset);
        let span = Span::new(token.start, end_offset);
        let mut symbol = shell(
            word(name).to_string(),
            kind,
            Span::new(name.start, name.end),
            span,
            source,
            tokens,
        );
        symbol.detail = match kind {
            SymbolKind::Program | SymbolKind::Register | SymbolKind::Choice | SymbolKind::Fault => {
                collapse(slice(source, span))
            }
            _ => signature(source, span),
        };
        let body = &tokens[position + name_offset..end_token];
        symbol.params = header_params(body, source);
        symbol.instantiates = follows(body, source, "=");
        if kind == SymbolKind::Form {
            symbol.realizes = follows(body, source, "for");
        }
        if matches!(
            kind,
            SymbolKind::Template | SymbolKind::Pattern | SymbolKind::Subprogram
        ) {
            let mut allocator = Allocator::default();
            allocator.scan_tokens(body, source);
            symbol.bindings = allocator.bindings;
            symbol.computed_slots = Some(allocator.next);
        }
        symbols.push(symbol);
        position = end_token;
    }
    index.finish(symbols, false)
}

/// The token index just past an item, and its end byte offset. An item ends at
/// its matching `}` when it has a body, and at its `;` when it does not.
fn item_end(tokens: &[RawTok], source: &str, from: usize) -> (usize, usize) {
    let mut depth = 0i32;
    let mut cursor = from;
    while cursor < tokens.len() {
        let token = &tokens[cursor];
        if token.kind == RawKind::Punct {
            match token.text(source) {
                "{" => depth += 1,
                "}" => {
                    depth -= 1;
                    if depth <= 0 {
                        return (cursor + 1, token.end);
                    }
                }
                ";" if depth == 0 => return (cursor + 1, token.end),
                _ => {}
            }
        }
        cursor += 1;
    }
    (tokens.len(), tokens.last().map_or(from, |token| token.end))
}

/// Parameter names in an item header: every identifier immediately followed by
/// `:`, inside `<..>` for a type parameter and `(..)` for a value parameter.
fn header_params(tokens: &[RawTok], source: &str) -> Vec<(String, Span, bool)> {
    let mut params = Vec::new();
    let mut in_type = false;
    for (position, token) in tokens.iter().enumerate() {
        if token.kind == RawKind::Punct {
            match token.text(source) {
                "<" => in_type = true,
                ">" => in_type = false,
                "{" | ";" => break,
                _ => {}
            }
            continue;
        }
        if token.kind != RawKind::Ident {
            continue;
        }
        let followed_by_colon = tokens
            .get(position + 1)
            .is_some_and(|next| next.kind == RawKind::Punct && next.text(source) == ":");
        if followed_by_colon {
            params.push((
                token.text(source).to_string(),
                Span::new(token.start, token.end),
                in_type,
            ));
        }
    }
    params
}

/// The identifier directly after the first `punct` token, if any.
fn follows(tokens: &[RawTok], source: &str, punct: &str) -> Option<(String, Span)> {
    let position = tokens
        .iter()
        .position(|token| token.text(source) == punct && token.kind != RawKind::Str)?;
    let name = tokens.get(position + 1)?;
    (name.kind == RawKind::Ident).then(|| {
        (
            name.text(source).to_string(),
            Span::new(name.start, name.end),
        )
    })
}

fn shell(
    name: String,
    kind: SymbolKind,
    name_span: Span,
    span: Span,
    source: &str,
    tokens: &[RawTok],
) -> Symbol {
    Symbol {
        name,
        kind,
        name_span,
        span,
        detail: String::new(),
        doc: doc_comment(source, tokens, span.start),
        instantiates: None,
        realizes: None,
        params: Vec::new(),
        bindings: Vec::new(),
        computed_slots: None,
        declared_slots: None,
    }
}

fn fill_body(symbol: &mut Symbol, body: &[Stmt], source: &str) {
    let mut allocator = Allocator::default();
    allocator.walk(body, source);
    symbol.bindings = allocator.bindings;
    symbol.computed_slots = Some(allocator.next);
}

/// Sequential slot allocation, mirroring §8: each new `let` name reserves the
/// next slot in source order, re-binding an existing name reuses its slot, and
/// both arms of a `static if` share one allocator so a name assigned in both
/// writes one slot.
#[derive(Default)]
struct Allocator {
    bindings: Vec<Binding>,
    next: usize,
}

impl Allocator {
    fn walk(&mut self, body: &[Stmt], source: &str) {
        for stmt in body {
            match stmt {
                Stmt::Let(decl) => {
                    if decl.name.node.starts_with("__asem_") {
                        self.next += 1;
                    } else {
                        let detail = rvalue_text(source, decl.span);
                        self.bind(
                            decl.name.node.clone(),
                            decl.name.span,
                            decl.slot.as_ref().map(|slot| slot.node),
                            detail,
                        );
                    }
                }
                Stmt::Expand(decl) => {
                    for (output, explicit) in &decl.outputs {
                        if output.node.starts_with("__asem_") {
                            self.next += 1;
                        } else {
                            self.bind(
                                output.node.clone(),
                                output.span,
                                explicit.as_ref().map(|slot| slot.node),
                                format!("{}(..)", decl.name.node),
                            );
                        }
                    }
                }
                Stmt::OpaqueIntrinsic(decl) => {
                    for destination in &decl.destinations {
                        self.bind(
                            destination.node.clone(),
                            destination.span,
                            None,
                            format!("opaque {}(..)", decl.intrinsic.node),
                        );
                    }
                }
                Stmt::AtomicCmpxchg(decl) => {
                    self.bind(
                        decl.old.node.clone(),
                        decl.old.span,
                        decl.old_slot.as_ref().map(|slot| slot.node),
                        "atomic_cmpxchg — observed old value".to_string(),
                    );
                    self.bind(
                        decl.success.node.clone(),
                        decl.success.span,
                        decl.success_slot.as_ref().map(|slot| slot.node),
                        "atomic_cmpxchg — one-bit success".to_string(),
                    );
                }
                Stmt::StoreExcl(decl) => {
                    self.bind(
                        decl.success.node.clone(),
                        decl.success.span,
                        None,
                        "store_excl — one-bit success".to_string(),
                    );
                }
                Stmt::StaticIf(decl) => {
                    self.walk(&decl.then_body, source);
                    self.walk(&decl.else_body, source);
                }
                Stmt::StaticFor(decl) => {
                    if matches!(decl.source, ForSource::Range { .. } | ForSource::Set { .. }) {
                        self.walk(&decl.body, source);
                    }
                }
                Stmt::When(decl) => self.walk(&decl.body, source),
                Stmt::Phase(decl) => self.walk(&decl.body, source),
                Stmt::SelectArm { body, .. } => self.walk(body, source),
                _ => {}
            }
        }
    }

    /// The token-level equivalent of [`Self::walk`], for a body the parser
    /// rejected. A linear scan visits `let` bindings in exactly the order the
    /// AST walk does — `static if` arms and `when` bodies included — because
    /// both follow source order.
    fn scan_tokens(&mut self, tokens: &[RawTok], source: &str) {
        for (position, token) in tokens.iter().enumerate() {
            if token.kind != RawKind::Ident || token.text(source) != "let" {
                continue;
            }
            let Some(name) = tokens
                .get(position + 1)
                .filter(|next| next.kind == RawKind::Ident)
            else {
                continue;
            };
            let explicit = explicit_slot(tokens, source, position + 2);
            let detail = tokens
                .iter()
                .skip(position + 2)
                .position(|next| next.kind == RawKind::Punct && next.text(source) == "=")
                .and_then(|relative| {
                    let value = tokens.get(position + 3 + relative)?;
                    let end = tokens
                        .iter()
                        .skip(position + 3 + relative)
                        .find(|next| next.kind == RawKind::Punct && next.text(source) == ";")?;
                    Some(collapse(slice(source, Span::new(value.start, end.start))))
                })
                .unwrap_or_default();
            self.bind(
                name.text(source).to_string(),
                Span::new(name.start, name.end),
                explicit,
                detail,
            );
        }
    }

    fn bind(&mut self, name: String, span: Span, explicit: Option<i64>, detail: String) {
        if let Some(existing) = self.bindings.iter().find(|binding| binding.name == name) {
            let slot = existing.slot;
            self.bindings.push(Binding {
                name,
                span,
                slot,
                detail,
                rebinds: true,
            });
            return;
        }
        let slot = match explicit {
            Some(exact) if exact >= 0 => {
                let exact = exact as usize;
                self.next = self.next.max(exact + 1);
                exact
            }
            _ => {
                let slot = self.next;
                self.next += 1;
                slot
            }
        };
        self.bindings.push(Binding {
            name,
            span,
            slot,
            detail,
            rebinds: false,
        });
    }
}

/// `let name @slot(n) = ..` — the pinned destination slot, if one is written.
fn explicit_slot(tokens: &[RawTok], source: &str, position: usize) -> Option<i64> {
    let expect = |offset: usize, text: &str| {
        tokens
            .get(position + offset)
            .filter(|token| token.text(source) == text)
    };
    expect(0, "@")?;
    expect(1, "slot")?;
    expect(2, "(")?;
    let value = tokens.get(position + 3)?;
    (value.kind == RawKind::Int)
        .then(|| value.text(source).parse().ok())
        .flatten()
}

fn slice(source: &str, span: Span) -> &str {
    let start = span.start.min(source.len());
    let end = span.end.min(source.len()).max(start);
    &source[start..end]
}

/// Collapse a multi-line construct into a single line of source.
fn collapse(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            space = !out.is_empty();
            continue;
        }
        if space {
            out.push(' ');
            space = false;
        }
        out.push(ch);
    }
    out
}

/// The header line of a body-bearing item — everything up to its opening brace.
fn signature(source: &str, span: Span) -> String {
    let text = slice(source, span);
    let head = text.find('{').map_or(text, |brace| &text[..brace]);
    collapse(head)
}

/// The right-hand side of a `let`: everything between the first `=` and the
/// trailing `;`. Every rvalue carries a span, but reaching it means matching
/// sixty variants; slicing the statement is both shorter and exactly what the
/// author wrote.
fn rvalue_text(source: &str, span: Span) -> String {
    let text = slice(source, span);
    let Some(equals) = text.find('=') else {
        return collapse(text);
    };
    let rest = text[equals + 1..].trim_end();
    let rest = rest.strip_suffix(';').unwrap_or(rest);
    collapse(rest)
}

/// The run of `//` line comments immediately above `offset`, with the comment
/// markers stripped. Blank lines and code end the run.
fn doc_comment(source: &str, tokens: &[RawTok], offset: usize) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut boundary = offset;
    for token in tokens.iter().rev() {
        if token.end > offset {
            continue;
        }
        if token.kind != RawKind::LineComment {
            break;
        }
        // Only whitespace, and at most one newline, may separate the comment
        // from what it documents.
        let gap = &source[token.end..boundary];
        if !gap.chars().all(char::is_whitespace) || gap.matches('\n').count() > 1 {
            break;
        }
        let text = token.text(source);
        lines.push(text.trim_start_matches('/').trim());
        boundary = token.start;
    }
    lines.reverse();
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r#"language asem 1.0;
module x86.demo;

// The destination gets the masked shift.
// Second line of the note.
template shift_to_dest<Op: binop>() {
    let src    = read operand 1 : bits<dst_width>;
    let count  = read operand 2 : bits<dst_width>;
    let masked = binop and(count, src) : bits<dst_width>;
    let masked = binop Op(masked, src) : bits<dst_width>;
    write operand 0 <- masked;
    finish fallthrough;
}

program RORX route "RORX" = shift_to_dest<ror>();
"#;

    fn index_of(source: &str) -> Index {
        let tokens = crate::scan::scan(source);
        let lexed = architectura_lang::lexer::lex(source).expect("lexes");
        let file = architectura_lang::parser::parse(&lexed).expect("parses");
        build(&file, source, &tokens)
    }

    #[test]
    fn indexes_items_with_signatures_and_docs() {
        let index = index_of(SOURCE);
        assert_eq!(index.module, "x86.demo");
        assert_eq!(index.symbols.len(), 2);

        let template = index.symbol("shift_to_dest").expect("template");
        assert_eq!(template.kind, SymbolKind::Template);
        assert_eq!(template.detail, "template shift_to_dest<Op: binop>()");
        assert_eq!(
            template.doc,
            "The destination gets the masked shift.\nSecond line of the note."
        );

        let program = index.symbol("RORX").expect("program");
        assert_eq!(
            program.instantiates.as_ref().map(|(name, _)| name.as_str()),
            Some("shift_to_dest")
        );
    }

    #[test]
    fn allocates_slots_sequentially_and_reuses_a_rebound_name() {
        let index = index_of(SOURCE);
        let template = index.symbol("shift_to_dest").expect("template");
        let slots: Vec<_> = template
            .bindings
            .iter()
            .map(|binding| (binding.name.as_str(), binding.slot, binding.rebinds))
            .collect();
        assert_eq!(
            slots,
            vec![
                ("src", 0, false),
                ("count", 1, false),
                ("masked", 2, false),
                ("masked", 2, true),
            ]
        );
        assert_eq!(template.computed_slots, Some(3));
        assert_eq!(
            template.bindings[0].detail,
            "read operand 1 : bits<dst_width>"
        );
    }

    #[test]
    fn static_if_arms_share_one_allocator() {
        let source = r#"language asem 1.0;
module x86.demo;

pattern p {
    let a = const 0 : bits<8>;
    static if is_vector {
        let out = const 1 : bits<8>;
    } else {
        let out = const 2 : bits<8>;
    }
    write operand 0 <- out;
    finish fallthrough;
}
"#;
        let index = index_of(source);
        let pattern = index.symbol("p").expect("pattern");
        assert_eq!(pattern.computed_slots, Some(2));
        assert!(pattern.bindings.iter().all(|binding| binding.slot < 2));
    }

    /// A fragment is an item with a body but no parameter list, so it has to be
    /// indexed like one: outline entry, hover signature, and per-binding
    /// children. Before it was indexed the crate did not compile at all, which
    /// is the sharper reason this test exists.
    #[test]
    fn indexes_a_fragment_with_its_bindings() {
        const WITH_FRAGMENT: &str = r#"language asem 1.0;
module x86.demo;

// Fold the raised exceptions into the sticky register.
fragment accumulate_status {
    let folded = const 1 : bits<32>;
    let folded = binop or(folded, raised) : bits<32>;
}

template shift() {
    expand accumulate_status;
    finish fallthrough;
}
"#;
        let index = index_of(WITH_FRAGMENT);
        let fragment = index.symbol("accumulate_status").expect("fragment");
        assert_eq!(fragment.kind, SymbolKind::Fragment);
        assert_eq!(fragment.detail, "fragment accumulate_status");
        assert_eq!(
            fragment.doc,
            "Fold the raised exceptions into the sticky register."
        );
        // A fragment takes no parameters: its interface is the free names it
        // reads, which resolve at each expansion site.
        assert!(fragment.params.is_empty());
        assert_eq!(fragment.bindings.len(), 2);
    }
}
