//! Typed, zero-dependency Rust source builder for [`crate::emit`].
//!
//! Replaces ad-hoc `String` / `writeln!` formatting with structured
//! identifiers, indentation-aware item writers, and composable expression
//! builders that guarantee balanced delimiters, proper string/char escaping,
//! and uniform keyword handling.

use std::fmt::{self, Display, Write as _};

/// Error returned when a string cannot be validated as a Rust identifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidIdent {
    pub raw: String,
    pub reason: &'static str,
}

impl Display for InvalidIdent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid Rust identifier `{}`: {}", self.raw, self.reason)
    }
}

impl std::error::Error for InvalidIdent {}

const RAW_INELIGIBLE: &[&str] = &["crate", "self", "Self", "super"];
const KEYWORDS: &[&str] = &[
    "as", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false", "fn",
    "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
    "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while", "async", "await", "abstract", "become", "box", "do", "final", "macro",
    "override", "priv", "typeof", "unsized", "virtual", "yield", "try", "union", "gen",
];

/// A validated, properly escaped Rust identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ident {
    escaped: String,
    stem: String,
}

impl Ident {
    /// Validate and escape an ASCII Rust identifier.
    ///
    /// Keywords become `r#<keyword>`, except `crate`, `self`, `Self`, and
    /// `super` which cannot be raw identifiers and receive a trailing `_`.
    pub fn try_new(raw: &str) -> Result<Self, InvalidIdent> {
        if raw.is_empty() {
            return Err(InvalidIdent {
                raw: raw.to_owned(),
                reason: "identifier cannot be empty",
            });
        }
        if raw == "_" {
            return Err(InvalidIdent {
                raw: raw.to_owned(),
                reason: "`_` is a wildcard pattern, not an identifier",
            });
        }
        let mut chars = raw.chars();
        let first = chars.next().expect("non-empty checked above");
        if !(first.is_ascii_alphabetic() || first == '_') {
            return Err(InvalidIdent {
                raw: raw.to_owned(),
                reason: "identifier must start with an ASCII letter or `_`",
            });
        }
        if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(InvalidIdent {
                raw: raw.to_owned(),
                reason: "identifier may only contain ASCII alphanumeric characters or `_`",
            });
        }
        Ok(Self::from_validated(raw))
    }

    /// Construct a valid identifier from an Asem symbol, sanitizing any
    /// non-identifier characters and escaping Rust keywords.
    #[must_use]
    pub fn from_asem(raw: &str) -> Self {
        if let Ok(ident) = Self::try_new(raw) {
            return ident;
        }
        let mut sanitized = String::with_capacity(raw.len() + 1);
        for (idx, ch) in raw.chars().enumerate() {
            if idx == 0 && ch.is_ascii_digit() {
                sanitized.push('_');
            }
            if ch.is_ascii_alphanumeric() || ch == '_' {
                sanitized.push(ch);
            } else {
                sanitized.push('_');
            }
        }
        if sanitized.is_empty() || sanitized == "_" {
            sanitized.push('_');
        }
        Self::from_validated(&sanitized)
    }

    /// Construct a sanitized identifier with a fixed ASCII identifier prefix
    /// (for synthesized static names such as `FORM_<name>`).
    #[must_use]
    pub fn sanitize_prefixed(prefix: &str, raw: &str) -> Self {
        let mut combined = String::with_capacity(prefix.len() + raw.len());
        combined.push_str(prefix);
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                combined.push(ch);
            } else {
                combined.push('_');
            }
        }
        Self::from_asem(&combined)
    }

    fn from_validated(stem: &str) -> Self {
        let escaped = if RAW_INELIGIBLE.contains(&stem) {
            format!("{stem}_")
        } else if KEYWORDS.contains(&stem) {
            format!("r#{stem}")
        } else {
            stem.to_owned()
        };
        Self {
            escaped,
            stem: stem.to_owned(),
        }
    }

    /// Return the escaped Rust token text (e.g. `r#move` or `crate_`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.escaped
    }

    /// Return the unescaped stem before keyword escaping.
    #[must_use]
    pub fn stem(&self) -> &str {
        &self.stem
    }

    /// Return a new identifier with `suffix` appended to the stem.
    #[must_use]
    pub fn with_suffix(&self, suffix: &str) -> Self {
        Self::from_asem(&format!("{}{suffix}", self.stem))
    }

    /// Return a new identifier with the stem uppercased (preserving validity
    /// even when the original stem was a lowercase keyword).
    #[must_use]
    pub fn to_ascii_uppercase(&self) -> Self {
        Self::from_asem(&self.stem.to_ascii_uppercase())
    }
}

impl Display for Ident {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.escaped)
    }
}

impl AsRef<str> for Ident {
    fn as_ref(&self) -> &str {
        &self.escaped
    }
}

/// Visibility modifier for Rust items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Visibility {
    #[default]
    Private,
    Pub,
    PubCrate,
    PubSuper,
}

impl Visibility {
    fn prefix(self) -> &'static str {
        match self {
            Self::Private => "",
            Self::Pub => "pub ",
            Self::PubCrate => "pub(crate) ",
            Self::PubSuper => "pub(super) ",
        }
    }
}

/// Structured Rust expression AST with guaranteed delimiter balance and escaping.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Expr {
    Path(String),
    Ident(Ident),
    LitStr(String),
    LitChar(char),
    LitBool(bool),
    LitInt(String),
    Ref(Box<Expr>),
    Struct(StructExpr),
    TupleCall(TupleCallExpr),
    Slice(SliceExpr),
    Tuple(TupleExpr),
    Chain(MethodChain),
}

impl Expr {
    /// Render the expression into `out` at the given 4-space indentation depth.
    pub fn write_to(&self, out: &mut String, indent: usize) {
        match self {
            Self::Path(path) => out.push_str(path),
            Self::Ident(ident) => out.push_str(ident.as_str()),
            Self::LitStr(value) => write_rust_str(out, value),
            Self::LitChar(value) => write_rust_char(out, *value),
            Self::LitBool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::LitInt(value) => out.push_str(value),
            Self::Ref(inner) => {
                out.push('&');
                inner.write_to(out, indent);
            }
            Self::Struct(s) => s.write_to(out, indent),
            Self::TupleCall(c) => c.write_to(out, indent),
            Self::Slice(s) => s.write_to(out, indent),
            Self::Tuple(t) => t.write_to(out, indent),
            Self::Chain(chain) => chain.write_to(out, indent),
        }
    }

    /// Render the expression to a standalone `String` at indentation 0.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out, 0);
        out
    }
}

impl Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

impl From<Ident> for Expr {
    fn from(value: Ident) -> Self {
        Self::Ident(value)
    }
}

/// Construct a Rust string literal expression (`"..."`).
#[must_use]
pub fn str_lit(value: impl Into<String>) -> Expr {
    Expr::LitStr(value.into())
}

/// Construct a Rust char literal expression (`'...'`).
#[must_use]
pub const fn char_lit(value: char) -> Expr {
    Expr::LitChar(value)
}

/// Construct a Rust boolean literal expression (`true` / `false`).
#[must_use]
pub const fn bool_lit(value: bool) -> Expr {
    Expr::LitBool(value)
}

/// Construct a Rust integer literal expression.
#[must_use]
pub fn int_lit<T: Display>(value: T) -> Expr {
    Expr::LitInt(value.to_string())
}

/// Construct a Rust path expression (e.g. `architectura_core::BinOp::Add` or `None`).
#[must_use]
pub fn path(value: impl Into<String>) -> Expr {
    Expr::Path(value.into())
}

/// Construct a qualified enum variant or associated path (`<ty>::<variant>`).
#[must_use]
pub fn path_variant(type_path: &str, variant: &str) -> Expr {
    Expr::Path(format!("{type_path}::{variant}"))
}

/// Construct a shared reference expression (`&<expr>`).
#[must_use]
pub fn ref_expr(inner: impl Into<Expr>) -> Expr {
    Expr::Ref(Box::new(inner.into()))
}

/// Construct `Some(<inner>)`.
#[must_use]
pub fn some_expr(inner: impl Into<Expr>) -> Expr {
    TupleCallExpr::new("Some").arg(inner).into()
}

/// Construct `None`.
#[must_use]
pub fn none_expr() -> Expr {
    path("None")
}

/// Construct `Some(<inner>)` or `None`.
#[must_use]
pub fn opt_expr(value: Option<Expr>) -> Expr {
    match value {
        Some(inner) => some_expr(inner),
        None => none_expr(),
    }
}

/// Builder for struct literal expressions (`Path { field: value, ... }`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructExpr {
    path: String,
    fields: Vec<(String, Expr)>,
    multiline: bool,
}

impl StructExpr {
    #[must_use]
    pub fn new(struct_path: impl Into<String>) -> Self {
        Self {
            path: struct_path.into(),
            fields: Vec::new(),
            multiline: false,
        }
    }

    #[must_use]
    pub fn field(mut self, name: impl Into<String>, value: impl Into<Expr>) -> Self {
        self.fields.push((name.into(), value.into()));
        self
    }

    #[must_use]
    pub const fn multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    #[must_use]
    pub fn build(self) -> Expr {
        Expr::Struct(self)
    }

    fn write_to(&self, out: &mut String, indent: usize) {
        out.push_str(&self.path);
        if self.fields.is_empty() {
            out.push_str(" {}");
            return;
        }
        if self.multiline {
            out.push_str(" {\n");
            for (name, value) in &self.fields {
                push_indent(out, indent + 1);
                out.push_str(name);
                out.push_str(": ");
                value.write_to(out, indent + 1);
                out.push_str(",\n");
            }
            push_indent(out, indent);
            out.push('}');
        } else {
            out.push_str(" { ");
            for (idx, (name, value)) in self.fields.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(name);
                out.push_str(": ");
                value.write_to(out, indent);
            }
            out.push_str(" }");
        }
    }
}

impl From<StructExpr> for Expr {
    fn from(value: StructExpr) -> Self {
        Self::Struct(value)
    }
}

/// Builder for tuple-variant or function-call expressions (`Callee(arg0, arg1)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TupleCallExpr {
    callee: String,
    args: Vec<Expr>,
    multiline: bool,
}

impl TupleCallExpr {
    #[must_use]
    pub fn new(callee: impl Into<String>) -> Self {
        Self {
            callee: callee.into(),
            args: Vec::new(),
            multiline: false,
        }
    }

    #[must_use]
    pub fn arg(mut self, value: impl Into<Expr>) -> Self {
        self.args.push(value.into());
        self
    }

    #[must_use]
    pub fn args<I>(mut self, values: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Expr>,
    {
        self.args.extend(values.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub const fn multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    #[must_use]
    pub fn build(self) -> Expr {
        Expr::TupleCall(self)
    }

    fn write_to(&self, out: &mut String, indent: usize) {
        out.push_str(&self.callee);
        if self.args.is_empty() {
            out.push_str("()");
            return;
        }
        if self.multiline {
            out.push_str("(\n");
            for arg in &self.args {
                push_indent(out, indent + 1);
                arg.write_to(out, indent + 1);
                out.push_str(",\n");
            }
            push_indent(out, indent);
            out.push(')');
        } else {
            out.push('(');
            for (idx, arg) in self.args.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                arg.write_to(out, indent);
            }
            out.push(')');
        }
    }
}

impl From<TupleCallExpr> for Expr {
    fn from(value: TupleCallExpr) -> Self {
        Self::TupleCall(value)
    }
}

/// Builder for borrowed slice literal expressions (`&[...]`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SliceExpr {
    items: Vec<Expr>,
    multiline: bool,
    inline_trailing_comma: bool,
}

impl SliceExpr {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            multiline: false,
            inline_trailing_comma: false,
        }
    }

    #[must_use]
    pub fn item(mut self, value: impl Into<Expr>) -> Self {
        self.items.push(value.into());
        self
    }

    #[must_use]
    pub fn items<I>(mut self, values: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Expr>,
    {
        self.items.extend(values.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub const fn multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    #[must_use]
    pub const fn inline_trailing_comma(mut self, flag: bool) -> Self {
        self.inline_trailing_comma = flag;
        self
    }

    #[must_use]
    pub fn build(self) -> Expr {
        Expr::Slice(self)
    }

    fn write_to(&self, out: &mut String, indent: usize) {
        if self.items.is_empty() {
            out.push_str("&[]");
            return;
        }
        if self.multiline {
            out.push_str("&[\n");
            for item in &self.items {
                push_indent(out, indent + 1);
                item.write_to(out, indent + 1);
                out.push_str(",\n");
            }
            push_indent(out, indent);
            out.push(']');
        } else {
            out.push_str("&[");
            for (idx, item) in self.items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                item.write_to(out, indent);
            }
            if self.inline_trailing_comma {
                out.push_str(", ");
            }
            out.push(']');
        }
    }
}

impl From<SliceExpr> for Expr {
    fn from(value: SliceExpr) -> Self {
        Self::Slice(value)
    }
}

/// Builder for tuple literal expressions (`(a, b)`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TupleExpr {
    items: Vec<Expr>,
    multiline: bool,
}

impl TupleExpr {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            multiline: false,
        }
    }

    #[must_use]
    pub fn item(mut self, value: impl Into<Expr>) -> Self {
        self.items.push(value.into());
        self
    }

    #[must_use]
    pub const fn multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    #[must_use]
    pub fn build(self) -> Expr {
        Expr::Tuple(self)
    }

    fn write_to(&self, out: &mut String, indent: usize) {
        if self.items.is_empty() {
            out.push_str("()");
            return;
        }
        if self.multiline {
            out.push_str("(\n");
            for item in &self.items {
                push_indent(out, indent + 1);
                item.write_to(out, indent + 1);
                out.push_str(",\n");
            }
            push_indent(out, indent);
            out.push(')');
        } else {
            out.push('(');
            for (idx, item) in self.items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                item.write_to(out, indent);
            }
            if self.items.len() == 1 {
                out.push(',');
            }
            out.push(')');
        }
    }
}

impl From<TupleExpr> for Expr {
    fn from(value: TupleExpr) -> Self {
        Self::Tuple(value)
    }
}

/// Builder for chained method calls (`receiver.foo(a).bar().baz(b, c)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MethodChain {
    receiver: Box<Expr>,
    calls: Vec<(String, Vec<Expr>)>,
}

impl MethodChain {
    #[must_use]
    pub fn new(receiver: impl Into<Expr>) -> Self {
        Self {
            receiver: Box::new(receiver.into()),
            calls: Vec::new(),
        }
    }

    #[must_use]
    pub fn call0(self, method: impl Into<String>) -> Self {
        self.call(method, std::iter::empty::<Expr>())
    }

    #[must_use]
    pub fn call1(self, method: impl Into<String>, arg: impl Into<Expr>) -> Self {
        self.call(method, std::iter::once(arg.into()))
    }

    #[must_use]
    pub fn call<I>(mut self, method: impl Into<String>, args: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Expr>,
    {
        self.calls
            .push((method.into(), args.into_iter().map(Into::into).collect()));
        self
    }

    #[must_use]
    pub fn build(self) -> Expr {
        Expr::Chain(self)
    }

    fn write_to(&self, out: &mut String, indent: usize) {
        self.receiver.write_to(out, indent);
        for (method, args) in &self.calls {
            out.push('.');
            out.push_str(method);
            out.push('(');
            for (idx, arg) in args.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                arg.write_to(out, indent);
            }
            out.push(')');
        }
    }
}

impl From<MethodChain> for Expr {
    fn from(value: MethodChain) -> Self {
        Self::Chain(value)
    }
}

/// Indentation-aware writer for Rust source files and items.
#[derive(Clone, Debug, Default)]
pub struct RustWriter {
    out: String,
    indent: usize,
}

impl RustWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn finish(self) -> String {
        self.out
    }

    pub fn blank_line(&mut self) {
        self.out.push('\n');
    }

    pub fn line(&mut self, text: &str) {
        if text.is_empty() {
            self.out.push('\n');
        } else {
            push_indent(&mut self.out, self.indent);
            self.out.push_str(text);
            self.out.push('\n');
        }
    }

    /// Emit inner `//!` module doc comments (supports multi-line text).
    pub fn inner_doc(&mut self, text: &str) {
        for line in text.lines() {
            push_indent(&mut self.out, self.indent);
            if line.is_empty() {
                self.out.push_str("//!\n");
            } else {
                self.out.push_str("//! ");
                self.out.push_str(line);
                self.out.push('\n');
            }
        }
    }

    /// Emit `#![allow(...)]`.
    pub fn inner_allow(&mut self, lints: &[&str]) {
        push_indent(&mut self.out, self.indent);
        self.out.push_str("#![allow(");
        for (idx, lint) in lints.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(", ");
            }
            self.out.push_str(lint);
        }
        self.out.push_str(")]\n");
    }

    /// Emit outer `///` doc comments (supports multi-line text).
    pub fn doc_comment(&mut self, text: &str) {
        for line in text.lines() {
            push_indent(&mut self.out, self.indent);
            if line.is_empty() {
                self.out.push_str("///\n");
            } else {
                self.out.push_str("/// ");
                self.out.push_str(line);
                self.out.push('\n');
            }
        }
    }

    /// Emit an outer attribute `#[<attr>]`.
    pub fn attr(&mut self, attr: &str) {
        push_indent(&mut self.out, self.indent);
        self.out.push_str("#[");
        self.out.push_str(attr);
        self.out.push_str("]\n");
    }

    /// Emit a `use <path>;` declaration.
    pub fn use_decl(&mut self, path: &str) {
        push_indent(&mut self.out, self.indent);
        self.out.push_str("use ");
        self.out.push_str(path);
        self.out.push_str(";\n");
    }

    /// Emit `<vis>const <name>: <ty> = <value>;`.
    pub fn const_item(&mut self, vis: Visibility, name: &Ident, ty: &str, value: &Expr) {
        push_indent(&mut self.out, self.indent);
        let _ = write!(self.out, "{}const {name}: {ty} = ", vis.prefix());
        value.write_to(&mut self.out, self.indent);
        self.out.push_str(";\n");
    }

    /// Emit `<vis>static <name>: <ty> = <value>;`.
    pub fn static_item(&mut self, vis: Visibility, name: &Ident, ty: &str, value: &Expr) {
        push_indent(&mut self.out, self.indent);
        let _ = write!(self.out, "{}static {name}: {ty} = ", vis.prefix());
        value.write_to(&mut self.out, self.indent);
        self.out.push_str(";\n");
    }

    /// Emit `pub fn <name><signature_rest> { ... }`.
    pub fn pub_fn(
        &mut self,
        name: &Ident,
        signature_rest: &str,
        body: impl FnOnce(&mut RustWriter),
    ) {
        push_indent(&mut self.out, self.indent);
        let _ = writeln!(self.out, "pub fn {name}{signature_rest} {{");
        self.indent += 1;
        body(self);
        self.indent -= 1;
        push_indent(&mut self.out, self.indent);
        self.out.push_str("}\n");
    }

    /// Emit `pub mod <name> { ... }`.
    pub fn pub_mod(&mut self, name: &Ident, body: impl FnOnce(&mut RustWriter)) {
        push_indent(&mut self.out, self.indent);
        let _ = writeln!(self.out, "pub mod {name} {{");
        self.indent += 1;
        body(self);
        self.indent -= 1;
        push_indent(&mut self.out, self.indent);
        self.out.push_str("}\n");
    }

    /// Emit a `match <scrutinee> { ... }` block.
    pub fn match_block(&mut self, scrutinee: &str, arms: impl FnOnce(&mut MatchWriter<'_>)) {
        push_indent(&mut self.out, self.indent);
        let _ = writeln!(self.out, "match {scrutinee} {{");
        self.indent += 1;
        let mut mw = MatchWriter { writer: self };
        arms(&mut mw);
        self.indent -= 1;
        push_indent(&mut self.out, self.indent);
        self.out.push_str("}\n");
    }

    /// Emit an expression statement or tail expression at the current indent.
    pub fn expr_line(&mut self, expr: &Expr) {
        push_indent(&mut self.out, self.indent);
        expr.write_to(&mut self.out, self.indent);
        self.out.push('\n');
    }
}

/// Arm writer for [`RustWriter::match_block`].
pub struct MatchWriter<'a> {
    writer: &'a mut RustWriter,
}

impl MatchWriter<'_> {
    /// Emit `<pattern> => <value>,`.
    pub fn arm(&mut self, pattern: &str, value: &Expr) {
        push_indent(&mut self.writer.out, self.writer.indent);
        self.writer.out.push_str(pattern);
        self.writer.out.push_str(" => ");
        value.write_to(&mut self.writer.out, self.writer.indent);
        self.writer.out.push_str(",\n");
    }

    /// Emit `"<literal>" => <value>,`.
    pub fn str_arm(&mut self, literal: &str, value: &Expr) {
        push_indent(&mut self.writer.out, self.writer.indent);
        write_rust_str(&mut self.writer.out, literal);
        self.writer.out.push_str(" => ");
        value.write_to(&mut self.writer.out, self.writer.indent);
        self.writer.out.push_str(",\n");
    }

    /// Emit `_ => <value>,`.
    pub fn wildcard(&mut self, value: &Expr) {
        self.arm("_", value);
    }
}

fn push_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn write_rust_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_rust_char(out: &mut String, value: char) {
    out.push('\'');
    match value {
        '\'' => out.push_str("\\'"),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\0' => out.push_str("\\0"),
        c if c.is_control() => {
            let _ = write!(out, "\\u{{{:x}}}", c as u32);
        }
        c => out.push(c),
    }
    out.push('\'');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ident_validation_and_keyword_escaping() {
        assert_eq!(Ident::try_new("KANDB").unwrap().as_str(), "KANDB");
        assert_eq!(Ident::try_new("move").unwrap().as_str(), "r#move");
        assert_eq!(Ident::try_new("gen").unwrap().as_str(), "r#gen");
        assert_eq!(Ident::try_new("crate").unwrap().as_str(), "crate_");
        assert_eq!(Ident::try_new("self").unwrap().as_str(), "self_");
        assert_eq!(Ident::try_new("Self").unwrap().as_str(), "Self_");
        assert_eq!(Ident::try_new("super").unwrap().as_str(), "super_");

        assert!(Ident::try_new("").is_err());
        assert!(Ident::try_new("_").is_err());
        assert!(Ident::try_new("1abc").is_err());
        assert!(Ident::try_new("a-b").is_err());

        assert_eq!(Ident::from_asem("1abc-x").as_str(), "_1abc_x");
        assert_eq!(
            Ident::from_asem("move").to_ascii_uppercase().as_str(),
            "MOVE"
        );
        assert_eq!(
            Ident::from_asem("move").with_suffix("_KEY").as_str(),
            "move_KEY"
        );
        assert_eq!(
            Ident::sanitize_prefixed("FORM_", "MOV.r64/rm64").as_str(),
            "FORM_MOV_r64_rm64"
        );
    }

    #[test]
    fn nested_structs_slices_and_escaping() {
        let expr: Expr = StructExpr::new("Outer")
            .multiline(true)
            .field("name", str_lit("a\"b\\c\n\t'"))
            .field("sep", char_lit('\''))
            .field("flag", bool_lit(true))
            .field("count", int_lit(42))
            .field(
                "items",
                SliceExpr::new()
                    .multiline(true)
                    .item(
                        StructExpr::new("Inner")
                            .field("op", path_variant("BinOp", "Add"))
                            .build(),
                    )
                    .item(TupleCallExpr::new("Wrap").arg(int_lit(7)).build()),
            )
            .build();

        let expected = "\
Outer {
    name: \"a\\\"b\\\\c\\n\\t'\",
    sep: '\\'',
    flag: true,
    count: 42,
    items: &[
        Inner { op: BinOp::Add },
        Wrap(7),
    ],
}";
        assert_eq!(expr.render(), expected);
    }

    #[test]
    fn method_chain_match_and_writer_items() {
        let mut w = RustWriter::new();
        w.inner_doc("Generated module.\nSecond line.");
        w.inner_allow(&["clippy::all", "dead_code"]);
        w.blank_line();
        w.use_decl("architectura_core::SemProgram");
        w.blank_line();
        let sym = Ident::try_new("move").unwrap();
        let prog = MethodChain::new(
            TupleCallExpr::new("SemProgram::new")
                .multiline(true)
                .arg(int_lit(2))
                .arg(
                    SliceExpr::new()
                        .multiline(true)
                        .item(path("Return(FallThrough)")),
                )
                .build(),
        )
        .call1("with_identity", str_lit("id"))
        .call0("with_preserved_form")
        .build();
        w.static_item(Visibility::Pub, &sym, "SemProgram", &prog);
        w.blank_line();
        w.pub_fn(
            &Ident::try_new("program_for").unwrap(),
            "(mnemonic: &str) -> Option<&'static SemProgram>",
            |f| {
                f.match_block("mnemonic", |m| {
                    m.str_arm("MOV", &some_expr(ref_expr(sym.clone())));
                    m.wildcard(&none_expr());
                });
            },
        );

        let expected = "\
//! Generated module.
//! Second line.
#![allow(clippy::all, dead_code)]

use architectura_core::SemProgram;

pub static r#move: SemProgram = SemProgram::new(
    2,
    &[
        Return(FallThrough),
    ],
).with_identity(\"id\").with_preserved_form();

pub fn program_for(mnemonic: &str) -> Option<&'static SemProgram> {
    match mnemonic {
        \"MOV\" => Some(&r#move),
        _ => None,
    }
}
";
        assert_eq!(w.finish(), expected);
    }
}
