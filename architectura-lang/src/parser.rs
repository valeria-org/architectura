//! Recursive-descent parser: token stream -> [`crate::ast::File`].
//!
//! The grammar is small enough to parse by hand without a generator. Contextual
//! keywords (`language`, `template`, `program`, `read`, `binop`, ...) are lexed
//! as identifiers and recognized here, so the lexer stays free of language
//! policy. Every production reports the first error it cannot recover from with a
//! source span pointing at the offending token.

mod stack_effect;

use crate::ast::{
    AtomicCmpxchgStmt, AtomicEventDecl, ChoiceDecl, CommitStmt, CompoundMemberDecl,
    CompoundRoleDecl, ControlEffect, ControlStmt, ControlTarget, DecodedOperandRef, EmitFlagsStmt,
    ExpandStmt, FaultDecl, FaultStmt, FenceRequestKind, FenceStmt, File, FinishEffect, FinishStmt,
    FlagArm, FlagArmTarget, FlagExpr, FlagRoles, FlagsStmt, ForSource, FormAddressEncodingDecl,
    FormDecl, FormEvexBDecl, FormFixedOperandDecl, FormImmediateEncodingDecl,
    FormImplicitOperandDecl, FormMaskDecoratorDecl, FormMemoryEffectDecl, FormMemoryTargetDecl,
    FormMvexOperandDecl, FormOperandDecl, FormOperandEncodingAlternativeDecl, FormPrefixesDecl,
    FormRegisterWriteDecl, FormUpperLaneWriteDecl, FormValueExtensionDecl, FormVsibAddressDecl,
    FragmentArg, FragmentDecl, Item, LanguageHeader, LetStmt, MemoryContractAst, MetaExpr,
    MetaKind, OpaqueIntrinsicDecl, OpaqueIntrinsicStmt, OpaqueRegisterEffectDecl,
    OpaqueRegisterTargetDecl, PatternDecl, PhaseStmt, PredExpr, ProbeWriteStmt, ProgramDecl,
    ProgressStmt, RegIndexAst, RegisterDecl, RegisterFieldDecl, RoundMode, RoundSource, RouteKind,
    Rvalue, Spanned, StaticForStmt, StaticIfStmt, StatusBinding, Stmt, StoreCondStmt,
    StoreExclStmt, StoreStmt, StructuredStmt, SubprogramDecl, TemplateDecl, TransactionStmt,
    TypeParam, ValueMetaType, ValueParam, VectorTableLookupStmt, WhenStmt, WriteDecodedRegStmt,
    WriteFieldStmt, WriteFlagStmt, WriteHookDecl, WriteMaskedStmt, WriteRegStmt, WriteStmt,
    WriteWriteMaskStmt, WritebackStmt,
};
use crate::diag::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};

pub fn parse(tokens: &[Token]) -> Result<File, Diagnostic> {
    let mut parser = Parser {
        tokens,
        position: 0,
        pre_stmts: Vec::new(),
        next_tmp_id: 0,
    };
    parser.parse_file()
}

struct Parser<'a> {
    tokens: &'a [Token],
    position: usize,
    pre_stmts: Vec<Stmt>,
    next_tmp_id: usize,
}

/// The `@revision(n)` / `@slots(n)` / `@identity("…")` / `@no_hoist` /
/// `@exact` / `@fidelity(…)` / `@preserve_form` / `@lint` / `@allow(…)`
/// annotations on a declaration.
#[derive(Default)]
struct DeclAnnotations {
    revision: Option<Spanned<i64>>,
    slots: Option<Spanned<i64>>,
    identity: Option<Spanned<String>>,
    no_hoist: Option<Span>,
    exact: Option<Span>,
    fidelity: Option<Spanned<architectura_core::ProgramFidelity>>,
    preserve_form: Option<Span>,
    lint: Option<Span>,
    allows: Vec<Spanned<String>>,
}

/// Which annotations a declaration kind accepts.
#[derive(Clone, Copy)]
struct AnnotationSites {
    revision: bool,
    slots: bool,
    identity: bool,
    no_hoist: bool,
    exact: bool,
    fidelity: bool,
    preserve_form: bool,
    lint: bool,
    allow: bool,
}

impl AnnotationSites {
    const PATTERN: Self = Self {
        revision: true,
        slots: true,
        identity: true,
        no_hoist: true,
        exact: true,
        fidelity: true,
        preserve_form: true,
        lint: true,
        allow: true,
    };
    const PROGRAM: Self = Self {
        revision: false,
        slots: true,
        identity: true,
        no_hoist: true,
        exact: true,
        fidelity: true,
        preserve_form: true,
        lint: true,
        allow: true,
    };
    const TEMPLATE: Self = Self {
        revision: false,
        slots: false,
        identity: true,
        no_hoist: true,
        exact: true,
        fidelity: true,
        preserve_form: true,
        lint: true,
        allow: true,
    };
    const SUBPROGRAM: Self = Self {
        revision: false,
        slots: true,
        identity: false,
        no_hoist: false,
        exact: false,
        fidelity: false,
        preserve_form: false,
        lint: false,
        allow: true,
    };
    const FORM: Self = Self {
        revision: false,
        slots: false,
        identity: false,
        no_hoist: false,
        exact: false,
        fidelity: false,
        preserve_form: false,
        lint: false,
        allow: true,
    };

    fn expected(self) -> String {
        let mut names = Vec::new();
        if self.revision {
            names.push("`@revision(n)`");
        }
        if self.slots {
            names.push("`@slots(n)`");
        }
        if self.identity {
            names.push("`@identity(\"…\")`");
        }
        if self.no_hoist {
            names.push("`@no_hoist`");
        }
        if self.exact {
            names.push("`@exact`");
        }
        if self.fidelity {
            names.push("`@fidelity(exact, …)`");
        }
        if self.preserve_form {
            names.push("`@preserve_form`");
        }
        if self.lint {
            names.push("`@lint`");
        }
        if self.allow {
            names.push("`@allow(…)`");
        }
        names.join(", ")
    }
}

impl Parser<'_> {
    fn peek(&self) -> &Token {
        &self.tokens[self.position.min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(self.position + offset).min(self.tokens.len() - 1)]
    }

    fn fresh_tmp(&mut self, span: Span) -> Spanned<String> {
        let id = self.next_tmp_id;
        self.next_tmp_id += 1;
        // Retain the hidden-name prefix, but separate it from the ID with
        // punctuation so a source binding cannot capture this temporary.
        Spanned::new(format!("__asem_#tmp_{id}"), span)
    }

    fn desugar_rvalue(&mut self, rvalue: Rvalue) -> Spanned<String> {
        let span = rvalue.span();
        let tmp = self.fresh_tmp(span);
        self.pre_stmts.push(Stmt::Let(LetStmt {
            name: tmp.clone(),
            slot: None,
            value: rvalue,
            span,
        }));
        tmp
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> Result<(), Diagnostic> {
        let saved = std::mem::take(&mut self.pre_stmts);
        let stmt = self.parse_stmt()?;
        let emitted = std::mem::replace(&mut self.pre_stmts, saved);
        out.extend(emitted);
        out.push(stmt);
        Ok(())
    }

    fn bump(&mut self) -> &Token {
        let token = &self.tokens[self.position.min(self.tokens.len() - 1)];
        if self.position < self.tokens.len() - 1 {
            self.position += 1;
        }
        token
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Eof)
    }

    fn error(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(span, message)
    }

    fn expect(&mut self, expected: &TokenKind, context: &str) -> Result<Span, Diagnostic> {
        let token = self.peek();
        if &token.kind == expected {
            let span = token.span;
            self.bump();
            Ok(span)
        } else {
            Err(self.error(
                token.span,
                format!(
                    "expected {} {}, found {}",
                    describe_kind(expected),
                    context,
                    token.describe()
                ),
            ))
        }
    }

    /// Consume any identifier, returning its text and span.
    fn expect_ident(&mut self, context: &str) -> Result<Spanned<String>, Diagnostic> {
        let token = self.peek();
        if let TokenKind::Ident(name) = &token.kind {
            let spanned = Spanned::new(name.clone(), token.span);
            self.bump();
            Ok(spanned)
        } else {
            Err(self.error(
                token.span,
                format!("expected {context}, found {}", token.describe()),
            ))
        }
    }

    /// Consume a left-hand binding target: an identifier, or a value-array element
    /// `NAME[INDEX]` whose meta-expression index folds to a constant at lowering.
    fn expect_binding_name(&mut self, context: &str) -> Result<Spanned<String>, Diagnostic> {
        let name = self.expect_ident(context)?;
        if !matches!(self.peek().kind, TokenKind::LBracket) {
            return Ok(name);
        }
        self.bump();
        let index = self.parse_meta_expr()?;
        let end = self.expect(&TokenKind::RBracket, "after a value-array index")?;
        Ok(Spanned::new(
            value_element_name(&name.node, &index),
            name.span.to(end),
        ))
    }

    /// Whether the current position unambiguously begins an inline `Rvalue`
    /// when encountered in a value-argument position.
    fn starts_inline_rvalue(&self) -> bool {
        let TokenKind::Ident(head) = &self.peek().kind else {
            return false;
        };
        let next = &self.peek_at(1).kind;
        match head.as_str() {
            "const" => matches!(
                next,
                TokenKind::Int(_) | TokenKind::Ident(_) | TokenKind::Tilde
            ),
            "read" => matches!(
                next,
                TokenKind::Ident(k)
                    if matches!(
                        k.as_str(),
                        "operand" | "vector" | "reg" | "flag" | "field" | "write_mask" | "decoded"
                    )
            ),
            "choose" => matches!(next, TokenKind::Ident(_)),
            "with" => {
                matches!(next, TokenKind::Ident(_))
                    && matches!(self.peek_at(2).kind, TokenKind::LBracket)
            }
            "effective_address" | "effective_offset" | "memory_base" | "memory_index" => {
                self.is_keyword_at(1, "operand")
            }
            "operand_guest_base" => self.is_keyword_at(1, "operand"),
            "eval_cond" => matches!(next, TokenKind::Ident(_)),
            "binop" | "unop" | "cmp" | "extend" | "lut" | "atomic_rmw" | "segment_address"
            | "vec_binop" | "vec_unop" | "vec_compare" | "vec_reduce" | "vec_shift_var"
            | "vec_resize" | "funnel_shift" | "vec_funnel_shift" | "fp_binop" | "fp_binop_ex"
            | "fp_unop" | "fp_unop_ex" | "fp_compare" | "fp_to_int" | "fp_to_int_ex"
            | "int_to_fp" | "int_to_fp_ex" | "vec_fp_binop" | "vec_fp_binop_ex" | "vec_fp_unop"
            | "vec_fp_unop_ex" | "vec_fp_compare" | "vec_fp_to_int" | "vec_fp_to_int_ex"
            | "vec_int_to_fp" | "vec_int_to_fp_ex" => {
                matches!(next, TokenKind::Ident(_))
                    && matches!(self.peek_at(2).kind, TokenKind::LParen)
            }
            "load" | "load_cond" if self.is_keyword_at(1, "linear") => true,
            "select" | "resize" | "snapshot" | "zext" | "sext" | "trunc" | "load" | "load_cond"
            | "load_try" | "load_excl" | "vec_broadcast" | "vec_extract" | "vec_insert"
            | "vec_blend" | "fp_fma" | "fp_fma_ex" | "fp_convert" | "fp_convert_ex"
            | "vec_fp_fma" | "vec_fp_fma_ex" | "vec_fp_convert_ex" => {
                matches!(next, TokenKind::LParen)
            }
            _ => false,
        }
    }

    /// Parse comma-separated arguments of a fragment call (`expand f(...)` or
    /// inline `f(...)`), allowing parenthesized or inline value expressions to
    /// desugar into temporary slots before the expansion.
    fn parse_fragment_call_args(&mut self) -> Result<Vec<FragmentArg>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before fragment arguments")?;
        let mut args = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            let inout =
                self.is_keyword("inout") && matches!(self.peek_at(1).kind, TokenKind::Ident(_));
            let value = if inout {
                self.bump();
                MetaExpr::Name(self.expect_binding_name("a caller binding after `inout`")?)
            } else if matches!(self.peek().kind, TokenKind::LParen) || self.starts_inline_rvalue() {
                MetaExpr::Name(self.expect_value("a fragment value argument")?)
            } else {
                self.parse_meta_expr()?
            };
            args.push(FragmentArg { value, inout });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in fragment arguments",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after fragment arguments")?;
        Ok(args)
    }

    fn parse_select_arm(&mut self, context: &str) -> Result<Spanned<String>, Diagnostic> {
        let start = self.pre_stmts.len();
        let result = self.expect_value(context)?;
        if self.pre_stmts.len() != start {
            let body = self.pre_stmts.split_off(start);
            self.pre_stmts.push(Stmt::SelectArm {
                body,
                span: result.span,
            });
        }
        Ok(result)
    }

    /// Consume a value expression: an identifier, a value-array element `NAME[INDEX]`,
    /// a bit-slice `NAME[HI:LO]` / `NAME[REG.FIELD]`, a parenthesized `( <rvalue> )`,
    /// an inline pure rvalue (`const`, `binop`, `unop`, `cmp`, `zext`, ...), or a
    /// single-output hygienic fragment call `frag(args...)`.
    fn expect_value(&mut self, context: &str) -> Result<Spanned<String>, Diagnostic> {
        if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            let result = if self.starts_inline_rvalue() {
                let rvalue = self.parse_rvalue()?;
                self.desugar_rvalue(rvalue)
            } else {
                self.expect_value(context)?
            };
            self.expect(&TokenKind::RParen, "to close parenthesized expression")?;
            return Ok(result);
        }
        if self.starts_inline_rvalue() {
            let rvalue = self.parse_rvalue()?;
            return Ok(self.desugar_rvalue(rvalue));
        }
        let name = self.expect_ident(context)?;
        if matches!(self.peek().kind, TokenKind::LParen) {
            let args = self.parse_fragment_call_args()?;
            let end = self.previous_span();
            let span = name.span.to(end);
            let tmp = self.fresh_tmp(span);
            self.pre_stmts.push(Stmt::Expand(ExpandStmt {
                name,
                args: Some(args),
                outputs: vec![(tmp.clone(), None)],
                span,
            }));
            return Ok(tmp);
        }
        if !matches!(self.peek().kind, TokenKind::LBracket) {
            return Ok(name);
        }
        self.parse_bracketed_value_suffix(name)
    }

    /// After `name` when `[` is next: parse either `name[REG.FIELD]`, `name[hi:lo]`,
    /// or a 1-D value-array element `name[index]`.
    fn parse_bracketed_value_suffix(
        &mut self,
        name: Spanned<String>,
    ) -> Result<Spanned<String>, Diagnostic> {
        self.bump(); // `[`
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_at(1).kind, TokenKind::Dot)
        {
            let reg = self.expect_ident("a register name in bitfield slice")?;
            self.expect(&TokenKind::Dot, "after register name in bitfield slice")?;
            let field = self.expect_ident("a field name after `.`")?;
            let end = self.expect(&TokenKind::RBracket, "after bitfield slice")?;
            let span = name.span.to(end);
            let dummy = MetaExpr::Lit(Spanned::new(0, span));
            return Ok(self.desugar_rvalue(Rvalue::BitSlice {
                value: name,
                hi: dummy.clone(),
                lo: dummy,
                field: Some((reg, field)),
                span,
            }));
        }
        let first = self.parse_meta_expr()?;
        if matches!(self.peek().kind, TokenKind::Colon) {
            self.bump();
            let lo = self.parse_meta_expr()?;
            let end = self.expect(&TokenKind::RBracket, "after a bit-slice `[hi:lo]`")?;
            let span = name.span.to(end);
            return Ok(self.desugar_rvalue(Rvalue::BitSlice {
                value: name,
                hi: first,
                lo,
                field: None,
                span,
            }));
        }
        let end = self.expect(&TokenKind::RBracket, "after a value-array index")?;
        Ok(Spanned::new(
            value_element_name(&name.node, &first),
            name.span.to(end),
        ))
    }

    /// Consume an identifier that must equal `keyword`.
    fn expect_keyword(&mut self, keyword: &str) -> Result<Span, Diagnostic> {
        let token = self.peek();
        if let TokenKind::Ident(name) = &token.kind
            && name == keyword
        {
            let span = token.span;
            self.bump();
            return Ok(span);
        }
        Err(self.error(
            token.span,
            format!("expected keyword `{keyword}`, found {}", token.describe()),
        ))
    }

    fn is_keyword(&self, keyword: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(name) if name == keyword)
    }

    /// Whether the token `offset` positions ahead is the given keyword.
    fn is_keyword_at(&self, offset: usize, keyword: &str) -> bool {
        let index = (self.position + offset).min(self.tokens.len() - 1);
        matches!(&self.tokens[index].kind, TokenKind::Ident(name) if name == keyword)
    }

    fn expect_int(&mut self, context: &str) -> Result<Spanned<i64>, Diagnostic> {
        let token = self.peek();
        if let TokenKind::Int(value) = &token.kind {
            let spanned = Spanned::new(*value, token.span);
            self.bump();
            Ok(spanned)
        } else {
            Err(self.error(
                token.span,
                format!("expected {context}, found {}", token.describe()),
            ))
        }
    }

    fn expect_string(&mut self, context: &str) -> Result<Spanned<String>, Diagnostic> {
        let token = self.peek();
        if let TokenKind::Str(value) = &token.kind {
            let spanned = Spanned::new(value.clone(), token.span);
            self.bump();
            Ok(spanned)
        } else {
            Err(self.error(
                token.span,
                format!("expected {context}, found {}", token.describe()),
            ))
        }
    }

    fn parse_file(&mut self) -> Result<File, Diagnostic> {
        let language = self.parse_language_header()?;
        let module = self.parse_module()?;
        let mut imports = Vec::new();
        while self.is_keyword("import") {
            self.bump();
            imports.push(self.expect_string("an imported file path (`import \"file.asem\";`)")?);
            self.expect(&TokenKind::Semi, "after an `import`")?;
        }
        let mut lint = false;
        let mut allows = Vec::new();
        while matches!(self.peek().kind, TokenKind::At) {
            self.bump();
            let attr = self.expect_ident("`lint` or `allow` after `@`")?;
            match attr.node.as_str() {
                "lint" => {
                    lint = true;
                }
                "allow" => {
                    allows.extend(self.parse_allow_list()?);
                }
                other => {
                    return Err(self.error(
                        attr.span,
                        format!(
                            "unknown file annotation `@{other}`; expected `@lint` or `@allow(...)`"
                        ),
                    ));
                }
            }
            if matches!(self.peek().kind, TokenKind::Semi) {
                self.bump();
            }
        }
        let mut items = Vec::new();
        self.parse_top_level_items(&mut items)?;
        Ok(File {
            language,
            module,
            imports,
            lint,
            allows,
            items,
        })
    }

    fn parse_allow_list(&mut self) -> Result<Vec<Spanned<String>>, Diagnostic> {
        self.expect(&TokenKind::LParen, "after `@allow`")?;
        let mut allows = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            allows.push(self.expect_ident("a lint name inside `@allow(...)`")?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(self.peek().span, "expected `,` or `)` in `@allow(...)`"));
            }
        }
        self.expect(&TokenKind::RParen, "to close `@allow(...)`")?;
        Ok(allows)
    }

    fn parse_top_level_items(&mut self, items: &mut Vec<Item>) -> Result<(), Diagnostic> {
        while !self.at_eof() && !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.is_keyword("static") && self.is_keyword_at(1, "for") {
                self.expand_top_level_static_for(items)?;
            } else if self.is_keyword("static") && self.is_keyword_at(1, "if") {
                self.expand_top_level_static_if(items)?;
            } else {
                items.push(self.parse_item()?);
            }
        }
        Ok(())
    }

    fn expand_top_level_static_if(&mut self, items: &mut Vec<Item>) -> Result<(), Diagnostic> {
        self.expect_keyword("static")?;
        self.expect_keyword("if")?;
        let cond_expr = self.parse_meta_expr()?;
        let cond = eval_const_meta(&cond_expr)?;
        let then_tokens = self.capture_balanced_brace_tokens("top-level `static if`")?;
        let else_tokens = if self.is_keyword("else") {
            self.bump();
            Some(self.capture_balanced_brace_tokens("top-level `static if ... else`")?)
        } else {
            None
        };
        let chosen = if cond != 0 {
            Some(then_tokens)
        } else {
            else_tokens
        };
        if let Some(mut body_tokens) = chosen {
            body_tokens.push(Token {
                kind: TokenKind::Eof,
                span: self.previous_span(),
            });
            let mut sub = Parser {
                tokens: &body_tokens,
                position: 0,
                pre_stmts: Vec::new(),
                next_tmp_id: self.next_tmp_id,
            };
            sub.parse_top_level_items(items)?;
            self.next_tmp_id = sub.next_tmp_id;
        }
        Ok(())
    }

    fn expand_top_level_static_for(&mut self, items: &mut Vec<Item>) -> Result<(), Diagnostic> {
        self.expect_keyword("static")?;
        self.expect_keyword("for")?;
        let mut vars = Vec::new();
        let tuple_vars = if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            while !matches!(self.peek().kind, TokenKind::RParen) {
                vars.push(self.expect_ident("a loop parameter name")?.node);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(self.error(
                        self.peek().span,
                        "expected `,` or `)` in `static for` parameter tuple",
                    ));
                }
            }
            let close = self.expect(&TokenKind::RParen, "after `static for` parameter tuple")?;
            if vars.is_empty() {
                return Err(self.error(close, "`static for` tuple must bind at least one variable"));
            }
            true
        } else {
            vars.push(
                self.expect_ident("a loop variable after `static for`")?
                    .node,
            );
            false
        };
        self.expect_keyword("in")?;
        let close_delim = if matches!(self.peek().kind, TokenKind::LBracket) {
            self.bump();
            TokenKind::RBracket
        } else if matches!(self.peek().kind, TokenKind::LBrace) {
            self.bump();
            TokenKind::RBrace
        } else {
            return Err(self.error(
                self.peek().span,
                "expected `[` or `{` before top-level `static for` rows",
            ));
        };
        let mut rows: Vec<Vec<TokenKind>> = Vec::new();
        while self.peek().kind != close_delim {
            if self.at_eof() {
                return Err(self.error(self.peek().span, "unterminated `static for` row list"));
            }
            let mut row = Vec::with_capacity(vars.len());
            if tuple_vars {
                let row_start =
                    self.expect(&TokenKind::LParen, "before a `static for` tuple row")?;
                while !matches!(self.peek().kind, TokenKind::RParen) {
                    row.push(self.parse_macro_atom()?);
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.bump();
                    } else if !matches!(self.peek().kind, TokenKind::RParen) {
                        return Err(self.error(
                            self.peek().span,
                            "expected `,` or `)` inside a `static for` tuple row",
                        ));
                    }
                }
                let row_end = self.expect(&TokenKind::RParen, "after a `static for` tuple row")?;
                if row.len() != vars.len() {
                    return Err(self.error(
                        row_start.to(row_end),
                        format!(
                            "`static for` row has {} value(s), expected {}",
                            row.len(),
                            vars.len()
                        ),
                    ));
                }
            } else {
                row.push(self.parse_macro_atom()?);
            }
            rows.push(row);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if self.peek().kind != close_delim {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or closing delimiter in `static for` row list",
                ));
            }
        }
        let list_end = self.bump().span;
        if rows.is_empty() {
            return Err(self.error(list_end, "top-level `static for` requires at least one row"));
        }
        let body_tokens = self.capture_balanced_brace_tokens("top-level `static for`")?;
        let end_span = self.previous_span();

        for row in &rows {
            let mut substituted = Vec::with_capacity(body_tokens.len() + 1);
            for tok in &body_tokens {
                let kind = match &tok.kind {
                    TokenKind::Ident(ident) => {
                        if let Some(pos) = vars.iter().position(|v| v == ident) {
                            row[pos].clone()
                        } else if ident.contains("${") {
                            TokenKind::Ident(interpolate_macro_text(ident, &vars, row))
                        } else {
                            TokenKind::Ident(ident.clone())
                        }
                    }
                    TokenKind::Str(text) => {
                        if text.contains("${") {
                            TokenKind::Str(interpolate_macro_text(text, &vars, row))
                        } else {
                            TokenKind::Str(text.clone())
                        }
                    }
                    other => other.clone(),
                };
                substituted.push(Token {
                    kind,
                    span: tok.span,
                });
            }
            substituted.push(Token {
                kind: TokenKind::Eof,
                span: end_span,
            });
            let mut sub = Parser {
                tokens: &substituted,
                position: 0,
                pre_stmts: Vec::new(),
                next_tmp_id: self.next_tmp_id,
            };
            sub.parse_top_level_items(items)?;
            self.next_tmp_id = sub.next_tmp_id;
        }
        Ok(())
    }

    fn parse_macro_atom(&mut self) -> Result<TokenKind, Diagnostic> {
        let token = self.peek().clone();
        match token.kind {
            TokenKind::Ident(_) | TokenKind::Int(_) | TokenKind::Str(_) => {
                self.bump();
                Ok(token.kind)
            }
            _ => Err(self.error(
                token.span,
                format!(
                    "expected an identifier, integer, or string in `static for` row, found {}",
                    token.describe()
                ),
            )),
        }
    }

    fn capture_balanced_brace_tokens(&mut self, context: &str) -> Result<Vec<Token>, Diagnostic> {
        let open = self.expect(&TokenKind::LBrace, &format!("before {context} body"))?;
        let mut depth = 1usize;
        let mut out = Vec::new();
        while depth > 0 {
            if self.at_eof() {
                return Err(self.error(open, format!("unterminated {context} body")));
            }
            let tok = self.bump().clone();
            match tok.kind {
                TokenKind::LBrace => {
                    depth += 1;
                    out.push(tok);
                }
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth > 0 {
                        out.push(tok);
                    }
                }
                _ => out.push(tok),
            }
        }
        Ok(out)
    }

    fn parse_language_header(&mut self) -> Result<LanguageHeader, Diagnostic> {
        self.expect_keyword("language")?;
        let dialect = self.expect_ident("the dialect name (e.g. `asem`)")?;
        let token = self.peek();
        let version = match &token.kind {
            TokenKind::Version(text) => {
                let spanned = Spanned::new(text.clone(), token.span);
                self.bump();
                spanned
            }
            TokenKind::Int(value) => {
                let spanned = Spanned::new(value.to_string(), token.span);
                self.bump();
                spanned
            }
            _ => {
                return Err(self.error(
                    token.span,
                    format!("expected a version literal, found {}", token.describe()),
                ));
            }
        };
        self.expect(&TokenKind::Semi, "after the language header")?;
        Ok(LanguageHeader { dialect, version })
    }

    fn parse_module(&mut self) -> Result<Spanned<String>, Diagnostic> {
        let start = self.expect_keyword("module")?;
        let mut name = String::new();
        let first = self.expect_ident("a module path segment")?;
        name.push_str(&first.node);
        let mut end = first.span;
        while matches!(self.peek().kind, TokenKind::Dot) {
            self.bump();
            let segment = self.expect_ident("a module path segment after `.`")?;
            name.push('.');
            name.push_str(&segment.node);
            end = segment.span;
        }
        self.expect(&TokenKind::Semi, "after the module path")?;
        Ok(Spanned::new(name, start.to(end)))
    }

    fn parse_item(&mut self) -> Result<Item, Diagnostic> {
        if self.is_keyword("atomic") && self.is_keyword_at(1, "event") {
            Ok(Item::AtomicEvent(self.parse_atomic_event()?))
        } else if self.is_keyword("opaque") && self.is_keyword_at(1, "intrinsic") {
            Ok(Item::OpaqueIntrinsic(self.parse_opaque_intrinsic_decl()?))
        } else if self.is_keyword("template") {
            Ok(Item::Template(self.parse_template()?))
        } else if self.is_keyword("fragment") {
            Ok(Item::Fragment(self.parse_fragment()?))
        } else if self.is_keyword("program") {
            Ok(Item::Program(self.parse_program()?))
        } else if self.is_keyword("form") {
            Ok(Item::Form(Box::new(self.parse_form()?)))
        } else if self.is_keyword("pattern") {
            Ok(Item::Pattern(self.parse_pattern()?))
        } else if self.is_keyword("subprogram") {
            Ok(Item::Subprogram(self.parse_subprogram()?))
        } else if self.is_keyword("fault") {
            Ok(Item::Fault(self.parse_fault_decl()?))
        } else if self.is_keyword("register") {
            Ok(Item::Register(self.parse_register_decl()?))
        } else if self.is_keyword("choice") {
            Ok(Item::Choice(self.parse_choice_decl()?))
        } else if self.is_keyword("table") {
            Ok(Item::Table(self.parse_table_decl()?))
        } else if self.is_keyword("write_hook") {
            Ok(Item::WriteHook(Box::new(self.parse_write_hook()?)))
        } else {
            Err(self.error(
                self.peek().span,
                format!(
                    "expected an `atomic event`, `opaque intrinsic`, `template`, `fragment`, `program`, `form`, `pattern`, `subprogram`, `fault`, `register`, `choice`, `table`, or `write_hook` item, found {}",
                    self.peek().describe()
                ),
            ))
        }
    }

    fn parse_opaque_intrinsic_decl(&mut self) -> Result<OpaqueIntrinsicDecl, Diagnostic> {
        use architectura_core::{
            OpaqueInputRole, OpaqueIntrinsicIdentity, OpaqueIntrinsicSpec, OpaqueOutputContract,
            OpaqueOutputRole, OpaqueOutputState,
        };

        let start = self.expect_keyword("opaque")?;
        self.expect_keyword("intrinsic")?;
        let name = self.expect_ident("an opaque intrinsic declaration name")?;
        let brace = self.expect(&TokenKind::LBrace, "before the opaque intrinsic fields")?;
        let mut identity = None;
        let mut revision = None;
        let mut reason = None;
        let mut inputs = None;
        let mut default_input = None;
        let mut outputs = None;
        let mut default_output = None;
        let mut registers = None;
        let mut memory = None;
        let mut faults = None;
        let mut control = None;
        let mut choices = None;
        let mut volatile = None;
        let mut fidelity = None;

        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated `opaque intrinsic` declaration"));
            }
            let field = self.expect_ident("an opaque intrinsic field")?;
            self.expect(&TokenKind::Colon, "after an opaque intrinsic field")?;
            macro_rules! unique {
                ($slot:ident, $value:expr) => {{
                    if $slot.is_some() {
                        return Err(self.error(
                            field.span,
                            format!("duplicate opaque intrinsic field `{}`", field.node),
                        ));
                    }
                    $slot = Some($value);
                }};
            }
            match field.node.as_str() {
                "identity" => unique!(identity, self.expect_string("a quoted opaque identity")?),
                "revision" => unique!(revision, self.expect_int("an opaque contract revision")?),
                "reason" => unique!(reason, self.parse_opaque_reason()?),
                "inputs" => unique!(inputs, self.parse_opaque_inputs()?),
                "default_input" => unique!(default_input, self.parse_opaque_input_role()?),
                "outputs" => unique!(outputs, self.parse_opaque_outputs()?),
                "default_output" => unique!(default_output, self.parse_opaque_output_contract()?),
                "registers" => unique!(registers, self.parse_opaque_registers()?),
                "memory" => unique!(memory, self.parse_opaque_memory()?),
                "faults" => unique!(faults, self.parse_opaque_faults()?),
                "control" => unique!(control, self.parse_opaque_control()?),
                "choices" => unique!(choices, self.parse_opaque_choices()?),
                "volatile" => unique!(volatile, self.parse_bool("opaque volatility")?),
                "fidelity" => unique!(fidelity, self.parse_opaque_fidelity()?),
                other => {
                    return Err(self.error(
                        field.span,
                        format!("unknown opaque intrinsic field `{other}`"),
                    ));
                }
            }
            self.expect(&TokenKind::Semi, "after an opaque intrinsic field")?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the opaque intrinsic")?;
        macro_rules! required {
            ($value:ident) => {
                $value.ok_or_else(|| {
                    self.error(
                        name.span,
                        concat!(
                            "opaque intrinsic is missing required field `",
                            stringify!($value),
                            "`"
                        ),
                    )
                })?
            };
        }
        let revision = required!(revision);
        let revision = u32::try_from(revision.node).map_err(|_| {
            self.error(
                revision.span,
                format!(
                    "opaque revision {} is out of range (expected 0..=u32::MAX)",
                    revision.node
                ),
            )
        })?;
        let input_roles = required!(inputs);
        let output_contracts = required!(outputs);
        let registers_decl = required!(registers);
        let spec = OpaqueIntrinsicSpec {
            identity: OpaqueIntrinsicIdentity {
                name: required!(identity).node,
                revision,
            },
            reason: required!(reason),
            default_input_role: default_input.unwrap_or(OpaqueInputRole::Value),
            input_roles,
            default_output: default_output.unwrap_or(OpaqueOutputContract {
                role: OpaqueOutputRole::Value,
                state: OpaqueOutputState::Unknown,
            }),
            outputs: output_contracts,
            // Placeholder: named-register targets can only be resolved once the
            // compile-time register environment is known. `lower_file`
            // overwrites this from `registers_decl` before leaking the spec.
            registers: Vec::new(),
            memory: required!(memory),
            faults: required!(faults),
            control: required!(control),
            choices: required!(choices),
            volatile: required!(volatile),
            fidelity: required!(fidelity),
        };
        Ok(OpaqueIntrinsicDecl {
            name,
            spec,
            registers_decl,
            span: start.to(end),
        })
    }

    fn parse_bool(&mut self, context: &str) -> Result<bool, Diagnostic> {
        let value = self.expect_ident(&format!("`true` or `false` for {context}"))?;
        match value.node.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(self.error(
                value.span,
                format!("unknown boolean `{other}`; expected `true` or `false`"),
            )),
        }
    }

    fn parse_opaque_reason(&mut self) -> Result<architectura_core::OpaqueReasonCode, Diagnostic> {
        let value = self.expect_ident("an opaque reason")?;
        use architectura_core::OpaqueReasonCode as R;
        match value.node.as_str() {
            "legacy_adapter" => Ok(R::LegacyAdapter),
            "missing_semantic_model" => Ok(R::MissingSemanticModel),
            "backend_fallback" => Ok(R::BackendFallback),
            "architecture_intrinsic" => Ok(R::ArchitectureIntrinsic),
            "external_environment" => Ok(R::ExternalEnvironment),
            "implementation_defined" => Ok(R::ImplementationDefined),
            "pattern_opaque" => Ok(R::PatternOpaque),
            other => Err(self.error(value.span, format!("unknown opaque reason `{other}`; expected `legacy_adapter`, `missing_semantic_model`, `backend_fallback`, `architecture_intrinsic`, `external_environment`, `implementation_defined`, or `pattern_opaque`"))),
        }
    }

    fn parse_parenthesized_idents(
        &mut self,
        context: &str,
    ) -> Result<Vec<Spanned<String>>, Diagnostic> {
        self.expect(&TokenKind::LParen, &format!("before {context}"))?;
        let mut values = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            values.push(self.expect_ident(context)?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    format!("expected `,` or `)` in {context}"),
                ));
            }
        }
        self.expect(&TokenKind::RParen, &format!("after {context}"))?;
        Ok(values)
    }

    fn parse_opaque_inputs(
        &mut self,
    ) -> Result<Vec<architectura_core::OpaqueInputRole>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before opaque input roles")?;
        let mut roles = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            roles.push(self.parse_opaque_input_role()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque input roles",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque input roles")?;
        Ok(roles)
    }

    fn parse_opaque_input_role(
        &mut self,
    ) -> Result<architectura_core::OpaqueInputRole, Diagnostic> {
        use architectura_core::OpaqueInputRole as R;
        let value = self.expect_ident("an opaque input role")?;
        Ok(match value.node.as_str() {
            "value" => R::Value,
            "address" => R::Address,
            "predicate" => R::Predicate,
            "memory_data" => R::MemoryData,
            "control_target" => R::ControlTarget,
            "architecture_state" => R::ArchitectureState,
            "state_selector" => R::StateSelector,
            "rounding_control" => R::RoundingControl,
            "custom" => {
                let (n, span) = self.parse_u32_arg("custom")?;
                R::Custom(u16::try_from(n).map_err(|_| {
                    self.error(span, "custom opaque input role is out of range (0..=65535)")
                })?)
            }
            other => return Err(self.error(value.span, format!("unknown opaque input role `{other}`; expected `value`, `address`, `predicate`, `memory_data`, `control_target`, `architecture_state`, `state_selector`, `rounding_control`, or `custom(n)`"))),
        })
    }

    /// `(output(0) entropy produced_value, …)` — the declared opaque choices.
    /// The legacy spelling `none` is the empty list.
    fn parse_opaque_choices(&mut self) -> Result<Vec<architectura_core::OpaqueChoice>, Diagnostic> {
        if self.is_keyword("none") {
            self.bump();
            return Ok(Vec::new());
        }
        self.expect(&TokenKind::LParen, "before opaque choices (or `none`)")?;
        let mut choices = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            let value = self.parse_opaque_value_ref()?;
            let kind = self.parse_choice_kind_name()?;
            let scope = self.parse_choice_scope_name()?;
            choices.push(architectura_core::OpaqueChoice { value, kind, scope });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(self.peek().span, "expected `,` or `)` in opaque choices"));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque choices")?;
        Ok(choices)
    }

    fn parse_choice_kind_name(&mut self) -> Result<architectura_core::ChoiceKind, Diagnostic> {
        use architectura_core::ChoiceKind as K;
        let kind = self.expect_ident("a choice kind")?;
        Ok(match kind.node.as_str() {
            "unspecified" => K::Unspecified,
            "constrained_unpredictable" => K::ConstrainedUnpredictable,
            "implementation_defined" => K::ImplementationDefined,
            "environment" => K::Environment,
            "entropy" => K::Entropy,
            "uninitialized" => K::Uninitialized,
            other => return Err(self.error(kind.span, format!("unknown choice kind `{other}`; expected unspecified/constrained_unpredictable/implementation_defined/environment/entropy/uninitialized"))),
        })
    }

    fn parse_choice_scope_name(&mut self) -> Result<architectura_core::ChoiceScope, Diagnostic> {
        use architectura_core::ChoiceScope as S;
        let scope = self.expect_ident("a choice scope")?;
        Ok(match scope.node.as_str() {
            "fresh_per_observation" => S::FreshPerObservation,
            "produced_value" => S::ProducedValue,
            "instruction_execution" => S::InstructionExecution,
            "execution_session" => S::ExecutionSession,
            "machine_profile" => S::MachineProfile,
            "externally_supplied" => S::ExternallySupplied,
            other => return Err(self.error(scope.span, format!("unknown choice scope `{other}`"))),
        })
    }

    fn parse_opaque_outputs(
        &mut self,
    ) -> Result<Vec<architectura_core::OpaqueOutputContract>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before opaque output contracts")?;
        let mut outputs = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            outputs.push(self.parse_opaque_output_contract()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque output contracts",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque output contracts")?;
        Ok(outputs)
    }

    /// `ROLE STATE`, where `STATE` is `defined`, `undefined`, `unknown`, or
    /// `choice(KIND, SCOPE)`, and `ROLE` may be `custom(n)`.
    fn parse_opaque_output_contract(
        &mut self,
    ) -> Result<architectura_core::OpaqueOutputContract, Diagnostic> {
        use architectura_core::{
            OpaqueOutputContract, OpaqueOutputRole as R, OpaqueOutputState as S,
        };
        let role = self.expect_ident("an opaque output role")?;
        let role_value = match role.node.as_str() {
            "value" => R::Value,
            "status" => R::Status,
            "predicate" => R::Predicate,
            "control_target" => R::ControlTarget,
            "architecture_state" => R::ArchitectureState,
            "custom" => {
                let (n, span) = self.parse_u32_arg("custom")?;
                R::Custom(u16::try_from(n).map_err(|_| {
                    self.error(span, "custom opaque output role is out of range (0..=65535)")
                })?)
            }
            other => return Err(self.error(role.span, format!("unknown opaque output role `{other}`; expected `value`, `status`, `predicate`, `control_target`, `architecture_state`, or `custom(n)`"))),
        };
        let state = self.expect_ident("an opaque output state")?;
        let state_value = match state.node.as_str() {
            "defined" => S::Defined,
            "undefined" => S::Undefined,
            "unknown" => S::Unknown,
            "choice" => {
                self.expect(&TokenKind::LParen, "after `choice`")?;
                let kind = self.parse_choice_kind_name()?;
                self.expect(&TokenKind::Comma, "between the choice kind and scope")?;
                let scope = self.parse_choice_scope_name()?;
                self.expect(&TokenKind::RParen, "after the choice scope")?;
                S::Choice { kind, scope }
            }
            other => return Err(self.error(state.span, format!("unknown opaque output state `{other}`; expected `defined`, `undefined`, `unknown`, or `choice(KIND, SCOPE)`"))),
        };
        Ok(OpaqueOutputContract {
            role: role_value,
            state: state_value,
        })
    }

    fn parse_opaque_registers(&mut self) -> Result<Vec<OpaqueRegisterEffectDecl>, Diagnostic> {
        use architectura_core::{OpaqueRegisterEffectKind as E, OpaqueRegisterTarget as T};
        self.expect(&TokenKind::LParen, "before opaque register effects")?;
        let mut effects = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            let target_start = self.expect_ident(
                "an opaque register target (`all_flags`, `all_registers`, `all_architectural_state`, `register(NAME)`, `flag(NAME)`, or `storage(NAME)`)",
            )?;
            let target = match target_start.node.as_str() {
                "all_flags" => OpaqueRegisterTargetDecl::Aggregate(T::AllFlags),
                "all_registers" => OpaqueRegisterTargetDecl::Aggregate(T::AllRegisters),
                "all_architectural_state" => {
                    OpaqueRegisterTargetDecl::Aggregate(T::AllArchitecturalState)
                }
                "register" => {
                    self.expect(&TokenKind::LParen, "before a named `register` target")?;
                    let name = self.expect_ident("a register name")?;
                    self.expect(&TokenKind::RParen, "after a named `register` target")?;
                    let width = self.expect_bits_suffix_literal()?;
                    OpaqueRegisterTargetDecl::Register { name, width }
                }
                "flag" => {
                    self.expect(&TokenKind::LParen, "before a named `flag` target")?;
                    let name = self.expect_ident("a flag name")?;
                    self.expect(&TokenKind::RParen, "after a named `flag` target")?;
                    OpaqueRegisterTargetDecl::Flag { name }
                }
                "storage" => {
                    self.expect(&TokenKind::LParen, "before a named `storage` target")?;
                    let name = self.expect_ident("a storage cell name")?;
                    self.expect(&TokenKind::RParen, "after a named `storage` target")?;
                    OpaqueRegisterTargetDecl::Storage { name }
                }
                other => return Err(self.error(target_start.span, format!("unknown opaque register target `{other}`; expected `all_flags`, `all_registers`, `all_architectural_state`, `register(NAME)`, `flag(NAME)`, or `storage(NAME)`"))),
            };
            let effect_ident = self.expect_ident("an opaque register effect")?;
            let effect = match effect_ident.node.as_str() {
                "read" => E::Read,
                "preserved" => E::Preserved,
                "undefined" => E::Undefined,
                "conservative_clobber" => E::ConservativeClobber,
                other => return Err(self.error(effect_ident.span, format!("unknown opaque register effect `{other}`; expected `read`, `preserved`, `undefined`, or `conservative_clobber`"))),
            };
            let span = target_start.span.to(effect_ident.span);
            effects.push(OpaqueRegisterEffectDecl {
                target,
                effect,
                span,
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque register effects",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque register effects")?;
        Ok(effects)
    }

    /// `: bits<N>` where `N` must be a literal integer (a fixed architectural
    /// register width, not a per-instruction meta-expression).
    fn expect_bits_suffix_literal(&mut self) -> Result<Spanned<i64>, Diagnostic> {
        self.expect(&TokenKind::Colon, "before a `bits<N>` width")?;
        self.expect_keyword("bits")?;
        self.expect(&TokenKind::LAngle, "after `bits`")?;
        let width = self.expect_int("a literal bit width")?;
        self.expect(&TokenKind::RAngle, "to close `bits<N>`")?;
        Ok(width)
    }

    fn parse_opaque_value_ref(&mut self) -> Result<architectura_core::OpaqueValueRef, Diagnostic> {
        let kind = self.expect_ident("`input` or `output`")?;
        self.expect(&TokenKind::LParen, "after an opaque value-reference kind")?;
        let index = self.expect_int("an opaque value-reference index")?;
        self.expect(&TokenKind::RParen, "after an opaque value-reference index")?;
        let index = u16::try_from(index.node)
            .map_err(|_| self.error(index.span, "opaque value-reference index is out of range"))?;
        match kind.node.as_str() {
            "input" => Ok(architectura_core::OpaqueValueRef::Input(index)),
            "output" => Ok(architectura_core::OpaqueValueRef::Output(index)),
            other => Err(self.error(
                kind.span,
                format!(
                    "unknown opaque value-reference kind `{other}`; expected `input` or `output`"
                ),
            )),
        }
    }

    fn parse_opaque_memory(
        &mut self,
    ) -> Result<architectura_core::OpaqueMemoryBehavior, Diagnostic> {
        let behavior = self.expect_ident("`none`, `unknown`, or `events`")?;
        match behavior.node.as_str() {
            "none" => Ok(architectura_core::OpaqueMemoryBehavior::None),
            "unknown" => Ok(architectura_core::OpaqueMemoryBehavior::Unknown),
            "events" => {
                self.expect(&TokenKind::LBrace, "before opaque memory events")?;
                let mut events = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBrace) {
                    events.push(self.parse_opaque_memory_event()?);
                }
                self.expect(&TokenKind::RBrace, "after opaque memory events")?;
                Ok(architectura_core::OpaqueMemoryBehavior::Events(events))
            }
            other => Err(self.error(behavior.span, format!("unknown opaque memory behavior `{other}`; expected `none`, `unknown`, or `events`"))),
        }
    }

    fn parse_opaque_memory_event(
        &mut self,
    ) -> Result<architectura_core::OpaqueMemoryEvent, Diagnostic> {
        use architectura_core::{
            Atomicity, MayFaultPolicy, MemoryAccessClass, MemoryEndian, MemoryEventKind,
            MemoryVolatility, OpaqueAddressSpace, OpaqueMemoryEvent,
        };
        self.expect_keyword("event")?;
        let kind = self.expect_ident("an opaque memory event kind")?;
        let kind = match kind.node.as_str() {
            "read" => MemoryEventKind::Read, "write" => MemoryEventKind::Write,
            "read_modify_write" => MemoryEventKind::ReadModifyWrite,
            "compare_exchange" => MemoryEventKind::CompareExchange,
            "load_exclusive" => MemoryEventKind::LoadExclusive,
            "store_exclusive" => MemoryEventKind::StoreExclusive,
            "cache_or_prefetch_visible" => MemoryEventKind::CacheOrPrefetchVisible,
            "opaque" => MemoryEventKind::Opaque,
            other => return Err(self.error(kind.span, format!("unknown memory event kind `{other}`; expected `read`, `write`, `read_modify_write`, `compare_exchange`, `load_exclusive`, `store_exclusive`, `cache_or_prefetch_visible`, or `opaque`"))),
        };
        let brace = self.expect(&TokenKind::LBrace, "before an opaque memory event")?;
        let mut address = None;
        let mut data = None;
        let mut result = None;
        let mut address_space = None;
        let mut address_width = None;
        let mut data_width = None;
        let mut endian = None;
        let mut class = None;
        let mut volatility = None;
        let mut ordering = None;
        let mut atomicity = None;
        let mut may_fault = None;
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated opaque memory event"));
            }
            let field = self.expect_ident("an opaque memory event field")?;
            self.expect(&TokenKind::Colon, "after an opaque memory event field")?;
            match field.node.as_str() {
                "address" => {
                    let none = self.is_keyword("none");
                    if none {
                        self.bump();
                        address = Some(None);
                    } else {
                        address = Some(Some(self.parse_opaque_value_ref()?));
                    }
                }
                "data" => {
                    data = Some(self.parse_opaque_value_refs()?);
                }
                "result" => {
                    if self.is_keyword("none") {
                        self.bump();
                        result = Some(None);
                    } else {
                        let value = self.parse_opaque_value_ref()?;
                        match value {
                            architectura_core::OpaqueValueRef::Output(index) => {
                                result = Some(Some(index))
                            }
                            architectura_core::OpaqueValueRef::Input(_) => {
                                return Err(self.error(
                                    field.span,
                                    "memory event `result` must reference an output",
                                ))
                            }
                        }
                    }
                }
                "address_space" => {
                    let value = self.expect_ident("an opaque address space")?;
                    address_space = Some(match value.node.as_str() {
                        "unknown" => OpaqueAddressSpace::Unknown,
                        "data" => OpaqueAddressSpace::Exact(architectura_core::AddrSpace::Data),
                        "code" => OpaqueAddressSpace::Exact(architectura_core::AddrSpace::Code),
                        "io" => OpaqueAddressSpace::Exact(architectura_core::AddrSpace::Io),
                        // A manifest-declared vendor space: the EVM's stack,
                        // storage, and call data are spaces of their own.
                        "vendor" => {
                            self.expect(&TokenKind::LParen, "after `vendor`")?;
                            let id = self.expect_int("a vendor address-space id")?;
                            self.expect(&TokenKind::RParen, "after a vendor address-space id")?;
                            OpaqueAddressSpace::Exact(architectura_core::AddrSpace::Vendor(
                                u16::try_from(id.node).map_err(|_| {
                                    self.error(id.span, "vendor address-space id is out of range")
                                })?,
                            ))
                        }
                        other => return Err(self.error(value.span, format!("unknown opaque address space `{other}`; expected `data`, `code`, `io`, `vendor(n)`, or `unknown`"))),
                    });
                }
                "address_width" => address_width = Some(self.parse_opaque_bit_width()?),
                "data_width" => data_width = Some(self.parse_opaque_bit_width()?),
                "endian" => {
                    let value = self.expect_ident("a memory endian")?;
                    endian = Some(match value.node.as_str() { "little" => MemoryEndian::Little, "big" => MemoryEndian::Big, "unknown" => MemoryEndian::Unknown, other => return Err(self.error(value.span, format!("unknown memory endian `{other}`; expected `little`, `big`, or `unknown`"))) });
                }
                "class" => {
                    let value = self.expect_ident("a memory access class")?;
                    class = Some(match value.node.as_str() {
                        "normal_data" => MemoryAccessClass::NormalData,
                        "instruction_fetch" => MemoryAccessClass::InstructionFetch,
                        "stack" => MemoryAccessClass::Stack,
                        "page_table" => MemoryAccessClass::PageTable,
                        "device" => MemoryAccessClass::Device,
                        "port_io" => MemoryAccessClass::PortIo,
                        "tag" => MemoryAccessClass::Tag,
                        "cache_maintenance" => MemoryAccessClass::CacheMaintenance,
                        "prefetch" => MemoryAccessClass::Prefetch,
                        "debug" => MemoryAccessClass::Debug,
                        "opaque" => MemoryAccessClass::Opaque,
                        other => {
                            return Err(self.error(
                                value.span,
                                format!("unknown memory access class `{other}`"),
                            ))
                        }
                    });
                }
                "volatility" => {
                    let value = self.expect_ident("a memory volatility")?;
                    volatility = Some(match value.node.as_str() { "non_volatile" => MemoryVolatility::NonVolatile, "volatile" => MemoryVolatility::Volatile, "address_dependent" => MemoryVolatility::AddressDependent, "unknown" => MemoryVolatility::Unknown, other => return Err(self.error(value.span, format!("unknown memory volatility `{other}`; expected `non_volatile`, `volatile`, `address_dependent`, or `unknown`"))) });
                }
                "ordering" => {
                    let value = self.expect_ident("a memory ordering")?;
                    ordering = Some(self.memory_ordering(&value, true)?);
                }
                "atomicity" => {
                    let value = self.expect_ident("a memory atomicity")?;
                    atomicity = Some(match value.node.as_str() {
                        "non_atomic" => Atomicity::NonAtomic,
                        "unknown" => Atomicity::Unknown,
                        "atomic" => {
                            self.expect(&TokenKind::LParen, "after `atomic`")?;
                            let unit = self.parse_atomic_unit()?.node;
                            self.expect(&TokenKind::Comma, "after the atomic unit")?;
                            let scope = self.parse_atomic_scope()?.node;
                            self.expect(&TokenKind::Comma, "after the atomic scope")?;
                            let domain = self.parse_atomic_domain()?.node;
                            self.expect(&TokenKind::RParen, "after the atomic domain")?;
                            Atomicity::Atomic(architectura_core::AtomicAccess::single(unit, scope, domain))
                        }
                        "guest_defined" => self.parse_guest_atomicity_fields(value.span)?.0,
                        other => return Err(self.error(value.span, format!("unknown memory atomicity `{other}`; expected `non_atomic`, `unknown`, `atomic(UNIT, SCOPE, DOMAIN)`, or `guest_defined(ARCH, SELECTOR[, GROUP, INDEX, COUNT])`"))),
                    });
                }
                "may_fault" => {
                    let value = self.expect_ident("a may-fault policy")?;
                    may_fault = Some(match value.node.as_str() { "never" => MayFaultPolicy::Never, "may_fault" => MayFaultPolicy::MayFault, "must_fault" => MayFaultPolicy::MustFault, "unknown" => MayFaultPolicy::Unknown, other => return Err(self.error(value.span, format!("unknown may-fault policy `{other}`; expected `never`, `may_fault`, `must_fault`, or `unknown`"))) });
                }
                other => {
                    return Err(self.error(
                        field.span,
                        format!("unknown opaque memory event field `{other}`"),
                    ))
                }
            }
            self.expect(&TokenKind::Semi, "after an opaque memory event field")?;
        }
        self.expect(&TokenKind::RBrace, "after an opaque memory event")?;
        let missing = |field: &str| {
            self.error(
                brace,
                format!("opaque memory event is missing required field `{field}`"),
            )
        };
        Ok(OpaqueMemoryEvent {
            kind,
            address: address.ok_or_else(|| missing("address"))?,
            data: data.ok_or_else(|| missing("data"))?,
            result: result.ok_or_else(|| missing("result"))?,
            address_space: address_space.ok_or_else(|| missing("address_space"))?,
            address_width: address_width.ok_or_else(|| missing("address_width"))?,
            data_width: data_width.ok_or_else(|| missing("data_width"))?,
            endian: endian.ok_or_else(|| missing("endian"))?,
            class: class.ok_or_else(|| missing("class"))?,
            volatility: volatility.ok_or_else(|| missing("volatility"))?,
            ordering: ordering.ok_or_else(|| missing("ordering"))?,
            atomicity: atomicity.ok_or_else(|| missing("atomicity"))?,
            may_fault: may_fault.ok_or_else(|| missing("may_fault"))?,
        })
    }

    fn parse_opaque_value_refs(
        &mut self,
    ) -> Result<Vec<architectura_core::OpaqueValueRef>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before opaque value references")?;
        let mut values = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            values.push(self.parse_opaque_value_ref()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque value references",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque value references")?;
        Ok(values)
    }

    fn parse_opaque_bit_width(&mut self) -> Result<architectura_core::OpaqueBitWidth, Diagnostic> {
        let kind = self.expect_ident("an opaque bit width")?;
        match kind.node.as_str() {
            "unknown" => Ok(architectura_core::OpaqueBitWidth::Unknown),
            "exact" => { self.expect(&TokenKind::LParen, "after `exact`")?; let bits = self.expect_int("an exact bit width")?; self.expect(&TokenKind::RParen, "after an exact bit width")?; Ok(architectura_core::OpaqueBitWidth::Exact(u16::try_from(bits.node).map_err(|_| self.error(bits.span, "exact bit width is out of range"))?)) }
            "range" => { self.expect(&TokenKind::LParen, "after `range`")?; let min = self.expect_int("a minimum bit width")?; self.expect(&TokenKind::Comma, "between width bounds")?; let max = self.expect_int("a maximum bit width")?; self.expect(&TokenKind::RParen, "after width bounds")?; Ok(architectura_core::OpaqueBitWidth::Range { min: u16::try_from(min.node).map_err(|_| self.error(min.span, "minimum bit width is out of range"))?, max: u16::try_from(max.node).map_err(|_| self.error(max.span, "maximum bit width is out of range"))? }) }
            other => Err(self.error(kind.span, format!("unknown opaque bit width `{other}`; expected `exact(n)`, `range(min, max)`, or `unknown`"))),
        }
    }

    fn parse_opaque_faults(
        &mut self,
    ) -> Result<architectura_core::OpaqueFaultBehavior, Diagnostic> {
        let behavior = self.expect_ident("`none`, `unknown`, or `may`")?;
        match behavior.node.as_str() {
            "none" => Ok(architectura_core::OpaqueFaultBehavior::None),
            "unknown" => Ok(architectura_core::OpaqueFaultBehavior::Unknown),
            "may" => {
                self.expect(&TokenKind::LBrace, "before named opaque faults")?;
                let mut faults = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBrace) {
                    self.expect_keyword("fault")?;
                    let name = self.expect_string("a quoted opaque fault name")?;
                    self.expect_keyword("trigger")?;
                    let trigger = self.parse_fault_trigger_name()?;
                    self.expect_keyword("class")?;
                    let class = self.parse_fault_class_name()?;
                    self.expect_keyword("condition")?;
                    let condition = if self.is_keyword("none") {
                        self.bump();
                        None
                    } else {
                        Some(self.parse_opaque_value_ref()?)
                    };
                    self.expect(&TokenKind::Semi, "after a named opaque fault")?;
                    faults.push(architectura_core::OpaqueFault {
                        kind: architectura_core::OpaqueFaultKind {
                            name: name.node,
                            trigger,
                            class,
                        },
                        condition,
                    });
                }
                self.expect(&TokenKind::RBrace, "after named opaque faults")?;
                Ok(architectura_core::OpaqueFaultBehavior::May(faults))
            }
            other => Err(self.error(
                behavior.span,
                format!(
                    "unknown opaque fault behavior `{other}`; expected `none`, `unknown`, or `may`"
                ),
            )),
        }
    }

    fn parse_fault_trigger_name(&mut self) -> Result<architectura_core::FaultTrigger, Diagnostic> {
        let value = self.expect_ident("a fault trigger")?;
        use architectura_core::FaultTrigger as T;
        match value.node.as_str() { "privileged" => Ok(T::Privileged), "div_by_zero" => Ok(T::DivByZero), "alignment" => Ok(T::Alignment), "undefined" => Ok(T::Undefined), "page" => Ok(T::Page), "software" => Ok(T::Software), "breakpoint" => Ok(T::Breakpoint), "overflow" => Ok(T::Overflow), "bound_range" => Ok(T::BoundRange), "floating_point" => Ok(T::FloatingPoint), other => Err(self.error(value.span, format!("unknown fault trigger `{other}`; expected `privileged`, `div_by_zero`, `alignment`, `undefined`, `page`, `software`, `breakpoint`, `overflow`, `bound_range`, or `floating_point`"))) }
    }

    fn parse_fault_class_name(&mut self) -> Result<architectura_core::FaultClass, Diagnostic> {
        let value = self.expect_ident("a fault class")?;
        match value.node.as_str() {
            "fault" => Ok(architectura_core::FaultClass::Fault),
            "trap" => Ok(architectura_core::FaultClass::Trap),
            "abort" => Ok(architectura_core::FaultClass::Abort),
            other => Err(self.error(
                value.span,
                format!("unknown fault class `{other}`; expected `fault`, `trap`, or `abort`"),
            )),
        }
    }

    fn parse_opaque_control(
        &mut self,
    ) -> Result<architectura_core::OpaqueControlBehavior, Diagnostic> {
        let behavior = self.expect_ident("an opaque control behavior")?;
        match behavior.node.as_str() {
            "fall_through" => Ok(architectura_core::OpaqueControlBehavior::FallThrough),
            "unknown" => Ok(architectura_core::OpaqueControlBehavior::Unknown),
            "indirect_jump" => { let target = self.parse_opaque_value_ref()?; self.expect_keyword("mode")?; let mode = self.parse_opaque_mode()?; Ok(architectura_core::OpaqueControlBehavior::IndirectJump { target, mode }) }
            "return" => { let target = if self.is_keyword("none") { self.bump(); None } else { Some(self.parse_opaque_value_ref()?) }; Ok(architectura_core::OpaqueControlBehavior::Return { target }) }
            other => Err(self.error(behavior.span, format!("unknown opaque control behavior `{other}`; expected `fall_through`, `unknown`, `indirect_jump`, or `return`"))),
        }
    }

    fn parse_opaque_mode(&mut self) -> Result<architectura_core::ModeSwitch, Diagnostic> {
        let mode = self.expect_ident("an opaque control mode")?;
        match mode.node.as_str() {
            "same" => Ok(architectura_core::ModeSwitch::Same),
            "dynamic" => Ok(architectura_core::ModeSwitch::Dynamic),
            other => Err(self.error(
                mode.span,
                format!("unknown opaque control mode `{other}`; expected `same` or `dynamic`"),
            )),
        }
    }

    fn parse_opaque_fidelity(&mut self) -> Result<architectura_core::SemanticFidelity, Diagnostic> {
        use architectura_core::{
            ApproximationDirection, DeterminismClass, SemanticCoverage, SemanticFidelity,
        };
        let brace = self.expect(&TokenKind::LBrace, "before opaque fidelity fields")?;
        let mut coverage = None;
        let mut determinism = None;
        let mut choice_kinds = None;
        let mut facets = None;
        let mut approximation = None;
        let mut evidence = None;
        let mut reasons = None;
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated opaque fidelity block"));
            }
            let field = self.expect_ident("an opaque fidelity field")?;
            self.expect(&TokenKind::Colon, "after an opaque fidelity field")?;
            match field.node.as_str() {
                "coverage" => {
                    let v = self.expect_ident("a semantic coverage")?;
                    coverage = Some(match v.node.as_str() {
                        "exact" => SemanticCoverage::Exact,
                        "conservative_overapproximation" => {
                            SemanticCoverage::ConservativeOverapproximation
                        }
                        "underapproximation" => SemanticCoverage::Underapproximation,
                        "mixed_partial" => SemanticCoverage::MixedPartial,
                        "opaque_dataflow" => SemanticCoverage::OpaqueDataflow,
                        "unsupported" => SemanticCoverage::Unsupported,
                        "unknown" => SemanticCoverage::Unknown,
                        other => {
                            return Err(
                                self.error(v.span, format!("unknown semantic coverage `{other}`"))
                            )
                        }
                    });
                }
                "determinism" => {
                    let v = self.expect_ident("a determinism class")?;
                    determinism = Some(match v.node.as_str() {
                        "deterministic" => DeterminismClass::Deterministic,
                        "architectural_choice" => DeterminismClass::ArchitecturalChoice,
                        "environment_input" => DeterminismClass::EnvironmentInput,
                        "implementation_defined" => DeterminismClass::ImplementationDefined,
                        "schedule_dependent" => DeterminismClass::ScheduleDependent,
                        "mixed" => DeterminismClass::Mixed,
                        "unknown" => DeterminismClass::Unknown,
                        other => {
                            return Err(
                                self.error(v.span, format!("unknown determinism class `{other}`"))
                            )
                        }
                    });
                }
                "choice_kinds" => choice_kinds = Some(self.parse_choice_kinds()?),
                "facets" => facets = Some(self.parse_fidelity_facets()?),
                "approximation" => {
                    let v = self.expect_ident("an approximation direction")?;
                    approximation = Some(match v.node.as_str() {
                        "exact" => ApproximationDirection::Exact,
                        "overapproximation" => ApproximationDirection::Overapproximation,
                        "underapproximation" => ApproximationDirection::Underapproximation,
                        "mixed" => ApproximationDirection::Mixed,
                        "unknown" => ApproximationDirection::Unknown,
                        "not_applicable" => ApproximationDirection::NotApplicable,
                        other => {
                            return Err(self.error(
                                v.span,
                                format!("unknown approximation direction `{other}`"),
                            ))
                        }
                    });
                }
                "evidence" => evidence = Some(self.parse_validation_evidence()?),
                "reasons" => reasons = Some(self.parse_fidelity_reasons()?),
                other => {
                    return Err(self.error(
                        field.span,
                        format!("unknown opaque fidelity field `{other}`"),
                    ))
                }
            }
            self.expect(&TokenKind::Semi, "after an opaque fidelity field")?;
        }
        self.expect(&TokenKind::RBrace, "after opaque fidelity fields")?;
        let missing = |field: &str| {
            self.error(
                brace,
                format!("opaque fidelity is missing required field `{field}`"),
            )
        };
        Ok(SemanticFidelity {
            coverage: coverage.ok_or_else(|| missing("coverage"))?,
            determinism: determinism.ok_or_else(|| missing("determinism"))?,
            choice_kinds: choice_kinds.ok_or_else(|| missing("choice_kinds"))?,
            facets: facets.ok_or_else(|| missing("facets"))?,
            approximation: approximation.ok_or_else(|| missing("approximation"))?,
            evidence: evidence.ok_or_else(|| missing("evidence"))?,
            reasons: reasons.ok_or_else(|| missing("reasons"))?,
        })
    }

    fn parse_choice_kinds(&mut self) -> Result<architectura_core::ChoiceKinds, Diagnostic> {
        use architectura_core::{ChoiceKind, ChoiceKinds};
        let mut result = ChoiceKinds::NONE;
        for value in self.parse_parenthesized_idents("choice kinds")? {
            let kind = match value.node.as_str() {
                "none" => continue,
                "unspecified" => ChoiceKind::Unspecified,
                "constrained_unpredictable" => ChoiceKind::ConstrainedUnpredictable,
                "implementation_defined" => ChoiceKind::ImplementationDefined,
                "environment" => ChoiceKind::Environment,
                "entropy" => ChoiceKind::Entropy,
                "uninitialized" => ChoiceKind::Uninitialized,
                other => {
                    return Err(self.error(value.span, format!("unknown choice kind `{other}`")))
                }
            };
            result = result.union(ChoiceKinds::from_kind(kind));
        }
        Ok(result)
    }

    fn parse_fidelity_facets(&mut self) -> Result<architectura_core::ObservableFacets, Diagnostic> {
        use architectura_core::ObservableFacets as F;
        let mut result = F::NONE;
        for value in self.parse_parenthesized_idents("observable facets")? {
            let facet = match value.node.as_str() {
                "none" => continue,
                "registers" => F::REGISTERS,
                "flags" => F::FLAGS,
                "memory" => F::MEMORY,
                "control" => F::CONTROL,
                "faults" => F::FAULTS,
                "ordering" => F::ORDERING,
                "external" => F::EXTERNAL,
                "fp_status" => F::FP_STATUS,
                "decode_context" => F::DECODE_CONTEXT,
                "progress" => F::PROGRESS,
                other => {
                    return Err(
                        self.error(value.span, format!("unknown observable facet `{other}`"))
                    )
                }
            };
            result = result.union(facet);
        }
        Ok(result)
    }

    fn parse_validation_evidence(
        &mut self,
    ) -> Result<architectura_core::ValidationEvidence, Diagnostic> {
        use architectura_core::ValidationEvidence as E;
        let mut result = E::NONE;
        for value in self.parse_parenthesized_idents("validation evidence")? {
            let item = match value.node.as_str() {
                "none" => continue,
                "specification_review" => E::SPECIFICATION_REVIEW,
                "static_verification" => E::STATIC_VERIFICATION,
                "executable_reference" => E::EXECUTABLE_REFERENCE,
                "independent_model" => E::INDEPENDENT_MODEL,
                "hardware_differential" => E::HARDWARE_DIFFERENTIAL,
                "formal_checking" => E::FORMAL_CHECKING,
                "exhaustive_small_width" => E::EXHAUSTIVE_SMALL_WIDTH,
                "randomized_wide" => E::RANDOMIZED_WIDE,
                "property_tested" => E::PROPERTY_TESTED,
                "backend_conformance" => E::BACKEND_CONFORMANCE,
                other => {
                    return Err(
                        self.error(value.span, format!("unknown validation evidence `{other}`"))
                    )
                }
            };
            result = result.union(item);
        }
        Ok(result)
    }

    fn parse_fidelity_reasons(&mut self) -> Result<architectura_core::FidelityReasons, Diagnostic> {
        use architectura_core::FidelityReasons as R;
        let mut result = R::NONE;
        for value in self.parse_parenthesized_idents("fidelity reasons")? {
            let reason = match value.node.as_str() {
                "none" => continue,
                "unsupported_instruction" => R::UNSUPPORTED_INSTRUCTION,
                "unsupported_form" => R::UNSUPPORTED_FORM,
                "backend_capability" => R::BACKEND_CAPABILITY,
                "opaque_primitive" => R::OPAQUE_PRIMITIVE,
                "implementation_defined_result" => R::IMPLEMENTATION_DEFINED_RESULT,
                "approximate_numeric_result" => R::APPROXIMATE_NUMERIC_RESULT,
                "missing_architectural_state" => R::MISSING_ARCHITECTURAL_STATE,
                "missing_fault_detail" => R::MISSING_FAULT_DETAIL,
                "missing_ordering_detail" => R::MISSING_ORDERING_DETAIL,
                "missing_flag_detail" => R::MISSING_FLAG_DETAIL,
                "missing_lane_detail" => R::MISSING_LANE_DETAIL,
                "external_summary" => R::EXTERNAL_SUMMARY,
                "resource_boundary" => R::RESOURCE_BOUNDARY,
                "legacy_fallback" => R::LEGACY_FALLBACK,
                other => {
                    return Err(self.error(value.span, format!("unknown fidelity reason `{other}`")))
                }
            };
            result = result.union(reason);
        }
        Ok(result)
    }

    fn parse_atomic_event(&mut self) -> Result<AtomicEventDecl, Diagnostic> {
        let start = self.expect_keyword("atomic")?;
        self.expect_keyword("event")?;
        let name = self.expect_ident("an atomic event name")?;
        let brace = self.expect(&TokenKind::LBrace, "before the atomic event fields")?;
        let mut memory_operand = None;
        let mut ordering = None;
        let mut unit = None;
        let mut scope = None;
        let mut domain = None;
        let mut interleaving = None;
        let mut reservation = None;
        let mut privilege = None;
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated `atomic event` declaration"));
            }
            let field = self.expect_ident("an atomic event field")?;
            self.expect(&TokenKind::Colon, "after an atomic event field")?;
            match field.node.as_str() {
                "privilege" => {
                    if privilege.is_some() {
                        return Err(
                            self.error(field.span, "duplicate atomic event field `privilege`")
                        );
                    }
                    let value = self.expect_ident("`current` or `unprivileged`")?;
                    let node = match value.node.as_str() {
                        "current" => architectura_core::MemoryPrivilegePolicy::Current,
                        "unprivileged" => architectura_core::MemoryPrivilegePolicy::Unprivileged,
                        other => {
                            return Err(self.error(
                                value.span,
                                format!("unknown atomic event privilege `{other}`; expected `current` or `unprivileged`"),
                            ));
                        }
                    };
                    privilege = Some(Spanned::new(node, value.span));
                }
                "memory_operand" => {
                    if memory_operand.is_some() {
                        return Err(
                            self.error(field.span, "duplicate atomic event field `memory_operand`")
                        );
                    }
                    memory_operand = Some(self.expect_int("a memory operand index")?);
                }
                "ordering" => {
                    if ordering.is_some() {
                        return Err(
                            self.error(field.span, "duplicate atomic event field `ordering`")
                        );
                    }
                    let value = self.expect_ident("an atomic ordering or `instruction`")?;
                    let node = if value.node == "instruction" {
                        architectura_core::vm::MemoryOrderingSource::Instruction
                    } else {
                        architectura_core::vm::MemoryOrderingSource::Explicit(
                            self.memory_ordering(&value, true)?,
                        )
                    };
                    ordering = Some(Spanned::new(node, value.span));
                }
                "unit" => {
                    if unit.is_some() {
                        return Err(self.error(field.span, "duplicate atomic event field `unit`"));
                    }
                    unit = Some(self.parse_atomic_unit()?);
                }
                "scope" => {
                    if scope.is_some() {
                        return Err(self.error(field.span, "duplicate atomic event field `scope`"));
                    }
                    scope = Some(self.parse_atomic_scope()?);
                }
                "domain" => {
                    if domain.is_some() {
                        return Err(self.error(field.span, "duplicate atomic event field `domain`"));
                    }
                    domain = Some(self.parse_atomic_domain()?);
                }
                "interleaving" => {
                    if interleaving.is_some() {
                        return Err(
                            self.error(field.span, "duplicate atomic event field `interleaving`")
                        );
                    }
                    let value = self.expect_ident("an atomic interleaving mode")?;
                    let node = match value.node.as_str() {
                        "event_indivisible" => {
                            architectura_core::AtomicInterleaving::EventIndivisible
                        }
                        "group_indivisible" => {
                            architectura_core::AtomicInterleaving::GroupIndivisible
                        }
                        "members_may_interleave" => {
                            architectura_core::AtomicInterleaving::MembersMayInterleave
                        }
                        "unknown" => architectura_core::AtomicInterleaving::Unknown,
                        other => {
                            return Err(self.error(
                                value.span,
                                format!("unknown atomic interleaving `{other}`"),
                            ));
                        }
                    };
                    interleaving = Some(Spanned::new(node, value.span));
                }
                "reservation" => {
                    if reservation.is_some() {
                        return Err(
                            self.error(field.span, "duplicate atomic event field `reservation`")
                        );
                    }
                    reservation = Some(self.parse_reservation()?);
                }
                other => {
                    return Err(
                        self.error(field.span, format!("unknown atomic event field `{other}`"))
                    );
                }
            }
            self.expect(&TokenKind::Semi, "after an atomic event field")?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the atomic event")?;
        let name_span = name.span;
        macro_rules! required {
            ($value:ident) => {
                $value.ok_or_else(|| {
                    self.error(
                        name_span,
                        concat!(
                            "atomic event is missing required field `",
                            stringify!($value),
                            "`"
                        ),
                    )
                })?
            };
        }
        Ok(AtomicEventDecl {
            name,
            memory_operand: required!(memory_operand),
            ordering: required!(ordering),
            unit: required!(unit),
            scope: required!(scope),
            domain: required!(domain),
            interleaving: required!(interleaving),
            reservation: required!(reservation),
            privilege,
            span: start.to(end),
        })
    }

    fn parse_u32_arg(&mut self, kind: &str) -> Result<(u32, Span), Diagnostic> {
        self.expect(&TokenKind::LParen, &format!("after `{kind}`"))?;
        let value = self.expect_int(&format!("a numeric {kind} value"))?;
        self.expect(&TokenKind::RParen, &format!("after the {kind} value"))?;
        let number = u32::try_from(value.node).map_err(|_| {
            self.error(
                value.span,
                format!("{kind} value {} is out of range", value.node),
            )
        })?;
        Ok((number, value.span))
    }

    fn parse_atomic_unit(&mut self) -> Result<Spanned<architectura_core::AtomicUnit>, Diagnostic> {
        let value = self.expect_ident("an atomic unit")?;
        let node = match value.node.as_str() {
            "access" => architectura_core::AtomicUnit::Access,
            "unknown" => architectura_core::AtomicUnit::Unknown,
            "bits" => architectura_core::AtomicUnit::Bits(self.parse_u32_arg("bits")?.0),
            "addressable_units" => architectura_core::AtomicUnit::AddressableUnits(
                self.parse_u32_arg("addressable_units")?.0,
            ),
            other => return Err(self.error(value.span, format!("unknown atomic unit `{other}`"))),
        };
        Ok(Spanned::new(node, value.span))
    }

    fn parse_atomic_scope(
        &mut self,
    ) -> Result<Spanned<architectura_core::AtomicScope>, Diagnostic> {
        let value = self.expect_ident("an atomic scope")?;
        let node = match value.node.as_str() {
            "thread" => architectura_core::AtomicScope::Thread,
            "core" => architectura_core::AtomicScope::Core,
            "cluster" => architectura_core::AtomicScope::Cluster,
            "device" => architectura_core::AtomicScope::Device,
            "system" => architectura_core::AtomicScope::System,
            "unknown" => architectura_core::AtomicScope::Unknown,
            "custom" => {
                let (n, span) = self.parse_u32_arg("custom")?;
                architectura_core::AtomicScope::Custom(
                    u16::try_from(n)
                        .map_err(|_| self.error(span, "custom atomic scope is out of range"))?,
                )
            }
            other => return Err(self.error(value.span, format!("unknown atomic scope `{other}`"))),
        };
        Ok(Spanned::new(node, value.span))
    }

    fn parse_atomic_domain(
        &mut self,
    ) -> Result<Spanned<architectura_core::AtomicDomain>, Diagnostic> {
        let value = self.expect_ident("an atomic domain")?;
        let node = match value.node.as_str() {
            "address_space" => architectura_core::AtomicDomain::AddressSpace,
            "non_shareable" => architectura_core::AtomicDomain::NonShareable,
            "inner_shareable" => architectura_core::AtomicDomain::InnerShareable,
            "outer_shareable" => architectura_core::AtomicDomain::OuterShareable,
            "device" => architectura_core::AtomicDomain::Device,
            "full_system" => architectura_core::AtomicDomain::FullSystem,
            "unknown" => architectura_core::AtomicDomain::Unknown,
            "custom" => {
                let (n, span) = self.parse_u32_arg("custom")?;
                architectura_core::AtomicDomain::Custom(
                    u16::try_from(n)
                        .map_err(|_| self.error(span, "custom atomic domain is out of range"))?,
                )
            }
            other => return Err(self.error(value.span, format!("unknown atomic domain `{other}`"))),
        };
        Ok(Spanned::new(node, value.span))
    }

    fn parse_reservation(
        &mut self,
    ) -> Result<Spanned<architectura_core::ReservationAction>, Diagnostic> {
        let value = self.expect_ident("a reservation action")?;
        let node = match value.node.as_str() {
            "none" => architectura_core::ReservationAction::None,
            action @ ("establish" | "test_and_clear" | "clear" | "test") => {
                let (id, _) = self.parse_u32_arg(action)?;
                let id = architectura_core::ReservationId(id);
                match action {
                    "establish" => architectura_core::ReservationAction::Establish(id),
                    "test_and_clear" => architectura_core::ReservationAction::TestAndClear(id),
                    "clear" => architectura_core::ReservationAction::Clear(id),
                    _ => architectura_core::ReservationAction::Test(id),
                }
            }
            other => {
                return Err(self.error(value.span, format!("unknown reservation action `{other}`")));
            }
        };
        Ok(Spanned::new(node, value.span))
    }

    fn parse_register_decl(&mut self) -> Result<RegisterDecl, Diagnostic> {
        let start = self.expect_keyword("register")?;
        let name = self.expect_ident("a register name")?;
        self.expect(&TokenKind::Eq, "after the register name")?;
        let kind = self.expect_ident("a register kind (`physical`, `flag`, or `system`)")?;
        let cid = self.expect_int("a register id (cid)")?;
        let mut arch = None;
        let mut offset = None;
        let mut count = None;
        while self.is_keyword("arch") || self.is_keyword("offset") || self.is_keyword("count") {
            if self.is_keyword("count") {
                let keyword = self.bump().span;
                if count.is_some() {
                    return Err(self.error(keyword, "duplicate `count` in register declaration"));
                }
                count = Some(self.expect_int("a bank register count after `count`")?);
            } else if self.is_keyword("arch") {
                let keyword = self.bump().span;
                if arch.is_some() {
                    return Err(self.error(keyword, "duplicate `arch` in register declaration"));
                }
                arch = Some(self.expect_int("an architecture discriminator after `arch`")?);
            } else {
                let keyword = self.bump().span;
                if offset.is_some() {
                    return Err(self.error(keyword, "duplicate `offset` in register declaration"));
                }
                offset = Some(self.expect_int("a bit offset after `offset`")?);
            }
        }
        let bits = if matches!(self.peek().kind, TokenKind::Colon) {
            Some(self.expect_bits_suffix_literal()?)
        } else {
            None
        };
        let mut fields = Vec::new();
        let end = if matches!(self.peek().kind, TokenKind::LBrace) {
            let brace = self.bump().span;
            if bits.is_none() {
                return Err(self.error(
                    brace,
                    "a register declaring bitfields `{ ... }` must specify `: bits<W>`",
                ));
            }
            while !matches!(self.peek().kind, TokenKind::RBrace) {
                if self.at_eof() {
                    return Err(self.error(brace, "unterminated register bitfield block"));
                }
                let field_name = self.expect_ident("a register field name")?;
                self.expect(&TokenKind::Colon, "after a register field name")?;
                self.expect(&TokenKind::LBracket, "before register field bit bounds")?;
                let hi =
                    self.expect_int("the high bit (or single bit index) of a register field")?;
                let lo = if matches!(self.peek().kind, TokenKind::Colon) {
                    self.bump();
                    self.expect_int("the low bit of a register field `[hi:lo]`")?
                } else {
                    hi.clone()
                };
                let close = self.expect(&TokenKind::RBracket, "after register field bit bounds")?;
                fields.push(RegisterFieldDecl {
                    span: field_name.span.to(close),
                    name: field_name,
                    hi,
                    lo,
                });
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else if !matches!(self.peek().kind, TokenKind::RBrace) {
                    return Err(self.error(
                        self.peek().span,
                        "expected `,` or `}` after a register field declaration",
                    ));
                }
            }
            let rbrace = self.expect(&TokenKind::RBrace, "to close register bitfields")?;
            if matches!(self.peek().kind, TokenKind::Semi) {
                self.bump().span
            } else {
                rbrace
            }
        } else {
            self.expect(&TokenKind::Semi, "after a `register` declaration")?
        };
        Ok(RegisterDecl {
            name,
            kind,
            cid,
            arch,
            offset,
            count,
            bits,
            fields,
            span: start.to(end),
        })
    }

    fn parse_choice_decl(&mut self) -> Result<ChoiceDecl, Diagnostic> {
        let start = self.expect_keyword("choice")?;
        let name = self.expect_ident("a choice declaration name")?;
        self.expect(&TokenKind::Eq, "after the choice name")?;
        let kind =
            self.expect_ident("a choice kind (`implementation_defined`, `unspecified`, ...)")?;
        let scope = if self.is_keyword("scope") {
            self.bump();
            Some(self.expect_ident("a choice scope after `scope`")?)
        } else {
            None
        };
        let key = if self.is_keyword("key") {
            self.bump();
            Some(self.expect_int("a correlation key after `key`")?)
        } else {
            None
        };
        let values = if self.is_keyword("values") {
            self.bump();
            self.expect(&TokenKind::LParen, "before finite choice alternatives")?;
            let mut values = vec![self.expect_int("a finite choice alternative")?];
            while matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                values.push(self.expect_int("a finite choice alternative")?);
            }
            self.expect(&TokenKind::RParen, "after finite choice alternatives")?;
            Some(values)
        } else {
            None
        };
        let width = self.expect_bits_suffix_literal()?;
        let end = self.expect(&TokenKind::Semi, "after a `choice` declaration")?;
        Ok(ChoiceDecl {
            name,
            kind,
            scope,
            key,
            values,
            width,
            span: start.to(end),
        })
    }

    fn parse_table_decl(&mut self) -> Result<crate::ast::TableDecl, Diagnostic> {
        let start = self.expect_keyword("table")?;
        let name = self.expect_ident("a table name")?;
        self.expect(&TokenKind::Colon, "after the table name")?;
        self.expect_keyword("bits")?;
        self.expect(&TokenKind::LAngle, "after `bits`")?;
        let elem_bits = self.expect_int("a literal table element width")?;
        self.expect(&TokenKind::RAngle, "to close `bits<..>`")?;
        self.expect(&TokenKind::Eq, "before the table values")?;
        self.expect(&TokenKind::LBrace, "before the table values")?;
        let mut values = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            values.push(self.expect_int("a table value")?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "to close the table values")?;
        let end = self.expect(&TokenKind::Semi, "after a `table` declaration")?;
        Ok(crate::ast::TableDecl {
            name,
            elem_bits,
            values,
            span: start.to(end),
        })
    }

    /// `read` (false) or `write` (true).
    fn parse_access_direction(&mut self) -> Result<bool, Diagnostic> {
        let access = self.expect_ident("`read` or `write`")?;
        match access.node.as_str() {
            "read" => Ok(false),
            "write" => Ok(true),
            other => Err(self.error(
                access.span,
                format!("expected `read` or `write`, found `{other}`"),
            )),
        }
    }

    /// `[INDEX]` or `[INDEX; COUNT]` after a register name, when present.
    fn parse_reg_index(&mut self) -> Result<Option<RegIndexAst>, Diagnostic> {
        if self.peek().kind != TokenKind::LBracket {
            return Ok(None);
        }
        let start = self.bump().span;
        if self.is_keyword("operand") {
            self.bump();
            let operand = self.parse_meta_expr()?;
            self.expect_keyword("from")?;
            let from = self.parse_meta_expr()?;
            self.expect_keyword("count")?;
            let count = self.parse_meta_expr()?;
            let xor = if self.is_keyword("xor") {
                self.bump();
                Some(self.parse_meta_expr()?)
            } else {
                None
            };
            let end = self.expect(&TokenKind::RBracket, "after a rebased register operand")?;
            return Ok(Some(RegIndexAst::Operand {
                operand,
                from,
                count,
                xor,
                span: start.to(end),
            }));
        }
        let index = self.parse_meta_expr()?;
        let count = if self.peek().kind == TokenKind::Semi {
            self.bump();
            Some(self.parse_meta_expr()?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::RBracket, "after a register-bank index")?;
        Ok(Some(RegIndexAst::Expr {
            index,
            count,
            span: start.to(end),
        }))
    }

    fn parse_fault_decl(&mut self) -> Result<FaultDecl, Diagnostic> {
        let start = self.expect_keyword("fault")?;
        let name = self.expect_ident("a fault name")?;
        self.expect(&TokenKind::Eq, "after the fault name")?;
        let mnemonic_token = self.peek();
        let mnemonic = if let TokenKind::Str(text) = &mnemonic_token.kind {
            let spanned = Spanned::new(text.clone(), mnemonic_token.span);
            self.bump();
            spanned
        } else {
            return Err(self.error(
                mnemonic_token.span,
                format!(
                    "expected a quoted fault mnemonic, found {}",
                    mnemonic_token.describe()
                ),
            ));
        };
        self.expect_keyword("trigger")?;
        let trigger = self.expect_ident("a fault trigger")?;
        self.expect_keyword("class")?;
        let class = self.expect_ident("a fault class")?;
        let end = self.expect(&TokenKind::Semi, "after a `fault` declaration")?;
        Ok(FaultDecl {
            name,
            mnemonic,
            trigger,
            class,
            span: start.to(end),
        })
    }

    fn parse_pattern(&mut self) -> Result<PatternDecl, Diagnostic> {
        let start = self.expect_keyword("pattern")?;
        let name = self.expect_ident("a pattern name")?;
        let DeclAnnotations {
            revision,
            slots,
            identity,
            no_hoist,
            exact,
            fidelity,
            preserve_form,
            lint,
            allows,
        } = self.parse_decl_annotations(AnnotationSites::PATTERN)?;
        let body_start = self.expect(&TokenKind::LBrace, "before the pattern body")?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(body_start, "unterminated pattern body"));
            }
            self.parse_stmt_into(&mut body)?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the pattern body")?;
        Ok(PatternDecl {
            name,
            revision,
            slots,
            identity,
            no_hoist: no_hoist.is_some(),
            exact: exact.is_some(),
            fidelity,
            preserve_form: preserve_form.is_some(),
            lint: lint.is_some(),
            allows,
            body,
            span: start.to(end),
        })
    }

    /// `decoded operand N` or, in a `write_hook`, `decoded operand TARGET`.
    fn parse_decoded_operand_ref(&mut self) -> Result<DecodedOperandRef, Diagnostic> {
        if let TokenKind::Ident(_) = self.peek().kind {
            return Ok(DecodedOperandRef::HookTarget(
                self.expect_ident("a write-hook target")?,
            ));
        }
        Ok(DecodedOperandRef::Index(self.expect_int(
            "a decoded register operand index or write-hook target",
        )?))
    }

    /// `{ stmt* }` without a terminal requirement (write-hook blocks).
    fn parse_stmt_block(&mut self, what: &str) -> Result<Vec<Stmt>, Diagnostic> {
        let start = self.expect(&TokenKind::LBrace, &format!("before the {what} body"))?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(start, format!("unterminated {what} body")));
            }
            self.parse_stmt_into(&mut body)?;
        }
        self.expect(&TokenKind::RBrace, &format!("to close the {what} body"))?;
        Ok(body)
    }

    /// `write_hook NAME on register BANK max_bits N { identity "…"; [list_spill
    /// @slot(S) count C;] [prologue { … }] before_write(T) { … } after_write(T,
    /// G) { … } }` — the clauses in any order, each at most once.
    fn parse_write_hook(&mut self) -> Result<WriteHookDecl, Diagnostic> {
        let start = self.expect_keyword("write_hook")?;
        let name = self.expect_ident("a write-hook name")?;
        self.expect_keyword("on")?;
        self.expect_keyword("register")?;
        let register = self.expect_ident("the hooked register bank")?;
        self.expect_keyword("max_bits")?;
        let max_bits = self.expect_int("the widest hooked register access in bits")?;
        let body_start = self.expect(&TokenKind::LBrace, "before the write-hook body")?;
        let mut identity = None;
        let mut list_spill = None;
        let mut prologue = None;
        let mut before = None;
        let mut after = None;
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(body_start, "unterminated write-hook body"));
            }
            let clause = self.expect_ident(
                "`identity`, `list_spill`, `prologue`, `before_write`, or `after_write`",
            )?;
            let duplicate = match clause.node.as_str() {
                "identity" => {
                    let value = self.expect_string("the write-hook identity pattern")?;
                    self.expect(&TokenKind::Semi, "after the write-hook identity")?;
                    identity.replace(value).is_some()
                }
                "list_spill" => {
                    let Some(first) = self.parse_optional_slot_pin("`list_spill`")? else {
                        return Err(self.error(
                            self.peek().span,
                            "expected `@slot(n)` after `list_spill`",
                        ));
                    };
                    self.expect_keyword("count")?;
                    let count = self.expect_int("the longest spilled register list")?;
                    self.expect(&TokenKind::Semi, "after `list_spill`")?;
                    list_spill.replace((first, count)).is_some()
                }
                "prologue" => prologue
                    .replace(self.parse_stmt_block("write-hook prologue")?)
                    .is_some(),
                "before_write" => {
                    self.expect(&TokenKind::LParen, "before the written-register name")?;
                    let target = self.expect_ident("the written-register name")?;
                    self.expect(&TokenKind::RParen, "after the written-register name")?;
                    let body = self.parse_stmt_block("`before_write`")?;
                    before.replace((target, body)).is_some()
                }
                "after_write" => {
                    self.expect(&TokenKind::LParen, "before the written-register name")?;
                    let target = self.expect_ident("the written-register name")?;
                    self.expect(&TokenKind::Comma, "between the register and guard names")?;
                    let guard = self.expect_ident("the write-guard name")?;
                    self.expect(&TokenKind::RParen, "after the write-guard name")?;
                    let body = self.parse_stmt_block("`after_write`")?;
                    after.replace((target, guard, body)).is_some()
                }
                other => {
                    return Err(self.error(
                        clause.span,
                        format!("unknown write-hook clause `{other}`; expected `identity`, `list_spill`, `prologue`, `before_write`, or `after_write`"),
                    ))
                }
            };
            if duplicate {
                return Err(self.error(
                    clause.span,
                    format!("duplicate write-hook clause `{}`", clause.node),
                ));
            }
        }
        let end = self.expect(&TokenKind::RBrace, "to close the write-hook body")?;
        let span = start.to(end);
        let Some(identity) = identity else {
            return Err(self.error(span, "a write hook needs an `identity \"…\";` clause"));
        };
        let Some((before_target, before_write)) = before else {
            return Err(self.error(
                span,
                "a write hook needs a `before_write(target) { … }` block",
            ));
        };
        let Some((after_target, after_guard, after_write)) = after else {
            return Err(self.error(
                span,
                "a write hook needs an `after_write(target, guard) { … }` block",
            ));
        };
        Ok(WriteHookDecl {
            name,
            register,
            max_bits,
            identity,
            list_spill,
            prologue: prologue.unwrap_or_default(),
            before_target,
            before_write,
            after_target,
            after_guard,
            after_write,
            span,
        })
    }

    fn parse_subprogram(&mut self) -> Result<SubprogramDecl, Diagnostic> {
        let start = self.expect_keyword("subprogram")?;
        let name = self.expect_ident("a subprogram name")?;
        let DeclAnnotations { slots, .. } =
            self.parse_decl_annotations(AnnotationSites::SUBPROGRAM)?;
        let body_start = self.expect(&TokenKind::LBrace, "before the subprogram body")?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(body_start, "unterminated subprogram body"));
            }
            self.parse_stmt_into(&mut body)?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the subprogram body")?;
        Ok(SubprogramDecl {
            name,
            slots,
            body,
            span: start.to(end),
        })
    }

    /// Parse declaration annotations, accepting only those `sites` allows.
    fn parse_decl_annotations(
        &mut self,
        sites: AnnotationSites,
    ) -> Result<DeclAnnotations, Diagnostic> {
        let mut annotations = DeclAnnotations::default();
        while matches!(self.peek().kind, TokenKind::At) {
            self.bump();
            let field = self.expect_ident("an annotation name after `@`")?;
            let allowed = match field.node.as_str() {
                "revision" => sites.revision,
                "slots" => sites.slots,
                "identity" => sites.identity,
                "no_hoist" => sites.no_hoist,
                "exact" => sites.exact,
                "fidelity" => sites.fidelity,
                "preserve_form" => sites.preserve_form,
                "lint" => sites.lint,
                "allow" => sites.allow,
                _ => false,
            };
            if !allowed {
                return Err(self.error(
                    field.span,
                    format!(
                        "unknown annotation `@{}`; expected {}",
                        field.node,
                        sites.expected()
                    ),
                ));
            }
            let duplicate = match field.node.as_str() {
                "revision" => annotations.revision.is_some(),
                "slots" => annotations.slots.is_some(),
                "identity" => annotations.identity.is_some(),
                "exact" => annotations.exact.is_some(),
                "fidelity" => annotations.fidelity.is_some(),
                "preserve_form" => annotations.preserve_form.is_some(),
                "lint" => annotations.lint.is_some(),
                "allow" => false,
                _ => annotations.no_hoist.is_some(),
            };
            if duplicate {
                return Err(self.error(
                    field.span,
                    format!("duplicate `@{}` annotation", field.node),
                ));
            }
            match field.node.as_str() {
                "no_hoist" => annotations.no_hoist = Some(field.span),
                "exact" => annotations.exact = Some(field.span),
                "preserve_form" => annotations.preserve_form = Some(field.span),
                "lint" => annotations.lint = Some(field.span),
                "allow" => annotations.allows.extend(self.parse_allow_list()?),
                "fidelity" => {
                    annotations.fidelity = Some(self.parse_program_fidelity(field.span)?);
                }
                "identity" => {
                    self.expect(&TokenKind::LParen, "after the annotation name")?;
                    let token = self.peek().clone();
                    let TokenKind::Str(text) = &token.kind else {
                        return Err(self.error(
                            token.span,
                            format!(
                                "expected a quoted semantic identity, found {}",
                                token.describe()
                            ),
                        ));
                    };
                    let identity = Spanned::new(text.clone(), token.span);
                    self.bump();
                    self.expect(&TokenKind::RParen, "after the annotation value")?;
                    annotations.identity = Some(identity);
                }
                name => {
                    let description = if name == "revision" {
                        "revision number"
                    } else {
                        "slot capacity"
                    };
                    self.expect(&TokenKind::LParen, "after the annotation name")?;
                    let value = self.expect_int(description)?;
                    self.expect(&TokenKind::RParen, "after the annotation value")?;
                    if name == "revision" {
                        annotations.revision = Some(value);
                    } else {
                        annotations.slots = Some(value);
                    }
                }
            }
        }
        Ok(annotations)
    }

    /// `@fidelity(exact[, error_codes][, reasons(..)])` — per-run derived exact
    /// fidelity with constant authored reasons — or `@fidelity(exact,
    /// determinism(D)[, choice_kinds(..)][, reasons(..)])` — one fixed exact
    /// record over every observable facet.
    fn parse_program_fidelity(
        &mut self,
        name_span: Span,
    ) -> Result<Spanned<architectura_core::ProgramFidelity>, Diagnostic> {
        use architectura_core::{
            ChoiceKinds, DeterminismClass, FidelityReasons, ObservableFacets, ProgramFidelity,
            SemanticFidelity,
        };
        self.expect(&TokenKind::LParen, "after `@fidelity`")?;
        let coverage = self.expect_ident("a program fidelity coverage")?;
        if coverage.node != "exact" {
            return Err(self.error(
                coverage.span,
                format!(
                    "unknown program fidelity coverage `{}`; expected `exact`",
                    coverage.node
                ),
            ));
        }
        let mut error_codes = None;
        let mut determinism = None;
        let mut choice_kinds = None;
        let mut reasons = None;
        while matches!(self.peek().kind, TokenKind::Comma) {
            self.bump();
            let field = self.expect_ident("a program fidelity qualifier")?;
            let duplicate = match field.node.as_str() {
                "error_codes" => error_codes.is_some(),
                "determinism" => determinism.is_some(),
                "choice_kinds" => choice_kinds.is_some(),
                "reasons" => reasons.is_some(),
                other => {
                    return Err(self.error(
                        field.span,
                        format!(
                            "unknown program fidelity qualifier `{other}`; expected `error_codes`, `determinism(..)`, `choice_kinds(..)`, or `reasons(..)`"
                        ),
                    ))
                }
            };
            if duplicate {
                return Err(self.error(
                    field.span,
                    format!("duplicate program fidelity qualifier `{}`", field.node),
                ));
            }
            match field.node.as_str() {
                "error_codes" => error_codes = Some(field.span),
                "determinism" => {
                    self.expect(&TokenKind::LParen, "after `determinism`")?;
                    let value = self.expect_ident("a determinism class")?;
                    self.expect(&TokenKind::RParen, "after the determinism class")?;
                    determinism = Some(match value.node.as_str() {
                        "deterministic" => DeterminismClass::Deterministic,
                        "architectural_choice" => DeterminismClass::ArchitecturalChoice,
                        "implementation_defined" => DeterminismClass::ImplementationDefined,
                        "environment_input" => DeterminismClass::EnvironmentInput,
                        other => {
                            return Err(self.error(
                                value.span,
                                format!("unknown program determinism class `{other}`"),
                            ))
                        }
                    });
                }
                "choice_kinds" => choice_kinds = Some(self.parse_choice_kinds()?),
                _ => reasons = Some(self.parse_fidelity_reasons()?),
            }
        }
        let end = self.expect(&TokenKind::RParen, "after the program fidelity")?;
        let span = name_span.to(end);
        let fidelity = match (determinism, choice_kinds, reasons) {
            (None, None, reasons) => ProgramFidelity::Exact {
                error_codes: error_codes.is_some(),
                reasons: reasons.unwrap_or(FidelityReasons::NONE),
            },
            (Some(determinism), choice_kinds, reasons) => {
                if let Some(error_codes) = error_codes {
                    return Err(self.error(
                        error_codes,
                        "`error_codes` derives per run; a fixed fidelity states `reasons(missing_fault_detail)` instead",
                    ));
                }
                let fixed = SemanticFidelity::exact(ObservableFacets::ALL, determinism)
                    .with_choice_kinds(choice_kinds.unwrap_or(ChoiceKinds::NONE))
                    .with_reasons(reasons.unwrap_or(FidelityReasons::NONE));
                if let Err(error) = fixed.validate() {
                    return Err(
                        self.error(span, format!("invalid fixed program fidelity: {error}"))
                    );
                }
                ProgramFidelity::Fixed(fixed)
            }
            (None, Some(_), _) => return Err(self.error(
                span,
                "`choice_kinds(..)` states a fixed program fidelity, which needs `determinism(..)`",
            )),
        };
        Ok(Spanned::new(fidelity, span))
    }

    /// `fragment NAME { stmt* }` — a statement block spliced at each `expand`;
    /// free names resolve in the caller's scope.
    ///
    /// `fragment NAME(params) [-> (outs)] { stmt* }` — a hygienic fragment:
    /// value names are parameters (aliasing caller bindings), outputs, or
    /// per-expansion locals. Parameter kinds: `bits<W>` / `value` (a caller
    /// value), `const` / `width` (a meta-expression), `fault`, `reg`, `binop`,
    /// `unop`.
    fn parse_fragment(&mut self) -> Result<FragmentDecl, Diagnostic> {
        use crate::ast::{FragmentParam, FragmentParamKind};
        let start = self.expect_keyword("fragment")?;
        let name = self.expect_ident("a fragment name")?;
        let params = if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            let mut params = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RParen) {
                let param = self.expect_ident("a fragment parameter name")?;
                self.expect(&TokenKind::Colon, "after a fragment parameter name")?;
                let inout = self.is_keyword("inout");
                if inout {
                    self.bump();
                }
                let kind_name = self.expect_ident("a fragment parameter kind")?;
                if inout && kind_name.node != "bits" {
                    return Err(self.error(kind_name.span, "`inout` requires `bits<W>`"));
                }
                let mut width = None;
                let kind = match kind_name.node.as_str() {
                    "bits" => {
                        self.expect(&TokenKind::LAngle, "after `bits`")?;
                        width = Some(self.parse_meta_expr()?);
                        self.expect(&TokenKind::RAngle, "to close `bits<..>`")?;
                        FragmentParamKind::Value
                    }
                    "value" => FragmentParamKind::Value,
                    "array" => FragmentParamKind::Array,
                    "const" | "width" => FragmentParamKind::Meta,
                    "pred" => FragmentParamKind::Pred,
                    "fault" => FragmentParamKind::Fault,
                    "reg" => FragmentParamKind::Register,
                    "binop" => FragmentParamKind::BinOp,
                    "unop" => FragmentParamKind::UnOp,
                    other => match name_meta_kind(other) {
                        Some(kind) => FragmentParamKind::Name(kind),
                        None => {
                            return Err(self.error(
                                kind_name.span,
                                format!("unknown fragment parameter kind `{other}`; expected `bits<W>`, `value`, `array`, `const`, `width`, `pred`, `fault`, `reg`, `binop`, `unop`, `cmp`, `fp_binop`, `fp_unop`, `opaque`, `round`, or `signedness`"),
                            ));
                        }
                    },
                };
                params.push(FragmentParam {
                    name: param,
                    kind,
                    width,
                    inout,
                });
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(self.error(
                        self.peek().span,
                        "expected `,` or `)` in fragment parameters",
                    ));
                }
            }
            self.expect(&TokenKind::RParen, "after fragment parameters")?;
            Some(params)
        } else {
            None
        };
        let mut outputs = Vec::new();
        if matches!(self.peek().kind, TokenKind::RArrow) {
            let arrow = self.bump().span;
            if params.is_none() {
                return Err(self.error(
                    arrow,
                    "only a fragment with a parameter list (possibly empty: `fragment f() -> (x)`) can declare outputs",
                ));
            }
            self.expect(&TokenKind::LParen, "before fragment outputs")?;
            while !matches!(self.peek().kind, TokenKind::RParen) {
                outputs.push(self.expect_ident("a fragment output name")?);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(
                        self.error(self.peek().span, "expected `,` or `)` in fragment outputs")
                    );
                }
            }
            self.expect(&TokenKind::RParen, "after fragment outputs")?;
        }
        let mut retain_slots = false;
        let mut allows = Vec::new();
        while matches!(self.peek().kind, TokenKind::At) {
            self.bump();
            let annotation = self.expect_ident("an annotation name after `@`")?;
            match annotation.node.as_str() {
                "retain_slots" if params.is_some() && !retain_slots => {
                    retain_slots = true;
                }
                "allow" => {
                    allows.extend(self.parse_allow_list()?);
                }
                _ => {
                    return Err(self.error(
                        annotation.span,
                        format!(
                            "unexpected fragment annotation `@{}`; expected `@retain_slots` or `@allow(...)`",
                            annotation.node
                        ),
                    ));
                }
            }
        }
        let body_start = self.expect(&TokenKind::LBrace, "before the fragment body")?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(body_start, "unterminated fragment body"));
            }
            self.parse_stmt_into(&mut body)?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the fragment body")?;
        Ok(FragmentDecl {
            name,
            params,
            outputs,
            retain_slots,
            allows,
            body,
            span: start.to(end),
        })
    }

    fn parse_template(&mut self) -> Result<TemplateDecl, Diagnostic> {
        let first_token = self.position;
        let start = self.expect_keyword("template")?;
        let name = self.expect_ident("a template name")?;
        let mut type_params = Vec::new();
        if matches!(self.peek().kind, TokenKind::LAngle) {
            self.bump();
            loop {
                type_params.push(self.parse_type_param()?);
                match &self.peek().kind {
                    TokenKind::Comma => {
                        self.bump();
                    }
                    TokenKind::RAngle => {
                        self.bump();
                        break;
                    }
                    _ => {
                        return Err(self.error(
                            self.peek().span,
                            format!(
                                "expected `,` or `>` in template type parameters, found {}",
                                self.peek().describe()
                            ),
                        ));
                    }
                }
            }
        }
        self.expect(&TokenKind::LParen, "before template value parameters")?;
        let mut value_params = Vec::new();
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                value_params.push(self.parse_value_param()?);
                match &self.peek().kind {
                    TokenKind::Comma => {
                        self.bump();
                    }
                    TokenKind::RParen => break,
                    _ => {
                        return Err(self.error(
                            self.peek().span,
                            format!(
                                "expected `,` or `)` in template value parameters, found {}",
                                self.peek().describe()
                            ),
                        ));
                    }
                }
            }
        }
        self.expect(&TokenKind::RParen, "after template value parameters")?;
        let stack_effect = if self.is_keyword("stack") {
            Some(self.parse_stack_effect(&type_params)?)
        } else {
            None
        };
        let DeclAnnotations {
            identity,
            no_hoist,
            exact,
            fidelity,
            preserve_form,
            lint,
            allows,
            ..
        } = self.parse_decl_annotations(AnnotationSites::TEMPLATE)?;
        let body_start = self.expect(&TokenKind::LBrace, "before the template body")?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(body_start, "unterminated template body"));
            }
            self.parse_stmt_into(&mut body)?;
        }
        let end = self.expect(&TokenKind::RBrace, "to close the template body")?;
        if let Some(effect) = &stack_effect {
            // A `static for` interpolation can inject punctuation the lexer
            // wouldn't accept: `#` marks internal temporaries, and brackets
            // in a lowered binding name encode an array element.
            if let Some(token) = self.tokens[first_token..self.position].iter().find(
                |token| matches!(&token.kind, TokenKind::Ident(s) if s.contains(['#', '[', ']'])),
            ) {
                return Err(self.error(
                    token.span,
                    "invalid interpolated identifier in stack template",
                ));
            }
            body = stack_effect::expand(effect, body, name.span)?;
        }
        Ok(TemplateDecl {
            name,
            type_params,
            value_params,
            stack_effect,
            identity,
            no_hoist: no_hoist.is_some(),
            exact: exact.is_some(),
            fidelity,
            preserve_form: preserve_form.is_some(),
            lint: lint.is_some(),
            allows,
            body,
            span: start.to(end),
        })
    }

    fn parse_type_param(&mut self) -> Result<TypeParam, Diagnostic> {
        let name = self.expect_ident("a type parameter name")?;
        self.expect(&TokenKind::Colon, "after a type parameter name")?;
        let kind_ident = self.expect_ident("a meta kind (`binop`, `unop`, `cmp`, …)")?;
        let Some(kind) = name_meta_kind(&kind_ident.node) else {
            return Err(self.error(
                kind_ident.span,
                format!(
                    "unknown meta kind `{}`; expected `binop`, `unop`, `cmp`, `fp_binop`, `fp_unop`, `opaque`, `round`, or `signedness`",
                    kind_ident.node
                ),
            ));
        };
        Ok(TypeParam {
            name,
            kind: Spanned::new(kind, kind_ident.span),
        })
    }

    fn parse_value_param(&mut self) -> Result<ValueParam, Diagnostic> {
        let name = self.expect_ident("a value parameter name")?;
        self.expect(&TokenKind::Colon, "after a value parameter name")?;
        let ty_ident = self.expect_ident("a value meta type (`width`)")?;
        let ty = match ty_ident.node.as_str() {
            "width" => ValueMetaType::Width,
            other => {
                return Err(self.error(
                    ty_ident.span,
                    format!("unknown value meta type `{other}`; expected `width`"),
                ));
            }
        };
        Ok(ValueParam {
            name,
            ty: Spanned::new(ty, ty_ident.span),
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        if self.is_keyword("let") {
            self.parse_let_or_expand()
        } else if self.is_keyword("opaque") {
            Ok(Stmt::OpaqueIntrinsic(self.parse_opaque_intrinsic_stmt()?))
        } else if self.is_keyword("atomic_cmpxchg") {
            Ok(Stmt::AtomicCmpxchg(self.parse_atomic_cmpxchg()?))
        } else if self.is_keyword("store_excl") {
            Ok(Stmt::StoreExcl(self.parse_store_excl()?))
        } else if self.is_keyword("writeback") {
            Ok(Stmt::Writeback(self.parse_writeback()?))
        } else if self.is_keyword("structured_load") || self.is_keyword("structured_store") {
            Ok(Stmt::Structured(self.parse_structured()?))
        } else if self.is_keyword("table_lookup") {
            Ok(Stmt::VectorTableLookup(self.parse_table_lookup()?))
        } else if self.is_keyword("transaction") {
            Ok(Stmt::Transaction(self.parse_transaction()?))
        } else if self.is_keyword("progress") {
            Ok(Stmt::Progress(self.parse_progress()?))
        } else if self.is_keyword("commit") {
            Ok(Stmt::Commit(self.parse_commit()?))
        } else if self.is_keyword("phase") {
            let start = self.bump().span;
            let role = self.parse_compound_role()?;
            let body = self.parse_stmt_block("phase")?;
            Ok(Stmt::Phase(PhaseStmt {
                role,
                body,
                span: start.to(self.previous_span()),
            }))
        } else if matches!(&self.peek().kind, TokenKind::Ident(name) if matches!(name.as_str(), "jump" | "branch" | "call" | "return" | "trap" | "switch" | "stop"))
        {
            Ok(Stmt::Control(self.parse_control()?))
        } else if self.is_keyword("fence") {
            Ok(Stmt::Fence(self.parse_fence()?))
        } else if self.is_keyword("clear_reservation") {
            let start = self.expect_keyword("clear_reservation")?;
            let (reservation, _) = self.parse_u32_arg("clear_reservation")?;
            let end = self.expect(&TokenKind::Semi, "after `clear_reservation`")?;
            Ok(Stmt::ClearReservation(Spanned::new(
                architectura_core::ReservationId(reservation),
                start.to(end),
            )))
        } else if self.is_keyword("write") {
            self.parse_write()
        } else if (self.is_keyword("store") || self.is_keyword("store_cond"))
            && self.is_keyword_at(1, "linear")
        {
            Ok(Stmt::StoreLinear(self.parse_store_linear()?))
        } else if self.is_keyword("require") {
            let start = self.bump().span;
            let condition = self.expect_value("a one-bit condition after `require`")?;
            let token = self.peek().clone();
            let TokenKind::Str(reason) = &token.kind else {
                return Err(self.error(
                    token.span,
                    format!(
                        "expected a quoted reason after `require COND`, found {}",
                        token.describe()
                    ),
                ));
            };
            let reason = Spanned::new(reason.clone(), token.span);
            self.bump();
            let end = self.expect(&TokenKind::Semi, "after a `require` statement")?;
            Ok(Stmt::Require(crate::ast::RequireStmt {
                condition,
                reason,
                span: start.to(end),
            }))
        } else if self.is_keyword("store_cond") {
            Ok(Stmt::StoreCond(self.parse_store_cond()?))
        } else if self.is_keyword("probe_write") {
            Ok(Stmt::ProbeWrite(self.parse_probe_write()?))
        } else if self.is_keyword("store") {
            Ok(Stmt::Store(self.parse_store()?))
        } else if self.is_keyword("emit_flags") {
            Ok(Stmt::EmitFlags(self.parse_emit_flags()?))
        } else if self.is_keyword("flags") {
            Ok(Stmt::Flags(self.parse_flags()?))
        } else if self.is_keyword("static") {
            if self.is_keyword_at(1, "for") {
                Ok(Stmt::StaticFor(self.parse_static_for()?))
            } else {
                Ok(Stmt::StaticIf(self.parse_static_if()?))
            }
        } else if self.is_keyword("expand") {
            let start = self.bump().span;
            let name = self.expect_ident("a fragment name after `expand`")?;
            let args = if matches!(self.peek().kind, TokenKind::LParen) {
                Some(self.parse_fragment_call_args()?)
            } else {
                None
            };
            let mut outputs = Vec::new();
            if matches!(self.peek().kind, TokenKind::RArrow) {
                self.bump();
                self.expect(&TokenKind::LParen, "before expansion outputs")?;
                while !matches!(self.peek().kind, TokenKind::RParen) {
                    let output = self.expect_binding_name("a caller name for a fragment output")?;
                    let pin = self.parse_optional_slot_pin("fragment output")?;
                    outputs.push((output, pin));
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.bump();
                    } else if !matches!(self.peek().kind, TokenKind::RParen) {
                        return Err(self
                            .error(self.peek().span, "expected `,` or `)` in expansion outputs"));
                    }
                }
                self.expect(&TokenKind::RParen, "after expansion outputs")?;
            }
            let end = self.expect(&TokenKind::Semi, "after an `expand` statement")?;
            Ok(Stmt::Expand(ExpandStmt {
                name,
                args,
                outputs,
                span: start.to(end),
            }))
        } else if self.is_keyword("when") {
            Ok(Stmt::When(self.parse_when()?))
        } else if self.is_keyword("fault") {
            Ok(Stmt::Fault(self.parse_fault_stmt()?))
        } else if self.is_keyword("finish") {
            Ok(Stmt::Finish(self.parse_finish()?))
        } else {
            Err(self.error(
                self.peek().span,
                format!(
                    "expected an Asem statement, found {}",
                    self.peek().describe()
                ),
            ))
        }
    }

    fn parse_opaque_intrinsic_stmt(&mut self) -> Result<OpaqueIntrinsicStmt, Diagnostic> {
        let start = self.expect_keyword("opaque")?;
        self.expect(&TokenKind::LParen, "before opaque invocation destinations")?;
        let mut destinations = Vec::new();
        let mut destination_slots = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            destinations.push(self.expect_binding_name("an opaque invocation destination")?);
            destination_slots.push(self.parse_optional_slot_pin("opaque destination")?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque invocation destinations",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque invocation destinations")?;
        self.expect(&TokenKind::Eq, "after opaque invocation destinations")?;
        let intrinsic = self.expect_ident("a declared opaque intrinsic name")?;
        self.expect(&TokenKind::LParen, "before opaque invocation arguments")?;
        let mut arguments = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            arguments.push(self.expect_value("an opaque invocation argument")?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in opaque invocation arguments",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after opaque invocation arguments")?;
        let width = self.parse_bits_suffix()?;
        let end = self.expect(&TokenKind::Semi, "after an opaque invocation")?;
        Ok(OpaqueIntrinsicStmt {
            destinations,
            destination_slots,
            intrinsic,
            arguments,
            width,
            span: start.to(end),
        })
    }

    fn parse_transaction(&mut self) -> Result<TransactionStmt, Diagnostic> {
        let start = self.expect_keyword("transaction")?;
        let value = self.expect_ident("a transaction model")?;
        let model = match value.node.as_str() {
            "restartable" => architectura_core::TransactionModel::Restartable,
            "progressive" => architectura_core::TransactionModel::Progressive,
            "permitted_memory_subset" => architectura_core::TransactionModel::PermittedMemorySubset,
            "aarch64_structured_store" => {
                architectura_core::TransactionModel::Aarch64StructuredStore
            }
            other => {
                return Err(self.error(value.span, format!("unknown transaction model `{other}`")));
            }
        };
        let end = self.expect(&TokenKind::Semi, "after a `transaction` statement")?;
        Ok(TransactionStmt {
            model: Spanned::new(model, value.span),
            span: start.to(end),
        })
    }

    fn parse_progress(&mut self) -> Result<ProgressStmt, Diagnostic> {
        let start = self.expect_keyword("progress")?;
        let value = self.expect_ident("a progress model")?;
        let model = match value.node.as_str() {
            "exact" => architectura_core::ProgressModel::Exact,
            "canonical_prefix" => architectura_core::ProgressModel::CanonicalPrefix,
            other => {
                return Err(self.error(value.span, format!("unknown progress model `{other}`")));
            }
        };
        let end = self.expect(&TokenKind::Semi, "after a `progress` statement")?;
        Ok(ProgressStmt {
            model: Spanned::new(model, value.span),
            span: start.to(end),
        })
    }

    fn parse_commit(&mut self) -> Result<CommitStmt, Diagnostic> {
        let start = self.expect_keyword("commit")?;
        let end = self.expect(&TokenKind::Semi, "after `commit`")?;
        Ok(CommitStmt {
            span: start.to(end),
        })
    }

    fn parse_atomic_cmpxchg(&mut self) -> Result<AtomicCmpxchgStmt, Diagnostic> {
        let start = self.expect_keyword("atomic_cmpxchg")?;
        self.expect(&TokenKind::LParen, "before compare-exchange outputs")?;
        let old = self.expect_binding_name("the old-value output")?;
        self.expect(&TokenKind::Comma, "between compare-exchange outputs")?;
        let success = self.expect_binding_name("the success output")?;
        self.expect(&TokenKind::RParen, "after compare-exchange outputs")?;
        self.expect(&TokenKind::Eq, "after compare-exchange outputs")?;
        self.expect(&TokenKind::LParen, "before compare-exchange inputs")?;
        let address = self.expect_value("the compare-exchange address")?;
        self.expect(&TokenKind::Comma, "between compare-exchange inputs")?;
        let expected = self.expect_value("the expected value")?;
        self.expect(&TokenKind::Comma, "between compare-exchange inputs")?;
        let desired = self.expect_value("the desired value")?;
        self.expect(&TokenKind::RParen, "after compare-exchange inputs")?;
        self.expect_keyword("using")?;
        let event = self.expect_ident("an atomic event name")?;
        self.expect_keyword("failure_ordering")?;
        let failure = self.expect_ident("a failure ordering or `instruction`")?;
        let failure_ordering = if failure.node == "instruction" {
            architectura_core::vm::CompareExchangeFailureOrderingSource::Instruction
        } else {
            let explicit = match failure.node.as_str() {
                "not_applicable" => {
                    architectura_core::CompareExchangeFailureOrdering::NotApplicable
                }
                "same_as_event" => architectura_core::CompareExchangeFailureOrdering::SameAsEvent,
                "unknown" => architectura_core::CompareExchangeFailureOrdering::Unknown,
                _ => architectura_core::CompareExchangeFailureOrdering::Explicit(
                    self.memory_ordering(&failure, false)?,
                ),
            };
            architectura_core::vm::CompareExchangeFailureOrderingSource::Explicit(explicit)
        };
        let writeback_on_failure = self.is_keyword("writeback_on_failure");
        if writeback_on_failure {
            self.expect_keyword("writeback_on_failure")?;
        }
        let width = self.parse_bits_suffix()?;
        let end = self.expect(&TokenKind::Semi, "after `atomic_cmpxchg`")?;
        Ok(AtomicCmpxchgStmt {
            old,
            success,
            old_slot: None,
            success_slot: None,
            address,
            expected,
            desired,
            event,
            failure_ordering: Spanned::new(failure_ordering, failure.span),
            writeback_on_failure,
            width,
            span: start.to(end),
        })
    }

    fn parse_store_excl(&mut self) -> Result<StoreExclStmt, Diagnostic> {
        let start = self.expect_keyword("store_excl")?;
        self.expect(&TokenKind::LParen, "before the store_excl success output")?;
        let success = self.expect_binding_name("the success output")?;
        self.expect(&TokenKind::RParen, "after the store_excl success output")?;
        self.expect(&TokenKind::Eq, "after the store_excl success output")?;
        self.expect(&TokenKind::LParen, "before store_excl inputs")?;
        let address = self.expect_value("the store_excl address")?;
        self.expect(&TokenKind::Comma, "between store_excl inputs")?;
        let value = self.expect_value("the store_excl value")?;
        self.expect(&TokenKind::RParen, "after store_excl inputs")?;
        self.expect_keyword("using")?;
        let event = self.expect_ident("an atomic event name")?;
        let width = self.parse_bits_suffix()?;
        let end = self.expect(&TokenKind::Semi, "after `store_excl`")?;
        Ok(StoreExclStmt {
            success,
            address,
            value,
            event,
            width,
            span: start.to(end),
        })
    }

    fn parse_writeback(&mut self) -> Result<WritebackStmt, Diagnostic> {
        let start = self.expect_keyword("writeback")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an operand index after `writeback operand`")?;
        let end = self.expect(&TokenKind::Semi, "after a `writeback` statement")?;
        Ok(WritebackStmt {
            operand,
            span: start.to(end),
        })
    }

    fn parse_table_lookup(&mut self) -> Result<VectorTableLookupStmt, Diagnostic> {
        let start = self.expect_keyword("table_lookup")?;
        let preserve_out_of_range = if self.is_keyword("preserving") {
            self.bump();
            true
        } else {
            false
        };
        self.expect_keyword("operand")?;
        let dst = self.expect_int("an operand index after `table_lookup operand`")?;
        self.expect(&TokenKind::Arrow, "before the table-lookup inputs (`<-`)")?;
        self.expect_keyword("operand")?;
        let table = self.expect_int("a table operand index after `table_lookup ... <- operand`")?;
        self.expect(
            &TokenKind::Comma,
            "between the table-lookup table and index operands",
        )?;
        self.expect_keyword("operand")?;
        let indices = self.expect_int("an index operand index after the table operand")?;
        let end = self.expect(&TokenKind::Semi, "after a `table_lookup` statement")?;
        Ok(VectorTableLookupStmt {
            dst,
            table,
            indices,
            preserve_out_of_range,
            span: start.to(end),
        })
    }

    fn parse_structured(&mut self) -> Result<StructuredStmt, Diagnostic> {
        let store = self.is_keyword("structured_store");
        let keyword = if store {
            "structured_store"
        } else {
            "structured_load"
        };
        let start = self.expect_keyword(keyword)?;
        self.expect(&TokenKind::LParen, "after the structured access keyword")?;
        self.expect_keyword("list")?;
        self.expect(&TokenKind::Colon, "after `list`")?;
        self.expect_keyword("operand")?;
        let list = self.parse_meta_expr()?;
        self.expect(&TokenKind::Comma, "after the register-list operand")?;
        self.expect_keyword("mem")?;
        self.expect(&TokenKind::Colon, "after `mem`")?;
        self.expect_keyword("operand")?;
        let mem = self.parse_meta_expr()?;
        self.expect(&TokenKind::Comma, "after the memory operand")?;
        self.expect_keyword("interleave")?;
        self.expect(&TokenKind::Colon, "after `interleave`")?;
        let interleave = self.parse_bool("`interleave`")?;
        let replicate = if store {
            false
        } else {
            self.expect(&TokenKind::Comma, "after `interleave`")?;
            self.expect_keyword("replicate")?;
            self.expect(&TokenKind::Colon, "after `replicate`")?;
            self.parse_bool("`replicate`")?
        };
        self.expect(&TokenKind::RParen, "after the structured access arguments")?;
        let end = self.expect(&TokenKind::Semi, "after a structured access")?;
        Ok(StructuredStmt {
            store,
            list,
            mem,
            interleave,
            replicate,
            span: start.to(end),
        })
    }

    fn parse_control_target(&mut self) -> Result<ControlTarget, Diagnostic> {
        let kind = self.expect_ident("`direct` or `indirect`")?;
        self.expect(&TokenKind::LParen, "after the control target kind")?;
        let target = match kind.node.as_str() {
            "direct" => ControlTarget::Direct(self.parse_meta_expr()?),
            "indirect" => ControlTarget::Indirect(self.expect_value("an indirect target value")?),
            other => {
                return Err(self.error(
                    kind.span,
                    format!(
                        "unknown control target kind `{other}`; expected `direct` or `indirect`"
                    ),
                ));
            }
        };
        self.expect(&TokenKind::RParen, "after the control target")?;
        Ok(match self.parse_target_mode()? {
            Some(mode) => ControlTarget::Moded {
                target: Box::new(target),
                mode,
            },
            None => target,
        })
    }

    /// Optional `mode KIND` after a control target or return value: the CPU
    /// mode the transfer lands in (`same` or `dynamic`).
    fn parse_target_mode(
        &mut self,
    ) -> Result<Option<Spanned<architectura_core::ModeSwitch>>, Diagnostic> {
        if !self.is_keyword("mode") {
            return Ok(None);
        }
        self.bump();
        let start = self.peek().span;
        let mode = self.parse_opaque_mode()?;
        Ok(Some(Spanned::new(mode, start)))
    }

    fn parse_trap_payload(
        &mut self,
    ) -> Result<Spanned<architectura_core::TrapPayloadSpec>, Diagnostic> {
        use architectura_core::{
            TrapImmediate, TrapImmediateRole, TrapImmediateSource, TrapPayloadSpec,
        };

        let start = self.expect_keyword("payload")?;
        let role = self.expect_ident("a trap payload role (`vector` or `exception_immediate`)")?;
        let role = match role.node.as_str() {
            "vector" => TrapImmediateRole::Vector,
            "exception_immediate" => TrapImmediateRole::ExceptionImmediate,
            other => {
                return Err(self.error(
                    role.span,
                    format!(
                        "unknown trap payload role `{other}`; expected `vector` or `exception_immediate`"
                    ),
                ));
            }
        };
        let source = self.expect_ident(
            "a trap payload source (`implicit(<value>)` or `encoded_operand(<index>)`)",
        )?;
        self.expect(&TokenKind::LParen, "after the trap payload source")?;
        let value = self.expect_int("a non-negative trap payload value or operand index")?;
        self.expect(&TokenKind::RParen, "after the trap payload source value")?;
        self.expect(&TokenKind::Colon, "before the trap payload width")?;
        self.expect_keyword("bits")?;
        self.expect(&TokenKind::LAngle, "after `bits`")?;
        let bits = self.expect_int("a literal trap payload width")?;
        let end = self.expect(&TokenKind::RAngle, "after the trap payload width")?;
        let bits = u16::try_from(bits.node).map_err(|_| {
            self.error(
                bits.span,
                format!("trap payload width {} is out of range", bits.node),
            )
        })?;

        let payload = match source.node.as_str() {
            "implicit" => {
                let value_span = value.span;
                let value = u64::try_from(value.node).map_err(|_| {
                    self.error(value_span, "an implicit trap payload cannot be negative")
                })?;
                TrapImmediate::try_new(role, value, bits, TrapImmediateSource::Implicit).map_err(
                    |_| {
                        self.error(
                            value_span.to(end),
                            format!("trap payload value {value} does not fit in {bits} bits"),
                        )
                    },
                )?;
                TrapPayloadSpec::Implicit { role, value, bits }
            }
            "encoded_operand" => {
                let operand = u8::try_from(value.node).map_err(|_| {
                    self.error(
                        value.span,
                        format!("trap payload operand index {} is out of range", value.node),
                    )
                })?;
                TrapImmediate::try_new(
                    role,
                    0,
                    bits,
                    TrapImmediateSource::EncodedOperand(u16::from(operand)),
                )
                .map_err(|_| {
                    self.error(
                        value.span.to(end),
                        format!("trap payload value 0 does not fit in {bits} bits"),
                    )
                })?;
                TrapPayloadSpec::EncodedOperand {
                    role,
                    operand,
                    bits,
                }
            }
            other => {
                return Err(self.error(
                    source.span,
                    format!(
                        "unknown trap payload source `{other}`; expected `implicit` or `encoded_operand`"
                    ),
                ));
            }
        };
        Ok(Spanned::new(payload, start.to(end)))
    }

    fn parse_control(&mut self) -> Result<ControlStmt, Diagnostic> {
        let keyword = self.expect_ident("a control terminal")?;
        let effect = match keyword.node.as_str() {
            "jump" => ControlEffect::Jump {
                target: self.parse_control_target()?,
            },
            "branch" => {
                let condition = self.expect_value("a branch condition")?;
                self.expect_keyword("to")?;
                ControlEffect::Branch {
                    condition,
                    target: self.parse_control_target()?,
                }
            }
            "call" => {
                let target = self.parse_control_target()?;
                self.expect_keyword("link")?;
                let link = self.expect_value("the call link value")?;
                let link = (link.node != "next_instruction").then_some(link);
                self.expect_keyword("timing")?;
                let value = self.expect_ident("a link timing")?;
                let timing = match value.node.as_str() {
                    "before_transfer" => architectura_core::LinkTiming::BeforeTransfer,
                    "before_delay_slots" => architectura_core::LinkTiming::BeforeDelaySlots,
                    "after_delay_slots" => architectura_core::LinkTiming::AfterDelaySlots,
                    other => {
                        return Err(
                            self.error(value.span, format!("unknown link timing `{other}`"))
                        );
                    }
                };
                ControlEffect::Call {
                    target,
                    link,
                    timing: Spanned::new(timing, value.span),
                }
            }
            "return" => {
                let target = if matches!(self.peek().kind, TokenKind::Semi) {
                    None
                } else {
                    Some(self.expect_value("a return-address value")?)
                };
                let mode = if target.is_some() {
                    self.parse_target_mode()?
                } else {
                    None
                };
                ControlEffect::Return { target, mode }
            }
            "trap" => {
                let fault = self.expect_ident("a declared fault name")?;
                let payload = if self.is_keyword("payload") {
                    Some(self.parse_trap_payload()?)
                } else {
                    None
                };
                let condition = if self.is_keyword("when") {
                    self.bump();
                    Some(self.expect_value("a trap condition")?)
                } else {
                    None
                };
                ControlEffect::Trap {
                    fault,
                    payload,
                    condition,
                }
            }
            "stop" => {
                let reason = self.expect_ident("a stop reason")?;
                let value = match reason.node.as_str() {
                    "halt" => architectura_core::ControlStopReason::Halt,
                    "wait" => architectura_core::ControlStopReason::Wait,
                    "unreachable" => architectura_core::ControlStopReason::ArchitecturallyUnreachable,
                    other => {
                        return Err(self.error(
                            reason.span,
                            format!(
                                "unknown stop reason `{other}`; expected `halt`, `wait`, or `unreachable`"
                            ),
                        ))
                    }
                };
                ControlEffect::Stop {
                    reason: Spanned::new(value, reason.span),
                }
            }
            "switch" => {
                let selector = self.expect_value("a switch selector")?;
                let width = self.parse_bits_suffix()?;
                self.expect(&TokenKind::LBrace, "before the switch cases")?;
                let mut cases = Vec::new();
                let mut default = None;
                while !matches!(self.peek().kind, TokenKind::RBrace) {
                    if self.is_keyword("case") {
                        self.bump();
                        let value = self.expect_int("a case constant")?;
                        self.expect_keyword("to")?;
                        let target = self.parse_control_target()?;
                        self.expect(&TokenKind::Semi, "after a switch case")?;
                        cases.push((value, target));
                    } else if self.is_keyword("default") {
                        let start = self.bump().span;
                        if default.is_some() {
                            return Err(self.error(start, "a switch has one `default`"));
                        }
                        self.expect_keyword("to")?;
                        let target = self.parse_control_target()?;
                        self.expect(&TokenKind::Semi, "after the switch default")?;
                        default = Some(target);
                    } else {
                        let span = self.peek().span;
                        return Err(self.error(span, "expected `case` or `default` in a switch"));
                    }
                }
                let end = self.expect(&TokenKind::RBrace, "after the switch cases")?;
                let Some(default) = default else {
                    return Err(self.error(keyword.span, "a switch needs a `default` target"));
                };
                // The closing brace ends the terminal; no `;` follows.
                return Ok(ControlStmt {
                    effect: ControlEffect::Switch {
                        selector,
                        width,
                        cases,
                        default,
                    },
                    span: keyword.span.to(end),
                });
            }
            _ => unreachable!(),
        };
        let end = self.expect(&TokenKind::Semi, "after the control terminal")?;
        Ok(ControlStmt {
            effect,
            span: keyword.span.to(end),
        })
    }

    fn memory_ordering(
        &self,
        value: &Spanned<String>,
        allow_non_atomic: bool,
    ) -> Result<architectura_core::MemoryOrdering, Diagnostic> {
        let ordering = match value.node.as_str() {
            "relaxed" => architectura_core::MemoryOrdering::Relaxed,
            "acquire" => architectura_core::MemoryOrdering::Acquire,
            "acquire_per_location" => architectura_core::MemoryOrdering::AcquirePerLocation,
            "acquire_limited_region" => architectura_core::MemoryOrdering::AcquireLimitedRegion,
            "release_limited_region" => architectura_core::MemoryOrdering::ReleaseLimitedRegion,
            "relaxed_limited_region" => architectura_core::MemoryOrdering::RelaxedLimitedRegion,
            "release" => architectura_core::MemoryOrdering::Release,
            "acquire_release" => architectura_core::MemoryOrdering::AcquireRelease,
            "sequentially_consistent" => architectura_core::MemoryOrdering::SequentiallyConsistent,
            "not_applicable" if allow_non_atomic => {
                architectura_core::MemoryOrdering::NotApplicable
            }
            "unordered" if allow_non_atomic => architectura_core::MemoryOrdering::Unordered,
            "unknown" if allow_non_atomic => architectura_core::MemoryOrdering::Unknown,
            other => {
                return Err(self.error(value.span, format!("unknown memory ordering `{other}`")));
            }
        };
        Ok(ordering)
    }

    fn parse_fence(&mut self) -> Result<FenceStmt, Diagnostic> {
        let start = self.expect_keyword("fence")?;
        if self.is_keyword("instruction") {
            self.bump();
            let end = self.expect(&TokenKind::Semi, "after a `fence instruction` statement")?;
            return Ok(FenceStmt {
                request: FenceRequestKind::Instruction,
                span: start.to(end),
            });
        }
        let kind = self.expect_ident(
            "a fence kind (`memory`, `combined`, `instruction_synchronization`, `speculation`, or `instruction`)",
        )?;
        let ordering = self.expect_ident("a fence ordering (`acquire`)")?;
        let access = self.expect_ident("a fence access class (`reads`)")?;
        let completion = if self.is_keyword("completion") {
            self.bump();
            let value = self.expect_ident("a fence completion")?;
            let node = match value.node.as_str() {
                "ordering_only" => architectura_core::FenceCompletion::OrderingOnly,
                "complete_accesses" => architectura_core::FenceCompletion::CompleteAccesses,
                "synchronize_instruction_stream" => {
                    architectura_core::FenceCompletion::SynchronizeInstructionStream
                }
                other => {
                    return Err(self.error(
                        value.span,
                        format!(
                            "unknown fence completion `{other}`; expected `ordering_only`, `complete_accesses`, or `synchronize_instruction_stream`"
                        ),
                    ));
                }
            };
            Spanned::new(node, value.span)
        } else {
            Spanned::new(
                architectura_core::FenceCompletion::CompleteAccesses,
                access.span,
            )
        };
        let end = self.expect(&TokenKind::Semi, "after a `fence` statement")?;

        let kind_node = match kind.node.as_str() {
            "memory" => architectura_core::FenceKind::Memory,
            "combined" => architectura_core::FenceKind::Combined,
            "instruction_synchronization" => {
                architectura_core::FenceKind::InstructionSynchronization
            }
            "speculation" => architectura_core::FenceKind::Speculation,
            other => {
                return Err(self.error(
                    kind.span,
                    format!("unknown fence kind `{other}`; expected `memory`, `combined`, `instruction_synchronization`, or `speculation`"),
                ));
            }
        };
        let ordering_node = match ordering.node.as_str() {
            "relaxed" => architectura_core::MemoryOrdering::Relaxed,
            "acquire" => architectura_core::MemoryOrdering::Acquire,
            "release" => architectura_core::MemoryOrdering::Release,
            "acquire_release" => architectura_core::MemoryOrdering::AcquireRelease,
            "sequentially_consistent" => architectura_core::MemoryOrdering::SequentiallyConsistent,
            other => {
                return Err(self.error(
                    ordering.span,
                    format!(
                        "unknown fence ordering `{other}`; expected `relaxed`, `acquire`, `release`, `acquire_release`, or `sequentially_consistent`"
                    ),
                ));
            }
        };
        let access_node = match access.node.as_str() {
            "reads" => architectura_core::FenceAccess::Reads,
            "writes" => architectura_core::FenceAccess::Writes,
            "reads_and_writes" => architectura_core::FenceAccess::ReadsAndWrites,
            "instruction_fetch" => architectura_core::FenceAccess::InstructionFetch,
            "all" => architectura_core::FenceAccess::All,
            other => {
                return Err(self.error(
                    access.span,
                    format!(
                        "unknown fence access class `{other}`; expected `reads`, `writes`, `reads_and_writes`, `instruction_fetch`, or `all`"
                    ),
                ));
            }
        };

        Ok(FenceStmt {
            request: FenceRequestKind::Explicit {
                kind: Spanned::new(kind_node, kind.span),
                ordering: Spanned::new(ordering_node, ordering.span),
                access: Spanned::new(access_node, access.span),
                completion,
            },
            span: start.to(end),
        })
    }

    fn parse_store(&mut self) -> Result<StoreStmt, Diagnostic> {
        let start = self.expect_keyword("store")?;
        self.expect(&TokenKind::LParen, "before store arguments")?;
        let address = self.expect_value("the store address")?;
        self.expect(&TokenKind::Comma, "between store arguments")?;
        let value = self.expect_value("the stored value")?;
        self.expect(&TokenKind::RParen, "after store arguments")?;
        let contract = self.parse_memory_contract()?;
        let end = self.expect(&TokenKind::Semi, "after a `store` statement")?;
        Ok(StoreStmt {
            address,
            value,
            contract,
            span: start.to(end),
        })
    }

    /// Memory privilege/volatility/ordering, optional address space and
    /// guest atomicity after load/store operands.
    fn parse_memory_contract(&mut self) -> Result<Option<MemoryContractAst>, Diagnostic> {
        if !self.is_keyword("volatile")
            && !self.is_keyword("ordered")
            && !self.is_keyword("unprivileged")
            && !self.is_keyword("guest_atomicity")
        {
            return Ok(None);
        }
        let unprivileged = self.is_keyword("unprivileged");
        let unprivileged_span = unprivileged.then(|| self.bump().span);
        let volatile = self.is_keyword("volatile");
        let ordered = self.is_keyword("ordered");
        let qualifier_span = if volatile || ordered {
            Some(self.bump().span)
        } else {
            None
        };
        let start = unprivileged_span
            .or(qualifier_span)
            .unwrap_or(self.peek().span);
        let mut end = qualifier_span.unwrap_or(start);
        let ordering = if (volatile || ordered)
            && matches!(
                &self.peek().kind,
                TokenKind::Ident(name)
                    if matches!(
                        name.as_str(),
                "relaxed" | "acquire" | "acquire_per_location" | "acquire_limited_region" | "release_limited_region" | "relaxed_limited_region" | "release" | "acquire_release" | "sequentially_consistent"
                    )
            ) {
            let ordering = self.expect_ident("a memory ordering")?;
            end = ordering.span;
            Some(ordering)
        } else {
            None
        };
        let space = if self.is_keyword("space") {
            self.bump();
            let space = self.expect_ident("an address space (`data`, `code`, or `io`)")?;
            end = space.span;
            Some(space)
        } else {
            None
        };
        if ordered && ordering.is_none() {
            return Err(self.error(start, "`ordered` requires a memory ordering"));
        }
        let atomicity = if self.is_keyword("guest_atomicity") {
            let value = self.parse_guest_atomicity()?;
            end = value.span;
            Some(value)
        } else {
            None
        };
        Ok(Some(MemoryContractAst {
            volatile,
            unprivileged,
            ordering,
            space,
            atomicity,
            span: start.to(end),
        }))
    }

    fn parse_guest_atomicity(
        &mut self,
    ) -> Result<Spanned<architectura_core::Atomicity>, Diagnostic> {
        let start = self.expect_keyword("guest_atomicity")?;
        let (atomicity, end) = self.parse_guest_atomicity_fields(start)?;
        Ok(Spanned::new(atomicity, start.to(end)))
    }

    /// `(ARCH, SELECTOR[, GROUP, INDEX, COUNT])` after `guest_atomicity` or an
    /// opaque event's `guest_defined`; validated as a memory contract.
    fn parse_guest_atomicity_fields(
        &mut self,
        start: Span,
    ) -> Result<(architectura_core::Atomicity, Span), Diagnostic> {
        self.expect(&TokenKind::LParen, "before guest atomicity fields")?;
        let mut fields = Vec::new();
        loop {
            fields.push(self.expect_int("a guest atomicity field")?);
            if !matches!(self.peek().kind, TokenKind::Comma) {
                break;
            }
            self.bump();
        }
        let end = self.expect(&TokenKind::RParen, "after guest atomicity fields")?;
        if fields.len() != 2 && fields.len() != 5 {
            return Err(self.error(start.to(end), "guest atomicity requires architecture, selector, and optionally group, member index, member count"));
        }
        let u32_field = |index: usize| -> Result<u32, Diagnostic> {
            u32::try_from(fields[index].node).map_err(|_| {
                self.error(
                    fields[index].span,
                    "guest atomicity field must fit an unsigned 32-bit value",
                )
            })
        };
        let u16_field = |index: usize| -> Result<u16, Diagnostic> {
            u16::try_from(fields[index].node).map_err(|_| {
                self.error(
                    fields[index].span,
                    "guest atomicity field must fit an unsigned 16-bit value",
                )
            })
        };
        let policy = architectura_core::GuestAtomicityPolicy::new(
            architectura_core::Architecture(u16_field(0)?),
            u32_field(1)?,
        );
        let group = if fields.len() == 5 {
            Some(architectura_core::AtomicGroupMembership {
                group: architectura_core::AtomicGroupId(u32_field(2)?),
                member_index: u16_field(3)?,
                member_count: u16_field(4)?,
            })
        } else {
            None
        };
        let atomicity = architectura_core::Atomicity::GuestDefined { policy, group };
        let contract = architectura_core::vm::MemoryContractSpec {
            space: architectura_core::AddrSpace::Data,
            volatility: architectura_core::MemoryVolatility::NonVolatile,
            ordering: architectura_core::MemoryOrdering::Unordered,
            atomicity,
            privilege: architectura_core::MemoryPrivilegePolicy::Current,
        };
        contract
            .validate()
            .map_err(|error| self.error(start.to(end), error.to_string()))?;
        Ok((atomicity, end))
    }

    /// `store linear(ADDR, V);` / `store_cond linear(ADDR, V, C);`
    fn parse_store_linear(&mut self) -> Result<crate::ast::StoreLinearStmt, Diagnostic> {
        let conditional = self.is_keyword("store_cond");
        let start = self.bump().span;
        self.expect_keyword("linear")?;
        self.expect(&TokenKind::LParen, "before linear-store arguments")?;
        let address = self.expect_value("the linear store address")?;
        self.expect(&TokenKind::Comma, "between linear-store arguments")?;
        let value = self.expect_value("the stored value")?;
        let condition = if conditional {
            self.expect(&TokenKind::Comma, "before the store condition")?;
            Some(self.expect_value("the store condition")?)
        } else {
            None
        };
        self.expect(&TokenKind::RParen, "after linear-store arguments")?;
        let end = self.expect(&TokenKind::Semi, "after a linear store")?;
        Ok(crate::ast::StoreLinearStmt {
            address,
            value,
            condition,
            span: start.to(end),
        })
    }

    fn parse_store_cond(&mut self) -> Result<StoreCondStmt, Diagnostic> {
        let start = self.expect_keyword("store_cond")?;
        self.expect(&TokenKind::LParen, "before conditional-store arguments")?;
        let address = self.expect_value("the conditional-store address")?;
        self.expect(&TokenKind::Comma, "between conditional-store arguments")?;
        let value = self.expect_value("the conditionally stored value")?;
        self.expect(&TokenKind::Comma, "before the conditional-store condition")?;
        let condition = self.expect_value("the conditional-store condition")?;
        self.expect(&TokenKind::RParen, "after conditional-store arguments")?;
        let contract = self.parse_memory_contract()?;
        let end = self.expect(&TokenKind::Semi, "after a `store_cond` statement")?;
        Ok(StoreCondStmt {
            address,
            value,
            condition,
            contract,
            span: start.to(end),
        })
    }

    fn parse_probe_write(&mut self) -> Result<ProbeWriteStmt, Diagnostic> {
        let start = self.expect_keyword("probe_write")?;
        self.expect(&TokenKind::LParen, "before write-probe arguments")?;
        let address = self.expect_value("the write-probe address")?;
        let condition = if matches!(self.peek().kind, TokenKind::Comma) {
            self.bump();
            Some(self.expect_value("the write-probe condition")?)
        } else {
            None
        };
        self.expect(&TokenKind::RParen, "after write-probe arguments")?;
        let width = self.parse_bits_suffix()?;
        let end = self.expect(&TokenKind::Semi, "after a `probe_write` statement")?;
        Ok(ProbeWriteStmt {
            address,
            condition,
            width,
            span: start.to(end),
        })
    }

    fn parse_static_if(&mut self) -> Result<StaticIfStmt, Diagnostic> {
        let start = self.expect_keyword("static")?;
        self.expect_keyword("if")?;
        let predicate = self.parse_pred()?;
        let then_body = self.parse_brace_block()?;
        let mut else_body = Vec::new();
        let mut end = self.previous_span();
        if self.is_keyword("else") {
            self.bump();
            else_body = self.parse_brace_block()?;
            end = self.previous_span();
        }
        Ok(StaticIfStmt {
            predicate,
            then_body,
            else_body,
            span: start.to(end),
        })
    }

    fn parse_fault_stmt(&mut self) -> Result<FaultStmt, Diagnostic> {
        let start = self.expect_keyword("fault")?;
        let name = self.expect_ident("a fault name")?;
        let condition = if self.is_keyword("when") {
            self.bump();
            Some(self.expect_value("a one-bit condition value after `when`")?)
        } else {
            None
        };
        let code = if condition.is_some() && self.is_keyword("code") {
            self.bump();
            Some(self.expect_value("an error-code value after `code`")?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "after a `fault` statement")?;
        Ok(FaultStmt {
            name,
            condition,
            code,
            span: start.to(end),
        })
    }

    fn parse_static_for(&mut self) -> Result<StaticForStmt, Diagnostic> {
        let start = self.expect_keyword("static")?;
        self.expect_keyword("for")?;
        let var = self.expect_ident("a loop variable after `static for`")?;
        self.expect_keyword("in")?;
        // `{ ... }` is a literal set; otherwise a numeric `start .. count` range.
        let source = if matches!(self.peek().kind, TokenKind::LBrace) {
            ForSource::Set(self.parse_meta_set()?)
        } else {
            let range_start = self.parse_meta_expr()?;
            self.expect(
                &TokenKind::DotDot,
                "in a `static for` range (`start .. count`)",
            )?;
            let count = self.parse_meta_expr()?;
            ForSource::Range {
                start: range_start,
                count,
            }
        };
        let body = self.parse_brace_block()?;
        let end = self.previous_span();
        Ok(StaticForStmt {
            var,
            source,
            body,
            span: start.to(end),
        })
    }

    /// Parse `{ a, b, c }` — a non-empty, comma-separated set of meta expressions.
    fn parse_meta_set(&mut self) -> Result<Vec<MetaExpr>, Diagnostic> {
        let brace = self.expect(&TokenKind::LBrace, "before a set of values")?;
        let mut members = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated set literal"));
            }
            let member = self.parse_meta_expr()?;
            if matches!(self.peek().kind, TokenKind::DotDot) {
                // `A .. B` inside a set is sugar for the members `A, …, B - 1`,
                // carried as `range(A, B)` and expanded during lowering.
                self.bump();
                let end = self.parse_meta_expr()?;
                let span = member.span().to(end.span());
                let builtin = Spanned::new("range".to_owned(), span);
                members.push(MetaExpr::Call(builtin, vec![member, end], span));
            } else {
                members.push(member);
            }
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "to close a set literal")?;
        if members.is_empty() {
            return Err(self.error(brace, "`static for` over a set needs at least one member"));
        }
        Ok(members)
    }

    fn parse_when(&mut self) -> Result<WhenStmt, Diagnostic> {
        let start = self.expect_keyword("when")?;
        let condition = self.expect_value("a one-bit condition value after `when`")?;
        let body = self.parse_brace_block()?;
        let end = self.previous_span();
        Ok(WhenStmt {
            condition,
            body,
            span: start.to(end),
        })
    }

    fn parse_brace_block(&mut self) -> Result<Vec<Stmt>, Diagnostic> {
        let brace = self.expect(&TokenKind::LBrace, "before a block body")?;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            if self.at_eof() {
                return Err(self.error(brace, "unterminated block"));
            }
            self.parse_stmt_into(&mut body)?;
        }
        self.expect(&TokenKind::RBrace, "to close a block body")?;
        Ok(body)
    }

    fn parse_pred(&mut self) -> Result<PredExpr, Diagnostic> {
        if matches!(self.peek().kind, TokenKind::Int(_)) {
            return Ok(PredExpr::Meta(self.parse_meta_expr()?));
        }
        let head = self.expect_ident("a static predicate")?;
        match head.node.as_str() {
            "entry" => {
                self.expect(&TokenKind::Dot, "after `entry` in a predicate")?;
                let field =
                    self.expect_ident("an entry field (`has_narrow`, `is_extend`, `carry_in`)")?;
                Ok(PredExpr::Entry(field))
            }
            "operand_count" => {
                self.expect(&TokenKind::Ge, "after `operand_count` (expected `>=`)")?;
                let count = self.expect_int("an operand count after `>=`")?;
                Ok(PredExpr::OperandCountGe(count))
            }
            "operand_is_immediate" => {
                let operand = self.parse_pred_operand_index("operand_is_immediate")?;
                Ok(PredExpr::OperandIsImmediate(operand))
            }
            "operand_is_memory" => {
                let operand = self.parse_pred_operand_index("operand_is_memory")?;
                Ok(PredExpr::OperandIsMemory(operand))
            }
            "operand_is_register" => {
                let operand = self.parse_pred_operand_index("operand_is_register")?;
                Ok(PredExpr::OperandIsRegister(operand))
            }
            "operand_is_system_register" => {
                let operand = self.parse_pred_operand_index("operand_is_system_register")?;
                Ok(PredExpr::OperandIsSystemRegister(operand))
            }
            "operand_imm_bit" => {
                self.expect(&TokenKind::LParen, "after `operand_imm_bit` in a predicate")?;
                let operand = self.parse_meta_expr()?;
                self.expect(
                    &TokenKind::Comma,
                    "between the `operand_imm_bit` operand index and bit index",
                )?;
                let bit = self.expect_int("a literal immediate bit index")?;
                self.expect(&TokenKind::RParen, "after the `operand_imm_bit` arguments")?;
                Ok(PredExpr::OperandImmBit { operand, bit })
            }
            "elem_bits_eq" => {
                self.expect(&TokenKind::LParen, "after `elem_bits_eq`")?;
                let width = self.expect_int("a literal element width")?;
                self.expect(&TokenKind::RParen, "after the `elem_bits_eq` width")?;
                Ok(PredExpr::ElemBitsEq(width))
            }
            "dst_width_eq" => {
                self.expect(&TokenKind::LParen, "after `dst_width_eq` in a predicate")?;
                let width = self.expect_int("a literal destination width")?;
                self.expect(&TokenKind::RParen, "after the `dst_width_eq` width")?;
                Ok(PredExpr::DstWidthEq(width))
            }
            "predicate_is" => {
                self.expect(&TokenKind::LParen, "after `predicate_is` in a predicate")?;
                let name = self.expect_ident("a condition name (`eq`, `ult`, `slt`, ...)")?;
                self.expect(&TokenKind::RParen, "after the `predicate_is` condition")?;
                let Some(cond) = condition_from_name(&name.node) else {
                    return Err(self.error(name.span, format!("unknown condition `{}`", name.node)));
                };
                Ok(PredExpr::PredicateIs(Spanned::new(cond, name.span)))
            }
            "operand_width" => {
                let operand = self.parse_pred_operand_index("operand_width")?;
                self.expect(
                    &TokenKind::Ge,
                    "after `operand_width(index)` (expected `>=`)",
                )?;
                let width = self.expect_int("a literal width after `>=`")?;
                Ok(PredExpr::OperandWidthGe { operand, width })
            }
            "lane_even" => Ok(PredExpr::LaneEven),
            "operand_has_lane" => {
                let operand = self.parse_pred_operand_index("operand_has_lane")?;
                Ok(PredExpr::OperandHasLane(operand))
            }
            "operand_imm_zero" => {
                let operand = self.parse_pred_operand_index("operand_imm_zero")?;
                Ok(PredExpr::OperandImmZero(operand))
            }
            "operand_register_is" | "memory_base_is" => {
                self.expect(&TokenKind::LParen, "before the operand index")?;
                let operand = self.expect_int("a literal operand index")?;
                self.expect(&TokenKind::Comma, "before the register name")?;
                let register = self.expect_ident("a declared register name")?;
                self.expect(&TokenKind::RParen, "after the register name")?;
                Ok(if head.node == "memory_base_is" {
                    PredExpr::MemoryBaseIs { operand, register }
                } else {
                    PredExpr::OperandRegisterIs { operand, register }
                })
            }
            "operand_register_in_range" => {
                self.expect(&TokenKind::LParen, "after `operand_register_in_range`")?;
                let operand = self.expect_int("a literal operand index")?;
                self.expect(&TokenKind::Comma, "before the first register name")?;
                let register = self.expect_ident("a declared register name")?;
                self.expect(&TokenKind::Comma, "before the register count")?;
                let count = self.expect_int("a literal register count")?;
                self.expect(&TokenKind::RParen, "after the register count")?;
                Ok(PredExpr::OperandRegisterInRange {
                    operand,
                    register,
                    count,
                })
            }
            "operand_register_shift" | "operand_register_extend" => {
                let shift = head.node == "operand_register_shift";
                self.expect(&TokenKind::LParen, "after the predicate name")?;
                let operand = self.expect_int("a literal operand index")?;
                self.expect(&TokenKind::Comma, "before the modifier kind")?;
                let kind = self.expect_ident("a shift (`lsl`…) or extend (`uxtb`…) kind")?;
                self.expect(&TokenKind::RParen, "after the modifier kind")?;
                Ok(if shift {
                    PredExpr::OperandRegisterShift { operand, kind }
                } else {
                    PredExpr::OperandRegisterExtend { operand, kind }
                })
            }
            "operand_has_writeback" => Ok(PredExpr::OperandHasWriteback(
                self.parse_pred_operand_index("operand_has_writeback")?,
            )),
            "writeback_overlaps_register" => {
                self.expect(&TokenKind::LParen, "after `writeback_overlaps_register`")?;
                let register = self.expect_int("a literal register operand index")?;
                self.expect(&TokenKind::Comma, "before the memory operand index")?;
                let memory = self.expect_int("a literal memory operand index")?;
                self.expect(&TokenKind::RParen, "after the memory operand index")?;
                Ok(PredExpr::WritebackOverlapsRegister { register, memory })
            }
            "operands_same_register" => {
                self.expect(&TokenKind::LParen, "after `operands_same_register`")?;
                let left = self.expect_int("a literal left operand index")?;
                self.expect(&TokenKind::Comma, "before the right operand index")?;
                let right = self.expect_int("a literal right operand index")?;
                self.expect(&TokenKind::RParen, "after the right operand index")?;
                Ok(PredExpr::OperandsSameRegister { left, right })
            }
            // Any other call or `NAME[k]` element is a meta-expression
            // nonzero test; a bare name keeps its flag/parameter meaning.
            _ if matches!(self.peek().kind, TokenKind::LParen | TokenKind::LBracket) => {
                self.position -= 1;
                Ok(PredExpr::Meta(self.parse_meta_expr()?))
            }
            _ => Ok(PredExpr::Flag(head)),
        }
    }

    fn parse_pred_operand_index(&mut self, predicate: &str) -> Result<Spanned<i64>, Diagnostic> {
        self.expect(
            &TokenKind::LParen,
            &format!("after `{predicate}` in a predicate"),
        )?;
        let operand = self.expect_int("a literal operand index")?;
        self.expect(
            &TokenKind::RParen,
            &format!("after the `{predicate}` operand index"),
        )?;
        Ok(operand)
    }

    fn previous_span(&self) -> Span {
        let index = self.position.saturating_sub(1);
        self.tokens[index.min(self.tokens.len() - 1)].span
    }

    fn parse_emit_flags(&mut self) -> Result<EmitFlagsStmt, Diagnostic> {
        let start = self.expect_keyword("emit_flags")?;
        let rule = self.expect_ident("a flag rule (`entry` or `logic`)")?;
        self.expect(&TokenKind::LParen, "before emit_flags arguments")?;
        let result = self.parse_named_arg("result")?;
        self.expect(&TokenKind::Comma, "between emit_flags arguments")?;
        let a = self.parse_named_arg("a")?;
        self.expect(&TokenKind::Comma, "between emit_flags arguments")?;
        let b = self.parse_named_arg("b")?;
        self.expect(&TokenKind::RParen, "after emit_flags arguments")?;
        let width = self.parse_bits_suffix()?;
        let end = self.expect(&TokenKind::Semi, "after an `emit_flags` statement")?;
        Ok(EmitFlagsStmt {
            rule,
            result,
            a,
            b,
            width,
            span: start.to(end),
        })
    }

    /// Parse a `flags` block:
    ///
    /// ```text
    /// flags over(result: r, a: x, b: y) : bits<W> when cond covers status {
    ///     zero <- zf;
    ///     rest <- undefined;
    /// }
    /// ```
    ///
    /// The `over(..)` header, the `when` guard, and the `covers` clause are all
    /// optional; only the braced arm list is required.
    fn parse_flags(&mut self) -> Result<FlagsStmt, Diagnostic> {
        let start = self.expect_keyword("flags")?;

        let roles = if self.is_keyword("over") {
            self.bump();
            self.expect(&TokenKind::LParen, "before `flags` roles")?;
            let result = self.parse_named_arg("result")?;
            self.expect(&TokenKind::Comma, "between `flags` roles")?;
            let a = self.parse_named_arg("a")?;
            self.expect(&TokenKind::Comma, "between `flags` roles")?;
            let b = self.parse_named_arg("b")?;
            self.expect(&TokenKind::RParen, "after `flags` roles")?;
            let width = self.parse_bits_suffix()?;
            Some(FlagRoles {
                result,
                a,
                b,
                width,
            })
        } else {
            None
        };

        let guard = if self.is_keyword("when") {
            self.bump();
            Some(self.expect_value("a one-bit guard value after `when`")?)
        } else {
            None
        };

        let covers = if self.is_keyword("covers") {
            self.bump();
            Some(self.expect_ident("a flag group after `covers`")?)
        } else {
            None
        };

        self.expect(&TokenKind::LBrace, "to open a `flags` block")?;
        let mut arms = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace) {
            arms.push(self.parse_flag_arm()?);
        }
        let end = self.expect(&TokenKind::RBrace, "to close a `flags` block")?;

        Ok(FlagsStmt {
            roles,
            guard,
            covers,
            arms,
            span: start.to(end),
        })
    }

    /// Parse one `FLAG <- <flag-expr> [when cond];` arm.
    fn parse_flag_arm(&mut self) -> Result<FlagArm, Diagnostic> {
        let name = self.expect_ident("a flag name, a flag group, or `rest`")?;
        let target = match name.node.as_str() {
            "rest" => FlagArmTarget::Rest(name.span),
            "status" | "nzcv" => FlagArmTarget::Group(name),
            _ => FlagArmTarget::Flag(name),
        };
        self.expect(&TokenKind::Arrow, "after a flag name in a `flags` block")?;
        let value = self.parse_flag_expr()?;
        let guard = if self.is_keyword("when") {
            self.bump();
            Some(self.expect_value("a one-bit guard value after `when`")?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "after a `flags` arm")?;
        let span = match &target {
            FlagArmTarget::Flag(flag) | FlagArmTarget::Group(flag) => flag.span.to(end),
            FlagArmTarget::Rest(span) => span.to(end),
        };
        Ok(FlagArm {
            target,
            value,
            guard,
            span,
        })
    }

    /// Parse a one-bit flag expression.
    fn parse_flag_expr(&mut self) -> Result<FlagExpr, Diagnostic> {
        if let TokenKind::Int(value) = self.peek().kind {
            let span = self.bump().span;
            return match value {
                0 | 1 => Ok(FlagExpr::Const {
                    value: value == 1,
                    span,
                }),
                other => Err(self.error(
                    span,
                    format!("a flag constant must be `0` or `1`, found `{other}`"),
                )),
            };
        }

        // Flag-specific call forms must be recognized before `expect_value`,
        // since `select(cond, zf, preserve)` or `not(zf)` take `FlagExpr`
        // operands (`zf`, `preserve`, `undefined`) rather than `Rvalue` slots.
        if let TokenKind::Ident(head) = &self.peek().kind
            && matches!(self.peek_at(1).kind, TokenKind::LParen)
            && matches!(
                head.as_str(),
                "bit"
                    | "msb"
                    | "lsb"
                    | "is_zero"
                    | "parity"
                    | "not"
                    | "and"
                    | "or"
                    | "xor"
                    | "xnor"
                    | "eq"
                    | "ne"
                    | "select"
            )
        {
            let name = self.expect_ident("a flag expression")?;
            match name.node.as_str() {
                "bit" => {
                    self.bump();
                    let value = self.expect_value("the value operand of `bit`")?;
                    self.expect(&TokenKind::Comma, "between `bit` arguments")?;
                    let index = self.parse_meta_expr()?;
                    let end = self.expect(&TokenKind::RParen, "after `bit` arguments")?;
                    return Ok(FlagExpr::Bit {
                        value,
                        index,
                        span: name.span.to(end),
                    });
                }
                "msb" | "lsb" | "is_zero" | "parity" => {
                    self.bump();
                    let value = self.expect_value(&format!("the operand of `{}`", name.node))?;
                    self.expect(&TokenKind::RParen, &format!("after `{}`", name.node))?;
                    return Ok(FlagExpr::Over { name, value });
                }
                "not" => {
                    self.bump();
                    let inner = self.parse_flag_expr()?;
                    let end = self.expect(&TokenKind::RParen, "after `not`")?;
                    return Ok(FlagExpr::Not {
                        inner: Box::new(inner),
                        span: name.span.to(end),
                    });
                }
                "and" | "or" | "xor" | "xnor" | "eq" | "ne" => {
                    self.bump();
                    let lhs = self.parse_flag_expr()?;
                    self.expect(
                        &TokenKind::Comma,
                        &format!("between `{}` arguments", name.node),
                    )?;
                    let rhs = self.parse_flag_expr()?;
                    let end = self.expect(&TokenKind::RParen, &format!("after `{}`", name.node))?;
                    let span = name.span.to(end);
                    return Ok(FlagExpr::Bin {
                        op: name,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                        span,
                    });
                }
                "select" => {
                    self.bump();
                    let condition = self.expect_value("the condition of `select`")?;
                    self.expect(&TokenKind::Comma, "between `select` arguments")?;
                    let then_expr = self.parse_flag_expr()?;
                    self.expect(&TokenKind::Comma, "between `select` arguments")?;
                    let else_expr = self.parse_flag_expr()?;
                    let end = self.expect(&TokenKind::RParen, "after `select` arguments")?;
                    return Ok(FlagExpr::Select {
                        condition,
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                        span: name.span.to(end),
                    });
                }
                _ => unreachable!(),
            }
        }

        let name = self.expect_value("a flag expression")?;

        Ok(match name.node.as_str() {
            "undefined" => FlagExpr::Undefined(name.span),
            "preserve" => FlagExpr::Preserve(name.span),
            "zf" | "sf" | "pf" | "carry_add" | "carry_adc" | "carry_sub" | "carry_sbb"
            | "borrow_sub" | "borrow_sbb" | "overflow_add" | "overflow_sub" | "aux" | "aux_add"
            | "aux_sub" => FlagExpr::Derived(name),
            _ => FlagExpr::Value(name),
        })
    }

    /// Parse a `label: value` argument, checking the label.
    fn parse_named_arg(&mut self, label: &str) -> Result<Spanned<String>, Diagnostic> {
        let name = self.expect_ident(&format!("the `{label}` argument label"))?;
        if name.node != label {
            return Err(self.error(
                name.span,
                format!("expected argument `{label}`, found `{}`", name.node),
            ));
        }
        self.expect(&TokenKind::Colon, "after an argument label")?;
        self.expect_value("an argument value")
    }

    fn parse_let_or_expand(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_keyword("let")?;
        if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            let mut outputs = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RParen) {
                let output = self.expect_binding_name("a tuple binding name after `let (`")?;
                let pin = self.parse_optional_slot_pin("`let`")?;
                outputs.push((output, pin));
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(self.error(
                        self.peek().span,
                        "expected `,` or `)` in `let (...)` outputs",
                    ));
                }
            }
            self.expect(&TokenKind::RParen, "after `let (...)` outputs")?;
            self.expect(&TokenKind::Eq, "after `let (...)` outputs")?;
            let frag = self.expect_ident("a hygienic fragment name after `=`")?;
            let args = self.parse_fragment_call_args()?;
            let end = self.expect(&TokenKind::Semi, "after a fragment `let` binding")?;
            return Ok(Stmt::Expand(ExpandStmt {
                name: frag,
                args: Some(args),
                outputs,
                span: start.to(end),
            }));
        }
        let name = self.expect_binding_name("a binding name after `let`")?;
        let slot = self.parse_optional_slot_pin("`let`")?;
        self.expect(&TokenKind::Eq, "after the binding name")?;
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_at(1).kind, TokenKind::LParen)
            && !self.starts_inline_rvalue()
        {
            let frag = self.expect_ident("a fragment name")?;
            let args = self.parse_fragment_call_args()?;
            let end = self.expect(&TokenKind::Semi, "after a fragment `let` binding")?;
            return Ok(Stmt::Expand(ExpandStmt {
                name: frag,
                args: Some(args),
                outputs: vec![(name, slot)],
                span: start.to(end),
            }));
        }
        let value = self.parse_rvalue()?;
        let end = self.expect(&TokenKind::Semi, "after a `let` binding")?;
        Ok(Stmt::Let(LetStmt {
            name,
            slot,
            value,
            span: start.to(end),
        }))
    }

    /// An optional `@slot(n)` exact destination slot after a bound name.
    /// `kind` names the binding site (`` `let` ``, `opaque destination`).
    fn parse_optional_slot_pin(&mut self, kind: &str) -> Result<Option<Spanned<i64>>, Diagnostic> {
        if !matches!(self.peek().kind, TokenKind::At) {
            return Ok(None);
        }
        self.bump();
        let annotation = self.expect_ident(&format!("`slot` after `@` in a {kind} binding"))?;
        if annotation.node != "slot" {
            return Err(self.error(
                annotation.span,
                format!(
                    "unknown {kind} annotation `@{}`; expected `@slot(n)`",
                    annotation.node
                ),
            ));
        }
        self.expect(&TokenKind::LParen, "after `@slot`")?;
        let slot = self.expect_int("an explicit destination slot")?;
        self.expect(&TokenKind::RParen, "after the explicit destination slot")?;
        Ok(Some(slot))
    }

    fn parse_rvalue(&mut self) -> Result<Rvalue, Diagnostic> {
        if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            let inner = self.parse_rvalue()?;
            self.expect(&TokenKind::RParen, "to close parenthesized rvalue")?;
            return Ok(inner);
        }
        if self.is_keyword("with") {
            let start = self.bump().span;
            let base = self.expect_ident("a base value name after `with`")?;
            self.expect(&TokenKind::LBracket, "after base value name in `with`")?;
            let (hi, lo, field) = if matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(self.peek_at(1).kind, TokenKind::Dot)
            {
                let reg = self.expect_ident("a register name in bitfield insertion")?;
                self.expect(&TokenKind::Dot, "after register name in bitfield insertion")?;
                let fld = self.expect_ident("a field name after `.`")?;
                let dummy = MetaExpr::Lit(Spanned::new(0, start));
                (dummy.clone(), dummy, Some((reg, fld)))
            } else {
                let hi = self.parse_meta_expr()?;
                let lo = if matches!(self.peek().kind, TokenKind::Colon) {
                    self.bump();
                    self.parse_meta_expr()?
                } else {
                    hi.clone()
                };
                (hi, lo, None)
            };
            self.expect(&TokenKind::RBracket, "after bitfield target in `with`")?;
            self.expect(&TokenKind::Eq, "before inserted value in `with`")?;
            let value = self.expect_value("the inserted field value")?;
            let span = start.to(value.span);
            return Ok(Rvalue::BitInsert {
                base,
                value,
                hi,
                lo,
                field,
                span,
            });
        }
        if self.is_keyword("atomic_rmw") {
            let start = self.bump().span;
            let operation = self.expect_ident("an atomic RMW operation")?;
            let op = match operation.node.as_str() {
                "add" => architectura_core::AtomicOp::Add,
                "sub" => architectura_core::AtomicOp::Sub,
                "and" => architectura_core::AtomicOp::And,
                "or" => architectura_core::AtomicOp::Or,
                "xor" => architectura_core::AtomicOp::Xor,
                "xchg" => architectura_core::AtomicOp::Xchg,
                "neg" | "negate" => architectura_core::AtomicOp::Neg,
                "not" | "complement" => architectura_core::AtomicOp::Not,
                "min" => architectura_core::AtomicOp::Min,
                "max" => architectura_core::AtomicOp::Max,
                "clr" | "clear" => architectura_core::AtomicOp::Clr,
                "smax" => architectura_core::AtomicOp::SMax,
                "smin" => architectura_core::AtomicOp::SMin,
                "umax" => architectura_core::AtomicOp::UMax,
                "umin" => architectura_core::AtomicOp::UMin,
                other => match other
                    .strip_prefix("compare_add_")
                    .and_then(condition_from_name)
                {
                    Some(cond) => architectura_core::AtomicOp::CompareAdd(cond),
                    None => {
                        return Err(self.error(
                            operation.span,
                            format!("unknown atomic RMW operation `{other}`"),
                        ));
                    }
                },
            };
            self.expect(&TokenKind::LParen, "before atomic RMW arguments")?;
            let address = self.expect_value("the atomic RMW address")?;
            self.expect(&TokenKind::Comma, "between atomic RMW arguments")?;
            let value = self.expect_value("the atomic RMW value")?;
            self.expect(&TokenKind::RParen, "after atomic RMW arguments")?;
            self.expect_keyword("using")?;
            let event = self.expect_ident("an atomic event name")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::AtomicRmw {
                op: Spanned::new(op, operation.span),
                address,
                value,
                event,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("load_excl") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the load_excl address")?;
            let address = self.expect_value("the load_excl address")?;
            self.expect(&TokenKind::RParen, "after the load_excl address")?;
            self.expect_keyword("using")?;
            let event = self.expect_ident("an atomic event name")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::LoadExcl {
                address,
                event,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("read") {
            let start = self.bump().span;
            if self.is_keyword("vector") {
                self.bump();
                self.expect_keyword("operand")?;
                let operand = self.parse_meta_expr()?;
                self.expect(
                    &TokenKind::Colon,
                    "before `lanes(...)` in `read vector operand`",
                )?;
                let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
                return Ok(Rvalue::ReadVectorOperand {
                    operand,
                    elem_bits,
                    lanes,
                    span: start.to(end),
                });
            }
            if self.is_keyword("field") {
                self.bump();
                let register = self.expect_ident("a register name after `read field`")?;
                let index = self.parse_reg_index()?;
                self.expect(
                    &TokenKind::Dot,
                    "between register and field name in `read field`",
                )?;
                let field = self.expect_ident("a field name after `.`")?;
                let end = field.span;
                return Ok(Rvalue::ReadField {
                    register,
                    index,
                    field,
                    span: start.to(end),
                });
            }
            if self.is_keyword("reg") {
                self.bump();
                let register = self.expect_ident("a register name after `read reg`")?;
                let index = self.parse_reg_index()?;
                let width = self.parse_bits_suffix()?;
                let end = width.span();
                return Ok(Rvalue::ReadReg {
                    register,
                    index,
                    width,
                    span: start.to(end),
                });
            }
            if self.is_keyword("flag") {
                self.bump();
                let flag = self.expect_ident("a flag name after `read flag`")?;
                let end = flag.span;
                return Ok(Rvalue::ReadFlag {
                    flag,
                    span: start.to(end),
                });
            }
            if self.is_keyword("write_mask") {
                self.bump();
                let width = self.parse_bits_suffix()?;
                let end = width.span();
                return Ok(Rvalue::ReadWriteMask {
                    width,
                    span: start.to(end),
                });
            }
            if self.is_keyword("decoded") {
                self.bump();
                self.expect_keyword("operand")?;
                let operand = self.parse_decoded_operand_ref()?;
                self.expect_keyword("parent")?;
                let parent_bits = self.expect_bits_literal("after decoded-register parent")?;
                let mut end = parent_bits.span;
                let extension = if self.is_keyword("preserve") {
                    end = self.bump().span;
                    architectura_core::FormRegisterWriteExtension::Preserve
                } else if self.is_keyword("zero_extend") {
                    end = self.bump().span;
                    architectura_core::FormRegisterWriteExtension::ZeroExtend
                } else if self.is_keyword("sign_extend") {
                    end = self.bump().span;
                    architectura_core::FormRegisterWriteExtension::SignExtend
                } else {
                    architectura_core::FormRegisterWriteExtension::Preserve
                };
                return Ok(Rvalue::ReadDecodedOperand {
                    operand,
                    parent_bits,
                    extension,
                    span: start.to(end),
                });
            }
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::ReadOperand {
                operand,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("load_try") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before reporting-load arguments")?;
            let address = self.expect_value("the reporting-load address")?;
            self.expect(
                &TokenKind::Comma,
                "between reporting-load address and condition",
            )?;
            let condition = self.expect_value("the reporting-load condition")?;
            self.expect(&TokenKind::RParen, "after reporting-load arguments")?;
            let width = self.parse_bits_suffix()?;
            let mut end = width.span();
            let status = self
                .parse_optional_status_binding(&mut end)?
                .ok_or_else(|| self.error(end, "load_try requires status(fault)"))?;
            Ok(Rvalue::LoadTry {
                address,
                condition,
                width,
                status,
                span: start.to(end),
            })
        } else if (self.is_keyword("load") || self.is_keyword("load_cond"))
            && self.is_keyword_at(1, "linear")
        {
            let conditional = self.is_keyword("load_cond");
            let start = self.bump().span;
            self.expect_keyword("linear")?;
            self.expect(&TokenKind::LParen, "before the linear load address")?;
            let address = self.expect_value("the linear load address")?;
            let condition = if conditional {
                self.expect(&TokenKind::Comma, "before the load condition")?;
                Some(self.expect_value("the load condition")?)
            } else {
                None
            };
            self.expect(&TokenKind::RParen, "after linear-load arguments")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::LoadLinear {
                address,
                condition,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_shift_var") {
            let start = self.bump().span;
            let signed = self.expect_ident("`signed` or `unsigned`")?;
            let signed = match signed.node.as_str() {
                "signed" => true,
                "unsigned" => false,
                other => {
                    return Err(self.error(
                        signed.span,
                        format!("`vec_shift_var` takes `signed` or `unsigned`, found `{other}`"),
                    ))
                }
            };
            self.expect(&TokenKind::LParen, "before vec_shift_var arguments")?;
            let a = self.expect_value("the shifted vector")?;
            self.expect(&TokenKind::Comma, "between vec_shift_var arguments")?;
            let count = self.expect_value("the per-lane counts")?;
            self.expect(&TokenKind::RParen, "after vec_shift_var arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecShiftVar {
                signed,
                a,
                count,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("segment_address") {
            let start = self.bump().span;
            let segment = self.expect_ident("a segment register (`es`…`gs`)")?;
            self.expect(&TokenKind::LParen, "before the segment offset")?;
            let offset = self.expect_value("the segment offset")?;
            self.expect(&TokenKind::RParen, "after the segment offset")?;
            let width = self.parse_bits_suffix()?;
            self.expect_keyword("data")?;
            let data = self.parse_bits_type()?;
            self.expect_keyword("access")?;
            let write = self.parse_access_direction()?;
            let mut end = self.previous_span();
            let stack = self.is_keyword("stack");
            if stack {
                end = self.bump().span;
            }
            let guard = if self.is_keyword("when") {
                self.bump();
                let guard = self.expect_value("a one-bit guard after `when`")?;
                end = guard.span;
                Some(guard)
            } else {
                None
            };
            let code = if self.is_keyword("code") {
                self.bump();
                let code = self.expect_value("an error-code value after `code`")?;
                end = code.span;
                Some(code)
            } else {
                None
            };
            Ok(Rvalue::SegmentAddress {
                segment,
                offset,
                width,
                data,
                write,
                stack,
                guard,
                code,
                span: start.to(end),
            })
        } else if self.is_keyword("operand_guest_base") {
            let start = self.bump().span;
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            self.expect_keyword("bytes")?;
            self.expect(&TokenKind::LParen, "after `bytes`")?;
            let bytes = self.parse_meta_expr()?;
            self.expect(&TokenKind::RParen, "after the byte extent")?;
            let write = self.parse_access_direction()?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::OperandGuestBase {
                operand,
                bytes,
                write,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("load_cond") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before conditional-load arguments")?;
            let address = self.expect_value("the conditional-load address")?;
            self.expect(
                &TokenKind::Comma,
                "between conditional-load address and condition",
            )?;
            let condition = self.expect_value("the conditional-load condition")?;
            self.expect(&TokenKind::RParen, "after conditional-load arguments")?;
            let width = self.parse_bits_suffix()?;
            let contract = self.parse_memory_contract()?;
            let end = contract
                .as_ref()
                .map_or(width.span(), |contract| contract.span);
            Ok(Rvalue::LoadCond {
                address,
                condition,
                width,
                contract,
                span: start.to(end),
            })
        } else if self.is_keyword("load") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the load address")?;
            let address = self.expect_value("the load address")?;
            self.expect(&TokenKind::RParen, "after the load address")?;
            let width = self.parse_bits_suffix()?;
            let mut end = width.span();
            let contract = self.parse_memory_contract()?;
            if let Some(contract) = &contract {
                end = contract.span;
            }
            Ok(Rvalue::Load {
                address,
                width,
                contract,
                span: start.to(end),
            })
        } else if self.is_keyword("const") {
            let start = self.bump().span;
            let value = self.parse_meta_expr()?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Const {
                value,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("select") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before select arguments")?;
            let cond = self.expect_value("the select condition")?;
            self.expect(&TokenKind::Comma, "between select arguments")?;
            let a = self.parse_select_arm("the select true value")?;
            self.expect(&TokenKind::Comma, "between select arguments")?;
            let b = self.parse_select_arm("the select false value")?;
            let end = self.expect(&TokenKind::RParen, "after select arguments")?;
            Ok(Rvalue::Select {
                cond,
                a,
                b,
                span: start.to(end),
            })
        } else if self.is_keyword("binop") {
            let start = self.bump().span;
            let op = self.expect_ident("a binary operator (parameter or concrete)")?;
            self.expect(&TokenKind::LParen, "before binop arguments")?;
            let lhs = self.expect_value("the left binop argument")?;
            self.expect(&TokenKind::Comma, "between binop arguments")?;
            let rhs = self.expect_value("the right binop argument")?;
            self.expect(&TokenKind::RParen, "after binop arguments")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::BinOp {
                op,
                lhs,
                rhs,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("unop") {
            let start = self.bump().span;
            let op = self.expect_ident("a unary operator (parameter or concrete)")?;
            self.expect(&TokenKind::LParen, "before the unop argument")?;
            let arg = self.expect_value("the unop argument")?;
            self.expect(&TokenKind::RParen, "after the unop argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::UnOp {
                op,
                arg,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("extend") {
            let start = self.bump().span;
            // Only the entry-driven form (`extend entry(a)`) exists so far.
            let source = self.expect_ident("`entry` (the extend source)")?;
            if source.node != "entry" {
                return Err(self.error(
                    source.span,
                    format!(
                        "expected `entry`, found `{}`; only `extend entry(..)` is supported",
                        source.node
                    ),
                ));
            }
            self.expect(&TokenKind::LParen, "before the extend argument")?;
            let arg = self.expect_value("the extend argument")?;
            self.expect(&TokenKind::RParen, "after the extend argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Extend {
                arg,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("resize") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the resize argument")?;
            let arg = self.expect_value("the resize argument")?;
            self.expect(&TokenKind::RParen, "after the resize argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Resize {
                arg,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("snapshot") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the snapshot argument")?;
            let arg = self.expect_value("the snapshot argument")?;
            self.expect(&TokenKind::RParen, "after the snapshot argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Snapshot {
                arg,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("zext") || self.is_keyword("sext") {
            let signed = self.is_keyword("sext");
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the extend argument")?;
            let arg = self.expect_value("the extend argument")?;
            self.expect(&TokenKind::RParen, "after the extend argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            let span = start.to(end);
            Ok(if signed {
                Rvalue::Sext { arg, width, span }
            } else {
                Rvalue::Zext { arg, width, span }
            })
        } else if self.is_keyword("trunc") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the truncation argument")?;
            let arg = self.expect_value("the truncation argument")?;
            self.expect(&TokenKind::RParen, "after the truncation argument")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Trunc {
                arg,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_binop") {
            let start = self.bump().span;
            let op = self.expect_ident("a vector binary operator (`entry`)")?;
            self.expect(&TokenKind::LParen, "before vec_binop arguments")?;
            let lhs = self.expect_value("the left vec_binop argument")?;
            self.expect(&TokenKind::Comma, "between vec_binop arguments")?;
            let rhs = self.expect_value("the right vec_binop argument")?;
            self.expect(&TokenKind::RParen, "after vec_binop arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecBinOp {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_unop") {
            let start = self.bump().span;
            let op = self.expect_ident("a vector unary operator (`entry`)")?;
            self.expect(&TokenKind::LParen, "before the vec_unop argument")?;
            let arg = self.expect_value("the vec_unop argument")?;
            self.expect(&TokenKind::RParen, "after the vec_unop argument")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecUnOp {
                op,
                arg,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_compare") {
            let start = self.bump().span;
            let pred = self.expect_ident("a vector comparison predicate")?;
            self.expect(&TokenKind::LParen, "before vec_compare arguments")?;
            let lhs = self.expect_value("the left vec_compare argument")?;
            self.expect(&TokenKind::Comma, "between vec_compare arguments")?;
            let rhs = self.expect_value("the right vec_compare argument")?;
            self.expect(&TokenKind::RParen, "after vec_compare arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecCompare {
                pred,
                lhs,
                rhs,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("lut") {
            let start = self.bump().span;
            let table = self.expect_ident("a lookup-table name")?;
            self.expect(&TokenKind::LParen, "before the lut index")?;
            let index = self.expect_value("the lut index")?;
            self.expect(&TokenKind::RParen, "after the lut index")?;
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Lut {
                table,
                index,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_reduce") {
            let start = self.bump().span;
            let kind = self.expect_ident("a vector reduction kind")?;
            self.expect(&TokenKind::LParen, "before the vec_reduce argument")?;
            let arg = self.expect_value("the vec_reduce argument")?;
            self.expect(&TokenKind::RParen, "after the vec_reduce argument")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecReduce {
                kind,
                arg,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_broadcast") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the vec_broadcast scalar")?;
            let scalar = self.expect_value("the vec_broadcast scalar")?;
            self.expect(&TokenKind::RParen, "after the vec_broadcast scalar")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecBroadcast {
                scalar,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_blend") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before `vec_blend` arguments")?;
            let mask = self.expect_value("the `vec_blend` mask")?;
            self.expect(&TokenKind::Comma, "after the `vec_blend` mask")?;
            let on_true = self.expect_value("the `vec_blend` true vector")?;
            self.expect(&TokenKind::Comma, "between `vec_blend` vector inputs")?;
            let on_false = self.expect_value("the `vec_blend` false vector")?;
            self.expect(&TokenKind::RParen, "after `vec_blend` arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecBlend {
                mask,
                on_true,
                on_false,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("choose") {
            let start = self.bump().span;
            let first = self.expect_ident(
                "a choice kind (`unspecified`, `implementation_defined`, ...) or a declared `choice` name",
            )?;
            let is_builtin_kind = matches!(
                first.node.as_str(),
                "unspecified"
                    | "constrained_unpredictable"
                    | "implementation_defined"
                    | "environment"
                    | "entropy"
                    | "uninitialized"
            );
            if !is_builtin_kind {
                let width = if matches!(self.peek().kind, TokenKind::Colon) {
                    Some(self.parse_bits_suffix()?)
                } else {
                    None
                };
                let end = width.as_ref().map_or(first.span, MetaExpr::span);
                return Ok(Rvalue::ChooseNamed {
                    name: first,
                    width,
                    span: start.to(end),
                });
            }
            let kind = first;
            let scope = if self.is_keyword("scope") {
                self.bump();
                Some(self.expect_ident("a choice scope after `scope`")?)
            } else {
                None
            };
            let key = if self.is_keyword("key") {
                self.bump();
                Some(self.expect_int("a correlation key after `key`")?)
            } else {
                None
            };
            let values = if self.is_keyword("values") {
                self.bump();
                self.expect(&TokenKind::LParen, "before finite choice alternatives")?;
                let mut values = vec![self.expect_int("a finite choice alternative")?];
                while matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                    values.push(self.expect_int("a finite choice alternative")?);
                }
                self.expect(&TokenKind::RParen, "after finite choice alternatives")?;
                Some(values)
            } else {
                None
            };
            let width = self.parse_bits_suffix()?;
            let end = width.span();
            Ok(Rvalue::Choose {
                kind,
                scope,
                key,
                values,
                width,
                span: start.to(end),
            })
        } else if self.is_keyword("cmp") {
            let start = self.bump().span;
            let op = self.expect_ident("a comparison operator")?;
            self.expect(&TokenKind::LParen, "before cmp arguments")?;
            let lhs = self.expect_value("the left cmp argument")?;
            self.expect(&TokenKind::Comma, "between cmp arguments")?;
            let rhs = self.expect_value("the right cmp argument")?;
            let end = self.expect(&TokenKind::RParen, "after cmp arguments")?;
            Ok(Rvalue::Cmp {
                op,
                lhs,
                rhs,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_extract") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before vec_extract arguments")?;
            let vec = self.expect_value("the source vector")?;
            self.expect(&TokenKind::Comma, "between vec_extract arguments")?;
            let lane = self.parse_meta_expr()?;
            self.expect(&TokenKind::RParen, "after vec_extract arguments")?;
            let elem_bits = self.parse_bits_suffix()?;
            let end = elem_bits.span();
            Ok(Rvalue::VecExtract {
                vec,
                lane,
                elem_bits,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_insert") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before vec_insert arguments")?;
            let vec = self.expect_value("the destination vector")?;
            self.expect(&TokenKind::Comma, "between vec_insert arguments")?;
            let elem = self.expect_value("the inserted element")?;
            self.expect(&TokenKind::Comma, "between vec_insert arguments")?;
            let lane = self.parse_meta_expr()?;
            let end = self.expect(&TokenKind::RParen, "after vec_insert arguments")?;
            Ok(Rvalue::VecInsert {
                vec,
                elem,
                lane,
                span: start.to(end),
            })
        } else if self.is_keyword("fp_unop") || self.is_keyword("fp_unop_ex") {
            let explicit_round = self.is_keyword("fp_unop_ex");
            let operation = if explicit_round {
                "fp_unop_ex"
            } else {
                "fp_unop"
            };
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point unary operator")?;
            self.expect(
                &TokenKind::LParen,
                &format!("before the {operation} argument"),
            )?;
            let arg = self.expect_value(&format!("the {operation} argument"))?;
            self.expect(
                &TokenKind::RParen,
                &format!("after the {operation} argument"),
            )?;
            let width = self.parse_bits_suffix()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpUnOpEx {
                    op,
                    arg,
                    width,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                let end = width.span();
                Ok(Rvalue::FpUnOp {
                    op,
                    arg,
                    width,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("fp_binop") || self.is_keyword("fp_binop_ex") {
            let explicit_round = self.is_keyword("fp_binop_ex");
            let operation = if explicit_round {
                "fp_binop_ex"
            } else {
                "fp_binop"
            };
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point operator")?;
            self.expect(&TokenKind::LParen, &format!("before {operation} arguments"))?;
            let lhs = self.expect_value(&format!("the left {operation} argument"))?;
            self.expect(&TokenKind::Comma, &format!("between {operation} arguments"))?;
            let rhs = self.expect_value(&format!("the right {operation} argument"))?;
            self.expect(&TokenKind::RParen, &format!("after {operation} arguments"))?;
            let width = self.parse_bits_suffix()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpBinOpEx {
                    op,
                    lhs,
                    rhs,
                    width,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                let end = width.span();
                Ok(Rvalue::FpBinOp {
                    op,
                    lhs,
                    rhs,
                    width,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("fp_compare") {
            let start = self.bump().span;
            let pred = self.expect_ident("a floating-point comparison predicate")?;
            self.expect(&TokenKind::LParen, "before fp_compare arguments")?;
            let lhs = self.expect_value("the left fp_compare argument")?;
            self.expect(&TokenKind::Comma, "between fp_compare arguments")?;
            let rhs = self.expect_value("the right fp_compare argument")?;
            self.expect(&TokenKind::RParen, "after fp_compare arguments")?;
            let width = self.parse_bits_suffix()?;
            let mut end = width.span();
            let (daz, status) = self.parse_fp_modifiers(&mut end)?;
            Ok(Rvalue::FpCompare {
                pred,
                lhs,
                rhs,
                width,
                daz,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("fp_fma") || self.is_keyword("fp_fma_ex") {
            let explicit_round = self.is_keyword("fp_fma_ex");
            let operation = if explicit_round {
                "fp_fma_ex"
            } else {
                "fp_fma"
            };
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, &format!("before {operation} arguments"))?;
            let a = self.expect_value(&format!("the first {operation} argument"))?;
            self.expect(&TokenKind::Comma, &format!("between {operation} arguments"))?;
            let b = self.expect_value(&format!("the second {operation} argument"))?;
            self.expect(&TokenKind::Comma, &format!("between {operation} arguments"))?;
            let c = self.expect_value(&format!("the third {operation} argument"))?;
            self.expect(&TokenKind::RParen, &format!("after {operation} arguments"))?;
            let width = self.parse_bits_suffix()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpFmaEx {
                    a,
                    b,
                    c,
                    width,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                let end = width.span();
                Ok(Rvalue::FpFma {
                    a,
                    b,
                    c,
                    width,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("fp_convert") || self.is_keyword("fp_convert_ex") {
            let explicit_round = self.is_keyword("fp_convert_ex");
            let operation = if explicit_round {
                "fp_convert_ex"
            } else {
                "fp_convert"
            };
            let start = self.bump().span;
            self.expect(
                &TokenKind::LParen,
                &format!("before the {operation} argument"),
            )?;
            let arg = self.expect_value(&format!("the {operation} argument"))?;
            self.expect(
                &TokenKind::RParen,
                &format!("after the {operation} argument"),
            )?;
            self.expect_keyword("from")?;
            let from = self.parse_bits_type()?;
            self.expect_keyword("to")?;
            let to = self.parse_bits_type()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpConvertEx {
                    arg,
                    from,
                    to,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                // The rounding-free form still takes a status: an exact
                // conversion rounds nothing but can still signal.
                let mut end = to.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpConvert {
                    arg,
                    from,
                    to,
                    daz,
                    status,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("fp_to_int") || self.is_keyword("fp_to_int_ex") {
            let explicit_round = self.is_keyword("fp_to_int_ex");
            let operation = if explicit_round {
                "fp_to_int_ex"
            } else {
                "fp_to_int"
            };
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness(operation)?;
            self.expect(
                &TokenKind::LParen,
                &format!("before the {operation} argument"),
            )?;
            let arg = self.expect_value(&format!("the {operation} argument"))?;
            self.expect(
                &TokenKind::RParen,
                &format!("after the {operation} argument"),
            )?;
            let to = self.parse_bits_suffix()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::FpToIntEx {
                    arg,
                    to,
                    signed,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                let end = to.span();
                Ok(Rvalue::FpToInt {
                    arg,
                    to,
                    signed,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("int_to_fp") || self.is_keyword("int_to_fp_ex") {
            let explicit_round = self.is_keyword("int_to_fp_ex");
            let operation = if explicit_round {
                "int_to_fp_ex"
            } else {
                "int_to_fp"
            };
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness(operation)?;
            self.expect(
                &TokenKind::LParen,
                &format!("before the {operation} argument"),
            )?;
            let arg = self.expect_value(&format!("the {operation} argument"))?;
            self.expect(
                &TokenKind::RParen,
                &format!("after the {operation} argument"),
            )?;
            let to = self.parse_bits_suffix()?;
            if explicit_round {
                let round = self.parse_round_source()?;
                let mut end = round.span();
                let status = self.parse_optional_status_binding(&mut end)?;
                Ok(Rvalue::IntToFpEx {
                    arg,
                    to,
                    signed,
                    round,
                    status,
                    span: start.to(end),
                })
            } else {
                let end = to.span();
                Ok(Rvalue::IntToFp {
                    arg,
                    to,
                    signed,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("vec_fp_binop_ex") {
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point operator")?;
            self.expect(&TokenKind::LParen, "before vec_fp_binop_ex arguments")?;
            let lhs = self.expect_value("the left vec_fp_binop_ex argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_binop_ex arguments")?;
            let rhs = self.expect_value("the right vec_fp_binop_ex argument")?;
            self.expect(&TokenKind::RParen, "after vec_fp_binop_ex arguments")?;
            let (elem_bits, lanes, _) = self.parse_lanes_suffix()?;
            let round = self.parse_round_source()?;
            let mut end = round.span();
            let status = self.parse_optional_status_binding(&mut end)?;
            Ok(Rvalue::VecFpBinOpEx {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                round,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_binop") {
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point operator")?;
            self.expect(&TokenKind::LParen, "before vec_fp_binop arguments")?;
            let lhs = self.expect_value("the left vec_fp_binop argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_binop arguments")?;
            let rhs = self.expect_value("the right vec_fp_binop argument")?;
            self.expect(&TokenKind::RParen, "after vec_fp_binop arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecFpBinOp {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_unop_ex") {
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point unary operator")?;
            self.expect(&TokenKind::LParen, "before the vec_fp_unop_ex argument")?;
            let arg = self.expect_value("the vec_fp_unop_ex argument")?;
            self.expect(&TokenKind::RParen, "after the vec_fp_unop_ex argument")?;
            let (elem_bits, lanes, _) = self.parse_lanes_suffix()?;
            let round = self.parse_round_source()?;
            let mut end = round.span();
            let status = self.parse_optional_status_binding(&mut end)?;
            Ok(Rvalue::VecFpUnOpEx {
                op,
                arg,
                elem_bits,
                lanes,
                round,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_fma_ex") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before vec_fp_fma_ex arguments")?;
            let a = self.expect_value("the first vec_fp_fma_ex argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_fma_ex arguments")?;
            let b = self.expect_value("the second vec_fp_fma_ex argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_fma_ex arguments")?;
            let c = self.expect_value("the third vec_fp_fma_ex argument")?;
            self.expect(&TokenKind::RParen, "after vec_fp_fma_ex arguments")?;
            let (elem_bits, lanes, _) = self.parse_lanes_suffix()?;
            let round = self.parse_round_source()?;
            let mut end = round.span();
            let status = self.parse_optional_status_binding(&mut end)?;
            Ok(Rvalue::VecFpFmaEx {
                a,
                b,
                c,
                elem_bits,
                lanes,
                round,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_convert_ex") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before the vec_fp_convert_ex argument")?;
            let arg = self.expect_value("the vec_fp_convert_ex argument")?;
            self.expect(&TokenKind::RParen, "after the vec_fp_convert_ex argument")?;
            self.expect_keyword("from")?;
            self.expect(&TokenKind::LParen, "after `from`")?;
            let from = self.parse_meta_expr()?;
            self.expect(&TokenKind::RParen, "to close `from(..)`")?;
            let (to, lanes, _) = self.parse_lanes_suffix()?;
            let round = self.parse_round_source()?;
            let mut end = round.span();
            let (daz, status) = self.parse_fp_modifiers(&mut end)?;
            Ok(Rvalue::VecFpConvertEx {
                arg,
                from,
                to,
                lanes,
                round,
                daz,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_to_int_ex") || self.is_keyword("vec_int_to_fp_ex") {
            let to_int = self.is_keyword("vec_fp_to_int_ex");
            let operation = if to_int {
                "vec_fp_to_int_ex"
            } else {
                "vec_int_to_fp_ex"
            };
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness(operation)?;
            self.expect(
                &TokenKind::LParen,
                &format!("before the {operation} argument"),
            )?;
            let arg = self.expect_value(&format!("the {operation} argument"))?;
            self.expect(
                &TokenKind::RParen,
                &format!("after the {operation} argument"),
            )?;
            self.expect_keyword("from")?;
            self.expect(&TokenKind::LParen, "after `from`")?;
            let from = self.parse_meta_expr()?;
            self.expect(&TokenKind::RParen, "to close `from(..)`")?;
            let (to, lanes, _) = self.parse_lanes_suffix()?;
            let round = self.parse_round_source()?;
            let mut end = round.span();
            if to_int {
                let (daz, status) = self.parse_fp_modifiers(&mut end)?;
                Ok(Rvalue::VecFpToIntEx {
                    signed,
                    arg,
                    from,
                    to,
                    lanes,
                    round,
                    daz,
                    status,
                    span: start.to(end),
                })
            } else {
                let status = self.parse_optional_status_binding(&mut end)?;
                Ok(Rvalue::VecIntToFpEx {
                    signed,
                    arg,
                    from,
                    to,
                    lanes,
                    round,
                    status,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("vec_resize") {
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness("vec_resize")?;
            self.expect(&TokenKind::LParen, "before the vec_resize argument")?;
            let arg = self.expect_value("the vec_resize argument")?;
            self.expect(&TokenKind::RParen, "after the vec_resize argument")?;
            self.expect_keyword("from")?;
            self.expect(&TokenKind::LParen, "after `from`")?;
            let from = self.parse_meta_expr()?;
            self.expect(&TokenKind::RParen, "to close `from(..)`")?;
            let (to, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecResize {
                signed,
                arg,
                from,
                to,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("funnel_shift") || self.is_keyword("vec_funnel_shift") {
            let packed = self.is_keyword("vec_funnel_shift");
            let start = self.bump().span;
            let direction = self.expect_ident("`left` or `right` after funnel_shift")?;
            let left = match direction.node.as_str() {
                "left" => true,
                "right" => false,
                other => {
                    return Err(self.error(
                        direction.span,
                        format!(
                            "funnel_shift direction must be `left` or `right`, found `{other}`"
                        ),
                    ))
                }
            };
            self.expect(&TokenKind::LParen, "before funnel_shift arguments")?;
            let hi = self.expect_value("the funnel_shift high operand")?;
            self.expect(&TokenKind::Comma, "between funnel_shift arguments")?;
            let lo = self.expect_value("the funnel_shift low operand")?;
            self.expect(&TokenKind::Comma, "between funnel_shift arguments")?;
            let count = self.expect_value("the funnel_shift count")?;
            self.expect(&TokenKind::RParen, "after funnel_shift arguments")?;
            if packed {
                let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
                Ok(Rvalue::VecFunnelShift {
                    left,
                    hi,
                    lo,
                    count,
                    elem_bits,
                    lanes,
                    span: start.to(end),
                })
            } else {
                let width = self.parse_bits_suffix()?;
                let end = width.span();
                Ok(Rvalue::FunnelShift {
                    left,
                    hi,
                    lo,
                    count,
                    width,
                    span: start.to(end),
                })
            }
        } else if self.is_keyword("vec_fp_unop") {
            let start = self.bump().span;
            let op = self.expect_ident("a floating-point unary operator")?;
            self.expect(&TokenKind::LParen, "before the vec_fp_unop argument")?;
            let arg = self.expect_value("the vec_fp_unop argument")?;
            self.expect(&TokenKind::RParen, "after the vec_fp_unop argument")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecFpUnOp {
                op,
                arg,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_fma") {
            let start = self.bump().span;
            self.expect(&TokenKind::LParen, "before vec_fp_fma arguments")?;
            let a = self.expect_value("the first vec_fp_fma argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_fma arguments")?;
            let b = self.expect_value("the second vec_fp_fma argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_fma arguments")?;
            let c = self.expect_value("the third vec_fp_fma argument")?;
            self.expect(&TokenKind::RParen, "after vec_fp_fma arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecFpFma {
                a,
                b,
                c,
                elem_bits,
                lanes,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_int_to_fp") {
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness("vec_int_to_fp")?;
            self.expect(&TokenKind::LParen, "before the vec_int_to_fp argument")?;
            let arg = self.expect_value("the vec_int_to_fp argument")?;
            self.expect(&TokenKind::RParen, "after the vec_int_to_fp argument")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecIntToFp {
                arg,
                elem_bits,
                lanes,
                signed,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_to_int") {
            let start = self.bump().span;
            let signed = self.parse_conversion_signedness("vec_fp_to_int")?;
            self.expect(&TokenKind::LParen, "before the vec_fp_to_int argument")?;
            let arg = self.expect_value("the vec_fp_to_int argument")?;
            self.expect(&TokenKind::RParen, "after the vec_fp_to_int argument")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            Ok(Rvalue::VecFpToInt {
                arg,
                elem_bits,
                lanes,
                signed,
                span: start.to(end),
            })
        } else if self.is_keyword("vec_fp_compare") {
            let start = self.bump().span;
            let pred = self.expect_ident("a floating-point comparison predicate")?;
            self.expect(&TokenKind::LParen, "before vec_fp_compare arguments")?;
            let lhs = self.expect_value("the left vec_fp_compare argument")?;
            self.expect(&TokenKind::Comma, "between vec_fp_compare arguments")?;
            let rhs = self.expect_value("the right vec_fp_compare argument")?;
            self.expect(&TokenKind::RParen, "after vec_fp_compare arguments")?;
            let (elem_bits, lanes, end) = self.parse_lanes_suffix()?;
            let mut end = end;
            let status = self.parse_optional_status_binding(&mut end)?;
            Ok(Rvalue::VecFpCompare {
                pred,
                lhs,
                rhs,
                elem_bits,
                lanes,
                status,
                span: start.to(end),
            })
        } else if self.is_keyword("eval_cond") {
            let start = self.bump().span;
            let source = self.expect_ident("a condition source (`insn_predicate`)")?;
            let end = source.span;
            Ok(Rvalue::EvalCond {
                source,
                span: start.to(end),
            })
        } else if self.is_keyword("effective_address") {
            let start = self.bump().span;
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            let end = operand.span();
            Ok(Rvalue::EffectiveAddress {
                operand,
                span: start.to(end),
            })
        } else if self.is_keyword("effective_offset") {
            let start = self.bump().span;
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            let end = operand.span();
            Ok(Rvalue::EffectiveOffset {
                operand,
                span: start.to(end),
            })
        } else if self.is_keyword("memory_base") {
            let start = self.bump().span;
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            let end = operand.span();
            Ok(Rvalue::MemoryBase {
                operand,
                span: start.to(end),
            })
        } else if self.is_keyword("memory_index") {
            let start = self.bump().span;
            self.expect_keyword("operand")?;
            let operand = self.parse_meta_expr()?;
            let end = operand.span();
            Ok(Rvalue::MemoryIndex {
                operand,
                span: start.to(end),
            })
        } else if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_at(1).kind, TokenKind::LBracket)
        {
            let value = self.expect_ident("a bit-slice source value")?;
            self.bump(); // `[`
            if matches!(self.peek().kind, TokenKind::Ident(_))
                && matches!(self.peek_at(1).kind, TokenKind::Dot)
            {
                let reg = self.expect_ident("a register name in bitfield slice")?;
                self.expect(&TokenKind::Dot, "after register name in bitfield slice")?;
                let field = self.expect_ident("a field name after `.`")?;
                let end = self.expect(&TokenKind::RBracket, "after bitfield slice")?;
                let span = value.span.to(end);
                let dummy = MetaExpr::Lit(Spanned::new(0, span));
                Ok(Rvalue::BitSlice {
                    value,
                    hi: dummy.clone(),
                    lo: dummy,
                    field: Some((reg, field)),
                    span,
                })
            } else {
                let hi = self.parse_meta_expr()?;
                self.expect(
                    &TokenKind::Colon,
                    "between `hi` and `lo` in `[hi:lo]` bit-slice",
                )?;
                let lo = self.parse_meta_expr()?;
                let end = self.expect(&TokenKind::RBracket, "after `[hi:lo]` bit-slice")?;
                let span = value.span.to(end);
                Ok(Rvalue::BitSlice {
                    value,
                    hi,
                    lo,
                    field: None,
                    span,
                })
            }
        } else {
            Err(self.error(
                self.peek().span,
                format!(
                    "expected an expression (`read operand`/`read reg`/`read flag`/`read write_mask`, `load`, `const`, `select`, `binop`/`unop`/`vec_binop`/`vec_unop`/`vec_compare`/`vec_reduce`/`fp_binop`/`fp_binop_ex`/`fp_compare`/`fp_fma`/`fp_fma_ex`/`fp_convert`/`fp_convert_ex`/`fp_to_int`/`fp_to_int_ex`/`int_to_fp`/`int_to_fp_ex`/`vec_fp_binop`/`vec_fp_fma`/`vec_int_to_fp`/`vec_fp_to_int`/`vec_fp_compare`/`fp_unop`/`fp_unop_ex`, `extend`/`zext`/`sext`/`trunc`, `snapshot`, `eval_cond`, `effective_address`, `effective_offset`, `memory_base`, `memory_index`, or `lut`), found {}",
                    self.peek().describe()
                ),
            ))
        }
    }

    /// Parse a trailing `: bits< MetaExpr >` type ascription.
    fn parse_bits_suffix(&mut self) -> Result<MetaExpr, Diagnostic> {
        self.expect(&TokenKind::Colon, "before a `bits<..>` type")?;
        self.parse_bits_type()
    }

    /// Parse a bare `bits< MetaExpr >` type after a descriptive keyword.
    fn parse_bits_type(&mut self) -> Result<MetaExpr, Diagnostic> {
        self.expect_keyword("bits")?;
        self.expect(&TokenKind::LAngle, "after `bits`")?;
        let width = self.parse_meta_expr()?;
        self.expect(&TokenKind::RAngle, "to close `bits<..>`")?;
        Ok(width)
    }

    /// Parse a trailing `lanes( elem_bits, lanes )` vector shape ascription,
    /// returning both meta-expressions and the closing span.
    fn parse_lanes_suffix(&mut self) -> Result<(MetaExpr, MetaExpr, Span), Diagnostic> {
        self.expect_keyword("lanes")?;
        self.expect(&TokenKind::LParen, "after `lanes`")?;
        let elem_bits = self.parse_meta_expr()?;
        self.expect(&TokenKind::Comma, "between `lanes` arguments")?;
        let lanes = self.parse_meta_expr()?;
        let end = self.expect(&TokenKind::RParen, "to close `lanes(..)`")?;
        Ok((elem_bits, lanes, end))
    }

    /// `signed`, `unsigned`, or any other name — a `signedness` parameter,
    /// checked when the body is lowered.
    fn parse_conversion_signedness(
        &mut self,
        _operation: &str,
    ) -> Result<crate::ast::Signedness, Diagnostic> {
        let signedness = self.expect_ident("`signed`, `unsigned`, or a signedness parameter")?;
        Ok(match signedness.node.as_str() {
            "signed" => crate::ast::Signedness::Signed,
            "unsigned" => crate::ast::Signedness::Unsigned,
            _ => crate::ast::Signedness::Param(signedness),
        })
    }

    /// Parse an exact core rounding source: `round(static <mode>)`,
    /// `round(operand N)`, `round(embedded)`, or `round(control_reg <register>)`.
    /// The optional trailing `status(NAME)` clause on a floating-point `*_ex`
    /// rvalue, binding the operation's IEEE exception output to its own slot.
    ///
    /// Shaped like `round(..)` deliberately: it is the same kind of thing, an
    /// extra contract on one operation. A separate statement form would have
    /// given one micro-op two spellings. Absence lowers to `status: None`, which
    /// means "this program does not model FP exception status" rather than "this
    /// operation raises none".
    fn parse_fp_modifiers(
        &mut self,
        end: &mut Span,
    ) -> Result<(Option<Spanned<String>>, Option<StatusBinding>), Diagnostic> {
        let mut daz = None;
        let mut status = None;
        while self.is_keyword("daz") || self.is_keyword("status") {
            if self.is_keyword("daz") {
                let kw = self.bump().span;
                if daz.is_some() {
                    return Err(self.error(kw, "duplicate `daz(...)` modifier"));
                }
                self.expect(&TokenKind::LParen, "after `daz`")?;
                let reg = self.expect_ident("a control register name inside `daz(...)`")?;
                *end = self.expect(&TokenKind::RParen, "after the `daz(...)` register name")?;
                daz = Some(reg);
            } else {
                if status.is_some() {
                    return Err(self.error(self.peek().span, "duplicate `status(...)` modifier"));
                }
                status = self.parse_optional_status_binding(end)?;
            }
        }
        Ok((daz, status))
    }

    fn parse_optional_status_binding(
        &mut self,
        end: &mut Span,
    ) -> Result<Option<StatusBinding>, Diagnostic> {
        if !self.is_keyword("status") {
            return Ok(None);
        }
        self.bump();
        self.expect(&TokenKind::LParen, "before the status binding name")?;
        let name = self.expect_binding_name("a name for the IEEE status output")?;
        // The same `@slot(n)` pin a `let` takes, for the same reason: a body
        // that pins its slots has to be able to place this binding too.
        let slot = if matches!(self.peek().kind, TokenKind::At) {
            self.bump();
            let annotation = self.expect_ident("`slot` after `@` in a status binding")?;
            if annotation.node != "slot" {
                return Err(self.error(
                    annotation.span,
                    format!(
                        "unknown status annotation `@{}`; expected `@slot(n)`",
                        annotation.node
                    ),
                ));
            }
            self.expect(&TokenKind::LParen, "after `@slot`")?;
            let slot = self.expect_int("an explicit destination slot")?;
            self.expect(&TokenKind::RParen, "after the explicit destination slot")?;
            Some(slot)
        } else {
            None
        };
        *end = self.expect(&TokenKind::RParen, "after the status binding name")?;
        Ok(Some(StatusBinding { name, slot }))
    }

    fn parse_round_source(&mut self) -> Result<RoundSource, Diagnostic> {
        let start = self.expect_keyword("round")?;
        self.expect(&TokenKind::LParen, "after `round`")?;
        let source = self.expect_ident(
            "the rounding source `static`, `operand`, `embedded`, or `control_reg`",
        )?;
        if source.node == "embedded" {
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                let ctrl = self.expect_ident("`control_reg` after `embedded,`")?;
                if ctrl.node != "control_reg" {
                    return Err(self.error(
                        ctrl.span,
                        format!(
                            "unknown rounding qualifier `{}`; expected `control_reg`",
                            ctrl.node
                        ),
                    ));
                }
                let register = self.expect_ident("a register name after `control_reg`")?;
                let end = self.expect(&TokenKind::RParen, "after the control register name")?;
                return Ok(RoundSource::EmbeddedWithControlReg {
                    register,
                    span: start.to(end),
                });
            }
            let end = self.expect(&TokenKind::RParen, "after `embedded`")?;
            return Ok(RoundSource::Embedded {
                span: start.to(end),
            });
        }
        if source.node == "control_reg" {
            let register = self.expect_ident("a register name after `control_reg`")?;
            let end = self.expect(&TokenKind::RParen, "after the control register name")?;
            return Ok(RoundSource::ControlReg {
                register,
                span: start.to(end),
            });
        }
        if source.node == "operand" {
            let operand = self.expect_int("an instruction operand index after `operand`")?;
            let end = self.expect(&TokenKind::RParen, "after the rounding operand index")?;
            return Ok(RoundSource::Operand {
                operand,
                span: start.to(end),
            });
        }
        if source.node != "static" {
            return Err(self.error(
                source.span,
                format!(
                    "unknown rounding source `{}`; expected `static`, `operand`, `embedded`, or `control_reg`",
                    source.node
                ),
            ));
        }
        let mode = self.expect_ident(
            "a static rounding mode (`zero`, `nearest`, `nearest_away`, `up`, `down`, `odd`, or `dynamic`)",
        )?;
        let parsed = match mode.node.as_str() {
            "dynamic" => RoundMode::Dynamic,
            "nearest_away" => RoundMode::NearestAway,
            "nearest" => RoundMode::Nearest,
            "zero" => RoundMode::Zero,
            "up" => RoundMode::Up,
            "down" => RoundMode::Down,
            "odd" => RoundMode::Odd,
            _ => {
                // Any other name is a `round` parameter, checked when lowered.
                let end = self.expect(&TokenKind::RParen, "after the static rounding mode")?;
                return Ok(RoundSource::StaticParam {
                    name: mode,
                    span: start.to(end),
                });
            }
        };
        let end = self.expect(&TokenKind::RParen, "after the static rounding mode")?;
        Ok(RoundSource::Static {
            mode: Spanned::new(parsed, mode.span),
            span: start.to(end),
        })
    }

    /// Parse an emit-time meta expression: a literal, a named builtin/parameter,
    /// or a builtin call `name(args...)` (e.g. `shr(stack_width, 3)`).
    fn parse_meta_expr(&mut self) -> Result<MetaExpr, Diagnostic> {
        let token = self.peek();
        match &token.kind {
            TokenKind::Tilde => {
                let start = token.span;
                self.bump();
                let inner = self.parse_meta_expr()?;
                let span = start.to(inner.span());
                let builtin = Spanned::new("bitnot".to_owned(), start);
                Ok(MetaExpr::Call(builtin, vec![inner], span))
            }
            TokenKind::Int(value) => {
                let spanned = Spanned::new(*value, token.span);
                self.bump();
                Ok(MetaExpr::Lit(spanned))
            }
            TokenKind::Ident(name) => {
                let head = Spanned::new(name.clone(), token.span);
                self.bump();
                if matches!(self.peek().kind, TokenKind::LParen) {
                    self.bump();
                    let mut args = Vec::new();
                    if !matches!(self.peek().kind, TokenKind::RParen) {
                        loop {
                            args.push(self.parse_meta_expr()?);
                            match &self.peek().kind {
                                TokenKind::Comma => {
                                    self.bump();
                                }
                                TokenKind::RParen => break,
                                _ => {
                                    return Err(self.error(
                                        self.peek().span,
                                        format!(
                                            "expected `,` or `)` in a meta-expression call, found {}",
                                            self.peek().describe()
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                    let end = self.expect(&TokenKind::RParen, "after meta-expression arguments")?;
                    let span = head.span.to(end);
                    Ok(MetaExpr::Call(head, args, span))
                } else if matches!(self.peek().kind, TokenKind::LBracket) {
                    // `NAME[k]` is sugar for `table_at(NAME, k)`.
                    self.bump();
                    let index = self.parse_meta_expr()?;
                    let end = self.expect(&TokenKind::RBracket, "after a table index")?;
                    let span = head.span.to(end);
                    let builtin = Spanned::new("table_at".to_owned(), head.span);
                    Ok(MetaExpr::Call(
                        builtin,
                        vec![MetaExpr::Name(head), index],
                        span,
                    ))
                } else {
                    Ok(MetaExpr::Name(head))
                }
            }
            _ => Err(self.error(
                token.span,
                format!(
                    "expected a meta expression (literal, builtin, or call), found {}",
                    token.describe()
                ),
            )),
        }
    }

    fn parse_write(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_keyword("write")?;
        if self.is_keyword("masked") {
            self.bump();
            self.expect_keyword("operand")?;
            let operand = self.expect_int("an operand index after `write masked operand`")?;
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write")?;
            let (elem_bits, lanes, _) = self.parse_lanes_suffix()?;
            let end = self.expect(&TokenKind::Semi, "after a `write masked operand` statement")?;
            return Ok(Stmt::WriteMasked(WriteMaskedStmt {
                operand,
                value,
                elem_bits,
                lanes,
                span: start.to(end),
            }));
        }
        if self.is_keyword("write_mask") {
            self.bump();
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write")?;
            let width = self.parse_bits_suffix()?;
            let end = self.expect(&TokenKind::Semi, "after a `write write_mask` statement")?;
            return Ok(Stmt::WriteWriteMask(WriteWriteMaskStmt {
                value,
                width,
                span: start.to(end),
            }));
        }
        if self.is_keyword("field") {
            self.bump();
            let register = self.expect_ident("a register name after `write field`")?;
            let index = self.parse_reg_index()?;
            self.expect(
                &TokenKind::Dot,
                "between register and field name in `write field`",
            )?;
            let field = self.expect_ident("a field name after `.`")?;
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write to the field")?;
            let raw = self.is_keyword("raw");
            if raw {
                self.bump();
            }
            let end = self.expect(&TokenKind::Semi, "after a `write field` statement")?;
            return Ok(Stmt::WriteField(WriteFieldStmt {
                register,
                index,
                field,
                value,
                raw,
                span: start.to(end),
            }));
        }
        if self.is_keyword("reg") {
            self.bump();
            let register = self.expect_ident("a register name after `write reg`")?;
            let index = self.parse_reg_index()?;
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write")?;
            let width = self.parse_bits_suffix()?;
            let raw = self.is_keyword("raw");
            if raw {
                self.bump();
            }
            let end = self.expect(&TokenKind::Semi, "after a `write reg` statement")?;
            return Ok(Stmt::WriteReg(WriteRegStmt {
                register,
                index,
                raw,
                value,
                width,
                span: start.to(end),
            }));
        }
        if self.is_keyword("decoded") {
            self.bump();
            self.expect_keyword("operand")?;
            let operand = self.parse_decoded_operand_ref()?;
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write")?;
            let width = self.parse_bits_suffix()?;
            self.expect_keyword("parent")?;
            let parent_bits = self.expect_bits_literal("after decoded-register parent")?;
            let extension_name = self.expect_ident("a decoded-register parent effect")?;
            let extension = match extension_name.node.as_str() {
                "preserve" => architectura_core::FormRegisterWriteExtension::Preserve,
                "zero_extend" => architectura_core::FormRegisterWriteExtension::ZeroExtend,
                "sign_extend" => architectura_core::FormRegisterWriteExtension::SignExtend,
                other => return Err(self.error(extension_name.span, format!("unknown decoded-register parent effect `{other}`; expected `preserve`, `zero_extend`, or `sign_extend`"))),
            };
            let end = self.expect(&TokenKind::Semi, "after a decoded-register write")?;
            return Ok(Stmt::WriteDecodedReg(WriteDecodedRegStmt {
                operand,
                value,
                width,
                parent_bits,
                extension: Spanned::new(extension, extension_name.span),
                span: start.to(end),
            }));
        }
        if self.is_keyword("flag") {
            self.bump();
            let flag = self.expect_ident("a flag name after `write flag`")?;
            self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
            let value = self.expect_value("the value to write")?;
            let end = self.expect(&TokenKind::Semi, "after a `write flag` statement")?;
            return Ok(Stmt::WriteFlag(WriteFlagStmt {
                flag,
                value,
                span: start.to(end),
            }));
        }
        self.expect_keyword("operand")?;
        let operand = self.parse_meta_expr()?;
        self.expect(&TokenKind::Arrow, "before the written value (`<-`)")?;
        let value = self.expect_value("the value to write")?;
        let end = self.expect(&TokenKind::Semi, "after a `write` statement")?;
        Ok(Stmt::Write(WriteStmt {
            operand,
            value,
            expected_width: None,
            span: start.to(end),
        }))
    }

    fn parse_finish(&mut self) -> Result<FinishStmt, Diagnostic> {
        let start = self.expect_keyword("finish")?;
        let effect_ident =
            self.expect_ident("a terminal effect (`fallthrough`, `rep`, or `loop_latch`)")?;
        let effect = match effect_ident.node.as_str() {
            "fallthrough" => FinishEffect::FallThrough,
            "rep" => {
                let cond = self.expect_value("the REP condition value")?;
                self.expect_keyword("body")?;
                let body = self.expect_ident("the REP body subprogram")?;
                self.expect_keyword("latch")?;
                let latch = self.expect_ident("the REP latch subprogram")?;
                FinishEffect::Rep { cond, body, latch }
            }
            "loop_latch" => FinishEffect::LoopLatch {
                cond: self.expect_value("the loop-latch condition value")?,
            },
            other => {
                return Err(self.error(
                    effect_ident.span,
                    format!(
                        "unsupported terminal effect `{other}`; expected `fallthrough`, `rep`, or `loop_latch`"
                    ),
                ));
            }
        };
        let end = self.expect(&TokenKind::Semi, "after a `finish` statement")?;
        Ok(FinishStmt {
            effect: Spanned::new(effect, effect_ident.span),
            span: start.to(end),
        })
    }

    fn parse_program(&mut self) -> Result<ProgramDecl, Diagnostic> {
        let start = self.expect_keyword("program")?;
        let symbol = self.expect_ident("a program symbol name")?;
        let DeclAnnotations {
            slots,
            identity,
            no_hoist,
            exact,
            fidelity,
            preserve_form,
            lint,
            allows,
            ..
        } = self.parse_decl_annotations(AnnotationSites::PROGRAM)?;
        let route_kind = if self.is_keyword("atomic") {
            self.bump();
            RouteKind::Atomic
        } else {
            RouteKind::Ordinary
        };
        self.expect_keyword("route")?;
        let route_token = self.peek();
        let route = if let TokenKind::Str(text) = &route_token.kind {
            let spanned = Spanned::new(text.clone(), route_token.span);
            self.bump();
            spanned
        } else {
            return Err(self.error(
                route_token.span,
                format!(
                    "expected a quoted mnemonic route, found {}",
                    route_token.describe()
                ),
            ));
        };
        let compound = if self.is_keyword("compound") {
            self.parse_compound_members()?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::Eq, "before the template instantiation")?;
        let template = self.expect_ident("a template name to instantiate")?;
        // The type-argument list is optional: a template with no type parameters
        // may be instantiated as `name(args)`, `name<>(args)`, or omitted entirely.
        let mut type_args = Vec::new();
        if matches!(self.peek().kind, TokenKind::LAngle) {
            self.bump();
            while !matches!(self.peek().kind, TokenKind::RAngle) {
                type_args.push(self.expect_ident("a template type argument")?);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RAngle, "to close template type arguments")?;
        }
        let mut width_args = Vec::new();
        self.expect(&TokenKind::LParen, "before template value arguments")?;
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                width_args.push(self.expect_int("a template width argument")?);
                match &self.peek().kind {
                    TokenKind::Comma => {
                        self.bump();
                    }
                    TokenKind::RParen => break,
                    _ => {
                        return Err(self.error(
                            self.peek().span,
                            format!(
                                "expected `,` or `)` in template value arguments, found {}",
                                self.peek().describe()
                            ),
                        ));
                    }
                }
            }
        }
        self.expect(&TokenKind::RParen, "after template value arguments")?;
        let end = self.expect(&TokenKind::Semi, "after a `program` item")?;
        Ok(ProgramDecl {
            symbol,
            slots,
            identity,
            no_hoist: no_hoist.is_some(),
            exact: exact.is_some(),
            fidelity,
            preserve_form: preserve_form.is_some(),
            lint: lint.is_some(),
            allows,
            route,
            route_kind,
            template,
            type_args,
            width_args,
            compound,
            span: start.to(end),
        })
    }

    /// ```text
    /// form MOV_RM64_R64 for MOV {
    ///   decoder "Mov_rm64_r64";
    ///   family legacy;
    ///   modes(64);
    ///   features(SSE2);
    ///   lowering copy;
    ///   operand 0 write rm gpr : bits<64>;
    ///   operand 1 read reg gpr : bits<64>;
    /// }
    /// ```
    fn parse_form(&mut self) -> Result<FormDecl, Diagnostic> {
        let start = self.expect_keyword("form")?;
        let name = self.expect_ident("a form name")?;
        self.expect_keyword("for")?;
        let semantic = self.expect_ident("the routed semantic-program symbol after `for`")?;
        let DeclAnnotations { allows, .. } = self.parse_decl_annotations(AnnotationSites::FORM)?;
        let brace = self.expect(&TokenKind::LBrace, "before form fields")?;
        let mut decoder = None;
        let mut family = None;
        let mut modes = None;
        let mut features: Vec<Spanned<String>> = Vec::new();
        let mut lowering = None;
        let mut operands = Vec::new();
        let mut fixed_operands = Vec::new();
        let mut implicit_operands = Vec::new();
        let mut mask = None;
        let mut sae = None;
        let mut embedded_rounding = None;
        let mut prefixes = FormPrefixesDecl::default();
        let mut vsib = Vec::new();
        let mut evex_b = None;
        let mut immediates = Vec::new();
        let mut upper_lane_writes = Vec::new();
        let mut operand_alternatives = Vec::new();
        let mut memory_effects = Vec::new();
        let mut addresses = Vec::new();
        let mut mvex_operands = Vec::new();
        let mut mvex_eviction_hint = None;

        #[allow(clippy::too_many_arguments)]
        fn parse_form_fields(
            this: &mut Parser<'_>,
            brace: Span,
            decoder: &mut Option<Spanned<String>>,
            family: &mut Option<Spanned<String>>,
            modes: &mut Option<Vec<Spanned<i64>>>,
            features: &mut Vec<Spanned<String>>,
            lowering: &mut Option<Spanned<String>>,
            operands: &mut Vec<FormOperandDecl>,
            fixed_operands: &mut Vec<FormFixedOperandDecl>,
            implicit_operands: &mut Vec<FormImplicitOperandDecl>,
            mask: &mut Option<FormMaskDecoratorDecl>,
            sae: &mut Option<Spanned<architectura_core::FormDecoratorAvailability>>,
            embedded_rounding: &mut Option<Vec<Spanned<architectura_core::FormRoundingMode>>>,
            prefixes: &mut FormPrefixesDecl,
            vsib: &mut Vec<FormVsibAddressDecl>,
            evex_b: &mut Option<FormEvexBDecl>,
            immediates: &mut Vec<FormImmediateEncodingDecl>,
            upper_lane_writes: &mut Vec<FormUpperLaneWriteDecl>,
            operand_alternatives: &mut Vec<FormOperandEncodingAlternativeDecl>,
            memory_effects: &mut Vec<FormMemoryEffectDecl>,
            addresses: &mut Vec<FormAddressEncodingDecl>,
            mvex_operands: &mut Vec<FormMvexOperandDecl>,
            mvex_eviction_hint: &mut Option<Spanned<architectura_core::FormMvexEvictionHint>>,
        ) -> Result<(), Diagnostic> {
            while !matches!(this.peek().kind, TokenKind::RBrace) {
                if this.at_eof() {
                    return Err(this.error(brace, "unterminated `form` declaration"));
                }
                if this.is_keyword("static") && this.is_keyword_at(1, "if") {
                    this.expect_keyword("static")?;
                    this.expect_keyword("if")?;
                    let cond_expr = this.parse_meta_expr()?;
                    let cond = eval_const_meta(&cond_expr)?;
                    let then_tokens = this.capture_balanced_brace_tokens("form `static if`")?;
                    let else_tokens = if this.is_keyword("else") {
                        this.bump();
                        Some(this.capture_balanced_brace_tokens("form `static if ... else`")?)
                    } else {
                        None
                    };
                    let chosen = if cond != 0 {
                        Some(then_tokens)
                    } else {
                        else_tokens
                    };
                    if let Some(mut branch_tokens) = chosen {
                        let close_span = this.previous_span();
                        branch_tokens.push(Token {
                            kind: TokenKind::RBrace,
                            span: close_span,
                        });
                        branch_tokens.push(Token {
                            kind: TokenKind::Eof,
                            span: close_span,
                        });
                        let mut sub = Parser {
                            tokens: &branch_tokens,
                            position: 0,
                            pre_stmts: Vec::new(),
                            next_tmp_id: this.next_tmp_id,
                        };
                        parse_form_fields(
                            &mut sub,
                            close_span,
                            decoder,
                            family,
                            modes,
                            features,
                            lowering,
                            operands,
                            fixed_operands,
                            implicit_operands,
                            mask,
                            sae,
                            embedded_rounding,
                            prefixes,
                            vsib,
                            evex_b,
                            immediates,
                            upper_lane_writes,
                            operand_alternatives,
                            memory_effects,
                            addresses,
                            mvex_operands,
                            mvex_eviction_hint,
                        )?;
                        this.next_tmp_id = sub.next_tmp_id;
                    }
                } else if this.is_keyword("decoder") {
                    let field = this.expect_keyword("decoder")?;
                    if decoder.is_some() {
                        return Err(this.error(field, "duplicate `decoder` form field"));
                    }
                    *decoder = Some(this.expect_string("a quoted decoder form identity")?);
                    this.expect(&TokenKind::Semi, "after a form decoder identity")?;
                } else if this.is_keyword("family") {
                    let field = this.expect_keyword("family")?;
                    if family.is_some() {
                        return Err(this.error(field, "duplicate `family` form field"));
                    }
                    *family = Some(this.expect_ident("an encoding family name")?);
                    this.expect(&TokenKind::Semi, "after a form family")?;
                } else if this.is_keyword("modes") {
                    let field = this.expect_keyword("modes")?;
                    if modes.is_some() {
                        return Err(this.error(field, "duplicate `modes` form field"));
                    }
                    *modes = Some(this.parse_form_integer_list("execution-mode widths")?);
                    this.expect(&TokenKind::Semi, "after form modes")?;
                } else if this.is_keyword("features") {
                    this.expect_keyword("features")?;
                    for feat in this.parse_form_ident_list("feature names")? {
                        if !features.iter().any(|existing| existing.node == feat.node) {
                            features.push(feat);
                        }
                    }
                    this.expect(&TokenKind::Semi, "after form features")?;
                } else if this.is_keyword("lowering") {
                    let field = this.expect_keyword("lowering")?;
                    if lowering.is_some() {
                        return Err(this.error(field, "duplicate `lowering` form field"));
                    }
                    *lowering = Some(this.expect_ident("a lowering intent")?);
                    this.expect(&TokenKind::Semi, "after a lowering intent")?;
                } else if this.is_keyword("operand") {
                    operands.push(this.parse_form_operand()?);
                } else if this.is_keyword("fixed") {
                    fixed_operands.push(this.parse_form_fixed_operand()?);
                } else if this.is_keyword("implicit") {
                    implicit_operands.push(this.parse_form_implicit_operand()?);
                } else if this.is_keyword("mask") {
                    let field = this.expect_keyword("mask")?;
                    if mask.is_some() {
                        return Err(this.error(field, "duplicate `mask` form field"));
                    }
                    *mask = Some(this.parse_form_mask_decorator(field)?);
                } else if this.is_keyword("sae") {
                    let field = this.expect_keyword("sae")?;
                    if sae.is_some() {
                        return Err(this.error(field, "duplicate `sae` form field"));
                    }
                    *sae = Some(this.parse_form_decorator_availability("SAE availability")?);
                    this.expect(&TokenKind::Semi, "after SAE availability")?;
                } else if this.is_keyword("rounding") {
                    let field = this.expect_keyword("rounding")?;
                    if embedded_rounding.is_some() {
                        return Err(this.error(field, "duplicate `rounding` form field"));
                    }
                    *embedded_rounding = Some(this.parse_form_rounding_list()?);
                    this.expect(&TokenKind::Semi, "after embedded rounding modes")?;
                } else if this.is_keyword("prefix") {
                    let field = this.expect_keyword("prefix")?;
                    let prefix = this.expect_ident("a form prefix (`lock`, `rep`, or `repne`)")?;
                    let availability =
                        this.parse_form_decorator_availability("prefix availability")?;
                    let slot = match prefix.node.as_str() {
                        "lock" => &mut prefixes.lock,
                        "rep" => &mut prefixes.rep,
                        "repne" => &mut prefixes.repne,
                        other => {
                            return Err(this.error(
                                prefix.span,
                                format!(
                                "unknown form prefix `{other}`; expected `lock`, `rep`, or `repne`"
                            ),
                            ))
                        }
                    };
                    if slot.is_some() {
                        return Err(this.error(
                            field,
                            format!("duplicate `{}` prefix form field", prefix.node),
                        ));
                    }
                    *slot = Some(availability);
                    this.expect(&TokenKind::Semi, "after prefix availability")?;
                } else if this.is_keyword("vsib") {
                    vsib.push(this.parse_form_vsib_address()?);
                } else if this.is_keyword("evex_b") {
                    let field = this.expect_keyword("evex_b")?;
                    if evex_b.is_some() {
                        return Err(this.error(field, "duplicate `evex_b` form field"));
                    }
                    *evex_b = Some(this.parse_form_evex_b(field)?);
                } else if this.is_keyword("immediate") {
                    immediates.push(this.parse_form_immediate_encoding()?);
                } else if this.is_keyword("upper_lanes") {
                    upper_lane_writes.push(this.parse_form_upper_lane_write()?);
                } else if this.is_keyword("alternative") {
                    operand_alternatives.push(this.parse_form_operand_alternative()?);
                } else if this.is_keyword("memory") {
                    memory_effects.push(this.parse_form_memory_effect()?);
                } else if this.is_keyword("address") {
                    addresses.push(this.parse_form_address_encoding()?);
                } else if this.is_keyword("mvex") {
                    let field = this.expect_keyword("mvex")?;
                    if this.is_keyword("eviction_hint") {
                        if mvex_eviction_hint.is_some() {
                            return Err(
                                this.error(field, "duplicate `mvex eviction_hint` form field")
                            );
                        }
                        *mvex_eviction_hint = Some(this.parse_form_mvex_eviction_hint()?);
                    } else {
                        mvex_operands.push(this.parse_form_mvex_operand(field)?);
                    }
                } else {
                    return Err(this.error(this.peek().span, "expected a form descriptor field"));
                }
            }
            Ok(())
        }

        parse_form_fields(
            self,
            brace,
            &mut decoder,
            &mut family,
            &mut modes,
            &mut features,
            &mut lowering,
            &mut operands,
            &mut fixed_operands,
            &mut implicit_operands,
            &mut mask,
            &mut sae,
            &mut embedded_rounding,
            &mut prefixes,
            &mut vsib,
            &mut evex_b,
            &mut immediates,
            &mut upper_lane_writes,
            &mut operand_alternatives,
            &mut memory_effects,
            &mut addresses,
            &mut mvex_operands,
            &mut mvex_eviction_hint,
        )?;
        let end = self.expect(&TokenKind::RBrace, "after form fields")?;
        let decoder =
            decoder.ok_or_else(|| self.error(brace, "form is missing required `decoder` field"))?;
        let family =
            family.ok_or_else(|| self.error(brace, "form is missing required `family` field"))?;
        let modes =
            modes.ok_or_else(|| self.error(brace, "form is missing required `modes` field"))?;
        Ok(FormDecl {
            name,
            semantic,
            decoder,
            family,
            modes,
            features,
            lowering,
            operands,
            fixed_operands,
            implicit_operands,
            mask,
            sae,
            embedded_rounding: embedded_rounding.unwrap_or_default(),
            prefixes,
            vsib,
            evex_b,
            immediates,
            upper_lane_writes,
            operand_alternatives,
            memory_effects,
            addresses,
            mvex_operands,
            mvex_eviction_hint,
            allows,
            span: start.to(end),
        })
    }

    fn parse_form_integer_list(
        &mut self,
        description: &str,
    ) -> Result<Vec<Spanned<i64>>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before a parenthesized form list")?;
        let mut values = Vec::new();
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                values.push(self.expect_int(description)?);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "after a parenthesized form list")?;
        Ok(values)
    }

    fn parse_form_ident_list(
        &mut self,
        description: &str,
    ) -> Result<Vec<Spanned<String>>, Diagnostic> {
        self.expect(&TokenKind::LParen, "before a parenthesized form list")?;
        let mut values = Vec::new();
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                values.push(self.expect_ident(description)?);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "after a parenthesized form list")?;
        Ok(values)
    }

    fn parse_form_decorator_availability(
        &mut self,
        context: &str,
    ) -> Result<Spanned<architectura_core::FormDecoratorAvailability>, Diagnostic> {
        use architectura_core::FormDecoratorAvailability as Availability;

        let token = self.expect_ident(context)?;
        let availability = match token.node.as_str() {
            "forbidden" => Availability::Forbidden,
            "optional" => Availability::Optional,
            "required" => Availability::Required,
            other => {
                return Err(self.error(
                    token.span,
                    format!(
                        "unknown {context} `{other}`; expected `forbidden`, `optional`, or `required`"
                    ),
                ));
            }
        };
        Ok(Spanned::new(availability, token.span))
    }

    fn parse_form_rounding_list(
        &mut self,
    ) -> Result<Vec<Spanned<architectura_core::FormRoundingMode>>, Diagnostic> {
        use architectura_core::FormRoundingMode as Rounding;

        self.expect(&TokenKind::LParen, "before embedded rounding modes")?;
        let mut modes = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            let token = self.expect_ident("an embedded rounding mode")?;
            let mode = match token.node.as_str() {
                "nearest" => Rounding::Nearest,
                "down" => Rounding::Down,
                "up" => Rounding::Up,
                "zero" => Rounding::Zero,
                other => return Err(self.error(token.span, format!("unknown embedded rounding mode `{other}`; expected `nearest`, `down`, `up`, or `zero`"))),
            };
            modes.push(Spanned::new(mode, token.span));
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else if !matches!(self.peek().kind, TokenKind::RParen) {
                return Err(self.error(
                    self.peek().span,
                    "expected `,` or `)` in embedded rounding modes",
                ));
            }
        }
        self.expect(&TokenKind::RParen, "after embedded rounding modes")?;
        if modes.is_empty() {
            return Err(self.error(
                self.peek().span,
                "an embedded rounding field must list at least one mode",
            ));
        }
        Ok(modes)
    }

    fn parse_form_fixed_operand(&mut self) -> Result<FormFixedOperandDecl, Diagnostic> {
        let start = self.expect_keyword("fixed")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an explicit operand index")?;
        let register = self.expect_string("a quoted fixed-register name")?;
        let end = self.expect(&TokenKind::Semi, "after a fixed-register constraint")?;
        Ok(FormFixedOperandDecl {
            operand,
            register,
            span: start.to(end),
        })
    }

    fn parse_form_implicit_operand(&mut self) -> Result<FormImplicitOperandDecl, Diagnostic> {
        use architectura_core::{
            FormImplicitOperandKind as Kind, FormOperandAccess as Access,
            FormRegisterClass as Class,
        };

        let start = self.expect_keyword("implicit")?;
        let name = self.expect_string("a quoted implicit-operand role")?;
        let kind_name = self.expect_ident("an implicit operand kind")?;
        let kind = match kind_name.node.as_str() {
            "reg" => Kind::Register,
            "flag" => Kind::Flag,
            "state" => Kind::ArchitectureState,
            "memory" => Kind::Memory,
            other => return Err(self.error(kind_name.span, format!("unknown implicit operand kind `{other}`; expected `reg`, `flag`, `state`, or `memory`"))),
        };
        let access_name = self.expect_ident("an implicit operand access role")?;
        let access = match access_name.node.as_str() {
            "read" => Access::Read,
            "write" => Access::Write,
            "read_write" => Access::ReadWrite,
            "address" => Access::Address,
            "predicate" => Access::Predicate,
            other => return Err(self.error(access_name.span, format!("unknown implicit operand access `{other}`; expected `read`, `write`, `read_write`, `address`, or `predicate`"))),
        };
        let register_class = if kind == Kind::Register {
            let class_name = self.expect_ident("a register class for an implicit register")?;
            let class = match class_name.node.as_str() {
                "any" => Class::Any,
                "gpr" => Class::GeneralPurpose,
                "vector" => Class::Vector,
                "mask" => Class::Mask,
                "mmx" => Class::Multimedia,
                "x87" => Class::X87,
                "fp" => Class::FloatingPoint,
                "tile" => Class::Tile,
                "system" => Class::System,
                "segment" => Class::Segment,
                other => return Err(self.error(class_name.span, format!("unknown form register class `{other}`; expected `any`, `gpr`, `vector`, `mask`, `mmx`, `x87`, `fp`, `tile`, `system`, or `segment`"))),
            };
            Spanned::new(class, class_name.span)
        } else {
            Spanned::new(Class::Any, kind_name.span)
        };
        let bits = if matches!(self.peek().kind, TokenKind::Colon) {
            Some(self.expect_bits_suffix_literal()?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "after an implicit operand")?;
        Ok(FormImplicitOperandDecl {
            name,
            kind: Spanned::new(kind, kind_name.span),
            access: Spanned::new(access, access_name.span),
            register_class,
            bits,
            span: start.to(end),
        })
    }

    fn parse_form_mask_decorator(
        &mut self,
        start: Span,
    ) -> Result<FormMaskDecoratorDecl, Diagnostic> {
        self.expect_keyword("operand")?;
        let operand = self.expect_int("a masked destination operand index")?;
        let bits = self.expect_bits_suffix_literal()?;
        let availability = if self.is_keyword("zeroing") {
            // The concise spelling omits the `{k}` availability, so it takes the
            // architecturally common default: EVEX masking is *optional* on the
            // instructions that support it, because `k0` selects the unmasked
            // realization and is a legal encoding. Defaulting to `Required`
            // declared every concisely spelled form as inadmissible without a
            // mask register. A form that genuinely mandates a mask — an EVEX
            // gather or scatter, where `k` must be non-zero — has to say
            // `required` explicitly.
            Spanned::new(
                architectura_core::FormDecoratorAvailability::Optional,
                bits.span,
            )
        } else {
            self.parse_form_decorator_availability("mask availability")?
        };
        self.expect_keyword("zeroing")?;
        let zeroing = self.parse_form_decorator_availability("mask-zeroing availability")?;
        let end = self.expect(&TokenKind::Semi, "after a mask decorator")?;
        Ok(FormMaskDecoratorDecl {
            operand,
            bits,
            availability,
            zeroing,
            span: start.to(end),
        })
    }

    fn parse_form_vsib_address(&mut self) -> Result<FormVsibAddressDecl, Diagnostic> {
        let start = self.expect_keyword("vsib")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("a VSIB memory operand index")?;
        self.expect_keyword("index")?;
        let index_bits = self.expect_bits_literal("after VSIB index")?;
        self.expect_keyword("vector")?;
        let vector_bits = self.expect_bits_literal("after VSIB vector")?;
        let end = self.expect(&TokenKind::Semi, "after a VSIB address contract")?;
        Ok(FormVsibAddressDecl {
            operand,
            index_bits,
            vector_bits,
            span: start.to(end),
        })
    }

    fn parse_form_evex_b(&mut self, start: Span) -> Result<FormEvexBDecl, Diagnostic> {
        let purpose = self.expect_ident("an EVEX.b purpose")?;
        let declaration = match purpose.node.as_str() {
            "broadcast" => {
                self.expect_keyword("operand")?;
                let operand = self.expect_int("an EVEX.b broadcast operand")?;
                let element_bits = self.expect_bits_literal("after EVEX.b broadcast operand")?;
                // `register rounding|sae`: the all-register realization's meaning.
                let register = if self.is_keyword("register") {
                    self.expect_keyword("register")?;
                    let meaning = self.expect_ident("`rounding` or `sae`")?;
                    let node = match meaning.node.as_str() {
                        "rounding" => architectura_core::FormEvexBRegisterMeaning::EmbeddedRounding,
                        "sae" => architectura_core::FormEvexBRegisterMeaning::SuppressAllExceptions,
                        other => {
                            return Err(self.error(
                                meaning.span,
                                format!("unknown register EVEX.b meaning `{other}`; expected `rounding` or `sae`"),
                            ))
                        }
                    };
                    Some(Spanned::new(node, meaning.span))
                } else {
                    None
                };
                let availability = self.parse_form_decorator_availability("EVEX.b availability")?;
                let span = start.to(availability.span);
                FormEvexBDecl::Broadcast {
                    operand,
                    element_bits,
                    register,
                    availability,
                    span,
                }
            }
            "rounding" => {
                let availability = self.parse_form_decorator_availability("EVEX.b availability")?;
                let span = start.to(availability.span);
                FormEvexBDecl::EmbeddedRounding { availability, span }
            }
            "sae" => {
                let availability = self.parse_form_decorator_availability("EVEX.b availability")?;
                let span = start.to(availability.span);
                FormEvexBDecl::SuppressAllExceptions { availability, span }
            }
            other => {
                return Err(self.error(
                    purpose.span,
                    format!(
                    "unknown EVEX.b purpose `{other}`; expected `broadcast`, `rounding`, or `sae`"
                ),
                ))
            }
        };
        self.expect(&TokenKind::Semi, "after an EVEX.b contract")?;
        Ok(declaration)
    }

    /// `eviction_hint optional|ignored|opcode 0|opcode 1;` after `mvex`.
    fn parse_form_mvex_eviction_hint(
        &mut self,
    ) -> Result<Spanned<architectura_core::FormMvexEvictionHint>, Diagnostic> {
        use architectura_core::FormMvexEvictionHint as Hint;
        self.expect_keyword("eviction_hint")?;
        let meaning = self.expect_ident("`optional`, `ignored`, or `opcode`")?;
        let hint = match meaning.node.as_str() {
            "optional" => Hint::Optional,
            "ignored" => Hint::Ignored,
            "opcode" => {
                let bit = self.expect_int("the fixed MVEX.EH opcode bit (0 or 1)")?;
                match bit.node {
                    0 => Hint::Opcode(false),
                    1 => Hint::Opcode(true),
                    other => {
                        return Err(self.error(
                            bit.span,
                            format!("MVEX.EH opcode bit must be 0 or 1, not {other}"),
                        ))
                    }
                }
            }
            other => {
                return Err(self.error(
                    meaning.span,
                    format!(
                        "unknown MVEX eviction-hint meaning `{other}`; expected `optional`, `ignored`, or `opcode`"
                    ),
                ))
            }
        };
        let end = self.expect(&TokenKind::Semi, "after an MVEX eviction-hint contract")?;
        Ok(Spanned::new(hint, meaning.span.to(end)))
    }

    /// `operand N [convert(CONVERSION bits<W>, ...)] [swizzle(SWIZZLE, ...)];`
    /// after `mvex`; at least one list is required.
    fn parse_form_mvex_operand(&mut self, start: Span) -> Result<FormMvexOperandDecl, Diagnostic> {
        use architectura_core::{FormMvexConversion as Conversion, FormMvexSwizzle as Swizzle};
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an MVEX.SSS operand index")?;
        let mut conversions = Vec::new();
        if self.is_keyword("convert") {
            self.expect_keyword("convert")?;
            self.expect(&TokenKind::LParen, "before MVEX memory conversions")?;
            loop {
                let name = self.expect_ident("an MVEX memory conversion")?;
                let conversion = match name.node.as_str() {
                    "none" => Conversion::None,
                    "broadcast_1" => Conversion::Broadcast1,
                    "broadcast_4" => Conversion::Broadcast4,
                    "float16" => Conversion::Float16,
                    "uint8" => Conversion::Uint8,
                    "sint8" => Conversion::Sint8,
                    "uint16" => Conversion::Uint16,
                    "sint16" => Conversion::Sint16,
                    other => return Err(self.error(name.span, format!("unknown MVEX memory conversion `{other}`; expected `none`, `broadcast_1`, `broadcast_4`, `float16`, `uint8`, `sint8`, `uint16`, or `sint16`"))),
                };
                let bits = self.expect_bits_literal("after an MVEX memory conversion")?;
                conversions.push((Spanned::new(conversion, name.span), bits));
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "after MVEX memory conversions")?;
        }
        let mut swizzles = Vec::new();
        if self.is_keyword("swizzle") {
            self.expect_keyword("swizzle")?;
            self.expect(&TokenKind::LParen, "before MVEX register swizzles")?;
            loop {
                let name = self.expect_ident("an MVEX register swizzle")?;
                let swizzle = match name.node.as_str() {
                    "dcba" => Swizzle::Dcba,
                    "cdab" => Swizzle::Cdab,
                    "badc" => Swizzle::Badc,
                    "dacb" => Swizzle::Dacb,
                    "aaaa" => Swizzle::Aaaa,
                    "bbbb" => Swizzle::Bbbb,
                    "cccc" => Swizzle::Cccc,
                    "dddd" => Swizzle::Dddd,
                    other => return Err(self.error(name.span, format!("unknown MVEX register swizzle `{other}`; expected `dcba`, `cdab`, `badc`, `dacb`, `aaaa`, `bbbb`, `cccc`, or `dddd`"))),
                };
                swizzles.push(Spanned::new(swizzle, name.span));
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "after MVEX register swizzles")?;
        }
        if conversions.is_empty() && swizzles.is_empty() {
            return Err(self.error(
                self.peek().span,
                "an `mvex operand` field needs a `convert(...)` or `swizzle(...)` list",
            ));
        }
        let end = self.expect(&TokenKind::Semi, "after an MVEX operand contract")?;
        Ok(FormMvexOperandDecl {
            operand,
            conversions,
            swizzles,
            span: start.to(end),
        })
    }

    fn parse_form_immediate_encoding(&mut self) -> Result<FormImmediateEncodingDecl, Diagnostic> {
        use architectura_core::FormImmediateDomain as Domain;
        let start = self.expect_keyword("immediate")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an immediate operand index")?;
        let domain_name = self.expect_ident("an immediate value domain")?;
        let domain = match domain_name.node.as_str() {
            "bits" => Domain::BitPattern,
            "signed" => Domain::Signed,
            "unsigned" => Domain::Unsigned,
            other => {
                return Err(self.error(
                    domain_name.span,
                    format!(
                    "unknown immediate domain `{other}`; expected `bits`, `signed`, or `unsigned`"
                ),
                ))
            }
        };
        self.expect_keyword("priority")?;
        let priority = self.expect_int("an immediate encoding priority")?;
        let constant = if self.is_keyword("constant") {
            self.bump();
            Some(self.expect_int("a fixed encoded immediate value")?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "after an immediate contract")?;
        Ok(FormImmediateEncodingDecl {
            operand,
            domain: Spanned::new(domain, domain_name.span),
            priority,
            constant,
            span: start.to(end),
        })
    }

    fn parse_form_upper_lane_write(&mut self) -> Result<FormUpperLaneWriteDecl, Diagnostic> {
        use architectura_core::FormUpperLaneBehavior as Behavior;
        let start = self.expect_keyword("upper_lanes")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("a vector destination operand index")?;
        self.expect_keyword("parent")?;
        let parent_bits = self.expect_bits_literal("after upper-lane parent")?;
        let behavior_name = self.expect_ident("an upper-lane behavior")?;
        let behavior = match behavior_name.node.as_str() {
            "preserve" => Behavior::Preserve,
            "zero" => Behavior::Zero,
            "undefined" => Behavior::Undefined,
            other => return Err(self.error(behavior_name.span, format!("unknown upper-lane behavior `{other}`; expected `preserve`, `zero`, or `undefined`"))),
        };
        let end = self.expect(&TokenKind::Semi, "after an upper-lane contract")?;
        Ok(FormUpperLaneWriteDecl {
            operand,
            parent_bits,
            behavior: Spanned::new(behavior, behavior_name.span),
            span: start.to(end),
        })
    }

    fn parse_form_operand_alternative(
        &mut self,
    ) -> Result<FormOperandEncodingAlternativeDecl, Diagnostic> {
        use architectura_core::{FormOperandKind as Kind, FormRegisterClass as Class};
        let start = self.expect_keyword("alternative")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an alternative operand index")?;
        let kind_name = self.expect_ident("an alternative operand kind")?;
        let kind = match kind_name.node.as_str() {
            "reg" => Kind::Register,
            "mem" => Kind::Memory,
            "rm" => Kind::RegisterOrMemory,
            "imm" => Kind::Immediate,
            "rel" => Kind::Relative,
            "address" => Kind::Address,
            other => {
                return Err(self.error(
                    kind_name.span,
                    format!("unknown alternative operand kind `{other}`"),
                ))
            }
        };
        let class_name = self.expect_ident("an alternative register class")?;
        let register_class = match class_name.node.as_str() {
            "any" => Class::Any,
            "gpr" => Class::GeneralPurpose,
            "vector" => Class::Vector,
            "mask" => Class::Mask,
            "mmx" => Class::Multimedia,
            "x87" => Class::X87,
            "fp" => Class::FloatingPoint,
            "tile" => Class::Tile,
            "system" => Class::System,
            "segment" => Class::Segment,
            other => {
                return Err(self.error(
                    class_name.span,
                    format!("unknown alternative register class `{other}`"),
                ))
            }
        };
        let bits = self.expect_bits_suffix_literal()?;
        let end = self.expect(&TokenKind::Semi, "after an operand alternative")?;
        Ok(FormOperandEncodingAlternativeDecl {
            operand,
            kind: Spanned::new(kind, kind_name.span),
            register_class: Spanned::new(register_class, class_name.span),
            bits,
            span: start.to(end),
        })
    }

    fn parse_form_memory_effect(&mut self) -> Result<FormMemoryEffectDecl, Diagnostic> {
        use architectura_core::{
            FormMemoryAlias as Alias, FormMemoryAtomicity as Atomicity, FormMemoryFault as Fault,
            FormOperandAccess as Access,
        };
        let start = self.expect_keyword("memory")?;
        let target = if self.is_keyword("operand") {
            self.bump();
            FormMemoryTargetDecl::Operand(self.expect_int("a memory operand index")?)
        } else if self.is_keyword("implicit") {
            self.bump();
            FormMemoryTargetDecl::Implicit(self.expect_string("an implicit memory role")?)
        } else {
            return Err(self.error(
                self.peek().span,
                "expected `operand` or `implicit` after `memory`",
            ));
        };
        let access_name = self.expect_ident("a memory access role")?;
        let access = match access_name.node.as_str() {
            "read" => Access::Read,
            "write" => Access::Write,
            "read_write" => Access::ReadWrite,
            other => {
                return Err(self.error(
                    access_name.span,
                    format!(
                    "unknown memory access `{other}`; expected `read`, `write`, or `read_write`"
                ),
                ))
            }
        };
        let fault_name = self.expect_ident("a memory-fault contract")?;
        let fault = match fault_name.node.as_str() {
            "may_fault" => Fault::MayFault, "suppressible" => Fault::Suppressible, "no_fault" => Fault::CannotFault,
            other => return Err(self.error(fault_name.span, format!("unknown memory fault `{other}`; expected `may_fault`, `suppressible`, or `no_fault`"))),
        };
        let alias_name = self.expect_ident("a memory-alias contract")?;
        let alias = match alias_name.node.as_str() {
            "may_alias" => Alias::MayAlias, "no_alias" => Alias::NoAlias, "volatile" => Alias::Volatile,
            other => return Err(self.error(alias_name.span, format!("unknown memory alias `{other}`; expected `may_alias`, `no_alias`, or `volatile`"))),
        };
        let atomicity_name = self.expect_ident("a memory atomicity contract")?;
        let atomicity = match atomicity_name.node.as_str() {
            "nonatomic" => Atomicity::NonAtomic, "atomic" => Atomicity::Atomic, "locked" => Atomicity::Locked,
            other => return Err(self.error(atomicity_name.span, format!("unknown memory atomicity `{other}`; expected `nonatomic`, `atomic`, or `locked`"))),
        };
        let end = self.expect(&TokenKind::Semi, "after a memory-effect contract")?;
        Ok(FormMemoryEffectDecl {
            target,
            access: Spanned::new(access, access_name.span),
            fault: Spanned::new(fault, fault_name.span),
            alias: Spanned::new(alias, alias_name.span),
            atomicity: Spanned::new(atomicity, atomicity_name.span),
            span: start.to(end),
        })
    }

    fn parse_form_address_encoding(&mut self) -> Result<FormAddressEncodingDecl, Diagnostic> {
        use architectura_core::FormAddressKind as Kind;
        let start = self.expect_keyword("address")?;
        self.expect_keyword("operand")?;
        let operand = self.expect_int("an address operand index")?;
        let kind_name = self.expect_ident("an address kind")?;
        let kind = match kind_name.node.as_str() {
            "memory" => Kind::Memory, "relative" => Kind::Relative, "rip_relative" => Kind::RipRelative,
            "absolute" => Kind::Absolute, "moffs" => Kind::Moffs, "far" => Kind::FarPointer,
            other => return Err(self.error(kind_name.span, format!("unknown address kind `{other}`; expected `memory`, `relative`, `rip_relative`, `absolute`, `moffs`, or `far`"))),
        };
        self.expect_keyword("sizes")?;
        let address_sizes = self.parse_form_integer_list("address-size widths")?;
        self.expect_keyword("override")?;
        let override_availability =
            self.parse_form_decorator_availability("address-size override availability")?;
        let displacement_bits = if self.is_keyword("displacement") {
            self.bump();
            Some(self.expect_bits_literal("after address displacement")?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "after an address contract")?;
        Ok(FormAddressEncodingDecl {
            operand,
            kind: Spanned::new(kind, kind_name.span),
            address_sizes,
            override_availability,
            displacement_bits,
            span: start.to(end),
        })
    }

    fn parse_form_operand(&mut self) -> Result<FormOperandDecl, Diagnostic> {
        use architectura_core::{
            FormOperandAccess as Access, FormOperandKind as Kind, FormRegisterClass as Class,
            FormRegisterWriteExtension as ParentExtension, FormValueExtension as Extension,
        };

        let start = self.expect_keyword("operand")?;
        let index = self.expect_int("an operand index")?;
        let access_name = self.expect_ident("a form operand access role")?;
        let access = match access_name.node.as_str() {
            "read" => Access::Read,
            "write" => Access::Write,
            "read_write" => Access::ReadWrite,
            "address" => Access::Address,
            "predicate" => Access::Predicate,
            other => {
                return Err(self.error(
                    access_name.span,
                    format!("unknown form operand access `{other}`; expected `read`, `write`, `read_write`, `address`, or `predicate`"),
                ));
            }
        };
        let kind_name = self.expect_ident("a form operand kind")?;
        let kind = match kind_name.node.as_str() {
            "reg" => Kind::Register,
            "mem" => Kind::Memory,
            "rm" => Kind::RegisterOrMemory,
            "imm" => Kind::Immediate,
            "rel" => Kind::Relative,
            "address" => Kind::Address,
            other => {
                return Err(self.error(
                    kind_name.span,
                    format!("unknown form operand kind `{other}`; expected `reg`, `mem`, `rm`, `imm`, `rel`, or `address`"),
                ));
            }
        };
        let class_name = self.expect_ident("a form register class")?;
        let register_class = match class_name.node.as_str() {
            "any" => Class::Any,
            "gpr" => Class::GeneralPurpose,
            "vector" => Class::Vector,
            "mask" => Class::Mask,
            "mmx" => Class::Multimedia,
            "x87" => Class::X87,
            "fp" => Class::FloatingPoint,
            "tile" => Class::Tile,
            "system" => Class::System,
            "segment" => Class::Segment,
            other => {
                return Err(self.error(
                    class_name.span,
                    format!("unknown form register class `{other}`; expected `any`, `gpr`, `vector`, `mask`, `mmx`, `x87`, `fp`, `tile`, `system`, or `segment`"),
                ));
            }
        };
        let bits = self.expect_bits_suffix_literal()?;
        let mut value_extension = None;
        let mut register_write = None;
        while self.is_keyword("value") || self.is_keyword("parent") {
            if self.is_keyword("value") {
                let value_start = self.expect_keyword("value")?;
                if value_extension.is_some() {
                    return Err(self.error(value_start, "duplicate `value` operand contract"));
                }
                let extension_name = self.expect_ident("a value extension")?;
                let extension = match extension_name.node.as_str() {
                    "identity" => Extension::Identity,
                    "zero_extend" => Extension::ZeroExtend,
                    "sign_extend" => Extension::SignExtend,
                    "truncate" => Extension::Truncate,
                    other => return Err(self.error(extension_name.span, format!("unknown value extension `{other}`; expected `identity`, `zero_extend`, `sign_extend`, or `truncate`"))),
                };
                self.expect_keyword("to")?;
                let value_bits = self.expect_bits_literal("after `value … to`")?;
                value_extension = Some(FormValueExtensionDecl {
                    extension: Spanned::new(extension, extension_name.span),
                    bits: value_bits.clone(),
                    span: value_start.to(value_bits.span),
                });
            } else {
                let parent_start = self.expect_keyword("parent")?;
                if register_write.is_some() {
                    return Err(self.error(parent_start, "duplicate `parent` operand contract"));
                }
                let parent_bits = self.expect_bits_literal("after `parent`")?;
                let extension_name = self.expect_ident("a parent-register write effect")?;
                let extension = match extension_name.node.as_str() {
                    "preserve" => ParentExtension::Preserve,
                    "zero_extend" => ParentExtension::ZeroExtend,
                    "sign_extend" => ParentExtension::SignExtend,
                    other => return Err(self.error(extension_name.span, format!("unknown parent-register effect `{other}`; expected `preserve`, `zero_extend`, or `sign_extend`"))),
                };
                register_write = Some(FormRegisterWriteDecl {
                    parent_bits: parent_bits.clone(),
                    extension: Spanned::new(extension, extension_name.span),
                    span: parent_start.to(extension_name.span),
                });
            }
        }
        let end = self.expect(&TokenKind::Semi, "after a form operand")?;
        Ok(FormOperandDecl {
            index,
            access: Spanned::new(access, access_name.span),
            kind: Spanned::new(kind, kind_name.span),
            register_class: Spanned::new(register_class, class_name.span),
            bits,
            value_extension,
            register_write,
            span: start.to(end),
        })
    }

    fn expect_bits_literal(&mut self, context: &str) -> Result<Spanned<i64>, Diagnostic> {
        self.expect_keyword("bits")?;
        self.expect(&TokenKind::LAngle, context)?;
        let bits = self.expect_int("a literal bit width")?;
        self.expect(&TokenKind::RAngle, "to close `bits<N>`")?;
        Ok(bits)
    }

    fn parse_compound_role(&mut self) -> Result<CompoundRoleDecl, Diagnostic> {
        if self.is_keyword("operation") {
            self.bump();
            Ok(CompoundRoleDecl::Operation(
                self.expect_int("an operation index")?.node,
            ))
        } else if self.is_keyword("memory") {
            self.bump();
            Ok(CompoundRoleDecl::MemoryAccess(
                self.expect_int("a memory-access index")?.node,
            ))
        } else if self.is_keyword("completion") {
            self.bump();
            Ok(CompoundRoleDecl::Completion)
        } else {
            let token = self.peek();
            Err(self.error(
                token.span,
                format!(
                    "expected `operation`, `memory`, or `completion`, found {}",
                    token.describe()
                ),
            ))
        }
    }

    /// `compound(operation 0 = 0 .. 4, memory 0 = 5 .. 5, completion = 6 .. 7)`
    ///
    /// The ranges are inclusive top-level op indices. They are deliberately
    /// explicit rather than inferred: the lowering then *checks* them against the
    /// program it emitted, so an edit that shifts an op turns into a compile error
    /// instead of a silently mis-partitioned bundle.
    fn parse_compound_members(&mut self) -> Result<Vec<CompoundMemberDecl>, Diagnostic> {
        self.expect_keyword("compound")?;
        self.expect(&TokenKind::LParen, "before compound phase members")?;
        let mut members = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen) {
            let start = self.peek().span;
            let role = self.parse_compound_role()?;
            self.expect(&TokenKind::Eq, "before a compound phase op range")?;
            let first = self.expect_int("the first op index of the phase")?;
            self.expect(&TokenKind::DotDot, "between the phase's op bounds")?;
            let last = self.expect_int("the last op index of the phase")?;
            let span = start.to(last.span);
            members.push(CompoundMemberDecl {
                role,
                first,
                last,
                span,
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "to close the compound phase list")?;
        if members.is_empty() {
            return Err(self.error(
                self.peek().span,
                "a `compound(..)` clause must declare at least one phase".to_string(),
            ));
        }
        Ok(members)
    }
}

/// The neutral condition named in source: `predicate_is(<name>)` and the
/// `compare_add_<name>` atomic operation. Names are the relations of
/// [`architectura_core::Cond`], not any architecture's mnemonic suffixes.
pub(crate) fn condition_from_name(name: &str) -> Option<architectura_core::Cond> {
    use architectura_core::Cond;
    Some(match name {
        "eq" => Cond::Eq,
        "ne" => Cond::Ne,
        "ult" => Cond::ULt,
        "uge" => Cond::UGe,
        "ule" => Cond::ULe,
        "ugt" => Cond::UGt,
        "slt" => Cond::SLt,
        "sge" => Cond::SGe,
        "sle" => Cond::SLe,
        "sgt" => Cond::SGt,
        "neg" => Cond::Neg,
        "pos" => Cond::Pos,
        "ovf" => Cond::Ovf,
        "no_ovf" => Cond::NoOvf,
        "parity_even" => Cond::ParityEven,
        "parity_odd" => Cond::ParityOdd,
        _ => return None,
    })
}

/// Source name of a condition; the inverse of [`condition_from_name`].
pub(crate) fn condition_name(cond: architectura_core::Cond) -> &'static str {
    use architectura_core::Cond;
    match cond {
        Cond::Eq => "eq",
        Cond::Ne => "ne",
        Cond::ULt => "ult",
        Cond::UGe => "uge",
        Cond::ULe => "ule",
        Cond::UGt => "ugt",
        Cond::SLt => "slt",
        Cond::SGe => "sge",
        Cond::SLe => "sle",
        Cond::SGt => "sgt",
        Cond::Neg => "neg",
        Cond::Pos => "pos",
        Cond::Ovf => "ovf",
        Cond::NoOvf => "no_ovf",
        Cond::ParityEven => "parity_even",
        Cond::ParityOdd => "parity_odd",
        Cond::Always => "always",
    }
}

fn describe_kind(kind: &TokenKind) -> &'static str {
    match kind {
        TokenKind::Ident(_) => "an identifier",
        TokenKind::Int(_) => "an integer",
        TokenKind::Version(_) => "a version",
        TokenKind::Str(_) => "a string",
        TokenKind::LAngle => "`<`",
        TokenKind::RAngle => "`>`",
        TokenKind::Ge => "`>=`",
        TokenKind::LParen => "`(`",
        TokenKind::RParen => "`)`",
        TokenKind::LBrace => "`{`",
        TokenKind::RBrace => "`}`",
        TokenKind::LBracket => "`[`",
        TokenKind::RBracket => "`]`",
        TokenKind::Colon => "`:`",
        TokenKind::Semi => "`;`",
        TokenKind::Comma => "`,`",
        TokenKind::Eq => "`=`",
        TokenKind::Arrow => "`<-`",
        TokenKind::RArrow => "`->`",
        TokenKind::Dot => "`.`",
        TokenKind::DotDot => "`..`",
        TokenKind::Tilde => "`~`",
        TokenKind::At => "`@`",
        TokenKind::Eof => "end of input",
    }
}

fn interpolate_macro_text(text: &str, vars: &[String], row: &[TokenKind]) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'{'
            && let Some(rel_close) = text[i + 2..].find('}')
        {
            let var = &text[i + 2..i + 2 + rel_close];
            if let Some(pos) = vars.iter().position(|v| v == var) {
                match &row[pos] {
                    TokenKind::Ident(s) | TokenKind::Str(s) | TokenKind::Version(s) => {
                        out.push_str(s);
                    }
                    TokenKind::Int(v) => out.push_str(&v.to_string()),
                    _ => {}
                }
                i += 2 + rel_close + 1;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn eval_const_meta(expr: &MetaExpr) -> Result<i64, Diagnostic> {
    match expr {
        MetaExpr::Lit(v) => Ok(v.node),
        MetaExpr::Name(name) => match name.node.as_str() {
            "true" => Ok(1),
            "false" => Ok(0),
            _ => Err(Diagnostic::error(
                name.span,
                format!(
                    "`{}` is not a compile-time constant in `static if`",
                    name.node
                ),
            )),
        },
        MetaExpr::Call(head, args, span) => match head.node.as_str() {
            "bitnot" | "not" => {
                let [a] = args.as_slice() else {
                    return Err(Diagnostic::error(
                        *span,
                        format!("`{}` takes 1 argument", head.node),
                    ));
                };
                let v = eval_const_meta(a)?;
                Ok(if head.node == "bitnot" {
                    !v
                } else {
                    i64::from(v == 0)
                })
            }
            "mask" => {
                let [a] = args.as_slice() else {
                    return Err(Diagnostic::error(*span, "`mask` takes 1 argument"));
                };
                let bits = eval_const_meta(a)?;
                Ok(if bits <= 0 {
                    0
                } else if bits >= 64 {
                    -1
                } else {
                    (1i64 << bits) - 1
                })
            }
            other => {
                let [a, b] = args.as_slice() else {
                    return Err(Diagnostic::error(
                        *span,
                        format!("`{other}` takes 2 arguments in compile-time `static if`"),
                    ));
                };
                let lhs = eval_const_meta(a)?;
                let rhs = eval_const_meta(b)?;
                Ok(match other {
                    "add" => lhs.wrapping_add(rhs),
                    "sub" => lhs.wrapping_sub(rhs),
                    "mul" => lhs.wrapping_mul(rhs),
                    "div" => {
                        if rhs == 0 {
                            0
                        } else {
                            lhs.wrapping_div(rhs)
                        }
                    }
                    "shl" => lhs.wrapping_shl(rhs as u32),
                    "shr" => lhs.wrapping_shr(rhs as u32),
                    "and" => lhs & rhs,
                    "or" => lhs | rhs,
                    "xor" => lhs ^ rhs,
                    "eq" => i64::from(lhs == rhs),
                    "ne" => i64::from(lhs != rhs),
                    "lt" => i64::from(lhs < rhs),
                    "le" => i64::from(lhs <= rhs),
                    "gt" => i64::from(lhs > rhs),
                    "ge" => i64::from(lhs >= rhs),
                    _ => {
                        return Err(Diagnostic::error(
                            head.span,
                            format!("unknown compile-time function `{other}`"),
                        ))
                    }
                })
            }
        },
    }
}

/// The template type-parameter kind spelled `name`.
fn name_meta_kind(name: &str) -> Option<MetaKind> {
    Some(match name {
        "binop" => MetaKind::BinOp,
        "unop" => MetaKind::UnOp,
        "cmp" => MetaKind::Cmp,
        "fp_binop" => MetaKind::FpBinOp,
        "fp_unop" => MetaKind::FpUnOp,
        "opaque" => MetaKind::Opaque,
        "round" => MetaKind::Round,
        "signedness" => MetaKind::Signedness,
        _ => return None,
    })
}

/// The value name of array element `base[index]`: `index` rendered as
/// canonical meta-expression text, re-parsed by [`parse_meta_text`] when
/// lowering folds it to a constant.
pub(crate) fn value_element_name(base: &str, index: &MetaExpr) -> String {
    fn render(expr: &MetaExpr, out: &mut String) {
        match expr {
            MetaExpr::Lit(value) => out.push_str(&value.node.to_string()),
            MetaExpr::Name(name) => out.push_str(&name.node),
            MetaExpr::Call(name, args, _) => {
                out.push_str(&name.node);
                out.push('(');
                for (position, arg) in args.iter().enumerate() {
                    if position > 0 {
                        out.push_str(", ");
                    }
                    render(arg, out);
                }
                out.push(')');
            }
        }
    }
    let mut out = format!("{base}[");
    render(index, &mut out);
    out.push(']');
    out
}

/// Parse a standalone meta-expression (the index text of a value-array
/// element name). Spans are relative to `text`.
pub(crate) fn parse_meta_text(text: &str) -> Result<MetaExpr, Diagnostic> {
    let tokens = crate::lexer::lex(text)?;
    let mut parser = Parser {
        tokens: &tokens,
        position: 0,
        pre_stmts: Vec::new(),
        next_tmp_id: 0,
    };
    let expr = parser.parse_meta_expr()?;
    if !parser.at_eof() {
        return Err(parser.error(
            parser.peek().span,
            "trailing tokens after a value-array index",
        ));
    }
    Ok(expr)
}
