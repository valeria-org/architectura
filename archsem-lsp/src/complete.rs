//! Context-sensitive completion.
//!
//! Asem's keywords are positional — `add` is an operator after `binop`, a form
//! field nowhere, and an ordinary binding name if someone wrote `let add = ..;`.
//! Offering the whole vocabulary everywhere would therefore be actively
//! misleading, so completion works out what the cursor is *after* and offers
//! only what the grammar admits there.

use lsp_types::{
    CompletionItem, CompletionItemKind, CompletionItemLabelDetails, Documentation, MarkupContent,
    MarkupKind,
};

use crate::index::SymbolKind;
use crate::scan::{RawKind, RawTok};
use crate::server::Document;
use crate::vocab::{self, Entry, Group};

/// What the grammar admits at the cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Context {
    /// Between items, at the top level of the file.
    TopLevel,
    /// At the start of a statement inside a body.
    StatementStart,
    /// Inside `bits< .. >`.
    Width,
    /// The operator slot of a `binop` / `unop` / `cmp` / floating-point form.
    Operator(Group),
    /// The template of a `program NAME .. = <here>`.
    Template,
    /// The fragment of an `expand <here>;`.
    Fragment,
    /// The semantic of a `form NAME for <here>`.
    Semantic,
    /// After `read reg` / `write reg`.
    Register,
    /// After `read flag` / `write flag`.
    Flag,
    /// After `fault` inside a body.
    Fault,
    /// After `choose` inside a body.
    Choice,
    /// After `using`.
    AtomicEvent,
    /// A word list the grammar fixes exactly.
    Fixed(&'static [&'static str]),
    /// An ordinary value position: bindings, then rvalue introducers.
    Value,
    /// Inside a `form { .. }` body.
    FormBody,
}

/// The completion list for `offset` in `document`.
#[must_use]
pub fn items(document: &Document, offset: usize) -> Vec<CompletionItem> {
    let tokens = &document.tokens;
    let before: Vec<&RawTok> = tokens
        .iter()
        .filter(|token| token.end <= offset && !token.is_trivia())
        .collect();
    let context = context_of(document, &before, offset);
    let mut out = Vec::new();

    match context {
        Context::TopLevel => push_group(&mut out, Group::Item, CompletionItemKind::KEYWORD),
        Context::StatementStart => {
            push_group(&mut out, Group::Statement, CompletionItemKind::KEYWORD);
        }
        Context::Width => {
            if let Some(owner) = document.index.symbol_at(offset) {
                for (name, _, is_type) in &owner.params {
                    if !is_type {
                        out.push(simple(
                            name,
                            CompletionItemKind::TYPE_PARAMETER,
                            "template width parameter",
                        ));
                    }
                }
            }
            push_group(&mut out, Group::MetaLeaf, CompletionItemKind::CONSTANT);
            push_group(&mut out, Group::MetaFn, CompletionItemKind::FUNCTION);
        }
        Context::Operator(group) => {
            out.push(simple(
                "entry",
                CompletionItemKind::KEYWORD,
                "defer the operation to the ambient dispatch entry",
            ));
            if let Some(owner) = document.index.symbol_at(offset) {
                for (name, _, is_type) in &owner.params {
                    if *is_type {
                        out.push(simple(
                            name,
                            CompletionItemKind::TYPE_PARAMETER,
                            "template operator parameter",
                        ));
                    }
                }
            }
            push_group(&mut out, group, CompletionItemKind::ENUM_MEMBER);
        }
        Context::Template => push_symbols(document, &mut out, &[SymbolKind::Template]),
        Context::Fragment => push_symbols(document, &mut out, &[SymbolKind::Fragment]),
        Context::Semantic => push_symbols(
            document,
            &mut out,
            &[SymbolKind::Pattern, SymbolKind::Program],
        ),
        Context::Register => {
            push_symbols(document, &mut out, &[SymbolKind::Register]);
            out.push(simple(
                "stack_pointer",
                CompletionItemKind::VARIABLE,
                "the always-available stack pointer",
            ));
        }
        Context::Flag => push_group(&mut out, Group::FlagName, CompletionItemKind::PROPERTY),
        Context::Fault => push_symbols(document, &mut out, &[SymbolKind::Fault]),
        Context::Choice => {
            push_symbols(document, &mut out, &[SymbolKind::Choice]);
            push_group(&mut out, Group::ChoiceKind, CompletionItemKind::ENUM_MEMBER);
        }
        Context::AtomicEvent => push_symbols(document, &mut out, &[SymbolKind::AtomicEvent]),
        Context::Fixed(words) => {
            for word in words {
                out.push(match vocab::lookup(word) {
                    Some(entry) => from_entry(entry, CompletionItemKind::ENUM_MEMBER),
                    None => simple(word, CompletionItemKind::ENUM_MEMBER, ""),
                });
            }
        }
        Context::FormBody => push_group(&mut out, Group::FormField, CompletionItemKind::PROPERTY),
        Context::Value => {
            if let Some(owner) = document.index.symbol_at(offset) {
                let mut seen = std::collections::HashSet::new();
                for binding in &owner.bindings {
                    if binding.span.start >= offset || !seen.insert(binding.name.as_str()) {
                        continue;
                    }
                    out.push(simple(
                        &binding.name,
                        CompletionItemKind::VARIABLE,
                        &format!("slot {} = {}", binding.slot, binding.detail),
                    ));
                }
            }
            push_group(&mut out, Group::Rvalue, CompletionItemKind::KEYWORD);
        }
    }
    out
}

fn context_of(document: &Document, before: &[&RawTok], offset: usize) -> Context {
    let source = &document.text;
    let word = |token: &RawTok| token.text(source);
    let previous = before.last().copied();
    let Some(previous) = previous else {
        return Context::TopLevel;
    };
    let previous_word = word(previous);

    // `bits<` is the only angle-bracketed width position, and it is unambiguous
    // because `<` otherwise only opens a template argument list.
    if let Some(open) = unclosed_angle(before, source)
        && open > 0
        && word(before[open - 1]) == "bits"
    {
        return Context::Width;
    }

    if previous.kind == RawKind::Ident {
        let two_back = before.len().checked_sub(2).map(|index| word(before[index]));
        match previous_word {
            "binop" | "vec_binop" | "atomic_rmw" => return Context::Operator(Group::BinOp),
            "unop" | "vec_unop" => return Context::Operator(Group::UnOp),
            "cmp" | "vec_compare" => return Context::Operator(Group::CmpOp),
            "fp_binop" | "fp_binop_ex" | "vec_fp_binop" => {
                return Context::Operator(Group::FpBinOp)
            }
            "fp_unop" | "fp_unop_ex" | "vec_fp_unop" | "vec_fp_unop_ex" => {
                return Context::Operator(Group::FpUnOp)
            }
            "fp_compare" | "vec_fp_compare" => return Context::Operator(Group::CmpOp),
            "choose" => return Context::Choice,
            "scope" => return Context::Operator(Group::ChoiceScope),
            "trigger" => return Context::Operator(Group::FaultTrigger),
            "class" => return Context::Fixed(&["fault", "trap", "abort"]),
            "covers" => return Context::Operator(Group::FlagGroup),
            "family" => return Context::Operator(Group::FormFamily),
            "lowering" => return Context::Fixed(&["copy"]),
            "using" => return Context::AtomicEvent,
            "expand" => return Context::Fragment,
            "phase" => return Context::Fixed(&["operation", "memory", "completion"]),
            "reg" if matches!(two_back, Some("read" | "write")) => return Context::Register,
            "field" if matches!(two_back, Some("read" | "write")) => return Context::Register,
            "flag" if matches!(two_back, Some("read" | "write")) => return Context::Flag,
            "fault" if brace_depth(before, source) > 0 => return Context::Fault,
            "for" if two_back.is_some() && is_form_header(before, source) => {
                return Context::Semantic
            }
            _ => {}
        }
        if vocab::lookup(previous_word).is_some_and(|entry| entry.group == Group::FormAccess) {
            return Context::Operator(Group::FormOperandKind);
        }
        if vocab::lookup(previous_word).is_some_and(|entry| entry.group == Group::FormOperandKind) {
            return Context::Operator(Group::FormRegisterClass);
        }
        if previous_word == "operand" && in_form_body(document, offset) {
            return Context::Operator(Group::FormAccess);
        }
    }

    if previous.kind == RawKind::Punct {
        match previous_word {
            "=" => {
                if enclosing_is_program(document, offset) {
                    return Context::Template;
                }
                return Context::Value;
            }
            "<-" | "," | "(" => return Context::Value,
            ";" | "}" | "{" => {
                if brace_depth(before, source) == 0 {
                    return Context::TopLevel;
                }
                if in_form_body(document, offset) {
                    return Context::FormBody;
                }
                return Context::StatementStart;
            }
            _ => {}
        }
    }

    if brace_depth(before, source) == 0 {
        return Context::TopLevel;
    }
    if in_form_body(document, offset) {
        return Context::FormBody;
    }
    Context::Value
}

/// The index within `before` of an `<` that has no matching `>` yet.
fn unclosed_angle(before: &[&RawTok], source: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut open = None;
    for (index, token) in before.iter().enumerate() {
        if token.kind != RawKind::Punct {
            continue;
        }
        match token.text(source) {
            "<" => {
                depth += 1;
                open = Some(index);
            }
            ">" => {
                depth -= 1;
                open = None;
            }
            ";" | "{" | "}" => {
                depth = 0;
                open = None;
            }
            _ => {}
        }
    }
    (depth > 0).then_some(open?)
}

fn brace_depth(before: &[&RawTok], source: &str) -> i32 {
    let mut depth = 0i32;
    for token in before {
        if token.kind != RawKind::Punct {
            continue;
        }
        match token.text(source) {
            "{" => depth += 1,
            "}" => depth -= 1,
            _ => {}
        }
    }
    depth.max(0)
}

fn enclosing_is_program(document: &Document, offset: usize) -> bool {
    document
        .index
        .symbol_at(offset)
        .is_some_and(|symbol| symbol.kind == SymbolKind::Program)
}

fn in_form_body(document: &Document, offset: usize) -> bool {
    document
        .index
        .symbol_at(offset)
        .is_some_and(|symbol| symbol.kind == SymbolKind::Form)
}

/// Whether the `for` just typed is the one in a `form NAME for SEMANTIC` header
/// rather than the one in `static for`.
fn is_form_header(before: &[&RawTok], source: &str) -> bool {
    let mut index = before.len();
    while index > 0 {
        index -= 1;
        let token = before[index];
        if token.kind != RawKind::Ident {
            continue;
        }
        match token.text(source) {
            "form" => return true,
            "static" => return false,
            _ => {}
        }
        if before.len() - index > 4 {
            return false;
        }
    }
    false
}

fn push_group(out: &mut Vec<CompletionItem>, group: Group, kind: CompletionItemKind) {
    for entry in vocab::group(group) {
        out.push(from_entry(entry, kind));
    }
}

fn push_symbols(document: &Document, out: &mut Vec<CompletionItem>, kinds: &[SymbolKind]) {
    for symbol in &document.index.symbols {
        if !kinds.contains(&symbol.kind) {
            continue;
        }
        out.push(simple(
            &symbol.name,
            CompletionItemKind::REFERENCE,
            &symbol.detail,
        ));
    }
}

fn from_entry(entry: &Entry, kind: CompletionItemKind) -> CompletionItem {
    CompletionItem {
        label: entry.name.to_string(),
        kind: Some(kind),
        label_details: Some(CompletionItemLabelDetails {
            detail: None,
            description: Some(entry.group.label().to_string()),
        }),
        detail: Some(entry.signature.to_string()),
        documentation: Some(Documentation::MarkupContent(MarkupContent {
            kind: MarkupKind::Markdown,
            value: format!("```asem\n{}\n```\n\n{}", entry.signature, entry.doc),
        })),
        ..CompletionItem::default()
    }
}

fn simple(label: &str, kind: CompletionItemKind, detail: &str) -> CompletionItem {
    CompletionItem {
        label: label.to_string(),
        kind: Some(kind),
        detail: (!detail.is_empty()).then(|| detail.to_string()),
        ..CompletionItem::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r##"language asem 1.0;
module x86.demo;

register RAX = physical 0;
fault DIVIDE_ERROR = "#DE" trigger div_by_zero class fault;

template shift<Op: binop>(w: width) {
    let src = read operand 1 : bits<w>;
    finish fallthrough;
}

program RORX route "RORX" = shift<ror>(8);
"##;

    fn labels_at(source: &str, needle: &str) -> Vec<String> {
        let document = Document::new(source.to_string(), 1);
        let offset = source.find(needle).expect("needle") + needle.len();
        items(&document, offset)
            .into_iter()
            .map(|item| item.label)
            .collect()
    }

    #[test]
    fn offers_binary_operators_after_binop() {
        let labels = labels_at("pattern p { let a = binop ", "binop ");
        assert!(labels.contains(&"and".to_string()));
        assert!(labels.contains(&"entry".to_string()));
        assert!(
            !labels.contains(&"eq".to_string()),
            "cmp ops are a different slot"
        );
    }

    #[test]
    fn offers_symbolic_widths_and_the_template_parameter_inside_bits() {
        let source = SOURCE.replace("bits<w>;\n    finish", "bits<>;\n    finish");
        let labels = labels_at(&source, "bits<");
        assert!(labels.contains(&"dst_width".to_string()));
        assert!(labels.contains(&"w".to_string()), "{labels:?}");
    }

    #[test]
    fn offers_templates_after_a_program_equals() {
        let labels = labels_at(SOURCE, "route \"RORX\" = ");
        assert!(labels.contains(&"shift".to_string()), "{labels:?}");
    }

    #[test]
    fn offers_declared_registers_and_faults_in_their_own_slots() {
        let source = SOURCE.replace(
            "let src = read operand 1 : bits<w>;",
            "let src = read reg ;\n    fault ;",
        );
        assert!(labels_at(&source, "read reg ").contains(&"RAX".to_string()));
        assert!(labels_at(&source, "    fault ").contains(&"DIVIDE_ERROR".to_string()));
    }

    #[test]
    fn offers_items_at_the_top_level_and_statements_inside_a_body() {
        assert!(labels_at(SOURCE, "physical 0;\n").contains(&"template".to_string()));
        let inside = labels_at(SOURCE, "template shift<Op: binop>(w: width) {\n");
        assert!(inside.contains(&"let".to_string()), "{inside:?}");
        assert!(!inside.contains(&"template".to_string()));
    }

    /// A fragment is only reachable through `expand`, so the completion after
    /// that keyword is the whole discovery path for one.
    #[test]
    fn expand_completes_the_fragments_in_the_file() {
        const WITH_FRAGMENT: &str = r##"language asem 1.0;
module x86.demo;

fragment accumulate_status {
    let folded = const 1 : bits<32>;
}

template shift(w: width) {
    let src = read operand 1 : bits<w>;
    expand accumulate_status;
    finish fallthrough;
}
"##;
        let labels = labels_at(WITH_FRAGMENT, "expand ");
        assert_eq!(labels, vec!["accumulate_status".to_string()]);

        // And the keyword itself is offered where a statement may start.
        let statement = labels_at(WITH_FRAGMENT, "read operand 1 : bits<w>;");
        assert!(
            statement.iter().any(|label| label == "expand"),
            "`expand` must be offered as a statement introducer: {statement:?}"
        );
    }
}
