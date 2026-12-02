//! Project the actual Asem program bindings into typed Rust normalizer inputs.
use architectura_lang::ast::{Item, MetaExpr, PredExpr, Rvalue, Stmt};
use std::collections::{btree_map::Entry, BTreeMap};
use std::fmt::Write;

// Operand names, not their order, identify Lua roles. Only this adapter knows
// how to split a window across the operands consumed by the service ABI.
fn binding(role: &str) -> (Option<(&str, &'static str)>, String) {
    let (field, ty, expression) = match role {
        "frame_reg" => return (None, "OperandView::Register(LUA_FRAME)".into()),
        "prototype_id" => (
            "prototype",
            "usize",
            "immediate(self.prototype as u64)".into(),
        ),
        "input_base" => ("input", "InputWindow", "slot(self.input.base)".into()),
        "input_count" => (
            "input",
            "InputWindow",
            "immediate(self.input.count.abi_count())".into(),
        ),
        "input_multres" => (
            "input",
            "InputWindow",
            "immediate(u64::from(self.input.count.uses_multres()))".into(),
        ),
        "output_base" => ("output", "OutputWindow", "slot(self.output.base)".into()),
        "output_count" => (
            "output",
            "OutputWindow",
            "immediate(self.output.count.abi_count())".into(),
        ),
        _ => match role.split_once('_') {
            Some(("slot", f)) => (f, "u32", format!("slot(self.{f})")),
            Some(("imm", f)) => (f, "u64", format!("immediate(self.{f})")),
            Some(("flag", f)) => (f, "bool", format!("immediate(u64::from(self.{f}))")),
            _ => panic!("unknown Lua call operand role: {role}"),
        },
    };
    (Some((field, ty)), expression)
}

// Unlike native Asem, these frame operands are not polymorphic register/memory
// forms. Reject a partial boxed read or an immediate used as a slot address.
fn check_accesses(body: &[Stmt]) {
    fn name(index: &MetaExpr) -> &str {
        match index {
            MetaExpr::Name(role) => &role.node,
            _ => panic!("call operands must use a named schema field"),
        }
    }
    fn is_slot(role: &str) -> bool {
        role.starts_with("slot_") || matches!(role, "input_base" | "output_base")
    }
    for stmt in body {
        match stmt {
            Stmt::Let(binding) => match &binding.value {
                Rvalue::ReadOperand { operand, width, .. } => {
                    let role = name(operand);
                    let bits = if is_slot(role) { 128 } else { 64 };
                    assert!(
                        matches!(width, MetaExpr::Lit(w) if w.node == bits),
                        "{role}: expected a {bits}-bit read"
                    );
                }
                Rvalue::EffectiveAddress { operand, .. } => {
                    assert!(is_slot(name(operand)), "expected a frame slot address");
                }
                _ => {}
            },
            Stmt::Write(w) => assert!(is_slot(name(&w.operand)), "expected a writable slot"),
            Stmt::StaticIf(branch) => {
                if let PredExpr::OperandImmBit { operand, .. } = &branch.predicate {
                    assert!(name(operand).starts_with("flag_"), "expected a schema flag");
                }
                check_accesses(&branch.then_body);
                check_accesses(&branch.else_body);
            }
            _ => {}
        }
    }
}

pub fn render(source: &str) -> String {
    let tokens = architectura_lang::lexer::lex(source).expect("invalid call schema tokens");
    let file = architectura_lang::parser::parse(&tokens).expect("invalid call schema syntax");
    let mut layouts = BTreeMap::new();
    for item in &file.items {
        let program = match item {
            Item::Template(t) => {
                check_accesses(&t.body);
                continue;
            }
            Item::Fragment(f) => {
                check_accesses(&f.body);
                continue;
            }
            Item::Program(p) => p,
            _ => continue,
        };
        let name = &program.template.node;
        let template = file
            .items
            .iter()
            .find_map(|i| match i {
                Item::Template(t) if &t.name.node == name => Some(t),
                _ => None,
            })
            .expect("call schema template");
        assert_eq!(
            template.value_params.len(),
            program.width_args.len(),
            "{name}"
        );
        let mut operands = BTreeMap::new();
        for (param, arg) in template.value_params.iter().zip(&program.width_args) {
            let role = param.name.node.as_str();
            if !role.starts_with("cfg_") {
                assert!(
                    operands.insert(arg.node, role).is_none(),
                    "{name}: repeated index {}",
                    arg.node
                );
            }
        }
        assert!(
            operands.keys().copied().eq(0..operands.len() as i64),
            "{name}: non-contiguous indices"
        );
        let roles: Vec<_> = operands.into_values().collect();
        assert!(roles.len() <= 256, "{name}: too many decoded operands");
        match layouts.entry(name) {
            Entry::Occupied(e) => assert_eq!(
                e.get(),
                &roles,
                "{name}: route variants disagree about layout"
            ),
            Entry::Vacant(e) => {
                e.insert(roles);
            }
        }
    }
    let mut out =
        "// @generated from architectura/semantics/lua/calls.asem; see architectura/README.md.\n"
            .to_owned();
    for (name, roles) in layouts {
        let mut fields = BTreeMap::new();
        let mut encoded = Vec::new();
        for role in &roles {
            let (field, expr) = binding(role);
            if let Some((field, ty)) = field
                && let Some(previous) = fields.insert(field, ty)
            {
                assert!(
                    matches!(field, "input" | "output") && previous == ty,
                    "{name}: duplicate field {field}"
                );
            }
            encoded.push(expr);
        }
        for (field, parts) in [
            ("input", &["input_base", "input_count", "input_multres"][..]),
            ("output", &["output_base", "output_count"][..]),
        ] {
            if fields.contains_key(field) {
                assert!(
                    parts.iter().all(|part| roles.contains(part)),
                    "{name}: incomplete {field} window"
                );
            }
        }
        let guard = if name == "SpecialIterator" {
            "#[cfg(feature = \"lua-runtime\")]\n"
        } else {
            ""
        };
        writeln!(out, "\n{guard}pub(crate) struct {name} {{").unwrap();
        for (field, ty) in fields {
            writeln!(out, "    pub(crate) {field}: {ty},").unwrap();
        }
        writeln!(out, "}}\n{guard}impl {name} {{\n    pub(crate) fn operands(self) -> Vec<OperandView> {{\n        vec![").unwrap();
        for expr in encoded {
            writeln!(out, "            {expr},").unwrap();
        }
        out.push_str("        ]\n    }\n}\n");
    }
    out
}
