//! `archsemc schematic`: the symbolic view of a verified program.
//!
//! Two things are worth pinning here. The first is that the view is *readable*:
//! CCMP's four flag lanes each fit on one line, in NZCV spelling, with the
//! encoded `#nzcv` immediate shown as the bit it selects. The second, and the
//! one that protects the first, is that the view is *complete*: every micro-op
//! in the checked-in corpus has a symbolic form, so nothing reaches a reader as
//! a `Debug` blob. A new micro-op used by a `.asem` file fails the corpus test
//! rather than quietly degrading every schematic that contains it.

use std::path::{Path, PathBuf};

use architectura_lang::schematic::{self, Naming};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

const SEMANTICS_CRATES: &[&str] = &[
    "architectura/semantics/x86",
    "architectura/semantics/arm64",
    "architectura/semantics/wasm",
    "architectura/semantics/evm",
    "architectura/semantics/cil",
    "architectura/semantics/lua",
    "architectura/semantics/python",
];

fn semantics_files() -> Vec<PathBuf> {
    let mut files = Vec::new();
    let root = repo_root();
    for krate in SEMANTICS_CRATES {
        let semantics_dir = root.join(krate);
        for file in std::fs::read_dir(&semantics_dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", semantics_dir.display()))
        {
            let file = file.expect("read <crate>/semantics/ entry").path();
            if file
                .extension()
                .is_some_and(|extension| extension == "asem")
            {
                files.push(file);
            }
        }
    }
    files.sort();
    assert!(!files.is_empty(), "expected checked-in .asem semantics");
    files
}

/// Compile the unit at `path` as `name`, resolving its `import`s from disk.
fn compile_file(name: &str, path: &Path, source: &str) -> architectura_lang::CompiledUnit {
    let loader = architectura_lang::FileLoader::new(name, path);
    architectura_lang::compile_with_loader(
        name,
        source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("{name}: {}", diagnostics.render()))
}

fn render(path: &Path, program: &str) -> String {
    let source = std::fs::read_to_string(path).expect("read source");
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .expect("source file name");
    let unit = compile_file(name, path, &source);
    let naming = Naming::for_unit(&unit);
    let compiled = unit
        .programs
        .iter()
        .find(|candidate| candidate.symbol == program)
        .unwrap_or_else(|| panic!("no program `{program}` in {name}"));
    schematic::schematic(&unit, compiled, &naming)
}

#[test]
fn ccmp_renders_as_four_named_flag_lanes() {
    let text = render(
        &repo_root().join("architectura/semantics/arm64/conditional_ops.asem"),
        "CCMP",
    );

    // The interface, in architectural names and NZCV order.
    assert!(text.contains("reads    op0  op1  cond"), "{text}");
    assert!(text.contains("writes   N  Z  C  V"), "{text}");
    assert!(text.contains("control  fall-through"), "{text}");
    assert!(text.contains("render   complete"), "{text}");

    // The body: the predicate and the subtraction are named because several
    // lanes read them; everything read once folds into the lane that reads it.
    for line in [
        "%cond : 1 = cond_holds(insn.cond)",
        "%r    : W = op0 - op1",
        "N <- %cond ? %r <s 0 : imm(op2)[3]",
        "Z <- %cond ? %r == 0 : imm(op2)[2]",
        "C <- %cond ? op0 >=u op1 : imm(op2)[1]",
        "V <- %cond ? ((op0 ^ op1) & (op0 ^ %r)) <s 0 : imm(op2)[0]",
        "end fall-through",
    ] {
        assert!(text.contains(line), "expected `{line}` in:\n{text}");
    }

    // Nothing from the untyped micro-op vocabulary leaks into the view.
    for raw in ["WriteFlag", "MicroOpRef", "ImmExprRef", "Select {"] {
        assert!(!text.contains(raw), "raw `{raw}` leaked into:\n{text}");
    }
}

#[test]
fn flag_spelling_follows_the_module_namespace() {
    let arm = render(
        &repo_root().join("architectura/semantics/arm64/conditional_ops.asem"),
        "CCMP",
    );
    assert!(arm.contains("N <- "), "{arm}");
    assert!(!arm.contains("SF <- "), "{arm}");

    let x86 = render(
        &repo_root().join("architectura/semantics/x86/andn.asem"),
        "ANDN",
    );
    assert!(x86.contains("ZF <- "), "{x86}");
    assert!(x86.contains("SF <- "), "{x86}");
    assert!(!x86.contains("zero <- "), "{x86}");
}

#[test]
fn a_constant_expression_keeps_its_binding_power_inside_a_fold() {
    let source = r#"language asem 1.0;
module test.precedence;
template next() {
    let addr = effective_address operand 2;
    let stride = const shr(dst_width, 3) : bits<addr_width>;
    let next = binop add(addr, stride) : bits<addr_width>;
    let value = load(next) : bits<dst_width>;
    write operand 1 <- value;
    finish fallthrough;
}
program NEXT route "NEXT" = next();"#;
    let unit = architectura_lang::compile("precedence.asem", source).unwrap();
    let text = schematic::schematic(&unit, &unit.programs[0], &Naming::for_unit(&unit));
    assert!(text.contains("load mem[&op2 + (W >> 3)]"), "{text}");
}

#[test]
fn an_embedded_subprogram_renders_in_its_own_slot_scope() {
    // A `REP` string operation's loop body is a whole verified sub-program with
    // its own slot array. It is rendered inline, and its slots are scoped, so
    // `%rep.s2` cannot be mistaken for the enclosing program's `%s2`.
    let text = render(
        &repo_root().join("architectura/semantics/x86/string_ops.asem"),
        "MOVS",
    );
    assert!(text.contains("end rep while "), "{text}");
    assert!(text.contains("} latch {"), "{text}");
    assert!(text.contains("%rep.s"), "{text}");
    assert!(text.contains("end loop-latch "), "{text}");
    // Registers the source declared print by name on both sides of the loop.
    assert!(text.contains("RCX <- RCX - 1"), "{text}");
}

#[test]
fn the_dot_graph_has_a_node_for_every_op() {
    let path = repo_root().join("architectura/semantics/arm64/conditional_ops.asem");
    let source = std::fs::read_to_string(&path).expect("read source");
    let unit = architectura_lang::compile("conditional_ops.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("{}", diagnostics.render()));
    let naming = Naming::for_unit(&unit);
    let program = unit
        .programs
        .iter()
        .find(|candidate| candidate.symbol == "CCMP")
        .expect("CCMP");

    let dot = schematic::dot(&unit, program, &naming);
    let nodes = dot.matches(" [label=").count();
    assert_eq!(
        nodes,
        program.program.ops().len(),
        "the graph must show every op, folded or not:\n{dot}"
    );
    assert!(dot.starts_with("digraph CCMP {"), "{dot}");
    assert!(dot.contains("label=\"N <-\""), "{dot}");
    assert!(dot.trim_end().ends_with('}'), "{dot}");

    let json = schematic::json(&unit, program, &naming);
    let document: serde_json::Value = serde_json::from_str(&json).expect("graph JSON parses");
    assert_eq!(document["program"], "CCMP");
    assert_eq!(document["namespace"], "arm64");
    assert_eq!(document["unrendered"], 0);
    assert_eq!(
        document["nodes"].as_array().expect("nodes").len(),
        program.program.ops().len()
    );
    assert!(!document["edges"].as_array().expect("edges").is_empty());
    // The authored names travel with the graph, so a consumer can label a node
    // the way the source did.
    assert_eq!(document["slot_names"]["3"], "r");
}

/// The identifier of a `Debug`-derived struct body — `VExtract { dst: 3, ...` —
/// if the text contains one. Every such fragment is an op this module failed to
/// give a symbolic form, reaching a reader as internal structure.
fn debug_struct_fragment(text: &str) -> Option<String> {
    for (index, _) in text.match_indices(" { ") {
        let name: String = text[..index]
            .chars()
            .rev()
            .take_while(|character| character.is_alphanumeric() || *character == '_')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if !name.chars().next().is_some_and(char::is_uppercase) {
            continue;
        }
        let tail = &text[index + 3..];
        let Some(colon) = tail.find(':') else {
            continue;
        };
        let field = &tail[..colon];
        if !field.is_empty()
            && field
                .chars()
                .all(|character| character.is_alphanumeric() || character == '_')
        {
            return Some(format!("{name} {{ {field}: ..."));
        }
    }
    None
}

#[test]
fn every_checked_in_program_renders_completely() {
    let mut partial: Vec<String> = Vec::new();
    let mut leaked: Vec<String> = Vec::new();
    let mut programs = 0usize;
    for path in semantics_files() {
        let source = std::fs::read_to_string(&path).expect("read source");
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("source file name")
            .to_string();
        let unit = compile_file(&name, &path, &source);
        let naming = Naming::for_unit(&unit);
        for program in &unit.programs {
            programs += 1;
            let text = schematic::schematic(&unit, program, &naming);
            if let Some(line) = text.lines().find(|line| line.contains("render   partial")) {
                partial.push(format!("{name}::{} — {}", program.symbol, line.trim()));
            }
            // `render complete` counts the ops the printer has an arm for; this
            // catches the other half — an arm, or a graph label, that still
            // formats part of its op structurally.
            for (format, rendered) in [
                ("schematic", text),
                ("dot", schematic::dot(&unit, program, &naming)),
            ] {
                if let Some(fragment) = debug_struct_fragment(&rendered) {
                    leaked.push(format!(
                        "{name}::{} ({format}) — {fragment}",
                        program.symbol
                    ));
                }
            }
        }
    }
    assert!(programs > 1000, "expected the full corpus, saw {programs}");
    assert!(
        partial.is_empty(),
        "these programs contain a micro-op the schematic has no symbolic form for, \
         so it printed the raw structure instead — add an arm in `schematic::Printer::op` \
         and list the variant in `is_rendered`:\n{}",
        partial.join("\n")
    );
    leaked.truncate(20);
    assert!(
        leaked.is_empty(),
        "these renderings printed a micro-op's internal structure instead of a \
         symbolic form — give the op an arm in `Printer::op` and a name in \
         `GraphBuilder::mnemonic`:\n{}",
        leaked.join("\n")
    );
}
