//! `import "PATH";`: a unit uses another file's declarations — fragments
//! (splice and hygienic), templates, registers, faults, tables, opaque
//! intrinsics, atomic events — without compiling that file's programs. Imports
//! are transitive and loaded once; cycles and name collisions are errors.

use std::collections::HashMap;

use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_lang::{package, FileLoader, RegisterEnv};

const COMMON: &str = r#"
language asem 1.0;
module test.common;

import "base.asem";

register FLAGS = physical 900;
fault BAD = "bad" trigger undefined class fault;
table nibbles : bits<4> = { 3, 1, 4, 1 };

opaque intrinsic probe {
    identity: "test.probe";
    revision: 0;
    reason: external_environment;
    inputs: (value);
    outputs: ();
    default_output: value defined;
    registers: ();
    memory: none;
    faults: none;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: deterministic;
        choice_kinds: (none);
        facets: (external, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (missing_architectural_state, opaque_primitive);
    };
}

atomic event load_event {
    memory_operand: 1;
    ordering: relaxed;
    unit: access;
    scope: system;
    domain: full_system;
    interleaving: event_indivisible;
    reservation: establish(0);
}

// Splice: reads the caller's `src`.
fragment widen_src {
    let wide = zext(src) : bits<64>;
}

// Hygienic, expanding a fragment of the file this one imports.
fragment twice(x: value) -> (out) {
    expand add_self(x) -> (out);
}

template copy(w: width) {
    let v = read operand 1 : bits<w>;
    write operand 0 <- v;
    finish fallthrough;
}

// A program of an imported file is not compiled by the importer.
program COMMON_ONLY route "COMMON_ONLY" = copy(8);
"#;

const BASE: &str = r#"
language asem 1.0;
module test.base;

fragment add_self(x: value) -> (out) {
    let out = binop add(x, x) : bits<64>;
}

pattern BASE_ONLY {
    finish fallthrough;
}
"#;

const MAIN: &str = r#"
language asem 1.0;
module test.main;

import "common.asem";
import "base.asem";

pattern USES {
    let src = read operand 1 : bits<32>;
    expand widen_src;
    expand twice(wide) -> (doubled);
    let flags = read reg FLAGS : bits<64>;
    let mixed = binop xor(doubled, flags) : bits<64>;
    let k = const nibbles[2] : bits<8>;
    let zero = const 0 : bits<8>;
    let bad = cmp eq(k, zero);
    fault BAD when bad;
    opaque (probed) = probe(mixed) : bits<64>;
    let addr = effective_address operand 1;
    let old = load_excl(addr) using load_event : bits<64>;
    let both = binop or(probed, old) : bits<64>;
    write operand 0 <- both;
    finish fallthrough;
}

program COPY16 route "COPY16" = copy(16);
"#;

fn sources() -> HashMap<String, String> {
    HashMap::from([
        ("common.asem".to_owned(), COMMON.to_owned()),
        ("base.asem".to_owned(), BASE.to_owned()),
    ])
}

fn compile(
    main: &str,
    sources: &HashMap<String, String>,
) -> Result<architectura_lang::CompiledUnit, architectura_lang::Diagnostics> {
    architectura_lang::compile_with_loader("main.asem", main, &RegisterEnv::new(), sources)
}

#[test]
fn imported_declarations_are_usable_and_imported_programs_are_not_compiled() {
    let unit =
        compile(MAIN, &sources()).unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let symbols: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.symbol.as_str())
        .collect();
    assert_eq!(symbols, ["USES", "COPY16"]);
    let uses = unit.programs[0].program.ops();
    assert!(
        matches!(
            uses[1],
            MicroOpRef::Zext {
                w: ImmExprRef::Lit(64),
                ..
            }
        ),
        "{:?}",
        uses[1]
    );
    assert!(
        uses.iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::Lit(4),
                ..
            }
        )),
        "nibbles[2]"
    );
    let rust = architectura_lang::compile_to_rust_with_loader("main.asem", MAIN, &sources())
        .expect("emits");
    assert!(rust.contains("test.probe"));
    assert!(!rust.contains("COMMON_ONLY") && !rust.contains("BASE_ONLY"));
    let text = package::encode(&package::build_package(&unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), 2);
}

#[test]
fn import_without_a_loader_is_an_error() {
    let error = architectura_lang::compile("main.asem", MAIN).expect_err("no loader");
    assert!(
        error.render().contains("has no source loader"),
        "{}",
        error.render()
    );
}

#[test]
fn name_collision_across_files_is_an_error() {
    let main = MAIN.replace(
        "pattern USES",
        "fault BAD = \"again\" trigger undefined class fault;\npattern USES",
    );
    let error = compile(&main, &sources()).expect_err("BAD twice");
    let rendered = error.render();
    assert!(
        rendered.contains("fault `BAD` is already defined"),
        "{rendered}"
    );
    assert!(rendered.starts_with("main.asem:"), "{rendered}");
}

#[test]
fn import_cycle_is_an_error() {
    let mut sources = sources();
    sources.insert(
        "base.asem".to_owned(),
        BASE.replace(
            "module test.base;",
            "module test.base;\nimport \"common.asem\";",
        ),
    );
    let error = compile(MAIN, &sources).expect_err("cycle");
    assert!(
        error
            .render()
            .contains("import cycle: common.asem -> base.asem -> common.asem"),
        "{}",
        error.render()
    );
}

#[test]
fn diagnostics_inside_an_imported_file_name_that_file() {
    let mut sources = sources();
    sources.insert(
        "base.asem".to_owned(),
        BASE.replace("binop add(x, x)", "binop add(x, nope)"),
    );
    let error = compile(MAIN, &sources).expect_err("unknown value in imported fragment");
    let rendered = error.render();
    assert!(rendered.contains("base.asem:6:"), "{rendered}");
    assert!(rendered.contains("unknown value `nope`"), "{rendered}");
}

#[test]
fn missing_import_is_reported_at_the_import() {
    let error = compile(
        &MAIN.replace("\"base.asem\"", "\"absent.asem\""),
        &sources(),
    )
    .expect_err("missing");
    let rendered = error.render();
    assert!(rendered.starts_with("main.asem:6:8:"), "{rendered}");
    assert!(rendered.contains("no such source"), "{rendered}");
}

#[test]
fn file_loader_resolves_relative_to_each_file_and_detects_cycles_through_the_root() {
    let root = std::env::temp_dir().join(format!("asem_imports_{}", std::process::id()));
    let shared = root.join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("common.asem"), COMMON).unwrap();
    std::fs::write(shared.join("base.asem"), BASE).unwrap();
    let main_path = root.join("main.asem");
    let main = MAIN
        .replace("\"common.asem\"", "\"shared/common.asem\"")
        .replace("\"base.asem\"", "\"./shared/base.asem\"");
    std::fs::write(&main_path, &main).unwrap();
    let loader = FileLoader::new("main.asem", &main_path);
    let unit =
        architectura_lang::compile_with_loader("main.asem", &main, &RegisterEnv::new(), &loader)
            .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert_eq!(unit.programs.len(), 2);

    std::fs::write(
        shared.join("base.asem"),
        BASE.replace(
            "module test.base;",
            "module test.base;\nimport \"../main.asem\";",
        ),
    )
    .unwrap();
    let error =
        architectura_lang::compile_with_loader("main.asem", &main, &RegisterEnv::new(), &loader)
            .expect_err("base imports the root");
    assert!(
        error.render().contains("import cycle: main.asem -> "),
        "{}",
        error.render()
    );
    std::fs::remove_dir_all(&root).unwrap();
}
