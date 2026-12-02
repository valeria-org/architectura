//! Authored compound instruction partitions: numeric clauses and phase blocks.
//!
//! The ranges are inclusive, cover all top-level ops, and let `archsem-ir` emit
//! an ordered bundle. Numeric clauses must match the emitted program; source
//! blocks derive boundaries from it instead.

use architectura_core::{CompoundMemberRole, CompoundMemberSpec};
use architectura_lang::{emit::render_module, package, CompiledUnit};

fn compile_error(name: &str, source: &str) -> String {
    match architectura_lang::compile(name, source) {
        Ok(_) => panic!("{name} was expected to fail compilation"),
        Err(diagnostics) => diagnostics.render(),
    }
}

/// Three ops: `Const`, `Store`, `Return`.
fn source_with(clause: &str) -> String {
    source_with_body(
        r#"
    let value = const 7 : bits<64>;
    store(value, value);
    finish fallthrough;
"#,
        clause,
    )
}

fn source_with_body(body: &str, clause: &str) -> String {
    format!(
        r#"
language asem 1.0;
module test.compound;

template tiny() {{
    {body}
}}

program TINY @slots(4) route "TINY" {clause} = tiny();
"#
    )
}

const NUMERIC_PARTITION: &str =
    "compound(operation 0 = 0 .. 0, memory 0 = 1 .. 1, completion = 2 .. 2)";

fn compile(source: &str) -> CompiledUnit {
    architectura_lang::compile("compound.asem", source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()))
}

fn members(unit: &CompiledUnit) -> Option<&[CompoundMemberSpec]> {
    unit.programs
        .iter()
        .find(|program| program.route == "TINY")
        .expect("TINY is routed")
        .program
        .as_program()
        .compound_instruction()
        .map(|compound| compound.members)
}

#[test]
fn phase_blocks_match_numeric_members_and_artifacts() {
    let numeric = compile(&source_with(NUMERIC_PARTITION));
    let blocks = compile(&source_with_body(
        r#"
    phase operation 0 { let value = const 7 : bits<64>; }
    phase memory 0 { store(value, value); }
    phase completion { finish fallthrough; }
"#,
        "",
    ));
    let expected = [
        CompoundMemberSpec::new(CompoundMemberRole::Operation { index: 0 }, 0, 0),
        CompoundMemberSpec::new(CompoundMemberRole::MemoryAccess { index: 0 }, 1, 1),
        CompoundMemberSpec::new(CompoundMemberRole::Completion, 2, 2),
    ];
    assert_eq!(members(&numeric), Some(expected.as_slice()));
    assert_eq!(members(&blocks), Some(expected.as_slice()));
    assert_eq!(
        render_module("compound.asem", &numeric).unwrap(),
        render_module("compound.asem", &blocks).unwrap(),
    );

    let numeric_bytes = package::encode(&package::build_package(&numeric));
    let block_bytes = package::encode(&package::build_package(&blocks));
    assert_eq!(numeric_bytes, block_bytes);
    let decoded = package::decode(&block_bytes).unwrap();
    let compound = decoded.programs[0].program.compound.as_ref().unwrap();
    assert_eq!(compound.members.as_slice(), expected.as_slice());
}

#[test]
fn boundaries_follow_operations_added_to_a_phase() {
    let unit = compile(&source_with_body(
        r#"
    phase operation 0 {
        let address = const 7 : bits<64>;
        let value = const 8 : bits<64>;
    }
    phase memory 0 { store(address, value); }
    phase completion { finish fallthrough; }
"#,
        "",
    ));
    assert_eq!(
        members(&unit).unwrap(),
        &[
            CompoundMemberSpec::new(CompoundMemberRole::Operation { index: 0 }, 0, 1),
            CompoundMemberSpec::new(CompoundMemberRole::MemoryAccess { index: 0 }, 2, 2),
            CompoundMemberSpec::new(CompoundMemberRole::Completion, 3, 3),
        ],
    );
}

#[test]
fn a_program_without_the_clause_declares_no_phases() {
    let unit = compile(&source_with(""));
    assert!(
        members(&unit).is_none(),
        "an ordinary program must not acquire compound phases"
    );
}

/// The case that matters: a range that no longer matches the emitted program.
#[test]
fn phases_that_stop_short_of_the_last_op_are_rejected() {
    let source = source_with("compound(operation 0 = 0 .. 0, memory 0 = 1 .. 1)");
    let rendered = compile_error("compound.asem", &source);
    assert!(
        rendered.contains("cover every top-level op"),
        "the diagnostic must say the phases are incomplete, got:\n{rendered}"
    );
}

#[test]
fn phases_with_a_gap_are_rejected() {
    let source = source_with("compound(operation 0 = 0 .. 0, memory 0 = 2 .. 2)");
    let rendered = compile_error("compound.asem", &source);
    assert!(
        rendered.contains("contiguously"),
        "the diagnostic must say the phases must be contiguous, got:\n{rendered}"
    );
}

#[test]
fn a_phase_past_the_end_of_the_program_is_rejected() {
    let source =
        source_with("compound(operation 0 = 0 .. 0, memory 0 = 1 .. 1, completion = 2 .. 9)");
    let rendered = compile_error("compound.asem", &source);
    assert!(
        rendered.contains("last valid index"),
        "the diagnostic must name the last valid op index, got:\n{rendered}"
    );
}

#[test]
fn a_backwards_phase_range_is_rejected() {
    let source =
        source_with("compound(operation 0 = 0 .. 0, memory 0 = 1 .. 1, completion = 2 .. 1)");
    let rendered = compile_error("compound.asem", &source);
    // A descending range trips the contiguity check first: op 2 must follow op 1,
    // and a range ending at 1 cannot also start at 2.
    assert!(
        rendered.contains("contiguously") || rendered.contains("before it starts"),
        "the diagnostic must reject a descending range, got:\n{rendered}"
    );
}

#[test]
fn an_unknown_phase_role_is_rejected() {
    let source = source_with("compound(prologue 0 = 0 .. 2)");
    let rendered = compile_error("compound.asem", &source);
    assert!(
        rendered.contains("`operation`, `memory`, or `completion`"),
        "the diagnostic must list the valid roles, got:\n{rendered}"
    );
}

#[test]
fn a_phase_that_emits_no_operations_is_rejected() {
    for body in [
        "phase operation 0 {}",
        "phase operation 0 { static if 0 { let value = const 7 : bits<64>; } }",
    ] {
        let source = source_with_body(
            &format!("{body}\nphase completion {{ finish fallthrough; }}"),
            "",
        );
        let rendered = compile_error("compound.asem", &source);
        assert!(rendered.contains("emits no"), "{rendered}");
    }
}

#[test]
fn nested_phases_are_rejected() {
    let source = source_with_body(
        r#"
    phase operation 0 {
        phase operation 1 { let value = const 7 : bits<64>; }
    }
    phase completion { finish fallthrough; }
"#,
        "",
    );
    let rendered = compile_error("compound.asem", &source);
    assert!(rendered.contains("nested"), "{rendered}");
}

#[test]
fn phase_blocks_cannot_be_mixed_with_numeric_clauses() {
    let source = source_with_body(
        r#"
    phase operation 0 { let value = const 7 : bits<64>; }
    phase memory 0 { store(value, value); }
    phase completion { finish fallthrough; }
"#,
        NUMERIC_PARTITION,
    );
    let rendered = compile_error("compound.asem", &source);
    assert!(rendered.contains("cannot mix"), "{rendered}");
}

#[test]
fn phase_blocks_cannot_have_unphased_siblings() {
    let source = source_with_body(
        r#"
    phase operation 0 { let value = const 7 : bits<64>; }
    store(value, value);
    phase completion { finish fallthrough; }
"#,
        "",
    );
    let rendered = compile_error("compound.asem", &source);
    assert!(rendered.contains("unphased"), "{rendered}");
}
