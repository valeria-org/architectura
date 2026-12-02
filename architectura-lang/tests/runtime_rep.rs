//! Runtime REP control is expressed as an exact graph of named SemPrograms.

use architectura_core::vm::{EffectSpecRef, MicroOpRef};
use architectura_core::BuildPred;

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.runtime_rep;

register RCX = physical 2;
register ZF = flag 6;

subprogram STRING_BODY {
    finish fallthrough;
}

subprogram REP_COUNT_LATCH @slots(3) {
    let count @slot(0) = read reg RCX : bits<64>;
    let zero @slot(1) = const 0 : bits<64>;
    let nonzero @slot(2) = cmp ne(count, zero);
    finish loop_latch nonzero;
}

subprogram REP_COMPARE_LATCH @slots(7) {
    let count @slot(0) = read reg RCX : bits<64>;
    let zero @slot(1) = const 0 : bits<64>;
    let count_nonzero @slot(2) = cmp ne(count, zero);
    let zf @slot(3) = read reg ZF : bits<1>;
    let zero_bit @slot(5) = const 0 : bits<1>;
    static if has_repne_prefix {
        let zf_match @slot(4) = cmp eq(zf, zero_bit);
    } else {
        let zf_match @slot(4) = cmp ne(zf, zero_bit);
    }
    let continue_rep @slot(6) = binop and(count_nonzero, zf_match) : bits<1>;
    finish loop_latch continue_rep;
}

pattern STRING_ROOT @slots(3) {
    let count @slot(0) = read reg RCX : bits<64>;
    let zero @slot(1) = const 0 : bits<64>;
    let nonzero @slot(2) = cmp ne(count, zero);
    finish rep nonzero body STRING_BODY latch REP_COMPARE_LATCH;
}
"#;

#[test]
fn rep_and_compare_latch_lower_to_exact_core_effects() {
    let unit = architectura_lang::compile("runtime-rep.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    assert_eq!(unit.programs.len(), 4);
    assert!(unit.programs[..3].iter().all(|program| !program.routed));
    assert!(unit.programs[3].routed);

    let compare = &unit.programs[2].program;
    assert!(matches!(
        compare.ops()[5],
        MicroOpRef::StaticIf {
            pred: BuildPred::HasRepNePrefix,
            ..
        }
    ));
    assert!(matches!(
        compare.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::LoopLatch { cond: 6 }))
    ));

    let root = &unit.programs[3].program;
    let Some(MicroOpRef::Return(EffectSpecRef::Rep {
        cond: 2,
        body,
        latch,
    })) = root.ops().last()
    else {
        panic!("root must end in the exact REP effect");
    };
    assert_eq!(body.n_slots, 0);
    assert_eq!(latch.n_slots, 7);
    assert!(matches!(
        latch.ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::LoopLatch { cond: 6 }))
    ));
}

#[test]
fn rust_emission_uses_private_static_references_and_routes_only_the_root() {
    let rust = architectura_lang::compile_to_rust("runtime-rep.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must emit:\n{}", diagnostics.render()));

    assert!(
        emitted::contains(&rust, "static STRING_BODY: SemProgram"),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "static REP_COMPARE_LATCH: SemProgram"),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "body: &STRING_BODY, latch: &REP_COMPARE_LATCH"),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "\"STRING_ROOT\" => Some(&STRING_ROOT)"),
        "{rust}"
    );
    assert!(!emitted::contains(&rust, "\"STRING_BODY\" =>"), "{rust}");
    assert!(
        !emitted::contains(&rust, "\"REP_COMPARE_LATCH\" =>"),
        "{rust}"
    );
}

#[test]
fn packages_embed_helpers_but_expose_only_routed_programs() {
    let unit = architectura_lang::compile("runtime-rep.asem", SOURCE).expect("must compile");
    let package = architectura_lang::package::build_package(&unit);
    assert_eq!(package.programs.len(), 1);
    assert_eq!(package.programs[0].symbol, "STRING_ROOT");
}

#[test]
fn unknown_rep_reference_is_rejected_without_approximation() {
    let source = r#"
language asem 1.0;
module test.bad_rep;
pattern ROOT {
    let yes = const 1 : bits<1>;
    finish rep yes body MISSING latch MISSING;
}
"#;
    let diagnostics = architectura_lang::compile("bad-rep.asem", source)
        .expect_err("unknown subprogram references must fail");
    assert!(
        diagnostics
            .render()
            .contains("unknown REP body subprogram `MISSING`"),
        "{}",
        diagnostics.render()
    );
}
