//! Asem coverage for the core `VecCompare` and `VecReduce` micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, CmpOp, MicroOp, ReduceKind, SemProgram};

const SOURCE: &str = r#"
language asem 1.0;
module test.vector_compare_reduce;

pattern compare_reduce {
    let a = read operand 1 : bits<128>;
    let b = read operand 2 : bits<128>;
    let matches = vec_compare eq(a, b) lanes(32, 4);
    let sum = vec_reduce add(matches) lanes(32, 4);
    finish fallthrough;
}
"#;

static EXPECTED_OPS: &[MicroOp] = &[
    ReadOp {
        dst: 0,
        op: 1,
        w: Lit(128),
    },
    ReadOp {
        dst: 1,
        op: 2,
        w: Lit(128),
    },
    VecCompare {
        dst: 2,
        pred: CmpOp::Eq,
        a: 0,
        b: 1,
        elem_bits: Lit(32),
        lanes: Lit(4),
    },
    VecReduce {
        dst: 3,
        kind: ReduceKind::Add,
        a: 2,
        elem_bits: Lit(32),
        lanes: Lit(4),
    },
    Return(EffectSpec::FallThrough),
];

static EXPECTED: SemProgram = SemProgram::new(4, EXPECTED_OPS);

#[test]
fn compare_and_reduce_lower_to_the_exact_core_stream() {
    let unit = architectura_lang::compile("vector_compare_reduce.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    assert_eq!(unit.programs.len(), 1);

    let actual = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let expected = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(actual, expected);
}

#[test]
fn compare_and_reduce_render_as_typed_rust_micro_ops() {
    let rust = architectura_lang::compile_to_rust("vector_compare_reduce.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must render:\n{}", diagnostics.render()));
    assert!(rust.contains("VecCompare {"), "{rust}");
    assert!(
        rust.contains("pred: architectura_core::CmpOp::Eq"),
        "{rust}"
    );
    assert!(rust.contains("VecReduce {"), "{rust}");
    assert!(
        rust.contains("kind: architectura_core::ReduceKind::Add"),
        "{rust}"
    );
}

#[test]
fn every_integer_predicate_and_reduction_kind_is_accepted() {
    for predicate in [
        "eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge",
    ] {
        let source = SOURCE.replace("vec_compare eq", &format!("vec_compare {predicate}"));
        architectura_lang::compile("predicate.asem", &source)
            .unwrap_or_else(|diagnostics| panic!("{predicate}: {}", diagnostics.render()));
    }

    for kind in ["add", "smax", "umax", "smin", "umin"] {
        let source = SOURCE.replace("vec_reduce add", &format!("vec_reduce {kind}"));
        architectura_lang::compile("reduction.asem", &source)
            .unwrap_or_else(|diagnostics| panic!("{kind}: {}", diagnostics.render()));
    }
}

#[test]
fn unknown_predicate_and_reduction_are_source_diagnostics() {
    let bad_predicate = SOURCE.replace("vec_compare eq", "vec_compare bogus");
    let error = architectura_lang::compile("bad_predicate.asem", &bad_predicate)
        .expect_err("unknown predicate must fail");
    let rendered = error.render();
    assert!(
        rendered.contains("unknown comparison `bogus`"),
        "{rendered}"
    );
    assert!(rendered.contains("bad_predicate.asem:"), "{rendered}");

    let bad_reduction = SOURCE.replace("vec_reduce add", "vec_reduce bogus");
    let error = architectura_lang::compile("bad_reduction.asem", &bad_reduction)
        .expect_err("unknown reduction must fail");
    let rendered = error.render();
    assert!(
        rendered.contains("unknown vector reduction `bogus`"),
        "{rendered}"
    );
    assert!(rendered.contains("bad_reduction.asem:"), "{rendered}");
}
