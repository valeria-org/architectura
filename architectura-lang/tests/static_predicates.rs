//! Typed Asem spellings for static operand and lane predicates.

use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef;
use architectura_core::BuildPred;
use architectura_lang::ast::{Item, PredExpr, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.static_predicates;

pattern predicates {
    static if has_broadcast { }
    static if has_embedded_rounding { }
    static if mask_zeroing { }
    static if operand_is_immediate(2) { }
    static if operand_is_memory(1) { }
    static if operand_is_register(0) { }
    static if operand_imm_bit(2, 5) { }
    static if dst_width_eq(64) { }
    static if operand_width(0) >= 128 { }
    static for lane in 0 .. 2 {
        static if lane_even { } else { }
    }
    static if long_mode { }
    static if mode16 { }
    finish fallthrough;
}
"#;

#[test]
fn parser_builds_typed_operand_and_lane_predicates() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    assert!(matches!(
        &pattern.body[0],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::Flag(name) if name.node == "has_broadcast")
    ));
    assert!(matches!(
        &pattern.body[1],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::Flag(name) if name.node == "has_embedded_rounding")
    ));
    assert!(matches!(
        &pattern.body[2],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::Flag(name) if name.node == "mask_zeroing")
    ));
    assert!(matches!(
        &pattern.body[3],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::OperandIsImmediate(index) if index.node == 2)
    ));
    assert!(matches!(
        &pattern.body[4],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::OperandIsMemory(index) if index.node == 1)
    ));
    assert!(matches!(
        &pattern.body[5],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::OperandIsRegister(index) if index.node == 0)
    ));
    assert!(matches!(
        &pattern.body[6],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::OperandImmBit { operand, bit }
                if matches!(operand, architectura_lang::ast::MetaExpr::Lit(i) if i.node == 2) && bit.node == 5)
    ));
    assert!(matches!(
        &pattern.body[7],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::DstWidthEq(width) if width.node == 64)
    ));
    assert!(matches!(
        &pattern.body[8],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::OperandWidthGe { operand, width }
                if operand.node == 0 && width.node == 128)
    ));
    let Stmt::StaticFor(lanes) = &pattern.body[9] else {
        panic!("expected a lane loop");
    };
    assert!(matches!(
        &lanes.body[0],
        Stmt::StaticIf(stmt) if matches!(stmt.predicate, PredExpr::LaneEven)
    ));
    assert!(matches!(
        &pattern.body[10],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::Flag(name) if name.node == "long_mode")
    ));
    assert!(matches!(
        &pattern.body[11],
        Stmt::StaticIf(stmt)
            if matches!(&stmt.predicate, PredExpr::Flag(name) if name.node == "mode16")
    ));
}

#[test]
fn lowering_uses_the_exact_build_pred_variants_and_verifies() {
    let unit = architectura_lang::compile("predicates.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let program = unit
        .programs
        .into_iter()
        .next()
        .expect("one compiled program")
        .program
        .leak_static();
    program
        .verify()
        .expect("lowered static predicates must canonically verify");

    let ops = program.ops;
    assert!(matches!(
        ops[0],
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            ..
        }
    ));
    assert!(matches!(
        ops[1],
        MicroOpRef::StaticIf {
            pred: BuildPred::HasEmbeddedRounding,
            ..
        }
    ));
    assert!(matches!(
        ops[2],
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            ..
        }
    ));
    assert!(matches!(
        ops[3],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            ..
        }
    ));
    assert!(matches!(
        ops[4],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(1),
            ..
        }
    ));
    assert!(matches!(
        ops[5],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsRegister(0),
            ..
        }
    ));
    assert!(matches!(
        ops[6],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandImmBit { op: 2, bit: 5 },
            ..
        }
    ));
    assert!(matches!(
        ops[7],
        MicroOpRef::StaticIf {
            pred: BuildPred::DstWidthEq(64),
            ..
        }
    ));
    assert!(matches!(
        ops[8],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
            ..
        }
    ));
    let MicroOpRef::Unroll {
        count: Lit(2),
        body,
    } = ops[9]
    else {
        panic!("expected an unrolled lane body: {:?}", ops[9]);
    };
    assert!(matches!(
        body[0],
        MicroOpRef::StaticIf {
            pred: BuildPred::LaneEven,
            ..
        }
    ));
    assert!(matches!(
        ops[10],
        MicroOpRef::StaticIf {
            pred: BuildPred::LongMode,
            ..
        }
    ));
    assert!(matches!(
        ops[11],
        MicroOpRef::StaticIf {
            pred: BuildPred::LegacyMode16,
            ..
        }
    ));
}

#[test]
fn rust_emission_names_the_exact_build_pred_variants() {
    let rust = architectura_lang::compile_to_rust("predicates.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "BuildPred::HasBroadcast",
        "BuildPred::HasEmbeddedRounding",
        "BuildPred::MaskZeroing",
        "BuildPred::OperandIsImmediate(2)",
        "BuildPred::OperandIsMemory(1)",
        "BuildPred::OperandIsRegister(0)",
        "BuildPred::OperandImmBit { op: 2, bit: 5 }",
        "BuildPred::DstWidthEq(64)",
        "BuildPred::OperandWidthGe { op: 0, n: 128 }",
        "BuildPred::LaneEven",
        "BuildPred::LongMode",
        "BuildPred::LegacyMode16",
    ] {
        assert!(
            emitted::contains(&rust, expected),
            "missing `{expected}` in:\n{rust}"
        );
    }
}

#[test]
fn immediate_bit_predicate_accepts_a_constant_operand_expression() {
    let source = r#"
language asem 1.0;
module test.operand_binding;
template test(field: width) {
    static if operand_imm_bit(add(field, 1), 5) { }
    finish fallthrough;
}
program TEST route "TEST" = test(1);
"#;
    let rust = architectura_lang::compile_to_rust("binding.asem", source).unwrap();
    assert!(emitted::contains(
        &rust,
        "BuildPred::OperandImmBit { op: 2, bit: 5 }"
    ));
}

#[test]
fn predicate_arguments_must_be_literals() {
    let bad = SOURCE.replace("operand_is_memory(1)", "operand_is_memory(lane)");
    let error = architectura_lang::compile("bad-predicate.asem", &bad)
        .expect_err("operand predicate indices must be literals");
    assert!(
        error.render().contains("expected a literal operand index"),
        "{}",
        error.render()
    );

    let bad = SOURCE.replace("operand_width(0) >= 128", "operand_width(0) >= lane");
    let error = architectura_lang::compile("bad-width.asem", &bad)
        .expect_err("operand width thresholds must be literals");
    assert!(
        error
            .render()
            .contains("expected a literal width after `>=`"),
        "{}",
        error.render()
    );
}

#[test]
fn predicate_arguments_are_range_checked() {
    for (needle, replacement, expected) in [
        (
            "operand_is_immediate(2)",
            "operand_is_immediate(256)",
            "operand index 256 is out of range (expected 0..=255)",
        ),
        (
            "operand_width(0) >= 128",
            "operand_width(0) >= 65536",
            "operand width 65536 is out of range (expected 0..=65535)",
        ),
        (
            "operand_imm_bit(2, 5)",
            "operand_imm_bit(2, 65536)",
            "immediate bit index 65536 is out of range (expected 0..=65535)",
        ),
        (
            "operand_imm_bit(2, 5)",
            "operand_imm_bit(add(255, 1), 5)",
            "operand index 256 is out of range (expected 0..=255)",
        ),
        (
            "operand_imm_bit(2, 5)",
            "operand_imm_bit(dst_width, 5)",
            "an operand index must fold to a compile-time constant",
        ),
        (
            "dst_width_eq(64)",
            "dst_width_eq(65536)",
            "destination width 65536 is out of range (expected 0..=65535)",
        ),
    ] {
        let bad = SOURCE.replace(needle, replacement);
        let error = architectura_lang::compile("out-of-range.asem", &bad)
            .expect_err("out-of-range predicate argument must fail lowering");
        assert!(error.render().contains(expected), "{}", error.render());
    }
}

#[test]
fn lowering_rejects_a_value_defined_in_only_one_predicate_arm() {
    let source = r#"
language asem 1.0;
module test.bad_static_predicate;

pattern bad {
    static if operand_is_memory(0) {
        let value = read operand 0 : bits<64>;
    }
    write operand 1 <- value;
    finish fallthrough;
}
"#;
    let error = architectura_lang::compile("bad-static-flow.asem", source)
        .expect_err("a maybe-uninitialized branch binding must be rejected");
    assert!(
        error.render().contains("unknown value `value`"),
        "{}",
        error.render()
    );
}
#[test]
fn element_width_predicate_round_trips_and_has_a_distinct_canonical_tag() {
    let source="language asem 1.0; module test.elem_width; pattern p {static if elem_bits_eq(32) {} finish fallthrough;}";
    let unit = architectura_lang::compile("elem.asem", source).unwrap();
    let program = unit.programs[0].program.as_program();
    assert!(matches!(
        program.ops[0],
        MicroOpRef::StaticIf {
            pred: BuildPred::ElemBitsEq(32),
            ..
        }
    ));
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded = architectura_lang::package::load_package(
        &wire,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .unwrap();
    assert!(matches!(
        loaded[0].program.owned().ops[0],
        architectura_core::vm_owned::OwnedMicroOp::StaticIf {
            pred: BuildPred::ElemBitsEq(32),
            ..
        }
    ));
    assert!(architectura_lang::compile_to_rust("elem.asem", source)
        .unwrap()
        .contains("BuildPred::ElemBitsEq(32)"));
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let encode = |p: BuildPred| {
        let mut e = CanonicalEncoder::new(4096).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    assert_ne!(
        encode(BuildPred::ElemBitsEq(32)),
        encode(BuildPred::DstWidthEq(32))
    );
    let error = architectura_lang::compile(
        "bad.asem",
        &source.replace("elem_bits_eq(32)", "elem_bits_eq(65536)"),
    )
    .unwrap_err();
    assert!(error
        .render()
        .contains("element width 65536 is out of range"));
}
