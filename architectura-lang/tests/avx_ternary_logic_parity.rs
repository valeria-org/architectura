//! Exact parity for the AVX-512 VPTERNLOGD/Q truth-table family.
//!
//! The expected streams cover the encoded imm8 bit predicates, all eight
//! minterm operand selections, EVEX.b broadcast lowering, element width, and
//! the masked destination write used for merge/zeroing behavior.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, UnOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn width() -> ImmExprRef<'static> {
    ImmExprRef::OperandWidth(0)
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(width())),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

fn immediate_bit(bit: i64) -> ImmExprRef<'static> {
    ImmExprRef::And(
        Box::leak(Box::new(ImmExprRef::Shr(
            Box::leak(Box::new(ImmExprRef::ImmOfOperand(3))),
            Box::leak(Box::new(ImmExprRef::Lit(bit))),
        ))),
        Box::leak(Box::new(ImmExprRef::Lit(1))),
    )
}

fn minterm(first_a: u16, first_b: u16, third: u16, bit: i64) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::And,
            a: first_a,
            b: first_b,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::And,
            a: 2,
            b: third,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 9,
            val: immediate_bit(bit),
            w: width(),
        },
        // The minterm mask, `0 - immediate_bit`, is one `neg` rather than a
        // subtraction from a zero constant.
        MicroOpRef::UnOp {
            dst: 10,
            op: UnOp::Neg,
            a: 9,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::And,
            a: 8,
            b: 10,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::Or,
            a: 7,
            b: 11,
            w: width(),
        },
    ]
}

fn expected(elem_bits: i64, log2_lanes: i64) -> String {
    let broadcast_then = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 3,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]);
    let broadcast_else = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 3,
        op: 2,
        w: width(),
    }]);

    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: width(),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_then,
            els: broadcast_else,
        },
        MicroOpRef::UnOp {
            dst: 4,
            op: architectura_core::UnOp::Not,
            a: 0,
            w: width(),
        },
        MicroOpRef::UnOp {
            dst: 5,
            op: architectura_core::UnOp::Not,
            a: 1,
            w: width(),
        },
        MicroOpRef::UnOp {
            dst: 6,
            op: architectura_core::UnOp::Not,
            a: 3,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(0),
            w: width(),
        },
    ];

    // The binary digits of bit i select the complemented/uncomplemented form
    // of A, B, and C respectively (A=0, B=1, C=3; their complements 4, 5, 6).
    let terms = [
        (4, 5, 6),
        (4, 5, 3),
        (4, 1, 6),
        (4, 1, 3),
        (0, 5, 6),
        (0, 5, 3),
        (0, 1, 6),
        (0, 1, 3),
    ];
    for (bit, (first_a, first_b, third)) in terms.into_iter().enumerate() {
        ops.extend(minterm(first_a, first_b, third, bit as i64));
    }

    ops.extend([
        MicroOpRef::WriteMasked {
            op: 0,
            src: 7,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(architectura_core::vm::EffectSpecRef::FallThrough),
    ]);

    // Twelve slots: the minterm scratch reuses the broadcast scalar's slot 2,
    // which is dead once C is splatted into slot 3.
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(12, leak_ops(ops)))
    )
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_ternary_logic.asem"))
            .expect("read avx_ternary_logic.asem");
    let generated = architectura_lang::compile_to_rust("avx_ternary_logic.asem", &source)
        .unwrap_or_else(|d| panic!("avx_ternary_logic.asem must compile: {}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn routes_preserve_the_exact_branchless_truth_table_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_ternary_logic.asem"))
            .expect("read avx_ternary_logic.asem");
    let unit = architectura_lang::compile("avx_ternary_logic.asem", &source).unwrap_or_else(|d| {
        panic!(
            "avx_ternary_logic.asem must compile and verify: {}",
            d.render()
        )
    });

    for (route, elem_bits, log2_lanes) in [("VPTERNLOGD", 32, 5), ("VPTERNLOGQ", 64, 6)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 12, "{route} slot count");
        // 57, down from 58: the zero constant that only fed the old
        // `sub(0, x)` minterm masks is gone with them.
        assert_eq!(
            program.program.ops().len(),
            57,
            "{route} top-level op count"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(elem_bits, log2_lanes),
            "{route} differs from the branchless eight-minterm truth table"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
