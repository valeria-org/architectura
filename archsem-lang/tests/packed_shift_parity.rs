//! Exact parity for the SSE packed shift family.
//!
//! The expected streams check both count widths, the immediate/register branch,
//! safe shift counts, out-of-range selects, lane unrolls and byte shifts. Slot
//! IDs follow the order in which the Asem template introduces each value.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn expected_shift(op: BinOp, elem_bits: i64, lanes: i64) -> String {
    let then_body = [
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::ImmOfOperand(1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::ImmOfOperand(1),
            w: ImmExprRef::Lit(64),
        },
    ];
    let else_body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(64),
        },
    ];
    let body = [
        MicroOpRef::VExtract {
            dst: 11,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op,
            a: 11,
            b: 10,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 13,
            cond: 6,
            a: 12,
            b: 7,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 13,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(1),
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::ULt,
            a: 4,
            b: 5,
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 9,
            op: CmpOp::ULt,
            a: 3,
            b: 8,
        },
        MicroOpRef::Select {
            dst: 10,
            cond: 9,
            a: 3,
            b: 7,
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

fn expected_ashift(elem_bits: i64, sign_fill: i64, lanes: i64) -> String {
    let then_body = [
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::ImmOfOperand(1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::ImmOfOperand(1),
            w: ImmExprRef::Lit(64),
        },
    ];
    let else_body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(64),
        },
    ];
    let body = [
        MicroOpRef::VExtract {
            dst: 11,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::AShr,
            a: 11,
            b: 10,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::AShr,
            a: 11,
            b: 7,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 14,
            cond: 6,
            a: 12,
            b: 13,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 14,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(1),
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::ULt,
            a: 4,
            b: 5,
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(sign_fill),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 9,
            op: CmpOp::ULt,
            a: 3,
            b: 8,
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 10,
            cond: 9,
            a: 3,
            b: 10,
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops)))
}

fn expected_byte_shift(op: BinOp) -> String {
    let immediate_bits = Box::leak(Box::new(ImmExprRef::ImmOfOperand(1)));
    let eight = Box::leak(Box::new(ImmExprRef::Lit(8)));
    let count = ImmExprRef::Mul(immediate_bits, eight);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 1,
            val: count,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(128),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Cmp {
            dst: 3,
            op: CmpOp::ULt,
            a: 1,
            b: 2,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 5,
            cond: 3,
            a: 1,
            b: 4,
        },
        MicroOpRef::BinOp {
            dst: 6,
            op,
            a: 0,
            b: 5,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 7,
            cond: 3,
            a: 6,
            b: 4,
        },
        MicroOpRef::WriteOp { op: 0, src: 7 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(8, &ops)))
}

#[test]
fn packed_shift_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_shift.asem"))
        .expect("read packed_shift.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_shift_programs.rs"))
            .expect("read packed_shift_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_shift.asem", &source)
        .unwrap_or_else(|d| panic!("packed_shift.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated packed_shift module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_packed_shift_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_shift.asem"))
        .expect("read packed_shift.asem");
    let unit = archsem_lang::compile("packed_shift.asem", &source)
        .unwrap_or_else(|d| panic!("packed_shift.asem must compile:\n{}", d.render()));

    for (route, op, elem_bits, lanes) in [
        ("PSLLW", BinOp::Shl, 16, 8),
        ("PSLLD", BinOp::Shl, 32, 4),
        ("PSLLQ", BinOp::Shl, 64, 2),
        ("PSRLW", BinOp::LShr, 16, 8),
        ("PSRLD", BinOp::LShr, 32, 4),
        ("PSRLQ", BinOp::LShr, 64, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 14, "{route} slot count");
        assert_eq!(
            program.program.ops().len(),
            13,
            "{route} top-level op count"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_shift(op, elem_bits, lanes),
            "{route} stream mismatch"
        );
    }

    for (route, elem_bits, sign_fill, lanes) in [("PSRAW", 16, 15, 8), ("PSRAD", 32, 31, 4)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 15, "{route} slot count");
        assert_eq!(
            program.program.ops().len(),
            14,
            "{route} top-level op count"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_ashift(elem_bits, sign_fill, lanes),
            "{route} stream mismatch"
        );
    }

    for (route, op) in [("PSLLDQ", BinOp::Shl), ("PSRLDQ", BinOp::LShr)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 8, "{route} slot count");
        assert_eq!(
            program.program.ops().len(),
            10,
            "{route} top-level op count"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_byte_shift(op),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 10);
}
