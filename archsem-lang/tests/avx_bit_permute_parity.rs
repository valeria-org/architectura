//! Exact parity for the AVX-512 VBMI/BITALG bit-permute family.
//!
//! The expected streams mirror the handwritten VPMULTISHIFTQB and
//! VPSHUFBITQMB programs in archsem-x86/src/programs.rs.  This test covers
//! operand order, broadcast lowering, per-byte/per-qword lane mapping, the
//! exact scratch-slot shape, and the explicit destination-mask behavior.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::BinOp;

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn lanes(log2_lanes: i64, operand: u8) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(operand)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn expected_multishift() -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 10,
            op: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 10,
            elem_bits: ImmExprRef::Lit(64),
            lanes: lanes(6, 0),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::Zext {
            dst: 5,
            a: 4,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 5,
            b: 3,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 1,
            lane: ImmExprRef::Shr(
                Box::leak(Box::new(ImmExprRef::Lane)),
                Box::leak(Box::new(ImmExprRef::Lit(3))),
            ),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Ror,
            a: 7,
            b: 6,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 9,
            a: 8,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 9,
            lane: ImmExprRef::Lane,
        },
    ]));
    let ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(63),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes(3, 0),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(8),
            lanes: lanes(3, 0),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    format!("{}", display_sem_program(&SemProgramRef::new(11, ops)))
}

fn expected_shufbit() -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Shr(
                Box::leak(Box::new(ImmExprRef::Lane)),
                Box::leak(Box::new(ImmExprRef::Lit(3))),
            ),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(8),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 5,
            b: 3,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::LShr,
            a: 4,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 9,
            a: 8,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Zext {
            dst: 10,
            a: 9,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 11,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::Shl,
            a: 10,
            b: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::Or,
            a: 2,
            b: 12,
            w: ImmExprRef::Lit(64),
        },
    ]));
    let ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(63),
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Unroll {
            count: lanes(3, 1),
            body,
        },
        MicroOpRef::ReadWriteMask {
            dst: 13,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::And,
            a: 2,
            b: 13,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    format!("{}", display_sem_program(&SemProgramRef::new(14, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_bit_permute.asem"))
        .expect("read avx_bit_permute.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_bit_permute_programs.rs"))
            .expect("read avx_bit_permute_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_bit_permute.asem", &source)
        .unwrap_or_else(|d| panic!("avx_bit_permute.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated bit-permute module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_preserves_the_exact_bit_permute_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_bit_permute.asem"))
        .expect("read avx_bit_permute.asem");
    let unit = archsem_lang::compile("avx_bit_permute.asem", &source).unwrap_or_else(|d| {
        panic!(
            "avx_bit_permute.asem must compile and verify:\n{}",
            d.render()
        )
    });

    let multishift = unit
        .programs
        .iter()
        .find(|program| program.route == "VPMULTISHIFTQB")
        .expect("VPMULTISHIFTQB present");
    assert_eq!(multishift.program.slot_count(), 11);
    assert_eq!(multishift.program.ops().len(), 7);
    assert_eq!(
        format!("{}", display_sem_program(&multishift.program.as_program())),
        expected_multishift(),
        "VPMULTISHIFTQB differs from the handwritten stream"
    );

    let shufbit = unit
        .programs
        .iter()
        .find(|program| program.route == "VPSHUFBITQMB")
        .expect("VPSHUFBITQMB present");
    assert_eq!(shufbit.program.slot_count(), 14);
    assert_eq!(shufbit.program.ops().len(), 9);
    assert_eq!(
        format!("{}", display_sem_program(&shufbit.program.as_program())),
        expected_shufbit(),
        "VPSHUFBITQMB differs from the handwritten stream"
    );

    assert_eq!(unit.programs.len(), 2);
}
