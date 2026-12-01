//! Exact parity for the explicit VEX/EVEX packed move streams.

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

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(ImmExprRef::OperandWidth(0))),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

/// The masked-store loop counts lanes of the register *source* (operand 1),
/// since operand 0 is the memory destination there.
fn source_lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(ImmExprRef::OperandWidth(1))),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

fn ops(v: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(v.into_boxed_slice())
}

fn bytes(elem_bits: i64) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(ImmExprRef::Div(
        Box::leak(Box::new(ImmExprRef::Lit(elem_bits))),
        Box::leak(Box::new(ImmExprRef::Lit(8))),
    )))
}

/// The unmasked realization — every VEX form, and an EVEX form encoded with k0
/// — is a single full-width access, which is what `WriteMasked` lowers to when
/// no mask is present.
fn unmasked(elem_bits: i64, log2_lanes: i64) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

/// A masked store is merge-only and per element: masked-off bytes must not be
/// written and must not fault, so it cannot read-modify-write full width.
fn masked_store(elem_bits: i64, log2_lanes: i64) -> Vec<MicroOpRef<'static>> {
    let body = ops(vec![
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::LShr,
            a: 2,
            b: 3,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 5,
            a: 4,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Mul(Box::leak(Box::new(ImmExprRef::Lane)), bytes(elem_bits)),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Add,
            a: 0,
            b: 7,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 8,
            src: 6,
            cond: 5,
        },
    ]);
    vec![
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::ReadWriteMask {
            dst: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: source_lanes(log2_lanes),
            body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

/// A masked load likewise fetches only the active elements.
fn masked_load(elem_bits: i64, log2_lanes: i64) -> Vec<MicroOpRef<'static>> {
    let zeroing = ops(vec![MicroOpRef::Const {
        dst: 10,
        val: ImmExprRef::Lit(0),
        w: ImmExprRef::Lit(elem_bits),
    }]);
    let merging = ops(vec![MicroOpRef::VExtract {
        dst: 10,
        vec: 1,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }]);
    let body = ops(vec![
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::LShr,
            a: 2,
            b: 4,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 6,
            a: 5,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Mul(Box::leak(Box::new(ImmExprRef::Lane)), bytes(elem_bits)),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Add,
            a: 0,
            b: 7,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::LoadCond {
            dst: 9,
            addr: 8,
            cond: 6,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: zeroing,
            els: merging,
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 6,
            a: 9,
            b: 10,
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
    ]);
    vec![
        MicroOpRef::EffAddr { dst: 0, op: 1 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadWriteMask {
            dst: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

fn expected(elem_bits: i64, log2_lanes: i64) -> String {
    let reg_to_reg = ops(unmasked(elem_bits, log2_lanes));
    let load_or_reg = ops(vec![MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(1),
        then: ops(masked_load(elem_bits, log2_lanes)),
        els: reg_to_reg,
    }]);
    let masked = ops(vec![MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: ops(masked_store(elem_bits, log2_lanes)),
        els: load_or_reg,
    }]);
    let ops_top = [MicroOpRef::StaticIf {
        pred: BuildPred::HasWriteMask,
        then: masked,
        els: ops(unmasked(elem_bits, log2_lanes)),
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops_top)))
}

fn load_unit() -> archsem_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_masked_moves.asem"))
        .expect("read avx_masked_moves.asem");
    archsem_lang::compile("avx_masked_moves.asem", &source)
        .unwrap_or_else(|d| panic!("Asem source must compile and verify:\n{}", d.render()))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_masked_moves.asem"))
        .expect("read avx_masked_moves.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_masked_moves_programs.rs"),
    )
    .expect("read avx_masked_moves_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_masked_moves.asem", &source)
        .unwrap_or_else(|d| panic!("avx_masked_moves.asem must compile:\n{}", d.render()));
    let normalize = |text: &str| {
        let text = text.replace("\r\n", "\n");
        text[text.find("//!").expect("generated module doc comment")..].to_string()
    };
    assert_eq!(
        normalize(&generated),
        normalize(&checked_in),
        "generated module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn packed_moves_match_handwritten_streams() {
    let unit = load_unit();
    let expected_routes = [
        ("VMOVUPS", 32, 5),
        ("VMOVAPS", 32, 5),
        ("VMOVUPD", 64, 6),
        ("VMOVAPD", 64, 6),
        ("VMOVDQA32", 32, 5),
        ("VMOVDQA64", 64, 6),
        ("VMOVDQU8", 8, 3),
        ("VMOVDQU16", 16, 4),
        ("VMOVDQU32", 32, 5),
        ("VMOVDQU64", 64, 6),
    ];
    for (route, elem_bits, log2_lanes) in expected_routes {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 12, "{route} slots");
        assert_eq!(program.program.ops().len(), 1, "{route} ops");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(elem_bits, log2_lanes),
            "{route} stream"
        );
    }
}
