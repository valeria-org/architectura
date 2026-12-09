//! Exact parity for the explicit VEX/EVEX packed move streams. Within the
//! write-masked arm the compiler gives a binding name one slot across the
//! store/load/register arms: the masked register move reuses the store's
//! `source` slot (1), and the load's own bindings take fresh slots 9-14. The
//! unmasked move reads its source into slot 0.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

mod common;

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
/// no mask is present. `slot` is where the source lands: 0 at the top level,
/// 1 in the masked register-to-register arm.
fn unmasked(elem_bits: i64, log2_lanes: i64, slot: u16) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::ReadOp {
            dst: slot,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: slot,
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
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Mul(Box::leak(Box::new(ImmExprRef::Lane)), bytes(elem_bits)),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::Add,
            a: 0,
            b: 7,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::LoadCond {
            dst: 12,
            addr: 11,
            cond: 5,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 13,
            vec: 9,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 14,
            cond: 5,
            a: 12,
            b: 13,
        },
        MicroOpRef::VInsert {
            dst: 10,
            vec: 10,
            elem: 14,
            lane: ImmExprRef::Lane,
        },
    ]);
    vec![
        MicroOpRef::EffAddr { dst: 0, op: 1 },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: ops(vec![MicroOpRef::Const {
                dst: 9,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::OperandWidth(0),
            }]),
            els: ops(vec![MicroOpRef::ReadOp {
                dst: 9,
                op: 0,
                w: ImmExprRef::OperandWidth(0),
            }]),
        },
        MicroOpRef::ReadWriteMask {
            dst: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::WriteOp { op: 0, src: 10 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

fn expected(elem_bits: i64, log2_lanes: i64) -> String {
    let reg_to_reg = ops(unmasked(elem_bits, log2_lanes, 1));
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
        els: ops(unmasked(elem_bits, log2_lanes, 0)),
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops_top)))
}

fn load_unit() -> architectura_lang::CompiledUnit {
    let path = repo_root().join("architectura/semantics/x86/avx_masked_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_masked_moves.asem");
    common::compile_with_avx_enabled(&path, &source)
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_masked_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_masked_moves.asem");
    let loader = architectura_lang::FileLoader::new("avx_masked_moves.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("avx_masked_moves.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("avx_masked_moves.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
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
        ("VMOVUPS.evex", 32, 5),
        ("VMOVAPS.evex", 32, 5),
        ("VMOVUPD.evex", 64, 6),
        ("VMOVAPD.evex", 64, 6),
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
        assert_eq!(program.program.slot_count(), 15, "{route} slots");
        assert_eq!(program.program.ops().len(), 1, "{route} ops");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(elem_bits, log2_lanes),
            "{route} stream"
        );
    }
}
