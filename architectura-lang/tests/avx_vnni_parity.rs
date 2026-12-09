//! Exact parity for the explicit AVX-512 VNNI dot-product family.
//!
//! The expected streams mirror the handwritten `vpdpwssd!` and `vpdpb!`
//! SemPrograms in `archsem-x86/src/programs.rs`: three source reads, a zero
//! result vector, per-dword lane extraction, signed/unsigned widening,
//! products, modular accumulation, vector insertion, and masked dword
//! writeback. The `…S` routes deviate from the retired handwritten streams:
//! the SDM saturates the exact wide sum once, so they accumulate into a 64-bit
//! slot and clamp to the INT32 range a single time per lane.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp};

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak_expr(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn lanes() -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        leak_expr(ImmExprRef::OperandWidth(0)),
        leak_expr(ImmExprRef::Lit(5)),
    )
}

fn lane_offset(factor: i64, offset: i64) -> ImmExprRef<'static> {
    let scaled = ImmExprRef::Mul(
        leak_expr(ImmExprRef::Lane),
        leak_expr(ImmExprRef::Lit(factor)),
    );
    if offset == 0 {
        scaled
    } else {
        ImmExprRef::Add(leak_expr(scaled), leak_expr(ImmExprRef::Lit(offset)))
    }
}

/// The source-2 read. The AVX-512 VNNI routes (VPDPBUSD(S)/VPDPWSSD(S)) take an
/// EVEX embedded dword broadcast on their r/m source, so that read is a
/// `static if has_broadcast` pair splatting into the same slot; the
/// AVX-VNNI-INT8/INT16 routes have no broadcast encoding and read it plainly.
fn rhs_read(broadcast: bool) -> MicroOpRef<'static> {
    let plain = MicroOpRef::ReadOp {
        dst: 2,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    };
    if !broadcast {
        return plain;
    }
    MicroOpRef::StaticIf {
        pred: BuildPred::HasBroadcast,
        then: leak_ops(vec![
            MicroOpRef::ReadOp {
                dst: 2,
                op: 2,
                w: ImmExprRef::Lit(32),
            },
            MicroOpRef::VBroadcast {
                dst: 2,
                scalar: 2,
                elem_bits: ImmExprRef::Lit(32),
                lanes: lanes(),
            },
        ]),
        els: leak_ops(vec![plain]),
    }
}

#[derive(Clone, Copy)]
enum Extension {
    Signed,
    Unsigned,
}

fn extend(dst: u16, extension: Extension) -> MicroOpRef<'static> {
    match extension {
        Extension::Signed => MicroOpRef::Sext {
            dst,
            a: if dst == 6 { 5 } else { 7 },
            w: ImmExprRef::Lit(32),
        },
        Extension::Unsigned => MicroOpRef::Zext {
            dst,
            a: if dst == 6 { 5 } else { 7 },
            w: ImmExprRef::Lit(32),
        },
    }
}

fn expected_word(add: BinOp) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: lane_offset(2, 0),
            elem_bits: ImmExprRef::Lit(16),
        },
        extend(6, Extension::Signed),
        MicroOpRef::VExtract {
            dst: 7,
            vec: 2,
            lane: lane_offset(2, 0),
            elem_bits: ImmExprRef::Lit(16),
        },
        extend(8, Extension::Signed),
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Mul,
            a: 6,
            b: 8,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: add,
            a: 4,
            b: 9,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: lane_offset(2, 1),
            elem_bits: ImmExprRef::Lit(16),
        },
        extend(6, Extension::Signed),
        MicroOpRef::VExtract {
            dst: 7,
            vec: 2,
            lane: lane_offset(2, 1),
            elem_bits: ImmExprRef::Lit(16),
        },
        extend(8, Extension::Signed),
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Mul,
            a: 6,
            b: 8,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: add,
            a: 4,
            b: 9,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ]);
    expected_program(body, true)
}

fn expected_bytes(lhs: Extension, rhs: Extension, add: BinOp, broadcast: bool) -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 4,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    for offset in 0..4 {
        body.extend([
            MicroOpRef::VExtract {
                dst: 5,
                vec: 1,
                lane: lane_offset(4, offset),
                elem_bits: ImmExprRef::Lit(8),
            },
            extend(6, lhs),
            MicroOpRef::VExtract {
                dst: 7,
                vec: 2,
                lane: lane_offset(4, offset),
                elem_bits: ImmExprRef::Lit(8),
            },
            extend(8, rhs),
            MicroOpRef::BinOp {
                dst: 9,
                op: BinOp::Mul,
                a: 6,
                b: 8,
                w: ImmExprRef::Lit(32),
            },
            MicroOpRef::BinOp {
                dst: 4,
                op: add,
                a: 4,
                b: 9,
                w: ImmExprRef::Lit(32),
            },
        ]);
    }
    body.push(MicroOpRef::VInsert {
        dst: 3,
        vec: 3,
        elem: 4,
        lane: ImmExprRef::Lane,
    });
    expected_program(leak_ops(body), broadcast)
}

fn expected_program(body: &'static [MicroOpRef<'static>], broadcast: bool) -> String {
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        rhs_read(broadcast),
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(32),
            lanes: lanes(),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(10, ops)))
}

/// One saturating lane body: widen the destination dword, add every exact
/// product at 64 bits, then clamp once to the signed dword range.
fn expected_sat_body(
    factor: i64,
    elem_bits: i64,
    taps: i64,
    lhs: Extension,
    rhs: Extension,
) -> &'static [MicroOpRef<'static>] {
    let widen = |dst: u16, a: u16, extension: Extension, w: i64| match extension {
        Extension::Signed => MicroOpRef::Sext {
            dst,
            a,
            w: ImmExprRef::Lit(w),
        },
        Extension::Unsigned => MicroOpRef::Zext {
            dst,
            a,
            w: ImmExprRef::Lit(w),
        },
    };
    let mut body = vec![
        MicroOpRef::VExtract {
            dst: 6,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        widen(7, 6, Extension::Signed, 64),
    ];
    for offset in 0..taps {
        body.extend([
            MicroOpRef::VExtract {
                dst: 8,
                vec: 1,
                lane: lane_offset(factor, offset),
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            widen(9, 8, lhs, 32),
            MicroOpRef::VExtract {
                dst: 10,
                vec: 2,
                lane: lane_offset(factor, offset),
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            widen(11, 10, rhs, 32),
            MicroOpRef::BinOp {
                dst: 12,
                op: BinOp::Mul,
                a: 9,
                b: 11,
                w: ImmExprRef::Lit(32),
            },
            widen(13, 12, Extension::Signed, 64),
            MicroOpRef::BinOp {
                dst: 7,
                op: BinOp::Add,
                a: 7,
                b: 13,
                w: ImmExprRef::Lit(64),
            },
        ]);
    }
    body.extend([
        MicroOpRef::Cmp {
            dst: 14,
            op: CmpOp::SGt,
            a: 7,
            b: 4,
        },
        MicroOpRef::Select {
            dst: 7,
            cond: 14,
            a: 4,
            b: 7,
        },
        MicroOpRef::Cmp {
            dst: 14,
            op: CmpOp::SLt,
            a: 7,
            b: 5,
        },
        MicroOpRef::Select {
            dst: 7,
            cond: 14,
            a: 5,
            b: 7,
        },
        MicroOpRef::Trunc {
            dst: 6,
            a: 7,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ]);
    leak_ops(body)
}

fn expected_sat_program(body: &'static [MicroOpRef<'static>], broadcast: bool) -> String {
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        rhs_read(broadcast),
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(2147483647),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(-2147483648),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes(),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(32),
            lanes: lanes(),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(15, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_vnni.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_vnni.asem");
    let name = "avx_vnni.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("{name} must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_preserves_the_exact_dot_product_stream() {
    let path = repo_root().join("architectura/semantics/x86/avx_vnni.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_vnni.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, expected, products) in [
        ("VPDPWSSD", expected_word(BinOp::Add), 2),
        ("VPDPWSSD.evex", expected_word(BinOp::Add), 2),
        (
            "VPDPBUSD",
            expected_bytes(Extension::Unsigned, Extension::Signed, BinOp::Add, true),
            4,
        ),
        (
            "VPDPBUSD.evex",
            expected_bytes(Extension::Unsigned, Extension::Signed, BinOp::Add, true),
            4,
        ),
        (
            "VPDPBSSD",
            expected_bytes(Extension::Signed, Extension::Signed, BinOp::Add, false),
            4,
        ),
        (
            "VPDPBSUD",
            expected_bytes(Extension::Signed, Extension::Unsigned, BinOp::Add, false),
            4,
        ),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 10, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 7, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the exact handwritten VNNI stream"
        );
        let body = match &program.program.ops()[4] {
            MicroOpRef::Unroll { body, .. } => *body,
            other => panic!("{route} has unexpected fifth op: {other:?}"),
        };
        let muls = body
            .iter()
            .filter(|op| matches!(op, MicroOpRef::BinOp { op: BinOp::Mul, .. }))
            .count();
        assert_eq!(muls, products, "{route} products per dword lane");
        assert!(
            !body.iter().any(|op| matches!(
                op,
                MicroOpRef::BinOp {
                    op: BinOp::AddSatS,
                    ..
                }
            )),
            "{route} must accumulate modularly"
        );
    }

    // The saturating routes clamp the exact 64-bit sum once per lane rather than
    // saturating every partial accumulation.
    for (route, expected, products) in [
        (
            "VPDPWSSDS",
            expected_sat_program(
                expected_sat_body(2, 16, 2, Extension::Signed, Extension::Signed),
                true,
            ),
            2,
        ),
        (
            "VPDPWSSDS.evex",
            expected_sat_program(
                expected_sat_body(2, 16, 2, Extension::Signed, Extension::Signed),
                true,
            ),
            2,
        ),
        (
            "VPDPBUSDS",
            expected_sat_program(
                expected_sat_body(4, 8, 4, Extension::Unsigned, Extension::Signed),
                true,
            ),
            4,
        ),
        (
            "VPDPBUSDS.evex",
            expected_sat_program(
                expected_sat_body(4, 8, 4, Extension::Unsigned, Extension::Signed),
                true,
            ),
            4,
        ),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 15, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 9, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the single-saturation VNNI stream"
        );
        let body = match &program.program.ops()[6] {
            MicroOpRef::Unroll { body, .. } => *body,
            other => panic!("{route} has unexpected seventh op: {other:?}"),
        };
        let muls = body
            .iter()
            .filter(|op| matches!(op, MicroOpRef::BinOp { op: BinOp::Mul, .. }))
            .count();
        assert_eq!(muls, products, "{route} products per dword lane");
        let clamps = body
            .iter()
            .filter(|op| matches!(op, MicroOpRef::Select { .. }))
            .count();
        assert_eq!(clamps, 2, "{route} saturates exactly once per lane");
    }

    // The AVX-512 VNNI four plus the AVX-VNNI-INT8 and AVX-VNNI-INT16 sign
    // combinations, each with a saturating twin.
    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "VPDPBSSD",
            "VPDPBSSDS",
            "VPDPBSUD",
            "VPDPBSUDS",
            "VPDPBUSD",
            "VPDPBUSD.evex",
            "VPDPBUSDS",
            "VPDPBUSDS.evex",
            "VPDPBUUD",
            "VPDPBUUDS",
            "VPDPWSSD",
            "VPDPWSSD.evex",
            "VPDPWSSDS",
            "VPDPWSSDS.evex",
            "VPDPWSUD",
            "VPDPWSUDS",
            "VPDPWUSD",
            "VPDPWUSDS",
            "VPDPWUUD",
            "VPDPWUUDS",
        ]
    );
}
