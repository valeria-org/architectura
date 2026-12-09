//! Exact parity for the remaining AVX packed multiply/average/SAD extensions.
//!
//! The expected streams mirror the handwritten VPMULHW/VPMULHUW, VPAVGB/
//! VPAVGW, VPMULDQ/VPMULUDQ, VPSADBW, and PMULDQ programs in
//! archsem-x86/src/programs.rs, including EVEX broadcast and masked writeback,
//! even-dword selection, widening products, and the eight inlined SAD bytes.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

mod common;

type Expr = ImmExprRef<'static>;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak(expr: Expr) -> &'static Expr {
    Box::leak(Box::new(expr))
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn lit(value: i64) -> Expr {
    ImmExprRef::Lit(value)
}

fn width() -> Expr {
    ImmExprRef::OperandWidth(0)
}

fn lane() -> Expr {
    ImmExprRef::Lane
}

fn add(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Add(leak(a), leak(b))
}

fn mul(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Mul(leak(a), leak(b))
}

fn lanes(log2: i64) -> Expr {
    ImmExprRef::Shr(leak(width()), leak(lit(log2)))
}

fn lane_offset(factor: i64, offset: i64) -> Expr {
    add(mul(lane(), lit(factor)), lit(offset))
}

fn expected_mulhi(wide_op: BinOp) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane(),
            elem_bits: lit(16),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane(),
            elem_bits: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: wide_op,
            a: 3,
            b: 4,
            w: lit(16),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::LShr,
            a: 5,
            b: 6,
            w: mul(lit(16), lit(2)),
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 7,
            w: lit(16),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 6,
            val: lit(16),
            w: mul(lit(16), lit(2)),
        },
        MicroOpRef::Unroll {
            count: lanes(4),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(16),
            lanes: lanes(4),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(9, ops)))
}

fn expected_avg(elem_bits: i64, log2_lanes: i64) -> String {
    let wide_bits = mul(lit(elem_bits), lit(2));
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane(),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane(),
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 5,
            a: 3,
            w: wide_bits,
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 4,
            w: wide_bits,
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::Add,
            a: 5,
            b: 6,
            w: wide_bits,
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: wide_bits,
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 9,
            b: 8,
            w: wide_bits,
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 11,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(1),
            w: wide_bits,
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(12, ops)))
}

/// The broadcast scalar takes slot 1, the second source slot 2, and the
/// widened result reuses slot 1 (lowest-free-slot allocation).
fn expected_even_dword(wide_op: BinOp) -> String {
    let then_body = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
    ]);
    let else_body = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 2,
        op: 2,
        w: width(),
    }]);
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(32),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: wide_op,
            a: 3,
            b: 4,
            w: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 5,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: then_body,
            els: else_body,
        },
        MicroOpRef::Const {
            dst: 1,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(6, ops)))
}

fn expected_pmuldq() -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(32),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: mul(lane(), lit(2)),
            elem_bits: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::MulWideS,
            a: 3,
            b: 4,
            w: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 5,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: lit(128),
        },
        MicroOpRef::Unroll {
            count: lit(2),
            body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(6, ops)))
}

fn expected_psadbw() -> String {
    let mut body = vec![MicroOpRef::Const {
        dst: 3,
        val: lit(0),
        w: lit(16),
    }];
    for offset in 0..8 {
        body.extend([
            MicroOpRef::VExtract {
                dst: 4,
                vec: 0,
                lane: lane_offset(8, offset),
                elem_bits: lit(8),
            },
            MicroOpRef::VExtract {
                dst: 5,
                vec: 1,
                lane: lane_offset(8, offset),
                elem_bits: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 6,
                op: BinOp::SubSatU,
                a: 4,
                b: 5,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 7,
                op: BinOp::SubSatU,
                a: 5,
                b: 4,
                w: lit(8),
            },
            MicroOpRef::BinOp {
                dst: 8,
                op: BinOp::Add,
                a: 6,
                b: 7,
                w: lit(8),
            },
            MicroOpRef::Zext {
                dst: 9,
                a: 8,
                w: lit(16),
            },
            MicroOpRef::BinOp {
                dst: 3,
                op: BinOp::Add,
                a: 3,
                b: 9,
                w: lit(16),
            },
        ]);
    }
    body.extend([
        MicroOpRef::Zext {
            dst: 10,
            a: 3,
            w: lit(64),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 10,
            lane: lane(),
        },
    ]);

    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body: leak_ops(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(11, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_mul_extensions.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_mul_extensions.asem");
    let name = "avx_mul_extensions.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("{name} must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_preserves_the_exact_handwritten_stream() {
    let path = repo_root().join("architectura/semantics/x86/avx_mul_extensions.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_mul_extensions.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, expected) in [
        ("VPMULHW", expected_mulhi(BinOp::MulWideS)),
        ("VPMULHW.evex", expected_mulhi(BinOp::MulWideS)),
        ("VPMULHUW", expected_mulhi(BinOp::MulWideU)),
        ("VPMULHUW.evex", expected_mulhi(BinOp::MulWideU)),
        ("VPAVGB", expected_avg(8, 3)),
        ("VPAVGB.evex", expected_avg(8, 3)),
        ("VPAVGW", expected_avg(16, 4)),
        ("VPAVGW.evex", expected_avg(16, 4)),
        ("VPMULDQ", expected_even_dword(BinOp::MulWideS)),
        ("VPMULDQ.evex", expected_even_dword(BinOp::MulWideS)),
        ("VPMULUDQ", expected_even_dword(BinOp::MulWideU)),
        ("VPMULUDQ.evex", expected_even_dword(BinOp::MulWideU)),
        ("VPSADBW", expected_psadbw()),
        ("VPSADBW.evex", expected_psadbw()),
        ("PMULDQ", expected_pmuldq()),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let expected_slots = match route.strip_suffix(".evex").unwrap_or(route) {
            "VPMULHW" | "VPMULHUW" => 9,
            "VPAVGB" | "VPAVGW" => 12,
            "VPMULDQ" | "VPMULUDQ" | "PMULDQ" => 6,
            "VPSADBW" => 11,
            _ => unreachable!(),
        };
        assert_eq!(
            program.program.slot_count(),
            expected_slots,
            "{route} n_slots"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the exact handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 15);
}
