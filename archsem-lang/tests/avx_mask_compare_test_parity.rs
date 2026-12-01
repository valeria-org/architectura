//! Exact parity for the AVX-512 compare/test-to-mask family.
//!
//! The source mirrors the handwritten `vpcmp!` and `vptestm!` streams in
//! `archsem-x86/src/programs.rs`: source-width reads, lane extraction,
//! immediate-predicate specialization, one-bit mask accumulation, explicit
//! destination write-mask handling, and a final `WriteOp`.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::CmpOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(
        Box::leak(Box::new(ImmExprRef::OperandWidth(1))),
        Box::leak(Box::new(ImmExprRef::Lit(log2_lanes))),
    )
}

fn imm_bit(
    bit: u16,
    then: Vec<MicroOpRef<'static>>,
    els: Vec<MicroOpRef<'static>>,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::OperandImmBit { op: 3, bit },
        then: leak_ops(then),
        els: leak_ops(els),
    }
}

fn compare(dst: u16, op: CmpOp, a: u16, b: u16) -> MicroOpRef<'static> {
    MicroOpRef::Cmp { dst, op, a, b }
}

fn vpcmp_predicate(lt: CmpOp, le: CmpOp, ge: CmpOp, gt: CmpOp) -> MicroOpRef<'static> {
    let gt_or_true = imm_bit(
        0,
        vec![MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(1),
        }],
        vec![compare(5, gt, 3, 4)],
    );
    let ge_or_ne = imm_bit(
        0,
        vec![compare(5, ge, 3, 4)],
        vec![compare(5, CmpOp::Ne, 3, 4)],
    );
    let high = imm_bit(1, vec![gt_or_true], vec![ge_or_ne]);

    let false_or_le = imm_bit(
        0,
        vec![MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(1),
        }],
        vec![compare(5, le, 3, 4)],
    );
    let lt_or_eq = imm_bit(
        0,
        vec![compare(5, lt, 3, 4)],
        vec![compare(5, CmpOp::Eq, 3, 4)],
    );
    let low = imm_bit(1, vec![false_or_le], vec![lt_or_eq]);
    imm_bit(2, vec![high], vec![low])
}

fn expected_vpcmp(
    lt: CmpOp,
    le: CmpOp,
    ge: CmpOp,
    gt: CmpOp,
    elem_bits: i64,
    log2_lanes: i64,
) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        vpcmp_predicate(lt, le, ge, gt),
        MicroOpRef::Zext {
            dst: 6,
            a: 5,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: archsem_core::BinOp::Shl,
            a: 6,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: archsem_core::BinOp::Or,
            a: 2,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
    ]);
    // The D/Q forms take an EVEX embedded broadcast on their r/m source, so that
    // read is a `static if has_broadcast` pair. The B/W forms share the template
    // and simply never see EVEX.b set.
    let broadcast_body = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 12,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 12,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]);
    let plain_body = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(1),
    }]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::ReadWriteMask {
            dst: 9,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: archsem_core::BinOp::And,
            a: 2,
            b: 9,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(13, ops)))
}

fn expected_vptest(cmp: CmpOp, elem_bits: i64, log2_lanes: i64) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: archsem_core::BinOp::And,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: cmp,
            a: 5,
            b: 9,
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: archsem_core::BinOp::Shl,
            a: 7,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: archsem_core::BinOp::Or,
            a: 2,
            b: 10,
            w: ImmExprRef::Lit(64),
        },
    ]);
    // The D/Q forms take an EVEX embedded broadcast on their r/m source, so that
    // read is a `static if has_broadcast` pair. The B/W forms share the template
    // and simply never see EVEX.b set.
    let broadcast_body = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 12,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 12,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]);
    let plain_body = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(1),
    }]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 9,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::ReadWriteMask {
            dst: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: archsem_core::BinOp::And,
            a: 2,
            b: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(13, ops)))
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_mask_compare_test.asem"))
        .expect("read avx_mask_compare_test.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_mask_compare_test_programs.rs"),
    )
    .expect("read avx_mask_compare_test_programs.rs");
    let generated = archsem_lang::compile_to_rust("avx_mask_compare_test.asem", &source)
        .unwrap_or_else(|d| panic!("avx_mask_compare_test.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX mask compare/test module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_route_preserves_the_exact_mask_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_mask_compare_test.asem"))
        .expect("read avx_mask_compare_test.asem");
    let unit = archsem_lang::compile("avx_mask_compare_test.asem", &source).unwrap_or_else(|d| {
        panic!(
            "avx_mask_compare_test.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, cmp, elem_bits, log2_lanes) in [
        (
            "VPCMPB",
            (CmpOp::SLt, CmpOp::SLe, CmpOp::SGe, CmpOp::SGt),
            8,
            3,
        ),
        (
            "VPCMPW",
            (CmpOp::SLt, CmpOp::SLe, CmpOp::SGe, CmpOp::SGt),
            16,
            4,
        ),
        (
            "VPCMPD",
            (CmpOp::SLt, CmpOp::SLe, CmpOp::SGe, CmpOp::SGt),
            32,
            5,
        ),
        (
            "VPCMPQ",
            (CmpOp::SLt, CmpOp::SLe, CmpOp::SGe, CmpOp::SGt),
            64,
            6,
        ),
        (
            "VPCMPUB",
            (CmpOp::ULt, CmpOp::ULe, CmpOp::UGe, CmpOp::UGt),
            8,
            3,
        ),
        (
            "VPCMPUW",
            (CmpOp::ULt, CmpOp::ULe, CmpOp::UGe, CmpOp::UGt),
            16,
            4,
        ),
        (
            "VPCMPUD",
            (CmpOp::ULt, CmpOp::ULe, CmpOp::UGe, CmpOp::UGt),
            32,
            5,
        ),
        (
            "VPCMPUQ",
            (CmpOp::ULt, CmpOp::ULe, CmpOp::UGe, CmpOp::UGt),
            64,
            6,
        ),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 13, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 8, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_vpcmp(cmp.0, cmp.1, cmp.2, cmp.3, elem_bits, log2_lanes),
            "{route} differs from the exact vpcmp! stream"
        );
    }

    for (route, cmp, elem_bits, log2_lanes) in [
        ("VPTESTMB", CmpOp::Ne, 8, 3),
        ("VPTESTMW", CmpOp::Ne, 16, 4),
        ("VPTESTMD", CmpOp::Ne, 32, 5),
        ("VPTESTMQ", CmpOp::Ne, 64, 6),
        ("VPTESTNMB", CmpOp::Eq, 8, 3),
        ("VPTESTNMW", CmpOp::Eq, 16, 4),
        ("VPTESTNMD", CmpOp::Eq, 32, 5),
        ("VPTESTNMQ", CmpOp::Eq, 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 13, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 9, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_vptest(cmp, elem_bits, log2_lanes),
            "{route} differs from the exact vptestm! stream"
        );
    }

    assert_eq!(unit.programs.len(), 16);
}
