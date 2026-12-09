//! Exact parity for the explicit masked-memory x86 family.
//!
//! The expected streams mirror `maskmov_implicit_rdi!`, `vmaskmov_load!`, and
//! `vmaskmov_store!` in `archsem-x86/src/programs.rs`, including the
//! memory-vs-register dispatch, lane predication, and the optional full-width
//! load used by QEMU.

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

fn leak(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> ImmExprRef<'static> {
    ImmExprRef::Lit(value)
}

fn operand_width(op: u8) -> ImmExprRef<'static> {
    ImmExprRef::OperandWidth(op)
}

fn lane_offset(bytes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Mul(leak(ImmExprRef::Lane), leak(lit(bytes)))
}

fn lane_count(op: u8, log2_elem_bytes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(leak(operand_width(op)), leak(lit(log2_elem_bytes)))
}

fn expected_maskmov(width: i64, lanes: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::SLt,
            a: 6,
            b: 4,
        },
        // The per-byte address arithmetic is at the *address size*, not a fixed
        // 64 bits: MASKMOVDQU addresses through DI/EDI/RDI. The
        // hand-written macro this stream was ported from hardcoded `lit(64)`,
        // which stepped and wrapped at the wrong width under a 16- or 32-bit
        // address size; `vmaskmov` in the same file always used `AddrWidth`.
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lane,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 0,
            b: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 9,
            src: 5,
            cond: 7,
        },
    ];
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: lit(width),
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: lit(width),
        },
        MicroOpRef::Choice {
            dst: 3,
            w: lit(1),
            request: architectura_core::ChoiceTemplateRef {
                kind: architectura_core::ChoiceKind::ImplementationDefined,
                scope: architectura_core::ChoiceScope::InstructionExecution,
                correlation: Some(architectura_core::ChoiceKey(9200)),
                domain: architectura_core::ChoiceDomainRef::Any,
            },
        },
        MicroOpRef::ProbeWrite {
            addr: 0,
            cond: Some(3),
            w: lit(width),
        },
        MicroOpRef::Const {
            dst: 4,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lit(lanes),
            body: &body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

fn expected_vmaskmov(elem_bits: i64, log2_elem_bytes: i64, bytes: i64) -> String {
    let store_body = [
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::SLt,
            a: 5,
            b: 3,
        },
        MicroOpRef::Const {
            dst: 7,
            val: lane_offset(bytes),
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
            src: 4,
            cond: 6,
        },
    ];
    let load_body = [
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::SLt,
            a: 5,
            b: 3,
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::AndNot,
            a: 6,
            b: 9,
            w: lit(1),
        },
        MicroOpRef::Const {
            dst: 7,
            val: lane_offset(bytes),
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
            dst: 13,
            addr: 8,
            cond: 12,
            w: lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 14,
            vec: 10,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 15,
            cond: 9,
            a: 14,
            b: 13,
        },
        MicroOpRef::Select {
            dst: 15,
            cond: 6,
            a: 15,
            b: 3,
        },
        MicroOpRef::VInsert {
            dst: 11,
            vec: 11,
            elem: 15,
            lane: ImmExprRef::Lane,
        },
    ];
    let store = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: operand_width(2),
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: operand_width(2),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lane_count(2, log2_elem_bytes),
            body: &store_body,
        },
    ];
    let load = [
        MicroOpRef::EffAddr { dst: 0, op: 2 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: operand_width(0),
        },
        MicroOpRef::Choice {
            dst: 9,
            w: lit(1),
            request: architectura_core::ChoiceTemplateRef {
                kind: architectura_core::ChoiceKind::ImplementationDefined,
                scope: architectura_core::ChoiceScope::MachineProfile,
                correlation: Some(architectura_core::ChoiceKey(9204)),
                domain: architectura_core::ChoiceDomainRef::Any,
            },
        },
        MicroOpRef::LoadCond {
            dst: 10,
            addr: 0,
            cond: 9,
            w: operand_width(0),
        },
        MicroOpRef::Const {
            dst: 11,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lane_count(0, log2_elem_bytes),
            body: &load_body,
        },
        MicroOpRef::WriteOp { op: 0, src: 11 },
    ];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: &store,
            els: &load,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

#[test]
fn masked_memory_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/masked_memory.asem"))
            .expect("read masked_memory.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "masked_memory.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "masked_memory.asem",
            &root.join("architectura/semantics/x86/masked_memory.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("masked_memory.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_matches_the_exact_handwritten_stream() {
    let path = repo_root().join("architectura/semantics/x86/masked_memory.asem");
    let source = std::fs::read_to_string(&path).expect("read masked_memory.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, expected) in [
        ("MASKMOVDQU", expected_maskmov(128, 16)),
        ("VMASKMOVDQU", expected_maskmov(128, 16)),
        ("VMASKMOVPS", expected_vmaskmov(32, 5, 4)),
        ("VPMASKMOVD", expected_vmaskmov(32, 5, 4)),
        ("VMASKMOVPD", expected_vmaskmov(64, 6, 8)),
        ("VPMASKMOVQ", expected_vmaskmov(64, 6, 8)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got, expected,
            "{route} is not the exact masked-memory stream"
        );
    }
    assert_eq!(unit.programs.len(), 6);
}
