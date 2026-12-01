//! Exact parity for the explicit masked-memory x86 family.
//!
//! The expected streams mirror `maskmov_implicit_rdi!`, `vmaskmov_load!`, and
//! `vmaskmov_store!` in `archsem-x86/src/programs.rs`, including the
//! memory-vs-register `StaticIf` dispatch and every lane-level slot.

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
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::SLt,
            a: 5,
            b: 3,
        },
        // The per-byte address arithmetic is at the *address size*, not a fixed
        // 64 bits: MASKMOVDQU addresses through DI/EDI/RDI. The
        // hand-written macro this stream was ported from hardcoded `lit(64)`,
        // which stepped and wrapped at the wrong width under a 16- or 32-bit
        // address size; `vmaskmov` in the same file always used `AddrWidth`.
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lane,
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
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lit(lanes),
            body: &body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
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
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: CmpOp::SLt,
            a: 4,
            b: 3,
        },
        MicroOpRef::Const {
            dst: 6,
            val: lane_offset(bytes),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::Add,
            a: 0,
            b: 6,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::LoadCond {
            dst: 8,
            addr: 7,
            cond: 5,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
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
        MicroOpRef::Const {
            dst: 2,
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
        MicroOpRef::WriteOp { op: 0, src: 2 },
    ];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: &store,
            els: &load,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
}

#[test]
fn masked_memory_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/masked_memory.asem"))
        .expect("read masked_memory.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/masked_memory_programs.rs"))
            .expect("read masked_memory_programs.rs");

    let generated = archsem_lang::compile_to_rust("masked_memory.asem", &source)
        .unwrap_or_else(|d| panic!("masked_memory.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated masked_memory module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_matches_the_exact_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/masked_memory.asem"))
        .expect("read masked_memory.asem");
    let unit = archsem_lang::compile("masked_memory.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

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
