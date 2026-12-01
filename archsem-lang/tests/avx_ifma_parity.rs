//! Exact parity for the AVX-512 IFMA VPMADD52 family.
//!
//! The expected stream mirrors the former handwritten 15-slot programs in
//! `archsem-x86/src/programs.rs`: three vector reads, a zero vector result,
//! qword-lane extraction, 52-bit masking, widening multiplication, the
//! LUQ/HUQ shift, truncation, masked accumulation, lane insertion, and the
//! final masked write. The EVEX `m64bcst` multiplicand is a `has_broadcast`
//! arm that splats one qword through the added slot 15.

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
        .find("//! ")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn vpmadd52(shift: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::And,
            a: 5,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::And,
            a: 6,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::MulWideU,
            a: 8,
            b: 9,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::LShr,
            a: 10,
            b: 11,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Trunc {
            dst: 13,
            a: 12,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 14,
            op: BinOp::And,
            a: 13,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::Add,
            a: 4,
            b: 14,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ];
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 15,
            op: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 15,
            elem_bits: ImmExprRef::Lit(64),
            lanes: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
        },
    ];
    let full = [MicroOpRef::ReadOp {
        dst: 2,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let ops = [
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
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast,
            els: &full,
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(4_503_599_627_370_495),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 11,
            val: ImmExprRef::Lit(shift),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(64),
            lanes: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

#[test]
fn avx_ifma_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_ifma.asem"))
        .expect("read avx_ifma.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_ifma_programs.rs"))
            .expect("read avx_ifma_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_ifma.asem", &source)
        .unwrap_or_else(|d| panic!("avx_ifma.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX-512 IFMA module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_16_slot_ifma_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_ifma.asem"))
        .expect("read avx_ifma.asem");
    let unit = archsem_lang::compile("avx_ifma.asem", &source)
        .unwrap_or_else(|d| panic!("avx_ifma.asem must compile and verify:\n{}", d.render()));

    for (route, shift) in [("VPMADD52LUQ", 0), ("VPMADD52HUQ", 52)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            program.program.slot_count(),
            16,
            "{route} slot count changed"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            vpmadd52(shift),
            "{route} is not the expected exact IFMA stream"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
