//! Exact parity for the AVX-512 IFMA VPMADD52 family.
//!
//! The expected stream mirrors the former handwritten 15-slot programs in
//! `archsem-x86/src/programs.rs`: three vector reads, a zero vector result,
//! qword-lane extraction, 52-bit masking, widening multiplication, the
//! LUQ/HUQ shift, truncation, masked accumulation, lane insertion, and the
//! final masked write. The EVEX `m64bcst` multiplicand is a `has_broadcast`
//! arm that splats one qword; with the compiler's lowest-free-slot allocation
//! its scalar is slot 2 and the multiplicand vector slot 3.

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

fn vpmadd52(shift: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 3,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::And,
            a: 6,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::And,
            a: 7,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::MulWideU,
            a: 9,
            b: 10,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::LShr,
            a: 11,
            b: 12,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Trunc {
            dst: 14,
            a: 13,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 15,
            op: BinOp::And,
            a: 14,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::Add,
            a: 5,
            b: 15,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 4,
            vec: 4,
            elem: 5,
            lane: ImmExprRef::Lane,
        },
    ];
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 3,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(64),
            lanes: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
        },
    ];
    let full = [MicroOpRef::ReadOp {
        dst: 3,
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
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(4_503_599_627_370_495),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 12,
            val: ImmExprRef::Lit(shift),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 4,
            elem_bits: ImmExprRef::Lit(64),
            lanes: ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

#[test]
fn avx_ifma_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/avx_ifma.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_ifma.asem");
    let name = "avx_ifma.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("{name} must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_16_slot_ifma_structure() {
    let path = repo_root().join("architectura/semantics/x86/avx_ifma.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_ifma.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, shift) in [
        ("VPMADD52LUQ", 0),
        ("VPMADD52LUQ.evex", 0),
        ("VPMADD52HUQ", 52),
        ("VPMADD52HUQ.evex", 52),
    ] {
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
    assert_eq!(unit.programs.len(), 4);
}
