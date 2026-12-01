//! Structural parity for the AVX packed integer multiply-low family.
//!
//! The routes reproduce the three-slot `avx_vecbinop!(Bin::Mul, ...)` shape
//! from `archsem-x86/src/programs.rs`: a full-width first-source read, a
//! `HasBroadcast` branch that reads one scalar element and splats it into the
//! second-source slot (or reads the full vector), a per-lane multiply, masked
//! writeback, and fallthrough.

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
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn expected_avx_mul(elem_bits: i64, log2_lanes: i64) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let ops = [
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
        MicroOpRef::VecBinOp {
            dst: 2,
            op: BinOp::Mul,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn avx_mul_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_mul.asem"))
        .expect("read avx_mul.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_mul_programs.rs"))
            .expect("read avx_mul_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_mul.asem", &source)
        .unwrap_or_else(|d| panic!("avx_mul.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_mul module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_three_slot_masked_vec_mul_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_mul.asem"))
        .expect("read avx_mul.asem");
    let unit = archsem_lang::compile("avx_mul.asem", &source)
        .unwrap_or_else(|d| panic!("avx_mul.asem must compile and verify:\n{}", d.render()));

    for (route, elem_bits, log2_lanes) in
        [("VPMULLW", 16, 4), ("VPMULLD", 32, 5), ("VPMULLQ", 64, 6)]
    {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_avx_mul(elem_bits, log2_lanes),
            "{route} is not the expected AVX multiply-low stream"
        );
    }
    assert_eq!(unit.programs.len(), 3);
}
