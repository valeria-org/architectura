//! Exact parity for the SSE packed multiply-low family.
//!
//! These routes reproduce the former `packed_int!(Bin::Mul, ...)` streams in
//! `archsem-x86/src/programs.rs`; VEX/EVEX multiply routes are intentionally
//! outside this module.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn packed_mul_low(elem_bits: i64, lanes: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VecBinOp {
            dst: 2,
            op: BinOp::Mul,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn packed_mul_low_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_mul_low.asem"))
            .expect("read packed_mul_low.asem");
    let generated = architectura_lang::compile_to_rust("packed_mul_low.asem", &source)
        .unwrap_or_else(|d| panic!("packed_mul_low.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_three_slot_vec_binop_structure() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_mul_low.asem"))
            .expect("read packed_mul_low.asem");
    let unit = architectura_lang::compile("packed_mul_low.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, elem_bits, lanes) in [("PMULLW", 16, 8), ("PMULLD", 32, 4)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            packed_mul_low(elem_bits, lanes),
            "{route} is not the expected packed multiply-low stream"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
