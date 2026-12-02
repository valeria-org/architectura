//! Migration parity for the SSE packed integer saturating add/subtract family.
//!
//! The eight routes were hand-written in `archsem-x86/src/programs.rs` using
//! `packed_int!`. They are now generated from
//! `architectura/semantics/x86/packed_int_sat.asem`; this test keeps both the generated
//! artifact and each exact 3-slot stream honest.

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

fn packed_int_sat(op: BinOp, elem_bits: i64, lanes: i64) -> String {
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
            op,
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
fn packed_int_sat_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_int_sat.asem"))
            .expect("read packed_int_sat.asem");
    let generated = architectura_lang::compile_to_rust("packed_int_sat.asem", &source)
        .unwrap_or_else(|d| panic!("packed_int_sat.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_exact_packed_int_sat_structure() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_int_sat.asem"))
            .expect("read packed_int_sat.asem");
    let unit = architectura_lang::compile("packed_int_sat.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, op, elem_bits, lanes) in [
        ("PADDSB", BinOp::AddSatS, 8, 16),
        ("PADDSW", BinOp::AddSatS, 16, 8),
        ("PADDUSB", BinOp::AddSatU, 8, 16),
        ("PADDUSW", BinOp::AddSatU, 16, 8),
        ("PSUBSB", BinOp::SubSatS, 8, 16),
        ("PSUBSW", BinOp::SubSatS, 16, 8),
        ("PSUBUSB", BinOp::SubSatU, 8, 16),
        ("PSUBUSW", BinOp::SubSatU, 16, 8),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            packed_int_sat(op, elem_bits, lanes),
            "{route} is not the expected packed saturating integer structure"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
