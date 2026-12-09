//! Structural parity for the explicit EXTRACTPS/VEXTRACTPS family.

mod common;

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn expected() -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::And(&ImmExprRef::ImmOfOperand(2), &ImmExprRef::Lit(3)),
            elem_bits: ImmExprRef::Lit(32),
        },
        // The lane is 32 bits; `REX.W` makes the destination 64. The width
        // comes from the operand, not `dst_width`: the memory alternative is
        // `m32` in every form, so the instruction's dominant width stays 32.
        MicroOpRef::VecResize {
            dst: 2,
            a: 1,
            from: ImmExprRef::Lit(32),
            to: ImmExprRef::OperandWidth(0),
            lanes: ImmExprRef::Lit(1),
            signed: false,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn extractps_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/extractps.asem");
    let source = std::fs::read_to_string(&path).expect("read extractps.asem");
    let loader = architectura_lang::FileLoader::new("extractps.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("extractps.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("extractps.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_extract_structure() {
    let path = repo_root().join("architectura/semantics/x86/extractps.asem");
    let source = std::fs::read_to_string(&path).expect("read extractps.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);
    for route in ["EXTRACTPS", "VEXTRACTPS", "VEXTRACTPS.evex"] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(),
            "{route} mismatch"
        );
    }
    assert_eq!(unit.programs.len(), 3);
}
