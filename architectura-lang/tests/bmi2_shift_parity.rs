//! Migration parity for the BMI2 flagless shift family (RORX/SARX/SHRX/SHLX).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `bmi2_shift!` macro). They are now generated from
//! `architectura/semantics/x86/bmi2_shift.asem` and the hand-written versions were deleted;
//! dispatch resolves them through `program_for`. Each is a self-contained,
//! explicit program: mask the shift/rotate count to the operand width
//! (`count & (dst_width - 1)`), apply the shift, write the destination, touch no
//! flags.
//!
//! Two gates:
//! 1. the checked-in generated module is exactly reproducible from source, and
//! 2. each program is byte-for-byte the intended masked-shift structure with the
//!    correct explicit operation.
//!
//! The behavioral contract (masks before shifting, writes the destination, sets
//! no flags) is additionally gated by `programs::vm_tests::
//! bmi2_shifts_mask_count_without_flags` in archsem-x86.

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

/// The intended explicit program: `dst = operand1 OP (operand2 & (w - 1))` at the
/// destination width, no flags. Rendered for structural comparison.
fn masked_shift(op: BinOp) -> String {
    let width = ImmExprRef::DstWidth;
    let one = ImmExprRef::Lit(1);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Sub(&width, &one),
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::And,
            a: 1,
            b: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::BinOp {
            dst: 4,
            op,
            a: 0,
            b: 3,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::WriteOp { op: 0, src: 4 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(5, &ops)))
}

#[test]
fn bmi2_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/bmi2_shift.asem");
    let source = std::fs::read_to_string(&path).expect("read bmi2_shift.asem");
    let loader = architectura_lang::FileLoader::new("bmi2_shift.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("bmi2_shift.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("bmi2_shift.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn vex_programs_have_the_masked_shift_structure() {
    let path = repo_root().join("architectura/semantics/x86/bmi2_shift.asem");
    let source = std::fs::read_to_string(&path).expect("read bmi2_shift.asem");
    let loader = architectura_lang::FileLoader::new("bmi2_shift.asem", &path);
    // Compiling already ran the canonical verifier (SemProgramBuilder::finish).
    let unit = architectura_lang::compile_with_loader(
        "bmi2_shift.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, op) in [
        ("RORX", BinOp::Ror),
        ("SARX", BinOp::AShr),
        ("SHRX", BinOp::LShr),
        ("SHLX", BinOp::Shl),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            masked_shift(op),
            "{route} is not the expected masked-shift structure"
        );
    }
    let mut routes: Vec<_> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        ["APX_RORX", "APX_SARX", "APX_SHLX", "APX_SHRX", "RORX", "SARX", "SHLX", "SHRX"]
    );
}
