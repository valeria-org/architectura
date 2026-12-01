//! Migration parity for the BMI2 flagless shift family (RORX/SARX/SHRX/SHLX).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `bmi2_shift!` macro). They are now generated from
//! `semantics/x86/bmi2_shift.asem` and the hand-written versions were deleted;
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

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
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
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/bmi2_shift.asem"))
        .expect("read bmi2_shift.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/bmi2_shift_programs.rs"))
            .expect("read bmi2_shift_programs.rs");

    let generated = archsem_lang::compile_to_rust("bmi2_shift.asem", &source)
        .unwrap_or_else(|d| panic!("bmi2_shift.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "bmi2 module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!("bmi2 module length differs; regenerate with archsemc build --emit rust --write");
    }
}

#[test]
fn each_program_is_the_masked_shift_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/bmi2_shift.asem")).unwrap();
    // Compiling already ran the canonical verifier (SemProgramBuilder::finish).
    let unit = archsem_lang::compile("bmi2_shift.asem", &source)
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
    assert_eq!(unit.programs.len(), 4);
}
