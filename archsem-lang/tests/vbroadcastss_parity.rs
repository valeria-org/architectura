//! Exact parity for the scalar-to-vector VBROADCASTSS family.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

fn expected() -> String {
    use MicroOpRef::*;
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5));
    let masked = [WriteMasked {
        op: 0,
        src: 1,
        elem_bits: ImmExprRef::Lit(32),
        lanes,
    }];
    let unmasked = [WriteOp { op: 0, src: 1 }];
    let ops = [
        ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(32),
        },
        VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: ImmExprRef::Lit(32),
            lanes,
        },
        StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &unmasked,
        },
        Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn vbroadcastss_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vbroadcastss.asem"))
        .expect("read vbroadcastss.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/vbroadcastss_programs.rs"))
            .expect("read vbroadcastss_programs.rs");
    let generated =
        archsem_lang::compile_to_rust("vbroadcastss.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("vbroadcastss.asem must compile:\n{}", diagnostics.render())
        });
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn vbroadcastss_matches_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vbroadcastss.asem"))
        .expect("read vbroadcastss.asem");
    let unit = archsem_lang::compile("vbroadcastss.asem", &source).unwrap_or_else(|diagnostics| {
        panic!("vbroadcastss.asem must compile:\n{}", diagnostics.render())
    });
    assert_eq!(unit.programs.len(), 1);
    assert_eq!(
        format!(
            "{}",
            display_sem_program(&unit.programs[0].program.as_program())
        ),
        expected()
    );
}
