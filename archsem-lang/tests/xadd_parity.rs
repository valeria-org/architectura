//! Migration parity for the x86 XADD family.
//!
//! XADD is generated from `semantics/x86/xadd.asem`; this test keeps the
//! checked-in module and its exact three-slot micro-op stream aligned with the
//! address-safe memory writes and same-register alias ordering.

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

fn xadd() -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: archsem_core::BinOp::Add,
            a: 0,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlags {
            kind: archsem_core::ArithKind::Add,
            result: 2,
            a: 0,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: &[
                MicroOpRef::WriteOp { op: 0, src: 2 },
                MicroOpRef::WriteOp { op: 1, src: 0 },
            ],
            els: &[
                MicroOpRef::WriteOp { op: 1, src: 0 },
                MicroOpRef::WriteOp { op: 0, src: 2 },
            ],
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn xadd_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/xadd.asem")).expect("read xadd.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/xadd_programs.rs"))
            .expect("read xadd_programs.rs");

    let generated = archsem_lang::compile_to_rust("xadd.asem", &source)
        .unwrap_or_else(|d| panic!("xadd.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "xadd generated module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn xadd_program_is_the_exact_three_slot_structure() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/xadd.asem")).expect("read xadd.asem");
    let unit = archsem_lang::compile("xadd.asem", &source)
        .unwrap_or_else(|d| panic!("xadd.asem must compile:\n{}", d.render()));
    let program = unit
        .programs
        .iter()
        .find(|p| p.route == "XADD")
        .expect("XADD route is present");

    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        xadd(),
        "XADD must preserve n_slots=3, flag inputs, and write order"
    );
    assert_eq!(unit.programs.len(), 1);
}
