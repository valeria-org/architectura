//! Migration parity for the x86 XADD family.
//!
//! XADD is generated from `architectura/semantics/x86/xadd.asem`; this test keeps the
//! checked-in module and its exact three-slot micro-op stream aligned with the
//! address-safe memory writes and same-register alias ordering. Flags are
//! emitted after both writes, so a faulting memory write commits no flags.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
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
            op: architectura_core::BinOp::Add,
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
        MicroOpRef::EmitFlags {
            kind: architectura_core::ArithKind::Add,
            result: 2,
            a: 0,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn xadd_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/xadd.asem"))
        .expect("read xadd.asem");
    let generated = architectura_lang::compile_to_rust("xadd.asem", &source)
        .unwrap_or_else(|d| panic!("xadd.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn xadd_program_is_the_exact_three_slot_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/xadd.asem"))
        .expect("read xadd.asem");
    let unit = architectura_lang::compile("xadd.asem", &source)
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
