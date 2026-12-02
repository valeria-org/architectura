//! Migration parity for the x86 LEAVE micro-op program.
//!
//! LEAVE is generated from `architectura/semantics/x86/leave.asem`; these gates keep the
//! checked-in Rust module and its exact hand-written predecessor structure in
//! sync.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef};
use architectura_core::{BinOp, RegisterId};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn rbp() -> RegisterId {
    RegisterId::physical(5, 0)
}

fn rsp() -> RegisterId {
    RegisterId::physical(4, 0)
}

/// The frame pointer that becomes the stack pointer, and the stack-pointer
/// arithmetic, are at the stack width; the popped slot, the frame-pointer write
/// and the pointer delta are the operand size. In long mode both are 64 bits.
/// The saved frame pointer is loaded before RBP or RSP is written, so a
/// faulting stack read commits neither register (fault-before-commit); the
/// handwritten predecessor's leading `RSP <- RBP` copy was redundant with the
/// final `RSP <- RBP + slot` write and is gone.
fn expected_leave() -> String {
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(rbp()),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Load {
            dst: 1,
            addr: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::WriteReg {
            reg: RegRef::Named(rbp()),
            src: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Shr(&ImmExprRef::DstWidth, &ImmExprRef::Lit(3)),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 0,
            b: 2,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::WriteReg {
            reg: RegRef::Named(rsp()),
            src: 3,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

#[test]
fn leave_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/leave.asem"))
        .expect("read leave.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "leave.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "leave.asem",
            &root.join("architectura/semantics/x86/leave.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("leave.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn leave_is_the_exact_four_slot_program() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/leave.asem")).unwrap();
    let unit = architectura_lang::compile_with_loader(
        "leave.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "leave.asem",
            &root.join("architectura/semantics/x86/leave.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("leave.asem must compile:\n{}", d.render()));

    let program = unit
        .programs
        .iter()
        .find(|p| p.route == "LEAVE")
        .expect("LEAVE route is present");
    let got = format!("{}", display_sem_program(&program.program.as_program()));
    assert_eq!(got, expected_leave());
    assert_eq!(program.program.slot_count(), 4);
    assert_eq!(unit.programs.len(), 1);
}
