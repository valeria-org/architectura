//! Migration parity for the x86 LEAVE micro-op program.
//!
//! LEAVE is generated from `semantics/x86/leave.asem`; these gates keep the
//! checked-in Rust module and its exact hand-written predecessor structure in
//! sync.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef};
use archsem_core::{BinOp, RegisterId};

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

fn rbp() -> RegisterId {
    RegisterId::physical(5, 0)
}

fn rsp() -> RegisterId {
    RegisterId::physical(4, 0)
}

/// The frame pointer copied into the stack pointer, and the stack-pointer
/// arithmetic, are at the stack width; the popped slot, the frame-pointer write
/// and the pointer delta are the operand size. In long mode both are 64 bits,
/// which is the handwritten predecessor's stream.
fn expected_leave() -> String {
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(rbp()),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::WriteReg {
            reg: RegRef::Named(rsp()),
            src: 0,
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
    let source =
        std::fs::read_to_string(root.join("semantics/x86/leave.asem")).expect("read leave.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/leave_programs.rs"))
            .expect("read leave_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "leave.asem",
        &source,
        &archsem_lang::FileLoader::new("leave.asem", &root.join("semantics/x86/leave.asem")),
    )
    .unwrap_or_else(|d| panic!("leave.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    assert_eq!(
        generated_body, checked_body,
        "checked-in LEAVE module diverges"
    );
}

#[test]
fn leave_is_the_exact_four_slot_program() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/leave.asem")).unwrap();
    let unit = archsem_lang::compile_with_loader(
        "leave.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("leave.asem", &root.join("semantics/x86/leave.asem")),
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
