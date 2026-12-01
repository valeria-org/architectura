//! Migration parity for the fixed-width sign-extension family (CWD/CDQ/CQO,
//! CBW/CWDE/CDQE).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` using the
//! `sign_extend_rdx_fixed!` and `sign_extend_acc_fixed!` macros. They are now
//! generated from `semantics/x86/sign_extend.asem`; this test keeps the checked-
//! in Rust output and every route's micro-op structure tied to that ground
//! truth.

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

fn rax() -> RegisterId {
    RegisterId::physical(0, 0)
}

fn rdx() -> RegisterId {
    RegisterId::physical(2, 0)
}

/// The exact `RDX = RAX >>s (w - 1)` program from `sign_extend_rdx_fixed!`.
fn rdx_fixed(width: i64, amount: i64) -> String {
    let width = ImmExprRef::Lit(width);
    let amount = ImmExprRef::Lit(amount);
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(rax()),
            w: width,
        },
        MicroOpRef::Const {
            dst: 1,
            val: amount,
            w: width,
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::AShr,
            a: 0,
            b: 1,
            w: width,
        },
        MicroOpRef::WriteReg {
            reg: RegRef::Named(rdx()),
            src: 2,
            w: width,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

/// The exact `RAX = sext(RAX@src)` program from `sign_extend_acc_fixed!`.
fn acc_fixed(src: i64, dst: i64) -> String {
    let src = ImmExprRef::Lit(src);
    let dst = ImmExprRef::Lit(dst);
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(rax()),
            w: src,
        },
        MicroOpRef::Sext {
            dst: 1,
            a: 0,
            w: dst,
        },
        MicroOpRef::WriteReg {
            reg: RegRef::Named(rax()),
            src: 1,
            w: dst,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn sign_extend_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/sign_extend.asem"))
        .expect("read sign_extend.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/sign_extend_programs.rs"))
            .expect("read sign_extend_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "sign_extend.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "sign_extend.asem",
            &root.join("semantics/x86/sign_extend.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("sign_extend.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "sign_extend module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "sign_extend module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_fixed_width_hand_written_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/sign_extend.asem"))
        .expect("read sign_extend.asem");
    let unit = archsem_lang::compile_with_loader(
        "sign_extend.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "sign_extend.asem",
            &root.join("semantics/x86/sign_extend.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, want) in [
        ("CWD", rdx_fixed(16, 15)),
        ("CDQ", rdx_fixed(32, 31)),
        ("CQO", rdx_fixed(64, 63)),
        ("CBW", acc_fixed(8, 16)),
        ("CWDE", acc_fixed(16, 32)),
        ("CDQE", acc_fixed(32, 64)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got, want,
            "{route} is not the expected fixed-width structure"
        );
    }
    assert_eq!(unit.programs.len(), 6);
}
