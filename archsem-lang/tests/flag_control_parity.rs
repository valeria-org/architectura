//! Migration parity for the x86 flag-control family (CLC/STC/CMC/CLD/STD).
//!
//! The programs were hand-written in `archsem-x86/src/programs.rs` and are now
//! generated from `semantics/x86/flag_control.asem`. This test checks both that
//! the checked-in generated module is reproducible and that every route retains
//! the original slot/op structure, including the direct DF flag-register write.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpec, ImmExprRef::Lit, MicroOpRef, MicroOpRef::*, RegRef::Named};
use archsem_core::{BinOp, Flag, RegisterId, SemProgram};

const DF: RegisterId = RegisterId::flag(7, 0);

static CLC_EXPECTED: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(0),
            w: Lit(1),
        },
        WriteFlag {
            flag: Flag::Carry,
            src: 0,
        },
        Return(EffectSpec::FallThrough),
    ],
);

static STC_EXPECTED: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(1),
            w: Lit(1),
        },
        WriteFlag {
            flag: Flag::Carry,
            src: 0,
        },
        Return(EffectSpec::FallThrough),
    ],
);

static CMC_EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        ReadFlag {
            dst: 0,
            flag: Flag::Carry,
        },
        Const {
            dst: 1,
            val: Lit(1),
            w: Lit(1),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::Xor,
            a: 0,
            b: 1,
            w: Lit(1),
        },
        WriteFlag {
            flag: Flag::Carry,
            src: 2,
        },
        Return(EffectSpec::FallThrough),
    ],
);

static CLD_EXPECTED: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(0),
            w: Lit(1),
        },
        WriteReg {
            reg: Named(DF),
            src: 0,
            w: Lit(1),
        },
        Return(EffectSpec::FallThrough),
    ],
);

static STD_EXPECTED: SemProgram = SemProgram::new(
    1,
    &[
        Const {
            dst: 0,
            val: Lit(1),
            w: Lit(1),
        },
        WriteReg {
            reg: Named(DF),
            src: 0,
            w: Lit(1),
        },
        Return(EffectSpec::FallThrough),
    ],
);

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

#[test]
fn flag_control_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flag_control.asem"))
        .expect("read flag_control.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/flag_control_programs.rs"))
            .expect("read flag_control_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "flag_control.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "flag_control.asem",
            &root.join("semantics/x86/flag_control.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("flag_control.asem must compile:\n{}", diagnostics.render())
    });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in flag_control module differs from the Asem compiler output"
    );
}

#[test]
fn each_program_matches_the_hand_written_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flag_control.asem"))
        .expect("read flag_control.asem");
    let unit = archsem_lang::compile_with_loader(
        "flag_control.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "flag_control.asem",
            &root.join("semantics/x86/flag_control.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("flag_control.asem must compile:\n{}", diagnostics.render())
    });

    for (route, expected) in [
        ("CLC", &CLC_EXPECTED),
        ("STC", &STC_EXPECTED),
        ("CMC", &CMC_EXPECTED),
        ("CLD", &CLD_EXPECTED),
        ("STD", &STD_EXPECTED),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        let want = format!("{}", display_sem_program(expected));
        assert_eq!(
            got, want,
            "{route} is not byte-identical to its hand-written structure"
        );
    }

    assert_eq!(unit.programs.len(), 5);
}
