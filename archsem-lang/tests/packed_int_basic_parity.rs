//! Migration parity for the SSE packed integer add/subtract family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `packed_int!` macro). They are now generated from
//! `semantics/x86/packed_int_basic.asem`; dispatch integration and removal of
//! the hand-written definitions are performed by the main migration agent.
//!
//! Two gates:
//!  1. the checked-in generated module is exactly reproducible from source, and
//!  2. each program is byte-for-byte the intended explicit VecBinOp structure.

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

/// The intended explicit program: `dst = operand0 OP operand1` over packed
/// lanes in a 128-bit XMM register.
fn packed_int(op: BinOp, elem_bits: i64, lanes: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VecBinOp {
            dst: 2,
            op,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn packed_int_basic_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_int_basic.asem"))
        .expect("read packed_int_basic.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/packed_int_basic_programs.rs"),
    )
    .expect("read packed_int_basic_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_int_basic.asem", &source)
        .unwrap_or_else(|d| panic!("packed_int_basic.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "packed_int_basic module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "packed_int_basic module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_packed_int_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_int_basic.asem"))
        .expect("read packed_int_basic.asem");
    let unit = archsem_lang::compile("packed_int_basic.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, op, elem_bits, lanes) in [
        ("PADDB", BinOp::Add, 8, 16),
        ("PSUBB", BinOp::Sub, 8, 16),
        ("PADDW", BinOp::Add, 16, 8),
        ("PADDD", BinOp::Add, 32, 4),
        ("PADDQ", BinOp::Add, 64, 2),
        ("PSUBW", BinOp::Sub, 16, 8),
        ("PSUBD", BinOp::Sub, 32, 4),
        ("PSUBQ", BinOp::Sub, 64, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            packed_int(op, elem_bits, lanes),
            "{route} is not the expected packed integer structure"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
