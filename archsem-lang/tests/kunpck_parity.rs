//! Migration parity for the AVX-512 opmask unpack family (KUNPCKBW/WD/DQ).
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `kunpck!` macro). They are now generated from `semantics/x86/kunpck.asem` and
//! the hand-written versions were deleted; dispatch resolves them through
//! `program_for`. Each concatenates the low `half`-bit slices of two masks:
//! `dst = (zext(src1) << half) | zext(src2)`.
//!
//! Two gates: the checked-in generated module is exactly reproducible from
//! source, and each program is byte-for-byte the intended concatenation
//! structure with the correct half width.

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

/// The intended explicit program: `(zext(op1) << half) | zext(op2)`.
fn concat(half: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(half),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(half),
        },
        MicroOpRef::Zext {
            dst: 0,
            a: 0,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Zext {
            dst: 1,
            a: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(half),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Shl,
            a: 0,
            b: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::Or,
            a: 3,
            b: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 4 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(5, &ops)))
}

#[test]
fn kunpck_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/kunpck.asem")).expect("read kunpck.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/kunpck_programs.rs"))
            .expect("read kunpck_programs.rs");

    let generated = archsem_lang::compile_to_rust("kunpck.asem", &source)
        .unwrap_or_else(|d| panic!("kunpck.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "kunpck module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!("kunpck module length differs; regenerate with archsemc build --emit rust --write");
    }
}

#[test]
fn each_program_is_the_concat_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/kunpck.asem")).unwrap();
    let unit = archsem_lang::compile("kunpck.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, half) in [("KUNPCKBW", 8), ("KUNPCKWD", 16), ("KUNPCKDQ", 32)] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            concat(half),
            "{route} is not the expected concat structure"
        );
    }
    assert_eq!(unit.programs.len(), 3);
}
