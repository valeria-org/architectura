//! Exact parity for the handwritten AVX 128-bit insert/extract streams.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

fn extract() -> String {
    let lane = ImmExprRef::And(&ImmExprRef::ImmOfOperand(2), &ImmExprRef::Lit(1));
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane,
            elem_bits: ImmExprRef::Lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

fn insert() -> String {
    let lane = ImmExprRef::And(&ImmExprRef::ImmOfOperand(3), &ImmExprRef::Lit(1));
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VInsert {
            dst: 0,
            vec: 0,
            elem: 1,
            lane,
        },
        MicroOpRef::WriteOp { op: 0, src: 0 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_128_insert_extract.asem"))
        .expect("read avx_128_insert_extract.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_128_insert_extract_programs.rs"),
    )
    .expect("read avx_128_insert_extract_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_128_insert_extract.asem", &source)
        .unwrap_or_else(|d| panic!("avx_128_insert_extract.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX 128-bit insert/extract module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_preserves_the_exact_unmasked_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_128_insert_extract.asem"))
        .expect("read avx_128_insert_extract.asem");
    let unit = archsem_lang::compile("avx_128_insert_extract.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for route in ["VINSERTF128", "VINSERTI128"] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            insert(),
            "{route} mismatch"
        );
    }

    for route in ["VEXTRACTF128", "VEXTRACTI128"] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            extract(),
            "{route} mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 4);
}
