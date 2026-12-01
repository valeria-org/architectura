//! Migration parity for the SSE packed narrow-to-wide extension family.
//!
//! These programs reproduce the `pmovsx_sse!` and `pmovzx_sse!` streams from
//! `archsem-x86/src/programs.rs`. Each route has four value slots and the exact
//! five-entry sequence `ReadOp`, `Const`, `Unroll`, `WriteOp`, `Return`.
//! All VPMOV* routes remain outside this SSE family.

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

/// The exact `pmovsx_sse!`/`pmovzx_sse!` stream for one route.
fn packed_extend(signed: bool, in_eb: i64, out_eb: i64, lanes: i64) -> String {
    // One packed `VecResize`, where this used to be a per-lane
    // extract/extend/insert unroll.
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VecResize {
            dst: 1,
            a: 0,
            from: ImmExprRef::Lit(in_eb),
            to: ImmExprRef::Lit(out_eb),
            lanes: ImmExprRef::Lit(lanes),
            signed,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn packed_extend_sse_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_extend_sse.asem"))
        .expect("read packed_extend_sse.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/packed_extend_sse_programs.rs"),
    )
    .expect("read packed_extend_sse_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_extend_sse.asem", &source)
        .unwrap_or_else(|d| panic!("packed_extend_sse.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "packed_extend_sse module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "packed_extend_sse module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_exact_packed_extension_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_extend_sse.asem"))
        .expect("read packed_extend_sse.asem");
    let unit = archsem_lang::compile("packed_extend_sse.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, signed, in_eb, out_eb, lanes) in [
        ("PMOVSXBW", true, 8, 16, 8),
        ("PMOVSXBD", true, 8, 32, 4),
        ("PMOVSXBQ", true, 8, 64, 2),
        ("PMOVSXWD", true, 16, 32, 4),
        ("PMOVSXWQ", true, 16, 64, 2),
        ("PMOVSXDQ", true, 32, 64, 2),
        ("PMOVZXBD", false, 8, 32, 4),
        ("PMOVZXBW", false, 8, 16, 8),
        ("PMOVZXBQ", false, 8, 64, 2),
        ("PMOVZXWD", false, 16, 32, 4),
        ("PMOVZXWQ", false, 16, 64, 2),
        ("PMOVZXDQ", false, 32, 64, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            packed_extend(signed, in_eb, out_eb, lanes),
            "{route} is not the expected packed extension structure"
        );
    }
    assert_eq!(unit.programs.len(), 12);
}
