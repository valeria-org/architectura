//! Exact parity for AVX packed narrow-to-wide extension routes.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn body(text: &str) -> String {
    let text = text.replace("\r\n", "\n");
    text[text.find("//!").unwrap()..].to_string()
}

fn expected(sign: bool, in_eb: i64, out_eb: i64, log2: i64) -> String {
    // One packed `VecResize`, where this used to be a per-lane
    // extract/extend/insert unroll.
    let width0 = ImmExprRef::OperandWidth(0);
    let width1 = ImmExprRef::OperandWidth(1);
    let shift = ImmExprRef::Lit(log2);
    let count = ImmExprRef::Shr(&width0, &shift);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width1,
        },
        MicroOpRef::VecResize {
            dst: 1,
            a: 0,
            from: ImmExprRef::Lit(in_eb),
            to: ImmExprRef::Lit(out_eb),
            lanes: count,
            signed: sign,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(out_eb),
            lanes: count,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn checked_in_module_is_reproducible() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_extend.asem")).unwrap();
    let checked =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_extend_programs.rs"))
            .unwrap();
    let generated = archsem_lang::compile_to_rust("avx_extend.asem", &source).unwrap();
    assert_eq!(body(&generated), body(&checked));
}

#[test]
fn every_route_matches_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_extend.asem")).unwrap();
    let unit = archsem_lang::compile("avx_extend.asem", &source).unwrap();
    for (route, sign, in_eb, out_eb, log2) in [
        ("VPMOVSXBW", true, 8, 16, 4),
        ("VPMOVSXBD", true, 8, 32, 5),
        ("VPMOVSXBQ", true, 8, 64, 6),
        ("VPMOVSXWD", true, 16, 32, 5),
        ("VPMOVSXWQ", true, 16, 64, 6),
        ("VPMOVSXDQ", true, 32, 64, 6),
        ("VPMOVZXBW", false, 8, 16, 4),
        ("VPMOVZXBD", false, 8, 32, 5),
        ("VPMOVZXBQ", false, 8, 64, 6),
        ("VPMOVZXWD", false, 16, 32, 5),
        ("VPMOVZXWQ", false, 16, 64, 6),
        ("VPMOVZXDQ", false, 32, 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(sign, in_eb, out_eb, log2),
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 12);
}
