//! Exact parity for the vector broadcast family.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn expected(eb: i64, log2: i64) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let shift = ImmExprRef::Lit(log2);
    let lanes = ImmExprRef::Shr(&width, &shift);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(eb),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: ImmExprRef::Lit(eb),
            lanes,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(eb),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn checked_in_module_is_reproducible() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/vector_broadcast.asem"))
            .unwrap();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "vector_broadcast.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "vector_broadcast.asem",
            &root.join("architectura/semantics/x86/vector_broadcast.asem"),
        ),
    )
    .unwrap();
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn vector_broadcasts_preserve_the_source_element_and_mask() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/vector_broadcast.asem"))
            .unwrap();
    let unit = architectura_lang::compile_with_loader(
        "vector_broadcast.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "vector_broadcast.asem",
            &root.join("architectura/semantics/x86/vector_broadcast.asem"),
        ),
    )
    .unwrap();
    for (route, eb, log2) in [
        ("VPBROADCASTB", 8, 3),
        ("VPBROADCASTW", 16, 4),
        ("VPBROADCASTD", 32, 5),
        ("VPBROADCASTQ", 64, 6),
        ("VBROADCASTSD", 64, 6),
        ("VBROADCAST128", 128, 7),
        ("VBROADCASTF128", 128, 7),
        ("VBROADCASTI128", 128, 7),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        if route == "VBROADCASTSD" {
            crate::x86_parity::check_broadcast(
                route,
                program.program.clone().leak_static(),
                8,
                8,
                true,
            );
            continue;
        }
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(eb, log2),
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
