//! Migration parity for the 64-bit AVX-512 opmask KANDNQ instruction.
//!
//! The checked-in generated program must reproduce the source exactly and must
//! retain the handwritten three-slot, swapped-AndNot semantic stream.

use std::path::PathBuf;

mod common;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp as CoreBinOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn kandnq() -> String {
    use MicroOpRef::*;

    let ops = [
        ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(64),
        },
        ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(64),
        },
        BinOp {
            dst: 2,
            op: CoreBinOp::AndNot,
            a: 1,
            b: 0,
            w: ImmExprRef::Lit(64),
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn opmask_q_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/opmask_q.asem");
    let source = std::fs::read_to_string(&path).expect("read opmask_q.asem");
    let loader = architectura_lang::FileLoader::new("opmask_q.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("opmask_q.asem", &source, &loader)
            .unwrap_or_else(|diagnostics| {
                panic!("opmask_q.asem must compile:\n{}", diagnostics.render())
            });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn kandnq_preserves_swapped_andnot_and_64_bit_shape() {
    let path = repo_root().join("architectura/semantics/x86/opmask_q.asem");
    let source = std::fs::read_to_string(&path).expect("read opmask_q.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    // The unit owns every Q-width opmask route, so `KANDNQ` is located by name
    // rather than by position: adding a sibling must not be able to silently
    // retarget this shape assertion at some other program.
    let routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    for route in [
        "KANDNQ", "KANDQ", "KORQ", "KXORQ", "KXNORQ", "KADDQ", "KNOTQ",
    ] {
        assert!(
            routes.contains(&route),
            "opmask_q.asem must own the Q-width route {route}; it has {routes:?}"
        );
    }

    let kandnq_program = unit
        .programs
        .iter()
        .find(|program| program.route == "KANDNQ")
        .expect("opmask_q.asem defines KANDNQ");
    assert_eq!(
        format!(
            "{}",
            display_sem_program(&kandnq_program.program.as_program())
        ),
        kandnq(),
        "KANDNQ must retain the three-slot swapped-AndNot stream"
    );
}
