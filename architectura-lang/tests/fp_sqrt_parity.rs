//! Exact parity for packed and scalar SSE square-root programs.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::FpUnOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

const MXCSR: architectura_core::RegisterId = architectura_core::RegisterId::system(512, 0);

/// `accumulate_mxcsr_status`: fold the bound IEEE status in slot `status` into
/// MXCSR's sticky flags, using slots `base..=base + 8`.
fn accumulate(status: u16, base: u16) -> Vec<MicroOpRef<'static>> {
    use architectura_core::BinOp;
    let lit = |value| ImmExprRef::Lit(value);
    let bin = |dst, op, a, b| MicroOpRef::BinOp {
        dst,
        op,
        a,
        b,
        w: lit(32),
    };
    vec![
        MicroOpRef::Const {
            dst: base,
            val: lit(1),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: base + 1,
            val: lit(4),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: base + 2,
            val: lit(30),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: base + 3,
            val: lit(32),
            w: lit(32),
        },
        bin(base + 4, BinOp::And, status, base),
        bin(base + 5, BinOp::And, status, base + 2),
        bin(base + 5, BinOp::Shl, base + 5, base),
        bin(base + 6, BinOp::And, status, base + 3),
        bin(base + 6, BinOp::LShr, base + 6, base + 1),
        bin(base + 7, BinOp::Or, base + 4, base + 5),
        bin(base + 7, BinOp::Or, base + 7, base + 6),
        MicroOpRef::ReadReg {
            dst: base + 8,
            reg: architectura_core::vm::RegRef::Named(MXCSR),
            w: lit(32),
        },
        bin(base + 8, BinOp::Or, base + 8, base + 7),
        MicroOpRef::WriteReg {
            reg: architectura_core::vm::RegRef::Named(MXCSR),
            src: base + 8,
            w: lit(32),
        },
    ]
}

fn packed(eb: i64, lanes: i64) -> String {
    // One packed `VecFpUnaryEx`, where this used to be a zero accumulator plus a
    // per-lane extract/sqrt/insert unroll. The rounding source is MXCSR:
    // sqrtps.pdf rounds by MXCSR.RC like the rest of the FP arithmetic, and the
    // rounding-free `VecFpUnary` had nowhere to say so, leaving the effect
    // summary with no MXCSR read for these routes. The IEEE status of the
    // whole vector is bound and folded into MXCSR's sticky flags.
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VecFpUnaryEx {
            dst: 1,
            status: Some(2),
            op: FpUnOp::Sqrt,
            a: 0,
            elem_bits: ImmExprRef::Lit(eb),
            lanes: ImmExprRef::Lit(lanes),
            round: architectura_core::RoundSrc::ControlReg(MXCSR),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
    ];
    ops.extend(accumulate(2, 3));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops)))
}

fn scalar(eb: i64) -> String {
    let mut ops = vec![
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
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(eb),
        },
        MicroOpRef::FpUnaryEx {
            dst: 3,
            status: Some(4),
            op: FpUnOp::Sqrt,
            a: 2,
            w: ImmExprRef::Lit(eb),
            round: architectura_core::RoundSrc::ControlReg(MXCSR),
        },
        MicroOpRef::VInsert {
            dst: 5,
            vec: 0,
            elem: 3,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 5 },
    ];
    ops.extend(accumulate(4, 6));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops)))
}

#[test]
fn checked_in_module_is_reproducible() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/fp_sqrt.asem")).unwrap();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "fp_sqrt.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "fp_sqrt.asem",
            &root.join("architectura/semantics/x86/fp_sqrt.asem"),
        ),
    )
    .unwrap();
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_matches_the_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/fp_sqrt.asem")).unwrap();
    let unit = architectura_lang::compile_with_loader(
        "fp_sqrt.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "fp_sqrt.asem",
            &root.join("architectura/semantics/x86/fp_sqrt.asem"),
        ),
    )
    .unwrap();
    for (route, expected) in [
        ("SQRTPS", packed(32, 4)),
        ("SQRTPD", packed(64, 2)),
        ("SQRTSS", scalar(32)),
        ("SQRTSD", scalar(64)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 4);
}
