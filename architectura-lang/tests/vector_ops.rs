//! `static for` (emit-time unroll) + per-lane vector element ops.
//!
//! Compiles `architectura/semantics/x86/vector.asem`'s 4-lane packed FP add and checks it
//! lowers (and canonically verifies) to exactly the `Unroll{count, body:[VExtract,
//! VExtract, FpBinOp, VInsert]}` structure the hand-written x86 packed-FP
//! programs use. The expected program is built here from raw micro-ops, so the
//! test is self-contained yet real-world-shaped.

use std::path::PathBuf;

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::{Lane, Lit};
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpOp, MicroOp, SemProgram};

/// The `Unroll` body: two lane extracts, an FP add, and a lane insert.
const PACKED_FP_ADD_BODY: &[MicroOp] = &[
    VExtract {
        dst: 3,
        vec: 0,
        lane: Lane,
        elem_bits: Lit(32),
    },
    VExtract {
        dst: 4,
        vec: 1,
        lane: Lane,
        elem_bits: Lit(32),
    },
    FpBinOp {
        dst: 5,
        op: FpOp::Add,
        a: 3,
        b: 4,
        w: Lit(32),
    },
    VInsert {
        dst: 2,
        vec: 2,
        elem: 5,
        lane: Lane,
    },
];

static PACKED_FP_ADD_EXPECTED: SemProgram = SemProgram::new(
    6,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        ReadOp {
            dst: 1,
            op: 2,
            w: Lit(128),
        },
        Const {
            dst: 2,
            val: Lit(0),
            w: Lit(128),
        },
        Unroll {
            count: Lit(4),
            body: PACKED_FP_ADD_BODY,
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn packed_fp_add_lowers_to_expected_unroll() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .join("architectura/semantics/x86/vector.asem");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));

    let unit = architectura_lang::compile("vector.asem", &source).unwrap_or_else(|diagnostics| {
        panic!("vector.asem must compile:\n{}", diagnostics.render())
    });
    let program = unit
        .programs
        .iter()
        .find(|p| p.symbol == "packed_fp_add")
        .expect("packed_fp_add present");

    // Compiling already ran the canonical verifier (SemProgramBuilder::finish).
    assert_eq!(program.program.slot_count(), 6);

    let got = format!("{}", display_sem_program(&program.program.as_program()));
    let want = format!("{}", display_sem_program(&PACKED_FP_ADD_EXPECTED));
    assert_eq!(
        got, want,
        "packed_fp_add structure diverges:\n--- asem ---\n{got}\n--- expected ---\n{want}"
    );
}

#[test]
fn nonzero_static_for_start_is_rejected() {
    let source = "language asem 1.0;\nmodule t;\npattern p {\n  let v = read operand 0 : bits<128>;\n  static for i in 1 .. 4 { let x = vec_extract(v, i) : bits<32>; }\n  finish fallthrough;\n}\n";
    let error =
        architectura_lang::compile("bad.asem", source).expect_err("nonzero start must fail");
    assert!(
        error.render().contains("must start at 0"),
        "{}",
        error.render()
    );
}
