//! Every status-bearing FP micro-op must register its status slot as a
//! definition in the verifier.
//!
//! The verifier has its own per-op arm, separate from `vm::defs`. An op whose
//! arm destructures `..` over `status` type-checks, runs correctly in the
//! interpreter, and emits correct IR — and then the first program that actually
//! binds the status fails canonical verification with "slot N may be read
//! before it is defined", far from the omission. Three ops shipped that way
//! (`FpUnaryEx`, `FpToIntEx`, `IntToFpEx`) and were only found when `ROUNDSS`
//! became the first route to bind a scalar unary status.
//!
//! This is the behavioural pin: for each op, a minimal program binds the status
//! and then reads it. If the arm forgets the definition, the read fails.

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, FpCmp, FpOp, FpUnOp, RoundSrc};

/// Source operands for whatever the op under test needs, then the op, then a
/// use of its status slot. Slots: 0/1/2 inputs, 3 value, 4 status, 5 the read.
fn program_binding(op: MicroOpRef<'static>) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: 0,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        op,
        // The whole point: this read is only well-defined if the op above
        // registered slot 4.
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::Or,
            a: 4,
            b: 4,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

const W: ImmExprRef<'static> = ImmExprRef::Lit(64);
const LANES: ImmExprRef<'static> = ImmExprRef::Lit(1);
const ROUND: RoundSrc = RoundSrc::Static(architectura_core::RoundMode::Nearest);

#[test]
fn every_status_bearing_op_defines_its_status_slot() {
    let cases: Vec<(&str, MicroOpRef<'static>)> = vec![
        (
            "FpBinOpEx",
            MicroOpRef::FpBinOpEx {
                dst: 3,
                status: Some(4),
                op: FpOp::Add,
                a: 0,
                b: 1,
                w: W,
                round: ROUND,
            },
        ),
        (
            "FpUnaryEx",
            MicroOpRef::FpUnaryEx {
                dst: 3,
                status: Some(4),
                op: FpUnOp::Round(architectura_core::RoundMode::Nearest),
                a: 0,
                w: W,
                round: ROUND,
            },
        ),
        (
            "FpFmaEx",
            MicroOpRef::FpFmaEx {
                dst: 3,
                status: Some(4),
                a: 0,
                b: 1,
                c: 2,
                w: W,
                round: ROUND,
            },
        ),
        (
            "FpConvertEx",
            MicroOpRef::FpConvertEx {
                dst: 3,
                status: Some(4),
                a: 0,
                from: W,
                to: ImmExprRef::Lit(32),
                round: ROUND,
            },
        ),
        (
            "FpToIntEx",
            MicroOpRef::FpToIntEx {
                dst: 3,
                status: Some(4),
                a: 0,
                to: ImmExprRef::Lit(32),
                signed: true,
                round: ROUND,
            },
        ),
        (
            "IntToFpEx",
            MicroOpRef::IntToFpEx {
                dst: 3,
                status: Some(4),
                a: 0,
                to: ImmExprRef::Lit(32),
                signed: true,
                round: ROUND,
            },
        ),
        (
            "FpCompare",
            MicroOpRef::FpCompare {
                dst: 3,
                status: Some(4),
                pred: FpCmp::Olt,
                a: 0,
                b: 1,
                w: W,
            },
        ),
        (
            "VecFpBinOpEx",
            MicroOpRef::VecFpBinOpEx {
                dst: 3,
                status: Some(4),
                op: FpOp::Add,
                a: 0,
                b: 1,
                elem_bits: W,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecFpUnaryEx",
            MicroOpRef::VecFpUnaryEx {
                dst: 3,
                status: Some(4),
                op: FpUnOp::Round(architectura_core::RoundMode::Nearest),
                a: 0,
                elem_bits: W,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecFpFmaEx",
            MicroOpRef::VecFpFmaEx {
                dst: 3,
                status: Some(4),
                a: 0,
                b: 1,
                c: 2,
                elem_bits: W,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecFpConvertEx",
            MicroOpRef::VecFpConvertEx {
                dst: 3,
                status: Some(4),
                a: 0,
                from: W,
                to: W,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecFpToIntEx",
            MicroOpRef::VecFpToIntEx {
                dst: 3,
                status: Some(4),
                a: 0,
                from: W,
                to: W,
                signed: true,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecIntToFpEx",
            MicroOpRef::VecIntToFpEx {
                dst: 3,
                status: Some(4),
                a: 0,
                from: W,
                to: W,
                signed: true,
                lanes: LANES,
                round: ROUND,
            },
        ),
        (
            "VecFpCompare",
            MicroOpRef::VecFpCompare {
                dst: 3,
                status: Some(4),
                pred: FpCmp::Olt,
                a: 0,
                b: 1,
                elem_bits: W,
                lanes: LANES,
            },
        ),
    ];

    assert_eq!(
        cases.len(),
        14,
        "a status-bearing op was added without a case here"
    );

    for (name, op) in cases {
        let ops = program_binding(op);
        let program = SemProgramRef::new(6, &ops);
        if let Err(errors) = architectura_core::vm_verify::verify_program_ref_with_limits(
            &program,
            &architectura_core::ResourceLimits::STANDARD,
        ) {
            panic!(
                "{name}: binding the status slot must verify, but it did not — the \
                 verifier's `{name}` arm most likely never registers `status` as a \
                 definition:\n{errors:?}"
            );
        }
    }
}
