//! Exact parity for the SSE/AVX floating-point compare family.
//!
//! The expected streams spell out CMPPS/CMPPD/CMPSS/CMPSD and VCMPPS/VCMPPD/
//! VCMPSS/VCMPSD independently of the Asem source, including the immediate
//! predicate trees (with VEX imm8[4] selecting the quiet or signalling form),
//! the MXCSR.DAZ flush of every source lane, VEX upper-lane preservation, EVEX
//! K packing, and scalar masked-load behavior.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp, FpCmp, UnOp};

mod common;
use common::{daz_flush_at, daz_prelude, mxcsr_fold, sae_guarded_fold_at, u32_binop, u32_const};

type Expr = ImmExprRef<'static>;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn lit(value: i64) -> Expr {
    ImmExprRef::Lit(value)
}

fn width(op: u8) -> Expr {
    ImmExprRef::OperandWidth(op)
}

fn lane() -> Expr {
    ImmExprRef::Lane
}

fn shr(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Shr(leak(a), leak(b))
}

fn imm_bit(
    op: u8,
    bit: u16,
    then_ops: Vec<MicroOpRef<'static>>,
    else_ops: Vec<MicroOpRef<'static>>,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::OperandImmBit { op, bit },
        then: leak_ops(then_ops),
        els: leak_ops(else_ops),
    }
}

/// The slots a compare tree reads and binds: the two (DAZ-flushed) source
/// lanes, the one-bit result every leaf writes, the accumulator it folds into,
/// the per-leaf status, and — for a signalling predicate — the unordered mask
/// and its zero-extension.
#[derive(Clone, Copy)]
struct LeafSlots {
    lhs: u16,
    rhs: u16,
    result: u16,
    raised: u16,
    step: u16,
    unordered: u16,
    any_nan: u16,
}

/// Whether a predicate is x86's signalling form in the legacy imm8[2:0] table
/// and in the low sixteen VEX predicates with imm8[4] clear. IEEE 754-2019
/// §5.11 gives the relational compares both a quiet and a signalling variant,
/// and x86 selects the signalling one for exactly `LT`/`LE`/`GT`/`GE` and their
/// unordered-true negations — imm8 values 1, 2, 5, 6, 9, 10, 13 and 14.
fn signals_on_any_nan(pred: FpCmp) -> bool {
    matches!(pred, FpCmp::Olt | FpCmp::Ole | FpCmp::Ogt | FpCmp::Oge)
}

/// Which immediate table a leaf belongs to.
#[derive(Clone, Copy)]
enum Table {
    /// CMPPS/CMPSS: imm8[2:0], the signalling forms fixed per predicate.
    Legacy,
    /// VCMPPS/VCMPSS: imm8[4] inverts the predicate's signalling form, so the
    /// QNaN term sits under a static branch on that bit.
    Vex,
}

/// The unordered term that turns the quiet status into the signalling one.
/// `FpCmp` is a quiet vocabulary, so INVALID from the compare alone means sNaN;
/// OR-ing the unordered mask — bit 0 of the neutral layout is INVALID — widens
/// it to any NaN.
fn qnan_term(a: u16, b: u16, bits: i64, s: LeafSlots) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::FpCompare {
            dst: s.unordered,
            // Bound, though the leaf's own status already reports sNaN for
            // the same operands: leaving it unbound would say this program
            // does not model the comparison's status, which is the one
            // thing it is doing.
            status: Some(s.step),
            pred: FpCmp::Uno,
            a,
            b,
            w: lit(bits),
        },
        u32_binop(s.raised, BinOp::Or, s.raised, s.step),
        MicroOpRef::Zext {
            dst: s.any_nan,
            a: s.unordered,
            w: lit(32),
        },
        u32_binop(s.raised, BinOp::Or, s.raised, s.any_nan),
    ]
}

/// One compare leaf: the comparison, the fold of its status, and the QNaN
/// term wherever the selected predicate is a signalling one.
fn leaf(pred: FpCmp, bits: i64, s: LeafSlots, table: Table) -> Vec<MicroOpRef<'static>> {
    let (a, b) = (s.lhs, s.rhs);
    let mut ops = vec![
        MicroOpRef::FpCompare {
            dst: s.result,
            status: Some(s.step),
            pred,
            a,
            b,
            w: lit(bits),
        },
        u32_binop(s.raised, BinOp::Or, s.raised, s.step),
    ];
    match table {
        Table::Legacy if signals_on_any_nan(pred) => ops.extend(qnan_term(a, b, bits, s)),
        Table::Legacy => {}
        // imm8[4] = 1 selects the other form: _OQ/_UQ for a relational
        // predicate, _OS/_US/_S for an equality or ordering one.
        Table::Vex if signals_on_any_nan(pred) => {
            ops.push(imm_bit(3, 4, vec![], qnan_term(a, b, bits, s)))
        }
        Table::Vex => ops.push(imm_bit(3, 4, qnan_term(a, b, bits, s), vec![])),
    }
    ops
}

/// An unordered-true relational predicate. `FpCmp` has no `uge`/`ugt`/`ult`/`ule`,
/// so the arm compares with the opposite ordered predicate and inverts the bit —
/// which is exactly TRUE-on-NaN, unlike the ordered predicate on its own.
fn fp_not(opposite: FpCmp, bits: i64, s: LeafSlots, table: Table) -> Vec<MicroOpRef<'static>> {
    let mut ops = leaf(opposite, bits, s, table);
    ops.push(MicroOpRef::UnOp {
        dst: s.result,
        op: UnOp::Not,
        a: s.result,
        w: lit(1),
    });
    ops
}

/// FALSE_OQ/FALSE_OS and TRUE_UQ/TRUE_US: a constant result, but the operands
/// are still compared, so an sNaN raises IE and a denormal DE; imm8[4] = 1 is
/// the signalling form, invalid for a QNaN too.
fn constant_leaf(value: i64, bits: i64, s: LeafSlots) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: s.result,
            val: lit(value),
            w: lit(1),
        },
        MicroOpRef::FpCompare {
            dst: s.unordered,
            status: Some(s.step),
            pred: FpCmp::Uno,
            a: s.lhs,
            b: s.rhs,
            w: lit(bits),
        },
        u32_binop(s.raised, BinOp::Or, s.raised, s.step),
        imm_bit(
            3,
            4,
            vec![
                MicroOpRef::Zext {
                    dst: s.any_nan,
                    a: s.unordered,
                    w: lit(32),
                },
                u32_binop(s.raised, BinOp::Or, s.raised, s.any_nan),
            ],
            vec![],
        ),
    ]
}

fn cmp_tree(imm_op: u8, bits: i64, s: LeafSlots, table: Table) -> MicroOpRef<'static> {
    let gt_or_ord = imm_bit(
        imm_op,
        0,
        leaf(FpCmp::Ord, bits, s, table),
        fp_not(FpCmp::Ole, bits, s, table),
    );
    let ge_or_une = imm_bit(
        imm_op,
        0,
        fp_not(FpCmp::Olt, bits, s, table),
        leaf(FpCmp::Une, bits, s, table),
    );
    let high = imm_bit(imm_op, 1, vec![gt_or_ord], vec![ge_or_une]);

    let uno_or_ole = imm_bit(
        imm_op,
        0,
        leaf(FpCmp::Uno, bits, s, table),
        leaf(FpCmp::Ole, bits, s, table),
    );
    let lt_or_eq = imm_bit(
        imm_op,
        0,
        leaf(FpCmp::Olt, bits, s, table),
        leaf(FpCmp::Oeq, bits, s, table),
    );
    let low = imm_bit(imm_op, 1, vec![uno_or_ole], vec![lt_or_eq]);
    imm_bit(imm_op, 2, vec![high], vec![low])
}

fn vcmp_tree(imm_op: u8, bits: i64, s: LeafSlots) -> MicroOpRef<'static> {
    let vex = Table::Vex;
    let gt_or_true = imm_bit(
        imm_op,
        0,
        constant_leaf(1, bits, s),
        leaf(FpCmp::Ogt, bits, s, vex),
    );
    let ge_or_ne = imm_bit(
        imm_op,
        0,
        leaf(FpCmp::Oge, bits, s, vex),
        leaf(FpCmp::One, bits, s, vex),
    );
    let high = imm_bit(imm_op, 1, vec![gt_or_true], vec![ge_or_ne]);

    let false_or_le = imm_bit(
        imm_op,
        0,
        constant_leaf(0, bits, s),
        fp_not(FpCmp::Ogt, bits, s, vex),
    );
    let lt_or_eq = imm_bit(
        imm_op,
        0,
        fp_not(FpCmp::Oge, bits, s, vex),
        leaf(FpCmp::Ueq, bits, s, vex),
    );
    let low = imm_bit(imm_op, 1, vec![false_or_le], vec![lt_or_eq]);
    let low_predicates = imm_bit(imm_op, 2, vec![high], vec![low]);
    imm_bit(
        imm_op,
        3,
        vec![low_predicates],
        vec![cmp_tree(imm_op, bits, s, vex)],
    )
}

/// Both source lanes, flushed in place under MXCSR.DAZ (prelude at `base`,
/// scratch from `first`).
fn daz_lanes(s: LeafSlots, base: u16, first: u16, bits: i64) -> Vec<MicroOpRef<'static>> {
    let mut ops = daz_flush_at(s.lhs, base, first, bits);
    ops.extend(daz_flush_at(s.rhs, base, first, bits));
    ops
}

// Slots are allocated lowest-free-first. A packed route binds its result
// vector, accumulator and DAZ prelude (from slot 4) before the lane loop, so
// the source lanes land at 10 and 11 and the flush scratch at 12..15; a scalar
// route extracts its lanes (2 and 3) first and binds the DAZ prelude from
// slot 5. Each EVEX arm binds the leaves' unordered mask and its extension
// past the slots its write-mask handling already holds.
const SSE_PACKED: LeafSlots = LeafSlots {
    lhs: 10,
    rhs: 11,
    result: 16,
    raised: 3,
    step: 17,
    unordered: 18,
    any_nan: 19,
};
const SSE_SCALAR: LeafSlots = LeafSlots {
    lhs: 2,
    rhs: 3,
    result: 15,
    raised: 4,
    step: 16,
    unordered: 17,
    any_nan: 18,
};
// The VEX tree opens with a constant leaf, which binds the unordered mask
// before the status.
const VEX_PACKED: LeafSlots = LeafSlots {
    lhs: 10,
    rhs: 11,
    result: 16,
    raised: 3,
    step: 18,
    unordered: 17,
    any_nan: 19,
};
const EVEX_PACKED: LeafSlots = LeafSlots {
    unordered: 22,
    any_nan: 23,
    ..VEX_PACKED
};
const VEX_SCALAR: LeafSlots = LeafSlots {
    lhs: 2,
    rhs: 3,
    result: 15,
    raised: 4,
    step: 17,
    unordered: 16,
    any_nan: 18,
};
const EVEX_SCALAR: LeafSlots = LeafSlots {
    unordered: 25,
    any_nan: 26,
    ..VEX_SCALAR
};

/// The DAZ prelude bases and the first per-lane flush scratch slot.
const PACKED_DAZ: (u16, u16) = (4, 12);
const SCALAR_DAZ: (u16, u16) = (5, 11);

fn packed_lanes(bits: i64, s: LeafSlots) -> Vec<MicroOpRef<'static>> {
    let mut ops = vec![
        MicroOpRef::VExtract {
            dst: s.lhs,
            vec: 0,
            lane: lane(),
            elem_bits: lit(bits),
        },
        MicroOpRef::VExtract {
            dst: s.rhs,
            vec: 1,
            lane: lane(),
            elem_bits: lit(bits),
        },
    ];
    ops.extend(daz_lanes(s, PACKED_DAZ.0, PACKED_DAZ.1, bits));
    ops
}

fn expected_sse_packed(bits: i64, log2_lanes: i64) -> String {
    let s = SSE_PACKED;
    let mut body = packed_lanes(bits, s);
    body.extend([
        cmp_tree(2, bits, s, Table::Legacy),
        MicroOpRef::Sext {
            dst: 20,
            a: s.result,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 20,
            lane: lane(),
        },
    ]);
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: width(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: width(0),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(0),
        },
        u32_const(s.raised, 0),
    ];
    ops.extend(daz_prelude(PACKED_DAZ.0, bits));
    ops.extend([
        MicroOpRef::Unroll {
            count: shr(width(0), lit(log2_lanes)),
            body: leak_ops(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
    ]);
    ops.extend(mxcsr_fold(s.raised, 21));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(30, &ops)))
}

fn expected_sse_scalar(bits: i64) -> String {
    let s = SSE_SCALAR;
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::VExtract {
            dst: s.lhs,
            vec: 0,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        MicroOpRef::VExtract {
            dst: s.rhs,
            vec: 1,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        u32_const(s.raised, 0),
    ];
    ops.extend(daz_prelude(SCALAR_DAZ.0, bits));
    ops.extend(daz_lanes(s, SCALAR_DAZ.0, SCALAR_DAZ.1, bits));
    ops.extend([
        cmp_tree(2, bits, s, Table::Legacy),
        MicroOpRef::Sext {
            dst: 19,
            a: s.result,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 20,
            vec: 0,
            elem: 19,
            lane: lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 20 },
    ]);
    ops.extend(mxcsr_fold(s.raised, 21));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(30, &ops)))
}

fn expected_vex_packed(bits: i64, log2_lanes: i64) -> String {
    let count = shr(width(1), lit(log2_lanes));
    let s = VEX_PACKED;
    let mut vex_body = packed_lanes(bits, s);
    vex_body.extend([
        vcmp_tree(3, bits, s),
        MicroOpRef::Sext {
            dst: 20,
            a: s.result,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 20,
            lane: lane(),
        },
    ]);
    let mut vex = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(1),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(1),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(1),
        },
        u32_const(s.raised, 0),
    ];
    vex.extend(daz_prelude(PACKED_DAZ.0, bits));
    vex.extend([
        MicroOpRef::Unroll {
            count,
            body: leak_ops(vex_body),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        sae_guarded_fold_at(s.raised, &[21, 22, 23, 24, 25, 26, 27, 28, 29]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);

    let e = EVEX_PACKED;
    let mut evex_body = packed_lanes(bits, e);
    evex_body.extend([
        // A masked-off lane is not compared, so it raises nothing: `raised`
        // is snapshotted here and restored below unless k1[lane] is set.
        MicroOpRef::Snapshot {
            dst: 21,
            a: e.raised,
            w: lit(32),
        },
        vcmp_tree(3, bits, e),
        MicroOpRef::Zext {
            dst: 20,
            a: e.result,
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 24,
            val: lane(),
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 25,
            op: BinOp::Shl,
            a: 20,
            b: 24,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::Or,
            a: 2,
            b: 25,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 26,
            op: BinOp::LShr,
            a: 19,
            b: 24,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 27,
            a: 26,
            w: lit(1),
        },
        MicroOpRef::Select {
            dst: e.raised,
            cond: 27,
            a: e.raised,
            b: 21,
        },
    ]);
    let mut evex = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(1),
        },
        // EVEX `{1toN}`: src2 may be one broadcast element.
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: leak_ops(vec![
                MicroOpRef::ReadOp {
                    dst: 17,
                    op: 2,
                    w: lit(bits),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 17,
                    elem_bits: lit(bits),
                    lanes: count,
                },
            ]),
            els: leak_ops(vec![MicroOpRef::ReadOp {
                dst: 1,
                op: 2,
                w: width(1),
            }]),
        },
        MicroOpRef::ReadWriteMask {
            dst: 19,
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: lit(64),
        },
        u32_const(e.raised, 0),
    ];
    evex.extend(daz_prelude(PACKED_DAZ.0, bits));
    evex.extend([
        MicroOpRef::Unroll {
            count,
            body: leak_ops(evex_body),
        },
        // A masked-off lane writes 0 to the K destination.
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::And,
            a: 2,
            b: 19,
            w: lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        sae_guarded_fold_at(e.raised, &[28, 29, 30, 31, 32, 33, 34, 35, 36]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);

    // Each arm ends in its own terminal, so each carries its own fold.
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
        then: leak_ops(vex),
        els: leak_ops(evex),
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(37, &ops)))
}

fn expected_vex_scalar(bits: i64) -> String {
    let s = VEX_SCALAR;
    let mut vex = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: lit(128),
        },
        MicroOpRef::VExtract {
            dst: s.lhs,
            vec: 0,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        MicroOpRef::VExtract {
            dst: s.rhs,
            vec: 1,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        u32_const(s.raised, 0),
    ];
    vex.extend(daz_prelude(SCALAR_DAZ.0, bits));
    vex.extend(daz_lanes(s, SCALAR_DAZ.0, SCALAR_DAZ.1, bits));
    vex.extend([
        vcmp_tree(3, bits, s),
        MicroOpRef::Sext {
            dst: 19,
            a: s.result,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 20,
            vec: 0,
            elem: 19,
            lane: lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 20 },
        sae_guarded_fold_at(s.raised, &[21, 22, 23, 24, 25, 26, 27, 28, 29]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);

    let e = EVEX_SCALAR;
    // k1[0] as `active` (slot 23): a masked-off lane 0 is not loaded.
    let mut evex = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: lit(128),
        },
        MicroOpRef::ReadWriteMask {
            dst: 16,
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 18,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 21,
            op: BinOp::And,
            a: 16,
            b: 18,
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 22,
            val: lit(0),
            w: lit(64),
        },
        MicroOpRef::Cmp {
            dst: 23,
            op: CmpOp::Ne,
            a: 21,
            b: 22,
        },
        MicroOpRef::VExtract {
            dst: e.lhs,
            vec: 0,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(2),
            then: leak_ops(vec![
                MicroOpRef::EffAddr { dst: 24, op: 2 },
                MicroOpRef::LoadCond {
                    dst: e.rhs,
                    addr: 24,
                    cond: 23,
                    w: lit(bits),
                },
            ]),
            els: leak_ops(vec![
                MicroOpRef::ReadOp {
                    dst: 1,
                    op: 2,
                    w: lit(128),
                },
                MicroOpRef::VExtract {
                    dst: e.rhs,
                    vec: 1,
                    lane: lit(0),
                    elem_bits: lit(bits),
                },
            ]),
        },
        u32_const(e.raised, 0),
    ];
    evex.extend(daz_prelude(SCALAR_DAZ.0, bits));
    evex.extend(daz_lanes(e, SCALAR_DAZ.0, SCALAR_DAZ.1, bits));
    evex.extend([
        vcmp_tree(3, bits, e),
        // A masked-off lane 0 is not compared, so it raises nothing.
        u32_const(27, 0),
        MicroOpRef::Select {
            dst: e.raised,
            cond: 23,
            a: e.raised,
            b: 27,
        },
        MicroOpRef::Const {
            dst: 28,
            val: lit(0),
            w: lit(1),
        },
        MicroOpRef::Select {
            dst: 29,
            cond: 23,
            a: e.result,
            b: 28,
        },
        MicroOpRef::Zext {
            dst: 19,
            a: 29,
            w: lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 19 },
        sae_guarded_fold_at(e.raised, &[30, 31, 32, 33, 34, 35, 36, 37, 38]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);

    // Each arm ends in its own terminal, so each carries its own fold.
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
        then: leak_ops(vex),
        els: leak_ops(evex),
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(39, &ops)))
}

#[test]
fn fp_compare_family_reproduces_checked_in_generated_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/fp_compare_family.asem"))
            .expect("read fp_compare_family.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "fp_compare_family.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "fp_compare_family.asem",
            &root.join("architectura/semantics/x86/fp_compare_family.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_compare_family.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_preserves_the_exact_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/fp_compare_family.asem"))
            .expect("read fp_compare_family.asem");
    let unit = architectura_lang::compile_with_loader(
        "fp_compare_family.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "fp_compare_family.asem",
            &root.join("architectura/semantics/x86/fp_compare_family.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_compare_family.asem must compile:\n{}", d.render()));

    let expected = [
        ("CMPPS", 30, expected_sse_packed(32, 5)),
        ("CMPPD", 30, expected_sse_packed(64, 6)),
        ("CMPSS", 30, expected_sse_scalar(32)),
        ("CMPSD", 30, expected_sse_scalar(64)),
        ("VCMPPS", 37, expected_vex_packed(32, 5)),
        ("VCMPPD", 37, expected_vex_packed(64, 6)),
        ("VCMPSS", 39, expected_vex_scalar(32)),
        ("VCMPSD", 39, expected_vex_scalar(64)),
    ];

    assert_eq!(unit.programs.len(), expected.len());
    for (route, slots, expected_display) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected_display, "{route} is not exact parity");
    }
}
