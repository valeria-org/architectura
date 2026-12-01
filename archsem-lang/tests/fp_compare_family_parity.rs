//! Exact parity for the SSE/AVX floating-point compare family.
//!
//! The expected streams spell out CMPPS/CMPPD/CMPSS/CMPSD and VCMPPS/VCMPPD/
//! VCMPSS/VCMPSD independently of the Asem source, including the immediate
//! predicate trees (with VEX imm8[4] selecting the quiet or signalling form),
//! the MXCSR.DAZ flush of every source lane, VEX upper-lane preservation, EVEX
//! K packing, and scalar masked-load behavior.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp, FpCmp, UnOp};

mod common;
use common::{
    daz_flush, daz_prelude, mxcsr_fold, mxcsr_fold_at, sae_guarded_fold_at, u32_binop, u32_const,
};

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

/// The slots a compare leaf binds beyond its result: the accumulator it folds
/// into, the per-leaf status, and — for a signalling predicate — the unordered
/// mask and its zero-extension.
#[derive(Clone, Copy)]
struct LeafSlots {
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
fn leaf(
    dst: u16,
    pred: FpCmp,
    a: u16,
    b: u16,
    bits: i64,
    s: LeafSlots,
    table: Table,
) -> Vec<MicroOpRef<'static>> {
    let mut ops = vec![
        MicroOpRef::FpCompare {
            dst,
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
fn fp_not(
    dst: u16,
    opposite: FpCmp,
    a: u16,
    b: u16,
    bits: i64,
    s: LeafSlots,
    table: Table,
) -> Vec<MicroOpRef<'static>> {
    let mut ops = leaf(dst, opposite, a, b, bits, s, table);
    ops.push(MicroOpRef::UnOp {
        dst,
        op: UnOp::Not,
        a: dst,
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
            dst: 5,
            val: lit(value),
            w: lit(1),
        },
        MicroOpRef::FpCompare {
            dst: s.unordered,
            status: Some(s.step),
            pred: FpCmp::Uno,
            a: 3,
            b: 4,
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
        leaf(5, FpCmp::Ord, 3, 4, bits, s, table),
        fp_not(5, FpCmp::Ole, 3, 4, bits, s, table),
    );
    let ge_or_une = imm_bit(
        imm_op,
        0,
        fp_not(5, FpCmp::Olt, 3, 4, bits, s, table),
        leaf(5, FpCmp::Une, 3, 4, bits, s, table),
    );
    let high = imm_bit(imm_op, 1, vec![gt_or_ord], vec![ge_or_une]);

    let uno_or_ole = imm_bit(
        imm_op,
        0,
        leaf(5, FpCmp::Uno, 3, 4, bits, s, table),
        leaf(5, FpCmp::Ole, 3, 4, bits, s, table),
    );
    let lt_or_eq = imm_bit(
        imm_op,
        0,
        leaf(5, FpCmp::Olt, 3, 4, bits, s, table),
        leaf(5, FpCmp::Oeq, 3, 4, bits, s, table),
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
        leaf(5, FpCmp::Ogt, 3, 4, bits, s, vex),
    );
    let ge_or_ne = imm_bit(
        imm_op,
        0,
        leaf(5, FpCmp::Oge, 3, 4, bits, s, vex),
        leaf(5, FpCmp::One, 3, 4, bits, s, vex),
    );
    let high = imm_bit(imm_op, 1, vec![gt_or_true], vec![ge_or_ne]);

    let false_or_le = imm_bit(
        imm_op,
        0,
        constant_leaf(0, bits, s),
        fp_not(5, FpCmp::Ogt, 3, 4, bits, s, vex),
    );
    let lt_or_eq = imm_bit(
        imm_op,
        0,
        fp_not(5, FpCmp::Oge, 3, 4, bits, s, vex),
        leaf(5, FpCmp::Ueq, 3, 4, bits, s, vex),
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

/// Both source lanes, flushed under MXCSR.DAZ.
fn daz_lanes(base: u16, bits: i64) -> Vec<MicroOpRef<'static>> {
    let mut ops = daz_flush(3, base, bits);
    ops.extend(daz_flush(4, base, bits));
    ops
}

/// CMPPS/CMPPD: the accumulator and its leaf slots sit above the six the
/// hand-written stream pinned.
const SSE_PACKED: LeafSlots = LeafSlots {
    raised: 7,
    step: 8,
    unordered: 9,
    any_nan: 10,
};
const SSE_SCALAR: LeafSlots = LeafSlots {
    raised: 8,
    step: 9,
    unordered: 10,
    any_nan: 11,
};
const VEX_PACKED: LeafSlots = LeafSlots {
    raised: 11,
    step: 12,
    unordered: 13,
    any_nan: 14,
};
const VEX_SCALAR: LeafSlots = LeafSlots {
    raised: 16,
    step: 17,
    unordered: 18,
    any_nan: 19,
};

/// The DAZ prelude and lane flush pin ten slots from these bases.
const SSE_PACKED_DAZ: u16 = 11;
const SSE_SCALAR_DAZ: u16 = 12;
const VEX_PACKED_DAZ: u16 = 19;
const VEX_SCALAR_DAZ: u16 = 20;

fn expected_sse_packed(bits: i64, log2_lanes: i64) -> String {
    let mut body = vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane(),
            elem_bits: lit(bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane(),
            elem_bits: lit(bits),
        },
    ];
    body.extend(daz_lanes(SSE_PACKED_DAZ, bits));
    body.extend([
        cmp_tree(2, bits, SSE_PACKED, Table::Legacy),
        MicroOpRef::Sext {
            dst: 6,
            a: 5,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 6,
            lane: lane(),
        },
    ]);
    let body = leak_ops(body);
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
        u32_const(7, 0),
    ];
    ops.extend(daz_prelude(SSE_PACKED_DAZ, bits));
    ops.extend([
        MicroOpRef::Unroll {
            count: shr(width(0), lit(log2_lanes)),
            body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
    ]);
    ops.extend(mxcsr_fold(7, 21));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(30, &ops)))
}

fn expected_sse_scalar(bits: i64) -> String {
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
            dst: 3,
            vec: 0,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lit(0),
            elem_bits: lit(bits),
        },
        u32_const(8, 0),
    ];
    ops.extend(daz_prelude(SSE_SCALAR_DAZ, bits));
    ops.extend(daz_lanes(SSE_SCALAR_DAZ, bits));
    ops.extend([
        cmp_tree(2, bits, SSE_SCALAR, Table::Legacy),
        MicroOpRef::Sext {
            dst: 6,
            a: 5,
            w: lit(bits),
        },
        MicroOpRef::VInsert {
            dst: 7,
            vec: 0,
            elem: 6,
            lane: lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 7 },
    ]);
    // The fold's bindings are unpinned: the allocator fills the hole at slot 2
    // before continuing above the highest pin.
    ops.extend(mxcsr_fold_at(8, &[2, 22, 23, 24, 25, 26, 27, 28, 29]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(30, &ops)))
}

/// `head`, then `daz`, then `tail`.
fn spliced(
    head: Vec<MicroOpRef<'static>>,
    daz: Vec<MicroOpRef<'static>>,
    tail: Vec<MicroOpRef<'static>>,
) -> &'static [MicroOpRef<'static>] {
    let mut ops = head;
    ops.extend(daz);
    ops.extend(tail);
    leak_ops(ops)
}

fn expected_vex_packed(bits: i64, log2_lanes: i64) -> String {
    let lanes = || {
        vec![
            MicroOpRef::VExtract {
                dst: 3,
                vec: 0,
                lane: lane(),
                elem_bits: lit(bits),
            },
            MicroOpRef::VExtract {
                dst: 4,
                vec: 1,
                lane: lane(),
                elem_bits: lit(bits),
            },
        ]
    };
    let vex_body = spliced(
        lanes(),
        daz_lanes(VEX_PACKED_DAZ, bits),
        vec![
            vcmp_tree(3, bits, VEX_PACKED),
            MicroOpRef::Sext {
                dst: 6,
                a: 5,
                w: lit(bits),
            },
            MicroOpRef::VInsert {
                dst: 2,
                vec: 2,
                elem: 6,
                lane: lane(),
            },
        ],
    );
    let vex = spliced(
        vec![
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
            u32_const(11, 0),
        ],
        daz_prelude(VEX_PACKED_DAZ, bits),
        vec![
            MicroOpRef::Unroll {
                count: shr(width(1), lit(log2_lanes)),
                body: vex_body,
            },
            MicroOpRef::WriteOp { op: 0, src: 2 },
            sae_guarded_fold_at(11, &[15, 16, 17, 18, 29, 30, 31, 32, 33]),
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ],
    );

    let evex_body = spliced(
        lanes(),
        daz_lanes(VEX_PACKED_DAZ, bits),
        vec![
            // A masked-off lane is not compared, so it raises nothing: `raised`
            // is snapshotted here and restored below unless k1[lane] is set.
            MicroOpRef::Snapshot {
                dst: 15,
                a: 11,
                w: lit(32),
            },
            vcmp_tree(3, bits, VEX_PACKED),
            MicroOpRef::Zext {
                dst: 6,
                a: 5,
                w: lit(64),
            },
            MicroOpRef::Const {
                dst: 7,
                val: lane(),
                w: lit(64),
            },
            MicroOpRef::BinOp {
                dst: 8,
                op: archsem_core::BinOp::Shl,
                a: 6,
                b: 7,
                w: lit(64),
            },
            MicroOpRef::BinOp {
                dst: 2,
                op: archsem_core::BinOp::Or,
                a: 2,
                b: 8,
                w: lit(64),
            },
            MicroOpRef::BinOp {
                dst: 16,
                op: archsem_core::BinOp::LShr,
                a: 10,
                b: 7,
                w: lit(64),
            },
            MicroOpRef::Trunc {
                dst: 17,
                a: 16,
                w: lit(1),
            },
            MicroOpRef::Select {
                dst: 11,
                cond: 17,
                a: 11,
                b: 15,
            },
        ],
    );
    let evex = spliced(
        vec![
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
                        dst: 9,
                        op: 2,
                        w: lit(bits),
                    },
                    MicroOpRef::VBroadcast {
                        dst: 1,
                        scalar: 9,
                        elem_bits: lit(bits),
                        lanes: shr(width(1), lit(log2_lanes)),
                    },
                ]),
                els: leak_ops(vec![MicroOpRef::ReadOp {
                    dst: 1,
                    op: 2,
                    w: width(1),
                }]),
            },
            MicroOpRef::ReadWriteMask {
                dst: 10,
                w: lit(64),
            },
            MicroOpRef::Const {
                dst: 2,
                val: lit(0),
                w: lit(64),
            },
            u32_const(11, 0),
        ],
        daz_prelude(VEX_PACKED_DAZ, bits),
        vec![
            MicroOpRef::Unroll {
                count: shr(width(1), lit(log2_lanes)),
                body: evex_body,
            },
            // A masked-off lane writes 0 to the K destination.
            MicroOpRef::BinOp {
                dst: 2,
                op: archsem_core::BinOp::And,
                a: 2,
                b: 10,
                w: lit(64),
            },
            MicroOpRef::WriteOp { op: 0, src: 2 },
            sae_guarded_fold_at(11, &[18, 29, 30, 31, 32, 33, 34, 35, 36]),
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ],
    );

    // Each arm ends in its own terminal, so each carries its own fold.
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
        then: vex,
        els: evex,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(37, &ops)))
}

fn expected_vex_scalar(bits: i64) -> String {
    let vex = spliced(
        vec![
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
                dst: 3,
                vec: 0,
                lane: lit(0),
                elem_bits: lit(bits),
            },
            MicroOpRef::VExtract {
                dst: 4,
                vec: 1,
                lane: lit(0),
                elem_bits: lit(bits),
            },
            u32_const(16, 0),
        ],
        {
            let mut daz = daz_prelude(VEX_SCALAR_DAZ, bits);
            daz.extend(daz_lanes(VEX_SCALAR_DAZ, bits));
            daz
        },
        vec![
            vcmp_tree(3, bits, VEX_SCALAR),
            MicroOpRef::Sext {
                dst: 6,
                a: 5,
                w: lit(bits),
            },
            MicroOpRef::VInsert {
                dst: 7,
                vec: 0,
                elem: 6,
                lane: lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: 7 },
            sae_guarded_fold_at(16, &[2, 30, 31, 32, 33, 34, 35, 36, 37]),
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ],
    );

    let guarded_source = leak_ops(vec![
        MicroOpRef::EffAddr { dst: 13, op: 2 },
        MicroOpRef::LoadCond {
            dst: 4,
            addr: 13,
            cond: 12,
            w: lit(bits),
        },
    ]);
    let guarded_register = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: lit(128),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lit(0),
            elem_bits: lit(bits),
        },
    ]);
    let guarded = MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(2),
        then: guarded_source,
        els: guarded_register,
    };
    let evex = spliced(
        vec![
            MicroOpRef::ReadOp {
                dst: 0,
                op: 1,
                w: lit(128),
            },
            MicroOpRef::ReadWriteMask { dst: 8, w: lit(64) },
            MicroOpRef::Const {
                dst: 9,
                val: lit(1),
                w: lit(64),
            },
            MicroOpRef::BinOp {
                dst: 10,
                op: archsem_core::BinOp::And,
                a: 8,
                b: 9,
                w: lit(64),
            },
            MicroOpRef::Const {
                dst: 11,
                val: lit(0),
                w: lit(64),
            },
            MicroOpRef::Cmp {
                dst: 12,
                op: CmpOp::Ne,
                a: 10,
                b: 11,
            },
            MicroOpRef::VExtract {
                dst: 3,
                vec: 0,
                lane: lit(0),
                elem_bits: lit(bits),
            },
            guarded,
            u32_const(16, 0),
        ],
        {
            let mut daz = daz_prelude(VEX_SCALAR_DAZ, bits);
            daz.extend(daz_lanes(VEX_SCALAR_DAZ, bits));
            daz
        },
        vec![
            vcmp_tree(3, bits, VEX_SCALAR),
            // A masked-off lane 0 is not compared, so it raises nothing.
            u32_const(2, 0),
            MicroOpRef::Select {
                dst: 16,
                cond: 12,
                a: 16,
                b: 2,
            },
            MicroOpRef::Const {
                dst: 14,
                val: lit(0),
                w: lit(1),
            },
            MicroOpRef::Select {
                dst: 15,
                cond: 12,
                a: 5,
                b: 14,
            },
            MicroOpRef::Zext {
                dst: 6,
                a: 15,
                w: lit(64),
            },
            MicroOpRef::WriteOp { op: 0, src: 6 },
            sae_guarded_fold_at(16, &[30, 31, 32, 33, 34, 35, 36, 37, 38]),
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ],
    );

    // Each arm ends in its own terminal, so each carries its own fold.
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
        then: vex,
        els: evex,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(39, &ops)))
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn fp_compare_family_reproduces_checked_in_generated_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/fp_compare_family.asem"))
        .expect("read fp_compare_family.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/fp_compare_family_programs.rs"),
    )
    .expect("read fp_compare_family_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "fp_compare_family.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "fp_compare_family.asem",
            &root.join("semantics/x86/fp_compare_family.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("fp_compare_family.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated fp compare module is stale; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_route_preserves_the_exact_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/fp_compare_family.asem"))
        .expect("read fp_compare_family.asem");
    let unit = archsem_lang::compile_with_loader(
        "fp_compare_family.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "fp_compare_family.asem",
            &root.join("semantics/x86/fp_compare_family.asem"),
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
