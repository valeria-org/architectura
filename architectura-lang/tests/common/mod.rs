//! Shared expectations for the parity tests.
//!
//! The MXCSR status fold is spliced into every program that models IEEE
//! exceptions, through the `accumulate_mxcsr_status` fragment. An exact-stream
//! parity test has to spell out what it expects that fragment to lower to, and
//! five conversion families plus the lane-special family expect the same
//! fourteen micro-ops at different slot offsets — so it is written once here,
//! independently of the Asem source, which is the point of a parity test.

#![allow(dead_code)]

use architectura_core::vm::{ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{BinOp, RegisterId};

pub const MXCSR: RegisterId = RegisterId::system(512, 0);

/// The lowering of `expand accumulate_mxcsr_status`.
///
/// `raised` is the slot holding the accumulated neutral `FpExceptionFlags`;
/// `base` is the first slot the fragment's own nine bindings may use. The fold
/// permutes the neutral layout into MXCSR's — INVALID stays at IE, the
/// DIVIDE_BY_ZERO..INEXACT run shifts up one to ZE..PE, SUBNORMAL_INPUT shifts
/// down four to DE — and ORs the result into the register, because the flags
/// are sticky.
pub fn mxcsr_fold(raised: u16, base: u16) -> Vec<MicroOpRef<'static>> {
    let (one, four, mid, sub) = (base, base + 1, base + 2, base + 3);
    let (invalid, middle, denormal) = (base + 4, base + 5, base + 6);
    let (folded, status) = (base + 7, base + 8);
    vec![
        u32_const(one, 1),
        u32_const(four, 4),
        u32_const(mid, 30),
        u32_const(sub, 32),
        u32_binop(invalid, BinOp::And, raised, one),
        u32_binop(middle, BinOp::And, raised, mid),
        u32_binop(middle, BinOp::Shl, middle, one),
        u32_binop(denormal, BinOp::And, raised, sub),
        u32_binop(denormal, BinOp::LShr, denormal, four),
        u32_binop(folded, BinOp::Or, invalid, middle),
        u32_binop(folded, BinOp::Or, folded, denormal),
        MicroOpRef::ReadReg {
            dst: status,
            reg: RegRef::Named(MXCSR),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(status, BinOp::Or, status, folded),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(MXCSR),
            src: status,
            w: ImmExprRef::Lit(32),
        },
    ]
}

/// How many slots [`mxcsr_fold`] binds beyond `base`.
pub const MXCSR_FOLD_SLOTS: u16 = 9;

pub const fn u32_const(dst: u16, val: i64) -> MicroOpRef<'static> {
    MicroOpRef::Const {
        dst,
        val: ImmExprRef::Lit(val),
        w: ImmExprRef::Lit(32),
    }
}

pub const fn u32_binop(dst: u16, op: BinOp, a: u16, b: u16) -> MicroOpRef<'static> {
    MicroOpRef::BinOp {
        dst,
        op,
        a,
        b,
        w: ImmExprRef::Lit(32),
    }
}

/// `(magnitude mask, smallest normal)` as the programs spell them for a
/// binary16/32/64 operand: `mask(elem_bits - 1)` and `shl(1, mant_bits)`.
fn daz_constants(elem_bits: i64) -> (ImmExprRef<'static>, ImmExprRef<'static>) {
    use ImmExprRef::{Lit, Mask, Shl, Sub};
    match elem_bits {
        16 => (Mask(&Sub(&Lit(16), &Lit(1))), Shl(&Lit(1), &Lit(10))),
        32 => (Mask(&Sub(&Lit(32), &Lit(1))), Shl(&Lit(1), &Lit(23))),
        64 => (Mask(&Sub(&Lit(64), &Lit(1))), Shl(&Lit(1), &Lit(52))),
        other => panic!("no binary floating-point format is {other} bits wide"),
    }
}

/// The MXCSR.DAZ prelude of the compare, MIN/MAX and exact/truncating
/// conversion programs, binding six slots from `base`: the MXCSR read, the
/// shift count, the shifted word, the one-bit DAZ flag (bit 6), the magnitude
/// mask `mask(elem_bits - 1)` and the smallest normal `1 << mant_bits`.
pub fn daz_prelude(base: u16, elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    let (magnitude, min_normal) = daz_constants(elem_bits);
    vec![
        MicroOpRef::ReadReg {
            dst: base,
            reg: RegRef::Named(MXCSR),
            w: ImmExprRef::Lit(32),
        },
        u32_const(base + 1, 6),
        u32_binop(base + 2, BinOp::LShr, base, base + 1),
        MicroOpRef::Trunc {
            dst: base + 3,
            a: base + 2,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Const {
            dst: base + 4,
            val: magnitude,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: base + 5,
            val: min_normal,
            w: ImmExprRef::Lit(elem_bits),
        },
    ]
}

/// The per-operand DAZ flush that follows [`daz_prelude`] (same `base`): the
/// operand in `value` is replaced by its signed zero when DAZ is set and its
/// magnitude is below the smallest normal, using slots `base + 6 ..= base + 9`.
pub fn daz_flush(value: u16, base: u16, elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    daz_flush_at(value, base, base + 6, elem_bits)
}

/// [`daz_flush`] whose four scratch bindings start at `first` rather than
/// directly after the prelude.
pub fn daz_flush_at(value: u16, base: u16, first: u16, elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    let (daz, magnitude_mask, min_normal) = (base + 3, base + 4, base + 5);
    let (magnitude, tiny, flush, zero) = (first, first + 1, first + 2, first + 3);
    let w = ImmExprRef::Lit(elem_bits);
    vec![
        MicroOpRef::BinOp {
            dst: magnitude,
            op: BinOp::And,
            a: value,
            b: magnitude_mask,
            w,
        },
        MicroOpRef::Cmp {
            dst: tiny,
            op: architectura_core::CmpOp::ULt,
            a: magnitude,
            b: min_normal,
        },
        MicroOpRef::BinOp {
            dst: flush,
            op: BinOp::And,
            a: tiny,
            b: daz,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::BinOp {
            dst: zero,
            op: BinOp::Xor,
            a: value,
            b: magnitude,
            w,
        },
        MicroOpRef::Select {
            dst: value,
            cond: flush,
            a: zero,
            b: value,
        },
    ]
}

/// The whole-vector MXCSR.DAZ prelude of the packed MIN/MAX and truncating
/// conversion programs, binding nine slots from `base`: the MXCSR read, shift
/// count, shifted word, one-bit DAZ flag, that flag sign-extended to `width`,
/// the per-lane magnitude mask and smallest normal, and both broadcast across
/// `lanes` lanes of `elem_bits`.
pub fn daz_prelude_packed(
    base: u16,
    elem_bits: i64,
    lanes: ImmExprRef<'static>,
    width: ImmExprRef<'static>,
) -> Vec<MicroOpRef<'static>> {
    let (magnitude, min_normal) = daz_constants(elem_bits);
    let e = ImmExprRef::Lit(elem_bits);
    let mut ops = vec![
        MicroOpRef::ReadReg {
            dst: base,
            reg: RegRef::Named(MXCSR),
            w: ImmExprRef::Lit(32),
        },
        u32_const(base + 1, 6),
        u32_binop(base + 2, BinOp::LShr, base, base + 1),
        MicroOpRef::Trunc {
            dst: base + 3,
            a: base + 2,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Sext {
            dst: base + 4,
            a: base + 3,
            w: width,
        },
        MicroOpRef::Const {
            dst: base + 5,
            val: magnitude,
            w: e,
        },
        MicroOpRef::Const {
            dst: base + 6,
            val: min_normal,
            w: e,
        },
    ];
    ops.push(MicroOpRef::VBroadcast {
        dst: base + 7,
        scalar: base + 5,
        elem_bits: e,
        lanes,
    });
    ops.push(MicroOpRef::VBroadcast {
        dst: base + 8,
        scalar: base + 6,
        elem_bits: e,
        lanes,
    });
    ops
}

/// The per-vector flush that follows [`daz_prelude_packed`] (same `base`):
/// every lane of `value` whose magnitude is below the smallest normal has its
/// magnitude bits cleared when DAZ is set. Binds `first ..= first + 4`; the
/// flushed vector is in `first + 4`.
pub fn daz_flush_packed(
    value: u16,
    base: u16,
    first: u16,
    elem_bits: i64,
    lanes: ImmExprRef<'static>,
    width: ImmExprRef<'static>,
) -> Vec<MicroOpRef<'static>> {
    let (daz_all, magnitude_mask, min_normal) = (base + 4, base + 7, base + 8);
    let (magnitude, tiny, flush, cleared, out) =
        (first, first + 1, first + 2, first + 3, first + 4);
    vec![
        MicroOpRef::BinOp {
            dst: magnitude,
            op: BinOp::And,
            a: value,
            b: magnitude_mask,
            w: width,
        },
        MicroOpRef::VecCompare {
            dst: tiny,
            pred: architectura_core::CmpOp::ULt,
            a: magnitude,
            b: min_normal,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::BinOp {
            dst: flush,
            op: BinOp::And,
            a: tiny,
            b: daz_all,
            w: width,
        },
        MicroOpRef::BinOp {
            dst: cleared,
            op: BinOp::And,
            a: magnitude,
            b: flush,
            w: width,
        },
        MicroOpRef::BinOp {
            dst: out,
            op: BinOp::Xor,
            a: value,
            b: cleared,
            w: width,
        },
    ]
}

use architectura_core::vm::BuildPred;

fn leak(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

/// The `static if has_embedded_rounding` split, with the MXCSR.RC arm folding
/// its status into `raised` and the `{er}` arm folding nothing.
///
/// EVEX.b static rounding implies SAE: the operation raises no exception and
/// leaves MXCSR alone, so only the dynamic-rounding arm has a status to bind.
pub fn rounding_split_folding(
    embedded: MicroOpRef<'static>,
    dynamic: MicroOpRef<'static>,
    raised: u16,
    step: u16,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::HasEmbeddedRounding,
        then: leak(vec![embedded]),
        els: leak(vec![dynamic, u32_binop(raised, BinOp::Or, raised, step)]),
    }
}

/// The `lane_status_gate` fragment of the packed conversion units: `gated`
/// (slot 19) is the lane's `step` when bit `lane` of `write_mask` is set, else
/// `quiet` — an element the write mask disables is not converted, so it raises
/// nothing. The fragment pins slots 16..19.
pub fn lane_status_gate(write_mask: u16, step: u16, quiet: u16) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: 16,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 17,
            op: BinOp::LShr,
            a: write_mask,
            b: 16,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 18,
            a: 17,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Select {
            dst: 19,
            cond: 18,
            a: step,
            b: quiet,
        },
    ]
}

/// [`rounding_split_folding`] whose MXCSR.RC arm folds its status through the
/// write-mask `gate` ops, which leave the gated status in `gated`.
pub fn rounding_split_gated(
    embedded: MicroOpRef<'static>,
    dynamic: MicroOpRef<'static>,
    raised: u16,
    gate: Vec<MicroOpRef<'static>>,
    gated: u16,
) -> MicroOpRef<'static> {
    let mut els = vec![dynamic];
    els.extend(gate);
    els.push(u32_binop(raised, BinOp::Or, raised, gated));
    MicroOpRef::StaticIf {
        pred: BuildPred::HasEmbeddedRounding,
        then: leak(vec![embedded]),
        els: leak(els),
    }
}

/// The trailing fold, which runs only when exceptions are not suppressed.
///
/// The predicate is `SuppressAllExceptions`, not `HasEmbeddedRounding`: `{er}`
/// implies SAE but a bare `{sae}` encoding suppresses exceptions without any
/// static rounding, and both must skip the fold.
pub fn sae_guarded_fold(raised: u16, base: u16) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::SuppressAllExceptions,
        then: &[],
        els: leak(mxcsr_fold(raised, base)),
    }
}

/// The fold with explicitly numbered slots and no suppression guard.
///
/// Same reason as [`sae_guarded_fold_at`]: a body whose pins leave gaps has the
/// allocator fill those first.
pub fn mxcsr_fold_at(raised: u16, slots: &[u16; 9]) -> Vec<MicroOpRef<'static>> {
    let [one, four, mid, sub, invalid, middle, denormal, folded, status] = *slots;
    vec![
        u32_const(one, 1),
        u32_const(four, 4),
        u32_const(mid, 30),
        u32_const(sub, 32),
        u32_binop(invalid, BinOp::And, raised, one),
        u32_binop(middle, BinOp::And, raised, mid),
        u32_binop(middle, BinOp::Shl, middle, one),
        u32_binop(denormal, BinOp::And, raised, sub),
        u32_binop(denormal, BinOp::LShr, denormal, four),
        u32_binop(folded, BinOp::Or, invalid, middle),
        u32_binop(folded, BinOp::Or, folded, denormal),
        MicroOpRef::ReadReg {
            dst: status,
            reg: RegRef::Named(MXCSR),
            w: ImmExprRef::Lit(32),
        },
        u32_binop(status, BinOp::Or, status, folded),
        MicroOpRef::WriteReg {
            reg: RegRef::Named(MXCSR),
            src: status,
            w: ImmExprRef::Lit(32),
        },
    ]
}

/// The trailing fold with explicitly numbered slots.
///
/// The fold's nine bindings are unpinned, so in a body whose pins leave gaps
/// the allocator fills those gaps first rather than continuing past the highest
/// pin. `slots` lists the nine indices in the order the fragment binds them:
/// one, four, mid, sub, invalid, middle, denormal, folded, status.
pub fn sae_guarded_fold_at(raised: u16, slots: &[u16; 9]) -> MicroOpRef<'static> {
    let [one, four, mid, sub, invalid, middle, denormal, folded, status] = *slots;
    MicroOpRef::StaticIf {
        pred: BuildPred::SuppressAllExceptions,
        then: &[],
        els: leak(vec![
            u32_const(one, 1),
            u32_const(four, 4),
            u32_const(mid, 30),
            u32_const(sub, 32),
            u32_binop(invalid, BinOp::And, raised, one),
            u32_binop(middle, BinOp::And, raised, mid),
            u32_binop(middle, BinOp::Shl, middle, one),
            u32_binop(denormal, BinOp::And, raised, sub),
            u32_binop(denormal, BinOp::LShr, denormal, four),
            u32_binop(folded, BinOp::Or, invalid, middle),
            u32_binop(folded, BinOp::Or, folded, denormal),
            MicroOpRef::ReadReg {
                dst: status,
                reg: RegRef::Named(MXCSR),
                w: ImmExprRef::Lit(32),
            },
            u32_binop(status, BinOp::Or, status, folded),
            MicroOpRef::WriteReg {
                reg: RegRef::Named(MXCSR),
                src: status,
                w: ImmExprRef::Lit(32),
            },
        ]),
    }
}
