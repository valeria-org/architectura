//! Shared expectations for the parity tests.
//!
//! The MXCSR status fold is spliced into every program that models IEEE
//! exceptions, through the `accumulate_mxcsr_status` fragment. An exact-stream
//! parity test has to spell out what it expects that fragment to lower to, and
//! five conversion families plus the lane-special family expect the same
//! fourteen micro-ops at different slot offsets — so it is written once here,
//! independently of the Asem source, which is the point of a parity test. The
//! same goes for the `daz(MXCSR)` qualifier's flush and for the EVEX packed
//! lane-by-lane conversion shapes the unsigned-dword and wide units share.

#![allow(dead_code)]

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{BinOp, RegisterId};
use architectura_lang::{CompiledUnit, FileLoader, LoadedSource, RegisterEnv, SourceLoader};
use std::path::Path;

/// Compile the arithmetic body for comparison with a handwritten stream
/// that assumes vector state is enabled and memory accesses are permitted.
pub fn compile_with_avx_enabled(path: &Path, source: &str) -> CompiledUnit {
    struct EnabledAvx(FileLoader);

    impl SourceLoader for EnabledAvx {
        fn load(&self, importer: &str, path: &str) -> Result<LoadedSource, String> {
            let mut source = self.0.load(importer, path)?;
            if path == "avx_activation.asem" {
                source.text = concat!(
                    "language asem 1.0;\n",
                    "module x86.avx_activation;\n",
                    "fragment avx_require_state(avx512: const) {}\n",
                    "fragment sse_require_state() {}\n",
                    "fragment sse_require_aligned_source() {}\n"
                )
                .to_owned();
            } else if path == "masked_store.asem" {
                source.text = concat!(
                    "language asem 1.0;\n",
                    "module x86.masked_store;\n",
                    "fragment probe_masked_store(address: value, mask_bits: value, lanes: const, ",
                    "element_bytes: const, dense: const) {}\n"
                )
                .to_owned();
            }
            Ok(source)
        }
    }

    let name = path.file_name().unwrap().to_str().unwrap();
    let loader = EnabledAvx(FileLoader::new(name, path));
    architectura_lang::compile_with_loader(name, source, &RegisterEnv::new(), &loader)
        .unwrap_or_else(|diagnostics| panic!("{name} must compile:\n{}", diagnostics.render()))
}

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
/// operand in `value` is replaced in place by its signed zero when DAZ is set
/// and its magnitude is below the smallest normal, using the four scratch
/// slots `first ..= first + 3`.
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

/// The read of MXCSR.DAZ the compiler emits for a `daz(MXCSR)` qualifier,
/// binding `base ..= base + 3`: the MXCSR read, the shift count 6, the shifted
/// word and the one-bit DAZ flag (bit 6) in `base + 3`.
pub fn daz_bit(base: u16) -> Vec<MicroOpRef<'static>> {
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
    ]
}

/// The flush a `daz(MXCSR)` qualifier applies to one binary16/32/64 operand
/// in `value`, given the DAZ flag in `daz`. Binds `first ..= first + 6`: the
/// magnitude mask and smallest normal (folded to literals), the magnitude, the
/// tiny test, the flush predicate, the signed zero, and the flushed operand in
/// `first + 6`, which the qualified operation then consumes.
pub fn daz_qualifier_flush(
    value: u16,
    daz: u16,
    first: u16,
    elem_bits: i64,
) -> Vec<MicroOpRef<'static>> {
    let (magnitude_mask, min_normal) = match elem_bits {
        16 => (0x7fff, 1 << 10),
        32 => (0x7fff_ffff, 1 << 23),
        64 => (i64::MAX, 1 << 52),
        other => panic!("no binary floating-point format is {other} bits wide"),
    };
    let w = ImmExprRef::Lit(elem_bits);
    vec![
        MicroOpRef::Const {
            dst: first,
            val: ImmExprRef::Lit(magnitude_mask),
            w,
        },
        MicroOpRef::Const {
            dst: first + 1,
            val: ImmExprRef::Lit(min_normal),
            w,
        },
        MicroOpRef::BinOp {
            dst: first + 2,
            op: BinOp::And,
            a: value,
            b: first,
            w,
        },
        MicroOpRef::Cmp {
            dst: first + 3,
            op: architectura_core::CmpOp::ULt,
            a: first + 2,
            b: first + 1,
        },
        MicroOpRef::BinOp {
            dst: first + 4,
            op: BinOp::And,
            a: first + 3,
            b: daz,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::BinOp {
            dst: first + 5,
            op: BinOp::Xor,
            a: value,
            b: first + 2,
            w,
        },
        MicroOpRef::Select {
            dst: first + 6,
            cond: first + 4,
            a: first + 5,
            b: value,
        },
    ]
}

/// [`daz_bit`] then [`daz_qualifier_flush`] back to back, as a scalar
/// `daz(MXCSR)` operation lowers: the flag at `base + 3`, the flushed operand
/// at `base + 10`.
pub fn daz_qualified(value: u16, base: u16, elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    let mut ops = daz_bit(base);
    ops.extend(daz_qualifier_flush(value, base + 3, base + 4, elem_bits));
    ops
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
/// (`first + 3`) is the lane's `step` when bit `lane` of `write_mask` is set,
/// else `quiet` — an element the write mask disables is not converted, so it
/// raises nothing. The fragment binds `first ..= first + 3`; its one-bit lane
/// predicate is `first + 2`.
pub fn lane_status_gate(
    write_mask: u16,
    step: u16,
    quiet: u16,
    first: u16,
) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: first,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: first + 1,
            op: BinOp::LShr,
            a: write_mask,
            b: first,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: first + 2,
            a: first + 1,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Select {
            dst: first + 3,
            cond: first + 2,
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

// ───────────── EVEX packed lane-by-lane conversions ─────────────
//
// The unsigned-dword and wide (qword) conversion units share one lowering
// shape per kind of route. Slots are allocated lowest-free-first and a
// fragment's scratch slots are released when it returns, so the numbering
// below follows binding order.

fn leak_one<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

/// A lane-by-lane FP conversion: `(dst, a, status, round)` to the micro-op.
pub type Convert = fn(u16, u16, Option<u16>, architectura_core::RoundSrc) -> MicroOpRef<'static>;

/// EVEX `{1toN}`: the source (slot 0) is either one `elem_bits` element
/// (slot 1) splatted across `lanes`, or a plain read spanning exactly `lanes`
/// elements.
pub fn evex_broadcast_read(elem_bits: i64, lanes: ImmExprRef<'static>) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::HasBroadcast,
        then: leak(vec![
            MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VBroadcast {
                dst: 0,
                scalar: 1,
                elem_bits: ImmExprRef::Lit(elem_bits),
                lanes,
            },
        ]),
        els: leak(vec![MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Mul(leak_one(ImmExprRef::Lit(elem_bits)), leak_one(lanes)),
        }]),
    }
}

/// The zero result (slot 2), status accumulator (3), write mask (4) and the
/// gate's quiet zero (5) a same-width route binds before its lane loop.
fn same_width_prelude() -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
        MicroOpRef::ReadWriteMask {
            dst: 4,
            w: ImmExprRef::Lit(64),
        },
        u32_const(5, 0),
    ]
}

fn same_width_tail(
    body: Vec<MicroOpRef<'static>>,
    elem_out: i64,
    lanes: ImmExprRef<'static>,
    fold: &[u16; 9],
    slots: u16,
    elem_in: i64,
) -> architectura_core::SemProgram {
    let mut ops = vec![evex_broadcast_read(elem_in, lanes)];
    ops.extend(same_width_prelude());
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: leak(body),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_out),
            lanes,
        },
        sae_guarded_fold_at(3, fold),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    crate::x86_parity::handwritten(slots, &ops)
}

/// A same-width rounding route: per lane, the element (slot 6) converts into
/// slot 7 by the encoded RC (`embedded`) or by MXCSR.RC; only the latter
/// raises, and its status (8) is gated by the lane's mask bit (9..12) before it
/// is accumulated. The fold reuses the gate's released slots 9..11 and
/// continues past the still-bound 12.
pub fn same_width_round(
    convert: Convert,
    embedded: architectura_core::RoundSrc,
    elem_in: i64,
    elem_out: i64,
    lanes: ImmExprRef<'static>,
) -> architectura_core::SemProgram {
    let body = vec![
        MicroOpRef::VExtract {
            dst: 6,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_in),
        },
        rounding_split_gated(
            convert(7, 6, None, embedded),
            convert(
                7,
                6,
                Some(8),
                architectura_core::RoundSrc::ControlReg(MXCSR),
            ),
            3,
            lane_status_gate(4, 8, 5, 9),
            12,
        ),
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 7,
            lane: ImmExprRef::Lane,
        },
    ];
    same_width_tail(
        body,
        elem_out,
        lanes,
        &[9, 10, 11, 13, 14, 15, 16, 17, 18],
        19,
        elem_in,
    )
}

/// A same-width truncating route: one exact toward-zero conversion per lane
/// into slot 7. Its `daz(MXCSR)` qualifier flushes the element first (flag in
/// 8..11, flushed element in 18), and the status (19) is gated by the lane's
/// mask bit (20..23). A truncating convert has no `{er}` encoding; `{sae}`
/// still skips the fold, which reuses the gate's released slots.
pub fn same_width_trunc(
    convert: Convert,
    elem_in: i64,
    elem_out: i64,
    lanes: ImmExprRef<'static>,
) -> architectura_core::SemProgram {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 6,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(elem_in),
    }];
    body.extend(daz_bit(8));
    body.extend(daz_qualifier_flush(6, 11, 12, elem_in));
    body.push(convert(
        7,
        18,
        Some(19),
        architectura_core::RoundSrc::Static(architectura_core::RoundMode::Zero),
    ));
    body.extend(lane_status_gate(4, 19, 5, 20));
    body.push(u32_binop(3, BinOp::Or, 3, 23));
    body.push(MicroOpRef::VInsert {
        dst: 2,
        vec: 2,
        elem: 7,
        lane: ImmExprRef::Lane,
    });
    same_width_tail(
        body,
        elem_out,
        lanes,
        &[20, 21, 22, 24, 25, 26, 27, 28, 29],
        30,
        elem_in,
    )
}

/// The merge source of a narrowing route's hand-applied `{k}` tail, in
/// `old_dest`: zero under zeroing-masking or without a write mask, else the
/// old destination.
pub fn narrow_merge_source(old_dest: u16) -> MicroOpRef<'static> {
    let zero = MicroOpRef::Const {
        dst: old_dest,
        val: ImmExprRef::Lit(0),
        w: ImmExprRef::OperandWidth(0),
    };
    MicroOpRef::StaticIf {
        pred: BuildPred::HasWriteMask,
        then: leak(vec![MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: leak(vec![zero]),
            els: leak(vec![MicroOpRef::ReadOp {
                dst: old_dest,
                op: 0,
                w: ImmExprRef::OperandWidth(0),
            }]),
        }]),
        els: leak(vec![zero]),
    }
}

/// The per-lane `{k}` tail of a narrowing route: under a write mask, select
/// the converted `value` against lane `j` of the merge source `old_dest`
/// (extracted into `merged - 1`) under the lane predicate `active`; without
/// one, take `value` as is. The lane lands in the zero-seeded full-width
/// result (slot 2), so lanes at or above KL keep the seed's zero (the required
/// unconditional zeroing).
pub fn narrow_lane_merge(
    value: u16,
    old_dest: u16,
    active: u16,
    merged: u16,
) -> [MicroOpRef<'static>; 2] {
    [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: leak(vec![
                MicroOpRef::VExtract {
                    dst: merged - 1,
                    vec: old_dest,
                    lane: ImmExprRef::Lane,
                    elem_bits: ImmExprRef::Lit(32),
                },
                MicroOpRef::Select {
                    dst: merged,
                    cond: active,
                    a: value,
                    b: merged - 1,
                },
            ]),
            els: leak(vec![MicroOpRef::Snapshot {
                dst: merged,
                a: value,
                w: ImmExprRef::Lit(32),
            }]),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: merged,
            lane: ImmExprRef::Lane,
        },
    ]
}

/// A narrowing (64-bit lane to 32-bit lane) rounding route: the lane's mask
/// bit (slots 8..10) is computed before the conversion (slot 11) so its status
/// (12) can be gated by it, then the hand-applied mask tail merges against the
/// merge source (slot 3).
pub fn narrow_round(
    convert: Convert,
    embedded: architectura_core::RoundSrc,
    lanes: ImmExprRef<'static>,
) -> architectura_core::SemProgram {
    let mut body = vec![
        MicroOpRef::VExtract {
            dst: 7,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::LShr,
            a: 4,
            b: 8,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 10,
            a: 9,
            w: ImmExprRef::Lit(1),
        },
        rounding_split_gated(
            convert(11, 7, None, embedded),
            convert(
                11,
                7,
                Some(12),
                architectura_core::RoundSrc::ControlReg(MXCSR),
            ),
            5,
            vec![MicroOpRef::Select {
                dst: 13,
                cond: 10,
                a: 12,
                b: 6,
            }],
            13,
        ),
    ];
    body.extend(narrow_lane_merge(11, 3, 10, 15));
    let ops = [
        evex_broadcast_read(64, lanes),
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        narrow_merge_source(3),
        MicroOpRef::ReadWriteMask {
            dst: 4,
            w: ImmExprRef::Lit(64),
        },
        u32_const(5, 0),
        u32_const(6, 0),
        MicroOpRef::Unroll {
            count: lanes,
            body: leak(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        sae_guarded_fold(5, 16),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    crate::x86_parity::handwritten(25, &ops)
}

/// A narrowing truncating route: one exact conversion per lane (slot 8) of the
/// `daz(MXCSR)`-flushed element (flag 9..12, flushed element 19), its status
/// (20) gated by the lane's mask bit (21..24), then the hand-applied mask
/// tail, which reuses the gate's lane predicate (23).
pub fn narrow_trunc(convert: Convert, lanes: ImmExprRef<'static>) -> architectura_core::SemProgram {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 7,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    body.extend(daz_bit(9));
    body.extend(daz_qualifier_flush(7, 12, 13, 64));
    body.push(convert(
        8,
        19,
        Some(20),
        architectura_core::RoundSrc::Static(architectura_core::RoundMode::Zero),
    ));
    body.extend(lane_status_gate(6, 20, 4, 21));
    body.push(u32_binop(3, BinOp::Or, 3, 24));
    body.extend(narrow_lane_merge(8, 5, 23, 26));
    let ops = [
        evex_broadcast_read(64, lanes),
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
        u32_const(4, 0),
        narrow_merge_source(5),
        MicroOpRef::ReadWriteMask {
            dst: 6,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: leak(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        sae_guarded_fold(3, 27),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    crate::x86_parity::handwritten(36, &ops)
}
