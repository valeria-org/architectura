//! Every x86 floating-point operation that rounds must name where its rounding
//! mode comes from.
//!
//! `VecFpBinOp`, `FpBinOp`, `VecFpUnary`, `FpUnary`, `VecFpFma`, and `FpFma`
//! carry no `RoundSrc` at all. An arithmetic op reaching one of them records no
//! read of MXCSR, so the program's effect summary — documented as a
//! conservative *may*-effect set — omits a dependency the instruction really
//! has. That is the unsound direction: a consumer may conclude an `LDMXCSR` is
//! dead and delete it, or reorder it across the arithmetic it controls.
//!
//! The rounding-free ops are still correct for operations that do not round:
//! `min`/`max` select one of their operands, comparisons produce a mask, and
//! `abs`/`neg` only touch the sign bit. This test allows exactly those.
//!
//! 3DNow! is the one family exempt as a whole: it computes in the MMX register
//! file, has no control or status word, and AMD specifies a fixed
//! round-to-nearest with no IEEE exception reporting, so there is no rounding
//! source to name; `mmx.asem` records that in the source. Its arithmetic
//! (PFADD, PFMUL, ...) rounds by a static `round(static nearest)`, which names
//! its source.
//!
//! The second audit covers embedded rounding. Every decoder identity that
//! admits `{er}` is encoded with a static rounding mode, decoded and resolved
//! exactly as lifting resolves it, and the program path that instruction takes
//! must round by the encoded RC: each rounding FP micro-op names
//! `RoundSrc::Embedded` — or `RoundSrc::EmbeddedWithControlReg(MXCSR)`, which
//! rounds by the same encoded RC while MXCSR.DAZ/FTZ, which `{er}` does not
//! override, keep governing the operation — each opaque intrinsic receives the
//! `embedded_rounding` selector through a `rounding_control` input, and —
//! since `{er}` implies SAE — nothing on the path writes MXCSR.

use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::{regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef, RegRef, RoundSrc, Slot};
use architectura_core::{
    lookup, CpuMode, DecodeContext, Decoder, EnabledFeatures, FpOp, FpUnOp, InsnView,
    NoDecodeState, OpaqueInputRole, OpaqueRegisterEffectKind, OpaqueRegisterTarget, OperandView,
    ResourceLimits, RoundMode, SemEntry,
};
use iced_x86::{Code, Encoder, EncodingKind, Instruction, OpKind, Register, RoundingControl};

/// 3DNow!: MMX-based, no MXCSR, fixed round-to-nearest.
const ROUNDING_FREE_FAMILY: &[&str] = &[
    "PFRCP", "PFRSQRT", "PFRCPIT1", "PFRSQIT1", "PFRCPIT2", "PFRCPV", "PFRSQRTV", "PI2FD", "PI2FW",
    "PAVGUSB",
];

/// Operations that produce a value without rounding it.
fn rounds(op: FpOp) -> bool {
    match op {
        FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Div | FpOp::MulX => true,
        // Min/max return one of their inputs unchanged.
        FpOp::Min | FpOp::Max | FpOp::MinNm | FpOp::MaxNm => false,
        _ => true,
    }
}

fn unary_rounds(op: FpUnOp) -> bool {
    match op {
        // Sign manipulation only.
        FpUnOp::Neg | FpUnOp::Abs => false,
        _ => true,
    }
}

fn scan(ops: &[MicroOpRef<'_>], mnemonic: &str, found: &mut Vec<String>) {
    for op in ops {
        match op {
            MicroOpRef::FpBinOp { op: fp, .. } | MicroOpRef::VecFpBinOp { op: fp, .. } => {
                if rounds(*fp) {
                    found.push(format!("{mnemonic}: rounding-free {fp:?}"));
                }
            }
            MicroOpRef::FpUnary { op: fp, .. } | MicroOpRef::VecFpUnary { op: fp, .. } => {
                if unary_rounds(*fp) {
                    found.push(format!("{mnemonic}: rounding-free unary {fp:?}"));
                }
            }
            MicroOpRef::FpFma { .. } | MicroOpRef::VecFpFma { .. } => {
                found.push(format!("{mnemonic}: rounding-free FMA"));
            }
            // A width conversion reaches the rounding-free form only when it is
            // exact for every input, which for float-to-float means widening.
            // A narrowing conversion rounds, so it must name where the mode
            // comes from — and `CVTPI2PS` shipped without one, which is the
            // class this arm exists to close.
            MicroOpRef::FpConvert { from, to, .. } => {
                if let (ImmExprRef::Lit(from), ImmExprRef::Lit(to)) = (from, to)
                    && to <= from
                {
                    found.push(format!(
                        "{mnemonic}: rounding-free FpConvert narrows {from} -> {to}, \
                         which is inexact and must name a rounding source"
                    ));
                }
            }
            MicroOpRef::StaticIf { then, els, .. } => {
                scan(then, mnemonic, found);
                scan(els, mnemonic, found);
            }
            MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
                scan(body, mnemonic, found)
            }
            _ => {}
        }
    }
}

#[test]
fn every_rounding_fp_operation_names_its_rounding_source() {
    let mut seen = std::collections::BTreeSet::new();
    let mut offenders = Vec::new();
    for entry in architectura::x86::X86_SEMANTICS.iter() {
        if !seen.insert(entry.mnemonic) {
            continue;
        }
        if ROUNDING_FREE_FAMILY.contains(&entry.mnemonic) {
            continue;
        }
        let Some(program) = architectura::x86::programs::program_for(entry.mnemonic) else {
            continue;
        };
        scan(program.ops, entry.mnemonic, &mut offenders);
    }
    assert!(
        offenders.is_empty(),
        "these routes round without naming a rounding source:\n  {}",
        offenders.join("\n  ")
    );
}

// ───────────────────────── embedded rounding ─────────────────────────

/// The rounding control every `{er}` encoding below carries. Not nearest-even,
/// so a decoder or program that dropped it would be visibly wrong.
const ENCODED: RoundingControl = RoundingControl::RoundDown;

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("every manifest feature"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("64-bit decode context")
}

/// A register for explicit operand `index` of iced operand kind `kind`, in its
/// register realization (`{er}` exists only for register-only encodings).
/// Distinct operands get distinct registers so the complex-multiply forms'
/// `dest != src` #UD rule never fires.
fn register_operand(kind: &str, index: u32) -> Option<Register> {
    let class = kind.split('_').next()?;
    Some(match class {
        "xmm" => Register::XMM1 + index,
        "ymm" => Register::YMM1 + index,
        "zmm" => Register::ZMM1 + index,
        "k" => Register::K2 + index,
        "r32" => Register::EAX + index,
        "r64" => Register::RAX + index,
        _ => return None,
    })
}

/// Encode `code` register-only with write mask k1 (where admitted), every imm8
/// equal to `imm8`, rounding control `rounding` and, when `sae`, the SAE bit
/// (EVEX.b with no rounding control; MVEX `SSS[2]`; an EVEX `{er}` implies SAE
/// and has no separate bit). `Ok(None)` when an operand is memory-only: iced
/// flags MVEX.EH-capable memory forms as rounding-capable, but a rounding mode
/// needs a register realization.
fn encode_register_form(
    code: Code,
    imm8: u8,
    rounding: RoundingControl,
    sae: bool,
) -> Result<Option<Vec<u8>>, String> {
    let opcode = code.op_code();
    let mut insn = Instruction::default();
    insn.set_code(code);
    for index in 0..opcode.op_count() {
        let kind = format!("{:?}", opcode.op_kind(index));
        if kind == "imm8" {
            insn.set_op_kind(index, OpKind::Immediate8);
            insn.set_immediate8(imm8);
        } else if let Some(register) = register_operand(&kind, index) {
            insn.set_op_kind(index, OpKind::Register);
            insn.set_op_register(index, register);
        } else if kind.starts_with("mem") {
            return Ok(None);
        } else {
            return Err(format!("operand {index} has unhandled kind {kind}"));
        }
    }
    if opcode.can_use_op_mask_register() {
        insn.set_op_mask(Register::K1);
    }
    insn.set_rounding_control(rounding);
    insn.set_suppress_all_exceptions(sae);
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&insn, 0x1000)
        .map_err(|error| format!("does not encode: {error}"))?;
    Ok(Some(encoder.take_buffer()))
}

/// Static rounding modes on the `{er}` path that are immaterial because the
/// operation is exact for every input, as `(mnemonic, reason)`.
const EXACT_STATIC_ROUNDING: &[(&str, &str)] = &[
    (
        "KNC_VCVTFXPNTDQ2PS",
        "the 2^-expadj scale multiplies a converted int32 (|x| <= 2^31) by 2^-k, k <= 32: \
         the product stays a normal binary32, so it is exact in every mode",
    ),
    (
        "KNC_VCVTFXPNTUDQ2PS",
        "the 2^-expadj scale multiplies a converted uint32 (|x| < 2^32) by 2^-k, k <= 32: \
         the product stays a normal binary32, so it is exact in every mode",
    ),
];

/// [`BuildPred`] evaluated against the decoded instruction; `None` (both arms
/// are walked) only for the lane-dependent predicate.
fn holds(pred: BuildPred, insn: &dyn InsnView, entry: &SemEntry) -> Option<bool> {
    let operand = |index: u8| {
        (usize::from(index) < insn.operand_count()).then(|| insn.operand(usize::from(index)))
    };
    Some(match pred {
        BuildPred::EntryCarryIn => entry.carry_in,
        BuildPred::EntryIsExtend => {
            matches!(
                entry.op,
                architectura_core::OpKind::Sext | architectura_core::OpKind::Zext
            )
        }
        BuildPred::EntryHasNarrow => entry.narrow_bits != 0,
        BuildPred::DstWidthEq(bits) => insn.operand_width() == bits,
        BuildPred::DstWidthNe(bits) => insn.operand_width() != bits,
        BuildPred::DstWidthGe(bits) => insn.operand_width() >= bits,
        BuildPred::DstWidthLe(bits) => insn.operand_width() <= bits,
        BuildPred::OperandIsMemory(index) => matches!(operand(index)?, OperandView::Memory(_)),
        BuildPred::OperandIsImmediate(index) => {
            matches!(operand(index)?, OperandView::Immediate(_))
        }
        BuildPred::OperandIsRegister(index) => {
            matches!(operand(index)?, OperandView::Register(_))
        }
        BuildPred::OperandImmZero(index) => {
            matches!(operand(index)?, OperandView::Immediate(immediate) if immediate.is_zero())
        }
        BuildPred::OperandImmBit { op, bit } => matches!(
            operand(op)?,
            OperandView::Immediate(immediate) if immediate.bit(bit).unwrap_or(false)
        ),
        BuildPred::OperandWidthGe { op, n } => match operand(op)? {
            OperandView::Register(register) => register.bits >= n,
            OperandView::Immediate(immediate) => immediate.bits() >= n,
            OperandView::Memory(memory) => memory.size_bits >= n,
            _ => return None,
        },
        BuildPred::OperandCountGe(count) => insn.operand_count() >= usize::from(count),
        BuildPred::IsVector => insn.vector_shape().is_some(),
        BuildPred::OperandHasLane(index) => insn.operand_lane(usize::from(index)).is_some(),
        BuildPred::HasBroadcast => insn.is_broadcast(),
        BuildPred::HasEmbeddedRounding => insn.embedded_rounding().is_some(),
        BuildPred::SuppressAllExceptions => architectura_core::vm::suppresses_all_exceptions(insn),
        BuildPred::MaskZeroing => insn.write_mask().is_some_and(|mask| mask.zeroing),
        BuildPred::HasWriteMask => insn.write_mask().is_some(),
        BuildPred::LongMode => true,
        BuildPred::Mvex(pred) => pred.holds(insn),
        BuildPred::HasPredicate => insn.predicate().is_some(),
        BuildPred::PredicateIs(cond) => insn.predicate() == Some(cond),
        _ => return None,
    })
}

fn names_mxcsr(target: OpaqueRegisterTarget) -> bool {
    match target {
        OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
            register.id.cid == regmap::MXCSR
        }
        OpaqueRegisterTarget::Storage(register) => register.cid == regmap::MXCSR,
        _ => true,
    }
}

struct ErPath<'a> {
    identity: String,
    insn: &'a dyn InsnView,
    entry: &'a SemEntry,
    /// Whether this encoding suppresses all exceptions: every EVEX `{er}` or
    /// `{sae}`, and an MVEX encoding only with `SSS[2]`.
    sae: bool,
    /// Whether the path must round by the encoded RC (the `{er}` audit); the
    /// `{sae}` audit checks only MXCSR writes.
    check_rounding: bool,
    /// Slots currently holding `const embedded_rounding`.
    selector_slots: Vec<Slot>,
    offenders: &'a mut Vec<String>,
    exempted: &'a mut Vec<&'static str>,
}

impl ErPath<'_> {
    fn offend(&mut self, what: String) {
        self.offenders.push(format!(
            "{} ({}): {what}",
            self.identity, self.entry.mnemonic
        ));
    }

    fn rounding(&mut self, op: &str, round: RoundSrc) {
        if !self.check_rounding {
            return;
        }
        match round {
            RoundSrc::Embedded => {}
            // `{er}` overrides only MXCSR.RC; DAZ and FTZ still apply, so
            // naming MXCSR alongside the embedded RC is the precise contract.
            RoundSrc::EmbeddedWithControlReg(register) if register.cid == regmap::MXCSR => {}
            RoundSrc::Static(_) => {
                match EXACT_STATIC_ROUNDING
                    .iter()
                    .find(|(mnemonic, _)| *mnemonic == self.entry.mnemonic)
                {
                    Some((mnemonic, _)) => self.exempted.push(mnemonic),
                    None => self.offend(format!("{op} rounds by {round:?}, not the encoded RC")),
                }
            }
            _ => self.offend(format!("{op} rounds by {round:?}, not the encoded RC")),
        }
    }

    fn walk(&mut self, ops: &[MicroOpRef<'_>]) {
        for op in ops {
            match op {
                MicroOpRef::Const { dst, val, .. } => {
                    self.selector_slots.retain(|slot| slot != dst);
                    if matches!(val, ImmExprRef::EmbeddedRounding) {
                        self.selector_slots.push(*dst);
                    }
                }
                MicroOpRef::FpFmaEx { round, .. } => self.rounding("FpFmaEx", *round),
                MicroOpRef::FpBinOpEx { round, .. } => self.rounding("FpBinOpEx", *round),
                MicroOpRef::FpUnaryEx { round, .. } => self.rounding("FpUnaryEx", *round),
                MicroOpRef::FpConvertEx { round, .. } => self.rounding("FpConvertEx", *round),
                MicroOpRef::FpToIntEx { round, .. } => self.rounding("FpToIntEx", *round),
                MicroOpRef::IntToFpEx { round, .. } => self.rounding("IntToFpEx", *round),
                MicroOpRef::VecFpBinOpEx { round, .. } => self.rounding("VecFpBinOpEx", *round),
                MicroOpRef::VecFpUnaryEx { round, .. } => self.rounding("VecFpUnaryEx", *round),
                MicroOpRef::VecFpFmaEx { round, .. } => self.rounding("VecFpFmaEx", *round),
                MicroOpRef::VecFpConvertEx { round, .. } => self.rounding("VecFpConvertEx", *round),
                MicroOpRef::VecFpToIntEx { round, .. } => self.rounding("VecFpToIntEx", *round),
                MicroOpRef::VecIntToFpEx { round, .. } => self.rounding("VecIntToFpEx", *round),
                MicroOpRef::WriteReg {
                    reg: RegRef::Named(register),
                    ..
                } if register.cid == regmap::MXCSR && self.sae => {
                    self.offend(
                        "writes MXCSR although the encoding suppresses all exceptions".to_owned(),
                    );
                }
                MicroOpRef::OpaqueIntrinsic {
                    dsts,
                    args,
                    descriptor,
                    ..
                } => {
                    let descriptor = descriptor
                        .materialize_with_limits(
                            &vec![64; args.len()],
                            &vec![64; dsts.len()],
                            &ResourceLimits::STANDARD,
                        )
                        .expect("opaque descriptor validates");
                    let name = descriptor.identity.name.clone();
                    let takes_encoded_rc =
                        descriptor
                            .inputs
                            .iter()
                            .zip(args.iter())
                            .any(|(input, slot)| {
                                input.role == OpaqueInputRole::RoundingControl
                                    && self.selector_slots.contains(slot)
                            });
                    if self.check_rounding && !takes_encoded_rc {
                        self.offend(format!(
                            "opaque {name} is not handed the encoded RC as a rounding_control input"
                        ));
                    }
                    if self.sae
                        && descriptor.registers.iter().any(|effect| {
                            names_mxcsr(effect.target)
                                && !matches!(
                                    effect.effect,
                                    OpaqueRegisterEffectKind::Read
                                        | OpaqueRegisterEffectKind::Preserved
                                )
                        })
                    {
                        self.offend(format!(
                            "opaque {name} may write MXCSR although the encoding suppresses all \
                             exceptions"
                        ));
                    }
                }
                MicroOpRef::StaticIf { pred, then, els } => {
                    match holds(*pred, self.insn, self.entry) {
                        Some(true) => self.walk(then),
                        Some(false) => self.walk(els),
                        None => {
                            let before = self.selector_slots.clone();
                            self.walk(then);
                            let after_then = std::mem::replace(&mut self.selector_slots, before);
                            self.walk(els);
                            self.selector_slots.retain(|slot| after_then.contains(slot));
                        }
                    }
                }
                MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => self.walk(body),
                _ => {}
            }
        }
    }
}

/// Every decoder identity that admits embedded rounding lifts through a
/// program whose `{er}` path rounds by the encoded RC, and — where the
/// encoding suppresses all exceptions — never writes MXCSR. MVEX register forms
/// are audited both without and with `SSS[2]` (SAE), since there a static
/// rounding does not imply SAE.
///
/// Out of scope: identities the adapter refuses (no semantic row; they lift
/// nothing), memory-only forms (no register realization to carry a rounding
/// mode), and identities whose decoded instruction carries no rounding control
/// at all (the KNC `VRNDFXPNT*`/`VCVTFXPNT{PS,PD}2{DQ,UDQ}` round by their imm8;
/// MVEX.SSS there is SAE only). A rounding control that survives iced's decode
/// but not the adapter, or an admitted identity without a program, is an
/// offender.
#[test]
fn every_embedded_rounding_identity_rounds_by_the_encoded_rc() {
    let context = decode_context(LONG64);
    let mut offenders = Vec::new();
    let mut exempted = Vec::new();
    let mut audited = 0usize;
    for code in Code::values() {
        let opcode = code.op_code();
        if !opcode.is_instruction() || !opcode.can_use_rounding_control() || !opcode.mode64() {
            continue;
        }
        let mvex = code.encoding() == EncodingKind::MVEX;
        for sae in if mvex {
            &[false, true][..]
        } else {
            &[false][..]
        } {
            let identity = format!("{code:?}{}", if *sae { " {sae}" } else { "" });
            let bytes = match encode_register_form(code, 0, ENCODED, *sae) {
                Ok(Some(bytes)) => bytes,
                Ok(None) => continue,
                Err(error) => {
                    offenders.push(format!("{identity}: {error}"));
                    continue;
                }
            };
            let decoder = if mvex {
                IcedX86DecoderWithOptions::KNC
            } else {
                IcedX86DecoderWithOptions(0)
            };
            let insn = match decoder.decode(&bytes, 0x1000, &context) {
                Ok(outcome) => outcome.instruction,
                Err(error) => {
                    offenders.push(format!(
                        "{identity}: decoder rejects its own encoding: {error:?}"
                    ));
                    continue;
                }
            };
            assert_eq!(insn.instruction().code(), code, "{identity} round-trips");
            let Some(index) = sem_index(insn.instruction()) else {
                continue;
            };
            let entry = lookup(X86_SEMANTICS, index).expect("valid semantic row");
            if insn.embedded_rounding().is_none()
                && insn.instruction().rounding_control() == RoundingControl::None
            {
                continue;
            }
            if insn.embedded_rounding() != Some(RoundMode::Down) {
                offenders.push(format!(
                    "{identity} ({}): decoded embedded rounding is {:?}, encoded RD",
                    entry.mnemonic,
                    insn.embedded_rounding()
                ));
                continue;
            }
            let Some(program) =
                architectura::x86::programs::program_for(entry.mnemonic).or(entry.program)
            else {
                offenders.push(format!(
                    "{identity} ({}): admitted with {{er}} but lifted without a program",
                    entry.mnemonic
                ));
                continue;
            };
            audited += 1;
            ErPath {
                identity,
                insn: &insn,
                entry,
                sae: architectura_core::vm::suppresses_all_exceptions(&insn),
                check_rounding: true,
                selector_slots: Vec::new(),
                offenders: &mut offenders,
                exempted: &mut exempted,
            }
            .walk(program.ops);
        }
    }
    for (mnemonic, _) in EXACT_STATIC_ROUNDING {
        if !exempted.contains(mnemonic) {
            offenders.push(format!("stale EXACT_STATIC_ROUNDING entry {mnemonic}"));
        }
    }
    assert!(audited > 200, "audited only {audited} {{er}} identities");
    assert!(
        offenders.is_empty(),
        "{} {{er}} findings:\n  {}",
        offenders.len(),
        offenders.join("\n  ")
    );
}

// ───────────────────────── suppress all exceptions ─────────────────────────

/// Every decoder identity that admits `{sae}` (iced
/// `can_suppress_all_exceptions`) lifts through a program whose `{sae}` path
/// never writes MXCSR: neither an inline status fold nor an opaque intrinsic
/// that may write it. Under SAE no MXCSR exception flag is reported (SDM vol. 1,
/// "Static Rounding Mode and Suppress All Exceptions"), and nothing else in
/// MXCSR changes. Each register form is encoded with k1 and with every
/// imm8 both 0x00 and 0xFF, so immediate-selected static paths (VRNDSCALE /
/// VREDUCE imm8[3], VCMP predicates, VFIXUPIMM / VRANGE controls) are all
/// walked. Codes that also admit `{er}` decode with the rounding mode EVEX.L'L
/// selects; MVEX codes carry `SSS[2]`.
///
/// Out of scope as in the `{er}` audit: identities the adapter refuses (no
/// semantic row) and memory-only forms (`{sae}` exists only register-only).
#[test]
fn every_suppress_all_exceptions_identity_leaves_mxcsr_untouched() {
    let context = decode_context(LONG64);
    let mut offenders = Vec::new();
    let mut exempted = Vec::new();
    let mut audited = 0usize;
    for code in Code::values() {
        let opcode = code.op_code();
        if !opcode.is_instruction() || !opcode.can_suppress_all_exceptions() || !opcode.mode64() {
            continue;
        }
        let mvex = code.encoding() == EncodingKind::MVEX;
        let has_imm8 =
            (0..opcode.op_count()).any(|index| format!("{:?}", opcode.op_kind(index)) == "imm8");
        for imm8 in if has_imm8 {
            &[0x00, 0xFF][..]
        } else {
            &[0x00][..]
        } {
            let identity = if has_imm8 {
                format!("{code:?} {{sae}} imm8={imm8:#04x}")
            } else {
                format!("{code:?} {{sae}}")
            };
            let bytes = match encode_register_form(code, *imm8, RoundingControl::None, true) {
                Ok(Some(bytes)) => bytes,
                Ok(None) => continue,
                Err(error) => {
                    offenders.push(format!("{identity}: {error}"));
                    continue;
                }
            };
            let decoder = if mvex {
                IcedX86DecoderWithOptions::KNC
            } else {
                IcedX86DecoderWithOptions(0)
            };
            let insn = match decoder.decode(&bytes, 0x1000, &context) {
                Ok(outcome) => outcome.instruction,
                Err(error) => {
                    offenders.push(format!(
                        "{identity}: decoder rejects its own encoding: {error:?}"
                    ));
                    continue;
                }
            };
            assert_eq!(insn.instruction().code(), code, "{identity} round-trips");
            let Some(index) = sem_index(insn.instruction()) else {
                continue;
            };
            let entry = lookup(X86_SEMANTICS, index).expect("valid semantic row");
            if !architectura_core::vm::suppresses_all_exceptions(&insn) {
                offenders.push(format!(
                    "{identity} ({}): encoded {{sae}} does not survive decode",
                    entry.mnemonic
                ));
                continue;
            }
            let Some(program) =
                architectura::x86::programs::program_for(entry.mnemonic).or(entry.program)
            else {
                offenders.push(format!(
                    "{identity} ({}): admitted with {{sae}} but lifted without a program",
                    entry.mnemonic
                ));
                continue;
            };
            audited += 1;
            ErPath {
                identity,
                insn: &insn,
                entry,
                sae: true,
                check_rounding: false,
                selector_slots: Vec::new(),
                offenders: &mut offenders,
                exempted: &mut exempted,
            }
            .walk(program.ops);
        }
    }
    assert!(audited > 200, "audited only {audited} {{sae}} identities");
    assert!(
        offenders.is_empty(),
        "{} {{sae}} findings:\n  {}",
        offenders.len(),
        offenders.join("\n  ")
    );
}
