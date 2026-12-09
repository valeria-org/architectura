//! Intel mask-dependent memory access rules for EVEX and MVEX instructions.
//!
//! SDM Vol. 1 §15.6.1: "For some instructions with a memory operand, memory
//! faults are suppressed for elements with a mask bit of 0", and "the
//! per-element destination update rule also applies when the destination
//! operand is a memory location. Vectors are written on a per element basis".
//! Which instructions suppress is fixed by their EVEX exception class (SDM
//! Vol. 2A §2.8, Table 2-44): `E##` classes support memory fault suppression,
//! `E##NF` ("no fault suppression") classes access the whole memory operand
//! whatever the mask. A KNC (MVEX) vector store writes "on a per element
//! basis … no exception or violation can be caused by a write to a masked-off
//! element" (Xeon Phi ISA 327364 §2.1.2), while every MVEX load-op loads the
//! whole up-converted operand (`tmpSrc = SwizzUpConvLoad(mt)`) before its
//! lane loop and lists `#PF` without a mask qualification.
//!
//! This audit lifts every EVEX and MVEX decoder identity that admits a write
//! mask, encoded with `{k1}` in each memory realization (memory and — where
//! admitted — broadcast; merge and zeroing), through the real lifter into an
//! emitter that records every memory access, and checks each one against the
//! instruction's class:
//!
//! * per-element classes: every access is predicated (`load_cond` /
//!   `store_cond`) on a condition that implies the mask bit of a lane owning
//!   the accessed bytes. The bits of `k1` are tracked symbolically through the
//!   bit operations a program uses to isolate a lane's predicate, so a
//!   condition such as `k1[j] AND aligned` implies lane `j`, and
//!   `(k1 AND m) != 0` implies "some lane of `m`". An embedded-broadcast
//!   element is shared by every lane: it is read only when some lane is active.
//!   A replicating broadcast (`VBROADCASTF32X4 …`) element `e` belongs to every
//!   lane `j ≡ e (mod n)`. An access whose address is not a constant offset of
//!   the operand (VSIB gathers/scatters, compress/expand cursors) must be
//!   gated by a single lane. The optional Bochs preflight probes must address
//!   an endpoint of the selected bytes and require a nonempty mask. An opaque
//!   primitive whose memory events may fault counts as an access at its
//!   address input, gated by its predicate input;
//! * documented whole-access classes ([`NO_FAULT_SUPPRESSION`], the MVEX
//!   load-ops, the Tuple1_4X families of [`WHOLE_IF_ACTIVE`], KNC
//!   `VLOADUNPACK*`'s 64-byte line): unconditional accesses cover the whole
//!   operand (a merging memory destination of such a class still writes only
//!   its active elements), or — for Tuple1_4X — the operand is accessed under
//!   "some of the named mask bits is set".
//!
//! The lift runs exactly as production lifting does (decoder adapter,
//! `sem_index`, `architectura::x86::lift`), so every static branch, unroll count and
//! write-mask decoration is resolved by the VM itself.

use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::{LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinOp, BinaryMode, ChoiceRequest, CmpOp, CpuMode, DecodeContext, Decoder, EnabledFeatures,
    FaultKind, InsnView, IrEmitter, LiftCtx, MayFaultPolicy, MemoryAccessRequest, NoDecodeState,
    NoState, OpaqueInputRole, OpaqueIntrinsic, OpaqueMemoryBehavior, OperandView, RegisterDesc,
    RegisterId, RegisterWritePolicy, ResourceLimits, UnOp,
};
use iced_x86::{Code, Encoder, EncodingKind, Instruction, OpKind, Register};
use smallvec::SmallVec;
use std::collections::BTreeSet;

/// EVEX families whose SDM exception class does not support memory fault
/// suppression (SDM Vol. 2A Table 2-45 and each instruction's "Other
/// Exceptions" section, order 325383-092): the whole memory operand is
/// accessed whatever the write mask. Only write-maskable families with a
/// memory operand matter here; the shift-by-`m128` forms are classified in
/// [`whole_access_class`].
const NO_FAULT_SUPPRESSION: &[(&str, &str)] = &[
    ("VALIGND", "E4NF"),
    ("VALIGNQ", "E4NF"),
    ("VCVTNE2PS2BF16", "E4NF"),
    ("VDBPSADBW", "E4NF.nb"),
    ("VEXTRACTF32X4", "E6NF"),
    ("VEXTRACTF32X8", "E6NF"),
    ("VEXTRACTF64X2", "E6NF"),
    ("VEXTRACTF64X4", "E6NF"),
    ("VEXTRACTI32X4", "E6NF"),
    ("VEXTRACTI32X8", "E6NF"),
    ("VEXTRACTI64X2", "E6NF"),
    ("VEXTRACTI64X4", "E6NF"),
    ("VGF2P8AFFINEINVQB", "E4NF"),
    ("VGF2P8AFFINEQB", "E4NF"),
    ("VINSERTF32X4", "E6NF"),
    ("VINSERTF32X8", "E6NF"),
    ("VINSERTF64X2", "E6NF"),
    ("VINSERTF64X4", "E6NF"),
    ("VINSERTI32X4", "E6NF"),
    ("VINSERTI32X8", "E6NF"),
    ("VINSERTI64X2", "E6NF"),
    ("VINSERTI64X4", "E6NF"),
    ("VMOVDDUP", "E5NF"),
    ("VMOVSHDUP", "E4NF.nb"),
    ("VMOVSLDUP", "E4NF.nb"),
    ("VPACKSSDW", "E4NF"),
    ("VPACKSSWB", "E4NF.nb"),
    ("VPACKUSDW", "E4NF"),
    ("VPACKUSWB", "E4NF.nb"),
    ("VPALIGNR", "E4NF.nb"),
    ("VPCONFLICTD", "E4NF"),
    ("VPCONFLICTQ", "E4NF"),
    ("VPERMB", "E4NF.nb"),
    ("VPERMD", "E4NF"),
    ("VPERMI2B", "E4NF.nb"),
    ("VPERMI2D", "E4NF"),
    ("VPERMI2PD", "E4NF"),
    ("VPERMI2PS", "E4NF"),
    ("VPERMI2Q", "E4NF"),
    ("VPERMI2W", "E4NF.nb"),
    ("VPERMILPD", "E4NF"),
    ("VPERMILPS", "E4NF"),
    ("VPERMPD", "E4NF"),
    ("VPERMPS", "E4NF"),
    ("VPERMQ", "E4NF"),
    ("VPERMT2B", "E4NF.nb"),
    ("VPERMT2D", "E4NF"),
    ("VPERMT2PD", "E4NF"),
    ("VPERMT2PS", "E4NF"),
    ("VPERMT2Q", "E4NF"),
    ("VPERMT2W", "E4NF.nb"),
    ("VPERMW", "E4NF.nb"),
    ("VPMADDUBSW", "E4NF.nb"),
    ("VPMADDWD", "E4NF.nb"),
    ("VPMULTISHIFTQB", "E4NF"),
    ("VPSADBW", "E4NF.nb"),
    ("VPSHUFB", "E4NF.nb"),
    ("VPSHUFD", "E4NF"),
    ("VPSHUFHW", "E4NF.nb"),
    ("VPSHUFLW", "E4NF.nb"),
    ("VPSLLDQ", "E4NF.nb"),
    ("VPSRLDQ", "E4NF.nb"),
    ("VPUNPCKHBW", "E4NF.nb"),
    ("VPUNPCKHDQ", "E4NF"),
    ("VPUNPCKHQDQ", "E4NF"),
    ("VPUNPCKHWD", "E4NF.nb"),
    ("VPUNPCKLBW", "E4NF.nb"),
    ("VPUNPCKLDQ", "E4NF"),
    ("VPUNPCKLQDQ", "E4NF"),
    ("VPUNPCKLWD", "E4NF.nb"),
    ("VSHUFF32X4", "E4NF"),
    ("VSHUFF64X2", "E4NF"),
    ("VSHUFI32X4", "E4NF"),
    ("VSHUFI64X2", "E4NF"),
    ("VSHUFPD", "E4NF"),
    ("VSHUFPS", "E4NF"),
    ("VUNPCKHPD", "E4NF"),
    ("VUNPCKHPS", "E4NF"),
    ("VUNPCKLPD", "E4NF"),
    ("VUNPCKLPS", "E4NF"),
];

/// Shifts whose `xmm/m128` count operand applies to every lane: SDM Table
/// 2-45 note 3 ("Mem128 tupletype") puts these forms in E4NF.nb, while the
/// immediate-count forms (whose memory operand is the shifted vector) are E4.
const SHIFT_BY_M128: &[&str] = &[
    "VPSLLW", "VPSLLD", "VPSLLQ", "VPSRAW", "VPSRAD", "VPSRAQ", "VPSRLW", "VPSRLD", "VPSRLQ",
];

/// Tuple1_4X families: "This instruction supports memory fault suppression.
/// The entire memory operand is loaded if any of the 16 lowest significant
/// mask bits is set" (packed) / "if the least significant mask bit is set"
/// (scalar) — SDM Vol. 2D, V4FMADDPS/V4FMADDSS/VP4DPWSSD/VP4DPWSSDS.
const WHOLE_IF_ACTIVE: &[(&str, u64)] = &[
    ("V4FMADDPS", 0xffff),
    ("V4FNMADDPS", 0xffff),
    ("V4FMADDSS", 0x1),
    ("V4FNMADDSS", 0x1),
    ("VP4DPWSSD", 0xffff),
    ("VP4DPWSSDS", 0xffff),
];

/// How an instruction's memory operand may be accessed under a write mask.
#[derive(Clone, Copy, Debug)]
enum Rule {
    /// Each element only under the mask bit of a lane that uses it.
    PerElement,
    /// The whole operand under "some of these mask bits is set".
    WholeIfActive(u64),
    /// The whole operand regardless of the mask, with the documented reason:
    /// unconditional accesses must cover it (predicated per-element transfers
    /// may accompany them, as for a merging memory destination).
    Whole(&'static str),
    /// KNC `VLOADUNPACK*`: "this instruction will always access 64 bytes of
    /// memory … between linear_address & (~0x3F) and (linear_address &
    /// (~0x3F)) + 63" (KNC ISA, VLOADUNPACKLD/HD and siblings) — the
    /// operand's 64-byte line, whatever the mask.
    CacheLine,
}

fn mnemonic(code: Code) -> String {
    format!("{:?}", code.mnemonic()).to_uppercase()
}

fn whole_access_class(code: Code) -> Option<&'static str> {
    let name = mnemonic(code);
    if SHIFT_BY_M128.contains(&name.as_str()) && format!("{code:?}").ends_with("xmmm128") {
        return Some("E4NF.nb (Mem128 shift count)");
    }
    NO_FAULT_SUPPRESSION
        .iter()
        .find(|(family, _)| *family == name)
        .map(|(_, class)| *class)
}

fn rule(code: Code, memory_destination: bool, vsib: bool) -> Rule {
    if code.encoding() == EncodingKind::MVEX {
        // Stores and VSIB gathers access an element only for an active lane
        // (KNC ISA §2.1.2 and each Operation section).
        return if mnemonic(code).starts_with("VLOADUNPACK") {
            Rule::CacheLine
        } else if memory_destination || vsib {
            Rule::PerElement
        } else {
            Rule::Whole(
                "KNC load-op: SwizzUpConvLoad/UpConvLoad of the whole operand precedes the \
                 lane loop",
            )
        };
    }
    let name = mnemonic(code);
    if let Some((_, lanes)) = WHOLE_IF_ACTIVE.iter().find(|(family, _)| *family == name) {
        return Rule::WholeIfActive(*lanes);
    }
    whole_access_class(code).map_or(Rule::PerElement, Rule::Whole)
}

// ───────────────────────── bit tracking ─────────────────────────

/// What one bit of a tracked value is, relative to the write-mask register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Zero,
    One,
    /// Exactly bit `j` of the write-mask register.
    K(u8),
    /// Set only if some write-mask bit of this set (a lane bitmap) is set.
    Implies(u64),
    Unknown,
}

impl Bit {
    /// The lanes one of which must be active for the bit to be set; `None`
    /// when the bit can be set with every lane masked off.
    fn implies(self) -> Option<u64> {
        match self {
            Bit::Zero => Some(0),
            Bit::K(lane) => Some(1u64 << lane),
            Bit::Implies(lanes) => Some(lanes),
            Bit::One | Bit::Unknown => None,
        }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Bit::Zero, _) | (_, Bit::Zero) => Bit::Zero,
            (Bit::One, bit) | (bit, Bit::One) => bit,
            (Bit::K(a), Bit::K(b)) if a == b => Bit::K(a),
            (a, b) => match (a.implies(), b.implies()) {
                (Some(x), Some(y)) => Bit::Implies(if x.count_ones() <= y.count_ones() {
                    x
                } else {
                    y
                }),
                (Some(x), None) | (None, Some(x)) => Bit::Implies(x),
                (None, None) => Bit::Unknown,
            },
        }
    }

    fn or(self, other: Self) -> Self {
        match (self, other) {
            (Bit::One, _) | (_, Bit::One) => Bit::One,
            (Bit::Zero, bit) | (bit, Bit::Zero) => bit,
            (Bit::K(a), Bit::K(b)) if a == b => Bit::K(a),
            (a, b) => match (a.implies(), b.implies()) {
                (Some(x), Some(y)) => Bit::Implies(x | y),
                _ => Bit::Unknown,
            },
        }
    }

    fn xor(self, other: Self) -> Self {
        match (self, other) {
            (Bit::Zero, bit) | (bit, Bit::Zero) => bit,
            (Bit::One, Bit::One) => Bit::Zero,
            _ => Bit::Unknown,
        }
    }

    fn not(self) -> Self {
        match self {
            Bit::Zero => Bit::One,
            Bit::One => Bit::Zero,
            _ => Bit::Unknown,
        }
    }
}

/// Values at most this wide carry a per-bit [`Bit`] image.
const TRACKED_BITS: u16 = 64;

/// A 64-bit affine byte offset from an exact population or endpoint query on
/// the low write-mask bits. Kept separate from constant and VSIB offsets.
#[derive(Clone, Copy, Debug)]
struct MaskOffset {
    op: UnOp,
    lanes: u64,
    scale: u64,
    displacement: u64,
    relative_to_base: bool,
}

impl MaskOffset {
    fn transform(self, scale: u64, displacement: u64) -> Self {
        Self {
            scale: self.scale.wrapping_mul(scale),
            displacement: self
                .displacement
                .wrapping_mul(scale)
                .wrapping_add(displacement),
            ..self
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Node {
    bits: u16,
    image: Option<Vec<Bit>>,
    /// Byte offset from the audited memory operand's effective address.
    offset: Option<i128>,
    mask_offset: Option<MaskOffset>,
}

impl Node {
    fn known(&self) -> Option<u64> {
        let image = self.image.as_ref()?;
        image
            .iter()
            .enumerate()
            .try_fold(0u64, |acc, (index, bit)| match bit {
                Bit::Zero => Some(acc),
                Bit::One => Some(acc | 1 << index),
                _ => None,
            })
    }

    /// The value as a signed constant at its width.
    fn signed(&self) -> Option<i128> {
        let value = i128::from(self.known()?);
        let bits = u32::from(self.bits.min(64));
        Some(if bits > 0 && bits < 128 && value >> (bits - 1) & 1 == 1 {
            value - (1i128 << bits)
        } else {
            value
        })
    }

    /// The OR of every bit: when it is set.
    fn any(&self) -> Bit {
        self.image.as_ref().map_or(Bit::Unknown, |image| {
            image.iter().fold(Bit::Zero, |acc, bit| acc.or(*bit))
        })
    }

    fn exact_mask(&self) -> Option<u64> {
        self.image
            .as_ref()?
            .iter()
            .enumerate()
            .try_fold(0, |lanes, (bit, image)| match *image {
                Bit::Zero => Some(lanes),
                Bit::K(lane) if usize::from(lane) == bit => Some(lanes | (1 << bit)),
                _ => None,
            })
    }
}

/// One memory access of the lifted program.
#[derive(Debug)]
struct Access {
    /// `load`, `store`, or the opaque primitive's identity.
    kind: String,
    offset: Option<i128>,
    mask_offset: Option<MaskOffset>,
    bytes: u32,
    /// Lanes one of which must be active for the access to happen; `None`
    /// for an unconditional access.
    guard: Option<u64>,
}

#[derive(Default)]
struct MemoryEmitter {
    nodes: Vec<Node>,
    mask_register: Option<RegisterId>,
    base_register: Option<RegisterId>,
    /// Widest write-mask blend (lanes): the instruction's mask lanes.
    mask_lanes: u16,
    accesses: Vec<Access>,
}

impl MemoryEmitter {
    /// A value of at most [`TRACKED_BITS`] always carries an image (unknown
    /// bits where nothing is known), so `k1[j] AND <anything>` still implies
    /// lane `j`.
    fn push(&mut self, bits: u16, image: Option<Vec<Bit>>, offset: Option<i128>) -> usize {
        let image = (bits <= TRACKED_BITS).then(|| {
            image
                .filter(|image| image.len() == usize::from(bits))
                .unwrap_or_else(|| vec![Bit::Unknown; usize::from(bits)])
        });
        self.nodes.push(Node {
            bits,
            image,
            offset,
            mask_offset: None,
        });
        self.nodes.len() - 1
    }

    fn fresh(&mut self, bits: u16) -> usize {
        self.push(bits, None, None)
    }

    fn image(&self, value: usize) -> Option<&[Bit]> {
        self.nodes[value].image.as_deref()
    }

    fn record(&mut self, kind: &str, addr: Option<usize>, bits: u16, cond: Option<usize>) {
        let guard = match cond {
            None => None,
            Some(cond) => self.nodes[cond].any().implies(),
        };
        self.accesses.push(Access {
            kind: kind.to_owned(),
            offset: addr.and_then(|addr| self.nodes[addr].offset),
            mask_offset: addr.and_then(|addr| self.nodes[addr].mask_offset),
            bytes: u32::from(bits).div_ceil(8),
            guard,
        });
    }
}

fn immediate_image(value: u64, bits: u16) -> Option<Vec<Bit>> {
    (bits <= TRACKED_BITS).then(|| {
        (0..bits)
            .map(|index| {
                if value >> index & 1 == 1 {
                    Bit::One
                } else {
                    Bit::Zero
                }
            })
            .collect()
    })
}

fn mask_offset(op: BinOp, a: &Node, b: &Node, bits: u16) -> Option<MaskOffset> {
    if bits != 64 {
        return None;
    }
    match (op, a.mask_offset, b.mask_offset) {
        (BinOp::Add, Some(offset), None) => Some(match b.offset {
            Some(base) if !offset.relative_to_base => MaskOffset {
                relative_to_base: true,
                ..offset.transform(1, base as u64)
            },
            _ => offset.transform(1, b.known()?),
        }),
        (BinOp::Add, None, Some(_)) | (BinOp::Mul, None, Some(_)) => mask_offset(op, b, a, bits),
        (BinOp::Sub, Some(offset), None) => Some(offset.transform(1, b.known()?.wrapping_neg())),
        (BinOp::Sub, None, Some(offset)) if !offset.relative_to_base => {
            Some(offset.transform(u64::MAX, a.known()?))
        }
        (BinOp::Mul, Some(offset), None) if !offset.relative_to_base => {
            Some(offset.transform(b.known()?, 0))
        }
        _ => None,
    }
}

fn shifted(image: &[Bit], amount: u64, left: bool) -> Vec<Bit> {
    let width = image.len();
    (0..width)
        .map(|index| {
            let source = if left {
                index.checked_sub(amount as usize)
            } else {
                index.checked_add(amount as usize).filter(|&s| s < width)
            };
            source.map_or(Bit::Zero, |source| image[source])
        })
        .collect()
}

impl IrEmitter for MemoryEmitter {
    type Value = usize;

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn preserves_requirements(&self) -> bool {
        true
    }

    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn commit_effects(&mut self) {}

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), architectura_core::ChoiceBindingError> {
        Ok(())
    }

    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_preserved_opaque_form(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn trap_if(&mut self, _cond: usize, _kind: FaultKind) {}

    fn trap_if_with_error_code(&mut self, _cond: usize, _kind: FaultKind, _error_code: usize) {}

    fn require(&mut self, _pred: usize, _reason: &'static str) {}

    fn temp(&mut self, bits: u16) -> usize {
        self.fresh(bits)
    }

    fn choice(&mut self, request: ChoiceRequest) -> usize {
        // This audit checks Intel exception classes. The reference page-fault
        // tests exercise the Bochs and AMD explicit-broadcast policies too.
        if request.correlation == Some(architectura_core::ChoiceKey(9202)) {
            return self.imm(0, request.bits);
        }
        self.fresh(request.bits)
    }

    fn imm(&mut self, value: u64, bits: u16) -> usize {
        self.push(bits, immediate_image(value, bits), None)
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> usize {
        if bits <= TRACKED_BITS {
            self.imm(limbs.first().copied().unwrap_or(0), bits)
        } else {
            self.fresh(bits)
        }
    }

    fn reg(&mut self, reg: RegisterDesc) -> usize {
        let image = (Some(reg.id) == self.mask_register)
            .then(|| (0..reg.bits).map(|bit| Bit::K(bit as u8)).collect());
        let offset = (Some(reg.id) == self.base_register).then_some(0);
        self.push(reg.bits, image, offset)
    }

    fn binop(&mut self, op: BinOp, a: usize, b: usize, bits: u16) -> usize {
        let (left, right) = (self.image(a), self.image(b));
        let image = match (op, left, right) {
            (
                BinOp::And | BinOp::AndNot | BinOp::Or | BinOp::OrNot | BinOp::Xor,
                Some(left),
                Some(right),
            ) if left.len() == right.len() => Some(
                left.iter()
                    .zip(right)
                    .map(|(l, r)| match op {
                        BinOp::And => l.and(*r),
                        BinOp::AndNot => l.and(r.not()),
                        BinOp::Or => l.or(*r),
                        BinOp::OrNot => l.or(r.not()),
                        _ => l.xor(*r),
                    })
                    .collect(),
            ),
            (BinOp::Shl | BinOp::LShr, Some(left), Some(_)) => self.nodes[b]
                .known()
                .map(|amount| shifted(left, amount, op == BinOp::Shl)),
            (BinOp::Add | BinOp::Sub | BinOp::Mul, _, _) => self.nodes[a]
                .known()
                .zip(self.nodes[b].known())
                .and_then(|(a, b)| {
                    let value = match op {
                        BinOp::Add => a.wrapping_add(b),
                        BinOp::Sub => a.wrapping_sub(b),
                        BinOp::Mul => a.wrapping_mul(b),
                        _ => unreachable!(),
                    };
                    immediate_image(value, bits)
                }),
            _ => None,
        };
        let offset = match op {
            BinOp::Add => match (self.nodes[a].offset, self.nodes[b].offset) {
                (Some(base), None) => self.nodes[b].signed().map(|delta| base + delta),
                (None, Some(base)) => self.nodes[a].signed().map(|delta| base + delta),
                _ => None,
            },
            BinOp::Sub => self.nodes[a]
                .offset
                .zip(self.nodes[b].signed())
                .map(|(base, delta)| base - delta),
            _ => None,
        };
        let masked = mask_offset(op, &self.nodes[a], &self.nodes[b], bits);
        let value = self.push(bits, image, offset);
        self.nodes[value].mask_offset = masked;
        value
    }

    fn unop(&mut self, op: UnOp, a: usize, bits: u16) -> usize {
        let image = match op {
            UnOp::Not => self
                .image(a)
                .map(|image| image.iter().map(|bit| bit.not()).collect()),
            _ => None,
        };
        let offset = if bits == 64 && matches!(op, UnOp::Ctz | UnOp::Clz | UnOp::Popcnt) {
            self.nodes[a].exact_mask().map(|lanes| MaskOffset {
                op,
                lanes,
                scale: 1,
                displacement: 0,
                relative_to_base: false,
            })
        } else {
            None
        };
        let value = self.push(bits, image, None);
        self.nodes[value].mask_offset = offset;
        value
    }

    fn compare(&mut self, op: CmpOp, a: usize, b: usize) -> usize {
        let bit = match op {
            CmpOp::Ne | CmpOp::Eq => [(a, b), (b, a)]
                .into_iter()
                .find_map(|(value, constant)| {
                    let constant = self.nodes[constant].known()?;
                    let value = &self.nodes[value];
                    let ne_zero = value.any();
                    match (op, constant) {
                        (CmpOp::Ne, 0) => Some(ne_zero),
                        (CmpOp::Eq, 0) => Some(ne_zero.not()),
                        (CmpOp::Eq, 1) if value.bits == 1 => Some(ne_zero),
                        _ => None,
                    }
                })
                .unwrap_or(Bit::Unknown),
            _ => Bit::Unknown,
        };
        self.push(1, Some(vec![bit]), None)
    }

    fn zext(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self.image(value).map(|image| {
            let mut image = image.to_vec();
            image.resize(usize::from(to_bits), Bit::Zero);
            image
        });
        let offset = self.nodes[value].offset;
        self.push(to_bits, image, offset)
    }

    fn sext(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self.image(value).and_then(|image| {
            let top = *image.last()?;
            let mut image = image.to_vec();
            image.resize(usize::from(to_bits), top);
            Some(image)
        });
        let offset = self.nodes[value].offset;
        self.push(to_bits, image, offset)
    }

    fn trunc(&mut self, value: usize, to_bits: u16) -> usize {
        let image = self
            .image(value)
            .map(|image| image[..usize::from(to_bits).min(image.len())].to_vec());
        let offset = self.nodes[value].offset;
        self.push(to_bits, image, offset)
    }

    fn snapshot(&mut self, value: usize, bits: u16) -> usize {
        let node = self.nodes[value].clone();
        let value = self.push(bits, node.image, node.offset);
        if bits == node.bits {
            self.nodes[value].mask_offset = node.mask_offset;
        }
        value
    }

    fn load(&mut self, addr: usize, request: MemoryAccessRequest) -> usize {
        self.record("load", Some(addr), request.data_width_bits, None);
        self.fresh(request.data_width_bits)
    }

    fn load_cond(&mut self, addr: usize, cond: usize, request: MemoryAccessRequest) -> usize {
        self.record("load", Some(addr), request.data_width_bits, Some(cond));
        self.fresh(request.data_width_bits)
    }

    fn store(&mut self, addr: usize, _value: usize, request: MemoryAccessRequest) {
        self.record("store", Some(addr), request.data_width_bits, None);
    }

    fn store_cond(
        &mut self,
        addr: usize,
        _value: usize,
        cond: usize,
        request: MemoryAccessRequest,
    ) {
        self.record("store", Some(addr), request.data_width_bits, Some(cond));
    }

    fn probe_write(&mut self, addr: usize, cond: Option<usize>, request: MemoryAccessRequest) {
        self.record("probe_write", Some(addr), request.data_width_bits, cond);
    }

    fn write_reg(&mut self, _reg: RegisterDesc, _value: usize) {}

    fn write_reg_cond_with_policy(
        &mut self,
        _reg: RegisterDesc,
        _value: usize,
        _cond: usize,
        _policy: RegisterWritePolicy,
    ) {
    }

    fn select(&mut self, cond: usize, if_true: usize, if_false: usize) -> usize {
        let bits = self.nodes[if_true].bits;
        let c = self.image(cond).and_then(|image| image.first().copied());
        let image = match (c, self.image(if_true), self.image(if_false)) {
            (Some(c), Some(t), Some(f)) if t.len() == f.len() => Some(
                t.iter()
                    .zip(f)
                    .map(|(t, f)| c.and(*t).or(c.not().and(*f)))
                    .collect(),
            ),
            _ => None,
        };
        let offset = match (self.nodes[if_true].offset, self.nodes[if_false].offset) {
            (Some(t), Some(f)) if t == f => Some(t),
            _ => None,
        };
        self.push(bits, image, offset)
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[usize],
    ) -> SmallVec<[usize; 4]> {
        // A primitive whose memory events may fault is an access at its
        // address input, predicated on its predicate input (if any).
        let may_fault = match &descriptor.memory {
            OpaqueMemoryBehavior::None => false,
            OpaqueMemoryBehavior::Events(events) => events
                .iter()
                .any(|event| !matches!(event.may_fault, MayFaultPolicy::Never)),
            _ => true,
        };
        if may_fault {
            let input = |role: OpaqueInputRole| {
                descriptor
                    .inputs
                    .iter()
                    .zip(args)
                    .find(|(input, _)| input.role == role)
                    .map(|(_, &arg)| arg)
            };
            let (address, predicate) = (
                input(OpaqueInputRole::Address),
                input(OpaqueInputRole::Predicate),
            );
            let kind = format!("opaque {}", descriptor.identity.name);
            match predicate {
                Some(predicate) => self.record(&kind, address, 8, Some(predicate)),
                None => self.record(&kind, address, 8, None),
            }
        }
        let outputs: Vec<u16> = descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .collect();
        outputs.into_iter().map(|bits| self.fresh(bits)).collect()
    }

    fn fault(&mut self, _kind: FaultKind) {}

    fn mask_blend(
        &mut self,
        _computed: usize,
        _old: usize,
        _mask: usize,
        elem_bits: u16,
        lanes: u16,
        _zeroing: bool,
    ) -> usize {
        self.mask_lanes = self.mask_lanes.max(lanes);
        self.fresh(elem_bits.saturating_mul(lanes))
    }

    fn extract_element(&mut self, _vec: usize, _idx: u32, elem_bits: u16) -> usize {
        self.fresh(elem_bits)
    }

    fn insert_element(&mut self, _vec: usize, _elem: usize, _idx: u32, total_bits: u16) -> usize {
        self.fresh(total_bits)
    }

    fn broadcast(&mut self, _scalar: usize, elem_bits: u16, lanes: u16) -> usize {
        self.fresh(elem_bits.saturating_mul(lanes))
    }
}

// ───────────────────────── encoding ─────────────────────────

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

/// The memory operand's base: a register no explicit operand uses.
const BASE: Register = Register::R14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Realization {
    Memory,
    Broadcast,
}

/// A register for explicit operand `index` of iced operand kind `kind`.
fn register_operand(kind: &str, index: u32) -> Option<Register> {
    let class = kind.split('_').next()?;
    Some(match class {
        "xmm" => Register::XMM1 + index,
        "ymm" => Register::YMM1 + index,
        "zmm" => Register::ZMM1 + index,
        "xmmp3" => Register::XMM8,
        "zmmp3" => Register::ZMM8,
        "k" => Register::K2 + index,
        "r32" => Register::EAX + index,
        "r64" => Register::RAX + index,
        _ => return None,
    })
}

/// Encode `code` with write mask k1 and a memory operand based on [`BASE`];
/// `Ok(None)` when the realization does not apply to this code.
fn encode(code: Code, realization: Realization, zeroing: bool) -> Result<Option<Vec<u8>>, String> {
    let opcode = code.op_code();
    let mut insn = Instruction::default();
    insn.set_code(code);
    let mut has_memory = false;
    for index in 0..opcode.op_count() {
        let kind = format!("{:?}", opcode.op_kind(index));
        if kind == "imm8" {
            insn.set_op_kind(index, OpKind::Immediate8);
            insn.set_immediate8(0);
        } else if kind.starts_with("mem") || kind.ends_with("_or_mem") {
            has_memory = true;
            insn.set_op_kind(index, OpKind::Memory);
            insn.set_memory_base(BASE);
            let index_register = match kind.as_str() {
                "mem_vsib32x" | "mem_vsib64x" => Some(Register::XMM20),
                "mem_vsib32y" | "mem_vsib64y" => Some(Register::YMM20),
                "mem_vsib32z" | "mem_vsib64z" => Some(Register::ZMM20),
                _ if kind.starts_with("mem_vsib") => {
                    return Err(format!("operand {index} has unhandled kind {kind}"))
                }
                _ => None,
            };
            if let Some(index_register) = index_register {
                insn.set_memory_index(index_register);
                insn.set_memory_index_scale(1);
            }
        } else if let Some(register) = register_operand(&kind, index) {
            insn.set_op_kind(index, OpKind::Register);
            insn.set_op_register(index, register);
        } else {
            return Err(format!("operand {index} has unhandled kind {kind}"));
        }
    }
    if !has_memory {
        return Ok(None);
    }
    if realization == Realization::Broadcast {
        if !opcode.can_broadcast() {
            return Ok(None);
        }
        insn.set_is_broadcast(true);
    }
    insn.set_op_mask(Register::K1);
    insn.set_zeroing_masking(zeroing);
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&insn, 0x1000)
        .map_err(|error| format!("does not encode: {error}"))?;
    Ok(Some(encoder.take_buffer()))
}

fn lanes(bitmap: u64) -> Vec<u32> {
    (0..64).filter(|lane| bitmap >> lane & 1 == 1).collect()
}

/// The lanes that use bytes `[start, end)` of a per-element operand of
/// `size` bytes.
fn owners(start: i128, end: i128, size: i128, mask_lanes: u32, replicate: Option<i128>) -> u64 {
    let mut owners = 0u64;
    for lane in 0..mask_lanes.min(64) {
        let (lo, hi) = match replicate {
            // Element `lane mod n` of `element` bytes.
            Some(element) => {
                let n = (size / element).max(1);
                let index = i128::from(lane) % n;
                (index * element, (index + 1) * element)
            }
            None => {
                let per_lane = size / i128::from(mask_lanes);
                (
                    i128::from(lane) * per_lane,
                    (i128::from(lane) + 1) * per_lane,
                )
            }
        };
        if lo < end && start < hi {
            owners |= 1 << lane;
        }
    }
    owners
}

/// An endpoint is legal under any selected lane, provided its expression
/// derives from that same set of lanes. Sparse stores use the first/last set
/// bit. Compress stores have a dense output starting at byte zero.
fn endpoint_owners(access: &Access, size: i128, mask_lanes: u32, dense: bool) -> Option<u64> {
    if access.kind != "probe_write" || access.bytes != 1 || !(1..=64).contains(&mask_lanes) {
        return None;
    }
    let size = u64::try_from(size).ok()?;
    let lane_count = u64::from(mask_lanes);
    if size == 0 || !size.is_multiple_of(lane_count) {
        return None;
    }
    let element = size / lane_count;
    let lanes = u64::MAX >> (64 - mask_lanes);
    if dense && access.offset == Some(0) {
        return Some(lanes);
    }
    let offset = access.mask_offset?;
    if !offset.relative_to_base || offset.lanes != lanes {
        return None;
    }
    let expected = match (dense, offset.op) {
        (true, UnOp::Popcnt) => (element, u64::MAX),
        (false, UnOp::Ctz) => (element, 0),
        (false, UnOp::Clz) => (element.wrapping_neg(), 64 * element - 1),
        _ => return None,
    };
    (expected == (offset.scale, offset.displacement)).then_some(lanes)
}

/// Every write-masked EVEX/MVEX decoder identity with a memory operand
/// accesses each memory element only under the mask bit of a lane that uses
/// it, unless its SDM exception class does not suppress memory faults.
///
/// Out of scope: identities the adapter refuses or whose row has no program
/// (both lift nothing — the coverage export reports them as gaps), and `{z}`
/// on a memory destination (#UD). An identity that decodes to a row with a
/// program but fails to lift is an offender.
#[test]
fn masked_off_memory_elements_are_not_accessed() {
    let context = decode_context(LONG64);
    let mut offenders = BTreeSet::new();
    let mut audited = BTreeSet::new();
    let mut whole = BTreeSet::new();
    for code in Code::values() {
        let opcode = code.op_code();
        let mvex = code.encoding() == EncodingKind::MVEX;
        if !opcode.is_instruction()
            || !opcode.mode64()
            || !opcode.can_use_op_mask_register()
            || !(mvex || code.encoding() == EncodingKind::EVEX)
        {
            continue;
        }
        let decoder = if mvex {
            IcedX86DecoderWithOptions::KNC
        } else {
            IcedX86DecoderWithOptions(0)
        };
        let memory_destination =
            opcode.op_count() > 0 && format!("{:?}", opcode.op_kind(0)).contains("mem");
        let vsib = (0..opcode.op_count())
            .any(|index| format!("{:?}", opcode.op_kind(index)).contains("vsib"));
        let rule = rule(code, memory_destination, vsib);
        for realization in [Realization::Memory, Realization::Broadcast] {
            for zeroing in [false, true] {
                if zeroing && (!opcode.can_use_zeroing_masking() || memory_destination) {
                    continue;
                }
                let identity = format!(
                    "{code:?} {realization:?}{}",
                    if zeroing { " {z}" } else { "" }
                );
                let bytes = match encode(code, realization, zeroing) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => continue,
                    Err(error) => {
                        offenders.insert(format!("{identity}: {error}"));
                        continue;
                    }
                };
                let insn = match decoder.decode(&bytes, 0x1000, &context) {
                    Ok(outcome) => outcome.instruction,
                    Err(error) => {
                        offenders.insert(format!(
                            "{identity}: decoder rejects its own encoding: {error:?}"
                        ));
                        continue;
                    }
                };
                let iced = *insn.instruction();
                assert_eq!(iced.code(), code, "{identity} round-trips");
                let Some(index) = sem_index(&iced) else {
                    continue;
                };
                let entry =
                    architectura_core::lookup(X86_SEMANTICS, index).expect("valid semantic row");
                let Some(mask) = insn.write_mask() else {
                    offenders.insert(format!(
                        "{identity} ({}): the adapter dropped the encoded write mask",
                        entry.mnemonic
                    ));
                    continue;
                };
                let base =
                    (0..insn.operand_count()).find_map(|operand| match insn.operand(operand) {
                        OperandView::Memory(memory) => memory.base.map(|base| base.id),
                        _ => None,
                    });
                let mut emitter = MemoryEmitter {
                    mask_register: Some(mask.reg),
                    base_register: base,
                    ..MemoryEmitter::default()
                };
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut emitter,
                    arch: &X86_MANIFEST,
                    mode: LONG64,
                    profile: architectura::x86::profile_of(LONG64).expect("64-bit profile"),
                    insn_va: 0x1000,
                    next_va: 0x1000 + bytes.len() as u64,
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match architectura::x86::lift(&mut ctx, &insn, entry) {
                    Ok(_) => {}
                    Err(architectura_core::LiftError::UnsupportedSemantics(error))
                        if error.reason
                            == architectura_core::UnsupportedSemanticsReason::MissingProgram =>
                    {
                        continue
                    }
                    Err(error) => {
                        offenders.insert(format!(
                            "{identity} ({}): does not lift: {error:?}",
                            entry.mnemonic
                        ));
                        continue;
                    }
                }
                audited.insert(code);
                let label = format!("{identity} ({})", entry.mnemonic);
                let size = iced.memory_size().size() as i128;
                // The program's own write-mask granularity, else (mask
                // destinations, stores) one lane per memory element.
                let mask_lanes = match u32::from(emitter.mask_lanes) {
                    0 => iced.memory_size().element_count() as u32,
                    lanes => lanes,
                }
                .max(1);
                let name = mnemonic(code);
                let replicate = (!mvex
                    && (name.starts_with("VBROADCAST") || name.starts_with("VPBROADCAST")))
                .then(|| {
                    let destination = i128::from(iced.op0_register().size() as u16);
                    (destination / i128::from(mask_lanes)).max(1)
                });
                match rule {
                    Rule::Whole(class) => {
                        whole.insert(format!("{name}: {class}"));
                        let mut covered = vec![false; size.max(0) as usize];
                        for access in &emitter.accesses {
                            if let (None, Some(offset)) = (access.guard, access.offset) {
                                for byte in offset..offset + i128::from(access.bytes) {
                                    if (0..size).contains(&byte) {
                                        covered[byte as usize] = true;
                                    }
                                }
                            }
                        }
                        if covered.iter().any(|byte| !byte) {
                            offenders.insert(format!(
                                "{label}: class {class} accesses the whole {size}-byte operand, \
                                 but bytes {:?} are not accessed unconditionally",
                                covered
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, byte)| !**byte)
                                    .map(|(index, _)| index)
                                    .collect::<Vec<_>>()
                            ));
                        }
                    }
                    Rule::CacheLine => {
                        whole.insert(format!("{name}: KNC 64-byte line access"));
                        for access in emitter
                            .accesses
                            .iter()
                            .filter(|access| access.guard.is_some())
                        {
                            offenders.insert(format!(
                                "{label}: the 64-byte line is accessed whatever the mask, but a \
                                 {} is predicated on k1 lanes {:?}",
                                access.kind,
                                access.guard.map(lanes)
                            ));
                        }
                    }
                    Rule::WholeIfActive(required) => {
                        for access in &emitter.accesses {
                            match access.guard {
                                Some(guard) if guard & !required == 0 => {}
                                guard => {
                                    offenders.insert(format!(
                                        "{label}: the whole operand is accessed only if one of \
                                         k1 bits {:?} is set, but a {} is guarded by {:?}",
                                        lanes(required),
                                        access.kind,
                                        guard.map(lanes)
                                    ));
                                }
                            }
                        }
                    }
                    Rule::PerElement => {
                        for access in &emitter.accesses {
                            let kind = &access.kind;
                            let Some(guard) = access.guard else {
                                offenders.insert(format!(
                                    "{label}: unconditional {}-byte {kind} at offset {:?} — \
                                     masked-off elements are accessed",
                                    access.bytes, access.offset
                                ));
                                continue;
                            };
                            let dense =
                                name.starts_with("VCOMPRESS") || name.starts_with("VPCOMPRESS");
                            let store_probe =
                                !mvex && memory_destination && !vsib && kind == "probe_write";
                            let endpoint = store_probe
                                .then(|| endpoint_owners(access, size, mask_lanes, dense))
                                .flatten();
                            let allowed = endpoint.unwrap_or_else(|| match access.offset {
                                // A dynamic store probe must prove it accesses an endpoint.
                                None if store_probe => 0,
                                // The shared element: read if any lane is active.
                                _ if realization == Realization::Broadcast => u64::MAX,
                                Some(offset) if !vsib => owners(
                                    offset,
                                    offset + i128::from(access.bytes),
                                    size,
                                    mask_lanes,
                                    replicate,
                                ),
                                // A per-lane address: one lane's predicate.
                                _ => {
                                    if guard.count_ones() <= 1 {
                                        guard
                                    } else {
                                        0
                                    }
                                }
                            });
                            if guard & !allowed != 0 {
                                offenders.insert(format!(
                                    "{label}: {}-byte {kind} at offset {:?} is guarded by k1 \
                                     lanes {:?}, but only lanes {:?} use those bytes",
                                    access.bytes,
                                    access.offset,
                                    lanes(guard),
                                    lanes(allowed)
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "audited {} masked memory identities; whole-access classes:\n  {}",
        audited.len(),
        whole.into_iter().collect::<Vec<_>>().join("\n  ")
    );
    assert!(
        audited.len() > 600,
        "audited only {} write-masked memory identities",
        audited.len()
    );
    assert!(
        offenders.is_empty(),
        "{} masked-memory findings over {} audited identities:\n  {}",
        offenders.len(),
        audited.len(),
        offenders.into_iter().collect::<Vec<_>>().join("\n  ")
    );
}
