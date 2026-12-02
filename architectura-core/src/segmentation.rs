//! Opt-in architectural segmentation.
//!
//! The default [`SegmentationModel::Flat`] model is the historical lifter
//! behavior: a decoded memory operand's effective address is used as the
//! guest address, plus a manifest-declared base register for the segments that
//! have one (x86 `FS`/`GS`). Nothing in this module emits anything under it.
//!
//! [`SegmentationModel::Architectural`] is selected by the consumer through
//! [`crate::IrEmitter::segmentation_model`]. In a mode whose
//! [`crate::ModeProfile::segmentation`] is [`SegSemantics::Descriptor`] or
//! [`SegSemantics::RealMode`], and for an architecture whose
//! [`crate::AddressingModel::segment_caches`] names its hidden descriptor
//! caches, every guest-memory access is then formed as the hardware forms it:
//!
//! * the offset (effective address, or implicit stack/string offset) is checked
//!   against the segment's cached limit, honoring expand-down data segments and
//!   the D/B upper bound, before the access, and an out-of-range access raises
//!   the stack fault for `SS` and the general-protection fault otherwise;
//! * in protected mode, an unusable (null-loaded) segment, a write to a code or
//!   read-only data segment, and a read of an execute-only code segment raise
//!   the same faults;
//! * the linear address is the cached base plus the offset, modulo 2^32;
//! * in real-address mode the A20M# input, when asserted, clears linear bit 20.
//!
//! An implicit stack access (an address derived from the architectural stack
//! pointer) in a descriptor mode uses the `SS` cache's B bit as its address
//! size: with B clear only `SP` is used and written, and the upper half of
//! `ESP` is preserved.
//!
//! Offsets an instruction takes from a general register rather than a decoded
//! operand (x86 PadLock `ES:[rDI]`, MONITOR `DS:[rAX]`) use the segment the
//! decoder reports through [`crate::InsnView::implicit_address_segment`].
//! An opaque boundary's address input becomes its linear address; the extent
//! the layout declares for it ([`OpaqueAccessExtent`]) is checked at the call
//! site, and the descriptor declares the segment state and fault of any
//! access whose check the boundary keeps.
//!
//! Address formation in modes without segmentation (x86 64-bit mode) is
//! unaffected by the model; an architecture may still select descriptor-level
//! routes there (x86 far transfers, IDT delivery) from
//! [`crate::IrEmitter::segmentation_model`]. Segment faults carry their error
//! codes through [`LiftCtx::trap_with_error_code`].

use crate::ctx::LiftCtx;
use crate::emitter::IrEmitter;
use crate::fault::FaultKind;
use crate::memory::MemoryAccessRequest;
use crate::mode::SegSemantics;
use crate::operand::Segment;
use crate::ops::{BinOp, CmpOp};
use crate::register::RegisterDesc;

/// Which segmentation model the consumer wants address formation to follow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SegmentationModel {
    /// Effective addresses are guest addresses (plus manifest base registers
    /// such as x86 `FS_BASE`/`GS_BASE`). No limit or attribute checks.
    #[default]
    Flat,
    /// Hidden descriptor caches supply base, limit, and attributes; every
    /// access is checked and translated as the architecture specifies.
    Architectural,
}

/// The kind of access a segment check guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SegmentAccess {
    Read,
    Write,
}

/// Register identities of an architecture's hidden segment descriptor caches,
/// indexed by [`Segment`] (`ES, CS, SS, DS, FS, GS`).
///
/// Attributes use the x86 VMX access-rights layout: type in bits 3:0, S bit 4,
/// DPL bits 6:5, P bit 7, AVL bit 12, L bit 13, D/B bit 14, G bit 15, and the
/// "unusable" (null-loaded) marker in bit 16. Limits are byte-granular (any
/// granularity scaling is applied when the cache is loaded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentCacheLayout {
    pub bases: [RegisterDesc; 6],
    pub limits: [RegisterDesc; 6],
    pub attributes: [RegisterDesc; 6],
    /// One-bit A20M# input; when set, real-address-mode linear bit 20 is 0.
    pub a20_mask: RegisterDesc,
    /// The control register whose bit 0 is the protection-enable flag
    /// (x86 `CR0.PE`). Real-address-mode versus protected-mode access rules
    /// follow this bit at run time, not the decode width: the transitional
    /// states around a `MOV CR0` (16-bit code with PE set before the far jump,
    /// 32-bit code with PE clear) are architectural.
    pub protection_enable: RegisterDesc,
    /// Raised for a non-stack segment violation (x86 `#GP(0)`).
    pub general_protection: FaultKind,
    /// Raised for a stack-segment violation (x86 `#SS(0)`).
    pub stack_fault: FaultKind,
    /// Registers whose implicit (non-operand) accesses are stack-segment
    /// relative, like the stack pointer: x86 `RBP` for `LEAVE`/`ENTER`.
    pub frame_registers: &'static [crate::register::RegisterId],
    /// The statically declared access extents of opaque boundaries' address
    /// inputs, checked at the boundary's call site (see
    /// [`OpaqueAccessExtent`]).
    pub opaque_extents: &'static [OpaqueAccessExtent],
}

/// Width of a linear address formed under the architectural model.
pub const SEGMENTED_LINEAR_BITS: u16 = 32;

/// Attribute bits (VMX access-rights layout).
pub mod attr {
    pub const TYPE_ACCESSED: u64 = 1 << 0;
    /// Data: writable. Code: readable.
    pub const TYPE_WRITE_READ: u64 = 1 << 1;
    /// Data: expand-down. Code: conforming.
    pub const TYPE_EXPAND_CONFORM: u64 = 1 << 2;
    pub const TYPE_CODE: u64 = 1 << 3;
    pub const S: u64 = 1 << 4;
    pub const DPL_SHIFT: u64 = 5;
    pub const P: u64 = 1 << 7;
    pub const AVL: u64 = 1 << 12;
    pub const L: u64 = 1 << 13;
    pub const DB: u64 = 1 << 14;
    pub const G: u64 = 1 << 15;
    pub const UNUSABLE: u64 = 1 << 16;
}

impl<E: IrEmitter> LiftCtx<'_, E> {
    /// The hidden-cache layout when the architectural segmentation model is in
    /// force for this mode, else `None` (flat addressing).
    pub fn segmentation_layout(&self) -> Option<&'static SegmentCacheLayout> {
        if self.emitter.segmentation_model() != SegmentationModel::Architectural {
            return None;
        }
        if self.profile.segmentation == SegSemantics::None {
            return None;
        }
        self.arch.addressing.segment_caches
    }

    /// Whether every access in this lift is segment-translated.
    pub fn segmentation_active(&self) -> bool {
        self.segmentation_layout().is_some()
    }

    /// The address width of a guest-memory request in this lift: the width of
    /// a linear data address.
    ///
    /// In a mode with segmentation semantics (x86 16- and 32-bit code) that is
    /// [`SEGMENTED_LINEAR_BITS`] under both models. The architectural model
    /// translates every offset to it; the flat model (base 0 or the manifest
    /// `FS`/`GS` base, no limit) zero-extends the offset into it instead of
    /// wrapping it at the offset width, so a word at offset `0xFFFF` in 16-bit
    /// code covers `0xFFFF` and `0x10000`. Only the 8086 wraps inside the
    /// segment; the 286 and later raise `#GP`/`#SS`, which the architectural
    /// model does. Without segmentation semantics (x86 64-bit mode, AArch64)
    /// it is the mode's address width.
    pub fn guest_address_bits(&self) -> u16 {
        profile_guest_address_bits(&self.profile)
    }

    /// Re-target an ordinary request at the linear address width: always when
    /// segmentation is active, and for a data-space request under the flat
    /// model ([`Self::guest_address_bits`]).
    pub fn segmented_request(&self, mut request: MemoryAccessRequest) -> MemoryAccessRequest {
        if self.segmentation_active() {
            request.address_width_bits = SEGMENTED_LINEAR_BITS;
        } else if request.address_space == crate::AddrSpace::Data {
            request.address_width_bits = request.address_width_bits.max(self.guest_address_bits());
        }
        request
    }

    /// The flat-model linear address of an `offset_bits`-wide offset: the
    /// offset zero-extended to [`Self::guest_address_bits`] (never narrowed).
    fn flat_linear_address(&mut self, offset: E::Value, offset_bits: u16) -> E::Value {
        let bits = self.guest_address_bits().max(offset_bits);
        fit(self.emitter, offset, offset_bits, bits)
    }

    /// Read the hidden base of `segment` at the linear width.
    pub fn segment_base_value(&mut self, segment: Segment) -> E::Value {
        let layout = self
            .segmentation_layout()
            .expect("segment base requires the architectural segmentation model");
        let reg = layout.bases[segment as usize];
        let raw = self.emitter.reg(reg);
        fit(self.emitter, raw, reg.bits, SEGMENTED_LINEAR_BITS)
    }

    /// Check `data_bits` bits at `offset` against `segment`'s cached limit and
    /// attributes, raising the architecture's fault before the access, and
    /// return the linear address (at [`SEGMENTED_LINEAR_BITS`]).
    ///
    /// `stack` marks an implicit stack-pointer-relative access, whose offset
    /// size in a descriptor mode is the `SS` cache's B bit. `guard`, when
    /// given, is the 1-bit predicate of a guarded access: a false predicate
    /// performs no access and therefore raises no segment fault.
    ///
    /// Under the flat model this emits no check and returns `offset`
    /// zero-extended to [`Self::guest_address_bits`].
    #[allow(clippy::too_many_arguments)]
    pub fn segment_linear_address(
        &mut self,
        segment: Segment,
        offset: E::Value,
        offset_bits: u16,
        data_bits: u16,
        access: SegmentAccess,
        stack: bool,
        guard: Option<E::Value>,
    ) -> E::Value {
        self.segment_linear_address_with_error_code(
            segment,
            offset,
            offset_bits,
            data_bits,
            access,
            stack,
            guard,
            None,
        )
    }

    /// [`Self::segment_linear_address`] whose fault reports `error_code`
    /// instead of 0: x86 reports the new stack selector, `#SS(NewSS)`, when a
    /// stack switch's pushes violate the new stack's limit.
    #[allow(clippy::too_many_arguments)]
    pub fn segment_linear_address_with_error_code(
        &mut self,
        segment: Segment,
        offset: E::Value,
        offset_bits: u16,
        data_bits: u16,
        access: SegmentAccess,
        stack: bool,
        guard: Option<E::Value>,
        error_code: Option<E::Value>,
    ) -> E::Value {
        let Some(layout) = self.segmentation_layout() else {
            return self.flat_linear_address(offset, offset_bits);
        };
        let lin = SEGMENTED_LINEAR_BITS;
        let descriptor_mode = self.profile.segmentation == SegSemantics::Descriptor;
        let index = segment as usize;
        let mut offset = fit(self.emitter, offset, offset_bits, lin);
        let attributes = {
            let reg = layout.attributes[index];
            let raw = self.emitter.reg(reg);
            fit(self.emitter, raw, reg.bits, lin)
        };
        if stack && descriptor_mode {
            // B clear: the implicit stack access uses SP.
            let big = bit_set(self.emitter, attributes.clone(), attr::DB, lin);
            let low = imm_and(self.emitter, offset.clone(), 0xffff, lin);
            offset = self.emitter.select(big, offset, low);
        }
        let limit = {
            let reg = layout.limits[index];
            let raw = self.emitter.reg(reg);
            fit(self.emitter, raw, reg.bits, lin)
        };
        let bytes = u64::from(data_bits.div_ceil(8).max(1));
        // Byte offsets are 32-bit quantities; an access whose last byte would
        // pass 2^32 wraps, so its bytes include 0xFFFFFFFF.
        let wide_offset = self.emitter.zext(offset.clone(), 64);
        let extra = self.emitter.imm(bytes - 1, 64);
        let last = self.emitter.binop(BinOp::Add, wide_offset, extra, 64);
        let wide_limit = self.emitter.zext(limit.clone(), 64);
        // Expand-up: every byte offset must be <= limit.
        let first_over = self
            .emitter
            .compare(CmpOp::UGt, offset.clone(), limit.clone());
        let last_over = self.emitter.compare(CmpOp::UGt, last.clone(), wide_limit);
        let max = self.emitter.imm(u64::from(u32::MAX), lin);
        let limit_not_max = self.emitter.compare(CmpOp::Ne, limit.clone(), max);
        let last_over = self.emitter.binop(BinOp::And, last_over, limit_not_max, 1);
        let up_fault = self.emitter.binop(BinOp::Or, first_over, last_over, 1);
        // Expand-down: every byte offset must be in (limit, upper], where upper
        // is 0xFFFFFFFF with B set and 0xFFFF with it clear.
        let at_or_below = self.emitter.compare(CmpOp::ULe, offset.clone(), limit);
        let big = bit_set(self.emitter, attributes.clone(), attr::DB, lin);
        let upper_big = self.emitter.imm(u64::from(u32::MAX), 64);
        let upper_small = self.emitter.imm(0xffff, 64);
        let upper = self.emitter.select(big, upper_big, upper_small);
        let past_upper = self.emitter.compare(CmpOp::UGt, last, upper);
        let down_fault = self.emitter.binop(BinOp::Or, at_or_below, past_upper, 1);
        // Expand-down is a data segment (S=1, code=0) with E set.
        let kind = imm_and(
            self.emitter,
            attributes.clone(),
            attr::S | attr::TYPE_CODE | attr::TYPE_EXPAND_CONFORM,
            lin,
        );
        let down_kind = self.emitter.imm(attr::S | attr::TYPE_EXPAND_CONFORM, lin);
        let expand_down = self.emitter.compare(CmpOp::Eq, kind, down_kind);
        let mut fault = self.emitter.select(expand_down, down_fault, up_fault);
        // Unusable-segment and type checks apply with protection enabled
        // (protected and virtual-8086 mode); real-address mode checks limits
        // only.
        let pe = self.protection_enabled(layout);
        let unusable = bit_set(self.emitter, attributes.clone(), attr::UNUSABLE, lin);
        let code = bit_set(self.emitter, attributes.clone(), attr::TYPE_CODE, lin);
        let rw = bit_set(self.emitter, attributes, attr::TYPE_WRITE_READ, lin);
        let one = self.emitter.imm(1, 1);
        let not_rw = self.emitter.binop(BinOp::Xor, rw, one, 1);
        let type_fault = match access {
            // Execute-only code segments are not readable.
            SegmentAccess::Read => self.emitter.binop(BinOp::And, code, not_rw, 1),
            // Code segments and read-only data segments are not writable.
            SegmentAccess::Write => self.emitter.binop(BinOp::Or, code, not_rw, 1),
        };
        let protection_fault = self.emitter.binop(BinOp::Or, unusable, type_fault, 1);
        let protection_fault = self.emitter.binop(BinOp::And, protection_fault, pe, 1);
        fault = self.emitter.binop(BinOp::Or, fault, protection_fault, 1);
        let kind = if segment == Segment::Ss {
            layout.stack_fault
        } else {
            layout.general_protection
        };
        if let Some(guard) = guard {
            fault = self.emitter.binop(BinOp::And, fault, guard, 1);
        }
        self.trap_with_error_code(fault, kind, error_code);
        let base = self.segment_base_value(segment);
        let linear = self.emitter.binop(BinOp::Add, base, offset, lin);
        self.real_mode_a20(layout, linear)
    }

    /// The linear address of `offset` in `segment` without limit or attribute
    /// checks: for an address handed to a boundary that owns the access's
    /// checks and faults. Under the flat model, `offset` zero-extended to
    /// [`Self::guest_address_bits`].
    pub fn segment_unchecked_linear_address(
        &mut self,
        segment: Segment,
        offset: E::Value,
        offset_bits: u16,
    ) -> E::Value {
        let Some(layout) = self.segmentation_layout() else {
            return self.flat_linear_address(offset, offset_bits);
        };
        let lin = SEGMENTED_LINEAR_BITS;
        let offset = fit(self.emitter, offset, offset_bits, lin);
        let base = self.segment_base_value(segment);
        let linear = self.emitter.binop(BinOp::Add, base, offset, lin);
        self.real_mode_a20(layout, linear)
    }

    /// Raise `kind` iff `cond`, with `error_code` (a 32-bit 0 when `None`) as
    /// the fault's error code when the emitter retains error codes, else as a
    /// plain guarded fault.
    pub fn trap_with_error_code(
        &mut self,
        cond: E::Value,
        kind: FaultKind,
        error_code: Option<E::Value>,
    ) {
        if self.emitter.preserves_fault_error_codes() {
            let code = match error_code {
                Some(code) => code,
                None => self.emitter.imm(0, 32),
            };
            self.emitter.trap_if_with_error_code(cond, kind, code);
        } else {
            self.emitter.trap_if(cond, kind);
        }
    }

    /// Under the architectural model in a segmented mode, raise the
    /// general-protection fault (x86 `#GP(0)`) when a near transfer's target
    /// offset (`bits` wide) lies beyond the code segment's cached limit, iff
    /// `guard` (when given) holds. No-op otherwise.
    pub fn check_near_target_limit(
        &mut self,
        target: E::Value,
        bits: u16,
        guard: Option<E::Value>,
    ) {
        let Some(layout) = self.segmentation_layout() else {
            return;
        };
        let lin = SEGMENTED_LINEAR_BITS;
        let offset = fit(self.emitter, target, bits, lin);
        let reg = layout.limits[Segment::Cs as usize];
        let limit = self.emitter.reg(reg);
        let limit = fit(self.emitter, limit, reg.bits, lin);
        let mut beyond = self.emitter.compare(CmpOp::UGt, offset, limit);
        if let Some(guard) = guard {
            beyond = self.emitter.binop(BinOp::And, beyond, guard, 1);
        }
        self.trap_with_error_code(beyond, layout.general_protection, None);
    }

    /// The protection-enable bit (`CR0.PE`) as a 1-bit value.
    pub fn protection_enabled(&mut self, layout: &SegmentCacheLayout) -> E::Value {
        let reg = layout.protection_enable;
        let raw = self.emitter.reg(reg);
        let pe = imm_and(self.emitter, raw, 1, reg.bits);
        let zero = self.emitter.imm(0, reg.bits);
        self.emitter.compare(CmpOp::Ne, pe, zero)
    }

    /// Apply the A20M# input to a linear address formed in real-address mode
    /// (`CR0.PE` clear); identity with protection enabled.
    pub fn real_mode_a20(&mut self, layout: &SegmentCacheLayout, linear: E::Value) -> E::Value {
        let lin = SEGMENTED_LINEAR_BITS;
        let pe = self.protection_enabled(layout);
        let a20 = self.emitter.reg(layout.a20_mask);
        let one = self.emitter.imm(1, 1);
        let real = self.emitter.binop(BinOp::Xor, pe, one, 1);
        let mask = self.emitter.binop(BinOp::And, a20, real, 1);
        let masked = imm_and(
            self.emitter,
            linear.clone(),
            !(1u64 << 20) & 0xffff_ffff,
            lin,
        );
        self.emitter.select(mask, masked, linear)
    }

    /// The guest address of decoded memory operand `operand` for a handler
    /// that forms per-field addresses itself (`base + k`): under the flat
    /// model its effective address zero-extended to
    /// [`Self::guest_address_bits`]; under the architectural model the
    /// operand's whole `bytes`-byte extent is checked against its segment once
    /// (before any access, so no partial access can precede the fault) and the
    /// linear base is returned at [`SEGMENTED_LINEAR_BITS`]. Either way the
    /// effective address wraps once at its address size and the fields follow
    /// it contiguously. Field addresses are formed at
    /// [`Self::guest_address_bits`] and accessed through
    /// [`Self::guest_memory_request`].
    pub fn operand_guest_base(
        &mut self,
        insn: &dyn crate::decoder::InsnView,
        operand: usize,
        bytes: u64,
        access: SegmentAccess,
    ) -> E::Value {
        let offset = self.effective_address(insn, operand);
        let bits = self.effective_address_bits(insn, operand);
        let crate::operand::OperandView::Memory(memory) = insn.operand(operand) else {
            return offset;
        };
        if !self.segmented_space(&memory) {
            return self.flat_linear_address(offset, bits);
        }
        let data_bits = u16::try_from(bytes.saturating_mul(8)).unwrap_or(u16::MAX);
        self.segment_linear_address(
            Self::operand_segment(&memory),
            offset,
            bits,
            data_bits,
            access,
            false,
            None,
        )
    }

    /// The guest address of decoded memory operand `operand` handed to an
    /// opaque boundary that owns the access's checks: the effective address
    /// under the flat model, the unchecked linear address under the
    /// architectural one.
    pub fn operand_guest_address_unchecked(
        &mut self,
        insn: &dyn crate::decoder::InsnView,
        operand: usize,
    ) -> E::Value {
        let offset = self.effective_address(insn, operand);
        match insn.operand(operand) {
            crate::operand::OperandView::Memory(memory) if self.segmented_space(&memory) => {
                let bits = self.operand_address_bits(&memory);
                self.segment_unchecked_linear_address(Self::operand_segment(&memory), offset, bits)
            }
            _ => offset,
        }
    }

    /// An ordinary data-space request for a guest address produced by
    /// [`Self::operand_guest_base`].
    pub fn guest_memory_request(&self, data_bits: u16) -> MemoryAccessRequest {
        self.segmented_request(self.default_memory_request(data_bits))
    }

    /// Write the architectural stack pointer at `bits`. In a descriptor mode
    /// under the architectural model, a 32-bit write with the `SS` cache's B
    /// bit clear updates only `SP` and preserves the upper half of `ESP`.
    pub fn write_stack_pointer(&mut self, desc: RegisterDesc, value: E::Value) {
        let Some(layout) = self.segmentation_layout() else {
            self.emitter.write_reg(desc, value);
            return;
        };
        if self.profile.segmentation != SegSemantics::Descriptor || desc.bits != 32 {
            self.emitter.write_reg(desc, value);
            return;
        }
        let reg = layout.attributes[Segment::Ss as usize];
        let raw = self.emitter.reg(reg);
        let attributes = fit(self.emitter, raw, reg.bits, 32);
        let big = bit_set(self.emitter, attributes, attr::DB, 32);
        let old = self.emitter.reg(desc);
        let upper = imm_and(self.emitter, old, 0xffff_0000, 32);
        let low = imm_and(self.emitter, value.clone(), 0xffff, 32);
        let merged = self.emitter.binop(BinOp::Or, upper, low, 32);
        let written = self.emitter.select(big, value, merged);
        self.emitter.write_reg(desc, written);
    }
}

/// [`LiftCtx::guest_address_bits`] of a lift in `profile`.
pub(crate) fn profile_guest_address_bits(profile: &crate::ModeProfile) -> u16 {
    if profile.segmentation == SegSemantics::None {
        profile.addr_bits
    } else {
        profile.addr_bits.max(SEGMENTED_LINEAR_BITS)
    }
}

fn fit<E: IrEmitter + ?Sized>(emitter: &mut E, value: E::Value, from: u16, to: u16) -> E::Value {
    match from.cmp(&to) {
        core::cmp::Ordering::Equal => value,
        core::cmp::Ordering::Less => emitter.zext(value, to),
        core::cmp::Ordering::Greater => emitter.trunc(value, to),
    }
}

fn imm_and<E: IrEmitter + ?Sized>(
    emitter: &mut E,
    value: E::Value,
    mask: u64,
    bits: u16,
) -> E::Value {
    let mask = emitter.imm(mask, bits);
    emitter.binop(BinOp::And, value, mask, bits)
}

fn bit_set<E: IrEmitter + ?Sized>(
    emitter: &mut E,
    value: E::Value,
    bit: u64,
    bits: u16,
) -> E::Value {
    let masked = imm_and(emitter, value, bit, bits);
    let zero = emitter.imm(0, bits);
    emitter.compare(CmpOp::Ne, masked, zero)
}

/// A byte count evaluated at an opaque boundary's call site from that
/// boundary's own inputs, each zero-extended to 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtentExpr {
    Const(u64),
    /// The boundary's input `n` (its pre-translation value).
    Input(u8),
    /// `expr * factor` (modulo 2^64).
    Scale(&'static ExtentExpr, u64),
    /// `expr >> shift`.
    Shr(&'static ExtentExpr, u8),
    /// `a + b` (modulo 2^64).
    Add(&'static ExtentExpr, &'static ExtentExpr),
    /// `a - b` (modulo 2^64).
    Sub(&'static ExtentExpr, &'static ExtentExpr),
    /// `then` when the condition holds, else `otherwise`.
    Select(
        &'static ExtentCond,
        &'static ExtentExpr,
        &'static ExtentExpr,
    ),
}

/// A condition over [`ExtentExpr`] values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtentCond {
    Eq(&'static ExtentExpr, &'static ExtentExpr),
    ULe(&'static ExtentExpr, &'static ExtentExpr),
    Not(&'static ExtentCond),
    And(&'static ExtentCond, &'static ExtentCond),
}

/// The extent of the accesses an opaque boundary (named by its identity)
/// makes through its address input `input`, as far as it is a function of the
/// boundary's inputs. Under the architectural model the call site checks the
/// whole `bytes`-byte extent against the input's segment as one `access`
/// before handing the boundary the linear address (zero bytes check nothing).
/// `complete` records whether that extent covers every access the boundary
/// makes through the input; when it does not, the boundary keeps the checks
/// of the remainder and the call site declares the segment state it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpaqueAccessExtent {
    pub identity: &'static str,
    pub input: u8,
    pub access: SegmentAccess,
    pub bytes: ExtentExpr,
    pub complete: bool,
}

impl<E: IrEmitter> LiftCtx<'_, E> {
    /// Evaluate `expr` over `inputs` (value, width) at 64 bits.
    pub fn eval_extent(&mut self, expr: &ExtentExpr, inputs: &[(E::Value, u16)]) -> E::Value {
        match *expr {
            ExtentExpr::Const(value) => self.emitter.imm(value, 64),
            ExtentExpr::Input(index) => {
                let (value, bits) = inputs[usize::from(index)].clone();
                fit(self.emitter, value, bits, 64)
            }
            ExtentExpr::Scale(inner, factor) => {
                let value = self.eval_extent(inner, inputs);
                let factor = self.emitter.imm(factor, 64);
                self.emitter.binop(BinOp::Mul, value, factor, 64)
            }
            ExtentExpr::Shr(inner, shift) => {
                let value = self.eval_extent(inner, inputs);
                let shift = self.emitter.imm(u64::from(shift), 64);
                self.emitter.binop(BinOp::LShr, value, shift, 64)
            }
            ExtentExpr::Add(a, b) | ExtentExpr::Sub(a, b) => {
                let op = if matches!(expr, ExtentExpr::Add(..)) {
                    BinOp::Add
                } else {
                    BinOp::Sub
                };
                let a = self.eval_extent(a, inputs);
                let b = self.eval_extent(b, inputs);
                self.emitter.binop(op, a, b, 64)
            }
            ExtentExpr::Select(cond, then, otherwise) => {
                let cond = self.eval_extent_cond(cond, inputs);
                let then = self.eval_extent(then, inputs);
                let otherwise = self.eval_extent(otherwise, inputs);
                self.emitter.select(cond, then, otherwise)
            }
        }
    }

    fn eval_extent_cond(&mut self, cond: &ExtentCond, inputs: &[(E::Value, u16)]) -> E::Value {
        match *cond {
            ExtentCond::Eq(a, b) | ExtentCond::ULe(a, b) => {
                let op = if matches!(cond, ExtentCond::Eq(..)) {
                    CmpOp::Eq
                } else {
                    CmpOp::ULe
                };
                let a = self.eval_extent(a, inputs);
                let b = self.eval_extent(b, inputs);
                self.emitter.compare(op, a, b)
            }
            ExtentCond::Not(inner) => {
                let value = self.eval_extent_cond(inner, inputs);
                let one = self.emitter.imm(1, 1);
                self.emitter.binop(BinOp::Xor, value, one, 1)
            }
            ExtentCond::And(a, b) => {
                let a = self.eval_extent_cond(a, inputs);
                let b = self.eval_extent_cond(b, inputs);
                self.emitter.binop(BinOp::And, a, b, 1)
            }
        }
    }

    /// Check the extent of `bytes` (a 64-bit byte count) starting at `offset`
    /// (an `offset_bits` value) against `segment` as one `access`, raising the
    /// architecture's fault, and return the start's linear address. This is
    /// the check of an access an opaque boundary performs, made at its call
    /// site. Zero bytes access nothing and raise nothing. Offsets advance
    /// modulo 2^`wrap_bits` (the instruction's address size), so an extent
    /// that passes the top of that width covers every offset from 0 to its
    /// maximum. Under the flat model this emits nothing and returns `offset`
    /// zero-extended to [`Self::guest_address_bits`].
    pub fn segment_check_extent(
        &mut self,
        segment: Segment,
        offset: E::Value,
        offset_bits: u16,
        wrap_bits: u16,
        bytes: E::Value,
        access: SegmentAccess,
    ) -> E::Value {
        let Some(layout) = self.segmentation_layout() else {
            return self.flat_linear_address(offset, offset_bits);
        };
        let lin = SEGMENTED_LINEAR_BITS;
        let index = segment as usize;
        let width_max = if wrap_bits >= 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << wrap_bits) - 1
        };
        let start = fit(self.emitter, offset.clone(), offset_bits, 64);
        let zero = self.emitter.imm(0, 64);
        let any = self.emitter.compare(CmpOp::Ne, bytes.clone(), zero.clone());
        let one = self.emitter.imm(1, 64);
        let end = self.emitter.binop(BinOp::Add, start.clone(), bytes, 64);
        let last = self.emitter.binop(BinOp::Sub, end, one, 64);
        let top = self.emitter.imm(width_max, 64);
        let wraps = self.emitter.compare(CmpOp::UGt, last.clone(), top.clone());
        let max_offset = self.emitter.select(wraps.clone(), top, last);
        let min_offset = self.emitter.select(wraps, zero, start);
        let attributes = {
            let reg = layout.attributes[index];
            let raw = self.emitter.reg(reg);
            fit(self.emitter, raw, reg.bits, lin)
        };
        let limit = {
            let reg = layout.limits[index];
            let raw = self.emitter.reg(reg);
            fit(self.emitter, raw, reg.bits, 64)
        };
        // Expand-up: the highest offset must be <= limit.
        let up_fault = self
            .emitter
            .compare(CmpOp::UGt, max_offset.clone(), limit.clone());
        // Expand-down: every offset in (limit, upper], upper per the B bit.
        let at_or_below = self.emitter.compare(CmpOp::ULe, min_offset, limit);
        let big = bit_set(self.emitter, attributes.clone(), attr::DB, lin);
        let upper_big = self.emitter.imm(u64::from(u32::MAX), 64);
        let upper_small = self.emitter.imm(0xffff, 64);
        let upper = self.emitter.select(big, upper_big, upper_small);
        let past_upper = self.emitter.compare(CmpOp::UGt, max_offset, upper);
        let down_fault = self.emitter.binop(BinOp::Or, at_or_below, past_upper, 1);
        let kind = imm_and(
            self.emitter,
            attributes.clone(),
            attr::S | attr::TYPE_CODE | attr::TYPE_EXPAND_CONFORM,
            lin,
        );
        let down_kind = self.emitter.imm(attr::S | attr::TYPE_EXPAND_CONFORM, lin);
        let expand_down = self.emitter.compare(CmpOp::Eq, kind, down_kind);
        let mut fault = self.emitter.select(expand_down, down_fault, up_fault);
        // Protection checks as for any access (protection enabled only).
        let pe = self.protection_enabled(layout);
        let unusable = bit_set(self.emitter, attributes.clone(), attr::UNUSABLE, lin);
        let code = bit_set(self.emitter, attributes.clone(), attr::TYPE_CODE, lin);
        let rw = bit_set(self.emitter, attributes, attr::TYPE_WRITE_READ, lin);
        let one = self.emitter.imm(1, 1);
        let not_rw = self.emitter.binop(BinOp::Xor, rw, one, 1);
        let type_fault = match access {
            SegmentAccess::Read => self.emitter.binop(BinOp::And, code, not_rw, 1),
            SegmentAccess::Write => self.emitter.binop(BinOp::Or, code, not_rw, 1),
        };
        let protection_fault = self.emitter.binop(BinOp::Or, unusable, type_fault, 1);
        let protection_fault = self.emitter.binop(BinOp::And, protection_fault, pe, 1);
        fault = self.emitter.binop(BinOp::Or, fault, protection_fault, 1);
        fault = self.emitter.binop(BinOp::And, fault, any, 1);
        let kind = if segment == Segment::Ss {
            layout.stack_fault
        } else {
            layout.general_protection
        };
        self.trap_with_error_code(fault, kind, None);
        self.segment_unchecked_linear_address(segment, offset, offset_bits)
    }
}
