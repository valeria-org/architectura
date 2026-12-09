//! The core abstraction: [`IrEmitter`], a sink that accepts semantic actions and
//! produces target-IR values. Every semantic provider is generic over it, so the
//! library compiles once and each consumer monomorphizes at its call site.
//!
//! # Required core vs. provided extensions
//!
//! A trait this wide would be an API-stability liability if every method were
//! required — each addition would break every adapter. Instead the surface splits
//! into a small **required core** (value constructors, integer ops, width
//! conversion, load/store, register writes, `select`, and two opaque-intrinsic
//! escape hatches) and **provided extensions** whose default implementations
//! lower exactly onto the core. Adapters override an extension only for
//! performance or precision (e.g. native FMA rounding); until they do, the
//! operation degrades to an opaque intrinsic rather than failing to compile.
//!
//! The op enums are `#[non_exhaustive]`, so a new variant is not a breaking
//! change: an adapter's wildcard arm routes it through [`IrEmitter::intrinsic`].
//!
//! Note what the trait deliberately *lacks*: no branch, jump, or basic-block
//! methods. Control flow never passes through the emitter — providers return it as
//! a [`ControlEffect`](crate::control::ControlEffect), because CFG construction is
//! irreducibly consumer-specific.

use crate::architectural_value::{ArchitecturalValueKindDesc, ArchitecturalValueOperationDesc};
use crate::choice::{
    ChoiceBindingError, ChoiceDomain, ChoiceKind, ChoiceRequest, ChoiceScope, ChoiceTemplate,
};
use crate::fault::FaultKind;
use crate::flags::FlagDemand;
use crate::form::FormRegisterWriteExtension;
use crate::memory::{FenceRequest, MemoryAccessRequest, MemoryEventContract};
use crate::opaque::{OpaqueExpansion, OpaqueIntrinsic};
use crate::operand::{MemoryView, Segment, Writeback};
use crate::ops::{AtomicOp, BinOp, CmpOp, FpCmp, FpOp, FpUnOp, ReduceKind, RoundMode, UnOp};
use crate::provenance::{SemanticSiteRef, SemanticSiteRefinement};
use crate::register::{IndexedRegisterBank, RegisterDesc, RegisterId, RegisterWritePolicy};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Visibility of effects preceding a fault within one semantic fragment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TransactionModel {
    /// A restartable fault observes state from the fragment entry or the most
    /// recent explicit commit checkpoint.
    #[default]
    Restartable,
    /// Effects become architecturally visible in program order. A fault observes
    /// every preceding effect (gathers/scatters and other partial-progress ops).
    Progressive,
    /// Register and non-memory state rolls back to the fragment entry or latest
    /// explicit commit checkpoint, while the architecture permits an
    /// implementation-selected subset of the other ordered memory mutations in
    /// the current checkpoint segment to be visible on a fault. The faulting
    /// mutation itself is excluded, and no authored-order or prefix relationship
    /// is implied between the selected mutations.
    PermittedMemorySubset,
    /// An AArch64 structured store can leave UNKNOWN bytes in the footprint
    /// of nonfaulting single-copy atomic accesses on a precise Data Abort or
    /// Watchpoint. Faulting units and the address registers retain their
    /// previous values. The candidates span the whole instruction, including
    /// any successful units in an element whose access raises a fault.
    Aarch64StructuredStore,
}

/// How completely the emitted effect order characterizes architectural partial
/// progress on an exceptional exit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ProgressModel {
    /// The emitted prefix is the exact visible prefix.
    #[default]
    Exact,
    /// The emitted prefix is guaranteed visible, but later effects from the same
    /// transaction may also have completed (x86 gather fault delivery).
    CanonicalPrefix,
}

/// An architecturally implicit stack mutation associated with a control
/// transfer.
///
/// Emitters materialize these effects by default. A consumer that will emit the
/// corresponding native control-transfer instruction may opt out so the target
/// instruction does not perform the same stack mutation twice. This policy says
/// nothing about an ABI's argument registers or clobbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ImplicitControlTransferStackEffect {
    Call,
    Return,
}

/// How a decoded segment contribution is materialized by the architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SegmentBaseResolution {
    /// The segment contributes no non-zero base.
    Flat,
    /// The segment base is an explicitly modeled architectural register.
    Register(RegisterDesc),
    /// The manifest has no register mapping, so the faithful fallback is the
    /// architecture-neutral `segment.base` intrinsic.
    Intrinsic(Segment),
}

/// Decoded provenance for one memory effective address.
///
/// The complete [`MemoryView`] retains segment, base, index/scale,
/// displacement, access width, address space, and writeback form. The separate
/// address width and segment-base resolution are the mode/manifest facts needed
/// to lower it faithfully. Direct decoded accesses deliver this structure to
/// [`IrEmitter::try_load_decoded_memory`] and
/// [`IrEmitter::try_store_decoded_memory`] before any address arithmetic is emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedMemoryAddress {
    pub memory: MemoryView,
    pub address_width_bits: u16,
    pub segment_base: SegmentBaseResolution,
}

/// The address size a decoded memory operand's effective address is formed
/// at: the width of its base register, else of its index register, else —
/// an absolute displacement (x86 `moffs`, `[disp]`) — the narrowest of
/// `mode_bits`, 32 and 64 that holds the displacement.
///
/// x86 decoders report a displacement-only offset zero-extended from the
/// address size, so `67 A1 disp32` in 16-bit code shows its 32-bit address
/// size through the displacement itself. With no sum there is nothing to wrap,
/// so the narrowest width that holds the value names the same offset.
pub fn memory_address_size(memory: &MemoryView, mode_bits: u16) -> u16 {
    if let Some(base) = memory.base {
        return base.bits;
    }
    if let Some((index, _)) = memory.index {
        return index.bits;
    }
    let value = memory.displacement as u64;
    if memory.displacement < 0 || mode_bits >= 64 || value >> mode_bits == 0 {
        mode_bits
    } else if value >> 32 == 0 {
        32
    } else {
        64
    }
}

/// The width of a decoded memory operand's effective address: its address size
/// ([`memory_address_size`]) zero-extended to the mode's address width when
/// narrower, and never narrowed. A 32-bit address formed under x86 `67` in
/// 16-bit code stays 32 bits wide; the architectural segmentation model checks
/// it against the segment limit and the flat model accesses it in full.
///
/// Only general-register address sizes (16, 32, 64) widen the offset. A vector
/// base or index (SVE, VSIB) is not an address size, and its address is the
/// mode's width as before.
pub fn memory_offset_bits(memory: &MemoryView, mode_bits: u16) -> u16 {
    match memory_address_size(memory, mode_bits) {
        bits @ (16 | 32 | 64) => bits.max(mode_bits),
        _ => mode_bits,
    }
}

/// Lower a decoded effective address through ordinary emitter value operations.
///
/// This is the faithful compatibility path used by the provided decoded-memory
/// hooks and by [`crate::LiftCtx::effective_address`]. An adapter may also call
/// it when a particular structured address cannot be represented natively.
///
/// The result is `address.address_width_bits` wide; [`crate::LiftCtx`] sets
/// that to [`memory_offset_bits`], so a general-register address is only ever
/// zero-extended.
pub fn materialize_decoded_memory_address<E: IrEmitter + ?Sized>(
    emitter: &mut E,
    address: DecodedMemoryAddress,
) -> E::Value {
    let memory = address.memory;
    let bits = address.address_width_bits;
    // The width the effective address is *computed* in, which an address-size
    // override makes differ from the mode's: `67` makes the ModRM name 32-bit
    // registers in a 16-bit mode, or 32-bit ones in a 64-bit mode. x86 computes
    // the effective address modulo 2^(address size), so the terms are summed at
    // the addressing width and the result zero-extended once, rather than each
    // term being fitted piecemeal.
    //
    // The base used to be read raw here while the index and the segment base
    // were both fitted, so a `67`-prefixed encoding produced an address of the
    // wrong width and an invalid fragment — around 317 encodings in every mode,
    // every one of them carrying that prefix. `cargo fuzz run x86_decode_lift`
    // found it on `67 2A 08` in real mode.
    //
    // Where no override is in play the base and index already have the mode's
    // width, `addressing_bits == bits`, and every fit below is the identity.
    let addressing_bits = memory_address_size(&memory, bits);
    let mut value = memory.base.map(|base| emitter.reg(base));
    let post_indexed = matches!(
        memory.writeback,
        Writeback::Post | Writeback::PostRegister(_)
    );

    if !post_indexed {
        if let Some((index, scale)) = memory.index {
            let raw_index = emitter.reg(index);
            let index = if memory.index_signed {
                match index.bits.cmp(&addressing_bits) {
                    core::cmp::Ordering::Equal => raw_index,
                    core::cmp::Ordering::Less => emitter.sext(raw_index, addressing_bits),
                    core::cmp::Ordering::Greater => emitter.trunc(raw_index, addressing_bits),
                }
            } else {
                fit_address_value(emitter, raw_index, index.bits, addressing_bits)
            };
            let scaled = if scale > 1 {
                let scale = emitter.imm(u64::from(scale), addressing_bits);
                emitter.binop(BinOp::Mul, index, scale, addressing_bits)
            } else {
                index
            };
            value = Some(match value {
                Some(base) => emitter.binop(BinOp::Add, base, scaled, addressing_bits),
                None => scaled,
            });
        }

        if memory.displacement != 0 || value.is_none() {
            let displacement = emitter.imm_signed(memory.displacement, addressing_bits);
            value = Some(match value {
                Some(base) => emitter.binop(BinOp::Add, base, displacement, addressing_bits),
                None => displacement,
            });
        }
    }

    // One conversion, on the sum: the effective address, wrapped at its address
    // size, becomes an offset of the operand's address width. That zero-extends
    // a general-register address; only a vector base (never an address size)
    // is narrowed to the mode's width.
    let mut value = value.map(|offset| fit_address_value(emitter, offset, addressing_bits, bits));

    let segment_base = match address.segment_base {
        SegmentBaseResolution::Flat => None,
        SegmentBaseResolution::Register(register) => {
            let raw = emitter.reg(register);
            Some(fit_address_value(emitter, raw, register.bits, bits))
        }
        SegmentBaseResolution::Intrinsic(segment) => {
            let segment = emitter.imm(segment as u64, bits);
            Some(emitter.intrinsic_value("segment.base", &[segment], bits))
        }
    };
    if let Some(segment_base) = segment_base {
        let offset = value
            .take()
            .expect("decoded address has an offset after displacement materialization");
        value = Some(emitter.binop(BinOp::Add, offset, segment_base, bits));
    }

    value.expect("post-indexed memory operands require a base register")
}

fn fit_address_value<E: IrEmitter + ?Sized>(
    emitter: &mut E,
    value: E::Value,
    from: u16,
    to: u16,
) -> E::Value {
    match from.cmp(&to) {
        core::cmp::Ordering::Equal => value,
        core::cmp::Ordering::Less => emitter.zext(value, to),
        core::cmp::Ordering::Greater => emitter.trunc(value, to),
    }
}

/// Architecture-neutral role of one ordered phase inside a non-delay compound
/// instruction.
///
/// The roles deliberately describe only relationships needed by lifting and
/// exceptional-order analysis. They do not encode ABI or operating-system
/// policy, and [`Self::Operation`] remains available for ISA-specific phases
/// that have no narrower target-neutral meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum CompoundMemberRole {
    Operation { index: u16 },
    MemoryAccess { index: u16 },
    Completion,
}

/// Inclusive top-level semantic-program operation range belonging to one
/// ordered compound member.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CompoundMemberSpec {
    pub role: CompoundMemberRole,
    pub first_op: u32,
    pub last_op: u32,
}

impl CompoundMemberSpec {
    pub const fn new(role: CompoundMemberRole, first_op: u32, last_op: u32) -> Self {
        Self {
            role,
            first_op,
            last_op,
        }
    }
}

/// Borrowed declaration of the execute-once phases of one non-delay compound
/// instruction. Ranges form a complete, non-overlapping partition of the root
/// semantic program; verification enforces that contract before emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct CompoundInstructionSpecRef<'a> {
    pub members: &'a [CompoundMemberSpec],
}

impl<'a> CompoundInstructionSpecRef<'a> {
    pub const fn new(members: &'a [CompoundMemberSpec]) -> Self {
        Self { members }
    }
}

/// Owned counterpart used by runtime program wires and metadata-retaining
/// emitters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CompoundInstructionSpec {
    pub members: Vec<CompoundMemberSpec>,
}

impl CompoundInstructionSpec {
    pub fn as_ref(&self) -> CompoundInstructionSpecRef<'_> {
        CompoundInstructionSpecRef::new(&self.members)
    }
}

impl From<CompoundInstructionSpecRef<'_>> for CompoundInstructionSpec {
    fn from(spec: CompoundInstructionSpecRef<'_>) -> Self {
        Self {
            members: spec.members.to_vec(),
        }
    }
}

/// Function-local identity of one architectural instruction execution.
///
/// A single decoded instruction may be represented by several neutral
/// fragments when a repeat body and latch are expanded into an explicit CFG.
/// Those fragments share this identity so instruction-scoped choices remain
/// correlated without conflating unrelated instructions at the same address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionExecutionGroupId(u64);

impl InstructionExecutionGroupId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Structural role of one neutral fragment in an instruction execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum InstructionExecutionRole {
    /// The decoded instruction's root semantics. Entering this role starts a
    /// fresh dynamic execution of the static group.
    #[default]
    Root,
    /// An explicit repeat body belonging to the root execution.
    RepeatBody,
    /// The repeat latch belonging to the root execution.
    RepeatLatch,
}

/// Explicit lifecycle metadata delivered before a grouped neutral fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionExecutionGroup {
    id: InstructionExecutionGroupId,
    role: InstructionExecutionRole,
}

impl InstructionExecutionGroup {
    pub const fn new(id: InstructionExecutionGroupId, role: InstructionExecutionRole) -> Self {
        Self { id, role }
    }

    pub const fn id(self) -> InstructionExecutionGroupId {
        self.id
    }

    pub const fn role(self) -> InstructionExecutionRole {
        self.role
    }
}

pub trait IrEmitter {
    /// An opaque handle to a value in the target IR.
    /// Neutral RTL: `ValueId`. LLVM: `LLVMValueRef`. Recorder: `ValueRef`.
    type Value: Clone;

    /// Begin one architectural instruction execution.
    ///
    /// This lifecycle hook is independent of optional mnemonic/source metadata.
    /// Emitters use it to retire state whose contract is exactly
    /// [`ChoiceScope::InstructionExecution`]. Checked root program execution,
    /// architecture-native dispatch, and neutral-fragment replay invoke it once
    /// after admission and before the instruction's first semantic emission.
    /// Repeat subprograms deliberately do not begin another instruction.
    fn begin_instruction(&mut self) {}

    /// The status flags this emitter demands from the instruction currently
    /// being lifted.
    ///
    /// The shared flag engine ([`LiftCtx::emit_flags`](crate::LiftCtx::emit_flags))
    /// and every conceptual-flag write ([`LiftCtx::write_flag`](crate::LiftCtx::write_flag))
    /// consult this before emitting: an undemanded flag is neither computed
    /// nor written. The default, [`FlagDemand::ALL`], reproduces the
    /// unconditional flag emission every existing consumer relies on, so an
    /// emitter that does not override this method sees no change.
    ///
    /// Narrowing is a consumer assertion about the surrounding program, never
    /// an Architectura decision. A consumer may drop a flag only when that
    /// flag is overwritten before any read on every path from the instruction,
    /// including fault and exception edges (the consumer flag-demand contract
    /// in the Architectura Book). The value is read once per lifted instruction, at emission
    /// time, so a consumer normally sets it immediately before each lift.
    fn flag_demand(&self) -> FlagDemand {
        FlagDemand::ALL
    }

    /// Enter one explicitly grouped neutral fragment.
    ///
    /// The default preserves the sequential emitter contract: a root starts a
    /// new instruction and repeat members continue the active one. CFG-aware
    /// emitters should override this hook and key instruction-scoped state by
    /// [`InstructionExecutionGroupId`], because block replay need not remain
    /// adjacent after transformations.
    fn enter_instruction_execution(&mut self, group: InstructionExecutionGroup) {
        if group.role() == InstructionExecutionRole::Root {
            self.begin_instruction();
        }
    }

    /// Whether this emitter can materialize instruction-execution choices at
    /// the root of a multi-part instruction and reuse them from its repeat
    /// body/latch. Direct VM execution checks this before beginning any repeat
    /// instruction whose child programs contain such a choice.
    fn supports_instruction_execution_choice_groups(&self) -> bool {
        false
    }

    /// Whether an architecturally implicit control-transfer stack effect should
    /// be emitted as data semantics. The faithful default is `true`.
    fn materialize_implicit_control_transfer_stack_effect(
        &self,
        _effect: ImplicitControlTransferStackEffect,
    ) -> bool {
        true
    }

    /// Materialize every keyed instruction-execution choice required by the
    /// complete root/body/latch group at its root. Requests are validated,
    /// unique by correlation key, and deterministically ordered before this
    /// hook is called. Subsequent [`Self::choice`] calls must reuse the value.
    fn predeclare_instruction_execution_choices(&mut self, _requests: &[ChoiceRequest]) {}

    /// Admit every persistent architectural choice required by the complete
    /// replay unit before any target-IR mutation.
    ///
    /// Requests are validated, unique by `(scope, correlation key)`, and
    /// deterministically ordered before this hook is called. Concrete emitters
    /// should bind them in an explicit [`crate::ChoiceBindingEnvironment`].
    /// Symbolic and capture emitters may instead opt in by retaining the exact
    /// requests. The conservative default fails closed.
    fn predeclare_persistent_choices(
        &mut self,
        requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        let Some(request) = requests.first() else {
            return Ok(());
        };
        debug_assert!(request.scope.is_persistent());
        Err(ChoiceBindingError::MissingEnvironment {
            scope: request.scope,
            key: request
                .correlation
                .expect("validated persistent choice request carries a key"),
        })
    }

    /// Arm a checked static repeat returned by this emitter's current root.
    /// The VM supplies the exact authored terminal site; implementations must
    /// retain it as an explicit continuation token rather than infer identity
    /// from a mnemonic, source address, or transaction.
    fn arm_repeat_instruction_execution(&mut self, _parent: SemanticSiteRef<'_>) {}

    /// Whether a static repeat child carrying `parent` may continue the active
    /// root execution. The conservative default fails closed. A neutral capture
    /// emitter may accept detached child capture only after an emitter-specific
    /// credential has bound it to the exact captured root; a raw group role or
    /// caller-supplied site is not sufficient. Grouped function admission must
    /// independently prove the retained child's authored parent ancestry.
    fn can_continue_repeat_instruction_execution(&self, _parent: SemanticSiteRef<'_>) -> bool {
        false
    }

    /// Install or clear the structured semantic-program site associated with
    /// subsequent emitter calls. The VM scopes this hook around every authored
    /// micro-op and restores a parent site across nested expansion. Direct
    /// compatibility paths leave it cleared.
    fn set_semantic_site(&mut self, _site: Option<SemanticSiteRef<'_>>) {}

    /// Enter a child scope that refines only the operand relationship and/or
    /// lane of the active semantic site. Implementations that retain provenance
    /// save the complete current site, apply the refinement, and support nested
    /// scopes. If no site is active, the scope remains explicitly unknown.
    /// Calling [`Self::set_semantic_site`] invalidates all outstanding saved
    /// scopes so an error cleanup cannot later resurrect stale metadata.
    fn push_semantic_site_refinement(&mut self, _refinement: SemanticSiteRefinement) {}

    /// Leave the innermost semantic-site refinement. An unmatched pop is a
    /// no-op; it must never manufacture or resurrect a site.
    fn pop_semantic_site_refinement(&mut self) {}

    /// Run one internal emitter expansion under a scoped site refinement.
    /// The parent is restored by a drop guard on normal return, early return,
    /// or unwinding.
    fn with_semantic_site_refinement<R>(
        &mut self,
        refinement: SemanticSiteRefinement,
        emit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.push_semantic_site_refinement(refinement);
        let scope = SemanticSiteScope { emitter: self };
        emit(&mut *scope.emitter)
    }

    /// Retain the site of the terminal control record, which is returned as data
    /// rather than emitted through an ordinary value/effect method.
    fn set_terminal_semantic_site(&mut self, _site: Option<SemanticSiteRef<'_>>) {}

    /// Declare or clear the verified execute-once phase partition of the
    /// current instruction. Emitters that retain function structure use this
    /// metadata to preserve compound member identity, fault priority, the final
    /// checkpoint, and continuation transfer. Ordinary lowering backends may
    /// ignore it because the emitted operations and returned control remain the
    /// executable semantics.
    fn set_compound_instruction(&mut self, _spec: Option<CompoundInstructionSpecRef<'_>>) {}

    // ───────────────────────── required core ─────────────────────────

    /// A fresh, unconstrained temporary of the given width.
    fn temp(&mut self, bits: u16) -> Self::Value;

    /// Materialize one architectural choice observation.
    ///
    /// The returned value is stable at all uses. Correlation between separate
    /// calls is governed only by the request's scope and optional correlation
    /// key; target-language poison is forbidden.
    fn choice(&mut self, request: ChoiceRequest) -> Self::Value;

    /// An unsigned immediate constant.
    fn imm(&mut self, value: u64, bits: u16) -> Self::Value;

    /// An arbitrary-width unsigned immediate, encoded as little-endian 64-bit
    /// limbs. Bits above `bits` are discarded. The default expansion is exact:
    /// it assembles the value from narrow constants, shifts, and ORs, so an
    /// adapter can support wide constants without a target-specific override.
    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> Self::Value {
        let low_bits = bits.min(64);
        let low = limbs.first().copied().unwrap_or(0) & low_mask(low_bits);
        let mut value = self.imm(low, low_bits);
        if bits <= 64 {
            return value;
        }
        value = self.zext(value, bits);
        for (index, &limb) in limbs.iter().enumerate().skip(1) {
            let offset = (index as u32) * 64;
            if offset >= u32::from(bits) {
                break;
            }
            let limb_bits = (u32::from(bits) - offset).min(64) as u16;
            let part = self.imm(limb & low_mask(limb_bits), limb_bits);
            let part = self.zext(part, bits);
            let shift = self.imm(offset as u64, bits);
            let part = self.binop(BinOp::Shl, part, shift, bits);
            value = self.binop(BinOp::Or, value, part, bits);
        }
        value
    }

    /// Convenience constructor for constants that fit in 128 bits.
    fn imm_u128(&mut self, value: u128, bits: u16) -> Self::Value {
        self.imm_wide(&[value as u64, (value >> 64) as u64], bits)
    }

    /// Read an architectural register (identity + access width).
    fn reg(&mut self, reg: RegisterDesc) -> Self::Value;

    /// Integer binary op. `MulWide*` return a value of `2 * bits`.
    fn binop(&mut self, op: BinOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value;

    /// Integer unary op.
    fn unop(&mut self, op: UnOp, a: Self::Value, bits: u16) -> Self::Value;

    /// Integer comparison, producing a 1-bit value.
    fn compare(&mut self, op: CmpOp, a: Self::Value, b: Self::Value) -> Self::Value;

    /// Zero-extend to a wider width.
    fn zext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value;
    /// Sign-extend to a wider width.
    fn sext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value;
    /// Truncate to a narrower width.
    fn trunc(&mut self, value: Self::Value, to_bits: u16) -> Self::Value;

    /// Materialize a fresh, independent value equal to `value` at `bits` width.
    ///
    /// This backs [`MicroOpRef::Snapshot`](crate::vm::MicroOpRef::Snapshot): it
    /// captures `value` at the current program point so a later write to any
    /// architectural storage `value` aliases cannot change the captured result.
    /// The default reproduces the historical `value | 0` materialization, so an
    /// emitter that does not override it behaves exactly as the previous
    /// hand-written snapshot did. Emitters that model an explicit copy/identity
    /// node may override this to keep a misleading `OR 0` out of their output.
    fn snapshot(&mut self, value: Self::Value, bits: u16) -> Self::Value {
        let zero = self.imm(0, bits);
        self.binop(BinOp::Or, value, zero, bits)
    }

    /// Load from `addr` (a computed address value in the target IR) according to
    /// a validated guest-memory contract. The result width is
    /// `request.data_width_bits`.
    fn load(&mut self, addr: Self::Value, request: MemoryAccessRequest) -> Self::Value;
    /// Guarded load whose architectural access fault is returned as a one-bit
    /// result instead of terminating the instruction. A false guard returns
    /// `(zero, false)` without an access. An access fault returns `(zero, true)`;
    /// binding failures and host errors must still fail emission/execution.
    /// The request retains the attempted access's ordinary memory contract.
    fn load_try(
        &mut self,
        _addr: Self::Value,
        _cond: Self::Value,
        _request: MemoryAccessRequest,
    ) -> (Self::Value, Self::Value) {
        panic!("backend admitted fault-reporting loads without implementing them")
    }

    /// Admit exact guard suppression and reporting of architectural access
    /// faults before opening an instruction boundary.
    fn preflight_fault_reporting_load(&self) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("fault-reporting load")
            .with_detail("backend must report access faults and preserve false-guard suppression"))
    }
    /// Store `value` to `addr` according to a validated guest-memory contract.
    fn store(&mut self, addr: Self::Value, value: Self::Value, request: MemoryAccessRequest);

    /// Try to load through a decoded structured memory address without first
    /// flattening it to value arithmetic.
    ///
    /// Returning `None` promises that no target-IR mutation occurred and asks
    /// [`LiftCtx`](crate::LiftCtx) to use the ordinary fully computed-address
    /// path. Returning `Some` means the complete access was emitted.
    fn try_load_decoded_memory(
        &mut self,
        _address: DecodedMemoryAddress,
        _request: MemoryAccessRequest,
    ) -> Option<Self::Value> {
        None
    }

    /// Try to store through a decoded structured memory address without first
    /// flattening it to value arithmetic.
    ///
    /// Returning `false` promises that no target-IR mutation occurred and asks
    /// [`LiftCtx`](crate::LiftCtx) to use the ordinary fully computed-address
    /// path. Returning `true` means the complete access was emitted.
    fn try_store_decoded_memory(
        &mut self,
        _address: DecodedMemoryAddress,
        _value: Self::Value,
        _request: MemoryAccessRequest,
    ) -> bool {
        false
    }
    /// Conditionally store `value` to `addr` iff `cond` (a 1-bit predicate) is set
    /// — a predicated store where a false predicate touches *no* memory. This is
    /// distinct from `load → select → store`, which would fault on an unmapped
    /// masked-off address (`VPSCATTER`, `VMOVDQU32 [mem]{k}`). Default: an opaque
    /// predicated-store intrinsic; adapters with a native masked store
    /// (`llvm.masked.store`, a predicated store opcode) override it.
    fn store_cond(
        &mut self,
        addr: Self::Value,
        value: Self::Value,
        cond: Self::Value,
        request: MemoryAccessRequest,
    ) {
        request
            .validate()
            .expect("IrEmitter::store_cond requires a valid memory request");
        self.volatile_intrinsic("mem.store.cond", &[addr, value, cond], &[]);
    }
    /// Conditionally load `[addr]` iff `cond` (a 1-bit predicate) is set, else the
    /// request's declared false-load value. Conventional requests use zero and a
    /// false predicate performs *no* memory access and never faults (`VMASKMOV`
    /// loads, `VMOVDQU32 {k}{z}` loads).
    /// The read dual of [`store_cond`](IrEmitter::store_cond); default: an opaque
    /// non-faulting predicated-load intrinsic; adapters with a native masked load
    /// (`llvm.masked.load`, a predicated load opcode) override it.
    fn load_cond(
        &mut self,
        addr: Self::Value,
        cond: Self::Value,
        request: MemoryAccessRequest,
    ) -> Self::Value {
        request
            .validate()
            .expect("IrEmitter::load_cond requires a valid memory request");
        self.intrinsic_value("mem.load.cond", &[addr, cond], request.data_width_bits)
    }
    /// Write-permission probe of `request.data_width_bits` at `addr`: raise
    /// exactly the faults a store of that width there would raise (paging,
    /// protection, segment checks already applied to `addr`), but transfer
    /// no data and change no memory. With `cond` (a 1-bit predicate) the probe
    /// is performed only when it is set and `request.guard` states the false
    /// side; without it the request is unconditional. Emitted where an
    /// instruction faults on operand bytes it does not write (`FXSAVE`'s
    /// reserved area, masked `VEXTRACT*` destinations, `ENTER`'s stack top).
    /// Default: an opaque volatile `mem.probe.write` intrinsic; adapters with a
    /// permission-check primitive override it.
    fn probe_write(
        &mut self,
        addr: Self::Value,
        cond: Option<Self::Value>,
        request: MemoryAccessRequest,
    ) {
        request
            .validate()
            .expect("IrEmitter::probe_write requires a valid memory request");
        match cond {
            Some(cond) => self.volatile_intrinsic("mem.probe.write.cond", &[addr, cond], &[]),
            None => self.volatile_intrinsic("mem.probe.write", &[addr], &[]),
        }
    }

    /// Write an architectural register. The descriptor's width is the write
    /// width; the adapter applies the manifest's [`WriteRules`](crate::register::WriteRules)
    /// (x86 32→64 zero-extend, SIMD zeroing).
    fn write_reg(&mut self, reg: RegisterDesc, value: Self::Value);

    /// Whether false predicates suppress architectural writes themselves,
    /// including parent-register clearing and write-policy effects.
    fn preserves_guarded_register_writes(&self) -> bool {
        false
    }

    /// Commit a register write only when the one-bit predicate is true.
    /// A select followed by an unconditional write does not satisfy this hook.
    /// Checked execution rejects unsupported backends before any mutation.
    fn write_reg_cond_with_policy(
        &mut self,
        _reg: RegisterDesc,
        _value: Self::Value,
        _cond: Self::Value,
        _policy: RegisterWritePolicy,
    ) {
        panic!("backend does not preserve guarded register writes");
    }

    /// Guard the complete explicit parent write, preserving its extension rule.
    fn write_reg_cond_with_parent(
        &mut self,
        reg: RegisterDesc,
        value: Self::Value,
        cond: Self::Value,
        parent_bits: u16,
        extension: FormRegisterWriteExtension,
    ) {
        let (reg, value, policy) = match extension {
            FormRegisterWriteExtension::Preserve => (
                if parent_bits == reg.bits {
                    RegisterDesc::new(reg.id.at_offset(0), parent_bits)
                } else {
                    reg
                },
                value,
                if parent_bits == reg.bits {
                    RegisterWritePolicy::Default
                } else {
                    RegisterWritePolicy::Merge
                },
            ),
            FormRegisterWriteExtension::ZeroExtend => (
                RegisterDesc::new(reg.id.at_offset(0), parent_bits),
                self.zext(value, parent_bits),
                RegisterWritePolicy::Default,
            ),
            FormRegisterWriteExtension::SignExtend => (
                RegisterDesc::new(reg.id.at_offset(0), parent_bits),
                self.sext(value, parent_bits),
                RegisterWritePolicy::Default,
            ),
        };
        self.write_reg_cond_with_policy(reg, value, cond, policy);
    }

    fn write_reg_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: Self::Value,
        _policy: RegisterWritePolicy,
    ) {
        self.write_reg(reg, value);
    }

    /// Write a decoded register slice with an explicit architectural parent
    /// contract.  This is the target-neutral primitive for instructions whose
    /// destination register is selected by the decoder rather than named by
    /// the semantic source.
    fn write_reg_with_parent(
        &mut self,
        reg: RegisterDesc,
        value: Self::Value,
        parent_bits: u16,
        extension: FormRegisterWriteExtension,
    ) {
        match extension {
            FormRegisterWriteExtension::Preserve => {
                if parent_bits == reg.bits {
                    self.write_reg(RegisterDesc::new(reg.id.at_offset(0), parent_bits), value);
                } else {
                    self.write_reg_with_policy(reg, value, RegisterWritePolicy::Merge);
                }
            }
            FormRegisterWriteExtension::ZeroExtend => {
                let value = self.zext(value, parent_bits);
                self.write_reg(RegisterDesc::new(reg.id.at_offset(0), parent_bits), value);
            }
            FormRegisterWriteExtension::SignExtend => {
                let value = self.sext(value, parent_bits);
                self.write_reg(RegisterDesc::new(reg.id.at_offset(0), parent_bits), value);
            }
        }
    }

    /// Retain one typed indexed-bank read marker. Recorders override this hook;
    /// ordinary lowering backends may ignore it because
    /// [`Self::read_indexed_register`] emits the exact gather expansion too.
    fn declare_indexed_register_read(&mut self, _bank: IndexedRegisterBank, _index: Self::Value) {}

    /// Retain one typed indexed-bank write marker. The marker carries both the
    /// selector and write value; the exact per-slot scatter follows separately.
    fn declare_indexed_register_write(
        &mut self,
        _bank: IndexedRegisterBank,
        _index: Self::Value,
        _value: Self::Value,
    ) {
    }

    /// Read a runtime-selected member of a verified architectural bank.
    ///
    /// The default emits a stable typed marker followed by an exact select-tree
    /// gather. The initial choice only totalizes an impossible out-of-bounds
    /// path; concrete semantic-program verification proves the selector is in
    /// range before this method can run.
    fn read_indexed_register(
        &mut self,
        bank: IndexedRegisterBank,
        index: Self::Value,
    ) -> Self::Value {
        bank.validate()
            .expect("indexed register bank must validate before emitter mutation");
        self.declare_indexed_register_read(bank, index.clone());
        let mut result = self.choice(
            ChoiceTemplate::new(
                ChoiceKind::ConstrainedUnpredictable,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::Any,
            )
            .resolve(bank.element_bits()),
        );
        for slot in 0..bank.count() {
            let candidate = self.reg(
                bank.register(slot)
                    .expect("loop index is within the validated bank"),
            );
            let constant = self.imm(u64::from(slot), bank.index_bits());
            let selected = self.compare(crate::CmpOp::Eq, index.clone(), constant);
            result = self.select(selected, candidate, result);
        }
        result
    }

    /// Write a runtime-selected member of a verified architectural bank.
    ///
    /// The default retains a typed marker and emits an exact per-member
    /// select/read/modify/write scatter, preserving aliases in backends that only
    /// expose ordinary architectural register operations.
    fn write_indexed_register(
        &mut self,
        bank: IndexedRegisterBank,
        index: Self::Value,
        value: Self::Value,
    ) {
        bank.validate()
            .expect("indexed register bank must validate before emitter mutation");
        self.declare_indexed_register_write(bank, index.clone(), value.clone());
        for slot in 0..bank.count() {
            let register = bank
                .register(slot)
                .expect("loop index is within the validated bank");
            let current = self.reg(register);
            let constant = self.imm(u64::from(slot), bank.index_bits());
            let selected = self.compare(crate::CmpOp::Eq, index.clone(), constant);
            let merged = self.select(selected, value.clone(), current);
            self.write_reg(register, merged);
        }
    }

    // ── Architectural values with out-of-band state ──

    /// Whether this backend preserves the complete contract of `kind`, not
    /// merely its ordinary payload bits. This preflight query must not mutate
    /// target IR or backend architectural state. The conservative default is
    /// false.
    fn supports_architectural_value_kind(&self, _kind: &ArchitecturalValueKindDesc) -> bool {
        false
    }

    /// Whether this backend implements one exact architecture-owned typed
    /// operation revision. This preflight query must not mutate target IR or
    /// backend architectural state. The conservative default is false.
    fn supports_architectural_value_operation(
        &self,
        _operation: &ArchitecturalValueOperationDesc,
    ) -> bool {
        false
    }

    /// Low-level hook used only after [`ArchitecturalValueSession`](crate::ArchitecturalValueSession)
    /// has completed capability and type preflight.
    fn emit_architectural_register_read(
        &mut self,
        _kind: &ArchitecturalValueKindDesc,
        _register: RegisterDesc,
    ) -> Self::Value {
        panic!("backend advertised an architectural value kind without implementing register reads")
    }

    /// Low-level admitted architectural register write.
    fn emit_architectural_register_write(
        &mut self,
        _kind: &ArchitecturalValueKindDesc,
        _register: RegisterDesc,
        _payload: Self::Value,
    ) {
        panic!(
            "backend advertised an architectural value kind without implementing register writes"
        )
    }

    /// Low-level admitted architectural memory load.
    fn emit_architectural_memory_load(
        &mut self,
        _kind: &ArchitecturalValueKindDesc,
        _address: Self::Value,
        _request: MemoryAccessRequest,
    ) -> Self::Value {
        panic!("backend advertised an architectural value kind without implementing memory loads")
    }

    /// Low-level admitted architectural memory store.
    fn emit_architectural_memory_store(
        &mut self,
        _kind: &ArchitecturalValueKindDesc,
        _address: Self::Value,
        _payload: Self::Value,
        _request: MemoryAccessRequest,
    ) {
        panic!("backend advertised an architectural value kind without implementing memory stores")
    }

    /// Low-level admitted architecture-owned operation. `output_payload_type`
    /// is the ordinary representation of the declared semantic result.
    fn emit_architectural_value_operation(
        &mut self,
        _operation: &ArchitecturalValueOperationDesc,
        _arguments: &[Self::Value],
        _output_payload_type: crate::ValueType,
    ) -> Self::Value {
        panic!("backend advertised an architectural value operation without implementing it")
    }

    /// Ternary select (`cond ? if_true : if_false`).
    fn select(
        &mut self,
        cond: Self::Value,
        if_true: Self::Value,
        if_false: Self::Value,
    ) -> Self::Value;

    /// Execute one validated structured opaque operation. Every output belongs
    /// to this one invocation; an implementation must not re-execute the
    /// operation independently per result. Implementations validate the
    /// descriptor and resource costs before mutating their target IR.
    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[Self::Value],
    ) -> smallvec::SmallVec<[Self::Value; 4]>;

    /// Which complex opaque families should be expanded into ordinary IR.
    ///
    /// Default is [`OpaqueExpansion::NONE`]: AES/SHA/sin/cos stay structured
    /// opaque boundaries. Override to [`OpaqueExpansion::CRYPTO`] /
    /// [`OpaqueExpansion::MATH`] / [`OpaqueExpansion::ALL`] to emit the
    /// authored micro-op stream instead.
    fn opaque_expansion(&self) -> OpaqueExpansion {
        OpaqueExpansion::NONE
    }

    /// Which segmentation model address formation follows.
    ///
    /// Default is [`crate::SegmentationModel::Flat`], the historical output.
    /// Override to [`crate::SegmentationModel::Architectural`] to have every
    /// access in a segmented mode checked against, and translated through, the
    /// architecture's hidden descriptor caches (see [`crate::segmentation`]).
    /// Such an emitter must preserve guarded faults.
    fn segmentation_model(&self) -> crate::SegmentationModel {
        crate::SegmentationModel::Flat
    }

    /// Admit a structured opaque contract before any target-IR or architectural
    /// state mutation. The default fails closed: dropping declared
    /// register/memory/fault/control facts to fall-through or pure IR is unsound.
    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("structured opaque contract").with_detail(
            "backend must retain the descriptor's complete state, memory, fault, control, and ordering contract",
        ))
    }

    /// Admit the one operand-free opaque boundary that carries an exact source
    /// form. Core calls this only after validating descriptor arity and before
    /// [`Self::begin_instruction`]. Accepting it promises the backend retains
    /// this descriptor as the original instruction form, not merely as a
    /// generic opaque call.
    fn preflight_preserved_opaque_form(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new(
            "preserved opaque instruction form",
        )
        .with_detail(
            "backend must retain the validated zero-operand preserved-form descriptor as the original source form",
        ))
    }

    /// Admit atomic, exclusive, and compare-exchange semantics before emission.
    /// Returning `Ok(())` promises that atomicity, reservation state, and memory
    /// ordering are retained exactly; a load/store expansion is not sufficient.
    fn preflight_atomic_contract(&self) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("atomic memory contract").with_detail(
            "backend must retain atomicity, reservation state, and ordering rather than lower to ordinary memory operations",
        ))
    }

    /// Admit unprivileged atomic RMW and compare-exchange contracts.
    fn preflight_unprivileged_atomic_contract(&self) -> Result<(), crate::BackendCapabilityError> {
        self.preflight_atomic_contract()
    }

    /// Admit unprivileged exclusive transfers and their reservation effects.
    fn preflight_unprivileged_exclusive_contract(
        &self,
    ) -> Result<(), crate::BackendCapabilityError> {
        self.preflight_atomic_contract()
    }

    /// Admit a typed barrier before emission. A successful backend must retain
    /// its kind, ordering, scope, domain, access class, and completion rule.
    fn preflight_fence_contract(&self) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("fence contract").with_detail(
            "backend must retain barrier scope and completion semantics rather than emit a generic fall-through",
        ))
    }

    /// Admit a resolved fence. Backends with only the common fence
    /// capability retain their existing contract.
    fn preflight_fence_request(
        &self,
        _request: &FenceRequest,
    ) -> Result<(), crate::BackendCapabilityError> {
        self.preflight_fence_contract()
    }

    /// Admit clearing one local reservation monitor in the current execution
    /// context. This changes monitor state without a byte access or a barrier.
    /// A successful backend must retain the named monitor effect exactly.
    fn preflight_reservation_clear(
        &self,
        _reservation: crate::ReservationId,
    ) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("reservation clear").with_detail(
            "backend must clear the named local monitor; a no-op, ordinary store or fence is insufficient",
        ))
    }

    /// Admit retaining or resolving one guest atomicity policy before any
    /// instruction mutation. A consumer must preserve the complete compound
    /// access and its guest-state-dependent guarantees. The default refuses;
    /// ordinary or sequential per-event accesses are not a substitute.
    fn preflight_guest_atomicity(
        &self,
        _policy: crate::GuestAtomicityPolicy,
    ) -> Result<(), crate::BackendCapabilityError> {
        Err(crate::BackendCapabilityError::new("guest atomicity policy")
            .with_detail("backend must retain or resolve the policy and complete compound access"))
    }

    /// Clear one local reservation monitor. Verified execution calls
    /// `preflight_reservation_clear` before opening the instruction boundary.
    fn clear_reservation(&mut self, _reservation: crate::ReservationId) {
        panic!("backend must implement its admitted reservation-clear contract")
    }

    /// Admit the selected form-level recompilation contract before an
    /// instruction boundary is opened. `Reject` is additionally enforced by
    /// core; `PreserveForm` may only be accepted by a backend that retains the
    /// original decoded form and its sequencing.
    fn preflight_recompilation_disposition(
        &self,
        disposition: crate::RecompilationDisposition,
    ) -> Result<(), crate::BackendCapabilityError> {
        match disposition {
            crate::RecompilationDisposition::Lower => Ok(()),
            crate::RecompilationDisposition::PreserveForm => Err(
                crate::BackendCapabilityError::new("original instruction form preservation")
                    .with_detail(
                        "backend must retain the decoded form and sequencing; lowering it to an ordinary no-op is forbidden",
                    ),
            ),
            crate::RecompilationDisposition::Reject => Err(
                crate::BackendCapabilityError::new("recompilation disposition")
                    .with_detail("the semantic provider requires rejection"),
            ),
        }
    }
    /// Legacy opaque side effect. This compatibility helper constructs an
    /// explicit conservative descriptor with unknown memory/fault behavior.
    fn intrinsic(&mut self, name: &str, args: &[Self::Value], clobbers: &[RegisterId]) {
        let outputs = self.opaque_intrinsic(
            OpaqueIntrinsic::legacy_effect(name, args.len(), clobbers, false),
            args,
        );
        assert!(
            outputs.is_empty(),
            "effect-only opaque intrinsic produced values"
        );
    }

    /// An opaque side effect the optimizer must never remove or reorder
    /// (`CPUID`, memory-mapped I/O, barriers).
    fn volatile_intrinsic(&mut self, name: &str, args: &[Self::Value], clobbers: &[RegisterId]) {
        let outputs = self.opaque_intrinsic(
            OpaqueIntrinsic::legacy_effect(name, args.len(), clobbers, true),
            args,
        );
        assert!(
            outputs.is_empty(),
            "effect-only opaque intrinsic produced values"
        );
    }

    /// Announce the [`RoundSrc`](crate::vm::RoundSrc) of the FP operation about
    /// to be emitted, before it is collapsed to a [`RoundMode`].
    ///
    /// `RoundMode::Dynamic` says only "read the architectural control register";
    /// it does not say *which*, and x86 alone has two (MXCSR for SSE/AVX, x87
    /// FPCW for the x87 stack), which differ in more than the rounding field —
    /// FPCW's PC also narrows the significand. A consumer that has to resolve a
    /// dynamic mode therefore needs the register identity, and the VM otherwise
    /// discards it at the `RoundSrc` → `RoundMode` boundary.
    ///
    /// Defaulted to a no-op: an emitter that lowers `Dynamic` natively, or that
    /// never resolves it, needs nothing here. The reference evaluator overrides
    /// it so that refusing an unresolved rounding can name the register the
    /// program actually depended on.
    fn note_rounding_source(&mut self, _source: crate::vm::RoundSrc) {}

    /// An opaque operation that *produces* a value of `bits` width. This is the
    /// escape hatch every extension defaults onto — an unmapped or
    /// not-natively-lowered op becomes a named opaque call instead of a compile
    /// error. (Extends the design's `intrinsic`, which yields no result.)
    fn intrinsic_value(&mut self, name: &str, args: &[Self::Value], bits: u16) -> Self::Value {
        let mut outputs =
            self.opaque_intrinsic(OpaqueIntrinsic::legacy_value(name, args.len(), bits), args);
        assert_eq!(outputs.len(), 1, "single-output opaque intrinsic arity");
        outputs.remove(0)
    }

    /// Raise an architectural fault.
    fn fault(&mut self, kind: FaultKind);

    /// Select how faults observe preceding effects in this semantic fragment.
    /// Recorders preserve this metadata; direct emitters may ignore it when they
    /// do not construct exceptional control flow.
    fn set_transaction_model(&mut self, _model: TransactionModel) {}

    fn set_progress_model(&mut self, _model: ProgressModel) {}

    /// Make preceding effects visible on subsequent exceptional exits. This is
    /// an architectural commit checkpoint, not a hardware memory fence.
    fn commit_effects(&mut self) {
        self.volatile_intrinsic("arch.commit", &[], &[]);
    }

    // ─────────────────────── provided extensions ───────────────────────

    /// A signed immediate, sign-extended to `bits`.
    fn imm_signed(&mut self, value: i64, bits: u16) -> Self::Value {
        if bits <= 64 {
            return self.imm(value as u64, bits);
        }
        let mut limbs = vec![if value < 0 { u64::MAX } else { 0 }; usize::from(bits).div_ceil(64)];
        limbs[0] = value as u64;
        self.imm_wide(&limbs, bits)
    }

    // ── Guarded faults & multi-output ops (the micro-op VM must-adds) ──

    /// Whether this emitter preserves a guarded fault as exceptional control,
    /// either by lowering the edge now or by retaining a typed node for a later
    /// capability-checked replay. The VM checks this before any backend mutation.
    fn preserves_guarded_faults(&self) -> bool {
        false
    }

    /// Preserve an explicit modeled-domain check, whose failure stops execution
    /// as unsupported instead of assuming the predicate or inventing a CPU fault.
    fn preserves_requirements(&self) -> bool {
        false
    }

    /// Continue iff the predicate is true. Checked architecture extensions must
    /// preflight `preserves_requirements` before the first emitter mutation.
    fn require(&mut self, pred: Self::Value, _reason: &'static str) {
        self.volatile_intrinsic("analysis.require", &[pred], &[]);
    }

    /// A **guarded** fault: raise `kind` iff `cond` (a 1-bit value) is set, and —
    /// for a restartable [`FaultClass::Fault`](crate::fault::FaultClass) — commit
    /// no register/memory writes on the taken edge. This is the one exception to
    /// "control flow is never emitted": it guards the trapping op itself
    /// (`DIV` #DE, `BOUND` #BR, `INTO` #OF, MIPS `TEQ`). The default lowers to an
    /// opaque marker for source compatibility. Checked VM execution never calls
    /// this default unless [`Self::preserves_guarded_faults`] is overridden.
    fn trap_if(&mut self, cond: Self::Value, kind: FaultKind) {
        let _ = kind;
        self.intrinsic("trap.guarded", &[cond], &[]);
    }

    /// Whether [`Self::trap_if_with_error_code`] retains the error code. When
    /// false (the default) a lift that raises error-code faults keeps
    /// [`crate::FidelityReasons::MISSING_FAULT_DETAIL`] in its fidelity.
    fn preserves_fault_error_codes(&self) -> bool {
        false
    }

    /// A guarded fault that delivers an architectural error code with the
    /// fault: raise `kind` iff the 1-bit `cond` is set, reporting `error_code`
    /// (any width; x86 uses 32-bit codes such as `#GP(selector)`). Everything
    /// [`Self::trap_if`] says about the taken edge applies.
    ///
    /// Additive: the default forwards to [`Self::trap_if`] and drops the code,
    /// which is why [`Self::preserves_fault_error_codes`] defaults to false.
    fn trap_if_with_error_code(
        &mut self,
        cond: Self::Value,
        kind: FaultKind,
        error_code: Self::Value,
    ) {
        let _ = error_code;
        self.trap_if(cond, kind);
    }

    /// A **multi-output** opaque op: one execution producing `out_bits.len()`
    /// results (`CPUID`→EAX/EBX/ECX/EDX, `RDRAND`→value+CF, an FP op→value+status,
    /// `STORE_EXCL`→value+success). Re-invoking a single-output intrinsic per
    /// result would re-execute a side-effecting or non-deterministic op, so the
    /// list form is a genuine primitive. The default is a best-effort lowering
    /// (one `intrinsic_value` per output); adapters that can express true
    /// multi-result ops — or need single-execution semantics — override it.
    fn intrinsic_multi(
        &mut self,
        name: &str,
        args: &[Self::Value],
        out_bits: &[u16],
        clobbers: &[RegisterId],
        volatile: bool,
    ) -> smallvec::SmallVec<[Self::Value; 4]> {
        self.opaque_intrinsic(
            OpaqueIntrinsic::legacy_multi(name, args.len(), out_bits, clobbers, volatile),
            args,
        )
    }

    // ── Floating point (default: opaque intrinsic; override for native codegen) ──

    fn fp_binop(&mut self, op: FpOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value {
        self.intrinsic_value(fp_binop_name(op), &[a, b], bits)
    }
    /// Fused multiply-add `a*b + c` with a single rounding (`VFMADD*`, `FMLA`).
    fn fp_fma(&mut self, a: Self::Value, b: Self::Value, c: Self::Value, bits: u16) -> Self::Value {
        self.intrinsic_value("fp.fma", &[a, b, c], bits)
    }
    /// Funnel shift: shift `hi:lo` by `count` and keep one half. `left` keeps
    /// the high half (`llvm.fshl`), otherwise the low half (`llvm.fshr`).
    ///
    /// Defaults to the exact composition
    /// `fshl(hi, lo, n) = (hi << n) | (lo >> (w - n))` and
    /// `fshr(hi, lo, n) = (hi << (w - n)) | (lo >> n)`, with `n == 0` selected
    /// explicitly because the complementary shift would otherwise be a
    /// full-width over-shift. Adapters override when the target has the
    /// operation directly.
    fn funnel_shift(
        &mut self,
        hi: Self::Value,
        lo: Self::Value,
        count: Self::Value,
        left: bool,
        bits: u16,
    ) -> Self::Value {
        let width = self.imm(u64::from(bits), bits);
        let zero = self.imm(0, bits);
        let n = self.binop(BinOp::URem, count, width.clone(), bits);
        let is_zero = self.compare(CmpOp::Eq, n.clone(), zero.clone());
        let raw_complement = self.binop(BinOp::Sub, width, n.clone(), bits);
        // On the `n == 0` path the complement would be the full width, so both
        // amounts are forced to zero there and the final select discards the
        // combined value anyway. Every shift then stays strictly below `bits`.
        let near = self.select(is_zero.clone(), zero.clone(), n);
        let far = self.select(is_zero.clone(), zero, raw_complement);
        let (up, down) = if left { (near, far) } else { (far, near) };
        let shifted_hi = self.binop(BinOp::Shl, hi.clone(), up, bits);
        let shifted_lo = self.binop(BinOp::LShr, lo.clone(), down, bits);
        let combined = self.binop(BinOp::Or, shifted_hi, shifted_lo, bits);
        let identity = if left { hi } else { lo };
        self.select(is_zero, identity, combined)
    }
    /// Element-wise FP unary op with an explicit rounding mode. Defaults to a
    /// per-lane loop — exact, merely slower.
    fn vec_fp_unary_ex(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> Self::Value {
        self.vec_lane_map(a, elem_bits, elem_bits, lanes, |emitter, element| {
            emitter.fp_unop_ex(op, element, elem_bits, round)
        })
    }
    /// Element-wise fused multiply-add with an explicit rounding mode.
    fn vec_fp_fma_ex(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ci = emitter.extract_element(c.clone(), lane, elem_bits);
                    let ri = emitter.fp_fma_ex(ai, bi, ci, elem_bits, round);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise FP width conversion with an explicit rounding mode.
    fn vec_fp_convert_ex(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        round: RoundMode,
    ) -> Self::Value {
        self.vec_lane_map(a, from, to, lanes, |emitter, element| {
            emitter.fp_convert_ex(element, from, to, round)
        })
    }
    /// Element-wise FP → integer with an explicit rounding mode.
    fn vec_fp_to_int_ex(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        self.vec_lane_map(a, from, to, lanes, |emitter, element| {
            emitter.fp_to_int_ex(element, to, signed, round)
        })
    }
    /// Element-wise integer → FP with an explicit rounding mode.
    fn vec_int_to_fp_ex(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        self.vec_lane_map(a, from, to, lanes, |emitter, element| {
            emitter.int_to_fp_ex(element, to, signed, round)
        })
    }
    /// Shared per-lane `extract → f → insert` scaffold for the packed unary
    /// forms, including the ones whose result lane width differs from their
    /// source's.
    fn vec_lane_map(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        mut f: impl FnMut(&mut Self, Self::Value) -> Self::Value,
    ) -> Self::Value {
        let total = to.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let element = emitter.extract_element(a.clone(), lane, from);
                    let result = f(emitter, element);
                    emitter.insert_element(acc, result, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise width cast: each `from`-bit lane becomes a `to`-bit lane.
    /// Widening sign- or zero-extends per `signed`; narrowing truncates.
    /// Defaults to a per-lane `extract → cast → insert` loop — exact, merely
    /// slower.
    fn vec_resize(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
    ) -> Self::Value {
        let total = to.saturating_mul(lanes);
        // One lane is a scalar cast. Building a one-lane vector around it would
        // be the same value, but it puts an `insert` into every stream that
        // resizes a scalar — a VSIB index, an address, a mask — so take the
        // element out and cast it, and let the identity folding handle the rest.
        if lanes == 1 {
            // Lane 0 of width `from` is the low `from` bits, which is a
            // truncation — and `a` is never narrower than `from`, since a
            // resize reads `F * N` bits of it. Spelling it as a truncation
            // rather than `vec.extract` keeps it foldable: an opaque intrinsic
            // would survive into the stream even when both widths already
            // match, which is the common case for an inert cast.
            let element = self.trunc(a, from);
            return if to > from {
                if signed {
                    self.sext(element, to)
                } else {
                    self.zext(element, to)
                }
            } else {
                self.trunc(element, to)
            };
        }
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let element = emitter.extract_element(a.clone(), lane, from);
                    let cast = if to > from {
                        if signed {
                            emitter.sext(element, to)
                        } else {
                            emitter.zext(element, to)
                        }
                    } else {
                        emitter.trunc(element, to)
                    };
                    emitter.insert_element(acc, cast, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise funnel shift. Defaults to a per-lane
    /// `extract → funnel_shift → insert` loop — exact, merely slower.
    fn vec_funnel_shift(
        &mut self,
        hi: Self::Value,
        lo: Self::Value,
        count: Self::Value,
        left: bool,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let h = emitter.extract_element(hi.clone(), lane, elem_bits);
                    let l = emitter.extract_element(lo.clone(), lane, elem_bits);
                    let c = emitter.extract_element(count.clone(), lane, elem_bits);
                    let r = emitter.funnel_shift(h, l, c, left, elem_bits);
                    emitter.insert_element(acc, r, lane, total)
                },
            );
        }
        acc
    }
    fn fp_unop(&mut self, op: FpUnOp, a: Self::Value, bits: u16) -> Self::Value {
        self.intrinsic_value(fp_unop_name(op), &[a], bits)
    }
    /// Fused multiply-add with an explicit rounding mode (`VFMADD*{er}`). Default
    /// lowers to a rounding-tagged intrinsic; `RoundMode::Dynamic` is the plain
    /// `fp.fma` (MXCSR/FPCR rounding).
    fn fp_fma_ex(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        self.intrinsic_value(fp_fma_round_name(round), &[a, b, c], bits)
    }
    /// Unary FP op with an explicit rounding mode (`VSQRTP*{er}`). Only rounding-
    /// bearing unary ops (`sqrt`) are tagged; others fall back to the plain name.
    fn fp_unop_ex(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        self.intrinsic_value(fp_unop_round_name(op, round), &[a], bits)
    }
    fn fp_convert(&mut self, value: Self::Value, _from_bits: u16, to_bits: u16) -> Self::Value {
        self.intrinsic_value("fp.convert", &[value], to_bits)
    }
    /// FP width conversion with an explicit rounding mode. Dynamic rounding is
    /// delegated to [`Self::fp_convert`] so native adapters retain their lowering.
    /// A rounding-free width conversion together with its IEEE status.
    ///
    /// Named untagged because there is no rounding mode to tag: an exact
    /// conversion rounds nothing. It is still a distinct intrinsic from
    /// [`Self::fp_convert`], which produces only a value.
    fn fp_convert_status(
        &mut self,
        value: Self::Value,
        _from_bits: u16,
        to_bits: u16,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair("fp.convert", &[value], to_bits)
    }

    fn fp_convert_ex(
        &mut self,
        value: Self::Value,
        from_bits: u16,
        to_bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        if matches!(round, RoundMode::Dynamic) {
            self.fp_convert(value, from_bits, to_bits)
        } else {
            self.intrinsic_value(fp_convert_round_name(round), &[value], to_bits)
        }
    }
    fn fp_to_int(&mut self, value: Self::Value, to_bits: u16, signed: bool) -> Self::Value {
        let name = if signed { "fp.to_sint" } else { "fp.to_uint" };
        self.intrinsic_value(name, &[value], to_bits)
    }
    /// FP → integer with an explicit rounding mode (`CVTPS2DQ` = MXCSR-rounded vs
    /// `CVTTPS2DQ` = truncate-toward-zero). Default: a rounding-tagged intrinsic so
    /// the two are not conflated; `RoundMode::Dynamic` is the plain `fp.to_sint`.
    fn fp_to_int_ex(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        self.intrinsic_value(fp_to_int_round_name(signed, round), &[value], to_bits)
    }
    fn int_to_fp(&mut self, value: Self::Value, to_bits: u16, signed: bool) -> Self::Value {
        let name = if signed { "sint.to_fp" } else { "uint.to_fp" };
        self.intrinsic_value(name, &[value], to_bits)
    }
    /// Integer → FP conversion with an explicit architectural rounding mode.
    /// Dynamic rounding delegates to [`Self::int_to_fp`].
    fn int_to_fp_ex(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        if matches!(round, RoundMode::Dynamic) {
            self.int_to_fp(value, to_bits, signed)
        } else {
            self.intrinsic_value(int_to_fp_round_name(signed, round), &[value], to_bits)
        }
    }
    /// Floating-point comparison → a 1-bit result. Default: an opaque named
    /// predicate (adapters with native `fcmp` override it).
    fn fp_compare(
        &mut self,
        pred: FpCmp,
        a: Self::Value,
        b: Self::Value,
        _bits: u16,
    ) -> Self::Value {
        self.intrinsic_value(fp_cmp_name(pred), &[a, b], 1)
    }

    // ── Vector / SIMD ──

    /// Extract lane `idx` (`elem_bits` wide).
    fn extract_element(&mut self, vec: Self::Value, idx: u32, elem_bits: u16) -> Self::Value {
        let i = self.imm(idx as u64, 32);
        self.intrinsic_value("vec.extract", &[vec, i], elem_bits)
    }
    /// Insert `elem` at lane `idx`, returning the updated `total_bits`-wide
    /// vector. The result width is explicit because an opaque/default lowering
    /// cannot recover it from an emitter-defined value handle.
    fn insert_element(
        &mut self,
        vec: Self::Value,
        elem: Self::Value,
        idx: u32,
        total_bits: u16,
    ) -> Self::Value {
        let i = self.imm(idx as u64, 32);
        self.intrinsic_value("vec.insert", &[vec, elem, i], total_bits)
    }
    /// Element-wise binary op over `lanes` lanes. Defaults to a semantically
    /// exact per-lane `extract → binop → insert` loop — merely slower — so
    /// adapters override only for performance.
    fn vec_binop(
        &mut self,
        op: BinOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ri = emitter.binop(op, ai, bi, elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise FP binary op (packed `FADD`/`FMUL`/…). Defaults to a per-lane
    /// `extract → fp_binop → insert` loop; the FP domain of the lane comes from
    /// `elem_bits` (32/64), exactly as the scalar `fp_binop` derives it from width.
    fn vec_fp_binop(
        &mut self,
        op: FpOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ri = emitter.fp_binop(op, ai, bi, elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise FP binary op with an explicit rounding mode — the packed
    /// counterpart of [`Self::fp_binop_ex`], and the lowering for
    /// [`MicroOpRef::VecFpBinOpEx`](crate::vm::MicroOpRef::VecFpBinOpEx).
    ///
    /// Value-only, exactly like [`Self::vec_fp_unary_ex`]: a packed IEEE
    /// exception status has no agreed meaning yet (one per lane, or one for the
    /// whole vector), so this op names a rounding *source* without claiming to
    /// produce a status. It therefore uses the single-output rounding-tagged
    /// intrinsic rather than `fp_binop_ex`'s `(value, status)` pair.
    ///
    /// Dynamic rounding is delegated to [`Self::vec_fp_binop`] so native
    /// adapters retain their lowering — the same rule [`Self::fp_convert_ex`]
    /// follows. A dynamically-rounded packed op therefore emits exactly the IR
    /// it did before this micro-op existed, per-lane `fp_binop` and all; only
    /// the *declared* rounding source is new, and that is what the effect
    /// summary reads.
    fn vec_fp_binop_ex(
        &mut self,
        op: FpOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> Self::Value {
        if matches!(round, RoundMode::Dynamic) {
            return self.vec_fp_binop(op, a, b, elem_bits, lanes);
        }
        let total = elem_bits.saturating_mul(lanes);
        let name = fp_round_name(op, round);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ri = emitter.intrinsic_value(name, &[ai, bi], elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }

    /// Element-wise FP binary op reporting **one IEEE status for the whole
    /// vector**: the union of what every lane raised.
    ///
    /// The union is not a simplification. MXCSR has a single set of six sticky
    /// bits and AArch64 `FPSR` likewise, so there is nowhere for a per-lane
    /// status to be written even if one were produced; the architectural
    /// reduction is an OR and this performs it.
    ///
    /// Unlike [`IrEmitter::vec_fp_binop_ex`], this does not collapse to the
    /// status-free packed op under dynamic rounding: the caller asked for the
    /// status, so the per-lane intrinsic has to be the status-bearing one
    /// whatever the rounding mode is.
    fn vec_fp_binop_ex_status(
        &mut self,
        op: FpOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let name = fp_round_name(op, round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let outs =
                        emitter.intrinsic_multi(name, &[ai, bi], &[elem_bits, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return every declared vec_fp_binop_ex_status output"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    /// Element-wise FP unary op (packed `FSQRT`/`FNEG`/`FABS`/`FRINTN`). Defaults to
    /// a per-lane `extract → fp_unop → insert` loop.
    fn vec_fp_unary(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let ri = emitter.fp_unop(op, ai, elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise integer unary op (packed `NEG`/`NOT`/…). Defaults to a per-lane
    /// `extract → unop → insert` loop, so a shared unary mnemonic folds correctly
    /// per lane instead of applying one op across the whole vector.
    fn vec_unop(&mut self, op: UnOp, a: Self::Value, elem_bits: u16, lanes: u16) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let ri = emitter.unop(op, ai, elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise integer→FP convert (packed `SCVTF`/`UCVTF`). Per-lane
    /// `extract → int_to_fp → insert`; the lane width `elem_bits` is both the
    /// source integer width and the result FP width (NEON same-size converts).
    fn vec_int_to_fp(
        &mut self,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
        signed: bool,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let ri = emitter.int_to_fp(ai, elem_bits, signed);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise FP→integer convert toward zero (packed `FCVTZS`/`FCVTZU`).
    /// Per-lane `extract → fp_to_int → insert`; `elem_bits` is both widths.
    fn vec_fp_to_int(
        &mut self,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
        signed: bool,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let ri = emitter.fp_to_int(ai, elem_bits, signed);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise FP compare → per-lane all-ones/all-zeros mask (NEON `FCMEQ`/
    /// `FCMGT`/…). Defaults to a per-lane `extract → fp_compare → select(±1,0) →
    /// insert` loop, mirroring [`Self::vec_compare`] with an FP predicate.
    fn vec_fp_compare(
        &mut self,
        pred: FpCmp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let c = emitter.fp_compare(pred, ai, bi, elem_bits);
                    let ones = emitter.imm_signed(-1, elem_bits);
                    let zeros = emitter.imm(0, elem_bits);
                    let m = emitter.select(c, ones, zeros);
                    emitter.insert_element(acc, m, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise fused multiply-add `a*b + c` with one rounding (NEON `FMLA`/
    /// `FMLS`). Defaults to a per-lane `extract → fp_fma → insert` loop.
    fn vec_fp_fma(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ci = emitter.extract_element(c.clone(), lane, elem_bits);
                    let ri = emitter.fp_fma(ai, bi, ci, elem_bits);
                    emitter.insert_element(acc, ri, lane, total)
                },
            );
        }
        acc
    }
    /// Element-wise comparison → a per-lane mask (all-ones for true, all-zeros for
    /// false; the NEON `CM*` convention). Defaults to a semantically exact per-lane
    /// `extract → compare → select(±1, 0) → insert` loop; adapters with a native
    /// vector compare override it.
    fn vec_compare(
        &mut self,
        pred: CmpOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let c = emitter.compare(pred, ai, bi);
                    let ones = emitter.imm_signed(-1, elem_bits);
                    let zeros = emitter.imm(0, elem_bits);
                    let m = emitter.select(c, ones, zeros);
                    emitter.insert_element(acc, m, lane, total)
                },
            );
        }
        acc
    }
    /// Cross-lane reduction: fold every lane of `a` to a single `elem_bits`-wide
    /// scalar (NEON `ADDV`/`SMAXV`/…). Defaults to a left fold — extract lane 0,
    /// then combine each remaining lane (add, or a signed/unsigned max/min via
    /// compare+select). Adapters with a native horizontal op override it.
    fn vec_reduce(
        &mut self,
        kind: ReduceKind,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let mut acc = self
            .with_semantic_site_refinement(SemanticSiteRefinement::new().with_lane(0), |emitter| {
                emitter.extract_element(a.clone(), 0, elem_bits)
            });
        for lane in 1..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let li = emitter.extract_element(a.clone(), lane, elem_bits);
                    match kind {
                        ReduceKind::Add => emitter.binop(BinOp::Add, acc, li, elem_bits),
                        _ => {
                            let pred = match kind {
                                ReduceKind::SMax => CmpOp::SGt,
                                ReduceKind::UMax => CmpOp::UGt,
                                ReduceKind::SMin => CmpOp::SLt,
                                _ => CmpOp::ULt, // UMin
                            };
                            let c = emitter.compare(pred, acc.clone(), li.clone());
                            emitter.select(c, acc, li)
                        }
                    }
                },
            );
        }
        acc
    }
    /// Per-lane variable shift by a **signed** count (NEON `SSHL`/`USHL`): a
    /// non-negative count shifts left, a negative count shifts right by its
    /// magnitude (arithmetic when `signed`, logical otherwise). Per the ISA the
    /// count is only the sign-extended low byte of each element (`SInt(Elem<7:0>)`,
    /// −128..127), so wider lanes must not read their high bits as part of the
    /// count. Defaults to a per-lane extract → sign-test → select(left, right) →
    /// insert loop.
    fn vec_shift_var(
        &mut self,
        a: Self::Value,
        count: Self::Value,
        signed: bool,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let right_op = if signed { BinOp::AShr } else { BinOp::LShr };
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    // The shift amount is the signed low byte of the count element.
                    let ci_full = emitter.extract_element(count.clone(), lane, elem_bits);
                    let ci = if elem_bits > 8 {
                        let low = emitter.trunc(ci_full, 8);
                        emitter.sext(low, elem_bits)
                    } else {
                        ci_full
                    };
                    let zero = emitter.imm(0, elem_bits);
                    let is_neg = emitter.compare(CmpOp::SLt, ci.clone(), zero.clone());
                    let neg_c = emitter.binop(BinOp::Sub, zero.clone(), ci.clone(), elem_bits);
                    let magnitude = emitter.select(is_neg.clone(), neg_c, ci);

                    // Raw target-IR shifts are partial at count >= width. Totalize the
                    // architectural operation before constructing either direction so
                    // an out-of-range inactive arm cannot introduce poison either.
                    let width = emitter.imm(u64::from(elem_bits), elem_bits);
                    let in_range = emitter.compare(CmpOp::ULt, magnitude.clone(), width);
                    let safe_magnitude = emitter.select(in_range.clone(), magnitude, zero.clone());
                    let left =
                        emitter.binop(BinOp::Shl, ai.clone(), safe_magnitude.clone(), elem_bits);
                    let right = emitter.binop(right_op, ai.clone(), safe_magnitude, elem_bits);
                    let shifted = emitter.select(is_neg.clone(), right, left);

                    // Positive out-of-range counts yield zero. Negative counts do too
                    // for USHL; SSHL instead fills with the source sign bit.
                    let negative_oob = if signed {
                        let sign = emitter.compare(CmpOp::SLt, ai, zero.clone());
                        let ones = emitter.imm_signed(-1, elem_bits);
                        emitter.select(sign, ones, zero.clone())
                    } else {
                        zero.clone()
                    };
                    let out_of_range = emitter.select(is_neg, negative_oob, zero);
                    let r = emitter.select(in_range, shifted, out_of_range);
                    emitter.insert_element(acc, r, lane, total)
                },
            );
        }
        acc
    }
    /// Blend a computed vector with the old destination per an AVX-512 write-mask:
    /// element lane `i` takes `computed[i]` when mask bit `i` is set, else `0`
    /// (zeroing `{z}`) or `old[i]` (merging). Default: per-lane extract → test bit
    /// → select → insert.
    fn mask_blend(
        &mut self,
        computed: Self::Value,
        old: Self::Value,
        mask: Self::Value,
        elem_bits: u16,
        lanes: u16,
        zeroing: bool,
    ) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let c = emitter.extract_element(computed.clone(), lane, elem_bits);
                    let pos = emitter.imm(lane as u64, 64);
                    let shifted = emitter.binop(BinOp::LShr, mask.clone(), pos, 64);
                    let one = emitter.imm(1, 64);
                    let bit = emitter.binop(BinOp::And, shifted, one, 64);
                    let zero64 = emitter.imm(0, 64);
                    let set = emitter.compare(CmpOp::Ne, bit, zero64);
                    let fallback = if zeroing {
                        emitter.imm(0, elem_bits)
                    } else {
                        emitter.extract_element(old.clone(), lane, elem_bits)
                    };
                    let r = emitter.select(set, c, fallback);
                    emitter.insert_element(acc, r, lane, total)
                },
            );
        }
        acc
    }
    fn shuffle(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        _mask: &[u8],
        total_bits: u16,
    ) -> Self::Value {
        self.intrinsic_value("vec.shuffle", &[a, b], total_bits)
    }
    /// Splat a scalar (`elem_bits` wide) across `lanes` lanes. Defaults to a
    /// repeated-insert chain seeded at the correct total width — a 0-bit seed
    /// would leave typed backends (which size `insert_element`'s result from
    /// the vector's declared width) stuck at 0 bits, so `elem_bits` is required.
    fn broadcast(&mut self, scalar: Self::Value, elem_bits: u16, lanes: u16) -> Self::Value {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        for lane in 0..lanes as u32 {
            acc = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| emitter.insert_element(acc, scalar.clone(), lane, total),
            );
        }
        acc
    }

    /// Constant byte-substitution table lookup: `dst = table[idx & (len-1)]`,
    /// zero-extended to `bits`. `table.len()` must be a power of two. Default
    /// lowers to a *balanced `Cmp`+`Select` decision tree* over the constant
    /// entries — pure IR, no opaque intrinsic (one bit of `idx` per level). An
    /// adapter with a native constant table (a global array + indexed load)
    /// overrides this. Faithfully models AES/SM4/DES S-boxes etc.
    fn lut(&mut self, idx: Self::Value, table: &[u8], bits: u16) -> Self::Value {
        // Bottom-up: pair adjacent entries selecting on bit 0, then bit 1, …
        // so the same bit-test `cond` is shared across a whole level.
        let mut level: Vec<Self::Value> = table.iter().map(|&b| self.imm(b as u64, bits)).collect();
        let mut bitpos = 0u16;
        while level.len() > 1 {
            let sh = self.imm(bitpos as u64, bits);
            let shifted = self.binop(BinOp::LShr, idx.clone(), sh, bits);
            let one = self.imm(1, bits);
            let selbit = self.binop(BinOp::And, shifted, one, bits);
            let zero = self.imm(0, bits);
            let cond = self.compare(CmpOp::Ne, selbit, zero);
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < level.len() {
                let lo = level[i].clone();
                let hi = level[i + 1].clone();
                next.push(self.select(cond.clone(), hi, lo)); // bit set → odd (upper) entry
                i += 2;
            }
            if i < level.len() {
                next.push(level[i].clone());
            }
            level = next;
            bitpos += 1;
        }
        level
            .into_iter()
            .next()
            .unwrap_or_else(|| self.imm(0, bits))
    }

    // ── Ordering / atomics ──

    fn fence(&mut self, _request: FenceRequest) {
        self.volatile_intrinsic("fence.typed", &[], &[]);
    }
    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let bits = event.request().data_width_bits;
        let mut args = smallvec::smallvec![addr, value];
        append_memory_event_inputs(&mut args, event.inputs());
        self.intrinsic_value(atomic_name(op), &args, bits)
    }
    /// Load-linked: read `bits` from `addr` and arm the reservation monitor
    /// (ARM `LDXR`, RISC-V `LR`, PPC `lwarx`). Default: a named opaque load.
    fn load_exclusive(
        &mut self,
        addr: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let bits = event.request().data_width_bits;
        let mut args = smallvec::smallvec![addr];
        append_memory_event_inputs(&mut args, event.inputs());
        self.intrinsic_value("atomic.load_exclusive", &args, bits)
    }
    /// Store-conditional: write `value` iff the reservation holds; returns the
    /// 1-bit success (ARM `STXR`, RISC-V `SC`). Default: a named opaque op —
    /// note it can fail spuriously, so it is *not* a compare-and-swap.
    fn store_exclusive(
        &mut self,
        addr: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let mut args = smallvec::smallvec![addr, value];
        append_memory_event_inputs(&mut args, event.inputs());
        self.intrinsic_value("atomic.store_exclusive", &args, 1)
    }
    /// FP binary op with an explicit rounding mode and an IEEE exception-status
    /// output. Returns `(value, status)`. Default lowers to a rounding-tagged
    /// multi-output intrinsic; adapters with native constrained-FP override it.
    ///
    /// A `Dynamic` mode is the untagged name (`fp.add`), and it carries the full
    /// contract of the control register the program named — for x87 FPCW that is
    /// rounding per RC *and* significand narrowing per PC, not RC alone. The
    /// control register is not among the arguments: which register to consult is
    /// recorded by the program's [`RoundSrc`](crate::RoundSrc) and by its
    /// register-read effects, and reading it is the resolver's job.
    fn fp_binop_ex(
        &mut self,
        op: FpOp,
        a: Self::Value,
        b: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let name = fp_round_name(op, round);
        let outs = self.intrinsic_multi(name, &[a, b], &[bits, 32], &[], false);
        assert_eq!(
            outs.len(),
            2,
            "intrinsic_multi must return every declared fp_binop_ex output"
        );
        let value = outs[0].clone();
        let status = outs[1].clone();
        (value, status)
    }

    // ── Status-bearing floating-point operations ──
    //
    // Each mirrors the value-only method above it and additionally returns the
    // IEEE exceptions the operation raised, as a 32-bit `FpExceptionFlags`
    // image. A packed op returns **one** status for the whole vector: the union
    // across lanes, because MXCSR and AArch64 `FPSR` each hold a single set of
    // sticky bits and a per-lane status would have nowhere to be written.
    //
    // Unlike their value-only counterparts these never collapse to the untagged
    // intrinsic under dynamic rounding — the caller asked for the status, so the
    // status-bearing form is required whatever the rounding mode is.

    /// One operation, two outputs: the value at `bits` and its 32-bit IEEE status.
    fn fp_status_pair(
        &mut self,
        name: &'static str,
        args: &[Self::Value],
        bits: u16,
    ) -> (Self::Value, Self::Value) {
        let outs = self.intrinsic_multi(name, args, &[bits, 32], &[], false);
        assert_eq!(
            outs.len(),
            2,
            "intrinsic_multi must return both the value and the IEEE status"
        );
        (outs[0].clone(), outs[1].clone())
    }

    fn fp_unop_ex_status(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(fp_unop_round_name(op, round), &[a], bits)
    }

    /// Untagged dynamic FMA with value and IEEE status outputs. Capture/replay
    /// adapters may override this to clear a pending explicit rounding source.
    fn fp_fma_status(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        bits: u16,
    ) -> (Self::Value, Self::Value) {
        self.fp_fma_ex_status(a, b, c, bits, RoundMode::Dynamic)
    }

    fn fp_fma_ex_status(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(fp_fma_round_name(round), &[a, b, c], bits)
    }

    fn fp_convert_ex_status(
        &mut self,
        value: Self::Value,
        _from_bits: u16,
        to_bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(fp_convert_round_name(round), &[value], to_bits)
    }

    fn fp_to_int_ex_status(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(fp_to_int_round_name(signed, round), &[value], to_bits)
    }

    fn int_to_fp_ex_status(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(int_to_fp_round_name(signed, round), &[value], to_bits)
    }

    fn vec_fp_unary_ex_status(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let name = fp_unop_round_name(op, round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let outs = emitter.intrinsic_multi(name, &[ai], &[elem_bits, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_fma_ex_status(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let name = fp_fma_round_name(round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ci = emitter.extract_element(c.clone(), lane, elem_bits);
                    let outs =
                        emitter.intrinsic_multi(name, &[ai, bi, ci], &[elem_bits, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_convert_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let name = fp_convert_round_name(round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let outs = emitter.intrinsic_multi(name, &[ai], &[to, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_to_int_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let name = fp_to_int_round_name(signed, round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let outs = emitter.intrinsic_multi(name, &[ai], &[to, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_int_to_fp_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let name = int_to_fp_round_name(signed, round);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let outs = emitter.intrinsic_multi(name, &[ai], &[to, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    let inserted =
                        emitter.insert_element(acc.clone(), outs[0].clone(), lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    /// Floating-point comparison reporting the IEEE exceptions it raised.
    ///
    /// A comparison rounds nothing, which is why it has no `*Ex` form — but it
    /// still raises. IEEE 754 §5.11 makes an sNaN operand invalid for every
    /// predicate, and a qNaN operand invalid for the signalling ones; on x86
    /// that is `MXCSR.IE`, and it is the whole architectural exception result of
    /// `COMISS`, `CMPPS`, and the compare-and-select `MIN`/`MAX` family.
    fn fp_compare_status(
        &mut self,
        pred: FpCmp,
        a: Self::Value,
        b: Self::Value,
        _bits: u16,
    ) -> (Self::Value, Self::Value) {
        self.fp_status_pair(fp_cmp_name(pred), &[a, b], 1)
    }

    /// Element-wise floating-point comparison reporting **one** IEEE status for
    /// the whole vector: the union of what every lane raised.
    fn vec_fp_compare_status(
        &mut self,
        pred: FpCmp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let name = fp_cmp_name(pred);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let outs = emitter.intrinsic_multi(name, &[ai, bi], &[1, 32], &[], false);
                    assert_eq!(
                        outs.len(),
                        2,
                        "intrinsic_multi must return both the value and the IEEE status"
                    );
                    // The value half is byte-for-byte what `vec_fp_compare`
                    // builds: a lane's comparison is one bit, and the
                    // architectural lane is the all-ones/all-zeros mask.
                    let ones = emitter.imm_signed(-1, elem_bits);
                    let zeros = emitter.imm(0, elem_bits);
                    let mask = emitter.select(outs[0].clone(), ones, zeros);
                    let inserted = emitter.insert_element(acc.clone(), mask, lane, total);
                    let raised =
                        emitter.binop(crate::BinOp::Or, status.clone(), outs[1].clone(), 32);
                    (inserted, raised)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    /// Compare-and-swap. Returns `(old_value, success_bit)`.
    fn atomic_cmpxchg(
        &mut self,
        addr: Self::Value,
        expected: Self::Value,
        desired: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> (Self::Value, Self::Value) {
        let bits = event.request().data_width_bits;
        let mut args = smallvec::smallvec![addr, expected, desired];
        append_memory_event_inputs(&mut args, event.inputs());
        let name = if event.descriptor().writeback_on_failure {
            "atomic.cmpxchg.writeback"
        } else {
            "atomic.cmpxchg"
        };
        let outputs = self.intrinsic_multi(name, &args, &[bits, 1], &[], true);
        assert_eq!(
            outputs.len(),
            2,
            "intrinsic_multi must return both compare-exchange outputs"
        );
        (outputs[0].clone(), outputs[1].clone())
    }

    // ── Metadata (default: no-op) ──

    /// Attach the selected semantic definition's source fidelity declaration.
    /// Neutral recorders use it to derive effective fidelity through value,
    /// address, control, fault, and ordering dependencies.
    fn set_semantic_fidelity(&mut self, _fidelity: crate::SemanticFidelity) {}

    /// Attach the selected form-level recompilation contract. Capturing
    /// backends retain this even when the instruction has no modeled value
    /// effects, so a later selector cannot silently treat it as a pure no-op.
    fn set_recompilation_disposition(&mut self, _disposition: crate::RecompilationDisposition) {}

    fn set_source_address(&mut self, _va: u64) {}
    fn set_mnemonic(&mut self, _name: &str) {}
    fn annotate(&mut self, _key: &str, _value: &str) {}
}

struct SemanticSiteScope<'a, E: IrEmitter + ?Sized> {
    emitter: &'a mut E,
}

impl<E: IrEmitter + ?Sized> Drop for SemanticSiteScope<'_, E> {
    fn drop(&mut self) {
        self.emitter.pop_semantic_site_refinement();
    }
}

const fn low_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

fn fp_binop_name(op: FpOp) -> &'static str {
    match op {
        FpOp::Add => "fp.add",
        FpOp::Sub => "fp.sub",
        FpOp::Mul => "fp.mul",
        FpOp::MulX => "fp.mulx",
        FpOp::Div => "fp.div",
        FpOp::Rem => "fp.rem",
        FpOp::Min => "fp.min",
        FpOp::Max => "fp.max",
        FpOp::MinNm => "fp.minnm",
        FpOp::MaxNm => "fp.maxnm",
        FpOp::Fma => "fp.fma",
    }
}

/// A rounding-tagged FP op name (`fp.add.rtz`), so distinct rounding modes are
/// not accidentally CSE'd together and the mode survives serialization.
///
/// `Dynamic` keeps the bare name: it is not a fourth static mode but the
/// deferral to whatever control register the operation named, so tagging it
/// would claim a mode the program did not fix.
/// The rounding-tagged intrinsic name for a fused multiply-add.
const fn fp_fma_round_name(round: RoundMode) -> &'static str {
    match round {
        RoundMode::Dynamic => "fp.fma",
        RoundMode::Zero => "fp.fma.rtz",
        RoundMode::Nearest => "fp.fma.rne",
        RoundMode::NearestAway => "fp.fma.rna",
        RoundMode::Up => "fp.fma.rtp",
        RoundMode::Down => "fp.fma.rtn",
        RoundMode::Odd => "fp.fma.rto",
    }
}

fn fp_round_name(op: FpOp, round: RoundMode) -> &'static str {
    macro_rules! by_round {
        ($n:literal, $z:literal, $e:literal, $a:literal, $u:literal, $d:literal, $o:literal) => {
            match round {
                RoundMode::Dynamic => $n,
                RoundMode::Zero => $z,
                RoundMode::Nearest => $e,
                RoundMode::NearestAway => $a,
                RoundMode::Up => $u,
                RoundMode::Down => $d,
                RoundMode::Odd => $o,
            }
        };
    }
    match op {
        FpOp::Add => by_round!(
            "fp.add",
            "fp.add.rtz",
            "fp.add.rne",
            "fp.add.rna",
            "fp.add.rtp",
            "fp.add.rtn",
            "fp.add.rto"
        ),
        FpOp::Sub => by_round!(
            "fp.sub",
            "fp.sub.rtz",
            "fp.sub.rne",
            "fp.sub.rna",
            "fp.sub.rtp",
            "fp.sub.rtn",
            "fp.sub.rto"
        ),
        FpOp::Mul => by_round!(
            "fp.mul",
            "fp.mul.rtz",
            "fp.mul.rne",
            "fp.mul.rna",
            "fp.mul.rtp",
            "fp.mul.rtn",
            "fp.mul.rto"
        ),
        FpOp::MulX => "fp.mulx",
        FpOp::Div => by_round!(
            "fp.div",
            "fp.div.rtz",
            "fp.div.rne",
            "fp.div.rna",
            "fp.div.rtp",
            "fp.div.rtn",
            "fp.div.rto"
        ),
        FpOp::Rem => by_round!(
            "fp.rem",
            "fp.rem.rtz",
            "fp.rem.rne",
            "fp.rem.rna",
            "fp.rem.rtp",
            "fp.rem.rtn",
            "fp.rem.rto"
        ),
        FpOp::Min => "fp.min",
        FpOp::Max => "fp.max",
        FpOp::MinNm => "fp.minnm",
        FpOp::MaxNm => "fp.maxnm",
        FpOp::Fma => "fp.fma",
    }
}

fn fp_cmp_name(pred: FpCmp) -> &'static str {
    match pred {
        FpCmp::Oeq => "fp.cmp.oeq",
        FpCmp::One => "fp.cmp.one",
        FpCmp::Olt => "fp.cmp.olt",
        FpCmp::Ole => "fp.cmp.ole",
        FpCmp::Ogt => "fp.cmp.ogt",
        FpCmp::Oge => "fp.cmp.oge",
        FpCmp::Ord => "fp.cmp.ord",
        FpCmp::Uno => "fp.cmp.uno",
        FpCmp::Ueq => "fp.cmp.ueq",
        FpCmp::Une => "fp.cmp.une",
    }
}

fn fp_unop_name(op: FpUnOp) -> &'static str {
    match op {
        FpUnOp::Sqrt => "fp.sqrt",
        FpUnOp::Neg => "fp.neg",
        FpUnOp::Abs => "fp.abs",
        FpUnOp::Round(RoundMode::Zero) => "fp.trunc",
        FpUnOp::Round(RoundMode::Up) => "fp.round.rtp",
        FpUnOp::Round(RoundMode::Down) => "fp.round.rtn",
        FpUnOp::Round(RoundMode::Nearest) => "fp.round.rne",
        FpUnOp::Round(RoundMode::NearestAway) => "fp.round.rna",
        FpUnOp::Round(RoundMode::Dynamic) => "fp.round",
        FpUnOp::Round(RoundMode::Odd) => "fp.round.rto",
        FpUnOp::Sin => "fp.sin",
        FpUnOp::Cos => "fp.cos",
        FpUnOp::Tan => "fp.tan",
        FpUnOp::Exp2M1 => "fp.exp2m1",
    }
}

/// A rounding-tagged unary FP name. Only `sqrt` carries an EVEX `{er}` decorator
/// among the unary ops we model; every other op ignores the mode (its result is
/// exact or the mode is meaningless) and keeps its plain name.
fn fp_unop_round_name(op: FpUnOp, round: RoundMode) -> &'static str {
    match (op, round) {
        (FpUnOp::Sqrt, RoundMode::Dynamic) => "fp.sqrt",
        (FpUnOp::Sqrt, RoundMode::Zero) => "fp.sqrt.rtz",
        (FpUnOp::Sqrt, RoundMode::Nearest) => "fp.sqrt.rne",
        (FpUnOp::Sqrt, RoundMode::NearestAway) => "fp.sqrt.rna",
        (FpUnOp::Sqrt, RoundMode::Up) => "fp.sqrt.rtp",
        (FpUnOp::Sqrt, RoundMode::Down) => "fp.sqrt.rtn",
        (FpUnOp::Sqrt, RoundMode::Odd) => "fp.sqrt.rto",
        // Round-to-integral with the mode selected at run time (`ROUNDPS`/`RNDSCALE`
        // imm8); the enum's own `Round(_)` payload is a placeholder — `round` wins.
        (FpUnOp::Round(_), RoundMode::Nearest) => "fp.round.rne",
        (FpUnOp::Round(_), RoundMode::NearestAway) => "fp.round.rna",
        (FpUnOp::Round(_), RoundMode::Down) => "fp.round.rtn",
        (FpUnOp::Round(_), RoundMode::Up) => "fp.round.rtp",
        (FpUnOp::Round(_), RoundMode::Zero) => "fp.round.rtz",
        (FpUnOp::Round(_), RoundMode::Dynamic) => "fp.round",
        (FpUnOp::Round(_), RoundMode::Odd) => "fp.round.rto",
        (other, _) => fp_unop_name(other),
    }
}

/// A rounding-tagged float→int conversion name (`fp.to_sint.rtz` for truncation),
/// so the MXCSR-rounded and truncating converts are distinct downstream.
fn fp_to_int_round_name(signed: bool, round: RoundMode) -> &'static str {
    match (signed, round) {
        (true, RoundMode::Dynamic) => "fp.to_sint",
        (true, RoundMode::Zero) => "fp.to_sint.rtz",
        (true, RoundMode::Nearest) => "fp.to_sint.rne",
        (true, RoundMode::NearestAway) => "fp.to_sint.rna",
        (true, RoundMode::Up) => "fp.to_sint.rtp",
        (true, RoundMode::Down) => "fp.to_sint.rtn",
        (true, RoundMode::Odd) => "fp.to_sint.rto",
        (false, RoundMode::Dynamic) => "fp.to_uint",
        (false, RoundMode::Zero) => "fp.to_uint.rtz",
        (false, RoundMode::Nearest) => "fp.to_uint.rne",
        (false, RoundMode::NearestAway) => "fp.to_uint.rna",
        (false, RoundMode::Up) => "fp.to_uint.rtp",
        (false, RoundMode::Down) => "fp.to_uint.rtn",
        (false, RoundMode::Odd) => "fp.to_uint.rto",
    }
}

fn fp_convert_round_name(round: RoundMode) -> &'static str {
    match round {
        RoundMode::Dynamic => "fp.convert",
        RoundMode::Zero => "fp.convert.rtz",
        RoundMode::Nearest => "fp.convert.rne",
        RoundMode::NearestAway => "fp.convert.rna",
        RoundMode::Up => "fp.convert.rtp",
        RoundMode::Down => "fp.convert.rtn",
        RoundMode::Odd => "fp.convert.rto",
    }
}

fn int_to_fp_round_name(signed: bool, round: RoundMode) -> &'static str {
    match (signed, round) {
        (true, RoundMode::Dynamic) => "sint.to_fp",
        (true, RoundMode::Zero) => "sint.to_fp.rtz",
        (true, RoundMode::Nearest) => "sint.to_fp.rne",
        (true, RoundMode::NearestAway) => "sint.to_fp.rna",
        (true, RoundMode::Up) => "sint.to_fp.rtp",
        (true, RoundMode::Down) => "sint.to_fp.rtn",
        (true, RoundMode::Odd) => "sint.to_fp.rto",
        (false, RoundMode::Dynamic) => "uint.to_fp",
        (false, RoundMode::Zero) => "uint.to_fp.rtz",
        (false, RoundMode::Nearest) => "uint.to_fp.rne",
        (false, RoundMode::NearestAway) => "uint.to_fp.rna",
        (false, RoundMode::Up) => "uint.to_fp.rtp",
        (false, RoundMode::Down) => "uint.to_fp.rtn",
        (false, RoundMode::Odd) => "uint.to_fp.rto",
    }
}

fn atomic_name(op: AtomicOp) -> &'static str {
    match op {
        AtomicOp::Add => "atomic.add",
        AtomicOp::Sub => "atomic.sub",
        AtomicOp::And => "atomic.and",
        AtomicOp::Or => "atomic.or",
        AtomicOp::Xor => "atomic.xor",
        AtomicOp::Xchg => "atomic.xchg",
        AtomicOp::Neg => "atomic.neg",
        AtomicOp::Not => "atomic.not",
        AtomicOp::Min => "atomic.min",
        AtomicOp::Max => "atomic.max",
        AtomicOp::Clr => "atomic.clr",
        AtomicOp::SMax => "atomic.smax",
        AtomicOp::SMin => "atomic.smin",
        AtomicOp::UMax => "atomic.umax",
        AtomicOp::UMin => "atomic.umin",
        AtomicOp::CompareAdd(cond) => match cond {
            crate::Cond::Eq => "atomic.compare_add.eq",
            crate::Cond::Ne => "atomic.compare_add.ne",
            crate::Cond::ULt => "atomic.compare_add.ult",
            crate::Cond::UGe => "atomic.compare_add.uge",
            crate::Cond::ULe => "atomic.compare_add.ule",
            crate::Cond::UGt => "atomic.compare_add.ugt",
            crate::Cond::SLt => "atomic.compare_add.slt",
            crate::Cond::SGe => "atomic.compare_add.sge",
            crate::Cond::SLe => "atomic.compare_add.sle",
            crate::Cond::SGt => "atomic.compare_add.sgt",
            crate::Cond::Neg => "atomic.compare_add.neg",
            crate::Cond::Pos => "atomic.compare_add.pos",
            crate::Cond::Ovf => "atomic.compare_add.ovf",
            crate::Cond::NoOvf => "atomic.compare_add.noovf",
            crate::Cond::ParityEven => "atomic.compare_add.parity_even",
            crate::Cond::ParityOdd => "atomic.compare_add.parity_odd",
            crate::Cond::Always => "atomic.compare_add.always",
        },
    }
}

fn append_memory_event_inputs<V: Clone>(
    args: &mut smallvec::SmallVec<[V; 4]>,
    inputs: &crate::memory::MemoryEventInputs<V>,
) {
    for value in [
        inputs.predicate.as_ref(),
        inputs.dynamic_transfer_mask.as_ref(),
        inputs.false_data_passthrough.as_ref(),
        inputs.false_status_passthrough.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        args.push(value.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct EvalValue {
        raw: u64,
        bits: u16,
    }

    fn mask(bits: u16) -> u64 {
        if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        }
    }

    fn signed(value: EvalValue) -> i64 {
        let shift = 64 - u32::from(value.bits);
        ((value.raw << shift) as i64) >> shift
    }

    #[derive(Default)]
    struct EvalEmitter;

    impl IrEmitter for EvalEmitter {
        type Value = EvalValue;

        fn temp(&mut self, _bits: u16) -> Self::Value {
            panic!("unexpected temporary")
        }

        fn choice(&mut self, _request: ChoiceRequest) -> Self::Value {
            panic!("unexpected choice")
        }

        fn imm(&mut self, value: u64, bits: u16) -> Self::Value {
            EvalValue {
                raw: value & mask(bits),
                bits,
            }
        }

        fn reg(&mut self, _reg: RegisterDesc) -> Self::Value {
            panic!("unexpected register read")
        }

        fn binop(&mut self, op: BinOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value {
            let raw = match op {
                BinOp::Sub => a.raw.wrapping_sub(b.raw),
                BinOp::Shl => {
                    assert!(
                        b.raw < u64::from(bits),
                        "partial left shift reached emitter"
                    );
                    a.raw << b.raw
                }
                BinOp::LShr => {
                    assert!(
                        b.raw < u64::from(bits),
                        "partial right shift reached emitter"
                    );
                    a.raw >> b.raw
                }
                BinOp::AShr => {
                    assert!(
                        b.raw < u64::from(bits),
                        "partial arithmetic shift reached emitter"
                    );
                    (signed(a) >> b.raw) as u64
                }
                _ => panic!("unexpected integer operation {op:?}"),
            };
            EvalValue {
                raw: raw & mask(bits),
                bits,
            }
        }

        fn unop(&mut self, _op: UnOp, _a: Self::Value, _bits: u16) -> Self::Value {
            panic!("unexpected unary operation")
        }

        fn compare(&mut self, op: CmpOp, a: Self::Value, b: Self::Value) -> Self::Value {
            let result = match op {
                CmpOp::SLt => signed(a) < signed(b),
                CmpOp::ULt => a.raw < b.raw,
                _ => panic!("unexpected comparison {op:?}"),
            };
            EvalValue {
                raw: u64::from(result),
                bits: 1,
            }
        }

        fn zext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            EvalValue {
                raw: value.raw,
                bits: to_bits,
            }
        }

        fn sext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            EvalValue {
                raw: (signed(value) as u64) & mask(to_bits),
                bits: to_bits,
            }
        }

        fn trunc(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            EvalValue {
                raw: value.raw & mask(to_bits),
                bits: to_bits,
            }
        }

        fn load(&mut self, _addr: Self::Value, _request: MemoryAccessRequest) -> Self::Value {
            panic!("unexpected load")
        }

        fn store(
            &mut self,
            _addr: Self::Value,
            _value: Self::Value,
            _request: MemoryAccessRequest,
        ) {
            panic!("unexpected store")
        }

        fn write_reg(&mut self, _reg: RegisterDesc, _value: Self::Value) {
            panic!("unexpected register write")
        }

        fn select(
            &mut self,
            cond: Self::Value,
            if_true: Self::Value,
            if_false: Self::Value,
        ) -> Self::Value {
            if cond.raw != 0 {
                if_true
            } else {
                if_false
            }
        }

        fn preflight_opaque_contract(
            &self,
            _descriptor: &OpaqueIntrinsic,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }

        fn preflight_preserved_opaque_form(
            &self,
            _descriptor: &OpaqueIntrinsic,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }

        fn preflight_recompilation_disposition(
            &self,
            _disposition: crate::RecompilationDisposition,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }

        fn opaque_intrinsic(
            &mut self,
            _descriptor: OpaqueIntrinsic,
            _args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            panic!("unexpected opaque intrinsic")
        }

        fn fault(&mut self, _kind: FaultKind) {
            panic!("unexpected fault")
        }

        fn extract_element(&mut self, vec: Self::Value, idx: u32, elem_bits: u16) -> Self::Value {
            EvalValue {
                raw: (vec.raw >> (idx * u32::from(elem_bits))) & mask(elem_bits),
                bits: elem_bits,
            }
        }

        fn insert_element(
            &mut self,
            vec: Self::Value,
            elem: Self::Value,
            idx: u32,
            total_bits: u16,
        ) -> Self::Value {
            let offset = idx * u32::from(elem.bits);
            let lane_mask = mask(elem.bits) << offset;
            EvalValue {
                raw: ((vec.raw & !lane_mask) | ((elem.raw & mask(elem.bits)) << offset))
                    & mask(total_bits),
                bits: total_bits,
            }
        }
    }

    #[test]
    fn generic_preserve_form_is_rejected_but_validated_opaque_forms_are_admitted() {
        let emitter = EvalEmitter;
        let opaque = OpaqueIntrinsic::pattern_opaque("test.opaque", 0, &[]);

        let generic = crate::preflight_recompilation_disposition(
            &emitter,
            "test.generic",
            crate::RecompilationDisposition::PreserveForm,
        );
        assert!(matches!(
            &generic,
            Err(crate::LiftError::UnsupportedSemantics(error))
                if error.reason == crate::UnsupportedSemanticsReason::RecompilationDisallowed
        ));
        crate::preflight_preserved_opaque_form(
            &emitter,
            "test.opaque",
            crate::RecompilationDisposition::PreserveForm,
            &opaque,
            &crate::ResourceLimits::STANDARD,
        )
        .expect("validated zero-operand pattern opaque form is admitted");

        let mut malformed = opaque;
        malformed.inputs.push(crate::OpaqueInput::value(8));
        assert!(crate::preflight_preserved_opaque_form(
            &emitter,
            "test.malformed",
            crate::RecompilationDisposition::PreserveForm,
            &malformed,
            &crate::ResourceLimits::STANDARD,
        )
        .is_err());
    }

    fn variable_shift(value: u8, count: i8, signed_shift: bool) -> u8 {
        let mut emitter = EvalEmitter;
        let value = emitter.imm(u64::from(value), 8);
        let count = emitter.imm(count as u8 as u64, 8);
        emitter.vec_shift_var(value, count, signed_shift, 8, 1).raw as u8
    }

    #[test]
    fn variable_logical_shift_is_total_at_signed_count_boundaries() {
        assert_eq!(variable_shift(0x81, 7, false), 0x80);
        assert_eq!(variable_shift(0x81, 8, false), 0);
        assert_eq!(variable_shift(0x81, 127, false), 0);
        assert_eq!(variable_shift(0x81, -1, false), 0x40);
        assert_eq!(variable_shift(0x81, -8, false), 0);
        assert_eq!(variable_shift(0x81, -128, false), 0);
    }

    #[test]
    fn variable_arithmetic_shift_sign_fills_at_negative_boundaries() {
        assert_eq!(variable_shift(0x81, -7, true), 0xff);
        assert_eq!(variable_shift(0x81, -8, true), 0xff);
        assert_eq!(variable_shift(0x81, -128, true), 0xff);
        assert_eq!(variable_shift(0x7f, -8, true), 0);
        assert_eq!(variable_shift(0x81, 8, true), 0);
    }

    #[test]
    fn round_to_odd_has_stable_intrinsic_vocabulary() {
        assert_eq!(fp_round_name(FpOp::Add, RoundMode::Odd), "fp.add.rto");
        assert_eq!(
            fp_unop_round_name(FpUnOp::Round(RoundMode::Odd), RoundMode::Odd),
            "fp.round.rto"
        );
        assert_eq!(fp_to_int_round_name(true, RoundMode::Odd), "fp.to_sint.rto");
        assert_eq!(
            fp_to_int_round_name(false, RoundMode::Odd),
            "fp.to_uint.rto"
        );
        assert_eq!(fp_convert_round_name(RoundMode::Odd), "fp.convert.rto");
        assert_eq!(int_to_fp_round_name(true, RoundMode::Odd), "sint.to_fp.rto");
        assert_eq!(
            int_to_fp_round_name(false, RoundMode::Odd),
            "uint.to_fp.rto"
        );
    }
}
