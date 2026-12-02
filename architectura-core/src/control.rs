//! Control flow — **returned, not emitted**.
//!
//! A lifter that calls `LLVMBuildCondBr` has decided what a basic block is; an
//! emulator has no blocks; a structured IR builder may have its own block
//! discipline. So the framework never emits control flow. Every provider returns a
//! [`ControlEffect`] describing what the instruction does to the program counter,
//! and the *consumer's* driver loop turns that into CFG edges, block terminators,
//! or a dispatch-loop jump. The condition value and any indirect target are still
//! computed through the emitter, so they remain IR-agnostic.

use crate::fault::FaultKind;
use crate::mode::CpuMode;
use crate::{
    ArchManifest, ChoiceBits, ChoiceValidationError, DecodeArchitectureState, DecodeContext,
    DecodeContextError, DecodeContextFingerprint, DecodeContextTransition, ResourceKind,
    ResourceLimits, SemanticFidelity,
};
use core::cmp::Ordering;
use core::fmt;
use core::num::NonZeroU8;

/// What an instruction does to control flow. Generic over the emitter's value
/// type `V` so computed conditions/targets stay in the target IR.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ControlEffect<V> {
    /// Continue to the next instruction.
    FallThrough,
    /// Unconditional transfer.
    Jump { target: Target<V> },
    /// Conditional transfer: `cond` (a 1-bit value) selects `taken` vs.
    /// `fallthrough` (the statically known post-delay-slot successor VA).
    /// `delay_slots`/`annul` carry the
    /// MIPS/SPARC delay-slot discipline (0 / [`AnnulRule::None`] on x86/ARM64):
    /// the driver schedules the next `delay_slots` instructions before the
    /// transfer and, under [`AnnulRule::AnnulIfNotTaken`], emits their writes
    /// guarded by `cond`.
    Branch {
        cond: V,
        taken: Target<V>,
        fallthrough: u64,
        delay_slots: u8,
        annul: AnnulRule,
    },
    /// Call: transfer to `target`, recording `return_to`.
    Call { target: Target<V>, return_to: u64 },
    /// Return. `target` is the computed return address when the architecture
    /// keeps it in a register (ARM64 `X30`); `None` when it is popped from the
    /// stack (x86 `RET`).
    Return { target: Option<V> },
    /// A trap/fault leaves the routine (`SVC`, `INT3`, `UD2`, `BRK`).
    Trap { kind: FaultKind },
    /// A driver-instantiated runtime loop: while `cond` (a 1-bit value) holds,
    /// re-run `body` (a micro-op program) then re-test. This is how x86 `REP`
    /// string ops lift — the VM emits the loop *body* as data and returns the
    /// loop shape; the consumer's driver builds the back-edge. Keeping the body
    /// as a [`SemProgram`](crate::vm::SemProgram) lets the driver re-invoke the
    /// interpreter per iteration.
    Rep {
        cond: V,
        body: &'static crate::vm::SemProgram,
        /// Runs after `body` in every iteration and returns
        /// [`ControlEffect::LoopLatch`] with the post-iteration continuation
        /// predicate. It may carry the iteration's own work: x86 REPE/REPNE
        /// CMPS/SCAS perform their whole iteration here (with an empty body)
        /// because the predicate consumes the compare result while the status
        /// flags may become visible only on the final iteration (a fault in a
        /// later iteration exposes the pre-instruction EFLAGS). A fault in the
        /// latch rolls back only the current iteration, as one in the body does.
        latch: &'static crate::vm::SemProgram,
        /// Parameters needed to execute `body` and `latch` through the same VM.
        entry: crate::SemEntry,
    },
    /// Internal result of a repeat latch program. A CFG driver consumes this to
    /// form the loop backedge; it is not an architectural instruction transfer.
    LoopLatch { cond: V },
    /// A multi-way branch (jump table): `value` selects the target VA among
    /// `cases` (`(match_value, target_va)`), falling to `default` if none match.
    /// Direct-VA targets only — an indirect switch is an [`ControlEffect::Jump`]
    /// through a computed value.
    Switch {
        value: V,
        cases: Vec<(u64, u64)>,
        default: u64,
    },
}

/// A control-transfer destination.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Target<V> {
    /// Statically known virtual address.
    Direct { va: u64, mode: ModeSwitch },
    /// A value computed in the target IR (indirect branch/call).
    Indirect { value: V, mode: ModeSwitch },
}

impl<V> Target<V> {
    pub fn direct(va: u64) -> Self {
        Target::Direct {
            va,
            mode: ModeSwitch::Same,
        }
    }
    pub fn indirect(value: V) -> Self {
        Target::Indirect {
            value,
            mode: ModeSwitch::Same,
        }
    }
}

/// What happens to the CPU mode across a control edge. `Same` is the common
/// case; the rest make ARM/Thumb interworking and real→protected transitions
/// representable without the provider knowing about modes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ModeSwitch {
    #[default]
    Same,
    /// Far jump to a known code segment of a specific mode.
    To(CpuMode),
    /// ARM/Thumb interworking: `bit` of the *target value* selects the successor
    /// instruction set.
    AddressBit {
        bit: u8,
        set: CpuMode,
        clear: CpuMode,
    },
    /// Mode known only at runtime (`IRET`/`ERET`). Resolved by a consumer
    /// [`DynamicModeProvider`](crate::mode::DynamicModeProvider) or conservatively
    /// terminates lifting.
    Dynamic,
}

/// Delay-slot annulment for branch-likely architectures (MIPS). Attached to a
/// pending [`ControlEffect`] by the driver, not by providers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AnnulRule {
    /// The delay-slot instruction always executes.
    #[default]
    None,
    /// The delay-slot instruction is annulled (squashed) when the branch is not
    /// taken (MIPS `*L` "likely" variants).
    AnnulIfNotTaken,
}

// -------------------------------------------------------------------------
// Unified, context-aware control-transfer contract.
//
// `ControlEffect`/`Target`/`ModeSwitch` above remain only while the workspace is
// migrated. New code is built around `ControlTransfer`; the legacy projections
// are removed once all consumers use the validated record.

/// A canonical exact-width selector constant used by multi-successor control.
///
/// This deliberately reuses the architecture-neutral canonical bitvector used
/// by the choice model. Control cases are limited to 512 bits and additionally
/// admitted under caller-selected resource limits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlCaseConstant(ChoiceBits);

impl ControlCaseConstant {
    pub const MAX_BITS: u16 = 512;

    pub fn try_new(
        bits: u16,
        limbs: &[u64],
        limits: &ResourceLimits,
    ) -> Result<Self, ControlValidationError> {
        if !(1..=Self::MAX_BITS).contains(&bits) {
            return Err(ControlValidationError::CaseWidthOutOfRange { bits });
        }
        let limb_count = usize::from(bits).div_ceil(64);
        limits.check(
            ResourceKind::PermutationElements,
            u64::try_from(limb_count).unwrap_or(u64::MAX),
        )?;
        limits.check(
            ResourceKind::InputBytes,
            u64::try_from(limb_count)
                .unwrap_or(u64::MAX)
                .saturating_mul(8),
        )?;
        Ok(Self(ChoiceBits::new(bits, limbs)?))
    }

    pub fn try_u64(
        value: u64,
        bits: u16,
        limits: &ResourceLimits,
    ) -> Result<Self, ControlValidationError> {
        Self::try_new(bits, &[value], limits)
    }

    pub const fn bits(&self) -> u16 {
        self.0.bits()
    }

    pub fn limbs(&self) -> &[u64] {
        self.0.limbs()
    }
}

impl PartialOrd for ControlCaseConstant {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ControlCaseConstant {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bits()
            .cmp(&other.bits())
            .then_with(|| self.limbs().cmp(other.limbs()))
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ControlCaseConstant {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoundedLimbs {
            values: [u64; 8],
            len: usize,
        }

        impl<'de> serde::Deserialize<'de> for BoundedLimbs {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct LimbsVisitor;

                impl<'de> serde::de::Visitor<'de> for LimbsVisitor {
                    type Value = BoundedLimbs;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("at most eight little-endian u64 limbs")
                    }

                    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
                    where
                        A: serde::de::SeqAccess<'de>,
                    {
                        let mut values = [0_u64; 8];
                        let mut len = 0;
                        while len < values.len() {
                            let Some(value) = sequence.next_element()? else {
                                return Ok(BoundedLimbs { values, len });
                            };
                            values[len] = value;
                            len += 1;
                        }
                        if sequence.next_element::<u64>()?.is_some() {
                            return Err(serde::de::Error::invalid_length(9, &self));
                        }
                        Ok(BoundedLimbs { values, len })
                    }
                }

                deserializer.deserialize_seq(LimbsVisitor)
            }
        }

        #[derive(serde::Deserialize)]
        struct Wire {
            bits: u16,
            limbs: BoundedLimbs,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::try_new(
            wire.bits,
            &wire.limbs.values[..wire.limbs.len],
            &ResourceLimits::STANDARD,
        )
        .map_err(serde::de::Error::custom)
    }
}

/// Target expressed by architecture semantics before CFG ownership is chosen.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum ControlTarget<V> {
    /// The decoder-defined next instruction. The typed driver materializes its
    /// concrete address from the decoded instruction.
    NextInstruction,
    Direct(u64),
    Indirect(V),
}

/// Architecture-neutral intent applied after the decoder-wide context
/// transition. It contains no architecture ID, decoder mode, or endianness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DecodeTransitionIntent {
    #[default]
    Preserve,
    ToMode(CpuMode),
    TargetAddressBit {
        bit: u8,
        set: CpuMode,
        clear: CpuMode,
    },
    Dynamic,
}

impl DecodeTransitionIntent {
    /// Normalize the address component of an address-bit mode switch.
    pub fn normalized_direct_target(
        self,
        address: u64,
    ) -> Result<u64, ControlMaterializationError> {
        match self {
            Self::TargetAddressBit { bit, .. } => {
                let mask = 1_u64
                    .checked_shl(u32::from(bit))
                    .ok_or(ControlMaterializationError::InvalidAddressBit(bit))?;
                Ok(address & !mask)
            }
            Self::Preserve | Self::ToMode(_) | Self::Dynamic => Ok(address),
        }
    }

    fn selected_mode(
        self,
        direct_target: Option<u64>,
        dynamic_mode: Option<CpuMode>,
    ) -> Result<Option<CpuMode>, ControlMaterializationError> {
        match self {
            Self::Preserve => Ok(None),
            Self::ToMode(mode) => Ok(Some(mode)),
            Self::TargetAddressBit { bit, set, clear } => {
                let address = direct_target
                    .ok_or(ControlMaterializationError::AddressBitRequiresDirectTarget)?;
                let mask = 1_u64
                    .checked_shl(u32::from(bit))
                    .ok_or(ControlMaterializationError::InvalidAddressBit(bit))?;
                Ok(Some(if address & mask == 0 { clear } else { set }))
            }
            Self::Dynamic => dynamic_mode
                .map(Some)
                .ok_or(ControlMaterializationError::UnresolvedDynamicContext),
        }
    }
}

/// Validated identity of one composed decoder+control context edge.
///
/// The fingerprints are the only retained architecture/mode representation;
/// there are no independent fields that could disagree with them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MaterializedDecodeEdge {
    from: DecodeContextFingerprint,
    to: DecodeContextFingerprint,
    intent: DecodeTransitionIntent,
}

impl MaterializedDecodeEdge {
    pub const fn from(&self) -> &DecodeContextFingerprint {
        &self.from
    }

    pub const fn to(&self) -> &DecodeContextFingerprint {
        &self.to
    }

    pub const fn intent(&self) -> DecodeTransitionIntent {
        self.intent
    }
}

/// Atomically compose the common decoder transition and one successor's
/// architecture-neutral context intent.
///
/// The caller's context is borrowed and never mutated. Dynamic intent must be
/// resolved before this function can succeed, so an unmaterialized dynamic edge
/// cannot enter discovery.
pub fn materialize_decode_edge<S: DecodeArchitectureState>(
    current: &DecodeContext<S>,
    decoder_transition: &DecodeContextTransition<S>,
    intent: DecodeTransitionIntent,
    direct_target: Option<u64>,
    dynamic_mode: Option<CpuMode>,
    manifest: &ArchManifest,
    limits: &ResourceLimits,
) -> Result<(MaterializedDecodeEdge, DecodeContext<S>), ControlMaterializationError> {
    let from = current.fingerprint(manifest, limits)?;
    let mut next = decoder_transition
        .clone()
        .apply_checked(current.clone(), manifest, limits)?;
    if let Some(mode) = intent.selected_mode(direct_target, dynamic_mode)? {
        next = next
            .transition_to_mode(manifest, mode)?
            .apply_checked(next, manifest, limits)?;
    }
    let to = next.fingerprint(manifest, limits)?;
    Ok((MaterializedDecodeEdge { from, to, intent }, next))
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlMaterializationError {
    DecodeContext(DecodeContextError),
    InvalidAddressBit(u8),
    AddressBitRequiresDirectTarget,
    UnresolvedDynamicContext,
}

impl From<DecodeContextError> for ControlMaterializationError {
    fn from(value: DecodeContextError) -> Self {
        Self::DecodeContext(value)
    }
}

impl fmt::Display for ControlMaterializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ControlMaterializationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DecodeContext(error) => Some(error),
            Self::InvalidAddressBit(_)
            | Self::AddressBitRequiresDirectTarget
            | Self::UnresolvedDynamicContext => None,
        }
    }
}

/// Stable identity of a semantically distinct successor in one control record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ControlSuccessorId(u32);

impl ControlSuccessorId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ControlSuccessorRole {
    Fallthrough,
    Transfer,
    Taken,
    NotTaken,
    Case(u32),
    Default,
    CallTarget,
    ReturnTarget,
    RepeatExit,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum ControlGuard<V> {
    Always,
    When(V),
    Unless(V),
    SelectorEquals {
        selector: V,
        value: ControlCaseConstant,
    },
    /// The excluded case set is derived from sibling `SelectorEquals` guards.
    SelectorDefault {
        selector: V,
    },
}

impl<V> ControlGuard<V> {
    pub fn value(&self) -> Option<&V> {
        match self {
            Self::Always => None,
            Self::When(value)
            | Self::Unless(value)
            | Self::SelectorEquals {
                selector: value, ..
            }
            | Self::SelectorDefault { selector: value } => Some(value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DelaySlotDisposition {
    Execute,
    Annul,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DelaySlotCommitPolicy {
    PerInstruction,
    WithTransfer,
}

/// Per-successor transfer scheduling. The delayed variant explicitly commits
/// the transfer after the delay window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ControlSchedule {
    InstructionBoundary,
    AfterDelaySlots {
        count: NonZeroU8,
        disposition: DelaySlotDisposition,
        commits: DelaySlotCommitPolicy,
    },
}

impl ControlSchedule {
    pub const fn immediate() -> Self {
        Self::InstructionBoundary
    }

    pub fn after_delay_slots(
        count: u8,
        disposition: DelaySlotDisposition,
        commits: DelaySlotCommitPolicy,
    ) -> Result<Self, ControlValidationError> {
        let count = NonZeroU8::new(count).ok_or(ControlValidationError::ZeroDelaySlots)?;
        Ok(Self::AfterDelaySlots {
            count,
            disposition,
            commits,
        })
    }

    pub const fn delay_slots(self) -> u8 {
        match self {
            Self::InstructionBoundary => 0,
            Self::AfterDelaySlots { count, .. } => count.get(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LinkTiming {
    BeforeTransfer,
    BeforeDelaySlots,
    AfterDelaySlots,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum ControlLinkValue<V> {
    NextInstruction,
    Direct(u64),
    Computed(V),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlLink<V> {
    return_address: ControlLinkValue<V>,
    timing: LinkTiming,
}

impl<V> ControlLink<V> {
    pub const fn new(return_address: ControlLinkValue<V>, timing: LinkTiming) -> Self {
        Self {
            return_address,
            timing,
        }
    }

    pub const fn return_address(&self) -> &ControlLinkValue<V> {
        &self.return_address
    }

    pub const fn timing(&self) -> LinkTiming {
        self.timing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrapImmediateRole {
    Vector,
    ExceptionImmediate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrapImmediateSource {
    EncodedOperand(u16),
    Implicit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TrapImmediate {
    role: TrapImmediateRole,
    value: u64,
    bits: u16,
    source: TrapImmediateSource,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for TrapImmediate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Wire {
            role: TrapImmediateRole,
            value: u64,
            bits: u16,
            source: TrapImmediateSource,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::try_new(wire.role, wire.value, wire.bits, wire.source)
            .map_err(serde::de::Error::custom)
    }
}

impl TrapImmediate {
    pub fn try_new(
        role: TrapImmediateRole,
        value: u64,
        bits: u16,
        source: TrapImmediateSource,
    ) -> Result<Self, ControlValidationError> {
        if bits == 0 || bits > 64 || (bits < 64 && value >= (1_u64 << bits)) {
            return Err(ControlValidationError::TrapImmediateOutsideWidth { value, bits });
        }
        Ok(Self {
            role,
            value,
            bits,
            source,
        })
    }

    pub const fn role(self) -> TrapImmediateRole {
        self.role
    }

    pub const fn value(self) -> u64 {
        self.value
    }

    pub const fn bits(self) -> u16 {
        self.bits
    }

    pub const fn source(self) -> TrapImmediateSource {
        self.source
    }

    pub fn validate_adapter_width(self, expected: u16) -> Result<(), ControlValidationError> {
        if self.bits == expected {
            Ok(())
        } else {
            Err(ControlValidationError::TrapImmediateWidthMismatch {
                role: self.role,
                expected,
                actual: self.bits,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrapPayload {
    #[default]
    None,
    Immediate(TrapImmediate),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlTrap {
    kind: FaultKind,
    payload: TrapPayload,
}

impl ControlTrap {
    pub const fn new(kind: FaultKind, payload: TrapPayload) -> Self {
        Self { kind, payload }
    }

    pub const fn kind(self) -> FaultKind {
        self.kind
    }

    pub const fn payload(self) -> TrapPayload {
        self.payload
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ControlStopReason {
    Halt,
    Wait,
    ArchitecturallyUnreachable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlStop {
    reason: ControlStopReason,
}

impl ControlStop {
    pub const fn new(reason: ControlStopReason) -> Self {
        Self { reason }
    }

    pub const fn reason(self) -> ControlStopReason {
        self.reason
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnresolvedControlReason {
    MissingTargetValue,
    DynamicDecodeContext,
    UnsupportedTarget,
    ResourceBoundary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct UnresolvedControlTarget {
    reason: UnresolvedControlReason,
}

impl UnresolvedControlTarget {
    pub const fn new(reason: UnresolvedControlReason) -> Self {
        Self { reason }
    }

    pub const fn reason(self) -> UnresolvedControlReason {
        self.reason
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum ControlDestination<T> {
    Target(T),
    Trap(ControlTrap),
    Stop(ControlStop),
    Incomplete(UnresolvedControlTarget),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum SuccessorDecodeContext<C> {
    Next(C),
    Terminal,
    Unresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ControlEdgeKind {
    Fallthrough,
    Jump,
    Branch,
    Switch,
    Return,
    Trap,
    ConditionalTrap,
    Stop,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlSuccessor<V, T, C> {
    id: ControlSuccessorId,
    role: ControlSuccessorRole,
    guard: ControlGuard<V>,
    destination: ControlDestination<T>,
    context: SuccessorDecodeContext<C>,
    schedule: ControlSchedule,
    fidelity: SemanticFidelity,
}

impl<V, T, C> ControlSuccessor<V, T, C> {
    fn new(
        id: u32,
        role: ControlSuccessorRole,
        guard: ControlGuard<V>,
        destination: ControlDestination<T>,
        context: SuccessorDecodeContext<C>,
        schedule: ControlSchedule,
        fidelity: SemanticFidelity,
    ) -> Self {
        Self {
            id: ControlSuccessorId::new(id),
            role,
            guard,
            destination,
            context,
            schedule,
            fidelity,
        }
    }

    pub const fn id(&self) -> ControlSuccessorId {
        self.id
    }

    pub const fn role(&self) -> ControlSuccessorRole {
        self.role
    }

    pub const fn guard(&self) -> &ControlGuard<V> {
        &self.guard
    }

    pub const fn destination(&self) -> &ControlDestination<T> {
        &self.destination
    }

    pub const fn context(&self) -> &SuccessorDecodeContext<C> {
        &self.context
    }

    pub const fn schedule(&self) -> ControlSchedule {
        self.schedule
    }

    pub const fn fidelity(&self) -> SemanticFidelity {
        self.fidelity
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ControlDelayPlan {
    None,
    Always {
        count: NonZeroU8,
        commits: DelaySlotCommitPolicy,
    },
    TakenOnly {
        count: NonZeroU8,
        commits: DelaySlotCommitPolicy,
    },
    NotTakenOnly {
        count: NonZeroU8,
        commits: DelaySlotCommitPolicy,
    },
}

impl ControlDelayPlan {
    pub fn always(
        count: u8,
        commits: DelaySlotCommitPolicy,
    ) -> Result<Self, ControlValidationError> {
        Ok(Self::Always {
            count: NonZeroU8::new(count).ok_or(ControlValidationError::ZeroDelaySlots)?,
            commits,
        })
    }

    pub fn taken_only(
        count: u8,
        commits: DelaySlotCommitPolicy,
    ) -> Result<Self, ControlValidationError> {
        Ok(Self::TakenOnly {
            count: NonZeroU8::new(count).ok_or(ControlValidationError::ZeroDelaySlots)?,
            commits,
        })
    }

    pub fn not_taken_only(
        count: u8,
        commits: DelaySlotCommitPolicy,
    ) -> Result<Self, ControlValidationError> {
        Ok(Self::NotTakenOnly {
            count: NonZeroU8::new(count).ok_or(ControlValidationError::ZeroDelaySlots)?,
            commits,
        })
    }

    fn branch_schedules(self) -> (ControlSchedule, ControlSchedule) {
        let schedule = |count, disposition, commits| ControlSchedule::AfterDelaySlots {
            count,
            disposition,
            commits,
        };
        match self {
            Self::None => (
                ControlSchedule::InstructionBoundary,
                ControlSchedule::InstructionBoundary,
            ),
            Self::Always { count, commits } => (
                schedule(count, DelaySlotDisposition::Execute, commits),
                schedule(count, DelaySlotDisposition::Execute, commits),
            ),
            Self::TakenOnly { count, commits } => (
                schedule(count, DelaySlotDisposition::Execute, commits),
                schedule(count, DelaySlotDisposition::Annul, commits),
            ),
            Self::NotTakenOnly { count, commits } => (
                schedule(count, DelaySlotDisposition::Annul, commits),
                schedule(count, DelaySlotDisposition::Execute, commits),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlEdges<V, T, C> {
    kind: ControlEdgeKind,
    successors: Vec<ControlSuccessor<V, T, C>>,
}

impl<V, T, C> ControlEdges<V, T, C> {
    pub const fn kind(&self) -> ControlEdgeKind {
        self.kind
    }

    pub fn successors(&self) -> &[ControlSuccessor<V, T, C>] {
        &self.successors
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DeferredContinuation<T, C> {
    id: ControlSuccessorId,
    target: T,
    context: C,
    fidelity: SemanticFidelity,
}

impl<T, C> DeferredContinuation<T, C> {
    pub const fn id(&self) -> ControlSuccessorId {
        self.id
    }

    pub const fn target(&self) -> &T {
        &self.target
    }

    pub const fn context(&self) -> &C {
        &self.context
    }

    pub const fn fidelity(&self) -> SemanticFidelity {
        self.fidelity
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlCall<V, T, C> {
    target: ControlSuccessor<V, T, C>,
    continuation: Option<DeferredContinuation<T, C>>,
    link: ControlLink<V>,
}

impl<V, T, C> ControlCall<V, T, C> {
    pub const fn target(&self) -> &ControlSuccessor<V, T, C> {
        &self.target
    }

    pub const fn continuation(&self) -> Option<&DeferredContinuation<T, C>> {
        self.continuation.as_ref()
    }

    pub const fn link(&self) -> &ControlLink<V> {
        &self.link
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StaticRepeat {
    pub body: &'static crate::SemProgram,
    pub latch: &'static crate::SemProgram,
    pub entry: crate::SemEntry,
    /// Parent authored terminal site. Body/latch execution extends this with
    /// `RepBody`/`RepLatch` rather than starting a fresh provenance root.
    pub parent_site: Option<crate::SemanticSite>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NoRepeat;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlRepeat<V, T, C, R> {
    condition: V,
    body: R,
    exit: ControlSuccessor<V, T, C>,
    fidelity: SemanticFidelity,
}

impl<V, T, C, R> ControlRepeat<V, T, C, R> {
    pub const fn condition(&self) -> &V {
        &self.condition
    }

    pub const fn body(&self) -> &R {
        &self.body
    }

    pub const fn exit(&self) -> &ControlSuccessor<V, T, C> {
        &self.exit
    }

    pub const fn fidelity(&self) -> SemanticFidelity {
        self.fidelity
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PrivateLoopLatch<V> {
    condition: V,
}

impl<V> PrivateLoopLatch<V> {
    pub(crate) const fn new(condition: V) -> Self {
        Self { condition }
    }

    pub const fn condition(&self) -> &V {
        &self.condition
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum ControlTransferInner<V, T, C, R> {
    Edges(ControlEdges<V, T, C>),
    Call(ControlCall<V, T, C>),
    Repeat(ControlRepeat<V, T, C, R>),
    #[doc(hidden)]
    LoopLatch(PrivateLoopLatch<V>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ControlTransferKind {
    Fallthrough,
    Jump,
    Branch,
    Switch,
    Call,
    Return,
    Trap,
    ConditionalTrap,
    Stop,
    Repeat,
    LoopLatch,
}

/// One validated instruction-terminal control record.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ControlTransfer<V, T = ControlTarget<V>, C = DecodeTransitionIntent, R = StaticRepeat> {
    inner: ControlTransferInner<V, T, C, R>,
}

/// The architecture-semantic control domain used before typed CFG admission.
pub type SemanticControl<V> =
    ControlTransfer<V, ControlTarget<V>, DecodeTransitionIntent, StaticRepeat>;

/// Failure while translating the value, target, context, or repeat-body
/// domains of a validated control transfer.
///
/// Mapping is transactional: the translated record is returned only after its
/// resource, width, and structural invariants have been revalidated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlMapError<E> {
    Mapping(E),
    InvalidControl(ControlValidationError),
}

impl<E: fmt::Display> fmt::Display for ControlMapError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mapping(error) => write!(formatter, "control-domain mapping failed: {error}"),
            Self::InvalidControl(error) => {
                write!(formatter, "mapped control transfer is invalid: {error}")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ControlMapError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mapping(error) => Some(error),
            Self::InvalidControl(error) => Some(error),
        }
    }
}

impl<V, T, C, R> ControlTransfer<V, T, C, R> {
    pub const fn inner(&self) -> &ControlTransferInner<V, T, C, R> {
        &self.inner
    }

    pub const fn kind(&self) -> ControlTransferKind {
        match &self.inner {
            ControlTransferInner::Edges(edges) => match edges.kind {
                ControlEdgeKind::Fallthrough => ControlTransferKind::Fallthrough,
                ControlEdgeKind::Jump => ControlTransferKind::Jump,
                ControlEdgeKind::Branch => ControlTransferKind::Branch,
                ControlEdgeKind::Switch => ControlTransferKind::Switch,
                ControlEdgeKind::Return => ControlTransferKind::Return,
                ControlEdgeKind::Trap => ControlTransferKind::Trap,
                ControlEdgeKind::ConditionalTrap => ControlTransferKind::ConditionalTrap,
                ControlEdgeKind::Stop => ControlTransferKind::Stop,
            },
            ControlTransferInner::Call(_) => ControlTransferKind::Call,
            ControlTransferInner::Repeat(_) => ControlTransferKind::Repeat,
            ControlTransferInner::LoopLatch(_) => ControlTransferKind::LoopLatch,
        }
    }

    pub fn edges(&self) -> Option<&ControlEdges<V, T, C>> {
        match &self.inner {
            ControlTransferInner::Edges(edges) => Some(edges),
            ControlTransferInner::Call(_)
            | ControlTransferInner::Repeat(_)
            | ControlTransferInner::LoopLatch(_) => None,
        }
    }

    pub fn call(&self) -> Option<&ControlCall<V, T, C>> {
        match &self.inner {
            ControlTransferInner::Call(call) => Some(call),
            _ => None,
        }
    }

    pub fn repeat(&self) -> Option<&ControlRepeat<V, T, C, R>> {
        match &self.inner {
            ControlTransferInner::Repeat(repeat) => Some(repeat),
            _ => None,
        }
    }

    /// Translate all four caller-owned domains while preserving the exact
    /// authored control topology and metadata.
    ///
    /// This is the canonical remapping path for optimizers, serializers, and
    /// backend adapters. Successor identities and roles, guards, exact switch
    /// constants, destinations, schedules, fidelity, deferred continuations,
    /// link timing, and repeat structure are copied without normalization.
    /// The source record is admitted only after resource-, fidelity-, and
    /// width-dependent validation; remapping is defined to preserve those
    /// semantic widths, so translated backend values need no introspection
    /// trait. The mapper must be referentially consistent:
    /// equal source-domain values must denote the same translated value. This
    /// contract avoids requiring backend emitter values to implement `Eq`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_map_domains<W, U, D, Q, E>(
        &self,
        limits: &ResourceLimits,
        mut map_value: impl FnMut(&V) -> Result<W, E>,
        mut map_target: impl FnMut(&T) -> Result<U, E>,
        mut map_context: impl FnMut(&C) -> Result<D, E>,
        mut map_repeat: impl FnMut(&R) -> Result<Q, E>,
        source_width: impl Fn(&V) -> Option<u16>,
    ) -> Result<ControlTransfer<W, U, D, Q>, ControlMapError<E>> {
        // Domain remapping preserves the semantic type of every value. Check
        // widths before translation so generic backend values do not need a
        // width-introspection trait merely to receive an already typed graph.
        self.validate_constructed_with_widths(limits, &source_width)
            .map_err(ControlMapError::InvalidControl)?;

        fn map_guard<V, W, E>(
            guard: &ControlGuard<V>,
            map_value: &mut impl FnMut(&V) -> Result<W, E>,
        ) -> Result<ControlGuard<W>, E> {
            Ok(match guard {
                ControlGuard::Always => ControlGuard::Always,
                ControlGuard::When(value) => ControlGuard::When(map_value(value)?),
                ControlGuard::Unless(value) => ControlGuard::Unless(map_value(value)?),
                ControlGuard::SelectorEquals { selector, value } => ControlGuard::SelectorEquals {
                    selector: map_value(selector)?,
                    value: value.clone(),
                },
                ControlGuard::SelectorDefault { selector } => ControlGuard::SelectorDefault {
                    selector: map_value(selector)?,
                },
            })
        }

        fn map_destination<T, U, E>(
            destination: &ControlDestination<T>,
            map_target: &mut impl FnMut(&T) -> Result<U, E>,
        ) -> Result<ControlDestination<U>, E> {
            Ok(match destination {
                ControlDestination::Target(target) => {
                    ControlDestination::Target(map_target(target)?)
                }
                ControlDestination::Trap(trap) => ControlDestination::Trap(*trap),
                ControlDestination::Stop(stop) => ControlDestination::Stop(*stop),
                ControlDestination::Incomplete(target) => ControlDestination::Incomplete(*target),
            })
        }

        fn map_successor_context<C, D, E>(
            context: &SuccessorDecodeContext<C>,
            map_context: &mut impl FnMut(&C) -> Result<D, E>,
        ) -> Result<SuccessorDecodeContext<D>, E> {
            Ok(match context {
                SuccessorDecodeContext::Next(context) => {
                    SuccessorDecodeContext::Next(map_context(context)?)
                }
                SuccessorDecodeContext::Terminal => SuccessorDecodeContext::Terminal,
                SuccessorDecodeContext::Unresolved => SuccessorDecodeContext::Unresolved,
            })
        }

        fn map_successor<V, T, C, W, U, D, E>(
            successor: &ControlSuccessor<V, T, C>,
            map_value: &mut impl FnMut(&V) -> Result<W, E>,
            map_target: &mut impl FnMut(&T) -> Result<U, E>,
            map_context: &mut impl FnMut(&C) -> Result<D, E>,
        ) -> Result<ControlSuccessor<W, U, D>, E> {
            Ok(ControlSuccessor {
                id: successor.id,
                role: successor.role,
                guard: map_guard(&successor.guard, map_value)?,
                destination: map_destination(&successor.destination, map_target)?,
                context: map_successor_context(&successor.context, map_context)?,
                schedule: successor.schedule,
                fidelity: successor.fidelity,
            })
        }

        let mapped = (|| -> Result<ControlTransfer<W, U, D, Q>, E> {
            let inner = match &self.inner {
                ControlTransferInner::Edges(edges) => {
                    let successors = edges
                        .successors
                        .iter()
                        .map(|successor| {
                            map_successor(
                                successor,
                                &mut map_value,
                                &mut map_target,
                                &mut map_context,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    ControlTransferInner::Edges(ControlEdges {
                        kind: edges.kind,
                        successors,
                    })
                }
                ControlTransferInner::Call(call) => {
                    let target = map_successor(
                        &call.target,
                        &mut map_value,
                        &mut map_target,
                        &mut map_context,
                    )?;
                    let continuation = call
                        .continuation
                        .as_ref()
                        .map(|continuation| {
                            Ok(DeferredContinuation {
                                id: continuation.id,
                                target: map_target(&continuation.target)?,
                                context: map_context(&continuation.context)?,
                                fidelity: continuation.fidelity,
                            })
                        })
                        .transpose()?;
                    let return_address = match &call.link.return_address {
                        ControlLinkValue::NextInstruction => ControlLinkValue::NextInstruction,
                        ControlLinkValue::Direct(address) => ControlLinkValue::Direct(*address),
                        ControlLinkValue::Computed(value) => {
                            ControlLinkValue::Computed(map_value(value)?)
                        }
                    };
                    ControlTransferInner::Call(ControlCall {
                        target,
                        continuation,
                        link: ControlLink {
                            return_address,
                            timing: call.link.timing,
                        },
                    })
                }
                ControlTransferInner::Repeat(repeat) => {
                    ControlTransferInner::Repeat(ControlRepeat {
                        condition: map_value(&repeat.condition)?,
                        body: map_repeat(&repeat.body)?,
                        exit: map_successor(
                            &repeat.exit,
                            &mut map_value,
                            &mut map_target,
                            &mut map_context,
                        )?,
                        fidelity: repeat.fidelity,
                    })
                }
                ControlTransferInner::LoopLatch(latch) => ControlTransferInner::LoopLatch(
                    PrivateLoopLatch::new(map_value(&latch.condition)?),
                ),
            };
            Ok(ControlTransfer { inner })
        })()
        .map_err(ControlMapError::Mapping)?;

        mapped
            .validate_constructed_with_widths(limits, |_| None)
            .map_err(ControlMapError::InvalidControl)?;
        Ok(mapped)
    }

    /// Validate value-width and resource-dependent invariants after a checked
    /// constructor has established the record's structural shape. This path
    /// intentionally does not require emitter values to implement `Eq`.
    pub fn validate_constructed_with_widths(
        &self,
        limits: &ResourceLimits,
        width: impl Fn(&V) -> Option<u16>,
    ) -> Result<(), ControlValidationError> {
        match &self.inner {
            ControlTransferInner::Edges(edges) => {
                limits.check(
                    ResourceKind::CfgEdges,
                    u64::try_from(edges.successors.len()).unwrap_or(u64::MAX),
                )?;
                for successor in &edges.successors {
                    validate_successor(successor, &width)?;
                }
                Ok(())
            }
            ControlTransferInner::Call(call) => {
                limits.check(
                    ResourceKind::CfgEdges,
                    if call.continuation.is_some() { 2 } else { 1 },
                )?;
                validate_successor(&call.target, &width)?;
                if let Some(continuation) = &call.continuation {
                    continuation.fidelity.validate()?;
                }
                Ok(())
            }
            ControlTransferInner::Repeat(repeat) => {
                validate_predicate_width(&repeat.condition, &width)?;
                repeat.fidelity.validate()?;
                validate_successor(&repeat.exit, &width)
            }
            ControlTransferInner::LoopLatch(latch) => {
                validate_predicate_width(&latch.condition, &width)
            }
        }
    }

    pub fn validate_with_widths(
        &self,
        limits: &ResourceLimits,
        width: impl Fn(&V) -> Option<u16>,
    ) -> Result<(), ControlValidationError>
    where
        V: Eq,
        T: Eq,
        C: Eq,
    {
        match &self.inner {
            ControlTransferInner::Edges(edges) => edges.validate_with_widths(limits, &width),
            ControlTransferInner::Call(call) => call.validate_with_widths(limits, &width),
            ControlTransferInner::Repeat(repeat) => {
                validate_predicate_width(&repeat.condition, &width)?;
                repeat.fidelity.validate()?;
                validate_successor(&repeat.exit, &width)?;
                Ok(())
            }
            ControlTransferInner::LoopLatch(latch) => {
                validate_predicate_width(&latch.condition, &width)
            }
        }
    }
}

impl<V> ControlTransfer<V, ControlTarget<V>, DecodeTransitionIntent, StaticRepeat> {
    /// Translate every semantic SSA value, including values nested in indirect
    /// targets and computed call links.
    ///
    /// Decoder-transition intents and static repeat programs are retained
    /// exactly. `source_width` reports the already-typed source value width;
    /// the mapped value is required to preserve it. Use
    /// [`ControlTransfer::try_map_domains`] when the other domains also need
    /// translation.
    pub fn try_map_values<W, E>(
        &self,
        limits: &ResourceLimits,
        map_value: impl FnMut(&V) -> Result<W, E>,
        source_width: impl Fn(&V) -> Option<u16>,
    ) -> Result<SemanticControl<W>, ControlMapError<E>> {
        use std::cell::RefCell;

        // `try_map_domains` visits domains sequentially. Interior mutability
        // lets indirect targets share the caller's one stateful value mapper,
        // preserving allocator/cache behavior across every control use.
        let map_value = RefCell::new(map_value);
        self.try_map_domains(
            limits,
            |value| (map_value.borrow_mut())(value),
            |target| {
                Ok(match target {
                    ControlTarget::NextInstruction => ControlTarget::NextInstruction,
                    ControlTarget::Direct(address) => ControlTarget::Direct(*address),
                    ControlTarget::Indirect(value) => {
                        ControlTarget::Indirect((map_value.borrow_mut())(value)?)
                    }
                })
            },
            |context| Ok(*context),
            |repeat| Ok(repeat.clone()),
            source_width,
        )
    }
}

impl<V: Clone, T: Clone, C: Clone, R> ControlTransfer<V, T, C, R> {
    pub fn fallthrough(
        context: C,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError>
    where
        T: From<ControlTarget<V>>,
    {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Fallthrough,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::Fallthrough,
                    ControlGuard::Always,
                    ControlDestination::Target(T::from(ControlTarget::NextInstruction)),
                    SuccessorDecodeContext::Next(context),
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )],
            }),
        })
    }

    pub fn jump(
        target: T,
        context: C,
        schedule: ControlSchedule,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Jump,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::Transfer,
                    ControlGuard::Always,
                    ControlDestination::Target(target),
                    SuccessorDecodeContext::Next(context),
                    schedule,
                    fidelity,
                )],
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn branch(
        condition: V,
        taken: T,
        taken_context: C,
        fallthrough: T,
        fallthrough_context: C,
        delay: ControlDelayPlan,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        let (taken_schedule, fallthrough_schedule) = delay.branch_schedules();
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Branch,
                successors: vec![
                    ControlSuccessor::new(
                        0,
                        ControlSuccessorRole::Taken,
                        ControlGuard::When(condition.clone()),
                        ControlDestination::Target(taken),
                        SuccessorDecodeContext::Next(taken_context),
                        taken_schedule,
                        fidelity,
                    ),
                    ControlSuccessor::new(
                        1,
                        ControlSuccessorRole::NotTaken,
                        ControlGuard::Unless(condition),
                        ControlDestination::Target(fallthrough),
                        SuccessorDecodeContext::Next(fallthrough_context),
                        fallthrough_schedule,
                        fidelity,
                    ),
                ],
            }),
        })
    }

    pub fn switch(
        selector: V,
        cases: Vec<(ControlCaseConstant, T, C)>,
        default: (T, C),
        fidelity: SemanticFidelity,
        limits: &ResourceLimits,
    ) -> Result<Self, ControlValidationError> {
        if cases.is_empty() {
            return Err(ControlValidationError::EmptySwitchCases);
        }
        limits.check(
            ResourceKind::CfgEdges,
            u64::try_from(cases.len().saturating_add(1)).unwrap_or(u64::MAX),
        )?;
        limits.check(
            ResourceKind::PermutationElements,
            u64::try_from(cases.len()).unwrap_or(u64::MAX),
        )?;
        fidelity.validate()?;
        for (index, (value, _, _)) in cases.iter().enumerate() {
            if cases[..index].iter().any(|(prior, _, _)| prior == value) {
                return Err(ControlValidationError::DuplicateCaseConstant);
            }
            if let Some((first, _, _)) = cases.first()
                && first.bits() != value.bits()
            {
                return Err(ControlValidationError::InconsistentCaseWidths {
                    expected: first.bits(),
                    actual: value.bits(),
                });
            }
        }
        let mut successors = Vec::with_capacity(cases.len().saturating_add(1));
        for (index, (value, target, context)) in cases.into_iter().enumerate() {
            successors.push(ControlSuccessor::new(
                u32::try_from(index).map_err(|_| ControlValidationError::TooManySuccessors)?,
                ControlSuccessorRole::Case(
                    u32::try_from(index).map_err(|_| ControlValidationError::TooManySuccessors)?,
                ),
                ControlGuard::SelectorEquals {
                    selector: selector.clone(),
                    value,
                },
                ControlDestination::Target(target),
                SuccessorDecodeContext::Next(context),
                ControlSchedule::InstructionBoundary,
                fidelity,
            ));
        }
        let default_id = u32::try_from(successors.len())
            .map_err(|_| ControlValidationError::TooManySuccessors)?;
        successors.push(ControlSuccessor::new(
            default_id,
            ControlSuccessorRole::Default,
            ControlGuard::SelectorDefault { selector },
            ControlDestination::Target(default.0),
            SuccessorDecodeContext::Next(default.1),
            ControlSchedule::InstructionBoundary,
            fidelity,
        ));
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Switch,
                successors,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call_target(
        target: T,
        target_context: C,
        continuation: Option<(T, C, SemanticFidelity)>,
        link: ControlLink<V>,
        schedule: ControlSchedule,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        if let Some((_, _, continuation_fidelity)) = continuation.as_ref() {
            continuation_fidelity.validate()?;
        }
        let delayed = schedule.delay_slots() != 0;
        if (delayed && link.timing() == LinkTiming::BeforeTransfer)
            || (!delayed && link.timing() != LinkTiming::BeforeTransfer)
        {
            return Err(ControlValidationError::InvalidLinkTiming);
        }
        Ok(Self {
            inner: ControlTransferInner::Call(ControlCall {
                target: ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::CallTarget,
                    ControlGuard::Always,
                    ControlDestination::Target(target),
                    SuccessorDecodeContext::Next(target_context),
                    schedule,
                    fidelity,
                ),
                continuation: continuation.map(|(target, context, fidelity)| {
                    DeferredContinuation {
                        id: ControlSuccessorId::new(1),
                        target,
                        context,
                        fidelity,
                    }
                }),
                link,
            }),
        })
    }

    pub fn resolved_return(
        target: T,
        context: C,
        schedule: ControlSchedule,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Return,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::ReturnTarget,
                    ControlGuard::Always,
                    ControlDestination::Target(target),
                    SuccessorDecodeContext::Next(context),
                    schedule,
                    fidelity,
                )],
            }),
        })
    }

    pub fn unresolved_return(
        target: UnresolvedControlTarget,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Return,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::ReturnTarget,
                    ControlGuard::Always,
                    ControlDestination::Incomplete(target),
                    SuccessorDecodeContext::Unresolved,
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )],
            }),
        })
    }

    pub fn trap(
        trap: ControlTrap,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Trap,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::Transfer,
                    ControlGuard::Always,
                    ControlDestination::Trap(trap),
                    SuccessorDecodeContext::Terminal,
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )],
            }),
        })
    }

    pub fn conditional_trap(
        condition: V,
        trap: ControlTrap,
        fallthrough: T,
        fallthrough_context: C,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::ConditionalTrap,
                successors: vec![
                    ControlSuccessor::new(
                        0,
                        ControlSuccessorRole::Taken,
                        ControlGuard::When(condition.clone()),
                        ControlDestination::Trap(trap),
                        SuccessorDecodeContext::Terminal,
                        ControlSchedule::InstructionBoundary,
                        fidelity,
                    ),
                    ControlSuccessor::new(
                        1,
                        ControlSuccessorRole::NotTaken,
                        ControlGuard::Unless(condition),
                        ControlDestination::Target(fallthrough),
                        SuccessorDecodeContext::Next(fallthrough_context),
                        ControlSchedule::InstructionBoundary,
                        fidelity,
                    ),
                ],
            }),
        })
    }

    pub fn stop(
        stop: ControlStop,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Stop,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::Transfer,
                    ControlGuard::Always,
                    ControlDestination::Stop(stop),
                    SuccessorDecodeContext::Terminal,
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )],
            }),
        })
    }

    pub fn repeat_loop(
        condition: V,
        body: R,
        exit: T,
        exit_context: C,
        fidelity: SemanticFidelity,
    ) -> Result<Self, ControlValidationError> {
        fidelity.validate()?;
        Ok(Self {
            inner: ControlTransferInner::Repeat(ControlRepeat {
                condition,
                body,
                exit: ControlSuccessor::new(
                    1,
                    ControlSuccessorRole::RepeatExit,
                    ControlGuard::Always,
                    ControlDestination::Target(exit),
                    SuccessorDecodeContext::Next(exit_context),
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                ),
                fidelity,
            }),
        })
    }

    pub(crate) fn loop_latch(condition: V) -> Self {
        Self {
            inner: ControlTransferInner::LoopLatch(PrivateLoopLatch::new(condition)),
        }
    }
}

impl<V: Eq, T: Eq, C: Eq> ControlEdges<V, T, C> {
    fn validate_with_widths(
        &self,
        limits: &ResourceLimits,
        width: &impl Fn(&V) -> Option<u16>,
    ) -> Result<(), ControlValidationError> {
        if self.successors.is_empty() {
            return Err(ControlValidationError::EmptySuccessors);
        }
        limits.check(
            ResourceKind::CfgEdges,
            u64::try_from(self.successors.len()).unwrap_or(u64::MAX),
        )?;
        for (index, successor) in self.successors.iter().enumerate() {
            validate_successor(successor, width)?;
            for prior in &self.successors[..index] {
                if prior.id == successor.id {
                    return Err(ControlValidationError::DuplicateSuccessorId(successor.id));
                }
                if prior.role == successor.role {
                    return Err(ControlValidationError::DuplicateSuccessorRole(
                        successor.role,
                    ));
                }
                if prior.guard == successor.guard
                    && prior.destination == successor.destination
                    && prior.context != successor.context
                {
                    return Err(ControlValidationError::ConflictingTargetContext);
                }
            }
        }

        match self.kind {
            ControlEdgeKind::Fallthrough => {
                require_one(
                    &self.successors,
                    ControlSuccessorRole::Fallthrough,
                    DestinationClass::Target,
                )?;
            }
            ControlEdgeKind::Jump => {
                require_one(
                    &self.successors,
                    ControlSuccessorRole::Transfer,
                    DestinationClass::TargetOrIncomplete,
                )?;
            }
            ControlEdgeKind::Return => {
                require_one(
                    &self.successors,
                    ControlSuccessorRole::ReturnTarget,
                    DestinationClass::TargetOrIncomplete,
                )?;
            }
            ControlEdgeKind::Trap => {
                require_one(
                    &self.successors,
                    ControlSuccessorRole::Transfer,
                    DestinationClass::Trap,
                )?;
            }
            ControlEdgeKind::Stop => {
                require_one(
                    &self.successors,
                    ControlSuccessorRole::Transfer,
                    DestinationClass::Stop,
                )?;
            }
            ControlEdgeKind::Branch => {
                validate_complementary_pair(
                    &self.successors,
                    ControlSuccessorRole::Taken,
                    DestinationClass::TargetOrIncomplete,
                    ControlSuccessorRole::NotTaken,
                    DestinationClass::TargetOrIncomplete,
                )?;
            }
            ControlEdgeKind::ConditionalTrap => {
                validate_complementary_pair(
                    &self.successors,
                    ControlSuccessorRole::Taken,
                    DestinationClass::Trap,
                    ControlSuccessorRole::NotTaken,
                    DestinationClass::TargetOrIncomplete,
                )?;
            }
            ControlEdgeKind::Switch => validate_switch(&self.successors, limits, width)?,
        }
        Ok(())
    }
}

impl<V: Eq, T: Eq, C: Eq> ControlCall<V, T, C> {
    fn validate_with_widths(
        &self,
        limits: &ResourceLimits,
        width: &impl Fn(&V) -> Option<u16>,
    ) -> Result<(), ControlValidationError> {
        limits.check(
            ResourceKind::CfgEdges,
            if self.continuation.is_some() { 2 } else { 1 },
        )?;
        validate_successor(&self.target, width)?;
        if self.target.role != ControlSuccessorRole::CallTarget
            || !matches!(self.target.guard, ControlGuard::Always)
            || !matches!(self.target.destination, ControlDestination::Target(_))
            || !matches!(self.target.context, SuccessorDecodeContext::Next(_))
        {
            return Err(ControlValidationError::InvalidCallTarget);
        }
        let delayed = self.target.schedule.delay_slots() != 0;
        if (delayed && self.link.timing == LinkTiming::BeforeTransfer)
            || (!delayed && self.link.timing != LinkTiming::BeforeTransfer)
        {
            return Err(ControlValidationError::InvalidLinkTiming);
        }
        if let Some(continuation) = &self.continuation {
            if continuation.id == self.target.id {
                return Err(ControlValidationError::DuplicateSuccessorId(
                    continuation.id,
                ));
            }
            continuation.fidelity.validate()?;
        }
        Ok(())
    }
}

fn validate_successor<V, T, C>(
    successor: &ControlSuccessor<V, T, C>,
    width: &impl Fn(&V) -> Option<u16>,
) -> Result<(), ControlValidationError> {
    successor.fidelity.validate()?;
    match (&successor.destination, &successor.context) {
        (ControlDestination::Target(_), SuccessorDecodeContext::Next(_))
        | (ControlDestination::Trap(_), SuccessorDecodeContext::Terminal)
        | (ControlDestination::Stop(_), SuccessorDecodeContext::Terminal)
        | (ControlDestination::Incomplete(_), SuccessorDecodeContext::Unresolved) => {}
        _ => return Err(ControlValidationError::DestinationContextMismatch),
    }
    match &successor.guard {
        ControlGuard::Always => {}
        ControlGuard::When(value) | ControlGuard::Unless(value) => {
            validate_predicate_width(value, width)?;
        }
        ControlGuard::SelectorEquals { selector, value } => {
            if let Some(actual) = width(selector)
                && actual != value.bits()
            {
                return Err(ControlValidationError::SelectorCaseWidthMismatch {
                    selector: actual,
                    case: value.bits(),
                });
            }
        }
        ControlGuard::SelectorDefault { .. } => {}
    }
    Ok(())
}

fn validate_predicate_width<V>(
    value: &V,
    width: &impl Fn(&V) -> Option<u16>,
) -> Result<(), ControlValidationError> {
    if let Some(actual) = width(value)
        && actual != 1
    {
        return Err(ControlValidationError::PredicateWidth { actual });
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum DestinationClass {
    Target,
    TargetOrIncomplete,
    Trap,
    Stop,
}

fn destination_matches<T>(destination: &ControlDestination<T>, class: DestinationClass) -> bool {
    match class {
        DestinationClass::Target => matches!(destination, ControlDestination::Target(_)),
        DestinationClass::TargetOrIncomplete => matches!(
            destination,
            ControlDestination::Target(_) | ControlDestination::Incomplete(_)
        ),
        DestinationClass::Trap => matches!(destination, ControlDestination::Trap(_)),
        DestinationClass::Stop => matches!(destination, ControlDestination::Stop(_)),
    }
}

fn require_one<V, T, C>(
    successors: &[ControlSuccessor<V, T, C>],
    role: ControlSuccessorRole,
    destination: DestinationClass,
) -> Result<(), ControlValidationError> {
    let [successor] = successors else {
        return Err(ControlValidationError::InvalidSuccessorShape);
    };
    if successor.role != role
        || !matches!(successor.guard, ControlGuard::Always)
        || !destination_matches(&successor.destination, destination)
    {
        return Err(ControlValidationError::InvalidSuccessorShape);
    }
    Ok(())
}

fn validate_complementary_pair<V: Eq, T, C>(
    successors: &[ControlSuccessor<V, T, C>],
    first_role: ControlSuccessorRole,
    first_destination: DestinationClass,
    second_role: ControlSuccessorRole,
    second_destination: DestinationClass,
) -> Result<(), ControlValidationError> {
    let [first, second] = successors else {
        return Err(ControlValidationError::InvalidSuccessorShape);
    };
    let complementary = matches!(
        (&first.guard, &second.guard),
        (ControlGuard::When(left), ControlGuard::Unless(right)) if left == right
    );
    if first.role != first_role
        || second.role != second_role
        || !destination_matches(&first.destination, first_destination)
        || !destination_matches(&second.destination, second_destination)
        || !complementary
        || !compatible_delay_schedules(first.schedule, second.schedule)
    {
        return Err(ControlValidationError::InvalidSuccessorShape);
    }
    Ok(())
}

fn compatible_delay_schedules(left: ControlSchedule, right: ControlSchedule) -> bool {
    match (left, right) {
        (ControlSchedule::InstructionBoundary, ControlSchedule::InstructionBoundary) => true,
        (
            ControlSchedule::AfterDelaySlots {
                count: left_count,
                disposition: left_disposition,
                commits: left_commits,
            },
            ControlSchedule::AfterDelaySlots {
                count: right_count,
                disposition: right_disposition,
                commits: right_commits,
            },
        ) => {
            left_count == right_count
                && left_commits == right_commits
                && !matches!(
                    (left_disposition, right_disposition),
                    (DelaySlotDisposition::Annul, DelaySlotDisposition::Annul)
                )
        }
        _ => false,
    }
}

fn validate_switch<V: Eq, T, C>(
    successors: &[ControlSuccessor<V, T, C>],
    limits: &ResourceLimits,
    width: &impl Fn(&V) -> Option<u16>,
) -> Result<(), ControlValidationError> {
    if successors.len() < 2 {
        return Err(ControlValidationError::InvalidSuccessorShape);
    }
    limits.check(
        ResourceKind::PermutationElements,
        u64::try_from(successors.len() - 1).unwrap_or(u64::MAX),
    )?;
    let mut selector = None;
    let mut cases: Vec<&ControlCaseConstant> = Vec::with_capacity(successors.len() - 1);
    for (index, successor) in successors.iter().enumerate() {
        if index + 1 == successors.len() {
            let ControlGuard::SelectorDefault {
                selector: default_selector,
            } = &successor.guard
            else {
                return Err(ControlValidationError::InvalidSuccessorShape);
            };
            if successor.role != ControlSuccessorRole::Default
                || selector.is_some_and(|value| value != default_selector)
            {
                return Err(ControlValidationError::InvalidSuccessorShape);
            }
        } else {
            let ControlGuard::SelectorEquals {
                selector: case_selector,
                value,
            } = &successor.guard
            else {
                return Err(ControlValidationError::InvalidSuccessorShape);
            };
            if successor.role
                != ControlSuccessorRole::Case(
                    u32::try_from(index).map_err(|_| ControlValidationError::TooManySuccessors)?,
                )
                || selector.is_some_and(|current| current != case_selector)
                || cases.contains(&value)
            {
                return Err(if cases.contains(&value) {
                    ControlValidationError::DuplicateCaseConstant
                } else {
                    ControlValidationError::InvalidSuccessorShape
                });
            }
            if let Some(actual) = width(case_selector)
                && actual != value.bits()
            {
                return Err(ControlValidationError::SelectorCaseWidthMismatch {
                    selector: actual,
                    case: value.bits(),
                });
            }
            selector = Some(case_selector);
            cases.push(value);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlValidationError {
    LimitExceeded(crate::LimitExceeded),
    Choice(ChoiceValidationError),
    Fidelity(crate::FidelityValidationError),
    CaseWidthOutOfRange {
        bits: u16,
    },
    TrapImmediateOutsideWidth {
        value: u64,
        bits: u16,
    },
    TrapImmediateWidthMismatch {
        role: TrapImmediateRole,
        expected: u16,
        actual: u16,
    },
    ZeroDelaySlots,
    TooManySuccessors,
    EmptySuccessors,
    EmptySwitchCases,
    DuplicateSuccessorId(ControlSuccessorId),
    DuplicateSuccessorRole(ControlSuccessorRole),
    DuplicateCaseConstant,
    InconsistentCaseWidths {
        expected: u16,
        actual: u16,
    },
    ConflictingTargetContext,
    DestinationContextMismatch,
    InvalidSuccessorShape,
    InvalidCallTarget,
    InvalidLinkTiming,
    PredicateWidth {
        actual: u16,
    },
    SelectorCaseWidthMismatch {
        selector: u16,
        case: u16,
    },
    LegacyControl(&'static str),
}

impl From<crate::LimitExceeded> for ControlValidationError {
    fn from(value: crate::LimitExceeded) -> Self {
        Self::LimitExceeded(value)
    }
}

impl From<ChoiceValidationError> for ControlValidationError {
    fn from(value: ChoiceValidationError) -> Self {
        Self::Choice(value)
    }
}

impl From<crate::FidelityValidationError> for ControlValidationError {
    fn from(value: crate::FidelityValidationError) -> Self {
        Self::Fidelity(value)
    }
}

impl fmt::Display for ControlValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ControlValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::Choice(error) => Some(error),
            Self::Fidelity(error) => Some(error),
            _ => None,
        }
    }
}

impl<V: Clone> ControlEffect<V> {
    /// Checked migration adapter from the legacy variant surface into the
    /// unified record. Mode metadata is removed from targets and becomes the
    /// successor's sole decode-transition intent, so the adapter cannot retain
    /// contradictory target/context state.
    pub fn into_unified(
        self,
        fidelity: SemanticFidelity,
        terminal_site: Option<crate::SemanticSite>,
        limits: &ResourceLimits,
        width: impl Fn(&V) -> Option<u16>,
    ) -> Result<SemanticControl<V>, ControlValidationError> {
        let transfer = match self {
            Self::FallThrough => {
                ControlTransfer::fallthrough(DecodeTransitionIntent::Preserve, fidelity)?
            }
            Self::Jump { target } => {
                let (target, context) = split_legacy_target(target);
                ControlTransfer::jump(
                    target,
                    context,
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )?
            }
            Self::Branch {
                cond,
                taken,
                fallthrough,
                delay_slots,
                annul,
            } => {
                let (taken, taken_context) = split_legacy_target(taken);
                let delay = legacy_delay_plan(delay_slots, annul)?;
                ControlTransfer::branch(
                    cond,
                    taken,
                    taken_context,
                    ControlTarget::Direct(fallthrough),
                    DecodeTransitionIntent::Preserve,
                    delay,
                    fidelity,
                )?
            }
            Self::Call { target, return_to } => {
                let (target, target_context) = split_legacy_target(target);
                ControlTransfer::call_target(
                    target,
                    target_context,
                    Some((
                        ControlTarget::Direct(return_to),
                        DecodeTransitionIntent::Preserve,
                        fidelity,
                    )),
                    ControlLink::new(
                        ControlLinkValue::Direct(return_to),
                        LinkTiming::BeforeTransfer,
                    ),
                    ControlSchedule::InstructionBoundary,
                    fidelity,
                )?
            }
            Self::Return {
                target: Some(target),
            } => ControlTransfer::resolved_return(
                ControlTarget::Indirect(target),
                DecodeTransitionIntent::Preserve,
                ControlSchedule::InstructionBoundary,
                fidelity,
            )?,
            Self::Return { target: None } => ControlTransfer::unresolved_return(
                UnresolvedControlTarget::new(UnresolvedControlReason::MissingTargetValue),
                fidelity,
            )?,
            Self::Trap { kind } => {
                ControlTransfer::trap(ControlTrap::new(kind, TrapPayload::None), fidelity)?
            }
            Self::Rep {
                cond,
                body,
                latch,
                entry,
            } => ControlTransfer::repeat_loop(
                cond,
                StaticRepeat {
                    body,
                    latch,
                    entry,
                    parent_site: terminal_site,
                },
                ControlTarget::NextInstruction,
                DecodeTransitionIntent::Preserve,
                fidelity,
            )?,
            Self::LoopLatch { cond } => ControlTransfer::loop_latch(cond),
            Self::Switch {
                value,
                cases,
                default,
            } => {
                let bits = width(&value).unwrap_or(64);
                let cases = cases
                    .into_iter()
                    .map(|(case, target)| {
                        Ok((
                            ControlCaseConstant::try_u64(case, bits, limits)?,
                            ControlTarget::Direct(target),
                            DecodeTransitionIntent::Preserve,
                        ))
                    })
                    .collect::<Result<Vec<_>, ControlValidationError>>()?;
                ControlTransfer::switch(
                    value,
                    cases,
                    (
                        ControlTarget::Direct(default),
                        DecodeTransitionIntent::Preserve,
                    ),
                    fidelity,
                    limits,
                )?
            }
        };
        transfer.validate_constructed_with_widths(limits, width)?;
        Ok(transfer)
    }
}

fn split_legacy_target<V>(target: Target<V>) -> (ControlTarget<V>, DecodeTransitionIntent) {
    match target {
        Target::Direct { va, mode } => (ControlTarget::Direct(va), legacy_mode_intent(mode)),
        Target::Indirect { value, mode } => {
            (ControlTarget::Indirect(value), legacy_mode_intent(mode))
        }
    }
}

const fn legacy_mode_intent(mode: ModeSwitch) -> DecodeTransitionIntent {
    match mode {
        ModeSwitch::Same => DecodeTransitionIntent::Preserve,
        ModeSwitch::To(mode) => DecodeTransitionIntent::ToMode(mode),
        ModeSwitch::AddressBit { bit, set, clear } => {
            DecodeTransitionIntent::TargetAddressBit { bit, set, clear }
        }
        ModeSwitch::Dynamic => DecodeTransitionIntent::Dynamic,
    }
}

fn legacy_delay_plan(
    delay_slots: u8,
    annul: AnnulRule,
) -> Result<ControlDelayPlan, ControlValidationError> {
    match (delay_slots, annul) {
        (0, AnnulRule::None) => Ok(ControlDelayPlan::None),
        (0, AnnulRule::AnnulIfNotTaken) => Err(ControlValidationError::LegacyControl(
            "annulment requires at least one delay slot",
        )),
        (count, AnnulRule::None) => {
            ControlDelayPlan::always(count, DelaySlotCommitPolicy::PerInstruction)
        }
        (count, AnnulRule::AnnulIfNotTaken) => {
            ControlDelayPlan::taken_only(count, DelaySlotCommitPolicy::PerInstruction)
        }
    }
}

#[cfg(test)]
mod unified_tests {
    use super::*;
    use crate::{
        AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, Architecture,
        DecoderModeId, EnabledFeatures, Endian, Extension, FlagModel, MemoryAccessClass, ModeDesc,
        ModeProfile, PrivilegeModel, RegisterDesc, RegisterFile, StackDirection, StackModel,
        WriteRules, WritebackKind,
    };

    static TEST_SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[ModeDesc] = &[
        ModeDesc {
            id: CpuMode(0),
            decoder_mode: DecoderModeId(10),
            profile: ModeProfile::flat(64),
        },
        ModeDesc {
            id: CpuMode(1),
            decoder_mode: DecoderModeId(11),
            profile: ModeProfile {
                endianness: Endian::Big,
                ..ModeProfile::flat(32)
            },
        },
    ];
    static TEST_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        AddressSpaceAliasGroup(0),
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    )];
    static TEST_EXTENSIONS: &[Extension] = &[Extension::new("alpha"), Extension::new("beta")];
    static TEST_MANIFEST: ArchManifest = ArchManifest {
        name: "control-test",
        id: Architecture(0xfffd),
        modes: TEST_MODES,
        branch_delay_slots: 0,
        register_file: RegisterFile {
            banks: &[],
            zero_register: None,
            link_register: None,
            stack_pointer: TEST_SP,
            write_rules: WriteRules::NONE,
        },
        flag_model: FlagModel::NONE,
        addressing: AddressingModel {
            has_segments: false,
            segment_bases: [None; 6],
            has_index_scale: false,
            has_writeback: WritebackKind::None,
            rip_relative: false,
            max_displacement_bits: 64,
            segment_caches: None,
        },
        privilege: PrivilegeModel::NONE,
        stack_model: StackModel {
            direction: StackDirection::Down,
            alignment_bytes: 8,
            sp: TEST_SP,
        },
        address_spaces: TEST_SPACES,
        endianness: Endian::Little,
        extensions: TEST_EXTENSIONS,
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct TestState(u8);

    impl DecodeArchitectureState for TestState {
        fn stable_identity(
            &self,
            limits: &ResourceLimits,
        ) -> Result<crate::DecodeStateIdentity, DecodeContextError> {
            crate::DecodeStateIdentity::try_new("test.control-state", 1, vec![self.0], limits)
        }
    }

    fn context(state: u8) -> DecodeContext<TestState> {
        DecodeContext::for_manifest(
            &TEST_MANIFEST,
            CpuMode(0),
            EnabledFeatures::try_from_iter([crate::DecodeFeature(0)], &ResourceLimits::STANDARD)
                .unwrap(),
            TestState(state),
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    #[test]
    fn case_constants_are_canonical_wide_and_bounded() {
        let value = ControlCaseConstant::try_new(128, &[0x1122, 0x3344], &ResourceLimits::STANDARD)
            .unwrap();
        assert_eq!(value.bits(), 128);
        assert_eq!(value.limbs(), &[0x1122, 0x3344]);
        assert!(matches!(
            ControlCaseConstant::try_new(0, &[], &ResourceLimits::STANDARD),
            Err(ControlValidationError::CaseWidthOutOfRange { bits: 0 })
        ));
        assert!(matches!(
            ControlCaseConstant::try_new(513, &[0; 9], &ResourceLimits::STANDARD),
            Err(ControlValidationError::CaseWidthOutOfRange { bits: 513 })
        ));
        assert!(ControlCaseConstant::try_new(65, &[0, 2], &ResourceLimits::STANDARD).is_err());

        let mut limits = ResourceLimits::STANDARD;
        limits.permutation_elements = 1;
        assert!(matches!(
            ControlCaseConstant::try_new(128, &[0, 0], &limits),
            Err(ControlValidationError::LimitExceeded(_))
        ));
    }

    #[test]
    fn complementary_branch_retains_taken_only_delay_schedule_and_checks_width() {
        let transfer: SemanticControl<u32> = ControlTransfer::branch(
            7,
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::ToMode(CpuMode(1)),
            ControlTarget::Direct(0x1004),
            DecodeTransitionIntent::Preserve,
            ControlDelayPlan::taken_only(1, DelaySlotCommitPolicy::PerInstruction).unwrap(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        transfer
            .validate_with_widths(&ResourceLimits::STANDARD, |value| {
                (*value == 7).then_some(1)
            })
            .unwrap();
        let successors = transfer.edges().unwrap().successors();
        assert!(matches!(
            successors[0].schedule(),
            ControlSchedule::AfterDelaySlots {
                disposition: DelaySlotDisposition::Execute,
                ..
            }
        ));
        assert!(matches!(
            successors[1].schedule(),
            ControlSchedule::AfterDelaySlots {
                disposition: DelaySlotDisposition::Annul,
                ..
            }
        ));
        assert_eq!(
            transfer.validate_with_widths(&ResourceLimits::STANDARD, |_| Some(8)),
            Err(ControlValidationError::PredicateWidth { actual: 8 })
        );
    }

    #[test]
    fn switch_derives_default_complement_and_rejects_duplicate_wide_cases() {
        let empty: Result<SemanticControl<u32>, _> = ControlTransfer::switch(
            9,
            Vec::new(),
            (
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        );
        assert!(matches!(
            empty,
            Err(ControlValidationError::EmptySwitchCases)
        ));

        let case = ControlCaseConstant::try_new(128, &[1, 2], &ResourceLimits::STANDARD).unwrap();
        let result: Result<SemanticControl<u32>, _> = ControlTransfer::switch(
            9,
            vec![
                (
                    case.clone(),
                    ControlTarget::Direct(0x2000),
                    DecodeTransitionIntent::Preserve,
                ),
                (
                    case,
                    ControlTarget::Direct(0x3000),
                    DecodeTransitionIntent::ToMode(CpuMode(1)),
                ),
            ],
            (
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        );
        assert!(matches!(
            result,
            Err(ControlValidationError::DuplicateCaseConstant)
        ));

        let good: SemanticControl<u32> = ControlTransfer::switch(
            9,
            vec![(
                ControlCaseConstant::try_new(128, &[1, 2], &ResourceLimits::STANDARD).unwrap(),
                ControlTarget::Direct(0x2000),
                DecodeTransitionIntent::Preserve,
            )],
            (
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        good.validate_with_widths(&ResourceLimits::STANDARD, |_| Some(128))
            .unwrap();
        assert!(matches!(
            good.edges().unwrap().successors()[1].guard(),
            ControlGuard::SelectorDefault { .. }
        ));

        let inconsistent: Result<SemanticControl<u32>, _> = ControlTransfer::switch(
            9,
            vec![
                (
                    ControlCaseConstant::try_u64(1, 8, &ResourceLimits::STANDARD).unwrap(),
                    ControlTarget::Direct(0x2000),
                    DecodeTransitionIntent::Preserve,
                ),
                (
                    ControlCaseConstant::try_u64(2, 16, &ResourceLimits::STANDARD).unwrap(),
                    ControlTarget::Direct(0x3000),
                    DecodeTransitionIntent::Preserve,
                ),
            ],
            (
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        );
        assert!(matches!(
            inconsistent,
            Err(ControlValidationError::InconsistentCaseWidths {
                expected: 8,
                actual: 16
            })
        ));
    }

    #[test]
    fn public_constructors_reject_invalid_fidelity() {
        let mut invalid = SemanticFidelity::UNKNOWN;
        invalid.coverage = crate::SemanticCoverage::Exact;
        let result: Result<SemanticControl<u32>, _> = ControlTransfer::jump(
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::Preserve,
            ControlSchedule::InstructionBoundary,
            invalid,
        );
        assert!(matches!(result, Err(ControlValidationError::Fidelity(_))));
    }

    #[test]
    fn call_continuation_is_deferred_not_an_immediate_successor() {
        let transfer: SemanticControl<u32> = ControlTransfer::call_target(
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::Preserve,
            Some((
                ControlTarget::Direct(0x1004),
                DecodeTransitionIntent::Preserve,
                SemanticFidelity::UNKNOWN,
            )),
            ControlLink::new(ControlLinkValue::Direct(0x1004), LinkTiming::BeforeTransfer),
            ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        transfer
            .validate_with_widths(&ResourceLimits::STANDARD, |_| None)
            .unwrap();
        assert!(transfer.edges().is_none());
        let call = transfer.call().unwrap();
        assert_eq!(call.target().id(), ControlSuccessorId::new(0));
        assert_eq!(
            call.continuation().unwrap().id(),
            ControlSuccessorId::new(1)
        );
    }

    #[test]
    fn semantic_value_mapping_covers_indirect_targets_and_computed_links_without_eq() {
        #[derive(Clone, Debug)]
        struct BackendValue(u32);

        let transfer: SemanticControl<u32> = ControlTransfer::call_target(
            ControlTarget::Indirect(3),
            DecodeTransitionIntent::ToMode(CpuMode(1)),
            Some((
                ControlTarget::Direct(0x1004),
                DecodeTransitionIntent::Preserve,
                SemanticFidelity::UNKNOWN,
            )),
            ControlLink::new(ControlLinkValue::Computed(4), LinkTiming::BeforeTransfer),
            ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();

        let mapped = transfer
            .try_map_values(
                &ResourceLimits::STANDARD,
                |value| Ok::<_, std::convert::Infallible>(BackendValue(value + 10)),
                |_| None,
            )
            .unwrap();
        let call = mapped.call().unwrap();
        assert_eq!(call.target().role(), ControlSuccessorRole::CallTarget);
        assert_eq!(
            call.target().schedule(),
            ControlSchedule::InstructionBoundary
        );
        assert_eq!(
            call.target().context(),
            &SuccessorDecodeContext::Next(DecodeTransitionIntent::ToMode(CpuMode(1)))
        );
        match call.target().destination() {
            ControlDestination::Target(ControlTarget::Indirect(value)) => {
                assert_eq!(value.0, 13);
            }
            other => panic!("unexpected mapped call target: {other:?}"),
        }
        match call.link().return_address() {
            ControlLinkValue::Computed(value) => assert_eq!(value.0, 14),
            other => panic!("unexpected mapped link value: {other:?}"),
        }
        assert_eq!(call.link().timing(), LinkTiming::BeforeTransfer);
        assert!(matches!(
            call.continuation().unwrap().target(),
            ControlTarget::Direct(0x1004)
        ));
    }

    #[test]
    fn composed_decoder_and_per_edge_transition_materialize_atomically() {
        let current = context(1);
        let decoder_transition = DecodeContextTransition {
            enabled_features: crate::DecodeFieldUpdate::Set(
                EnabledFeatures::try_from_iter(
                    [crate::DecodeFeature(1)],
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
            ),
            architecture_state: crate::DecodeFieldUpdate::Set(TestState(7)),
            ..DecodeContextTransition::default()
        };
        let (edge, next) = materialize_decode_edge(
            &current,
            &decoder_transition,
            DecodeTransitionIntent::ToMode(CpuMode(1)),
            Some(0x2000),
            None,
            &TEST_MANIFEST,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        assert_eq!(next.cpu_mode(), CpuMode(1));
        assert_eq!(next.decoder_mode(), DecoderModeId(11));
        assert_eq!(next.endianness(), Endian::Big);
        assert_eq!(next.architecture_state(), &TestState(7));
        assert_eq!(
            next.enabled_features().as_slice(),
            &[crate::DecodeFeature(1)]
        );
        assert_eq!(edge.from().cpu_mode(), CpuMode(0));
        assert_eq!(edge.to().cpu_mode(), CpuMode(1));

        assert!(materialize_decode_edge(
            &current,
            &decoder_transition,
            DecodeTransitionIntent::ToMode(CpuMode(99)),
            Some(0x2000),
            None,
            &TEST_MANIFEST,
            &ResourceLimits::STANDARD,
        )
        .is_err());
        assert_eq!(current.cpu_mode(), CpuMode(0));
        assert_eq!(current.architecture_state(), &TestState(1));
        assert_eq!(
            current.enabled_features().as_slice(),
            &[crate::DecodeFeature(0)]
        );
    }

    #[test]
    fn dynamic_and_address_bit_intents_cannot_enter_unresolved() {
        let current = context(0);
        assert_eq!(
            materialize_decode_edge(
                &current,
                &DecodeContextTransition::default(),
                DecodeTransitionIntent::Dynamic,
                Some(0x1000),
                None,
                &TEST_MANIFEST,
                &ResourceLimits::STANDARD,
            ),
            Err(ControlMaterializationError::UnresolvedDynamicContext)
        );
        assert_eq!(
            materialize_decode_edge(
                &current,
                &DecodeContextTransition::default(),
                DecodeTransitionIntent::TargetAddressBit {
                    bit: 0,
                    set: CpuMode(1),
                    clear: CpuMode(0),
                },
                None,
                None,
                &TEST_MANIFEST,
                &ResourceLimits::STANDARD,
            ),
            Err(ControlMaterializationError::AddressBitRequiresDirectTarget)
        );
    }

    #[test]
    fn trap_immediates_are_typed_and_adapter_width_checked() {
        let vector = TrapImmediate::try_new(
            TrapImmediateRole::Vector,
            3,
            8,
            TrapImmediateSource::Implicit,
        )
        .unwrap();
        vector.validate_adapter_width(8).unwrap();
        assert_eq!(
            vector.validate_adapter_width(16),
            Err(ControlValidationError::TrapImmediateWidthMismatch {
                role: TrapImmediateRole::Vector,
                expected: 16,
                actual: 8,
            })
        );
        assert!(TrapImmediate::try_new(
            TrapImmediateRole::ExceptionImmediate,
            0x1_0000,
            16,
            TrapImmediateSource::EncodedOperand(0),
        )
        .is_err());
    }

    #[test]
    fn validator_rejects_duplicate_ids_and_destination_context_mismatch() {
        let duplicate: SemanticControl<u32> = ControlTransfer {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Branch,
                successors: vec![
                    ControlSuccessor::new(
                        0,
                        ControlSuccessorRole::Taken,
                        ControlGuard::When(1),
                        ControlDestination::Target(ControlTarget::Direct(0x2000)),
                        SuccessorDecodeContext::Next(DecodeTransitionIntent::Preserve),
                        ControlSchedule::InstructionBoundary,
                        SemanticFidelity::UNKNOWN,
                    ),
                    ControlSuccessor::new(
                        0,
                        ControlSuccessorRole::NotTaken,
                        ControlGuard::Unless(1),
                        ControlDestination::Target(ControlTarget::Direct(0x1004)),
                        SuccessorDecodeContext::Next(DecodeTransitionIntent::Preserve),
                        ControlSchedule::InstructionBoundary,
                        SemanticFidelity::UNKNOWN,
                    ),
                ],
            }),
        };
        assert_eq!(
            duplicate.validate_with_widths(&ResourceLimits::STANDARD, |_| Some(1)),
            Err(ControlValidationError::DuplicateSuccessorId(
                ControlSuccessorId::new(0)
            ))
        );

        let mismatch: SemanticControl<u32> = ControlTransfer {
            inner: ControlTransferInner::Edges(ControlEdges {
                kind: ControlEdgeKind::Trap,
                successors: vec![ControlSuccessor::new(
                    0,
                    ControlSuccessorRole::Transfer,
                    ControlGuard::Always,
                    ControlDestination::Trap(ControlTrap::new(
                        FaultKind::software("test"),
                        TrapPayload::None,
                    )),
                    SuccessorDecodeContext::Next(DecodeTransitionIntent::Preserve),
                    ControlSchedule::InstructionBoundary,
                    SemanticFidelity::UNKNOWN,
                )],
            }),
        };
        assert_eq!(
            mismatch.validate_with_widths(&ResourceLimits::STANDARD, |_| None),
            Err(ControlValidationError::DestinationContextMismatch)
        );
    }

    #[test]
    fn legacy_adapter_eliminates_mode_target_duplication_and_missing_return_target() {
        let jump = ControlEffect::<u32>::Jump {
            target: Target::Direct {
                va: 0x2001,
                mode: ModeSwitch::AddressBit {
                    bit: 0,
                    set: CpuMode(1),
                    clear: CpuMode(0),
                },
            },
        }
        .into_unified(
            SemanticFidelity::UNKNOWN,
            None,
            &ResourceLimits::STANDARD,
            |_| None,
        )
        .unwrap();
        let successor = &jump.edges().unwrap().successors()[0];
        assert!(matches!(
            successor.destination(),
            ControlDestination::Target(ControlTarget::Direct(0x2001))
        ));
        assert!(matches!(
            successor.context(),
            SuccessorDecodeContext::Next(DecodeTransitionIntent::TargetAddressBit { bit: 0, .. })
        ));

        let ret = ControlEffect::<u32>::Return { target: None }
            .into_unified(
                SemanticFidelity::UNKNOWN,
                None,
                &ResourceLimits::STANDARD,
                |_| None,
            )
            .unwrap();
        assert!(matches!(
            ret.edges().unwrap().successors()[0].destination(),
            ControlDestination::Incomplete(UnresolvedControlTarget { .. })
        ));
        assert!(matches!(
            ret.edges().unwrap().successors()[0].context(),
            SuccessorDecodeContext::Unresolved
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn case_constant_deserialization_revalidates_canonical_bounds() {
        let value = ControlCaseConstant::try_new(128, &[1, 2], &ResourceLimits::STANDARD).unwrap();
        let json = serde_json::to_string(&value).unwrap();
        let decoded: ControlCaseConstant = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, value);
        assert!(serde_json::from_str::<ControlCaseConstant>(
            r#"{"bits":513,"limbs":[0,0,0,0,0,0,0,0,0]}"#,
        )
        .is_err());
        let hostile = format!(
            r#"{{"bits":512,"limbs":[{}]}}"#,
            std::iter::repeat_n("0", 10_000)
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(serde_json::from_str::<ControlCaseConstant>(&hostile).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn unified_record_has_a_serde_output_path() {
        let transfer: SemanticControl<u32> = ControlTransfer::jump(
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::Preserve,
            ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let json = serde_json::to_string(&transfer).unwrap();
        assert!(json.contains("Jump"));
        assert!(json.contains("Direct"));
    }
}
