//! # archsem-record
//!
//! An [`IrEmitter`] that records every semantic action as serializable data
//! instead of emitting a target IR. Because the *same* handlers drive both a real
//! IR and this recorder, the recorded [`SemanticAction`] stream includes the L3
//! procedural handlers that cannot be expressed as table entries. Call
//! [`ActionRecorder::finish`] with the handler's returned control effect to
//! produce a complete [`RecordedInstruction`]: every action has stable
//! instruction-local event identity and the control effect is exactly one final
//! ordered event.
//!
//! Feed the stream into a formal-verification tool, diff two architectures'
//! semantics for the same mnemonic, or transpile to another semantics format
//! (SLEIGH p-code, SAIL, ESIL).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use architectura_core::{
    AtomicOp, BinOp, ChoiceBindingError, ChoiceDomain, ChoiceId, ChoiceKey, ChoiceKind,
    ChoiceRequest, ChoiceScope, ChoiceSpec, CmpOp, ControlEffect, FaultClass, FaultKind,
    FaultTrigger, FenceRequest, FlagBehavior, FlagDemand, FpOp, GuardPolicy,
    ImplicitControlTransferStackEffect, IndexedRegisterBank, IrEmitter, MemoryAccessRequest,
    MemoryBindingRequirement, MemoryEventContract, MemoryEventKind, MemoryValidationError, OpKind,
    OpaqueBitWidth, OpaqueExecutionId, OpaqueIntrinsic, OpaqueValidationError, Pattern,
    ProgressModel, RecompilationDisposition, RegisterDesc, RegisterId, RegisterRole,
    RegisterWritePolicy, ResourceLimits, SemEntry, SemanticControl, SemanticFidelity, SemanticSite,
    SemanticSiteError, SemanticSiteRef, SemanticSiteRefinement, TransactionModel, TransferMask,
    TransferMaskUnit, UnOp,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Stable identity of an event within one finalized instruction record.
///
/// Identity is deliberately distinct from [`RecordedEvent::ordinal`]. A future
/// normalization pass may reorder events and update their ordinals while
/// retaining IDs used by dependency and provenance edges.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EventId(pub u64);

/// Stable index into [`RecordedInstruction::semantic_sites`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticSiteId(pub u32);

/// A reference to a value in the recorded stream.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ValueRef {
    /// A recorder-assigned SSA temporary.
    Temp(u32),
    /// A literal.
    Imm { value: u64, bits: u16 },
    /// A lossless arbitrary-width literal in little-endian 64-bit limbs.
    WideImm { limbs: Vec<u64>, bits: u16 },
    /// A read of an architectural register, including the exact access width.
    ///
    /// Register identity alone is insufficient on architectures with sliced
    /// views such as x86 `AL`/`EAX`/`RAX` or AArch64 `Wn`/`Xn`.  Keeping the
    /// complete descriptor makes a serialized value self-typed and replayable.
    Reg(RegisterDesc),
    /// A stable architectural choice produced by this semantic record.
    Choice(RecordedChoiceSpec),
}

/// Fully owned description of the values admitted at a recorded choice site.
///
/// The corresponding core type borrows static slices because it is embedded in
/// static semantic programs. Records instead own their limbs so they can be
/// deserialized without leaking or otherwise manufacturing `'static` storage.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RecordedChoiceDomain {
    /// Every bitvector of the requested width is permitted.
    Any,
    /// Bits set in `known_zero` must be zero and bits set in `known_one` must be one.
    Masked {
        known_zero: Vec<u64>,
        known_one: Vec<u64>,
    },
    /// Inclusive unsigned range in little-endian 64-bit limbs.
    UnsignedRange { min: Vec<u64>, max: Vec<u64> },
    /// A non-empty finite set of bitvectors in little-endian 64-bit limbs.
    Finite(Vec<RecordedChoiceAlternative>),
}

impl From<ChoiceDomain> for RecordedChoiceDomain {
    fn from(domain: ChoiceDomain) -> Self {
        match domain {
            ChoiceDomain::Any => Self::Any,
            ChoiceDomain::Masked {
                known_zero,
                known_one,
            } => Self::Masked {
                known_zero: known_zero.to_vec(),
                known_one: known_one.to_vec(),
            },
            ChoiceDomain::UnsignedRange { min, max } => Self::UnsignedRange {
                min: min.to_vec(),
                max: max.to_vec(),
            },
            ChoiceDomain::Finite(alternatives) => Self::Finite(
                alternatives
                    .iter()
                    .map(|alternative| RecordedChoiceAlternative {
                        limbs: alternative.limbs.to_vec(),
                    })
                    .collect(),
            ),
            _ => unreachable!("archsem-record must be updated for new core choice domains"),
        }
    }
}

/// One owned constant in a recorded finite choice domain.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedChoiceAlternative {
    /// Canonical little-endian 64-bit limbs; omitted high limbs are zero.
    pub limbs: Vec<u64>,
}

/// Fully owned architectural-choice request retained in a semantic record.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedChoiceRequest {
    pub bits: u16,
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub domain: RecordedChoiceDomain,
}

impl From<ChoiceRequest> for RecordedChoiceRequest {
    fn from(request: ChoiceRequest) -> Self {
        Self {
            bits: request.bits,
            kind: request.kind,
            scope: request.scope,
            correlation: request.correlation,
            domain: request.domain.into(),
        }
    }
}

/// A recorded architectural choice with its stable produced-value identity.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedChoiceSpec {
    pub id: ChoiceId,
    pub request: RecordedChoiceRequest,
}

impl From<ChoiceSpec> for RecordedChoiceSpec {
    fn from(spec: ChoiceSpec) -> Self {
        Self {
            id: spec.id,
            request: spec.request.into(),
        }
    }
}

/// Fully serializable fault metadata for a recorded action.
///
/// Built-in semantics borrow their static fault name without allocating. A
/// deserialized action owns its name, avoiding the impossible requirement that
/// input text live for the remainder of the process.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedFaultKind {
    pub name: Cow<'static, str>,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

impl From<FaultKind> for RecordedFaultKind {
    fn from(kind: FaultKind) -> Self {
        Self {
            name: Cow::Borrowed(kind.name),
            trigger: kind.trigger,
            class: kind.class,
        }
    }
}

impl RecordedFaultKind {
    /// Compare this owned/borrowed record with Architectura's static core type.
    pub fn matches(&self, kind: FaultKind) -> bool {
        self.name == kind.name && self.trigger == kind.trigger && self.class == kind.class
    }
}

/// One recorded semantic action. Every value-producing action names its `dst`
/// temporary; side effects have none.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SemanticAction {
    /// One explicitly declared fresh, unconstrained SSA value.
    ///
    /// This is the wire form of [`IrEmitter::temp`].  Recording the declaration
    /// is necessary for a checked artifact to distinguish a legitimate external
    /// boundary value from a use of an undefined temporary.
    Temp {
        dst: u32,
        bits: u16,
    },
    /// One architectural choice observation. The returned [`ValueRef::Choice`]
    /// carries the same specification, while this action gives the observation
    /// a stable position in the instruction-local event trace.
    Choice {
        spec: RecordedChoiceSpec,
    },
    Transaction {
        model: TransactionModel,
    },
    Progress {
        model: ProgressModel,
    },
    Commit,
    BinOp {
        dst: u32,
        op: BinOp,
        a: ValueRef,
        b: ValueRef,
        bits: u16,
    },
    UnOp {
        dst: u32,
        op: UnOp,
        a: ValueRef,
        bits: u16,
    },
    Compare {
        dst: u32,
        op: CmpOp,
        a: ValueRef,
        b: ValueRef,
    },
    Convert {
        dst: u32,
        kind: ConvertKind,
        a: ValueRef,
        to_bits: u16,
    },
    Load {
        dst: u32,
        addr: ValueRef,
        request: MemoryAccessRequest,
    },
    LoadCond {
        dst: u32,
        addr: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    },
    LoadTry {
        dst: u32,
        fault: u32,
        addr: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    },
    Store {
        addr: ValueRef,
        value: ValueRef,
        request: MemoryAccessRequest,
    },
    /// A predicated store: `value` reaches `addr` only when `cond` is set (masked
    /// vector stores / `VPSCATTER`); a false predicate writes nothing.
    StoreCond {
        addr: ValueRef,
        value: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    },
    /// A write-permission probe: faults exactly as a store of
    /// `request.data_width_bits` at `addr` would, but transfers no data and
    /// changes no memory. With `cond` it is performed only when set.
    ProbeWrite {
        addr: ValueRef,
        cond: Option<ValueRef>,
        request: MemoryAccessRequest,
    },
    WriteReg {
        reg: RegisterDesc,
        value: ValueRef,
        policy: RegisterWritePolicy,
    },
    /// The false side performs no register write or parent-policy update.
    WriteRegCond {
        reg: RegisterDesc,
        value: ValueRef,
        cond: ValueRef,
        policy: RegisterWritePolicy,
    },
    /// Typed identity and selector dependency for a subsequently expanded
    /// indexed-bank gather.
    IndexedRegisterRead {
        bank: IndexedRegisterBank,
        index: ValueRef,
    },
    /// Typed identity, selector dependency, and data dependency for a
    /// subsequently expanded indexed-bank scatter.
    IndexedRegisterWrite {
        bank: IndexedRegisterBank,
        index: ValueRef,
        value: ValueRef,
    },
    Select {
        dst: u32,
        cond: ValueRef,
        if_true: ValueRef,
        if_false: ValueRef,
    },
    FpBinOp {
        dst: u32,
        op: FpOp,
        a: ValueRef,
        b: ValueRef,
        bits: u16,
    },
    AtomicRmw {
        dst: u32,
        op: AtomicOp,
        addr: ValueRef,
        value: ValueRef,
        event: MemoryEventContract<ValueRef>,
    },
    AtomicCmpxchg {
        old: u32,
        ok: u32,
        addr: ValueRef,
        expected: ValueRef,
        desired: ValueRef,
        event: MemoryEventContract<ValueRef>,
    },
    Fence {
        request: FenceRequest,
    },
    ClearReservation {
        reservation: architectura_core::ReservationId,
    },
    Intrinsic {
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
        dst: Option<u32>,
        args: Vec<ValueRef>,
    },
    /// A multi-output opaque op — one execution, several results (`CPUID`).
    IntrinsicMulti {
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
        dsts: Vec<u32>,
        args: Vec<ValueRef>,
    },
    Fault {
        kind: RecordedFaultKind,
    },
    /// A guarded fault: raise `kind` iff `cond` is set (`DIV` #DE, `BOUND`).
    TrapIf {
        cond: ValueRef,
        kind: RecordedFaultKind,
    },
    /// A guarded fault that delivers an architectural error code (x86
    /// `#GP(selector)`): raise `kind` with `error_code` iff `cond` is set.
    TrapIfWithErrorCode {
        cond: ValueRef,
        kind: RecordedFaultKind,
        error_code: ValueRef,
    },
    /// An explicit modeled-domain requirement: execution continues iff `pred`
    /// is set; otherwise it stops as outside the modeled domain, naming
    /// `reason`. Not an architectural fault.
    Require {
        pred: ValueRef,
        reason: Cow<'static, str>,
    },
    /// Constant byte-table lookup `dst = table[idx]` (an S-box); the IR lowers it
    /// to a `Cmp`/`Select` tree or a constant-table load, never an opaque call.
    Lut {
        dst: u32,
        idx: ValueRef,
        table: Vec<u8>,
        bits: u16,
    },
    /// Load-linked (`LDXR`/`LR`/`lwarx`).
    LoadExcl {
        dst: u32,
        addr: ValueRef,
        event: MemoryEventContract<ValueRef>,
    },
    /// Store-conditional (`STXR`/`SC`/`stwcx.`); `dst` is the 1-bit success.
    StoreExcl {
        dst: u32,
        addr: ValueRef,
        value: ValueRef,
        event: MemoryEventContract<ValueRef>,
    },
}

impl SemanticAction {
    pub fn intrinsic_descriptor(&self) -> Option<&OpaqueIntrinsic> {
        match self {
            Self::Intrinsic { descriptor, .. } | Self::IntrinsicMulti { descriptor, .. } => {
                Some(descriptor)
            }
            _ => None,
        }
    }

    pub fn intrinsic_execution(&self) -> Option<OpaqueExecutionId> {
        match self {
            Self::Intrinsic { execution, .. } | Self::IntrinsicMulti { execution, .. } => {
                Some(*execution)
            }
            _ => None,
        }
    }

    pub fn intrinsic_name(&self) -> Option<&str> {
        self.intrinsic_descriptor()
            .map(|descriptor| descriptor.identity.name.as_str())
    }

    pub fn intrinsic_output_bits(&self) -> Option<Vec<u16>> {
        self.intrinsic_descriptor().map(|descriptor| {
            descriptor
                .outputs
                .iter()
                .map(|output| output.bits)
                .collect()
        })
    }

    pub fn intrinsic_clobbers(&self) -> Option<Vec<RegisterId>> {
        self.intrinsic_descriptor()
            .map(|descriptor| descriptor.explicit_register_clobbers().collect())
    }
}

/// A serializable control-transfer destination.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RecordedTarget {
    NextInstruction,
    Direct(u64),
    Indirect(ValueRef),
}

impl TryFrom<architectura_core::ControlTarget<ValueRef>> for RecordedTarget {
    type Error = RecordBuildError;

    fn try_from(target: architectura_core::ControlTarget<ValueRef>) -> Result<Self, Self::Error> {
        match target {
            architectura_core::ControlTarget::NextInstruction => Ok(Self::NextInstruction),
            architectura_core::ControlTarget::Direct(address) => Ok(Self::Direct(address)),
            architectura_core::ControlTarget::Indirect(value) => Ok(Self::Indirect(value)),
            _ => Err(RecordBuildError::UnsupportedTarget),
        }
    }
}

/// Structural identity retained for a repeat body referenced by a terminal.
///
/// Static [`architectura_core::SemProgram`] references cannot be put directly on a
/// portable wire. This summary is enough to identify shape mismatches while
/// the program itself remains part of the separately versioned semantics
/// bundle. A content fingerprint can be added here without changing event
/// identity or ordering.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedProgramSummary {
    pub n_slots: u16,
    pub op_count: u64,
}

impl From<&architectura_core::SemProgram> for RecordedProgramSummary {
    fn from(program: &architectura_core::SemProgram) -> Self {
        Self {
            n_slots: program.n_slots,
            op_count: program.ops.len() as u64,
        }
    }
}

/// Owned copy of the dispatch parameters required to instantiate a repeat
/// body/latch pair.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedSemEntry {
    pub mnemonic: String,
    pub pattern: Pattern,
    pub op: OpKind,
    pub flags: FlagBehavior,
    pub atomic: bool,
    pub carry_in: bool,
    pub narrow_bits: u16,
    pub clobbers: Vec<RegisterId>,
    pub fidelity: architectura_core::SemanticFidelity,
    #[cfg_attr(feature = "serde", serde(default))]
    pub recompilation: RecompilationDisposition,
    pub program: Option<RecordedProgramSummary>,
}

impl From<SemEntry> for RecordedSemEntry {
    fn from(entry: SemEntry) -> Self {
        Self {
            mnemonic: entry.mnemonic.to_owned(),
            pattern: entry.pattern,
            op: entry.op,
            flags: entry.flags,
            atomic: entry.atomic,
            carry_in: entry.carry_in,
            narrow_bits: entry.narrow_bits,
            clobbers: entry.clobbers.to_vec(),
            fidelity: entry.fidelity,
            recompilation: entry.recompilation,
            program: entry.program.map(RecordedProgramSummary::from),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RecordedControlGuard {
    Always,
    When(ValueRef),
    Unless(ValueRef),
    SelectorEquals {
        selector: ValueRef,
        value: architectura_core::ControlCaseConstant,
    },
    SelectorDefault {
        selector: ValueRef,
    },
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedTrap {
    pub kind: RecordedFaultKind,
    pub payload: architectura_core::TrapPayload,
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RecordedControlDestination {
    Target(RecordedTarget),
    Trap(RecordedTrap),
    Stop(architectura_core::ControlStopReason),
    Incomplete(architectura_core::UnresolvedControlReason),
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RecordedSuccessorContext {
    Next(architectura_core::DecodeTransitionIntent),
    Terminal,
    Unresolved,
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedSuccessor {
    pub id: architectura_core::ControlSuccessorId,
    pub role: architectura_core::ControlSuccessorRole,
    pub guard: RecordedControlGuard,
    pub destination: RecordedControlDestination,
    pub context: RecordedSuccessorContext,
    pub schedule: architectura_core::ControlSchedule,
    pub fidelity: SemanticFidelity,
}

/// Bounded successor sequence. The custom visitor rejects the first element
/// outside the standard trust-boundary policy before growing further.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct RecordedSuccessors(Vec<RecordedSuccessor>);

impl RecordedSuccessors {
    pub fn try_new(
        successors: Vec<RecordedSuccessor>,
        limits: &ResourceLimits,
    ) -> Result<Self, architectura_core::LimitExceeded> {
        limits.check(
            architectura_core::ResourceKind::CfgEdges,
            u64::try_from(successors.len()).unwrap_or(u64::MAX),
        )?;
        Ok(Self(successors))
    }

    pub fn as_slice(&self) -> &[RecordedSuccessor] {
        &self.0
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for RecordedSuccessors {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct SuccessorsVisitor;

        impl<'de> serde::de::Visitor<'de> for SuccessorsVisitor {
            type Value = RecordedSuccessors;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a bounded sequence of control successors")
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let limit = ResourceLimits::STANDARD.cfg_edges;
                let mut successors = Vec::new();
                while let Some(successor) = sequence.next_element()? {
                    let actual = u64::try_from(successors.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1);
                    if actual > limit {
                        return Err(serde::de::Error::custom(
                            architectura_core::LimitExceeded::new(
                                architectura_core::ResourceKind::CfgEdges,
                                limit,
                                actual,
                            ),
                        ));
                    }
                    successors.push(successor);
                }
                Ok(RecordedSuccessors(successors))
            }
        }

        deserializer.deserialize_seq(SuccessorsVisitor)
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RecordedLinkValue {
    NextInstruction,
    Direct(u64),
    Computed(ValueRef),
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedLink {
    pub return_address: RecordedLinkValue,
    pub timing: architectura_core::LinkTiming,
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedContinuation {
    pub id: architectura_core::ControlSuccessorId,
    pub target: RecordedTarget,
    pub context: architectura_core::DecodeTransitionIntent,
    pub fidelity: SemanticFidelity,
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedRepeatBody {
    pub body: RecordedProgramSummary,
    pub latch: RecordedProgramSummary,
    pub entry: RecordedSemEntry,
    pub parent_site: Option<SemanticSite>,
}

/// Owned unified terminal control record for a finalized instruction.
#[derive(Clone, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum RecordedControlEffect {
    Edges {
        kind: architectura_core::ControlEdgeKind,
        successors: RecordedSuccessors,
    },
    Call {
        target: RecordedSuccessor,
        continuation: Option<RecordedContinuation>,
        link: RecordedLink,
    },
    Repeat {
        condition: ValueRef,
        body: RecordedRepeatBody,
        exit: RecordedSuccessor,
        fidelity: SemanticFidelity,
    },
    LoopLatch {
        condition: ValueRef,
    },
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for RecordedControlEffect {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Keep this mirror private: it preserves the existing external-tagged
        // wire while ensuring the public owned terminal can only be produced
        // after the same validation used by a complete instruction record.
        #[derive(Deserialize)]
        enum Wire {
            Edges {
                kind: architectura_core::ControlEdgeKind,
                successors: RecordedSuccessors,
            },
            Call {
                target: RecordedSuccessor,
                continuation: Option<RecordedContinuation>,
                link: RecordedLink,
            },
            Repeat {
                condition: ValueRef,
                body: RecordedRepeatBody,
                exit: RecordedSuccessor,
                fidelity: SemanticFidelity,
            },
            LoopLatch {
                condition: ValueRef,
            },
        }

        let control = match Wire::deserialize(deserializer)? {
            Wire::Edges { kind, successors } => Self::Edges { kind, successors },
            Wire::Call {
                target,
                continuation,
                link,
            } => Self::Call {
                target,
                continuation,
                link,
            },
            Wire::Repeat {
                condition,
                body,
                exit,
                fidelity,
            } => Self::Repeat {
                condition,
                body,
                exit,
                fidelity,
            },
            Wire::LoopLatch { condition } => Self::LoopLatch { condition },
        };
        control.validate().map_err(serde::de::Error::custom)?;
        Ok(control)
    }
}

/// Validation failure for an owned terminal-control record. The core control
/// error remains intact so consumers can handle the same structural and width
/// failures whether control is live or deserialized; the extra site variant is
/// needed because a recorded repeat owns its provenance parent.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RecordedControlValidationError {
    Control(architectura_core::ControlValidationError),
    /// Serialized successor identities are canonical, dense instruction-local
    /// indices. Keeping this invariant at the owned-record boundary prevents
    /// hostile wires from manufacturing aliases that no core constructor can
    /// produce.
    UnexpectedSuccessorId {
        expected: architectura_core::ControlSuccessorId,
        actual: architectura_core::ControlSuccessorId,
    },
    EmptyFaultIdentity,
    InvalidRepeatParentSite(SemanticSiteError),
}

impl From<architectura_core::ControlValidationError> for RecordedControlValidationError {
    fn from(error: architectura_core::ControlValidationError) -> Self {
        Self::Control(error)
    }
}

impl From<architectura_core::LimitExceeded> for RecordedControlValidationError {
    fn from(error: architectura_core::LimitExceeded) -> Self {
        Self::Control(error.into())
    }
}

impl From<architectura_core::FidelityValidationError> for RecordedControlValidationError {
    fn from(error: architectura_core::FidelityValidationError) -> Self {
        Self::Control(error.into())
    }
}

impl fmt::Display for RecordedControlValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Control(error) => write!(formatter, "invalid unified control: {error}"),
            Self::UnexpectedSuccessorId { expected, actual } => write!(
                formatter,
                "invalid unified control successor identity: expected {expected:?}, got {actual:?}"
            ),
            Self::EmptyFaultIdentity => formatter.write_str("trap fault identity is empty"),
            Self::InvalidRepeatParentSite(error) => {
                write!(formatter, "invalid repeat parent site: {error}")
            }
        }
    }
}

impl std::error::Error for RecordedControlValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Control(error) => Some(error),
            Self::InvalidRepeatParentSite(error) => Some(error),
            Self::UnexpectedSuccessorId { .. } | Self::EmptyFaultIdentity => None,
        }
    }
}

impl RecordedControlEffect {
    pub fn validate(&self) -> Result<(), RecordedControlValidationError> {
        self.validate_with_limits(&ResourceLimits::STANDARD)
    }

    pub fn validate_with_limits(
        &self,
        limits: &ResourceLimits,
    ) -> Result<(), RecordedControlValidationError> {
        match self {
            Self::Edges { kind, successors } => {
                validate_recorded_edges(*kind, successors.as_slice(), limits)
            }
            Self::Call {
                target,
                continuation,
                link,
            } => validate_recorded_call(target, continuation.as_ref(), link, limits),
            Self::Repeat {
                condition,
                body,
                exit,
                fidelity,
            } => {
                validate_recorded_predicate(condition)?;
                fidelity.validate()?;
                validate_recorded_successor(exit, limits)?;
                require_recorded_successor_id(exit.id, 1)?;
                if exit.role != architectura_core::ControlSuccessorRole::RepeatExit
                    || !matches!(exit.guard, RecordedControlGuard::Always)
                    || !matches!(exit.destination, RecordedControlDestination::Target(_))
                    || !matches!(exit.context, RecordedSuccessorContext::Next(_))
                {
                    return Err(
                        architectura_core::ControlValidationError::InvalidSuccessorShape.into(),
                    );
                }
                limits.check(architectura_core::ResourceKind::CfgEdges, 1)?;
                validate_recorded_program_summary(body.body, limits)?;
                validate_recorded_program_summary(body.latch, limits)?;
                validate_recorded_entry(&body.entry, limits)?;
                if let Some(parent_site) = &body.parent_site {
                    parent_site
                        .validate_with_limits(limits)
                        .map_err(RecordedControlValidationError::InvalidRepeatParentSite)?;
                }
                Ok(())
            }
            Self::LoopLatch { condition } => validate_recorded_predicate(condition),
        }
    }
}

fn validate_recorded_edges(
    kind: architectura_core::ControlEdgeKind,
    successors: &[RecordedSuccessor],
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    if successors.is_empty() {
        return Err(architectura_core::ControlValidationError::EmptySuccessors.into());
    }
    limits.check(
        architectura_core::ResourceKind::CfgEdges,
        u64::try_from(successors.len()).unwrap_or(u64::MAX),
    )?;
    let maximum = match kind {
        architectura_core::ControlEdgeKind::Switch => None,
        architectura_core::ControlEdgeKind::Branch
        | architectura_core::ControlEdgeKind::ConditionalTrap => Some(2),
        _ => Some(1),
    };
    if maximum.is_some_and(|maximum| successors.len() > maximum) {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    }
    for (index, successor) in successors.iter().enumerate() {
        validate_recorded_successor(successor, limits)?;
        if !matches!(kind, architectura_core::ControlEdgeKind::Switch) {
            for prior in &successors[..index] {
                if prior.id == successor.id {
                    return Err(
                        architectura_core::ControlValidationError::DuplicateSuccessorId(
                            successor.id,
                        )
                        .into(),
                    );
                }
                if prior.role == successor.role {
                    return Err(
                        architectura_core::ControlValidationError::DuplicateSuccessorRole(
                            successor.role,
                        )
                        .into(),
                    );
                }
                if prior.guard == successor.guard
                    && prior.destination == successor.destination
                    && prior.context != successor.context
                {
                    return Err(
                        architectura_core::ControlValidationError::ConflictingTargetContext.into(),
                    );
                }
            }
        }
        let expected = u32::try_from(index)
            .map_err(|_| architectura_core::ControlValidationError::TooManySuccessors)?;
        require_recorded_successor_id(successor.id, expected)?;
    }

    use architectura_core::{ControlEdgeKind, ControlSuccessorRole};
    match kind {
        ControlEdgeKind::Fallthrough => validate_recorded_single(
            successors,
            ControlSuccessorRole::Fallthrough,
            RecordedDestinationClass::Target,
        ),
        ControlEdgeKind::Jump => validate_recorded_single(
            successors,
            ControlSuccessorRole::Transfer,
            RecordedDestinationClass::TargetOrIncomplete,
        ),
        ControlEdgeKind::Return => validate_recorded_single(
            successors,
            ControlSuccessorRole::ReturnTarget,
            RecordedDestinationClass::TargetOrIncomplete,
        ),
        ControlEdgeKind::Trap => validate_recorded_single(
            successors,
            ControlSuccessorRole::Transfer,
            RecordedDestinationClass::Trap,
        ),
        ControlEdgeKind::Stop => validate_recorded_single(
            successors,
            ControlSuccessorRole::Transfer,
            RecordedDestinationClass::Stop,
        ),
        ControlEdgeKind::Branch => validate_recorded_complementary_pair(
            successors,
            ControlSuccessorRole::Taken,
            RecordedDestinationClass::TargetOrIncomplete,
            ControlSuccessorRole::NotTaken,
            RecordedDestinationClass::TargetOrIncomplete,
        ),
        ControlEdgeKind::ConditionalTrap => validate_recorded_complementary_pair(
            successors,
            ControlSuccessorRole::Taken,
            RecordedDestinationClass::Trap,
            ControlSuccessorRole::NotTaken,
            RecordedDestinationClass::TargetOrIncomplete,
        ),
        ControlEdgeKind::Switch => validate_recorded_switch(successors, limits),
    }
}

fn validate_recorded_successor(
    successor: &RecordedSuccessor,
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    successor.fidelity.validate()?;
    match (&successor.destination, &successor.context) {
        (RecordedControlDestination::Target(_), RecordedSuccessorContext::Next(_))
        | (RecordedControlDestination::Trap(_), RecordedSuccessorContext::Terminal)
        | (RecordedControlDestination::Stop(_), RecordedSuccessorContext::Terminal)
        | (RecordedControlDestination::Incomplete(_), RecordedSuccessorContext::Unresolved) => {}
        _ => {
            return Err(
                architectura_core::ControlValidationError::DestinationContextMismatch.into(),
            )
        }
    }
    if let RecordedControlDestination::Trap(trap) = &successor.destination {
        if trap.kind.name.is_empty() {
            return Err(RecordedControlValidationError::EmptyFaultIdentity);
        }
        limits.check(
            architectura_core::ResourceKind::StringBytes,
            u64::try_from(trap.kind.name.len()).unwrap_or(u64::MAX),
        )?;
    }
    match &successor.guard {
        RecordedControlGuard::Always => Ok(()),
        RecordedControlGuard::When(value) | RecordedControlGuard::Unless(value) => {
            validate_recorded_predicate(value)
        }
        RecordedControlGuard::SelectorEquals { selector, value } => {
            if let Some(actual) = value_ref_width(selector)
                && actual != value.bits()
            {
                return Err(
                    architectura_core::ControlValidationError::SelectorCaseWidthMismatch {
                        selector: actual,
                        case: value.bits(),
                    }
                    .into(),
                );
            }
            Ok(())
        }
        RecordedControlGuard::SelectorDefault { .. } => Ok(()),
    }
}

fn require_recorded_successor_id(
    actual: architectura_core::ControlSuccessorId,
    expected: u32,
) -> Result<(), RecordedControlValidationError> {
    let expected = architectura_core::ControlSuccessorId::new(expected);
    if actual == expected {
        Ok(())
    } else {
        Err(RecordedControlValidationError::UnexpectedSuccessorId { expected, actual })
    }
}

fn validate_recorded_predicate(value: &ValueRef) -> Result<(), RecordedControlValidationError> {
    if let Some(actual) = value_ref_width(value)
        && actual != 1
    {
        return Err(architectura_core::ControlValidationError::PredicateWidth { actual }.into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum RecordedDestinationClass {
    Target,
    TargetOrIncomplete,
    Trap,
    Stop,
}

fn recorded_destination_matches(
    destination: &RecordedControlDestination,
    class: RecordedDestinationClass,
) -> bool {
    match class {
        RecordedDestinationClass::Target => {
            matches!(destination, RecordedControlDestination::Target(_))
        }
        RecordedDestinationClass::TargetOrIncomplete => matches!(
            destination,
            RecordedControlDestination::Target(_) | RecordedControlDestination::Incomplete(_)
        ),
        RecordedDestinationClass::Trap => {
            matches!(destination, RecordedControlDestination::Trap(_))
        }
        RecordedDestinationClass::Stop => {
            matches!(destination, RecordedControlDestination::Stop(_))
        }
    }
}

fn validate_recorded_single(
    successors: &[RecordedSuccessor],
    role: architectura_core::ControlSuccessorRole,
    destination: RecordedDestinationClass,
) -> Result<(), RecordedControlValidationError> {
    let [successor] = successors else {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    };
    if successor.role != role
        || !matches!(successor.guard, RecordedControlGuard::Always)
        || !recorded_destination_matches(&successor.destination, destination)
    {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    }
    Ok(())
}

fn validate_recorded_complementary_pair(
    successors: &[RecordedSuccessor],
    first_role: architectura_core::ControlSuccessorRole,
    first_destination: RecordedDestinationClass,
    second_role: architectura_core::ControlSuccessorRole,
    second_destination: RecordedDestinationClass,
) -> Result<(), RecordedControlValidationError> {
    let [first, second] = successors else {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    };
    let complementary = matches!(
        (&first.guard, &second.guard),
        (RecordedControlGuard::When(left), RecordedControlGuard::Unless(right)) if left == right
    );
    if first.role != first_role
        || second.role != second_role
        || !recorded_destination_matches(&first.destination, first_destination)
        || !recorded_destination_matches(&second.destination, second_destination)
        || !complementary
        || !recorded_delay_schedules_compatible(first.schedule, second.schedule)
    {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    }
    Ok(())
}

fn recorded_delay_schedules_compatible(
    left: architectura_core::ControlSchedule,
    right: architectura_core::ControlSchedule,
) -> bool {
    match (left, right) {
        (
            architectura_core::ControlSchedule::InstructionBoundary,
            architectura_core::ControlSchedule::InstructionBoundary,
        ) => true,
        (
            architectura_core::ControlSchedule::AfterDelaySlots {
                count: left_count,
                disposition: left_disposition,
                commits: left_commits,
            },
            architectura_core::ControlSchedule::AfterDelaySlots {
                count: right_count,
                disposition: right_disposition,
                commits: right_commits,
            },
        ) => {
            left_count == right_count
                && left_commits == right_commits
                && !matches!(
                    (left_disposition, right_disposition),
                    (
                        architectura_core::DelaySlotDisposition::Annul,
                        architectura_core::DelaySlotDisposition::Annul
                    )
                )
        }
        _ => false,
    }
}

fn validate_recorded_switch(
    successors: &[RecordedSuccessor],
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    if successors.len() < 2 {
        return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
    }
    limits.check(
        architectura_core::ResourceKind::PermutationElements,
        u64::try_from(successors.len() - 1).unwrap_or(u64::MAX),
    )?;
    let mut selector = None;
    let mut cases = HashSet::with_capacity(successors.len() - 1);
    for (index, successor) in successors.iter().enumerate() {
        if !matches!(successor.destination, RecordedControlDestination::Target(_)) {
            return Err(architectura_core::ControlValidationError::InvalidSuccessorShape.into());
        }
        if index + 1 == successors.len() {
            let RecordedControlGuard::SelectorDefault {
                selector: default_selector,
            } = &successor.guard
            else {
                return Err(
                    architectura_core::ControlValidationError::InvalidSuccessorShape.into(),
                );
            };
            if successor.role != architectura_core::ControlSuccessorRole::Default
                || selector.is_some_and(|value| value != default_selector)
            {
                return Err(
                    architectura_core::ControlValidationError::InvalidSuccessorShape.into(),
                );
            }
        } else {
            let RecordedControlGuard::SelectorEquals {
                selector: case_selector,
                value,
            } = &successor.guard
            else {
                return Err(
                    architectura_core::ControlValidationError::InvalidSuccessorShape.into(),
                );
            };
            let case_index = u32::try_from(index)
                .map_err(|_| architectura_core::ControlValidationError::TooManySuccessors)?;
            if successor.role != architectura_core::ControlSuccessorRole::Case(case_index)
                || selector.is_some_and(|current| current != case_selector)
            {
                return Err(
                    architectura_core::ControlValidationError::InvalidSuccessorShape.into(),
                );
            }
            if !cases.insert(value) {
                return Err(
                    architectura_core::ControlValidationError::DuplicateCaseConstant.into(),
                );
            }
            selector = Some(case_selector);
        }
    }
    Ok(())
}

fn validate_recorded_call(
    target: &RecordedSuccessor,
    continuation: Option<&RecordedContinuation>,
    link: &RecordedLink,
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    limits.check(
        architectura_core::ResourceKind::CfgEdges,
        if continuation.is_some() { 2 } else { 1 },
    )?;
    validate_recorded_successor(target, limits)?;
    require_recorded_successor_id(target.id, 0)?;
    if target.role != architectura_core::ControlSuccessorRole::CallTarget
        || !matches!(target.guard, RecordedControlGuard::Always)
        || !matches!(target.destination, RecordedControlDestination::Target(_))
        || !matches!(target.context, RecordedSuccessorContext::Next(_))
    {
        return Err(architectura_core::ControlValidationError::InvalidCallTarget.into());
    }
    let delayed = target.schedule.delay_slots() != 0;
    if (delayed && link.timing == architectura_core::LinkTiming::BeforeTransfer)
        || (!delayed && link.timing != architectura_core::LinkTiming::BeforeTransfer)
    {
        return Err(architectura_core::ControlValidationError::InvalidLinkTiming.into());
    }
    if let Some(continuation) = continuation {
        if continuation.id == target.id {
            return Err(
                architectura_core::ControlValidationError::DuplicateSuccessorId(continuation.id)
                    .into(),
            );
        }
        require_recorded_successor_id(continuation.id, 1)?;
        continuation.fidelity.validate()?;
    }
    Ok(())
}

fn validate_recorded_program_summary(
    program: RecordedProgramSummary,
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    limits.check(
        architectura_core::ResourceKind::ValueSlots,
        u64::from(program.n_slots),
    )?;
    limits.check(
        architectura_core::ResourceKind::ProgramOps,
        program.op_count,
    )?;
    Ok(())
}

fn validate_recorded_entry(
    entry: &RecordedSemEntry,
    limits: &ResourceLimits,
) -> Result<(), RecordedControlValidationError> {
    limits.check(
        architectura_core::ResourceKind::StringBytes,
        u64::try_from(entry.mnemonic.len()).unwrap_or(u64::MAX),
    )?;
    limits.check(
        architectura_core::ResourceKind::RegisterListEntries,
        u64::try_from(entry.clobbers.len()).unwrap_or(u64::MAX),
    )?;
    entry.fidelity.validate()?;
    if let Some(program) = entry.program {
        validate_recorded_program_summary(program, limits)?;
    }
    Ok(())
}

impl TryFrom<SemanticControl<ValueRef>> for RecordedControlEffect {
    type Error = RecordBuildError;

    fn try_from(control: SemanticControl<ValueRef>) -> Result<Self, Self::Error> {
        match control.inner() {
            architectura_core::ControlTransferInner::Edges(edges) => Ok(Self::Edges {
                kind: edges.kind(),
                successors: RecordedSuccessors::try_new(
                    edges
                        .successors()
                        .iter()
                        .map(record_successor)
                        .collect::<Result<Vec<_>, _>>()?,
                    &ResourceLimits::STANDARD,
                )
                .map_err(RecordBuildError::LimitExceeded)?,
            }),
            architectura_core::ControlTransferInner::Call(call) => Ok(Self::Call {
                target: record_successor(call.target())?,
                continuation: call
                    .continuation()
                    .map(|continuation| {
                        Ok(RecordedContinuation {
                            id: continuation.id(),
                            target: continuation.target().clone().try_into()?,
                            context: *continuation.context(),
                            fidelity: continuation.fidelity(),
                        })
                    })
                    .transpose()?,
                link: RecordedLink {
                    return_address: match call.link().return_address() {
                        architectura_core::ControlLinkValue::NextInstruction => {
                            RecordedLinkValue::NextInstruction
                        }
                        architectura_core::ControlLinkValue::Direct(address) => {
                            RecordedLinkValue::Direct(*address)
                        }
                        architectura_core::ControlLinkValue::Computed(value) => {
                            RecordedLinkValue::Computed(value.clone())
                        }
                    },
                    timing: call.link().timing(),
                },
            }),
            architectura_core::ControlTransferInner::Repeat(repeat) => Ok(Self::Repeat {
                condition: repeat.condition().clone(),
                body: RecordedRepeatBody {
                    body: repeat.body().body.into(),
                    latch: repeat.body().latch.into(),
                    entry: repeat.body().entry.into(),
                    parent_site: repeat.body().parent_site.clone(),
                },
                exit: record_successor(repeat.exit())?,
                fidelity: repeat.fidelity(),
            }),
            architectura_core::ControlTransferInner::LoopLatch(latch) => Ok(Self::LoopLatch {
                condition: latch.condition().clone(),
            }),
        }
    }
}

impl TryFrom<ControlEffect<ValueRef>> for RecordedControlEffect {
    type Error = RecordBuildError;

    fn try_from(effect: ControlEffect<ValueRef>) -> Result<Self, Self::Error> {
        let control = effect
            .into_unified(
                SemanticFidelity::UNKNOWN,
                None,
                &ResourceLimits::STANDARD,
                value_ref_width,
            )
            .map_err(RecordBuildError::InvalidControl)?;
        control.try_into()
    }
}

fn record_successor(
    successor: &architectura_core::ControlSuccessor<
        ValueRef,
        architectura_core::ControlTarget<ValueRef>,
        architectura_core::DecodeTransitionIntent,
    >,
) -> Result<RecordedSuccessor, RecordBuildError> {
    let guard = match successor.guard() {
        architectura_core::ControlGuard::Always => RecordedControlGuard::Always,
        architectura_core::ControlGuard::When(value) => RecordedControlGuard::When(value.clone()),
        architectura_core::ControlGuard::Unless(value) => {
            RecordedControlGuard::Unless(value.clone())
        }
        architectura_core::ControlGuard::SelectorEquals { selector, value } => {
            RecordedControlGuard::SelectorEquals {
                selector: selector.clone(),
                value: value.clone(),
            }
        }
        architectura_core::ControlGuard::SelectorDefault { selector } => {
            RecordedControlGuard::SelectorDefault {
                selector: selector.clone(),
            }
        }
        _ => return Err(RecordBuildError::UnsupportedControlEffect),
    };
    let destination = match successor.destination() {
        architectura_core::ControlDestination::Target(target) => {
            RecordedControlDestination::Target(target.clone().try_into()?)
        }
        architectura_core::ControlDestination::Trap(trap) => {
            RecordedControlDestination::Trap(RecordedTrap {
                kind: trap.kind().into(),
                payload: trap.payload(),
            })
        }
        architectura_core::ControlDestination::Stop(stop) => {
            RecordedControlDestination::Stop(stop.reason())
        }
        architectura_core::ControlDestination::Incomplete(target) => {
            RecordedControlDestination::Incomplete(target.reason())
        }
    };
    let context = match successor.context() {
        architectura_core::SuccessorDecodeContext::Next(context) => {
            RecordedSuccessorContext::Next(*context)
        }
        architectura_core::SuccessorDecodeContext::Terminal => RecordedSuccessorContext::Terminal,
        architectura_core::SuccessorDecodeContext::Unresolved => {
            RecordedSuccessorContext::Unresolved
        }
    };
    Ok(RecordedSuccessor {
        id: successor.id(),
        role: successor.role(),
        guard,
        destination,
        context,
        schedule: successor.schedule(),
        fidelity: successor.fidelity(),
    })
}

fn value_ref_width(value: &ValueRef) -> Option<u16> {
    match value {
        ValueRef::Imm { bits, .. } | ValueRef::WideImm { bits, .. } => Some(*bits),
        ValueRef::Reg(reg) => Some(reg.bits),
        ValueRef::Choice(choice) => Some(choice.request.bits),
        ValueRef::Temp(_) => None,
    }
}

const fn low_mask(bits: u16) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

/// Why a value embedded in an instruction record is not a well-typed,
/// instruction-local value.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RecordedValueValidationError {
    LimitExceeded(architectura_core::LimitExceeded),
    ZeroWidth,
    ImmediateOutsideWidth {
        bits: u16,
    },
    WideImmediateLimbCount {
        bits: u16,
        expected: usize,
        actual: usize,
    },
    WideImmediateOutsideWidth {
        bits: u16,
    },
    ZeroRegisterWidth {
        register: RegisterDesc,
    },
    InvalidFlagRegisterWidth {
        register: RegisterDesc,
    },
    UndefinedTemporary {
        temporary: u32,
    },
    InvalidChoice(architectura_core::ChoiceValidationError),
    ChoiceDomainHasRedundantLimbs {
        bits: u16,
        maximum: usize,
        actual: usize,
    },
    ChoiceNotObserved {
        choice: ChoiceId,
    },
    ChoiceSpecificationMismatch {
        choice: ChoiceId,
    },
}

impl fmt::Display for RecordedValueValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "value exceeds limits: {error}"),
            Self::ZeroWidth => formatter.write_str("value width is zero"),
            Self::ImmediateOutsideWidth { bits } => {
                write!(formatter, "immediate has bits outside its {bits}-bit width")
            }
            Self::WideImmediateLimbCount {
                bits,
                expected,
                actual,
            } => write!(
                formatter,
                "{bits}-bit wide immediate has {actual} limbs, expected {expected}"
            ),
            Self::WideImmediateOutsideWidth { bits } => write!(
                formatter,
                "wide immediate has bits outside its {bits}-bit width"
            ),
            Self::ZeroRegisterWidth { register } => {
                write!(
                    formatter,
                    "register value {register:?} has zero access width"
                )
            }
            Self::InvalidFlagRegisterWidth { register } => write!(
                formatter,
                "flag register value {register:?} must have a one-bit access width"
            ),
            Self::UndefinedTemporary { temporary } => {
                write!(formatter, "temporary {temporary} is used before definition")
            }
            Self::InvalidChoice(error) => write!(formatter, "invalid choice value: {error}"),
            Self::ChoiceDomainHasRedundantLimbs {
                bits,
                maximum,
                actual,
            } => write!(
                formatter,
                "{bits}-bit choice domain value has {actual} limbs, maximum {maximum}"
            ),
            Self::ChoiceNotObserved { choice } => {
                write!(
                    formatter,
                    "choice {choice:?} is used before its observation"
                )
            }
            Self::ChoiceSpecificationMismatch { choice } => write!(
                formatter,
                "choice {choice:?} use does not match its observed specification"
            ),
        }
    }
}

impl std::error::Error for RecordedValueValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::InvalidChoice(error) => Some(error),
            _ => None,
        }
    }
}

/// Why one action in an otherwise structural event stream is malformed.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RecordedActionValidationError {
    InvalidValue {
        field: &'static str,
        error: RecordedValueValidationError,
    },
    WidthMismatch {
        field: &'static str,
        expected: u16,
        actual: u16,
    },
    WidthOverflow {
        field: &'static str,
        bits: u16,
    },
    InvalidConversionDirection {
        kind: ConvertKind,
        from: u16,
        to: u16,
    },
    DuplicateValueDefinition {
        value: u32,
    },
    InvalidMemoryRequest(MemoryValidationError),
    InvalidIndexedRegisterBank(architectura_core::IndexedRegisterBankError),
    MemoryGuardMismatch {
        action: &'static str,
        conditional: bool,
    },
    UnboundMemoryInput {
        input: &'static str,
    },
    MemoryEventKindMismatch {
        action: &'static str,
        expected: MemoryEventKind,
        actual: MemoryEventKind,
    },
    InvalidFaultReportingGuard,
    MemoryEventBindingsMismatch,
    InvalidOpaqueInputWidth {
        argument: usize,
        expected: OpaqueBitWidth,
        actual: u16,
    },
    EmptyLookupTable,
    NonPowerOfTwoLookupTable {
        len: usize,
    },
    EmptyFaultIdentity,
    EmptyRequirementReason,
    MetadataAfterObservableEffect {
        metadata: &'static str,
    },
    DuplicateTransactionModel,
    DuplicateProgressModel,
    CanonicalPrefixRequiresProgressiveTransaction,
    ActionAfterUnconditionalFault,
}

impl fmt::Display for RecordedActionValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValue { field, error } => {
                write!(formatter, "invalid {field}: {error}")
            }
            Self::WidthMismatch {
                field,
                expected,
                actual,
            } => write!(formatter, "{field} has width {actual}, expected {expected}"),
            Self::WidthOverflow { field, bits } => {
                write!(
                    formatter,
                    "{field} width derived from {bits} bits overflows u16"
                )
            }
            Self::InvalidConversionDirection { kind, from, to } => write!(
                formatter,
                "invalid {kind:?} conversion from {from} to {to} bits"
            ),
            Self::DuplicateValueDefinition { value } => {
                write!(
                    formatter,
                    "instruction-local value identity {value} is defined twice"
                )
            }
            Self::InvalidMemoryRequest(error) => write!(formatter, "invalid memory event: {error}"),
            Self::InvalidIndexedRegisterBank(error) => {
                write!(formatter, "invalid indexed register bank: {error}")
            }
            Self::MemoryGuardMismatch {
                action,
                conditional,
            } => write!(
                formatter,
                "{action} does not match a {} memory request",
                if *conditional {
                    "conditional"
                } else {
                    "unconditional"
                }
            ),
            Self::UnboundMemoryInput { input } => {
                write!(
                    formatter,
                    "memory event requires an unrecorded {input} input"
                )
            }
            Self::MemoryEventKindMismatch {
                action,
                expected,
                actual,
            } => write!(
                formatter,
                "{action} carries a {actual:?} event contract, expected {expected:?}"
            ),
            Self::InvalidFaultReportingGuard => formatter.write_str(
                "fault-reporting loads require exact suppression and a zero false-side result",
            ),
            Self::MemoryEventBindingsMismatch => formatter.write_str(
                "memory event descriptor bindings do not match its retained runtime inputs",
            ),
            Self::InvalidOpaqueInputWidth {
                argument,
                expected,
                actual,
            } => write!(
                formatter,
                "opaque argument {argument} has width {actual}, outside {expected:?}"
            ),
            Self::EmptyLookupTable => formatter.write_str("lookup table is empty"),
            Self::NonPowerOfTwoLookupTable { len } => {
                write!(formatter, "lookup table length {len} is not a power of two")
            }
            Self::EmptyFaultIdentity => formatter.write_str("fault identity is empty"),
            Self::EmptyRequirementReason => formatter.write_str("requirement reason is empty"),
            Self::MetadataAfterObservableEffect { metadata } => write!(
                formatter,
                "{metadata} metadata appears after an observable effect"
            ),
            Self::DuplicateTransactionModel => {
                formatter.write_str("transaction model is declared more than once")
            }
            Self::DuplicateProgressModel => {
                formatter.write_str("progress model is declared more than once")
            }
            Self::CanonicalPrefixRequiresProgressiveTransaction => formatter.write_str(
                "canonical-prefix progress requires a preceding progressive transaction model",
            ),
            Self::ActionAfterUnconditionalFault => formatter
                .write_str("an action appears after an unconditional fault terminated the path"),
        }
    }
}

impl std::error::Error for RecordedActionValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidValue { error, .. } => Some(error),
            Self::InvalidMemoryRequest(error) => Some(error),
            Self::InvalidIndexedRegisterBank(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Default)]
struct RecordedValueScope {
    temporaries: HashMap<u32, u16>,
    choices: HashMap<ChoiceId, RecordedChoiceSpec>,
    identities: HashSet<u32>,
}

impl RecordedValueScope {
    fn define_temporary(
        &mut self,
        temporary: u32,
        bits: u16,
    ) -> Result<(), RecordedActionValidationError> {
        if !self.identities.insert(temporary) {
            return Err(RecordedActionValidationError::DuplicateValueDefinition {
                value: temporary,
            });
        }
        self.temporaries.insert(temporary, bits);
        Ok(())
    }

    fn define_choice(
        &mut self,
        spec: &RecordedChoiceSpec,
    ) -> Result<(), RecordedActionValidationError> {
        if !self.identities.insert(spec.id.0) {
            return Err(RecordedActionValidationError::DuplicateValueDefinition {
                value: spec.id.0,
            });
        }
        self.choices.insert(spec.id, spec.clone());
        Ok(())
    }

    fn value_width(
        &self,
        value: &ValueRef,
        limits: &ResourceLimits,
    ) -> Result<u16, RecordedValueValidationError> {
        match value {
            ValueRef::Temp(temporary) => self.temporaries.get(temporary).copied().ok_or(
                RecordedValueValidationError::UndefinedTemporary {
                    temporary: *temporary,
                },
            ),
            ValueRef::Imm { value, bits } => {
                require_nonzero_width(*bits)?;
                if *bits < 64 && value & !low_mask(*bits) != 0 {
                    return Err(RecordedValueValidationError::ImmediateOutsideWidth {
                        bits: *bits,
                    });
                }
                Ok(*bits)
            }
            ValueRef::WideImm { limbs, bits } => {
                require_nonzero_width(*bits)?;
                let expected = usize::from(*bits).div_ceil(64);
                if limbs.len() != expected {
                    return Err(RecordedValueValidationError::WideImmediateLimbCount {
                        bits: *bits,
                        expected,
                        actual: limbs.len(),
                    });
                }
                if bits % 64 != 0
                    && limbs
                        .last()
                        .is_some_and(|high| high & !low_mask(bits % 64) != 0)
                {
                    return Err(RecordedValueValidationError::WideImmediateOutsideWidth {
                        bits: *bits,
                    });
                }
                Ok(*bits)
            }
            ValueRef::Reg(register) => {
                validate_recorded_register(*register)?;
                Ok(register.bits)
            }
            ValueRef::Choice(spec) => {
                validate_recorded_choice_request(&spec.request, limits)?;
                let observed = self
                    .choices
                    .get(&spec.id)
                    .ok_or(RecordedValueValidationError::ChoiceNotObserved { choice: spec.id })?;
                if observed != spec {
                    return Err(RecordedValueValidationError::ChoiceSpecificationMismatch {
                        choice: spec.id,
                    });
                }
                Ok(spec.request.bits)
            }
        }
    }
}

fn require_nonzero_width(bits: u16) -> Result<(), RecordedValueValidationError> {
    if bits == 0 {
        Err(RecordedValueValidationError::ZeroWidth)
    } else {
        Ok(())
    }
}

fn validate_recorded_register(register: RegisterDesc) -> Result<(), RecordedValueValidationError> {
    if register.bits == 0 {
        return Err(RecordedValueValidationError::ZeroRegisterWidth { register });
    }
    if register.id.role == RegisterRole::Flag && register.bits != 1 {
        return Err(RecordedValueValidationError::InvalidFlagRegisterWidth { register });
    }
    Ok(())
}

fn validate_recorded_choice_request(
    request: &RecordedChoiceRequest,
    limits: &ResourceLimits,
) -> Result<(), RecordedValueValidationError> {
    let alternatives = match &request.domain {
        RecordedChoiceDomain::Finite(values) => values
            .iter()
            .map(|alternative| architectura_core::ChoiceAlternativeRef::new(&alternative.limbs))
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    limits
        .check(
            architectura_core::ResourceKind::PermutationElements,
            u64::try_from(alternatives.len()).unwrap_or(u64::MAX),
        )
        .map_err(RecordedValueValidationError::LimitExceeded)?;

    let maximum_limbs = usize::from(request.bits).div_ceil(64);
    let check_limbs = |limbs: &[u64]| {
        if limbs.len() > maximum_limbs {
            Err(
                RecordedValueValidationError::ChoiceDomainHasRedundantLimbs {
                    bits: request.bits,
                    maximum: maximum_limbs,
                    actual: limbs.len(),
                },
            )
        } else {
            Ok(())
        }
    };
    let domain = match &request.domain {
        RecordedChoiceDomain::Any => architectura_core::ChoiceDomainRef::Any,
        RecordedChoiceDomain::Masked {
            known_zero,
            known_one,
        } => {
            check_limbs(known_zero)?;
            check_limbs(known_one)?;
            architectura_core::ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            }
        }
        RecordedChoiceDomain::UnsignedRange { min, max } => {
            check_limbs(min)?;
            check_limbs(max)?;
            architectura_core::ChoiceDomainRef::UnsignedRange { min, max }
        }
        RecordedChoiceDomain::Finite(values) => {
            for value in values {
                check_limbs(&value.limbs)?;
            }
            architectura_core::ChoiceDomainRef::Finite(&alternatives)
        }
    };
    architectura_core::ChoiceRequestRef {
        bits: request.bits,
        kind: request.kind,
        scope: request.scope,
        correlation: request.correlation,
        domain,
    }
    .validate()
    .map_err(RecordedValueValidationError::InvalidChoice)
}

fn invalid_value(
    field: &'static str,
    error: RecordedValueValidationError,
) -> RecordedActionValidationError {
    RecordedActionValidationError::InvalidValue { field, error }
}

fn expect_recorded_value(
    scope: &RecordedValueScope,
    value: &ValueRef,
    expected: u16,
    field: &'static str,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    let actual = scope
        .value_width(value, limits)
        .map_err(|error| invalid_value(field, error))?;
    if actual != expected {
        return Err(RecordedActionValidationError::WidthMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn recorded_value_width(
    scope: &RecordedValueScope,
    value: &ValueRef,
    field: &'static str,
    limits: &ResourceLimits,
) -> Result<u16, RecordedActionValidationError> {
    scope
        .value_width(value, limits)
        .map_err(|error| invalid_value(field, error))
}

fn validate_plain_memory_request(
    request: &MemoryAccessRequest,
    kind: MemoryEventKind,
    action: &'static str,
    conditional: bool,
) -> Result<(), RecordedActionValidationError> {
    let request_is_conditional = matches!(request.guard, GuardPolicy::Conditional { .. });
    if request_is_conditional != conditional {
        return Err(RecordedActionValidationError::MemoryGuardMismatch {
            action,
            conditional: request_is_conditional,
        });
    }
    let report = request
        .validate_for(kind)
        .map_err(RecordedActionValidationError::InvalidMemoryRequest)?;
    if matches!(
        report.requirements().dynamic_transfer_mask,
        MemoryBindingRequirement::Required
    ) {
        return Err(RecordedActionValidationError::UnboundMemoryInput {
            input: "dynamic transfer mask",
        });
    }
    if matches!(
        report.requirements().false_data_passthrough,
        MemoryBindingRequirement::Required
    ) {
        return Err(RecordedActionValidationError::UnboundMemoryInput {
            input: "false-data passthrough",
        });
    }
    if matches!(
        report.requirements().false_status_passthrough,
        MemoryBindingRequirement::Required
    ) {
        return Err(RecordedActionValidationError::UnboundMemoryInput {
            input: "false-status passthrough",
        });
    }
    Ok(())
}

fn validate_event_contract(
    event: &MemoryEventContract<ValueRef>,
    expected: MemoryEventKind,
    action: &'static str,
    scope: &RecordedValueScope,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    let descriptor = event.descriptor();
    if descriptor.kind != expected {
        return Err(RecordedActionValidationError::MemoryEventKindMismatch {
            action,
            expected,
            actual: descriptor.kind,
        });
    }
    if descriptor.bindings != event.inputs().descriptor_bindings() {
        return Err(RecordedActionValidationError::MemoryEventBindingsMismatch);
    }
    event
        .request()
        .validate_event(descriptor)
        .map_err(RecordedActionValidationError::InvalidMemoryRequest)?;

    if let Some(predicate) = &event.inputs().predicate {
        expect_recorded_value(scope, predicate, 1, "memory predicate", limits)?;
    }
    if let Some(mask) = &event.inputs().dynamic_transfer_mask {
        let mask_bits = match event.request().transfer_mask {
            TransferMask::Dynamic { unit } | TransferMask::Unknown { unit } => match unit {
                TransferMaskUnit::Bit => event.request().data_width_bits,
                TransferMaskUnit::Byte => event.request().data_width_bits / 8,
                _ => {
                    return Err(RecordedActionValidationError::UnboundMemoryInput {
                        input: "unsupported transfer-mask unit",
                    });
                }
            },
            TransferMask::All | TransferMask::Constant { .. } => {
                return Err(RecordedActionValidationError::UnboundMemoryInput {
                    input: "unexpected dynamic transfer mask",
                });
            }
            _ => {
                return Err(RecordedActionValidationError::UnboundMemoryInput {
                    input: "unsupported transfer-mask contract",
                });
            }
        };
        expect_recorded_value(scope, mask, mask_bits, "memory transfer mask", limits)?;
    }
    if let Some(value) = &event.inputs().false_data_passthrough {
        expect_recorded_value(
            scope,
            value,
            event.request().data_width_bits,
            "memory false-data passthrough",
            limits,
        )?;
    }
    if let Some(value) = &event.inputs().false_status_passthrough {
        expect_recorded_value(scope, value, 1, "memory false-status passthrough", limits)?;
    }
    Ok(())
}

fn opaque_width_accepts(expected: OpaqueBitWidth, actual: u16) -> bool {
    match expected {
        OpaqueBitWidth::Exact(bits) => actual == bits,
        OpaqueBitWidth::Range { min, max } => (min..=max).contains(&actual),
        OpaqueBitWidth::Unknown => true,
        _ => false,
    }
}

#[derive(Default)]
struct RecordedActionState {
    values: RecordedValueScope,
    transaction: Option<TransactionModel>,
    progress: Option<ProgressModel>,
    observed_effect: bool,
    unconditional_fault: bool,
}

impl RecordedActionState {
    fn define(&mut self, value: u32, bits: u16) -> Result<(), RecordedActionValidationError> {
        require_nonzero_width(bits).map_err(|error| invalid_value("action result", error))?;
        self.values.define_temporary(value, bits)
    }
}

fn validate_recorded_action(
    action: &SemanticAction,
    state: &mut RecordedActionState,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    if state.unconditional_fault {
        return Err(RecordedActionValidationError::ActionAfterUnconditionalFault);
    }

    match action {
        SemanticAction::Temp { dst, bits } => state.define(*dst, *bits)?,
        SemanticAction::Choice { spec } => {
            validate_recorded_choice_request(&spec.request, limits)
                .map_err(|error| invalid_value("choice declaration", error))?;
            state.values.define_choice(spec)?;
        }
        SemanticAction::Transaction { model } => {
            if state.observed_effect {
                return Err(
                    RecordedActionValidationError::MetadataAfterObservableEffect {
                        metadata: "transaction",
                    },
                );
            }
            if state.transaction.replace(*model).is_some() {
                return Err(RecordedActionValidationError::DuplicateTransactionModel);
            }
        }
        SemanticAction::Progress { model } => {
            if state.observed_effect {
                return Err(
                    RecordedActionValidationError::MetadataAfterObservableEffect {
                        metadata: "progress",
                    },
                );
            }
            if state.progress.replace(*model).is_some() {
                return Err(RecordedActionValidationError::DuplicateProgressModel);
            }
            if *model == ProgressModel::CanonicalPrefix
                && state.transaction != Some(TransactionModel::Progressive)
            {
                return Err(
                    RecordedActionValidationError::CanonicalPrefixRequiresProgressiveTransaction,
                );
            }
        }
        SemanticAction::Commit => state.observed_effect = true,
        SemanticAction::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            expect_recorded_value(&state.values, a, *bits, "binary lhs", limits)?;
            expect_recorded_value(&state.values, b, *bits, "binary rhs", limits)?;
            let result_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
                bits.checked_mul(2)
                    .ok_or(RecordedActionValidationError::WidthOverflow {
                        field: "wide multiply result",
                        bits: *bits,
                    })?
            } else {
                *bits
            };
            state.define(*dst, result_bits)?;
        }
        SemanticAction::UnOp { dst, a, bits, .. } => {
            expect_recorded_value(&state.values, a, *bits, "unary operand", limits)?;
            state.define(*dst, *bits)?;
        }
        SemanticAction::Compare { dst, a, b, .. } => {
            let bits = recorded_value_width(&state.values, a, "compare lhs", limits)?;
            expect_recorded_value(&state.values, b, bits, "compare rhs", limits)?;
            state.define(*dst, 1)?;
        }
        SemanticAction::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            let from = recorded_value_width(&state.values, a, "conversion source", limits)?;
            require_nonzero_width(*to_bits)
                .map_err(|error| invalid_value("conversion result", error))?;
            let invalid = match kind {
                ConvertKind::Zext | ConvertKind::Sext => *to_bits < from,
                ConvertKind::Trunc => *to_bits > from,
            };
            if invalid {
                return Err(RecordedActionValidationError::InvalidConversionDirection {
                    kind: *kind,
                    from,
                    to: *to_bits,
                });
            }
            state.define(*dst, *to_bits)?;
        }
        SemanticAction::Load { dst, addr, request } => {
            validate_plain_memory_request(request, MemoryEventKind::Read, "load", false)?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "load address",
                limits,
            )?;
            state.define(*dst, request.data_width_bits)?;
            state.observed_effect = true;
        }
        SemanticAction::LoadCond {
            dst,
            addr,
            cond,
            request,
        } => {
            validate_plain_memory_request(
                request,
                MemoryEventKind::Read,
                "conditional load",
                true,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "conditional-load address",
                limits,
            )?;
            expect_recorded_value(&state.values, cond, 1, "conditional-load guard", limits)?;
            state.define(*dst, request.data_width_bits)?;
            state.observed_effect = true;
        }
        SemanticAction::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request,
        } => {
            validate_plain_memory_request(
                request,
                MemoryEventKind::Read,
                "fault-reporting load",
                true,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "fault-reporting address",
                limits,
            )?;
            expect_recorded_value(&state.values, cond, 1, "fault-reporting guard", limits)?;
            if !matches!(
                request.guard,
                architectura_core::GuardPolicy::Conditional {
                    false_effect: architectura_core::FalseGuardEffect::SuppressAccessAndFaults,
                    false_load: architectura_core::FalseLoadValue::Zero,
                    ..
                }
            ) {
                return Err(RecordedActionValidationError::InvalidFaultReportingGuard);
            }
            state.define(*dst, request.data_width_bits)?;
            state.define(*fault, 1)?;
            state.observed_effect = true;
        }
        SemanticAction::Store {
            addr,
            value,
            request,
        } => {
            validate_plain_memory_request(request, MemoryEventKind::Write, "store", false)?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "store address",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                value,
                request.data_width_bits,
                "store value",
                limits,
            )?;
            state.observed_effect = true;
        }
        SemanticAction::StoreCond {
            addr,
            value,
            cond,
            request,
        } => {
            validate_plain_memory_request(
                request,
                MemoryEventKind::Write,
                "conditional store",
                true,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "conditional-store address",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                value,
                request.data_width_bits,
                "conditional-store value",
                limits,
            )?;
            expect_recorded_value(&state.values, cond, 1, "conditional-store guard", limits)?;
            state.observed_effect = true;
        }
        SemanticAction::ProbeWrite {
            addr,
            cond,
            request,
        } => {
            validate_plain_memory_request(
                request,
                MemoryEventKind::WriteProbe,
                "write probe",
                cond.is_some(),
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                request.address_width_bits,
                "write-probe address",
                limits,
            )?;
            if let Some(cond) = cond {
                expect_recorded_value(&state.values, cond, 1, "write-probe guard", limits)?;
            }
            state.observed_effect = true;
        }
        SemanticAction::WriteReg { reg, value, .. } => {
            validate_recorded_register(*reg)
                .map_err(|error| invalid_value("register destination", error))?;
            expect_recorded_value(
                &state.values,
                value,
                reg.bits,
                "register write value",
                limits,
            )?;
            state.observed_effect = true;
        }
        SemanticAction::WriteRegCond {
            reg, value, cond, ..
        } => {
            validate_recorded_register(*reg)
                .map_err(|error| invalid_value("conditional register destination", error))?;
            expect_recorded_value(
                &state.values,
                value,
                reg.bits,
                "conditional register value",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                cond,
                1,
                "conditional register predicate",
                limits,
            )?;
            state.observed_effect = true;
        }
        SemanticAction::IndexedRegisterRead { bank, index } => {
            bank.validate()
                .map_err(RecordedActionValidationError::InvalidIndexedRegisterBank)?;
            expect_recorded_value(
                &state.values,
                index,
                bank.index_bits(),
                "indexed-register selector",
                limits,
            )?;
        }
        SemanticAction::IndexedRegisterWrite { bank, index, value } => {
            bank.validate()
                .map_err(RecordedActionValidationError::InvalidIndexedRegisterBank)?;
            expect_recorded_value(
                &state.values,
                index,
                bank.index_bits(),
                "indexed-register selector",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                value,
                bank.element_bits(),
                "indexed-register write value",
                limits,
            )?;
        }
        SemanticAction::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => {
            expect_recorded_value(&state.values, cond, 1, "select condition", limits)?;
            let bits = recorded_value_width(&state.values, if_true, "select true value", limits)?;
            expect_recorded_value(&state.values, if_false, bits, "select false value", limits)?;
            state.define(*dst, bits)?;
        }
        SemanticAction::FpBinOp {
            dst, a, b, bits, ..
        } => {
            expect_recorded_value(&state.values, a, *bits, "FP binary lhs", limits)?;
            expect_recorded_value(&state.values, b, *bits, "FP binary rhs", limits)?;
            state.define(*dst, *bits)?;
        }
        SemanticAction::AtomicRmw {
            dst,
            addr,
            value,
            event,
            ..
        } => {
            validate_event_contract(
                event,
                MemoryEventKind::ReadModifyWrite,
                "atomic RMW",
                &state.values,
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                event.request().address_width_bits,
                "atomic-RMW address",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                value,
                event.request().data_width_bits,
                "atomic-RMW value",
                limits,
            )?;
            state.define(*dst, event.request().data_width_bits)?;
            state.observed_effect = true;
        }
        SemanticAction::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event,
        } => {
            validate_event_contract(
                event,
                MemoryEventKind::CompareExchange,
                "atomic compare-exchange",
                &state.values,
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                event.request().address_width_bits,
                "compare-exchange address",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                expected,
                event.request().data_width_bits,
                "compare-exchange expected value",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                desired,
                event.request().data_width_bits,
                "compare-exchange desired value",
                limits,
            )?;
            state.define(*old, event.request().data_width_bits)?;
            state.define(*ok, 1)?;
            state.observed_effect = true;
        }
        SemanticAction::Fence { .. } | SemanticAction::ClearReservation { .. } => {
            state.observed_effect = true
        }
        SemanticAction::Intrinsic {
            descriptor,
            dst,
            args,
            ..
        } => {
            for (index, (argument, input)) in args.iter().zip(&descriptor.inputs).enumerate() {
                let actual =
                    recorded_value_width(&state.values, argument, "opaque argument", limits)?;
                if !opaque_width_accepts(input.width, actual) {
                    return Err(RecordedActionValidationError::InvalidOpaqueInputWidth {
                        argument: index,
                        expected: input.width,
                        actual,
                    });
                }
            }
            if let Some(dst) = dst {
                state.define(*dst, descriptor.outputs[0].bits)?;
            }
            state.observed_effect |= !descriptor.is_removable_if_outputs_unused();
        }
        SemanticAction::IntrinsicMulti {
            descriptor,
            dsts,
            args,
            ..
        } => {
            for (index, (argument, input)) in args.iter().zip(&descriptor.inputs).enumerate() {
                let actual =
                    recorded_value_width(&state.values, argument, "opaque argument", limits)?;
                if !opaque_width_accepts(input.width, actual) {
                    return Err(RecordedActionValidationError::InvalidOpaqueInputWidth {
                        argument: index,
                        expected: input.width,
                        actual,
                    });
                }
            }
            for (dst, output) in dsts.iter().zip(&descriptor.outputs) {
                state.define(*dst, output.bits)?;
            }
            state.observed_effect |= !descriptor.is_removable_if_outputs_unused();
        }
        SemanticAction::Fault { kind } => {
            if kind.name.is_empty() {
                return Err(RecordedActionValidationError::EmptyFaultIdentity);
            }
            limits
                .check(
                    architectura_core::ResourceKind::StringBytes,
                    u64::try_from(kind.name.len()).unwrap_or(u64::MAX),
                )
                .map_err(RecordedValueValidationError::LimitExceeded)
                .map_err(|error| invalid_value("fault identity", error))?;
            state.observed_effect = true;
            state.unconditional_fault = true;
        }
        SemanticAction::TrapIf { cond, kind }
        | SemanticAction::TrapIfWithErrorCode { cond, kind, .. } => {
            if let SemanticAction::TrapIfWithErrorCode { error_code, .. } = action {
                recorded_value_width(&state.values, error_code, "fault error code", limits)?;
            }
            expect_recorded_value(&state.values, cond, 1, "fault guard", limits)?;
            if kind.name.is_empty() {
                return Err(RecordedActionValidationError::EmptyFaultIdentity);
            }
            limits
                .check(
                    architectura_core::ResourceKind::StringBytes,
                    u64::try_from(kind.name.len()).unwrap_or(u64::MAX),
                )
                .map_err(RecordedValueValidationError::LimitExceeded)
                .map_err(|error| invalid_value("fault identity", error))?;
            state.observed_effect = true;
        }
        SemanticAction::Require { pred, reason } => {
            expect_recorded_value(&state.values, pred, 1, "requirement predicate", limits)?;
            if reason.is_empty() {
                return Err(RecordedActionValidationError::EmptyRequirementReason);
            }
            limits
                .check(
                    architectura_core::ResourceKind::StringBytes,
                    u64::try_from(reason.len()).unwrap_or(u64::MAX),
                )
                .map_err(RecordedValueValidationError::LimitExceeded)
                .map_err(|error| invalid_value("requirement reason", error))?;
            state.observed_effect = true;
        }
        SemanticAction::Lut {
            dst,
            idx,
            table,
            bits,
        } => {
            if table.is_empty() {
                return Err(RecordedActionValidationError::EmptyLookupTable);
            }
            if !table.len().is_power_of_two() {
                return Err(RecordedActionValidationError::NonPowerOfTwoLookupTable {
                    len: table.len(),
                });
            }
            limits
                .check(
                    architectura_core::ResourceKind::LookupTableBytes,
                    u64::try_from(table.len()).unwrap_or(u64::MAX),
                )
                .map_err(RecordedValueValidationError::LimitExceeded)
                .map_err(|error| invalid_value("lookup table", error))?;
            expect_recorded_value(&state.values, idx, *bits, "lookup index", limits)?;
            state.define(*dst, *bits)?;
        }
        SemanticAction::LoadExcl { dst, addr, event } => {
            validate_event_contract(
                event,
                MemoryEventKind::LoadExclusive,
                "load-exclusive",
                &state.values,
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                event.request().address_width_bits,
                "load-exclusive address",
                limits,
            )?;
            state.define(*dst, event.request().data_width_bits)?;
            state.observed_effect = true;
        }
        SemanticAction::StoreExcl {
            dst,
            addr,
            value,
            event,
        } => {
            validate_event_contract(
                event,
                MemoryEventKind::StoreExclusive,
                "store-exclusive",
                &state.values,
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                addr,
                event.request().address_width_bits,
                "store-exclusive address",
                limits,
            )?;
            expect_recorded_value(
                &state.values,
                value,
                event.request().data_width_bits,
                "store-exclusive value",
                limits,
            )?;
            state.define(*dst, 1)?;
            state.observed_effect = true;
        }
    }
    Ok(())
}

fn validate_recorded_target_value(
    target: &RecordedTarget,
    scope: &RecordedValueScope,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    if let RecordedTarget::Indirect(value) = target {
        recorded_value_width(scope, value, "indirect control target", limits)?;
    }
    Ok(())
}

fn validate_recorded_guard_values(
    guard: &RecordedControlGuard,
    scope: &RecordedValueScope,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    match guard {
        RecordedControlGuard::Always => Ok(()),
        RecordedControlGuard::When(value) | RecordedControlGuard::Unless(value) => {
            expect_recorded_value(scope, value, 1, "control predicate", limits)
        }
        RecordedControlGuard::SelectorEquals { selector, value } => {
            expect_recorded_value(scope, selector, value.bits(), "control selector", limits)
        }
        RecordedControlGuard::SelectorDefault { selector } => {
            recorded_value_width(scope, selector, "control selector", limits)?;
            Ok(())
        }
    }
}

fn validate_recorded_successor_values(
    successor: &RecordedSuccessor,
    scope: &RecordedValueScope,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    validate_recorded_guard_values(&successor.guard, scope, limits)?;
    if let RecordedControlDestination::Target(target) = &successor.destination {
        validate_recorded_target_value(target, scope, limits)?;
    }
    Ok(())
}

fn validate_recorded_control_values(
    control: &RecordedControlEffect,
    scope: &RecordedValueScope,
    limits: &ResourceLimits,
) -> Result<(), RecordedActionValidationError> {
    match control {
        RecordedControlEffect::Edges { successors, .. } => {
            for successor in successors.as_slice() {
                validate_recorded_successor_values(successor, scope, limits)?;
            }
        }
        RecordedControlEffect::Call {
            target,
            continuation,
            link,
        } => {
            validate_recorded_successor_values(target, scope, limits)?;
            if let Some(continuation) = continuation {
                validate_recorded_target_value(&continuation.target, scope, limits)?;
            }
            if let RecordedLinkValue::Computed(value) = &link.return_address {
                recorded_value_width(scope, value, "computed link value", limits)?;
            }
        }
        RecordedControlEffect::Repeat {
            condition, exit, ..
        } => {
            expect_recorded_value(scope, condition, 1, "repeat condition", limits)?;
            validate_recorded_successor_values(exit, scope, limits)?;
        }
        RecordedControlEffect::LoopLatch { condition } => {
            expect_recorded_value(scope, condition, 1, "loop-latch condition", limits)?;
        }
    }
    Ok(())
}

/// Payload of one instruction-local event.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RecordedEventKind {
    /// Boxed so the small terminal variant does not force every event to carry
    /// the maximum size of the rich memory-action descriptor inline.
    Action(Box<SemanticAction>),
    Terminal(Box<RecordedControlEffect>),
}

/// One event in instruction execution order.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RecordedEvent {
    pub id: EventId,
    /// Dense execution-order position. Unlike `id`, this may be renumbered by a
    /// semantics-preserving reorder.
    pub ordinal: u64,
    /// Authored semantic-program site for this action or terminal. `None`
    /// explicitly means the event came from a compatibility/native path.
    #[cfg_attr(feature = "serde", serde(default))]
    pub semantic_site: Option<SemanticSiteId>,
    pub kind: RecordedEventKind,
}

/// A complete instruction record: ordered semantic actions followed by exactly
/// one terminal control event.
///
/// The event buffer is private so construction and deserialization can enforce
/// its instruction-local invariants. Use [`RecordedInstruction::try_from_events`]
/// after transforming a stream.
#[derive(Clone, PartialEq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct RecordedInstruction {
    semantic_fidelity: SemanticFidelity,
    semantic_sites: Vec<SemanticSite>,
    events: Vec<RecordedEvent>,
}

impl RecordedInstruction {
    pub fn try_from_events(events: Vec<RecordedEvent>) -> Result<Self, RecordValidationError> {
        Self::try_from_events_with_fidelity(events, SemanticFidelity::UNKNOWN)
    }

    /// Admit an event stream under caller-selected finite resource limits.
    pub fn try_from_events_with_limits(
        events: Vec<RecordedEvent>,
        limits: &ResourceLimits,
    ) -> Result<Self, RecordValidationError> {
        Self::try_from_parts_with_limits(events, SemanticFidelity::UNKNOWN, Vec::new(), limits)
    }

    pub fn try_from_events_with_fidelity(
        events: Vec<RecordedEvent>,
        semantic_fidelity: SemanticFidelity,
    ) -> Result<Self, RecordValidationError> {
        Self::try_from_parts(events, semantic_fidelity, Vec::new())
    }

    /// Admit an event stream and fidelity declaration under caller-selected
    /// finite resource limits.
    pub fn try_from_events_with_fidelity_and_limits(
        events: Vec<RecordedEvent>,
        semantic_fidelity: SemanticFidelity,
        limits: &ResourceLimits,
    ) -> Result<Self, RecordValidationError> {
        Self::try_from_parts_with_limits(events, semantic_fidelity, Vec::new(), limits)
    }

    /// Admit an event stream and its interned structured semantic-site table.
    pub fn try_from_parts(
        events: Vec<RecordedEvent>,
        semantic_fidelity: SemanticFidelity,
        semantic_sites: Vec<SemanticSite>,
    ) -> Result<Self, RecordValidationError> {
        Self::try_from_parts_with_limits(
            events,
            semantic_fidelity,
            semantic_sites,
            &ResourceLimits::STANDARD,
        )
    }

    /// Admit an event stream and its interned structured semantic-site table
    /// under caller-selected finite resource limits.
    pub fn try_from_parts_with_limits(
        events: Vec<RecordedEvent>,
        semantic_fidelity: SemanticFidelity,
        semantic_sites: Vec<SemanticSite>,
        limits: &ResourceLimits,
    ) -> Result<Self, RecordValidationError> {
        let instruction = Self {
            semantic_fidelity,
            semantic_sites,
            events,
        };
        instruction.validate_with_limits(limits)?;
        Ok(instruction)
    }

    /// Decode a complete JSON record using the standard finite trust-boundary
    /// policy. For trusted in-memory serde values, the `Deserialize`
    /// implementation still performs structural validation; untrusted bytes
    /// should enter through this method so their total size is bounded before
    /// any JSON allocation occurs.
    #[cfg(feature = "serde")]
    pub fn from_json_slice(input: &[u8]) -> Result<Self, RecordJsonLoadError> {
        Self::from_json_slice_with_limits(input, &ResourceLimits::STANDARD)
    }

    /// Decode a complete JSON record transactionally under caller-selected
    /// finite limits. No partially decoded record is exposed on failure.
    #[cfg(feature = "serde")]
    pub fn from_json_slice_with_limits(
        input: &[u8],
        limits: &ResourceLimits,
    ) -> Result<Self, RecordJsonLoadError> {
        limits
            .check(
                architectura_core::ResourceKind::InputBytes,
                u64::try_from(input.len()).unwrap_or(u64::MAX),
            )
            .map_err(RecordJsonLoadError::LimitExceeded)?;
        let instruction: Self =
            serde_json::from_slice(input).map_err(RecordJsonLoadError::InvalidJson)?;
        instruction
            .validate_with_limits(limits)
            .map_err(RecordJsonLoadError::InvalidRecord)?;
        Ok(instruction)
    }

    pub const fn semantic_fidelity(&self) -> SemanticFidelity {
        self.semantic_fidelity
    }

    pub fn events(&self) -> &[RecordedEvent] {
        &self.events
    }

    pub fn semantic_sites(&self) -> &[SemanticSite] {
        &self.semantic_sites
    }

    pub fn semantic_site(&self, id: SemanticSiteId) -> Option<&SemanticSite> {
        self.semantic_sites.get(id.0 as usize)
    }

    pub fn into_events(self) -> Vec<RecordedEvent> {
        self.events
    }

    pub fn into_parts(self) -> (Vec<RecordedEvent>, SemanticFidelity, Vec<SemanticSite>) {
        (self.events, self.semantic_fidelity, self.semantic_sites)
    }

    /// Compatibility view over the bare semantic payloads, excluding the
    /// terminal event.
    pub fn semantic_actions(&self) -> impl ExactSizeIterator<Item = &SemanticAction> {
        self.events[..self.events.len() - 1]
            .iter()
            .map(|event| match &event.kind {
                RecordedEventKind::Action(action) => action.as_ref(),
                RecordedEventKind::Terminal(_) => {
                    unreachable!("validated non-final event cannot be terminal")
                }
            })
    }

    pub fn terminal(&self) -> &RecordedControlEffect {
        match &self
            .events
            .last()
            .expect("validated record is non-empty")
            .kind
        {
            RecordedEventKind::Terminal(control) => control.as_ref(),
            RecordedEventKind::Action(_) => {
                unreachable!("validated final event must be terminal")
            }
        }
    }

    pub fn validate(&self) -> Result<(), RecordValidationError> {
        self.validate_with_limits(&ResourceLimits::STANDARD)
    }

    /// Revalidate a complete owned record under caller-selected finite limits.
    pub fn validate_with_limits(
        &self,
        limits: &ResourceLimits,
    ) -> Result<(), RecordValidationError> {
        limits
            .check(
                architectura_core::ResourceKind::IrEvents,
                u64::try_from(self.events.len()).unwrap_or(u64::MAX),
            )
            .map_err(RecordValidationError::LimitExceeded)?;
        limits
            .check(
                architectura_core::ResourceKind::Identifiers,
                u64::try_from(self.semantic_sites.len()).unwrap_or(u64::MAX),
            )
            .map_err(RecordValidationError::LimitExceeded)?;
        self.semantic_fidelity
            .validate()
            .map_err(RecordValidationError::InvalidFidelity)?;
        let mut unique_sites = HashSet::with_capacity(self.semantic_sites.len());
        for (index, site) in self.semantic_sites.iter().enumerate() {
            site.validate_with_limits(limits)
                .map_err(|error| RecordValidationError::InvalidSemanticSite { index, error })?;
            if !unique_sites.insert(site) {
                return Err(RecordValidationError::DuplicateSemanticSite { index });
            }
        }
        let mut ids = HashSet::with_capacity(self.events.len());
        let mut opaque_executions = HashSet::new();
        let mut previous_opaque_execution = None;
        let mut action_state = RecordedActionState::default();
        for (index, event) in self.events.iter().enumerate() {
            let expected = index as u64;
            if event.ordinal != expected {
                return Err(RecordValidationError::NonDenseOrdinal {
                    index,
                    expected,
                    actual: event.ordinal,
                });
            }
            if !ids.insert(event.id) {
                return Err(RecordValidationError::DuplicateEventId(event.id));
            }
            if let Some(site) = event.semantic_site
                && site.0 as usize >= self.semantic_sites.len()
            {
                return Err(RecordValidationError::SemanticSiteOutOfBounds {
                    event: event.id,
                    site,
                    site_count: self.semantic_sites.len(),
                });
            }
            if let RecordedEventKind::Action(action) = &event.kind {
                if let Some(descriptor) = action.intrinsic_descriptor() {
                    let (execution, arguments, outputs) = match action.as_ref() {
                        SemanticAction::Intrinsic {
                            execution,
                            dst,
                            args,
                            ..
                        } => (*execution, args.len(), usize::from(dst.is_some())),
                        SemanticAction::IntrinsicMulti {
                            execution,
                            dsts,
                            args,
                            ..
                        } => (*execution, args.len(), dsts.len()),
                        _ => unreachable!("intrinsic descriptor belongs to intrinsic action"),
                    };
                    descriptor
                        .validate_with_limits(arguments, limits)
                        .map_err(|error| RecordValidationError::InvalidOpaqueDescriptor {
                            event: event.id,
                            error,
                        })?;
                    if outputs != descriptor.outputs.len() {
                        return Err(RecordValidationError::OpaqueOutputArityMismatch {
                            event: event.id,
                            declared: descriptor.outputs.len(),
                            actual: outputs,
                        });
                    }
                    if !opaque_executions.insert(execution) {
                        return Err(RecordValidationError::DuplicateOpaqueExecution {
                            event: event.id,
                            execution,
                        });
                    }
                    if previous_opaque_execution.is_some_and(|previous| execution <= previous) {
                        return Err(RecordValidationError::NonMonotonicOpaqueExecution {
                            event: event.id,
                            previous: previous_opaque_execution.expect("checked Some"),
                            current: execution,
                        });
                    }
                    previous_opaque_execution = Some(execution);
                }
                validate_recorded_action(action, &mut action_state, limits).map_err(|error| {
                    RecordValidationError::InvalidAction {
                        event: event.id,
                        error,
                    }
                })?;
                limits
                    .check(
                        architectura_core::ResourceKind::IrValues,
                        u64::try_from(action_state.values.identities.len()).unwrap_or(u64::MAX),
                    )
                    .map_err(RecordValidationError::LimitExceeded)?;
            } else if let RecordedEventKind::Terminal(control) = &event.kind {
                control.validate_with_limits(limits).map_err(|error| {
                    RecordValidationError::InvalidControl {
                        event: event.id,
                        error,
                    }
                })?;
                validate_recorded_control_values(control, &action_state.values, limits).map_err(
                    |error| RecordValidationError::InvalidTerminalValue {
                        event: event.id,
                        error,
                    },
                )?;
            }
        }

        let terminal_count = self
            .events
            .iter()
            .filter(|event| matches!(event.kind, RecordedEventKind::Terminal(_)))
            .count();
        if terminal_count != 1 {
            return Err(RecordValidationError::TerminalCount(terminal_count));
        }
        if !matches!(
            self.events.last().map(|event| &event.kind),
            Some(RecordedEventKind::Terminal(_))
        ) {
            return Err(RecordValidationError::TerminalNotLast);
        }
        Ok(())
    }
}

/// Failure while decoding an untrusted JSON instruction record through the
/// byte-bounded checked loader.
#[cfg(feature = "serde")]
#[derive(Debug)]
#[non_exhaustive]
pub enum RecordJsonLoadError {
    LimitExceeded(architectura_core::LimitExceeded),
    InvalidJson(serde_json::Error),
    InvalidRecord(RecordValidationError),
}

#[cfg(feature = "serde")]
impl fmt::Display for RecordJsonLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "record input exceeds limits: {error}"),
            Self::InvalidJson(error) => write!(formatter, "invalid record JSON: {error}"),
            Self::InvalidRecord(error) => write!(formatter, "invalid instruction record: {error}"),
        }
    }
}

#[cfg(feature = "serde")]
impl std::error::Error for RecordJsonLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::InvalidJson(error) => Some(error),
            Self::InvalidRecord(error) => Some(error),
        }
    }
}

/// Failure while turning an emitter run into a complete instruction record.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RecordBuildError {
    UnsupportedControlEffect,
    UnsupportedTarget,
    InvalidSemanticSite(SemanticSiteError),
    InvalidControl(architectura_core::ControlValidationError),
    /// The emitter produced a structurally invalid owned record.  This is
    /// returned transactionally from [`ActionRecorder::finish`] rather than
    /// relying on a debug-only assertion.
    InvalidRecord(RecordValidationError),
    LimitExceeded(architectura_core::LimitExceeded),
}

impl fmt::Display for RecordBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedControlEffect => {
                f.write_str("control effect is newer than archsem-record")
            }
            Self::UnsupportedTarget => f.write_str("control target is newer than archsem-record"),
            Self::InvalidSemanticSite(error) => {
                write!(f, "invalid semantic-program site: {error}")
            }
            Self::InvalidControl(error) => write!(f, "invalid control record: {error}"),
            Self::InvalidRecord(error) => write!(f, "invalid instruction record: {error}"),
            Self::LimitExceeded(error) => write!(f, "control record exceeds limits: {error}"),
        }
    }
}

impl std::error::Error for RecordBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSemanticSite(error) => Some(error),
            Self::InvalidControl(error) => Some(error),
            Self::InvalidRecord(error) => Some(error),
            Self::LimitExceeded(error) => Some(error),
            Self::UnsupportedControlEffect | Self::UnsupportedTarget => None,
        }
    }
}

/// Structural error in an instruction event stream.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RecordValidationError {
    LimitExceeded(architectura_core::LimitExceeded),
    InvalidFidelity(architectura_core::FidelityValidationError),
    InvalidSemanticSite {
        index: usize,
        error: SemanticSiteError,
    },
    DuplicateSemanticSite {
        index: usize,
    },
    SemanticSiteOutOfBounds {
        event: EventId,
        site: SemanticSiteId,
        site_count: usize,
    },
    InvalidOpaqueDescriptor {
        event: EventId,
        error: OpaqueValidationError,
    },
    DuplicateOpaqueExecution {
        event: EventId,
        execution: OpaqueExecutionId,
    },
    NonMonotonicOpaqueExecution {
        event: EventId,
        previous: OpaqueExecutionId,
        current: OpaqueExecutionId,
    },
    OpaqueOutputArityMismatch {
        event: EventId,
        declared: usize,
        actual: usize,
    },
    InvalidAction {
        event: EventId,
        error: RecordedActionValidationError,
    },
    InvalidControl {
        event: EventId,
        error: RecordedControlValidationError,
    },
    InvalidTerminalValue {
        event: EventId,
        error: RecordedActionValidationError,
    },
    NonDenseOrdinal {
        index: usize,
        expected: u64,
        actual: u64,
    },
    DuplicateEventId(EventId),
    TerminalCount(usize),
    TerminalNotLast,
}

impl fmt::Display for RecordValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(f, "instruction record exceeds limits: {error}"),
            Self::InvalidFidelity(error) => {
                write!(f, "invalid semantic-fidelity declaration: {error}")
            }
            Self::InvalidSemanticSite { index, error } => {
                write!(f, "invalid semantic site {index}: {error}")
            }
            Self::DuplicateSemanticSite { index } => {
                write!(f, "semantic site {index} duplicates an earlier table entry")
            }
            Self::SemanticSiteOutOfBounds {
                event,
                site,
                site_count,
            } => write!(
                f,
                "event {event:?} references semantic site {site:?}, but the table has {site_count} entries"
            ),
            Self::InvalidOpaqueDescriptor { event, error } => {
                write!(f, "invalid opaque descriptor at {event:?}: {error}")
            }
            Self::DuplicateOpaqueExecution { event, execution } => write!(
                f,
                "opaque execution {execution:?} is duplicated at {event:?}"
            ),
            Self::NonMonotonicOpaqueExecution {
                event,
                previous,
                current,
            } => write!(
                f,
                "opaque execution {current:?} at {event:?} does not follow {previous:?}"
            ),
            Self::OpaqueOutputArityMismatch {
                event,
                declared,
                actual,
            } => write!(
                f,
                "opaque action at {event:?} has {actual} outputs but declares {declared}"
            ),
            Self::InvalidAction { event, error } => {
                write!(f, "invalid action at {event:?}: {error}")
            }
            Self::InvalidControl { event, error } => {
                write!(f, "invalid terminal control at {event:?}: {error}")
            }
            Self::InvalidTerminalValue { event, error } => {
                write!(f, "invalid terminal value at {event:?}: {error}")
            }
            Self::NonDenseOrdinal {
                index,
                expected,
                actual,
            } => write!(
                f,
                "event at index {index} has ordinal {actual}, expected {expected}"
            ),
            Self::DuplicateEventId(id) => write!(f, "duplicate instruction-local event ID {id:?}"),
            Self::TerminalCount(count) => {
                write!(
                    f,
                    "instruction record has {count} terminal events, expected one"
                )
            }
            Self::TerminalNotLast => f.write_str("instruction terminal event is not last"),
        }
    }
}

impl std::error::Error for RecordValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::InvalidFidelity(error) => Some(error),
            Self::InvalidSemanticSite { error, .. } => Some(error),
            Self::InvalidOpaqueDescriptor { error, .. } => Some(error),
            Self::InvalidAction { error, .. } => Some(error),
            Self::InvalidControl { error, .. } => Some(error),
            Self::InvalidTerminalValue { error, .. } => Some(error),
            Self::DuplicateSemanticSite { .. }
            | Self::SemanticSiteOutOfBounds { .. }
            | Self::DuplicateOpaqueExecution { .. }
            | Self::NonMonotonicOpaqueExecution { .. }
            | Self::OpaqueOutputArityMismatch { .. }
            | Self::NonDenseOrdinal { .. }
            | Self::DuplicateEventId(_)
            | Self::TerminalCount(_)
            | Self::TerminalNotLast => None,
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for RecordedInstruction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(default)]
            semantic_fidelity: SemanticFidelity,
            #[serde(default)]
            semantic_sites: Vec<SemanticSite>,
            events: Vec<RecordedEvent>,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::try_from_parts(wire.events, wire.semantic_fidelity, wire.semantic_sites)
            .map_err(serde::de::Error::custom)
    }
}

/// Width-conversion kind for [`SemanticAction::Convert`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ConvertKind {
    Zext,
    Sext,
    Trunc,
}

/// The recording emitter.
#[derive(Default)]
pub struct ActionRecorder {
    /// Compatibility view used by existing tests and lightweight consumers.
    /// New serialized consumers should call [`ActionRecorder::finish`] and use
    /// the resulting event-wrapped [`RecordedInstruction`]. Mutating this view
    /// does not alter the canonical events captured at emission time.
    pub actions: Vec<SemanticAction>,
    pending_events: Vec<(EventId, Option<SemanticSiteId>, SemanticAction)>,
    semantic_sites: Vec<SemanticSite>,
    semantic_site_ids: HashMap<SemanticSite, SemanticSiteId>,
    current_semantic_site: Option<SemanticSite>,
    semantic_site_stack: Vec<Option<SemanticSite>>,
    terminal_semantic_site: Option<SemanticSite>,
    semantic_site_error: Option<SemanticSiteError>,
    next_temp: u32,
    next_opaque_execution: u32,
    semantic_fidelity: SemanticFidelity,
    suppress_implicit_control_transfer_stack_effects: bool,
    flag_demand: FlagDemand,
    opaque_expansion: architectura_core::OpaqueExpansion,
    segmentation_model: architectura_core::SegmentationModel,
}

impl ActionRecorder {
    pub fn new() -> Self {
        ActionRecorder::default()
    }

    /// Narrow the status flags the next lifted instruction must produce.
    ///
    /// The recorder is a faithful witness of whatever the lift emitted; with a
    /// narrowed demand that is the consumer-narrowed program, not the full
    /// architectural flag effect. The default is [`FlagDemand::ALL`].
    pub fn set_flag_demand(&mut self, demand: FlagDemand) {
        self.flag_demand = demand;
    }

    /// Expand AES/SHA and/or x87 math opaques into authored IR on the next lift.
    pub fn set_opaque_expansion(&mut self, expansion: architectura_core::OpaqueExpansion) {
        self.opaque_expansion = expansion;
    }

    /// Select the segmentation model for subsequent lifts.
    pub fn set_segmentation_model(&mut self, model: architectura_core::SegmentationModel) {
        self.segmentation_model = model;
    }

    /// Actions emitted so far, in emission order.
    ///
    /// This is the read-only form of the compatibility [`Self::actions`] view.
    /// Canonical consumers should still prefer [`Self::finish`].
    pub fn actions(&self) -> &[SemanticAction] {
        &self.actions
    }

    /// Configure this recorder for a consumer that will materialize implicit
    /// control-transfer stack effects in its native control instruction.
    pub fn suppress_implicit_control_transfer_stack_effects(&mut self, suppress: bool) {
        self.suppress_implicit_control_transfer_stack_effects = suppress;
    }

    fn fresh(&mut self) -> u32 {
        let t = self.next_temp;
        self.next_temp += 1;
        t
    }

    fn record(&mut self, action: SemanticAction) {
        let id = EventId(self.pending_events.len() as u64);
        let semantic_site = self
            .current_semantic_site
            .clone()
            .map(|site| self.intern_semantic_site(site));
        self.actions.push(action.clone());
        self.pending_events.push((id, semantic_site, action));
    }

    fn intern_semantic_site(&mut self, site: SemanticSite) -> SemanticSiteId {
        if let Some(id) = self.semantic_site_ids.get(&site) {
            return *id;
        }
        let id = SemanticSiteId(
            u32::try_from(self.semantic_sites.len())
                .expect("instruction-local semantic-site table overflow"),
        );
        self.semantic_sites.push(site.clone());
        self.semantic_site_ids.insert(site, id);
        id
    }

    /// Finish one instruction by materializing the returned control effect as
    /// the sole final event.
    ///
    /// Control flow is returned by handlers rather than emitted through
    /// [`IrEmitter`], so callers must pass that return value here. Consuming the
    /// recorder prevents a second terminal from being appended accidentally.
    pub fn finish<C>(mut self, control: C) -> Result<RecordedInstruction, RecordBuildError>
    where
        C: TryInto<RecordedControlEffect, Error = RecordBuildError>,
    {
        if let Some(error) = self.semantic_site_error.take() {
            return Err(RecordBuildError::InvalidSemanticSite(error));
        }
        let terminal_site = self
            .terminal_semantic_site
            .take()
            .map(|site| self.intern_semantic_site(site));
        let terminal_ordinal = self.pending_events.len() as u64;
        let terminal_id = EventId(self.pending_events.len() as u64);
        let mut events = Vec::with_capacity(self.pending_events.len() + 1);
        events.extend(self.pending_events.into_iter().enumerate().map(
            |(ordinal, (id, semantic_site, action))| RecordedEvent {
                id,
                ordinal: ordinal as u64,
                semantic_site,
                kind: RecordedEventKind::Action(Box::new(action)),
            },
        ));
        events.push(RecordedEvent {
            id: terminal_id,
            ordinal: terminal_ordinal,
            semantic_site: terminal_site,
            kind: RecordedEventKind::Terminal(Box::new(control.try_into()?)),
        });
        let instruction = RecordedInstruction {
            semantic_fidelity: self.semantic_fidelity,
            semantic_sites: self.semantic_sites,
            events,
        };
        instruction
            .validate()
            .map_err(RecordBuildError::InvalidRecord)?;
        Ok(instruction)
    }
}

impl IrEmitter for ActionRecorder {
    type Value = ValueRef;

    fn opaque_expansion(&self) -> architectura_core::OpaqueExpansion {
        self.opaque_expansion
    }
    fn segmentation_model(&self) -> architectura_core::SegmentationModel {
        self.segmentation_model
    }
    fn flag_demand(&self) -> FlagDemand {
        self.flag_demand
    }

    fn materialize_implicit_control_transfer_stack_effect(
        &self,
        _effect: ImplicitControlTransferStackEffect,
    ) -> bool {
        !self.suppress_implicit_control_transfer_stack_effects
    }

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        // Records preserve each complete request for downstream binding.
        Ok(())
    }

    fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.semantic_site_stack.clear();
        self.current_semantic_site = site.and_then(|site| {
            let site = site.to_owned();
            match site.validate_with_limits(&ResourceLimits::STANDARD) {
                Ok(()) => Some(site),
                Err(error) => {
                    self.semantic_site_error.get_or_insert(error);
                    None
                }
            }
        });
    }

    fn push_semantic_site_refinement(&mut self, refinement: SemanticSiteRefinement) {
        self.semantic_site_stack
            .push(self.current_semantic_site.clone());
        let current = self.current_semantic_site.clone();
        self.current_semantic_site = current.as_ref().and_then(|site| {
            match site.try_refine(refinement, &ResourceLimits::STANDARD) {
                Ok(site) => Some(site),
                Err(error) => {
                    self.semantic_site_error.get_or_insert(error);
                    None
                }
            }
        });
    }

    fn pop_semantic_site_refinement(&mut self) {
        if let Some(parent) = self.semantic_site_stack.pop() {
            self.current_semantic_site = parent;
        }
    }

    fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.terminal_semantic_site = site.and_then(|site| {
            let site = site.to_owned();
            match site.validate_with_limits(&ResourceLimits::STANDARD) {
                Ok(()) => Some(site),
                Err(error) => {
                    self.semantic_site_error.get_or_insert(error);
                    None
                }
            }
        });
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn preserves_requirements(&self) -> bool {
        true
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
        // The recorder retains the descriptor as one ordered intrinsic action.
        Ok(())
    }
    fn preflight_atomic_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_fence_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_reservation_clear(
        &self,
        _reservation: architectura_core::ReservationId,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_guest_atomicity(
        &self,
        _policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn clear_reservation(&mut self, reservation: architectura_core::ReservationId) {
        self.record(SemanticAction::ClearReservation { reservation });
    }

    fn preflight_recompilation_disposition(
        &self,
        disposition: RecompilationDisposition,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if disposition.requires_rejection() {
            return Err(architectura_core::BackendCapabilityError::new(
                "recompilation disposition",
            ));
        }
        Ok(())
    }

    fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        self.semantic_fidelity = fidelity;
    }

    fn temp(&mut self, bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Temp { dst, bits });
        ValueRef::Temp(dst)
    }
    fn choice(&mut self, request: ChoiceRequest) -> ValueRef {
        let id = ChoiceId(self.fresh());
        let spec: RecordedChoiceSpec = request.materialize(id).into();
        self.record(SemanticAction::Choice { spec: spec.clone() });
        ValueRef::Choice(spec)
    }
    fn imm(&mut self, value: u64, bits: u16) -> ValueRef {
        ValueRef::Imm {
            value: value & low_mask(bits),
            bits,
        }
    }
    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> ValueRef {
        let count = usize::from(bits).div_ceil(64);
        let mut limbs = limbs.iter().copied().take(count).collect::<Vec<_>>();
        limbs.resize(count, 0);
        if bits != 0
            && !bits.is_multiple_of(64)
            && let Some(high) = limbs.last_mut()
        {
            *high &= low_mask(bits % 64);
        }
        ValueRef::WideImm { limbs, bits }
    }
    fn reg(&mut self, reg: RegisterDesc) -> ValueRef {
        ValueRef::Reg(reg)
    }

    fn binop(&mut self, op: BinOp, a: ValueRef, b: ValueRef, bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        });
        ValueRef::Temp(dst)
    }
    fn unop(&mut self, op: UnOp, a: ValueRef, bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::UnOp { dst, op, a, bits });
        ValueRef::Temp(dst)
    }
    fn compare(&mut self, op: CmpOp, a: ValueRef, b: ValueRef) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Compare { dst, op, a, b });
        ValueRef::Temp(dst)
    }

    fn zext(&mut self, value: ValueRef, to_bits: u16) -> ValueRef {
        self.convert(ConvertKind::Zext, value, to_bits)
    }
    fn sext(&mut self, value: ValueRef, to_bits: u16) -> ValueRef {
        self.convert(ConvertKind::Sext, value, to_bits)
    }
    fn trunc(&mut self, value: ValueRef, to_bits: u16) -> ValueRef {
        self.convert(ConvertKind::Trunc, value, to_bits)
    }

    fn load(&mut self, addr: ValueRef, request: MemoryAccessRequest) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Load { dst, addr, request });
        ValueRef::Temp(dst)
    }
    fn load_cond(
        &mut self,
        addr: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    ) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::LoadCond {
            dst,
            addr,
            cond,
            request,
        });
        ValueRef::Temp(dst)
    }
    fn preflight_fault_reporting_load(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn load_try(
        &mut self,
        addr: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    ) -> (ValueRef, ValueRef) {
        let dst = self.fresh();
        let fault = self.fresh();
        self.record(SemanticAction::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request,
        });
        (ValueRef::Temp(dst), ValueRef::Temp(fault))
    }

    fn store(&mut self, addr: ValueRef, value: ValueRef, request: MemoryAccessRequest) {
        self.record(SemanticAction::Store {
            addr,
            value,
            request,
        });
    }
    fn store_cond(
        &mut self,
        addr: ValueRef,
        value: ValueRef,
        cond: ValueRef,
        request: MemoryAccessRequest,
    ) {
        self.record(SemanticAction::StoreCond {
            addr,
            value,
            cond,
            request,
        });
    }

    fn probe_write(
        &mut self,
        addr: ValueRef,
        cond: Option<ValueRef>,
        request: MemoryAccessRequest,
    ) {
        self.record(SemanticAction::ProbeWrite {
            addr,
            cond,
            request,
        });
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: ValueRef) {
        self.record(SemanticAction::WriteReg {
            reg,
            value,
            policy: RegisterWritePolicy::Default,
        });
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: ValueRef,
        cond: ValueRef,
        policy: RegisterWritePolicy,
    ) {
        self.record(SemanticAction::WriteRegCond {
            reg,
            value,
            cond,
            policy,
        });
    }

    fn write_reg_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: ValueRef,
        policy: RegisterWritePolicy,
    ) {
        self.record(SemanticAction::WriteReg { reg, value, policy });
    }

    fn declare_indexed_register_read(&mut self, bank: IndexedRegisterBank, index: ValueRef) {
        self.record(SemanticAction::IndexedRegisterRead { bank, index });
    }

    fn declare_indexed_register_write(
        &mut self,
        bank: IndexedRegisterBank,
        index: ValueRef,
        value: ValueRef,
    ) {
        self.record(SemanticAction::IndexedRegisterWrite { bank, index, value });
    }

    fn select(&mut self, cond: ValueRef, if_true: ValueRef, if_false: ValueRef) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Select {
            dst,
            cond,
            if_true,
            if_false,
        });
        ValueRef::Temp(dst)
    }
    fn lut(&mut self, idx: ValueRef, table: &[u8], bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Lut {
            dst,
            idx,
            table: table.to_vec(),
            bits,
        });
        ValueRef::Temp(dst)
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[ValueRef],
    ) -> smallvec::SmallVec<[ValueRef; 4]> {
        descriptor
            .validate(args.len())
            .expect("opaque descriptor must validate before recorder mutation");
        let execution = OpaqueExecutionId(self.next_opaque_execution);
        let next = self
            .next_opaque_execution
            .checked_add(1)
            .expect("opaque execution identity overflow");
        let dsts: Vec<u32> = descriptor.outputs.iter().map(|_| self.fresh()).collect();
        let outputs = dsts
            .iter()
            .map(|&destination| ValueRef::Temp(destination))
            .collect();
        self.next_opaque_execution = next;
        if dsts.len() <= 1 {
            self.record(SemanticAction::Intrinsic {
                execution,
                descriptor,
                dst: dsts.first().copied(),
                args: args.to_vec(),
            });
        } else {
            self.record(SemanticAction::IntrinsicMulti {
                execution,
                descriptor,
                dsts,
                args: args.to_vec(),
            });
        }
        outputs
    }

    fn fault(&mut self, kind: FaultKind) {
        self.record(SemanticAction::Fault { kind: kind.into() });
    }

    fn set_transaction_model(&mut self, model: TransactionModel) {
        self.record(SemanticAction::Transaction { model });
    }

    fn set_progress_model(&mut self, model: ProgressModel) {
        self.record(SemanticAction::Progress { model });
    }

    fn commit_effects(&mut self) {
        self.record(SemanticAction::Commit);
    }

    fn trap_if(&mut self, cond: ValueRef, kind: FaultKind) {
        self.record(SemanticAction::TrapIf {
            cond,
            kind: kind.into(),
        });
    }

    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn trap_if_with_error_code(&mut self, cond: ValueRef, kind: FaultKind, error_code: ValueRef) {
        self.record(SemanticAction::TrapIfWithErrorCode {
            cond,
            kind: kind.into(),
            error_code,
        });
    }

    fn require(&mut self, pred: ValueRef, reason: &'static str) {
        self.record(SemanticAction::Require {
            pred,
            reason: Cow::Borrowed(reason),
        });
    }

    fn load_exclusive(&mut self, addr: ValueRef, event: MemoryEventContract<ValueRef>) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::LoadExcl { dst, addr, event });
        ValueRef::Temp(dst)
    }
    fn store_exclusive(
        &mut self,
        addr: ValueRef,
        value: ValueRef,
        event: MemoryEventContract<ValueRef>,
    ) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::StoreExcl {
            dst,
            addr,
            value,
            event,
        });
        ValueRef::Temp(dst)
    }

    fn fp_binop(&mut self, op: FpOp, a: ValueRef, b: ValueRef, bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::FpBinOp {
            dst,
            op,
            a,
            b,
            bits,
        });
        ValueRef::Temp(dst)
    }

    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: ValueRef,
        value: ValueRef,
        event: MemoryEventContract<ValueRef>,
    ) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::AtomicRmw {
            dst,
            op,
            addr,
            value,
            event,
        });
        ValueRef::Temp(dst)
    }

    fn fence(&mut self, request: FenceRequest) {
        self.record(SemanticAction::Fence { request });
    }

    fn atomic_cmpxchg(
        &mut self,
        addr: ValueRef,
        expected: ValueRef,
        desired: ValueRef,
        event: MemoryEventContract<ValueRef>,
    ) -> (ValueRef, ValueRef) {
        let old = self.fresh();
        let ok = self.fresh();
        self.record(SemanticAction::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event,
        });
        (ValueRef::Temp(old), ValueRef::Temp(ok))
    }
}

impl ActionRecorder {
    fn convert(&mut self, kind: ConvertKind, a: ValueRef, to_bits: u16) -> ValueRef {
        let dst = self.fresh();
        self.record(SemanticAction::Convert {
            dst,
            kind,
            a,
            to_bits,
        });
        ValueRef::Temp(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{
        AnnulRule, ChoiceAlternative, ChoiceTemplate, OpaqueIntrinsicSpecRef, ResourceLimits,
        Target,
    };

    #[test]
    fn semantic_sites_are_interned_per_event_and_terminal() {
        let identity = architectura_core::SemanticProgramIdentityRef::try_new(
            "record.provenance",
            architectura_core::SemanticProgramRevision::new(2),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let action_path = [architectura_core::SemanticPathElement::Op(0)];
        let terminal_path = [architectura_core::SemanticPathElement::Op(1)];
        let action_site = architectura_core::SemanticSiteRef::try_new(
            identity,
            &action_path,
            Some(architectura_core::SemanticOperandSite::new(
                0,
                architectura_core::SemanticOperandRole::Read,
            )),
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let terminal_site = architectura_core::SemanticSiteRef::try_new(
            identity,
            &terminal_path,
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();

        let mut recorder = ActionRecorder::new();
        recorder.set_semantic_site(Some(action_site));
        let left = recorder.imm(1, 8);
        let right = recorder.imm(2, 8);
        let _ = recorder.binop(BinOp::Add, left, right, 8);
        recorder.set_semantic_site(None);
        recorder.set_terminal_semantic_site(Some(terminal_site));
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        assert_eq!(instruction.semantic_sites().len(), 2);
        assert_eq!(
            instruction.events()[0].semantic_site,
            Some(SemanticSiteId(0))
        );
        assert_eq!(
            instruction.events()[1].semantic_site,
            Some(SemanticSiteId(1))
        );
        assert_eq!(
            instruction
                .semantic_site(instruction.events()[0].semantic_site.unwrap())
                .unwrap()
                .operand()
                .unwrap()
                .role(),
            architectura_core::SemanticOperandRole::Read
        );
        assert_eq!(
            instruction
                .semantic_site(instruction.events()[1].semantic_site.unwrap())
                .unwrap()
                .path(),
            terminal_path
        );
        instruction.validate().unwrap();

        #[cfg(feature = "serde")]
        {
            let encoded = serde_json::to_string(&instruction).unwrap();
            let decoded: RecordedInstruction = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, instruction);
        }
    }

    #[test]
    fn default_vector_expansion_refines_each_raw_event_lane_and_restores_parent() {
        let identity = architectura_core::SemanticProgramIdentityRef::try_new(
            "record.vector-refinement",
            architectura_core::SemanticProgramRevision::new(1),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let path = [architectura_core::SemanticPathElement::Op(3)];
        let parent = architectura_core::SemanticSiteRef::try_new(
            identity,
            &path,
            Some(architectura_core::SemanticOperandSite::new(
                0,
                architectura_core::SemanticOperandRole::Write,
            )),
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();

        let mut recorder = ActionRecorder::new();
        let left = recorder.imm(0x0102, 16);
        let right = recorder.imm(0x0304, 16);
        recorder.set_semantic_site(Some(parent));
        let _vector = recorder.vec_binop(BinOp::Add, left, right, 8, 2);
        let after_left = recorder.imm(7, 8);
        let after_right = recorder.imm(8, 8);
        let _after = recorder.binop(BinOp::Xor, after_left, after_right, 8);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        let action_events: Vec<_> = instruction
            .events()
            .iter()
            .filter(|event| matches!(event.kind, RecordedEventKind::Action(_)))
            .collect();
        // Immediate values are embedded by this recorder. Every raw vector
        // action therefore has one exact lane, and the final scalar action
        // proves that the parent scope was restored.
        let authored: Vec<_> = action_events
            .iter()
            .map(|event| {
                event
                    .semantic_site
                    .and_then(|site| instruction.semantic_site(site))
                    .expect("authored vector events retain semantic sites")
            })
            .collect();
        assert_eq!(authored.last().unwrap().lane(), None);
        assert!(authored.iter().any(|site| site.lane() == Some(0)));
        assert!(authored.iter().any(|site| site.lane() == Some(1)));
        assert!(authored[..authored.len() - 1]
            .iter()
            .all(|site| site.lane().is_some()));
        assert!(authored.iter().all(|site| {
            site.operand()
                == Some(architectura_core::SemanticOperandSite::new(
                    0,
                    architectura_core::SemanticOperandRole::Write,
                ))
        }));
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn refinement_guard_restores_on_unwind_and_root_reset_invalidates_saved_scopes() {
        let identity = architectura_core::SemanticProgramIdentityRef::try_new(
            "record.refinement-cleanup",
            architectura_core::SemanticProgramRevision::new(1),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let path = [architectura_core::SemanticPathElement::Op(0)];
        let parent = architectura_core::SemanticSiteRef::try_new(
            identity,
            &path,
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();

        let mut recorder = ActionRecorder::new();
        recorder.set_semantic_site(Some(parent));
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            recorder.with_semantic_site_refinement(
                architectura_core::SemanticSiteRefinement::new().with_lane(9),
                |_emitter| panic!("injected nested-emission failure"),
            );
        }));
        assert!(unwind.is_err());
        let restored_left = recorder.imm(1, 8);
        let restored_right = recorder.imm(2, 8);
        let _restored = recorder.binop(BinOp::Add, restored_left, restored_right, 8);

        recorder.push_semantic_site_refinement(
            architectura_core::SemanticSiteRefinement::new().with_lane(7),
        );
        recorder.set_semantic_site(None);
        recorder.pop_semantic_site_refinement();
        let cleared_left = recorder.imm(3, 8);
        let cleared_right = recorder.imm(4, 8);
        let _cleared = recorder.binop(BinOp::Add, cleared_left, cleared_right, 8);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        let actions: Vec<_> = instruction
            .events()
            .iter()
            .filter(|event| matches!(event.kind, RecordedEventKind::Action(_)))
            .collect();
        let restored_site = actions[0]
            .semantic_site
            .and_then(|site| instruction.semantic_site(site))
            .unwrap();
        assert_eq!(restored_site, &parent.to_owned());
        assert_eq!(actions[1].semantic_site, None);
    }

    #[test]
    fn conditional_register_writes_retain_guard_policy_and_validate_widths() {
        for policy in [
            RegisterWritePolicy::Default,
            RegisterWritePolicy::Merge,
            RegisterWritePolicy::ZeroUpper,
        ] {
            let mut recorder = ActionRecorder::new();
            assert!(recorder.preserves_guarded_register_writes());
            let reg = RegisterDesc::physical(0, 0, 32);
            let value = recorder.imm(7, 32);
            let cond = recorder.imm(0, 1);
            recorder.write_reg_cond_with_policy(reg, value.clone(), cond.clone(), policy);
            assert!(
                matches!(&recorder.actions[0], SemanticAction::WriteRegCond { reg: target, value: data, cond: predicate, policy: retained } if *target == reg && *data == value && *predicate == cond && *retained == policy)
            );
            recorder
                .finish(ControlEffect::FallThrough)
                .unwrap()
                .validate()
                .unwrap();

            let mut malformed = ActionRecorder::new();
            let value = malformed.imm(7, 32);
            let predicate = malformed.imm(0, 8);
            malformed.write_reg_cond_with_policy(reg, value, predicate, policy);
            assert!(malformed.finish(ControlEffect::FallThrough).is_err());
        }
    }

    #[test]
    fn multi_output_opaque_is_one_recorded_execution() {
        let descriptor = OpaqueIntrinsicSpecRef::pure("record.multi")
            .materialize_with_limits(&[32], &[16, 64], &ResourceLimits::STANDARD)
            .unwrap();
        let mut recorder = ActionRecorder::new();
        let argument = recorder.imm(7, 32);
        let outputs = recorder.opaque_intrinsic(descriptor, std::slice::from_ref(&argument));

        assert_eq!(outputs.len(), 2);
        assert_eq!(recorder.actions.len(), 1);
        assert!(matches!(
            recorder.actions.as_slice(),
            [SemanticAction::IntrinsicMulti {
                execution: OpaqueExecutionId(0),
                descriptor,
                dsts,
                args,
            }] if descriptor.identity.name == "record.multi"
                && dsts.len() == 2
                && args == &[argument]
        ));
    }

    #[test]
    fn choices_use_fresh_produced_value_identities_and_remain_stable_at_uses() {
        let mut recorder = ActionRecorder::new();
        let first = recorder.choice(ChoiceTemplate::unspecified().resolve(32));
        let first_use = first.clone();
        let opaque = recorder.temp(32);
        let second = recorder.choice(ChoiceTemplate::unspecified().resolve(32));

        assert_eq!(first_use, first);
        assert!(matches!(
            first,
            ValueRef::Choice(RecordedChoiceSpec {
                id: ChoiceId(0),
                request: RecordedChoiceRequest {
                    bits: 32,
                    kind: ChoiceKind::Unspecified,
                    scope: ChoiceScope::ProducedValue,
                    correlation: None,
                    domain: RecordedChoiceDomain::Any,
                },
            })
        ));
        assert_eq!(opaque, ValueRef::Temp(1));
        assert!(matches!(
            second,
            ValueRef::Choice(RecordedChoiceSpec {
                id: ChoiceId(2),
                ..
            })
        ));
        assert!(matches!(
            recorder.actions.as_slice(),
            [
                SemanticAction::Choice {
                    spec: RecordedChoiceSpec {
                        id: ChoiceId(0),
                        ..
                    }
                },
                SemanticAction::Temp { dst: 1, bits: 32 },
                SemanticAction::Choice {
                    spec: RecordedChoiceSpec {
                        id: ChoiceId(2),
                        ..
                    }
                }
            ]
        ));
    }

    #[test]
    fn signed_immediates_sign_extend_beyond_sixty_four_bits() {
        let mut recorder = ActionRecorder::new();
        assert_eq!(
            recorder.imm_signed(-1, 128),
            ValueRef::WideImm {
                limbs: vec![u64::MAX, u64::MAX],
                bits: 128,
            }
        );
        assert_eq!(
            recorder.imm_signed(7, 128),
            ValueRef::WideImm {
                limbs: vec![7, 0],
                bits: 128,
            }
        );
    }

    #[test]
    fn recorded_choice_domains_own_all_borrowed_core_data() {
        static FIRST: &[u64] = &[0x0123_4567_89ab_cdef, 0x55aa];
        static SECOND: &[u64] = &[7];
        static ALTERNATIVES: &[ChoiceAlternative] = &[
            ChoiceAlternative::new(FIRST),
            ChoiceAlternative::new(SECOND),
        ];

        let mut recorder = ActionRecorder::new();
        let value = recorder.choice(
            ChoiceTemplate::new(
                ChoiceKind::ConstrainedUnpredictable,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::Finite(ALTERNATIVES),
            )
            .resolve(80),
        );

        let ValueRef::Choice(spec) = value else {
            panic!("choice was not preserved as a recorded choice");
        };
        assert_eq!(
            spec.request.domain,
            RecordedChoiceDomain::Finite(vec![
                RecordedChoiceAlternative {
                    limbs: FIRST.to_vec(),
                },
                RecordedChoiceAlternative {
                    limbs: SECOND.to_vec(),
                },
            ])
        );
    }

    #[test]
    fn finish_numbers_actions_and_materializes_exactly_one_final_terminal() {
        let mut recorder = ActionRecorder::new();
        let choice = recorder.choice(architectura_core::ChoiceTemplate::unspecified().resolve(32));
        let one = recorder.imm(1, 32);
        let sum = recorder.binop(BinOp::Add, choice.clone(), one, 32);
        let zero = recorder.imm(0, 32);
        let cond = recorder.compare(CmpOp::Ne, sum, zero);

        let instruction = recorder
            .finish(ControlEffect::Branch {
                cond: cond.clone(),
                taken: Target::direct(0x401000),
                fallthrough: 0x400004,
                delay_slots: 1,
                annul: AnnulRule::AnnulIfNotTaken,
            })
            .unwrap();

        assert_eq!(instruction.events().len(), 4);
        assert_eq!(
            instruction
                .events()
                .iter()
                .map(|event| (event.id, event.ordinal))
                .collect::<Vec<_>>(),
            vec![
                (EventId(0), 0),
                (EventId(1), 1),
                (EventId(2), 2),
                (EventId(3), 3)
            ]
        );
        assert!(matches!(
            &instruction.events()[1].kind,
            RecordedEventKind::Action(action)
                if matches!(
                    action.as_ref(),
                    SemanticAction::BinOp {
                        a: ValueRef::Choice(RecordedChoiceSpec {
                            id: ChoiceId(0),
                            ..
                        }),
                        ..
                    }
                )
        ));
        assert_eq!(instruction.semantic_actions().len(), 3);
        let RecordedControlEffect::Edges { kind, successors } = instruction.terminal() else {
            panic!("branch must record unified control edges")
        };
        assert_eq!(*kind, architectura_core::ControlEdgeKind::Branch);
        let [taken, fallthrough] = successors.as_slice() else {
            panic!("branch must retain taken and fallthrough successors")
        };
        assert_eq!(taken.role, architectura_core::ControlSuccessorRole::Taken);
        assert_eq!(taken.guard, RecordedControlGuard::When(cond.clone()));
        assert_eq!(
            taken.destination,
            RecordedControlDestination::Target(RecordedTarget::Direct(0x401000))
        );
        assert_eq!(
            taken.context,
            RecordedSuccessorContext::Next(architectura_core::DecodeTransitionIntent::Preserve)
        );
        assert_eq!(taken.schedule.delay_slots(), 1);
        assert_eq!(
            fallthrough.role,
            architectura_core::ControlSuccessorRole::NotTaken
        );
        assert_eq!(
            fallthrough.guard,
            RecordedControlGuard::Unless(cond.clone())
        );
        assert_eq!(
            fallthrough.destination,
            RecordedControlDestination::Target(RecordedTarget::Direct(0x400004))
        );
        assert_eq!(fallthrough.schedule.delay_slots(), 1);
        instruction.validate().unwrap();
    }

    #[test]
    fn terminal_trap_payloads_and_conditional_fallthrough_survive_recording() {
        let encoded_vector = architectura_core::TrapImmediate::try_new(
            architectura_core::TrapImmediateRole::Vector,
            0x81,
            8,
            architectura_core::TrapImmediateSource::EncodedOperand(0),
        )
        .unwrap();
        let trap = architectura_core::ControlTrap::new(
            FaultKind::software("INT"),
            architectura_core::TrapPayload::Immediate(encoded_vector),
        );
        let control: architectura_core::SemanticControl<ValueRef> =
            architectura_core::ControlTransfer::trap(trap, SemanticFidelity::UNKNOWN).unwrap();
        let recorded = ActionRecorder::new().finish(control).unwrap();
        let RecordedControlEffect::Edges { kind, successors } = recorded.terminal() else {
            panic!("INT must record unified control edges")
        };
        assert_eq!(*kind, architectura_core::ControlEdgeKind::Trap);
        let [successor] = successors.as_slice() else {
            panic!("INT must have one trap successor")
        };
        assert!(matches!(
            &successor.destination,
            RecordedControlDestination::Trap(RecordedTrap { kind, payload })
                if kind.name == "INT"
                    && *payload == architectura_core::TrapPayload::Immediate(encoded_vector)
        ));
        recorded.validate().unwrap();

        let mut recorder = ActionRecorder::new();
        let condition = recorder.imm(1, 1);
        let implicit_vector = architectura_core::TrapImmediate::try_new(
            architectura_core::TrapImmediateRole::Vector,
            4,
            8,
            architectura_core::TrapImmediateSource::Implicit,
        )
        .unwrap();
        let trap = architectura_core::ControlTrap::new(
            FaultKind::new("#OF", FaultTrigger::Overflow, FaultClass::Trap),
            architectura_core::TrapPayload::Immediate(implicit_vector),
        );
        let control = architectura_core::ControlTransfer::conditional_trap(
            condition.clone(),
            trap,
            architectura_core::ControlTarget::NextInstruction,
            architectura_core::DecodeTransitionIntent::Preserve,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let recorded = recorder.finish(control).unwrap();
        let RecordedControlEffect::Edges { kind, successors } = recorded.terminal() else {
            panic!("INTO must record unified control edges")
        };
        assert_eq!(*kind, architectura_core::ControlEdgeKind::ConditionalTrap);
        let [taken, fallthrough] = successors.as_slice() else {
            panic!("INTO must retain trap and fallthrough successors")
        };
        assert_eq!(taken.guard, RecordedControlGuard::When(condition.clone()));
        assert!(matches!(
            &taken.destination,
            RecordedControlDestination::Trap(RecordedTrap { kind, payload })
                if kind.name == "#OF"
                    && kind.trigger == FaultTrigger::Overflow
                    && kind.class == FaultClass::Trap
                    && *payload == architectura_core::TrapPayload::Immediate(implicit_vector)
        ));
        assert_eq!(fallthrough.guard, RecordedControlGuard::Unless(condition));
        assert_eq!(
            fallthrough.destination,
            RecordedControlDestination::Target(RecordedTarget::NextInstruction)
        );
        recorded.validate().unwrap();

        #[cfg(feature = "serde")]
        {
            let json = serde_json::to_string(&recorded).unwrap();
            let decoded: RecordedInstruction = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, recorded);
        }
    }

    #[test]
    fn compatibility_action_mutation_cannot_corrupt_canonical_events() {
        let mut recorder = ActionRecorder::new();
        recorder.commit_effects();
        recorder.actions.clear();

        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        assert!(matches!(
            &instruction.events()[0].kind,
            RecordedEventKind::Action(action)
                if matches!(action.as_ref(), SemanticAction::Commit)
        ));
        assert!(matches!(
            &instruction.events()[1].kind,
            RecordedEventKind::Terminal(control)
                if matches!(
                    control.as_ref(),
                    RecordedControlEffect::Edges { kind, successors }
                        if *kind == architectura_core::ControlEdgeKind::Fallthrough
                            && matches!(
                                successors.as_slice(),
                                [RecordedSuccessor {
                                    role: architectura_core::ControlSuccessorRole::Fallthrough,
                                    destination: RecordedControlDestination::Target(
                                        RecordedTarget::NextInstruction
                                    ),
                                    ..
                                }]
                            )
                )
        ));
    }

    #[test]
    fn source_fidelity_survives_record_finalization() {
        let fidelity = SemanticFidelity::exact(
            architectura_core::ObservableFacets::REGISTERS,
            architectura_core::DeterminismClass::Deterministic,
        )
        .with_evidence(architectura_core::ValidationEvidence::STATIC_VERIFICATION);
        let mut recorder = ActionRecorder::new();
        recorder.set_semantic_fidelity(fidelity);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        assert_eq!(instruction.semantic_fidelity(), fidelity);
        instruction.validate().unwrap();
    }

    #[test]
    fn finish_returns_a_typed_error_for_an_invalid_action_stream() {
        let mut recorder = ActionRecorder::new();
        recorder.fault(FaultKind::new(
            "record.finish-stop",
            FaultTrigger::Undefined,
            FaultClass::Fault,
        ));
        recorder.commit_effects();

        assert!(matches!(
            recorder.finish(ControlEffect::FallThrough),
            Err(RecordBuildError::InvalidRecord(
                RecordValidationError::InvalidAction {
                    error: RecordedActionValidationError::ActionAfterUnconditionalFault,
                    ..
                }
            ))
        ));
    }

    fn probe_request() -> MemoryAccessRequest {
        MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            architectura_core::MemoryEndian::Little,
        )
    }

    fn probe_action_error(
        cond: Option<u64>,
        request: MemoryAccessRequest,
    ) -> Option<RecordedActionValidationError> {
        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1000, 64);
        let cond = cond.map(|cond| recorder.imm(cond, 1));
        recorder.probe_write(address, cond, request);
        match recorder.finish(ControlEffect::FallThrough) {
            Ok(_) => None,
            Err(RecordBuildError::InvalidRecord(RecordValidationError::InvalidAction {
                error,
                ..
            })) => Some(error),
            Err(error) => panic!("unexpected record error: {error:?}"),
        }
    }

    #[test]
    fn write_probes_are_recorded_with_address_guard_and_request() {
        let guarded_request = probe_request().conventional_guarded_store();
        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1000, 64);
        let cond = recorder.imm(1, 1);
        recorder.probe_write(address.clone(), None, probe_request());
        recorder.probe_write(address.clone(), Some(cond.clone()), guarded_request.clone());
        assert_eq!(
            recorder.actions,
            [
                SemanticAction::ProbeWrite {
                    addr: address.clone(),
                    cond: None,
                    request: probe_request(),
                },
                SemanticAction::ProbeWrite {
                    addr: address,
                    cond: Some(cond),
                    request: guarded_request,
                },
            ]
        );
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        assert_eq!(
            instruction
                .semantic_actions()
                .filter(|action| matches!(action, SemanticAction::ProbeWrite { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn write_probe_validation_rejects_guard_and_width_mismatches() {
        assert!(probe_action_error(None, probe_request()).is_none());
        assert!(
            probe_action_error(Some(0), probe_request().conventional_guarded_store()).is_none()
        );
        assert!(matches!(
            probe_action_error(Some(1), probe_request()),
            Some(RecordedActionValidationError::MemoryGuardMismatch {
                action: "write probe",
                conditional: false,
            })
        ));
        assert!(matches!(
            probe_action_error(None, probe_request().conventional_guarded_store()),
            Some(RecordedActionValidationError::MemoryGuardMismatch {
                action: "write probe",
                conditional: true,
            })
        ));
        let mut narrow_address = probe_request();
        narrow_address.address_width_bits = 32;
        assert!(probe_action_error(None, narrow_address).is_some());

        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1000, 64);
        let wide_cond = recorder.imm(1, 8);
        recorder.probe_write(
            address,
            Some(wide_cond),
            probe_request().conventional_guarded_store(),
        );
        assert!(recorder.finish(ControlEffect::FallThrough).is_err());
    }

    #[test]
    fn requirements_are_recorded_with_their_reason_and_validated() {
        let mut recorder = ActionRecorder::new();
        assert!(recorder.preserves_requirements());
        let pred = recorder.imm(1, 1);
        recorder.require(pred.clone(), "record.requirement");
        assert!(matches!(
            recorder.actions.last(),
            Some(SemanticAction::Require { pred: recorded, reason })
                if *recorded == pred && reason == "record.requirement"
        ));
        recorder
            .finish(ControlEffect::FallThrough)
            .unwrap()
            .validate()
            .unwrap();

        // An empty reason names nothing.
        let mut recorder = ActionRecorder::new();
        let pred = recorder.imm(1, 1);
        recorder.require(pred, "");
        assert!(matches!(
            recorder.finish(ControlEffect::FallThrough),
            Err(RecordBuildError::InvalidRecord(
                RecordValidationError::InvalidAction {
                    error: RecordedActionValidationError::EmptyRequirementReason,
                    ..
                }
            ))
        ));

        // The predicate is one bit.
        let mut recorder = ActionRecorder::new();
        let pred = recorder.imm(1, 8);
        recorder.require(pred, "record.requirement");
        assert!(matches!(
            recorder.finish(ControlEffect::FallThrough),
            Err(RecordBuildError::InvalidRecord(
                RecordValidationError::InvalidAction { .. }
            ))
        ));
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::*;
    use architectura_core::{
        AlignmentUnit, AtomicAccess, AtomicDomain, AtomicGroupId, AtomicGroupMembership,
        AtomicInterleaving, AtomicScope, AtomicUnit, Atomicity, EvaluationStrictness,
        FalseGuardEffect, FalseLoadValue, GuardEvaluation, GuardPolicy, MayFaultPolicy,
        MemoryAccessClass, MemoryAlignment, MemoryBitPattern, MemoryEndian, MemoryOrdering,
        MemoryVolatility, ReservationAction, ReservationId, Target, TransferMask, TransferMaskUnit,
    };
    use serde_json::Value;

    fn json_round_trip(actions: &[SemanticAction]) -> Vec<SemanticAction> {
        let json = serde_json::to_string(actions).unwrap();
        serde_json::from_str(&json).unwrap()
    }

    fn checked_error(input: &[u8], limits: &ResourceLimits) -> RecordJsonLoadError {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            RecordedInstruction::from_json_slice_with_limits(input, limits)
        }))
        .expect("checked record decoding must not panic")
        .expect_err("hostile record must be rejected")
    }

    fn encode_wire(wire: &Value) -> Vec<u8> {
        serde_json::to_vec(wire).unwrap()
    }

    fn fallthrough_instruction() -> RecordedInstruction {
        ActionRecorder::new()
            .finish(ControlEffect::FallThrough)
            .unwrap()
    }

    fn branch_instruction() -> RecordedInstruction {
        let mut recorder = ActionRecorder::new();
        let condition = recorder.imm(1, 1);
        recorder
            .finish(ControlEffect::Branch {
                cond: condition,
                taken: Target::direct(0x2000),
                fallthrough: 0x1004,
                delay_slots: 0,
                annul: architectura_core::AnnulRule::None,
            })
            .unwrap()
    }

    fn switch_instruction() -> RecordedInstruction {
        let mut recorder = ActionRecorder::new();
        let selector = recorder.imm_wide(&[1, 2], 128);
        let case = architectura_core::ControlCaseConstant::try_new(
            128,
            &[1, 2],
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let control: architectura_core::SemanticControl<ValueRef> =
            architectura_core::ControlTransfer::switch(
                selector,
                vec![(
                    case,
                    architectura_core::ControlTarget::Direct(0x2000),
                    architectura_core::DecodeTransitionIntent::Preserve,
                )],
                (
                    architectura_core::ControlTarget::Direct(0x3000),
                    architectura_core::DecodeTransitionIntent::Preserve,
                ),
                SemanticFidelity::UNKNOWN,
                &ResourceLimits::STANDARD,
            )
            .unwrap();
        recorder.finish(control).unwrap()
    }

    fn site_wire() -> Value {
        let identity = architectura_core::SemanticProgramIdentity::try_new(
            "record.hostile-wire",
            architectura_core::SemanticProgramRevision::new(1),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let site = SemanticSite::try_new(
            identity,
            [architectura_core::SemanticPathElement::Op(0)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let mut wire = serde_json::to_value(fallthrough_instruction()).unwrap();
        wire["semantic_sites"] = serde_json::json!([site]);
        wire["events"][0]["semantic_site"] = serde_json::json!(0);
        let bytes = encode_wire(&wire);
        RecordedInstruction::from_json_slice(&bytes).expect("site fixture must be valid");
        wire
    }

    fn successors_mut(wire: &mut Value) -> &mut Vec<Value> {
        let events = wire["events"].as_array_mut().unwrap();
        let terminal = events.last_mut().unwrap();
        terminal["kind"]["Terminal"]["Edges"]["successors"]
            .as_array_mut()
            .unwrap()
    }

    fn append_action_kind(wire: &mut Value, kind: Value) {
        let events = wire["events"].as_array_mut().unwrap();
        let mut terminal = events.pop().expect("validated fixture has a terminal");
        let ordinal = u64::try_from(events.len()).unwrap();
        events.push(serde_json::json!({
            "id": ordinal,
            "ordinal": ordinal,
            "semantic_site": null,
            "kind": kind,
        }));
        terminal["id"] = serde_json::json!(ordinal + 1);
        terminal["ordinal"] = serde_json::json!(ordinal + 1);
        events.push(terminal);
    }

    fn first_event_kind(instruction: &RecordedInstruction) -> Value {
        serde_json::to_value(instruction).unwrap()["events"][0]["kind"].clone()
    }

    fn rich_guarded_request(false_load: FalseLoadValue) -> MemoryAccessRequest {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Vendor(0x55),
            48,
            128,
            8,
            MemoryEndian::Unknown,
        );
        // This fixture exercises preservation of an explicitly unresolved mask.
        // `Dynamic` would require a retained runtime mask operand, which the
        // ordinary guarded load/store action vocabulary does not carry.
        request.transfer_mask = TransferMask::Unknown {
            unit: TransferMaskUnit::Byte,
        };
        request.alignment = MemoryAlignment::AtLeast {
            boundary: 16,
            unit: AlignmentUnit::AddressableUnit,
        };
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::EvaluatedWhenFalse,
                data: EvaluationStrictness::Unknown,
            },
            false_effect: FalseGuardEffect::Unknown,
            false_load,
        };
        request.class = MemoryAccessClass::Vendor(0x66);
        request.volatility = MemoryVolatility::Unknown;
        request.may_fault = MayFaultPolicy::Unknown;
        request.ordering = MemoryOrdering::Unknown;
        request.atomicity = Atomicity::Atomic(AtomicAccess {
            unit: AtomicUnit::AddressableUnits(16),
            scope: AtomicScope::Custom(0x88),
            domain: AtomicDomain::Custom(0x99),
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(0x1234),
                member_index: 1,
                member_count: 3,
            }),
            interleaving: AtomicInterleaving::MembersMayInterleave,
        });
        request.reservation = ReservationAction::Unknown {
            reservation: Some(ReservationId(0x77)),
        };
        request.validate().unwrap();
        request
    }

    #[test]
    fn recorded_choice_round_trips_without_static_borrows() {
        static KNOWN_ZERO: &[u64] = &[0xf0, 0];
        static KNOWN_ONE: &[u64] = &[0x05, 1];

        let mut recorder = ActionRecorder::new();
        let choice = recorder.choice(
            architectura_core::ChoiceTemplate::new(
                ChoiceKind::ConstrainedUnpredictable,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::Masked {
                    known_zero: KNOWN_ZERO,
                    known_one: KNOWN_ONE,
                },
            )
            .resolve(80),
        );

        let json = serde_json::to_string(&choice).unwrap();
        let decoded: ValueRef = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, choice);
        assert_eq!(
            serde_json::to_value(&decoded).unwrap()["Choice"]["request"]["domain"],
            serde_json::json!({
                "Masked": {
                    "known_zero": [240, 0],
                    "known_one": [5, 1]
                }
            })
        );
    }

    #[test]
    fn requirement_actions_round_trip_with_owned_reasons() {
        let mut recorder = ActionRecorder::new();
        let pred = recorder.imm(1, 1);
        recorder.require(pred, "runtime.custom.requirement");
        let index = recorder
            .actions
            .iter()
            .position(|action| matches!(action, SemanticAction::Require { .. }))
            .unwrap();
        let wire = serde_json::to_value(&recorder.actions).unwrap();
        assert_eq!(
            wire[index]["Require"]["reason"],
            serde_json::json!("runtime.custom.requirement")
        );
        let decoded = json_round_trip(&recorder.actions);
        assert_eq!(decoded, recorder.actions);
        let SemanticAction::Require { reason, .. } = &decoded[index] else {
            panic!("decoded action was not a requirement");
        };
        assert!(matches!(reason, Cow::Owned(_)));
    }

    #[test]
    fn fault_actions_round_trip_with_owned_runtime_names() {
        let fault = FaultKind::new(
            "runtime.custom.fault",
            FaultTrigger::Alignment,
            FaultClass::Fault,
        );
        let trap = FaultKind::software("runtime.custom.trap");
        let mut recorder = ActionRecorder::new();
        recorder.fault(fault);
        let condition = recorder.imm(1, 1);
        recorder.trap_if(condition, trap);

        let wire = serde_json::to_value(&recorder.actions).unwrap();
        assert_eq!(
            wire[0]["Fault"]["kind"],
            serde_json::json!({
                "name": "runtime.custom.fault",
                "trigger": "Alignment",
                "class": "Fault"
            })
        );
        let decoded = json_round_trip(&recorder.actions);

        assert_eq!(decoded, recorder.actions);
        let SemanticAction::Fault { kind: recorded } = &recorder.actions[0] else {
            panic!("first recorded action was not a fault");
        };
        assert!(recorded.matches(fault));
        assert!(matches!(recorded.name, Cow::Borrowed(_)));

        let SemanticAction::Fault {
            kind: decoded_fault,
        } = &decoded[0]
        else {
            panic!("first decoded action was not a fault");
        };
        assert!(decoded_fault.matches(fault));
        assert!(matches!(decoded_fault.name, Cow::Owned(_)));

        let SemanticAction::TrapIf {
            kind: decoded_trap, ..
        } = &decoded[1]
        else {
            panic!("second decoded action was not a guarded fault");
        };
        assert!(decoded_trap.matches(trap));
        assert!(matches!(decoded_trap.name, Cow::Owned(_)));
    }

    #[test]
    fn event_ids_order_choice_identity_and_terminal_survive_json_round_trip() {
        let mut recorder = ActionRecorder::new();
        let fidelity = SemanticFidelity::exact(
            architectura_core::ObservableFacets::REGISTERS
                .union(architectura_core::ObservableFacets::MEMORY)
                .union(architectura_core::ObservableFacets::CONTROL),
            architectura_core::DeterminismClass::ArchitecturalChoice,
        )
        .with_choice_kinds(architectura_core::ChoiceKinds::ENVIRONMENT)
        .with_evidence(architectura_core::ValidationEvidence::STATIC_VERIFICATION);
        recorder.set_semantic_fidelity(fidelity);
        let choice = recorder.choice(
            architectura_core::ChoiceTemplate::new(
                ChoiceKind::Environment,
                ChoiceScope::ExecutionSession,
                Some(ChoiceKey(0x99)),
                ChoiceDomain::Any,
            )
            .resolve(64),
        );
        let mask = recorder.imm(0xff, 64);
        let masked = recorder.binop(BinOp::And, choice.clone(), mask, 64);
        let address = recorder.imm(0x1000, 64);
        recorder.store(
            address,
            masked,
            MemoryAccessRequest::new(
                architectura_core::AddrSpace::Data,
                64,
                64,
                8,
                architectura_core::MemoryEndian::Little,
            ),
        );
        let instruction = recorder
            .finish(ControlEffect::Jump {
                target: Target::indirect(choice),
            })
            .unwrap();

        let json = serde_json::to_string(&instruction).unwrap();
        let decoded: RecordedInstruction = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded, instruction);
        assert_eq!(decoded.semantic_fidelity(), fidelity);
        assert_eq!(
            decoded
                .events()
                .iter()
                .map(|event| (event.id, event.ordinal))
                .collect::<Vec<_>>(),
            vec![
                (EventId(0), 0),
                (EventId(1), 1),
                (EventId(2), 2),
                (EventId(3), 3)
            ]
        );
        assert!(matches!(
            decoded.terminal(),
            RecordedControlEffect::Edges { kind, successors }
                if *kind == architectura_core::ControlEdgeKind::Jump
                    && matches!(
                        successors.as_slice(),
                        [RecordedSuccessor {
                            role: architectura_core::ControlSuccessorRole::Transfer,
                            destination: RecordedControlDestination::Target(
                                RecordedTarget::Indirect(ValueRef::Choice(
                                    RecordedChoiceSpec {
                                        id: ChoiceId(0),
                                        ..
                                    }
                                ))
                            ),
                            context: RecordedSuccessorContext::Next(
                                architectura_core::DecodeTransitionIntent::Preserve
                            ),
                            ..
                        }]
                    )
        ));
    }

    #[test]
    fn guarded_register_records_round_trip_and_reject_hostile_predicates() {
        let mut recorder = ActionRecorder::new();
        let value = recorder.imm(7, 32);
        let predicate = recorder.imm(0, 1);
        recorder.write_reg_cond_with_policy(
            RegisterDesc::physical(0, 0, 32),
            value,
            predicate,
            RegisterWritePolicy::ZeroUpper,
        );
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        let json = serde_json::to_string(&instruction).unwrap();
        let decoded: RecordedInstruction = serde_json::from_str(&json).unwrap();
        assert_eq!(instruction, decoded);
        let mut wire = serde_json::to_value(&instruction).unwrap();
        wire["events"][0]["kind"]["Action"]["WriteRegCond"]["cond"]["Imm"]["bits"] =
            serde_json::json!(8);
        assert!(serde_json::from_value::<RecordedInstruction>(wire).is_err());
    }

    #[test]
    fn guarded_memory_requests_round_trip_without_dropping_metadata_or_ids() {
        let false_load = FalseLoadValue::Constant(
            MemoryBitPattern::new(128, &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]).unwrap(),
        );
        let load_request = rich_guarded_request(false_load);
        let store_request = rich_guarded_request(FalseLoadValue::NotApplicable);

        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1234, 48);
        let false_predicate = recorder.imm(0, 1);
        let value = recorder.imm_wide(&[0x55aa, 0x8000_0000_0000_0000], 128);
        let _ = recorder.load_cond(
            address.clone(),
            false_predicate.clone(),
            load_request.clone(),
        );
        recorder.store_cond(address, value, false_predicate, store_request.clone());

        assert!(matches!(
            &recorder.actions[0],
            SemanticAction::LoadCond { cond: ValueRef::Imm { value: 0, bits: 1 }, request, .. }
                if request == &load_request
        ));
        assert!(matches!(
            &recorder.actions[1],
            SemanticAction::StoreCond { cond: ValueRef::Imm { value: 0, bits: 1 }, request, .. }
                if request == &store_request
        ));

        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        let json = serde_json::to_string(&instruction).unwrap();
        let decoded: RecordedInstruction = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, instruction);

        let decoded_actions = decoded.semantic_actions().collect::<Vec<_>>();
        assert!(matches!(
            decoded_actions[0],
            SemanticAction::LoadCond { request, .. } if request == &load_request
        ));
        assert!(matches!(
            decoded_actions[1],
            SemanticAction::StoreCond { request, .. } if request == &store_request
        ));

        let wire = serde_json::to_value(&decoded).unwrap();
        let request = &wire["events"][0]["kind"]["Action"]["LoadCond"]["request"];
        assert_eq!(request["address_space"]["Vendor"], 0x55);
        assert_eq!(request["endian"], "Unknown");
        assert_eq!(request["volatility"], "Unknown");
        assert_eq!(request["may_fault"], "Unknown");
        assert_eq!(request["ordering"], "Unknown");
        assert_eq!(
            request["atomicity"]["Atomic"]["group"]["group"],
            serde_json::json!(0x1234)
        );
        assert_eq!(
            request["reservation"]["Unknown"]["reservation"],
            serde_json::json!(0x77)
        );
    }

    #[test]
    fn deserialization_rejects_bad_order_and_missing_terminal() {
        let recorder = ActionRecorder::new();
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        let mut bad_order = serde_json::to_value(&instruction).unwrap();
        bad_order["events"][0]["ordinal"] = serde_json::json!(9);
        assert!(serde_json::from_value::<RecordedInstruction>(bad_order).is_err());

        let mut missing_terminal = serde_json::to_value(&instruction).unwrap();
        missing_terminal["events"] = serde_json::json!([]);
        assert!(serde_json::from_value::<RecordedInstruction>(missing_terminal).is_err());
    }

    #[test]
    fn checked_loader_rejects_malformed_and_truncated_terminal_control_without_panicking() {
        let instruction = fallthrough_instruction();
        let valid = serde_json::to_vec(&instruction).unwrap();
        assert_eq!(
            RecordedInstruction::from_json_slice(&valid).unwrap(),
            instruction
        );

        let mut malformed = serde_json::to_value(&instruction).unwrap();
        successors_mut(&mut malformed)[0]["context"] = serde_json::json!("Terminal");
        let error = checked_error(&encode_wire(&malformed), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("DestinationContextMismatch"));

        let truncated = &valid[..valid.len() - 1];
        let error = checked_error(truncated, &ResourceLimits::STANDARD);
        assert!(matches!(error, RecordJsonLoadError::InvalidJson(_)));
    }

    #[test]
    fn checked_loader_rejects_noncanonical_and_duplicate_successor_identities() {
        let mut out_of_range = serde_json::to_value(fallthrough_instruction()).unwrap();
        successors_mut(&mut out_of_range)[0]["id"] = serde_json::json!(u32::MAX);
        let error = checked_error(&encode_wire(&out_of_range), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("expected ControlSuccessorId(0)"));

        let invalid_terminal = out_of_range["events"][0]["kind"]["Terminal"].clone();
        assert!(serde_json::from_value::<RecordedControlEffect>(invalid_terminal).is_err());

        let mut duplicate = serde_json::to_value(branch_instruction()).unwrap();
        let successors = successors_mut(&mut duplicate);
        assert_eq!(successors.len(), 2);
        successors[1]["id"] = successors[0]["id"].clone();
        let error = checked_error(&encode_wire(&duplicate), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("DuplicateSuccessorId"));
    }

    #[test]
    fn checked_loader_rejects_invalid_wide_switch_constants() {
        let mut excessive_width = serde_json::to_value(switch_instruction()).unwrap();
        let value =
            &mut successors_mut(&mut excessive_width)[0]["guard"]["SelectorEquals"]["value"];
        assert_eq!(value["bits"], 128);
        value["bits"] = serde_json::json!(513);
        value["limbs"] = serde_json::json!([0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let error = checked_error(&encode_wire(&excessive_width), &ResourceLimits::STANDARD);
        assert!(matches!(error, RecordJsonLoadError::InvalidJson(_)));

        let mut noncanonical_high_bits = serde_json::to_value(switch_instruction()).unwrap();
        let value =
            &mut successors_mut(&mut noncanonical_high_bits)[0]["guard"]["SelectorEquals"]["value"];
        value["bits"] = serde_json::json!(65);
        value["limbs"] = serde_json::json!([0, 2]);
        let error = checked_error(
            &encode_wire(&noncanonical_high_bits),
            &ResourceLimits::STANDARD,
        );
        assert!(matches!(error, RecordJsonLoadError::InvalidJson(_)));
    }

    #[test]
    fn checked_loader_rejects_invalid_and_aliased_semantic_sites() {
        let mut empty_path = site_wire();
        empty_path["semantic_sites"][0]["path"] = serde_json::json!([]);
        let error = checked_error(&encode_wire(&empty_path), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("EmptyPath"));

        let mut invalid_path = site_wire();
        invalid_path["semantic_sites"][0]["path"] = serde_json::json!(["Then"]);
        let error = checked_error(&encode_wire(&invalid_path), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("InvalidPath"));

        let mut duplicate_site = site_wire();
        let duplicate = duplicate_site["semantic_sites"][0].clone();
        duplicate_site["semantic_sites"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        let error = checked_error(&encode_wire(&duplicate_site), &ResourceLimits::STANDARD);
        assert!(error
            .to_string()
            .contains("duplicates an earlier table entry"));

        let mut out_of_bounds = site_wire();
        out_of_bounds["events"][0]["semantic_site"] = serde_json::json!(7);
        let error = checked_error(&encode_wire(&out_of_bounds), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("references semantic site"));
    }

    #[test]
    fn checked_loader_applies_input_and_owned_record_limits_transactionally() {
        let bytes = serde_json::to_vec(&fallthrough_instruction()).unwrap();

        let mut input_limited = ResourceLimits::STANDARD;
        input_limited.input_bytes = u64::try_from(bytes.len() - 1).unwrap();
        let error = checked_error(&bytes, &input_limited);
        assert!(matches!(
            error,
            RecordJsonLoadError::LimitExceeded(architectura_core::LimitExceeded {
                resource: architectura_core::ResourceKind::InputBytes,
                ..
            })
        ));

        let mut event_limited = ResourceLimits::STANDARD;
        event_limited.ir_events = 0;
        let error = checked_error(&bytes, &event_limited);
        assert!(matches!(
            error,
            RecordJsonLoadError::InvalidRecord(RecordValidationError::LimitExceeded(
                architectura_core::LimitExceeded {
                    resource: architectura_core::ResourceKind::IrEvents,
                    ..
                }
            ))
        ));

        let mut edge_limited = ResourceLimits::STANDARD;
        edge_limited.cfg_edges = 0;
        let error = checked_error(&bytes, &edge_limited);
        assert!(error.to_string().contains("CfgEdges"));

        let site_bytes = encode_wire(&site_wire());
        let mut site_limited = ResourceLimits::STANDARD;
        site_limited.identifiers = 0;
        let error = checked_error(&site_bytes, &site_limited);
        assert!(error.to_string().contains("Identifiers"));

        assert_eq!(
            RecordedInstruction::from_json_slice(&bytes).unwrap(),
            fallthrough_instruction(),
            "a rejected decode must not poison later valid decoding"
        );
    }

    #[test]
    fn register_values_preserve_access_width_and_hostile_widths_are_rejected() {
        let register = RegisterDesc::physical(7, 3, 8);
        let mut recorder = ActionRecorder::new();
        let read = recorder.reg(register);
        let one = recorder.imm(1, 8);
        let _ = recorder.binop(BinOp::Add, read, one, 8);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        let wire = serde_json::to_value(&instruction).unwrap();
        assert_eq!(
            wire["events"][0]["kind"]["Action"]["BinOp"]["a"]["Reg"]["bits"],
            8
        );
        let decoded = RecordedInstruction::from_json_slice(&encode_wire(&wire)).unwrap();
        assert!(matches!(
            decoded.semantic_actions().next(),
            Some(SemanticAction::BinOp {
                a: ValueRef::Reg(actual),
                ..
            }) if *actual == register
        ));

        let mut wrong_access = wire.clone();
        wrong_access["events"][0]["kind"]["Action"]["BinOp"]["a"]["Reg"]["bits"] =
            serde_json::json!(16);
        let error = checked_error(&encode_wire(&wrong_access), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("binary lhs has width 16"));

        let mut zero_access = wire;
        zero_access["events"][0]["kind"]["Action"]["BinOp"]["a"]["Reg"]["bits"] =
            serde_json::json!(0);
        let error = checked_error(&encode_wire(&zero_access), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("zero access width"));
    }

    #[test]
    fn checked_loader_rejects_ssa_use_before_definition_and_duplicate_definitions() {
        let mut recorder = ActionRecorder::new();
        let input = recorder.temp(32);
        let _ = recorder.unop(UnOp::Not, input, 32);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        assert!(matches!(
            instruction
                .semantic_actions()
                .collect::<Vec<_>>()
                .as_slice(),
            [
                SemanticAction::Temp { dst: 0, bits: 32 },
                SemanticAction::UnOp { dst: 1, .. }
            ]
        ));

        let mut use_before_definition = serde_json::to_value(&instruction).unwrap();
        let first = use_before_definition["events"][0]["kind"].clone();
        let second = use_before_definition["events"][1]["kind"].clone();
        use_before_definition["events"][0]["kind"] = second;
        use_before_definition["events"][1]["kind"] = first;
        let error = checked_error(
            &encode_wire(&use_before_definition),
            &ResourceLimits::STANDARD,
        );
        assert!(error.to_string().contains("used before definition"));

        let mut duplicate = serde_json::to_value(&instruction).unwrap();
        duplicate["events"][1]["kind"]["Action"]["UnOp"]["dst"] = serde_json::json!(0);
        let error = checked_error(&encode_wire(&duplicate), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("defined twice"));
    }

    #[test]
    fn checked_loader_rejects_unobserved_or_mismatched_choice_values() {
        let mut recorder = ActionRecorder::new();
        let choice = recorder.choice(architectura_core::ChoiceTemplate::unspecified().resolve(32));
        let one = recorder.imm(1, 32);
        let _ = recorder.binop(BinOp::Add, choice, one, 32);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        let mut mismatched = serde_json::to_value(&instruction).unwrap();
        mismatched["events"][1]["kind"]["Action"]["BinOp"]["a"]["Choice"]["request"]["bits"] =
            serde_json::json!(64);
        let error = checked_error(&encode_wire(&mismatched), &ResourceLimits::STANDARD);
        assert!(error
            .to_string()
            .contains("does not match its observed specification"));

        let mut invalid_scope = serde_json::to_value(&instruction).unwrap();
        invalid_scope["events"][0]["kind"]["Action"]["Choice"]["spec"]["request"]["scope"] =
            serde_json::json!("ExecutionSession");
        let error = checked_error(&encode_wire(&invalid_scope), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("requires a correlation key"));
    }

    #[test]
    fn checked_loader_rejects_unscoped_terminal_values_and_noncanonical_wide_values() {
        let mut terminal_use = serde_json::to_value(branch_instruction()).unwrap();
        let successors = successors_mut(&mut terminal_use);
        successors[0]["guard"]["When"] = serde_json::json!({ "Temp": 99 });
        successors[1]["guard"]["Unless"] = serde_json::json!({ "Temp": 99 });
        let error = checked_error(&encode_wire(&terminal_use), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("used before definition"));

        let mut recorder = ActionRecorder::new();
        let wide = recorder.imm_wide(&[1, 2], 128);
        let _ = recorder.unop(UnOp::Not, wide, 128);
        let mut noncanonical =
            serde_json::to_value(recorder.finish(ControlEffect::FallThrough).unwrap()).unwrap();
        noncanonical["events"][0]["kind"]["Action"]["UnOp"]["a"]["WideImm"]["limbs"] =
            serde_json::json!([1]);
        let error = checked_error(&encode_wire(&noncanonical), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("expected 2"));
    }

    #[test]
    fn checked_loader_rejects_mistyped_memory_and_opaque_operands() {
        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1000, 64);
        let value = recorder.imm(7, 32);
        recorder.store(
            address,
            value,
            MemoryAccessRequest::new(
                architectura_core::AddrSpace::Data,
                64,
                32,
                8,
                MemoryEndian::Little,
            ),
        );
        let mut bad_store =
            serde_json::to_value(recorder.finish(ControlEffect::FallThrough).unwrap()).unwrap();
        bad_store["events"][0]["kind"]["Action"]["Store"]["request"]["data_width_bits"] =
            serde_json::json!(64);
        let error = checked_error(&encode_wire(&bad_store), &ResourceLimits::STANDARD);
        assert!(error
            .to_string()
            .contains("store value has width 32, expected 64"));

        let descriptor = architectura_core::OpaqueIntrinsicSpecRef::pure("record.typed")
            .materialize_with_limits(&[32], &[16], &ResourceLimits::STANDARD)
            .unwrap();
        let mut recorder = ActionRecorder::new();
        let argument = recorder.imm(3, 32);
        let _ = recorder.opaque_intrinsic(descriptor, &[argument]);
        let mut bad_opaque =
            serde_json::to_value(recorder.finish(ControlEffect::FallThrough).unwrap()).unwrap();
        bad_opaque["events"][0]["kind"]["Action"]["Intrinsic"]["args"][0]["Imm"]["bits"] =
            serde_json::json!(16);
        let error = checked_error(&encode_wire(&bad_opaque), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("opaque argument 0 has width 16"));
    }

    #[test]
    fn checked_loader_rejects_incoherent_atomic_bindings_and_event_kind() {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        request.ordering = MemoryOrdering::SequentiallyConsistent;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        let event =
            MemoryEventContract::unconditional(request, MemoryEventKind::ReadModifyWrite).unwrap();
        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1000, 64);
        let value = recorder.imm(1, 32);
        let _ = recorder.atomic_rmw(AtomicOp::Add, address, value, event);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();

        let mut bad_binding = serde_json::to_value(&instruction).unwrap();
        bad_binding["events"][0]["kind"]["Action"]["AtomicRmw"]["event"]["descriptor"]
            ["bindings"]["predicate"] = serde_json::json!("Bound");
        let error = checked_error(&encode_wire(&bad_binding), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("bindings"));

        let mut bad_kind = serde_json::to_value(&instruction).unwrap();
        bad_kind["events"][0]["kind"]["Action"]["AtomicRmw"]["event"]["descriptor"]["kind"] =
            serde_json::json!("CompareExchange");
        let error = checked_error(&encode_wire(&bad_kind), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("expected ReadModifyWrite"));
    }

    #[test]
    fn checked_loader_rejects_metadata_and_fault_ordering_mutations() {
        let mut recorder = ActionRecorder::new();
        recorder.set_transaction_model(TransactionModel::Progressive);
        recorder.set_progress_model(ProgressModel::CanonicalPrefix);
        let metadata = recorder.finish(ControlEffect::FallThrough).unwrap();

        let mut wrong_transaction = serde_json::to_value(&metadata).unwrap();
        wrong_transaction["events"][0]["kind"]["Action"]["Transaction"]["model"] =
            serde_json::json!("Restartable");
        let error = checked_error(&encode_wire(&wrong_transaction), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("canonical-prefix progress"));

        let mut subset_transaction = serde_json::to_value(&metadata).unwrap();
        subset_transaction["events"][0]["kind"]["Action"]["Transaction"]["model"] =
            serde_json::json!("PermittedMemorySubset");
        let error = checked_error(&encode_wire(&subset_transaction), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("canonical-prefix progress"));

        let mut recorder = ActionRecorder::new();
        recorder.set_transaction_model(TransactionModel::PermittedMemorySubset);
        recorder.set_progress_model(ProgressModel::Exact);
        let subset = recorder.finish(ControlEffect::FallThrough).unwrap();
        let decoded = RecordedInstruction::from_json_slice_with_limits(
            &encode_wire(&serde_json::to_value(&subset).unwrap()),
            &ResourceLimits::STANDARD,
        )
        .expect("permitted-subset metadata has a stable checked wire form");
        assert!(decoded.semantic_actions().any(|action| matches!(
            action,
            SemanticAction::Transaction {
                model: TransactionModel::PermittedMemorySubset
            }
        )));

        let mut duplicate = serde_json::to_value(&metadata).unwrap();
        append_action_kind(&mut duplicate, first_event_kind(&metadata));
        let error = checked_error(&encode_wire(&duplicate), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("declared more than once"));

        let mut recorder = ActionRecorder::new();
        recorder.commit_effects();
        let effect = recorder.finish(ControlEffect::FallThrough).unwrap();
        let mut metadata_after_effect = serde_json::to_value(&effect).unwrap();
        append_action_kind(&mut metadata_after_effect, first_event_kind(&metadata));
        let error = checked_error(
            &encode_wire(&metadata_after_effect),
            &ResourceLimits::STANDARD,
        );
        assert!(error.to_string().contains("after an observable effect"));

        let mut recorder = ActionRecorder::new();
        recorder.fault(FaultKind::new(
            "record.stop",
            FaultTrigger::Undefined,
            FaultClass::Fault,
        ));
        let fault = recorder.finish(ControlEffect::FallThrough).unwrap();
        let mut after_fault = serde_json::to_value(&fault).unwrap();
        append_action_kind(&mut after_fault, first_event_kind(&effect));
        let error = checked_error(&encode_wire(&after_fault), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("after an unconditional fault"));
    }

    #[test]
    fn indexed_bank_markers_round_trip_and_hostile_shapes_are_rejected() {
        let bank = IndexedRegisterBank::new(RegisterId::physical(0x200, 9), 8, 3, 80).unwrap();
        let mut recorder = ActionRecorder::new();
        let index = recorder.imm(3, 3);
        let value = recorder.read_indexed_register(bank, index.clone());
        recorder.write_indexed_register(bank, index, value);
        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        let wire = serde_json::to_value(&instruction).unwrap();
        RecordedInstruction::from_json_slice(&encode_wire(&wire)).unwrap();

        let mut empty = wire.clone();
        empty["events"][0]["kind"]["Action"]["IndexedRegisterRead"]["bank"]["count"] =
            serde_json::json!(0);
        let error = checked_error(&encode_wire(&empty), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("indexed register bank"));

        let mut wrong_index = wire;
        wrong_index["events"][0]["kind"]["Action"]["IndexedRegisterRead"]["index"]["Imm"]["bits"] =
            serde_json::json!(2);
        let error = checked_error(&encode_wire(&wrong_index), &ResourceLimits::STANDARD);
        assert!(error
            .to_string()
            .contains("indexed-register selector has width 2, expected 3"));
    }

    #[test]
    fn write_probes_round_trip_and_checked_loader_rejects_load_only_policy() {
        let request = rich_guarded_request(FalseLoadValue::NotApplicable);
        let mut recorder = ActionRecorder::new();
        let address = recorder.imm(0x1234, 48);
        let cond = recorder.imm(1, 1);
        recorder.probe_write(address.clone(), Some(cond), request.clone());
        recorder.probe_write(address, None, {
            let mut plain = request.clone();
            plain.guard = GuardPolicy::Unconditional;
            plain
        });
        assert_eq!(json_round_trip(&recorder.actions), recorder.actions);

        let instruction = recorder.finish(ControlEffect::FallThrough).unwrap();
        let wire = serde_json::to_value(&instruction).unwrap();
        let decoded = RecordedInstruction::from_json_slice(&encode_wire(&wire)).unwrap();
        assert_eq!(decoded, instruction);
        assert!(matches!(
            decoded.semantic_actions().next(),
            Some(SemanticAction::ProbeWrite { cond: Some(_), request: decoded_request, .. })
                if decoded_request == &request
        ));

        let mut load_only = wire.clone();
        load_only["events"][0]["kind"]["Action"]["ProbeWrite"]["request"] =
            serde_json::to_value(rich_guarded_request(FalseLoadValue::Zero)).unwrap();
        checked_error(&encode_wire(&load_only), &ResourceLimits::STANDARD);

        let mut unguarded = wire;
        unguarded["events"][0]["kind"]["Action"]["ProbeWrite"]["cond"] = Value::Null;
        let error = checked_error(&encode_wire(&unguarded), &ResourceLimits::STANDARD);
        assert!(error.to_string().contains("write probe"));
    }
}
