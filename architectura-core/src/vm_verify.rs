//! Static verification for [`crate::vm::SemProgram`].
//!
//! The micro-op interpreter deliberately keeps its execution loop small.  This
//! module performs the corresponding authoring-time checks before a program is
//! allowed to emit anything: slot bounds and definite assignment, structured
//! control-flow joins, immediate invariants, operand references, multi-result
//! coherence, and transaction/progress/checkpoint placement.

use core::fmt;
use std::collections::{HashMap, HashSet};

use crate::choice::{ChoiceDomainRef, ChoiceTemplateRef};
use crate::decoder::{InsnView, RepPrefix};
use crate::dispatch::{OpKind, SemEntry};
use crate::emitter::{ProgressModel, TransactionModel};
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::operand::OperandView;
use crate::vm::{
    BuildPred, CompareExchangeFailureOrderingSource, CondSrc, EffectSpecRef, ImmExprRef,
    MicroOpRef, RegRef, RoundSrc, SemProgram, SemProgramRef, Slot, TargetSpecRef, TrapPayloadSpec,
};
use crate::{
    BinOp as IntegerBinOp, ChoiceValidationError, CmpOp as CompareOp,
    CompareExchangeFailureOrdering, OpaqueValidationError, SemanticProgramIdentityRef,
    SemanticSiteError, TrapImmediate, TrapImmediateSource,
};

/// Maximum width accepted by typed neutral arithmetic, conversion, memory, and
/// vector operations.
pub const MAX_VALUE_BITS: i64 = 512;

/// Storage and opaque dataflow may describe architectural objects wider than
/// the typed operation vocabulary (for example an 8192-bit x86 AMX tile).  The
/// emitter API carries widths as `u16`, which is the hard representation bound.
const MAX_STORAGE_BITS: i64 = u16::MAX as i64;

/// One component of a diagnostic's location inside a structured program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VerifyPathElement {
    Op(usize),
    Then,
    Else,
    UnrollBody,
    VLoopBody,
    RepBody,
    RepLatch,
}

/// Stable structural location of a micro-op diagnostic.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MicroOpPath(Vec<VerifyPathElement>);

impl MicroOpPath {
    pub fn elements(&self) -> &[VerifyPathElement] {
        &self.0
    }

    pub fn into_elements(self) -> Vec<VerifyPathElement> {
        self.0
    }
}

impl fmt::Display for MicroOpPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("program")?;
        for element in &self.0 {
            match element {
                VerifyPathElement::Op(index) => write!(f, "[{index}]")?,
                VerifyPathElement::Then => f.write_str(".then")?,
                VerifyPathElement::Else => f.write_str(".else")?,
                VerifyPathElement::UnrollBody => f.write_str(".unroll")?,
                VerifyPathElement::VLoopBody => f.write_str(".vloop")?,
                VerifyPathElement::RepBody => f.write_str(".rep_body")?,
                VerifyPathElement::RepLatch => f.write_str(".rep_latch")?,
            }
        }
        Ok(())
    }
}

/// Whether a slot reference consumes an existing value or defines one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotAccess {
    Read,
    Write,
}

/// A precondition which could not be proved during instruction-independent
/// verification. Concrete instruction verification must discharge every such
/// obligation before the VM is allowed to call an emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PartialOpRequirement {
    ShiftCountBelowWidth,
    NonZeroDivisor,
    RepresentableSignedQuotient,
    VectorLaneInBounds,
    ShuffleSelectorInBounds,
    IndexedRegisterInBounds,
}

/// A typed, source-located deferred partial-operation proof.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct VerifyObligation {
    pub path: MicroOpPath,
    pub operation: &'static str,
    pub requirement: PartialOpRequirement,
}

/// Typed reason a semantic program was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifyErrorKind {
    /// Verification could not be completed within the caller's admitted
    /// resource budget.
    LimitExceeded(LimitExceeded),
    SlotOutOfBounds {
        slot: Slot,
        n_slots: u16,
        access: SlotAccess,
    },
    ReadBeforeDefinition {
        slot: Slot,
    },
    OperandOutOfBounds {
        operand: u8,
        operand_count: usize,
    },
    ExpectedMemoryOperand {
        operand: u8,
    },
    ExpectedAddressOperand {
        operand: u8,
    },
    ExpectedWritableOperand {
        operand: u8,
    },
    ExpectedReadableOperand {
        operand: u8,
    },
    ExpectedImmediateOperand {
        operand: u8,
    },
    ExpectedSystemRegisterOperand {
        operand: u8,
    },
    /// A program reads [`crate::vm::ImmExprRef::EmbeddedRounding`] for an
    /// instruction whose static rounding mode has no 3-bit selector encoding.
    UnencodableEmbeddedRounding {
        mode: crate::ops::RoundMode,
    },
    /// A [`crate::RegRef::RebasedOperand`] operand is not an offset-0 register
    /// of the bank's architecture and role inside `[from_cid, from_cid +
    /// count)`, or its re-based member leaves the bank.
    RebasedRegisterOutsideBank {
        operand: u8,
    },
    /// An [`crate::vm::ImmExprRef::OuterLane`] whose depth is `0` or names no
    /// loop: only `enclosing_loops` `Unroll`/`VLoop` bodies surround the op,
    /// and depth `d` needs `d + 1` of them.
    OuterLaneOutOfScope {
        depth: u8,
        enclosing_loops: usize,
    },
    /// A computed register op's offset is outside `0..count`, or (`None`) it
    /// cannot be decided for a concrete instruction.
    ComputedRegisterOffsetOutOfBounds {
        offset: Option<i64>,
        count: u16,
    },
    ImmediateOperandTooWide {
        operand: u8,
        bits: u16,
        maximum: u16,
    },
    WritebackRequiresBase {
        operand: u8,
    },
    InvalidWidth {
        field: &'static str,
        value: i64,
    },
    InvalidCount {
        field: &'static str,
        value: i64,
    },
    ImmediateOverflow {
        field: &'static str,
    },
    InvalidImmediateShift {
        field: &'static str,
        shift: i64,
    },
    InvalidPredicateBit {
        bit: u16,
    },
    PredicateBitOutsideOperand {
        operand: u8,
        bit: u16,
        operand_bits: u16,
    },
    CallLinkWriteCount {
        link: Slot,
        writes: usize,
    },
    CallLinkProvenanceMismatch {
        link: Slot,
    },
    InvalidCallLinkTiming {
        timing: crate::LinkTiming,
    },
    InvalidControlCase {
        index: usize,
        error: crate::ControlValidationError,
    },
    InvalidTrapPayload {
        error: crate::ControlValidationError,
    },
    EmptySwitchCases,
    DuplicateSwitchCase {
        first: usize,
        second: usize,
    },
    SwitchCaseWidthMismatch {
        selector: u16,
        case: u16,
    },
    InvalidChoice {
        error: ChoiceValidationError,
    },
    IncompatibleInstructionExecutionChoice {
        key: crate::ChoiceKey,
    },
    IncompatiblePersistentChoice {
        scope: crate::ChoiceScope,
        key: crate::ChoiceKey,
    },
    EmptyIntrinsicName,
    InvalidOpaqueIntrinsic {
        error: OpaqueValidationError,
    },
    InvalidMemoryContract {
        error: crate::MemoryValidationError,
    },
    DuplicateOutputSlot {
        slot: Slot,
    },
    CoincidentOutputs {
        first: &'static str,
        second: &'static str,
        slot: Slot,
    },
    InvalidCompareExchangeFailureOrdering {
        failure: CompareExchangeFailureOrdering,
    },
    EmptyLookupTable,
    NonPowerOfTwoLookupTable {
        len: usize,
    },
    EmptyShuffleMask,
    ConditionalProgramCounterWrite,
    EmptyIndexedRegisterBank,
    InvalidIndexWidth {
        bits: u16,
    },
    IndexedRegisterBankUnrepresentable {
        count: u16,
        index_bits: u16,
    },
    IndexedRegisterIndexOutOfBounds {
        index: u64,
        count: u16,
    },
    ShuffleSelectorOutOfBounds {
        position: usize,
        selector: u8,
        inputs: usize,
    },
    ShiftCountOutOfBounds {
        operation: &'static str,
        count: u64,
        width: u16,
    },
    DivisionByZero {
        operation: &'static str,
    },
    SignedDivisionOverflow {
        operation: &'static str,
    },
    UnprovenPartialOperation {
        operation: &'static str,
        requirement: PartialOpRequirement,
    },
    WidthMismatch {
        operation: &'static str,
        slot: Slot,
        expected: u16,
        actual: u16,
    },
    ExpectedOneBit {
        operation: &'static str,
        slot: Slot,
        actual: u16,
    },
    InvalidConversionDirection {
        operation: &'static str,
        from: u16,
        to: u16,
    },
    VectorLaneOutOfBounds {
        operation: &'static str,
        lane: u64,
        lanes: u64,
    },
    VectorExtentMismatch {
        operation: &'static str,
        slot: Slot,
        expected: u16,
        actual: u16,
    },
    IndexedRegisterBankOverflow,
    DecodedRegisterParentTooNarrow {
        operand: u8,
        parent_bits: u16,
        operand_bits: u16,
    },
    UnreachableMicroOp,
    AnnulWithoutDelaySlot,
    DuplicateTransactionModel,
    DuplicateProgressModel,
    TransactionModelAfterProgressModel,
    MetadataAfterObservableEffect {
        metadata: &'static str,
    },
    MetadataInsideLoop {
        metadata: &'static str,
    },
    CanonicalPrefixRequiresProgressiveTransaction,
    DivergentTransactionMetadata,
    /// A checkpoint has no preceding observable effect on at least one
    /// reachable path since fragment entry or the previous checkpoint.
    CommitWithoutPendingEffects,
    RecursiveProgramReference,
    /// A program's fixed [`crate::ProgramFidelity::Fixed`] record is not a
    /// valid [`crate::SemanticFidelity`].
    InvalidProgramFidelity(crate::FidelityValidationError),
    /// A preserved-form program is not exactly one zero-operand
    /// `OpaqueIntrinsic` followed by `Return(FallThrough)` at the root.
    MalformedPreservedForm,
    /// An instruction prologue must be a read-only sequence of guarded faults.
    InvalidInstructionPrologue {
        reason: &'static str,
    },
    CompoundMemberCount {
        members: usize,
    },
    InvalidCompoundMemberRange {
        member: usize,
        first_op: u32,
        last_op: u32,
        op_count: usize,
    },
    NonCanonicalCompoundPartition {
        member: usize,
        expected_first_op: u32,
        actual_first_op: u32,
    },
    DuplicateCompoundMemberRole {
        member: usize,
        role: crate::CompoundMemberRole,
    },
    CompoundCompletionNotLast {
        member: usize,
    },
    MissingCompoundCompletion,
    InvalidSemanticProgramIdentity {
        error: SemanticSiteError,
    },
}

/// A verifier finding together with its precise structured micro-op path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct VerifyDiagnostic {
    pub path: MicroOpPath,
    pub kind: VerifyErrorKind,
}

impl fmt::Display for VerifyDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.path)?;
        match &self.kind {
            VerifyErrorKind::LimitExceeded(error) => write!(f, "{error}"),
            VerifyErrorKind::SlotOutOfBounds {
                slot,
                n_slots,
                access,
            } => write!(
                f,
                "slot {slot} is out of bounds for {n_slots} slots ({access:?})"
            ),
            VerifyErrorKind::ReadBeforeDefinition { slot } => {
                write!(f, "slot {slot} may be read before it is defined")
            }
            VerifyErrorKind::OperandOutOfBounds {
                operand,
                operand_count,
            } => write!(
                f,
                "operand {operand} is out of bounds for {operand_count} operands"
            ),
            other => write!(f, "{other:?}"),
        }
    }
}

/// One or more program-verification failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyErrors {
    diagnostics: Vec<VerifyDiagnostic>,
}

impl VerifyErrors {
    pub fn diagnostics(&self) -> &[VerifyDiagnostic] {
        &self.diagnostics
    }

    pub fn into_diagnostics(self) -> Vec<VerifyDiagnostic> {
        self.diagnostics
    }

    pub fn contains(&self, predicate: impl Fn(&VerifyErrorKind) -> bool) -> bool {
        self.diagnostics.iter().any(|d| predicate(&d.kind))
    }
}

impl fmt::Display for VerifyErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "semantic program failed verification")?;
        for diagnostic in &self.diagnostics {
            write!(f, "\n  {diagnostic}")?;
        }
        Ok(())
    }
}

impl std::error::Error for VerifyErrors {}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(crate) fn single_error(kind: VerifyErrorKind) -> VerifyErrors {
    VerifyErrors {
        diagnostics: vec![VerifyDiagnostic {
            path: MicroOpPath::default(),
            kind,
        }],
    }
}

/// Add a diagnostic without allowing malformed input to grow the diagnostic
/// vector without bound.  A zero diagnostic budget still returns one constant-
/// size sentinel so the caller can distinguish truncation from success.
fn push_diagnostic(
    diagnostics: &mut Vec<VerifyDiagnostic>,
    path: &[VerifyPathElement],
    kind: VerifyErrorKind,
    limits: &ResourceLimits,
    saturated: &mut bool,
) {
    if *saturated {
        return;
    }

    let diagnostic = VerifyDiagnostic {
        path: MicroOpPath(path.to_vec()),
        kind,
    };
    if diagnostics.contains(&diagnostic) {
        return;
    }

    let len = usize_to_u64(diagnostics.len());
    if len < limits.diagnostics {
        diagnostics.push(diagnostic);
        return;
    }

    let truncation = VerifyDiagnostic {
        path: diagnostic.path,
        kind: VerifyErrorKind::LimitExceeded(LimitExceeded::new(
            ResourceKind::Diagnostics,
            limits.diagnostics,
            limits.diagnostics.saturating_add(1),
        )),
    };
    if limits.diagnostics == 0 {
        diagnostics.push(truncation);
    } else if let Some(last) = diagnostics.last_mut() {
        *last = truncation;
    }
    *saturated = true;
}

fn push_existing_diagnostic(
    diagnostics: &mut Vec<VerifyDiagnostic>,
    diagnostic: VerifyDiagnostic,
    limits: &ResourceLimits,
    saturated: &mut bool,
) {
    push_diagnostic(
        diagnostics,
        diagnostic.path.elements(),
        diagnostic.kind,
        limits,
        saturated,
    );
}

/// Useful facts inferred while validating a program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct VerifyReport {
    /// Capacity required by the largest root-program slot reference.
    pub required_slots: u32,
    /// Largest operand index referenced anywhere, plus one.
    pub referenced_operands: u16,
    /// Whether every root path terminates explicitly rather than using the VM's
    /// implicit fall-through.
    pub always_returns: bool,
    /// Number of authored micro-ops reachable through structured bodies and
    /// referenced programs.
    pub authored_ops: u64,
    /// Admitted expanded micro-op cost for one invocation. Generic verification
    /// charges unresolved loop bounds as one structural iteration; concrete
    /// instruction verification resolves them before execution.
    pub expansion_ops: u64,
    /// Deepest structured body/program-reference level, counting the root as
    /// level one.
    pub max_nesting_depth: u64,
    /// Partial-operation proofs deferred by generic verification. This is empty
    /// after successful concrete instruction verification.
    pub obligations: Vec<VerifyObligation>,
    /// At least one reachable path contains `TrapIf`; execution therefore needs
    /// an emitter that preserves guarded faults as exceptional control.
    pub requires_guarded_faults: bool,
    /// Reachable guarded register commits require exact suppression support.
    pub requires_guarded_register_writes: bool,
    /// Reachable loads return architectural faults as data.
    pub requires_fault_reporting_loads: bool,
    /// Structured opaque contracts that a backend must admit before the
    /// instruction boundary is opened.
    pub opaque_intrinsics: Vec<crate::OpaqueIntrinsic>,
    /// At least one reachable path contains an atomic, exclusive, or
    /// compare-exchange event. A backend must preflight exact atomicity,
    /// reservation, and ordering preservation before emission.
    pub requires_atomic_contracts: bool,
    /// Atomic RMW or compare exchange in the unprivileged access regime.
    pub requires_unprivileged_atomics: bool,
    /// Exclusive loads or stores in the unprivileged access regime.
    pub requires_unprivileged_exclusives: bool,
    /// Atomic contracts besides unprivileged RMW and compare exchange.
    pub requires_general_atomics: bool,
    /// At least one reachable path contains a typed fence. A backend must
    /// preflight its kind, scope, domain, access, and completion preservation.
    pub requires_fence_contracts: bool,
    /// Distinct reachable fence requests, resolved against the decoded form
    /// when verification is for a concrete instruction.
    pub fence_requests: Vec<crate::FenceRequest>,
    /// Distinct local monitors cleared by reachable operations. Each must be
    /// admitted by the backend before the instruction opens.
    pub reservation_clears: Vec<crate::ReservationId>,
    /// Distinct guest policies required by reachable explicit memory contracts.
    /// Each must be admitted before any instruction mutation.
    pub guest_atomicity_policies: Vec<crate::GuestAtomicityPolicy>,
    /// At least one reachable path contains `Require`; execution needs an
    /// emitter that preserves modeled-domain requirements.
    pub requires_requirements: bool,
    /// A reachable expression reads [`crate::vm::ImmExprRef::InsnWord`];
    /// execution needs a view that retains its encoding.
    pub requires_insn_word: bool,
    /// A reachable expression reads [`crate::vm::ImmExprRef::X86FpuOpcode`];
    /// execution needs a view whose retained encoding is an x87 escape.
    pub requires_x86_fpu_opcode: bool,
}

/// Verify all instruction-independent invariants of `program`.
pub fn verify_program(program: &SemProgram) -> Result<VerifyReport, VerifyErrors> {
    verify_program_ref_with_limits(program, &ResourceLimits::STANDARD)
}

/// Verify all instruction-independent invariants within `limits`.
///
/// Dynamic loop bounds cannot be specialized without an instruction and are
/// charged as one iteration here.  [`verify_program_for_insn_with_limits`]
/// resolves those bounds and is the required trust-boundary check before
/// execution.
pub fn verify_program_with_limits(
    program: &SemProgram,
    limits: &ResourceLimits,
) -> Result<VerifyReport, VerifyErrors> {
    verify_program_ref_with_limits(program, limits)
}

/// Verify a borrowed program whose backing storage need not be static.
pub fn verify_program_ref_with_limits(
    program: &SemProgramRef<'_>,
    limits: &ResourceLimits,
) -> Result<VerifyReport, VerifyErrors> {
    let resource_report = ResourceVerifier::new(limits, None, None).verify(program)?;
    let mut verifier = Verifier::new(limits);
    let state = FlowState::new(program.n_slots);
    let result = verifier.verify_program(program, state, 0, Some(0));
    verifier.report.always_returns = !result.falls_through;
    verifier.report.authored_ops = resource_report.authored_ops;
    verifier.report.expansion_ops = resource_report.expansion_ops;
    verifier.report.max_nesting_depth = resource_report.max_nesting_depth;
    verifier.finish()
}

/// Verify the structural program and all operand references along the emit-time
/// paths selected by a concrete decoded instruction.
///
/// This second layer matters for optional operands such as `RET imm16`: checking
/// every `StaticIf` arm against the same operand count would reject the valid
/// no-immediate form even though that arm is never emitted.
pub fn verify_program_for_insn(
    program: &SemProgram,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<VerifyReport, VerifyErrors> {
    verify_program_ref_for_insn_with_limits(program, insn, entry, &ResourceLimits::STANDARD)
}

/// Verify a concrete instruction specialization within `limits`.
///
/// Resource admission happens before slot state is allocated or any loop body
/// is explored.  In particular, a hostile instruction view cannot request an
/// allocation proportional to an oversized operand count.
pub fn verify_program_for_insn_with_limits(
    program: &SemProgram,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<VerifyReport, VerifyErrors> {
    verify_program_ref_for_insn_with_limits(program, insn, entry, limits)
}

/// Verify a borrowed program for one decoded instruction specialization.
pub fn verify_program_ref_for_insn_with_limits(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<VerifyReport, VerifyErrors> {
    let operand_count = usize_to_u64(insn.operand_count());
    if let Err(error) = limits.check(ResourceKind::InstructionOperands, operand_count) {
        return Err(single_error(VerifyErrorKind::LimitExceeded(error)));
    }

    let resource_report = ResourceVerifier::new(limits, Some(insn), Some(entry)).verify(program)?;
    let mut verifier = Verifier::new_for_insn(insn, entry, limits);
    let state = FlowState::new(program.n_slots);
    let result = verifier.verify_program(program, state, 0, Some(0));
    verifier.report.always_returns = !result.falls_through;
    verifier.report.authored_ops = resource_report.authored_ops;
    verifier.report.expansion_ops = resource_report.expansion_ops;
    verifier.report.max_nesting_depth = resource_report.max_nesting_depth;
    let report = verifier.finish();
    let mut operand_verifier = OperandVerifier::new(insn, entry, limits);
    operand_verifier.verify_program(program, 0);

    match (report, operand_verifier.finish()) {
        (Ok(mut report), Ok(())) => {
            // A decoder alignment requirement is emitted as a root `TrapIf`
            // ahead of the program (see `vm::emit_memory_alignment_guard`).
            report.requires_guarded_faults |= insn.memory_alignment().is_some();
            Ok(report)
        }
        (Err(mut structural), Err(operand)) => {
            let mut diagnostics_saturated = structural.diagnostics.iter().any(|diagnostic| {
                matches!(
                    &diagnostic.kind,
                    VerifyErrorKind::LimitExceeded(LimitExceeded {
                        resource: ResourceKind::Diagnostics,
                        ..
                    })
                )
            });
            for diagnostic in operand.diagnostics {
                push_existing_diagnostic(
                    &mut structural.diagnostics,
                    diagnostic,
                    limits,
                    &mut diagnostics_saturated,
                );
            }
            Err(structural)
        }
        (Err(errors), Ok(())) => Err(errors),
        (Ok(_), Err(errors)) => Err(errors),
    }
}

impl SemProgram {
    /// Validate this program independently of any decoded instruction.
    pub fn verify(&self) -> Result<VerifyReport, VerifyErrors> {
        verify_program(self)
    }

    /// Validate this program independently of a decoded instruction using a
    /// caller-selected resource policy.
    pub fn verify_with_limits(
        &self,
        limits: &ResourceLimits,
    ) -> Result<VerifyReport, VerifyErrors> {
        verify_program_with_limits(self, limits)
    }

    /// Validate this program for a concrete instruction specialization.
    pub fn verify_for_insn(
        &self,
        insn: &dyn InsnView,
        entry: &SemEntry,
    ) -> Result<VerifyReport, VerifyErrors> {
        verify_program_for_insn(self, insn, entry)
    }

    /// Validate this program for a concrete instruction specialization using a
    /// caller-selected resource policy.
    pub fn verify_for_insn_with_limits(
        &self,
        insn: &dyn InsnView,
        entry: &SemEntry,
        limits: &ResourceLimits,
    ) -> Result<VerifyReport, VerifyErrors> {
        verify_program_for_insn_with_limits(self, insn, entry, limits)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ResourceReport {
    authored_ops: u64,
    expansion_ops: u64,
    max_nesting_depth: u64,
}

/// Bounded-allocation admission pass for the structural resources consumed by
/// the full verifier and VM expansion.
struct ResourceVerifier<'a> {
    limits: &'a ResourceLimits,
    insn: Option<&'a dyn InsnView>,
    entry: Option<&'a SemEntry>,
    path: Vec<VerifyPathElement>,
    diagnostics: Vec<VerifyDiagnostic>,
    diagnostics_saturated: bool,
    programs: HashSet<usize>,
    report: ResourceReport,
    stopped: bool,
}

impl<'a> ResourceVerifier<'a> {
    fn new(
        limits: &'a ResourceLimits,
        insn: Option<&'a dyn InsnView>,
        entry: Option<&'a SemEntry>,
    ) -> Self {
        Self {
            limits,
            insn,
            entry,
            path: Vec::new(),
            diagnostics: Vec::new(),
            diagnostics_saturated: false,
            programs: HashSet::new(),
            report: ResourceReport::default(),
            stopped: false,
        }
    }

    fn verify(mut self, program: &SemProgramRef<'_>) -> Result<ResourceReport, VerifyErrors> {
        let expansion_ops = self.scan_program(program, 1, Some(0));
        self.report.expansion_ops = expansion_ops;
        if self.diagnostics.is_empty() {
            Ok(self.report)
        } else {
            Err(VerifyErrors {
                diagnostics: self.diagnostics,
            })
        }
    }

    fn emit(&mut self, kind: VerifyErrorKind) {
        push_diagnostic(
            &mut self.diagnostics,
            &self.path,
            kind,
            self.limits,
            &mut self.diagnostics_saturated,
        );
        self.stopped = true;
    }

    fn check(&mut self, resource: ResourceKind, actual: u64) -> bool {
        match self.limits.check(resource, actual) {
            Ok(()) => true,
            Err(error) => {
                self.emit(VerifyErrorKind::LimitExceeded(error));
                false
            }
        }
    }

    fn scan_program(&mut self, program: &SemProgramRef<'_>, level: u64, lane: Option<i64>) -> u64 {
        if self.stopped
            || !self.check(ResourceKind::NestingDepth, level)
            || !self.check(ResourceKind::ValueSlots, u64::from(program.n_slots))
        {
            return 0;
        }
        if let Some(fixed) = program.fidelity().and_then(crate::ProgramFidelity::fixed)
            && let Err(error) = fixed.validate()
        {
            self.emit(VerifyErrorKind::InvalidProgramFidelity(error));
            return 0;
        }
        if program.preserved_form() {
            let boundary = matches!(
                program.ops,
                [
                    MicroOpRef::OpaqueIntrinsic {
                        dsts: [],
                        args: [],
                        ..
                    },
                    MicroOpRef::Return(EffectSpecRef::FallThrough),
                ]
            );
            if level != 1 || !boundary || program.compound_instruction().is_some() {
                self.emit(VerifyErrorKind::MalformedPreservedForm);
                return 0;
            }
        }
        if let Some(compound) = program.compound_instruction() {
            if compound.members.len() < 2 {
                self.emit(VerifyErrorKind::CompoundMemberCount {
                    members: compound.members.len(),
                });
                return 0;
            }
            let op_count = program.ops.len();
            let mut expected_first = 0_u32;
            let mut roles = HashSet::with_capacity(compound.members.len());
            for (member_index, member) in compound.members.iter().copied().enumerate() {
                if member.first_op != expected_first {
                    self.emit(VerifyErrorKind::NonCanonicalCompoundPartition {
                        member: member_index,
                        expected_first_op: expected_first,
                        actual_first_op: member.first_op,
                    });
                    return 0;
                }
                if member.last_op < member.first_op
                    || usize::try_from(member.last_op).map_or(true, |last| last >= op_count)
                {
                    self.emit(VerifyErrorKind::InvalidCompoundMemberRange {
                        member: member_index,
                        first_op: member.first_op,
                        last_op: member.last_op,
                        op_count,
                    });
                    return 0;
                }
                if !roles.insert(member.role) {
                    self.emit(VerifyErrorKind::DuplicateCompoundMemberRole {
                        member: member_index,
                        role: member.role,
                    });
                    return 0;
                }
                if matches!(member.role, crate::CompoundMemberRole::Completion)
                    && member_index + 1 != compound.members.len()
                {
                    self.emit(VerifyErrorKind::CompoundCompletionNotLast {
                        member: member_index,
                    });
                    return 0;
                }
                expected_first = match member.last_op.checked_add(1) {
                    Some(next) => next,
                    None => {
                        self.emit(VerifyErrorKind::InvalidCompoundMemberRange {
                            member: member_index,
                            first_op: member.first_op,
                            last_op: member.last_op,
                            op_count,
                        });
                        return 0;
                    }
                };
            }
            if !matches!(
                compound.members.last().map(|member| member.role),
                Some(crate::CompoundMemberRole::Completion)
            ) {
                self.emit(VerifyErrorKind::MissingCompoundCompletion);
                return 0;
            }
            if usize::try_from(expected_first).ok() != Some(op_count) {
                self.emit(VerifyErrorKind::NonCanonicalCompoundPartition {
                    member: compound.members.len(),
                    expected_first_op: u32::try_from(op_count).unwrap_or(u32::MAX),
                    actual_first_op: expected_first,
                });
                return 0;
            }
        }
        if let Some(name) = program
            .explicit_identity()
            .or_else(|| self.entry.map(|entry| entry.mnemonic))
            && let Err(error) =
                SemanticProgramIdentityRef::try_new(name, program.revision(), self.limits)
        {
            match error {
                SemanticSiteError::LimitExceeded(error) => {
                    self.emit(VerifyErrorKind::LimitExceeded(error));
                }
                error => {
                    self.emit(VerifyErrorKind::InvalidSemanticProgramIdentity { error });
                }
            }
            return 0;
        }
        self.report.max_nesting_depth = self.report.max_nesting_depth.max(level);

        let identity = program as *const SemProgramRef<'_> as usize;
        if !self.programs.insert(identity) {
            self.emit(VerifyErrorKind::RecursiveProgramReference);
            return 0;
        }
        let cost = self.scan_ops(program.ops, level, lane);
        self.programs.remove(&identity);
        cost
    }

    fn scan_ops(&mut self, ops: &[MicroOpRef<'_>], level: u64, lane: Option<i64>) -> u64 {
        if self.stopped || !self.check(ResourceKind::NestingDepth, level) {
            return 0;
        }
        self.report.max_nesting_depth = self.report.max_nesting_depth.max(level);

        let actual = match self
            .report
            .authored_ops
            .checked_add(usize_to_u64(ops.len()))
        {
            Some(actual) => actual,
            None => {
                self.emit(VerifyErrorKind::LimitExceeded(LimitExceeded::new(
                    ResourceKind::ProgramOps,
                    self.limits.program_ops,
                    u64::MAX,
                )));
                return 0;
            }
        };
        if !self.check(ResourceKind::ProgramOps, actual) {
            return 0;
        }
        self.report.authored_ops = actual;

        let mut expansion = 0_u64;
        for (index, op) in ops.iter().copied().enumerate() {
            if self.stopped {
                break;
            }
            self.path.push(VerifyPathElement::Op(index));
            if let MicroOpRef::Intrinsic { dsts, .. } | MicroOpRef::OpaqueIntrinsic { dsts, .. } =
                op
                && !self.check(ResourceKind::ValueSlots, usize_to_u64(dsts.len()))
            {
                self.path.pop();
                break;
            }
            let op_cost = match op {
                MicroOpRef::StaticIf { then, els, .. } => {
                    self.path.push(VerifyPathElement::Then);
                    let then_cost = self.scan_ops(then, level.saturating_add(1), lane);
                    self.path.pop();
                    self.path.push(VerifyPathElement::Else);
                    let else_cost = self.scan_ops(els, level.saturating_add(1), lane);
                    self.path.pop();
                    self.add_expansion(1, then_cost.max(else_cost))
                }
                MicroOpRef::Unroll { count, body } => {
                    let iterations = self.loop_iterations(count, "Unroll.count", lane);
                    self.path.push(VerifyPathElement::UnrollBody);
                    let body_lane = (iterations == Some(1)).then_some(0);
                    let body_cost = self.scan_ops(body, level.saturating_add(1), body_lane);
                    self.path.pop();
                    let expanded_body = iterations
                        .map(|count| self.multiply_expansion(body_cost, count))
                        .unwrap_or(0);
                    self.add_expansion(1, expanded_body)
                }
                MicroOpRef::VLoop { max, body, .. } => {
                    let iterations = self.loop_iterations(max, "VLoop.max", lane);
                    self.path.push(VerifyPathElement::VLoopBody);
                    let body_lane = (iterations == Some(1)).then_some(0);
                    let body_cost = self.scan_ops(body, level.saturating_add(1), body_lane);
                    self.path.pop();
                    let expanded_body = iterations
                        .map(|count| self.multiply_expansion(body_cost, count))
                        .unwrap_or(0);
                    self.add_expansion(1, expanded_body)
                }
                MicroOpRef::Return(EffectSpecRef::Rep { body, latch, .. }) => {
                    self.path.push(VerifyPathElement::RepBody);
                    let body_cost = self.scan_program(body, level.saturating_add(1), Some(0));
                    self.path.pop();
                    self.path.push(VerifyPathElement::RepLatch);
                    let latch_cost = self.scan_program(latch, level.saturating_add(1), Some(0));
                    self.path.pop();
                    let referenced = self.add_expansion(body_cost, latch_cost);
                    self.add_expansion(1, referenced)
                }
                _ => 1,
            };
            expansion = self.add_expansion(expansion, op_cost);
            self.path.pop();
        }
        expansion
    }

    fn loop_iterations(
        &mut self,
        expression: ImmExprRef<'_>,
        field: &'static str,
        lane: Option<i64>,
    ) -> Option<u64> {
        let evaluated = match (self.insn, self.entry) {
            (Some(insn), Some(entry)) => eval_for_insn(expression, insn, entry, lane, &[]),
            _ => eval_const(expression),
        };
        match evaluated {
            ConstEval::Value(value) => Some(u64::try_from(value).unwrap_or(0)),
            // Generic authoring-time verification cannot specialize dynamic
            // fields. Charge one structural iteration; concrete verification
            // below is what admits execution.
            ConstEval::Dynamic if self.insn.is_none() => Some(1),
            ConstEval::Dynamic => {
                self.emit(VerifyErrorKind::LimitExceeded(LimitExceeded::new(
                    ResourceKind::ExpansionOps,
                    self.limits.expansion_ops,
                    self.limits.expansion_ops.saturating_add(1),
                )));
                None
            }
            ConstEval::Overflow => {
                self.emit(VerifyErrorKind::ImmediateOverflow { field });
                None
            }
            ConstEval::InvalidShift(shift) => {
                self.emit(VerifyErrorKind::InvalidImmediateShift { field, shift });
                None
            }
        }
    }

    fn add_expansion(&mut self, left: u64, right: u64) -> u64 {
        let Some(actual) = left.checked_add(right) else {
            self.emit(VerifyErrorKind::LimitExceeded(LimitExceeded::new(
                ResourceKind::ExpansionOps,
                self.limits.expansion_ops,
                u64::MAX,
            )));
            return 0;
        };
        if self.check(ResourceKind::ExpansionOps, actual) {
            actual
        } else {
            0
        }
    }

    fn multiply_expansion(&mut self, left: u64, right: u64) -> u64 {
        let Some(actual) = left.checked_mul(right) else {
            self.emit(VerifyErrorKind::LimitExceeded(LimitExceeded::new(
                ResourceKind::ExpansionOps,
                self.limits.expansion_ops,
                u64::MAX,
            )));
            return 0;
        };
        if self.check(ResourceKind::ExpansionOps, actual) {
            actual
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Meta<T> {
    Unset,
    Set(T),
    Divergent,
}

/// Whether an observable effect is waiting to be included in the next
/// checkpoint. `Maybe` is produced only by an emit-time path or loop join; a
/// following unconditional `Commit` would be empty for at least one admitted
/// specialization and is therefore rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingCheckpointEffects {
    None,
    Some,
    Maybe,
}

impl PendingCheckpointEffects {
    fn merge(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Maybe
        }
    }
}

/// Width knowledge attached to one semantic value. Generic verification keeps
/// the authored expression when it cannot specialize it; concrete instruction
/// verification resolves the same expression to `Concrete` whenever possible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueWidth {
    Unknown,
    Concrete(u16),
    Symbolic(SymbolicWidth),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymbolicWidth {
    DstWidth,
    DstWidthX2,
    StackWidth,
    AddrWidth,
    AddressSize,
    MemIndexWidth(u8),
    Other,
}

fn symbolic_width(expression: ImmExprRef<'_>) -> ValueWidth {
    match expression {
        ImmExprRef::DstWidth => ValueWidth::Symbolic(SymbolicWidth::DstWidth),
        ImmExprRef::DstWidthX2 => ValueWidth::Symbolic(SymbolicWidth::DstWidthX2),
        ImmExprRef::StackWidth => ValueWidth::Symbolic(SymbolicWidth::StackWidth),
        ImmExprRef::AddrWidth => ValueWidth::Symbolic(SymbolicWidth::AddrWidth),
        ImmExprRef::AddressSize => ValueWidth::Symbolic(SymbolicWidth::AddressSize),
        ImmExprRef::MemIndexWidth(op) => ValueWidth::Symbolic(SymbolicWidth::MemIndexWidth(op)),
        _ => ValueWidth::Symbolic(SymbolicWidth::Other),
    }
}

fn merge_value_width(left: ValueWidth, right: ValueWidth) -> ValueWidth {
    match (left, right) {
        (ValueWidth::Concrete(left), ValueWidth::Concrete(right)) if left == right => {
            ValueWidth::Concrete(left)
        }
        (ValueWidth::Symbolic(left), ValueWidth::Symbolic(right))
            if left == right && !matches!(left, SymbolicWidth::Other) =>
        {
            ValueWidth::Symbolic(left)
        }
        _ => ValueWidth::Unknown,
    }
}

const VALUE_FACT_CAP: u64 = MAX_VALUE_BITS as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UIntRange {
    lo: u64,
    hi: u64,
}

impl UIntRange {
    fn exact(value: u64) -> Self {
        let value = value.min(VALUE_FACT_CAP);
        Self {
            lo: value,
            hi: value,
        }
    }

    fn hull(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ScalarFacts {
    range: Option<UIntRange>,
    exact: Option<i64>,
    definitely_nonzero: bool,
    is_minus_one: bool,
    definitely_not_minus_one: bool,
    is_signed_min: bool,
    definitely_not_signed_min: bool,
}

impl ScalarFacts {
    fn zero() -> Self {
        Self {
            range: Some(UIntRange::exact(0)),
            exact: Some(0),
            definitely_nonzero: false,
            is_minus_one: false,
            definitely_not_minus_one: true,
            is_signed_min: false,
            definitely_not_signed_min: true,
        }
    }

    fn one() -> Self {
        Self {
            range: Some(UIntRange::exact(1)),
            exact: Some(1),
            definitely_nonzero: true,
            is_minus_one: false,
            definitely_not_minus_one: true,
            is_signed_min: false,
            definitely_not_signed_min: true,
        }
    }

    fn is_zero(&self) -> bool {
        matches!(self.range, Some(UIntRange { lo: 0, hi: 0 }))
    }

    fn merge(&self, other: &Self) -> Self {
        Self {
            range: self
                .range
                .zip(other.range)
                .map(|(left, right)| left.hull(right)),
            exact: (self.exact == other.exact).then_some(self.exact).flatten(),
            definitely_nonzero: self.definitely_nonzero && other.definitely_nonzero,
            is_minus_one: self.is_minus_one && other.is_minus_one,
            definitely_not_minus_one: self.definitely_not_minus_one
                && other.definitely_not_minus_one,
            is_signed_min: self.is_signed_min && other.is_signed_min,
            definitely_not_signed_min: self.definitely_not_signed_min
                && other.definitely_not_signed_min,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompareFact {
    op: CompareOp,
    a: Slot,
    b: Slot,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ValueFacts {
    scalar: ScalarFacts,
    splat: Option<ScalarFacts>,
    comparison: Option<CompareFact>,
    /// A select-sanitized value which is otherwise identical to this source.
    sanitized_from: Option<Slot>,
}

impl ValueFacts {
    fn scalar(scalar: ScalarFacts) -> Self {
        Self {
            scalar,
            ..Self::default()
        }
    }

    fn merge(&self, other: &Self) -> Self {
        Self {
            scalar: self.scalar.merge(&other.scalar),
            splat: self
                .splat
                .as_ref()
                .zip(other.splat.as_ref())
                .map(|(left, right)| left.merge(right)),
            comparison: (self.comparison == other.comparison)
                .then_some(self.comparison)
                .flatten(),
            sanitized_from: (self.sanitized_from == other.sanitized_from)
                .then_some(self.sanitized_from)
                .flatten(),
        }
    }
}

fn concrete_width(width: ValueWidth) -> Option<u16> {
    match width {
        ValueWidth::Concrete(bits) => Some(bits),
        ValueWidth::Unknown | ValueWidth::Symbolic(_) => None,
    }
}

fn minimum_width(width: ValueWidth) -> Option<u16> {
    match width {
        ValueWidth::Concrete(bits) => Some(bits),
        // ModeProfile's stack/address widths are architecturally 16/32/64.
        ValueWidth::Symbolic(
            SymbolicWidth::StackWidth | SymbolicWidth::AddrWidth | SymbolicWidth::AddressSize,
        ) => Some(16),
        ValueWidth::Unknown | ValueWidth::Symbolic(_) => None,
    }
}

fn scalar_from_const(value: i64, width: ValueWidth) -> ScalarFacts {
    let Some(bits) = concrete_width(width) else {
        return match value {
            0 => ScalarFacts::zero(),
            1 => ScalarFacts::one(),
            -1 => ScalarFacts {
                exact: Some(-1),
                definitely_nonzero: true,
                is_minus_one: true,
                definitely_not_signed_min: true,
                ..ScalarFacts::default()
            },
            value if value > 0 => ScalarFacts {
                range: Some(UIntRange::exact(value as u64)),
                exact: Some(value),
                definitely_nonzero: true,
                definitely_not_minus_one: true,
                definitely_not_signed_min: true,
                ..ScalarFacts::default()
            },
            _ => ScalarFacts {
                exact: Some(value),
                definitely_nonzero: true,
                definitely_not_minus_one: value != -1,
                ..ScalarFacts::default()
            },
        };
    };

    if bits <= 64 {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        };
        let raw = (value as u64) & mask;
        let signed_min = 1_u64 << (bits - 1);
        ScalarFacts {
            range: Some(UIntRange::exact(raw)),
            exact: Some(raw as i64),
            definitely_nonzero: raw != 0,
            is_minus_one: raw == mask,
            definitely_not_minus_one: raw != mask,
            is_signed_min: raw == signed_min,
            definitely_not_signed_min: raw != signed_min,
        }
    } else {
        ScalarFacts {
            range: (value >= 0).then(|| UIntRange::exact(value as u64)),
            exact: Some(value),
            definitely_nonzero: value != 0,
            is_minus_one: value == -1,
            definitely_not_minus_one: value != -1,
            is_signed_min: false,
            definitely_not_signed_min: true,
        }
    }
}

fn unsigned_limit(width: ValueWidth) -> Option<u64> {
    let bits = concrete_width(width)?;
    if bits >= 10 {
        Some(VALUE_FACT_CAP)
    } else {
        Some((1_u64 << bits) - 1)
    }
}

fn transfer_conversion(
    source: &ScalarFacts,
    from: ValueWidth,
    to: ValueWidth,
    signed: bool,
    truncate: bool,
) -> ScalarFacts {
    let mut result = source.clone();
    result.exact = source.exact;
    if truncate && from == to {
        return result;
    }
    if truncate {
        if let Some(limit) = unsigned_limit(to) {
            result.range = Some(
                source
                    .range
                    .map(|range| UIntRange {
                        lo: if range.hi < VALUE_FACT_CAP && range.hi <= limit {
                            range.lo
                        } else {
                            0
                        },
                        hi: range.hi.min(limit),
                    })
                    .unwrap_or(UIntRange { lo: 0, hi: limit }),
            );
        } else {
            result.range = None;
        }
        if let (Some(value), Some(bits)) = (source.exact, concrete_width(to)) {
            return scalar_from_const(value, ValueWidth::Concrete(bits));
        }
        result.definitely_nonzero = source.is_minus_one || result.range.is_some_and(|r| r.lo > 0);
        result.definitely_not_minus_one = result.range.is_some_and(|r| {
            r.hi < VALUE_FACT_CAP && unsigned_limit(to).is_some_and(|limit| r.hi < limit)
        });
        result.is_signed_min = false;
        result.definitely_not_signed_min = false;
    } else if signed {
        if let (Some(value), Some(bits)) = (source.exact, concrete_width(from))
            && bits <= 64
        {
            let value = if bits == 64 {
                value
            } else {
                (value << (64 - bits)) >> (64 - bits)
            };
            return scalar_from_const(value, to);
        }
        let positive = concrete_width(from).is_some_and(|bits| {
            bits > 0
                && source
                    .range
                    .is_some_and(|range| range.hi < (1_u64 << bits.min(63).saturating_sub(1)))
        });
        if !positive && !source.is_minus_one {
            result.range = None;
        }
        result.is_minus_one = source.is_minus_one;
        result.definitely_not_minus_one = source.definitely_not_minus_one;
        if concrete_width(from)
            .zip(concrete_width(to))
            .is_some_and(|(from, to)| to > from)
        {
            result.is_signed_min = false;
            result.definitely_not_signed_min = true;
        }
    } else if concrete_width(from)
        .zip(concrete_width(to))
        .is_some_and(|(from, to)| to > from)
    {
        if let (Some(value), Some(bits)) = (source.exact, concrete_width(from)) {
            if bits < 64 {
                return scalar_from_const(((value as u64) & ((1u64 << bits) - 1)) as i64, to);
            }
            if value < 0 {
                result.exact = None;
            }
        }
        result.is_minus_one = false;
        result.definitely_not_minus_one = true;
        result.is_signed_min = false;
        result.definitely_not_signed_min = true;
    }
    result
}

fn capped_add(left: u64, right: u64) -> u64 {
    left.saturating_add(right).min(VALUE_FACT_CAP)
}

fn transfer_binop(
    op: IntegerBinOp,
    left: &ScalarFacts,
    right: &ScalarFacts,
    width: ValueWidth,
) -> ScalarFacts {
    let mut result = ScalarFacts::default();
    match op {
        IntegerBinOp::UMin => {
            result.range = match (left.range, right.range) {
                (Some(left), Some(right)) => Some(UIntRange {
                    lo: left.lo.min(right.lo),
                    hi: left.hi.min(right.hi),
                }),
                // Even an otherwise unknown unsigned operand cannot make a
                // minimum exceed the known operand's upper bound.
                (Some(range), None) | (None, Some(range)) => Some(UIntRange {
                    lo: 0,
                    hi: range.hi,
                }),
                (None, None) => None,
            };
        }
        IntegerBinOp::UMax => {
            // Maximum cannot remove a nonzero operand. A missing upper bound
            // remains the cap sentinel; do not turn it into a finite shift bound.
            result.definitely_nonzero = left.definitely_nonzero || right.definitely_nonzero;
            result.range = match (left.range, right.range) {
                (Some(l), Some(r)) => Some(UIntRange {
                    lo: l.lo.max(r.lo),
                    hi: l.hi.max(r.hi),
                }),
                (Some(r), None) | (None, Some(r)) => Some(UIntRange {
                    lo: r.lo,
                    hi: VALUE_FACT_CAP,
                }),
                _ => None,
            };
        }
        IntegerBinOp::UDiv => {
            if let (Some(l), Some(r)) = (left.range, right.range)
                && r.lo > 0
            {
                result.range = Some(UIntRange {
                    lo: if r.hi == VALUE_FACT_CAP {
                        0
                    } else {
                        l.lo / r.hi
                    },
                    hi: if l.hi == VALUE_FACT_CAP {
                        VALUE_FACT_CAP
                    } else {
                        l.hi / r.lo
                    },
                });
            }
        }
        IntegerBinOp::SubSatU => {
            result.range = match (left.range, right.range) {
                (Some(left), Some(right)) => Some(UIntRange {
                    // The cap represents any value >= MAX_VALUE_BITS. A
                    // subtraction must not turn that sentinel into a finite
                    // upper bound which could incorrectly prove a shift safe.
                    lo: if right.hi == VALUE_FACT_CAP {
                        0
                    } else {
                        left.lo.saturating_sub(right.hi)
                    },
                    hi: if left.hi == VALUE_FACT_CAP {
                        VALUE_FACT_CAP
                    } else {
                        left.hi.saturating_sub(right.lo)
                    },
                }),
                (Some(left), None) => Some(UIntRange { lo: 0, hi: left.hi }),
                _ => None,
            };
        }
        IntegerBinOp::And => {
            result.range = match (left.range, right.range) {
                (Some(left), Some(right)) => Some(UIntRange {
                    lo: 0,
                    hi: left.hi.min(right.hi),
                }),
                (Some(range), None) | (None, Some(range)) => Some(UIntRange {
                    lo: 0,
                    hi: range.hi,
                }),
                (None, None) => None,
            };
        }
        IntegerBinOp::Add => {
            result.range = left.range.zip(right.range).and_then(|(left, right)| {
                let hi = left.hi.checked_add(right.hi)?;
                let limit = unsigned_limit(width)?;
                (hi <= limit).then_some(UIntRange {
                    lo: capped_add(left.lo, right.lo),
                    hi: hi.min(VALUE_FACT_CAP),
                })
            });
        }
        IntegerBinOp::Sub => {
            result.range = left.range.zip(right.range).and_then(|(left, right)| {
                if left.lo >= right.hi {
                    Some(UIntRange {
                        lo: if right.hi == VALUE_FACT_CAP {
                            0
                        } else {
                            left.lo - right.hi
                        },
                        hi: if left.hi == VALUE_FACT_CAP {
                            VALUE_FACT_CAP
                        } else {
                            left.hi.saturating_sub(right.lo)
                        },
                    })
                } else {
                    None
                }
            });
        }
        IntegerBinOp::Mul => {
            result.range = left.range.zip(right.range).and_then(|(left, right)| {
                let hi = left.hi.checked_mul(right.hi)?;
                let limit = unsigned_limit(width)?;
                (hi <= limit).then_some(UIntRange {
                    lo: left.lo.saturating_mul(right.lo).min(VALUE_FACT_CAP),
                    hi: hi.min(VALUE_FACT_CAP),
                })
            });
        }
        IntegerBinOp::URem => {
            if let Some(divisor) = right
                .range
                .filter(|range| range.lo > 0 && range.hi < VALUE_FACT_CAP)
            {
                result.range = Some(UIntRange {
                    lo: 0,
                    hi: divisor.hi.saturating_sub(1),
                });
            }
        }
        IntegerBinOp::Shl => {
            if let (Some(value), Some(count)) =
                (left.range, right.range.filter(|range| range.lo == range.hi))
            {
                let count = count.lo;
                if count < 64 {
                    let limit = unsigned_limit(width).unwrap_or(VALUE_FACT_CAP);
                    if value.hi <= (limit >> count) {
                        result.range = Some(UIntRange {
                            lo: value
                                .lo
                                .checked_shl(count as u32)
                                .unwrap_or(u64::MAX)
                                .min(VALUE_FACT_CAP),
                            hi: value
                                .hi
                                .checked_shl(count as u32)
                                .unwrap_or(u64::MAX)
                                .min(VALUE_FACT_CAP),
                        });
                    }
                }
            }
        }
        IntegerBinOp::LShr | IntegerBinOp::AShr => {
            if let (Some(value), Some(count)) = (
                left.range,
                right
                    .range
                    .filter(|range| range.lo == range.hi && range.lo < 64),
            ) {
                result.range = Some(UIntRange {
                    lo: value.lo >> count.lo,
                    hi: value.hi >> count.lo,
                });
            }
        }
        _ => {}
    }

    if let (Some(left), Some(right)) = (left.exact, right.exact) {
        result.exact = match op {
            IntegerBinOp::Add => left.checked_add(right),
            IntegerBinOp::Sub => left.checked_sub(right),
            IntegerBinOp::Mul => left.checked_mul(right),
            IntegerBinOp::And => Some(left & right),
            IntegerBinOp::Or => Some(left | right),
            IntegerBinOp::Xor => Some(left ^ right),
            IntegerBinOp::URem if right != 0 => left.checked_rem(right),
            IntegerBinOp::UDiv if left >= 0 && right > 0 => left.checked_div(right),
            IntegerBinOp::UMax if left >= 0 && right >= 0 => Some(left.max(right)),
            IntegerBinOp::UMin if left >= 0 && right >= 0 => Some(left.min(right)),
            IntegerBinOp::Shl if (0..64).contains(&right) => left.checked_shl(right as u32),
            IntegerBinOp::LShr if (0..64).contains(&right) => Some(((left as u64) >> right) as i64),
            IntegerBinOp::AShr if (0..64).contains(&right) => Some(left >> right),
            _ => None,
        };
    }
    if let Some(value) = result.exact {
        let exact = scalar_from_const(value, width);
        result.definitely_nonzero = exact.definitely_nonzero;
        result.is_minus_one = exact.is_minus_one;
        result.definitely_not_minus_one = exact.definitely_not_minus_one;
        result.is_signed_min = exact.is_signed_min;
        result.definitely_not_signed_min = exact.definitely_not_signed_min;
        result.range = exact.range.or(result.range);
    } else if result.range.is_some_and(|range| range.lo > 0) {
        result.definitely_nonzero = true;
    }
    result
}

#[derive(Clone)]
struct GuardedWidth {
    guard: Vec<PredFact>,
    width: ValueWidth,
}

#[derive(Clone)]
struct GuardedFacts {
    guard: Vec<PredFact>,
    facts: ValueFacts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ArchitecturalWrite {
    source: Slot,
    source_definition: Option<Vec<VerifyPathElement>>,
    destination_width: ValueWidth,
}

#[derive(Clone)]
struct FlowState {
    defs: Vec<bool>,
    definitions: Vec<Option<Vec<VerifyPathElement>>>,
    widths: Vec<ValueWidth>,
    facts: Vec<ValueFacts>,
    guarded_defs: Vec<Vec<Vec<PredFact>>>,
    guarded_widths: Vec<Vec<GuardedWidth>>,
    guarded_facts: Vec<Vec<GuardedFacts>>,
    assumptions: Vec<PredFact>,
    falls_through: bool,
    transaction: Meta<TransactionModel>,
    progress: Meta<ProgressModel>,
    observable_effect: bool,
    pending_checkpoint_effects: PendingCheckpointEffects,
    architectural_writes: Vec<ArchitecturalWrite>,
}

impl FlowState {
    fn new(n_slots: u16) -> Self {
        Self {
            defs: vec![false; n_slots as usize],
            definitions: vec![None; n_slots as usize],
            widths: vec![ValueWidth::Unknown; n_slots as usize],
            facts: vec![ValueFacts::default(); n_slots as usize],
            guarded_defs: vec![Vec::new(); n_slots as usize],
            guarded_widths: vec![Vec::new(); n_slots as usize],
            guarded_facts: vec![Vec::new(); n_slots as usize],
            assumptions: Vec::new(),
            falls_through: true,
            transaction: Meta::Unset,
            progress: Meta::Unset,
            observable_effect: false,
            pending_checkpoint_effects: PendingCheckpointEffects::None,
            architectural_writes: Vec::new(),
        }
    }

    fn observe_effect(&mut self) {
        self.observable_effect = true;
        self.pending_checkpoint_effects = PendingCheckpointEffects::Some;
    }

    fn observe_exception(&mut self) {
        self.observable_effect = true;
    }

    fn assumed(&self, pred: BuildPred) -> Option<bool> {
        self.assumptions
            .iter()
            .find(|fact| same_pred(fact.pred, pred))
            .map(|fact| fact.value)
    }

    fn assume(&mut self, pred: BuildPred, value: bool) {
        if self.assumed(pred).is_none() {
            self.assumptions.push(PredFact { pred, value });
        }
    }

    fn guard_is_active(&self, guard: &[PredFact]) -> bool {
        guard.iter().all(|required| {
            self.assumptions.iter().any(|actual| {
                actual.value == required.value && same_pred(actual.pred, required.pred)
            })
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct PredFact {
    pred: BuildPred,
    value: bool,
}

struct Verifier<'a> {
    limits: &'a ResourceLimits,
    path: Vec<VerifyPathElement>,
    diagnostics: Vec<VerifyDiagnostic>,
    diagnostics_saturated: bool,
    report: VerifyReport,
    programs: HashSet<usize>,
    insn: Option<&'a dyn InsnView>,
    entry: Option<&'a SemEntry>,
    current_lane: Option<i64>,
    /// Lanes of the loops enclosing the current op (outermost first; the
    /// bottom entry is the top level's), for [`ImmExprRef::OuterLane`].
    outer_lanes: Vec<Option<i64>>,
    instruction_choices: HashMap<crate::ChoiceKey, ChoiceRequestShape>,
    persistent_choices: HashMap<(crate::ChoiceScope, crate::ChoiceKey), ChoiceRequestShape>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ChoiceRequestShape {
    bits: u16,
    kind: crate::ChoiceKind,
    scope: crate::ChoiceScope,
    domain: ChoiceDomainShape,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ChoiceDomainShape {
    Any,
    Masked {
        known_zero: Vec<u64>,
        known_one: Vec<u64>,
    },
    UnsignedRange {
        min: Vec<u64>,
        max: Vec<u64>,
    },
    Finite(Vec<Vec<u64>>),
}

impl ChoiceRequestShape {
    fn from_request(request: crate::ChoiceRequestRef<'_>) -> Self {
        let domain = match request.domain {
            ChoiceDomainRef::Any => ChoiceDomainShape::Any,
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => ChoiceDomainShape::Masked {
                known_zero: known_zero.to_vec(),
                known_one: known_one.to_vec(),
            },
            ChoiceDomainRef::UnsignedRange { min, max } => ChoiceDomainShape::UnsignedRange {
                min: min.to_vec(),
                max: max.to_vec(),
            },
            ChoiceDomainRef::Finite(alternatives) => ChoiceDomainShape::Finite(
                alternatives
                    .iter()
                    .map(|alternative| alternative.limbs.to_vec())
                    .collect(),
            ),
        };
        Self {
            bits: request.bits,
            kind: request.kind,
            scope: request.scope,
            domain,
        }
    }
}

impl<'a> Verifier<'a> {
    fn new(limits: &'a ResourceLimits) -> Self {
        Self {
            limits,
            path: Vec::new(),
            diagnostics: Vec::new(),
            diagnostics_saturated: false,
            report: VerifyReport::default(),
            programs: HashSet::new(),
            insn: None,
            entry: None,
            current_lane: None,
            outer_lanes: Vec::new(),
            instruction_choices: HashMap::new(),
            persistent_choices: HashMap::new(),
        }
    }

    fn new_for_insn(
        insn: &'a dyn InsnView,
        entry: &'a SemEntry,
        limits: &'a ResourceLimits,
    ) -> Self {
        Self {
            insn: Some(insn),
            entry: Some(entry),
            ..Self::new(limits)
        }
    }

    fn finish(self) -> Result<VerifyReport, VerifyErrors> {
        if self.diagnostics.is_empty() {
            Ok(self.report)
        } else {
            Err(VerifyErrors {
                diagnostics: self.diagnostics,
            })
        }
    }

    fn emit(&mut self, kind: VerifyErrorKind) {
        push_diagnostic(
            &mut self.diagnostics,
            &self.path,
            kind,
            self.limits,
            &mut self.diagnostics_saturated,
        );
    }

    fn require(&mut self, operation: &'static str, requirement: PartialOpRequirement) {
        if self.insn.is_some() {
            self.emit(VerifyErrorKind::UnprovenPartialOperation {
                operation,
                requirement,
            });
        } else {
            let obligation = VerifyObligation {
                path: MicroOpPath(self.path.clone()),
                operation,
                requirement,
            };
            if !self.report.obligations.contains(&obligation) {
                self.report.obligations.push(obligation);
            }
        }
    }

    fn verify_program(
        &mut self,
        program: &SemProgramRef<'_>,
        state: FlowState,
        depth: usize,
        lane: Option<i64>,
    ) -> FlowState {
        let identity = program as *const SemProgramRef<'_> as usize;
        if !self.programs.insert(identity) {
            self.emit(VerifyErrorKind::RecursiveProgramReference);
            return state;
        }
        // A referenced program has its own loop nesting.
        let outer_lanes = std::mem::take(&mut self.outer_lanes);
        let result = self.verify_ops(program.ops, state, program.n_slots, depth, false, lane);
        self.outer_lanes = outer_lanes;
        self.programs.remove(&identity);
        result
    }

    fn read(&mut self, state: &FlowState, slot: Slot, n_slots: u16, depth: usize) -> ValueWidth {
        self.slot_capacity(slot, n_slots, SlotAccess::Read, depth);
        let definitely_defined = state.defs.get(slot as usize).copied().unwrap_or(false);
        let conditionally_defined = state
            .guarded_defs
            .get(slot as usize)
            .is_some_and(|guards| guards.iter().any(|guard| state.guard_is_active(guard)));
        if !definitely_defined && !conditionally_defined {
            self.emit(VerifyErrorKind::ReadBeforeDefinition { slot });
            return ValueWidth::Unknown;
        }
        if definitely_defined {
            let width = state
                .widths
                .get(slot as usize)
                .copied()
                .unwrap_or(ValueWidth::Unknown);
            if !matches!(width, ValueWidth::Unknown) {
                return width;
            }
        }

        state
            .guarded_widths
            .get(slot as usize)
            .into_iter()
            .flatten()
            .filter(|candidate| state.guard_is_active(&candidate.guard))
            .map(|candidate| candidate.width)
            .reduce(merge_value_width)
            .unwrap_or(ValueWidth::Unknown)
    }

    fn facts(&self, state: &FlowState, slot: Slot) -> ValueFacts {
        let index = slot as usize;
        if state.defs.get(index).copied().unwrap_or(false) {
            let mut facts = state.facts.get(index).cloned().unwrap_or_default();
            if facts.scalar.range.is_none()
                && let Some(limit) = state.widths.get(index).and_then(|w| unsigned_limit(*w))
            {
                facts.scalar.range = Some(UIntRange {
                    lo: 0,
                    hi: limit.min(VALUE_FACT_CAP),
                });
            }
            return facts;
        }
        state
            .guarded_facts
            .get(index)
            .into_iter()
            .flatten()
            .filter(|candidate| state.guard_is_active(&candidate.guard))
            .map(|candidate| candidate.facts.clone())
            .reduce(|left, right| left.merge(&right))
            .unwrap_or_default()
    }

    fn write(
        &mut self,
        state: &mut FlowState,
        slot: Slot,
        width: ValueWidth,
        n_slots: u16,
        depth: usize,
    ) {
        self.slot_capacity(slot, n_slots, SlotAccess::Write, depth);
        if let Some(defined) = state.defs.get_mut(slot as usize) {
            *defined = true;
        }
        if let Some(definition) = state.definitions.get_mut(slot as usize) {
            *definition = Some(self.path.clone());
        }
        if let Some(slot_width) = state.widths.get_mut(slot as usize) {
            *slot_width = width;
        }
        if let Some(slot_facts) = state.facts.get_mut(slot as usize) {
            *slot_facts = ValueFacts::default();
        }
        if !state.assumptions.is_empty() {
            let guard = state.assumptions.clone();
            if let Some(guards) = state.guarded_defs.get_mut(slot as usize)
                && !guards.iter().any(|existing| same_guard(existing, &guard))
            {
                guards.push(guard);
            }
            if let Some(widths) = state.guarded_widths.get_mut(slot as usize) {
                if let Some(existing) = widths
                    .iter_mut()
                    .find(|existing| same_guard(&existing.guard, &state.assumptions))
                {
                    existing.width = width;
                } else {
                    widths.push(GuardedWidth {
                        guard: state.assumptions.clone(),
                        width,
                    });
                }
            }
            if let Some(facts) = state.guarded_facts.get_mut(slot as usize) {
                if let Some(existing) = facts
                    .iter_mut()
                    .find(|existing| same_guard(&existing.guard, &state.assumptions))
                {
                    existing.facts = ValueFacts::default();
                } else {
                    facts.push(GuardedFacts {
                        guard: state.assumptions.clone(),
                        facts: ValueFacts::default(),
                    });
                }
            }
        }
    }

    fn record_architectural_write(
        &self,
        state: &mut FlowState,
        source: Slot,
        destination_width: ValueWidth,
    ) {
        state.architectural_writes.push(ArchitecturalWrite {
            source,
            source_definition: state
                .definitions
                .get(usize::from(source))
                .cloned()
                .flatten(),
            destination_width,
        });
    }

    fn set_facts(&self, state: &mut FlowState, slot: Slot, facts: ValueFacts) {
        if let Some(slot_facts) = state.facts.get_mut(slot as usize) {
            *slot_facts = facts.clone();
        }
        if !state.assumptions.is_empty()
            && let Some(guarded) = state.guarded_facts.get_mut(slot as usize)
        {
            if let Some(existing) = guarded
                .iter_mut()
                .find(|existing| same_guard(&existing.guard, &state.assumptions))
            {
                existing.facts = facts;
            } else {
                guarded.push(GuardedFacts {
                    guard: state.assumptions.clone(),
                    facts,
                });
            }
        }
    }

    fn slot_capacity(&mut self, slot: Slot, n_slots: u16, access: SlotAccess, depth: usize) {
        let required = u64::from(slot) + 1;
        if let Err(error) = self.limits.check(ResourceKind::ValueSlots, required) {
            self.emit(VerifyErrorKind::LimitExceeded(error));
        }
        if depth == 0 {
            self.report.required_slots = self
                .report
                .required_slots
                .max(u32::from(slot).saturating_add(1));
        }
        if slot >= n_slots {
            self.emit(VerifyErrorKind::SlotOutOfBounds {
                slot,
                n_slots,
                access,
            });
        }
    }

    fn operand(&mut self, operand: u8) {
        let referenced = u16::from(operand) + 1;
        self.report.referenced_operands = self.report.referenced_operands.max(referenced);
        if let Err(error) = self
            .limits
            .check(ResourceKind::InstructionOperands, u64::from(referenced))
        {
            self.emit(VerifyErrorKind::LimitExceeded(error));
        }
    }

    fn eval(&self, expression: ImmExprRef<'_>) -> ConstEval {
        match (self.insn, self.entry) {
            (Some(insn), Some(entry)) => eval_for_insn(
                expression,
                insn,
                entry,
                self.current_lane,
                &self.outer_lanes,
            ),
            _ => eval_const(expression),
        }
    }

    fn width(&mut self, expression: ImmExprRef<'_>, field: &'static str) -> ValueWidth {
        self.width_bounded(expression, field, MAX_VALUE_BITS)
    }

    fn storage_width(&mut self, expression: ImmExprRef<'_>, field: &'static str) -> ValueWidth {
        self.width_bounded(expression, field, MAX_STORAGE_BITS)
    }

    fn width_bounded(
        &mut self,
        expression: ImmExprRef<'_>,
        field: &'static str,
        maximum: i64,
    ) -> ValueWidth {
        self.immediate(expression, field);
        match self.eval(expression) {
            ConstEval::Value(value) if !(1..=maximum).contains(&value) => {
                self.emit(VerifyErrorKind::InvalidWidth { field, value });
                ValueWidth::Unknown
            }
            ConstEval::Value(value) => ValueWidth::Concrete(value as u16),
            ConstEval::Overflow => {
                self.emit(VerifyErrorKind::ImmediateOverflow { field });
                ValueWidth::Unknown
            }
            ConstEval::InvalidShift(shift) => {
                self.emit(VerifyErrorKind::InvalidImmediateShift { field, shift });
                ValueWidth::Unknown
            }
            ConstEval::Dynamic => symbolic_width(expression),
        }
    }

    fn count(&mut self, expression: ImmExprRef<'_>, field: &'static str) {
        self.immediate(expression, field);
        match self.eval(expression) {
            ConstEval::Value(value) if value < 0 || value > i64::from(u16::MAX) => {
                self.emit(VerifyErrorKind::InvalidCount { field, value });
            }
            ConstEval::Overflow => self.emit(VerifyErrorKind::ImmediateOverflow { field }),
            ConstEval::InvalidShift(shift) => {
                self.emit(VerifyErrorKind::InvalidImmediateShift { field, shift });
            }
            ConstEval::Dynamic | ConstEval::Value(_) => {}
        }
    }

    fn immediate(&mut self, expression: ImmExprRef<'_>, field: &'static str) {
        visit_imm_operands(expression, &mut |operand| self.operand(operand));
        if let Some(insn) = self.insn {
            let mut value_operands = Vec::new();
            visit_imm_value_operands(expression, &mut |operand| value_operands.push(operand));
            for operand in value_operands {
                if usize::from(operand) >= insn.operand_count() {
                    continue;
                }
                match insn.operand(usize::from(operand)) {
                    OperandView::Immediate(immediate) if immediate.bits() <= 64 => {}
                    OperandView::Immediate(immediate) => {
                        self.emit(VerifyErrorKind::ImmediateOperandTooWide {
                            operand,
                            bits: immediate.bits(),
                            maximum: 64,
                        });
                    }
                    _ => self.emit(VerifyErrorKind::ExpectedImmediateOperand { operand }),
                }
            }
            let mut selector_operands = Vec::new();
            visit_system_register_operands(expression, &mut |operand| {
                selector_operands.push(operand)
            });
            for operand in selector_operands {
                if usize::from(operand) >= insn.operand_count() {
                    continue;
                }
                if !matches!(
                    insn.operand(usize::from(operand)),
                    OperandView::SystemRegister(_)
                ) {
                    self.emit(VerifyErrorKind::ExpectedSystemRegisterOperand { operand });
                }
            }
            if mentions_embedded_rounding(expression)
                && let Some(mode) = insn.embedded_rounding()
                && crate::vm::embedded_rounding_selector(Some(mode)).is_none()
            {
                self.emit(VerifyErrorKind::UnencodableEmbeddedRounding { mode });
            }
        }
        // Encoding-derived leaves verify symbolically (a structural
        // representative carries no bytes); execution preflights them.
        if mentions_leaf(expression, &|leaf| matches!(leaf, ImmExprRef::InsnWord)) {
            self.report.requires_insn_word = true;
        }
        if mentions_leaf(expression, &|leaf| matches!(leaf, ImmExprRef::X86FpuOpcode)) {
            self.report.requires_x86_fpu_opcode = true;
        }
        let enclosing_loops = self.outer_lanes.len();
        if let Some(depth) = first_out_of_scope_outer_lane(expression, enclosing_loops) {
            self.emit(VerifyErrorKind::OuterLaneOutOfScope {
                depth,
                enclosing_loops,
            });
        }
        match self.eval(expression) {
            ConstEval::Overflow => self.emit(VerifyErrorKind::ImmediateOverflow { field }),
            ConstEval::InvalidShift(shift) => {
                self.emit(VerifyErrorKind::InvalidImmediateShift { field, shift });
            }
            ConstEval::Dynamic | ConstEval::Value(_) => {}
        }
    }

    fn expect_width(
        &mut self,
        operation: &'static str,
        slot: Slot,
        actual: ValueWidth,
        expected: ValueWidth,
    ) {
        if let (ValueWidth::Concrete(actual), ValueWidth::Concrete(expected)) = (actual, expected)
            && actual != expected
        {
            self.emit(VerifyErrorKind::WidthMismatch {
                operation,
                slot,
                expected,
                actual,
            });
        }
    }

    fn expect_one_bit(&mut self, operation: &'static str, slot: Slot, actual: ValueWidth) {
        if let ValueWidth::Concrete(actual) = actual
            && actual != 1
        {
            self.emit(VerifyErrorKind::ExpectedOneBit {
                operation,
                slot,
                actual,
            });
        }
    }

    fn check_conversion(
        &mut self,
        operation: &'static str,
        from: ValueWidth,
        to: ValueWidth,
        widening: bool,
    ) {
        if let (ValueWidth::Concrete(from), ValueWidth::Concrete(to)) = (from, to) {
            let invalid = if widening { to < from } else { to > from };
            if invalid {
                self.emit(VerifyErrorKind::InvalidConversionDirection {
                    operation,
                    from,
                    to,
                });
            }
        }
    }

    fn vector_width(
        &mut self,
        elem_bits: ImmExprRef<'_>,
        lanes: ImmExprRef<'_>,
        field: &'static str,
    ) -> ValueWidth {
        let elem = self.width(elem_bits, field);
        self.count(lanes, field);
        match (self.eval(elem_bits), self.eval(lanes)) {
            (_, ConstEval::Value(lanes)) if lanes <= 0 => {
                self.emit(VerifyErrorKind::InvalidCount {
                    field,
                    value: lanes,
                });
                ValueWidth::Unknown
            }
            (ConstEval::Value(elem), ConstEval::Value(lanes)) if elem > 0 && lanes > 0 => {
                match elem.checked_mul(lanes) {
                    Some(total) if total <= MAX_VALUE_BITS => ValueWidth::Concrete(total as u16),
                    Some(total) => {
                        self.emit(VerifyErrorKind::InvalidWidth {
                            field,
                            value: total,
                        });
                        ValueWidth::Unknown
                    }
                    None => {
                        self.emit(VerifyErrorKind::ImmediateOverflow { field });
                        ValueWidth::Unknown
                    }
                }
            }
            _ => {
                let _ = elem;
                ValueWidth::Unknown
            }
        }
    }

    fn doubled_width(&mut self, width: ValueWidth, field: &'static str) -> ValueWidth {
        match width {
            ValueWidth::Concrete(bits) => match bits.checked_mul(2) {
                Some(total) if i64::from(total) <= MAX_VALUE_BITS => ValueWidth::Concrete(total),
                Some(total) => {
                    self.emit(VerifyErrorKind::InvalidWidth {
                        field,
                        value: i64::from(total),
                    });
                    ValueWidth::Unknown
                }
                None => {
                    self.emit(VerifyErrorKind::ImmediateOverflow { field });
                    ValueWidth::Unknown
                }
            },
            ValueWidth::Symbolic(SymbolicWidth::DstWidth) => {
                ValueWidth::Symbolic(SymbolicWidth::DstWidthX2)
            }
            ValueWidth::Unknown | ValueWidth::Symbolic(_) => ValueWidth::Unknown,
        }
    }

    fn binop_result_width(
        &mut self,
        op: Option<crate::ops::BinOp>,
        width: ValueWidth,
        field: &'static str,
    ) -> ValueWidth {
        if matches!(
            op,
            Some(crate::ops::BinOp::MulWideU | crate::ops::BinOp::MulWideS)
        ) {
            self.doubled_width(width, field)
        } else {
            width
        }
    }

    fn check_partial_scalar(
        &mut self,
        op: IntegerBinOp,
        left: &ScalarFacts,
        right: &ScalarFacts,
        width: ValueWidth,
    ) {
        let operation = match op {
            IntegerBinOp::Shl => "Shl",
            IntegerBinOp::LShr => "LShr",
            IntegerBinOp::AShr => "AShr",
            IntegerBinOp::Rol => "Rol",
            IntegerBinOp::Ror => "Ror",
            IntegerBinOp::UDiv => "UDiv",
            IntegerBinOp::SDiv => "SDiv",
            IntegerBinOp::URem => "URem",
            IntegerBinOp::SRem => "SRem",
            _ => return,
        };

        match op {
            IntegerBinOp::Shl
            | IntegerBinOp::LShr
            | IntegerBinOp::AShr
            | IntegerBinOp::Rol
            | IntegerBinOp::Ror => match (right.range, minimum_width(width)) {
                (Some(range), Some(width)) if range.hi < u64::from(width) => {}
                (Some(range), Some(width)) if range.lo >= u64::from(width) => {
                    self.emit(VerifyErrorKind::ShiftCountOutOfBounds {
                        operation,
                        count: range.lo,
                        width,
                    });
                }
                _ => self.require(operation, PartialOpRequirement::ShiftCountBelowWidth),
            },
            IntegerBinOp::UDiv | IntegerBinOp::URem => {
                if right.is_zero() {
                    self.emit(VerifyErrorKind::DivisionByZero { operation });
                } else if !right.definitely_nonzero {
                    self.require(operation, PartialOpRequirement::NonZeroDivisor);
                }
            }
            IntegerBinOp::SDiv | IntegerBinOp::SRem => {
                if right.is_zero() {
                    self.emit(VerifyErrorKind::DivisionByZero { operation });
                    return;
                }
                if !right.definitely_nonzero {
                    self.require(operation, PartialOpRequirement::NonZeroDivisor);
                }
                if left.is_signed_min && right.is_minus_one {
                    self.emit(VerifyErrorKind::SignedDivisionOverflow { operation });
                } else if !left.definitely_not_signed_min && !right.definitely_not_minus_one {
                    // The neutral SRem result is defined for MIN % -1, but the
                    // default LLVM lowering is not. Requiring the same proof here
                    // prevents a backend-valid program from manufacturing poison.
                    self.require(operation, PartialOpRequirement::RepresentableSignedQuotient);
                }
            }
            _ => {}
        }
    }

    fn check_partial_binop(
        &mut self,
        state: &FlowState,
        op: IntegerBinOp,
        a: Slot,
        b: Slot,
        width: ValueWidth,
    ) {
        let left = self.facts(state, a);
        let right = self.facts(state, b);
        self.check_partial_scalar(op, &left.scalar, &right.scalar, width);
    }

    fn check_partial_vec_binop(
        &mut self,
        state: &FlowState,
        op: IntegerBinOp,
        a: Slot,
        b: Slot,
        elem_width: ValueWidth,
    ) {
        let left = self.facts(state, a);
        let right = self.facts(state, b);
        let left = left.splat.as_ref().unwrap_or(&left.scalar);
        let Some(right) = right.splat.as_ref() else {
            if matches!(
                op,
                IntegerBinOp::Shl
                    | IntegerBinOp::LShr
                    | IntegerBinOp::AShr
                    | IntegerBinOp::Rol
                    | IntegerBinOp::Ror
                    | IntegerBinOp::UDiv
                    | IntegerBinOp::SDiv
                    | IntegerBinOp::URem
                    | IntegerBinOp::SRem
            ) {
                let requirement = if matches!(
                    op,
                    IntegerBinOp::Shl
                        | IntegerBinOp::LShr
                        | IntegerBinOp::AShr
                        | IntegerBinOp::Rol
                        | IntegerBinOp::Ror
                ) {
                    PartialOpRequirement::ShiftCountBelowWidth
                } else {
                    PartialOpRequirement::NonZeroDivisor
                };
                self.require("VecBinOp", requirement);
            }
            return;
        };
        self.check_partial_scalar(op, left, right, elem_width);
    }

    fn select_facts(&self, state: &FlowState, cond: Slot, a: Slot, b: Slot) -> ValueFacts {
        let a_facts = self.facts(state, a);
        let b_facts = self.facts(state, b);
        if let Some(condition) = self.facts(state, cond).scalar.range
            && condition.lo == condition.hi
        {
            if condition.lo == 0 {
                return b_facts;
            }
            return a_facts;
        }
        let mut result = a_facts.merge(&b_facts);
        let Some(compare) = self.facts(state, cond).comparison else {
            return result;
        };

        // Common totalization: x < limit ? x : 0.
        if matches!(compare.op, CompareOp::ULt)
            && a == compare.a
            && b_facts.scalar.is_zero()
            && let Some(limit) = self
                .facts(state, compare.b)
                .scalar
                .range
                .filter(|range| range.lo == range.hi && range.lo > 0)
        {
            result.scalar.range = Some(UIntRange {
                lo: 0,
                hi: limit.hi - 1,
            });
        }

        // Common non-zero / non--1 sanitizer. For `x == c ? safe : x` or
        // `x != c ? x : safe`, the result excludes c when safe does.
        let (tested, constant) = if self.facts(state, compare.b).scalar.range.is_some()
            || self.facts(state, compare.b).scalar.is_minus_one
        {
            (compare.a, self.facts(state, compare.b).scalar)
        } else {
            (compare.b, self.facts(state, compare.a).scalar)
        };
        let b_is_tested = b == tested || b_facts.sanitized_from == Some(tested);
        let a_is_tested = a == tested || a_facts.sanitized_from == Some(tested);
        let safe = match compare.op {
            CompareOp::Eq if b_is_tested => Some(&a_facts.scalar),
            CompareOp::Ne if a_is_tested => Some(&b_facts.scalar),
            _ => None,
        };
        if let Some(safe) = safe {
            result.sanitized_from = Some(tested);
            if constant.is_zero() && safe.definitely_nonzero {
                result.scalar.definitely_nonzero = true;
                result.scalar.range = result.scalar.range.map(|mut range| {
                    range.lo = range.lo.max(1);
                    range
                });
            }
            if constant.is_minus_one && safe.definitely_not_minus_one {
                result.scalar.definitely_not_minus_one = true;
                result.scalar.is_minus_one = false;
            }
        }
        result
    }

    fn expect_vector_width(
        &mut self,
        operation: &'static str,
        slot: Slot,
        actual: ValueWidth,
        expected: ValueWidth,
    ) {
        if let (ValueWidth::Concrete(actual), ValueWidth::Concrete(expected)) = (actual, expected)
            && actual != expected
        {
            self.emit(VerifyErrorKind::VectorExtentMismatch {
                operation,
                slot,
                expected,
                actual,
            });
        }
    }

    /// Like [`Self::expect_vector_width`] but allows a wider source, of which
    /// only the low lanes are consumed. `VExtract` already reads lane `i` out
    /// of a vector wider than `i` lanes, so a packed op that consumes a prefix
    /// of its source is the same contract, not a weaker one — an `xmm` holding
    /// the eight byte lanes `VPMOVSXBW` widens is 128 bits, not 64.
    fn expect_vector_prefix(
        &mut self,
        operation: &'static str,
        slot: Slot,
        actual: ValueWidth,
        expected: ValueWidth,
    ) {
        if let (ValueWidth::Concrete(actual), ValueWidth::Concrete(expected)) = (actual, expected)
            && actual < expected
        {
            self.emit(VerifyErrorKind::VectorExtentMismatch {
                operation,
                slot,
                expected,
                actual,
            });
        }
    }

    fn check_lane(
        &mut self,
        operation: &'static str,
        lane: ImmExprRef<'_>,
        vector: ValueWidth,
        elem: ValueWidth,
    ) {
        self.immediate(lane, operation);
        let ConstEval::Value(lane) = self.eval(lane) else {
            self.require(operation, PartialOpRequirement::VectorLaneInBounds);
            return;
        };
        if lane < 0 {
            self.emit(VerifyErrorKind::InvalidCount {
                field: operation,
                value: lane,
            });
            return;
        }
        if let (ValueWidth::Concrete(vector), ValueWidth::Concrete(elem)) = (vector, elem) {
            if let Some(lanes) = vector.checked_div(elem) {
                let lanes = u64::from(lanes);
                if u64::try_from(lane).is_ok_and(|lane| lane >= lanes) {
                    self.emit(VerifyErrorKind::VectorLaneOutOfBounds {
                        operation,
                        lane: lane as u64,
                        lanes,
                    });
                }
            }
        } else {
            self.require(operation, PartialOpRequirement::VectorLaneInBounds);
        }
    }

    fn reg_reads(&mut self, state: &FlowState, reg: RegRef, n_slots: u16, depth: usize) {
        if let RegRef::RebasedOperand {
            operand,
            base,
            from_cid,
            count,
            xor,
        } = reg
        {
            self.operand(operand);
            if count == 0 {
                self.emit(VerifyErrorKind::EmptyIndexedRegisterBank);
            }
            if u32::from(xor) >= u32::from(count).next_power_of_two() {
                self.emit(VerifyErrorKind::RebasedRegisterOutsideBank { operand });
            }
            if base
                .cid
                .checked_add(u32::from(count.saturating_sub(1)))
                .is_none()
                || from_cid
                    .checked_add(u32::from(count.saturating_sub(1)))
                    .is_none()
            {
                self.emit(VerifyErrorKind::IndexedRegisterBankOverflow);
            }
            if let Some(insn) = self
                .insn
                .filter(|insn| usize::from(operand) < insn.operand_count())
                && crate::vm::rebased_register_id(insn, operand, base, from_cid, count, xor)
                    .is_none()
            {
                self.emit(VerifyErrorKind::RebasedRegisterOutsideBank { operand });
            }
            return;
        }
        if let RegRef::DecodedOperand {
            operand,
            parent_bits,
            extension,
        } = reg
        {
            self.operand(operand);
            if let Some(insn) = self
                .insn
                .filter(|insn| usize::from(operand) < insn.operand_count())
            {
                match insn.operand(usize::from(operand)) {
                    OperandView::Register(register) => {
                        if parent_bits < register.bits
                            || (matches!(
                                extension,
                                crate::FormRegisterWriteExtension::ZeroExtend
                                    | crate::FormRegisterWriteExtension::SignExtend
                            ) && parent_bits <= register.bits)
                        {
                            self.emit(VerifyErrorKind::DecodedRegisterParentTooNarrow {
                                operand,
                                parent_bits,
                                operand_bits: register.bits,
                            });
                        }
                    }
                    _ => self.emit(VerifyErrorKind::ExpectedReadableOperand { operand }),
                }
            }
            return;
        }
        if let RegRef::Indexed {
            base,
            index,
            count,
            index_bits,
        } = reg
        {
            let index_width = self.read(state, index, n_slots, depth);
            self.expect_width(
                "indexed register index",
                index,
                index_width,
                ValueWidth::Concrete(index_bits),
            );
            if count == 0 {
                self.emit(VerifyErrorKind::EmptyIndexedRegisterBank);
            }
            if index_bits == 0 || i64::from(index_bits) > MAX_VALUE_BITS {
                self.emit(VerifyErrorKind::InvalidIndexWidth { bits: index_bits });
            }
            let representable =
                index_bits >= 16 || u32::from(count) <= (1_u32 << u32::from(index_bits));
            if !representable {
                self.emit(VerifyErrorKind::IndexedRegisterBankUnrepresentable {
                    count,
                    index_bits,
                });
            }
            if base
                .cid
                .checked_add(u32::from(count.saturating_sub(1)))
                .is_none()
            {
                self.emit(VerifyErrorKind::IndexedRegisterBankOverflow);
            }
            let facts = self.facts(state, index).scalar;
            match facts.range {
                Some(range) if range.hi < u64::from(count) => {}
                Some(range) if range.lo >= u64::from(count) => {
                    self.emit(VerifyErrorKind::IndexedRegisterIndexOutOfBounds {
                        index: range.lo,
                        count,
                    });
                }
                _ => self.require(
                    "RegRef::Indexed",
                    PartialOpRequirement::IndexedRegisterInBounds,
                ),
            }
        }
    }

    /// A computed register's bank and, where it can be decided, its member:
    /// generic verification checks an offset that folds to a constant; a
    /// concrete instruction must resolve it (an encoding-derived offset on a
    /// structural representative without bytes is decided again when the
    /// instruction executes).
    fn computed_register(&mut self, base: crate::RegisterId, offset: ImmExprRef<'_>, count: u16) {
        self.immediate(offset, "computed register offset");
        if count == 0 {
            self.emit(VerifyErrorKind::EmptyIndexedRegisterBank);
        }
        if base
            .cid
            .checked_add(u32::from(count.saturating_sub(1)))
            .is_none()
        {
            self.emit(VerifyErrorKind::IndexedRegisterBankOverflow);
        }
        match self.eval(offset) {
            ConstEval::Value(value) if (0..i64::from(count)).contains(&value) => {}
            ConstEval::Value(value) => {
                self.emit(VerifyErrorKind::ComputedRegisterOffsetOutOfBounds {
                    offset: Some(value),
                    count,
                });
            }
            ConstEval::Dynamic
                if self.insn.is_some()
                    && !mentions_leaf(offset, &|leaf| {
                        matches!(leaf, ImmExprRef::InsnWord | ImmExprRef::X86FpuOpcode)
                    }) =>
            {
                self.emit(VerifyErrorKind::ComputedRegisterOffsetOutOfBounds {
                    offset: None,
                    count,
                });
            }
            // Overflow and shift errors are reported by `immediate`.
            _ => {}
        }
    }

    fn check_round(&mut self, round: RoundSrc) {
        if let RoundSrc::Operand(operand) = round {
            self.operand(operand);
        }
    }

    fn check_cond(&mut self, cond: CondSrc) {
        if let CondSrc::Operand(operand) = cond {
            self.operand(operand);
        }
    }

    fn check_pred(&mut self, pred: BuildPred) {
        visit_pred_operands(pred, &mut |operand| self.operand(operand));
        if let BuildPred::OperandImmBit { op, bit } = pred {
            if bit >= crate::DecodedImmediate::MAX_BITS {
                self.emit(VerifyErrorKind::InvalidPredicateBit { bit });
            }
            if let Some(insn) = self.insn
                && usize::from(op) < insn.operand_count()
                && let OperandView::Immediate(immediate) = insn.operand(usize::from(op))
                && bit >= immediate.bits()
            {
                self.emit(VerifyErrorKind::PredicateBitOutsideOperand {
                    operand: op,
                    bit,
                    operand_bits: immediate.bits(),
                });
            }
        }
    }

    fn read_target(
        &mut self,
        state: &FlowState,
        target: TargetSpecRef<'_>,
        n_slots: u16,
        depth: usize,
    ) {
        match target {
            TargetSpecRef::Direct(expression) | TargetSpecRef::DirectMode(expression, _) => {
                self.immediate(expression, "control target")
            }
            TargetSpecRef::Indirect(slot) | TargetSpecRef::IndirectMode(slot, _) => {
                self.read(state, slot, n_slots, depth);
            }
        }
    }

    fn verify_effect(
        &mut self,
        effect: EffectSpecRef<'_>,
        state: &mut FlowState,
        n_slots: u16,
        depth: usize,
    ) {
        match effect {
            EffectSpecRef::FallThrough | EffectSpecRef::Stop(_) => {}
            EffectSpecRef::Trap { payload, .. } => {
                self.verify_trap_payload(payload);
                state.observe_exception();
            }
            EffectSpecRef::ConditionalTrap { cond, payload, .. } => {
                let width = self.read(state, cond, n_slots, depth);
                self.expect_one_bit("conditional trap condition", cond, width);
                self.verify_trap_payload(payload);
                state.observe_exception();
            }
            EffectSpecRef::Jump(target) => self.read_target(state, target, n_slots, depth),
            EffectSpecRef::Call {
                target,
                link,
                timing,
            } => {
                self.read_target(state, target, n_slots, depth);
                let link_width = self.read(state, link, n_slots, depth);
                if timing != crate::LinkTiming::BeforeTransfer {
                    self.emit(VerifyErrorKind::InvalidCallLinkTiming { timing });
                }
                let mut write_count = 0;
                let mut only_write = None;
                for write in state
                    .architectural_writes
                    .iter()
                    .filter(|write| write.source == link)
                {
                    write_count += 1;
                    only_write = Some(write);
                }
                if write_count != 1 {
                    self.emit(VerifyErrorKind::CallLinkWriteCount {
                        link,
                        writes: write_count,
                    });
                } else if let Some(write) = only_write {
                    let current_definition = state
                        .definitions
                        .get(usize::from(link))
                        .and_then(Option::as_ref);
                    if current_definition.is_none()
                        || current_definition != write.source_definition.as_ref()
                    {
                        self.emit(VerifyErrorKind::CallLinkProvenanceMismatch { link });
                    }
                    self.expect_width("call link write", link, link_width, write.destination_width);
                }
            }
            EffectSpecRef::CallNextInstruction { target, timing } => {
                // The link is the next instruction's address; no authored
                // write is bound to it.
                self.read_target(state, target, n_slots, depth);
                if timing != crate::LinkTiming::BeforeTransfer {
                    self.emit(VerifyErrorKind::InvalidCallLinkTiming { timing });
                }
            }
            EffectSpecRef::Branch {
                cond,
                taken,
                delay_slots,
                annul,
            } => {
                let width = self.read(state, cond, n_slots, depth);
                self.expect_one_bit("branch condition", cond, width);
                self.read_target(state, taken, n_slots, depth);
                if delay_slots == 0 && !matches!(annul, crate::AnnulRule::None) {
                    self.emit(VerifyErrorKind::AnnulWithoutDelaySlot);
                }
            }
            EffectSpecRef::Ret(target) => {
                if let Some(slot) = target {
                    self.read(state, slot, n_slots, depth);
                }
            }
            EffectSpecRef::RetMode(slot, _) => {
                self.read(state, slot, n_slots, depth);
            }
            EffectSpecRef::Rep { cond, body, latch } => {
                let width = self.read(state, cond, n_slots, depth);
                self.expect_one_bit("repeat condition", cond, width);
                self.path.push(VerifyPathElement::RepBody);
                self.verify_program(body, FlowState::new(body.n_slots), depth + 1, Some(0));
                self.path.pop();
                self.path.push(VerifyPathElement::RepLatch);
                self.verify_program(latch, FlowState::new(latch.n_slots), depth + 1, Some(0));
                self.path.pop();
            }
            EffectSpecRef::LoopLatch { cond } => {
                let width = self.read(state, cond, n_slots, depth);
                self.expect_one_bit("loop latch condition", cond, width);
            }
            EffectSpecRef::Switch {
                value,
                cases,
                default,
            } => {
                let selector_width = self.read(state, value, n_slots, depth);
                if cases.is_empty() {
                    self.emit(VerifyErrorKind::EmptySwitchCases);
                }
                let case_count = u64::try_from(cases.len()).unwrap_or(u64::MAX);
                let mut admitted = true;
                for (resource, actual) in [
                    (ResourceKind::CfgEdges, case_count.saturating_add(1)),
                    (ResourceKind::PermutationElements, case_count),
                ] {
                    if let Err(error) = self.limits.check(resource, actual) {
                        admitted = false;
                        self.emit(VerifyErrorKind::LimitExceeded(error));
                    }
                }
                if !admitted {
                    self.immediate(default, "switch default");
                    return;
                }
                let mut materialized = HashMap::with_capacity(cases.len());
                for (index, case) in cases.iter().copied().enumerate() {
                    match case.materialize(self.limits) {
                        Ok(value) => {
                            if let ValueWidth::Concrete(selector) = selector_width
                                && selector != value.bits()
                            {
                                self.emit(VerifyErrorKind::SwitchCaseWidthMismatch {
                                    selector,
                                    case: value.bits(),
                                });
                            }
                            if let Some(&first) = materialized.get(&value) {
                                self.emit(VerifyErrorKind::DuplicateSwitchCase {
                                    first,
                                    second: index,
                                });
                            } else {
                                materialized.insert(value, index);
                            }
                        }
                        Err(error) => {
                            self.emit(VerifyErrorKind::InvalidControlCase { index, error })
                        }
                    }
                    self.immediate(case.target(), "switch target");
                }
                self.immediate(default, "switch default");
            }
        }
    }

    fn verify_trap_payload(&mut self, payload: TrapPayloadSpec) {
        match payload {
            TrapPayloadSpec::None => {}
            TrapPayloadSpec::Implicit { role, value, bits } => {
                if let Err(error) =
                    TrapImmediate::try_new(role, value, bits, TrapImmediateSource::Implicit)
                {
                    self.emit(VerifyErrorKind::InvalidTrapPayload { error });
                }
            }
            TrapPayloadSpec::EncodedOperand {
                role,
                operand,
                bits,
            } => {
                self.operand(operand);
                if let Err(error) = TrapImmediate::try_new(
                    role,
                    0,
                    bits,
                    TrapImmediateSource::EncodedOperand(u16::from(operand)),
                ) {
                    self.emit(VerifyErrorKind::InvalidTrapPayload { error });
                    return;
                }

                let Some(insn) = self.insn else {
                    return;
                };
                if usize::from(operand) >= insn.operand_count() {
                    return;
                }
                match insn.operand(usize::from(operand)) {
                    OperandView::Immediate(immediate) => {
                        if immediate.bits() != bits {
                            self.emit(VerifyErrorKind::InvalidTrapPayload {
                                error: crate::ControlValidationError::TrapImmediateWidthMismatch {
                                    role,
                                    expected: bits,
                                    actual: immediate.bits(),
                                },
                            });
                        }
                    }
                    _ => self.emit(VerifyErrorKind::ExpectedImmediateOperand { operand }),
                }
            }
        }
    }

    fn set_transaction(&mut self, state: &mut FlowState, model: TransactionModel, in_loop: bool) {
        if in_loop {
            self.emit(VerifyErrorKind::MetadataInsideLoop {
                metadata: "transaction",
            });
            return;
        }
        if state.observable_effect {
            self.emit(VerifyErrorKind::MetadataAfterObservableEffect {
                metadata: "transaction",
            });
        }
        if !matches!(state.transaction, Meta::Unset) {
            self.emit(VerifyErrorKind::DuplicateTransactionModel);
            return;
        }
        if !matches!(state.progress, Meta::Unset) {
            self.emit(VerifyErrorKind::TransactionModelAfterProgressModel);
        }
        state.transaction = Meta::Set(model);
    }

    fn check_choice(&mut self, request: ChoiceTemplateRef<'_>, width: ImmExprRef<'_>) {
        // Correlation validity is width-independent and therefore always exact.
        let correlation_error = match (
            request.scope.requires_correlation_key(),
            request.correlation.is_some(),
        ) {
            (true, false) => Some(ChoiceValidationError::MissingCorrelationKey),
            (false, true) => Some(ChoiceValidationError::UnexpectedCorrelationKey),
            _ => None,
        };
        if let Some(error) = correlation_error {
            self.emit(VerifyErrorKind::InvalidChoice { error });
        }

        // A constant width permits the complete domain validator to run.  For a
        // dynamic width, validating at the vocabulary maximum still catches
        // width-independent conflicts, reversed ranges, and empty finite sets;
        // concrete execution validation handles narrower high-bit constraints.
        let bits = match self.eval(width) {
            ConstEval::Value(bits) if (1..=MAX_VALUE_BITS).contains(&bits) => bits as u16,
            ConstEval::Dynamic => MAX_VALUE_BITS as u16,
            _ => return,
        };
        let request = request.resolve(bits);
        if let Err(error) = request.validate() {
            self.emit(VerifyErrorKind::InvalidChoice { error });
        }
        if request.scope == crate::ChoiceScope::InstructionExecution {
            if let Some(key) = request.correlation {
                let shape = ChoiceRequestShape::from_request(request);
                if self
                    .instruction_choices
                    .get(&key)
                    .is_some_and(|existing| existing != &shape)
                {
                    self.emit(VerifyErrorKind::IncompatibleInstructionExecutionChoice { key });
                } else {
                    self.instruction_choices.entry(key).or_insert(shape);
                }
            }
        } else if request.scope.is_persistent()
            && let Some(key) = request.correlation
        {
            let identity = (request.scope, key);
            let shape = ChoiceRequestShape::from_request(request);
            if self
                .persistent_choices
                .get(&identity)
                .is_some_and(|existing| existing != &shape)
            {
                self.emit(VerifyErrorKind::IncompatiblePersistentChoice {
                    scope: request.scope,
                    key,
                });
            } else {
                self.persistent_choices.entry(identity).or_insert(shape);
            }
        }
    }

    fn set_progress(&mut self, state: &mut FlowState, model: ProgressModel, in_loop: bool) {
        if in_loop {
            self.emit(VerifyErrorKind::MetadataInsideLoop {
                metadata: "progress",
            });
            return;
        }
        if state.observable_effect {
            self.emit(VerifyErrorKind::MetadataAfterObservableEffect {
                metadata: "progress",
            });
        }
        if !matches!(state.progress, Meta::Unset) {
            self.emit(VerifyErrorKind::DuplicateProgressModel);
            return;
        }
        if matches!(model, ProgressModel::CanonicalPrefix)
            && !matches!(state.transaction, Meta::Set(TransactionModel::Progressive))
        {
            self.emit(VerifyErrorKind::CanonicalPrefixRequiresProgressiveTransaction);
        }
        state.progress = Meta::Set(model);
    }

    fn verify_ops(
        &mut self,
        ops: &[MicroOpRef<'_>],
        mut state: FlowState,
        n_slots: u16,
        depth: usize,
        in_loop: bool,
        lane: Option<i64>,
    ) -> FlowState {
        for (index, op) in ops.iter().copied().enumerate() {
            self.current_lane = lane;
            self.path.push(VerifyPathElement::Op(index));
            if !state.falls_through {
                self.emit(VerifyErrorKind::UnreachableMicroOp);
                self.path.pop();
                continue;
            }

            if let Some(contract) = match op {
                MicroOpRef::LoadContract { contract, .. }
                | MicroOpRef::StoreContract { contract, .. }
                | MicroOpRef::LoadContractCond { contract, .. }
                | MicroOpRef::StoreContractCond { contract, .. } => Some(contract),
                _ => None,
            } {
                if let Err(error) = contract.validate() {
                    self.emit(VerifyErrorKind::InvalidMemoryContract { error });
                }
                if let crate::Atomicity::GuestDefined { policy, .. } = contract.atomicity
                    && !self.report.guest_atomicity_policies.contains(&policy)
                {
                    self.report.guest_atomicity_policies.push(policy);
                }
            }
            match op {
                MicroOpRef::ReadOp { dst, op, w } => {
                    self.operand(op);
                    let width = self.storage_width(w, "ReadOp.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    // A generic operand read may be a faulting memory event.
                    state.observe_effect();
                }
                MicroOpRef::WriteOp { op, src } => {
                    self.operand(op);
                    self.read(&state, src, n_slots, depth);
                    let destination_width = self
                        .insn
                        .filter(|insn| usize::from(op) < insn.operand_count())
                        .map(|insn| {
                            ValueWidth::Concrete(operand_view_bits(insn.operand(usize::from(op))))
                        })
                        .unwrap_or(ValueWidth::Unknown);
                    self.record_architectural_write(&mut state, src, destination_width);
                    state.observe_effect();
                }
                MicroOpRef::WriteMasked {
                    op,
                    src,
                    elem_bits,
                    lanes,
                } => {
                    self.operand(op);
                    let source = self.read(&state, src, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "WriteMasked");
                    self.expect_vector_width("WriteMasked", src, source, vector);
                    state.observe_effect();
                }
                MicroOpRef::ReadWriteMask { dst, w } => {
                    let width = self.width(w, "ReadWriteMask.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::WriteWriteMask { src, w } => {
                    let source = self.read(&state, src, n_slots, depth);
                    let width = self.width(w, "WriteWriteMask.w");
                    self.expect_width("WriteWriteMask", src, source, width);
                    state.observe_effect();
                }
                MicroOpRef::EffAddr { dst, op } | MicroOpRef::EffOffset { dst, op } => {
                    self.operand(op);
                    self.write(
                        &mut state,
                        dst,
                        ValueWidth::Symbolic(SymbolicWidth::AddrWidth),
                        n_slots,
                        depth,
                    );
                }
                MicroOpRef::ApplyWritebackCond { op, cond } => {
                    self.operand(op);
                    let predicate = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("ApplyWritebackCond", cond, predicate);
                    if self.insn.is_some_and(|insn| usize::from(op) < insn.operand_count() && matches!(insn.operand(usize::from(op)), OperandView::Memory(memory) if memory.base.is_some_and(|base| base.id.role == crate::RegisterRole::ProgramCounter))) {
                        self.emit(VerifyErrorKind::ConditionalProgramCounterWrite);
                    }
                    self.report.requires_guarded_register_writes = true;
                    state.observe_effect();
                }
                MicroOpRef::ApplyWriteback { op } => {
                    self.operand(op);
                    state.observe_effect();
                }
                MicroOpRef::MemBase { dst, op } => {
                    self.operand(op);
                    let width = self
                        .insn
                        .filter(|insn| usize::from(op) < insn.operand_count())
                        .and_then(|insn| match insn.operand(usize::from(op)) {
                            OperandView::Memory(memory) => memory
                                .base
                                .map(|base| ValueWidth::Concrete(base.bits))
                                .or(Some(ValueWidth::Symbolic(SymbolicWidth::AddrWidth))),
                            _ => None,
                        })
                        .unwrap_or(ValueWidth::Symbolic(SymbolicWidth::AddrWidth));
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::MemIndex { dst, op } => {
                    self.operand(op);
                    let width = self
                        .insn
                        .filter(|insn| usize::from(op) < insn.operand_count())
                        .and_then(|insn| match insn.operand(usize::from(op)) {
                            OperandView::Memory(memory) => memory
                                .index
                                .map(|(index, _)| ValueWidth::Concrete(index.bits))
                                .or(Some(ValueWidth::Symbolic(SymbolicWidth::AddrWidth))),
                            _ => None,
                        })
                        .unwrap_or(ValueWidth::Symbolic(SymbolicWidth::MemIndexWidth(op)));
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::Const { dst, val, w } => {
                    self.immediate(val, "Const.val");
                    let width = self.storage_width(w, "Const.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    if let ConstEval::Value(value) = self.eval(val) {
                        self.set_facts(
                            &mut state,
                            dst,
                            ValueFacts::scalar(scalar_from_const(value, width)),
                        );
                    }
                }
                MicroOpRef::Choice { dst, w, request } => {
                    let width = self.width(w, "Choice.w");
                    self.check_choice(request, w);
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::ReadReg { dst, reg, w } => {
                    self.reg_reads(&state, reg, n_slots, depth);
                    let width = self.storage_width(w, "ReadReg.w");
                    if let RegRef::DecodedOperand { parent_bits, .. } = reg {
                        // This form reads the whole decoded parent. Its real
                        // value width must agree with the declared slot width,
                        // or later arithmetic/index proofs would use false facts.
                        self.expect_width("ReadReg", dst, width, ValueWidth::Concrete(parent_bits));
                    }
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::WriteReg { reg, src, w }
                | MicroOpRef::WriteRegCond { reg, src, w, .. } => {
                    let guarded = if let MicroOpRef::WriteRegCond { cond, .. } = op {
                        let predicate = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("WriteRegCond", cond, predicate);
                        self.report.requires_guarded_register_writes = true;
                        let pc = match reg {
                            RegRef::Named(id)
                            | RegRef::Raw(id)
                            | RegRef::Indexed { base: id, .. }
                            | RegRef::RebasedOperand { base: id, .. } => id.role == crate::RegisterRole::ProgramCounter,
                            RegRef::DecodedOperand { operand, .. } => self.insn.is_some_and(|insn| usize::from(operand) < insn.operand_count() && matches!(insn.operand(usize::from(operand)), OperandView::Register(register) if register.id.role == crate::RegisterRole::ProgramCounter)),
                            RegRef::StackPointer => false,
                        };
                        if pc {
                            self.emit(VerifyErrorKind::ConditionalProgramCounterWrite);
                        }
                        true
                    } else {
                        false
                    };
                    self.reg_reads(&state, reg, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    let width = self.storage_width(w, "WriteReg.w");
                    self.expect_width("WriteReg", src, source, width);
                    if let RegRef::DecodedOperand {
                        operand,
                        parent_bits,
                        extension,
                    } = reg
                        && let Some(insn) = self
                            .insn
                            .filter(|insn| usize::from(operand) < insn.operand_count())
                        && let OperandView::Register(register) = insn.operand(usize::from(operand))
                    {
                        let preextended = source == ValueWidth::Concrete(parent_bits)
                            && matches!(
                                extension,
                                crate::FormRegisterWriteExtension::ZeroExtend
                                    | crate::FormRegisterWriteExtension::SignExtend
                            );
                        if !preextended {
                            self.expect_width(
                                "DecodedOperand source",
                                src,
                                source,
                                ValueWidth::Concrete(register.bits),
                            );
                        }
                    }
                    if !guarded {
                        self.record_architectural_write(&mut state, src, width);
                    }
                    state.observe_effect();
                }
                MicroOpRef::ReadRegComputed {
                    dst,
                    base,
                    offset,
                    count,
                    w,
                } => {
                    self.computed_register(base, offset, count);
                    let width = self.storage_width(w, "ReadRegComputed.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::WriteRegComputed {
                    base,
                    offset,
                    count,
                    src,
                    w,
                }
                | MicroOpRef::WriteRegCondComputed {
                    base,
                    offset,
                    count,
                    src,
                    w,
                    ..
                } => {
                    let guarded = if let MicroOpRef::WriteRegCondComputed { cond, .. } = op {
                        let predicate = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("WriteRegCondComputed", cond, predicate);
                        self.report.requires_guarded_register_writes = true;
                        if base.role == crate::RegisterRole::ProgramCounter {
                            self.emit(VerifyErrorKind::ConditionalProgramCounterWrite);
                        }
                        true
                    } else {
                        false
                    };
                    self.computed_register(base, offset, count);
                    let source = self.read(&state, src, n_slots, depth);
                    let width = self.storage_width(w, "WriteRegComputed.w");
                    self.expect_width("WriteRegComputed", src, source, width);
                    if !guarded {
                        self.record_architectural_write(&mut state, src, width);
                    }
                    state.observe_effect();
                }
                MicroOpRef::ReadFlag { dst, .. } => {
                    self.write(&mut state, dst, ValueWidth::Concrete(1), n_slots, depth);
                }
                MicroOpRef::WriteFlag { src, .. } => {
                    let source = self.read(&state, src, n_slots, depth);
                    self.expect_one_bit("WriteFlag", src, source);
                    state.observe_effect();
                }
                MicroOpRef::BinOp { dst, op, a, b, w } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "BinOp.w");
                    self.expect_width("BinOp lhs", a, a_width, width);
                    self.expect_width("BinOp rhs", b, b_width, width);
                    self.check_partial_binop(&state, op, a, b, width);
                    let facts = transfer_binop(
                        op,
                        &self.facts(&state, a).scalar,
                        &self.facts(&state, b).scalar,
                        width,
                    );
                    let result = self.binop_result_width(Some(op), width, "BinOp.result");
                    self.write(&mut state, dst, result, n_slots, depth);
                    self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                }
                MicroOpRef::BinOpEntry { dst, a, b, w } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "BinOpEntry.w");
                    self.expect_width("BinOpEntry lhs", a, a_width, width);
                    self.expect_width("BinOpEntry rhs", b, b_width, width);
                    let op = self.entry.and_then(|entry| match entry.op {
                        OpKind::Bin(op) => Some(op),
                        _ => None,
                    });
                    if let Some(op) = op {
                        self.check_partial_binop(&state, op, a, b, width);
                    }
                    let facts = op.map(|op| {
                        transfer_binop(
                            op,
                            &self.facts(&state, a).scalar,
                            &self.facts(&state, b).scalar,
                            width,
                        )
                    });
                    let result = self.binop_result_width(op, width, "BinOpEntry.result");
                    self.write(&mut state, dst, result, n_slots, depth);
                    if let Some(facts) = facts {
                        self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                    }
                }
                MicroOpRef::UnOp { dst, a, w, .. } | MicroOpRef::UnOpEntry { dst, a, w } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "UnOp.w");
                    self.expect_width("UnOp", a, source, width);
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::ExtendEntry { dst, a, w } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "ExtendEntry.w");
                    self.check_conversion("ExtendEntry", source, width, true);
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::Cmp { dst, op, a, b } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    self.expect_width("Cmp", b, b_width, a_width);
                    self.write(&mut state, dst, ValueWidth::Concrete(1), n_slots, depth);
                    self.set_facts(
                        &mut state,
                        dst,
                        ValueFacts {
                            scalar: ScalarFacts {
                                range: Some(UIntRange { lo: 0, hi: 1 }),
                                definitely_not_minus_one: true,
                                definitely_not_signed_min: true,
                                ..ScalarFacts::default()
                            },
                            comparison: Some(CompareFact { op, a, b }),
                            ..ValueFacts::default()
                        },
                    );
                }
                MicroOpRef::Zext { dst, a, w } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "Extend.w");
                    self.check_conversion("extension", source, width, true);
                    let facts = transfer_conversion(
                        &self.facts(&state, a).scalar,
                        source,
                        width,
                        false,
                        false,
                    );
                    self.write(&mut state, dst, width, n_slots, depth);
                    self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                }
                MicroOpRef::Sext { dst, a, w } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "Extend.w");
                    self.check_conversion("extension", source, width, true);
                    let facts = transfer_conversion(
                        &self.facts(&state, a).scalar,
                        source,
                        width,
                        true,
                        false,
                    );
                    self.write(&mut state, dst, width, n_slots, depth);
                    self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                }
                MicroOpRef::Trunc { dst, a, w } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "Trunc.w");
                    self.check_conversion("Trunc", source, width, false);
                    let facts = transfer_conversion(
                        &self.facts(&state, a).scalar,
                        source,
                        width,
                        false,
                        true,
                    );
                    self.write(&mut state, dst, width, n_slots, depth);
                    self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                }
                MicroOpRef::Snapshot { dst, a, w } => {
                    // A width-preserving by-value copy: zero-extension to the
                    // same width is the identity, so the source's scalar facts
                    // transfer unchanged.
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.storage_width(w, "Snapshot.w");
                    self.check_conversion("snapshot", source, width, true);
                    let facts = transfer_conversion(
                        &self.facts(&state, a).scalar,
                        source,
                        width,
                        false,
                        false,
                    );
                    self.write(&mut state, dst, width, n_slots, depth);
                    self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                }
                MicroOpRef::Load { dst, addr, w } => {
                    self.read(&state, addr, n_slots, depth);
                    let width = self.width(w, "Load.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::LoadTry {
                    dst,
                    fault,
                    addr,
                    cond,
                    w,
                } => {
                    if dst == fault {
                        self.emit(VerifyErrorKind::DuplicateOutputSlot { slot: dst });
                    }
                    self.read(&state, addr, n_slots, depth);
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("LoadTry", cond, condition);
                    let width = self.width(w, "LoadTry.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    self.write(&mut state, fault, ValueWidth::Concrete(1), n_slots, depth);
                    self.report.requires_fault_reporting_loads = true;
                    state.observe_effect();
                }
                MicroOpRef::LoadCond { dst, addr, cond, w }
                | MicroOpRef::LoadContractCond {
                    dst, addr, cond, w, ..
                } => {
                    self.read(&state, addr, n_slots, depth);
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("LoadCond", cond, condition);
                    let width = self.width(w, "LoadCond.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::Store { addr, src } => {
                    self.read(&state, addr, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    self.record_architectural_write(&mut state, src, source);
                    state.observe_effect();
                }
                MicroOpRef::LoadContract { dst, addr, w, .. } => {
                    self.read(&state, addr, n_slots, depth);
                    let width = self.width(w, "LoadContract.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::StoreContract { addr, src, .. } => {
                    self.read(&state, addr, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    self.record_architectural_write(&mut state, src, source);
                    state.observe_effect();
                }
                MicroOpRef::StoreCond { addr, src, cond }
                | MicroOpRef::StoreContractCond {
                    addr, src, cond, ..
                } => {
                    self.read(&state, addr, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("StoreCond", cond, condition);
                    // A guarded store is still the authored architectural write
                    // of its source: a call whose link push is committed only on
                    // one decoded path (x86 far CALL through a code segment, not
                    // a gate) binds its link to this store.
                    self.record_architectural_write(&mut state, src, source);
                    state.observe_effect();
                }
                MicroOpRef::ProbeWrite { addr, cond, w } => {
                    self.read(&state, addr, n_slots, depth);
                    if let Some(cond) = cond {
                        let condition = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("ProbeWrite", cond, condition);
                    }
                    self.width(w, "ProbeWrite.w");
                    state.observe_effect();
                }
                MicroOpRef::LoadLinear { dst, addr, cond, w } => {
                    self.read(&state, addr, n_slots, depth);
                    if let Some(cond) = cond {
                        let condition = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("LoadLinear", cond, condition);
                    }
                    let width = self.width(w, "LoadLinear.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::StoreLinear { addr, src, cond } => {
                    self.read(&state, addr, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    if let Some(cond) = cond {
                        let condition = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("StoreLinear", cond, condition);
                    }
                    self.record_architectural_write(&mut state, src, source);
                    state.observe_effect();
                }
                MicroOpRef::SegmentAddress {
                    dst,
                    offset,
                    data,
                    guard,
                    code,
                    w,
                    ..
                } => {
                    self.read(&state, offset, n_slots, depth);
                    self.width(data, "SegmentAddress.data");
                    if let Some(guard) = guard {
                        let condition = self.read(&state, guard, n_slots, depth);
                        self.expect_one_bit("SegmentAddress guard", guard, condition);
                    }
                    if let Some(code) = code {
                        let code_width = self.read(&state, code, n_slots, depth);
                        self.expect_width(
                            "SegmentAddress error code",
                            code,
                            code_width,
                            ValueWidth::Concrete(32),
                        );
                    }
                    let width = self.width(w, "SegmentAddress.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::OperandGuestBase {
                    dst, op, bytes, w, ..
                } => {
                    self.operand(op);
                    self.immediate(bytes, "OperandGuestBase.bytes");
                    let width = self.width(w, "OperandGuestBase.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::Select { dst, cond, a, b } => {
                    let condition = self.read(&state, cond, n_slots, depth);
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    self.expect_one_bit("Select", cond, condition);
                    self.expect_width("Select alternatives", b, b_width, a_width);
                    let facts = self.select_facts(&state, cond, a, b);
                    self.write(
                        &mut state,
                        dst,
                        merge_value_width(a_width, b_width),
                        n_slots,
                        depth,
                    );
                    self.set_facts(&mut state, dst, facts);
                }
                MicroOpRef::FpBinOp { dst, a, b, w, .. } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "FpBinOp.w");
                    self.expect_width("FpBinOp lhs", a, a_width, width);
                    self.expect_width("FpBinOp rhs", b, b_width, width);
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::VecFpUnaryEx {
                    dst,
                    status,
                    op: _,
                    a,
                    elem_bits,
                    lanes,
                    round,
                } => {
                    let vector = self.vector_width(elem_bits, lanes, "VecFpUnaryEx");
                    let observed = self.read(&state, a, n_slots, depth);
                    self.expect_vector_width("VecFpUnaryEx", a, observed, vector);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecFpFmaEx {
                    dst,
                    status,
                    a,
                    b,
                    c,
                    elem_bits,
                    lanes,
                    round,
                } => {
                    let vector = self.vector_width(elem_bits, lanes, "VecFpFmaEx");
                    for slot in [a, b, c] {
                        let observed = self.read(&state, slot, n_slots, depth);
                        self.expect_vector_width("VecFpFmaEx operand", slot, observed, vector);
                    }
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecFpConvertEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    round,
                } => {
                    let source = self.vector_width(from, lanes, "VecFpConvertEx source");
                    let result = self.vector_width(to, lanes, "VecFpConvertEx result");
                    let observed = self.read(&state, a, n_slots, depth);
                    self.expect_vector_prefix("VecFpConvertEx", a, observed, source);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, result, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecFpToIntEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    signed: _,
                    round,
                } => {
                    let source = self.vector_width(from, lanes, "VecFpToIntEx source");
                    let result = self.vector_width(to, lanes, "VecFpToIntEx result");
                    let observed = self.read(&state, a, n_slots, depth);
                    self.expect_vector_prefix("VecFpToIntEx", a, observed, source);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, result, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecIntToFpEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    signed: _,
                    round,
                } => {
                    let source = self.vector_width(from, lanes, "VecIntToFpEx source");
                    let result = self.vector_width(to, lanes, "VecIntToFpEx result");
                    let observed = self.read(&state, a, n_slots, depth);
                    self.expect_vector_prefix("VecIntToFpEx", a, observed, source);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, result, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecResize {
                    dst,
                    a,
                    from,
                    to,
                    lanes,
                    signed: _,
                } => {
                    let source_width = self.vector_width(from, lanes, "VecResize source");
                    let result_width = self.vector_width(to, lanes, "VecResize result");
                    let observed = self.read(&state, a, n_slots, depth);
                    self.expect_vector_prefix("VecResize", a, observed, source_width);
                    self.write(&mut state, dst, result_width, n_slots, depth);
                }
                MicroOpRef::FunnelShift {
                    dst,
                    hi,
                    lo,
                    count,
                    left: _,
                    w,
                } => {
                    let width = self.width(w, "FunnelShift.w");
                    for slot in [hi, lo, count] {
                        let source = self.read(&state, slot, n_slots, depth);
                        self.expect_width("FunnelShift operand", slot, source, width);
                    }
                    // The count is reduced modulo the width by definition, so
                    // unlike `Shl`/`Rol` this carries no in-range obligation.
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::VecFunnelShift {
                    dst,
                    hi,
                    lo,
                    count,
                    left: _,
                    elem_bits,
                    lanes,
                } => {
                    let vector = self.vector_width(elem_bits, lanes, "VecFunnelShift");
                    for (name, slot) in [
                        ("VecFunnelShift hi", hi),
                        ("VecFunnelShift lo", lo),
                        ("VecFunnelShift count", count),
                    ] {
                        let source = self.read(&state, slot, n_slots, depth);
                        self.expect_vector_width(name, slot, source, vector);
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::FpFma { dst, a, b, c, w } => {
                    let width = self.width(w, "FpFma.w");
                    for slot in [a, b, c] {
                        let source = self.read(&state, slot, n_slots, depth);
                        self.expect_width("FpFma operand", slot, source, width);
                    }
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::FpFmaEx {
                    dst,
                    status,
                    a,
                    b,
                    c,
                    w,
                    round,
                } => {
                    let width = self.width(w, "FpFmaEx.w");
                    for slot in [a, b, c] {
                        let source = self.read(&state, slot, n_slots, depth);
                        self.expect_width("FpFmaEx operand", slot, source, width);
                    }
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, width, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpBinOpEx {
                    dst,
                    status,
                    a,
                    b,
                    w,
                    round,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "FpBinOpEx.w");
                    self.expect_width("FpBinOpEx lhs", a, a_width, width);
                    self.expect_width("FpBinOpEx rhs", b, b_width, width);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, width, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::AtomicRmw {
                    dst,
                    op,
                    addr,
                    val,
                    w,
                    event,
                } => {
                    self.report.requires_atomic_contracts = true;
                    if event.privilege == crate::MemoryPrivilegePolicy::Unprivileged {
                        self.report.requires_unprivileged_atomics = true;
                    } else {
                        self.report.requires_general_atomics = true;
                    }
                    self.operand(event.memory_operand);
                    self.read(&state, addr, n_slots, depth);
                    let value = self.read(&state, val, n_slots, depth);
                    let width = self.width(w, "AtomicRmw.w");
                    // `CompareAdd` packs its comparand and addend as two lanes
                    // of a value twice the access width; every other op takes
                    // a value of the access width.
                    let value_width = if matches!(op, crate::ops::AtomicOp::CompareAdd(_)) {
                        self.doubled_width(width, "AtomicRmw.compare_add value")
                    } else {
                        width
                    };
                    self.expect_width("AtomicRmw value", val, value, value_width);
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::LoadExcl {
                    dst,
                    addr,
                    w,
                    event,
                } => {
                    self.report.requires_atomic_contracts = true;
                    if event.privilege == crate::MemoryPrivilegePolicy::Unprivileged {
                        self.report.requires_unprivileged_exclusives = true;
                    } else {
                        self.report.requires_general_atomics = true;
                    }
                    self.operand(event.memory_operand);
                    self.read(&state, addr, n_slots, depth);
                    let width = self.width(w, "LoadExcl.w");
                    self.write(&mut state, dst, width, n_slots, depth);
                    state.observe_effect();
                }
                op @ (MicroOpRef::StoreExcl {
                    dst,
                    addr,
                    src,
                    w,
                    event,
                }
                | MicroOpRef::StoreExclCond {
                    dst,
                    addr,
                    src,
                    w,
                    event,
                    ..
                }) => {
                    self.report.requires_atomic_contracts = true;
                    if event.privilege == crate::MemoryPrivilegePolicy::Unprivileged {
                        self.report.requires_unprivileged_exclusives = true;
                    } else {
                        self.report.requires_general_atomics = true;
                    }
                    if let MicroOpRef::StoreExclCond { cond, .. } = op {
                        let condition = self.read(&state, cond, n_slots, depth);
                        self.expect_one_bit("StoreExclCond predicate", cond, condition);
                    }
                    self.operand(event.memory_operand);
                    self.read(&state, addr, n_slots, depth);
                    let source = self.read(&state, src, n_slots, depth);
                    let width = self.width(w, "StoreExcl.w");
                    self.expect_width("StoreExcl source", src, source, width);
                    self.write(&mut state, dst, ValueWidth::Concrete(1), n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::AtomicCmpxchg {
                    old,
                    ok,
                    addr,
                    expected,
                    desired,
                    w,
                    event,
                    failure_ordering,
                    ..
                } => {
                    self.report.requires_atomic_contracts = true;
                    if event.privilege == crate::MemoryPrivilegePolicy::Unprivileged {
                        self.report.requires_unprivileged_atomics = true;
                    } else {
                        self.report.requires_general_atomics = true;
                    }
                    self.operand(event.memory_operand);
                    self.read(&state, addr, n_slots, depth);
                    let expected_width = self.read(&state, expected, n_slots, depth);
                    let desired_width = self.read(&state, desired, n_slots, depth);
                    let width = self.width(w, "AtomicCmpxchg.w");
                    self.expect_width("AtomicCmpxchg expected", expected, expected_width, width);
                    self.expect_width("AtomicCmpxchg desired", desired, desired_width, width);
                    if old == ok {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "old",
                            second: "ok",
                            slot: old,
                        });
                    }
                    if let CompareExchangeFailureOrderingSource::Explicit(failure) =
                        failure_ordering
                    {
                        let valid = matches!(
                            failure,
                            CompareExchangeFailureOrdering::SameAsEvent
                                | CompareExchangeFailureOrdering::Unknown
                        ) || matches!(
                            failure,
                            CompareExchangeFailureOrdering::Explicit(ordering)
                                if ordering.is_atomic_strength()
                        );
                        if !valid {
                            self.emit(VerifyErrorKind::InvalidCompareExchangeFailureOrdering {
                                failure,
                            });
                        }
                    }
                    self.write(&mut state, old, width, n_slots, depth);
                    self.write(&mut state, ok, ValueWidth::Concrete(1), n_slots, depth);
                    state.observe_effect();
                }
                MicroOpRef::Fence { request } => {
                    self.report.requires_fence_contracts = true;
                    let request = request.resolve(self.insn);
                    if !self.report.fence_requests.contains(&request) {
                        self.report.fence_requests.push(request);
                    }
                    state.observe_effect();
                }
                MicroOpRef::ClearReservation { reservation } => {
                    if !self.report.reservation_clears.contains(&reservation) {
                        self.report.reservation_clears.push(reservation);
                    }
                    state.observe_effect();
                }
                MicroOpRef::Transaction { model } => {
                    self.set_transaction(&mut state, model, in_loop)
                }
                MicroOpRef::Progress { model } => self.set_progress(&mut state, model, in_loop),
                MicroOpRef::Commit => {
                    if !matches!(
                        state.pending_checkpoint_effects,
                        PendingCheckpointEffects::Some
                    ) {
                        self.emit(VerifyErrorKind::CommitWithoutPendingEffects);
                    }
                    state.observable_effect = true;
                    state.pending_checkpoint_effects = PendingCheckpointEffects::None;
                }
                MicroOpRef::FpUnary { dst, a, w, .. } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "FpUnary.w");
                    self.expect_width("FpUnary", a, source, width);
                    self.write(&mut state, dst, width, n_slots, depth);
                }
                MicroOpRef::FpUnaryEx {
                    dst,
                    status,
                    a,
                    w,
                    round,
                    ..
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let width = self.width(w, "FpUnaryEx.w");
                    self.expect_width("FpUnaryEx", a, source, width);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, width, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpConvert {
                    dst,
                    status,
                    a,
                    from,
                    to,
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let from = self.width(from, "FpConvert.from");
                    let to = self.width(to, "FpConvert.to");
                    self.expect_width("FpConvert source", a, source, from);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, to, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpConvertEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    round,
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let from = self.width(from, "FpConvertEx.from");
                    let to = self.width(to, "FpConvertEx.to");
                    self.expect_width("FpConvertEx source", a, source, from);
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, to, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpToIntEx {
                    dst,
                    status,
                    a,
                    to,
                    round,
                    ..
                } => {
                    self.read(&state, a, n_slots, depth);
                    let to = self.width(to, "FpToIntEx.to");
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, to, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpToInt { dst, a, to, .. } | MicroOpRef::IntToFp { dst, a, to, .. } => {
                    self.read(&state, a, n_slots, depth);
                    let to = self.width(to, "FpConvert.to");
                    self.write(&mut state, dst, to, n_slots, depth);
                }
                MicroOpRef::IntToFpEx {
                    dst,
                    status,
                    a,
                    to,
                    round,
                    ..
                } => {
                    self.read(&state, a, n_slots, depth);
                    let to = self.width(to, "IntToFpEx.to");
                    self.check_round(round);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, to, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::FpCompare {
                    dst,
                    status,
                    a,
                    b,
                    w,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "FpCompare.w");
                    self.expect_width("FpCompare lhs", a, a_width, width);
                    self.expect_width("FpCompare rhs", b, b_width, width);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, ValueWidth::Concrete(1), n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VExtract {
                    dst,
                    vec,
                    lane,
                    elem_bits,
                } => {
                    let vector = self.read(&state, vec, n_slots, depth);
                    let elem = self.width(elem_bits, "VExtract.elem_bits");
                    if let (ValueWidth::Concrete(vector), ValueWidth::Concrete(elem)) =
                        (vector, elem)
                        && vector % elem != 0
                    {
                        self.emit(VerifyErrorKind::VectorExtentMismatch {
                            operation: "VExtract",
                            slot: vec,
                            expected: vector / elem * elem,
                            actual: vector,
                        });
                    }
                    self.check_lane("VExtract.lane", lane, vector, elem);
                    let facts = self.facts(&state, vec).splat;
                    self.write(&mut state, dst, elem, n_slots, depth);
                    if let Some(facts) = facts {
                        self.set_facts(&mut state, dst, ValueFacts::scalar(facts));
                    }
                }
                MicroOpRef::VInsert {
                    dst,
                    vec,
                    elem,
                    lane,
                } => {
                    let vector = self.read(&state, vec, n_slots, depth);
                    let element = self.read(&state, elem, n_slots, depth);
                    if let (ValueWidth::Concrete(vector), ValueWidth::Concrete(element)) =
                        (vector, element)
                        && vector % element != 0
                    {
                        self.emit(VerifyErrorKind::VectorExtentMismatch {
                            operation: "VInsert",
                            slot: vec,
                            expected: vector / element * element,
                            actual: vector,
                        });
                    }
                    self.check_lane("VInsert.lane", lane, vector, element);
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::VBroadcast {
                    dst,
                    scalar,
                    elem_bits,
                    lanes,
                } => {
                    let source = self.read(&state, scalar, n_slots, depth);
                    let elem = self.width(elem_bits, "VBroadcast.elem_bits");
                    self.expect_width("VBroadcast scalar", scalar, source, elem);
                    let vector = self.vector_width(elem_bits, lanes, "VBroadcast");
                    let scalar_facts = self.facts(&state, scalar).scalar;
                    self.write(&mut state, dst, vector, n_slots, depth);
                    self.set_facts(
                        &mut state,
                        dst,
                        ValueFacts {
                            splat: Some(scalar_facts),
                            ..ValueFacts::default()
                        },
                    );
                }
                MicroOpRef::VShuffle { dst, a, b, mask } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    self.expect_vector_width("VShuffle operands", b, b_width, a_width);
                    if mask.is_empty() {
                        self.emit(VerifyErrorKind::EmptyShuffleMask);
                    }
                    if let Ok(mask_bits) = u16::try_from(mask.len().saturating_mul(8)) {
                        if i64::from(mask_bits) > MAX_VALUE_BITS {
                            self.emit(VerifyErrorKind::InvalidWidth {
                                field: "VShuffle.mask",
                                value: i64::from(mask_bits),
                            });
                        }
                        self.expect_vector_width(
                            "VShuffle mask",
                            a,
                            a_width,
                            ValueWidth::Concrete(mask_bits),
                        );
                    } else {
                        self.emit(VerifyErrorKind::InvalidWidth {
                            field: "VShuffle.mask",
                            value: i64::MAX,
                        });
                    }
                    if let ValueWidth::Concrete(bits) = a_width {
                        let inputs = usize::from(bits / 8).saturating_mul(2);
                        for (position, &selector) in mask.iter().enumerate() {
                            if usize::from(selector) >= inputs {
                                self.emit(VerifyErrorKind::ShuffleSelectorOutOfBounds {
                                    position,
                                    selector,
                                    inputs,
                                });
                            }
                        }
                    } else {
                        self.require("VShuffle", PartialOpRequirement::ShuffleSelectorInBounds);
                    }
                    self.write(&mut state, dst, a_width, n_slots, depth);
                }
                MicroOpRef::Lut {
                    dst,
                    idx,
                    table,
                    elem_bits,
                } => {
                    let index = self.read(&state, idx, n_slots, depth);
                    let elem = self.width(elem_bits, "Lut.elem_bits");
                    self.expect_width("Lut index", idx, index, elem);
                    if table.is_empty() {
                        self.emit(VerifyErrorKind::EmptyLookupTable);
                    } else if !table.len().is_power_of_two() {
                        self.emit(VerifyErrorKind::NonPowerOfTwoLookupTable { len: table.len() });
                    }
                    self.write(&mut state, dst, elem, n_slots, depth);
                }
                MicroOpRef::VecBinOp {
                    dst,
                    op,
                    a,
                    b,
                    elem_bits,
                    lanes,
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let elem = self.width(elem_bits, "VecBinOp.elem_bits");
                    let vector = self.vector_width(elem_bits, lanes, "VecBinOp");
                    self.expect_vector_width("VecBinOp lhs", a, a_width, vector);
                    self.expect_vector_width("VecBinOp rhs", b, b_width, vector);
                    self.check_partial_vec_binop(&state, op, a, b, elem);
                    // One side is enough. `x & mask` is bounded by `mask`
                    // whatever `x` holds, so requiring a splat on *both* sides
                    // lost the bound whenever a lane count came straight from a
                    // vector register rather than a broadcast — which is
                    // exactly the shape a packed variable rotate has. A missing
                    // splat is treated as an unconstrained lane, which is
                    // sound: the derived fact then holds for any lane value.
                    let a_splat = self.facts(&state, a).splat;
                    let b_splat = self.facts(&state, b).splat;
                    let facts = (a_splat.is_some() || b_splat.is_some()).then(|| {
                        transfer_binop(
                            op,
                            &a_splat.unwrap_or_default(),
                            &b_splat.unwrap_or_default(),
                            elem,
                        )
                    });
                    self.write(&mut state, dst, vector, n_slots, depth);
                    if let Some(facts) = facts {
                        self.set_facts(
                            &mut state,
                            dst,
                            ValueFacts {
                                splat: Some(facts),
                                ..ValueFacts::default()
                            },
                        );
                    }
                }
                MicroOpRef::VecBinOpEntry {
                    dst,
                    a,
                    b,
                    elem_bits,
                    lanes,
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let elem = self.width(elem_bits, "VecBinOpEntry.elem_bits");
                    let vector = self.vector_width(elem_bits, lanes, "VecBinOpEntry");
                    self.expect_vector_width("VecBinOpEntry lhs", a, a_width, vector);
                    self.expect_vector_width("VecBinOpEntry rhs", b, b_width, vector);
                    if let Some(op) = self.entry.and_then(|entry| match entry.op {
                        OpKind::Bin(op) => Some(op),
                        _ => None,
                    }) {
                        self.check_partial_vec_binop(&state, op, a, b, elem);
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::VecCompare {
                    dst,
                    a,
                    b,
                    elem_bits,
                    lanes,
                    ..
                }
                | MicroOpRef::VecFpBinOp {
                    dst,
                    a,
                    b,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "Vector");
                    self.expect_vector_width("vector lhs", a, a_width, vector);
                    self.expect_vector_width("vector rhs", b, b_width, vector);
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                // Split out for its optional status output, like VecFpBinOpEx.
                MicroOpRef::VecFpCompare {
                    dst,
                    status,
                    a,
                    b,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "Vector");
                    self.expect_vector_width("vector lhs", a, a_width, vector);
                    self.expect_vector_width("vector rhs", b, b_width, vector);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                // Split out of the group above because of the optional status
                // output: one 32-bit `FpExceptionFlags` for the whole vector.
                MicroOpRef::VecFpBinOpEx {
                    dst,
                    status,
                    a,
                    b,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "Vector");
                    self.expect_vector_width("vector lhs", a, a_width, vector);
                    self.expect_vector_width("vector rhs", b, b_width, vector);
                    if status == Some(dst) {
                        self.emit(VerifyErrorKind::CoincidentOutputs {
                            first: "dst",
                            second: "status",
                            slot: dst,
                        });
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                    if let Some(status) = status {
                        self.write(&mut state, status, ValueWidth::Concrete(32), n_slots, depth);
                    }
                }
                MicroOpRef::VecReduce {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let elem = self.width(elem_bits, "VecReduce.elem_bits");
                    let vector = self.vector_width(elem_bits, lanes, "VecReduce");
                    self.expect_vector_width("VecReduce source", a, source, vector);
                    self.write(&mut state, dst, elem, n_slots, depth);
                }
                MicroOpRef::VecFpUnary {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    ..
                }
                | MicroOpRef::VecIntToFp {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    ..
                }
                | MicroOpRef::VecFpToInt {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    ..
                }
                | MicroOpRef::VecUnOpEntry {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "Vector");
                    self.expect_vector_width("vector source", a, source, vector);
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::VecUnOp {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let source = self.read(&state, a, n_slots, depth);
                    let vector = self.vector_width(elem_bits, lanes, "VecUnOp");
                    self.expect_vector_width("VecUnOp source", a, source, vector);
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::VecShiftVar {
                    dst,
                    a,
                    count,
                    elem_bits,
                    lanes,
                    ..
                } => {
                    let a_width = self.read(&state, a, n_slots, depth);
                    let count_width = self.read(&state, count, n_slots, depth);
                    if let ConstEval::Value(bits) = self.eval(elem_bits)
                        && bits < 8
                    {
                        self.emit(VerifyErrorKind::InvalidWidth {
                            field: "VecShiftVar.elem_bits",
                            value: bits,
                        });
                    }
                    let vector = self.vector_width(elem_bits, lanes, "VecShiftVar");
                    self.expect_vector_width("VecShiftVar value", a, a_width, vector);
                    self.expect_vector_width("VecShiftVar count", count, count_width, vector);
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::VecFpFma {
                    dst,
                    a,
                    b,
                    c,
                    elem_bits,
                    lanes,
                } => {
                    let vector = self.vector_width(elem_bits, lanes, "VecFpFma");
                    for slot in [a, b, c] {
                        let source = self.read(&state, slot, n_slots, depth);
                        self.expect_vector_width("VecFpFma operand", slot, source, vector);
                    }
                    self.write(&mut state, dst, vector, n_slots, depth);
                }
                MicroOpRef::StructuredLoad { list, mem, .. }
                | MicroOpRef::StructuredStore { list, mem, .. } => {
                    self.operand(list);
                    self.operand(mem);
                    state.observe_effect();
                }
                MicroOpRef::VectorTableLookup {
                    dst,
                    table,
                    indices,
                    ..
                } => {
                    self.operand(dst);
                    self.operand(table);
                    self.operand(indices);
                    state.observe_effect();
                }
                MicroOpRef::EmitFlags {
                    result, a, b, w, ..
                }
                | MicroOpRef::EmitFlagsEntry { result, a, b, w } => {
                    let result_width = self.read(&state, result, n_slots, depth);
                    let a_width = self.read(&state, a, n_slots, depth);
                    let b_width = self.read(&state, b, n_slots, depth);
                    let width = self.width(w, "EmitFlags.w");
                    self.expect_width("EmitFlags result", result, result_width, width);
                    self.expect_width("EmitFlags lhs", a, a_width, width);
                    self.expect_width("EmitFlags rhs", b, b_width, width);
                    state.observe_effect();
                }
                MicroOpRef::EvalCond { dst, cond } => {
                    self.check_cond(cond);
                    self.write(&mut state, dst, ValueWidth::Concrete(1), n_slots, depth);
                }
                MicroOpRef::Intrinsic {
                    dsts,
                    name,
                    args,
                    w,
                    volatile,
                    clobbers,
                } => {
                    for slot in args {
                        self.read(&state, *slot, n_slots, depth);
                    }
                    let width = if !dsts.is_empty() {
                        self.storage_width(w, "Intrinsic.w")
                    } else {
                        self.immediate(w, "Intrinsic.w");
                        ValueWidth::Unknown
                    };
                    if name.is_empty() {
                        self.emit(VerifyErrorKind::EmptyIntrinsicName);
                    }
                    let mut outputs = HashSet::new();
                    for slot in dsts {
                        if !outputs.insert(*slot) {
                            self.emit(VerifyErrorKind::DuplicateOutputSlot { slot: *slot });
                        }
                        self.write(&mut state, *slot, width, n_slots, depth);
                    }
                    if volatile || !clobbers.is_empty() || dsts.is_empty() {
                        state.observe_effect();
                    }
                }
                MicroOpRef::OpaqueIntrinsic {
                    dsts,
                    args,
                    w,
                    descriptor,
                } => {
                    for slot in args {
                        self.read(&state, *slot, n_slots, depth);
                    }
                    let width = if !dsts.is_empty() {
                        self.storage_width(w, "OpaqueIntrinsic.w")
                    } else {
                        self.immediate(w, "OpaqueIntrinsic.w");
                        ValueWidth::Unknown
                    };
                    let dummy_inputs = vec![1_u16; args.len()];
                    let dummy_outputs = vec![1_u16; dsts.len()];
                    match descriptor.materialize_with_limits(
                        &dummy_inputs,
                        &dummy_outputs,
                        self.limits,
                    ) {
                        Ok(materialized) => {
                            if !materialized.is_removable_if_outputs_unused() {
                                state.observe_effect();
                            }
                            if !self.report.opaque_intrinsics.contains(&materialized) {
                                self.report.opaque_intrinsics.push(materialized);
                            }
                        }
                        Err(error) => {
                            self.emit(VerifyErrorKind::InvalidOpaqueIntrinsic { error });
                        }
                    }
                    let mut outputs = HashSet::new();
                    for slot in dsts {
                        if !outputs.insert(*slot) {
                            self.emit(VerifyErrorKind::DuplicateOutputSlot { slot: *slot });
                        }
                        self.write(&mut state, *slot, width, n_slots, depth);
                    }
                }
                MicroOpRef::TrapIf { cond, .. } => {
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("TrapIf", cond, condition);
                    self.report.requires_guarded_faults = true;
                    state.observe_exception();
                }
                MicroOpRef::TrapIfCode { cond, code, .. } => {
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("TrapIfCode", cond, condition);
                    let code_width = self.read(&state, code, n_slots, depth);
                    self.expect_width(
                        "TrapIfCode error code",
                        code,
                        code_width,
                        ValueWidth::Concrete(32),
                    );
                    self.report.requires_guarded_faults = true;
                    state.observe_exception();
                }
                MicroOpRef::Require { cond, .. } => {
                    let condition = self.read(&state, cond, n_slots, depth);
                    self.expect_one_bit("Require", cond, condition);
                    self.report.requires_requirements = true;
                    state.observe_effect();
                }
                MicroOpRef::Fault { .. } => {
                    state.observe_exception();
                    // An unconditional architectural fault ends this behavior
                    // at the faulting event. The VM still attaches its required
                    // terminal control record, but no later micro-op may emit on
                    // the faulted path.
                    state.falls_through = false;
                }
                MicroOpRef::StaticIf { pred, then, els } => {
                    self.check_pred(pred);
                    let incoming = state.clone();
                    match self
                        .eval_pred(pred, lane)
                        .or_else(|| incoming.assumed(pred))
                    {
                        Some(true) => {
                            let mut incoming = incoming;
                            incoming.assume(pred, true);
                            self.path.push(VerifyPathElement::Then);
                            state = self.verify_ops(then, incoming, n_slots, depth, in_loop, lane);
                            self.path.pop();
                        }
                        Some(false) => {
                            let mut incoming = incoming;
                            incoming.assume(pred, false);
                            self.path.push(VerifyPathElement::Else);
                            state = self.verify_ops(els, incoming, n_slots, depth, in_loop, lane);
                            self.path.pop();
                        }
                        None => {
                            let mut then_input = incoming.clone();
                            then_input.assume(pred, true);
                            self.path.push(VerifyPathElement::Then);
                            let then_state =
                                self.verify_ops(then, then_input, n_slots, depth, in_loop, lane);
                            self.path.pop();

                            let mut else_input = incoming;
                            else_input.assume(pred, false);
                            self.path.push(VerifyPathElement::Else);
                            let else_state =
                                self.verify_ops(els, else_input, n_slots, depth, in_loop, lane);
                            self.path.pop();

                            state = self.merge_branches(then_state, else_state);
                        }
                    }
                }
                MicroOpRef::Unroll { count, body } => {
                    self.count(count, "Unroll.count");
                    let count_value = self.eval(count);
                    self.path.push(VerifyPathElement::UnrollBody);
                    self.outer_lanes.push(lane);
                    let mut body_state = state.clone();
                    let mut repeated_state = None;
                    match count_value {
                        ConstEval::Value(iterations) if iterations > 0 => {
                            for lane in 0..iterations {
                                if !body_state.falls_through {
                                    break;
                                }
                                body_state = self.verify_ops(
                                    body,
                                    body_state,
                                    n_slots,
                                    depth,
                                    true,
                                    Some(lane),
                                );
                            }
                        }
                        _ => {
                            body_state =
                                self.verify_ops(body, body_state, n_slots, depth, true, None);
                            // One structural pass proves the zero/one-iteration
                            // cases. A second pass closes checkpoint ordering for
                            // every larger dynamic count: the final checkpoint
                            // state of a loop body is determined by its last
                            // observable effect or Commit, so another pass is a
                            // fixed point for this invariant.
                            if matches!(count_value, ConstEval::Dynamic) && body_state.falls_through
                            {
                                repeated_state = Some(self.verify_ops(
                                    body,
                                    body_state.clone(),
                                    n_slots,
                                    depth,
                                    true,
                                    None,
                                ));
                            }
                        }
                    }
                    self.outer_lanes.pop();
                    self.path.pop();
                    match count_value {
                        // A statically positive loop executes at least once, so
                        // its definitions and terminal effect dominate the tail.
                        ConstEval::Value(iterations) if iterations > 0 => state = body_state,
                        ConstEval::Value(_) => {}
                        // A dynamic count may be zero. Definitions do not escape,
                        // but effects remain possible and block later metadata.
                        // Only fall-through iterations contribute pending effects
                        // to the loop tail; a terminal iteration has no tail.
                        _ => {
                            state.observable_effect |= body_state.observable_effect;
                            if body_state.falls_through {
                                state.pending_checkpoint_effects = state
                                    .pending_checkpoint_effects
                                    .merge(body_state.pending_checkpoint_effects);
                            }
                            if let Some(repeated_state) = repeated_state {
                                state.observable_effect |= repeated_state.observable_effect;
                                if repeated_state.falls_through {
                                    state.pending_checkpoint_effects = state
                                        .pending_checkpoint_effects
                                        .merge(repeated_state.pending_checkpoint_effects);
                                }
                            }
                        }
                    }
                }
                MicroOpRef::VLoop {
                    count,
                    count_bits,
                    max,
                    active,
                    body,
                } => {
                    let runtime_count = self.read(&state, count, n_slots, depth);
                    if count_bits == 0 || i64::from(count_bits) > MAX_VALUE_BITS {
                        self.emit(VerifyErrorKind::InvalidIndexWidth { bits: count_bits });
                    }
                    self.expect_width(
                        "VLoop count",
                        count,
                        runtime_count,
                        ValueWidth::Concrete(count_bits),
                    );
                    self.count(max, "VLoop.max");
                    let max_value = self.eval(max);
                    let mut body_input = state.clone();
                    self.path.push(VerifyPathElement::VLoopBody);
                    self.outer_lanes.push(lane);
                    self.write(
                        &mut body_input,
                        active,
                        ValueWidth::Concrete(1),
                        n_slots,
                        depth,
                    );
                    let mut body_state = body_input;
                    let mut repeated_state = None;
                    match max_value {
                        ConstEval::Value(iterations) if iterations > 0 => {
                            for lane in 0..iterations {
                                if !body_state.falls_through {
                                    break;
                                }
                                self.write(
                                    &mut body_state,
                                    active,
                                    ValueWidth::Concrete(1),
                                    n_slots,
                                    depth,
                                );
                                body_state = self.verify_ops(
                                    body,
                                    body_state,
                                    n_slots,
                                    depth,
                                    true,
                                    Some(lane),
                                );
                            }
                        }
                        _ => {
                            body_state =
                                self.verify_ops(body, body_state, n_slots, depth, true, None);
                            if matches!(max_value, ConstEval::Dynamic) && body_state.falls_through {
                                let mut repeated = body_state.clone();
                                self.write(
                                    &mut repeated,
                                    active,
                                    ValueWidth::Concrete(1),
                                    n_slots,
                                    depth,
                                );
                                repeated_state = Some(
                                    self.verify_ops(body, repeated, n_slots, depth, true, None),
                                );
                            }
                        }
                    }
                    self.outer_lanes.pop();
                    self.path.pop();
                    match max_value {
                        ConstEval::Value(iterations) if iterations > 0 => state = body_state,
                        ConstEval::Value(_) => {}
                        _ => {
                            state.observable_effect |= body_state.observable_effect;
                            if body_state.falls_through {
                                state.pending_checkpoint_effects = state
                                    .pending_checkpoint_effects
                                    .merge(body_state.pending_checkpoint_effects);
                            }
                            if let Some(repeated_state) = repeated_state {
                                state.observable_effect |= repeated_state.observable_effect;
                                if repeated_state.falls_through {
                                    state.pending_checkpoint_effects = state
                                        .pending_checkpoint_effects
                                        .merge(repeated_state.pending_checkpoint_effects);
                                }
                            }
                        }
                    }
                }
                MicroOpRef::Return(effect) => {
                    self.verify_effect(effect, &mut state, n_slots, depth);
                    state.falls_through = false;
                }
            }

            self.path.pop();
        }
        state
    }

    fn eval_pred(&self, pred: BuildPred, lane: Option<i64>) -> Option<bool> {
        eval_pred_for(self.insn?, self.entry?, pred, lane)
    }

    fn merge_branches(&mut self, then_state: FlowState, else_state: FlowState) -> FlowState {
        match (then_state.falls_through, else_state.falls_through) {
            (false, false) => FlowState {
                falls_through: false,
                ..then_state
            },
            (true, false) => then_state,
            (false, true) => else_state,
            (true, true) => {
                let defs = then_state
                    .defs
                    .iter()
                    .zip(&else_state.defs)
                    .map(|(a, b)| *a && *b)
                    .collect();
                let definitions = then_state
                    .definitions
                    .iter()
                    .zip(&else_state.definitions)
                    .map(|(left, right)| (left == right).then(|| left.clone()).flatten())
                    .collect();
                let widths = then_state
                    .widths
                    .iter()
                    .copied()
                    .zip(else_state.widths.iter().copied())
                    .map(|(left, right)| merge_value_width(left, right))
                    .collect();
                let facts = then_state
                    .facts
                    .iter()
                    .zip(&else_state.facts)
                    .map(|(left, right)| left.merge(right))
                    .collect();
                let guarded_defs = then_state
                    .guarded_defs
                    .iter()
                    .zip(&else_state.guarded_defs)
                    .map(|(left, right)| {
                        let mut merged = left.clone();
                        for guard in right {
                            if !merged.iter().any(|existing| same_guard(existing, guard)) {
                                merged.push(guard.clone());
                            }
                        }
                        merged
                    })
                    .collect();
                let guarded_widths = then_state
                    .guarded_widths
                    .iter()
                    .zip(&else_state.guarded_widths)
                    .map(|(left, right)| {
                        let mut merged = left.clone();
                        for candidate in right {
                            if let Some(existing) = merged
                                .iter_mut()
                                .find(|existing| same_guard(&existing.guard, &candidate.guard))
                            {
                                existing.width = merge_value_width(existing.width, candidate.width);
                            } else {
                                merged.push(candidate.clone());
                            }
                        }
                        merged
                    })
                    .collect();
                let guarded_facts = then_state
                    .guarded_facts
                    .iter()
                    .zip(&else_state.guarded_facts)
                    .map(|(left, right)| {
                        let mut merged = left.clone();
                        for candidate in right {
                            if let Some(existing) = merged
                                .iter_mut()
                                .find(|existing| same_guard(&existing.guard, &candidate.guard))
                            {
                                existing.facts = existing.facts.merge(&candidate.facts);
                            } else {
                                merged.push(candidate.clone());
                            }
                        }
                        merged
                    })
                    .collect();
                let assumptions = then_state
                    .assumptions
                    .iter()
                    .copied()
                    .filter(|left| {
                        else_state
                            .assumptions
                            .iter()
                            .any(|right| same_fact(*left, *right))
                    })
                    .collect();
                let transaction = merge_meta(then_state.transaction, else_state.transaction);
                let progress = merge_meta(then_state.progress, else_state.progress);
                let architectural_writes = then_state
                    .architectural_writes
                    .iter()
                    .filter(|write| else_state.architectural_writes.contains(write))
                    .cloned()
                    .collect();
                if matches!(transaction, Meta::Divergent) || matches!(progress, Meta::Divergent) {
                    self.emit(VerifyErrorKind::DivergentTransactionMetadata);
                }
                FlowState {
                    defs,
                    definitions,
                    widths,
                    facts,
                    guarded_defs,
                    guarded_widths,
                    guarded_facts,
                    assumptions,
                    falls_through: true,
                    transaction,
                    progress,
                    observable_effect: then_state.observable_effect || else_state.observable_effect,
                    pending_checkpoint_effects: then_state
                        .pending_checkpoint_effects
                        .merge(else_state.pending_checkpoint_effects),
                    architectural_writes,
                }
            }
        }
    }
}

fn same_fact(left: PredFact, right: PredFact) -> bool {
    left.value == right.value && same_pred(left.pred, right.pred)
}

fn same_guard(left: &[PredFact], right: &[PredFact]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .all(|fact| right.iter().any(|candidate| same_fact(*fact, *candidate)))
}

fn same_pred(left: BuildPred, right: BuildPred) -> bool {
    use BuildPred::*;
    match (left, right) {
        (ElemBitsEq(a), ElemBitsEq(b))
        | (DstWidthEq(a), DstWidthEq(b))
        | (DstWidthNe(a), DstWidthNe(b))
        | (DstWidthGe(a), DstWidthGe(b))
        | (DstWidthLe(a), DstWidthLe(b)) => a == b,
        (OperandIsMemory(a), OperandIsMemory(b))
        | (OperandIsImmediate(a), OperandIsImmediate(b))
        | (OperandIsSystemRegister(a), OperandIsSystemRegister(b))
        | (OperandImmZero(a), OperandImmZero(b))
        | (OperandIsRegister(a), OperandIsRegister(b))
        | (OperandCountGe(a), OperandCountGe(b))
        | (OperandHasLane(a), OperandHasLane(b)) => a == b,
        (
            OperandImmBit {
                op: a_op,
                bit: a_bit,
            },
            OperandImmBit {
                op: b_op,
                bit: b_bit,
            },
        ) => a_op == b_op && a_bit == b_bit,
        (OperandWidthGe { op: a_op, n: a_n }, OperandWidthGe { op: b_op, n: b_n }) => {
            a_op == b_op && a_n == b_n
        }
        (Mvex(a), Mvex(b)) => a == b,
        (PredicateIs(a), PredicateIs(b)) => a == b,
        (OperandRegisterIs { op: a_op, id: a_id }, OperandRegisterIs { op: b_op, id: b_id })
        | (MemoryBaseIs { op: a_op, id: a_id }, MemoryBaseIs { op: b_op, id: b_id }) => {
            a_op == b_op && a_id == b_id
        }
        (
            OperandRegisterInRange {
                op: a_op,
                first: a_first,
                count: a_count,
            },
            OperandRegisterInRange {
                op: b_op,
                first: b_first,
                count: b_count,
            },
        ) => a_op == b_op && a_first == b_first && a_count == b_count,
        (
            WritebackOverlapsRegister {
                register: a_reg,
                memory: a_mem,
            },
            WritebackOverlapsRegister {
                register: b_reg,
                memory: b_mem,
            },
        ) => a_reg == b_reg && a_mem == b_mem,
        (OperandHasWriteback(a), OperandHasWriteback(b)) => a == b,
        (
            OperandsSameRegister {
                left: al,
                right: ar,
            },
            OperandsSameRegister {
                left: bl,
                right: br,
            },
        ) => al == bl && ar == br,
        (
            OperandRegisterShiftIs { op: a_op, kind: a },
            OperandRegisterShiftIs { op: b_op, kind: b },
        ) => a_op == b_op && a == b,
        (
            OperandRegisterExtendIs { op: a_op, kind: a },
            OperandRegisterExtendIs { op: b_op, kind: b },
        ) => a_op == b_op && a == b,
        (HasPredicate, HasPredicate)
        | (HasRepPrefix, HasRepPrefix)
        | (HasRepNePrefix, HasRepNePrefix)
        | (IsVector, IsVector)
        | (LaneEven, LaneEven)
        | (HasBroadcast, HasBroadcast)
        | (HasEmbeddedRounding, HasEmbeddedRounding)
        | (SuppressAllExceptions, SuppressAllExceptions)
        | (MaskZeroing, MaskZeroing)
        | (HasWriteMask, HasWriteMask)
        | (LongMode, LongMode)
        | (LegacyMode16, LegacyMode16)
        | (EntryCarryIn, EntryCarryIn)
        | (EntryIsExtend, EntryIsExtend)
        | (EntryHasNarrow, EntryHasNarrow) => true,
        _ => false,
    }
}

fn merge_meta<T: Copy + PartialEq>(left: Meta<T>, right: Meta<T>) -> Meta<T> {
    match (left, right) {
        (Meta::Unset, Meta::Unset) => Meta::Unset,
        (Meta::Set(a), Meta::Set(b)) if a == b => Meta::Set(a),
        (Meta::Divergent, _) | (_, Meta::Divergent) => Meta::Divergent,
        _ => Meta::Divergent,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstEval {
    Dynamic,
    Value(i64),
    Overflow,
    InvalidShift(i64),
}

fn eval_const(expression: ImmExprRef<'_>) -> ConstEval {
    use crate::vm::ImmExprRef::*;

    match expression {
        Lit(value) => ConstEval::Value(value),
        DstWidth
        | DstWidthX2
        | HalfDst
        | OperandWidth(_)
        | ImmOfOperand(_)
        | SystemRegisterSelectorOfOperand(_)
        | OperandRegNum(_)
        | ElemBits
        | LaneCount
        | OperandLane(_)
        | OperandLaneBits(_)
        | OperandShift(_)
        | MemScale(_)
        | MemDisp(_)
        | MemIndexWidth(_)
        | Lane
        | OuterLane(_)
        | InsnAddr
        | NextAddr
        | EntryNarrowBits
        | StackWidth
        | AddrWidth
        | AddressSize
        | EmbeddedRounding
        | OperandRegisterShiftAmount(_)
        | OperandRegisterExtendAmount(_)
        | InsnWord
        | GuestAddrWidth
        | X86FpuOpcode
        | MemSegment(_)
        | OperandVectorWidth(_) => ConstEval::Dynamic,
        Add(left, right) => eval_binary(*left, *right, i64::checked_add),
        Sub(left, right) => eval_binary(*left, *right, i64::checked_sub),
        Mul(left, right) => eval_binary(*left, *right, i64::checked_mul),
        And(left, right) => eval_binary(*left, *right, |a, b| Some(a & b)),
        Xor(left, right) => eval_binary(*left, *right, |a, b| Some(a ^ b)),
        Div(left, right) => match (eval_const(*left), eval_const(*right)) {
            (_, ConstEval::Value(0)) => ConstEval::Value(0),
            (ConstEval::Value(a), ConstEval::Value(b)) => a
                .checked_div(b)
                .map(ConstEval::Value)
                .unwrap_or(ConstEval::Overflow),
            (ConstEval::Overflow, _) | (_, ConstEval::Overflow) => ConstEval::Overflow,
            (ConstEval::InvalidShift(s), _) | (_, ConstEval::InvalidShift(s)) => {
                ConstEval::InvalidShift(s)
            }
            _ => ConstEval::Dynamic,
        },
        Shl(left, right) | Shr(left, right) => {
            let left = eval_const(*left);
            let right = eval_const(*right);
            match (left, right) {
                (_, ConstEval::Value(shift)) if !(0..64).contains(&shift) => {
                    ConstEval::InvalidShift(shift)
                }
                (ConstEval::Value(value), ConstEval::Value(shift)) => {
                    if matches!(expression, Shl(_, _)) {
                        value
                            .checked_shl(shift as u32)
                            .map(ConstEval::Value)
                            .unwrap_or(ConstEval::Overflow)
                    } else {
                        value
                            .checked_shr(shift as u32)
                            .map(ConstEval::Value)
                            .unwrap_or(ConstEval::Overflow)
                    }
                }
                (ConstEval::Overflow, _) | (_, ConstEval::Overflow) => ConstEval::Overflow,
                (ConstEval::InvalidShift(s), _) | (_, ConstEval::InvalidShift(s)) => {
                    ConstEval::InvalidShift(s)
                }
                _ => ConstEval::Dynamic,
            }
        }
        Mask(bits) => match eval_const(*bits) {
            ConstEval::Value(bits) if bits <= 0 => ConstEval::Value(0),
            ConstEval::Value(bits) if bits >= 64 => ConstEval::Value(-1),
            ConstEval::Value(63) => ConstEval::Value(i64::MAX),
            ConstEval::Value(bits) => ConstEval::Value((1_i64 << bits) - 1),
            other => other,
        },
    }
}

/// Overflow-safe counterpart to the VM's immediate resolver used solely for
/// concrete resource admission. Missing/wrong-kind operands use the VM's
/// existing zero/default convention; the operand verifier subsequently reports
/// an out-of-range reference without ever indexing it here.
fn eval_for_insn(
    expression: ImmExprRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    lane: Option<i64>,
    outer: &[Option<i64>],
) -> ConstEval {
    use crate::vm::ImmExprRef::*;

    let operand = |index: u8| {
        (usize::from(index) < insn.operand_count()).then(|| insn.operand(usize::from(index)))
    };
    let recurse = |expression| eval_for_insn(expression, insn, entry, lane, outer);

    match expression {
        Lit(value) => ConstEval::Value(value),
        DstWidth => ConstEval::Value(i64::from(insn.operand_width())),
        DstWidthX2 => i64::from(insn.operand_width())
            .checked_mul(2)
            .map(ConstEval::Value)
            .unwrap_or(ConstEval::Overflow),
        HalfDst => ConstEval::Value((i64::from(insn.operand_width()) / 2).max(1)),
        OperandWidth(index) => {
            ConstEval::Value(operand(index).map_or(0, |view| i64::from(operand_view_bits(view))))
        }
        OperandVectorWidth(index) => {
            ConstEval::Value(insn.operand_vector_bits(usize::from(index)).map_or_else(
                || operand(index).map_or(0, |view| i64::from(operand_view_bits(view))),
                i64::from,
            ))
        }
        ImmOfOperand(index) => match operand(index) {
            Some(OperandView::Immediate(immediate)) => immediate
                .try_u64()
                .map(|value| ConstEval::Value(value as i64))
                .unwrap_or(ConstEval::Overflow),
            _ => ConstEval::Value(0),
        },
        SystemRegisterSelectorOfOperand(index) => ConstEval::Value(match operand(index) {
            Some(OperandView::SystemRegister(selector)) => selector.encoding() as i64,
            _ => 0,
        }),
        OperandRegNum(index) => ConstEval::Value(match operand(index) {
            Some(OperandView::Register(register)) => i64::from(register.id.cid),
            _ => 0,
        }),
        ElemBits => ConstEval::Value(i64::from(
            insn.vector_shape()
                .map_or_else(|| insn.operand_width(), |(bits, _)| bits),
        )),
        LaneCount => ConstEval::Value(i64::from(insn.vector_shape().map_or(1, |(_, lanes)| lanes))),
        OperandLane(index) => ConstEval::Value(if usize::from(index) < insn.operand_count() {
            insn.operand_lane(usize::from(index))
                .map_or(0, |(_, lane)| i64::from(lane))
        } else {
            0
        }),
        OperandLaneBits(index) => ConstEval::Value(if usize::from(index) < insn.operand_count() {
            insn.operand_lane(usize::from(index))
                .map_or(0, |(bits, _)| i64::from(bits))
        } else {
            0
        }),
        OperandShift(index) => ConstEval::Value(if usize::from(index) < insn.operand_count() {
            insn.operand_shift(usize::from(index)).map_or(0, i64::from)
        } else {
            0
        }),
        MemScale(index) => ConstEval::Value(match operand(index) {
            Some(OperandView::Memory(memory)) => {
                memory.index.map_or(1, |(_, scale)| i64::from(scale))
            }
            _ => 1,
        }),
        MemDisp(index) => ConstEval::Value(match operand(index) {
            Some(OperandView::Memory(memory)) => memory.displacement,
            _ => 0,
        }),
        MemIndexWidth(index) => ConstEval::Value(match operand(index) {
            Some(OperandView::Memory(memory)) => memory
                .index
                .map_or(0, |(register, _)| i64::from(register.bits)),
            _ => 0,
        }),
        Lane => lane.map_or(ConstEval::Dynamic, ConstEval::Value),
        // `outer` is the verifier's enclosing-lane stack (bottom entry: the
        // top level); a depth naming no loop is reported structurally.
        OuterLane(depth) => crate::vm::outer_lane_index(depth, outer.len())
            .and_then(|index| outer[index])
            .map_or(ConstEval::Dynamic, ConstEval::Value),
        InsnAddr => ConstEval::Value(insn.address() as i64),
        NextAddr => ConstEval::Value(insn.next_address() as i64),
        EntryNarrowBits => ConstEval::Value(i64::from(entry.narrow_bits)),
        // These are LiftCtx properties, not InsnView properties. A loop bound
        // depending on either cannot be admitted at this boundary yet.
        StackWidth | AddrWidth | AddressSize | GuestAddrWidth => ConstEval::Dynamic,
        // An unencodable decorator is reported by `immediate`; it has no value.
        EmbeddedRounding => crate::vm::embedded_rounding_selector(insn.embedded_rounding())
            .map_or(ConstEval::Dynamic, ConstEval::Value),
        OperandRegisterShiftAmount(index) => ConstEval::Value(if operand(index).is_some() {
            insn.operand_register_shift(usize::from(index))
                .map_or(0, |shift| i64::from(shift.amount))
        } else {
            0
        }),
        OperandRegisterExtendAmount(index) => ConstEval::Value(if operand(index).is_some() {
            insn.operand_register_extension(usize::from(index))
                .map_or(0, |extend| i64::from(extend.amount))
        } else {
            0
        }),
        // A missing encoding is reported by `immediate`; it has no value.
        InsnWord => crate::vm::insn_word(insn)
            .map_or(ConstEval::Dynamic, |word| ConstEval::Value(i64::from(word))),
        X86FpuOpcode => crate::vm::x86_fpu_opcode(insn)
            .map_or(ConstEval::Dynamic, |fop| ConstEval::Value(i64::from(fop))),
        MemSegment(index) => ConstEval::Value(if operand(index).is_some() {
            i64::from(crate::vm::mem_segment(insn, index))
        } else {
            i64::from(crate::Segment::Ds as u8)
        }),
        Add(left, right) => eval_binary_values(recurse(*left), recurse(*right), i64::checked_add),
        Sub(left, right) => eval_binary_values(recurse(*left), recurse(*right), i64::checked_sub),
        Mul(left, right) => eval_binary_values(recurse(*left), recurse(*right), i64::checked_mul),
        And(left, right) => eval_binary_values(recurse(*left), recurse(*right), |a, b| Some(a & b)),
        Xor(left, right) => eval_binary_values(recurse(*left), recurse(*right), |a, b| Some(a ^ b)),
        Div(left, right) => match (recurse(*left), recurse(*right)) {
            (_, ConstEval::Value(0)) => ConstEval::Value(0),
            (ConstEval::Value(a), ConstEval::Value(b)) => a
                .checked_div(b)
                .map(ConstEval::Value)
                .unwrap_or(ConstEval::Overflow),
            (ConstEval::Overflow, _) | (_, ConstEval::Overflow) => ConstEval::Overflow,
            (ConstEval::InvalidShift(shift), _) | (_, ConstEval::InvalidShift(shift)) => {
                ConstEval::InvalidShift(shift)
            }
            _ => ConstEval::Dynamic,
        },
        Shl(left, right) | Shr(left, right) => {
            let left = recurse(*left);
            let right = recurse(*right);
            match (left, right) {
                (_, ConstEval::Value(shift)) if !(0..64).contains(&shift) => {
                    ConstEval::InvalidShift(shift)
                }
                (ConstEval::Value(value), ConstEval::Value(shift)) => {
                    let result = if matches!(expression, Shl(_, _)) {
                        value.checked_shl(shift as u32)
                    } else {
                        value.checked_shr(shift as u32)
                    };
                    result.map(ConstEval::Value).unwrap_or(ConstEval::Overflow)
                }
                (ConstEval::Overflow, _) | (_, ConstEval::Overflow) => ConstEval::Overflow,
                (ConstEval::InvalidShift(shift), _) | (_, ConstEval::InvalidShift(shift)) => {
                    ConstEval::InvalidShift(shift)
                }
                _ => ConstEval::Dynamic,
            }
        }
        Mask(bits) => match recurse(*bits) {
            ConstEval::Value(bits) if bits <= 0 => ConstEval::Value(0),
            ConstEval::Value(bits) if bits >= 64 => ConstEval::Value(-1),
            ConstEval::Value(63) => ConstEval::Value(i64::MAX),
            ConstEval::Value(bits) => ConstEval::Value((1_i64 << bits) - 1),
            other => other,
        },
    }
}

fn eval_binary_values(
    left: ConstEval,
    right: ConstEval,
    operation: fn(i64, i64) -> Option<i64>,
) -> ConstEval {
    match (left, right) {
        (ConstEval::Value(a), ConstEval::Value(b)) => operation(a, b)
            .map(ConstEval::Value)
            .unwrap_or(ConstEval::Overflow),
        (ConstEval::Overflow, _) | (_, ConstEval::Overflow) => ConstEval::Overflow,
        (ConstEval::InvalidShift(shift), _) | (_, ConstEval::InvalidShift(shift)) => {
            ConstEval::InvalidShift(shift)
        }
        _ => ConstEval::Dynamic,
    }
}

fn eval_binary(
    left: ImmExprRef<'_>,
    right: ImmExprRef<'_>,
    operation: fn(i64, i64) -> Option<i64>,
) -> ConstEval {
    eval_binary_values(eval_const(left), eval_const(right), operation)
}

fn visit_imm_operands(expression: ImmExprRef<'_>, visitor: &mut impl FnMut(u8)) {
    use crate::vm::ImmExprRef::*;
    match expression {
        OperandWidth(operand)
        | OperandVectorWidth(operand)
        | ImmOfOperand(operand)
        | SystemRegisterSelectorOfOperand(operand)
        | OperandRegNum(operand)
        | OperandLane(operand)
        | OperandLaneBits(operand)
        | OperandShift(operand)
        | MemScale(operand)
        | MemDisp(operand)
        | MemIndexWidth(operand)
        | OperandRegisterShiftAmount(operand)
        | OperandRegisterExtendAmount(operand)
        | MemSegment(operand) => visitor(operand),
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => {
            visit_imm_operands(*left, visitor);
            visit_imm_operands(*right, visitor);
        }
        Mask(bits) => visit_imm_operands(*bits, visitor),
        Lit(_) | DstWidth | DstWidthX2 | HalfDst | ElemBits | LaneCount | Lane | OuterLane(_)
        | InsnAddr | NextAddr | EntryNarrowBits | StackWidth | AddrWidth | AddressSize
        | EmbeddedRounding | InsnWord | GuestAddrWidth | X86FpuOpcode => {}
    }
}

/// Visit operands whose *value* is consumed by the VM's signed 64-bit
/// immediate-expression domain. Width-only and addressing metadata references
/// deliberately do not participate.
fn visit_imm_value_operands(expression: ImmExprRef<'_>, visitor: &mut impl FnMut(u8)) {
    use crate::vm::ImmExprRef::*;
    match expression {
        ImmOfOperand(operand) => visitor(operand),
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => {
            visit_imm_value_operands(*left, visitor);
            visit_imm_value_operands(*right, visitor);
        }
        Mask(bits) => visit_imm_value_operands(*bits, visitor),
        Lit(_)
        | DstWidth
        | DstWidthX2
        | HalfDst
        | OperandWidth(_)
        | SystemRegisterSelectorOfOperand(_)
        | OperandRegNum(_)
        | ElemBits
        | LaneCount
        | OperandLane(_)
        | OperandLaneBits(_)
        | OperandShift(_)
        | MemScale(_)
        | MemDisp(_)
        | MemIndexWidth(_)
        | Lane
        | OuterLane(_)
        | InsnAddr
        | NextAddr
        | EntryNarrowBits
        | StackWidth
        | AddrWidth
        | AddressSize
        | EmbeddedRounding
        | OperandRegisterShiftAmount(_)
        | OperandRegisterExtendAmount(_)
        | InsnWord
        | GuestAddrWidth
        | X86FpuOpcode
        | MemSegment(_)
        | OperandVectorWidth(_) => {}
    }
}

/// Visit operands consumed as encoded system-register identities. Keeping this
/// separate from ordinary immediates lets concrete verification reject a
/// selector/value category error before the emitter is exposed.
fn visit_system_register_operands(expression: ImmExprRef<'_>, visitor: &mut impl FnMut(u8)) {
    use crate::vm::ImmExprRef::*;
    match expression {
        SystemRegisterSelectorOfOperand(operand) => visitor(operand),
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => {
            visit_system_register_operands(*left, visitor);
            visit_system_register_operands(*right, visitor);
        }
        Mask(bits) => visit_system_register_operands(*bits, visitor),
        Lit(_)
        | DstWidth
        | DstWidthX2
        | HalfDst
        | OperandWidth(_)
        | ImmOfOperand(_)
        | OperandRegNum(_)
        | ElemBits
        | LaneCount
        | OperandLane(_)
        | OperandLaneBits(_)
        | OperandShift(_)
        | MemScale(_)
        | MemDisp(_)
        | MemIndexWidth(_)
        | Lane
        | OuterLane(_)
        | InsnAddr
        | NextAddr
        | EntryNarrowBits
        | StackWidth
        | AddrWidth
        | AddressSize
        | EmbeddedRounding
        | OperandRegisterShiftAmount(_)
        | OperandRegisterExtendAmount(_)
        | InsnWord
        | GuestAddrWidth
        | X86FpuOpcode
        | MemSegment(_)
        | OperandVectorWidth(_) => {}
    }
}

/// Whether `expression` reads the instruction's embedded-rounding selector.
fn mentions_embedded_rounding(expression: ImmExprRef<'_>) -> bool {
    use crate::vm::ImmExprRef::*;
    match expression {
        EmbeddedRounding => true,
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => {
            mentions_embedded_rounding(*left) || mentions_embedded_rounding(*right)
        }
        Mask(bits) => mentions_embedded_rounding(*bits),
        _ => false,
    }
}

/// Whether `expression` contains a leaf satisfying `leaf`.
fn mentions_leaf(expression: ImmExprRef<'_>, leaf: &dyn Fn(ImmExprRef<'_>) -> bool) -> bool {
    use crate::vm::ImmExprRef::*;
    match expression {
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => mentions_leaf(*left, leaf) || mentions_leaf(*right, leaf),
        Mask(bits) => mentions_leaf(*bits, leaf),
        other => leaf(other),
    }
}

/// The depth of the first [`ImmExprRef::OuterLane`] in `expression` that names
/// no loop of an enclosing-lane stack `len` entries deep.
fn first_out_of_scope_outer_lane(expression: ImmExprRef<'_>, len: usize) -> Option<u8> {
    use crate::vm::ImmExprRef::*;
    match expression {
        OuterLane(depth) => crate::vm::outer_lane_index(depth, len)
            .is_none()
            .then_some(depth),
        Add(left, right)
        | Sub(left, right)
        | Mul(left, right)
        | Shl(left, right)
        | Shr(left, right)
        | And(left, right)
        | Xor(left, right)
        | Div(left, right) => first_out_of_scope_outer_lane(*left, len)
            .or_else(|| first_out_of_scope_outer_lane(*right, len)),
        Mask(bits) => first_out_of_scope_outer_lane(*bits, len),
        _ => None,
    }
}

fn visit_pred_operands(pred: BuildPred, visitor: &mut impl FnMut(u8)) {
    match pred {
        BuildPred::OperandIsMemory(operand)
        | BuildPred::OperandIsImmediate(operand)
        | BuildPred::OperandIsSystemRegister(operand)
        | BuildPred::OperandImmZero(operand)
        | BuildPred::OperandIsRegister(operand)
        | BuildPred::OperandHasWriteback(operand)
        | BuildPred::OperandHasLane(operand) => visitor(operand),
        BuildPred::OperandImmBit { op, .. }
        | BuildPred::OperandWidthGe { op, .. }
        | BuildPred::OperandRegisterIs { op, .. }
        | BuildPred::MemoryBaseIs { op, .. }
        | BuildPred::OperandRegisterInRange { op, .. }
        | BuildPred::OperandRegisterShiftIs { op, .. }
        | BuildPred::OperandRegisterExtendIs { op, .. } => visitor(op),
        BuildPred::WritebackOverlapsRegister { register, memory } => {
            visitor(register);
            visitor(memory);
        }
        BuildPred::OperandsSameRegister { left, right } => {
            visitor(left);
            visitor(right);
        }
        BuildPred::ElemBitsEq(_)
        | BuildPred::DstWidthEq(_)
        | BuildPred::DstWidthNe(_)
        | BuildPred::DstWidthGe(_)
        | BuildPred::DstWidthLe(_)
        | BuildPred::OperandCountGe(_)
        | BuildPred::HasPredicate
        | BuildPred::HasRepPrefix
        | BuildPred::HasRepNePrefix
        | BuildPred::IsVector
        | BuildPred::LaneEven
        | BuildPred::HasBroadcast
        | BuildPred::Mvex(_)
        | BuildPred::PredicateIs(_)
        | BuildPred::HasEmbeddedRounding
        | BuildPred::SuppressAllExceptions
        | BuildPred::MaskZeroing
        | BuildPred::HasWriteMask
        | BuildPred::LongMode
        | BuildPred::LegacyMode16
        | BuildPred::EntryCarryIn
        | BuildPred::EntryIsExtend
        | BuildPred::EntryHasNarrow => {}
    }
}

fn visit_target_operands(target: TargetSpecRef<'_>, visitor: &mut impl FnMut(u8)) {
    match target {
        TargetSpecRef::Direct(expression) | TargetSpecRef::DirectMode(expression, _) => {
            visit_imm_operands(expression, visitor)
        }
        TargetSpecRef::Indirect(_) | TargetSpecRef::IndirectMode(_, _) => {}
    }
}

fn visit_effect_operands(effect: EffectSpecRef<'_>, visitor: &mut impl FnMut(u8)) {
    match effect {
        EffectSpecRef::Jump(target) => visit_target_operands(target, visitor),
        EffectSpecRef::Call { target, .. } | EffectSpecRef::CallNextInstruction { target, .. } => {
            visit_target_operands(target, visitor)
        }
        EffectSpecRef::Branch { taken, .. } => visit_target_operands(taken, visitor),
        EffectSpecRef::Switch { cases, default, .. } => {
            for case in cases {
                visit_imm_operands(case.target(), visitor);
            }
            visit_imm_operands(default, visitor);
        }
        EffectSpecRef::Trap {
            payload: TrapPayloadSpec::EncodedOperand { operand, .. },
            ..
        }
        | EffectSpecRef::ConditionalTrap {
            payload: TrapPayloadSpec::EncodedOperand { operand, .. },
            ..
        } => visitor(operand),
        EffectSpecRef::FallThrough
        | EffectSpecRef::Trap { .. }
        | EffectSpecRef::ConditionalTrap { .. }
        | EffectSpecRef::Ret(_)
        | EffectSpecRef::RetMode(_, _)
        | EffectSpecRef::Rep { .. }
        | EffectSpecRef::LoopLatch { .. }
        | EffectSpecRef::Stop(_) => {}
    }
}

fn visit_round_operands(round: RoundSrc, visitor: &mut impl FnMut(u8)) {
    if let RoundSrc::Operand(operand) = round {
        visitor(operand);
    }
}

fn visit_cond_operands(cond: CondSrc, visitor: &mut impl FnMut(u8)) {
    if let CondSrc::Operand(operand) = cond {
        visitor(operand);
    }
}

fn visit_op_operands(op: MicroOpRef<'_>, visitor: &mut impl FnMut(u8)) {
    match op {
        MicroOpRef::OperandGuestBase { op, bytes, w, .. } => {
            visitor(op);
            visit_imm_operands(bytes, visitor);
            visit_imm_operands(w, visitor);
        }
        MicroOpRef::SegmentAddress { data, w, .. } => {
            visit_imm_operands(data, visitor);
            visit_imm_operands(w, visitor);
        }
        MicroOpRef::TrapIfCode { .. }
        | MicroOpRef::Require { .. }
        | MicroOpRef::StoreLinear { .. } => {}
        MicroOpRef::ReadOp { op, w, .. } => {
            visitor(op);
            visit_imm_operands(w, visitor);
        }
        MicroOpRef::WriteOp { op, .. } => visitor(op),
        MicroOpRef::WriteMasked {
            op,
            elem_bits,
            lanes,
            ..
        } => {
            visitor(op);
            visit_imm_operands(elem_bits, visitor);
            visit_imm_operands(lanes, visitor);
        }
        MicroOpRef::ReadRegComputed { offset, w, .. }
        | MicroOpRef::WriteRegComputed { offset, w, .. }
        | MicroOpRef::WriteRegCondComputed { offset, w, .. } => {
            visit_imm_operands(offset, visitor);
            visit_imm_operands(w, visitor);
        }
        MicroOpRef::ReadWriteMask { w, .. }
        | MicroOpRef::WriteWriteMask { w, .. }
        | MicroOpRef::Choice { w, .. }
        | MicroOpRef::ReadReg { w, .. }
        | MicroOpRef::WriteReg { w, .. }
        | MicroOpRef::WriteRegCond { w, .. }
        | MicroOpRef::BinOp { w, .. }
        | MicroOpRef::UnOp { w, .. }
        | MicroOpRef::Zext { w, .. }
        | MicroOpRef::Sext { w, .. }
        | MicroOpRef::Trunc { w, .. }
        | MicroOpRef::Snapshot { w, .. }
        | MicroOpRef::Load { w, .. }
        | MicroOpRef::LoadCond { w, .. }
        | MicroOpRef::LoadTry { w, .. }
        | MicroOpRef::ProbeWrite { w, .. }
        | MicroOpRef::LoadLinear { w, .. }
        | MicroOpRef::LoadContract { w, .. }
        | MicroOpRef::LoadContractCond { w, .. }
        | MicroOpRef::FpBinOp { w, .. }
        | MicroOpRef::FpFma { w, .. }
        | MicroOpRef::FunnelShift { w, .. }
        | MicroOpRef::FpUnary { w, .. }
        | MicroOpRef::FpCompare { w, .. }
        | MicroOpRef::EmitFlags { w, .. }
        | MicroOpRef::BinOpEntry { w, .. }
        | MicroOpRef::UnOpEntry { w, .. }
        | MicroOpRef::ExtendEntry { w, .. }
        | MicroOpRef::EmitFlagsEntry { w, .. }
        | MicroOpRef::Intrinsic { w, .. }
        | MicroOpRef::OpaqueIntrinsic { w, .. } => visit_imm_operands(w, visitor),
        MicroOpRef::AtomicRmw { w, event, .. }
        | MicroOpRef::LoadExcl { w, event, .. }
        | MicroOpRef::StoreExcl { w, event, .. }
        | MicroOpRef::StoreExclCond { w, event, .. }
        | MicroOpRef::AtomicCmpxchg { w, event, .. } => {
            visit_imm_operands(w, visitor);
            visitor(event.memory_operand);
        }
        MicroOpRef::EffAddr { op, .. }
        | MicroOpRef::EffOffset { op, .. }
        | MicroOpRef::MemBase { op, .. }
        | MicroOpRef::MemIndex { op, .. }
        | MicroOpRef::ApplyWriteback { op }
        | MicroOpRef::ApplyWritebackCond { op, .. } => visitor(op),
        MicroOpRef::Const { val, w, .. } => {
            visit_imm_operands(val, visitor);
            visit_imm_operands(w, visitor);
        }
        MicroOpRef::FpFmaEx { w, round, .. }
        | MicroOpRef::FpBinOpEx { w, round, .. }
        | MicroOpRef::FpUnaryEx { w, round, .. } => {
            visit_imm_operands(w, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::FpConvert { from, to, .. } => {
            visit_imm_operands(from, visitor);
            visit_imm_operands(to, visitor);
        }
        MicroOpRef::VecResize {
            from, to, lanes, ..
        } => {
            visit_imm_operands(from, visitor);
            visit_imm_operands(to, visitor);
            visit_imm_operands(lanes, visitor);
        }
        MicroOpRef::VecFpConvertEx {
            from,
            to,
            lanes,
            round,
            ..
        }
        | MicroOpRef::VecFpToIntEx {
            from,
            to,
            lanes,
            round,
            ..
        }
        | MicroOpRef::VecIntToFpEx {
            from,
            to,
            lanes,
            round,
            ..
        } => {
            visit_imm_operands(from, visitor);
            visit_imm_operands(to, visitor);
            visit_imm_operands(lanes, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::VecFpUnaryEx {
            elem_bits,
            lanes,
            round,
            ..
        }
        | MicroOpRef::VecFpFmaEx {
            elem_bits,
            lanes,
            round,
            ..
        } => {
            visit_imm_operands(elem_bits, visitor);
            visit_imm_operands(lanes, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::FpConvertEx {
            from, to, round, ..
        } => {
            visit_imm_operands(from, visitor);
            visit_imm_operands(to, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::FpToIntEx { to, round, .. } => {
            visit_imm_operands(to, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::FpToInt { to, .. } | MicroOpRef::IntToFp { to, .. } => {
            visit_imm_operands(to, visitor)
        }
        MicroOpRef::IntToFpEx { to, round, .. } => {
            visit_imm_operands(to, visitor);
            visit_round_operands(round, visitor);
        }
        MicroOpRef::VExtract {
            lane, elem_bits, ..
        } => {
            visit_imm_operands(lane, visitor);
            visit_imm_operands(elem_bits, visitor);
        }
        MicroOpRef::VInsert { lane, .. } => visit_imm_operands(lane, visitor),
        MicroOpRef::VBroadcast {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecBinOp {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFunnelShift {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecCompare {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecReduce {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecShiftVar {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpBinOp {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpBinOpEx {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpUnary {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecIntToFp {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpToInt {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpCompare {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecFpFma {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecBinOpEntry {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecUnOp {
            elem_bits, lanes, ..
        }
        | MicroOpRef::VecUnOpEntry {
            elem_bits, lanes, ..
        } => {
            visit_imm_operands(elem_bits, visitor);
            visit_imm_operands(lanes, visitor);
        }
        MicroOpRef::Lut { elem_bits, .. } => visit_imm_operands(elem_bits, visitor),
        MicroOpRef::StructuredLoad { list, mem, .. }
        | MicroOpRef::StructuredStore { list, mem, .. } => {
            visitor(list);
            visitor(mem);
        }
        MicroOpRef::VectorTableLookup {
            dst,
            table,
            indices,
            ..
        } => {
            visitor(dst);
            visitor(table);
            visitor(indices);
        }
        MicroOpRef::EvalCond { cond, .. } => visit_cond_operands(cond, visitor),
        MicroOpRef::StaticIf { pred, .. } => visit_pred_operands(pred, visitor),
        MicroOpRef::Unroll { count, .. } => visit_imm_operands(count, visitor),
        MicroOpRef::VLoop { max, .. } => visit_imm_operands(max, visitor),
        MicroOpRef::Return(effect) => visit_effect_operands(effect, visitor),
        MicroOpRef::ReadFlag { .. }
        | MicroOpRef::WriteFlag { .. }
        | MicroOpRef::Cmp { .. }
        | MicroOpRef::Store { .. }
        | MicroOpRef::StoreCond { .. }
        | MicroOpRef::StoreContract { .. }
        | MicroOpRef::StoreContractCond { .. }
        | MicroOpRef::Select { .. }
        | MicroOpRef::Fence { .. }
        | MicroOpRef::ClearReservation { .. }
        | MicroOpRef::Transaction { .. }
        | MicroOpRef::Progress { .. }
        | MicroOpRef::Commit
        | MicroOpRef::VShuffle { .. }
        | MicroOpRef::TrapIf { .. }
        | MicroOpRef::Fault { .. } => {}
    }
}

struct OperandVerifier<'a> {
    insn: &'a dyn InsnView,
    entry: &'a SemEntry,
    limits: &'a ResourceLimits,
    path: Vec<VerifyPathElement>,
    diagnostics: Vec<VerifyDiagnostic>,
    diagnostics_saturated: bool,
    programs: HashSet<usize>,
}

impl<'a> OperandVerifier<'a> {
    fn new(insn: &'a dyn InsnView, entry: &'a SemEntry, limits: &'a ResourceLimits) -> Self {
        Self {
            insn,
            entry,
            limits,
            path: Vec::new(),
            diagnostics: Vec::new(),
            diagnostics_saturated: false,
            programs: HashSet::new(),
        }
    }

    fn finish(self) -> Result<(), VerifyErrors> {
        if self.diagnostics.is_empty() {
            Ok(())
        } else {
            Err(VerifyErrors {
                diagnostics: self.diagnostics,
            })
        }
    }

    fn emit(&mut self, kind: VerifyErrorKind) {
        push_diagnostic(
            &mut self.diagnostics,
            &self.path,
            kind,
            self.limits,
            &mut self.diagnostics_saturated,
        );
    }

    fn operand(&mut self, operand: u8) -> bool {
        if usize::from(operand) < self.insn.operand_count() {
            true
        } else {
            self.emit(VerifyErrorKind::OperandOutOfBounds {
                operand,
                operand_count: self.insn.operand_count(),
            });
            false
        }
    }

    fn vector_table_lookup_operands(&mut self, dst: u8, table: u8, indices: u8) {
        let operand_count = self.insn.operand_count();
        if usize::from(dst) < operand_count {
            match self.insn.operand(usize::from(dst)) {
                OperandView::Register(register) if register.bits == 128 => {}
                OperandView::Register(register) => self.emit(VerifyErrorKind::InvalidWidth {
                    field: "VectorTableLookup.dst",
                    value: i64::from(register.bits),
                }),
                _ => self.emit(VerifyErrorKind::ExpectedWritableOperand { operand: dst }),
            }
        }
        if usize::from(indices) < operand_count {
            match self.insn.operand(usize::from(indices)) {
                OperandView::Register(register) if register.bits == 128 => {}
                OperandView::Register(register) => self.emit(VerifyErrorKind::InvalidWidth {
                    field: "VectorTableLookup.indices",
                    value: i64::from(register.bits),
                }),
                _ => self.emit(VerifyErrorKind::ExpectedReadableOperand { operand: indices }),
            }
        }
        if usize::from(table) < operand_count {
            let registers = match self.insn.operand(usize::from(table)) {
                OperandView::MultiReg(registers) => registers,
                OperandView::Register(register) => {
                    let mut registers = smallvec::SmallVec::new();
                    registers.push(register);
                    registers
                }
                _ => {
                    self.emit(VerifyErrorKind::ExpectedReadableOperand { operand: table });
                    smallvec::SmallVec::new()
                }
            };
            if !(1..=4).contains(&registers.len()) {
                self.emit(VerifyErrorKind::InvalidCount {
                    field: "VectorTableLookup.table_registers",
                    value: i64::try_from(registers.len()).unwrap_or(i64::MAX),
                });
            }
            for register in registers {
                if register.bits != 128 {
                    self.emit(VerifyErrorKind::InvalidWidth {
                        field: "VectorTableLookup.table_register",
                        value: i64::from(register.bits),
                    });
                }
            }
        }
        match self.insn.vector_shape() {
            Some((8, 8 | 16)) => {}
            Some((element_bits, lanes)) => {
                if element_bits != 8 {
                    self.emit(VerifyErrorKind::InvalidWidth {
                        field: "VectorTableLookup.element_bits",
                        value: i64::from(element_bits),
                    });
                }
                if !matches!(lanes, 8 | 16) {
                    self.emit(VerifyErrorKind::InvalidCount {
                        field: "VectorTableLookup.lanes",
                        value: i64::from(lanes),
                    });
                }
            }
            None => self.emit(VerifyErrorKind::InvalidWidth {
                field: "VectorTableLookup.element_bits",
                value: 0,
            }),
        }
    }

    fn verify_program(&mut self, program: &SemProgramRef<'_>, lane: i64) {
        let identity = program as *const SemProgramRef<'_> as usize;
        if !self.programs.insert(identity) {
            return;
        }
        self.verify_ops(program.ops, lane);
        self.programs.remove(&identity);
    }

    fn verify_ops(&mut self, ops: &[MicroOpRef<'_>], lane: i64) {
        for (index, op) in ops.iter().copied().enumerate() {
            self.path.push(VerifyPathElement::Op(index));
            visit_op_operands(op, &mut |operand| {
                self.operand(operand);
            });

            match op {
                MicroOpRef::ReadOp { op, .. } if usize::from(op) < self.insn.operand_count() => {
                    if matches!(
                        self.insn.operand(usize::from(op)),
                        OperandView::SystemRegister(_)
                    ) {
                        self.emit(VerifyErrorKind::ExpectedReadableOperand { operand: op });
                    }
                }
                MicroOpRef::WriteOp { op, .. } | MicroOpRef::WriteMasked { op, .. }
                    if usize::from(op) < self.insn.operand_count() =>
                {
                    if !matches!(
                        self.insn.operand(usize::from(op)),
                        OperandView::Register(_) | OperandView::Memory(_)
                    ) {
                        self.emit(VerifyErrorKind::ExpectedWritableOperand { operand: op });
                    }
                }
                MicroOpRef::EffAddr { op, .. } | MicroOpRef::EffOffset { op, .. }
                    if usize::from(op) < self.insn.operand_count() =>
                {
                    if !matches!(
                        self.insn.operand(usize::from(op)),
                        OperandView::Register(_) | OperandView::Memory(_)
                    ) {
                        self.emit(VerifyErrorKind::ExpectedAddressOperand { operand: op });
                    }
                }
                MicroOpRef::MemBase { op, .. }
                | MicroOpRef::MemIndex { op, .. }
                | MicroOpRef::OperandGuestBase { op, .. }
                    if usize::from(op) < self.insn.operand_count() =>
                {
                    if !matches!(self.insn.operand(usize::from(op)), OperandView::Memory(_)) {
                        self.emit(VerifyErrorKind::ExpectedMemoryOperand { operand: op });
                    }
                }
                MicroOpRef::ApplyWriteback { op } | MicroOpRef::ApplyWritebackCond { op, .. }
                    if usize::from(op) < self.insn.operand_count() =>
                {
                    match self.insn.operand(usize::from(op)) {
                        OperandView::Memory(memory) => {
                            if !matches!(memory.writeback, crate::Writeback::None)
                                && memory.base.is_none()
                            {
                                self.emit(VerifyErrorKind::WritebackRequiresBase { operand: op });
                            }
                        }
                        _ => self.emit(VerifyErrorKind::ExpectedMemoryOperand { operand: op }),
                    }
                }
                MicroOpRef::AtomicRmw { event, .. }
                | MicroOpRef::LoadExcl { event, .. }
                | MicroOpRef::StoreExcl { event, .. }
                | MicroOpRef::StoreExclCond { event, .. }
                | MicroOpRef::AtomicCmpxchg { event, .. }
                    if usize::from(event.memory_operand) < self.insn.operand_count() =>
                {
                    if !matches!(
                        self.insn.operand(usize::from(event.memory_operand)),
                        OperandView::Memory(_)
                    ) {
                        self.emit(VerifyErrorKind::ExpectedMemoryOperand {
                            operand: event.memory_operand,
                        });
                    }
                }
                MicroOpRef::VectorTableLookup {
                    dst,
                    table,
                    indices,
                    ..
                } => self.vector_table_lookup_operands(dst, table, indices),
                MicroOpRef::StaticIf { pred, then, els } => match self.eval_pred(pred, lane) {
                    Some(true) => {
                        self.path.push(VerifyPathElement::Then);
                        self.verify_ops(then, lane);
                        self.path.pop();
                    }
                    Some(false) => {
                        self.path.push(VerifyPathElement::Else);
                        self.verify_ops(els, lane);
                        self.path.pop();
                    }
                    None => {
                        self.path.push(VerifyPathElement::Then);
                        self.verify_ops(then, lane);
                        self.path.pop();
                        self.path.push(VerifyPathElement::Else);
                        self.verify_ops(els, lane);
                        self.path.pop();
                    }
                },
                MicroOpRef::Unroll { count, body } => {
                    let count = eval_const(count);
                    if count != ConstEval::Value(0) {
                        self.path.push(VerifyPathElement::UnrollBody);
                        self.verify_ops(body, 0);
                        if !matches!(count, ConstEval::Value(1)) {
                            self.verify_ops(body, 1);
                        }
                        self.path.pop();
                    }
                }
                MicroOpRef::VLoop { max, body, .. } => {
                    let count = eval_const(max);
                    if count != ConstEval::Value(0) {
                        self.path.push(VerifyPathElement::VLoopBody);
                        self.verify_ops(body, 0);
                        if !matches!(count, ConstEval::Value(1)) {
                            self.verify_ops(body, 1);
                        }
                        self.path.pop();
                    }
                }
                MicroOpRef::Return(EffectSpecRef::Rep { body, latch, .. }) => {
                    self.path.push(VerifyPathElement::RepBody);
                    self.verify_program(body, 0);
                    self.path.pop();
                    self.path.push(VerifyPathElement::RepLatch);
                    self.verify_program(latch, 0);
                    self.path.pop();
                }
                MicroOpRef::Return(_) => {
                    self.path.pop();
                    break;
                }
                _ => {}
            }
            self.path.pop();
        }
    }

    fn eval_pred(&self, pred: BuildPred, lane: i64) -> Option<bool> {
        eval_pred_for(self.insn, self.entry, pred, Some(lane))
    }
}

fn eval_pred_for(
    insn: &dyn InsnView,
    entry: &SemEntry,
    pred: BuildPred,
    lane: Option<i64>,
) -> Option<bool> {
    let operand = |index: u8| {
        (usize::from(index) < insn.operand_count()).then(|| insn.operand(usize::from(index)))
    };
    let operand_bits = |index: u8| operand(index).map(operand_view_bits);

    Some(match pred {
        BuildPred::EntryCarryIn => entry.carry_in,
        BuildPred::EntryIsExtend => matches!(entry.op, OpKind::Sext | OpKind::Zext),
        BuildPred::EntryHasNarrow => entry.narrow_bits != 0,
        BuildPred::OperandRegisterShiftIs { op, kind } => {
            operand(op)?;
            insn.operand_register_shift(usize::from(op))
                .is_some_and(|shift| shift.kind == kind)
        }
        BuildPred::OperandRegisterExtendIs { op, kind } => {
            operand(op)?;
            insn.operand_register_extension(usize::from(op))
                .is_some_and(|extend| extend.kind == kind)
        }
        BuildPred::DstWidthEq(bits) => insn.operand_width() == bits,
        BuildPred::ElemBitsEq(bits) => {
            insn.vector_shape()
                .map(|(bits, _)| bits)
                .unwrap_or_else(|| insn.operand_width())
                == bits
        }
        BuildPred::DstWidthNe(bits) => insn.operand_width() != bits,
        BuildPred::DstWidthGe(bits) => insn.operand_width() >= bits,
        BuildPred::DstWidthLe(bits) => insn.operand_width() <= bits,
        BuildPred::OperandIsMemory(index) => matches!(operand(index)?, OperandView::Memory(_)),
        BuildPred::OperandIsImmediate(index) => {
            matches!(operand(index)?, OperandView::Immediate(_))
        }
        BuildPred::OperandIsSystemRegister(index) => {
            matches!(operand(index)?, OperandView::SystemRegister(_))
        }
        BuildPred::OperandImmZero(index) => {
            matches!(operand(index)?, OperandView::Immediate(immediate) if immediate.is_zero())
        }
        BuildPred::OperandImmBit { op, bit } => {
            matches!(
                operand(op)?,
                OperandView::Immediate(immediate) if immediate.bit(bit).unwrap_or(false)
            )
        }
        BuildPred::OperandIsRegister(index) => {
            matches!(operand(index)?, OperandView::Register(_))
        }
        BuildPred::OperandRegisterIs { op, id } => {
            matches!(operand(op)?, OperandView::Register(register) if register.id == id)
        }
        BuildPred::MemoryBaseIs { op, id } => {
            matches!(operand(op)?, OperandView::Memory(memory)
                if memory.base.is_some_and(|base| base.id == id))
        }
        BuildPred::OperandRegisterInRange { op, first, count } => {
            crate::operand::register_in_range(operand(op)?, first, count)
        }
        BuildPred::WritebackOverlapsRegister { register, memory } => {
            crate::operand::writeback_overlaps_register(operand(register)?, operand(memory)?)
        }
        BuildPred::OperandHasWriteback(op) => {
            matches!(operand(op)?, OperandView::Memory(memory) if memory.writeback != crate::Writeback::None)
        }
        BuildPred::OperandsSameRegister { left, right } => {
            crate::operand::operands_same_register(operand(left)?, operand(right)?)
        }
        BuildPred::OperandWidthGe { op, n } => operand_bits(op)? >= n,
        BuildPred::OperandCountGe(count) => insn.operand_count() >= usize::from(count),
        BuildPred::HasPredicate => insn.predicate().is_some(),
        BuildPred::HasRepPrefix => insn.rep_prefix().is_some(),
        BuildPred::HasRepNePrefix => matches!(insn.rep_prefix(), Some(RepPrefix::RepNe)),
        BuildPred::IsVector => insn.vector_shape().is_some(),
        BuildPred::LaneEven => lane? % 2 == 0,
        BuildPred::OperandHasLane(index) => {
            if usize::from(index) >= insn.operand_count() {
                return None;
            }
            insn.operand_lane(usize::from(index)).is_some()
        }
        BuildPred::HasBroadcast => insn.is_broadcast(),
        BuildPred::HasEmbeddedRounding => insn.embedded_rounding().is_some(),
        BuildPred::SuppressAllExceptions => crate::vm::suppresses_all_exceptions(insn),
        BuildPred::Mvex(pred) => pred.holds(insn),
        BuildPred::MaskZeroing => insn.write_mask().is_some_and(|mask| mask.zeroing),
        BuildPred::HasWriteMask => insn.write_mask().is_some(),
        // A view that carries no mode leaves this unresolved, so both arms are
        // verified rather than one being admitted on an assumed mode.
        BuildPred::LongMode => insn.mode_addr_bits()? == 64,
        BuildPred::LegacyMode16 => insn.mode_addr_bits()? == 16,
        BuildPred::PredicateIs(cond) => insn.predicate() == Some(cond),
    })
}

fn operand_view_bits(operand: OperandView) -> u16 {
    match operand {
        OperandView::Register(register) => register.bits,
        OperandView::Immediate(immediate) => immediate.bits(),
        OperandView::SystemRegister(selector) => selector.encoding_bits(),
        OperandView::Memory(memory) => memory.size_bits,
        OperandView::Condition(_) => 1,
        OperandView::MultiReg(registers) => registers.first().map_or(0, |register| register.bits),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choice::{ChoiceDomain, ChoiceKind, ChoiceScope, ChoiceTemplate};
    use crate::cond::Cond;
    use crate::decoder::FlowClass;
    use crate::dispatch::SemEntry;
    use crate::emitter::{IrEmitter, ProgressModel, TransactionModel};
    use crate::vm::MicroOpRef::*;
    use crate::vm::{AtomicEventSpec, BuildPred, ImmExpr, MemoryOrderingSource, MicroOp};

    static FALLTHROUGH: &[MicroOp] = &[Return(EffectSpecRef::FallThrough)];

    #[test]
    fn sixty_three_bit_immediate_mask_is_host_overflow_free() {
        assert_eq!(
            eval_const(ImmExprRef::Mask(&ImmExprRef::Lit(63))),
            ConstEval::Value(i64::MAX)
        );
    }

    #[test]
    fn infers_capacity_and_accepts_definite_straight_line_program() {
        static PROGRAM: SemProgram = SemProgram::new(
            4,
            &[
                Const {
                    dst: 2,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                WriteOp { op: 0, src: 2 },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let report = PROGRAM.verify().expect("valid program");
        assert_eq!(report.required_slots, 3);
        assert_eq!(report.referenced_operands, 1);
        assert!(report.always_returns);
    }

    #[test]
    fn atomic_event_memory_operand_counts_toward_declared_arity() {
        const ACCESS: crate::AtomicAccess = crate::AtomicAccess {
            unit: crate::AtomicUnit::Access,
            scope: crate::AtomicScope::System,
            domain: crate::AtomicDomain::FullSystem,
            group: None,
            interleaving: crate::AtomicInterleaving::EventIndivisible,
        };
        const EVENT: AtomicEventSpec = AtomicEventSpec::new(
            2,
            MemoryOrderingSource::Explicit(crate::MemoryOrdering::SequentiallyConsistent),
            ACCESS,
            crate::ReservationAction::None,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x4000),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                AtomicRmw {
                    dst: 2,
                    op: crate::AtomicOp::Add,
                    addr: 0,
                    val: 1,
                    w: ImmExpr::Lit(64),
                    event: EVENT,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );

        let report = PROGRAM
            .verify()
            .expect("atomic program is structurally valid");
        assert_eq!(report.referenced_operands, 3);
    }

    #[test]
    fn compare_exchange_rejects_not_applicable_failure_ordering() {
        const ACCESS: crate::AtomicAccess = crate::AtomicAccess {
            unit: crate::AtomicUnit::Access,
            scope: crate::AtomicScope::System,
            domain: crate::AtomicDomain::FullSystem,
            group: None,
            interleaving: crate::AtomicInterleaving::EventIndivisible,
        };
        const EVENT: AtomicEventSpec = AtomicEventSpec::new(
            0,
            MemoryOrderingSource::Explicit(crate::MemoryOrdering::SequentiallyConsistent),
            ACCESS,
            crate::ReservationAction::None,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            5,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x4000),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 2,
                    val: ImmExpr::Lit(2),
                    w: ImmExpr::Lit(64),
                },
                AtomicCmpxchg {
                    old: 3,
                    ok: 4,
                    addr: 0,
                    expected: 1,
                    desired: 2,
                    w: ImmExpr::Lit(64),
                    event: EVENT,
                    failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                        CompareExchangeFailureOrdering::NotApplicable,
                    ),
                    writeback_on_failure: false,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );

        let errors = PROGRAM
            .verify()
            .expect_err("compare-exchange failure ordering is mandatory");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::InvalidCompareExchangeFailureOrdering {
                failure: CompareExchangeFailureOrdering::NotApplicable
            }
        )));
    }

    #[test]
    fn variable_vector_shift_rejects_sub_byte_element_counts() {
        static PROGRAM: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(8),
                    w: ImmExpr::Lit(4),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(15),
                    w: ImmExpr::Lit(4),
                },
                VecShiftVar {
                    dst: 2,
                    a: 0,
                    count: 1,
                    signed: true,
                    elem_bits: ImmExpr::Lit(4),
                    lanes: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );

        let errors = PROGRAM
            .verify()
            .expect_err("variable shift counts require byte-sized lanes");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::InvalidWidth {
                field: "VecShiftVar.elem_bits",
                value: 4
            }
        )));
    }

    #[test]
    fn reports_slot_bounds_and_read_before_definition_at_the_exact_op() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                WriteOp { op: 0, src: 1 },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let errors = PROGRAM.verify().expect_err("program must fail");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::SlotOutOfBounds {
                slot: 1,
                access: SlotAccess::Read,
                ..
            }
        )));
        assert!(errors
            .contains(|kind| matches!(kind, VerifyErrorKind::ReadBeforeDefinition { slot: 1 })));
        assert!(errors
            .diagnostics()
            .iter()
            .all(|diagnostic| diagnostic.path == MicroOpPath(vec![VerifyPathElement::Op(0)])));
    }

    #[test]
    fn static_if_joins_only_definitions_available_on_both_fallthrough_paths() {
        static THEN: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                StaticIf {
                    pred: BuildPred::DstWidthEq(64),
                    then: THEN,
                    els: &[],
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
            ],
        );
        let errors = PROGRAM.verify().expect_err("definition is conditional");
        assert!(errors
            .contains(|kind| matches!(kind, VerifyErrorKind::ReadBeforeDefinition { slot: 0 })));
    }

    #[test]
    fn terminal_branch_does_not_poison_the_surviving_join_path() {
        static ELSE: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                StaticIf {
                    pred: BuildPred::DstWidthEq(64),
                    then: FALLTHROUGH,
                    els: ELSE,
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        PROGRAM
            .verify()
            .expect("only the else arm reaches the read");
    }

    #[test]
    fn correlated_static_predicates_preserve_guarded_definitions() {
        static CAPTURE: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static USE: &[MicroOp] = &[
            WriteFlag {
                flag: crate::Flag::Zero,
                src: 0,
            },
            Return(EffectSpecRef::FallThrough),
        ];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                StaticIf {
                    pred: BuildPred::OperandIsImmediate(0),
                    then: &[],
                    els: CAPTURE,
                },
                StaticIf {
                    pred: BuildPred::OperandIsImmediate(0),
                    then: FALLTHROUGH,
                    els: USE,
                },
            ],
        );
        PROGRAM
            .verify()
            .expect("the captured slot dominates the matching second arm");
    }

    #[test]
    fn correlated_static_predicates_preserve_guarded_widths() {
        static NARROW: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(8),
        }];
        static WIDE: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(16),
        }];
        static USE_NARROW: &[MicroOp] = &[
            Const {
                dst: 1,
                val: ImmExpr::Lit(2),
                w: ImmExpr::Lit(8),
            },
            BinOp {
                dst: 2,
                op: crate::BinOp::Add,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(8),
            },
        ];
        static USE_WIDE: &[MicroOp] = &[
            Const {
                dst: 1,
                val: ImmExpr::Lit(2),
                w: ImmExpr::Lit(16),
            },
            BinOp {
                dst: 2,
                op: crate::BinOp::Add,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(16),
            },
        ];
        static PROGRAM: SemProgram = SemProgram::new(
            3,
            &[
                StaticIf {
                    pred: BuildPred::OperandIsImmediate(0),
                    then: NARROW,
                    els: WIDE,
                },
                StaticIf {
                    pred: BuildPred::OperandIsImmediate(0),
                    then: USE_NARROW,
                    els: USE_WIDE,
                },
            ],
        );

        PROGRAM
            .verify()
            .expect("correlated arms recover the width established by the same guard");
    }

    #[test]
    fn unroll_definitions_do_not_escape_a_possibly_zero_iteration_loop() {
        static BODY: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Unroll {
                    count: ImmExpr::LaneCount,
                    body: BODY,
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
            ],
        );
        let errors = PROGRAM.verify().expect_err("loop may run zero times");
        assert!(errors
            .contains(|kind| matches!(kind, VerifyErrorKind::ReadBeforeDefinition { slot: 0 })));
    }

    #[test]
    fn validates_multi_output_arity_and_obvious_widths() {
        static DSTS: &[Slot] = &[0, 0];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Intrinsic {
                    dsts: DSTS,
                    name: "",
                    args: &[],
                    w: ImmExpr::Lit(0),
                    clobbers: &[],
                    volatile: false,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let errors = PROGRAM.verify().expect_err("invalid outputs and width");
        assert!(errors
            .contains(|kind| matches!(kind, VerifyErrorKind::DuplicateOutputSlot { slot: 0 })));
        assert!(errors.contains(|kind| matches!(kind, VerifyErrorKind::EmptyIntrinsicName)));
        assert!(
            errors.contains(|kind| matches!(kind, VerifyErrorKind::InvalidWidth { value: 0, .. }))
        );
    }

    #[test]
    fn rejects_invalid_choice_scope_before_materialization() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(8),
                    request: ChoiceTemplate::new(
                        ChoiceKind::ImplementationDefined,
                        ChoiceScope::MachineProfile,
                        None,
                        ChoiceDomain::Any,
                    ),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let errors = PROGRAM.verify().expect_err("correlated scope needs a key");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::InvalidChoice {
                error: ChoiceValidationError::MissingCorrelationKey
            }
        )));
    }

    #[test]
    fn enforces_transaction_progress_preamble_and_pairing() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(64),
                },
                WriteReg {
                    reg: RegRef::StackPointer,
                    src: 0,
                    w: ImmExpr::Lit(64),
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
                Transaction {
                    model: TransactionModel::Progressive,
                },
            ],
        );
        let errors = PROGRAM.verify().expect_err("late and reversed metadata");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::MetadataAfterObservableEffect { .. }
        )));
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::CanonicalPrefixRequiresProgressiveTransaction
        )));
        assert!(errors
            .contains(|kind| matches!(kind, VerifyErrorKind::TransactionModelAfterProgressModel)));
    }

    #[test]
    fn accepts_a_progressive_canonical_checkpoint_before_exceptional_exits() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Transaction {
                    model: TransactionModel::Progressive,
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Commit,
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("test.checkpoint.trap"),
                },
                Fault {
                    kind: crate::FaultKind::software("test.checkpoint.fault"),
                },
            ],
        );

        let report = PROGRAM
            .verify()
            .expect("checkpoint and both exceptional visibility points are coherent");
        assert!(report.always_returns);
        assert!(report.requires_guarded_faults);
    }

    #[test]
    fn permits_memory_subset_transactions_without_weakening_canonical_prefix_rules() {
        static SUBSET: SemProgram = SemProgram::new(
            1,
            &[
                Transaction {
                    model: TransactionModel::PermittedMemorySubset,
                },
                Progress {
                    model: ProgressModel::Exact,
                },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Fault {
                    kind: crate::FaultKind::software("test.permitted-subset.fault"),
                },
            ],
        );
        static INVALID_CANONICAL_SUBSET: SemProgram = SemProgram::new(
            0,
            &[
                Transaction {
                    model: TransactionModel::PermittedMemorySubset,
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
            ],
        );

        SUBSET
            .verify()
            .expect("permitted memory subset with exact progress is legal");
        let errors = INVALID_CANONICAL_SUBSET
            .verify()
            .expect_err("canonical prefix remains exclusive to progressive transactions");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::CanonicalPrefixRequiresProgressiveTransaction
        )));
    }

    #[test]
    fn empty_duplicate_and_consecutive_checkpoint_metadata_is_rejected_before_emission() {
        static EMPTY_COMMIT: SemProgram = SemProgram::new(0, &[Commit]);
        static CONSECUTIVE_COMMITS: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Commit,
                Commit,
            ],
        );
        static DUPLICATE_MODELS: SemProgram = SemProgram::new(
            0,
            &[
                Transaction {
                    model: TransactionModel::Restartable,
                },
                Transaction {
                    model: TransactionModel::Progressive,
                },
                Progress {
                    model: ProgressModel::Exact,
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
            ],
        );

        for (name, program) in [
            ("empty checkpoint", &EMPTY_COMMIT),
            ("consecutive checkpoint", &CONSECUTIVE_COMMITS),
        ] {
            assert_rejected_without_emission(name, program, |kind| {
                matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects)
            });
        }
        assert_rejected_without_emission(
            "duplicate transaction metadata",
            &DUPLICATE_MODELS,
            |kind| {
                matches!(kind, VerifyErrorKind::DuplicateTransactionModel)
                    || matches!(kind, VerifyErrorKind::DuplicateProgressModel)
            },
        );
    }

    #[test]
    fn static_path_joins_track_checkpoint_preconditions_and_terminal_faults() {
        static WRITE: &[MicroOp] = &[WriteFlag {
            flag: crate::Flag::Zero,
            src: 0,
        }];
        static CONDITIONAL_EFFECT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                StaticIf {
                    pred: BuildPred::OperandCountGe(1),
                    then: WRITE,
                    els: &[],
                },
                Commit,
            ],
        );
        static BOTH_EFFECT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                StaticIf {
                    pred: BuildPred::OperandCountGe(1),
                    then: WRITE,
                    els: WRITE,
                },
                Commit,
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static FAULT: &[MicroOp] = &[Fault {
            kind: crate::FaultKind::software("test.checkpoint.path"),
        }];
        static COMMIT: &[MicroOp] = &[Commit];
        static TERMINAL_ARM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                StaticIf {
                    pred: BuildPred::OperandCountGe(1),
                    then: FAULT,
                    els: COMMIT,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );

        assert_rejected_without_emission(
            "commit after a conditionally absent effect",
            &CONDITIONAL_EFFECT,
            |kind| matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects),
        );
        BOTH_EFFECT
            .verify()
            .expect("both continuing arms establish a checkpointable effect");
        TERMINAL_ARM.verify().expect(
            "the faulting arm ends at its own visibility point and does not poison the survivor",
        );
    }

    #[test]
    fn continuing_static_paths_must_join_with_identical_transaction_metadata() {
        static PROGRESSIVE: &[MicroOp] = &[Transaction {
            model: TransactionModel::Progressive,
        }];
        static RESTARTABLE: &[MicroOp] = &[Transaction {
            model: TransactionModel::Restartable,
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[
                StaticIf {
                    pred: BuildPred::OperandCountGe(1),
                    then: PROGRESSIVE,
                    els: RESTARTABLE,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );

        let errors = PROGRAM
            .verify()
            .expect_err("both continuing forms need one coherent metadata state");
        assert!(errors
            .contains(|kind| { matches!(kind, VerifyErrorKind::DivergentTransactionMetadata) }));
    }

    #[test]
    fn traps_do_not_manufacture_checkpointable_state() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("test.checkpoint.false-trap"),
                },
                Commit,
            ],
        );
        static LATE_METADATA: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("test.checkpoint.metadata-after-trap"),
                },
                Transaction {
                    model: TransactionModel::Restartable,
                },
            ],
        );

        assert_rejected_without_emission("checkpoint after a bare trap route", &PROGRAM, |kind| {
            matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects)
        });
        assert_rejected_without_emission(
            "transaction metadata after a guarded exceptional route",
            &LATE_METADATA,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::MetadataAfterObservableEffect {
                        metadata: "transaction"
                    }
                )
            },
        );
    }

    #[test]
    fn loop_checkpoints_are_ordered_per_repetition_and_metadata_stays_outside() {
        static COMMIT_ONLY: &[MicroOp] = &[Commit];
        static EFFECT_AND_COMMIT: &[MicroOp] = &[
            WriteFlag {
                flag: crate::Flag::Zero,
                src: 0,
            },
            Commit,
        ];
        static TWO_EMPTYING_ITERATIONS: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Unroll {
                    count: ImmExpr::Lit(2),
                    body: COMMIT_ONLY,
                },
            ],
        );
        static DYNAMIC_EMPTYING_LOOP: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Unroll {
                    count: ImmExpr::DstWidth,
                    body: COMMIT_ONLY,
                },
            ],
        );
        static VALID_LOOP: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Unroll {
                    count: ImmExpr::Lit(2),
                    body: EFFECT_AND_COMMIT,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static METADATA_BODY: &[MicroOp] = &[Transaction {
            model: TransactionModel::Restartable,
        }];
        static METADATA_IN_LOOP: SemProgram = SemProgram::new(
            0,
            &[Unroll {
                count: ImmExpr::Lit(1),
                body: METADATA_BODY,
            }],
        );

        assert_rejected_without_emission(
            "second loop checkpoint without a new effect",
            &TWO_EMPTYING_ITERATIONS,
            |kind| matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects),
        );
        let errors = DYNAMIC_EMPTYING_LOOP
            .verify()
            .expect_err("dynamic loops must also be safe for a second iteration");
        assert!(errors
            .contains(|kind| { matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects) }));
        VALID_LOOP
            .verify()
            .expect("each iteration contributes an effect before its checkpoint");
        assert_rejected_without_emission(
            "transaction metadata inside a loop",
            &METADATA_IN_LOOP,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::MetadataInsideLoop {
                        metadata: "transaction"
                    }
                )
            },
        );
    }

    #[test]
    fn vloop_and_rep_nesting_preserve_checkpoint_region_boundaries() {
        static COMMIT_ONLY: &[MicroOp] = &[Commit];
        static BAD_VLOOP: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(2),
                    w: ImmExpr::Lit(8),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 1,
                },
                VLoop {
                    count: 0,
                    count_bits: 8,
                    max: ImmExpr::Lit(2),
                    active: 2,
                    body: COMMIT_ONLY,
                },
            ],
        );
        static BAD_REP_BODY: SemProgram = SemProgram::new(0, &[Commit]);
        static EMPTY_LATCH: SemProgram = SemProgram::new(0, &[]);
        static BAD_REP: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &BAD_REP_BODY,
                    latch: &EMPTY_LATCH,
                }),
            ],
        );
        static VALID_REP_BODY: SemProgram = SemProgram::new(
            1,
            &[
                Transaction {
                    model: TransactionModel::Progressive,
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Commit,
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static VALID_REP: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &VALID_REP_BODY,
                    latch: &EMPTY_LATCH,
                }),
            ],
        );

        assert_rejected_without_emission("VLoop repetition checkpoint", &BAD_VLOOP, |kind| {
            matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects)
        });
        assert_rejected_without_emission("REP body inherited checkpoint state", &BAD_REP, |kind| {
            matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects)
        });
        VALID_REP.verify().expect(
            "a referenced REP program owns an independent metadata preamble and checkpoint state",
        );
    }

    #[test]
    fn rejects_unreachable_ops_and_incoherent_delay_metadata() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Branch {
                    cond: 0,
                    taken: TargetSpecRef::Direct(ImmExpr::Lit(0x1000)),
                    delay_slots: 0,
                    annul: crate::AnnulRule::AnnulIfNotTaken,
                }),
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let errors = PROGRAM.verify().expect_err("invalid control structure");
        assert!(errors.contains(|kind| matches!(kind, VerifyErrorKind::AnnulWithoutDelaySlot)));
        assert!(errors.contains(|kind| matches!(kind, VerifyErrorKind::UnreachableMicroOp)));
    }

    #[test]
    fn instruction_bound_check_respects_optional_operand_static_if() {
        static THEN: &[MicroOp] = &[ReadOp {
            dst: 0,
            op: 0,
            w: ImmExpr::Lit(16),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                StaticIf {
                    pred: BuildPred::OperandCountGe(1),
                    then: THEN,
                    els: &[],
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        PROGRAM
            .verify_for_insn(&insn, &SemEntry::nop("TEST"))
            .expect("unselected optional operand is valid");

        static BAD: SemProgram = SemProgram::new(
            1,
            &[ReadOp {
                dst: 0,
                op: 0,
                w: ImmExpr::Lit(16),
            }],
        );
        let errors = BAD
            .verify_for_insn(&insn, &SemEntry::nop("TEST"))
            .expect_err("selected operand is out of range");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::OperandOutOfBounds {
                operand: 0,
                operand_count: 0
            }
        )));
    }

    #[test]
    fn rejects_authored_ops_before_walking_an_oversized_body() {
        static BODY: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Unroll {
                    count: ImmExpr::Lit(1),
                    body: BODY,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let mut limits = ResourceLimits::STANDARD;
        limits.program_ops = 2;
        let errors = verify_program_with_limits(&PROGRAM, &limits)
            .expect_err("the reachable authored program contains three ops");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ProgramOps,
                limit: 2,
                actual: 3,
            })
        )));
    }

    #[test]
    fn rejects_nesting_and_slot_capacity_before_flow_state_allocation() {
        static NESTED: &[MicroOp] = &[Return(EffectSpecRef::FallThrough)];
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[StaticIf {
                pred: BuildPred::DstWidthEq(64),
                then: NESTED,
                els: &[],
            }],
        );

        let mut slot_limits = ResourceLimits::STANDARD;
        slot_limits.value_slots = 1;
        let errors = verify_program_with_limits(&PROGRAM, &slot_limits)
            .expect_err("slot state must not be allocated beyond its budget");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ValueSlots,
                limit: 1,
                actual: 2,
            })
        )));

        let mut depth_limits = ResourceLimits::STANDARD;
        depth_limits.nesting_depth = 1;
        let errors = verify_program_with_limits(&PROGRAM, &depth_limits)
            .expect_err("the nested arm is at structural level two");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::NestingDepth,
                limit: 1,
                actual: 2,
            })
        )));
    }

    #[test]
    fn expansion_cost_uses_checked_loop_multiplication() {
        static BODY: &[MicroOp] = &[
            Const {
                dst: 0,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(1),
            },
            WriteFlag {
                flag: crate::Flag::Zero,
                src: 0,
            },
            WriteFlag {
                flag: crate::Flag::Carry,
                src: 0,
            },
        ];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[Unroll {
                count: ImmExpr::Lit(i64::MAX),
                body: BODY,
            }],
        );
        let mut limits = ResourceLimits::STANDARD;
        limits.expansion_ops = u64::MAX;
        let errors = verify_program_with_limits(&PROGRAM, &limits)
            .expect_err("three times i64::MAX overflows the expansion accumulator");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ExpansionOps,
                actual: u64::MAX,
                ..
            })
        )));
    }

    #[test]
    fn concrete_dynamic_loop_cost_and_operand_count_are_bounded() {
        static BODY: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[Unroll {
                count: ImmExpr::LaneCount,
                body: BODY,
            }],
        );
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: Some((8, 64)),
        };
        let mut limits = ResourceLimits::STANDARD;
        limits.expansion_ops = 32;
        let errors =
            verify_program_for_insn_with_limits(&PROGRAM, &insn, &SemEntry::nop("TEST"), &limits)
                .expect_err("the concrete 64-lane expansion exceeds the budget");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ExpansionOps,
                limit: 32,
                actual: 64,
            })
        )));

        let oversized = DummyInsn {
            operand_count: 2,
            vector_shape: None,
        };
        limits.expansion_ops = ResourceLimits::STANDARD.expansion_ops;
        limits.instruction_operands = 1;
        let errors = verify_program_for_insn_with_limits(
            &PROGRAM,
            &oversized,
            &SemEntry::nop("TEST"),
            &limits,
        )
        .expect_err("operand count is checked before operand access");
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::InstructionOperands,
                limit: 1,
                actual: 2,
            })
        )));
    }

    #[test]
    fn diagnostics_are_capped_with_a_typed_truncation_sentinel() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                WriteOp { op: 0, src: 1 },
                Return(EffectSpecRef::FallThrough),
                WriteOp { op: 1, src: 2 },
            ],
        );
        let mut limits = ResourceLimits::STANDARD;
        limits.diagnostics = 2;
        let errors = verify_program_with_limits(&PROGRAM, &limits)
            .expect_err("the malformed program has more than two findings");
        assert_eq!(errors.diagnostics().len(), 2);
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::LimitExceeded(LimitExceeded {
                resource: ResourceKind::Diagnostics,
                limit: 2,
                actual: 3,
            })
        )));
    }

    #[test]
    fn reports_admitted_authored_expansion_and_depth_costs() {
        static BODY: &[MicroOp] = &[Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Unroll {
                    count: ImmExpr::Lit(3),
                    body: BODY,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let report = verify_program(&PROGRAM).expect("program is within standard limits");
        assert_eq!(report.authored_ops, 3);
        assert_eq!(report.expansion_ops, 5);
        assert_eq!(report.max_nesting_depth, 2);
    }

    #[test]
    fn referenced_rep_programs_are_included_in_all_resource_costs() {
        static BODY: SemProgram = SemProgram::new(0, &[Return(EffectSpecRef::FallThrough)]);
        static LATCH: SemProgram = SemProgram::new(0, &[Return(EffectSpecRef::FallThrough)]);
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        let report = verify_program(&PROGRAM).expect("referenced programs fit standard limits");
        assert_eq!(report.authored_ops, 4);
        assert_eq!(report.expansion_ops, 4);
        assert_eq!(report.max_nesting_depth, 2);
    }

    #[derive(Default)]
    struct CountingEmitter {
        /// The consumer demand this emitter reports; `Default` is every flag.
        flag_demand: crate::FlagDemand,
        calls: usize,
        instruction_boundaries: usize,
        guarded_faults: bool,
        choice_groups: bool,
        next_choice: u8,
        instruction_choices: HashMap<crate::ChoiceKey, u8>,
        observed_choices: Vec<(crate::ChoiceKey, u8)>,
        active_repeat_parent: Option<crate::SemanticSite>,
    }

    impl CountingEmitter {
        fn called(&mut self) -> u8 {
            self.calls += 1;
            0
        }
    }

    impl crate::IrEmitter for CountingEmitter {
        type Value = u8;
        fn flag_demand(&self) -> crate::FlagDemand {
            self.flag_demand
        }

        fn begin_instruction(&mut self) {
            self.instruction_boundaries += 1;
            self.instruction_choices.clear();
            self.active_repeat_parent = None;
        }

        fn supports_instruction_execution_choice_groups(&self) -> bool {
            self.choice_groups
        }

        fn predeclare_instruction_execution_choices(&mut self, requests: &[crate::ChoiceRequest]) {
            for request in requests {
                let _ = self.choice(*request);
            }
        }

        fn arm_repeat_instruction_execution(&mut self, parent: crate::SemanticSiteRef<'_>) {
            self.active_repeat_parent = Some(parent.to_owned());
        }

        fn can_continue_repeat_instruction_execution(
            &self,
            parent: crate::SemanticSiteRef<'_>,
        ) -> bool {
            self.active_repeat_parent
                .as_ref()
                .map(crate::SemanticSite::as_ref)
                == Some(parent)
        }

        fn preserves_guarded_faults(&self) -> bool {
            self.guarded_faults
        }

        fn set_semantic_fidelity(&mut self, _fidelity: crate::SemanticFidelity) {
            self.calls += 1;
        }

        fn temp(&mut self, _bits: u16) -> Self::Value {
            self.called()
        }

        fn choice(&mut self, request: crate::ChoiceRequest) -> Self::Value {
            if request.scope == crate::ChoiceScope::InstructionExecution {
                let key = request.correlation.expect("verified keyed choice");
                if let Some(value) = self.instruction_choices.get(&key) {
                    let value = *value;
                    self.observed_choices.push((key, value));
                    return value;
                }
                self.calls += 1;
                self.next_choice = self.next_choice.wrapping_add(1);
                let value = self.next_choice;
                self.instruction_choices.insert(key, value);
                self.observed_choices.push((key, value));
                value
            } else {
                self.called()
            }
        }

        fn imm(&mut self, _value: u64, _bits: u16) -> Self::Value {
            self.called()
        }

        fn reg(&mut self, _reg: crate::RegisterDesc) -> Self::Value {
            self.called()
        }

        fn binop(
            &mut self,
            _op: crate::BinOp,
            _a: Self::Value,
            _b: Self::Value,
            _bits: u16,
        ) -> Self::Value {
            self.called()
        }

        fn unop(&mut self, _op: crate::UnOp, _a: Self::Value, _bits: u16) -> Self::Value {
            self.called()
        }

        fn compare(&mut self, _op: crate::CmpOp, _a: Self::Value, _b: Self::Value) -> Self::Value {
            self.called()
        }

        fn zext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.called()
        }

        fn sext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.called()
        }

        fn trunc(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.called()
        }

        fn load(
            &mut self,
            _addr: Self::Value,
            _request: crate::MemoryAccessRequest,
        ) -> Self::Value {
            self.called()
        }

        fn store(
            &mut self,
            _addr: Self::Value,
            _value: Self::Value,
            _request: crate::MemoryAccessRequest,
        ) {
            self.called();
        }

        fn write_reg(&mut self, _reg: crate::RegisterDesc, _value: Self::Value) {
            self.called();
        }

        fn select(
            &mut self,
            _cond: Self::Value,
            _if_true: Self::Value,
            _if_false: Self::Value,
        ) -> Self::Value {
            self.called()
        }

        fn preflight_opaque_contract(
            &self,
            _descriptor: &crate::OpaqueIntrinsic,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }

        fn preflight_preserved_opaque_form(
            &self,
            _descriptor: &crate::OpaqueIntrinsic,
        ) -> Result<(), crate::BackendCapabilityError> {
            Ok(())
        }
        fn preflight_recompilation_disposition(
            &self,
            disposition: crate::RecompilationDisposition,
        ) -> Result<(), crate::BackendCapabilityError> {
            if disposition.requires_rejection() {
                return Err(crate::BackendCapabilityError::new(
                    "recompilation disposition",
                ));
            }
            Ok(())
        }

        fn opaque_intrinsic(
            &mut self,
            descriptor: crate::OpaqueIntrinsic,
            args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            descriptor.validate(args.len()).unwrap();
            descriptor.outputs.iter().map(|_| self.called()).collect()
        }

        fn intrinsic(
            &mut self,
            _name: &str,
            _args: &[Self::Value],
            _clobbers: &[crate::RegisterId],
        ) {
            self.called();
        }

        fn volatile_intrinsic(
            &mut self,
            _name: &str,
            _args: &[Self::Value],
            _clobbers: &[crate::RegisterId],
        ) {
            self.called();
        }

        fn intrinsic_value(
            &mut self,
            _name: &str,
            _args: &[Self::Value],
            _bits: u16,
        ) -> Self::Value {
            self.called()
        }

        fn fault(&mut self, _kind: crate::FaultKind) {
            self.called();
        }

        fn trap_if(&mut self, _cond: Self::Value, _kind: crate::FaultKind) {
            self.called();
        }
    }

    static TEST_SP: crate::RegisterDesc = crate::RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[crate::ModeDesc] = &[crate::ModeDesc {
        id: crate::CpuMode::new(0),
        decoder_mode: crate::DecoderModeId(0),
        profile: crate::ModeProfile::flat(64),
    }];
    static TEST_ADDRESS_SPACES: &[crate::AddressSpaceDesc] = &[crate::AddressSpaceDesc::fixed(
        crate::AddrSpace::Data,
        "data",
        crate::AddressSpaceAliasGroup(0),
        8,
        crate::Endian::Little,
        crate::MemoryAccessClass::NormalData,
    )];
    static TEST_MANIFEST: crate::ArchManifest = crate::ArchManifest {
        name: "verifier-test",
        id: crate::Architecture(u16::MAX),
        modes: TEST_MODES,
        branch_delay_slots: 0,
        register_file: crate::RegisterFile {
            banks: &[],
            zero_register: None,
            link_register: None,
            stack_pointer: TEST_SP,
            write_rules: crate::WriteRules::NONE,
        },
        flag_model: crate::FlagModel::NONE,
        addressing: crate::AddressingModel {
            has_segments: false,
            segment_bases: [None; 6],
            has_index_scale: false,
            has_writeback: crate::WritebackKind::None,
            rip_relative: false,
            max_displacement_bits: 64,
            segment_caches: None,
        },
        privilege: crate::PrivilegeModel::NONE,
        stack_model: crate::StackModel {
            direction: crate::StackDirection::Down,
            alignment_bytes: 8,
            sp: TEST_SP,
        },
        address_spaces: TEST_ADDRESS_SPACES,
        endianness: crate::Endian::Little,
        extensions: &[],
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum VerifierRuleFamily {
        ResourceIdentityAndRecursion,
        SlotAndControlFlow,
        OperandAndImmediate,
        WidthVectorAndPartialOperation,
        OutputChoiceAndBoundedData,
        TerminalControl,
        TransactionProgressAndCheckpoint,
    }

    /// Compile-time-exhaustive inventory of the public verifier diagnostics.
    /// Adding a verifier rule therefore requires assigning it to a mutation-test
    /// family instead of silently leaving the roadmap claim stale.
    fn verifier_rule_family(kind: &VerifyErrorKind) -> VerifierRuleFamily {
        use VerifierRuleFamily::*;
        match kind {
            VerifyErrorKind::LimitExceeded(_)
            | VerifyErrorKind::RecursiveProgramReference
            | VerifyErrorKind::InvalidProgramFidelity(_)
            | VerifyErrorKind::MalformedPreservedForm
            | VerifyErrorKind::InvalidInstructionPrologue { .. }
            | VerifyErrorKind::InvalidSemanticProgramIdentity { .. } => {
                ResourceIdentityAndRecursion
            }
            VerifyErrorKind::SlotOutOfBounds { .. }
            | VerifyErrorKind::ReadBeforeDefinition { .. }
            | VerifyErrorKind::UnreachableMicroOp => SlotAndControlFlow,
            VerifyErrorKind::OperandOutOfBounds { .. }
            | VerifyErrorKind::ExpectedMemoryOperand { .. }
            | VerifyErrorKind::ExpectedAddressOperand { .. }
            | VerifyErrorKind::ExpectedWritableOperand { .. }
            | VerifyErrorKind::ExpectedReadableOperand { .. }
            | VerifyErrorKind::ExpectedImmediateOperand { .. }
            | VerifyErrorKind::ExpectedSystemRegisterOperand { .. }
            | VerifyErrorKind::UnencodableEmbeddedRounding { .. }
            | VerifyErrorKind::RebasedRegisterOutsideBank { .. }
            | VerifyErrorKind::OuterLaneOutOfScope { .. }
            | VerifyErrorKind::ComputedRegisterOffsetOutOfBounds { .. }
            | VerifyErrorKind::ImmediateOperandTooWide { .. }
            | VerifyErrorKind::WritebackRequiresBase { .. }
            | VerifyErrorKind::ImmediateOverflow { .. }
            | VerifyErrorKind::InvalidImmediateShift { .. }
            | VerifyErrorKind::InvalidPredicateBit { .. }
            | VerifyErrorKind::PredicateBitOutsideOperand { .. }
            | VerifyErrorKind::DecodedRegisterParentTooNarrow { .. } => OperandAndImmediate,
            VerifyErrorKind::InvalidWidth { .. }
            | VerifyErrorKind::InvalidCount { .. }
            | VerifyErrorKind::ShiftCountOutOfBounds { .. }
            | VerifyErrorKind::DivisionByZero { .. }
            | VerifyErrorKind::SignedDivisionOverflow { .. }
            | VerifyErrorKind::UnprovenPartialOperation { .. }
            | VerifyErrorKind::WidthMismatch { .. }
            | VerifyErrorKind::ExpectedOneBit { .. }
            | VerifyErrorKind::InvalidConversionDirection { .. }
            | VerifyErrorKind::VectorLaneOutOfBounds { .. }
            | VerifyErrorKind::VectorExtentMismatch { .. } => WidthVectorAndPartialOperation,
            VerifyErrorKind::InvalidChoice { .. }
            | VerifyErrorKind::IncompatibleInstructionExecutionChoice { .. }
            | VerifyErrorKind::IncompatiblePersistentChoice { .. }
            | VerifyErrorKind::EmptyIntrinsicName
            | VerifyErrorKind::InvalidOpaqueIntrinsic { .. }
            | VerifyErrorKind::InvalidMemoryContract { .. }
            | VerifyErrorKind::DuplicateOutputSlot { .. }
            | VerifyErrorKind::CoincidentOutputs { .. }
            | VerifyErrorKind::InvalidCompareExchangeFailureOrdering { .. }
            | VerifyErrorKind::EmptyLookupTable
            | VerifyErrorKind::NonPowerOfTwoLookupTable { .. }
            | VerifyErrorKind::EmptyShuffleMask
            | VerifyErrorKind::EmptyIndexedRegisterBank
            | VerifyErrorKind::InvalidIndexWidth { .. }
            | VerifyErrorKind::IndexedRegisterBankUnrepresentable { .. }
            | VerifyErrorKind::IndexedRegisterIndexOutOfBounds { .. }
            | VerifyErrorKind::ShuffleSelectorOutOfBounds { .. }
            | VerifyErrorKind::IndexedRegisterBankOverflow => OutputChoiceAndBoundedData,
            VerifyErrorKind::ConditionalProgramCounterWrite
            | VerifyErrorKind::CallLinkWriteCount { .. }
            | VerifyErrorKind::CallLinkProvenanceMismatch { .. }
            | VerifyErrorKind::InvalidCallLinkTiming { .. }
            | VerifyErrorKind::InvalidControlCase { .. }
            | VerifyErrorKind::InvalidTrapPayload { .. }
            | VerifyErrorKind::EmptySwitchCases
            | VerifyErrorKind::DuplicateSwitchCase { .. }
            | VerifyErrorKind::SwitchCaseWidthMismatch { .. }
            | VerifyErrorKind::AnnulWithoutDelaySlot => TerminalControl,
            VerifyErrorKind::DuplicateTransactionModel
            | VerifyErrorKind::DuplicateProgressModel
            | VerifyErrorKind::TransactionModelAfterProgressModel
            | VerifyErrorKind::MetadataAfterObservableEffect { .. }
            | VerifyErrorKind::MetadataInsideLoop { .. }
            | VerifyErrorKind::CanonicalPrefixRequiresProgressiveTransaction
            | VerifyErrorKind::DivergentTransactionMetadata
            | VerifyErrorKind::CommitWithoutPendingEffects
            | VerifyErrorKind::CompoundMemberCount { .. }
            | VerifyErrorKind::InvalidCompoundMemberRange { .. }
            | VerifyErrorKind::NonCanonicalCompoundPartition { .. }
            | VerifyErrorKind::DuplicateCompoundMemberRole { .. }
            | VerifyErrorKind::CompoundCompletionNotLast { .. }
            | VerifyErrorKind::MissingCompoundCompletion => TransactionProgressAndCheckpoint,
        }
    }

    fn assert_rejected_without_emission(
        mutation: &str,
        program: &SemProgram,
        expected: impl Fn(&VerifyErrorKind) -> bool,
    ) {
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: Some((32, 4)),
        };
        assert_rejected_for_insn_without_emission(mutation, program, &insn, expected);
    }

    fn assert_rejected_for_insn_without_emission(
        mutation: &str,
        program: &SemProgram,
        insn: &dyn InsnView,
        expected: impl Fn(&VerifyErrorKind) -> bool,
    ) {
        let entry = SemEntry::nop("MUTATION");
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let errors = {
            let mut ctx = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            match crate::vm::run_checked(program, &mut ctx, insn, &entry) {
                Err(crate::LiftError::MalformedSemantics(errors)) => errors,
                Err(other) => panic!("{mutation} returned the wrong error category: {other}"),
                Ok(_) => panic!("{mutation} must be rejected"),
            }
        };
        for diagnostic in errors.diagnostics() {
            let _ = verifier_rule_family(&diagnostic.kind);
        }
        assert!(errors.contains(expected));
        assert_eq!(
            emitter.calls, 0,
            "verification must precede every emitter call"
        );
        assert_eq!(
            emitter.instruction_boundaries, 0,
            "a rejected program must not begin an instruction execution"
        );
    }

    fn assert_rejected_with_limits_without_emission(
        mutation: &str,
        program: &SemProgram,
        insn: &dyn InsnView,
        limits: &crate::ResourceLimits,
        expected: impl Fn(&VerifyErrorKind) -> bool,
    ) {
        let entry = SemEntry::nop("MUTATION");
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let errors = {
            let mut ctx = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            match crate::vm::run_with_limits(program, &mut ctx, insn, &entry, limits) {
                Err(crate::LiftError::MalformedSemantics(errors)) => errors,
                Err(other) => panic!("{mutation} returned the wrong error category: {other}"),
                Ok(_) => panic!("{mutation} must be rejected"),
            }
        };
        for diagnostic in errors.diagnostics() {
            let _ = verifier_rule_family(&diagnostic.kind);
        }
        assert!(errors.contains(expected));
        assert_eq!(
            emitter.calls, 0,
            "verification must precede every emitter call"
        );
        assert_eq!(
            emitter.instruction_boundaries, 0,
            "a rejected program must not begin an instruction execution"
        );
    }

    #[test]
    fn root_and_dispatched_rows_begin_once_while_repeat_children_share_the_boundary() {
        static ROOT: SemProgram = SemProgram::new(0, &[Return(EffectSpecRef::FallThrough)])
            .with_identity("lifecycle.root");
        static CHILD: SemProgram = SemProgram::new(0, &[Return(EffectSpecRef::FallThrough)])
            .with_identity("lifecycle.child");

        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let root_entry = SemEntry::nop("LIFECYCLE_ROOT");
        let child_entry = SemEntry::nop("LIFECYCLE_CHILD");
        let parent = crate::SemanticSite::try_new(
            crate::SemanticProgramIdentity::try_new(
                "lifecycle.root",
                crate::SemanticProgramRevision::DEFAULT,
                &crate::ResourceLimits::STANDARD,
            )
            .unwrap(),
            [crate::SemanticPathElement::Op(0)],
            None,
            None,
            &crate::ResourceLimits::STANDARD,
        )
        .unwrap();
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter: &mut emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };

        crate::vm::run_checked(&ROOT, &mut context, &insn, &root_entry)
            .expect("the root program is admitted");
        assert_eq!(context.emitter.instruction_boundaries, 1);
        context
            .emitter
            .arm_repeat_instruction_execution(parent.as_ref());

        crate::vm::run_repeat_program_with_limits(
            &CHILD,
            crate::RepeatProgramPart::Body,
            &parent,
            &mut context,
            &insn,
            &child_entry,
            &crate::ResourceLimits::STANDARD,
        )
        .expect("the repeat body is admitted");
        assert_eq!(
            context.emitter.instruction_boundaries, 1,
            "a repeat body is part of its parent's instruction execution"
        );

        crate::dispatch::dispatch_checked(
            &mut context,
            &insn,
            &SemEntry::nop("LIFECYCLE_DISPATCH").program(&ROOT),
        )
        .expect("the program row is admitted");
        assert_eq!(
            context.emitter.instruction_boundaries, 2,
            "dispatch starts exactly one subsequent instruction"
        );
        assert!(matches!(
            crate::dispatch::dispatch_checked(
                &mut context,
                &insn,
                &SemEntry::preserve_form("LIFECYCLE_UNPROGRAMMED"),
            ),
            Err(crate::LiftError::UnsupportedSemantics(unsupported))
                if unsupported.reason == crate::UnsupportedSemanticsReason::MissingProgram
        ));
        assert_eq!(
            context.emitter.instruction_boundaries, 2,
            "a row without a program is refused before any instruction boundary"
        );

        let invalid_fidelity = crate::SemanticFidelity {
            coverage: crate::SemanticCoverage::Exact,
            approximation: crate::ApproximationDirection::Overapproximation,
            ..crate::SemanticFidelity::UNKNOWN
        };
        let invalid_entry = SemEntry::sys("INVALID_FIDELITY", &[])
            .fidelity(invalid_fidelity)
            .recompilation(crate::RecompilationDisposition::Lower);
        assert!(matches!(
            crate::dispatch::dispatch_checked(&mut context, &insn, &invalid_entry),
            Err(crate::LiftError::MalformedControl(
                crate::ControlValidationError::Fidelity(_)
            ))
        ));
        assert_eq!(
            context.emitter.instruction_boundaries, 2,
            "fidelity admission must precede the dispatched instruction boundary"
        );

        assert!(matches!(
            crate::vm::run_checked(&ROOT, &mut context, &insn, &invalid_entry),
            Err(crate::LiftError::MalformedControl(
                crate::ControlValidationError::Fidelity(_)
            ))
        ));
        assert_eq!(
            context.emitter.instruction_boundaries, 2,
            "fidelity admission must precede the semantic-program boundary"
        );
    }

    #[test]
    fn static_repeat_predeclares_body_only_choice_and_reuses_one_boundary() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::InstructionExecution,
            Some(crate::ChoiceKey::new(0x91)),
            ChoiceDomain::Any,
        );
        static BODY: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(8),
                    request: REQUEST,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );

        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let entry = SemEntry::nop("STATIC_REPEAT_CHOICE");

        let mut unsupported = CountingEmitter::default();
        let mut unsupported_state = crate::NoState;
        let mut unsupported_context = crate::LiftCtx {
            emitter: &mut unsupported,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut unsupported_state,
        };
        assert!(matches!(
            crate::vm::run_checked(&ROOT, &mut unsupported_context, &insn, &entry),
            Err(crate::LiftError::BackendCapability(_))
        ));
        assert_eq!(
            (unsupported.calls, unsupported.instruction_boundaries),
            (0, 0)
        );

        let mut emitter = CountingEmitter {
            choice_groups: true,
            ..CountingEmitter::default()
        };
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter: &mut emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = crate::vm::run_checked(&ROOT, &mut context, &insn, &entry).unwrap();
        let repeat = control.repeat().expect("root returns a repeat").body();
        let predeclared = context.emitter.observed_choices[0].1;
        crate::vm::run_repeat_program_with_limits(
            repeat.body,
            crate::RepeatProgramPart::Body,
            repeat.parent_site.as_ref().unwrap(),
            &mut context,
            &insn,
            &repeat.entry,
            &crate::ResourceLimits::STANDARD,
        )
        .unwrap();
        assert_eq!(context.emitter.instruction_boundaries, 1);
        assert_eq!(
            context.emitter.observed_choices.last().unwrap().1,
            predeclared
        );

        crate::vm::run_checked(&ROOT, &mut context, &insn, &entry).unwrap();
        assert_eq!(context.emitter.instruction_boundaries, 2);
        assert_ne!(
            context.emitter.observed_choices.last().unwrap().1,
            predeclared
        );
    }

    /// Under a narrowed demand the interpreter skips the pure ops that feed
    /// only suppressed flag writes; inside a repeat body it does neither,
    /// because the latch reads what the body writes.
    #[test]
    fn dead_slots_are_skipped_for_ordinary_runs_but_repeat_parts_run_in_full() {
        static ZF: crate::RegisterDesc = crate::RegisterDesc::new(
            crate::RegisterId {
                cid: 7,
                arch: u8::MAX,
                offset: 0,
                role: crate::RegisterRole::Flag,
            },
            1,
        );
        static FLAGS: [crate::FlagDesc; 1] = [crate::FlagDesc::new(crate::Flag::Zero, ZF)];
        // `WriteFlag` fed by a `Const`: the only observable effect is the flag.
        static WRITE_ZF: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &WRITE_ZF,
                    latch: &LATCH,
                }),
            ],
        );
        // The per-instruction bookkeeping calls a lift makes regardless of
        // its program: the baseline an emitting program is measured against.
        static EMPTY: SemProgram = SemProgram::new(0, &[Return(EffectSpecRef::FallThrough)]);
        let manifest = crate::ArchManifest {
            flag_model: crate::FlagModel {
                flags: &FLAGS,
                write_policy: crate::FlagWritePolicy::PerInstruction,
                carry_polarity: crate::CarryPolarity::BorrowSet,
                vendor_profiles: None,
            },
            ..TEST_MANIFEST
        };
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let entry = SemEntry::nop("DEAD_SLOT_REPEAT");
        let run = |demand: crate::FlagDemand| {
            let mut emitter = CountingEmitter {
                flag_demand: demand,
                choice_groups: true,
                ..CountingEmitter::default()
            };
            let mut state = crate::NoState;
            let mut context = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &manifest,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::vm::run_checked(&EMPTY, &mut context, &insn, &entry).unwrap();
            let baseline = context.emitter.calls;
            // As an ordinary instruction: the flag write and its `Const`.
            crate::vm::run_checked(&WRITE_ZF, &mut context, &insn, &entry).unwrap();
            let ordinary = context.emitter.calls - 2 * baseline;
            // As the body of a repeat: the same program, the same demand.
            let control = crate::vm::run_checked(&ROOT, &mut context, &insn, &entry).unwrap();
            let before = context.emitter.calls;
            let repeat = control.repeat().expect("root returns a repeat").body();
            crate::vm::run_repeat_program_with_limits(
                repeat.body,
                crate::RepeatProgramPart::Body,
                repeat.parent_site.as_ref().unwrap(),
                &mut context,
                &insn,
                &repeat.entry,
                &crate::ResourceLimits::STANDARD,
            )
            .unwrap();
            (ordinary, context.emitter.calls - before)
        };
        let (full_ordinary, full_body) = run(crate::FlagDemand::ALL);
        let (none_ordinary, none_body) = run(crate::FlagDemand::NONE);
        assert!(
            full_ordinary > 0,
            "the full lift materializes the constant and the write"
        );
        assert_eq!(
            none_ordinary, 0,
            "nothing feeds a demanded effect, so nothing is emitted"
        );
        assert_eq!(
            none_body, full_body,
            "a repeat body ignores the consumer demand"
        );
        assert!(full_body > 0);
    }
    #[test]
    fn incompatible_root_and_repeat_choice_requests_reject_before_emission() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::InstructionExecution,
            Some(crate::ChoiceKey::new(0x92)),
            ChoiceDomain::Any,
        );
        static BODY: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(16),
                    request: REQUEST,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::LoopLatch { cond: 0 }),
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            2,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(8),
                    request: REQUEST,
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Rep {
                    cond: 1,
                    body: &BODY,
                    latch: &LATCH,
                }),
            ],
        );
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        assert_rejected_for_insn_without_emission(
            "incompatible root/repeat instruction choice",
            &ROOT,
            &insn,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::IncompatibleInstructionExecutionChoice { key }
                        if *key == crate::ChoiceKey::new(0x92)
                )
            },
        );
    }

    #[test]
    fn incompatible_persistent_choice_requests_reject_before_emission() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(crate::ChoiceKey::new(0xa1)),
            ChoiceDomain::Any,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(8),
                    request: REQUEST,
                },
                Choice {
                    dst: 1,
                    w: ImmExpr::Lit(16),
                    request: REQUEST,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        assert_rejected_without_emission("incompatible persistent choice", &PROGRAM, |kind| {
            matches!(
                kind,
                VerifyErrorKind::IncompatiblePersistentChoice { scope, key }
                    if *scope == ChoiceScope::MachineProfile
                        && *key == crate::ChoiceKey::new(0xa1)
            )
        });
    }

    #[test]
    fn missing_persistent_choice_environment_rejects_before_emission() {
        static REQUEST: ChoiceTemplate = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(crate::ChoiceKey::new(0xa2)),
            ChoiceDomain::Any,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(8),
                    request: REQUEST,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter: &mut emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        assert!(matches!(
            crate::vm::run_checked(
                &PROGRAM,
                &mut context,
                &insn,
                &SemEntry::nop("PERSISTENT_PREFLIGHT"),
            ),
            Err(crate::LiftError::ChoiceBinding(
                crate::ChoiceBindingError::MissingEnvironment {
                    scope: ChoiceScope::MachineProfile,
                    key,
                }
            )) if key == crate::ChoiceKey::new(0xa2)
        ));
        assert_eq!((emitter.calls, emitter.instruction_boundaries), (0, 0));
    }

    #[test]
    fn unconditional_fault_terminates_the_program_before_backend_emission() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Fault {
                    kind: crate::FaultKind::software("test.unconditional"),
                },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
            ],
        );
        assert_rejected_without_emission("operation after unconditional fault", &PROGRAM, |kind| {
            matches!(kind, VerifyErrorKind::UnreachableMicroOp)
        });

        static TERMINAL_FAULT: SemProgram = SemProgram::new(
            0,
            &[Fault {
                kind: crate::FaultKind::software("test.terminal"),
            }],
        );
        let report = TERMINAL_FAULT
            .verify()
            .expect("a terminal unconditional fault is well formed");
        assert!(report.always_returns);

        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let entry = SemEntry::nop("TERMINAL_FAULT");
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let mut context = crate::LiftCtx {
            emitter: &mut emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = crate::vm::run_checked(&TERMINAL_FAULT, &mut context, &insn, &entry)
            .expect("a verified terminal fault must execute without a provenance panic");
        assert_eq!(control.kind(), crate::ControlTransferKind::Fallthrough);
        assert_eq!(
            emitter.calls, 2,
            "only fidelity setup and the fault callback are emitted"
        );
    }

    #[test]
    fn slot_operand_and_terminal_mutations_are_rejected_before_any_emitter_call() {
        static BAD_SLOT: SemProgram = SemProgram::new(
            1,
            &[WriteFlag {
                flag: crate::Flag::Zero,
                src: 1,
            }],
        );
        static BAD_OPERAND: SemProgram = SemProgram::new(
            1,
            &[ReadOp {
                dst: 0,
                op: 0,
                w: ImmExpr::Lit(8),
            }],
        );
        static BAD_TERMINAL: SemProgram = SemProgram::new(
            1,
            &[
                Return(EffectSpecRef::FallThrough),
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
            ],
        );

        assert_rejected_without_emission("slot bounds mutation", &BAD_SLOT, |kind| {
            matches!(
                kind,
                VerifyErrorKind::SlotOutOfBounds {
                    slot: 1,
                    access: SlotAccess::Read,
                    ..
                }
            )
        });
        assert_rejected_without_emission("operand bounds mutation", &BAD_OPERAND, |kind| {
            matches!(
                kind,
                VerifyErrorKind::OperandOutOfBounds {
                    operand: 0,
                    operand_count: 0
                }
            )
        });
        assert_rejected_without_emission("terminal shape mutation", &BAD_TERMINAL, |kind| {
            matches!(kind, VerifyErrorKind::UnreachableMicroOp)
        });
    }

    #[test]
    fn guarded_fault_capability_is_checked_before_static_vm_mutation() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("test.guarded"),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        assert!(
            PROGRAM
                .verify()
                .expect("guarded fault is structurally valid")
                .requires_guarded_faults
        );

        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let entry = SemEntry::nop("GUARDED");
        let run = |emitter: &mut CountingEmitter| {
            let mut state = crate::NoState;
            let mut ctx = crate::LiftCtx {
                emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::vm::run_checked(&PROGRAM, &mut ctx, &insn, &entry)
        };

        let mut unsupported = CountingEmitter::default();
        assert!(matches!(
            run(&mut unsupported),
            Err(crate::LiftError::BackendCapability(ref error))
                if error.capability == "guarded-fault control"
        ));
        assert_eq!(
            unsupported.calls, 0,
            "capability failure must precede every backend mutation"
        );
        assert_eq!(unsupported.instruction_boundaries, 0);

        let mut supported = CountingEmitter {
            guarded_faults: true,
            ..CountingEmitter::default()
        };
        run(&mut supported).expect("capable emitter receives the guarded fault");
        assert_eq!(supported.instruction_boundaries, 1);
        assert!(supported.calls > 0);
    }

    #[test]
    fn guarded_register_capability_failure_precedes_all_emitter_calls() {
        use crate::vm::MicroOpRef::*;
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                WriteRegCond {
                    reg: RegRef::Named(crate::RegisterId::physical(0, 0)),
                    src: 1,
                    cond: 0,
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        assert!(PROGRAM.verify().unwrap().requires_guarded_register_writes);
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let mut ctx = crate::LiftCtx {
            emitter: &mut emitter,
            arch: &TEST_MANIFEST,
            mode: crate::CpuMode::new(0),
            profile: crate::ModeProfile::flat(64),
            insn_va: 0x1000,
            next_va: 0x1001,
            image: None,
            binary_mode: crate::BinaryMode::Image,
            arch_state: &mut state,
        };
        assert!(
            matches!(crate::vm::run_checked(&PROGRAM, &mut ctx, &insn, &SemEntry::nop("GUARDED")),
            Err(crate::LiftError::BackendCapability(ref error)) if error.capability == "guarded-register commits")
        );
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn conditional_writes_cannot_establish_an_unconditional_call_link() {
        use crate::vm::MicroOpRef::*;
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                WriteRegCond {
                    reg: RegRef::Named(crate::RegisterId::physical(0, 0)),
                    src: 1,
                    cond: 0,
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpecRef::Call {
                    target: TargetSpecRef::Direct(ImmExpr::Lit(8)),
                    link: 1,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        assert!(PROGRAM.verify().unwrap_err().contains(|error| matches!(
            error,
            VerifyErrorKind::CallLinkWriteCount { writes: 0, .. }
        )));
    }

    #[test]
    fn guarded_commits_require_one_bit_defined_predicates_and_reject_pc_destinations() {
        use crate::vm::MicroOpRef::*;
        for operation in [
            WriteRegCond {
                reg: RegRef::Named(crate::RegisterId::physical(0, 0)),
                src: 0,
                cond: 1,
                w: ImmExpr::Lit(64),
            },
            ApplyWritebackCond { op: 0, cond: 1 },
        ] {
            let missing = [
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                operation,
            ];
            assert!(verify_program_ref_with_limits(
                &crate::SemProgramRef::new(2, &missing),
                &ResourceLimits::STANDARD
            )
            .unwrap_err()
            .contains(|error| matches!(error, VerifyErrorKind::ReadBeforeDefinition { slot: 1 })));
            let wrong_width = [
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                operation,
            ];
            assert!(verify_program_ref_with_limits(
                &crate::SemProgramRef::new(2, &wrong_width),
                &ResourceLimits::STANDARD
            )
            .unwrap_err()
            .contains(|error| matches!(error, VerifyErrorKind::ExpectedOneBit { .. })));
        }
        let pc = crate::RegisterId {
            role: crate::RegisterRole::ProgramCounter,
            ..crate::RegisterId::physical(0, 0)
        };
        let prefix = [
            Const {
                dst: 0,
                val: ImmExpr::Lit(7),
                w: ImmExpr::Lit(64),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(0),
                w: ImmExpr::Lit(1),
            },
        ];
        for reg in [
            RegRef::Named(pc),
            RegRef::DecodedOperand {
                operand: 0,
                parent_bits: 64,
                extension: crate::FormRegisterWriteExtension::Preserve,
            },
        ] {
            let mut ops = prefix.to_vec();
            ops.push(WriteRegCond {
                reg,
                src: 0,
                cond: 1,
                w: ImmExpr::Lit(64),
            });
            let program = crate::SemProgramRef::new(2, &ops);
            let insn = SingleOperandInsn {
                operand: OperandView::Register(crate::RegisterDesc::new(pc, 64)),
            };
            assert!(verify_program_ref_for_insn_with_limits(
                &program,
                &insn,
                &SemEntry::nop("GUARDED"),
                &ResourceLimits::STANDARD
            )
            .unwrap_err()
            .contains(|error| matches!(error, VerifyErrorKind::ConditionalProgramCounterWrite)));
        }
    }

    #[test]
    fn width_mutations_are_rejected_before_any_emitter_call() {
        static BAD_BINOP: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(16),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::Add,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(8),
                },
            ],
        );
        static BAD_PREDICATE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                TrapIf {
                    cond: 0,
                    kind: crate::FaultKind::software("test"),
                },
            ],
        );
        static BAD_CONVERSION: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                Trunc {
                    dst: 1,
                    a: 0,
                    w: ImmExpr::Lit(16),
                },
            ],
        );
        static BAD_LANE: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(128),
                },
                VExtract {
                    dst: 1,
                    vec: 0,
                    lane: ImmExpr::Lit(4),
                    elem_bits: ImmExpr::Lit(32),
                },
            ],
        );
        static BAD_SPECIALIZED_WIDTH: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::ElemBits,
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::Add,
                    a: 0,
                    b: 1,
                    w: ImmExpr::ElemBits,
                },
            ],
        );
        static BAD_VECTOR_EXTENT: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: ImmExpr::Lit(8),
                    lanes: ImmExpr::Lit(0),
                },
            ],
        );

        assert_rejected_without_emission("binary width mutation", &BAD_BINOP, |kind| {
            matches!(kind, VerifyErrorKind::WidthMismatch { .. })
        });
        assert_rejected_without_emission("predicate width mutation", &BAD_PREDICATE, |kind| {
            matches!(kind, VerifyErrorKind::ExpectedOneBit { .. })
        });
        assert_rejected_without_emission(
            "conversion direction mutation",
            &BAD_CONVERSION,
            |kind| matches!(kind, VerifyErrorKind::InvalidConversionDirection { .. }),
        );
        assert_rejected_without_emission("vector lane mutation", &BAD_LANE, |kind| {
            matches!(kind, VerifyErrorKind::VectorLaneOutOfBounds { .. })
        });
        BAD_SPECIALIZED_WIDTH
            .verify()
            .expect("generic verification retains instruction-dependent widths");
        assert_rejected_without_emission(
            "specialized width mutation",
            &BAD_SPECIALIZED_WIDTH,
            |kind| matches!(kind, VerifyErrorKind::WidthMismatch { .. }),
        );
        assert_rejected_without_emission("vector extent mutation", &BAD_VECTOR_EXTENT, |kind| {
            matches!(kind, VerifyErrorKind::InvalidCount { .. })
        });
    }

    #[test]
    fn partial_integer_operations_require_a_bounded_proof_before_emission() {
        static SHIFT_BY_WIDTH: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(64),
                    w: ImmExpr::Lit(64),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::Shl,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static DIVIDE_BY_ZERO: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(64),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::UDiv,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static SIGNED_MIN_OVER_MINUS_ONE: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x80),
                    w: ImmExpr::Lit(8),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(-1),
                    w: ImmExpr::Lit(8),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::SDiv,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(8),
                },
            ],
        );

        assert_rejected_without_emission("shift count equal to width", &SHIFT_BY_WIDTH, |kind| {
            matches!(
                kind,
                VerifyErrorKind::ShiftCountOutOfBounds {
                    operation: "Shl",
                    count: 64,
                    width: 64
                }
            )
        });
        assert_rejected_without_emission("division by zero", &DIVIDE_BY_ZERO, |kind| {
            matches!(kind, VerifyErrorKind::DivisionByZero { operation: "UDiv" })
        });
        assert_rejected_without_emission(
            "signed minimum divided by minus one",
            &SIGNED_MIN_OVER_MINUS_ONE,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::SignedDivisionOverflow { operation: "SDiv" }
                )
            },
        );
    }

    #[test]
    fn unresolved_partial_operations_become_obligations_and_concrete_rejections() {
        static UNKNOWN_SHIFT: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Choice {
                    dst: 1,
                    w: ImmExpr::Lit(64),
                    request: ChoiceTemplate::unspecified(),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::LShr,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static UNKNOWN_DIVISOR: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Choice {
                    dst: 1,
                    w: ImmExpr::Lit(64),
                    request: ChoiceTemplate::unspecified(),
                },
                BinOp {
                    dst: 2,
                    op: crate::BinOp::URem,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(64),
                },
            ],
        );

        let shift_report = UNKNOWN_SHIFT
            .verify()
            .expect("generic verification records an unresolved proof");
        assert!(shift_report.obligations.iter().any(|obligation| {
            obligation.operation == "LShr"
                && obligation.requirement == PartialOpRequirement::ShiftCountBelowWidth
        }));
        let div_report = UNKNOWN_DIVISOR
            .verify()
            .expect("generic verification records an unresolved proof");
        assert!(div_report.obligations.iter().any(|obligation| {
            obligation.operation == "URem"
                && obligation.requirement == PartialOpRequirement::NonZeroDivisor
        }));

        assert_rejected_without_emission("unproven shift", &UNKNOWN_SHIFT, |kind| {
            matches!(
                kind,
                VerifyErrorKind::UnprovenPartialOperation {
                    operation: "LShr",
                    requirement: PartialOpRequirement::ShiftCountBelowWidth
                }
            )
        });
        assert_rejected_without_emission("unproven divisor", &UNKNOWN_DIVISOR, |kind| {
            matches!(
                kind,
                VerifyErrorKind::UnprovenPartialOperation {
                    operation: "URem",
                    requirement: PartialOpRequirement::NonZeroDivisor
                }
            )
        });
    }

    #[test]
    fn unsigned_minimum_and_saturating_subtraction_prove_bounded_shift_counts() {
        for (cap, bits, subtraction, expected_obligations) in [
            (63, 64, crate::BinOp::SubSatU, 0),
            (64, 64, crate::BinOp::SubSatU, 1),
            (63, 64, crate::BinOp::Sub, 1),
            (1024, 512, crate::BinOp::SubSatU, 2),
        ] {
            for swapped in [false, true] {
                let ops = [
                    Choice {
                        dst: 0,
                        w: ImmExpr::Lit(bits),
                        request: ChoiceTemplate::unspecified(),
                    },
                    Const {
                        dst: 1,
                        val: ImmExpr::Lit(cap),
                        w: ImmExpr::Lit(bits),
                    },
                    BinOp {
                        dst: 2,
                        op: crate::BinOp::UMin,
                        a: if swapped { 1 } else { 0 },
                        b: if swapped { 0 } else { 1 },
                        w: ImmExpr::Lit(bits),
                    },
                    Const {
                        dst: 3,
                        val: ImmExpr::Lit(1),
                        w: ImmExpr::Lit(bits),
                    },
                    BinOp {
                        dst: 4,
                        op: subtraction,
                        a: 2,
                        b: 3,
                        w: ImmExpr::Lit(bits),
                    },
                    BinOp {
                        dst: 5,
                        op: crate::BinOp::Shl,
                        a: 3,
                        b: 2,
                        w: ImmExpr::Lit(bits),
                    },
                    BinOp {
                        dst: 5,
                        op: crate::BinOp::Shl,
                        a: 3,
                        b: 4,
                        w: ImmExpr::Lit(bits),
                    },
                ];
                let program = crate::vm::SemProgramRef::new(6, &ops);
                let report = verify_program_ref_with_limits(&program, &ResourceLimits::STANDARD)
                    .expect("well-typed bounded-count program");
                assert_eq!(
                    report.obligations.len(),
                    expected_obligations,
                    "cap={cap} subtraction={subtraction:?} swapped={swapped}"
                );
            }
        }
    }

    #[test]
    fn masks_and_select_sanitizers_discharge_partial_operation_obligations() {
        static MASKED_SHIFT: SemProgram = SemProgram::new(
            4,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Choice {
                    dst: 1,
                    w: ImmExpr::Lit(64),
                    request: ChoiceTemplate::unspecified(),
                },
                Const {
                    dst: 2,
                    val: ImmExpr::Lit(63),
                    w: ImmExpr::Lit(64),
                },
                BinOp {
                    dst: 3,
                    op: crate::BinOp::And,
                    a: 1,
                    b: 2,
                    w: ImmExpr::Lit(64),
                },
                BinOp {
                    dst: 0,
                    op: crate::BinOp::Shl,
                    a: 0,
                    b: 3,
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static SAFE_DIVISOR: SemProgram = SemProgram::new(
            6,
            &[
                Choice {
                    dst: 0,
                    w: ImmExpr::Lit(64),
                    request: ChoiceTemplate::unspecified(),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(64),
                },
                Cmp {
                    dst: 2,
                    op: crate::CmpOp::Eq,
                    a: 0,
                    b: 1,
                },
                Const {
                    dst: 3,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(64),
                },
                Select {
                    dst: 4,
                    cond: 2,
                    a: 3,
                    b: 0,
                },
                BinOp {
                    dst: 5,
                    op: crate::BinOp::UDiv,
                    a: 3,
                    b: 4,
                    w: ImmExpr::Lit(64),
                },
            ],
        );

        assert!(MASKED_SHIFT
            .verify()
            .expect("mask proves the count range")
            .obligations
            .is_empty());
        assert!(SAFE_DIVISOR
            .verify()
            .expect("select proves the divisor non-zero")
            .obligations
            .is_empty());
    }

    #[test]
    fn bounded_vector_and_indexed_operations_reject_invalid_constants() {
        static BAD_SHUFFLE: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(16),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(16),
                },
                VShuffle {
                    dst: 2,
                    a: 0,
                    b: 1,
                    mask: &[0, 4],
                },
            ],
        );
        static BAD_INDEX: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(8),
                    w: ImmExpr::Lit(8),
                },
                ReadReg {
                    dst: 1,
                    reg: crate::vm::RegRef::Indexed {
                        base: crate::RegisterId::physical(0, u8::MAX),
                        index: 0,
                        count: 8,
                        index_bits: 8,
                    },
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static UNREPRESENTABLE_BANK: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                ReadReg {
                    dst: 1,
                    reg: crate::vm::RegRef::Indexed {
                        base: crate::RegisterId::physical(0, u8::MAX),
                        index: 0,
                        count: 257,
                        index_bits: 8,
                    },
                    w: ImmExpr::Lit(64),
                },
            ],
        );

        assert_rejected_without_emission("shuffle selector", &BAD_SHUFFLE, |kind| {
            matches!(
                kind,
                VerifyErrorKind::ShuffleSelectorOutOfBounds {
                    position: 1,
                    selector: 4,
                    inputs: 4
                }
            )
        });
        assert_rejected_without_emission("indexed bank offset", &BAD_INDEX, |kind| {
            matches!(
                kind,
                VerifyErrorKind::IndexedRegisterIndexOutOfBounds { index: 8, count: 8 }
            )
        });
        assert_rejected_without_emission(
            "indexed bank representability",
            &UNREPRESENTABLE_BANK,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::IndexedRegisterBankUnrepresentable {
                        count: 257,
                        index_bits: 8
                    }
                )
            },
        );
    }

    #[test]
    fn mismatched_lift_context_is_rejected_before_metadata_or_effects() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(crate::EffectSpec::FallThrough)]);
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let result = {
            let mut ctx = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x2000,
                next_va: 0x2001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::vm::run_checked(&PROGRAM, &mut ctx, &insn, &SemEntry::nop("CONTEXT"))
        };
        assert!(matches!(
            result,
            Err(crate::LiftError::MalformedDecodedInput(
                crate::MalformedDecodedInput::InstructionAddressMismatch {
                    decoded: 0x1000,
                    context: 0x2000,
                }
            ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn vm_execution_honors_caller_selected_resource_limits() {
        static PROGRAM: SemProgram = SemProgram::new(0, &[Return(crate::EffectSpec::FallThrough)]);
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        let limits = crate::ResourceLimits {
            program_ops: 0,
            ..crate::ResourceLimits::STANDARD
        };
        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let result = {
            let mut ctx = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::vm::run_with_limits(
                &PROGRAM,
                &mut ctx,
                &insn,
                &SemEntry::nop("LIMITED"),
                &limits,
            )
        };
        assert!(matches!(
            result,
            Err(crate::LiftError::ResourceExhaustion(limit))
                if limit.resource == crate::ResourceKind::ProgramOps
                    && limit.limit == 0
                    && limit.actual == 1
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn call_link_is_initialized_uniquely_width_compatible_and_provenance_identical() {
        use crate::vm::EffectSpec;

        static GOOD: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0x1000),
                    w: ImmExpr::Lit(64),
                },
                Store { addr: 1, src: 0 },
                Return(EffectSpec::Call {
                    target: crate::TargetSpec::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        static MISSING_WRITE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpec::Call {
                    target: crate::TargetSpec::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        static REDEFINED_AFTER_WRITE: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0x1000),
                    w: ImmExpr::Lit(64),
                },
                Store { addr: 1, src: 0 },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpec::Call {
                    target: crate::TargetSpec::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        static WIDTH_MISMATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                WriteReg {
                    reg: crate::RegRef::Named(crate::RegisterId::physical(1, u8::MAX)),
                    src: 0,
                    w: ImmExpr::Lit(32),
                },
                Return(EffectSpec::Call {
                    target: crate::TargetSpec::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );

        GOOD.verify().unwrap();
        let missing = MISSING_WRITE.verify().unwrap_err();
        assert!(missing.contains(|kind| matches!(
            kind,
            VerifyErrorKind::CallLinkWriteCount { link: 0, writes: 0 }
        )));
        let redefined = REDEFINED_AFTER_WRITE.verify().unwrap_err();
        assert!(redefined.contains(|kind| matches!(
            kind,
            VerifyErrorKind::CallLinkProvenanceMismatch { link: 0 }
        )));
        let mismatch = WIDTH_MISMATCH.verify().unwrap_err();
        assert!(mismatch.contains(|kind| matches!(
            kind,
            VerifyErrorKind::WidthMismatch {
                operation: "call link write" | "WriteReg",
                ..
            }
        )));
    }

    #[test]
    fn wide_predicate_bits_and_switch_cases_reach_the_full_decoded_domain() {
        let immediate = crate::DecodedImmediate::try_from_limbs(512, &[u64::MAX; 8]).unwrap();
        let insn = ImmediateInsn { immediate };
        let entry = SemEntry::nop("WIDE");
        for bit in [79_u16, 127, 511] {
            assert_eq!(
                eval_pred_for(&insn, &entry, BuildPred::OperandImmBit { op: 0, bit }, None,),
                Some(true)
            );
        }

        static WIDE_CASE: [u64; 2] = [1, 1_u64 << 63];
        static WIDE_SWITCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(128),
                },
                Return(crate::EffectSpec::Switch {
                    value: 0,
                    cases: &[crate::vm::ControlCaseSpecRef::limbs(
                        128,
                        &WIDE_CASE,
                        ImmExpr::Lit(0x2000),
                    )],
                    default: ImmExpr::Lit(0x3000),
                }),
            ],
        );
        WIDE_SWITCH.verify().unwrap();

        static TOO_WIDE_BIT: SemProgram = SemProgram::new(
            0,
            &[StaticIf {
                pred: BuildPred::OperandImmBit { op: 0, bit: 512 },
                then: &[],
                els: &[],
            }],
        );
        let rejected = TOO_WIDE_BIT.verify_for_insn(&insn, &entry).unwrap_err();
        assert!(rejected
            .contains(|kind| matches!(kind, VerifyErrorKind::InvalidPredicateBit { bit: 512 })));

        static NARROW_EXPRESSION_DOMAIN: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::ImmOfOperand(0),
                w: ImmExpr::Lit(64),
            }],
        );
        let immediate_80 = ImmediateInsn {
            immediate: crate::DecodedImmediate::try_from_limbs(80, &[1, 1]).unwrap(),
        };
        let rejected = NARROW_EXPRESSION_DOMAIN
            .verify_for_insn(&immediate_80, &entry)
            .unwrap_err();
        assert!(rejected.contains(|kind| matches!(
            kind,
            VerifyErrorKind::ImmediateOperandTooWide {
                operand: 0,
                bits: 80,
                maximum: 64
            }
        )));
    }

    #[test]
    fn system_register_selector_expressions_are_typed_and_not_generic_reads() {
        static SELECTOR: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::SystemRegisterSelectorOfOperand(0),
                w: ImmExpr::OperandWidth(0),
            }],
        );
        static GENERIC_READ: SemProgram = SemProgram::new(
            1,
            &[ReadOp {
                dst: 0,
                op: 0,
                w: ImmExpr::OperandWidth(0),
            }],
        );
        let entry = SemEntry::nop("TEST");
        let selector = SystemRegisterInsn;
        SELECTOR
            .verify_for_insn(&selector, &entry)
            .expect("typed selector extraction is valid");
        assert!(GENERIC_READ
            .verify_for_insn(&selector, &entry)
            .unwrap_err()
            .contains(|kind| matches!(
                kind,
                VerifyErrorKind::ExpectedReadableOperand { operand: 0 }
            )));

        let immediate = ImmediateInsn {
            immediate: crate::DecodedImmediate::try_from_u64(0xda10, 16).unwrap(),
        };
        assert!(SELECTOR
            .verify_for_insn(&immediate, &entry)
            .unwrap_err()
            .contains(|kind| matches!(
                kind,
                VerifyErrorKind::ExpectedSystemRegisterOperand { operand: 0 }
            )));
    }

    #[test]
    fn trap_payload_verification_rejects_invalid_implicit_and_encoded_widths() {
        const TRAP: crate::FaultKind = crate::FaultKind::software("TEST.TRAP");
        static INVALID_IMPLICIT: SemProgram = SemProgram::new(
            0,
            &[Return(EffectSpecRef::Trap {
                kind: TRAP,
                payload: crate::TrapPayloadSpec::implicit(
                    crate::TrapImmediateRole::Vector,
                    0x100,
                    8,
                ),
            })],
        );
        let errors = INVALID_IMPLICIT.verify().unwrap_err();
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::InvalidTrapPayload {
                error: crate::ControlValidationError::TrapImmediateOutsideWidth {
                    value: 0x100,
                    bits: 8
                }
            }
        )));

        static ENCODED: SemProgram = SemProgram::new(
            0,
            &[Return(EffectSpecRef::Trap {
                kind: TRAP,
                payload: crate::TrapPayloadSpec::encoded_vector(0),
            })],
        );
        assert_eq!(
            ENCODED.verify().unwrap().referenced_operands,
            1,
            "encoded trap payload operands participate in structural bounds"
        );
        let entry = SemEntry::nop("TEST");
        ENCODED
            .verify_for_insn(
                &ImmediateInsn {
                    immediate: crate::DecodedImmediate::try_from_u64(0x7f, 8).unwrap(),
                },
                &entry,
            )
            .expect("an exact imm8 trap vector is valid");
        let errors = ENCODED
            .verify_for_insn(
                &ImmediateInsn {
                    immediate: crate::DecodedImmediate::try_from_u64(0x7f, 16).unwrap(),
                },
                &entry,
            )
            .unwrap_err();
        assert!(errors.contains(|kind| matches!(
            kind,
            VerifyErrorKind::InvalidTrapPayload {
                error: crate::ControlValidationError::TrapImmediateWidthMismatch {
                    role: crate::TrapImmediateRole::Vector,
                    expected: 8,
                    actual: 16
                }
            }
        )));
        assert!(ENCODED
            .verify_for_insn(&SystemRegisterInsn, &entry)
            .unwrap_err()
            .contains(|kind| matches!(
                kind,
                VerifyErrorKind::ExpectedImmediateOperand { operand: 0 }
            )));
        assert!(ENCODED
            .verify_for_insn(
                &DummyInsn {
                    operand_count: 0,
                    vector_shape: None,
                },
                &entry,
            )
            .unwrap_err()
            .contains(|kind| matches!(
                kind,
                VerifyErrorKind::OperandOutOfBounds { operand: 0, .. }
            )));
    }

    #[test]
    fn conditional_trap_requires_a_defined_one_bit_condition() {
        const TRAP: crate::FaultKind = crate::FaultKind::new(
            "#OF",
            crate::FaultTrigger::Overflow,
            crate::FaultClass::Trap,
        );
        static BAD_WIDTH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                Return(EffectSpecRef::ConditionalTrap {
                    cond: 0,
                    kind: TRAP,
                    payload: crate::TrapPayloadSpec::implicit_vector(4),
                }),
            ],
        );
        assert!(BAD_WIDTH.verify().unwrap_err().contains(|kind| matches!(
            kind,
            VerifyErrorKind::ExpectedOneBit {
                operation: "conditional trap condition",
                slot: 0,
                ..
            }
        )));
    }

    #[test]
    fn probe_write_requires_a_one_bit_condition() {
        static GOOD: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x4000),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                ProbeWrite {
                    addr: 0,
                    cond: None,
                    w: ImmExpr::Lit(32),
                },
                ProbeWrite {
                    addr: 0,
                    cond: Some(1),
                    w: ImmExpr::Lit(32),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        GOOD.verify().expect("well-formed probes verify");

        static BAD_WIDTH: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x4000),
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(8),
                },
                ProbeWrite {
                    addr: 0,
                    cond: Some(1),
                    w: ImmExpr::Lit(32),
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        assert!(BAD_WIDTH.verify().unwrap_err().contains(|kind| matches!(
            kind,
            VerifyErrorKind::ExpectedOneBit {
                operation: "ProbeWrite",
                slot: 1,
                actual: 8,
            }
        )));
    }

    #[test]
    fn concrete_operand_and_predicate_mutations_precede_emitter_mutation() {
        static READ_SYSTEM_REGISTER: SemProgram = SemProgram::new(
            1,
            &[ReadOp {
                dst: 0,
                op: 0,
                w: ImmExpr::Lit(16),
            }],
        );
        static WRITE_IMMEDIATE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(16),
                },
                WriteOp { op: 0, src: 0 },
            ],
        );
        static ADDRESS_OF_IMMEDIATE: SemProgram = SemProgram::new(1, &[EffAddr { dst: 0, op: 0 }]);
        static MEMORY_PART_OF_IMMEDIATE: SemProgram =
            SemProgram::new(1, &[MemBase { dst: 0, op: 0 }]);
        static IMMEDIATE_OF_REGISTER: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::ImmOfOperand(0),
                w: ImmExpr::Lit(64),
            }],
        );
        static SYSTEM_SELECTOR_OF_IMMEDIATE: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::SystemRegisterSelectorOfOperand(0),
                w: ImmExpr::Lit(16),
            }],
        );
        static WIDE_IMMEDIATE_VALUE: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::ImmOfOperand(0),
                w: ImmExpr::Lit(64),
            }],
        );
        static INVALID_PREDICATE_BIT: SemProgram = SemProgram::new(
            0,
            &[StaticIf {
                pred: BuildPred::OperandImmBit { op: 0, bit: 512 },
                then: &[],
                els: &[],
            }],
        );
        static PREDICATE_BIT_OUTSIDE_OPERAND: SemProgram = SemProgram::new(
            0,
            &[StaticIf {
                pred: BuildPred::OperandImmBit { op: 0, bit: 8 },
                then: &[],
                els: &[],
            }],
        );
        static APPLY_WRITEBACK: SemProgram = SemProgram::new(0, &[ApplyWriteback { op: 0 }]);

        let immediate = SingleOperandInsn {
            operand: OperandView::Immediate(crate::DecodedImmediate::try_from_u64(0, 16).unwrap()),
        };
        let register = SingleOperandInsn {
            operand: OperandView::Register(crate::RegisterDesc::physical(1, u8::MAX, 64)),
        };
        let system_register = SingleOperandInsn {
            operand: OperandView::SystemRegister(
                crate::SystemRegisterSelector::try_new(TEST_MANIFEST.id, 0x1234, 16).unwrap(),
            ),
        };
        let wide_immediate = ImmediateInsn {
            immediate: crate::DecodedImmediate::try_from_limbs(80, &[1, 0]).unwrap(),
        };
        let narrow_immediate = ImmediateInsn {
            immediate: crate::DecodedImmediate::try_from_u64(0, 8).unwrap(),
        };

        assert_rejected_for_insn_without_emission(
            "system register passed to generic ReadOp",
            &READ_SYSTEM_REGISTER,
            &system_register,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::ExpectedReadableOperand { operand: 0 }
                )
            },
        );
        assert_rejected_for_insn_without_emission(
            "immediate passed to WriteOp",
            &WRITE_IMMEDIATE,
            &immediate,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::ExpectedWritableOperand { operand: 0 }
                )
            },
        );
        assert_rejected_for_insn_without_emission(
            "immediate passed to EffAddr",
            &ADDRESS_OF_IMMEDIATE,
            &immediate,
            |kind| matches!(kind, VerifyErrorKind::ExpectedAddressOperand { operand: 0 }),
        );
        assert_rejected_for_insn_without_emission(
            "immediate passed to MemBase",
            &MEMORY_PART_OF_IMMEDIATE,
            &immediate,
            |kind| matches!(kind, VerifyErrorKind::ExpectedMemoryOperand { operand: 0 }),
        );
        assert_rejected_for_insn_without_emission(
            "register passed to immediate expression",
            &IMMEDIATE_OF_REGISTER,
            &register,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::ExpectedImmediateOperand { operand: 0 }
                )
            },
        );
        assert_rejected_for_insn_without_emission(
            "immediate passed to system-register expression",
            &SYSTEM_SELECTOR_OF_IMMEDIATE,
            &immediate,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::ExpectedSystemRegisterOperand { operand: 0 }
                )
            },
        );
        assert_rejected_for_insn_without_emission(
            "wide immediate projected into the scalar expression domain",
            &WIDE_IMMEDIATE_VALUE,
            &wide_immediate,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::ImmediateOperandTooWide {
                        operand: 0,
                        bits: 80,
                        maximum: 64
                    }
                )
            },
        );
        assert_rejected_for_insn_without_emission(
            "predicate bit exceeds the architecture-neutral immediate domain",
            &INVALID_PREDICATE_BIT,
            &narrow_immediate,
            |kind| matches!(kind, VerifyErrorKind::InvalidPredicateBit { bit: 512 }),
        );
        assert_rejected_for_insn_without_emission(
            "predicate bit exceeds the concrete operand width",
            &PREDICATE_BIT_OUTSIDE_OPERAND,
            &narrow_immediate,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::PredicateBitOutsideOperand {
                        operand: 0,
                        bit: 8,
                        operand_bits: 8
                    }
                )
            },
        );

        let malformed_writeback = SingleOperandInsn {
            operand: OperandView::Memory(crate::MemoryView {
                base: None,
                index: None,
                index_signed: false,
                displacement: 4,
                size_bits: 64,
                segment: None,
                writeback: crate::Writeback::Pre,
                space: crate::AddrSpace::Data,
            }),
        };
        let errors = APPLY_WRITEBACK
            .verify_for_insn(&malformed_writeback, &SemEntry::nop("MUTATION"))
            .expect_err("writeback without a base must fail the verifier rule");
        assert!(errors.contains(|kind| {
            matches!(kind, VerifyErrorKind::WritebackRequiresBase { operand: 0 })
        }));

        let mut emitter = CountingEmitter::default();
        let mut state = crate::NoState;
        let result = {
            let mut ctx = crate::LiftCtx {
                emitter: &mut emitter,
                arch: &TEST_MANIFEST,
                mode: crate::CpuMode::new(0),
                profile: crate::ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: crate::BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::vm::run_checked(
                &APPLY_WRITEBACK,
                &mut ctx,
                &malformed_writeback,
                &SemEntry::nop("MUTATION"),
            )
        };
        assert!(matches!(
            result,
            Err(crate::LiftError::MalformedDecodedInput(
                crate::MalformedDecodedInput::WritebackRequiresBase { operand: 0 }
            ))
        ));
        assert_eq!(emitter.calls, 0);
        assert_eq!(emitter.instruction_boundaries, 0);
    }

    #[test]
    fn expression_output_and_bounded_structure_mutations_precede_emission() {
        static MAX: ImmExpr = ImmExpr::Lit(i64::MAX);
        static ONE: ImmExpr = ImmExpr::Lit(1);
        static SIXTY_FOUR: ImmExpr = ImmExpr::Lit(64);
        static OVERFLOW: ImmExpr = ImmExpr::Add(&MAX, &ONE);
        static INVALID_SHIFT: ImmExpr = ImmExpr::Shl(&ONE, &SIXTY_FOUR);
        static OVERFLOWING_EXPRESSION: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::Lit(0),
                w: OVERFLOW,
            }],
        );
        static INVALID_SHIFT_EXPRESSION: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::Lit(0),
                w: INVALID_SHIFT,
            }],
        );
        static INVALID_WIDTH: SemProgram = SemProgram::new(
            1,
            &[Const {
                dst: 0,
                val: ImmExpr::Lit(0),
                w: ImmExpr::Lit(0),
            }],
        );
        static INVALID_COUNT: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: ImmExpr::Lit(8),
                    lanes: ImmExpr::Lit(0),
                },
            ],
        );
        static READ_BEFORE_DEFINITION: SemProgram = SemProgram::new(
            1,
            &[WriteFlag {
                flag: crate::Flag::Zero,
                src: 0,
            }],
        );

        static DUPLICATE_DSTS: &[Slot] = &[0, 0];
        static DUPLICATE_OUTPUT: SemProgram = SemProgram::new(
            1,
            &[Intrinsic {
                dsts: DUPLICATE_DSTS,
                name: "mutation.outputs",
                args: &[],
                w: ImmExpr::Lit(8),
                clobbers: &[],
                volatile: false,
            }],
        );
        static EMPTY_INTRINSIC_NAME: SemProgram = SemProgram::new(
            0,
            &[Intrinsic {
                dsts: &[],
                name: "",
                args: &[],
                w: ImmExpr::Lit(8),
                clobbers: &[],
                volatile: false,
            }],
        );
        static COINCIDENT_FP_OUTPUTS: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(32),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(32),
                },
                FpBinOpEx {
                    dst: 2,
                    status: Some(2),
                    op: crate::FpOp::Add,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(32),
                    round: crate::RoundSrc::Static(crate::RoundMode::Nearest),
                },
            ],
        );
        static INVALID_CHOICE: SemProgram = SemProgram::new(
            1,
            &[Choice {
                dst: 0,
                w: ImmExpr::Lit(8),
                request: ChoiceTemplate::new(
                    ChoiceKind::ImplementationDefined,
                    ChoiceScope::MachineProfile,
                    None,
                    ChoiceDomain::Any,
                ),
            }],
        );
        static INVALID_OPAQUE: SemProgram = SemProgram::new(
            0,
            &[OpaqueIntrinsic {
                dsts: &[],
                args: &[],
                w: ImmExpr::Lit(8),
                descriptor: crate::OpaqueIntrinsicTemplateRef::Borrowed(
                    crate::OpaqueIntrinsicSpecRef::pure(""),
                ),
            }],
        );

        static EMPTY_LOOKUP: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Lut {
                    dst: 1,
                    idx: 0,
                    table: &[],
                    elem_bits: ImmExpr::Lit(8),
                },
            ],
        );
        static NON_POWER_OF_TWO_LOOKUP: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Lut {
                    dst: 1,
                    idx: 0,
                    table: &[0, 1, 2],
                    elem_bits: ImmExpr::Lit(8),
                },
            ],
        );
        static EMPTY_SHUFFLE: SemProgram = SemProgram::new(
            3,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                VShuffle {
                    dst: 2,
                    a: 0,
                    b: 1,
                    mask: &[],
                },
            ],
        );
        static BAD_VECTOR_EXTENT: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(12),
                },
                VExtract {
                    dst: 1,
                    vec: 0,
                    lane: ImmExpr::Lit(0),
                    elem_bits: ImmExpr::Lit(8),
                },
            ],
        );

        static EMPTY_INDEXED_BANK: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                ReadReg {
                    dst: 1,
                    reg: RegRef::Indexed {
                        base: crate::RegisterId::physical(0, u8::MAX),
                        index: 0,
                        count: 0,
                        index_bits: 1,
                    },
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static INVALID_INDEX_WIDTH: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                ReadReg {
                    dst: 1,
                    reg: RegRef::Indexed {
                        base: crate::RegisterId::physical(0, u8::MAX),
                        index: 0,
                        count: 1,
                        index_bits: 0,
                    },
                    w: ImmExpr::Lit(64),
                },
            ],
        );
        static OVERFLOWING_INDEXED_BANK: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                ReadReg {
                    dst: 1,
                    reg: RegRef::Indexed {
                        base: crate::RegisterId::physical(u32::MAX, u8::MAX),
                        index: 0,
                        count: 2,
                        index_bits: 1,
                    },
                    w: ImmExpr::Lit(64),
                },
            ],
        );

        assert_rejected_without_emission(
            "overflowing immediate expression",
            &OVERFLOWING_EXPRESSION,
            |kind| matches!(kind, VerifyErrorKind::ImmediateOverflow { .. }),
        );
        assert_rejected_without_emission(
            "invalid immediate shift",
            &INVALID_SHIFT_EXPRESSION,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::InvalidImmediateShift { shift: 64, .. }
                )
            },
        );
        assert_rejected_without_emission("zero value width", &INVALID_WIDTH, |kind| {
            matches!(kind, VerifyErrorKind::InvalidWidth { value: 0, .. })
        });
        assert_rejected_without_emission("zero vector count", &INVALID_COUNT, |kind| {
            matches!(kind, VerifyErrorKind::InvalidCount { value: 0, .. })
        });
        assert_rejected_without_emission(
            "read before definition",
            &READ_BEFORE_DEFINITION,
            |kind| matches!(kind, VerifyErrorKind::ReadBeforeDefinition { slot: 0 }),
        );
        assert_rejected_without_emission("duplicate output slot", &DUPLICATE_OUTPUT, |kind| {
            matches!(kind, VerifyErrorKind::DuplicateOutputSlot { slot: 0 })
        });
        assert_rejected_without_emission(
            "empty compatibility intrinsic identity",
            &EMPTY_INTRINSIC_NAME,
            |kind| matches!(kind, VerifyErrorKind::EmptyIntrinsicName),
        );
        assert_rejected_without_emission(
            "coincident multi-output slots",
            &COINCIDENT_FP_OUTPUTS,
            |kind| matches!(kind, VerifyErrorKind::CoincidentOutputs { slot: 2, .. }),
        );
        assert_rejected_without_emission("invalid choice contract", &INVALID_CHOICE, |kind| {
            matches!(kind, VerifyErrorKind::InvalidChoice { .. })
        });
        assert_rejected_without_emission(
            "invalid structured opaque contract",
            &INVALID_OPAQUE,
            |kind| matches!(kind, VerifyErrorKind::InvalidOpaqueIntrinsic { .. }),
        );
        assert_rejected_without_emission("empty lookup table", &EMPTY_LOOKUP, |kind| {
            matches!(kind, VerifyErrorKind::EmptyLookupTable)
        });
        assert_rejected_without_emission(
            "non-power-of-two lookup table",
            &NON_POWER_OF_TWO_LOOKUP,
            |kind| matches!(kind, VerifyErrorKind::NonPowerOfTwoLookupTable { len: 3 }),
        );
        assert_rejected_without_emission("empty shuffle mask", &EMPTY_SHUFFLE, |kind| {
            matches!(kind, VerifyErrorKind::EmptyShuffleMask)
        });
        assert_rejected_without_emission(
            "non-integral vector extent",
            &BAD_VECTOR_EXTENT,
            |kind| matches!(kind, VerifyErrorKind::VectorExtentMismatch { .. }),
        );
        assert_rejected_without_emission(
            "empty indexed register bank",
            &EMPTY_INDEXED_BANK,
            |kind| matches!(kind, VerifyErrorKind::EmptyIndexedRegisterBank),
        );
        assert_rejected_without_emission(
            "zero indexed selector width",
            &INVALID_INDEX_WIDTH,
            |kind| matches!(kind, VerifyErrorKind::InvalidIndexWidth { bits: 0 }),
        );
        assert_rejected_without_emission(
            "overflowing indexed register identity",
            &OVERFLOWING_INDEXED_BANK,
            |kind| matches!(kind, VerifyErrorKind::IndexedRegisterBankOverflow),
        );
    }

    #[test]
    fn control_shape_mutations_precede_emitter_mutation() {
        static MISSING_CALL_LINK_WRITE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpecRef::Call {
                    target: TargetSpecRef::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        static CALL_LINK_PROVENANCE_MISMATCH: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0x3000),
                    w: ImmExpr::Lit(64),
                },
                Store { addr: 1, src: 0 },
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(7),
                    w: ImmExpr::Lit(64),
                },
                Return(EffectSpecRef::Call {
                    target: TargetSpecRef::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeTransfer,
                }),
            ],
        );
        static INVALID_CALL_LINK_TIMING: SemProgram = SemProgram::new(
            2,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::NextAddr,
                    w: ImmExpr::Lit(64),
                },
                Const {
                    dst: 1,
                    val: ImmExpr::Lit(0x3000),
                    w: ImmExpr::Lit(64),
                },
                Store { addr: 1, src: 0 },
                Return(EffectSpecRef::Call {
                    target: TargetSpecRef::Direct(ImmExpr::Lit(0x2000)),
                    link: 0,
                    timing: crate::LinkTiming::BeforeDelaySlots,
                }),
            ],
        );

        static EMPTY_SWITCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Return(EffectSpecRef::Switch {
                    value: 0,
                    cases: &[],
                    default: ImmExpr::Lit(0x2000),
                }),
            ],
        );
        static DUPLICATE_CASES: &[crate::ControlCaseSpec] = &[
            crate::ControlCaseSpec::u64(1, 8, ImmExpr::Lit(0x2000)),
            crate::ControlCaseSpec::u64(1, 8, ImmExpr::Lit(0x3000)),
        ];
        static DUPLICATE_SWITCH_CASE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Return(EffectSpecRef::Switch {
                    value: 0,
                    cases: DUPLICATE_CASES,
                    default: ImmExpr::Lit(0x4000),
                }),
            ],
        );
        static WIDE_CASE: &[crate::ControlCaseSpec] =
            &[crate::ControlCaseSpec::u64(1, 16, ImmExpr::Lit(0x2000))];
        static SWITCH_CASE_WIDTH_MISMATCH: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(8),
                },
                Return(EffectSpecRef::Switch {
                    value: 0,
                    cases: WIDE_CASE,
                    default: ImmExpr::Lit(0x3000),
                }),
            ],
        );
        static ZERO_512: &[u64] = &[0; 8];
        static RESOURCE_HEAVY_CASE: &[crate::ControlCaseSpec] = &[crate::ControlCaseSpec::limbs(
            512,
            ZERO_512,
            ImmExpr::Lit(0x2000),
        )];
        static INVALID_CONTROL_CASE: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(512),
                },
                Return(EffectSpecRef::Switch {
                    value: 0,
                    cases: RESOURCE_HEAVY_CASE,
                    default: ImmExpr::Lit(0x3000),
                }),
            ],
        );
        static INVALID_TRAP_PAYLOAD: SemProgram = SemProgram::new(
            0,
            &[Return(EffectSpecRef::Trap {
                kind: crate::FaultKind::software("mutation.trap"),
                payload: crate::TrapPayloadSpec::implicit(
                    crate::TrapImmediateRole::Vector,
                    0x100,
                    8,
                ),
            })],
        );
        static ANNUL_WITHOUT_DELAY_SLOT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Branch {
                    cond: 0,
                    taken: TargetSpecRef::Direct(ImmExpr::Lit(0x2000)),
                    delay_slots: 0,
                    annul: crate::AnnulRule::AnnulIfNotTaken,
                }),
            ],
        );

        assert_rejected_without_emission(
            "missing call link write",
            &MISSING_CALL_LINK_WRITE,
            |kind| matches!(kind, VerifyErrorKind::CallLinkWriteCount { writes: 0, .. }),
        );
        assert_rejected_without_emission(
            "call link redefined after its architectural write",
            &CALL_LINK_PROVENANCE_MISMATCH,
            |kind| matches!(kind, VerifyErrorKind::CallLinkProvenanceMismatch { .. }),
        );
        assert_rejected_without_emission(
            "legacy call terminal with delay-slot link timing",
            &INVALID_CALL_LINK_TIMING,
            |kind| matches!(kind, VerifyErrorKind::InvalidCallLinkTiming { .. }),
        );
        assert_rejected_without_emission("empty switch cases", &EMPTY_SWITCH, |kind| {
            matches!(kind, VerifyErrorKind::EmptySwitchCases)
        });
        assert_rejected_without_emission("duplicate switch case", &DUPLICATE_SWITCH_CASE, |kind| {
            matches!(kind, VerifyErrorKind::DuplicateSwitchCase { .. })
        });
        assert_rejected_without_emission(
            "switch selector/case width mismatch",
            &SWITCH_CASE_WIDTH_MISMATCH,
            |kind| matches!(kind, VerifyErrorKind::SwitchCaseWidthMismatch { .. }),
        );

        let limits = crate::ResourceLimits {
            input_bytes: 8,
            ..crate::ResourceLimits::STANDARD
        };
        let insn = DummyInsn {
            operand_count: 0,
            vector_shape: None,
        };
        assert_rejected_with_limits_without_emission(
            "switch case violating caller materialization limits",
            &INVALID_CONTROL_CASE,
            &insn,
            &limits,
            |kind| matches!(kind, VerifyErrorKind::InvalidControlCase { index: 0, .. }),
        );
        assert_rejected_without_emission("invalid trap payload", &INVALID_TRAP_PAYLOAD, |kind| {
            matches!(kind, VerifyErrorKind::InvalidTrapPayload { .. })
        });
        assert_rejected_without_emission(
            "annul rule without a delay slot",
            &ANNUL_WITHOUT_DELAY_SLOT,
            |kind| matches!(kind, VerifyErrorKind::AnnulWithoutDelaySlot),
        );
    }

    #[test]
    fn transaction_identity_and_recursive_mutations_are_rejected_at_admission() {
        static DUPLICATE_TRANSACTION: SemProgram = SemProgram::new(
            0,
            &[
                Transaction {
                    model: TransactionModel::Restartable,
                },
                Transaction {
                    model: TransactionModel::Progressive,
                },
            ],
        );
        static DUPLICATE_PROGRESS: SemProgram = SemProgram::new(
            0,
            &[
                Progress {
                    model: ProgressModel::Exact,
                },
                Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
            ],
        );
        static TRANSACTION_AFTER_PROGRESS: SemProgram = SemProgram::new(
            0,
            &[
                Progress {
                    model: ProgressModel::Exact,
                },
                Transaction {
                    model: TransactionModel::Restartable,
                },
            ],
        );
        static METADATA_AFTER_EFFECT: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                WriteFlag {
                    flag: crate::Flag::Zero,
                    src: 0,
                },
                Transaction {
                    model: TransactionModel::Restartable,
                },
            ],
        );
        static LOOP_METADATA: &[MicroOp] = &[Progress {
            model: ProgressModel::Exact,
        }];
        static METADATA_INSIDE_LOOP: SemProgram = SemProgram::new(
            0,
            &[Unroll {
                count: ImmExpr::Lit(1),
                body: LOOP_METADATA,
            }],
        );
        static CANONICAL_WITHOUT_PROGRESSIVE: SemProgram = SemProgram::new(
            0,
            &[Progress {
                model: ProgressModel::CanonicalPrefix,
            }],
        );
        static EMPTY_COMMIT: SemProgram = SemProgram::new(0, &[Commit]);
        static PROGRESSIVE: &[MicroOp] = &[Transaction {
            model: TransactionModel::Progressive,
        }];
        static RESTARTABLE: &[MicroOp] = &[Transaction {
            model: TransactionModel::Restartable,
        }];
        static DIVERGENT_METADATA: SemProgram = SemProgram::new(
            0,
            &[StaticIf {
                pred: BuildPred::OperandCountGe(1),
                then: PROGRESSIVE,
                els: RESTARTABLE,
            }],
        );

        static INVALID_IDENTITY: SemProgram = SemProgram::new(0, &[]).with_identity("");
        static EMPTY_REPEAT_CHILD: SemProgram = SemProgram::new(0, &[]);
        static RECURSIVE_PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                Return(EffectSpecRef::Rep {
                    cond: 0,
                    body: &RECURSIVE_PROGRAM,
                    latch: &EMPTY_REPEAT_CHILD,
                }),
            ],
        );

        assert_rejected_without_emission(
            "duplicate transaction declaration",
            &DUPLICATE_TRANSACTION,
            |kind| matches!(kind, VerifyErrorKind::DuplicateTransactionModel),
        );
        assert_rejected_without_emission(
            "duplicate progress declaration",
            &DUPLICATE_PROGRESS,
            |kind| matches!(kind, VerifyErrorKind::DuplicateProgressModel),
        );
        assert_rejected_without_emission(
            "transaction declaration after progress",
            &TRANSACTION_AFTER_PROGRESS,
            |kind| matches!(kind, VerifyErrorKind::TransactionModelAfterProgressModel),
        );
        assert_rejected_without_emission(
            "metadata after an observable effect",
            &METADATA_AFTER_EFFECT,
            |kind| matches!(kind, VerifyErrorKind::MetadataAfterObservableEffect { .. }),
        );
        assert_rejected_without_emission("metadata inside a loop", &METADATA_INSIDE_LOOP, |kind| {
            matches!(kind, VerifyErrorKind::MetadataInsideLoop { .. })
        });
        assert_rejected_without_emission(
            "canonical prefix without a progressive transaction",
            &CANONICAL_WITHOUT_PROGRESSIVE,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::CanonicalPrefixRequiresProgressiveTransaction
                )
            },
        );
        assert_rejected_without_emission("commit without pending effects", &EMPTY_COMMIT, |kind| {
            matches!(kind, VerifyErrorKind::CommitWithoutPendingEffects)
        });

        // A concrete instruction specializes this guard to one coherent arm.
        // Generic authored-program admission must still reject the definition
        // before an emitter is involved in any execution attempt.
        let errors = DIVERGENT_METADATA
            .verify()
            .expect_err("generic paths must agree on region metadata");
        assert!(errors
            .contains(|kind| { matches!(kind, VerifyErrorKind::DivergentTransactionMetadata) }));

        assert_rejected_without_emission(
            "empty semantic program identity",
            &INVALID_IDENTITY,
            |kind| matches!(kind, VerifyErrorKind::InvalidSemanticProgramIdentity { .. }),
        );
        assert_rejected_without_emission(
            "recursive semantic program reference",
            &RECURSIVE_PROGRAM,
            |kind| matches!(kind, VerifyErrorKind::RecursiveProgramReference),
        );
    }

    #[test]
    fn compound_partition_mutations_are_rejected_before_emission() {
        static OPS: &[MicroOp] = &[
            Const {
                dst: 0,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(8),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(2),
                w: ImmExpr::Lit(8),
            },
            Const {
                dst: 2,
                val: ImmExpr::Lit(3),
                w: ImmExpr::Lit(8),
            },
        ];
        static ONE_MEMBER: &[crate::CompoundMemberSpec] = &[crate::CompoundMemberSpec::new(
            crate::CompoundMemberRole::Completion,
            0,
            2,
        )];
        static INVALID_RANGE: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 3),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 4, 4),
        ];
        static GAP: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 0),
            crate::CompoundMemberSpec::new(
                crate::CompoundMemberRole::MemoryAccess { index: 0 },
                2,
                2,
            ),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 3, 3),
        ];
        static DUPLICATE_ROLE: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 0),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 1, 1),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 2, 2),
        ];
        static EARLY_COMPLETION: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 0, 0),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 1, 2),
        ];
        static MISSING_COMPLETION: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 0),
            crate::CompoundMemberSpec::new(
                crate::CompoundMemberRole::MemoryAccess { index: 0 },
                1,
                2,
            ),
        ];
        static INCOMPLETE_PARTITION: &[crate::CompoundMemberSpec] = &[
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Operation { index: 0 }, 0, 0),
            crate::CompoundMemberSpec::new(crate::CompoundMemberRole::Completion, 1, 1),
        ];

        static TOO_SMALL: SemProgram = SemProgram::new(3, OPS).with_compound_members(ONE_MEMBER);
        static OUT_OF_BOUNDS: SemProgram =
            SemProgram::new(3, OPS).with_compound_members(INVALID_RANGE);
        static NON_CONTIGUOUS: SemProgram = SemProgram::new(3, OPS).with_compound_members(GAP);
        static DUPLICATE: SemProgram =
            SemProgram::new(3, OPS).with_compound_members(DUPLICATE_ROLE);
        static COMPLETION_FIRST: SemProgram =
            SemProgram::new(3, OPS).with_compound_members(EARLY_COMPLETION);
        static NO_COMPLETION: SemProgram =
            SemProgram::new(3, OPS).with_compound_members(MISSING_COMPLETION);
        static DOES_NOT_COVER_PROGRAM: SemProgram =
            SemProgram::new(3, OPS).with_compound_members(INCOMPLETE_PARTITION);

        assert_rejected_without_emission("single compound member", &TOO_SMALL, |kind| {
            matches!(kind, VerifyErrorKind::CompoundMemberCount { members: 1 })
        });
        assert_rejected_without_emission(
            "compound range past the program",
            &OUT_OF_BOUNDS,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::InvalidCompoundMemberRange { member: 0, .. }
                )
            },
        );
        assert_rejected_without_emission("compound partition gap", &NON_CONTIGUOUS, |kind| {
            matches!(
                kind,
                VerifyErrorKind::NonCanonicalCompoundPartition { member: 1, .. }
            )
        });
        assert_rejected_without_emission("duplicate compound role", &DUPLICATE, |kind| {
            matches!(
                kind,
                VerifyErrorKind::DuplicateCompoundMemberRole { member: 1, .. }
            )
        });
        assert_rejected_without_emission(
            "completion before final member",
            &COMPLETION_FIRST,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::CompoundCompletionNotLast { member: 0 }
                )
            },
        );
        assert_rejected_without_emission("compound without completion", &NO_COMPLETION, |kind| {
            matches!(kind, VerifyErrorKind::MissingCompoundCompletion)
        });
        assert_rejected_without_emission(
            "compound partition omits trailing ops",
            &DOES_NOT_COVER_PROGRAM,
            |kind| {
                matches!(
                    kind,
                    VerifyErrorKind::NonCanonicalCompoundPartition { member: 2, .. }
                )
            },
        );
    }

    #[derive(Clone)]
    struct VectorTableInsn {
        operands: Vec<OperandView>,
        shape: Option<(u16, u16)>,
    }

    impl InsnView for VectorTableInsn {
        fn operand_count(&self) -> usize {
            self.operands.len()
        }

        fn operand(&self, index: usize) -> OperandView {
            self.operands[index].clone()
        }

        fn operand_width(&self) -> u16 {
            128
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            4
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1004
        }

        fn vector_shape(&self) -> Option<(u16, u16)> {
            self.shape
        }
    }

    #[test]
    fn vector_table_lookup_rejects_malformed_shapes_before_execution() {
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[
                VectorTableLookup {
                    dst: 0,
                    table: 1,
                    indices: 2,
                    preserve_out_of_range: false,
                },
                Return(EffectSpecRef::FallThrough),
            ],
        );
        let register = |number, bits| crate::RegisterDesc::physical(number, u8::MAX, bits);
        let instruction =
            |destination_bits, table_bits: &[u16], index_bits, shape| VectorTableInsn {
                operands: vec![
                    OperandView::Register(register(0, destination_bits)),
                    OperandView::MultiReg(
                        table_bits
                            .iter()
                            .copied()
                            .enumerate()
                            .map(|(index, bits)| register(1 + index as u32, bits))
                            .collect(),
                    ),
                    OperandView::Register(register(8, index_bits)),
                ],
                shape,
            };
        let entry = SemEntry::native("TBL").program(&PROGRAM);

        PROGRAM
            .verify_for_insn(
                &instruction(128, &[128, 128, 128, 128], 128, Some((8, 16))),
                &entry,
            )
            .expect("the complete fixed-width shape verifies");

        let cases = [
            instruction(64, &[128], 128, Some((8, 8))),
            instruction(128, &[128], 64, Some((8, 8))),
            instruction(128, &[64], 128, Some((8, 8))),
            instruction(128, &[], 128, Some((8, 8))),
            instruction(128, &[128, 128, 128, 128, 128], 128, Some((8, 16))),
            instruction(128, &[128], 128, Some((16, 8))),
            instruction(128, &[128], 128, Some((8, 4))),
            instruction(128, &[128], 128, None),
        ];
        for malformed in cases {
            let errors = PROGRAM
                .verify_for_insn(&malformed, &entry)
                .expect_err("malformed table lookup must fail before execution");
            assert!(errors.contains(|kind| {
                matches!(
                    kind,
                    VerifyErrorKind::InvalidWidth { .. } | VerifyErrorKind::InvalidCount { .. }
                )
            }));
        }
    }

    struct SystemRegisterInsn;

    impl InsnView for SystemRegisterInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            OperandView::SystemRegister(
                crate::SystemRegisterSelector::try_new(crate::Architecture::ARM64, 0xda10, 16)
                    .unwrap(),
            )
        }

        fn operand_width(&self) -> u16 {
            64
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1001
        }
    }

    struct ImmediateInsn {
        immediate: crate::DecodedImmediate,
    }

    impl InsnView for ImmediateInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            OperandView::Immediate(self.immediate.clone())
        }

        fn operand_width(&self) -> u16 {
            self.immediate.bits()
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1001
        }
    }

    struct SingleOperandInsn {
        operand: OperandView,
    }

    impl InsnView for SingleOperandInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            self.operand.clone()
        }

        fn operand_width(&self) -> u16 {
            operand_view_bits(self.operand.clone())
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1001
        }
    }

    struct DummyInsn {
        operand_count: usize,
        vector_shape: Option<(u16, u16)>,
    }

    impl InsnView for DummyInsn {
        fn operand_count(&self) -> usize {
            self.operand_count
        }

        fn operand(&self, _i: usize) -> OperandView {
            OperandView::Immediate(crate::DecodedImmediate::try_from_u64(0, 16).unwrap())
        }

        fn operand_width(&self) -> u16 {
            64
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn vector_shape(&self) -> Option<(u16, u16)> {
            self.vector_shape
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1001
        }

        fn predicate(&self) -> Option<Cond> {
            None
        }
    }
    #[test]
    fn dynamic_divisor_bounds_and_narrow_register_indices_are_proved() {
        let ops = [
            Choice {
                dst: 0,
                w: ImmExpr::Lit(64),
                request: ChoiceTemplate::unspecified(),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(128),
                w: ImmExpr::Lit(64),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::UMax,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(64),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(256),
                w: ImmExpr::Lit(64),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::UMin,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(64),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(16),
                w: ImmExpr::Lit(64),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::UDiv,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(64),
            },
            Choice {
                dst: 1,
                w: ImmExpr::Lit(64),
                request: ChoiceTemplate::unspecified(),
            },
            BinOp {
                dst: 2,
                op: crate::BinOp::URem,
                a: 1,
                b: 0,
                w: ImmExpr::Lit(64),
            },
            ReadReg {
                dst: 3,
                reg: RegRef::Indexed {
                    base: crate::RegisterId::physical(0, 9),
                    index: 2,
                    count: 16,
                    index_bits: 64,
                },
                w: ImmExpr::Lit(64),
            },
        ];
        let program = SemProgram::new(4, Box::leak(Box::new(ops)));
        assert!(program.verify().unwrap().obligations.is_empty());
        let ops = [
            Choice {
                dst: 0,
                w: ImmExpr::Lit(8),
                request: ChoiceTemplate::unspecified(),
            },
            ReadReg {
                dst: 1,
                reg: RegRef::Indexed {
                    base: crate::RegisterId::physical(0, 9),
                    index: 0,
                    count: 256,
                    index_bits: 8,
                },
                w: ImmExpr::Lit(2048),
            },
            Snapshot {
                dst: 2,
                a: 1,
                w: ImmExpr::Lit(2048),
            },
        ];
        assert!(SemProgram::new(3, Box::leak(Box::new(ops)))
            .verify()
            .unwrap()
            .obligations
            .is_empty());
    }
    #[test]
    fn subtracting_from_an_unbounded_value_cannot_prove_a_safe_shift() {
        let ops = [
            Choice {
                dst: 0,
                w: ImmExpr::Lit(512),
                request: ChoiceTemplate::unspecified(),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(512),
                w: ImmExpr::Lit(512),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::UMax,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(512),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(512),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::Sub,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(512),
            },
            BinOp {
                dst: 2,
                op: crate::BinOp::Shl,
                a: 1,
                b: 0,
                w: ImmExpr::Lit(512),
            },
        ];
        let program = SemProgram::new(3, Box::leak(Box::new(ops)));
        assert!(program
            .verify()
            .unwrap()
            .obligations
            .iter()
            .any(|o| o.requirement == PartialOpRequirement::ShiftCountBelowWidth));
    }

    #[test]
    fn truncation_cannot_preserve_a_nonzero_proof_across_possible_wrap() {
        let ops = [
            Choice {
                dst: 0,
                w: ImmExpr::Lit(64),
                request: ChoiceTemplate::unspecified(),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(64),
            },
            BinOp {
                dst: 0,
                op: crate::BinOp::UMax,
                a: 0,
                b: 1,
                w: ImmExpr::Lit(64),
            },
            Trunc {
                dst: 0,
                a: 0,
                w: ImmExpr::Lit(8),
            },
            Const {
                dst: 1,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(8),
            },
            BinOp {
                dst: 2,
                op: crate::BinOp::URem,
                a: 1,
                b: 0,
                w: ImmExpr::Lit(8),
            },
        ];
        assert!(SemProgram::new(3, Box::leak(Box::new(ops)))
            .verify()
            .unwrap()
            .obligations
            .iter()
            .any(|o| o.requirement == PartialOpRequirement::NonZeroDivisor));
    }
    #[test]
    fn constant_and_extension_proofs_use_the_actual_bitvector_value() {
        let c = scalar_from_const(300, ValueWidth::Concrete(8));
        assert_eq!(c.exact, Some(44));
        assert_eq!(
            transfer_binop(
                crate::BinOp::UDiv,
                &c,
                &scalar_from_const(3, ValueWidth::Concrete(8)),
                ValueWidth::Concrete(8)
            )
            .exact,
            Some(14)
        );
        let minus = scalar_from_const(-1, ValueWidth::Concrete(8));
        let unsigned = transfer_conversion(
            &minus,
            ValueWidth::Concrete(8),
            ValueWidth::Concrete(64),
            false,
            false,
        );
        assert_eq!(unsigned.exact, Some(255));
        assert!(!unsigned.is_minus_one);
        let signed = transfer_conversion(
            &minus,
            ValueWidth::Concrete(8),
            ValueWidth::Concrete(64),
            true,
            false,
        );
        assert_eq!(signed.exact, Some(-1));
        assert!(signed.is_minus_one);
    }

    #[test]
    fn decoded_parent_reads_cannot_misdeclare_their_result_width() {
        const PARENT: RegRef = RegRef::DecodedOperand {
            operand: 0,
            parent_bits: 2048,
            extension: crate::FormRegisterWriteExtension::Preserve,
        };
        static BAD: SemProgram = SemProgram::new(
            1,
            &[MicroOpRef::ReadReg {
                dst: 0,
                reg: PARENT,
                w: crate::vm::ImmExprRef::Lit(128),
            }],
        );
        assert!(verify_program(&BAD).unwrap_err().contains(|kind| matches!(
            kind,
            VerifyErrorKind::WidthMismatch {
                operation: "ReadReg",
                expected: 2048,
                actual: 128,
                ..
            }
        )));
        static GOOD: SemProgram = SemProgram::new(
            1,
            &[MicroOpRef::ReadReg {
                dst: 0,
                reg: PARENT,
                w: crate::vm::ImmExprRef::Lit(2048),
            }],
        );
        verify_program(&GOOD).unwrap();
    }
}
