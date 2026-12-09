//! Conservative static effect inference for authored semantic programs.
//!
//! This module deliberately summarizes the semantic-program vocabulary rather
//! than a target IR.  Generic inference retains decoded-operand effects as
//! symbolic operand references; instruction-specialized inference resolves them
//! to register, flag, memory, and control effects.  `unknown_dimensions` is
//! reserved for contracts which really say "unknown" (most notably structured
//! opaque operations), not for ordinary operand parameterization.

use core::fmt;
use std::collections::{HashMap, HashSet};

use crate::decoder::{InsnView, RepPrefix};
use crate::dispatch::{OpKind, SemEntry};
use crate::emitter::{ProgressModel, TransactionModel};
use crate::fault::{FaultClass, FaultTrigger};
use crate::flags::{ArithKind, Flag, FlagDemand, FlagEffects};
use crate::manifest::FlagModel;
use crate::memory::{
    Atomicity, CompareExchangeFailureOrdering, FenceRequest, MayFaultPolicy, MemoryEventKind,
    MemoryOrdering, ReservationAction,
};
use crate::opaque::{
    OpaqueBitWidth, OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueFaultBehaviorRef,
    OpaqueIntrinsicSpec, OpaqueIntrinsicSpecRef, OpaqueIntrinsicTemplateRef, OpaqueMemoryBehavior,
    OpaqueMemoryBehaviorRef, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
};
use crate::operand::{MemoryView, OperandView, Writeback};
use crate::ops::{BinOp, CmpOp, UnOp};
use crate::register::{RegisterDesc, RegisterId, RegisterRole};
use crate::vm::{
    leaf_slots, op_address, BuildPred, CompareExchangeFailureOrderingSource, CondSrc,
    EffectSpecRef, FenceSpec, ImmExprRef, LeafEffect, LeafSlots, MemoryOrderingSource, MicroOpRef,
    RegRef, RoundSrc, SemProgramRef, Slot, TargetSpecRef,
};
use crate::{Cond, SemanticCoverage, VerifyErrors};

/// Effect dimensions whose contents may be explicitly unknown.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct EffectDimensions(u8);

impl EffectDimensions {
    pub const NONE: Self = Self(0);
    pub const REGISTERS: Self = Self(1 << 0);
    pub const FLAGS: Self = Self(1 << 1);
    pub const MEMORY: Self = Self(1 << 2);
    pub const CONTROL: Self = Self(1 << 3);
    pub const FAULTS: Self = Self(1 << 4);
    pub const ORDERING: Self = Self(1 << 5);
    pub const ALL: Self = Self((1 << 6) - 1);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl fmt::Debug for EffectDimensions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "EffectDimensions({:#x})", self.0)
    }
}

/// Whether an effect occurs for every represented form/path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EffectCertainty {
    Always,
    /// Guarded by a runtime predicate or loop execution.
    Conditional,
    /// Present only for some emit-time instruction specializations.
    FormDependent,
}

/// Width retained by effect inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramEffectWidth {
    Exact(u16),
    Range { min: u16, max: u16 },
    Dynamic,
}

/// A decoded operand action which generic inference intentionally leaves symbolic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramOperandEffect {
    pub operand: u8,
    pub kind: ProgramOperandEffectKind,
    pub certainty: EffectCertainty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramOperandEffectKind {
    ReadValue,
    WriteValue,
    ReadForMaskedMerge,
    ReadAddress,
    ApplyWriteback,
    ReadRegisterList,
    WriteRegisterList,
}

/// Architectural register storage selected by a program effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramRegisterTarget {
    Slice(RegisterDesc),
    Storage(RegisterId),
    IndexedBank {
        base: RegisterId,
        count: u16,
        width: ProgramEffectWidth,
    },
    StackPointer(ProgramEffectWidth),
    DecodedWriteMask(ProgramEffectWidth),
    DecodedOperand {
        operand: u8,
        width: ProgramEffectWidth,
        parent_bits: u16,
        extension: crate::FormRegisterWriteExtension,
    },
    AllRegisters,
    AllArchitecturalState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramRegisterEffectKind {
    Read,
    Write,
    Preserved,
    Undefined,
    ConservativeClobber,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramRegisterEffect {
    pub target: ProgramRegisterTarget,
    pub kind: ProgramRegisterEffectKind,
    pub certainty: EffectCertainty,
}

/// A conceptual flag or an opaque contract's concrete flag storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramFlagTarget {
    Conceptual(Flag),
    Storage(RegisterDesc),
    IndexedBank { base: RegisterId, count: u16 },
    AllFlags,
    AllArchitecturalState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramFlagEffectKind {
    Read,
    Write,
    Preserved,
    Undefined,
    ConservativeClobber,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramFlagEffect {
    pub target: ProgramFlagTarget,
    pub kind: ProgramFlagEffectKind,
    pub certainty: EffectCertainty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramMemorySource {
    ExplicitAddress,
    DecodedOperand(u8),
    StructuredOperand(u8),
    Opaque,
}

/// Ordering known statically or delegated to decoded instruction metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramMemoryOrdering {
    Explicit(MemoryOrdering),
    Instruction,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramFailureOrdering {
    NotApplicable,
    Explicit(CompareExchangeFailureOrdering),
    Instruction,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramMemoryEffect {
    pub source: ProgramMemorySource,
    pub kind: MemoryEventKind,
    pub width: ProgramEffectWidth,
    pub ordering: ProgramMemoryOrdering,
    pub failure_ordering: ProgramFailureOrdering,
    /// The authored compare-exchange requires the old value to be written on failure.
    pub writeback_on_failure: bool,
    /// Decoded AArch64 exclusion from the preceding reads of DMB LD/DSB LD.
    /// An unspecialized atomic program has no concrete register selection.
    pub aarch64_load_barrier_read_excluded: Option<bool>,
    /// Marks a decoded `LDNP` for policies modeling the instruction
    /// reference's direct read-to-read address-dependency exception.
    pub aarch64_non_temporal_pair_read: Option<bool>,
    pub atomicity: Atomicity,
    pub reservation: ReservationAction,
    pub may_fault: MayFaultPolicy,
    pub certainty: EffectCertainty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramControlEffect {
    FallThrough,
    DirectJump,
    IndirectJump,
    OperandSelectedJump,
    Branch,
    Call,
    Return,
    Repeat,
    LoopLatch,
    Switch,
    Stop,
    Trap,
    Fault,
    OpaqueFallThrough,
    OpaqueNoReturn,
    OpaqueDirectJump,
    OpaqueIndirectJump,
    OpaqueDirectCall,
    OpaqueIndirectCall,
    OpaqueReturn,
    OpaqueUnknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramFaultKind {
    pub name: String,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramFaultSource {
    Explicit,
    Memory,
    Opaque,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramFaultEffect {
    pub kind: Option<ProgramFaultKind>,
    pub source: ProgramFaultSource,
    pub certainty: EffectCertainty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramFenceEffect {
    Explicit(FenceRequest),
    Instruction { fallback: FenceRequest },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramOrderingEffect {
    Memory(ProgramMemoryOrdering),
    Atomic {
        ordering: ProgramMemoryOrdering,
        failure: ProgramFailureOrdering,
    },
    Fence(ProgramFenceEffect),
    /// An ordered local-monitor state change, not a memory-ordering barrier.
    ReservationClear(crate::ReservationId),
    Transaction(TransactionModel),
    Progress(ProgressModel),
    Commit,
    VolatileOpaque,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramOrderedEffect {
    pub effect: ProgramOrderingEffect,
    pub certainty: EffectCertainty,
}

/// Conservative may-effect summary for one semantic program.
///
/// The vectors are de-duplicated by inference.  A caller-authored declaration
/// may contain duplicates; they have no effect on contract checking.  Extra
/// declared effects are permitted as a conservative over-approximation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramEffectSummary {
    pub operand_effects: Vec<ProgramOperandEffect>,
    pub register_effects: Vec<ProgramRegisterEffect>,
    pub flag_effects: Vec<ProgramFlagEffect>,
    pub memory_effects: Vec<ProgramMemoryEffect>,
    pub control_effects: Vec<(ProgramControlEffect, EffectCertainty)>,
    pub fault_effects: Vec<ProgramFaultEffect>,
    pub ordering_effects: Vec<ProgramOrderedEffect>,
    pub unknown_dimensions: EffectDimensions,
}

impl ProgramEffectSummary {
    /// Project `flag_effects` onto the conceptual [`Flag`] vocabulary of
    /// `flags` as a cheap per-instruction mask.
    ///
    /// A `Storage` target that is exactly a declared flag register maps to its
    /// conceptual flag; a flag-role register outside the conceptual vocabulary
    /// (x86 `DF`) is not a status flag and is ignored; a different view of a
    /// declared flag's storage, an indexed flag bank, or an unknown flag
    /// dimension marks the mask [`unbounded`](FlagEffects::unbounded).
    /// `AllFlags` and `AllArchitecturalState` targets touch every conceptual
    /// flag. Only a `Write` or `Undefined` effect with
    /// [`EffectCertainty::Always`] counts as
    /// [`always_defined`](FlagEffects::always_defined); a conservative
    /// clobber may leave the old value in place and never kills.
    pub fn flag_effects_mask(&self, flags: &FlagModel) -> FlagEffects {
        let mut mask = FlagEffects {
            unbounded: self.unknown_dimensions.contains(EffectDimensions::FLAGS),
            ..FlagEffects::default()
        };
        for effect in &self.flag_effects {
            let targets = match effect.target {
                ProgramFlagTarget::Conceptual(flag) => FlagDemand::only(flag),
                ProgramFlagTarget::Storage(register) => match flags.flag_of(register) {
                    Some(flag) => FlagDemand::only(flag),
                    None if flags.flags.iter().any(|f| f.reg.id == register.id) => {
                        mask.unbounded = true;
                        continue;
                    }
                    None => continue,
                },
                ProgramFlagTarget::IndexedBank { .. } => {
                    mask.unbounded = true;
                    continue;
                }
                ProgramFlagTarget::AllFlags | ProgramFlagTarget::AllArchitecturalState => {
                    FlagDemand::ALL
                }
            };
            match effect.kind {
                ProgramFlagEffectKind::Read => mask.reads = mask.reads.union(targets),
                ProgramFlagEffectKind::Write => mask.writes = mask.writes.union(targets),
                ProgramFlagEffectKind::Preserved => {}
                ProgramFlagEffectKind::Undefined | ProgramFlagEffectKind::ConservativeClobber => {
                    mask.undefined = mask.undefined.union(targets);
                }
            }
            if matches!(
                effect.kind,
                ProgramFlagEffectKind::Write | ProgramFlagEffectKind::Undefined
            ) && effect.certainty == EffectCertainty::Always
            {
                mask.always_defined = mask.always_defined.union(targets);
            }
        }
        mask
    }

    /// Check whether this declaration conservatively covers an inferred summary.
    pub fn check_covers(&self, inferred: &Self) -> Result<(), ProgramEffectDeclarationMismatch> {
        let mut mismatches = Vec::new();
        for &dimension in &[
            EffectDimensions::REGISTERS,
            EffectDimensions::FLAGS,
            EffectDimensions::MEMORY,
            EffectDimensions::CONTROL,
            EffectDimensions::FAULTS,
            EffectDimensions::ORDERING,
        ] {
            if inferred.unknown_dimensions.contains(dimension)
                && !self.unknown_dimensions.contains(dimension)
            {
                mismatches.push(ProgramEffectMismatch::MissingUnknownDimension(dimension));
            }
        }
        missing_items(
            &self.operand_effects,
            &inferred.operand_effects,
            &mut mismatches,
            ProgramEffectMismatch::MissingOperandEffect,
        );
        if !self
            .unknown_dimensions
            .contains(EffectDimensions::REGISTERS)
        {
            missing_items(
                &self.register_effects,
                &inferred.register_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingRegisterEffect,
            );
        }
        if !self.unknown_dimensions.contains(EffectDimensions::FLAGS) {
            missing_items(
                &self.flag_effects,
                &inferred.flag_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingFlagEffect,
            );
        }
        if !self.unknown_dimensions.contains(EffectDimensions::MEMORY) {
            missing_items(
                &self.memory_effects,
                &inferred.memory_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingMemoryEffect,
            );
        }
        if !self.unknown_dimensions.contains(EffectDimensions::CONTROL) {
            missing_items(
                &self.control_effects,
                &inferred.control_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingControlEffect,
            );
        }
        if !self.unknown_dimensions.contains(EffectDimensions::FAULTS) {
            missing_items(
                &self.fault_effects,
                &inferred.fault_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingFaultEffect,
            );
        }
        if !self.unknown_dimensions.contains(EffectDimensions::ORDERING) {
            missing_items(
                &self.ordering_effects,
                &inferred.ordering_effects,
                &mut mismatches,
                ProgramEffectMismatch::MissingOrderingEffect,
            );
        }
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(ProgramEffectDeclarationMismatch { mismatches })
        }
    }
}

fn missing_items<T: Clone + PartialEq>(
    declared: &[T],
    inferred: &[T],
    mismatches: &mut Vec<ProgramEffectMismatch>,
    make: impl Fn(T) -> ProgramEffectMismatch,
) {
    for item in inferred {
        if !declared.contains(item) {
            mismatches.push(make(item.clone()));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProgramEffectMismatch {
    MissingUnknownDimension(EffectDimensions),
    MissingOperandEffect(ProgramOperandEffect),
    MissingRegisterEffect(ProgramRegisterEffect),
    MissingFlagEffect(ProgramFlagEffect),
    MissingMemoryEffect(ProgramMemoryEffect),
    MissingControlEffect((ProgramControlEffect, EffectCertainty)),
    MissingFaultEffect(ProgramFaultEffect),
    MissingOrderingEffect(ProgramOrderedEffect),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramEffectDeclarationMismatch {
    pub mismatches: Vec<ProgramEffectMismatch>,
}

impl fmt::Display for ProgramEffectDeclarationMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "declared effect summary misses {} inferred effect(s)",
            self.mismatches.len()
        )
    }
}

impl std::error::Error for ProgramEffectDeclarationMismatch {}

#[derive(Debug)]
#[non_exhaustive]
pub enum ProgramEffectValidationError {
    InvalidProgram(VerifyErrors),
    NonFaithfulProgram { coverage: SemanticCoverage },
    Declaration(ProgramEffectDeclarationMismatch),
}

impl fmt::Display for ProgramEffectValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProgram(error) => write!(formatter, "invalid semantic program: {error}"),
            Self::NonFaithfulProgram { coverage } => write!(
                formatter,
                "effect declarations require exact semantic coverage, got {coverage:?}"
            ),
            Self::Declaration(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ProgramEffectValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidProgram(error) => Some(error),
            Self::Declaration(error) => Some(error),
            Self::NonFaithfulProgram { .. } => None,
        }
    }
}

/// Infer all instruction-independent effects after mandatory structural verification.
pub fn infer_program_effects(
    program: &SemProgramRef<'_>,
    entry: &SemEntry,
) -> Result<ProgramEffectSummary, VerifyErrors> {
    infer_program_effects_with_limits(program, entry, &crate::ResourceLimits::STANDARD)
}

/// Resource-policy variant of [`infer_program_effects`].
pub fn infer_program_effects_with_limits(
    program: &SemProgramRef<'_>,
    entry: &SemEntry,
    limits: &crate::ResourceLimits,
) -> Result<ProgramEffectSummary, VerifyErrors> {
    crate::verify_program_ref_with_limits(program, limits)?;
    Ok(Inferencer::new(entry, None).infer(program))
}

/// Infer effects for the emit-time path selected by one decoded instruction.
pub fn infer_program_effects_for_insn(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<ProgramEffectSummary, VerifyErrors> {
    infer_program_effects_for_insn_with_limits(
        program,
        insn,
        entry,
        &crate::ResourceLimits::STANDARD,
    )
}

/// Resource-policy variant of [`infer_program_effects_for_insn`].
pub fn infer_program_effects_for_insn_with_limits(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &crate::ResourceLimits,
) -> Result<ProgramEffectSummary, VerifyErrors> {
    crate::verify_program_ref_for_insn_with_limits(program, insn, entry, limits)?;
    Ok(Inferencer::new(entry, Some(insn)).infer(program))
}

/// The per-instruction flag-effect mask: [`infer_program_effects_for_insn`]
/// projected through [`ProgramEffectSummary::flag_effects_mask`].
///
/// This is the static input to a consumer's flag-liveness analysis, the
/// analysis that justifies narrowing [`FlagDemand`] (under the consumer
/// flag-demand contract in the Architectura Book). It runs the same structural verification as the
/// lift itself followed by one linear walk of the program, and is cheap enough
/// to call once per decoded instruction; a consumer that lifts the same form
/// repeatedly may cache the result by semantic-program identity and decoded
/// form.
pub fn infer_flag_effects_for_insn(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    flags: &FlagModel,
) -> Result<FlagEffects, VerifyErrors> {
    infer_flag_effects_for_insn_with_limits(
        program,
        insn,
        entry,
        flags,
        &crate::ResourceLimits::STANDARD,
    )
}

/// Resource-policy variant of [`infer_flag_effects_for_insn`].
pub fn infer_flag_effects_for_insn_with_limits(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    flags: &FlagModel,
    limits: &crate::ResourceLimits,
) -> Result<FlagEffects, VerifyErrors> {
    infer_program_effects_for_insn_with_limits(program, insn, entry, limits)
        .map(|summary| summary.flag_effects_mask(flags))
}

/// Infer an exact-coverage program and check a caller-authored declaration.
///
/// This is intentionally an explicit checked path.  Existing semantic tables do
/// not yet carry detailed declarations, so dispatch cannot compare a declaration
/// that was never authored.
pub fn check_faithful_program_effects(
    program: &SemProgramRef<'_>,
    entry: &SemEntry,
    declaration: &ProgramEffectSummary,
) -> Result<ProgramEffectSummary, ProgramEffectValidationError> {
    check_faithful_program_effects_with_limits(
        program,
        entry,
        declaration,
        &crate::ResourceLimits::STANDARD,
    )
}

/// Resource-policy variant of [`check_faithful_program_effects`].
pub fn check_faithful_program_effects_with_limits(
    program: &SemProgramRef<'_>,
    entry: &SemEntry,
    declaration: &ProgramEffectSummary,
    limits: &crate::ResourceLimits,
) -> Result<ProgramEffectSummary, ProgramEffectValidationError> {
    require_faithful(entry)?;
    let inferred = infer_program_effects_with_limits(program, entry, limits)
        .map_err(ProgramEffectValidationError::InvalidProgram)?;
    declaration
        .check_covers(&inferred)
        .map_err(ProgramEffectValidationError::Declaration)?;
    Ok(inferred)
}

/// Instruction-specialized counterpart of [`check_faithful_program_effects`].
pub fn check_faithful_program_effects_for_insn(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    declaration: &ProgramEffectSummary,
) -> Result<ProgramEffectSummary, ProgramEffectValidationError> {
    check_faithful_program_effects_for_insn_with_limits(
        program,
        insn,
        entry,
        declaration,
        &crate::ResourceLimits::STANDARD,
    )
}

/// Resource-policy variant of [`check_faithful_program_effects_for_insn`].
pub fn check_faithful_program_effects_for_insn_with_limits(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    declaration: &ProgramEffectSummary,
    limits: &crate::ResourceLimits,
) -> Result<ProgramEffectSummary, ProgramEffectValidationError> {
    require_faithful(entry)?;
    let inferred = infer_program_effects_for_insn_with_limits(program, insn, entry, limits)
        .map_err(ProgramEffectValidationError::InvalidProgram)?;
    declaration
        .check_covers(&inferred)
        .map_err(ProgramEffectValidationError::Declaration)?;
    Ok(inferred)
}

fn require_faithful(entry: &SemEntry) -> Result<(), ProgramEffectValidationError> {
    if entry.fidelity.coverage == SemanticCoverage::Exact {
        Ok(())
    } else {
        Err(ProgramEffectValidationError::NonFaithfulProgram {
            coverage: entry.fidelity.coverage,
        })
    }
}

struct Inferencer<'a> {
    entry: &'a SemEntry,
    insn: Option<&'a dyn InsnView>,
    summary: ProgramEffectSummary,
    pc_write: bool,
    possible_pc_write: bool,
    /// Flag reads (by op address) the decoded form can never observe; empty
    /// for the instruction-independent summary.
    dead_flag_reads: HashSet<usize>,
}

impl<'a> Inferencer<'a> {
    fn new(entry: &'a SemEntry, insn: Option<&'a dyn InsnView>) -> Self {
        Self {
            entry,
            insn,
            summary: ProgramEffectSummary::default(),
            pc_write: false,
            possible_pc_write: false,
            dead_flag_reads: HashSet::new(),
        }
    }

    fn infer(mut self, program: &SemProgramRef<'_>) -> ProgramEffectSummary {
        if let Some(insn) = self.insn {
            if reads_a_flag(program.ops) {
                self.dead_flag_reads = dead_flag_reads(program, insn, self.entry);
            }
            // The VM's root alignment guard (`vm::emit_memory_alignment_guard`)
            // precedes the program: a waiver-register read and a guarded fault.
            if let Some(requirement) = insn.memory_alignment() {
                if let Some(waiver) = requirement.waiver {
                    self.concrete_register(
                        waiver.register,
                        ProgramRegisterEffectKind::Read,
                        EffectCertainty::Always,
                    );
                }
                let kind = requirement.fault;
                self.fault(
                    Some(ProgramFaultKind {
                        name: kind.name.to_owned(),
                        trigger: kind.trigger,
                        class: kind.class,
                    }),
                    ProgramFaultSource::Explicit,
                    EffectCertainty::Conditional,
                );
                self.control(ProgramControlEffect::Trap, EffectCertainty::Conditional);
            }
        }
        self.ops(program.ops, EffectCertainty::Always, None);
        self.summary
    }

    /// Whether this flag read is one the decoded form can never observe.
    fn is_dead_flag_read(&self, op: &MicroOpRef<'_>) -> bool {
        !self.dead_flag_reads.is_empty() && self.dead_flag_reads.contains(&op_address(op))
    }

    fn ops(
        &mut self,
        ops: &[MicroOpRef<'_>],
        certainty: EffectCertainty,
        lane: Option<i64>,
    ) -> bool {
        for (op_index, op) in ops.iter().enumerate() {
            match *op {
                MicroOpRef::ReadOp { op, .. } => self.read_operand(op, certainty),
                MicroOpRef::WriteOp { op, .. } => self.write_operand(op, certainty, false),
                MicroOpRef::WriteMasked { op, .. } => {
                    self.write_operand(op, certainty, true);
                }
                MicroOpRef::ReadWriteMask { w, .. } => {
                    self.write_mask(w, ProgramRegisterEffectKind::Read, certainty);
                }
                MicroOpRef::WriteWriteMask { w, .. } => {
                    self.write_mask(w, ProgramRegisterEffectKind::Write, certainty);
                }
                MicroOpRef::EffAddr { op, .. } | MicroOpRef::EffOffset { op, .. } => {
                    self.effective_address(op, certainty)
                }
                MicroOpRef::ApplyWriteback { op } => self.apply_writeback(op, certainty),
                MicroOpRef::ApplyWritebackCond { op, .. } => {
                    self.apply_writeback(op, conditional(certainty))
                }
                MicroOpRef::MemBase { op, .. } => self.memory_component(op, true, certainty),
                MicroOpRef::MemIndex { op, .. } => self.memory_component(op, false, certainty),
                MicroOpRef::ReadReg { reg, w, .. } => {
                    let flag_read =
                        matches!(reg, RegRef::Named(id) if id.role == RegisterRole::Flag);
                    if !(flag_read && self.is_dead_flag_read(op)) {
                        self.register(reg, w, ProgramRegisterEffectKind::Read, certainty);
                    }
                }
                MicroOpRef::WriteRegCond { reg, w, .. } => {
                    if matches!(reg, RegRef::Indexed { .. } | RegRef::DecodedOperand { .. }) {
                        self.register(
                            reg,
                            w,
                            ProgramRegisterEffectKind::Read,
                            conditional(certainty),
                        );
                    }
                    self.register(
                        reg,
                        w,
                        ProgramRegisterEffectKind::Write,
                        conditional(certainty),
                    );
                }
                MicroOpRef::WriteReg { reg, w, .. } => {
                    if matches!(reg, RegRef::Indexed { .. } | RegRef::DecodedOperand { .. }) {
                        self.register(reg, w, ProgramRegisterEffectKind::Read, certainty);
                    }
                    self.register(reg, w, ProgramRegisterEffectKind::Write, certainty);
                }
                MicroOpRef::ReadRegComputed {
                    base,
                    offset,
                    count,
                    w,
                    ..
                } => self.computed_register(
                    base,
                    offset,
                    count,
                    w,
                    ProgramRegisterEffectKind::Read,
                    certainty,
                    lane,
                ),
                MicroOpRef::WriteRegComputed {
                    base,
                    offset,
                    count,
                    w,
                    ..
                } => self.computed_register(
                    base,
                    offset,
                    count,
                    w,
                    ProgramRegisterEffectKind::Write,
                    certainty,
                    lane,
                ),
                MicroOpRef::WriteRegCondComputed {
                    base,
                    offset,
                    count,
                    w,
                    ..
                } => self.computed_register(
                    base,
                    offset,
                    count,
                    w,
                    ProgramRegisterEffectKind::Write,
                    conditional(certainty),
                    lane,
                ),
                MicroOpRef::ReadFlag { flag, .. } => {
                    if !self.is_dead_flag_read(op) {
                        self.flag(flag, ProgramFlagEffectKind::Read, certainty);
                    }
                }
                MicroOpRef::WriteFlag { flag, .. } => {
                    self.flag(flag, ProgramFlagEffectKind::Write, certainty);
                }
                MicroOpRef::Load { w, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Read,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    certainty,
                ),
                MicroOpRef::LoadTry { w, .. } | MicroOpRef::LoadCond { w, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Read,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    conditional(certainty),
                ),
                MicroOpRef::Store { .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Dynamic,
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    certainty,
                ),
                MicroOpRef::LoadContract { w, contract, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Read,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(contract.ordering),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    contract.atomicity,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    certainty,
                ),
                MicroOpRef::StoreContract { contract, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Dynamic,
                    ProgramMemoryOrdering::Explicit(contract.ordering),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    contract.atomicity,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    certainty,
                ),
                MicroOpRef::LoadContractCond { w, contract, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Read,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(contract.ordering),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    contract.atomicity,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    conditional(certainty),
                ),
                MicroOpRef::StoreContractCond { contract, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Dynamic,
                    ProgramMemoryOrdering::Explicit(contract.ordering),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    contract.atomicity,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    conditional(certainty),
                ),
                MicroOpRef::StoreCond { .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Dynamic,
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    conditional(certainty),
                ),
                MicroOpRef::ProbeWrite { cond, w, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::WriteProbe,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    if cond.is_some() {
                        conditional(certainty)
                    } else {
                        certainty
                    },
                ),
                MicroOpRef::AtomicRmw { w, event, .. } => self.atomic_memory(
                    MemoryEventKind::ReadModifyWrite,
                    w,
                    event,
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    certainty,
                    lane,
                ),
                MicroOpRef::LoadExcl { w, event, .. } => self.atomic_memory(
                    MemoryEventKind::LoadExclusive,
                    w,
                    event,
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    certainty,
                    lane,
                ),
                MicroOpRef::StoreExcl { w, event, .. } => self.atomic_memory(
                    MemoryEventKind::StoreExclusive,
                    w,
                    event,
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    certainty,
                    lane,
                ),
                MicroOpRef::StoreExclCond { w, event, .. } => self.atomic_memory(
                    MemoryEventKind::StoreExclusive,
                    w,
                    event,
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    conditional(certainty),
                    lane,
                ),
                MicroOpRef::AtomicCmpxchg {
                    w,
                    event,
                    failure_ordering,
                    writeback_on_failure,
                    ..
                } => self.atomic_memory(
                    MemoryEventKind::CompareExchange,
                    w,
                    event,
                    self.failure_ordering(failure_ordering),
                    writeback_on_failure,
                    certainty,
                    lane,
                ),
                MicroOpRef::Fence { request } => self.ordering(
                    ProgramOrderingEffect::Fence(match request {
                        FenceSpec::Explicit(request) => ProgramFenceEffect::Explicit(request),
                        FenceSpec::Instruction { fallback } => {
                            if let Some(insn) = self.insn {
                                ProgramFenceEffect::Explicit(
                                    insn.fence_request().unwrap_or(fallback),
                                )
                            } else {
                                ProgramFenceEffect::Instruction { fallback }
                            }
                        }
                    }),
                    certainty,
                ),
                MicroOpRef::ClearReservation { reservation } => self.ordering(
                    ProgramOrderingEffect::ReservationClear(reservation),
                    certainty,
                ),
                MicroOpRef::Transaction { model } => {
                    self.ordering(ProgramOrderingEffect::Transaction(model), certainty);
                }
                MicroOpRef::Progress { model } => {
                    self.ordering(ProgramOrderingEffect::Progress(model), certainty);
                }
                MicroOpRef::Commit => self.ordering(ProgramOrderingEffect::Commit, certainty),
                // Every micro-op carrying a `round: RoundSrc`, scalar and packed
                // alike. The packed half used to fall into the `_` arm below,
                // which silently dropped the `ControlReg` dependency that
                // `RoundSrc::ControlReg`'s own contract promises to record — so
                // `CVTPS2PI` (MXCSR.RC-rounded) and `CVTTPS2PI` (truncating)
                // were indistinguishable in the effect summary despite differing
                // programs. That is the same fall-through `coverage.rs` records
                // having once relabelled nineteen routes; keep this list
                // exhaustive for the same reason.
                MicroOpRef::FpFmaEx { round, .. }
                | MicroOpRef::FpBinOpEx { round, .. }
                | MicroOpRef::FpUnaryEx { round, .. }
                | MicroOpRef::FpToIntEx { round, .. }
                | MicroOpRef::FpConvertEx { round, .. }
                | MicroOpRef::IntToFpEx { round, .. }
                | MicroOpRef::VecFpBinOpEx { round, .. }
                | MicroOpRef::VecFpUnaryEx { round, .. }
                | MicroOpRef::VecFpFmaEx { round, .. }
                | MicroOpRef::VecFpConvertEx { round, .. }
                | MicroOpRef::VecFpToIntEx { round, .. }
                | MicroOpRef::VecIntToFpEx { round, .. } => self.rounding(round, certainty),
                MicroOpRef::StructuredLoad { list, mem, .. } => {
                    self.structured(list, mem, true, certainty);
                }
                MicroOpRef::StructuredStore { list, mem, .. } => {
                    self.structured(list, mem, false, certainty);
                }
                MicroOpRef::VectorTableLookup {
                    dst,
                    table,
                    indices,
                    preserve_out_of_range,
                } => {
                    self.vector_table_lookup(dst, table, indices, preserve_out_of_range, certainty)
                }
                MicroOpRef::EmitFlags { kind, .. } => self.emit_flags(kind, certainty),
                MicroOpRef::EvalCond { cond, .. } => self.condition(cond, certainty),
                MicroOpRef::EmitFlagsEntry { .. } => {
                    if let Some(kind) = self.entry.flags.arith_kind() {
                        self.emit_flags(kind, certainty);
                    }
                }
                MicroOpRef::Intrinsic {
                    clobbers, volatile, ..
                } => self.legacy_intrinsic(clobbers, volatile, certainty),
                MicroOpRef::OpaqueIntrinsic { descriptor, .. } => {
                    self.opaque(descriptor, certainty);
                }
                MicroOpRef::TrapIf { kind, .. } => {
                    self.fault(
                        Some(ProgramFaultKind {
                            name: kind.name.to_owned(),
                            trigger: kind.trigger,
                            class: kind.class,
                        }),
                        ProgramFaultSource::Explicit,
                        conditional(certainty),
                    );
                    self.control(ProgramControlEffect::Trap, conditional(certainty));
                }
                MicroOpRef::Fault { kind } => {
                    self.fault(
                        Some(ProgramFaultKind {
                            name: kind.name.to_owned(),
                            trigger: kind.trigger,
                            class: kind.class,
                        }),
                        ProgramFaultSource::Explicit,
                        certainty,
                    );
                    self.control(ProgramControlEffect::Fault, certainty);
                    return true;
                }
                MicroOpRef::StaticIf { pred, then, els } => {
                    match self
                        .insn
                        .and_then(|insn| eval_pred(insn, self.entry, pred, lane))
                    {
                        Some(true) => {
                            if self.ops(then, certainty, lane) {
                                return true;
                            }
                        }
                        Some(false) => {
                            if self.ops(els, certainty, lane) {
                                return true;
                            }
                        }
                        None => {
                            let possible_before = self.possible_pc_write;
                            let then_terminates = self.ops(then, form_dependent(certainty), lane);
                            let then_possible_pc_write = self.possible_pc_write;
                            self.possible_pc_write = possible_before;
                            let else_terminates = self.ops(els, form_dependent(certainty), lane);
                            let else_possible_pc_write = self.possible_pc_write;
                            if then_terminates && else_terminates {
                                self.possible_pc_write =
                                    then_possible_pc_write || else_possible_pc_write;
                                return true;
                            }
                            if then_terminates != else_terminates {
                                self.possible_pc_write = if then_terminates {
                                    else_possible_pc_write
                                } else {
                                    then_possible_pc_write
                                };
                                return self.ops(
                                    &ops[op_index + 1..],
                                    form_dependent(certainty),
                                    lane,
                                );
                            }
                            self.possible_pc_write =
                                then_possible_pc_write || else_possible_pc_write;
                        }
                    }
                }
                MicroOpRef::Unroll { count, body } => {
                    let (body_certainty, may_execute, must_execute) =
                        loop_certainty(eval_imm(count, self.insn, self.entry, lane), certainty);
                    let possible_before = self.possible_pc_write;
                    let body_terminates = may_execute && self.ops(body, body_certainty, None);
                    if must_execute && body_terminates {
                        return true;
                    }
                    if body_terminates {
                        self.possible_pc_write = possible_before;
                    }
                }
                MicroOpRef::VLoop { max, body, .. } => {
                    let (body_certainty, may_execute, must_execute) =
                        loop_certainty(eval_imm(max, self.insn, self.entry, lane), certainty);
                    let possible_before = self.possible_pc_write;
                    let body_terminates = may_execute && self.ops(body, body_certainty, None);
                    if must_execute && body_terminates {
                        return true;
                    }
                    if body_terminates {
                        self.possible_pc_write = possible_before;
                    }
                }
                MicroOpRef::TrapIfCode { kind, .. } => {
                    self.fault(
                        Some(ProgramFaultKind {
                            name: kind.name.to_owned(),
                            trigger: kind.trigger,
                            class: kind.class,
                        }),
                        ProgramFaultSource::Explicit,
                        conditional(certainty),
                    );
                    self.control(ProgramControlEffect::Trap, conditional(certainty));
                }
                MicroOpRef::SegmentAddress { .. } => {
                    // The segment limit/attribute check may fault.
                    self.fault(None, ProgramFaultSource::Memory, conditional(certainty));
                }
                MicroOpRef::OperandGuestBase { op, .. } => {
                    self.effective_address(op, certainty);
                    self.fault(None, ProgramFaultSource::Memory, conditional(certainty));
                }
                MicroOpRef::LoadLinear { cond, w, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Read,
                    self.width(w, lane),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    if cond.is_some() {
                        conditional(certainty)
                    } else {
                        certainty
                    },
                ),
                MicroOpRef::StoreLinear { cond, .. } => self.memory(
                    ProgramMemorySource::ExplicitAddress,
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Dynamic,
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    if cond.is_some() {
                        conditional(certainty)
                    } else {
                        certainty
                    },
                ),
                MicroOpRef::Return(effect) => {
                    self.effect(effect, certainty);
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    fn push<T: PartialEq>(items: &mut Vec<T>, item: T) {
        if !items.contains(&item) {
            items.push(item);
        }
    }

    fn operand(&mut self, operand: u8, kind: ProgramOperandEffectKind, certainty: EffectCertainty) {
        Self::push(
            &mut self.summary.operand_effects,
            ProgramOperandEffect {
                operand,
                kind,
                certainty,
            },
        );
    }

    fn register_effect(
        &mut self,
        target: ProgramRegisterTarget,
        kind: ProgramRegisterEffectKind,
        certainty: EffectCertainty,
    ) {
        Self::push(
            &mut self.summary.register_effects,
            ProgramRegisterEffect {
                target,
                kind,
                certainty,
            },
        );
    }

    fn flag_target(
        &mut self,
        target: ProgramFlagTarget,
        kind: ProgramFlagEffectKind,
        certainty: EffectCertainty,
    ) {
        Self::push(
            &mut self.summary.flag_effects,
            ProgramFlagEffect {
                target,
                kind,
                certainty,
            },
        );
    }

    fn flag(&mut self, flag: Flag, kind: ProgramFlagEffectKind, certainty: EffectCertainty) {
        self.flag_target(ProgramFlagTarget::Conceptual(flag), kind, certainty);
    }

    fn register(
        &mut self,
        reg: RegRef,
        width: ImmExprRef<'_>,
        kind: ProgramRegisterEffectKind,
        certainty: EffectCertainty,
    ) {
        let width = self.width(width, None);
        // A raw write and a rebased bank member resolved against the decoded
        // form are one named register; an unresolved rebased member is a
        // bank access.
        let reg = match reg {
            RegRef::Raw(id) => RegRef::Named(id),
            RegRef::RebasedOperand {
                operand,
                base,
                from_cid,
                count,
                xor,
            } => match self.insn.and_then(|insn| {
                crate::vm::rebased_register_id(insn, operand, base, from_cid, count, xor)
            }) {
                Some(id) => RegRef::Named(id),
                None => {
                    self.register_effect(
                        ProgramRegisterTarget::IndexedBank { base, count, width },
                        kind,
                        certainty,
                    );
                    return;
                }
            },
            other => other,
        };
        if let RegRef::Named(id) = reg
            && id.role == RegisterRole::Flag
        {
            let bits = match width {
                ProgramEffectWidth::Exact(bits) => bits,
                ProgramEffectWidth::Range { .. } | ProgramEffectWidth::Dynamic => 1,
            };
            self.flag_target(
                ProgramFlagTarget::Storage(RegisterDesc::new(id, bits)),
                flag_kind_from_register(kind),
                certainty,
            );
            return;
        }
        if let RegRef::Indexed { base, count, .. } = reg
            && base.role == RegisterRole::Flag
        {
            self.flag_target(
                ProgramFlagTarget::IndexedBank { base, count },
                flag_kind_from_register(kind),
                certainty,
            );
            return;
        }
        let target = match reg {
            RegRef::Named(id) => match width {
                ProgramEffectWidth::Exact(bits) => {
                    ProgramRegisterTarget::Slice(RegisterDesc::new(id, bits))
                }
                ProgramEffectWidth::Range { .. } | ProgramEffectWidth::Dynamic => {
                    ProgramRegisterTarget::Storage(id)
                }
            },
            RegRef::Indexed { base, count, .. } => {
                ProgramRegisterTarget::IndexedBank { base, count, width }
            }
            RegRef::StackPointer => ProgramRegisterTarget::StackPointer(width),
            RegRef::Raw(_) | RegRef::RebasedOperand { .. } => {
                unreachable!("resolved to a named register above")
            }
            RegRef::DecodedOperand {
                operand,
                parent_bits,
                extension,
            } => ProgramRegisterTarget::DecodedOperand {
                operand,
                width,
                parent_bits,
                extension,
            },
        };
        self.register_effect(target, kind, certainty);
    }

    /// A computed register op: the one member its offset names when that is
    /// known here, else the whole `count`-register bank as its footprint.
    #[allow(clippy::too_many_arguments)]
    fn computed_register(
        &mut self,
        base: RegisterId,
        offset: ImmExprRef<'_>,
        count: u16,
        width: ImmExprRef<'_>,
        kind: ProgramRegisterEffectKind,
        certainty: EffectCertainty,
        lane: Option<i64>,
    ) {
        let reg = match eval_imm(offset, self.insn, self.entry, lane)
            .and_then(|offset| crate::vm::computed_register_id(base, offset, count))
        {
            Some(id) => RegRef::Named(id),
            None => RegRef::Indexed {
                base,
                index: 0,
                count,
                index_bits: 16,
            },
        };
        self.register(reg, width, kind, certainty);
    }

    fn concrete_register(
        &mut self,
        register: RegisterDesc,
        kind: ProgramRegisterEffectKind,
        certainty: EffectCertainty,
    ) {
        if register.id.role == RegisterRole::Flag {
            self.flag_target(
                ProgramFlagTarget::Storage(register),
                flag_kind_from_register(kind),
                certainty,
            );
        } else {
            self.register_effect(ProgramRegisterTarget::Slice(register), kind, certainty);
        }
    }

    fn read_operand(&mut self, operand: u8, certainty: EffectCertainty) {
        let Some(view) = self.operand_view(operand) else {
            self.operand(operand, ProgramOperandEffectKind::ReadValue, certainty);
            return;
        };
        match view {
            OperandView::Register(register) => {
                self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
            }
            OperandView::Memory(memory) => {
                self.address_registers(memory, certainty);
                // A fault-suppressed operand is read element by element, each
                // element only under its mask lanes (`LiftCtx` splits it).
                let suppression = self.insn.and_then(|insn| {
                    insn.write_mask()
                        .zip(insn.memory_fault_suppression(usize::from(operand)))
                });
                let read_certainty = match suppression {
                    Some((mask, _)) => {
                        self.register_effect(
                            ProgramRegisterTarget::Slice(RegisterDesc::new(mask.reg, 64)),
                            ProgramRegisterEffectKind::Read,
                            certainty,
                        );
                        conditional(certainty)
                    }
                    None => certainty,
                };
                self.memory(
                    ProgramMemorySource::DecodedOperand(operand),
                    MemoryEventKind::Read,
                    ProgramEffectWidth::Exact(memory.size_bits),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    read_certainty,
                );
                self.writeback_registers(memory, certainty);
            }
            OperandView::Condition(cond) => self.condition_flags(cond, certainty),
            OperandView::MultiReg(registers) => {
                if let Some(register) = registers.first().copied() {
                    self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
                }
            }
            OperandView::Immediate(_) | OperandView::SystemRegister(_) => {}
        }
    }

    fn write_operand(&mut self, operand: u8, certainty: EffectCertainty, masked: bool) {
        let Some(view) = self.operand_view(operand) else {
            if masked {
                self.operand(
                    operand,
                    ProgramOperandEffectKind::ReadForMaskedMerge,
                    form_dependent(certainty),
                );
            }
            self.operand(operand, ProgramOperandEffectKind::WriteValue, certainty);
            self.possible_pc_write = true;
            return;
        };
        match view {
            OperandView::Register(register) => {
                if masked
                    && self
                        .insn
                        .and_then(InsnView::write_mask)
                        .is_some_and(|mask| !mask.zeroing)
                {
                    self.concrete_register(
                        register,
                        ProgramRegisterEffectKind::Read,
                        conditional(certainty),
                    );
                }
                self.concrete_register(register, ProgramRegisterEffectKind::Write, certainty);
                if register.id.role == RegisterRole::ProgramCounter {
                    self.pc_write = true;
                }
            }
            OperandView::Memory(memory) => {
                self.address_registers(memory, certainty);
                self.memory(
                    ProgramMemorySource::DecodedOperand(operand),
                    MemoryEventKind::Write,
                    ProgramEffectWidth::Exact(memory.size_bits),
                    ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                    ProgramFailureOrdering::NotApplicable,
                    false,
                    Atomicity::NonAtomic,
                    ReservationAction::None,
                    MayFaultPolicy::Unknown,
                    certainty,
                );
                self.writeback_registers(memory, certainty);
            }
            _ => {}
        }
    }

    fn effective_address(&mut self, operand: u8, certainty: EffectCertainty) {
        let Some(view) = self.operand_view(operand) else {
            self.operand(operand, ProgramOperandEffectKind::ReadAddress, certainty);
            return;
        };
        match view {
            OperandView::Register(register) => {
                self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
            }
            OperandView::Memory(memory) => self.address_registers(memory, certainty),
            _ => {}
        }
    }

    fn apply_writeback(&mut self, operand: u8, certainty: EffectCertainty) {
        let Some(OperandView::Memory(memory)) = self.operand_view(operand) else {
            self.operand(
                operand,
                ProgramOperandEffectKind::ApplyWriteback,
                form_dependent(certainty),
            );
            return;
        };
        self.writeback_registers(memory, certainty);
    }

    fn memory_component(&mut self, operand: u8, base: bool, certainty: EffectCertainty) {
        let Some(OperandView::Memory(memory)) = self.operand_view(operand) else {
            self.operand(operand, ProgramOperandEffectKind::ReadAddress, certainty);
            return;
        };
        let register = if base {
            memory.base
        } else {
            memory.index.map(|(register, _)| register)
        };
        if let Some(register) = register {
            self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
        }
    }

    fn address_registers(&mut self, memory: MemoryView, certainty: EffectCertainty) {
        if let Some(base) = memory.base {
            self.concrete_register(base, ProgramRegisterEffectKind::Read, certainty);
        }
        if !matches!(
            memory.writeback,
            Writeback::Post | Writeback::PostRegister(_)
        ) && let Some((index, _)) = memory.index
        {
            self.concrete_register(index, ProgramRegisterEffectKind::Read, certainty);
        }
    }

    fn writeback_registers(&mut self, memory: MemoryView, certainty: EffectCertainty) {
        if matches!(memory.writeback, Writeback::None) {
            return;
        }
        if let Some(base) = memory.base {
            self.concrete_register(base, ProgramRegisterEffectKind::Read, certainty);
            self.concrete_register(base, ProgramRegisterEffectKind::Write, certainty);
        }
        if let Writeback::PostRegister(index) = memory.writeback {
            self.concrete_register(index, ProgramRegisterEffectKind::Read, certainty);
        }
    }

    fn write_mask(
        &mut self,
        width: ImmExprRef<'_>,
        kind: ProgramRegisterEffectKind,
        certainty: EffectCertainty,
    ) {
        let width = self.width(width, None);
        if let Some(mask) = self.insn.and_then(InsnView::write_mask) {
            let target = match width {
                ProgramEffectWidth::Exact(bits) => {
                    ProgramRegisterTarget::Slice(RegisterDesc::new(mask.reg, bits))
                }
                ProgramEffectWidth::Range { .. } | ProgramEffectWidth::Dynamic => {
                    ProgramRegisterTarget::Storage(mask.reg)
                }
            };
            self.register_effect(target, kind, certainty);
        } else if self.insn.is_none() {
            self.register_effect(
                ProgramRegisterTarget::DecodedWriteMask(width),
                kind,
                form_dependent(certainty),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn memory(
        &mut self,
        source: ProgramMemorySource,
        kind: MemoryEventKind,
        width: ProgramEffectWidth,
        ordering: ProgramMemoryOrdering,
        failure_ordering: ProgramFailureOrdering,
        writeback_on_failure: bool,
        atomicity: Atomicity,
        reservation: ReservationAction,
        may_fault: MayFaultPolicy,
        certainty: EffectCertainty,
    ) {
        let aarch64_load_barrier_read_excluded = if source == ProgramMemorySource::ExplicitAddress
            && matches!(
                kind,
                MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange
            ) {
            self.insn.map(InsnView::aarch64_load_barrier_read_excluded)
        } else {
            None
        };
        let aarch64_non_temporal_pair_read =
            if source == ProgramMemorySource::ExplicitAddress && kind == MemoryEventKind::Read {
                self.insn.map(InsnView::aarch64_non_temporal_pair_read)
            } else {
                None
            };
        Self::push(
            &mut self.summary.memory_effects,
            ProgramMemoryEffect {
                source,
                kind,
                width,
                ordering,
                failure_ordering,
                writeback_on_failure,
                aarch64_load_barrier_read_excluded,
                aarch64_non_temporal_pair_read,
                atomicity,
                reservation,
                may_fault,
                certainty,
            },
        );
        self.ordering(ProgramOrderingEffect::Memory(ordering), certainty);
        if !matches!(may_fault, MayFaultPolicy::Never) {
            self.fault(None, ProgramFaultSource::Memory, conditional(certainty));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn atomic_memory(
        &mut self,
        kind: MemoryEventKind,
        width: ImmExprRef<'_>,
        event: crate::AtomicEventSpec,
        failure: ProgramFailureOrdering,
        writeback_on_failure: bool,
        certainty: EffectCertainty,
        lane: Option<i64>,
    ) {
        let ordering = self.memory_ordering(event.ordering);
        self.memory(
            ProgramMemorySource::ExplicitAddress,
            kind,
            self.width(width, lane),
            ordering,
            failure,
            writeback_on_failure,
            Atomicity::Atomic(event.access),
            event.reservation,
            MayFaultPolicy::Unknown,
            certainty,
        );
        self.ordering(
            ProgramOrderingEffect::Atomic { ordering, failure },
            certainty,
        );
    }

    fn memory_ordering(&self, source: MemoryOrderingSource) -> ProgramMemoryOrdering {
        match source {
            MemoryOrderingSource::Explicit(ordering) => program_ordering(ordering),
            MemoryOrderingSource::Instruction => self
                .insn
                .map(InsnView::atomic_ordering)
                .map(program_ordering)
                .unwrap_or(ProgramMemoryOrdering::Instruction),
        }
    }

    fn failure_ordering(
        &self,
        source: CompareExchangeFailureOrderingSource,
    ) -> ProgramFailureOrdering {
        match source {
            CompareExchangeFailureOrderingSource::Explicit(ordering) => {
                program_failure_ordering(ordering)
            }
            CompareExchangeFailureOrderingSource::Instruction => self
                .insn
                .map(InsnView::compare_exchange_failure_ordering)
                .map(program_failure_ordering)
                .unwrap_or(ProgramFailureOrdering::Instruction),
        }
    }

    fn ordering(&mut self, effect: ProgramOrderingEffect, certainty: EffectCertainty) {
        Self::push(
            &mut self.summary.ordering_effects,
            ProgramOrderedEffect { effect, certainty },
        );
    }

    fn control(&mut self, effect: ProgramControlEffect, certainty: EffectCertainty) {
        Self::push(&mut self.summary.control_effects, (effect, certainty));
    }

    fn fault(
        &mut self,
        kind: Option<ProgramFaultKind>,
        source: ProgramFaultSource,
        certainty: EffectCertainty,
    ) {
        Self::push(
            &mut self.summary.fault_effects,
            ProgramFaultEffect {
                kind,
                source,
                certainty,
            },
        );
    }

    fn effect(&mut self, effect: EffectSpecRef<'_>, certainty: EffectCertainty) {
        match effect {
            EffectSpecRef::FallThrough => {
                if self.pc_write {
                    self.control(ProgramControlEffect::IndirectJump, certainty);
                } else if self.possible_pc_write {
                    self.control(ProgramControlEffect::FallThrough, form_dependent(certainty));
                    self.control(
                        ProgramControlEffect::OperandSelectedJump,
                        form_dependent(certainty),
                    );
                } else {
                    self.control(ProgramControlEffect::FallThrough, certainty);
                }
            }
            EffectSpecRef::Trap { kind, .. } => {
                self.control(ProgramControlEffect::Trap, certainty);
                self.fault(
                    Some(ProgramFaultKind {
                        name: kind.name.to_owned(),
                        trigger: kind.trigger,
                        class: kind.class,
                    }),
                    ProgramFaultSource::Explicit,
                    certainty,
                );
            }
            EffectSpecRef::ConditionalTrap { kind, .. } => {
                let certainty = conditional(certainty);
                self.control(ProgramControlEffect::Trap, certainty);
                self.control(ProgramControlEffect::FallThrough, certainty);
                self.fault(
                    Some(ProgramFaultKind {
                        name: kind.name.to_owned(),
                        trigger: kind.trigger,
                        class: kind.class,
                    }),
                    ProgramFaultSource::Explicit,
                    certainty,
                );
            }
            EffectSpecRef::Jump(target) => self.target(target, certainty),
            EffectSpecRef::Branch { .. } => self.control(ProgramControlEffect::Branch, certainty),
            EffectSpecRef::Call { target, .. }
            | EffectSpecRef::CallNextInstruction { target, .. } => {
                self.control(ProgramControlEffect::Call, certainty);
                let _ = target;
            }
            EffectSpecRef::Ret(_) | EffectSpecRef::RetMode(_, _) => {
                self.control(ProgramControlEffect::Return, certainty)
            }
            EffectSpecRef::Rep { body, latch, .. } => {
                self.control(ProgramControlEffect::Repeat, certainty);
                self.ops(body.ops, conditional(certainty), None);
                self.ops(latch.ops, conditional(certainty), None);
            }
            EffectSpecRef::LoopLatch { .. } => {
                self.control(ProgramControlEffect::LoopLatch, certainty);
            }
            EffectSpecRef::Switch { .. } => {
                self.control(ProgramControlEffect::Switch, certainty);
            }
            EffectSpecRef::Stop(_) => self.control(ProgramControlEffect::Stop, certainty),
        }
    }

    fn target(&mut self, target: TargetSpecRef<'_>, certainty: EffectCertainty) {
        self.control(
            match target {
                TargetSpecRef::Direct(_) | TargetSpecRef::DirectMode(_, _) => {
                    ProgramControlEffect::DirectJump
                }
                TargetSpecRef::Indirect(_) | TargetSpecRef::IndirectMode(_, _) => {
                    ProgramControlEffect::IndirectJump
                }
            },
            certainty,
        );
    }

    fn rounding(&mut self, round: RoundSrc, certainty: EffectCertainty) {
        if let RoundSrc::ControlReg(register) | RoundSrc::EmbeddedWithControlReg(register) = round {
            self.register_effect(
                ProgramRegisterTarget::Storage(register),
                ProgramRegisterEffectKind::Read,
                certainty,
            );
        }
    }

    fn emit_flags(&mut self, kind: ArithKind, certainty: EffectCertainty) {
        let flags: &[Flag] = match kind {
            ArithKind::Other => &[],
            // `Ctx::emit_flags` gives AF a fresh `unspecified` choice on the
            // logical rule (x86 leaves it undefined, which is a *write* of an
            // implementation-defined value, not an absence of one). Omitting it
            // here under-reported every logical op as leaving AF untouched.
            ArithKind::Logic => &[
                Flag::Zero,
                Flag::Sign,
                Flag::Parity,
                Flag::Carry,
                Flag::Overflow,
                Flag::AuxCarry,
            ],
            // CF is preserved, so it is not among the written flags.
            ArithKind::AddKeepCarry | ArithKind::SubKeepCarry => &[
                Flag::Zero,
                Flag::Sign,
                Flag::Parity,
                Flag::Overflow,
                Flag::AuxCarry,
            ],
            ArithKind::Add | ArithKind::Sub | ArithKind::AddCarry | ArithKind::SubBorrow => &[
                Flag::Zero,
                Flag::Sign,
                Flag::Parity,
                Flag::Carry,
                Flag::Overflow,
                Flag::AuxCarry,
            ],
        };
        for &flag in flags {
            self.flag(flag, ProgramFlagEffectKind::Write, certainty);
        }
    }

    fn condition(&mut self, source: CondSrc, certainty: EffectCertainty) {
        let cond = match source {
            CondSrc::Lit(cond) => Some(cond),
            CondSrc::InsnPredicate => self.insn.and_then(InsnView::predicate),
            CondSrc::Operand(operand) => self.operand_view(operand).and_then(|view| match view {
                OperandView::Condition(cond) => Some(cond),
                _ => None,
            }),
        };
        if let Some(cond) = cond {
            self.condition_flags(cond, certainty);
        } else {
            self.flag_target(
                ProgramFlagTarget::AllFlags,
                ProgramFlagEffectKind::Read,
                certainty,
            );
        }
    }

    fn condition_flags(&mut self, cond: Cond, certainty: EffectCertainty) {
        let flags: &[Flag] = match cond {
            Cond::Always => &[],
            Cond::Eq | Cond::Ne => &[Flag::Zero],
            Cond::ULt | Cond::UGe => &[Flag::Carry],
            Cond::Neg | Cond::Pos => &[Flag::Sign],
            Cond::Ovf | Cond::NoOvf => &[Flag::Overflow],
            Cond::ParityEven | Cond::ParityOdd => &[Flag::Parity],
            Cond::ULe | Cond::UGt => &[Flag::Carry, Flag::Zero],
            Cond::SLt | Cond::SGe => &[Flag::Sign, Flag::Overflow],
            Cond::SLe | Cond::SGt => &[Flag::Sign, Flag::Overflow, Flag::Zero],
        };
        for &flag in flags {
            self.flag(flag, ProgramFlagEffectKind::Read, certainty);
        }
    }

    fn structured(&mut self, list: u8, mem: u8, load: bool, certainty: EffectCertainty) {
        let Some(insn) = self.insn else {
            self.operand(
                list,
                if load {
                    ProgramOperandEffectKind::WriteRegisterList
                } else {
                    ProgramOperandEffectKind::ReadRegisterList
                },
                certainty,
            );
            self.operand(mem, ProgramOperandEffectKind::ReadAddress, certainty);
            self.memory(
                ProgramMemorySource::StructuredOperand(mem),
                if load {
                    MemoryEventKind::Read
                } else {
                    MemoryEventKind::Write
                },
                ProgramEffectWidth::Dynamic,
                ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                ProgramFailureOrdering::NotApplicable,
                false,
                Atomicity::NonAtomic,
                ReservationAction::None,
                MayFaultPolicy::Unknown,
                certainty,
            );
            self.operand(
                mem,
                ProgramOperandEffectKind::ApplyWriteback,
                form_dependent(certainty),
            );
            return;
        };
        if let OperandView::MultiReg(registers) = insn.operand(usize::from(list)) {
            for register in registers {
                if load && insn.operand_lane(usize::from(list)).is_some() {
                    self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
                }
                self.concrete_register(
                    register,
                    if load {
                        ProgramRegisterEffectKind::Write
                    } else {
                        ProgramRegisterEffectKind::Read
                    },
                    certainty,
                );
            }
        }
        if let OperandView::Memory(memory) = insn.operand(usize::from(mem)) {
            self.address_registers(memory, certainty);
            self.memory(
                ProgramMemorySource::StructuredOperand(mem),
                if load {
                    MemoryEventKind::Read
                } else {
                    MemoryEventKind::Write
                },
                insn.operand_lane(usize::from(list))
                    .map(|(bits, _)| bits)
                    .or_else(|| insn.vector_shape().map(|(bits, _)| bits))
                    .map(ProgramEffectWidth::Exact)
                    .unwrap_or(ProgramEffectWidth::Dynamic),
                ProgramMemoryOrdering::Explicit(MemoryOrdering::Unordered),
                ProgramFailureOrdering::NotApplicable,
                false,
                Atomicity::NonAtomic,
                ReservationAction::None,
                MayFaultPolicy::Unknown,
                certainty,
            );
            if !insn.structured_writeback_in_program() {
                self.writeback_registers(memory, certainty);
            }
        }
    }

    fn vector_table_lookup(
        &mut self,
        dst: u8,
        table: u8,
        indices: u8,
        preserve_out_of_range: bool,
        certainty: EffectCertainty,
    ) {
        let Some(insn) = self.insn else {
            if preserve_out_of_range {
                self.operand(dst, ProgramOperandEffectKind::ReadValue, certainty);
            }
            self.operand(table, ProgramOperandEffectKind::ReadRegisterList, certainty);
            self.operand(indices, ProgramOperandEffectKind::ReadValue, certainty);
            self.operand(dst, ProgramOperandEffectKind::WriteValue, certainty);
            return;
        };

        if preserve_out_of_range {
            self.read_operand(dst, certainty);
        }
        match insn.operand(usize::from(table)) {
            OperandView::MultiReg(registers) => {
                for register in registers {
                    self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
                }
            }
            OperandView::Register(register) => {
                self.concrete_register(register, ProgramRegisterEffectKind::Read, certainty);
            }
            _ => self.operand(table, ProgramOperandEffectKind::ReadRegisterList, certainty),
        }
        self.read_operand(indices, certainty);
        self.write_operand(dst, certainty, false);
    }

    fn legacy_intrinsic(
        &mut self,
        clobbers: &[RegisterId],
        volatile: bool,
        certainty: EffectCertainty,
    ) {
        for &register in clobbers {
            if register.role == RegisterRole::Flag {
                self.flag_target(
                    ProgramFlagTarget::Storage(RegisterDesc::new(register, 1)),
                    ProgramFlagEffectKind::ConservativeClobber,
                    certainty,
                );
            } else {
                self.register_effect(
                    ProgramRegisterTarget::Storage(register),
                    ProgramRegisterEffectKind::ConservativeClobber,
                    certainty,
                );
            }
        }
        if volatile || !clobbers.is_empty() {
            self.summary
                .unknown_dimensions
                .insert(EffectDimensions::MEMORY);
            self.summary
                .unknown_dimensions
                .insert(EffectDimensions::FAULTS);
            self.ordering(ProgramOrderingEffect::VolatileOpaque, certainty);
        }
    }

    fn opaque(&mut self, descriptor: OpaqueIntrinsicTemplateRef<'_>, certainty: EffectCertainty) {
        match descriptor {
            OpaqueIntrinsicTemplateRef::Borrowed(spec) => self.opaque_ref(spec, certainty),
            OpaqueIntrinsicTemplateRef::Owned(spec) => self.opaque_owned(spec, certainty),
        }
    }

    fn opaque_ref(&mut self, spec: OpaqueIntrinsicSpecRef<'_>, certainty: EffectCertainty) {
        self.opaque_registers(spec.registers, certainty);
        self.opaque_memory_ref(spec.memory, certainty);
        self.opaque_faults_ref(spec.faults, certainty);
        self.opaque_control(spec.control, certainty);
        if spec.volatile {
            self.ordering(ProgramOrderingEffect::VolatileOpaque, certainty);
        }
    }

    fn opaque_owned(&mut self, spec: &OpaqueIntrinsicSpec, certainty: EffectCertainty) {
        self.opaque_registers(&spec.registers, certainty);
        match &spec.memory {
            OpaqueMemoryBehavior::None => {}
            OpaqueMemoryBehavior::Unknown => {
                self.summary
                    .unknown_dimensions
                    .insert(EffectDimensions::MEMORY);
            }
            OpaqueMemoryBehavior::Events(events) => {
                for event in events {
                    self.opaque_memory_event(
                        event.kind,
                        effect_width(event.data_width),
                        event.ordering,
                        event.atomicity,
                        event.may_fault,
                        certainty,
                    );
                }
            }
        }
        match &spec.faults {
            OpaqueFaultBehavior::None => {}
            OpaqueFaultBehavior::Unknown => {
                self.summary
                    .unknown_dimensions
                    .insert(EffectDimensions::FAULTS);
            }
            OpaqueFaultBehavior::May(faults) => {
                for fault in faults {
                    self.fault(
                        Some(ProgramFaultKind {
                            name: fault.kind.name.clone(),
                            trigger: fault.kind.trigger,
                            class: fault.kind.class,
                        }),
                        ProgramFaultSource::Opaque,
                        if fault.condition.is_some() {
                            conditional(certainty)
                        } else {
                            certainty
                        },
                    );
                }
            }
        }
        self.opaque_control(spec.control, certainty);
        if spec.volatile {
            self.ordering(ProgramOrderingEffect::VolatileOpaque, certainty);
        }
    }

    fn opaque_registers(
        &mut self,
        effects: &[crate::OpaqueRegisterEffect],
        certainty: EffectCertainty,
    ) {
        for effect in effects {
            let register_kind = match effect.effect {
                OpaqueRegisterEffectKind::Read => ProgramRegisterEffectKind::Read,
                OpaqueRegisterEffectKind::Preserved => ProgramRegisterEffectKind::Preserved,
                OpaqueRegisterEffectKind::Write { .. } => ProgramRegisterEffectKind::Write,
                OpaqueRegisterEffectKind::Undefined => ProgramRegisterEffectKind::Undefined,
                OpaqueRegisterEffectKind::ConservativeClobber => {
                    ProgramRegisterEffectKind::ConservativeClobber
                }
            };
            let flag_kind = match register_kind {
                ProgramRegisterEffectKind::Read => ProgramFlagEffectKind::Read,
                ProgramRegisterEffectKind::Write => ProgramFlagEffectKind::Write,
                ProgramRegisterEffectKind::Preserved => ProgramFlagEffectKind::Preserved,
                ProgramRegisterEffectKind::Undefined => ProgramFlagEffectKind::Undefined,
                ProgramRegisterEffectKind::ConservativeClobber => {
                    ProgramFlagEffectKind::ConservativeClobber
                }
            };
            match effect.target {
                OpaqueRegisterTarget::Slice(register) => {
                    self.register_effect(
                        ProgramRegisterTarget::Slice(register),
                        register_kind,
                        certainty,
                    );
                }
                OpaqueRegisterTarget::Flag(register) => {
                    self.flag_target(ProgramFlagTarget::Storage(register), flag_kind, certainty)
                }
                OpaqueRegisterTarget::Storage(register) => {
                    if register.role == RegisterRole::Flag {
                        self.flag_target(
                            ProgramFlagTarget::Storage(RegisterDesc::new(register, 1)),
                            flag_kind,
                            certainty,
                        );
                    } else {
                        self.register_effect(
                            ProgramRegisterTarget::Storage(register),
                            register_kind,
                            certainty,
                        );
                    }
                }
                OpaqueRegisterTarget::AllRegisters => self.register_effect(
                    ProgramRegisterTarget::AllRegisters,
                    register_kind,
                    certainty,
                ),
                OpaqueRegisterTarget::AllFlags => {
                    self.flag_target(ProgramFlagTarget::AllFlags, flag_kind, certainty)
                }
                OpaqueRegisterTarget::AllArchitecturalState => {
                    self.register_effect(
                        ProgramRegisterTarget::AllArchitecturalState,
                        register_kind,
                        certainty,
                    );
                    self.flag_target(
                        ProgramFlagTarget::AllArchitecturalState,
                        flag_kind,
                        certainty,
                    );
                }
            }
        }
    }

    fn opaque_memory_ref(
        &mut self,
        memory: OpaqueMemoryBehaviorRef<'_>,
        certainty: EffectCertainty,
    ) {
        match memory {
            OpaqueMemoryBehaviorRef::None => {}
            OpaqueMemoryBehaviorRef::Unknown => {
                self.summary
                    .unknown_dimensions
                    .insert(EffectDimensions::MEMORY);
            }
            OpaqueMemoryBehaviorRef::Events(events) => {
                for event in events {
                    self.opaque_memory_event(
                        event.kind,
                        effect_width(event.data_width),
                        event.ordering,
                        event.atomicity,
                        event.may_fault,
                        certainty,
                    );
                }
            }
        }
    }

    fn opaque_memory_event(
        &mut self,
        kind: MemoryEventKind,
        width: ProgramEffectWidth,
        ordering: MemoryOrdering,
        atomicity: Atomicity,
        may_fault: MayFaultPolicy,
        certainty: EffectCertainty,
    ) {
        let ordering = if ordering == MemoryOrdering::Unknown {
            ProgramMemoryOrdering::Unknown
        } else {
            ProgramMemoryOrdering::Explicit(ordering)
        };
        let reservation = if matches!(
            kind,
            MemoryEventKind::LoadExclusive | MemoryEventKind::StoreExclusive
        ) {
            ReservationAction::Unknown { reservation: None }
        } else {
            ReservationAction::None
        };
        self.memory(
            ProgramMemorySource::Opaque,
            kind,
            width,
            ordering,
            ProgramFailureOrdering::Unknown,
            false,
            atomicity,
            reservation,
            may_fault,
            certainty,
        );
    }

    fn opaque_faults_ref(
        &mut self,
        faults: OpaqueFaultBehaviorRef<'_>,
        certainty: EffectCertainty,
    ) {
        match faults {
            OpaqueFaultBehaviorRef::None => {}
            OpaqueFaultBehaviorRef::Unknown => {
                self.summary
                    .unknown_dimensions
                    .insert(EffectDimensions::FAULTS);
            }
            OpaqueFaultBehaviorRef::May(faults) => {
                for fault in faults {
                    self.fault(
                        Some(ProgramFaultKind {
                            name: fault.kind.name.to_owned(),
                            trigger: fault.kind.trigger,
                            class: fault.kind.class,
                        }),
                        ProgramFaultSource::Opaque,
                        if fault.condition.is_some() {
                            conditional(certainty)
                        } else {
                            certainty
                        },
                    );
                }
            }
        }
    }

    fn opaque_control(&mut self, control: OpaqueControlBehavior, certainty: EffectCertainty) {
        let effect = match control {
            OpaqueControlBehavior::FallThrough => ProgramControlEffect::OpaqueFallThrough,
            OpaqueControlBehavior::NoReturn => ProgramControlEffect::OpaqueNoReturn,
            OpaqueControlBehavior::DirectJump { .. } => ProgramControlEffect::OpaqueDirectJump,
            OpaqueControlBehavior::IndirectJump { .. } => ProgramControlEffect::OpaqueIndirectJump,
            OpaqueControlBehavior::DirectCall { .. } => ProgramControlEffect::OpaqueDirectCall,
            OpaqueControlBehavior::IndirectCall { .. } => ProgramControlEffect::OpaqueIndirectCall,
            OpaqueControlBehavior::Return { .. } => ProgramControlEffect::OpaqueReturn,
            OpaqueControlBehavior::Unknown => {
                self.summary
                    .unknown_dimensions
                    .insert(EffectDimensions::CONTROL);
                ProgramControlEffect::OpaqueUnknown
            }
        };
        self.control(effect, certainty);
    }

    fn operand_view(&self, operand: u8) -> Option<OperandView> {
        let insn = self.insn?;
        (usize::from(operand) < insn.operand_count()).then(|| insn.operand(usize::from(operand)))
    }

    fn width(&self, expression: ImmExprRef<'_>, lane: Option<i64>) -> ProgramEffectWidth {
        eval_imm(expression, self.insn, self.entry, lane)
            .and_then(|value| u16::try_from(value).ok())
            .filter(|&bits| bits != 0)
            .map(ProgramEffectWidth::Exact)
            .unwrap_or(ProgramEffectWidth::Dynamic)
    }
}

fn effect_width(width: OpaqueBitWidth) -> ProgramEffectWidth {
    match width {
        OpaqueBitWidth::Exact(bits) => ProgramEffectWidth::Exact(bits),
        OpaqueBitWidth::Range { min, max } => ProgramEffectWidth::Range { min, max },
        OpaqueBitWidth::Unknown => ProgramEffectWidth::Dynamic,
    }
}

fn program_ordering(ordering: MemoryOrdering) -> ProgramMemoryOrdering {
    if ordering == MemoryOrdering::Unknown {
        ProgramMemoryOrdering::Unknown
    } else {
        ProgramMemoryOrdering::Explicit(ordering)
    }
}

fn program_failure_ordering(ordering: CompareExchangeFailureOrdering) -> ProgramFailureOrdering {
    match ordering {
        CompareExchangeFailureOrdering::NotApplicable => ProgramFailureOrdering::NotApplicable,
        CompareExchangeFailureOrdering::Unknown => ProgramFailureOrdering::Unknown,
        other => ProgramFailureOrdering::Explicit(other),
    }
}

fn flag_kind_from_register(kind: ProgramRegisterEffectKind) -> ProgramFlagEffectKind {
    match kind {
        ProgramRegisterEffectKind::Read => ProgramFlagEffectKind::Read,
        ProgramRegisterEffectKind::Write => ProgramFlagEffectKind::Write,
        ProgramRegisterEffectKind::Preserved => ProgramFlagEffectKind::Preserved,
        ProgramRegisterEffectKind::Undefined => ProgramFlagEffectKind::Undefined,
        ProgramRegisterEffectKind::ConservativeClobber => {
            ProgramFlagEffectKind::ConservativeClobber
        }
    }
}

fn conditional(certainty: EffectCertainty) -> EffectCertainty {
    match certainty {
        EffectCertainty::Always | EffectCertainty::Conditional => EffectCertainty::Conditional,
        EffectCertainty::FormDependent => EffectCertainty::FormDependent,
    }
}

fn form_dependent(certainty: EffectCertainty) -> EffectCertainty {
    match certainty {
        EffectCertainty::Always | EffectCertainty::FormDependent => EffectCertainty::FormDependent,
        EffectCertainty::Conditional => EffectCertainty::Conditional,
    }
}

fn loop_certainty(
    iterations: Option<i64>,
    certainty: EffectCertainty,
) -> (EffectCertainty, bool, bool) {
    match iterations {
        Some(0) => (certainty, false, false),
        Some(value) if value > 0 => (certainty, true, true),
        Some(_) | None => (form_dependent(certainty), true, false),
    }
}

fn eval_pred(
    insn: &dyn InsnView,
    entry: &SemEntry,
    pred: BuildPred,
    lane: Option<i64>,
) -> Option<bool> {
    let operand = |index: u8| {
        (usize::from(index) < insn.operand_count()).then(|| insn.operand(usize::from(index)))
    };
    let operand_bits = |index: u8| operand(index).map(operand_bits);
    Some(match pred {
        BuildPred::EntryCarryIn => entry.carry_in,
        BuildPred::EntryIsExtend => matches!(entry.op, OpKind::Sext | OpKind::Zext),
        BuildPred::EntryHasNarrow => entry.narrow_bits != 0,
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
        BuildPred::OperandImmBit { op, bit } => matches!(
            operand(op)?,
            OperandView::Immediate(immediate) if immediate.bit(bit).unwrap_or(false)
        ),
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
        BuildPred::MaskZeroing => insn.write_mask().is_some_and(|mask| mask.zeroing),
        BuildPred::HasWriteMask => insn.write_mask().is_some(),
        // Unresolved for a view that carries no mode, so the summary keeps the
        // union of both arms instead of dropping the effects of one.
        BuildPred::LongMode => insn.mode_addr_bits()? == 64,
        BuildPred::LegacyMode16 => insn.mode_addr_bits()? == 16,
        BuildPred::PredicateIs(cond) => insn.predicate() == Some(cond),
        BuildPred::Mvex(pred) => pred.holds(insn),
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
    })
}

fn operand_bits(operand: OperandView) -> u16 {
    match operand {
        OperandView::Register(register) => register.bits,
        OperandView::Immediate(immediate) => immediate.bits(),
        OperandView::SystemRegister(selector) => selector.encoding_bits(),
        OperandView::Memory(memory) => memory.size_bits,
        OperandView::Condition(_) => 1,
        OperandView::MultiReg(registers) => registers.first().map_or(0, |register| register.bits),
    }
}

fn eval_imm(
    expression: ImmExprRef<'_>,
    insn: Option<&dyn InsnView>,
    entry: &SemEntry,
    lane: Option<i64>,
) -> Option<i64> {
    let recurse = |expression| eval_imm(expression, insn, entry, lane);
    match expression {
        ImmExprRef::Lit(value) => Some(value),
        ImmExprRef::DstWidth => Some(i64::from(insn?.operand_width())),
        ImmExprRef::DstWidthX2 => i64::from(insn?.operand_width()).checked_mul(2),
        ImmExprRef::HalfDst => Some(i64::from(insn?.operand_width() / 2)),
        ImmExprRef::OperandWidth(index) => {
            Some(i64::from(operand_bits(insn?.operand(usize::from(index)))))
        }
        ImmExprRef::OperandVectorWidth(index) => {
            let insn = insn?;
            let bits = insn
                .operand_vector_bits(usize::from(index))
                .unwrap_or_else(|| operand_bits(insn.operand(usize::from(index))));
            Some(i64::from(bits))
        }
        ImmExprRef::ElemBits => Some(i64::from(
            insn?.vector_shape().map_or(insn?.operand_width(), |v| v.0),
        )),
        ImmExprRef::LaneCount => Some(i64::from(insn?.vector_shape().map_or(1, |v| v.1))),
        ImmExprRef::OperandLane(index) => Some(i64::from(
            insn?.operand_lane(usize::from(index)).map_or(0, |v| v.1),
        )),
        ImmExprRef::OperandLaneBits(index) => Some(i64::from(
            insn?.operand_lane(usize::from(index)).map_or(0, |v| v.0),
        )),
        ImmExprRef::OperandShift(index) => Some(i64::from(
            insn?.operand_shift(usize::from(index)).unwrap_or(0),
        )),
        ImmExprRef::MemScale(index) => match insn?.operand(usize::from(index)) {
            OperandView::Memory(memory) => Some(i64::from(memory.index.map_or(1, |v| v.1))),
            _ => Some(1),
        },
        ImmExprRef::MemDisp(index) => match insn?.operand(usize::from(index)) {
            OperandView::Memory(memory) => Some(memory.displacement),
            _ => Some(0),
        },
        ImmExprRef::MemIndexWidth(index) => match insn?.operand(usize::from(index)) {
            OperandView::Memory(memory) => Some(i64::from(memory.index.map_or(0, |v| v.0.bits))),
            _ => Some(0),
        },
        ImmExprRef::Lane => lane,
        // Only the innermost lane is tracked here; an outer one is unknown.
        ImmExprRef::OuterLane(_) => None,
        ImmExprRef::InsnAddr => i64::try_from(insn?.address()).ok(),
        ImmExprRef::NextAddr => i64::try_from(insn?.next_address()).ok(),
        ImmExprRef::EntryNarrowBits => Some(i64::from(entry.narrow_bits)),
        ImmExprRef::ImmOfOperand(index) => match insn?.operand(usize::from(index)) {
            OperandView::Immediate(immediate) => immediate.try_unsigned_i64().ok(),
            _ => None,
        },
        ImmExprRef::SystemRegisterSelectorOfOperand(index) => {
            match insn?.operand(usize::from(index)) {
                OperandView::SystemRegister(selector) => i64::try_from(selector.encoding()).ok(),
                _ => None,
            }
        }
        ImmExprRef::OperandRegNum(index) => match insn?.operand(usize::from(index)) {
            OperandView::Register(register) => Some(i64::from(register.id.cid)),
            _ => Some(0),
        },
        ImmExprRef::StackWidth
        | ImmExprRef::AddrWidth
        | ImmExprRef::AddressSize
        | ImmExprRef::GuestAddrWidth => None,
        ImmExprRef::OperandRegisterShiftAmount(index) => Some(i64::from(
            insn?
                .operand_register_shift(usize::from(index))
                .map_or(0, |shift| shift.amount),
        )),
        ImmExprRef::OperandRegisterExtendAmount(index) => Some(i64::from(
            insn?
                .operand_register_extension(usize::from(index))
                .map_or(0, |extend| extend.amount),
        )),
        ImmExprRef::InsnWord => crate::vm::insn_word(insn?).map(i64::from),
        ImmExprRef::X86FpuOpcode => crate::vm::x86_fpu_opcode(insn?).map(i64::from),
        ImmExprRef::MemSegment(index) => Some(i64::from(crate::vm::mem_segment(insn?, index))),
        ImmExprRef::EmbeddedRounding => {
            crate::vm::embedded_rounding_selector(insn?.embedded_rounding())
        }
        ImmExprRef::Add(left, right) => recurse(*left)?.checked_add(recurse(*right)?),
        ImmExprRef::Sub(left, right) => recurse(*left)?.checked_sub(recurse(*right)?),
        ImmExprRef::Mul(left, right) => recurse(*left)?.checked_mul(recurse(*right)?),
        ImmExprRef::Shl(left, right) => {
            let shift = u32::try_from(recurse(*right)?).ok()?;
            recurse(*left)?.checked_shl(shift)
        }
        ImmExprRef::Shr(left, right) => {
            let shift = u32::try_from(recurse(*right)?).ok()?;
            recurse(*left)?.checked_shr(shift)
        }
        ImmExprRef::And(left, right) => Some(recurse(*left)? & recurse(*right)?),
        ImmExprRef::Xor(left, right) => Some(recurse(*left)? ^ recurse(*right)?),
        ImmExprRef::Div(left, right) => {
            let divisor = recurse(*right)?;
            if divisor == 0 {
                Some(0)
            } else {
                recurse(*left)?.checked_div(divisor)
            }
        }
        ImmExprRef::Mask(bits) => {
            let bits = u32::try_from(recurse(*bits)?).ok()?;
            if bits >= 63 {
                None
            } else {
                1_i64.checked_shl(bits)?.checked_sub(1)
            }
        }
    }
}

// ───────────── Flag reads the decoded form can never observe ─────────────

/// Whether the program reads a status flag anywhere.
fn reads_a_flag(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| match *op {
        MicroOpRef::ReadFlag { .. } => true,
        MicroOpRef::ReadReg {
            reg: RegRef::Named(id),
            ..
        } => id.role == RegisterRole::Flag,
        MicroOpRef::StaticIf { then, els, .. } => reads_a_flag(then) || reads_a_flag(els),
        MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => reads_a_flag(body),
        _ => false,
    })
}

/// The flag reads (by op address) whose value reaches no effect on the path
/// the decoded instruction selects.
///
/// A program authored for every count of a shift reads the incoming flags to
/// preserve them when the masked count is zero; with an immediate count that
/// merge is a `Select` on a constant, and the read feeds nothing. The mask
/// must not report such a read: a consumer would keep every flag live before
/// every shift by an immediate.
///
/// Two structured passes over the program. Forward: every slot computed from
/// the decoded form alone (an immediate operand, a `Const`, and the integer
/// arithmetic, compares, extensions and selects over those) is evaluated, and
/// every `Select` whose condition is known records the arm it takes. Backward:
/// slot liveness in the sense of [`crate::vm`]'s dead-slot elimination, with
/// every register or flag write, every memory event, fault, fence, intrinsic
/// and control op as a root, and a folded `Select` reading only its taken arm.
/// A flag read none of whose results is live is dead. Static branches the
/// decoded form does not resolve keep the union of both arms; a loop body is
/// iterated to a fixed point, and nothing inside a loop is folded.
fn dead_flag_reads(
    program: &SemProgramRef<'_>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> HashSet<usize> {
    let n_slots = usize::from(program.n_slots);
    let mut forward = StaticSlots {
        insn,
        entry,
        known: vec![None; n_slots],
        folded: HashMap::new(),
    };
    forward.walk(program.ops, false);
    let mut backward = DeadFlagReads {
        insn,
        entry,
        folded: forward.folded,
        dead: HashSet::new(),
    };
    let mut live = vec![false; n_slots];
    backward.walk(program.ops, &mut live, true);
    backward.dead
}

/// A slot value that follows from the decoded form alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Known {
    value: u128,
    bits: u16,
}

impl Known {
    fn new(value: u128, bits: u16) -> Option<Self> {
        (1..=128).contains(&bits).then(|| Self {
            value: value & low_mask_u128(bits),
            bits,
        })
    }

    fn signed(self) -> i128 {
        let shift = 128 - u32::from(self.bits);
        ((self.value << shift) as i128) >> shift
    }

    fn is_true(self) -> bool {
        self.value != 0
    }
}

fn low_mask_u128(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn fold_binop(op: BinOp, a: Known, b: Known, bits: u16) -> Option<Known> {
    if a.bits != bits || b.bits != bits {
        return None;
    }
    let in_range_shift = || (b.value < u128::from(bits)).then_some(b.value as u32);
    let value = match op {
        BinOp::Add => a.value.wrapping_add(b.value),
        BinOp::Sub => a.value.wrapping_sub(b.value),
        BinOp::Mul => a.value.wrapping_mul(b.value),
        BinOp::And => a.value & b.value,
        BinOp::Or => a.value | b.value,
        BinOp::Xor => a.value ^ b.value,
        BinOp::Shl => a.value << in_range_shift()?,
        BinOp::LShr => a.value >> in_range_shift()?,
        BinOp::AShr => (a.signed() >> in_range_shift()?) as u128,
        BinOp::Rol => rotate_left(a.value, in_range_shift()?, bits),
        BinOp::Ror => rotate_left(a.value, u32::from(bits) - in_range_shift()?, bits),
        // A zero divisor is a fault or an architectural choice: never folded.
        BinOp::UDiv => a.value.checked_div(b.value)?,
        BinOp::URem => a.value.checked_rem(b.value)?,
        BinOp::SDiv => a.signed().checked_div(b.signed())? as u128,
        BinOp::SRem => a.signed().checked_rem(b.signed())? as u128,
        _ => return None,
    };
    Known::new(value, bits)
}

fn rotate_left(value: u128, count: u32, bits: u16) -> u128 {
    let width = u32::from(bits);
    let count = count % width;
    if count == 0 {
        return value;
    }
    (value << count) | (value >> (width - count))
}

fn fold_unop(op: UnOp, a: Known, bits: u16) -> Option<Known> {
    if a.bits != bits {
        return None;
    }
    let value = match op {
        UnOp::Not => !a.value,
        UnOp::Neg => a.value.wrapping_neg(),
        UnOp::Popcnt => u128::from(a.value.count_ones()),
        _ => return None,
    };
    Known::new(value, bits)
}

fn fold_cmp(op: CmpOp, a: Known, b: Known) -> Option<Known> {
    if a.bits != b.bits {
        return None;
    }
    let (sa, sb) = (a.signed(), b.signed());
    let truth = match op {
        CmpOp::Eq => a.value == b.value,
        CmpOp::Ne => a.value != b.value,
        CmpOp::ULt => a.value < b.value,
        CmpOp::ULe => a.value <= b.value,
        CmpOp::UGt => a.value > b.value,
        CmpOp::UGe => a.value >= b.value,
        CmpOp::SLt => sa < sb,
        CmpOp::SLe => sa <= sb,
        CmpOp::SGt => sa > sb,
        CmpOp::SGe => sa >= sb,
    };
    Known::new(u128::from(truth), 1)
}

/// Forward evaluation of the slots the decoded form determines.
struct StaticSlots<'i> {
    insn: &'i dyn InsnView,
    entry: &'i SemEntry,
    known: Vec<Option<Known>>,
    /// `Select` ops (by address) whose condition is known, and the arm taken.
    folded: HashMap<usize, bool>,
}

impl StaticSlots<'_> {
    fn slot(&self, slot: Slot) -> Option<Known> {
        self.known.get(usize::from(slot)).copied().flatten()
    }

    fn set(&mut self, slot: Slot, value: Option<Known>) {
        if let Some(entry) = self.known.get_mut(usize::from(slot)) {
            *entry = value;
        }
    }

    fn bits(&self, width: ImmExprRef<'_>) -> Option<u16> {
        eval_imm(width, Some(self.insn), self.entry, None).and_then(|bits| u16::try_from(bits).ok())
    }

    fn forget_defs(&mut self, op: &MicroOpRef<'_>) {
        for def in leaf_slots(op, self.insn).defs {
            self.set(def, None);
        }
    }

    /// Walk `ops` in execution order. `true` when the walk terminates in a
    /// `Fault` or `Return`.
    fn walk(&mut self, ops: &[MicroOpRef<'_>], in_loop: bool) -> bool {
        for op in ops {
            match *op {
                MicroOpRef::StaticIf { pred, then, els } => {
                    match eval_pred(self.insn, self.entry, pred, None) {
                        Some(true) => {
                            if self.walk(then, in_loop) {
                                return true;
                            }
                        }
                        Some(false) => {
                            if self.walk(els, in_loop) {
                                return true;
                            }
                        }
                        None => {
                            let before = self.known.clone();
                            let then_terminates = self.walk(then, in_loop);
                            let after_then = std::mem::replace(&mut self.known, before);
                            let els_terminates = self.walk(els, in_loop);
                            match (then_terminates, els_terminates) {
                                (true, true) => return true,
                                (true, false) => {}
                                (false, true) => self.known = after_then,
                                (false, false) => {
                                    for (slot, then_value) in self.known.iter_mut().zip(after_then)
                                    {
                                        if *slot != then_value {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                MicroOpRef::Unroll { body, .. } => {
                    self.walk(body, true);
                }
                MicroOpRef::VLoop { active, body, .. } => {
                    self.set(active, None);
                    self.walk(body, true);
                }
                MicroOpRef::Fault { .. } | MicroOpRef::Return(_) => return true,
                _ => self.leaf(op, in_loop),
            }
        }
        false
    }

    fn leaf(&mut self, op: &MicroOpRef<'_>, in_loop: bool) {
        if in_loop {
            self.forget_defs(op);
            return;
        }
        let (dst, value) = match *op {
            MicroOpRef::ReadOp { dst, op: index, w } => {
                let index = usize::from(index);
                let value = (index < self.insn.operand_count())
                    .then(|| self.insn.operand(index))
                    .and_then(|operand| match operand {
                        OperandView::Immediate(immediate) => immediate.try_u128().ok(),
                        _ => None,
                    })
                    .and_then(|value| Known::new(value, self.bits(w)?));
                (dst, value)
            }
            MicroOpRef::Const { dst, val, w } => (
                dst,
                eval_imm(val, Some(self.insn), self.entry, None)
                    .and_then(|value| Known::new(value as u128, self.bits(w)?)),
            ),
            MicroOpRef::Snapshot { dst, a, .. } => (dst, self.slot(a)),
            MicroOpRef::Zext { dst, a, w } | MicroOpRef::Trunc { dst, a, w } => (
                dst,
                self.slot(a)
                    .and_then(|known| Known::new(known.value, self.bits(w)?)),
            ),
            MicroOpRef::Sext { dst, a, w } => (
                dst,
                self.slot(a)
                    .and_then(|known| Known::new(known.signed() as u128, self.bits(w)?)),
            ),
            MicroOpRef::BinOp { dst, op, a, b, w } => (
                dst,
                self.slot(a)
                    .zip(self.slot(b))
                    .and_then(|(a, b)| fold_binop(op, a, b, self.bits(w)?)),
            ),
            MicroOpRef::UnOp { dst, op, a, w } => (
                dst,
                self.slot(a).and_then(|a| fold_unop(op, a, self.bits(w)?)),
            ),
            MicroOpRef::Cmp { dst, op, a, b } => (
                dst,
                self.slot(a)
                    .zip(self.slot(b))
                    .and_then(|(a, b)| fold_cmp(op, a, b)),
            ),
            MicroOpRef::Select { dst, cond, a, b } => match self.slot(cond) {
                Some(cond) => {
                    let taken = cond.is_true();
                    self.folded.insert(op_address(op), taken);
                    (dst, self.slot(if taken { a } else { b }))
                }
                None => (dst, None),
            },
            _ => {
                self.forget_defs(op);
                return;
            }
        };
        self.set(dst, value);
    }
}

/// Backward slot liveness that finds the flag reads nothing observes.
struct DeadFlagReads<'i> {
    insn: &'i dyn InsnView,
    entry: &'i SemEntry,
    folded: HashMap<usize, bool>,
    dead: HashSet<usize>,
}

impl DeadFlagReads<'_> {
    /// Walk `ops` backward. On entry `live` holds the slots live after the
    /// slice; on return, the slots live before it. Dead flag reads are
    /// recorded only when `record` is set (a loop body is first iterated to
    /// its fixed point without recording).
    fn walk(&mut self, ops: &[MicroOpRef<'_>], live: &mut [bool], record: bool) {
        for op in ops.iter().rev() {
            match *op {
                MicroOpRef::StaticIf { pred, then, els } => {
                    match eval_pred(self.insn, self.entry, pred, None) {
                        Some(true) => self.walk(then, live, record),
                        Some(false) => self.walk(els, live, record),
                        None => {
                            let mut other = live.to_vec();
                            self.walk(then, live, record);
                            self.walk(els, &mut other, record);
                            for (slot, other) in live.iter_mut().zip(other) {
                                *slot |= other;
                            }
                        }
                    }
                }
                MicroOpRef::Unroll { body, .. } => self.loop_body(body, live, record, None),
                MicroOpRef::VLoop {
                    count,
                    active,
                    body,
                    ..
                } => {
                    self.loop_body(body, live, record, Some(active));
                    if let Some(slot) = live.get_mut(usize::from(count)) {
                        *slot = true;
                    }
                }
                MicroOpRef::Fault { .. } | MicroOpRef::Return(_) => {
                    // Nothing after a terminator executes on its path.
                    live.fill(false);
                    self.leaf(op, live, record);
                }
                _ => self.leaf(op, live, record),
            }
        }
    }

    /// `live` at the loop header is the exit set joined with the body's
    /// liveness under that same header set; the sets only grow.
    fn loop_body(
        &mut self,
        body: &[MicroOpRef<'_>],
        live: &mut [bool],
        record: bool,
        active: Option<Slot>,
    ) {
        let exit = live.to_vec();
        loop {
            let mut through = live.to_vec();
            self.walk(body, &mut through, false);
            if let Some(slot) = active.and_then(|active| through.get_mut(usize::from(active))) {
                *slot = false;
            }
            let mut next = exit.clone();
            for (slot, through) in next.iter_mut().zip(&through) {
                *slot |= through;
            }
            if next == live {
                break;
            }
            live.copy_from_slice(&next);
        }
        if record {
            let mut through = live.to_vec();
            self.walk(body, &mut through, true);
        }
    }

    fn leaf(&mut self, op: &MicroOpRef<'_>, live: &mut [bool], record: bool) {
        let LeafSlots {
            effect,
            defs,
            mut uses,
        } = leaf_slots(op, self.insn);
        if let MicroOpRef::Select { a, b, .. } = *op
            && let Some(&taken) = self.folded.get(&op_address(op))
        {
            uses.clear();
            uses.push(if taken { a } else { b });
        }
        let is_root = !matches!(effect, LeafEffect::Pure);
        let needed = is_root
            || defs
                .iter()
                .any(|&def| live.get(usize::from(def)).copied().unwrap_or(false));
        for &def in &defs {
            if let Some(slot) = live.get_mut(usize::from(def)) {
                *slot = false;
            }
        }
        if !needed {
            let flag_read = match *op {
                MicroOpRef::ReadFlag { .. } => true,
                MicroOpRef::ReadReg {
                    reg: RegRef::Named(id),
                    ..
                } => id.role == RegisterRole::Flag,
                _ => false,
            };
            if record && flag_read {
                self.dead.insert(op_address(op));
            }
            return;
        }
        for &used in &uses {
            if let Some(slot) = live.get_mut(usize::from(used)) {
                *slot = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::FlowClass;
    use crate::fidelity::{DeterminismClass, ObservableFacets, SemanticFidelity};
    use crate::memory::{
        AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicScope, AtomicUnit, FenceAccess,
        FenceCompletion, FenceDomain, FenceKind, FenceScope, ReservationAction,
    };
    use crate::operand::{AddrSpace, DecodedImmediate};
    use crate::ops::AtomicOp;
    use crate::vm::{AtomicEventSpec, EffectSpec, ImmExpr, MicroOp, SemProgram};

    const ARCH: u8 = 9;
    const R0: RegisterId = RegisterId::physical(0, ARCH);
    const R1: RegisterId = RegisterId::physical(1, ARCH);
    const FLAG_STORAGE: RegisterId = RegisterId::flag(7, ARCH);
    const EIGHT: ImmExpr = ImmExpr::Lit(8);
    const SIXTY_FOUR: ImmExpr = ImmExpr::Lit(64);

    fn faithful_entry() -> SemEntry {
        SemEntry::nop("TEST").fidelity(SemanticFidelity::exact(
            ObservableFacets::ALL,
            DeterminismClass::Deterministic,
        ))
    }

    #[test]
    fn register_alias_slices_and_flags_remain_distinct() {
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                MicroOp::ReadReg {
                    dst: 0,
                    reg: RegRef::Named(R0.at_offset(8)),
                    w: EIGHT,
                },
                MicroOp::Zext {
                    dst: 1,
                    a: 0,
                    w: SIXTY_FOUR,
                },
                MicroOp::WriteReg {
                    reg: RegRef::Named(R0),
                    src: 1,
                    w: SIXTY_FOUR,
                },
                MicroOp::ReadFlag {
                    dst: 0,
                    flag: Flag::Carry,
                },
                MicroOp::WriteFlag {
                    flag: Flag::Zero,
                    src: 0,
                },
                MicroOp::ReadReg {
                    dst: 0,
                    reg: RegRef::Named(FLAG_STORAGE),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(summary.register_effects.contains(&ProgramRegisterEffect {
            target: ProgramRegisterTarget::Slice(RegisterDesc::new(R0.at_offset(8), 8)),
            kind: ProgramRegisterEffectKind::Read,
            certainty: EffectCertainty::Always,
        }));
        assert!(summary.register_effects.contains(&ProgramRegisterEffect {
            target: ProgramRegisterTarget::Slice(RegisterDesc::new(R0, 64)),
            kind: ProgramRegisterEffectKind::Write,
            certainty: EffectCertainty::Always,
        }));
        assert!(summary.flag_effects.iter().any(|effect| {
            effect.target == ProgramFlagTarget::Conceptual(Flag::Carry)
                && effect.kind == ProgramFlagEffectKind::Read
        }));
        assert!(summary.flag_effects.iter().any(|effect| {
            effect.target == ProgramFlagTarget::Conceptual(Flag::Zero)
                && effect.kind == ProgramFlagEffectKind::Write
        }));
        assert!(summary.flag_effects.iter().any(|effect| {
            effect.target == ProgramFlagTarget::Storage(RegisterDesc::new(FLAG_STORAGE, 1))
                && effect.kind == ProgramFlagEffectKind::Read
        }));
    }

    #[test]
    fn a_compare_defines_its_status_slot() {
        // Dead-slot elimination and the known-value walk both take a leaf's
        // definitions from `leaf_slots`; a compare's status is one of them.
        let insn = TableEffectInsn {
            operands: Vec::new(),
        };
        let compares = [
            MicroOp::FpCompare {
                dst: 0,
                status: Some(1),
                pred: crate::FpCmp::Olt,
                a: 2,
                b: 3,
                w: ImmExpr::Lit(32),
            },
            MicroOp::VecFpCompare {
                dst: 0,
                status: Some(1),
                pred: crate::FpCmp::Olt,
                a: 2,
                b: 3,
                elem_bits: ImmExpr::Lit(32),
                lanes: ImmExpr::Lit(4),
            },
        ];
        for op in &compares {
            let slots = leaf_slots(op, &insn);
            assert!(matches!(slots.effect, LeafEffect::Pure), "{op:?}");
            assert_eq!(slots.defs.as_slice(), &[0, 1], "{op:?}");
            assert_eq!(slots.uses.as_slice(), &[2, 3], "{op:?}");
        }
    }

    #[derive(Clone)]
    struct TestInsn {
        operands: Vec<OperandView>,
        mask: Option<crate::WriteMask>,
        ordering: MemoryOrdering,
        failure: CompareExchangeFailureOrdering,
    }

    impl InsnView for TestInsn {
        fn operand_count(&self) -> usize {
            self.operands.len()
        }
        fn operand(&self, i: usize) -> OperandView {
            self.operands[i].clone()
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
        fn write_mask(&self) -> Option<crate::WriteMask> {
            self.mask
        }
        fn atomic_ordering(&self) -> MemoryOrdering {
            self.ordering
        }
        fn compare_exchange_failure_ordering(&self) -> CompareExchangeFailureOrdering {
            self.failure
        }
    }

    #[derive(Clone)]
    struct TableEffectInsn {
        operands: Vec<OperandView>,
    }

    impl InsnView for TableEffectInsn {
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
            Some((8, 16))
        }
    }

    #[test]
    fn vector_table_lookup_effects_cover_every_list_member_and_tbx_merge() {
        static TBL: SemProgram = SemProgram::new(
            0,
            &[
                MicroOp::VectorTableLookup {
                    dst: 0,
                    table: 1,
                    indices: 2,
                    preserve_out_of_range: false,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        static TBX: SemProgram = SemProgram::new(
            0,
            &[
                MicroOp::VectorTableLookup {
                    dst: 0,
                    table: 1,
                    indices: 2,
                    preserve_out_of_range: true,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let register = |number| RegisterDesc::new(RegisterId::physical(number, ARCH), 128);
        let destination = register(10);
        let tables = [register(11), register(12), register(13), register(14)];
        let indices = register(15);
        let instruction = TableEffectInsn {
            operands: vec![
                OperandView::Register(destination),
                OperandView::MultiReg(tables.into_iter().collect()),
                OperandView::Register(indices),
            ],
        };
        let entry = faithful_entry();

        for (program, preserve_destination) in [(&TBL, false), (&TBX, true)] {
            let summary = infer_program_effects_for_insn(program, &instruction, &entry).unwrap();
            for register in tables {
                assert!(summary.register_effects.contains(&ProgramRegisterEffect {
                    target: ProgramRegisterTarget::Slice(register),
                    kind: ProgramRegisterEffectKind::Read,
                    certainty: EffectCertainty::Always,
                }));
            }
            assert!(summary.register_effects.contains(&ProgramRegisterEffect {
                target: ProgramRegisterTarget::Slice(indices),
                kind: ProgramRegisterEffectKind::Read,
                certainty: EffectCertainty::Always,
            }));
            assert!(summary.register_effects.contains(&ProgramRegisterEffect {
                target: ProgramRegisterTarget::Slice(destination),
                kind: ProgramRegisterEffectKind::Write,
                certainty: EffectCertainty::Always,
            }));
            assert_eq!(
                summary.register_effects.contains(&ProgramRegisterEffect {
                    target: ProgramRegisterTarget::Slice(destination),
                    kind: ProgramRegisterEffectKind::Read,
                    certainty: EffectCertainty::Always,
                }),
                preserve_destination
            );

            let generic = infer_program_effects(program, &entry).unwrap();
            assert!(generic.operand_effects.contains(&ProgramOperandEffect {
                operand: 1,
                kind: ProgramOperandEffectKind::ReadRegisterList,
                certainty: EffectCertainty::Always,
            }));
            assert!(generic.operand_effects.contains(&ProgramOperandEffect {
                operand: 2,
                kind: ProgramOperandEffectKind::ReadValue,
                certainty: EffectCertainty::Always,
            }));
            assert!(generic.operand_effects.contains(&ProgramOperandEffect {
                operand: 0,
                kind: ProgramOperandEffectKind::WriteValue,
                certainty: EffectCertainty::Always,
            }));
            assert_eq!(
                generic.operand_effects.contains(&ProgramOperandEffect {
                    operand: 0,
                    kind: ProgramOperandEffectKind::ReadValue,
                    certainty: EffectCertainty::Always,
                }),
                preserve_destination
            );
        }
    }

    #[test]
    fn concrete_operand_memory_resolves_address_writeback_and_faults() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::ReadOp {
                    dst: 0,
                    op: 0,
                    w: SIXTY_FOUR,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let memory = MemoryView {
            base: Some(RegisterDesc::new(R0, 64)),
            index: Some((RegisterDesc::new(R1, 64), 1)),
            index_signed: false,
            displacement: 8,
            size_bits: 64,
            segment: None,
            writeback: Writeback::PostRegister(RegisterDesc::new(R1, 64)),
            space: AddrSpace::Data,
        };
        let insn = TestInsn {
            operands: vec![OperandView::Memory(memory)],
            mask: None,
            ordering: MemoryOrdering::Unknown,
            failure: CompareExchangeFailureOrdering::Unknown,
        };
        let summary = infer_program_effects_for_insn(&PROGRAM, &insn, &faithful_entry()).unwrap();
        assert!(summary.memory_effects.iter().any(|effect| {
            effect.kind == MemoryEventKind::Read
                && effect.source == ProgramMemorySource::DecodedOperand(0)
        }));
        assert!(summary.register_effects.iter().any(|effect| {
            effect.target == ProgramRegisterTarget::Slice(RegisterDesc::new(R0, 64))
                && effect.kind == ProgramRegisterEffectKind::Write
        }));
        assert!(summary.register_effects.iter().any(|effect| {
            effect.target == ProgramRegisterTarget::Slice(RegisterDesc::new(R1, 64))
                && effect.kind == ProgramRegisterEffectKind::Read
        }));
        assert!(summary
            .fault_effects
            .iter()
            .any(|effect| effect.source == ProgramFaultSource::Memory));
    }

    #[test]
    fn write_probe_reports_a_write_probe_memory_effect() {
        static PROGRAM: SemProgram = SemProgram::new(
            2,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x4000),
                    w: SIXTY_FOUR,
                },
                MicroOp::Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::ProbeWrite {
                    addr: 0,
                    cond: None,
                    w: ImmExpr::Lit(32),
                },
                MicroOp::ProbeWrite {
                    addr: 0,
                    cond: Some(1),
                    w: SIXTY_FOUR,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        let probes: Vec<_> = summary
            .memory_effects
            .iter()
            .filter(|effect| effect.kind == MemoryEventKind::WriteProbe)
            .collect();
        assert!(probes.iter().any(|effect| {
            effect.source == ProgramMemorySource::ExplicitAddress
                && effect.width == ProgramEffectWidth::Exact(32)
                && effect.certainty == EffectCertainty::Always
        }));
        assert!(probes.iter().any(|effect| {
            effect.width == ProgramEffectWidth::Exact(64)
                && effect.certainty == EffectCertainty::Conditional
        }));
        assert!(!summary
            .memory_effects
            .iter()
            .any(|effect| effect.kind == MemoryEventKind::Write));
    }

    #[test]
    fn atomic_fence_and_progress_ordering_are_inferred() {
        const ACCESS: AtomicAccess = AtomicAccess {
            unit: AtomicUnit::Access,
            scope: AtomicScope::System,
            domain: AtomicDomain::FullSystem,
            group: None,
            interleaving: AtomicInterleaving::EventIndivisible,
        };
        const EVENT: AtomicEventSpec = AtomicEventSpec::new(
            0,
            MemoryOrderingSource::Instruction,
            ACCESS,
            ReservationAction::None,
        );
        const FENCE: FenceRequest = FenceRequest::new(
            FenceKind::Memory,
            MemoryOrdering::SequentiallyConsistent,
            FenceScope::System,
            FenceDomain::FullSystem,
            FenceAccess::ReadsAndWrites,
            FenceCompletion::OrderingOnly,
        );
        static PROGRAM: SemProgram = SemProgram::new(
            4,
            &[
                MicroOp::Transaction {
                    model: TransactionModel::Progressive,
                },
                MicroOp::Progress {
                    model: ProgressModel::CanonicalPrefix,
                },
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: SIXTY_FOUR,
                },
                MicroOp::Const {
                    dst: 1,
                    val: ImmExpr::Lit(1),
                    w: SIXTY_FOUR,
                },
                MicroOp::AtomicRmw {
                    dst: 2,
                    op: AtomicOp::Add,
                    addr: 0,
                    val: 1,
                    w: SIXTY_FOUR,
                    event: EVENT,
                },
                MicroOp::Fence {
                    request: FenceSpec::Explicit(FENCE),
                },
                MicroOp::Commit,
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let insn = TestInsn {
            operands: vec![OperandView::Memory(MemoryView::base(
                RegisterDesc::new(R0, 64),
                64,
            ))],
            mask: None,
            ordering: MemoryOrdering::AcquireRelease,
            failure: CompareExchangeFailureOrdering::Unknown,
        };
        let summary = infer_program_effects_for_insn(&PROGRAM, &insn, &faithful_entry()).unwrap();
        assert!(summary.ordering_effects.iter().any(|effect| matches!(
            effect.effect,
            ProgramOrderingEffect::Atomic {
                ordering: ProgramMemoryOrdering::Explicit(MemoryOrdering::AcquireRelease),
                ..
            }
        )));
        assert!(summary.memory_effects.iter().any(|effect| {
            effect.kind == MemoryEventKind::ReadModifyWrite
                && effect.atomicity == Atomicity::Atomic(ACCESS)
                && effect.reservation == ReservationAction::None
        }));
        assert!(summary.ordering_effects.iter().any(|effect| matches!(
            effect.effect,
            ProgramOrderingEffect::Fence(ProgramFenceEffect::Explicit(FENCE))
        )));
        assert!(summary.ordering_effects.iter().any(|effect| {
            effect.effect == ProgramOrderingEffect::Transaction(TransactionModel::Progressive)
        }));
        assert!(summary.ordering_effects.iter().any(|effect| {
            effect.effect == ProgramOrderingEffect::Progress(ProgressModel::CanonicalPrefix)
        }));
        assert!(summary
            .ordering_effects
            .iter()
            .any(|effect| effect.effect == ProgramOrderingEffect::Commit));
    }

    #[test]
    fn fault_and_terminal_control_are_not_collapsed() {
        const DE: crate::FaultKind =
            crate::FaultKind::new("#DE", FaultTrigger::DivByZero, FaultClass::Fault);
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::TrapIf { cond: 0, kind: DE },
                MicroOp::Return(EffectSpec::Trap {
                    kind: crate::FaultKind::software("INT3"),
                    payload: crate::TrapPayloadSpec::None,
                }),
            ],
        );
        let summary = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(summary
            .control_effects
            .contains(&(ProgramControlEffect::Trap, EffectCertainty::Conditional)));
        assert!(summary
            .control_effects
            .contains(&(ProgramControlEffect::Trap, EffectCertainty::Always)));
        assert_eq!(summary.fault_effects.len(), 2);
    }

    #[test]
    fn conditional_terminal_trap_reports_both_conditional_exits() {
        const OF: crate::FaultKind =
            crate::FaultKind::new("#OF", FaultTrigger::Overflow, FaultClass::Trap);
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Return(EffectSpec::ConditionalTrap {
                    cond: 0,
                    kind: OF,
                    payload: crate::TrapPayloadSpec::implicit_vector(4),
                }),
            ],
        );
        let summary = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(summary
            .control_effects
            .contains(&(ProgramControlEffect::Trap, EffectCertainty::Conditional)));
        assert!(summary.control_effects.contains(&(
            ProgramControlEffect::FallThrough,
            EffectCertainty::Conditional
        )));
        assert_eq!(summary.fault_effects.len(), 1);
        assert_eq!(
            summary.fault_effects[0].certainty,
            EffectCertainty::Conditional
        );
        assert_eq!(
            summary.fault_effects[0]
                .kind
                .as_ref()
                .map(|kind| kind.trigger),
            Some(FaultTrigger::Overflow)
        );
    }

    #[test]
    fn declaration_check_reports_the_exact_missing_effect() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::ReadFlag {
                    dst: 0,
                    flag: Flag::Carry,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let inferred = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        let mut declaration = inferred.clone();
        declaration.flag_effects.clear();
        let error =
            check_faithful_program_effects(&PROGRAM, &faithful_entry(), &declaration).unwrap_err();
        assert!(matches!(
            error,
            ProgramEffectValidationError::Declaration(ProgramEffectDeclarationMismatch {
                mismatches,
            }) if matches!(mismatches.as_slice(), [ProgramEffectMismatch::MissingFlagEffect(_)])
        ));
    }

    #[test]
    fn non_exact_fidelity_cannot_use_the_faithful_check() {
        static PROGRAM: SemProgram =
            SemProgram::new(0, &[MicroOp::Return(EffectSpec::FallThrough)]);
        let entry = SemEntry::nop("UNKNOWN");
        let error =
            check_faithful_program_effects(&PROGRAM, &entry, &ProgramEffectSummary::default())
                .unwrap_err();
        assert!(matches!(
            error,
            ProgramEffectValidationError::NonFaithfulProgram {
                coverage: SemanticCoverage::Unknown
            }
        ));
    }

    #[test]
    fn opaque_unknown_dimensions_must_be_declared_unknown() {
        const SPEC: OpaqueIntrinsicSpecRef<'static> =
            OpaqueIntrinsicSpecRef::environment("external.state", true);
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[
                MicroOp::OpaqueIntrinsic {
                    dsts: &[],
                    args: &[],
                    w: ImmExpr::Lit(1),
                    descriptor: OpaqueIntrinsicTemplateRef::Borrowed(SPEC),
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let inferred = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(inferred
            .ordering_effects
            .iter()
            .any(|effect| effect.effect == ProgramOrderingEffect::VolatileOpaque));
        assert!(inferred.control_effects.contains(&(
            ProgramControlEffect::OpaqueFallThrough,
            EffectCertainty::Always
        )));
    }

    #[test]
    fn structured_opaque_unknowns_are_not_guessed_away() {
        const BASE: OpaqueIntrinsicSpecRef<'static> =
            OpaqueIntrinsicSpecRef::environment("unmodeled.boundary", false);
        const SPEC: OpaqueIntrinsicSpecRef<'static> = OpaqueIntrinsicSpecRef {
            memory: OpaqueMemoryBehaviorRef::Unknown,
            faults: OpaqueFaultBehaviorRef::Unknown,
            control: OpaqueControlBehavior::Unknown,
            fidelity: SemanticFidelity {
                facets: ObservableFacets::ALL,
                ..BASE.fidelity
            },
            ..BASE
        };
        static PROGRAM: SemProgram = SemProgram::new(
            0,
            &[
                MicroOp::OpaqueIntrinsic {
                    dsts: &[],
                    args: &[],
                    w: ImmExpr::Lit(1),
                    descriptor: OpaqueIntrinsicTemplateRef::Borrowed(SPEC),
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let inferred = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(inferred
            .unknown_dimensions
            .contains(EffectDimensions::MEMORY));
        assert!(inferred
            .unknown_dimensions
            .contains(EffectDimensions::FAULTS));
        assert!(inferred
            .unknown_dimensions
            .contains(EffectDimensions::CONTROL));

        let mut declaration = inferred.clone();
        declaration.unknown_dimensions = EffectDimensions::NONE;
        let error = declaration.check_covers(&inferred).unwrap_err();
        assert_eq!(error.mismatches.len(), 3);
        assert!(error
            .mismatches
            .iter()
            .all(|mismatch| matches!(mismatch, ProgramEffectMismatch::MissingUnknownDimension(_))));
    }

    #[test]
    fn concrete_static_if_drops_the_unselected_effect_arm() {
        static THEN: &[MicroOp] = &[MicroOp::WriteFlag {
            flag: Flag::Zero,
            src: 0,
        }];
        static ELSE: &[MicroOp] = &[MicroOp::WriteFlag {
            flag: Flag::Carry,
            src: 0,
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::StaticIf {
                    pred: BuildPred::DstWidthEq(64),
                    then: THEN,
                    els: ELSE,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let insn = TestInsn {
            operands: vec![],
            mask: None,
            ordering: MemoryOrdering::Unknown,
            failure: CompareExchangeFailureOrdering::Unknown,
        };
        let summary = infer_program_effects_for_insn(&PROGRAM, &insn, &faithful_entry()).unwrap();
        assert!(summary
            .flag_effects
            .iter()
            .any(|effect| { effect.target == ProgramFlagTarget::Conceptual(Flag::Zero) }));
        assert!(!summary
            .flag_effects
            .iter()
            .any(|effect| { effect.target == ProgramFlagTarget::Conceptual(Flag::Carry) }));
    }

    /// A view whose only interesting property is the execution mode it carries.
    #[derive(Clone, Copy)]
    struct ModeInsn(Option<u16>);

    impl InsnView for ModeInsn {
        fn operand_count(&self) -> usize {
            0
        }
        fn operand(&self, _index: usize) -> OperandView {
            unreachable!("this view has no operands")
        }
        fn operand_width(&self) -> u16 {
            64
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            3
        }
        fn address(&self) -> u64 {
            0x1000
        }
        fn next_address(&self) -> u64 {
            0x1003
        }
        fn mode_addr_bits(&self) -> Option<u16> {
            self.0
        }
    }

    #[test]
    fn long_mode_selects_the_registers_the_execution_mode_has() {
        // The `VZEROUPPER` shape: a register every mode clears, and one that
        // exists — and is therefore cleared — only in 64-bit mode.
        static LONG_MODE_ONLY: &[MicroOp] = &[MicroOp::WriteReg {
            reg: RegRef::Named(R1),
            src: 0,
            w: SIXTY_FOUR,
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: SIXTY_FOUR,
                },
                MicroOp::WriteReg {
                    reg: RegRef::Named(R0),
                    src: 0,
                    w: SIXTY_FOUR,
                },
                MicroOp::StaticIf {
                    pred: BuildPred::LongMode,
                    then: LONG_MODE_ONLY,
                    els: &[],
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let write = |register, certainty| ProgramRegisterEffect {
            target: ProgramRegisterTarget::Slice(RegisterDesc::new(register, 64)),
            kind: ProgramRegisterEffectKind::Write,
            certainty,
        };

        for (mode, expected) in [
            // 64-bit mode takes the arm outright.
            (Some(64), Some(EffectCertainty::Always)),
            // A 32-bit mode does not have the register at all.
            (Some(32), None),
            // A view that carries no mode resolves neither arm, so the write
            // stays in the summary as a form-dependent possibility.
            (None, Some(EffectCertainty::FormDependent)),
        ] {
            let summary =
                infer_program_effects_for_insn(&PROGRAM, &ModeInsn(mode), &faithful_entry())
                    .unwrap();
            assert!(
                summary
                    .register_effects
                    .contains(&write(R0, EffectCertainty::Always)),
                "the mode-independent write is unconditional in every mode ({mode:?})"
            );
            let long_mode_write = summary
                .register_effects
                .iter()
                .find(|effect| {
                    effect.target == ProgramRegisterTarget::Slice(RegisterDesc::new(R1, 64))
                })
                .copied();
            assert_eq!(
                long_mode_write,
                expected.map(|certainty| write(R1, certainty)),
                "mode {mode:?}"
            );
        }
    }

    #[test]
    fn concrete_pc_operand_upgrades_fallthrough_in_the_summary() {
        const PC: RegisterId = RegisterId {
            cid: 15,
            arch: ARCH,
            offset: 0,
            role: RegisterRole::ProgramCounter,
        };
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x2000),
                    w: SIXTY_FOUR,
                },
                MicroOp::WriteOp { op: 0, src: 0 },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let insn = TestInsn {
            operands: vec![OperandView::Register(RegisterDesc::new(PC, 64))],
            mask: None,
            ordering: MemoryOrdering::Unknown,
            failure: CompareExchangeFailureOrdering::Unknown,
        };
        let summary = infer_program_effects_for_insn(&PROGRAM, &insn, &faithful_entry()).unwrap();
        assert!(summary
            .control_effects
            .contains(&(ProgramControlEffect::IndirectJump, EffectCertainty::Always)));
        assert!(!summary
            .control_effects
            .iter()
            .any(|(effect, _)| *effect == ProgramControlEffect::FallThrough));
    }

    #[test]
    fn a_statically_empty_unroll_has_no_body_effects() {
        static BODY: &[MicroOp] = &[MicroOp::WriteFlag {
            flag: Flag::Carry,
            src: 0,
        }];
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Unroll {
                    count: ImmExpr::Lit(0),
                    body: BODY,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary = infer_program_effects(&PROGRAM, &faithful_entry()).unwrap();
        assert!(summary.flag_effects.is_empty());
    }

    #[test]
    fn opaque_flag_storage_is_not_misclassified_as_a_gpr() {
        let entry = faithful_entry();
        let mut inferencer = Inferencer {
            entry: &entry,
            insn: None,
            summary: ProgramEffectSummary::default(),
            pc_write: false,
            possible_pc_write: false,
            dead_flag_reads: HashSet::new(),
        };
        inferencer.opaque_registers(
            &[crate::OpaqueRegisterEffect {
                target: OpaqueRegisterTarget::Storage(FLAG_STORAGE),
                effect: OpaqueRegisterEffectKind::ConservativeClobber,
            }],
            EffectCertainty::Always,
        );
        let summary = inferencer.summary;
        assert!(summary.register_effects.is_empty());
        assert!(summary.flag_effects.iter().any(|effect| matches!(
            effect.target,
            ProgramFlagTarget::Storage(RegisterDesc {
                id: FLAG_STORAGE,
                bits: 1
            })
        )));
    }

    // ───────── flag reads the decoded form can never observe ─────────

    /// A shift's preserve merge: the incoming carry is kept when the masked
    /// count operand is zero and replaced otherwise.
    static COUNT_MERGE: SemProgram = SemProgram::new(
        8,
        &[
            MicroOp::ReadOp {
                dst: 0,
                op: 1,
                w: SIXTY_FOUR,
            },
            MicroOp::Const {
                dst: 1,
                val: ImmExpr::Lit(0x3f),
                w: SIXTY_FOUR,
            },
            MicroOp::BinOp {
                dst: 2,
                op: BinOp::And,
                a: 0,
                b: 1,
                w: SIXTY_FOUR,
            },
            MicroOp::Const {
                dst: 3,
                val: ImmExpr::Lit(0),
                w: SIXTY_FOUR,
            },
            MicroOp::Cmp {
                dst: 4,
                op: CmpOp::Ne,
                a: 2,
                b: 3,
            },
            MicroOp::ReadFlag {
                dst: 5,
                flag: Flag::Carry,
            },
            MicroOp::Const {
                dst: 6,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(1),
            },
            MicroOp::Select {
                dst: 7,
                cond: 4,
                a: 6,
                b: 5,
            },
            MicroOp::WriteFlag {
                flag: Flag::Carry,
                src: 7,
            },
            MicroOp::Return(EffectSpec::FallThrough),
        ],
    );

    fn count_insn(count: OperandView) -> TestInsn {
        TestInsn {
            operands: vec![OperandView::Register(RegisterDesc::new(R0, 64)), count],
            mask: None,
            ordering: MemoryOrdering::Unknown,
            failure: CompareExchangeFailureOrdering::Unknown,
        }
    }

    fn immediate(value: u64) -> OperandView {
        OperandView::Immediate(DecodedImmediate::try_from_u64(value, 8).unwrap())
    }

    fn reads_carry(summary: &ProgramEffectSummary) -> bool {
        summary.flag_effects.iter().any(|effect| {
            effect.target == ProgramFlagTarget::Conceptual(Flag::Carry)
                && effect.kind == ProgramFlagEffectKind::Read
        })
    }

    fn writes_carry(summary: &ProgramEffectSummary) -> bool {
        summary.flag_effects.iter().any(|effect| {
            effect.target == ProgramFlagTarget::Conceptual(Flag::Carry)
                && effect.kind == ProgramFlagEffectKind::Write
        })
    }

    #[test]
    fn a_merge_on_a_non_zero_immediate_count_does_not_read_the_flag() {
        let summary = infer_program_effects_for_insn(
            &COUNT_MERGE,
            &count_insn(immediate(3)),
            &faithful_entry(),
        )
        .unwrap();
        assert!(!reads_carry(&summary));
        assert!(writes_carry(&summary));
    }

    #[test]
    fn a_merge_on_a_zero_or_masked_to_zero_count_reads_the_flag() {
        for count in [0, 64, 128] {
            let summary = infer_program_effects_for_insn(
                &COUNT_MERGE,
                &count_insn(immediate(count)),
                &faithful_entry(),
            )
            .unwrap();
            assert!(reads_carry(&summary), "count {count}");
        }
    }

    #[test]
    fn a_merge_on_a_register_count_reads_the_flag() {
        let summary = infer_program_effects_for_insn(
            &COUNT_MERGE,
            &count_insn(OperandView::Register(RegisterDesc::new(R1, 64))),
            &faithful_entry(),
        )
        .unwrap();
        assert!(reads_carry(&summary));
        let independent = infer_program_effects(&COUNT_MERGE, &faithful_entry()).unwrap();
        assert!(reads_carry(&independent));
    }

    #[test]
    fn a_folded_merge_keeps_a_read_that_also_feeds_an_effect() {
        static PROGRAM: SemProgram = SemProgram::new(
            8,
            &[
                MicroOp::ReadOp {
                    dst: 0,
                    op: 1,
                    w: SIXTY_FOUR,
                },
                MicroOp::Const {
                    dst: 3,
                    val: ImmExpr::Lit(0),
                    w: SIXTY_FOUR,
                },
                MicroOp::Cmp {
                    dst: 4,
                    op: CmpOp::Ne,
                    a: 0,
                    b: 3,
                },
                MicroOp::ReadFlag {
                    dst: 5,
                    flag: Flag::Carry,
                },
                MicroOp::Const {
                    dst: 6,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Select {
                    dst: 7,
                    cond: 4,
                    a: 6,
                    b: 5,
                },
                MicroOp::WriteFlag {
                    flag: Flag::Carry,
                    src: 7,
                },
                MicroOp::WriteFlag {
                    flag: Flag::Zero,
                    src: 5,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary =
            infer_program_effects_for_insn(&PROGRAM, &count_insn(immediate(3)), &faithful_entry())
                .unwrap();
        assert!(reads_carry(&summary));
    }

    #[test]
    fn an_unresolved_static_branch_keeps_the_read_either_arm_needs() {
        // `LongMode` is unresolved for a view without a mode: the summary is
        // the union of both arms, and the else arm reads the flag directly.
        static PROGRAM: SemProgram = SemProgram::new(
            8,
            &[
                MicroOp::ReadOp {
                    dst: 0,
                    op: 1,
                    w: SIXTY_FOUR,
                },
                MicroOp::Const {
                    dst: 3,
                    val: ImmExpr::Lit(0),
                    w: SIXTY_FOUR,
                },
                MicroOp::Cmp {
                    dst: 4,
                    op: CmpOp::Ne,
                    a: 0,
                    b: 3,
                },
                MicroOp::ReadFlag {
                    dst: 5,
                    flag: Flag::Carry,
                },
                MicroOp::Const {
                    dst: 6,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::StaticIf {
                    pred: BuildPred::LongMode,
                    then: &[MicroOp::Select {
                        dst: 7,
                        cond: 4,
                        a: 6,
                        b: 5,
                    }],
                    els: &[MicroOp::Snapshot {
                        dst: 7,
                        a: 5,
                        w: ImmExpr::Lit(1),
                    }],
                },
                MicroOp::WriteFlag {
                    flag: Flag::Carry,
                    src: 7,
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary =
            infer_program_effects_for_insn(&PROGRAM, &count_insn(immediate(3)), &faithful_entry())
                .unwrap();
        assert!(reads_carry(&summary));
    }

    #[test]
    fn a_merge_inside_a_loop_is_not_folded() {
        static PROGRAM: SemProgram = SemProgram::new(
            8,
            &[
                MicroOp::ReadOp {
                    dst: 0,
                    op: 1,
                    w: SIXTY_FOUR,
                },
                MicroOp::Const {
                    dst: 3,
                    val: ImmExpr::Lit(0),
                    w: SIXTY_FOUR,
                },
                MicroOp::ReadFlag {
                    dst: 5,
                    flag: Flag::Carry,
                },
                MicroOp::Const {
                    dst: 6,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Unroll {
                    count: ImmExpr::Lit(2),
                    body: &[
                        MicroOp::Cmp {
                            dst: 4,
                            op: CmpOp::Ne,
                            a: 0,
                            b: 3,
                        },
                        MicroOp::Select {
                            dst: 7,
                            cond: 4,
                            a: 6,
                            b: 5,
                        },
                        MicroOp::WriteFlag {
                            flag: Flag::Carry,
                            src: 7,
                        },
                    ],
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let summary =
            infer_program_effects_for_insn(&PROGRAM, &count_insn(immediate(3)), &faithful_entry())
                .unwrap();
        assert!(reads_carry(&summary));
    }
}
