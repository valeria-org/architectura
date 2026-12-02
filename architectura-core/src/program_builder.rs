//! Fallible authoring support for [`SemProgramRef`].
//!
//! The static micro-op representation deliberately remains a compact, const-
//! friendly wire shape. [`SemProgramBuilder`] complements it with an ergonomic
//! path for program generators and hand-authored definitions that do not need
//! to be `const`: destinations are allocated by the builder, typed
//! [`ProgramValue`] handles cannot be forged, and common operations accept only
//! values produced by the same builder. Advanced operations can still be added
//! through [`SemProgramBuilder::push_untyped`]; finalization always runs the
//! canonical semantic-program verifier, so the escape hatch cannot create a
//! [`BuiltSemProgram`] containing malformed semantics.
//!
//! A built program owns its top-level operation slice and can be inspected as a
//! borrowed [`SemProgramRef`]. Definitions that must enter a process-lifetime
//! static dispatch table can call [`BuiltSemProgram::leak_static`] explicitly.
//! Reclaimable runtime execution remains the role of the owned
//! `ExecutableProgram` path; this builder does not hide a leak or manufacture a
//! self-referential borrowed executable.
//! Generated and deserialized programs do not acquire trust from this API: all
//! VM execution entry points continue to verify at their trust boundary.

use core::fmt;
use std::sync::Arc;

use crate::choice::ChoiceTemplateRef;
use crate::fault::FaultKindRef;
use crate::flags::Flag;
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::ops::{BinOp, CmpOp, UnOp};
use crate::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgram, SemProgramRef, Slot};
use crate::{CompoundMemberSpec, RegisterId, SemanticProgramRevision, VerifyErrors, VerifyReport};

/// A slot reserved by one [`SemProgramBuilder`].
///
/// This handle is intentionally not a value: an untyped micro-op still has to
/// define the slot before reading it. Use [`Self::index`] only when authoring an
/// operation that the typed convenience methods do not yet cover; canonical
/// verification at [`SemProgramBuilder::finish`] checks its dataflow.
#[derive(Clone)]
pub struct ProgramSlot {
    index: Slot,
    owner: Arc<()>,
}

impl ProgramSlot {
    /// The compact raw slot index used by [`MicroOpRef`].
    #[must_use]
    pub const fn index(&self) -> Slot {
        self.index
    }
}

impl fmt::Debug for ProgramSlot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ProgramSlot")
            .field(&self.index)
            .finish()
    }
}

impl PartialEq for ProgramSlot {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.owner, &other.owner)
    }
}

impl Eq for ProgramSlot {}

/// A definitely-defined value produced by one [`SemProgramBuilder`].
///
/// Fields are private, so safe typed methods cannot accidentally consume an
/// uninitialized raw slot. Values are builder-scoped at runtime; passing one to
/// another builder returns [`SemProgramBuildError::ForeignValue`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramValue(ProgramSlot);

impl ProgramValue {
    /// The underlying slot, for advanced untyped authoring.
    ///
    /// Calling this opts out of the builder's local definite-assignment help,
    /// but not final canonical verification.
    #[must_use]
    pub const fn slot(&self) -> Slot {
        self.0.index
    }
}

/// One common straight-line unary family: read `source`, apply `operation`, and
/// write the result to `destination`.
///
/// The specification contains no program identity or revision. Those remain
/// properties of the [`SemProgramBuilder`] supplied to
/// [`StraightLineProgramSpec::build_with`], so one shape can be reused across a
/// family without collapsing the members' semantic provenance.
#[derive(Clone, Copy, Debug)]
pub struct UnaryToDestinationSpec<'a> {
    destination: u8,
    source: u8,
    operation: UnOp,
    width: ImmExprRef<'a>,
}

impl<'a> UnaryToDestinationSpec<'a> {
    #[must_use]
    pub const fn new(destination: u8, source: u8, operation: UnOp, width: ImmExprRef<'a>) -> Self {
        Self {
            destination,
            source,
            operation,
            width,
        }
    }

    #[must_use]
    pub const fn destination(self) -> u8 {
        self.destination
    }

    #[must_use]
    pub const fn source(self) -> u8 {
        self.source
    }

    #[must_use]
    pub const fn operation(self) -> UnOp {
        self.operation
    }

    #[must_use]
    pub const fn width(self) -> ImmExprRef<'a> {
        self.width
    }
}

/// One common straight-line binary family: read `left` and `right`, apply
/// `operation`, and write the result to `destination`.
#[derive(Clone, Copy, Debug)]
pub struct BinaryToDestinationSpec<'a> {
    destination: u8,
    left: u8,
    right: u8,
    operation: BinOp,
    width: ImmExprRef<'a>,
}

impl<'a> BinaryToDestinationSpec<'a> {
    #[must_use]
    pub const fn new(
        destination: u8,
        left: u8,
        right: u8,
        operation: BinOp,
        width: ImmExprRef<'a>,
    ) -> Self {
        Self {
            destination,
            left,
            right,
            operation,
            width,
        }
    }

    #[must_use]
    pub const fn destination(self) -> u8 {
        self.destination
    }

    #[must_use]
    pub const fn left(self) -> u8 {
        self.left
    }

    #[must_use]
    pub const fn right(self) -> u8 {
        self.right
    }

    #[must_use]
    pub const fn operation(self) -> BinOp {
        self.operation
    }

    #[must_use]
    pub const fn width(self) -> ImmExprRef<'a> {
        self.width
    }
}

/// One common straight-line comparison family: compare `left` and `right` and
/// write the resulting one-bit predicate to `destination`.
#[derive(Clone, Copy, Debug)]
pub struct CompareToDestinationSpec<'a> {
    destination: u8,
    left: u8,
    right: u8,
    operation: CmpOp,
    width: ImmExprRef<'a>,
}

impl<'a> CompareToDestinationSpec<'a> {
    #[must_use]
    pub const fn new(
        destination: u8,
        left: u8,
        right: u8,
        operation: CmpOp,
        width: ImmExprRef<'a>,
    ) -> Self {
        Self {
            destination,
            left,
            right,
            operation,
            width,
        }
    }

    #[must_use]
    pub const fn destination(self) -> u8 {
        self.destination
    }

    #[must_use]
    pub const fn left(self) -> u8 {
        self.left
    }

    #[must_use]
    pub const fn right(self) -> u8 {
        self.right
    }

    #[must_use]
    pub const fn operation(self) -> CmpOp {
        self.operation
    }

    #[must_use]
    pub const fn width(self) -> ImmExprRef<'a> {
        self.width
    }
}

/// Reusable description of a complete fall-through straight-line program.
///
/// [`Self::append_to`] composes the family body with a larger program. Use
/// [`Self::build_with`] when the body is the whole program: it appends the
/// terminal fall-through and invokes the same canonical verifier as
/// [`SemProgramBuilder::finish`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum StraightLineProgramSpec<'a> {
    Unary(UnaryToDestinationSpec<'a>),
    Binary(BinaryToDestinationSpec<'a>),
    Compare(CompareToDestinationSpec<'a>),
}

impl<'a> StraightLineProgramSpec<'a> {
    /// Append this reusable body without adding a terminal operation.
    pub fn append_to(
        self,
        builder: &mut SemProgramBuilder<'a>,
    ) -> Result<(), SemProgramBuildError> {
        match self {
            Self::Unary(specification) => {
                builder.unary_to_destination(specification)?;
            }
            Self::Binary(specification) => {
                builder.binary_to_destination(specification)?;
            }
            Self::Compare(specification) => {
                builder.compare_to_destination(specification)?;
            }
        }
        Ok(())
    }

    /// Build a complete fall-through program under the standard resource
    /// limits and default identity/revision.
    pub fn build(self) -> Result<BuiltSemProgram<'a>, SemProgramBuildError> {
        self.build_with(SemProgramBuilder::new())
    }

    /// Build a complete fall-through program while retaining every policy and
    /// metadata choice already configured on `builder`.
    ///
    /// In particular, explicit semantic identity and revision are not fields
    /// of this reusable family shape and cannot be accidentally replaced by it.
    /// Canonical verification remains the final construction step.
    pub fn build_with(
        self,
        mut builder: SemProgramBuilder<'a>,
    ) -> Result<BuiltSemProgram<'a>, SemProgramBuildError> {
        self.append_to(&mut builder)?;
        builder.terminate(EffectSpecRef::FallThrough)?;
        builder.finish()
    }
}

impl<'a> From<UnaryToDestinationSpec<'a>> for StraightLineProgramSpec<'a> {
    fn from(specification: UnaryToDestinationSpec<'a>) -> Self {
        Self::Unary(specification)
    }
}

impl<'a> From<BinaryToDestinationSpec<'a>> for StraightLineProgramSpec<'a> {
    fn from(specification: BinaryToDestinationSpec<'a>) -> Self {
        Self::Binary(specification)
    }
}

impl<'a> From<CompareToDestinationSpec<'a>> for StraightLineProgramSpec<'a> {
    fn from(specification: CompareToDestinationSpec<'a>) -> Self {
        Self::Compare(specification)
    }
}

/// Failure while constructing or canonically validating a semantic program.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SemProgramBuildError {
    /// A configured resource budget was exceeded while reserving a slot,
    /// appending an operation, or performing canonical verification.
    LimitExceeded(LimitExceeded),
    /// The compact `u16` program header cannot represent another value slot.
    SlotCapacityExhausted,
    /// A typed value came from a different builder instance.
    ForeignValue { slot: Slot },
    /// The builder declared fewer operands than an operation references.
    OperandOutOfBounds { operand: u8, declared_operands: u16 },
    /// An operation was appended after an unconditional terminal operation.
    OperationAfterTermination { terminal_op: usize },
    /// The canonical semantic-program verifier rejected the finished program.
    Verification(VerifyErrors),
}

impl fmt::Display for SemProgramBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "{error}"),
            Self::SlotCapacityExhausted => {
                formatter.write_str("semantic program exhausted its u16 slot capacity")
            }
            Self::ForeignValue { slot } => {
                write!(formatter, "slot {slot} belongs to another program builder")
            }
            Self::OperandOutOfBounds {
                operand,
                declared_operands,
            } => write!(
                formatter,
                "operand {operand} is out of bounds for the builder's {declared_operands} operands"
            ),
            Self::OperationAfterTermination { terminal_op } => write!(
                formatter,
                "cannot append an operation after terminal operation {terminal_op}"
            ),
            Self::Verification(errors) => write!(formatter, "{errors}"),
        }
    }
}

impl std::error::Error for SemProgramBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::Verification(errors) => Some(errors),
            Self::SlotCapacityExhausted
            | Self::ForeignValue { .. }
            | Self::OperandOutOfBounds { .. }
            | Self::OperationAfterTermination { .. } => None,
        }
    }
}

impl From<LimitExceeded> for SemProgramBuildError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

impl From<VerifyErrors> for SemProgramBuildError {
    fn from(errors: VerifyErrors) -> Self {
        Self::Verification(errors)
    }
}

/// An immutable, canonically verified program produced by
/// [`SemProgramBuilder::finish`].
///
/// The verification report is retained so generators can inspect inferred slot
/// and operand requirements without rerunning the verifier.
#[derive(Clone, Debug)]
pub struct BuiltSemProgram<'a> {
    n_slots: u16,
    ops: Box<[MicroOpRef<'a>]>,
    identity: Option<&'a str>,
    revision: SemanticProgramRevision,
    fidelity: Option<crate::ProgramFidelity>,
    preserved_form: bool,
    compound_members: Option<Vec<CompoundMemberSpec>>,
    report: VerifyReport,
}

/// Apply the authored program header shared by builder finalization and its
/// borrowed/static views.
fn with_header<'p>(
    mut program: SemProgramRef<'p>,
    identity: Option<&'p str>,
    revision: SemanticProgramRevision,
    fidelity: Option<crate::ProgramFidelity>,
    preserved_form: bool,
    compound_members: Option<&'p [CompoundMemberSpec]>,
) -> SemProgramRef<'p> {
    if let Some(identity) = identity {
        program = program.with_identity(identity);
    }
    if let Some(fidelity) = fidelity {
        program = program.with_fidelity(fidelity);
    }
    if preserved_form {
        program = program.with_preserved_form();
    }
    if let Some(members) = compound_members {
        program = program.with_compound_members(members);
    }
    program.with_revision(revision)
}

impl<'a> BuiltSemProgram<'a> {
    /// Borrow the verified program in the same representation consumed by the
    /// verifier and VM internals.
    #[must_use]
    pub fn as_program(&self) -> SemProgramRef<'_> {
        with_header(
            SemProgramRef::new(self.n_slots, &self.ops),
            self.identity,
            self.revision,
            self.fidelity,
            self.preserved_form,
            self.compound_members.as_deref(),
        )
    }

    /// Canonical verification facts computed during finalization.
    #[must_use]
    pub const fn report(&self) -> &VerifyReport {
        &self.report
    }

    /// Number of allocated value slots in the compact program header.
    #[must_use]
    pub const fn slot_count(&self) -> u16 {
        self.n_slots
    }

    /// Authored top-level operations.
    #[must_use]
    pub fn ops(&self) -> &[MicroOpRef<'a>] {
        &self.ops
    }
}

impl BuiltSemProgram<'static> {
    /// Permanently allocate this definition for a static architecture dispatch
    /// table.
    ///
    /// This intentionally leaks the small program allocation for the lifetime
    /// of the process. It is appropriate for one-time ISA registration, not for
    /// per-instruction or untrusted runtime construction. Execution still
    /// revalidates the resulting program at the normal VM trust boundary.
    #[must_use]
    pub fn leak_static(self) -> &'static SemProgram {
        let Self {
            n_slots,
            ops,
            identity,
            revision,
            fidelity,
            preserved_form,
            compound_members,
            report: _,
        } = self;
        let ops = Box::leak(ops);
        let compound_members = compound_members.map(|members| &*Vec::leak(members));
        Box::leak(Box::new(with_header(
            SemProgram::new(n_slots, ops),
            identity,
            revision,
            fidelity,
            preserved_form,
            compound_members,
        )))
    }
}

/// Fallible typed builder for non-`const` semantic-program definitions.
///
/// Typed operations allocate fresh destinations and only accept
/// [`ProgramValue`]s produced by this builder. [`Self::push_untyped`] covers the
/// complete extensible [`MicroOpRef`] vocabulary; it is deliberately explicit
/// because its slot dataflow is checked only when [`Self::finish`] invokes the
/// canonical verifier.
#[derive(Debug)]
pub struct SemProgramBuilder<'a> {
    owner: Arc<()>,
    n_slots: u16,
    ops: Vec<MicroOpRef<'a>>,
    identity: Option<&'a str>,
    revision: SemanticProgramRevision,
    fidelity: Option<crate::ProgramFidelity>,
    preserved_form: bool,
    compound_members: Option<Vec<CompoundMemberSpec>>,
    declared_operands: Option<u16>,
    limits: ResourceLimits,
    terminal_op: Option<usize>,
}

impl Default for SemProgramBuilder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> SemProgramBuilder<'a> {
    /// Begin a program under [`ResourceLimits::STANDARD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(ResourceLimits::STANDARD)
    }

    /// Begin a program under a caller-selected resource policy.
    #[must_use]
    pub fn with_limits(limits: ResourceLimits) -> Self {
        Self {
            owner: Arc::new(()),
            n_slots: 0,
            ops: Vec::new(),
            identity: None,
            revision: SemanticProgramRevision::DEFAULT,
            fidelity: None,
            preserved_form: false,
            compound_members: None,
            declared_operands: None,
            limits,
            terminal_op: None,
        }
    }

    /// Declare the maximum operand count accepted by this authored definition.
    ///
    /// Programs intentionally shared by encodings with different arities may
    /// omit this declaration; concrete instruction verification remains
    /// mandatory and checks the selected emit-time path.
    #[must_use]
    pub const fn with_operand_count(mut self, operands: u16) -> Self {
        self.declared_operands = Some(operands);
        self
    }

    /// Assign a stable semantic identity.
    #[must_use]
    pub const fn with_identity(mut self, identity: &'a str) -> Self {
        self.identity = Some(identity);
        self
    }

    /// Assign the authored semantic-contract revision.
    #[must_use]
    pub const fn with_revision(mut self, revision: SemanticProgramRevision) -> Self {
        self.revision = revision;
        self
    }

    /// Declare the program's authored fidelity; see [`crate::ProgramFidelity`].
    #[must_use]
    pub const fn with_fidelity(mut self, fidelity: crate::ProgramFidelity) -> Self {
        self.fidelity = Some(fidelity);
        self
    }

    /// Declare the program a preserved-form opaque boundary; see
    /// [`SemProgramRef::with_preserved_form`].
    #[must_use]
    pub const fn with_preserved_form(mut self) -> Self {
        self.preserved_form = true;
        self
    }

    /// Declare the ordered execute-once phases of a non-delay compound
    /// instruction. Finalization verifies that they partition the program.
    #[must_use]
    pub fn with_compound_members(mut self, members: Vec<CompoundMemberSpec>) -> Self {
        self.compound_members = Some(members);
        self
    }

    /// Reserve one raw slot for an advanced untyped operation.
    ///
    /// Merely reserving a slot does not define it. Typed consumers require a
    /// [`ProgramValue`], while untyped consumers are checked for definite
    /// assignment during [`Self::finish`].
    pub fn reserve_slot(&mut self) -> Result<ProgramSlot, SemProgramBuildError> {
        self.ensure_open()?;
        if self.n_slots == u16::MAX {
            return Err(SemProgramBuildError::SlotCapacityExhausted);
        }
        let actual = u64::from(self.n_slots) + 1;
        self.limits.check(ResourceKind::ValueSlots, actual)?;
        let slot = ProgramSlot {
            index: self.n_slots,
            owner: Arc::clone(&self.owner),
        };
        self.n_slots += 1;
        Ok(slot)
    }

    /// Append an operation from the full micro-op vocabulary.
    ///
    /// This is the escape hatch for structured/vector/atomic operations not
    /// covered by the convenience methods. It applies resource and obvious
    /// terminal-order checks immediately; all slot, width, operand, structured
    /// control, and effect invariants are checked canonically by [`Self::finish`].
    pub fn push_untyped(
        &mut self,
        operation: MicroOpRef<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.check_append()?;
        let terminal = matches!(operation, MicroOpRef::Return(_) | MicroOpRef::Fault { .. });
        self.ops.push(operation);
        if terminal {
            self.terminal_op = Some(self.ops.len() - 1);
        }
        Ok(self)
    }

    /// Define a fresh constant value.
    pub fn constant(
        &mut self,
        value: ImmExprRef<'a>,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        self.define(|dst| MicroOpRef::Const {
            dst,
            val: value,
            w: width,
        })
    }

    /// Materialize one decoded operand into a fresh value.
    pub fn read_operand(
        &mut self,
        operand: u8,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        self.check_operand(operand)?;
        self.define(|dst| MicroOpRef::ReadOp {
            dst,
            op: operand,
            w: width,
        })
    }

    /// Write a typed value to a decoded operand.
    pub fn write_operand(
        &mut self,
        operand: u8,
        value: &ProgramValue,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.check_operand(operand)?;
        let src = self.value_slot(value)?;
        self.push_untyped(MicroOpRef::WriteOp { op: operand, src })
    }

    /// Materialize the effective address of a decoded memory operand.
    pub fn effective_address(&mut self, operand: u8) -> Result<ProgramValue, SemProgramBuildError> {
        self.check_operand(operand)?;
        self.define(|dst| MicroOpRef::EffAddr { dst, op: operand })
    }

    /// Materialize the offset of a decoded memory operand: its effective
    /// address without any segment base.
    pub fn effective_offset(&mut self, operand: u8) -> Result<ProgramValue, SemProgramBuildError> {
        self.check_operand(operand)?;
        self.define(|dst| MicroOpRef::EffOffset { dst, op: operand })
    }

    /// Read a named or indexed architectural register.
    pub fn read_register(
        &mut self,
        register: RegRef,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        self.define(|dst| MicroOpRef::ReadReg {
            dst,
            reg: register,
            w: width,
        })
    }

    /// Write a typed value to a named or indexed architectural register.
    pub fn write_register(
        &mut self,
        register: RegRef,
        value: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        let src = self.value_slot(value)?;
        self.push_untyped(MicroOpRef::WriteReg {
            reg: register,
            src,
            w: width,
        })
    }

    /// Convenience wrapper for a directly named architectural register.
    pub fn read_named_register(
        &mut self,
        register: RegisterId,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        self.read_register(RegRef::Named(register), width)
    }

    /// Read one architectural flag as a fresh one-bit value.
    pub fn read_flag(&mut self, flag: Flag) -> Result<ProgramValue, SemProgramBuildError> {
        self.define(|dst| MicroOpRef::ReadFlag { dst, flag })
    }

    /// Write a typed one-bit value to an architectural flag.
    pub fn write_flag(
        &mut self,
        flag: Flag,
        value: &ProgramValue,
    ) -> Result<&mut Self, SemProgramBuildError> {
        let src = self.value_slot(value)?;
        self.push_untyped(MicroOpRef::WriteFlag { flag, src })
    }

    /// Define a fresh binary-operation result.
    pub fn binary(
        &mut self,
        operation: BinOp,
        left: &ProgramValue,
        right: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(left)?;
        let b = self.value_slot(right)?;
        self.define(|dst| MicroOpRef::BinOp {
            dst,
            op: operation,
            a,
            b,
            w: width,
        })
    }

    /// Define a fresh unary-operation result.
    pub fn unary(
        &mut self,
        operation: UnOp,
        value: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(value)?;
        self.define(|dst| MicroOpRef::UnOp {
            dst,
            op: operation,
            a,
            w: width,
        })
    }

    /// Define a fresh one-bit comparison result.
    pub fn compare(
        &mut self,
        operation: CmpOp,
        left: &ProgramValue,
        right: &ProgramValue,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(left)?;
        let b = self.value_slot(right)?;
        self.define(|dst| MicroOpRef::Cmp {
            dst,
            op: operation,
            a,
            b,
        })
    }

    /// Append a reusable read-unary-write body.
    ///
    /// The append is transactional: an invalid operand, exhausted resource
    /// budget, or closed builder leaves both the operation stream and slot
    /// allocator exactly as they were before this call.
    pub fn unary_to_destination(
        &mut self,
        specification: UnaryToDestinationSpec<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.append_transactionally(|builder| {
            builder.ensure_open()?;
            builder.check_operand(specification.destination)?;
            builder.check_operand(specification.source)?;
            let source = builder.read_operand(specification.source, specification.width)?;
            let result = builder.unary(specification.operation, &source, specification.width)?;
            builder.write_operand(specification.destination, &result)?;
            Ok(())
        })?;
        Ok(self)
    }

    /// Append a reusable read-read-binary-write body transactionally.
    pub fn binary_to_destination(
        &mut self,
        specification: BinaryToDestinationSpec<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.append_transactionally(|builder| {
            builder.ensure_open()?;
            builder.check_operand(specification.destination)?;
            builder.check_operand(specification.left)?;
            builder.check_operand(specification.right)?;
            let left = builder.read_operand(specification.left, specification.width)?;
            let right = builder.read_operand(specification.right, specification.width)?;
            let result =
                builder.binary(specification.operation, &left, &right, specification.width)?;
            builder.write_operand(specification.destination, &result)?;
            Ok(())
        })?;
        Ok(self)
    }

    /// Append a reusable read-read-compare-write body transactionally.
    pub fn compare_to_destination(
        &mut self,
        specification: CompareToDestinationSpec<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.append_transactionally(|builder| {
            builder.ensure_open()?;
            builder.check_operand(specification.destination)?;
            builder.check_operand(specification.left)?;
            builder.check_operand(specification.right)?;
            let left = builder.read_operand(specification.left, specification.width)?;
            let right = builder.read_operand(specification.right, specification.width)?;
            let result = builder.compare(specification.operation, &left, &right)?;
            builder.write_operand(specification.destination, &result)?;
            Ok(())
        })?;
        Ok(self)
    }

    /// Zero-extend a typed value into a fresh slot.
    pub fn zero_extend(
        &mut self,
        value: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(value)?;
        self.define(|dst| MicroOpRef::Zext { dst, a, w: width })
    }

    /// Sign-extend a typed value into a fresh slot.
    pub fn sign_extend(
        &mut self,
        value: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(value)?;
        self.define(|dst| MicroOpRef::Sext { dst, a, w: width })
    }

    /// Truncate a typed value into a fresh slot.
    pub fn truncate(
        &mut self,
        value: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let a = self.value_slot(value)?;
        self.define(|dst| MicroOpRef::Trunc { dst, a, w: width })
    }

    /// Select between two typed values using a typed one-bit predicate.
    pub fn select(
        &mut self,
        condition: &ProgramValue,
        when_true: &ProgramValue,
        when_false: &ProgramValue,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let cond = self.value_slot(condition)?;
        let a = self.value_slot(when_true)?;
        let b = self.value_slot(when_false)?;
        self.define(|dst| MicroOpRef::Select { dst, cond, a, b })
    }

    /// Load a fresh value from a typed address.
    pub fn load(
        &mut self,
        address: &ProgramValue,
        width: ImmExprRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        let addr = self.value_slot(address)?;
        self.define(|dst| MicroOpRef::Load {
            dst,
            addr,
            w: width,
        })
    }

    /// Store a typed value through a typed address.
    pub fn store(
        &mut self,
        address: &ProgramValue,
        value: &ProgramValue,
    ) -> Result<&mut Self, SemProgramBuildError> {
        let addr = self.value_slot(address)?;
        let src = self.value_slot(value)?;
        self.push_untyped(MicroOpRef::Store { addr, src })
    }

    /// Materialize a typed architectural choice.
    pub fn choice(
        &mut self,
        width: ImmExprRef<'a>,
        request: ChoiceTemplateRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        self.define(|dst| MicroOpRef::Choice {
            dst,
            w: width,
            request,
        })
    }

    /// Emit a guarded fault. Canonical verification checks that `condition` is
    /// exactly one bit wide.
    pub fn trap_if(
        &mut self,
        condition: &ProgramValue,
        kind: FaultKindRef<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        let cond = self.value_slot(condition)?;
        self.push_untyped(MicroOpRef::TrapIf { cond, kind })
    }

    /// Terminate the program with an unconditional fault.
    pub fn fault(&mut self, kind: FaultKindRef<'a>) -> Result<&mut Self, SemProgramBuildError> {
        self.push_untyped(MicroOpRef::Fault { kind })
    }

    /// Terminate the program with one control effect.
    pub fn terminate(
        &mut self,
        effect: EffectSpecRef<'a>,
    ) -> Result<&mut Self, SemProgramBuildError> {
        self.push_untyped(MicroOpRef::Return(effect))
    }

    /// Run canonical instruction-independent verification and freeze the
    /// program if every invariant holds.
    ///
    /// Concrete instruction execution still performs specialization-aware
    /// operand and width verification before invoking an emitter.
    pub fn finish(self) -> Result<BuiltSemProgram<'a>, SemProgramBuildError> {
        let program = with_header(
            SemProgramRef::new(self.n_slots, &self.ops),
            self.identity,
            self.revision,
            self.fidelity,
            self.preserved_form,
            self.compound_members.as_deref(),
        );
        let report = crate::verify_program_ref_with_limits(&program, &self.limits)?;
        if let Some(declared_operands) = self.declared_operands
            && report.referenced_operands > declared_operands
        {
            return Err(SemProgramBuildError::OperandOutOfBounds {
                operand: u8::try_from(report.referenced_operands - 1).unwrap_or(u8::MAX),
                declared_operands,
            });
        }
        Ok(BuiltSemProgram {
            n_slots: self.n_slots,
            ops: self.ops.into_boxed_slice(),
            identity: self.identity,
            revision: self.revision,
            fidelity: self.fidelity,
            preserved_form: self.preserved_form,
            compound_members: self.compound_members,
            report,
        })
    }

    fn ensure_open(&self) -> Result<(), SemProgramBuildError> {
        match self.terminal_op {
            Some(terminal_op) => {
                Err(SemProgramBuildError::OperationAfterTermination { terminal_op })
            }
            None => Ok(()),
        }
    }

    fn check_append(&self) -> Result<(), SemProgramBuildError> {
        self.ensure_open()?;
        let actual = u64::try_from(self.ops.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        self.limits.check(ResourceKind::ProgramOps, actual)?;
        Ok(())
    }

    fn check_operand(&self, operand: u8) -> Result<(), SemProgramBuildError> {
        if self
            .declared_operands
            .is_some_and(|count| u16::from(operand) >= count)
        {
            return Err(SemProgramBuildError::OperandOutOfBounds {
                operand,
                declared_operands: self.declared_operands.unwrap_or_default(),
            });
        }
        Ok(())
    }

    fn value_slot(&self, value: &ProgramValue) -> Result<Slot, SemProgramBuildError> {
        if !Arc::ptr_eq(&self.owner, &value.0.owner) {
            return Err(SemProgramBuildError::ForeignValue {
                slot: value.0.index,
            });
        }
        Ok(value.0.index)
    }

    fn append_transactionally<T>(
        &mut self,
        append: impl FnOnce(&mut Self) -> Result<T, SemProgramBuildError>,
    ) -> Result<T, SemProgramBuildError> {
        let n_slots = self.n_slots;
        let operation_count = self.ops.len();
        let terminal_op = self.terminal_op;
        match append(self) {
            Ok(value) => Ok(value),
            Err(error) => {
                self.n_slots = n_slots;
                self.ops.truncate(operation_count);
                self.terminal_op = terminal_op;
                Err(error)
            }
        }
    }

    fn define(
        &mut self,
        operation: impl FnOnce(Slot) -> MicroOpRef<'a>,
    ) -> Result<ProgramValue, SemProgramBuildError> {
        // Check both failure modes before reserving a destination so a failed
        // typed append never leaves an unused slot behind.
        self.check_append()?;
        let slot = self.reserve_slot()?;
        self.push_untyped(operation(slot.index))?;
        Ok(ProgramValue(slot))
    }
}

impl SemProgramBuilder<'static> {
    /// Canonically verify and permanently allocate a one-time static ISA
    /// definition.
    ///
    /// This is a convenience for `finish()?.leak_static()` and has the same
    /// process-lifetime allocation contract as [`BuiltSemProgram::leak_static`].
    pub fn finish_static(self) -> Result<&'static SemProgram, SemProgramBuildError> {
        Ok(self.finish()?.leak_static())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fault::{FaultClass, FaultTrigger};
    use crate::{BinOp, CompoundMemberRole, ImmExpr, VerifyErrorKind};

    #[test]
    fn typed_straight_line_authoring_allocates_and_verifies_slots() {
        let mut builder = SemProgramBuilder::new()
            .with_operand_count(3)
            .with_identity("builder.add");
        let left = builder.read_operand(1, ImmExpr::Lit(64)).unwrap();
        let right = builder.read_operand(2, ImmExpr::Lit(64)).unwrap();
        let sum = builder
            .binary(BinOp::Add, &left, &right, ImmExpr::Lit(64))
            .unwrap();
        builder.write_operand(0, &sum).unwrap();
        builder.terminate(EffectSpecRef::FallThrough).unwrap();

        let program = builder.finish().expect("typed program must verify");
        assert_eq!(program.slot_count(), 3);
        assert_eq!(program.report().required_slots, 3);
        assert_eq!(program.report().referenced_operands, 3);
        assert!(program.report().always_returns);
        assert_eq!(
            program.as_program().explicit_identity(),
            Some("builder.add")
        );
    }

    #[test]
    fn compound_members_are_verified_and_projected_without_copying() {
        let members = vec![
            CompoundMemberSpec::new(CompoundMemberRole::Operation { index: 0 }, 0, 0),
            CompoundMemberSpec::new(CompoundMemberRole::Completion, 1, 1),
        ];
        let original_ptr = members.as_ptr();
        let mut builder = SemProgramBuilder::new().with_compound_members(members);
        builder.constant(ImmExpr::Lit(7), ImmExpr::Lit(64)).unwrap();
        builder.terminate(EffectSpecRef::FallThrough).unwrap();

        let built = builder.finish().unwrap();
        let borrowed = built.as_program().compound_instruction().unwrap();
        assert_eq!(borrowed.members.as_ptr(), original_ptr);
        let leaked = built.leak_static().compound_instruction().unwrap();
        assert_eq!(leaked.members.as_ptr(), original_ptr);

        let mut builder = SemProgramBuilder::new().with_compound_members(Vec::new());
        builder.terminate(EffectSpecRef::FallThrough).unwrap();
        assert!(matches!(
            builder.finish(),
            Err(SemProgramBuildError::Verification(errors))
                if errors.contains(|kind| matches!(
                    kind,
                    VerifyErrorKind::CompoundMemberCount { members: 0 }
                ))
        ));
    }

    #[test]
    fn typed_values_are_scoped_to_their_builder() {
        let mut first = SemProgramBuilder::new();
        let value = first.constant(ImmExpr::Lit(1), ImmExpr::Lit(8)).unwrap();
        let mut second = SemProgramBuilder::new();
        let error = second
            .unary(UnOp::Not, &value, ImmExpr::Lit(8))
            .expect_err("cross-program value must be rejected");
        assert!(matches!(
            error,
            SemProgramBuildError::ForeignValue { slot: 0 }
        ));
    }

    #[test]
    fn terminal_operations_close_the_typed_builder_immediately() {
        let mut builder = SemProgramBuilder::new();
        builder.terminate(EffectSpecRef::FallThrough).unwrap();
        let error = builder
            .constant(ImmExpr::Lit(1), ImmExpr::Lit(1))
            .expect_err("operation after return must be rejected");
        assert!(matches!(
            error,
            SemProgramBuildError::OperationAfterTermination { terminal_op: 0 }
        ));
        assert!(matches!(
            builder.reserve_slot(),
            Err(SemProgramBuildError::OperationAfterTermination { terminal_op: 0 })
        ));

        let mut faulting = SemProgramBuilder::new();
        faulting
            .fault(FaultKindRef::new(
                "builder.fault",
                FaultTrigger::Software,
                FaultClass::Fault,
            ))
            .unwrap();
        assert!(matches!(
            faulting.constant(ImmExpr::Lit(0), ImmExpr::Lit(1)),
            Err(SemProgramBuildError::OperationAfterTermination { .. })
        ));
    }

    #[test]
    fn untyped_escape_hatch_cannot_bypass_canonical_verification() {
        let mut builder = SemProgramBuilder::new();
        let slot = builder.reserve_slot().unwrap();
        builder
            .push_untyped(MicroOpRef::WriteFlag {
                flag: Flag::Zero,
                src: slot.index(),
            })
            .unwrap();
        let error = builder
            .finish()
            .expect_err("uninitialized raw slot must be rejected");
        assert!(
            matches!(error, SemProgramBuildError::Verification(ref errors) if errors
            .contains(|kind| matches!(kind, VerifyErrorKind::ReadBeforeDefinition { slot: 0 })))
        );
    }

    #[test]
    fn declared_operand_shape_checks_typed_and_untyped_operations() {
        let mut typed = SemProgramBuilder::new().with_operand_count(1);
        assert!(matches!(
            typed.read_operand(1, ImmExpr::Lit(8)),
            Err(SemProgramBuildError::OperandOutOfBounds {
                operand: 1,
                declared_operands: 1
            })
        ));

        let mut untyped = SemProgramBuilder::new().with_operand_count(1);
        let destination = untyped.reserve_slot().unwrap();
        untyped
            .push_untyped(MicroOpRef::ReadOp {
                dst: destination.index(),
                op: 2,
                w: ImmExpr::Lit(8),
            })
            .unwrap();
        assert!(matches!(
            untyped.finish(),
            Err(SemProgramBuildError::OperandOutOfBounds {
                operand: 2,
                declared_operands: 1
            })
        ));
    }

    #[test]
    fn custom_limits_apply_during_construction_and_final_verification() {
        let mut limits = ResourceLimits::STANDARD;
        limits.value_slots = 1;
        let mut builder = SemProgramBuilder::with_limits(limits);
        builder.constant(ImmExpr::Lit(0), ImmExpr::Lit(1)).unwrap();
        let error = builder
            .constant(ImmExpr::Lit(1), ImmExpr::Lit(1))
            .expect_err("second slot exceeds custom budget");
        assert!(matches!(
            error,
            SemProgramBuildError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ValueSlots,
                limit: 1,
                actual: 2
            })
        ));

        let mut no_operations = ResourceLimits::STANDARD;
        no_operations.program_ops = 0;
        let mut builder = SemProgramBuilder::with_limits(no_operations);
        assert!(matches!(
            builder.constant(ImmExpr::Lit(0), ImmExpr::Lit(1)),
            Err(SemProgramBuildError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ProgramOps,
                limit: 0,
                actual: 1
            }))
        ));
        assert_eq!(
            builder
                .finish()
                .expect("a failed typed append must not reserve its destination")
                .slot_count(),
            0
        );
    }

    #[test]
    fn static_definitions_can_opt_into_process_lifetime_storage() {
        let mut builder = SemProgramBuilder::new().with_identity("builder.static");
        builder.terminate(EffectSpecRef::FallThrough).unwrap();
        let program = builder.finish_static().unwrap();
        assert_eq!(program.explicit_identity(), Some("builder.static"));
        program.verify().expect("leaked definition remains valid");
    }

    #[test]
    fn straight_line_family_specs_build_verified_common_shapes() {
        let unary = StraightLineProgramSpec::from(UnaryToDestinationSpec::new(
            0,
            1,
            UnOp::Not,
            ImmExpr::Lit(32),
        ))
        .build()
        .expect("unary family must verify");
        assert_eq!(unary.slot_count(), 2);
        assert_eq!(unary.ops().len(), 4);
        assert_eq!(unary.report().referenced_operands, 2);
        assert!(unary.report().always_returns);
        assert!(matches!(
            unary.ops(),
            [
                MicroOpRef::ReadOp { dst: 0, op: 1, .. },
                MicroOpRef::UnOp {
                    dst: 1,
                    op: UnOp::Not,
                    a: 0,
                    ..
                },
                MicroOpRef::WriteOp { op: 0, src: 1 },
                MicroOpRef::Return(EffectSpecRef::FallThrough)
            ]
        ));

        let binary = StraightLineProgramSpec::from(BinaryToDestinationSpec::new(
            0,
            1,
            2,
            BinOp::Xor,
            ImmExpr::DstWidth,
        ))
        .build()
        .expect("binary family must verify");
        assert_eq!(binary.slot_count(), 3);
        assert_eq!(binary.ops().len(), 5);
        assert_eq!(binary.report().referenced_operands, 3);
        assert!(matches!(
            binary.ops()[2],
            MicroOpRef::BinOp {
                dst: 2,
                op: BinOp::Xor,
                a: 0,
                b: 1,
                ..
            }
        ));

        let compare = StraightLineProgramSpec::from(CompareToDestinationSpec::new(
            0,
            1,
            2,
            CmpOp::UGe,
            ImmExpr::Lit(64),
        ))
        .build()
        .expect("compare family must verify");
        assert_eq!(compare.slot_count(), 3);
        assert_eq!(compare.ops().len(), 5);
        assert!(matches!(
            compare.ops()[2],
            MicroOpRef::Cmp {
                dst: 2,
                op: CmpOp::UGe,
                a: 0,
                b: 1
            }
        ));
    }

    #[test]
    fn reusable_family_shape_preserves_builder_identity_revision_and_policy() {
        let revision = SemanticProgramRevision::new(17);
        let program = StraightLineProgramSpec::from(BinaryToDestinationSpec::new(
            0,
            1,
            2,
            BinOp::Add,
            ImmExpr::Lit(64),
        ))
        .build_with(
            SemProgramBuilder::new()
                .with_operand_count(3)
                .with_identity("family.binary-add")
                .with_revision(revision),
        )
        .expect("configured family must verify");

        let borrowed = program.as_program();
        assert_eq!(borrowed.explicit_identity(), Some("family.binary-add"));
        assert_eq!(borrowed.revision(), revision);
        assert_eq!(program.report().referenced_operands, 3);
    }

    #[test]
    fn family_combinators_roll_back_operand_and_resource_failures() {
        let mut out_of_bounds = SemProgramBuilder::new().with_operand_count(2);
        let error = out_of_bounds
            .binary_to_destination(BinaryToDestinationSpec::new(
                0,
                1,
                2,
                BinOp::Add,
                ImmExpr::Lit(32),
            ))
            .expect_err("third operand must exceed the declared shape");
        assert!(matches!(
            error,
            SemProgramBuildError::OperandOutOfBounds {
                operand: 2,
                declared_operands: 2
            }
        ));
        assert_eq!(out_of_bounds.n_slots, 0);
        assert!(out_of_bounds.ops.is_empty());

        let mut limits = ResourceLimits::STANDARD;
        limits.program_ops = 3;
        let mut exhausted = SemProgramBuilder::with_limits(limits);
        let error = exhausted
            .binary_to_destination(BinaryToDestinationSpec::new(
                0,
                1,
                2,
                BinOp::Add,
                ImmExpr::Lit(32),
            ))
            .expect_err("four-operation binary body must exceed the budget");
        assert!(matches!(
            error,
            SemProgramBuildError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::ProgramOps,
                limit: 3,
                actual: 4
            })
        ));
        assert_eq!(exhausted.n_slots, 0);
        assert!(exhausted.ops.is_empty());
        assert_eq!(exhausted.terminal_op, None);

        let mut closed = SemProgramBuilder::new();
        closed.terminate(EffectSpecRef::FallThrough).unwrap();
        let error = closed
            .unary_to_destination(UnaryToDestinationSpec::new(
                0,
                0,
                UnOp::Not,
                ImmExpr::Lit(8),
            ))
            .expect_err("a family cannot append after a terminal operation");
        assert!(matches!(
            error,
            SemProgramBuildError::OperationAfterTermination { terminal_op: 0 }
        ));
        assert_eq!(closed.n_slots, 0);
        assert_eq!(closed.ops.len(), 1);
        closed
            .finish()
            .expect("the original terminal remains valid");
    }

    #[test]
    fn family_builders_cannot_bypass_canonical_width_or_identity_checks() {
        let invalid_width = StraightLineProgramSpec::from(UnaryToDestinationSpec::new(
            0,
            1,
            UnOp::Not,
            ImmExpr::Lit(0),
        ))
        .build()
        .expect_err("zero-width family must fail canonical verification");
        assert!(matches!(
            invalid_width,
            SemProgramBuildError::Verification(ref errors)
                if errors.contains(|kind| matches!(
                    kind,
                    VerifyErrorKind::InvalidWidth { value: 0, .. }
                ))
        ));

        let invalid_identity = StraightLineProgramSpec::from(CompareToDestinationSpec::new(
            0,
            1,
            2,
            CmpOp::Eq,
            ImmExpr::Lit(8),
        ))
        .build_with(SemProgramBuilder::new().with_identity(""))
        .expect_err("family metadata must remain subject to canonical verification");
        assert!(matches!(
            invalid_identity,
            SemProgramBuildError::Verification(ref errors)
                if errors.contains(|kind| matches!(
                    kind,
                    VerifyErrorKind::InvalidSemanticProgramIdentity { .. }
                ))
        ));
    }
}
