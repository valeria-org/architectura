//! Backend-neutral source locations inside verified semantic programs.
//!
//! These locations are deliberately structured rather than formatted diagnostic
//! strings. Borrowed locations are passed to emitters while the VM is executing;
//! recorders and neutral IRs may admit an owned copy under their resource policy.

use core::fmt;

use smallvec::SmallVec;

use crate::{LimitExceeded, ResourceKind, ResourceLimits};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Numeric revision of a semantic-program contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticProgramRevision(u32);

impl SemanticProgramRevision {
    /// Stable revision used by [`crate::SemProgram::new`].
    pub const DEFAULT: Self = Self(0);

    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Borrowed stable identity of one semantic definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticProgramIdentityRef<'a> {
    name: &'a str,
    revision: SemanticProgramRevision,
}

impl<'a> SemanticProgramIdentityRef<'a> {
    pub fn try_new(
        name: &'a str,
        revision: SemanticProgramRevision,
        limits: &ResourceLimits,
    ) -> Result<Self, SemanticSiteError> {
        validate_program_name(name, limits)?;
        Ok(Self { name, revision })
    }

    pub const fn name(self) -> &'a str {
        self.name
    }

    pub const fn revision(self) -> SemanticProgramRevision {
        self.revision
    }

    pub fn to_owned(self) -> SemanticProgramIdentity {
        SemanticProgramIdentity {
            name: self.name.to_owned(),
            revision: self.revision,
        }
    }
}

/// Owned stable identity retained by recorders and neutral IR.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticProgramIdentity {
    name: String,
    revision: SemanticProgramRevision,
}

impl SemanticProgramIdentity {
    pub fn try_new(
        name: impl Into<String>,
        revision: SemanticProgramRevision,
        limits: &ResourceLimits,
    ) -> Result<Self, SemanticSiteError> {
        let name = name.into();
        validate_program_name(&name, limits)?;
        Ok(Self { name, revision })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn revision(&self) -> SemanticProgramRevision {
        self.revision
    }

    pub fn as_ref(&self) -> SemanticProgramIdentityRef<'_> {
        SemanticProgramIdentityRef {
            name: &self.name,
            revision: self.revision,
        }
    }

    pub fn validate_with_limits(&self, limits: &ResourceLimits) -> Result<(), SemanticSiteError> {
        validate_program_name(&self.name, limits)
    }
}

/// One structural component of a semantic micro-op location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SemanticPathElement {
    Op(u32),
    Then,
    Else,
    UnrollIteration(u32),
    VLoopIteration(u32),
    RepBody,
    RepLatch,
    /// Synthetic terminal used when a valid program falls through without an
    /// authored `Return` operation. At a root it is the entire path; inside a
    /// repeat body/latch it may occupy the child-op position after the repeat
    /// relationship element.
    ImplicitTerminal,
}

/// Architectural operand relationship of the action emitted at a semantic site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SemanticOperandRole {
    Read,
    Write,
    Address,
    MemoryData,
    Predicate,
    Writeback,
}

/// Architectural PC value used to materialize a relocatable integer constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ProgramCounterBase {
    /// The address of the instruction whose semantics are being emitted.
    InstructionAddress,
    /// The architectural next-instruction address (including the ISA PC bias).
    NextInstructionAddress,
}

/// Set of PC inputs used by a constant expression that cannot be represented
/// as one relocatable `base + displacement` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ProgramCounterDependencies {
    InstructionAddress,
    NextInstructionAddress,
    Both,
}

/// Typed source of a constant whose authored immediate expression depends on
/// the instruction PC.
///
/// The relocatable form retains the concrete base for instance validation but
/// also carries a signed displacement that a definition fingerprint can encode
/// without embedding the lift address. Non-relocatable PC arithmetic remains
/// explicitly marked, but its concrete value must not be redacted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum PcDerivedConstantOrigin {
    Relocatable {
        base: ProgramCounterBase,
        base_value: u64,
        displacement: i64,
    },
    NonRelocatable {
        dependencies: ProgramCounterDependencies,
    },
}

impl PcDerivedConstantOrigin {
    pub const fn relocatable(base: ProgramCounterBase, base_value: u64, displacement: i64) -> Self {
        Self::Relocatable {
            base,
            base_value,
            displacement,
        }
    }

    pub const fn non_relocatable(dependencies: ProgramCounterDependencies) -> Self {
        Self::NonRelocatable { dependencies }
    }

    pub const fn is_relocatable(self) -> bool {
        matches!(self, Self::Relocatable { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticOperandSite {
    index: u8,
    role: SemanticOperandRole,
}

/// A scoped refinement of the currently installed semantic site.
///
/// Each field is tri-state: `None` inherits the parent field, `Some(Some(..))`
/// replaces it, and `Some(None)` clears it. Refinements deliberately cannot
/// change the program identity or authored micro-op path; they only describe a
/// more precise raw event produced while expanding that authored operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SemanticSiteRefinement {
    operand: Option<Option<SemanticOperandSite>>,
    lane: Option<Option<u32>>,
    pc_derived_constant: Option<Option<PcDerivedConstantOrigin>>,
}

impl SemanticSiteRefinement {
    /// Inherit every field from the parent site.
    pub const fn new() -> Self {
        Self {
            operand: None,
            lane: None,
            pc_derived_constant: None,
        }
    }

    /// Replace the decoded-operand relationship for the nested event.
    pub const fn with_operand(mut self, operand: SemanticOperandSite) -> Self {
        self.operand = Some(Some(operand));
        self
    }

    /// Clear an inherited decoded-operand relationship.
    pub const fn without_operand(mut self) -> Self {
        self.operand = Some(None);
        self
    }

    /// Replace the vector/structured-access lane for the nested event.
    pub const fn with_lane(mut self, lane: u32) -> Self {
        self.lane = Some(Some(lane));
        self
    }

    /// Clear an inherited lane relationship.
    pub const fn without_lane(mut self) -> Self {
        self.lane = Some(None);
        self
    }

    /// Mark the nested event as materializing a PC-derived constant.
    pub const fn with_pc_derived_constant(mut self, origin: PcDerivedConstantOrigin) -> Self {
        self.pc_derived_constant = Some(Some(origin));
        self
    }

    /// Clear an inherited PC-derived-constant relationship.
    pub const fn without_pc_derived_constant(mut self) -> Self {
        self.pc_derived_constant = Some(None);
        self
    }

    pub const fn operand(self) -> Option<Option<SemanticOperandSite>> {
        self.operand
    }

    pub const fn lane(self) -> Option<Option<u32>> {
        self.lane
    }

    pub const fn pc_derived_constant(self) -> Option<Option<PcDerivedConstantOrigin>> {
        self.pc_derived_constant
    }
}

impl SemanticOperandSite {
    pub const fn new(index: u8, role: SemanticOperandRole) -> Self {
        Self { index, role }
    }

    pub const fn index(self) -> u8 {
        self.index
    }

    pub const fn role(self) -> SemanticOperandRole {
        self.role
    }
}

/// Borrowed semantic site installed on an emitter for one VM emission scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SemanticSiteRef<'a> {
    program: SemanticProgramIdentityRef<'a>,
    path: &'a [SemanticPathElement],
    operand: Option<SemanticOperandSite>,
    lane: Option<u32>,
    pc_derived_constant: Option<PcDerivedConstantOrigin>,
}

impl<'a> SemanticSiteRef<'a> {
    pub fn try_new(
        program: SemanticProgramIdentityRef<'a>,
        path: &'a [SemanticPathElement],
        operand: Option<SemanticOperandSite>,
        lane: Option<u32>,
        limits: &ResourceLimits,
    ) -> Result<Self, SemanticSiteError> {
        validate_site(program, path, operand, lane, None, limits)?;
        Ok(Self {
            program,
            path,
            operand,
            lane,
            pc_derived_constant: None,
        })
    }

    pub const fn program(self) -> SemanticProgramIdentityRef<'a> {
        self.program
    }

    pub const fn path(self) -> &'a [SemanticPathElement] {
        self.path
    }

    pub const fn operand(self) -> Option<SemanticOperandSite> {
        self.operand
    }

    pub const fn lane(self) -> Option<u32> {
        self.lane
    }

    pub const fn pc_derived_constant(self) -> Option<PcDerivedConstantOrigin> {
        self.pc_derived_constant
    }

    pub fn to_owned(self) -> SemanticSite {
        SemanticSite {
            program: self.program.to_owned(),
            path: self.path.iter().copied().collect(),
            operand: self.operand,
            lane: self.lane,
            pc_derived_constant: self.pc_derived_constant,
        }
    }

    /// Produce an owned child site for one internal emitter expansion.
    pub fn try_refine(
        self,
        refinement: SemanticSiteRefinement,
        limits: &ResourceLimits,
    ) -> Result<SemanticSite, SemanticSiteError> {
        self.to_owned().try_refine(refinement, limits)
    }
}

/// Owned semantic site retained by recorders and provenance DAGs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticSite {
    program: SemanticProgramIdentity,
    path: SmallVec<[SemanticPathElement; 8]>,
    operand: Option<SemanticOperandSite>,
    lane: Option<u32>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pc_derived_constant: Option<PcDerivedConstantOrigin>,
}

impl SemanticSite {
    pub fn try_new(
        program: SemanticProgramIdentity,
        path: impl IntoIterator<Item = SemanticPathElement>,
        operand: Option<SemanticOperandSite>,
        lane: Option<u32>,
        limits: &ResourceLimits,
    ) -> Result<Self, SemanticSiteError> {
        let path: SmallVec<[SemanticPathElement; 8]> = path.into_iter().collect();
        validate_site(program.as_ref(), &path, operand, lane, None, limits)?;
        Ok(Self {
            program,
            path,
            operand,
            lane,
            pc_derived_constant: None,
        })
    }

    pub const fn program(&self) -> &SemanticProgramIdentity {
        &self.program
    }

    pub fn path(&self) -> &[SemanticPathElement] {
        &self.path
    }

    pub const fn operand(&self) -> Option<SemanticOperandSite> {
        self.operand
    }

    pub const fn lane(&self) -> Option<u32> {
        self.lane
    }

    pub const fn pc_derived_constant(&self) -> Option<PcDerivedConstantOrigin> {
        self.pc_derived_constant
    }

    pub fn as_ref(&self) -> SemanticSiteRef<'_> {
        SemanticSiteRef {
            program: self.program.as_ref(),
            path: &self.path,
            operand: self.operand,
            lane: self.lane,
            pc_derived_constant: self.pc_derived_constant,
        }
    }

    pub fn validate_with_limits(&self, limits: &ResourceLimits) -> Result<(), SemanticSiteError> {
        validate_site(
            self.program.as_ref(),
            &self.path,
            self.operand,
            self.lane,
            self.pc_derived_constant,
            limits,
        )
    }

    /// Produce a child site while retaining the canonical program and path.
    pub fn try_refine(
        &self,
        refinement: SemanticSiteRefinement,
        limits: &ResourceLimits,
    ) -> Result<Self, SemanticSiteError> {
        let operand = refinement.operand().unwrap_or(self.operand);
        let lane = refinement.lane().unwrap_or(self.lane);
        let pc_derived_constant = refinement
            .pc_derived_constant()
            .unwrap_or(self.pc_derived_constant);
        validate_site(
            self.program.as_ref(),
            &self.path,
            operand,
            lane,
            pc_derived_constant,
            limits,
        )?;
        Ok(Self {
            program: self.program.clone(),
            path: self.path.clone(),
            operand,
            lane,
            pc_derived_constant,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SemanticSiteError {
    EmptyProgramName,
    NonCanonicalProgramName,
    EmptyPath,
    InvalidPath,
    LimitExceeded(LimitExceeded),
}

impl fmt::Display for SemanticSiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SemanticSiteError {}

impl From<LimitExceeded> for SemanticSiteError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

fn validate_program_name(name: &str, limits: &ResourceLimits) -> Result<(), SemanticSiteError> {
    if name.is_empty() {
        return Err(SemanticSiteError::EmptyProgramName);
    }
    if !name.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':' | b'/')
    }) {
        return Err(SemanticSiteError::NonCanonicalProgramName);
    }
    limits.check(
        ResourceKind::StringBytes,
        u64::try_from(name.len()).unwrap_or(u64::MAX),
    )?;
    limits.check(ResourceKind::Identifiers, 1)?;
    Ok(())
}

fn validate_site(
    program: SemanticProgramIdentityRef<'_>,
    path: &[SemanticPathElement],
    operand: Option<SemanticOperandSite>,
    lane: Option<u32>,
    pc_derived_constant: Option<PcDerivedConstantOrigin>,
    limits: &ResourceLimits,
) -> Result<(), SemanticSiteError> {
    validate_program_name(program.name(), limits)?;
    if path.is_empty() {
        return Err(SemanticSiteError::EmptyPath);
    }
    let path_limit = limits.nesting_depth.saturating_mul(2).saturating_add(3);
    let path_len = u64::try_from(path.len()).unwrap_or(u64::MAX);
    if path_len > path_limit {
        return Err(LimitExceeded::new(ResourceKind::NestingDepth, path_limit, path_len).into());
    }

    if path == [SemanticPathElement::ImplicitTerminal] {
        // Synthetic terminal is the only site that does not begin with an op.
        if operand.is_some() || lane.is_some() || pc_derived_constant.is_some() {
            return Err(SemanticSiteError::InvalidPath);
        }
    } else {
        let mut expect_op = true;
        for element in path {
            match (expect_op, element) {
                (true, SemanticPathElement::Op(index)) => {
                    limits.check(
                        ResourceKind::ProgramOps,
                        u64::from(*index).saturating_add(1),
                    )?;
                    expect_op = false;
                }
                (true, SemanticPathElement::ImplicitTerminal)
                    if path.last() == Some(&SemanticPathElement::ImplicitTerminal) =>
                {
                    if operand.is_some() || lane.is_some() || pc_derived_constant.is_some() {
                        return Err(SemanticSiteError::InvalidPath);
                    }
                    expect_op = false;
                }
                (
                    false,
                    SemanticPathElement::Then
                    | SemanticPathElement::Else
                    | SemanticPathElement::RepBody
                    | SemanticPathElement::RepLatch,
                ) => expect_op = true,
                (false, SemanticPathElement::UnrollIteration(iteration))
                | (false, SemanticPathElement::VLoopIteration(iteration)) => {
                    limits.check(
                        ResourceKind::ExpansionOps,
                        u64::from(*iteration).saturating_add(1),
                    )?;
                    expect_op = true;
                }
                _ => return Err(SemanticSiteError::InvalidPath),
            }
        }
        if expect_op {
            return Err(SemanticSiteError::InvalidPath);
        }
    }

    if let Some(operand) = operand {
        limits.check(
            ResourceKind::InstructionOperands,
            u64::from(operand.index()).saturating_add(1),
        )?;
    }
    if let Some(lane) = lane {
        limits.check(
            ResourceKind::ExpansionOps,
            u64::from(lane).saturating_add(1),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_paths_operands_and_iterations_are_checked() {
        let limits = ResourceLimits {
            nesting_depth: 2,
            expansion_ops: 4,
            instruction_operands: 2,
            ..ResourceLimits::STANDARD
        };
        let program = SemanticProgramIdentityRef::try_new(
            "x86.test",
            SemanticProgramRevision::new(3),
            &limits,
        )
        .unwrap();
        let path = [
            SemanticPathElement::Op(1),
            SemanticPathElement::UnrollIteration(3),
            SemanticPathElement::Op(0),
        ];
        let site = SemanticSiteRef::try_new(
            program,
            &path,
            Some(SemanticOperandSite::new(1, SemanticOperandRole::Read)),
            Some(3),
            &limits,
        )
        .unwrap();
        assert_eq!(site.to_owned().as_ref(), site);

        let refined = site
            .try_refine(
                SemanticSiteRefinement::new()
                    .with_operand(SemanticOperandSite::new(0, SemanticOperandRole::Address))
                    .without_lane()
                    .with_pc_derived_constant(PcDerivedConstantOrigin::relocatable(
                        ProgramCounterBase::NextInstructionAddress,
                        0x1004,
                        -4,
                    )),
                &limits,
            )
            .unwrap();
        assert_eq!(
            refined.operand(),
            Some(SemanticOperandSite::new(0, SemanticOperandRole::Address))
        );
        assert_eq!(refined.lane(), None);
        assert_eq!(
            refined.pc_derived_constant(),
            Some(PcDerivedConstantOrigin::relocatable(
                ProgramCounterBase::NextInstructionAddress,
                0x1004,
                -4,
            ))
        );
        assert_eq!(refined.path(), path);

        let terminal = SemanticSiteRef::try_new(
            program,
            &[SemanticPathElement::ImplicitTerminal],
            None,
            None,
            &limits,
        )
        .unwrap();
        assert!(matches!(
            terminal.try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(
                    PcDerivedConstantOrigin::non_relocatable(
                        ProgramCounterDependencies::InstructionAddress,
                    ),
                ),
                &limits,
            ),
            Err(SemanticSiteError::InvalidPath)
        ));

        assert!(matches!(
            SemanticSiteRef::try_new(program, &[SemanticPathElement::Then], None, None, &limits,),
            Err(SemanticSiteError::InvalidPath)
        ));
        assert!(matches!(
            SemanticProgramIdentityRef::try_new(
                "debug name",
                SemanticProgramRevision::DEFAULT,
                &limits,
            ),
            Err(SemanticSiteError::NonCanonicalProgramName)
        ));
        assert!(matches!(
            SemanticSiteRef::try_new(
                program,
                &[SemanticPathElement::ImplicitTerminal],
                Some(SemanticOperandSite::new(0, SemanticOperandRole::Read)),
                None,
                &limits,
            ),
            Err(SemanticSiteError::InvalidPath)
        ));
    }
}
