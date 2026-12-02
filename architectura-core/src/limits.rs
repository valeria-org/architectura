//! Shared resource-limit vocabulary for untrusted semantic artifacts and lifting.
//!
//! Limits are deliberately data, not hidden implementation constants.  A caller
//! can therefore select a policy, serialize it with a job description, and
//! distinguish malformed input from a well-formed request that exceeded its
//! admitted budget.

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A bounded resource consumed while decoding, validating, or executing a
/// semantic definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ResourceKind {
    InputBytes,
    StringBytes,
    DecodeRows,
    DecodeFields,
    ProgramOps,
    ExpressionNodes,
    NestingDepth,
    ExpansionOps,
    ValueSlots,
    IntrinsicArguments,
    Identifiers,
    LookupTableBytes,
    PermutationElements,
    RegisterListEntries,
    InstructionBytes,
    InstructionOperands,
    IrValues,
    IrEvents,
    DependencyEdges,
    CfgBlocks,
    CfgEdges,
    Diagnostics,
}

/// A typed, stable limit failure. `actual` is the amount required by the
/// rejected operation, not merely the amount consumed before rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LimitExceeded {
    pub resource: ResourceKind,
    pub limit: u64,
    pub actual: u64,
}

impl LimitExceeded {
    pub const fn new(resource: ResourceKind, limit: u64, actual: u64) -> Self {
        Self {
            resource,
            limit,
            actual,
        }
    }
}

impl fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} requires {}, exceeding configured limit {}",
            self.resource, self.actual, self.limit
        )
    }
}

impl std::error::Error for LimitExceeded {}

/// Aggregate limits used at the trust boundary.
///
/// The defaults are intentionally generous enough for generated ISA tables but
/// finite. Architecture adapters should apply their tighter architectural
/// limits (for example x86's instruction-length limit) in addition to these
/// denial-of-service bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ResourceLimits {
    pub input_bytes: u64,
    pub string_bytes: u64,
    pub decode_rows: u64,
    pub decode_fields: u64,
    pub program_ops: u64,
    pub expression_nodes: u64,
    pub nesting_depth: u64,
    pub expansion_ops: u64,
    pub value_slots: u64,
    pub intrinsic_arguments: u64,
    pub identifiers: u64,
    pub lookup_table_bytes: u64,
    pub permutation_elements: u64,
    pub register_list_entries: u64,
    pub instruction_bytes: u64,
    pub instruction_operands: u64,
    pub ir_values: u64,
    pub ir_events: u64,
    pub dependency_edges: u64,
    pub cfg_blocks: u64,
    pub cfg_edges: u64,
    pub diagnostics: u64,
}

impl ResourceLimits {
    /// Finite library defaults for callers that do not need a custom policy.
    pub const STANDARD: Self = Self {
        input_bytes: 16 * 1024 * 1024,
        string_bytes: 4 * 1024 * 1024,
        decode_rows: 1_000_000,
        decode_fields: 8_000_000,
        program_ops: 65_536,
        expression_nodes: 1_000_000,
        nesting_depth: 64,
        expansion_ops: 1_000_000,
        value_slots: 65_536,
        intrinsic_arguments: 4_096,
        identifiers: 65_536,
        lookup_table_bytes: 1024 * 1024,
        permutation_elements: 65_536,
        register_list_entries: 4_096,
        instruction_bytes: 65_536,
        instruction_operands: 256,
        ir_values: 1_000_000,
        ir_events: 1_000_000,
        dependency_edges: 8_000_000,
        cfg_blocks: 1_000_000,
        cfg_edges: 4_000_000,
        diagnostics: 4_096,
    };

    /// Check one resource without mutating any counter.
    pub const fn check(&self, resource: ResourceKind, actual: u64) -> Result<(), LimitExceeded> {
        let limit = self.limit(resource);
        if actual <= limit {
            Ok(())
        } else {
            Err(LimitExceeded::new(resource, limit, actual))
        }
    }

    pub const fn limit(&self, resource: ResourceKind) -> u64 {
        match resource {
            ResourceKind::InputBytes => self.input_bytes,
            ResourceKind::StringBytes => self.string_bytes,
            ResourceKind::DecodeRows => self.decode_rows,
            ResourceKind::DecodeFields => self.decode_fields,
            ResourceKind::ProgramOps => self.program_ops,
            ResourceKind::ExpressionNodes => self.expression_nodes,
            ResourceKind::NestingDepth => self.nesting_depth,
            ResourceKind::ExpansionOps => self.expansion_ops,
            ResourceKind::ValueSlots => self.value_slots,
            ResourceKind::IntrinsicArguments => self.intrinsic_arguments,
            ResourceKind::Identifiers => self.identifiers,
            ResourceKind::LookupTableBytes => self.lookup_table_bytes,
            ResourceKind::PermutationElements => self.permutation_elements,
            ResourceKind::RegisterListEntries => self.register_list_entries,
            ResourceKind::InstructionBytes => self.instruction_bytes,
            ResourceKind::InstructionOperands => self.instruction_operands,
            ResourceKind::IrValues => self.ir_values,
            ResourceKind::IrEvents => self.ir_events,
            ResourceKind::DependencyEdges => self.dependency_edges,
            ResourceKind::CfgBlocks => self.cfg_blocks,
            ResourceKind::CfgEdges => self.cfg_edges,
            ResourceKind::Diagnostics => self.diagnostics,
        }
    }
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Overflow-safe helper for aggregate costs such as expanded loop bodies.
pub fn checked_cost(
    resource: ResourceKind,
    limit: u64,
    terms: impl IntoIterator<Item = u64>,
) -> Result<u64, LimitExceeded> {
    let mut total = 0_u64;
    for term in terms {
        total = total
            .checked_add(term)
            .ok_or_else(|| LimitExceeded::new(resource, limit, u64::MAX))?;
        if total > limit {
            return Err(LimitExceeded::new(resource, limit, total));
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_limits_are_finite_and_report_required_amount() {
        let limits = ResourceLimits::STANDARD;
        assert!(limits
            .check(ResourceKind::ProgramOps, limits.program_ops)
            .is_ok());
        let error = limits
            .check(ResourceKind::ProgramOps, limits.program_ops + 1)
            .unwrap_err();
        assert_eq!(error.resource, ResourceKind::ProgramOps);
        assert_eq!(error.limit, limits.program_ops);
        assert_eq!(error.actual, limits.program_ops + 1);
    }

    #[test]
    fn aggregate_cost_rejects_ordinary_and_integer_overflow() {
        assert_eq!(
            checked_cost(ResourceKind::ExpansionOps, 10, [2, 3, 5]),
            Ok(10)
        );
        assert_eq!(
            checked_cost(ResourceKind::ExpansionOps, 9, [2, 3, 5]),
            Err(LimitExceeded::new(ResourceKind::ExpansionOps, 9, 10))
        );
        assert_eq!(
            checked_cost(ResourceKind::ExpansionOps, u64::MAX, [u64::MAX, 1]),
            Err(LimitExceeded::new(
                ResourceKind::ExpansionOps,
                u64::MAX,
                u64::MAX
            ))
        );
    }
}
