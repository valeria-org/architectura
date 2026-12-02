//! Validation for mutable, derived SSA products.
//!
//! The SSA structures are intentionally inspectable and therefore mutable by a
//! consumer.  Validation rebuilds the canonical product from the validated
//! function and compares every component.  This checks more than token bounds:
//! predecessor-complete phi inputs, dominance at each read/use, exact event
//! ownership, exceptional-path state, and manifest-aware register parent/slice
//! resolution must all agree with the construction rules.

use std::fmt;

use architectura_core::ArchManifest;

use crate::ir::{
    ConservativeMemoryError, ConservativeMemorySsa, Function, FunctionError, MemoryPartitionPolicy,
    MemoryPartitioning, RegisterSsa, StackMemoryError, StackMemorySsa,
};

/// Exact component of a derived SSA product that differs from its canonical
/// reconstruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum DerivedSsaComponent {
    RegisterValues,
    RegisterPhis,
    RegisterReads,
    RegisterWrites,
    RegisterClobbers,
    RegisterEntryState,
    RegisterExitState,
    StackMemoryValues,
    StackMemoryPhis,
    StackMemoryLoads,
    StackMemoryStores,
    StackMemoryEntryState,
    StackMemoryExitState,
    ConservativeMemoryPartitioning,
    ConservativeMemoryClasses,
    ConservativeMemoryValues,
    ConservativeMemoryReads,
    ConservativeMemoryWrites,
    ConservativeMemoryCalls,
    ConservativeMemoryPhis,
    ConservativeMemoryEntryState,
    ConservativeMemoryExitState,
    ConservativeMemoryExceptionalState,
}

/// Failure to validate a derived SSA product.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum DerivedSsaValidationError {
    /// The source function or architecture could not produce register SSA.
    RegisterBuild(FunctionError),
    /// The source function could not produce stack-memory SSA.
    StackMemoryBuild(StackMemoryError),
    /// The source function could not produce conservative memory SSA.
    ConservativeMemoryBuild(ConservativeMemoryError),
    /// A caller-partitioned memory product needs the same partition policy to
    /// validate its class assignments.
    PartitionPolicyRequired,
    /// The named component differs from the canonical reconstruction.
    NonCanonical(DerivedSsaComponent),
}

impl fmt::Display for DerivedSsaValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DerivedSsaValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RegisterBuild(source) => Some(source),
            Self::StackMemoryBuild(source) => Some(source),
            Self::ConservativeMemoryBuild(source) => Some(source),
            Self::PartitionPolicyRequired | Self::NonCanonical(_) => None,
        }
    }
}

macro_rules! require_equal {
    ($actual:expr, $expected:expr, $component:ident) => {
        if $actual != $expected {
            return Err(DerivedSsaValidationError::NonCanonical(
                DerivedSsaComponent::$component,
            ));
        }
    };
}

impl RegisterSsa {
    /// Validate this register-SSA result against `function` and `arch`.
    ///
    /// Exact reconstruction makes malformed or incomplete phi inputs, uses that
    /// do not see the dominating definition, invalid event sites, and register
    /// parent/slice mismatches observable even though the product's tables are
    /// public for downstream analysis.
    pub fn validate(
        &self,
        function: &Function,
        arch: &ArchManifest,
    ) -> Result<(), DerivedSsaValidationError> {
        let expected =
            Self::build(function, arch).map_err(DerivedSsaValidationError::RegisterBuild)?;
        require_equal!(self.values, expected.values, RegisterValues);
        require_equal!(self.phis, expected.phis, RegisterPhis);
        require_equal!(self.reads, expected.reads, RegisterReads);
        require_equal!(self.writes, expected.writes, RegisterWrites);
        require_equal!(self.clobbers, expected.clobbers, RegisterClobbers);
        require_equal!(self.entry_state, expected.entry_state, RegisterEntryState);
        require_equal!(self.exit_state, expected.exit_state, RegisterExitState);
        Ok(())
    }
}

impl StackMemorySsa {
    /// Validate exact stack-slot SSA, including predecessor-complete phis and
    /// the definition reaching every load, against its source function.
    pub fn validate(
        &self,
        function: &Function,
        arch: &ArchManifest,
    ) -> Result<(), DerivedSsaValidationError> {
        let expected =
            Self::build(function, arch).map_err(DerivedSsaValidationError::StackMemoryBuild)?;
        require_equal!(self.values, expected.values, StackMemoryValues);
        require_equal!(self.phis, expected.phis, StackMemoryPhis);
        require_equal!(self.loads, expected.loads, StackMemoryLoads);
        require_equal!(self.stores, expected.stores, StackMemoryStores);
        require_equal!(
            self.entry_state,
            expected.entry_state,
            StackMemoryEntryState
        );
        require_equal!(self.exit_state, expected.exit_state, StackMemoryExitState);
        Ok(())
    }
}

impl ConservativeMemorySsa {
    /// Validate a whole-address-space memory-SSA result.
    ///
    /// Caller-partitioned results require [`Self::validate_with_partition`]
    /// because the analysis intentionally does not retain or infer the caller's
    /// classification decisions.
    pub fn validate(&self, function: &Function) -> Result<(), DerivedSsaValidationError> {
        if !matches!(self.partitioning, MemoryPartitioning::WholeSpace) {
            return Err(DerivedSsaValidationError::PartitionPolicyRequired);
        }
        let expected =
            Self::build(function).map_err(DerivedSsaValidationError::ConservativeMemoryBuild)?;
        self.validate_components(&expected)
    }

    /// Validate caller-partitioned memory SSA using the same deterministic
    /// classification policy that justifies the product's labeled assumption.
    pub fn validate_with_partition(
        &self,
        function: &Function,
        policy: &dyn MemoryPartitionPolicy,
    ) -> Result<(), DerivedSsaValidationError> {
        let expected = Self::build_with_partition(function, policy)
            .map_err(DerivedSsaValidationError::ConservativeMemoryBuild)?;
        self.validate_components(&expected)
    }

    fn validate_components(&self, expected: &Self) -> Result<(), DerivedSsaValidationError> {
        require_equal!(
            self.partitioning,
            expected.partitioning,
            ConservativeMemoryPartitioning
        );
        require_equal!(self.classes, expected.classes, ConservativeMemoryClasses);
        require_equal!(self.values, expected.values, ConservativeMemoryValues);
        require_equal!(self.reads, expected.reads, ConservativeMemoryReads);
        require_equal!(self.writes, expected.writes, ConservativeMemoryWrites);
        require_equal!(self.calls, expected.calls, ConservativeMemoryCalls);
        require_equal!(self.phis, expected.phis, ConservativeMemoryPhis);
        require_equal!(
            self.entry_state,
            expected.entry_state,
            ConservativeMemoryEntryState
        );
        require_equal!(
            self.exit_state,
            expected.exit_state,
            ConservativeMemoryExitState
        );
        require_equal!(
            self.exceptional_state,
            expected.exceptional_state,
            ConservativeMemoryExceptionalState
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{BinOp, ControlEffect, IrEmitter, RegisterDesc};

    use super::*;
    use crate::ir::{BasicBlock, BlockId, RtlEmitter, Terminator};

    fn complete_single_block(fragment: crate::ir::Fragment) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn canonical_register_and_memory_products_validate() {
        let mut emitter = RtlEmitter::new();
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let address = emitter.reg(rax);
        let value = emitter.load(address, crate::ir::test_memory_request(64));
        emitter.write_reg(rax, value);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        RegisterSsa::build(&function, &crate::x86::X86_MANIFEST)
            .unwrap()
            .validate(&function, &crate::x86::X86_MANIFEST)
            .unwrap();
        ConservativeMemorySsa::build(&function)
            .unwrap()
            .validate(&function)
            .unwrap();
    }

    #[test]
    fn mutations_of_register_dominance_and_memory_versions_are_rejected() {
        let mut emitter = RtlEmitter::new();
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let address = emitter.reg(rax);
        let value = emitter.load(address, crate::ir::test_memory_request(64));
        emitter.write_reg(rax, value);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let mut registers = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let read = *registers.reads.keys().next().unwrap();
        registers.reads.insert(read, crate::ir::SsaValue(u32::MAX));
        assert_eq!(
            registers.validate(&function, &crate::x86::X86_MANIFEST),
            Err(DerivedSsaValidationError::NonCanonical(
                DerivedSsaComponent::RegisterReads
            ))
        );

        let mut memory = ConservativeMemorySsa::build(&function).unwrap();
        let read = *memory.reads.keys().next().unwrap();
        memory.reads.get_mut(&read).unwrap().insert(
            crate::ir::MemoryClassId::WHOLE_SPACE,
            crate::ir::MemoryToken(u32::MAX),
        );
        assert_eq!(
            memory.validate(&function),
            Err(DerivedSsaValidationError::NonCanonical(
                DerivedSsaComponent::ConservativeMemoryReads
            ))
        );
    }

    #[test]
    fn mutated_stack_phi_or_reaching_definition_is_rejected() {
        let mut emitter = RtlEmitter::new();
        let sp = emitter.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer);
        let displacement = emitter.imm((-16_i64) as u64, 64);
        let address = emitter.binop(BinOp::Add, sp, displacement, 64);
        let stored = emitter.imm(0x42, 32);
        emitter.store(address, stored, crate::ir::test_memory_request(32));
        let _ = emitter.load(address, crate::ir::test_memory_request(32));
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let mut memory = StackMemorySsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        memory.exit_state.get_mut(&BlockId(0)).unwrap().clear();
        assert_eq!(
            memory.validate(&function, &crate::x86::X86_MANIFEST),
            Err(DerivedSsaValidationError::NonCanonical(
                DerivedSsaComponent::StackMemoryExitState
            ))
        );
    }
}
