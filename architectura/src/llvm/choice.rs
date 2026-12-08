//! Architectural choices (`IrEmitter::choice`).
//!
//! A choice is a frozen unknown projected onto its declared domain. Correlated
//! choices are cached so that every request for the same key yields one SSA
//! value, at the lifetime its scope demands:
//!
//! - **instruction execution**: per instruction, or per execution group when
//!   the lifter announces groups (repeat bodies and latches share the root's
//!   values);
//! - **persistent scopes** (session, machine profile, externally supplied):
//!   loaded from a constant global named by the shared
//!   [`ChoiceBindingEnvironment`], and defined in the prologue so the value
//!   dominates every block.

use std::ffi::CString;

use std::fmt;

#[cfg(doc)]
use architectura_core::ChoiceBindingEnvironment;
use architectura_core::{
    ChoiceBindingError, ChoiceBindingIdentity, ChoiceDomain, ChoiceKey, ChoiceRequest, ChoiceScope,
    InstructionExecutionGroup, InstructionExecutionRole, SemanticSite, SemanticSiteRef,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;
use llvm_sys::LLVMIntPredicate;

use crate::llvm::llvm::NONAME;
use crate::llvm::LlvmEmitter;

/// A cached correlated choice: the request it was materialized for, and the
/// SSA value every later compatible request reuses.
#[derive(Clone, Copy)]
pub(crate) struct CorrelatedLlvmChoice {
    request: ChoiceRequest,
    value: LLVMValueRef,
}

impl CorrelatedLlvmChoice {
    /// Reuse this value for `request`, which must be the request it was
    /// created for. A different request under the same key is a lifter bug.
    fn reuse(&self, request: ChoiceRequest, incompatible: fmt::Arguments<'_>) -> LLVMValueRef {
        assert_eq!(self.request, request, "{incompatible}");
        self.value
    }
}

impl LlvmEmitter {
    // ── choice-cache lifecycle ──

    /// Forget per-instruction choices at an instruction boundary.
    pub(crate) fn reset_instruction_choices(&mut self) {
        self.instruction_choices.clear();
        self.active_instruction_execution = None;
        self.active_repeat_parent = None;
    }

    /// Enter an instruction execution group. A root group starts fresh; repeat
    /// bodies and latches keep sharing their root's correlated choices.
    pub(crate) fn enter_choice_group(&mut self, group: InstructionExecutionGroup) {
        if group.role() == InstructionExecutionRole::Root {
            self.instruction_choices.clear();
            self.grouped_instruction_choices
                .retain(|(id, _), _| *id != group.id());
            self.active_repeat_parent = None;
        }
        self.active_instruction_execution = Some(group.id());
    }

    /// Register every persistent request with the shared binding environment
    /// up front, so an incompatible binding fails before any IR is built.
    pub(crate) fn bind_persistent_choices(
        &mut self,
        requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        let Some(first) = requests.first() else {
            return Ok(());
        };
        let Some(environment) = self.choice_bindings.as_ref() else {
            return Err(ChoiceBindingError::MissingEnvironment {
                scope: first.scope,
                key: first
                    .correlation
                    .expect("validated persistent choice request carries a key"),
            });
        };
        for request in requests {
            environment.bind(*request)?;
        }
        Ok(())
    }

    pub(crate) fn arm_repeat_choice_group(&mut self, parent: SemanticSiteRef<'_>) {
        self.active_repeat_parent = Some(parent.to_owned());
    }

    pub(crate) fn can_continue_repeat_choice_group(&self, parent: SemanticSiteRef<'_>) -> bool {
        self.active_repeat_parent.as_ref().map(SemanticSite::as_ref) == Some(parent)
    }

    // ── choice lookup ──

    /// `IrEmitter::choice`: reuse the cached value for a correlated request in
    /// its scope, or materialize a new one.
    pub(crate) fn correlated_choice(&mut self, request: ChoiceRequest) -> LLVMValueRef {
        request
            .validate()
            .expect("verified architectural choice request");
        let Some(key) = request.correlation else {
            return unsafe { self.materialize_choice(request) };
        };
        match request.scope {
            ChoiceScope::InstructionExecution => self.instruction_choice(key, request),
            ChoiceScope::ExecutionSession
            | ChoiceScope::MachineProfile
            | ChoiceScope::ExternallySupplied => self.persistent_choice(key, request),
            _ => unsafe { self.materialize_choice(request) },
        }
    }

    /// An instruction-scoped choice, cached per execution group when one is
    /// active and per instruction otherwise.
    fn instruction_choice(&mut self, key: ChoiceKey, request: ChoiceRequest) -> LLVMValueRef {
        if let Some(group) = self.active_instruction_execution {
            if let Some(cached) = self.grouped_instruction_choices.get(&(group, key)) {
                return cached.reuse(
                    request,
                    format_args!(
                        "grouped instruction choice key {} reused with an incompatible request",
                        key.0
                    ),
                );
            }
            let value = unsafe { self.materialize_choice(request) };
            self.grouped_instruction_choices
                .insert((group, key), CorrelatedLlvmChoice { request, value });
            return value;
        }
        if let Some(cached) = self.instruction_choices.get(&key) {
            return cached.reuse(
                request,
                format_args!(
                    "instruction choice key {} reused with an incompatible request",
                    key.0
                ),
            );
        }
        let value = unsafe { self.materialize_choice(request) };
        self.instruction_choices
            .insert(key, CorrelatedLlvmChoice { request, value });
        value
    }

    /// A session, machine-profile or externally supplied choice. Every request
    /// is checked against the shared binding environment, even on a cache hit.
    fn persistent_choice(&mut self, key: ChoiceKey, request: ChoiceRequest) -> LLVMValueRef {
        let environment = self.choice_bindings.as_ref().unwrap_or_else(|| {
            panic!(
                "persistent choice scope {:?} requires LlvmEmitter::new_with_choice_bindings",
                request.scope
            )
        });
        let binding = environment
            .bind(request)
            .expect("compatible shared persistent choice binding");
        let cache_key = (request.scope, key);
        if let Some(cached) = self.persistent_choices.get(&cache_key) {
            return cached.reuse(
                request,
                format_args!(
                    "persistent choice key {} reused with an incompatible request in {:?}",
                    key.0, request.scope
                ),
            );
        }
        let value = unsafe { self.materialize_persistent_choice(request, binding) };
        self.persistent_choices
            .insert(cache_key, CorrelatedLlvmChoice { request, value });
        value
    }

    // ── materialization ──

    /// Constrain an arbitrary `source` value to the request's domain.
    unsafe fn project_choice_at(
        &self,
        builder: LLVMBuilderRef,
        source: LLVMValueRef,
        request: ChoiceRequest,
    ) -> LLVMValueRef {
        unsafe {
            match request.domain {
                ChoiceDomain::Any => source,
                ChoiceDomain::Masked {
                    known_zero,
                    known_one,
                } => {
                    let zero = self.int_const_limbs(request.bits, known_zero);
                    let one = self.int_const_limbs(request.bits, known_one);
                    let not_zero = LLVMBuildNot(builder, zero, NONAME);
                    let allowed = LLVMBuildAnd(builder, source, not_zero, NONAME);
                    LLVMBuildOr(builder, allowed, one, NONAME)
                }
                ChoiceDomain::UnsignedRange { min, max } => {
                    let min_value = self.int_const_limbs(request.bits, min);
                    if range_is_full(request.bits, min, max) {
                        return source;
                    }
                    let max_value = self.int_const_limbs(request.bits, max);
                    let span = LLVMConstAdd(
                        LLVMConstSub(max_value, min_value),
                        LLVMConstInt(self.int_type(request.bits), 1, 0),
                    );
                    let offset = LLVMBuildURem(builder, source, span, NONAME);
                    LLVMBuildAdd(builder, min_value, offset, NONAME)
                }
                ChoiceDomain::Finite(alternatives) => {
                    let mut unique = Vec::with_capacity(alternatives.len());
                    for alternative in alternatives {
                        if !unique
                            .iter()
                            .any(|existing: &&architectura_core::ChoiceAlternative| {
                                choice_limbs_equal(existing.limbs, alternative.limbs)
                            })
                        {
                            unique.push(alternative);
                        }
                    }

                    let mut result = self.int_const_limbs(request.bits, unique[0].limbs);
                    if unique.len() == 1 {
                        return result;
                    }
                    let index = if choice_index_covers_domain(request.bits, unique.len()) {
                        source
                    } else {
                        LLVMBuildURem(
                            builder,
                            source,
                            LLVMConstInt(self.int_type(request.bits), unique.len() as u64, 0),
                            NONAME,
                        )
                    };
                    for (i, alternative) in unique.iter().enumerate().skip(1) {
                        let selected = LLVMBuildICmp(
                            builder,
                            LLVMIntPredicate::LLVMIntEQ,
                            index,
                            LLVMConstInt(self.int_type(request.bits), i as u64, 0),
                            NONAME,
                        );
                        let candidate = self.int_const_limbs(request.bits, alternative.limbs);
                        result = LLVMBuildSelect(builder, selected, candidate, result, NONAME);
                    }
                    result
                }
                _ => unreachable!("archsem-llvm must be updated for new choice domains"),
            }
        }
    }

    /// A fresh frozen unknown at the body cursor, projected onto its domain.
    unsafe fn materialize_choice(&self, request: ChoiceRequest) -> LLVMValueRef {
        unsafe {
            let source = self.frozen_unknown(self.builder, request.bits, c"arch.choice");
            self.project_choice_at(self.builder, source, request)
        }
    }

    /// A persistent choice: a load of the binding's external constant global,
    /// projected onto its domain.
    unsafe fn materialize_persistent_choice(
        &self,
        request: ChoiceRequest,
        binding: ChoiceBindingIdentity,
    ) -> LLVMValueRef {
        unsafe {
            // Persistent correlated choices can be requested first from any body
            // block. Define them at the start of the synthetic entry so the cached
            // SSA value dominates sibling blocks and joins. The dedicated builder
            // leaves the caller's body cursor (including a before-instruction
            // cursor) untouched.
            let builder = self.prologue_builder;
            self.position_at_prologue_start(builder);
            let symbol = CString::new(choice_binding_symbol(binding))
                .expect("choice binding symbols contain no NUL bytes");
            let mut global = LLVMGetNamedGlobal(self.module, symbol.as_ptr());
            if global.is_null() {
                global = LLVMAddGlobal(self.module, self.int_type(request.bits), symbol.as_ptr());
                LLVMSetGlobalConstant(global, 1);
            }
            let source = LLVMBuildLoad2(
                builder,
                self.int_type(request.bits),
                global,
                c"arch.choice.binding".as_ptr(),
            );
            self.project_choice_at(builder, source, request)
        }
    }
}

/// Whether `[min, max]` already spans every `bits`-wide value.
fn range_is_full(bits: u16, min: &[u64], max: &[u64]) -> bool {
    let count = usize::from(bits).div_ceil(64);
    (0..count).all(|i| min.get(i).copied().unwrap_or(0) == 0)
        && (0..count).all(|i| {
            let expected = if i + 1 == count && !bits.is_multiple_of(64) {
                (1_u64 << (bits % 64)) - 1
            } else {
                u64::MAX
            };
            max.get(i).copied().unwrap_or(0) == expected
        })
}

/// Limb-wise equality, treating missing high limbs as zero.
fn choice_limbs_equal(left: &[u64], right: &[u64]) -> bool {
    let count = left.len().max(right.len());
    (0..count).all(|index| {
        left.get(index).copied().unwrap_or(0) == right.get(index).copied().unwrap_or(0)
    })
}

/// Whether a `bits`-wide index already selects among exactly `count`
/// alternatives, so no `urem` is needed.
fn choice_index_covers_domain(bits: u16, count: usize) -> bool {
    u32::from(bits) < usize::BITS && count == 1_usize << u32::from(bits)
}

/// The external constant global that carries one persistent binding.
pub(crate) fn choice_binding_symbol(identity: ChoiceBindingIdentity) -> String {
    format!(
        "archsem.choice.s{}.n{:032x}.k{:016x}",
        identity.scope_tag(),
        identity.namespace().0,
        identity.key().0
    )
}
