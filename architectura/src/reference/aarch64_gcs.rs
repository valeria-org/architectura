//! Reference runtime for explicit A64 Guarded Control Stack accesses.

use super::{bv, contract, fault, request, store, undef, GuestEnvironment};
use crate::arm64::gcs::{
    exception_link_register, saved_program_status, stack_pointer, AtomicStackLocation,
    ExceptionControls, StackControls, StackFault, StackInstruction, StackKind, Store, StoreAccess,
    StoreControls, StoreFault, StoreKind, EXLOCK, MEMORY_CLASS,
};
use crate::arm64::unprivileged::ExceptionLevel;
use crate::reference::{
    BitVector, EnvironmentError, MemoryAccessKind, MemoryDelta, MemoryEnvironment,
    OpaqueGcsCompareExchange, OpaqueInvocation, OpaqueMemoryAccess, OpaqueMemoryOrder,
    OpaqueMemoryTrace, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    AddrSpace, AlignmentUnit, FaultClass, FaultKind, FaultTrigger, MemoryAccessClass,
    MemoryAccessRequest, MemoryAlignment, MemoryEndian, MemoryOrdering, RegisterDesc,
    RegisterWritePolicy, ReservationId,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BranchBinding {
    Call,
    Return,
    Authenticated(crate::arm64::gcs::AuthenticatedBranch),
}

impl BranchBinding {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        use crate::arm64::gcs::{
            AuthenticatedBranch, AUTHENTICATED_TRANSFER_BINDING, CALL_BINDING, RETURN_BINDING,
        };
        match (
            i.descriptor.identity.name.as_str(),
            i.descriptor.identity.revision,
        ) {
            (CALL_BINDING, 0) => Some(Self::Call),
            (RETURN_BINDING, 0) => Some(Self::Return),
            (AUTHENTICATED_TRANSFER_BINDING, 1) => {
                let word = i.arguments.first()?.low_u64() as u32;
                AuthenticatedBranch::from_word(word).map(Self::Authenticated)
            }
            _ => None,
        }
    }

    pub(super) const fn authenticated(self) -> bool {
        matches!(self, Self::Authenticated(_))
    }

    const fn is_call(self) -> bool {
        matches!(
            self,
            Self::Call | Self::Authenticated(crate::arm64::gcs::AuthenticatedBranch::Call)
        )
    }

    const fn returns_target(self) -> bool {
        !matches!(self, Self::Call)
    }

    fn result_target(self, target: u64) -> Vec<BitVector> {
        if self.returns_target() {
            vec![bv(target, 64)]
        } else {
            Vec::new()
        }
    }

    pub(super) fn trace_bound(self, policy: StackPolicy, live_controls: bool) -> Option<usize> {
        (!self.is_call()).then_some(usize::from(live_controls || stack_active(policy)))
    }

    pub(super) fn mutation_bound(self, policy: StackPolicy, live_controls: bool) -> usize {
        if live_controls || stack_active(policy) {
            1 + usize::from(self.is_call())
        } else {
            0
        }
    }
}

fn stack_active(policy: StackPolicy) -> bool {
    policy.controls.implemented && policy.controls.enabled
}

pub(super) fn invoke_branch<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    binding: BranchBinding,
    policy: StackPolicy,
    return_value_check: Option<bool>,
    observed: Option<&mut Option<OpaqueMemoryTrace>>,
) -> Result<OpaqueResult, EnvironmentError> {
    use crate::arm64::gcs::BranchInstruction;
    let inputs: &[u16] = if binding.authenticated() {
        &[32, 64, 64]
    } else {
        &[32, 64]
    };
    let outputs: &[u16] = if binding.returns_target() { &[64] } else { &[] };
    contract(i, inputs, outputs)?;
    let word = i.arguments[0].low_u64() as u32;
    let instruction = match binding {
        BranchBinding::Call => BranchInstruction::from_word(word).filter(|instruction| {
            matches!(
                instruction,
                BranchInstruction::Bl | BranchInstruction::Blr(_)
            )
        }),
        BranchBinding::Return => BranchInstruction::from_word(word)
            .filter(|instruction| matches!(instruction, BranchInstruction::Ret(_))),
        BranchBinding::Authenticated(authenticated) => {
            Some(BranchInstruction::Authenticated(authenticated))
        }
    }
    .ok_or_else(|| {
        EnvironmentError::failure("AArch64 GCS branch", "encoding disagrees with binding")
    })?;

    let mut effects = StateDelta::default();
    let trace = observed.filter(|_| !binding.is_call()).map(|observed| {
        observed.insert(OpaqueMemoryTrace {
            order: OpaqueMemoryOrder::None,
            accesses: Vec::new(),
        })
    });
    let target = i.arguments[1].low_u64();
    let run = (|| {
        if !stack_active(policy) {
            return Ok(binding.result_target(target));
        }
        let compare = if binding.is_call() {
            false
        } else {
            return_value_check.ok_or_else(|| {
                EnvironmentError::unsupported("AArch64 GCS return", "missing effective RVCHKEN")
            })?
        };
        if !matches!(policy.endian, MemoryEndian::Little | MemoryEndian::Big) {
            return Err(EnvironmentError::failure(
                "AArch64 GCS branch",
                "unresolved execution endianness",
            ));
        }
        let register = stack_pointer(policy.controls.current_el);
        let previous = read_stack_register(env, register)?;
        let pointer = previous.low_u64() & !7;
        let (next_pointer, target) = if binding.is_call() {
            let address = pointer.wrapping_sub(8);
            let link = if binding.authenticated() {
                i.arguments[2].low_u64().wrapping_add(4)
            } else {
                target
            };
            store_stack(env, &mut effects, policy, address, link, None)?;
            (address, target)
        } else {
            let entry = load_stack(env, policy, pointer, 0, trace)?;
            instruction
                .check_return_target(policy.controls, entry, target, compare)
                .map_err(stack_fault)?;
            (pointer.wrapping_add(8), entry)
        };
        write_stack_register(env, &mut effects, register, next_pointer, Some(previous))?;
        Ok(binding.result_target(target))
    })();
    result(run, effects)
}

pub(super) fn is_barrier_binding(invocation: OpaqueInvocation<'_>) -> bool {
    invocation.descriptor.identity.revision == 0
        && invocation.descriptor.identity.name == crate::arm64::gcs::BARRIER_BINDING
}

pub(super) fn invoke_barrier(
    invocation: OpaqueInvocation<'_>,
    implemented: bool,
    observed: Option<&mut Option<OpaqueMemoryTrace>>,
) -> Result<OpaqueResult, EnvironmentError> {
    contract(invocation, &[32, 64, 64, 64, 64], &[])?;
    if invocation.arguments[0].low_u64() != u64::from(crate::arm64::gcs::BARRIER_WORD) {
        return Err(EnvironmentError::failure(
            "AArch64 GCSB",
            "invalid encoding",
        ));
    }
    if implemented && let Some(observed) = observed {
        *observed = Some(OpaqueMemoryTrace {
            order: OpaqueMemoryOrder::Aarch64GcsBarrier,
            accesses: Vec::new(),
        });
    }
    Ok(OpaqueResult {
        outputs: Vec::new(),
        effects: Some(StateDelta::default()),
        fault: None,
    })
}

/// One contiguous eight-byte backing range in the ordinary Data space. The
/// guest supplies effective guarded write permission for the access EL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreMapping {
    pub backing_address: u64,
    pub guarded_store_permitted: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct StorePolicy {
    pub controls: StoreControls,
    /// Effective data endianness for the executing EL, including an
    /// EL0-permission GCSSTTR access executed at a higher EL.
    pub endian: MemoryEndian,
    /// Read-only translation and permission resolution for the whole access.
    /// Return any translation, stage-2, attribute or watchpoint fault at its
    /// architectural priority. The policy owns address tagging, PAN and the
    /// GCS-specific stage-1 permission and dirty-state controls.
    pub translate: fn(StoreAccess) -> Result<StoreMapping, EnvironmentError>,
}

fn decode(i: OpaqueInvocation<'_>, kind: StoreKind) -> Result<Store, EnvironmentError> {
    contract(i, &[32, 64, 64, 64, 64], &[])?;
    Store::from_word(i.arguments[0].low_u64() as u32)
        .filter(|store| store.kind() == kind)
        .ok_or_else(|| {
            EnvironmentError::failure("AArch64 GCS store", "encoding disagrees with binding")
        })
}

pub(super) fn mutation_bound(
    i: OpaqueInvocation<'_>,
    kind: StoreKind,
    policy: StorePolicy,
) -> usize {
    usize::from(decode(i, kind).is_ok_and(|store| {
        store
            .prepare(policy.controls, i.arguments[2].low_u64())
            .is_ok()
    }))
}

pub(super) fn invoke<E: MemoryEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    kind: StoreKind,
    policy: StorePolicy,
) -> Result<OpaqueResult, EnvironmentError> {
    let instruction = decode(i, kind)?;
    let mut effects = StateDelta::default();
    let run = (|| {
        let access = instruction
            .prepare(policy.controls, i.arguments[2].low_u64())
            .map_err(store_fault)?;
        if !matches!(policy.endian, MemoryEndian::Little | MemoryEndian::Big) {
            return Err(EnvironmentError::failure(
                "AArch64 GCS store",
                "unresolved execution endianness",
            ));
        }
        let mapping = (policy.translate)(access)?;
        if !mapping.guarded_store_permitted {
            return Err(memory_fault("aarch64.gcs.permission", FaultTrigger::Page));
        }
        if !mapping.backing_address.is_multiple_of(8) {
            return Err(EnvironmentError::failure(
                "AArch64 GCS store",
                "translated backing address lost its eight-byte alignment",
            ));
        }
        // The resolver already checked the effective access EL. Commit
        // one event against the resolved backing bytes.
        let value = instruction.source_value(i.arguments[1].low_u64());
        store(
            env,
            &mut effects,
            mapping.backing_address,
            bv(value, 64),
            memory_request(policy.endian),
        )
    })();
    result(run.map(|()| Vec::new()), effects)
}

fn memory_request(endian: MemoryEndian) -> MemoryAccessRequest {
    let mut memory = request(AddrSpace::Data, 64, endian, MemoryOrdering::Unordered);
    memory.class = MEMORY_CLASS;
    memory.alignment = MemoryAlignment::Required {
        boundary: 8,
        unit: AlignmentUnit::AddressableUnit,
    };
    memory
}

fn result(
    run: Result<Vec<BitVector>, EnvironmentError>,
    effects: StateDelta,
) -> Result<OpaqueResult, EnvironmentError> {
    let (outputs, fault) = match run {
        Ok(outputs) => (outputs, None),
        Err(
            error @ (EnvironmentError::ArchitecturalFault { .. }
            | EnvironmentError::ArchitecturalValueFault { .. }
            | EnvironmentError::ArchitecturalMemoryFault { .. }),
        ) => (Vec::new(), Some(error)),
        Err(error) => return Err(error),
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(effects),
        fault,
    })
}

/// A guarded access issued by a stack instruction at its current EL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackAccess {
    pub logical_address: u64,
    pub effective_el: ExceptionLevel,
    pub kind: MemoryAccessKind,
}

/// An eight-byte guarded access resolved through the guest's translation regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackMapping {
    /// Virtual address with any ignored tag removed.
    pub virtual_address: u64,
    pub backing_address: u64,
    pub permitted: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct StackPolicy {
    pub controls: StackControls,
    pub endian: MemoryEndian,
    /// Resolve guarded access permissions and translate one doubleword. Report
    /// any architectural fault at its priority before the backing access.
    pub translate: fn(StackAccess) -> Result<StackMapping, EnvironmentError>,
}

/// Inputs to the one guarded read-write access of GCSSS1. The raw logical
/// address preserves tags even when the translation ignores them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackCompareExchangeAccess {
    pub logical_address: u64,
    pub effective_el: ExceptionLevel,
    pub endian: MemoryEndian,
    pub expected: u64,
    pub desired: u64,
}

/// Completion of the guarded access. Exceptions and debug events before
/// the physical access use Fault. A reached CAS can report a failed read
/// or write and retain effects that already happened.
#[derive(Clone, Debug)]
pub enum StackCompareExchangeCompletion {
    Fault(EnvironmentError),
    /// The architecturally permitted Atomic_NOP choice outside shareable
    /// write-back memory. No atomic data effect occurs.
    Suppressed {
        location: AtomicStackLocation,
        returned: u64,
    },
    Transaction {
        location: AtomicStackLocation,
        observed: Option<u64>,
        written: Option<u64>,
        fault: Option<EnvironmentError>,
    },
}

#[derive(Clone, Debug)]
pub struct StackCompareExchangeOutcome {
    pub completion: StackCompareExchangeCompletion,
    /// Committed translation-table updates, such as hardware-managed AF
    /// or dirty state, in their original order.
    pub translation_writes: Vec<MemoryDelta>,
    /// Reservations cleared by translation and the admitted transaction,
    /// including invalidations before a subsequent fault. These effects
    /// have already been applied by the backend.
    pub reservation_clears: Vec<ReservationId>,
}

#[derive(Clone, Copy, Debug)]
pub struct StackCompareExchangePolicy {
    pub max_reservation_clears: usize,
    pub max_translation_writes: usize,
    /// Check combined read-write translation, permissions and watchpoints
    /// even on comparison failure. Resolve memory attributes and execute
    /// one indivisible CAS in the actual sharing domain. Failed compares
    /// may write back the observed value. Architectural faults must be
    /// reported in the outcome with any preceding effects. Err is reserved
    /// for host failure before committed effects.
    pub compare_exchange: fn(
        &mut dyn GuestEnvironment,
        StackCompareExchangeAccess,
    ) -> Result<StackCompareExchangeOutcome, EnvironmentError>,
}

/// The full guarded ELR/SPSR write descriptor keeps the generic MSR prefix.
fn is_gcs_msr(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 1
        && i.descriptor.identity.name == "arm.msr"
        && i.arguments.iter().map(BitVector::bits).eq([16, 64, 32, 64])
        && i.descriptor.outputs.is_empty()
}

fn is_gcs_mrs(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 1
        && i.descriptor.identity.name == "arm.mrs"
        && i.arguments.iter().map(BitVector::bits).eq([16, 32, 64])
        && i.descriptor.outputs.len() == 1
}

/// Identify an invocation that an installed revision-0 callback can own.
pub fn has_legacy_gcs_invocation(i: OpaqueInvocation<'_>) -> bool {
    is_gcs_msr(i)
        || is_gcs_mrs(i)
        || has_gcs_write_predicate(i)
        || super::exception_transition::has_legacy_auth_return(i)
}

/// Adapt the guarded write or predicated read to its original revision-0
/// shape when an existing named or generic callback owns the operation.
pub fn invoke_legacy_gcs<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    use architectura_core::{ObservableFacets, OpaqueFaultBehavior, OpaqueMemoryBehavior};

    if super::exception_transition::has_legacy_auth_return(i) {
        return super::exception_transition::invoke_legacy_auth_return(env, i, execute);
    }
    let legacy_arity = if is_gcs_msr(i) {
        contract(i, &[16, 64, 32, 64], &[])?;
        2
    } else if is_gcs_mrs(i) {
        contract(i, &[16, 32, 64], &[64])?;
        1
    } else {
        return invoke_legacy_gcs_read(env, i, execute);
    };
    let mut descriptor = i.descriptor.clone();
    descriptor.identity.revision = 0;
    descriptor.inputs.truncate(legacy_arity);
    descriptor.registers.clear();
    descriptor.memory = OpaqueMemoryBehavior::None;
    descriptor.faults = OpaqueFaultBehavior::None;
    descriptor.fidelity.facets = ObservableFacets::EXTERNAL.union(ObservableFacets::ORDERING);
    execute(
        env,
        OpaqueInvocation {
            descriptor: &descriptor,
            arguments: &i.arguments[..legacy_arity],
            ..i
        },
    )
}

pub(super) fn exception_register_write_bound(
    i: OpaqueInvocation<'_>,
    controls: crate::arm64::gcs::exception_registers::WriteControls,
) -> Option<usize> {
    use crate::arm64::gcs::exception_registers::{Write, WriteDestination};
    if !is_gcs_msr(i) {
        return None;
    }
    let write = Write::from_word(i.arguments.get(2)?.low_u64() as u32)?;
    let direct = matches!(
        write.plan(controls).resolve(false),
        Ok(WriteDestination::Register(_))
    );
    Some(usize::from(direct))
}

pub(super) fn invoke_exception_register_write<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    controls: crate::arm64::gcs::exception_registers::WriteControls,
) -> Result<OpaqueResult, EnvironmentError> {
    use crate::arm64::gcs::exception_registers::{Write, WriteDestination, WriteFault};

    contract(i, &[16, 64, 32, 64], &[])?;
    let access = Write::from_word(i.arguments[2].low_u64() as u32)
        .filter(|write| u64::from(write.selector()) == i.arguments[0].low_u64())
        .ok_or_else(|| {
            EnvironmentError::failure("AArch64 ELR/SPSR write", "encoding disagrees with selector")
        })?;
    let plan = access.plan(controls);
    let locked = plan.reads_exlock() && read_stack_register(env, EXLOCK)?.low_u64() != 0;
    let mut effects = StateDelta::default();
    let run = (|| {
        let register = match plan.resolve(locked) {
            Ok(WriteDestination::Register(register)) => register,
            Ok(WriteDestination::NestedMemory { offset }) => {
                return Err(EnvironmentError::unsupported(
                    "AArch64 ELR/SPSR write",
                    format!("NVMem({offset:#x}) requires a complete guest MSR binding"),
                ))
            }
            Err(WriteFault::Undefined) => return Err(undef()),
            Err(WriteFault::ExceptionLock { target }) => {
                return Err(stack_fault(StackFault::ExceptionLock { target }))
            }
            Err(WriteFault::SystemAccessTrap { esr }) => {
                return Err(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.system_access.trap_el2",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    bv(u64::from(esr), 32),
                ))
            }
        };
        let value = bv(access.source_value(i.arguments[1].low_u64()), 64);
        let policy = RegisterWritePolicy::Default;
        let previous = env.write_register(register, &value, policy)?;
        effects.registers.push(RegisterDelta {
            register,
            previous,
            value,
            policy,
        });
        Ok(Vec::new())
    })();
    result(run, effects)
}

pub(super) fn register_access(
    i: OpaqueInvocation<'_>,
) -> Option<crate::arm64::gcs::pointer_registers::Access> {
    use crate::arm64::gcs::pointer_registers::Access;
    let read = if is_gcs_mrs(i) {
        true
    } else if is_gcs_msr(i) {
        false
    } else {
        return None;
    };
    let word = i.arguments.get(if read { 1 } else { 2 })?.low_u64() as u32;
    Access::from_register_word(word).filter(|access| access.is_read() == read)
}

pub(super) fn register_access_bound(
    access: crate::arm64::gcs::pointer_registers::Access,
    controls: crate::arm64::gcs::pointer_registers::AccessControls,
) -> usize {
    use crate::arm64::gcs::pointer_registers::RegisterDestination;
    usize::from(
        !access.is_read()
            && matches!(
                access.resolve_register(controls),
                Ok(RegisterDestination::Bank(_))
            ),
    )
}

pub(super) fn invoke_register_access<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    access: crate::arm64::gcs::pointer_registers::Access,
    controls: crate::arm64::gcs::pointer_registers::AccessControls,
) -> Result<OpaqueResult, EnvironmentError> {
    use crate::arm64::gcs::pointer_registers::{AccessFault, RegisterDestination};
    let operation = if access.is_control() {
        "AArch64 GCS control access"
    } else {
        "AArch64 GCSPR access"
    };
    if access.is_read() {
        contract(i, &[16, 32, 64], &[64])?;
    } else {
        contract(i, &[16, 64, 32, 64], &[])?;
    }
    if u64::from(access.selector()) != i.arguments[0].low_u64() {
        return Err(EnvironmentError::failure(
            operation,
            "encoding disagrees with selector",
        ));
    }
    let mut effects = StateDelta::default();
    let run = (|| {
        let level = match access.resolve_register(controls) {
            Ok(RegisterDestination::Bank(level)) => level,
            Ok(RegisterDestination::NestedMemory { offset }) => {
                return Err(EnvironmentError::unsupported(
                    operation,
                    format!("NVMem({offset:#x}) requires a complete guest system-register binding"),
                ))
            }
            Err(AccessFault::Undefined) => return Err(undef()),
            Err(AccessFault::Trap { target, esr }) => {
                let name = match target {
                    ExceptionLevel::El0 | ExceptionLevel::El1 => "aarch64.system_access.trap_el1",
                    ExceptionLevel::El2 => "aarch64.system_access.trap_el2",
                    ExceptionLevel::El3 => "aarch64.system_access.trap_el3",
                };
                return Err(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                    bv(u64::from(esr), 32),
                ));
            }
        };
        let register = access.physical_register(level);
        if access.is_read() {
            let value = read_stack_register(env, register)?.low_u64();
            return Ok(vec![bv(access.normalize_register_value(level, value), 64)]);
        }
        let value =
            access.normalize_register_value(level, access.source_value(i.arguments[1].low_u64()));
        write_stack_register(env, &mut effects, register, value, None)?;
        Ok(Vec::new())
    })();
    result(run, effects)
}

/// Identify the GCSPOPM contract with a destination-write predicate.
pub fn has_popm_write_predicate(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 1 && i.descriptor.identity.name == StackKind::POP_M_BINDING
}

/// Identify the GCS read contracts with a destination-write predicate.
pub fn has_gcs_write_predicate(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 1
        && matches!(
            i.descriptor.identity.name.as_str(),
            StackKind::POP_M_BINDING | StackKind::SWITCH_2_BINDING
        )
}

/// Forward to the revision-0 GCSPOPM or GCSSS2 handler. Only the old GCSSS2
/// callback receives Xt's prior value in input 1.
pub fn invoke_legacy_gcs_read<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    if has_popm_write_predicate(i) {
        return invoke_legacy_popm(i, |legacy| execute(env, legacy));
    }
    if !has_gcs_write_predicate(i) {
        return Err(EnvironmentError::failure(
            "AArch64 GCS stack",
            "expected a revision-1 GCS read contract",
        ));
    }
    contract(i, &[32, 64, 64, 64, 64], &[64, 64])?;
    let rt = i.arguments[0].low_u64() as u32 & 31;
    let mut args = i.arguments.to_vec();
    args[1] = if rt == 31 {
        bv(0, 64)
    } else {
        read_stack_register(env, crate::arm64::regmap::gpr(rt, 64))?
    };
    invoke_legacy_read(
        OpaqueInvocation {
            arguments: &args,
            ..i
        },
        |legacy| execute(env, legacy),
    )
}

/// Preserve an installed revision-0 GCSPOPM handler, whose successful
/// result always commits to Xt.
pub fn invoke_legacy_popm(
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    invoke_legacy_read(i, execute)
}

fn invoke_legacy_read(
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    contract(i, &[32, 64, 64, 64, 64], &[64, 64])?;
    let mut descriptor = i.descriptor.clone();
    descriptor.identity.revision = 0;
    descriptor.outputs.truncate(1);
    let mut result = execute(OpaqueInvocation {
        descriptor: &descriptor,
        ..i
    })?;
    if result.fault.is_none() {
        if result.outputs.len() != 1 {
            return Err(EnvironmentError::failure(
                "AArch64 GCS stack",
                "invalid revision-0 GCS read result",
            ));
        }
        result.outputs.push(bv(1, 64));
    }
    Ok(result)
}

fn decode_stack(
    i: OpaqueInvocation<'_>,
    kind: StackKind,
) -> Result<StackInstruction, EnvironmentError> {
    let outputs: &[u16] = if matches!(kind, StackKind::PopM | StackKind::Switch2) {
        &[64, 64]
    } else {
        &[]
    };
    contract(i, &[32, 64, 64, 64, 64], outputs)?;
    StackInstruction::from_word(i.arguments[0].low_u64() as u32)
        .filter(|instruction| instruction.kind == kind)
        .ok_or_else(|| {
            EnvironmentError::failure("AArch64 GCS stack", "encoding disagrees with binding")
        })
}

#[derive(Clone, Copy)]
pub(super) struct StackContext {
    pub(super) kind: StackKind,
    pub(super) policy: StackPolicy,
    pub(super) exception: ExceptionControls,
    pub(super) atomic_switch: Option<StackCompareExchangePolicy>,
}

pub(super) fn stack_mutation_bound(
    i: OpaqueInvocation<'_>,
    context: StackContext,
    live_controls: bool,
) -> usize {
    if !live_controls && !reaches_stack(i, context) {
        return 0;
    }
    match context.kind {
        StackKind::PushM | StackKind::PopCx | StackKind::Switch2 => 2,
        StackKind::PushX => 6,
        StackKind::Switch1 => context.atomic_switch.map_or(0, |policy| {
            2usize
                .saturating_add(policy.max_reservation_clears)
                .saturating_add(policy.max_translation_writes)
        }),
        StackKind::PopM | StackKind::PopX => 1,
    }
}

pub(super) fn stack_trace_bound(
    i: OpaqueInvocation<'_>,
    context: StackContext,
    live_controls: bool,
) -> Option<usize> {
    (context.kind.read_count() != 0 || context.kind == StackKind::Switch1).then(|| {
        if !live_controls && !reaches_stack(i, context) {
            0
        } else if context.kind == StackKind::Switch1 {
            usize::from(context.atomic_switch.is_some())
        } else {
            context.kind.read_count() + usize::from(context.kind == StackKind::Switch2)
        }
    })
}

fn reaches_stack(i: OpaqueInvocation<'_>, context: StackContext) -> bool {
    decode_stack(i, context.kind).is_ok_and(|insn| {
        insn.prepare(context.policy.controls, context.exception, None) == Ok(true)
    })
}

fn backing_address(mapping: StackMapping, kind: MemoryAccessKind) -> Result<u64, EnvironmentError> {
    if !mapping.permitted {
        return Err(EnvironmentError::architectural_memory_fault(
            FaultKind::new(
                "aarch64.gcs.permission",
                FaultTrigger::Page,
                FaultClass::Fault,
            ),
            kind,
            1,
        ));
    }
    if !mapping.backing_address.is_multiple_of(8) || !mapping.virtual_address.is_multiple_of(8) {
        return Err(EnvironmentError::failure(
            "AArch64 GCS stack",
            "translation lost eight-byte alignment",
        ));
    }
    Ok(mapping.backing_address)
}

fn load_stack<E: MemoryEnvironment>(
    env: &mut E,
    policy: StackPolicy,
    pointer: u64,
    transfer_offset: u64,
    trace: Option<&mut OpaqueMemoryTrace>,
) -> Result<u64, EnvironmentError> {
    let kind = MemoryAccessKind::Load;
    let logical_address = pointer.wrapping_add(transfer_offset);
    let mut virtual_address = logical_address;
    let memory = memory_request(policy.endian);
    let outcome = (policy.translate)(StackAccess {
        logical_address,
        effective_el: policy.controls.current_el,
        kind,
    })
    .and_then(|mapping| {
        virtual_address = mapping.virtual_address;
        env.load_memory(&bv(backing_address(mapping, kind)?, 64), &memory)
    });
    if let Some(trace) = trace {
        trace.accesses.push(OpaqueMemoryAccess {
            kind,
            logical_address: bv(logical_address, 64),
            virtual_address: bv(virtual_address, 64),
            request: memory,
            transfer_offset,
            outcome: outcome.clone(),
        });
    }
    let value = outcome?;
    if value.bits() != 64 {
        return Err(EnvironmentError::failure(
            "AArch64 GCS stack",
            "invalid record width",
        ));
    }
    Ok(value.low_u64())
}

fn store_stack<E: MemoryEnvironment>(
    env: &mut E,
    effects: &mut StateDelta,
    policy: StackPolicy,
    logical_address: u64,
    value: u64,
    trace: Option<&mut OpaqueMemoryTrace>,
) -> Result<(), EnvironmentError> {
    let kind = MemoryAccessKind::Store;
    let memory = memory_request(policy.endian);
    let mut virtual_address = logical_address;
    let mut backing_write_address = None;
    let outcome = (policy.translate)(StackAccess {
        logical_address,
        effective_el: policy.controls.current_el,
        kind,
    })
    .and_then(|mapping| {
        virtual_address = mapping.virtual_address;
        let address = backing_address(mapping, kind)?;
        store(env, effects, address, bv(value, 64), memory.clone())?;
        backing_write_address = Some(address);
        Ok(())
    });
    if let Some(trace) = trace {
        trace.order = OpaqueMemoryOrder::Aarch64GcsStackSwitch {
            backing_write_address,
            synchronized: false,
        };
        trace.accesses.push(OpaqueMemoryAccess {
            kind,
            logical_address: bv(logical_address, 64),
            virtual_address: bv(virtual_address, 64),
            request: memory,
            transfer_offset: 0,
            outcome: outcome.clone().map(|()| bv(value, 64)),
        });
    }
    outcome
}

fn read_stack_register<E: GuestEnvironment>(
    env: &mut E,
    register: RegisterDesc,
) -> Result<BitVector, EnvironmentError> {
    let value = env.read_register(register)?;
    if value.bits() != register.bits {
        return Err(EnvironmentError::failure(
            "AArch64 GCS stack",
            "invalid register width",
        ));
    }
    Ok(value)
}

fn write_stack_register<E: GuestEnvironment>(
    env: &mut E,
    effects: &mut StateDelta,
    register: RegisterDesc,
    value: u64,
    previous: Option<BitVector>,
) -> Result<(), EnvironmentError> {
    let value = bv(value, register.bits);
    let policy = RegisterWritePolicy::Default;
    let reported_previous = env.write_register(register, &value, policy)?;
    effects.registers.push(RegisterDelta {
        register,
        previous: previous.or(reported_previous),
        value,
        policy,
    });
    Ok(())
}

fn exception_record<E: GuestEnvironment>(
    env: &mut E,
    el: ExceptionLevel,
) -> Result<[u64; 4], EnvironmentError> {
    let (Some(elr), Some(spsr)) = (exception_link_register(el), saved_program_status(el)) else {
        return Err(undef());
    };
    let spsr = read_stack_register(env, spsr)?.low_u64();
    let elr = read_stack_register(env, elr)?.low_u64();
    let lr = read_stack_register(env, crate::arm64::regmap::REG_LR)?.low_u64();
    Ok([9, elr, spsr, lr])
}

fn switch_stack<E: GuestEnvironment>(
    env: &mut E,
    effects: &mut StateDelta,
    policy: StackCompareExchangePolicy,
    access: StackCompareExchangeAccess,
    trace: Option<&mut OpaqueMemoryTrace>,
) -> Result<u64, EnvironmentError> {
    let invalid = || EnvironmentError::failure("AArch64 GCSSS1", "invalid atomic outcome");
    let outcome = (policy.compare_exchange)(env, access)?;
    if outcome.reservation_clears.len() > policy.max_reservation_clears
        || outcome.translation_writes.len() > policy.max_translation_writes
        || outcome
            .translation_writes
            .iter()
            .any(|write| write.request.class != MemoryAccessClass::PageTable)
    {
        return Err(invalid());
    }
    effects
        .reservation_clears
        .extend(outcome.reservation_clears);
    effects.memory.extend(outcome.translation_writes);
    match outcome.completion {
        StackCompareExchangeCompletion::Fault(error) => Err(error),
        StackCompareExchangeCompletion::Suppressed { location, returned } => {
            if location.is_write_back_shareable() {
                return Err(invalid());
            }
            Ok(returned)
        }
        StackCompareExchangeCompletion::Transaction {
            location,
            observed,
            written,
            fault,
        } => {
            let event = OpaqueGcsCompareExchange {
                logical_address: access.logical_address,
                location,
                endian: access.endian,
                expected: access.expected,
                desired: access.desired,
                observed,
                written,
            };
            if !event.valid_write(fault.is_some())
                || !location.virtual_address.is_multiple_of(8)
                || !location.backing_address.is_multiple_of(8)
            {
                return Err(invalid());
            }
            if let Some(value) = written {
                effects.memory.push(MemoryDelta {
                    address: bv(location.backing_address, 64),
                    request: event.request(),
                    previous: observed.map(|value| bv(value, 64)),
                    value: bv(value, 64),
                    aarch64_asimd_access: None,
                });
            }
            if let Some(trace) = trace {
                trace.order = OpaqueMemoryOrder::Aarch64GcsCompareExchange(Some(event));
            }
            match fault {
                Some(error) => Err(error),
                None => observed.ok_or_else(invalid),
            }
        }
    }
}

pub(super) fn invoke_stack<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    context: StackContext,
    observed: Option<&mut Option<OpaqueMemoryTrace>>,
) -> Result<OpaqueResult, EnvironmentError> {
    let StackContext {
        kind,
        policy,
        exception,
        atomic_switch,
    } = context;
    let instruction = decode_stack(i, kind)?;
    let mut effects = StateDelta::default();
    let mut trace = observed
        .filter(|_| kind.read_count() != 0 || kind == StackKind::Switch1)
        .map(|observed| {
            observed.insert(OpaqueMemoryTrace {
                order: match kind {
                    StackKind::Switch1 => OpaqueMemoryOrder::Aarch64GcsCompareExchange(None),
                    StackKind::Switch2 => OpaqueMemoryOrder::Aarch64GcsStackSwitch {
                        backing_write_address: None,
                        synchronized: false,
                    },
                    _ => OpaqueMemoryOrder::None,
                },
                accesses: Vec::new(),
            })
        });
    let run = (|| {
        let exlock = if kind.has_exception_lock() && exception.exlock_enabled {
            instruction
                .check_encoding(policy.controls)
                .map_err(stack_fault)?;
            Some(read_stack_register(env, EXLOCK)?)
        } else {
            None
        };
        let locked = exlock.as_ref().map(|value| value.low_u64() == 1);
        if !instruction
            .prepare(policy.controls, exception, locked)
            .map_err(stack_fault)?
        {
            return Ok(if matches!(kind, StackKind::PopM | StackKind::Switch2) {
                vec![bv(0, 64), bv(0, 64)]
            } else {
                Vec::new()
            });
        }
        if !matches!(policy.endian, MemoryEndian::Little | MemoryEndian::Big) {
            return Err(EnvironmentError::failure(
                "AArch64 GCS stack",
                "unresolved execution endianness",
            ));
        }
        let register = stack_pointer(policy.controls.current_el);
        let previous = read_stack_register(env, register)?;
        let pointer = previous.low_u64() & !7;
        let mut outputs = Vec::new();
        let next_pointer = match kind {
            StackKind::PushM => {
                let address = pointer.wrapping_sub(8);
                let value = instruction.source_value(i.arguments[1].low_u64());
                store_stack(env, &mut effects, policy, address, value, None)?;
                address
            }
            StackKind::PushX => {
                let record = exception_record(env, policy.controls.current_el)?;
                for (index, value) in record.into_iter().rev().enumerate() {
                    let address = pointer.wrapping_sub((index as u64 + 1) * 8);
                    store_stack(env, &mut effects, policy, address, value, None)?;
                }
                pointer.wrapping_sub(32)
            }
            StackKind::PopCx => {
                let record = exception_record(env, policy.controls.current_el)?;
                for (index, expected) in record.into_iter().enumerate() {
                    let entry = load_stack(
                        env,
                        policy,
                        pointer,
                        (index as u64) * 8,
                        trace.as_deref_mut(),
                    )?;
                    instruction
                        .check_exception_register(policy.controls, entry, expected)
                        .map_err(stack_fault)?;
                }
                pointer.wrapping_add(32)
            }
            StackKind::Switch1 => {
                let incoming = instruction.source_value(i.arguments[1].low_u64());
                if !incoming.is_multiple_of(8) {
                    return Err(memory_fault(
                        "aarch64.gcs.alignment",
                        FaultTrigger::Alignment,
                    ));
                }
                let atomic = atomic_switch.ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "AArch64 GCSSS1",
                        "missing guarded compare-exchange backend",
                    )
                })?;
                let expected = (incoming & !0xfff) | 1;
                let access = StackCompareExchangeAccess {
                    logical_address: incoming,
                    effective_el: policy.controls.current_el,
                    endian: policy.endian,
                    expected,
                    desired: pointer | 5,
                };
                let observed =
                    switch_stack(env, &mut effects, atomic, access, trace.as_deref_mut())?;
                instruction
                    .check_switch_capability(policy.controls, observed, expected)
                    .map_err(stack_fault)?;
                incoming
            }
            StackKind::Switch2 => {
                let entry = load_stack(env, policy, pointer, 0, trace.as_deref_mut())?;
                instruction
                    .check_record(policy.controls, entry)
                    .map_err(stack_fault)?;
                let outgoing = (entry & !7).wrapping_sub(8);
                let capability = (outgoing & !0xfff) | 1;
                store_stack(
                    env,
                    &mut effects,
                    policy,
                    outgoing,
                    capability,
                    trace.as_deref_mut(),
                )?;
                outputs = vec![bv(outgoing, 64), bv(1, 64)];
                pointer.wrapping_add(8)
            }
            StackKind::PopM | StackKind::PopX => {
                let entry = load_stack(env, policy, pointer, 0, trace.as_deref_mut())?;
                instruction
                    .check_record(policy.controls, entry)
                    .map_err(stack_fault)?;
                for index in 1..kind.read_count() {
                    load_stack(
                        env,
                        policy,
                        pointer,
                        (index as u64) * 8,
                        trace.as_deref_mut(),
                    )?;
                }
                if kind == StackKind::PopM {
                    outputs = vec![bv(entry, 64), bv(1, 64)];
                }
                pointer.wrapping_add((kind.read_count() as u64) * 8)
            }
        };
        write_stack_register(env, &mut effects, register, next_pointer, Some(previous))?;
        if let Some(trace) = trace
            && let OpaqueMemoryOrder::Aarch64GcsStackSwitch {
                backing_write_address,
                ..
            } = trace.order
        {
            trace.order = OpaqueMemoryOrder::Aarch64GcsStackSwitch {
                backing_write_address,
                synchronized: true,
            };
        }
        if kind.has_exception_lock() {
            let next_exlock = kind == StackKind::PopCx && exception.exlock_enabled;
            write_stack_register(env, &mut effects, EXLOCK, u64::from(next_exlock), exlock)?;
        }
        Ok(outputs)
    })();
    result(run, effects)
}

fn stack_fault(fault: StackFault) -> EnvironmentError {
    use ExceptionLevel::{El0, El1, El2, El3};
    let (name, trigger, esr) = match fault {
        StackFault::Undefined => return undef(),
        StackFault::AccessTrap { target, esr } => (
            match target {
                El0 | El1 => "aarch64.gcs.pushm.trap_el1",
                El2 => "aarch64.gcs.pushm.trap_el2",
                El3 => "aarch64.gcs.pushm.trap_el3",
            },
            FaultTrigger::Privileged,
            esr,
        ),
        StackFault::ExceptionAccessTrap { esr } => (
            "aarch64.gcs.exception.trap_el2",
            FaultTrigger::Privileged,
            esr,
        ),
        StackFault::ExceptionLock { target } => (
            match target {
                El0 | El1 => "aarch64.gcs.exlock_el1",
                El2 => "aarch64.gcs.exlock_el2",
                El3 => "aarch64.gcs.exlock_el3",
            },
            FaultTrigger::Privileged,
            0xb610_0000,
        ),
        StackFault::DataCheck { target, esr } => (
            match target {
                El0 | El1 => "aarch64.gcs.data_check_el1",
                El2 => "aarch64.gcs.data_check_el2",
                El3 => "aarch64.gcs.data_check_el3",
            },
            FaultTrigger::Privileged,
            esr,
        ),
    };
    EnvironmentError::architectural_fault_with_value(
        FaultKind::new(name, trigger, FaultClass::Fault),
        bv(esr.into(), 32),
    )
}

fn memory_fault(name: &'static str, trigger: FaultTrigger) -> EnvironmentError {
    EnvironmentError::architectural_memory_fault(
        FaultKind::new(name, trigger, FaultClass::Fault),
        MemoryAccessKind::Store,
        1,
    )
}

fn store_fault(error: StoreFault) -> EnvironmentError {
    match error {
        StoreFault::Undefined => undef(),
        StoreFault::Trap { target, esr } => {
            let name = match target {
                ExceptionLevel::El0 | ExceptionLevel::El1 => "aarch64.gcs.store.trap_el1",
                ExceptionLevel::El2 => "aarch64.gcs.store.trap_el2",
                ExceptionLevel::El3 => "aarch64.gcs.store.trap_el3",
            };
            EnvironmentError::architectural_fault_with_value(
                FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                bv(esr.into(), 32),
            )
        }
        StoreFault::StackPointerAlignment => fault("aarch64.sp.alignment", FaultTrigger::Alignment),
        StoreFault::DataAlignment => memory_fault("aarch64.gcs.alignment", FaultTrigger::Alignment),
    }
}
