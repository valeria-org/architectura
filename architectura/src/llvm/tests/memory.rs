use super::*;

#[test]
fn limited_region_ordering_requires_a_guest_adapter() {
    let mut request = ordinary_memory_request(32);
    request.atomicity =
        architectura_core::Atomicity::Atomic(architectura_core::AtomicAccess::single(
            architectura_core::AtomicUnit::Access,
            architectura_core::AtomicScope::System,
            architectura_core::AtomicDomain::FullSystem,
        ));
    for ordering in [
        MemoryOrdering::AcquireLimitedRegion,
        MemoryOrdering::ReleaseLimitedRegion,
        MemoryOrdering::RelaxedLimitedRegion,
    ] {
        request.ordering = ordering;
        assert!(request.validate().is_ok());
        assert!(
            matches!(classify_memory_request(&request, ExpectedGuard::Unconditional, 64, Some(32)), Err(MemoryLoweringError::UnsupportedOrdering(found)) if found == ordering)
        );
        assert!(llvm_atomic_ordering(ordering).is_none());
    }
}

#[test]
fn unprivileged_and_unknown_permissions_require_explicit_lowering() {
    let mut request = ordinary_memory_request(32);
    assert!(classify_memory_request(&request, ExpectedGuard::Unconditional, 64, Some(32)).is_ok());
    for privilege in [
        architectura_core::MemoryPrivilegePolicy::Unprivileged,
        architectura_core::MemoryPrivilegePolicy::Unknown,
    ] {
        request.privilege = privilege;
        assert!(
            matches!(classify_memory_request(&request, ExpectedGuard::Unconditional, 64, Some(32)),
            Err(MemoryLoweringError::UnsupportedPrivilege(found)) if found == privilege)
        );
    }
}

#[test]
fn emitter_creation_rejects_external_names_with_nul_without_panicking() {
    assert!(matches!(
        LlvmEmitter::new("bad\0module", "function"),
        Err(LlvmEmitterCreationError::ModuleNameContainsNul { position: 3 })
    ));
    assert!(matches!(
        LlvmEmitter::new("module", "bad\0function"),
        Err(LlvmEmitterCreationError::FunctionNameContainsNul { position: 3 })
    ));
}

#[test]
fn atomic_contract_lowers_success_and_failure_ordering_without_flattening() {
    let mut emitter = LlvmEmitter::new("archsem_atomic", "ordered").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let value = emitter.imm(1, 32);
    let rmw = atomic_event(
        atomic_request(
            32,
            MemoryOrdering::SequentiallyConsistent,
            ReservationAction::None,
        ),
        MemoryEventKind::ReadModifyWrite,
        CompareExchangeFailureOrdering::NotApplicable,
    );
    let _ = emitter.atomic_rmw(AtomicOp::Add, address, value, rmw);

    let expected = emitter.imm(2, 32);
    let desired = emitter.imm(3, 32);
    let cmpxchg = atomic_event(
        atomic_request(32, MemoryOrdering::AcquireRelease, ReservationAction::None),
        MemoryEventKind::CompareExchange,
        CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Acquire),
    );
    let _ = emitter.atomic_cmpxchg(address, expected, desired, cmpxchg);

    let ir = emitter.to_string();
    assert!(ir.contains("atomicrmw volatile add ptr"), "{ir}");
    assert!(ir.contains("seq_cst"), "{ir}");
    assert!(ir.contains("cmpxchg volatile ptr"), "{ir}");
    assert!(ir.contains("acq_rel acquire"), "{ir}");
    assert!(emitter.memory_diagnostics().is_empty());
}

#[test]
fn exclusive_and_unrepresentable_fence_contracts_remain_observable_and_diagnosed() {
    let mut emitter =
        LlvmEmitter::new("archsem_atomic", "fallbacks").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let exclusive = atomic_event(
        atomic_request(
            64,
            MemoryOrdering::Relaxed,
            ReservationAction::Establish(architectura_core::ReservationId(7)),
        ),
        MemoryEventKind::LoadExclusive,
        CompareExchangeFailureOrdering::NotApplicable,
    );
    let _ = emitter.load_exclusive(address, exclusive);

    let lfence = FenceRequest::new(
        FenceKind::Combined,
        MemoryOrdering::Acquire,
        FenceScope::System,
        FenceDomain::FullSystem,
        FenceAccess::Reads,
        FenceCompletion::CompleteAccesses,
    );
    emitter.fence(lfence);

    let ir = emitter.to_string();
    assert!(
        ir.contains("archsem.memory.unsupported.atomic.load_exclusive.reservation"),
        "{ir}"
    );
    assert!(ir.contains("archsem.memory.unsupported.fence.kind"), "{ir}");
    assert!(matches!(
        emitter.memory_diagnostics()[0],
        MemoryLoweringDiagnostic {
            operation: MemoryOperation::LoadExclusive,
            request: MemoryAccessRequest {
                reservation: ReservationAction::Establish(architectura_core::ReservationId(7)),
                ..
            },
            error: MemoryLoweringError::UnsupportedReservation(ReservationAction::Establish(
                architectura_core::ReservationId(7)
            )),
        }
    ));
    assert_eq!(
        emitter.fence_diagnostics(),
        &[FenceLoweringDiagnostic {
            request: lfence,
            error: FenceLoweringError::UnsupportedKind(FenceKind::Combined),
        }]
    );
}

#[test]
fn representable_guest_fence_uses_native_llvm_ordering() {
    let mut emitter = LlvmEmitter::new("archsem_fence", "native").expect("valid test LLVM names");
    emitter.fence(FenceRequest::new(
        FenceKind::Memory,
        MemoryOrdering::AcquireRelease,
        FenceScope::System,
        FenceDomain::FullSystem,
        FenceAccess::ReadsAndWrites,
        FenceCompletion::OrderingOnly,
    ));
    let ir = emitter.to_string();
    assert!(ir.contains("fence acq_rel"), "{ir}");
    assert!(emitter.fence_diagnostics().is_empty());
}

#[test]
fn ordinary_memory_request_lowers_at_declared_width_and_conservative_volatility() {
    let mut emitter =
        LlvmEmitter::new("archsem_memory", "ordinary").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let value = emitter.imm(0xfeed_beef, 32);
    let request = ordinary_memory_request(32);
    let loaded = emitter.load(address, request.clone());
    assert_eq!(unsafe { emitter.width(loaded) }, 32);
    let mut store_request = request;
    store_request.volatility = MemoryVolatility::Unknown;
    emitter.store(address, value, store_request);

    let ir = emitter.to_string();
    assert!(ir.contains("load volatile i32"), "{ir}");
    assert!(ir.contains("store volatile i32"), "{ir}");
    assert!(emitter.memory_diagnostics().is_empty());
}

#[test]
fn unresolved_data_space_is_not_guessed_from_the_legacy_identity() {
    let mut emitter =
        LlvmEmitter::new("archsem_memory", "unknown_space").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
    let _ = emitter.load(address, request);

    let ir = emitter.to_string();
    assert!(
        ir.contains("archsem.memory.unsupported.load.address_space_resolution"),
        "{ir}"
    );
    assert!(matches!(
        emitter.memory_diagnostics()[0].error,
        MemoryLoweringError::UnsupportedAddressSpaceResolution(AddressSpaceResolution::Unknown)
    ));
}

#[test]
fn unsupported_memory_contract_uses_observable_external_calls_and_diagnostics() {
    let mut emitter =
        LlvmEmitter::new("archsem_memory", "unsupported").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let value = emitter.imm(7, 32);
    let mut request = ordinary_memory_request(32);
    request.endian = MemoryEndian::Big;
    let loaded = emitter.load(address, request.clone());
    assert_eq!(unsafe { emitter.width(loaded) }, 32);
    emitter.store(address, value, request);

    let ir = emitter.to_string();
    assert!(
        ir.contains("archsem.memory.unsupported.load.endian"),
        "{ir}"
    );
    assert!(
        ir.contains("archsem.memory.unsupported.store.endian"),
        "{ir}"
    );
    assert_eq!(emitter.memory_diagnostics().len(), 2);
    assert!(emitter.memory_diagnostics().iter().all(|diagnostic| {
        matches!(
            diagnostic.error,
            MemoryLoweringError::UnsupportedEndian(MemoryEndian::Big)
        )
    }));
}

#[test]
fn guest_atomicity_uses_explicit_boundary_and_retains_the_policy() {
    let mut emitter = LlvmEmitter::new("guest_atomicity", "unsupported").unwrap();
    let address = emitter.imm(0x4000, 64);
    let value = emitter.imm(7, 64);
    let mut request = ordinary_memory_request(64);
    request.atomicity = Atomicity::GuestDefined {
        policy: architectura_core::GuestAtomicityPolicy::new(
            architectura_core::Architecture::ARM64,
            19,
        ),
        group: Some(architectura_core::AtomicGroupMembership {
            group: architectura_core::AtomicGroupId(41),
            member_index: 1,
            member_count: 2,
        }),
    };
    emitter.load(address, request.clone());
    emitter.store(address, value, request.clone());
    assert_eq!(emitter.memory_diagnostics().len(), 2);
    for diagnostic in emitter.memory_diagnostics() {
        assert_eq!(diagnostic.request, request);
        assert_eq!(
            diagnostic.error,
            MemoryLoweringError::UnsupportedAtomicity(request.atomicity)
        );
    }
    let ir = emitter.to_string();
    assert!(
        ir.contains("archsem.memory.unsupported.load.atomicity"),
        "{ir}"
    );
    assert!(
        ir.contains("archsem.memory.unsupported.store.atomicity"),
        "{ir}"
    );
    assert!(!ir.contains("load i64"), "{ir}");
    assert!(!ir.contains("store i64"), "{ir}");
}

#[test]
fn structured_memory_and_fault_contracts_use_observable_external_calls() {
    let mut emitter = LlvmEmitter::new("opaque", "effects").expect("valid LLVM names");
    let memory = OpaqueIntrinsic::legacy_effect("memory.effect", 0, &[], true);
    emitter.try_opaque_intrinsic(memory.clone(), &[]).unwrap();

    let mut fault = OpaqueIntrinsic::legacy_value("fault.effect", 0, 8);
    fault.faults = architectura_core::OpaqueFaultBehavior::Unknown;
    fault.fidelity.facets = fault
        .fidelity
        .facets
        .union(architectura_core::ObservableFacets::FAULTS);
    emitter.try_opaque_intrinsic(fault.clone(), &[]).unwrap();

    assert_eq!(emitter.opaque_diagnostics().len(), 2);
    assert_eq!(emitter.opaque_diagnostics()[0].descriptor, memory);
    assert_eq!(emitter.opaque_diagnostics()[1].descriptor, fault);
    let text = emitter.to_string();
    assert_eq!(
        text.matches("call void @archsem.opaque").count(),
        1,
        "{text}"
    );
    assert_eq!(text.matches("call i8 @archsem.opaque").count(), 1, "{text}");
}

#[test]
fn reporting_load_requires_opt_in_and_emits_a_verified_guarded_pair() {
    let mut emitter = LlvmEmitter::new("reporting", "load_pair").unwrap();
    let before = emitter.to_string();
    assert!(emitter.preflight_fault_reporting_load().is_err());
    assert_eq!(emitter.to_string(), before);
    emitter.enable_guest_fault_reporting_loads();
    assert!(emitter.preflight_fault_reporting_load().is_ok());
    let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 16, 8, MemoryEndian::Little)
        .conventional_guarded_load();
    let address = emitter.imm(0x1000, 64);
    let cond = emitter.imm(1, 1);
    let (data, fault) = emitter.load_try(address, cond, request.clone());
    assert_eq!(unsafe { LLVMGetIntTypeWidth(LLVMTypeOf(data)) }, 16);
    assert_eq!(unsafe { LLVMGetIntTypeWidth(LLVMTypeOf(fault)) }, 1);
    assert_eq!(
        emitter.fault_reporting_load_diagnostics()[0].request,
        request
    );
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    let ir = emitter.to_string();
    assert!(ir.contains("load.try.guest."));
    assert!(ir.contains("phi i16"));
    assert!(ir.contains("phi i1"));
}
