use super::*;

#[test]
fn decoded_arm64_guest_contracts_pass_direct_and_replay_preflight() {
    use crate::arm64::{decode::Farm64Decoder, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
    };
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    // RDVL, CLREX, DMB ISH, DMB ISHLD, and a guest-governed LDIAPP pair.
    for word in [
        0x04bf5000u32,
        0xd5033f5f,
        0xd5033bbf,
        0xd50339bf,
        0xd9800800,
    ] {
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context)
            .unwrap()
            .instruction;
        let entry = &ARM64_SEMANTICS[usize::from(
            crate::arm64::decode::sem_index(insn.instruction())
                .unwrap()
                .get(),
        )];
        for replay in [false, true] {
            let mut emitter = LlvmEmitter::new("arm64_guest", "guest_contract").unwrap();
            if replay {
                let mut rtl = RtlEmitter::new();
                let control = crate::arm64::lift(
                    &mut LiftCtx {
                        emitter: &mut rtl,
                        arch: &ARM64_MANIFEST,
                        mode: A64,
                        profile: crate::arm64::profile_of(A64).unwrap(),
                        insn_va: insn.address(),
                        next_va: insn.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut NoState,
                    },
                    &insn,
                    entry,
                )
                .unwrap();
                let mut fragment = rtl.finish(control);
                fragment
                    .optimize(crate::ir::OptimizeConfig::default())
                    .unwrap();
                fragment.replay_with_values(&mut emitter).unwrap();
            } else {
                crate::arm64::lift(
                    &mut LiftCtx {
                        emitter: &mut emitter,
                        arch: &ARM64_MANIFEST,
                        mode: A64,
                        profile: crate::arm64::profile_of(A64).unwrap(),
                        insn_va: insn.address(),
                        next_va: insn.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut NoState,
                    },
                    &insn,
                    entry,
                )
                .unwrap();
            }
            unsafe {
                LLVMBuildRetVoid(emitter.builder);
                emitter.verify_module().unwrap();
            }
            let ir = emitter.to_string();
            match word {
                0x04bf5000 => assert!(!emitter.opaque_diagnostics().is_empty(), "{ir}"),
                0xd5033f5f => {
                    assert!(
                        ir.contains("@archsem.memory.unsupported.reservation.clear.i32(i32 "),
                        "{ir}"
                    );
                    assert!(!ir.contains("fence "), "{ir}");
                }
                0xd5033bbf => {
                    assert!(ir.contains("fence acq_rel"), "{ir}");
                    assert!(emitter.fence_diagnostics().is_empty(), "{ir}");
                }
                0xd50339bf => assert_eq!(emitter.fence_diagnostics().len(), 1),
                _ => assert!(!emitter.memory_diagnostics().is_empty(), "{ir}"),
            }
        }
    }
    let emitter = LlvmEmitter::new("arm64_guest", "invalid_contract").unwrap();
    let mut invalid = OpaqueIntrinsic::legacy_value("aarch64.invalid", 0, 16);
    invalid.outputs[0].bits = 0;
    let before = emitter.to_string();
    assert!(emitter.preflight_opaque_contract(&invalid).is_err());
    assert_eq!(emitter.to_string(), before);
}

#[test]
fn arm64_overlap_programs_lift_and_replay_to_verified_guarded_llvm() {
    use crate::arm64::{decode::Farm64Decoder, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
    };
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    for word in [0x9980_0800u32, 0xd980_0800, 0x99c0_0800, 0xd9c0_0800] {
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context)
            .unwrap()
            .instruction;
        let entry = &ARM64_SEMANTICS[usize::from(
            crate::arm64::decode::sem_index(insn.instruction())
                .unwrap()
                .get(),
        )];
        for replay in [false, true] {
            let mut emitter = LlvmEmitter::new("arm64_overlap", "overlap").unwrap();
            if replay {
                let mut rtl = RtlEmitter::new();
                let control = crate::arm64::lift(
                    &mut LiftCtx {
                        emitter: &mut rtl,
                        arch: &ARM64_MANIFEST,
                        mode: A64,
                        profile: crate::arm64::profile_of(A64).unwrap(),
                        insn_va: insn.address(),
                        next_va: insn.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut NoState,
                    },
                    &insn,
                    entry,
                )
                .unwrap();
                let mut fragment = rtl.finish(control);
                fragment
                    .optimize(crate::ir::OptimizeConfig::default())
                    .unwrap();
                fragment.replay_with_values(&mut emitter).unwrap();
            } else {
                crate::arm64::lift(
                    &mut LiftCtx {
                        emitter: &mut emitter,
                        arch: &ARM64_MANIFEST,
                        mode: A64,
                        profile: crate::arm64::profile_of(A64).unwrap(),
                        insn_va: insn.address(),
                        next_va: insn.next_address(),
                        image: None,
                        binary_mode: BinaryMode::Image,
                        arch_state: &mut NoState,
                    },
                    &insn,
                    entry,
                )
                .unwrap();
            }
            unsafe {
                LLVMBuildRetVoid(emitter.builder);
                emitter.verify_module().unwrap();
            }
            let ir = emitter.to_string();
            assert!(ir.contains("fault.cond.raise:"), "{ir}");
            assert!(ir.contains("reg.write.cond.commit:"), "{ir}");
            assert_eq!(emitter.memory_diagnostics().len(), 1);
            assert!(matches!(
                emitter.memory_diagnostics()[0].error,
                MemoryLoweringError::UnsupportedOrdering(
                    MemoryOrdering::Release | MemoryOrdering::AcquirePerLocation
                )
            ));
            assert!(
                ir.contains(if entry.mnemonic == "STLR" {
                    "mem.store.cond.access:"
                } else {
                    "mem.load.cond.access:"
                }),
                "{ir}"
            );
        }
    }
}

#[test]
fn guarded_fault_terminates_only_the_true_edge_and_verifies_with_following_effects() {
    for predicate in [0, 1] {
        let mut emitter = LlvmEmitter::new("archsem_fault", "guarded_fault").unwrap();
        assert!(emitter.preserves_guarded_faults());
        let predicate = emitter.imm(predicate, 1);
        let kind = FaultKind::new(
            "aarch64.undefined_instruction",
            architectura_core::FaultTrigger::Undefined,
            architectura_core::FaultClass::Fault,
        );
        emitter.trap_if(predicate, kind);
        let value = emitter.imm(7, 64);
        emitter.write_reg(RegisterDesc::physical(0, 0, 64), value);
        unsafe {
            LLVMBuildRetVoid(emitter.builder);
            emitter.verify_module().unwrap();
        }
        let ir = emitter.to_string();
        let raise = ir
            .split("fault.cond.raise:")
            .nth(1)
            .unwrap()
            .split("fault.cond.cont:")
            .next()
            .unwrap();
        assert!(raise.contains("call void @llvm.trap()"), "{ir}");
        assert!(raise.contains("unreachable"), "{ir}");
        assert!(!raise.contains("store i64 7"), "{ir}");
        let continuation = ir.split("fault.cond.cont:").nth(1).unwrap();
        assert!(continuation.contains("store i64 7"), "{ir}");
        assert!(!continuation.contains("call void @llvm.trap()"), "{ir}");
    }
}

#[test]
fn guarded_register_write_places_the_commit_only_on_the_true_edge() {
    let mut emitter = LlvmEmitter::new("archsem_register", "guarded_write").unwrap();
    assert!(emitter.preserves_guarded_register_writes());
    let value = emitter.imm(7, 64);
    let predicate = emitter.imm(0, 1);
    emitter.write_reg_cond_with_policy(
        RegisterDesc::physical(0, 0, 64),
        value,
        predicate,
        architectura_core::RegisterWritePolicy::Default,
    );
    let ir = emitter.to_string();
    assert!(
        ir.contains("br i1 false, label %reg.write.cond.commit, label %reg.write.cond.cont"),
        "{ir}"
    );
    let commit = ir
        .split("reg.write.cond.commit:")
        .nth(1)
        .unwrap()
        .split("reg.write.cond.cont:")
        .next()
        .unwrap();
    assert!(commit.contains("store i64 7"), "{ir}");
    assert!(
        !ir.split("reg.write.cond.cont:")
            .nth(1)
            .unwrap()
            .contains("store i64 7"),
        "{ir}"
    );
}

#[test]
fn conventional_predication_suppresses_the_false_memory_access() {
    let mut emitter =
        LlvmEmitter::new("archsem_memory", "predicated").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let predicate = emitter.imm(0, 1);
    let load_request = ordinary_memory_request(32).conventional_guarded_load();
    let loaded = emitter.load_cond(address, predicate, load_request);
    assert_eq!(unsafe { emitter.width(loaded) }, 32);

    let ir = emitter.to_string();
    assert!(ir.contains("br i1"), "{ir}");
    assert!(ir.contains("load volatile i32"), "{ir}");
    assert!(ir.contains("phi i32"), "{ir}");
    assert!(emitter.memory_diagnostics().is_empty());
}

#[test]
fn unsupported_conditional_memory_calls_are_only_on_the_true_edge() {
    for load in [false, true] {
        for predicate in [0, 1] {
            let mut emitter = LlvmEmitter::new("archsem_guarded_memory", "fallback").unwrap();
            let addr = emitter.imm(0x4000, 64);
            let cond = emitter.imm(predicate, 1);
            let mut request = ordinary_memory_request(32);
            request.endian = MemoryEndian::Big;
            if load {
                let _ = emitter.load_cond(addr, cond, request.conventional_guarded_load());
            } else {
                let value = emitter.imm(7, 32);
                emitter.store_cond(addr, value, cond, request.conventional_guarded_store());
            }
            unsafe {
                LLVMBuildRetVoid(emitter.builder);
                emitter.verify_module().unwrap();
            }
            assert_eq!(emitter.memory_diagnostics().len(), 1);
            assert!(matches!(
                emitter.memory_diagnostics()[0].error,
                MemoryLoweringError::UnsupportedEndian(MemoryEndian::Big)
            ));
            let ir = emitter.to_string();
            let marker = if load {
                "mem.load.cond.access:"
            } else {
                "mem.store.cond.access:"
            };
            let access = ir
                .split(marker)
                .nth(1)
                .unwrap()
                .split(".cond.cont:")
                .next()
                .unwrap();
            assert!(access.contains("call "), "{ir}");
            assert!(!ir.split(marker).next().unwrap().contains("call "), "{ir}");
            let continuation = ir
                .split(if load {
                    "mem.load.cond.cont:"
                } else {
                    "mem.store.cond.cont:"
                })
                .nth(1)
                .unwrap();
            assert!(!continuation.contains("call "), "{ir}");
            if load {
                assert!(continuation.contains("phi i32"), "{ir}");
            }
        }
    }
}

#[test]
fn incompatible_predicated_contract_is_not_treated_as_conventional() {
    let mut emitter =
        LlvmEmitter::new("archsem_memory", "bad_predicate").expect("valid test LLVM names");
    let address = emitter.imm(0x1000, 64);
    let predicate = emitter.imm(0, 1);
    let mut request = ordinary_memory_request(32).conventional_guarded_load();
    request.guard = GuardPolicy::Conditional {
        evaluation: GuardEvaluation::LAZY,
        false_effect: FalseGuardEffect::SuppressAccessAndFaults,
        false_load: FalseLoadValue::AllOnes,
    };
    let _ = emitter.load_cond(address, predicate, request);

    let ir = emitter.to_string();
    assert!(
        ir.contains("archsem.memory.unsupported.load.cond.guard"),
        "{ir}"
    );
    assert!(matches!(
        emitter.memory_diagnostics()[0].error,
        MemoryLoweringError::UnsupportedGuard(_)
    ));
}
