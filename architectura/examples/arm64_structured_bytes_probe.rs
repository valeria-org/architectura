//! Check unaligned structured ASIMD byte transfers through the checked lift.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    pair_memory::ScaGranule,
    regmap,
    unprivileged::{DirectPermissions, ExceptionLevel},
    CpaLevel, CpaPolicy, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_asimd_access::{
        AsimdDevicePagePolicy, AsimdMemoryAccess, AsimdMemoryAttributes, AsimdMemoryMapping,
        AsimdMemoryPolicy, AsimdStructuredMemoryControls, AsimdTagCheckMode, AsimdTagFaultRegister,
        AsimdTagFaultSynchronization, StreamingTagChecks,
    },
    aarch64_guest::{MemoryPolicy, State, ALLOCATION_TAG_SPACE},
    aarch64_memory::MemoryControls,
    ArchitecturallyVisibleState, BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent,
    MemoryAccessKind, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution, ReferenceTraceEvent,
};
use architectura_core::{
    Aarch64AsimdAccess, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, LiftCtx, MemoryAccessRequest,
    MemoryEndian, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const RAW: u64 = 0x21ff_ffff_ffff_fffc;
const WRAPPED: u64 = 0x2200_0000_0000_0000;
const POISONED: u64 = 0x2180_0000_0000_0000;
const UPPER: u64 = 0x4ffc;
const LOWER: u64 = 0x6000;
const DATA: u64 = 0x8877_6655_4433_2211;
const INITIAL: [u8; 8] = [0xa0, 0xa1, 0xa2, 0xa3, 0xb0, 0xb1, 0xb2, 0xb3];

fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
}

#[path = "support/arm64_structured_device.rs"]
mod device;

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut ConcreteEnvironment,
    store: bool,
) -> ReferenceExecution {
    let word: u32 = if store { 0x0d9f_8440 } else { 0x0ddf_8440 };
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    emitter.finish_vm(lifted)
}

fn translate<const DEVICE: bool, const HOST_ERROR: bool>(
    access: AsimdMemoryAccess,
) -> Result<AsimdMemoryMapping, EnvironmentError> {
    let offset = access.byte_offset.expect("byte access");
    assert_eq!(access.width, 8);
    assert_eq!(access.lowest_address, offset == 0);
    let fault = |name, trigger| {
        EnvironmentError::architectural_memory_fault(
            FaultKind::new(name, trigger, FaultClass::Fault),
            access.kind,
            usize::from(offset) + 1,
        )
    };
    if access.logical_address == POISONED {
        return Err(fault("aarch64.asimd.address_size", FaultTrigger::Page));
    }
    if offset >= 4 && HOST_ERROR {
        return Err(EnvironmentError::failure(
            "byte probe",
            "later mapping unavailable",
        ));
    }
    let (virtual_base, backing_base, within_base) = if offset < 4 {
        (RAW, UPPER, offset)
    } else {
        (WRAPPED, LOWER, offset - 4)
    };
    assert_eq!(
        access.logical_address,
        virtual_base + u64::from(within_base)
    );
    Ok(AsimdMemoryMapping {
        backing_address: backing_base + u64::from(within_base),
        permissions: DirectPermissions {
            ap: 1,
            serves_el0: true,
            ..Default::default()
        }
        .data(),
        attributes: if offset >= 4 && DEVICE {
            AsimdMemoryAttributes::Device {
                supports_unaligned: false,
            }
        } else {
            AsimdMemoryAttributes::Normal {
                tag_check: AsimdTagCheckMode::Asynchronous,
            }
        },
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Wrap,
    Checked,
    DeviceFault,
    DeviceAllowed,
    HostError,
    Alignment,
}

fn run(decode: &DecodeContext<NoDecodeState>, store: bool, endian: MemoryEndian, case: Case) {
    let mut guest = State::default();
    if case == Case::Checked {
        guest.cpa = Some(
            CpaPolicy::from_sctlr2(CpaLevel::Cpa2, 1 << 9, false, false)
                .with_checked_address_increment(true),
        );
    }
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 1 << 2, None).unwrap())
        .with_arm64_services(guest)
        .with_arm64_memory(MemoryPolicy {
            endian,
            address_mask: u64::MAX,
            enforce_sp_alignment: false,
            enforce_zt_alignment: false,
            mops: None,
        })
        .unwrap()
        .with_arm64_asimd_memory(AsimdMemoryPolicy {
            access_el: ExceptionLevel::El1,
            streaming_tag_checks: StreamingTagChecks::Check,
            translate: match case {
                Case::DeviceFault | Case::DeviceAllowed => translate::<true, false>,
                Case::HostError => translate::<false, true>,
                _ => translate::<false, false>,
            },
        })
        .with_arm64_asimd_access_controls(AsimdStructuredMemoryControls {
            alignment_enforced: case == Case::Alignment,
            sca_granule: ScaGranule::Bytes(core::num::NonZeroU64::new(16).unwrap()),
            device_page: if case == Case::DeviceAllowed {
                AsimdDevicePagePolicy::Allow
            } else {
                AsimdDevicePagePolicy::Fault
            },
        });
    env.set_register(regmap::gpr(2, 64), bv(RAW, 64)).unwrap();
    env.set_register(regmap::scalable_vector(0), bv(DATA, 2048))
        .unwrap();
    env.set_register(
        RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128),
        bv(DATA, 128),
    )
    .unwrap();
    env.set_register(regmap::REG_STREAMING, bv(0, 1)).unwrap();
    for (backing, data) in [(UPPER, &INITIAL[..4]), (LOWER, &INITIAL[4..])] {
        env.initialize_memory_bytes(AddrSpace::Data, &bv(backing, 64), data)
            .unwrap();
        env.initialize_memory_bytes(ALLOCATION_TAG_SPACE, &bv(backing & !15, 64), &[3])
            .unwrap();
    }
    let result = execute(decode, &mut env, store);

    let (completed, expected_fault) = match case {
        Case::Wrap | Case::DeviceAllowed => (8, None),
        Case::Checked => (4, Some(("aarch64.asimd.address_size", Some(POISONED)))),
        Case::DeviceFault => (4, Some(("aarch64.asimd.device_alignment", Some(WRAPPED)))),
        Case::HostError => (0, None),
        Case::Alignment => (0, Some(("aarch64.asimd.alignment", None))),
    };
    if case == Case::HostError {
        assert!(result.completion.is_err());
    } else if let Some((name, address)) = expected_fault {
        assert!(
            matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name)
        );
        assert!(result.trace.iter().any(|entry| matches!(entry,
            ReferenceTraceEvent::MemoryFault { address: raw, aarch64_asimd_access, .. }
                if raw.low_u64() == RAW
                    && aarch64_asimd_access.map(|access| (access.offset_bytes, access.effective_address))
                        == address.map(|address| (4, address))
        )));
        if store {
            assert!(matches!(result.visible_state,
                ArchitecturallyVisibleState::Aarch64StructuredStoreFault { base, .. }
                    if base.low_u64() == RAW));
        }
    } else {
        assert!(
            matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
            "{case:?} {store} {endian:?}: {:?}",
            result.completion
        );
    }

    let data = if endian == MemoryEndian::Big {
        DATA.to_be_bytes()
    } else {
        DATA.to_le_bytes()
    };
    let mut observed = INITIAL;
    let mut locations = Vec::new();
    for (index, cell) in observed.iter_mut().enumerate() {
        let index = index as u64;
        let backing = if index < 4 {
            UPPER + index
        } else {
            LOWER + index - 4
        };
        *cell = env.memory_byte(AddrSpace::Data, &bv(backing, 64)).unwrap();
        locations.push(backing);
    }
    let writes = result.outcome.events.iter().find_map(|event| match event {
        ExecutionEvent::MemoryStoreProgress {
            address, writes, ..
        } => {
            assert_eq!(address.low_u64(), RAW);
            Some(writes)
        }
        _ => None,
    });
    if store {
        assert_eq!(&observed[..completed], &data[..completed]);
        assert_eq!(&observed[completed..], &INITIAL[completed..]);
        assert_eq!(writes.map_or(0, Vec::len), completed);
        for (index, write) in writes.into_iter().flatten().enumerate() {
            let provenance = write.aarch64_asimd_access.unwrap();
            assert_eq!(provenance.offset_bytes as usize, index);
            assert_eq!(write.address.low_u64(), RAW + index as u64);
            assert_eq!(provenance.effective_address, RAW + index as u64);
            assert_eq!(provenance.backing_address, locations[index]);
            assert_eq!(
                write.previous.as_ref().unwrap().low_u64(),
                u64::from(INITIAL[index])
            );
        }
    } else {
        assert_eq!(observed, INITIAL);
        assert!(writes.is_none());
        if completed == 8 {
            let value = if endian == MemoryEndian::Big {
                u64::from_be_bytes(INITIAL)
            } else {
                u64::from_le_bytes(INITIAL)
            };
            assert_eq!(
                env.register(regmap::scalable_vector(0)).unwrap().low_u64(),
                value
            );
        }
    }
    assert_eq!(
        env.register(regmap::gpr(2, 64)).unwrap().low_u64(),
        if completed == 8 { RAW + 8 } else { RAW },
    );
    let bank = AsimdTagFaultRegister::TfsrEl1;
    assert_eq!(env.arm64_asimd_tag_fault_status(bank), 0);
    env.synchronize_arm64_asimd_tag_faults(
        bank,
        AsimdTagFaultSynchronization::ExceptionEntry { itfsb: true },
    );
    assert_eq!(
        env.arm64_asimd_tag_fault_status(bank),
        match completed {
            0 => 0,
            4 => 2,
            8 if case == Case::DeviceAllowed => 2,
            _ => 3,
        }
    );
}

fn verify_planner() {
    let cpa = CpaPolicy::from_sctlr2(CpaLevel::Cpa2, 1 << 9, false, false)
        .with_checked_address_increment(true);
    let memory = MemoryControls {
        cpa,
        ..MemoryControls::default()
    };
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little);
    request.aarch64_asimd_access = Some(Aarch64AsimdAccess {
        tagchecked: true,
        pan_applies: true,
        structured_offset_bytes: Some(8),
    });
    let mut controls = AsimdStructuredMemoryControls::default();
    let plan = controls
        .plan(memory, RAW, &request, MemoryAccessKind::Store)
        .unwrap()
        .unwrap();
    assert_eq!(plan.units().nth(4).unwrap().logical_address, POISONED);
    let already_poisoned = 0x217f_ffff_ffff_fffc;
    let plan = controls
        .plan(memory, already_poisoned, &request, MemoryAccessKind::Store)
        .unwrap()
        .unwrap();
    assert_eq!(
        plan.units().nth(4).unwrap().logical_address,
        0x2140_0000_0000_0000
    );
    controls.sca_granule = ScaGranule::Unbounded;
    let plan = controls
        .plan(memory, RAW, &request, MemoryAccessKind::Store)
        .unwrap()
        .unwrap();
    assert!(!plan.is_split());
    assert_eq!(plan.units().next().unwrap().logical_address, RAW);
}

fn main() {
    verify_planner();
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    if std::env::args().nth(1).as_deref() == Some("--device") {
        device::run(&decode);
        return;
    }
    for endian in [MemoryEndian::Little, MemoryEndian::Big] {
        for store in [false, true] {
            for case in [
                Case::Wrap,
                Case::Checked,
                Case::DeviceFault,
                Case::DeviceAllowed,
                Case::HostError,
                Case::Alignment,
            ] {
                run(&decode, store, endian, case);
            }
        }
    }
    println!("24 structured ASIMD byte replays");
}
