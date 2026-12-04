//! Observe the DC ZVA checked lift, guest writes, and architectural faults.
//! An optional directory supplies dczva-qemu-<cpu>.txt observations.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::{
    DcZvaAccess, DcZvaBlock, DcZvaPolicy, DcZvaRegion, MemoryPolicy, State,
};
use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent,
    MemoryEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, DecodeContext, Decoder, EnabledFeatures, FaultClass,
    FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryAccessClass, MemoryEndian, MemoryOrdering,
    NoDecodeState, NoState, OpaqueBitWidth, OpaqueMemoryBehavior, ResourceLimits,
};
use std::collections::BTreeMap;
use std::io::{self, Write};

const BASE: u64 = 0x4041_2000;
const ADDRESS: u64 = BASE + 87;
const ZVA: u32 = 0xd50b_7427; // DC ZVA, X7

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn execute(
    word: u32,
    address: u64,
    policy: DcZvaPolicy,
) -> (ConcreteEnvironment, ReferenceExecution) {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut services = State::default();
    services.dc_zva = Some(policy);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: false,
            enforce_zt_alignment: false,
            address_mask: 0x00ff_ffff_ffff_ffff,
            mops: None,
        })
        .unwrap();
    env.set_register(regmap::gpr(7, 64), bits(address)).unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(BASE - 16), &[0xa5; 544])
        .unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    let execution = emitter.finish_vm(result);
    let descriptor = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque { descriptor, .. } => Some(descriptor),
            _ => None,
        })
        .unwrap_or_else(|| panic!("DC ZVA has no execution event: {:?}", execution.completion));
    assert_eq!(descriptor.identity.name, "aarch64.system.dc.state");
    let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
        panic!("DC ZVA has a specific write footprint");
    };
    let [write] = events.as_slice() else {
        panic!("DC ZVA has one logical footprint");
    };
    assert_eq!(write.address, None);
    assert_eq!(
        write.data_width,
        OpaqueBitWidth::Range {
            min: 32,
            max: 16384
        }
    );
    assert_eq!(write.ordering, MemoryOrdering::Unordered);
    assert_eq!(write.atomicity, Atomicity::NonAtomic);
    assert_eq!(write.class, MemoryAccessClass::NormalData);
    assert_eq!(
        execution.metadata.transaction_model,
        architectura_core::TransactionModel::Progressive
    );
    (env, execution)
}

fn fault_value(execution: &ReferenceExecution, name: &str) -> u64 {
    assert!(
        matches!(
            &execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name
        ),
        "{:?}",
        execution.completion
    );
    execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                ..
            } => Some(value.low_u64()),
            _ => None,
        })
        .unwrap()
}

fn stores(execution: &ReferenceExecution, base: u64, count: u16) {
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert_eq!(
        execution.outcome.state_delta.memory.len(),
        usize::from(count)
    );
    for (index, store) in execution.outcome.state_delta.memory.iter().enumerate() {
        assert_eq!(store.address.low_u64(), base + index as u64);
        assert_eq!((store.value.bits(), store.value.low_u64()), (8, 0));
        assert_eq!(store.request.class, MemoryAccessClass::NormalData);
        assert_eq!(store.request.ordering, MemoryOrdering::Unordered);
        assert_eq!(store.request.atomicity, Atomicity::NonAtomic);
    }
}

fn tag_check(
    _: &mut dyn MemoryEnvironment,
    block: DcZvaBlock,
    index: u16,
) -> Result<(), EnvironmentError> {
    if index == 13 {
        let kind = FaultKind::new("probe.tag_check", FaultTrigger::Page, FaultClass::Fault);
        return Err(EnvironmentError::architectural_fault_with_value(
            kind,
            bits(block.virtual_base + u64::from(index)),
        ));
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for bs in 0..=9 {
        let policy = DcZvaPolicy::from_dczid_bs(bs, DcZvaAccess::Allowed).unwrap();
        let block = policy.block(ADDRESS);
        let (_, execution) = execute(ZVA, ADDRESS, policy);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        stores(&execution, block.virtual_base, block.bytes);
        for region in [0xa500_0000_4041_2000, u64::MAX - 2047] {
            for offset in 0..2048 {
                let plan = policy.block(region + offset);
                writeln!(
                    output,
                    "{bs},{},{},{}",
                    plan.original_address, plan.virtual_base, plan.bytes
                )?;
            }
        }
    }

    let mut policy = DcZvaPolicy::from_dczid_bs(4, DcZvaAccess::Allowed).unwrap();
    let (_, zero_register) = execute(ZVA | 24, ADDRESS, policy); // DC ZVA, XZR
    stores(&zero_register, 0, 64);
    policy.translate = Some(|_| Ok(DcZvaRegion::Device));
    let (_, device) = execute(ZVA, ADDRESS, policy);
    assert_eq!(
        fault_value(&device, "aarch64.dczva.device_alignment"),
        ADDRESS
    );
    stores(&device, 0, 0);

    policy.translate = Some(|block| {
        let kind = FaultKind::new(
            "probe.write_permission",
            FaultTrigger::Page,
            FaultClass::Fault,
        );
        Err(EnvironmentError::architectural_fault_with_value(
            kind,
            bits(block.original_address),
        ))
    });
    let (_, denied) = execute(ZVA, ADDRESS, policy);
    assert_eq!(fault_value(&denied, "probe.write_permission"), ADDRESS);
    stores(&denied, 0, 0);

    policy.translate = None;
    policy.check_tag = Some(tag_check);
    let tagged = ADDRESS | 0xab00_0000_0000_0000;
    let (_, tag_fault) = execute(ZVA, tagged, policy);
    assert_eq!(
        fault_value(&tag_fault, "probe.tag_check"),
        (tagged & !63) + 13
    );
    stores(&tag_fault, BASE + 64, 13);
    assert_eq!(
        tag_fault.visible_state,
        ArchitecturallyVisibleState::Exact(tag_fault.outcome.state_delta.clone())
    );

    if let Some(directory) = std::env::args_os().nth(1) {
        for cpu in [
            "cortex-a53",
            "neoverse-n1",
            "a64fx",
            "cortex-a710",
            "neoverse-n2",
            "max",
        ] {
            let file = std::path::Path::new(&directory).join(format!("dczva-qemu-{cpu}.txt"));
            let data = std::fs::read_to_string(file)?;
            let observed: BTreeMap<_, _> = data
                .lines()
                .map(|line| {
                    let (name, value) = line.split_once('=').unwrap();
                    (name, u64::from_str_radix(value, 16).unwrap())
                })
                .collect();
            let mut selected =
                DcZvaPolicy::from_dczid_bs((observed["dczid"] & 15) as u8, DcZvaAccess::Allowed)
                    .unwrap();
            let (env, success) = execute(ZVA, ADDRESS, selected);
            assert!(matches!(
                success.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            let zeros: Vec<_> = (0..544)
                .filter(|offset| {
                    env.memory_byte(AddrSpace::Data, &bits(BASE - 16 + offset)) == Some(0)
                })
                .collect();
            let first = observed["dczva.first_zero_plus_16"];
            let last = observed["dczva.last_zero_plus_16"];
            assert_eq!(zeros, (first..=last).collect::<Vec<_>>(), "{cpu}");
            assert_eq!(zeros.len() as u64, observed["dczva.zero_count"], "{cpu}");
            selected.access = DcZvaAccess::TrapToEl1;
            let (_, trap) = execute(ZVA, ADDRESS, selected);
            assert_eq!(
                fault_value(&trap, "aarch64.dczva.trap_el1"),
                observed["dczva.el0_esr"],
                "{cpu}"
            );
            stores(&trap, 0, 0);
            eprintln!("{cpu}: matched {} zero bytes and EL0 trap ESR", zeros.len());

            let el2_file =
                std::path::Path::new(&directory).join(format!("dczva-qemu-el2-{cpu}.txt"));
            if el2_file.is_file() {
                let data = std::fs::read_to_string(el2_file)?;
                let value = data
                    .lines()
                    .find_map(|line| line.strip_prefix("dczva.el1_esr="))
                    .expect("EL2 probe syndrome");
                selected.access = DcZvaAccess::TrapToEl2;
                let (_, trap) = execute(ZVA, ADDRESS, selected);
                assert_eq!(
                    fault_value(&trap, "aarch64.dczva.trap_el2"),
                    u64::from_str_radix(value, 16).unwrap(),
                    "{cpu}"
                );
                stores(&trap, 0, 0);
                eprintln!("{cpu}: matched EL1 trap ESR at EL2");
            }
        }
    }
    output.flush()
}
