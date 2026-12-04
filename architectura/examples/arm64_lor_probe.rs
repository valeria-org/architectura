//! Export the checked LOR register route and the physical ordering decisions.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::limited_order::{
    AccessControls, DescriptorPriority, PhysicalAddressSpace, PhysicalLocation, RegionBank,
    Register, RegisterAccess,
};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::aarch64_guest::{LimitedOrderPolicy, State};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution, ReferenceTraceEvent, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView,
    LiftCtx, NoDecodeState, NoState, ResourceLimits,
};
use std::io::{self, Write};

const REGISTERS: [Register; 5] = [
    Register::Lorc,
    Register::Lorsa,
    Register::Lorea,
    Register::Lorn,
    Register::Lorid,
];
const SENTINEL: u64 = 0x8888;
const LOCATIONS: [u64; 16] = [
    0,
    0xffff,
    0x10000,
    0x1ffff,
    0x20000,
    0x2ffff,
    0x30000,
    0x3ffff,
    0x40000,
    0x4ffff,
    0x50000,
    0x5ffff,
    0x60000,
    0x6ffff,
    0x70000,
    0x8000000040000,
];

fn bv(v: u64) -> BitVector {
    BitVector::from_u64(v, 64).unwrap()
}

struct Runner {
    decode: DecodeContext<NoDecodeState>,
}

impl Runner {
    fn execute(&self, env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &self.decode)
            .unwrap()
            .instruction;
        let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
        let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
        let lifted = arm64::lift_checked(
            &mut LiftCtx {
                emitter: &mut emitter,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: arm64::profile_of(A64).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut NoState,
            },
            &insn,
            entry,
        );
        emitter.finish_vm(lifted)
    }

    fn register(
        &self,
        env: &mut ConcreteEnvironment,
        register: Register,
        read: bool,
        rt: u8,
        value: u64,
    ) -> (&'static str, u64, u64) {
        let data = regmap::gpr(if rt == 31 { regmap::XZR } else { u32::from(rt) }, 64);
        if rt != 31 {
            env.set_register(data, bv(value)).unwrap();
        }
        let word = RegisterAccess { register, read, rt }.word();
        let report = self.execute(env, word);
        let completion = report
            .completion
            .unwrap_or_else(|error| panic!("{word:08x}: {error:?}"));
        let (fault, syndrome) = match completion {
            ReferenceCompletion::Control(_) => ("-", 0),
            ReferenceCompletion::ArchitecturalExit(exit) => {
                assert!(report.outcome.state_delta.registers.is_empty());
                let syndrome = report.trace.iter().find_map(|event| match event {
                    ReferenceTraceEvent::FaultWithValue { kind, value } if *kind == exit.kind => {
                        Some(value.low_u64())
                    }
                    _ => None,
                });
                (exit.kind.name, syndrome.unwrap_or(0))
            }
            other => panic!("{word:08x}: {other:?}"),
        };
        assert!(report.outcome.state_delta.memory.is_empty());
        assert!(report.outcome.events.iter().any(|event| matches!(event,
            ExecutionEvent::Opaque { descriptor, arguments, .. }
                if descriptor.identity.name == if read { "aarch64.lor.read" } else { "aarch64.lor.write" }
                && arguments[0].low_u64() == u64::from(word)
                && (read || arguments[1].low_u64() == if rt == 31 { 0 } else { value }))));
        let result = if rt == 31 {
            assert!(report.outcome.state_delta.registers.is_empty());
            0
        } else {
            env.read_register(data).unwrap().low_u64()
        };
        (fault, syndrome, result)
    }

    fn read(&self, env: &mut ConcreteEnvironment, register: Register) -> u64 {
        let (fault, _, value) = self.register(env, register, true, 7, SENTINEL);
        assert_eq!(fault, "-");
        value
    }

    fn write(&self, env: &mut ConcreteEnvironment, register: Register, value: u64) {
        assert_eq!(self.register(env, register, false, 7, value).0, "-");
    }
}

fn guest(id: u64, controls: AccessControls, priority: DescriptorPriority) -> ConcreteEnvironment {
    let mut state = State::default();
    state.limited_order = Some(LimitedOrderPolicy {
        regions: RegionBank::from_lorid(id, 48, priority).unwrap(),
        access: controls,
    });
    ConcreteEnvironment::new().with_arm64_services(state)
}

fn register_rows(runner: &Runner, out: &mut impl Write) -> io::Result<()> {
    use DescriptorPriority::LowestIndex;
    let access = AccessControls {
        implemented: true,
        current_el: 1,
        ..AccessControls::default()
    };
    for (descriptors, regions, realm) in [
        (0, 0, false),
        (3, 3, false),
        (4, 4, false),
        (4, 4, true),
        (0, 4, false),
        (4, 0, false),
        (1, 3, false),
        (5, 3, false),
    ] {
        let id = (u64::from(realm) << 63) | (descriptors << 16) | regions;
        let mut env = guest(id, access, LowestIndex);
        write!(
            out,
            "native,{descriptors},{regions},{},{}",
            u8::from(realm),
            runner.read(&mut env, Register::Lorid)
        )?;
        for register in REGISTERS[..4].iter().copied() {
            write!(out, ",{}", runner.read(&mut env, register))?;
        }
        for (reg, value) in [
            (Register::Lorc, 1),
            (Register::Lorsa, 0x0000300040010003),
            (Register::Lorea, 0x000030004003ffff),
            (Register::Lorn, 3),
        ] {
            runner.write(&mut env, reg, value);
        }
        for register in REGISTERS[..4].iter().copied() {
            write!(out, ",{}", runner.read(&mut env, register))?;
        }
        runner.write(&mut env, Register::Lorc, descriptors << 2 | 1);
        for register in REGISTERS[..4].iter().copied() {
            write!(out, ",{}", runner.read(&mut env, register))?;
        }
        writeln!(out)?;
    }
    for el in 0..=3 {
        for flags in 0..=255u16 {
            let controls = AccessControls {
                implemented: flags & 1 != 0,
                current_el: el,
                scr_el3: Some(u64::from(flags & 2 != 0) | (u64::from(flags & 4 != 0) << 14)),
                el2_enabled: flags & 8 != 0,
                hcr_tlor: flags & 16 != 0,
                fgt_enabled: flags & 32 != 0,
                hfgrtr_el2: 1 << 23 | 1 << 21,
                hfgwtr_el2: 1 << 19 | 1 << 20,
                el3_sdd_undef_priority: flags & 64 != 0,
                el3_sdd_undef: flags & 128 != 0,
            };
            for register in REGISTERS {
                for read in [true, false] {
                    let mut env = guest(0, controls, LowestIndex);
                    let rt = if read {
                        if register == Register::Lorid {
                            10
                        } else {
                            7
                        }
                    } else {
                        31
                    };
                    let (fault, syndrome, value) =
                        runner.register(&mut env, register, read, rt, SENTINEL);
                    writeln!(
                        out,
                        "gate,{el},{flags},{},{},{rt},{fault},{syndrome},{value}",
                        register as u8,
                        u8::from(read)
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn scope_rows(runner: &Runner, out: &mut impl Write) -> io::Result<()> {
    let access = AccessControls {
        implemented: true,
        current_el: 1,
        ..AccessControls::default()
    };
    for (priority_id, priority) in [
        DescriptorPriority::LowestIndex,
        DescriptorPriority::HighestIndex,
    ]
    .into_iter()
    .enumerate()
    {
        for realm in [false, true] {
            for enabled in [false, true] {
                let id = 0x00050003 | (u64::from(realm) << 63);
                let mut env = guest(id, access, priority);
                for (i, (start, end, number)) in [
                    (0x10003, 0x20000, 2), // Valid and Realm-enabled if implemented.
                    (0x20001, 0x30000, 1), // Overlaps descriptor 0 in Non-secure space.
                    (0x40003, 0x40000, 2), // Another descriptor with the same region number.
                    (0x50000, 0x50000, 1), // Invalid descriptor.
                    (0x60001, 0x60000, 3), // Region number out of range.
                ]
                .into_iter()
                .enumerate()
                {
                    runner.write(&mut env, Register::Lorc, (i as u64) << 2);
                    runner.write(&mut env, Register::Lorsa, start);
                    runner.write(&mut env, Register::Lorea, end);
                    runner.write(&mut env, Register::Lorn, number);
                }
                runner.write(&mut env, Register::Lorc, u64::from(enabled));
                env.set_register(regmap::gpr(0, 64), bv(0x1122)).unwrap();
                env.set_register(regmap::gpr(1, 64), bv(0x8000)).unwrap();
                env.initialize_memory_bytes(AddrSpace::Data, &bv(0x8000), &[0; 8])
                    .unwrap();
                let mut orders = Vec::new();
                for word in [0xc8df7c20, 0xc89f7c20, 0xc8dffc20, 0xc89ffc20] {
                    let report = runner.execute(&mut env, word);
                    assert!(matches!(
                        report.completion,
                        Ok(ReferenceCompletion::Control(_))
                    ));
                    let order = report
                        .outcome
                        .events
                        .iter()
                        .find_map(|event| match event {
                            ExecutionEvent::MemoryLoad { request, .. }
                            | ExecutionEvent::MemoryStoreProgress { request, .. } => {
                                Some(request.ordering)
                            }
                            _ => None,
                        })
                        .unwrap();
                    orders.push(order);
                }
                let table = env.arm64_limited_order_regions().unwrap();
                for (cache, cached_enable) in
                    [None, Some(false), Some(true)].into_iter().enumerate()
                {
                    for (space_id, space) in [
                        PhysicalAddressSpace::NonSecure,
                        PhysicalAddressSpace::Realm,
                        PhysicalAddressSpace::Secure,
                        PhysicalAddressSpace::Root,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        for address in LOCATIONS {
                            let location = PhysicalLocation { address, space };
                            let matched = table.region(location, cached_enable);
                            for (i, &order) in orders.iter().enumerate() {
                                let resolved =
                                    table.resolve_ordering(order, location, cached_enable);
                                let retained = [None, Some(0), Some(1), Some(2)]
                                    .map(|other| u8::from(resolved.retains(other)));
                                writeln!(out, "scope,{priority_id},{},{},{cache},{space_id},{address},{i},{},{},{:?},{:?},{}{}{}{}",
                                    u8::from(realm), u8::from(enabled), matched.map_or(256, u16::from),
                                    resolved.region.map_or(256, u16::from), order, resolved.ordering,
                                    retained[0], retained[1], retained[2], retained[3])?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let runner = Runner { decode };
    let mut out = io::BufWriter::new(io::stdout().lock());
    register_rows(&runner, &mut out)?;
    scope_rows(&runner, &mut out)?;
    out.flush()
}
