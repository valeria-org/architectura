//! Independent checks for narrow unscaled transfers, register extension,
//! signed addresses, exact store footprints, and fault-before-write behavior.

use std::num::NonZeroUsize;

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, FaultInjectingEnvironment, NthMemoryFault,
    ReferenceCompletion, ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    AddrSpace, BinaryMode, FaultClass, FaultKind, FaultTrigger, FlowClass, InsnView, MemoryView,
    NoState, OperandView, RegisterDesc,
};

struct MemoryInsn {
    register: RegisterDesc,
    memory: MemoryView,
}

impl InsnView for MemoryInsn {
    fn operand_count(&self) -> usize {
        2
    }
    fn operand(&self, index: usize) -> OperandView {
        match index {
            0 => OperandView::Register(self.register),
            1 => OperandView::Memory(self.memory),
            _ => panic!("two operands"),
        }
    }
    fn operand_width(&self) -> u16 {
        self.register.bits
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }
    fn byte_len(&self) -> usize {
        4
    }
    fn address(&self) -> u64 {
        0x1000
    }
    fn next_address(&self) -> u64 {
        0x1004
    }
}

fn reg(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, bits)
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn run<E: architectura::reference::ReferenceEnvironment>(
    environment: &mut E,
    mnemonic: &str,
    insn: &MemoryInsn,
) -> architectura::reference::ReferenceExecution {
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap();
    let mut state = NoState;
    execute_sem_program(
        environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: programs::program_for(mnemonic).unwrap(),
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry,
        },
    )
}

fn setup(transfer: u16, register_bits: u16, offset: i64) -> (ConcreteEnvironment, MemoryInsn) {
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(reg(0, 64), bits(u64::MAX))
        .unwrap();
    environment
        .set_register(
            reg(0, 32),
            BitVector::from_u64(u64::from(u32::MAX), 32).unwrap(),
        )
        .unwrap();
    environment.set_register(reg(1, 64), bits(0x4000)).unwrap();
    let mut memory = MemoryView::base(reg(1, 64), transfer);
    memory.displacement = offset;
    (
        environment,
        MemoryInsn {
            register: reg(0, register_bits),
            memory,
        },
    )
}

#[test]
fn unscaled_loads_extend_at_the_register_width_then_zero_extend_w_writes() {
    for (mnemonic, transfer, signed, register_widths) in [
        ("LDURB", 8_u16, false, &[32_u16][..]),
        ("LDURH", 16, false, &[32][..]),
        ("LDURSB", 8, true, &[32, 64][..]),
        ("LDURSH", 16, true, &[32, 64][..]),
        ("LDURSW", 32, true, &[64][..]),
    ] {
        let mask = (1_u64 << transfer) - 1;
        for &register_bits in register_widths {
            for value in [0, 1, (1 << (transfer - 1)) - 1, 1 << (transfer - 1), mask] {
                for offset in [-256_i64, -1, 0, 255] {
                    let (mut environment, insn) = setup(transfer, register_bits, offset);
                    let address = (0x4000_i64 + offset) as u64;
                    environment
                        .initialize_memory_bytes(
                            AddrSpace::Data,
                            &bits(address),
                            &value.to_le_bytes()[..usize::from(transfer / 8)],
                        )
                        .unwrap();
                    let execution = run(&mut environment, mnemonic, &insn);
                    assert!(
                        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                        "{mnemonic}: {:?}",
                        execution.completion
                    );
                    let extended = if signed {
                        (((value << (64 - transfer)) as i64) >> (64 - transfer)) as u64
                    } else {
                        value
                    };
                    let expected = if register_bits == 32 {
                        extended & u64::from(u32::MAX)
                    } else {
                        extended
                    };
                    assert_eq!(
                        environment.register(reg(0, 64)),
                        Some(&bits(expected)),
                        "{mnemonic}/{register_bits} value={value:x} offset={offset}"
                    );
                    assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
                    assert_eq!(execution.outcome.stats.memory_reads, 1);
                }
            }
        }
    }
}

#[test]
fn unscaled_stores_truncate_and_leave_adjacent_bytes_untouched() {
    for (mnemonic, transfer) in [("STURB", 8_u16), ("STURH", 16)] {
        for offset in [-256_i64, -1, 0, 255] {
            let (mut environment, insn) = setup(transfer, 32, offset);
            environment
                .set_register(reg(0, 32), BitVector::from_u64(0x1234_cdef, 32).unwrap())
                .unwrap();
            let address = (0x4000_i64 + offset) as u64;
            environment
                .initialize_memory_bytes(AddrSpace::Data, &bits(address - 1), &[0x55; 4])
                .unwrap();
            let execution = run(&mut environment, mnemonic, &insn);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{mnemonic}: {:?}",
                execution.completion
            );
            assert_eq!(
                environment.memory_byte(AddrSpace::Data, &bits(address - 1)),
                Some(0x55)
            );
            assert_eq!(
                environment.memory_byte(AddrSpace::Data, &bits(address)),
                Some(0xef)
            );
            assert_eq!(
                environment.memory_byte(AddrSpace::Data, &bits(address + 1)),
                Some(if transfer == 16 { 0xcd } else { 0x55 })
            );
            assert_eq!(
                environment.memory_byte(AddrSpace::Data, &bits(address + 2)),
                Some(0x55)
            );
            assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
            assert_eq!(execution.outcome.stats.memory_writes, 1);
        }
    }
}

#[test]
fn unscaled_transfer_faults_commit_no_register_or_memory_write() {
    let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
    for (mnemonic, transfer, load) in [
        ("LDURB", 8, true),
        ("LDURH", 16, true),
        ("LDURSB", 8, true),
        ("LDURSH", 16, true),
        ("LDURSW", 32, true),
        ("STURB", 8, false),
        ("STURH", 16, false),
    ] {
        let (mut inner, insn) = setup(transfer, if mnemonic == "LDURSW" { 64 } else { 32 }, -1);
        inner
            .initialize_memory_bytes(AddrSpace::Data, &bits(0x3fff), &[0xaa; 4])
            .unwrap();
        let selected = NonZeroUsize::new(1).unwrap();
        let mut environment = FaultInjectingEnvironment::new(
            inner,
            if load {
                NthMemoryFault::loads(selected, fault)
            } else {
                NthMemoryFault::stores(selected, fault)
            },
        );
        let execution = run(&mut environment, mnemonic, &insn);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault)
        );
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert_eq!(
            environment.inner().register(reg(0, 64)),
            Some(&bits(u64::MAX))
        );
        for offset in 0..4 {
            assert_eq!(
                environment
                    .inner()
                    .memory_byte(AddrSpace::Data, &bits(0x3fff + offset)),
                Some(0xaa)
            );
        }
        assert!(environment.injected());
    }
}

#[test]
fn ordered_transfers_extend_truncate_and_retain_atomic_access_contracts() {
    use architectura::reference::ExecutionEvent;
    use architectura_core::{Atomicity, MemoryOrdering, MemoryVolatility};
    for (load_name, store_name, transfer) in [
        ("LDARB", "STLRB", 8),
        ("LDARH", "STLRH", 16),
        ("LDAR", "STLR", 32),
        ("LDAR", "STLR", 64),
    ] {
        let register_bits = if transfer == 64 { 64 } else { 32 };
        let (inner, mut insn) = setup(transfer, register_bits, 0);
        let mut environment = inner.with_sequential_atomic_accesses();
        let value = 0xfedc_ba98_7654_80ff_u64;
        environment
            .initialize_memory_bytes(
                AddrSpace::Data,
                &bits(0x4000),
                &value.to_le_bytes()[..usize::from(transfer / 8)],
            )
            .unwrap();
        for zero_destination in [false, true] {
            insn.register = reg(
                if zero_destination { regmap::XZR } else { 0 },
                register_bits,
            );
            let execution = run(&mut environment, load_name, &insn);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{load_name}: {:?}",
                execution.completion
            );
            if !zero_destination {
                let expected = if transfer == 64 {
                    value
                } else {
                    value & ((1_u64 << transfer) - 1)
                };
                assert_eq!(environment.register(reg(0, 64)), Some(&bits(expected)));
            } else {
                assert!(execution.outcome.state_delta.registers.is_empty());
            }
            let request = execution
                .outcome
                .events
                .iter()
                .find_map(|event| match event {
                    ExecutionEvent::MemoryLoad { request, .. } => Some(request),
                    _ => None,
                })
                .unwrap();
            assert_eq!(request.data_width_bits, transfer);
            assert_eq!(
                request.ordering,
                if zero_destination {
                    MemoryOrdering::Relaxed
                } else {
                    MemoryOrdering::Acquire
                }
            );
            assert_eq!(request.volatility, MemoryVolatility::NonVolatile);
            assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
            assert_eq!(execution.outcome.stats.memory_reads, 1);
        }
        insn.register = reg(0, register_bits);
        environment.set_register(reg(0, 64), bits(value)).unwrap();
        environment
            .set_register(
                reg(0, 32),
                BitVector::from_u64(value & u64::from(u32::MAX), 32).unwrap(),
            )
            .unwrap();
        environment
            .initialize_memory_bytes(AddrSpace::Data, &bits(0x3fff), &[0x55; 10])
            .unwrap();
        let execution = run(&mut environment, store_name, &insn);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{store_name}: {:?}",
            execution.completion
        );
        let request = &execution.outcome.state_delta.memory[0].request;
        assert_eq!(request.data_width_bits, transfer);
        assert_eq!(request.ordering, MemoryOrdering::Release);
        assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
        for (i, &expected) in value.to_le_bytes()[..usize::from(transfer / 8)]
            .iter()
            .enumerate()
        {
            assert_eq!(
                environment.memory_byte(AddrSpace::Data, &bits(0x4000 + i as u64)),
                Some(expected)
            );
        }
        assert_eq!(
            environment.memory_byte(AddrSpace::Data, &bits(0x3fff)),
            Some(0x55)
        );
        assert_eq!(
            environment.memory_byte(AddrSpace::Data, &bits(0x4000 + u64::from(transfer / 8))),
            Some(0x55)
        );
        assert_eq!(execution.outcome.stats.memory_writes, 1);
        assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
    }
}

#[test]
fn ordered_memory_faults_precede_destination_and_pre_index_commit() {
    let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
    for (mnemonic, transfer, load) in [
        ("LDARB", 8, true),
        ("LDARH", 16, true),
        ("LDAR", 32, true),
        ("LDAR", 64, true),
        ("STLRB", 8, false),
        ("STLRH", 16, false),
        ("STLR", 32, false),
        ("STLR", 64, false),
    ] {
        for zero in [false, true] {
            let (inner, mut insn) = setup(transfer, if transfer == 64 { 64 } else { 32 }, 0);
            if zero {
                insn.register = reg(regmap::XZR, insn.register.bits);
            }
            if mnemonic == "STLR" {
                insn.memory.writeback = architectura_core::Writeback::Pre;
                insn.memory.displacement = -i64::from(transfer / 8);
            }
            let mut inner = inner.with_sequential_atomic_accesses();
            inner
                .initialize_memory_bytes(AddrSpace::Data, &bits(0x3ff8), &[0xaa; 16])
                .unwrap();
            let mut environment = FaultInjectingEnvironment::new(
                inner,
                if load {
                    NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), fault)
                } else {
                    NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault)
                },
            );
            let execution = run(&mut environment, mnemonic, &insn);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault)
            );
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert!(execution.outcome.state_delta.memory.is_empty());
            assert_eq!(
                environment.inner().register(reg(1, 64)),
                Some(&bits(0x4000))
            );
        }
    }
}

#[test]
fn rcpc_integer_values_offsets_sign_extension_and_zero_destinations() {
    use architectura::reference::ExecutionEvent;
    use architectura_core::MemoryOrdering;
    for (name, transfer, signed, widths) in [
        ("LDAPRB", 8_u16, false, &[32_u16][..]),
        ("LDAPRH", 16, false, &[32][..]),
        ("LDAPR", 32, false, &[32][..]),
        ("LDAPR", 64, false, &[64][..]),
        ("LDAPURB", 8, false, &[32][..]),
        ("LDAPURH", 16, false, &[32][..]),
        ("LDAPUR", 32, false, &[32][..]),
        ("LDAPUR", 64, false, &[64][..]),
        ("LDAPURSB", 8, true, &[32, 64][..]),
        ("LDAPURSH", 16, true, &[32, 64][..]),
        ("LDAPURSW", 32, true, &[64][..]),
    ] {
        let mask = u64::MAX >> (64 - transfer);
        for &register_bits in widths {
            for value in [
                0,
                1,
                (1_u64 << (transfer - 1)) - 1,
                1_u64 << (transfer - 1),
                mask,
            ] {
                for offset in if name.starts_with("LDAPUR") {
                    &[-256_i64, -1, 0, 255][..]
                } else {
                    &[0][..]
                } {
                    for zero in [false, true] {
                        let (inner, mut insn) = setup(transfer, register_bits, *offset);
                        let mut environment = inner.with_sequential_atomic_accesses();
                        if zero {
                            insn.register = reg(regmap::XZR, register_bits);
                        }
                        environment
                            .initialize_memory_bytes(
                                AddrSpace::Data,
                                &bits((0x4000_i64 + offset) as u64),
                                &value.to_le_bytes()[..usize::from(transfer / 8)],
                            )
                            .unwrap();
                        let execution = run(&mut environment, name, &insn);
                        assert!(
                            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                            "{name}: {:?}",
                            execution.completion
                        );
                        let extended = if signed {
                            (((value << (64 - transfer)) as i64) >> (64 - transfer)) as u64
                        } else {
                            value
                        };
                        if zero {
                            assert!(execution.outcome.state_delta.registers.is_empty());
                        } else {
                            assert_eq!(
                                environment.register(reg(0, 64)),
                                Some(&bits(if register_bits == 32 {
                                    extended & u64::from(u32::MAX)
                                } else {
                                    extended
                                }))
                            );
                        }
                        assert_eq!(execution.outcome.stats.memory_reads, 1);
                        assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
                        let request = execution
                            .outcome
                            .events
                            .iter()
                            .find_map(|event| match event {
                                ExecutionEvent::MemoryLoad { request, .. } => Some(request),
                                _ => None,
                            })
                            .unwrap();
                        assert_eq!(request.data_width_bits, transfer);
                        assert_eq!(
                            request.ordering,
                            if zero {
                                MemoryOrdering::Relaxed
                            } else {
                                MemoryOrdering::AcquirePerLocation
                            }
                        );
                    }
                }
            }
        }
    }
    for (name, transfer) in [("STLURB", 8), ("STLURH", 16), ("STLUR", 32), ("STLUR", 64)] {
        for offset in [-256_i64, -1, 0, 255] {
            for zero in [false, true] {
                let (inner, mut insn) =
                    setup(transfer, if transfer == 64 { 64 } else { 32 }, offset);
                let mut environment = inner.with_sequential_atomic_accesses();
                if zero {
                    insn.register = reg(regmap::XZR, insn.register.bits);
                }
                let address = (0x4000_i64 + offset) as u64;
                environment
                    .initialize_memory_bytes(AddrSpace::Data, &bits(address - 1), &[0x55; 10])
                    .unwrap();
                let execution = run(&mut environment, name, &insn);
                assert!(
                    matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                    "{name}: {:?}",
                    execution.completion
                );
                let expected = if zero { 0 } else { 0xff };
                for i in 0..u64::from(transfer / 8) {
                    assert_eq!(
                        environment.memory_byte(AddrSpace::Data, &bits(address + i)),
                        Some(expected)
                    );
                }
                assert_eq!(
                    environment.memory_byte(AddrSpace::Data, &bits(address - 1)),
                    Some(0x55)
                );
                assert_eq!(
                    environment
                        .memory_byte(AddrSpace::Data, &bits(address + u64::from(transfer / 8))),
                    Some(0x55)
                );
                assert_eq!(execution.outcome.state_delta.memory.len(), 1);
                assert_eq!(
                    execution.outcome.state_delta.memory[0].request.ordering,
                    MemoryOrdering::Release
                );
                assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
            }
        }
    }
}

#[test]
fn rcpc_post_index_updates_only_after_load_and_suppresses_overlap() {
    for transfer in [32, 64] {
        for destination in [0, 1, regmap::XZR] {
            let (inner, mut insn) = setup(transfer, transfer, i64::from(transfer / 8));
            let mut inner = inner.with_sequential_atomic_accesses();
            insn.register = reg(destination, transfer);
            insn.memory.writeback = architectura_core::Writeback::Post;
            let value = 0x8172_6354_4536_2718_u64;
            inner
                .initialize_memory_bytes(
                    AddrSpace::Data,
                    &bits(0x4000),
                    &value.to_le_bytes()[..usize::from(transfer / 8)],
                )
                .unwrap();
            let expected = value & (u64::MAX >> (64 - transfer));
            for selected in [false, true] {
                let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
                let mut environment = FaultInjectingEnvironment::new(
                    inner.clone(),
                    NthMemoryFault::loads(
                        NonZeroUsize::new(if selected { 1 } else { 2 }).unwrap(),
                        fault,
                    ),
                );
                let execution = run(&mut environment, "LDAPR", &insn);
                if selected {
                    assert!(
                        matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault)
                    );
                    assert!(execution.outcome.state_delta.registers.is_empty());
                    assert_eq!(
                        environment.inner().register(reg(1, 64)),
                        Some(&bits(0x4000))
                    );
                } else {
                    assert!(matches!(
                        execution.completion,
                        Ok(ReferenceCompletion::Control(_))
                    ));
                    assert_eq!(
                        environment.inner().register(reg(1, 64)),
                        Some(&bits(if destination == 1 {
                            expected
                        } else {
                            0x4000 + u64::from(transfer / 8)
                        }))
                    );
                    if destination == 0 {
                        assert_eq!(
                            environment.inner().register(reg(0, 64)),
                            Some(&bits(expected))
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rcpc_fp_transfers_clear_parents_and_keep_two_atomic_q_halves() {
    use architectura::reference::ExecutionEvent;
    use architectura_core::{Atomicity, MemoryOrdering};
    let value = 0xfedc_ba98_7654_3210_0123_4567_89ab_cdef_u128;
    for transfer in [8, 16, 32, 64, 128] {
        for number in [0, 31] {
            for offset in [-256_i64, -1, 0, 255] {
                for load in [false, true] {
                    let (inner, mut insn) = setup(transfer, transfer, offset);
                    let mut environment = inner.with_sequential_atomic_accesses();
                    let id = regmap::VEC_BASE + number;
                    insn.register = reg(id, transfer);
                    let initial = if load { u128::MAX } else { value };
                    for width in [8, 16, 32, 64, 128] {
                        environment
                            .set_register(
                                reg(id, width),
                                BitVector::from_u128(initial, 128)
                                    .unwrap()
                                    .truncate(width)
                                    .unwrap(),
                            )
                            .unwrap();
                    }
                    let address = (0x4000_i64 + offset) as u64;
                    let count = usize::from(transfer / 8);
                    environment
                        .initialize_memory_bytes(AddrSpace::Data, &bits(address - 1), &[0x55; 18])
                        .unwrap();
                    if load {
                        environment
                            .initialize_memory_bytes(
                                AddrSpace::Data,
                                &bits(address),
                                &value.to_le_bytes()[..count],
                            )
                            .unwrap();
                    }
                    let execution = run(
                        &mut environment,
                        if load { "LDAPUR" } else { "STLUR" },
                        &insn,
                    );
                    assert!(
                        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                        "{transfer}: {:?}",
                        execution.completion
                    );
                    let mask = u128::MAX >> (128 - transfer);
                    assert_eq!(
                        environment.register(reg(id, 128)),
                        Some(
                            &BitVector::from_u128(if load { value & mask } else { value }, 128)
                                .unwrap()
                        )
                    );
                    for (i, expected) in value.to_le_bytes()[..count].iter().enumerate() {
                        assert_eq!(
                            environment.memory_byte(AddrSpace::Data, &bits(address + i as u64)),
                            Some(*expected)
                        );
                    }
                    assert_eq!(
                        environment.memory_byte(AddrSpace::Data, &bits(address - 1)),
                        Some(0x55)
                    );
                    assert_eq!(
                        environment.memory_byte(AddrSpace::Data, &bits(address + count as u64)),
                        Some(0x55)
                    );
                    let requests = execution
                        .outcome
                        .events
                        .iter()
                        .filter_map(|event| match event {
                            ExecutionEvent::MemoryLoad { request, .. } if load => Some(request),
                            ExecutionEvent::MemoryStore(delta) if !load => Some(&delta.request),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(requests.len(), if transfer == 128 { 2 } else { 1 });
                    for request in requests {
                        assert_eq!(request.data_width_bits, transfer.min(64));
                        assert_eq!(
                            request.ordering,
                            if load {
                                MemoryOrdering::AcquirePerLocation
                            } else {
                                MemoryOrdering::Release
                            }
                        );
                        assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
                    }
                    assert_eq!(environment.register(reg(1, 64)), Some(&bits(0x4000)));
                }
            }
        }
    }
}

#[test]
fn rcpc_q_second_half_fault_has_no_load_commit_and_retains_store_subset() {
    for load in [false, true] {
        for selected in [1, 2] {
            let (inner, mut insn) = setup(128, 128, 0);
            let mut inner = inner.with_sequential_atomic_accesses();
            insn.register = reg(regmap::VEC_BASE, 128);
            inner
                .set_register(insn.register, BitVector::from_u128(u128::MAX, 128).unwrap())
                .unwrap();
            inner
                .initialize_memory_bytes(AddrSpace::Data, &bits(0x4000), &[0x81; 16])
                .unwrap();
            let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
            let mut environment = FaultInjectingEnvironment::new(
                inner,
                if load {
                    NthMemoryFault::loads(NonZeroUsize::new(selected).unwrap(), fault)
                } else {
                    NthMemoryFault::stores(NonZeroUsize::new(selected).unwrap(), fault)
                },
            );
            let execution = run(
                &mut environment,
                if load { "LDAPUR" } else { "STLUR" },
                &insn,
            );
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault)
            );
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert_eq!(
                execution.outcome.state_delta.memory.len(),
                if load { 0 } else { selected - 1 }
            );
            assert_eq!(
                environment.inner().register(insn.register),
                Some(&BitVector::from_u128(u128::MAX, 128).unwrap())
            );
            assert_eq!(
                environment.inner().register(reg(1, 64)),
                Some(&bits(0x4000))
            );
            if !load && selected == 2 {
                assert!(matches!(
                    execution.visible_state,
                    architectura::reference::ArchitecturallyVisibleState::PermittedMemorySubset { .. }
                ));
            }
            assert!(environment.injected());
        }
    }
}
