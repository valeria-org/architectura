//! Independent byte-array oracle for NEON structure replication and writeback.

use std::num::NonZeroUsize;

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, ArchitecturallyVisibleState, BitVector, ConcreteEnvironment,
    FaultInjectingEnvironment, NthMemoryFault, ReferenceCompletion, ReferenceEmitterConfig,
    ReferenceEnvironment, ReferenceExecution, ReferenceProgramInput, ReferenceVisibilityBoundary,
};
use architectura_core::{
    AddrSpace, BinaryMode, FaultClass, FaultKind, FaultTrigger, FlowClass, InsnView, MemoryView,
    NoState, OperandView, RegisterDesc, Writeback,
};

struct ReplicateInsn {
    registers: Vec<RegisterDesc>,
    memory: MemoryView,
    element_bits: u16,
    lanes: u16,
}

impl InsnView for ReplicateInsn {
    fn operand_count(&self) -> usize {
        2
    }
    fn operand(&self, index: usize) -> OperandView {
        match index {
            0 => OperandView::MultiReg(self.registers.iter().copied().collect()),
            1 => OperandView::Memory(self.memory),
            _ => panic!("two operands"),
        }
    }
    fn operand_width(&self) -> u16 {
        128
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
    fn vector_shape(&self) -> Option<(u16, u16)> {
        Some((self.element_bits, self.lanes))
    }
}

fn gpr(number: u32) -> RegisterDesc {
    RegisterDesc::physical(number, regmap::ARCH, 64)
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn setup(
    count: usize,
    element_bits: u16,
    vector_bits: u16,
    start: u32,
    update: u8,
) -> (ConcreteEnvironment, ReplicateInsn, Vec<u8>) {
    let registers = (0..count)
        .map(|offset| {
            RegisterDesc::physical(
                regmap::VEC_BASE + ((start + offset as u32) % 32),
                regmap::ARCH,
                128,
            )
        })
        .collect::<Vec<_>>();
    let mut environment = ConcreteEnvironment::new();
    for &register in &registers {
        environment
            .set_register(register, BitVector::from_u128(u128::MAX, 128).unwrap())
            .unwrap();
    }
    environment.set_register(gpr(5), bits(0x4000)).unwrap();
    environment.set_register(gpr(6), bits(37)).unwrap();
    let footprint = count * usize::from(element_bits / 8);
    let bytes = (0..footprint)
        .map(|i| (i as u8).wrapping_mul(43).wrapping_add(0x81))
        .collect::<Vec<_>>();
    // Only the architectural footprint is mapped: accidental vector-sized
    // accesses would fault rather than pass against extra padding.
    environment
        .initialize_memory_bytes(AddrSpace::Data, &bits(0x4000), &bytes)
        .unwrap();
    let mut memory = MemoryView::base(gpr(5), element_bits);
    match update {
        0 => {}
        1 => {
            memory.writeback = Writeback::Post;
            memory.displacement = footprint as i64;
        }
        2 => memory.writeback = Writeback::PostRegister(gpr(6)),
        3 => memory.writeback = Writeback::PostRegister(gpr(5)),
        _ => unreachable!(),
    }
    (
        environment,
        ReplicateInsn {
            registers,
            memory,
            element_bits,
            lanes: vector_bits / element_bits,
        },
        bytes,
    )
}

fn run<E: ReferenceEnvironment>(
    environment: &mut E,
    mnemonic: &str,
    insn: &ReplicateInsn,
) -> ReferenceExecution {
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

#[test]
fn each_element_broadcasts_to_its_register_with_exact_footprint_and_writeback() {
    for (mnemonic, count) in [("LD1R", 1), ("LD2R", 2), ("LD3R", 3), ("LD4R", 4)] {
        for element_bits in [8, 16, 32, 64] {
            for vector_bits in [64, 128] {
                for start in [0, 30, 31] {
                    for update in 0..4 {
                        let (mut environment, insn, bytes) =
                            setup(count, element_bits, vector_bits, start, update);
                        let execution = run(&mut environment, mnemonic, &insn);
                        assert!(
                            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                            "{mnemonic}: {:?}",
                            execution.completion
                        );
                        let element_bytes = usize::from(element_bits / 8);
                        for (offset, &register) in insn.registers.iter().enumerate() {
                            let element =
                                &bytes[offset * element_bytes..(offset + 1) * element_bytes];
                            let mut expected = [0_u8; 16];
                            for lane in 0..usize::from(insn.lanes) {
                                expected[lane * element_bytes..(lane + 1) * element_bytes]
                                    .copy_from_slice(element);
                            }
                            assert_eq!(
                                environment.register(register),
                                Some(
                                    &BitVector::from_u128(u128::from_le_bytes(expected), 128)
                                        .unwrap()
                                ),
                                "{mnemonic}/{element_bits}/{vector_bits}, V{}",
                                register.id.cid - regmap::VEC_BASE
                            );
                        }
                        let increment = match update {
                            0 => 0,
                            1 => bytes.len() as u64,
                            2 => 37,
                            3 => 0x4000,
                            _ => unreachable!(),
                        };
                        assert_eq!(
                            environment.register(gpr(5)),
                            Some(&bits(0x4000 + increment))
                        );
                        assert_eq!(execution.outcome.stats.memory_reads, count);
                        assert_eq!(execution.outcome.stats.memory_writes, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn any_element_fault_retains_restartable_rollback_contract_without_writeback() {
    let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
    for (mnemonic, count) in [("LD2R", 2), ("LD3R", 3), ("LD4R", 4)] {
        for element_bits in [8, 16, 32, 64] {
            for vector_bits in [64, 128] {
                for update in 1..4 {
                    for selected in 1..=count {
                        let (inner, insn, _) = setup(count, element_bits, vector_bits, 31, update);
                        let mut environment = FaultInjectingEnvironment::new(
                            inner,
                            NthMemoryFault::loads(NonZeroUsize::new(selected).unwrap(), fault),
                        );
                        let execution = run(&mut environment, mnemonic, &insn);
                        assert!(
                            matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault)
                        );
                        // The reference emitter records raw effects and reports
                        // rollback obligations; consumers apply that contract.
                        let visible = match &execution.visible_state {
                            ArchitecturallyVisibleState::Exact(state) => state,
                            ArchitecturallyVisibleState::Unsupported {
                                boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                                known_visible_prefix,
                            } => known_visible_prefix,
                            other => panic!("unexpected fault visibility: {other:?}"),
                        };
                        assert!(visible.registers.is_empty());
                        assert!(visible.memory.is_empty());
                        assert_eq!(execution.outcome.state_delta.registers.len(), selected - 1);
                        assert_eq!(environment.inner().register(gpr(5)), Some(&bits(0x4000)));
                        for &register in &insn.registers[selected - 1..] {
                            assert_eq!(
                                environment.inner().register(register),
                                Some(&BitVector::from_u128(u128::MAX, 128).unwrap())
                            );
                        }
                        assert!(environment.injected());
                    }
                }
            }
        }
    }
}
