//! FEAT_LOR value and fault oracles use an explicit no-LORegions adapter.
//! Concurrent observation/region selection remain guest adapter responsibilities.
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryAccessKind, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitterConfig,
    ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, FaultClass, FaultKind, FaultTrigger,
    FlowClass, InsnView, MemoryAccessRequest, MemoryPrivilegePolicy, MemoryView, NoState,
    OperandView, RegisterDesc, RegisterWritePolicy,
};

struct Insn {
    register: RegisterDesc,
    memory: MemoryView,
}
impl InsnView for Insn {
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
fn reg(n: u32, width: u16) -> RegisterDesc {
    regmap::gpr(n, width)
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}
struct NoRegionEnvironment {
    concrete: ConcreteEnvironment,
    fault: bool,
    requests: Vec<MemoryAccessRequest>,
}
impl NoRegionEnvironment {
    fn checked(
        &mut self,
        request: &MemoryAccessRequest,
        access: MemoryAccessKind,
    ) -> Result<MemoryAccessRequest, EnvironmentError> {
        assert_eq!(request.privilege, MemoryPrivilegePolicy::Current);
        assert!(request.ordering.is_limited_region());
        assert_eq!(
            request.atomicity,
            architectura_core::Atomicity::GuestDefined {
                policy: architectura::arm64::pair_memory::GPR_ORDERED,
                group: None,
            }
        );
        self.requests.push(request.clone());
        if self.fault {
            return Err(EnvironmentError::architectural_memory_fault(
                FaultKind::new("aarch64.lor.access", FaultTrigger::Page, FaultClass::Fault),
                access,
                1,
            ));
        }
        // Explicit configuration: no LORegions, single memory observer.
        // Resolve the descriptor only in this adapter, preserving the original
        // request above. This is a sequential value oracle, not a region model.
        let mut resolved = request.clone();
        resolved.ordering = match request.ordering {
            architectura_core::MemoryOrdering::AcquireLimitedRegion => {
                architectura_core::MemoryOrdering::Acquire
            }
            architectura_core::MemoryOrdering::ReleaseLimitedRegion => {
                architectura_core::MemoryOrdering::Release
            }
            architectura_core::MemoryOrdering::RelaxedLimitedRegion => {
                architectura_core::MemoryOrdering::Relaxed
            }
            _ => unreachable!(),
        };
        Ok(resolved)
    }
}
impl RegisterEnvironment for NoRegionEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(register, value, policy)
    }
}
impl MemoryEnvironment for NoRegionEnvironment {
    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.concrete.preflight_guest_atomicity(policy)
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let resolved = self.checked(request, MemoryAccessKind::Load)?;
        self.concrete.load_memory(address, &resolved)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let resolved = self.checked(request, MemoryAccessKind::Store)?;
        self.concrete.store_memory(address, value, &resolved)
    }
}
impl ChoiceEnvironment for NoRegionEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}
impl FloatingPointEnvironment for NoRegionEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.evaluate_fp(request)
    }
}
impl OpaqueEnvironment for NoRegionEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.concrete.invoke_opaque(invocation)
    }
}
const FORMS: &[(&str, u16, u16, bool, bool)] = &[
    ("LDLAR", 32, 32, false, true),
    ("LDLAR", 64, 64, false, true),
    ("LDLARB", 8, 32, false, true),
    ("LDLARH", 16, 32, false, true),
    ("STLLR", 32, 32, false, false),
    ("STLLR", 64, 64, false, false),
    ("STLLRB", 8, 32, false, false),
    ("STLLRH", 16, 32, false, false),
];
fn setup(
    transfer: u16,
    width: u16,
    rd: u32,
    rn: u32,
    offset: i64,
    source: u64,
) -> (NoRegionEnvironment, Insn) {
    let mut concrete = ConcreteEnvironment::new().with_sequential_atomic_accesses();
    for (n, value) in [(rd, source), (rn, 0x4000)] {
        concrete.set_register(reg(n, 64), bits(value)).unwrap();
        concrete
            .set_register(
                reg(n, 32),
                BitVector::from_u64(value, 64)
                    .unwrap()
                    .truncate(32)
                    .unwrap(),
            )
            .unwrap();
    }
    for (flag, value) in [
        (regmap::N, 1),
        (regmap::Z, 0),
        (regmap::C, 1),
        (regmap::V, 0),
    ] {
        concrete
            .set_register(regmap::flag(flag), BitVector::from_u64(value, 1).unwrap())
            .unwrap();
    }
    for r in [regmap::REG_FPCR, regmap::REG_FPSR] {
        concrete
            .set_register(r, BitVector::from_u64(0x0800_0125, 32).unwrap())
            .unwrap();
    }
    let address = 0x4000_u64.wrapping_add(offset as u64);
    concrete
        .initialize_memory_bytes(AddrSpace::Data, &bits(address.wrapping_sub(1)), &[0x55; 10])
        .unwrap();
    let mut memory = MemoryView::base(reg(rn, 64), transfer);
    memory.displacement = offset;
    (
        NoRegionEnvironment {
            concrete,
            fault: false,
            requests: vec![],
        },
        Insn {
            register: reg(rd, width),
            memory,
        },
    )
}
fn run<E: architectura::reference::ReferenceEnvironment>(
    env: &mut E,
    name: &str,
    insn: &Insn,
) -> architectura::reference::ReferenceExecution {
    let mut state = NoState;
    execute_sem_program(
        env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: programs::program_for(name).unwrap(),
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry: ARM64_SEMANTICS
                .iter()
                .find(|entry| entry.mnemonic == name)
                .unwrap(),
        },
    )
}

#[test]
fn limited_order_transfers_preserve_values_aliases_zero_registers_and_contracts() {
    for &(name, transfer, width, signed, load) in FORMS {
        let mask = u64::MAX >> (64 - transfer);
        for value in [0, 1, (1 << (transfer - 1)) - 1, 1 << (transfer - 1), mask] {
            for offset in [0] {
                for (rd, rn) in [(0, 1), (1, 1), (regmap::XZR, 1), (0, regmap::SP)] {
                    let (mut env, insn) = setup(transfer, width, rd, rn, offset, value);
                    let address = 0x4000_u64.wrapping_add(offset as u64);
                    if load && rd != rn && rd != regmap::XZR {
                        // Prove W writes clear the old X parent's high half.
                        env.concrete
                            .set_register(reg(rd, 64), bits(0xdead_beef_1234_5678))
                            .unwrap();
                    }
                    if load {
                        env.concrete
                            .initialize_memory_bytes(
                                AddrSpace::Data,
                                &bits(address),
                                &value.to_le_bytes()[..usize::from(transfer / 8)],
                            )
                            .unwrap();
                    }
                    let execution = run(&mut env, name, &insn);
                    assert!(
                        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                        "{name}: {:?}",
                        execution.completion
                    );
                    assert_eq!(env.requests.len(), 1);
                    assert_eq!(env.requests[0].data_width_bits, transfer);
                    // Execution deltas also retain the original guest policy;
                    // the adapter's local resolution must not rewrite history.
                    assert!(execution
                        .outcome
                        .state_delta
                        .memory
                        .iter()
                        .all(|write| write.request.ordering == env.requests[0].ordering));
                    assert_eq!(
                        env.requests[0].ordering,
                        if !load {
                            architectura_core::MemoryOrdering::ReleaseLimitedRegion
                        } else {
                            architectura_core::MemoryOrdering::AcquireLimitedRegion
                        }
                    );
                    if load && rd != regmap::XZR {
                        let extended = if signed {
                            (((value << (64 - transfer)) as i64) >> (64 - transfer)) as u64
                        } else {
                            value
                        };
                        let expected = extended & (u64::MAX >> (64 - width));
                        assert_eq!(
                            env.concrete.register(reg(rd, 64)),
                            Some(&bits(expected)),
                            "{name} {rd} {rn} {offset}"
                        );
                    }
                    if !load {
                        let source = if rd == regmap::XZR {
                            0
                        } else if rd == rn {
                            0x4000
                        } else {
                            value
                        };
                        for i in 0..transfer / 8 {
                            assert_eq!(
                                env.concrete
                                    .memory_byte(AddrSpace::Data, &bits(address + u64::from(i))),
                                Some((source >> (8 * i)) as u8)
                            );
                        }
                    }
                    assert_eq!(
                        env.concrete
                            .memory_byte(AddrSpace::Data, &bits(address - 1)),
                        Some(0x55)
                    );
                    assert_eq!(
                        env.concrete
                            .memory_byte(AddrSpace::Data, &bits(address + u64::from(transfer / 8))),
                        Some(0x55)
                    );
                    if !load || rd != rn {
                        assert_eq!(env.concrete.register(reg(rn, 64)), Some(&bits(0x4000)));
                    }
                    assert!(execution
                        .outcome
                        .state_delta
                        .registers
                        .iter()
                        .all(|write| write.register.id.cid == rd));
                }
            }
        }
    }
}

#[test]
fn limited_order_faults_precede_register_or_memory_commits_even_for_zr() {
    for &(name, transfer, width, _, _) in FORMS {
        for (rd, rn) in [(0, 1), (1, 1), (regmap::XZR, 1), (0, regmap::SP)] {
            let (mut env, insn) = setup(transfer, width, rd, rn, 0, u64::MAX);
            env.fault = true;
            let previous = env.concrete.register(reg(rd, 64)).cloned();
            let execution = run(&mut env, name, &insn);
            assert!(
                matches!(
                    execution.completion,
                    Ok(ReferenceCompletion::ArchitecturalExit(_))
                ),
                "{name}: {:?}",
                execution.completion
            );
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert!(execution.outcome.state_delta.memory.is_empty());
            assert_eq!(env.concrete.register(reg(rd, 64)).cloned(), previous);
            assert_eq!(env.concrete.register(reg(rn, 64)), Some(&bits(0x4000)));
            assert_eq!(
                env.concrete.memory_byte(AddrSpace::Data, &bits(0x4000)),
                Some(0x55)
            );
            assert_eq!(env.requests.len(), 1);
            assert_eq!(
                execution.outcome.stats.memory_reads + execution.outcome.stats.memory_writes,
                0
            );
        }
    }
}

#[test]
fn plain_storage_preserves_loregion_ordering_in_the_execution_trace() {
    use architectura::reference::ExecutionEvent;
    use architectura_core::MemoryOrdering;

    for &(name, transfer, width, _, load) in FORMS {
        for rd in [0, regmap::XZR] {
            for atomic in [false, true] {
                let (_, insn) = setup(transfer, width, rd, 1, 0, 0x1234);
                let mut concrete = ConcreteEnvironment::new();
                if atomic {
                    concrete = concrete.with_sequential_atomic_accesses();
                }
                concrete.set_register(reg(0, 64), bits(0x1234)).unwrap();
                concrete
                    .set_register(reg(0, 32), BitVector::from_u64(0x1234, 32).unwrap())
                    .unwrap();
                concrete.set_register(reg(1, 64), bits(0x4000)).unwrap();
                concrete
                    .initialize_memory_bytes(AddrSpace::Data, &bits(0x4000), &[0x55; 8])
                    .unwrap();
                let execution = run(&mut concrete, name, &insn);
                assert!(matches!(
                    execution.completion,
                    Ok(ReferenceCompletion::Control(_))
                ));
                let request = execution
                    .outcome
                    .events
                    .iter()
                    .find_map(|event| match event {
                        ExecutionEvent::MemoryLoad { request, .. }
                        | ExecutionEvent::MemoryStoreProgress { request, .. } => Some(request),
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(
                    request.ordering,
                    if load {
                        MemoryOrdering::AcquireLimitedRegion
                    } else {
                        MemoryOrdering::ReleaseLimitedRegion
                    }
                );
            }
        }
    }
}
