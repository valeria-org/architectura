//! Unprivileged transfers require an explicit guest permission adapter.
//! This test adapter resolves the Arm EL/UAO/HCR rule before using byte storage.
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
struct PermissionEnvironment {
    concrete: ConcreteEnvironment,
    el: u8,
    uao: bool,
    host: bool,
    user_allowed: bool,
    requests: Vec<MemoryAccessRequest>,
}
impl PermissionEnvironment {
    fn checked(
        &mut self,
        request: &MemoryAccessRequest,
        access: MemoryAccessKind,
    ) -> Result<MemoryAccessRequest, EnvironmentError> {
        assert_eq!(request.privilege, MemoryPrivilegePolicy::Unprivileged);
        assert_eq!(
            request.ordering,
            architectura_core::MemoryOrdering::Unordered
        );
        assert_eq!(request.atomicity, architectura_core::Atomicity::NonAtomic);
        self.requests.push(request.clone());
        let at_el0 = self.el == 0 || (!self.uao && (self.el == 1 || (self.el == 2 && self.host)));
        if at_el0 && !self.user_allowed {
            return Err(EnvironmentError::architectural_memory_fault(
                FaultKind::new("aarch64.permission", FaultTrigger::Page, FaultClass::Fault),
                access,
                1,
            ));
        }
        // Permission checks have succeeded. Only then delegate the byte
        // transfer to storage which has no guest privilege model of its own.
        let mut resolved = request.clone();
        resolved.privilege = MemoryPrivilegePolicy::Current;
        Ok(resolved)
    }
}
impl RegisterEnvironment for PermissionEnvironment {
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
impl MemoryEnvironment for PermissionEnvironment {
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
impl ChoiceEnvironment for PermissionEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}
impl FloatingPointEnvironment for PermissionEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.evaluate_fp(request)
    }
}
impl OpaqueEnvironment for PermissionEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.concrete.invoke_opaque(invocation)
    }
}
const FORMS: &[(&str, u16, u16, bool, bool)] = &[
    ("LDTR", 32, 32, false, true),
    ("LDTR", 64, 64, false, true),
    ("LDTRB", 8, 32, false, true),
    ("LDTRH", 16, 32, false, true),
    ("LDTRSB", 8, 32, true, true),
    ("LDTRSB", 8, 64, true, true),
    ("LDTRSH", 16, 32, true, true),
    ("LDTRSH", 16, 64, true, true),
    ("LDTRSW", 32, 64, true, true),
    ("STTR", 32, 32, false, false),
    ("STTR", 64, 64, false, false),
    ("STTRB", 8, 32, false, false),
    ("STTRH", 16, 32, false, false),
];
fn setup(
    transfer: u16,
    width: u16,
    rd: u32,
    rn: u32,
    offset: i64,
    source: u64,
) -> (PermissionEnvironment, Insn) {
    let mut concrete = ConcreteEnvironment::new();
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
        PermissionEnvironment {
            concrete,
            el: 1,
            uao: false,
            host: false,
            user_allowed: true,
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
fn unprivileged_transfers_cover_all_offsets_widths_aliases_and_zero_registers() {
    for &(name, transfer, width, signed, load) in FORMS {
        let mask = u64::MAX >> (64 - transfer);
        for value in [0, 1 << (transfer - 1), mask] {
            for offset in -256..=255 {
                for (rd, rn) in [(0, 1), (1, 1), (regmap::XZR, 1), (0, regmap::SP)] {
                    let (mut env, insn) = setup(transfer, width, rd, rn, offset, value);
                    let address = 0x4000_u64.wrapping_add(offset as u64);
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
fn permission_rules_and_faults_are_applied_before_any_transfer_commit() {
    for &(name, transfer, width, _, load) in FORMS {
        for el in 0..4 {
            for uao in [false, true] {
                for hcr in 0..4 {
                    for user_allowed in [false, true] {
                        for rd in [0, regmap::XZR] {
                            let (mut env, insn) = setup(transfer, width, rd, 1, -1, u64::MAX);
                            env.el = el;
                            env.uao = uao;
                            env.host = hcr == 3;
                            env.user_allowed = user_allowed;
                            let execution = run(&mut env, name, &insn);
                            let denied = !user_allowed
                                && match el {
                                    0 => true,
                                    1 => !uao,
                                    2 => !uao && hcr == 3,
                                    _ => false,
                                };
                            if denied {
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
                                if rd != regmap::XZR {
                                    assert_eq!(
                                        env.concrete.register(reg(rd, 64)),
                                        Some(&bits(u64::MAX))
                                    );
                                }
                                assert_eq!(
                                    env.concrete.memory_byte(AddrSpace::Data, &bits(0x3fff)),
                                    Some(0x55)
                                );
                            } else {
                                assert!(matches!(
                                    execution.completion,
                                    Ok(ReferenceCompletion::Control(_))
                                ));
                            }
                            assert_eq!(
                                env.requests.len(),
                                1,
                                "even ZR loads must check permissions"
                            );
                            assert_eq!(
                                execution.outcome.stats.memory_reads
                                    + execution.outcome.stats.memory_writes,
                                usize::from(!denied),
                                "{name} {load}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn plain_storage_rejects_unprivileged_permissions_without_an_adapter() {
    for &(name, transfer, width, _, _) in FORMS {
        let (mut env, insn) = setup(transfer, width, 0, 1, 0, 0x1234);
        let execution = run(&mut env.concrete, name, &insn);
        assert!(execution.completion.is_err());
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert_eq!(env.concrete.register(reg(0, 64)), Some(&bits(0x1234)));
    }
}
