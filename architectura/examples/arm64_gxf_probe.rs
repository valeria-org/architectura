//! Exercise the opt-in AArch64 GXF reference adapter through decoded instructions.

use architectura::arm64::{
    self,
    apple::gxf::{self, Bank, ControlUpdate, EntryResolution, ExecutionState, Level, SavedState},
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        gxf::{Context, Policy, RegisterUpdate},
        ExtensionBinding, GuestEnvironment, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueInvocation, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    BinaryMode, ControlDestination, ControlTarget, DecodeContext, Decoder, EnabledFeatures,
    FaultClass, FaultKind, FaultTrigger, LiftCtx, NoDecodeState, NoState, RegisterDesc,
    ResourceLimits,
};

const GENTER: u32 = 0x0020_1420;
const GEXIT: u32 = 0x0020_1400;
const EL1_PC: u64 = 0x1000;
const EL2_PC: u64 = 0x2000;
const ENTRY_PSTATE: u64 = 0xa000_0000;
const OLD_PSTATE: u64 = 0x5000_0000;

fn handler_pstate(status: u64, level: Level) -> u64 {
    let mode = match level {
        Level::El1 => 5,
        Level::El2 => 9,
    };
    (status & !0xf) | mode
}
const ASPSR_HIGH: u64 = 0x4000;
const ESR_HIGH: u64 = 0x2000;
const TEST_FAULT: FaultKind =
    FaultKind::new("probe.gxf", FaultTrigger::Privileged, FaultClass::Fault);

fn value(environment: &ConcreteEnvironment, reg: RegisterDesc) -> u64 {
    environment.register(reg).unwrap().low_u64()
}

fn set(environment: &mut ConcreteEnvironment, reg: RegisterDesc, input: u64) {
    environment
        .set_register(reg, BitVector::from_u64(input, reg.bits).unwrap())
        .unwrap();
}

fn admit(
    env: &ConcreteEnvironment,
    insn: gxf::Instruction,
) -> Result<Option<Context>, EnvironmentError> {
    let level = match insn.pc {
        EL1_PC => Level::El1,
        EL2_PC => Level::El2,
        _ => return Err(EnvironmentError::architectural_fault(TEST_FAULT)),
    };
    Ok(Some(Context {
        level,
        pstate: handler_pstate(value(env, regmap::REG_GXF_PSTATE), level),
    }))
}

fn stack_write(register: RegisterDesc, input: u64) -> RegisterUpdate {
    RegisterUpdate {
        register,
        value: BitVector::from_u64(input, 64).unwrap(),
    }
}

// The fixture selects distinct EL/GL stacks with flat test memory. The guest
// policy determines that selection, independently of the bank/PC helper.
fn enter(
    env: &ConcreteEnvironment,
    _insn: gxf::Instruction,
    execution: ExecutionState,
    _bank: Bank,
    _immediate: u8,
) -> Option<EntryResolution<Vec<RegisterUpdate>>> {
    let source = regmap::gxf_stack(execution.level, false);
    let destination = regmap::gxf_stack(execution.level, true);
    Some(EntryResolution {
        saved_spsr: execution.pstate,
        aspsr_other_bits: ASPSR_HIGH | 1,
        esr_other_bits: ESR_HIGH | 0x3f,
        active: ControlUpdate {
            pstate: handler_pstate(ENTRY_PSTATE, execution.level),
            stack_and_permissions: vec![
                stack_write(source, value(env, regmap::REG_SP)),
                stack_write(regmap::REG_SP, value(env, destination)),
            ],
        },
    })
}

fn exit(
    env: &ConcreteEnvironment,
    _insn: gxf::Instruction,
    execution: ExecutionState,
    saved: SavedState,
    return_guarded: bool,
) -> Option<ControlUpdate<Vec<RegisterUpdate>>> {
    let mut stack_and_permissions = Vec::new();
    if !return_guarded {
        let source = regmap::gxf_stack(execution.level, true);
        let destination = regmap::gxf_stack(execution.level, false);
        stack_and_permissions.extend([
            stack_write(source, value(env, regmap::REG_SP)),
            stack_write(regmap::REG_SP, value(env, destination)),
        ]);
    }
    Some(ControlUpdate {
        pstate: saved.spsr,
        stack_and_permissions,
    })
}

fn environment() -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new().with_arm64_gxf(Policy {
        admit,
        enter,
        exit,
        max_platform_register_writes: 2,
    });
    let gl1 = regmap::gxf_bank(Level::El1);
    let gl2 = regmap::gxf_bank(Level::El2);
    for (bank, base) in [(gl1, 0x3000), (gl2, 0x4000)] {
        for (reg, input) in [
            (bank.entry, base),
            (bank.spsr, base + 1),
            (bank.aspsr, base + 2),
            (bank.esr, base + 3),
            (bank.elr, base + 4),
        ] {
            set(&mut env, reg, input);
        }
    }
    set(&mut env, regmap::REG_SP, 0xa000);
    set(&mut env, regmap::gxf_stack(Level::El1, true), 0x9000);
    set(&mut env, regmap::gxf_stack(Level::El2, true), 0x9800);
    set(&mut env, regmap::REG_GXF_CURRENT_G, 0);
    set(&mut env, regmap::REG_GXF_PSTATE, OLD_PSTATE);
    env
}

fn execute(env: &mut ConcreteEnvironment, word: u32, pc: u64) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &limits,
    )
    .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), pc, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: pc,
            next_va: pc + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    emitter.finish_vm(control)
}

fn target(execution: &ReferenceExecution) -> u64 {
    let Ok(ReferenceCompletion::Control(control)) = &execution.completion else {
        panic!(
            "expected successful GXF control: {:?}",
            execution.completion
        );
    };
    let edges = control.edges().unwrap();
    let [edge] = edges.successors() else {
        panic!("expected one successor");
    };
    let ControlDestination::Target(ControlTarget::Indirect(target)) = edge.destination() else {
        panic!("expected indirect GXF target");
    };
    target.low_u64()
}

fn empty_legacy_override(
    _state: &mut Vec<u8>,
    _env: &mut dyn GuestEnvironment,
    _invocation: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    Ok(OpaqueResult {
        outputs: vec![BitVector::from_u64(0x8800, 64).unwrap()],
        effects: Some(Default::default()),
        fault: None,
    })
}

fn banked_enter(
    _env: &ConcreteEnvironment,
    _insn: gxf::Instruction,
    execution: ExecutionState,
    _bank: Bank,
    _immediate: u8,
) -> Option<EntryResolution<Vec<RegisterUpdate>>> {
    Some(EntryResolution {
        saved_spsr: execution.pstate,
        aspsr_other_bits: ASPSR_HIGH,
        esr_other_bits: ESR_HIGH,
        active: ControlUpdate {
            pstate: handler_pstate(ENTRY_PSTATE, execution.level),
            stack_and_permissions: Vec::new(),
        },
    })
}

fn check_el1h_stack_bank() {
    // Match the stack writes in the hardware-backed fixture. Reading back
    // through ADD's MOV alias exercises the live decoded physical SP cell.
    const MOV_SP_X0: u32 = 0x9100_001f;
    const MOV_SP_X1: u32 = 0x9100_003f;
    const MOV_X2_SP: u32 = 0x9100_03e2;
    const NORMAL_SP: u64 = 0x1111_1111_1111_1111;
    const GUARDED_SP: u64 = 0x2222_2222_2222_2222;
    let normal_bank = regmap::gxf_stack(Level::El1, false);
    let guarded_bank = regmap::gxf_stack(Level::El1, true);
    let gl2_bank = regmap::gxf_stack(Level::El2, true);
    let mut env = environment().with_arm64_gxf_el1h_stack_bank(Policy {
        admit,
        enter: banked_enter,
        exit,
        max_platform_register_writes: 0,
    });
    let gl1_entry = value(&env, regmap::gxf_bank(Level::El1).entry);
    let parked_gl1 = value(&env, guarded_bank);
    let parked_gl2 = value(&env, gl2_bank);
    set(&mut env, regmap::gpr(0, 64), NORMAL_SP);
    set(&mut env, regmap::gpr(1, 64), GUARDED_SP);
    assert!(matches!(
        execute(&mut env, MOV_SP_X0, EL1_PC).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(value(&env, regmap::REG_SP), NORMAL_SP);

    let entry = execute(&mut env, GENTER, EL1_PC);
    assert_eq!(target(&entry), gl1_entry);
    assert_eq!(value(&env, regmap::REG_SP), parked_gl1);
    assert_eq!(value(&env, normal_bank), NORMAL_SP);
    assert_eq!(value(&env, regmap::REG_GXF_CURRENT_G), 1);
    assert_eq!(value(&env, gl2_bank), parked_gl2);
    assert_eq!(entry.outcome.state_delta.registers.len(), 12);

    assert!(matches!(
        execute(&mut env, MOV_SP_X1, gl1_entry).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert!(matches!(
        execute(&mut env, MOV_X2_SP, gl1_entry + 4).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(value(&env, regmap::gpr(2, 64)), GUARDED_SP);
    assert_eq!(value(&env, normal_bank), NORMAL_SP);
    assert_eq!(value(&env, guarded_bank), parked_gl1);

    // Explicit stack effects in the policy and automatic banking cannot
    // publish conflicting writes. Refuse before publishing either plan.
    let mut env = environment().with_arm64_gxf_el1h_stack_bank(Policy {
        admit,
        enter,
        exit,
        max_platform_register_writes: 2,
    });
    let before = format!("{:?}", env.state());
    let conflict = execute(&mut env, GENTER, EL1_PC);
    assert!(conflict.completion.is_err());
    assert_eq!(conflict.outcome.state_delta, Default::default());
    assert_eq!(format!("{:?}", env.state()), before);
}

fn admit_qemu_sptm(
    env: &ConcreteEnvironment,
    insn: gxf::Instruction,
) -> Result<Option<Context>, EnvironmentError> {
    let level = match insn.pc {
        EL1_PC => Level::El1,
        EL2_PC => Level::El2,
        _ => return Ok(None),
    };
    Ok(Some(Context {
        level,
        pstate: value(env, regmap::REG_GXF_PSTATE),
    }))
}

fn qemu_sptm_exit(
    _env: &ConcreteEnvironment,
    _insn: gxf::Instruction,
    _execution: ExecutionState,
    saved: SavedState,
    _return_guarded: bool,
) -> Option<ControlUpdate<Vec<RegisterUpdate>>> {
    Some(ControlUpdate {
        pstate: saved.spsr,
        stack_and_permissions: Vec::new(),
    })
}

fn print_qemu_sptm_exit_rows() {
    let cells = [
        regmap::REG_GXF_SP_EL0,
        regmap::gxf_stack(Level::El1, false),
        regmap::gxf_stack(Level::El2, false),
        regmap::gxf_stack(Level::El1, true),
        regmap::gxf_stack(Level::El2, true),
    ];
    for (number, level, pc) in [(1, Level::El1, EL1_PC), (2, Level::El2, EL2_PC)] {
        for from_sp in [0, 1] {
            for to_sp in [0, 1] {
                for guarded in [0, 1] {
                    let mut env = environment()
                        .with_arm64_gxf(Policy {
                            admit: admit_qemu_sptm,
                            enter: banked_enter,
                            exit: qemu_sptm_exit,
                            max_platform_register_writes: 0,
                        })
                        .with_arm64_gxf_qemu_sptm_gexit_stack_bank();
                    for (i, cell) in cells.into_iter().enumerate() {
                        set(&mut env, cell, 0x1111_0000 + i as u64);
                    }
                    set(&mut env, regmap::REG_SP, 0x2222_0000);
                    set(&mut env, regmap::REG_GXF_CURRENT_G, 1);
                    set(&mut env, regmap::REG_GXF_PSTATE, 4 * number + from_sp);
                    let bank = regmap::gxf_bank(level);
                    set(&mut env, bank.spsr, 4 * number + to_sp);
                    set(&mut env, bank.aspsr, guarded);
                    set(&mut env, bank.elr, 0x5000);
                    let execution = execute(&mut env, GEXIT, pc);
                    assert_eq!(execution.outcome.state_delta.registers.len(), 8);
                    let target = target(&execution);
                    let [sp0, sp1, sp2, gl1, gl2] = cells.map(|cell| value(&env, cell));
                    let live = value(&env, regmap::REG_SP);
                    let guarded_live = value(&env, regmap::REG_GXF_CURRENT_G);
                    println!(
                        "{number} {from_sp} {to_sp} {guarded} {live:016x} {sp0:016x} {sp1:016x} {sp2:016x} {gl1:016x} {gl2:016x} {target:016x} {guarded_live:016x}"
                    );
                }
            }
        }
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--sptm-exit-records") {
        print_qemu_sptm_exit_rows();
        return;
    }
    check_el1h_stack_bank();
    let contexts = [
        (Level::El1, Level::El2, EL1_PC),
        (Level::El2, Level::El1, EL2_PC),
    ];
    for (level, other_level, pc) in contexts {
        let bank = regmap::gxf_bank(level);
        let other = regmap::gxf_bank(other_level);
        for immediate in 0..32u32 {
            let mut env = environment();
            let entry_pc = value(&env, bank.entry);
            let opposite = [other.entry, other.spsr, other.aspsr, other.esr, other.elr];
            let before = opposite.map(|reg| value(&env, reg));

            assert_eq!(target(&execute(&mut env, GENTER | immediate, pc)), entry_pc);
            assert_eq!(value(&env, bank.spsr), handler_pstate(OLD_PSTATE, level));
            assert_eq!(value(&env, bank.aspsr), ASPSR_HIGH);
            assert_eq!(value(&env, bank.esr), ESR_HIGH | u64::from(immediate));
            assert_eq!(value(&env, bank.elr), pc + 4);
            assert_eq!(value(&env, regmap::REG_GXF_CURRENT_G), 1);
            assert_eq!(
                value(&env, regmap::REG_GXF_PSTATE),
                handler_pstate(ENTRY_PSTATE, level)
            );
            let flags = [regmap::N, regmap::Z, regmap::C, regmap::V];
            assert_eq!(
                flags.map(|flag| value(&env, regmap::flag(flag))),
                [1, 0, 1, 0]
            );
            let active_stack = if level == Level::El1 { 0x9000 } else { 0x9800 };
            assert_eq!(value(&env, regmap::REG_SP), active_stack);
            assert_eq!(value(&env, regmap::gxf_stack(level, false)), 0xa000);

            for return_guarded in [false, true] {
                let mut returning = env.clone();
                set(&mut returning, bank.elr, 0x5000);
                set(
                    &mut returning,
                    bank.aspsr,
                    ASPSR_HIGH | u64::from(return_guarded),
                );
                assert_eq!(target(&execute(&mut returning, GEXIT, pc)), 0x5000);
                assert_eq!(
                    value(&returning, regmap::REG_GXF_CURRENT_G),
                    u64::from(return_guarded)
                );
                assert_eq!(
                    value(&returning, regmap::REG_GXF_PSTATE),
                    handler_pstate(OLD_PSTATE, level)
                );
                assert_eq!(
                    value(&returning, regmap::REG_SP),
                    if return_guarded { active_stack } else { 0xa000 }
                );
                assert_eq!(opposite.map(|reg| value(&returning, reg)), before);
            }
        }
    }

    let fault = execute(&mut environment(), GENTER, 0x2800);
    assert!(
        matches!(fault.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == TEST_FAULT)
    );
    assert_eq!(fault.outcome.state_delta, Default::default());
    let unbound = execute(&mut ConcreteEnvironment::new(), GENTER, EL1_PC);
    assert!(unbound.completion.is_err());
    assert_eq!(unbound.outcome.state_delta, Default::default());

    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.apple.genter.binding".into(), 0),
        ExtensionBinding {
            inputs: vec![32, 64, 64, 64],
            outputs: vec![64],
            max_mutations: 0,
            state: Vec::new(),
            execute: empty_legacy_override,
        },
    );
    let bindings = Bindings::configured(128, 128, 0, 0, None).unwrap();
    let mut overridden = environment()
        .with_arm64_bindings(bindings)
        .with_arm64_services(services);
    assert_eq!(target(&execute(&mut overridden, GENTER, EL1_PC)), 0x8800);
    assert_eq!(value(&overridden, regmap::REG_GXF_CURRENT_G), 0);
    println!(
        "GXF decoded GL1/GL2 entry, all immediates, both return modes, fault and legacy binding"
    );
}
