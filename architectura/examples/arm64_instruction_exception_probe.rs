//! Decoded A64 synchronous exception routing and saved-state observations.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{exception_link_register, exception_transition as status, saved_program_status, EXLOCK},
    instruction_exception::{
        Cause, Controls, Halting, Hypervisor, Instruction, SecureMonitor, SvcTraps, Unresolved,
    },
    ordering::fetch::ContextSynchronization,
    regmap,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::exception_transition::{InstructionOutcome, LevelPolicy, Profile},
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};
use status::controls::{ExecutionState, Regime};

const CODE: u64 = 0x1000;
const IMM: u32 = 0x8841;
const SVC: u32 = 0xd400_0001 | IMM << 5;
const HVC: u32 = 0xd400_0002 | IMM << 5;
const SMC: u32 = 0xd400_0003 | IMM << 5;
const BRK: u32 = 0xd420_0000 | IMM << 5;
const HLT: u32 = 0xd440_0000 | IMM << 5;
const UDF: u32 = IMM;
const BTYPE: u64 = 2 << 10;
const SS: u64 = 1 << 21;
const STEP_STATE: u64 = BTYPE | SS;

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u64) {
    env.set_register(register, BitVector::from_u64(value, register.bits).unwrap())
        .unwrap();
}

fn get(env: &ConcreteEnvironment, register: RegisterDesc) -> u64 {
    env.register(register).unwrap().low_u64()
}

fn mode(el: ExceptionLevel) -> u64 {
    if el == El0 {
        0
    } else {
        (el as u64) << 2 | 1
    }
}

fn environment(regime: Regime, el: ExceptionLevel) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new().with_arm64_exception_profile(Profile::new(
        status::StatusFeatures {
            bti: true,
            pauth_lr: true,
            ..Default::default()
        },
        regime,
        [LevelPolicy::default(); 4],
    ));
    for reg in [
        status::SP_EL0,
        status::SP_EL1,
        status::SP_EL2,
        status::SP_EL3,
        regmap::REG_SP,
    ] {
        set(&mut env, reg, 0x9000);
    }
    for el in [El1, El2, El3] {
        let regs = status::exception_registers(el).unwrap();
        set(&mut env, regs.vbar, 0x2000 * el as u64);
        set(&mut env, regs.esr, 0);
        set(&mut env, regs.far, 0x5555);
        set(&mut env, exception_link_register(el).unwrap(), 0);
        set(&mut env, saved_program_status(el).unwrap(), 0);
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        set(&mut env, regmap::flag(cid), 0);
    }
    set(&mut env, status::PSTATE, mode(el) | STEP_STATE);
    set(&mut env, EXLOCK, 0);
    set(&mut env, regmap::REG_PACM, 1);
    env
}

fn exit(env: &mut ConcreteEnvironment, raw: u32) -> ReferenceCompletion {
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
        .decode(&raw.to_le_bytes(), CODE, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: CODE,
            next_va: CODE + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let execution = emitter.finish_vm(result);
    assert!(execution.outcome.state_delta.registers.is_empty());
    execution
        .completion
        .unwrap_or_else(|error| panic!("{raw:08x}: {error:?}"))
}

fn check(
    regime: Regime,
    controls: Controls,
    source: ExceptionLevel,
    word: u32,
    destination: ExceptionLevel,
    cause: Cause,
    ec: u64,
) {
    let mut env = environment(regime, source);
    let exit = exit(&mut env, word);
    let Some(InstructionOutcome::Exception { exception, entry }) = env
        .dispatch_arm64_instruction_exception(word, CODE, &exit, controls)
        .unwrap()
    else {
        panic!("missing dispatch for {word:08x}");
    };
    assert_eq!(exception.target, destination);
    assert_eq!(exception.cause, cause);
    let call = cause == Cause::ServiceCall;
    let breakpoint = cause == Cause::SoftwareBreakpoint;
    let bank = status::exception_registers(destination).unwrap();
    let expected_esr = (ec << 26) | (1 << 25) | if ec == 0 { 0 } else { u64::from(IMM) };
    assert_eq!(get(&env, bank.esr), expected_esr);
    assert_eq!(get(&env, bank.far), controls.far.unwrap_or(0x5555));
    assert_eq!(
        get(&env, exception_link_register(destination).unwrap()),
        CODE + if call { 4 } else { 0 }
    );
    let saved = get(&env, saved_program_status(destination).unwrap());
    assert_eq!(saved & status::PACM, if call { 0 } else { status::PACM });
    assert_eq!(
        saved & SS,
        if call && controls.advance_software_step {
            0
        } else {
            SS
        }
    );
    assert_eq!(
        saved & (3 << 10),
        if controls.zero_saved_btype && !breakpoint {
            0
        } else {
            BTYPE
        }
    );
    assert_eq!(get(&env, regmap::REG_PACM), 0);
    assert_eq!(
        entry.target,
        get(&env, bank.vbar) + if source == destination { 0x200 } else { 0x400 }
    );

    // Effective EIS=0 has the IFB only on trapped calls and undefined entry.
    let exs = ContextSynchronization::from_registers(1 << 44, 0).unwrap();
    assert_eq!(
        exs.is_instruction_fetch_barrier(exception.boundary()),
        !call && !breakpoint
    );
    assert!(!exs.synchronizes_context(exception.boundary()));
    let eis = ContextSynchronization::from_registers(1 << 44, 1 << 22).unwrap();
    assert!(eis.synchronizes_context(exception.boundary()));
    assert!(eis.is_instruction_fetch_barrier(exception.boundary()));
}

fn main() {
    use Cause::{ServiceCall, SoftwareBreakpoint, TrappedServiceCall, Undefined};

    let all = Regime {
        execution: [Some(ExecutionState::Aarch64); 4],
        el2_enabled: true,
        ..Regime::default()
    };
    let normal = Controls {
        monitor: SecureMonitor {
            hce: true,
            fgt_en: true,
            smd: false,
        },
        advance_software_step: true,
        zero_saved_btype: true,
        far: Some(0x1234),
        ..Controls::default()
    };
    let intercepted = Controls {
        hypervisor: Hypervisor {
            tsc: true,
            tde: true,
            svc: Some(SvcTraps {
                el0: true,
                el1: true,
            }),
            ..Hypervisor::default()
        },
        monitor: SecureMonitor {
            smd: true,
            ..normal.monitor
        },
        ..normal
    };
    let tge = Regime {
        hcr_tge: true,
        ..all
    };
    let host = Regime {
        el0_in_host: true,
        ..tge
    };
    let mut no_el3 = all;
    no_el3.execution[El3 as usize] = None;
    let deny = Controls {
        halting: Some(Halting {
            hde: true,
            allowed: false,
        }),
        ..normal
    };
    let cases = [
        (all, normal, El0, SVC, El1, ServiceCall, 0x15),
        (tge, normal, El0, SVC, El2, ServiceCall, 0x15),
        (all, intercepted, El0, SVC, El2, TrappedServiceCall, 0x15),
        (host, intercepted, El0, SVC, El2, ServiceCall, 0x15),
        (all, intercepted, El1, SVC, El2, TrappedServiceCall, 0x15),
        (all, normal, El2, SVC, El2, ServiceCall, 0x15),
        (all, normal, El3, SVC, El3, ServiceCall, 0x15),
        (all, normal, El1, HVC, El2, ServiceCall, 0x16),
        (all, normal, El2, HVC, El2, ServiceCall, 0x16),
        (all, normal, El3, HVC, El3, ServiceCall, 0x16),
        (all, normal, El0, HVC, El1, Undefined, 0),
        (all, Controls::default(), El1, HVC, El1, Undefined, 0),
        (Regime::default(), normal, El1, HVC, El1, Undefined, 0),
        (all, normal, El1, SMC, El3, ServiceCall, 0x17),
        (all, normal, El2, SMC, El3, ServiceCall, 0x17),
        (all, intercepted, El1, SMC, El2, TrappedServiceCall, 0x17),
        (all, intercepted, El2, SMC, El2, Undefined, 0),
        (all, normal, El0, SMC, El1, Undefined, 0),
        (no_el3, normal, El1, SMC, El1, Undefined, 0),
        (all, normal, El0, BRK, El1, SoftwareBreakpoint, 0x3c),
        (all, intercepted, El1, BRK, El2, SoftwareBreakpoint, 0x3c),
        (all, intercepted, El3, BRK, El3, SoftwareBreakpoint, 0x3c),
        (tge, normal, El0, UDF, El2, Undefined, 0),
        (all, normal, El1, UDF, El1, Undefined, 0),
        (all, deny, El2, HLT, El2, Undefined, 0),
    ];
    for (regime, controls, source, word, target, cause, ec) in cases {
        check(regime, controls, source, word, target, cause, ec);
    }
    assert!(matches!(
        intercepted.resolve(no_el3, El1, Instruction::decode(SMC).unwrap(), CODE),
        Err(Unresolved::SmcWithoutEl3),
    ));
    for trap in [false, true] {
        let controls = Controls {
            hypervisor: Hypervisor {
                trap_smc_without_el3: Some(trap),
                ..intercepted.hypervisor
            },
            ..intercepted
        };
        let (target, cause, ec) = if trap {
            (El2, TrappedServiceCall, 0x17)
        } else {
            (El1, Undefined, 0)
        };
        check(no_el3, controls, El1, SMC, target, cause, ec);
    }

    let mut env = environment(all, El0);
    let hlt = exit(&mut env, HLT);
    let allow = Controls {
        halting: Some(Halting {
            hde: true,
            allowed: true,
        }),
        ..normal
    };
    let Some(InstructionOutcome::Halt(request)) = env
        .dispatch_arm64_instruction_exception(HLT, CODE, &hlt, allow)
        .unwrap()
    else {
        panic!("expected a halt request");
    };
    assert_eq!(request.preferred_restart, CODE);
    assert_eq!(request.immediate, IMM as u16);
    assert_eq!(get(&env, status::PSTATE), STEP_STATE);
    assert!(env
        .dispatch_arm64_instruction_exception(SVC, CODE, &hlt, normal)
        .unwrap()
        .is_none());
    assert!(matches!(
        normal.resolve(all, El0, Instruction::decode(HLT).unwrap(), CODE),
        Err(Unresolved::Halting)
    ));

    println!(
        "Verified decoded routing, syndrome, return address, PACM and fetch boundary for {} cases",
        cases.len() + 3
    );
}
