//! UDF keeps its ignored immediate in decoder metadata and a typed terminal
//! exception through authored programs, portable packages and optimized RTL.
use architectura::arm64::{
    coverage,
    decode::{Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::ir::{OptimizeConfig, RtlEmitter};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    vm::{self, SemProgram, TrapPayloadSpec},
    vm_owned::{OwnedEffectSpec, OwnedMicroOp},
    AddrSpace, BinaryMode, ControlDestination, ControlTransferKind, DecodeContext, Decoder,
    EnabledFeatures, FaultClass, FaultTrigger, InsnView, IrEmitter, LiftCtx, NoDecodeState,
    NoState, RegisterDesc, ResourceLimits, SemanticControl, TrapPayload,
};

const SOURCE: &str = include_str!("../../architectura/semantics/arm64/system_barriers.asem");
const IMMEDIATES: [u32; 8] = [0, 1, 0xff, 0x100, 0x1234, 0x8000, 0xfffe, 0xffff];

fn decoded(immediate: u32) -> FarmInsn {
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::default(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    Farm64Decoder
        .decode(&immediate.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction
}

fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    authored: Option<&SemProgram>,
) -> SemanticControl<E::Value> {
    let entry = &coverage::audited_entry(
        &ARM64_SEMANTICS[usize::from(
            architectura::arm64::decode::sem_index(insn.instruction())
                .unwrap()
                .get(),
        )],
    );
    let mut context = LiftCtx {
        emitter,
        arch: &ARM64_MANIFEST,
        mode: A64,
        profile: profile_of(A64).unwrap(),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut NoState,
    };
    match authored {
        Some(program) => vm::run(program, &mut context, insn, entry),
        None => architectura::arm64::lift(&mut context, insn, entry),
    }
    .unwrap()
}

fn state() -> (ConcreteEnvironment, Vec<(RegisterDesc, BitVector)>) {
    let mut registers = Vec::new();
    for index in 0..32 {
        registers.push((
            regmap::gpr(index, 64),
            BitVector::from_u64(
                0xfedc_ba98_7654_3210 ^ (u64::from(index) * 0x0101_0101_0101_0101),
                64,
            )
            .unwrap(),
        ));
        registers.push((
            RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128),
            BitVector::from_u128(u128::MAX ^ (u128::from(index) << 67), 128).unwrap(),
        ));
    }
    for (index, cid) in [regmap::N, regmap::Z, regmap::C, regmap::V]
        .into_iter()
        .enumerate()
    {
        registers.push((
            regmap::flag(cid),
            BitVector::from_u64((index & 1) as u64, 1).unwrap(),
        ));
    }
    registers.push((
        regmap::REG_FPCR,
        BitVector::from_u64(0x01c0_0000, 32).unwrap(),
    ));
    registers.push((
        regmap::REG_FPSR,
        BitVector::from_u64(0x0800_009f, 32).unwrap(),
    ));
    let mut env = ConcreteEnvironment::new();
    for (reg, value) in &registers {
        env.set_register(*reg, value.clone()).unwrap();
    }
    env.initialize_memory_bytes(
        AddrSpace::Data,
        &BitVector::from_u64(0x4000, 64).unwrap(),
        &[0xa5; 16],
    )
    .unwrap();
    (env, registers)
}

#[test]
fn ignored_udf_immediates_preserve_all_modeled_state_through_live_authored_and_rtl_paths() {
    // The source arena is kept for this test's lifetime so its borrowed program
    // can use the static VM entry point; no product allocation is leaked.
    let unit = Box::leak(Box::new(
        architectura_lang::compile("system_barriers.asem", SOURCE)
            .unwrap_or_else(|d| panic!("{}", d.render())),
    ));
    let authored = unit
        .programs
        .iter()
        .find(|p| p.route == "UDF")
        .unwrap()
        .program
        .as_program();
    assert_eq!(
        serde_json::to_value(authored.ops).unwrap(),
        serde_json::to_value(programs::UDF.ops).unwrap(),
    );
    for immediate in IMMEDIATES {
        let insn = decoded(immediate);
        for authored in [None, Some(&authored)] {
            for replay in [false, true] {
                let (mut env, registers) = state();
                let mut emitter =
                    ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
                let control = if replay {
                    let mut rtl = RtlEmitter::new();
                    let control = run(&mut rtl, &insn, authored);
                    let mut fragment = rtl.finish(control);
                    fragment.optimize(OptimizeConfig::default()).unwrap();
                    assert!(fragment.nodes.is_empty());
                    fragment
                        .replay_with_values(&mut emitter)
                        .unwrap()
                        .into_control()
                } else {
                    run(&mut emitter, &insn, authored)
                };
                let result = emitter.finish_vm(Ok(control));
                assert!(result.outcome.events.is_empty());
                assert!(result.outcome.state_delta.registers.is_empty());
                assert!(result.outcome.state_delta.memory.is_empty());
                assert!(result.trace.is_empty());
                let ReferenceCompletion::Control(control) = result.completion.unwrap() else {
                    panic!("UDF must return terminal exception control");
                };
                assert_eq!(control.kind(), ControlTransferKind::Trap);
                let edges = control.edges().unwrap().successors();
                assert_eq!(edges.len(), 1);
                let ControlDestination::Trap(trap) = edges[0].destination() else {
                    panic!("undefined terminal");
                };
                assert_eq!(trap.kind().name, "aarch64.undefined_instruction");
                assert_eq!(trap.kind().trigger, FaultTrigger::Undefined);
                assert_eq!(trap.kind().class, FaultClass::Fault);
                assert_eq!(trap.payload(), TrapPayload::None);
                for (register, value) in &registers {
                    assert_eq!(env.register(*register), Some(value));
                }
                for address in 0x4000..0x4010 {
                    assert_eq!(
                        env.memory_byte(
                            AddrSpace::Data,
                            &BitVector::from_u64(address, 64).unwrap()
                        ),
                        Some(0xa5)
                    );
                }
            }
        }
    }
}

#[test]
fn udf_portable_package_keeps_the_payload_free_undefined_terminal() {
    let unit = architectura_lang::compile("system_barriers.asem", SOURCE)
        .unwrap_or_else(|d| panic!("{}", d.render()));
    let package = architectura_lang::package::build_package(&unit);
    let wire = architectura_lang::package::encode(&package);
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let udf = &loaded.iter().find(|p| p.route == "UDF").unwrap().program;
    assert_eq!(udf.owned().n_slots, 1);
    let [OwnedMicroOp::Return(OwnedEffectSpec::Trap { kind, payload })] =
        udf.owned().ops.as_slice()
    else {
        panic!("UDF must contain only its typed terminal");
    };
    assert_eq!(kind.name, "aarch64.undefined_instruction");
    assert_eq!(kind.trigger, FaultTrigger::Undefined);
    assert_eq!(kind.class, FaultClass::Fault);
    assert_eq!(*payload, TrapPayloadSpec::None);
    for immediate in IMMEDIATES {
        let insn = decoded(immediate);
        let entry = ARM64_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == "UDF")
            .unwrap();
        udf.verify_for_insn(&insn, entry).unwrap();
    }
    let rust = architectura_lang::compile_to_rust("system_barriers.asem", SOURCE).unwrap();
    assert!(rust.contains("aarch64.undefined_instruction"));
    assert!(rust.contains("FaultTrigger::Undefined"));
}
