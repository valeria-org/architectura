//! Concrete SDM privilege behavior for STI, including PVI/VME virtualization.

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, PROT32, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, CpuMode, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc,
    RegisterId, RegisterWritePolicy, ResourceLimits,
};

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("decode context")
}

fn system(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(cid, regmap::ARCH), bits)
}

#[derive(Default)]
struct Host {
    state: ConcreteEnvironment,
}

impl RegisterEnvironment for Host {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Host {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for Host {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.choose(spec, context)
    }
}

impl FloatingPointEnvironment for Host {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(request)
    }
}

impl OpaqueEnvironment for Host {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert_eq!(invocation.descriptor.identity.name, "x86.sti");
        assert!(invocation.descriptor.outputs.is_empty());
        Ok(Vec::new())
    }
}

fn execute(
    bytes: &[u8],
    flags: u64,
    cs: u16,
    cr0: u64,
    cr4: u64,
) -> (ReferenceExecution, ConcreteEnvironment) {
    let mode = PROT32;
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context(mode))
        .expect("STI decodes")
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("STI semantic row"),
    )
    .expect("semantic index");
    assert_eq!(entry.mnemonic, "STI");

    let mut host = Host::default();
    for (register, value) in [
        (system(regmap::RFLAGS_CONTROL, 64), flags),
        (system(regmap::SEG_BASE + 1, 16), u64::from(cs)),
        (system(regmap::CR_BASE, 64), cr0),
        (system(regmap::CR_BASE + 4, 64), cr4),
    ] {
        host.state
            .set_register(
                register,
                BitVector::from_u64(value, register.bits).expect("register seed"),
            )
            .expect("set register");
    }

    let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode,
            profile: profile_of(mode).expect("profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    assert!(control.is_ok(), "STI lifts: {control:?}");
    let execution = emitter.finish_vm(control);
    (execution, host.state)
}

fn flags(environment: &ConcreteEnvironment) -> u64 {
    environment
        .register(system(regmap::RFLAGS_CONTROL, 64))
        .expect("RFLAGS control remains present")
        .low_u64()
}

fn assert_gp(execution: &ReferenceExecution) {
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "#GP"
    ));
}

#[test]
fn sti_sets_if_when_iopl_allows_it_including_an_ignored_rep_prefix() {
    let (execution, environment) = execute(&[0xF3, 0xFB], 3 << 12, 3, 1, 0);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(flags(&environment), (3 << 12) | (1 << 9));
}

#[test]
fn ring_three_sti_without_iopl_or_virtualization_raises_gp() {
    let (execution, environment) = execute(&[0xFB], 0, 3, 1, 0);
    assert_gp(&execution);
    assert_eq!(flags(&environment), 0);
}

#[test]
fn pvi_redirects_ring_three_sti_to_vif_and_vip_blocks_it() {
    let (execution, environment) = execute(&[0xFB], 0, 3, 1, 1 << 1);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(flags(&environment), 1 << 19);

    let initial = 1 << 20;
    let (execution, environment) = execute(&[0xFB], initial, 3, 1, 1 << 1);
    assert_gp(&execution);
    assert_eq!(flags(&environment), initial);
}

#[test]
fn vme_redirects_virtual_8086_sti_to_vif() {
    let initial = 1 << 17;
    let (execution, environment) = execute(&[0xFB], initial, 0, 1, 1);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(flags(&environment), initial | (1 << 19));
}
