//! `PAUSE` is a form-preservation boundary authored in
//! `archsem-x86/semantics/execution_hints.asem` (`@preserve_form`). The reference
//! emitter must keep lifting it, and executing it must be indistinguishable
//! from the generic opaque row it replaced: same environment mutations,
//! same trace, same completion, and no architectural register or flag change.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ControlTransfer, CpuMode, DecodeContext, DecodeFeature,
    DecodeTransitionIntent, Decoder, EnabledFeatures, InsnView, IrEmitter, LiftCtx, LiftError,
    NoDecodeState, NoState, OpaqueIntrinsic, RecompilationDisposition, ResourceLimits, SemEntry,
    SemanticControl,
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
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("decode context")
}

fn seeded_environment() -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            regmap::gpr(regmap::RAX, 64),
            BitVector::from_u64(0x1122_3344_5566_7788, 64).expect("RAX"),
        )
        .expect("RAX is settable");
    for cid in [regmap::CF, regmap::ZF, regmap::DF] {
        environment
            .set_register(regmap::flag(cid), BitVector::from_u64(1, 1).expect("flag"))
            .expect("flags are settable");
    }
    environment
}

/// The emission of the deleted core `Pattern::Opaque` dispatch fallback,
/// reproduced as the oracle: admit the zero-operand `pattern_opaque`
/// descriptor as a preserved form, open the instruction without a semantic
/// site, emit one zero-argument intrinsic and fall through.
fn legacy_opaque_row<E: IrEmitter>(
    context: &mut LiftCtx<E>,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let descriptor = OpaqueIntrinsic::pattern_opaque(entry.mnemonic, 0, entry.clobbers);
    architectura_core::preflight_preserved_opaque_form(
        &*context.emitter,
        entry.mnemonic,
        entry.recompilation,
        &descriptor,
        &ResourceLimits::STANDARD,
    )?;
    context.emitter.begin_instruction();
    context.emitter.set_semantic_site(None);
    context.emitter.set_terminal_semantic_site(None);
    context
        .emitter
        .set_recompilation_disposition(entry.recompilation);
    context.emitter.set_semantic_fidelity(entry.fidelity);
    let outputs = context.emitter.opaque_intrinsic(descriptor, &[]);
    assert!(outputs.is_empty());
    ControlTransfer::fallthrough(DecodeTransitionIntent::Preserve, entry.fidelity)
        .map_err(Into::into)
}

/// Execute `PAUSE` either through the x86 lifter (the generated program) or
/// through the replicated generic opaque row it replaced.
fn execute(mode: CpuMode, through_lifter: bool) -> (ReferenceExecution, ConcreteEnvironment) {
    let instruction = IcedX86Decoder
        .decode(&[0xF3, 0x90], 0x1000, &decode_context(mode))
        .expect("PAUSE decodes")
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("PAUSE has a semantic row"),
    )
    .expect("semantic index in range");
    assert_eq!(entry.mnemonic, "PAUSE");
    assert_eq!(entry.recompilation, RecompilationDisposition::PreserveForm);

    let mut environment = seeded_environment();
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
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
        if through_lifter {
            architectura::x86::lift(&mut context, &instruction, entry)
        } else {
            legacy_opaque_row(&mut context, entry)
        }
    };
    assert!(control.is_ok(), "PAUSE must lift: {control:?}");
    let execution = emitter.finish_vm(control);
    (execution, environment)
}

#[test]
fn pause_executes_exactly_as_the_preserved_opaque_row() {
    for mode in [REAL16, PROT32, LONG64] {
        let (lifted, lifted_environment) = execute(mode, true);
        let (fallback, fallback_environment) = execute(mode, false);
        assert_eq!(
            format!("{:?}", lifted.outcome),
            format!("{:?}", fallback.outcome)
        );
        assert_eq!(
            format!("{:?}", lifted.trace),
            format!("{:?}", fallback.trace)
        );
        assert_eq!(
            format!("{:?}", lifted.completion),
            format!("{:?}", fallback.completion)
        );

        let seeded = seeded_environment();
        for register in [
            regmap::gpr(regmap::RAX, 64),
            regmap::flag(regmap::CF),
            regmap::flag(regmap::ZF),
            regmap::flag(regmap::DF),
        ] {
            assert_eq!(
                lifted_environment.register(register),
                seeded.register(register)
            );
            assert_eq!(
                fallback_environment.register(register),
                seeded.register(register)
            );
        }
    }
}
