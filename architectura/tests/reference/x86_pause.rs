//! `PAUSE` falls through and preserves its decoded hint without clobbering
//! architectural state.

use architectura::record::{ActionRecorder, SemanticAction};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ControlTransferKind, CpuMode, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState, OpaqueFaultBehavior,
    OpaqueMemoryBehavior, RecompilationDisposition, ResourceLimits,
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

#[test]
fn pause_preserves_state_and_falls_through() {
    for mode in [REAL16, PROT32, LONG64] {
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

        let mut emitter = ActionRecorder::new();
        let mut state = NoState;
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
        let control =
            architectura::x86::lift(&mut context, &instruction, entry).expect("PAUSE must lift");
        assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
        assert!(matches!(
            emitter.actions.as_slice(),
            [SemanticAction::Intrinsic { descriptor, args, dst: None, .. }]
                if descriptor.identity.name == "PAUSE"
                    && descriptor.registers.is_empty()
                    && descriptor.memory == OpaqueMemoryBehavior::None
                    && descriptor.faults == OpaqueFaultBehavior::None
                    && args.is_empty()
        ));
    }
}
