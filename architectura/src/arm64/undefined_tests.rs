//! Permanently undefined encodings must terminate independently of imm16.
use crate::arm64::{decode, profile_of, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use crate::record::ActionRecorder;
use architectura_core::{
    BinaryMode, ControlDestination, ControlTransferKind, DecodeContext, Decoder, EnabledFeatures,
    FaultClass, FaultTrigger, FlowClass, InsnView, LiftCtx, NoDecodeState, NoState, OperandView,
    ResourceLimits, SemanticCoverage, TrapPayload,
};

#[test]
fn every_udf_immediate_decodes_and_lifts_to_the_same_payload_free_terminal() {
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::default(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    for immediate in 0..=u32::from(u16::MAX) {
        let insn = decode::Farm64Decoder
            .decode(&immediate.to_le_bytes(), 0x1000, &context)
            .unwrap()
            .instruction;
        assert_eq!(insn.flow_control(), FlowClass::Exception);
        assert_eq!(insn.operand_count(), 1);
        let OperandView::Immediate(value) = insn.operand(0) else {
            panic!("UDF imm16 must retain its decoder metadata");
        };
        assert_eq!(value.try_u64(), Ok(u64::from(immediate)));
        let index = decode::sem_index(insn.instruction()).unwrap();
        assert_eq!(usize::from(index.get()), 498);
        let entry = &ARM64_SEMANTICS[usize::from(index.get())];
        assert_eq!(entry.mnemonic, "UDF");
        let mut recorder = ActionRecorder::new();
        let control = crate::arm64::lift(
            &mut LiftCtx {
                emitter: &mut recorder,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: profile_of(A64).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut NoState,
            },
            &insn,
            entry,
        )
        .unwrap();
        assert!(recorder.actions.is_empty());
        assert_eq!(control.kind(), ControlTransferKind::Trap);
        let successors = control.edges().unwrap().successors();
        assert_eq!(successors.len(), 1);
        let ControlDestination::Trap(trap) = successors[0].destination() else {
            panic!("UDF must have only an exception edge");
        };
        assert_eq!(trap.kind().name, "aarch64.undefined_instruction");
        assert_eq!(trap.kind().trigger, FaultTrigger::Undefined);
        assert_eq!(trap.kind().class, FaultClass::Fault);
        assert_eq!(trap.payload(), TrapPayload::None);
        assert_eq!(
            crate::arm64::coverage::audited_fidelity(entry).coverage,
            SemanticCoverage::MixedPartial
        );
    }
    // The adapter must not turn other reserved words into supported UDF forms.
    assert!(decode::Farm64Decoder
        .decode(&0x0001_0000u32.to_le_bytes(), 0x1000, &context)
        .is_err());
}
