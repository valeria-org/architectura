use crate::record::{ActionRecorder, SemanticAction};
use architectura_core::{
    BinaryMode, ControlTransferKind, DecodeContext, Decoder, EnabledFeatures, FlowClass, InsnView,
    LiftCtx, NoDecodeState, NoState, ReservationId, ResourceLimits,
};

#[test]
fn every_clrex_crm_routes_to_a_local_monitor_clear_without_access_or_barrier() {
    let decode = DecodeContext::for_manifest(
        &crate::arm64::ARM64_MANIFEST,
        crate::arm64::A64,
        EnabledFeatures::default(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    for crm in 0..16 {
        let insn = crate::arm64::decode::Farm64Decoder
            .decode(&(0xd503_305f_u32 | crm << 8).to_le_bytes(), 0x1000, &decode)
            .unwrap()
            .instruction;
        assert_eq!(insn.flow_control(), FlowClass::Sequential);
        let index = crate::arm64::decode::sem_index(insn.instruction())
            .unwrap()
            .get();
        assert_eq!(index, 499);
        let entry = &crate::arm64::ARM64_SEMANTICS[usize::from(index)];
        let mut recorder = ActionRecorder::new();
        let control = crate::arm64::lift(
            &mut LiftCtx {
                emitter: &mut recorder,
                arch: &crate::arm64::ARM64_MANIFEST,
                mode: crate::arm64::A64,
                profile: crate::arm64::profile_of(crate::arm64::A64).unwrap(),
                insn_va: 0x1000,
                next_va: 0x1004,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut NoState,
            },
            &insn,
            entry,
        )
        .unwrap();
        assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
        assert!(matches!(
            recorder.actions.as_slice(),
            [SemanticAction::ClearReservation {
                reservation: ReservationId(0)
            }]
        ));
        recorder.finish(control).unwrap().validate().unwrap();
    }
}
