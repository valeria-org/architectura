use crate::record::{ActionRecorder, SemanticAction};
use architectura_core::{
    AddrSpace, Architecture, AtomicGroupId, AtomicGroupMembership, Atomicity, ControlEffect,
    GuestAtomicityPolicy, IrEmitter, MayFaultPolicy, MemoryAccessRequest, MemoryEndian,
    MemoryOrdering,
};

use crate::ir::{FingerprintLimits, Fragment, Node, OptimizeConfig, RtlEmitter};

fn request(selector: u32, member_index: u16) -> MemoryAccessRequest {
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little);
    request.atomicity = Atomicity::GuestDefined {
        policy: GuestAtomicityPolicy::new(Architecture::ARM64, selector),
        group: Some(AtomicGroupMembership {
            group: AtomicGroupId(41),
            member_index,
            member_count: 2,
        }),
    };
    request.ordering = MemoryOrdering::Release;
    request.may_fault = MayFaultPolicy::Never;
    request
}

fn fragment(selector: u32, reverse: bool) -> Fragment {
    let mut emitter = RtlEmitter::new();
    for index in if reverse { [1, 0] } else { [0, 1] } {
        let address = emitter.imm(0x4000 + u64::from(index) * 8, 64);
        let value = emitter.imm(u64::from(index) + 7, 64);
        emitter.store(address, value, request(selector, index));
    }
    emitter.finish_legacy(ControlEffect::FallThrough)
}

#[test]
fn guest_atomicity_survives_optimization_and_replay_in_authored_member_order() {
    for reverse in [false, true] {
        let mut fragment = fragment(19, reverse);
        fragment.validate().unwrap();
        fragment.optimize(OptimizeConfig::default()).unwrap();
        let requests: Vec<_> = fragment
            .nodes_with_ids()
            .filter_map(|(_, node)| match node {
                Node::Store { request, .. } => Some(request.as_ref().clone()),
                _ => None,
            })
            .collect();
        let expected = if reverse {
            [request(19, 1), request(19, 0)]
        } else {
            [request(19, 0), request(19, 1)]
        };
        assert_eq!(requests, expected);
        let mut recorder = ActionRecorder::new();
        let control = fragment.replay(&mut recorder).unwrap();
        let recorded = recorder.finish(control).unwrap();
        recorded.validate().unwrap();
        let replayed: Vec<_> = recorded
            .semantic_actions()
            .filter_map(|action| match action {
                SemanticAction::Store { request, .. } => Some(request.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(replayed, expected);
    }
}

#[test]
fn guest_policy_and_member_order_affect_semantic_fingerprints() {
    let fingerprint = |selector, reverse| {
        fragment(selector, reverse)
            .semantic_definition_fingerprint(FingerprintLimits::default())
            .unwrap()
    };
    assert_ne!(fingerprint(19, true), fingerprint(20, true));
    assert_ne!(fingerprint(19, true), fingerprint(19, false));
}
